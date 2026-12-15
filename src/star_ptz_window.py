"""Sky chart + PTZ pointing window (global, one instance per application).

Left:  interactive sky (sky_chart.SkyChart): dragging rotates the whole sky,
       the wheel zooms, a click selects a star / the Sun / the galactic
       centre / any sky point, and the live antenna direction is drawn.
Right: observation site, user-confirmed single / multi-point calibration,
       live Az/El/RA/Dec readout, transport selector (RK3562 adb / local
       COM) and the button-confirmed go-to closed loop.

Calibration model (no absolute direction sensor on the gimbal): the user
points the grid antenna at a known direction (recommended: the Sun, whose
Az/El the software computes from site and time), the anchor (pan_c, tilt_c)
<-> (az_c, el_c) is stored. Legacy directions follow relatively:
    az = az_c + az_sign * (pan - pan_c)      (mod 360)
    el = el_c + el_sign * (tilt - tilt_c)
Multi-point mode fits a base rotation and tilt zero from measured pairs.
Directions are canonicalized across the zenith. Encoder arrival is never
treated as an independent calibration observation.
"""
from __future__ import annotations

import json
import copy
import math
import queue
import re
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import astro_math as am
import ptz_driver as ptd
import pointing_model as pm
import sky_chart
import sky_projection as sp
import sky_scene
import theme
from solar_scan_panel import SolarScanMixin
from observation_queue_panel import ObservationQueueMixin
from telescope_link_panel import TelescopeLinkMixin
from kstars_workspace_panel import KStarsWorkspaceMixin

GOTO_TOL_DEG = 1.0
GOTO_SLEW_TOL_DEG = 2.0     # per encoder axis for ordinary, one-shot slews
GOTO_SLEW_FLOOR = 8         # default when no effective minimum was measured
GOTO_TIMEOUT_S = 180.0
GOTO_STEP_S = 0.25          # correction period (the adb angle poll runs at ~4 Hz)
GOTO_ZONES = ((8.0, 1.0), (3.0, 0.5), (0.0, 0.25))   # (error above, speed fraction)
# Mechanical tilt range of the gimbal: a target whose calibrated tilt falls
# outside this cannot be reached and must be refused BEFORE commanding.
GIMBAL_TILT_MIN = 0.0
GIMBAL_TILT_MAX = 90.0
OBSERVATION_ENCODER_TOL_DEG = 0.25
GOTO_SETTLE_DELTA_DEG = 0.06
GOTO_SETTLE_READINGS = 3    # fresh readings inside tolerance after the stop
NEAR_HOLD_READINGS = 8      # readings inside 2x tolerance with no sign flip:
                            # a coarse encoder reports the same quantized
                            # value forever, so sign flips never come
READING_STALE_S = 1.5       # older angle readings: stop, never move blind
READING_LOST_S = 6.0        # no fresh reading for this long: give up
CAL_KEYS = ("pan_c", "tilt_c", "az_c", "el_c")
CAL_REFERENCE_KEYS = CAL_KEYS + ('lat', 'lon', 'alt', 'az_sign', 'el_sign')
MIN_SPEED_KEYS = ('pan_min_speed', 'tilt_min_speed')
TILT_LIMIT_KEYS = ('tilt_min', 'tilt_max')
TRANSPORTS = ("RK3562 (adb)", "本地 COM")
REFRESH_MS = 500
TRACK_STEP_DEG = 1.0            # re-point when the target drifted past this
TRACK_TICK_MS = 2000            # drift check cadence while tracking
QUICK_PICK_MAG = 2.5            # named stars offered in the toolbar list
DEFAULT_SITE = (25.3183, 110.4089)

_instance = None


def open_window(master, spectrum=None, *, open_spectrum=None):
    """Open (or raise) the single star chart window.

    ``spectrum`` is the source window whose radiometer the sky survey
    samples; without it the survey still visits its points but records no
    power.
    """
    global _instance
    if _instance is not None:
        try:
            alive = _instance.winfo_exists()
        except tk.TclError:
            alive = False
        if alive:
            _instance.deiconify()
            _instance.lift()
            _instance.focus_force()
            if spectrum is not None and _instance.spectrum is not spectrum:
                if _instance._survey is None:
                    _instance._set_workspace_source(spectrum)
                    _instance._log('扫描采样源已切换为本次打开星图的接收窗口')
                else:
                    _instance._log('扫描中保留原采样源；请先停止扫描后切换')
            return _instance
        _instance = None
    # Owned by the root, not by the spectrum window that opened it: Tk
    # destroys a Toplevel together with its master.
    _instance = StarPtzWindow(master.nametowidget("."), spectrum=spectrum, open_spectrum=open_spectrum)
    return _instance


def _load_json(path: Path, default: dict) -> dict:
    data = dict(default)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data.update(loaded)
    except (OSError, ValueError):
        pass
    return data


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean_power_db(values) -> float | None:
    """Average dB samples as power, then convert the result back to dB."""
    finite = [float(value) for value in values if _finite(value)]
    if not finite:
        return None
    peak = max(finite)
    mean_relative_power = sum(10.0 ** ((value - peak) / 10.0) for value in finite) / len(finite)
    return peak + 10.0 * math.log10(max(mean_relative_power, math.ulp(1.0)))


def calibration_reference(cfg: dict) -> dict | None:
    reference = cfg.get('calibration_reference')
    if (not isinstance(reference, dict) or not all(_finite(cfg.get(key)) for key in CAL_KEYS)
            or not isinstance(reference.get('target'), str) or not 1 <= len(reference['target'].strip()) <= 128
            or not isinstance(reference.get('utc'), str)
            or reference.get('anchor') != {key: cfg.get(key) for key in CAL_REFERENCE_KEYS}):
        return None
    try:
        if datetime.fromisoformat(reference['utc']).utcoffset() is None:
            return None
    except ValueError:
        return None
    return {key: reference[key] for key in ('target', 'utc', 'anchor')}


def sanitize_cfg(cfg: dict, default: dict) -> dict:
    """Config with every value of the expected type (a hand-edited or
    damaged star_ptz.json must not put NaN or strings into the math)."""
    out = dict(default)
    for key in ("lat", "lon", "alt"):
        value = cfg.get(key)
        valid = _finite(value)
        if valid and key == "lat":
            valid = -90.0 <= float(value) <= 90.0
        elif valid and key == "lon":
            valid = -180.0 <= float(value) <= 180.0
        if valid:
            out[key] = float(value)
    view = cfg.get("view")
    if isinstance(view, (list, tuple)) and len(view) == 3 and all(_finite(v) for v in view):
        out["view"] = [float(v) for v in view]
    for key in ("az_sign", "el_sign", 'pan_drive_sign', 'tilt_drive_sign'):
        out[key] = -1 if cfg.get(key) in (-1, -1.0) else 1
    for key in MIN_SPEED_KEYS:
        value = cfg.get(key)
        out[key] = int(value) if _finite(value) and value == int(value) and 1 <= value <= 63 else 1
    lower, upper = cfg.get('tilt_min'), cfg.get('tilt_max')
    if not (_finite(lower) and _finite(upper) and 0 <= lower < upper <= 90):
        lower, upper = GIMBAL_TILT_MIN, GIMBAL_TILT_MAX
    out.update(tilt_min=float(lower), tilt_max=float(upper))
    out['hardware_limits_only'] = cfg.get('hardware_limits_only') is True
    for key in ('motion_profile_source', 'motion_profile_measured_at', 'travel_profile_source'):
        if isinstance(cfg.get(key), str):
            out[key] = cfg[key]
    if cfg.get("transport") in TRANSPORTS:
        out["transport"] = cfg["transport"]
    if isinstance(cfg.get("com_port"), str):
        out["com_port"] = cfg["com_port"]
    anchors = [cfg.get(k) for k in CAL_KEYS]
    for k, v in zip(CAL_KEYS, anchors):
        out[k] = float(v) if all(_finite(a) for a in anchors) else None
    # Learned pan stop positions (None = not yet learned).
    for key in ("pan_block_high", "pan_block_low"):
        out[key] = float(cfg[key]) if _finite(cfg.get(key)) else None
    if isinstance(cfg.get("schedules"), list):
        out["schedules"] = [j for j in cfg["schedules"] if isinstance(j, dict)]
    if isinstance(cfg.get('solar_scan_settings'),dict):
        out['solar_scan_settings']={k:v for k,v in cfg['solar_scan_settings'].items() if isinstance(v,(str,int,float))}
    job=cfg.get('solar_scan_job')
    if isinstance(job,dict) and isinstance(job.get('when'),str) and isinstance(job.get('spec'),dict):
        out['solar_scan_job']=dict(job)
    out['calibration_samples'] = pm.clean_samples(cfg.get('calibration_samples'))
    out['validation_samples'] = pm.clean_samples(cfg.get('validation_samples'))
    out['pointing_model'] = pm.valid_model(cfg.get('pointing_model'), out['az_sign'], out['el_sign'])
    out['calibration_reference'] = cfg.get('calibration_reference')
    reference = calibration_reference(out)
    if reference is None:
        out.pop('calibration_reference')
    else:
        out['calibration_reference'] = reference
    return out


def az_el_from_pan_tilt(cal: dict, pan: float, tilt: float):
    """Gimbal angles -> sky direction through the single calibration anchor.

    Both encoders read 0..360 and wrap, so differences are taken mod 360."""
    return pm.forward(cal, pan, tilt)


def plan_pan_route(pan_now_unw: float, pan_target: float,
                   low: float | None, high: float | None) -> float | None:
    """Pick the pan error to drive, honouring learned pan stops.

    Two shapes arise from the learned bounds:

    - ``low > high``: a DEAD ZONE between them (a cable-wrapped gap) — the
      reachable arc is the complement ``[low, high + 360)``;
    - ``low <= high``: a BOUNDED ARC ``[low, high]`` (stops at both ends,
      no wrap) — anything outside is unreachable.

    Returns the (possibly long-way) error, or ``None`` when the target
    cannot be reached from the current position.
    """
    now = float(pan_now_unw)
    if low is None or high is None:
        return am.wrap180(float(pan_target) - (now % 360.0))
    lo, hi = float(low), float(high)
    target = float(pan_target) % 360.0
    if lo <= hi:
        # Bounded arc [lo, hi]: normalise now into it, then pick the
        # in-band representation of the target (no wrap crossing).
        while now < lo:
            now += 360.0
        while now > hi:
            now -= 360.0
        if not lo <= now <= hi:
            return None
        candidates = [target + k for k in (-360.0, 0.0, 360.0) if lo <= target + k <= hi]
        if not candidates:
            return None
        best = min(candidates, key=lambda t: abs(t - now))
        return best - now
    top = hi + 360.0                     # dead zone; reachable arc is [lo, top]
    if top - lo <= 1.0:
        return None
    # Normalise the (already unwrapped) current position into the arc:
    # values below lo belong to the arc's tail of the NEXT turn.
    while now < lo:
        now += 360.0
    while now > top:
        now -= 360.0
    if not lo <= now <= top:
        return None
    candidates = [target + k for k in (-360.0, 0.0, 360.0) if lo <= target + k <= top]
    if not candidates:
        return None
    best = min(candidates, key=lambda t: abs(t - now))
    return best - now


def pan_route_reachable(pan_now: float, pan_target: float,
                        low: float | None, high: float | None) -> bool:
    """True when a route to the target exists (used for pre-checks)."""
    return plan_pan_route(pan_now, pan_target, low, high) is not None


def pan_tilt_from_az_el(cal: dict, az: float, el: float, **options):
    """Inverse of az_el_from_pan_tilt; both angles in 0..360."""
    return pm.inverse(cal, az, el, **options)


def pointing_snapshot(cfg):
    """Workers must use the same complete, immutable geometry as the UI."""
    return copy.deepcopy({k: cfg.get(k) for k in CAL_KEYS +
        ('az_sign', 'el_sign', 'pointing_model', 'pan_drive_sign', 'tilt_drive_sign',
         'hardware_limits_only') + MIN_SPEED_KEYS + TILT_LIMIT_KEYS})


def configured_tilt_limits(cfg):
    if cfg.get('hardware_limits_only') is True:
        return None
    lower, upper = cfg.get('tilt_min'), cfg.get('tilt_max')
    if _finite(lower) and _finite(upper) and 0 <= lower < upper <= 90:
        return float(lower), float(upper)
    return GIMBAL_TILT_MIN, GIMBAL_TILT_MAX


def reachable_pan_tilt(cal, az, el, reading, limits):
    reference = (reading['pan'], reading['tilt']) if reading is not None else None
    if cal.get('hardware_limits_only') is True:
        # This mount does not take a shortcut through the pan encoder's zero.
        distance = (lambda pan: pan - reference[0]) if reference is not None else None
        return pan_tilt_from_az_el(cal, az, el, reference=reference, pan_distance=distance)
    low, high = limits.get('low'), limits.get('high')
    predicate = None
    route = None
    if low is not None and high is not None:
        if reference is None:
            predicate = lambda pan: plan_pan_route(pan, pan, low, high) is not None
        else:
            route = lambda pan: plan_pan_route(reference[0], pan, low, high)
            predicate = lambda pan: route(pan) is not None
    return pan_tilt_from_az_el(cal, az, el, reference=reference,
                              tilt_limits=configured_tilt_limits(cal),
                              pan_limits=predicate, pan_distance=route)


def remove_calibration_sample(cfg, key, selected):
    """A management window holds a record identity, never a stale list index."""
    for i, sample in enumerate(cfg.get(key, [])):
        if sample is selected:
            cfg[key].pop(i)
            if key == 'calibration_samples':
                cfg['pointing_model'] = None
            return True
    return False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def target_text(sel: dict, az: float, el: float) -> str:
    """Three-line description of a selected sky object."""
    mag = f"  {sel['mag']:.1f} 等" if sel.get("mag") is not None else ""
    seen = "可见" if el > 0 else "地平线下"
    return (f"目标：{sel['name']}{mag}\n"
            f"RA {(sel['ra'] % 360.0) / 15:.3f}h  Dec {sel['dec']:+.2f}°\n"
            f"Az {az:.1f}°  El {el:.1f}°（{seen}）")


def altitude_series(target: dict, at: datetime, lat: float, lon: float) -> list[float]:
    """Geometric altitude every ten minutes from now to six hours ahead."""
    jd = am.julian_day(at)
    points = []
    for offset in range(37):
        t = jd + offset / 144
        ra, dec = am.sun_ra_dec(t) if target.get("kind") == "sun" else (target["ra"], target["dec"])
        points.append(am.ra_dec_to_alt_az(ra, dec, lat, am.lst_deg(t, lon))[1])
    return points


class GotoController:
    """One closed-loop step per reading: which way to move each axis, how fast.

    The gimbal keeps moving while a direction command is held and its angle
    readback lags, so a fixed full-speed move overshoots the 1 degree
    tolerance.  Here each axis slows down near the target and halves its
    speed again every time its error changes sign (an overshoot), so it
    settles even when the real angular rate is unknown."""

    def __init__(self, full_speed: int = 32, tol: float = GOTO_TOL_DEG,
                 drive_signs=(1, 1), min_speeds=(1, 1)) -> None:
        self.full = max(1, int(full_speed))
        if len(min_speeds) != 2 or any(not _finite(v) or v != int(v) or not 1 <= v <= 63 for v in min_speeds):
            raise ValueError('最小有效速度必须为 1~63 的整数')
        self.min_speeds = tuple(int(v) for v in min_speeds)
        if max(self.min_speeds) > self.full:
            raise ValueError('设定最高速度低于实测启动速度，无法进行有效转向')
        self.tol = tol
        self.scale = [1.0, 1.0]
        self.last_sign = [0, 0]
        self._flips = 0
        self.near_hold = 0
        self._best = None
        self.drive_signs = drive_signs

    def should_accept(self, d_pan: float, d_tilt: float) -> bool:
        """Detect near-target dithering or stagnation; this is not arrival.

        Two ways this happens, both reported with the residual instead of
        spinning to the timeout:

        - sign flips: at the minimum speed one 0.25 s correction step can
          overshoot more than the residual itself, so the error flips sign
          every reading and the settle counter never fills;
        - near-hold: a coarse encoder reports the SAME quantized value
          forever (no sign flip ever comes), while the gimbal micro-moves
          inside twice the tolerance.

        Call BEFORE :meth:`step` (it compares the error sign against step's
        stored previous sign)."""
        resid = max(abs(d_pan), abs(d_tilt))
        near = resid <= 2.0 * self.tol
        sign = (1 if d_pan > 0 else -1 if d_pan < 0 else 0,
                1 if d_tilt > 0 else -1 if d_tilt < 0 else 0)
        errors = (d_pan, d_tilt)
        flipped = any(abs(errors[axis]) > self.tol and sign[axis] and self.last_sign[axis]
                      and sign[axis] != self.last_sign[axis] for axis in (0, 1))
        if not near:
            self._flips = 0
            self.near_hold = 0
            self._best = None
            return False
        if flipped:
            self._flips += 1
        # The near-hold counter only advances while the residual is NOT
        # improving: a gimbal still closing in must never be accepted.
        if self._best is None or resid < self._best - 1e-6:
            self._best = resid
            self.near_hold = 0
        self.near_hold += 1
        return self._flips >= 2 or self.near_hold >= NEAR_HOLD_READINGS

    def step(self, d_pan: float, d_tilt: float) -> tuple[int, int, int]:
        """Errors (target - current, degrees) -> (mask, pan_speed, tilt_speed).

        mask 0 means both axes are within tolerance."""
        mask, speeds = 0, [0, 0]
        dirs = ((ptd.CMD_RIGHT, ptd.CMD_LEFT), (ptd.CMD_UP, ptd.CMD_DOWN))
        for axis, d in enumerate((d_pan, d_tilt)):
            if abs(d) <= self.tol:
                continue
            sign = 1 if d > 0 else -1
            if self.last_sign[axis] and sign != self.last_sign[axis]:
                self.scale[axis] /= 2.0
            self.last_sign[axis] = sign
            zone = next(f for above, f in GOTO_ZONES if abs(d) > above)
            speeds[axis] = max(self.min_speeds[axis], round(self.full * zone * self.scale[axis]))
            mask |= dirs[axis][0] if sign * self.drive_signs[axis] > 0 else dirs[axis][1]
        return mask, speeds[0], speeds[1]


class StarPtzWindow(KStarsWorkspaceMixin,TelescopeLinkMixin,ObservationQueueMixin,SolarScanMixin,tk.Toplevel):
    def __init__(self, master, spectrum=None, *, open_spectrum=None) -> None:
        super().__init__(master)
        self._open_spectrum = open_spectrum
        self.observatory = open_spectrum is not None
        self.title("射电天文自动观测与频谱分析软件 V1.0" if self.observatory else "星图 / 云台指向")
        theme.style_window(self)
        if self.observatory:
            width = min(theme.px(1420), self.winfo_screenwidth() - theme.px(20))
            height = min(theme.px(880), self.winfo_screenheight() - theme.px(110))
            self.geometry(f"{width}x{height}")
        else:
            self.geometry(f"{theme.px(1280)}x{theme.px(800)}")
        # Controls scroll independently of the chart on short / scaled displays.
        self.minsize(theme.px(1000), theme.px(420))
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        # Also when the root goes away without WM_DELETE_WINDOW.
        self.bind("<Destroy>", lambda e: e.widget is self and self._cleanup())
        self._cleaned_up = False

        # Beside the exe when frozen; __file__ is PyInstaller's temp dir there.
        from app_settings import application_directory
        self._cfg_path = application_directory() / "star_ptz.json"
        default = {
            "lat": DEFAULT_SITE[0], "lon": DEFAULT_SITE[1], "alt": 0.0,
            "pan_c": None, "tilt_c": None, "az_c": None, "el_c": None,
            "az_sign": 1, "el_sign": 1, "transport": TRANSPORTS[0],
            "com_port": "", "view": [180.0, 30.0, sky_chart.FOV_DEFAULT],
            "schedules": [], "pan_block_high": None, "pan_block_low": None,
        }
        self._cfg = sanitize_cfg(_load_json(self._cfg_path, default), default)

        self.ptz = None
        self.spectrum = spectrum              # source window, for its radiometer
        self._jog_mask = 0                    # held direction bits (Pelco-D)
        self._motion_lock = threading.RLock()
        self._jog_speed_value = 10
        self._jog_thread: threading.Thread | None = None
        self._selected: dict | None = None    # SkyChart.pick() dict
        self._goto_stop = threading.Event()
        self._goto_thread = None
        # The go-to worker never touches Tk; it posts here and the Tk side
        # drains the queue in _refresh_loop.
        self._events: queue.Queue = queue.Queue()
        self._last_ptz = None
        self._goto_state = None
        # Pan stop positions learned from stalled go-tos (shared with the
        # worker thread; persisted to star_ptz.json when a go-to ends).
        self._pan_limits = {"high": self._cfg.get("pan_block_high"),
                            "low": self._cfg.get("pan_block_low")}
        self._goto_was_busy = False
        self._pending_cal: dict | None = None
        self._drift_ref: tuple[float, float, float] | None = None   # pan, tilt, t
        self._drift_log_t = 0.0
        self._last_track_azel = None
        self._last_track_attempt = 0.0
        self._track_below = False
        self._survey = None
        self._beam_last = None
        self._beam_window = None
        self.survey_viewer: tk.Toplevel | None = None
        self._viewer_points: list[dict] = []
        self._viewer_profile_line = None
        self._viewer_off_line = None
        self._viewer_spec_line = None
        self._viewer_expected_line = None
        self._viewer_sel_marker = None
        self._viewer_ax_profile = None
        self._viewer_ax_spec = None
        self._viewer_canvas = None
        self._sched_fired: dict[str, str] = {}

        self._build_vars()
        if self.observatory:
            self._build_workspace_header()
        self._build_panel()         # packed first so the chart takes the rest
        self._build_chart()
        if self.observatory:
            self._update_pointing()
            self._update_readouts()
        self.after(REFRESH_MS, self._refresh_loop)

    # ---------- config ----------
    def _save_cfg(self) -> bool:
        try:
            temporary = self._cfg_path.with_name(self._cfg_path.name + f'.{time.time_ns()}.tmp')
            temporary.write_text(
                json.dumps(self._cfg, ensure_ascii=False, indent=2),
                encoding="utf-8")
            temporary.replace(self._cfg_path)
            return True
        except OSError as exc:
            self._log(f'设置保存失败，仅本次会话生效：{exc}')
            return False

    def _build_vars(self) -> None:
        self.lat_var = tk.StringVar(value=str(self._cfg["lat"]))
        self.lon_var = tk.StringVar(value=str(self._cfg["lon"]))
        self.alt_var = tk.StringVar(value=str(self._cfg["alt"]))
        self.transport_var = tk.StringVar(value=self._cfg["transport"])
        self.com_port_var = tk.StringVar(value=self._cfg["com_port"])
        self.az_sign_var = tk.BooleanVar(value=self._cfg["az_sign"] > 0)
        self.el_sign_var = tk.BooleanVar(value=self._cfg["el_sign"] > 0)
        self.pan_drive_var = tk.BooleanVar(value=self._cfg['pan_drive_sign'] > 0)
        self.tilt_drive_var = tk.BooleanVar(value=self._cfg['tilt_drive_sign'] > 0)
        self.status_var = tk.StringVar(value=self._calibration_status())
        self.cal_mode_var = tk.StringVar(value='单点零偏')
        self.cal_points_var = tk.StringVar()
        self.point_var = tk.StringVar(value="指向：--")
        self.raw_var = tk.StringVar(value="pan/tilt：--")
        self.target_var = tk.StringVar(value="目标：未选中")
        self.log_var = tk.StringVar(value="在「设备连接」中连接云台，完成标定后可执行指向。" if self.observatory else "")
        self.quick_var = tk.StringVar(value="选择亮星" if self.observatory else "")
        self.goto_btn: ttk.Button | None = None

    # ---------- sky chart ----------
    def _build_workspace_header(self) -> None:
        scale = theme.px
        bar = ttk.Frame(self, style="Deck.TFrame", padding=(scale(14), 0, scale(12), 0))
        bar.pack(side=tk.TOP, fill=tk.X)
        logo = tk.Canvas(bar, width=scale(32), height=scale(32), background=theme.INK, highlightthickness=0)
        logo.pack(side=tk.LEFT, padx=(0, scale(8)), pady=scale(9))
        # Small dish and feed, drawn at the actual screen resolution.
        def stroke(*coords, color=theme.ACCENT):
            logo.create_line(*(scale(x) for x in coords), fill=color, width=scale(2), capstyle="round")
        stroke(7, 28, 24, 28, color=theme.TEXT)
        stroke(11, 27, 15, 19, 20, 27, color=theme.TEXT)
        logo.create_arc(scale(4), scale(-2), scale(29), scale(22), start=135, extent=180,
                        fill=theme.ACCENT_DIM, outline=theme.ACCENT, width=scale(1.5))
        stroke(11, 14, 21, 5)
        logo.create_oval(scale(19), scale(3), scale(23), scale(7), fill=theme.TEXT, outline="")
        ttk.Label(bar, text="SkyPointing", style="Deck.TLabel", foreground=theme.TEXT,
                  font=("Segoe UI", 15, "bold")).pack(side=tk.LEFT)
        ttk.Label(bar, text="射电观测台", style="Deck.TLabel", font=(theme.UI_FONT, 10)).pack(
            side=tk.LEFT, padx=(scale(8), scale(24)))
        active = ttk.Frame(bar, style="Deck.TFrame")
        active.pack(side=tk.LEFT, fill=tk.Y)
        tk.Frame(active, height=scale(2), bg=theme.ACCENT).pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(active, text="星图指向", style="Deck.TLabel", foreground=theme.ACCENT,
                  font=(theme.UI_FONT, 10, "bold"), padding=(scale(14), 0)).pack(expand=True)
        self.queue_btn = ttk.Button(bar, text="观测队列", style="Deck.TButton", command=self._open_observation_queue)
        self.queue_btn.pack(side=tk.LEFT)
        self.spectrum_btn = ttk.Button(bar, text="频谱与积分", style="Deck.TButton", command=self._open_spectrum)
        self.spectrum_btn.pack(side=tk.LEFT)
        self.diagnostics_btn = ttk.Button(bar, text="复制诊断地址", style="Deck.TButton",
                                          command=self._copy_diagnostics_address)
        self.diagnostics_btn.pack(side=tk.RIGHT, padx=(scale(10), 0))
        self.utc_readout = ttk.Label(bar, text="UTC  --:--:--", style="Deck.TLabel", font=(theme.MONO_FONT, 10))
        self.utc_readout.pack(side=tk.RIGHT, padx=scale(10))
        self.link_readout = ttk.Label(bar, text="●  云台未连接", style="Deck.TLabel")
        self.link_readout.pack(side=tk.RIGHT, padx=scale(10))
        tk.Frame(self, bg=theme.BORDER, height=1).pack(side=tk.TOP, fill=tk.X)

    def _build_readouts(self, shell):
        p = theme.px
        panel = ttk.Frame(shell, style="Deck.TFrame", padding=(p(12), p(10)))
        panel.pack(side=tk.TOP, fill=tk.X)
        self.pose_values = []
        for col, label in enumerate(("方位角  AZ", "仰角  EL", "模型角距")):
            panel.columnconfigure(col, weight=1, uniform="pose")
            ttk.Label(panel, text=label, style="Deck.TLabel").grid(row=0, column=col, sticky="w")
            var = tk.StringVar(self, value="—")
            self.pose_values.append(var)
            ttk.Label(panel, textvariable=var, style="Readout.TLabel", width=8,
                      foreground=theme.TEXT if col < 2 else theme.ACCENT).grid(
                          row=1, column=col, sticky="w", pady=(p(3), 0))
        self._target_pose = None
        self._telemetry_key = None

    def _update_readouts(self):
        # Use the same accepted feedback as the sky marker. Never query PTZ from the view.
        pose = getattr(self, "_mapped_pose", None)
        issue = getattr(self, "_pose_issue", None)
        target = self._target_pose
        now = _utc_now()
        key = (pose, target, issue, now.replace(microsecond=0), self.chart.lst)
        if self._telemetry_key == key:
            return
        self._telemetry_key = key
        delta = pm.separation(*pose, *target) if pose and target else None
        labels = ([f"{v:.1f}°" for v in pose] if pose else ["—", "—"])
        labels.append(f"{delta:.2f}°" if delta is not None else "—")
        for var, text in zip(self.pose_values, labels):
            if var.get() != text:
                var.set(text)
        if issue:
            status, color = "云台" + issue, theme.MUTED if issue == "未连接" else theme.WARN
        elif pose:
            status, color = "云台反馈正常", theme.GOOD
        else:
            status, color = "云台待标定", theme.WARN
        self.link_readout.configure(text="●  " + status, foreground=color)
        self.utc_readout.configure(text=now.strftime("UTC  %H:%M:%S"))
        minutes = int((self.chart.lst % 360) * 4)
        self.sidereal.set(f"LST  {minutes//60:02d}:{minutes%60:02d}")

    def _make_altitude_plot(self, parent):
        self._altitude_key = None
        self.altitude_plot = tk.Canvas(parent, width=1, height=theme.px(100), highlightthickness=0,
                                       background=theme.INK)
        self.altitude_plot.bind("<Configure>", lambda _e: self._refresh_altitude())

    def _refresh_altitude(self):
        """Preview geometric altitude only. Do not use this graph to drive the mount."""
        obj = self._selected
        if obj is None:
            return
        plot = self.altitude_plot
        if not plot.winfo_manager():
            plot.pack(before=self.goto_btn, fill=tk.X, pady=(theme.px(7), theme.px(1)))
        w, h = plot.winfo_width(), plot.winfo_height()
        if w <= 1 or h <= 1:
            return
        now = _utc_now().replace(second=0, microsecond=0)
        lat, lon = self._site_lat(), self._site_lon()
        key = (now, lat, lon, obj.get("kind"), obj["ra"], obj["dec"], w, h)
        if key == self._altitude_key:
            return
        self._altitude_key = key
        series = altitude_series(obj, now, lat, lon)
        p = theme.px
        x0, x1, top, bottom = p(31), w-p(13), p(24), h-p(20)
        def point(index, el):
            return (x0 + (x1-x0)*index/(len(series)-1), top + (90-el)*(bottom-top)/180)
        plot.delete("all")
        font = (theme.UI_FONT, 8)
        plot.create_text(p(8), p(11), text="目标仰角", anchor="w", font=font, fill=theme.MUTED)
        plot.create_text(w-p(9), p(11), text="未来 6 小时   /   几何预测",
                         anchor="e", font=font, fill=theme.MUTED)
        for el in (90, 0, -90):
            _, y = point(0, el)
            plot.create_line(x0, y, x1, y, fill=theme.MUTED if not el else theme.BORDER)
            plot.create_text(x0-p(4), y, text=f"{el}°", anchor="e", font=(theme.MONO_FONT, 8), fill=theme.MUTED)
        for i, label in ((0, "当前"), (12, "+2 h"), (24, "+4 h"), (36, "+6 h")):
            x, _ = point(i, 0)
            plot.create_line(x, top, x, bottom, fill=theme.BORDER)
            plot.create_text(x, h-p(9), text=label, font=font, fill=theme.MUTED)
        pts = [point(i, val) for i, val in enumerate(series)]
        plot.create_line(pts, fill=theme.ACCENT, width=max(1, p(1.4)))
        x, y = pts[0]
        plot.create_oval(x-p(3), y-p(3), x+p(3), y+p(3), fill=theme.ACCENT, outline="")

    def _add_sky_tools(self, bar):
        menu_button = ttk.Menubutton(bar, text="图层", width=4, style="Deck.TMenubutton")
        menu_button.pack(side=tk.RIGHT)
        menu = self.layer_menu = tk.Menu(menu_button, tearoff=False, bg=theme.PANEL, fg=theme.TEXT,
                                         activebackground=theme.ACTIVE, activeforeground=theme.ACCENT)
        menu_button.configure(menu=menu)
        self.layers = {}
        for attr, label in (("show_grid", "地平坐标网格"), ("show_lines", "星座连线"),
                            ("show_names", "星名与星座名"), ("show_plane", "银道面")):
            var = self.layers[attr] = tk.BooleanVar(self, value=getattr(self.chart, attr))
            menu.add_checkbutton(label=label, variable=var, command=self._apply_sky_layers)

    def _apply_sky_layers(self):
        for attr, var in self.layers.items():
            setattr(self.chart, attr, var.get())
        self.chart.request_redraw()

    def _inspect_sky(self, event):
        # A hover is not a selection. Use the chart's current projection and epoch.
        if self.chart._view is None or self.chart._dragging or self.chart._redraw_pending:
            return
        ray = self.chart._pointer_world(event.x, event.y)
        if ray[2] < 0:
            self.pointer_var.set(self._pointer_hint)
            return
        az, el = sp.vec_to_azel(ray)
        ra, dec = sp.vec_to_radec(self.chart.H.T @ ray)
        self.pointer_var.set(f"Az {az:.2f}°   El {el:.2f}°    RA {ra/15:.3f}h   Dec {dec:+.2f}°")

    def _copy_diagnostics_address(self) -> None:
        diagnostics = getattr(self.master, "diagnostics", None)
        if diagnostics is None:
            detail = getattr(self.master, "diagnostics_start_error", None)
            messagebox.showwarning("AI 诊断", detail or "本机诊断接口未启动。", parent=self)
            return
        self.clipboard_clear()
        self.clipboard_append(diagnostics.status_url)
        self._log("已复制本机 AI 诊断地址。")

    def _build_chart(self) -> None:
        left = ttk.Frame(self, style="App.TFrame")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_kstars_toolbar(left)
        bar = ttk.Frame(left, style="Bar.TFrame", padding=(theme.px(12), theme.px(7)))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(bar, text="快速定位", style="Muted.TLabel").pack(side=tk.LEFT)
        cat = sky_scene.catalog()
        # Bright stars with a Chinese name, brightest first (catalog order).
        self._quick = [i for i in range(len(cat.star_mag))
                       if cat.star_label[i] and cat.star_mag[i] <= QUICK_PICK_MAG]
        self.quick_combo = ttk.Combobox(
            bar, textvariable=self.quick_var, state="readonly", width=16,
            values=[f"{cat.star_label[i]}  {cat.star_mag[i]:.1f}等" for i in self._quick])
        self.quick_combo.pack(side=tk.LEFT, padx=(theme.px(6), theme.px(10)))
        self.quick_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_quick_pick())
        actions = (("视野→天线", self._view_antenna), ("视野→目标", self._view_target))
        if self.observatory:
            actions = (("全天", lambda: self.chart.reset_view()),
                       ("居中天线", self._view_antenna), ("居中目标", self._view_target))
        else:
            actions += (("朝南", lambda: self.chart.set_view(180.0, 30.0)),
                        ("天顶", lambda: self.chart.set_view(self.chart.az0, sky_chart.EL_MAX)))
        actions += (("射电源", self._open_radio_sources),)
        for text, command in actions:
            ttk.Button(bar, text=text, command=command,
                       style="Tool.TButton" if self.observatory else "Small.TButton").pack(
                side=tk.LEFT, padx=(0, theme.px(4)))
        if not self.observatory:
            ttk.Button(bar, text="天线转向视野中心", command=self._goto_view_center,
                       style="Small.TButton").pack(side=tk.RIGHT)

        options = dict(site=lambda: (self._site_lat(), self._site_lon()),
                       on_select=self._on_chart_pick, on_goto=self._on_sky_goto)
        if self.observatory:
            from dss_sky_chart import DssSkyChart
            from kstars_workspace import bundle_root
            self.chart = DssSkyChart(left, texture_path=bundle_root() / "DSS2_J2000.jpg", **options)
            self._add_sky_tools(bar)
        else:
            self.chart = sky_chart.SkyChart(left, **options)
        strip = ttk.Frame(left, padding=(theme.px(10), theme.px(7)))
        strip.pack(side=tk.BOTTOM, fill=tk.X)
        self.pose_status = tk.StringVar(value="天线未连接")
        self.pose_delta = tk.StringVar(value="请选择目标")
        if self.observatory:
            self._pointer_hint = "单击选择    双击居中    滚轮缩放    拖动旋转"
            self.pointer_var = tk.StringVar(self, value=self._pointer_hint)
            self.sidereal = tk.StringVar(self, value="LST  --:--")
            ttk.Label(strip, textvariable=self.sidereal, font=(theme.MONO_FONT, 10),
                      foreground=theme.ACCENT).pack(side=tk.RIGHT)
            ttk.Label(strip, textvariable=self.pointer_var, style="Muted.TLabel").pack(side=tk.LEFT)
            self.chart.bind("<Motion>", self._inspect_sky, add="+")
            for event in ("<Leave>", "<Configure>", "<MouseWheel>", "<ButtonPress-1>"):
                self.chart.bind(event, lambda _e: self.pointer_var.set(self._pointer_hint), add="+")
        else:
            ttk.Label(strip, textvariable=self.pose_delta, style="Section.TLabel").pack(side=tk.RIGHT)
            ttk.Label(strip, textvariable=self.pose_status).pack(side=tk.LEFT)
            ttk.Button(strip, text="观测队列", style="Small.TButton",
                       command=self._open_observation_queue).pack(side=tk.LEFT, padx=theme.px(10))
        self.chart.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        if self.observatory:
            return
        try:
            az, el, fov = (float(v) for v in self._cfg["view"])
            self.chart.set_view(az, el, fov)
        except (TypeError, ValueError):
            pass

    # ---------- right panel ----------
    def _build_panel(self) -> None:
        pad = theme.px(8)
        gap = (theme.px(6), 0)
        shell = ttk.Frame(self)
        shell.pack(side=tk.RIGHT, fill=tk.Y)
        if self.observatory:
            self._build_readouts(shell)
            tk.Frame(self, bg=theme.BORDER, width=1).pack(side=tk.RIGHT, fill=tk.Y)
            style = ttk.Style(self)
            style.configure("Workspace.TNotebook", background=theme.INK, borderwidth=0,
                            tabmargins=0, bordercolor=theme.INK, lightcolor=theme.INK, darkcolor=theme.INK)
            style.layout("Workspace.TNotebook.Tab", [
                ("Notebook.padding", {"sticky": "nswe", "children": [
                    ("Notebook.focus", {"sticky": "nswe", "children": [
                        ("Notebook.label", {"sticky": ""})]})]})])
            style.configure("Workspace.TNotebook.Tab", padding=(theme.px(15), theme.px(8)),
                            font=(theme.UI_FONT, 9, "bold"), background=theme.INK, foreground=theme.MUTED)
            style.map("Workspace.TNotebook.Tab",
                      padding=[("selected", (theme.px(15), theme.px(8)))],
                      background=[("selected", theme.ACTIVE), ("active", theme.HOVER)],
                      foreground=[("selected", theme.ACCENT), ("active", theme.TEXT)],
                      expand=[("selected", (0, 0, 0, 0))])
            scrollbar_style = "Workspace.Vertical.TScrollbar"
            style.configure(scrollbar_style, background=theme.BORDER, troughcolor=theme.BG,
                            lightcolor=theme.BORDER, darkcolor=theme.BORDER,
                            bordercolor=theme.PANEL, arrowcolor=theme.MUTED)
            style.map(scrollbar_style, background=[("active", theme.HOVER)])
            tabs = self._workspace_tabs = ttk.Notebook(shell, style="Workspace.TNotebook")
            tabs.pack(fill=tk.BOTH, expand=True)
            tabs.enable_traversal()
            pages = [theme.ScrollableControls(tabs, 354, scrollbar_style=scrollbar_style) for _ in range(4)]
            for page, label in zip(pages, ("目标指向", "设备连接", "标定", "扫描")):
                tabs.add(page, text=label)
            panel, devices, calibration, scan = (page.content for page in pages)
            body = tabs
            wrap = theme.px(314)
        else:
            pages = [theme.ScrollableControls(shell, 290, fit_width=True)]
            pages[0].pack(fill=tk.BOTH, expand=True)
            panel = devices = calibration = scan = pages[0].content
            body = pages[0]
            wrap = theme.px(260)
        self._panel_canvas = pages[0].canvas
        self._panel_content = panel

        site = ttk.LabelFrame(calibration, text="观测点", padding=theme.px(6))
        site.pack(fill=tk.X)
        for col, (label, var) in enumerate((("纬度", self.lat_var), ("经度", self.lon_var))):
            ttk.Label(site, text=label).grid(row=0, column=2 * col, sticky="w", padx=(0, theme.px(3)))
            ttk.Entry(site, textvariable=var, width=9).grid(row=0, column=2 * col + 1, sticky="ew",
                                                             padx=(0, theme.px(6)))
        ttk.Label(site, text="海拔 m").grid(row=1, column=0, sticky="w", pady=(theme.px(4), 0))
        ttk.Entry(site, textvariable=self.alt_var, width=9).grid(row=1, column=1, sticky="ew",
                                                                  pady=(theme.px(4), 0))
        ttk.Button(site, text="保存", command=self._save_site, style="Small.TButton").grid(
            row=1, column=2, columnspan=2, sticky="ew", pady=(theme.px(4), 0))

        cal = ttk.LabelFrame(calibration, text="天空标定（实际对准后记录）", padding=theme.px(6))
        cal.pack(fill=tk.X, pady=gap)
        self._cal_widgets = []
        mode = ttk.Combobox(cal, textvariable=self.cal_mode_var, state='readonly',
                            values=('单点零偏', '追加多点样本', '独立验证点'), width=22)
        mode.pack(fill=tk.X, pady=(0, theme.px(3)))
        self._cal_widgets.append(mode)
        ttk.Label(cal, text='先人工微调对准，再点下方按钮。自动转向不等于校准。',
                  style='Muted.TLabel', wraplength=wrap).pack(anchor='w')
        sun_btn = ttk.Button(cal, text="太阳校准（天线对准太阳后点）", command=self._calibrate_sun)
        sun_btn.pack(fill=tk.X)
        self._cal_widgets.append(sun_btn)
        polaris_btn = ttk.Button(cal, text="北极星校准（对准北极星后点·夜间可用）",
                                 command=self._calibrate_polaris)
        polaris_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        self._cal_widgets.append(polaris_btn)
        sel_btn = ttk.Button(cal, text="选中亮星校准（对准后在星图选中它）",
                             command=self._calibrate_selected_star)
        sel_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        self._cal_widgets.append(sel_btn)
        row = ttk.Frame(cal)
        row.pack(fill=tk.X, pady=(theme.px(4), 0))
        ttk.Label(row, text="手动 Az").pack(side=tk.LEFT)
        self.cal_az_var = tk.StringVar()
        self.cal_el_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.cal_az_var, width=6).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Label(row, text="El").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.cal_el_var, width=6).pack(side=tk.LEFT, padx=theme.px(3))
        man_btn = ttk.Button(cal, text="把当前 pan/tilt 标定为以上 Az/El",
                             command=self._calibrate_manual)
        man_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        view_btn = ttk.Button(cal, text="把当前 pan/tilt 标定为视野中心",
                              command=self._calibrate_view_center)
        view_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        sign_row = ttk.Frame(cal)
        sign_row.pack(fill=tk.X, pady=(theme.px(2), 0))
        az_chk = ttk.Checkbutton(sign_row, text="pan+ = 方位+", variable=self.az_sign_var,
                                 command=self._sign_changed)
        az_chk.pack(side=tk.LEFT)
        el_chk = ttk.Checkbutton(sign_row, text="tilt+ = 仰角+", variable=self.el_sign_var,
                                 command=self._sign_changed)
        el_chk.pack(side=tk.LEFT, padx=(theme.px(8), 0))
        self._cal_widgets += [man_btn, view_btn, az_chk, el_chk]
        for text, var in [('右转指令使 pan 读数增加', self.pan_drive_var),
                          ('上转指令使 tilt 读数增加', self.tilt_drive_var)]:
            chk = ttk.Checkbutton(cal, text=text, variable=var, command=self._drive_changed)
            chk.pack(anchor='w')
            self._cal_widgets.append(chk)
        ttk.Label(cal, text='先用低速短按方向键观察读数，再核对上面四个方向设置。',
                  style='Muted.TLabel', wraplength=wrap).pack(anchor='w')
        fit_btn = ttk.Button(cal, text='拟合并启用多点模型（至少 4 点）', command=self._fit_pointing_model)
        fit_btn.pack(fill=tk.X, pady=(theme.px(4), 0))
        manage_btn = ttk.Button(cal, text='查看 / 移除校准点与验证点', command=self._show_calibration_points)
        manage_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        fallback_btn = ttk.Button(cal, text='停用多点，恢复单点零偏', command=self._disable_pointing_model)
        fallback_btn.pack(fill=tk.X, pady=(theme.px(2), 0))
        self._cal_widgets += [fit_btn, manage_btn, fallback_btn]
        ttk.Label(cal, textvariable=self.cal_points_var, style='Muted.TLabel', wraplength=wrap).pack(anchor='w')
        self._refresh_calibration_summary()
        self._cal_locked = False
        ttk.Label(cal, textvariable=self.status_var, style="Muted.TLabel",
                  wraplength=wrap).pack(anchor="w", pady=(theme.px(3), 0))

        live = ttk.LabelFrame(panel, text="天线反馈" if self.observatory else "实时指向", padding=theme.px(7))
        live.pack(fill=tk.X, pady=gap)
        if self.observatory:
            self.live_equatorial = tk.StringVar(self, value="尚无有效指向")
            ttk.Label(live, textvariable=self.live_equatorial, font=(theme.MONO_FONT, 11)).pack(anchor="w")
        else:
            ttk.Label(live, textvariable=self.point_var, style="MetricValue.TLabel").pack(anchor="w")
        ttk.Label(live, textvariable=self.raw_var, style="Muted.TLabel").pack(anchor="w")
        self.doppler_var = tk.StringVar(value="")
        ttk.Label(live, textvariable=self.doppler_var, style="Muted.TLabel",
                  wraplength=wrap).pack(anchor="w", pady=(theme.px(2), 0))

        conn = ttk.LabelFrame(devices, text="云台连接", padding=theme.px(6))
        conn.pack(fill=tk.X, pady=gap)
        conn.columnconfigure(1, weight=1)
        ttk.Label(conn, text="方式").grid(row=0, column=0, sticky="w")
        self.transport_combo = ttk.Combobox(
            conn, textvariable=self.transport_var, width=14,
            values=("RK3562 (adb)", "本地 COM"), state="readonly")
        self.transport_combo.grid(row=0, column=1, sticky="ew")
        self.transport_combo.bind("<<ComboboxSelected>>", lambda _e: self._transport_changed())
        ttk.Label(conn, text="COM 口").grid(row=1, column=0, sticky="w", pady=(theme.px(3), 0))
        self.com_entry = ttk.Entry(conn, textvariable=self.com_port_var, width=9)
        self.com_entry.grid(row=1, column=1, sticky="ew", pady=(theme.px(3), 0))
        self._transport_changed()
        btns = ttk.Frame(conn)
        btns.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(theme.px(4), 0))
        self.connect_btn = ttk.Button(btns, text="连接", command=self._connect, style="Accent.TButton")
        self.connect_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(btns, text="断开", command=self._disconnect).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(theme.px(4), 0))
        if not self._cfg['hardware_limits_only']:
            ttk.Button(btns, text="清除限位", command=self._reset_pan_limits).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(theme.px(4), 0))

        jog = ttk.LabelFrame(panel, text="手动微调（按住即动，松开即停）", padding=theme.px(6))
        jog.pack(fill=tk.X, pady=gap)
        spd = ttk.Frame(jog)
        spd.pack(fill=tk.X)
        ttk.Label(spd, text="速度").pack(side=tk.LEFT)
        self.jog_speed_var = tk.StringVar(value="10")
        ttk.Entry(spd, textvariable=self.jog_speed_var, width=4).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Label(spd, text="1-63", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Label(jog, text=f"有效速度下限：水平 {self._cfg['pan_min_speed']} / 俯仰 {self._cfg['tilt_min_speed']}",
                  style="Muted.TLabel").pack(anchor='w')
        tilt_limits = configured_tilt_limits(self._cfg)
        if tilt_limits is None:
            travel_text = '行程限位：硬件'
        else:
            lo, hi = tilt_limits
            low, high = self._pan_limits.get('low'), self._pan_limits.get('high')
            pan_text = f"{low:g}～{high:g}°" if None not in (low, high) else "未设完整限位"
            travel_text = f"编码器行程  水平 {pan_text}   俯仰 {lo:g}～{hi:g}°"
        ttk.Label(jog,text=travel_text,
                  style='Muted.TLabel',wraplength=wrap).pack(anchor='w')
        jog_pad = ttk.Frame(jog)
        jog_pad.pack(anchor="center" if self.observatory else "w", pady=(theme.px(5), 0))
        self._jog_pad = jog_pad
        for text, mask, r, c in (("↑", ptd.CMD_UP, 0, 1), ("←", ptd.CMD_LEFT, 1, 0),
                                 ("■", 0, 1, 1), ("→", ptd.CMD_RIGHT, 1, 2),
                                 ("↓", ptd.CMD_DOWN, 2, 1)):
            b = ttk.Button(jog_pad, text=text, width=6 if self.observatory else 3,
                           style="TButton" if self.observatory else "Small.TButton")
            b.grid(row=r, column=c, padx=theme.px(2), pady=theme.px(1), sticky="nsew")
            if mask:
                b.bind("<ButtonPress-1>", lambda _e, m=mask: self._jog_press(m))
                b.bind("<ButtonRelease-1>", lambda _e, m=mask: self._jog_release(m))
            else:
                b.configure(command=self._jog_stop)

        goto = ttk.LabelFrame(panel, text="指向控制", padding=theme.px(6))
        if self.observatory:
            goto.pack(before=live, fill=tk.X)
        else:
            goto.pack(fill=tk.X, pady=gap)
        if self.observatory:
            self.object_name = tk.StringVar(self, value="未选择观测目标")
            self.object_coords = tk.StringVar(self, value="在星图中选取天体，或使用快速定位")
            self.object_visibility = tk.StringVar(self)
            heading = ttk.Frame(goto)
            heading.pack(fill=tk.X, pady=(0, theme.px(5)))
            self.visibility_label = ttk.Label(heading, textvariable=self.object_visibility)
            self.visibility_label.pack(side=tk.RIGHT)
            ttk.Label(heading, textvariable=self.object_name, font=(theme.UI_FONT, 13, "bold"),
                      wraplength=theme.px(214)).pack(side=tk.LEFT, anchor="w")
            ttk.Label(goto, textvariable=self.object_coords, style="MetricValue.TLabel").pack(anchor="w")
            self._make_altitude_plot(goto)
        else:
            ttk.Label(goto, textvariable=self.target_var, wraplength=wrap).pack(anchor="w")
        self.goto_btn = ttk.Button(goto, text="转向此目标", command=self._goto_selected,
                                   state=tk.DISABLED, style="Accent.TButton")
        self.goto_btn.pack(fill=tk.X, pady=(theme.px(4), 0))
        self.track_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            goto, text="跟踪选中目标（漂移超 1° 自动转向）",
            variable=self.track_var, command=self._tracking_changed,
        ).pack(anchor="w", pady=(theme.px(2), 0))

        survey = ttk.LabelFrame(scan, text="巡天扫描", padding=theme.px(6))
        survey.pack(fill=tk.X, pady=gap)
        row1 = ttk.Frame(survey)
        row1.pack(fill=tk.X)
        ttk.Label(row1, text="银经起°").pack(side=tk.LEFT)
        self.survey_l1_var = tk.StringVar(value="0")
        ttk.Entry(row1, textvariable=self.survey_l1_var, width=7).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Label(row1, text="止°").pack(side=tk.LEFT)
        self.survey_l2_var = tk.StringVar(value="180")
        ttk.Entry(row1, textvariable=self.survey_l2_var, width=7).pack(side=tk.LEFT, padx=theme.px(3))
        row2 = ttk.Frame(survey)
        row2.pack(fill=tk.X, pady=(theme.px(3), 0))
        ttk.Label(row2, text="银纬°").pack(side=tk.LEFT)
        self.survey_b_var = tk.StringVar(value="0")
        ttk.Entry(row2, textvariable=self.survey_b_var, width=7).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Label(row2, text="点数").pack(side=tk.LEFT)
        self.survey_n_var = tk.StringVar(value="8")
        ttk.Entry(row2, textvariable=self.survey_n_var, width=5).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Label(row2, text="驻留s").pack(side=tk.LEFT)
        self.survey_dwell_var = tk.StringVar(value="120")
        ttk.Entry(row2, textvariable=self.survey_dwell_var, width=6).pack(side=tk.LEFT, padx=theme.px(3))
        self.survey_btn = ttk.Button(survey, text="开始扫描", style="Accent.TButton",
                                     command=self._survey_start)
        self.survey_btn.pack(fill=tk.X, pady=(theme.px(4), 0))
        prow = ttk.Frame(survey)
        prow.pack(fill=tk.X)
        self.survey_pair_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(prow, text="每点配对 OFF 参考", variable=self.survey_pair_var).pack(side=tk.LEFT)
        ttk.Label(prow, text="偏移°").pack(side=tk.LEFT, padx=(theme.px(6), 0))
        self.survey_off_var = tk.StringVar(value="5")
        ttk.Entry(prow, textvariable=self.survey_off_var, width=4).pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Button(survey, text="查看结果", style="Small.TButton",
                   command=self.open_survey_viewer).pack(fill=tk.X, pady=(theme.px(2), 0))
        self.survey_var = tk.StringVar(value="沿银道逐点转向并记录辐射计均值")
        ttk.Label(survey, textvariable=self.survey_var, style="Muted.TLabel",
                  wraplength=wrap).pack(anchor="w", pady=(theme.px(3), 0))

        if self.observatory:
            self.scan_source_var = tk.StringVar(value="采集窗口未打开")
            ttk.Label(scan, textvariable=self.scan_source_var, style="Muted.TLabel").pack(before=survey, anchor="w")
        self._build_beam_controls(scan,gap,wrap)
        self._build_observation_controls(scan,gap,wrap)
        if self.observatory:
            preview = ttk.Frame(panel, padding=(theme.px(7), theme.px(9)))
            preview.pack(fill=tk.X)
            ttk.Button(preview, text="打开观测队列", style="Tool.TButton",
                       command=self._open_observation_queue).pack(side=tk.RIGHT)
            ttk.Label(preview, textvariable=self.observation_summary, wraplength=theme.px(192),
                      style="Muted.TLabel").pack(side=tk.LEFT)
        self._build_telescope_controls(devices,gap,wrap)
        sched = ttk.LabelFrame(scan, text="定时任务", padding=theme.px(6))
        sched.pack(fill=tk.X, pady=gap)
        srow = ttk.Frame(sched)
        srow.pack(fill=tk.X)
        ttk.Label(srow, text="时刻").pack(side=tk.LEFT)
        self.sched_time_var = tk.StringVar(value="21:00")
        ttk.Entry(srow, textvariable=self.sched_time_var, width=6).pack(
            side=tk.LEFT, padx=theme.px(3))
        ttk.Label(srow, text="动作").pack(side=tk.LEFT)
        self.sched_action_var = tk.StringVar(value="开始巡天")
        ttk.Combobox(srow, textvariable=self.sched_action_var, width=9,
                     values=("开始巡天", "停止巡天", "全部停止"),
                     state="readonly").pack(side=tk.LEFT, padx=theme.px(3))
        ttk.Button(sched, text="添加/更新", style="Small.TButton",
                   command=self._sched_add).pack(fill=tk.X, pady=(theme.px(2), 0))
        ttk.Button(sched, text="删除该时刻", style="Small.TButton",
                   command=self._sched_delete).pack(fill=tk.X, pady=(theme.px(2), 0))
        self.sched_var = tk.StringVar(value="无定时任务")
        ttk.Label(sched, textvariable=self.sched_var, style="Muted.TLabel",
                  wraplength=wrap).pack(anchor="w", pady=(theme.px(3), 0))
        # Motion controls stay visible even when the user scrolls to the log.
        btn_row = ttk.Frame(shell, padding=(theme.px(8), theme.px(4)))
        btn_row.pack(side=tk.BOTTOM, fill=tk.X, before=body)
        self.stop_btn = ttk.Button(btn_row, text="停止", command=self._stop_all, style="Danger.TButton")
        self.stop_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(btn_row, text="回中", command=self._home).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(theme.px(4), 0))
        ttk.Button(btn_row, text="取消闭环", command=self._cancel_goto).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(theme.px(4), 0))

        if self.observatory:
            # A fixed status area prevents a new message from resizing the chart.
            log = ttk.Frame(shell, height=theme.px(48), padding=(pad, theme.px(4)))
            log.pack(side=tk.BOTTOM, fill=tk.X, before=body)
            log.pack_propagate(False)
            ttk.Label(log, textvariable=self.log_var, wraplength=wrap, style="Muted.TLabel").pack(anchor="nw")
        else:
            log = ttk.LabelFrame(panel, text="日志", padding=theme.px(6))
            log.pack(fill=tk.BOTH, expand=True, pady=gap)
            ttk.Label(log, textvariable=self.log_var, wraplength=wrap, style="Muted.TLabel").pack(anchor="nw")

        # Widget-local bindings run before ttk's class bindings, so wheeling
        # over a closed combobox scrolls instead of changing a setting.
        for page in pages:
            page.bind_controls()

    def _set_workspace_source(self, spectrum) -> None:
        self.spectrum = spectrum
        if self.observatory:
            self.scan_source_var.set("采集窗口未打开" if spectrum is None else f"采样源：通道 {spectrum.slot + 1}")

    # ---------- helpers ----------
    def _site_lat(self) -> float:
        try:
            return max(-90.0, min(90.0, float(self.lat_var.get())))
        except ValueError:
            return DEFAULT_SITE[0]

    def _site_lon(self) -> float:
        try:
            return float(self.lon_var.get())
        except ValueError:
            return DEFAULT_SITE[1]

    def _log(self, msg: str) -> None:
        self.log_var.set(f"[{time.strftime('%H:%M:%S')}] {msg}")
        diagnostics = getattr(self.master, "diagnostics", None)
        if diagnostics is not None:
            diagnostics.record("pointing", "log", msg)

    def diagnostics_snapshot(self) -> dict:
        """Report the last observed pointing state; never query or move the mount."""
        target = None
        selected = self._selected
        if selected is not None:
            az, el = self._target_azel(selected)
            target = {"name": selected.get("name"), "kind": selected.get("kind"),
                      "az_deg": az, "el_deg": el, "above_horizon": el > 0}

        connected = self.ptz is not None and self.ptz.connected
        latest = self._last_ptz if connected else None
        feedback = None
        if latest is not None:
            pan, tilt = latest["pan"], latest["tilt"]
            now = time.time()
            age = now - latest["t"]
            issue = pm.feedback_issue(latest, now, READING_STALE_S)
            current = None if issue else self._az_el_from_pan_tilt(pan, tilt)
            feedback = {"pan_deg": pan, "tilt_deg": tilt, "age_seconds": round(age, 3),
                        "stale": bool(issue), "sampled_at_unix": latest["t"],
                        "mapped": {"az_deg": current[0], "el_deg": current[1]} if current else None}

        scan = {"type": None, "phase": "idle", "point_index": None, "point_count": None}
        if self._survey is not None:
            active = self._survey
            scan.update(type=active.get("type", "survey"), phase=active.get("phase", "unknown"))
            if scan["type"] == "observation_queue" and self._observation_engine is not None:
                engine = self._observation_engine
                scan.update(phase=engine.state, point_index=engine.index, point_count=len(engine.jobs))
            else:
                index = active.get("index", active.get("i", -1))
                scan.update(point_index=None if index < 0 else index,
                            point_count=len(active.get("points", active.get("queue", ()))))

        model = self._cfg.get("pointing_model")
        hardware_limits = self._cfg.get('hardware_limits_only') is True
        return {
            "connected": bool(connected), "target": target, "feedback": feedback, "scan": scan,
            "active_channel_slot": self.spectrum.slot if self.spectrum is not None else None,
            "goto_in_progress": self._goto_busy(), "goto_result": self._goto_state,
            "tracking": bool(self.track_var.get()),
            "manual_motion_active": bool(getattr(self, "_jog_mask", 0) or
                (getattr(self, "_jog_thread", None) and self._jog_thread.is_alive())),
            "external_control_active": bool(getattr(self, "_mount_external_active", False)),
            "mcp_motion_fault": getattr(self, "_mcp_motion_fault", None),
            "calibration": {
                "mode": "multi_point" if model else "single_point" if self._calibrated() else "none",
                "reference": None if model else calibration_reference(self._cfg),
                "geometry": {key: self._cfg.get(key) for key in CAL_REFERENCE_KEYS + ("pointing_model",)},
                "samples": len(self._cfg["calibration_samples"]),
                "validation_samples": len(self._cfg["validation_samples"]),
                "fit_rms_deg": model["rms_deg"] if model else None,
                "travel_limit_mode": "hardware" if hardware_limits else "software",
                "encoder_limits_deg": None if hardware_limits else {
                    "pan_low": self._pan_limits["low"], "pan_high": self._pan_limits["high"],
                    "tilt_min": self._cfg["tilt_min"], "tilt_max": self._cfg["tilt_max"]},
            },
        }

    def _save_site(self) -> None:
        try:
            self._cfg["lat"] = float(self.lat_var.get())
            self._cfg["lon"] = float(self.lon_var.get())
            self._cfg["alt"] = float(self.alt_var.get())
        except ValueError:
            messagebox.showerror("观测点", "纬度/经度/海拔必须是数字", parent=self)
            return
        self._save_cfg()
        self.chart.refresh_time()
        self._refresh_calibration_summary()
        self._log("观测点已保存，星图已按新位置重算")

    def _sign_changed(self) -> None:
        self._cfg["az_sign"] = 1 if self.az_sign_var.get() else -1
        self._cfg["el_sign"] = 1 if self.el_sign_var.get() else -1
        self._cfg['pointing_model'] = None
        self._save_cfg()
        self._last_ptz = None           # re-map the current reading
        self._last_track_azel = None
        self._refresh_calibration_summary()
        self._log('轴方向已更新，多点模型已停用；核对方向后重新拟合。')

    def _drive_changed(self):
        self._cfg['pan_drive_sign'] = 1 if self.pan_drive_var.get() else -1
        self._cfg['tilt_drive_sign'] = 1 if self.tilt_drive_var.get() else -1
        self._save_cfg()
        self._last_track_azel = None
        self._log('已更新转向指令与编码器增减方向的关系。')

    # ---------- calibration ----------
    def _az_el_from_pan_tilt(self, pan: float, tilt: float):
        return az_el_from_pan_tilt(self._cfg, pan, tilt)

    def _pan_tilt_from_az_el(self, az: float, el: float):
        return pan_tilt_from_az_el(self._cfg, az, el)

    def _calibrated(self) -> bool:
        return self._cfg.get("pan_c") is not None or self._cfg.get('pointing_model') is not None

    def _calibration_status(self):
        audit = pm.audit(self._cfg)
        if audit['level'] == 'validated':
            return (f"多点已验证：{audit['calibration_count']} 个校准点，"
                    f"独立验证 RMS {audit['validation_rms_deg']:.2f}°，"
                    f"最大 {audit['validation_max_deg']:.2f}°")
        if audit['level'] == 'candidate':
            return (f"多点候选：{audit['calibration_count']} 个校准点，"
                    '尚无足够独立验证；当前精度未确认')
        if audit['level'] == 'needs_review':
            return (f"多点待复核：{audit['calibration_count']} 个校准点，"
                    f"独立验证 {audit['validation_count']} 个；覆盖或误差未达标")
        if audit['level'] == 'single_point':
            reference = calibration_reference(self._cfg)
            if reference is not None:
                return f"单点标定基准：{reference['target']}"
            return '单点已标定；真实指向需通过多点独立验证'
        return '未标定：请先实际对准目标'

    def _refresh_calibration_summary(self):
        audit = pm.audit(self._cfg)
        coverage = audit['coverage']
        text = (f"校准 {audit['calibration_count']} 点，独立验证 {audit['validation_count']} 点；"
                f"方位覆盖 {coverage['pan_span_deg']:.0f}°，俯仰跨度 {coverage['tilt_span_deg']:.0f}°。")
        if audit['fit_rms_deg'] is not None:
            text += f" 拟合 RMS {audit['fit_rms_deg']:.2f}°（仅表示校准点内部一致性）。"
        if audit['validation_rms_deg'] is not None:
            text += (f" 独立验证 RMS {audit['validation_rms_deg']:.2f}°，"
                     f"最大 {audit['validation_max_deg']:.2f}°。")
        if audit['issues']:
            text += ' 待处理：' + '；'.join(audit['issues'][:2]) + '。'
        elif audit['level'] == 'validated':
            text += ' 独立验证达到当前门槛。'
        self.cal_points_var.set(text)
        self.status_var.set(self._calibration_status())

    def _confirm_alignment(self, title, label):
        if self._goto_busy() or self._jog_mask or self.track_var.get() or self._survey is not None:
            messagebox.showerror(title, '请先停止转向、手动移动、跟踪和巡天，再记录实际对准的位置。', parent=self)
            return False
        return messagebox.askyesno(title,
            f'天线是否已经实际对准 {label}，并停止移动？\n'
            '请依据瞄准、已知方向或射电扫描确认。程序自动转向和星图光标不能作为对准证据。', parent=self)

    def _record_alignment(self, latest, az, el, label):
        if not all(_finite(v) for v in (latest['pan'], latest['tilt'], az, el)) or not 0 <= el <= 90:
            messagebox.showerror('标定', '角度必须为有限数，天空仰角范围为 0~90°', parent=self)
            return
        mode = self.cal_mode_var.get()
        if mode == '单点零偏':
            self._apply_calibration(latest['pan'], latest['tilt'], az, el, label)
        else:
            key = 'validation_samples' if mode == '独立验证点' else 'calibration_samples'
            self._cfg.setdefault(key, []).append(dict(pan=latest['pan'], tilt=latest['tilt'],
                az=az % 360, el=el, label=label, utc=_utc_now().isoformat()))
            if key == 'calibration_samples':
                # A newly appended fit point invalidates the active model until
                # the user explicitly refits it. Keeping the old model active
                # would silently ignore the new measurement during goto.
                self._cfg['pointing_model'] = None
            self._save_cfg()
            self._refresh_calibration_summary()
            self._log(f'{mode}已记录：{label}。' + ('多点模型已停用，请重新拟合。' if key == 'calibration_samples' else '不参与拟合。'))

    def _fit_pointing_model(self):
        if self._goto_busy() or self._jog_mask or self.track_var.get() or self._survey is not None:
            messagebox.showerror('多点拟合', '请先停止转向、跟踪和巡天。', parent=self)
            return
        try:
            model = pm.fit(self._cfg.get('calibration_samples', []), self._cfg['az_sign'], self._cfg['el_sign'])
        except ValueError as exc:
            messagebox.showerror('多点拟合未启用', str(exc), parent=self)
            return
        self._cfg['pointing_model'] = model
        self._save_cfg()
        self._last_ptz = self._last_track_azel = None
        self._refresh_calibration_summary()
        self._log('多点模型已启用。请用未参加拟合的目标记录独立验证点。')

    def _disable_pointing_model(self):
        if self._goto_busy() or self._jog_mask or self.track_var.get() or self._survey is not None:
            return
        self._cfg['pointing_model'] = None
        self._save_cfg()
        self._last_ptz = self._last_track_azel = None
        self._refresh_calibration_summary()
        self._log('已停用多点模型，恢复保存的单点零偏；样本保留。')

    def _show_calibration_points(self):
        win = tk.Toplevel(self)
        theme.style_window(win)
        win.title('校准点与独立验证点')
        win.geometry(f'{theme.px(760)}x{theme.px(420)}')
        rows = []
        listing = tk.Listbox(win, bg=theme.PANEL, fg=theme.TEXT, font=(theme.MONO_FONT, theme.px(10)))
        listing.pack(fill=tk.BOTH, expand=True, padx=theme.px(8), pady=theme.px(8))
        def refresh():
            rows.clear()
            listing.delete(0, tk.END)
            for key, kind in [('calibration_samples', '校准'), ('validation_samples', '验证')]:
                for i, p in enumerate(self._cfg.get(key, [])):
                    predicted = az_el_from_pan_tilt(self._cfg, p['pan'], p['tilt'])
                    error = f'{pm.separation(*predicted, p["az"], p["el"]):.2f}°' if predicted else '--'
                    rows.append((key, p))
                    listing.insert(tk.END, f'{kind} {i+1:2d} {p["label"]}  pan {p["pan"]:.2f} tilt {p["tilt"]:.2f}  当前残差 {error}')
        def remove():
            if self._goto_busy() or self._jog_mask or self.track_var.get() or self._survey is not None:
                return
            selected = listing.curselection()
            if not selected:
                return
            key, record = rows[selected[0]]
            if not remove_calibration_sample(self._cfg, key, record):
                refresh()
                return
            if key == 'calibration_samples':
                self._last_ptz = self._last_track_azel = None
            self._save_cfg()
            self._refresh_calibration_summary()
            refresh()
        ttk.Label(win, text='验证点不参加拟合。移除校准点会停用多点模型，需重新拟合。').pack(anchor='w', padx=theme.px(8))
        ttk.Button(win, text='移除选中记录', command=remove).pack(anchor='e', padx=theme.px(8), pady=theme.px(8))
        refresh()

    def _ptz_reading(self, title: str):
        if self.ptz is None or not self.ptz.connected:
            messagebox.showerror(title, "请先连接云台", parent=self)
            return None
        reading = self.ptz.latest
        issue = pm.feedback_issue(reading, time.time(), READING_STALE_S)
        if issue:
            messagebox.showerror(title, f"云台{issue}，请等待有效读数后再标定", parent=self)
            return None
        return reading

    def _calibrate_sun(self) -> None:
        latest = self._ptz_reading("太阳校准")
        if latest is None:
            return
        if not self._confirm_alignment('太阳校准', '太阳（天线射电波束中心）'):
            return
        latest = self._ptz_reading('太阳校准')
        if latest is None:
            return
        jd = am.julian_day(_utc_now())
        az, el = am.ra_dec_to_alt_az(*am.sun_ra_dec(jd), self._site_lat(),
                                     am.lst_deg(jd, self._site_lon()))
        if el <= 0:
            messagebox.showerror("太阳校准", f"太阳在地平线下（El {el:.1f}°），无法校准",
                                 parent=self)
            return
        self._record_alignment(latest, az, el, f"太阳 Az {az:.1f}° El {el:.1f}°")

    def _polaris_radec(self) -> tuple[float, float]:
        """Polaris (RA/Dec) from the star catalog."""
        cat = sky_scene.catalog()
        for i, label in enumerate(cat.star_label):
            if label == "北极星":
                return float(cat.star_ra[i]), float(cat.star_dec[i])
        return 37.955, 89.264      # fallback: catalog value

    def _polaris_azel(self) -> tuple[float, float]:
        jd = am.julian_day(_utc_now())
        return am.ra_dec_to_alt_az(*self._polaris_radec(), self._site_lat(),
                                   am.lst_deg(jd, self._site_lon()))

    def _calibrate_selected_star(self) -> None:
        """Anchor on any star selected in the chart (generic night anchor)."""
        sel = self._selected
        if sel is None:
            messagebox.showerror("目标校准", "请先在星图里单击选中一个亮星", parent=self)
            return
        self._calibrate_on_target(dict(sel), f"{sel.get('name') or '目标'}校准")

    def _calibrate_polaris(self) -> None:
        """Anchor the calibration on Polaris — circumpolar, night-friendly.

        Polaris never sets for northern sites, so this works at any hour
        without the Sun.  If the gimbal is already calibrated and points
        elsewhere, offer to turn to Polaris first and anchor automatically
        on arrival; otherwise anchor the current pan/tilt to Polaris'
        current Az/El (the user aimed manually)."""
        az, el = self._polaris_azel()
        if el <= 0.0:
            messagebox.showerror(
                "北极星校准",
                f"北极星在地平线下（El {el:.1f}°）——本站在南半球，请改用太阳/手动标定",
                parent=self)
            return
        sel = {"kind": "star", "name": "北极星",
               "ra": self._polaris_radec()[0], "dec": self._polaris_radec()[1]}
        self._calibrate_on_target(sel, "北极星校准")

    def _calibrate_on_target(self, sel: dict, title: str) -> None:
        """Only a user-observed alignment is a measurement, never a go-to."""
        latest = self._ptz_reading(title)
        if latest is None:
            return
        az, el = self._target_azel(sel)
        if el <= 0.0:
            messagebox.showerror(title, f"{sel.get('name')} 在地平线下（El {el:.1f}°）",
                                 parent=self)
            return
        if not self._confirm_alignment(title, sel.get('name') or '目标'):
            return
        latest = self._ptz_reading(title)
        if latest is None:
            return
        az, el = self._target_azel(sel)
        if el <= 0:
            return
        self._record_alignment(latest, az, el, f"{sel.get('name') or '目标'} Az {az:.1f}° El {el:.1f}°")

    def _calibrate_view_center(self) -> None:
        """Anchor the calibration at the chart's view centre.

        Workflow: point the antenna at anything with a known sky position on
        the chart (the Sun, the Moon, a named bright star), drag the sky
        until that object sits at the view centre, then click — the current
        pan/tilt is anchored to the view centre's Az/El.  Mathematically
        identical to the Sun/manual anchors: the single-anchor model has
        exactly two unknowns (pan/tilt offsets), so one point suffices."""
        latest = self._ptz_reading('视野中心标定')
        if latest is None:
            return
        if not self._confirm_alignment('视野中心标定', '视野中心所代表的实际方向'):
            return
        latest = self._ptz_reading('视野中心标定')
        if latest is not None:
            self._record_alignment(latest, float(self.chart.az0), float(self.chart.el0), '视野中心')

    def _calibrate_manual(self) -> None:
        latest = self._ptz_reading("手动标定")
        if latest is None:
            return
        try:
            az = float(self.cal_az_var.get())
            el = float(self.cal_el_var.get())
        except ValueError:
            messagebox.showerror("手动标定", "Az/El 必须是数字", parent=self)
            return
        if not self._confirm_alignment('手动标定', f'Az {az:.1f}° El {el:.1f}°'):
            return
        latest = self._ptz_reading('手动标定')
        if latest is not None:
            self._record_alignment(latest, az, el, f"手动 Az {az:.1f}° El {el:.1f}°")

    def _apply_calibration(self, pan, tilt, az, el, source, *, require_saved=False, reference=None) -> None:
        if self._goto_busy():
            if require_saved:
                raise RuntimeError('转向进行中，请先停止再标定')
            messagebox.showerror("标定", "转向进行中，请先停止再标定", parent=self)
            return
        previous = self._cfg.copy() if require_saved else None
        self._cfg.update(pan_c=pan, tilt_c=tilt, az_c=az, el_c=el)
        self._cfg['pointing_model'] = None
        if reference is None:
            self._cfg.pop('calibration_reference', None)
        else:
            self._cfg['calibration_reference'] = {
                **reference,
                'anchor': {key: self._cfg.get(key) for key in CAL_REFERENCE_KEYS},
            }
        saved = self._save_cfg()
        if saved is False and previous is not None:
            self._cfg.clear()
            self._cfg.update(previous)
            raise OSError('标定未能保存，仍使用原标定')
        self._last_ptz = None
        self._log(f"{'本次会话已标定（未保存）' if saved is False else '已标定'}（{source}）：pan={pan:.2f} tilt={tilt:.2f}")
        self._last_track_azel = None
        self._refresh_calibration_summary()

    # ---------- PTZ connection ----------
    def _transport_changed(self) -> None:
        is_com = self.transport_var.get() == "本地 COM"
        self.com_entry.configure(state=tk.NORMAL if is_com else tk.DISABLED)
        if is_com and not self.com_port_var.get().strip():
            # Prefill with the preferred adapter (COM3 sorts first) so the
            # user does not have to know the port name.
            try:
                guess = ptd.auto_detect()
            except Exception:
                guess = None
            if guess:
                self.com_port_var.set(guess)

    def _connect(self, *, quiet=False) -> None:
        if self.ptz is not None and self.ptz.connected:
            self._log("云台已在连接中，无需重复连接")
            return
        try:
            if self.transport_var.get() == "RK3562 (adb)":
                self.ptz = ptd.AdbPTZ()
                self.ptz.connect()
                self._log("云台已连接（RK3562 adb）")
            else:
                self.ptz = ptd.PTZ()
                port = self.com_port_var.get().strip() or None
                used = self.ptz.connect(port)
                self._cfg["com_port"] = used or ""
                self._log(f"云台已连接（本地 COM，{used}）")
            self._cfg["transport"] = self.transport_var.get()
            self._save_cfg()
            self.connect_btn.configure(state=tk.DISABLED)
        except Exception as exc:
            self.ptz = None
            if quiet:raise
            messagebox.showerror("云台连接", str(exc), parent=self)

    def _release_ptz(self) -> None:
        """End any go-to and close the PTZ; close() sends the final stop."""
        TelescopeLinkMixin._mount_emergency_revoke(self)
        if getattr(self,'_survey',None) is not None and self._survey.get('type')=='observation_queue':
            self._queue_stop()
        if getattr(self,'_survey',None) is not None and self._survey.get('type')=='solar':
            self._beam_stop('disconnected')
        self._jog_mask = 0
        self._goto_stop.set()
        self._pending_cal = None
        jog = self._jog_thread
        if jog is not None and jog.is_alive():
            jog.join(timeout=1.5)
        thread = self._goto_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        if self.ptz is not None:
            try:
                self.ptz.close()
            except Exception:
                pass
        self.ptz = None

    def _disconnect(self) -> None:
        self._release_ptz()
        self.connect_btn.configure(state=tk.NORMAL)
        self._log("云台已断开")

    def _reset_pan_limits(self) -> None:
        """Discard learned stops after a feedback fault or a mount change."""
        if self._goto_busy() or self._jog_mask:
            self._log("清除限位：请先停止云台")
            return
        if self._cfg.get('travel_profile_source'):
            self._log('当前使用实测行程，未清除；更换装配后请重新测量并更新行程配置')
            return
        self._pan_limits.update(high=None, low=None)
        self._cfg.update(pan_block_high=None, pan_block_low=None)
        self._last_track_azel = None
        self._save_cfg()
        self._log("已清除学习到的 pan 限位；后续转向将按新读数重新检测")

    # ---------- selection ----------
    def _open_radio_sources(self) -> None:
        from radio_source_panel import show_radio_sources
        window = getattr(self, '_radio_source_window', None)
        if window is not None and window.winfo_exists():
            window.deiconify()
            window.lift()
            return
        self._radio_source_window = show_radio_sources(
            self, lambda: (self._site_lat(), self._site_lon()), self._radio_source_route,
            self._select_radio_source, self._open_workspace_integration)

    def _radio_source_route(self):
        if self.ptz is None or not self.ptz.connected or not self._calibrated():
            return None
        reading = self.ptz.latest
        if pm.feedback_issue(reading, time.time(), READING_STALE_S):
            return None
        cal = pointing_snapshot(self._cfg)
        limits = dict(self._pan_limits)

        def route(az, el):
            try:
                pan, tilt = reachable_pan_tilt(cal, az, el, reading, limits)
            except ValueError:
                return None
            if cal.get('hardware_limits_only') is True:
                pan_delta = pan - reading['pan']
            else:
                pan_delta = plan_pan_route(reading['pan'], pan, limits.get('low'), limits.get('high'))
            if pan_delta is None:
                return None
            return abs(pan_delta), abs(am.wrap180(tilt - reading['tilt']))

        return route

    def _select_radio_source(self, source) -> bool:
        if getattr(self, '_mount_external_active', False):
            self._log('天文软件正在控制云台；关闭外部控制后再切换 App 目标')
            return False
        if self.track_var.get() or self._goto_busy() or self._survey is not None:
            self._log('请先停止跟踪、转向或巡测，再切换射电源。')
            return False
        from telescope_coordinates import j2000_to_date

        catalog_position = (source.ra_deg, source.dec_deg)
        ra, dec = j2000_to_date(*catalog_position, _utc_now())
        selection = dict(kind='point', name=source.name, ra=ra, dec=dec,
                         coordinate_epoch='J2000', external_j2000=catalog_position)
        self.chart.set_selection(selection)
        self.chart.center_on_radec(ra, dec)
        self._on_chart_pick(selection)
        return True

    def _open_workspace_integration(self) -> None:
        if self.spectrum is None and self._open_spectrum is not None:
            self._open_spectrum()
        if self.spectrum is not None:
            self.spectrum.open_integration_window(auto_start=False)

    def _target_azel(self, sel: dict) -> tuple[float, float]:
        at = _utc_now()
        jd = am.julian_day(at)
        ra,dec = sel["ra"],sel["dec"]
        if sel.get('coordinate_epoch')=='J2000':
            from telescope_coordinates import j2000_to_date
            ra,dec=j2000_to_date(*sel['external_j2000'],at)
        return am.ra_dec_to_alt_az(ra, dec, self._site_lat(),
                                   am.lst_deg(jd, self._site_lon()))

    def _goto_busy(self) -> bool:
        return self._goto_thread is not None and self._goto_thread.is_alive()

    def _on_sky_select(self, sel: dict) -> None:
        if getattr(self,'_mount_external_active',False) and not getattr(self,'_mount_dispatching',False):
            self._log('天文软件正在控制云台；关闭外部控制后再切换App目标');return
        if sel != self._selected:
            self._last_track_azel = None
            self._last_track_attempt = 0.0
        self._selected = sel
        self._update_target_text()

    def _on_chart_pick(self, sel: dict) -> None:
        if self.observatory and self.track_var.get() and sel != self._selected:
            self.track_var.set(False)
            self._tracking_changed()
            self._log("已暂停跟踪。选中新目标后可手动转向。")
        self._on_sky_select(sel)

    def _update_target_text(self) -> None:
        """Refresh the target readout (the target moves with the sky)."""
        if self._selected is None:
            return
        az, el = self._target_azel(self._selected)
        text = target_text(self._selected, az, el)
        if hasattr(self, "pose_delta"):
            pose = getattr(self, "_mapped_pose", None)
            delta = f"{pm.separation(*pose, az, el):.2f}°" if pose else "—"
            self.pose_delta.set(f"目标 {az:.1f}° / {el:.1f}°    模型角距 {delta}")
        if text != self.target_var.get():
            self.target_var.set(text)
            if hasattr(self, "object_name"):
                sel = self._selected
                mag = f"  {sel['mag']:.1f} 等" if sel.get('mag') is not None else ""
                self.object_name.set(sel["name"] + mag)
                self.object_coords.set(f"RA {(sel['ra'] % 360) / 15:.3f}h    Dec {sel['dec']:+.2f}°\n"
                                       f"Az {az:.1f}°     El {el:.1f}°")
                self.object_visibility.set("地平线上" if el > 0 else "地平线下")
                self.visibility_label.configure(foreground=theme.GOOD if el > 0 else theme.WARN)
        if hasattr(self, "pose_values"):
            self._target_pose = az, el
            self._refresh_altitude()
        state = tk.NORMAL if el > 0 and not self._goto_busy() else tk.DISABLED
        if str(self.goto_btn.cget("state")) != state:
            self.goto_btn.configure(state=state)

    def _sync_busy_state(self) -> None:
        """Calibration reads the gimbal; it is locked while a go-to moves it."""
        busy = (self._goto_busy() or bool(self._jog_mask) or self.track_var.get() or self._survey is not None
                or getattr(self,'_mount_external_active',False))
        if busy != self._cal_locked:
            for widget in self._cal_widgets:
                widget.state(["disabled"] if busy else ["!disabled"])
            self._cal_locked = busy

    def _on_sky_goto(self, sel: dict) -> None:
        """Chart context menu: select the object and turn the antenna to it."""
        self.chart.set_selection(sel)
        self._on_sky_select(sel)
        self._goto_selected()

    def _on_quick_pick(self) -> None:
        idx = self.quick_combo.current()
        if not 0 <= idx < len(self._quick):
            return
        cat = sky_scene.catalog()
        i = self._quick[idx]
        ra, dec = self.chart.catalog_radec(float(cat.star_ra[i]), float(cat.star_dec[i]))
        sel = {"kind": "star", "name": cat.star_label[i], "ra": ra, "dec": dec, "mag": float(cat.star_mag[i])}
        self.chart.set_selection(sel)
        self.chart.center_on_radec(sel["ra"], sel["dec"])
        self._on_chart_pick(sel)

    def _view_antenna(self) -> None:
        if self.chart.antenna_azel is None:
            self._log("还没有天线指向（需连接云台并完成标定）")
            return
        self.chart.set_view(*self.chart.antenna_azel)

    def _view_target(self) -> None:
        if self._selected is None:
            self._log("还没有选中目标")
            return
        self.chart.center_on_radec(self._selected["ra"], self._selected["dec"])

    def _goto_view_center(self) -> None:
        """Turn the antenna to the sky point now at the view centre."""
        self.start_goto_altaz(self.chart.az0, self.chart.el0, "视野中心")

    # ---------- go-to ----------
    def start_goto_altaz(self, az: float, el: float, label: str = "目标") -> bool:
        """Turn the antenna to the sky point currently at (az, el).

        The point is stored as RA/Dec like a star; over a go-to (at most
        GOTO_TIMEOUT_S) it drifts by under one degree."""
        if not self._goto_ready():
            return False
        jd = am.julian_day(_utc_now())
        ra, dec = am.alt_az_to_ra_dec(az, el, self._site_lat(), am.lst_deg(jd, self._site_lon()))
        sel = {"kind": "point", "name": label, "ra": ra, "dec": dec}
        self.chart.set_selection(sel)
        self._on_sky_select(sel)
        return self._goto_selected()

    def _goto_ready(self, quiet: bool = False) -> bool:
        """Connected, calibrated and idle; tells the user what is missing."""
        fault = getattr(self, "_mcp_motion_fault", None)
        if fault:
            if not quiet: self._log(f"云台运动已锁定：{fault}")
            return False
        if getattr(self,'_mount_external_active',False) and not getattr(self,'_mount_dispatching',False):
            if not quiet:self._log('天文软件已接管云台，请先关闭外部控制')
            return False
        if self.ptz is None or not self.ptz.connected:
            if not quiet:
                messagebox.showerror("转向", "请先连接云台", parent=self)
            return False
        if not self._calibrated():
            if not quiet:
                messagebox.showerror("转向", "请先完成天空标定（太阳校准/手动标定）", parent=self)
            return False
        jog = getattr(self, '_jog_thread', None)
        if self._goto_busy() or getattr(self, '_jog_mask', 0) or jog is not None and jog.is_alive():
            if not quiet:
                messagebox.showerror("转向", "已有转向或手动微调在进行中，请先停止", parent=self)
            return False
        return True

    def _goto_selected(self, quiet: bool = False) -> bool:
        if getattr(self,'_survey',None) is not None and self._survey.get('type') in ('solar','observation_queue'):
            if not quiet:self._log('扫描或观测队列正在控制指向，请先停止')
            return False
        if self._selected is None or not self._goto_ready(quiet):
            return False
        sel = self._selected
        _az, el = self._target_azel(sel)
        if el <= 0:
            # The gimbal can never reach it; the loop would only time out.
            if not quiet:
                messagebox.showerror("转向", f"{sel['name']} 在地平线下（El {el:.1f}°）", parent=self)
            return False
        cal_now = pointing_snapshot(self._cfg)
        try:
            reachable_pan_tilt(cal_now, _az, el, self.ptz.latest, self._pan_limits)
        except ValueError as exc:
            tilt_limits = configured_tilt_limits(cal_now)
            if tilt_limits is None:
                msg = f"{sel['name']} 无法换算目标角度：{exc}"
            else:
                down, up = tilt_limits
                msg = (f"{sel['name']} 超出云台范围：按当前标定计算，目标不在已配置的编码器行程内。"
                       f"\n目标天区：方位 {_az:.2f}°，仰角 {el:.2f}°。俯仰编码器范围：{down:g}°～{up:g}°。"
                       "\n若现场能对准该目标，请复核对星标定及编码器行程。")
            if not quiet:
                messagebox.showerror("转向", msg, parent=self)
            self._log(f"转向失败：{msg}")
            return False
        self._goto_stop = threading.Event()     # a fresh one per go-to
        self._goto_state = None
        self._pending_cal = None
        self._goto_was_busy = True
        cal = pointing_snapshot(self._cfg)
        target_azel = None
        if sel.get('coordinate_epoch')=='J2000':
            from telescope_coordinates import j2000_to_date
            jra,jdec=sel['external_j2000']
            lat,lon=self._site_lat(),self._site_lon()
            def target_azel(at):
                utc=datetime.fromtimestamp(at,timezone.utc)
                ra,dec=j2000_to_date(jra,jdec,utc)
                return am.ra_dec_to_alt_az(ra,dec,lat,am.lst_deg(am.julian_day(utc),lon))
        self._goto_thread = threading.Thread(
            target=self._goto_worker,
            args=(self.ptz, sel["name"], sel["ra"], sel["dec"],
                  self._site_lat(), self._site_lon(), cal, self._goto_stop,
                  self._pan_limits,target_azel),
            kwargs={"coarse_slew": not self.track_var.get()},
            daemon=True)
        self._goto_thread.start()
        self.goto_btn.configure(state=tk.DISABLED)
        return True

    def _goto_worker(self, ptz, name: str, ra: float, dec: float, lat: float, lon: float,
                     cal: dict, stop: threading.Event, limits: dict | None = None,target_azel=None,
                     strict_bounds=False, script_speed_cap=8, target_encoder=None, *, coarse_slew=False, tolerance_deg=None, command_id=None) -> None:
        """Closed loop: aim pan/tilt at the target's current Az/El.

        Runs off the Tk thread: everything it needs is passed in (the
        calibration as a snapshot), and it reports through self._events.
        It steps only on fresh angle readings, stops whenever the reading
        is stale, and reports arrival only after the gimbal has stopped and
        GOTO_SETTLE_READINGS later readings are still within tolerance."""
        limits = limits if limits is not None else {"high": None, "low": None}

        def trace(msg: str) -> None:
            """Append a go-to trace line; diagnosis without the GUI log."""
            try:
                from app_settings import application_directory
                path = application_directory() / "goto_trace.log"
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            except OSError:
                pass

        log = self._events.put
        speeds = (getattr(ptz, "pan_speed", 32), getattr(ptz, "tilt_speed", 32))
        full_speed = min(script_speed_cap, max(speeds)) if strict_bounds else max(speeds)
        tol = tolerance_deg if tolerance_deg is not None else (GOTO_SLEW_TOL_DEG if coarse_slew else GOTO_TOL_DEG)
        floors = tuple(cal.get(k) or 1 for k in MIN_SPEED_KEYS)
        if coarse_slew:
            # The unmeasured profile uses 1; avoid ramping ordinary slews
            # down into the observed low-speed stall. Keep measured floors.
            floors = tuple(floor if floor > 1 else max(1, min(GOTO_SLEW_FLOOR, full_speed, speed))
                           for floor, speed in zip(floors, speeds))
        try:
            ctl = GotoController(full_speed, tol=tol, drive_signs=tuple(
                -1 if cal.get(k) == -1 else 1 for k in ('pan_drive_sign', 'tilt_drive_sign')),
                min_speeds=floors)
        except ValueError as exc:
            self._goto_state = {'arrived': False, 'message': str(exc)}
            if command_id is not None:
                self._goto_state['command_id'] = command_id
            log(str(exc))
            return
        deadline = time.monotonic() + GOTO_TIMEOUT_S
        log(f"开始转向 {name}")
        motion_pending = False
        stopped_at = -math.inf
        settle_origin = None

        def stop_motion():
            nonlocal motion_pending, stopped_at
            motion_pending = True  # A failed stop must be retried by the finalizer.
            ptz.stop()
            stopped_at = time.time()
            motion_pending = False
        last_t = None
        last_progress = time.time()
        settled = 0
        last_reading = None                 # (pan, tilt) of the previous fresh reading
        axis_moved = [False, False]         # movement observed during this attempt
        stalled = 0                         # fresh readings without any angle change
        pan_unw = None                      # unwrapped pan across the 0/360 wrap
        target_unw = None                   # unwrapped target after the reroute
        prev_pan_t = None                   # previous raw target pan (drift term)
        alt_tried = False                   # the wrapped reroute has been attempted
        outcome = "转向超时/取消，已停止"
        arrived = False

        def pointing_error(pan: float, tilt: float, t_az: float, t_el: float) -> float | None:
            """Separation between the achieved sky direction (encoder +
            calibration) and the requested target direction."""
            mapping = az_el_from_pan_tilt(cal, pan, tilt)
            if mapping is None:
                return None
            return pm.separation(*mapping, t_az, t_el)

        if target_encoder is not None and not strict_bounds:
            raise ValueError('编码器定位需要脚本闭环模式')
        hardware_limits = cal.get('hardware_limits_only') is True
        # Snapshot of the start state for the trace file.
        try:
            start = ptz.latest
            if target_encoder is None:
                jd0 = am.julian_day(_utc_now())
                az0, el0 = (target_azel(time.time()) if target_azel is not None else
                             am.ra_dec_to_alt_az(ra, dec, lat, am.lst_deg(jd0, lon)))
                initial = reachable_pan_tilt(cal, az0, el0, start, limits)
            else:
                initial = target_encoder
            trace(f"开始 {name}: 目标 pan_t={initial[0]:.2f} tilt_t={initial[1]:.2f} "
                  f"当前 pan={start['pan']:.2f} tilt={start['tilt']:.2f} limits={limits}")
        except Exception:
            pass
        try:
            while not stop.is_set() and time.monotonic() < deadline:
                latest = ptz.latest
                now = time.time()
                issue = pm.feedback_issue(latest, now, READING_STALE_S)
                if issue in ('等待反馈', '反馈过期'):
                    if motion_pending:    # never keep moving blind
                        stop_motion()
                    settled = 0
                    settle_origin = None
                    if latest is not None and now - latest["t"] > READING_LOST_S:
                        outcome = "云台角度读数中断，已停止"
                        break
                    stop.wait(GOTO_STEP_S)
                    continue
                if issue or (last_t is not None and latest["t"] < last_t):
                    stop_motion()
                    outcome = f"云台{issue or '反馈时间倒退'}，已停止"
                    break
                if latest["t"] == last_t:
                    stop.wait(GOTO_STEP_S / 4)
                    continue
                last_t = latest["t"]
                if strict_bounds and not hardware_limits:
                    tilt_low,tilt_high=configured_tilt_limits(cal)
                    if not (limits['low']<=latest['pan']<=limits['high'] and tilt_low<=latest['tilt']<=tilt_high):
                        stop_motion()
                        sent=None
                        outcome='脚本转向停止：角度反馈超出有界行程'
                        break
                # noqa: C901 -- the closed loop keeps its diagnostics inline
                try:
                    if target_encoder is None:
                        jd = am.julian_day(_utc_now())
                        az, el = (target_azel(time.time()) if target_azel is not None else
                                  am.ra_dec_to_alt_az(ra, dec, lat, am.lst_deg(jd, lon)))
                        branch = {'pan': pan_t, 'tilt': tilt_t} if prev_pan_t is not None else latest
                        pan_t, tilt_t = reachable_pan_tilt(cal, az, el, branch, limits)
                    else:
                        pan_t, tilt_t = target_encoder
                except ValueError as exc:
                    stop_motion()
                    outcome = f'转向停止：{exc}'
                    break
                # Continuous pan across the 0/360 wrap: the encoder wraps but
                # the gimbal rotates continuously, so position and error are
                # tracked unwrapped once a route crosses the boundary.
                if pan_unw is None:
                    pan_unw = latest["pan"]
                else:
                    pan_unw += am.wrap180(latest["pan"] - (pan_unw % 360.0))
                d_tilt = am.wrap180(tilt_t - latest["tilt"])
                gap_low = limits.get("low")
                gap_high = limits.get("high")
                if hardware_limits:
                    d_pan = pan_t - latest['pan']
                elif gap_low is not None and gap_high is not None:
                    # Bounds known: route through the reachable arc every
                    # cycle (this is the iterative move→read→re-plan loop;
                    # the planned way may be the long way round).
                    planned = plan_pan_route(pan_unw, pan_t, gap_low, gap_high)
                    if planned is None:
                        stop_motion()
                        lo_s, hi_s = sorted((float(gap_low), float(gap_high)))
                        outcome = ("目标 pan 超出云台行程"
                                   f"（可达 {lo_s:.1f}~{hi_s:.1f}°），不可达")
                        break
                    d_pan = planned
                    alt_tried = True
                    target_unw = None          # planning supersedes the flip
                else:
                    d_pan = am.wrap180(pan_t - latest["pan"])
                if alt_tried and target_unw is not None:
                    # Track only the target's own (sidereal) drift — using
                    # the raw current here would inject huge fake steps.
                    if prev_pan_t is not None:
                        target_unw += am.wrap180(pan_t - prev_pan_t)
                    d_pan = target_unw - pan_unw

                def start_alt_route(why: str, dp: float | None = None) -> None:
                    """Flip the pan route to the long way around the wrap.

                    Takes the CURRENT error and reverts its direction; the
                    caller must not pre-flip ``d_pan``."""
                    nonlocal alt_tried, target_unw, ctl, stalled
                    base = d_pan if dp is None else float(dp)
                    alt_tried = True
                    target_unw = pan_unw + base - 360.0 * (1.0 if base > 0 else -1.0)
                    ctl = GotoController(ctl.full, tol=ctl.tol, drive_signs=ctl.drive_signs,
                                         min_speeds=ctl.min_speeds)
                    stalled = 0
                    log(why)
                    trace(why + f" pan={latest['pan']:.2f} tilt={latest['tilt']:.2f}"
                          f" d_pan={base:+.2f}")

                # Proactive routing: a pan stop learned in an earlier go-to
                # must not be driven into again — pick the alternate route
                # BEFORE the gimbal stalls, whenever real travel is needed.
                if not hardware_limits and not strict_bounds and not alt_tried and abs(d_pan) >= 3.0:
                    hi = limits.get("high")
                    lo = limits.get("low")
                    if hi is not None and d_pan > 0 and latest["pan"] >= float(hi) - 6.0:
                        start_alt_route("已学习 pan 限位：主动改走反方向环绕")
                        stop.wait(GOTO_STEP_S)
                        continue
                    if lo is not None and d_pan < 0 and latest["pan"] <= float(lo) + 6.0:
                        start_alt_route("已学习 pan 限位：主动改走反方向环绕")
                        stop.wait(GOTO_STEP_S)
                        continue

                prev_pan_t = pan_t
                # No-progress guard: frozen feedback while commanded can be
                # a dead zone, load, drive failure or a mechanical limit.
                current = (latest["pan"], latest["tilt"])
                previous = last_reading
                moved = previous is None or max(
                    abs(current[0] - previous[0]), abs(current[1] - previous[1])) > 0.05
                if previous is not None:
                    for axis in (0, 1):
                        if abs(am.wrap180(current[axis] - previous[axis])) > .01:
                            axis_moved[axis] = True
                last_reading = current
                resid = max(abs(d_pan), abs(d_tilt))
                if resid > 2.0 * ctl.tol:
                    stalled = 0 if moved else stalled + 1
                    if stalled >= 12:   # 12 fresh readings at the 4 Hz poll
                        stop_motion()
                        outcome = ("持续指令但角度无变化：可能为死区、负载或限位，已停止；"
                                   "未记录机械限位，未自动绕行")
                        trace(outcome + f" pan={latest['pan']:.2f} tilt={latest['tilt']:.2f}")
                        break
                else:
                    stalled = 0
                if time.time() - last_progress >= 5.0:
                    last_progress = time.time()
                    log(f"转向中：残差 pan {d_pan:+.2f}° tilt {d_tilt:+.2f}°")
                accept = ctl.should_accept(d_pan, d_tilt)
                command = ctl.step(d_pan, d_tilt)
                if command[0] == 0:
                    if motion_pending:    # stop, then check it stays there
                        stop_motion()
                        settled = 0
                        settle_origin = None
                        continue
                    if latest["t"] <= stopped_at:
                        continue
                    if settle_origin is None or max(abs(am.wrap180(a-b)) for a,b in zip(current, settle_origin)) > GOTO_SETTLE_DELTA_DEG:
                        settle_origin = current
                        settled = 0
                    settled += 1
                    if settled >= GOTO_SETTLE_READINGS:
                        off = (pointing_error(latest['pan'], latest['tilt'], az, el)
                               if target_encoder is None else None)
                        trace(f"到达检测 {name}: pan={latest['pan']:.2f} "
                              f"tilt={latest['tilt']:.2f} 残差 d_pan={d_pan:+.2f} "
                              f"d_tilt={d_tilt:+.2f} 指向偏移={off}")
                        if target_encoder is None and (off is None or not math.isfinite(off)):
                            outcome = "缺少有效的指向标定，无法确认到位"
                        elif off is not None and off > 3.0:
                            outcome = (f"已停止但指向偏离 {name} {off:.1f}°"
                                       f"（残差已达标，标定或角度读数不一致，请重新标定）")
                        else:
                            arrived = True
                            status = "编码器已到位" if coarse_slew else "已到达"
                            outcome = (f"{status} {name}：残差 pan {d_pan:.2f}° "
                                       f"tilt {d_tilt:.2f}°"
                                       + (f"，模型残差（非实测指向精度） {off:.1f}°" if off is not None else ""))
                        break
                    continue
                settled = 0
                settle_origin = None
                if accept:
                    # Fresh timestamps with frozen angles do not establish a
                    # mechanical limit or successful fine positioning.
                    stop_motion()
                    outcome = (f'接近目标但未达到 {ctl.tol:g}° 容差，已停止：'
                               f'pan {d_pan:+.2f}° tilt {d_tilt:+.2f}°；请检查死区、负载或限位')
                    trace(outcome)
                    break
                # Heartbeat: re-send the held direction every cycle.  A move
                # frame lost to a bus collision (the angle poll shares this
                # line) must not leave the gimbal standing while the loop
                # believes it is moving.
                ptz.pan_speed, ptz.tilt_speed = command[1] or speeds[0], command[2] or speeds[1]
                with getattr(self, '_motion_lock', threading.RLock()):
                    if stop.is_set():
                        break
                    motion_pending = True  # Even a partial write may have started the mount.
                    ptz.move(command[0])
                stop.wait(GOTO_STEP_S)
        except Exception as exc:
            outcome = f"转向异常：{exc}"
        finally:
            try:
                if motion_pending:
                    stop_motion()
            except Exception as exc:
                self._mcp_motion_fault = f"转向停止写入失败：{exc}"
                outcome = self._mcp_motion_fault
                arrived = False
            ptz.pan_speed, ptz.tilt_speed = speeds
        result = {"arrived": arrived and not stop.is_set(), "message": outcome}
        if command_id is not None:
            result["command_id"] = command_id
        self._goto_state = result
        log(outcome)

    def _cancel_goto(self) -> None:
        if getattr(self,'_survey',None) is not None and self._survey.get('type')=='observation_queue':
            self._queue_pause('用户取消闭环');return
        self._goto_stop.set()

    # ---------- manual jog ----------
    def _jog_speed(self) -> int:
        try:
            v = int(float(self.jog_speed_var.get()))
        except (TypeError, ValueError):
            v = 10
        return max(1, min(v, 63))

    def _jog_press(self, mask: int) -> None:
        if getattr(self, "_mcp_motion_fault", None):
            self._log(f"云台运动已锁定：{self._mcp_motion_fault}")
            return
        if getattr(self,'_mount_external_active',False):
            self._log('天文软件已接管云台，请先关闭外部控制再微调');return
        if self.ptz is None or not self.ptz.connected:
            self._log("手动微调：请先连接云台")
            return
        if (getattr(self, '_goto_busy', lambda: False)()
                or getattr(self, '_survey', None) is not None
                or getattr(self, 'track_var', None) is not None and self.track_var.get()):
            self._log('手动微调：请先停止自动转向、跟踪或巡天')
            return
        self._jog_speed_value = self._jog_speed()
        cfg = getattr(self, '_cfg', {})
        pending = self._jog_mask | mask
        minimum = max(cfg.get('pan_min_speed', 1) if pending & ptd.PAN_MASK else 1,
                      cfg.get('tilt_min_speed', 1) if pending & ptd.TILT_MASK else 1)
        if self._jog_speed_value < minimum:
            self._log(f'设定速度低于实测启动下限，使用有效速度 {minimum}')
            self._jog_speed_value = minimum
        self._jog_mask |= mask
        if self._jog_thread is None or not self._jog_thread.is_alive():
            self._jog_thread = threading.Thread(target=self._jog_worker, daemon=True)
            self._jog_thread.start()

    def _jog_release(self, mask: int) -> None:
        self._jog_mask &= ~mask
        if not self._jog_mask:
            # Stop at the moment of release, not on the worker's next cycle:
            # a 0.25 s coast reads as "it kept moving after I let go".
            self._jog_stop()

    def _jog_stop(self) -> None:
        with getattr(self, '_motion_lock', threading.RLock()):
            self._jog_mask = 0
            if self.ptz is not None and self.ptz.connected:
                try:
                    self.ptz.stop()
                except Exception as exc:
                    self._mcp_motion_fault = f"停止失败：{exc}"
                    self._log(self._mcp_motion_fault)

    def _jog_safety(self) -> None:
        """Dead-man switch: if the pointer is no longer over the jog pad
        while a direction is held, the release event was lost (dragged off,
        focus stolen) — force-release and stop, or the gimbal would run
        until the user notices."""
        if not self._jog_mask:
            return
        try:
            widget = self.winfo_containing(self.winfo_pointerx(), self.winfo_pointery())
        except tk.TclError:
            widget = None
        pad = str(self._jog_pad)
        if widget is None or not str(widget).startswith(pad):
            self._jog_stop()
            self._log("手动微调：指针已离开，自动停止")

    def _jog_send_once(self) -> bool:
        """One jog cycle; True while a direction is still held."""
        with getattr(self, '_motion_lock', threading.RLock()):
            return StarPtzWindow._jog_send_locked(self)

    def _jog_send_locked(self) -> bool:
        if (getattr(self, "_mcp_motion_fault", None)
                or not (self._jog_mask and self.ptz is not None and self.ptz.connected)):
            return False
        ptz = self.ptz
        latest = getattr(ptz, 'latest', None)
        if pm.feedback_issue(latest, time.time(), READING_STALE_S):
            self._jog_mask = 0
            self._events.put('手动微调已停止：没有新鲜角度反馈')
            return False
        mask = self._jog_mask
        cfg = getattr(self, '_cfg', {})
        hardware_limits = cfg.get('hardware_limits_only') is True
        limits = getattr(self, '_pan_limits', {})
        low, high = limits.get('low'), limits.get('high')
        if not hardware_limits and low is not None and high is not None:
            pan = float(latest['pan'])
            for bit, command_sign in ((ptd.CMD_RIGHT, 1), (ptd.CMD_LEFT, -1)):
                direction = command_sign * (-1 if cfg.get('pan_drive_sign') == -1 else 1)
                planned = plan_pan_route(pan, (pan + direction*.25) % 360., low, high)
                if planned is None or abs(planned-direction*.25) > .01:
                    mask &= ~bit
        tilt_limits = configured_tilt_limits(cfg)
        if tilt_limits is not None:
            lo, hi = tilt_limits
            for bit, command_sign in ((ptd.CMD_UP, 1), (ptd.CMD_DOWN, -1)):
                direction = command_sign * (-1 if cfg.get('tilt_drive_sign') == -1 else 1)
                if direction > 0 and latest['tilt'] >= hi-.25 or direction < 0 and latest['tilt'] <= lo+.25:
                    mask &= ~bit
        if mask != self._jog_mask:
            self._jog_mask = mask
            self._events.put('手动微调：已阻止朝行程边界方向运动')
        if not mask:
            return False
        speed = self._jog_speed_value
        ptz.pan_speed = ptz.tilt_speed = speed
        ptz.move(mask)
        return True

    def _jog_worker(self) -> None:
        """Hold-move loop: re-sends the direction at the correction period so
        a dropped packet never leaves the gimbal running; sends stop on
        release.  Runs off the Tk thread (serial writes sleep).  If the
        gimbal pushes into a stop for ~3 s (readings frozen while jogging)
        the jog is aborted to protect the motor."""
        last_reading = None
        last_change = time.monotonic()
        try:
            while self._jog_send_once():
                latest = self.ptz.latest if self.ptz is not None else None
                if latest is not None:
                    current = (latest["pan"], latest["tilt"])
                    moved = last_reading is None or max(
                        abs(current[0] - last_reading[0]),
                        abs(current[1] - last_reading[1])) > 0.05
                    last_reading = current
                    if moved:
                        last_change = time.monotonic()
                    elif time.monotonic() - last_change > 3.0:
                        self._jog_mask = 0
                        self._events.put("手动微调：疑似限位/堵转，已自动停止")
                        break
                time.sleep(GOTO_STEP_S)
        except Exception as exc:
            self._jog_mask = 0
            self._events.put(f"手动微调异常：{exc}")
        finally:
            try:
                if self.ptz is not None and self.ptz.connected:
                    self.ptz.stop()
            except Exception as exc:
                self._mcp_motion_fault = f"手动微调停止失败：{exc}"
                self._events.put(self._mcp_motion_fault)

    def _stop_all(self) -> str:
        with getattr(self, '_motion_lock', threading.RLock()):
            return StarPtzWindow._stop_all_locked(self)

    def _stop_all_locked(self) -> str:
        if not getattr(self,'_mount_dispatching',False):
            TelescopeLinkMixin._mount_emergency_revoke(self)
        if getattr(self, '_survey', None) is not None:
            self._survey_stop()
        self._jog_mask = 0
        self._goto_stop.set()
        if self.track_var.get():
            # Stopping means stopping: tracking would immediately re-issue
            # a go-to, so switch it off with the rest.
            self.track_var.set(False)
            self._log("跟踪已关闭")
        if self.ptz is None:
            self._log("云台未连接，未发送停止帧")
            return 'disconnected'
        try:
            self.ptz.stop()
        except Exception as exc:
            self._mcp_motion_fault = f'急停写入异常：{exc}'
            self._log(self._mcp_motion_fault)
            return 'write_failed'
        if isinstance(self.ptz, ptd.AdbPTZ):
            self._log("停止请求已排队，未确认停稳")
            return 'queued'
        self._log("停止帧已写入，未确认停稳")
        return 'written'

    def _home(self) -> None:
        if getattr(self, "_mcp_motion_fault", None):
            self._log(f"云台运动已锁定：{self._mcp_motion_fault}")
            return
        if getattr(self,'_mount_external_active',False):
            self._log('天文软件已接管云台，请先关闭外部控制');return
        jog = getattr(self, '_jog_thread', None)
        if (self._goto_busy() or self._jog_mask or jog is not None and jog.is_alive()
                or self._survey is not None or self.track_var.get()):
            self._log('回中：请先停止当前转向、手动微调、跟踪或巡天')
            return
        if self.ptz is not None:
            try:
                self.ptz.home()
                self._log("已发送回中（预置位 89）")
            except Exception as exc:
                self._log(f"回中失败：{exc}")

    # ---------- refresh ----------
    def _refresh_loop(self) -> None:
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        try:
            while True:
                try:
                    self._log(self._events.get_nowait())
                except queue.Empty:
                    break
            self._update_pointing()
            self._update_target_text()
            self._update_doppler()
            if self.observatory:
                self._update_readouts()
            self._sync_busy_state()
            self._persist_pan_limits_if_changed()
            self._pointing_drift_check()
            self._jog_safety()
            self._mount_tick()
            self._mount_tracking_tick()
            self._survey_tick()
            self._queue_tick()
            self._beam_schedule_check()
            self._sched_check()
        finally:
            self.after(REFRESH_MS, self._refresh_loop)

    def _pointing_drift_check(self) -> None:
        """Watch for ENCODER drift while nothing is commanding the gimbal.

        The pointing readout is stateless (encoder pan/tilt -> Az/El), so a
        readout that skews over time means the encoder values themselves
        moved on their own.  While idle, any pan/tilt change beyond 0.35 deg
        is written to pointing_trace.log with the computed Az/El, turning
        "方位过一会儿就歪了" into hard evidence (encoder drift, a slipped
        mount, or a bus mis-parse)."""
        ptz = self.ptz
        latest = ptz.latest if ptz is not None and ptz.connected else None
        if pm.feedback_issue(latest, time.time(), READING_STALE_S):
            self._drift_ref = None
            return
        idle = (not self._goto_busy() and self._jog_mask == 0
                and self._survey is None and not self.track_var.get())
        reading = (float(latest["pan"]), float(latest["tilt"]), float(latest["t"]))
        if not idle:
            self._drift_ref = None      # commanded motion is not drift
            return
        if self._drift_ref is None:
            self._drift_ref = reading
            return
        ref_pan, ref_tilt, ref_t = self._drift_ref
        d_pan = am.wrap180(reading[0] - ref_pan)
        d_tilt = am.wrap180(reading[1] - ref_tilt)
        if max(abs(d_pan), abs(d_tilt)) < 0.35:
            return
        # Keep the reference up to date so the log samples a runaway, not
        # every noisy reading; rate-limit to one line per 10 s.
        self._drift_ref = reading
        if time.time() - self._drift_log_t < 10.0:
            return
        self._drift_log_t = time.time()
        mapping = self._az_el_from_pan_tilt(reading[0], reading[1])
        azel = f"Az {mapping[0]:.1f} El {mapping[1]:.1f}" if mapping else "未标定"
        try:
            from app_settings import application_directory
            with (application_directory() / "pointing_trace.log").open(
                    "a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%H:%M:%S')}] 静止漂移 "
                         f"Δpan={d_pan:+.2f} Δtilt={d_tilt:+.2f} "
                         f"(pan {reading[0]:.2f} tilt {reading[1]:.2f}, {azel}, "
                         f"{time.time() - ref_t:.0f}s)\n")
        except OSError:
            pass
        self._log(f"检测到静止漂移：Δpan {d_pan:+.2f}° Δtilt {d_tilt:+.2f}°")

    def _persist_pan_limits_if_changed(self) -> None:
        """Save newly learned pan stops once a go-to has finished."""
        busy = self._goto_busy()
        if self._goto_was_busy and not busy:
            if self._pending_cal is not None:
                # A legacy queued auto-anchor is not an independent alignment.
                self._pending_cal = None
                self._log('转向结束，保留原标定。请实际对准目标，再确认记录校准点。')
            changed = False
            for key, cfg_key in (("high", "pan_block_high"), ("low", "pan_block_low")):
                value = self._pan_limits.get(key)
                if value is None:
                    continue
                stored = self._cfg.get(cfg_key)
                if stored is None or abs(float(stored) - float(value)) > 0.5:
                    self._cfg[cfg_key] = round(float(value), 2)
                    changed = True
            if changed:
                self._save_cfg()
                self._log(f"已记录 pan 限位：{self._cfg.get('pan_block_low')} ~ "
                          f"{self._cfg.get('pan_block_high')}°")
        self._goto_was_busy = busy

    def _update_doppler(self) -> None:
        """Live galactic position and expected local hydrogen line of the
        current antenna pointing (cheap; recomputed at refresh cadence)."""
        try:
            azel = self.chart.antenna_azel
            if azel is None:
                self.doppler_var.set("")
                return
            jd = am.julian_day(_utc_now())
            lst = am.lst_deg(jd, self._site_lon())
            ra, dec = am.alt_az_to_ra_dec(azel[0], azel[1], self._site_lat(), lst)
            f_hz, v, l, b = am.local_hydrogen_line(ra, dec, jd)
            self.doppler_var.set(
                f"银道 l {l:.1f}° b {b:+.1f}°  |  本地氢线 {f_hz / 1e6:.4f} MHz ({v:+.1f} km/s)"
            )
        except Exception:
            self.doppler_var.set("")

    # ---------- sky survey ----------
    def _survey_parse(self) -> list[tuple[float, float]] | None:
        try:
            l1 = float(self.survey_l1_var.get())
            l2 = float(self.survey_l2_var.get())
            b = float(self.survey_b_var.get())
            n = int(float(self.survey_n_var.get()))
            dwell = float(self.survey_dwell_var.get())
        except (TypeError, ValueError):
            messagebox.showerror("巡天扫描", "请输入有效的银经/银纬/点数/驻留时间。")
            return None
        if not 1 <= n <= 512:
            messagebox.showerror("巡天扫描", "点数须在 1 到 512 之间。")
            return None
        if not 1.0 <= dwell <= 3600.0:
            messagebox.showerror("巡天扫描", "驻留时间须在 1 到 3600 秒之间。")
            return None
        if not -89.0 <= b <= 89.0:
            messagebox.showerror("巡天扫描", "银纬须在 -89° 到 +89° 之间。")
            return None
        if n == 1:
            return [(am.wrap360(l1), b)]
        return [(am.wrap360(l1 + (l2 - l1) * i / (n - 1)), b) for i in range(n)]

    def _survey_start(self) -> None:
        if self._survey is not None:
            messagebox.showerror("巡天扫描", "已有扫描在进行中。")
            return
        if not self._goto_ready():
            return
        points = self._survey_parse()
        if points is None:
            return
        try:
            dwell = float(self.survey_dwell_var.get())
        except (TypeError, ValueError):
            dwell = 120.0
        pair = bool(self.survey_pair_var.get())
        try:
            off_off = max(1.0, min(float(self.survey_off_var.get() or 5.0), 180.0))
        except (TypeError, ValueError):
            off_off = 5.0
        queue = []
        for l, b in points:
            queue.append({"l": l, "b": b, "kind": "on"})
            if pair:
                queue.append({"l": am.wrap360(l + off_off), "b": b, "kind": "off"})
        self._survey = {"queue": queue, "dwell": dwell, "i": -1, "phase": "idle",
                        "goto_sent": False, "dwell_start": 0.0, "rad_t0": None,
                        "results": [], "pending": None, "spec_freq": None}
        self.survey_btn.configure(text="停止扫描")
        rad = self._survey_radiometer()
        if rad is None or not rad.recording:
            self._log("巡天：总功率辐射计未在记录——将只记录指向，无功率值")
        self._log(f"巡天开始：{len(points)} 个 on 点"
                  + ("，每点配对 OFF 参考" if pair else "")
                  + f"，每点驻留 {dwell:g} s（共 {len(queue)} 次驻留）")

    def _survey_stop(self) -> None:
        if self._survey is None:
            return
        if self._survey.get('type')=='observation_queue':
            self._queue_stop();return
        if self._survey.get('type')=='solar':
            self._beam_stop('stopped');return
        self._survey = None
        self._cancel_goto()
        self.survey_btn.configure(text="开始扫描")
        self.survey_var.set("扫描已中止")
        self._log("巡天已中止")

    def _survey_radiometer(self):
        return getattr(self.spectrum, "radiometer", None) if self.spectrum is not None else None

    def _survey_tick(self) -> None:
        s = self._survey
        if s is None:
            return
        if s.get('type')=='observation_queue':return
        if s.get('type')=='solar':
            self._beam_tick();return
        total = len(s["queue"])
        if s["phase"] == "idle":
            s["i"] += 1
            if s["i"] >= total:
                self._survey_finish()
                return
            entry = s["queue"][s["i"]]
            ra, dec = am.galactic_to_equatorial(entry["l"], entry["b"])
            az, el = self._target_azel({"ra": ra, "dec": dec})
            s["pending"] = {"l": entry["l"], "b": entry["b"], "kind": entry["kind"],
                            "ra": ra, "dec": dec, "az": az, "el": el}
            if el <= 0:
                s["results"].append({"l": entry["l"], "b": entry["b"], "kind": entry["kind"],
                                     "az": az, "el": el, "ra": ra, "dec": dec, "mean_db": None,
                                     "note": "在地平线下，跳过"})
                self._log(f"巡天 {s['i'] + 1}/{total}（{entry['kind'].upper()}）：在地平线下，跳过")
                s["phase"] = "idle"          # next tick takes the next point
                return
            cal_now = pointing_snapshot(self._cfg)
            try:
                reachable_pan_tilt(cal_now, az, el, self.ptz.latest, self._pan_limits)
            except ValueError as exc:
                s['results'].append(dict(s['pending'], mean_db=None, note=str(exc)))
                self._log(f"巡天 {s['i'] + 1}/{total}：{exc}，跳过")
                s['phase'] = 'idle'
                return
            s["phase"] = "goto"
            s["goto_sent"] = False
            return
        if s["phase"] == "goto":
            if not s["goto_sent"]:
                p = s["pending"]
                sel = {"kind": "point", "name": f"巡天 #{s['i'] + 1}（{p['kind'].upper()}）",
                       "ra": p["ra"], "dec": p["dec"]}
                self.chart.set_selection(sel)
                self._on_sky_select(sel)
                ok = self._goto_selected(quiet=True)
                if not ok:
                    s["results"].append({"l": p["l"], "b": p["b"], "kind": p["kind"],
                                         "az": p["az"], "el": p["el"], "ra": p["ra"],
                                         "dec": p["dec"], "mean_db": None,
                                         "note": "转向未就绪，跳过"})
                    s["phase"] = "idle"
                    return
                s["goto_sent"] = True
                self.survey_var.set(f"巡天 {s['i'] + 1}/{total}（{p['kind'].upper()}）：转向中")
                return
            if not self._goto_busy():
                result = self._goto_state
                if not result or not result["arrived"]:
                    p = s["pending"]
                    note = result["message"] if result else "转向结果未确认"
                    s["results"].append({**p, "mean_db": None, "note": note})
                    self._log(f"巡天 {s['i'] + 1}/{total}：{note}，跳过采样")
                    s["phase"] = "idle"
                    return
                s["phase"] = "dwell"
                s["dwell_start"] = time.monotonic()
                rad = self._survey_radiometer()
                s["rad_t0"] = rad.elapsed if rad is not None and rad.recording else None
                # ON/OFF position switching feeds the radiometer's segment
                # statistics when pairing is enabled.
                if rad is not None:
                    try:
                        rad.set_segment(s["pending"]["kind"])
                    except Exception:
                        pass
                # Per-point spectral integration: restart the accumulator for
                # exactly the dwell — each survey point then carries its own
                # average spectrum for the position-velocity diagram.
                if self.spectrum is not None:
                    try:
                        self.spectrum._reset_integration_run(s["dwell"], "survey_point_changed")
                    except (ValueError, OSError, RuntimeError) as exc:
                        self._log(f"巡天积分未重置：{exc}")
                        s["results"].append(dict(s["pending"], mean_db=None, note="积分未重置，跳过采样"))
                        s["phase"] = "idle"
                return
        if s["phase"] == "dwell":
            elapsed = time.monotonic() - s["dwell_start"]
            p = s["pending"]
            self.survey_var.set(
                f"巡天 {s['i'] + 1}/{total}（{p['kind'].upper()}）：驻留 {elapsed:.0f} / {s['dwell']:.0f} s"
            )
            if elapsed < s["dwell"]:
                return
            rad = self._survey_radiometer()
            mean_db = None
            if rad is not None and s["rad_t0"] is not None and rad.samples_t:
                t_end = rad.elapsed
                vals = [db for t, db in zip(rad.samples_t, rad.samples_db)
                        if s["rad_t0"] <= t <= t_end]
                if vals:
                    mean_db = _mean_power_db(vals)
            s["results"].append({"l": p["l"], "b": p["b"], "kind": p["kind"],
                                 "az": p["az"], "el": p["el"],
                                 "ra": p["ra"], "dec": p["dec"], "mean_db": mean_db,
                                 "t_start_s": s["rad_t0"], "t_end_s": rad.elapsed if rad else None})
            if self.spectrum is not None:
                try:
                    self.spectrum._freeze_integration_run("survey_point_finished")
                    integ = self.spectrum.integration
                    if integ.frame_count > 0 and self.spectrum.integration_frequency_mhz is not None:
                        s["results"][-1]["spectrum_db"] = [float(x) for x in integ.average_db().tolist()]
                        s["spec_freq"] = [float(x) for x in self.spectrum.integration_frequency_mhz.tolist()]
                except Exception:
                    pass
            self._log(f"巡天 {s['i'] + 1}/{total}（{p['kind'].upper()}）完成：l {p['l']:.1f}°"
                      + (f"，均值 {mean_db:.2f} dB" if mean_db is not None else "")
                      + ("，已存谱" if s["results"][-1].get("spectrum_db") else ""))
            s["phase"] = "idle"

    def _survey_finish(self) -> None:
        s = self._survey
        self._survey = None
        self.survey_btn.configure(text="开始扫描")
        rad = self._survey_radiometer()
        from app_settings import application_directory
        out_dir = application_directory() / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = _utc_now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"sky_survey_{stamp}.json"
        jd = am.julian_day(_utc_now())
        payload = {
            "format_version": 1,
            "type": "sky_survey",
            "created_at": stamp,
            "site": {"lat_deg": self._site_lat(), "lon_deg": self._site_lon()},
            "params": {"dwell_s": s["dwell"]},
            "band_mhz": [float(band) for band in rad.band_mhz] if rad is not None and rad.band_mhz else [],
            "spectrum_frequency_mhz": s.get("spec_freq"),
            "points": s["results"],
        }
        # Position-switched pairs: each ON point paired with the OFF taken
        # right after it — their difference is the sky contribution with
        # gain drift and receiver temperature removed.
        pairs, on_r = [], None
        for point in s["results"]:
            if point.get("kind", "on") == "on":
                on_r = point
            elif point.get("kind") == "off":
                if on_r is not None and on_r.get("mean_db") is not None \
                        and point.get("mean_db") is not None:
                    pairs.append({"l": on_r["l"], "b": on_r["b"],
                                  "on_db": round(on_r["mean_db"], 3),
                                  "off_db": round(point["mean_db"], 3),
                                  "diff_db": round(on_r["mean_db"] - point["mean_db"], 3)})
                on_r = None             # A failed OFF still consumes its own ON.
        if any(r.get("kind") == "off" for r in s["results"]):
            payload["on_off_pairs"] = pairs
        for point in payload["points"]:
            # The Doppler fields follow the pointing, not the power: every
            # visited point carries its expected line frequency, whether or
            # not the radiometer was recording.
            if point.get("ra") is not None:
                f_hz, v, _l, _b = am.local_hydrogen_line(point["ra"], point["dec"], jd)
                point["v_lsr_kms"] = round(v, 2)
                point["expected_line_mhz"] = round(f_hz / 1e6, 6)
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            done = sum(1 for r in s["results"] if r.get("mean_db") is not None)
            self.survey_var.set(f"完成：{done}/{len(s['results'])} 点有效，已导出 {path.name}")
            self._log(f"巡天完成：已导出 {path}")
        except OSError as exc:
            self.survey_var.set(f"完成，但导出失败：{exc}")
            self._log(f"巡天导出失败：{exc}")

    # ---------- survey result viewer ----------
    def open_survey_viewer(self) -> None:
        """Open the survey viewer on the newest sky_survey export."""
        if self.survey_viewer is not None and self.survey_viewer.winfo_exists():
            self.survey_viewer.deiconify()
            self.survey_viewer.lift()
            return
        from app_settings import application_directory
        exports = application_directory() / "exports"
        files = sorted(exports.glob("sky_survey_*.json")) if exports.exists() else []
        if files:
            self._open_survey_viewer_path(files[-1])
            return
        path = filedialog.askopenfilename(
            title="选择巡天结果", initialdir=str(exports),
            filetypes=(("JSON", "*.json"), ("All files", "*.*")))
        if path:
            self._open_survey_viewer_path(Path(path))

    def _open_survey_viewer_path(self, path: Path) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("type") != "sky_survey":
                raise ValueError("不是巡天结果文件")
        except Exception as exc:
            messagebox.showerror("巡天结果", f"读取失败：{exc}", parent=self)
            return
        window = tk.Toplevel(self)
        window.title(f"巡天结果 · {path.name}")
        theme.style_window(window)
        window.geometry(f"{theme.px(900)}x{theme.px(700)}")
        figure = Figure(figsize=(8.2, 6.2), dpi=theme.figure_dpi())
        theme.style_figure(figure)
        self._viewer_ax_profile = figure.add_subplot(2, 1, 1)
        self._viewer_ax_spec = figure.add_subplot(2, 1, 2)
        for ax in (self._viewer_ax_profile, self._viewer_ax_spec):
            theme.style_axes(ax)
        self._viewer_ax_profile.set_xlabel("银经 l (°)")
        self._viewer_ax_profile.set_ylabel("频段均值 (dBFS-bin)")
        self._viewer_ax_spec.set_xlabel("频率 (MHz)")
        self._viewer_ax_spec.set_ylabel("该点平均谱 (dBFS-bin)")
        figure.subplots_adjust(left=0.09, right=0.98, top=0.94, bottom=0.09, hspace=0.34)
        self._viewer_profile_line, = self._viewer_ax_profile.plot([], [], lw=1.0,
                                                                  color=theme.INTEGRATION)
        self._viewer_off_line, = self._viewer_ax_profile.plot([], [], lw=0.9, linestyle="--",
                                                              color=theme.BASELINE)
        self._viewer_sel_marker, = self._viewer_ax_profile.plot(
            [], [], marker="o", markersize=6, color=theme.CURSOR, linestyle="none", visible=False)
        self._viewer_spec_line, = self._viewer_ax_spec.plot([], [], lw=1.0, color=theme.INTEGRATION)
        self._viewer_expected_line = self._viewer_ax_spec.axvline(
            0.0, color=theme.CURSOR, lw=1.0, linestyle=":", visible=False)
        self._viewer_canvas = FigureCanvasTkAgg(figure, master=window)
        theme.fix_canvas_dpi(self._viewer_canvas)
        self._viewer_canvas.get_tk_widget().configure(background=theme.PLOT_FIG, highlightthickness=0)
        self._viewer_canvas.mpl_connect("button_press_event", self._on_viewer_click)
        self._viewer_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._viewer_info = tk.StringVar(value=path.name)
        ttk.Label(window, textvariable=self._viewer_info, style="Muted.TLabel").pack(
            side=tk.BOTTOM, fill=tk.X, padx=theme.px(6), pady=theme.px(3))
        self.survey_viewer = window
        self._viewer_points = [p for p in payload.get("points", [])
                               if isinstance(p.get("mean_db"), (int, float))]
        self._survey_data = {"freq": payload.get("spectrum_frequency_mhz"),
                             "name": path.name}
        self._viewer_draw_profile()
        self._viewer_select(0.0)

    def _viewer_draw_profile(self) -> None:
        pts = sorted(self._viewer_points, key=lambda p: p["l"])
        ons = [(p["l"], p["mean_db"]) for p in pts if p.get("kind", "on") == "on"]
        offs = [(p["l"], p["mean_db"]) for p in pts if p.get("kind") == "off"]
        if ons:
            ls, dbs = zip(*ons)
            self._viewer_profile_line.set_data(ls, dbs)
        if offs:
            ls, dbs = zip(*offs)
            self._viewer_off_line.set_data(ls, dbs)
        for line in (self._viewer_profile_line, self._viewer_off_line):
            line.set_visible(bool(line.get_xdata()))
        all_l = [p[0] for p in ons + offs] or [0.0, 1.0]
        all_db = [p[1] for p in ons + offs] or [0.0, 1.0]
        self._viewer_ax_profile.set_xlim(min(all_l) - 2, max(all_l) + 2)
        self._viewer_ax_profile.set_ylim(min(all_db) - 1.5, max(all_db) + 1.5)
        hint = f"{self._survey_data['name']} · {len(pts)} 点 · 单击曲线上任意点查看该点谱"
        if hasattr(self, "_viewer_info") and self._viewer_info is not None:
            self._viewer_info.set(hint)
        self._viewer_canvas.draw_idle()

    def _on_viewer_click(self, event) -> None:
        if event.inaxes is self._viewer_ax_profile or event.xdata is not None:
            if event.inaxes is self._viewer_ax_profile and event.xdata is not None:
                self._viewer_select(float(event.xdata))

    def _viewer_select(self, l_value: float) -> None:
        if not self._viewer_points:
            return
        best = min(self._viewer_points, key=lambda p: abs(p["l"] - l_value))
        self._viewer_sel_marker.set_data([best["l"]], [best["mean_db"]])
        self._viewer_sel_marker.set_visible(True)
        freq = self._survey_data.get("freq")
        spec = best.get("spectrum_db")
        if freq and spec and len(spec) == len(freq):
            self._viewer_spec_line.set_data(freq, spec)
            self._viewer_ax_spec.set_xlim(freq[0], freq[-1])
            pad = max(1.0, (max(spec) - min(spec)) * 0.15)
            self._viewer_ax_spec.set_ylim(min(spec) - pad, max(spec) + pad)
            exp = best.get("expected_line_mhz")
            if exp:
                self._viewer_expected_line.set_xdata([exp, exp])
                self._viewer_expected_line.set_visible(True)
            self._viewer_ax_spec.set_title(
                f"l {best['l']:.1f}° b {best['b']:+.1f}°（{best.get('kind', 'on').upper()}）"
                f"  均值 {best['mean_db']:.2f} dB", loc="left")
        else:
            self._viewer_spec_line.set_data([], [])
            self._viewer_expected_line.set_visible(False)
            self._viewer_ax_spec.set_title("该点无谱（辐射计未记录或旧格式）", loc="left")
        self._viewer_canvas.draw_idle()

    # ---------- scheduled observations ----------
    def _sched_jobs(self) -> list[dict]:
        jobs = self._cfg.get("schedules")
        return [j for j in jobs if isinstance(j, dict)] if isinstance(jobs, list) else []

    def _sched_add(self) -> None:
        hhmm = self.sched_time_var.get().strip()
        match = re.match(r"^(\d{1,2}):(\d{2})$", hhmm)
        if not match:
            messagebox.showerror("定时任务", "时刻格式应为 HH:MM。", parent=self)
            return
        hh, mm = int(match.group(1)), int(match.group(2))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            messagebox.showerror("定时任务", "时刻无效。", parent=self)
            return
        norm = f"{hh:02d}:{mm:02d}"
        action = self.sched_action_var.get()
        jobs = [j for j in self._sched_jobs() if j.get("time") != norm]
        jobs.append({"time": norm, "action": action, "enabled": True})
        self._cfg["schedules"] = jobs
        self._save_cfg()
        self._sched_fired.pop(norm, None)
        self._sched_refresh_label()
        self._log(f"定时任务已保存：{norm} {action}")

    def _sched_delete(self) -> None:
        hhmm = self.sched_time_var.get().strip()
        jobs = [j for j in self._sched_jobs() if j.get("time") != hhmm]
        if len(jobs) == len(self._sched_jobs()):
            self._log(f"没有 {hhmm} 的定时任务")
            return
        self._cfg["schedules"] = jobs
        self._save_cfg()
        self._sched_fired.pop(hhmm, None)
        self._sched_refresh_label()
        self._log(f"定时任务已删除：{hhmm}")

    def _sched_check(self) -> None:
        """Fire each due job once per local day (runs on the Tk thread)."""
        today = time.strftime("%Y-%m-%d")
        hhmm = time.strftime("%H:%M")
        fired_any = False
        for job in self._sched_jobs():
            if job.get("time") != hhmm or self._sched_fired.get(job["time"]) == today:
                continue
            self._sched_fired[job["time"]] = today
            action = job.get("action")
            self._log(f"定时任务触发：{action}")
            if action == "开始巡天":
                if self._goto_ready(quiet=True):
                    self._survey_start()
                else:
                    self._log("定时开始巡天失败：云台未连接或未标定（当天不再重试）")
            elif action == "停止巡天":
                self._survey_stop()
            elif action == "全部停止":
                self._survey_stop()
                self._stop_all()
            fired_any = True
        if fired_any:
            self._sched_refresh_label()

    def _sched_refresh_label(self) -> None:
        jobs = self._sched_jobs()
        if not jobs:
            self.sched_var.set("无定时任务")
            return
        today = time.strftime("%Y-%m-%d")
        lines = [f"{j['time']}  {j['action']}"
                 + ("  ✓今日已触发" if self._sched_fired.get(j.get("time")) == today else "")
                 for j in jobs]
        self.sched_var.set("\n".join(lines))

    def _tracking_changed(self) -> None:
        if getattr(self,'_mount_external_active',False) and not getattr(self,'_mount_dispatching',False):
            self.track_var.set(False);self._log('天文软件控制中，请在外部软件设置跟踪');return
        if getattr(self,'_survey',None) is not None and self._survey.get('type') in ('solar','observation_queue'):
            self.track_var.set(False);self._log('扫描或观测队列期间禁止普通目标跟踪');return
        self._last_track_azel = None
        self._last_track_attempt = 0.0

    def _track_tick(self) -> None:
        """Re-point at the selected target when tracking is on and the sky's
        rotation has carried it past the go-to tolerance.  Runs on the Tk
        thread at the refresh cadence; everything it needs already lives on
        the window, and the actual move reuses the closed-loop go-to."""
        if not self.track_var.get() or self._goto_busy() or self._selected is None:
            return
        if self._survey is not None or self._jog_mask:
            return
        now = time.monotonic()
        if now - self._last_track_attempt < TRACK_TICK_MS / 1000.0:
            return
        if self._goto_state is not None and not self._goto_state["arrived"]:
            if getattr(self, '_cfg', {}).get('hardware_limits_only') is True and self._last_track_attempt:
                self.track_var.set(False)
                self._log('跟踪已暂停：上次转向未到达，请检查后再开启')
                return
            self._last_track_azel = None
        az, el = self._target_azel(self._selected)
        if el <= 0.0:
            if not self._track_below:
                self._log(f"跟踪：{self._selected['name']} 已在地平线下，暂停")
                self._track_below = True
            return
        self._track_below = False
        last = self._last_track_azel
        if last is not None:
            cos_sep = (math.sin(math.radians(last[1])) * math.sin(math.radians(el))
                       + math.cos(math.radians(last[1])) * math.cos(math.radians(el))
                       * math.cos(math.radians(az - last[0])))
            drift = math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))
            if drift < TRACK_STEP_DEG:
                return
        self._last_track_attempt = now
        if self._goto_selected(quiet=True):
            self._last_track_azel = (az, el)
            self._log(f"跟踪：{self._selected['name']} 漂移超 {TRACK_STEP_DEG:g}°，重新转向")

    def _update_pointing(self) -> None:
        ptz = self.ptz
        latest = ptz.latest if ptz is not None and ptz.connected else None
        issue = pm.feedback_issue(latest, time.time(), READING_STALE_S)
        if ptz is None or not ptz.connected:
            issue = "未连接"
        if issue != getattr(self, "_pose_issue", None) or latest != self._last_ptz:
            self._pose_issue = issue
        else:
            return
        self._mapped_pose = None
        self._last_ptz = dict(latest) if not issue or issue == "反馈过期" else None
        if issue:
            self.raw_var.set(f"编码器  {issue}")
            self.point_var.set("指向：--")
            if hasattr(self, "live_equatorial"):
                self.live_equatorial.set("暂无有效指向")
            if hasattr(self, "pose_status"):
                self.pose_status.set(f"天线  ·  {issue}")
            self.chart.set_antenna(None)
            return
        self.raw_var.set(f"编码器  {latest['pan']:.2f}° / {latest['tilt']:.2f}°")
        mapping = self._az_el_from_pan_tilt(latest["pan"], latest["tilt"])
        if mapping is None or not all(_finite(v) for v in mapping):
            self.point_var.set("指向：未标定")
            if hasattr(self, "live_equatorial"):
                self.live_equatorial.set("请检查云台标定")
            if hasattr(self, "pose_status"):
                self.pose_status.set("天线  ·  请检查标定")
            self.chart.set_antenna(None)
            return
        self._mapped_pose = mapping
        if hasattr(self, "pose_status"):
            self.pose_status.set(f"天线  Az {mapping[0]:.1f}°   El {mapping[1]:.1f}°")
        az, el = mapping
        jd = am.julian_day(_utc_now())
        ra, dec = am.alt_az_to_ra_dec(az, el, self._site_lat(), am.lst_deg(jd, self._site_lon()))
        self.point_var.set(f"Az {az:6.1f}°  El {el:5.1f}°\n"
                           f"RA {(ra % 360.0) / 15:6.3f}h  Dec {dec:+6.2f}°")
        if hasattr(self, "live_equatorial"):
            self.live_equatorial.set(f"RA {(ra % 360) / 15:.3f}h    Dec {dec:+.2f}°")
        self.chart.set_antenna((az, el))

    def _cleanup(self) -> None:
        """Runs once, from the close button or when the root is destroyed."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._mount_close()
        self._close_kstars()
        self._release_ptz()
        self._queue_close()
        if getattr(self,'_sharp_client',None) is not None:self._sharp_client.close()
        self._cfg["view"] = [round(self.chart.az0, 2), round(self.chart.el0, 2),
                             round(self.chart.fov, 2)]
        self._save_cfg()
        global _instance
        if _instance is self:
            _instance = None

    def _on_close(self) -> None:
        self._cleanup()
        self.destroy()
