"""One RTL-SDR source window: receiver control, FFT worker and live plots.

Each window connects either to a local RTL2832U/R820T dongle through a
private rtl_tcp.exe process, or directly to a remote standard RTL-TCP server
such as the RK3562 spectrum daemon.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import tkinter as tk
from collections import deque
from collections.abc import Callable
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import plot_limits
import theme
from app_settings import (
    DEFAULT_REMOTE_HOST,
    DEFAULT_REMOTE_PORT,
    SOURCE_MODE_LOCAL,
    SOURCE_MODE_REMOTE,
    SOURCE_MODE_RSP1,
    SOURCE_MODE_AD9361,
    SOURCE_MODE_RSA,
    application_directory,
    hz_to_mhz_text,
    load_source_settings,
    mhz_text_to_hz,
    save_source_settings,
)
from dsp import (
    REMOVE_COMPLEX_DC,
    SHARP_CORRECT_IQ,
    SHARP_FFT_RATE,
    SHARP_SPECTRUM_ATTACK,
    SHARP_SPECTRUM_DECAY,
    SHARP_WATERFALL_ATTACK,
    SHARP_WATERFALL_DECAY,
    FrequencyAxis,
    IQChunkReader,
    SharpIQBalancer,
    blackman_harris_window,
    compute_power_spectrum,
    compute_hann_psd,
    measure_ppm,
    sharp_smooth_copy,
)
from integration import (
    BASELINE_METHOD_POLYNOMIAL,
    RFI_DEFAULT_THRESHOLD_DB,
    BackgroundReference,
    IFAverageIntegrator,
    NoncoherentIntegrator,
    TotalPowerRecorder,
    excise_narrow_spikes_db,
    rfi_detect_and_excise_db,
)
from integration_panel import IntegrationPanelMixin
from integration_checkpoints import CheckpointWriter
from solar_scan import TimedSpectrumFrame
from plot_blit import BlitManager
from plot_limits import stable_limits
from plot_tklive import LiveLabel, LiveLayer, LiveLine, LiveMarker, LiveWaterfall
from plot_waterfall import WaterfallArtist
from rtl_sdr_receiver import RtlSdrReceiver
from rsp1_native_receiver import NativeRsp1Receiver as Rsp1Receiver
from rsp1_native_integration import NativeSpectrumAverager
from ad9361_receiver import Ad9361Receiver, BLOCK_SAMPLES, DEFAULT_LO_HZ, DEFAULT_RATE_HZ
from rsa_receiver import RsaReceiver
from signal_diagnostics import INTEGRATION_QUEUE_LIMIT, ProgressQueue, age_seconds, integration_queue_full

RING_SAMPLES = 1 << 20
# Complete non-overlapping FFTs run at Fs/NFFT; drawing uses a separate budget.
# 16384 bins (146 Hz at 2.4 MS/s) is already finer than one screen column
# at full span; the old 65536 cost four times the numpy work per frame for
# no visible detail.  The FFT stepper still goes up to 262144.
PLOT_NFFT = 16384
DISPLAY_SPECTRUM_BINS = 4096
# Matplotlib redraws are substantially heavier than the FFT worker.  Keep the
# acquisition/analysis cadence independent and render the latest frame at a
# bounded rate so the Tk event loop remains responsive (docs/adr/0002).
# The spectrum is a Tk canvas line now (plot_tklive), cheap enough to follow
# every 23 Hz FFT frame; the waterfall image costs ~15 ms at 4K, so it
# scrolls at 10 Hz.
UPDATE_INTERVAL_MS = 30
WATERFALL_UPDATE_INTERVAL_S = 1.0 / 10.0
TIME_PLOT_UPDATE_INTERVAL_S = 1.0 / 8.0
PLOT_CLIM_UPDATE_EVERY = 8
TIME_PLOT_SAMPLES = 2048
# Spectrum points per screen pixel.  Max-hold binning keeps narrow peaks.
# Tk's repaint of the canvas line grows with its point count and width
# (4K, measured: 2 px / 2300 points 85 ms, 1 px / 1150 points 11 ms).
SPECTRUM_POINTS_PER_PX = 0.5
# Keep at most roughly one second of queued IQ at the default 2.4 MS/s.  When
# full, the receiver drops the oldest block so display latency cannot grow
# without bound.  The receiver exposes the drop count in the status line.
QUEUE_CHUNKS = 16
QUEUE_MAX_CHUNKS = QUEUE_CHUNKS
WATERFALL_ROWS = 160
WATERFALL_BINS = 4096
ZOOM_STEP = 1.25
MIN_SPEC_SPAN_MHZ = 0.001
MIN_TIME_SPAN_SAMPLES = 16
MIN_POWER_SPAN_DB = 5.0
MIN_IQ_SPAN_COUNTS = 10.0
SAMPLE_RATES_MHZ = ("0.960", "1.024", "1.920", "2.048", "2.400", "2.560", "3.200")


class SpectrumWindow(IntegrationPanelMixin, tk.Toplevel):
    def __init__(
        self,
        master: tk.Misc,
        slot: int = 0,
        settings: dict | None = None,
        on_close_callback: Callable[["SpectrumWindow"], None] | None = None,
        on_add_channel: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master)
        settings = dict(settings or {})
        self.slot = slot
        self._slot_settings = settings
        self.on_add_channel = on_add_channel
        self.remote_host: str | None = str(settings.get("remote_host")).strip() if settings.get("remote_host") else None
        try:
            self.remote_port = int(settings.get("remote_port") or 0)
        except (TypeError, ValueError):
            self.remote_port = 0
        self.on_close_callback = on_close_callback
        theme.style_window(self)
        geometry = str(settings.get("geometry") or f"{theme.px(1280)}x{theme.px(820)}")
        if settings.get("geometry") and "dpi_scale" not in settings:
            # Saved by a build without DPI awareness, i.e. in 96-DPI pixels.
            geometry = theme.scale_geometry(geometry, theme.SCALE)
        self.geometry(geometry)
        self.minsize(theme.px(1000), theme.px(640))

        self.iq_queue = ProgressQueue(maxsize=QUEUE_MAX_CHUNKS)
        self._diagnostic_iq_base = (0, time.monotonic())
        self._diagnostic_fft = self._diagnostic_render = (None, 0, None)
        self._diagnostic_visible = False
        self._diagnostic_plot_error = None
        self.analysis_stop = threading.Event()
        self.analysis_thread: threading.Thread | None = None
        self.analysis_lock = threading.Lock()
        self.latest_fft: tuple[np.ndarray, np.ndarray, float, float, int] | None = None
        self.analysis_nfft = BLOCK_SAMPLES if settings.get('mode') in (SOURCE_MODE_AD9361,SOURCE_MODE_RSA) else PLOT_NFFT
        self.analysis_fft_rate = SHARP_FFT_RATE
        try:
            self.analysis_average_frames = max(1, min(128, int(settings.get('fft_average_frames', 32))))
        except (TypeError, ValueError):
            self.analysis_average_frames = 32
        self.analysis_samples = 0
        self.analysis_frames = 0
        self._analysis_frame_serial = 0
        self.analysis_image_coeff = 0.0
        self.analysis_image_ratio_db = 0.0
        self.analysis_gap_discarded_samples = 0
        self.analysis_error = ""
        self._source_error = ""
        self._last_drawn_analysis_frame = -1
        self._plot_xlim_state = None
        self._plot_ylim_state = None
        self._time_xlim_state = None
        self._time_ylim_state = None
        self._redraw_pending = False
        self._starting = False
        self._local_driver_checked = False
        self.frequency_axis = FrequencyAxis()
        self._waterfall_clim_frame = -1
        self._last_waterfall_plot_time = 0.0
        self._last_time_plot_time = 0.0
        self._last_integration_plot_time = 0.0
        self._display_skipped_frames = 0
        self._plot_render_count = 0
        self._plot_render_time_ms = 0.0
        self._display_fps = 0.0
        self._fps_frames = 0
        self._fps_since = time.perf_counter()
        self.analysis_epoch = 0
        self.ring_lock = threading.RLock()
        self.iq_balancer = SharpIQBalancer(enabled=SHARP_CORRECT_IQ)
        self.receiver: RtlSdrReceiver | None = None
        self.ifaverage_plugin = None
        self._his2_profile_pending = None
        self._his2_profile_applied = None
        self.running = False
        self.samples_total = 0
        self.last_rate_time = time.time()
        self.last_rate_samples = 0
        self.sample_rate_hz = 2e6
        try:
            self.center_hz = float(self._slot_settings.get("center_hz") or 1420e6)
        except (TypeError, ValueError):
            self.center_hz = 1420e6
        self.save_file = None
        self.save_path: Path | None = None
        self.save_meta_path: Path | None = None
        self.save_samples = 0
        self.measured_rate_msps = 0.0
        self.integration = NoncoherentIntegrator()
        self._integration_checkpoint_writer = CheckpointWriter(
            application_directory() / 'exports' / 'integration_checkpoints' / f'channel_{self.slot}')
        self._checkpoint_run = None
        self._integration_started_at = self._integration_finished_at = None
        self.integration_window: tk.Toplevel | None = None
        self.integration_ax = None
        self.integration_line = None
        self.integration_canvas = None
        self.integration_cursor_line = None
        self.integration_cursor_marker = None
        self.integration_cursor_text = None
        self.integration_baseline_line = None
        self.integration_residual_line = None
        self.integration_degree_var = tk.StringVar(value="3")
        self.integration_baseline_method_var = tk.StringVar(value=BASELINE_METHOD_POLYNOMIAL)
        self.hydrogen_protection_var = tk.BooleanVar(value=True)
        self.hydrogen_protection_width_var = tk.StringVar(value="0.75")
        self.integration_display_mode_var = tk.StringVar(value="积分谱")
        self.integration_display_mode = "积分谱"
        self.integration_plot_cache = None
        self.integration_display_cache = None
        self.integration_pending: deque[TimedSpectrumFrame] = deque()
        self._diagnostic_integration_wait = (0, None)
        self._diagnostic_integration_drain = (0, 0, None)
        self.integration_frequency_mhz: np.ndarray | None = None
        self.integration_update_error = ""
        self.integration_pending_seen = 0
        self.background = BackgroundReference()
        self.background_file: str | None = None   # name of the loaded bg JSON
        self.background_duration_var = tk.StringVar(value="1")
        self.background_status_var = tk.StringVar(value="背景参考：未采集")
        self.background_ratio_var = tk.StringVar(value="100")
        self.background_apply_var = tk.BooleanVar(value=False)
        self.floor_flatten_var = tk.BooleanVar(value=False)
        self.floor_window_var = tk.StringVar(value="16384")
        self.display_blank_var = tk.BooleanVar(value=False)
        self.rfi_excise_var = tk.BooleanVar(value=False)
        self.rfi_threshold_var = tk.StringVar(value=f"{RFI_DEFAULT_THRESHOLD_DB:g}")
        self.rfi_warning_var = tk.StringVar(value="")
        self.baseline_warning_var = tk.StringVar(value="")
        self.radiometer = TotalPowerRecorder()
        self.spectral_archive = None
        self._closing_archive_window = False
        archive_interval = str(settings.get('spectral_archive_interval_seconds', '30'))
        self.spectral_archive_interval_var = tk.StringVar(
            value=archive_interval if archive_interval in ('10', '30', '60') else '30')
        archive_label = str(settings.get('spectral_archive_label', 'Target ON'))
        archive_labels = ('Target ON', 'Reference OFF', 'Calibration', 'Other')
        self.spectral_archive_label_var = tk.StringVar(
            value=archive_label if archive_label in archive_labels else 'Target ON')
        self.spectral_archive_status_var = tk.StringVar(value='未记录')
        self.radiometer_start_var = tk.StringVar(value="1420.30")
        self.radiometer_stop_var = tk.StringVar(value="1420.55")
        self.radiometer_window: tk.Toplevel | None = None
        self.radiometer_line = None
        self.radiometer_ax = None
        self.radiometer_canvas = None
        self.radiometer_value_var = tk.StringVar(value="未在记录")
        self._radiometer_limits: dict = {}
        self._radiometer_plot_time = 0.0
        self._integration_limits: dict = {}
        # Plain attributes mirror the RFI Tk vars for the analysis worker
        # thread; toggles re-sync them on the Tk thread (see
        # IntegrationPanelMixin._sync_rfi_settings).
        self.rfi_excise_enabled = False
        self.rfi_excise_threshold_db = RFI_DEFAULT_THRESHOLD_DB
        self.rfi_excise_window_bins = 16384
        self.background_protection_low_var = tk.StringVar(value="")
        self.background_protection_high_var = tk.StringVar(value="")
        self.background_protected_ranges: list[tuple[float, float]] = []
        self.background_below_count = 0
        self.background_capture_button: ttk.Button | None = None
        self.background_apply_check: ttk.Checkbutton | None = None
        self.integration_protection_drag_start: float | None = None

        self.ring = np.zeros(RING_SAMPLES, dtype=np.complex64)
        self.ring_pos = 0
        self.ring_count = 0
        # The FFT window must be generated for the exact active NFFT.  Taking
        # a prefix from a larger Blackman-Harris window samples only its near-
        # zero left edge and attenuates the spectrum by tens of decibels.
        self.window = blackman_harris_window(PLOT_NFFT)
        # Keep rendered FFT values in dB rather than converting them to the
        # SDRSharp byte range.  This preserves both over-range peaks and weak
        # signals below the former -120 dBFS floor.
        self.waterfall = np.full((WATERFALL_ROWS, WATERFALL_BINS), np.nan, dtype=np.float32)
        self.waterfall_clim = (-100.0, 0.0)
        self.display_spectrum = np.full(DISPLAY_SPECTRUM_BINS, np.nan, dtype=np.float32)
        self.avg_power: np.ndarray | None = None
        self.spec_manual_xlim: tuple[float, float] | None = None
        self.spec_manual_ylim: tuple[float, float] | None = None
        self.time_manual_xlim: tuple[float, float] | None = None
        self.time_manual_ylim: tuple[float, float] | None = None
        self.default_spec_xlim = (self.center_hz / 1e6 - 1.0, self.center_hz / 1e6 + 1.0)
        # Updated from each FFT frame until the user zooms/pans the spectrum.
        self.default_spec_ylim = (-100.0, 0.0)
        self.default_time_xlim = (0.0, float(TIME_PLOT_SAMPLES))
        self.default_time_ylim = (-128.0, 128.0)
        self._pan_state = None

        self._build_vars()
        self._build_ui()
        self._update_title()
        self.after(UPDATE_INTERVAL_MS, self._update_loop)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_vars(self) -> None:
        settings = self._slot_settings
        stored_mode = settings.get("mode")
        if stored_mode in (SOURCE_MODE_LOCAL, SOURCE_MODE_REMOTE, SOURCE_MODE_RSP1, SOURCE_MODE_AD9361,SOURCE_MODE_RSA):
            default_mode = stored_mode
        elif self.remote_host and self.remote_port:
            default_mode = SOURCE_MODE_REMOTE
        elif settings:
            default_mode = SOURCE_MODE_LOCAL
        else:
            # Fresh install: this deployment's primary use is the RK3562
            # remote board feed, so preselect remote with its addresses.
            default_mode = SOURCE_MODE_REMOTE
        self.source_mode_var = tk.StringVar(value=default_mode)
        self.ad9361_protocol_var=tk.StringVar(value=settings.get('ad9361_protocol','HIS1'))
        self.ad9361_board_var=tk.StringVar(value=settings.get('ad9361_board_host','192.168.1.10'))
        self.ad9361_board_port=int(settings.get('ad9361_board_port',1234))
        ad9361 = default_mode == SOURCE_MODE_AD9361
        self._pre_ad9361_controls = None
        self._pre_rsa_controls = None
        rsa=default_mode==SOURCE_MODE_RSA
        self.source_host_var = tk.StringVar(value=str(
            settings.get('ad9361_bind_host','0.0.0.0') if ad9361 else settings.get("remote_host") or DEFAULT_REMOTE_HOST))
        # Slot 0 defaults to the daemon's channel-0 port, slot 1 to channel 1.
        self.source_port_var = tk.StringVar(
            value=str(settings.get('ad9361_port',1234) if ad9361 else settings.get("remote_port") or (DEFAULT_REMOTE_PORT + self.slot))
        )
        if ad9361 and 'center_hz' not in settings:
            self.center_hz = DEFAULT_LO_HZ
        self.freq_var = tk.StringVar(value=hz_to_mhz_text(self.center_hz))
        self.fs_var = tk.StringVar(value=str(settings.get("fs_mhz") or ("3.5" if rsa else "40" if ad9361 else "2.400")))
        self.bw_var = tk.StringVar(value=str(settings.get("bw_mhz") or ("2" if rsa else "5" if ad9361 else "1.536")))
        self.agc_var = tk.BooleanVar(value=False if rsa else bool(settings.get("agc", not ad9361)))
        self.rtl_agc_var = tk.BooleanVar(value=bool(settings.get("rtl_agc", False)))
        self.ppm_var = tk.StringVar(value=str(settings.get("ppm") or "0"))
        self.ppm_cal_var = tk.StringVar(value="")
        self.agc_setpoint_var = tk.StringVar(value="-60")
        self.gain_var = tk.StringVar(value=str(settings.get("rsa_reference_dbm",0.) if rsa else settings.get("gain_db") or ("60" if ad9361 else "40")))
        self.lna_var = tk.StringVar(value="0")
        if ad9361:
            self._pre_ad9361_controls = ([hz_to_mhz_text(1420e6),'2.400','1.536','40',True,
                DEFAULT_REMOTE_HOST,str(DEFAULT_REMOTE_PORT+self.slot)],PLOT_NFFT)
        self.status_var = tk.StringVar(value="就绪。选择信号源后点击“开始”。")
        self.plugin_status_var = tk.StringVar(value='原版 IF Average：点击顶部按钮打开插件原窗口')
        self.pill_var = tk.StringVar(value="● 未运行")
        self.metric_vars = {
            key: tk.StringVar(value="—")
            for key in ("peak", "floor", "rbw", "rate", "iq", "clip", "drops", "fps")
        }
        self.plot_smoothing_var = tk.BooleanVar(value=True)
        # The IQ time plot costs a draw and a Tk copy every few frames; it is
        # off unless the user asks for it.
        self.show_time_var = tk.BooleanVar(value=bool(settings.get("show_iq_plot", False)))
        self.save_var = tk.StringVar(value="")
        self.time_depth_var = tk.IntVar(value=TIME_PLOT_SAMPLES)
        self.cursor2_freq_var = tk.StringVar(value="")
        self.nfft_var = tk.IntVar(value=self.analysis_nfft)
        self.fft_average_var = tk.IntVar(value=self.analysis_average_frames)
        self.integration_duration_var = tk.StringVar(value="1")
        method = settings.get('integration_method', '定时累计')
        from integration import MANUAL_AVERAGE_METHOD
        self.integration_method_var = tk.StringVar(
            value=method if method in ('定时累计','IF Average',MANUAL_AVERAGE_METHOD) else '定时累计')
        self.if_intermediate_var = tk.StringVar(value=str(settings.get('if_intermediate_frames',32)))
        self.if_dynamic_var = tk.StringVar(value=str(settings.get('if_dynamic_groups',32)))
        self.integration_display_gain_var = tk.StringVar(value='1')
        self.integration_display_level_var = tk.StringVar(value='0')
        self.integration_status_var = tk.StringVar(value="非相干积分：未开始")
        self.background_duration_var.set("1")
        self.background_status_var.set("背景参考：未采集")

    def _build_ui(self) -> None:
        pad = theme.px(10)
        top = ttk.Frame(self, style="Bar.TFrame", padding=(pad, theme.px(8)))
        top.pack(side=tk.TOP, fill=tk.X)

        self.run_button = ttk.Button(
            top, text="▶  开始", style="Accent.TButton", width=8, command=self.toggle_receiver
        )
        self.run_button.pack(side=tk.LEFT)
        self.pill_label = ttk.Label(top, textvariable=self.pill_var, style="Idle.Pill.TLabel")
        self.pill_label.pack(side=tk.LEFT, padx=(pad, theme.px(12)))

        ttk.Label(top, text="中心频率", style="Muted.TLabel").pack(side=tk.LEFT)
        self.freq_entry = ttk.Entry(
            top, textvariable=self.freq_var, width=13, style="Freq.TEntry",
            font=(theme.MONO_FONT, 17, "bold"), justify=tk.RIGHT,
        )
        self.freq_entry.pack(side=tk.LEFT, padx=(theme.px(6), theme.px(4)))
        for sequence in ("<Return>", "<KP_Enter>"):
            self.freq_entry.bind(sequence, lambda _event: self.apply_frequency())
        ttk.Label(top, text="MHz", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, theme.px(10)))
        for text, delta in (("−1M", -1e6), ("−100k", -100e3), ("+100k", 100e3), ("+1M", 1e6)):
            ttk.Button(
                top, text=text, style="Small.TButton", width=5,
                command=lambda d=delta: self.step_frequency(d),
            ).pack(side=tk.LEFT, padx=1)

        self.save_button = ttk.Button(top, text="● 录制 IQ", command=self.toggle_save, width=10)
        self.save_button.pack(side=tk.RIGHT)
        ttk.Button(
            top, text="IF Average 插件", width=13,
            command=self.open_ifaverage_plugin,
        ).pack(side=tk.RIGHT, padx=(0, theme.px(6)))
        ttk.Button(top, text="星图 / 云台", width=9, command=self.open_star_window).pack(
            side=tk.RIGHT, padx=(0, theme.px(6))
        )

        tk.Frame(self, bg=theme.BORDER, height=1).pack(side=tk.TOP, fill=tk.X)
        strip = ttk.Frame(self, style="Deck.TFrame", padding=(pad, theme.px(7)))
        strip.pack(side=tk.TOP, fill=tk.X)
        # Reserve stable column widths so changing FFT values do not move
        # neighbouring metrics or force the plot to resize on every frame.
        cells = []
        for key, label, width in (
            ("peak", "峰值频率与功率", 29), ("floor", "噪声底", 12), ("rbw", "RBW  /  FFT 点数", 21),
            ("rate", "接收速率", 15), ("iq", "IQ RMS", 26), ("clip", "削波", 11),
            ("drops", "丢块 / 显示跳帧", 16), ("fps", "显示 FPS", 17),
        ):
            cell = ttk.Frame(strip, style="Deck.TFrame", padding=(theme.px(3), 0))
            ttk.Label(cell, text=label, style="Scope.TLabel").pack(anchor=tk.W)
            ttk.Label(cell, textvariable=self.metric_vars[key], width=width,
                      foreground=theme.ACCENT if key == "peak" else theme.TEXT,
                      style="ScopeValue.TLabel").pack(anchor=tk.W, pady=(theme.px(2), 0))
            cells.append(cell)

        def layout_metrics(event):
            columns = 8 if event.width >= sum(cell.winfo_reqwidth() for cell in cells) + 2*pad else 4
            if getattr(strip, "_cols", None) == columns:
                return
            strip._cols = columns
            for col in range(8):
                strip.columnconfigure(col, weight=int(col < columns))
            for i, cell in enumerate(cells):
                cell.grid(row=i//columns, column=i%columns, sticky="w", pady=theme.px(1))

        strip.bind("<Configure>", layout_metrics)
        for i, cell in enumerate(cells):
            cell.grid(row=i//4, column=i%4, sticky="w")
        tk.Frame(self, bg=theme.BORDER, height=1).pack(side=tk.TOP, fill=tk.X)

        status = ttk.Frame(self, style="App.TFrame", padding=(pad, theme.px(4)))
        status.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(status, textvariable=self.status_var, style="Status.TLabel").pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Label(status, textvariable=self.save_var, style="Status.TLabel").pack(side=tk.RIGHT)
        ttk.Label(self,textvariable=self.plugin_status_var,style='Status.TLabel').pack(side=tk.BOTTOM,fill=tk.X,padx=pad)

        body = ttk.Frame(self, style="App.TFrame")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.sidebar = theme.ScrollableControls(body, 274, fit_width=True)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self._sidebar_rule = tk.Frame(body, bg=theme.BORDER, width=1)
        self._sidebar_rule.pack(side=tk.LEFT, fill=tk.Y)
        self._plot_area = ttk.Frame(body, style="Deck.TFrame")
        self._plot_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_sidebar(self.sidebar.content)
        self.sidebar.bind_controls()
        self._build_scope_bar(self._plot_area)
        self._build_figure(self._plot_area)
        self._apply_source_mode_state()
        self._set_running_ui(False)

    def _build_scope_bar(self, parent):
        p = theme.px
        bar = ttk.Frame(parent, style="Deck.TFrame", padding=(p(12), p(4), p(14), 0))
        bar.pack(fill="x")
        self._sidebar_toggle = ttk.Button(bar, text="收起参数", style="Tool.TButton", command=self._toggle_sidebar)
        self._sidebar_toggle.pack(side="left")
        ttk.Label(bar, text="功率谱", style="Deck.TLabel", foreground=theme.TEXT,
                  font=(theme.UI_FONT, 10, "bold")).pack(side="left", padx=(p(14), p(7)))
        canvas = tk.Canvas(bar, width=p(22), height=p(12), bg=theme.INK, highlightthickness=0)
        canvas.pack(side="left")
        canvas.create_line(0, p(6), p(22), p(6), fill=theme.SPECTRUM, width=p(1.5))
        self._scale_low = tk.StringVar(self, value="—")
        self._scale_high = tk.StringVar(self, value="—")
        self._scale_unit = tk.StringVar(self, value="dBFS")
        ttk.Label(bar, textvariable=self._scale_unit, style="Deck.TLabel", font=(theme.MONO_FONT, 9)).pack(side="right")
        ttk.Label(bar, textvariable=self._scale_high, style="Deck.TLabel", font=(theme.MONO_FONT, 9)).pack(
            side="right", padx=(p(5),p(4)))
        width = p(104)
        ramp = tk.Canvas(bar, width=width, height=p(7), bg=theme.INK, highlightthickness=0)
        ramp.pack(side="right")
        for i, rgb in enumerate(theme.WATERFALL_CMAP(np.linspace(0, 1, width), bytes=True)):
            ramp.create_line(i, 0, i, p(7), fill="#%02x%02x%02x" % tuple(rgb[:3]))
        ttk.Label(bar, textvariable=self._scale_low, style="Deck.TLabel", font=(theme.MONO_FONT, 9)).pack(
            side="right", padx=p(5))
        ttk.Label(bar, text="瀑布色标", style="Deck.TLabel").pack(side="right", padx=p(3))

    def _toggle_sidebar(self):
        if self.sidebar.winfo_manager():
            self.sidebar.pack_forget()
            self._sidebar_rule.pack_forget()
            self._sidebar_toggle.configure(text="显示参数")
        else:
            self.sidebar.pack(side=tk.LEFT, fill=tk.Y, before=self._plot_area)
            self._sidebar_rule.pack(side=tk.LEFT, fill=tk.Y, before=self._plot_area)
            self._sidebar_toggle.configure(text="收起参数")

    def _update_scale(self):
        lo, hi = self.waterfall_img.get_clim()
        self._scale_low.set(f"{lo:.1f}")
        self._scale_high.set(f"{hi:.1f}")

    @staticmethod
    def _section(parent: tk.Misc, title: str, first: bool = False) -> ttk.Frame:
        heading = ttk.Frame(parent)
        heading.pack(fill=tk.X, pady=(0 if first else theme.px(12), theme.px(5)))
        ttk.Label(heading, text=title, style="Section.TLabel").pack(side=tk.LEFT)
        tk.Frame(heading, bg=theme.BORDER, height=1).pack(side=tk.LEFT, fill=tk.X, expand=True,
                                                        padx=(theme.px(9), 0))
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X)
        frame.columnconfigure(1, weight=1)
        return frame

    @staticmethod
    def _field(frame: ttk.Frame, row: int, label: str, widget: tk.Widget):
        text_label=ttk.Label(frame, text=label, style="Muted.TLabel")
        text_label.grid(
            row=row, column=0, sticky=tk.W, padx=(0, theme.px(8)), pady=theme.px(2)
        )
        widget.grid(row=row, column=1, sticky=tk.EW, pady=theme.px(2))
        return text_label

    def _stepper(self, frame: ttk.Frame, variable: tk.Variable, on_dec, on_inc) -> ttk.Frame:
        box = ttk.Frame(frame)
        ttk.Button(box, text="−", width=3, style="Small.TButton", command=on_dec).pack(side=tk.LEFT)
        ttk.Label(box, textvariable=variable, width=8, anchor=tk.CENTER, font=(theme.MONO_FONT, 10)).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(box, text="+", width=3, style="Small.TButton", command=on_inc).pack(side=tk.LEFT)
        return box

    def _build_sidebar(self, sidebar: ttk.Frame) -> None:
        ttk.Button(sidebar,text='内置积分与定时累计', style='Tool.TButton',
            command=lambda:self.open_integration_window(auto_start=True)).pack(fill=tk.X,pady=(0,theme.px(6)))
        source = self._section(sidebar, "信号源", first=True)
        self.source_mode_combo = ttk.Combobox(
            source, textvariable=self.source_mode_var, width=16,
            values=(SOURCE_MODE_LOCAL, SOURCE_MODE_REMOTE, SOURCE_MODE_RSP1, SOURCE_MODE_AD9361,SOURCE_MODE_RSA),
            state="readonly",
        )
        self.source_mode_combo.bind("<<ComboboxSelected>>", self._on_source_mode_selected)
        self._field(source, 0, "模式", self.source_mode_combo)
        self.source_host_entry = ttk.Entry(source, textvariable=self.source_host_var, width=16)
        self.source_host_label = ttk.Label(source, text='主机', style='Muted.TLabel')
        self.source_host_label.grid(row=1,column=0,sticky=tk.W,padx=(0,theme.px(8)))
        self.source_host_entry.grid(row=1,column=1,sticky=tk.EW)
        self.source_port_entry = ttk.Entry(source, textvariable=self.source_port_var, width=8)
        self._field(source, 2, "端口", self.source_port_entry)
        self.source_note_var = tk.StringVar(value='')
        self.ad9361_protocol_label=ttk.Label(source,text='板端协议',style='Muted.TLabel')
        self.ad9361_protocol_label.grid(row=3,column=0,sticky=tk.W)
        self.ad9361_protocol_combo=ttk.Combobox(source,textvariable=self.ad9361_protocol_var,
            values=('HIS2','HIS1'),state='readonly',width=12)
        self.ad9361_protocol_combo.grid(row=3,column=1,sticky=tk.EW)
        self.ad9361_protocol_combo.bind('<<ComboboxSelected>>',lambda event:self._apply_source_mode_state())
        self.ad9361_board_label=ttk.Label(source,text='板卡 IP',style='Muted.TLabel')
        self.ad9361_board_label.grid(row=4,column=0,sticky=tk.W)
        self.ad9361_board_entry=ttk.Entry(source,textvariable=self.ad9361_board_var,width=16)
        self.ad9361_board_entry.grid(row=4,column=1,sticky=tk.EW)
        ttk.Label(source,textvariable=self.source_note_var,style='Muted.TLabel',
                  wraplength=theme.px(230)).grid(row=5,column=0,columnspan=2,sticky=tk.W)
        if self.on_add_channel is not None:
            ttk.Button(source, text="＋ 打开通道 1", style="Small.TButton",
                       command=self.on_add_channel).grid(
                row=6, column=0, columnspan=2, sticky=tk.EW, pady=theme.px(2)
            )

        tuner = self._section(sidebar, "采样与增益")
        self.fs_combo = ttk.Combobox(tuner, textvariable=self.fs_var, width=10, values=SAMPLE_RATES_MHZ)
        self._field(tuner, 0, "采样率 MS/s", self.fs_combo)
        self.gain_spin = ttk.Spinbox(tuner, from_=0, to=50, increment=1, textvariable=self.gain_var, width=8)
        self.gain_spin.bind("<Return>", lambda _event: self.apply_gain())
        self.gain_field_label=self._field(tuner, 1, "增益 dB", self.gain_spin)
        self.agc_check=ttk.Checkbutton(tuner, text="Tuner AGC", variable=self.agc_var)
        self.agc_check.grid(
            row=2, column=0, sticky=tk.W, pady=theme.px(2)
        )
        ttk.Button(tuner, text="应用增益", style="Small.TButton", command=self.apply_gain).grid(
            row=2, column=1, sticky=tk.E, pady=theme.px(2)
        )
        self.rtl_agc_check = ttk.Checkbutton(tuner, text="RTL AGC", variable=self.rtl_agc_var)
        self.rtl_agc_check.grid(row=3, column=0, sticky=tk.W, pady=theme.px(2))
        self.ppm_spin = ttk.Spinbox(tuner, from_=-200, to=200, increment=0.5,
                                    textvariable=self.ppm_var, width=8)
        self.ppm_spin.bind("<Return>", lambda _event: self.apply_gain())
        self._field(tuner, 4, "PPM 校准", self.ppm_spin)
        cal_row = ttk.Frame(tuner)
        cal_row.grid(row=5, column=0, columnspan=2, sticky=tk.EW, pady=theme.px(2))
        ttk.Label(cal_row, text="载波 MHz", style="Muted.TLabel").pack(side=tk.LEFT)
        self.ppm_cal_entry = ttk.Entry(cal_row, textvariable=self.ppm_cal_var, width=12)
        self.ppm_cal_entry.pack(side=tk.LEFT, padx=(theme.px(4), theme.px(4)))
        self.ppm_cal_button = ttk.Button(
            cal_row, text="测PPM", style="Small.TButton", command=self._measure_ppm
        )
        self.ppm_cal_button.pack(side=tk.LEFT)
        self.ppm_cal_entry.bind("<Return>", lambda _event: self._measure_ppm())

        display = self._section(sidebar, "频谱显示")
        self._field(display, 0, "FFT 点数", self._stepper(display, self.nfft_var, self._dec_nfft, self._inc_nfft))
        self._field(
            display, 1, "时域点数",
            self._stepper(display, self.time_depth_var, self._dec_time_depth, self._inc_time_depth),
        )
        ttk.Checkbutton(display, text="显示平滑", variable=self.plot_smoothing_var).grid(
            row=2, column=0, sticky=tk.W, pady=theme.px(2)
        )
        ttk.Button(display, text="复位缩放", style="Small.TButton", command=self.reset_zoom).grid(
            row=2, column=1, sticky=tk.E, pady=theme.px(2)
        )
        ttk.Checkbutton(
            display, text="显示 IQ 时域图", variable=self.show_time_var, command=self._toggle_time_plot,
        ).grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=theme.px(2))
        self.fft_average_combo = ttk.Combobox(
            display, textvariable=self.fft_average_var, values=(1, 4, 8, 16, 32, 64, 128),
            width=8, state='readonly')
        self.fft_average_combo.bind('<<ComboboxSelected>>', self._change_fft_average)
        self._field(display, 4, 'RSP1 平均帧数', self.fft_average_combo)

        marker = self._section(sidebar, "标记 C2")
        cursor_entry = ttk.Entry(marker, textvariable=self.cursor2_freq_var, width=14)
        cursor_entry.bind("<Return>", lambda _event: self._set_cursor2_freq())
        self._field(marker, 0, "频率 MHz", cursor_entry)
        buttons = ttk.Frame(marker)
        buttons.grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(theme.px(2), 0))
        ttk.Button(buttons, text="找峰值", style="Small.TButton", command=self._peak_cursor2).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Button(buttons, text="清除", style="Small.TButton", command=self._clear_cursor2).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(theme.px(4), 0)
        )

        ttk.Label(
            sidebar,
            text="滚轮：缩放频率\nCtrl+滚轮：缩放功率\n左键拖动：平移\n右键：复位该图",
            style="Muted.TLabel", justify=tk.LEFT,
        ).pack(side=tk.BOTTOM, anchor=tk.W, pady=(theme.px(16), 0))
        # All widgets exist now: apply the source-mode control states.
        self._apply_source_mode_state()

    def _build_figure(self, parent: ttk.Frame) -> None:
        self.fig = Figure(figsize=(11.4, 7.2), dpi=theme.figure_dpi())
        theme.style_figure(self.fig)
        self.ax_spec = self.fig.add_axes((0.06, 0.6, 0.92, 0.35))
        self.ax_waterfall = self.fig.add_axes((0.06, 0.3, 0.92, 0.28))
        self.ax_time = self.fig.add_axes((0.06, 0.05, 0.92, 0.2))
        for ax in (self.ax_spec, self.ax_waterfall, self.ax_time):
            theme.style_axes(ax, grid=ax is not self.ax_waterfall)
        (self.i_line,) = self.ax_time.plot([], [], lw=0.8, color=theme.I_TRACE, label="I")
        (self.q_line,) = self.ax_time.plot([], [], lw=0.8, color=theme.Q_TRACE, label="Q")
        self.waterfall_img = WaterfallArtist(
            self.ax_waterfall,
            self.waterfall,
            cmap=theme.WATERFALL_CMAP,
            clim=self.waterfall_clim,
            extent=(self.center_hz / 1e6 - 1.0, self.center_hz / 1e6 + 1.0, 0, WATERFALL_ROWS),
        )
        self.ax_spec.set_xlim(*self.default_spec_xlim)
        self.ax_spec.set_ylim(*self.default_spec_ylim)
        self.ax_waterfall.set_xlim(*self.default_spec_xlim)
        self.ax_waterfall.set_ylim(0, WATERFALL_ROWS)
        self.ax_spec.set_ylabel("功率 (dBFS)")
        self.ax_spec.tick_params(labelbottom=False)
        self.ax_waterfall.set_ylabel("瀑布图")
        self.ax_waterfall.set_yticks([])
        self.ax_waterfall.set_xlabel("频率 (MHz)")
        self.ax_time.set_xlabel("采样点")
        self.ax_time.set_ylabel("IQ (ADC 计数)")
        self.ax_time.set_ylim(-128, 128)
        legend = self.ax_time.legend(loc="upper right", ncol=2, fontsize=8, frameon=True)
        legend.get_frame().set_facecolor(theme.PANEL)
        legend.get_frame().set_edgecolor(theme.BORDER)
        for text in legend.get_texts():
            text.set_color(theme.TEXT)

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        theme.fix_canvas_dpi(self.canvas)
        widget = self.canvas.get_tk_widget()
        widget.configure(background=theme.PLOT_FIG, highlightthickness=0)
        widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_button_press)
        self.canvas.mpl_connect("button_release_event", self._on_button_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.canvas.mpl_connect("axes_leave_event", self._on_axes_leave)
        self.canvas.mpl_connect("resize_event", self._layout_main_figure)
        # Spectrum trace, cursors and waterfall are native canvas items
        # (plot_tklive): no per-frame Agg drawing or megapixel Tk copies.
        # Only the optional IQ plot still blits.
        self.live = LiveLayer(self.canvas)
        self.live_waterfall = LiveWaterfall(self.live, self.ax_waterfall, self.waterfall_img)
        self.spec_line = LiveLine(self.live, self.ax_spec, color=theme.SPECTRUM, width_px=1)
        self.spec_cursor_marker = LiveMarker(self.live, self.ax_spec, color=theme.CURSOR, size_pt=9)
        self.cursor2_marker = LiveMarker(self.live, self.ax_spec, color=theme.CURSOR2, size_pt=10)
        label = dict(fill=theme.PANEL, outline=theme.BORDER, family=theme.MONO_FONT)
        self.cursor2_text = LiveLabel(self.live, self.ax_spec, 0.99, 0.96, color=theme.CURSOR2,
                                      ha="right", **label)
        self.spec_cursor_text = LiveLabel(self.live, self.ax_spec, 0.01, 0.96, color=theme.CURSOR, **label)
        self.main_blit = BlitManager(self.canvas, {self.ax_time: (self.i_line, self.q_line)})
        self._layout_main_figure()

    def _layout_main_figure(self, _event=None) -> None:
        """Place the axes with fixed pixel margins for tick labels; without
        the IQ plot the spectrum and waterfall share its height."""
        width, height = (max(int(v), 1) for v in self.canvas.get_width_height())
        left, right, top, bottom = (theme.px(v) for v in (65, 39, 13, 43))
        show_time = bool(self.show_time_var.get())
        self.ax_time.set_visible(show_time)
        gap_spec_wf, gap_wf_time = theme.px(6), theme.px(46) if show_time else 0
        usable = max(height - top - bottom - gap_spec_wf - gap_wf_time, theme.px(60))
        shares = (0.44, 0.33, 0.23) if show_time else (0.57, 0.43, 0.0)
        h_spec, h_wf, h_time = (usable * share for share in shares)
        x0 = left / width
        w = max(width - left - right, 10) / width
        y_time = bottom
        y_wf = y_time + h_time + gap_wf_time
        y_spec = y_wf + h_wf + gap_spec_wf
        self.ax_time.set_position((x0, y_time / height, w, h_time / height))
        self.ax_waterfall.set_position((x0, y_wf / height, w, h_wf / height))
        self.ax_spec.set_position((x0, y_spec / height, w, h_spec / height))

    def _on_source_mode_selected(self, _event=None) -> None:
        if self.running:
            return
        if self.save_file is not None:
            self._stop_save()  # A file must never switch between int16 and API float32.
        variables = (self.freq_var,self.fs_var,self.bw_var,self.gain_var,self.agc_var,
                     self.source_host_var,self.source_port_var)
        rsa=self.source_mode_var.get()==SOURCE_MODE_RSA
        if not rsa and self._pre_rsa_controls is not None:
            values,nfft=self._pre_rsa_controls
            for var,value in zip(variables,values):var.set(value)
            self._pre_rsa_controls=None;self._set_nfft(nfft)
        if self.source_mode_var.get() == SOURCE_MODE_AD9361:
            if self._pre_ad9361_controls is None:
                self._pre_ad9361_controls = ([v.get() for v in variables], self.analysis_nfft)
                for var,value in zip(variables,(hz_to_mhz_text(DEFAULT_LO_HZ),'40','5','60',False,
                    self._slot_settings.get('ad9361_bind_host','0.0.0.0'),self._slot_settings.get('ad9361_port','1234'))):
                    var.set(value)
                self._set_nfft(min(self.analysis_nfft,BLOCK_SAMPLES))
        elif self._pre_ad9361_controls is not None:
            values,nfft = self._pre_ad9361_controls
            for var,value in zip(variables,values):var.set(value)
            self._pre_ad9361_controls = None
            self._set_nfft(nfft)
        if rsa and self._pre_rsa_controls is None:
            self._pre_rsa_controls=([v.get() for v in variables],self.analysis_nfft)
            for var,value in zip(variables,(hz_to_mhz_text(1420e6),'3.5','2','0',False,'','0')):var.set(value)
            self._set_nfft(8192)
        self._apply_source_mode_state()

    def _apply_source_mode_state(self) -> None:
        mode = self.source_mode_var.get()
        ad9361 = mode == SOURCE_MODE_AD9361
        rsa = mode == SOURCE_MODE_RSA
        remote = mode in (SOURCE_MODE_REMOTE,SOURCE_MODE_AD9361)
        state = tk.NORMAL if remote and not self.running else tk.DISABLED
        self.source_host_entry.configure(state=state)
        self.source_port_entry.configure(state=state)
        self.source_host_label.configure(text='监听 IP' if ad9361 else '主机')
        his2=self.ad9361_protocol_var.get()=='HIS2'
        self.source_note_var.set(('HIS2：自动HI21握手；频率/采样率/带宽/增益使用板端回读。FFT≤8192。'
            if his2 else 'HIS1旧协议：被动接收；射频参数为用户声明。FFT≤8192。') if ad9361 else '')
        if rsa:self.source_note_var.set('RSA_API float32原始IQ → 真实IF Average插件；采样率由带宽自动回读。独立记录有空隙；参考电平不是接收增益。请在SignalVu-PC释放设备。')
        for widget in (self.ad9361_protocol_label,self.ad9361_protocol_combo,self.ad9361_board_label,self.ad9361_board_entry):
            if ad9361:widget.grid()
            else:widget.grid_remove()
        self.ad9361_protocol_combo.configure(state='readonly' if ad9361 and not self.running else tk.DISABLED)
        self.ad9361_board_entry.configure(state=tk.NORMAL if ad9361 and his2 and not self.running else tk.DISABLED)
        # RTL-only controls: RTL AGC and PPM apply to rtl_tcp only.
        rsp1 = mode == SOURCE_MODE_RSP1
        try:
            self.gain_spin.configure(from_=-130 if rsa else 0,to=30 if rsa else 76 if ad9361 else 50)
            self.gain_field_label.configure(text='参考电平 dBm' if rsa else '增益 dB')
            self.fs_combo.configure(values=('2.5','40') if ad9361 else SAMPLE_RATES_MHZ)
            self.fs_combo.configure(state=tk.DISABLED if rsa or self.running else 'readonly')
            self.agc_check.configure(state=tk.DISABLED if rsa else tk.NORMAL)
            self.rtl_agc_check.configure(state=tk.DISABLED if rsp1 or ad9361 else tk.NORMAL)
            self.ppm_spin.configure(state=tk.DISABLED if rsp1 or ad9361 else tk.NORMAL)
            self.ppm_cal_entry.configure(state=tk.DISABLED if rsp1 or ad9361 else tk.NORMAL)
            self.ppm_cal_button.configure(state=tk.DISABLED if rsp1 or ad9361 else tk.NORMAL)
            self.fft_average_combo.configure(state='readonly' if rsp1 else tk.DISABLED)
            if rsa:
                self.fs_combo.configure(state=tk.DISABLED)
                self.agc_check.configure(state=tk.DISABLED)
                self.rtl_agc_check.configure(state=tk.DISABLED);self.ppm_spin.configure(state=tk.DISABLED)
                self.ppm_cal_entry.configure(state=tk.DISABLED);self.ppm_cal_button.configure(state=tk.DISABLED)
        except AttributeError:
            pass    # built later in the sidebar; re-applied at the end of it

    def _source_description(self) -> str:
        if self.source_mode_var.get() == SOURCE_MODE_RSA:return 'RSA306B · Tektronix RSA_API / float32 IQ'
        if self.source_mode_var.get() == SOURCE_MODE_AD9361:
            return f'AD9361 UDP 监听 {self.remote_host or self.source_host_var.get()}:{self.remote_port or self.source_port_var.get()}'
        if self.source_mode_var.get() == SOURCE_MODE_RSP1:
            return "RSP1 (SDRplay)"
        if self.remote_host and self.remote_port:
            return f"远程 {self.remote_host}:{self.remote_port}"
        return "本地 USB"

    def _source_diagnostics_snapshot(self):
        receiver = self.receiver
        if receiver is None:
            return getattr(self, '_last_source_diagnostics', None)
        telemetry = getattr(receiver, 'telemetry', None)
        if callable(telemetry):
            try:
                return telemetry()
            except Exception:
                pass
        # RTL and the native RSP1 receiver expose counters directly rather
        # than through telemetry(). Snapshot them before receiver is cleared
        # so an exported integration remains auditable after Stop.
        return {
            'source_type': type(receiver).__name__,
            'center_hz': float(getattr(receiver, 'center_hz', self.center_hz) or self.center_hz),
            'sample_rate_hz': float(
                getattr(receiver, 'effective_sample_rate_hz', 0.0)
                or getattr(receiver, 'sample_rate_hz', self.sample_rate_hz)
                or self.sample_rate_hz
            ),
            'device_serial': str(getattr(receiver, 'serial', '') or ''),
            'initialized': bool(getattr(receiver, 'initialized', False)),
            'receiver_dropped_blocks': int(getattr(receiver, 'dropped_chunks', 0) or 0),
            'samples_published': int(getattr(receiver, 'samples_published', 0) or 0),
            'api_samples_total': int(getattr(receiver, 'api_samples_total', 0) or 0),
            'missing_api_samples': int(getattr(receiver, 'missing_api_samples', 0) or 0),
            'native_queue_dropped_samples': int(
                getattr(receiver, 'native_queue_dropped_samples', 0) or 0
            ),
            'reset_events': int(getattr(receiver, 'reset_events', 0) or 0),
            'overload_events': int(getattr(receiver, 'overload_events', 0) or 0),
            'last_error': str(getattr(receiver, 'last_error', '') or ''),
        }

    def diagnostics_progress(self, now: float) -> dict:
        """Read live pipeline markers without entering Tk or copying arrays."""
        epoch = self.analysis_epoch
        before, started = self._diagnostic_iq_base
        blocks, last_block = self.iq_queue.progress
        fft_epoch, fft_sequence, fft_at = self._diagnostic_fft
        render_epoch, render_sequence, render_at = self._diagnostic_render
        wait_epoch, wait_since = self._diagnostic_integration_wait
        drain_epoch, drained, drain_at = self._diagnostic_integration_drain
        receiver = self.receiver
        capture = None
        if getattr(receiver, 'burst_iq', False):
            telemetry = receiver.telemetry()
            rsa = getattr(receiver, 'float_iq', False)
            keys = ("records_received", "records_rejected", "complete_blocks") if rsa else (
                "received_packets", "complete_blocks", "incomplete_blocks", "invalid_packets",
                "old_session_packets", "foreign_packets", "transient_socket_errors")
            capture = {"kind": "rsa_iq_records" if rsa else "udp", "protocol": telemetry["protocol"],
                       "age_seconds": telemetry.get("input_age_seconds"),
                       **{key: telemetry[key] for key in keys if key in telemetry}}
        plugin_progress = getattr(self.ifaverage_plugin, 'diagnostics_progress', None)
        return {
            "slot": self.slot, "running": self.running, "analysis_epoch": epoch,
            "epoch_age_seconds": age_seconds(now, started), "capture": capture,
            "iq": {"complete_blocks": max(0, blocks - before),
                   "age_seconds": age_seconds(now, last_block) if blocks > before else None,
                   "queued_blocks": self.iq_queue.qsize(),
                   "receiver_dropped_blocks": getattr(receiver, 'dropped_chunks', None)},
            "fft": {"sequence": fft_sequence if fft_epoch == epoch else 0,
                    "age_seconds": age_seconds(now, fft_at) if fft_epoch == epoch else None,
                    "pending_integration_frames": len(self.integration_pending),
                    "error": self.analysis_error or None},
            "integration_queue": {"pending_frames": len(self.integration_pending),
                "capacity_frames": INTEGRATION_QUEUE_LIMIT,
                "producer_wait_seconds": age_seconds(now, wait_since) if wait_epoch == epoch else None,
                "consumed_frames": drained if drain_epoch == epoch else 0,
                "consumer_age_seconds": age_seconds(now, drain_at) if drain_epoch == epoch else None},
            "integration_checkpoint": self._integration_checkpoint_writer.status,
            "render": {"visible": self._diagnostic_visible,
                       "fft_sequence": render_sequence if render_epoch == epoch else 0,
                       "age_seconds": age_seconds(now, render_at) if render_epoch == epoch else None,
                       "error": self._diagnostic_plot_error},
            "ifaverage": None if plugin_progress is None else plugin_progress(now),
        }

    def diagnostics_snapshot(self, now: float) -> dict:
        """Read counters and settings on Tk's thread without touching IQ arrays."""
        receiver = self.receiver
        selected = self.source_mode_var.get()
        source = {SOURCE_MODE_LOCAL: "rtl_usb", SOURCE_MODE_REMOTE: "rtl_tcp",
                  SOURCE_MODE_RSP1: "rsp1", SOURCE_MODE_AD9361: "ad9361",
                  SOURCE_MODE_RSA: "rsa306b"}.get(selected, "unknown")
        receipt = getattr(self, "last_scientific_receipt", None)
        fft_age = (round(max(0.0, now - receipt), 3)
                   if receipt is not None and self.last_scientific_epoch == self.analysis_epoch else None)
        source_error = self._source_error or getattr(receiver, "last_error", "")
        if source_error or self.analysis_error:
            state = "error"
        elif self._starting:
            state = "starting"
        elif not self.running:
            state = "stopped"
        elif fft_age is None:
            state = "waiting_for_fft"
        else:
            state = "receiving" if fft_age < 2 else "no_recent_fft"

        integration = self.integration
        sliding = isinstance(integration, IFAverageIntegrator)
        panel_open = self.integration_window is not None
        wall_seconds = age_seconds(self._integration_finished_at or now, self._integration_started_at)
        if integration.finished:
            integration_state = "finished"
        elif integration.paused:
            integration_state = "paused"
        elif self.background.capturing:
            integration_state = "background_capture"
        elif not (panel_open or self.radiometer.recording or getattr(self, "beam_observer", None) is not None):
            integration_state = "not_started"
        elif state != "receiving":
            integration_state = "waiting_for_data"
        else:
            integration_state = "accumulating" if integration.frame_count else "waiting_for_data"

        plugin = self.ifaverage_plugin
        bridge = None
        if plugin is not None:
            ack = plugin.last_ack_monotonic
            ack_age = None if ack is None else round(max(0.0, now - ack), 3)
            if plugin.failed:
                bridge_state = "failed"
            elif not plugin.alive:
                bridge_state = "stopped"
            elif plugin.ready is None:
                bridge_state = "starting"
            elif state != "receiving":
                bridge_state = "waiting_for_iq"
            elif ack_age is None:
                bridge_state = "waiting_for_ack"
            else:
                bridge_state = "receiving" if ack_age < 2 else "no_recent_ack"
            bridge = {
                "state": bridge_state,
                "message": plugin.message,
                "acked_blocks": plugin.sent_blocks,
                "last_ack_age_seconds": ack_age,
                "processed_ffts_at_last_ack": plugin.plugin_processed_ffts,
                "bridge_dropped_blocks": plugin.dropped_blocks,
                "plugin_dropped_samples_at_last_ack": plugin.plugin_dropped_samples,
            }

        telemetry = self._source_diagnostics_snapshot() if receiver is not None else None
        capture_keys = ("protocol", "configuration_authority", "capture_mode", "input_age_seconds",
                        "hello_sent", "received_packets", "complete_blocks", "incomplete_blocks", "missing_blocks",
                        "invalid_packets", "old_session_packets", "foreign_packets", "transient_socket_errors",
                        "last_transient_socket_error", "records_received", "records_rejected")
        readback = self._his2_profile_applied
        spectral_archive = getattr(self, 'spectral_archive', None)
        archive_status = spectral_archive.status if spectral_archive is not None else None
        self._diagnostic_visible = bool(self.winfo_viewable())
        return {
            "slot": self.slot, "state": state, "source": source, "running": self.running,
            "visible": self._diagnostic_visible, "message": self.status_var.get(),
            "source_error": source_error or None, "analysis_error": self.analysis_error or None,
            "applied_tuning": ({"center_hz": self.center_hz, "sample_rate_hz": self.sample_rate_hz,
                                "bandwidth_hz": readback["bandwidth_hz"] if readback else
                                                self._applied_bandwidth_hz} if self.running else None),
            "analysis_epoch": self.analysis_epoch, "fft_bins": self.analysis_nfft,
            "fft_frames": self.analysis_frames, "last_fft_input_age_seconds": fft_age,
            "samples_ingested": self.samples_total,
            "iq_queue_blocks": self.iq_queue.qsize(), "receiver_dropped_blocks": getattr(receiver, "dropped_chunks", None),
            "capture": {key: telemetry[key] for key in capture_keys if key in telemetry} if telemetry else None,
            "integration": {
                "engine": "app",
                "mode": "manual_stop" if integration.manual_stop else "sliding" if sliding else "timed",
                "state": integration_state, "frames": integration.frame_count,
                "panel_open": panel_open,
                "exposure_seconds": integration.elapsed_seconds,
                "wall_seconds": wall_seconds,
                "cumulative_effective_seconds": integration.elapsed_seconds,
                "window_seconds": integration.window_seconds if sliding else integration.elapsed_seconds,
                "window_frames": integration.window_frame_count if sliding else integration.frame_count,
                "target_seconds": None if sliding or integration.manual_stop else integration.duration_seconds,
                "spectral_archive": archive_status,
                "message": self.integration_status_var.get(), "error": self.integration_update_error or None,
            },
            "background": {"capturing": self.background.capturing, "ready": self.background.finished,
                           "applied": bool(self.background_apply_var.get()),
                           "frames": self.background.frame_count},
            "ifaverage_bridge": bridge,
        }

    def _update_title(self) -> None:
        self.title(f"RTL-SDR 频谱 · 通道 {self.slot} · {self._source_description()}")

    def _resolve_source(self) -> tuple[str | None, int]:
        """Return the (remote_host, remote_port) selected for this slot.

        A ``None`` host selects the local rtl_tcp.exe backend.
        """
        if self.source_mode_var.get() not in (SOURCE_MODE_REMOTE,SOURCE_MODE_AD9361):
            return None, 0
        host = self.source_host_var.get().strip()
        try:
            port = int(self.source_port_var.get().strip() or "0")
        except ValueError:
            raise RuntimeError(f"远程端口无效: {self.source_port_var.get()!r}")
        if not host or not (0 < port < 65536):
            raise RuntimeError("远程模式需要有效的主机和端口（1-65535）。")
        return host, port

    def _slot_settings_snapshot(self) -> dict:
        mode_remote = self.source_mode_var.get() == SOURCE_MODE_REMOTE
        snapshot = {
            "mode": self.source_mode_var.get(),
            "remote_host": self.source_host_var.get().strip() if mode_remote else "",
            "remote_port": self.source_port_var.get().strip() if mode_remote else "",
            'ad9361_bind_host':self.source_host_var.get().strip() if self.source_mode_var.get()==SOURCE_MODE_AD9361 else self._slot_settings.get('ad9361_bind_host','0.0.0.0'),
            'ad9361_port':self.source_port_var.get().strip() if self.source_mode_var.get()==SOURCE_MODE_AD9361 else self._slot_settings.get('ad9361_port','1234'),
            'ad9361_protocol':self.ad9361_protocol_var.get(),
            'ad9361_board_host':self.ad9361_board_var.get().strip(),
            'ad9361_board_port':self.ad9361_board_port,
            "center_hz": self.center_hz,
            "fs_mhz": self.fs_var.get(),
            "bw_mhz": self.bw_var.get(),
            "gain_db": self.gain_var.get(),
            'rsa_reference_dbm':self.gain_var.get() if self.source_mode_var.get()==SOURCE_MODE_RSA else self._slot_settings.get('rsa_reference_dbm','0'),
            "fft_average_frames": self.analysis_average_frames,
            "integration_method": self.integration_method_var.get(),
            "if_intermediate_frames": self.if_intermediate_var.get(),
            "if_dynamic_groups": self.if_dynamic_var.get(),
            'spectral_archive_interval_seconds': self.spectral_archive_interval_var.get(),
            'spectral_archive_label': self.spectral_archive_label_var.get(),
            "agc": bool(self.agc_var.get()),
            "rtl_agc": bool(self.rtl_agc_var.get()),
            "ppm": self.ppm_var.get(),
            "show_iq_plot": bool(self.show_time_var.get()),
            "geometry": self.geometry(),
            "dpi_scale": theme.SCALE,
        }
        if self.source_mode_var.get() == SOURCE_MODE_AD9361:
            try:
                declared_lo = mhz_text_to_hz(self.freq_var.get())
                if np.isfinite(declared_lo) and declared_lo > 0:
                    snapshot['center_hz'] = declared_lo
            except (TypeError,ValueError):
                pass
        return snapshot

    def save_slot_settings(self) -> None:
        slots = load_source_settings()
        slots[self.slot % len(slots)] = self._slot_settings_snapshot()
        save_source_settings(slots)

    def open_star_window(self) -> None:
        """Open (or raise) the global star chart / PTZ pointing window."""
        import star_ptz_window

        star_ptz_window.open_window(self, spectrum=self)

    def open_ifaverage_plugin(self, *, quiet=False) -> None:
        from ifaverage_plugin import IFAveragePlugin
        plugin=self.ifaverage_plugin
        if plugin is not None and plugin.alive:
            plugin.show();return
        if plugin is not None:plugin.close()
        try:
            self.ifaverage_plugin=IFAveragePlugin(self.slot)
            self.ifaverage_plugin.start()
            self.plugin_status_var.set(self.ifaverage_plugin.status_text)
        except (OSError,ValueError) as exc:
            if quiet:raise
            messagebox.showerror('原版 IF Average 插件',str(exc),parent=self)

    def _observe_iq_block(self,block) -> None:
        if getattr(block,'float_iq',False):
            with self.ring_lock:
                if self.save_file is not None and getattr(self,'_saving_float_iq',False):
                    index=self.save_path.with_suffix('.records.jsonl')
                    with index.open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps(dict(offset_samples=self.save_samples-block[0].size,
                            sample_count=int(block[0].size),capture_id=block.capture_id,
                            device_timestamp=block.device_timestamp,independent_record=True))+'\n')
        metadata=getattr(block,'radio_metadata',None)
        if metadata is not None:
            self.sample_rate_hz=float(metadata['sample_rate_hz'])
            self.center_hz=float(metadata['center_hz'])
            self._his2_profile_pending=dict(metadata)

    def _forward_ifaverage_iq(self,block) -> None:
        self._observe_iq_block(block)
        self._submit_ifaverage_iq(self.receiver,block,self.analysis_epoch,self.center_hz,self.sample_rate_hz)

    def _forward_ad9361_iq(self,receiver,block,epoch) -> None:
        if receiver is self.receiver:
            self._submit_ifaverage_iq(receiver,block,epoch,receiver.center_hz,receiver.sample_rate_hz)

    def _submit_ifaverage_iq(self,receiver,block,epoch,center,rate) -> None:
        plugin=getattr(self,'ifaverage_plugin',None)
        if plugin is None:return
        burst=bool(getattr(receiver,'burst_iq',False))
        rtl=not burst and not bool(getattr(receiver,'continuous_fft',False))
        try:
            register = getattr(plugin, 'register_capture_context', None)
            epoch_key = (id(plugin), epoch)
            if register is not None and getattr(self, '_plugin_context_epoch', None) != epoch_key:
                register(epoch, {
                    'source': getattr(receiver, 'protocol', None) or ('rsa' if getattr(receiver, 'float_iq', False)
                                else 'rtl_tcp' if rtl and getattr(self, 'remote_host', None) else 'rtl_usb' if rtl else 'rsp1'),
                    'device_serial': getattr(receiver, 'serial', None),
                    'bandwidth_hz': getattr(receiver, 'bandwidth_hz', getattr(self, '_applied_bandwidth_hz', None)),
                    'gain_reduction_db': getattr(receiver, 'gain_reduction_applied', None),
                    'gain_db': getattr(receiver, 'gain_db', None) if rtl or burst else None,
                    'reference_level_dbm': getattr(receiver, 'reference_dbm', None),
                    'lna_state': getattr(receiver, 'lna_state', None), 'agc': getattr(receiver, 'agc', None),
                    'rtl_agc': getattr(receiver, 'rtl_agc', None), 'ppm': getattr(receiver, 'ppm', None),
                    'configuration_authority': getattr(receiver, 'configuration_authority', 'applied_by_app'),
                })
                self._plugin_context_epoch = epoch_key
            plugin.submit(block,epoch,float(center),float(rate),burst=burst,rtl=rtl)
        except (ValueError,TypeError) as exc:plugin.message='IQ转送失败：'+str(exc)

    def _gain_value(self) -> int:
        return int(float(self.gain_var.get()))

    def _ppm_value(self) -> float:
        """Parse the PPM correction; unparsable text counts as 0."""
        try:
            value = float(self.ppm_var.get())
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(value):
            return 0.0
        return max(-500.0, min(value, 500.0))

    def _set_running_ui(self, running: bool) -> None:
        if running:
            self.run_button.configure(text="■  停止", style="Danger.TButton")
            self.pill_var.set("● 运行中")
            self.pill_label.configure(style="Live.Pill.TLabel")
            for widget in (self.fs_combo, self.source_mode_combo, self.source_host_entry, self.source_port_entry):
                widget.configure(state=tk.DISABLED)
        else:
            self.run_button.configure(text="▶  开始", style="Accent.TButton")
            self.pill_var.set("● 未运行")
            self.pill_label.configure(style="Idle.Pill.TLabel")
            self.fs_combo.configure(state=tk.NORMAL)
            self.source_mode_combo.configure(state="readonly")
            self._apply_source_mode_state()
        self.run_button.configure(state=tk.NORMAL)

    def _show_error_state(self, message: str) -> None:
        self._source_error = message
        self.status_var.set(message)
        self.pill_var.set("● 错误")
        self.pill_label.configure(style="Error.Pill.TLabel")

    def toggle_receiver(self) -> None:
        if self.running:
            self.stop_receiver()
        else:
            self.start_receiver()

    def start_receiver(self, *, quiet=False) -> None:
        if self._closing_archive_window:
            return
        if self.running or self._starting:
            return
        self._source_error = ""
        import star_ptz_window
        controller=getattr(star_ptz_window,'_instance',None)
        scan=getattr(controller,'_survey',None)
        if controller is not None and controller.spectrum is self and scan is not None and scan.get('external'):
            if quiet:raise RuntimeError('请先停止 SDR# 联动扫描')
            messagebox.showwarning('SDR#正在测量','请先停止SDR#联动扫描，再启动App自身接收机。',parent=self)
            return
        try:
            remote_host, _ = self._resolve_source()
        except RuntimeError as exc:
            self._show_error_state(str(exc))
            if quiet:raise
            messagebox.showerror("无法开始", str(exc), parent=self)
            return
        # The WinUSB driver gate belongs to the local RTL backend only; the
        # SDRplay API backend runs its own service and must not be gated on it.
        local_rtl = (self.source_mode_var.get() == SOURCE_MODE_LOCAL)
        if local_rtl and not self._local_driver_checked:
            if quiet:raise RuntimeError('首次 RTL USB 启动需在 App 完成本机驱动检查')
            self._check_local_driver_then_start()
            return
        if quiet:
            self._start_receiver_now(quiet=True)
        else:
            self._start_receiver_now()

    def _run_in_background(self, work, on_done, name: str) -> None:
        """Run ``work()`` on a thread and call ``on_done(result)`` on the Tk
        thread.  The worker never touches Tk; the Tk side polls for it."""
        box: list = []
        threading.Thread(target=lambda: box.append(work()), daemon=True, name=name).start()

        def poll() -> None:
            if not self.winfo_exists():
                return
            if box:
                on_done(box[0])
            else:
                self.after(100, poll)

        self.after(100, poll)

    def _check_local_driver_then_start(self) -> None:
        """Query the USB device on a worker thread; the PnP query takes seconds."""
        import rtl_sdr_launcher

        self._starting = True
        self.run_button.configure(state=tk.DISABLED)
        self.pill_var.set("● 检测设备")
        self.pill_label.configure(style="Busy.Pill.TLabel")
        self.status_var.set("正在检测本机 RTL-SDR 设备与 WinUSB 驱动…")

        def give_up() -> None:
            self._starting = False
            self._set_running_ui(False)
            self._show_error_state("本地 RTL-SDR 不可用。插入设备，或在“信号源”中改选远程 RTL-TCP。")

        def ready() -> None:
            self._starting = False
            self._local_driver_checked = True
            self._start_receiver_now()

        def finish_query(devices) -> None:
            status = rtl_sdr_launcher.driver_status(devices or [])
            if status is None:
                rtl_sdr_launcher.warn_no_device(parent=self)
                give_up()
                return
            if status == "ready":
                ready()
                return
            if not rtl_sdr_launcher.confirm_install(status, parent=self):
                give_up()
                return
            # UAC, the installer and re-enumeration take up to ~2 minutes;
            # keep the Tk loop (and any other live source window) running.
            self.pill_var.set("● 安装驱动")
            self.status_var.set("正在安装 WinUSB 驱动，请在 Windows 弹窗中确认…")
            self._run_in_background(
                lambda: rtl_sdr_launcher.install_and_wait(status), finish_install, "rtl-winusb-install"
            )

        def finish_install(outcome: tuple[str, str]) -> None:
            if rtl_sdr_launcher.report_install_result(*outcome, parent=self):
                ready()
            else:
                give_up()

        self._run_in_background(rtl_sdr_launcher.query_rtl_devices, finish_query, "rtl-pnp-query")

    def _start_receiver_now(self, *, quiet=False) -> None:
        try:
            self._sync_rfi_settings()
            freq_hz = mhz_text_to_hz(self.freq_var.get())
            fs_hz = mhz_text_to_hz(self.fs_var.get())
            bw_hz = mhz_text_to_hz(self.bw_var.get())
            agc_setpoint = int(self.agc_setpoint_var.get())
            gain_reduction = self._gain_value()
            lna_state = int(self.lna_var.get())
            remote_host, remote_port = self._resolve_source()

            self._reset_buffers()
            self._reset_analysis_stream()
            self.remote_host = remote_host
            self.remote_port = remote_port
            if self.source_mode_var.get() == SOURCE_MODE_AD9361:
                if self.analysis_nfft > BLOCK_SAMPLES or BLOCK_SAMPLES % self.analysis_nfft:
                    raise ValueError('HIS1 每块8192点，FFT必须整除8192且不能跨块。')
                self.receiver = Ad9361Receiver(self.iq_queue, bind_host=remote_host, port=remote_port,
                    protocol=self.ad9361_protocol_var.get(),board_host=self.ad9361_board_var.get().strip(),
                    board_port=self.ad9361_board_port,
                    on_complete_block=lambda receiver, block, epoch=self.analysis_epoch:
                        self._forward_ad9361_iq(receiver,block,epoch))
            elif self.source_mode_var.get() == SOURCE_MODE_RSA:
                self.receiver=RsaReceiver(self.iq_queue,expected_serial=self._slot_settings.get('rsa_serial','B021296'))
            elif self.source_mode_var.get() == SOURCE_MODE_RSP1:
                # Same IQ contract ((i,q) int16 pairs in the queue), so the
                # whole DSP / integration / radiometer chain is unchanged.
                self.receiver = Rsp1Receiver(self.iq_queue)
                self.remote_host = None
                self.remote_port = 0
            else:
                self.receiver = RtlSdrReceiver(
                    self.iq_queue, remote_host=remote_host, remote_port=remote_port
                )
            self.center_hz = freq_hz
            self.sample_rate_hz = fs_hz
            self.receiver.start(
                freq_hz=freq_hz,
                fs_hz=fs_hz,
                bw_hz=bw_hz,
                agc=self.agc_var.get(),
                agc_setpoint=agc_setpoint,
                gain_reduction=gain_reduction,
                lna_state=lna_state,
                rtl_agc=self.rtl_agc_var.get(),
                ppm=self._ppm_value(),
            )
            # SDRuno's SR/DEC lattice means the RSP1 stream rarely matches
            # the typed rate exactly: use the effective rate it reports so
            # the frequency axis and integration timing stay correct.
            effective = float(getattr(self.receiver, "effective_sample_rate_hz", 0.0))
            if effective > 0.0:
                self.sample_rate_hz = effective
            if self.source_mode_var.get()==SOURCE_MODE_RSA:
                self.center_hz=self.receiver.center_hz;self.freq_var.set(hz_to_mhz_text(self.center_hz))
                self.fs_var.set(str(self.sample_rate_hz/1e6));self.bw_var.set(str(self.receiver.bandwidth_hz/1e6))
                self.gain_var.set(str(self.receiver.reference_dbm))
            self._configure_integration_backend()
            self._last_device_serial = str(getattr(self.receiver,'serial','') or '')
            self._applied_bandwidth_hz = float(getattr(self.receiver,'bandwidth_hz',bw_hz))
            native = getattr(self.receiver, 'continuous_fft', False)
            if native:
                self.integration.reset(self.integration.duration_seconds)
                self._integration_started_at = self._integration_finished_at = None
                self.integration_frequency_mhz = None
            rsa = self.source_mode_var.get() == SOURCE_MODE_RSA
            self.ax_spec.set_ylabel("API IQ相对功率 (dB)" if rsa else "相对 PSD (dBFS/Hz)" if native else "功率 (dBFS)")
            self._scale_unit.set("dB" if rsa else "dBFS/Hz" if native else "dBFS")
            with self.analysis_lock:
                self.integration_pending = deque()
            self._start_analysis_worker()
            self.reset_zoom(draw=False)
            self.running = True
            self._set_running_ui(True)
            self._update_title()
            self.save_slot_settings()
            rate_note = ""
            if self.source_mode_var.get() == SOURCE_MODE_RSP1:
                self.gain_var.set(str(int(self.receiver.gain_reduction_applied)))
                self.save_slot_settings()
                rate_note = (f"（C++ 采集，SR/DEC：{self.receiver.system_sample_rate_hz / 1e6:g}"
                                 f" MHz / {self.receiver.decimation}）")
            elif self.source_mode_var.get() == SOURCE_MODE_AD9361:
                rate_note = ('（正在HI21握手，等待HIS2板端回读）' if self.receiver.protocol=='HIS2'
                             else '（旧HIS1被动监听，等待完整块）')
            self.status_var.set(
                f"运行中：{self._source_description()}，中心 {freq_hz / 1e6:.6f} MHz，"
                f"采样率 {self.sample_rate_hz / 1e6:.3f} MS/s{rate_note}"
            )
        except Exception as exc:
            self._stop_analysis_worker()
            if self.receiver is not None:
                self.receiver.stop()
                self.receiver = None
                if self.ifaverage_plugin is not None:self.ifaverage_plugin.end_input()
            self._set_running_ui(False)
            self._show_error_state(f"启动失败：{exc}")
            self.running = False
            if quiet:
                raise
            messagebox.showerror("启动失败", str(exc), parent=self)

    def stop_receiver(self, *, archive_reason='receiver_stopped', quiet=False) -> None:
        warning = None
        if getattr(self, 'spectral_archive', None) is not None:
            self._request_spectral_archive_stop(archive_reason)
        self._stop_analysis_worker()
        checkpoint = getattr(self, '_checkpoint_integration', None)
        if checkpoint is not None:
            checkpoint('receiver_stopped')
        if self.running and self.receiver is not None:
            if getattr(self, '_integration_started_at', None) is not None and self._integration_finished_at is None:
                self._integration_finished_at = time.monotonic()
            # The retained spectrum belongs to the applied configuration,
            # even if the user edits inputs after releasing the device.
            self._stopped_analysis_config = self._background_config()
            self._last_source_diagnostics = self._source_diagnostics_snapshot()
        if self.receiver is not None:
            try:
                self.receiver.stop()
                if getattr(self.receiver,'burst_iq',False):
                    self._last_source_diagnostics = self.receiver.telemetry()
            except Exception as exc:
                if quiet:
                    warning = exc
                else:
                    messagebox.showwarning("停止时出现警告", str(exc), parent=self)
        self.receiver = None
        plugin=getattr(self,'ifaverage_plugin',None)
        if plugin is not None:plugin.end_input()
        self.running = False
        self._source_error = ""
        self._set_running_ui(False)
        self._stop_save()
        self.status_var.set("已停止。")
        if warning is not None:
            self._show_error_state(f"停止时出现警告：{warning}")
            raise warning

    def apply_frequency(self) -> None:
        if self.running and getattr(self.receiver,'burst_iq',False):
            messagebox.showinfo('独立采集源','请先停止采集，再修改频率并重新开始。',parent=self)
            return
        streaming = self.running and self.receiver is not None
        if streaming:
            self._stop_analysis_worker()
        try:
            freq_hz = mhz_text_to_hz(self.freq_var.get())
            if self.receiver is not None and self.running:
                self._check_spectral_archive_diagnostics()
                self.receiver.set_frequency(freq_hz)
                # RTL increments its reset counter once for an intentional
                # retune. It is already represented by the new epoch.
                self._check_spectral_archive_diagnostics(
                    planned_rtl_resets=int(isinstance(self.receiver, RtlSdrReceiver)))
                self._reset_analysis_stream()
            self.center_hz = freq_hz
            self.freq_var.set(hz_to_mhz_text(freq_hz))
            self.avg_power = None
            self._reset_spectrum_zoom(draw=False)
            self._update_background_status()
            self.save_slot_settings()
            self.status_var.set(f"中心频率 {freq_hz / 1e6:.6f} MHz")
        except Exception as exc:
            messagebox.showerror("频率设置失败", str(exc), parent=self)
        finally:
            if streaming and self.receiver is not None and self.receiver.initialized:
                self._start_analysis_worker()

    def step_frequency(self, delta_hz: float) -> None:
        try:
            freq_hz = mhz_text_to_hz(self.freq_var.get()) + delta_hz
            self.freq_var.set(hz_to_mhz_text(freq_hz))
            self.apply_frequency()
        except Exception as exc:
            messagebox.showerror("频率步进失败", str(exc), parent=self)

    def apply_gain(self) -> None:
        if self.running and getattr(self.receiver,'burst_iq',False):
            messagebox.showinfo('独立采集源','请先停止采集，再修改增益或RSA参考电平。',parent=self)
            return
        native = self.running and getattr(self.receiver, 'continuous_fft', False)
        streaming = self.running and self.receiver is not None
        if streaming:
            self._stop_analysis_worker()
        try:
            if self.receiver is None or not self.running:
                return
            self._check_spectral_archive_diagnostics()
            self.receiver.set_gain(
                agc=self.agc_var.get(),
                agc_setpoint=int(self.agc_setpoint_var.get()),
                gain_reduction=self._gain_value(),
                lna_state=int(self.lna_var.get()),
                rtl_agc=self.rtl_agc_var.get(),
                ppm=self._ppm_value(),
            )
            self._reset_analysis_stream()
            if native:
                self.gain_var.set(str(int(self.receiver.gain_reduction_applied)))
            self._update_background_status()
            self.save_slot_settings()
            self.status_var.set("增益 / AGC 已更新。")
        except Exception as exc:
            messagebox.showerror("增益设置失败", str(exc), parent=self)
        finally:
            if streaming and self.receiver is not None and self.receiver.initialized:
                self._start_analysis_worker()

    def _measure_ppm(self) -> None:
        """Measure the clock error against a known carrier and apply it.

        Takes the newest FFT, finds the strongest peak, refines it to
        sub-bin accuracy and converts the offset to ppm.  A dongle whose
        clock runs fast shows carriers *below* their true frequency, so
        the correction is (true - measured) / center.  Applying relaunches
        the receiver, which sends rtl_tcp command 0x05.
        """
        if self.receiver is None or not self.running:
            messagebox.showerror("测PPM", "请先启动接收。")
            return
        try:
            f_true_hz = mhz_text_to_hz(self.ppm_cal_var.get())
        except (TypeError, ValueError):
            messagebox.showerror("测PPM", "请输入已知载波的准确频率（MHz）。")
            return
        latest = self.latest_fft
        if latest is None:
            messagebox.showerror("测PPM", "还没有 FFT 数据，请稍候再测。")
            return
        result = measure_ppm(f_true_hz, latest[0], latest[1])
        if result is None:
            messagebox.showerror("测PPM", "频谱无效，无法定位载波峰。")
            return
        ppm, peak_mhz = result
        if abs(ppm) > 200.0:
            messagebox.showerror(
                "测PPM",
                f"测得偏移 {ppm:.1f} ppm 超出合理范围（±200），请确认载波频率无误。",
            )
            return
        self.ppm_var.set(f"{ppm:.1f}")
        self.apply_gain()
        self.status_var.set(
            f"测得 {ppm:+.1f} ppm（载波峰 {peak_mhz:.4f} MHz），已应用校准。"
        )

    def toggle_save(self) -> None:
        if self.save_file is None:
            out_dir = application_directory() / "rtl_capture"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self._saving_float_iq=self.source_mode_var.get()==SOURCE_MODE_RSA
            self.save_path = out_dir / (f"rsa_live_{self.center_hz/1e6:.6f}MHz_{stamp}_{time.time_ns()}_iq_f32le.bin"
                if self._saving_float_iq else f"rtl_live_{self.center_hz / 1e6:.6f}MHz_{stamp}_iq_i16le.bin")
            self.save_meta_path = self.save_path.with_suffix(".json")
            with self.ring_lock:
                self.save_samples = 0
                self.save_file = self.save_path.open("wb")
            self._write_save_metadata(final=False)
            self.save_button.configure(text="■ 停止录制", style="Danger.TButton")
            self.save_var.set(f"● 录制中：{self.save_path.name}")
        else:
            self._stop_save()

    def _stop_save(self) -> None:
        with self.ring_lock:
            save_file = self.save_file
            self.save_file = None
            if save_file is not None:
                save_file.close()
        if save_file is not None:
            self._write_save_metadata(final=True)
        self.save_button.configure(text="● 录制 IQ", style="TButton")
        if save_file is not None and self.save_path is not None:
            self.save_var.set(f"已保存 {self.save_samples:,} 个采样 → {self.save_path.name}")

    def _write_save_metadata(self, final: bool) -> None:
        if self.save_meta_path is None:
            return
        receiver = self.receiver
        meta = {
            "format": "interleaved int16 little-endian IQ",
            "sample_layout": "I0,Q0,I1,Q1,...",
            "center_frequency_hz": self.center_hz,
            "sample_rate_hz": self.sample_rate_hz,
            "samples_saved": self.save_samples,
            "bytes_expected": self.save_samples * 4,
            "finished": final,
            "created_unix_time": time.time(),
            "device_serial": receiver.serial if receiver else None,
            "device_hw_ver": receiver.hw_ver if receiver else None,
            "api_missing_samples": receiver.missing_api_samples if receiver else None,
            "parameter_change_sample_gaps": receiver.parameter_change_sample_gaps if receiver else None,
            "api_reset_events": receiver.reset_events if receiver else None,
            "gui_dropped_chunks": receiver.dropped_chunks if receiver else None,
            "overload_events": receiver.overload_events if receiver else None,
        }
        diagnostics = self._source_diagnostics_snapshot()
        if diagnostics is not None:
            meta['source_diagnostics'] = diagnostics
            meta['configuration'] = self._background_config()
            if not getattr(self,'_saving_float_iq',False):
                meta['sample_timing'] = '8192-sample capture blocks; inter-block gaps unknown'
                meta['adc_counts_to_saved_int16_multiplier'] = 16
        if getattr(self,'_saving_float_iq',False):
            meta.update(format='interleaved float32 little-endian IQ',bytes_expected=self.save_samples*8,
                sample_units='original RSA API IQ units; absolute RF calibration not verified',
                sample_timing='independent IQBLK records; no cross-record FFT',
                capture_index_file=self.save_path.with_suffix('.records.jsonl').name)
        self.save_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _reset_buffers(self) -> None:
        while True:
            try:
                self.iq_queue.get_nowait()
            except queue.Empty:
                break
        with self.ring_lock:
            self.ring.fill(0)
            self.waterfall.fill(np.nan)
            self.waterfall_img.set_data(self.waterfall)
            self.display_spectrum.fill(np.nan)
            self.ring_pos = 0
            self.ring_count = 0
            self.avg_power = None
            self.samples_total = 0
            self.last_rate_samples = 0
            self.last_rate_time = time.time()
            self.measured_rate_msps = 0.0
        self._reset_metrics()
        self._scale_low.set("—")
        self._scale_high.set("—")
        with self.analysis_lock:
            self.latest_fft = None
        self.analysis_samples = 0
        self.analysis_frames = 0
        self.analysis_gap_discarded_samples = 0
        # The frame counter restarts at 0; without this the plots would stay
        # frozen after Stop/Start until the new count passed the old one.
        self._last_drawn_analysis_frame = -1
        self.analysis_image_coeff = 0.0
        self.analysis_image_ratio_db = 0.0
        self.analysis_error = ""

    def _reset_analysis_stream(self) -> None:
        """Reset the stream at a tuner boundary so old frames cannot reappear."""
        if self._hi_line_owns_archive():
            self._request_spectral_archive_stop('hi_line_configuration_changed',
                                                error='接收配置变化，请重新采齐参考和目标。')
        self._finish_checkpoint_run('stream_reset')
        self._check_spectral_archive_diagnostics()
        self._stopped_analysis_config = None
        self._his2_profile_pending=self._his2_profile_applied=None
        self.last_scientific_receipt=None
        self.last_scientific_epoch=None
        self._last_source_diagnostics = None
        self.analysis_epoch += 1
        self._diagnostic_iq_base = (getattr(self.iq_queue, 'progress', (0, None))[0], time.monotonic())
        self._diagnostic_plot_error = None
        while True:
            try:
                self.iq_queue.get_nowait()
            except queue.Empty:
                break
        with self.analysis_lock:
            self.latest_fft = None
            self.analysis_image_coeff = 0.0
            self.analysis_image_ratio_db = 0.0
            self.integration_pending.clear()
        self.integration.reset(self.integration.duration_seconds)
        self._integration_started_at = self._integration_finished_at = None
        self.integration_frequency_mhz = None
        self.integration_plot_cache = None
        self.integration_display_cache = None
        self.iq_balancer.reset()
        self._last_drawn_analysis_frame = -1
        self._plot_xlim_state = None
        self._plot_ylim_state = None
        self._waterfall_clim_frame = -1

    def _start_analysis_worker(self) -> None:
        self._stop_analysis_worker()
        self._refresh_spectral_archive_context(configuration=True)
        self.analysis_stop.clear()
        self.analysis_thread = threading.Thread(
            target=self._analysis_worker_entry, daemon=True, name="rtl-fft-worker"
        )
        self.analysis_thread.start()

    def _analysis_worker_entry(self) -> None:
        try:
            self._analysis_loop()
        except Exception as exc:
            self.analysis_error = f"FFT 工作线程异常: {exc}"
        else:
            if not self.analysis_stop.is_set():
                self.analysis_error = "FFT 工作线程提前退出"

    def _stop_analysis_worker(self) -> None:
        self.analysis_stop.set()
        thread = self.analysis_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
            if thread.is_alive():
                raise RuntimeError('FFT线程未能停止，已取消配置切换以免混入旧数据')
        self.analysis_thread = None

    def _publish_scientific_fft(self, frequency, power, nfft, sample_rate, begin, end,
                                epoch, raw_power, rfi_mask, discontinuity, archive_capture, *, burst):
        # Called under analysis_lock. Only published spectra get an ID, so
        # cancelling a calculation or a backpressured producer leaves no hole.
        self._analysis_frame_serial = int(getattr(self, '_analysis_frame_serial', 0)) + 1
        frame_id = self._analysis_frame_serial
        self.integration_pending.append(TimedSpectrumFrame(
            frequency, power, nfft, nfft, begin, end, epoch,
            rfi_valid_mask=rfi_mask, raw_power_db=raw_power,
            discontinuity=discontinuity, analysis_frame_id=frame_id))
        if archive_capture is not None:
            archive, label, context = archive_capture
            if archive is self.spectral_archive:
                if getattr(self, '_hi_line_live_archive', None) is archive:
                    if (label != self._spectral_archive_label or begin is None
                            or begin < self._hi_line_role_started):
                        # Do not count pre-transition IQ buffered by the receiver
                        # toward the newly declared sky position.
                        label = 'Other'
                archive.add_frame(
                    frequency, raw_power if raw_power is not None else power, nfft / sample_rate,
                    rfi_valid_mask=rfi_mask, receive_begin_monotonic=begin, receive_end_monotonic=end,
                    discontinuity=discontinuity, split_on_discontinuity=not burst,
                    analysis_frame_id=frame_id, context=context, label=label, copy_arrays=False)
        self.last_scientific_receipt = end
        self.last_scientific_epoch = epoch
        self.analysis_frames += 1
        self._diagnostic_fft = (epoch, self.analysis_frames, time.monotonic())
        self.analysis_samples += nfft

    def _analysis_loop(self) -> None:
        if getattr(self.receiver, 'continuous_fft', False):
            self._native_analysis_loop()
            return
        # AD9361 raw IQ already went to the plugin on the UDP receive path.
        on_block = (self._observe_iq_block if isinstance(self.receiver, Ad9361Receiver)
                    else getattr(self,'_forward_ifaverage_iq',None))
        reader = IQChunkReader(self.iq_queue, self.analysis_stop, self._append_iq, on_block=on_block)
        local_epoch = self.analysis_epoch
        frame = np.empty(0, dtype=np.complex64)
        frame_nfft = 0
        window = np.empty(0, dtype=np.float32)

        while not self.analysis_stop.is_set():
            if local_epoch != self.analysis_epoch:
                reader.clear()
                frame = np.empty(0, dtype=np.complex64)
                frame_nfft = 0
                self.iq_balancer.reset()
                local_epoch = self.analysis_epoch

            nfft = max(int(self.analysis_nfft), 512)
            sample_rate = max(float(self.sample_rate_hz), 1.0)
            self.analysis_fft_rate = sample_rate/nfft
            # Keep all scientific frames until Tk consumes them. Backpressure
            # is explicit; IQ queue drops remain counted by the receiver.
            if integration_queue_full(self, local_epoch):
                self.analysis_stop.wait(.005)
                continue

            if frame_nfft != nfft:
                frame = np.zeros(nfft, dtype=np.complex64)
                window = blackman_harris_window(nfft)
                frame_nfft = nfft
            previous_gaps=reader.discontinuities
            if not reader.read_into(frame,nfft):
                break
            self.analysis_gap_discarded_samples=reader.discarded_partial_samples
            discontinuity=reader.discontinuities!=previous_gaps
            if discontinuity:
                self.iq_balancer.reset()

            if self.analysis_stop.is_set() or local_epoch != self.analysis_epoch:
                continue

            # The HIS2 raw tap applies board-read-back tuning before the FFT.
            sample_rate = max(float(self.sample_rate_hz), 1.0)
            center_hz = float(self.center_hz)
            self.analysis_fft_rate = sample_rate / nfft
            rfi = (True, self.rfi_excise_window_bins, self.rfi_excise_threshold_db) if self.rfi_excise_enabled else (False, 0, 0.0)
            archive_capture = (self._spectral_archive_capture(local_epoch, nfft, sample_rate, center_hz, rfi)
                               if getattr(self, 'spectral_archive', None) is not None else None)
            receiver = self.receiver
            power_db, image_ratio_db = compute_power_spectrum(frame, window, self.iq_balancer)
            freq_mhz = self.frequency_axis.get(nfft, sample_rate, center_hz)
            # RFI detection feeds accumulation (integration and background
            # capture alike): attach an explicit per-bin validity mask plus
            # raw_power_db so Python linear integrators track per-channel
            # effective exposure W_eff[f], while finite floor-replaced fallback
            # remains available for C++ / radiometer consumers.
            raw_pending_db = (compute_hann_psd(frame, sample_rate, amplitude_scale=1.)
                              if getattr(receiver, 'float_iq', False) else
                              compute_hann_psd(frame, sample_rate,
                                               remove_dc=not getattr(receiver, 'burst_iq', False)))
            pending_db = raw_pending_db
            rfi_valid_mask = None
            if rfi[0]:
                detected = rfi_detect_and_excise_db(raw_pending_db, rfi[1], rfi[2])
                if detected is not None:
                    rfi_valid_mask, pending_db = detected
            with self.analysis_lock:
                if local_epoch != self.analysis_epoch:
                    continue
                self.latest_fft = (
                    freq_mhz,
                    power_db,
                    0.0,
                    float(image_ratio_db),
                    nfft,
                )
                SpectrumWindow._publish_scientific_fft(
                    self, freq_mhz, pending_db, nfft, sample_rate,
                    reader.frame_received_begin, reader.frame_received_end, local_epoch,
                    raw_pending_db if rfi_valid_mask is not None else None,
                    rfi_valid_mask, discontinuity, archive_capture, burst=bool(getattr(receiver, 'burst_iq', False)))
                self.analysis_image_coeff = 0.0
                self.analysis_image_ratio_db = float(image_ratio_db)

    def _change_fft_average(self, _event=None) -> None:
        self.analysis_average_frames = max(1, min(128, int(self.fft_average_var.get())))
        self.save_slot_settings()

    def _native_analysis_loop(self) -> None:
        processor = None
        configuration = None
        local_epoch = self.analysis_epoch
        expected_first = None
        pending_receive_start=None
        pending_discontinuity=False
        receiver = self.receiver
        while not self.analysis_stop.is_set():
            try:
                block = self.iq_queue.get(timeout=0.2)
            except queue.Empty:
                if receiver.last_error and not receiver.initialized:
                    raise RuntimeError(receiver.last_error)
                continue
            if local_epoch != self.analysis_epoch:
                if processor is not None:
                    processor.close()
                processor = None
                expected_first = None
                local_epoch = self.analysis_epoch
                pending_discontinuity=False
            nfft = max(int(self.analysis_nfft), 512)
            key = (nfft, self.analysis_average_frames, float(self.sample_rate_hz))
            if processor is None or configuration != key:
                if processor is not None:
                    processor.close()
                processor = NativeSpectrumAverager(*key, remove_dc=True)
                configuration = key
                pending_receive_start=None
            gap = block.discontinuity or (
                expected_first is not None and block.first_sample != expected_first)
            pending_discontinuity = pending_discontinuity or gap
            expected_first = block.first_sample + block.i.size
            self._append_iq(block.i, block.q)
            forward=getattr(self,'_forward_ifaverage_iq',None)
            if forward is not None:forward(block)
            sample_rate = max(float(self.sample_rate_hz), 1.0)
            if gap or pending_receive_start is None:
                pending_receive_start=getattr(block,'received_begin',None)
            self.analysis_fft_rate = sample_rate / nfft
            center_hz = float(self.center_hz)
            rfi = (True, self.rfi_excise_window_bins, self.rfi_excise_threshold_db) if self.rfi_excise_enabled else (False, 0, 0.0)
            archive_capture = (self._spectral_archive_capture(local_epoch, nfft, sample_rate, center_hz, rfi)
                               if getattr(self, 'spectral_archive', None) is not None else None)
            for raw_db, display_db in processor.feed(block.i, block.q, gap):
                # Use the same bounded scientific-frame backpressure as RTL.
                while (not self.analysis_stop.is_set() and local_epoch == self.analysis_epoch
                       and integration_queue_full(self, local_epoch)):
                    self.analysis_stop.wait(.005)
                if self.analysis_stop.is_set() or local_epoch != self.analysis_epoch:
                    break
                freq_mhz = self.frequency_axis.get(nfft, sample_rate, center_hz)
                pending_db = raw_db
                rfi_valid_mask = None
                if rfi[0]:
                    detected = rfi_detect_and_excise_db(raw_db, rfi[1], rfi[2])
                    if detected is not None:
                        rfi_valid_mask, pending_db = detected
                with self.analysis_lock:
                    if local_epoch != self.analysis_epoch:
                        break
                    self.latest_fft = (freq_mhz, display_db, 0.0, 0.0, nfft)
                    # Display averaging must never feed the scientific accumulator.
                    SpectrumWindow._publish_scientific_fft(
                        self, freq_mhz, pending_db, nfft, sample_rate,
                        pending_receive_start, getattr(block, 'received_end', None), local_epoch,
                        raw_db if rfi_valid_mask is not None else None,
                        rfi_valid_mask, pending_discontinuity, archive_capture, burst=False)
                    pending_discontinuity = False
                pending_receive_start=getattr(block,'received_begin',None)
            if processor.fill==0:pending_receive_start=None
        if processor is not None:
            processor.close()

    def _append_iq(self, i_arr: np.ndarray, q_arr: np.ndarray) -> None:
        with self.ring_lock:
            if self.save_file is not None:
                dtype=np.float32 if getattr(self,'_saving_float_iq',False) else np.int16
                interleaved = np.empty(i_arr.size * 2, dtype=dtype)
                interleaved[0::2] = i_arr.astype(dtype, copy=False)
                interleaved[1::2] = q_arr.astype(dtype, copy=False)
                self.save_file.write(interleaved.tobytes())
                self.save_samples += i_arr.size

            iq = i_arr.astype(np.float32) + 1j * q_arr.astype(np.float32)
            if iq.size >= RING_SAMPLES:
                self.ring[:] = iq[-RING_SAMPLES:]
                self.ring_pos = 0
                self.ring_count = RING_SAMPLES
                self.samples_total += iq.size
                return

            end = self.ring_pos + iq.size
            if end <= RING_SAMPLES:
                self.ring[self.ring_pos:end] = iq
            else:
                first = RING_SAMPLES - self.ring_pos
                self.ring[self.ring_pos:] = iq[:first]
                self.ring[: end % RING_SAMPLES] = iq[first:]
            self.ring_pos = end % RING_SAMPLES
            self.ring_count = min(RING_SAMPLES, self.ring_count + iq.size)
            self.samples_total += iq.size

    def _recent_iq(self, count: int) -> np.ndarray:
        with self.ring_lock:
            count = min(count, self.ring_count)
            if count <= 0:
                return np.empty(0, dtype=np.complex64)
            if self.ring_count < RING_SAMPLES:
                return self.ring[: self.ring_count][-count:].copy()
            start = (self.ring_pos - count) % RING_SAMPLES
            if start < self.ring_pos:
                return self.ring[start:self.ring_pos].copy()
            return np.concatenate((self.ring[start:], self.ring[: self.ring_pos]))

    def _update_loop(self) -> None:
        metadata=getattr(self,'_his2_profile_pending',None)
        if metadata is not None and metadata!=self._his2_profile_applied:
            self._his2_profile_applied=dict(metadata)
            self.freq_var.set(hz_to_mhz_text(metadata['center_hz']))
            self.fs_var.set(str(metadata['sample_rate_hz']/1e6))
            self.bw_var.set(str(metadata['bandwidth_hz']/1e6))
            self.gain_var.set(str(metadata['gain_db']));self.agc_var.set(False)
            self.save_slot_settings()
        # The rtl_sdr process can exit before any IQ block arrives (missing
        # device, unsupported tuner frequency, or PLL unlock).  Handle that
        # state here so the GUI does not remain in a misleading blank "Running"
        # state while the plot has nothing to render.
        if self.running and self.receiver is not None and not self.receiver.initialized:
            receiver = self.receiver
            self._stopped_analysis_config = self._background_config()
            self._last_source_diagnostics = self._source_diagnostics_snapshot()
            error = receiver.last_error or (
                "RTL-SDR 没有输出 IQ 数据。请检查 USB 设备、驱动和频率范围；"
                "R820T 直接调谐约为 42-1002 MHz。"
            )
            if getattr(self, 'spectral_archive', None) is not None:
                self._request_spectral_archive_stop('receiver_error', error=error)
            try:
                self._stop_analysis_worker()
                receiver.stop()
            except Exception:
                pass
            self.receiver = None
            self.running = False
            if getattr(self, '_integration_started_at', None) is not None and self._integration_finished_at is None:
                self._integration_finished_at = time.monotonic()
            self._set_running_ui(False)
            self._stop_save()
            self._show_error_state(error)
        elif self.running and self.analysis_error:
            if getattr(self, 'spectral_archive', None) is not None:
                self._request_spectral_archive_stop('analysis_error', error=self.analysis_error)
            self.status_var.set(self.analysis_error)
            if self.integration_window is not None and self.integration_window.winfo_exists():
                self.integration_status_var.set(self.analysis_error)

        live_hi = (getattr(self, '_hi_line_live_archive', None) is not None
                   and self._hi_line_owns_archive())
        if getattr(self, 'spectral_archive', None) is not None:
            if live_hi:
                self._check_spectral_archive_diagnostics()
                problem = self.spectral_archive.status['error']
                if problem:
                    self._request_spectral_archive_stop('hi_line_input_loss', error=problem)
            self._refresh_spectral_archive_context()
            self._refresh_spectral_archive_status()
        with self.ring_lock:
            ring_ready = self.ring_count >= 4096
        # Integration consumes FFT frames directly; it must continue updating
        # even while the time-domain ring is still filling its first window.
        # Keep integration failures local to the panel so one malformed frame
        # cannot silently stop the recurring Tk callback.
        try:
            self._update_integration()
        except Exception as exc:
            self.integration_update_error = f"积分更新异常: {exc}"
            if self.integration_window is not None and self.integration_window.winfo_exists():
                self.integration_status_var.set(self.integration_update_error)
        if ring_ready:
            try:
                if not live_hi and self.winfo_viewable():
                    self._draw_plots()
                self._update_status()
                self._diagnostic_plot_error = None
            except Exception as exc:
                # A renderer failure must not stop acquisition or the recurring
                # Tk callback.  Keep the latest frame available for the next
                # bounded refresh and surface the error in the status line.
                self._diagnostic_plot_error = f"绘图异常: {type(exc).__name__}: {exc}"[:512]
                self.status_var.set(self._diagnostic_plot_error)
        elif self.running and getattr(self.receiver,'burst_iq',False):
            stats=self.receiver.telemetry()
            if getattr(self.receiver,'float_iq',False):
                self.status_var.set(f"RSA_API · 完整记录 {stats['complete_blocks']} · 异常拒绝 {stats['records_rejected']} · 等待FFT")
            else:self.status_var.set(f"{stats['protocol']} · 已发握手 {stats['hello_sent']} 次 · "
                f"收到 {stats.get('received_packets',0)} 包 / 完整 {stats['complete_blocks']} 块 · "
                +(f"UDP临时错误重试 {stats['transient_socket_errors']} 次 · " if stats.get('transient_socket_errors',0) else '')
                + ('等待板端数据；检查板卡IP、协议及网线' if not stats['complete_blocks'] else '等待FFT'))

        # Leave the Tk loop idle time after an expensive frame so input
        # events and other source windows are not starved (ADR 0002).
        if getattr(self,'ifaverage_plugin',None) is not None:self.plugin_status_var.set(self.ifaverage_plugin.status_text)
        delay = UPDATE_INTERVAL_MS if live_hi else max(UPDATE_INTERVAL_MS, int(self._plot_render_time_ms * 1.5))
        self.after(min(delay, 250), self._update_loop)

    @staticmethod
    def _compress_spectrum(
        freq_mhz: np.ndarray, power_db: np.ndarray, max_points: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reduce FFT bins to display columns while preserving narrow peaks."""
        if power_db.size <= max_points:
            return freq_mhz, power_db
        edges = np.linspace(0, power_db.size, max_points + 1, dtype=np.int64)
        starts = edges[:-1]
        # Keep the strongest value in each rendered column, as SDRSharp does.
        reduced_power = np.maximum.reduceat(power_db, starts)
        reduced_freq = 0.5 * (freq_mhz[starts] + freq_mhz[edges[1:] - 1])
        return reduced_freq, reduced_power

    def _toggle_time_plot(self) -> None:
        self._layout_main_figure()
        self._time_xlim_state = None
        self._time_ylim_state = None
        self._last_time_plot_time = 0.0
        self._invalidate_main_blit()
        self.canvas.draw_idle()

    def _invalidate_main_blit(self, _event=None) -> None:
        self.main_blit.invalidate()

    def _set_metric(self, key: str, text: str) -> None:
        var = self.metric_vars[key]
        if var.get() != text:
            var.set(text)

    def _reset_metrics(self) -> None:
        for var in self.metric_vars.values():
            var.set("—")
        self._display_skipped_frames = 0
        self._fps_frames = 0
        self._fps_since = time.perf_counter()

    @staticmethod
    def _display_metrics(freq, power, center_hz, bin_hz):
        """Keep masked channels out of on-screen peak and floor readouts."""
        valid = np.isfinite(freq) & np.isfinite(power)
        if not valid.any():
            return "—", "—"
        off_dc = valid & (np.abs(freq * 1e6 - center_hz) > max(10_000., 5. * bin_hz))
        indices = np.flatnonzero(off_dc if off_dc.any() else valid)
        i = indices[np.argmax(power[indices])]
        floor = np.percentile(power[valid], 20)
        return f"{freq[i]:.6f} MHz  {power[i]:.1f} dB", f"{floor:.1f} dB"

    def _draw_plots(self) -> None:
        render_started = time.perf_counter()
        now = render_started
        with self.analysis_lock:
            fft_result = self.latest_fft
            analysis_frame = self.analysis_frames
            epoch = self.analysis_epoch
        if fft_result is None:
            return
        # The FFT worker may publish several frames between Tk callbacks.
        # Never redraw the same frame twice; this is the same latest-frame
        # policy used by high-rate instrumentation viewers.
        if analysis_frame <= self._last_drawn_analysis_frame:
            return
        if self._last_drawn_analysis_frame >= 0:
            self._display_skipped_frames += max(0, analysis_frame - self._last_drawn_analysis_frame - 1)
        freq_mhz, power_db, _image_coeff, _image_ratio_db, nfft = fft_result
        power_db = np.asarray(power_db, dtype=np.float32)
        bin_hz = self.sample_rate_hz / nfft
        # SDRSharp sets SpectrumWidth to the frontend sample rate after open,
        # so the complete FFT span is displayed (including the two edge bins).
        freq_display = freq_mhz
        if freq_display.size == 0:
            return

        # Keep SDRSharp's max-bin reduction and attack/decay behaviour, but
        # operate directly on floating-point dB values.  The former
        # ScaleFFT(-120, 0) byte conversion clipped every over-range value to
        # 0 dBFS and made it impossible to inspect the actual peak.
        try:
            display_width = int(round(float(self.ax_spec.get_window_extent().width)))
        except Exception:
            display_width = DISPLAY_SPECTRUM_BINS
        target_bins = min(max(int(display_width * SPECTRUM_POINTS_PER_PX), 64), max(int(power_db.size), 1))
        if self.display_spectrum.size != target_bins:
            self.display_spectrum = np.full(target_bins, np.nan, dtype=np.float32)
        # Compress once and reuse the result for both the spectrum and
        # waterfall.  The previous code performed the same reduction twice.
        compressed = np.asarray(
            sharp_smooth_copy(power_db, target_bins) if self.plot_smoothing_var.get()
            else self._compress_spectrum(freq_display, power_db, target_bins)[1],
            dtype=np.float32,
        )
        current = compressed
        old = self.display_spectrum[:target_bins]
        attack = SHARP_SPECTRUM_ATTACK
        decay = SHARP_SPECTRUM_DECAY
        old_valid = np.isfinite(old)
        ratio = np.where(old_valid & (current > old), attack, decay).astype(np.float32)
        smoothed = np.where(
            old_valid,
            old.astype(np.float32) * (1.0 - ratio) + current * ratio,
            current,
        ).astype(np.float32)
        self.display_spectrum = smoothed

        if target_bins == freq_display.size:
            freq_plot = freq_display
        else:
            freq_plot = np.linspace(freq_display[0], freq_display[-1], target_bins)
        power_plot = self.display_spectrum.astype(np.float32, copy=False)
        peak, floor = self._display_metrics(freq_plot, power_plot, self.center_hz, bin_hz)
        self._set_metric("peak", peak)
        self._set_metric("floor", floor)
        self.spec_line.set_data(freq_plot, power_plot)
        self._update_cursor2_draw(freq_plot, power_plot)
        self.default_spec_xlim = (float(freq_display[0]), float(freq_display[-1]))
        finite_power = power_plot[np.isfinite(power_plot)]
        if finite_power.size:
            # No dBFS floor or ceiling, so +dBFS and sub--120 dBFS values stay
            # visible.  The limits move only when the data leaves them or
            # fills too little of them: every move costs a full redraw.
            self.default_spec_ylim = stable_limits(
                self.default_spec_ylim, float(np.min(finite_power)), float(np.max(finite_power)),
                pad_fraction=0.12, min_pad=2.0,
            )
        spec_xlim = self.spec_manual_xlim or self.default_spec_xlim
        spec_ylim = self.spec_manual_ylim or self.default_spec_ylim
        layout_changed = False
        next_xlim_state = tuple(float(value) for value in spec_xlim)
        next_ylim_state = tuple(float(value) for value in spec_ylim)
        if self._plot_xlim_state != next_xlim_state:
            self.ax_spec.set_xlim(*spec_xlim)
            self.ax_waterfall.set_xlim(*spec_xlim)
            self._plot_xlim_state = next_xlim_state
            layout_changed = True
        if self._plot_ylim_state != next_ylim_state:
            self.ax_spec.set_ylim(*spec_ylim)
            self._plot_ylim_state = next_ylim_state
            layout_changed = True
        rbw_text = f"{bin_hz:,.1f} Hz · {nfft}"
        self._set_metric("rbw", rbw_text)
        dirty_axes = set()
        # The spectrum is a canvas line (free); at most one of the waterfall
        # image (~15 ms at 4K) and the IQ blit is rebuilt per tick.
        waterfall_due = now - self._last_waterfall_plot_time >= WATERFALL_UPDATE_INTERVAL_S
        time_due = now - self._last_time_plot_time >= TIME_PLOT_UPDATE_INTERVAL_S
        if waterfall_due and time_due:
            if self._last_waterfall_plot_time <= self._last_time_plot_time:
                time_due = False
            else:
                waterfall_due = False
        if waterfall_due:
            if self.waterfall.shape[1] != target_bins:
                self.waterfall = np.full((WATERFALL_ROWS, target_bins), np.nan, dtype=np.float32)
                self.waterfall_img.set_data(self.waterfall)
            binned = compressed.copy()
            previous = self.waterfall[-1, :].astype(np.float32, copy=False)
            previous_valid = np.isfinite(previous)
            wf_ratio = np.where(
                previous_valid & (binned > previous),
                SHARP_WATERFALL_ATTACK,
                SHARP_WATERFALL_DECAY,
            ).astype(np.float32)
            binned = np.where(
                previous_valid,
                previous * (1.0 - wf_ratio) + binned * wf_ratio,
                binned,
            ).astype(np.float32)
            # push_row scrolls self.waterfall in place (the artist holds the
            # same array) and recolours only the new row.
            self.waterfall_img.push_row(binned)
            if self._waterfall_clim_frame == -1:
                self._update_scale()
            extent = (float(freq_display[0]), float(freq_display[-1]), 0, WATERFALL_ROWS)
            if tuple(self.waterfall_img.get_extent()) != extent:
                self.waterfall_img.set_extent(extent)
            if (analysis_frame - self._waterfall_clim_frame) >= PLOT_CLIM_UPDATE_EVERY:
                waterfall_values = self.waterfall[np.isfinite(self.waterfall)]
                if waterfall_values.size:
                    wf_min = float(np.min(waterfall_values))
                    wf_max = float(np.max(waterfall_values))
                    wf_span = max(wf_max - wf_min, 1e-3)
                    wf_pad = max(1.0, wf_span * 0.05)
                    self.waterfall_clim = (wf_min - wf_pad, wf_max + wf_pad)
                    self.waterfall_img.set_clim(*self.waterfall_clim)
                    self._update_scale()
                self._waterfall_clim_frame = analysis_frame
            self._last_waterfall_plot_time = now

        show_time = self.ax_time.get_visible()
        if waterfall_due is False and not show_time:
            # Nothing else is drawn on the IQ turn, so the waterfall can go.
            waterfall_due = now - self._last_waterfall_plot_time >= WATERFALL_UPDATE_INTERVAL_S
        if time_due:
            # The IQ statistics (RMS, clipping) are cheap and stay live even
            # with the plot hidden.
            time_iq = self._recent_iq(self.time_depth_var.get())
            i_vals = np.real(time_iq) / 256.0
            q_vals = np.imag(time_iq) / 256.0
            if show_time:
                x = np.arange(time_iq.size)
                self.i_line.set_data(x, i_vals)
                self.q_line.set_data(x, q_vals)
            self.default_time_xlim = (0.0, float(max(self.time_depth_var.get(), time_iq.size)))
        else:
            time_iq = np.empty(0, dtype=np.complex64)
        if time_iq.size:
            i_mean = float(np.mean(i_vals))
            q_mean = float(np.mean(q_vals))
            iq_rms = float(np.sqrt(np.mean(i_vals**2 + q_vals**2)))
            clip_pct = float(np.mean((np.abs(i_vals) >= 127.5) | (np.abs(q_vals) >= 127.5)) * 100.0)
            iq_min = float(min(np.min(i_vals), np.min(q_vals)))
            iq_max = float(max(np.max(i_vals), np.max(q_vals)))
            self.default_time_ylim = stable_limits(
                self.default_time_ylim, iq_min, iq_max,
                pad_fraction=0.15, min_pad=MIN_IQ_SPAN_COUNTS, shrink_ratio=3.0,
            )
            time_xlim = tuple(map(float, self.time_manual_xlim or self.default_time_xlim))
            time_ylim = tuple(map(float, self.time_manual_ylim or self.default_time_ylim))
            if show_time and self._time_xlim_state != time_xlim:
                self.ax_time.set_xlim(*time_xlim)
                self._time_xlim_state = time_xlim
                layout_changed = True
            if show_time and self._time_ylim_state != time_ylim:
                self.ax_time.set_ylim(*time_ylim)
                self._time_ylim_state = time_ylim
                layout_changed = True
            self._set_metric("iq", f"{iq_rms:.0f}  (DC {i_mean:+.1f}/{q_mean:+.1f})")
            self._set_metric("clip", f"{clip_pct:.3f} %")
            self._last_time_plot_time = now
            if show_time:
                dirty_axes.add(self.ax_time)
        self._last_drawn_analysis_frame = analysis_frame
        self._plot_render_count += 1
        self._fps_frames += 1
        if layout_changed:
            # New limits: one full Matplotlib draw; its draw_event re-projects
            # the live items.
            self._invalidate_main_blit()
            self.main_blit.update(dirty_axes)
        else:
            if dirty_axes:
                self.main_blit.update(dirty_axes)
            self.live_waterfall.redraw()
        self._plot_render_time_ms = (time.perf_counter() - render_started) * 1000.0
        self._diagnostic_render = (epoch, analysis_frame, time.monotonic())

    def reset_zoom(self, draw: bool = True) -> None:
        self.spec_manual_xlim = None
        self.spec_manual_ylim = None
        self.time_manual_xlim = None
        self.time_manual_ylim = None
        self._apply_zoom_state()
        if draw:
            self.canvas.draw_idle()

    def _reset_spectrum_zoom(self, draw: bool = True) -> None:
        self.spec_manual_xlim = None
        self._apply_zoom_state()
        if draw:
            self.canvas.draw_idle()

    def _apply_zoom_state(self) -> None:
        spec_xlim = self.spec_manual_xlim or self.default_spec_xlim
        spec_ylim = self.spec_manual_ylim or self.default_spec_ylim
        time_xlim = self.time_manual_xlim or self.default_time_xlim
        time_ylim = self.time_manual_ylim or self.default_time_ylim
        self.ax_spec.set_xlim(*spec_xlim)
        self.ax_spec.set_ylim(*spec_ylim)
        self.ax_waterfall.set_xlim(*spec_xlim)
        self.ax_time.set_xlim(*time_xlim)
        self.ax_time.set_ylim(*time_ylim)
        # Record what is now applied so the next frame does not see a
        # change and schedule a second full redraw for the same zoom step.
        self._plot_xlim_state = tuple(map(float, spec_xlim))
        self._plot_ylim_state = tuple(map(float, spec_ylim))
        self._time_xlim_state = tuple(map(float, time_xlim))
        self._time_ylim_state = tuple(map(float, time_ylim))

    def _on_scroll(self, event) -> None:
        if event.inaxes not in (self.ax_spec, self.ax_waterfall, self.ax_time):
            return

        factor = 1.0 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        ctrl = self._event_has_ctrl(event)

        if event.inaxes in (self.ax_spec, self.ax_waterfall):
            if ctrl:
                current = self.spec_manual_ylim or tuple(self.ax_spec.get_ylim())
                anchor = event.ydata if event.inaxes == self.ax_spec and event.ydata is not None else self._mid(current)
                self.spec_manual_ylim = self._zoom_limits(current, anchor, factor, MIN_POWER_SPAN_DB)
            else:
                current = self.spec_manual_xlim or tuple(self.ax_spec.get_xlim())
                anchor = event.xdata if event.xdata is not None else self._mid(current)
                self.spec_manual_xlim = self._zoom_limits(
                    current,
                    anchor,
                    factor,
                    MIN_SPEC_SPAN_MHZ,
                    bounds=self.default_spec_xlim,
                )
        elif event.inaxes is self.ax_time:
            if ctrl:
                current = self.time_manual_ylim or tuple(self.ax_time.get_ylim())
                anchor = event.ydata if event.ydata is not None else self._mid(current)
                self.time_manual_ylim = self._zoom_limits(
                    current,
                    anchor,
                    factor,
                    MIN_IQ_SPAN_COUNTS,
                    bounds=(-32768.0, 32767.0),
                )
            else:
                current = self.time_manual_xlim or tuple(self.ax_time.get_xlim())
                anchor = event.xdata if event.xdata is not None else self._mid(current)
                self.time_manual_xlim = self._zoom_limits(
                    current,
                    anchor,
                    factor,
                    MIN_TIME_SPAN_SAMPLES,
                    bounds=self.default_time_xlim,
                )

        self._apply_zoom_state()
        self.canvas.draw_idle()

    def _on_button_press(self, event) -> None:
        if self._is_left_click(event) and event.inaxes in (self.ax_spec, self.ax_waterfall, self.ax_time):
            self._pan_state = {
                "axes": event.inaxes,
                "xdata": event.xdata,
                "ydata": event.ydata,
                "spec_xlim": tuple(self.ax_spec.get_xlim()),
                "spec_ylim": tuple(self.ax_spec.get_ylim()),
                "time_xlim": tuple(self.ax_time.get_xlim()),
                "time_ylim": tuple(self.ax_time.get_ylim()),
            }
            return

        if not self._is_right_click(event):
            return
        if event.inaxes in (self.ax_spec, self.ax_waterfall):
            self.spec_manual_xlim = None
            self.spec_manual_ylim = None
            self._apply_zoom_state()
            self.canvas.draw_idle()
        elif event.inaxes is self.ax_time:
            self.time_manual_xlim = None
            self.time_manual_ylim = None
            self._apply_zoom_state()
            self.canvas.draw_idle()

    def _on_button_release(self, event) -> None:
        self._pan_state = None

    def _on_mouse_motion(self, event) -> None:
        if self._pan_state is None:
            if event.inaxes is self.ax_spec and event.xdata is not None and event.ydata is not None:
                self._update_spec_cursor(float(event.xdata), float(event.ydata))
            elif event.inaxes is not self.ax_spec:
                self._hide_spec_cursor()
            return
        if event.inaxes is not self._pan_state["axes"]:
            self._hide_spec_cursor()
            return
        if event.xdata is None:
            return

        axes = self._pan_state["axes"]
        start_x = self._pan_state["xdata"]
        start_y = self._pan_state["ydata"]
        if start_x is None:
            return

        dx = float(start_x - event.xdata)
        if axes in (self.ax_spec, self.ax_waterfall):
            xlim = self._shift_limits(self._pan_state["spec_xlim"], dx, self.default_spec_xlim)
            self.spec_manual_xlim = xlim
            if axes is self.ax_spec and start_y is not None and event.ydata is not None:
                dy = float(start_y - event.ydata)
                self.spec_manual_ylim = self._shift_limits(self._pan_state["spec_ylim"], dy)
        elif axes is self.ax_time:
            xlim = self._shift_limits(self._pan_state["time_xlim"], dx, self.default_time_xlim)
            self.time_manual_xlim = xlim
            if start_y is not None and event.ydata is not None:
                dy = float(start_y - event.ydata)
                self.time_manual_ylim = self._shift_limits(
                    self._pan_state["time_ylim"],
                    dy,
                    bounds=(-32768.0, 32767.0),
                )

        self._apply_zoom_state()
        self.canvas.draw_idle()
    _mid = staticmethod(plot_limits.mid)
    _event_has_ctrl = staticmethod(plot_limits.event_has_ctrl)
    _is_right_click = staticmethod(plot_limits.is_right_click)
    _is_left_click = staticmethod(plot_limits.is_left_click)
    _shift_limits = staticmethod(plot_limits.shift_limits)
    _zoom_limits = staticmethod(plot_limits.zoom_limits)

    def _update_status(self) -> None:
        now = time.time()
        elapsed = now - self.last_rate_time
        if elapsed < 0.5:
            return
        rate = (self.samples_total - self.last_rate_samples) / elapsed
        self.measured_rate_msps = rate / 1e6
        self.last_rate_time = now
        self.last_rate_samples = self.samples_total
        perf_now = time.perf_counter()
        fps_elapsed = perf_now - self._fps_since
        if fps_elapsed > 0.0:
            self._display_fps = self._fps_frames / fps_elapsed
        self._fps_frames = 0
        self._fps_since = perf_now
        receiver = self.receiver
        if receiver is None:
            return
        self._set_metric("rate", f"{self.measured_rate_msps:.3f} MS/s")
        self._set_metric("drops", f"{receiver.dropped_chunks} / {self._display_skipped_frames}")
        self._set_metric("fps", f"{self._display_fps:.1f}  ({self._plot_render_time_ms:.0f} ms)")
        if self.analysis_error:
            return
        with self.analysis_lock:
            image_ratio_db = self.analysis_image_ratio_db
        quadrature = "正交" if getattr(receiver, "quadrature_mode_forced", False) else "未知"
        native_note = ''
        if getattr(receiver,'burst_iq',False):
            stats = receiver.telemetry()
            native_note = (f"完整块 {stats['complete_blocks']} · 残块 {stats['incomplete_blocks']} · "
                           f"序号缺块 {stats['missing_blocks']} · 有效采样 {stats['effective_seconds']:.4f}s · ")
            if stats.get('transient_socket_errors',0):
                age=stats.get('input_age_seconds')
                native_note+=f"UDP临时错误重试 {stats['transient_socket_errors']} 次 · "
                if age is not None and age>=2:native_note+=f"断流 {age:.1f}s；保持监听 · "
        if getattr(receiver, 'continuous_fft', False):
            native_note = (f'C++ 采集 · 显示平均 {self.analysis_average_frames} 帧 · '
                           f'源缺样 {receiver.missing_api_samples} · '
                           f'C++ 队列缺样 {receiver.native_queue_dropped_samples} · ')
        self.status_var.set(
            f"运行中 · {self._source_description()} · 采样 {self.samples_total:,} · "
            f"{native_note}"
            f"FFT {self.analysis_frames:,} 帧 @ {self.analysis_fft_rate:.0f} Hz · "
            f"队列 {self.iq_queue.qsize()} · 过载 {receiver.overload_events} · "
            f"镜像比 {image_ratio_db:.1f} dB · IQ 模式 {quadrature} · "
            f"去直流 {'开' if REMOVE_COMPLEX_DC else '关'}"
        )

    @staticmethod
    def _nearest_index(sorted_x: np.ndarray, value: float) -> int:
        """Find the closest sample on either monotonic frequency axis."""
        if sorted_x[0] > sorted_x[-1]:
            return len(sorted_x)-1-SpectrumWindow._nearest_index(sorted_x[::-1], value)
        idx = int(np.searchsorted(sorted_x, value))
        if idx <= 0:
            return 0
        if idx >= len(sorted_x):
            return len(sorted_x) - 1
        return idx - 1 if value - sorted_x[idx - 1] <= sorted_x[idx] - value else idx

    def _update_spec_cursor(self, freq_mhz: float, amp_db: float) -> None:
        now = time.monotonic()
        if now - getattr(self, "_cursor_last_draw", 0) < 0.04:
            return
        self._cursor_last_draw = now
        line = self.spec_line
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        if xdata is None or ydata is None or len(xdata) == 0:
            return
        idx = self._nearest_index(xdata, freq_mhz)
        cursor_freq = float(xdata[idx])
        cursor_amp = float(ydata[idx])
        if not math.isfinite(cursor_amp):
            self._hide_spec_cursor()
            return
        raw_amp = cursor_amp
        with self.analysis_lock:
            latest = self.latest_fft
        if latest is not None:
            raw_freq, raw_power = latest[0], latest[1]
            raw_idx = self._nearest_index(np.asarray(raw_freq), cursor_freq)
            raw_amp = float(np.asarray(raw_power)[raw_idx])
        bbox = self.ax_spec.get_window_extent()
        if bbox and bbox.height > 0:
            ylim = self.ax_spec.get_ylim()
            y_range = ylim[1] - ylim[0]
            offset_db = (5.0 / bbox.height) * y_range
        else:
            offset_db = 0.0
        self.spec_cursor_marker.set_data([cursor_freq], [cursor_amp + offset_db])
        self.spec_cursor_marker.set_visible(True)
        unit = 'API相对dB' if self.source_mode_var.get()==SOURCE_MODE_RSA else 'dBFS/Hz' if getattr(self.receiver, 'continuous_fft', False) else 'dBFS'
        self.spec_cursor_text.set_text(
            f"{cursor_freq:.6f} MHz\n显示 {cursor_amp:.1f} {unit}\nFFT {raw_amp:.1f} {unit}"
        )
        self.spec_cursor_text.set_visible(True)

    def _hide_spec_cursor(self) -> None:
        if self.spec_cursor_marker.get_visible():
            self.spec_cursor_marker.set_visible(False)
            self.spec_cursor_text.set_visible(False)

    def _on_axes_leave(self, event) -> None:
        if event.inaxes is self.ax_spec:
            self._hide_spec_cursor()

    def _inc_time_depth(self) -> None:
        val = self.time_depth_var.get()
        if val < 8192:
            self.time_depth_var.set(val * 2)
            self.time_manual_xlim = None

    def _dec_time_depth(self) -> None:
        val = self.time_depth_var.get()
        if val > 256:
            self.time_depth_var.set(val // 2)
            self.time_manual_xlim = None


    def _update_cursor2_draw(self, freq_mhz: np.ndarray, power_db: np.ndarray) -> None:
        freq_text = self.cursor2_freq_var.get().strip()
        if not freq_text:
            self.cursor2_marker.set_visible(False)
            self.cursor2_text.set_visible(False)
            return
        try:
            target_mhz = float(freq_text)
        except ValueError:
            self.cursor2_marker.set_visible(False)
            self.cursor2_text.set_visible(False)
            return
        idx = self._nearest_index(np.asarray(freq_mhz), target_mhz)
        if not math.isfinite(target_mhz) or not np.isfinite(power_db[idx]):
            self.cursor2_marker.set_visible(False)
            self.cursor2_text.set_visible(False)
            return
        cf = float(freq_mhz[idx])
        ca = float(power_db[idx])
        ylim = self.ax_spec.get_ylim()
        y_range = ylim[1] - ylim[0]
        bbox = self.ax_spec.get_window_extent()
        if bbox and bbox.height > 0:
            offset_db = (5.5 / bbox.height) * y_range
        else:
            offset_db = 0.0
        self.cursor2_marker.set_data([cf], [ca + offset_db])
        self.cursor2_marker.set_visible(True)
        unit = 'API相对dB' if self.source_mode_var.get()==SOURCE_MODE_RSA else 'dBFS/Hz' if getattr(self.receiver, 'continuous_fft', False) else 'dBFS'
        self.cursor2_text.set_text(f"C2: {cf:.6f} MHz\n{ca:.1f} {unit}")
        self.cursor2_text.set_visible(True)

    def _set_cursor2_freq(self) -> None:
        xdata = np.asarray(self.spec_line.get_xdata())
        ydata = np.asarray(self.spec_line.get_ydata())
        if xdata.size:
            self._update_cursor2_draw(xdata, ydata)
        else:
            self.cursor2_marker.set_visible(False)
            self.cursor2_text.set_visible(False)

    def _peak_cursor2(self) -> None:
        line = self.spec_line
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        if xdata is None or ydata is None or len(xdata) == 0:
            return
        peak_idx = int(np.argmax(ydata))
        self.cursor2_freq_var.set(f"{float(xdata[peak_idx]):.6f}")

    def _clear_cursor2(self) -> None:
        self.cursor2_freq_var.set("")
        self.cursor2_marker.set_visible(False)
        self.cursor2_text.set_visible(False)

    def _inc_nfft(self) -> None:
        val = self.nfft_var.get()
        max_nfft = 1 << 18
        if val < max_nfft:
            self._set_nfft(val * 2)

    def _dec_nfft(self) -> None:
        val = self.nfft_var.get()
        if val > 512:
            self._set_nfft(val // 2)

    def _set_nfft(self, value: int) -> None:
        if self.source_mode_var.get() == SOURCE_MODE_AD9361 and (
                int(value)>BLOCK_SAMPLES or int(value)<512 or BLOCK_SAMPLES % int(value)):
            self.nfft_var.set(self.analysis_nfft)
            messagebox.showerror('AD9361 FFT','每块8192点；FFT可选512～8192的2次幂，不能跨块拼接。',parent=self)
            return
        if hasattr(self.integration,'validate_size'):
            try:
                self.integration.validate_size(value)
            except ValueError as exc:
                self.nfft_var.set(self.analysis_nfft)
                messagebox.showerror('平均参数错误',str(exc),parent=self)
                return
        streaming = self.running and self.receiver is not None
        if streaming:
            self._stop_analysis_worker()
        value = max(512, min(int(value), 1 << 18))
        self.nfft_var.set(value)
        # The analysis thread reads this plain integer between frames.  It is
        # replaced only at a frame boundary, so a partially filled frame is
        # never mixed with two FFT sizes.
        self.analysis_nfft = value
        if streaming:
            self._reset_analysis_stream()
            self._start_analysis_worker()
        self._update_background_status()

    def _on_close(self) -> None:
        if self._closing_archive_window:
            return
        self._closing_archive_window = True
        try:
            self.save_slot_settings()
        except Exception:
            pass
        try:
            self.stop_receiver(archive_reason='app_closed')
        except Exception:
            self._closing_archive_window = False
            raise
        self._finish_window_close()

    def _finish_window_close(self) -> None:
        archive = self.spectral_archive
        if archive is not None and archive.status['state'] == 'stopping':
            self.status_var.set('正在保存最后一段频谱…')
            self.after(50, self._finish_window_close)
            return
        self._integration_checkpoint_writer.close()
        if getattr(self,'ifaverage_plugin',None) is not None:self.ifaverage_plugin.close()
        if self.on_close_callback is not None:
            try:
                self.on_close_callback(self)
            except Exception:
                pass
        self.destroy()
