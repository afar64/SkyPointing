"""Draggable horizon sky chart: a tk.Canvas widget.

The view looks out from the observing site at the current time: ground
below the horizon, sky above, the Milky Way band, constellation figures and
names, stars sized and coloured by magnitude and B-V, the Sun, the galactic
plane and centre, the antenna pointing and the selected target.

Mouse: drag rotates the sky (the point under the pointer stays under it),
wheel zooms about the pointer, click selects a star or a point on the sky,
double-click centres there, right-click opens a menu.  Keys: arrows pan,
+/- zoom.

Everything is drawn as canvas items from numpy-projected coordinates; a
4K frame takes ~20-30 ms, so dragging stays smooth without images.
"""

from __future__ import annotations

import math
import time
import tkinter as tk
from datetime import datetime, timezone
from tkinter import font as tkfont

import numpy as np

import astro_math as am
import sky_projection as sp
import sky_scene
import theme

EL_MIN, EL_MAX = 0.5, 89.0          # view-centre elevation range
FOV_MIN, FOV_MAX, FOV_DEFAULT = 8.0, 140.0, 75.0
DRAG_THRESHOLD_PX = 4
PICK_RADIUS_PX = 14
TICK_MS = 10_000                    # sidereal motion refresh
SKY_FULL_REFRESH_S = 300.0          # scene rebuild cadence (~1° drift, a few px)

# Sky gradient, horizon -> zenith, and the ground.
HORIZON_RGB = np.array([34.0, 50.0, 92.0])
MIDSKY_RGB = np.array([14.0, 23.0, 56.0])
ZENITH_RGB = np.array([5.0, 8.0, 26.0])
GROUND = "#07090d"
HORIZON_LINE = "#4f6b96"
# Milky Way layers are stippled (half the pixels), so the sky gradient shows
# through and the band blends at every elevation; brighter colours inside.
MW_LAYER_COLORS = ("#3a4a72", "#56688f", "#7b8db0")
MW_STIPPLE = "gray50"
LINE_COLOR = "#375777"
PLANE_COLOR = "#a8743a"
# Equatorial grid, deliberately brighter than the constellation lines so the
# RA/Dec structure reads at a glance; the celestial equator stands out most.
GRID_COLOR = "#4fae9b"
EQUATOR_COLOR = "#7ce3c9"
SELECT_COLOR = "#61f0bb"
ANTENNA_COLOR = "#ff91d2"
SUN_COLOR = "#ffd84a"
# Parallels used for the sky gradient (dense near the horizon, where the
# colour changes fastest, so no steps are visible).
CAP_ELEVATIONS = (0.0, 1.0, 2.0, 3.2, 4.5, 6.0, 7.7, 9.5, 11.5, 13.8, 16.3, 19.0, 22.0, 25.5,
                  29.5, 34.0, 39.0, 45.0, 52.0, 60.0, 69.0, 79.0)
CARDINALS = {0: "北", 45: "东北", 90: "东", 135: "东南", 180: "南", 225: "西南", 270: "西", 315: "西北"}


def sky_rgb(el_deg) -> np.ndarray:
    """Sky colour at elevation (deg); broadcasts over arrays."""
    t = np.clip(np.asarray(el_deg, dtype=np.float64) / 90.0, 0.0, 1.0)[..., None]
    lower = HORIZON_RGB + (MIDSKY_RGB - HORIZON_RGB) * np.clip(t / 0.22, 0.0, 1.0)
    return lower + (ZENITH_RGB - lower) * np.clip((t - 0.22) / 0.78, 0.0, 1.0)


def hex_rgb(rgb) -> str:
    r, g, b = (int(max(0, min(255, round(float(c))))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def clip_ring(ring: np.ndarray, normal, offset: float = 0.0,
              arc_step_deg: float = 2.0) -> np.ndarray | None:
    """Clip a spherical polygon (unit vectors) to the cap ``normal . v >= offset``.

    Sutherland-Hodgman, except that where the polygon leaves the cap and
    comes back, the gap is closed along the cap's boundary circle (points
    every ``arc_step_deg``) instead of by a straight chord, which projects
    as a line cutting into the cap."""
    normal = np.asarray(normal, dtype=np.float64)
    side = ring @ normal - offset
    inside = side >= 0.0
    if inside.all():
        return ring
    if not inside.any():
        return None
    centre = normal * offset
    radius = math.sqrt(max(0.0, 1.0 - offset * offset))
    out: list = []
    exit_pt = None
    first_entry_slot = None
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        if inside[i]:
            out.append(a)
        if inside[i] != inside[(i + 1) % n]:
            t = side[i] / (side[i] - side[(i + 1) % n])
            c = a + (b - a) * t
            c = centre + (c - centre) * (radius / max(np.linalg.norm(c - centre), 1e-12))
            if inside[i]:                       # leaving the cap
                out.append(c)
                exit_pt = c
            else:                               # coming back
                if exit_pt is None:
                    first_entry_slot = len(out)   # its exit comes at the end
                else:
                    out.extend(_boundary_arc(exit_pt, c, centre, normal, radius, arc_step_deg))
                    exit_pt = None
                out.append(c)
    if exit_pt is not None and first_entry_slot is not None:
        entry = out[first_entry_slot]
        out.extend(_boundary_arc(exit_pt, entry, centre, normal, radius, arc_step_deg))
    return np.asarray(out) if len(out) >= 3 else None


def _boundary_arc(p, q, centre, normal, radius, step_deg):
    """Points strictly between p and q on the boundary circle (shorter way)."""
    if radius < 1e-9:
        return []
    u = (p - centre) / radius
    w = np.cross(normal, u)
    qv = (q - centre) / radius
    ang = math.atan2(float(qv @ w), float(qv @ u))
    steps = int(abs(math.degrees(ang)) // step_deg)
    if steps < 1:
        return []
    ts = np.linspace(0.0, ang, steps + 2)[1:-1]
    return list(centre + radius * (np.cos(ts)[:, None] * u + np.sin(ts)[:, None] * w))


def _clip_polyline_above_horizon(pts: np.ndarray, begin: np.ndarray):
    """Split ENU polylines where they cross z = 0; keep the parts above."""
    out_pts, out_begin = [], []
    run_open = False
    for i in range(len(pts)):
        p = pts[i]
        if begin[i]:
            run_open = False
        if i > 0 and not begin[i]:
            q = pts[i - 1]
            if (q[2] >= 0.0) != (p[2] >= 0.0):
                c = q + (p - q) * (q[2] / (q[2] - p[2]))
                out_pts.append(c)
                out_begin.append(not run_open)
                run_open = p[2] >= 0.0
        if p[2] >= 0.0:
            out_pts.append(p)
            out_begin.append(not run_open)
            run_open = True
        else:
            run_open = False
    if not out_pts:
        return np.zeros((0, 3)), np.zeros(0, dtype=bool)
    return np.asarray(out_pts), np.asarray(out_begin, dtype=bool)
class SkyChart(tk.Canvas):
    """Horizon sky view.

    ``site`` returns (lat, lon) in degrees.  ``on_select(sel)`` is called
    with the selected object as a dict (kind, name, ra, dec, mag);
    ``on_goto(sel)`` from the context menu's "point the antenna here".
    """

    full_refresh_s = SKY_FULL_REFRESH_S

    def __init__(self, master, site, on_select=None, on_goto=None, **kw) -> None:
        kw.setdefault("background", GROUND)
        kw.setdefault("highlightthickness", 0)
        super().__init__(master, **kw)
        self.site = site
        self.on_select = on_select
        self.on_goto = on_goto
        self.cat = sky_scene.catalog()
        self.az0, self.el0, self.fov = 180.0, 30.0, FOV_DEFAULT
        self.antenna_azel: tuple[float, float] | None = None
        self.selection: dict | None = None
        self.render_ms = 0.0
        self._redraw_pending = False
        self._last_full_render = 0.0
        self._static_items: frozenset = frozenset()
        self._dyn_items: tuple[int, ...] = ()
        self._press = None              # (x, y, world ENU vector)
        self._dragging = False
        self._skip_release_select = False
        self._menu = tk.Menu(self, tearoff=0)
        self.show_grid = self.show_lines = self.show_names = self.show_plane = True
        self._star_hits = None          # (xy array, star indices) of last frame
        self._view = None               # (cx, cy, k, w, h) of last frame
        s = theme.SCALE
        self._fonts = {
            "star": tkfont.Font(family=theme.UI_FONT, size=9),
            "con": tkfont.Font(family=theme.UI_FONT, size=10, slant="italic"),
            "info": tkfont.Font(family=theme.MONO_FONT, size=9),
            "cardinal": tkfont.Font(family=theme.UI_FONT, size=11, weight="bold"),
            "small": tkfont.Font(family=theme.UI_FONT, size=8),
        }
        self._px = s
        self._update_time()
        self.bind("<Configure>", lambda _e: self.request_redraw())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_motion)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Double-Button-1>", self._on_double)
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<ButtonPress-3>", self._on_menu)
        for key, (daz, dfov) in {
            "<Left>": (-1, 0), "<Right>": (1, 0), "<plus>": (0, -1), "<equal>": (0, -1),
            "<minus>": (0, 1), "<KP_Add>": (0, -1), "<KP_Subtract>": (0, 1),
        }.items():
            self.bind(key, lambda _e, d=daz, f=dfov: self._key_pan(d, 0, f))
        self.bind("<Up>", lambda _e: self._key_pan(0, 1, 0))
        self.bind("<Down>", lambda _e: self._key_pan(0, -1, 0))
        self.after(TICK_MS, self._tick)

    # ---------- time-dependent state (recomputed on ticks, not per frame) ----------
    def _update_time(self) -> None:
        lat, lon = self.site()
        at = datetime.now(timezone.utc)
        jd = am.julian_day(at)
        self.lat, self.lst = lat, am.lst_deg(jd, lon)
        H = sp.horizon_matrix(lat, self.lst)
        self.H = H
        J = self.catalog_H = self._catalog_to_horizon(H, at)
        c = self.cat
        self.star_enu = c.star_vec @ J.T
        self.line_enu, self.line_begin = _clip_polyline_above_horizon(c.line_vec @ J.T, c.line_begin)
        self.plane_enu, self.plane_begin = _clip_polyline_above_horizon(c.plane_vec @ J.T, c.plane_begin)
        self.grid_enu, self.grid_begin = _clip_polyline_above_horizon(c.grid_vec @ H.T, c.grid_begin)
        self.equator_enu, self.equator_begin = _clip_polyline_above_horizon(
            c.equator_vec @ H.T, c.equator_begin
        )
        self.con_enu = c.con_vec @ J.T
        self.gc_enu = J @ c.gc_vec
        self.gc_radec = self.catalog_radec(*c.gc_radec)
        self.sun_radec = am.sun_ra_dec(jd)
        self.sun_enu = H @ sp.radec_to_vec(*self.sun_radec)
        # Milky Way rings clipped to the horizon, with their fill colours
        # (fading toward the horizon, like extinction).
        mw = []
        for li, layer in enumerate(c.mw_layers):
            layer_rgb = np.array([int(MW_LAYER_COLORS[li][i:i + 2], 16) for i in (1, 3, 5)], float)
            for ring, glow in layer:
                enu = ring @ J.T
                if enu[:, 2].max() <= 0.0:
                    continue
                if enu[:, 2].min() < 0.0:
                    enu = clip_ring(enu, (0.0, 0.0, 1.0))
                    if enu is None:
                        continue
                el = math.degrees(math.asin(max(-1.0, min(1.0, float(enu[:, 2].mean())))))
                fade = min(1.0, 0.35 + el / 20.0) * min(1.0, 0.45 + 0.55 * glow)
                rgb = sky_rgb(el) + (layer_rgb - sky_rgb(el)) * fade
                mw.append((enu, hex_rgb(rgb)))
        self.mw = mw
        self.time_label = time.strftime("%H:%M")

    def _catalog_to_horizon(self, horizon: np.ndarray, at: datetime) -> np.ndarray:
        return horizon

    def catalog_radec(self, ra: float, dec: float) -> tuple[float, float]:
        """Catalog direction expressed in the coordinate frame used for go-to."""
        if self.catalog_H is self.H:
            return ra, dec
        return sp.vec_to_radec(self.H.T @ self.catalog_H @ sp.radec_to_vec(ra, dec))

    def _tick(self) -> None:
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if not self._dragging:
            self._update_time()
            # Stars drift ~1° in five minutes (a few px on screen), so the
            # full scene rebuild only needs that cadence; the clock and the
            # antenna marker stay live through the cheap dynamic layer.
            if time.perf_counter() - self._last_full_render >= self.full_refresh_s:
                self.request_redraw()
            else:
                self.refresh_dynamic()
        self.after(TICK_MS, self._tick)
    # ---------- projection ----------
    def _project(self, enu: np.ndarray):
        """ENU (n,3) -> screen xy (n,2), mask of points in front of the view."""
        cx, cy, k, w, h = self._view
        cam = enu @ self._M.T
        d = 1.0 + cam[:, 2]
        front = cam[:, 2] > self._zcut
        d = np.where(front, d, 1.0)
        xy = np.empty((len(enu), 2))
        xy[:, 0] = np.clip(cx + k * cam[:, 0] / d, -2.0 * w, 3.0 * w)
        xy[:, 1] = np.clip(cy - k * cam[:, 1] / d, -2.0 * h, 3.0 * h)
        return xy, front

    def _onscreen(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        _cx, _cy, _k, w, h = self._view
        return ((xy[:, 0] >= -margin) & (xy[:, 0] <= w + margin)
                & (xy[:, 1] >= -margin) & (xy[:, 1] <= h + margin))

    def _set_view(self) -> bool:
        w, h = self.winfo_width(), self.winfo_height()
        if w < 8 or h < 8:
            return False
        k = sp.stereo_scale(self.fov, h)
        self._view = (w / 2.0, h / 2.0, k, float(w), float(h))
        self._M = sp.camera_matrix(self.az0, self.el0)
        # Points farther than the screen corner (plus margin) are culled.
        rho = 1.3 * math.hypot(w, h) / 2.0 / k
        self._zcut = (1.0 - rho * rho) / (1.0 + rho * rho)
        return True

    # ---------- frame ----------
    def request_redraw(self) -> None:
        if not self._redraw_pending:
            self._redraw_pending = True
            self.after_idle(self._redraw)

    def refresh_dynamic(self) -> None:
        """Redraw only the clock/selection/antenna layer.

        The star scene itself rebuilds on full redraws; between them its
        sidereal drift is a few pixels, so ticks and antenna updates take
        the cheap path instead of recreating hundreds of canvas items.
        """
        if self._view is None:
            self.request_redraw()
            return
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        if self._dyn_items:
            self.delete(*self._dyn_items)
        self._labels = self._overlay_boxes()
        self._draw_selection()
        self._draw_antenna()
        self._draw_overlay()
        self._dyn_items = tuple(iid for iid in self.find_all() if iid not in self._static_items)

    def _redraw(self) -> None:
        self._redraw_pending = False
        try:
            if not self.winfo_exists() or not self._set_view():
                return
        except tk.TclError:
            return
        t0 = time.perf_counter()
        self.delete("all")
        self._labels: list[tuple[float, float, float, float]] = self._overlay_boxes()
        self._draw_sky()
        self._draw_milky_way()
        if self.show_grid:
            self._draw_reference_grid()
        if self.show_lines:
            self._draw_polylines(self.line_enu, self.line_begin, LINE_COLOR, 1)
        if self.show_plane:
            self._draw_polylines(self.plane_enu, self.plane_begin, PLANE_COLOR, 1, dash=(6, 4))
        self._draw_horizon()
        self._draw_stars()
        self._draw_constellation_names()
        self._draw_sun_and_gc()
        self._static_items = frozenset(self.find_all())
        self._draw_selection()
        self._draw_antenna()
        self._draw_overlay()
        self._dyn_items = tuple(iid for iid in self.find_all() if iid not in self._static_items)
        self.render_ms = (time.perf_counter() - t0) * 1000.0
        self._last_full_render = time.perf_counter()

    def _draw_reference_grid(self) -> None:
        self._draw_polylines(self.grid_enu, self.grid_begin, GRID_COLOR, 1)
        self._draw_polylines(self.equator_enu, self.equator_begin, EQUATOR_COLOR,
                             max(2, round(2.0 * self._px)))

    def _draw_sky(self) -> None:
        cx, cy, k, w, h = self._view
        edges = CAP_ELEVATIONS + (90.0,)
        for e_lo, e_hi in zip(edges[:-1], edges[1:]):
            yc, r = sp.parallel_circle(max(e_lo, 0.0), self.el0, cy, k)
            pts = sp.disk_rect_polygon(cx, yc, r, w, h)
            if pts:
                color = hex_rgb(sky_rgb((e_lo + e_hi) / 2.0))
                self.create_polygon(pts, fill=color, outline=color)

    def _draw_milky_way(self) -> None:
        if not self.mw:
            return
        sizes = [len(r) for r, _c in self.mw]
        xy, front = self._project(np.concatenate([r for r, _c in self.mw]))
        w, h = self._view[3], self._view[4]
        forward = self._M[2]
        start = 0
        for n, (ring, color) in zip(sizes, self.mw):
            pxy, pf = xy[start:start + n], front[start:start + n]
            start += n
            if not pf.any():
                continue
            if not pf.all():
                # Part of the patch is behind the view: clip it to the cull
                # cap (its edge lies well outside the screen).
                clipped = clip_ring(ring, forward, self._zcut + 1e-9)
                if clipped is None:
                    continue
                pxy, _ = self._project(clipped)
            if (pxy[:, 0].max() < 0 or pxy[:, 0].min() > w
                    or pxy[:, 1].max() < 0 or pxy[:, 1].min() > h):
                continue
            self.create_polygon(pxy.ravel().tolist(), fill=color, outline="", stipple=MW_STIPPLE)

    def _draw_polylines(self, enu, begin, color, width, dash=None) -> None:
        if not len(enu):
            return
        xy, front = self._project(enu)
        on = self._onscreen(xy, margin=self._view[4])
        # A run breaks at a new polyline and wherever a point is culled.
        breaks = begin | ~front | np.r_[True, ~front[:-1]]
        run_id = np.cumsum(breaks)
        for rid in np.unique(run_id[front]):
            idx = np.flatnonzero((run_id == rid) & front)
            if len(idx) < 2 or not on[idx].any():
                continue
            kw = {"fill": color, "width": width}
            if dash:
                kw["dash"] = dash
            self.create_line(xy[idx].ravel().tolist(), **kw)
    def _draw_horizon(self) -> None:
        az = np.arange(0.0, 360.0 + 1e-9, 1.0)
        ring = sp.azel_to_vec(az, 0.0)
        begin = np.zeros(len(ring), dtype=bool)
        begin[0] = True
        self._draw_polylines(ring, begin, HORIZON_LINE, max(1, round(1.5 * self._px)))
        ticks = np.arange(0.0, 360.0, 15.0)
        p0, f0 = self._project(sp.azel_to_vec(ticks, 0.0))
        p1, f1 = self._project(sp.azel_to_vec(ticks, -0.8))
        on = self._onscreen(p0)
        for i in np.flatnonzero(f0 & f1 & on):
            x0, y0 = p0[i]
            dx, dy = p1[i] - p0[i]
            norm = math.hypot(dx, dy) or 1.0
            dx, dy = dx / norm, dy / norm
            a = int(ticks[i])
            big = a in CARDINALS
            length = (9 if a % 90 == 0 else 6 if big else 4) * self._px
            self.create_line(x0, y0, x0 + dx * length, y0 + dy * length, fill=HORIZON_LINE,
                             width=max(1, round(self._px)))
            text = CARDINALS.get(a, f"{a}°")
            off = length + 12 * self._px
            if a % 90 == 0:
                self.create_text(x0 + dx * off, y0 + dy * off, text=text, fill="#e3ecf7",
                                 font=self._fonts["cardinal"])
            elif big or self.fov <= 60:
                self.create_text(x0 + dx * off, y0 + dy * off, text=text, fill=theme.MUTED,
                                 font=self._fonts["small"])

    def _mag_limit(self) -> float:
        return float(np.clip(6.6 - 1.6 * math.log2(self.fov / 10.0), 3.6, 6.5))

    def _draw_stars(self, *, glyphs: bool = True) -> None:
        c = self.cat
        n = int(np.searchsorted(c.star_mag, self._mag_limit(), side="right"))
        enu = self.star_enu[:n]
        xy, front = self._project(enu)
        vis = np.flatnonzero(front & (enu[:, 2] > 0.0) & self._onscreen(xy, 8.0))
        if not len(vis):
            self._star_hits = (np.zeros((0, 2)), vis)
            return
        mag = c.star_mag[vis]
        zoom = min(1.6, max(0.75, (60.0 / self.fov) ** 0.35))
        radius = np.clip((3.4 - 0.55 * mag) * zoom, 0.55, 6.5) * self._px
        el = np.degrees(np.arcsin(np.clip(enu[vis, 2], -1.0, 1.0)))
        bg = sky_rgb(el)
        # Faint stars fade into the sky instead of popping in.
        strength = np.clip((self._mag_limit() + 0.6 - mag) / 2.2, 0.25, 1.0)[:, None]
        core = bg + (c.star_rgb[vis] - bg) * strength
        x, y = xy[vis, 0], xy[vis, 1]
        bright = np.flatnonzero(mag < 2.2)
        if glyphs:
            for j in bright:            # halos first, so they never cover cores
                for scale, mix in ((3.4, 0.10), (2.1, 0.22)):
                    rh = radius[j] * scale
                    col = hex_rgb(bg[j] + (c.star_rgb[vis[j]] - bg[j]) * mix)
                    self.create_oval(x[j] - rh, y[j] - rh, x[j] + rh, y[j] + rh, fill=col, outline="")
            for j in range(len(vis)):
                r = radius[j]
                self.create_oval(x[j] - r, y[j] - r, x[j] + r, y[j] + r, fill=hex_rgb(core[j]), outline="")
        label_mag = 1.8 if self.fov > 90 else 2.6 if self.fov > 40 else 3.6
        font = self._fonts["star"]
        line_h = font.metrics("linespace")
        for j in np.flatnonzero(mag <= label_mag) if self.show_names else ():
            name = c.star_label[vis[j]] or (c.star_name[vis[j]] if self.fov <= 40 else "")
            if name:
                tx = x[j] + radius[j] + 4 * self._px
                self._place_label(tx, y[j], name, font, line_h, "#cfdcec", anchor="w")
        self._star_hits = (np.stack([x, y], axis=1), vis)

    def _place_label(self, x, y, text, font, line_h, color, anchor="w") -> bool:
        width = font.measure(text)
        if anchor == "w":
            box = (x, y - line_h / 2, x + width, y + line_h / 2)
        else:
            box = (x - width / 2, y - line_h / 2, x + width / 2, y + line_h / 2)
        for b in self._labels:
            if box[0] < b[2] and box[2] > b[0] and box[1] < b[3] and box[3] > b[1]:
                return False
        self._labels.append(box)
        self.create_text(x, y, text=text, fill=color, font=font, anchor=anchor)
        return True

    def _draw_constellation_names(self, max_fov: float = 130.0):
        hits = []
        if not self.show_names or not 25.0 <= self.fov <= max_fov:
            return hits
        xy, front = self._project(self.con_enu)
        font = self._fonts["con"]
        line_h = font.metrics("linespace")
        for i in np.flatnonzero(front & (self.con_enu[:, 2] > 0.02) & self._onscreen(xy, -20.0)):
            if self._place_label(xy[i, 0], xy[i, 1], self.cat.con_name[i], font, line_h, "#96b6d5",
                                 anchor="center"):
                hits.append((self._labels[-1], int(i)))
        return hits

    def _point(self, enu):
        xy, front = self._project(np.asarray(enu, dtype=np.float64)[None, :])
        return (float(xy[0, 0]), float(xy[0, 1])) if front[0] else None

    def _draw_sun_and_gc(self) -> None:
        if self.sun_enu[2] > 0.0:
            p = self._point(self.sun_enu)
            if p:
                r = 7 * self._px
                self.create_oval(p[0] - 2.2 * r, p[1] - 2.2 * r, p[0] + 2.2 * r, p[1] + 2.2 * r,
                                 fill="#4a4426", outline="")
                self.create_oval(p[0] - r, p[1] - r, p[0] + r, p[1] + r, fill=SUN_COLOR, outline="")
                self.create_text(p[0], p[1] - 2.6 * r, text="太阳", fill=SUN_COLOR,
                                 font=self._fonts["star"], anchor="s")
        if self.gc_enu[2] > 0.0:
            p = self._point(self.gc_enu)
            if p:
                r = 6 * self._px
                self.create_polygon(p[0], p[1] - r, p[0] + r, p[1], p[0], p[1] + r, p[0] - r, p[1],
                                    fill="", outline="#ffb454", width=max(1, round(1.5 * self._px)))
                self.create_text(p[0] + r + 3 * self._px, p[1], text="银心", fill="#ffb454",
                                 font=self._fonts["star"], anchor="w")
    def _selection_enu(self):
        sel = self.selection
        if sel is None:
            return None
        return self.H @ sp.radec_to_vec(sel["ra"], sel["dec"])

    def _pointing_label(self, p, text, color, side):
        """Prefer opposite sides for the target and antenna, even near an edge."""
        font = self._fonts["star"]
        width, height = self._view[3:]
        line = font.metrics("linespace") + 4
        pad = 5 * self._px
        while len(text) > 3 and font.measure(text) > width - 2 * pad:
            text = text[:-3] + "…"
        half = font.measure(text) / 2
        x = max(pad + half, min(width - pad - half, p[0]))
        # These two readouts take priority over catalog labels. Lay down a
        # dark backing, and avoid the other readout and the corner legends.
        reserved = self._overlay_boxes()
        if side > 0 and getattr(self, "_target_box", None):
            reserved.append(self._target_box)
        for sign in (side, -side):
            for step in range(4):
                y = p[1] + sign * (24 * self._px + line / 2 + step * (line + pad))
                box = (x-half-3, y-line/2, x+half+3, y+line/2)
                if box[1] < pad or box[3] > height - pad:
                    continue
                if any(box[0]<b[2] and box[2]>b[0] and box[1]<b[3]+pad
                       and box[3]>b[1]-pad for b in reserved):
                    continue
                if side < 0:
                    self._target_box = box
                self.create_rectangle(*box, fill=theme.BG, outline="")
                self.create_text(x, y, text=text, fill=color, font=font)
                return

    def _draw_selection(self) -> None:
        self._target_box = None
        enu = self._selection_enu()
        if enu is None:
            return
        p = self._point(enu)
        _cx, _cy, _k, w, h = self._view
        if p and 0 <= p[0] <= w and 0 <= p[1] <= h:
            r = 13 * self._px
            self.create_oval(p[0] - r, p[1] - r, p[0] + r, p[1] + r, outline=SELECT_COLOR,
                             width=max(1, round(1.6 * self._px)))
            az, el = sp.vec_to_azel(enu)
            text = f"{self.selection['name']}  Az {az:.1f}° El {el:.1f}°"
            self._pointing_label(p, text, SELECT_COLOR, -1)
        else:
            self._edge_arrow(enu, SELECT_COLOR, self.selection["name"])

    def _draw_antenna(self) -> None:
        if self.antenna_azel is None:
            return
        enu = sp.azel_to_vec(*self.antenna_azel)
        p = self._point(enu)
        _cx, _cy, _k, w, h = self._view
        if p and 0 <= p[0] <= w and 0 <= p[1] <= h:
            r, g = 16 * self._px, 6 * self._px
            lw = max(1, round(1.8 * self._px))
            self.create_oval(p[0] - r, p[1] - r, p[0] + r, p[1] + r, outline=ANTENNA_COLOR, width=lw)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                self.create_line(p[0] + dx * (r - g), p[1] + dy * (r - g), p[0] + dx * (r + g),
                                 p[1] + dy * (r + g), fill=ANTENNA_COLOR, width=lw)
            az, el = self.antenna_azel
            self._pointing_label(p, f"天线  Az {az:.1f}° El {el:.1f}°", ANTENNA_COLOR, 1)
        else:
            self._edge_arrow(enu, ANTENNA_COLOR, "天线")

    def _edge_arrow(self, enu, color, text) -> None:
        """Arrow at the screen edge pointing toward an off-screen direction."""
        cx, cy, _k, w, h = self._view
        cam = self._M @ np.asarray(enu, dtype=np.float64)
        dx, dy = float(cam[0]), -float(cam[1])
        if math.hypot(dx, dy) < 1e-9:
            dx, dy = 0.0, 1.0           # straight behind: point down
        m = 26 * self._px
        t = min((w / 2 - m) / abs(dx) if dx else math.inf, (h / 2 - m) / abs(dy) if dy else math.inf)
        x, y = cx + dx * t, cy + dy * t
        ang = math.atan2(dy, dx)
        s = 11 * self._px
        tip = (x + math.cos(ang) * s, y + math.sin(ang) * s)
        left = (x + math.cos(ang + 2.5) * s, y + math.sin(ang + 2.5) * s)
        right = (x + math.cos(ang - 2.5) * s, y + math.sin(ang - 2.5) * s)
        self.create_polygon(*tip, *left, *right, fill=color, outline="")
        # Text sits on the inner side of the arrow, anchored so it never covers it.
        ux, uy = math.cos(ang), math.sin(ang)
        if abs(ux) >= abs(uy):
            anchor = "e" if ux > 0 else "w"
        else:
            anchor = "s" if uy > 0 else "n"
        self.create_text(x - ux * s * 1.3, y - uy * s * 1.3, text=text, anchor=anchor,
                         fill=color, font=self._fonts["small"])

    def _overlay_texts(self):
        pad = 10 * self._px
        info = (f"视野 Az {self.az0:6.1f}°  El {self.el0:5.1f}°  视场 {self.fov:5.1f}°"
                f"   本地 {self.time_label}")
        hint = "拖动：旋转天空   滚轮：缩放   单击：选择   双击：居中   右键：菜单"
        return ((pad, pad, "nw", info, "info", theme.TEXT),
                (pad, self._view[4] - pad, "sw", hint, "small", theme.MUTED))

    def _overlay_boxes(self) -> list:
        """Screen boxes of the overlay text, kept free of sky labels."""
        boxes = []
        for x, y, anchor, text, font, _color in self._overlay_texts():
            f = self._fonts[font]
            wd, ht = f.measure(text), f.metrics("linespace")
            x0 = x - wd if anchor.endswith("e") else x
            y0 = y if anchor.startswith("n") else y - ht
            boxes.append((x0 - 4, y0 - 4, x0 + wd + 4, y0 + ht + 4))
        return boxes

    def _draw_overlay(self) -> None:
        for x, y, anchor, text, font, color in self._overlay_texts():
            self.create_text(x, y, anchor=anchor, fill=color, font=self._fonts[font], text=text)

    # ---------- interaction ----------
    def _pointer_world(self, x: float, y: float) -> np.ndarray:
        cx, cy, k, _w, _h = self._view
        return self._M.T @ sp.screen_to_camera(x, y, cx, cy, k)

    def _on_press(self, event) -> None:
        self.focus_set()
        if self._view is None:
            return
        self._press = (event.x, event.y, self._pointer_world(event.x, event.y))
        self._dragging = False

    def _on_motion(self, event) -> None:
        if self._press is None or self._view is None:
            return
        x0, y0, world = self._press
        if not self._dragging and math.hypot(event.x - x0, event.y - y0) < DRAG_THRESHOLD_PX:
            return
        if not self._dragging:
            self._dragging = True
            self.configure(cursor="fleur")
        cx, cy, k, _w, _h = self._view
        sol = sp.solve_drag(world, sp.screen_to_camera(event.x, event.y, cx, cy, k),
                            self.el0, EL_MIN, EL_MAX)
        if sol is not None:
            self.az0, self.el0 = sol[0], sol[1]
            self.request_redraw()

    def _on_release(self, event) -> None:
        was_drag = self._dragging
        skip = self._skip_release_select
        self._press = None
        self._dragging = False
        self._skip_release_select = False
        self.configure(cursor="")
        if not was_drag and not skip and self._view is not None:
            self._select_at(event.x, event.y)

    def _on_double(self, event) -> None:
        if self._view is None:
            return
        self.az0, self.el0 = sp.vec_to_azel(self._pointer_world(event.x, event.y))
        self.el0 = min(EL_MAX, max(EL_MIN, self.el0))
        self.request_redraw()
        # Tk sends the second press of a double click only here; keep it a
        # press so the user can drag straight away.
        if getattr(event, "num", None) == 1 and self._set_view():
            self._skip_release_select = True
            self._press = (event.x, event.y, self._pointer_world(event.x, event.y))

    def _on_wheel(self, event) -> None:
        if self._view is None:
            return
        if not event.delta:
            return
        world = self._pointer_world(event.x, event.y)
        factor = 0.87 ** (event.delta / 120.0)
        new_fov = min(FOV_MAX, max(FOV_MIN, self.fov * factor))
        if new_fov == self.fov:
            return
        self.fov = new_fov
        # Keep the sky point under the pointer fixed while zooming.
        _cx, _cy, _k, _w, h = self._view
        k = sp.stereo_scale(new_fov, h)
        sol = sp.solve_drag(world, sp.screen_to_camera(event.x, event.y, self._view[0], self._view[1], k),
                            self.el0, EL_MIN, EL_MAX)
        if sol is not None:
            self.az0, self.el0 = sol[0], sol[1]
        self.request_redraw()

    def _key_pan(self, daz: int, del_: int, dfov: int) -> None:
        step = self.fov / 12.0
        self.az0 = (self.az0 + daz * step) % 360.0
        self.el0 = min(EL_MAX, max(EL_MIN, self.el0 + del_ * step))
        if dfov:
            self.fov = min(FOV_MAX, max(FOV_MIN, self.fov * (0.87 if dfov < 0 else 1 / 0.87)))
        self.request_redraw()

    def pick(self, x: float, y: float) -> dict:
        """Object under a screen point: a star if one is close, else the sky."""
        if self._redraw_pending:        # view changed since the last frame
            self._redraw()
        if self._star_hits is not None and len(self._star_hits[1]):
            xy, idx = self._star_hits
            d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
            near = np.flatnonzero(d <= PICK_RADIUS_PX * self._px)
            if len(near):
                # Prefer brighter stars when several are near the pointer.
                score = d[near] + 2.0 * self._px * self.cat.star_mag[idx[near]]
                i = int(idx[near[int(np.argmin(score))]])
                c = self.cat
                name = c.star_label[i] or c.star_name[i] or f"恒星 {c.star_mag[i]:.1f}等"
                ra, dec = self.catalog_radec(float(c.star_ra[i]), float(c.star_dec[i]))
                return {"kind": "star", "name": name, "ra": ra, "dec": dec, "mag": float(c.star_mag[i])}
        for kind, enu, name, radec in (("sun", self.sun_enu, "太阳", self.sun_radec),
                                       ("gc", self.gc_enu, "银心", self.gc_radec)):
            p = self._point(enu) if enu[2] > 0 else None
            if p and math.hypot(p[0] - x, p[1] - y) <= PICK_RADIUS_PX * self._px:
                return {"kind": kind, "name": name, "ra": float(radec[0]), "dec": float(radec[1])}
        world = self._pointer_world(x, y)
        ra, dec = sp.vec_to_radec(self.H.T @ world)
        return {"kind": "point", "name": "天区", "ra": ra, "dec": dec}

    def _select_at(self, x: float, y: float) -> None:
        target = self.pick(x, y)
        if target is None:
            return
        self.set_selection(target)
        if self.on_select is not None:
            self.on_select(self.selection)

    def _on_menu(self, event) -> None:
        if self._view is None:
            return
        target = self.pick(event.x, event.y)
        if target is None:
            return
        menu = self._menu
        menu.delete(0, "end")
        menu.add_command(label=f"选择 {target['name']}", command=lambda: (
            self.set_selection(target), self.on_select and self.on_select(target)))
        menu.add_command(label="视野居中到这里", command=lambda: self._on_double(event))
        if self.on_goto is not None:
            menu.add_command(label="云台转向这里", command=lambda: self.on_goto(target))
        menu.add_separator()
        menu.add_command(label="复位视野", command=self.reset_view)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    # ---------- public ----------
    def reset_view(self) -> None:
        self.set_view(180.0, 30.0, FOV_DEFAULT)

    def set_view(self, az: float, el: float, fov: float | None = None) -> None:
        self.az0 = az % 360.0
        self.el0 = min(EL_MAX, max(EL_MIN, el))
        if fov is not None:
            self.fov = min(FOV_MAX, max(FOV_MIN, fov))
        self.request_redraw()

    def center_on_radec(self, ra: float, dec: float) -> None:
        az, el = sp.vec_to_azel(self.H @ sp.radec_to_vec(ra, dec))
        self.set_view(az, el)

    def set_antenna(self, azel) -> None:
        if azel != self.antenna_azel:
            self.antenna_azel = azel
            self.refresh_dynamic()

    def set_selection(self, sel) -> None:
        self.selection = sel
        self.request_redraw()

    def refresh_time(self) -> None:
        """Recompute after a site change (and the sidereal tick)."""
        self._update_time()
        self.request_redraw()
