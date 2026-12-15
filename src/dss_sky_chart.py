"""Offline DSS optical sky projected onto the App's horizontal chart."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk

import sky_chart as sc
import sky_projection as sp
import theme
from telescope_coordinates import j2000_to_date_matrix

SKY_OUTSIDE = "#080c12"
GRID = "#35485b"
PHOTO_MAX_SIDE = 840


def project_texture(texture: np.ndarray, view, camera, catalog_horizon,
                    max_side: int = PHOTO_MAX_SIDE) -> Image.Image:
    """Sample the J2000 photograph along the same rays used for picking."""
    cx, cy, k, w, h = view
    scale = min(1.0, max_side / max(w, h))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    x = (np.arange(width, dtype=np.float32)[None, :] + .5) * (w / width)
    y = (np.arange(height, dtype=np.float32)[:, None] + .5) * (h / height)
    ray = sp.screen_to_camera(x, y, cx, cy, k)
    above = (ray @ camera[:, 2].astype(np.float32)) >= 0
    eq = ray[above] @ (camera @ catalog_horizon).astype(np.float32)
    ra = np.arctan2(eq[:, 1], eq[:, 0]) % (2 * np.pi)
    dec = np.arcsin(np.clip(eq[:, 2], -1, 1))
    th, tw, _ = texture.shape
    tx = (ra * (tw / (2 * np.pi))).astype(np.intp) % tw
    ty = np.clip(((np.pi / 2 - dec) * (th / np.pi)).astype(np.intp), 0, th - 1)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = (8, 12, 18)
    rgb[above] = texture[ty, tx]
    return Image.fromarray(rgb)


class DssSkyChart(sc.SkyChart):
    full_refresh_s = 0.0

    def __init__(self, *args, texture_path: Path, **kwargs):
        self.texture = None
        self._photo = None
        self._photo_key = None
        self._constellation_hits = []
        self.all_sky = True
        try:
            with Image.open(texture_path) as image:
                if image.size != (4096, 2048):
                    raise ValueError("Invalid DSS texture dimensions")
                # Stretch faint structure gently, leaving plate colors intact.
                stretch = (8 + 247 * (np.arange(256) / 255.0) ** .83).astype(np.uint8)
                self.texture = stretch[np.asarray(image.convert("RGB"))]
        except (OSError, ValueError):
            pass
        kwargs.setdefault("background", SKY_OUTSIDE)
        super().__init__(*args, **kwargs)
        self._fonts["con"].configure(size=9, slant="roman")
        self.reset_view()

    def _catalog_to_horizon(self, horizon, at):
        return horizon @ j2000_to_date_matrix(at)

    def reset_view(self):
        # Looking outward from below the dome: north up, east left.
        self.all_sky = True
        self.az0, self.el0, self.fov = 180.0, 90.0, 180.0
        self.request_redraw()

    def set_view(self, az, el, fov=None):
        was_all_sky = self.all_sky
        self.all_sky = False
        super().set_view(az, el, sc.FOV_DEFAULT if fov is None and was_all_sky else fov)

    def _set_view(self):
        if not super()._set_view():
            return False
        if self.all_sky:
            cx, cy, _k, w, h = self._view
            radius = max(1, min(w, h) / 2 - theme.px(35))
            self._view = cx, cy, radius, w, h
            self._zcut = -.06  # include the horizon and outward cardinals
        return True

    def _draw_sky(self):
        if self.texture is None:
            super()._draw_sky()
            return
        max_side = 500 if self._dragging else PHOTO_MAX_SIDE
        key = (self._view, self.az0, self.el0, self.lat, self.lst, max_side)
        if key != self._photo_key:
            image = project_texture(self.texture, self._view, self._M, self.catalog_H, max_side)
            w, h = map(int, self._view[3:])
            if image.size != (w, h):
                image = image.resize((w, h), Image.Resampling.BILINEAR)
            self._photo = ImageTk.PhotoImage(image, master=self)
            self._photo_key = key
        self.create_image(0, 0, image=self._photo, anchor="nw")

    def _draw_milky_way(self):
        if self.texture is None:
            super()._draw_milky_way()

    def _draw_stars(self):
        super()._draw_stars(glyphs=self.texture is None)

    def _draw_constellation_names(self):
        self._constellation_hits = super()._draw_constellation_names(max_fov=180.0)

    def _place_label(self, x, y, text, font, line_h, color, anchor="w"):
        # Keep a clear annulus around the compass. Give labels breathing room
        # without increasing the clickable area of a constellation name.
        if self.all_sky:
            cx, cy, radius = self._view[:3]
            half = font.measure(text) / 2
            mid = x + half if anchor == "w" else x
            if math.hypot(abs(mid - cx) + half, abs(y - cy) + line_h / 2) > radius - 3:
                return False
            if font is self._fonts["con"]:
                color = "#94b6d1"
                gap = theme.px(19 if radius > theme.px(195) else 6)
                for left, top, right, bottom in self._labels:
                    if (x + half + gap > left and x - half - gap < right
                            and top - gap < y + line_h / 2 and bottom + gap > y - line_h / 2):
                        return False
        return super()._place_label(x, y, text, font, line_h, color, anchor)

    def _draw_horizon(self):
        if not self.all_sky:
            return super()._draw_horizon()
        cx, cy, radius = self._view[:3]
        outer = radius + theme.px(10)
        for r, color in ((radius, "#4e7690"), (outer, "#23394b")):
            self.create_oval(cx-r, cy-r, cx+r, cy+r, outline=color)
        # A screen-space compass must rotate with the actual horizon.
        step = 2 if radius > theme.px(185) else 5
        angles = np.arange(0, 360, step)
        xy, _ = self._project(sp.azel_to_vec(angles, 0.0))
        for a, (x, y) in zip(angles, xy):
            dx, dy = (x - cx) / radius, (y - cy) / radius
            length = theme.px(9 if a % 30 == 0 else 6 if a % 10 == 0 else 3)
            self.create_line(x, y, x + dx*length, y + dy*length,
                             fill="#80bad5" if a % 30 == 0 else "#385569")
            if a % 30 or (radius < theme.px(140) and a % 90):
                continue
            offset = theme.px(21)
            cardinal = a % 90 == 0
            self.create_text(x + dx*offset, y + dy*offset,
                             text=sc.CARDINALS[a] if cardinal else f"{a}°",
                             fill=theme.ACCENT if cardinal else theme.MUTED,
                             font=self._fonts["cardinal" if cardinal else "info"])

    def _draw_reference_grid(self):
        az = np.arange(361.0)
        arc = np.arange(0.0, 91.0, 2.0)
        for el in range(15, 90, 15):
            self._draw_grid_line(sp.azel_to_vec(az, el))
        for a in range(0, 360, 30 if self.all_sky else 15):
            self._draw_grid_line(sp.azel_to_vec(a, arc))
        if self.all_sky:
            for el in range(15, 90, 15):
                x, y = self._point(sp.azel_to_vec((self.az0 + 10) % 360, el))
                self._place_label(x, y, f"{el}°", self._fonts["small"], 12 * self._px,
                                  "#b8c5d3", anchor="center")

    def _draw_grid_line(self, enu):
        begin = np.zeros(len(enu), dtype=bool)
        begin[0] = True
        self._draw_polylines(enu, begin, GRID, 1, dash=(2, 4) if self.all_sky else None)

    def _overlay_texts(self):
        w, h = self._view[3:]
        pad = theme.px(14)
        view = ("全天 · 180°" if self.all_sky else
                f"Az {self.az0:.1f}°  El {self.el0:.1f}°  ·  {self.fov:.0f}°")
        survey = "DSS2 Color  ·  CDS / STScI" if self.texture is not None else "示意星图 · DSS2 资源缺失"
        return ((pad, pad, "nw", view, "star", theme.TEXT),
                (pad, h - pad, "sw", survey, "small", theme.MUTED),
                (w - pad, h - pad, "se", f"{self.time_label} 本地", "small", theme.MUTED))

    def pick(self, x, y):
        if self._redraw_pending:
            self._redraw()
        if self._view is None or self._pointer_world(x, y)[2] < -1e-9:
            return None
        for (x0, y0, x1, y1), i in self._constellation_hits:
            if x0 <= x <= x1 and y0 <= y <= y1:
                ra, dec = sp.vec_to_radec(self.H.T @ self.con_enu[i])
                return {"kind": "constellation", "name": self.cat.con_name[i], "ra": ra, "dec": dec}
        return super().pick(x, y)

    def _on_press(self, event):
        super()._on_press(event)
        self._drag_az = self.az0

    def _on_motion(self, event):
        if not self.all_sky:
            super()._on_motion(event)
        elif self._press is not None:
            x0, y0, _ = self._press
            if math.hypot(event.x - x0, event.y - y0) >= sc.DRAG_THRESHOLD_PX:
                self._dragging = True
                cx, cy = self._view[:2]
                delta = math.atan2(event.y - cy, event.x - cx) - math.atan2(y0 - cy, x0 - cx)
                self.az0 = (self._drag_az + math.degrees(delta)) % 360
                self.request_redraw()

    def _on_release(self, event):
        was_dragging = self._dragging
        super()._on_release(event)
        if was_dragging:
            self.request_redraw()

    def _on_double(self, event):
        if self.all_sky:
            if self._view is None:
                return
            ray = self._pointer_world(event.x, event.y)
            if ray[2] < 0:
                return
            self.set_view(*sp.vec_to_azel(ray))
            self._skip_release_select = True
        else:
            super()._on_double(event)

    def _on_wheel(self, event):
        if self.all_sky:
            if event.delta > 0 and self._view is not None:
                ray = self._pointer_world(event.x, event.y)
                if ray[2] >= 0:
                    self.set_view(*sp.vec_to_azel(ray), sc.FOV_MAX)
        else:
            super()._on_wheel(event)

    def _key_pan(self, daz, del_, dfov):
        if self.all_sky and del_ == dfov == 0:
            self.az0 = (self.az0 + daz * 12) % 360
            self.request_redraw()
            return
        if self.all_sky:
            if dfov > 0:
                return
            self.set_view(self.az0, sc.EL_MAX, sc.FOV_MAX)
        super()._key_pan(daz, del_, dfov)
