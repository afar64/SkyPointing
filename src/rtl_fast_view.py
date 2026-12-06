"""Lightweight SDR-style renderer helpers and optional Tk view.

The renderer follows the useful SDR++ ideas of a latest-frame model, fixed
display width, and a bounded waterfall history, while keeping this project
free of an additional plotting dependency.
"""

from __future__ import annotations

import base64
import tkinter as tk
from typing import Callable

import numpy as np


def decimate_max(values: np.ndarray, target_size: int) -> np.ndarray:
    """Reduce a one-dimensional curve to fixed columns while keeping peaks."""
    source = np.asarray(values, dtype=np.float32)
    target = max(1, int(target_size))
    if source.ndim != 1 or source.size == 0 or source.size <= target:
        return source.copy()
    edges = np.linspace(0, source.size, target + 1, dtype=np.int64)
    starts = edges[:-1]
    reduced = np.maximum.reduceat(source, starts).astype(np.float32, copy=False)
    # Keep the exact frequency-span endpoints visible for cursor/axis alignment.
    reduced[0] = source[0]
    reduced[-1] = source[-1]
    return reduced


def db_to_rgb(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map dB values to a compact SDR-like blue-purple-red-yellow palette."""
    data = np.asarray(values, dtype=np.float32)
    span = max(float(vmax) - float(vmin), 1e-6)
    t = np.clip((np.nan_to_num(data, nan=vmin) - float(vmin)) / span, 0.0, 1.0)
    stops = np.array(
        [[8, 18, 48], [35, 50, 135], [145, 35, 110], [236, 80, 35], [255, 226, 80]],
        dtype=np.float32,
    )
    position = t * (len(stops) - 1)
    left = np.floor(position).astype(np.intp)
    right = np.minimum(left + 1, len(stops) - 1)
    fraction = (position - left)[..., None]
    return np.rint(stops[left] * (1.0 - fraction) + stops[right] * fraction).astype(np.uint8)


def build_ppm(values: np.ndarray, vmin: float, vmax: float) -> bytes:
    """Build a P6 PPM image suitable for Tk PhotoImage without PIL."""
    image = np.asarray(values, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("waterfall values must be two-dimensional")
    rgb = db_to_rgb(image, vmin, vmax)
    height, width = image.shape
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    return header + np.ascontiguousarray(rgb).tobytes()


class FastSpectrumWindow:
    """Small Tk canvas view driven by a callback returning the newest FFT."""

    def __init__(
        self,
        parent: tk.Misc,
        frame_provider: Callable[[], tuple[np.ndarray, np.ndarray] | None],
        title: str = "Fast SDR Spectrum",
    ) -> None:
        self.parent = parent
        self.frame_provider = frame_provider
        self.window = tk.Toplevel(parent)
        self.window.title(title)
        self.window.geometry("900x560")
        self.window.minsize(640, 420)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(self.window, background="#101820", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.image = tk.PhotoImage(width=1, height=1)
        self.image_item = self.canvas.create_image(0, 0, anchor="nw", image=self.image)
        self.line_item = self.canvas.create_line([], [], fill="#f2f2f2", width=1.2)
        self.text_item = self.canvas.create_text(10, 10, anchor="nw", fill="#d8e7f2", font=("Segoe UI", 9))
        self.waterfall = np.full((120, 900), np.nan, dtype=np.float32)
        self.closed = False
        self._refresh()

    def close(self) -> None:
        self.closed = True
        if self.window.winfo_exists():
            self.window.destroy()

    def _refresh(self) -> None:
        if self.closed or not self.window.winfo_exists():
            return
        frame = self.frame_provider()
        if frame is not None:
            frequencies, powers = frame
            self._render(frequencies, powers)
        self.window.after(120, self._refresh)

    def _render(self, frequencies: np.ndarray, powers: np.ndarray) -> None:
        width = max(320, self.canvas.winfo_width())
        height = max(240, self.canvas.winfo_height())
        reduced = decimate_max(np.asarray(powers), width)
        if reduced.size < 2:
            return
        x = np.linspace(0.0, width - 1.0, reduced.size)
        finite = np.isfinite(reduced)
        if not np.any(finite):
            return
        lo = float(np.nanpercentile(reduced, 2))
        hi = float(np.nanpercentile(reduced, 98))
        if hi <= lo:
            hi = lo + 1.0
        y = height * 0.46 - (np.nan_to_num(reduced, nan=lo) - lo) / (hi - lo) * height * 0.40
        self.canvas.coords(self.line_item, *np.column_stack((x, y)).reshape(-1).tolist())
        self.canvas.itemconfigure(self.text_item, text=f"Spectrum  {float(frequencies[0]):.6f} .. {float(frequencies[-1]):.6f} MHz   {lo:.1f} .. {hi:.1f} dB")
        row = decimate_max(np.asarray(powers), self.waterfall.shape[1])
        if row.size != self.waterfall.shape[1]:
            row = np.interp(np.linspace(0, row.size - 1, self.waterfall.shape[1]), np.arange(row.size), row)
        self.waterfall[:-1] = self.waterfall[1:]
        self.waterfall[-1] = row
        wf_height = max(1, height // 2)
        ppm = build_ppm(self.waterfall, lo, hi)
        self.image = tk.PhotoImage(data=base64.b64encode(ppm).decode("ascii"), format="PPM")
        self.canvas.itemconfigure(self.image_item, image=self.image)
        self.canvas.coords(self.image_item, 0, height - wf_height)
