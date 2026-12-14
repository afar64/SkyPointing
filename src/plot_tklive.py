"""Live traces drawn as native Tk canvas items over a Matplotlib figure.

On a 4K display every Matplotlib blit copies the whole axes area into the
Tk photo image: about 16 ms for the spectrum and waterfall together, plus
the Agg drawing of the trace (8 ms for 2300 points).  Here Matplotlib only
renders the static parts (axes, grid, tick labels) when the limits change,
and the live parts sit on top as canvas items:

- the spectrum trace is one ``create_line`` item whose coordinates are
  replaced each frame (~0.3 ms),
- cursor markers and readouts are small polygon/text items,
- the waterfall is a PhotoImage of exactly the axes area, rebuilt only when
  a new row arrives.

Coordinates come from the axes' own transforms, so zoom and pan keep
working through Matplotlib; ``LiveLayer`` re-projects everything on each
full draw.  Matplotlib's display y runs up, Tk's runs down.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont

import numpy as np
from matplotlib.backends import _backend_tk


class LiveLayer:
    """Owns the canvas items of one FigureCanvasTkAgg."""

    TAG = "live"

    def __init__(self, mpl_canvas) -> None:
        self.mpl_canvas = mpl_canvas
        self.widget: tk.Canvas = mpl_canvas.get_tk_widget()
        self.items: list = []
        mpl_canvas.mpl_connect("draw_event", self._on_draw)

    def add(self, item):
        self.items.append(item)
        return item

    def to_tk(self, x, y):
        """Figure display coordinates -> canvas pixels."""
        height = self.mpl_canvas.figure.bbox.height
        return x, height - y

    def _on_draw(self, _event=None) -> None:
        # The axes moved or rescaled: re-project every item, and keep them
        # above the figure image (a resize recreates that image item).
        for item in self.items:
            item.redraw()
        self.widget.tag_raise(self.TAG)

    def pt_to_px(self, points: float) -> float:
        return points * self.mpl_canvas.figure.dpi / 72.0


class LiveLine:
    """Line2D look-alike: set_data/get_xdata/get_ydata, drawn clipped to the axes."""

    def __init__(self, layer: LiveLayer, ax, *, color: str, width_px: int = 1) -> None:
        # Keep it thin: on Windows the repaint of a wide polyline costs
        # several times that of a 1 px one.
        self.layer, self.ax = layer, ax
        self._x = np.empty(0)
        self._y = np.empty(0)
        self._style = dict(fill=color, width=max(1, int(width_px)), tags=(LiveLayer.TAG,))
        self._item = layer.widget.create_line(0, 0, 0, 0, state="hidden", **self._style)
        self._lines = [self._item]
        self._visible_count = 0
        layer.add(self)

    def set_data(self, x, y) -> None:
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self.redraw()

    def get_xdata(self):
        return self._x

    def get_ydata(self):
        return self._y

    def _show_segments(self, count):
        canvas = self.layer.widget
        for item in self._lines[count:self._visible_count]:
            canvas.itemconfigure(item, state="hidden")
        for item in self._lines[self._visible_count:count]:
            canvas.itemconfigure(item, state="normal")
        self._visible_count = count

    def redraw(self) -> None:
        x, y = self._x, self._y
        if x.ndim != 1 or x.shape != y.shape or x.size < 2 or not self.ax.get_visible():
            self._show_segments(0)
            return
        lo, hi = sorted(self.ax.get_xlim())
        # Use ascending frequency order without modifying the caller's arrays.
        if x[0] > x[-1]:
            x, y = x[::-1], y[::-1]
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.all():
            runs = ((0, x.size),)
        else:
            edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
            runs = edges.reshape(-1, 2)
        used = 0
        canvas = self.layer.widget
        box = self.ax.bbox
        for start, end in runs:
            if end - start < 2:
                continue
            xx, yy = x[start:end], y[start:end]
            if xx[0] > xx[-1]:
                xx, yy = xx[::-1], yy[::-1]
            if xx[-1] < lo or xx[0] > hi:
                continue
            first = max(int(np.searchsorted(xx, lo)) - 1, 0)
            last = int(np.searchsorted(xx, hi, side="right")) + 1
            pts = self.ax.transData.transform(np.column_stack((xx[first:last], yy[first:last])))
            np.clip(pts[:, 0], box.x0, box.x1, out=pts[:, 0])
            np.clip(pts[:, 1], box.y0, box.y1, out=pts[:, 1])
            tx, ty = self.layer.to_tk(pts[:, 0], pts[:, 1])
            flat = np.empty(2 * len(tx))
            flat[0::2], flat[1::2] = tx, ty
            if used == len(self._lines):
                self._lines.append(canvas.create_line(0, 0, 0, 0, state="hidden", **self._style))
            canvas.coords(self._lines[used], flat.tolist())
            used += 1
        self._show_segments(used)


class LiveMarker:
    """Downward triangle ('v' marker) at one data point."""

    def __init__(self, layer: LiveLayer, ax, *, color: str, size_pt: float = 9.0) -> None:
        self.layer, self.ax = layer, ax
        self._half = layer.pt_to_px(size_pt) / 2.0
        self._xy: tuple[float, float] | None = None
        self._visible = False
        self._item = layer.widget.create_polygon(0, 0, 0, 0, 0, 0, fill=color, outline="",
                                                 state="hidden", tags=(LiveLayer.TAG,))
        layer.add(self)

    def set_data(self, x, y) -> None:
        self._xy = (float(x[0]), float(y[0])) if len(x) else None
        self.redraw()

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        self.redraw()

    def get_visible(self) -> bool:
        return self._visible

    def redraw(self) -> None:
        widget = self.layer.widget
        if not self._visible or self._xy is None or not self.ax.get_visible():
            widget.itemconfigure(self._item, state="hidden")
            return
        px, py = self.ax.transData.transform(self._xy)
        box = self.ax.bbox
        if not (box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1):
            widget.itemconfigure(self._item, state="hidden")
            return
        x, y = self.layer.to_tk(px, py)
        h = self._half
        widget.coords(self._item, x - h, y - h, x + h, y - h, x, y + h)
        widget.itemconfigure(self._item, state="normal")


class LiveLabel:
    """Readout box at axes-fraction (x, y), anchored top-left or top-right."""

    def __init__(self, layer: LiveLayer, ax, x: float, y: float, *, color: str, fill: str,
                 outline: str, family: str, size_pt: float = 8.5, ha: str = "left") -> None:
        self.layer, self.ax = layer, ax
        self._pos = (x, y)
        self._anchor = "ne" if ha == "right" else "nw"
        self._text = ""
        self._visible = False
        px = max(1, round(layer.pt_to_px(size_pt)))
        self._font = tkfont.Font(family=family, size=-px)
        self._pad = max(2, round(px * 0.35))
        widget = layer.widget
        self._box = widget.create_rectangle(0, 0, 0, 0, fill=fill, outline=outline,
                                            state="hidden", tags=(LiveLayer.TAG,))
        self._item = widget.create_text(0, 0, text="", fill=color, font=self._font, anchor=self._anchor,
                                        justify=tk.RIGHT if ha == "right" else tk.LEFT,
                                        state="hidden", tags=(LiveLayer.TAG,))
        layer.add(self)

    def set_text(self, text: str) -> None:
        if text != self._text:
            self._text = text
            self.layer.widget.itemconfigure(self._item, text=text)
            if self._visible:
                self.redraw()

    def get_text(self) -> str:
        return self._text

    def set_visible(self, visible: bool) -> None:
        if bool(visible) != self._visible:
            self._visible = bool(visible)
            self.redraw()

    def get_visible(self) -> bool:
        return self._visible

    def redraw(self) -> None:
        widget = self.layer.widget
        if not self._visible or not self._text or not self.ax.get_visible():
            widget.itemconfigure(self._box, state="hidden")
            widget.itemconfigure(self._item, state="hidden")
            return
        px, py = self.ax.transAxes.transform(self._pos)
        x, y = self.layer.to_tk(px, py)
        widget.coords(self._item, x, y + self._pad)
        widget.itemconfigure(self._item, state="normal")
        x0, y0, x1, y1 = widget.bbox(self._item)
        p = self._pad
        widget.coords(self._box, x0 - p, y0 - p, x1 + p, y1 + p)
        widget.itemconfigure(self._box, state="normal")
        widget.tag_raise(self._item, self._box)


class LiveWaterfall:
    """Shows a WaterfallArtist's data as a PhotoImage covering the axes.

    The artist stays the data/colour model (push_row, set_clim, ...) but is
    not drawn by Matplotlib.  ``redraw`` rebuilds the image only when the
    data, the limits or the axes size changed."""

    def __init__(self, layer: LiveLayer, ax, artist) -> None:
        self.layer, self.ax, self.artist = layer, ax, artist
        artist.set_visible(False)
        self._photo = tk.PhotoImage(master=layer.widget, width=1, height=1)
        self._item = layer.widget.create_image(0, 0, image=self._photo, anchor="nw",
                                               state="hidden", tags=(LiveLayer.TAG,))
        self._key = None
        layer.add(self)

    def redraw(self) -> None:
        widget = self.layer.widget
        box = self.ax.bbox
        width, height = int(round(box.width)), int(round(box.height))
        if width <= 0 or height <= 0 or not self.ax.get_visible() or self.artist._data.size == 0:
            widget.itemconfigure(self._item, state="hidden")
            self._key = None
            return
        key = (width, height, tuple(self.ax.get_xlim()), tuple(self.ax.get_ylim()), self.artist.version)
        x, y = self.layer.to_tk(box.x0, box.y1)
        widget.coords(self._item, round(x), round(y))
        if key != self._key:
            image = self.artist.screen_image(width, height, self.ax.get_xlim(), self.ax.get_ylim())
            if (int(self._photo.cget("width")), int(self._photo.cget("height"))) != (width, height):
                self._photo.configure(width=width, height=height)
            # Tk rows run top-down; screen_image's row 0 is the bottom.
            # SET replaces pixels, so transparent (no data yet) areas show
            # the axes background underneath.
            _put_rgba(self._photo, np.ascontiguousarray(image[::-1]))
            self._key = key
        widget.itemconfigure(self._item, state="normal")


def _put_rgba(photo: tk.PhotoImage, rgba: np.ndarray) -> None:
    """Copy an (h, w, 4) uint8 array into ``photo`` (Matplotlib's C blit)."""
    _backend_tk.blit(photo, rgba, (0, 1, 2, 3))
