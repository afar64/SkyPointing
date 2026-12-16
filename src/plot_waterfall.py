"""Fast waterfall artist for a Matplotlib axes.

``AxesImage`` resamples, normalizes and colour-maps the whole image at
screen resolution on every draw, which costs ~20 ms per frame on a 4K
display.  This artist colours the dB array once through a 256-entry lookup
table and then picks rows/columns by nearest-neighbour indexing straight
into screen pixels.  The interface mirrors the parts of AxesImage the
spectrum window uses (set_data, set_extent, get_extent, set_clim).
"""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import Colormap
from matplotlib.artist import Artist


class WaterfallArtist(Artist):
    def __init__(self, ax, data: np.ndarray, *, cmap: str | Colormap, clim: tuple[float, float],
                 extent: tuple[float, float, float, float]) -> None:
        super().__init__()
        self.axes = ax
        self.set_figure(ax.figure)
        self.set_clip_on(True)
        palette = colormaps[cmap] if isinstance(cmap, str) else cmap
        self._lut = (palette(np.linspace(0.0, 1.0, 256)) * 255).astype(np.uint8)
        self._clim = (float(clim[0]), float(clim[1]))
        self._extent = tuple(float(v) for v in extent)
        self._data = np.asarray(data, dtype=np.float32)
        self._rgba: np.ndarray | None = None
        # Bumped on every change, so a Tk view can tell when to rebuild.
        self.version = 0
        ax.add_artist(self)

    # -- AxesImage-compatible API --------------------------------------
    def set_data(self, data: np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self._rgba = None
        self.stale = True
        self.version += 1

    def push_row(self, row: np.ndarray) -> None:
        """Scroll the image up one row and append ``row`` at the bottom edge
        of the data (the newest line), recolouring only that row."""
        row = np.asarray(row, dtype=np.float32)
        if self._data.ndim != 2 or row.shape != self._data.shape[1:]:
            raise ValueError("row width does not match the waterfall")
        self._data[:-1] = self._data[1:]
        self._data[-1] = row
        if self._rgba is not None:
            self._rgba[:-1] = self._rgba[1:]
            self._rgba[-1] = self._colorize_rows(row[None, :])[0]
        self.stale = True
        self.version += 1

    def get_extent(self) -> tuple[float, float, float, float]:
        return self._extent

    def set_extent(self, extent) -> None:
        self._extent = tuple(float(v) for v in extent)
        self.stale = True
        self.version += 1

    def set_clim(self, vmin: float, vmax: float) -> None:
        self._clim = (float(vmin), float(vmax))
        self._rgba = None
        self.stale = True
        self.version += 1

    def get_clim(self) -> tuple[float, float]:
        return self._clim

    # -- rendering -----------------------------------------------------
    def _colorize_rows(self, data: np.ndarray) -> np.ndarray:
        lo, hi = self._clim
        scale = 255.0 / max(hi - lo, 1e-9)
        finite = np.isfinite(data)
        index = np.clip((np.where(finite, data, lo) - lo) * scale, 0, 255).astype(np.uint8)
        rgba = self._lut[index]
        rgba[~finite, 3] = 0
        return rgba

    def _colorize(self) -> np.ndarray:
        if self._rgba is None:
            self._rgba = self._colorize_rows(self._data)
        return self._rgba

    def screen_image(self, width: int, height: int, xlim, ylim) -> np.ndarray:
        """(height, width, 4) uint8 image of the data seen through axes
        limits ``xlim``/``ylim``; row 0 is the bottom edge (origin="lower")."""
        rgba = self._colorize()
        rows, cols = rgba.shape[:2]
        f_lo, f_hi, r_lo, r_hi = self._extent
        x_lo, x_hi = xlim
        y_lo, y_hi = ylim
        # Data column under the centre of each screen column.
        px_freq = x_lo + (np.arange(width) + 0.5) * ((x_hi - x_lo) / width)
        span = f_hi - f_lo
        if span == 0:
            return np.zeros((height, width, 4), dtype=np.uint8)
        col = np.floor((px_freq - f_lo) / span * cols).astype(np.int64)
        col_ok = (col >= 0) & (col < cols)
        np.clip(col, 0, cols - 1, out=col)
        px_row = y_lo + (np.arange(height) + 0.5) * ((y_hi - y_lo) / height)
        row = np.floor((px_row - r_lo) / max(r_hi - r_lo, 1e-12) * rows).astype(np.int64)
        row_ok = (row >= 0) & (row < rows)
        np.clip(row, 0, rows - 1, out=row)
        # Pick columns on the small (rows x cols) array first, then rows; one
        # combined fancy-index gather into screen size costs ~16 ms at 4K.
        packed = rgba.view(np.uint32).reshape(rows, cols)
        image = np.take(np.take(packed, col, axis=1), row, axis=0)
        image = image.view(np.uint8).reshape(height, width, 4)
        if not (col_ok.all() and row_ok.all()):
            image[~row_ok, :, 3] = 0
            image[:, ~col_ok, 3] = 0
        return image

    def draw(self, renderer) -> None:
        if not self.get_visible() or self._data.size == 0:
            return
        ax = self.axes
        bbox = ax.bbox
        x0, y0 = int(round(bbox.x0)), int(round(bbox.y0))
        width, height = int(round(bbox.width)), int(round(bbox.height))
        if width <= 0 or height <= 0:
            return
        # Agg's draw_image puts array row 0 at the bottom edge (y0).
        image = self.screen_image(width, height, ax.get_xlim(), ax.get_ylim())
        gc = renderer.new_gc()
        gc.set_clip_rectangle(bbox)
        renderer.draw_image(gc, x0, y0, image)
        gc.restore()
        self.stale = False
