import unittest

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from plot_waterfall import WaterfallArtist


def _artist(data):
    fig = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0, data.shape[0])
    art = WaterfallArtist(ax, data, cmap="inferno", clim=(-100.0, 0.0),
                          extent=(0.0, 1.0, 0, data.shape[0]))
    return art


class WaterfallArtistTests(unittest.TestCase):
    def test_push_row_scrolls_data_and_matches_full_recolour(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.uniform(-90, -10, (8, 16)).astype(np.float32)
        art = _artist(data.copy())
        art._colorize()  # populate the colour cache
        new_row = rng.uniform(-90, -10, 16).astype(np.float32)
        art.push_row(new_row)

        expected = np.vstack([data[1:], new_row[None, :]])
        np.testing.assert_array_equal(art._data, expected)
        incremental = art._rgba.copy()
        art._rgba = None
        np.testing.assert_array_equal(incremental, art._colorize())

    def test_push_row_rejects_wrong_width(self) -> None:
        art = _artist(np.zeros((4, 10), dtype=np.float32))
        with self.assertRaises(ValueError):
            art.push_row(np.zeros(9, dtype=np.float32))

    def test_nan_rows_are_transparent(self) -> None:
        data = np.full((4, 6), np.nan, dtype=np.float32)
        data[-1] = -50.0
        art = _artist(data)
        rgba = art._colorize()
        self.assertTrue(np.all(rgba[:-1, :, 3] == 0))
        self.assertTrue(np.all(rgba[-1, :, 3] == 255))

    def test_draw_renders_without_error(self) -> None:
        art = _artist(np.linspace(-90, -10, 40, dtype=np.float32).reshape(5, 8))
        art.figure.canvas.draw()
        self.assertFalse(art.stale)


if __name__ == "__main__":
    unittest.main()
