"""Native Tk live layer over a Matplotlib figure (plot_tklive)."""

import time
import tkinter as tk
import unittest

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from plot_blit import BlitManager
from plot_tklive import LiveLabel, LiveLayer, LiveLine, LiveMarker, LiveWaterfall
from plot_waterfall import WaterfallArtist


class LiveLayerTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        self.root.geometry("800x600+0+0")
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.ax = self.fig.add_axes((0.1, 0.55, 0.85, 0.4))
        self.ax_wf = self.fig.add_axes((0.1, 0.1, 0.85, 0.4))
        self.ax.set_xlim(0.0, 10.0)
        self.ax.set_ylim(-1.0, 1.0)
        self.layer = LiveLayer(self.canvas)
        self.widget = self.canvas.get_tk_widget()
        self._pump()
        self.canvas.draw()

    def tearDown(self):
        self.root.destroy()

    def _pump(self, seconds=0.2):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.root.update()
            time.sleep(0.01)

    def _tk_box(self, ax):
        b = ax.bbox
        h = self.fig.bbox.height
        return b.x0, h - b.y1, b.x1, h - b.y0

    def test_line_is_clipped_to_the_axes(self):
        line = LiveLine(self.layer, self.ax, color="#52d3ff")
        x = np.linspace(-5.0, 15.0, 401)
        line.set_data(x, 3.0 * np.sin(x))          # also leaves the y limits
        coords = np.array(self.widget.coords(line._item)).reshape(-1, 2)
        x0, y0, x1, y1 = self._tk_box(self.ax)
        self.assertTrue((coords[:, 0] >= x0 - 1e-6).all() and (coords[:, 0] <= x1 + 1e-6).all())
        self.assertTrue((coords[:, 1] >= y0 - 1e-6).all() and (coords[:, 1] <= y1 + 1e-6).all())
        # Only the visible range (plus one neighbour per side) is sent to Tk.
        self.assertLess(len(coords), 220)
        np.testing.assert_array_equal(line.get_xdata(), x)

    def test_items_follow_a_zoom(self):
        line = LiveLine(self.layer, self.ax, color="#52d3ff")
        line.set_data([4.0, 6.0], [0.0, 0.0])
        before = self.widget.coords(line._item)[0]
        self.ax.set_xlim(3.0, 7.0)
        self.canvas.draw()                          # draw_event re-projects
        after = self.widget.coords(line._item)[0]
        self.assertLess(after, before)
        # The live items stay above the figure image.
        stack = self.widget.find_all()
        self.assertGreater(stack.index(line._item), stack.index(self.canvas._tkcanvas_image_region))

    def test_marker_and_label(self):
        marker = LiveMarker(self.layer, self.ax, color="#ff6262")
        label = LiveLabel(self.layer, self.ax, 0.99, 0.96, color="#62e391", fill="#141b23",
                          outline="#283543", family="Consolas", ha="right")
        marker.set_data([5.0], [0.0])
        marker.set_visible(True)
        self.assertEqual(self.widget.itemcget(marker._item, "state"), "normal")
        marker.set_data([50.0], [0.0])              # outside the axes
        self.assertEqual(self.widget.itemcget(marker._item, "state"), "hidden")
        label.set_text("C2: 1420.405 MHz")
        label.set_visible(True)
        x0, y0, x1, y1 = self.widget.bbox(label._item)
        bx0, by0, bx1, by1 = self.widget.coords(label._box)
        self.assertTrue(bx0 < x0 and bx1 > x1 and by0 < y0 and by1 > y1)
        label.set_visible(False)
        self.assertEqual(self.widget.itemcget(label._item, "state"), "hidden")

    def test_waterfall_rebuilds_only_on_change(self):
        data = np.full((20, 64), np.nan, dtype=np.float32)
        art = WaterfallArtist(self.ax_wf, data, cmap="inferno", clim=(-80.0, -20.0),
                              extent=(0.0, 10.0, 0, 20))
        self.ax_wf.set_xlim(0.0, 10.0)
        self.ax_wf.set_ylim(0, 20)
        wf = LiveWaterfall(self.layer, self.ax_wf, art)
        calls = []
        original = art.screen_image
        art.screen_image = lambda *a: calls.append(1) or original(*a)
        wf.redraw()
        wf.redraw()
        self.assertEqual(len(calls), 1)
        art.push_row(np.full(64, -50.0, dtype=np.float32))
        wf.redraw()
        self.assertEqual(len(calls), 2)
        x0, y0, x1, y1 = self._tk_box(self.ax_wf)
        self.assertEqual(int(self.widget.cget("width")) > 0, True)
        self.assertEqual(tuple(round(v) for v in self.widget.coords(wf._item)), (round(x0), round(y0)))
        self.assertEqual(int(wf._photo.cget("width")), round(x1 - x0))

    def test_blit_manager_ready_with_hidden_axes(self):
        (iq,) = self.ax_wf.plot([0, 1], [0, 1])
        self.ax_wf.set_visible(False)
        blit = BlitManager(self.canvas, {self.ax_wf: (iq,)})
        self.canvas.draw()
        self.assertTrue(blit.ready)                 # no full draw on every update
        draws = blit.full_draws
        blit.update([self.ax_wf])
        self.assertEqual(blit.full_draws, draws)


if __name__ == "__main__":
    unittest.main()
