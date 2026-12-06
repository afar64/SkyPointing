"""Regression tests for the PTZ controls clipped on short / scaled displays."""

import os
import tempfile
import tkinter as tk
import unittest
from unittest import mock

import star_ptz_window as spw
import theme


class PanelLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        theme.apply(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        data = mock.patch.dict(os.environ, {
            "RTL_SDR_DATA_DIR": tempfile.mkdtemp(prefix="ptz_panel_layout_")})
        data.start()
        self.addCleanup(data.stop)
        self.win = spw.open_window(self.root)
        self.win.geometry(f"{theme.px(1000)}x{theme.px(500)}+0+0")
        self.root.update()
        self.win.chart._redraw()

    def tearDown(self):
        for callback in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.tk.call("after", "cancel", callback)
        self.win._on_close()

    def canvas(self):
        self.assertTrue(hasattr(self.win, "_panel_canvas"),
                        "the right-hand controls need a scrollable viewport")
        return self.win._panel_canvas

    def test_bottom_of_controls_can_be_reached_in_a_short_window(self):
        canvas = self.canvas()
        self.assertLessEqual(self.win.winfo_height(), theme.px(500))
        self.assertLess(canvas.yview()[1], 1.0)
        canvas.yview_moveto(1.0)
        self.root.update_idletasks()
        self.assertAlmostEqual(canvas.yview()[1], 1.0, places=3)
        content_bottom = self.win._panel_content.winfo_rooty() + self.win._panel_content.winfo_height()
        self.assertLessEqual(content_bottom, canvas.winfo_rooty() + canvas.winfo_height() + 1)

    def test_wheel_over_a_control_scrolls_the_panel_without_zooming_the_sky(self):
        canvas = self.canvas()
        before, fov = canvas.canvasy(0), self.win.chart.fov
        self.win.connect_btn.event_generate("<MouseWheel>", delta=-120)
        self.root.update_idletasks()
        self.assertGreater(canvas.canvasy(0), before)
        self.assertEqual(self.win.chart.fov, fov)

    def test_wheel_over_the_sky_keeps_its_zoom_behavior(self):
        canvas = self.canvas()
        before, fov = canvas.canvasy(0), self.win.chart.fov
        self.win.chart.event_generate("<MouseWheel>", x=200, y=200, delta=120)
        self.root.update()
        self.assertLess(self.win.chart.fov, fov)
        self.assertEqual(canvas.canvasy(0), before)

    def test_long_log_expands_the_scroll_region(self):
        canvas = self.canvas()
        before = canvas.bbox("all")[3]
        self.win.log_var.set("\n".join(["log line"] * 80))
        self.root.update_idletasks()
        self.assertGreater(canvas.bbox("all")[3], before)

    def test_keyboard_focus_reveals_a_control_below_the_fold(self):
        canvas = self.canvas()
        self.win.survey_btn.focus_force()
        self.root.update()
        top, bottom = canvas.winfo_rooty(), canvas.winfo_rooty() + canvas.winfo_height()
        self.assertGreaterEqual(self.win.survey_btn.winfo_rooty(), top)
        self.assertLessEqual(self.win.survey_btn.winfo_rooty() + self.win.survey_btn.winfo_height(), bottom)

    def test_stop_stays_visible_when_scrolled_to_the_bottom(self):
        canvas = self.canvas()
        before = self.win.stop_btn.winfo_rooty()
        canvas.yview_moveto(1.0)
        self.root.update_idletasks()
        self.assertEqual(self.win.stop_btn.winfo_rooty(), before)
        self.assertLessEqual(before + self.win.stop_btn.winfo_height(),
                             self.win.winfo_rooty() + self.win.winfo_height())

    def test_wheel_over_transport_does_not_change_the_connection_setting(self):
        canvas = self.canvas()
        before, transport = canvas.canvasy(0), self.win.transport_var.get()
        self.win.transport_combo.event_generate("<MouseWheel>", delta=-120)
        self.root.update_idletasks()
        self.assertGreater(canvas.canvasy(0), before)
        self.assertEqual(self.win.transport_var.get(), transport)


if __name__ == "__main__":
    unittest.main()
