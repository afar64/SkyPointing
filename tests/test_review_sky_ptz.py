"""Regression tests for the sky chart / PTZ review findings (2026-11-06)."""

import math
import os
import queue
import tempfile
import threading
import time
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_test_"))

import numpy as np  # noqa: E402

import ptz_driver as ptd  # noqa: E402
import sky_chart  # noqa: E402
import sky_projection as sp  # noqa: E402
import star_ptz_window as spw  # noqa: E402


class ClipRingTest(unittest.TestCase):
    def test_cut_edge_follows_the_horizon(self):
        # A cap of radius 20 deg centred 10 deg above the horizon.
        az = np.linspace(0, 360, 73)[:-1]
        centre = sp.azel_to_vec(0.0, 10.0)
        east = np.cross([0.0, 0.0, 1.0], centre)
        east /= np.linalg.norm(east)
        north = np.cross(centre, east)
        r = math.radians(20.0)
        ring = (math.cos(r) * centre + math.sin(r) * (np.cos(np.radians(az))[:, None] * east
                                                      + np.sin(np.radians(az))[:, None] * north))
        out = sky_chart.clip_ring(ring, (0.0, 0.0, 1.0))
        self.assertIsNotNone(out)
        self.assertTrue((out[:, 2] >= -1e-9).all())
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-9)
        # The gap is filled along the horizon (z == 0), not by one chord:
        on_horizon = out[np.abs(out[:, 2]) < 1e-9]
        self.assertGreater(len(on_horizon), 5)
        gaps = np.degrees(np.arccos(np.clip(np.sum(on_horizon[1:] * on_horizon[:-1], axis=1), -1, 1)))
        self.assertLess(gaps.max(), 2.5)

    def test_all_in_and_all_out(self):
        ring = sp.azel_to_vec(np.array([0.0, 120.0, 240.0]), 30.0)
        self.assertIs(sky_chart.clip_ring(ring, (0.0, 0.0, 1.0)), ring)
        self.assertIsNone(sky_chart.clip_ring(ring, (0.0, 0.0, -1.0)))

    def test_view_cull_cap(self):
        ring = sp.azel_to_vec(np.linspace(0, 350, 36), 5.0)   # around the whole horizon
        forward = sp.camera_matrix(180.0, 30.0)[2]
        out = sky_chart.clip_ring(ring, forward, 0.2)
        self.assertTrue((out @ forward >= 0.2 - 1e-9).all())


class SurveyMathTest(unittest.TestCase):
    def test_survey_mean_is_power_domain_not_db_domain(self):
        self.assertAlmostEqual(
            spw._mean_power_db([0.0, 10.0]),
            10.0 * math.log10(5.5),
            places=12,
        )

    def test_site_coordinates_reject_impossible_ranges(self):
        default = {'lat': 25.0, 'lon': 110.0, 'alt': 0.0}
        result = spw.sanitize_cfg({'lat': 95.0, 'lon': 250.0}, default)
        self.assertEqual(result['lat'], 25.0)
        self.assertEqual(result['lon'], 110.0)


class CalibrationMathTest(unittest.TestCase):
    def cal(self, **kw):
        base = dict(pan_c=100.0, tilt_c=2.0, az_c=120.0, el_c=10.0, az_sign=1, el_sign=1)
        base.update(kw)
        return base

    def test_round_trip_and_tilt_wrap(self):
        for az_sign in (1, -1):
            for el_sign in (1, -1):
                cal = self.cal(az_sign=az_sign, el_sign=el_sign)
                for az, el in ((120.0, 10.0), (300.0, 5.0), (10.0, 60.0), (200.0, 1.0)):
                    pan, tilt = spw.pan_tilt_from_az_el(cal, az, el)
                    self.assertTrue(0 <= pan < 360 and 0 <= tilt < 360)
                    back = spw.az_el_from_pan_tilt(cal, pan, tilt)
                    self.assertAlmostEqual(sp_wrap(back[0] - az), 0.0, places=9)
                    self.assertAlmostEqual(back[1], el, places=9)
        # Below the anchor tilt the encoder reads ~358, not -2.
        pan, tilt = spw.pan_tilt_from_az_el(self.cal(), 120.0, 6.0)
        self.assertAlmostEqual(tilt, 358.0)
        self.assertAlmostEqual(spw.az_el_from_pan_tilt(self.cal(), pan, 358.0)[1], 6.0)

    def test_sanitize_cfg(self):
        default = {"lat": 25.0, "lon": 110.0, "alt": 0.0, "pan_c": None, "tilt_c": None,
                   "az_c": None, "el_c": None, "az_sign": 1, "el_sign": 1,
                   "transport": spw.TRANSPORTS[0], "com_port": "", "view": [180.0, 30.0, 75.0]}
        bad = {"lat": float("nan"), "view": [float("nan"), 30, float("inf")], "az_sign": "1",
               "el_sign": -1, "pan_c": 1.0, "tilt_c": 2.0, "az_c": "x", "el_c": 4.0,
               "transport": "bogus", "com_port": 3}
        out = spw.sanitize_cfg(bad, default)
        self.assertEqual(out["lat"], 25.0)
        self.assertEqual(out["view"], [180.0, 30.0, 75.0])
        self.assertEqual((out["az_sign"], out["el_sign"]), (1, -1))
        self.assertIsNone(out["pan_c"])          # one bad anchor drops them all
        self.assertEqual(out["transport"], spw.TRANSPORTS[0])
        self.assertEqual(out["com_port"], "")


def sp_wrap(d):
    return (d + 180.0) % 360.0 - 180.0


class LaggingGimbal:
    """Gimbal moving rate*speed/32 deg/s; readback every `period`, `lag` old."""
    connected = True

    def __init__(self, pan, tilt, rate=8.0, lag=0.3, period=0.05):
        self.pan, self.tilt, self.mask = pan, tilt, 0
        self.pan_speed = self.tilt_speed = 32
        self.speeds = (32, 32)
        self.rate, self.lag, self.period = rate, lag, period
        self.latest = {"pan": pan, "tilt": tilt, "t": time.time()}
        self.commands = []
        self.frozen = False
        self._history = []
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        last = last_read = time.monotonic()
        while not self._stop.wait(0.005):
            now = time.monotonic()
            dt, last = now - last, now
            m = self.mask
            sp_, st = (self.rate * v / 32.0 * dt for v in self.speeds)
            self.pan = (self.pan + sp_ * ((m & ptd.CMD_RIGHT > 0) - (m & ptd.CMD_LEFT > 0))) % 360
            self.tilt = (self.tilt + st * ((m & ptd.CMD_UP > 0) - (m & ptd.CMD_DOWN > 0))) % 360
            self._history.append((now, self.pan, self.tilt))
            if now - last_read >= self.period and not self.frozen:
                last_read = now
                old = [h for h in self._history if h[0] <= now - self.lag]
                if old:
                    self.latest = {"pan": old[-1][1], "tilt": old[-1][2], "t": time.time()}
                self._history = self._history[-400:]

    def move(self, mask):
        self.commands.append(("move", mask))
        self.speeds = (self.pan_speed, self.tilt_speed)
        self.mask = mask

    def stop(self):
        self.commands.append(("stop",))
        self.mask = 0

    def close(self):
        self._stop.set()


class GotoWorkerTest(unittest.TestCase):
    def run_worker(self, gimbal, cal, az, el, timeout=30.0):
        events = queue.Queue()
        host = SimpleNamespace(_events=events)
        stop = threading.Event()
        lat, lon = 25.0, 110.0
        lst = None

        def fixed_altaz(ra, dec, lat_, lst_):
            return az, el
        with mock.patch.object(spw, "GOTO_STEP_S", 0.05), \
                mock.patch.object(spw, "GOTO_TIMEOUT_S", timeout), \
                mock.patch.object(spw.am, "ra_dec_to_alt_az", fixed_altaz):
            spw.StarPtzWindow._goto_worker(host, gimbal, "T", 0.0, 0.0, lat, lon, cal, stop)
        _ = lst
        msgs = []
        while not events.empty():
            msgs.append(events.get())
        return msgs

    def test_settles_within_tolerance_inside_mechanical_tilt_range(self):
        cal = dict(pan_c=100.0, tilt_c=2.0, az_c=120.0, el_c=10.0, az_sign=1, el_sign=1)
        # Tilt wrapping remains a geometry test; motion stays in the actual
        # configured 0..90 degree mechanical range.
        g = LaggingGimbal(pan=100.0, tilt=2.0, rate=12.0, lag=0.3)
        try:
            msgs = self.run_worker(g, cal, 140.0, 16.0)
        finally:
            g.close()
        self.assertIn("已到达", msgs[-1])
        time.sleep(0.4)                       # let the lagged reading catch up
        az, el = spw.az_el_from_pan_tilt(cal, g.pan, g.tilt)
        self.assertLess(abs(sp_wrap(az - 140.0)), spw.GOTO_TOL_DEG + 0.05)
        self.assertLess(abs(el - 16.0), spw.GOTO_TOL_DEG + 0.05)
        self.assertEqual(g.commands[-1], ("stop",))

    def test_stale_reading_stops_and_aborts(self):
        cal = dict(pan_c=100.0, tilt_c=10.0, az_c=120.0, el_c=15.0, az_sign=1, el_sign=1)
        g = LaggingGimbal(pan=100.0, tilt=10.0, rate=2.0, lag=0.0)
        threading.Timer(0.4, lambda: setattr(g, "frozen", True)).start()
        try:
            with mock.patch.object(spw, "READING_STALE_S", 0.3), \
                    mock.patch.object(spw, "READING_LOST_S", 1.0):
                msgs = self.run_worker(g, cal, 200.0, 40.0)
        finally:
            g.close()
        self.assertIn("读数中断", msgs[-1])
        self.assertEqual(g.mask, 0)           # not left moving


class AdbDriverTest(unittest.TestCase):
    def test_device_list_parsing(self):
        self.assertEqual(ptd.check_adb_devices("List of devices attached\nABC123\tdevice\n\n"), "ABC123")
        for text, word in (("List of devices attached\n\n", "未发现"),
                           ("List of devices attached\nABC\tunauthorized\n", "未授权"),
                           ("List of devices attached\nABC\toffline\n", "离线")):
            with self.assertRaises(IOError) as ctx:
                ptd.check_adb_devices(text)
            self.assertIn(word, str(ctx.exception))

    def test_close_sends_stop_synchronously(self):
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv[4:] if argv[:2] == ["adb", "shell"] else argv[:2])
            out = b"List of devices attached\nABC\tdevice\n" if argv[:2] == ["adb", "devices"] else b"1000 200\n"
            return SimpleNamespace(stdout=out)
        with mock.patch.object(ptd.subprocess, "run", fake_run):
            p = ptd.AdbPTZ()
            p.connect()
            p.move(ptd.CMD_RIGHT)
            time.sleep(0.5)
            p.close()
        shell = [c for c in calls if c and c[0] in ("mvstart", "stop")]
        self.assertEqual(shell[-1], ["stop"])
        self.assertFalse(p.connected)


class ChartInteractionTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        self.root.geometry("1000x700+0+0")
        self.chart = sky_chart.SkyChart(self.root, site=lambda: (25.0, 110.0))
        self.chart.pack(fill=tk.BOTH, expand=True)
        self.root.update()
        self.chart._redraw()

    def tearDown(self):
        self.root.destroy()

    def test_double_click_does_not_select(self):
        picked = []
        self.chart.on_select = picked.append
        self.chart.event_generate("<ButtonPress-1>", x=300, y=300)
        self.chart.event_generate("<ButtonRelease-1>", x=300, y=300)
        self.chart._on_double(SimpleNamespace(x=300, y=300, num=1))
        self.chart.event_generate("<ButtonRelease-1>", x=300, y=300)
        self.root.update()
        self.assertEqual(len(picked), 1)      # the first click only

    def test_wheel_scales_with_delta(self):
        self.chart.fov = 75.0
        ev = SimpleNamespace(x=500, y=350, delta=0)
        self.chart._on_wheel(ev)
        self.assertEqual(self.chart.fov, 75.0)
        ev.delta = 8                          # a touchpad step
        self.chart._on_wheel(ev)
        self.assertAlmostEqual(self.chart.fov, 75.0 * 0.87 ** (8 / 120), places=6)

    def test_menu_is_reused(self):
        with mock.patch.object(tk.Menu, "tk_popup"):
            for _ in range(5):
                self.chart._on_menu(SimpleNamespace(x=300, y=300, x_root=300, y_root=300))
        menus = [w for w in self.chart.winfo_children() if isinstance(w, tk.Menu)]
        self.assertEqual(len(menus), 1)

    def test_pick_prefers_star_inside_radius(self):
        xy = np.array([[100.0, 100.0], [100.0 + 22 * self.chart._px, 100.0]])
        cat = self.chart.cat
        dim = int(np.argmax(cat.star_mag))          # faintest star
        bright = 0                                  # brightest star
        self.chart._star_hits = (xy, np.array([dim, bright]))
        sel = self.chart.pick(101.0, 100.0)
        self.assertEqual(sel["kind"], "star")
        self.assertAlmostEqual(sel["ra"], float(cat.star_ra[dim]))


class WindowLifecycleTest(unittest.TestCase):
    def test_window_survives_its_opener_and_cleans_up_with_root(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        root.withdraw()
        opener = tk.Toplevel(root)
        win = spw.open_window(opener)
        closed = []
        win.ptz = SimpleNamespace(connected=True, latest=None, close=lambda: closed.append(1))
        opener.destroy()
        root.update()
        self.assertTrue(win.winfo_exists())   # not owned by the spectrum window
        root.destroy()
        self.assertEqual(closed, [1])
        self.assertIsNone(spw._instance)


if __name__ == "__main__":
    unittest.main()
