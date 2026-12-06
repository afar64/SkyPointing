"""Sky catalog, go-to controller and the sky chart / PTZ window."""

import os
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest import mock

os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_test_"))

import numpy as np  # noqa: E402

import ptz_driver as ptd  # noqa: E402
import sky_chart  # noqa: E402
import sky_data  # noqa: E402
import sky_projection as sp  # noqa: E402
import sky_scene  # noqa: E402
import star_ptz_window  # noqa: E402


class CatalogTest(unittest.TestCase):
    def test_catalog(self):
        cat = sky_scene.catalog()
        self.assertTrue((np.diff(cat.star_mag) >= 0).all(), "stars sorted bright first")
        np.testing.assert_allclose(np.linalg.norm(cat.star_vec, axis=1), 1.0, atol=1e-12)
        self.assertEqual(len(cat.star_label), len(cat.star_mag))
        self.assertIn("天狼星", cat.star_label)
        self.assertIn("北极星", cat.star_label)
        self.assertEqual(len(cat.line_vec), len(cat.line_begin))
        self.assertTrue(cat.line_begin[0])
        # Equatorial grid: 12 RA meridians (2 h) + 5 dec circles (-60..+60).
        self.assertEqual(int(cat.grid_begin.sum()), 17)
        self.assertTrue(cat.grid_begin[0])
        self.assertEqual(int(cat.equator_begin.sum()), 1)
        np.testing.assert_allclose(np.linalg.norm(cat.grid_vec, axis=1), 1.0, atol=1e-12)

    def test_constellations(self):
        self.assertGreaterEqual(len(sky_data.CONSTELLATIONS), 88)
        ids = [c[0] for c in sky_data.CONSTELLATIONS]
        self.assertEqual(len(ids), len(set(ids)))
        for _iau, ra, dec, en, zh in sky_data.CONSTELLATIONS:
            self.assertTrue(-90 <= dec <= 90 and -360 <= ra <= 360)
            self.assertTrue(en and zh.endswith("座"))


def simulate(ctl, d_pan, d_tilt, rate=8.0, lag_steps=1, steps=400):
    """Gimbal moving rate*speed/32 deg/s, controller sees a lagged reading."""
    pos = np.array([0.0, 0.0])
    target = np.array([d_pan, d_tilt])
    history = [pos.copy()] * (lag_steps + 1)
    for n in range(steps):
        seen = history[-1 - lag_steps]
        mask, sp_, st = ctl.step(*(target - seen))
        if mask == 0:
            return n, target - pos
        dt = star_ptz_window.GOTO_STEP_S
        pos[0] += rate * sp_ / 32 * dt * ((mask & ptd.CMD_RIGHT > 0) - (mask & ptd.CMD_LEFT > 0))
        pos[1] += rate * st / 32 * dt * ((mask & ptd.CMD_UP > 0) - (mask & ptd.CMD_DOWN > 0))
        history.append(pos.copy())
    return None, target - pos


class GotoControllerTest(unittest.TestCase):
    def test_converges_for_unknown_rates_and_lag(self):
        for rate in (4.0, 8.0, 20.0, 40.0):
            for lag in (0, 1, 3):
                for target in ((90.0, 30.0), (-150.0, -10.0), (2.0, 0.5)):
                    steps, err = simulate(star_ptz_window.GotoController(32), *target,
                                          rate=rate, lag_steps=lag)
                    with self.subTest(rate=rate, lag=lag, target=target):
                        self.assertIsNotNone(steps, f"no convergence, error {err}")

    def test_within_tolerance_sends_nothing(self):
        self.assertEqual(star_ptz_window.GotoController(32).step(0.5, -0.9), (0, 0, 0))

    def test_speed_drops_near_target(self):
        ctl = star_ptz_window.GotoController(32)
        _m, far, _ = ctl.step(30.0, 0.0)
        _m, near, _ = ctl.step(2.0, 0.0)
        self.assertGreater(far, near)


class _FakePTZ:
    connected = True
    pan_speed = tilt_speed = 32

    def __init__(self):
        self.latest = {"pan": 100.0, "tilt": 10.0, "t": time.time()}
        self.moves = []

    def move(self, mask):
        self.moves.append(mask)

    def stop(self):
        self.moves.append(0)

    def close(self):
        pass


class SkyWindowTest(unittest.TestCase):
    def setUp(self):
        data_env = mock.patch.dict(os.environ, {
            "RTL_SDR_DATA_DIR": tempfile.mkdtemp(prefix="rtl_sdr_sky_test_")})
        data_env.start()
        self.addCleanup(data_env.stop)
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        self.root.withdraw()
        self.win = star_ptz_window.open_window(self.root)
        self.win.geometry("1100x700+0+0")
        self._pump()

    def tearDown(self):
        self.win._on_close()
        self.root.destroy()

    def _pump(self, seconds=0.3):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.root.update()
            time.sleep(0.01)

    def test_chart_draws_and_picks(self):
        chart = self.win.chart
        self.assertGreater(len(chart.find_all()), 50)
        w, h = chart.winfo_width(), chart.winfo_height()
        sel = chart.pick(w / 2, h / 2)
        self.assertIn(sel["kind"], ("star", "point", "sun", "gc"))
        # The view centre is the sky point at (az0, el0).
        az, el = self.win._target_azel(sel)
        if sel["kind"] == "point":
            self.assertAlmostEqual(el, chart.el0, delta=0.05)

    def test_drag_rotates_view(self):
        chart = self.win.chart
        chart.set_view(180.0, 30.0, 75.0)
        self._pump(0.1)
        w, h = chart.winfo_width(), chart.winfo_height()
        world = chart._pointer_world(w / 2, h / 2)
        chart.event_generate("<ButtonPress-1>", x=w // 2, y=h // 2)
        chart.event_generate("<B1-Motion>", x=w // 2 - 200, y=h // 2 + 50)
        chart.event_generate("<ButtonRelease-1>", x=w // 2 - 200, y=h // 2 + 50)
        self._pump(0.1)
        self.assertNotAlmostEqual(chart.az0, 180.0, places=1)
        cx, cy, k, _w, _h = chart._view
        cam = sp.camera_matrix(chart.az0, chart.el0) @ world
        self.assertAlmostEqual(cx + k * cam[0] / (1 + cam[2]), w // 2 - 200, delta=1.0)
        self.assertIsNone(chart.selection, "a drag is not a click")

    def test_quick_pick_selects_and_centres(self):
        self.win.quick_combo.current(0)
        self.win._on_quick_pick()
        self._pump(0.1)
        self.assertEqual(self.win._selected["kind"], "star")
        self.assertIn(self.win._selected["name"], self.win.target_var.get())

    def test_goto_needs_connection_and_keeps_selection(self):
        self.win.quick_combo.current(0)
        self.win._on_quick_pick()
        before = self.win._selected
        with mock.patch.object(star_ptz_window.messagebox, "showerror") as err:
            self.assertFalse(self.win.start_goto_altaz(10.0, 40.0))
        err.assert_called_once()
        self.assertIs(self.win._selected, before)

    def test_antenna_marker_refresh_keeps_the_scene(self):
        chart = self.win.chart
        self._pump(0.5)  # let mapping/Configure settle into one full redraw
        self._pump(0.1)
        static_before = chart._static_items
        self.assertTrue(static_before, "chart must be drawn before the marker test")
        full_before = chart._last_full_render
        chart.set_antenna((10.0, 45.0))
        self._pump(0.1)
        self.assertEqual(chart.antenna_azel, (10.0, 45.0))
        # The dynamic-layer refresh must not rebuild the star scene: every
        # static item id survives and no full redraw ran.
        self.assertEqual(chart._last_full_render, full_before)
        self.assertTrue(static_before.issubset(set(chart.find_all())))
        self.assertTrue(chart._dyn_items)

    def test_tick_rebuilds_scene_only_when_due(self):
        chart = self.win.chart
        self._pump(0.5)
        self._pump(0.1)
        static_before = chart._static_items
        chart._tick()  # inside the 5-minute window: dynamic layer only
        self.root.update()
        self.assertTrue(static_before.issubset(set(chart.find_all())))
        chart._last_full_render = 0.0
        chart._tick()  # due: a full rebuild replaces the items
        self.root.update()
        self.assertTrue(all(i not in set(chart.find_all()) for i in static_before))

    def test_tracking_goto_is_silent_when_unready(self):
        chart = self.win.chart
        sel = {"kind": "point", "name": "跟踪点", "ra": 100.0, "dec": 10.0}
        chart.set_selection(sel)
        self.win._on_sky_select(sel)
        self.win.track_var.set(True)
        # No PTZ connected: the tracking tick's quiet go-to must return
        # False without raising dialogs or moving anything.
        self.assertFalse(self.win._goto_selected(quiet=True))
        self.assertIsNone(chart.antenna_azel)

    def test_antenna_follows_calibrated_reading(self):
        fake = _FakePTZ()
        self.win.ptz = fake
        self.win._apply_calibration(100.0, 10.0, 120.0, 15.0, "test")
        self._pump(star_ptz_window.REFRESH_MS / 1000 + 0.3)
        self.assertEqual(self.win.chart.antenna_azel, (120.0, 15.0))
        fake.latest = {"pan": 110.0, "tilt": 20.0, "t": time.time()}
        self._pump(star_ptz_window.REFRESH_MS / 1000 + 0.3)
        self.assertEqual(self.win.chart.antenna_azel, (130.0, 25.0))
        self.win.ptz = None
        self._pump(star_ptz_window.REFRESH_MS / 1000 + 0.3)
        self.assertIsNone(self.win.chart.antenna_azel)

    def test_survey_state_machine_visits_points_and_exports(self):
        import json as _json
        import os as _os
        import tempfile as _tempfile
        from pathlib import Path as _Path
        import astro_math as am

        self.win.ptz = _FakePTZ()
        self.win._apply_calibration(100.0, 10.0, 120.0, 15.0, "test")

        # A stub source window: radiometer + integrator the survey samples.
        from integration import NoncoherentIntegrator, TotalPowerRecorder

        class _StubSpec:
            def __init__(self):
                self.radiometer = TotalPowerRecorder()
                self.integration = NoncoherentIntegrator()
                self.integration_frequency_mhz = None
                self._reset_integration_run = mock.Mock(side_effect=lambda duration, _reason: self.integration.reset(duration))
                self._freeze_integration_run = mock.Mock(side_effect=lambda _reason: self.integration.stop())

        stub = _StubSpec()
        self.win.spectrum = stub
        survey_freq = np.linspace(1419.0, 1421.0, 512)
        stub.integration_frequency_mhz = survey_freq
        # Walk the state machine without real go-to threads, and decouple
        # from the real sky: both survey points must be "above the horizon"
        # no matter when the test runs.
        self.win._goto_selected = lambda quiet=False: True
        self.win._goto_state = {"arrived": True, "message": "模拟到达"}
        self.win._goto_busy = lambda: False
        self.win._target_azel = lambda sel: (50.0, 40.0)
        data_dir = _tempfile.mkdtemp(prefix="rtl_sdr_survey_")
        _os.environ["RTL_SDR_DATA_DIR"] = data_dir
        self.win.survey_l1_var.set("0")
        self.win.survey_l2_var.set("10")
        self.win.survey_b_var.set("0")
        self.win.survey_n_var.set("2")
        self.win.survey_dwell_var.set("1.0")
        self.win._survey_start()
        # Exercise the state machine with a controlled dwell clock. Pumping
        # Tk's entire event queue here couples a 1 s dwell to chart rendering
        # and unrelated timers, which can exceed the deadline under load.
        for tick in range(30):
            if self.win._survey is None:
                break
            with mock.patch.object(star_ptz_window.time, "monotonic", return_value=tick * 0.5):
                self.win._survey_tick()
            # The analysis worker would be feeding frames during the dwell.
            stub.integration.add(np.full(512, -60.0, dtype=np.float32), 0.1)
            stub.radiometer.add(survey_freq, np.full(512, -60.0, dtype=np.float32), 0.1)
        self.assertIsNone(self.win._survey, "survey must finish on its own")
        self.assertEqual(stub._reset_integration_run.call_count, 2)
        self.assertEqual(stub._freeze_integration_run.call_count, 2)
        exports = sorted(_Path(data_dir, "exports").glob("sky_survey_*.json"))
        self.assertEqual(len(exports), 1, "survey must export its result file")
        payload = _json.loads(exports[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["type"], "sky_survey")
        self.assertEqual(len(payload["points"]), 2)
        self.assertAlmostEqual(payload["points"][0]["l"], 0.0, delta=1e-6)
        self.assertAlmostEqual(payload["points"][1]["l"], 10.0, delta=1e-6)
        # Every point carries its expected hydrogen line frequency.
        for point in payload["points"]:
            self.assertIn("expected_line_mhz", point)
            self.assertTrue(1420.0 < point["expected_line_mhz"] < 1420.8)
            self.assertEqual(point["ra"], am.wrap360(am.galactic_to_equatorial(point["l"], point["b"])[0]))
            # Per-point spectrum captured during the dwell.
            self.assertIn("spectrum_db", point)
            self.assertAlmostEqual(float(np.median(point["spectrum_db"])), -60.0, delta=0.5)
        self.assertEqual(len(payload["spectrum_frequency_mhz"]), 512)

    def test_connect_twice_is_reported_not_silent(self):
        self.win.ptz = _FakePTZ()
        self.win._connect()          # already connected: must say so, not return silently
        self.assertIn("已在连接中", self.win.log_var.get())

    def test_jog_press_release_and_speed(self):
        import ptz_driver as ptd
        self.win.ptz = _FakePTZ()
        self.win.jog_speed_var.set("12")
        self.win._jog_press(ptd.CMD_UP)
        self.assertEqual(self.win._jog_mask, ptd.CMD_UP)
        self.assertTrue(self.win._jog_send_once(), "held direction must send a move")
        self.assertIn(ptd.CMD_UP, self.win.ptz.moves)
        self.assertEqual(self.win.ptz.pan_speed, 12)
        self.assertEqual(self.win.ptz.tilt_speed, 12)
        self.win._jog_release(ptd.CMD_UP)
        self.assertEqual(self.win._jog_mask, 0)
        self.assertFalse(self.win._jog_send_once(), "released jog must not keep moving")
        # The release must stop the gimbal IMMEDIATELY (the worker cycle
        # would coast up to 0.25 s — that reads as "it kept moving").
        self.assertIn(0, self.win.ptz.moves, "a stop frame must be sent on release")

    def test_jog_deadman_releases_when_pointer_leaves(self):
        import ptz_driver as ptd
        self.win.ptz = _FakePTZ()
        self.win._jog_press(ptd.CMD_RIGHT)
        self.assertEqual(self.win._jog_mask, ptd.CMD_RIGHT)
        # The window is withdrawn in tests, so the real pointer cannot be
        # over the jog pad: the safety must force-release and stop.
        self.win._jog_safety()
        self.assertEqual(self.win._jog_mask, 0)
        self.assertIn(0, self.win.ptz.moves)
        self.assertIn("自动停止", self.win.log_var.get())

    def test_jog_requires_connection(self):
        import ptz_driver as ptd
        self.win.ptz = None
        self.win._jog_press(ptd.CMD_RIGHT)
        self.assertEqual(self.win._jog_mask, 0)

    def test_com_transport_prefills_preferred_port(self):
        import ptz_driver as ptd
        self.win.transport_var.set("本地 COM")
        self.win.com_port_var.set("")
        self.win._transport_changed()
        guess = ptd.auto_detect()
        self.assertEqual(self.win.com_port_var.get(), guess or "")

    def test_view_is_saved_on_close(self):
        self.win.chart.set_view(77.0, 33.0, 50.0)
        self.win._on_close()
        cfg = star_ptz_window._load_json(self.win._cfg_path, {})
        self.assertEqual(cfg["view"], [77.0, 33.0, 50.0])
        self.win = star_ptz_window.open_window(self.root)
        self.assertAlmostEqual(self.win.chart.az0, 77.0)
        self.assertAlmostEqual(self.win.chart.fov, 50.0)


    def test_goto_stall_detection_reports_limit(self):
        # A gimbal pushing into a stop: angle replies stay fresh but the
        # value never changes while the loop commands a far target —
        # the worker must stop and report within a few seconds.
        import astro_math as am
        self.win.ptz = _FakePTZ()
        self.win._apply_calibration(100.0, 10.0, 120.0, 15.0, "test")
        jd = am.julian_day(star_ptz_window._utc_now())
        lst = am.lst_deg(jd, self.win._site_lon())
        ra, dec = am.alt_az_to_ra_dec(50.0, 40.0, self.win._site_lat(), lst)
        events = []
        stop = threading.Event()
        fake = self.win.ptz
        fake.latest = {"pan": 150.0, "tilt": 10.0, "t": time.time()}

        def freshen():
            # Fresh timestamps, frozen values: a gimbal stalled on a stop.
            while not stop.is_set():
                fake.latest = {"pan": 150.0, "tilt": 10.0, "t": time.time()}
                time.sleep(0.1)

        ft = threading.Thread(target=freshen, daemon=True)
        ft.start()
        try:
            self.win._goto_worker(fake, "堵转测试", ra, dec,
                                  self.win._site_lat(), self.win._site_lon(),
                                  {k: self.win._cfg[k] for k in ("pan_c", "tilt_c", "az_c", "el_c",
                                                                 "az_sign", "el_sign")}, stop)
        finally:
            stop.set()
            ft.join(timeout=1.0)
        while not self.win._events.empty():
            events.append(self.win._events.get_nowait())
        self.assertTrue(any("角度无变化" in e and "已停止" in e for e in events),
                        f"stall must be reported, log was: {events}")



    def test_goto_refuses_tilt_beyond_mechanical_range(self):
        import astro_math as am
        self.win.ptz = _FakePTZ()
        # Anchor calibrated low (tilt_c=10 at el_c=5): a 90-deg target needs
        # tilt 95 — beyond the 0..90 mechanical range.
        self.win._apply_calibration(100.0, 10.0, 50.0, 5.0, "test")
        jd = am.julian_day(star_ptz_window._utc_now())
        lst = am.lst_deg(jd, self.win._site_lon())
        ra, dec = am.alt_az_to_ra_dec(50.0, 90.0, self.win._site_lat(), lst)
        self.win._target_azel = lambda sel: (50.0, 90.0)
        self.win._selected = {"kind": "point", "name": "高处点", "ra": ra, "dec": dec}
        with mock.patch.object(star_ptz_window.messagebox, "showerror") as err:
            ok = self.win._goto_selected(quiet=False)
        self.assertFalse(ok)
        err.assert_called_once()
        self.assertIn("超出云台范围", str(err.call_args))
        # A within-range elevation passes the pre-check (thread runs the
        # worker; stubbed out so nothing moves).
        self.win._target_azel = lambda sel: (50.0, 80.0)
        self.win._goto_worker = lambda *a, **k: None
        self.assertTrue(self.win._goto_selected(quiet=True))

    def test_polaris_calibration_anchors_directly(self):
        # Uncalibrated: the button anchors the current pan/tilt to Polaris'
        # current Az/El (the user aimed manually, e.g. with the jog pad).
        self.win.ptz = _FakePTZ()
        self.win.ptz.latest = {"pan": 5.0, "tilt": 30.0, "t": time.time()}
        az, el = self.win._polaris_azel()
        self.assertGreater(el, 0.0, "test site must see Polaris above the horizon")
        with mock.patch.object(star_ptz_window.messagebox, 'askyesno', return_value=True):
            self.win._calibrate_polaris()
        cfg = self.win._cfg
        self.assertAlmostEqual(cfg["pan_c"], 5.0)
        self.assertAlmostEqual(cfg["tilt_c"], 30.0)
        self.assertAlmostEqual(cfg["az_c"], az, delta=0.01)
        self.assertAlmostEqual(cfg["el_c"], el, delta=0.01)
        self.assertIn("北极星", self.win.log_var.get())
        # Round trip: the anchor makes the gimbal point back at Polaris.
        pan, tilt = star_ptz_window.pan_tilt_from_az_el(cfg, az, el)
        self.assertAlmostEqual(pan, 5.0, delta=1e-6)
        self.assertAlmostEqual(tilt, 30.0, delta=1e-6)

    def test_polaris_calibration_requires_actual_alignment_without_a_goto(self):
        # A user-confirmed alignment is a new measured anchor. The app must
        # not use its old transform to turn and then certify itself.
        self.win.ptz = _FakePTZ()
        self.win._apply_calibration(100.0, 10.0, 180.0, 20.0, "test")
        self.win.ptz.latest = {"pan": 100.0, "tilt": 10.0, "t": time.time()}
        called = []
        self.win._goto_selected = lambda quiet=False: called.append("goto") or True
        self.win._goto_busy = lambda: False       # idle before the click
        with mock.patch.object(star_ptz_window.messagebox, "askyesno", return_value=True):
            self.win._calibrate_polaris()
        self.assertEqual(called, [], 'calibration must not command a go-to')
        self.assertIsNone(self.win._pending_cal)
        az, el = self.win._polaris_azel()
        self.assertAlmostEqual(self.win._cfg['pan_c'], 100.0)
        self.assertAlmostEqual(self.win._cfg['tilt_c'], 10.0)
        self.assertAlmostEqual(self.win._cfg["az_c"], az, delta=0.05)
        self.assertAlmostEqual(self.win._cfg["el_c"], el, delta=0.05)

    def test_view_center_calibration_anchors_to_chart(self):
        self.win.ptz = _FakePTZ()
        self.win.ptz.latest = {"pan": 100.0, "tilt": 10.0, "t": time.time()}
        self.win.chart.az0, self.win.chart.el0 = 66.1, 30.5
        with mock.patch.object(star_ptz_window.messagebox, 'askyesno', return_value=True):
            self.win._calibrate_view_center()
        cfg = self.win._cfg
        self.assertAlmostEqual(cfg["pan_c"], 100.0)
        self.assertAlmostEqual(cfg["tilt_c"], 10.0)
        self.assertAlmostEqual(cfg["az_c"], 66.1)
        self.assertAlmostEqual(cfg["el_c"], 30.5)
        self.assertIn("视野中心", self.win.log_var.get())
        # The anchor round-trips: the chart centre now maps to the gimbal.
        pan, tilt = star_ptz_window.pan_tilt_from_az_el(cfg, 66.1, 30.5)
        self.assertAlmostEqual(pan, 100.0, delta=1e-9)
        self.assertAlmostEqual(tilt, 10.0, delta=1e-9)

    def test_view_center_calibration_requires_ptz(self):
        self.win.ptz = None
        with mock.patch.object(star_ptz_window.messagebox, "showerror") as err:
            self.win._calibrate_view_center()
        err.assert_called_once()
        self.assertIsNone(self.win._cfg["pan_c"])



class ComPTZLiveTest(unittest.TestCase):
    """Talks to the real gimbal on COM3 when it is present and powered; skips
    everywhere else (including the build gate on machines without it)."""

    def test_com3_poll_fills_latest(self):
        try:
            import serial.tools.list_ports as lp
            ports = {p.device for p in lp.comports()}
        except Exception:
            self.skipTest("pyserial unavailable")
        if "COM3" not in ports:
            self.skipTest("COM3 not present")
        import ptz_driver as ptd
        ptz = ptd.PTZ()
        try:
            try:
                used = ptz.connect("COM3")
            except Exception as exc:
                self.skipTest(f"COM3 busy: {exc}")
            deadline = time.time() + 3.0
            while time.time() < deadline and ptz.latest is None:
                time.sleep(0.05)
            if ptz.latest is None:
                self.skipTest("no angle reply after 3 s of polling — gimbal off?")
            self.assertIn("pan", ptz.latest)
            self.assertIn("tilt", ptz.latest)
        finally:
            ptz.close()
    def test_learned_pan_limit_avoids_the_stop_proactively(self):
        """A stop learned in one go-to must be avoided on the next one:
        the alternate route is taken BEFORE the gimbal stalls."""
        import queue as _q
        import types as _types
        import astro_math as am

        class _PTZ:
            connected = True
            pan_speed = tilt_speed = 32

            def __init__(self):
                self.pan, self.tilt = 358.5, 5.0   # just short of the learned stop
                self.latest = {"pan": self.pan, "tilt": self.tilt, "t": time.time()}

            def move(self, mask):
                step = self.pan_speed / 8.0
                if mask & ptd.CMD_RIGHT:
                    self.pan = min(self.pan + step, 359.5)
                if mask & ptd.CMD_LEFT:
                    self.pan = (self.pan - step) % 360.0
                if mask & ptd.CMD_UP:
                    self.tilt = min(self.tilt + step, 89.0)
                if mask & ptd.CMD_DOWN:
                    self.tilt = max(self.tilt - step, 0.0)
                self.latest = {"pan": self.pan, "tilt": self.tilt, "t": time.time()}

            def stop(self):
                self.latest["t"] = time.time()

        lat, lon = star_ptz_window.DEFAULT_SITE
        jd = am.julian_day(star_ptz_window._utc_now())
        lst = am.lst_deg(jd, lon)
        ra, dec = am.alt_az_to_ra_dec(10.0, 5.0, lat, lst)
        cal = {"pan_c": 10.0, "tilt_c": 5.0, "az_c": 10.0, "el_c": 5.0,
               "az_sign": 1, "el_sign": 1}
        ptz = _PTZ()
        stub = _types.SimpleNamespace(_events=_q.Queue())
        stop_evt = threading.Event()
        upd_stop = threading.Event()

        def updater():
            while not upd_stop.is_set():
                ptz.latest = {"pan": ptz.pan, "tilt": ptz.tilt, "t": time.time()}
                time.sleep(0.1)

        threading.Thread(target=updater, daemon=True).start()
        try:
            # pan is already right next to the learned stop at 359.5 and the
            # shortest route heads into it: the reroute must fire quickly,
            # without the 3 s stall delay.
            limits = {"high": 359.5, "low": None}
            t0 = time.monotonic()
            star_ptz_window.StarPtzWindow._goto_worker(
                stub, ptz, "避让测试", ra, dec, lat, lon, cal, stop_evt, limits)
            elapsed = time.monotonic() - t0
        finally:
            upd_stop.set()
        events = []
        while not stub._events.empty():
            events.append(stub._events.get_nowait())
        self.assertTrue(any("主动改走反方向" in e for e in events),
                        f"learned stop must cause a proactive reroute: {events}")
        self.assertTrue(any("已到达" in e for e in events),
                        f"must still arrive: {events}")
        self.assertLess(elapsed, 40.0, "should not stall 3 s then crawl the long way slowly")

    def test_unknown_pan_stop_does_not_trigger_full_turn(self):
        import queue as _q
        import types as _types
        import astro_math as am

        class _LimitedPTZ:
            """Pan rotates continuously LEFT but has a soft stop just above
            359.5 when turning RIGHT — the shortest route is blocked.  The
            movement per move scales with the commanded speed."""
            connected = True
            pan_speed = tilt_speed = 32

            def __init__(self):
                self.pan, self.tilt = 359.0, 5.0
                self.latest = {"pan": self.pan, "tilt": self.tilt, "t": time.time()}

            def move(self, mask):
                step = self.pan_speed / 8.0
                if mask & ptd.CMD_RIGHT:
                    self.pan = min(self.pan + step, 359.5)
                if mask & ptd.CMD_LEFT:
                    self.pan = (self.pan - step) % 360.0
                if mask & ptd.CMD_UP:
                    self.tilt = min(self.tilt + self.tilt_speed / 8.0, 89.0)
                if mask & ptd.CMD_DOWN:
                    self.tilt = max(self.tilt - self.tilt_speed / 8.0, 0.0)
                self.latest = {"pan": self.pan, "tilt": self.tilt, "t": time.time()}

            def stop(self):
                self.latest["t"] = time.time()

        lat, lon = star_ptz_window.DEFAULT_SITE
        jd = am.julian_day(star_ptz_window._utc_now())
        lst = am.lst_deg(jd, lon)
        ra, dec = am.alt_az_to_ra_dec(10.0, 5.0, lat, lst)
        cal = {"pan_c": 10.0, "tilt_c": 5.0, "az_c": 10.0, "el_c": 5.0,
               "az_sign": 1, "el_sign": 1}
        ptz = _LimitedPTZ()
        stub = _types.SimpleNamespace(_events=_q.Queue())
        stop = threading.Event()
        # The real system's poll thread keeps the readings fresh at 4 Hz;
        # simulate it so the worker always sees fresh angles.
        updater_stop = threading.Event()

        def updater():
            while not updater_stop.is_set():
                ptz.latest = {"pan": ptz.pan, "tilt": ptz.tilt, "t": time.time()}
                time.sleep(0.1)

        ut = threading.Thread(target=updater, daemon=True)
        ut.start()
        try:
            # A frozen angle alone does not establish a mechanical limit;
            # stop this attempt instead of taking an automatic full turn.
            star_ptz_window.StarPtzWindow._goto_worker(
                stub, ptz, "环绕测试", ra, dec, lat, lon, cal, stop)
        finally:
            updater_stop.set()
            ut.join(timeout=1.0)
        events = []
        while not stub._events.empty():
            events.append(stub._events.get_nowait())
        self.assertFalse(stub._goto_state['arrived'], events)
        self.assertTrue(any("未记录机械限位" in e for e in events), events)
        self.assertGreater(ptz.pan, 359.0, 'unknown stop must not cause a full turn')

    def test_near_target_dithering_is_accepted(self):
        ctl = star_ptz_window.GotoController(32)
        accepted = []
        for dp, dt in ((1.2, 0.0), (-1.2, 0.0), (1.2, 0.0)):
            accepted.append(ctl.should_accept(dp, dt))
            ctl.step(dp, dt)
        self.assertEqual(accepted, [False, False, True],
                         "two sign flips inside 2x tolerance = arrived")

    def test_far_error_resets_dithering(self):
        ctl = star_ptz_window.GotoController(32)
        for dp, dt in ((1.2, 0.0), (-1.2, 0.0)):
            ctl.should_accept(dp, dt)
            ctl.step(dp, dt)
        self.assertFalse(ctl.should_accept(40.0, 0.0),
                         "a far error must clear the flip counter")
        ctl.step(40.0, 0.0)
        self.assertFalse(ctl.should_accept(1.2, 0.0),
                         "the loop must keep working after a far error")

    def test_quantized_sensor_stuck_is_accepted(self):
        # A coarse encoder reports the same value forever: no sign flip ever
        # comes, but the no-progress counter must accept anyway.
        ctl = star_ptz_window.GotoController(32)
        accepted = []
        for _ in range(10):
            accepted.append(ctl.should_accept(1.1, 0.4))
            ctl.step(1.1, 0.4)
        self.assertEqual(accepted[:7], [False] * 7)
        self.assertTrue(accepted[7], "stuck readings must be accepted on the 8th")

    def test_closing_in_is_never_accepted(self):
        ctl = star_ptz_window.GotoController(32)
        accepted = []
        for resid in (1.9, 1.6, 1.3, 1.0, 0.7):
            accepted.append(ctl.should_accept(resid, 0.0))
            ctl.step(resid, 0.0)
        self.assertFalse(any(accepted),
                         "a still-improving residual must not be accepted")


class PTZLogicTest(unittest.TestCase):
    """Pure ptz_driver / GotoController logic: no window, no hardware."""

    def test_gap_aware_pan_planner(self):
        lo, hi = 63.98, 45.55          # dead zone (45.55, 63.98)
        plan = star_ptz_window.plan_pan_route
        self.assertAlmostEqual(plan(42.45, 42.45, lo, hi), 0.0, delta=1e-6)
        self.assertAlmostEqual(plan(63.98, 42.45, lo, hi), 338.47, delta=0.01)
        self.assertAlmostEqual(plan(10.0, 42.45, lo, hi), 32.45, delta=0.01)
        self.assertIsNone(plan(10.0, 50.0, lo, hi), "target inside the gap")
        self.assertIsNone(plan(42.45, 50.0, lo, hi))
        # Without a learned gap the shortest route is used.
        self.assertAlmostEqual(plan(350.0, 10.0, None, None), 20.0, delta=1e-6)

    def test_bounded_arc_pan_planner(self):
        # Learned stops at BOTH ends (low <= high): reachable arc [low, high],
        # no wrap crossing; outside targets are unreachable.
        plan = star_ptz_window.plan_pan_route
        low, high = 0.0, 303.75
        self.assertAlmostEqual(plan(227.0, 35.8, low, high), -191.2, delta=0.1)
        self.assertAlmostEqual(plan(10.0, 200.0, low, high), 190.0, delta=0.01)
        self.assertIsNone(plan(100.0, 350.0, low, high))

    def test_send_lock_prevents_frame_interleaving(self):
        import ptz_driver as ptd
        ptz = ptd.PTZ()

        class FakeSer:
            def __init__(self):
                self.buf = bytearray()

            def write(self, b):
                self.buf.extend(b)
                time.sleep(0.002)    # encourage interleaving without the lock
                return len(b)

            def flush(self):
                pass

        ptz.ser = FakeSer()
        threads = []
        for k in range(8):
            mask = ptd.CMD_RIGHT if k % 2 else ptd.CMD_LEFT
            threads.append(threading.Thread(
                target=lambda m=mask: ptz.send(ptd.frame(ptz.addr, 0x00, m, [10, 0]))))
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Every frame is a whole 7-byte Pelco-D frame: 8 x 0xFF starts and no
        # stray garbage between them (a mid-air interleave corrupts the count).
        self.assertEqual(bytes(ptz.ser.buf).count(bytes([255])), 8)


if __name__ == "__main__":
    unittest.main()
