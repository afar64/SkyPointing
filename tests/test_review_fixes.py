"""Regression tests for issues found in the refactor review (2026-11-05)."""

import os
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest import mock

os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_test_"))

import numpy as np  # noqa: E402

import rtl_realtime_gui as gui  # noqa: E402
import rtl_sdr_launcher  # noqa: E402


class MultiSourceStartupTests(unittest.TestCase):
    def _launch_with(self, geometries):
        data_dir = tempfile.mkdtemp(prefix="rtl_sdr_multi_")
        with mock.patch.dict(os.environ, {"RTL_SDR_DATA_DIR": data_dir}):
            gui.save_source_settings([{"geometry": g} for g in geometries])
            app = gui.MultiSourceApp()
        app.update()
        self.addCleanup(app.destroy)
        return app

    def test_only_channel_0_opens_at_startup(self):
        app = self._launch_with(["1200x800+0+0", "1200x800+400+40"])
        self.assertEqual([window.slot for window in app.windows], [0])

    def test_open_next_channel_creates_then_raises_channel_1(self):
        app = self._launch_with(["1200x800+0+0", ""])
        app.open_next_channel()
        app.update()
        self.assertEqual(sorted(window.slot for window in app.windows), [0, 1])
        # A second call must raise the existing channel, not spawn another.
        app.open_next_channel()
        app.update()
        self.assertEqual(len(app.windows), 2)


def _pump(root: tk.Tk, seconds: float = 0.3) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        root.update()
        time.sleep(0.01)


class WindowTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = gui.SpectrumWindow(self.root, slot=0, settings={
            "mode": gui.SOURCE_MODE_REMOTE, "remote_host": "127.0.0.1", "remote_port": 1,
        })
        self.root.update()

    def tearDown(self) -> None:
        try:
            self.win.destroy()
        finally:
            self.root.destroy()


class GainParsingTests(WindowTestCase):
    def test_background_config_accepts_the_gain_start_accepts(self) -> None:
        self.win.gain_var.set("49.6")
        self.assertEqual(self.win._gain_value(), 49)
        self.assertEqual(self.win._background_config()["gain_reduction_db"], 49)

    def test_unparsable_gain_is_a_mismatch_not_an_exception(self) -> None:
        self.win.gain_var.set("40")
        self.win.background.config = self.win._background_config()
        self.win.gain_var.set("4x")
        self.assertFalse(self.win._background_config_matches())
        self.win._update_background_status()  # must not raise


class RestartRedrawTests(WindowTestCase):
    def test_reset_buffers_lets_the_next_run_draw_from_frame_one(self) -> None:
        self.win._last_drawn_analysis_frame = 500
        self.win._reset_buffers()
        self.assertEqual(self.win._last_drawn_analysis_frame, -1)


class IntegrationRepaintTests(WindowTestCase):
    def test_skipped_hidden_update_does_not_count_as_drawn(self) -> None:
        win = self.win
        win.open_integration_window(auto_start=True)
        _pump(self.root)
        freq = np.linspace(1419.0, 1421.0, 8192)
        win.integration_frequency_mhz = freq
        win.integration.add(np.full(8192, -60.0, dtype=np.float32), 0.1)
        win.integration_window.withdraw()
        _pump(self.root)
        win._update_integration_plot()
        self.assertIsNone(win.integration_display_cache)

        draws = []
        original = win.integration_canvas.draw_idle
        win.integration_canvas.draw_idle = lambda *a, **k: (draws.append(1), original(*a, **k))
        win.open_integration_window()
        # The Map event and the next tick can land late on a loaded machine;
        # poll for the repaint instead of trusting a fixed pump duration.
        deadline = time.perf_counter() + 5.0
        while not draws and time.perf_counter() < deadline:
            _pump(self.root, 0.1)
        self.assertTrue(draws, "reopening the panel must repaint it")


class PpmSettingsTests(WindowTestCase):
    def test_ppm_value_parses_and_clamps(self):
        win = self.win
        win.ppm_var.set("17.3")
        self.assertAlmostEqual(win._ppm_value(), 17.3)
        win.ppm_var.set("bad")
        self.assertEqual(win._ppm_value(), 0.0)
        win.ppm_var.set("9999")
        self.assertEqual(win._ppm_value(), 500.0)

    def test_background_config_carries_ppm(self):
        win = self.win
        win.ppm_var.set("12")
        self.assertEqual(win._background_config()["ppm"], 12.0)


class IntegrationExportTests(WindowTestCase):
    def test_export_payload_contains_snapshot_and_config(self) -> None:
        win = self.win
        win.open_integration_window(auto_start=True)
        freq = np.linspace(1419.0, 1421.0, 512)
        win.integration_frequency_mhz = freq
        win.integration.add(np.full(512, -60.0, dtype=np.float32), 0.1)
        payload = win._integration_export_payload()
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(payload["power_unit"], "dBFS/Hz")
        self.assertEqual(payload["frame_count"], 1)
        self.assertEqual(len(payload["frequency_mhz"]), 512)
        np.testing.assert_allclose(payload["average_db"], np.full(512, -60.0), atol=1e-6)
        self.assertNotIn("corrected_db", payload)  # background not applied
        self.assertIn("center_frequency_hz", payload["receiver_config"])

    def test_export_payload_includes_radiometry(self):
        win = self.win
        win.open_integration_window(auto_start=True)
        freq = np.linspace(1419.0, 1421.0, 512)
        win.integration_frequency_mhz = freq
        win.radiometer.start(1419.5, 1420.5)
        win.radiometer.add(freq, np.full(512, -55.0), 0.5)
        win.radiometer.set_segment("off")
        win.radiometer.add(freq, np.full(512, -60.0), 0.5)
        win.radiometer.stop()
        payload = win._integration_export_payload()
        radiometry = payload.get("radiometry")
        self.assertIsNotNone(radiometry, "export must carry the radiometer series")
        self.assertEqual(radiometry["band_mhz"], [1419.5, 1420.5])
        self.assertEqual(len(radiometry["segments"]), 2)
        self.assertEqual([seg["label"] for seg in radiometry["segments"]], ["on", "off"])
        self.assertAlmostEqual(radiometry["on_mean_db"], -55.0, delta=1e-6)
        self.assertAlmostEqual(radiometry["off_mean_db"], -60.0, delta=1e-6)
        self.assertAlmostEqual(radiometry["on_off_difference_db"], 5.0, delta=1e-6)
        self.assertEqual(len(radiometry["elapsed_s"]), len(radiometry["power_db"]))

    def test_radiometer_window_opens_and_records(self):
        win = self.win
        win.open_radiometer_window()
        self.assertIsNotNone(win.radiometer_window)
        win.toggle_radiometer_record()
        self.assertTrue(win.radiometer.recording)
        freq = np.linspace(1419.0, 1421.0, 512)
        win.radiometer.add(freq, np.full(512, -60.0), 0.5)
        win._radiometer_tick()
        win.update()
        self.assertTrue(win.radiometer_value_var.get().startswith("当前"))
        # The record button toggles and stops sampling.
        win.toggle_radiometer_segment()
        self.assertEqual(win.radiometer.segment_label, "off")
        self.assertEqual(win.radiometer_segment_btn.cget("text"), "当前段：OFF")
        win.toggle_radiometer_record()
        self.assertFalse(win.radiometer.recording)


class IntegrationPointingExportTests(WindowTestCase):
    def test_export_payload_includes_pointing_when_star_window_open(self):
        import star_ptz_window

        win = self.win
        win.open_integration_window(auto_start=True)
        star = star_ptz_window.open_window(win)
        # Owned by the root, so the WindowTestCase teardown destroys it.
        end = time.perf_counter() + 0.4
        while time.perf_counter() < end:
            star.update()
            time.sleep(0.01)
        star.chart.set_antenna((120.0, 45.0))
        win.update()
        freq = np.linspace(1419.0, 1421.0, 64)
        win.integration_frequency_mhz = freq
        win.integration.add(np.full(64, -60.0, dtype=np.float32), 0.1)
        payload = win._integration_export_payload()
        pointing = payload.get("pointing")
        self.assertIsNotNone(pointing, "export must record where the antenna pointed")
        self.assertAlmostEqual(pointing["az_deg"], 120.0, delta=0.01)
        self.assertAlmostEqual(pointing["el_deg"], 45.0, delta=0.01)
        self.assertTrue(0.0 <= pointing["ra_deg"] < 360.0)
        self.assertTrue(-90.0 <= pointing["dec_deg"] <= 90.0)
        self.assertAlmostEqual(pointing["site_lat_deg"], 25.3183, delta=0.01)

    def test_export_payload_omits_pointing_without_star_window(self):
        win = self.win
        win.open_integration_window(auto_start=True)
        freq = np.linspace(1419.0, 1421.0, 64)
        win.integration_frequency_mhz = freq
        win.integration.add(np.full(64, -60.0, dtype=np.float32), 0.1)
        self.assertNotIn("pointing", win._integration_export_payload())

    def test_doppler_reference_line_follows_antenna_pointing(self):
        import astro_math as am
        from datetime import datetime as _dt, timezone as _tz
        import star_ptz_window

        win = self.win
        win.open_integration_window(auto_start=True)
        star = star_ptz_window.open_window(win)
        end = time.perf_counter() + 0.4
        while time.perf_counter() < end:
            star.update()
            time.sleep(0.01)
        win.integration_frequency_mhz = np.linspace(1419.0, 1421.0, 512)
        win.integration.add(np.full(512, -60.0, dtype=np.float32), 0.1)
        self.assertFalse(win.doppler_line.get_visible())
        star.chart.set_antenna((120.0, 45.0))
        win.update()
        jd = am.julian_day(_dt.now(_tz.utc))
        lst = am.lst_deg(jd, star._site_lon())
        ra, dec = am.alt_az_to_ra_dec(120.0, 45.0, star._site_lat(), lst)
        f_hz, _v, _l, _b = am.local_hydrogen_line(ra, dec, jd)
        win._update_integration_plot()
        self.assertTrue(win.doppler_line.get_visible())
        xdata = win.doppler_line.get_xdata()
        self.assertAlmostEqual(float(xdata[0]), f_hz / 1e6, delta=0.001)


class RfiSettingsSyncTests(WindowTestCase):
    def test_sync_mirrors_vars_into_worker_attributes(self) -> None:
        win = self.win
        win.rfi_excise_var.set(True)
        win.rfi_threshold_var.set("6")
        win.floor_window_var.set("2048")
        win._sync_rfi_settings()
        self.assertTrue(win.rfi_excise_enabled)
        self.assertEqual(win.rfi_excise_threshold_db, 6.0)
        self.assertEqual(win.rfi_excise_window_bins, 2048)

    def test_zero_window_disables_excision(self) -> None:
        win = self.win
        win.rfi_excise_var.set(True)
        win.floor_window_var.set("0")
        win._sync_rfi_settings()
        self.assertFalse(win.rfi_excise_enabled)


class DriverInstallThreadTests(WindowTestCase):
    def test_install_runs_off_the_tk_thread_and_then_starts(self) -> None:
        win = self.win
        win.source_mode_var.set(gui.SOURCE_MODE_LOCAL)
        tk_thread = threading.get_ident()
        seen = {}

        def fake_install(pid):
            seen["thread"] = threading.get_ident()
            seen["pid"] = pid
            return "ok", ""

        started = []
        with mock.patch.object(rtl_sdr_launcher, "query_rtl_devices", return_value=[{"InstanceId": "USB\\VID_0BDA&PID_2838"}]), \
             mock.patch.object(rtl_sdr_launcher, "confirm_install", return_value=True), \
             mock.patch.object(rtl_sdr_launcher, "install_and_wait", side_effect=fake_install), \
             mock.patch.object(win, "_start_receiver_now", side_effect=lambda: started.append(1)):
            win.start_receiver()
            # The install chain hops to a worker thread and back via after();
            # poll for completion instead of a fixed pump that can expire on
            # a loaded machine.
            deadline = time.perf_counter() + 5.0
            while not started and time.perf_counter() < deadline:
                _pump(self.root, 0.1)
        self.assertEqual(seen.get("pid"), "2838")
        self.assertNotEqual(seen.get("thread"), tk_thread)
        self.assertEqual(started, [1])
        self.assertTrue(win._local_driver_checked)
        self.assertFalse(win._starting)

    def test_declined_install_restores_the_run_button(self) -> None:
        win = self.win
        win.source_mode_var.set(gui.SOURCE_MODE_LOCAL)
        with mock.patch.object(rtl_sdr_launcher, "query_rtl_devices", return_value=[{"InstanceId": "USB\\VID_0BDA&PID_2832"}]), \
             mock.patch.object(rtl_sdr_launcher, "confirm_install", return_value=False), \
             mock.patch.object(rtl_sdr_launcher, "install_and_wait") as install:
            win.start_receiver()
            deadline = time.perf_counter() + 5.0
            while win._starting and time.perf_counter() < deadline:
                _pump(self.root, 0.1)
        install.assert_not_called()
        self.assertFalse(win._starting)
        self.assertEqual(str(win.run_button.cget("state")), tk.NORMAL)


class SelftestIsolationTests(unittest.TestCase):
    def test_data_dir_override(self) -> None:
        import app_settings

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"RTL_SDR_DATA_DIR": d}):
            self.assertEqual(str(app_settings.application_directory()), d)
            app_settings.save_source_settings([{"remote_host": "x"}, {}])
            self.assertTrue(os.path.exists(os.path.join(d, app_settings.SOURCE_SETTINGS_NAME)))


if __name__ == "__main__":
    unittest.main()
