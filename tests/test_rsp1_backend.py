"""RSP1 (SDRplay) backend tests: interface parity and GUI wiring.

No SDRplay hardware or API DLL is required; where the DLL would be needed the
test asserts the failure is reported instead of crashing.
"""
import os
import queue
import sys
import tempfile
import time
import tkinter as tk
import unittest

os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_rsp1_"))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

import rsp1_receiver  # noqa: E402
from app_settings import SOURCE_MODE_LOCAL, SOURCE_MODE_REMOTE, SOURCE_MODE_RSP1  # noqa: E402


class Rsp1ReceiverInterfaceTest(unittest.TestCase):
    def test_interface_parity_attributes(self):
        rec = rsp1_receiver.Rsp1Receiver(queue.Queue(maxsize=4))
        for attr in ("iq_queue", "initialized", "dropped_chunks", "overload_events",
                     "gain_change_events", "reset_events", "quadrature_mode_forced",
                     "last_clip_ratio", "last_error", "serial", "tuner_type",
                     "tuner_gain_count", "agc", "gain_db"):
            self.assertTrue(hasattr(rec, attr), f"missing interface attribute {attr}")
        self.assertFalse(rec.initialized)
        self.assertTrue(rec.quadrature_mode_forced, "SDRplay is inherently quadrature")

    def test_start_without_api_reports_clear_error(self):
        rec = rsp1_receiver.Rsp1Receiver(queue.Queue(maxsize=4))

        def no_api():
            raise FileNotFoundError("SDRplay API DLL not found: test stub")

        # Patch the lazy import target inside the receiver's module namespace.
        import sdrplay_api
        original = sdrplay_api.load_api
        sdrplay_api.load_api = no_api
        try:
            with self.assertRaises(Exception):
                rec.start(freq_hz=1420.4e6, fs_hz=2.048e6, bw_hz=1.536e6,
                          agc=False, agc_setpoint=-60, gain_reduction=40, lna_state=0)
        finally:
            sdrplay_api.load_api = original
        self.assertFalse(rec.initialized)
        self.assertIn("SDRplay", rec.last_error)
        self.assertIn("API DLL", rec.last_error)

    def test_parameter_update_needs_running_stream(self):
        rec = rsp1_receiver.Rsp1Receiver(queue.Queue(maxsize=4))
        with self.assertRaises(RuntimeError):
            rec.set_frequency(1420.4e6)
        with self.assertRaises(RuntimeError):
            rec.set_gain(agc=False, agc_setpoint=-60, gain_reduction=40, lna_state=0)

    def test_stream_frame_contract_is_int16_pairs(self):
        # The callback contract: enqueue (int16 i, int16 q) into the queue.
        rec = rsp1_receiver.Rsp1Receiver(queue.Queue(maxsize=2))
        i = np.zeros(16, dtype=np.int16)
        q = np.zeros(16, dtype=np.int16)
        rsp1_receiver.enqueue_latest(rec.iq_queue, (i, q))
        got_i, got_q = rec.iq_queue.get_nowait()
        self.assertEqual(got_i.dtype, np.int16)
        self.assertEqual(got_q.dtype, np.int16)
        self.assertEqual(got_i.size, got_q.size)


class SdrunoConventionsTest(unittest.TestCase):
    def test_rate_lattice_matches_sdruno(self):
        plan = rsp1_receiver.sdruno_rate_plan
        self.assertEqual(plan(2.4e6), (5.0e6, 2, 2.5e6))
        self.assertEqual(plan(2.048e6), (2.0e6, 1, 2.0e6))
        self.assertEqual(plan(1.536e6), (3.0e6, 2, 1.5e6))
        self.assertEqual(plan(0.5e6), (2.0e6, 4, 0.5e6))
        self.assertEqual(plan(0.25e6), (2.0e6, 8, 0.25e6))
        self.assertEqual(plan(8.0e6), (8.0e6, 1, 8.0e6))

    def test_rate_lattice_is_monotone_in_request(self):
        plan = rsp1_receiver.sdruno_rate_plan
        effs = [plan(r * 1e6)[2] for r in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)]
        self.assertEqual(effs, sorted(effs), "effective rate must grow with the request")

    def test_configure_applies_sdruno_conventions(self):
        import ctypes
        import sdrplay_api as api_mod
        dev = api_mod.DevParamsT()
        rx = api_mod.RxChannelParamsT()
        rx.tunerParams.gain.gainVals.min = 20.0
        rx.tunerParams.gain.gainVals.max = 59.0
        params = api_mod.DeviceParamsT()
        params.devParams = ctypes.pointer(dev)
        params.rxChannelA = ctypes.pointer(rx)
        applied = api_mod.configure_device(
            params, 1420.4e6, 5e6, 1.536e6, False, -60, 200, 0, decimation=2
        )
        ch = params.rxChannelA.contents
        # Gain clamped into the device range SDRuno shows.
        self.assertEqual(applied, 59)
        self.assertEqual(ch.tunerParams.gain.gRdB, 59)
        # Automatic DC/IQ correction on (SDRuno default).
        self.assertEqual(ch.ctrlParams.dcOffset.DCenable, 1)
        self.assertEqual(ch.ctrlParams.dcOffset.IQenable, 1)
        # L-band -> Zero-IF; decimation applied.
        self.assertEqual(ch.tunerParams.ifType, api_mod.IF_ZERO)
        self.assertEqual(ch.ctrlParams.decimation.enable, 1)
        self.assertEqual(ch.ctrlParams.decimation.decimationFactor, 2)
        # HF -> Low-IF (SDRuno default for the HF band).
        api_mod.configure_device(params, 7.1e6, 2e6, 1.536e6, False, -60, 40, 0)
        self.assertEqual(params.rxChannelA.contents.tunerParams.ifType, api_mod.IF_LOW)


class Rsp1GuiWiringTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"no display: {exc}")
        self.root.withdraw()
        import rtl_realtime_gui as gui
        self.gui = gui
        self.win = gui.SpectrumWindow(self.root, slot=0, settings={"mode": SOURCE_MODE_RSP1})
        self.root.update()

    def tearDown(self):
        try:
            self.win.destroy()
        finally:
            self.root.destroy()

    def test_rsp1_mode_is_accepted_and_described(self):
        self.assertEqual(self.win.source_mode_var.get(), SOURCE_MODE_RSP1)
        self.assertEqual(self.win._source_description(), "RSP1 (SDRplay)")
        self.assertTrue(self.win.title().endswith("RSP1 (SDRplay)"))

    def test_rtl_only_controls_disabled_in_rsp1_mode(self):
        self.assertEqual(str(self.win.rtl_agc_check.cget("state")), tk.DISABLED)
        self.assertEqual(str(self.win.ppm_spin.cget("state")), tk.DISABLED)
        self.assertEqual(str(self.win.ppm_cal_entry.cget("state")), tk.DISABLED)
        self.assertEqual(str(self.win.ppm_cal_button.cget("state")), tk.DISABLED)
        # Switching back to local RTL re-enables them.
        self.win.source_mode_var.set(SOURCE_MODE_LOCAL)
        self.win._apply_source_mode_state()
        self.assertEqual(str(self.win.rtl_agc_check.cget("state")), tk.NORMAL)
        self.assertEqual(str(self.win.ppm_spin.cget("state")), tk.NORMAL)

    def test_rsp1_mode_skips_the_winusb_driver_gate(self):
        called = []
        self.win._check_local_driver_then_start = lambda: called.append("gate")
        started = []
        self.win._start_receiver_now = lambda: started.append("start")
        self.win.start_receiver()
        self.assertEqual(called, [], "RSP1 mode must not run the RTL WinUSB gate")
        self.assertEqual(started, ["start"])

    def test_local_mode_still_runs_the_driver_gate(self):
        self.win.source_mode_var.set(SOURCE_MODE_LOCAL)
        called = []
        self.win._check_local_driver_then_start = lambda: called.append("gate")
        self.win._start_receiver_now = lambda: called.append("start")
        self.win.start_receiver()
        self.assertEqual(called, ["gate"], "local USB keeps the WinUSB gate")

    def test_settings_snapshot_roundtrips_all_modes(self):
        for mode in (SOURCE_MODE_LOCAL, SOURCE_MODE_REMOTE, SOURCE_MODE_RSP1):
            self.win.source_mode_var.set(mode)
            snap = self.win._slot_settings_snapshot()
            self.assertEqual(snap["mode"], mode)


if __name__ == "__main__":
    unittest.main()
