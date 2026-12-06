"""Regression tests for serial feedback consumed by the pointing loop."""

import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import ptz_driver as ptd
import star_ptz_window as spw


def dual_reply(pan, tilt):
    p, t = round(pan * 100), round(tilt * 100)
    body = [1, 0x62, p >> 8, p & 255, t >> 8, t & 255]
    return bytes([255, *body, sum(body) & 255])


def axis_reply(command, angle):
    value = round(angle * 100)
    return ptd.frame(1, 0, command, [value >> 8, value & 255])


class SerialFeedbackTests(unittest.TestCase):
    def receive(self, *chunks):
        driver = ptd.PTZ()
        pending = iter(chunks)
        snapshots = []

        def read(size):
            if driver.latest is not None:
                snapshots.append(dict(driver.latest))
            chunk = next(pending, None)
            if chunk is None:
                driver._run = False
                return b""
            return chunk

        driver.ser = SimpleNamespace(read=read)
        driver._run = True
        driver._rx_loop()
        return driver, snapshots

    def test_each_new_packet_advances_the_reported_position(self):
        driver, snapshots = self.receive(dual_reply(100, 10), dual_reply(110, 20),
                                         dual_reply(120, 30))
        self.assertEqual([(r["pan"], r["tilt"]) for r in snapshots],
                         [(100, 10), (110, 20), (120, 30)])
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (120, 30))

    def test_all_packets_in_one_serial_read_are_consumed(self):
        driver, _ = self.receive(dual_reply(100, 10) + dual_reply(110, 20))
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (110, 20))

    def test_fragmented_packet_survives_noise_and_previous_packets(self):
        reply = dual_reply(110, 20)
        driver, _ = self.receive(b"noise" + dual_reply(100, 10) + reply[:5], reply[5:])
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (110, 20))

    def test_tilt_reply_returns_the_tilt_field(self):
        self.assertEqual(ptd.parse_reply(axis_reply(0x5B, 20)), ("tilt", None, 20))

    def test_individual_axes_can_supply_the_initial_position(self):
        driver, _ = self.receive(axis_reply(0x59, 100), axis_reply(0x5B, 20))
        self.assertIsNotNone(driver.latest)
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (100, 20))

    def test_bad_checksum_is_skipped_before_the_next_valid_packet(self):
        corrupt = bytearray(dual_reply(100, 10))
        corrupt[-1] ^= 1
        driver, _ = self.receive(corrupt + dual_reply(110, 20))
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (110, 20))

    def test_noise_cannot_refresh_an_old_position_timestamp(self):
        with mock.patch.object(ptd.time, "time", side_effect=[100]):
            driver, _ = self.receive(dual_reply(100, 10), b"noise", b"more noise")
        self.assertEqual(driver.latest["t"], 100)

    def test_out_of_range_feedback_cannot_replace_the_last_pose(self):
        driver, _ = self.receive(dual_reply(219.02, 22.84), dual_reply(629.19, 627),
                                 axis_reply(0x5B, 627))
        self.assertEqual((driver.latest['pan'], driver.latest['tilt']), (219.02, 22.84))

    def test_out_of_range_feedback_does_not_hide_the_next_valid_packet(self):
        response = dual_reply(629.19, 627) + dual_reply(219.02, 22.84)
        self.assertEqual(ptd.parse_reply(response), ('both', 219.02, 22.84))

    def test_one_fresh_axis_does_not_hide_the_other_axes_stale_reading(self):
        with mock.patch.object(ptd.time, "time", side_effect=[100, 110]):
            driver, _ = self.receive(dual_reply(100, 10), axis_reply(0x59, 110))
        self.assertEqual((driver.latest["pan"], driver.latest["tilt"]), (110, 10))
        self.assertEqual(driver.latest["t"], 100)


class SerialClosedLoopTests(unittest.TestCase):
    def test_wire_feedback_drives_two_axes_to_the_target_without_false_limits(self):
        class GimbalSerial:
            def __init__(self):
                self.pan, self.tilt = 100.0, 10.0
                self.mask, self.speeds = 0, (0, 0)
                self.last = time.monotonic()
                self.done = threading.Event()
                self.lock = threading.Lock()

            def read(self, size):
                self.done.wait(0.025)
                with self.lock:
                    now = time.monotonic()
                    dt, self.last = now - self.last, now
                    self.pan += dt * self.speeds[0] / 4 * (
                        bool(self.mask & ptd.CMD_RIGHT) - bool(self.mask & ptd.CMD_LEFT))
                    self.tilt += dt * self.speeds[1] / 4 * (
                        bool(self.mask & ptd.CMD_UP) - bool(self.mask & ptd.CMD_DOWN))
                    return dual_reply(self.pan, self.tilt)

            def write(self, data):
                with self.lock:
                    self.mask, self.speeds = data[3], (data[4], data[5])
                return len(data)

            def flush(self):
                pass

            def close(self):
                self.done.set()

        driver = ptd.PTZ()
        serial = GimbalSerial()
        driver.ser, driver._run = serial, True
        receiver = threading.Thread(target=driver._rx_loop, daemon=True)
        receiver.start()
        host = SimpleNamespace(_events=queue.Queue())
        cal = dict(pan_c=100, tilt_c=10, az_c=120, el_c=15, az_sign=1, el_sign=1)
        limits = {"low": None, "high": None}
        with mock.patch.object(spw.am, "ra_dec_to_alt_az", return_value=(130, 25)), \
                mock.patch.object(spw, "GOTO_STEP_S", 0.025), \
                mock.patch.object(spw, "GOTO_TIMEOUT_S", 8), \
                mock.patch("app_settings.application_directory",
                           return_value=Path(tempfile.mkdtemp(prefix="ptz_wire_test_"))):
            try:
                spw.StarPtzWindow._goto_worker(host, driver, "wire test", 0, 0,
                                               25, 110, cal, threading.Event(), limits)
            finally:
                driver.close()
                receiver.join(timeout=1)
        self.assertTrue(host._goto_state["arrived"], host._goto_state)
        self.assertLessEqual(abs(serial.pan - 110), spw.GOTO_TOL_DEG + 0.05)
        self.assertLessEqual(abs(serial.tilt - 20), spw.GOTO_TOL_DEG + 0.05)
        self.assertEqual(serial.mask, 0)
        self.assertEqual(limits, {"low": None, "high": None})

if __name__ == "__main__":
    unittest.main()
