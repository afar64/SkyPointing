"""Pointing lifecycle tests without a Tk window or a physical gimbal."""

import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import star_ptz_window as spw


class TrackingTests(unittest.TestCase):
    def host(self):
        return SimpleNamespace(
            track_var=SimpleNamespace(get=lambda: True), _goto_busy=lambda: False,
            _selected={"name": "target", "ra": 10, "dec": 20},
            _target_azel=lambda sel: (120, 40), _track_below=False,
            _last_track_azel=None, _last_track_attempt=0,
            _goto_state=None, _survey=None, _jog_mask=0,
            _goto_selected=mock.Mock(return_value=False), _log=mock.Mock())

    def test_failed_start_does_not_consume_the_tracking_reference(self):
        host = self.host()
        spw.StarPtzWindow._track_tick(host)
        self.assertIsNone(host._last_track_azel)
        host._goto_selected.return_value = True
        with mock.patch.object(spw.time, "monotonic", return_value=time.monotonic() + 3):
            spw.StarPtzWindow._track_tick(host)
        self.assertEqual(host._goto_selected.call_count, 2)
        self.assertEqual(host._last_track_azel, (120, 40))

    def test_failed_closed_loop_retries_without_waiting_for_sky_drift(self):
        host = self.host()
        host._last_track_azel = (120, 40)
        host._goto_state = {"arrived": False, "message": "读数中断"}
        spw.StarPtzWindow._track_tick(host)
        host._goto_selected.assert_called_once_with(quiet=True)

    def test_selecting_a_new_target_resets_the_reference(self):
        host = self.host()
        host._last_track_azel = (120, 40)
        host._update_target_text = mock.Mock()
        spw.StarPtzWindow._on_sky_select(host, {"name": "nearby", "ra": 11, "dec": 20})
        self.assertIsNone(host._last_track_azel)

    def test_tracking_does_not_compete_with_a_survey_or_manual_jog(self):
        for survey, jog in (({}, 0), (None, 2)):
            with self.subTest(survey=survey, jog=jog):
                host = self.host()
                host._survey, host._jog_mask = survey, jog
                spw.StarPtzWindow._track_tick(host)
                host._goto_selected.assert_not_called()

    def test_a_rejected_target_is_retried_at_the_tracking_cadence(self):
        host = self.host()
        with mock.patch.object(spw.time, "monotonic", return_value=100):
            spw.StarPtzWindow._track_tick(host)
            spw.StarPtzWindow._track_tick(host)
        host._goto_selected.assert_called_once()

    def test_reenabling_tracking_discards_the_old_reference(self):
        host = self.host()
        host._last_track_azel, host._last_track_attempt = (120, 40), 100
        spw.StarPtzWindow._tracking_changed(host)
        self.assertIsNone(host._last_track_azel)
        self.assertEqual(host._last_track_attempt, 0)


class LearnedLimitResetTests(unittest.TestCase):
    def host(self, busy=False):
        return SimpleNamespace(
            _goto_busy=lambda: busy, _jog_mask=0,
            _pan_limits={"low": 191.1, "high": 4.08},
            _cfg={"pan_block_low": 191.1, "pan_block_high": 4.08, "pan_c": 40.95},
            _save_cfg=mock.Mock(), _log=mock.Mock(), _last_track_azel=(120, 40))

    def test_reset_clears_only_learned_limits_and_persists_the_result(self):
        host = self.host()
        spw.StarPtzWindow._reset_pan_limits(host)
        self.assertEqual(host._pan_limits, {"low": None, "high": None})
        self.assertIsNone(host._cfg["pan_block_low"])
        self.assertIsNone(host._cfg["pan_block_high"])
        self.assertEqual(host._cfg["pan_c"], 40.95)
        host._save_cfg.assert_called_once()

    def test_reset_is_refused_while_the_worker_is_using_the_limits(self):
        host = self.host(busy=True)
        spw.StarPtzWindow._reset_pan_limits(host)
        self.assertEqual(host._pan_limits, {"low": 191.1, "high": 4.08})
        host._save_cfg.assert_not_called()


class CalibrationCompletionTests(unittest.TestCase):
    def host(self):
        return SimpleNamespace(
            _goto_was_busy=True, _goto_busy=lambda: False,
            _pending_cal={"name": "anchor", "ra": 10, "dec": 20},
            _goto_state={"arrived": False, "message": "转向取消"},
            ptz=SimpleNamespace(connected=True, latest={"pan": 100, "tilt": 20, "t": time.time()}),
            _target_azel=lambda sel: (120, 40), _apply_calibration=mock.Mock(),
            _pan_limits={"high": None, "low": None}, _cfg={},
            _save_cfg=mock.Mock(), _log=mock.Mock())

    def test_cancelled_or_failed_move_does_not_overwrite_calibration(self):
        host = self.host()
        spw.StarPtzWindow._persist_pan_limits_if_changed(host)
        host._apply_calibration.assert_not_called()
        self.assertIsNone(host._pending_cal)

    def test_arrival_with_stale_feedback_does_not_overwrite_calibration(self):
        host = self.host()
        host._goto_state["arrived"] = True
        host.ptz.latest["t"] -= 10
        spw.StarPtzWindow._persist_pan_limits_if_changed(host)
        host._apply_calibration.assert_not_called()

    def test_encoder_arrival_alone_cannot_complete_calibration(self):
        host = self.host()
        host._goto_state["arrived"] = True
        spw.StarPtzWindow._persist_pan_limits_if_changed(host)
        host._apply_calibration.assert_not_called()
        self.assertIsNone(host._pending_cal)

    def test_rejected_goto_does_not_queue_an_anchor(self):
        host = self.host()
        host._pending_cal = None
        host._ptz_reading = lambda title: host.ptz.latest
        host._calibrated = lambda: True
        host._cfg = dict(pan_c=100, tilt_c=20, az_c=30, el_c=20)
        host._goto_ready = lambda quiet: True
        host.chart = SimpleNamespace(set_selection=mock.Mock())
        host._on_sky_select = mock.Mock()
        host._goto_selected = mock.Mock(return_value=False)
        host._confirm_alignment = lambda *args: False
        with mock.patch.object(spw.messagebox, "askyesno", return_value=True):
            spw.StarPtzWindow._calibrate_on_target(host, {"name": "anchor"}, "标定")
        self.assertIsNone(host._pending_cal)

    def test_manual_calibration_requires_a_fresh_reading(self):
        host = self.host()
        host.ptz.latest["t"] -= 10
        with mock.patch.object(spw.messagebox, "showerror"):
            self.assertIsNone(spw.StarPtzWindow._ptz_reading(host, "标定"))


class SurveyCompletionTests(unittest.TestCase):
    def test_failed_goto_is_not_sampled_as_a_successful_survey_point(self):
        pending = dict(l=10, b=0, kind="on", az=120, el=40, ra=10, dec=20)
        survey = dict(queue=[pending], i=0, phase="goto", goto_sent=True,
                      pending=pending, results=[], dwell=10)
        host = SimpleNamespace(
            _survey=survey, _goto_busy=lambda: False,
            _goto_state={"arrived": False, "message": "云台角度读数中断"},
            _survey_radiometer=lambda: None, spectrum=None,
            survey_var=SimpleNamespace(set=mock.Mock()), _log=mock.Mock())
        spw.StarPtzWindow._survey_tick(host)
        self.assertEqual(survey["phase"], "idle")
        self.assertIsNone(survey["results"][0]["mean_db"])
        self.assertIn("读数中断", survey["results"][0]["note"])

    def test_failed_off_does_not_shift_the_following_pairs(self):
        results = [dict(l=l, b=0, kind=kind, mean_db=value)
                   for l, kind, value in ((10, "on", 10), (15, "off", None),
                                          (20, "on", 20), (25, "off", 2))]
        folder = Path(tempfile.mkdtemp(prefix="ptz_pairs_"))
        host = SimpleNamespace(
            _survey=dict(results=results, dwell=10),
            survey_btn=SimpleNamespace(configure=mock.Mock()),
            survey_var=SimpleNamespace(set=mock.Mock()), _log=mock.Mock(),
            _survey_radiometer=lambda: None, _site_lat=lambda: 25, _site_lon=lambda: 110)
        with mock.patch("app_settings.application_directory", return_value=folder):
            spw.StarPtzWindow._survey_finish(host)
        payload = json.loads(next((folder / "exports").glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(payload["on_off_pairs"], [
            dict(l=20, b=0, on_db=20, off_db=2, diff_db=18)])


class PostStopFeedbackTests(unittest.TestCase):
    def run_limit(self, drift):
        class FeedbackClock(threading.Event):
            def wait(self, timeout=None):
                if gimbal.stopped:
                    gimbal.post_stop_readings += 1
                gimbal.latest = {**gimbal.latest, "t": time.time() + 0.001 * (gimbal.tick + 1)}
                gimbal.tick += 1
                return self.is_set()

        cancel = FeedbackClock()

        class Gimbal:
            pan_speed = tilt_speed = 32
            tick = post_stop_readings = 0
            stopped = False
            latest = {"pan": 120, "tilt": 28.0, "t": time.time()}

            def move(self, mask):
                if self.stopped:
                    cancel.set()     # End after confirming that correction resumed.
                else:
                    # Actual movement precedes the quantized near hold. A
                    # completely frozen motor is no longer accepted as arrival.
                    self.latest = {**self.latest, 'tilt': 28.5, 't': time.time()}

            def stop(self):
                self.stopped = True
                self.latest = {**self.latest, "tilt": 35 if drift else 28.5,
                               "t": time.time() + 0.001 * (self.tick + 1)}

        gimbal = Gimbal()
        host = SimpleNamespace(_events=queue.Queue())
        cal = dict(pan_c=120, tilt_c=30, az_c=120, el_c=30)
        with mock.patch.object(spw.am, "ra_dec_to_alt_az", return_value=(120, 30)), \
                mock.patch("app_settings.application_directory",
                           return_value=Path(tempfile.mkdtemp(prefix="ptz_settle_"))):
            spw.StarPtzWindow._goto_worker(host, gimbal, "target", 0, 0, 25, 110, cal, cancel)
        return host._goto_state, gimbal

    def test_motion_after_stop_is_not_reported_as_arrival(self):
        result, _ = self.run_limit(drift=True)
        self.assertFalse(result["arrived"], result)

    def test_limit_arrival_requires_fresh_feedback_after_stop(self):
        result, gimbal = self.run_limit(drift=False)
        self.assertFalse(result["arrived"], result)
        self.assertIn('未达到', result['message'])


class JogThreadTests(unittest.TestCase):
    def test_worker_uses_speed_captured_on_the_ui_thread(self):
        ptz = SimpleNamespace(connected=True, move=mock.Mock(),
                              latest={'pan':100.,'tilt':10.,'t':time.time()})
        host = SimpleNamespace(
            ptz=ptz, _jog_mask=2, _jog_speed_value=12,
            _jog_speed=mock.Mock(side_effect=RuntimeError("Tk accessed from worker")))
        self.assertTrue(spw.StarPtzWindow._jog_send_once(host))
        self.assertEqual((ptz.pan_speed, ptz.tilt_speed), (12, 12))
        host._jog_speed.assert_not_called()

    def test_failed_send_still_stops_and_reports_through_the_event_queue(self):
        import queue
        ptz = SimpleNamespace(connected=True, stop=mock.Mock())
        host = SimpleNamespace(
            ptz=ptz, _jog_mask=2, _events=queue.Queue(),
            _jog_send_once=mock.Mock(side_effect=OSError("send failed")))
        spw.StarPtzWindow._jog_worker(host)
        ptz.stop.assert_called_once()
        self.assertEqual(host._jog_mask, 0)
        self.assertIn("send failed", host._events.get_nowait())


if __name__ == "__main__":
    unittest.main()
