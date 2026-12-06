"""Manual pointing confirmation regressions; no Tk window or PTZ hardware."""

import unittest
from types import SimpleNamespace
from unittest import mock

import star_ptz_window as spw


class PointingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.notices = []
        clock = mock.patch.object(spw.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        confirm = mock.patch.object(spw.messagebox, "askyesno", return_value=True)
        self.confirm = confirm.start()
        self.addCleanup(confirm.stop)
        for name in ("showerror", "showwarning", "showinfo"):
            dialog = mock.patch.object(
                spw.messagebox, name,
                side_effect=lambda title, message, **kwargs: self.notices.append(message))
            dialog.start()
            self.addCleanup(dialog.stop)

    def host(self, calibration="offset"):
        cfg = dict(pan_c=None, tilt_c=None, az_c=None, el_c=None,
                   az_sign=1, el_sign=1, pan_block_low=None, pan_block_high=None)
        if calibration != "none":
            cfg.update(pan_c=100.0, tilt_c=20.0,
                       az_c=120.0 if calibration == "aligned" else 30.0,
                       el_c=40.0 if calibration == "aligned" else 20.0)
        host = SimpleNamespace(
            _cfg=cfg, anchors=[], saved=[], moves=[], logs=[],
            ptz=SimpleNamespace(
                connected=True, latest=dict(pan=100.0, tilt=20.0, t=self.now)),
            chart=SimpleNamespace(az0=155.0, el0=48.0, set_selection=mock.Mock()),
            _selected=dict(name="anchor", ra=10.0, dec=20.0),
            _pending_cal=None, _goto_was_busy=False,
            _goto_state=dict(arrived=True, message="encoder arrived"),
            _goto_busy=lambda: False, _goto_ready=mock.Mock(return_value=True),
            _jog_mask=0, track_var=SimpleNamespace(get=lambda: False), _survey=None,
            cal_mode_var=SimpleNamespace(get=lambda: "单点零偏"),
            _pan_limits=dict(low=None, high=None), _last_ptz=None,
            _on_sky_select=mock.Mock(), status_var=SimpleNamespace(set=mock.Mock()),
            _target_azel=mock.Mock(return_value=(120.0, 40.0)))

        def save():
            host.saved.append(dict(host._cfg))

        def apply(pan, tilt, az, el, source):
            # Capture the persistence boundary without coupling these workflow
            # tests to the calibration model implemented by the main agent.
            anchor = dict(pan_c=pan, tilt_c=tilt, az_c=az, el_c=el)
            host.anchors.append(anchor)
            host._cfg.update(anchor)
            host._save_cfg()

        def goto(quiet=False):
            host.moves.append(dict(host._selected))
            return True

        host._save_cfg = mock.Mock(side_effect=save)
        host._apply_calibration = mock.Mock(side_effect=apply)
        host._goto_selected = mock.Mock(side_effect=goto)
        host._log = mock.Mock(side_effect=host.logs.append)
        host._calibrated = lambda: host._cfg["pan_c"] is not None
        host._ptz_reading = mock.Mock(
            side_effect=lambda title: spw.StarPtzWindow._ptz_reading(host, title))
        host._confirm_alignment = spw.StarPtzWindow._confirm_alignment.__get__(host)
        host._record_alignment = spw.StarPtzWindow._record_alignment.__get__(host)
        return host

    def assert_not_calibrated(self, host, before):
        self.assertEqual(host.anchors, [])
        self.assertEqual(host._cfg, before)
        self.assertEqual(host.saved, [])
        self.assertEqual(host.moves, [])
        self.assertIsNone(host._pending_cal)

    def assert_anchor(self, host, pan, tilt, az, el):
        expected = dict(pan_c=pan, tilt_c=tilt, az_c=az, el_c=el)
        self.assertEqual(host.anchors, [expected])
        self.assertEqual({key: host._cfg[key] for key in expected}, expected)
        self.assertTrue(host.saved, "The accepted anchor must be persisted")
        self.assertEqual({key: host.saved[-1][key] for key in expected}, expected)
        self.assertEqual(host.moves, [])
        self.assertIsNone(host._pending_cal)

    def test_target_decline_preserves_calibration_regardless_of_old_alignment(self):
        for calibration in ("none", "aligned", "offset"):
            with self.subTest(calibration=calibration):
                host = self.host(calibration)
                before = dict(host._cfg)
                self.confirm.reset_mock()
                self.confirm.return_value = False

                spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

                self.assertTrue(self.confirm.called, "Actual alignment needs confirmation")
                self.assert_not_calibrated(host, before)

    def test_target_acceptance_records_current_position_without_starting_a_goto(self):
        for calibration in ("none", "aligned", "offset"):
            with self.subTest(calibration=calibration):
                host = self.host(calibration)
                self.confirm.reset_mock()

                spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

                self.assertTrue(self.confirm.called, "Actual alignment needs confirmation")
                self.assert_anchor(host, 100.0, 20.0, 120.0, 40.0)

    def test_target_uses_feedback_and_sky_coordinates_from_after_confirmation(self):
        host = self.host("none")

        def confirm_alignment(*args, **kwargs):
            self.now += 5.0
            host.ptz.latest = dict(pan=111.5, tilt=31.25, t=self.now)
            host._target_azel.return_value = (132.5, 47.25)
            return True

        self.confirm.side_effect = confirm_alignment

        spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

        self.assert_anchor(host, 111.5, 31.25, 132.5, 47.25)

    def test_target_feedback_expiring_during_confirmation_is_not_applied(self):
        host = self.host("none")
        before = dict(host._cfg)

        def confirm_alignment(*args, **kwargs):
            self.now += spw.READING_STALE_S + 1.0
            return True

        self.confirm.side_effect = confirm_alignment

        spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

        self.assert_not_calibrated(host, before)

    def test_target_respects_feedback_validator_rejection(self):
        host = self.host()
        before = dict(host._cfg)
        host._ptz_reading = mock.Mock(return_value=None)

        spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

        self.assert_not_calibrated(host, before)

    def test_target_below_horizon_does_not_change_calibration(self):
        host = self.host()
        before = dict(host._cfg)
        host._target_azel.return_value = (120.0, -10.0)

        spw.StarPtzWindow._calibrate_on_target(host, host._selected, "标定")

        self.assert_not_calibrated(host, before)

    def test_new_calibration_sample_disables_stale_active_model(self):
        host = self.host()
        host._cfg.update(calibration_samples=[], validation_samples=[],
                         pointing_model={'kind': 'old-model'})
        host.cal_mode_var.get = lambda: '追加多点样本'
        host._refresh_calibration_summary = mock.Mock()

        host._record_alignment(dict(pan=110.0, tilt=25.0, t=self.now),
                               132.0, 45.0, '新校准点')

        self.assertEqual(len(host._cfg['calibration_samples']), 1)
        self.assertIsNone(host._cfg['pointing_model'])
        self.assertTrue(any('重新拟合' in text for text in host.logs))

    def test_finished_goto_discards_pending_anchor_and_requests_actual_alignment(self):
        for arrived, stale in ((True, False), (True, True), (False, False)):
            with self.subTest(arrived=arrived, stale=stale):
                host = self.host()
                before = dict(host._cfg)
                host._goto_was_busy = True
                host._pending_cal = dict(host._selected)
                host._goto_state["arrived"] = arrived
                if stale:
                    host.ptz.latest["t"] -= spw.READING_STALE_S + 1.0
                self.notices.clear()

                spw.StarPtzWindow._persist_pan_limits_if_changed(host)

                self.assert_not_calibrated(host, before)
                self.assertFalse(host._goto_was_busy)
                self.assertTrue(
                    any("对准" in text for text in host.logs + self.notices),
                    "Clearing pending calibration must explain actual alignment is required")

    def test_pending_anchor_removal_keeps_learned_limit_persistence_working(self):
        for pending in (False, True):
            with self.subTest(pending=pending):
                host = self.host()
                before = dict(host._cfg)
                host._goto_was_busy = True
                host._pending_cal = dict(host._selected) if pending else None
                host._pan_limits.update(low=191.1, high=4.08)
                expected = dict(before, pan_block_low=191.1, pan_block_high=4.08)

                spw.StarPtzWindow._persist_pan_limits_if_changed(host)

                self.assertEqual(host.anchors, [])
                self.assertEqual(host._cfg, expected)
                self.assertTrue(host.saved)
                self.assertEqual(host.saved[-1], expected)
                self.assertIsNone(host._pending_cal)
                self.assertEqual(host.moves, [])

    def test_view_center_decline_preserves_calibration(self):
        host = self.host()
        before = dict(host._cfg)
        self.confirm.return_value = False

        spw.StarPtzWindow._calibrate_view_center(host)

        self.assertTrue(self.confirm.called, "Actual alignment needs confirmation")
        self.assert_not_calibrated(host, before)

    def test_view_center_acceptance_records_the_validated_position(self):
        host = self.host()

        spw.StarPtzWindow._calibrate_view_center(host)

        self.assertTrue(self.confirm.called, "Actual alignment needs confirmation")
        self.assert_anchor(host, 100.0, 20.0, 155.0, 48.0)

    def test_view_center_respects_feedback_validator_rejection(self):
        host = self.host()
        before = dict(host._cfg)
        # Raw latest remains valid: bypassing _ptz_reading would write an anchor.
        host._ptz_reading = mock.Mock(return_value=None)

        spw.StarPtzWindow._calibrate_view_center(host)

        self.assert_not_calibrated(host, before)

    def test_view_center_uses_the_validated_reading_instead_of_raw_latest(self):
        host = self.host()
        validated = dict(pan=111.5, tilt=31.25, t=self.now)
        host._ptz_reading = mock.Mock(return_value=validated)

        spw.StarPtzWindow._calibrate_view_center(host)

        self.assert_anchor(host, 111.5, 31.25, 155.0, 48.0)

    def test_view_center_refuses_stale_disconnected_or_missing_feedback(self):
        for failure in ("stale", "disconnected", "missing", "no_ptz"):
            with self.subTest(failure=failure):
                host = self.host()
                before = dict(host._cfg)
                if failure == "stale":
                    host.ptz.latest["t"] -= spw.READING_STALE_S + 1.0
                elif failure == "disconnected":
                    host.ptz.connected = False
                elif failure == "missing":
                    host.ptz.latest = None
                else:
                    host.ptz = None

                spw.StarPtzWindow._calibrate_view_center(host)

                self.assert_not_calibrated(host, before)

    def test_view_center_feedback_expiring_during_confirmation_is_not_applied(self):
        host = self.host()
        before = dict(host._cfg)

        def confirm_alignment(*args, **kwargs):
            self.now += spw.READING_STALE_S + 1.0
            return True

        self.confirm.side_effect = confirm_alignment

        spw.StarPtzWindow._calibrate_view_center(host)

        self.assert_not_calibrated(host, before)


if __name__ == "__main__":
    unittest.main()
