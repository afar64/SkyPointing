"""Hardware-free regressions for the consistency review's PTZ findings."""
import json
import queue
import threading
from types import SimpleNamespace
from unittest import mock
import time

import pytest

import star_ptz_window as spw
import ptz_driver as ptd


def test_stop_cancels_survey_before_it_can_start_another_goto():
    survey_stop=mock.Mock()
    h=SimpleNamespace(_survey={'phase':'goto'},_survey_stop=survey_stop,
        _jog_mask=2,_goto_stop=threading.Event(),track_var=SimpleNamespace(get=lambda:False),
        ptz=SimpleNamespace(stop=mock.Mock()),_log=mock.Mock())
    spw.StarPtzWindow._stop_all(h)
    survey_stop.assert_called_once()
    assert h._goto_stop.is_set() and h._jog_mask==0


def test_mcp_emergency_stop_does_not_report_success_on_write_failure():
    from observatory_control import dispatch
    sky = SimpleNamespace(_survey=None, _jog_mask=2, _goto_stop=threading.Event(),
                          track_var=SimpleNamespace(get=lambda: False), _log=mock.Mock(),
                          ptz=SimpleNamespace(stop=mock.Mock(side_effect=OSError('timeout'))))
    sky._stop_all = lambda: spw.StarPtzWindow._stop_all(sky)
    with pytest.raises(RuntimeError, match='timeout.*未确认停稳'):
        dispatch(None, sky, 'mount_stop', {})
    assert sky._goto_stop.is_set() and sky._jog_mask == 0
    assert 'timeout' in sky._mcp_motion_fault


def test_bounded_route_rejects_current_position_outside_legal_arc():
    assert spw.plan_pan_route(204.85,60,47.43,75.3) is None
    assert spw.plan_pan_route(302,2,0,303.81)==pytest.approx(-300)
    assert spw.plan_pan_route(55,30,63.98,45.55) is None


def test_goto_refuses_a_held_manual_command():
    h=SimpleNamespace(ptz=SimpleNamespace(connected=True),_calibrated=lambda:True,
        _goto_busy=lambda:False,_jog_mask=2,_log=mock.Mock())
    assert not spw.StarPtzWindow._goto_ready(h,quiet=True)


def test_manual_command_cannot_compete_with_a_goto():
    h=SimpleNamespace(ptz=SimpleNamespace(connected=True),_goto_busy=lambda:True,
        _jog_mask=0,_survey=None,track_var=SimpleNamespace(get=lambda:False),_log=mock.Mock())
    spw.StarPtzWindow._jog_press(h,ptd.CMD_LEFT)
    assert h._jog_mask==0


@pytest.mark.parametrize('reading',[None,{'pan':100,'tilt':10,'t':0}])
def test_manual_move_requires_fresh_feedback(reading):
    motor=SimpleNamespace(connected=True,latest=reading,move=mock.Mock())
    h=SimpleNamespace(ptz=motor,_jog_mask=ptd.CMD_RIGHT,_jog_speed_value=7,
        _events=SimpleNamespace(put=mock.Mock()),_cfg={},_pan_limits={'low':0,'high':303.8})
    assert not spw.StarPtzWindow._jog_send_once(h)
    motor.move.assert_not_called()


def test_manual_axes_stop_independently_at_configured_limits():
    motor=SimpleNamespace(connected=True,latest={'pan':303.8,'tilt':40,'t':time.time()},move=mock.Mock())
    h=SimpleNamespace(ptz=motor,_jog_mask=ptd.CMD_RIGHT|ptd.CMD_UP,_jog_speed_value=7,
        _events=SimpleNamespace(put=mock.Mock()),_cfg={'tilt_min':0,'tilt_max':74},
        _pan_limits={'low':0,'high':303.8})
    assert spw.StarPtzWindow._jog_send_once(h)
    motor.move.assert_called_once_with(ptd.CMD_UP)


def test_failed_geometry_save_reports_session_only_instead_of_saved(tmp_path):
    h=SimpleNamespace(_cfg={'pan_c':1},_cfg_path=tmp_path/'star_ptz.json',_log=mock.Mock())
    with mock.patch('pathlib.Path.replace',side_effect=PermissionError('test blocked')):
        assert spw.StarPtzWindow._save_cfg(h) is False
    assert not h._cfg_path.exists()
    assert '本次会话' in h._log.call_args.args[0]


def test_tilt_limits_are_included_in_worker_pointing_snapshot():
    cfg=spw.sanitize_cfg({'tilt_min':.3,'tilt_max':73.5},{})
    assert (cfg['tilt_min'],cfg['tilt_max'])==(.3,73.5)
    assert spw.pointing_snapshot(cfg)['tilt_max']==73.5


def test_hardware_limits_manual_and_encoder_preview_ignore_old_bounds():
    from observatory_control import _slew_encoder
    from mount_pulse import _read
    motor = SimpleNamespace(connected=True, latest={'pan': 5., 'tilt': 70., 't': time.time()},
                            move=mock.Mock())
    cfg = spw.sanitize_cfg(dict(tilt_min=7., tilt_max=65., hardware_limits_only=True), {})
    sky = SimpleNamespace(ptz=motor, _cfg=cfg, _pan_limits=dict(low=10., high=303.62),
                          _survey=None, track_var=SimpleNamespace(get=lambda: False),
                          _goto_ready=lambda quiet: True, _jog_mask=ptd.CMD_UP, _jog_speed_value=7)
    assert spw.StarPtzWindow._jog_send_once(sky)
    motor.move.assert_called_once_with(ptd.CMD_UP)
    assert _read(motor, None)['tilt'] == 70.
    preview = _slew_encoder(sky, dict(pan_deg=310., tilt_deg=75., preview=True))
    assert preview['target_deg'] == (310., 75.)
    motor.latest['t'] = 0
    with pytest.raises(TimeoutError):
        _slew_encoder(sky, dict(pan_deg=310., tilt_deg=75., preview=True))
    with pytest.raises(RuntimeError):
        _read(motor, None)


def test_hardware_limits_closed_loop_stays_on_same_pan_turn_and_stops_on_stall(monkeypatch, tmp_path):
    import app_settings

    clock = [100.]
    monkeypatch.setattr(spw, 'time', SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0], strftime=time.strftime))
    monkeypatch.setattr(app_settings, 'application_directory', lambda: tmp_path)

    class Motor:
        pan_speed = tilt_speed = 8
        move = mock.Mock()
        stop = mock.Mock()

        @property
        def latest(self):
            clock[0] += .25
            return dict(pan=302., tilt=70., t=clock[0])

    motor = Motor()
    host = SimpleNamespace(_events=queue.Queue())
    stop = SimpleNamespace(is_set=lambda: False, wait=lambda seconds: None)
    spw.StarPtzWindow._goto_worker(host, motor, 'test', 0., 0., 0., 0.,
        dict(hardware_limits_only=True, tilt_min=7., tilt_max=65.), stop,
        dict(low=10., high=303.62), strict_bounds=True, target_encoder=(2., 70.))
    assert 0 < motor.move.call_count < 20
    assert all(call.args == (ptd.CMD_LEFT,) for call in motor.move.call_args_list)
    motor.stop.assert_called()
    assert not host._goto_state['arrived']
    assert '角度无变化' in host._goto_state['message']


def test_adb_stop_removes_pending_motion_and_runs_before_non_motion():
    driver=ptd.AdbPTZ()
    for _ in range(3):driver.move(ptd.CMD_RIGHT)
    driver.light(True);driver.stop()
    pending=[]
    while not driver._q.empty():pending.append(driver._q.get_nowait()[0])
    assert pending[0]==['stop']
    assert not any(c[0] in ('mvstart','home','pgoto') for c in pending)
def test_in_tolerance_axis_cannot_count_as_repeated_overshoot():
    ctl = spw.GotoController(32)
    ctl.step(2.1, 1.1)
    for pan in (1.9, 1.8, 1.7, 1.6):
        assert not ctl.should_accept(pan, -.1)
        ctl.step(pan, -.1)


def test_slow_but_measurable_convergence_is_not_stalled():
    ctl = spw.GotoController(32)
    for i in range(12):
        resid = 1.8 - .01*i
        assert not ctl.should_accept(resid, 0.)
        ctl.step(resid, 0.)

