"""Measured motor command dead zone must not become a false pan limit."""
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import ptz_driver as ptd
import star_ptz_window as spw


def test_overshoot_slowdown_does_not_enter_the_measured_deadzone():
    ctl = spw.GotoController(10, min_speeds=(7, 7))
    for error in (2.5, -2.4, 2.2, -1.8, 1.6):
        command, pan_speed, _ = ctl.step(error, 0)
        assert command in (ptd.CMD_RIGHT, ptd.CMD_LEFT)
        assert 7 <= pan_speed <= 10
    assert ctl.step(.5, -.5) == (0, 0, 0)


def test_minimum_speeds_are_per_axis_and_keep_motor_direction():
    ctl = spw.GotoController(32, drive_signs=(-1, 1), min_speeds=(7, 9))
    ctl.step(1.5, 1.5)
    command, pan, tilt = ctl.step(-1.5, -1.5)
    assert command == ptd.CMD_RIGHT | ptd.CMD_DOWN
    assert (pan, tilt) == (7, 9)


def test_requested_maximum_below_measured_start_speed_is_rejected():
    with pytest.raises(ValueError):
        spw.GotoController(5, min_speeds=(7, 7))


def test_minimum_speed_config_is_sanitized_and_reaches_worker_snapshot():
    cfg = spw.sanitize_cfg({'pan_min_speed': 7, 'tilt_min_speed': 7}, {})
    assert (cfg['pan_min_speed'], cfg['tilt_min_speed']) == (7, 7)
    snap = spw.pointing_snapshot(cfg)
    assert (snap['pan_min_speed'], snap['tilt_min_speed']) == (7, 7)
    for bad in (float('nan'), float('inf'), True, -3, 64, '7', 7.2):
        clean = spw.sanitize_cfg({'pan_min_speed': bad, 'tilt_min_speed': bad}, {})
        assert (clean['pan_min_speed'], clean['tilt_min_speed']) == (1, 1)


@pytest.mark.parametrize('mask, minimum', [(ptd.CMD_RIGHT, 7), (ptd.CMD_UP, 9)])
def test_manual_jog_reports_and_uses_the_active_axes_effective_minimum(mask, minimum):
    host = SimpleNamespace(ptz=SimpleNamespace(connected=True), _jog_speed=lambda: 3,
        _jog_mask=0, _jog_thread=SimpleNamespace(is_alive=lambda: True),
        _cfg={'pan_min_speed': 7, 'tilt_min_speed': 9}, _log=mock.Mock())
    spw.StarPtzWindow._jog_press(host, mask)
    assert host._jog_speed_value == minimum
    assert host._jog_mask == mask
    host._log.assert_called_once()


class Motor:
    connected = True
    pan_speed = tilt_speed = 10

    def __init__(self, movable=True):
        self.pan, self.tilt = 100., 10.
        self.movable = movable
        self.commands = []
        self.stops = 0

    @property
    def latest(self):
        return {'pan': self.pan, 'tilt': self.tilt, 't': time.time()}

    def move(self, mask):
        self.commands.append((mask, self.pan_speed, self.tilt_speed))
        if self.movable and self.pan_speed >= 7:
            self.pan += .4 * (bool(mask & ptd.CMD_RIGHT)-bool(mask & ptd.CMD_LEFT))
        if self.movable and self.tilt_speed >= 7:
            self.tilt += .2 * (bool(mask & ptd.CMD_UP)-bool(mask & ptd.CMD_DOWN))

    def stop(self):
        self.stops += 1


def run_worker(tmp_path, motor, target, *, minimum=7, hardware_limits_only=False, **worker_options):
    host = SimpleNamespace(_events=queue.Queue())
    limits = {'low': None, 'high': None}
    cfg = dict(pan_c=100, tilt_c=10, az_c=100, el_c=10,
               az_sign=1, el_sign=1, pan_min_speed=minimum, tilt_min_speed=minimum, hardware_limits_only=hardware_limits_only)
    with mock.patch.object(spw.am, 'ra_dec_to_alt_az', return_value=target), \
         mock.patch.object(spw, 'GOTO_STEP_S', .001), \
         mock.patch.object(spw, 'GOTO_TIMEOUT_S', .5), \
         mock.patch('app_settings.application_directory', return_value=Path(tmp_path)):
        spw.StarPtzWindow._goto_worker(host, motor, 'deadzone regression', 0, 0,
                                     25, 110, cfg, threading.Event(), limits, **worker_options)
    return host, limits


def test_real_worker_crosses_low_speed_deadzone_and_stops_inside_tolerance(tmp_path):
    motor = Motor()
    host, limits = run_worker(tmp_path, motor, (102.5, 12.2))
    assert host._goto_state['arrived'], host._goto_state
    assert abs(motor.pan-102.5) <= spw.GOTO_TOL_DEG
    assert abs(motor.tilt-12.2) <= spw.GOTO_TOL_DEG + 1e-12  # float accumulation at exact 1-degree boundary
    assert all(speed >= 7 for mask, speed, _ in motor.commands if mask & ptd.PAN_MASK)
    assert motor.stops >= 1
    assert limits == {'low': None, 'high': None}


@pytest.mark.parametrize('error', [1.5, 8.0])
def test_fresh_but_frozen_feedback_neither_learns_a_limit_nor_reverses_route(tmp_path, error):
    motor = Motor(movable=False)
    host, limits = run_worker(tmp_path, motor, (100+error, 10))
    assert not host._goto_state['arrived']
    assert limits == {'low': None, 'high': None}
    assert motor.commands
    assert all(not mask & ptd.CMD_LEFT for mask, _, _ in motor.commands)
    assert motor.stops >= 1


@pytest.mark.parametrize('coarse, expected_motion', [(True, False), (False, True)])
def test_ordinary_slew_stops_at_two_degrees_without_relaxing_precise_work(tmp_path, coarse, expected_motion):
    motor = Motor()
    host, _ = run_worker(tmp_path, motor, (101.9, 11.8), coarse_slew=coarse)
    assert host._goto_state['arrived'], host._goto_state
    assert bool(motor.commands) is expected_motion


@pytest.mark.parametrize('movable', [True, False])
def test_ordinary_scripted_slew_does_not_chase_at_four_speed_or_accept_a_stall(tmp_path, movable):
    motor = Motor(movable=movable)
    target = (102.6, 12.7)
    host, limits = run_worker(tmp_path, motor, target, minimum=1, hardware_limits_only=True,
                              strict_bounds=True, script_speed_cap=10, target_encoder=target,
                              coarse_slew=True)
    assert host._goto_state['arrived'] is movable, host._goto_state
    assert motor.commands and motor.stops
    assert limits == {'low': None, 'high': None}
    if movable:
        assert 1.0 < abs(motor.pan - target[0]) <= 2.0
        assert 1.0 < abs(motor.tilt - target[1]) <= 2.0
