import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import star_ptz_window as spw


def replay(monkeypatch, positions, *, move_error=None, stop_error=None, **kwargs):
    cancel = threading.Event()
    class Drive:
        connected = True
        pan_speed = tilt_speed = 32
        reads = 0
        move = Mock(side_effect=move_error)
        stop = Mock(side_effect=stop_error)

        @property
        def latest(self):
            if self.reads == len(positions):
                cancel.set()
            idx = min(self.reads, len(positions) - 1)
            self.reads += 1
            pan, tilt = positions[idx]
            return dict(pan=pan, tilt=tilt, t=time.time()+self.reads*.00001)

    drive = Drive()
    host = SimpleNamespace(_events=queue.Queue(), _motion_lock=threading.RLock())
    monkeypatch.setattr('app_settings.application_directory', Mock(side_effect=OSError))
    monkeypatch.setattr(cancel, 'wait', lambda seconds: cancel.is_set())
    spw.StarPtzWindow._goto_worker(host, drive, 'replay', 0, 0, 0, 0,
        {'hardware_limits_only':True}, cancel, strict_bounds=True,
        target_encoder=(100, 20), coarse_slew=True, **kwargs)
    return drive, host


def test_first_partial_move_write_requests_stop(monkeypatch):
    drive, host = replay(monkeypatch, [(91, 20)]*4, move_error=OSError('partial write'))
    drive.stop.assert_called()
    assert not host._goto_state['arrived']


def test_unconfirmed_stop_latches_fault_and_blocks_new_goto(monkeypatch):
    drive, host = replay(monkeypatch, [(91, 20), (95, 20), (99, 20), (99, 20)],
                         stop_error=OSError('stop failed'))
    assert drive.stop.call_count >= 2
    assert host._mcp_motion_fault
    host.ptz, host._calibrated, host._goto_busy = drive, lambda: True, lambda: False
    assert not spw.StarPtzWindow._goto_ready(host, quiet=True)


def test_drifting_post_stop_samples_are_not_arrival(monkeypatch):
    drive, host = replay(monkeypatch, [(91, 20), (95, 20), (98.1, 20), (98.6, 20),
                                            (99.1, 20), (99.6, 20), (100, 20)])
    drive.stop.assert_called()
    assert not host._goto_state['arrived']


def test_observation_slew_corrects_pose_inside_manual_tolerance(monkeypatch):
    drive, host = replay(monkeypatch, [(99, 19)]*2+[(99.9, 19.9)]*6, tolerance_deg=.25)
    drive.move.assert_called()
    assert host._goto_state['arrived']


def test_celestial_reference_pair_uses_sky_directions_and_same_calibration():
    from ifaverage_rf_cycles import validate_reference_pair

    calibration = {'geometry': {'az_c': 203.774}, 'reference': {'target': 'Sun'}}
    def observation(pan, tilt, ra, dec, *, reference=[296.6, 9.97], cal=calibration):
        return dict(requested_icrs_deg=reference, observation=dict(ra_deg=ra, dec_deg=dec),
                    pose=dict(pan_deg=pan, tilt_deg=tilt), pointing_calibration=cal)

    before = observation(207.27, 18.75, 296.58, 9.9)
    after = observation(208.66, 19.53, 296.73, 10.0)
    validate_reference_pair(before, after)
    with pytest.raises(ValueError, match='missed'):
        validate_reference_pair(before, observation(208.66, 19.53, 297.7, 10.0))
    with pytest.raises(ValueError, match='different pointing calibrations'):
        validate_reference_pair(before, observation(208.66, 19.53, 296.73, 10.0, cal=None))
    with pytest.raises(ValueError, match='same celestial target'):
        validate_reference_pair(before, observation(208.66, 19.53, 296.73, 10.0, reference=None))
    with pytest.raises(ValueError, match='encoder poses'):
        validate_reference_pair({**before, 'requested_icrs_deg':None}, {**after, 'requested_icrs_deg':None})


def test_observation_coordinates_round_trip_sun_calibration_ignores_cached_mapping():
    from datetime import datetime, timezone
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    from pointing_model import inverse, separation

    path = Path(__file__).resolve().parents[1]/'scripts/capture_his2_ifaverage.py'
    spec = spec_from_file_location('capture_his2_ifaverage', path)
    capture = module_from_spec(spec)
    spec.loader.exec_module(capture)
    station = dict(lat=25.3183, lon=110.4089, alt=180.0, pan_c=275.0,
                   tilt_c=12.5, az_c=195.0, el_c=37.0, az_sign=1, el_sign=1)
    when = datetime(2026, 11, 21, 6, 54, tzinfo=timezone.utc)
    target = 299.86815, 40.7339167
    pan, tilt = inverse(station, *capture.horizontal_at(station, target, when))
    pose = dict(pan_deg=pan, tilt_deg=tilt, mapped=dict(az_deg=111., el_deg=11.))
    record = capture.observation_at(station, pose, when)
    assert separation(*target, record['ra_deg'], record['dec_deg']) < 1e-5
