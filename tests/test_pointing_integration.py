"""Pointing UI/worker/persistence boundaries, always without real hardware."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pointing_model as pm
import ptz_driver as ptd
import star_ptz_window as spw


def measured_points():
    return [dict(pan=p, tilt=t, az=(p+35) % 360, el=t+12)
            for p, t in [(0, 10), (90, 35), (180, 60), (270, 20), (310, 45)]]


def test_snapshot_keeps_the_fitted_geometry_and_is_independent():
    cfg = dict(pan_c=1, tilt_c=2, az_c=3, el_c=4, az_sign=1, el_sign=1,
               pointing_model=pm.fit(measured_points()), pan_drive_sign=-1, tilt_drive_sign=1)
    saved = spw.pointing_snapshot(cfg)
    assert pm.separation(*spw.az_el_from_pan_tilt(saved, 24, 31), 59, 43) < .001
    cfg['pointing_model']['rotation'][0][0] = 8
    assert saved['pointing_model']['rotation'][0][0] != 8
    assert saved['pan_drive_sign'] == -1


def test_reversed_command_polarity_is_separate_from_sky_axis_signs():
    normal = spw.GotoController(drive_signs=(1, 1)).step(10, 10)[0]
    reversed_axes = spw.GotoController(drive_signs=(-1, -1)).step(10, 10)[0]
    assert normal == ptd.CMD_RIGHT | ptd.CMD_UP
    assert reversed_axes == ptd.CMD_LEFT | ptd.CMD_DOWN


def test_inverse_branch_ranking_uses_actual_pan_route_around_a_dead_zone():
    cal = dict(pan_c=0, tilt_c=0, az_c=0, el_c=60, az_sign=1, el_sign=1)
    pan, tilt = spw.reachable_pan_tilt(cal, 85, 70, dict(pan=105, tilt=10), dict(low=100, high=90))
    np.testing.assert_allclose((pan, tilt), (265, 50), atol=1e-7)


def test_sample_removal_is_by_identity_after_another_window_changes_the_list():
    points = [dict(label=label, pan=i, tilt=10, az=20, el=30) for i, label in enumerate('ABCD')]
    cfg = dict(calibration_samples=points, pointing_model={'active': True})
    selected_a, selected_b = points[0], points[1]
    assert spw.remove_calibration_sample(cfg, 'calibration_samples', selected_a)
    assert spw.remove_calibration_sample(cfg, 'calibration_samples', selected_b)
    assert [p['label'] for p in cfg['calibration_samples']] == ['C', 'D']
    assert not spw.remove_calibration_sample(cfg, 'calibration_samples', selected_a)
    assert cfg['pointing_model'] is None


def test_bounded_pan_arc_never_takes_a_shortcut_outside_the_limits(tmp_path):
    gimbal = SimpleNamespace(pan_speed=32, tilt_speed=32,
                             latest=dict(pan=300., tilt=20., t=time.time()), commands=[])
    def move(mask):
        gimbal.commands.append(mask)
        delta = 5 * (bool(mask & ptd.CMD_RIGHT) - bool(mask & ptd.CMD_LEFT))
        newpan = gimbal.latest['pan'] + delta
        assert 30 <= newpan <= 330, f'command would cross the mechanical bound: {newpan}'
        gimbal.latest = dict(gimbal.latest, pan=newpan)
    gimbal.move, gimbal.stop = move, lambda: None
    class Clock(threading.Event):
        def wait(self, timeout=None):
            gimbal.latest = dict(gimbal.latest, t=gimbal.latest['t']+.001)
            return self.is_set()
    host = SimpleNamespace(_events=queue.Queue())
    cal = dict(pan_c=0, tilt_c=0, az_c=0, el_c=0)
    with mock.patch.object(spw.am, 'ra_dec_to_alt_az', return_value=(60, 20)), \
            mock.patch('app_settings.application_directory', return_value=tmp_path):
        spw.StarPtzWindow._goto_worker(host, gimbal, 'bounded', 0, 0, 25, 110, cal, Clock(),
                                      dict(low=30, high=330))
    assert host._goto_state['arrived'], host._goto_state
    assert gimbal.commands[0] & ptd.CMD_LEFT


def test_rerouting_keeps_reversed_encoder_command_polarity(tmp_path):
    gimbal = SimpleNamespace(pan_speed=32, tilt_speed=32,
                             latest=dict(pan=358.5, tilt=20., t=time.time()), commands=[])
    def move(mask):
        gimbal.commands.append(mask)
        # This device's RIGHT command decreases its encoder value.
        delta = .5 * (bool(mask & ptd.CMD_LEFT) - bool(mask & ptd.CMD_RIGHT))
        gimbal.latest = dict(gimbal.latest, pan=(gimbal.latest['pan']+delta) % 360)
    gimbal.move, gimbal.stop = move, lambda: None
    class Clock(threading.Event):
        def wait(self, timeout=None):
            if len(gimbal.commands) > 1500:
                self.set()
            gimbal.latest = dict(gimbal.latest, t=gimbal.latest['t']+.001)
            return self.is_set()
    host = SimpleNamespace(_events=queue.Queue())
    cal = dict(pan_c=0, tilt_c=0, az_c=0, el_c=0, pan_drive_sign=-1)
    with mock.patch.object(spw.am, 'ra_dec_to_alt_az', return_value=(10, 20)), \
            mock.patch('app_settings.application_directory', return_value=tmp_path):
        spw.StarPtzWindow._goto_worker(host, gimbal, 'reverse', 0, 0, 25, 110, cal, Clock(),
                                      dict(low=None, high=359.5))
    assert host._goto_state['arrived'], host._goto_state
    assert gimbal.commands[0] & ptd.CMD_RIGHT


def test_worker_uses_multipt_model_and_reports_model_residual(tmp_path):
    model = pm.fit(measured_points())
    cal = dict(pan_c=0, tilt_c=0, az_c=0, el_c=0, pointing_model=model)
    gimbal = SimpleNamespace(pan_speed=10, tilt_speed=10,
                             latest=dict(pan=24, tilt=31, t=time.time()),
                             move=mock.Mock(), stop=mock.Mock())

    class Clock(threading.Event):
        def wait(self, timeout=None):
            gimbal.latest = dict(gimbal.latest, t=gimbal.latest['t']+.001)
            return self.is_set()

    host = SimpleNamespace(_events=queue.Queue())
    with mock.patch.object(spw.am, 'ra_dec_to_alt_az', return_value=(59, 43)), \
            mock.patch('app_settings.application_directory', return_value=tmp_path):
        spw.StarPtzWindow._goto_worker(host, gimbal, 'independent', 0, 0, 25, 110, cal, Clock())
    assert host._goto_state['arrived'], host._goto_state
    assert '非实测指向精度' in host._goto_state['message']
    gimbal.move.assert_not_called()


def test_model_and_measured_pairs_survive_a_fresh_gui_process(tmp_path):
    cfg = dict(pan_c=1, tilt_c=2, az_c=3, el_c=4, az_sign=1, el_sign=1,
               calibration_samples=measured_points(),
               validation_samples=[dict(pan=24, tilt=31, az=59, el=43, label='held out')],
               pointing_model=pm.fit(measured_points()), pan_drive_sign=-1, tilt_drive_sign=1)
    config_path = tmp_path / 'star_ptz.json'
    config_path.write_text(json.dumps(cfg), encoding='utf-8')
    child = r'''
import json, tkinter as tk
import theme, star_ptz_window as spw
root=tk.Tk(); root.withdraw(); theme.apply(root)
win=spw.open_window(root); root.update()
assert win._cfg['pan_drive_sign'] == -1
assert len(win._cfg['calibration_samples']) == 5
assert len(win._cfg['validation_samples']) == 1
assert win._cfg['pointing_model']['n_points'] == 5
assert '多点待复核' in win.status_var.get()
assert '验证 RMS' in win.cal_points_var.get()
az,el=win._az_el_from_pan_tilt(24,31)
assert abs(az-59)<.001 and abs(el-43)<.001
win._on_close(); root.destroy()
print('FRESH_GUI_RELOAD_OK')
'''
    env = dict(os.environ, RTL_SDR_DATA_DIR=str(tmp_path),
               PYTHONPATH=str(Path(spw.__file__).parent), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', child],
                            env=env, capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'FRESH_GUI_RELOAD_OK' in result.stdout
    recovered = json.loads(config_path.read_text(encoding='utf-8'))
    assert len(recovered['calibration_samples']) == 5
    assert recovered['validation_samples'][0]['label'] == 'held out'
    np.testing.assert_allclose(pm.forward(recovered, 24, 31), (59, 43), atol=.001)
