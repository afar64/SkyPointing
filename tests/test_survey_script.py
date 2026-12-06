from datetime import datetime
from concurrent.futures import Future
import time

import pytest

from survey_script import SurveyInbox, ZONE, atomic_json, catalog, survey_plan


CAL = dict(lat=25.3183, lon=110.4089, pan_c=188.85, tilt_c=32.94,
           az_c=20.568979899681366, el_c=68.27357349040795,
           az_sign=1, el_sign=1, tilt_min=7., tilt_max=65.)
LIMITS = dict(low=10., high=285.)
NIGHT = datetime(2026, 11, 20, 18, 20, tzinfo=ZONE).timestamp()


def test_preview_selects_catalog_star_and_hi_points_within_travel():
    star, = survey_plan(CAL, LIMITS, NIGHT)
    assert star['job']['name'].endswith('(Vega)')
    assert star['pan_deg'] == pytest.approx(109.15, abs=.2)
    assert star['tilt_deg'] == pytest.approx(14.19, abs=.2)
    rows = survey_plan(CAL, LIMITS, NIGHT, mode='hi', count=3)
    assert len({row['job']['name'] for row in rows}) == 3
    assert all(10 < r['pan_deg'] < 285 and 7 < r['tilt_deg'] < 65 for r in rows)


def test_script_rejects_daylight_and_out_of_bounds_feedback():
    with pytest.raises(ValueError, match='太阳仰角'):
        survey_plan(CAL, LIMITS, NIGHT-3600)
    with pytest.raises(ValueError, match='读数'):
        survey_plan(CAL, LIMITS, NIGHT, reading={'pan':152.86,'tilt':79.06})
    with pytest.raises(ValueError, match='保守'):
        survey_plan(CAL, dict(low=None, high=None), NIGHT)


def test_camelopardalis_preview_accepts_measured_zero_tilt_endpoint():
    cal = dict(CAL, pan_c=149.14, tilt_c=35.25,
               az_c=350.78505601235616, el_c=69.60861787253292)
    at = datetime(2026, 11, 20, 21, 53, 58, tzinfo=ZONE).timestamp()
    options = dict(mode='constellation', target='Camelopardalis', duration=1.,
                   reading={'pan': 162.54, 'tilt': 0.})
    with pytest.raises(ValueError, match='读数'):
        survey_plan(cal, LIMITS, at, **options)
    row, = survey_plan(dict(cal, tilt_min=0.), LIMITS, at, **options)
    assert row['pan_deg'] == pytest.approx(183.33, abs=.05)
    assert 0. <= row['tilt_deg'] < 7.
    with pytest.raises(ValueError, match='读数'):
        survey_plan(dict(cal, tilt_min=0.), LIMITS, at,
                    **{**options, 'reading': {'pan': 162.54, 'tilt': -.1}})


def test_hardware_limits_plan_does_not_filter_by_old_encoder_ranges():
    cal = dict(CAL, pan_c=149.14, tilt_c=35.25,
               az_c=350.78505601235616, el_c=69.60861787253292,
               hardware_limits_only=True)
    at = datetime(2026, 11, 20, 21, 53, 58, tzinfo=ZONE).timestamp()
    row, = survey_plan(cal, {'low': 200., 'high': 270.}, at, mode='constellation',
                       target='Camelopardalis', reading={'pan': 162.54, 'tilt': 0.})
    assert row['pan_deg'] < 200.
    assert row['tilt_deg'] < 7.


@pytest.mark.parametrize('target', ['Tarazed', '河鼓三'])
def test_explicit_tarazed_previews_the_correct_star(target):
    live_cal = dict(CAL, pan_c=149.14, tilt_c=35.25,
                    az_c=350.78505601235616, el_c=69.60861787253292)
    at = datetime(2026, 11, 20, 19, 18, tzinfo=ZONE).timestamp()
    row, = survey_plan(live_cal, LIMITS, at, target=target, duration=1.,
                       reading={'pan': 152.34, 'tilt': 15.37})
    assert row['job']['ra_deg'] == pytest.approx(296.565)
    assert row['job']['dec_deg'] == pytest.approx(10.613)
    assert row['pan_deg'] == pytest.approx(56.38, abs=.2)
    assert row['tilt_deg'] == pytest.approx(12.55, abs=.2)
    assert all('(Tarazed)' not in star[0] for star in catalog('bright', None))


def test_stop_preempts_start_and_expired_command_never_dispatches(tmp_path):
    calls = []
    inbox = SurveyInbox(tmp_path, {'pid':1,'session_id':'2'*32},
                        lambda action,fields: calls.append(action) or {})
    start = inbox.path / ('cmd_'+'3'*32+'.request.json')
    stop = inbox.path / ('stop_'+'4'*32+'.request.json')
    atomic_json(start, dict(action='start', expires=time.time()+10.))
    atomic_json(stop, dict(action='stop', expires=time.time()+10.))
    inbox.poll()
    inbox.poll()
    assert calls == ['stop']
    assert not start.exists()
    atomic_json(start, dict(action='start', expires=time.time()-1.))
    inbox.poll()
    assert calls == ['stop'] and not start.exists()


def test_mount_stop_does_not_wait_for_plugin_reply(tmp_path):
    calls = []
    plugin = Future()

    def dispatch(action, fields):
        calls.append(action)
        return plugin if action == 'ifaverage' else {}

    inbox = SurveyInbox(tmp_path, {'pid': 1, 'session_id': '2' * 32}, dispatch)
    try:
        atomic_json(inbox.path / ('cmd_' + '1' * 32 + '.request.json'),
                    dict(action='ifaverage', expires=time.time() + 10))
        inbox.poll()
        assert calls == ['ifaverage'] and not plugin.done()
        atomic_json(inbox.path / ('stop_' + '2' * 32 + '.request.json'),
                    dict(action='mount_stop', expires=time.time() + 10))
        inbox.poll()
        assert calls == ['ifaverage', 'mount_stop'] and not plugin.done()
        plugin.set_result({'plugin': 'complete'})
        inbox.poll()
        assert inbox.pending is None
    finally:
        inbox.close()
