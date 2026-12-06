from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]

from background_hi_survey import choose_recent, rank_targets, station_reading


def test_most_recent_repeats_replace_previous_scores():
    first = [{'point':'point_01','icrs_deg':[1.,2.],'narrow_rts_lab_r':.91,'midpoint_utc':'2026-11-21T10:00:00Z'},
             {'point':'point_02','icrs_deg':[3.,4.],'narrow_rts_lab_r':.52,'midpoint_utc':'2026-11-21T10:01:00Z'}]
    repeats = [[{'point':'point_01','repeated_r':.75,'repeat_midpoint_utc':'2026-11-21T11:01:00Z'}],
               [{'point':'point_01','repeated_r':.31,'repeat_midpoint_utc':'2026-11-21T11:00:00Z'}]]
    assert [(p['point'],p['r']) for p in choose_recent(first,repeats,.8)] == [('point_02',.52),('point_01',.75)]


def test_outside_targets_are_logged_and_weaker_reachable_goes_first():
    def route(icrs):
        if icrs==[0.,0.]:
            raise ValueError('outside')
        return {'encoder_deg':icrs}
    candidates = [{'point':'point_01','icrs_deg':[0.,0.],'r':.31},
                  {'point':'point_03','icrs_deg':[2.,0.],'r':.60},
                  {'point':'point_02','icrs_deg':[1.,0.],'r':.40}]
    reachable, rejected = rank_targets(candidates, route)
    assert [p['point'] for p in reachable] == ['point_02','point_03']
    assert [(p['point'],p['reason']) for p in rejected] == [('point_01','outside')]


def test_stale_app_and_active_gui_receiver_prevent_worker_access():
    import pytest
    config = {'pan_block_low':12,'pan_block_high':301,'tilt_min':1,'tilt_max':72}
    pointing = dict(connected=True, scan={'phase':'idle'}, calibration={'encoder_limits_deg':
      dict(pan_low=12,pan_high=301,tilt_min=1,tilt_max=72)},
      feedback=dict(pan_deg=32,tilt_deg=16,sampled_at_unix=1.,age_seconds=.1,stale=False))
    status = dict(stale=False,age_seconds=.1,snapshot=dict(pointing=pointing, channels=[dict(state='stopped')]))
    assert station_reading(status,config) == {'pan':32,'tilt':16}
    status['snapshot']['channels'][0]['state'] = 'receiving'
    with pytest.raises(RuntimeError, match='receiver'):
        station_reading(status,config)
    status['snapshot']['channels'][0]['state'] = 'stopped'
    status['stale'] = True
    with pytest.raises(RuntimeError, match='stale'):
        station_reading(status,config)


def test_guard_does_not_lose_own_goto_on_a_still_idle_snapshot(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import background_hi_survey as survey

    readings = [dict(goto_in_progress=False, goto_result={'command_id':'old'}),
                dict(goto_in_progress=True, goto_result=None),
                dict(goto_in_progress=False, goto_result={'command_id':'ours'})]

    class Client:
        async def call_tool(self, name, arguments):
            payload = ({'command_id':'ours'} if name == 'mount_slew_encoder'
                       else {'snapshot':{'pointing':readings.pop(0)}})
            return SimpleNamespace(is_error=False, structured_content=payload)

    allowed = []
    monkeypatch.setattr(survey, 'station_reading', lambda status, config, moving=False: allowed.append(moving))

    async def drive():
        guard = survey.GuardedClient(Client(), {})
        await guard.call_tool('mount_slew_encoder', {'preview':False})
        for _ in range(3):
            await guard.call_tool('app_status', {})
    asyncio.run(drive())
    assert allowed == [True, True, False]


def test_point_export_contains_full_dwell_psd_and_is_idempotent(tmp_path):
    import numpy as np
    from background_hi_survey import export_point

    row = {'role':'point_04', 'radio_readback': {'center_hz':1420655750,'sample_rate_hz':3000000},
           'observation': {'midpoint_utc':'2026-11-21T12:10:00Z'},
           'capture': {'state':'complete','frame_count':175784,'effective_seconds':120.001877,
                       'config':{'nfft':4,'excluded_bins':[2],'dc_removal':True},
                       'mean_power_linear':[1.2e-13, 2.3e-13, 0., 4.7e-13]}}
    target = export_point(tmp_path, row)
    assert target.name == 'point_04_integrated.txt'
    header = target.read_text(encoding='ascii').splitlines()[0]
    assert 'Counts:175784' in header and 'Power:linear_PSD' in header
    np.testing.assert_allclose(np.loadtxt(target, skiprows=1)[:,1], row['capture']['mean_power_linear'], rtol=1e-12, atol=0)
    assert export_point(tmp_path, row) == target
    assert list(tmp_path.iterdir()) == [target]


def test_worker_publishes_before_next_point_and_skips_two_bad_integrations(tmp_path, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager, nullcontext
    from types import SimpleNamespace
    import background_hi_survey as survey

    output = tmp_path/'run'
    (tmp_path/'IFAverageHost.exe').touch()
    candidates = [dict(point=f'point_{i:02d}',icrs_deg=[float(i),2.]) for i in (1,2,3)]
    args = SimpleNamespace(data=tmp_path,pid=1,source=tmp_path/'summary.json',comparison=[],seconds=120.,
                           max_points=3,threshold=.75,start_paused=False,host=tmp_path,output=output,allow_waypoints=False)

    @asynccontextmanager
    async def stdio(_):
        yield object(), object()

    class Session:
        def __init__(self, *_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def initialize(self):
            pass

    captured = []

    async def capture(client, directory, destination, *_, celestial_points, **options):
        point, _ = celestial_points[0]
        captured.append(point)
        if point != 'point_01':
            assert (output/'point_01_integrated.txt').is_file()
        row = dict(role=point,radio_readback={'center_hz':1420655750,'sample_rate_hz':3000000},
                   observation={'midpoint_utc':'2026-11-21T12:10:00Z'},
                   capture=dict(state='complete',frame_count=175784,effective_seconds=120.002,
                                config={'nfft':2,'excluded_bins':[1],'dc_removal':True},mean_power_linear=[1e-13,0.]))
        survey.write_json(destination/f'{point}.json',row)
        if point == 'point_02':
            raise survey.CaptureQualityError('IQ loss')

    monkeypatch.setattr(survey,'station_lock',lambda _: nullcontext())
    monkeypatch.setattr(survey,'status_and_plan',lambda args, selected: ({},{'reachable':selected}))
    monkeypatch.setattr(survey,'stdio_client',stdio)
    monkeypatch.setattr(survey,'ClientSession',Session)
    monkeypatch.setattr(survey,'capture',capture)
    for key in ('RTL_SDR_DATA_DIR','RTL_SDR_IFAVERAGE_HOST_DIR'):
        monkeypatch.setenv(key,'test')
    asyncio.run(survey.run(args,candidates))
    status = survey.read(output/'status.json')
    assert captured == ['point_01','point_02','point_02','point_03']
    assert [row['point'] for row in status['completed']] == ['point_01','point_03']
    assert status['skipped'] == ['point_02']
    assert not (output/'point_02_integrated.txt').exists()
    assert [Path(row['capture']).is_file() for row in status['rejected']] == [True,True]


def test_waypoints_stay_between_current_and_target():
    from background_hi_survey import waypoint_pans
    assert waypoint_pans(12, 100) == []
    assert waypoint_pans(12, 290) == [90,168,246]
    assert waypoint_pans(290, 12) == [212,134,56]


def test_daytime_mode_preserves_solar_clearance_on_slew(monkeypatch):
    from datetime import datetime, timezone
    import pytest
    import background_hi_survey as survey

    config = dict(lat=25., lon=110., pan_c=180., az_c=180., tilt_c=0., el_c=0.,
                  pan_block_low=12., pan_block_high=301., tilt_min=1., tilt_max=72.)
    start = datetime(2026, 11, 22, 4, tzinfo=timezone.utc)
    pose = dict(pan=60., tilt=31.)
    monkeypatch.setattr(survey, 'solar_at', lambda *args: (65., 32.))
    monkeypatch.setattr(survey, 'horizontal_at', lambda *args: (205., 31.))
    with pytest.raises(ValueError, match='Outside night window'):
        survey.predict(config, (), start, pose, 45., allow_waypoints=True)
    with pytest.raises(ValueError, match='slew.*solar'):
        survey.predict(config, (), start, pose, 45., allow_waypoints=True, allow_daylight=True)
    monkeypatch.setattr(survey, 'solar_at', lambda *args: (330., 32.))
    monkeypatch.setattr(survey, 'horizontal_at', lambda *args: (130., 31.))
    result = survey.predict(config, (), start, pose, 45., allow_waypoints=True, allow_daylight=True)
    assert result['encoder_deg'] == pytest.approx((130., 31.))


def test_slew_rejects_crossing_even_when_both_endpoints_clear(monkeypatch):
    from datetime import datetime, timezone
    import pytest
    import background_hi_survey as survey

    config = dict(pan_c=180., az_c=180., tilt_c=0., el_c=0.)
    start = datetime(2026, 11, 22, 4, tzinfo=timezone.utc)
    sun = (180., 10.)
    first, last = (110., 10.), (250., 10.)
    monkeypatch.setattr(survey, 'solar_at', lambda *args: sun)
    assert all(survey.separation(*sun, *survey.forward(config, *pose)) > 60. for pose in (first, last))
    with pytest.raises(ValueError, match='slew.*solar'):
        survey.require_solar_slew_clear(config, first, last, start, 145.)


def test_no_sun_avoidance_allows_solar_target_but_keeps_mount_limits(monkeypatch):
    from datetime import datetime, timezone
    import pytest
    import background_hi_survey as survey

    config = dict(lat=25., lon=110., pan_c=180., az_c=180., tilt_c=0., el_c=0.,
                  pan_block_low=12., pan_block_high=301., tilt_min=1., tilt_max=72.)
    now = datetime(2026, 11, 22, 4, tzinfo=timezone.utc)
    pose = dict(pan=60., tilt=31.)
    monkeypatch.setattr(survey, 'solar_at', lambda *_: (205., 31.))
    monkeypatch.setattr(survey, 'horizontal_at', lambda *_: (205., 31.))
    opts = dict(allow_waypoints=True, allow_daylight=True)
    with pytest.raises(ValueError, match='solar|Sun'):
        survey.predict(config, (), now, pose, 45., **opts)
    result = survey.predict(config, (), now, pose, 45., **opts, sun_avoidance=False)
    assert result['waypoint_pans'] == [138.]
    assert result['encoder_deg'] == pytest.approx((205., 31.))
    monkeypatch.setattr(survey, 'horizontal_at', lambda *_: (305., 31.))
    with pytest.raises(ValueError, match='机械行程'):
        survey.predict(config, (), now, pose, 45., **opts, sun_avoidance=False)
