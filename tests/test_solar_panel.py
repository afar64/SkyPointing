"""Solar controller tests with stationary fake feedback, never a real port."""
import os,time
from datetime import datetime,timezone
from types import SimpleNamespace
from unittest import mock
import numpy as np
import pytest
from solar_scan import PointPower,TimedSpectrumFrame
from solar_scan_panel import SolarScanMixin


@pytest.fixture
def offline_plan():
    host = SolarScanMixin()
    host.ptz = host.spectrum = None
    host._cfg = dict(pan_c=177.02, tilt_c=2.25, az_c=138.286096, el_c=34.302517,
                     az_sign=1, el_sign=1, tilt_min=.3, tilt_max=73.5)
    host._pan_limits = dict(low=.5, high=303.3)
    host._site_lat, host._site_lon = lambda: 25.3183, lambda: 110.4089
    values = dict(mode='十字波束', half_x=22, half_y=22, nx=13, ny=13,
                  dwell=10, settle=3, band_low=1419.6, band_high=1420.)
    host.beam_vars = {key: SimpleNamespace(get=lambda v=value: v) for key, value in values.items()}
    host.sharp_backend_var = SimpleNamespace(get=lambda: 'App 接收源')
    return host


def test_calibration_width_uses_saved_geometry_for_both_sun_scans(offline_plan):
    start = datetime.fromisoformat('2026-11-19T12:00:00+08:00').timestamp()
    with pytest.raises(ValueError, match='偏置.*不可达'):
        offline_plan._beam_preflight(offline_plan._beam_spec(), start)
    spec, repeat = offline_plan._beam_calibration_spec(start)
    assert (spec['half_x'], spec['half_y']) == (22, 11)
    assert repeat > start
    for when, reverse in ((start, False), (repeat, True)):
        points = offline_plan._beam_preflight(dict(spec, reverse=reverse), when, encoder_margin=1.)
        assert len(points) == 25
    with pytest.raises(ValueError, match='太阳在地平线下'):
        offline_plan._beam_calibration_spec(start + 8 * 3600)


def test_offline_preflight_applies_pan_limits_on_first_target(offline_plan):
    # With no encoder reading, the first target must still honor the saved arc.
    offline_plan._beam_target = lambda point, utc: (290., 45.)
    with pytest.raises(ValueError, match='第1点.*不可达'):
        offline_plan._beam_preflight(offline_plan._beam_spec(), 0)


def frame_host():
    h=SimpleNamespace(_survey={'type':'solar','phase':'dwell','gate_begin':10.,'gate_end':20.,
        'epoch':3,'power':PointPower(1,2),'rejected':0,'point':{'x_deg':0.,'y_deg':0.},
        'anchor_mono':10.,'anchor_utc':1000.},
        ptz=SimpleNamespace(latest={'pan':50.,'tilt':40.,'t':1005.}),
        _az_el_from_pan_tilt=lambda p,t:(180.,45.),_solar_position=lambda utc:(180.,45.))
    return h


def test_late_processed_old_data_never_becomes_a_new_map_point():
    h=frame_host();f=np.linspace(1,2,8)
    for begin,end,epoch in [(9.,11.,3),(11.,12.,2),(19.,21.,3),(None,None,3)]:
        frame=TimedSpectrumFrame(f,np.zeros(8),8,8,begin,end,epoch)
        SolarScanMixin._beam_frame(h,frame,.01)
    assert h._survey['power'].frames==0


def test_sparse_frame_with_fresh_feedback_is_kept_as_linear_point_power():
    h=frame_host();f=np.linspace(1,2,8)
    with mock.patch('solar_scan_panel.time.monotonic',return_value=15.1),mock.patch('solar_scan_panel.time.time',return_value=1005.1):
        SolarScanMixin._beam_frame(h,TimedSpectrumFrame(f,np.full(8,10.),8,8,15.,15.,3),.0002048)
    assert h._survey['power'].frames==1
    assert h._survey['power'].result()['mean_psd_linear']==10.


def test_stop_disarms_observer_cancels_motion_and_preserves_partial_export():
    h=frame_host();h.spectrum=SimpleNamespace(beam_observer=object())
    h._goto_stop=SimpleNamespace(set=mock.Mock())
    h.ptz.stop=mock.Mock();h._beam_payload=lambda s,status:{'status':status,'results':[]}
    h._beam_render=mock.Mock();h.beam_status_var=SimpleNamespace(set=mock.Mock())
    h._beam_last=None;h._beam_write=mock.Mock()
    SolarScanMixin._beam_stop(h,'stopped')
    assert h._survey is None and h.spectrum.beam_observer is None
    h._goto_stop.set.assert_called_once();h.ptz.stop.assert_called_once()
    assert h._beam_last['status']=='stopped'


def test_receiver_listening_without_recent_fft_cannot_start_motion():
    h=SimpleNamespace(_survey=None,track_var=SimpleNamespace(get=lambda:False),_goto_ready=lambda:True,
        _beam_spec=lambda:{'backend':'app'},
        spectrum=SimpleNamespace(running=True,receiver=SimpleNamespace(initialized=True),
                                 last_scientific_receipt=None),
        ptz=SimpleNamespace(latest={'t':time.time()}))
    with mock.patch('solar_scan_panel.messagebox.showerror') as error:
        assert not SolarScanMixin._beam_start(h)
    assert error.called and h._survey is None


def test_explicit_stop_clears_tracking_intent():
    h=frame_host();h.spectrum=SimpleNamespace(beam_observer=object())
    h._goto_stop=SimpleNamespace(set=mock.Mock());h.ptz.stop=mock.Mock()
    h._beam_payload=lambda s,status:{'status':status,'results':[]};h._beam_render=mock.Mock()
    h.beam_status_var=SimpleNamespace(set=mock.Mock());h._beam_write=mock.Mock()
    h.track_var=SimpleNamespace(set=mock.Mock())
    SolarScanMixin._beam_stop(h,'stopped')
    h.track_var.set.assert_called_once_with(False)


def test_stop_holds_motion_lock_before_cancelling_and_stopping():
    import threading
    h=frame_host();h.spectrum=SimpleNamespace(beam_observer=object())
    h._motion_lock=threading.RLock();cancelled=[]
    h._goto_stop=SimpleNamespace(set=lambda:cancelled.append(True));h.ptz.stop=mock.Mock()
    h._beam_payload=lambda s,status:{'status':status,'results':[]};h._beam_render=mock.Mock()
    h.beam_status_var=SimpleNamespace(set=mock.Mock());h._beam_write=mock.Mock()
    with h._motion_lock:
        worker=threading.Thread(target=lambda:SolarScanMixin._beam_stop(h));worker.start()
        time.sleep(.03)
        was_cancelled_before_move_lock_release=bool(cancelled)
    worker.join(timeout=1)
    assert not was_cancelled_before_move_lock_release and not worker.is_alive()


def test_due_job_never_starts_when_consumed_state_cannot_be_saved():
    job=dict(when=datetime.now(timezone.utc).isoformat(),spec={},status='armed')
    h=SimpleNamespace(_cfg={'solar_scan_job':job},_save_cfg=lambda:False,_beam_job_label=mock.Mock(),
                      _beam_start=mock.Mock(return_value=True))
    SolarScanMixin._beam_schedule_check(h)
    h._beam_start.assert_not_called()


def test_opening_sky_from_another_source_rebinds_only_when_idle():
    import star_ptz_window as sp
    old,new=object(),object()
    sky=SimpleNamespace(winfo_exists=lambda:True,deiconify=lambda:None,lift=lambda:None,focus_force=lambda:None,
        spectrum=old,observatory=False,_survey=None,_log=mock.Mock())
    sky._set_workspace_source=lambda source:sp.StarPtzWindow._set_workspace_source(sky,source)
    with mock.patch.object(sp,'_instance',sky):
        sp.open_window(None,new)
        assert sky.spectrum is new
        sky._survey={'type':'solar'}
        sp.open_window(None,old)
        assert sky.spectrum is new
