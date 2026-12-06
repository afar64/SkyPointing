"""Both receivers must share reset, background and rolling-average contracts."""
from collections import deque
from types import SimpleNamespace
import threading
import os
from unittest import mock

import numpy as np
import pytest

from integration import IFAverageIntegrator,NoncoherentIntegrator,BackgroundReference
from integration_panel import IntegrationPanelMixin as Panel
from rsp1_native_integration import NativeNoncoherentIntegrator


class Value:
    def __init__(self,v):self.v=v
    def get(self):return self.v
    def set(self,v):self.v=v


def config_host():
    h=SimpleNamespace(center_hz=1420200000.,sample_rate_hz=2048000.,analysis_nfft=512,
        bw_var=Value('1.536'),agc_var=Value(False),rtl_agc_var=Value(False),lna_var=Value('0'),
        agc_setpoint_var=Value('-60'),source_mode_var=Value('本地USB'),
        source_host_var=Value(''),source_port_var=Value(''),receiver=None,
        rfi_excise_enabled=False,rfi_excise_threshold_db=8.,rfi_excise_window_bins=64,
        _gain_value=lambda:40.,_ppm_value=lambda:0.,_integration_uses_native_power=lambda:False)
    h._background_config=lambda:Panel._background_config(h)
    return h


@pytest.mark.parametrize('field,new',[('rtl_agc_var',True),('rfi_excise_window_bins',128),('source_mode_var','远程 RTL-TCP')])
def test_background_rejects_each_spectrum_affecting_change(field,new):
    h=config_host();h.rfi_excise_enabled=True;h.background=SimpleNamespace(config=h._background_config())
    if isinstance(getattr(h,field),Value):getattr(h,field).set(new)
    else:setattr(h,field,new)
    assert not Panel._background_config_matches(h)


def test_legacy_reference_cannot_hide_current_ppm_and_rfi_changes():
    h=config_host()
    h.background=SimpleNamespace(config={k:v for k,v in h._background_config().items() if not k.startswith('rfi_') and k!='ppm'})
    h.rfi_excise_enabled=True;h._ppm_value=lambda:12.3
    assert not Panel._background_config_matches(h)


def test_rfi_settings_restart_the_scientific_epoch():
    h=SimpleNamespace(_sync_rfi_settings=mock.Mock(),_reset_analysis_stream=mock.Mock(),
        _update_background_status=mock.Mock(),_update_integration_plot=mock.Mock(),running=False,
        rfi_excise_enabled=False,rfi_excise_threshold_db=8.,rfi_excise_window_bins=64,
        _floor_window_bins=lambda:64,_rfi_threshold_db=lambda:8.,rfi_excise_var=Value(True))
    Panel._on_rfi_settings_changed(h)
    h._reset_analysis_stream.assert_called_once()


def test_display_window_change_with_rfi_off_keeps_scientific_average():
    h=SimpleNamespace(_sync_rfi_settings=mock.Mock(),_reset_analysis_stream=mock.Mock(),
        _update_background_status=mock.Mock(),_update_integration_plot=mock.Mock(),running=False,
        rfi_excise_enabled=False,rfi_excise_threshold_db=8.,rfi_excise_window_bins=64,
        _floor_window_bins=lambda:128,_rfi_threshold_db=lambda:8.,rfi_excise_var=Value(False))
    Panel._on_rfi_settings_changed(h)
    h._reset_analysis_stream.assert_not_called()


def test_background_uses_applied_gain_and_survives_incomplete_bandwidth_draft():
    h=config_host();h.running=True
    h.receiver=SimpleNamespace(gain_db=50.,bandwidth_hz=1536000.,serial='test')
    h._gain_value=lambda:40.;h.bw_var.set('')
    cfg=h._background_config()
    assert cfg['gain_reduction_db']==50.
    assert cfg['bandwidth_hz']==1536000.


@pytest.mark.parametrize('release',['manual','failure'])
def test_stopped_spectrum_keeps_applied_config_when_drafts_are_edited(release):
    from spectrum_window import SpectrumWindow
    h=config_host()
    h.background=SimpleNamespace(config=h._background_config())
    h.running=True
    h.receiver=SimpleNamespace(gain_db=50.,bandwidth_hz=1536000.,serial='test',stop=mock.Mock(),
                               initialized=False,last_error='offline fixture')
    h._stop_analysis_worker=mock.Mock();h._set_running_ui=mock.Mock()
    h._source_diagnostics_snapshot=lambda:SpectrumWindow._source_diagnostics_snapshot(h)
    h._stop_save=mock.Mock();h.status_var=Value('')
    expected=h._background_config()
    if release == 'manual':
        SpectrumWindow.stop_receiver(h)
    else:
        h._show_error_state=mock.Mock();h._update_integration=mock.Mock()
        h.ring_lock=threading.RLock();h.ring_count=0;h._plot_render_time_ms=0
        h.after=mock.Mock();h._update_loop=mock.Mock()
        SpectrumWindow._update_loop(h)
    h.center_hz=1421000000.;h.bw_var.set('');h._gain_value=lambda:40.
    assert h._background_config() == expected
    assert not Panel._background_config_matches(h)


def test_stopped_spectrum_snapshots_non_burst_receiver_diagnostics():
    from spectrum_window import SpectrumWindow
    h = SimpleNamespace(
        receiver=SimpleNamespace(
            center_hz=1420405752.0, sample_rate_hz=2400000.0, initialized=True,
            serial='rtl-test', dropped_chunks=7, samples_published=123456,
            api_samples_total=123456, missing_api_samples=3, reset_events=1,
            overload_events=2, last_error=''
        ),
        center_hz=1420405752.0, sample_rate_hz=2400000.0,
        _last_source_diagnostics=None,
    )
    snapshot = SpectrumWindow._source_diagnostics_snapshot(h)
    assert snapshot['receiver_dropped_blocks'] == 7
    assert snapshot['missing_api_samples'] == 3
    assert snapshot['source_type'] == 'SimpleNamespace'


@pytest.mark.parametrize('native',[False,True])
def test_ifaverage_compatibility_is_rms_groups_then_sliding_amplitude(native):
    kwargs=dict(average_domain='rms_amplitude',native_backend=native)
    if native:kwargs['accumulator_factory']=lambda seconds:NativeNoncoherentIntegrator(seconds,2048000)
    a=IFAverageIntegrator(1,2,**kwargs)
    try:
        a.add(np.zeros(512),.1);a.add(np.full(512,10*np.log10(9)),.1)
        np.testing.assert_allclose(a.average_linear(),4,rtol=1e-6)
        assert a.average_db()[0]==pytest.approx(20*np.log10(2),abs=1e-5)
        a.add(np.full(512,10*np.log10(25)),.1)
        np.testing.assert_allclose(a.average_linear(),16,rtol=1e-6)
        assert a.averaging_metadata()['domain']=='rms_amplitude'
    finally:a.close()


def test_background_zero_scale_is_invalid_instead_of_a_60db_jump():
    b=BackgroundReference(1);b.start({},[]);b.add(np.arange(2.),np.zeros(2),1.,{})
    with pytest.raises(ValueError):b.corrected_db(np.arange(2.),np.ones(2),0)


@pytest.mark.parametrize('text',['0','-1','nan','inf','','201'])
def test_reference_scale_rejects_invalid_input(text):
    from integration import parse_background_ratio
    with pytest.raises(ValueError):parse_background_ratio(text)


def test_reference_scale_preserves_valid_percentage():
    from integration import parse_background_ratio
    assert parse_background_ratio('125') == 1.25


def test_background_incomplete_if_group_is_not_reported_as_finished():
    cfg=dict(averaging_mode='rms_amplitude',intermediate_frames=8,dynamic_groups=2,nfft=512)
    b=BackgroundReference(.1);b.start(cfg,[])
    b.add(np.arange(512.),np.zeros(512),.1,cfg)
    assert not b.capturing and not b.finished and b.reference_linear() is None


def test_background_button_recovers_when_capture_has_no_complete_group():
    cfg=dict(averaging_mode='rms_amplitude',intermediate_frames=8,dynamic_groups=2,nfft=512)
    b=BackgroundReference(.1);b.start(cfg,[])
    h=SimpleNamespace(analysis_lock=threading.RLock(),integration_pending=deque([
        (np.arange(512.),np.zeros(512),512,512)]),integration_window=None,background=b,
        radiometer=SimpleNamespace(recording=False),integration_pending_seen=0,sample_rate_hz=5120.,
        _background_config=lambda:cfg,background_capture_button=mock.Mock(),
        _update_background_status=mock.Mock(),integration=SimpleNamespace(frame_count=0),
        _integration_plot_visible=lambda:False,_update_radiometer_plot=mock.Mock())
    Panel._update_integration(h)
    assert not b.capturing and not b.finished
    h.background_capture_button.configure.assert_called_with(state='normal',text='采集背景')


def test_failed_background_start_preserves_previous_reference():
    b=BackgroundReference(1);b.start({},[]);b.add(np.arange(2.),np.zeros(2),1.,{})
    cfg=dict(averaging_mode='rms_amplitude',intermediate_frames=1,dynamic_groups=50000,nfft=1048576)
    with pytest.raises(ValueError):b.start(cfg,[])
    np.testing.assert_array_equal(b.reference_linear(),np.ones(2))
    assert b.finished and not b.capturing and b.config == {}


def test_ifaverage_background_uses_the_same_rms_group_rule_as_the_target():
    cfg=dict(averaging_mode='rms_amplitude',intermediate_frames=1,dynamic_groups=2,nfft=512)
    b=BackgroundReference(1.);b.start(cfg,[])
    target=IFAverageIntegrator(1,2,average_domain='rms_amplitude')
    try:
        for p in (1.,9.):
            values=np.full(512,10*np.log10(p))
            b.add(np.arange(512.),values,.5,cfg);target.add(values,.5)
        np.testing.assert_allclose(b.reference_linear(),target.average_linear())
        np.testing.assert_allclose(b.corrected_db(np.arange(512.),target.average_linear(),1.)[0],0.,atol=1e-6)
        restored=BackgroundReference();restored.load_json(b.to_json())
        np.testing.assert_allclose(restored.reference_linear(),target.average_linear())
    finally:target.close()


def test_timed_accumulator_resets_count_and_time_on_shape_change():
    a=NoncoherentIntegrator(60);a.add(np.zeros(512),.1);a.add(np.full(1024,10),.1)
    assert a.frame_count==1 and a.elapsed_seconds==.1
    np.testing.assert_allclose(a.average_db(),10)


def test_rtl_restart_at_new_frequency_clears_prior_scientific_average(tmp_path):
    import tkinter as tk
    import spectrum_window as sw
    from app_settings import SOURCE_MODE_REMOTE
    class FakeReceiver:
        continuous_fft=False
        initialized=True
        effective_sample_rate_hz=0.
        serial='fake-only'
        def __init__(self,*a,**kw):pass
        def start(self,**kw):pass
        def stop(self):self.initialized=False
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        root=tk.Tk();root.withdraw();w=sw.SpectrumWindow(root,slot=0,settings={'mode':SOURCE_MODE_REMOTE})
        w.withdraw()
        try:
            w.integration.add(np.zeros(w.analysis_nfft),.5)
            w.last_scientific_receipt=100.
            w.last_scientific_epoch=w.analysis_epoch
            w.freq_var.set('1421.0')
            with mock.patch.object(sw,'RtlSdrReceiver',FakeReceiver),mock.patch.object(w,'_start_analysis_worker'):
                w._start_receiver_now()
            assert w.integration.frame_count==0
            assert w.integration.average_db() is None and w.integration_frequency_mhz is None
            assert w.center_hz==1421000000.
            assert w.last_scientific_receipt is None and w.last_scientific_epoch is None
        finally:w._on_close();root.destroy()


def test_python_and_cpp_hann_psd_match_for_the_same_int16_tone():
    from dsp import compute_hann_psd
    from rsp1_native_integration import NativeSpectrumAverager
    n=8192;fs=2048000
    z=1000*np.exp(2j*np.pi*137*np.arange(n)/n)
    i=np.rint(z.real).astype(np.int16);q=np.rint(z.imag).astype(np.int16)
    frame=(i.astype(np.float32)+1j*q.astype(np.float32))/32512.
    python=compute_hann_psd(frame,fs)
    native=NativeSpectrumAverager(n,1,fs)
    try:cpp,_=next(native.feed(i,q))
    finally:native.close()
    assert np.argmax(python)==np.argmax(cpp)==n//2+137
    peak=np.argmax(cpp)
    np.testing.assert_allclose(python[peak-2:peak+3],cpp[peak-2:peak+3],atol=.001)


def test_native_worker_backpressures_at_128_frames_and_cancels_cleanly():
    import queue,time
    from spectrum_window import SpectrumWindow
    from rsp1_native_receiver import NativeIQBlock
    from dsp import FrequencyAxis
    stop=threading.Event();source=queue.Queue()
    source.put(NativeIQBlock(np.zeros(65536,dtype=np.int16),np.zeros(65536,dtype=np.int16),0,False))
    source.put(NativeIQBlock(np.zeros(65536,dtype=np.int16),np.zeros(65536,dtype=np.int16),65536,False))
    h=SimpleNamespace(receiver=SimpleNamespace(initialized=True,last_error=''),iq_queue=source,
        analysis_stop=stop,analysis_epoch=0,analysis_nfft=512,analysis_average_frames=1,
        sample_rate_hz=2048000.,center_hz=1420200000.,_append_iq=lambda i,q:None,
        rfi_excise_enabled=False,analysis_lock=threading.Lock(),integration_pending=deque(),
        frequency_axis=FrequencyAxis(),analysis_frames=0,analysis_samples=0)
    errors=[]
    def work():
        try:SpectrumWindow._native_analysis_loop(h)
        except Exception as exc:errors.append(exc)
    thread=threading.Thread(target=work);thread.start()
    try:
        deadline=time.monotonic()+2
        while h.analysis_frames<128 and time.monotonic()<deadline:time.sleep(.005)
        time.sleep(.03)
        assert h.analysis_frames==128 and len(h.integration_pending)==128
        assert thread.is_alive()
    finally:stop.set();thread.join(timeout=2)
    assert not thread.is_alive() and not errors
    assert h._analysis_frame_serial == h.integration_pending[-1].analysis_frame_id == 128
