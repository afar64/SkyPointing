"""AD9361 scan contracts: effective exposure, raw spectra and input loss."""
from collections import deque
from types import SimpleNamespace
import threading
from unittest import mock

import numpy as np
import pytest

from integration import BackgroundReference, NoncoherentIntegrator
from integration_panel import IntegrationPanelMixin
from solar_scan import PointPower, TimedSpectrumFrame
from solar_scan_panel import SolarScanMixin


def test_point_spectrum_averages_linear_power_by_effective_exposure():
    power = PointPower(1419., 1420., retain_spectrum=True)
    frequency = np.linspace(1418., 1421., 16)
    power.add(frequency, np.zeros(16), .0002048, {})
    power.add(frequency, np.full(16, 10*np.log10(9)), .0006144, {})
    spectrum = power.spectrum()
    np.testing.assert_array_equal(spectrum['frequency_mhz'], frequency)
    np.testing.assert_allclose(spectrum['mean_psd_linear'], 7.)
    assert spectrum['effective_seconds'] == pytest.approx(.0008192)
    assert spectrum['frame_count'] == 2
    spectrum['mean_psd_linear'][:] = 100.
    np.testing.assert_allclose(power.spectrum()['mean_psd_linear'], 7.)
    assert power.result()['mean_psd_linear'] == pytest.approx(7.)


def test_different_grid_or_nonfinite_spectrum_cannot_pollute_a_point():
    power = PointPower(1., 2., retain_spectrum=True)
    f = np.linspace(0., 3., 16)
    assert power.add(f, np.zeros(16), .01, {})
    assert not power.add(f+.001, np.ones(16), .01, {})
    p = np.zeros(16); p[0] = np.nan
    assert not power.add(f, p, .01, {})
    assert power.result()['frame_count'] == 1
    assert power.spectrum()['effective_seconds'] == .01


def test_finishing_display_integration_does_not_drop_scan_frames():
    frames = [TimedSpectrumFrame(np.linspace(1, 2, 8), np.zeros(8), 8, 8, 10., 10., 1)
              for _ in range(5)]
    observer = mock.Mock()
    host = SimpleNamespace(analysis_lock=threading.Lock(), integration_pending=deque(frames),
        integration_window=None, background=BackgroundReference(), beam_observer=observer,
        radiometer=SimpleNamespace(recording=False), integration_pending_seen=0, sample_rate_hz=800.,
        integration=NoncoherentIntegrator(.005), _update_background_status=mock.Mock(),
        integration_status_var=SimpleNamespace(set=mock.Mock()), _integration_plot_visible=lambda: False)
    IntegrationPanelMixin._update_integration(host)
    assert host.integration.finished and host.integration.frame_count == 1
    assert observer.call_count == 5
    assert not host.integration_pending


def scan_host():
    config = {'capture_mode': 'discontinuous_blocks'}
    source = SimpleNamespace(running=True, analysis_epoch=1, analysis_error='',
        last_scientific_receipt=10., last_scientific_epoch=1,
        _background_config=lambda: config)
    return SimpleNamespace(_survey={'type':'solar', 'external':False, 'epoch':1,
        'config':config, 'site':(25.,110.), 'calibration':{}, 'phase':'move',
        'index':0,'points':[{'x_deg':0.,'y_deg':0.}]},
        spectrum=source, ptz=SimpleNamespace(connected=True, latest={'t':100.,'pan':180.,'tilt':45.}),
        _cfg={}, _site_lat=lambda:25., _site_lon=lambda:110.,
        _beam_stop=mock.Mock(), _beam_launch=mock.Mock(), _log=mock.Mock())


@pytest.mark.parametrize('phase', ['move', 'goto', 'settle', 'dwell', 'drain'])
def test_ad9361_stale_input_stops_before_another_move(phase):
    host = scan_host(); host._survey['phase'] = phase
    with mock.patch('star_ptz_window.pointing_snapshot',return_value={}), \
         mock.patch('solar_scan_panel.time.monotonic',return_value=12.01), \
         mock.patch('solar_scan_panel.time.time',return_value=100.):
        SolarScanMixin._beam_tick(host)
    host._beam_stop.assert_called_once_with('receiver_data_stale')
    host._beam_launch.assert_not_called()


def test_ad9361_worker_failure_stops_even_with_recent_data():
    host = scan_host(); host.spectrum.analysis_error = 'FFT failed'
    with mock.patch('star_ptz_window.pointing_snapshot',return_value={}), \
         mock.patch('solar_scan_panel.time.monotonic',return_value=10.1), \
         mock.patch('solar_scan_panel.time.time',return_value=100.):
        SolarScanMixin._beam_tick(host)
    host._beam_stop.assert_called_once_with('receiver_analysis_failed')
    host._beam_launch.assert_not_called()


def test_point_spectrum_archive_is_readable_without_pickle(tmp_path):
    power = PointPower(1., 2., retain_spectrum=True)
    power.add(np.linspace(1., 2., 8), np.zeros(8), .0002048, {})
    session = {'session_id':'12345', 'index':0, 'power':power}
    with mock.patch('solar_scan_panel.application_directory', return_value=tmp_path):
        metadata = SolarScanMixin._beam_save_spectrum(SimpleNamespace(), session)
    path = tmp_path/'exports'/metadata['point_spectrum_file']
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_allclose(data['mean_psd_linear'], 1.)
        assert float(data['effective_seconds']) == pytest.approx(.0002048)
        assert str(data['power_unit']) == 'dBFS/Hz'
    assert metadata['point_spectrum_sha256']
    assert not list(path.parent.glob('*.tmp'))


@pytest.mark.parametrize('rfi,low,high,message', [
    (True,1421.,1422.,'RFI'),
    (False,1423.,1424.,'接收带宽'),
    (False,1421.,1421.000001,'两个FFT频点'),
])
def test_ad9361_band_and_raw_power_preconditions_prevent_motion(rfi,low,high,message):
    config=dict(capture_mode='discontinuous_blocks',bandwidth_hz=5e6,rfi_excision=rfi)
    source=SimpleNamespace(running=True,receiver=SimpleNamespace(initialized=True),
        last_scientific_receipt=10.,last_scientific_epoch=1,analysis_epoch=1,
        _background_config=lambda:config,center_hz=1420.655751e6,sample_rate_hz=40e6,analysis_nfft=8192)
    host=SimpleNamespace(_survey=None,track_var=SimpleNamespace(get=lambda:False),_goto_ready=lambda:True,
        spectrum=source,ptz=SimpleNamespace(latest={'t':100.}),_beam_preflight=lambda spec:[],
        _beam_open_viewer=mock.Mock())
    with mock.patch('solar_scan_panel.time.monotonic',return_value=10.1), \
         mock.patch('solar_scan_panel.time.time',return_value=100.), \
         mock.patch('solar_scan_panel.messagebox.showerror') as error:
        assert not SolarScanMixin._beam_start(host,dict(backend='app',band_low=low,band_high=high))
    assert message in error.call_args.args[1]
    host._beam_open_viewer.assert_not_called()


@pytest.mark.parametrize('bound',[False,True])
def test_ad9361_launcher_selects_local_backend_and_disarms_only_old_source_job(bound):
    from rtl_realtime_gui import MultiSourceApp
    sky=SimpleNamespace(sharp_backend_var=SimpleNamespace(set=mock.Mock()),
        _cfg={'solar_scan_job':{'status':'armed','when':'2099-01-01T11:30:00+08:00',
            'spec':{'source_mode':'AD9361 UDP'} if bound else {}}},
        _beam_job_label=mock.Mock())
    source=SimpleNamespace(open_star_window=mock.Mock())
    with mock.patch('star_ptz_window._instance',sky):
        MultiSourceApp._open_ad9361_ptz(SimpleNamespace(windows=[source]))
    source.open_star_window.assert_called_once()
    sky.sharp_backend_var.set.assert_called_once_with('App 接收源')
    assert sky._cfg['solar_scan_job']['status']==('armed' if bound else 'needs_rearm_for_ad9361')


def test_saved_ad9361_schedule_cannot_open_a_different_source():
    host=SimpleNamespace(_survey=None,track_var=SimpleNamespace(get=lambda:False),_goto_ready=lambda:True,
        spectrum=SimpleNamespace(source_mode_var=SimpleNamespace(get=lambda:'本地USB')))
    with mock.patch('solar_scan_panel.messagebox.showerror') as error:
        assert not SolarScanMixin._beam_start(host,{'backend':'app','source_mode':'AD9361 UDP'})
    assert 'AD9361' in error.call_args.args[1]


def test_new_ad9361_schedule_spec_keeps_source_binding():
    values=dict(mode='十字波束',half_x='6',half_y='4',nx='3',ny='3',dwell='1',settle='1',
                band_low='1421',band_high='1422')
    host=SimpleNamespace(beam_vars={k:SimpleNamespace(get=lambda v=v:v) for k,v in values.items()},
        sharp_backend_var=SimpleNamespace(get=lambda:'App 接收源'),
        spectrum=SimpleNamespace(source_mode_var=SimpleNamespace(get=lambda:'AD9361 UDP')))
    assert SolarScanMixin._beam_spec(host)['source_mode']=='AD9361 UDP'


def test_packaged_launcher_flag_routes_to_ad9361_ptz_without_opening_hardware():
    import rtl_sdr_launcher
    with mock.patch.dict('os.environ',{},clear=True), \
         mock.patch('sys.argv',['RTL_SDR_Spectrum.exe','--ad9361-ptz']), \
         mock.patch('platform.system',return_value='Windows'), \
         mock.patch('rtl_realtime_gui.main',return_value=0) as gui:
        assert rtl_sdr_launcher.main()==0
    gui.assert_called_once_with(ad9361_ptz=True)
