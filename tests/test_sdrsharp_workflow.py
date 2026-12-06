"""Real compiled IF Average + TCP + Tk scan, synthetic IQ and fake PTZ only."""
import json,os,socket,subprocess,time,threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import tkinter as tk
import pytest

from sdrsharp_scan import SharpScanClient
from solar_scan import offset_azel


def test_real_plugin_tcp_to_solar_raster_does_not_open_a_receiver(tmp_path):
    rootdir=Path(__file__).resolve().parents[1]
    assembly=rootdir/'work/sdrsharp_ptz_20261116/Tests/artifacts/bin/Release/IFAverage.Regression.dll'
    if not assembly.exists():pytest.skip('Build isolated IF Average harness before this integration test')
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    stop=tmp_path/'fixture.stop';log=(tmp_path/'fixture.log').open('w',encoding='utf-8')
    process=subprocess.Popen(['dotnet',str(assembly),'--scan-fixture',str(port),str(stop)],stdout=log,stderr=log,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    client=SharpScanClient(port);root=source=sky=None
    feedback_stop=threading.Event();feedback_thread=None
    try:
        deadline=time.monotonic()+12
        while True:
            try:
                status=client.request('status')
                if status.get('ready'):break
            except (OSError,ValueError):pass
            if time.monotonic()>deadline:raise AssertionError('compiled plugin fixture did not become ready')
            time.sleep(.1)
        with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
            import theme
            from spectrum_window import SpectrumWindow
            from star_ptz_window import StarPtzWindow
            theme.configure_matplotlib();root=tk.Tk();root.withdraw();theme.apply(root)
            source=SpectrumWindow(root,settings={'mode':'本地USB','agc':False});source.withdraw()
            sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
            sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,
                            tilt_min=.3,tilt_max=73.5)
            sky._pan_limits={'low':.5,'high':303.3};sky._solar_position=lambda utc:(180.,45.)
            sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},stop=mock.Mock(),close=mock.Mock())
            def feedback():
                while not feedback_stop.wait(.04):sky.ptz.latest['t']=time.time()
            feedback_thread=threading.Thread(target=feedback,daemon=True);feedback_thread.start()
            def launch(point):
                az,el=offset_azel(180.,45.,point['x_deg'],point['y_deg'])
                sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
                sky._goto_state={'arrived':True,'message':'SIMULATED'}
            sky._beam_launch=launch;sky._sharp_client=client;sky._sharp_status=status;sky._sharp_status_at=time.monotonic()
            sky.sharp_gain_confirmed.set(True);sky.sharp_backend_var.set('SDR# IF Average')
            spec=dict(mode='raster',half_x=4.,half_y=4.,nx=3,ny=3,dwell=1.,settle=1.,band_low=1420.2,band_high=1420.25,backend='sdrsharp')
            assert sky._beam_start(spec)
            deadline=time.monotonic()+35
            while sky._survey is not None and time.monotonic()<deadline:
                sky.ptz.latest['t']=time.time()
                if sky._survey['phase']=='settle':sky._survey['settle_start']-=2
                sky._beam_tick();root.update();time.sleep(.04)
            assert sky._survey is None
            payload=sky._beam_last
            assert payload['status']=='complete',payload['status']
            assert len(payload['results'])==9 and all(p['valid'] for p in payload['results'])
            assert not source.running and source.receiver is None
            assert len({p['measurement_point_id'] for p in payload['results']})==9
            assert all(p['effective_seconds']>0 and p['fft_window']=='rectangular' for p in payload['results'])
            sky._beam_export()
            (tmp_path/'integration_result.json').write_text(json.dumps({'ok':True,'real_dotnet_plugin':True,
                'real_tcp':True,'fake_ptz':True,'device_access':False,'points':9,'results':payload['results']}),encoding='utf-8')
    finally:
        feedback_stop.set()
        if feedback_thread is not None:feedback_thread.join(timeout=1)
        if sky is not None:sky._on_close()
        if source is not None:source._on_close()
        if root is not None:root.destroy()
        client.close();stop.write_text('stop',encoding='utf-8')
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)
        log.close()
    assert process.returncode==0
