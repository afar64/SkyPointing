"""Real localhost HIS1 -> DSP -> solar controller; PTZ and sky are simulated."""
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import threading
import time
import traceback
from types import SimpleNamespace


def require(condition,detail='AD9361 solar validation failed'):
    if not condition:raise AssertionError(detail)


def run(result_path):
    destination=Path(result_path)
    runtime=destination.parent/('ad9361_solar_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True)
    os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,device_test='not_run',data_origin='SIMULATED_HIS1_UDP_and_PTZ',steps={})
    root=source=sky=None
    stop=threading.Event();sender_thread=feedback_thread=None
    state={'amplitude':100.,'errors':[]};commands=[]
    try:
        import numpy as np
        import theme
        theme.configure_matplotlib()
        from app_settings import SOURCE_MODE_AD9361
        from ad9361_receiver import BLOCK_SAMPLES,PER_PACKET,DEFAULT_LO_HZ,DEFAULT_RATE_HZ
        from rtl_realtime_gui import MultiSourceApp
        from solar_scan import offset_azel
        import star_ptz_window
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
        settings=dict(mode=SOURCE_MODE_AD9361,ad9361_protocol='HIS1',ad9361_bind_host='127.0.0.1',ad9361_port=str(port),
            integration_method='定时累计',integration_minutes='0.000001',
            if_intermediate_frames='2',if_dynamic_groups='2')
        (runtime/'source_settings.json').write_text(json.dumps({'slots':[settings,{}]}),encoding='utf-8')
        root=MultiSourceApp(ad9361_ptz=True);root.withdraw();source=root.windows[0];source.withdraw()
        root.update();sky=star_ptz_window._instance;sky.withdraw()
        require(source.source_mode_var.get()==SOURCE_MODE_AD9361,'AD9361 startup selection')
        require(sky.spectrum is source and sky.sharp_backend_var.get()=='App 接收源','local scan backend')
        require(source.receiver is None and sky.ptz is None,'startup must not connect hardware')
        result['steps']['startup']=dict(source='AD9361 UDP',backend='App 接收源',
            receiver_not_autostarted=True,ptz_not_connected=True)
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,
            pan_block_low=.5,pan_block_high=303.3,tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3}
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},
            stop=lambda:commands.append('fake_stop'),close=lambda:None)
        sky._solar_position=lambda utc:(180.,45.)
        def launch(point):
            az,el=offset_azel(180.,45.,point['x_deg'],point['y_deg'])
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
            sky._goto_state={'arrived':True,'message':'SIMULATED'}
            state['amplitude']=100.*np.sqrt(1+8*np.exp(-.5*((point['x_deg']/3)**2+(point['y_deg']/2)**2)))
            commands.append('fake_move')
        sky._beam_launch=launch
        def feedback():
            while not stop.wait(.04):
                latest=sky.ptz.latest;sky.ptz.latest={**latest,'t':time.time()}
        feedback_thread=threading.Thread(target=feedback,daemon=True);feedback_thread.start()
        source.start_receiver();require(source.running,'localhost receiver start')
        source.open_integration_window();source.integration_window.withdraw()
        source.integration_duration_var.set('0.000001');source.start_integration()
        def sender():
            rng=np.random.default_rng(4281)
            try:
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                    block_id=0
                    while not stop.is_set():
                        words=np.rint(rng.normal(0,state['amplitude'],(BLOCK_SAMPLES,2))).clip(-2048,2047).astype('<i2')
                        for start in range(0,BLOCK_SAMPLES,PER_PACKET):
                            # Deliberate partial blocks prove they add no exposure.
                            if block_id%23==22 and start+PER_PACKET>=BLOCK_SAMPLES:continue
                            chunk=words[start:start+PER_PACKET]
                            sock.sendto(struct.pack('<4sIHH',b'HIS1',block_id,start//PER_PACKET,len(chunk))+chunk.tobytes(),
                                        ('127.0.0.1',port))
                        block_id+=1
                        stop.wait(.05)
            except Exception:state['errors'].append(traceback.format_exc())
        sender_thread=threading.Thread(target=sender,daemon=True);sender_thread.start()
        def pump_until(predicate,seconds):
            deadline=time.monotonic()+seconds
            while not predicate() and time.monotonic()<deadline:
                root.update();time.sleep(.005)
            require(predicate(),f'timed out: {getattr(sky,"_beam_last",None)} / {source.analysis_error}')
        pump_until(lambda:source.last_scientific_receipt is not None,5.)
        require(source.integration.finished,'independent display integration completion')
        require(source.last_scientific_receipt is not None,'fresh scientific frame')
        spec=dict(mode='raster',half_x=6.,half_y=4.,nx=3,ny=3,dwell=1.,settle=1.,
                  band_low=DEFAULT_LO_HZ/1e6+.2,band_high=DEFAULT_LO_HZ/1e6+1.,backend='app')
        require(sky._beam_start(spec),'start simulated raster');sky._beam_window.withdraw()
        pump_until(lambda:sky._survey is None,40.)
        payload=sky._beam_last
        payload['data_origin']=result['data_origin']
        require(payload['status']=='complete' and len(payload['results'])==9,'nine complete points')
        require(all(p['valid'] for p in payload['results']),'all nine points valid')
        require(np.argmax([p['mean_psd_linear'] for p in payload['results']])==4,'central power maximum')
        for point in payload['results']:
            require(abs(point['effective_seconds']-point['frame_count']*BLOCK_SAMPLES/DEFAULT_RATE_HZ)<1e-10,'sample exposure')
            require(0<point['effective_duty_cycle']<.05,'wall time not counted as exposure')
            path=runtime/'exports'/point['point_spectrum_file']
            require(hashlib.sha256(path.read_bytes()).hexdigest()==point['point_spectrum_sha256'],'point archive SHA256')
            with np.load(path,allow_pickle=False) as data:
                selected=(data['frequency_mhz']>=spec['band_low'])&(data['frequency_mhz']<=spec['band_high'])
                np.testing.assert_allclose(np.mean(data['mean_psd_linear'][selected]),point['mean_psd_linear'],rtol=1e-10)
        sky._beam_export()
        require(len(list((runtime/'exports').glob('*.csv')))==1,'CSV export')
        require(len(list((runtime/'exports').glob('*.png')))==1,'PNG export')
        telemetry=source.receiver.telemetry()
        require(telemetry['incomplete_blocks']>0 and telemetry['missing_blocks']>0,'partial blocks counted')
        require(not state['errors'],str(state['errors']))
        result['steps']['raster']=dict(valid_points=9,brightest_index=4,
            effective_seconds=sum(p['effective_seconds'] for p in payload['results']),
            independent_display_integration_finished=True,point_spectra=9,json_csv_png=True,
            receiver=telemetry,fake_move_count=commands.count('fake_move'))
        # Stop input after a second scan starts. No fabricated zero map points.
        require(sky._beam_start(spec),'start input-loss scan')
        stop.set();sender_thread.join(timeout=2.)
        # Keep fake encoder feedback fresh independently of the stopped input.
        deadline=time.monotonic()+4.
        while sky._survey is not None and time.monotonic()<deadline:
            sky.ptz.latest={**sky.ptz.latest,'t':time.time()};root.update();time.sleep(.005)
        require(sky._survey is None and sky._beam_last['status']=='receiver_data_stale','stale input stops scan')
        require(source.beam_observer is None,'scan observer released')
        require(len(sky._beam_last['results'])<9,'no fabricated map points')
        sky._beam_last['data_origin']=result['data_origin'];sky._beam_write(sky._beam_last)
        result['steps']['input_loss_stopped_scan']=True
        result['ok']=True
    except Exception:result['error']=traceback.format_exc()
    finally:
        stop.set()
        if sender_thread is not None:sender_thread.join(timeout=2.)
        if feedback_thread is not None:feedback_thread.join(timeout=2.)
        if sky is not None:sky._on_close()
        if source is not None:source._on_close()
        if root is not None:
            try:root.destroy()
            except Exception:pass
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
