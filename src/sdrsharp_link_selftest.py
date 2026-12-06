"""Frozen App -> real IF Average fixture -> localhost TCP -> fake PTZ, no devices."""
import json,os,socket,subprocess,time,traceback,threading
from pathlib import Path
from types import SimpleNamespace


def run(result_path):
    destination=Path(result_path);runtime=destination.parent/('sharp_link_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,device_test='not_run',data_origin='SIMULATED_IQ_and_PTZ_real_plugin_TCP')
    root=source=sky=process=log=client=None
    feedback_stop=threading.Event();feedback_thread=None
    stop=runtime/'fixture.stop'
    try:
        from sdrsharp_scan import SharpScanClient
        from solar_scan import offset_azel
        from spectrum_window import SpectrumWindow
        from star_ptz_window import StarPtzWindow
        import tkinter as tk
        import theme
        assembly=Path(os.environ['IFAVERAGE_SCAN_FIXTURE_DLL'])
        if not assembly.is_file():raise ValueError('Missing explicit isolated fixture assembly')
        with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
        log=(runtime/'fixture.log').open('w',encoding='utf-8')
        process=subprocess.Popen(['dotnet',str(assembly),'--scan-fixture',str(port),str(stop)],stdout=log,stderr=log,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        client=SharpScanClient(port);until=time.monotonic()+15
        while True:
            try:
                status=client.request('status')
                if status.get('ready'):break
            except (OSError,ValueError):pass
            if time.monotonic()>until:raise AssertionError('IF Average fixture not ready')
            time.sleep(.1)
        theme.configure_matplotlib();theme.enable_dpi_awareness()
        root=tk.Tk();root.withdraw();theme.apply(root)
        source=SpectrumWindow(root,settings={'mode':'本地USB','agc':False});source.withdraw()
        sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3};sky._solar_position=lambda utc:(180.,45.)
        calls=[]
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},
            stop=lambda:calls.append('fake_stop'),close=lambda:None)
        def feedback():
            while not feedback_stop.wait(.04):
                latest=sky.ptz.latest
                latest['t']=time.time()
        feedback_thread=threading.Thread(target=feedback,daemon=True);feedback_thread.start()
        def launch(point):
            az,el=offset_azel(180.,45.,point['x_deg'],point['y_deg'])
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()};calls.append('fake_move')
            sky._goto_state={'arrived':True,'message':'SIMULATED'}
        sky._beam_launch=launch;sky._sharp_client=client;sky._sharp_status=status;sky._sharp_status_at=time.monotonic()
        sky.sharp_gain_confirmed.set(True);sky.sharp_backend_var.set('SDR# IF Average')
        spec=dict(mode='raster',half_x=4.,half_y=4.,nx=3,ny=3,dwell=1.,settle=1.,band_low=1420.2,band_high=1420.25,backend='sdrsharp')
        if not sky._beam_start(spec):raise AssertionError('Linked raster did not start')
        until=time.monotonic()+35
        while sky._survey is not None and time.monotonic()<until:
            sky.ptz.latest['t']=time.time()
            if sky._survey['phase']=='settle':sky._survey['settle_start']-=2
            sky._beam_tick();root.update();time.sleep(.035)
        payload=sky._beam_last
        if sky._survey is not None or payload['status']!='complete':raise AssertionError('Linked scan incomplete: '+str(payload.get('status')))
        if len(payload['results'])!=9 or not all(p['valid'] for p in payload['results']):raise AssertionError('Missing linked pixels')
        if source.running or source.receiver is not None:raise AssertionError('App opened a second receiver')
        if len({p['measurement_point_id'] for p in payload['results']})!=9:raise AssertionError('Point IDs were reused')
        payload['data_origin']=result['data_origin'];sky._beam_export()
        for p in (runtime/'exports').rglob('*.json'):
            d=json.loads(p.read_text(encoding='utf-8'));d['data_origin']=result['data_origin']
            p.write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8')
        result.update(ok=True,points=9,app_receiver_opened=False,actual_dotnet_plugin=True,actual_tcp=True,
            fake_moves=calls.count('fake_move'),effective_seconds=[p['effective_seconds'] for p in payload['results']],
            frame_counts=[p['frame_count'] for p in payload['results']])
    except Exception:result['error']=traceback.format_exc()
    finally:
        feedback_stop.set()
        if feedback_thread is not None:feedback_thread.join(timeout=1)
        if sky is not None:sky._on_close()
        if source is not None:source._on_close()
        if root is not None:root.destroy()
        if client is not None:client.close()
        if process is not None:
            stop.write_text('stop',encoding='utf-8')
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=3)
            result['fixture_exit_code']=process.returncode
            if process.returncode!=0:result['ok']=False
        if log is not None:log.close()
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
