"""Isolated GUI/controller smoke with explicit simulated point power, no hardware."""
import json,os,time,traceback
from pathlib import Path
from types import SimpleNamespace


def run(result_path):
    destination=Path(result_path);runtime=destination.parent/('solar_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,device_test='not_run',data_origin='SIMULATED_controller_fixture',steps={})
    root=source=sky=None
    try:
        import tkinter as tk
        import numpy as np
        import theme
        theme.configure_matplotlib();theme.enable_dpi_awareness()
        from spectrum_window import SpectrumWindow
        from app_settings import SOURCE_MODE_LOCAL
        from star_ptz_window import StarPtzWindow
        from solar_scan import TimedSpectrumFrame,offset_azel
        root=tk.Tk();root.withdraw();theme.apply(root)
        source=SpectrumWindow(root,settings={'mode':SOURCE_MODE_LOCAL,'agc':False,'center_hz':1421.5e6});source.withdraw()
        source.running=True;source.receiver=SimpleNamespace(initialized=True,serial='SIMULATED',stop=lambda:None)
        source.last_scientific_receipt=time.monotonic()
        source.last_scientific_epoch=source.analysis_epoch
        sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
        sky._cfg.update(pan_c=180.,tilt_c=13.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3}
        sky._solar_position=lambda utc:(180.,45.)
        spec, repeat=sky._beam_calibration_spec(time.time())
        if (spec['half_x'],spec['half_y'])!=(22.,11.):raise AssertionError('preset ignored saved tilt limit')
        if len(sky._beam_preflight(dict(spec,reverse=True),repeat,encoder_margin=1.))!=25:
            raise AssertionError('repeat did not fit limits')
        result['steps']['offline_preset']=dict(horizontal_half_deg=22,vertical_half_deg=11,points_per_pass=25)
        sky._cfg['tilt_c']=45.
        commands=[]
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},
                               stop=lambda:commands.append('fake_stop'),close=lambda:None)
        def launch(point):
            az,el=offset_azel(180.,45.,point['x_deg'],point['y_deg'])
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
            sky._goto_state={'arrived':True,'message':'SIMULATED'}
        sky._beam_launch=launch
        for key,value in dict(half_x='6',half_y='4',nx='3',ny='3',dwell='1',settle='1',band_low='1421',band_high='1422').items():sky.beam_vars[key].set(value)
        spec=sky._beam_spec()
        source.last_scientific_receipt=time.monotonic()
        started=sky._beam_start(spec)
        if not started:raise AssertionError('simulated raster did not start')
        rejected=0
        for _ in range(9):
            sky._beam_tick();sky._beam_tick();s=sky._survey
            if s is None or s['phase']!='settle':raise AssertionError('expected simulated settle phase')
            s['settle_start']-=2;sky._beam_tick()
            if s['phase']!='dwell':raise AssertionError('expected simulated dwell phase')
            now=time.monotonic();s['gate_begin']=now-.05;s['gate_end']=now+.1
            p=s['point'];power=1+5*np.exp(-.5*((p['x_deg']/3)**2+(p['y_deg']/2)**2))
            sky.ptz.latest['t']=time.time();f=np.linspace(1421.,1422.,32)
            old=TimedSpectrumFrame(f,np.full(32,60.),32,32,now-2.,now-2.,source.analysis_epoch)
            sky._beam_frame(old,.5);rejected+=1
            source.integration_pending.append(TimedSpectrumFrame(f,np.full(32,10*np.log10(power)),32,32,now-.01,now-.01,source.analysis_epoch))
            source._update_integration()
            if s['power'].frames!=1:raise AssertionError('fresh frame not accumulated exactly once')
            s['gate_end']=time.monotonic()-.01;sky._beam_tick();s['gate_end']-=1;sky._beam_tick()
        sky._beam_tick()
        payload=sky._beam_last;payload['data_origin']='SIMULATED_controller_fixture'
        if payload['status']!='complete' or len(payload['results'])!=9:raise AssertionError('raster incomplete')
        if not all(p['valid'] for p in payload['results']):raise AssertionError('missing raster pixels')
        if np.argmax([p['mean_psd_linear'] for p in payload['results']])!=4:raise AssertionError('incorrect brightest pixel')
        if payload['rejected_frames']!=rejected:raise AssertionError('old samples accepted')
        sky._beam_export();sky._beam_canvas.draw()
        exported=list((runtime/'exports').glob('solar_beam_*.json'))
        # Explicit label ensures smoke exports cannot masquerade as observations.
        for file in exported:
            value=json.loads(file.read_text(encoding='utf-8'));value['data_origin']='SIMULATED_controller_fixture'
            file.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        if len(list((runtime/'exports').glob('*.csv')))!=1:raise AssertionError('CSV export missing')
        if len(list((runtime/'exports').glob('*.png')))!=1:raise AssertionError('PNG export missing')
        result['steps']['raster']=dict(valid_points=9,brightest_index=4,late_frames_rejected=9,json_csv_png=True)
        # The cross view and width code run against the same recorded fields.
        cross_spec=dict(spec,mode='cross',nx=9,ny=9,half_x=12.,half_y=12.)
        from solar_scan import scan_grid
        cross=[]
        for p in scan_grid('cross',12,12,9,9):
            power=1+5*np.exp(-4*np.log(2)*(np.hypot(p['x_deg'],p['y_deg'])/8)**2)
            cross.append({**p,'mean_actual_x_deg':p['x_deg'],'mean_actual_y_deg':p['y_deg'],
                'mean_psd_linear':float(power),'mean_psd_db':float(10*np.log10(power)),'valid':True})
        sky._beam_last={**payload,'spec':cross_spec,'results':cross,'session_id':payload['session_id']+'_SIM_cross'}
        sky._beam_render();sky._beam_canvas.draw();sky._beam_export()
        result['steps']['cross']=dict(points=len(cross),plot=True)
        sky._cfg['solar_scan_job']=dict(when='2000-01-01T11:30:00+08:00',spec=spec,status='armed')
        sky._beam_schedule_check()
        if sky._cfg['solar_scan_job']['status']!='missed':raise AssertionError('expired job not marked missed')
        sky.ptz.latest['t']=time.time()
        source.last_scientific_receipt=time.monotonic()
        started=sky._beam_start(spec)
        if not started:raise AssertionError('simulated restart did not start')
        sky._stop_all()
        if sky._survey is not None or source.beam_observer is not None or not sky._goto_stop.is_set():
            raise AssertionError('global stop failed to disarm scan')
        result['steps']['global_stop']=True;result['steps']['expired_schedule_did_not_start']=True
        result['ok']=True
    except Exception:result['error']=traceback.format_exc()
    finally:
        if sky is not None:sky._on_close()
        if source is not None:source._on_close()
        if root is not None:root.destroy()
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
