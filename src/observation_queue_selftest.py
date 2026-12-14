"""Packaged observation queue smoke: synthetic IQ, simulated PTZ, actual DLL."""
from datetime import datetime,timezone
import hashlib,json,os,time,traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tkinter as tk
import numpy as np


def run(result_path):
    destination=Path(result_path).resolve();destination.parent.mkdir(parents=True,exist_ok=True)
    runtime=Path(os.environ.get('RTL_SDR_QUEUE_SELFTEST_DATA',str(destination.parent/('queue_simulated_'+str(time.time_ns()))))).resolve()
    runtime.mkdir(parents=True,exist_ok=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    phase=os.environ.get('RTL_SDR_QUEUE_SELFTEST_PHASE','run')
    report=dict(ok=False,data_origin='SIMULATED_IQ_AND_PTZ',actual_IFAverage_DLL=True,
        physical_ptz_test='not_run',receiver_hardware_test='not_run',runtime_directory=str(runtime),phase=phase)
    root=source=sky=None
    try:
        import astro_math as am
        import theme
        from app_settings import SOURCE_MODE_REMOTE
        from ifaverage_plugin import IFAveragePlugin
        from observation_scheduler import ObservationJob
        from rtl_sdr_receiver import IQSampleBlock
        from spectrum_window import SpectrumWindow
        from star_ptz_window import StarPtzWindow
        theme.configure_matplotlib();root=tk.Tk();root.withdraw();theme.apply(root)
        source=SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_REMOTE,fs_mhz='2.5',bw_mhz='2',agc=False));source.withdraw()
        source.running=True;source.receiver=SimpleNamespace(initialized=True,serial='SIMULATED_ONLY',stop=lambda:None)
        settings=runtime/'ifaverage_settings/channel_0';settings.mkdir(parents=True,exist_ok=True)
        (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\nUnlimitedAverage True\n',encoding='utf-8')
        bridge=IFAveragePlugin(hidden=True);source.ifaverage_plugin=bridge;bridge.start()
        sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3};sky._save_cfg()
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},stop=lambda:None,close=lambda:None)
        calibration_hash=hashlib.sha256((runtime/'star_ptz.json').read_bytes()).hexdigest()
        sky._open_observation_queue();sky._observation_window.withdraw();q=sky._queue_model();adapter=sky._observation_adapter
        moves=[]
        def slew(job):
            az,el=adapter.geometry(job,time.time());moves.append(job.name)
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()};sky._goto_state={'arrived':True,'message':'SIMULATED_ONLY'}
        adapter.slew=slew
        n=8192;angle=2*np.pi*37*np.arange(n)/n
        i=np.rint(200*np.cos(angle)+700).astype(np.int16);qq=np.rint(200*np.sin(angle)-500).astype(np.int16);index=0
        def pump():
            nonlocal index
            source.last_scientific_receipt=time.monotonic();source.last_scientific_epoch=source.analysis_epoch
            sky.ptz.latest['t']=time.time()
            if bridge.ready:
                bridge.submit(IQSampleBlock(i,qq,index*n),source.analysis_epoch,source.center_hz,source.sample_rate_hz,burst=True);index+=1
            root.update();sky._queue_tick();time.sleep(.02)
        end=time.monotonic()+15
        while bridge.ready is None and time.monotonic()<end:pump()
        if not bridge.ready:raise RuntimeError(bridge.status_text)
        for _ in range(10):pump()
        if phase=='script':
            from concurrent.futures import ThreadPoolExecutor
            from rtl_realtime_gui import MultiSourceApp
            from survey_script import SurveyInbox, rpc
            from observation_queue_panel import AppObservationAdapter
            app=root;app.observatory=sky;app.windows=[source]
            app._survey_command=lambda *a:MultiSourceApp._survey_command(app,*a)
            inbox=SurveyInbox(runtime,{'pid':os.getpid(),'session_id':'1'*32},app._survey_command)
            app.survey_inbox = inbox
            def exchange(action,**fields):
                with ThreadPoolExecutor(max_workers=1) as client:
                    future=client.submit(rpc,inbox.path,action,**fields)
                    while not future.done():inbox.poll();pump()
                    reply=future.result()
                if not reply['ok']:raise AssertionError(reply)
                return reply
            def simulated_slew(self,job):
                az,el=self.geometry(job,time.time());moves.append(job.name)
                sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
                sky._goto_state={'arrived':True,'message':'SIMULATED_ONLY'}
            original_path=q.path
            q.persist();original=original_path.read_bytes()
            with patch('survey_script.night_at',return_value=True),patch.object(AppObservationAdapter,'slew',simulated_slew):
                initial=exchange('status')
                started=exchange('start',count=2,duration=1.,mode='hi')
                q=sky._observation_engine
                end=time.monotonic()+30
                while q.active and time.monotonic()<end:pump()
                final=exchange('status')
                if initial['state']!='idle' or final['state']!='complete' or len(moves)!=2:
                    raise AssertionError((initial,final,moves))
                for row in q.jobs:
                    data=json.loads((runtime/row['result']['file']).read_text(encoding='utf-8'))
                    if np.argmax(data['plugin_point']['mean_power_linear'])!=n//2+37:
                        raise AssertionError('Actual plugin tone bin mismatch')
                if original_path.read_bytes()!=original:raise AssertionError('Script modified manual queue')
                exchange('start',count=1,duration=15.,mode='hi')
                stopped=exchange('stop')
                if stopped['state']!='stopped' or sky._survey is not None:
                    raise AssertionError(stopped)
            report.update(script_start_status_stop=True,two_targets_saved=True,manual_queue_unchanged=True,
                          script_plan=started['plan'],results=[r['result'] for r in q.jobs])
        elif phase=='restore':
            if q.state!='paused' or q.index!=2:raise AssertionError(('restore state',q.state,q.index))
            for _ in range(10):pump()
            if moves:raise AssertionError('Restoration caused an automatic move')
            for row in q.jobs[:2]:adapter.validate_result(row['result'])
            report.update(restored_without_motion=True,completed_jobs_retained=2)
        else:
            jd=am.julian_day(datetime.now(timezone.utc));lst=am.lst_deg(jd,sky._site_lon())
            for az in (180.,181.):
                ra,dec=am.alt_az_to_ra_dec(az,45.,sky._site_lat(),lst)
                q.add(ObservationJob('SIMULATED target '+str(az),ra,dec,duration=1,settle=1))
            sky._queue_start();end=time.monotonic()+25
            while q.active and time.monotonic()<end:pump()
            if q.state!='complete' or len(moves)!=2:raise AssertionError((q.state,q.reason,moves))
            for row in q.jobs:
                data=json.loads((runtime/row['result']['file']).read_text(encoding='utf-8'))
                if np.argmax(data['plugin_point']['mean_power_linear'])!=n//2+37:raise AssertionError('Actual plugin tone bin mismatch')
            q.add(ObservationJob('SIMULATED future',ra,dec,duration=1,settle=1,not_before=time.time()+3600))
            sky._queue_start();sky._stop_all()
            if q.active or sky._survey is not None:raise AssertionError('Global stop did not stop queue')
            report.update(two_targets_saved=True,global_stop_verified=True,results=[r['result'] for r in q.jobs[:2]])
        if hashlib.sha256((runtime/'star_ptz.json').read_bytes()).hexdigest()!=calibration_hash:raise AssertionError('Calibration changed')
        if os.environ.get('RTL_SDR_QUEUE_SELFTEST_SHOW')=='1':
            sky._observation_window.title('SIMULATED PTZ + IQ · 观测队列测试 · 无实物运动')
            sky._observation_window.deiconify();sky._observation_window.lift()
            end=time.monotonic()+120
            while time.monotonic()<end:root.update();time.sleep(.05)
        report.update(ok=True,state=q.state,plugin_sha256=bridge.ready['sha256'],calibration_unchanged=True,
            simulated_mount_moves=moves,plugin_processed_ffts=bridge.request('status')['processed_ffts'])
    except Exception:report['error']=traceback.format_exc()
    finally:
        if root is not None and getattr(root,'survey_inbox',None) is not None:
            root.survey_inbox.close()
        if sky is not None:sky._on_close()
        if source is not None:source._on_close()
        if root is not None:root.destroy()
        destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['ok'] else 1
