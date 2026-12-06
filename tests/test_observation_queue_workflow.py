"""Real Tk queue + actual IF Average DLL; explicitly simulated receiver and PTZ."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import time
import tkinter as tk
from types import SimpleNamespace
from unittest import mock
import numpy as np

import astro_math as am
from app_settings import SOURCE_MODE_REMOTE
from ifaverage_plugin import IFAveragePlugin
from observation_scheduler import ObservationJob,ObservationQueue
from rtl_sdr_receiver import IQSampleBlock
from spectrum_window import SpectrumWindow
from star_ptz_window import StarPtzWindow


def test_actual_plugin_two_target_queue_export_stop_restore_and_interlocks(tmp_path):
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        import theme
        theme.configure_matplotlib()
        root=tk.Tk();root.withdraw();theme.apply(root)
        source=SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_REMOTE,fs_mhz='2.5',bw_mhz='2',agc=False));source.withdraw()
        source.running=True
        source.receiver=SimpleNamespace(initialized=True,serial='SIMULATED_ONLY',stop=lambda:None)
        settings=tmp_path/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
        (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\nUnlimitedAverage True\n',encoding='utf-8')
        bridge=IFAveragePlugin(hidden=True);source.ifaverage_plugin=bridge;bridge.start()
        sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3}
        sky._save_cfg()
        calibration_before=(tmp_path/'star_ptz.json').read_bytes()
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},stop=mock.Mock(),close=mock.Mock())
        sky._open_observation_queue();sky._observation_window.withdraw()
        q=sky._queue_model();adapter=sky._observation_adapter
        def slew(job):
            az,el=adapter.geometry(job,time.time())
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
            sky._goto_state={'arrived':True,'message':'SIMULATED PTZ'}
        adapter.slew=mock.Mock(side_effect=slew)
        n=8192;angle=2*np.pi*37*np.arange(n)/n
        i=np.rint(200*np.cos(angle)+700).astype(np.int16);qq=np.rint(200*np.sin(angle)-500).astype(np.int16)
        counter=0
        def pump():
            nonlocal counter
            source.last_scientific_receipt=time.monotonic();source.last_scientific_epoch=source.analysis_epoch
            sky.ptz.latest['t']=time.time()
            if bridge.ready:
                bridge.submit(IQSampleBlock(i,qq,counter*n),source.analysis_epoch,source.center_hz,source.sample_rate_hz,burst=True)
                counter+=1
            root.update();sky._queue_tick();time.sleep(.02)
        try:
            deadline=time.monotonic()+15
            while bridge.ready is None and time.monotonic()<deadline:pump()
            assert bridge.ready,bridge.message
            for _ in range(10):pump()
            jd=am.julian_day(datetime.now(timezone.utc));lst=am.lst_deg(jd,sky._site_lon())
            for az in (180.,181.):
                ra,dec=am.alt_az_to_ra_dec(az,45.,sky._site_lat(),lst)
                q.add(ObservationJob('SIMULATED sky '+str(az),ra,dec,duration=1,settle=1))
            with mock.patch('observation_queue_panel.messagebox.showerror') as error:
                sky._queue_start();assert q.active,(q.state,q.reason,error.call_args)
                # Ordinary goto/tracking/jog cannot steal the scheduler's mount.
                sky._selected={'name':'other','ra':0.,'dec':0.}
                assert not sky._goto_selected(quiet=True)
                sky.track_var.set(True);sky._tracking_changed();assert not sky.track_var.get()
                original=sky._jog_mask;sky._jog_press(2);assert sky._jog_mask==original
                deadline=time.monotonic()+20
                while q.active and time.monotonic()<deadline:pump()
                assert q.state=='complete',(q.state,q.reason,error.call_args)
            assert adapter.slew.call_count==2
            assert all(r['status']=='complete' for r in q.jobs)
            for row in q.jobs:
                path=tmp_path/row['result']['file']
                assert hashlib.sha256(path.read_bytes()).hexdigest()==row['result']['sha256']
                data=json.loads(path.read_text(encoding='utf-8'))
                power=np.array(data['plugin_point']['mean_power_linear'])
                assert power.argmax()==n//2+37
                assert data['measurement_backend']=='actual_SDRSharp.Average_DLL'
                assert data['plugin_point']['config']['dc_removal']
                assert row['result']['effective_seconds']>0
            restored=ObservationQueue(q.path,adapter);restored.load()
            assert restored.state=='complete' and restored.index==2
            # Saving a later due task must not auto-move after process/window restoration.
            q.add(ObservationJob('SIMULATED later',ra,dec,duration=1,settle=1,not_before=time.time()+60))
            sky._queue_start();assert q.state=='waiting'
            sky._stop_all();assert not q.active and sky._survey is None
            calls=adapter.slew.call_count
            for _ in range(5):pump()
            assert adapter.slew.call_count==calls
            restored=ObservationQueue(q.path,adapter);restored.load()
            assert restored.state=='paused' and restored.index==2
            assert json.loads((tmp_path/'star_ptz.json').read_text(encoding='utf-8'))['pan_c']==180.
            assert (tmp_path/'star_ptz.json').read_bytes()==calibration_before
            prior=list((tmp_path/'exports').glob('ifaverage_before_queue_*.json'))
            assert prior and json.loads(prior[0].read_text(encoding='utf-8'))['frame_count']>0
            assert not bridge.failed
        finally:
            sky._on_close();source._on_close();root.destroy()
