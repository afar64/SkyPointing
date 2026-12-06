"""Full scan lifecycle with real Tk panels, fake PTZ and explicit sample times."""
from datetime import datetime,timezone
import json,os,time
from unittest import mock
from types import SimpleNamespace
import tkinter as tk
import numpy as np

from app_settings import SOURCE_MODE_LOCAL
from spectrum_window import SpectrumWindow
from solar_scan import TimedSpectrumFrame,offset_azel
from star_ptz_window import StarPtzWindow,sanitize_cfg


def test_raster_controller_point_saving_schedule_restore_and_cancel(tmp_path):
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        import theme
        theme.configure_matplotlib()
        root=tk.Tk();root.withdraw();theme.apply(root)
        source=SpectrumWindow(root,settings={'mode':SOURCE_MODE_LOCAL,'agc':False,'center_hz':1421.5e6});source.withdraw()
        source.running=True;source.receiver=SimpleNamespace(initialized=True,serial='SIMULATED',stop=lambda:None)
        source.last_scientific_receipt=time.monotonic()
        source.last_scientific_epoch=source.analysis_epoch
        sky=StarPtzWindow(root,spectrum=source);sky.withdraw()
        sky._cfg.update(pan_c=180.,tilt_c=45.,az_c=180.,el_c=45.,pan_block_low=.5,pan_block_high=303.3,
                        tilt_min=.3,tilt_max=73.5)
        sky._pan_limits={'low':.5,'high':303.3}
        sky.ptz=SimpleNamespace(connected=True,latest={'pan':180.,'tilt':45.,'t':time.time()},stop=mock.Mock(),close=mock.Mock())
        sky._solar_position=lambda utc:(180.,45.)
        def launch(point):
            az,el=offset_azel(180.,45.,point['x_deg'],point['y_deg'])
            sky.ptz.latest={'pan':az,'tilt':el,'t':time.time()}
            sky._goto_state={'arrived':True,'message':'SIMULATED'}
        sky._beam_launch=launch
        spec=dict(mode='raster',half_x=6.,half_y=4.,nx=3,ny=3,dwell=1.,settle=1.,band_low=1421.,band_high=1422.)
        try:
            source.last_scientific_receipt=time.monotonic();assert sky._beam_start(spec)
            for _ in range(9):
                sky._beam_tick();sky._beam_tick();s=sky._survey
                assert s['phase']=='settle'
                s['settle_start']-=2;sky._beam_tick();assert s['phase']=='dwell'
                now=time.monotonic();s['gate_begin']=now-.05;s['gate_end']=now+.1
                p=s['point'];power=1+5*np.exp(-.5*((p['x_deg']/3)**2+(p['y_deg']/2)**2))
                sky.ptz.latest['t']=time.time()
                f=np.linspace(1421,1422,32)
                source.integration_pending.append(TimedSpectrumFrame(f,np.full(32,10*np.log10(power)),32,32,now-.01,now-.01,source.analysis_epoch))
                source._update_integration()
                assert s['power'].frames==1
                s['gate_end']=time.monotonic()-.01;sky._beam_tick();s['gate_end']-=1.;sky._beam_tick()
            sky._beam_tick()
            assert sky._survey is None and source.beam_observer is None
            result=sky._beam_last
            assert result['status']=='complete' and len(result['results'])==9
            assert all(p['valid'] and p['effective_seconds']>0 for p in result['results'])
            assert np.argmax([p['mean_psd_linear'] for p in result['results']])==4
            sky._beam_export()
            assert len(list((tmp_path/'exports').glob('solar_beam_*.csv')))==1
            assert len(list((tmp_path/'exports').glob('solar_beam_*.png')))==1
            # Date-bound jobs persist but missed jobs never trigger later motion.
            sky._cfg['solar_scan_job']=dict(when='2000-01-01T11:30:00+08:00',spec=spec,status='armed')
            sky._save_cfg()
            restored=sanitize_cfg(json.loads((tmp_path/'star_ptz.json').read_text(encoding='utf-8')),sky._cfg)
            assert restored['solar_scan_job']['status']=='armed'
            sky._beam_schedule_check()
            assert sky._cfg['solar_scan_job']['status']=='missed'
            source.last_scientific_receipt=time.monotonic();assert sky._beam_start(spec)
            sky._stop_all()
            assert sky._survey is None and source.beam_observer is None and sky._goto_stop.is_set()
        finally:
            sky._on_close();source._on_close();root.destroy()
