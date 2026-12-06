"""Synthetic RSA API records -> actual App -> unchanged IF Average DLL."""
from pathlib import Path
import json,os,time,traceback
from unittest import mock


def run(result_path):
    out=Path(result_path);runtime=out.parent/('rsa_validation_'+str(time.time_ns()));runtime.mkdir(parents=True)
    os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    report=dict(ok=False,synthetic=True,device_test='not_run',data_origin='SIMULATED_RSA_API_float32',
        real_IFAverage_DLL=True,physical_ptz_moved=False)
    root=window=bridge=None
    try:
        import tkinter as tk
        import numpy as np
        import theme,spectrum_window as sw
        from rsa_receiver import RsaReceiver
        from ifaverage_plugin import IFAveragePlugin
        from app_settings import SOURCE_MODE_RSA
        class Device:
            def __init__(self):self.index=0;self.closed=False
            def open(self,*args,**kw):
                return dict(model='RSA306B',serial='SIMULATED_ONLY',api_version='SIMULATED',sample_rate_hz=3500000.,
                    center_hz=1420000000.,bandwidth_hz=2000000.,reference_dbm=0.,record_length=65536,
                    timestamp_rate_hz=1000000,warmup_complete=False,continuous_gapless_stream=False)
            def read(self,stop):
                if stop.wait(.07):return None
                self.index+=1
                a=2*np.pi*37*np.arange(65536)/8192+np.pi*(self.index%2)
                return (2.5e-7*np.exp(1j*a)).astype(np.complex64),self.index*100000,0
            def close(self):self.closed=True
        theme.configure_matplotlib();root=tk.Tk();root.withdraw();theme.apply(root)
        window=sw.SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_RSA,agc=False,
            integration_method='累计平均／手动停止'));window.withdraw()
        window.open_integration_window();window.integration_window.withdraw()
        settings=runtime/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
        (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\n',encoding='utf-8')
        bridge=IFAveragePlugin(hidden=True);window.ifaverage_plugin=bridge;bridge.start()
        deadline=time.monotonic()+12
        while bridge.ready is None and time.monotonic()<deadline:root.update();time.sleep(.01)
        assert bridge.ready is not None,bridge.status_text
        assert 'float32' in bridge.ready.get('iq_formats',[]),'Frozen host lacks float32 protocol'
        bridge.request('average',action='unlimited')
        bridge.request('average',action='reset')
        device=Device()
        with mock.patch.object(sw,'RsaReceiver',side_effect=lambda q,**kw:RsaReceiver(q,device_factory=lambda:device)):
            window._start_receiver_now()
        assert window.running
        deadline=time.monotonic()+4
        while window.analysis_frames<48 and time.monotonic()<deadline:
            root.update();time.sleep(.01)
        assert window.analysis_frames>=48,window.analysis_error
        window._stop_analysis_worker();receiver=window.receiver;receiver.stop()
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            root.update();state=bridge.request('status',spectrum=True)
            if state['processed_ffts']>=48 and not bridge._queue.qsize():break
            time.sleep(.01)
        report['plugin_before_acceptance']={k:v for k,v in state.items() if k!='amplitude'}
        assert state['processed_ffts']>=48 and state['unlimited_frame_count']==state['processed_ffts']
        assert state['sample_rate_hz']==3500000 and state['center_hz']==1420000000
        assert state['dropped_samples']==0 and bridge.dropped_blocks==0
        spectrum=np.asarray(state['amplitude']);assert int(spectrum.argmax())==4096+37
        np.testing.assert_allclose(spectrum.max(),2.5e-7*np.sqrt(8192),rtol=.001)
        assert abs(state['unlimited_effective_seconds']-state['unlimited_frame_count']*8192/3500000)<1e-9
        bridge.request('average',action='stop');stopped=bridge.request('status',spectrum=True)
        bridge.request('average',action='save',path=str(runtime/'actual_plugin_average.json'))
        assert stopped['unlimited_stopped']
        config=window._background_config();assert config['power_unit']=='relative_API_IQ_unit_squared_per_Hz'
        source=receiver.telemetry()
        report.update(ok=True,actual_plugin_sha256=bridge.ready['sha256'],
            plugin={k:v for k,v in state.items() if k!='amplitude'},source=source,
            app_fft_frames=window.analysis_frames,bridge_dropped_blocks=bridge.dropped_blocks,
            float32_tiny_signal_peak=float(spectrum.max()),expected_peak=float(2.5e-7*np.sqrt(8192)),
            configuration=config,manual_stop_verified=True,device_released=device.closed)
    except Exception:report['error']=traceback.format_exc()
    finally:
        if window is not None:window._on_close()
        if root is not None:root.destroy()
        report['runtime_directory']=str(runtime)
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if report['ok'] else 1
