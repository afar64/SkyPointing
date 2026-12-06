"""App raw-IQ workers -> real plugin DLL/window; no physical receiver or PTZ."""
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import traceback
from types import SimpleNamespace


def require(value,message):
    if not value:raise AssertionError(message)


def run(result_path):
    destination=Path(result_path);runtime=destination.parent/('plugin_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,data_origin='SIMULATED_IQ_real_IFAverage_DLL',device_test='not_run',steps={})
    root=window=None
    try:
        import numpy as np
        import tkinter as tk
        import theme
        theme.configure_matplotlib()
        from spectrum_window import SpectrumWindow
        from ifaverage_plugin import IFAveragePlugin
        from app_settings import SOURCE_MODE_LOCAL,SOURCE_MODE_RSP1,SOURCE_MODE_AD9361
        from rtl_sdr_receiver import IQSampleBlock
        from rsp1_native_receiver import NativeIQBlock
        from ad9361_receiver import His1Assembler,PER_PACKET
        root=tk.Tk();root.withdraw();theme.apply(root)
        for mode,fs in [(SOURCE_MODE_LOCAL,2.4e6),(SOURCE_MODE_RSP1,1.5e6),(SOURCE_MODE_AD9361,40e6)]:
            settings=runtime/'ifaverage_settings/channel_0';settings.mkdir(parents=True,exist_ok=True)
            (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\n',encoding='utf-8')
            window=SpectrumWindow(root,settings=dict(mode=mode,agc=False));window.withdraw()
            window.analysis_nfft=8192;window.nfft_var.set(8192);window.sample_rate_hz=fs
            window.receiver=SimpleNamespace(continuous_fft=mode==SOURCE_MODE_RSP1,
                burst_iq=mode==SOURCE_MODE_AD9361,initialized=True,last_error='',stop=lambda:None,
                telemetry=lambda:{'sample_continuity_verified':False})
            bridge=IFAveragePlugin(hidden=True);window.ifaverage_plugin=bridge;bridge.start()
            deadline=time.monotonic()+12
            while bridge.ready is None and bridge.alive and time.monotonic()<deadline:
                root.update();time.sleep(.02)
            require(bridge.ready is not None,bridge.status_text)
            require(bridge.ready['controls_type']=='SDRSharp.Average.ControlPanel','author control panel')
            require(bridge.ready['spectrum_type']=='SDRSharp.Average.IFAverageWindow','author spectrum window')
            n=8192;angle=2*np.pi*37*np.arange(n)/n;assembler=His1Assembler()
            for block_id,amplitude in enumerate((100,200,300,400)):
                i=np.rint(amplitude*np.cos(angle)).astype(np.int16);q=np.rint(amplitude*np.sin(angle)).astype(np.int16)
                if mode==SOURCE_MODE_AD9361:
                    words=np.column_stack((q,i)).astype('<i2');block=None
                    for offset in range(0,n,PER_PACKET):
                        chunk=words[offset:offset+PER_PACKET]
                        emitted=assembler.feed(struct.pack('<4sIHH',b'HIS1',block_id,offset//PER_PACKET,len(chunk))+chunk.tobytes())
                        if emitted is not None:block=emitted
                    require(block is not None,'full HIS1 block')
                else:block=NativeIQBlock(i,q,block_id*n) if mode==SOURCE_MODE_RSP1 else IQSampleBlock(i,q,block_id*n)
                window.iq_queue.put(block)
            window._start_analysis_worker()
            deadline=time.monotonic()+6
            while time.monotonic()<deadline:
                root.update();data=bridge.request('status',spectrum=True)
                if data['processed_ffts']>=4 and window.analysis_frames>=4:break
                time.sleep(.01)
            window._stop_analysis_worker()
            require(data['processed_ffts']==4,'four FFTs actually processed in DLL')
            require(data['dropped_samples']==0 and bridge.dropped_blocks==0,'no hidden transfer loss')
            values=np.asarray(data['amplitude']);require(int(np.argmax(values))==n//2+37,'real plugin frequency bin')
            scale=32512. if mode==SOURCE_MODE_LOCAL else 32768.
            shift=16. if mode==SOURCE_MODE_AD9361 else 1.
            expected=350*shift/scale*np.sqrt(n)
            np.testing.assert_allclose(values.max(),expected,rtol=.001)
            require(data['burst_blocks']==(4 if mode==SOURCE_MODE_AD9361 else 0),'capture boundaries preserved')
            require(bridge.ready['sha256'].lower()==hashlib.sha256(Path(bridge.ready['plugin']).read_bytes()).hexdigest(),'loaded assembly identity')
            result['steps'][mode]=dict(original_controls=bridge.ready['controls_type'],
                original_spectrum=bridge.ready['spectrum_type'],plugin_sha256=bridge.ready['sha256'],
                plugin_ffts=data['processed_ffts'],app_ffts=window.analysis_frames,peak_bin=int(np.argmax(values)),
                actual_amplitude=float(values.max()),expected_amplitude=float(expected),
                raw_iq_not_App_averaged_PSD=True,full_int16_transfer=True)
            window._on_close();window=None
            require(bridge.process.poll()==0,'owned native host exited normally')
        result['ok']=True
    except Exception:result['error']=traceback.format_exc()
    finally:
        if window is not None:window._on_close()
        if root is not None:root.destroy()
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
