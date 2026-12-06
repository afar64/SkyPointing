"""Manual-average runtime checks with real DSP/C++ and simulated IQ only."""
import json
import os
from pathlib import Path
import struct
import time
import traceback
from types import SimpleNamespace


def require(condition,detail):
    if not condition:raise AssertionError(detail)


def run(result_path):
    destination=Path(result_path)
    restore=os.environ.get('RTL_SDR_CUMULATIVE_RESTORE_DATA')
    runtime=Path(restore) if restore else destination.parent/('cumulative_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True,exist_ok=True);os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,device_test='not_run',data_origin='SIMULATED_IQ_real_DSP',steps={})
    root=window=None
    try:
        import tkinter as tk
        import numpy as np
        import theme
        theme.configure_matplotlib();theme.enable_dpi_awareness()
        from app_settings import SOURCE_MODE_LOCAL,SOURCE_MODE_RSP1,SOURCE_MODE_AD9361,load_source_settings
        from integration import MANUAL_AVERAGE_METHOD,IFAverageIntegrator
        from spectrum_window import SpectrumWindow
        from rtl_sdr_receiver import IQSampleBlock
        from rsp1_native_receiver import NativeIQBlock
        from ad9361_receiver import His1Assembler,BLOCK_SAMPLES,PER_PACKET
        root=tk.Tk();root.withdraw();theme.apply(root)
        if restore:
            saved=load_source_settings()[0]
            window=SpectrumWindow(root,settings=saved);window.withdraw()
            window.open_integration_window();window.integration_window.withdraw()
            require(window.integration.manual_stop,'saved manual mode restored')
            require(window.receiver is None and not window.running,'restart must not acquire hardware')
            require(window.integration.frame_count==0,'selection restores; unsaved samples do not')
            result['steps']['restart_saved_mode_only']=True
        else:
            for mode,fs in [(SOURCE_MODE_LOCAL,2.4e6),(SOURCE_MODE_RSP1,1.5e6),(SOURCE_MODE_AD9361,40e6)]:
                window=SpectrumWindow(root,settings=dict(mode=mode,integration_method=MANUAL_AVERAGE_METHOD,agc=False))
                window.withdraw();window.sample_rate_hz=fs;window.analysis_nfft=8192;window.nfft_var.set(8192)
                window.open_integration_window();window.integration_window.withdraw()
                require(window.integration.manual_stop,'manual mode selected')
                require(str(window.integration_stop_button['state'])=='normal','stop button enabled')
                # Use the real analysis worker and real native FFT for RSP1.
                window.receiver=SimpleNamespace(continuous_fft=mode==SOURCE_MODE_RSP1,serial='SIMULATED',
                    initialized=True,last_error='',stop=lambda:None)
                n=8192;rng=np.random.default_rng(8741)
                spectra=[];assembler=His1Assembler()
                for block_id,amplitude in enumerate((100,300,200,150,250,350)):
                    i=rng.integers(-amplitude,amplitude,n,dtype=np.int16)
                    q=rng.integers(-amplitude,amplitude,n,dtype=np.int16)
                    if mode==SOURCE_MODE_AD9361:
                        words=np.column_stack((q,i)).astype('<i2');block=None
                        for start in range(0,n,PER_PACKET):
                            chunk=words[start:start+PER_PACKET]
                            packet=struct.pack('<4sIHH',b'HIS1',block_id,start//PER_PACKET,len(chunk))+chunk.tobytes()
                            emitted=assembler.feed(packet)
                            if emitted is not None:block=emitted
                        require(block is not None,'complete HIS1 assembly')
                        scale=2048.
                    else:
                        block=NativeIQBlock(i,q,block_id*n) if mode==SOURCE_MODE_RSP1 else IQSampleBlock(i,q,block_id*n)
                        scale=32768.
                    window.iq_queue.put(block)
                    hann=np.hanning(n);z=(i.astype(float)+1j*q)/scale
                    spectra.append(np.fft.fftshift(np.abs(np.fft.fft(z*hann))**2)/(fs*np.sum(hann*hann)))
                window._start_analysis_worker()
                deadline=time.monotonic()+8.
                while window.integration.frame_count<6 and time.monotonic()<deadline:
                    root.update();time.sleep(.005)
                window._stop_analysis_worker();window._update_integration()
                require(not window.analysis_error,window.analysis_error)
                require(window.integration.frame_count==6,'all six FFT frames counted')
                expected=np.mean(spectra,axis=0)
                actual=window.integration.average_linear()
                np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=2e-18)
                require(abs(window.integration.elapsed_seconds-6*n/fs)<1e-10,'sample-based effective exposure')
                # Explicit long effective exposure checks duration independently
                # of the wall clock; this is not an overnight hardware test.
                require(window.integration.add(np.full(n,-100.),100000.),'long effective-time frame accepted')
                require(not window.integration.finished,'manual averaging has no duration stop')
                window.toggle_integration_pause();require(window.integration.paused,'pause')
                require(not window.integration.add(np.zeros(n),1.),'paused frame rejected')
                window.toggle_integration_pause()
                window.integration_stop_button.invoke();require(window.integration.finished,'manual stop')
                before=window.integration.average_linear().copy()
                require(not window.integration.add(np.zeros(n),1.),'stopped frame rejected')
                np.testing.assert_array_equal(before,window.integration.average_linear())
                payload=window._integration_export_payload();payload['data_origin']=result['data_origin']
                require(payload['duration_seconds'] is None,'unlimited export uses null duration')
                require(payload['averaging']['mode']=='cumulative_average' and payload['finished'],'export stopping mode')
                (runtime/(str(len(result['steps']))+'_integration.json')).write_text(
                    json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                result['steps'][mode]=dict(real_fft_frames=6,synthetic_long_exposure_seconds=100000.,
                    effective_seconds=payload['elapsed_seconds'],manual_stop_preserved_spectrum=True,
                    integration_backend=payload['integration_backend'],strict_json_export=True,
                    maximum_relative_dsp_error=float(np.max(np.abs(actual/expected-1))))
                # Existing sliding mode stays bounded and evicts the old group.
                window.integration_method_var.set('IF Average');window.if_intermediate_var.set('2')
                window.if_dynamic_var.set('2');window.start_integration()
                require(isinstance(window.integration,IFAverageIntegrator),'IF Average retained')
                for power in (1.,3.,5.,7.,9.,11.):window.integration.add(np.full(n,10*np.log10(power)),.1)
                np.testing.assert_allclose(window.integration.average_linear(),((np.sqrt(6)+np.sqrt(10))/2)**2,rtol=1e-7)
                window.integration_method_var.set('定时累计');window.integration_duration_var.set('.001');window.start_integration()
                window.integration.add(np.full(n,-60.),.1);require(window.integration.finished,'timed mode retained')
                window.integration_method_var.set(MANUAL_AVERAGE_METHOD);window.start_integration()
                window.save_slot_settings()
                if hasattr(window.integration,'close'):window.integration.close()
                window._on_close();window=None
        result['ok']=True
    except Exception:result['error']=traceback.format_exc()
    finally:
        if window is not None:
            if hasattr(window.integration,'close'):window.integration.close()
            window._on_close()
        if root is not None:root.destroy()
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
