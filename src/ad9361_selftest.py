"""Exercise the packaged UDP source and shared averaging with localhost IQ."""
import json
import os
from pathlib import Path
import socket
import struct
import time
import traceback


def require(condition,detail='AD9361 validation failed'):
    if not condition:raise AssertionError(detail)


def run(result_path):
    destination=Path(result_path)
    runtime=destination.parent/('ad9361_selftest_'+str(time.time_ns()))
    runtime.mkdir(parents=True)
    os.environ['RTL_SDR_DATA_DIR']=str(runtime)
    result=dict(ok=False,device_test='not_run',steps={})
    root=window=sender=None
    try:
        import numpy as np
        import tkinter as tk
        import theme
        theme.configure_matplotlib();theme.enable_dpi_awareness()
        from app_settings import SOURCE_MODE_AD9361
        from ad9361_receiver import BLOCK_SAMPLES,PER_PACKET,DEFAULT_RATE_HZ
        from spectrum_window import SpectrumWindow
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
        root=tk.Tk();root.withdraw();theme.apply(root)
        window=SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_AD9361,
            ad9361_bind_host='127.0.0.1',ad9361_port=str(port),integration_method='IF Average',
            if_intermediate_frames='2',if_dynamic_groups='2'))
        window.withdraw();window.start_receiver()
        require(window.running and window.receiver.burst_iq,'UDP source start')
        window.open_integration_window();window.integration_window.withdraw()
        sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        block_id=0
        n=BLOCK_SAMPLES;dt=n/DEFAULT_RATE_HZ;hann=np.hanning(n)
        tone=np.exp(2j*np.pi*37*np.arange(n)/n)
        spectra=[]
        def send(amplitudes):
            nonlocal block_id
            for amplitude in amplitudes:
                z=amplitude*tone
                i=np.rint(z.real).astype(np.int16);q=np.rint(z.imag).astype(np.int16)
                words=np.column_stack((q,i)).astype('<i2')
                for start in range(0,n,PER_PACKET):
                    chunk=words[start:start+PER_PACKET]
                    packet=struct.pack('<4sIHH',b'HIS1',block_id,start//PER_PACKET,len(chunk))+chunk.tobytes()
                    sender.sendto(packet,('127.0.0.1',port))
                block_id+=1
                spectrum=np.fft.fftshift(np.fft.fft((i.astype(float)+1j*q)/2048* hann))
                spectra.append(np.abs(spectrum)**2/(DEFAULT_RATE_HZ*np.sum(hann*hann)))
                root.update();time.sleep(.01)
        def wait_frames(count):
            deadline=time.monotonic()+4
            while window.integration.frame_count<count and time.monotonic()<deadline:
                root.update();time.sleep(.005)
            require(window.integration.frame_count==count,str((window.integration.frame_count,count)))
        send([100,100,300,300,500,500]);wait_frames(6)
        expected=np.mean(np.sqrt(np.array(spectra[-4:]).reshape(2,2,n).mean(axis=1)),axis=0)**2
        peak=n//2+37
        actual=window.integration.average_linear()
        # The application uses complex64 FFT input; the independent reference
        # uses complex128. Bound cancellation at the tiny Hann sidelobes too.
        np.testing.assert_allclose(actual[peak-2:peak+3],expected[peak-2:peak+3],rtol=2e-5,atol=1e-18)
        require(window.integration.window_frame_count==4,'retained IF Average frames')
        require(abs(window.integration.elapsed_seconds-6*dt)<1e-9,'effective exposure')
        result['steps']['if_average']=dict(frames=6,retained_frames=4,
            elapsed_seconds=window.integration.elapsed_seconds,peak_bin=int(np.argmax(actual)))
        # Background and target share the same two-stage rule.
        window.background_duration_var.set(str(4*dt/60))
        window.start_background_capture();send([100]*4)
        deadline=time.monotonic()+4
        while window.background.capturing and time.monotonic()<deadline:
            root.update();time.sleep(.005)
        require(window.background.finished and window.background.frame_count==4,'background capture')
        window.start_integration();send([200]*4);wait_frames(4)
        window.background_apply_var.set(True)
        payload=window._integration_export_payload()
        require(abs(payload['corrected_db'][peak]-6.0206)<.03,'background ratio')
        result['steps']['background']=dict(frames=4,corrected_peak_db=payload['corrected_db'][peak])
        # Select the existing timed power accumulator, without a new DSP chain.
        window.integration_method_var.set('定时累计')
        window.integration_duration_var.set(str(3.5*dt/60))
        window.start_integration();send([300]*4);wait_frames(4)
        require(window.integration.finished and not window._background_config_matches(),'timed completion and reference isolation')
        window.stop_receiver()
        export=window._integration_export_payload()
        (runtime/'capture.json').write_text(json.dumps(export,ensure_ascii=False),encoding='utf-8')
        require(export['source_diagnostics']['complete_blocks']==18,'complete block count')
        require(export['source_diagnostics']['gui_dropped_blocks']==0,'no GUI queue loss')
        require(export['receiver_config']['configuration_authority']=='user_declared_not_read_back','RF provenance')
        result['steps']['timed']=dict(frames=4,finished=True,effective_seconds=window.integration.elapsed_seconds)
        result['steps']['source']=export['source_diagnostics']
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('127.0.0.1',port))
        result['steps']['stop_released_port']=True
        result['ok']=True
    except Exception:
        result['error']=traceback.format_exc()
    finally:
        if sender is not None:sender.close()
        if window is not None:window._on_close()
        if root is not None:root.destroy()
        result['runtime_directory']=str(runtime)
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
