"""Exercise the packaged C++ integration path with deterministic IQ; preserve artifacts."""
import io
import json
import os
from pathlib import Path
import subprocess
import time
import traceback


def run(result_path: str) -> int:
    result = {'ok':False, 'device_test':'not_run', 'steps':{}}
    destination = Path(result_path)
    runtime = destination.parent / ('native_selftest_' + str(time.time_ns()))
    runtime.mkdir(parents=True, exist_ok=False)
    os.environ['RTL_SDR_DATA_DIR'] = str(runtime)
    root = window = None
    try:
        import numpy as np
        import tkinter as tk
        import theme
        theme.configure_matplotlib()
        from app_settings import SOURCE_MODE_RSP1, resource_path
        from rsp1_native_receiver import NativeIQBlock, NativeRsp1Receiver, read_iq_packet
        from spectrum_window import SpectrumWindow

        helper = resource_path('rsp1_capture.exe')
        help_result = subprocess.run([str(helper),'--help'],capture_output=True,timeout=10,
                                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        assert help_result.returncode == 0 and b'--stream-stdout' in help_result.stdout
        result['steps']['bundled_helper_help'] = True
        if os.environ.get('RSP1_FAKE_STREAM_SUCCESS') == '1':
            capture = subprocess.run([str(helper),'--stream-stdout','--samples','4',
                                      '--metadata',str(runtime/'native_capture.json')],
                                     capture_output=True,timeout=10,
                                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            assert capture.returncode == 0, capture.stderr.decode(errors='replace')
            stream = io.BytesIO(capture.stdout)
            block = read_iq_packet(stream)
            np.testing.assert_array_equal(block.i,[1,-2,3,-4])
            np.testing.assert_array_equal(block.q,[5,-6,7,-8])
            assert b'API close: success' in capture.stderr
            result['steps']['bundled_cpp_capture_offline_fixture'] = True
        theme.enable_dpi_awareness()
        root = tk.Tk(); root.withdraw(); theme.apply(root)
        window = SpectrumWindow(root,slot=0,settings={'mode':SOURCE_MODE_RSP1})
        window.withdraw()
        window.sample_rate_hz = 1.5e6
        window.analysis_nfft = 1024
        window.nfft_var.set(1024)
        window.analysis_average_frames = 4
        window.open_integration_window()
        window.integration_window.withdraw()
        window.receiver = NativeRsp1Receiver(window.iq_queue)
        rng = np.random.default_rng(20261114)
        i = rng.integers(-6000,6000,24*1024,dtype=np.int16)
        q = rng.integers(-6000,6000,i.size,dtype=np.int16)
        for first in range(0,i.size,4096):
            window.iq_queue.put(NativeIQBlock(i[first:first+4096],q[first:first+4096],first))
        window._start_analysis_worker()
        deadline = time.monotonic()+8
        while window.analysis_frames < 24 and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        window._stop_analysis_worker()
        window._update_integration()
        assert not window.analysis_error, window.analysis_error
        assert window.analysis_frames == 24
        assert window.integration.frame_count == 24, window.integration.frame_count
        x = (i.reshape(-1,1024).astype(np.float64) +
             1j*q.reshape(-1,1024).astype(np.float64))/32768.0
        hann = np.hanning(1024)
        expected = np.fft.fftshift(np.mean(np.abs(np.fft.fft(x*hann,axis=1))**2,axis=0))
        expected /= 1.5e6*np.sum(hann*hann)
        np.testing.assert_allclose(window.integration.average_linear(),expected,rtol=2e-5,atol=1e-16)
        exported = window._integration_export_payload()
        assert exported['power_unit'] == 'dBFS/Hz'
        assert exported['integration_backend'] == 'F:/RSP1 C++ IncoherentIntegrator'
        (runtime/'integration_export.json').write_text(json.dumps(exported),encoding='utf-8')
        result['steps'].update(fft_frames=window.analysis_frames,
                               integration_frames=window.integration.frame_count,
                               power_unit=exported['power_unit'],
                               backend=exported['integration_backend'],
                               cpp_vs_reference_max_relative_error=float(np.max(np.abs(
                                   window.integration.average_linear()/expected-1))))
        # The second pass verifies the continuous IF Average panel with real C++ FFTs.
        window.integration_method_var.set('IF Average')
        window.if_intermediate_var.set('3')
        window.if_dynamic_var.set('2')
        window.start_integration()
        before = window.analysis_frames
        for first in range(0,i.size,4096):
            window.iq_queue.put(NativeIQBlock(i[first:first+4096],q[first:first+4096],first))
        window._start_analysis_worker()
        deadline = time.monotonic()+8
        while window.analysis_frames < before+24 and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        window._stop_analysis_worker()
        window._update_integration()
        assert window.analysis_frames == before+24
        assert window.integration.frame_count == 24
        assert window.integration.window_frame_count == 6
        assert not window.integration.finished
        frame_psd = np.fft.fftshift(np.abs(np.fft.fft(x[-6:]*hann,axis=1))**2,axes=1)
        frame_psd /= 1.5e6*np.sum(hann*hann)
        recent = np.mean(np.sqrt(frame_psd.reshape(2,3,-1).mean(axis=1)),axis=0)**2
        np.testing.assert_allclose(window.integration.average_linear(),recent,rtol=2e-5,atol=1e-16)
        exported = window._integration_export_payload()
        assert exported['averaging']['mode'] == 'if_average'
        assert exported['averaging']['window_frame_count'] == 6
        window._update_integration_plot()
        assert len(window.integration_canvas.figure.axes) == 1
        assert [line for line in window.integration_ax.lines if line.get_visible()] == [window.integration_line]
        (runtime/'ifaverage_export.json').write_text(json.dumps(exported),encoding='utf-8')
        result['steps']['if_average'] = dict(ok=True,intermediate_frames=3,dynamic_groups=2,
                                           total_frames=24,window_frame_count=6,continuous=True,
                                           spectrum_axes=1,visible_spectrum_traces=1)
        result['ok'] = True
    except Exception:
        result['error'] = traceback.format_exc()
    finally:
        if window is not None:
            window._stop_analysis_worker()
            if window.receiver is not None:
                window.receiver.stop()
            if hasattr(window.integration,'close'):
                window.integration.close()
        if root is not None:
            root.destroy()
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1
