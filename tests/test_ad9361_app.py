"""The AD9361 source feeds the existing shared scientific integrators."""
import os
import queue
import socket
import threading
import time
from unittest import mock

import numpy as np
import pytest

from ad9361_receiver import BLOCK_SAMPLES, DEFAULT_LO_HZ, DEFAULT_RATE_HZ
from app_settings import SOURCE_MODE_AD9361
from dsp import IQChunkReader
from integration import IFAverageIntegrator
from spectrum_window import SpectrumWindow
from test_ad9361_receiver import His1Assembler, emit, packets


def test_separate_capture_blocks_never_form_an_unmeasured_long_fft():
    a=His1Assembler();source=queue.Queue();stop=threading.Event()
    source.put(emit(a,0));source.put(emit(a,1))
    reader=IQChunkReader(source,stop,None)
    output=np.empty(2*BLOCK_SAMPLES,dtype=np.complex64)
    result=[]
    thread=threading.Thread(target=lambda:result.append(reader.read_into(output,output.size)))
    thread.start()
    deadline=time.monotonic()+1
    while reader.discarded_partial_samples==0 and time.monotonic()<deadline:time.sleep(.005)
    stop.set();thread.join(timeout=1)
    assert result==[False] and reader.discarded_partial_samples==BLOCK_SAMPLES


def test_real_udp_to_panel_integrates_only_received_samples_and_exports_adc_contract(tmp_path):
    import tkinter as tk
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        root=tk.Tk();root.withdraw()
        w=SpectrumWindow(root,settings={'mode':SOURCE_MODE_AD9361,'ad9361_port':'0',
            'ad9361_bind_host':'127.0.0.1','integration_method':'IF Average',
            'if_intermediate_frames':'2','if_dynamic_groups':'2'})
        w.withdraw()
        try:
            assert SOURCE_MODE_AD9361 in w.source_mode_combo['values']
            assert float(w.fs_var.get())==40. and w.analysis_nfft==BLOCK_SAMPLES
            assert float(w.freq_var.get())*1e6==DEFAULT_LO_HZ
            w.source_port_var.set('12345')
            # Reserve a temporary unshared listening port; no external peers.
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
                probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
            w.source_port_var.set(str(port))
            w.start_receiver();assert w.running and w.receiver.burst_iq
            w.open_integration_window();w.integration_window.withdraw()
            n=BLOCK_SAMPLES
            tone=500*np.exp(2j*np.pi*37*np.arange(n)/n)
            i=np.rint(tone.real).astype(np.int16);q=np.rint(tone.imag).astype(np.int16)
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
                for block_id in range(6):
                    for p in packets(block_id,i=i,q=q):sender.sendto(p,('127.0.0.1',port))
                    time.sleep(.01)
            deadline=time.monotonic()+3
            while w.integration.frame_count<6 and time.monotonic()<deadline:
                root.update();time.sleep(.01)
            assert isinstance(w.integration,IFAverageIntegrator)
            assert w.integration.frame_count==6 and w.integration.window_frame_count==4
            assert w.integration.elapsed_seconds==pytest.approx(6*n/DEFAULT_RATE_HZ)
            peak=np.argmax(w.integration.average_db())
            assert peak==n//2+37
            config=w._background_config()
            assert config['spectrum_backend']=='ad9361_udp_hann_psd_v1'
            assert config['configuration_authority']=='user_declared_not_read_back'
            with mock.patch('spectrum_window.messagebox.showerror') as error:
                w._set_nfft(2*n)
            assert w.analysis_nfft==n and error.called
            w.stop_receiver()
            w.freq_var.set('1400');w.gain_var.set('20')
            assert w._slot_settings_snapshot()['center_hz']==1400e6
            payload=w._integration_export_payload()
            assert payload['receiver_config']==config
            assert payload['source_diagnostics']['protocol']=='HIS1'
            assert payload['source_diagnostics']['complete_blocks']==6
            assert payload['power_unit']=='dBFS/Hz'
            assert payload['integration_backend']=='python_noncoherent'
            from app_settings import SOURCE_MODE_LOCAL
            w.source_mode_var.set(SOURCE_MODE_LOCAL);w._on_source_mode_selected()
            assert float(w.fs_var.get())==2.4 and w.analysis_nfft==16384
            w.source_mode_var.set(SOURCE_MODE_AD9361);w._on_source_mode_selected()
            assert w._slot_settings_snapshot()['center_hz']==DEFAULT_LO_HZ
        finally:
            w._on_close();root.destroy()
