"""The first HIS2 frame must use board readback in App DSP and exports."""
import os
import socket
import threading
import time
import tkinter as tk
from unittest import mock

import pytest
from app_settings import SOURCE_MODE_AD9361
from spectrum_window import SpectrumWindow
from test_ad9361_his2 import packets


def test_his2_handshake_first_fft_uses_actual_rate_frequency_and_gain(tmp_path):
    import theme
    theme.configure_matplotlib()
    server=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);server.bind(('127.0.0.1',0));server.settimeout(.1)
    stop=threading.Event();errors=[]
    def board():
        try:
            while not stop.is_set():
                try:hello,peer=server.recvfrom(1024)
                except socket.timeout:continue
                nonce=int.from_bytes(hello[4:8],'little')
                for block_id in range(4):
                    for p in packets(block_id,nonce):server.sendto(p,peer)
                    time.sleep(.02)
        except OSError as exc:
            if not stop.is_set():errors.append(str(exc))
    worker=threading.Thread(target=board,daemon=True);worker.start()
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        root=tk.Tk();root.withdraw();theme.apply(root)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.bind(('127.0.0.1',0));local_port=probe.getsockname()[1]
        w=SpectrumWindow(root,settings=dict(mode=SOURCE_MODE_AD9361,ad9361_protocol='HIS2',
            ad9361_board_host='127.0.0.1',ad9361_board_port=server.getsockname()[1],
            ad9361_bind_host='127.0.0.1',ad9361_port=local_port,center_hz=1400e6,
            fs_mhz='40',bw_mhz='5',gain_db='20',integration_method='累计平均／手动停止',agc=False))
        w.withdraw()
        try:
            plugin=mock.Mock()
            w.ifaverage_plugin=plugin
            w.open_integration_window();w.integration_window.withdraw();w.start_receiver()
            deadline=time.monotonic()+4.
            while w.integration.frame_count<4 and time.monotonic()<deadline:root.update();time.sleep(.005)
            assert w.running and w.integration.frame_count==4,w.analysis_error
            assert not errors
            assert w.sample_rate_hz==2500000. and w.center_hz==1420655750.
            assert float(w.fs_var.get())==2.5 and float(w.gain_var.get())==60.
            f=w.integration_frequency_mhz
            assert (f[1]-f[0])*1e6==pytest.approx(2500000/8192,abs=1e-6)
            payload=w._integration_export_payload()
            assert payload['elapsed_seconds']==pytest.approx(4*8192/2500000)
            assert payload['receiver_config']['configuration_authority']=='HIS2_firmware_radio_readback'
            assert payload['receiver_config']['spectrum_backend']=='ad9361_his2_hann_psd_v1'
            assert plugin.submit.call_count==4
            first,epoch,center,rate=plugin.submit.call_args_list[0].args
            assert (first.block_id,epoch,center,rate)==(0,w.analysis_epoch,1420655750.,2500000.)
            assert plugin.submit.call_args_list[0].kwargs==dict(burst=True,rtl=False)
            assert plugin.register_capture_context.call_args.args[1]['gain_db']==60.
            w.stop_receiver()
            assert w._integration_export_payload()['receiver_config']==payload['receiver_config']
            # Restart with the App consumer held back; the plugin must see every
            # complete block even as the display queue discards its oldest IQ.
            plugin.reset_mock()
            w.iq_queue.maxsize=1
            with mock.patch.object(w,'_start_analysis_worker'):
                w.start_receiver()
            deadline=time.monotonic()+3.
            while w.receiver.assembler.complete_blocks<4 and time.monotonic()<deadline:time.sleep(.005)
            receiver=w.receiver
            receiver.stop()
            assert receiver.assembler.complete_blocks==4 and receiver.dropped_chunks==3
            assert [call.args[0].block_id for call in plugin.submit.call_args_list]==list(range(4))
            assert all(call.args[1]>epoch for call in plugin.submit.call_args_list)
            assert plugin.submit.call_count==4
            w.stop_receiver()
            plugin.end_input.assert_called_once()
        finally:w._on_close();root.destroy();stop.set();server.close();worker.join(timeout=1.)
