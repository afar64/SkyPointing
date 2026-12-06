"""Actual plugin-DLL transport contract, not an alternate averaging algorithm."""
import hashlib
import os
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from dsp import IQChunkReader
from ifaverage_plugin import HEADER, IFAveragePlugin, STREAM_QUEUE_CAPACITY, iq_packet
from rtl_sdr_receiver import IQSampleBlock


def test_wire_preserves_signed_int16_samples_and_capture_boundary():
    i=np.array([-32768,-16,0,16,32752],dtype=np.int16);q=i[::-1].copy()
    packet=iq_packet((i,q),5,1420e6,40e6,rtl=False,reset=True)
    magic,count,flags,epoch,center,rate=HEADER.unpack_from(packet)
    assert (magic,count,flags,epoch,center,rate)==(b'IFQ1',5,2,5,1420e6,40e6)
    words=np.frombuffer(packet,dtype='<i2',offset=HEADER.size).reshape(-1,2)
    np.testing.assert_array_equal(words[:,0],i);np.testing.assert_array_equal(words[:,1],q)


def test_rsp1_native_block_object_preserves_sample_identity_and_signed_iq():
    from rsp1_native_receiver import NativeIQBlock
    block=NativeIQBlock(np.array([-32768,30000],dtype=np.int16),np.array([123,-456],dtype=np.int16),1337)
    bridge=IFAveragePlugin(executable='unused');bridge._thread=SimpleNamespace(is_alive=lambda:True);bridge.ready={}
    assert bridge.submit(block,1,1420e6,1.5e6)
    packet=bridge._queue.get_nowait().packet()
    np.testing.assert_array_equal(np.frombuffer(packet,dtype='<i2',offset=HEADER.size),[-32768,123,30000,-456])
    assert bridge._expected==1339


def test_his1_partial_block_cannot_be_fed_as_an_independent_capture():
    with pytest.raises(ValueError,match='8192'):
        iq_packet((np.zeros(512,dtype=np.int16),)*2,0,1420e6,40e6,burst=True)


def test_raw_tap_receives_original_blocks_before_dsp_normalization():
    source=queue.Queue();blocks=[]
    for index in range(2):
        block=IQSampleBlock(np.full(256,index+1,dtype=np.int16),np.zeros(256,dtype=np.int16),index*256)
        source.put(block);blocks.append(block)
    received=[];reader=IQChunkReader(source,threading.Event(),None,on_block=received.append)
    assert reader.read_into(np.empty(512,dtype=np.complex64),512)
    assert all(a is b for a,b in zip(received,blocks))
    np.testing.assert_array_equal(received[0][0],1)


def test_bridge_queue_is_bounded_and_next_packet_exposes_loss():
    bridge = IFAveragePlugin(executable='unused')
    bridge._thread = SimpleNamespace(is_alive=lambda: True)
    bridge.ready = {}
    samples = np.zeros(512, dtype=np.int16)
    capacity = STREAM_QUEUE_CAPACITY

    def submit(index):
        block = IQSampleBlock(samples, samples, index * samples.size)
        return bridge.submit(block, 0, 1420e6, 2e6)

    for index in range(capacity):
        assert submit(index)
    assert not submit(capacity)
    progress = bridge.diagnostics_progress(time.monotonic())
    assert progress['queued_blocks'] == progress['queue_capacity_blocks'] == capacity
    assert progress['bridge_dropped_blocks'] == 1

    bridge._queue.get_nowait()  # The sender makes room for one block.
    assert submit(capacity + 1)
    flags = [HEADER.unpack_from(bridge._queue.get_nowait().packet())[2] for _ in range(capacity)]
    assert not any(flag & 2 for flag in flags[:-1])
    assert flags[-1] & 2

    assert submit(capacity + 2)
    assert not (HEADER.unpack_from(bridge._queue.get_nowait().packet())[2] & 2)


def test_expected_his1_gaps_do_not_clear_the_original_plugin_average():
    bridge=IFAveragePlugin(executable='unused')
    bridge._thread=SimpleNamespace(is_alive=lambda:True);bridge.ready={}
    flags=[]
    for index in (0,3):
        block=IQSampleBlock(np.zeros(8192,dtype=np.int16),np.zeros(8192,dtype=np.int16),index*8192)
        block.discontinuity=True
        bridge.submit(block,0,1420e6,40e6,burst=True)
        flags.append(HEADER.unpack_from(bridge._queue.get_nowait().packet())[2])
    assert flags==[3,1]


def test_app_routes_raw_blocks_to_plugin_without_using_its_averaged_psd():
    from spectrum_window import SpectrumWindow
    block=IQSampleBlock(np.ones(8192,dtype=np.int16),np.zeros(8192,dtype=np.int16),0)
    for kind in ('rtl','rsp1'):
        plugin=SimpleNamespace(submit=mock.Mock())
        host=SimpleNamespace(ifaverage_plugin=plugin,receiver=SimpleNamespace(
            continuous_fft=kind=='rsp1'),analysis_epoch=3,center_hz=1420e6,sample_rate_hz=40e6)
        host._observe_iq_block=SpectrumWindow._observe_iq_block.__get__(host)
        host._submit_ifaverage_iq=SpectrumWindow._submit_ifaverage_iq.__get__(host)
        SpectrumWindow._forward_ifaverage_iq(host,block)
        plugin.submit.assert_called_once_with(block,3,1420e6,40e6,burst=False,rtl=kind=='rtl')


def test_rapid_restart_queues_stop_before_new_epoch_and_discards_pending_old_blocks():
    bridge=IFAveragePlugin(executable='unused')
    bridge._thread=SimpleNamespace(is_alive=lambda:True);bridge.ready={}
    block=IQSampleBlock(np.zeros(8192,dtype=np.int16),np.ones(8192,dtype=np.int16),0)
    bridge.register_capture_context(3,{'gain_db':20.})
    assert bridge.submit(block,3,1420e6,3e6,burst=True)
    in_flight=bridge._queue.get_nowait()
    assert bridge.submit(block,3,1420e6,3e6,burst=True)
    bridge.end_input()
    bridge.register_capture_context(4,{'gain_db':60.})
    assert bridge.submit(block,4,1420e6,3e6,burst=True)
    assert in_flight.epoch==3 and in_flight.context['gain_db']==20.
    assert bridge.dropped_blocks==1
    assert bridge._queue.get_nowait() is None
    restarted=bridge._queue.get_nowait()
    assert restarted.epoch==4 and restarted.flags==3 and restarted.context['gain_db']==60.


def test_real_dll_host_renders_original_controls_and_computes_plugin_average(tmp_path):
    executable=Path(__file__).resolve().parents[1]/'vendor/ifaverage_host/IFAverageHost.exe'
    if not executable.exists():pytest.skip('Build real native plugin host first')
    settings=tmp_path/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
    (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\n',encoding='utf-8')
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        bridge=IFAveragePlugin(executable=executable,hidden=True);bridge.start()
        try:
            deadline=time.monotonic()+10
            while bridge.ready is None and bridge.alive and time.monotonic()<deadline:time.sleep(.02)
            assert bridge.ready is not None,bridge.status_text
            assert bridge.ready['controls_type']=='SDRSharp.Average.ControlPanel'
            assert bridge.ready['spectrum_type']=='SDRSharp.Average.IFAverageWindow'
            original=executable.parent/'SDRSharp.Average.dll'
            assert bridge.ready['sha256'].lower()==hashlib.sha256(original.read_bytes()).hexdigest()
            n=8192;angle=2*np.pi*37*np.arange(n)/n
            for index,amplitude in enumerate((100,200,300)):
                block=IQSampleBlock(np.rint(amplitude*np.cos(angle)).astype(np.int16),np.rint(amplitude*np.sin(angle)).astype(np.int16),index*n)
                assert bridge.submit(block,0,1420e6,40e6,burst=True)
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                data=bridge.request('status',spectrum=True)
                if data['processed_ffts']>=3:break
                time.sleep(.02)
            assert data['processed_ffts']==3 and data['dropped_samples']==0
            values=np.array(data['amplitude']);assert np.argmax(values)==n//2+37
            assert values.max()==pytest.approx(250/32768*np.sqrt(n),rel=.001)
            assert data['burst_blocks']==3
            # A silent board must not permanently sever App -> plugin input.
            time.sleep(3.)
            block=IQSampleBlock(np.rint(400*np.cos(angle)).astype(np.int16),np.rint(400*np.sin(angle)).astype(np.int16),3*n)
            assert bridge.submit(block,0,1420e6,40e6,burst=True)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                data=bridge.request('status',spectrum=True)
                if data['processed_ffts']>=4:break
                time.sleep(.02)
            assert data['processed_ffts']==4 and not bridge.failed
            deadline=time.monotonic()+2
            while bridge.sent_blocks<4 and time.monotonic()<deadline:time.sleep(.02)
            assert bridge.sent_blocks==4 and bridge.last_ack_monotonic is not None
            assert 0<=bridge.plugin_processed_ffts<=data['processed_ffts']
            values=np.array(data['amplitude'])
            bridge.end_input();time.sleep(.15)
            stopped=bridge.request('status',spectrum=True)
            np.testing.assert_array_equal(stopped['amplitude'],values)
        finally:bridge.close()
        assert bridge.process.poll()==0
