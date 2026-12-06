"""HIS2 firmware protocol, session boundaries and real loopback handshake."""
import queue
import socket
import struct
import threading
import time

import numpy as np
import pytest

from ad9361_receiver import Ad9361Receiver,BLOCK_SAMPLES

WIRE=struct.Struct('<4sHHIIIIHHIQQQiHHII')
N=8192;PER_PACKET=282


def packets(block_id,nonce,*,session=7,sample_rate=2500000,lo=1420655750,arm_tick=None):
    words=np.column_stack((np.full(N,-123),np.arange(N)%2048)).astype('<i2')
    arm_tick=block_id*100 if arm_tick is None else arm_tick
    return [WIRE.pack(b'HIS2',2,72,3,session,block_id,start,count,N,sample_rate,lo,1420405751,
                     arm_tick,60000,12,start//PER_PACKET,2000000,nonce)+words[start:start+count].tobytes()
            for start in range(0,N,PER_PACKET) for count in [min(PER_PACKET,N-start)]]


def assembler(nonce=123,**kwargs):
    from ad9361_receiver import His2Assembler
    return His2Assembler(nonce,**kwargs)


def test_his2_reorders_complete_capture_and_preserves_actual_radio_readback():
    a=assembler();result=None
    for p in packets(3,123)[::-1]:result=a.feed(p,now=1.) or result
    assert result is not None and result.discontinuity
    np.testing.assert_array_equal(result[0],(np.arange(N)%2048)*16)
    np.testing.assert_array_equal(result[1],-123*16)
    assert result.radio_metadata['sample_rate_hz']==2500000
    assert result.radio_metadata['center_hz']==1420655750
    assert result.radio_metadata['bandwidth_hz']==2000000
    assert a.complete_blocks==1


def test_old_nonce_and_conflicting_capture_metadata_are_rejected():
    a=assembler()
    for p in packets(0,456):assert a.feed(p,now=0.) is None
    assert a.old_session_packets==30
    old=packets(1,123,arm_tick=100);changed=packets(1,123,arm_tick=200)
    a.feed(old[0],now=0.)
    for p in changed[1:]:assert a.feed(p,now=.01) is None
    assert a.conflicting_blocks==1 and a.complete_blocks==0


def test_his2_same_config_keeps_blocks_but_session_or_rf_change_is_fatal():
    a=assembler()
    for p in packets(0,123):a.feed(p,now=0.)
    for p in packets(1,123,sample_rate=2000000):assert a.feed(p,now=.1) is None
    assert a.configuration_changes>0 and a.complete_blocks==1


def test_his2_duplicate_and_expired_blocks_do_not_reenter_exposure():
    a=assembler(timeout=.1)
    p=packets(0,123);a.feed(p[0],now=0.);a.expire(now=.2)
    for item in p:assert a.feed(item,now=.21) is None
    assert a.complete_blocks==0 and a.incomplete_blocks==1
    for item in packets(1,123):a.feed(item,now=.22)
    for item in packets(1,123):assert a.feed(item,now=.23) is None
    assert a.complete_blocks==1


@pytest.mark.parametrize('mutate',[
    lambda p:p[:4]+struct.pack('<H',1)+p[6:],
    lambda p:p[:-1],
    lambda p:p[:8]+struct.pack('<I',1)+p[12:],
    lambda p:p[:28]+struct.pack('<I',0)+p[32:],
])
def test_malformed_headers_never_produce_samples(mutate):
    a=assembler();assert a.feed(mutate(packets(0,123)[0])) is None
    assert a.invalid_packets==1


def test_real_loopback_handshake_uses_same_nonce_and_first_block_config():
    server=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);server.bind(('127.0.0.1',0));server.settimeout(3.)
    received=[];errors=[];stop=threading.Event()
    def board():
        try:
            while not stop.is_set():
                hello,peer=server.recvfrom(1024)
                assert len(hello)==8 and hello[:4]==b'HI21'
                nonce=struct.unpack_from('<I',hello,4)[0];received.append(nonce)
                if len(received)==1:
                    for p in packets(0,nonce):server.sendto(p,peer)
                if len(received)>=2:return
        except Exception as exc:
            if not stop.is_set():errors.append(exc)
    thread=threading.Thread(target=board);thread.start()
    output=queue.Queue();receiver=Ad9361Receiver(output,bind_host='127.0.0.1',port=0,
        protocol='HIS2',board_host='127.0.0.1',board_port=server.getsockname()[1])
    try:
        receiver.start(freq_hz=1420e6,fs_hz=40e6,bw_hz=5e6,gain_reduction=20,agc=False)
        block=output.get(timeout=3.)
        assert receiver.sample_rate_hz==2500000 and receiver.center_hz==1420655750
        assert receiver.bandwidth_hz==2000000 and receiver.gain_db==60.
        deadline=time.monotonic()+3.
        while len(received)<2 and time.monotonic()<deadline:time.sleep(.01)
        assert len(received)>=2 and len(set(received))==1 and not errors
        assert receiver.telemetry()['configuration_authority']=='HIS2_firmware_radio_readback'
        assert receiver.telemetry()['effective_seconds']==pytest.approx(N/2500000)
    finally:receiver.stop();stop.set();server.close();thread.join(timeout=1.)
