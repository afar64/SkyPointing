"""RSA float IQ and capture boundaries; fake API, never USB hardware."""
import queue
import threading
import time
import numpy as np
import pytest
from rsa_receiver import RsaReceiver,RsaIQBlock
from ifaverage_plugin import iq_packet,HEADER
from dsp import IQChunkReader


def test_float_wire_retains_sub_int16_signals_without_gain_rescaling():
    i=np.array([1e-9,-2e-8,.0000123],np.float32);q=-i
    b=RsaIQBlock(i,q,0,capture_id=1,timestamp=500)
    packet=iq_packet(b,7,1420e6,3.5e6)
    assert HEADER.unpack_from(packet)[:4]==(b'IFQ2',3,0,7)
    data=np.frombuffer(packet,dtype='<f4',offset=HEADER.size).reshape(-1,2)
    np.testing.assert_array_equal(data[:,0],i);np.testing.assert_array_equal(data[:,1],q)
    assert np.count_nonzero(data)==6


def test_app_dsp_uses_api_float_scale_and_never_stitches_independent_records():
    q=queue.Queue();stop=threading.Event()
    q.put(RsaIQBlock(np.ones(600,np.float32)*1e-5,np.zeros(600,np.float32),0,capture_id=0,timestamp=0))
    q.put(RsaIQBlock(np.ones(600,np.float32)*2e-5,np.zeros(600,np.float32),600,capture_id=1,timestamp=50))
    reader=IQChunkReader(q,stop,None);frame=np.empty(512,np.complex64)
    assert reader.read_into(frame,512);np.testing.assert_allclose(frame,1e-5)
    assert reader.read_into(frame,512);np.testing.assert_allclose(frame,2e-5)
    assert reader.discarded_partial_samples==88 and reader.discontinuities==2


def test_float_independent_capture_has_generic_boundary_flag():
    b=RsaIQBlock(np.ones(8192,np.float32)*1e-5,np.zeros(8192,np.float32),0,capture_id=1,timestamp=0)
    packet=iq_packet(b,1,1420e6,3.5e6,burst=True)
    assert HEADER.unpack_from(packet)[:3]==(b'IFQ2',8192,1)


class FakeDevice:
    def __init__(self):self.index=0;self.closed=False
    def open(self,*args,**kwargs):
        return dict(model='RSA306B',serial='SIMULATED',api_version='fake',sample_rate_hz=3.5e6,
            center_hz=1420e6,bandwidth_hz=2e6,reference_dbm=0.,record_length=8192,
            timestamp_rate_hz=1000000,warmup_complete=False,continuous_gapless_stream=False)
    def read(self,stop):
        if self.index>=4:stop.wait(.05);return None
        self.index+=1
        values=np.ones(8192,np.complex64)*1e-5
        if self.index==3:values[0]=np.nan
        return values,100000*self.index,(1 if self.index==2 else 0)
    def close(self):self.closed=True


def test_receiver_uses_readback_rejects_bad_records_and_releases_device():
    q=queue.Queue(maxsize=16);device=FakeDevice();r=RsaReceiver(q,device_factory=lambda:device)
    r.start(freq_hz=1420e6,fs_hz=40e6,bw_hz=2e6,gain_reduction=0)
    deadline=time.monotonic()+2
    while r.telemetry()['records_received']<4 and time.monotonic()<deadline:time.sleep(.01)
    r.stop();stats=r.telemetry()
    assert device.closed and not r.initialized
    assert r.effective_sample_rate_hz==3500000
    assert stats['complete_blocks']==2 and stats['records_rejected']==2
    assert stats['effective_seconds']==2*8192/3500000
    assert stats['acquisition_status_or']==1 and q.qsize()==2
    first,second=q.get(),q.get()
    assert first.discontinuity and second.discontinuity
    assert first.capture_id==1 and second.capture_id==4


def test_open_failure_closes_device_and_never_claims_started():
    device=FakeDevice()
    def broken(*args,**kwargs):raise RuntimeError('USB absent')
    device.open=broken;r=RsaReceiver(queue.Queue(),device_factory=lambda:device)
    with pytest.raises(RuntimeError,match='USB absent'):
        r.start(freq_hz=1420e6,fs_hz=3.5e6,bw_hz=2e6,gain_reduction=0)
    assert device.closed and not r.initialized


def test_second_app_channel_cannot_reconfigure_process_wide_rsa_api():
    first=RsaReceiver(queue.Queue(),device_factory=FakeDevice)
    second=RsaReceiver(queue.Queue(),device_factory=FakeDevice)
    try:
        first.start(freq_hz=1420e6,fs_hz=3.5e6,bw_hz=2e6)
        with pytest.raises(RuntimeError,match='已有RSA采集会话'):
            second.start(freq_hz=1400e6,fs_hz=3.5e6,bw_hz=2e6)
        assert first.initialized
    finally:first.stop();second.stop()
