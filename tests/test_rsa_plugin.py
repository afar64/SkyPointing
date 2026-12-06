"""Synthetic API float IQ processed by the real, unchanged IF Average DLL."""
import hashlib
import os
from pathlib import Path
import time
from unittest import mock
import numpy as np
from ifaverage_plugin import IFAveragePlugin
from rsa_receiver import RsaIQBlock


def test_real_plugin_accepts_tiny_float32_records_and_infinite_average(tmp_path):
    project=Path(__file__).resolve().parents[1]
    exe=project/'work/rsa_plugin_20261117/host/IFAverageHost.exe'
    assert exe.is_file(),'Build the host with IFQ2 support before this test'
    original=project/'vendor/ifaverage_host/SDRSharp.Average.dll'
    before=hashlib.sha256(original.read_bytes()).hexdigest()
    settings=tmp_path/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
    (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 1\nAverage 2\n',encoding='utf-8')
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        bridge=IFAveragePlugin(executable=exe,hidden=True);bridge.start()
        try:
            deadline=time.monotonic()+12
            while bridge.ready is None and time.monotonic()<deadline:time.sleep(.02)
            assert bridge.ready is not None,bridge.status_text
            assert bridge.ready['sha256'].lower()==before
            n=8192;angle=2*np.pi*37*np.arange(n)/n
            def submit(index,amp,phase=0.):
                # Each capture has a fresh phase, but no coherent cancellation.
                b=RsaIQBlock((amp*np.cos(angle+phase)).astype(np.float32),
                    (amp*np.sin(angle+phase)).astype(np.float32),index*n,capture_id=index,timestamp=index*123456)
                assert bridge.submit(b,1,1420e6,3.5e6,burst=True)
            def wait_for(count):
                deadline=time.monotonic()+6
                while time.monotonic()<deadline:
                    s=bridge.request('status',spectrum=True)
                    if s['processed_ffts']>=count:return s
                    time.sleep(.01)
                raise AssertionError(bridge.status_text)
            for index,amp in enumerate((1e-7,2e-7,3e-7)):
                submit(index,amp,np.pi*(index%2));wait_for(index+1)
            state=wait_for(3);values=np.asarray(state['amplitude'])
            assert int(values.argmax())==n//2+37
            np.testing.assert_allclose(values.max(),2.5e-7*np.sqrt(n),rtol=.001)
            assert state['dropped_samples']==0 and state['burst_blocks']==3
            bridge.request('average',action='unlimited')
            bridge.request('average',action='reset')
            start=bridge.request('status')['processed_ffts']
            for index in range(4):
                submit(index+3,1e-7*(index+1),np.pi*index);wait_for(start+index+1)
            state=wait_for(start+4)
            assert state['unlimited_frame_count']==4
            np.testing.assert_allclose(max(state['amplitude']),np.sqrt(np.mean(np.square([1e-7,2e-7,3e-7,4e-7])))*np.sqrt(n),rtol=.001)
            assert abs(state['unlimited_effective_seconds']-4*n/3.5e6)<1e-12
            bridge.request('average',action='stop')
            frozen=bridge.request('status',spectrum=True)
            before_blocks=bridge.sent_blocks
            submit(8,1e-4)
            deadline=time.monotonic()+3
            while bridge.sent_blocks==before_blocks and time.monotonic()<deadline:time.sleep(.01)
            assert bridge.sent_blocks==before_blocks+1  # acknowledged, but stopped DSP must not integrate it
            stopped=bridge.request('status',spectrum=True)
            assert stopped['unlimited_frame_count']==4 and stopped['amplitude']==frozen['amplitude']
            assert stopped['processed_ffts']==frozen['processed_ffts']
        finally:bridge.close()
    assert hashlib.sha256(original.read_bytes()).hexdigest()==before
