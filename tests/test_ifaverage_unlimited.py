"""Actual modified plugin DLL: unlimited mode is controlled in the author panel."""
import hashlib,json,os,time
from unittest import mock

import numpy as np
import pytest

from app_settings import resource_path
from ifaverage_plugin import IFAveragePlugin
from rtl_sdr_receiver import IQSampleBlock


def test_real_dll_unlimited_control_retains_old_frames_stops_and_exports(tmp_path):
    exe=resource_path('ifaverage_host/IFAverageHost.exe')
    settings=tmp_path/'ifaverage_settings/channel_0';settings.mkdir(parents=True)
    (settings/'SDRSharp.Average.settings.txt').write_text('Max_BufferSize 8192\nIntermediate_average 10\nAverage 2\n',encoding='utf-8')
    with mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':str(tmp_path)}):
        bridge=IFAveragePlugin(executable=exe,hidden=True);bridge.start()
        try:
            deadline=time.monotonic()+12
            while bridge.ready is None and bridge.alive and time.monotonic()<deadline:time.sleep(.02)
            assert bridge.ready,bridge.status_text
            data=bridge.request('average',action='unlimited')
            assert data['unlimited_average'] and data['unlimited_frame_count']==0
            n=8192;angle=2*np.pi*37*np.arange(n)/n;reference=[]
            def send(amplitude,index):
                i=np.rint(amplitude*np.cos(angle)).astype(np.int16);q=np.rint(amplitude*np.sin(angle)).astype(np.int16)
                assert bridge.submit(IQSampleBlock(i,q,index*n),0,1420e6,2.5e6,burst=True)
                spectrum=np.fft.fftshift(np.abs(np.fft.fft((i.astype(float)+1j*q)/32768))**2)/(n*2.5e6)
                return spectrum
            for index,a in enumerate((100,300,500)):reference.append(send(a,index))
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                data=bridge.request('status',spectrum=True)
                if data['unlimited_frame_count']==3:break
                time.sleep(.01)
            assert data['unlimited_frame_count']==3
            expected=np.mean(reference,axis=0)
            np.testing.assert_allclose(data['amplitude'][n//2+37]**2/2.5e6,expected[n//2+37],rtol=1e-6)
            assert data['unlimited_storage_bytes']==n*8
            bridge.request('average',action='pause');send(1000,3);time.sleep(.1)
            assert bridge.request('status')['unlimited_frame_count']==3
            bridge.request('average',action='resume');reference.append(send(200,4))
            deadline=time.monotonic()+3
            while bridge.request('status')['unlimited_frame_count']<4 and time.monotonic()<deadline:time.sleep(.01)
            stopped=bridge.request('average',action='stop')
            assert stopped['unlimited_stopped'] and stopped['unlimited_frame_count']==4
            before=bridge.request('status',spectrum=True)['amplitude']
            send(1200,5);time.sleep(.1)
            assert bridge.request('status',spectrum=True)['amplitude']==before
            path=tmp_path/'actual_plugin_spectrum.json'
            bridge.request('average',action='save',path=str(path))
            export=json.loads(path.read_text(encoding='utf-8'))
            assert export['frame_count']==4 and export['stopped'] and export['duration_seconds'] is None
            assert export['effective_seconds']==pytest.approx(4*n/2.5e6)
            np.testing.assert_allclose(export['mean_psd_linear'][n//2+37],np.mean(reference,axis=0)[n//2+37],rtol=1e-6)
            bridge.request('average',action='reset')
            assert bridge.request('status')['unlimited_frame_count']==0
        finally:bridge.close()
        assert bridge.process.poll()==0
        assert 'UnlimitedAverage True' in (settings/'SDRSharp.Average.settings.txt').read_text()


def test_real_dll_checkpoints_keep_old_epoch_and_survive_process_exit(tmp_path, monkeypatch):
    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    bridge = IFAveragePlugin(hidden=True)
    bridge.start()
    try:
        deadline = time.monotonic()+12
        while bridge.ready is None and bridge.alive and time.monotonic() < deadline:
            time.sleep(.02)
        assert bridge.ready, bridge.status_text
        if not bridge.ready.get('integration_checkpoints') and not os.environ.get('RTL_SDR_IFAVERAGE_HOST_DIR'):
            pytest.skip('Set RTL_SDR_IFAVERAGE_HOST_DIR to a host rebuilt from the current source')
        assert bridge.ready.get('integration_checkpoints')
        bridge.request('average', action='unlimited')
        n = 8192
        angle = 2*np.pi*37*np.arange(n)/n
        words = np.rint(200*np.cos(angle)).astype(np.int16)
        quadrature = np.rint(200*np.sin(angle)).astype(np.int16)
        archive = tmp_path/'exports'/'integration_checkpoints'/'channel_0'

        def feed(center, epoch, count):
            for index in range(count):
                assert bridge.submit(IQSampleBlock(words, quadrature, index*n), epoch, center, 2e6, burst=True)

        def wait_for(predicate):
            deadline = time.monotonic()+6
            while time.monotonic() < deadline:
                if predicate(): return
                time.sleep(.025)
            pytest.fail(bridge.status_text)

        bridge.register_capture_context(3, {'gain_db': 41, 'source': 'synthetic_test'})
        feed(1419.5e6, 3, 3)
        wait_for(lambda: bridge.request('status')['unlimited_frame_count'] == 3)
        wait_for(lambda: len(list(archive.glob('ifaverage_*.json'))) == 1)
        bridge.register_capture_context(4, {'gain_db': 42, 'source': 'synthetic_test'})
        feed(1420e6, 4, 1)
        wait_for(lambda: len(list(archive.glob('ifaverage_*.json'))) == 2)
        bridge.process.kill()
        bridge.process.wait(timeout=3)
        old, new = sorted((json.loads(p.read_text(encoding='utf-8')) for p in archive.glob('ifaverage_*.json')),
                          key=lambda snapshot: snapshot['input_epoch'])
        assert old['frame_count'] == 3 and new['frame_count'] == 1
        assert old['receiver_config']['gain_db'] == 41 and new['receiver_config']['gain_db'] == 42
        assert old['frequency_hz'][n//2] == 1419.5e6 and new['frequency_hz'][n//2] == 1420e6
        assert old['effective_seconds'] == pytest.approx(3*n/2e6)
        assert np.argmax(new['mean_psd_linear']) == n//2+37
    finally:
        bridge.close()
