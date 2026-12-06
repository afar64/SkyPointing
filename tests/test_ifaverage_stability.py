"""Regression tests for the real IF Average DLL and its App IQ transport."""
import os
import time
import socket
from datetime import datetime
from unittest import mock

import numpy as np
import pytest

from ifaverage_plugin import IFAveragePlugin
from rtl_sdr_receiver import IQSampleBlock


def test_independent_iq_bridge_gap_preserves_sliding_history(tmp_path):
    settings = tmp_path / 'ifaverage_settings/channel_0'
    settings.mkdir(parents=True)
    (settings / 'SDRSharp.Average.settings.txt').write_text(
        'Max_BufferSize 2048\nIntermediate_average 1\nAverage 8\n', encoding='utf-8')
    with mock.patch.dict(os.environ, {'RTL_SDR_DATA_DIR': str(tmp_path)}):
        bridge = IFAveragePlugin(hidden=True)
        bridge.start()
        try:
            wait_for(lambda: bridge.ready or bridge.failed, 12)
            assert bridge.ready, bridge.message
            if ('sliding_window_ffts' not in bridge.request('status')
                    and not os.environ.get('RTL_SDR_IFAVERAGE_HOST_DIR')):
                pytest.skip('Set RTL_SDR_IFAVERAGE_HOST_DIR to the rebuilt host')
            n = 8192
            wave = np.exp(2j * np.pi * 37 * np.arange(n) / 2048)

            def feed(amplitude, start):
                iq = amplitude * wave
                assert bridge.submit(IQSampleBlock(np.rint(iq.real).astype(np.int16),
                                                   np.rint(iq.imag).astype(np.int16), start),
                                     0, 1420655750, 3e6, burst=True)

            feed(100, 0)
            wait_for(lambda: bridge.request('status')['processed_ffts'] == 4)
            with bridge._input_gate:
                bridge._gap = True
            feed(300, 2 * n)
            wait_for(lambda: bridge.request('status')['processed_ffts'] == 8)
            data = bridge.request('status', spectrum=True)
            np.testing.assert_allclose(data['amplitude'][1024 + 37],
                                       200 / 32768 * np.sqrt(2048), rtol=.002)
            assert data['sliding_window_ffts'] == 8
            assert data['sliding_window_seconds'] == 8 * 2048 / 3e6
            settings = bridge.request('configure', display_gain=15, display_level=45)
            assert settings['display_gain'] == 15 and settings['display_level'] == 45
            after = bridge.request('status', spectrum=True)
            assert after['amplitude'] == data['amplitude']
        finally:
            bridge.close()


def wait_for(predicate, seconds=6):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = predicate()
        if result:
            return result
        time.sleep(.02)
    raise AssertionError('Condition did not complete within timeout')


def test_segmented_point_excludes_prestart_samples_and_exports_disjoint_psds(tmp_path, monkeypatch):
    if not os.environ.get('RTL_SDR_IFAVERAGE_HOST_DIR'):
        pytest.skip('Set RTL_SDR_IFAVERAGE_HOST_DIR to the host under test')
    monkeypatch.setenv('RTL_SDR_DATA_DIR', str(tmp_path))
    bridge = IFAveragePlugin(hidden=True)
    bridge.start()
    try:
        wait_for(lambda: bridge.ready or bridge.failed, 12)
        assert bridge.ready, bridge.message
        bridge.request('configure', fft_size=2048, intermediate=1, dynamic_groups=20, dc_removal=True)
        angle = 2*np.pi*37*np.arange(8192)/2048

        def feed(amplitude):
            start = bridge.sent_blocks
            assert bridge.submit(IQSampleBlock(np.rint(amplitude*np.cos(angle)).astype(np.int16),
                                               np.rint(amplitude*np.sin(angle)).astype(np.int16), start*8192),
                                 1, 1420655750, 3e6, burst=True)
            wait_for(lambda: bridge.sent_blocks > start)

        feed(12000)
        status = wait_for(lambda: (s := bridge.request_scan('status'))['ready'] and s)
        started = bridge.request_scan('begin', point_id='two_bins', duration_seconds=2,
                                      expected_config_id=status['config_id'], segment_count=2)
        assert started['state'] == 'collecting'
        deadline = time.monotonic() + 2.25
        while time.monotonic() < deadline:
            elapsed = time.time() - datetime.fromisoformat(started['started_utc']).timestamp()
            if abs(elapsed - 1) > .1:
                feed(1000 if elapsed < 1 else 2000)
            time.sleep(.06)
        result = wait_for(lambda: (r := bridge.request_scan('poll', point_id='two_bins'))['state'] != 'collecting' and r)
        assert result['state'] == 'complete', result['reason']
        a, b = result['segments']
        assert a['last_callback_utc_unix'] < b['first_callback_utc_unix']
        assert a['frame_count'] + b['frame_count'] == result['frame_count']
        peak = 1024 + 37
        assert a['mean_power_linear'][peak] == pytest.approx((1000/32768)**2*2048/3e6, rel=.002)
        assert b['mean_power_linear'][peak] == pytest.approx((2000/32768)**2*2048/3e6, rel=.002)
        np.testing.assert_allclose(result['mean_power_linear'], np.average(
            [a['mean_power_linear'], b['mean_power_linear']], weights=[a['frame_count'], b['frame_count']], axis=0))
    finally:
        bridge.close()


def test_history_limit_does_not_disconnect_real_plugin(tmp_path):
    settings = tmp_path / 'ifaverage_settings/channel_0'
    settings.mkdir(parents=True)
    (settings / 'SDRSharp.Average.settings.txt').write_text(
        'Max_BufferSize 4096\nIntermediate_average 1\nAverage 8119\n', encoding='utf-8')
    with mock.patch.dict(os.environ, {'RTL_SDR_DATA_DIR': str(tmp_path)}):
        bridge = IFAveragePlugin(hidden=True)
        bridge.start()
        try:
            wait_for(lambda: bridge.ready or bridge.failed, 12)
            assert bridge.ready, bridge.message
            n = 8192
            angle = 2 * np.pi * 37 * np.arange(n) / 4096
            block = IQSampleBlock((100 * np.cos(angle)).astype(np.int16),
                                  (100 * np.sin(angle)).astype(np.int16), 0)
            assert bridge.submit(block, 0, 1420e6, 2.5e6, burst=True)
            wait_for(lambda: bridge.sent_blocks > 0 or bridge.failed)
            assert not bridge.failed, bridge.message
            data = bridge.request('status', spectrum=True)
            assert data['dynamic_groups'] * data['frame_size'] * 8 <= 128 * 1024 * 1024
            wait_for(lambda: bridge.request('status')['processed_ffts'] >= 2)
        finally:
            bridge.close()


def test_original_controls_switch_and_transport_recovery(tmp_path):
    settings = tmp_path / 'ifaverage_settings/channel_0'
    settings.mkdir(parents=True)
    (settings / 'SDRSharp.Average.settings.txt').write_text(
        'Max_BufferSize 2048\nIntermediate_average 1\nAverage 8119\n', encoding='utf-8')
    with mock.patch.dict(os.environ, {'RTL_SDR_DATA_DIR': str(tmp_path)}):
        bridge = IFAveragePlugin(hidden=True)
        bridge.start()
        try:
            wait_for(lambda: bridge.ready or bridge.failed, 12)
            n=8192
            angle=2*np.pi*37*np.arange(n)/n
            i=np.rint(100*np.cos(angle)+700).astype(np.int16)
            q=np.rint(100*np.sin(angle)-500).astype(np.int16)
            for index in range(24):
                size=(2048,4096,8192)[index%3]
                data=bridge.request('configure',fft_size=size,dc_removal=bool(index%2))
                assert data['frame_size']==size
                assert data['dynamic_groups']*size*8<=128*1024*1024
                if index%4==0:bridge.end_input()
                sent=bridge.sent_blocks
                assert bridge.submit(IQSampleBlock(i,q,index*n),0,1420e6,2.5e6,burst=True)
                wait_for(lambda: bridge.sent_blocks>sent or bridge.failed)
                assert not bridge.failed,bridge.message
                assert bridge.request('status')['processing_error']==''
            # Force loss after an acknowledged block. The next packet is never
            # replayed; later packets must reconnect without replacing the host.
            original_pid=bridge.ready['pid']
            bridge._socket.shutdown(socket.SHUT_RDWR)
            for index in range(24,32):
                bridge.submit(IQSampleBlock(i,q,index*n),0,1420e6,2.5e6,burst=True)
                time.sleep(.1)
            wait_for(lambda: bridge.sent_blocks>=25)
            assert not bridge.failed and bridge.ready['pid']==original_pid
            assert bridge.dropped_blocks>=1
            assert bridge.request('status')['processed_ffts']>24
        finally:
            bridge.close()


def test_plugin_dc_rejection_preserves_off_center_tone(tmp_path):
    settings = tmp_path / 'ifaverage_settings/channel_0'
    settings.mkdir(parents=True)
    (settings / 'SDRSharp.Average.settings.txt').write_text(
        'Max_BufferSize 8192\nIntermediate_average 1\nAverage 1\nRemoveDC True\n', encoding='utf-8')
    with mock.patch.dict(os.environ, {'RTL_SDR_DATA_DIR': str(tmp_path)}):
        bridge = IFAveragePlugin(hidden=True)
        bridge.start()
        try:
            wait_for(lambda: bridge.ready or bridge.failed, 12)
            n = 8192
            angle = 2 * np.pi * 37 * np.arange(n) / n
            i = np.rint(100 * np.cos(angle) + 700).astype(np.int16)
            q = np.rint(100 * np.sin(angle) - 500).astype(np.int16)
            assert bridge.submit(IQSampleBlock(i, q, 0), 0, 1420e6, 2.5e6, burst=True)
            wait_for(lambda: bridge.request('status')['processed_ffts'] >= 1)
            data = bridge.request('status', spectrum=True)
            amplitude = np.array(data['amplitude'])
            assert amplitude.argmax() == n // 2 + 37
            assert amplitude[n // 2] < amplitude.max() * 1e-5
            np.testing.assert_allclose(amplitude[n // 2 + 37], 100 / 32768 * np.sqrt(n), rtol=.001)
        finally:
            bridge.close()
