"""Native capture transport and continuous FFT regressions; no hardware required."""
import io
import os
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import unittest
import threading
import time
from types import SimpleNamespace
from collections import deque
from unittest import mock

import numpy as np

from dsp import FrequencyAxis
from rsp1_native_integration import NativeSpectrumAverager
from rsp1_native_receiver import NativeIQBlock, NativeRsp1Receiver, _APP_BATCH_SAMPLES, _batch_iq_packets, read_iq_packet


def packet(i, q, first=0, flags=0):
    data = np.column_stack((i, q)).astype('<i2').tobytes()
    return struct.pack('<4sIIIQ', b'RSP1', 1, flags, len(i), first) + data


class PacketTests(unittest.TestCase):
    def test_app_batches_keep_sample_order_gaps_and_eof_tail(self):
        words = np.arange(_APP_BATCH_SAMPLES // 2 + 104, dtype=np.int16)
        gap = words.size * 2 + 601
        data = (packet(words[:1], -words[:1], 0) + packet(words, -words, 1)
                + packet(words, -words, 1 + words.size)
                + packet(words[:10], -words[:10], gap)
                + packet(words[10:30], -words[10:30], gap + 10, flags=1)
                + packet(words[30:40], -words[30:40], gap + 30))
        frames = list(_batch_iq_packets(io.BytesIO(data)))
        self.assertEqual([(b.first_sample, b.i.size, b.discontinuity) for b in frames],
                         [(0, 1, False), (1, words.size * 2, False), (gap, 10, False), (gap + 10, 30, True)])
        np.testing.assert_array_equal(frames[1].i, np.tile(words, 2))
        np.testing.assert_array_equal(frames[1].q, np.tile(-words, 2))
        np.testing.assert_array_equal(frames[-1].i, words[10:40])

    def test_partial_pipe_reads_preserve_signed_iq_and_position(self):
        class SlowPipe(io.BytesIO):
            def read(self, count=-1):
                return super().read(min(count, 3))
        block = read_iq_packet(SlowPipe(packet([1, -2], [5, -6], 123, 1)))
        np.testing.assert_array_equal(block.i, [1, -2])
        np.testing.assert_array_equal(block.q, [5, -6])
        self.assertEqual(block.first_sample, 123)
        self.assertTrue(block.discontinuity)

    def test_eof_is_distinguished_from_truncated_payload(self):
        self.assertIsNone(read_iq_packet(io.BytesIO()))
        with self.assertRaises(EOFError):
            read_iq_packet(io.BytesIO(packet([1], [2])[:-1]))

    def test_rejects_text_or_excessive_packet_length(self):
        for data in (b'Text output is not IQ!!!\n',
                     struct.pack('<4sIIIQ', b'RSP1', 1, 0, 2**30, 0)):
            with self.assertRaises(ValueError):
                read_iq_packet(io.BytesIO(data))


class ContinuousFftTests(unittest.TestCase):
    def test_actual_worker_uses_all_iq_but_integrates_unaveraged_frames(self):
        from spectrum_window import SpectrumWindow
        i = np.arange(6*512, dtype=np.int16)
        q = (np.sin(np.arange(i.size))*1000).astype(np.int16)
        chunks = queue.Queue()
        chunks.put(NativeIQBlock(i[:701], q[:701], 0))
        chunks.put(NativeIQBlock(i[701:], q[701:], 701))
        received = []
        worker = SimpleNamespace(
            receiver=SimpleNamespace(continuous_fft=True, initialized=True, last_error=''),
            iq_queue=chunks, analysis_stop=threading.Event(), analysis_epoch=0,
            analysis_nfft=512, analysis_average_frames=4, sample_rate_hz=1.5e6,
            center_hz=1420.5e6, frequency_axis=FrequencyAxis(), rfi_excise_enabled=False,
            analysis_lock=threading.Lock(), integration_pending=deque(),
            analysis_frames=0, analysis_samples=0,
            _append_iq=lambda a,b: received.append(a.size))
        worker._native_analysis_loop = lambda: SpectrumWindow._native_analysis_loop(worker)
        thread = threading.Thread(target=SpectrumWindow._analysis_loop, args=(worker,))
        thread.start()
        try:
            deadline = time.monotonic()+3
            while worker.analysis_frames < 6 and time.monotonic() < deadline:
                time.sleep(.01)
        finally:
            worker.analysis_stop.set(); thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(worker.analysis_frames, 6)
        self.assertEqual(worker.analysis_samples, i.size)
        self.assertEqual(sum(received), i.size)
        self.assertTrue(all(x[3] == 512 for x in worker.integration_pending))
        raw = [x[1] for x in worker.integration_pending]
        expected = 10*np.log10(np.mean([10.0**(x/10) for x in raw[-4:]], axis=0))
        np.testing.assert_allclose(worker.latest_fft[1], expected, atol=2e-5)
        self.assertGreater(float(np.max(np.abs(raw[-1]-worker.latest_fft[1]))), .1)

    def test_uses_all_complete_frames_across_callback_boundaries(self):
        processor = NativeSpectrumAverager(512, 4, 1.5e6)
        rng = np.random.default_rng(20261114)
        i = rng.integers(-6000, 6000, 512*4+27, dtype=np.int16)
        q = rng.integers(-6000, 6000, i.size, dtype=np.int16)
        frames = []
        for start in range(0, i.size, 137):
            frames.extend(processor.feed(i[start:start+137], q[start:start+137]))
        self.assertEqual(len(frames), 4)
        for index, (raw, averaged) in enumerate(frames):
            x = (i[index*512:(index+1)*512].astype(np.float32) +
                 1j*q[index*512:(index+1)*512].astype(np.float32)) / 32768.0
            window = np.hanning(512)
            psd = np.fft.fftshift(np.abs(np.fft.fft(x*window))**2)/(1.5e6*np.sum(window**2))
            expected = 10*np.log10(np.maximum(psd, 1e-300))
            np.testing.assert_allclose(raw, expected, atol=.001)
        expected_average = 10*np.log10(np.mean([10.0**(x[0]/10) for x in frames], axis=0))
        np.testing.assert_allclose(frames[-1][1], expected_average, atol=2e-5)

    def test_gap_discards_partial_fft_and_average_history(self):
        processor = NativeSpectrumAverager(512, 8, 1.5e6)
        list(processor.feed(np.full(700, 2000, dtype=np.int16), np.zeros(700, dtype=np.int16)))
        self.assertEqual(len(list(processor.feed(np.ones(300, dtype=np.int16),
                                                np.zeros(300, dtype=np.int16), True))), 0)
        frames = list(processor.feed(np.ones(212, dtype=np.int16), np.zeros(212, dtype=np.int16)))
        self.assertEqual(len(frames), 1)
        np.testing.assert_allclose(*frames[0], atol=2e-5)

    def test_power_average_reduces_noise_variance_without_losing_a_tone(self):
        rng = np.random.default_rng(20261114)
        processor = NativeSpectrumAverager(1024, 32, 1.5e6)
        raw, averaged = [], []
        for _ in range(160):
            x = 1000*np.exp(2j*np.pi*137*np.arange(1024)/1024)
            x += 200*(rng.standard_normal(1024) + 1j*rng.standard_normal(1024))
            a, b = next(processor.feed(x.real.astype(np.int16), x.imag.astype(np.int16)))
            raw.append(a); averaged.append(b)
        raw, averaged = np.asarray(raw)[64:], np.asarray(averaged)[64:]
        mask = np.ones(1024, dtype=bool); mask[645:653] = False; mask[508:517] = False
        self.assertLess(float(np.std(averaged[:, mask], axis=0).mean()),
                        float(np.std(raw[:, mask], axis=0).mean()) / 3)
        self.assertEqual(int(np.argmax(averaged[-1])), 512 + 137)


class NativeExecutableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = Path(os.environ.get('RSP1_CAPTURE_TEST_EXE', r'F:\RSP1\build-mingw\rsp1_capture.exe'))
        cls.dll = Path(os.environ.get('RSP1_FAKE_TEST_DLL', r'F:\RSP1\build-mingw\rsp1_fake_sdrplay_api.dll'))
        if not cls.exe.is_file() or not cls.dll.is_file():
            raise unittest.SkipTest('native capture build and offline API fixture are required')

    def environment(self, scenario='normal'):
        return {**os.environ, 'SDRPLAY_API_DLL': str(self.dll),
                'RSP1_FAKE_API_VERSION_SUCCESS': '1', 'RSP1_FAKE_DEVICE_PRESENT': '1',
                'RSP1_FAKE_STREAM_SUCCESS': '1', 'RSP1_FAKE_STREAM_SCENARIO': scenario}

    def test_real_cpp_process_streams_exact_iq_and_carries_source_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            for scenario in ('normal', 'gap', 'reset', 'overload'):
                result = subprocess.run([str(self.exe), '--stream-stdout', '--samples', '4',
                                         '--metadata', str(Path(directory)/f'{scenario}.json')],
                                        env=self.environment(scenario), capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 5 if scenario == 'gap' else 0,
                                 result.stderr.decode(errors='replace'))
                stream = io.BytesIO(result.stdout)
                blocks = []
                while (block := read_iq_packet(stream)) is not None:
                    blocks.append(block)
                np.testing.assert_array_equal(np.concatenate([b.i for b in blocks]), [1,-2,3,-4])
                np.testing.assert_array_equal(np.concatenate([b.q for b in blocks]), [5,-6,7,-8])
                if scenario in ('gap','reset'):
                    self.assertTrue(blocks[-1].discontinuity)
                self.assertIn(b'API close: success', result.stderr)

    def test_adapter_stops_and_releases_native_process_then_restarts(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {
            **self.environment(), 'RSP1_CAPTURE_EXE': str(self.exe), 'RTL_SDR_DATA_DIR': directory}):
            receiver = NativeRsp1Receiver(queue.Queue(maxsize=4))
            self.addCleanup(receiver.stop)
            args = dict(freq_hz=1420.5e6, fs_hz=1.5e6, bw_hz=1.536e6,
                        agc=False, agc_setpoint=-60, gain_reduction=40, lna_state=0)
            for _ in range(2):
                receiver.start(**args)
                self.assertTrue(receiver.initialized)
                np.testing.assert_array_equal(receiver.iq_queue.get(timeout=2).i, [1,-2,3,-4])
                process = receiver._process
                receiver.stop()
                self.assertEqual(process.returncode, 130)
                self.assertFalse(receiver.initialized)
                self.assertEqual(receiver.effective_sample_rate_hz, 1.5e6)


if __name__ == '__main__':
    unittest.main()
