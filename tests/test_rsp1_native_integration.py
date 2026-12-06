"""The App must use the original C++ Hann PSD and C++ power accumulator."""
import unittest
import os
import tempfile
import tkinter as tk
import numpy as np

from rsp1_native_integration import NativeNoncoherentIntegrator, NativeSpectrumAverager


class NativeIntegrationTests(unittest.TestCase):
    def test_app_panel_selects_cpp_and_exports_psd_with_backend_and_background_guard(self):
        from unittest import mock
        from app_settings import SOURCE_MODE_RSP1
        from spectrum_window import SpectrumWindow
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {'RTL_SDR_DATA_DIR':directory}):
            root = tk.Tk(); root.withdraw()
            try:
                window = SpectrumWindow(root, slot=0, settings={'mode':SOURCE_MODE_RSP1})
                window.withdraw()
                window.open_integration_window()
                window.integration_window.withdraw()
                self.assertIsInstance(window.integration, NativeNoncoherentIntegrator)
                frequencies = np.linspace(1419,1421,512)
                window.integration_frequency_mhz = frequencies
                window.integration.add(np.full(512,-60), .1)
                payload = window._integration_export_payload()
                self.assertEqual(payload['power_unit'],'dBFS/Hz')
                self.assertEqual(payload['integration_backend'],'F:/RSP1 C++ IncoherentIntegrator')
                self.assertEqual(payload['receiver_config']['spectrum_backend'],'rsp1_cpp_hann_psd_v1')
                window.background.config = {k:v for k,v in window._background_config().items()
                                            if k not in ('power_unit','spectrum_backend')}
                self.assertFalse(window._background_config_matches())
                window.receiver = type('NativeReceiver', (), {'continuous_fft':True})()
                window.integration_pending.append((frequencies,np.full(512,-60),512,512))
                window._reset_analysis_stream()
                self.assertFalse(window.integration_pending)
                self.assertEqual(window.integration.frame_count, 0)
                window.integration.close()
            finally:
                root.destroy()

    def test_cpp_average_is_linear_power_and_pause_reset_work(self):
        integration = NativeNoncoherentIntegrator(2.0, sample_rate_hz=1024)
        self.addCleanup(integration.close)
        a = np.full(512, -60.0); b = np.full(512, -50.0)
        self.assertTrue(integration.add(a, .5))
        self.assertTrue(integration.toggle_pause())
        self.assertFalse(integration.add(b, .5))
        self.assertTrue(integration.toggle_pause())
        self.assertTrue(integration.add(b, .5))
        self.assertEqual(integration.frame_count, 2)
        self.assertEqual(integration.power_unit, 'dBFS/Hz')
        np.testing.assert_allclose(integration.average_db(), -52.596373, atol=2e-5)
        integration.reset(1)
        self.assertIsNone(integration.average_db())
        self.assertEqual(integration.frame_count, 0)

    def test_cpp_hann_psd_matches_the_original_quick_spectrum_formula(self):
        rng = np.random.default_rng(20261114)
        size, fs = 1024, 1500000.0
        i = rng.integers(-6000, 6000, size*12, dtype=np.int16)
        q = rng.integers(-6000, 6000, size*12, dtype=np.int16)
        processor = NativeSpectrumAverager(size, 4, fs)
        self.addCleanup(processor.close)
        integration = NativeNoncoherentIntegrator(10.0, fs)
        self.addCleanup(integration.close)
        frames = []
        for offset in range(0, i.size, 319):
            for raw, display in processor.feed(i[offset:offset+319], q[offset:offset+319]):
                frames.append(raw)
                self.assertTrue(integration.add(raw, size/fs))
        self.assertEqual(len(frames), 12)
        x = (i.reshape(-1,size).astype(np.float64) +
             1j*q.reshape(-1,size).astype(np.float64))/32768.0
        window = np.hanning(size)
        spectrum = np.fft.fft(x*window, axis=1)
        expected = np.fft.fftshift(np.mean(np.abs(spectrum)**2, axis=0))/(fs*np.sum(window**2))
        np.testing.assert_allclose(integration.average_linear(), expected, rtol=2e-5, atol=1e-16)
        expected_last = 10*np.log10(np.fft.fftshift(np.abs(spectrum[-1])**2)/(fs*np.sum(window**2)))
        np.testing.assert_allclose(frames[-1], expected_last, atol=.001)

    def test_no_fft_spans_a_discontinuity(self):
        processor = NativeSpectrumAverager(512, 4, 1.5e6)
        self.addCleanup(processor.close)
        self.assertEqual(list(processor.feed(np.ones(300,dtype=np.int16),np.zeros(300,dtype=np.int16))), [])
        self.assertEqual(list(processor.feed(np.ones(300,dtype=np.int16),np.zeros(300,dtype=np.int16),True)), [])
        self.assertEqual(len(list(processor.feed(np.ones(212,dtype=np.int16),np.zeros(212,dtype=np.int16)))), 1)
