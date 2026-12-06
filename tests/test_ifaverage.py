"""Two-stage, continuously updating IF Average for the integration panel."""
import os
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest import mock

import numpy as np

from integration import IFAverageIntegrator, NoncoherentIntegrator
from rsp1_native_integration import NativeNoncoherentIntegrator


class IFAverageTests(unittest.TestCase):
    def test_intermediate_groups_then_exact_sliding_power_average(self):
        average = IFAverageIntegrator(intermediate_frames=2, dynamic_groups=2)
        self.addCleanup(average.close)
        for power in (1.,3.):
            average.add(np.array([10*np.log10(power)]), .5)
        np.testing.assert_allclose(average.average_linear(), [2.])
        for power in (5.,7.):
            average.add(np.array([10*np.log10(power)]), .5)
        np.testing.assert_allclose(average.average_linear(), [4.])
        for power in (9.,11.):
            average.add(np.array([10*np.log10(power)]), .5)
        np.testing.assert_allclose(average.average_linear(), [8.])
        self.assertEqual(average.frame_count,6)
        self.assertEqual(average.window_frame_count,4)
        self.assertEqual(average.window_seconds,2.)
        self.assertFalse(average.finished)

    def test_partial_group_is_not_published_and_pause_freezes_it(self):
        average = IFAverageIntegrator(intermediate_frames=2, dynamic_groups=1)
        average.add(np.array([0.]), .1)
        self.assertIsNone(average.average_linear())
        self.assertTrue(average.toggle_pause())
        self.assertFalse(average.add(np.array([50.]), .1))
        self.assertTrue(average.toggle_pause())
        average.add(np.array([10.]), .1)
        np.testing.assert_allclose(average.average_db(),[7.4036269],atol=1e-5)
        average.reset()
        self.assertEqual(average.frame_count,0)
        self.assertEqual(average.partial_frame_count,0)
        self.assertIsNone(average.average_linear())

    def test_native_cpp_intermediate_works_and_continues_past_duration(self):
        average = IFAverageIntegrator(2,2, accumulator_factory=lambda duration:
            NativeNoncoherentIntegrator(duration,1024), native_backend=True)
        self.addCleanup(average.close)
        average.reset(.1)
        for power in (1.,3.,5.,7.,9.,11.):
            average.add(np.full(512,10*np.log10(power)), .5)
        np.testing.assert_allclose(average.average_linear(),8.,atol=1e-6)
        self.assertEqual(average.power_unit,'dBFS/Hz')
        self.assertFalse(average.finished)

    def test_limits_reject_invalid_and_excessive_memory(self):
        for m,n in ((0,4),(2,0),(1.5,4),(-1,4)):
            with self.assertRaises(ValueError):
                IFAverageIntegrator(m,n)
        average=IFAverageIntegrator(1,50000)
        with self.assertRaisesRegex(ValueError,'内存'):
            average.add(np.zeros(262144),.1)


class IFAveragePanelTests(unittest.TestCase):
    def test_panel_controls_use_continuous_mode_and_export_its_parameters(self):
        from app_settings import SOURCE_MODE_RSP1
        from spectrum_window import SpectrumWindow
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ,{'RTL_SDR_DATA_DIR':directory}):
            root=tk.Tk(); root.withdraw()
            try:
                window=SpectrumWindow(root,slot=0,settings={'mode':SOURCE_MODE_RSP1})
                window.withdraw(); window.open_integration_window()
                window.integration_window.withdraw()
                self.assertEqual(len(window.integration_canvas.figure.axes),1)
                window.integration_method_var.set('IF Average')
                window.if_intermediate_var.set('2'); window.if_dynamic_var.set('2')
                window.integration_duration_var.set('')
                window.start_integration()
                self.assertIsInstance(window.integration,IFAverageIntegrator)
                self.assertTrue(window.integration.native_backend)
                frequency=np.linspace(1419,1421,512)
                for power in (1.,3.,5.,7.,9.,11.):
                    window.integration_pending.append((frequency,np.full(512,10*np.log10(power)),512,512))
                window._update_integration()
                self.assertFalse(window.integration.finished)
                # UI IF Average uses the original plugin's RMS-group then
                # sliding-amplitude convention; the power-mode class tests
                # above deliberately retain the alternative scientific mean.
                np.testing.assert_allclose(window.integration.average_linear(),
                                           ((np.sqrt(6.)+np.sqrt(10.))/2)**2,atol=1e-6)
                payload=window._integration_export_payload()
                self.assertEqual(payload['averaging']['mode'],'if_average')
                self.assertEqual(payload['averaging']['domain'],'rms_amplitude')
                self.assertEqual(payload['averaging']['intermediate_frames'],2)
                self.assertEqual(payload['averaging']['dynamic_groups'],2)
                self.assertEqual(payload['averaging']['window_frame_count'],4)
                self.assertEqual(payload['power_unit'],'dBFS/Hz')
                self.assertIn('滚动',window.integration_status_var.get())
                window.integration_display_gain_var.set('2')
                window.integration_display_level_var.set('3')
                window._update_integration_plot()
                live_line = window.integration_line
                visible = [line for line in window.integration_ax.lines if line.get_visible()]
                self.assertEqual(visible,[live_line])
                previous_y = np.asarray(live_line.get_ydata()).copy()
                for _ in range(4):
                    window.integration_pending.append((frequency,np.full(512,10*np.log10(16.)),512,512))
                window._update_integration()
                window._update_integration_plot()
                self.assertIs(window.integration_line,live_line)
                self.assertEqual([line for line in window.integration_ax.lines if line.get_visible()],[live_line])
                self.assertFalse(np.array_equal(previous_y,live_line.get_ydata()))
                np.testing.assert_allclose(window.integration.average_linear(),16.,atol=1e-6)
                # Gain / Level changes the axis, never the averaged data.
                first_limits = window.integration_ax.get_ylim()
                window.integration_display_cache = None
                window._update_integration_plot()
                self.assertEqual(window.integration_ax.get_ylim(),first_limits)
                window.integration_method_var.set('定时累计')
                window.integration_duration_var.set('1')
                window.start_integration()
                self.assertIsInstance(window.integration,NativeNoncoherentIntegrator)
                window.integration.close()
            finally:
                root.destroy()
