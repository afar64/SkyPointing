import unittest
import queue
from pathlib import Path

import numpy as np

from rtl_realtime_gui import (
    NoncoherentIntegrator,
    fit_polynomial_baseline,
    fit_arpls_baseline,
    fit_spectral_baseline,
    compress_curve_for_display,
    nearest_curve_point,
    polynomial_residual,
    integration_start_status,
    parse_integration_minutes,
    normalize_baseline_degree,
    normalize_baseline_method,
    merge_frequency_ranges,
    rolling_floor_db,
    blank_range_values,
    excise_narrow_spikes_db,
    measure_ppm,
    BackgroundReference,
    TotalPowerRecorder,
)
from rtl_sdr_receiver import enqueue_latest
from rtl_fast_view import build_ppm, decimate_max, db_to_rgb


class NoncoherentIntegratorTests(unittest.TestCase):
    def test_fast_spectrum_is_not_exposed_by_main_gui(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src"
        source = "".join(
            (src / name).read_text(encoding="utf-8")
            for name in ("rtl_realtime_gui.py", "spectrum_window.py", "integration_panel.py")
        )
        self.assertNotIn("from rtl_fast_view import FastSpectrumWindow", source)
        self.assertNotIn('text="快速频谱"', source)
        self.assertNotIn("def open_fast_view", source)

    def test_fast_view_decimation_preserves_peak_and_span(self) -> None:
        values = np.zeros(10, dtype=np.float32)
        values[6] = 12.0
        values[0] = -3.0
        values[-1] = 4.0
        reduced = decimate_max(values, 4)
        self.assertEqual(reduced.size, 4)
        self.assertAlmostEqual(float(reduced[0]), -3.0)
        self.assertAlmostEqual(float(reduced[-1]), 4.0)
        self.assertAlmostEqual(float(np.max(reduced)), 12.0)

    def test_fast_view_color_mapping_returns_rgb_bytes(self) -> None:
        rgb = db_to_rgb(np.array([-100.0, -50.0, 0.0], dtype=np.float32), -100.0, 0.0)
        self.assertEqual(rgb.shape, (3, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertLess(int(rgb[0, 0]), int(rgb[-1, 0]))

    def test_fast_view_ppm_has_expected_header_and_size(self) -> None:
        image = np.zeros((2, 3), dtype=np.float32)
        ppm = build_ppm(image, -1.0, 1.0)
        self.assertTrue(ppm.startswith(b"P6\n3 2\n255\n"))
        self.assertEqual(len(ppm), len(b"P6\n3 2\n255\n") + 18)

    def test_averages_power_in_linear_domain(self) -> None:
        integrator = NoncoherentIntegrator(2.0)
        self.assertTrue(integrator.add(np.array([0.0, 10.0]), 1.0))
        self.assertTrue(integrator.add(np.array([10.0, 10.0]), 1.0))
        np.testing.assert_allclose(integrator.average_db(), [7.4036269, 10.0], rtol=1e-6)
        self.assertTrue(integrator.finished)

    def test_pause_freezes_accumulation_until_resumed(self) -> None:
        integrator = NoncoherentIntegrator(10.0)
        self.assertTrue(integrator.add(np.array([0.0]), 1.0))
        self.assertTrue(integrator.toggle_pause())
        self.assertFalse(integrator.add(np.array([30.0]), 1.0))
        self.assertTrue(integrator.toggle_pause())
        self.assertTrue(integrator.add(np.array([30.0]), 1.0))
        self.assertEqual(integrator.frame_count, 2)

    def test_timed_run_weights_the_last_partial_fft_without_overshooting(self) -> None:
        integrator = NoncoherentIntegrator(1.5)
        self.assertTrue(integrator.add(np.array([0.0]), 1.0))
        self.assertTrue(integrator.add(np.array([10.0]), 1.0))
        self.assertAlmostEqual(integrator.elapsed_seconds, 1.5)
        self.assertTrue(integrator.finished)
        expected = (1.0 * 1.0 + 10.0 * 0.5) / 1.5
        self.assertAlmostEqual(float(integrator.average_linear()[0]), expected)
        self.assertFalse(integrator.add(np.array([20.0]), 1.0))

    def test_reset_clears_result_and_rejects_invalid_duration(self) -> None:
        with self.assertRaises(ValueError):
            NoncoherentIntegrator(0.0)
        integrator = NoncoherentIntegrator(1.0)
        integrator.add(np.array([5.0]), 0.5)
        integrator.reset(3.0)
        self.assertEqual(integrator.frame_count, 0)
        self.assertIsNone(integrator.average_db())
        self.assertEqual(integrator.duration_seconds, 3.0)

    def test_start_status_explains_waiting_for_receiver_data(self) -> None:
        self.assertEqual(
            integration_start_status(False, 10.0),
            "非相干积分：等待 RTL 接收启动（0.0 / 10 分钟）",
        )
        self.assertEqual(
            integration_start_status(True, 10.0),
            "非相干积分：等待 FFT 数据（0.0 / 10 分钟）",
        )

    def test_integration_minutes_are_converted_to_seconds(self) -> None:
        self.assertEqual(parse_integration_minutes("2.5"), 150.0)
        with self.assertRaises(ValueError):
            parse_integration_minutes("0")

    def test_baseline_degree_is_limited_to_twenty(self) -> None:
        self.assertEqual(normalize_baseline_degree("25"), 20)
        self.assertEqual(normalize_baseline_degree("bad"), 3)

    def test_nearest_curve_point_uses_the_real_frequency_bin(self) -> None:
        point = nearest_curve_point(
            np.array([87.0, 87.5, 88.0]), np.array([-40.0, np.nan, -32.0]), 87.7
        )
        self.assertEqual(point, (88.0, -32.0))
        self.assertIsNone(nearest_curve_point(np.array([]), np.array([]), 87.0))

    def test_enqueue_latest_drops_oldest_when_queue_is_full(self) -> None:
        source = queue.Queue(maxsize=2)
        first = (np.array([1], dtype=np.int16), np.array([1], dtype=np.int16))
        second = (np.array([2], dtype=np.int16), np.array([2], dtype=np.int16))
        newest = (np.array([3], dtype=np.int16), np.array([3], dtype=np.int16))
        self.assertFalse(enqueue_latest(source, first))
        self.assertFalse(enqueue_latest(source, second))
        self.assertTrue(enqueue_latest(source, newest))
        self.assertEqual(source.qsize(), 2)
        self.assertEqual(source.get_nowait()[0].tolist(), [2])
        self.assertEqual(source.get_nowait()[0].tolist(), [3])

    def test_polynomial_baseline_follows_known_curve(self) -> None:
        frequency = np.linspace(100.0, 101.0, 9)
        power = 2.0 * frequency * frequency - 3.0 * frequency + 7.0
        baseline = fit_polynomial_baseline(frequency, power, 2)
        np.testing.assert_allclose(baseline, power, rtol=1e-10, atol=1e-10)

    def test_polynomial_residual_preserves_signal_above_baseline(self) -> None:
        frequency = np.linspace(0.0, 1.0, 5)
        baseline = 10.0 + frequency
        power = baseline.copy()
        power[2] += 6.0
        residual = polynomial_residual(frequency, power, 1)
        self.assertGreater(float(residual[2]), 4.0)
        self.assertAlmostEqual(float(residual[0]), 0.0, places=5)

    def test_arpls_protected_hydrogen_band_survives_baseline_fit(self) -> None:
        frequency = np.linspace(1419.0, 1422.0, 1601)
        rng = np.random.default_rng(4)
        baseline = -72.0 + 1.7 * (frequency - 1420.5) + 0.8 * (frequency - 1420.5) ** 2
        line = 8.0 * np.exp(-0.5 * ((frequency - 1420.4058) / 0.20) ** 2)
        spectrum = baseline + line + rng.normal(0.0, 0.35, frequency.size)
        fitted = fit_arpls_baseline(frequency, spectrum, [(1420.0, 1420.8)])
        self.assertIsNotNone(fitted)
        peak = int(np.argmin(np.abs(frequency - 1420.4058)))
        self.assertGreater(float(spectrum[peak] - fitted[peak]), 4.0)
        self.assertLess(float(np.median(np.abs(fitted - baseline))), 0.25)

    def test_baseline_dispatch_and_protection_range_normalization(self) -> None:
        frequency = np.linspace(1419.0, 1422.0, 401)
        spectrum = -70.0 + 0.5 * (frequency - 1420.5)
        fitted = fit_spectral_baseline(
            frequency, spectrum, "稳健多项式", 1, [(1420.0, 1420.2), (1420.1, 1420.4)]
        )
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(fitted, spectrum, atol=1.0e-5)
        self.assertEqual(normalize_baseline_method("unknown"), "arPLS")
        self.assertEqual(merge_frequency_ranges([(2, 3), (2.5, 4), (9, 8)]), ((2.0, 4.0), (8.0, 9.0)))

    def test_compress_curve_for_display_keeps_frequency_span_and_peak(self) -> None:
        frequency = np.linspace(80.0, 82.0, 100)
        values = np.zeros(100, dtype=np.float32)
        values[57] = 20.0
        reduced_frequency, reduced_values = compress_curve_for_display(
            frequency, values, max_points=10, reducer="max"
        )
        self.assertEqual(reduced_frequency.size, 10)
        self.assertEqual(reduced_values.size, 10)
        self.assertAlmostEqual(float(reduced_frequency[0]), 80.0, places=6)
        self.assertAlmostEqual(float(reduced_frequency[-1]), 82.0, places=6)
        self.assertAlmostEqual(float(np.max(reduced_values)), 20.0, places=6)

    def test_rolling_floor_tracks_noise_and_keeps_spike(self) -> None:
        rng = np.random.default_rng(7)
        curve = rng.normal(-70.0, 1.0, 4096)
        curve = curve + 6.0 * np.sin(np.linspace(0.0, 0.8, curve.size))
        curve[2048] += 30.0
        floor = rolling_floor_db(curve, 256)
        self.assertIsNotNone(floor)
        residual = curve - floor
        away = np.delete(residual, 2048)
        self.assertAlmostEqual(float(np.median(away)), 0.0, delta=1.5)
        self.assertGreater(float(residual[2048]), 15.0)

    def test_rolling_floor_rejects_invalid_inputs(self) -> None:
        self.assertIsNone(rolling_floor_db(np.array([]), 64))
        self.assertIsNone(rolling_floor_db(np.arange(4.0), 64))

    def test_rolling_floor_handles_non_multiple_length(self) -> None:
        rng = np.random.default_rng(11)
        curve = rng.normal(-72.0, 1.0, 5000)  # 5000 is not a multiple of 256
        curve[2500] += 30.0
        floor = rolling_floor_db(curve, 256)
        self.assertIsNotNone(floor)
        self.assertEqual(int(np.asarray(floor).size), 5000)
        self.assertGreater(float(curve[2500] - floor[2500]), 15.0)

    def test_blank_range_values_holes_only_inside_ranges(self) -> None:
        frequency = np.array([1419.0, 1420.60, 1420.63, 1420.70, 1421.0])
        values = np.arange(5, dtype=np.float32)
        blanked = blank_range_values(frequency, values, [(1420.6, 1420.66)])
        self.assertTrue(np.isnan(blanked[1]))
        self.assertTrue(np.isnan(blanked[2]))
        np.testing.assert_allclose(blanked[[0, 3, 4]], [0.0, 3.0, 4.0])

    def test_blank_range_values_passthrough_without_ranges(self) -> None:
        values = np.arange(4, dtype=np.float32)
        np.testing.assert_allclose(
            blank_range_values(np.arange(4.0), values, []), values
        )

    def test_excise_narrow_spikes_replaces_carrier_and_keeps_bump(self) -> None:
        rng = np.random.default_rng(3)
        curve = rng.normal(-70.0, 0.8, 4096)
        curve[1200] += 25.0  # narrow carrier, ~25 dB above the floor
        curve[3000:3100] += 3.0  # broad hydrogen-like hump, ~3 dB
        cleaned = excise_narrow_spikes_db(curve, 256, 8.0)
        self.assertIsNotNone(cleaned)
        self.assertLess(float(cleaned[1200]), -60.0, "carrier must be replaced by the floor")
        self.assertGreater(
            float(np.median(cleaned[3000:3100])), -68.5, "broad hump must survive"
        )

    def test_excise_narrow_spikes_rejects_tiny_arrays(self) -> None:
        self.assertIsNone(excise_narrow_spikes_db(np.arange(4.0), 64, 8.0))

    def test_measure_ppm_sign_and_scale(self) -> None:
        # A dongle clock running fast shows carriers BELOW the true
        # frequency; the correction must be positive then.
        freq = np.linspace(99.0, 101.0, 2001)  # center 100.0 MHz, 1 kHz/bin
        power = np.full(2001, -80.0)
        # Carrier 1 kHz below 100.0 MHz on a 100 MHz center: -10 ppm.
        peak_bin = int(np.argmin(np.abs(freq - (100.0 - 0.001))))
        power[peak_bin] = -40.0
        result = measure_ppm(100.0e6, freq, power)
        self.assertIsNotNone(result)
        ppm, peak_mhz = result
        self.assertAlmostEqual(ppm, 10.0, delta=0.05)
        self.assertAlmostEqual(peak_mhz, 100.0 - 0.001, delta=0.002)

    def test_measure_ppm_refines_between_bins(self) -> None:
        # A triangular 3-point peak centered half a bin above 100.0 MHz.
        freq = np.linspace(99.0, 101.0, 2001)
        power = np.full(2001, -80.0)
        idx = int(np.argmin(np.abs(freq - 100.0)))
        power[idx] = -40.0
        power[idx + 1] = -41.0
        result = measure_ppm(100.0e6, freq, power)
        self.assertIsNotNone(result)
        ppm, _peak = result
        self.assertLess(ppm, 0.0, "a carrier above the true frequency needs a negative correction")

    def test_measure_ppm_rejects_invalid_spectra(self) -> None:
        freq = np.linspace(99.0, 101.0, 64)
        self.assertIsNone(measure_ppm(100.0e6, freq[:4], np.full(4, -80.0)))
        self.assertIsNone(measure_ppm(float("nan"), freq, np.full(64, -80.0)))
        self.assertIsNone(measure_ppm(100.0e6, np.array([]), np.array([])))

    def test_corrected_db_ratio_cancels_static_carrier(self) -> None:
        # The IF-Average effect: a steady carrier and the band shape must
        # cancel against the background; only new features remain.
        freq = np.linspace(1419.0, 1421.0, 4096)
        carrier = (freq > 1420.79) & (freq < 1420.81)
        background = np.where(carrier, -45.0, -70.0)
        ref = BackgroundReference()
        ref.load_json({
            "format_version": 1,
            "frequency_mhz": freq.tolist(),
            "reference_power_linear": (10.0 ** (background / 10.0)).tolist(),
            "config": {"center_frequency_hz": 1420.4e6},
            "duration_seconds": 60.0,
        })
        current = background.copy()
        current[(freq > 1420.35) & (freq < 1420.45)] = -62.0   # hydrogen-like hump
        current[(freq > 1419.50) & (freq < 1419.51)] = -50.0  # new intermittent carrier
        current[(freq > 1419.40) & (freq < 1419.42)] = -75.0  # a dip: less pickup than the background
        corrected, below = ref.corrected_db(freq, 10.0 ** (current / 10.0), 1.0)
        steady = np.abs(freq - 1420.8) < 0.005
        self.assertLess(float(np.max(np.abs(corrected[steady]))), 0.1,
                        "the steady carrier and band shape must cancel to ~0 dB")
        hump = (freq > 1420.36) & (freq < 1420.44)
        self.assertGreater(float(np.median(corrected[hump])), 6.0,
                           "the new hump must survive the ratio")
        self.assertGreater(float(np.median(corrected[(freq > 1419.495) & (freq < 1419.515)])), 19.5,
                           "a carrier absent from the background shows its full excess")
        dip = (freq > 1419.40) & (freq < 1419.42)
        self.assertLess(float(np.median(corrected[dip])), -4.0, "a dip must appear negative")
        self.assertGreater(below, 0)

    def test_total_power_recorder_measures_band_mean(self) -> None:
        rec = TotalPowerRecorder()
        freq = np.linspace(1419.0, 1421.0, 2048)
        flat = np.full(2048, -60.0)
        rec.start(1419.5, 1420.5)
        dt = 1.0 / 23.0
        for i in range(46):  # ~2 s of frames at FFT rate
            frame = flat.copy()
            if i % 2 == 0:
                # A hydrogen-like line inside the band, +10 dB over the floor.
                frame[(freq >= 1419.9) & (freq <= 1420.1)] = -50.0
            rec.add(freq, frame, dt)
        t, db = rec.series()
        self.assertTrue(rec.recording)
        self.assertAlmostEqual(rec.elapsed, 2.0, delta=0.05)
        self.assertEqual(rec.frame_count, 46)
        self.assertTrue(t.size and db.size)
        self.assertAlmostEqual(float(t[-1] - t[0]), 0.5 * (len(t) - 1), delta=0.6)
        # The line lifts the band mean above the pure floor of -60 dB.
        self.assertGreater(float(np.median(db)), -59.0)
        self.assertLess(float(np.median(db)), -55.0)

    def test_total_power_recorder_ignores_out_of_band_line(self) -> None:
        rec = TotalPowerRecorder()
        freq = np.linspace(1419.0, 1421.0, 2048)
        rec.start(1420.0, 1421.0)
        frame = np.full(2048, -60.0)
        frame[:128] = -30.0  # strong carrier at 1419.x, outside the band
        rec.add(freq, frame, 0.5)
        _, db = rec.series()
        self.assertAlmostEqual(float(db[0]), -60.0, delta=0.5)

    def test_total_power_recorder_stop_and_reset(self) -> None:
        rec = TotalPowerRecorder()
        freq = np.linspace(1419.0, 1421.0, 512)
        rec.start(1419.5, 1420.5)
        rec.stop()
        self.assertFalse(rec.add(freq, np.full(512, -60.0), 0.5))
        rec.start(1419.5, 1420.5)
        rec.add(freq, np.full(512, -60.0), 0.5)
        rec.reset()
        self.assertEqual(rec.frame_count, 0)
        self.assertEqual(rec.samples_t, [])
        self.assertEqual(rec.samples_db, [])
        self.assertTrue(rec.recording)  # reset keeps the recording state

    def test_total_power_recorder_on_off_segments(self) -> None:
        rec = TotalPowerRecorder()
        freq = np.linspace(1419.0, 1421.0, 512)
        rec.start(1419.5, 1420.5)
        for _ in range(2):                       # ON: the target adds power
            rec.add(freq, np.full(512, -55.0), 0.5)
        rec.set_segment("off")
        rec.set_segment("off")                   # same label: no new segment
        for _ in range(2):                       # OFF: plain background
            rec.add(freq, np.full(512, -60.0), 0.5)
        rec.stop()
        self.assertEqual(len(rec.segments), 2)
        self.assertEqual(rec.segments[0]["label"], "on")
        self.assertAlmostEqual(rec.segments[0]["end"], 1.0, delta=1e-9)
        self.assertEqual(rec.segments[1]["label"], "off")
        self.assertAlmostEqual(rec.segments[1]["end"], 2.0, delta=1e-9)
        stats = rec.on_off_stats()
        self.assertIsNotNone(stats)
        on_mean, off_mean, diff = stats
        self.assertAlmostEqual(on_mean, -55.0, delta=1e-6)
        self.assertAlmostEqual(off_mean, -60.0, delta=1e-6)
        self.assertAlmostEqual(diff, 5.0, delta=1e-6)

    def test_total_power_recorder_on_off_needs_both_spans(self) -> None:
        rec = TotalPowerRecorder()
        freq = np.linspace(1419.0, 1421.0, 512)
        rec.start(1419.5, 1420.5)
        rec.add(freq, np.full(512, -60.0), 0.5)  # ON only, no OFF span yet
        self.assertIsNone(rec.on_off_stats())


if __name__ == "__main__":
    unittest.main()
