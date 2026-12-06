"""Regression tests for 21 cm weak-line scientific fidelity upgrades.

Covers:
1. Per-channel exposure-weighted linear RFI masking (W_eff[f]) without silent
   floor replacement on intermittent and steady overlapping RFI.
2. Safe single-frame RFI default threshold (12 dB) and analytical chi2_2
   low-threshold warning (< 10.5 dB).
3. Automatic 21 cm H I rest-frequency (1420.405752 MHz) fallback protection
   when the Star/PTZ window is closed, plus unprotected-band warning.
4. Improved arPLS protected-gap bridging (quadratic pre-detrend + grid scaling)
   and robust polynomial default baseline method.
5. Exact Hann adjacent-bin correlated variance w^T C w (35/18 inflation) and
   fixed-window model-independent line metrics in integration exports.
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import tkinter as tk
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from dsp import FrequencyAxis, compute_hann_psd
from integration import (
    BASELINE_METHOD_POLYNOMIAL,
    HI_REST_FREQ_MHZ,
    HANN_VARIANCE_INFLATION_FACTOR,
    BackgroundReference,
    IFAverageIntegrator,
    NoncoherentIntegrator,
    detect_narrow_spikes_mask,
    fit_arpls_baseline,
    fit_polynomial_baseline,
    hann_correlated_window_variance,
    measure_spectral_line_window,
    rfi_detect_and_excise_db,
    rfi_single_frame_chi2_bias,
    rfi_threshold_warning,
)
from integration_panel import IntegrationPanelMixin
from solar_scan import TimedSpectrumFrame
from spectrum_window import SpectrumWindow


def test_rfi_chi2_analytical_warning_and_safe_default():
    p8, b8 = rfi_single_frame_chi2_bias(8.0)
    assert p8 == pytest.approx(0.01256, rel=0.02)
    assert b8 == pytest.approx(0.0589, rel=0.03)
    warn8 = rfi_threshold_warning(8.0)
    assert warn8 is not None and "12 dB" in warn8

    p12, b12 = rfi_single_frame_chi2_bias(12.0)
    assert p12 < 5e-5 and b12 < 5e-4
    assert rfi_threshold_warning(12.0) is None


def test_exposure_ledger_recovers_intermittent_rfi_unbiased_and_flags_steady_rfi():
    nfft = 2048
    freq = np.linspace(1419.4, 1421.4, nfft)
    line_idx = slice(980, 1070)
    rfi_bin = 1024  # directly on top of the line center!

    # 20% intermittent +25 dB RFI overlapping the line center
    intermittent = NoncoherentIntegrator(100.0)
    for frame_idx in range(50):
        lin = np.ones(nfft, dtype=np.float64)
        lin[line_idx] += 0.50
        if frame_idx % 5 == 0:
            lin[rfi_bin] *= 316.227766  # +25 dB burst
        db = 10.0 * np.log10(lin)
        mask = detect_narrow_spikes_mask(db, 256, 12.0)
        assert mask is not None
        assert intermittent.add(db, 0.01, valid_mask=mask)

    avg = intermittent.average_linear()
    weff = intermittent.channel_exposure_fraction()
    assert avg is not None and weff is not None
    assert np.all(np.isfinite(avg))
    # Unbiased recovery of the +50% excess right at the RFI-hit line center bin!
    assert avg[rfi_bin] == pytest.approx(1.50, rel=1e-6)
    assert weff[rfi_bin] == pytest.approx(0.80, abs=1e-6)
    summary_int = intermittent.exposure_ledger_summary(freq, (1420.3, 1420.5))
    assert summary_int is not None
    assert summary_int["window_coverage"] == pytest.approx(1.0)
    assert summary_int["min_window_exposure_fraction"] == pytest.approx(0.80, abs=1e-6)
    assert summary_int["partial_or_reject"] is False

    # 100% steady +25 dB RFI overlapping the line center -> explicit NaN + reject flag
    steady = NoncoherentIntegrator(100.0)
    for _ in range(20):
        lin = np.ones(nfft, dtype=np.float64)
        lin[line_idx] += 0.50
        lin[rfi_bin] *= 316.227766
        db = 10.0 * np.log10(lin)
        mask = detect_narrow_spikes_mask(db, 256, 12.0)
        assert mask is not None
        assert steady.add(db, 0.01, valid_mask=mask)

    avg_s = steady.average_linear()
    weff_s = steady.channel_exposure_fraction()
    assert avg_s is not None and weff_s is not None
    assert np.isnan(avg_s[rfi_bin])
    assert weff_s[rfi_bin] == 0.0
    summary_s = steady.exposure_ledger_summary(freq, (1420.3, 1420.5))
    assert summary_s is not None
    assert summary_s["zero_exposure_bins"] >= 1
    assert summary_s["window_coverage"] < 1.0
    assert summary_s["partial_or_reject"] is True


def test_background_reference_uses_valid_mask_without_floor_bias():
    freq = np.linspace(1419.4, 1421.4, 512)
    bg = BackgroundReference(1.0)
    bg.start({"nfft": 512}, [])
    for frame_idx in range(10):
        lin = np.full(512, 2.0, dtype=np.float64)
        mask = np.ones(512, dtype=bool)
        if frame_idx in (2, 7):
            lin[256] = 500.0
            mask[256] = False
        assert bg.add(freq, 10.0 * np.log10(lin), 0.1, {"nfft": 512}, valid_mask=mask)
    ref = bg.reference_linear()
    assert ref is not None
    np.testing.assert_allclose(ref, 2.0, rtol=1e-12)
    assert bg.valid_exposure_seconds[256] == pytest.approx(0.8, abs=1e-9)


def test_hann_correlated_variance_matches_analytical_35_over_18_and_line_metrics():
    nfft = 4096
    df_hz = 2.4e6 / nfft
    psd = np.full(256, 1.0e-9, dtype=np.float64)
    info = hann_correlated_window_variance(psd, df_hz, n_frames=512)
    # Interior contiguous window approaches 35/18 = 1.9444x exact variance inflation.
    assert info["variance_inflation_factor"] == pytest.approx(HANN_VARIANCE_INFLATION_FACTOR, rel=0.01)
    assert info["std_wTCw"] == pytest.approx(np.sqrt(info["variance_wTCw"]), rel=1e-12)

    # Measure a synthetic multi-peak H I line with exact known area (model-independent).
    freq = np.linspace(1419.4, 1421.8, nfft)
    base_lin = 1.0e-9 * (1.0 + 0.05 * (freq - 1420.6))
    peak1 = 0.8e-9 * np.exp(-0.5 * ((freq - 1420.40) / 0.015) ** 2)
    peak2 = 0.5e-9 * np.exp(-0.5 * ((freq - 1420.48) / 0.040) ** 2)
    avg = base_lin + peak1 + peak2
    win = (1420.20, 1420.70)
    in_win = (freq >= win[0]) & (freq <= win[1])
    true_area = float(np.sum((peak1 + peak2)[in_win]) * float(np.median(np.diff(freq)) * 1e6))

    metrics = measure_spectral_line_window(freq, avg, win, n_frames=512)
    assert metrics is not None
    assert metrics["area_linear_hz"] == pytest.approx(true_area, rel=0.01)
    assert metrics["sigma_area_total"] > metrics["sigma_area_wTCw"] > metrics["sigma_area_naive"]
    assert metrics["detection_3sigma"] is True
    assert metrics["quantitative_reliable"] is True
    assert metrics["partial_or_reject"] is False

    # A +35 dB zero-IF DC spike inside the sideband must not bias the window area.
    avg_with_dc = avg.copy()
    avg_with_dc[nfft // 2] *= 3000.0
    win_offset = (1420.65, 1421.05)  # puts DC (1420.6) right inside the left sideband!
    m_dc = measure_spectral_line_window(freq, avg_with_dc, win_offset, n_frames=512)
    assert m_dc is not None
    assert abs(m_dc["area_linear_hz"]) < 3.0 * m_dc["sigma_area_total"]


def test_improved_arpls_preserves_weak_hi_over_curved_bandpass_with_rfi():
    rng = np.random.default_rng(42)
    freq = np.linspace(1419.45, 1421.85, 16384)
    base = -70.0 + 0.15 * (freq - 1420.65) - 0.12 * (freq - 1420.65) ** 2
    line_lin = 1.0 + 0.08 * np.exp(-0.5 * ((freq - 1420.6557) / 0.030) ** 2)
    y = base + 10.0 * np.log10(line_lin) + rng.normal(0.0, 0.12, freq.size)
    y[2000] += 20.0
    y[13500] += 25.0
    prot = [(1420.4357, 1420.8757)]
    in_w = (freq >= 1420.4357) & (freq <= 1420.8757)
    true_ex = float(np.sum(10.0 ** ((base[in_w] + 10.0 * np.log10(line_lin[in_w])) / 10.0) - 10.0 ** (base[in_w] / 10.0)))

    fit_arpls = fit_arpls_baseline(freq, y, prot)
    fit_poly = fit_polynomial_baseline(freq, y, 3, prot)
    assert fit_arpls is not None and fit_poly is not None
    rec_arpls = float(np.sum(10.0 ** (y[in_w] / 10.0) - 10.0 ** (fit_arpls[in_w] / 10.0)))
    rec_poly = float(np.sum(10.0 ** (y[in_w] / 10.0) - 10.0 ** (fit_poly[in_w] / 10.0)))
    # Legacy arPLS blew up to -174% here; upgraded arPLS stays well within 25%, Poly3 within 15%.
    assert abs((rec_arpls - true_ex) / true_ex) < 0.25
    assert abs((rec_poly - true_ex) / true_ex) < 0.15


def test_ifaverage_metadata_documents_rayleigh_amplitude_bias():
    rms = IFAverageIntegrator(2, 2, average_domain="rms_amplitude")
    pwr = IFAverageIntegrator(2, 2, average_domain="power")
    try:
        assert rms.averaging_metadata()["rayleigh_amplitude_bias_note"] is not None
        assert pwr.averaging_metadata()["rayleigh_amplitude_bias_note"] is None
    finally:
        rms.close()
        pwr.close()


def test_end_to_end_panel_defaults_protection_fallback_and_export_ledger():
    with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"RTL_SDR_DATA_DIR": directory}):
        root = tk.Tk()
        root.withdraw()
        try:
            win = SpectrumWindow(root, slot=0)
            win.withdraw()
            # Safe scientific defaults verified.
            assert win.integration_baseline_method_var.get() == BASELINE_METHOD_POLYNOMIAL
            assert win.rfi_excise_threshold_db == pytest.approx(12.0)
            assert win.rfi_threshold_var.get() == "12"

            # Low-threshold warning activates when RFI excision is enabled below 10.5 dB.
            win.rfi_excise_var.set(True)
            win.rfi_threshold_var.set("8")
            win._sync_rfi_settings()
            assert "12 dB" in win.rfi_warning_var.get()
            win.rfi_threshold_var.set("12")
            win._sync_rfi_settings()
            assert win.rfi_warning_var.get() == ""

            # Without Star/PTZ open, 21 cm passband must auto-fallback to HI_REST_FREQ_MHZ!
            win.center_hz = 1420.4e6
            win.sample_rate_hz = 2.4e6
            win.hydrogen_protection_width_var.set("0.22")
            win.open_integration_window(auto_start=True)
            win.integration_window.withdraw()
            freq = np.linspace(1419.2, 1421.6, 1024)
            win.integration_frequency_mhz = freq
            protected = win._baseline_protected_ranges()
            assert len(protected) == 1
            assert protected[0][0] < HI_REST_FREQ_MHZ < protected[0][1]

            # Feed 30 frames via integration_pending with a 20% intermittent RFI spike inside H I band.
            rfi_idx = int(np.argmin(np.abs(freq - HI_REST_FREQ_MHZ)))
            for k in range(30):
                lin = np.full(1024, 1.0e-9, dtype=np.float64)
                lin[rfi_idx - 20 : rfi_idx + 21] += 0.5e-9
                if k % 5 == 0:
                    lin[rfi_idx] *= 400.0
                raw_db = (10.0 * np.log10(lin)).astype(np.float32)
                det = rfi_detect_and_excise_db(raw_db, 128, 12.0)
                assert det is not None
                mask, cleaned = det
                win.integration_pending.append(
                    TimedSpectrumFrame(
                        freq, cleaned, 1024, 1024, 0.0, 0.001, win.analysis_epoch,
                        rfi_valid_mask=mask, raw_power_db=raw_db,
                    )
                )
            win._update_integration()
            assert win.integration.frame_count == 30
            avg = win.integration.average_linear()
            assert avg is not None
            assert avg[rfi_idx] == pytest.approx(1.5e-9, rel=1e-5)

            payload = win._integration_export_payload()
            bp = payload["baseline_processing"]
            assert bp["hydrogen_protection_source"] == "rest_frequency_fallback"
            assert bp["protection_warning"] is None
            rfi = payload["rfi_excision"]
            assert rfi["mode"] == "exposure_weighted_mask"
            assert rfi["exposure_ledger"]["min_window_exposure_fraction"] == pytest.approx(0.80, abs=1e-6)
            assert rfi["exposure_ledger"]["partial_or_reject"] is False
            assert len(rfi["channel_exposure_fraction"]) == 1024
            lwm = payload["line_window_metrics"]
            assert lwm["detection_3sigma"] is True
            assert lwm["variance_inflation_factor"] == pytest.approx(HANN_VARIANCE_INFLATION_FACTOR, rel=0.02)

            # Disabling auto-protection on 21 cm band triggers explicit protection warning!
            win.hydrogen_protection_var.set(False)
            payload_unp = win._integration_export_payload()
            assert payload_unp["baseline_processing"]["protection_warning"] is not None
            assert "保护频段" in payload_unp["baseline_processing"]["protection_warning"]
        finally:
            win._on_close()
            root.destroy()


def test_rtl_analysis_worker_end_to_end_exposure_masking():
    """Live _analysis_loop -> TimedSpectrumFrame(rfi_valid_mask) -> _update_integration."""
    nfft = 2048
    n_frames = 25
    fs = 2.4e6
    rng = np.random.default_rng(20261119)
    # Place a tone at bin offset +128 in 20% of frames (5 of 25) to simulate burst RFI.
    t_frame = np.arange(nfft, dtype=np.float64) / fs
    rfi_freq_hz = 128.0 * (fs / nfft)
    rfi_tone = 2200.0 * np.exp(2j * np.pi * rfi_freq_hz * t_frame)

    chunks: queue.Queue = queue.Queue()
    for frame_idx in range(n_frames):
        z = (rng.normal(0.0, 260.0, nfft) + 1j * rng.normal(0.0, 260.0, nfft))
        if frame_idx % 5 == 0:
            z = z + rfi_tone
        i_arr = np.clip(np.rint(z.real), -32768, 32767).astype(np.int16)
        q_arr = np.clip(np.rint(z.imag), -32768, 32767).astype(np.int16)
        chunks.put((i_arr, q_arr))

    worker = SimpleNamespace(
        receiver=SimpleNamespace(continuous_fft=False, initialized=True, last_error="", dropped_chunks=0),
        iq_queue=chunks,
        analysis_stop=threading.Event(),
        analysis_epoch=1,
        analysis_nfft=nfft,
        analysis_fft_rate=23.0,
        sample_rate_hz=fs,
        center_hz=1420.4e6,
        iq_balancer=SimpleNamespace(enabled=False, reset=lambda: None),
        frequency_axis=FrequencyAxis(),
        rfi_excise_enabled=True,
        rfi_excise_window_bins=256,
        rfi_excise_threshold_db=12.0,
        analysis_lock=threading.Lock(),
        integration_pending=deque(),
        analysis_frames=0,
        analysis_samples=0,
        _append_iq=lambda _a, _b: None,
    )
    errors: list[Exception] = []

    def run_worker():
        try:
            SpectrumWindow._analysis_loop(worker)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_worker)
    thread.start()
    deadline = time.monotonic() + 2.0
    while worker.analysis_frames < n_frames and time.monotonic() < deadline:
        time.sleep(0.005)
    worker.analysis_stop.set()
    thread.join(timeout=2.0)
    assert not errors
    assert worker.analysis_frames == n_frames
    assert len(worker.integration_pending) == n_frames
    assert worker.integration_pending[0].rfi_valid_mask is not None
    assert worker.integration_pending[0].raw_power_db is not None

    integrator = NoncoherentIntegrator(100.0)
    host = SimpleNamespace(
        analysis_lock=worker.analysis_lock,
        integration_pending=worker.integration_pending,
        integration_window=SimpleNamespace(winfo_exists=lambda: False),
        background=BackgroundReference(),
        radiometer=SimpleNamespace(recording=False),
        integration=integrator,
        integration_pending_seen=0,
        sample_rate_hz=fs,
        running=True,
        _update_background_status=mock.Mock(),
        integration_status_var=SimpleNamespace(set=mock.Mock()),
        _integration_plot_visible=lambda: False,
    )
    for _ in range(n_frames):
        if not host.integration_pending:
            break
        IntegrationPanelMixin._update_integration(host)
    assert not host.integration_pending
    assert integrator.frame_count == n_frames
    weff = integrator.channel_exposure_fraction()
    avg = integrator.average_linear()
    assert weff is not None and avg is not None
    rfi_bin = nfft // 2 + 128
    # The burst RFI bin was masked on the 5/25 burst frames -> W_eff == 0.80,
    # while uncontaminated bins retain ~100% exposure and average power matches background!
    assert weff[rfi_bin] == pytest.approx(0.80, abs=0.05)
    bg_median = float(np.median(avg))
    assert abs(float(avg[rfi_bin]) - bg_median) / bg_median < 0.50

