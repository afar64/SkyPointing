import numpy as np
import pytest

from ifaverage_rf_cycles import check_reference_drift, merge_bands, referenced_ratio, validate_segments


def test_reference_interpolation_uses_linear_power_and_preserves_broad_line():
    bandpass = np.linspace(0.1, 5, 200)
    line = 0.015 * np.exp(-((np.arange(200) - 100) / 35)**2)
    reference = bandpass * 1.25
    target, control = referenced_ratio(bandpass, reference * (1 + line), bandpass * 2, (0, 1, 4))
    np.testing.assert_allclose(target, line, atol=1e-12)
    np.testing.assert_allclose(control, 1)


def bands(mismatch=0.):
    f1 = np.arange(1420.46e6, 1422.27e6, 1500)
    f2 = np.arange(1421.25e6, 1423.07e6, 1500) + 500
    line = lambda f: 0.012 * np.exp(-((f - 1421.75e6) / .55e6)**2)
    return [(f1, line(f1)), (f2, line(f2) + mismatch)], line


def test_merge_separate_lo_gaps_without_interpolating_a_shared_rfi_mask():
    tiles, line = bands()
    for (f, y), lo in zip(tiles, (1421.36e6, 1422.16e6)):
        y[(abs(f - lo) < 20e3) | (abs(f - 1422.2e6) < 5e3)] = np.nan
    grid, y, support, info = merge_bands(tiles, (1420.48e6, 1423.04e6), tolerance=.002)
    assert info['overlap_channels'] > 500
    assert not np.any(np.isnan(y[abs(grid - 1421.36e6) < 20e3]))
    assert np.all(np.isnan(y[abs(grid - 1422.2e6) < 3e3]))
    assert np.all(support[np.isnan(y)] == 0)
    np.testing.assert_allclose(y[support > 0], line(grid[support > 0]), atol=1e-7)


def test_merge_rejects_tuning_dependent_baseline_even_if_shapes_look_similar():
    tiles, _ = bands(mismatch=.012)
    with pytest.raises(ValueError, match='overlap disagrees'):
        merge_bands(tiles, (1420.48e6, 1423.04e6), tolerance=.003)


def test_identical_reference_drift_at_both_los_is_still_rejected():
    for f, _ in bands()[0]:
        control = np.full(f.shape, .008)
        control[20:80] = np.nan
        with pytest.raises(ValueError, match='Reference drift'):
            check_reference_drift(f, control, tolerance=.0005)


def test_reference_drift_measures_broad_structure_without_cancelling_opposite_signs():
    f = np.arange(1420e6, 1421e6, 1500.)
    control = np.where(f < 1420.5e6, -.004, .004)
    with pytest.raises(ValueError, match='Reference drift'):
        check_reference_drift(f, control, tolerance=.001)
    info = check_reference_drift(f, control * .1, tolerance=.001)
    assert info['max_abs_window_median_fraction'] == pytest.approx(.0004)


def test_segments_require_disjoint_times_and_exact_exposure_weighting():
    def segment(start, stop, frames, power):
        return dict(first_callback_utc_unix=start, last_callback_utc_unix=stop,
                    frame_count=frames, effective_seconds=frames / 2, mean_power_linear=power)

    capture = dict(first_callback_utc_unix=10, last_callback_utc_unix=12, frame_count=3,
                   segments=[segment(10, 10.5, 2, [1., 4.]), segment(11, 12, 1, [4., 1.])])
    assert len(validate_segments(capture, np.array([2., 3.]), 4)) == 2
    with pytest.raises(ValueError, match='Segment totals'):
        validate_segments(capture, np.array([2.5, 2.5]), 4)
    capture['segments'][1]['first_callback_utc_unix'] = 10.5
    with pytest.raises(ValueError, match='timestamps overlap'):
        validate_segments(capture, np.array([2., 3.]), 4)
