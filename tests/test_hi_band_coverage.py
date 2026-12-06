from hi_band_coverage import inspect_coverage


def radio(center, **extra):
    return dict(center_hz=center, sample_rate_hz=3e6, bandwidth_hz=2e6, **extra)


def test_m31_cannot_be_claimed_from_galactic_profile_or_one_m31_tuning():
    m31 = (1420.48e6, 1423.04e6)
    assert not inspect_coverage(m31, [radio(1420655750)]).complete
    low = radio(1421360000)
    high = radio(1422160000)
    assert not inspect_coverage(m31, [low]).complete
    assert not inspect_coverage(m31, [high]).complete
    combined = inspect_coverage(m31, [low, high])
    assert combined.complete and combined.missing_hz == ()


def test_dc_is_not_counted_as_usable_and_board_bandwidth_overrides_display_span():
    m31 = (1420.48e6, 1423.04e6)
    assert not inspect_coverage(m31, [radio(1421360000), dict(radio(1422160000), bandwidth_hz=1e6)]).complete
    lo = 1421360000
    result = inspect_coverage((lo - 100e3, lo + 100e3), [radio(lo)])
    assert not result.complete
    assert result.missing_hz == ((lo - 20e3, lo + 20e3),)
