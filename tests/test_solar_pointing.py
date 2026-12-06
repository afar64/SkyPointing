import math

import pytest

from solar_pointing import compare, estimate
from solar_scan import scan_grid


def fixture(dx=3.1, dy=-2.4, session='one', when='2026-11-18T02:00:00+00:00'):
    points = scan_grid('cross', 22, 22, 13, 13)
    for p in points:
        x = p['x_deg'] + .23
        y = p['y_deg'] - .31
        peak = math.exp(-4 * math.log(2) * (((x - dx) / 13) ** 2 + ((y - dy) / 16) ** 2))
        p.update(mean_actual_x_deg=x, mean_actual_y_deg=y, valid=True, effective_seconds=8,
                 mean_psd_linear=3e-6 * (1 + .4 * peak + .002 * x),
                 first_sample_metadata={'sun_az_deg': 359.8, 'sun_el_deg': 50})
    return dict(type='solar_beam_scan', status='complete', spec={'mode':'cross','band_low':1420.8,'band_high':1421},
                results=points, session_id=session, started_utc=when, data_origin='SIMULATED')


def test_recovers_displaced_broad_beam_using_measured_positions():
    r = estimate(fixture())
    assert r.horizontal.center == pytest.approx(3.1, abs=.22)
    assert r.elevation.center == pytest.approx(-2.4, abs=.22)
    assert r.horizontal.width == pytest.approx(13, abs=1)
    assert r.elevation.width == pytest.approx(16, abs=1)
    assert 4 < r.delta_az < 6
    assert -3 < r.delta_el < -2


def test_rejects_edge_peak_partial_scan_and_duplicate_session():
    with pytest.raises(ValueError, match='主峰|边缘'):
        estimate(fixture(dx=23))
    original = fixture()
    estimate1 = estimate(original)
    with pytest.raises(ValueError, match='独立'):
        compare(original, original, estimate1, estimate1)
    for p in original['results'][:4]:
        p['valid'] = False
    with pytest.raises(ValueError, match='有效'):
        estimate(original)


def test_repeat_disagreement_is_reported():
    a = fixture()
    b = fixture(dx=8.5, session='two', when='2026-11-18T02:05:00+00:00')
    assert not compare(a, b, estimate(a), estimate(b))[0]
