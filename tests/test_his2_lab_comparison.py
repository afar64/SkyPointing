import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord

from his2_lab_comparison import differential_model, fit_fixed_template, fit_joint_template, lab_beam_profiles


def test_model_applies_velocity_and_reference_weights_per_direction():
    v = np.arange(-8., 9.)
    profile = np.maximum(0., 5. - abs(v))
    velocity = np.stack([v - 2, v, v + 2])
    profiles = np.stack([profile, 4 * profile, 2 * profile])
    model = differential_model(v, profiles, velocity, (0, 1, 4))
    idx = len(v)//2
    assert model[idx] == pytest.approx(20 - .75 * 3 - .25 * 6)
    assert np.isnan(model[0]) and np.isnan(model[-1])


def test_template_fit_recovers_signed_amplitude_without_absorbing_a_slope():
    f = np.linspace(1420.22e6, 1420.54e6, 221)
    t = 30 * np.exp(-((f - 1420.37e6)/45e3)**2)
    y = .02 + .005 * (f-f.mean())/np.ptp(f) + .0007*t
    y[30:38] = np.nan
    result = fit_fixed_template(f, y, t)
    assert result['fraction_per_k'] == pytest.approx(.0007)
    assert result['shape_correlation'] == pytest.approx(1.)
    result = fit_fixed_template(f, -y, t)
    assert result['fraction_per_k'] == pytest.approx(-.0007)
    assert result['shape_correlation'] == pytest.approx(-1.)


def test_joint_template_preserves_line_amplitude_with_different_lo_baselines():
    grids = [np.linspace(1420.7e6, 1422.2e6, 157), np.linspace(1421.2e6, 1423.0e6, 193)]
    spectra = []
    for index, f in enumerate(grids):
        t = 0.018 * np.exp(-((f - 1421.73e6)/600e3)**2)
        y = (-1)**index*(.014 + .02 * (f-f.mean())/np.ptp(f)) + t/100
        y[18:26] = np.nan
        spectra.append((f, y, t))
    result = fit_joint_template(spectra)
    assert result['fraction_per_k'] == pytest.approx(.01)
    assert result['shape_correlation'] == pytest.approx(1.)
    assert result['usable_channels'] == 334
    assert result['per_band_template_energy_fraction'] == pytest.approx(
        [1-result['per_band_template_energy_fraction'][1], result['per_band_template_energy_fraction'][1]])


def test_joint_template_rejects_a_band_with_no_independent_shape():
    f = np.linspace(1., 2., 25)
    with pytest.raises(ValueError, match='no distinct shape'):
        fit_joint_template([(f, f, f**2), (f, f, f)])


def test_lab_beam_profiles_preserve_uniform_temperature_and_ignore_wrapped_duplicate(tmp_path):
    from astropy.io import fits

    hdu = fits.PrimaryHDU(np.zeros((3, 5, 5), dtype=np.int16))
    for axis, label, increment, start in [(1, 'GLON-CAR', 90, 0), (2, 'GLAT-CAR', 45, -90),
                                          (3, 'VELO-LSR', 1000, -1000)]:
        hdu.header[f'CTYPE{axis}'] = label
        hdu.header[f'CRPIX{axis}'] = 1
        hdu.header[f'CRVAL{axis}'] = start
        hdu.header[f'CDELT{axis}'] = increment
    hdu.header.update(OBJECT='Leiden/Argentine/Bonn synthetic fixture', BUNIT='K', CUNIT3='m/s', BSCALE=2, BZERO=3, BLANK=-32768)
    hdu.data[:] = np.arange(3)[:, None, None]
    hdu.data[:, :, -1] = 15000
    hdu.data[1, 2, 0] = -32768
    path = tmp_path / 'fixture.fits'
    hdu.writeto(path)
    v, p = lab_beam_profiles(path, [SkyCoord(359*u.deg, 0*u.deg, frame='galactic')], [24])
    np.testing.assert_array_equal(v, [-1., 0., 1.])
    np.testing.assert_allclose(p[0, 0, [0, 2]], [3., 7.])
    assert np.isnan(p[0, 0, 1])
