"""Calibrate raw IF Average spectra without reusing display data or guessing metadata."""
import json

import numpy as np
import pytest

from ifaverage_postprocess import C_KMS, REST_HZ, Loads, Observation, lsrk_axis, process


def record(path, temp, *, gain_db=60, agc=False, kind='target'):
    n, fs, center = 64, 3e6, 1420655750
    # Synthetic bandpass, T_rx = 50 K. Ignore the plugin's display background.
    gain = np.linspace(1, 3, n) * 1e-10
    path.write_text(json.dumps(dict(format_version=1, mode='unlimited_linear_power', capture_kind=kind,
        frequency_hz=(center-fs/2+np.arange(n)*fs/n).tolist(), mean_psd_linear=(gain*(temp+50)).tolist(),
        fft_size=n, fft_window='rectangular', sample_rate_hz=fs, center_frequency_hz=center,
        effective_seconds=8192*n/fs, frame_count=8192, power_unit='dBFS/Hz', input_kind='independent_int16',
        iq_normalization_scale=32768, dc_removal=True, excluded_bins=[n//2], background_applied_to_raw_psd=False,
        background_display_amplitude=[100]*n, receiver_config=dict(source='HIS2', bandwidth_hz=2e6,
        gain_db=gain_db, agc=agc, rtl_agc=False))), encoding='utf-8')


def test_load_calibration_preserves_raw_data_and_reports_off_difference(tmp_path):
    for name, temp in [('target', 40), ('hot', 300), ('cold', 77), ('off', 25)]:
        record(tmp_path/f'{name}.json', temp, kind='background' if name=='off' else 'target')
    input_file = tmp_path/'target.json'
    before = input_file.read_bytes()
    result = process(tmp_path, 'target.json', loads=Loads('hot.json','cold.json',300,77), off_path='off.json',
                     frequency_correction_hz=1500, calibration_note='synthetic LO offset')
    table = np.genfromtxt(result['csv'], names=True, delimiter=',')
    valid = np.arange(table.size)!=32
    for key, kelvin in [('antenna_temperature_k',40),('receiver_temperature_k',50),('on_off_antenna_temperature_k',15)]:
        np.testing.assert_allclose(table[key][valid], kelvin)
        assert np.isnan(table[key][32])
    np.testing.assert_allclose(table['on_off_fractional'][valid], .2)
    assert table['corrected_frequency_hz'][0] - table['frequency_hz'][0] == 1500
    assert input_file.read_bytes() == before
    assert not result['automatic_detection']


@pytest.mark.parametrize('wrong', ['gain','agc','labels','coordinates'])
def test_rejects_unmatched_or_ambiguous_calibration(tmp_path, wrong):
    record(tmp_path/'target.json', 40)
    record(tmp_path/'hot.json', 300, gain_db=40 if wrong=='gain' else 60, agc=wrong=='agc')
    record(tmp_path/'cold.json', 77)
    if wrong=='coordinates':
        with pytest.raises(ValueError,match='requires observation'):
            process(tmp_path,'target.json',lab_path='lab.fits')
    else:
        if wrong=='labels':
            record(tmp_path/'hot.json', 10)
        with pytest.raises(ValueError,match='matching receiver metadata|hot PSD exceeds'):
            process(tmp_path,'target.json',loads=Loads('hot.json','cold.json',300,77))
    assert not (tmp_path/'exports').exists()


def test_lsrk_sign_and_scale_against_projected_motion():
    import astropy.units as u
    from astropy.coordinates import EarthLocation, LSRK, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    obs = Observation(8.1, 56.8, '2026-11-20T10:36:55Z',25.3183,110.4089,180)
    with iers.conf.set_temp('auto_download',False), iers.conf.set_temp('auto_max_age',None):
        target = SkyCoord(obs.ra_deg*u.deg,obs.dec_deg*u.deg, distance=1*u.kpc,
                          pm_ra_cosdec=0*u.mas/u.yr, pm_dec=0*u.mas/u.yr, radial_velocity=0*u.km/u.s)
        site = EarthLocation.from_geodetic(obs.lon_deg*u.deg,obs.lat_deg*u.deg,obs.height_m*u.m)
        bary = target.radial_velocity_correction(obstime=Time(obs.midpoint_utc), location=site).to_value(u.km/u.s)
        solar = target.transform_to(LSRK()).radial_velocity.to_value(u.km/u.s)
    v, _ = lsrk_axis(np.array([REST_HZ,REST_HZ-1e3]), obs)
    assert v[0] == pytest.approx(bary+solar, abs=.01)
    assert v[1] - v[0] == pytest.approx(C_KMS*1000/REST_HZ, abs=5e-5)
    with pytest.raises(ValueError,match='timezone'):
        lsrk_axis(np.array([REST_HZ]), Observation(8.1,56.8,'2026-11-20T10:36:55',25.3,110.4,180))
