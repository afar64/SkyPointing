from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pytest

from ifaverage_postprocess import C_KMS, REST_HZ, Observation
from m31_template import evaluate_m31_template


def test_m31_report_fits_native_bands_and_rejects_mismatched_reference_geometry():
    target = [10.6847, 41.26875]
    reference = [5.0097, 6.9369]
    velocity = np.linspace(-600, -100, 501)
    profile = .018 * np.exp(-((velocity + 325)/125)**2)
    metadata = dict(signal_window_lsrk_km_s=[-550, -150], geometry={
        'M31': {'icrs_deg': target}, 'OFF': {'icrs_deg': reference}})
    stamp = ('2026-11-21T11:30:00+00:00', 25.3183, 110.4089, 180.)
    pointings = [Observation(*pos, *stamp) for pos in (reference, target, reference)]
    bands = []
    for index, axis in enumerate((velocity[320::-1], velocity[:139:-1])):
        f = REST_HZ*(1-axis/C_KMS)
        t = np.interp(axis, velocity, profile)
        baseline = (2*index-1)*(.01 + .002*(f-f.mean())/np.ptp(f))
        bands.append((f, baseline+t/100, baseline, axis, pointings))
    result = evaluate_m31_template((velocity, profile, metadata), bands)
    assert result['joint']['on_off']['fraction_per_k'] == pytest.approx(.01)
    assert result['joint']['off_off']['fraction_per_k'] == pytest.approx(0., abs=1e-10)
    assert result['shape_diagnostic_only']
    pointings[2] = Observation(97., 5., *stamp)
    with pytest.raises(ValueError, match='direction differs'):
        evaluate_m31_template((velocity, profile, metadata), bands)


def test_cycle_reports_fit_but_rejects_unstable_reference(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / 'scripts/process_his2_cycle.py'
    spec = spec_from_file_location('process_his2_cycle_test', script)
    process = module_from_spec(spec)
    spec.loader.exec_module(process)

    velocity = np.linspace(-600, -100, 501)
    profile = .018 * np.exp(-((velocity + 325)/125)**2)
    template_path = tmp_path / 'simulation_template.csv'
    np.savetxt(template_path, np.column_stack((velocity, profile)), delimiter=',', comments='',
               header='lsrk_km_s,diff18_k')
    target = [10.6847, 41.26875]
    reference = [5.0097, 6.9369]
    metadata = dict(input='public_hi4pi_predictions_not_new_sky_capture',
                    signal_window_lsrk_km_s=[-550, -150], geometry={
                        'M31': {'icrs_deg': target}, 'OFF': {'icrs_deg': reference}})
    template_path.with_suffix('.json').write_text(json.dumps(metadata), encoding='utf-8')
    observations = tuple(Observation(*position, '2026-11-21T11:30:00Z', 25.3183, 110.4089, 180.)
                         for position in (reference, target, reference))
    cycles = {}
    for i, axis in enumerate((velocity[300::-1], velocity[:199:-1])):
        f = REST_HZ*(1-axis/C_KMS)
        line = np.interp(axis, velocity, profile)/100
        control = np.full_like(f, .004)
        radio = dict(center_hz=(1421360000, 1422159998)[i], sample_rate_hz=3000000,
                     bandwidth_hz=2000000, gain_db=60, iq_word_bits=16, adc_bits=12)
        config = dict(nfft=2048, fft_window='rectangular', spectrum_backend='test',
                      power_unit='dBFS/Hz', dc_removal=True)
        t0 = 100*i
        cycles[tmp_path / f'cycle_{i}'] = (
            f, line, control, observations[1], radio, config, [(t0, t0+1), (t0+2, t0+3), (t0+4, t0+5)],
            [], (observations, (t0+.5, t0+2.5, t0+4.5)))
    monkeypatch.setattr(process, 'load_cycle', lambda path, **options: cycles[path])
    original_lsrk = process.lsrk_axis
    _, gal = original_lsrk(np.array([REST_HZ]), observations[1])
    monkeypatch.setattr(process, 'lsrk_axis', lambda freq, obs: (C_KMS*(1-freq/REST_HZ), gal))
    monkeypatch.setattr(process, 'heliocentric_frequency', lambda freq, obs: freq)

    result = process.process(list(cycles), tmp_path / 'output', window_hz=(1421e6, 1423e6),
                             tolerance=.01, reference_limit=.001, m31_template_path=template_path)
    assert result['m31_template']['joint']['on_off']['fraction_per_k'] == pytest.approx(.01)
    assert 'reference drift' in result['merge']['reason']
    assert not result['sky_detection_verified']
    assert not (tmp_path / 'output/merged.csv').exists()


@pytest.mark.parametrize('ra,dec,line_velocity', [(308.97, 40.66, 6.), (10.6847, 41.26875, -320.)],
                         ids=['cygnus', 'm31'])
def test_cycle_aligns_repeat_and_exports_fixed_pose_segments_in_lsrk(tmp_path, monkeypatch, ra, dec, line_velocity):
    from datetime import datetime
    from ifaverage_postprocess import lsrk_axis
    from ifaverage_rf_cycles import merge_bands

    script = Path(__file__).resolve().parents[1] / 'scripts/process_his2_cycle.py'
    spec = spec_from_file_location('process_his2_velocity_test', script)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = Observation(ra, dec, '2026-11-21T07:30:00Z', 25.3183, 110.4089, 180.)
    b = Observation(ra, dec, '2026-12-21T07:30:00Z', 25.3183, 110.4089, 180.)
    center = REST_HZ*(1-line_velocity/C_KMS)
    low, high = line_velocity-14, line_velocity+14
    def cycle(i, obs):
        f = center + np.arange(-200, 201)*1500. + i*180e3
        v, _ = lsrk_axis(f, obs)
        width = 2. if line_velocity > 0 else 9.
        y = .01*np.exp(-((v - line_velocity)/width)**2)
        t = datetime.fromisoformat(obs.midpoint_utc).timestamp()
        radio = dict(center_hz=round(f[len(f)//2]), sample_rate_hz=3000000,
                     bandwidth_hz=2000000, gain_db=60, iq_word_bits=16, adc_bits=12)
        cfg = dict(nfft=2048, fft_window='rectangular', spectrum_backend='test',
                   power_unit='dBFS/Hz', dc_removal=True)
        segments = [(dict(first_callback_utc_unix=t+lo, last_callback_utc_unix=t+hi), y)
                    for lo, hi in ((-60, -1), (1, 60))] if i == 0 else []
        return (f, y, y*0, obs, radio, cfg,
                [(t-200,t-100),(t-60,t+60),(t+100,t+200)], segments,
                ((obs, obs, obs), (t-150, t, t+150)))
    cycles = {tmp_path/'lo1': cycle(0, a), tmp_path/'lo2': cycle(1, b)}
    monkeypatch.setattr(mod, 'load_cycle', lambda path, **options: cycles[path])
    rf_window = (REST_HZ*(1-high/C_KMS), REST_HZ*(1-low/C_KMS))
    with pytest.raises(ValueError, match='overlap disagrees'):
        merge_bands([row[:2] for row in cycles.values()], rf_window, tolerance=.0001)
    out = tmp_path/'out'
    report = mod.process(list(cycles), out, window_lsrk_kms=(low, high),
                         tolerance=.0001, reference_limit=.001)
    result = np.genfromtxt(out/'merged.csv', names=True, delimiter=',')
    assert report['merge']['state'] == 'merged'
    assert report['merge']['velocity_frame'] == 'LSRK'
    assert np.all(np.diff(result['lsrk_km_s']) > 0)
    assert result['lsrk_km_s'][np.nanargmax(result['on_off_fraction'])] == pytest.approx(line_velocity, abs=.35)
    assert report['velocity_correction']['rest_frequency_hz'] == REST_HZ
    segs = np.genfromtxt(out/'cycle_1_segments.csv', names=True, delimiter=',')
    assert not np.array_equal(segs['on_segment_01_lsrk_km_s'], segs['on_segment_02_lsrk_km_s'])
    metadata = list(report['cycles'][0]['on_segments']['columns'].values())
    assert metadata[0]['observation']['ra_deg'] < ra < metadata[1]['observation']['ra_deg']
    for row in metadata:
        segment = Observation(**row['observation'])
        midpoint = (row['first_callback_utc_unix'] + row['last_callback_utc_unix']) / 2
        assert datetime.fromisoformat(segment.midpoint_utc).timestamp() == midpoint
        np.testing.assert_allclose(segs[row['velocity_column']], lsrk_axis(segs['topocentric_hz'], segment)[0])
