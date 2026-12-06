"""Compare the M31 survey template with actual stationary blank IQ at two LOs."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from hi_band_coverage import inspect_coverage
from his2_lab_comparison import fit_fixed_template, fit_joint_template
from ifaverage_postprocess import C_KMS, REST_HZ, Observation, lsrk_axis
from ifaverage_rf_cycles import merge_bands, reference_drift, referenced_ratio, validate_segments


def load_blank(path):
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    capture, radio = record['capture'], record['radio']
    flags = ('incomplete_blocks', 'missing_blocks', 'invalid_packets',
             'bridge_dropped_blocks', 'plugin_dropped_samples')
    if (record.get('data_origin') != 'real_board_stationary_unknown_direction' or capture['state'] != 'complete'
            or capture['dropped_samples'] != 0 or any(record['loss'].get(key) != 0 for key in flags)):
        raise ValueError(f'Expected a complete stationary blank without IQ loss: {path}')
    settings = capture['config']
    rate, lo, size = radio['sample_rate_hz'], radio['center_hz'], settings['nfft']
    if settings['sample_rate_hz'] != rate or settings['center_frequency_hz'] != lo:
        raise ValueError(f'Board and plugin frequencies disagree: {path}')
    power = np.asarray(capture['mean_power_linear'], dtype=float)
    if power.shape != (size,) or not np.all(np.isfinite(power) & (power >= 0)):
        raise ValueError(f'Invalid full-interval PSD: {path}')
    segments = validate_segments(capture, power, rate)
    if len(segments) < 6:
        raise ValueError(f'Expected at least two nonoverlapping blank triples: {path}')
    f = lo + (np.arange(size) - size//2)*(rate/size)
    band = inspect_coverage((f[0], f[-1]), [radio])
    valid = np.zeros(f.size, dtype=bool)
    for low, high in band.usable_hz:
        valid |= (f >= low) & (f <= high)
    for index in settings['excluded_bins']:
        valid[index] = False
    return f, valid, radio, settings, segments


def evaluate(paths, template_file, station, out, tsys):
    template_data = np.genfromtxt(template_file, delimiter=',', names=True)
    template_velocity = template_data['lsrk_km_s']
    width = '18'
    template_temperature = template_data[f'diff{width}_k']
    vlow, vhigh = -550., -150.
    band = (template_velocity >= vlow) & (template_velocity <= vhigh)
    peak = np.nanmax(template_temperature[band])
    if not 0 < peak or not np.all(np.diff(template_velocity) > 0):
        raise ValueError('Invalid fixed template')
    records = [load_blank(path) for path in paths]
    first_radio, first_profile = records[0][2:4]
    if any(radio[key] != first_radio[key] for _, _, radio, _, _ in records
           for key in ('sample_rate_hz', 'bandwidth_hz', 'gain_db', 'iq_word_bits')):
        raise ValueError('Receiver configurations differ beyond LO')
    if any(profile[key] != first_profile[key] for _, _, _, profile, _ in records
           for key in ('nfft', 'fft_window', 'dc_removal', 'power_unit')):
        raise ValueError('FFT configurations differ')
    if records[0][2]['center_hz'] == records[1][2]['center_hz']:
        raise ValueError('Expected two distinct LO readbacks')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(data_origin='real_stationary_iq_unknown_direction', template_source=str(template_file.resolve()),
                  assumed_beam_deg=int(width), lsrk_fit_window_km_s=[vlow, vhigh], assumed_tsys_k=tsys,
                  predicted_peak_k=float(peak), predicted_peak_fraction=float(peak/tsys), lo_results=[],
                  sky_detection_verified=False, formal_false_alarm_rate_established=False)
    paired = []
    native_bands = []
    for i, (f, valid, radio, profile, segments) in enumerate(records, 1):
        valid &= ~((f >= 1422194500) & (f <= 1422207500))
        by_lo = dict(file=str(paths[i-1].resolve()), board=radio, trials=[], unused_last_segments=len(segments)%3)
        for j in range(0, len(segments)-2, 3):
            triple = segments[j:j+3]
            times = [(obj['first_callback_utc_unix'] + obj['last_callback_utc_unix'])/2 for obj, _ in triple]
            exposures = [obj['effective_seconds'] for obj, _ in triple]
            if max(exposures) / min(exposures) > 1.05:
                raise ValueError('Blank triple exposures differ by more than five percent')
            early, center, late = [np.where(valid, values, np.nan) for _, values in triple]
            ratio, off_control = referenced_ratio(early, center, late, times)
            obs = Observation(10.6847, 41.26875, datetime.fromtimestamp(times[1], timezone.utc).isoformat(),
                              station['lat'], station['lon'], station['alt'])
            velocity, _ = lsrk_axis(f, obs)
            model = np.interp(velocity, template_velocity, template_temperature, left=np.nan, right=np.nan)
            model[(velocity < vlow) | (velocity > vhigh)] = np.nan
            fit = fit_fixed_template(f, ratio, model)
            injected = np.where(np.isfinite(model), model/tsys, 0.)
            weight = (times[1]-times[0])/(times[2]-times[0])
            injected_ratio, _ = referenced_ratio(early, center + ((1-weight)*early + weight*late)*injected, late, times)
            fit_added = fit_fixed_template(f, injected_ratio, model)
            transfer = (fit_added['fraction_per_k'] - fit['fraction_per_k'])*tsys
            np.testing.assert_allclose(transfer, 1., atol=1e-9)
            equivalent = fit['fraction_per_k'] * peak
            csv = out / f'lo_{i}_blank_{j//3+1}.csv'
            np.savetxt(csv, np.column_stack((f, velocity, ratio, off_control, model)), delimiter=',', comments='',
                       header='topocentric_hz,lsrk_km_s,blank_residual,off_off_fraction,template_k')
            by_lo['trials'].append(dict(file=csv.name, blank_segment_indices=[j, j+1, j+2],
                effective_seconds=exposures, signed_equivalent_template_peak_fraction=float(equivalent),
                absolute_ratio_to_assumed_sky_peak=abs(equivalent)/(peak/tsys), fit=fit,
                blank_windows=reference_drift(f, ratio), injection_response=transfer))
            # Radio velocity decreases as frequency increases, so both frequency grids ascend.
            rf_lsrk = REST_HZ * (1. - velocity/C_KMS)
            if i == 1:
                paired.append([(rf_lsrk, ratio)])
                native_bands.append([(f, ratio, model)])
            else:
                if j//3 < len(paired):
                    paired[j//3].append((rf_lsrk, ratio))
                    native_bands[j//3].append((f, ratio, model))
        report['lo_results'].append(by_lo)
    band_hz = tuple(REST_HZ*(1-v/C_KMS) for v in (vhigh, vlow))
    report['overlap_trials'] = []
    for tiles, native in zip(paired, native_bands, strict=True):
        # A loose bound exposes measured disagreement. It is not a detection acceptance threshold.
        if len(tiles) == 2:
            grid, combined, support, info = merge_bands(tiles, band_hz, tolerance=.25)
            model = np.interp(C_KMS * (1-grid/REST_HZ), template_velocity, template_temperature,
                              left=np.nan, right=np.nan)
            fit = fit_fixed_template(grid, combined, model)
            equivalent = fit['fraction_per_k'] * peak
            joint = fit_joint_template(native)
            injected_bands = [(frequency, ratio + prediction/tsys, prediction)
                              for frequency, ratio, prediction in native]
            joint_added = fit_joint_template(injected_bands)
            transfer = (joint_added['fraction_per_k'] - joint['fraction_per_k'])*tsys
            np.testing.assert_allclose(transfer, 1., atol=1e-9)
            joint_equivalent = joint['fraction_per_k'] * peak
            csv = out / f'combined_blank_{len(report["overlap_trials"])+1}.csv'
            np.savetxt(csv, np.column_stack((grid, combined, support, model)), delimiter=',', comments='',
                       header='lsrk_frequency_hz,blank_residual,tunings,template_k')
            report['overlap_trials'].append(dict(
                csv=csv.name, overlap_channels=info['overlap_channels'], missing_channels=info['missing_channels'],
                overlap_rms_fractional=info['overlap_rms_fractional'],
                signed_equivalent_template_peak_fraction=float(equivalent),
                absolute_ratio_to_assumed_sky_peak=abs(equivalent)/(peak/tsys), fit=fit,
                joint_native_fit=dict(joint, injection_response=transfer,
                    signed_equivalent_template_peak_fraction=float(joint_equivalent),
                    absolute_ratio_to_assumed_sky_peak=abs(joint_equivalent)/(peak/tsys))))
    with (out/'report.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('captures', nargs=2, type=Path)
    parser.add_argument('--template', required=True, type=Path)
    parser.add_argument('--site', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--assume-tsys-k', type=float, default=100.)
    args = parser.parse_args()
    if not math.isfinite(args.assume_tsys_k) or args.assume_tsys_k <= 0:
        parser.error('System temperature scenario must be finite and positive')
    evaluate(args.captures, args.template, json.loads(args.site.read_text(encoding='utf-8-sig')),
             args.output, args.assume_tsys_k)
    print((args.output/'report.json').resolve())
