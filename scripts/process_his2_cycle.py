"""Export referenced IF Average sky spectra and check two LO settings."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from astro_math import julian_day, lst_deg
from ifaverage_postprocess import C_KMS, REST_HZ, lsrk_axis
from ifaverage_rf_cycles import heliocentric_frequency, load_cycle, merge_bands, reference_drift
from his2_lab_comparison import compare_lab
from m31_template import evaluate_m31_template, load_m31_template
from pointing_model import separation


def _segment_observation(observation, segment):
    midpoint = (segment['first_callback_utc_unix'] + segment['last_callback_utc_unix']) / 2
    time = datetime.fromtimestamp(midpoint, timezone.utc)
    parent_time = datetime.fromisoformat(observation.midpoint_utc)
    # The mount stays at one horizontal pose, so its hour angle and declination stay fixed.
    delta = lst_deg(julian_day(time), observation.lon_deg) - lst_deg(julian_day(parent_time), observation.lon_deg)
    return replace(observation, midpoint_utc=time.isoformat(), ra_deg=(observation.ra_deg + delta) % 360)


def _plot_velocity(path, velocity, ratio, control, time, lab_columns, limits):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5.4 if lab_columns else 3.8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2 if lab_columns else 1, 1, sharex=True, squeeze=False)[:, 0]
    axes[0].plot(velocity, ratio*100, label='ON vs. interpolated OFF', lw=.85)
    axes[0].plot(velocity, control*100, label='OFF after vs. OFF before', lw=.75, alpha=.75)
    axes[0].set(title=f'IF Average | {time}', ylabel='Relative power (%)')
    axes[0].legend(loc='best')
    if lab_columns:
        for name, model in lab_columns.items():
            width = name.removeprefix('lab_on_off_k_fwhm_').removesuffix('_deg')
            axes[1].plot(velocity, model, lw=1, label=f'{width} deg')
        axes[1].set(ylabel='Predicted difference (K)', title='LAB | assumed antenna beams')
        axes[1].legend(loc='best')
    if limits is not None:
        axes[-1].set_xlim(*limits)
    axes[-1].set_xlabel('Radio LSRK velocity (km/s)')
    for ax in axes:
        ax.axhline(0, color='#66717a', lw=.6)
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=150)


def process(directories, output, *, masks_hz=(), window_hz=None, window_lsrk_kms=None, tolerance=None, reference_limit=None,
            lab_path=None, lab_window_hz=None, lab_beam_widths=(12., 18., 24.), m31_template_path=None):
    if window_lsrk_kms is not None:
        lo, hi = window_lsrk_kms
        if window_hz is not None or not -C_KMS < lo < hi < C_KMS:
            raise ValueError('Specify one increasing LSRK velocity window or one heliocentric frequency window')
        # Radio velocity decreases with frequency; merge_bands requires an increasing frequency grid.
        merge_window = (REST_HZ*(1-hi/C_KMS), REST_HZ*(1-lo/C_KMS))
    else:
        merge_window = window_hz
    if lab_path is not None and lab_window_hz is None:
        raise ValueError('LAB comparison requires a fixed topocentric frequency window')
    if m31_template_path is not None and len(directories) != 2:
        raise ValueError('M31 template comparison requires two observing cycles at different LOs')
    m31_template = load_m31_template(m31_template_path) if m31_template_path is not None else None
    loaded = [load_cycle(path, masks_hz=masks_hz, include_geometry=True) for path in directories]
    output.mkdir(parents=True, exist_ok=False)
    records = []
    axes = []
    m31_bands = []
    for index, (freq, ratio, control, obs, radio, config, spans, segments, geometry) in enumerate(loaded, 1):
        velocity, gal = lsrk_axis(freq, obs)
        helio = heliocentric_frequency(freq, obs)
        topocentric_velocity = C_KMS*(1-freq/REST_HZ)
        axes.append(helio if window_lsrk_kms is None else REST_HZ*(1-velocity/C_KMS))
        if m31_template is not None:
            m31_bands.append((freq, ratio, control, velocity, geometry[0]))
        usable_control = control if merge_window is None else np.where(
            (axes[-1] >= merge_window[0]) & (axes[-1] <= merge_window[1]), control, np.nan)
        try:
            drift = reference_drift(freq, usable_control)
        except ValueError as error:
            drift = dict(error=str(error))
        np.savetxt(output / f'cycle_{index}.csv', np.column_stack((freq, helio, velocity, ratio, control, topocentric_velocity)),
                   delimiter=',', comments='',
                   header='topocentric_hz,heliocentric_hz,lsrk_km_s,on_off_fraction,off_off_fraction,topocentric_km_s')
        center = len(freq)//2
        delta = float(velocity[center] - topocentric_velocity[center])
        records.append(dict(directory=str(directories[index-1].resolve()), board=radio, plugin=config,
                            observation=asdict(obs), galactic_deg=[gal.l.deg, gal.b.deg],
                            capture_spans_utc_unix=spans, usable_channels=int(np.isfinite(ratio).sum()),
                            lsrk_minus_topocentric_km_s_at_center=delta,
                            reference_drift=drift))
        lab_columns = {}
        if lab_path is not None:
            lab_columns, lab_report = compare_lab(lab_path, lab_beam_widths, lab_window_hz,
                                                   freq, ratio, control, geometry)
            lab_file = output / f'cycle_{index}_lab.csv'
            columns = dict(topocentric_hz=freq, on_off_fraction=ratio, off_off_fraction=control,
                           **lab_columns, lsrk_km_s=velocity)
            np.savetxt(lab_file, np.column_stack(tuple(columns.values())), delimiter=',',
                       comments='', header=','.join(columns))
            records[-1]['lab_comparison'] = dict(csv=str(lab_file.resolve()), **lab_report)
        limits = window_lsrk_kms
        if limits is None and lab_window_hz is not None:
            limits = tuple(np.interp(lab_window_hz, freq, velocity)[::-1])
        plot = output / f'cycle_{index}_lsrk.png'
        _plot_velocity(plot, velocity, ratio, control, obs.midpoint_utc, lab_columns, limits)
        records[-1]['lsrk_plot'] = str(plot.resolve())
        if segments:
            segment_file = output / f'cycle_{index}_segments.csv'
            columns = dict(topocentric_hz=freq)
            metadata = {}
            for i, (segment, power) in enumerate(segments, 1):
                prefix = f'on_segment_{i:02}'
                name = f'{prefix}_off_fraction'
                velocity_column = f'{prefix}_lsrk_km_s'
                segment_observation = _segment_observation(obs, segment)
                columns[name] = power
                columns[velocity_column] = lsrk_axis(freq, segment_observation)[0]
                metadata[name] = dict(segment, observation=asdict(segment_observation), velocity_column=velocity_column)
            np.savetxt(segment_file, np.column_stack(tuple(columns.values())), delimiter=',',
                       comments='', header=','.join(columns))
            records[-1]['on_segments'] = dict(csv=str(segment_file.resolve()), shared_off_reference=True,
                                             columns=metadata)
    report = dict(cycles=records, excluded_topocentric_hz=masks_hz, sky_detection_verified=False,
                  velocity_correction=dict(frame='LSRK', convention='radio', rest_frequency_hz=REST_HZ,
                                           time='capture midpoint', on_off_reference_frame='topocentric RF'))
    if len(loaded) == 2:
        a, b = loaded
        first, second = a[3], b[3]
        fixed = ('sample_rate_hz', 'bandwidth_hz', 'gain_db', 'iq_word_bits', 'adc_bits')
        plugin = ('nfft', 'fft_window', 'spectrum_backend', 'power_unit', 'dc_removal')
        try:
            if abs(a[4]['center_hz']-b[4]['center_hz']) < 50e3:
                raise ValueError('LO change smaller than 50 kHz')
            if any(a[4][k] != b[4][k] for k in fixed) or any(a[5][k] != b[5][k] for k in plugin):
                raise ValueError('Mismatched receiver or FFT settings')
            if (first.lat_deg, first.lon_deg, first.height_m) != (second.lat_deg, second.lon_deg, second.height_m):
                raise ValueError('Station mismatch')
            pointing_sep = separation(first.ra_deg, first.dec_deg, second.ra_deg, second.dec_deg)
            if pointing_sep > 2.5:
                raise ValueError(f'ON pointing separation {pointing_sep:.2f} degrees exceeds 2.5 degrees')
            if not (a[6][-1][1] < b[6][0][0] or b[6][-1][1] < a[6][0][0]):
                raise ValueError('The two cycles overlap in time')
            if m31_template is not None:
                try:
                    report['m31_template'] = dict(template=str(m31_template_path.resolve()),
                                                  **evaluate_m31_template(m31_template, m31_bands))
                except ValueError as error:
                    report['m31_template'] = dict(state='unavailable', reason=str(error))
            if reference_limit is None or not 0 < reference_limit < 1:
                raise ValueError('An explicit OFF/OFF reference drift limit is required')
            for index, row in enumerate(records, 1):
                drift = row['reference_drift'].get('max_abs_window_median_fraction')
                if drift is None:
                    raise ValueError(f'Tuning {index} has insufficient usable OFF/OFF coverage')
                if drift > reference_limit:
                    raise ValueError(f'Tuning {index} reference drift {drift:.4g} exceeds {reference_limit:.4g}')
            _, _, _, control = merge_bands([(ax, row[2]) for ax, row in zip(axes, loaded)],
                                             merge_window, tolerance=tolerance)
            grid, ratio, support, overlap = merge_bands([(ax, row[1]) for ax, row in zip(axes, loaded)],
                                                         merge_window, tolerance=tolerance)
        except ValueError as error:
            report['merge'] = dict(state='rejected', reason=str(error))
        else:
            report['merge'] = dict(state='merged', target=overlap, off_control=control,
                                   on_separation_deg=pointing_sep)
            if window_lsrk_kms is None:
                columns = dict(heliocentric_hz=grid, on_off_fraction=ratio, tunings_contributing=support)
                report['merge'].update(window_heliocentric_hz=window_hz)
            else:
                columns = dict(lsrk_km_s=C_KMS*(1-grid[::-1]/REST_HZ), on_off_fraction=ratio[::-1],
                               tunings_contributing=support[::-1])
                report['merge'].update(velocity_frame='LSRK', window_lsrk_kms=window_lsrk_kms)
            np.savetxt(output / 'merged.csv', np.column_stack(tuple(columns.values())), delimiter=',',
                       comments='', header=','.join(columns))
        report['reference_limit_fractional'] = reference_limit
    with (output / 'report.json').open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cycles', nargs='+', type=Path, help='One or two directories with OFF / ON / OFF JSON')
    parser.add_argument('--output', type=Path, required=True)
    window = parser.add_mutually_exclusive_group()
    window.add_argument('--window-helio-mhz', nargs=2, type=float, metavar=('LOW', 'HIGH'))
    window.add_argument('--window-lsrk-kms', nargs=2, type=float, metavar=('LOW', 'HIGH'),
                        help='Radio LSRK velocity window for checking and merging two tunings')
    parser.add_argument('--tolerance', type=float, help='Maximum fractional power RMS disagreement')
    parser.add_argument('--reference-limit', type=float,
                        help='Maximum per-tuning absolute OFF/OFF median in a 100 kHz window')
    parser.add_argument('--mask-rf-mhz', nargs=2, type=float, action='append', default=[])
    parser.add_argument('--lab', type=Path, help='LAB FITS cube for Galactic H I shape comparison')
    parser.add_argument('--lab-window-rf-mhz', nargs=2, type=float, metavar=('LOW', 'HIGH'))
    parser.add_argument('--lab-beam-deg', nargs='+', type=float, default=[12., 18., 24.],
                        help='Assumed circular Gaussian beam widths for the LAB comparison')
    parser.add_argument('--m31-template', type=Path, help='HI4PI M31 beam forecast CSV with its JSON sidecar')
    args = parser.parse_args()
    if len(args.cycles) > 2 or (len(args.cycles) == 2 and
            (not (args.window_helio_mhz or args.window_lsrk_kms)
             or args.tolerance is None or args.reference_limit is None)):
        parser.error('Two cycles require a frequency or LSRK velocity window, --tolerance and --reference-limit.')
    if bool(args.lab) != bool(args.lab_window_rf_mhz):
        parser.error('Use --lab and --lab-window-rf-mhz together.')
    if args.m31_template and len(args.cycles) != 2:
        parser.error('--m31-template requires two cycles.')
    hz = lambda interval: tuple(x * 1e6 for x in interval)
    result = process(args.cycles, args.output, masks_hz=tuple(map(hz, args.mask_rf_mhz)),
                     window_hz=hz(args.window_helio_mhz) if args.window_helio_mhz else None,
                     window_lsrk_kms=args.window_lsrk_kms,
                     tolerance=args.tolerance, reference_limit=args.reference_limit,
                     lab_path=args.lab, lab_beam_widths=args.lab_beam_deg,
                     lab_window_hz=hz(args.lab_window_rf_mhz) if args.lab_window_rf_mhz else None,
                     m31_template_path=args.m31_template)
    if result.get('merge', {}).get('state') == 'rejected':
        print(result['merge']['reason'], file=sys.stderr)
        return 2
    print((args.output / 'report.json').resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
