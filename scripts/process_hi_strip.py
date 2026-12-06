"""Export IF Average point files and compare a Galactic strip with LAB."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from hi_band_coverage import inspect_coverage
from his2_lab_comparison import lab_beam_profiles
from ifaverage_postprocess import Observation, lsrk_axis
from ifaverage_rf_cycles import LOSSES, validate_segments


def mad(data):
    return 1.4826*np.median(np.abs(data-np.median(data)))


def narrow_score(power, usable):
    residual = np.full(power.shape, np.nan)
    indices = np.flatnonzero(usable)
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
        db = 10*np.log10(power[run])
        residual[run] = db-median_filter(db, size=13, mode='nearest')
    center, noise = np.nanmedian(residual), mad(residual[usable])
    if noise <= 0:
        raise ValueError('Narrow-channel detection requires measurable noise')
    return (residual-center)/noise


def smooth_level(signal, weights, penalty):
    count = len(signal)
    bands = np.zeros((3, count))
    bands[0] = weights
    for i, left in enumerate((1., -2., 1.)):
        for j in range(i, 3):
            bands[j-i, i:count-2+i] += left*(1., -2., 1.)[j]*penalty
    return solveh_banded(bands, weights*signal, lower=True, check_finite=False)


def narrow_rts(signal, valid, sideband):
    # Preserve the strength and robust weights from the earlier narrow-peak comparison.
    strength = 64.
    weights = valid.astype(float)
    pilot = smooth_level(signal, weights, strength)
    good_sideband = valid & sideband
    noise = mad((signal-pilot)[good_sideband])
    if noise <= 0:
        raise ValueError('The RTS sideband noise estimate is zero')
    curvature = gaussian_filter1d(np.diff(pilot, n=2), 1.25, mode='nearest')
    curvature_scale = max(3.2*mad(curvature[good_sideband[1:-1]]), .015*noise)
    penalty = strength/np.clip((abs(curvature)/curvature_scale)**2, 1., 10.)
    estimate = pilot
    for _ in range(4):
        robust = weights/np.maximum(1., abs(signal-estimate)/(3.5*noise))
        estimate = smooth_level(signal, robust, penalty)
    return estimate


def fit_baseline(power, velocity, template, usable, valid):
    sideband = (((velocity >= -185) & (velocity <= -125)) | ((velocity >= 60) & (velocity <= 118))) & (template < 3.)
    fit_bins = sideband & valid
    if fit_bins.sum() < 50:
        raise ValueError('Insufficient clean baseline sidebands')
    db = 10*np.log10(np.where(usable, power, 1.))
    design = np.polynomial.polynomial.polyvander(velocity/100, 2)
    x, y = design[fit_bins], db[fit_bins]
    initial = np.linalg.lstsq(x, y, rcond=None)[0]
    fit = least_squares(lambda coeff: x@coeff-y, initial, loss='soft_l1', f_scale=.04)
    if not fit.success:
        raise ValueError('Baseline fit did not converge')
    contrast = 100*np.expm1((db-design@fit.x)*np.log(10)/10)
    return np.where(usable, contrast, 0.), sideband


def write_ifaverage(path, frequency, row):
    display = row['display']
    settings = (2048, 100, 1053, 105300, True, False, False)
    keys = ('frame_size', 'intermediate', 'dynamic_groups', 'sliding_window_ffts', 'dc_removal',
            'unlimited_average', 'background_recorded')
    if tuple(display[k] for k in keys) != settings or len(display['amplitude']) != len(frequency):
        raise ValueError('The IF Average export did not meet its configured settings')
    timestamp = datetime.fromisoformat(row['observation']['midpoint_utc']).astimezone()
    suffix = 'AM' if timestamp.hour < 12 else 'PM'
    date = f'{timestamp.month}/{timestamp.day}/{timestamp.year} {timestamp.hour%12 or 12}:{timestamp.minute:02}:{timestamp.second:02} {suffix}'
    with path.open('x', encoding='ascii', newline='\r\n') as handle:
        handle.write(f'{date}  Counts:105300 DCRemoval:True ExcludedCenterBin:{len(frequency)//2}\n')
        handle.writelines(f'{f/1e6:.9f}  {a:.9f}\n' for f, a in zip(frequency, display['amplitude'], strict=True))
        handle.write('\n')


def process(run, lab_file, output):
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8'))
    targets = sorted(plan['targets'], key=lambda p: p['galactic_deg'])
    records = [json.loads((run/f"{p['point']}.json").read_text(encoding='utf-8')) for p in targets]
    radio, config = records[0]['radio_readback'], records[0]['capture']['config']
    n = config['nfft']
    rate = radio['sample_rate_hz']
    frequency = radio['center_hz']+(np.arange(n)-n//2)*rate/n
    usable = np.zeros(n, dtype=bool)
    for low, high in inspect_coverage((frequency[0], frequency[-1]),[radio]).usable_hz:
        usable |= (frequency >= low) & (frequency <= high)
    usable[config['excluded_bins']] = False
    scores, sub_scores, axes, powers = [], [], [], []
    for target, row in zip(targets, records, strict=True):
        capture = row['capture']
        if (row['role'] != target['point'] or row['data_origin'] != 'real_ad9361_his2' or capture['state'] != 'complete'
            or row['radio_readback'] != radio or capture['config'] != config
            or capture['effective_seconds'] < plan['duration_seconds']-1 or row['pointing_error_deg'] > .75
            or capture['dropped_samples'] or any(row['counter_delta'][k] for k in LOSSES)):
            raise ValueError(f"Invalid observation record for {target['point']}")
        power = np.asarray(capture['mean_power_linear'])
        segments = validate_segments(capture, power, rate)
        if len(segments) != 3:
            raise ValueError('Expected three subintegrations per point')
        scores.append(narrow_score(power, usable))
        sub_scores.append(np.stack([narrow_score(part, usable) for _, part in segments]))
        axes.append(lsrk_axis(frequency, Observation(**row['observation'])))
        powers.append(power)
    scores = np.stack(scores)
    shared = np.sum(scores >= 6, axis=0) >= 2
    lab_velocity, profiles = lab_beam_profiles(lab_file,[gal for _, gal in axes],[20.])
    points = []
    fig, (observed, reference) = plt.subplots(2,1,sharex=True,figsize=(9.5,6.4),layout='constrained')
    output.mkdir(parents=True)
    for target, row, power, score, subs, (velocity, gal), model in zip(
            targets, records, powers, scores, sub_scores, axes, profiles[0], strict=True):
        template = np.interp(velocity, lab_velocity, model, left=np.nan, right=np.nan)
        transient = (score >= 6)&(np.sum(subs >= 4,axis=0)==1)&(np.max(subs,axis=0)>=8)&(np.sum(subs < 3,axis=0)==2)
        flag = shared | transient
        valid = usable & ~flag
        residual, sideband = fit_baseline(power,velocity,template,usable,valid)
        smooth = narrow_rts(residual,valid,sideband)
        fit = valid & (velocity >= -105) & (velocity <= 45) & np.isfinite(template)
        raw_r = float(np.corrcoef(residual[fit],template[fit])[0,1])
        rts_r = float(np.corrcoef(smooth[fit],template[fit])[0,1])
        peak_window = fit & (velocity >= -22) & (velocity <= 28)
        peak = float(velocity[np.flatnonzero(peak_window)[np.argmax(smooth[peak_window])]])
        gal_lon, gal_lat = target['galactic_deg']
        label = f'l={gal_lon:g}°, b={gal_lat:g}°'
        show = (velocity >= -108)&(velocity <= 65)
        line, = observed.plot(velocity[show],np.where(valid,smooth,np.nan)[show],lw=1.3,label=label+f'  (r={rts_r:.2f})')
        observed.plot(velocity[show],np.where(valid,residual,np.nan)[show],color=line.get_color(),lw=.55,alpha=.21)
        reference.plot(lab_velocity,model,color=line.get_color(),lw=1.3,label=label)
        role = target['point']
        write_ifaverage(output/f'{role}_IFAverage.txt',frequency,row)
        np.savetxt(output/f'{role}_lsrk.csv',np.column_stack((frequency,velocity,power,np.where(usable,residual,np.nan),
            np.where(valid,smooth,np.nan),template,usable,shared,transient)), delimiter=',',comments='',
            header='topocentric_hz,lsrk_km_s,raw_psd_linear,baseline_removed_pct,narrow_rts_pct,lab_20deg_k,usable,shared_rf_candidate,transient_rf_candidate')
        points.append(dict(point=role,galactic_deg=target['galactic_deg'],estimated_galactic_deg=[gal.l.deg,gal.b.deg],
            midpoint_utc=row['observation']['midpoint_utc'],effective_seconds=row['capture']['effective_seconds'],
            pointing_model_error_deg=row['pointing_error_deg'],
            sliding_window_effective_seconds=row['display']['sliding_window_seconds'],
            display_gain=row['display']['display_gain'], display_level=row['display']['display_level'],
            masked_comparison_bins=int(np.sum(usable & flag & (velocity>=-105)&(velocity<=45))),
            raw_lab_r=raw_r,narrow_rts_lab_r=rts_r,narrow_rts_main_peak_kms=peak))
    observed.set_title('Measured spectra, narrow-peak RTS (64)')
    observed.set_ylabel('Relative power (%)')
    reference.set_title('LAB, assumed 20° Gaussian beam')
    reference.set_ylabel('Brightness temperature (K)')
    reference.set_xlabel('Radio LSRK velocity (km/s)')
    reference.set_xlim(-105,65)
    for ax in (observed,reference):
        ax.axhline(0, color='#626970', lw=.55)
        ax.grid(alpha=.23)
        ax.legend(loc='best',fontsize=8)
    fig.savefig(output/'hi_strip_lab.png',dpi=165)
    plt.close(fig)
    summary = dict(raw_directory=str(run.resolve()),lab_cube=str(lab_file.resolve()),beam_fwhm_deg=20,
        radio_readback=radio,baseline_sidebands_lsrk_kms=[[-185,-125],[60,118]],lab_template_sideband_max_k=3,
        lab_comparison_lsrk_kms=[-105,45],velocity_shift_fitted=False,rts_strength=64,points=points)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Directory containing plan.json and raw observations')
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='New product directory. Defaults to RUN/processed.')
    args = parser.parse_args()
    summary = process(args.run, args.lab, args.output or args.run/'processed')
    print(json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
