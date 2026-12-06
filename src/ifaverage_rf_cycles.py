"""Compare independently referenced IF Average spectra on a common RF axis."""
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np

from hi_band_coverage import inspect_coverage
from ifaverage_postprocess import Observation

ROLES = ('off_before', 'on', 'off_after')
LOSSES = ('incomplete_blocks', 'missing_blocks', 'invalid_packets',
          'bridge_dropped_blocks', 'plugin_dropped_samples')


def validate_segments(capture, whole_power, sample_rate):
    """Check that disjoint segments account for the full receiver dwell."""
    raw = capture.get('segments')
    if raw is None:
        return []
    if not isinstance(raw, list) or not 2 <= len(raw) <= 8:
        raise ValueError('Invalid segmented dwell count')
    first_dwell, last_dwell = (capture[k] for k in ('first_callback_utc_unix', 'last_callback_utc_unix'))
    previous_last = -math.inf
    weights, powers, results = [], [], []
    for entry in raw:
        first, last = (entry[k] for k in ('first_callback_utc_unix', 'last_callback_utc_unix'))
        frames = entry['frame_count']
        power = np.asarray(entry['mean_power_linear'], dtype=float)
        if not first_dwell <= first <= last <= last_dwell or first <= previous_last:
            raise ValueError('Segment timestamps overlap or fall outside the dwell')
        if (type(frames) is not int or frames <= 0
                or not math.isclose(entry['effective_seconds'], frames * whole_power.size / sample_rate, rel_tol=1e-6)
                or power.shape != whole_power.shape or not np.isfinite(power).all() or np.any(power < 0)):
            raise ValueError('Invalid segment exposure or linear PSD')
        previous_last = last
        weights.append(frames)
        powers.append(power)
        results.append((entry, power))
    if (sum(weights) != capture['frame_count']
            or raw[0]['first_callback_utc_unix'] != first_dwell or previous_last != last_dwell
            or not np.allclose(np.average(powers, axis=0, weights=weights), whole_power, rtol=1e-9, atol=1e-30)):
        raise ValueError('Segment totals do not reproduce the complete dwell')
    return results


OFF_ENCODER_TOL_DEG = 0.25
OFF_SKY_TOL_DEG = 0.75


def validate_reference_pair(before, after):
    """Require matching sky directions for celestial references and matching encoders otherwise."""
    from pointing_model import separation

    a, b = before.get('requested_icrs_deg'), after.get('requested_icrs_deg')
    if before.get('pointing_calibration') != after.get('pointing_calibration'):
        raise ValueError('OFF observations use different pointing calibrations')
    legacy = before.get('pointing_calibration') is None
    if legacy or (a is None and b is None):
        if any(abs(before['pose'][k] - after['pose'][k]) > OFF_ENCODER_TOL_DEG
               for k in ('pan_deg', 'tilt_deg')):
            raise ValueError('OFF encoder poses differ by more than 0.25 degrees')
        return
    if (any(not isinstance(coords, (tuple, list)) or len(coords) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in coords)
            for coords in (a, b))
            or tuple(a) != tuple(b)
            or not (0 <= a[0] < 360 and -90 <= a[1] <= 90)):
        raise ValueError('OFF observations need the same celestial target and a recorded calibration')
    directions = [(r['observation']['ra_deg'], r['observation']['dec_deg']) for r in (before, after)]
    if any(not (0 <= ra < 360 and -90 <= dec <= 90) or separation(*a, ra, dec) > OFF_SKY_TOL_DEG
           for ra, dec in directions):
        raise ValueError('OFF observation missed its requested sky direction')
    if separation(*directions[0], *directions[1]) > OFF_SKY_TOL_DEG:
        raise ValueError('OFF sky positions differ by more than 0.75 degrees')


def load_cycle(directory, *, masks_hz=(), include_geometry=False):
    """Use the point accumulator's linear PSD, with its original RF metadata."""
    records = []
    for role in ROLES:
        path = Path(directory) / f'{role}.json'
        if path.stat().st_size > 16 * 1024**2:
            raise ValueError(f'Capture file too large: {path}')
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        if record.get('role') != role or record.get('data_origin') != 'real_ad9361_his2':
            raise ValueError(f'Expected a real AD9361 observation with role {role}')
        requested = record.get('requested_icrs_deg')
        if requested is not None:
            error = record.get('pointing_error_deg')
            tolerance = OFF_SKY_TOL_DEG if record.get('pointing_calibration') is not None else 3.0
            if type(error) not in (float, int) or not 0 <= error <= tolerance:
                raise ValueError(f'Capture did not meet its requested sky pointing: {path}')
        if any(record['counter_delta'].get(k) != 0 for k in LOSSES):
            raise ValueError(f'Capture reports IQ loss: {path}')
        records.append(record)
    before, on, after = records
    radio = on['radio_readback']
    config = on['capture']['config']
    receiver = on['receiver_config']
    if radio['protocol'] != 'HIS2' or receiver['agc'] is not False or receiver['rtl_agc'] is not False:
        raise ValueError('A fixed-gain HIS2 capture is required')
    n, rate, lo = config['nfft'], radio['sample_rate_hz'], radio['center_hz']
    if (type(n) is not int or not 64 <= n <= 8192 or n & (n-1)
            or config['sample_rate_hz'] != rate or config['center_frequency_hz'] != lo
            or config['power_unit'] != 'dBFS/Hz' or receiver['bandwidth_hz'] != radio['bandwidth_hz']
            or receiver['gain_db'] != radio['gain_db']):
        raise ValueError('Plugin grid or gain differs from the board readback')
    validate_reference_pair(before, after)
    if any(row.get('pointing_calibration') != on.get('pointing_calibration') for row in (before, after)):
        raise ValueError('ON and OFF observations use different pointing calibrations')
    if max(abs(before['pose'][k] - on['pose'][k]) for k in ('pan_deg', 'tilt_deg')) <= 0.25:
        raise ValueError('ON and OFF use the same encoder pose')
    powers, mids, spans, ids = [], [], [], []
    on_segments = []
    for row in records:
        c = row['capture']
        if (row['radio_readback'] != radio or row['receiver_config'] != receiver or c['config'] != config
                or c['state'] != 'complete' or c['dropped_samples'] != 0
                or type(c['frame_count']) is not int or c['frame_count'] < 1
                or not math.isclose(c['effective_seconds'], c['frame_count'] * n / rate, rel_tol=1e-6)):
            raise ValueError('Capture configuration or exposure differs from a completed receiver cycle')
        first, last = c['first_callback_utc_unix'], c['last_callback_utc_unix']
        if not math.isfinite(first) or not math.isfinite(last) or first >= last or (spans and first <= spans[-1][1]):
            raise ValueError('Captures overlap or have invalid callback timestamps')
        mid = (first + last) / 2
        stamp = datetime.fromisoformat(row['observation']['midpoint_utc'])
        if stamp.tzinfo is None or abs(stamp.timestamp() - mid) > 1:
            raise ValueError('Observation midpoint differs from the recorded IQ interval')
        power = np.asarray(c['mean_power_linear'], dtype=float)
        if power.shape != (n,) or not np.isfinite(power).all() or np.any(power < 0):
            raise ValueError('Expected complete raw linear PSD')
        segments = validate_segments(c, power, rate)
        if row is on:
            on_segments = segments
        powers.append(power)
        mids.append(mid)
        spans.append((first, last))
        ids.append((c['instance_id'], c['point_id']))
    if len(set(ids)) != 3:
        raise ValueError('A capture was reused within the cycle')
    f = lo + (np.arange(n) - n//2) * (rate/n)
    ratio, control = referenced_ratio(*powers, mids)
    coverage = inspect_coverage((f[0], f[-1]), [radio])
    valid = np.zeros(n, dtype=bool)
    for low, high in coverage.usable_hz:
        valid |= (f >= low) & (f <= high)
    for index in config.get('excluded_bins', []):
        if type(index) is not int or not 0 <= index < n:
            raise ValueError('Invalid excluded FFT bin')
        valid[index] = False
    for low, high in masks_hz:
        if not math.isfinite(low) or not math.isfinite(high) or not 0 < low < high:
            raise ValueError('Invalid RF mask interval')
        valid &= ~((f >= low) & (f <= high))
    ratio[~valid] = control[~valid] = np.nan
    segment_ratios = []
    for entry, power in on_segments:
        mid = (entry['first_callback_utc_unix'] + entry['last_callback_utc_unix']) / 2
        difference, _ = referenced_ratio(powers[0], power, powers[2], (mids[0], mid, mids[2]))
        difference[~valid] = np.nan
        metadata = {key: entry[key] for key in ('frame_count', 'effective_seconds',
                    'first_callback_utc_unix', 'last_callback_utc_unix')}
        segment_ratios.append((metadata, difference))
    result = f, ratio, control, Observation(**on['observation']), radio, config, spans, segment_ratios
    if include_geometry:
        return (*result, (tuple(Observation(**row['observation']) for row in records), tuple(mids)))
    return result


def heliocentric_frequency(f, observation):
    from astropy import units as u
    from astropy.coordinates import CartesianDifferential, EarthLocation, HCRS, SkyCoord, SpectralCoord
    from astropy.time import Time
    from astropy.utils import iers

    stamp = datetime.fromisoformat(observation.midpoint_utc)
    if stamp.tzinfo is None:
        raise ValueError('An explicit time zone is required')
    time = Time(stamp)
    target = SkyCoord(observation.ra_deg*u.deg, observation.dec_deg*u.deg, distance=1*u.Mpc,
                      pm_ra_cosdec=0*u.mas/u.yr, pm_dec=0*u.mas/u.yr, radial_velocity=0*u.km/u.s)
    site = EarthLocation.from_geodetic(observation.lon_deg, observation.lat_deg, observation.height_m)
    with iers.conf.set_temp('auto_download', False), iers.conf.set_temp('auto_max_age', None):
        location = site.get_itrs(time)
        observer = location.realize_frame(location.cartesian.with_differentials(
            CartesianDifferential([0, 0, 0]*u.m/u.s)))
        coord = SpectralCoord(f*u.Hz, observer=observer, target=target)
        return coord.with_observer_stationary_relative_to(HCRS(obstime=time)).to_value(u.Hz)


def referenced_ratio(before, target, after, times):
    t0, t1, t2 = times
    if not all(map(math.isfinite, times)) or not t0 < t1 < t2:
        raise ValueError('Expected independent, ordered OFF / ON / OFF captures')
    powers = [np.asarray(x, dtype=float) for x in (before, target, after)]
    if powers[0].ndim != 1 or any(x.shape != powers[0].shape for x in powers):
        raise ValueError('Power arrays must use the same grid')
    before, target, after = powers
    weight = (t1 - t0) / (t2 - t0)
    off = (1 - weight) * before + weight * after
    valid = np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
    control = np.divide(after - before, before, out=np.full_like(off, np.nan), where=valid)
    ratio = np.divide(target - off, off, out=np.full_like(off, np.nan),
                      where=valid & np.isfinite(target) & (target > 0))
    return ratio, control


def reference_drift(frequency_hz, control, *, window_hz=100_000.):
    """Measure broad OFF/OFF changes on the unfilled frequency grid."""
    frequency_hz = np.asarray(frequency_hz, dtype=float)
    control = np.asarray(control, dtype=float)
    if (frequency_hz.ndim != 1 or control.shape != frequency_hz.shape or frequency_hz.size < 2
            or not np.isfinite(frequency_hz).all() or not math.isfinite(window_hz) or window_hz <= 0):
        raise ValueError('Invalid reference drift grid or window')
    spacing = np.diff(frequency_hz)
    step = float(np.median(spacing))
    if step <= 0 or not np.allclose(spacing, step, rtol=1e-5, atol=1e-6):
        raise ValueError('Reference drift requires an increasing uniform grid')
    width = round(window_hz / step)
    if not 8 <= width <= control.size:
        raise ValueError('Reference drift window is outside the supported grid')
    medians = []
    for start in range(0, control.size-width+1, max(1, width//2)):
        region = control[start:start+width]
        good = region[np.isfinite(region)]
        if good.size >= .75 * width:
            medians.append(float(np.median(good)))
    if not medians:
        raise ValueError('Insufficient valid OFF/OFF data for reference drift')
    return dict(window_hz=width*step, windows=len(medians), max_abs_window_median_fraction=max(map(abs, medians)))


def check_reference_drift(frequency_hz, control, *, tolerance, window_hz=100_000.):
    if not 0 < tolerance < 1:
        raise ValueError('Invalid reference drift limit')
    info = reference_drift(frequency_hz, control, window_hz=window_hz)
    drift = info['max_abs_window_median_fraction']
    if drift > tolerance:
        raise ValueError(f'Reference drift {drift:.4g} exceeds {tolerance:.4g}')
    return info


def merge_bands(tiles, window_hz, *, tolerance, min_overlap=32):
    """Merge only agreeing channels, without renormalizing or filling masks.

    Tolerance is an explicit fractional power agreement requirement, not a
    detection threshold. Input axes must already share a reference frame.
    """
    low, high = map(float, window_hz)
    if not (0 < low < high < 6e9 and 0 < tolerance < 1 and min_overlap >= 2):
        raise ValueError('Invalid output window or agreement limits')
    tiles = [(np.asarray(f, dtype=float), np.asarray(y, dtype=float)) for f, y in tiles]
    if len(tiles) != 2:
        raise ValueError('Expected two independently referenced bands')
    spacing = []
    for f, y in tiles:
        if f.ndim != 1 or y.shape != f.shape or f.size < 2 or not np.isfinite(f).all():
            raise ValueError('Invalid RF or spectrum arrays')
        df = np.diff(f)
        if df.min() <= 0 or not np.allclose(df, np.median(df), rtol=1e-5, atol=1e-6):
            raise ValueError('RF grids must be uniform and increasing; retain masked channels')
        spacing.append(float(np.median(df)))
    step = max(spacing)
    count = int((high - low) // step) + 1
    if not 2 <= count <= 16384:
        raise ValueError('Requested grid outside the supported channel count')
    grid = low + np.arange(count) * step
    projected = np.array([np.interp(grid, f, y, left=np.nan, right=np.nan) for f, y in tiles])
    finite = np.isfinite(projected)
    support = finite.sum(axis=0)
    overlap = support == 2
    if np.count_nonzero(overlap) < min_overlap:
        raise ValueError('Insufficient usable overlap between tunings')
    diff = projected[0, overlap] - projected[1, overlap]
    mismatch = float(np.sqrt(np.mean(diff**2)))
    if mismatch > tolerance:
        raise ValueError(f'Tuning overlap disagrees: RMS {mismatch:.4g} exceeds {tolerance:.4g}')
    merged = np.divide(np.nansum(projected, axis=0), support, out=np.full(grid.shape, np.nan), where=support > 0)
    info = dict(overlap_channels=int(overlap.sum()), missing_channels=int((support == 0).sum()),
                overlap_rms_fractional=mismatch, overlap_tolerance_fractional=tolerance, step_hz=step)
    return grid, merged, support, info
