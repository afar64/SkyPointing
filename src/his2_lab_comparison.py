"""Predict the Galactic foreground of an AD9361 OFF / ON / OFF cycle."""
from dataclasses import asdict

import numpy as np

from ifaverage_postprocess import lsrk_axis
from ifaverage_rf_cycles import ROLES


def lab_beam_profiles(path, sky_positions, beam_widths):
    """Return LAB spectra averaged under assumed circular Gaussian beams."""
    from astropy.io import fits

    beam_widths = np.asarray(beam_widths, dtype=float)
    if (beam_widths.ndim != 1 or not 1 <= beam_widths.size <= 8
            or not np.isfinite(beam_widths).all() or np.any((beam_widths < 1) | (beam_widths > 40))
            or np.unique(beam_widths).size != beam_widths.size):
        raise ValueError('Expected 1 to 8 distinct assumed beam widths from 1 to 40 degrees')
    with fits.open(path, do_not_scale_image_data=True) as hdu:
        h = hdu[0].header
        if (h.get('NAXIS') != 3 or [h.get(f'CTYPE{i}') for i in (1, 2, 3)] != ['GLON-CAR', 'GLAT-CAR', 'VELO-LSR']
                or h.get('BUNIT') != 'K' or h.get('CUNIT3', '').lower() != 'm/s'
                or 'Leiden/Argentine/Bonn' not in h.get('OBJECT', '')
                or not 0 < abs(h['BITPIX'])//8 * h['NAXIS1'] * h['NAXIS2'] * h['NAXIS3'] <= 512 * 1024**2):
            raise ValueError('Expected a LAB Galactic HI cube with velocity in m/s and brightness in K')
        axes = [h[f'CRVAL{i}'] + (np.arange(h[f'NAXIS{i}']) + 1 - h[f'CRPIX{i}']) * h[f'CDELT{i}']
                for i in (1, 2, 3)]
        longitude, latitude, velocity = axes
        if abs(longitude[0] - longitude[-1]) >= 360 - 1e-7:
            longitude = longitude[:-1]
        lon, lat = np.meshgrid(np.deg2rad(longitude), np.deg2rad(latitude))
        pixel_area = np.cos(lat)
        profiles = np.full((len(beam_widths), len(sky_positions), velocity.size), np.nan)
        cube = hdu[0].data
        for j, gal in enumerate(sky_positions):
            angle = np.rad2deg(np.arccos(np.clip(np.sin(lat)*np.sin(gal.b.rad)
                    + pixel_area*np.cos(gal.b.rad)*np.cos(lon-gal.l.rad), -1, 1)))
            y, x = np.nonzero(angle <= 2 * beam_widths.max())
            if not x.size:
                continue
            relative_angle = angle[y, x, None] / beam_widths
            weights = pixel_area[y, x, None] * np.exp(-4*np.log(2)*relative_angle**2)
            weights[relative_angle > 2] = 0
            total = weights.sum(axis=0)
            for start in range(0, velocity.size, 32):
                stop = start + 32
                raw = cube[start:stop, y, x]
                valid = np.isfinite(raw) & (raw != h.get('BLANK', np.nan))
                used = valid.astype(float) @ weights
                sums = np.where(valid, raw, 0.) @ weights
                mean = np.divide(sums, used, out=np.full_like(sums, np.nan),
                                 where=(used > 0) & (used >= .95 * total))
                profiles[:, j, start:stop] = (mean * h.get('BSCALE', 1.) + h.get('BZERO', 0.)).T
    order = np.argsort(velocity)
    return velocity[order] / 1000., profiles[..., order]


def differential_model(survey_velocity, profiles, per_direction_velocity, times):
    """Subtract the same interpolated reference used for the measured PSD."""
    before, on, after = [np.interp(v, survey_velocity, p, left=np.nan, right=np.nan)
                         for v, p in zip(per_direction_velocity, profiles, strict=True)]
    t0, t1, t2 = times
    if not t0 < t1 < t2:
        raise ValueError('Expected chronologically ordered reference and target midpoints')
    w = (t1 - t0) / (t2 - t0)
    return on - (1-w)*before - w*after


def _project_template(frequency, measured, predicted):
    valid = np.isfinite(frequency) & np.isfinite(measured) & np.isfinite(predicted)
    if valid.sum() < 16:
        raise ValueError('Insufficient unmasked channels in the template comparison window')
    f, y, p = frequency[valid], measured[valid], predicted[valid]
    span = np.ptp(f)
    if span <= 0:
        raise ValueError('Invalid template comparison frequency span')
    nuisance = np.column_stack((np.ones(f.size), (f-f.mean())/span))
    y = y - nuisance @ np.linalg.lstsq(nuisance, y, rcond=None)[0]
    t = p - nuisance @ np.linalg.lstsq(nuisance, p, rcond=None)[0]
    # Affine predictions have no component independent of the fitted baseline.
    if np.linalg.norm(t) <= np.finfo(float).eps * max(1., np.linalg.norm(p)) * f.size:
        raise ValueError('Prediction has no distinct shape in the comparison window')
    return y, t


def _template_result(y, t):
    norm = np.linalg.norm(y) * np.linalg.norm(t)
    return dict(usable_channels=y.size, fraction_per_k=float((t @ y)/(t @ t)),
                shape_correlation=float(np.clip((t @ y)/norm, -1., 1.)) if norm else None)


def fit_fixed_template(frequency, measured, predicted):
    """Describe shape agreement at the expected frequency, without searching for an offset."""
    return _template_result(*_project_template(frequency, measured, predicted))


def fit_joint_template(bands):
    """Fit one line coefficient on native grids with a separate affine baseline per LO.

    Channels have equal fit weight. The result is a shape diagnostic, with no
    independence assumption or estimated detection significance.
    """
    if len(bands) != 2:
        raise ValueError('Expected two distinct tuning bands')
    powers, templates = zip(*(_project_template(*band) for band in bands))
    energy = np.array([t @ t for t in templates])
    result = _template_result(np.concatenate(powers), np.concatenate(templates))
    return dict(result, per_band_template_energy_fraction=(energy/energy.sum()).tolist())


def compare_lab(path, beam_widths, fit_window_hz, frequency, measured, off_control, context):
    lo, hi = fit_window_hz
    if not 0 < lo < hi:
        raise ValueError('Expected an increasing LAB comparison window')
    observations, midpoints = context
    transformed = [lsrk_axis(frequency, obs) for obs in observations]
    survey_v, profiles = lab_beam_profiles(path, [g for _, g in transformed], beam_widths)
    shot_velocity = [v for v, _ in transformed]
    use = (frequency >= lo) & (frequency <= hi) & np.isfinite(measured)
    columns, entries = {}, []
    for width, profiles_at_width in zip(beam_widths, profiles, strict=True):
        predicted = differential_model(survey_v, profiles_at_width, shot_velocity, midpoints)
        name = f'lab_on_off_k_fwhm_{width:g}_deg'
        columns[name] = predicted
        entry = dict(assumed_fwhm_deg=width, column=name)
        try:
            result = fit_fixed_template(frequency[use], measured[use], predicted[use])
            control = fit_fixed_template(frequency[use], off_control[use], predicted[use])
        except ValueError as error:
            entry['error'] = str(error)
        else:
            peak = np.flatnonzero(use)[np.nanargmax(predicted[use])]
            entry.update(reference_peak_topocentric_hz=float(frequency[peak]), reference_peak_k=float(predicted[peak]),
                         on_off=result, off_off_control=control)
        entries.append(entry)
    return columns, dict(cube=str(path.resolve()), observations=dict(zip(ROLES, map(asdict, observations))),
                         model='circular Gaussian beam assumptions; fit includes constant and slope',
                         fit_window_topocentric_hz=fit_window_hz, fitted_frequency_offsets=False, profiles=entries)
