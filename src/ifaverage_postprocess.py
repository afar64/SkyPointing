"""Offline processing for raw linear PSD exported by the IF Average plugin."""
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import uuid

import numpy as np

REST_HZ = 1420405751.77
C_KMS = 299792.458


@dataclass(frozen=True)
class Observation:
    ra_deg: float
    dec_deg: float
    midpoint_utc: str
    lat_deg: float
    lon_deg: float
    height_m: float


@dataclass(frozen=True)
class Loads:
    hot_path: str
    cold_path: str
    hot_k: float
    cold_k: float


def _path(data, name):
    return (data / name).resolve(strict=True)


def read_spectrum(path):
    if path.suffix.lower() != '.json' or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError('Expected an IF Average spectrum JSON (at most 16 MiB).')
    record = json.loads(path.read_text(encoding='utf-8-sig'))
    if (record.get('format_version') != 1 or record.get('mode') != 'unlimited_linear_power'
            or record.get('background_applied_to_raw_psd') is not False
            or record.get('capture_kind') not in ('target', 'background')):
        raise ValueError('Expected a target or completed background with raw linear PSD; display amplitude is unsupported.')
    f = np.asarray(record['frequency_hz'], dtype=float)
    p = np.asarray(record['mean_psd_linear'], dtype=float)
    n, fs, center = record['fft_size'], float(record['sample_rate_hz']), float(record['center_frequency_hz'])
    if (type(n) is not int or not 2 <= n <= 8192 or f.shape != (n,) or p.shape != (n,)
            or not 0 < fs <= 61.44e6 or not 0 < center <= 6e9 or np.any(f <= 0)
            or not np.allclose(f, center - fs / 2 + np.arange(n) * fs / n, rtol=0, atol=1e-5)
            or not np.isfinite(p).all() or np.any(p < 0)
            or type(record['frame_count']) is not int or record['frame_count'] <= 0
            or not math.isclose(record['effective_seconds'], record['frame_count'] * n / fs, rel_tol=1e-6)):
        raise ValueError('The spectrum grid, linear PSD, or exposure metadata is invalid.')
    for idx in record.get('excluded_bins', []):
        if type(idx) is not int or not 0 <= idx < n:
            raise ValueError('Invalid excluded bin.')
        p[idx] = np.nan
    if record.get('dc_removal'):
        p[n // 2] = np.nan
    return f, p, record


def _matching_spectrum(data, name, f, target):
    path = _path(data, name)
    ref_f, p, r = read_spectrum(path)
    fields = ('sample_rate_hz', 'center_frequency_hz', 'fft_size', 'fft_window', 'dc_removal',
              'input_kind', 'iq_normalization_scale', 'power_unit')
    if not np.array_equal(f, ref_f) or any(r.get(key) is None or r[key] != target.get(key) for key in fields):
        raise ValueError(f'Incompatible spectrum grid or input format: {path.name}')
    a, b = target.get('receiver_config'), r.get('receiver_config')
    if (not isinstance(a, dict) or a != b or not a.get('source')
            or not (a.get('bandwidth_hz') or a.get('reference_level_dbm') is not None)
            or not any(a.get(key) is not None for key in ('gain_db', 'gain_reduction_db', 'reference_level_dbm'))
            or a.get('agc') is not False or a.get('rtl_agc') is not False):
        raise ValueError(f'Need matching receiver metadata and fixed gain for {path.name}.')
    return path, p, r


def apply_loads(p, hot, cold, hot_k, cold_k):
    if not (math.isfinite(hot_k) and math.isfinite(cold_k) and hot_k > cold_k >= 0):
        raise ValueError('Effective load temperatures must satisfy hot_k > cold_k >= 0.')
    delta = hot - cold
    valid = (cold > 0) & (delta > np.finfo(float).eps * hot) & np.isfinite(delta)
    if not valid.any():
        raise ValueError('No valid load channels: check that hot PSD exceeds cold PSD.')
    gain = np.full_like(p, np.nan)
    gain[valid] = delta[valid] / (hot_k - cold_k)
    trx = cold / gain - cold_k
    return cold_k + (p - cold) / gain, trx, gain


def lsrk_axis(f, obs):
    from astropy import units as u
    from astropy.coordinates import CartesianDifferential, EarthLocation, SkyCoord, SpectralCoord
    from astropy.time import Time
    from astropy.utils import iers

    if not (0 <= obs.ra_deg < 360 and -90 <= obs.dec_deg <= 90 and -90 <= obs.lat_deg <= 90
            and -180 <= obs.lon_deg <= 180 and math.isfinite(obs.height_m)):
        raise ValueError('Invalid ICRS coordinates or station position.')
    utc = datetime.fromisoformat(obs.midpoint_utc)
    if utc.tzinfo is None:
        raise ValueError('Provide an explicit timezone for the observation midpoint (e.g. Z or +08:00).')
    target = SkyCoord(ra=obs.ra_deg*u.deg, dec=obs.dec_deg*u.deg, distance=1*u.kpc,
                      pm_ra_cosdec=0*u.mas/u.yr, pm_dec=0*u.mas/u.yr, radial_velocity=0*u.km/u.s)
    site = EarthLocation.from_geodetic(obs.lon_deg*u.deg, obs.lat_deg*u.deg, obs.height_m*u.m)
    with iers.conf.set_temp('auto_download', False), iers.conf.set_temp('auto_max_age', None):
        itrs = site.get_itrs(obstime=Time(utc))
        observer = itrs.realize_frame(itrs.cartesian.with_differentials(CartesianDifferential([0, 0, 0]*u.m/u.s)))
        spec = SpectralCoord(f*u.Hz, observer=observer, target=target,
                             doppler_rest=REST_HZ*u.Hz, doppler_convention='radio')
        velocity = spec.with_observer_stationary_relative_to('lsrk').to_value(u.km/u.s)
    return velocity, target.galactic


def read_lab(path, gal):
    from astropy.io import fits

    with fits.open(path, do_not_scale_image_data=True) as hdus:
        h = hdus[0].header
        if (h.get('NAXIS') != 3 or [h.get(f'CTYPE{i}') for i in (1, 2, 3)] != ['GLON-CAR', 'GLAT-CAR', 'VELO-LSR']
                or h.get('BUNIT') != 'K' or h.get('CUNIT3', '').lower() != 'm/s'
                or 'Leiden/Argentine/Bonn' not in h.get('OBJECT', '')
                or not 0 < abs(h['BITPIX'])//8 * h['NAXIS1'] * h['NAXIS2'] * h['NAXIS3'] <= 512 * 1024**2):
            raise ValueError('Expected the original LAB Galactic cube (VELO-LSR in m/s, brightness in K).')
        lon = h['CRVAL1'] + (np.arange(h['NAXIS1']) + 1 - h['CRPIX1']) * h['CDELT1']
        lat = h['CRVAL2'] + (np.arange(h['NAXIS2']) + 1 - h['CRPIX2']) * h['CDELT2']
        x = int(np.argmin(abs((lon - gal.l.deg + 180) % 360 - 180)))
        y = int(np.argmin(abs(lat - gal.b.deg)))
        if (abs((lon[x] - gal.l.deg + 180) % 360 - 180) > abs(h['CDELT1'])/2 + 1e-8
                or abs(lat[y] - gal.b.deg) > abs(h['CDELT2'])/2 + 1e-8):
            raise ValueError('Requested direction is outside the LAB cube.')
        # Gzip requires a sequential read; repeated subsection seeks re-inflate the cube.
        cube = hdus[0].data if path.suffix.lower() == '.gz' else hdus[0].section
        raw = np.asarray(cube[:, y, x], dtype=float)
        raw[raw == h.get('BLANK', np.nan)] = np.nan
        tb = raw * h.get('BSCALE', 1) + h.get('BZERO', 0)
        v = (h['CRVAL3'] + (np.arange(tb.size) + 1 - h['CRPIX3']) * h['CDELT3']) / 1000
    return v, tb, dict(file=str(path), l_deg=float(lon[x] % 360), b_deg=float(lat[y]), spatial='nearest_grid')


def read_hi4pi(directory, gal):
    from astropy.io import fits
    from astropy_healpix import HEALPix

    sky, tiles = HEALPix(nside=1024, order='ring'), HEALPix(nside=4, order='ring')
    pixel = int(sky.lonlat_to_healpix(gal.l, gal.b))
    parent = int(tiles.nested_to_ring(sky.ring_to_nested(pixel) // (1024//4)**2))
    path = directory / f'HPX_{parent+1:03d}.fits'
    with fits.open(path, memmap=True) as hdus:
        hdu = hdus['HI4PI-HPX']
        h = hdu.header
        if (h.get('HPX4IDX') != parent or h.get('NSIDE') != 1024 or h.get('ORDERING') != 'RING'
                or h.get('COORDSYS') != 'GALACTIC' or h.get('SPEC6') != 'LSRK'
                or h.get('1CTYP6') != 'VRAD' or h.get('1CUNI6') != 'm/s' or h.get('BUNIT') != 'K'):
            raise ValueError('Expected an official HI4PI HEALPix LSRK tile in K.')
        rows = np.flatnonzero(hdu.data['HPXINDEX'] == pixel)
        if rows.size != 1:
            raise ValueError(f'HI4PI tile has no unique row for pixel {pixel}.')
        row = int(rows[0]); tb = np.asarray(hdu.data['DATA'][row], dtype=float)
        v = (h['1CRVL6'] + (np.arange(tb.size) + 1 - h['1CRPX6']) * h['1CDLT6']) / 1000
        return v, tb, dict(file=str(path), hpx_index=pixel, l_deg=float(hdu.data['GLON'][row]),
                           b_deg=float(hdu.data['GLAT'][row]), spatial='nearest_healpix_pixel')


def _overlay(v, tb, observed_v, valid):
    if not np.isfinite(v).all() or not (np.all(np.diff(v) > 0) or np.all(np.diff(v) < 0)):
        raise ValueError('Invalid reference velocity grid.')
    idx = np.argsort(v)
    values = np.interp(observed_v, v[idx], tb[idx], left=np.nan, right=np.nan)
    mask = valid & np.isfinite(values)
    if mask.sum() < 2:
        raise ValueError('Reference and usable observed spectrum have no shared velocity coverage.')
    candidates = np.flatnonzero(mask)
    peak = candidates[np.argmax(values[mask])]
    return values, dict(overlap_channels=int(mask.sum()), reference_peak_lsrk_kms=float(observed_v[peak]),
                        reference_peak_k=float(values[peak]))


def process(data, spectrum_path, observation=None, loads=None, off_path=None, lab_path=None,
            hi4pi_directory=None, frequency_correction_hz=0., calibration_note=None):
    path = _path(data, spectrum_path)
    f, p, raw = read_spectrum(path)
    if not math.isfinite(frequency_correction_hz) or np.any(f + frequency_correction_hz <= 0):
        raise ValueError('Invalid additive frequency correction.')
    if (lab_path or hi4pi_directory) and observation is None:
        raise ValueError('Survey comparison requires observation coordinates, station, and UTC midpoint.')
    if frequency_correction_hz and not (calibration_note or '').strip():
        raise ValueError('Supply the source of the additive frequency correction in calibration_note.')
    corrected = f + frequency_correction_hz
    topo = C_KMS * (1 - corrected / REST_HZ)
    columns = dict(frequency_hz=f, corrected_frequency_hz=corrected, radio_topocentric_kms=topo,
                   raw_psd_linear=p)
    metadata = dict(input=str(path), capture_kind=raw['capture_kind'], input_saved_utc=raw.get('saved_utc'),
                    effective_seconds=raw['effective_seconds'], input_gap_events=raw.get('input_gap_events'),
                    rest_frequency_hz=REST_HZ, frequency_correction_added_hz=frequency_correction_hz,
                    calibration_note=calibration_note, observation=asdict(observation) if observation else None,
                    load_calibration=None, off_reference=None, surveys={})
    signal, signal_unit = p, 'Linear PSD'
    if loads is not None:
        hp, hot, h = _matching_spectrum(data, loads.hot_path, f, raw)
        cp, cold, c = _matching_spectrum(data, loads.cold_path, f, raw)
        if len({hp, cp, path}) != 3:
            raise ValueError('Hot, cold and target spectra must be separate captures.')
        ta, trx, gain = apply_loads(p, hot, cold, loads.hot_k, loads.cold_k)
        columns.update(antenna_temperature_k=ta, receiver_temperature_k=trx, load_gain_psd_per_k=gain)
        metadata['load_calibration'] = dict(hot_file=str(hp), cold_file=str(cp), hot_k=loads.hot_k,
            cold_k=loads.cold_k, hot_effective_seconds=h['effective_seconds'], cold_effective_seconds=c['effective_seconds'],
            valid_channels=int(np.isfinite(ta).sum()), negative_receiver_temperature_channels=int((trx < 0).sum()),
            scale='antenna_temperature; no spillover, atmospheric or main-beam efficiency correction')
        signal, signal_unit = ta, 'Antenna temperature (K)'
    if off_path:
        off, p_off, r_off = _matching_spectrum(data, off_path, f, raw)
        if off == path:
            raise ValueError('The target cannot serve as its own OFF reference.')
        ratio = np.divide(p - p_off, p_off, out=np.full_like(p, np.nan), where=p_off > 0)
        columns['on_off_fractional'] = ratio
        signal, signal_unit = ratio, '(ON - OFF) / OFF'
        if loads is not None:
            signal, signal_unit = (p - p_off) / columns['load_gain_psd_per_k'], 'ON - OFF antenna temperature (K)'
            columns['on_off_antenna_temperature_k'] = signal
        metadata['off_reference'] = dict(file=str(off), effective_seconds=r_off['effective_seconds'])
    x, xlabel = topo, 'Radio topocentric velocity (km/s)'
    if observation:
        x, gal = lsrk_axis(corrected, observation)
        xlabel = 'Radio LSRK velocity (km/s)'
        columns['radio_lsrk_kms'] = x
        metadata['galactic_direction'] = dict(l_deg=float(gal.l.deg), b_deg=float(gal.b.deg))
        for name, ref, reader in (('LAB', lab_path, read_lab), ('HI4PI', hi4pi_directory, read_hi4pi)):
            if ref:
                v, tb, info = reader(_path(data, ref), gal)
                values, match = _overlay(v, tb, x, np.isfinite(signal))
                columns[f'{name.lower()}_brightness_k'] = values
                metadata['surveys'][name] = {**info, **match, 'beam_matched': False, 'velocity_fit': False}

    output = data / 'exports' / 'hi_postprocess' / uuid.uuid4().hex
    output.mkdir(parents=True)
    csv_path, figure = output / 'spectrum.csv', output / 'comparison.png'
    np.savetxt(csv_path, np.column_stack(tuple(columns.values())), delimiter=',',
               header=','.join(columns), comments='', fmt='%.12g')
    _plot(figure, x, signal, xlabel, signal_unit, columns, metadata['surveys'])
    result = {**metadata, 'channels': f.size, 'csv': str(csv_path), 'plot': str(figure),
              'report': str(output / 'report.json'), 'automatic_detection': False}
    (output / 'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return result


def _plot(path, x, signal, xlabel, ylabel, columns, surveys):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5.4 if surveys else 3.8), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2 if surveys else 1, 1, sharex=True, squeeze=False)[:, 0]
    axes[0].plot(x, signal, lw=.8, color='#166b78')
    axes[0].set(ylabel=ylabel, title='IF Average observation')
    if surveys:
        coverage = np.zeros(x.size, dtype=bool)
        for name in surveys:
            ref = columns[f'{name.lower()}_brightness_k']
            coverage |= np.isfinite(ref)
            axes[1].plot(x, ref, lw=1, label=name)
        axes[1].set(ylabel='Survey brightness (K)', title='Nearest direction, without antenna beam convolution')
        axes[1].legend()
        axes[1].set_xlim(float(x[coverage].min()), float(x[coverage].max()))
    axes[-1].set_xlabel(xlabel)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(path, dpi=150)
