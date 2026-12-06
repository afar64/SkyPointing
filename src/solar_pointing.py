"""Estimate the local pointing offset from the two cuts of a solar cross."""
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np

from solar_scan import half_power_width, offset_azel


@dataclass(frozen=True)
class AxisPeak:
    center: float
    width: float
    step: float
    contrast_to_residual: float


@dataclass(frozen=True)
class PointingEstimate:
    horizontal: AxisPeak
    elevation: AxisPeak
    delta_az: float
    delta_el: float
    reference_az: float
    reference_el: float


def _peak(points, axis):
    other = 'y' if axis == 'x' else 'x'
    cut = [p for p in points if p[f'{other}_deg'] == 0.0]
    data = sorted((p[f'mean_actual_{axis}_deg'], p['mean_psd_linear']) for p in cut
                  if p.get('valid') is True and p.get('effective_seconds', 0) > 0
                  and p.get(f'mean_actual_{axis}_deg') is not None
                  and p.get('mean_psd_linear') is not None)
    label = '水平' if axis == 'x' else '俯仰'
    if len(data) < 7 or len(data) < .8 * len(cut):
        raise ValueError(f'{label}：至少需要 7 个有效测点且有效率不低于 80%')
    x, power = np.asarray(data, dtype=float).T
    if not np.isfinite([x, power]).all() or np.any(power <= 0):
        raise ValueError(f'{label}：采样角度或线性功率无效')
    gap = np.diff(x)
    step = float(np.median(gap))
    if step <= 0 or np.min(gap) <= 0 or np.max(gap) > 2.6 * step:
        raise ValueError(f'{label}：扫点重合或中间缺点过多')
    width = half_power_width(x, power)
    span = float(x[-1] - x[0])
    if not width or not 2 * step <= width['fwhm_deg'] < .88 * span:
        raise ValueError(f'{label}：主峰缺少两侧半功率交点，或采样过疏')
    # Search only beam shapes compatible with the measured wings, solving
    # the gain and tilted baseline for each candidate center and width.
    y = (power - np.min(power)) / np.ptp(power)
    span_slope = (x - np.mean(x)) / span
    center0, w0 = width['center_sample_deg'], width['fwhm_deg']
    best = None
    for c in np.linspace(center0 - step, center0 + step, 41):
        if min(c - x[0], x[-1] - c) < max(step, .12 * span):
            continue
        for w in np.linspace(max(2 * step, .65 * w0), min(span, 1.8 * w0), 23):
            g = np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)
            design = np.column_stack((g, np.ones(len(x)), span_slope))
            coeff = np.linalg.lstsq(design, y, rcond=None)[0]
            a, _, slope = coeff
            if a <= 0 or abs(slope) > a * .65:
                continue
            rms = float(np.sqrt(np.mean((y - design @ coeff) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, float(c), float(w), float(a))
    if best is None or best[3] < 5 * best[0]:
        raise ValueError(f'{label}：峰靠近边缘或和单个波束主峰不符')
    rms, center, corrected_width, fitted_amplitude = best
    return AxisPeak(center, corrected_width, step, fitted_amplitude / max(rms, 1e-12))


def estimate(payload):
    if (payload.get('type') != 'solar_beam_scan' or payload.get('status') != 'complete'
            or payload.get('spec', {}).get('mode') != 'cross'):
        raise ValueError('请选择已完成的太阳十字波束扫描')
    points = payload['results']
    if len(points) > 81:
        raise ValueError('十字扫描点数超限')
    horizontal, elevation = _peak(points, 'x'), _peak(points, 'y')
    center = next((p for p in points if p['x_deg'] == 0 and p['y_deg'] == 0), {})
    meta = center.get('first_sample_metadata') or center.get('last_sample_metadata') or {}
    try:
        az, el = (float(meta[key]) for key in ('sun_az_deg', 'sun_el_deg'))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('中心测点缺少太阳坐标') from exc
    if not math.isfinite(az) or not 0 < el < 85:
        raise ValueError('太阳中心坐标无效或过于接近天顶')
    # x is angular distance along the tangent plane; delta_az is an axis angle.
    peak_az, peak_el = offset_azel(az, el, horizontal.center, elevation.center)
    return PointingEstimate(horizontal, elevation, (peak_az - az + 180) % 360 - 180,
                            peak_el - el, az, el)


def compare(primary, repeat, first, second):
    if not primary.get('session_id') or not repeat.get('session_id') or primary['session_id'] == repeat['session_id']:
        raise ValueError('请选择另一轮独立完成的扫描')
    if any(primary.get(k) != repeat.get(k) for k in ('site', 'pointing_model', 'receiver_config', 'data_origin')):
        raise ValueError('两轮站点、标定模型、接收设置或数据来源不同')
    if any(primary['spec'].get(k) != repeat['spec'].get(k) for k in ('band_low', 'band_high')):
        raise ValueError('两轮的功率频带不同')
    times = [datetime.fromisoformat(p['started_utc']).timestamp() for p in (primary, repeat)]
    if abs(times[1] - times[0]) < 2.0:
        raise ValueError('两轮扫描的开始时间重合')
    dx = abs(first.horizontal.center - second.horizontal.center)
    dy = abs(first.elevation.center - second.elevation.center)
    tx = max(.5, .5 * min(first.horizontal.step, second.horizontal.step))
    ty = max(.5, .5 * min(first.elevation.step, second.elevation.step))
    return dx <= tx and dy <= ty, dx, dy, tx, ty
