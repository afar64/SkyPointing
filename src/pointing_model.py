"""Encoder-to-sky geometry, independent of Tk and of the PTZ transport.

The multi-point model has four fitted parameters: a proper 3-D rotation
(base orientation) and an elevation encoder zero. Encoder signs are user
settings, not inferred from a successful go-to. It does not model backlash,
flexure, encoder scale errors or non-perpendicular mount axes.
"""
from __future__ import annotations

import math

import numpy as np

MIN_POINTS = 4
MODEL_KIND = 'rotation_tilt_zero_v1'
AUDIT_MIN_CALIBRATION_POINTS = 8
AUDIT_MIN_VALIDATION_POINTS = 4
AUDIT_VALIDATION_RMS_LIMIT_DEG = 2.0
AUDIT_VALIDATION_MAX_LIMIT_DEG = 5.0
AUDIT_VALIDATION_PAN_SPAN_LIMIT_DEG = 90.0
AUDIT_VALIDATION_TILT_SPAN_LIMIT_DEG = 20.0
AUDIT_VALIDATION_MIN_PAN_BINS = 2
AUDIT_VALIDATION_MIN_TILT_BINS = 2
AUDIT_VALIDATION_MIN_CELLS = 3


def _vector(az, el):
    a, e = np.radians([az, el])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _angles(v):
    return (math.degrees(math.atan2(v[1], v[0])) % 360.0,
            math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))))


def feedback_issue(reading, now, max_age=1.5):
    """Validate a complete sample from either transport, using its host timestamp."""
    if reading is None:
        return '等待反馈'
    if not isinstance(reading, dict):
        return '反馈无效'
    for field in ('pan', 'tilt', 't'):
        value = reading.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return '反馈无效'
    if not (0 <= reading['pan'] < 360 and 0 <= reading['tilt'] < 360):
        return '角度越界'
    if reading['t'] > now:
        return '反馈时间超前'
    if reading['t'] <= 0 or now - reading['t'] > max_age:
        return '反馈过期'
    return None


def separation(az1, el1, az2, el2):
    a, b = _vector(az1, el1), _vector(az2, el2)
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b)))


def _sign(value):
    return -1 if value == -1 else 1


def valid_model(model, az_sign=1, el_sign=1):
    """Return a JSON-safe model or None; never trust a damaged rotation."""
    if not isinstance(model, dict) or model.get('kind') != MODEL_KIND:
        return None
    try:
        if model['az_sign'] != _sign(az_sign) or model['el_sign'] != _sign(el_sign):
            return None
        rotation = np.asarray(model['rotation'], dtype=float)
        zero = float(model['tilt_zero_deg'])
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not math.isfinite(zero):
            return None
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or abs(np.linalg.det(rotation) - 1) > 1e-7:
            return None
        n = int(model['n_points'])
        rms, maximum = float(model['rms_deg']), float(model['max_deg'])
        if n < MIN_POINTS or not all(math.isfinite(v) and v >= 0 for v in (rms, maximum)):
            return None
        return dict(kind=MODEL_KIND, rotation=rotation.tolist(), tilt_zero_deg=zero,
                    az_sign=_sign(az_sign), el_sign=_sign(el_sign), n_points=n,
                    rms_deg=rms, max_deg=maximum)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def clean_samples(samples):
    """Preserve valid measured pairs, including labels and acquisition time."""
    if not isinstance(samples, list):
        return []
    result = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        try:
            p, t, a, e = (float(sample[k]) for k in ('pan', 'tilt', 'az', 'el'))
            if not all(math.isfinite(v) for v in (p, t, a, e)) or not -90 <= e <= 90:
                continue
            result.append(dict(pan=p % 360, tilt=t % 360, az=a % 360, el=e,
                               label=str(sample.get('label', '手动'))[:120],
                               utc=str(sample.get('utc', ''))[:64]))
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    return result


def _circular_span(values):
    """Smallest arc containing circular degree values."""
    if not values:
        return 0.0
    ordered = sorted(float(v) % 360.0 for v in values)
    if len(ordered) == 1:
        return 0.0
    gaps = [b - a for a, b in zip(ordered, ordered[1:])]
    gaps.append(ordered[0] + 360.0 - ordered[-1])
    return 360.0 - max(gaps)


def _coverage(points):
    """Return geometry coverage metrics used for an audit, not for fitting."""
    if not points:
        return dict(pan_span_deg=0.0, tilt_span_deg=0.0, az_span_deg=0.0,
                    el_span_deg=0.0, pan_bins=0, tilt_bins=0, cells=0)
    pan_bins = {int((p['pan'] % 360.0) // 45.0) for p in points}
    tilt_bins = {min(5, max(0, int(p['tilt'] // 15.0))) for p in points}
    cells = {(int((p['pan'] % 360.0) // 60.0),
              min(5, max(0, int(p['tilt'] // 15.0)))) for p in points}
    return dict(
        pan_span_deg=_circular_span([p['pan'] for p in points]),
        tilt_span_deg=float(max(p['tilt'] for p in points) - min(p['tilt'] for p in points)),
        az_span_deg=_circular_span([p['az'] for p in points]),
        el_span_deg=float(max(p['el'] for p in points) - min(p['el'] for p in points)),
        pan_bins=len(pan_bins), tilt_bins=len(tilt_bins), cells=len(cells),
    )


def _residuals(cal, points):
    result = []
    for point in points:
        predicted = forward(cal, point['pan'], point['tilt'])
        if predicted is not None:
            result.append(separation(*predicted, point['az'], point['el']))
    return result


def audit(cal, calibration_samples=None, validation_samples=None):
    """Assess calibration evidence without changing the active model.

    A fitted residual is only an internal consistency check.  The audit keeps
    it separate from held-out validation and reports coverage warnings so the
    UI cannot present a single anchor or a clustered fit as verified pointing.
    """
    calibration = clean_samples(
        cal.get('calibration_samples', []) if calibration_samples is None else calibration_samples)
    validation = clean_samples(
        cal.get('validation_samples', []) if validation_samples is None else validation_samples)
    model = valid_model(cal.get('pointing_model'), cal.get('az_sign', 1), cal.get('el_sign', 1))
    coverage = _coverage(calibration)
    validation_coverage = _coverage(validation)
    fit_residuals = _residuals(cal, calibration) if model else []
    validation_residuals = _residuals(cal, validation) if model else []
    issues = []

    if not model:
        if cal.get('pan_c') is not None:
            issues.append('当前只有单点零偏，未启用多点模型')
            level = 'single_point'
        else:
            issues.append('没有可用的天空标定模型')
            level = 'unconfigured'
        return dict(level=level, model_kind=None, calibration_count=len(calibration),
                    validation_count=len(validation), coverage=coverage,
                    validation_coverage=validation_coverage,
                    fit_rms_deg=None, fit_max_deg=None, validation_rms_deg=None,
                    validation_max_deg=None, validation_p95_deg=None, issues=issues)

    if len(calibration) < AUDIT_MIN_CALIBRATION_POINTS:
        issues.append(f'校准点只有 {len(calibration)} 个，建议至少 {AUDIT_MIN_CALIBRATION_POINTS} 个')
    if coverage['pan_span_deg'] < 120.0:
        issues.append('方位覆盖不足，建议跨越至少约 120°')
    if coverage['tilt_span_deg'] < 30.0:
        issues.append('俯仰覆盖不足，建议跨越至少约 30°')
    if coverage['pan_bins'] < 4 or coverage['tilt_bins'] < 3 or coverage['cells'] < 6:
        issues.append('校准点过于集中，无法稳定区分安装误差')

    fit_rms = math.sqrt(sum(v * v for v in fit_residuals) / len(fit_residuals)) if fit_residuals else None
    fit_max = max(fit_residuals) if fit_residuals else None
    validation_rms = (math.sqrt(sum(v * v for v in validation_residuals) /
                                 len(validation_residuals))
                      if validation_residuals else None)
    validation_max = max(validation_residuals) if validation_residuals else None
    validation_p95 = (float(np.percentile(validation_residuals, 95))
                      if validation_residuals else None)

    if len(validation) < AUDIT_MIN_VALIDATION_POINTS:
        issues.append(f'独立验证点只有 {len(validation)} 个，建议至少 {AUDIT_MIN_VALIDATION_POINTS} 个')
    elif validation_coverage['pan_span_deg'] < AUDIT_VALIDATION_PAN_SPAN_LIMIT_DEG:
        issues.append('独立验证方位覆盖不足，不能代表全方位指向')
    elif validation_coverage['tilt_span_deg'] < AUDIT_VALIDATION_TILT_SPAN_LIMIT_DEG:
        issues.append('独立验证俯仰覆盖不足，不能代表不同仰角')
    elif (
        validation_coverage['pan_bins'] < AUDIT_VALIDATION_MIN_PAN_BINS
        or validation_coverage['tilt_bins'] < AUDIT_VALIDATION_MIN_TILT_BINS
        or validation_coverage['cells'] < AUDIT_VALIDATION_MIN_CELLS
    ):
        issues.append('独立验证点过于集中，不能代表目标工作区域')
    if validation_rms is not None and validation_rms > AUDIT_VALIDATION_RMS_LIMIT_DEG:
        issues.append(f'独立验证 RMS {validation_rms:.2f}° 超过 {AUDIT_VALIDATION_RMS_LIMIT_DEG:.1f}°')
    if validation_max is not None and validation_max > AUDIT_VALIDATION_MAX_LIMIT_DEG:
        issues.append(f'独立验证最大误差 {validation_max:.2f}° 超过 {AUDIT_VALIDATION_MAX_LIMIT_DEG:.1f}°')

    if not validation_residuals:
        level = 'candidate'
    elif (len(validation) >= AUDIT_MIN_VALIDATION_POINTS and not issues):
        level = 'validated'
    else:
        level = 'needs_review'
    return dict(level=level, model_kind=model['kind'], calibration_count=len(calibration),
                validation_count=len(validation), coverage=coverage,
                validation_coverage=validation_coverage,
                fit_rms_deg=fit_rms, fit_max_deg=fit_max,
                validation_rms_deg=validation_rms, validation_max_deg=validation_max,
                validation_p95_deg=validation_p95, issues=issues)


def _parameters(cal):
    saz, sel = _sign(cal.get('az_sign')), _sign(cal.get('el_sign'))
    model = valid_model(cal.get('pointing_model'), saz, sel)
    if model is not None:
        return np.asarray(model['rotation']), model['tilt_zero_deg'], saz, sel
    if cal.get('pan_c') is None:
        return None
    # Legacy single-anchor model, expressed as a rotation and a tilt zero.
    yaw = math.radians(cal['az_c'] - saz * cal['pan_c'])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                         [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return rotation, cal['el_c'] - sel * cal['tilt_c'], saz, sel


def forward(cal, pan, tilt):
    if valid_model(cal.get('pointing_model'), cal.get('az_sign', 1), cal.get('el_sign', 1)) is None:
        if cal.get('pan_c') is None:
            return None
        wrap = lambda x: (x + 180) % 360 - 180
        az = (cal['az_c'] + _sign(cal.get('az_sign')) * wrap(pan - cal['pan_c'])) % 360
        el = cal['el_c'] + _sign(cal.get('el_sign')) * wrap(tilt - cal['tilt_c'])
        if el > 90:
            return (az + 180) % 360, 180 - el
        if el < -90:
            return (az + 180) % 360, -180 - el
        return az, el
    params = _parameters(cal)
    if params is None:
        return None
    rotation, zero, saz, sel = params
    # Vector conversion folds an over-zenith elevation into canonical Az/El.
    return _angles(rotation @ _vector(saz * pan, sel * tilt + zero))


def inverse(cal, az, el, reference=None, tilt_limits=None, pan_limits=None, pan_distance=None):
    """Select an equivalent encoder branch, preferring short reachable motion.

    Without limits/reference, return the ordinary branch for legacy callers.
    With limits, reject unreachable directions instead of clipping the target.
    ``pan_limits`` is an optional predicate taking the candidate pan value.
    """
    if not all(math.isfinite(v) for v in (az, el)) or not -90 <= el <= 90:
        raise ValueError('Az/El 必须为有限数，天空仰角范围为 -90~90°')
    params = _parameters(cal)
    if params is None:
        return None
    rotation, zero, saz, sel = params
    local = rotation.T @ _vector(az, el)
    a, e = _angles(local)
    if math.hypot(local[0], local[1]) < 1e-10 and reference is not None:
        a = saz * reference[0]
    candidates = [((saz * aa) % 360, (sel * (ee - zero)) % 360)
                  for aa, ee in ((a, e), (a + 180, 180 - e))]
    # Avoid tiny negative roundoff turning a genuine zero into 360 degrees.
    candidates = [(0.0 if min(p, 360-p) < 1e-9 else p,
                   0.0 if min(t, 360-t) < 1e-9 else t) for p, t in candidates]
    if tilt_limits is not None:
        lo, hi = tilt_limits
        candidates = [(p, t) for p, t in candidates if lo - 1e-7 <= t <= hi + 1e-7]
    if pan_limits is not None:
        candidates = [(p, t) for p, t in candidates if pan_limits(p)]
    if not candidates:
        raise ValueError('目标在当前标定和机械行程下不可达；请核对零点、轴方向及行程范围')
    if reference is None:
        return candidates[0]
    def distance(pair):
        dp = (pair[0] - reference[0] + 180) % 360 - 180 if pan_distance is None else pan_distance(pair[0])
        dt = (pair[1] - reference[1] + 180) % 360 - 180
        return dp * dp + dt * dt
    return min(candidates, key=distance)


def fit(samples, az_sign=1, el_sign=1):
    """Least squares on unit vectors, with geometry and residual gates.

    For each elevation zero, SVD solves the proper rotation (Wahba's
    problem). A periodic coarse search plus scalar refinement finds the
    remaining zero. No SciPy dependency or hardware access is needed.
    """
    points = clean_samples(samples)
    if len(points) != len(samples) or len(points) < MIN_POINTS:
        raise ValueError(f'至少需要 {MIN_POINTS} 个有效、实际对准的校准点')
    # One constant-tilt ring can have two exact but physically different
    # solutions (above/below the mount pole). A local Jacobian rank test
    # does not detect that global ambiguity. Require useful tilt diversity.
    tilt0 = points[0]['tilt']
    tilt_spread = np.ptp([(p['tilt'] - tilt0 + 180) % 360 - 180 for p in points])
    if tilt_spread < 10:
        raise ValueError('校准点俯仰分布不足：编码器 tilt 跨度至少 10°，请增加不同仰角的实际对准点')
    saz, sel = _sign(az_sign), _sign(el_sign)
    pan = np.radians([saz * p['pan'] for p in points])
    tilt = np.radians([sel * p['tilt'] for p in points])
    sky = np.array([_vector(p['az'], p['el']) for p in points])

    def solve(zero):
        el = tilt + math.radians(zero)
        mount = np.column_stack((np.cos(el) * np.cos(pan), np.cos(el) * np.sin(pan), np.sin(el)))
        u, _, vt = np.linalg.svd(mount.T @ sky)
        proper = np.diag([1, 1, np.linalg.det(vt.T @ u.T)])
        rotation = vt.T @ proper @ u.T
        predicted = mount @ rotation.T
        return float(np.sum((predicted - sky) ** 2)), rotation, predicted

    def refine(center):
        lo, hi = center - 5, center + 5
        ratio = (math.sqrt(5) - 1) / 2
        left, right = hi - ratio * (hi-lo), lo + ratio * (hi-lo)
        for _ in range(48):
            if solve(left)[0] < solve(right)[0]:
                hi, right = right, left
                left = hi - ratio * (hi-lo)
            else:
                lo, left = left, right
                right = lo + ratio * (hi-lo)
        z = (lo + hi) / 2
        score, rotation, predicted = solve(z)
        return score, z, rotation, predicted

    grid = np.arange(-180, 180, 5.0)
    costs = [solve(z)[0] for z in grid]
    # Retain every periodic local minimum. A local rank test alone can
    # certify either of two exact, contradictory pointing transforms.
    solutions = [refine(float(z)) for i, z in enumerate(grid)
                 if costs[i] <= costs[(i-1) % len(grid)] and costs[i] <= costs[(i+1) % len(grid)]]
    best_cost, zero, rotation, predicted = min(solutions, key=lambda s: s[0])
    rms_chord = math.degrees(math.sqrt(best_cost / len(points)))
    probes = [(p, t) for p in (0,90,180,270) for t in (10,40,70)]
    best_probe = np.array([rotation @ _vector(saz*p, sel*t+zero) for p,t in probes])
    for cost, other_zero, other_rotation, _ in solutions:
        if math.degrees(math.sqrt(cost / len(points))) > rms_chord + .05:
            continue
        other_probe = np.array([other_rotation @ _vector(saz*p, sel*t+other_zero) for p,t in probes])
        difference = np.degrees(np.arctan2(np.linalg.norm(np.cross(best_probe,other_probe),axis=1),
                                          np.sum(best_probe*other_probe,axis=1)))
        if max(difference) > 1:
            raise ValueError('校准点分布存在全局二义性，无法确定唯一模型：请增加其他方位和仰角的实际对准点')
    # Four independent parameter directions must be measurable. Clustered
    # points / a single pan meridian cannot identify tilt zero separately.
    el = tilt + math.radians(zero)
    d_zero = np.column_stack((-np.sin(el)*np.cos(pan), -np.sin(el)*np.sin(pan), np.cos(el))) @ rotation.T
    jac = np.column_stack([np.cross(axis, predicted).ravel() for axis in np.eye(3)] + [d_zero.ravel()])
    singular = np.linalg.svd(jac, compute_uv=False)
    if singular[-1] < .01 * singular[0]:
        raise ValueError('校准点分布不足：请增加不同方位、不同仰角的目标，勿集中在同一方向')
    residuals = np.degrees(np.arctan2(np.linalg.norm(np.cross(predicted, sky), axis=1),
                                     np.sum(predicted * sky, axis=1)))
    rms, maximum = float(np.sqrt(np.mean(residuals ** 2))), float(max(residuals))
    if rms > 3 or maximum > 5:
        worst = int(np.argmax(residuals)) + 1
        raise ValueError(f'拟合残差过大：RMS {rms:.2f}°，第 {worst} 点误差 {maximum:.2f}°；请核对实际对准及轴方向')
    return dict(kind=MODEL_KIND, rotation=rotation.tolist(), tilt_zero_deg=zero,
                az_sign=saz, el_sign=sel, n_points=len(points), rms_deg=rms, max_deg=maximum)
