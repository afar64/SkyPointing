"""Fixed, survey-derived M31 template on the radio LSRK axis."""
import json

import numpy as np

from his2_lab_comparison import fit_fixed_template, fit_joint_template
from pointing_model import separation


def load_m31_template(path):
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
    if metadata.get('input') != 'public_hi4pi_predictions_not_new_sky_capture':
        raise ValueError('Expected the HI4PI M31 beam forecast and its geometry sidecar')
    data = np.genfromtxt(path, delimiter=',', names=True)
    velocity, profile = data['lsrk_km_s'], data['diff18_k']
    low, high = metadata['signal_window_lsrk_km_s']
    selected = (velocity >= low) & (velocity <= high)
    if (velocity.ndim != 1 or not np.isfinite(velocity).all() or not np.all(np.diff(velocity) > 0)
            or selected.sum() < 16 or not np.isfinite(profile[selected]).all()
            or np.max(profile[selected]) <= 0):
        raise ValueError('Invalid or incomplete M31 template within the documented velocity interval')
    return velocity, profile, metadata


def evaluate_m31_template(template, bands):
    """Return signed ON and OFF fits, excluding samples outside the model's stated window."""
    velocity, profile, metadata = template
    low, high = metadata['signal_window_lsrk_km_s']
    target, references, per_lo = [], [], []
    for f, ratio, off_control, axis, observations in bands:
        errors = [separation(*metadata['geometry'][name]['icrs_deg'], obs.ra_deg, obs.dec_deg)
                  for name, obs in zip(('OFF', 'M31', 'OFF'), observations, strict=True)]
        if max(errors) > 2.5:
            raise ValueError('Recorded ON or OFF direction differs from the M31 forecast by more than 2.5 degrees')
        model = np.interp(axis, velocity, profile, left=np.nan, right=np.nan)
        model[(axis < low) | (axis > high)] = np.nan
        target.append((f, ratio, model))
        references.append((f, off_control, model))
        per_lo.append(dict(on_off=fit_fixed_template(*target[-1]), off_off=fit_fixed_template(*references[-1]),
                           pointing_separation_deg=errors))
    joint = dict(on_off=fit_joint_template(target), off_off=fit_joint_template(references))
    return dict(per_lo=per_lo, joint=joint, assumed_beam_deg=18, fit_window_lsrk_km_s=[low, high],
                shape_diagnostic_only=True, template_forecast_is_assumed=True)
