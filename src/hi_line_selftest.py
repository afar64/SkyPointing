"""Deterministic spectra for testing, with an explicit synthetic data label."""
from __future__ import annotations

import numpy as np

from hi_line_validation import OFF, ON
from integration import HI_REST_FREQ_MHZ
from spectral_archive import SpectralArchive


def make_archive(root, *, seed, seconds_offset=0, tuning_mhz=1420.05, line_peak=0.05,
                 peak_mhz=1420.485752, reference_line=0, inconsistent=False,
                 dropout=False, include_motion=False, narrow_peak=False):
    n = 2048
    fs = 2_048_000
    frequency = tuning_mhz + (np.arange(n) - n/2) * fs / n / 1e6
    profile = np.exp(-4 * np.log(2) * ((frequency - peak_mhz)/.060)**2)
    if narrow_peak:
        profile.fill(0)
        profile[np.argmin(np.abs(frequency - peak_mhz))] = 1
    bandshape = 1 + .09*np.cos(4.3*(frequency - HI_REST_FREQ_MHZ)) + .018*(frequency - HI_REST_FREQ_MHZ)
    rng = np.random.default_rng(seed)
    config = dict(center_frequency_hz=tuning_mhz*1e6, sample_rate_hz=fs, nfft=n,
                  source_mode='SIMULATED spectra', gain_reduction_db=24, power_unit='dBFS/Hz',
                  fft_window='hann', agc=False, rfi_excision=True)
    context = dict(receiver_config=config, analysis_epoch=1, observation_provenance='SIMULATED')
    archive = SpectralArchive(root, 10, context)
    start = archive.created_monotonic + seconds_offset
    labels = [OFF, OFF, ON, ON, ON, ON, OFF, OFF]
    if include_motion:
        labels.insert(2, 'Other')
        labels.insert(7, 'Other')
    try:
        for index, label in enumerate(labels, 1):
            # Occurrence time is separated from exposure to exercise reference interpolation.
            at = start + 9 * index
            line = line_peak if label == ON else reference_line if index > len(labels) - 2 else 0.
            shape = bandshape * (1 + .001 * index + line * profile)
            shape *= 1 + rng.normal(0, .0019, size=n)
            shape[n//2] *= 50  # narrow artifact that follows the tuning center
            shape[n//2+151] *= 1.08  # an occasional positive, marked local line
            clean = np.ones(shape.shape, dtype=bool)
            clean[n//2+151] = False
            if dropout and label == ON:
                clean[np.abs(frequency-HI_REST_FREQ_MHZ)<.28] = False
            pointing = dict(az_deg=70.1, el_deg=38., ra_deg=42. if label == ON else 12.,
                            dec_deg=62., target='SIMULATED')
            config_for_frame = dict(config, gain_reduction_db=18) if inconsistent and label == ON else config
            accepted = archive.add_frame(
                frequency, 10*np.log10(shape), 10, rfi_valid_mask=clean,
                receive_begin_monotonic=at, receive_end_monotonic=at+8,
                context=dict(context, receiver_config=config_for_frame, pointing=pointing),
                label=label, analysis_frame_id=index)
            if not accepted:
                raise RuntimeError(f"Synthetic spectrum {index} rejected: {archive.status['error']}")
    finally:
        archive.stop(wait=True)
    return archive.manifest_path
