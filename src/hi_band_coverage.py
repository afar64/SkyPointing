"""Coverage of RF windows using measured tuner and sample-rate metadata."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class BandCoverage:
    requested_hz: tuple[float, float]
    usable_hz: tuple[tuple[float, float], ...]
    missing_hz: tuple[tuple[float, float], ...]

    @property
    def complete(self):
        return not self.missing_hz


def inspect_coverage(window_hz, radios, *, usable_fraction=0.9, dc_half_width_hz=20_000.):
    """Intersect conservatively cropped passbands, excluding each tuner LO.

    The usable fraction is a planning margin, not a passband calibration.
    A second tuning may fill the first tuning's excluded LO region.
    """
    left, right = map(float, window_hz)
    if (not all(map(isfinite, (left, right, usable_fraction, dc_half_width_hz)))
            or not 0 < left < right or not 0 < usable_fraction <= 1 or dc_half_width_hz < 0):
        raise ValueError('Invalid RF window or passband margins')
    intervals = []
    for radio in radios:
        lo, fs, bw = (float(radio[key]) for key in ('center_hz', 'sample_rate_hz', 'bandwidth_hz'))
        if not all(isfinite(value) and value > 0 for value in (lo, fs, bw)):
            raise ValueError('Invalid board LO, sample rate, or bandwidth readback')
        half = min(fs, bw) * usable_fraction / 2
        for low, high in ((lo-half, lo-dc_half_width_hz), (lo+dc_half_width_hz, lo+half)):
            low, high = max(left, low), min(right, high)
            if low < high:
                intervals.append((low, high))

    merged = []
    for low, high in sorted(intervals):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    missing = []
    cursor = left
    for low, high in merged:
        if cursor < low:
            missing.append((cursor, low))
        cursor = high
    if cursor < right:
        missing.append((cursor, right))
    return BandCoverage((left, right), tuple(merged), tuple(missing))
