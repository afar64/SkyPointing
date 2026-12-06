"""Non-coherent integration, background reference and baseline fitting.

Processing order (see CONTEXT.md): raw FFT -> non-coherent integration ->
background-reference subtraction -> polynomial baseline -> residual.
"""

from __future__ import annotations

import time
import warnings
from collections import deque

import numpy as np

INTEGRATION_DISPLAY_POINTS = 4096
BASELINE_FIT_POINTS = 8192
MAX_INTEGRATION_MINUTES = 1440.0
MANUAL_AVERAGE_METHOD = '累计平均／手动停止'
MAX_BASELINE_DEGREE = 20
BASELINE_METHOD_ARPLS = "arPLS"
BASELINE_METHOD_POLYNOMIAL = "稳健多项式"
BASELINE_ARPLS_MAX_POINTS = 8192
BASELINE_ARPLS_SMOOTHNESS = 1.0e6
BASELINE_ARPLS_MAX_ITERATIONS = 30
RADIOMETER_BUCKET_S = 0.5        # one total-power sample per 0.5 s bucket
RADIOMETER_MAX_SAMPLES = 172800   # 0.5 s buckets -> 24 h retention
HI_REST_FREQ_MHZ = 1420.405752
RFI_DEFAULT_THRESHOLD_DB = 12.0
RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB = 10.5
HANN_BIN_POWER_CORRELATION = (1.0, 4.0 / 9.0, 1.0 / 36.0)
HANN_VARIANCE_INFLATION_FACTOR = 35.0 / 18.0


def rfi_single_frame_chi2_bias(threshold_db: float) -> tuple[float, float]:
    """Return analytical (clip_probability, fractional_power_bias) for chi2_2 noise.

    A single-frame complex FFT periodogram bin follows an exponential (chi2_2)
    distribution whose median is ln(2) * mean (-1.592 dB below the mean).
    Flagging bins above ``median + threshold_db`` therefore cuts off the upper
    tail above ``c = ln(2) * 10^(threshold_db / 10)`` times the mean:
      - false-clip probability:  p_clip = exp(-c)
      - fractional negative bias when clipped bins are dropped or floor-filled:
        (1 + c) * exp(-c)  (for replacing by 0; replacing by median gives
        (1 + c - ln(2)) * exp(-c)).
    """
    th = float(threshold_db)
    if not np.isfinite(th) or th <= 0.0:
        return 1.0, 1.0
    c = float(np.log(2.0) * (10.0 ** (th / 10.0)))
    if c > 700.0:
        return 0.0, 0.0
    p_clip = float(np.exp(-c))
    # Bias relative to true mean when flagged bins are replaced by the median floor.
    frac_bias = float((1.0 + c - np.log(2.0)) * p_clip)
    return p_clip, frac_bias


def rfi_threshold_warning(threshold_db: float) -> str | None:
    """Warn when a single-frame RFI threshold is low enough to clip chi2_2 noise."""
    th = float(threshold_db)
    if not np.isfinite(th) or th <= 0.0:
        return None
    if th >= RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB:
        return None
    p_clip, frac_bias = rfi_single_frame_chi2_bias(th)
    return (
        f"单帧 RFI 门限 {th:g} dB 过低，将误切约 {p_clip * 100.0:.2f}% 纯热噪声尖峰"
        f"（静默替换偏置约 -{frac_bias * 100.0:.1f}%），建议 >= {RFI_DEFAULT_THRESHOLD_DB:g} dB"
    )


def parse_integration_minutes(value: str | float) -> float:
    """Validate a user-entered duration in minutes and return seconds."""
    minutes = float(str(value).strip())
    if not np.isfinite(minutes) or minutes <= 0.0 or minutes > MAX_INTEGRATION_MINUTES:
        raise ValueError("integration duration must be between 0 and 1440 minutes")
    return minutes * 60.0


def parse_background_ratio(value: str | float) -> float:
    """Validate the reference scale percentage without silently replacing it."""
    percent = float(str(value).strip())
    if not np.isfinite(percent) or not 0 < percent <= 200:
        raise ValueError('参考缩放必须大于 0 且不超过 200%。')
    return percent / 100.0


def normalize_baseline_degree(value: str | int) -> int:
    """Parse a polynomial degree and clamp it to the supported UI range."""
    try:
        degree = int(str(value).strip())
    except (TypeError, ValueError):
        degree = 3
    return max(0, min(degree, MAX_BASELINE_DEGREE))


def normalize_baseline_method(value: str) -> str:
    """Return one of the supported baseline estimators."""
    return (
        BASELINE_METHOD_POLYNOMIAL
        if str(value).strip() == BASELINE_METHOD_POLYNOMIAL
        else BASELINE_METHOD_ARPLS
    )


def integration_start_status(receiver_running: bool, duration_minutes: float) -> str:
    """Describe the immediate state after starting a real-time integration."""
    duration = f"{float(duration_minutes):g}"
    if receiver_running:
        return f"非相干积分：等待 FFT 数据（0.0 / {duration} 分钟）"
    return f"非相干积分：等待 RTL 接收启动（0.0 / {duration} 分钟）"


class NoncoherentIntegrator:
    """Accumulate FFT power spectra in the linear domain over a time window."""

    manual_stop = False

    def __init__(self, duration_seconds: float = 60.0, *, manual_stop: bool = False) -> None:
        self.manual_stop = bool(manual_stop)
        self.duration_seconds = 60.0
        self.reset(duration_seconds)

    def reset(self, duration_seconds: float | None = None) -> None:
        if duration_seconds is not None:
            duration = float(duration_seconds)
            if not np.isfinite(duration) or duration <= 0.0:
                raise ValueError("integration duration must be positive")
            self.duration_seconds = duration
        self.power_sum: np.ndarray | None = None
        self.valid_frame_counts: np.ndarray | None = None
        self.valid_exposure_seconds: np.ndarray | None = None
        self.masked_bin_events = 0
        self.frame_count = 0
        self.elapsed_seconds = 0.0
        self.paused = False
        self.finished = False

    @property
    def active(self) -> bool:
        return self.frame_count > 0 and not self.paused and not self.finished

    def add(
        self,
        power_db: np.ndarray,
        frame_seconds: float,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> bool:
        if self.paused or self.finished:
            return False
        duration = float(frame_seconds)
        if not np.isfinite(duration) or duration <= 0.0:
            return False
        accepted_duration = duration
        if not self.manual_stop:
            remaining = self.duration_seconds - self.elapsed_seconds
            if remaining <= 0.0:
                self.finished = True
                return False
            # Keep a straddling final FFT, but only count the exposure that
            # belongs to this run in both the sum and the reported duration.
            accepted_duration = min(duration, remaining)
        values = np.asarray(power_db, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            return False
        mask: np.ndarray | None = None
        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != values.shape:
                return False
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            linear = np.power(10.0, values / 10.0)
        if mask is None:
            linear = np.nan_to_num(linear, nan=0.0, posinf=np.finfo(np.float64).max, neginf=0.0)
        if self.power_sum is not None and self.power_sum.shape != linear.shape:
            self.reset()
        if self.power_sum is None:
            self.power_sum = np.zeros_like(linear)
            self.valid_frame_counts = np.zeros(linear.size, dtype=np.int64)
            self.valid_exposure_seconds = np.zeros(linear.size, dtype=np.float64)
        if mask is None:
            self.power_sum += linear * accepted_duration
            self.valid_frame_counts += 1
            self.valid_exposure_seconds += accepted_duration
        else:
            effective = mask & np.isfinite(linear) & (linear >= 0.0)
            self.power_sum[effective] += linear[effective] * accepted_duration
            self.valid_frame_counts[effective] += 1
            self.valid_exposure_seconds[effective] += accepted_duration
            self.masked_bin_events += int(np.count_nonzero(~effective))
        self.frame_count += 1
        self.elapsed_seconds += accepted_duration
        if not self.manual_stop and self.elapsed_seconds >= self.duration_seconds:
            self.finished = True
        return True

    def stop(self) -> None:
        """Freeze the current result; only reset starts another accumulation."""
        self.finished = True
        self.paused = False

    def toggle_pause(self) -> bool:
        if self.frame_count == 0 or self.finished:
            return False
        self.paused = not self.paused
        return True

    def channel_exposure_fraction(self) -> np.ndarray | None:
        """Return per-channel effective exposure fraction W_eff[f] in [0, 1]."""
        valid_exposure = getattr(self, "valid_exposure_seconds", None)
        if valid_exposure is None or self.frame_count == 0 or self.elapsed_seconds <= 0.0:
            return None
        return np.clip(valid_exposure / float(self.elapsed_seconds), 0.0, 1.0)

    def exposure_ledger_summary(
        self,
        frequency_mhz: np.ndarray | None = None,
        window_mhz: tuple[float, float] | None = None,
        *,
        min_window_coverage: float = 1.0,
    ) -> dict | None:
        """Summarize per-channel effective exposure and partial/reject coverage flags."""
        weff = self.channel_exposure_fraction()
        if weff is None:
            return None
        summary: dict = {
            "min_exposure_fraction": float(np.min(weff)),
            "mean_exposure_fraction": float(np.mean(weff)),
            "zero_exposure_bins": int(np.count_nonzero(weff <= 0.0)),
            "total_bins": int(weff.size),
            "masked_bin_events": int(getattr(self, "masked_bin_events", 0)),
        }
        if frequency_mhz is not None and window_mhz is not None:
            freq = np.asarray(frequency_mhz, dtype=np.float64)
            if freq.ndim == 1 and freq.size == weff.size:
                lo, hi = sorted((float(window_mhz[0]), float(window_mhz[1])))
                in_win = (freq >= lo) & (freq <= hi)
                win_bins = int(np.count_nonzero(in_win))
                if win_bins > 0:
                    win_weff = weff[in_win]
                    covered = int(np.count_nonzero(win_weff > 0.0))
                    coverage = float(covered / win_bins)
                    summary.update(
                        {
                            "window_mhz": [lo, hi],
                            "window_bins": win_bins,
                            "window_covered_bins": covered,
                            "window_coverage": coverage,
                            "min_window_exposure_fraction": float(np.min(win_weff)),
                            "partial_or_reject": bool(
                                coverage < float(min_window_coverage) or np.any(win_weff <= 0.0)
                            ),
                        }
                    )
                    return summary
        summary["partial_or_reject"] = bool(summary["zero_exposure_bins"] > 0)
        return summary

    def average_db(self) -> np.ndarray | None:
        average = self.average_linear()
        if average is None:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            return (10.0 * np.log10(average)).astype(np.float32)

    def average_linear(self) -> np.ndarray | None:
        """Return the accumulated average power before dB conversion.

        Channels masked on every frame (zero valid exposure) remain NaN rather
        than being silently filled with zero or a synthetic noise floor.
        """
        if self.power_sum is None or self.frame_count == 0:
            return None
        output = np.full(self.power_sum.shape, np.nan, dtype=np.float64)
        exposure = self.valid_exposure_seconds
        if exposure is None:
            exposure = np.full(self.power_sum.shape, self.elapsed_seconds, dtype=np.float64)
        np.divide(self.power_sum, exposure, out=output, where=exposure > 0.0)
        return output


class IFAverageIntegrator(NoncoherentIntegrator):
    """Intermediate power averages followed by an exact rolling window of groups.

    This is an independent power-domain implementation of the IF Average workflow.
    A supplied factory keeps RSP1's intermediate accumulation in its C++ core.
    """

    MAX_HISTORY_BYTES = 128 * 1024 * 1024

    def __init__(self, intermediate_frames=32, dynamic_groups=32,
                 accumulator_factory=NoncoherentIntegrator, native_backend=False,
                 average_domain='power'):
        for value in (intermediate_frames, dynamic_groups):
            if int(value) != float(value) or not 1 <= int(value) <= 50000:
                raise ValueError('平均次数必须是 1 到 50000 的整数')
        self.intermediate_frames = int(intermediate_frames)
        self.dynamic_groups = int(dynamic_groups)
        self.native_backend = bool(native_backend)
        if average_domain not in ('power','rms_amplitude'):
            raise ValueError('unsupported averaging domain')
        self.average_domain = average_domain
        self.power_unit = 'dBFS/Hz' if native_backend else 'dBFS-bin'
        self._factory = accumulator_factory
        self._partial = None
        self.duration_seconds = 60.0
        self.reset()

    def validate_size(self, nfft):
        if int(nfft) * self.dynamic_groups * 8 > self.MAX_HISTORY_BYTES:
            maximum = max(1, self.MAX_HISTORY_BYTES // (int(nfft)*8))
            raise ValueError(f'动态平均内存超过 128 MiB；当前 FFT 最多 {maximum} 组')

    def close(self):
        if self._partial is not None and hasattr(self._partial, 'close'):
            self._partial.close()

    def reset(self, duration_seconds=None):
        if duration_seconds is not None:
            duration = float(duration_seconds)
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError('integration duration must be positive')
            self.duration_seconds = duration
        self.close()
        self._partial = self._factory(1e100)
        self._history = deque()
        self._history_seconds = deque()
        self._rolling_sum = None
        self.frame_count = 0
        self.elapsed_seconds = 0.0
        self.window_seconds = 0.0
        self.completed_groups = 0
        self.paused = False
        self.finished = False

    @property
    def partial_frame_count(self):
        return self._partial.frame_count

    @property
    def window_frame_count(self):
        return len(self._history) * self.intermediate_frames

    @property
    def filled_groups(self):
        return len(self._history)

    @property
    def power_sum(self):
        return self._rolling_sum

    def add(self, power_db, frame_seconds):
        if self.paused:
            return False
        values = np.asarray(power_db, dtype=np.float64)
        seconds = float(frame_seconds)
        if values.ndim != 1 or not values.size or not np.isfinite(seconds) or seconds <= 0:
            return False
        if not np.all(np.isfinite(values)):
            return False
        self.validate_size(values.size)
        if self._rolling_sum is not None and values.shape != self._rolling_sum.shape:
            self.reset()
        partial = self._partial.power_sum
        if partial is not None and partial.shape != values.shape:
            self.reset()
        if not self._partial.add(values, seconds):
            return False
        self.frame_count += 1
        self.elapsed_seconds += seconds
        if self._partial.frame_count < self.intermediate_frames:
            return True
        group = self._partial.average_linear().copy()
        if self.average_domain == 'rms_amplitude':
            np.sqrt(np.maximum(group,0.),out=group)
        group_seconds = self._partial.elapsed_seconds
        if self._rolling_sum is None:
            self._rolling_sum = np.zeros_like(group)
        if len(self._history) == self.dynamic_groups:
            self._rolling_sum -= self._history.popleft()
            self.window_seconds -= self._history_seconds.popleft()
        self._rolling_sum += group
        self._history.append(group)
        self._history_seconds.append(group_seconds)
        self.window_seconds += group_seconds
        self.completed_groups += 1
        self._partial.reset(1e100)
        return True

    def average_linear(self):
        if not self._history:
            return None
        mean = np.maximum(self._rolling_sum / len(self._history), 0.0)
        return np.square(mean) if self.average_domain == 'rms_amplitude' else mean

    def average_db(self):
        values = self.average_linear()
        return None if values is None else (10*np.log10(np.maximum(values, 1e-300))).astype(np.float32)

    def averaging_metadata(self):
        is_rms = self.average_domain == 'rms_amplitude'
        return dict(mode='if_average', domain='rms_amplitude' if is_rms else 'linear_power',
                    intermediate_frames=self.intermediate_frames,
                    dynamic_groups=self.dynamic_groups,
                    target_fft_frames=self.intermediate_frames*self.dynamic_groups,
                    filled_groups=self.filled_groups, partial_frame_count=self.partial_frame_count,
                    window_frame_count=self.window_frame_count, window_seconds=self.window_seconds,
                    completed_groups=self.completed_groups, continuous=True,
                    rayleigh_amplitude_bias_note=(
                        'rms_amplitude compatibility domain introduces ~-2.6% (-0.116 dB) '
                        'Rayleigh amplitude bias on stochastic noise when intermediate_frames is small; '
                        'prefer linear_power accumulation for quantitative line-area integration'
                        if is_rms else None
                    ))


class TotalPowerRecorder:
    """Band-integrated power versus time: a total-power radiometer.

    Frames arrive at FFT rate; the mean linear power inside the selected
    band is averaged into ``RADIOMETER_BUCKET_S`` buckets, so an hours-long
    recording stays a few thousand points.  Recording is independent of the
    integration window and of background capture: it keeps sampling whatever
    else the analysis chain is doing.  This is the classic on/off tool from
    the small-radio-telescope tradition (MIT Haystack SRT lineage).
    """

    def __init__(self, max_samples: int = RADIOMETER_MAX_SAMPLES) -> None:
        self.max_samples = int(max_samples)
        self.band_mhz: tuple[float, float] | None = None
        self.recording = False
        self.frame_count = 0
        self.elapsed = 0.0
        self.samples_t: list[float] = []
        self.samples_db: list[float] = []
        self.segment_label = "on"          # label of the span being recorded
        self.segments: list[dict] = []     # closed spans: start/end/label
        self._seg_start = 0.0
        self._bin_slice: slice | None = None
        self._freq_size = 0
        self._bucket_sum = 0.0
        self._bucket_n = 0
        self._bucket_end = RADIOMETER_BUCKET_S

    def reset(self) -> None:
        self.samples_t.clear()
        self.samples_db.clear()
        self.elapsed = 0.0
        self.frame_count = 0
        self.segments.clear()
        self.segment_label = "on"
        self._seg_start = 0.0
        self._bucket_sum = 0.0
        self._bucket_n = 0
        self._bucket_end = RADIOMETER_BUCKET_S

    def start(self, f1: float, f2: float) -> None:
        self.reset()
        self.band_mhz = tuple(sorted((float(f1), float(f2))))
        self._bin_slice = None
        self.recording = True

    def stop(self) -> None:
        if self.recording and self.elapsed > self._seg_start:
            self.segments.append({"start": self._seg_start, "end": self.elapsed,
                                  "label": self.segment_label})
        self._seg_start = self.elapsed
        self.recording = False

    def set_segment(self, label: str) -> None:
        """Label the ongoing span ON or OFF, closing the previous one.

        This is the position-switched (on/off) observation pattern: point
        at the target, mark ON; point away, mark OFF; the difference of the
        two span means is the antenna temperature contribution.
        """
        label = "off" if str(label).lower() == "off" else "on"
        if label == self.segment_label:
            return
        if self.recording and self.elapsed > self._seg_start:
            self.segments.append({"start": self._seg_start, "end": self.elapsed,
                                  "label": self.segment_label})
        self._seg_start = self.elapsed
        self.segment_label = label

    def on_off_stats(self) -> tuple[float, float, float] | None:
        """Arithmetic-mean POWER over ON spans vs OFF spans, and their
        difference expressed in dB.

        The bucket samples are dB values; the means are computed in the
        LINEAR domain (10^(dB/10) averaged, then back to dB) so the result
        is an arithmetic mean power, and the difference is the linear
        power ratio ON/OFF in dB — not a difference of dB means (which
        would be a geometric-mean ratio and biased low by per-bucket
        noise).  It is a relative indicator, not antenna temperature."""
        on_vals: list[float] = []
        off_vals: list[float] = []
        for t, db in zip(self.samples_t, self.samples_db):
            label = None
            for seg in self.segments:
                if seg["start"] <= t <= seg["end"]:
                    label = seg["label"]
                    break
            if self.recording and label is None and self.elapsed > self._seg_start \
                    and t >= self._seg_start:
                label = self.segment_label
            if label == "on":
                on_vals.append(db)
            elif label == "off":
                off_vals.append(db)
        if not on_vals or not off_vals:
            return None
        tiny = np.finfo(np.float64).tiny
        on_lin = float(np.mean([10.0 ** (v / 10.0) for v in on_vals]))
        off_lin = float(np.mean([10.0 ** (v / 10.0) for v in off_vals]))
        on_mean = float(10.0 * np.log10(max(on_lin, tiny)))
        off_mean = float(10.0 * np.log10(max(off_lin, tiny)))
        return on_mean, off_mean, on_mean - off_mean

    def set_band(self, f1: float, f2: float) -> None:
        band = tuple(sorted((float(f1), float(f2))))
        if band != self.band_mhz:
            self.band_mhz = band
            self._bin_slice = None

    def _resolve_slice(self, freq: np.ndarray) -> bool:
        if self.band_mhz is None:
            return False
        lo = int(np.searchsorted(freq, self.band_mhz[0], side="left"))
        hi = int(np.searchsorted(freq, self.band_mhz[1], side="right"))
        if hi - lo < 2:
            return False
        self._bin_slice = slice(lo, hi)
        self._freq_size = int(freq.size)
        return True

    def add(self, freq_mhz: np.ndarray, power_db: np.ndarray, frame_seconds: float) -> bool:
        if not self.recording:
            return False
        freq = np.asarray(freq_mhz, dtype=np.float64)
        values = np.asarray(power_db, dtype=np.float64)
        if freq.ndim != 1 or values.ndim != 1 or freq.size != values.size or freq.size < 2:
            return False
        if self._bin_slice is None or self._freq_size != freq.size:
            if not self._resolve_slice(freq):
                return False
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            linear = np.power(10.0, values[self._bin_slice] / 10.0)
            mean_linear = float(np.mean(linear))
        if not np.isfinite(mean_linear) or mean_linear <= 0.0:
            mean_linear = np.finfo(np.float64).tiny
        self.elapsed += float(frame_seconds)
        self._bucket_sum += mean_linear
        self._bucket_n += 1
        self.frame_count += 1
        tiny = np.finfo(np.float64).tiny
        while self.elapsed >= self._bucket_end:
            if self._bucket_n > 0:
                db = float(10.0 * np.log10(max(self._bucket_sum / self._bucket_n, tiny)))
                self.samples_t.append(round(self._bucket_end - RADIOMETER_BUCKET_S / 2.0, 3))
                self.samples_db.append(db)
            # Reset only on a bucket boundary: frames between boundaries
            # must keep accumulating into their bucket.
            self._bucket_sum = 0.0
            self._bucket_n = 0
            self._bucket_end += RADIOMETER_BUCKET_S
        if len(self.samples_t) > self.max_samples:
            drop = len(self.samples_t) - self.max_samples
            del self.samples_t[:drop]
            del self.samples_db[:drop]
        return True

    def series(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(self.samples_t, dtype=np.float64),
                np.asarray(self.samples_db, dtype=np.float64))

    def latest_db(self) -> float | None:
        return self.samples_db[-1] if self.samples_db else None


class BackgroundReference:
    """Average every valid background periodogram in linear power, weighted by exposure."""

    def __init__(self, duration_seconds: float = 60.0) -> None:
        self.duration_seconds = float(duration_seconds)
        self.reset(duration_seconds)

    def reset(self, duration_seconds: float | None = None) -> None:
        if duration_seconds is not None:
            duration = float(duration_seconds)
            if not np.isfinite(duration) or duration <= 0.0:
                raise ValueError("background duration must be positive")
            self.duration_seconds = duration
        self.power_sum: np.ndarray | None = None
        self.valid_exposure_seconds: np.ndarray | None = None
        self.reference_method = 'time_weighted_linear_mean'
        self.frequency_mhz: np.ndarray | None = None
        self.elapsed_seconds = 0.0
        self.frame_count = 0
        self.capturing = False
        self.finished = False
        self.config: dict[str, float | int | bool] | None = None
        self.protected_ranges: list[tuple[float, float]] = []
        self._reference_cache: np.ndarray | None = None
        if getattr(self,'_if_average',None) is not None:
            self._if_average.close()
        self._if_average = None

    def start(self, config: dict, protected_ranges: list[tuple[float, float]]) -> None:
        candidate = None
        if config.get('averaging_mode') == 'rms_amplitude':
            candidate = IFAverageIntegrator(config['intermediate_frames'],config['dynamic_groups'],
                                             average_domain='rms_amplitude')
            try:
                candidate.validate_size(config['nfft'])
            except Exception:
                candidate.close()
                raise
        self.reset(self.duration_seconds)
        self.config = dict(config)
        self.protected_ranges = list(protected_ranges)
        self._reference_cache = None
        self.capturing = True
        self._if_average = candidate
        if candidate is not None:
            self.reference_method = 'if_average_rms_amplitude'

    def add(
        self,
        frequency_mhz: np.ndarray,
        power_db: np.ndarray,
        frame_seconds: float,
        config: dict,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> bool:
        if not self.capturing or self.finished:
            return False
        duration = float(frame_seconds)
        if not np.isfinite(duration) or duration <= 0.0:
            return False
        frequency = np.asarray(frequency_mhz, dtype=np.float64)
        values = np.asarray(power_db, dtype=np.float64)
        if frequency.ndim != 1 or values.ndim != 1 or frequency.size != values.size or frequency.size == 0:
            return False
        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != values.shape:
                return False
        else:
            mask = None
        if self.config != config:
            self.capturing = False
            self.finished = False
            return False
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            linear = np.power(10.0, values / 10.0)
        if self.frequency_mhz is None:
            self.frequency_mhz = frequency.copy()
            self.power_sum = np.zeros(values.size,dtype=np.float64)
            self.valid_exposure_seconds = np.zeros(values.size,dtype=np.float64)
        if frequency.size != self.frequency_mhz.size or not np.allclose(
            frequency[[0, -1]], self.frequency_mhz[[0, -1]], rtol=0.0, atol=1e-9
        ):
            return False
        protected = np.zeros(self.frequency_mhz.size, dtype=bool)
        for low, high in self.protected_ranges:
            protected |= (self.frequency_mhz >= low) & (self.frequency_mhz <= high)
        valid = np.isfinite(linear) & (linear > 0.0) & ~protected
        if mask is not None:
            valid &= mask
        if np.count_nonzero(valid) < 2:
            return False
        # Two fixed-size arrays replace the sparse 64-single-frame median.
        # Each accepted FFT contributes; capture length does not grow memory.
        duration = min(duration, max(self.duration_seconds-self.elapsed_seconds,0.0))
        if self._if_average is not None:
            filled = linear.copy()
            filled[~valid] = np.interp(frequency[~valid],frequency[valid],linear[valid])
            self._if_average.add(10*np.log10(filled),duration)
        self.power_sum[valid] += linear[valid]*duration
        self.valid_exposure_seconds[valid] += duration
        self._reference_cache = None
        self.frame_count += 1
        self.elapsed_seconds += duration
        if self.elapsed_seconds >= self.duration_seconds - 1e-9:
            self.elapsed_seconds = self.duration_seconds
            self.capturing = False
            self.finished = self.reference_linear() is not None
        return True

    def stop(self) -> None:
        self.capturing = False
        self.finished = self.reference_linear() is not None

    def reference_linear(self) -> np.ndarray | None:
        if self._reference_cache is not None:
            return self._reference_cache
        if self._if_average is not None:
            values = self._if_average.average_linear()
            self._reference_cache = None if values is None else values.copy()
            return self._reference_cache
        if self.power_sum is None or self.frequency_mhz is None:
            return None
        reference = np.divide(self.power_sum,self.valid_exposure_seconds,
                              out=np.full_like(self.power_sum,np.nan),
                              where=self.valid_exposure_seconds>0.0)
        valid = np.isfinite(reference) & (reference > 0.0)
        if np.count_nonzero(valid) < 2:
            return None
        if not np.all(valid):
            reference[~valid] = np.interp(
                self.frequency_mhz[~valid], self.frequency_mhz[valid], reference[valid]
            )
        self._reference_cache = reference
        return self._reference_cache

    def to_json(self) -> dict:
        reference = self.reference_linear()
        if reference is None or self.frequency_mhz is None:
            raise ValueError("no valid background reference")
        return {
            "format_version": 1,
            "frequency_mhz": self.frequency_mhz.tolist(),
            "reference_power_linear": reference.tolist(),
            "reference_method": self.reference_method,
            "config": self.config or {},
            "protected_ranges_mhz": [list(item) for item in self.protected_ranges],
            "duration_seconds": self.duration_seconds,
            "elapsed_seconds": self.elapsed_seconds,
            "frame_count": self.frame_count,
            "calibration_scale": 1.0,
            "power_unit": (self.config or {}).get('power_unit', 'dBFS-bin'),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def load_json(self, payload: dict) -> None:
        if self._if_average is not None:
            self._if_average.close()
            self._if_average = None
        if int(payload.get("format_version", 0)) != 1:
            raise ValueError("不支持的背景文件版本")
        frequency = np.asarray(payload.get("frequency_mhz"), dtype=np.float64)
        reference = np.asarray(payload.get("reference_power_linear"), dtype=np.float64)
        if frequency.ndim != 1 or reference.ndim != 1 or frequency.size < 2 or frequency.size != reference.size:
            raise ValueError("背景频率轴或功率数组无效")
        if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(reference)) or np.any(reference <= 0.0):
            raise ValueError("背景文件包含非有限或非正功率")
        config = payload.get("config")
        if not isinstance(config, dict):
            raise ValueError("背景文件缺少配置元数据")
        self.frequency_mhz = frequency
        self.power_sum = None
        self.valid_exposure_seconds = None
        self.reference_method = str(payload.get('reference_method','legacy_reference_unknown'))
        self._reference_cache = reference.copy()
        self.config = config
        self.protected_ranges = [tuple(map(float, item)) for item in payload.get("protected_ranges_mhz", [])]
        self.duration_seconds = float(payload.get("duration_seconds", 60.0))
        self.elapsed_seconds = float(payload.get("elapsed_seconds", self.duration_seconds))
        self.frame_count = int(payload.get("frame_count", 1))
        self.capturing = False
        self.finished = True

    def corrected_db(
        self, frequency_mhz: np.ndarray, average_linear: np.ndarray, ratio: float
    ) -> tuple[np.ndarray, int] | None:
        """Bandpass-normalized spectrum: 10*log10(current / (ratio*reference)).

        A multiplicative ratio (i.e. a dB difference) is the standard HI
        pipeline form and what SDRSharp's IF Average effectively shows: the
        receiver's static band shape AND any steady carrier cancel exactly,
        leaving only changes against the background.  The earlier linear
        subtraction clamped a quarter of the bins to a floor whenever two
        noise realizations crossed, which rendered the display useless
        (measured jitter 8.77 dB vs 0.51 dB for the ratio).  ``below``
        counts bins that now sit below the scaled background.
        """
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError('背景参考缩放必须为正数；停用背景请取消“应用背景”')
        reference = self.reference_linear()
        if reference is None or self.frequency_mhz is None:
            return None
        frequency = np.asarray(frequency_mhz, dtype=np.float64)
        current = np.asarray(average_linear, dtype=np.float64)
        if frequency.ndim != 1 or current.ndim != 1 or frequency.size != current.size:
            return None
        ref_full = np.interp(frequency, self.frequency_mhz, reference, left=reference[0], right=reference[-1])
        scaled = ref_full * max(float(ratio), 1e-6)
        tiny = np.finfo(np.float64).tiny
        with np.errstate(divide="ignore", invalid="ignore"):
            corrected_db = 10.0 * np.log10(np.maximum(current, tiny) / np.maximum(scaled, tiny))
        corrected_db[~np.isfinite(current)] = np.nan
        below = int(np.count_nonzero(corrected_db[np.isfinite(corrected_db)] < 0.0))
        return corrected_db.astype(np.float32), below


def nearest_curve_point(
    x_values: np.ndarray, y_values: np.ndarray, x_value: float
) -> tuple[float, float] | None:
    """Return the finite curve point nearest to a requested x coordinate."""
    x = np.asarray(x_values)
    y = np.asarray(y_values)
    if x.ndim != 1 or y.ndim != 1 or x.size == 0 or x.size != y.size:
        return None
    valid = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid) or not np.isfinite(x_value):
        return None
    indices = np.flatnonzero(valid)
    nearest = indices[int(np.argmin(np.abs(x[indices] - float(x_value))))]
    return float(x[nearest]), float(y[nearest])


def _protected_frequency_mask(
    frequency_mhz: np.ndarray,
    protected_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None,
) -> np.ndarray:
    """Build a mask for ranges excluded from a baseline fit."""
    frequency = np.asarray(frequency_mhz, dtype=np.float64)
    protected = np.zeros(frequency.shape, dtype=bool)
    for item in protected_ranges or ():
        try:
            low, high = sorted((float(item[0]), float(item[1])))
        except (TypeError, ValueError, IndexError):
            continue
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            continue
        protected |= (frequency >= low) & (frequency <= high)
    return protected


def merge_frequency_ranges(
    ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None,
) -> tuple[tuple[float, float], ...]:
    """Normalize and merge overlapping frequency ranges."""
    normalized: list[tuple[float, float]] = []
    for item in ranges or ():
        try:
            low, high = sorted((float(item[0]), float(item[1])))
        except (TypeError, ValueError, IndexError):
            continue
        if np.isfinite(low) and np.isfinite(high) and high > low:
            normalized.append((low, high))
    if not normalized:
        return ()
    normalized.sort()
    merged = [normalized[0]]
    for low, high in normalized[1:]:
        previous_low, previous_high = merged[-1]
        if low <= previous_high:
            merged[-1] = (previous_low, max(previous_high, high))
        else:
            merged.append((low, high))
    return tuple(merged)


def fit_polynomial_baseline(
    frequency_mhz: np.ndarray,
    power_db: np.ndarray,
    degree: int,
    protected_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray | None:
    """Fit a polynomial baseline and evaluate it at every frequency bin.

    Invalid samples are excluded from the fit.  The degree is clamped to the
    number of valid points minus one so short or partially invalid spectra do
    not raise from ``numpy.polyfit``.
    """
    x = np.asarray(frequency_mhz, dtype=np.float64)
    y = np.asarray(power_db, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size == 0 or x.size != y.size:
        return None
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 2:
        return None
    requested = max(int(degree), 0)
    actual_degree = min(requested, int(np.count_nonzero(valid)) - 1)
    # Normalize frequency before fitting to improve conditioning at MHz-scale
    # absolute values (for example 99.000000 MHz).
    center = float(np.mean(x[valid]))
    scale = float(np.ptp(x[valid]))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    normalized_x = (x - center) / scale
    protected = _protected_frequency_mask(x, protected_ranges)
    unprotected_valid = valid & ~protected
    # A protection range that consumes almost the entire band cannot define a
    # polynomial.  Retain the safe legacy behavior in that case.
    fit_mask = (
        unprotected_valid
        if np.count_nonzero(unprotected_valid) >= actual_degree + 1
        else valid.copy()
    )
    if x.size > 64:
        edge_count = max(1, int(round(x.size * 0.01)))
        fit_mask[:edge_count] = False
        fit_mask[-edge_count:] = False
        center_index = int(np.argmin(np.abs(x - center)))
        dc_radius = min(8, max(1, x.size // 4096))
        dc_start = max(0, center_index - dc_radius)
        dc_stop = min(x.size, center_index + dc_radius + 1)
        fit_mask[dc_start:dc_stop] = False
    if np.count_nonzero(fit_mask) < actual_degree + 1:
        fit_mask = valid.copy()
    # A 65536-bin spectrum contains far more samples than are needed to
    # estimate a low-order baseline.  Fit on evenly spaced valid bins, then
    # evaluate the polynomial on the complete frequency axis.
    valid_indices = np.flatnonzero(fit_mask)
    if valid_indices.size > BASELINE_FIT_POINTS:
        sample_positions = np.linspace(0, valid_indices.size - 1, BASELINE_FIT_POINTS, dtype=np.int64)
        sampled_indices = valid_indices[sample_positions]
        fit_mask = np.zeros_like(fit_mask)
        fit_mask[sampled_indices] = True
    try:
        coefficients = np.polyfit(normalized_x[fit_mask], y[fit_mask], actual_degree)
        # Iteratively reject positive/negative outliers so narrow carriers do
        # not pull the estimated noise baseline toward the signal peak.
        for _ in range(4):
            fitted_valid = np.polyval(coefficients, normalized_x[fit_mask])
            errors = y[fit_mask] - fitted_valid
            median_error = float(np.median(errors))
            mad = float(np.median(np.abs(errors - median_error)))
            scale_error = max(1.4826 * mad, 1e-6)
            inlier_errors = np.abs(errors - median_error) <= 2.0 * scale_error
            if np.count_nonzero(inlier_errors) < actual_degree + 2:
                break
            indices = np.flatnonzero(fit_mask)
            new_mask = np.zeros_like(fit_mask)
            new_mask[indices[inlier_errors]] = True
            if np.array_equal(new_mask, fit_mask):
                break
            fit_mask = new_mask
            coefficients = np.polyfit(normalized_x[fit_mask], y[fit_mask], actual_degree)
        baseline = np.polyval(coefficients, normalized_x)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return None
    baseline = np.asarray(baseline, dtype=np.float64)
    baseline[~np.isfinite(x)] = np.nan
    return baseline.astype(np.float32)


def _solve_pentadiagonal_cholesky(
    right_hand_side: np.ndarray,
    weights: np.ndarray,
    smoothness: float,
) -> np.ndarray | None:
    """Solve ``(W + lambda * D2.T @ D2) z = W y`` in O(n) memory/time.

    ``D2`` is the second-difference operator used by Whittaker/arPLS
    smoothing.  Keeping only its two lower diagonals avoids constructing the
    dense matrix, which matters for 4096--8192 point spectra in a GUI.
    """
    y = np.asarray(right_hand_side, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = int(y.size)
    if n < 3 or w.ndim != 1 or w.size != n:
        return None
    lam = float(smoothness)
    if not np.isfinite(lam) or lam <= 0.0:
        return None
    w = np.maximum(np.nan_to_num(w, nan=0.0, posinf=1.0, neginf=0.0), 0.0)
    # Scale the system by lambda.  Without this normalization a value such
    # as 1e6 causes avoidable cancellation in the banded Cholesky factors.
    scaled_weights = w / lam
    rhs = np.nan_to_num(scaled_weights * y, nan=0.0, posinf=0.0, neginf=0.0)

    main = scaled_weights + 6.0
    main[0] = scaled_weights[0] + 1.0
    main[-1] = scaled_weights[-1] + 1.0
    if n > 3:
        main[1] = scaled_weights[1] + 5.0
        main[-2] = scaled_weights[-2] + 5.0
    lower1 = np.full(n - 1, -4.0, dtype=np.float64)
    lower1[0] = -2.0
    lower1[-1] = -2.0
    lower2 = np.ones(n - 2, dtype=np.float64)

    diagonal = np.zeros(n, dtype=np.float64)
    first = np.zeros(n, dtype=np.float64)
    second = np.zeros(n, dtype=np.float64)
    for index in range(n):
        if index >= 2:
            second[index] = lower2[index - 2] / diagonal[index - 2]
        if index >= 1:
            first[index] = (
                lower1[index - 1] - second[index] * first[index - 1]
            ) / diagonal[index - 1]
        residual = main[index] - first[index] * first[index] - second[index] * second[index]
        if not np.isfinite(residual) or residual <= 1.0e-12:
            return None
        diagonal[index] = np.sqrt(residual)

    forward = np.zeros(n, dtype=np.float64)
    for index in range(n):
        value = rhs[index]
        if index >= 1:
            value -= first[index] * forward[index - 1]
        if index >= 2:
            value -= second[index] * forward[index - 2]
        forward[index] = value / diagonal[index]

    solution = np.zeros(n, dtype=np.float64)
    for index in range(n - 1, -1, -1):
        value = forward[index]
        if index + 1 < n:
            value -= first[index + 1] * solution[index + 1]
        if index + 2 < n:
            value -= second[index + 2] * solution[index + 2]
        solution[index] = value / diagonal[index]
    return solution if np.all(np.isfinite(solution)) else None


def fit_arpls_baseline(
    frequency_mhz: np.ndarray,
    power_db: np.ndarray,
    protected_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
    *,
    smoothness: float = BASELINE_ARPLS_SMOOTHNESS,
    max_iterations: int = BASELINE_ARPLS_MAX_ITERATIONS,
    tolerance: float = 1.0e-3,
    scale_with_grid: bool = True,
) -> np.ndarray | None:
    """Fit an asymmetric robust penalized least-squares baseline.

    The fit is performed in dB because the accumulated spectrum is displayed
    in dB, while the original linear-power accumulator remains untouched.
    Protected ranges receive zero data weight.  When protected ranges are
    active, a low-order robust quadratic trend is removed before Whittaker
    smoothing and added back afterward so second-difference bridging does not
    flatten receiver passband curvature across the protected H I gap.  The
    effective smoothness scales with grid density so high-resolution spectra
    keep a consistent physical smoothing bandwidth.
    """
    x = np.asarray(frequency_mhz, dtype=np.float64)
    y = np.asarray(power_db, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size < 3 or x.size != y.size:
        return None
    valid = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(valid) < 3:
        return None
    protected = _protected_frequency_mask(x, protected_ranges)
    if np.count_nonzero(valid & ~protected) < 3:
        protected = np.zeros_like(valid)

    valid_indices = np.flatnonzero(valid)
    if valid_indices.size > BASELINE_ARPLS_MAX_POINTS:
        positions = np.linspace(
            0, valid_indices.size - 1, BASELINE_ARPLS_MAX_POINTS, dtype=np.int64
        )
        indices = valid_indices[positions]
    else:
        indices = valid_indices
    fit_x = x[indices]
    fit_y = y[indices]
    fit_protected = protected[indices]
    active = np.isfinite(fit_y) & ~fit_protected
    if np.count_nonzero(active) < 3:
        fit_protected[:] = False
        active[:] = True

    trend64 = np.zeros_like(fit_y)
    if np.any(fit_protected) and np.count_nonzero(active) >= 6:
        trend = fit_polynomial_baseline(fit_x, fit_y, 2, protected_ranges)
        if trend is not None and np.all(np.isfinite(trend)):
            trend64 = trend.astype(np.float64)
    residual_y = fit_y - trend64

    effective_smoothness = float(smoothness)
    if scale_with_grid and np.isfinite(effective_smoothness) and effective_smoothness > 0.0:
        grid_scale = max(1.0, (fit_x.size / 1600.0) ** 4)
        effective_smoothness = min(effective_smoothness * grid_scale, 1.0e10)

    weights = active.astype(np.float64)
    baseline = _solve_pentadiagonal_cholesky(residual_y, weights, effective_smoothness)
    if baseline is None:
        return None
    iterations = max(1, min(int(max_iterations), 100))
    for _ in range(iterations):
        difference = residual_y - baseline
        negative = active & (difference < 0.0)
        if np.count_nonzero(negative) < 2:
            centered = difference[active] - np.median(difference[active])
            active_indices = np.flatnonzero(active)
            negative = np.zeros_like(active)
            if active_indices.size:
                negative[active_indices[centered <= 0.0]] = True
        if np.count_nonzero(negative) < 2:
            break
        mean_negative = float(np.mean(difference[negative]))
        std_negative = float(np.std(difference[negative]))
        if not np.isfinite(std_negative) or std_negative < 1.0e-9:
            break
        cutoff = 2.0 * std_negative - mean_negative
        argument = 2.0 * (difference - cutoff) / std_negative
        with np.errstate(over="ignore", invalid="ignore"):
            updated = 1.0 / (1.0 + np.exp(np.clip(argument, -60.0, 60.0)))
        updated[~active] = 0.0
        denominator = max(float(np.linalg.norm(weights)), 1.0e-12)
        converged = float(np.linalg.norm(updated - weights)) / denominator < max(
            float(tolerance), 1.0e-8
        )
        weights = updated
        next_baseline = _solve_pentadiagonal_cholesky(residual_y, weights, effective_smoothness)
        if next_baseline is None:
            break
        baseline = next_baseline
        if converged:
            break

    if np.count_nonzero(active) >= 8:
        # Symmetric median over active bins removes arPLS's downward asymmetric
        # weighting bias on Gaussian thermal noise while staying 50%-breakdown
        # robust against sparse narrowband RFI spikes.
        baseline = baseline + float(np.median((residual_y - baseline)[active]))
    full_baseline = trend64 + baseline

    if fit_x[0] > fit_x[-1]:
        output = np.interp(
            x, fit_x[::-1], full_baseline[::-1], left=full_baseline[-1], right=full_baseline[0]
        )
    else:
        output = np.interp(
            x, fit_x, full_baseline, left=full_baseline[0], right=full_baseline[-1]
        )
    output[~np.isfinite(x)] = np.nan
    return output.astype(np.float32)


def fit_spectral_baseline(
    frequency_mhz: np.ndarray,
    power_db: np.ndarray,
    method: str,
    degree: int = 3,
    protected_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray | None:
    """Dispatch the selected baseline estimator without changing raw data."""
    if normalize_baseline_method(method) == BASELINE_METHOD_POLYNOMIAL:
        return fit_polynomial_baseline(frequency_mhz, power_db, degree, protected_ranges)
    return fit_arpls_baseline(frequency_mhz, power_db, protected_ranges)


def polynomial_residual(
    frequency_mhz: np.ndarray,
    power_db: np.ndarray,
    degree: int,
    protected_ranges: list[tuple[float, float]] | tuple[tuple[float, float], ...] | None = None,
) -> np.ndarray | None:
    """Return the linear-power ratio to the fitted baseline, in dB."""
    power = np.asarray(power_db, dtype=np.float32)
    baseline = fit_polynomial_baseline(frequency_mhz, power, degree, protected_ranges)
    if baseline is None:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        power_linear = np.power(10.0, power.astype(np.float64) / 10.0)
        baseline_linear = np.power(10.0, baseline.astype(np.float64) / 10.0)
        residual = 10.0 * np.log10(power_linear / baseline_linear)
    residual[~np.isfinite(power) | ~np.isfinite(baseline)] = np.nan
    return residual.astype(np.float32)


def rolling_floor_db(
    values_db: np.ndarray, window_points: int, percentile: float = 25.0
) -> np.ndarray | None:
    """Estimate the smooth spectral floor of a curve by block percentiles.

    Equal-size blocks of ``window_points`` bins each yield one percentile
    level; the block floors are linearly interpolated back to every bin.
    A low percentile tracks the noise floor while ignoring the few narrow
    carriers inside a block, and features wider than the window are
    followed (and thus flattened away), so keep the window much wider than
    any feature that must survive, such as a hydrogen-line hump.  NaN
    samples are ignored; the tail shorter than one block clamps to the
    last block floor.  The reshape keeps the per-frame cost at FFT rates
    small enough for the analysis worker.
    """
    values = np.asarray(values_db, dtype=np.float64)
    n = int(values.size)
    if n < 16:
        return None
    window = int(min(max(int(window_points), 4), max(n // 4, 4)))
    blocks = max(n // window, 2)
    usable = blocks * window
    block_values = values[:usable].reshape(blocks, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        floor_levels = np.nanpercentile(block_values, percentile, axis=1)
    floor_centers = np.arange(blocks, dtype=np.float64) * window + (window - 1) * 0.5
    finite = np.isfinite(floor_levels)
    if np.count_nonzero(finite) < 2:
        return None
    if not np.all(finite):
        floor_levels = np.interp(floor_centers, floor_centers[finite], floor_levels[finite])
    indices = np.arange(n, dtype=np.float64)
    return np.interp(indices, floor_centers, floor_levels).astype(np.float32)


def rfi_detect_and_excise_db(
    values_db: np.ndarray,
    window_points: int,
    threshold_db: float,
    percentile: float = 50.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute both (valid_mask, floor_replaced_db) in a single floor pass.

    Keeps per-frame worker overhead identical to legacy excision while
    providing ``valid_mask`` for exposure-weighted linear accumulation.
    """
    values = np.asarray(values_db, dtype=np.float64)
    floor = rolling_floor_db(values, window_points, percentile=percentile)
    if floor is None:
        return None
    floor64 = floor.astype(np.float64)
    limit = floor64 + float(threshold_db)
    with np.errstate(invalid="ignore"):
        exceeds = values > limit
        valid = np.isfinite(values) & ~exceeds
        cleaned = np.where(exceeds, floor64, values)
    return valid, cleaned.astype(np.float32, copy=False)


def detect_narrow_spikes_mask(
    values_db: np.ndarray,
    window_points: int,
    threshold_db: float,
    percentile: float = 50.0,
) -> np.ndarray | None:
    """Return a boolean valid mask (True = clean bin, False = flagged RFI)."""
    result = rfi_detect_and_excise_db(values_db, window_points, threshold_db, percentile=percentile)
    return None if result is None else result[0]


def excise_narrow_spikes_db(
    values_db: np.ndarray, window_points: int, threshold_db: float, percentile: float = 50.0
) -> np.ndarray | None:
    """Replace bins far above the local median floor with that floor.

    Legacy finite-output helper retained for display/C++ backends that do not
    support per-channel exposure masks.  For Python linear accumulation prefer
    ``detect_narrow_spikes_mask`` together with ``NoncoherentIntegrator.add(...,
    valid_mask=...)`` so flagged bins lose exposure explicitly rather than
    being silently overwritten.
    """
    values = np.asarray(values_db, dtype=np.float64)
    floor = rolling_floor_db(values, window_points, percentile=percentile)
    if floor is None:
        return None
    limit = floor + float(threshold_db)
    with np.errstate(invalid="ignore"):
        cleaned = np.where(values > limit, floor, values)
    return cleaned.astype(np.float32, copy=False)


def _hann_quadratic_form(
    weights: np.ndarray,
    sigma_bin: np.ndarray,
) -> tuple[float, float]:
    """Evaluate exact (w^T C w, naive_diag) for a 5-diagonal Hann covariance."""
    w = np.asarray(weights, dtype=np.float64)
    s = np.asarray(sigma_bin, dtype=np.float64)
    ws = w * s
    naive = float(np.sum(ws * ws))
    if ws.size < 2:
        return naive, naive
    cov = naive
    cov += 2.0 * HANN_BIN_POWER_CORRELATION[1] * float(np.sum(ws[:-1] * ws[1:]))
    if ws.size >= 3:
        cov += 2.0 * HANN_BIN_POWER_CORRELATION[2] * float(np.sum(ws[:-2] * ws[2:]))
    return max(cov, 0.0), max(naive, 0.0)


def hann_correlated_window_variance(
    psd_linear: np.ndarray,
    bin_width_hz: float,
    n_frames: int | float,
    *,
    channel_exposure_fraction: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact Hann-windowed correlated area variance w^T C w.

    For non-overlapping Hann-windowed FFT periodograms averaged over M frames,
    the adjacent-bin linear power correlations are exact:
        rho(0) = 1, rho(+-1) = 4/9, rho(+-2) = 1/36, rho(|dk| >= 3) = 0,
    inflating contiguous window area variance by 35/18 = 1.9444x compared to
    an independent-bin formula.  When ``channel_exposure_fraction`` W_eff[k]
    is provided, each bin's effective frame count is M_eff[k] = M * W_eff[k].
    """
    psd = np.asarray(psd_linear, dtype=np.float64)
    df = abs(float(bin_width_hz))
    m_total = max(float(n_frames), 1.0)
    if psd.ndim != 1 or psd.size == 0 or not np.isfinite(df) or df <= 0.0:
        return {
            "variance_wTCw": 0.0,
            "std_wTCw": 0.0,
            "variance_naive": 0.0,
            "std_naive": 0.0,
            "variance_inflation_factor": HANN_VARIANCE_INFLATION_FACTOR,
        }
    if channel_exposure_fraction is not None:
        weff = np.asarray(channel_exposure_fraction, dtype=np.float64)
        if weff.shape != psd.shape:
            raise ValueError("channel_exposure_fraction shape must match psd_linear")
        valid = np.isfinite(psd) & (psd > 0.0) & np.isfinite(weff) & (weff > 0.0)
        m_eff = np.where(valid, np.maximum(m_total * weff, 1.0), np.inf)
    else:
        valid = np.isfinite(psd) & (psd > 0.0)
        m_eff = np.where(valid, m_total, np.inf)
    sigma_bin = np.where(valid, psd / np.sqrt(m_eff), 0.0)
    weights = np.where(valid, df, 0.0)
    var_corr, var_naive = _hann_quadratic_form(weights, sigma_bin)
    inflation = float(var_corr / var_naive) if var_naive > 0.0 else HANN_VARIANCE_INFLATION_FACTOR
    return {
        "variance_wTCw": float(var_corr),
        "std_wTCw": float(np.sqrt(var_corr)),
        "variance_naive": float(var_naive),
        "std_naive": float(np.sqrt(var_naive)),
        "variance_inflation_factor": inflation,
    }


def measure_spectral_line_window(
    frequency_mhz: np.ndarray,
    average_linear: np.ndarray,
    window_mhz: tuple[float, float],
    *,
    baseline_linear: np.ndarray | None = None,
    sideband_mhz: tuple[tuple[float, float], ...] | None = None,
    n_frames: int | float = 1,
    channel_exposure_fraction: np.ndarray | None = None,
    min_window_coverage: float = 1.0,
    unprotected_baseline: bool = False,
) -> dict | None:
    """Measure model-independent fixed-window linear line area with Hann w^T C w errors.

    Returns integrated excess power area in ``[PSD_unit * Hz]`` (e.g., FS^2
    when average_linear is FS^2/Hz), exact Hann correlated variance ``w^T C w``,
    sideband baseline-propagation uncertainty, area SNR, 3-sigma detection flag,
    equivalent FWHM, and explicit per-channel exposure/coverage quality flags.
    """
    freq = np.asarray(frequency_mhz, dtype=np.float64)
    avg = np.asarray(average_linear, dtype=np.float64)
    if freq.ndim != 1 or avg.ndim != 1 or freq.size < 4 or freq.size != avg.size:
        return None
    lo, hi = sorted((float(window_mhz[0]), float(window_mhz[1])))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    diffs = np.abs(np.diff(freq))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if diffs.size == 0:
        return None
    df_hz = float(np.median(diffs)) * 1.0e6
    in_win = (freq >= lo) & (freq <= hi)
    win_bins = int(np.count_nonzero(in_win))
    if win_bins < 2:
        return None

    weff: np.ndarray | None = None
    if channel_exposure_fraction is not None:
        weff = np.asarray(channel_exposure_fraction, dtype=np.float64)
        if weff.shape != freq.shape:
            return None
        covered_win = in_win & np.isfinite(avg) & (avg > 0.0) & np.isfinite(weff) & (weff > 0.0)
        min_win_weff = float(np.min(np.where(np.isfinite(weff[in_win]), weff[in_win], 0.0)))
    else:
        covered_win = in_win & np.isfinite(avg) & (avg > 0.0)
        min_win_weff = float(1.0 if np.all(covered_win[in_win]) else 0.0)
    covered_bins = int(np.count_nonzero(covered_win))
    window_coverage = float(covered_bins / win_bins)
    partial_or_reject = bool(window_coverage < float(min_window_coverage) or min_win_weff <= 0.0)
    if covered_bins < 2:
        return {
            "window_mhz": [lo, hi],
            "window_bins": win_bins,
            "covered_bins": covered_bins,
            "window_coverage": window_coverage,
            "min_window_exposure_fraction": min_win_weff,
            "partial_or_reject": True,
            "quality_flags": ["rfi_insufficient_window_coverage"],
        }

    var_sideband = 0.0
    baseline_source = "provided"
    if baseline_linear is not None:
        base = np.asarray(baseline_linear, dtype=np.float64)
        if base.shape != freq.shape:
            return None
    else:
        baseline_source = "local_linear_sideband"
        span = hi - lo
        if sideband_mhz is None:
            half = max(0.5 * span, 2.0 * (df_hz / 1.0e6))
            sb_ranges = ((lo - half, lo), (hi, hi + half))
        else:
            sb_ranges = tuple(sideband_mhz)
        sb_mask = np.zeros(freq.size, dtype=bool)
        for s_lo, s_hi in sb_ranges:
            a, b = sorted((float(s_lo), float(s_hi)))
            sb_mask |= (freq >= a) & (freq <= b)
        sb_mask &= ~in_win & np.isfinite(avg) & (avg > 0.0)
        if weff is not None:
            sb_mask &= np.isfinite(weff) & (weff > 0.0)
        # Exclude the zero-IF DC spike region (matching fit_polynomial_baseline)
        # so an RTL-SDR LO/DC bias or drift spike inside a sideband never pulls
        # the local linear baseline upward.
        if freq.size > 64:
            dc_center = freq.size // 2
            dc_radius = min(8, max(1, freq.size // 4096))
            sb_mask[max(0, dc_center - dc_radius) : min(freq.size, dc_center + dc_radius + 1)] = False
        # Reject extreme narrowband sideband spikes (> 5 MAD) without clipping thermal tails.
        if np.count_nonzero(sb_mask) >= 16:
            sb_vals = avg[sb_mask]
            sb_med = float(np.median(sb_vals))
            sb_mad = float(np.median(np.abs(sb_vals - sb_med)))
            if sb_mad > 0.0:
                sb_inliers = np.abs(sb_vals - sb_med) <= 5.0 * 1.4826 * sb_mad
                if np.count_nonzero(sb_inliers) >= 4:
                    sb_idx = np.flatnonzero(sb_mask)
                    sb_mask[sb_idx[~sb_inliers]] = False
        if np.count_nonzero(sb_mask) < 4:
            return None
        f0 = 0.5 * (lo + hi)
        x_sb = freq[sb_mask] - f0
        y_sb = avg[sb_mask]
        design = np.column_stack((np.ones_like(x_sb), x_sb))
        xtx = design.T @ design
        if np.linalg.cond(xtx) > 1.0e12:
            slope, intercept = 0.0, float(np.mean(y_sb))
            base = np.full_like(avg, intercept)
            sb_weights = np.full(x_sb.size, (covered_bins * df_hz) / x_sb.size, dtype=np.float64)
        else:
            xtx_inv = np.linalg.inv(xtx)
            beta = xtx_inv @ (design.T @ y_sb)
            base = beta[0] + beta[1] * (freq - f0)
            win_sum_vec = np.array(
                [float(covered_bins) * df_hz, float(np.sum(freq[covered_win] - f0)) * df_hz],
                dtype=np.float64,
            )
            # Linear estimator weights c such that sum_win(base)*df = c^T y_sb.
            sb_weights = design @ (xtx_inv @ win_sum_vec)
        # Propagate Hann-correlated noise variance on each contiguous sideband run.
        m_total = max(float(n_frames), 1.0)
        sb_indices = np.flatnonzero(sb_mask)
        sb_sigma = np.where(
            weff is not None,
            np.maximum(base[sb_mask], 0.0) / np.sqrt(np.maximum(m_total * (weff[sb_mask] if weff is not None else 1.0), 1.0)),
            np.maximum(base[sb_mask], 0.0) / np.sqrt(m_total),
        )
        # Split into contiguous index runs so non-adjacent left/right bands do not cross-correlate.
        splits = np.flatnonzero(np.diff(sb_indices) > 1) + 1
        for run_w, run_s in zip(np.split(sb_weights, splits), np.split(sb_sigma, splits)):
            v_run, _ = _hann_quadratic_form(run_w, run_s)
            var_sideband += v_run

    win_valid = covered_win & np.isfinite(base) & (base > 0.0)
    if np.count_nonzero(win_valid) < 2:
        return None
    excess = avg[win_valid] - base[win_valid]
    area = float(np.sum(excess) * df_hz)

    # Evaluate exact Hann w^T C w on the full contiguous window array (zeroing uncovered bins).
    win_base_full = np.where(win_valid[in_win], base[in_win], np.nan)
    win_weff_full = weff[in_win] if weff is not None else None
    var_info = hann_correlated_window_variance(
        win_base_full, df_hz, n_frames, channel_exposure_fraction=win_weff_full
    )
    var_total = float(var_info["variance_wTCw"] + var_sideband)
    std_total = float(np.sqrt(max(var_total, 0.0)))
    area_snr_wtcw = float(area / var_info["std_wTCw"]) if var_info["std_wTCw"] > 0.0 else 0.0
    area_snr_total = float(area / std_total) if std_total > 0.0 else 0.0

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_db = 10.0 * np.log10(np.maximum(avg[win_valid], 1.0e-300) / np.maximum(base[win_valid], 1.0e-300))
    peak_excess_db = float(np.max(ratio_db)) if ratio_db.size else 0.0

    pos = np.maximum(excess, 0.0)
    pos_sum = float(np.sum(pos))
    if pos_sum > 0.0 and area > 0.0:
        f_win = freq[win_valid]
        centroid_mhz = float(np.sum(f_win * pos) / pos_sum)
        second_moment = float(np.sum(((f_win - centroid_mhz) ** 2) * pos) / pos_sum)
        eq_fwhm_khz = float(2.354820045 * np.sqrt(max(second_moment, 0.0)) * 1.0e3)
    else:
        centroid_mhz = None
        eq_fwhm_khz = None

    quality_flags: list[str] = []
    if partial_or_reject:
        quality_flags.append("rfi_partial_window_coverage")
    if unprotected_baseline:
        quality_flags.append("unprotected_baseline_risk")
    if area_snr_total < 20.0:
        quality_flags.append("below_5pct_quantitative_snr_domain")

    return {
        "window_mhz": [lo, hi],
        "baseline_source": baseline_source,
        "bin_width_hz": df_hz,
        "window_bins": win_bins,
        "covered_bins": int(np.count_nonzero(win_valid)),
        "window_coverage": window_coverage,
        "min_window_exposure_fraction": min_win_weff,
        "partial_or_reject": partial_or_reject,
        "area_linear_hz": area,
        "sigma_area_wTCw": var_info["std_wTCw"],
        "sigma_area_naive": var_info["std_naive"],
        "sigma_area_sideband": float(np.sqrt(max(var_sideband, 0.0))),
        "sigma_area_total": std_total,
        "variance_inflation_factor": var_info["variance_inflation_factor"],
        "area_snr_wTCw": area_snr_wtcw,
        "area_snr_total": area_snr_total,
        "detection_3sigma": bool(area_snr_total >= 3.0),
        "quantitative_reliable": bool(area_snr_total >= 20.0 and not partial_or_reject and not unprotected_baseline),
        "peak_excess_db": peak_excess_db,
        "centroid_mhz": centroid_mhz,
        "equivalent_fwhm_khz": eq_fwhm_khz,
        "quality_flags": quality_flags,
    }


def blank_range_values(
    frequency_mhz: np.ndarray, values: np.ndarray, ranges: list[tuple[float, float]]
) -> np.ndarray:
    """Return a copy of values with NaN where the frequency is inside a range.

    Display-only helper: the caller's accumulated data is never modified,
    only the plotted copy gets holes where known carriers sit.
    """
    x = np.asarray(frequency_mhz, dtype=np.float64)
    if x.ndim != 1 or not ranges:
        return values
    y = np.array(values, dtype=np.float64, copy=True)
    if y.ndim != 1 or x.size != y.size:
        return values
    mask = np.zeros(x.size, dtype=bool)
    for low, high in ranges:
        mask |= (x >= float(low)) & (x <= float(high))
    y[mask] = np.nan
    return y.astype(np.float32, copy=False)


def compress_curve_for_display(
    frequency_mhz: np.ndarray, values: np.ndarray, max_points: int = INTEGRATION_DISPLAY_POINTS,
    reducer: str = "max",
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a dense curve to display resolution while retaining peaks."""
    x = np.asarray(frequency_mhz)
    y = np.asarray(values)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size == 0:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float32)
    target = max(int(max_points), 1)
    if x.size <= target:
        return x, y
    edges = np.linspace(0, x.size, target + 1, dtype=np.int64)
    starts = edges[:-1]
    ends = edges[1:]
    out_x = 0.5 * (x[starts] + x[ends - 1])
    out_x[0] = x[0]
    out_x[-1] = x[-1]
    # Vectorized per-segment reductions over finite samples only.  Every
    # segment holds at least one sample because x.size > target.
    finite = np.isfinite(y)
    count = np.add.reduceat(finite.astype(np.int64), starts)
    if reducer == "mean":
        total = np.add.reduceat(np.where(finite, y, 0).astype(np.float64), starts)
        with np.errstate(invalid="ignore", divide="ignore"):
            reduced = total / count
    elif reducer == "absmax":
        magnitude = np.where(finite, np.abs(y), -1.0)
        seg_max = np.maximum.reduceat(magnitude, starts)
        hit = magnitude == np.repeat(seg_max, ends - starts)
        # First sample reaching the segment maximum, as argmax would pick.
        first = np.minimum.reduceat(np.where(hit, np.arange(y.size), y.size), starts)
        reduced = y[np.minimum(first, y.size - 1)]
    else:
        reduced = np.maximum.reduceat(np.where(finite, y, -np.inf), starts)
    out_y = np.asarray(reduced, dtype=y.dtype).copy()
    out_y[count == 0] = np.nan
    return out_x, out_y
