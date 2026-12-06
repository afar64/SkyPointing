"""FFT, window and IQ helpers shared by the spectrum window.

The scaling follows SDRSharp's display FFT (Fourier.SpectrumPower) so values
stay comparable with that program; see the constants below.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

# These are the SDRSharp defaults read from MainForm.cs and the bundled
# configuration.  The RTL frontend supplies normalized complex samples after
# the unsigned 8-bit ADC conversion in rtl_sdr_receiver.py.
SHARP_FFT_RATE = 23.0
# FFT values stay in floating-point dB throughout the renderer.  SDRSharp's
# byte display mapping is useful for a fixed-colour waterfall, but its
# -120..0 dBFS limits would irreversibly flatten over-range peaks here.
SHARP_SPECTRUM_ATTACK = 0.6885246
SHARP_SPECTRUM_DECAY = 0.4918033
SHARP_WATERFALL_ATTACK = 0.93442625
SHARP_WATERFALL_DECAY = 0.78688526
SHARP_FFT_OFFSET_DB = -40.0
SHARP_CORRECT_IQ = False
REMOVE_COMPLEX_DC = True
# Smallest linear bin power before the dB conversion.  It keeps an all-zero
# input bin finite in float32 (1e-60 underflows to zero there).
POWER_FLOOR = np.float32(1e-30)


def compute_power_spectrum(
    frame: np.ndarray, window: np.ndarray, balancer: "SharpIQBalancer | None" = None
) -> tuple[np.ndarray, float]:
    """Return (power_db, image_ratio_db) for one complex frame.

    This is the analysis worker's per-frame chain: complex DC removal,
    optional IQ balancing, windowed FFT and SDRSharp's fixed compensation.
    The input frame is not modified.
    """
    nfft = int(frame.size)
    block = frame.astype(np.complex64, copy=True)
    if REMOVE_COMPLEX_DC:
        # Remove the time-domain constant I/Q bias before windowing.  This
        # suppresses only the exact zero-IF DC component; it does not blank
        # FFT bins or synthesize an image correction.
        block -= np.complex64(np.mean(block, dtype=np.complex128))
    if balancer is not None and balancer.enabled:
        block = balancer.process(block)
    block *= window
    spec = np.fft.fftshift(np.fft.fft(block))
    # SDRSharp's Fourier.SpectrumPower: no normalization by window sum, no
    # averaging, and the same fixed FFT compensation.
    power = spec.real * spec.real
    power += spec.imag * spec.imag
    image_ratio_db = _image_ratio_from_power(power)
    np.maximum(power, POWER_FLOOR, out=power)
    np.log10(power, out=power)
    fft_gain = 10.0 * np.log10(max(nfft / 2.0, 1.0))
    power *= np.float32(10.0)
    power += np.float32(24.0 - fft_gain + SHARP_FFT_OFFSET_DB)
    return power.astype(np.float32, copy=False), image_ratio_db


def compute_hann_psd(frame: np.ndarray, sample_rate_hz: float, *,
                     amplitude_scale=32512./32768., remove_dc: bool = False) -> np.ndarray:
    """Scientific RTL PSD using the native RSP1 Hann/energy convention.

    Keep the existing SDR# scaling only in the live display. The analysis
    frame uses counts/32512; convert to the native int16 full-scale reference.
    """
    values = np.asarray(frame, dtype=np.complex64) * np.float32(amplitude_scale)
    if remove_dc:
        values -= np.complex64(np.mean(values, dtype=np.complex128))
    window = np.hanning(values.size).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft(values * window))
    scale = float(sample_rate_hz) * float(np.sum(window.astype(np.float64)**2))
    power = (spectrum.real.astype(np.float64)**2 + spectrum.imag.astype(np.float64)**2) / scale
    return (10*np.log10(np.maximum(power,1e-300))).astype(np.float32)


def _image_ratio_from_power(power: np.ndarray) -> float:
    n = int(power.size)
    if n < 4 or n % 2:
        return 0.0
    half = n // 2
    positive = power[half + 1 :]
    negative = power[half - 1 :: -1][: positive.size]
    p = float(np.sum(positive, dtype=np.float64))
    q = float(np.sum(negative, dtype=np.float64))
    if min(p, q) <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(max(p, q) / min(p, q)))


class FrequencyAxis:
    """Cache the fftshift-ordered frequency axis for the active FFT setup."""

    def __init__(self) -> None:
        self._key: tuple[int, float, float] | None = None
        self._value = np.empty(0, dtype=np.float64)

    def get(self, nfft: int, sample_rate_hz: float, center_hz: float) -> np.ndarray:
        key = (int(nfft), float(sample_rate_hz), float(center_hz))
        if key != self._key:
            offsets = np.fft.fftshift(np.fft.fftfreq(key[0], d=1.0 / key[1]))
            # A new array per configuration: consumers key caches on id().
            self._value = (key[2] + offsets) / 1e6
            self._value.flags.writeable = False
            self._key = key
        return self._value


def blackman_harris_window(size: int) -> np.ndarray:
    """Return the four-term Blackman-Harris window used by SDRSharp's
    default FFT window setting (fftWindowType=3).
    """
    n = np.arange(size, dtype=np.float32)
    phase = (2.0 * np.pi * n) / max(size - 1, 1)
    window = (
        0.35875
        - 0.48829 * np.cos(phase)
        + 0.14128 * np.cos(2.0 * phase)
        - 0.01168 * np.cos(3.0 * phase)
    )
    return window.astype(np.float32)


def hamming_window(size: int) -> np.ndarray:
    """The Hamming window used by SDRSharp's IQBalancer utility FFT."""
    n = np.arange(size, dtype=np.float32)
    return (0.54 - 0.46 * np.cos((2.0 * np.pi * n) / max(size - 1, 1))).astype(np.float32)


def sharp_scale_fft(power_db: np.ndarray, min_power: float, max_power: float) -> np.ndarray:
    """Port Fourier.ScaleFFT: clamp dB and map to an unsigned byte."""
    clipped = np.clip(np.asarray(power_db, dtype=np.float32), min_power, max_power)
    scale = 255.0 / max(max_power - min_power, 1e-12)
    return ((clipped - min_power) * scale).astype(np.uint8)


def sharp_smooth_copy(source: np.ndarray, destination_length: int, scale: float = 1.0, offset: int = 0) -> np.ndarray:
    """Port Fourier.SmoothCopy while preserving the source numeric domain.

    The original SDRSharp display uses bytes because its colour lookup table
    has a fixed range.  Keeping the same max-bin reduction in float dB lets us
    display weak signals and values above 0 dBFS without clipping them first.
    """
    source = np.asarray(source)
    destination_length = max(int(destination_length), 1)
    if source.size == 0:
        return np.zeros(destination_length, dtype=np.float32)
    result = np.zeros(destination_length, dtype=source.dtype)
    ratio = source.size / max(float(scale), 1e-12) / destination_length
    if ratio > 1.0:
        # Vectorised form of SDRSharp's per-pixel loop: the max over a
        # window of `width` source bins centred on each output pixel.
        width = int(np.ceil(ratio))
        index = np.arange(destination_length)
        start = (index * ratio - width * 0.5).astype(np.int64) + int(offset)
        lo = np.clip(start, 0, source.size)
        hi = np.clip(start + width, 0, source.size)
        valid = lo < hi
        if np.any(valid):
            window = lo[valid, None] + np.arange(width)[None, :]
            inside = window < hi[valid, None]
            np.minimum(window, source.size - 1, out=window)
            samples = source[window]
            if np.issubdtype(samples.dtype, np.floating):
                samples = np.where(inside, samples, -np.inf)
            else:
                samples = np.where(inside, samples, np.iinfo(samples.dtype).min)
            result[valid] = samples.max(axis=1)
    else:
        indices = (ratio * np.arange(destination_length)).astype(np.int64) + int(offset)
        valid = (indices >= 0) & (indices < source.size)
        result[valid] = source[indices[valid]]
    return result


def measure_image_ratio_db(spec: np.ndarray) -> float:
    """Measure the raw positive/negative energy ratio without changing data."""
    n = int(spec.size)
    if n < 4 or n % 2:
        return 0.0
    half = n // 2
    positive = spec[half + 1 :]
    negative = spec[half - 1 :: -1][: positive.size]
    p = float(np.sum(np.abs(positive) ** 2, dtype=np.float64))
    q = float(np.sum(np.abs(negative) ** 2, dtype=np.float64))
    if min(p, q) <= 1e-30:
        return 120.0
    return float(10.0 * np.log10(max(p, q) / min(p, q)))


class IQChunkReader:
    """Read a byte-stream queue as one continuous normalized complex stream."""

    def __init__(self, source: queue.Queue, stop_event: threading.Event, on_chunk, *, on_block=None) -> None:
        self.source = source
        self.stop_event = stop_event
        self.on_chunk = on_chunk
        self.on_block = on_block
        self._i = np.empty(0, dtype=np.int16)
        self._q = np.empty(0, dtype=np.int16)
        self._offset = 0
        self._expected_first = None
        self.discontinuities = 0
        self.discarded_partial_samples = 0

    def clear(self) -> None:
        self._i = np.empty(0, dtype=np.int16)
        self._q = np.empty(0, dtype=np.int16)
        self._offset = 0
        self._expected_first = None
        while True:
            try:
                self.source.get_nowait()
            except queue.Empty:
                return

    def _pull(self) -> bool:
        while not self.stop_event.is_set():
            try:
                item = self.source.get(timeout=0.2)
            except queue.Empty:
                continue
            self._i, self._q = item
            self._sample_scale=float(getattr(item,'normalization_scale',32512.))
            if not np.isfinite(self._sample_scale) or self._sample_scale<=0:
                raise ValueError('IQ样本归一化标度无效')
            self._received_begin=getattr(item,'received_begin',None)
            self._received_end=getattr(item,'received_end',None)
            first=getattr(item,'first_sample',None)
            if getattr(item, 'discontinuity', False) or (
                    first is not None and self._expected_first is not None and first!=self._expected_first):
                self.discontinuities += 1
            self._expected_first=None if first is None else first+self._i.size
            self._offset = 0
            if self.on_chunk is not None:
                self.on_chunk(self._i, self._q)
            if self.on_block is not None:
                self.on_block(item)
            return self._i.size > 0
        return False

    def _ensure_data(self) -> bool:
        while self._offset >= self._i.size:
            if not self._pull():
                return False
        return True

    def read_into(self, destination: np.ndarray, count: int) -> bool:
        """Fill exactly count samples, waiting for the producer if necessary."""
        count = int(count)
        if count <= 0:
            return True
        written = 0
        self.frame_received_begin=self.frame_received_end=None
        timing_known=True
        while written < count and not self.stop_event.is_set():
            previous_gaps=self.discontinuities
            if not self._ensure_data():
                return False
            if self.discontinuities!=previous_gaps and written:
                # Restart this FFT with the first samples after the gap.
                self.discarded_partial_samples += written
                written=0
                self.frame_received_begin=self.frame_received_end=None
                timing_known=True
            available = min(count - written, self._i.size - self._offset)
            if self._received_begin is None or self._received_end is None:
                timing_known=False
            elif timing_known:
                if self.frame_received_begin is None:self.frame_received_begin=self._received_begin
                self.frame_received_end=self._received_end
            source_i = self._i[self._offset : self._offset + available].astype(np.float32, copy=False)
            source_q = self._q[self._offset : self._offset + available].astype(np.float32, copy=False)
            # Match SDRSharp.RTLSDR.RtlDevice's LUT: (byte - 128) / 127.
            destination[written : written + available] = (source_i + 1j * source_q) / self._sample_scale
            self._offset += available
            written += available
        if not timing_known:self.frame_received_begin=self.frame_received_end=None
        return written == count

    def discard(self, count: int) -> bool:
        """Advance the continuous stream without manufacturing a gap."""
        count = int(count)
        while count > 0 and not self.stop_event.is_set():
            if not self._ensure_data():
                return False
            consumed = min(count, self._i.size - self._offset)
            self._offset += consumed
            count -= consumed
        return count == 0


class SharpIQBalancer:
    """Stateful port of SDRSharp Radio/IQBalancer.cs.

    It is intentionally disabled by default, matching SDRSharp's
    ``correctIQ=False`` setting.  Enabling it keeps the gain/phase state across
    frames and never drops or replaces samples.
    """

    def __init__(self, enabled: bool = SHARP_CORRECT_IQ) -> None:
        self.enabled = bool(enabled)
        self.fft_bins = 1024
        self.dc_time_const = 0.00001
        self.base_increment = 0.001
        self.power_threshold = 20.0
        self.max_automatic_passes = 10
        self.gain = 1.0
        self.phase = 0.0
        self._dc_i = 0.0
        self._dc_q = 0.0
        self._window = hamming_window(self.fft_bins)
        self._rng = np.random.default_rng(0x534452)

    def reset(self) -> None:
        self.gain = 1.0
        self.phase = 0.0
        self._dc_i = 0.0
        self._dc_q = 0.0

    def process(self, iq: np.ndarray) -> np.ndarray:
        if not self.enabled or iq.size < self.fft_bins:
            return iq
        self._remove_dc(iq)
        # SDRSharp estimates the imbalance from the first 1024 samples of the
        # current continuous callback, then applies the retained correction.
        self._iq_reference = iq[: self.fft_bins].copy()
        self._estimate_imbalance()
        self._adjust(iq, self.phase, self.gain)
        return iq

    def _remove_dc(self, iq: np.ndarray) -> None:
        for index in range(iq.size):
            self._dc_i += self.dc_time_const * (float(iq[index].real) - self._dc_i)
            self._dc_q += self.dc_time_const * (float(iq[index].imag) - self._dc_q)
            iq[index] = (iq[index].real - self._dc_i) + 1j * (iq[index].imag - self._dc_q)

    def _spectrum(self, phase: float = 0.0, gain: float = 1.0) -> np.ndarray:
        block = self._iq_reference.copy()
        self._adjust(block, phase, gain)
        return np.fft.fftshift(np.fft.fft(block * self._window))

    def _estimate_imbalance(self) -> None:
        spectrum = self._spectrum()
        power = 10.0 * np.log10(np.abs(spectrum) ** 2 + 1e-60)
        half = self.fft_bins // 2
        values = []
        for index in range(half):
            distance = half - index
            if 0.05 * half < distance < 0.95 * half:
                mirror = self.fft_bins - 2 - index
                values.extend((power[index], power[mirror]))
        if not values:
            return
        values = np.asarray(values, dtype=np.float32)
        average = float(np.mean(values))
        power_range = float(np.max(values) - average)
        if power_range < self.power_threshold:
            return

        current = self._utility(self.phase, self.gain, average)
        for _ in range(self.max_automatic_passes):
            candidate_phase = self.phase + self.base_increment * (1.0 if self._rng.random() > 0.5 else -1.0)
            candidate_gain = self.gain + self.base_increment * (1.0 if self._rng.random() > 0.5 else -1.0)
            utility = self._utility(candidate_phase, candidate_gain, average)
            if utility > current:
                current = utility
                self.phase = candidate_phase
                self.gain = candidate_gain

    def _utility(self, phase: float, gain: float, average: float) -> float:
        power = 10.0 * np.log10(np.abs(self._spectrum(phase, gain)) ** 2 + 1e-60)
        half = self.fft_bins // 2
        utility = 0.0
        for index in range(half):
            distance = half - index
            if 0.05 * half < distance < 0.95 * half:
                mirror = self.fft_bins - 2 - index
                if power[index] - average > self.power_threshold or power[mirror] - average > self.power_threshold:
                    utility += float((power[index] - power[mirror]) ** 2)
        return utility

    @staticmethod
    def _adjust(iq: np.ndarray, phase: float, gain: float) -> None:
        iq.real[:] = iq.real * gain + phase * iq.imag


def balance_iq_for_fft(iq: np.ndarray) -> np.ndarray:
    """Apply the IQ-balancer step used before SDRSharp's display FFT.

    A small gain/phase mismatch between the RTL2832 I and Q paths creates a
    conjugate (mirror) copy of a signal.  Equalizing the two variances and
    removing their cross-correlation is the real-valued form of the same
    correction.  This function never rejects samples: the complete current
    window is transformed and returned, including full-scale ADC blocks.
    """
    if iq.size < 4096:
        return iq
    x = iq.astype(np.complex64, copy=True)
    x -= np.mean(x)
    i_vals = x.real.astype(np.float64, copy=False)
    q_vals = x.imag.astype(np.float64, copy=False)
    i_power = float(np.mean(i_vals * i_vals))
    q_power = float(np.mean(q_vals * q_vals))
    if not np.isfinite(i_power) or not np.isfinite(q_power) or min(i_power, q_power) <= 1e-12:
        return x

    # Match Q power to I power, then remove the residual I/Q correlation.
    q_scaled = q_vals * np.sqrt(i_power / q_power)
    correlation = float(np.mean(i_vals * q_scaled) / i_power)
    correlation = float(np.clip(correlation, -0.95, 0.95))
    q_orthogonal = (q_scaled - correlation * i_vals) / np.sqrt(max(1.0 - correlation * correlation, 0.1))
    return (i_vals + 1j * q_orthogonal).astype(np.complex64)


def suppress_iq_image(spec: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Suppress a conjugate image in one FFT frame.

    RTL2832 gain/phase mismatch can be represented as ``z = s + c*conj(s)``.
    For every mirrored FFT-bin pair, the weaker member estimates ``c`` from
    the stronger member.  The estimate is applied in the frequency domain so
    the raw IQ stream remains untouched.  A correction is only enabled when
    the frame contains enough consistently one-sided energy; otherwise a
    genuinely two-sided signal is left unchanged.

    Returns the corrected spectrum, the estimated image coefficient and the
    measured dominant-to-image energy ratio (dB).
    """
    n = int(spec.size)
    if n < 4096 or n % 2:
        return spec, 0.0, 0.0
    half = n // 2
    # Exclude DC and the Nyquist edge.  The two arrays have matching +f/-f
    # bins in fftshift order.
    pos = spec[half + 1 :]
    neg = spec[half - 1 :: -1]
    count = min(pos.size, neg.size)
    if count < 32:
        return spec, 0.0, 0.0
    pos = pos[:count]
    neg = neg[:count]
    p_pos = np.abs(pos) ** 2
    p_neg = np.abs(neg) ** 2
    total_pos = float(np.sum(p_pos, dtype=np.float64))
    total_neg = float(np.sum(p_neg, dtype=np.float64))
    if min(total_pos, total_neg) <= 1e-12:
        return spec, 0.0, 0.0
    dominant = max(total_pos, total_neg)
    image = min(total_pos, total_neg)
    ratio_db = 10.0 * np.log10(max(dominant, 1e-30) / max(image, 1e-30))
    # A mirror estimate is not identifiable when the two sides have equal
    # energy.  Require a modest but repeatable asymmetry and select bins well
    # above the noise floor so broadband noise cannot set the phase.
    if ratio_db < 1.5:
        return spec, 0.0, ratio_db
    floor = max(float(np.percentile(np.concatenate((p_pos, p_neg)), 50.0)), 1e-12)
    pos_is_dominant = total_pos >= total_neg
    dominant_side = p_pos >= p_neg if pos_is_dominant else p_neg >= p_pos
    if pos_is_dominant:
        strong = np.where(dominant_side, pos, neg)
        weak = np.where(dominant_side, neg, pos)
    else:
        strong = np.where(dominant_side, neg, pos)
        weak = np.where(dominant_side, pos, neg)
    mask = dominant_side & (np.maximum(p_pos, p_neg) >= floor * 8.0)
    if np.count_nonzero(mask) < 16:
        return spec, 0.0, ratio_db
    strong = strong[mask].astype(np.complex128, copy=False)
    weak = weak[mask].astype(np.complex128, copy=False)
    denominator = float(np.sum(np.abs(strong) ** 2, dtype=np.float64))
    if denominator <= 1e-12:
        return spec, 0.0, ratio_db
    # weak ~= c * conj(strong), hence c = sum(weak*strong)/sum(|strong|^2).
    coeff = np.sum(weak * strong, dtype=np.complex128) / denominator
    coeff_mag = float(np.abs(coeff))
    if not np.isfinite(coeff_mag) or coeff_mag < 1e-4 or coeff_mag >= 0.90:
        return spec, 0.0, ratio_db
    # z - c*conj(z) removes the image term.  In FFT coordinates conjugation
    # reverses the mirrored bins, including the fftshift ordering.
    # For an even-length fftshift array, index ``h+k`` mirrors to ``h-k``;
    # reversing alone is off by one because the negative Nyquist bin has no
    # positive counterpart.  The one-place roll restores the exact mapping.
    mirror = np.roll(np.conj(spec[::-1]), 1)
    corrected = (spec - coeff * mirror) / max(1.0 - coeff_mag * coeff_mag, 0.1)
    return corrected.astype(np.complex64, copy=False), coeff_mag, ratio_db


def measure_ppm(
    f_true_hz: float, freq_mhz: np.ndarray, power_db: np.ndarray
) -> tuple[float, float] | None:
    """Estimate the dongle clock error in ppm from a known carrier.

    Locates the strongest bin of the spectrum, refines it with a 3-point
    parabolic fit on log power (sub-bin accuracy), and converts the offset
    to ppm: a dongle whose clock runs fast makes signals appear *below*
    their true frequency, so ``ppm = (f_true - f_measured) / f_center * 1e6``
    is the correction to feed back into the tuning.

    Returns ``(ppm, peak_mhz)`` or ``None`` when the spectrum is unusable.
    """
    freq = np.asarray(freq_mhz, dtype=np.float64)
    power = np.asarray(power_db, dtype=np.float64)
    if freq.ndim != 1 or power.ndim != 1 or freq.size < 8 or power.size != freq.size:
        return None
    if not np.isfinite(f_true_hz) or f_true_hz <= 0.0:
        return None
    valid = np.isfinite(power)
    if not valid.any():
        return None
    idx = int(np.argmax(np.where(valid, power, -np.inf)))
    peak_mhz = float(freq[idx])
    step = float(freq[1] - freq[0])
    if 0 < idx < freq.size - 1 and valid[idx - 1] and valid[idx + 1]:
        y0, y1, y2 = float(power[idx - 1]), float(power[idx]), float(power[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-12:  # concave: a genuine peak, refine between the bins
            peak_mhz += 0.5 * (y0 - y2) / denom * step
    center_mhz = float(freq[freq.size // 2])
    if abs(center_mhz) < 1e-9:
        return None
    ppm = (f_true_hz / 1e6 - peak_mhz) / center_mhz * 1e6
    if not np.isfinite(ppm):
        return None
    return ppm, peak_mhz
