"""Offline 21 cm screening of time-segmented linear spectra."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from integration import HI_REST_FREQ_MHZ, fit_polynomial_baseline

ON = "Target ON"
OFF = "Reference OFF"
WIDTHS_KHZ = (30.0, 60.0, 120.0)
INJECTIONS_DB = (0.05, 0.10, 0.15, 0.30)
SCREEN_SCORE = 4.0
MIN_EXPOSURE_FRACTION = 0.6
MIN_LINE_COVERAGE = 0.8
MAX_PEAK_BIN_FRACTION = 0.60


@dataclass(frozen=True)
class Settings:
    line_center_mhz: float = HI_REST_FREQ_MHZ
    half_width_khz: float = 400.0
    bin_khz: float = 4.0
    dc_khz: float = 10.0
    use_clean_power: bool = True

    def __post_init__(self):
        values = (self.line_center_mhz, self.half_width_khz, self.bin_khz, self.dc_khz)
        if (not all(math.isfinite(value) for value in values)
                or not 1415 <= self.line_center_mhz <= 1425
                or not 50 <= self.half_width_khz <= 1500
                or not 1 <= self.bin_khz <= 20
                or not 0 <= self.dc_khz <= 100):
            raise ValueError("检查搜索频率（1415–1425 MHz）、半宽（50–1500 kHz）、并道（1–20 kHz）和中心屏蔽（0–100 kHz）。")


@dataclass(frozen=True)
class Cycle:
    manifest: Path
    session_id: str
    version: int
    groups: tuple[tuple[dict, ...], ...]
    simulated: bool = False

    @property
    def segment_keys(self):
        return {(self.session_id, row["file"]) for group in self.groups for row in group}

    @property
    def caption(self):
        first, *_, last = self.groups
        return f"段 {first[0]['file'][8:-4]}–{last[-1]['file'][8:-4]} · {len(self.groups[1])} 个 ON 段"


def _manifest_groups(path: str | Path, *, live=False, manifest=None):
    """Read only committed spectra. Other marks motion or setup."""
    path = Path(path).resolve()
    if manifest is None:
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("会话清单超过 32 MiB。")
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        payload = manifest
    if not isinstance(payload, dict) or payload.get("format") != "rtl_sdr_spectral_archive":
        raise ValueError("请选择分段功率谱存档的 manifest.json。")
    allowed_states = ("recording", "stopped") if live else ("stopped",)
    if payload.get("state") not in allowed_states or payload.get("error"):
        raise ValueError(f"会话状态为 {payload.get('state')}。请使用已正常收尾的存档。")
    version, session_id = payload.get("format_version"), payload.get("session_id")
    if version not in (1, 2) or not isinstance(session_id, str) or not session_id:
        raise ValueError("存档版本或会话编号无效。")
    if not isinstance(payload.get("segments"), list):
        raise ValueError("清单缺少分段记录。")
    groups: list[tuple[str, list[dict]]] = []
    previous_index = 0
    for entry in payload["segments"]:
        if not isinstance(entry, dict):
            raise ValueError("分段记录格式无效。")
        match = re.fullmatch(r"segment_(\d+)\.npz", str(entry.get("file", "")))
        if match is None or int(match[1]) <= previous_index:
            raise ValueError("分段文件名无效，或有重复、乱序的分段记录。")
        previous_index = int(match[1])
        label = entry.get("label")
        if label not in (ON, OFF, "Calibration", "Other"):
            raise ValueError("存在未识别的观测标签。")
        if label == "Other":
            continue
        if not groups or groups[-1][0] != label:
            groups.append((label, []))
        groups[-1][1].append(entry)
    context = payload.get("context") or {}
    simulated = isinstance(context, dict) and context.get("observation_provenance") == "SIMULATED"
    return path, session_id, version, groups, simulated


def find_cycles(path: str | Path) -> list[Cycle]:
    """Find adjacent OFF/ON/OFF runs in a finished observation."""
    path, session_id, version, groups, simulated = _manifest_groups(path)
    cycles = [Cycle(path, session_id, version, tuple(tuple(rows) for _, rows in triple), simulated)
              for triple in zip(groups, groups[1:], groups[2:])
              if tuple(role for role, _ in triple) == (OFF, ON, OFF)]
    if not cycles:
        raise ValueError("在同一会话内按‘Reference OFF → Target ON → Reference OFF’记录三组谱。")
    return cycles


@dataclass
class _Group:
    first: float
    last: float
    mid: float
    seconds: float
    frames: int
    exposure: np.ndarray
    power_sum: np.ndarray
    raw_exposure: np.ndarray
    raw_sum: np.ndarray
    pointing: dict | None

    def merge(self, other: _Group):
        if other.first < self.first or other.mid < self.mid:
            raise ValueError("接收时间顺序与清单不一致。")
        elapsed = self.seconds + other.seconds
        self.mid += (other.mid - self.mid) * (other.seconds / elapsed)
        self.last = max(self.last, other.last)
        self.seconds = elapsed
        self.frames += other.frames
        self.exposure += other.exposure
        self.power_sum += other.power_sum
        self.raw_exposure += other.raw_exposure
        self.raw_sum += other.raw_sum


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("分段缺少接收时间。")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("接收时间缺少时区。")
    return stamp.timestamp()


def _divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def _capture_config(context, metadata):
    if not isinstance(context, dict) or not isinstance(context.get("receiver_config"), dict):
        raise ValueError("分段缺少接收机配置。")
    config = dict(context["receiver_config"])
    for field in ("averaging_mode", "intermediate_frames", "dynamic_groups"):
        config.pop(field, None)
    config["power_unit"] = metadata.get("power_unit", config.get("power_unit"))
    if not config.get("power_unit") or not config.get("source_mode") or not config.get("sample_rate_hz"):
        raise ValueError("分段缺少接收源、采样率或功率单位。")
    if config.get("agc") or config.get("rtl_agc"):
        raise ValueError("请关闭 AGC，以固定增益采集目标和参考。")
    return config


def _read_segment(cycle, entry, use_clean):
    path = cycle.manifest.parent / entry["file"]
    if path.resolve() != path:
        raise ValueError("分段文件指向会话目录以外。")
    with np.load(path, allow_pickle=False) as data:
        if sum(member.file_size for member in data.zip.infolist()) > 32 * 1024 * 1024:
            raise ValueError("分段文件超过支持的谱尺寸。")
        meta = json.loads(str(data["metadata_json"].item()))
        frequency = np.asarray(data["frequency_mhz"], dtype=np.float64)
        raw_mean = np.asarray(data["mean_power_linear"], dtype=np.float64)
        raw_exposure = np.asarray(data["finite_raw_exposure_seconds"], dtype=np.float64)
        if (frequency.ndim != 1 or not 8 <= frequency.size <= 262144
                or raw_mean.shape != frequency.shape or raw_exposure.shape != frequency.shape):
            raise ValueError("频率、功率和逐频道曝光的尺寸不一致。")
        spacing = np.diff(frequency)
        if not np.isfinite(frequency).all() or spacing[0] <= 0 or not np.allclose(spacing, spacing[0], rtol=1e-5, atol=5e-12):
            raise ValueError("分段需要等间距、升序的绝对频率轴。")
        if (meta.get("session_id") != cycle.session_id or meta.get("format_version") != cycle.version
                or meta.get("segment_index") != int(path.stem[8:]) or meta.get("label") != entry["label"]
                or meta.get("missing_analysis_frame_count", 0) or entry.get("missing_analysis_frame_count", 0)
                or meta.get("effective_seconds") != entry.get("effective_seconds")
                or meta.get("frame_count") != entry.get("frame_count")):
            raise ValueError("分段编号、标签或完整性与会话清单不符。")
        seconds, frames = float(meta["effective_seconds"]), int(meta["frame_count"])
        first, last = _timestamp(meta["first_received_utc"]), _timestamp(meta["last_received_utc"])
        if not math.isfinite(seconds) or seconds <= 0 or frames <= 0 or last < first:
            raise ValueError("分段曝光或接收时间无效。")
        tolerance = max(1e-8, seconds * 1e-8)
        if (not np.isfinite(raw_exposure).all() or np.any(raw_exposure < 0)
                or np.any(raw_exposure > seconds + tolerance)
                or np.any((raw_exposure > 0) & (~np.isfinite(raw_mean) | (raw_mean < 0)))):
            raise ValueError("原始功率或频道曝光无效。")
        raw_sum = np.where(raw_exposure > 0, raw_mean, 0) * raw_exposure
        if use_clean:
            exposure = np.asarray(data["unflagged_exposure_seconds"], dtype=np.float64)
            power_sum = np.asarray(data["unflagged_power_sum_linear_seconds"], dtype=np.float64)
            if (exposure.shape != frequency.shape or power_sum.shape != frequency.shape
                    or not np.isfinite(exposure).all() or not np.isfinite(power_sum).all()
                    or np.any((exposure < 0) | (exposure > raw_exposure + tolerance))
                    or np.any(power_sum < 0) or np.any(power_sum[exposure == 0] != 0)):
                raise ValueError("未标记功率和有效曝光无效。")
        else:
            exposure, power_sum = raw_exposure.copy(), raw_sum.copy()
    first_context, last_context = meta["first_context"], meta["last_context"]
    config = _capture_config(first_context, meta)
    epoch = first_context.get("analysis_epoch")
    if config != _capture_config(last_context, meta) or epoch != last_context.get("analysis_epoch"):
        raise ValueError("分段内部接收配置有变化。")
    center_hz = float(config["center_frequency_hz"])
    center = center_hz / 1e6
    config["center_frequency_hz"] = center_hz
    if not math.isfinite(center) or not frequency[0] <= center <= frequency[-1]:
        raise ValueError("分段调谐中心不在频率轴内。")
    spectrum = _Group(first, last, first + (last - first) / 2, seconds, frames,
                      exposure, power_sum, raw_exposure, raw_sum, first_context.get("pointing"))
    return frequency, config, epoch, spectrum


def _load_groups(cycle, settings, *, split_target=False):
    use_clean = settings.use_clean_power and cycle.version >= 2
    frequency = config = epoch = None
    combined = []
    halves = []
    for role_index, entries in enumerate(cycle.groups):
        # Split the ON time using whole segments. Both halves retain the two OFF references.
        split = None
        if split_target and role_index == 1 and len(entries) >= 2:
            try:
                exposure = np.asarray([row["effective_seconds"] for row in entries], dtype=np.float64)
                if not np.all(np.isfinite(exposure) & (exposure > 0)):
                    raise ValueError("分段曝光无效")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("目标段的有效曝光无效。") from exc
            split = int(np.argmin(np.abs(np.cumsum(exposure)[:-1] - np.sum(exposure) / 2))) + 1
        groups = []
        for index, entry in enumerate(entries):
            try:
                f, cfg, current_epoch, segment = _read_segment(cycle, entry, use_clean)
            except (OSError, KeyError, TypeError, ValueError, BadZipFile, EOFError, AttributeError, OverflowError) as exc:
                raise ValueError(f"{entry['file']} 读取失败 · {exc}") from exc
            if frequency is None:
                frequency, config, epoch = f, cfg, current_epoch
            if epoch != current_epoch or config != cfg or not np.array_equal(frequency, f):
                raise ValueError("同一组 OFF/ON/OFF 跨越了改频、增益或其他采集设置变化。请在相同配置下采齐三组。")
            if index == 0 or index == split:
                groups.append(segment)
            else:
                groups[-1].merge(segment)
        if len(groups) == 2:
            halves = [*groups]
            a, b = groups
            groups = [_Group(a.first, a.last, a.mid, a.seconds, a.frames, a.exposure.copy(), a.power_sum.copy(),
                             a.raw_exposure.copy(), a.raw_sum.copy(), a.pointing)]
            groups[0].merge(b)
        combined.append(groups[0])
    if any(before.mid >= after.mid for before, after in zip(combined, combined[1:])):
        raise ValueError("参考和目标谱的曝光时间不按观测顺序排列。")
    return frequency, config, combined, halves, use_clean


@dataclass(frozen=True)
class Candidate:
    frequency_mhz: float
    width_khz: float
    score: float
    amplitude: float
    peak_bin_fraction: float


def _gaussian(offset_khz, width_khz):
    return np.exp(-4.0 * np.log(2.0) * (offset_khz / width_khz) ** 2)


class _LineWindow:
    def __init__(self, frequency, settings):
        self.frequency = frequency
        self.offset = (frequency - settings.line_center_mhz) * 1000
        self.bin_khz = float(np.median(np.diff(frequency)) * 1000)
        self.half_khz = settings.half_width_khz
        self.in_line = np.abs(self.offset) <= self.half_khz
        if np.count_nonzero(self.in_line) < 3:
            raise ValueError("搜索窗口内频道过少。请缩小 FFT 并道间隔或加宽搜索窗口。")
        self.guard = ((settings.line_center_mhz - settings.half_width_khz / 1000,
                       settings.line_center_mhz + settings.half_width_khz / 1000),)

    def residual(self, ratio):
        good = np.isfinite(ratio) & (ratio > 0)
        if min(np.count_nonzero(good & (self.offset < -self.half_khz)),
               np.count_nonzero(good & (self.offset > self.half_khz))) < 8:
            raise ValueError("保护窗两侧的有效基线频道不足。请缩小搜索半宽或检查带宽和 RFI。")
        db = np.full_like(ratio, np.nan)
        db[good] = 10 * np.log10(ratio[good])
        fit = fit_polynomial_baseline(self.frequency, db, 2, self.guard)
        if fit is None:
            raise ValueError("无法用两侧频道拟合基线。")
        return np.expm1((db - fit) * (np.log(10) / 10))

    def search(self, residual, *, either_sign=False):
        finite = np.isfinite(residual)
        data = np.where(finite, residual, 0.0)
        best = None
        best_projection = -np.inf
        for width in WIDTHS_KHZ:
            n = math.ceil(1.5 * width / self.bin_khz)
            if 2 * n + 1 > data.size or width < 3 * self.bin_khz:
                continue
            template = _gaussian(np.arange(-n, n + 1) * self.bin_khz, width)
            weights = np.convolve(finite.astype(float), template ** 2, mode="same")
            projection = np.convolve(data, template, mode="same")
            response = _divide(projection, np.sqrt(weights))
            covered = weights >= 0.85 * sum(template ** 2)
            # Scores use the spread of filtered neighboring data, including
            # spectral correlation. They are ranking statistics, not sigma probabilities.
            side = np.abs(self.offset) >= self.half_khz + 0.6 * width
            reference = response[covered & side]
            if reference.size < 12:
                continue
            median = np.median(reference)
            sigma = 1.4826 * np.median(np.abs(reference - median))
            if sigma < 1e-10:
                sigma = float(np.std(reference))
            if not math.isfinite(sigma) or sigma < 1e-10:
                continue
            allowed = self.in_line & covered & finite & ((projection > 0) | either_sign)
            if not np.any(allowed):
                continue
            # For choosing a line shape, compare how much residual power each
            # template explains. Then score that fit against the same filter
            # on the sidebands. Different sideband variances alone should not
            # make a broad template the reported line width.
            fit = np.abs(response) if either_sign else response
            idx = int(np.argmax(np.where(allowed, fit, -np.inf)))
            if fit[idx] > best_projection:
                score = (response[idx] - median) / sigma
                best_projection = fit[idx]
                core = np.abs(self.offset-self.offset[idx]) <= width/2
                peak = np.maximum(np.sign(projection[idx]) * data[core], 0)
                fraction = float(np.max(peak) / np.sum(peak)) if np.sum(peak) else 1.0
                best = Candidate(float(self.frequency[idx]), width, float(abs(score) if either_sign else score),
                                 float(projection[idx] / weights[idx]), fraction)
        return best


def _make_grid(frequency, tuning_mhz, settings):
    native_bin = (frequency[1] - frequency[0]) * 1000
    bin_mhz = max(native_bin, settings.bin_khz) / 1000
    edge = float(np.ptp(frequency)) * 0.08
    radius = (settings.half_width_khz + 350) / 1000
    in_band = ((frequency >= frequency[0] + edge) & (frequency <= frequency[-1] - edge)
               & (np.abs(frequency - settings.line_center_mhz) <= radius))
    if not in_band.any():
        raise ValueError("接收频带没有覆盖搜索窗口。")
    anchor = settings.line_center_mhz
    freq = frequency[in_band]
    group = np.floor((freq - anchor) / bin_mhz + 1e-8).astype(int)
    first_group = int(group.min())
    group -= first_group
    size = int(group.max()) + 1
    axis = anchor + (np.arange(first_group, first_group + size) + 0.5) * bin_mhz
    lo, hi = anchor - settings.half_width_khz / 1000, anchor + settings.half_width_khz / 1000
    if axis[0] >= lo or axis[-1] <= hi:
        raise ValueError("搜索窗超出有效通带。请缩小窗口或换一个调谐中心。")
    counts = np.bincount(group, minlength=size)
    dc_bin = np.bincount(group, weights=(np.abs(freq-tuning_mhz) <= settings.dc_khz / 1000), minlength=size) > 0

    def bin_spectra(spectra, *, raw=False):
        spectra = [(g.raw_sum, g.raw_exposure, g.seconds) if raw else (g.power_sum, g.exposure, g.seconds)
                   for g in spectra]
        channel_data = [_divide(total[in_band], exposure[in_band]) for total, exposure, _ in spectra]
        valid = np.logical_and.reduce([np.isfinite(y) & (y > 0) & (exposure[in_band] >= MIN_EXPOSURE_FRACTION * seconds)
                                       for y, (_, exposure, seconds) in zip(channel_data, spectra)])
        covered = np.bincount(group[valid], minlength=size)
        good = ~dc_bin & (covered > 0) & (covered >= 0.75 * counts)
        return np.asarray([_divide(np.bincount(group[valid], weights=y[valid], minlength=size),
                                   np.where(good, covered, 0)) for y in channel_data])

    return _LineWindow(axis, settings), bin_spectra


def _target_ratio(spectra, before, target, after):
    ratio = (target.mid - before.mid) / (after.mid - before.mid)
    background = spectra[0] + ratio * (spectra[2] - spectra[0])
    return _divide(spectra[1], background)


@dataclass(frozen=True)
class LivePreview:
    effective_seconds: tuple[float, float, float]
    frequency_mhz: np.ndarray | None
    target_difference: np.ndarray | None
    off_difference: np.ndarray | None
    simulated: bool


def check_live_setup(frequency, config, settings):
    if config.get('agc') or config.get('rtl_agc'):
        raise ValueError('请关闭 AGC，以固定增益采集目标和参考。')
    _make_grid(frequency, config['center_frequency_hz'] / 1e6, settings)


def live_preview(path: str | Path, settings=Settings(), *, manifest=None) -> LivePreview:
    """Reduce committed segments from one live OFF/ON/OFF observation."""
    path, session, version, entries, simulated = _manifest_groups(path, live=True, manifest=manifest)
    if tuple(label for label, _ in entries) != (OFF, ON, OFF)[:len(entries)]:
        raise ValueError("实时氢线需要依次采集参考、目标和第二段参考。")
    if not entries:
        return LivePreview((0., 0., 0.), None, None, None, simulated)
    cycle = Cycle(path, session, version, tuple(tuple(rows) for _, rows in entries), simulated)
    frequency, config, groups, _, _ = _load_groups(cycle, settings)
    exposure = tuple(group.seconds for group in groups) + (0.,) * (3 - len(groups))
    if len(groups) == 1:
        return LivePreview(exposure, None, None, None, simulated)
    window, bins = _make_grid(frequency, config["center_frequency_hz"] / 1e6, settings)
    spectra = bins(groups)
    if len(groups) == 2:
        target_ratio = _divide(spectra[1], spectra[0])
        off_difference = None
    else:
        target_ratio = _target_ratio(spectra, *groups)
        off_difference = _divide(spectra[2], spectra[0]) - 1
    return LivePreview(exposure, window.frequency, target_ratio - 1, off_difference, simulated)


@dataclass
class Result:
    cycle: Cycle
    config: dict
    frequency_mhz: np.ndarray
    raw_power: np.ndarray
    corrected: np.ndarray
    off_difference: np.ndarray
    split_residuals: list[np.ndarray]
    candidate: Candidate | None
    off_candidate: Candidate | None
    split_candidates: list[Candidate | None]
    exposure_seconds: tuple[float, ...]
    frame_counts: tuple[int, ...]
    mid_epoch_seconds: tuple[float, ...]
    time_span: tuple[float, float]
    pointing: tuple[dict | None, ...]
    coverage: float
    off_gain_change: float
    off_sideband_rms: float
    cleaned: bool
    target_ratio: np.ndarray
    off_ratio: np.ndarray


def evaluate(cycle, settings):
    frequency, config, groups, halves, cleaned = _load_groups(cycle, settings, split_target=True)
    window, bins = _make_grid(frequency, config["center_frequency_hz"] / 1e6, settings)
    axis = window.frequency
    spectra = bins(groups)
    raw_ratio = _target_ratio(spectra, *groups)
    off_ratio = _divide(spectra[2], spectra[0])
    residual = window.residual(raw_ratio)
    off = window.residual(off_ratio)
    line = window.in_line
    off_side = off[(~line) & np.isfinite(off)]
    split_residuals = []
    split_candidates = []
    for half in halves:
        try:
            half_ratio = _target_ratio(bins([groups[0], half, groups[2]]), groups[0], half, groups[2])
            half_residual = window.residual(half_ratio)
            split_residuals.append(half_residual)
            split_candidates.append(window.search(half_residual))
        except ValueError:
            # The combined scan may have usable sidebands even when a half does not.
            split_residuals.append(np.full_like(axis, np.nan))
            split_candidates.append(None)
    return Result(cycle, config, axis, bins(groups, raw=True), residual, off, split_residuals,
                  window.search(residual), window.search(off, either_sign=True), split_candidates,
                  tuple(g.seconds for g in groups), tuple(g.frames for g in groups),
                  tuple(g.mid for g in groups), (groups[0].first, groups[2].last),
                  tuple(g.pointing for g in groups),
                  float(np.isfinite(residual[line]).mean()), float(np.nanmedian(off_ratio[~line]) - 1),
                  float(np.sqrt(np.mean(off_side ** 2))), cleaned, raw_ratio, off_ratio)


def _same_config(a, b, *, allow_retune=False):
    def comparable(config):
        common = dict(config)
        if allow_retune:
            common.pop("center_frequency_hz", None)
        if isinstance(common.get("radio_metadata"), dict):
            radio = dict(common["radio_metadata"])
            radio.pop("session", None)
            if allow_retune:
                radio.pop("center_hz", None)
            common["radio_metadata"] = radio
        return common
    return comparable(a) == comparable(b)


def _agree(a, b, bin_khz):
    return (a is not None and b is not None
            and abs(a.frequency_mhz-b.frequency_mhz)*1000 <= max(2*bin_khz, 0.25*min(a.width_khz, b.width_khz)))


def _injection_recovery(inputs, settings, screen_score):
    results = []
    rng = np.random.default_rng(214052)
    for width in WIDTHS_KHZ:
        for db in INJECTIONS_DB:
            amplitude = np.expm1(db * (np.log(10) / 10))
            successes = 0
            responses = []
            errors_khz = []
            for axis, ratio in inputs:
                window = _LineWindow(axis, settings)
                original = window.residual(ratio)
                previous = window.search(original)
                inner = np.abs(window.offset) <= settings.half_width_khz - width / 2
                good = inner & np.isfinite(ratio)
                # Eligible centers must retain most of the injected line around DC and RFI gaps.
                centers = []
                for index in np.flatnonzero(good):
                    template = _gaussian((axis-axis[index])*1000, width)
                    if np.sum(template[good] ** 2) < 0.85 * np.sum(template ** 2):
                        continue
                    near_previous = (previous is not None and previous.score >= screen_score
                                     and abs(axis[index]-previous.frequency_mhz) * 1000 < width / 2)
                    if not near_previous:
                        centers.append(index)
                for index in rng.choice(centers, min(3, len(centers)), replace=False):
                    template = _gaussian((axis-axis[index])*1000, width)
                    injected = window.residual(ratio + amplitude * template)
                    measured = window.search(injected)
                    valid = np.isfinite(original) & np.isfinite(injected)
                    responses.append(float(template[valid] @ (injected[valid]-original[valid]) /
                                           (amplitude * np.sum(template[valid] ** 2))))
                    if _passes(measured, screen_score):
                        error = (measured.frequency_mhz-axis[index])*1000
                        if abs(error) <= max(2*window.bin_khz, width/4):
                            successes += 1
                            errors_khz.append(float(error))
            results.append(dict(width_khz=width, input_peak_db=db, recovered=successes, trials=len(responses),
                                median_amplitude_fraction=float(np.median(responses)) if responses else None,
                                median_abs_peak_error_khz=float(np.median(np.abs(errors_khz))) if errors_khz else None))
    return results


@dataclass
class Report:
    settings: Settings
    main: Result
    repeat: Result | None
    blank_results: list[dict]
    incomplete_controls: list[str]
    injections: list[dict]
    injection_basis: str
    verdict: str
    repeat_agrees: bool | None
    split_agrees: bool | None
    blank_exceedances: int | None
    empirical_tail: float | None
    screening_score: float
    retune_status: str | None
    retune_delta_hz: float | None

    def payload(self):
        def series(values):
            return np.where(np.isfinite(values), values, None).tolist()

        def row(result):
            if result is None:
                return None
            c = result.cycle
            return dict(manifest=str(c.manifest), session_id=c.session_id, archive_version=c.version,
                        segments=[[entry["file"] for entry in group] for group in c.groups],
                        input_provenance="SIMULATED" if c.simulated else "observation_archive",
                        config=result.config, exposure_seconds=result.exposure_seconds, frame_counts=result.frame_counts,
                        mid_epoch_seconds=result.mid_epoch_seconds, time_span_epoch_seconds=result.time_span,
                        pointing=result.pointing, clean_power=result.cleaned,
                        frequency_mhz=result.frequency_mhz.tolist(), raw_power_linear=series(result.raw_power),
                        on_over_interpolated_off=series(result.target_ratio), off_after_over_before=series(result.off_ratio),
                        on_residual_fraction=series(result.corrected), off_residual_fraction=series(result.off_difference),
                        split_on_residuals=[series(x) for x in result.split_residuals],
                        full_window_coverage=result.coverage, off_gain_change=result.off_gain_change,
                        off_sideband_rms=result.off_sideband_rms,
                        candidate=asdict(result.candidate) if result.candidate else None,
                        off_candidate=asdict(result.off_candidate) if result.off_candidate else None,
                        split_candidates=[asdict(x) if x else None for x in result.split_candidates])

        return dict(format="rtl_sdr_hi_line_validation", format_version=1, verdict=self.verdict,
                    frequency_frame="observed_rf_uncorrected", settings=asdict(self.settings),
                    target=row(self.main), repeat=row(self.repeat), repeat_agrees=self.repeat_agrees,
                    retune=dict(status=self.retune_status, delta_hz=self.retune_delta_hz),
                    split_agrees=self.split_agrees, blank_results=self.blank_results, control_issues=self.incomplete_controls,
                    blank_exceedances=self.blank_exceedances, empirical_rank_tail=self.empirical_tail,
                    screening_score=self.screening_score, injection_basis=self.injection_basis, injections=self.injections)


def _overlap(a, b):
    return max(a.time_span[0], b.time_span[0]) < min(a.time_span[1], b.time_span[1])


def _passes(candidate, threshold):
    return (candidate is not None and candidate.score >= threshold
            and candidate.peak_bin_fraction <= MAX_PEAK_BIN_FRACTION)


def _reference_conflict(result, bin_khz):
    ref = result.off_candidate
    return (ref is not None and ref.score >= SCREEN_SCORE
            and _agree(ref, result.candidate, bin_khz))


def validate(main_cycle, settings=Settings(), *, repeat_cycle=None, controls=()):
    main = evaluate(main_cycle, settings)
    repeat = None
    problems = []
    used = main_cycle.segment_keys
    if repeat_cycle is not None:
        if used & repeat_cycle.segment_keys:
            raise ValueError("复测与主测重复使用了同一批分段。")
        repeat = evaluate(repeat_cycle, settings)
        if _overlap(main, repeat):
            raise ValueError("主测和复测的接收时间重叠。")
        if main.cleaned != repeat.cleaned or not _same_config(main.config, repeat.config, allow_retune=True):
            raise ValueError("复测的接收源、增益、采样率、FFT 或 RFI 配置与主测不兼容。")
        used |= repeat_cycle.segment_keys

    blank_results, injection_inputs = [], []
    observed_spans = [main.time_span] if repeat is None else [main.time_span, repeat.time_span]
    for path in dict.fromkeys(controls):
        try:
            cycles = find_cycles(path)
        except (OSError, ValueError) as exc:
            problems.append(f"{Path(path).parent.name} · {exc}")
            continue
        for cycle in cycles:
            try:
                if used & cycle.segment_keys:
                    raise ValueError("与已使用的观测共享分段")
                blank = evaluate(cycle, settings)
                if any(max(blank.time_span[0], start) < min(blank.time_span[1], end)
                       for start, end in observed_spans):
                    raise ValueError("空白观测与其他观测的接收时间重叠")
                if blank.cleaned != main.cleaned or not _same_config(main.config, blank.config):
                    raise ValueError("空白观测的接收配置须与主测相同")
                if (blank.coverage < MIN_LINE_COVERAGE or blank.candidate is None
                        or not all(0.5 <= b/a <= 2.0 for a, b in zip(main.exposure_seconds, blank.exposure_seconds))):
                    raise ValueError("空白观测的搜索覆盖或有效曝光与主测相差过大")
            except (OSError, ValueError) as exc:
                problems.append(f"{Path(path).parent.name} · {exc}")
                continue
            used |= cycle.segment_keys
            observed_spans.append(blank.time_span)
            blank_results.append(dict(manifest=str(path), cycle=cycle.caption, candidate=asdict(blank.candidate)))
            if len(injection_inputs) < 4:
                injection_inputs.append((blank.frequency_mhz, blank.target_ratio))

    blank_scores = np.asarray([row["candidate"]["score"] for row in blank_results])
    exceedances = tail = None
    if blank_scores.size and main.candidate is not None:
        exceedances = int(np.count_nonzero(blank_scores >= main.candidate.score))
        tail = (exceedances + 1) / (len(blank_scores) + 1)
    threshold = max(SCREEN_SCORE, float(np.quantile(blank_scores, .95))) if blank_scores.size >= 19 else SCREEN_SCORE
    injection_basis = f"{len(injection_inputs)} 组空白观测" if injection_inputs else "前后 OFF 比值演练"
    inputs = injection_inputs or [(main.frequency_mhz, main.off_ratio)]
    injections = _injection_recovery(inputs, settings, threshold)
    bin_khz = max(float(np.median(np.diff(main.frequency_mhz))) * 1000, settings.bin_khz)
    split_agrees = None
    if main.split_candidates:
        split_agrees = all(_passes(c, 2.5) and _agree(main.candidate, c, bin_khz)
                           for c in main.split_candidates)
    repeat_agrees = None
    if repeat is not None:
        repeat_agrees = (not _reference_conflict(repeat, bin_khz)
                         and repeat.coverage >= MIN_LINE_COVERAGE and _passes(repeat.candidate, SCREEN_SCORE)
                         and _agree(main.candidate, repeat.candidate, bin_khz))
    retune_status = retune_delta_hz = None
    if repeat is not None:
        retune_delta_hz = abs(repeat.config["center_frequency_hz"] - main.config["center_frequency_hz"])
        min_shift_hz = max(50_000., 4_000. * bin_khz, 2_000. * settings.dc_khz)
        if retune_delta_hz == 0:
            retune_status = "same_tuning"
        elif retune_delta_hz < min_shift_hz:
            retune_status = "shift_too_small"
        else:
            main_usable = (main.coverage >= MIN_LINE_COVERAGE and _passes(main.candidate, threshold)
                           and not _reference_conflict(main, bin_khz))
            retune_status = "agrees" if main_usable and repeat_agrees else "inconsistent"
    candidate = main.candidate
    if main.coverage < MIN_LINE_COVERAGE or candidate is None:
        verdict = "频窗覆盖或噪声样本不足"
    elif candidate.score >= SCREEN_SCORE and candidate.peak_bin_fraction > MAX_PEAK_BIN_FRACTION:
        verdict = "候选集中在一个频道，先查窄带干扰"
    elif _reference_conflict(main, bin_khz):
        verdict = "目标与参考差出现相近的宽峰，先检查背景"
    elif candidate.score >= SCREEN_SCORE and exceedances:
        verdict = "空白观测出现同等或更强的候选"
    elif candidate.score < threshold:
        verdict = "本组未找到足够强的宽线候选"
    elif repeat_agrees is False or split_agrees is False:
        verdict = "找到宽线，前后组或独立复测一致性不足"
    elif repeat_agrees is True:
        verdict = "宽线在独立复测中重现，待核天区与干扰"
    else:
        verdict = "找到宽线候选，待独立复测"
    return Report(settings, main, repeat, blank_results, problems, injections, injection_basis,
                  verdict, repeat_agrees, split_agrees, exceedances, tail, threshold,
                  retune_status, retune_delta_hz)
