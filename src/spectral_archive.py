"""Asynchronous, time-segmented archives of unmodified linear PSD."""

from __future__ import annotations

from copy import deepcopy
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import queue
import threading
import time
import uuid

import numpy as np


MIN_SEGMENT_SECONDS = 1.0
MAX_SEGMENT_SECONDS = 3600.0
DEFAULT_QUEUE_FRAMES = 1024
MAX_QUEUED_ARRAY_BYTES = 64 * 1024 * 1024
FORMAT_VERSION = 2
DEFAULT_GAP_SPLIT_SECONDS = 2.0


def _publish_file(temporary, destination):
    # Windows can briefly deny replacement while another process scans or
    # opens a file. Keep it atomic and bound the delay on the writer thread.
    for delay in (0.01, 0.02, 0.04, 0.08, None):
        try:
            os.replace(temporary, destination)
            return
        except PermissionError as exc:
            if delay is None or getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(delay)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _pointing_coordinates(value):
    if not isinstance(value, dict):
        return None
    try:
        az, el = float(value['az_deg']), float(value['el_deg'])
    except (KeyError, TypeError, ValueError):
        return None
    return (az, el) if math.isfinite(az) and math.isfinite(el) else None


def _pointing_changed(previous, current, threshold_deg=0.25):
    old = _pointing_coordinates(previous)
    new = _pointing_coordinates(current)
    if old is None or new is None:
        return old != new
    if previous.get('target') != current.get('target'):
        return True
    if old == new:
        return False
    old_az, old_el = old
    new_az, new_el = new
    az_delta = math.radians((new_az - old_az + 180.0) % 360.0 - 180.0)
    old_el_rad, new_el_rad = math.radians(old_el), math.radians(new_el)
    cosine = (math.sin(old_el_rad) * math.sin(new_el_rad)
              + math.cos(old_el_rad) * math.cos(new_el_rad) * math.cos(az_delta))
    separation = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return separation >= threshold_deg


class SpectralArchive:
    """Write one independently averaged spectrum per effective-time segment.

    A bounded queue holds published FFT frames. The worker accumulates power,
    compresses segments and commits their files. Overflow closes intake and
    preserves the frames already queued in an incomplete session.
    """

    def __init__(
        self,
        output_root: str | Path,
        interval_seconds: float,
        context: dict,
        *,
        queue_frames: int = DEFAULT_QUEUE_FRAMES,
        gap_split_seconds: float = DEFAULT_GAP_SPLIT_SECONDS,
    ) -> None:
        interval = float(interval_seconds)
        if not np.isfinite(interval) or not MIN_SEGMENT_SECONDS <= interval <= MAX_SEGMENT_SECONDS:
            raise ValueError('分段时长必须在 1 到 3600 秒之间')
        if int(queue_frames) <= 0:
            raise ValueError('分段存档队列必须大于 0')

        self.interval_seconds = interval
        self.gap_split_seconds = max(0.0, float(gap_split_seconds))
        self.created_monotonic = time.monotonic()
        self.created_utc = datetime.now(timezone.utc)
        self.session_id = self.created_utc.strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:10]
        self.session_path = Path(output_root) / self.session_id
        self.session_path.mkdir(parents=True, exist_ok=False)
        self.manifest_path = self.session_path / 'manifest.json'
        self._context = _json_safe(context)
        self._queue = queue.Queue(maxsize=int(queue_frames))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = 'recording'
        self._error = None
        self._segment_count = 0
        self._current_seconds = 0.0
        self._queued_array_bytes = 0
        self._stop_reason = None
        self._manifest = {
            'format': 'rtl_sdr_spectral_archive',
            'format_version': FORMAT_VERSION,
            'session_id': self.session_id,
            'state': 'recording',
            'created_utc': self.created_utc.isoformat().replace('+00:00', 'Z'),
            'finished_utc': None,
            'target_segment_seconds': self.interval_seconds,
            'spectrum_statistic': 'exposure_weighted_mean_of_raw_linear_periodograms',
            'rfi_policy': 'store_raw_mean_and_unflagged_linear_power_and_exposure',
            'context': self._context,
            'segments': [],
        }
        self._last_frame_id = self._context.get('analysis_frame_serial')
        if not isinstance(self._last_frame_id, int):
            self._last_frame_id = None
        self._write_manifest()
        self._segment = None
        self._last_receive_end = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name='spectral-segment-archive'
        )
        self._thread.start()

    @property
    def accepting(self) -> bool:
        with self._lock:
            return self._state == 'recording' and not self._stop.is_set()

    @property
    def status(self) -> dict:
        with self._lock:
            return {
                'state': self._state,
                'path': str(self.session_path),
                'segments': self._segment_count,
                'current_effective_seconds': self._current_seconds,
                'queued_frames': self._queue.qsize(),
                'queue_capacity_frames': self._queue.maxsize,
                'stop_reason': self._stop_reason,
                'error': self._error,
            }

    def manifest_snapshot(self):
        """Return the last published manifest without opening the file mid-replace."""
        with self._lock:
            manifest = self._published_manifest
        return deepcopy(manifest)

    def add_frame(
        self,
        frequency_mhz,
        power_db,
        frame_seconds: float,
        *,
        rfi_valid_mask=None,
        receive_begin_monotonic: float | None = None,
        receive_end_monotonic: float | None = None,
        discontinuity: bool = False,
        split_on_discontinuity: bool = True,
        analysis_frame_id: int | None = None,
        context: dict | None = None,
        label: str = 'Target ON',
        copy_arrays: bool = True,
    ) -> bool:
        """Submit a spectrum without waiting for disk. Borrowed arrays and context
        must remain immutable after publication by the FFT worker.
        """
        if not self.accepting:
            return False
        seconds = float(frame_seconds)
        frequency = np.asarray(frequency_mhz, dtype=np.float64)
        power = np.asarray(power_db, dtype=np.float32)
        if not (math.isfinite(seconds) and seconds > 0 and frequency.ndim == 1
                and power.shape == frequency.shape and frequency.size):
            self._fail('invalid FFT frame duration or spectrum shape')
            return False
        mask = None if rfi_valid_mask is None else np.asarray(rfi_valid_mask, dtype=bool)
        if mask is not None and mask.shape != power.shape:
            self._fail('invalid FFT frame RFI mask shape')
            return False
        if copy_arrays:
            frequency, power = frequency.copy(), power.copy()
            mask = mask.copy() if mask is not None else None
            context = _json_safe(context or {})
        array_bytes = frequency.nbytes + power.nbytes + (mask.nbytes if mask is not None else 0)
        item = {
            'frequency_mhz': frequency,
            'power_db': power,
            'frame_seconds': seconds,
            'rfi_valid_mask': mask,
            'receive_begin_monotonic': receive_begin_monotonic,
            'receive_end_monotonic': receive_end_monotonic,
            'discontinuity': bool(discontinuity),
            'split_on_discontinuity': bool(split_on_discontinuity),
            'analysis_frame_id': int(analysis_frame_id) if analysis_frame_id is not None else None,
            'submitted_utc': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
            'context': context or {},
            'label': str(label)[:120],
            'array_bytes': array_bytes,
        }
        with self._lock:
            # Intake and stop share this lock. No put can race the writer's
            # final empty-queue check after stop has closed intake.
            if self._state != 'recording':
                return False
            if self._queued_array_bytes + array_bytes <= MAX_QUEUED_ARRAY_BYTES:
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    pass
                else:
                    self._queued_array_bytes += array_bytes
                    return True
            self._record_error('spectral archive queue full; session is incomplete')
            self._state = 'stopping'
            self._stop_reason = 'queue_overflow'
            self._stop.set()
            return False

    def stop(self, reason: str = 'manual_stop', *, wait: bool = False, timeout: float = 5.0) -> None:
        with self._lock:
            if self._state == 'recording':
                self._state = 'stopping'
                self._stop_reason = str(reason)[:120]
                self._stop.set()
        if wait and threading.current_thread() is not self._thread:
            self._thread.join(max(0.0, float(timeout)))

    def _record_error(self, reason):
        # The caller holds _lock.
        reason = str(reason)[:512]
        if self._error is None:
            self._error = reason
        elif reason not in self._error:
            self._error = (self._error + '; ' + reason)[:1024]

    def mark_incomplete(self, reason: str) -> None:
        """Preserve observations while preventing a clean-session claim."""
        with self._lock:
            if self._state == 'recording':
                self._record_error(reason)

    def _fail(self, message: str) -> None:
        with self._lock:
            self._record_error(message)
            self._state = 'stopping'
            if self._stop_reason is None:
                self._stop_reason = 'archive_error'
            self._stop.set()

    def _utc_for_monotonic(self, marker, fallback):
        if marker is None:
            return fallback
        try:
            stamp = self.created_utc + timedelta(seconds=float(marker) - self.created_monotonic)
            return stamp.isoformat().replace('+00:00', 'Z')
        except (TypeError, ValueError, OverflowError):
            return fallback

    def _new_segment(self, item, gap_before_seconds=0.0):
        size = item['frequency_mhz'].size
        self._segment = {
            'frequency_mhz': item['frequency_mhz'],
            'power_sum': np.zeros(size, dtype=np.float64),
            'finite_raw_exposure_seconds': np.zeros(size, dtype=np.float64),
            'unflagged_power_sum_linear_seconds': np.zeros(size, dtype=np.float64),
            'unflagged_exposure_seconds': np.zeros(size, dtype=np.float64),
            'rfi_flagged_frame_count': np.zeros(size, dtype=np.uint32),
            'rfi_flagged_exposure_seconds': np.zeros(size, dtype=np.float64),
            'effective_seconds': 0.0,
            'frame_count': 0,
            'label': item['label'],
            'first_context': item['context'],
            'last_context': item['context'],
            'first_received_utc': self._utc_for_monotonic(
                item['receive_begin_monotonic'], item['submitted_utc']),
            'last_received_utc': self._utc_for_monotonic(
                item['receive_end_monotonic'], item['submitted_utc']),
            'gap_before_seconds': float(gap_before_seconds),
            'discontinuity_before': bool(item.get('discontinuity', False)),
            'discontinuity_frame_count': 0,
            'first_analysis_frame_id': item['analysis_frame_id'],
            'last_analysis_frame_id': item['analysis_frame_id'],
            'missing_analysis_frame_count': 0,
            'started_monotonic': item['receive_begin_monotonic'],
        }

    def _consume(self, item):
        frequency = item['frequency_mhz']
        if (self._segment is None or frequency is not self._segment['frequency_mhz']) and not np.isfinite(frequency).all():
            self._fail('invalid FFT frequency axis')
            return
        frame_id = item['analysis_frame_id']
        if frame_id is not None:
            expected = (self._last_frame_id + 1) if self._last_frame_id is not None else frame_id
            if frame_id > expected:
                missing = frame_id - expected
                if self._segment is not None:
                    self._segment['missing_analysis_frame_count'] += missing
                    self._flush_segment('missing_analysis_frames')
                self._fail(f'missing {missing} analysis FFT frame(s) before frame {frame_id}')
            elif frame_id < expected:
                self._fail(f'out-of-order analysis FFT frame {frame_id}; expected {expected}')
                return
            self._last_frame_id = frame_id
        begin = item['receive_begin_monotonic']
        gap = (max(0.0, float(begin) - self._last_receive_end)
               if begin is not None and self._last_receive_end is not None else 0.0)
        current = self._segment
        if current is not None:
            same_frequency = (current['frequency_mhz'] is frequency
                              or np.array_equal(current['frequency_mhz'], frequency))
            first_context = current['first_context']
            context = item['context']
            same_config = (first_context.get('analysis_epoch') == context.get('analysis_epoch')
                           and first_context.get('receiver_config') == context.get('receiver_config'))
            point_changed = _pointing_changed(
                current['first_context'].get('pointing'), item['context'].get('pointing'))
            reason = ('input_discontinuity' if item['discontinuity'] and item['split_on_discontinuity'] else
                      'input_gap' if gap > self.gap_split_seconds else
                      'label_changed' if current['label'] != item['label'] else
                      'pointing_changed' if point_changed else
                      'configuration_changed' if not same_config or not same_frequency else None)
            if reason:
                self._flush_segment(reason)

        if self._segment is None:
            self._new_segment(item, gap if gap > self.gap_split_seconds else 0.0)
        segment = self._segment
        values = item['power_db'].astype(np.float64, copy=False)
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            linear = np.power(10.0, values / 10.0)
        seconds = item['frame_seconds']
        valid = np.isfinite(linear)
        linear *= seconds
        raw_sum = segment['power_sum']
        raw_exposure = segment['finite_raw_exposure_seconds']
        np.add(raw_sum, linear, out=raw_sum, where=valid)
        np.add(raw_exposure, seconds, out=raw_exposure, where=valid)
        mask = item['rfi_valid_mask']
        if mask is not None:
            flagged = ~mask
            flags = segment['rfi_flagged_frame_count']
            flags_seconds = segment['rfi_flagged_exposure_seconds']
            np.add(flags, 1, out=flags, where=flagged)
            np.add(flags_seconds, seconds, out=flags_seconds, where=flagged)
            valid &= mask
        clean_sum = segment['unflagged_power_sum_linear_seconds']
        clean_exposure = segment['unflagged_exposure_seconds']
        np.add(clean_sum, linear, out=clean_sum, where=valid)
        np.add(clean_exposure, seconds, out=clean_exposure, where=valid)
        segment['effective_seconds'] += seconds
        segment['frame_count'] += 1
        segment['discontinuity_frame_count'] += int(item['discontinuity'])
        segment['last_context'] = item['context']
        segment['last_analysis_frame_id'] = frame_id
        segment['last_received_utc'] = self._utc_for_monotonic(
            item['receive_end_monotonic'], item['submitted_utc'])
        with self._lock:
            self._current_seconds = segment['effective_seconds']
        self._last_receive_end = item['receive_end_monotonic']
        tolerance = max(1.0e-9, self.interval_seconds * 1.0e-12)
        if segment['effective_seconds'] >= self.interval_seconds - tolerance:
            self._flush_segment('interval_elapsed')

    def _flush_segment(self, reason):
        segment = self._segment
        if segment is None:
            return
        mean = np.full(segment['power_sum'].shape, np.nan, dtype=np.float64)
        np.divide(segment['power_sum'], segment['finite_raw_exposure_seconds'], out=mean,
                  where=segment['finite_raw_exposure_seconds'] > 0.0)
        index = self._segment_count + 1
        name = f'segment_{index:06d}.npz'
        path = self.session_path / name
        metadata = {
            'format_version': FORMAT_VERSION,
            'session_id': self.session_id,
            'segment_index': index,
            'label': segment['label'],
            'complete': reason == 'interval_elapsed',
            'boundary_reason': reason,
            'target_effective_seconds': self.interval_seconds,
            'effective_seconds': segment['effective_seconds'],
            'frame_count': segment['frame_count'],
            'first_received_utc': segment['first_received_utc'],
            'last_received_utc': segment['last_received_utc'],
            'gap_before_seconds': segment['gap_before_seconds'],
            'discontinuity_before': segment['discontinuity_before'],
            'discontinuity_frame_count': segment['discontinuity_frame_count'],
            'first_analysis_frame_id': segment['first_analysis_frame_id'],
            'last_analysis_frame_id': segment['last_analysis_frame_id'],
            'missing_analysis_frame_count': segment['missing_analysis_frame_count'],
            'first_context': segment['first_context'],
            'last_context': segment['last_context'],
            'spectrum_statistic': 'exposure_weighted_mean_of_raw_linear_periodograms',
            'power_unit': (segment['first_context'].get('receiver_config') or {}).get('power_unit', 'dBFS/Hz'),
            'rfi_policy': 'raw mean and unflagged linear power sum and exposure are retained',
        }
        temporary = path.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(
                stream,
                frequency_mhz=segment['frequency_mhz'],
                mean_power_linear=mean,
                finite_raw_exposure_seconds=segment['finite_raw_exposure_seconds'],
                rfi_flagged_frame_count=segment['rfi_flagged_frame_count'],
                rfi_flagged_exposure_seconds=segment['rfi_flagged_exposure_seconds'],
                unflagged_power_sum_linear_seconds=segment['unflagged_power_sum_linear_seconds'],
                unflagged_exposure_seconds=segment['unflagged_exposure_seconds'],
                metadata_json=np.asarray(json.dumps(_json_safe(metadata), ensure_ascii=False, separators=(',', ':'))),
            )
            stream.flush()
            os.fsync(stream.fileno())
        _publish_file(temporary, path)
        self._segment = None
        entry = {
            'file': name,
            'label': segment['label'],
            'complete': metadata['complete'],
            'boundary_reason': reason,
            'frame_count': segment['frame_count'],
            'effective_seconds': segment['effective_seconds'],
            'first_received_utc': segment['first_received_utc'],
            'last_received_utc': segment['last_received_utc'],
            'first_analysis_frame_id': segment['first_analysis_frame_id'],
            'last_analysis_frame_id': segment['last_analysis_frame_id'],
            'missing_analysis_frame_count': segment['missing_analysis_frame_count'],
        }
        self._manifest['segments'].append(entry)
        self._write_manifest()
        with self._lock:
            self._current_seconds = 0.0

    def _write_manifest(self):
        temporary = self.manifest_path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(_json_safe(self._manifest), stream, ensure_ascii=False,
                      allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        _publish_file(temporary, self.manifest_path)
        snapshot = dict(self._manifest, segments=self._manifest['segments'].copy())
        with self._lock:
            self._published_manifest = snapshot
            self._segment_count = len(snapshot['segments'])

    def _run(self):
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                with self._lock:
                    self._queued_array_bytes -= item['array_bytes']
                self._consume(item)
            status = self.status
            self._flush_segment('incomplete_session' if status['error'] else status['stop_reason'])
        except Exception as exc:
            # Stop on a write error. In particular, a committed NPZ must never
            # be replaced by a different segment if publishing its entry failed.
            self._fail(f'{type(exc).__name__}: {exc}')
        finally:
            self._segment = None
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            status = self.status
            self._manifest['state'] = 'incomplete' if status['error'] else 'stopped'
            self._manifest['stop_reason'] = status['stop_reason']
            self._manifest['finished_utc'] = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
            if status['error']:
                self._manifest['error'] = status['error']
            try:
                self._write_manifest()
            except Exception as exc:
                self._fail(f'final manifest write failed: {type(exc).__name__}: {exc}')
            finally:
                with self._lock:
                    self._state = 'incomplete' if self._error else 'stopped'
                    self._current_seconds = 0.0
                    self._queued_array_bytes = 0
