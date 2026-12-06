"""Run the F:\\RSP1 C++ capture engine; stdout carries framed IQ, stderr diagnostics."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass,field
import os
from pathlib import Path
import queue
import re
import struct
import subprocess
import threading
import time
import uuid

import numpy as np

from app_settings import application_directory, resource_path
from rsp1_receiver import Rsp1Receiver, sdruno_rate_plan
from rtl_sdr_receiver import enqueue_latest

_HEADER = struct.Struct('<4sIIIQ')
_APP_BATCH_SAMPLES = 32768
_PIPE_BUFFER_BYTES = 256 * 1024


@dataclass(frozen=True)
class NativeIQBlock:
    i: np.ndarray
    q: np.ndarray
    first_sample: int
    discontinuity: bool = False
    received_begin: float = field(default_factory=time.monotonic)
    received_end: float = field(default_factory=time.monotonic)


def _read_exact(stream, count: int, allow_eof: bool = False) -> bytes | None:
    parts = bytearray()
    while len(parts) < count:
        part = stream.read(count-len(parts))
        if not part:
            if allow_eof and not parts:
                return None
            raise EOFError('native IQ packet was truncated')
        parts.extend(part)
    return bytes(parts)


def read_iq_packet(stream) -> NativeIQBlock | None:
    header = _read_exact(stream, _HEADER.size, True)
    if header is None:
        return None
    magic, version, flags, count, first = _HEADER.unpack(header)
    if magic != b'RSP1' or version != 1 or flags & ~1 or not 1 <= count <= 65536:
        raise ValueError('invalid native IQ packet header')
    payload = _read_exact(stream, count*4)
    values = np.frombuffer(payload, dtype='<i2').reshape(-1, 2)
    return NativeIQBlock(values[:, 0].copy(), values[:, 1].copy(), first, bool(flags & 1))


def _batch_iq_packets(stream):
    """Avoid queue and socket work for every short hardware callback."""
    first_packet = read_iq_packet(stream)
    if first_packet is None:
        return
    # Startup and sparse fixtures should not wait for a full batch.
    yield first_packet
    pending: list[NativeIQBlock] = []
    samples = 0

    def combined():
        first, last = pending[0], pending[-1]
        if len(pending) == 1:
            return first
        return NativeIQBlock(np.concatenate([block.i for block in pending]),
                             np.concatenate([block.q for block in pending]),
                             first.first_sample, first.discontinuity, first.received_begin, last.received_end)

    while (block := read_iq_packet(stream)) is not None:
        large = block.i.size >= _APP_BATCH_SAMPLES
        if pending and (large or block.discontinuity or block.first_sample != pending[0].first_sample + samples):
            yield combined()
            pending.clear()
            samples = 0
        if large:
            yield block
            continue
        pending.append(block)
        samples += block.i.size
        if samples >= _APP_BATCH_SAMPLES or block.received_end - pending[0].received_begin >= .025:
            yield combined()
            pending.clear()
            samples = 0
    if pending:
        yield combined()


class NativeRsp1Receiver(Rsp1Receiver):
    """Keep the existing receiver controls while moving all API callbacks to C++."""

    continuous_fft = True

    def __init__(self, iq_queue: queue.Queue, remote_host=None, remote_port=0):
        super().__init__(iq_queue, remote_host, remote_port)
        self._process = None
        self._reader_thread = None
        self._log_thread = None
        self._stopping = False
        self._ready = threading.Event()
        self._stop_path = None
        self.session_directory = None
        self.native_log_tail = deque(maxlen=40)
        self.hw_ver = 0
        self.api_samples_total = 0
        self.missing_api_samples = 0
        self.native_queue_dropped_samples = 0
        self.parameter_change_sample_gaps = 0

    def _bring_up(self) -> None:
        executable = Path(os.environ.get('RSP1_CAPTURE_EXE') or resource_path('rsp1_capture.exe'))
        if not executable.is_file():
            raise FileNotFoundError(f'找不到 C++ RSP1 采集程序：{executable}')
        system, decimation, effective = sdruno_rate_plan(self.sample_rate_hz)
        self.system_sample_rate_hz = system
        self.decimation = decimation
        self.effective_sample_rate_hz = effective
        self.gain_reduction_applied = max(20, min(59, int(self.gain_db)))
        self.gain_range_db = (20.0, 59.0)
        self.bandwidth_hz = min((200000,300000,600000,1536000,5000000,6000000,7000000,8000000),
                                key=lambda x: abs(x-self.bandwidth_hz))
        self.session_directory = application_directory() / 'work' / 'rsp1_native' / (
            time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        self.session_directory.mkdir(parents=True, exist_ok=False)
        self._stop_path = self.session_directory / 'stop.request'
        self.native_log_tail.clear()
        self.last_error = ''
        self._ready.clear()
        self._stopping = False
        self.dropped_chunks = 0
        self.samples_published = 0
        while True:
            try:
                self.iq_queue.get_nowait()
            except queue.Empty:
                break
        args = [str(executable), '--stream-stdout', '--duration', '86400',
                '--metadata', str(self.session_directory/'capture.json'),
                '--stop-file', str(self._stop_path),
                '--center-hz', str(round(self.center_hz)),
                '--sample-rate', str(round(effective)), '--decimation', str(decimation),
                '--bandwidth', str(round(self.bandwidth_hz)),
                '--if', 'zero', '--agc', 'on' if self.agc else 'off',
                '--agc-setpoint', str(max(-100, min(0, self.agc_setpoint))),
                '--gr-db', str(int(self.gain_reduction_applied)), '--lna-state', str(self.lna_state)]
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, bufsize=_PIPE_BUFFER_BYTES,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self._process = process
        self._log_thread = threading.Thread(target=self._read_logs, args=(process,), daemon=True,
                                            name='rsp1-native-log')
        self._reader_thread = threading.Thread(target=self._read_iq, args=(process,), daemon=True,
                                               name='rsp1-native-iq')
        self._log_thread.start()
        self._reader_thread.start()
        if not self._ready.wait(12.0) or not self.initialized:
            detail = self.last_error or '\n'.join(self.native_log_tail)[-1600:] or '等待 IQ 超时'
            raise RuntimeError(f'C++ RSP1 启动失败：{detail}')

    def _read_iq(self, process) -> None:
        try:
            for block in _batch_iq_packets(process.stdout):
                if enqueue_latest(self.iq_queue, block):
                    self.dropped_chunks += 1
                self.samples_published += block.i.size
                self.last_clip_ratio = float(np.mean((np.abs(block.i.astype(np.int32)) >= 32760) |
                                                     (np.abs(block.q.astype(np.int32)) >= 32760)))
                self.initialized = True
                self._ready.set()
            if not self._stopping:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=1.0)
                self.last_error = 'C++ RSP1 采集已停止：' + '\n'.join(self.native_log_tail)[-1600:]
        except (OSError, EOFError, ValueError) as exc:
            if not self._stopping:
                self.last_error = f'C++ RSP1 数据流异常：{exc}'
                if self._stop_path is not None:
                    self._stop_path.touch(exist_ok=True)
                process.stdout.close()
        finally:
            self.initialized = False
            self._ready.set()

    def _read_logs(self, process) -> None:
        with (self.session_directory/'native.log').open('w', encoding='utf-8') as log:
            for raw in iter(process.stderr.readline, b''):
                line = raw.decode('utf-8', errors='replace').rstrip()
                self.native_log_tail.append(line)
                log.write(line+'\n'); log.flush()
                device = re.search(r'serial=(\S+).*hwVer=(\d+)', line)
                if device:
                    self.serial, version = device.groups()
                    self.hw_ver = self.tuner_type = int(version)
                fields = dict(re.findall(r'(\w+)=(\d+)', line))
                mapping = {'received':'api_samples_total', 'source_dropped':'missing_api_samples',
                           'source_dropped_samples':'missing_api_samples', 'resets':'reset_events',
                           'queue_dropped':'native_queue_dropped_samples',
                           'queue_dropped_samples':'native_queue_dropped_samples',
                           'reset_events':'reset_events', 'overloads':'overload_events',
                           'overload_events':'overload_events', 'gain_events':'gain_change_events',
                           'gain_change_events':'gain_change_events'}
                for key, attr in mapping.items():
                    if key in fields:
                        setattr(self, attr, int(fields[key]))

    def _teardown(self) -> None:
        process = self._process
        if process is None:
            self.initialized = False
            return
        self._stopping = True
        if process.poll() is None:
            self._stop_path.touch(exist_ok=True)
            try:
                process.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=3.0)
                self.last_error = 'C++ 采集程序停止超时，已终止本次子进程'
        for thread in (self._reader_thread, self._log_thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2.0)
        for stream in (process.stdout, process.stderr):
            stream.close()
        self._process = None
        self.initialized = False
