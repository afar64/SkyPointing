"""C ABI access to F:\\RSP1's original Hann periodogram and power accumulator."""
from __future__ import annotations

from collections import deque
import ctypes as ct
import os
from pathlib import Path

import numpy as np

from app_settings import resource_path
from integration import NoncoherentIntegrator

_LIBRARY = None
_I16 = ct.POINTER(ct.c_int16)
_F64 = ct.POINTER(ct.c_double)


def _library():
    global _LIBRARY
    if _LIBRARY is None:
        path = Path(os.environ.get('RSP1_INTEGRATOR_DLL') or resource_path('rsp1_integrator.dll'))
        api = ct.CDLL(str(path))
        api.rsp1_integrator_create.argtypes = [ct.c_size_t, ct.c_double]
        api.rsp1_integrator_create.restype = ct.c_void_p
        if hasattr(api, 'rsp1_integrator_create_ex'):
            api.rsp1_integrator_create_ex.argtypes = [ct.c_size_t, ct.c_double, ct.c_int]
            api.rsp1_integrator_create_ex.restype = ct.c_void_p
        api.rsp1_integrator_free.argtypes = [ct.c_void_p]
        api.rsp1_integrator_free.restype = None
        api.rsp1_integrator_submit.argtypes = [ct.c_void_p, _I16, _I16, ct.c_size_t, _F64]
        api.rsp1_integrator_submit.restype = ct.c_int
        api.rsp1_integrator_add_psd.argtypes = [ct.c_void_p, _F64, ct.c_size_t]
        api.rsp1_integrator_add_psd.restype = ct.c_int
        api.rsp1_integrator_average.argtypes = [ct.c_void_p, _F64]
        api.rsp1_integrator_average.restype = ct.c_int
        api.rsp1_integrator_error.argtypes = []
        api.rsp1_integrator_error.restype = ct.c_char_p
        _LIBRARY = api
    return _LIBRARY


class _NativeEngine:
    def __init__(self, nfft: int, sample_rate: float, *, remove_dc=False):
        self.handle = None
        self.api = _library()
        self.nfft = int(nfft)
        if remove_dc:
            create = getattr(self.api, 'rsp1_integrator_create_ex', None)
            if create is None:
                raise RuntimeError('RSP1 积分库版本过旧，请使用新版 App 随附的 rsp1_integrator.dll。')
            self.handle = create(self.nfft, float(sample_rate), 1)
        else:
            self.handle = self.api.rsp1_integrator_create(self.nfft, float(sample_rate))
        if not self.handle:
            self._error()

    def _error(self):
        raise RuntimeError('C++ 非相干积分：' + self.api.rsp1_integrator_error().decode(errors='replace'))

    def close(self):
        if self.handle:
            self.api.rsp1_integrator_free(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def submit(self, i: np.ndarray, q: np.ndarray) -> np.ndarray | None:
        i = np.ascontiguousarray(i, dtype=np.int16)
        q = np.ascontiguousarray(q, dtype=np.int16)
        output = np.empty(self.nfft, dtype=np.float64)
        result = self.api.rsp1_integrator_submit(
            self.handle, i.ctypes.data_as(_I16), q.ctypes.data_as(_I16), i.size,
            output.ctypes.data_as(_F64))
        if result < 0:
            self._error()
        return output if result else None

    def add(self, values):
        if self.api.rsp1_integrator_add_psd(
                self.handle, values.ctypes.data_as(_F64), values.size) < 0:
            self._error()

    def average(self):
        output = np.empty(self.nfft, dtype=np.float64)
        if self.api.rsp1_integrator_average(self.handle, output.ctypes.data_as(_F64)) < 0:
            self._error()
        return output


class NativeNoncoherentIntegrator(NoncoherentIntegrator):
    """Existing panel contract, with accumulation owned by the original C++ core."""

    power_unit = 'dBFS/Hz'

    def __init__(self, duration_seconds=60.0, sample_rate_hz=1.5e6, *, manual_stop=False):
        self.manual_stop = bool(manual_stop)
        self._engine = None
        self.sample_rate_hz = float(sample_rate_hz)
        self.duration_seconds = 60.0
        self.reset(duration_seconds)

    def close(self):
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def reset(self, duration_seconds=None):
        if duration_seconds is not None:
            duration = float(duration_seconds)
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError('integration duration must be positive')
            self.duration_seconds = duration
        self.close()
        self.frame_count = 0
        self.elapsed_seconds = 0.0
        self.paused = False
        self.finished = False

    @property
    def power_sum(self):
        values = self.average_linear()
        return None if values is None else values*self.frame_count

    def add(self, power_db, frame_seconds):
        if self.paused or self.finished:
            return False
        values = np.asarray(power_db, dtype=np.float64)
        duration = float(frame_seconds)
        if values.ndim != 1 or not values.size or not np.isfinite(duration) or duration <= 0:
            return False
        if not np.all(np.isfinite(values)):
            return False
        if self._engine is not None and self._engine.nfft != values.size:
            self.reset()
        if self._engine is None:
            self._engine = _NativeEngine(values.size, self.sample_rate_hz)
        linear = np.ascontiguousarray(np.power(10.0, values/10.0), dtype=np.float64)
        self._engine.add(linear)
        self.frame_count += 1
        self.elapsed_seconds += duration
        self.finished = not self.manual_stop and self.elapsed_seconds >= self.duration_seconds
        return True

    def average_linear(self):
        return self._engine.average() if self._engine is not None and self.frame_count else None

    def average_db(self):
        values = self.average_linear()
        return None if values is None else (10*np.log10(np.maximum(values, 1e-300))).astype(np.float32)


class NativeSpectrumAverager:
    """Stream complete int16 FFTs through the C++ Hann/PSD implementation."""

    def __init__(self, nfft, average_frames, sample_rate_hz, *, remove_dc=False):
        self.nfft = int(nfft)
        self.average_frames = int(average_frames)
        self.sample_rate_hz = float(sample_rate_hz)
        self.remove_dc = bool(remove_dc)
        self._engine = None
        self.i = np.empty(self.nfft, dtype=np.int16)
        self.q = np.empty(self.nfft, dtype=np.int16)
        self.reset()

    def close(self):
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def reset(self):
        self.close()
        self._engine = _NativeEngine(self.nfft, self.sample_rate_hz, remove_dc=self.remove_dc)
        self.fill = 0
        self.history = deque()
        self.power_sum = np.zeros(self.nfft, dtype=np.float64)

    def feed(self, i, q, discontinuity=False):
        if i.size != q.size:
            raise ValueError('I/Q sample counts differ')
        if discontinuity:
            self.reset()
        offset = 0
        while offset < i.size:
            count = min(self.nfft-self.fill, i.size-offset)
            self.i[self.fill:self.fill+count] = i[offset:offset+count]
            self.q[self.fill:self.fill+count] = q[offset:offset+count]
            offset += count; self.fill += count
            if self.fill != self.nfft:
                continue
            linear = self._engine.submit(self.i, self.q)
            if len(self.history) == self.average_frames:
                self.power_sum -= self.history.popleft()
            self.history.append(linear)
            self.power_sum += linear
            raw_db = (10*np.log10(np.maximum(linear, 1e-300))).astype(np.float32)
            display_db = (10*np.log10(np.maximum(
                self.power_sum/len(self.history), 1e-300))).astype(np.float32)
            self.fill = 0
            yield raw_db, display_db
