"""ctypes binding to the installed Tektronix RSA_API 3.9 IQ block interface.

Signatures checked against Tektronix/RSA_API Python/Cython Version/rsa_api_h.pxd.
No downloaded vendor code is executed or redistributed.
"""
import ctypes as c
import os
from pathlib import Path
import time

import numpy as np


class AcquisitionInfo(c.Structure):
    _fields_ = [('sample0Timestamp', c.c_uint64), ('triggerSampleIndex', c.c_uint64),
                ('triggerTimestamp', c.c_uint64), ('acqStatus', c.c_uint32)]


class RSADevice:
    def __init__(self, dll=None):
        self.connected = False
        self.running = False
        self.dll = Path(dll) if dll else Path(os.environ['ProgramFiles']) / 'Tektronix' / 'SignalVu-PC' / 'RSA' / 'HALSV' / 'DigitizerSourceFactories' / 'RSA_API.dll'
        if not self.dll.is_file():
            raise FileNotFoundError(f'找不到本机 RSA_API.dll：{self.dll}')
        base = self.dll.parent.parent.parent
        self.cookies = [os.add_dll_directory(str(p)) for p in [self.dll.parent, base, base / 'HALSV'] if p.is_dir()]
        self.api = c.CDLL(str(self.dll))
        self.api.DEVICE_GetErrorString.argtypes = [c.c_int]
        self.api.DEVICE_GetErrorString.restype = c.c_char_p
        ptr_double, ptr_int = c.POINTER(c.c_double), c.POINTER(c.c_int)
        signatures = {
            'DEVICE_GetAPIVersion': [c.c_char_p],
            'DEVICE_Search': [ptr_int, ptr_int, c.c_void_p, c.c_void_p],
            'DEVICE_Connect': [c.c_int], 'DEVICE_Disconnect': [],
            'DEVICE_GetSerialNumber': [c.c_char_p], 'DEVICE_GetNomenclature': [c.c_char_p],
            'CONFIG_Preset': [], 'CONFIG_SetCenterFreq': [c.c_double],
            'CONFIG_SetReferenceLevel': [c.c_double], 'CONFIG_GetCenterFreq': [ptr_double],
            'CONFIG_GetReferenceLevel': [ptr_double], 'TRIG_SetTriggerMode': [c.c_int],
            'IQBLK_SetIQBandwidth': [c.c_double], 'IQBLK_GetIQBandwidth': [ptr_double],
            'IQBLK_GetIQSampleRate': [ptr_double], 'IQBLK_SetIQRecordLength': [c.c_int],
            'IQBLK_GetIQRecordLength': [ptr_int], 'DEVICE_Run': [], 'DEVICE_Stop': [],
            'IQBLK_AcquireIQData': [], 'IQBLK_WaitForIQDataReady': [c.c_int, c.POINTER(c.c_bool)],
            'IQBLK_GetIQDataDeinterleaved': [c.POINTER(c.c_float), c.POINTER(c.c_float), ptr_int, c.c_int],
            'IQBLK_GetIQAcqInfo': [c.POINTER(AcquisitionInfo)],
            'REFTIME_GetTimestampRate': [c.POINTER(c.c_uint64)],
            'ALIGN_GetWarmupStatus': [c.POINTER(c.c_bool)],
        }
        for name, args in signatures.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = args, c.c_int
        self.info = {'dll_path': str(self.dll), 'api_version': self.string('DEVICE_GetAPIVersion')}

    def call(self, name, *args):
        status = getattr(self.api, name)(*args)
        if status:
            error = self.api.DEVICE_GetErrorString(status)
            text = error.decode(errors='replace') if error else 'unknown'
            raise RuntimeError(f'{name}: {status} ({text})')

    def string(self, name):
        value = c.create_string_buffer(100)
        self.call(name, value)
        return value.value.decode(errors='replace')

    def number(self, name, kind=c.c_double):
        value = kind()
        self.call(name, c.byref(value))
        return value.value

    def search(self):
        count, ids = c.c_int(), (c.c_int * 20)()
        serials, models = c.create_string_buffer(20 * 100), c.create_string_buffer(20 * 20)
        self.call('DEVICE_Search', c.byref(count), ids, serials, models)
        if not 0 <= count.value <= 20:
            raise RuntimeError('设备数超出 API 搜索容量')
        def entry(buffer, width, index):
            return buffer.raw[index * width:(index + 1) * width].split(b'\0')[0].decode(errors='replace')
        return [dict(id=ids[i], serial=entry(serials, 100, i), model=entry(models, 20, i)) for i in range(count.value)]

    def open(self, center_hz, bandwidth_hz, reference_dbm, nfft, expected_serial='B021296',record_samples=262144):
        devices = self.search()
        matches = [d for d in devices if not expected_serial or d['serial'] == expected_serial]
        if len(matches) != 1:
            raise RuntimeError(f'未找到唯一目标 {expected_serial}：{devices}；请在 SignalVu-PC 断开仪器')
        self.call('DEVICE_Connect', matches[0]['id'])
        self.connected = True
        self.info.update(model=self.string('DEVICE_GetNomenclature'), serial=self.string('DEVICE_GetSerialNumber'))
        if self.info['serial'] != matches[0]['serial']:
            raise RuntimeError('连接后的序列号与选定目标不一致')
        # Configure only this acquisition. Do not reset the entire bench setup.
        self.call('DEVICE_Stop')
        self.call('CONFIG_SetCenterFreq', center_hz)
        self.call('CONFIG_SetReferenceLevel', reference_dbm)
        self.call('TRIG_SetTriggerMode', 0)
        self.call('IQBLK_SetIQBandwidth', bandwidth_hz)
        record_length = max(1, record_samples // nfft) * nfft
        self.call('IQBLK_SetIQRecordLength', record_length)
        self.record_length = self.number('IQBLK_GetIQRecordLength', c.c_int)
        self.sample_rate = self.number('IQBLK_GetIQSampleRate')
        self.info.update(center_hz=self.number('CONFIG_GetCenterFreq'),
                         reference_dbm=self.number('CONFIG_GetReferenceLevel'),
                         bandwidth_hz=self.number('IQBLK_GetIQBandwidth'), sample_rate_hz=self.sample_rate,
                         record_length=self.record_length, timestamp_rate_hz=self.number('REFTIME_GetTimestampRate', c.c_uint64),
                         warmup_complete=self.number('ALIGN_GetWarmupStatus', c.c_bool),
                         interface='RSA_API.IQBLK', acquisition='repeated independent IQ records',
                         continuous_gapless_stream=False, data_format='float32 interleaved complex IQ after host assembly')
        self.i = np.empty(self.record_length, np.float32)
        self.q = np.empty_like(self.i)
        self.call('DEVICE_Run')
        self.running = True
        return dict(self.info)

    def read(self, stop_event=None):
        self.call('IQBLK_AcquireIQData')
        ready = c.c_bool(False)
        deadline = time.monotonic() + max(5., self.record_length / self.sample_rate * 4)
        while not ready.value:
            if stop_event is not None and stop_event.is_set():
                return None
            self.call('IQBLK_WaitForIQDataReady', 100, c.byref(ready))
            if time.monotonic() > deadline:
                raise TimeoutError('RSA I/Q 采集等待超时；请确认 SignalVu-PC 已断开设备')
        length, info = c.c_int(), AcquisitionInfo()
        self.call('IQBLK_GetIQAcqInfo', c.byref(info))
        self.call('IQBLK_GetIQDataDeinterleaved', self.i.ctypes.data_as(c.POINTER(c.c_float)),
                  self.q.ctypes.data_as(c.POINTER(c.c_float)), c.byref(length), self.record_length)
        if not 0 < length.value <= self.record_length:
            raise RuntimeError(f'API 返回无效样本数 {length.value}')
        data = self.i[:length.value] + 1j * self.q[:length.value]
        return data, int(info.sample0Timestamp), int(info.acqStatus)

    def close(self):
        errors = []
        for name, enabled in [('DEVICE_Stop', self.running), ('DEVICE_Disconnect', self.connected)]:
            if enabled:
                try:
                    self.call(name)
                except Exception as error:
                    errors.append(str(error))
        self.running = self.connected = False
        if errors:
            raise RuntimeError('; '.join(errors))
