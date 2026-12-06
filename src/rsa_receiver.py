"""Tektronix RSA306B IQBLK source, preserving raw float32 samples and gaps."""
import math
import queue
import threading
import time
import numpy as np
from rtl_sdr_receiver import enqueue_latest

_API_SESSION=threading.Lock()  # RSA_API's connected-device context is process-wide.


class RsaIQBlock(tuple):
    float_iq=True
    normalization_scale=1.
    discontinuity=True
    def __new__(cls,i,q,first_sample,*,capture_id,timestamp):
        block=super().__new__(cls,(np.asarray(i,dtype=np.float32),np.asarray(q,dtype=np.float32)))
        block.first_sample=int(first_sample);block.capture_id=int(capture_id);block.device_timestamp=int(timestamp)
        block.received_begin=block.received_end=time.monotonic()
        return block
    @property
    def i(self):return self[0]
    @property
    def q(self):return self[1]


class RsaReceiver:
    continuous_fft=False  # C++ RSP1 path accepts int16, not API float samples.
    burst_iq=True
    float_iq=True
    quadrature_mode_forced=True
    hw_ver='RSA306B'
    missing_api_samples=parameter_change_sample_gaps=reset_events=overload_events=0
    agc=rtl_agc=False
    ppm=0.
    def __init__(self,iq_queue,*,expected_serial='B021296',dll=None,device_factory=None):
        self.iq_queue=iq_queue;self.expected_serial=expected_serial;self.dll=dll;self.device_factory=device_factory
        self._stop=threading.Event();self._ready=threading.Event();self._lock=threading.RLock()
        self._thread=None;self._active=False;self.last_error='';self.info={};self.serial=''
        self.dropped_chunks=0;self._stats={};self._started=0.;self._last_receipt=0.

    @property
    def initialized(self):return self._active and self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self,*,freq_hz,fs_hz,bw_hz,gain_reduction=0,agc=False,**unused):
        if self._thread is not None:raise RuntimeError('RSA采集尚未停止')
        if (not all(math.isfinite(v) for v in (freq_hz,bw_hz,gain_reduction)) or
                not 9e3<=freq_hz<=6.2e9 or not 1e3<=bw_hz<=40e6 or not -130<=gain_reduction<=30):
            raise ValueError('RSA频率、采集带宽或参考电平无效')
        if agc:raise ValueError('RSA采集请关闭AGC；参考电平由API固定设置')
        self._stats=dict(records_received=0,complete_blocks=0,records_rejected=0,samples_accepted=0,
            acquisition_status_or=0,timestamps_nonmonotonic=0,record_gaps=0,tail_discarded_samples=0)
        self.dropped_chunks=0;self.last_error='';self._last_receipt=0.;self._started=time.monotonic()
        self._stop.clear();self._ready.clear()
        self._thread=threading.Thread(target=self._run,args=(freq_hz,bw_hz,gain_reduction),daemon=True,name='rsa306b-iqblk')
        self._thread.start()
        if not self._ready.wait(12):
            self.stop();raise TimeoutError('RSA API初始化超时')
        if self.last_error:
            self.stop();raise RuntimeError(self.last_error)

    def _run(self,freq,bw,ref):
        device=None;first=0;last_stamp=None;last_length=0;owns_api=False
        try:
            owns_api=_API_SESSION.acquire(blocking=False)
            if not owns_api:raise RuntimeError('本App已有RSA采集会话，请先停止另一通道')
            if self.device_factory is None:
                from rsa_api_device import RSADevice
                device=RSADevice(self.dll)
            else:device=self.device_factory()
            info=device.open(freq,bw,ref,8192,expected_serial=self.expected_serial,record_samples=262144)
            if (not 0<float(info['sample_rate_hz'])<=61.44e6 or not 8192<=int(info['record_length'])<=262144
                    or not math.isfinite(info['sample_rate_hz'])):
                raise ValueError('RSA API回读采样率或记录长度无效')
            self.info=dict(info);self.serial=str(info['serial']);self.center_hz=float(info['center_hz'])
            self.sample_rate_hz=self.effective_sample_rate_hz=float(info['sample_rate_hz'])
            self.bandwidth_hz=float(info['bandwidth_hz']);self.reference_dbm=float(info['reference_dbm'])
            self._active=True;self._ready.set()
            while not self._stop.is_set():
                record=device.read(self._stop)
                if record is None:continue
                values,stamp,status=record
                with self._lock:
                    self._stats['records_received']+=1;capture_id=self._stats['records_received']
                    self._stats['acquisition_status_or']|=int(status)
                    invalid=bool(status) or values.ndim!=1 or not np.isfinite(values).all()
                    if last_stamp is not None:
                        if stamp<=last_stamp:
                            self._stats['timestamps_nonmonotonic']+=1;invalid=True
                        gap=(stamp-last_stamp)*self.sample_rate_hz/info['timestamp_rate_hz']-last_length
                        if gap>2:self._stats['record_gaps']+=1
                    last_stamp,last_length=stamp,len(values)
                    usable=len(values)//8192*8192
                    if invalid or usable<8192 or usable>262144:
                        self._stats['records_rejected']+=1;continue
                    self._stats['tail_discarded_samples']+=len(values)-usable
                    self._stats['complete_blocks']+=1;self._stats['samples_accepted']+=usable
                block=RsaIQBlock(values[:usable].real.copy(),values[:usable].imag.copy(),first,
                    capture_id=capture_id,timestamp=stamp)
                first+=usable;self._last_receipt=time.monotonic()
                if enqueue_latest(self.iq_queue,block):self.dropped_chunks+=1
        except Exception as exc:self.last_error=str(exc)
        finally:
            if device is not None:
                try:device.close()
                except Exception as exc:self.last_error=(self.last_error+'; ' if self.last_error else '')+'RSA释放失败：'+str(exc)
            self._active=False;self._ready.set()
            if owns_api:_API_SESSION.release()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():raise RuntimeError('RSA API采集线程未退出，请勿另开接收进程')
            self._thread=None

    def set_frequency(self,*args):raise RuntimeError('RSA频率更改需先停止采集')
    def set_gain(self,**values):raise RuntimeError('RSA参考电平更改需先停止采集')

    def telemetry(self):
        with self._lock:stats=dict(self._stats)
        return dict(protocol='RSA_API.IQBLK',**stats,device=dict(self.info),
            incomplete_blocks=stats.get('records_rejected',0),missing_blocks=0,
            effective_seconds=stats.get('samples_accepted',0)/getattr(self,'sample_rate_hz',1),
            capture_mode='independent_records',sample_continuity_verified=False,
            sample_format='float32 I,Q in original API units',absolute_rf_power_calibrated=False,
            gui_dropped_blocks=self.dropped_chunks,wall_seconds=max(0.,time.monotonic()-self._started),
            input_age_seconds=time.monotonic()-self._last_receipt if self._last_receipt else None)
