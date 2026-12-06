"""Bounded localhost JSON client for the modified IF Average scan API."""
from concurrent.futures import ThreadPoolExecutor
import json,socket,time,threading
import numpy as np


class SharpScanClient:
    def __init__(self,port=12349,timeout=1.5):
        self.port=int(port)
        if not 0<self.port<65536:raise ValueError('SDR#联动端口须1～65535')
        self.timeout=timeout;self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='ifaverage-client')
        self._socket_gate=threading.Lock();self._active_socket=None;self._active_command=None

    def request(self,command,**fields):
        payload=(json.dumps(dict(protocol=1,command=command,**fields),allow_nan=False)+'\n').encode('utf-8')
        if len(payload)>4096:raise ValueError('SDR#请求过大')
        deadline=time.monotonic()+self.timeout
        with socket.create_connection(('127.0.0.1',self.port),timeout=self.timeout) as connection:
            with self._socket_gate:self._active_socket=connection;self._active_command=command
            try:
                connection.settimeout(max(.001,deadline-time.monotonic()));connection.sendall(payload)
                parts=bytearray()
                while b'\n' not in parts:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError('SDR#请求超过总时限')
                    connection.settimeout(remaining)
                    data=connection.recv(min(65536,8*1024*1024+1-len(parts)))
                    if not data:break
                    parts.extend(data)
                    if len(parts)>8*1024*1024:raise ValueError('SDR#响应过大')
                response=bytes(parts)
            finally:
                with self._socket_gate:self._active_socket=None;self._active_command=None
        if len(response)>8*1024*1024 or not response.endswith(b'\n'):raise ValueError('SDR#响应不完整或过大')
        data=json.loads(response)
        if not isinstance(data,dict) or data.get('protocol')!=1:raise ValueError('SDR#协议版本不匹配')
        if data.get('ok') is not True:raise ValueError('SDR#：'+str(data.get('error_code','request_failed')))
        return data

    def submit(self,command,**fields):
        if command=='cancel':self.interrupt()
        return self._executor.submit(self.request,command,**fields)

    def interrupt(self,preserve_cancel=False):
        with self._socket_gate:
            if preserve_cancel and self._active_command=='cancel':return
            if self._active_socket is not None:
                try:self._active_socket.shutdown(socket.SHUT_RDWR)
                except OSError:pass

    def close(self):
        self.interrupt(preserve_cancel=True)
        self._executor.shutdown(wait=False,cancel_futures=False)


def point_power(data,point_id,config_id,low_mhz,high_mhz):
    if (data.get('protocol')!=1 or data.get('ok') is not True or data.get('point_id')!=point_id
            or data.get('config_id')!=config_id or data.get('state')!='complete' or data.get('dropped_samples')!=0):
        raise ValueError('SDR#返回了错误测点、配置或失败状态')
    config=data['config'];n=int(config['nfft']);rate=float(config['sample_rate_hz']);center=float(config['center_frequency_hz'])
    values=np.asarray(data['mean_power_linear'],dtype=np.float64)
    frames=int(data['frame_count']);seconds=float(data['effective_seconds'])
    if (not 64<=n<=65536 or n&(n-1) or values.shape!=(n,) or not np.all(np.isfinite(values))
            or np.any(values<0) or frames<=0 or not np.isfinite([rate,center,seconds]).all() or rate<=0
            or not np.isclose(seconds,frames*n/rate,rtol=1e-8,atol=1e-10) or seconds<=0):
        raise ValueError('SDR#频谱或有效采样时间无效')
    freq=(center+np.fft.fftshift(np.fft.fftfreq(n,1/rate)))/1e6
    mask=(freq>=low_mhz)&(freq<=high_mhz)
    if np.count_nonzero(mask)<2:raise ValueError('所选总功率带不在SDR#当前频谱内')
    mean=float(np.mean(values[mask]))
    if mean<=0:raise ValueError('SDR#频带没有有效功率')
    return dict(mean_psd_linear=mean,mean_psd_db=float(10*np.log10(mean)),frame_count=frames,
                effective_seconds=seconds,variance_of_frame_band_mean=None,
                measurement_backend='SDRSharp IF Average',measurement_point_id=point_id,
                timing_reference=data.get('timing_reference'),fft_window='rectangular')
