"""Send original int16 IQ to the real SDRSharp.Average DLL in its Windows host."""
import json
import math
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import threading
import time
from typing import NamedTuple
import uuid

import numpy as np
from app_settings import application_directory,resource_path
from signal_diagnostics import age_seconds

HEADER=struct.Struct('<4sIIqdd')
# A block ACK can be delayed while the original IF Average plugin updates its
# rolling history. Two seconds caused false bridge reconnects and an input_reset
# during otherwise continuous HIS2 captures. This is a transport timeout only;
# capture exposure/loss gates remain unchanged.
STREAM_SOCKET_TIMEOUT_SECONDS=10.0
# The receiver callback must not drop a complete 8192-sample block just
# because the original IF Average host briefly stalls while updating its
# rolling history. At 3 Msps this gives the bridge roughly 175 ms of burst
# headroom (64 blocks); a sustained stall still becomes a real input gap and
# is rejected by the scan quality gate.
STREAM_QUEUE_CAPACITY=64


def _arrays(block):
    return (block.i,block.q) if hasattr(block,'i') else block


def _validate_iq(block,center,rate,burst,rtl):
    i,q=_arrays(block)
    float_iq=bool(getattr(block,'float_iq',False))
    if i.ndim!=1 or i.shape!=q.shape or not 0<i.size<=262144:
        raise ValueError('IF Average IQ尺寸无效')
    if not math.isfinite(center) or center<=0 or not 0<rate<=61.44e6:
        raise ValueError('IF Average中心频率或采样率无效')
    if burst and not float_iq and i.size!=8192:raise ValueError('HIS1必须发送8192点独立捕获块')
    if float_iq and (rtl or not np.isfinite(i).all() or not np.isfinite(q).all()):
        raise ValueError('float32 IQ必须为有限API样本，不能套用RTL标度')
    if burst and float_iq and (i.size<8192 or i.size%8192):raise ValueError('RSA独立记录必须包含完整8192点FFT组')
    return i,q,float_iq


class _PendingIQ(NamedTuple):
    i: np.ndarray
    q: np.ndarray
    float_iq: bool
    epoch: int
    center: float
    rate: float
    flags: int
    context: dict | None = None

    def packet(self):
        payload=np.column_stack((self.i,self.q)).astype('<f4' if self.float_iq else '<i2',copy=False).tobytes()
        return HEADER.pack(b'IFQ2' if self.float_iq else b'IFQ1',self.i.size,self.flags,
                           self.epoch,self.center,self.rate)+payload


def iq_packet(block,epoch,center,rate,*,burst=False,rtl=False,reset=False):
    flags=int(burst)|int(reset)*2|int(rtl)*4
    return _PendingIQ(*_validate_iq(block,center,rate,burst,rtl),int(epoch),center,rate,flags).packet()


def _reply(connection,maximum=4*1024*1024):
    data=bytearray()
    while not data.endswith(b'\n'):
        chunk=connection.recv(min(65536,maximum-len(data)+1))
        if not chunk:raise ConnectionError('原版插件宿主已断开')
        data.extend(chunk)
        if len(data)>maximum:raise ValueError('原版插件响应过大')
    result=json.loads(data)
    if result.get('ok') is not True:raise ValueError('原版插件拒绝请求：'+str(result.get('error',result.get('error_code','未知原因'))))
    return result


class IFAveragePlugin:
    def __init__(self,slot=0,*,executable=None,hidden=False):
        self.executable=Path(executable or resource_path('ifaverage_host/IFAverageHost.exe'))
        self.slot=slot;self.hidden=hidden;self.process=None;self.ready=None
        self.token=uuid.uuid4().hex;self._stop=threading.Event();self._queue=queue.Queue(maxsize=STREAM_QUEUE_CAPACITY)
        self._thread=None;self._socket=None;self._gate=threading.Lock()
        self._input_gate=threading.Lock()
        self._meta=None;self._expected=None;self._gap=True
        self.sent_blocks=self.dropped_blocks=self.plugin_dropped_samples=0
        self._submit_progress = (0, None)
        self._capture_context = None
        self.last_ack_monotonic = None
        self.plugin_processed_ffts = None
        self.message='未启动';self.failed=False
        self._ready_at = None
        self._host_status = (None, None, None, None)

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    @property
    def status_text(self):
        return (f'原版 IF Average · {self.message} · 送入 {self.sent_blocks} 块'
                f' · 桥丢 {self.dropped_blocks} 块 · 插件丢 {self.plugin_dropped_samples} 样本')

    def start(self):
        if not self.executable.is_file():raise FileNotFoundError('缺少 IF Average 原插件宿主：'+str(self.executable))
        if self.alive:return
        self.message='启动原插件窗口中';self._thread=threading.Thread(target=self._run,daemon=True,name='ifaverage-original-plugin')
        self._thread.start()
        threading.Thread(target=self._poll_host, daemon=True, name='ifaverage-status').start()

    def request(self,command,**fields):
        if self.ready is None:raise RuntimeError('原插件尚未就绪')
        with socket.create_connection(('127.0.0.1',self.ready['port']),timeout=2.) as connection:
            connection.settimeout(2.);connection.sendall((json.dumps(dict(token=self.token,command=command,**fields))+'\n').encode())
            return _reply(connection)

    def _poll_host(self):
        # Separate socket and thread: a status timeout cannot hold up IQ forwarding.
        while self.alive:
            if self.ready is None:
                self._stop.wait(.1)
                continue
            previous, captured, progress, _error = self._host_status
            try:
                reply = self.request('status')
                host = self._diagnostic_host_fields(reply)
                now = time.monotonic()
                if (previous is None or host['processed_ffts'] != previous['processed_ffts']
                        or host['processing_expected'] != previous['processing_expected']):
                    progress = now
                self._host_status = (host, now, progress, None)
            except (OSError, TypeError, ValueError, RuntimeError) as exc:
                self._host_status = (previous, captured, progress, f'{type(exc).__name__}: {exc}'[:512])
            self._stop.wait(1)

    @staticmethod
    def _diagnostic_host_fields(reply):
        if not isinstance(reply, dict) or reply.get('ok') is not True:
            raise ValueError('Invalid IF Average status response')

        def count(key):
            value = reply.get(key)
            return value if type(value) is int and value >= 0 else None

        def seconds(key):
            value = reply.get(key)
            return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None

        if count('processed_ffts') is None:
            raise ValueError('IF Average status is missing processed_ffts')
        unlimited = reply.get('unlimited_average') is True
        integrating = reply.get('integrating')
        stopped = unlimited and reply.get('unlimited_stopped') is True
        exposure = seconds('unlimited_effective_seconds') if unlimited else None
        error = reply.get('processing_error')
        checkpoint = reply.get('checkpoint')
        checkpoint = ({key: checkpoint.get(key) for key in ('path', 'saved_utc', 'frame_count', 'error')}
                      if isinstance(checkpoint, dict) else None)
        return {
            'engine': 'sdrsharp_if_average', 'mode': 'manual_stop' if unlimited else 'sliding',
            'processed_ffts': count('processed_ffts'), 'processed_samples': count('processed_samples'),
            'dropped_samples': count('dropped_samples'),
            'integrating': integrating if type(integrating) is bool else None,
            'processing_expected': integrating is True and not stopped, 'manual_stopped': stopped,
            'processing_error': error[:512] if isinstance(error, str) and error else None,
            'checkpoint': checkpoint,
            'fft_bins': count('frame_size'), 'intermediate_frames': count('intermediate'),
            'dynamic_groups': count('dynamic_groups'), 'sample_rate_hz': seconds('sample_rate_hz'),
            'cumulative_effective_seconds': exposure,
            'window_seconds': exposure, 'window_frames': count('unlimited_frame_count') if unlimited else None,
        }

    def diagnostics_progress(self, now):
        host, captured, progress, error = self._host_status
        age = age_seconds(now, captured)
        ready = self.alive and self.ready is not None
        offered, submit_at = self._submit_progress
        return {
            'ready': ready, 'ready_age_seconds': age_seconds(now, self._ready_at) or 0.0,
            'offered_blocks': offered, 'queued_blocks': self._queue.qsize(), 'queue_capacity_blocks': self._queue.maxsize,
            'submit_age_seconds': age_seconds(now, submit_at),
            'acked_blocks': self.sent_blocks, 'ack_age_seconds': age_seconds(now, self.last_ack_monotonic),
            'bridge_dropped_blocks': self.dropped_blocks, 'poll_error': error,
            'host': None if host is None else {**host, 'age_seconds': age, 'stale': age >= 4.0 or not ready,
                                               'fft_progress_age_seconds': age_seconds(now, progress)},
        }

    def show(self):
        def show_window():
            try:self.request('show')
            except (OSError,ValueError,RuntimeError) as exc:self.message=str(exc)
        threading.Thread(target=show_window,daemon=True).start()

    def request_scan(self,command,**fields):
        return self.request('scan',request=dict(protocol=1,command=command,**fields))

    def register_capture_context(self, epoch, config):
        self._capture_context = (epoch, config)

    def submit(self,block,epoch,center,rate,*,burst=False,rtl=False):
        with self._input_gate:
            self._submit_progress = (self._submit_progress[0] + 1, time.monotonic())
            if not self.alive or self.ready is None:self._gap=True;return False
            return self._admit(block,epoch,center,rate,burst,rtl)

    def _admit(self,block,epoch,center,rate,burst,rtl):
        i,q,floating=_validate_iq(block,center,rate,burst,rtl)
        if floating and 'float32' not in self.ready.get('iq_formats',[]):
            raise ValueError('当前IF Average宿主不支持float32，请使用RSA接入版完整程序')
        first=getattr(block,'first_sample',None)
        missing=first is not None and self._expected is not None and first!=self._expected
        self._expected=None if first is None else first+i.size
        meta=(epoch,center,rate,burst,rtl,floating)
        reset=self._gap or meta!=self._meta or (not burst and (missing or getattr(block,'discontinuity',False)))
        self._meta=meta
        flags=int(burst)|int(reset)*2|int(rtl)*4
        context=self._capture_context
        # Producers own these arrays and never reuse them. Interleave and copy
        # into the wire format on the sender, away from the UDP receive loop.
        pending=_PendingIQ(i,q,floating,int(epoch),center,rate,flags,
                           context[1] if context is not None and context[0]==epoch else None)
        self._gap=False
        try:self._queue.put_nowait(pending)
        except queue.Full:
            self.dropped_blocks+=1
            self._gap=True
            # Keep queued ownership bounded and mark the discontinuity on the
            # next admitted packet, never disguise lost samples as continuous.
            return False
        return True

    def end_input(self):
        self._discard_pending(stop=True)

    def _discard_pending(self, *, stop=False, lost=0):
        with self._input_gate:
            self._gap=True
            if stop:self._expected=None
            self._drain_pending(stop,lost)

    def _drain_pending(self, stop, lost):
        while True:
            try:
                if self._queue.get_nowait() is None:stop=True
                else:lost+=1
            except queue.Empty:break
        self.dropped_blocks+=lost
        if stop:self._queue.put_nowait(None)

    def _run(self):
        session=application_directory()/'work'/('ifaverage_host_'+uuid.uuid4().hex)
        session.mkdir(parents=True);ready=session/'ready.json'
        settings=application_directory()/'ifaverage_settings'/('channel_'+str(self.slot))
        try:
            if self._stop.is_set():return
            with (session/'host.log').open('w',encoding='utf-8') as log:
                arguments=[str(self.executable),'--settings',str(settings),'--ready',str(ready),'--token',self.token]
                archive=application_directory()/'exports'/'integration_checkpoints'/('channel_'+str(self.slot))
                arguments.extend(('--archive', str(archive)))
                if self.hidden:arguments.append('--hidden')
                env=os.environ.copy()
                for name in ('IFAVERAGE_SCAN_PORT','IFAVERAGE_BRIDGE_STATUS_PATH','IFAVERAGE_DIAGNOSTICS_PATH'):
                    env.pop(name,None)
                self.process=subprocess.Popen(arguments,cwd=session,stdout=log,stderr=log,
                    env=env,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                deadline=time.monotonic()+12.
                while not ready.exists():
                    if self._stop.wait(.05):return
                    if self.process.poll() is not None:raise RuntimeError('原插件宿主启动失败，见 '+str(session/'host.log'))
                    if time.monotonic()>deadline:raise TimeoutError('原插件窗口启动超时')
                self.ready=json.loads(ready.read_text(encoding='utf-8'));self._ready_at=time.monotonic()
                self.message='原插件已打开，等待 IQ'
                context_epoch = None
                while not self._stop.is_set():
                    if self.process.poll() is not None:raise RuntimeError('原插件窗口已关闭')
                    try:pending=self._queue.get(timeout=.2)
                    except queue.Empty:continue
                    if pending is None:
                        # Keep the authenticated socket idle. Closing/reopening
                        # races the host's active-stream teardown on rapid Start.
                        self.message='接收已停止，保留插件频谱'
                        if self.ready.get('integration_checkpoints'):
                            try:
                                self.request('checkpoint_receiver_stopped')
                            except (OSError, ValueError, RuntimeError) as exc:
                                self.message += '；停止时未确认保存：' + str(exc)
                        continue
                    try:
                        if (pending.context is not None and pending.epoch != context_epoch
                                and self.ready.get('integration_checkpoints')):
                            self.request('capture_context', epoch=pending.epoch, receiver_config=pending.context)
                            context_epoch = pending.epoch
                        packet=pending.packet()
                        if self._socket is None:
                            connection=socket.create_connection(('127.0.0.1',self.ready['port']),
                                                                   timeout=STREAM_SOCKET_TIMEOUT_SECONDS)
                            connection.settimeout(STREAM_SOCKET_TIMEOUT_SECONDS)
                            with self._gate:self._socket=connection
                            connection.sendall((json.dumps(dict(command='stream',token=self.token))+'\n').encode());_reply(connection)
                            # Even an already queued packet must establish a
                            # fresh boundary after an ambiguous connection loss.
                            packet=bytearray(packet)
                            struct.pack_into('<I',packet,8,struct.unpack_from('<I',packet,8)[0]|2)
                        self._socket.sendall(packet);response=_reply(self._socket)
                    except (OSError,ValueError) as exc:
                        if isinstance(exc,ValueError) and 'stream_already_connected' not in str(exc):raise
                        # ACK loss is ambiguous: never replay the same IQ and
                        # risk counting it twice. Drop pending packets and mark
                        # the next boundary while retaining completed averages.
                        with self._gate:
                            if self._socket is not None:self._socket.close();self._socket=None
                        self._discard_pending(lost=1)
                        self.message='IQ桥连接中断，等待重连：'+str(exc)
                        self._stop.wait(.15)
                        continue
                    self.sent_blocks+=1;self.plugin_dropped_samples=response['dropped_samples']
                    self.plugin_processed_ffts = response.get('processed_ffts')
                    self.last_ack_monotonic = time.monotonic()
                    self.message='原插件正在处理 App IQ'
        except Exception as exc:
            if not self._stop.is_set():self.message=str(exc);self.failed=True
        finally:
            with self._gate:
                if self._socket is not None:self._socket.close();self._socket=None
            if self._stop.is_set() and self.ready is None and self.process is not None and self.process.poll() is None:
                self.process.terminate();self.process.wait(timeout=1.)

    def close(self):
        self._stop.set()
        with self._gate:
            if self._socket is not None:
                try:self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:pass
        try:self.request('shutdown')
        except (OSError,ValueError,RuntimeError):pass
        if self._thread is not None:self._thread.join(timeout=.4)
        if self.process is not None:
            try:self.process.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                self.process.terminate();self.process.wait(timeout=1.)
