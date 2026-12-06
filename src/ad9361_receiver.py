"""Receive session-bound Zynq IQ, including filtered int16 continuous HIS2."""
from __future__ import annotations

import queue
import errno
import secrets
from collections import deque
import socket
import struct
import threading
import time

import numpy as np

from rtl_sdr_receiver import IQSampleBlock, enqueue_latest

BLOCK_SAMPLES = 8192
PER_PACKET = 297
DEFAULT_LO_HZ = 1420655751.0
DEFAULT_RATE_HZ = 40e6
HIS2_HEADER = struct.Struct('<4sHHIIIIHHIQQQiHHII')
HIS2_PER_PACKET = 282


class His1Assembler:
    """Bounded block assembly. Incomplete, late or malformed data never emit."""

    def __init__(self, max_blocks=16, timeout=.5, *, packet_samples=PER_PACKET):
        self.max_blocks, self.timeout = int(max_blocks), float(timeout)
        self.packet_samples = int(packet_samples)
        self.sample_bits = 12
        self._blocks = {}
        self._last_emitted = None
        self._highest_seen = None
        self._retired = set()
        self._retired_order = deque()
        self.complete_blocks = self.incomplete_blocks = self.invalid_packets = 0
        self.duplicate_packets = self.late_packets = self.missing_blocks = 0
        self.invalid_sample_blocks = 0
        self.conflicting_blocks = 0

    @property
    def pending_blocks(self):
        return len(self._blocks)

    @property
    def retired_blocks(self):
        return len(self._retired)

    def _retire(self, block_id):
        self._blocks.pop(block_id,None)
        if block_id not in self._retired:
            self._retired.add(block_id)
            self._retired_order.append(block_id)
        if len(self._retired_order)>256:
            self._retired.remove(self._retired_order.popleft())

    def expire(self, now=None):
        now = time.monotonic() if now is None else now
        for key, entry in list(self._blocks.items()):
            if now-entry[0] >= self.timeout:
                self._retire(key)
                self.incomplete_blocks += 1

    def feed(self, packet, now=None):
        now = time.monotonic() if now is None else now
        self.expire(now)
        if len(packet) < 12:
            self.invalid_packets += 1
            return None
        magic, block_id, index, count = struct.unpack_from('<4sIHH', packet)
        offset = index*self.packet_samples
        expected = min(self.packet_samples, BLOCK_SAMPLES-offset)
        if magic != b'HIS1' or expected <= 0 or count != expected or len(packet) != 12+4*count:
            self.invalid_packets += 1
            return None
        if block_id in self._retired:
            self.late_packets += 1
            return None
        if self._highest_seen is not None:
            behind = (self._highest_seen-block_id) & 0xffffffff
            if 128 <= behind < 0x80000000:
                self.late_packets += 1
                return None
        if self._highest_seen is None or 0 < ((block_id-self._highest_seen)&0xffffffff) < 0x80000000:
            self._highest_seen = block_id
        if self._last_emitted is not None:
            delta = (block_id-self._last_emitted) & 0xffffffff
            if delta == 0 or delta >= 0x80000000:
                self.late_packets += 1
                return None
        if block_id not in self._blocks:
            if len(self._blocks) >= self.max_blocks:
                self._retire(next(iter(self._blocks)))
                self.incomplete_blocks += 1
            self._blocks[block_id] = (now, np.empty((BLOCK_SAMPLES, 2), dtype=np.int16), set())
        started, words, seen = self._blocks[block_id]
        incoming = np.frombuffer(packet, dtype='<i2', offset=12).reshape(-1, 2)
        if index in seen:
            if np.array_equal(words[offset:offset+count],incoming):
                self.duplicate_packets += 1
            else:
                self._retire(block_id)
                self.conflicting_blocks += 1
                self.incomplete_blocks += 1
            return None
        words[offset:offset+count] = incoming
        seen.add(index)
        if len(seen) != (BLOCK_SAMPLES+self.packet_samples-1)//self.packet_samples:
            return None
        self._blocks.pop(block_id)
        # Legacy frames sign-extend 12-bit samples. Filtered HIS2 already carries
        # full-scale int16, including fractional precision from decimation.
        if self.sample_bits == 12 and (words.min() < -2048 or words.max() > 2047):
            self.invalid_sample_blocks += 1
            self._retire(block_id)
            return None
        if self._last_emitted is not None:
            self.missing_blocks += ((block_id-self._last_emitted) & 0xffffffff)-1
        self._last_emitted = block_id
        self.complete_blocks += 1
        scale = np.int16(16 if self.sample_bits == 12 else 1)
        block = IQSampleBlock(words[:, 1].copy()*scale,
                              words[:, 0].copy()*scale, block_id*BLOCK_SAMPLES)
        block.discontinuity = True   # capture/send blocks have unknown time gaps
        block.received_begin=started
        block.block_id = block_id
        return block


class His2Assembler(His1Assembler):
    """HIS2 header checks plus the existing bounded IQ reassembly policy."""
    def __init__(self,nonce,**kwargs):
        super().__init__(packet_samples=HIS2_PER_PACKET,**kwargs)
        self.nonce=int(nonce);self._headers={};self.profile=None
        self.old_session_packets=self.configuration_changes=0

    def _retire(self,block_id):
        super()._retire(block_id);self._headers.pop(block_id,None)

    def feed(self,packet,now=None):
        self.expire(now)
        if len(packet)<HIS2_HEADER.size:
            self.invalid_packets+=1;return None
        (magic,version,size,flags,session,block_id,offset,count,total,fs,lo,rest,
         arm_tick,gain,bits,index,bw,nonce)=HIS2_HEADER.unpack_from(packet)
        if (magic!=b'HIS2' or version!=2 or size!=72 or (flags,bits) not in ((3,12),(2,16)) or total!=8192
                or not 0<count<=HIS2_PER_PACKET or offset!=index*HIS2_PER_PACKET
                or offset+count>total or count!=min(HIS2_PER_PACKET,total-offset)
                or len(packet)!=72+count*4 or not 100000<=fs<=61.44e6
                or not 70e6<=lo<=6e9 or rest<=0 or not 0<bw<=fs or not -10000<=gain<=76000):
            self.invalid_packets+=1;return None
        if nonce!=self.nonce:
            self.old_session_packets+=1;return None
        profile=(session,fs,lo,rest,gain,bits,bw,flags)
        if self.profile is not None and profile!=self.profile:
            self.configuration_changes+=1;return None
        signature=(profile,arm_tick)
        if block_id in self._headers and self._headers[block_id]!=signature:
            self.conflicting_blocks+=1;self.incomplete_blocks+=1;self._retire(block_id);return None
        if block_id not in self._retired:self._headers[block_id]=signature
        self.sample_bits=bits
        legacy=struct.pack('<4sIHH',b'HIS1',block_id,index,count)+packet[72:]
        block=super().feed(legacy,now)
        # Reject late or retired IDs without retaining metadata forever.
        if block_id not in self._blocks:self._headers.pop(block_id,None)
        if block is not None:
            self.profile=profile
            block.radio_metadata=dict(protocol='HIS2',session=session,sample_rate_hz=fs,center_hz=lo,
                rest_frequency_hz=rest,gain_db=gain/1000.,adc_bits=12,iq_word_bits=bits,
                continuous_capture_declared=not bool(flags&1),bandwidth_hz=bw,tx_muted=True)
            block.dma_arm_tick=arm_tick
        return block


class Ad9361Receiver:
    """Receive-only UDP source; RF settings are user-declared firmware values."""
    continuous_fft = False
    burst_iq = True
    quadrature_mode_forced = True
    hw_ver = 0
    serial = ''
    missing_api_samples = parameter_change_sample_gaps = reset_events = 0
    overload_events = 0
    rtl_agc = False
    ppm = 0.
    lna_state = 0
    agc_setpoint = -60

    def __init__(self, iq_queue, bind_host='0.0.0.0', port=1234, *, protocol='HIS1',
                 board_host='192.168.1.10',board_port=1234,on_complete_block=None):
        self.iq_queue, self.bind_host, self.port = iq_queue, bind_host, int(port)
        self.on_complete_block = on_complete_block
        self._socket = self._thread = None
        self._stop = threading.Event()
        self.last_error = ''
        self.transient_socket_errors=0
        self.last_transient_socket_error=self.last_transient_socket_operation=''
        self._socket_error_streak=0
        self.dropped_chunks = self.received_packets = self.foreign_packets = 0
        self.samples_received = 0
        self.peer = None
        self.assembler = His1Assembler()
        if protocol not in ('HIS1','HIS2'):raise ValueError('AD9361协议须为HIS1或HIS2')
        self.protocol=protocol;self.board_host=board_host;self.board_port=int(board_port)
        self.endpoint=None;self.radio_metadata=None;self.hello_sent=0
        self.configuration_authority='user_declared_not_read_back'
        self.sample_rate_hz = self.effective_sample_rate_hz = DEFAULT_RATE_HZ
        self.center_hz = DEFAULT_LO_HZ
        self.bandwidth_hz = 5e6
        self.gain_db = 60.
        self.agc = False
        self.started_at = self.last_packet_at = 0.

    @property
    def initialized(self):
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, *, freq_hz, fs_hz, bw_hz, gain_reduction, agc=False, **unused):
        if self._socket is not None:
            raise RuntimeError('AD9361 UDP 已在监听，请先停止。')
        values = (freq_hz, fs_hz, bw_hz, gain_reduction)
        if not all(np.isfinite(v) for v in values) or not (freq_hz > 0 and 0 < fs_hz <= 61.44e6 and 0 < bw_hz <= fs_hz):
            raise ValueError('AD9361 的板端 LO、采样率和带宽声明无效。')
        self.center_hz, self.sample_rate_hz = float(freq_hz), float(fs_hz)
        self.effective_sample_rate_hz = self.sample_rate_hz
        self.bandwidth_hz, self.gain_db, self.agc = float(bw_hz), float(gain_reduction), bool(agc)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # No SO_REUSEADDR: two source windows must not share one UDP port.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            sock.bind((self.bind_host, self.port))
            sock.settimeout(.1)
        except Exception:
            sock.close()
            raise
        self._socket = sock
        self.port = sock.getsockname()[1]
        if self.protocol=='HIS2':
            try:self.endpoint=(socket.gethostbyname(self.board_host),self.board_port)
            except OSError:
                sock.close();self._socket=None;raise
            if not 0<self.board_port<65536:
                sock.close();self._socket=None;raise ValueError('板卡UDP端口无效')
            self.nonce=secrets.randbits(32)
            self.assembler=His2Assembler(self.nonce)
        else:self.assembler=His1Assembler()
        self.radio_metadata=None;self.hello_sent=0
        self.configuration_authority='user_declared_not_read_back'
        self.peer = None
        self.dropped_chunks = self.received_packets = self.foreign_packets = self.samples_received = 0
        self.last_error = ''
        self.transient_socket_errors=0
        self.last_transient_socket_error=self.last_transient_socket_operation=''
        self._socket_error_streak=0
        self.last_packet_at = 0.
        self._stop.clear()
        self.started_at = time.monotonic()
        self._thread = threading.Thread(target=self._receive, daemon=True, name='ad9361-his1')
        self._thread.start()

    def _receive(self):
        try:
            next_hello=0.
            while not self._stop.is_set():
                if self.protocol=='HIS2' and time.monotonic()>=next_hello:
                    try:
                        self._socket.sendto(b'HI21'+struct.pack('<I',self.nonce),self.endpoint)
                    except OSError as exc:
                        if not self._retry_socket_error(exc,'hello'):raise
                        next_hello=time.monotonic()+.25
                    else:
                        self.hello_sent+=1;next_hello=time.monotonic()+1.
                try:
                    packet, peer = self._socket.recvfrom(65535)
                except socket.timeout:
                    self.assembler.expire()
                    continue
                except OSError as exc:
                    if not self._retry_socket_error(exc,'receive'):raise
                    self.assembler.expire()
                    continue
                if ((self.protocol=='HIS2' and peer!=self.endpoint)
                        or (self.peer is not None and peer != self.peer)):
                    self.foreign_packets += 1
                    continue
                invalid_before = self.assembler.invalid_packets
                block = self.assembler.feed(packet)
                if getattr(self.assembler,'configuration_changes',0):
                    self.last_error='HIS2板端会话或射频参数变化，请停止后重新连接，已拒绝混合积分。'
                    break
                if self.assembler.invalid_packets != invalid_before:
                    continue
                if self.peer is None:
                    self.peer = peer
                self.last_packet_at = time.monotonic()
                self._socket_error_streak=0
                self.received_packets += 1
                if block is not None:
                    metadata=getattr(block,'radio_metadata',None)
                    if metadata is not None:
                        self.radio_metadata=metadata
                        self.sample_rate_hz=self.effective_sample_rate_hz=float(metadata['sample_rate_hz'])
                        self.center_hz=float(metadata['center_hz']);self.bandwidth_hz=float(metadata['bandwidth_hz'])
                        self.gain_db=float(metadata['gain_db']);self.agc=False
                        self.configuration_authority='HIS2_firmware_radio_readback'
                    self.samples_received += BLOCK_SAMPLES
                    # Offer the owned block before the display queue can drop it.
                    if self.on_complete_block is not None and not self._stop.is_set():
                        self.on_complete_block(self, block)
                    if enqueue_latest(self.iq_queue, block):
                        self.dropped_chunks += 1
        except OSError as exc:
            if not self._stop.is_set():
                self.last_error = f'AD9361 UDP 接收失败：{exc}'

    def _retry_socket_error(self,exc,operation):
        # Buffer pressure is transient and does not invalidate the owned UDP
        # socket. Keep the same nonce/session; never fabricate a missing block.
        code=getattr(exc,'winerror',None) or exc.errno
        if code not in (10055,10035,errno.ENOBUFS,errno.EAGAIN):return False
        self.transient_socket_errors+=1
        self.last_transient_socket_error=str(exc)
        self.last_transient_socket_operation=operation
        self._socket_error_streak+=1
        self._stop.wait(min(.5,.02*2**min(self._socket_error_streak-1,5)))
        return True

    def stop(self):
        self._stop.set()
        if self._socket is not None:
            self._socket.close()
        if self._thread is not None:
            self._thread.join(timeout=2.)
            if self._thread.is_alive():
                raise RuntimeError('AD9361 UDP 接收线程未停止。')
        self._socket = self._thread = None

    def set_frequency(self, value):
        raise RuntimeError('当前HIS协议没有调频控制。请先在板端修改 LO，再停止并重新连接。')

    def set_gain(self, **values):
        raise RuntimeError('当前HIS协议没有增益控制。请在板端修改，再停止并重新连接。')

    def telemetry(self):
        a = self.assembler
        bits=self.radio_metadata.get('iq_word_bits',12) if self.radio_metadata else 12
        continuous=self.radio_metadata.get('continuous_capture_declared',False) if self.radio_metadata else False
        return dict(protocol=self.protocol, adc_bits=12, iq_word_bits=bits,
                    iq_scale_to_int16=16 if bits==12 else 1,
                    capture_mode='continuous_blocks' if continuous else 'discontinuous_blocks', block_samples=BLOCK_SAMPLES,
                    configuration_authority=self.configuration_authority,
                    board_endpoint=list(self.endpoint) if self.endpoint else None,hello_sent=self.hello_sent,
                    radio_metadata=dict(self.radio_metadata) if self.radio_metadata else None,
                    old_session_packets=getattr(a,'old_session_packets',0),
                    bind_host=self.bind_host, port=self.port, peer=list(self.peer) if self.peer else None,
                    received_packets=self.received_packets, complete_blocks=a.complete_blocks,
                    transient_socket_errors=self.transient_socket_errors,
                    last_transient_socket_error=self.last_transient_socket_error,
                    last_transient_socket_operation=self.last_transient_socket_operation,
                    input_age_seconds=max(0.,time.monotonic()-self.last_packet_at) if self.last_packet_at else None,
                    incomplete_blocks=a.incomplete_blocks, missing_blocks=a.missing_blocks,
                    invalid_packets=a.invalid_packets, invalid_sample_blocks=a.invalid_sample_blocks,
                    conflicting_blocks=a.conflicting_blocks,
                    firmware_unique_capture_id_required=True,sample_continuity_verified=False,
                    duplicate_packets=a.duplicate_packets, late_packets=a.late_packets,
                    foreign_packets=self.foreign_packets, gui_dropped_blocks=self.dropped_chunks,
                    effective_seconds=self.samples_received/self.sample_rate_hz,
                    wall_seconds=max(0.,time.monotonic()-self.started_at))
