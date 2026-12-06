"""PTZ gimbal driver, vendored from ptz_console.py v3.0 (protocol layer).

Two interchangeable transports with the same interface:

- ``PTZ``     : local USB-485 COM port (pyserial, imported lazily)
- ``AdbPTZ``  : RK3562 USART7/RS485 via ``adb shell sh /data/local/tmp/ptz_rk.sh``

Protocol (reverse-engineered from the vendor pControl software, physically
and packet-capture verified): standard 7-byte Pelco-D control frames plus the
vendor 8-byte dual-angle query/reply.  Angles come back as raw encoder
degrees; sky calibration is handled by the star chart window, not here.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time

BAUD = 2400
WRITE_TIMEOUT_S = 0.15
STOP_ATTEMPTS = 3
RK_SCRIPT = '/data/local/tmp/ptz_rk.sh'
_NO_WIN = 0x08000000 if os.name == 'nt' else 0   # CREATE_NO_WINDOW
RX_WIN = '2'                                      # angle readout window (s)

# Pelco-D direction command bits (data1 carries pan speed, data2 tilt speed)
CMD_RIGHT = 0x02
CMD_LEFT = 0x04
CMD_UP = 0x08
CMD_DOWN = 0x10
PAN_MASK = CMD_RIGHT | CMD_LEFT
TILT_MASK = CMD_UP | CMD_DOWN


def frame(addr: int, cmd1: int, cmd2: int, data=None) -> bytes:
    """7-byte Pelco-D frame: FF addr cmd1 cmd2 d1 d2 cs; the vendor dual-angle
    query passes data=[0,0,0] which yields the 8-byte form (cs sums bytes 1..6
    for it, handled by the same sum rule over bytes 1..len-1)."""
    data = list(data or [0, 0])
    body = [0xFF, addr, cmd1, cmd2] + data
    return bytes(body + [sum(body[1:]) & 0xFF])


def parse_reply(buf):
    """Parse a reply buffer: ('both',pan,tilt) / ('pan',p,None) / ('tilt',None,t)."""
    return _pop_reply(bytearray(buf))


def _pop_reply(buf):
    """Consume one valid frame, retaining an incomplete frame for the next read."""
    while buf:
        i = buf.find(b'\xff')
        if i < 0:
            buf.clear()
            return None
        if i:
            del buf[:i]
        if len(buf) < 4:
            return None
        if buf[2] == 0x62:
            size = 8
        elif buf[3] in (0x59, 0x5B):
            size = 7
        else:
            del buf[:1]
            continue
        if len(buf) < size:
            return None
        f = buf[:size]
        if f[-1] != sum(f[1:-1]) & 0xFF:
            del buf[:1]
            continue
        del buf[:size]
        if size == 8:
            pan, tilt = (f[3] << 8) | f[4], (f[5] << 8) | f[6]
            if max(pan, tilt) >= 36000:
                continue
            return ('both', pan / 100.0, tilt / 100.0)
        angle = ((f[4] << 8) | f[5]) / 100.0
        if angle >= 360:
            continue
        return ('pan', angle, None) if f[3] == 0x59 else ('tilt', None, angle)
    return None


def check_adb_devices(text: str) -> str:
    """Serial of the single attached device in ``adb devices`` output.

    The header line itself contains the word "devices", so the state
    column must be checked: unauthorized/offline devices cannot run
    commands."""
    rows = [line.split() for line in text.splitlines()[1:] if line.strip()]
    ready = [r[0] for r in rows if len(r) >= 2 and r[1] == 'device']
    if ready:
        return ready[0]
    if any(len(r) >= 2 and r[1] == 'unauthorized' for r in rows):
        raise IOError('RK3562 未授权：请在板子上允许 USB 调试')
    if any(len(r) >= 2 and r[1] == 'offline' for r in rows):
        raise IOError('RK3562 离线：重新插拔 USB 线后再试')
    raise IOError('adb 未发现 RK3562（请检查 USB 线）')


def auto_detect():
    """First plausible USB-serial adapter for the local COM transport."""
    try:
        import serial.tools.list_ports
    except ImportError:
        return None
    cands = []
    for p in serial.tools.list_ports.comports():
        d = (p.description or '').upper()
        if p.vid in (0x0403, 0x1A86, 0x10C4) or 'SERIAL' in d or 'UART' in d:
            cands.append(p.device)
    cands.sort(key=lambda x: (x != 'COM3', x))
    return cands[0] if cands else None


class PTZ:
    """Local COM transport (pyserial).  Same interface as AdbPTZ."""

    def __init__(self, cal_file=None):
        import serial
        self._serial_mod = serial
        self.ser = None
        self.addr = 1
        self.pan_speed = 32
        self.tilt_speed = 32
        self.latest = None      # {'pan','tilt','t'}
        self._rxbuf = bytearray()
        self._run = False
        self._rxthread = None
        self._wlock = threading.Lock()   # one writer at a time: the angle
        # poll thread and the go-to/jog workers share this RS485 line, and
        # two interleaved 7-byte frames arrive as garbage the gimbal drops.

    @property
    def connected(self):
        return self.ser is not None

    def connect(self, port=None):
        port = port or auto_detect()
        if not port:
            raise IOError('未发现 USB-串口适配器')
        self.ser = self._serial_mod.Serial(port, BAUD, timeout=0.1,
                                           write_timeout=WRITE_TIMEOUT_S)
        self._run = True
        self._rxthread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rxthread.start()
        self._pollthread = threading.Thread(target=self._poll_loop, daemon=True)
        self._pollthread.start()
        return port

    def _poll_loop(self):
        """Ask the gimbal for its angles ~4x per second.

        The COM transport has no internal poller (unlike the adb transport's
        on-board daemon): without this loop ``latest`` never fills and the
        window sees no angles at all."""
        while self._run and self.ser is not None:
            try:
                self.query_angles()
            except Exception:
                pass
            time.sleep(0.25)

    def close(self):
        """Stop the gimbal, then release the port (a held move must not
        outlive the connection)."""
        self._run = False
        with self._wlock:
            if self.ser is not None:
                try:
                    self._stop_locked()
                finally:
                    try:
                        self.ser.close()
                    finally:
                        self.ser = None
                        self.latest = None

    def _rx_loop(self):
        angles, timestamps = {}, {}
        while self._run and self.ser is not None:
            try:
                chunk = self.ser.read(64)
                if chunk:
                    self._rxbuf.extend(chunk)
                    while (r := _pop_reply(self._rxbuf)) is not None:
                        kind, pan, tilt = r
                        now = time.time()
                        for axis, value in (('pan', pan), ('tilt', tilt)):
                            if value is not None:
                                angles[axis], timestamps[axis] = value, now
                        if len(angles) == 2:
                            self.latest = {**angles, 't': min(timestamps.values())}
            except Exception:
                time.sleep(0.2)

    def _send_locked(self, f):
        if self.ser is None:
            raise IOError('未连接')
        try:
            written = self.ser.write(f)
            if written != len(f):
                raise IOError(f'串口写入不完整：{written}/{len(f)} 字节')
        finally:
            # A timed-out write can still leave partial bytes on the wire.
            time.sleep(0.02 + len(f) * 10.0 / BAUD)

    def send(self, f, log=None):
        # Hold the lock across write AND the transmission sleep: two threads
        # writing at 2400 baud would interleave their frames mid-air.
        with self._wlock:
            self._send_locked(f)
        if log:
            log('TX ' + ' '.join('%02X' % b for b in f))

    def _stop_locked(self):
        packet = frame(self.addr, 0, 0, [0, 0])
        errors = []
        for _ in range(STOP_ATTEMPTS):
            try:
                self._send_locked(packet)
            except (OSError, ValueError) as exc:
                errors.append(exc)
        if errors:
            written = STOP_ATTEMPTS - len(errors)
            raise IOError(f'停止帧完整写入 {written}/{STOP_ATTEMPTS}：{errors[0]}') from errors[0]
        return packet

    def stop(self, log=None):
        # Keep the angle poll from interleaving with the stop frames.
        with self._wlock:
            packet = self._stop_locked()
        if log:
            log('TX x%d ' % STOP_ATTEMPTS + ' '.join('%02X' % b for b in packet))

    def move(self, cmd_mask, log=None):
        d1 = self.pan_speed if cmd_mask & PAN_MASK else 0
        d2 = self.tilt_speed if cmd_mask & TILT_MASK else 0
        self.send(frame(self.addr, 0x00, cmd_mask, [d1, d2]), log)

    def home(self, log=None):
        self.send(frame(self.addr, 0, 0x07, [0, 89]), log)

    def light(self, on, log=None):
        self.send(frame(self.addr, 0, 0x09 if on else 0x0B, [0, 0]), log)

    def preset(self, action, n, log=None):
        cmd = {'set': 0x03, 'goto': 0x07, 'del': 0x05}[action]
        self.send(frame(self.addr, 0, cmd, [0, n]), log)

    def query_angles(self, log=None):
        self.send(frame(self.addr, 0x61, 0x00, [0, 0, 0]), log)


class AdbPTZ:
    """RK3562 USART7/J36 transport via adb.  Control commands run on a single
    worker thread; a second thread polls the on-board angle state file
    (the RK-side daemon keeps the RS485 port open and parses replies)."""

    def __init__(self):
        self.pan0 = None
        self.tilt0 = None
        self.latest = None
        self.addr = 1
        self.pan_speed = 32
        self.tilt_speed = 32
        self._connected = False
        self._run = False
        self._q = queue.Queue()
        self._command_lock = threading.RLock()
        self._command_epoch = 0
        self._last_cmd = 0.0
        self._holding = False

    @property
    def connected(self):
        return self._connected

    def connect(self, port=None):
        out = subprocess.run(['adb', 'devices'], capture_output=True, timeout=10,
                             creationflags=_NO_WIN)
        check_adb_devices(out.stdout.decode('utf-8', 'replace'))
        self._connected = True
        self._run = True
        try:
            self._sh('ptzd-start', timeout=10)
        except Exception:
            pass
        self._ctrl_thread = threading.Thread(target=self._ctrl_loop, daemon=True)
        self._ctrl_thread.start()
        threading.Thread(target=self._poll_loop, daemon=True).start()

    def close(self):
        """Stop the gimbal synchronously, then shut the worker threads.

        stop() only queues a command; the queue dies with the connection,
        so a held move would keep the gimbal turning after a disconnect."""
        if not self._connected:
            return
        self._run = False
        ctrl = getattr(self, '_ctrl_thread', None)
        if ctrl is not None and ctrl is not threading.current_thread():
            ctrl.join(timeout=3.0)          # let a command in flight finish first
        try:
            self._sh('stop', timeout=5)
        except Exception:
            pass
        self._holding = False
        self._connected = False
        self.latest = None

    def _sh(self, *args, timeout=15, win=None):
        if not self._connected:
            raise IOError('RK 未连接')
        argv = ['adb', 'shell', 'sh', RK_SCRIPT] + list(args)
        if win:
            argv.append(str(win))
        r = subprocess.run(argv, capture_output=True, timeout=timeout,
                           creationflags=_NO_WIN)
        return r.stdout.decode('utf-8', 'replace')

    def _ctrl_loop(self):
        while self._run:
            try:
                args, logf, note, epoch = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                with self._command_lock:
                    if epoch != self._command_epoch and args[0] in ('mvstart', 'home', 'pgoto'):
                        continue
                    # Hold dispatch ordering through submission. A stop that
                    # returned cannot be followed by an old, not-yet-sent move.
                    self._sh(*args, timeout=3)
                if logf:
                    logf('ADB ' + (note or ' '.join(args)))
            except Exception as e:
                if logf:
                    logf('ADB 失败: ' + str(e))

    def _poll_loop(self):
        fail = 0
        while self._run:
            if not self._connected:
                break
            try:
                out = self._sh('state', timeout=8).split()
                if len(out) >= 2:
                    self.latest = {'pan': int(out[0]) / 100.0,
                                   'tilt': int(out[1]) / 100.0,
                                   't': time.time()}
                    fail = 0
                else:
                    fail += 1
            except Exception:
                fail += 1
            if fail >= 5:
                try:
                    self._sh('ptzd-start', timeout=10)
                except Exception:
                    pass
                fail = 0
            time.sleep(0.25)

    def _enqueue(self, args, log=None, note=''):
        self._last_cmd = time.time()
        with self._command_lock:
            # Only the most recent pending heartbeat has value. Keep unrelated
            # light/preset operations while replacing stale movement intents.
            if args[0] == 'mvstart':
                with self._q.mutex:
                    retained = [entry for entry in self._q.queue if entry[0][0] != 'mvstart']
                    self._q.queue.clear()
                    self._q.queue.extend(retained)
            self._q.put((list(args), log, note, self._command_epoch))

    # ---- 控制: 入队即返回 (UI 不阻塞) ----
    def stop(self, log=None):
        self._holding = False
        with self._command_lock:
            self._command_epoch += 1
            with self._q.mutex:
                retained = [entry for entry in self._q.queue if entry[0][0] not in ('mvstart','home','pgoto','stop')]
                self._q.queue.clear()
                self._q.queue.append((['stop'], log, 'stop', self._command_epoch))
                self._q.queue.extend(retained)
                self._q.not_empty.notify()

    def move(self, cmd_mask, log=None):
        self._holding = True
        self._enqueue(['mvstart', str(cmd_mask), str(self.pan_speed),
                       str(self.tilt_speed)], log, 'mvstart %d' % cmd_mask)

    def home(self, log=None):
        self._enqueue(['home'], log, 'home')

    def light(self, on, log=None):
        self._enqueue(['light-on' if on else 'light-off'], log,
                      'light ' + ('on' if on else 'off'))

    def preset(self, action, n, log=None):
        self._enqueue([{'set': 'pset', 'goto': 'pgoto', 'del': 'pdel'}[action],
                       str(n)], log, 'preset %s %d' % (action, n))

    def query_angles(self, log=None):
        pass   # 角度由轮询线程从状态文件读取
