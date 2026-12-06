"""RTL-SDR IQ capture backend used by the RSP1-compatible viewer.

The RTL2832U exposes unsigned 8-bit interleaved IQ.  Two source modes exist:

- Local: a private rtl_tcp process is spawned on the loopback address so the
  application can explicitly force quadrature sampling before it starts
  consuming IQ; this matches SDRSharp's RTL front-end initialization.
- Remote: the application connects directly to an external standard RTL-TCP
  server (host, port), e.g. the RK3562 spectrum daemon.  The protocol,
  command order, and IQ decoding are identical; no rtl_tcp.exe is needed.
"""

from __future__ import annotations

import os
import queue
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from app_settings import application_directory, resource_path


# These values are used for telemetry only.  They must never affect whether a
# received block is decoded; queue pressure is handled separately by the
# latency-oriented enqueue policy below.
CLIP_EDGE_CODE = 1
CLIP_RATIO_THRESHOLD = 0.002


class IQSampleBlock(tuple):
    """Two-array queue contract, plus host-stream position for queue-gap detection."""

    def __new__(cls,i,q,first_sample):
        block=super().__new__(cls,(i,q))
        block.first_sample=int(first_sample)
        block.received_begin=block.received_end=time.monotonic()
        return block


def enqueue_latest(source: queue.Queue, item: tuple[np.ndarray, np.ndarray]) -> bool:
    """Enqueue an IQ block, dropping the oldest queued block when full.

    Returns ``True`` when an older block was discarded.  Real-time display is
    latency-sensitive, so a bounded queue must not block the RTL reader while
    the FFT/UI threads catch up.
    """
    try:
        source.put_nowait(item)
        return False
    except queue.Full:
        try:
            source.get_nowait()
        except queue.Empty:
            pass
        try:
            source.put_nowait(item)
        except queue.Full:
            # A concurrent consumer/producer race may refill the queue.
            return True
        return True


def _find_rtl_tcp() -> Path:
    candidates = []
    configured = os.environ.get("RTL_TCP_EXE")
    if configured:
        candidates.append(Path(configured))
    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            resource_path("rtl_tcp.exe"),
            here / "x64" / "rtl_tcp.exe",
            Path(r"C:\Program Files\RTL-SDR\rtl_tcp.exe"),
        ]
    )
    found = shutil.which("rtl_tcp.exe")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "找不到 rtl_tcp.exe。请把 RTL-SDR 命令行工具放到软件目录，"
        "或设置环境变量 RTL_TCP_EXE。"
    )


class RtlSdrReceiver:
    """Private rtl_tcp receiver with the interface expected by the GUI.

    When ``remote_host`` is given together with a non-zero ``remote_port``,
    the receiver connects to that external RTL-TCP server instead of spawning
    a local rtl_tcp.exe process.  Frequency/gain changes still restart the
    connection, which the remote server handles as a normal client replace.
    """

    def __init__(
        self,
        iq_queue: queue.Queue[tuple[np.ndarray, np.ndarray]],
        *,
        remote_host: str | None = None,
        remote_port: int = 0,
    ) -> None:
        self.iq_queue = iq_queue
        self.remote_host = str(remote_host) if remote_host else None
        self.remote_port = int(remote_port) if remote_host else 0
        self.process: subprocess.Popen[bytes] | None = None
        self.control_socket: socket.socket | None = None
        self.reader_thread: threading.Thread | None = None
        self.stderr_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self.exe: Path | None = None
        self.serial = ""
        self.hw_ver = 0
        self.sample_rate_hz = 0.0
        self.center_hz = 0.0
        self.agc = True
        self.rtl_agc = False
        self.ppm = 0.0
        self.gain_db = 40.0
        self.dropped_chunks = 0
        self.api_samples_total = 0
        self.callbacks_received = 0
        self.reset_events = 0
        self.missing_api_samples = 0
        self.parameter_change_sample_gaps = 0
        self.gain_change_events = 0
        self.overload_events = 0
        self.last_clip_ratio = 0.0
        self.last_peak_counts = 0.0
        self._clipping_active = False
        self.iq_alignment_corrections = 0
        self.odd_read_boundaries = 0
        self.quadrature_mode_forced = False
        self.tuner_type = 0
        self.tuner_gain_count = 0
        self.last_error = ""
        self.log_path = self._default_log_path()

    @staticmethod
    def _default_log_path() -> Path:
        root = application_directory()
        try:
            root.mkdir(parents=True, exist_ok=True)
            return root / "rtl_sdr.log"
        except OSError:
            return Path(tempfile.gettempdir()) / "rtl_sdr.log"

    @property
    def initialized(self) -> bool:
        if self.control_socket is None:
            return False
        if self.remote_host is not None:
            return self.reader_thread is not None and self.reader_thread.is_alive()
        return self.process is not None and self.process.poll() is None

    def start(
        self,
        *,
        freq_hz: float,
        fs_hz: float,
        bw_hz: float,
        agc: bool,
        agc_setpoint: int,
        gain_reduction: int,
        lna_state: int,
        rtl_agc: bool = False,
        ppm: float = 0.0,
    ) -> None:
        del bw_hz, agc_setpoint, lna_state
        with self._lock:
            self.center_hz = float(freq_hz)
            self.sample_rate_hz = float(fs_hz)
            self.agc = bool(agc)
            self.rtl_agc = bool(rtl_agc)
            self.ppm = float(ppm)
            self.gain_db = max(0.0, float(gain_reduction))
            self._launch()

    def _launch(self) -> None:
        self._stop_process()
        self._stop_event.clear()
        self._clipping_active = False
        self.iq_alignment_corrections = 0
        self.odd_read_boundaries = 0
        self.quadrature_mode_forced = False
        if self.remote_host is not None:
            # Remote RTL-TCP: the server starts streaming immediately after the
            # 12-byte header, so no private process or stderr pump is needed.
            try:
                sock = self._connect_rtl_tcp(self.remote_port, host=self.remote_host)
            except Exception:
                self._stop_process()
                raise
        else:
            self.exe = _find_rtl_tcp()
            port = self._reserve_loopback_port()
            # Start at a normal quadrature-capable R820T frequency.  Some custom
            # RTL2832 EEPROM/configuration states open in direct-sampling input 2;
            # the explicit rtl_tcp command below is what fully clears that mode.
            command = [
                str(self.exe),
                "-a",
                "127.0.0.1",
                "-p",
                str(port),
                "-d",
                "0",
                "-f",
                "100000000",
                "-s",
                str(int(round(self.sample_rate_hz))),
                "-g",
                "0",
            ]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self.process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    creationflags=creationflags,
                )
            except OSError as exc:
                self.process = None
                raise RuntimeError(f"启动 rtl_tcp.exe 失败: {exc}") from exc

            self.stderr_thread = threading.Thread(
                target=self._stderr_reader,
                args=(self.process,),
                daemon=True,
                name="rtl-tcp-stderr",
            )
            self.stderr_thread.start()

            try:
                sock = self._connect_rtl_tcp(port)
            except Exception:
                self._stop_process()
                raise

        try:
            self.control_socket = sock
            self._configure_quadrature_stream(sock)
            self._discard_initial_stream(sock)
            sock.settimeout(0.5)
        except Exception:
            self._stop_process()
            raise

        self.reader_thread = threading.Thread(target=self._reader, daemon=True, name="rtl-tcp-reader")
        self.reader_thread.start()

    @staticmethod
    def _reserve_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])

    @staticmethod
    def _recv_exact(sock: socket.socket, size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise RuntimeError("rtl_tcp 在初始化时断开连接。")
            data.extend(chunk)
        return bytes(data)

    def _connect_rtl_tcp(self, port: int, host: str = "127.0.0.1") -> socket.socket:
        deadline = time.monotonic() + 10.0
        last_error: OSError | None = None
        sock: socket.socket | None = None
        while time.monotonic() < deadline:
            if self.remote_host is None:
                process = self.process
                if process is None or process.poll() is not None:
                    code = None if process is None else process.returncode
                    raise RuntimeError(f"rtl_tcp.exe 启动后退出（返回码 {code}）。")
            try:
                sock = socket.create_connection((host, port), timeout=0.5)
                break
            except OSError as exc:
                last_error = exc
                if self.remote_host is not None:
                    # The remote daemon may still hold the previous client
                    # connection while the GUI restarts the stream; retrying
                    # for the deadline lets the old client slot time out.
                    time.sleep(0.25)
                else:
                    time.sleep(0.1)
        if sock is None:
            if self.remote_host is not None:
                raise RuntimeError(
                    f"无法连接远程 RTL-TCP 采集端 {host}:{port}: {last_error}。"
                    "请确认板端 rtl_sdr_spectrum_daemon 正在运行、端口未被板端"
                    "显示应用占用，且主机与板子网络互通。"
                )
            log_hint = ""
            try:
                if self.log_path.is_file():
                    lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    recent = [line.strip() for line in lines[-8:] if line.strip()]
                    if recent:
                        log_hint = "；rtl_tcp 日志：" + " | ".join(recent[-3:])
            except OSError:
                pass
            raise RuntimeError(
                "无法连接本机 rtl_tcp 采集端: "
                f"{last_error}。请确认 RTL2832U 未被其他 SDR 软件占用；"
                "若设备管理器仍显示设备但日志为 No supported devices found，请拔插 USB 后重试"
                f"{log_hint}"
            )

        try:
            sock.settimeout(10.0)
            header = self._recv_exact(sock, 12)
            if header[:4] != b"RTL0":
                raise RuntimeError("rtl_tcp 返回了无效的 IQ 流头。")
            self.tuner_type, self.tuner_gain_count = struct.unpack(">II", header[4:])
            return sock
        except Exception:
            sock.close()
            raise

    @staticmethod
    def _send_command(sock: socket.socket, command: int, value: int) -> None:
        sock.sendall(bytes((command,)) + struct.pack(">I", int(value) & 0xFFFFFFFF))

    def _configure_quadrature_stream(self, sock: socket.socket) -> None:
        # rtl_tcp protocol command order mirrors SDRSharp's visible RTL source
        # settings: Quadrature sampling, Offset Tuning off, sample rate, tuner
        # gain mode, RTL AGC per its switch, clock correction (ppm), then the
        # final center frequency.
        self._send_command(sock, 0x09, 0)  # direct sampling off
        self._send_command(sock, 0x0A, 0)  # offset tuning off
        self._send_command(sock, 0x02, int(round(self.sample_rate_hz)))
        self._send_command(sock, 0x03, 0 if self.agc else 1)
        if not self.agc:
            self._send_command(sock, 0x04, int(round(self.gain_db * 10.0)))
        self._send_command(sock, 0x08, 1 if self.rtl_agc else 0)  # RTL AGC switch
        self._send_command(sock, 0x05, int(round(self.ppm)))  # clock correction (ppm)
        self._send_command(sock, 0x01, int(round(self.center_hz)))
        self.quadrature_mode_forced = True

    def _discard_initial_stream(self, sock: socket.socket) -> None:
        # rtl_tcp may already have queued buffers from its safe 100 MHz startup
        # frequency.  Consume two seconds so the first published FFT contains
        # only samples produced after the final quadrature configuration.
        remaining = max(int(round(self.sample_rate_hz * 2.0 * 2.0)), 524288)
        while remaining > 0 and not self._stop_event.is_set():
            chunk = sock.recv(min(262144, remaining))
            if not chunk:
                raise RuntimeError("rtl_tcp 在等待最终 IQ 数据时断开连接。")
            remaining -= len(chunk)

    def _stderr_reader(self, process: subprocess.Popen[bytes]) -> None:
        stream = process.stderr
        if stream is None:
            return
        try:
            with self.log_path.open("a", encoding="utf-8", errors="replace") as log:
                for line in iter(stream.readline, b""):
                    if not line:
                        break
                    text = line.decode("utf-8", errors="replace").rstrip()
                    log.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")
                    log.flush()
        except OSError:
            # Logging must never interfere with IQ capture.
            return

    def _reader(self) -> None:
        sock = self.control_socket
        if sock is None:
            return
        pending_byte = b""
        while not self._stop_event.is_set():
            try:
                chunk = sock.recv(262144)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                if not self._stop_event.is_set():
                    if self.remote_host is not None:
                        self.last_error = "远程 RTL-TCP IQ 流已停止，请检查板端 daemon 与网络连接。"
                    else:
                        self.last_error = "rtl_tcp IQ 流已停止，请检查 USB 设备是否断开。"
                break
            # A pipe read is not required to preserve rtl_sdr's block size.
            # Keep an odd trailing byte so the interleaved I/Q stream can
            # never become byte-shifted across reads.
            raw = pending_byte + chunk
            pending_byte = b""
            if len(raw) & 1:
                pending_byte = raw[-1:]
                raw = raw[:-1]
                self.iq_alignment_corrections += 1
                self.odd_read_boundaries += 1
            usable = len(raw) & ~1
            if usable < 2:
                continue
            raw_samples = np.frombuffer(raw[:usable], dtype=np.uint8)
            clip_mask = (raw_samples <= CLIP_EDGE_CODE) | (raw_samples >= 255 - CLIP_EDGE_CODE)
            clip_ratio = float(np.count_nonzero(clip_mask)) / max(int(raw_samples.size), 1)
            peak_counts = float(np.max(np.abs(raw_samples.astype(np.float32) - 127.5)))
            self.last_clip_ratio = clip_ratio
            self.last_peak_counts = peak_counts
            clipping = clip_ratio >= CLIP_RATIO_THRESHOLD
            if clipping and not self._clipping_active:
                self.overload_events += 1
            self._clipping_active = clipping

            # Preserve SDRSharp's exact RTL lookup-table centering.  Dividing
            # these int16 values by (127 * 256) later gives
            # ``(byte - 128) / 127`` without rejecting full-scale codes.
            samples = ((raw_samples.astype(np.int32) - 128) * 256).astype(np.int16)
            i_arr = samples[0::2].copy()
            q_arr = samples[1::2].copy()
            self.callbacks_received += 1
            self.api_samples_total += int(i_arr.size)
            item = IQSampleBlock(i_arr,q_arr,self.api_samples_total-int(i_arr.size))
            # For a live display, bounded latency is more useful than replaying
            # stale samples.  The dropped counter makes this trade-off visible
            # in the GUI status line.
            if enqueue_latest(self.iq_queue, item):
                self.dropped_chunks += 1

    def stop(self) -> None:
        with self._lock:
            self._stop_process()

    def _stop_process(self) -> None:
        self._stop_event.set()
        sock = self.control_socket
        self.control_socket = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        process = self.process
        self.process = None
        if process is not None:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=1.0)
            except OSError:
                pass
        thread = self.reader_thread
        self.reader_thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        stderr_thread = self.stderr_thread
        self.stderr_thread = None
        if stderr_thread is not None and stderr_thread is not threading.current_thread():
            stderr_thread.join(timeout=1.0)

    def set_frequency(self, freq_hz: float) -> None:
        with self._lock:
            self._require_running()
            self.center_hz = float(freq_hz)
            self._launch()
            self.reset_events += 1

    def set_gain(
        self,
        *,
        agc: bool,
        agc_setpoint: int,
        gain_reduction: int,
        lna_state: int,
        rtl_agc: bool = False,
        ppm: float = 0.0,
    ) -> None:
        del agc_setpoint, lna_state
        with self._lock:
            self._require_running()
            self.agc = bool(agc)
            self.rtl_agc = bool(rtl_agc)
            self.ppm = float(ppm)
            self.gain_db = max(0.0, float(gain_reduction))
            self._launch()
            self.gain_change_events += 1

    def set_bandwidth(self, bw_hz: float) -> None:
        # rtl_sdr has no independent hardware BW setting. The visible BW
        # control remains useful as a software display setting in the GUI.
        del bw_hz

    def _require_running(self) -> None:
        if not self.initialized:
            raise RuntimeError("RTL-SDR receiver is not running")
