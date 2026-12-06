"""Seam tests for the remote RTL-TCP receiver mode (no hardware required).

A fake RTL-TCP server mimics the RK3562 spectrum daemon: it sends the standard
12-byte RTL0 header, accepts one client at a time (a new connection replaces
the previous one), records 5-byte commands, and streams a synthetic IQ ramp.

Run from the source directory:

    python test_rtl_remote_receiver.py
"""

from __future__ import annotations

import queue
import socket
import struct
import threading
import time
import unittest

import numpy as np

from rtl_sdr_receiver import RtlSdrReceiver

RTL0_HEADER = b"RTL0" + struct.pack(">II", 5, 29)


class FakeRtlTcpServer:
    def __init__(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(4)
        self.port = int(self._server.getsockname()[1])
        self._client: socket.socket | None = None
        self._lock = threading.Lock()
        self.commands: list[tuple[int, int]] = []
        self.connections = 0
        self._running = True
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        self._server.settimeout(0.2)
        while self._running:
            try:
                client, _addr = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with self._lock:
                previous = self._client
                self._client = client
                self.commands = []
                self.connections += 1
            # Daemon semantics: a newly accepted client replaces the old one.
            if previous is not None:
                try:
                    previous.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                previous.close()
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        try:
            client.sendall(RTL0_HEADER)
            counter = 0
            pending = b""
            while self._running:
                client.settimeout(0.05)
                try:
                    data = client.recv(1024)
                    if not data:
                        return
                    pending += data
                    while len(pending) >= 5:
                        code = pending[0]
                        (value,) = struct.unpack(">I", pending[1:5])
                        with self._lock:
                            self.commands.append((code, value))
                        pending = pending[5:]
                except socket.timeout:
                    pass
                # Interleaved 8-bit IQ ramp; ~4 MB/s is fast enough to flush
                # the receiver's initial-stream discard on loopback.
                block = (np.arange(2_097_152, dtype=np.uint8) + counter).astype(np.uint8).tobytes()
                counter += 1
                client.sendall(block)
        except OSError:
            return

    def command_log(self) -> list[tuple[int, int]]:
        with self._lock:
            return list(self.commands)

    def connection_count(self) -> int:
        with self._lock:
            return self.connections

    def stop(self) -> None:
        self._running = False
        with self._lock:
            client = self._client
            self._client = None
        if client is not None:
            try:
                client.close()
            except OSError:
                pass
        self._server.close()


def drain_iq(iq_queue: queue.Queue, count: int, timeout: float = 10.0) -> list:
    items = []
    deadline = time.monotonic() + timeout
    while len(items) < count and time.monotonic() < deadline:
        try:
            items.append(iq_queue.get(timeout=0.2))
        except queue.Empty:
            continue
    return items


class RemoteReceiverTest(unittest.TestCase):
    receiver: RtlSdrReceiver | None = None

    def setUp(self) -> None:
        self.server = FakeRtlTcpServer()
        self.iq_queue: queue.Queue = queue.Queue(maxsize=16)

    def tearDown(self) -> None:
        if self.receiver is not None:
            self.receiver.stop()
        self.server.stop()

    def _start_receiver(self) -> RtlSdrReceiver:
        receiver = RtlSdrReceiver(
            self.iq_queue, remote_host="127.0.0.1", remote_port=self.server.port
        )
        receiver.start(
            freq_hz=100e6,
            fs_hz=2.048e6,
            bw_hz=1.536e6,
            agc=True,
            agc_setpoint=-60,
            gain_reduction=40,
            lna_state=0,
        )
        self.receiver = receiver
        return receiver

    def test_remote_stream_and_commands(self) -> None:
        receiver = self._start_receiver()
        self.assertTrue(receiver.initialized)
        self.assertTrue(receiver.quadrature_mode_forced)

        items = drain_iq(self.iq_queue, 3)
        self.assertEqual(len(items), 3, "receiver did not publish IQ blocks in time")
        i_arr, q_arr = items[0]
        self.assertEqual(i_arr.dtype, np.int16)
        self.assertEqual(q_arr.dtype, np.int16)
        self.assertGreater(i_arr.size, 0)
        self.assertEqual(i_arr.size, q_arr.size)

        commands = dict(self.server.command_log())
        self.assertEqual(commands.get(0x02), 2_048_000, "sample-rate command missing")
        self.assertEqual(commands.get(0x01), 100_000_000, "frequency command missing")
        self.assertEqual(commands.get(0x03), 0, "tuner AGC on expected")
        self.assertEqual(commands.get(0x08), 0, "RTL AGC switch default off expected")
        self.assertEqual(commands.get(0x05), 0, "PPM correction default 0 expected")

    def test_rtl_agc_switch_reaches_rtl_tcp(self) -> None:
        receiver = RtlSdrReceiver(
            self.iq_queue, remote_host="127.0.0.1", remote_port=self.server.port
        )
        self.receiver = receiver
        receiver.start(
            freq_hz=100e6,
            fs_hz=2.048e6,
            bw_hz=1.536e6,
            agc=False,
            agc_setpoint=-60,
            gain_reduction=40,
            lna_state=0,
            rtl_agc=True,
            ppm=17,
        )
        drain_iq(self.iq_queue, 1)
        commands = dict(self.server.command_log())
        self.assertEqual(commands.get(0x08), 1, "RTL AGC on expected")
        self.assertEqual(commands.get(0x03), 1, "manual tuner gain mode expected")
        self.assertEqual(commands.get(0x04), 400, "manual tuner gain value expected")
        self.assertEqual(commands.get(0x05), 17, "PPM correction expected")

    def test_frequency_restart_reconnects(self) -> None:
        receiver = self._start_receiver()
        drain_iq(self.iq_queue, 2)

        receiver.set_frequency(1420e6)
        self.assertTrue(receiver.initialized, "receiver lost connection after restart")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self.server.connection_count() < 2:
            time.sleep(0.05)
        self.assertGreaterEqual(self.server.connection_count(), 2, "no reconnect observed")

        items = drain_iq(self.iq_queue, 2)
        self.assertEqual(len(items), 2, "no IQ after restart")
        # The server records commands one TCP loop at a time while streaming;
        # poll briefly so the assertion does not race the command log.
        commands: dict[int, int] = {}
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            commands = dict(self.server.command_log())
            if commands.get(0x01) == 1_420_000_000:
                break
            time.sleep(0.05)
        self.assertEqual(commands.get(0x01), 1_420_000_000, "new frequency not applied")
        self.assertEqual(commands.get(0x02), 2_048_000, "rate not re-applied after restart")

    def test_other_source_unaffected_by_restart(self) -> None:
        server_b = FakeRtlTcpServer()
        queue_b: queue.Queue = queue.Queue(maxsize=16)
        receiver_b = RtlSdrReceiver(
            queue_b, remote_host="127.0.0.1", remote_port=server_b.port
        )
        receiver_a = self._start_receiver()
        try:
            receiver_b.start(
                freq_hz=100e6,
                fs_hz=2.048e6,
                bw_hz=1.536e6,
                agc=True,
                agc_setpoint=-60,
                gain_reduction=40,
                lna_state=0,
            )
            self.assertTrue(receiver_a.initialized)
            self.assertTrue(receiver_b.initialized)
            self.assertGreaterEqual(len(drain_iq(self.iq_queue, 1)), 1)
            self.assertGreaterEqual(len(drain_iq(queue_b, 1)), 1)

            # Restarting source A must not disturb the independent source B.
            receiver_a.set_frequency(1420e6)
            items_b = drain_iq(queue_b, 2, timeout=8.0)
            self.assertEqual(len(items_b), 2, "source B lost IQ while A reconnected")
            self.assertTrue(receiver_b.initialized, "source B dropped after A restart")

            items_a = drain_iq(self.iq_queue, 2, timeout=8.0)
            self.assertEqual(len(items_a), 2, "source A did not resume after restart")
        finally:
            receiver_b.stop()
            server_b.stop()

    def test_stop_closes_connection(self) -> None:
        receiver = self._start_receiver()
        drain_iq(self.iq_queue, 1)
        receiver.stop()
        self.assertFalse(receiver.initialized)
        self.assertIsNone(receiver.control_socket)


if __name__ == "__main__":
    unittest.main(verbosity=2)
