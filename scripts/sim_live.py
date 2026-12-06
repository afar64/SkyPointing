"""Run the real GUI against a local fake RTL-TCP server, without hardware.

Usage (from the project root):
    python scripts/sim_live.py [windows] [seconds]

The server paces 8-bit IQ at 2.4 MS/s (4.8 MB/s) with a carrier and noise,
like the RK3562 daemon.  After ``seconds`` the script prints, per window,
the measured sample rate, display FPS and render time, then exits.
"""

from __future__ import annotations

import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FS = 2_400_000
CHUNK = 48_000  # samples per send, 20 ms


def _make_block() -> bytes:
    rng = np.random.default_rng(3)
    n = np.arange(CHUNK * 50)
    iq = 0.02 * np.exp(2j * np.pi * 0.11 * n) + 0.05 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    out = np.empty(n.size * 2, dtype=np.uint8)
    out[0::2] = np.clip(127.5 + 127 * iq.real, 0, 255).astype(np.uint8)
    out[1::2] = np.clip(127.5 + 127 * iq.imag, 0, 255).astype(np.uint8)
    return out.tobytes()


def serve(port: int, stop: threading.Event) -> None:
    data = _make_block()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    srv.settimeout(0.5)

    def client_loop(c: socket.socket) -> None:
        c.settimeout(0.5)
        c.sendall(b"RTL0" + struct.pack(">II", 5, 29))
        pos, step = 0, CHUNK * 2
        t0 = time.perf_counter()
        sent = 0
        try:
            while not stop.is_set():
                c.sendall(data[pos:pos + step])
                pos = (pos + step) % (len(data) - step)
                sent += CHUNK
                lag = sent / FS - (time.perf_counter() - t0)
                if lag > 0:
                    time.sleep(lag)
                try:
                    c.recv(4096, socket.MSG_PEEK)  # drain commands lazily
                except (socket.timeout, BlockingIOError):
                    pass
        except OSError:
            pass
        finally:
            c.close()

    while not stop.is_set():
        try:
            c, _ = srv.accept()
        except socket.timeout:
            continue
        threading.Thread(target=client_loop, args=(c,), daemon=True).start()
    srv.close()


def main() -> None:
    windows = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
    # Keep test runs away from the real source_settings.json.
    import os, tempfile
    os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_sim_"))
    stop = threading.Event()
    ports = [41234 + i for i in range(windows)]
    for p in ports:
        threading.Thread(target=serve, args=(p, stop), daemon=True).start()
    time.sleep(0.3)

    import theme
    theme.enable_dpi_awareness()
    import tkinter as tk
    import rtl_realtime_gui as gui

    root = tk.Tk()
    root.withdraw()
    theme.apply(root)
    w_px, h_px = theme.px(1280), theme.px(860)
    wins = []
    for i, port in enumerate(ports):
        win = gui.SpectrumWindow(root, slot=i, settings={
            "mode": gui.SOURCE_MODE_REMOTE, "remote_host": "127.0.0.1", "remote_port": port,
            "center_hz": 1420405752.0, "fs_mhz": "2.400", "gain_db": "40", "agc": False,
            "geometry": f"{w_px}x{h_px}+{i * 60}+{i * 40}",
        })
        wins.append(win)
    root.update()
    for win in wins:
        win.start_receiver()

    samples = []

    def sample() -> None:
        samples.append([(w.measured_rate_msps, w._display_fps, w._plot_render_time_ms,
                         w.analysis_frames, w.status_var.get()[:40]) for w in wins])
        root.after(1000, sample)

    root.after(3000, sample)
    root.after(int(seconds * 1000), root.quit)
    root.mainloop()
    stop.set()
    for i, w in enumerate(wins):
        rates = [s[i][0] for s in samples]
        fps = [s[i][1] for s in samples]
        rms = [s[i][2] for s in samples]
        print(f"window {i}: rate {np.median(rates):.3f} MS/s (min {min(rates):.3f}), "
              f"FPS {np.median(fps):.1f}, render {np.median(rms):.0f} ms, FFT frames {w.analysis_frames}, "
              f"status changes {len({s[i][4] for s in samples})}/{len(samples)}")
        w.stop_receiver()
    root.destroy()


if __name__ == "__main__":
    main()
