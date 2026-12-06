"""Render one spectrum window with synthetic data and save a screenshot.

Usage:
    python scripts/screenshot_gui.py OUT.png [--src DIR] [--dpi-aware] [--integration]

``--src`` points at another source tree (e.g. an older revision) so before
and after can be compared with the same synthetic signal.  No hardware and
no network connection are used; nothing is written besides OUT.png.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class FakeReceiver:
    initialized = True
    dropped_chunks = 0
    overload_events = 0
    quadrature_mode_forced = True
    last_error = ""
    last_clip_ratio = 0.0
    serial = "synthetic"
    hw_ver = 0
    missing_api_samples = 0
    parameter_change_sample_gaps = 0
    reset_events = 0

    def stop(self) -> None:
        pass


def synthetic_power(nfft: int, frame: int, rng: np.random.Generator) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, nfft)
    floor = -78.0 + 2.5 * x**2 - 6.0 * np.exp(-(((np.abs(x) - 1.0) / 0.06) ** 2))
    hydrogen = 4.5 * np.exp(-(((x - 0.18) / 0.05) ** 2))
    power = floor + hydrogen + rng.normal(0.0, 1.6, nfft)
    for pos, level in ((-0.55, 32.0), (0.62, 22.0), (0.05, 14.0)):
        idx = int((pos + 1.0) / 2.0 * (nfft - 1))
        power[idx - 2 : idx + 3] += level * np.array([0.3, 0.8, 1.0, 0.8, 0.3])
    burst = 0.35 + 0.25 * np.sin(frame / 7.0)
    idx = int((burst + 1.0) / 2.0 * (nfft - 1))
    power[idx - 40 : idx + 40] += 9.0
    return power.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--src", default=str(ROOT / "src"))
    parser.add_argument("--dpi-aware", action="store_true")
    parser.add_argument("--integration", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, args.src)

    import tkinter as tk

    import rtl_realtime_gui as gui

    themed = hasattr(gui, "MultiSourceApp") and "theme" in sys.modules
    if args.dpi_aware and themed:
        sys.modules["theme"].enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    if themed:
        sys.modules["theme"].apply(root)
    window = gui.Rsp1Gui(
        root, slot=0,
        settings={"mode": "远程 RTL-TCP", "remote_host": "169.254.222.200", "remote_port": 1235,
                  "center_hz": 1420405752.0, "geometry": "1280x820+20+20", "dpi_scale": 1.0},
    )
    if args.dpi_aware and themed:
        scale = sys.modules["theme"].SCALE
        window.geometry(f"{int(1280 * scale)}x{int(820 * scale)}+20+20")
    window.update()

    rng = np.random.default_rng(7)
    nfft = gui.PLOT_NFFT
    fs = 2.4e6
    window.sample_rate_hz = fs
    window.center_hz = 1420405752.0
    window.receiver = FakeReceiver()
    window.running = True
    if hasattr(window, "_set_running_ui"):
        window._set_running_ui(True)
        window._update_title()
    freq = (window.center_hz + np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))) / 1e6
    if args.integration:
        window.open_integration_window(auto_start=True)
    t = np.arange(65536)
    for frame in range(170):
        tone = 2600 * np.exp(1j * (2 * np.pi * 0.013 * t + frame))
        noise = rng.normal(0, 900, t.size) + 1j * rng.normal(0, 900, t.size)
        iq = tone + noise
        window._append_iq(iq.real.astype(np.int16), iq.imag.astype(np.int16))
        power = synthetic_power(nfft, frame, rng)
        with window.analysis_lock:
            window.latest_fft = (freq, power, 0.0, 0.4, nfft)
            window.integration_pending.append((freq, power, nfft))
            window.analysis_frames += 1
        window.update()
        time.sleep(0.03)
    window._update_spec_cursor(1420.405752 + 0.52, -60.0)
    window.cursor2_freq_var.set(f"{freq[int(0.19 * nfft)]:.6f}")
    for _ in range(6):
        window.update()
        time.sleep(0.06)

    from PIL import ImageGrab

    target = window.integration_window if args.integration else window
    # Keep other applications' windows from covering the capture.
    target.attributes("-topmost", True)
    target.lift()
    target.focus_force()
    target.update()
    time.sleep(0.4)
    # ImageGrab works in physical pixels; Tk reports logical ones unless
    # the process is DPI aware.  Their ratio is the scale to apply.
    scale = ImageGrab.grab().size[0] / target.winfo_screenwidth()
    x, y = target.winfo_rootx(), target.winfo_rooty()
    w, h = target.winfo_width(), target.winfo_height()
    bbox = tuple(int(round(v * scale)) for v in (x, y, x + w, y + h))
    ImageGrab.grab(bbox=bbox, all_screens=True).save(args.out)
    print(f"saved {args.out} ({w}x{h})")
    window.receiver = None
    window.running = False
    window.destroy()
    root.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
