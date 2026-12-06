"""Measure startup and render cost without RTL-SDR hardware.

Usage (from the project root):
    python scripts/bench_gui.py            # all benchmarks
    python scripts/bench_gui.py render     # only the live-plot benchmark

The render benchmark feeds synthetic FFT frames into one spectrum window at
the GUI's normal 50 ms cadence and counts full canvas redraws, which are the
expensive path that blitting is meant to avoid.
"""

from __future__ import annotations

import statistics
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("BENCH_SRC", ROOT / "src")).resolve()
sys.path.insert(0, str(SRC))


def bench_import() -> None:
    code = (
        "import time; t=time.perf_counter(); import rtl_realtime_gui; "
        "print(f'{(time.perf_counter()-t)*1000:.0f}')"
    )
    runs = []
    for _ in range(3):
        out = subprocess.run(
            [sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True, check=True
        )
        runs.append(float(out.stdout.strip().splitlines()[-1]))
    print(f"import rtl_realtime_gui: median {statistics.median(runs):.0f} ms  runs={runs}")


def bench_pnp_query() -> None:
    import rtl_sdr_launcher

    t = time.perf_counter()
    devices = rtl_sdr_launcher._query_rtl_devices()
    print(f"PnP device query (launcher gate): {(time.perf_counter() - t) * 1000:.0f} ms, devices={len(devices)}")


def bench_fft(nfft: int = 65536, repeats: int = 40) -> None:
    import numpy as np
    import rtl_realtime_gui as gui

    rng = np.random.default_rng(0)
    block = (rng.standard_normal(nfft) + 1j * rng.standard_normal(nfft)).astype(np.complex64)
    window = gui.blackman_harris_window(nfft)
    compute = getattr(gui, "compute_power_spectrum", None)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        if compute is not None:
            compute(block, window)
        else:
            work = block.copy()
            work -= np.complex64(np.mean(work, dtype=np.complex128))
            spec = np.fft.fftshift(np.fft.fft(work * window))
            fft_gain = 10.0 * np.log10(nfft / 2.0)
            (10.0 * np.log10(np.abs(spec) ** 2 + 1e-60) + 24.0 - fft_gain - 40.0).astype(np.float32)
        times.append((time.perf_counter() - t) * 1000.0)
    print(f"FFT frame nfft={nfft}: median {statistics.median(times):.2f} ms (23 Hz budget = 43 ms)")


def bench_render(frames: int = 80) -> None:
    import tkinter as tk

    import numpy as np
    import rtl_realtime_gui as gui

    theme = sys.modules.get("theme")
    if theme is not None and "--dpi-aware" in sys.argv:
        theme.enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()
    scale = 1.0
    if theme is not None:
        theme.apply(root)
        scale = theme.SCALE if "--dpi-aware" in sys.argv else 1.0
    window = gui.Rsp1Gui(root, slot=0, settings={"remote_host": "127.0.0.1", "remote_port": 1234,
                                                  "geometry": "1400x900+0+0", "dpi_scale": 1.0})
    window.geometry(f"{int(1400 * scale)}x{int(900 * scale)}+0+0")
    window.update()

    full_draws = 0
    original_draw = window.canvas.draw

    def counting_draw(*args, **kwargs):
        nonlocal full_draws
        full_draws += 1
        return original_draw(*args, **kwargs)

    window.canvas.draw = counting_draw

    rng = np.random.default_rng(1)
    nfft = gui.PLOT_NFFT
    fs = 2.4e6
    window.sample_rate_hz = fs
    freq = (window.center_hz + np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs))) / 1e6
    iq = (rng.integers(-3000, 3000, 65536)).astype(np.int16)
    window._append_iq(iq, iq[::-1].copy())

    # Noise with a slowly drifting floor, like a real receiver with AGC.
    base = -70.0 + 3.0 * np.sin(np.linspace(0, 6, nfft))
    costs = []
    for k in range(frames):
        drift = 4.0 * np.sin(k / 9.0)
        power = (base + drift + rng.normal(0, 2.5, nfft)).astype(np.float32)
        power[nfft // 2 + 4000] = -20.0 + drift
        with window.analysis_lock:
            window.latest_fft = (freq, power, 0.0, 0.0, nfft)
            window.analysis_frames += 1
        t = time.perf_counter()
        window._draw_plots()
        window.update_idletasks()
        window.update()
        costs.append((time.perf_counter() - t) * 1000.0)
        time.sleep(gui.UPDATE_INTERVAL_MS / 1000.0)

    costs.sort()
    p50 = costs[len(costs) // 2]
    p95 = costs[int(len(costs) * 0.95)]
    print(
        f"render {frames} frames @1400x900 (scale {scale:.2f}): median {p50:.1f} ms, p95 {p95:.1f} ms, "
        f"max {costs[-1]:.1f} ms, full canvas redraws {full_draws}"
    )
    window.destroy()
    root.destroy()


if __name__ == "__main__":
    which = {a for a in sys.argv[1:] if not a.startswith("--")} or {"import", "pnp", "fft", "render"}
    if "import" in which:
        bench_import()
    if "pnp" in which:
        bench_pnp_query()
    if "fft" in which:
        bench_fft()
    if "render" in which:
        bench_render()
