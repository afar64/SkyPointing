"""Break one live 4K render tick into stages (needs no hardware).

Usage: python scripts/profile_frame.py
Runs the fake RTL-TCP server from sim_live.py for one window and reports
the median time of each stage of SpectrumWindow._draw_plots.
"""

from __future__ import annotations

import statistics
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sim_live  # noqa: E402


def main() -> None:
    # Keep test runs away from the real source_settings.json.
    import os, tempfile
    os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="rtl_sdr_sim_"))
    stop = threading.Event()
    threading.Thread(target=sim_live.serve, args=(41300, stop), daemon=True).start()
    time.sleep(0.3)
    import theme
    theme.enable_dpi_awareness()
    import tkinter as tk
    import rtl_realtime_gui as gui
    import plot_blit

    root = tk.Tk()
    root.withdraw()
    theme.apply(root)
    win = gui.SpectrumWindow(root, slot=0, settings={
        "mode": gui.SOURCE_MODE_REMOTE, "remote_host": "127.0.0.1", "remote_port": 41300,
        "fs_mhz": "2.400", "agc": False, "geometry": f"{theme.px(1280)}x{theme.px(860)}+0+0",
    })
    root.update()
    win.start_receiver()

    times = defaultdict(list)

    def timed(name, fn):
        def wrapper(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                times[name].append((time.perf_counter() - t) * 1000)
        return wrapper

    canvas = win.canvas
    canvas.blit = timed("blit (Tk copy)", canvas.blit)
    canvas.restore_region = timed("restore_region", canvas.restore_region)
    for ax in (win.ax_spec, win.ax_waterfall, win.ax_time):
        ax.draw_artist = timed(f"draw_artist {ax.get_ylabel() or 'axes'}", ax.draw_artist)
    win._draw_plots = timed("_draw_plots total", win._draw_plots)
    win._update_integration = timed("_update_integration", win._update_integration)
    win._update_status = timed("_update_status", win._update_status)
    win.live_waterfall.redraw = timed("waterfall image", win.live_waterfall.redraw)
    win.spec_line.redraw = timed("spectrum line", win.spec_line.redraw)
    canvas.draw = timed("full draw", canvas.draw)
    root.update_idletasks = timed("update_idletasks", root.update_idletasks)
    _ = plot_blit

    root.after(12000, root.quit)
    root.mainloop()
    stop.set()
    win.stop_receiver()
    print(f"full draws: {win.main_blit.full_draws}")
    for name, values in sorted(times.items(), key=lambda kv: -statistics.median(kv[1])):
        print(f"{name:32s} n={len(values):4d}  median {statistics.median(values):6.1f} ms  "
              f"max {max(values):6.1f} ms")
    root.destroy()


if __name__ == "__main__":
    main()
