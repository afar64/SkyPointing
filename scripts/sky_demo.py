"""Open the sky chart alone; optionally time a simulated drag and screenshot.

Usage (project root):
    python scripts/sky_demo.py               # interactive window
    python scripts/sky_demo.py bench out.png # timed drag, screenshot, exit
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import theme  # noqa: E402

theme.enable_dpi_awareness()
import tkinter as tk  # noqa: E402

import sky_chart  # noqa: E402


def main() -> None:
    root = tk.Tk()
    theme.apply(root)
    root.title("sky chart demo")
    root.geometry(f"{theme.px(1280)}x{theme.px(800)}+20+20")
    chart = sky_chart.SkyChart(root, site=lambda: (25.3183, 110.4089))
    chart.pack(fill=tk.BOTH, expand=True)
    chart.set_antenna((200.0, 40.0))
    root.update()
    if len(sys.argv) < 2 or sys.argv[1] != "bench":
        root.mainloop()
        return
    # Simulated drag: press, move in steps, release; each step is one frame.
    times = {}
    for label, fov in (("wide", 120.0), ("default", 75.0), ("narrow", 25.0)):
        chart.set_view(160.0, 25.0, fov)
        root.update()
        w, h = chart.winfo_width(), chart.winfo_height()
        time.sleep(0.6)                   # not a double click with the last press
        chart.event_generate("<ButtonPress-1>", x=w // 2, y=h // 2)
        frame = []
        for i in range(1, 61):
            chart.render_ms = None
            chart.event_generate("<B1-Motion>", x=w // 2 - i * 12, y=h // 2 + (i % 20) * 4)
            root.update()
            if chart.render_ms is not None:   # only frames that really redrew
                frame.append(chart.render_ms)
        chart.event_generate("<ButtonRelease-1>", x=w // 2 - 59 * 12, y=h // 2)
        root.update()
        times[label] = (statistics.median(frame), max(frame), len(frame), len(chart.find_all()))
    for label, (med, worst, n, items) in times.items():
        print(f"{label:8s} fov: median {med:5.1f} ms, max {worst:5.1f} ms over {n} frames, {items} items")
    shots = [("", 20.0, 35.0, 90.0)]     # north-east, Polaris and Cassiopeia
    # Second view: the highest part of the Milky Way currently up.
    plane = chart.plane_enu
    if len(plane):
        az, el = sky_chart.sp.vec_to_azel(plane[int(plane[:, 2].argmax())])
        shots.append(("_mw", az, min(45.0, el * 0.7), 100.0))
    for suffix, az, el, fov in shots:
        chart.set_view(az, el, fov)
        chart.set_selection(chart.pick(chart.winfo_width() * 0.4, chart.winfo_height() * 0.35))
        root.update()
        if len(sys.argv) > 2:
            from PIL import ImageGrab

            root.attributes("-topmost", True)
            root.lift()
            root.update()
            time.sleep(0.4)
            out = Path(sys.argv[2])
            out = out.with_name(out.stem + suffix + out.suffix)
            x, y = chart.winfo_rootx(), chart.winfo_rooty()
            ImageGrab.grab(bbox=(x, y, x + chart.winfo_width(), y + chart.winfo_height()),
                           all_screens=True).save(out)
            print("saved", out, f"(view Az {az:.0f} El {el:.0f} fov {fov:.0f})")
    root.destroy()


if __name__ == "__main__":
    main()
