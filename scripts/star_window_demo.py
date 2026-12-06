"""Star chart / PTZ window with a simulated gimbal (no hardware needed).

Usage (project root):
    python scripts/star_window_demo.py              # interactive
    python scripts/star_window_demo.py check out.png
        calibrate, go to a star with the closed loop, screenshot, exit;
        prints whether the loop converged.

The fake gimbal moves FULL_RATE_DEG_S * speed / 32 on each axis while a
direction command is held, and its angle readback updates at 4 Hz and lags
by READBACK_LAG_S, like the RK3562 adb poll, so overshoot is exercised.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("RTL_SDR_DATA_DIR", tempfile.mkdtemp(prefix="star_demo_"))

import theme  # noqa: E402

theme.enable_dpi_awareness()
import tkinter as tk  # noqa: E402

import ptz_driver as ptd  # noqa: E402
import star_ptz_window  # noqa: E402

FULL_RATE_DEG_S = 8.0
READBACK_LAG_S = 0.3


class FakePTZ:
    connected = True

    def __init__(self, pan: float = 100.0, tilt: float = 10.0) -> None:
        self.pan, self.tilt, self.mask = pan, tilt, 0
        self.pan_speed = self.tilt_speed = 32
        self._speeds = (32, 32)
        self.latest = {"pan": pan, "tilt": tilt, "t": time.time()}
        self.commands: list[str] = []
        self._history: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        last = last_read = time.monotonic()
        while not self._stop.wait(0.02):
            now = time.monotonic()
            dt, last = now - last, now
            m = self.mask
            sp, st = (FULL_RATE_DEG_S * v / 32.0 * dt for v in self._speeds)
            self.pan += sp * ((m & ptd.CMD_RIGHT > 0) - (m & ptd.CMD_LEFT > 0))
            self.tilt += st * ((m & ptd.CMD_UP > 0) - (m & ptd.CMD_DOWN > 0))
            self.pan %= 360.0
            self._history.append((now, self.pan, self.tilt))
            if now - last_read >= 0.25:
                last_read = now
                old = [h for h in self._history if h[0] <= now - READBACK_LAG_S]
                if old:
                    self.latest = {"pan": round(old[-1][1], 2), "tilt": round(old[-1][2], 2),
                                   "t": time.time()}
                self._history = self._history[-200:]

    def move(self, mask: int) -> None:
        self.commands.append(f"move {mask} {self.pan_speed}/{self.tilt_speed}")
        self._speeds = (self.pan_speed, self.tilt_speed)
        self.mask = mask

    def stop(self) -> None:
        self.commands.append("stop")
        self.mask = 0

    def home(self) -> None:
        self.commands.append("home")

    def close(self) -> None:
        self._stop.set()


def main() -> None:
    root = tk.Tk()
    theme.apply(root)
    root.withdraw()
    win = star_ptz_window.open_window(root)
    win.geometry(f"{theme.px(1280)}x{theme.px(800)}+20+20")
    fake = FakePTZ()
    win.ptz = fake
    # Pan/tilt (100, 10) means Az 120, El 15; pan+ = Az+, tilt+ = El+.
    win._apply_calibration(100.0, 10.0, 120.0, 15.0, "模拟")
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        root.mainloop()
        return
    root.update()
    # Target: the bright named star closest to El 45 (clear of the zenith,
    # where azimuth changes too fast for any alt-az mount).
    cat = star_ptz_window.sky_scene.catalog()
    best = min(win._quick, key=lambda i: abs(win._target_azel(
        {"ra": cat.star_ra[i], "dec": cat.star_dec[i]})[1] - 45.0))
    win.quick_combo.current(win._quick.index(best))
    win._on_quick_pick()
    started = win._goto_selected()
    t0 = time.monotonic()
    while win._goto_busy() and time.monotonic() - t0 < 120:
        root.update()
        time.sleep(0.05)
    for _ in range(4):                      # let the refresh loop catch up
        root.update()
        time.sleep(0.15)
    win.chart.set_view(*win.chart.antenna_azel, 90.0)
    root.update()
    az, el = win._target_azel(win._selected)
    ant = win.chart.antenna_azel
    err = max(abs(star_ptz_window.am.wrap180(ant[0] - az)), abs(ant[1] - el))
    print(f"target {win._selected['name']} Az {az:.2f} El {el:.2f}; antenna Az {ant[0]:.2f} "
          f"El {ant[1]:.2f}; error {err:.2f} deg; {time.monotonic() - t0:.1f} s; "
          f"started={started}; {len(fake.commands)} commands")
    print("commands:", " | ".join(fake.commands))
    print("log:", win.log_var.get())
    print("chart frame", round(win.chart.render_ms, 1), "ms")
    if len(sys.argv) > 2:
        from PIL import ImageGrab

        win.attributes("-topmost", True)
        win.lift()
        root.update()
        time.sleep(0.5)
        root.update()
        x, y = win.winfo_rootx(), win.winfo_rooty()
        ImageGrab.grab(bbox=(x, y, x + win.winfo_width(), y + win.winfo_height()),
                       all_screens=True).save(sys.argv[2])
        print("saved", sys.argv[2])
    ok = started and err <= star_ptz_window.GOTO_TOL_DEG + 0.3
    fake.close()
    root.destroy()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
