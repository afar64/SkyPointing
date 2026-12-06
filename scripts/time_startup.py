"""Time from launching an exe until its first visible window appears.

Usage: python scripts/time_startup.py <exe> [runs]
Matches any new visible top-level window whose title contains "RTL" or
"频谱" (the one-file bootloader shows windows from a child process, so the
match is by title, not PID).  The process tree is killed after each run.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import statistics
import subprocess
import sys
import time
from pathlib import Path

user32 = ctypes.windll.user32
EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def visible_titles() -> dict[int, str]:
    found: dict[int, str] = {}

    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                found[hwnd] = buf.value
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return found


def one_run(exe: str) -> tuple[float, str]:
    exe_path = Path(exe).resolve()
    before = set(visible_titles())
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(exe_path)], cwd=str(exe_path.parent))
    try:
        while time.perf_counter() - t0 < 60:
            for hwnd, title in visible_titles().items():
                if hwnd not in before and ("RTL" in title or "频谱" in title):
                    return time.perf_counter() - t0, title
            time.sleep(0.02)
        return float("nan"), "(timeout)"
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        time.sleep(1.0)


def main() -> None:
    exe = sys.argv[1]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    times = []
    for _ in range(runs):
        dt, title = one_run(exe)
        times.append(dt)
        print(f"  {dt:5.2f} s  first window: {title}")
    print(f"median {statistics.median(times):.2f} s")


if __name__ == "__main__":
    main()
