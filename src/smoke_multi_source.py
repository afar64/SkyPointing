"""Smoke test: launch the multi-source GUI against both RK3562 channels,
start them programmatically, capture a screenshot, and exit.

Run from the source directory:

    python smoke_multi_source.py
"""

from __future__ import annotations

import sys
import time
import traceback

import rtl_realtime_gui as gui

SOURCES = [
    ("192.168.2.200", 1234),
    ("192.168.2.200", 1235),
]
SHOT_PATH = r"E:\SDRapp\work\multi_source_smoke.png"


def drive(app: gui.MultiSourceApp) -> None:
    for window, (host, port) in zip(app.windows, SOURCES):
        window.source_mode_var.set("远程 RTL-TCP")
        window.source_host_var.set(host)
        window.source_port_var.set(str(port))
        window._apply_source_mode_state()
    for window in app.windows:
        window.start_receiver()
    print("started:", [w.running for w in app.windows], flush=True)


def shoot(app: gui.MultiSourceApp) -> None:
    try:
        # Capture while both receivers are still running: the acceptance
        # screenshot must show live-refreshing channels, not a stopped GUI.
        from PIL import ImageGrab

        ImageGrab.grab().save(SHOT_PATH)
        print("screenshot saved:", SHOT_PATH, flush=True)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        for window in app.windows:
            try:
                window.stop_receiver()
            except Exception:
                pass
        app.destroy()


def main() -> int:
    app = gui.MultiSourceApp()
    app.after(2000, lambda: drive(app))
    app.after(12000, lambda: shoot(app))
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
