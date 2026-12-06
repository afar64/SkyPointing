"""Application paths, per-slot source settings and frequency text helpers."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DEFAULT_REMOTE_HOST = "192.168.1.200"
DEFAULT_REMOTE_PORT = 1234
SLOT_COUNT = 2
SOURCE_SETTINGS_NAME = "source_settings.json"
SOURCE_MODE_LOCAL = "本地USB"
SOURCE_MODE_REMOTE = "远程 RTL-TCP"
SOURCE_MODE_RSP1 = "RSP1 (SDRplay)"
SOURCE_MODE_AD9361 = "AD9361 UDP"
SOURCE_MODE_RSA = "RSA306B (Tektronix)"

_FREQ_MULTIPLIERS = {"ghz": 1e9, "mhz": 1e6, "khz": 1e3, "hz": 1.0, "g": 1e9, "m": 1e6, "k": 1e3}


def parse_freq(value: str) -> float:
    """Parse '1420.4M', '100 kHz' or '2.4e6' into Hz."""
    text = value.strip().lower().replace("_", "").replace(" ", "")
    for suffix, mult in _FREQ_MULTIPLIERS.items():
        if text.endswith(suffix):
            return float(text[: -len(suffix)]) * mult
    return float(text)


def mhz_text_to_hz(text: str) -> float:
    """Parse an entry field: a bare number is MHz, a suffix overrides it."""
    value = text.strip()
    if not value:
        raise ValueError("empty frequency")
    if any(ch.isalpha() for ch in value):
        return parse_freq(value)
    return float(value) * 1e6


def hz_to_mhz_text(freq_hz: float) -> str:
    return f"{freq_hz / 1e6:.6f}"


def resource_path(name: str) -> Path:
    """Locate a bundled binary/INF in PyInstaller or source-tree mode.

    In the source tree the Windows runtime files live in ``vendor/`` beside
    ``src/``; in a one-file build PyInstaller unpacks them into _MEIPASS.
    """
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        return Path(frozen_root) / name
    host_dir = os.environ.get('RTL_SDR_IFAVERAGE_HOST_DIR')
    if host_dir and name.startswith('ifaverage_host/'):
        return Path(host_dir) / name.removeprefix('ifaverage_host/')
    here = Path(__file__).resolve().parent
    for candidate in (here / name, here.parent / "vendor" / name):
        if candidate.exists():
            return candidate
    return here.parent / "vendor" / name


def application_directory() -> Path:
    """Return the directory for settings, captures and logs.

    Beside the executable when frozen; the project root (the parent of
    ``src/``) when running from source, so runtime files stay out of src/.
    ``RTL_SDR_DATA_DIR`` overrides both (the self-test uses a temp folder so
    it never touches the user's saved settings).
    """
    override = os.environ.get("RTL_SDR_DATA_DIR")
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def load_source_settings() -> list[dict]:
    """Load per-slot source settings; return exactly SLOT_COUNT dicts."""
    path = application_directory() / SOURCE_SETTINGS_NAME
    slots: list[dict] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            entries = payload.get("slots")
            if isinstance(entries, list):
                slots = [entry for entry in entries if isinstance(entry, dict)]
    except (OSError, ValueError):
        slots = []
    while len(slots) < SLOT_COUNT:
        slots.append({})
    return slots[:SLOT_COUNT]


def save_source_settings(slots: list[dict]) -> None:
    payload = {"slots": [dict(slot) for slot in slots[:SLOT_COUNT]]}
    path = application_directory() / SOURCE_SETTINGS_NAME
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        # Persistence is a convenience; never block the GUI over it.
        pass
