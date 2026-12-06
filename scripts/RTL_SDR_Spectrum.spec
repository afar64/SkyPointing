# -*- mode: python ; coding: utf-8 -*-
# Single source of truth for the release build.  Run through
# scripts/build_rtl_exe.ps1 (or: python -m PyInstaller scripts/RTL_SDR_Spectrum.spec).
# After changing EXCLUDES, check the frozen exe with:
#   $env:RTL_SDR_SELFTEST="selftest.json"; .\release\RTL_SDR_Spectrum.exe

from pathlib import Path
import os

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
VENDOR = ROOT / "vendor"
PLUGIN_HOST = Path(os.environ.get("RTL_SDR_IFAVERAGE_HOST_DIR") or VENDOR / "ifaverage_host")

VENDOR_BINARIES = [
    "rtl_sdr.exe", "rtl_tcp.exe", "rtlsdr.dll", "msvcr100.dll", "pthreadVC2.dll",
    "rtl_driver_install.exe", "zadig-2.9.exe",
    "rsp1_capture.exe",
    "rsp1_integrator.dll",
]

# Modules the GUI imports lazily (buttons, optional transports, self-test).
HIDDEN_IMPORTS = [
    "rtl_realtime_gui", "star_ptz_window", "selftest", "serial.tools.list_ports",
    "rsp1_receiver", "rsp1_native_receiver", "rsp1_native_integration", "rsp1_native_selftest", "sdrplay_api",
    "ad9361_receiver", "ad9361_selftest", "ad9361_solar_selftest", "his2_selftest",
    "rsa_api_device", "rsa_receiver", "rsa_selftest",
    "solar_scan", "solar_scan_panel", "solar_scan_selftest",
    "observation_scheduler", "observation_queue_panel", "observation_queue_selftest",
    "alpaca_server", "telescope_link", "telescope_link_panel", "telescope_coordinates", "telescope_link_selftest", "erfa",
    "sdrsharp_scan", "sdrsharp_scan_panel",
    "sdrsharp_link_selftest",
    "cumulative_selftest",
    "spectral_archive",
    "ifaverage_plugin", "ifaverage_plugin_selftest",
]

# Not used by the application.  The web/Qt/GTK/wx Matplotlib backends pull in
# tornado, jinja2 and friends; ssl/_hashlib bring 7.5 MB of OpenSSL that no
# code path here needs (the app only talks plain TCP to rtl_tcp).
EXCLUDES = [
    "matplotlib.backends.backend_webagg", "matplotlib.backends.backend_webagg_core",
    "matplotlib.backends.backend_nbagg", "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_qt", "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.backend_gtk3agg", "matplotlib.backends.backend_gtk4agg",
    "matplotlib.backends.backend_wxagg", "matplotlib.backends.backend_macosx",
    "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_pgf",
    "matplotlib.backends.backend_ps", "matplotlib.backends.backend_svg",
    "tornado", "jinja2", "yaml", "IPython", "jedi", "pytest", "_pytest",
    "scipy", "pandas", "sympy", "astropy",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "wx",
    "PIL.AvifImagePlugin", "PIL._avif", "PIL.WebPImagePlugin", "PIL._webp",
    "PIL.ImageQt",
    "ssl", "_ssl", "_hashlib",
    "xmlrpc", "pydoc_data", "lib2to3", "curses",
]

a = Analysis(
    [str(SRC / "rtl_sdr_launcher.py")],
    pathex=[str(SRC)],
    binaries=[(str(VENDOR / name), ".") for name in VENDOR_BINARIES]
        + [(str(path),"ifaverage_host") for path in PLUGIN_HOST.iterdir() if path.is_file()],
    datas=[(str(VENDOR / "rtl_winusb.inf"), ".")],
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["TkAgg", "Agg"]}},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
)

# Windows ships the UCRT; a copy picked up from some other program's folder
# on PATH (a JDK, for example) must not override it.
a.binaries = [
    entry for entry in a.binaries
    if not (Path(entry[0]).name.lower() == "ucrtbase.dll"
            or Path(entry[0]).name.lower().startswith("api-ms-win-"))
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="SkyPointing" if os.environ.get("RTL_SDR_OBSERVATORY_BUILD") == "1" else "RTL_SDR_Spectrum",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX slows every launch (decompression) and trips antivirus heuristics.
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
