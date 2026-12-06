#!/usr/bin/env python3
"""Capture IQ from an SDRplay RSP1 and save a quick spectrum plot.

This uses the official SDRplay API v3 DLL through ctypes, so it does not
require a C compiler. The output IQ format is interleaved little-endian int16:
I0, Q0, I1, Q1, ...

The ctypes bindings themselves live in ``sdrplay_api`` so the GUI can use
the same API without this tool's matplotlib Agg import.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import math
import sys
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdrplay_api import (  # noqa: F401 - re-exported for existing scripts
    AGC_50HZ,
    AGC_DISABLE,
    API_DLL,
    BW_0_200,
    BW_0_300,
    BW_0_600,
    BW_1_536,
    BW_5_000,
    BW_6_000,
    BW_7_000,
    BW_8_000,
    CallbackFnsT,
    DeviceParamsT,
    DeviceT,
    EVENT_CALLBACK,
    IF_ZERO,
    LO_AUTO,
    MAX_DEVICES,
    RSP1_ID,
    STREAM_CALLBACK,
    TUNER_A,
    api_error,
    check,
    choose_bw,
    configure_device,
    load_api,
)


def parse_freq(value: str) -> float:
    text = value.strip().lower().replace("_", "")
    multipliers = {
        "hz": 1.0,
        "khz": 1e3,
        "k": 1e3,
        "mhz": 1e6,
        "m": 1e6,
        "ghz": 1e9,
        "g": 1e9,
    }
    for suffix, mult in sorted(multipliers.items(), key=lambda item: -len(item[0])):
        if text.endswith(suffix):
            return float(text[: -len(suffix)]) * mult
    return float(text)


def plot_spectrum(iq: np.ndarray, fs_hz: float, center_hz: float, png_path: Path) -> None:
    if iq.size < 2048:
        raise RuntimeError("Not enough IQ samples to draw a spectrum")

    nfft = min(262144, 1 << int(math.floor(math.log2(iq.size))))
    start = max(0, (iq.size - nfft) // 2)
    block = iq[start : start + nfft].astype(np.complex64)
    block -= np.mean(block)
    window = np.hanning(nfft).astype(np.float32)
    spec = np.fft.fftshift(np.fft.fft(block * window))
    power = (np.abs(spec) ** 2) / (np.sum(window**2) * (32768.0**2))
    power_db = 10.0 * np.log10(power + 1e-20)
    freq_mhz = (center_hz + np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / fs_hz))) / 1e6

    noise_floor = float(np.percentile(power_db, 20))
    peak_idx = int(np.argmax(power_db))
    peak_freq_mhz = float(freq_mhz[peak_idx])
    peak_db = float(power_db[peak_idx])

    plt.figure(figsize=(12, 6), dpi=140)
    plt.plot(freq_mhz, power_db, linewidth=0.8, color="#114f8b")
    plt.axvline(center_hz / 1e6, color="#b04428", linestyle="--", linewidth=0.9, label="Center")
    plt.scatter([peak_freq_mhz], [peak_db], color="#c93422", s=18, zorder=3)
    plt.text(
        peak_freq_mhz,
        peak_db,
        f"  peak {peak_freq_mhz:.6f} MHz",
        va="bottom",
        fontsize=8,
    )
    plt.title(
        f"SDRplay RSP1 spectrum, center {center_hz / 1e6:.6f} MHz, Fs {fs_hz / 1e6:.3f} MS/s"
    )
    plt.xlabel("Frequency (MHz)")
    plt.ylabel("Power (dBFS/bin)")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()

    print(f"Peak: {peak_freq_mhz:.6f} MHz, {peak_db:.1f} dBFS/bin")
    print(f"Approx noise floor (20th percentile): {noise_floor:.1f} dBFS/bin")


def capture(args: argparse.Namespace) -> tuple[Path, Path, int]:
    api = load_api()
    selected = DeviceT()
    selected_ok = False
    api_open = False

    chunks_i: list[np.ndarray] = []
    chunks_q: list[np.ndarray] = []
    total_samples = 0
    target_samples = int(args.fs * args.seconds)
    finished = threading.Event()
    overload_events = 0
    gain_change_events = 0

    def stream_a(xi, xq, params, num_samples, reset, context):
        nonlocal total_samples
        if num_samples == 0 or finished.is_set():
            return
        count = int(num_samples)
        i_arr = np.ctypeslib.as_array(xi, shape=(count,)).copy()
        q_arr = np.ctypeslib.as_array(xq, shape=(count,)).copy()
        chunks_i.append(i_arr)
        chunks_q.append(q_arr)
        total_samples += count
        if total_samples >= target_samples:
            finished.set()

    def stream_b(xi, xq, params, num_samples, reset, context):
        return

    def event_cb(event_id, tuner, params, context):
        nonlocal overload_events, gain_change_events
        if event_id == 0:
            gain_change_events += 1
        elif event_id == 1 and params and params.contents.powerOverloadParams.powerOverloadChangeType == 0:
            overload_events += 1

    stream_a_cb = STREAM_CALLBACK(stream_a)
    stream_b_cb = STREAM_CALLBACK(stream_b)
    event_cb_fn = EVENT_CALLBACK(event_cb)
    callbacks = CallbackFnsT(stream_a_cb, stream_b_cb, event_cb_fn)

    try:
        check(api, api.sdrplay_api_Open(), "Open")
        api_open = True

        version = ct.c_float()
        check(api, api.sdrplay_api_ApiVersion(ct.byref(version)), "ApiVersion")
        print(f"SDRplay API version: {version.value:.2f}")
        if version.value + 1e-3 < 3.09:
            print("Warning: this script was written for API 3.09+", file=sys.stderr)

        check(api, api.sdrplay_api_LockDeviceApi(), "LockDeviceApi")
        try:
            devices = (DeviceT * MAX_DEVICES)()
            num_devices = ct.c_uint(0)
            check(
                api,
                api.sdrplay_api_GetDevices(devices, ct.byref(num_devices), MAX_DEVICES),
                "GetDevices",
            )
            if num_devices.value == 0:
                raise RuntimeError("No SDRplay devices found")

            selected = devices[0]
            selected.tuner = TUNER_A
            serial = bytes(selected.SerNo).split(b"\0", 1)[0].decode(errors="replace")
            print(f"Selected device: serial={serial}, hwVer={selected.hwVer}")
            check(api, api.sdrplay_api_SelectDevice(ct.byref(selected)), "SelectDevice")
            selected_ok = True
        finally:
            check(api, api.sdrplay_api_UnlockDeviceApi(), "UnlockDeviceApi")

        params_pp = ct.POINTER(DeviceParamsT)()
        check(
            api,
            api.sdrplay_api_GetDeviceParams(selected.dev, ct.byref(params_pp)),
            "GetDeviceParams",
        )
        if not params_pp:
            raise RuntimeError("GetDeviceParams returned a null parameter pointer")

        configure_device(
            params_pp.contents,
            args.freq,
            args.fs,
            args.bw,
            args.agc,
            args.agc_setpoint,
            args.gain_reduction,
            args.lna_state,
        )

        print(
            "Capture config: "
            f"freq={args.freq / 1e6:.6f} MHz, "
            f"fs={args.fs / 1e6:.3f} MS/s, "
            f"bw={choose_bw(args.bw) / 1000:.3f} MHz, "
            f"seconds={args.seconds:.2f}, "
            f"AGC={'on' if args.agc else 'off'}, "
            f"AGC setpoint={args.agc_setpoint} dBFS"
        )

        check(api, api.sdrplay_api_Init(selected.dev, ct.byref(callbacks), None), "Init")
        got_data = finished.wait(timeout=max(args.seconds + 5.0, 8.0))
        check(api, api.sdrplay_api_Uninit(selected.dev), "Uninit")

        if not got_data and total_samples == 0:
            raise RuntimeError("Timed out without receiving any IQ samples")

        i = np.concatenate(chunks_i)[:target_samples]
        q = np.concatenate(chunks_q)[:target_samples]
        if i.size != q.size or i.size == 0:
            raise RuntimeError("Invalid IQ capture length")

        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"rsp1_{args.freq / 1e6:.6f}MHz_{int(time.time())}"
        raw_path = args.out_dir / f"{stem}_iq_i16le.bin"
        png_path = args.out_dir / f"{stem}_spectrum.png"

        interleaved = np.empty(i.size * 2, dtype=np.int16)
        interleaved[0::2] = i.astype(np.int16, copy=False)
        interleaved[1::2] = q.astype(np.int16, copy=False)
        interleaved.tofile(raw_path)

        iq = i.astype(np.float32) + 1j * q.astype(np.float32)
        plot_spectrum(iq, args.fs, args.freq, png_path)

        print(f"Captured samples: {i.size}")
        print(f"Gain change events reported: {gain_change_events}")
        print(f"Overload events reported: {overload_events}")
        print(f"Raw IQ saved: {raw_path}")
        print(f"Spectrum PNG saved: {png_path}")
        return raw_path, png_path, i.size
    finally:
        if selected_ok:
            try:
                api.sdrplay_api_Uninit(selected.dev)
            except Exception:
                pass
            try:
                api.sdrplay_api_ReleaseDevice(ct.byref(selected))
            except Exception:
                pass
        if api_open:
            try:
                api.sdrplay_api_Close()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freq", type=parse_freq, default=parse_freq("100MHz"))
    parser.add_argument("--fs", type=parse_freq, default=parse_freq("2MHz"))
    parser.add_argument("--bw", type=parse_freq, default=parse_freq("1.536MHz"))
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--out-dir", type=Path, default=Path("rsp1_capture"))
    parser.add_argument("--gain-reduction", type=int, default=40)
    parser.add_argument("--lna-state", type=int, default=0)
    parser.add_argument("--agc-setpoint", type=int, default=-60)
    parser.add_argument("--agc", action="store_true", default=True)
    parser.add_argument("--no-agc", action="store_false", dest="agc")
    args = parser.parse_args()

    if args.seconds <= 0:
        raise ValueError("--seconds must be positive")
    if args.fs <= 0:
        raise ValueError("--fs must be positive")
    if args.bw <= 0:
        raise ValueError("--bw must be positive")

    capture(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
