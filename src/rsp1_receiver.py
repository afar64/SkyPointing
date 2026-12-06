"""SDRplay RSP1 receiver backend with the same interface as RtlSdrReceiver.

The GUI's analysis pipeline expects ``(i, q)`` numpy int16 pairs in
``iq_queue`` — exactly what the SDRplay stream callback delivers — so the
whole DSP/integration/radiometer chain works unchanged.

Parameter changes restart the stream (Uninit + re-Init), mirroring the RTL
backend's relaunch-then-reconfigure approach and avoiding the API's
reason-flag pitfalls.
"""

from __future__ import annotations

import ctypes as ct
import queue
import threading
import time

import numpy as np

from rtl_sdr_receiver import enqueue_latest

# SDRuno's Zero-IF lattice for the RSP1 family: system sample rates are the
# integer MHz values 2..10, decimation 1/2/4/8/16, effective = SR / DEC.
SDRUNO_SYSTEM_RATES_MHZ = tuple(range(2, 11))
SDRUNO_DECIMATIONS = (1, 2, 4, 8, 16)


def sdruno_rate_plan(requested_hz: float) -> tuple[float, int, float]:
    """Pick the SDRuno-legal (system rate, decimation, effective rate).

    Minimises |effective - requested| over the SR 2..10 MHz / DEC
    1,2,4,8,16 lattice, preferring no decimation on ties."""
    request_mhz = max(0.05, float(requested_hz) / 1e6)
    best = None
    for sys_mhz in SDRUNO_SYSTEM_RATES_MHZ:
        for dec in SDRUNO_DECIMATIONS:
            effective = sys_mhz / dec
            err = abs(effective - request_mhz)
            key = (round(err, 6), dec)          # prefer DEC 1 on ties
            if best is None or key < best[0]:
                best = (key, sys_mhz, dec, effective)
    _key, sys_mhz, dec, effective = best
    return float(sys_mhz) * 1e6, dec, effective * 1e6


class Rsp1Receiver:
    """Own an SDRplay RSP1 through the official API v3 DLL."""

    def __init__(self, iq_queue: queue.Queue, remote_host=None, remote_port: int = 0) -> None:
        del remote_host, remote_port    # USB-only backend; kept for interface parity
        self.iq_queue = iq_queue
        self.initialized = False
        self.dropped_chunks = 0
        self.overload_events = 0
        self.gain_change_events = 0
        self.reset_events = 0
        # SDRplay is inherently zero-IF quadrature: no mode forcing needed.
        self.quadrature_mode_forced = True
        self.last_clip_ratio = 0.0
        self.last_error = ""
        self.serial = ""
        self.tuner_type = 0
        self.tuner_gain_count = 0
        self.ppm = 0.0                  # not applicable; kept for parity
        self.agc = True
        self.gain_db = 40.0
        self.lna_state = 0
        self.agc_setpoint = -60
        self.center_hz = 0.0
        self.sample_rate_hz = 0.0
        self.bandwidth_hz = 1.536e6
        self.samples_published = 0
        # SDRuno-style plan actually applied: the stream delivers
        # sys_rate / decimation, which the GUI must use for the frequency
        # axis and the integration timing.
        self.effective_sample_rate_hz = 0.0
        self.system_sample_rate_hz = 0.0
        self.decimation = 1
        self.gain_reduction_applied = 0.0
        self.gain_range_db: tuple[float, float] = (0.0, 0.0)
        self._range_checked = False

        self._lock = threading.RLock()
        self._api = None                # ctypes CDLL
        self._selected = None           # DeviceT
        self._params = None             # POINTER(DeviceParamsT)
        self._callbacks = None          # must outlive Init
        self._stream_a_cb = None
        self._stream_b_cb = None
        self._event_cb = None
        self._device_selected = False
        self._api_open = False

    # ---------- lifecycle ----------
    def start(
        self,
        *,
        freq_hz: float,
        fs_hz: float,
        bw_hz: float,
        agc: bool,
        agc_setpoint: int,
        gain_reduction: int,
        lna_state: int,
        rtl_agc: bool = False,
        ppm: float = 0.0,
    ) -> None:
        del rtl_agc, ppm               # RTL-only controls
        with self._lock:
            self.center_hz = float(freq_hz)
            self.sample_rate_hz = float(fs_hz)
            self.bandwidth_hz = float(bw_hz)
            self.agc = bool(agc)
            self.agc_setpoint = int(agc_setpoint)
            self.gain_db = max(0.0, float(gain_reduction))
            self.lna_state = int(lna_state)
            self._launch()

    def _launch(self) -> None:
        self._teardown()
        try:
            self._bring_up()
        except Exception as exc:
            self._teardown()
            self.initialized = False
            self.last_error = f"SDRplay 启动失败：{exc}"
            raise

    def _bring_up(self) -> None:
        import sdrplay_api as api_mod

        self._api = api_mod.load_api()
        api = self._api
        api_mod.check(api, api.sdrplay_api_Open(), "Open")
        self._api_open = True

        api_mod.check(api, api.sdrplay_api_LockDeviceApi(), "LockDeviceApi")
        try:
            devices = (api_mod.DeviceT * api_mod.MAX_DEVICES)()
            num = ct.c_uint(0)
            api_mod.check(
                api,
                api.sdrplay_api_GetDevices(devices, ct.byref(num), api_mod.MAX_DEVICES),
                "GetDevices",
            )
            if num.value == 0:
                raise RuntimeError("未发现 SDRplay 设备（请确认 RSP1 已插入且 SDRplay API 服务在运行）")
            self._selected = devices[0]
            self._selected.tuner = api_mod.TUNER_A
            self.serial = bytes(self._selected.SerNo).split(b"\0", 1)[0].decode(errors="replace")
            self.tuner_type = int(self._selected.hwVer)
            api_mod.check(api, api.sdrplay_api_SelectDevice(ct.byref(self._selected)),
                          "SelectDevice")
            self._device_selected = True
        finally:
            api_mod.check(api, api.sdrplay_api_UnlockDeviceApi(), "UnlockDeviceApi")

        params_pp = ct.POINTER(api_mod.DeviceParamsT)()
        api_mod.check(
            api,
            api.sdrplay_api_GetDeviceParams(self._selected.dev, ct.byref(params_pp)),
            "GetDeviceParams",
        )
        if not params_pp:
            raise RuntimeError("GetDeviceParams 返回空参数指针")
        self._params = params_pp

        # SDRuno's SR/DEC lattice: apply the legal pair closest to the
        # requested rate and report the effective rate actually streamed.
        sys_rate_hz, dec, effective_hz = sdruno_rate_plan(self.sample_rate_hz)
        ch = params_pp.contents.rxChannelA.contents
        self.gain_range_db = (float(ch.tunerParams.gain.gainVals.min),
                              float(ch.tunerParams.gain.gainVals.max))
        applied_gr = api_mod.configure_device(
            params_pp.contents,
            self.center_hz,
            sys_rate_hz,
            self.bandwidth_hz,
            self.agc,
            self.agc_setpoint,
            self.gain_db,
            self.lna_state,
            decimation=dec,
        )
        self.system_sample_rate_hz = sys_rate_hz
        self.decimation = dec
        self.effective_sample_rate_hz = effective_hz
        self.gain_reduction_applied = float(applied_gr)
        self._range_checked = False

        def stream_a(xi, xq, params, num_samples, reset, context):
            if num_samples == 0:
                return
            if not self._range_checked and self._params is not None:
                # The API fills gainVals (min/max/curr) only once the stream
                # is running; learn the device's legal gain range here so
                # later applies can clamp to it (SDRuno's slider range).
                try:
                    ch = self._params.contents.rxChannelA.contents
                    lo = float(ch.tunerParams.gain.gainVals.min)
                    hi = float(ch.tunerParams.gain.gainVals.max)
                    if hi > lo:
                        self.gain_range_db = (lo, hi)
                    cur = float(ch.tunerParams.gain.gainVals.curr)
                    if cur > 0.0:
                        self.gain_reduction_applied = cur
                except Exception:
                    pass
                self._range_checked = True
            count = int(num_samples)
            i_arr = np.ctypeslib.as_array(xi, shape=(count,)).copy()
            q_arr = np.ctypeslib.as_array(xq, shape=(count,)).copy()
            if enqueue_latest(self.iq_queue, (i_arr, q_arr)):
                self.dropped_chunks += 1
            self.samples_published += count

        def stream_b(xi, xq, params, num_samples, reset, context):
            return

        def event_cb(event_id, tuner, params, context):
            if event_id == 0:
                self.gain_change_events += 1
            elif event_id == 1 and params and \
                    params.contents.powerOverloadParams.powerOverloadChangeType == 0:
                self.overload_events += 1

        self._stream_a_cb = api_mod.STREAM_CALLBACK(stream_a)
        self._stream_b_cb = api_mod.STREAM_CALLBACK(stream_b)
        self._event_cb = api_mod.EVENT_CALLBACK(event_cb)
        self._callbacks = api_mod.CallbackFnsT(
            self._stream_a_cb, self._stream_b_cb, self._event_cb
        )

        api_mod.check(
            api, api.sdrplay_api_Init(self._selected.dev, ct.byref(self._callbacks), None), "Init"
        )
        self.initialized = True
        self.last_error = ""

    def _teardown(self) -> None:
        with self._lock:
            api = self._api
            if api is None:
                return
            if self.initialized and self._selected is not None:
                try:
                    api.sdrplay_api_Uninit(self._selected.dev)
                except Exception:
                    pass
            if self._device_selected and self._selected is not None:
                try:
                    api.sdrplay_api_ReleaseDevice(ct.byref(self._selected))
                except Exception:
                    pass
            if self._api_open:
                try:
                    api.sdrplay_api_Close()
                except Exception:
                    pass
            self.initialized = False
            self._api = None
            self._selected = None
            self._params = None
            self._callbacks = None
            self._device_selected = False
            self._api_open = False

    def stop(self) -> None:
        self._teardown()

    # ---------- parameter updates (restart-based) ----------
    def _require_running(self) -> None:
        if not self.initialized:
            raise RuntimeError("RSP1 接收机未在运行")

    def set_frequency(self, freq_hz: float) -> None:
        with self._lock:
            self._require_running()
            self.center_hz = float(freq_hz)
            self._launch()
            self.reset_events += 1

    def set_gain(
        self,
        *,
        agc: bool,
        agc_setpoint: int,
        gain_reduction: int,
        lna_state: int,
        rtl_agc: bool = False,
        ppm: float = 0.0,
    ) -> None:
        del rtl_agc, ppm
        with self._lock:
            self._require_running()
            self.agc = bool(agc)
            self.agc_setpoint = int(agc_setpoint)
            self.gain_db = max(0.0, float(gain_reduction))
            self.lna_state = int(lna_state)
            self._launch()
            self.gain_change_events += 1

    def set_bandwidth(self, bw_hz: float) -> None:
        with self._lock:
            if abs(float(bw_hz) - self.bandwidth_hz) < 1.0:
                return
            self.bandwidth_hz = float(bw_hz)
            if self.initialized:
                self._launch()
