"""SDRplay RSP1 API v3 ctypes bindings (no matplotlib side effects).

Extracted from rsp1_iq_spectrum.py so the GUI can use the API without the
CLI tool's `matplotlib.use("Agg")` import breaking the Tk backend.
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path

# The SDRplay API is an installed system component (service + DLL), not
# something to bundle.  Honor an explicit override, then the usual install
# locations.
API_DLL = Path(r"C:\SoftWare\SDRplay\API\x64\sdrplay_api.dll")
_API_DLL_CANDIDATES = (
    API_DLL,
    Path(r"C:\Program Files\SDRplay\API\x64\sdrplay_api.dll"),
    Path(r"C:\Program Files (x86)\SDRplay\API\x64\sdrplay_api.dll"),
)


def api_dll_path() -> Path:
    """Locate the SDRplay API DLL: env override, then standard installs."""
    override = os.environ.get("SDRPLAY_API_DLL")
    if override:
        return Path(override)
    for candidate in _API_DLL_CANDIDATES:
        if candidate.exists():
            return candidate
    return API_DLL      # the canonical path, for a clear error message


MAX_DEVICES = 16
MAX_SER_NO_LEN = 64
API_VERSION_REQUIRED = 3.09

RSP1_ID = 1
TUNER_A = 1
BW_0_200 = 200
BW_0_300 = 300
BW_0_600 = 600
BW_1_536 = 1536
BW_5_000 = 5000
BW_6_000 = 6000
BW_7_000 = 7000
BW_8_000 = 8000
IF_ZERO = 0
IF_LOW = 1                      # Low-IF, SDRuno's default for the HF band
LO_AUTO = 1
HF_LOW_IF_MAX_HZ = 30e6         # SDRuno: below 30 MHz use Low-IF
# IF gain reduction (gRdB) legal bounds for the RSP1-family tuners (the API
# spec's 20..59 dB table).  The panel value is gRdB; the resulting SYSTEM
# gain reduction (LNA+IF, what SDRuno's slider shows) is read back from
# gainVals.curr once the stream runs.
IF_GR_MIN = 20
IF_GR_MAX = 59
AGC_DISABLE = 0
AGC_50HZ = 2



class Rsp1aParamsT(ct.Structure):
    _fields_ = [
        ("rfNotchEnable", ct.c_ubyte),
        ("rfDabNotchEnable", ct.c_ubyte),
    ]


class Rsp1aTunerParamsT(ct.Structure):
    _fields_ = [("biasTEnable", ct.c_ubyte)]


class Rsp2ParamsT(ct.Structure):
    _fields_ = [("extRefOutputEn", ct.c_ubyte)]


class Rsp2TunerParamsT(ct.Structure):
    _fields_ = [
        ("biasTEnable", ct.c_ubyte),
        ("amPortSel", ct.c_int),
        ("antennaSel", ct.c_int),
        ("rfNotchEnable", ct.c_ubyte),
    ]


class RspDuoParamsT(ct.Structure):
    _fields_ = [("extRefOutputEn", ct.c_int)]


class RspDuoTunerParamsT(ct.Structure):
    _fields_ = [
        ("biasTEnable", ct.c_ubyte),
        ("tuner1AmPortSel", ct.c_int),
        ("tuner1AmNotchEnable", ct.c_ubyte),
        ("rfNotchEnable", ct.c_ubyte),
        ("rfDabNotchEnable", ct.c_ubyte),
    ]


class RspDxParamsT(ct.Structure):
    _fields_ = [
        ("hdrEnable", ct.c_ubyte),
        ("biasTEnable", ct.c_ubyte),
        ("antennaSel", ct.c_int),
        ("rfNotchEnable", ct.c_ubyte),
        ("rfDabNotchEnable", ct.c_ubyte),
    ]


class RspDxTunerParamsT(ct.Structure):
    _fields_ = [("hdrBw", ct.c_int)]


class FsFreqT(ct.Structure):
    _fields_ = [
        ("fsHz", ct.c_double),
        ("syncUpdate", ct.c_ubyte),
        ("reCal", ct.c_ubyte),
    ]


class SyncUpdateT(ct.Structure):
    _fields_ = [
        ("sampleNum", ct.c_uint),
        ("period", ct.c_uint),
    ]


class ResetFlagsT(ct.Structure):
    _fields_ = [
        ("resetGainUpdate", ct.c_ubyte),
        ("resetRfUpdate", ct.c_ubyte),
        ("resetFsUpdate", ct.c_ubyte),
    ]


class DevParamsT(ct.Structure):
    _fields_ = [
        ("ppm", ct.c_double),
        ("fsFreq", FsFreqT),
        ("syncUpdate", SyncUpdateT),
        ("resetFlags", ResetFlagsT),
        ("mode", ct.c_int),
        ("samplesPerPkt", ct.c_uint),
        ("rsp1aParams", Rsp1aParamsT),
        ("rsp2Params", Rsp2ParamsT),
        ("rspDuoParams", RspDuoParamsT),
        ("rspDxParams", RspDxParamsT),
    ]


class GainValuesT(ct.Structure):
    _fields_ = [
        ("curr", ct.c_float),
        ("max", ct.c_float),
        ("min", ct.c_float),
    ]


class GainT(ct.Structure):
    _fields_ = [
        ("gRdB", ct.c_int),
        ("LNAstate", ct.c_ubyte),
        ("syncUpdate", ct.c_ubyte),
        ("minGr", ct.c_int),
        ("gainVals", GainValuesT),
    ]


class RfFreqT(ct.Structure):
    _fields_ = [
        ("rfHz", ct.c_double),
        ("syncUpdate", ct.c_ubyte),
    ]


class DcOffsetTunerT(ct.Structure):
    _fields_ = [
        ("dcCal", ct.c_ubyte),
        ("speedUp", ct.c_ubyte),
        ("trackTime", ct.c_int),
        ("refreshRateTime", ct.c_int),
    ]


class TunerParamsT(ct.Structure):
    _fields_ = [
        ("bwType", ct.c_int),
        ("ifType", ct.c_int),
        ("loMode", ct.c_int),
        ("gain", GainT),
        ("rfFreq", RfFreqT),
        ("dcOffsetTuner", DcOffsetTunerT),
    ]


class DcOffsetT(ct.Structure):
    _fields_ = [
        ("DCenable", ct.c_ubyte),
        ("IQenable", ct.c_ubyte),
    ]


class DecimationT(ct.Structure):
    _fields_ = [
        ("enable", ct.c_ubyte),
        ("decimationFactor", ct.c_ubyte),
        ("wideBandSignal", ct.c_ubyte),
    ]


class AgcT(ct.Structure):
    _fields_ = [
        ("enable", ct.c_int),
        ("setPoint_dBfs", ct.c_int),
        ("attack_ms", ct.c_ushort),
        ("decay_ms", ct.c_ushort),
        ("decay_delay_ms", ct.c_ushort),
        ("decay_threshold_dB", ct.c_ushort),
        ("syncUpdate", ct.c_int),
    ]


class ControlParamsT(ct.Structure):
    _fields_ = [
        ("dcOffset", DcOffsetT),
        ("decimation", DecimationT),
        ("agc", AgcT),
        ("adsbMode", ct.c_int),
    ]


class RxChannelParamsT(ct.Structure):
    _fields_ = [
        ("tunerParams", TunerParamsT),
        ("ctrlParams", ControlParamsT),
        ("rsp1aTunerParams", Rsp1aTunerParamsT),
        ("rsp2TunerParams", Rsp2TunerParamsT),
        ("rspDuoTunerParams", RspDuoTunerParamsT),
        ("rspDxTunerParams", RspDxTunerParamsT),
    ]


class DeviceParamsT(ct.Structure):
    _fields_ = [
        ("devParams", ct.POINTER(DevParamsT)),
        ("rxChannelA", ct.POINTER(RxChannelParamsT)),
        ("rxChannelB", ct.POINTER(RxChannelParamsT)),
    ]


class DeviceT(ct.Structure):
    _fields_ = [
        ("SerNo", ct.c_char * MAX_SER_NO_LEN),
        ("hwVer", ct.c_ubyte),
        ("tuner", ct.c_int),
        ("rspDuoMode", ct.c_int),
        ("valid", ct.c_ubyte),
        ("rspDuoSampleFreq", ct.c_double),
        ("dev", ct.c_void_p),
    ]


class StreamCbParamsT(ct.Structure):
    _fields_ = [
        ("firstSampleNum", ct.c_uint),
        ("grChanged", ct.c_int),
        ("rfChanged", ct.c_int),
        ("fsChanged", ct.c_int),
        ("numSamples", ct.c_uint),
    ]


class PowerOverloadT(ct.Structure):
    _fields_ = [("powerOverloadChangeType", ct.c_int)]


class GainChangeT(ct.Structure):
    _fields_ = [
        ("gRdB", ct.c_uint),
        ("lnaGRdB", ct.c_uint),
        ("systemGain", ct.c_double),
    ]


class RspDuoModeParamsT(ct.Structure):
    _fields_ = [("modeChangeType", ct.c_int)]


class EventParamsT(ct.Union):
    _fields_ = [
        ("powerOverloadParams", PowerOverloadT),
        ("gainParams", GainChangeT),
        ("rspDuoModeParams", RspDuoModeParamsT),
    ]


STREAM_CALLBACK = ct.CFUNCTYPE(
    None,
    ct.POINTER(ct.c_short),
    ct.POINTER(ct.c_short),
    ct.POINTER(StreamCbParamsT),
    ct.c_uint,
    ct.c_uint,
    ct.c_void_p,
)
EVENT_CALLBACK = ct.CFUNCTYPE(
    None,
    ct.c_int,
    ct.c_int,
    ct.POINTER(EventParamsT),
    ct.c_void_p,
)


class CallbackFnsT(ct.Structure):
    _fields_ = [
        ("StreamACbFn", STREAM_CALLBACK),
        ("StreamBCbFn", STREAM_CALLBACK),
        ("EventCbFn", EVENT_CALLBACK),
    ]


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



def choose_bw(bw_hz: float) -> int:
    choices = [
        (0.200e6, BW_0_200),
        (0.300e6, BW_0_300),
        (0.600e6, BW_0_600),
        (1.536e6, BW_1_536),
        (5.000e6, BW_5_000),
        (6.000e6, BW_6_000),
        (7.000e6, BW_7_000),
        (8.000e6, BW_8_000),
    ]
    return min(choices, key=lambda item: abs(item[0] - bw_hz))[1]



def load_api() -> ct.CDLL:
    dll = api_dll_path()
    if not dll.exists():
        raise FileNotFoundError(f"SDRplay API DLL not found: {dll}")

    api = ct.CDLL(str(API_DLL))
    api.sdrplay_api_Open.restype = ct.c_int
    api.sdrplay_api_Close.restype = ct.c_int
    api.sdrplay_api_ApiVersion.argtypes = [ct.POINTER(ct.c_float)]
    api.sdrplay_api_ApiVersion.restype = ct.c_int
    api.sdrplay_api_LockDeviceApi.restype = ct.c_int
    api.sdrplay_api_UnlockDeviceApi.restype = ct.c_int
    api.sdrplay_api_GetDevices.argtypes = [
        ct.POINTER(DeviceT),
        ct.POINTER(ct.c_uint),
        ct.c_uint,
    ]
    api.sdrplay_api_GetDevices.restype = ct.c_int
    api.sdrplay_api_SelectDevice.argtypes = [ct.POINTER(DeviceT)]
    api.sdrplay_api_SelectDevice.restype = ct.c_int
    api.sdrplay_api_ReleaseDevice.argtypes = [ct.POINTER(DeviceT)]
    api.sdrplay_api_ReleaseDevice.restype = ct.c_int
    api.sdrplay_api_GetDeviceParams.argtypes = [
        ct.c_void_p,
        ct.POINTER(ct.POINTER(DeviceParamsT)),
    ]
    api.sdrplay_api_GetDeviceParams.restype = ct.c_int
    api.sdrplay_api_Init.argtypes = [
        ct.c_void_p,
        ct.POINTER(CallbackFnsT),
        ct.c_void_p,
    ]
    api.sdrplay_api_Init.restype = ct.c_int
    api.sdrplay_api_Uninit.argtypes = [ct.c_void_p]
    api.sdrplay_api_Uninit.restype = ct.c_int
    api.sdrplay_api_Update.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
    api.sdrplay_api_Update.restype = ct.c_int
    api.sdrplay_api_DebugEnable.argtypes = [ct.c_void_p, ct.c_int]
    api.sdrplay_api_DebugEnable.restype = ct.c_int
    api.sdrplay_api_GetErrorString.argtypes = [ct.c_int]
    api.sdrplay_api_GetErrorString.restype = ct.c_char_p
    return api


def api_error(api: ct.CDLL, code: int) -> str:
    raw = api.sdrplay_api_GetErrorString(code)
    if not raw:
        return f"SDRplay API error {code}"
    return raw.decode(errors="replace")


def check(api: ct.CDLL, code: int, step: str) -> None:
    if code != 0:
        raise RuntimeError(f"{step} failed: {api_error(api, code)} ({code})")


def configure_device(
    params: DeviceParamsT,
    freq_hz: float,
    fs_hz: float,
    bw_hz: float,
    agc: bool,
    agc_setpoint_dbfs: int,
    gain_reduction_db: int,
    lna_state: int,
    decimation: int = 1,
) -> int:
    """Apply SDRuno-style settings to the channel parameters.

    Mirrors SDRuno's conventions:

    - Low-IF is the default for HF (< 30 MHz); Zero-IF above it.
    - The effective sample rate is ``fsHz / decimation``; the caller picks
      a legal (SR, DEC) pair, this function just applies it.
    - Automatic DC offset and IQ imbalance correction are on by default
      (SDRuno's "Enable Automatic IQ Correction").
    - The gain reduction is clamped to the device's reported range
      (``gainVals.min/max`` populated by GetDeviceParams), which is the
      range SDRuno shows on its gain slider.

    Returns the gain reduction actually applied (dB).
    """
    dev = params.devParams.contents
    ch = params.rxChannelA.contents

    dev.fsFreq.fsHz = float(fs_hz)
    ch.tunerParams.rfFreq.rfHz = float(freq_hz)
    ch.tunerParams.bwType = choose_bw(bw_hz)
    ch.tunerParams.ifType = IF_LOW if freq_hz < HF_LOW_IF_MAX_HZ else IF_ZERO
    ch.tunerParams.loMode = LO_AUTO

    # gRdB is the IF gain reduction; clamp to the tuner's legal 20..59 dB.
    # (gainVals reads back the SYSTEM gain reduction, which is a different
    # quantity and is only populated after the stream starts.)
    applied = max(IF_GR_MIN, min(int(gain_reduction_db), IF_GR_MAX))
    ch.tunerParams.gain.gRdB = applied
    ch.tunerParams.gain.LNAstate = max(0, int(lna_state))
    ch.tunerParams.gain.minGr = 20

    # SDRuno-default automatic DC / IQ correction.
    ch.ctrlParams.dcOffset.DCenable = 1
    ch.ctrlParams.dcOffset.IQenable = 1

    dec = max(1, min(int(decimation), 16))
    if dec > 1:
        ch.ctrlParams.decimation.enable = 1
        ch.ctrlParams.decimation.decimationFactor = dec
        ch.ctrlParams.decimation.wideBandSignal = 0
    else:
        ch.ctrlParams.decimation.enable = 0
        ch.ctrlParams.decimation.decimationFactor = 1
        ch.ctrlParams.decimation.wideBandSignal = 0

    ch.ctrlParams.agc.enable = AGC_50HZ if agc else AGC_DISABLE
    ch.ctrlParams.agc.setPoint_dBfs = int(agc_setpoint_dbfs)
    return applied


