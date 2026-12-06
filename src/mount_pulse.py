"""One bounded encoder pulse through the App-owned local COM transport."""
from concurrent.futures import Future
import math
import threading
import time

import ptz_driver as ptd
from survey_script import encoder_pose_allowed, safe_limits

_DIRECTIONS = {
    'pan': (ptd.CMD_LEFT, ptd.CMD_RIGHT),
    'tilt': (ptd.CMD_DOWN, ptd.CMD_UP),
}
_MARGIN = 4.0


class PulseStopUnverified(RuntimeError):
    pass


def _request_stop(ptz):
    try:
        ptz.stop()
    except Exception as exc:
        return exc
    return None


def _read(ptz, limits):
    r = ptz.latest if ptz.connected else None
    if r is None or not 0 <= time.time() - r['t'] <= 1.25:
        raise RuntimeError('短脉冲需要新鲜的两轴角度反馈')
    if not encoder_pose_allowed(r.get('pan'), r.get('tilt'), None):
        raise RuntimeError('短脉冲角度反馈无效')
    if limits is not None:
        lo, hi, down, up = limits
        if not (lo + _MARGIN <= r['pan'] <= hi - _MARGIN
                and down + _MARGIN <= r['tilt'] <= up - _MARGIN):
            raise RuntimeError('距离编码器行程边界不足 4°，拒绝短脉冲')
    return dict(r)


def _verify_stop(ptz, limits, stopped_at):
    deadline = time.monotonic() + 2.5
    samples = []
    while time.monotonic() < deadline:
        latest = _read(ptz, limits)
        if latest['t'] >= stopped_at + .15 and (not samples or latest['t'] > samples[-1]['t']):
            samples.append(latest)
            if any(max(s[a] for s in samples) - min(s[a] for s in samples) > .050001
                   for a in _DIRECTIONS):
                raise RuntimeError('停止后角度仍在变化')
            if len(samples) >= 3 and latest['t'] - samples[0]['t'] >= .45:
                return latest
        time.sleep(.05)
    raise RuntimeError('发出停止后未取得连续稳定的两轴反馈')


def _run(ptz, lock, stop, limits, bit, speed, seconds):
    before = _read(ptz, limits)
    speeds = ptz.pan_speed, ptz.tilt_speed
    attempted = False
    move_error = None
    try:
        with lock:
            if stop.is_set():
                raise RuntimeError('短脉冲已取消')
            before = _read(ptz, limits)
            ptz.pan_speed = ptz.tilt_speed = speed
            attempted = True
            sent_at = time.monotonic()
            ptz.move(bit)
        until = sent_at + seconds
        while not stop.is_set() and (remaining := until - time.monotonic()) > 0:
            r = _read(ptz, limits)
            if max(abs(r[a] - before[a]) for a in _DIRECTIONS) >= 1.5:
                break
            stop.wait(min(.025, remaining))
    except Exception as exc:
        if not attempted:
            raise
        move_error = exc
    finally:
        with lock:
            stop_error = _request_stop(ptz) if attempted else None
            ptz.pan_speed, ptz.tilt_speed = speeds

    try:
        if stop_error is not None:
            raise stop_error
        latest = _verify_stop(ptz, limits, time.time())
    except Exception as exc:
        with lock:
            retry_error = _request_stop(ptz)
        send_status = (f'补发写入异常：{retry_error}' if retry_error is not None
                       else '已补发停止帧')
        try:
            observed = _verify_stop(ptz, limits, time.time())
            read_status = f"补发后编码器读数稳定（{observed['pan']:.2f}° / {observed['tilt']:.2f}°）"
        except RuntimeError as verify_error:
            read_status = f'未确认停稳：{verify_error}'
        # Once a stop failed there is no safe reason to resume automatically.
        # Report the write separately; it does not acknowledge a physical stop.
        raise PulseStopUnverified(f'{exc}；{send_status}；{read_status}；须现场确认') from exc
    if move_error is not None:
        raise move_error
    if stop.is_set():
        raise RuntimeError('短脉冲已取消；编码器已确认停稳')
    return before, latest


def start(sky, *, axis, direction, speed, duration_ms):
    if (axis not in _DIRECTIONS or direction not in ('increase', 'decrease')
            or type(speed) is not int or not 1 <= speed <= 16
            or type(duration_ms) is not int or not 100 <= duration_ms <= 350):
        raise ValueError('需要单轴方向、1～16 档和 100～350 ms 的脉冲时长')
    if (sky is None or sky._survey is not None or sky.track_var.get()
            or not sky._goto_ready(quiet=True) or not isinstance(sky.ptz, ptd.PTZ)):
        raise RuntimeError('短脉冲需要空闲且已标定的本地 COM 云台')
    limits = safe_limits(sky._cfg, sky._pan_limits)
    ptz = sky.ptz
    _read(ptz, limits)
    sign = 1 if direction == 'increase' else -1
    drive_sign = -1 if sky._cfg.get(axis+'_drive_sign') == -1 else 1
    bit = _DIRECTIONS[axis][sign * drive_sign > 0]
    future = Future()
    stop = threading.Event()
    lock = sky._motion_lock
    events = sky._events

    def pulse():
        try:
            before, after = _run(ptz, lock, stop, limits, bit, speed, duration_ms / 1000)
            delta = {a: round(after[a] - before[a], 3) for a in _DIRECTIONS}
            if not all(math.isfinite(v) for v in delta.values()):
                raise RuntimeError('脉冲后角度无效')
            result = dict(axis=axis, direction=direction, speed=speed, duration_ms=duration_ms,
                          encoder_stop_verified=True,
                          before=before, after=after, delta_deg=delta)
            events.put(f'短脉冲 {axis} {direction} {speed} 档：{delta[axis]:+.2f}°')
            future.set_result(result)
        except Exception as exc:
            if isinstance(exc, (PulseStopUnverified, OSError)):
                sky._mcp_motion_fault = str(exc)
            events.put(f'短脉冲中止：{exc}')
            future.set_exception(exc)

    # Use the go-to ownership flag so tracking, jog, other slews and close all interlock.
    sky._goto_stop = stop
    sky._goto_thread = threading.Thread(target=pulse, name='mount-pulse', daemon=True)
    sky._goto_thread.start()
    return future
