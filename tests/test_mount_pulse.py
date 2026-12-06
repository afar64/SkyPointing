from threading import Event, RLock
from time import time
from types import SimpleNamespace

import pytest

import mount_pulse as mp
import ptz_driver as ptd


LIMITS = (10., 285., 7., 65.)


def test_pulse_rejects_start_near_either_axis_limit():
    ptz = SimpleNamespace(connected=True, latest=dict(pan=90., tilt=10.5, t=time()))
    with pytest.raises(RuntimeError, match='4°'):
        mp._run(ptz, RLock(), Event(), LIMITS, ptd.CMD_RIGHT, 8, .2)


def test_pulse_stops_even_if_the_move_write_raises(monkeypatch):
    sent = []

    def fail(bit):
        sent.append((bit, ptz.pan_speed, ptz.tilt_speed))
        raise OSError('serial write failed')

    ptz = SimpleNamespace(connected=True, latest=dict(pan=90., tilt=18., t=time()),
                          pan_speed=32, tilt_speed=31, move=fail, stop=lambda: sent.append('stop'))
    monkeypatch.setattr(mp, '_verify_stop', lambda mount, limits, stopped_at: mount.latest)
    with pytest.raises(OSError, match='serial write failed'):
        mp._run(ptz, RLock(), Event(), LIMITS, ptd.CMD_UP, 8, .2)
    assert sent == [(ptd.CMD_UP, 8, 8), 'stop']
    assert (ptz.pan_speed, ptz.tilt_speed) == (32, 31)


@pytest.mark.parametrize('fault', [None, 'keeps_moving', 'no_feedback', 'first_write_fails', 'all_writes_fail'])
def test_pulse_requires_stable_feedback_after_stop_and_reissues_stop(monkeypatch, fault):
    elapsed = [0.]
    calls = []

    class Clock:
        def time(self):
            return 100. + elapsed[0]

        def monotonic(self):
            return elapsed[0]

        def wait(self, seconds):
            elapsed[0] += seconds
            return False

        sleep = wait

        def is_set(self):
            return False

    clock = Clock()

    class Mount:
        connected = True
        pan_speed, tilt_speed = 32, 32

        @property
        def latest(self):
            moved = len(calls) > 1 and elapsed[0] >= .36
            if fault == 'no_feedback' and len(calls) > 1:
                return None
            running = fault == 'keeps_moving' and len(calls) == 2 and moved
            pan = 90. + (int(elapsed[0] / .1) * .2 if running else .3 if moved else 0.)
            return dict(pan=pan, tilt=18.,
                        t=100. + int(elapsed[0] / .10) * .10)

        def move(self, bit):
            calls.append((bit, self.pan_speed))

        def stop(self):
            calls.append(clock.monotonic())
            if fault == 'all_writes_fail' or fault == 'first_write_fails' and len(calls) == 2:
                raise ValueError('stop write timed out')

    monkeypatch.setattr(mp, 'time', clock)
    if fault is not None:
        pattern = {
            'keeps_moving': '角度仍在变化.*已补发停止帧.*补发后编码器读数稳定',
            'no_feedback': '已补发停止帧.*未确认停稳',
            'first_write_fails': 'stop write timed out.*已补发停止帧.*补发后编码器读数稳定',
            'all_writes_fail': 'stop write timed out.*补发写入异常',
        }[fault]
        with pytest.raises(mp.PulseStopUnverified, match=pattern):
            mp._run(Mount(), RLock(), clock, LIMITS, ptd.CMD_RIGHT, 8, .2)
        assert len(calls) == 3 and calls[1] == pytest.approx(.2) and calls[2] < .8
        return
    before, after = mp._run(Mount(), RLock(), clock, LIMITS, ptd.CMD_RIGHT, 8, .2)
    assert calls == [(ptd.CMD_RIGHT, 8), pytest.approx(.2)]
    assert (before['pan'], after['pan'], after['tilt']) == (90., 90.3, 18.)
    assert after['t'] >= 100.8


@pytest.mark.parametrize('first_frame', ['lost', 'timeout', 'partial', 'all_timeout'])
def test_com_stop_attempts_all_frames_even_after_a_write_failure(monkeypatch, first_frame):
    writes = []
    moving = [True]

    def write(packet):
        writes.append(packet)
        if first_frame == 'all_timeout' or len(writes) == 1 and first_frame == 'timeout':
            raise OSError('serial timeout')
        if len(writes) == 1:
            return len(packet) - int(first_frame == 'partial')
        moving[0] = False
        return len(packet)

    ptz = ptd.PTZ()
    ptz.ser = SimpleNamespace(write=write)
    monkeypatch.setattr(ptd.time, 'sleep', lambda _: None)
    if first_frame == 'lost':
        ptz.stop()
    else:
        successful_writes = 0 if first_frame == 'all_timeout' else 2
        with pytest.raises(OSError, match=f'{successful_writes}/3'):
            ptz.stop()
    assert writes == [ptd.frame(ptz.addr, 0, 0)] * 3
    assert moving[0] == (first_frame == 'all_timeout')
