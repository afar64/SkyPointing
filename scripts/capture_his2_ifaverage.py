"""Capture linear-power spectra while displaying the real IF Average sliding spectrum."""
import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import queue
import sys
import time
import uuid

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import astro_math
from ad9361_receiver import Ad9361Receiver
from hi_band_coverage import inspect_coverage
from ifaverage_plugin import IFAveragePlugin
from ifaverage_rf_cycles import OFF_SKY_TOL_DEG, validate_reference_pair


def near_target_is_safe(result, error_deg, mapped, target_az, target_el, *, celestial):
    """Accept a stopped near-target move only under the final sky gate.

    The mount controller's 0.25 deg encoder deadband can stop at a stable
    residual slightly above the precise encoder target. The subsequent
    observation_at/separation gate remains authoritative for the sky error.
    """
    if not celestial or result.get('arrived') or mapped is None:
        return False
    message = str(result.get('message', ''))
    if '0.25' not in message or error_deg > .50:
        return False
    return separation(mapped['az_deg'], mapped['el_deg'], target_az, target_el) <= OFF_SKY_TOL_DEG
from pointing_model import forward, separation
from star_ptz_window import (CAL_REFERENCE_KEYS, GOTO_SETTLE_DELTA_DEG, OBSERVATION_ENCODER_TOL_DEG,
                             reachable_pan_tilt)
from telescope_coordinates import date_to_j2000, j2000_to_date

SKY_TARGETS = {'cygnus-hi': astro_math.galactic_to_equatorial(80., 0.), 'm31': (10.6847, 41.26875)}


class CaptureQualityError(RuntimeError):
    """A finished integration failed exposure or IQ integrity checks."""


def horizontal_at(station, icrs, when):
    lst = astro_math.lst_deg(astro_math.julian_day(when), station['lon'])
    az, el = astro_math.ra_dec_to_alt_az(*j2000_to_date(*icrs, when), station['lat'], lst)
    if not 0 < el <= 90:
        raise ValueError(f'Target below the horizon at {when.isoformat()}')
    return az, el


def observation_at(station, feedback, when):
    az, el = forward(station, feedback['pan_deg'], feedback['tilt_deg'])
    lst = astro_math.lst_deg(astro_math.julian_day(when), station['lon'])
    ra, dec = date_to_j2000(*astro_math.alt_az_to_ra_dec(az, el, station['lat'], lst), when)
    return dict(ra_deg=ra, dec_deg=dec, midpoint_utc=when.isoformat(), lat_deg=station['lat'],
                lon_deg=station['lon'], height_m=station['alt'])


async def capture(client, control_dir, destination, seconds, groups, level, cycle=None,
                  expected_lo_hz=None, required_rf_hz=None, sky_cycle=None, segments=1,
                  fixed_points=None, min_effective_seconds=None, *, celestial_points=None,
                  before_point=None, hidden=False):
    modes = (cycle, sky_cycle, fixed_points, celestial_points)
    if sum(mode is not None for mode in modes) > 1 or any(
            points is not None and not points for points in (fixed_points, celestial_points)):
        raise ValueError('Provide one capture mode and at least one point')
    if before_point is not None and celestial_points is None:
        raise ValueError('A before-point hook requires celestial scan points')
    async def call(name, **args):
        result = await client.call_tool(name, args)
        if result.is_error:
            raise RuntimeError(' '.join(part.text for part in result.content))
        return result.structured_content

    async def pose(*, moving=False):
        status = await call('app_status')
        pointing = status['snapshot']['pointing']
        feedback = pointing.get('feedback') or {}
        if (status['stale'] or not pointing['connected'] or feedback.get('stale', True)
                or status['age_seconds'] + feedback['age_seconds'] > 2.5
                or any(not 0 <= feedback.get(key, math.nan) < 360 for key in ('pan_deg', 'tilt_deg'))
                or (not moving and pointing['goto_in_progress']) or pointing['tracking']
                or pointing['mcp_motion_fault'] or pointing['external_control_active']
                or pointing.get('manual_motion_active', True)
                or not math.isfinite(feedback.get('sampled_at_unix', math.nan))
                or pointing['scan']['phase'] != 'idle'):
            raise RuntimeError('Mount must be connected, stationary, and reporting fresh feedback')
        active = pointing['calibration']
        if (active.get('geometry') != calibration['geometry']
                or active.get('reference') != calibration['reference']):
            raise RuntimeError('Active mount calibration differs from the observation profile')
        return feedback, pointing, feedback['sampled_at_unix']

    source = json.loads((control_dir / 'source_settings.json').read_text(encoding='utf-8-sig'))['slots'][0]
    station = json.loads((control_dir / 'star_ptz.json').read_text(encoding='utf-8-sig'))
    calibration = dict(geometry={k: station.get(k) for k in CAL_REFERENCE_KEYS + ('pointing_model',)},
                       reference=None if station.get('pointing_model') else station.get('calibration_reference'))
    if forward(station, 0., 0.) is None:
        raise RuntimeError('The observation profile has no mount calibration')
    await pose()
    if source['ad9361_protocol'] != 'HIS2' or source['agc'] or source['rtl_agc']:
        raise RuntimeError('Expected a fixed-gain HIS2 profile')
    plugin = IFAveragePlugin(hidden=hidden)
    receiver_config = None

    def offer(rx, block):
        nonlocal receiver_config
        if receiver_config is None:
            receiver_config = dict(source='HIS2', bandwidth_hz=rx.bandwidth_hz, gain_db=rx.gain_db,
                                   agc=rx.agc, rtl_agc=rx.rtl_agc, ppm=rx.ppm,
                                   configuration_authority=rx.configuration_authority)
            plugin.register_capture_context(1, receiver_config)
        plugin.submit(block, 1, rx.center_hz, rx.sample_rate_hz, burst=True)

    receiver = Ad9361Receiver(queue.Queue(maxsize=1), source['ad9361_bind_host'], source['ad9361_port'],
                              protocol='HIS2', board_host=source['ad9361_board_host'],
                              board_port=source['ad9361_board_port'], on_complete_block=offer)

    async def request(command, **args):
        return await asyncio.to_thread(plugin.request, command, **args)

    async def scan(command, **args):
        return await asyncio.to_thread(plugin.request_scan, command, **args)

    async def slew(az, el):
        start, _, _ = await pose()
        reading = {'pan': start['pan_deg'], 'tilt': start['tilt_deg']}
        limits = {'low': station.get('pan_block_low'), 'high': station.get('pan_block_high')}
        pan, tilt = reachable_pan_tilt(station, az, el, reading, limits)
        target = dict(pan_deg=pan, tilt_deg=tilt)
        preview = await call('mount_slew_encoder', preview=True, precise=True, **target)
        if preview['state'] != 'preview' or ((cycle is not None or fixed_points is not None or celestial_points is not None)
                                             and max(map(abs, preview['delta_deg'])) > 100):
            raise RuntimeError(f'Unexpected slew path: {preview}')
        last = None
        try:
            reply = await call('mount_slew_encoder', preview=False, precise=True, **target)
            command_id = reply['command_id']
            print(json.dumps(dict(event='slew', az_deg=az, el_deg=el, reply=reply)), flush=True)
            deadline = time.monotonic() + 95
            while time.monotonic() < deadline:
                await asyncio.sleep(.65)
                feedback, p, seq = await pose(moving=True)
                if any(not min(start[k], target[k])-3 <= feedback[k] <= max(start[k], target[k])+3 for k in target):
                    raise RuntimeError('Unexpected encoder trajectory')
                result = p['goto_result']
                if not p['goto_in_progress'] and result and result.get('command_id') == command_id:
                    error = max(abs(feedback[k]-target[k]) for k in target)
                    exact = result['arrived'] and error <= OBSERVATION_ENCODER_TOL_DEG
                    mapped = feedback.get('mapped')
                    # A stopped near-target move can satisfy the sky tolerance even
                    # when the pan axis narrowly misses the precise encoder tolerance.
                    near = near_target_is_safe(result, error, mapped, az, el,
                                               celestial=celestial_points is not None)
                    if not (exact or near):
                        raise RuntimeError(f'Mount did not arrive: {result}')
                    if last is not None and seq <= last[0]:
                        continue
                    if last and max(abs(feedback[k]-last[1][k]) for k in target) <= GOTO_SETTLE_DELTA_DEG:
                        if near:
                            print(json.dumps(dict(event='near_target_accepted', encoder_error_deg=error,
                                                  requested=target, actual=feedback)), flush=True)
                            return {axis: feedback[axis] for axis in target}
                        return target
                    last = seq, feedback
            raise TimeoutError('Mount did not settle')
        except BaseException:
            await call('mount_stop')
            raise

    def counters():
        telem = receiver.telemetry()
        return {k: telem[k] for k in ('received_packets', 'complete_blocks', 'incomplete_blocks',
                                     'missing_blocks', 'invalid_packets', 'transient_socket_errors')} | {
            'bridge_dropped_blocks': plugin.dropped_blocks, 'plugin_dropped_samples': plugin.plugin_dropped_samples}

    off_reference = None

    async def position_for_integration(az_el):
        await request('average', action='pause')
        if segments > 1:
            # Clear the display at the change of direction, never between segments.
            await request('average', action='reset')
        target = await slew(*az_el)
        await asyncio.sleep(2)
        await request('average', action='resume')
        return target

    async def acquire(role, duration, az_el=None, icrs=None):
        nonlocal off_reference
        requested_icrs = list(icrs) if icrs is not None else None
        half_dwell = timedelta(seconds=duration / 2)
        if icrs is not None:
            az_el = horizontal_at(station, icrs, datetime.now(timezone.utc) + half_dwell)
        target = await position_for_integration(az_el) if az_el is not None else None
        point_id = uuid.uuid4().hex
        ready = None
        for _ in range(24):
            await asyncio.sleep(.5)
            ready = await scan('status')
            if ready['ready'] and receiver.configuration_authority == 'HIS2_firmware_radio_readback':
                break
        else:
            raise RuntimeError(f'No confirmed AD9361 input: {receiver.last_error}; {ready}')
        if segments > 1 and ready.get('max_segments', 1) < segments:
            raise RuntimeError('This IF Average host does not support the requested segment count')
        for attempt in range(2):
            start_pose, _, _ = await pose()
            if target and max(abs(start_pose[k]-target[k]) for k in target) > OBSERVATION_ENCODER_TOL_DEG:
                raise RuntimeError('Mount left its accepted position before acquisition')
            projected_mid = datetime.now(timezone.utc) + half_dwell
            planned = observation_at(station, start_pose, projected_mid)
            if icrs is None:
                break
            error = separation(*icrs, planned['ra_deg'], planned['dec_deg'])
            if error <= OFF_SKY_TOL_DEG:
                break
            if attempt:
                raise RuntimeError(f'{role} is {error:.2f} degrees from target after the corrective slew')
            print(json.dumps(dict(event='pointing_correction', role=role, error_deg=error)), flush=True)
            target = await position_for_integration(horizontal_at(station, icrs, projected_mid))
        before = counters()
        pair_member = dict(requested_icrs_deg=requested_icrs,
                           observation=planned, pose=start_pose, pointing_calibration=calibration)
        if role == 'off_after' and off_reference is not None:
            validate_reference_pair(off_reference, pair_member)
        print(json.dumps({'event': 'capture_start', 'role': role, 'seconds_wall': duration, 'settings': expected,
                          'pose': start_pose, 'radio_readback': receiver.telemetry()['radio_metadata']}), flush=True)
        await scan('begin', point_id=point_id, expected_config_id=ready['config_id'],
                   duration_seconds=duration, segment_count=segments)
        deadline = time.monotonic() + duration + 6
        while time.monotonic() < deadline:
            await asyncio.sleep(2)
            end_pose, _, _ = await pose()
            if max(abs(start_pose[key]-end_pose[key]) for key in ('pan_deg', 'tilt_deg')) > .15:
                await scan('cancel', point_id=point_id)
                raise RuntimeError('Mount moved during acquisition')
            result = await scan('poll', point_id=point_id)
            if result['state'] == 'complete':
                break
            if result['state'] != 'collecting':
                reason = result['reason']
                if reason == 'input_reset':
                    diagnostics = plugin.diagnostics_progress(time.monotonic())
                    raise CaptureQualityError(
                        f'{role}: IF Average input reset during integration; diagnostics={json.dumps(diagnostics, ensure_ascii=False)}')
                diagnostics = plugin.diagnostics_progress(time.monotonic())
                raise RuntimeError(f'Plugin point failed: {reason}; diagnostics={json.dumps(diagnostics, ensure_ascii=False)}')
        else:
            raise TimeoutError('Plugin point did not finish')
        if segments > 1 and len(result.get('segments') or []) != segments:
            raise RuntimeError('Incomplete segmented measurement')
        await request('average', action='pause')
        display = await request('status', spectrum=True)
        mid = datetime.fromtimestamp((result['first_callback_utc_unix']+result['last_callback_utc_unix'])/2,
                                     tz=timezone.utc)
        observation = observation_at(station, start_pose, mid)
        pointing_error = (separation(*icrs, observation['ra_deg'], observation['dec_deg'])
                          if icrs is not None else None)
        record = dict(role=role, data_origin='real_ad9361_his2', pose=start_pose, end_pose=end_pose,
                      optical_confirmed=False, pointing_calibration=calibration,
                      rf_coverage=rf_coverage, requested_icrs_deg=requested_icrs, pointing_error_deg=pointing_error,
                      observation=observation, radio_readback=receiver.telemetry()['radio_metadata'],
                      receiver_config=receiver_config, capture=result, display=display,
                      counter_delta={key: value-before[key] for key, value in counters().items()})
        path = destination / f'{role}.json'
        with path.open('x', encoding='utf-8') as out:
            json.dump(record, out, indent=2, allow_nan=False)
        if min_effective_seconds is not None:
            from ifaverage_rf_cycles import LOSSES
            losses = {key: record['counter_delta'][key] for key in LOSSES if record['counter_delta'][key]}
            if losses or result['dropped_samples'] or result['effective_seconds'] < min_effective_seconds:
                raise CaptureQualityError(f'{role} did not pass exposure and IQ loss checks: {losses}; '
                                          f'effective_seconds={result["effective_seconds"]:.3f}; '
                                          f'dropped_samples={result["dropped_samples"]}')
        if pointing_error is not None and pointing_error > OFF_SKY_TOL_DEG:
            raise RuntimeError(f'{role} is {pointing_error:.2f} degrees from its requested sky position')
        print(json.dumps({'event': 'capture_saved', 'path': str(path),
                          'frame_count': result['frame_count'], 'effective_seconds': result['effective_seconds'],
                          'sliding_window_seconds': display['sliding_window_seconds'],
                          'counter_delta': record['counter_delta']}), flush=True)
        if role == 'off_before':
            off_reference = record
        elif role == 'off_after' and off_reference is not None:
            validate_reference_pair(off_reference, record)

    expected = dict(frame_size=2048, intermediate=100, dynamic_groups=groups, dc_removal=True,
                    display_gain=15, display_level=level, unlimited_average=False)
    success = False
    stopped_app = False
    rf_coverage = None
    try:
        plugin.start()
        for _ in range(120):
            if plugin.ready or plugin.failed:
                break
            await asyncio.sleep(.1)
        if not plugin.ready:
            raise RuntimeError(plugin.message)
        if segments > 1 and (await scan('status')).get('max_segments', 1) < segments:
            raise RuntimeError('This IF Average host does not support the requested segment count')
        await request('average', action='sliding')
        applied = await request('configure', fft_size=2048, intermediate=100, dynamic_groups=groups,
                                dc_removal=True, display_gain=15, display_level=level, statistics=True)
        if any(applied.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f'IF Average setting readback mismatch: {applied}')
        state = await call('receiver_get')
        if state['state'] == 'receiving':
            await call('receiver_run', running=False)
            stopped_app = True
        elif state['state'] != 'stopped':
            raise RuntimeError(f'App receiver is not stopped: {state}')
        receiver.start(freq_hz=source['center_hz'], fs_hz=float(source['fs_mhz'])*1e6,
                       bw_hz=float(source['bw_mhz'])*1e6, gain_reduction=float(source['gain_db']))
        for _ in range(24):
            radio = receiver.telemetry()['radio_metadata']
            if radio is not None and receiver.configuration_authority == 'HIS2_firmware_radio_readback':
                break
            if receiver.last_error:
                raise RuntimeError(receiver.last_error)
            await asyncio.sleep(.5)
        else:
            raise RuntimeError('No live HIS2 tuning readback; no slew or capture started')
        if expected_lo_hz is not None and abs(radio['center_hz'] - expected_lo_hz) > 5:
            raise RuntimeError(f"HIS2 LO read back {radio['center_hz']} Hz, expected {expected_lo_hz} Hz")
        if required_rf_hz is not None:
            coverage = inspect_coverage(required_rf_hz, [radio])
            if not coverage.complete:
                raise RuntimeError(f'Board tuning leaves uncovered RF intervals (Hz): {coverage.missing_hz}')
            rf_coverage = asdict(coverage)
        if sky_cycle is not None:
            on, off = sky_cycle
            now = datetime.now(timezone.utc)
            horizontal_at(station, on, now)
            horizontal_at(station, off, now)
            await acquire('off_before', seconds, icrs=off)
            await acquire('on', seconds, icrs=on)
            await acquire('off_after', seconds, icrs=off)
            await slew(*horizontal_at(station, on, datetime.now(timezone.utc)))
        elif celestial_points is not None:
            for role, icrs in celestial_points:
                if before_point is not None:
                    await before_point(role, icrs)
                await acquire(role, seconds, icrs=icrs)
        elif fixed_points is not None:
            for role, direction in fixed_points:
                if callable(direction):
                    direction = await direction()
                if direction is None:
                    continue
                await acquire(role, seconds, az_el=direction)
        elif cycle is None:
            await acquire('capture', seconds)
        else:
            on, off = cycle[:2], cycle[2:]
            for role, direction, duration in [('off_before', off, seconds), ('on', on, seconds),
                                              ('off_after', off, seconds)]:
                await acquire(role, duration, direction)
            await slew(*on)
        success = True
    finally:
        try:
            receiver.stop()
        finally:
            try:
                if fixed_points is not None or celestial_points is not None or not success:
                    plugin.close()
            finally:
                if stopped_app:
                    await call('receiver_run', running=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--host', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=110.)
    parser.add_argument('--segments', type=int, default=1,
                        help='Split each dwell into 1 to 8 raw PSD segments without resetting IQ between them')
    parser.add_argument('--groups', type=int, default=1053)
    parser.add_argument('--level', type=int, default=36)
    parser.add_argument('--expected-lo-hz', type=int, help='Require this board LO readback within 5 Hz')
    parser.add_argument('--require-rf-mhz', nargs=2, type=float, metavar=('LOW', 'HIGH'),
                        help='Require usable coverage of this single-tuning interval before slewing')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cycle', nargs=4, type=float, metavar=('ON_AZ', 'ON_EL', 'OFF_AZ', 'OFF_EL'),
                      help='Observe OFF, ON, OFF, then return to ON using fixed horizontal directions')
    mode.add_argument('--sky-target', choices=SKY_TARGETS, help='Slew to the celestial ON target for a referenced cycle')
    parser.add_argument('--off-icrs', nargs=2, type=float, metavar=('RA_DEG', 'DEC_DEG'),
                        help='Reference direction in ICRS degrees. Repeat the same encoder pose after ON.')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 120 or not 1 <= args.groups <= 8192 or not -300 <= args.level <= 100:
        parser.error('seconds, groups, or level out of range')
    if not 1 <= args.segments <= min(8, args.seconds):
        parser.error('segments must be 1 to 8, with at least 1 second per segment')
    if args.cycle and not all(90 <= az <= 205 and 48 <= el <= 80 for az, el in
                              (args.cycle[:2], args.cycle[2:])):
        parser.error('This station cycle is restricted to its previously exercised southeast sector')
    sky_cycle = None
    if args.sky_target:
        if (args.off_icrs is None or not 0 <= args.off_icrs[0] < 360 or not -90 <= args.off_icrs[1] <= 90
                or args.require_rf_mhz is None or args.expected_lo_hz is None):
            parser.error('A sky target requires --off-icrs, --expected-lo-hz and --require-rf-mhz')
        sky_cycle = (SKY_TARGETS[args.sky_target], tuple(args.off_icrs))
    data, output = args.data.resolve(strict=True), args.output.resolve()
    os.environ['RTL_SDR_IFAVERAGE_HOST_DIR'] = str(args.host.resolve(strict=True))
    output.mkdir(parents=True, exist_ok=False)
    os.environ['RTL_SDR_DATA_DIR'] = str(output)
    server = StdioServerParameters(command=sys.executable, args=[str(ROOT / 'scripts/observatory_mcp.py'),
                                                                '--data', str(data), '--pid', str(args.pid)] +
                                   (['--allow-motion'] if args.cycle or sky_cycle else []))
    async with stdio_client(server) as streams, ClientSession(*streams) as client:
        await client.initialize()
        await capture(client, data, output, args.seconds, args.groups, args.level, args.cycle,
                      args.expected_lo_hz, None if args.require_rf_mhz is None else
                      tuple(x * 1e6 for x in args.require_rf_mhz), sky_cycle=sky_cycle, segments=args.segments)


if __name__ == '__main__':
    asyncio.run(main())
