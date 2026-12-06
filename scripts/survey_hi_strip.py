"""Capture a 21 cm strip at fixed Galactic latitude."""
import argparse
import asyncio
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from capture_his2_ifaverage import ROOT, capture, horizontal_at
import astro_math as astro
from pointing_model import separation
from star_ptz_window import reachable_pan_tilt
from survey_script import night_at, safe_limits

SCIENCE_BAND = (1420100000., 1420620000.)
LO_HZ = 1420655750


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def coordinates(longitudes, b):
    points = []
    for index, lon in enumerate(longitudes, 1):
        role = f'l{int(lon):03d}_b000' if lon.is_integer() and b == 0 else f'point_{index:03d}'
        points.append(dict(point=role, galactic_deg=[lon, b], icrs_deg=astro.galactic_to_equatorial(lon, b)))
    return points


def route_point(config, icrs, at, reading):
    limits = dict(low=config['pan_block_low'], high=config['pan_block_high'])
    bounds = safe_limits(config, limits)
    if bounds is None:
        raise ValueError('Enable measured software travel limits before running the strip')
    lo, hi, tilt_min, tilt_max = bounds
    az, el = horizontal_at(config, icrs, at)
    jd = astro.julian_day(at)
    sun = astro.ra_dec_to_alt_az(*astro.sun_ra_dec(jd), config['lat'], astro.lst_deg(jd, config['lon']))
    sun_separation = separation(*sun, az, el)
    if sun_separation < 50.:
        raise ValueError(f'Target is {sun_separation:.1f} degrees from the Sun')
    pan, tilt = reachable_pan_tilt(config, az, el, reading, limits)
    if not (lo <= pan <= hi and tilt_min <= tilt <= tilt_max):
        raise ValueError('Target exceeds configured encoder travel')
    if max(abs(pan - reading['pan']), abs(tilt - reading['tilt'])) > 95.:
        raise ValueError('Shortest allowed encoder move exceeds the strip route range')
    return dict(encoder_deg=[pan, tilt], horizontal_deg=[az, el], sun_separation_deg=sun_separation)


async def run(args):
    data = args.data.resolve(strict=True)
    config = json.loads((data/'star_ptz.json').read_text(encoding='utf-8-sig'))
    host = args.host.resolve(strict=True)
    if not (host/'IFAverageHost.exe').is_file():
        raise FileNotFoundError('IF Average host executable is missing')
    home = args.output.resolve()
    points = coordinates(args.longitudes, args.latitude)

    def check_night(start, end):
        if args.unattended and not all(night_at(t.timestamp(), config['lat'], config['lon']) for t in (start, end)):
            raise ValueError('Unattended survey requires the Sun at or below -6 degrees')
    server = StdioServerParameters(command=sys.executable, args=[str(ROOT/'scripts/observatory_mcp.py'),
        '--data', str(data), '--pid', str(args.pid), '--allow-motion'])
    async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
        await client.initialize()

        async def mount_state():
            reply = await client.call_tool('app_status', {})
            if reply.is_error:
                raise RuntimeError('SkyPointing status is unavailable')
            state = reply.structured_content
            snapshot = state['snapshot']
            pointing = snapshot['pointing']
            feedback = pointing.get('feedback') or {}
            if (state['stale'] or not state['control_enabled'] or not pointing['connected']
                or feedback.get('stale', True) or state['age_seconds'] + feedback.get('age_seconds', math.inf) > 2.5
                or pointing['scan']['phase'] != 'idle' or any(pointing[key] for key in
                    ('goto_in_progress', 'tracking', 'manual_motion_active', 'external_control_active', 'mcp_motion_fault'))
                or snapshot['channels'][0]['state'] != 'stopped'):
                raise RuntimeError('Cloud mount or receiver is busy, disconnected, or lacks fresh feedback')
            return pointing, {'pan': feedback['pan_deg'], 'tilt': feedback['tilt_deg']}

        pointing, reading = await mount_state()
        now = datetime.now(timezone.utc)
        check_night(now, now + timedelta(seconds=len(points)*(args.duration + 100)))
        for index, point in enumerate(points):
            estimate = now + timedelta(seconds=40 + args.duration/2 + index*(args.duration + 30))
            point['preview'] = route_point(config, point['icrs_deg'], estimate, reading)
            reading = dict(zip(('pan', 'tilt'), point['preview']['encoder_deg'], strict=True))
        home.mkdir(parents=True)
        write_json(home/'plan.json', dict(created_utc=now.isoformat(), data_dir=str(data), app_pid=args.pid,
            observing_mode='unattended' if args.unattended else 'supervised', targets=points, duration_seconds=args.duration, segments=3,
            calibration=pointing['calibration'], expected_lo_hz=LO_HZ, science_band_hz=SCIENCE_BAND,
            ifaverage=dict(fft=2048, intermediate=100, groups=1053, gain=15, level=1, dc_removal=True)))
        print(json.dumps(dict(event='planned', output=str(home), points=points)), flush=True)
        os.environ['RTL_SDR_DATA_DIR'] = str(home)
        os.environ['RTL_SDR_IFAVERAGE_HOST_DIR'] = str(host)
        approvals = home/'point_releases'
        if not args.unattended:
            approvals.mkdir()

        async def release_point(role, icrs):
            _, here = await mount_state()
            now = datetime.now(timezone.utc)
            route = route_point(config, icrs, now + timedelta(seconds=args.duration/2), here)
            if args.unattended:
                check_night(now, now + timedelta(seconds=args.duration+100))
                return
            nonce = uuid.uuid4().hex
            command = approvals/f'{role}.{nonce}.go'
            write_json(approvals/f'{role}.json', dict(point=role, release_file=command.name, preview=route))
            print(json.dumps(dict(event='waiting_for_point', point=role, release_file=str(command), route=route)), flush=True)
            deadline = time.monotonic() + args.release_timeout
            while not command.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'No operator release for {role}')
                await asyncio.sleep(.3)
            _, here = await mount_state()
            route_point(config, icrs, datetime.now(timezone.utc) + timedelta(seconds=args.duration/2), here)

        await capture(client, data, home, args.duration, 1053, 1, expected_lo_hz=LO_HZ,
                      required_rf_hz=SCIENCE_BAND, celestial_points=[(p['point'], p['icrs_deg']) for p in points],
                      before_point=release_point, hidden=True, segments=3,
                      min_effective_seconds=args.duration - 1)
        write_json(home/'capture_complete.json', dict(points=[p['point'] for p in points],
                   completed_utc=datetime.now(timezone.utc).isoformat()))
        print(json.dumps(dict(event='finished', output=str(home))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='SkyPointing data directory')
    parser.add_argument('--pid', type=int, required=True, help='SkyPointing process owning the mount')
    parser.add_argument('--host', type=Path, required=True, help='IF Average host directory')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the strip')
    parser.add_argument('--longitudes', nargs='+', type=float, default=(100., 90., 80.))
    parser.add_argument('--latitude', type=float, default=0.)
    parser.add_argument('--duration', type=float, default=74.)
    parser.add_argument('--release-timeout', type=float, default=180.)
    parser.add_argument('--unattended', action='store_true', help='Run automatically when the Sun is at or below -6 degrees')
    args = parser.parse_args()
    if (not 1 <= len(args.longitudes) <= 36 or len(set(args.longitudes)) != len(args.longitudes)
        or any(not 0 <= value < 360 for value in args.longitudes) or not -90 <= args.latitude <= 90
        or not 74 <= args.duration <= 600 or not 10 <= args.release_timeout <= 600):
        parser.error('Specify distinct Galactic longitudes, a valid latitude and at least 74 seconds per point')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
