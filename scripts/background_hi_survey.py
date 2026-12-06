"""Run a bounded, pauseable HI revisit queue through the running SkyPointing app."""
import argparse
import asyncio
from contextlib import contextmanager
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
from capture_his2_ifaverage import CAL_REFERENCE_KEYS, ROOT, CaptureQualityError, capture, horizontal_at
from survey_hi_strip import LO_HZ, SCIENCE_BAND, write_json
from survey_script import atomic_json, encoder_pose_allowed, live_instance, night_at, safe_limits
from star_ptz_window import reachable_pan_tilt
from pointing_model import forward, separation
import astro_math as astro


ZONE = timezone(timedelta(hours=8))
MOTION_FLAGS = ('tracking', 'manual_motion_active', 'external_control_active', 'mcp_motion_fault')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def now():
    return datetime.now(timezone.utc)


def choose_recent(first, repeats, threshold):
    original = {row['point']: row for row in first}
    recent = {name: (datetime.fromisoformat(row['midpoint_utc']), row['narrow_rts_lab_r'])
              for name, row in original.items()}
    for report in repeats:
        for row in report:
            name = row['point']
            when = datetime.fromisoformat(row['repeat_midpoint_utc'])
            if name in recent and when > recent[name][0]:
                recent[name] = when, row['repeated_r']
    return sorted((dict(point=name, icrs_deg=original[name]['icrs_deg'],
                        galactic_deg=original[name].get('galactic_deg'), r=score, last_utc=when.isoformat())
                   for name, (when, score) in recent.items() if math.isfinite(score) and score < threshold),
                  key=lambda point: (point['r'], point['point']))


def rank_targets(candidates, route):
    reachable, deferred = [], []
    for point in sorted(candidates, key=lambda p: (p['r'], p['point'])):
        try:
            prediction = route(point['icrs_deg'])
        except ValueError as exc:
            deferred.append(dict(point, reason=str(exc)))
        else:
            reachable.append(dict(point, route=prediction))
    return reachable, deferred


def station_reading(status, config, *, moving=False):
    if status['stale']:
        raise RuntimeError('SkyPointing status is stale. Restore the observatory window.')
    snapshot = status['snapshot']
    p = snapshot.get('pointing') or {}
    f = p.get('feedback') or {}
    if (not p.get('connected') or f.get('stale', True)
            or status['age_seconds'] + f.get('age_seconds', math.inf) > 2.5):
        raise RuntimeError('Mount is disconnected or its encoder feedback is stale.')
    if snapshot['channels'][0]['state'] != 'stopped':
        raise RuntimeError('The main window receiver must be stopped for background capture.')
    if (p['scan']['phase'] != 'idle' or any(p.get(k) for k in MOTION_FLAGS)
            or (p.get('goto_in_progress') and not moving)):
        raise RuntimeError('Mount is busy or reported a motion fault.')
    bounds = safe_limits(config, dict(low=config['pan_block_low'], high=config['pan_block_high']))
    if bounds is None:
        raise RuntimeError('The background queue requires configured software limits.')
    keys = ('pan_low', 'pan_high', 'tilt_min', 'tilt_max')
    cal = p['calibration']
    if cal['encoder_limits_deg'] != dict(zip(keys, bounds, strict=True)):
        raise RuntimeError('Live encoder limits differ from the observation profile.')
    if 'calibration_reference' in config:
        geometry = {key: config.get(key) for key in CAL_REFERENCE_KEYS + ('pointing_model',)}
        reference = None if config.get('pointing_model') else config['calibration_reference']
        if (cal['geometry'] != geometry or cal['reference'] != reference):
            raise RuntimeError('Live calibration differs from the observation profile.')
    pan, tilt = f['pan_deg'], f['tilt_deg']
    if not encoder_pose_allowed(pan, tilt, bounds):
        raise RuntimeError('Current encoder pose is outside the configured limits.')
    return dict(pan=pan, tilt=tilt)


def waypoint_pans(start_pan, target_pan):
    path = []
    while abs(target_pan-start_pan) > 90.:
        start_pan += math.copysign(78., target_pan-start_pan)
        path.append(start_pan)
    return path


def solar_at(config, at):
    jd = astro.julian_day(at)
    return astro.ra_dec_to_alt_az(*astro.sun_ra_dec(jd), config['lat'], astro.lst_deg(jd,config['lon']))


SUN_CLEARANCE_DEG = 50.
SLEW_ENVELOPE_PAD_DEG = 3.


def require_solar_slew_clear(config, start_pose, end_pose, at, seconds):
    """Prove clearance over the two-axis envelope, including asynchronous travel."""
    sun = solar_at(config, at)
    # The Sun moves less than 0.005 degrees/s in the fixed horizontal frame.
    cutoff = SUN_CLEARANCE_DEG + seconds * .005
    boxes = [tuple((min(a, b)-SLEW_ENVELOPE_PAD_DEG, max(a, b)+SLEW_ENVELOPE_PAD_DEG)
                   for a, b in zip(start_pose, end_pose, strict=True))]
    while boxes:
        box = boxes.pop()
        center = tuple((lo + hi)/2 for lo, hi in box)
        widths = [hi - lo for lo, hi in box]
        direction = forward(config, *center)
        distance = separation(*sun, *direction) if direction is not None else 0.
        # Changing either encoder axis by a degree moves the beam by at most a degree.
        if distance - sum(widths)/2 >= cutoff:
            continue
        if distance < cutoff or max(widths) <= 1.:
            raise ValueError('Encoder slew envelope overlaps the solar exclusion area.')
        axis = 0 if widths[0] >= widths[1] else 1
        lo, hi = box[axis]
        for interval in ((lo, center[axis]), (center[axis], hi)):
            child = list(box)
            child[axis] = interval
            boxes.append(tuple(child))


def predict(config, icrs, start, reading, duration, *, allow_waypoints=False,
            allow_daylight=False, sun_avoidance=True):
    limits = dict(low=config['pan_block_low'], high=config['pan_block_high'])
    waypoints = []
    if allow_waypoints:
        midpoint = start + timedelta(seconds=duration/2)
        az, el = horizontal_at(config, icrs, midpoint)
        pan, _ = reachable_pan_tilt(config, az, el, reading, limits)
        waypoints = waypoint_pans(reading['pan'],pan)
    span = math.ceil(duration + 100 + 80*len(waypoints))
    final_pan = waypoints[-1] if waypoints else reading['pan']
    checks = sorted({0, 30, math.ceil(duration/2), *range(60,span,30), span})
    last = None
    estimates = {}
    origin = reading['pan'], reading['tilt']
    final_origin = final_pan, reading['tilt']
    check_slew_clearance = allow_daylight and sun_avoidance
    if check_slew_clearance:
        previous = origin
        for pan in waypoints:
            end = pan, reading['tilt']
            require_solar_slew_clear(config, previous, end, start, span)
            previous = end
    for seconds in checks:
        at = start + timedelta(seconds=seconds)
        if not allow_daylight and not night_at(at.timestamp(), config['lat'], config['lon']):
            raise ValueError('Outside night window (solar elevation above -6 degrees).')
        az, el = horizontal_at(config, icrs, at)
        if sun_avoidance and separation(*solar_at(config, at), az, el) < SUN_CLEARANCE_DEG:
            raise ValueError(f'Within {SUN_CLEARANCE_DEG:g} degrees of the Sun.')
        enc = reachable_pan_tilt(config, az, el, reading, limits)
        if max(abs(enc[0]-final_pan), abs(enc[1]-reading['tilt'])) > 95.:
            raise ValueError('Outside the single-slew encoder budget from the current pose.')
        if last is not None and max(abs(a-b) for a,b in zip(enc,last,strict=True)) > 12.:
            raise ValueError('Encoder solution changes branch or crosses too close to the zenith.')
        if check_slew_clearance:
            require_solar_slew_clear(config, final_origin, enc, start, span)
        last = enc
        estimates[seconds] = dict(az_deg=az, el_deg=el, encoder_deg=enc)
    return dict(estimates[math.ceil(duration/2)], waypoint_pans=waypoints)


def status_and_plan(args, candidates):
    config = read(args.data/'star_ptz.json')
    current, _ = live_instance(args.data, args.pid, require_control=True)
    reading = station_reading(current, config)
    at = now()
    reachable, deferred = rank_targets(candidates, lambda icrs: predict(
        config, icrs, at, reading, args.seconds, allow_waypoints=args.allow_waypoints,
        allow_daylight=getattr(args, 'allow_daylight', False),
        sun_avoidance=getattr(args, 'sun_avoidance', True)))
    return config, dict(checked_local=at.astimezone(ZONE).isoformat(), pose=reading,
                        reachable=reachable, deferred=deferred)


@contextmanager
def station_lock(data):
    from msvcrt import LK_NBLCK, locking
    with (data/'background_hi_survey.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            locking(handle.fileno(), LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another background HI worker owns this station.') from exc
        yield


class GuardedClient:
    def __init__(self, client, config, *, protected_seconds=None):
        self.client, self.config = client, config
        self.goto_id = None
        self.protected_seconds = protected_seconds

    async def call_tool(self, name, arguments):
        if name == 'receiver_run':
            raise RuntimeError('The background worker cannot change the main window receiver state.')
        if name == 'mount_slew_encoder' and not arguments['preview'] and self.protected_seconds is not None:
            measurement = await self.client.call_tool('app_status', {})
            if measurement.is_error:
                raise RuntimeError('Could not verify live pose before solar-protected slew.')
            pose = station_reading(measurement.structured_content, self.config)
            require_solar_slew_clear(self.config, (pose['pan'], pose['tilt']),
                                     (arguments['pan_deg'], arguments['tilt_deg']),
                                     now(), self.protected_seconds)
        result = await self.client.call_tool(name, arguments)
        if result.is_error:
            return result
        if name == 'mount_slew_encoder' and not arguments['preview']:
            self.goto_id = result.structured_content['command_id']
        if name == 'app_status':
            status = result.structured_content
            p = status['snapshot'].get('pointing') or {}
            finished = p.get('goto_result') or {}
            if not p.get('goto_in_progress') and finished.get('command_id') == self.goto_id:
                self.goto_id = None
            station_reading(status, self.config, moving=self.goto_id is not None)
        return result


def export_point(directory, row):
    """Publish one point's full dwell; leave the acquisition archive available for calibration."""
    name = row['role']
    if not name.startswith('point_') or not name[6:].isascii() or not name[6:].isdigit():
        raise ValueError(f'Invalid survey point: {name!r}')
    cap = row['capture']
    settings = cap['config']
    power = cap['mean_power_linear']
    n = settings['nfft']
    if (cap['state'] != 'complete' or len(power) != n
            or not all(math.isfinite(value) and value >= 0 for value in power)):
        raise ValueError(f'Invalid completed integration for {name}')
    radio = row['radio_readback']
    center, rate = radio['center_hz'], radio['sample_rate_hz']
    midpoint = datetime.fromisoformat(row['observation']['midpoint_utc']).astimezone(ZONE)
    am_pm = 'AM' if midpoint.hour < 12 else 'PM'
    stamp = f'{midpoint.month}/{midpoint.day}/{midpoint.year} {midpoint.hour % 12 or 12}:{midpoint:%M:%S} {am_pm}'
    excluded = settings['excluded_bins']
    center_bin = f' ExcludedCenterBin:{n//2}' if n//2 in excluded else ''
    dc = str(settings['dc_removal'])
    seconds = cap['effective_seconds']
    header = (f'{stamp}  Counts:{cap["frame_count"]} DCRemoval:{dc}{center_bin}'
              f' EffectiveSeconds:{seconds:.9f} Power:linear_PSD Frequency:MHz\n')
    content = header + ''.join(f'{(center+(i-n//2)*rate/n)/1e6:.9f}  {value:.16e}\n'
                               for i, value in enumerate(power))
    target = directory/f'{name}_integrated.txt'
    if target.exists():
        if target.read_text(encoding='ascii') != content:
            raise FileExistsError(f'Existing TXT differs from the integration: {target}')
        return target
    temp = directory/f'.{name}.{uuid.uuid4().hex}.tmp'
    with temp.open('x',encoding='ascii',newline='\r\n') as handle:
        handle.write(content)
    temp.rename(target)
    return target


def export_completed(directory, follow):
    """Publish completed points for a worker started before TXT export was added."""
    published = set()
    while True:
        status = read(directory/'status.json')
        for entry in status['completed']:
            name = entry['point']
            if name not in published:
                target = export_point(directory, read(Path(entry['capture'])))
                print(json.dumps({'event':'point_txt_ready','point':name,'path':str(target)}),flush=True)
                published.add(name)
        if not follow or status['phase'] in ('complete','failed','stopped','no_reachable_targets'):
            return
        time.sleep(1.)


async def preposition_for_point(client, config, icrs, duration, *, allow_daylight=False, sun_avoidance=True):
    async def call(name, **arguments):
        reply = await client.call_tool(name, arguments)
        if reply.is_error:
            raise RuntimeError(' '.join(part.text for part in reply.content))
        return reply.structured_content

    for _ in range(4):
        status = await call('app_status')
        reading = station_reading(status,config)
        at = now()
        route = predict(config, icrs, at, reading, duration, allow_waypoints=True,
                        allow_daylight=allow_daylight, sun_avoidance=sun_avoidance)
        if not route['waypoint_pans']:
            return
        start_pan, tilt = reading['pan'], reading['tilt']
        end_pan = route['waypoint_pans'][0]
        goal = dict(pan_deg=end_pan,tilt_deg=tilt)
        if sun_avoidance:
            for t in (at, at+timedelta(seconds=80)):
                sun = solar_at(config, t)
                for step in range(28):
                    pan = start_pan + (end_pan-start_pan)*step/27
                    if separation(*sun, *forward(config, pan, tilt)) < SUN_CLEARANCE_DEG:
                        raise RuntimeError('Intermediate path enters the solar exclusion area.')
        preview = await call('mount_slew_encoder',preview=True,precise=True,**goal)
        if preview['state'] != 'preview' or max(map(abs,preview['delta_deg'])) > 95.:
            raise RuntimeError('Unexpected intermediate slew preview.')
        try:
            reply = await call('mount_slew_encoder',preview=False,precise=True,**goal)
            print(json.dumps(dict(event='waypoint_slew',reply=reply)),flush=True)
            last = None
            deadline = time.monotonic()+80.
            while time.monotonic() < deadline:
                await asyncio.sleep(.65)
                status = await call('app_status')
                p = status['snapshot']['pointing']
                feedback = p['feedback']
                if (not min(start_pan,end_pan)-3 <= feedback['pan_deg'] <= max(start_pan,end_pan)+3
                        or abs(tilt-feedback['tilt_deg']) > 3.):
                    raise RuntimeError('Intermediate slew departed from its previewed path.')
                result = p.get('goto_result') or {}
                if p['goto_in_progress'] or result.get('command_id') != reply['command_id']:
                    continue
                error = max(abs(feedback[k]-goal[k]) for k in goal)
                if error > .5 or (not result['arrived'] and '0.25' not in result.get('message','')):
                    raise RuntimeError(f'Intermediate slew did not arrive: {result}')
                if (last and feedback['sampled_at_unix'] > last['sampled_at_unix']
                        and max(abs(feedback[k]-last[k]) for k in goal) <= .10):
                    break
                last = feedback
            else:
                raise TimeoutError('Intermediate slew did not settle.')
        except BaseException:
            await call('mount_stop')
            raise
    raise RuntimeError('Intermediate slew limit exceeded.')


class RFValidationError(RuntimeError):
    """The capture was archived but the receiver power check rejected it."""


async def run(args, candidates):
    if not (args.host/'IFAverageHost.exe').is_file():
        raise FileNotFoundError('Missing IFAverageHost.exe in the selected host directory.')
    with station_lock(args.data):
        out = args.output
        allow_daylight = getattr(args, 'allow_daylight', False)
        sun_avoidance = getattr(args, 'sun_avoidance', True)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out/'job.json', dict(station=str(args.data), app_pid=args.pid, source=str(args.source),
                                       comparisons=[str(p) for p in args.comparison], seconds=args.seconds,
                                       max_points=args.max_points, threshold=args.threshold, candidates=candidates,
                                       allow_daylight=allow_daylight, sun_avoidance=sun_avoidance))
        atomic_json(out/'command.json', dict(action='pause' if args.start_paused else 'resume'))
        completed, rejected, skipped = [], [], []
        attempts = {}
        pending = candidates.copy()

        def set_status(phase, **extra):
            status = dict(phase=phase, completed=completed, rejected=rejected, skipped=skipped,
                          worker_pid=os.getpid(),
                          time_local=now().astimezone(ZONE).isoformat(), **extra)
            atomic_json(out/'status.json', status)
            print(json.dumps(status, ensure_ascii=False), flush=True)

        os.environ['RTL_SDR_DATA_DIR'] = str(out)
        os.environ['RTL_SDR_IFAVERAGE_HOST_DIR'] = str(args.host)
        server = StdioServerParameters(command=sys.executable,args=[str(ROOT/'scripts/observatory_mcp.py'),
            '--data',str(args.data),'--pid',str(args.pid),'--allow-motion'])
        try:
            while pending and len(completed)+len(skipped) < args.max_points:
                command = read(out/'command.json')['action']
                if command == 'stop':
                    set_status('stopped')
                    return
                if command == 'pause':
                    set_status('paused', message='Mount and receiver available to the main window.')
                    while read(out/'command.json')['action'] == 'pause':
                        await asyncio.sleep(1)
                    continue
                config, plan = status_and_plan(args, pending)
                if not plan['reachable']:
                    set_status('no_reachable_targets', plan=plan)
                    return
                target = plan['reachable'][0]
                name = target['point']
                if read(out/'command.json')['action'] != 'resume':
                    continue
                attempt = attempts.get(name, 0) + 1
                attempts[name] = attempt
                destination = out if attempt == 1 else out/'retries'/name
                destination.mkdir(parents=True, exist_ok=True)
                archive = destination/f'{name}.json'
                set_status('capturing', active=target, attempt=attempt, plan=plan)
                quality_error = None
                async with stdio_client(server) as (reader, writer), ClientSession(reader, writer) as client:
                    await client.initialize()
                    protected_seconds = args.seconds + 100 if allow_daylight and sun_avoidance else None
                    guarded = GuardedClient(client, config, protected_seconds=protected_seconds)
                    if args.allow_waypoints and target['route']['waypoint_pans']:
                        await preposition_for_point(guarded,config,target['icrs_deg'],args.seconds,
                                                    allow_daylight=allow_daylight,
                                                    sun_avoidance=sun_avoidance)
                    try:
                        await capture(guarded, args.data, destination, args.seconds, 1053, 1, expected_lo_hz=LO_HZ,
                                      required_rf_hz=SCIENCE_BAND, celestial_points=[(name,target['icrs_deg'])],
                                      hidden=True, segments=3, min_effective_seconds=args.seconds-1.)
                    except CaptureQualityError as exc:
                        quality_error = str(exc)
                if quality_error is not None:
                    failure = dict(point=name, attempt=attempt, error=quality_error)
                    if archive.is_file():
                        failure['capture'] = str(archive)
                    else:
                        failure_record = destination/f'{name}_failure.json'
                        write_json(failure_record, dict(failure, recorded_utc=now().isoformat()))
                        failure['failure_record'] = str(failure_record)
                    rejected.append(failure)
                    if attempt == 2:
                        skipped.append(name)
                        pending = [p for p in pending if p['point'] != name]
                    set_status('point_rejected', last=name, will_retry=attempt == 1)
                    continue
                record = read(archive)
                if validator := getattr(args, 'validate_capture', None):
                    validator(archive, record)
                txt = export_point(out, record)
                completed.append(dict(point=name, effective_seconds=record['capture']['effective_seconds'],
                                      capture=str(archive), txt=str(txt)))
                pending = [p for p in pending if p['point'] != name]
                set_status('point_saved', last=name)
            set_status('complete' if read(out/'command.json')['action']!='stop' else 'stopped')
        except Exception as exc:
            detail = exc
            while isinstance(detail, ExceptionGroup) and len(detail.exceptions) == 1:
                detail = detail.exceptions[0]
            set_status('failed', error=str(detail), **({'rf_check': str(detail)}
                       if isinstance(detail, RFValidationError) else {}))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('plan','run'):
        p = commands.add_parser(action)
        p.add_argument('--data',type=Path,required=True)
        p.add_argument('--pid',type=int,required=True)
        p.add_argument('--source',type=Path,required=True,help='First-visit processed summary.json')
        p.add_argument('--comparison',type=Path,action='append',default=[],help='Repeat comparison.json (repeatable)')
        p.add_argument('--threshold',type=float,default=.75)
        p.add_argument('--seconds',type=float,default=120.)
        p.add_argument('--point',action='append',help='Limit the queue to these point IDs (repeatable)')
        p.add_argument('--allow-waypoints',action='store_true',help='Enable bounded intermediate pan-only moves')
        if action == 'run':
            p.add_argument('--host',type=Path,required=True)
            p.add_argument('--output',type=Path,required=True)
            p.add_argument('--max-points',type=int,default=3)
            p.add_argument('--start-paused',action='store_true')
    control = commands.add_parser('control')
    control.add_argument('output',type=Path)
    control.add_argument('command',choices=('pause','resume','stop','status'))
    publish = commands.add_parser('export-completed')
    publish.add_argument('output',type=Path)
    publish.add_argument('--follow',action='store_true')
    args = parser.parse_args()
    if args.action == 'export-completed':
        export_completed(args.output.resolve(strict=True),args.follow)
        return
    if args.action == 'control':
        status = read(args.output/'status.json')
        if args.command == 'status':
            print(json.dumps(status,ensure_ascii=False,indent=2))
        elif status['phase'] in ('paused','capturing','point_saved','point_rejected'):
            atomic_json(args.output/'command.json',dict(action=args.command,id=uuid.uuid4().hex))
            print(json.dumps(dict(requested=args.command,worker_phase=status['phase'])))
        else:
            parser.error(f"Worker phase is {status['phase']}")
        return
    if not (10 <= args.seconds <= 120 and -.99 <= args.threshold <= 1):
        parser.error('Use 10-120 seconds and a threshold within -0.99 to 1.')
    args.data = args.data.resolve(strict=True)
    args.source = args.source.resolve(strict=True)
    reports = [read(path) for path in args.comparison]
    for report in reports:
        original = Path(report['source_run']).resolve()
        if args.source != original/'processed/summary.json':
            parser.error(f'Repeat report refers to another first-visit run: {original}')
    candidates = choose_recent(read(args.source)['points'], [r['points'] for r in reports], args.threshold)
    if args.point:
        selected = set(args.point)
        if selected - {p['point'] for p in candidates}:
            parser.error('Selected points must exist and meet the correlation threshold.')
        candidates = [p for p in candidates if p['point'] in selected]
    if args.action == 'plan':
        _, plan = status_and_plan(args,candidates)
        print(json.dumps(plan,ensure_ascii=False,indent=2))
    else:
        args.host = args.host.resolve(strict=True)
        args.output = args.output.resolve()
        if not 1 <= args.max_points <= 29:
            parser.error('Use 1-29 points per worker run.')
        asyncio.run(run(args,candidates))


if __name__ == '__main__':
    main()
