"""Choose catalog targets for the App's real IF Average queue."""
from argparse import ArgumentParser
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import time
from urllib.request import ProxyHandler, build_opener
import uuid

import astro_math as am
from observation_scheduler import ObservationJob
import pointing_model as pm
from sky_data import CONSTELLATIONS
from sky_scene import CN_STAR_NAMES
from star_data import STARS

ZONE = timezone(timedelta(hours=8))
MAX_TARGETS = 8
SLEW_BUDGET = 185
ID = re.compile(r'[0-9a-f]{32}')
STOP_ACTIONS = {'stop', 'mount_stop'}


def safe_limits(cal, limits):
    if cal.get('hardware_limits_only') is True:
        return None
    values = (limits.get('low'), limits.get('high'), cal.get('tilt_min'), cal.get('tilt_max'))
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('脚本巡天需要先设置两轴的保守编码器限位')
    lo, hi, down, up = values
    if not (0 < lo < hi < 360 and 0 <= down < up < 90):
        raise ValueError('脚本巡天需要有效的编码器行程，水平不得跨零')
    return values


def encoder_pose_allowed(pan, tilt, bounds):
    if not all(type(v) in (int, float) and 0 <= v < 360 for v in (pan, tilt)):
        return False
    if bounds is None:
        return True
    lo, hi, down, up = bounds
    return lo <= pan <= hi and down <= tilt <= up


def night_at(at, lat, lon):
    jd = am.julian_day(datetime.fromtimestamp(at, timezone.utc))
    return am.ra_dec_to_alt_az(*am.sun_ra_dec(jd), lat, am.lst_deg(jd, lon))[1] <= -6.


def catalog(mode, target):
    key = target.strip().casefold() if target else None
    if mode == 'bright':
        for ra, dec, mag, _, name in STARS:
            if not name:
                continue
            cn = CN_STAR_NAMES.get(name)
            if key:
                if key not in (name.casefold(), cn):
                    continue
            elif mag > 2.1 or name == 'Deneb':
                continue
            yield f'{cn} ({name})' if cn else name, ra % 360, dec, mag
    elif mode == 'constellation':
        for ident, ra, dec, english, chinese in CONSTELLATIONS:
            if key is None or key in (ident, english.casefold(), chinese):
                yield f'{chinese} ({english}) 中心', ra % 360, dec, 0.
    elif mode == 'hi' and not key:
        for lon in range(0, 360, 10):
            yield f'HI l={lon:03d}° b=0°', *am.galactic_to_equatorial(lon, 0.), 0.
    else:
        raise ValueError('无效的选点模式；HI 模式按银经取点，不接受星名')


def survey_plan(cal, limits, at, *, mode='bright', target=None, count=1, duration=10., reading=None):
    if type(count) is not int or not 1 <= count <= MAX_TARGETS:
        raise ValueError(f'一次脚本巡天可选 1～{MAX_TARGETS} 个目标')
    if target is not None and (not isinstance(target, str) or not target.strip() or len(target) > 120):
        raise ValueError('目标名无效')
    bounds = safe_limits(cal, limits)
    if bounds is None:
        tilt_limits = pan_limits = None
    else:
        lo, hi, down, up = bounds
        tilt_limits = (down, up)
        pan_limits = lambda p: lo <= p <= hi
    if pm.forward(cal, 180., 45.) is None:
        raise ValueError('脚本巡天需要已有天空标定')
    current = (reading['pan'], reading['tilt']) if reading is not None else None
    if current is not None and not encoder_pose_allowed(*current, bounds):
        raise ValueError('云台当前读数无效或超出配置行程')
    targets = list(catalog(mode, target))
    if not targets:
        raise ValueError(f'目录中没有匹配的目标：{target}')
    if target is not None and len(targets) > 1:
        raise ValueError(f'目标名匹配多个星表条目，请指定唯一的目标：{target}')
    lat, lon = cal['lat'], cal['lon']
    sample = ObservationJob('bounds', 0., 0., duration=duration)
    block = SLEW_BUDGET + sample.duration + sample.settle
    rows = []
    for index in range(count):
        when = at + index * block
        end = (index + 1) * block
        times = [at + delta for delta in sorted({0., index*block, end, *range(30, math.ceil(end), 30)})]
        if not all(night_at(t, lat, lon) for t in times):
            raise ValueError('自动巡天限入暮后运行（太阳仰角 ≤ -6°）；请用夜间时刻预检')
        lst = [am.lst_deg(am.julian_day(datetime.fromtimestamp(t, timezone.utc)), lon) for t in times]
        ranked = []
        used = {row['job']['name'] for row in rows}
        for name, ra, dec, mag in targets:
            if name in used:
                continue
            horizontal = [am.ra_dec_to_alt_az(ra, dec, lat, sidereal) for sidereal in lst]
            if not all(12. <= el <= 86. for _, el in horizontal):
                continue
            ref = current
            poses = []
            try:
                for az, el in horizontal:
                    ref = pm.inverse(cal, az, el, reference=ref, tilt_limits=tilt_limits,
                                     pan_limits=pan_limits,
                                     pan_distance=(lambda p, prev=ref: p-prev[0]) if ref else None)
                    poses.append(ref)
            except ValueError:
                continue
            estimate = times.index(when)
            az, el = horizontal[estimate]
            pan, tilt = poses[estimate]
            travel = math.hypot(pan-current[0], tilt-current[1]) if current else 0.
            anchor = (cal.get('az_c'), cal.get('el_c'))
            contrast = pm.separation(az, el, *anchor) if None not in anchor else 25.
            if mode == 'bright' and not target and contrast < 20.:
                continue
            score = mag*20. - min(contrast, 60.)*.28 + travel*.06 if mode == 'bright' else -min(el, 70.) + travel*.11
            job = ObservationJob(name, ra, dec, duration=duration, settle=3., min_altitude=12., retries=0)
            row = dict(job=asdict(job), az_deg=round(az, 2), el_deg=round(el, 2),
                       pan_deg=round(pan, 2), tilt_deg=round(tilt, 2),
                       estimated_at=datetime.fromtimestamp(when, ZONE).isoformat())
            ranked.append((score, row, poses[-1]))
        if not ranked:
            raise ValueError(f'第 {index+1} 个目标没有通过仰角及行程预检')
        _, row, current = min(ranked, key=lambda item: (item[0], item[1]['job']['name']))
        rows.append(row)
    return rows


def atomic_json(path, data):
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class SurveyInbox:
    """Fresh local command files, consumed on the App UI thread."""

    def __init__(self, directory, session, dispatch):
        self.path = directory / inbox_name(session)
        self.path.mkdir()
        self.dispatch = dispatch
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='control-plugin')
        self.pending = None

    def submit(self, fn):
        if self.pending is not None:
            raise RuntimeError('已有 IF Average 命令正在执行，请稍后读取状态')
        return self.worker.submit(fn)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)

    def poll(self):
        if self.pending is not None and self.pending[0].done():
            task, reply = self.pending
            self.pending = None
            try:
                result = dict(ok=True, **task.result())
            except Exception as exc:
                result = dict(ok=False, error=str(exc))
            atomic_json(reply, result)
        paths = sorted((p for p in self.path.glob('*.request.json') if
                        re.fullmatch(r'(stop|cmd)_[0-9a-f]{32}\.request\.json', p.name)),
                       key=lambda p: (not p.name.startswith('stop_'), p.name))
        if not paths:
            return
        path = paths[0]
        reply = path.with_name(path.name.replace('.request.', '.reply.'))
        try:
            if path.stat().st_size > 8192:
                raise ValueError('巡天指令过大')
            request = json.loads(path.read_text(encoding='utf-8'))
            if not 0 < request.pop('expires') - time.time() <= 30.:
                raise ValueError('巡天指令已过期')
            path.unlink()  # A failed response cannot replay a motion command.
            action = request.pop('action')
            if path.name.startswith('stop_') != (action in STOP_ACTIONS):
                raise ValueError('巡天指令类型不匹配')
            if action in STOP_ACTIONS:
                for pending in paths[1:]:
                    if pending.name.startswith('cmd_'):
                        pending.unlink(missing_ok=True)
                        atomic_json(pending.with_name(pending.name.replace('.request.', '.reply.')),
                                    dict(ok=False, error='巡天指令被停止命令取消'))
            result = self.dispatch(action, request)
            if isinstance(result, Future):
                self.pending = result, reply
                return
            result = dict(ok=True, **result)
        except Exception as exc:
            path.unlink(missing_ok=True)
            result = dict(ok=False, error=str(exc))
        atomic_json(reply, result)


def inbox_name(session):
    if not ID.fullmatch(session['session_id']):
        raise ValueError('App 会话编号无效')
    return f"survey_control_{int(session['pid'])}_{session['session_id']}"


def live_instance(data, pid=None, *, require_control=False):
    http = build_opener(ProxyHandler({}))
    found = []
    for path in data.glob(f'ai_diagnostics_{pid if pid else "*"}_*.json'):
        try:
            locator = json.loads(path.read_text(encoding='utf-8'))
            url = locator['status_url']
            if not re.fullmatch(r'http://127\.0\.0\.1:\d{1,5}/v1/status', url):
                continue
            with http.open(url, timeout=1.) as response:
                status = json.load(response)
            name = inbox_name(locator)
            if status['session_id'] != locator['session_id'] or status['pid'] != locator['pid'] or status['stale']:
                continue
            inbox = data / name if status['snapshot'].get('survey_control') == name and (data / name).is_dir() else None
            if inbox is not None or not require_control:
                found.append((status, inbox))
        except (KeyError, TypeError, ValueError, OSError):
            continue
    if len(found) != 1:
        raise ValueError('未找到唯一在线的 App；请检查数据目录和 PID，控制需以 --mcp-control 启动新版')
    return found[0]


def discover(data, pid):
    return live_instance(data, pid, require_control=True)[1]


def rpc(directory, action, **params):
    stem = ('stop_' if action in STOP_ACTIONS else 'cmd_') + uuid.uuid4().hex
    path, reply = (directory / (stem + suffix) for suffix in ('.request.json', '.reply.json'))
    atomic_json(path, dict(action=action, expires=time.time()+8., **params))
    deadline = time.monotonic() + 9.
    try:
        while time.monotonic() < deadline:
            if reply.is_file():
                return json.loads(reply.read_text(encoding='utf-8'))
            time.sleep(.1)
        raise TimeoutError('App 未返回命令状态；先读取状态确认是否已执行，避免盲目重试')
    finally:
        path.unlink(missing_ok=True)
        reply.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description='本机脚本巡天：星表或 HI 测点 → 云台 → 原版 IF Average')
    parser.add_argument('--data', type=Path, required=True, help='App 数据目录')
    parser.add_argument('--pid', type=int)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('preview', 'start'):
        sub = commands.add_parser(action)
        sub.add_argument('--mode', choices=('bright', 'constellation', 'hi'), default='bright')
        sub.add_argument('--target', help='星名或星座名（可选）')
        sub.add_argument('--count', type=int, default=1)
        sub.add_argument('--duration', type=float, default=10.)
        if action == 'preview':
            sub.add_argument('--at', help='北京时间 YYYY-MM-DDTHH:MM')
    for action in ('status', 'stop'):
        commands.add_parser(action)
    commands.add_parser('prepare').add_argument('--slot', type=int, default=0)
    args = parser.parse_args()
    try:
        data = args.data.resolve(strict=True)
        params = {k: getattr(args, k) for k in ('mode', 'target', 'count', 'duration')} if args.action in ('preview', 'start') else {}
        if args.action == 'prepare':
            params = dict(slot=args.slot)
        if args.action == 'preview':
            when = datetime.fromisoformat(args.at) if args.at else datetime.now(ZONE)
            if when.tzinfo is None:
                when = when.replace(tzinfo=ZONE)
            cal = json.loads((data / 'star_ptz.json').read_text(encoding='utf-8-sig'))
            limits = dict(low=cal.get('pan_block_low'), high=cal.get('pan_block_high'))
            result = dict(ok=True, motion=False, targets=survey_plan(cal, limits, when.timestamp(), **params))
        else:
            result = rpc(discover(data, args.pid), args.action, **params)
    except (OSError, ValueError, KeyError) as exc:
        result = dict(ok=False, error=str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
