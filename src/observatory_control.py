"""Validated commands dispatched by the App on its UI thread."""
from copy import deepcopy
from datetime import datetime, timezone
import math
import threading
import time
import uuid

from app_settings import (SOURCE_MODE_AD9361, SOURCE_MODE_LOCAL, SOURCE_MODE_REMOTE,
                          SOURCE_MODE_RSA, SOURCE_MODE_RSP1, application_directory, hz_to_mhz_text)
from observation_queue_panel import AppObservationAdapter
from observation_scheduler import ObservationJob
import astro_math as am
from survey_script import catalog, encoder_pose_allowed, safe_limits, survey_plan


COMMANDS = {'open_channel', 'receiver_settings', 'receiver', 'mount_slew', 'mount_stop',
            'mount_connect', 'mount_pulse', 'mount_slew_encoder', 'mount_calibrate_star', 'ifaverage'}
CALIBRATION_CONFIRM_SECONDS = 60
CALIBRATION_MAX_SHIFT_DEG = 0.1
PLUGIN_ACTIONS = {'unlimited', 'sliding', 'pause', 'resume', 'stop', 'reset', 'save', 'background'}
SOURCES = dict(rtl_usb=SOURCE_MODE_LOCAL, rtl_tcp=SOURCE_MODE_REMOTE, rsp1=SOURCE_MODE_RSP1,
               ad9361=SOURCE_MODE_AD9361, rsa306b=SOURCE_MODE_RSA)


def source_for(app, slot):
    if type(slot) is not int or not 0 <= slot <= 1:
        raise ValueError('通道编号须为 0 或 1')
    return next((window for window in app.windows if window.slot == slot), None)


def receiver_settings(source, options):
    options = dict(options)
    mode = options.pop('source', None)
    if mode is not None and mode not in SOURCES:
        raise ValueError('不支持的接收源')
    bindings = dict(center_hz='freq_var', sample_rate_hz='fs_var', bandwidth_hz='bw_var',
                    gain_db='gain_var', agc='agc_var', rtl_agc='rtl_agc_var')
    if set(options) - bindings.keys():
        raise ValueError('不支持的接收参数')
    if options or mode is not None:
        if source.running or source._starting:
            raise ValueError('请先显式停止该通道；运行中不会隐式调谐或重启')
        bounds = dict(center_hz=(1e6, 6e9), sample_rate_hz=(1e4, 61.44e6),
                      bandwidth_hz=(1e4, 61.44e6), gain_db=(-130, 120))
        if mode is not None and source.source_mode_var.get() != SOURCES[mode]:
            source.source_mode_var.set(SOURCES[mode])
            source._on_source_mode_selected()
        for key, value in options.items():
            if key in bounds:
                lo, hi = bounds[key]
                if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                    raise ValueError(f'{key} 超出允许范围 [{lo:g}, {hi:g}]')
                if key == 'gain_db' and int(value) != value:
                    raise ValueError('当前 App 的增益输入为整数 dB')
            elif type(value) is not bool:
                raise ValueError(f'{key} 须为布尔值')
        for key, value in options.items():
            if key.endswith('_hz'):
                value = hz_to_mhz_text(value)
            elif key == 'gain_db':
                value = str(int(value))
            getattr(source, bindings[key]).set(value)
        if 'center_hz' in options:
            source.center_hz = float(options['center_hz'])
        source.save_slot_settings()
    snapshot = source.diagnostics_snapshot(time.monotonic())
    requested = {key: getattr(source, var).get() for key, var in bindings.items()}
    for key in ('center_hz', 'sample_rate_hz', 'bandwidth_hz', 'gain_db'):
        try:
            value = float(requested[key]) * (1e6 if key.endswith('_hz') else 1.)
            requested[key] = value if math.isfinite(value) else None
        except (ValueError, TypeError):
            requested[key] = None
    requested['source'] = snapshot.get('source')
    return dict(slot=source.slot, state=snapshot['state'], requested=requested,
                applied_tuning=snapshot.get('applied_tuning'))


def _calibrate_star(sky, options):
    target = options.get('target')
    token = options.get('confirmation_id')
    confirmed = options.get('optical_alignment_confirmed', False)
    if (set(options) - {'target', 'confirmation_id', 'optical_alignment_confirmed'}
            or not isinstance(target, str) or not 1 <= len(target.strip()) <= 100
            or type(confirmed) is not bool or confirmed != (token is not None)
            or token is not None and not isinstance(token, str)):
        raise ValueError('先按星名预览；保存必须提供预览确认编号，并确认寻星镜已实际对准')
    if sky is None or sky.ptz is None or not sky.ptz.connected:
        raise RuntimeError('标定需要已连接的云台')
    jog = getattr(sky, '_jog_thread', None)
    if (sky._goto_busy() or sky._survey is not None or sky.track_var.get()
            or getattr(sky, '_jog_mask', 0) or (jog is not None and jog.is_alive())
            or getattr(sky, '_mount_external_active', False) or getattr(sky, '_mcp_motion_fault', None)):
        raise RuntimeError('标定需要空闲云台；请先停止转向、微调、跟踪、扫描或外部控制')
    reading = sky.ptz.latest
    if (reading is None or not 0 <= time.time() - reading['t'] <= 1.25
            or not encoder_pose_allowed(reading['pan'], reading['tilt'], None)):
        raise RuntimeError('没有有效的新鲜编码器反馈，不能标定')
    matches = list(catalog('bright', target))
    if len(matches) != 1:
        raise ValueError('请使用星图中唯一的恒星名，例如 Elnath 或五车五')
    name, ra, dec, _ = matches[0]
    cfg = sky._cfg
    context = tuple(cfg.get(key) for key in ('lat', 'lon', 'alt', 'pan_c', 'tilt_c', 'az_c', 'el_c',
                                             'az_sign', 'el_sign', 'pointing_model'))
    lat, lon = context[:2]
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('请先保存有效的观测站坐标')
    if token is None:
        at = datetime.fromtimestamp(reading['t'], timezone.utc)
        az, el = am.ra_dec_to_alt_az(ra, dec, lat, am.lst_deg(am.julian_day(at), lon))
        if el <= 0:
            raise ValueError(f'{name} 在地平线下，不能用于光学标定')
        payload = dict(target=name, confirmation_id=uuid.uuid4().hex, utc=at.isoformat(),
                       pan_deg=reading['pan'], tilt_deg=reading['tilt'], az_deg=az, el_deg=el)
        sky._mcp_calibration_preview = dict(payload=payload, mount=sky.ptz, context=deepcopy(context),
                                            deadline=time.monotonic() + CALIBRATION_CONFIRM_SECONDS)
        return dict(state='preview', **payload, expires_in_seconds=CALIBRATION_CONFIRM_SECONDS, motion=False)

    pending = getattr(sky, '_mcp_calibration_preview', None)
    if (pending is None or pending['payload']['confirmation_id'] != token
            or pending['payload']['target'] != name or time.monotonic() > pending['deadline']
            or pending['mount'] is not sky.ptz or pending['context'] != context):
        raise ValueError('标定预览已失效；请重新预览并确认对准')
    payload = pending['payload']
    if any(abs(am.wrap180(reading[key] - payload[key + '_deg'])) > CALIBRATION_MAX_SHIFT_DEG
           for key in ('pan', 'tilt')):
        raise ValueError('云台姿态与预览不同；请重新对中并预览')
    sky._mcp_calibration_preview = None
    profile = sky._cfg_path
    backup = profile.with_name(f'{profile.stem}.before_mcp_calibration.{token}.bak')
    if profile.exists():
        original = profile.read_bytes()
        with backup.open('xb') as stream:
            stream.write(original)
    else:
        backup = None
    sky._apply_calibration(payload['pan_deg'], payload['tilt_deg'], payload['az_deg'], payload['el_deg'],
                           f"MCP {name} {payload['utc']}", require_saved=True,
                           reference={'target': name, 'utc': payload['utc']})
    return dict(state='saved', **{k: v for k, v in payload.items() if k != 'confirmation_id'},
                mode='single_point', backup_path=str(backup) if backup else None, motion=False)


def _slew_encoder(sky, options):
    from star_ptz_window import OBSERVATION_ENCODER_TOL_DEG, pointing_snapshot

    required = {'pan_deg', 'tilt_deg', 'preview'}
    precise = options.get('precise', False)
    if (not required <= set(options) <= required | {'precise'}
            or type(options['preview']) is not bool or type(precise) is not bool):
        raise ValueError('编码器定位需要两轴目标和有效的预览/精确模式标志')
    target = options['pan_deg'], options['tilt_deg']
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in target):
        raise ValueError('编码器目标需要有限角度')
    if (sky is None or sky._survey is not None or sky.track_var.get()
            or not sky._goto_ready(quiet=True)):
        raise ValueError('编码器定位需要已连接且空闲的云台')
    bounds = safe_limits(sky._cfg, sky._pan_limits)
    reading = sky.ptz.latest
    if reading is None or not 0 <= time.time() - reading['t'] <= 1.25:
        raise TimeoutError('没有新鲜云台角度')
    current = reading['pan'], reading['tilt']
    for pan, tilt in (current, target):
        if not encoder_pose_allowed(pan, tilt, bounds):
            raise ValueError('编码器当前位置或目标无效，或超出已配置行程')
    result = dict(current_deg=current, target_deg=target,
                  delta_deg=tuple(b-a for a,b in zip(current,target)),
                  optical_alignment_verified=False)
    if options['preview']:
        return dict(result, state='preview')
    cal = pointing_snapshot(sky._cfg)
    sky._goto_stop = threading.Event()
    sky._goto_state = None
    sky._pending_cal = None
    sky._goto_was_busy = True
    command_id = uuid.uuid4().hex
    sky._goto_thread = threading.Thread(
        target=sky._goto_worker,
        args=(sky.ptz, '编码器目标', 0., 0., 0., 0., cal, sky._goto_stop, dict(sky._pan_limits)),
        kwargs=dict(strict_bounds=True, script_speed_cap=16, target_encoder=target, coarse_slew=True,
                    tolerance_deg=OBSERVATION_ENCODER_TOL_DEG if precise else None, command_id=command_id),
        daemon=True, name='encoder-goto')
    sky._goto_thread.start()
    return dict(result, state='slewing', command_id=command_id)


def dispatch(app, sky, action, options):
    options = dict(options)
    if action == 'mount_calibrate_star':
        return _calibrate_star(sky, options)
    if action == 'mount_stop':
        if options:
            raise ValueError('mount_stop 不接受参数')
        state = sky._stop_all() if sky is not None else 'disconnected'
        if state == 'write_failed':
            raise RuntimeError(f'{sky._mcp_motion_fault}；未确认停稳，须现场确认')
        return dict(stop_requested=state != 'disconnected', transport_status=state,
                    encoder_stop_verified=False)
    if action == 'mount_connect':
        if options:
            raise ValueError('mount_connect 不接受参数')
        if (sky is None or sky._survey is not None or sky._goto_busy() or sky.track_var.get()
                or getattr(sky, '_mount_external_active', False)
                or sky.transport_var.get() != '本地 COM' or not sky.com_port_var.get().strip()):
            raise RuntimeError('连接需要空闲的星图和已经选定的本地 COM 端口')
        if sky.ptz is None or not sky.ptz.connected:
            sky._connect(quiet=True)
        return dict(connected=bool(sky.ptz is not None and sky.ptz.connected),
                    port=sky.com_port_var.get().strip())
    if action == 'mount_pulse':
        from mount_pulse import start
        if set(options) != {'axis', 'direction', 'speed', 'duration_ms'}:
            raise ValueError('短脉冲需要轴、方向、档位和时长')
        if app.survey_inbox.pending is not None:
            raise RuntimeError('已有命令在执行，拒绝短脉冲')
        return start(sky, **options)
    if action == 'mount_slew_encoder':
        if app.survey_inbox.pending is not None:
            raise RuntimeError('已有命令在执行，拒绝编码器定位')
        return _slew_encoder(sky, options)
    if action == 'mount_slew':
        if sky is None or sky._survey is not None or sky.track_var.get() or not sky._goto_ready(quiet=True):
            raise ValueError('云台未连通、未标定或正被其他任务控制')
        floors = options.pop('pulse_speed_floor', None)
        if floors is not None and (type(floors) is not list or len(floors) != 2
                                   or any(type(s) is not int or not 1 <= s <= 16 for s in floors)):
            raise ValueError('短脉冲实测速度下限须为 [pan, tilt] 两个 1～16 档整数')
        if set(options) - {'target', 'mode'} or options.get('mode', 'bright') not in ('bright', 'constellation'):
            raise ValueError('单点转向仅支持亮星或星座')
        reading = sky.ptz.latest
        at = time.time()
        if reading is None or not 0 <= at - reading.get('t', 0) <= 1.5:
            raise TimeoutError('没有新鲜云台角度')
        row, = survey_plan(sky._cfg, sky._pan_limits, at, reading=reading, duration=1., **options)
        adapter = AppObservationAdapter(sky)
        adapter.scripted = True
        try:
            adapter.slew(ObservationJob(**row['job']), pulse_speed_floor=floors, coarse_slew=True)
        finally:
            adapter.close()
        return dict(state='slewing', target=row, optical_alignment_verified=False)

    slot = options.pop('slot', 0)
    source = source_for(app, slot)
    if action == 'open_channel':
        if options:
            raise ValueError('open_channel 仅接受通道号')
        if source is None:
            source = app._open_slot(slot)
        return receiver_settings(source, {})
    if source is None:
        raise ValueError('通道未打开，请先调用 open_channel')
    read_only = (action == 'receiver_settings' and not options) or options == {'command': 'status'}
    if sky is not None and sky.spectrum is source and sky._survey is not None and not read_only:
        raise ValueError('活动观测拥有该通道，请先停止观测')
    if action == 'receiver_settings':
        return receiver_settings(source, options)
    if action == 'receiver':
        if set(options) != {'running'} or type(options['running']) is not bool:
            raise ValueError('running 须为布尔值')
        if options['running'] and not source.running:
            source.start_receiver(quiet=True)
        elif not options['running'] and source.running:
            source.stop_receiver(quiet=True)
        return receiver_settings(source, {})
    if action != 'ifaverage':
        raise ValueError('未知控制命令')
    command = options.pop('command', None)
    if command == 'open' and not options:
        source.open_ifaverage_plugin(quiet=True)
        return dict(start_requested=True)
    bridge = source.ifaverage_plugin
    if bridge is None or not bridge.alive or bridge.failed or bridge.ready is None:
        raise ValueError('真实 IF Average 尚未就绪')
    if command == 'configure':
        allowed = dict(fft_size=(64, 8192), intermediate=(1, 10000), dynamic_groups=(1, 10000))
        if not options or set(options) - (allowed.keys() | {'dc_removal'}):
            raise ValueError('缺少或不支持的 IF Average 参数')
        for key, value in options.items():
            if key == 'dc_removal':
                if type(value) is not bool:
                    raise ValueError('dc_removal 须为布尔值')
            else:
                lo, hi = allowed[key]
                if type(value) is not int or not lo <= value <= hi:
                    raise ValueError(f'{key} 超出范围')
        if 'fft_size' in options and options['fft_size'] not in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
            raise ValueError('FFT 点数须为 64 到 8192 的二次幂')
        if 'intermediate' in options and options['intermediate'] not in (1, 10, 100, 1000, 10000):
            raise ValueError('Intermediate 支持 1、10、100、1000、10000')
        return app.survey_inbox.submit(lambda: dict(plugin=bridge.request('configure', **options)))
    if command == 'status' and not options:
        return app.survey_inbox.submit(lambda: dict(plugin=bridge.request('status')))
    if command == 'average' and set(options) == {'operation'} and options['operation'] in PLUGIN_ACTIONS:
        operation = options['operation']
        if operation == 'background':
            ack = bridge.last_ack_monotonic
            if not source.running or ack is None or time.monotonic() - ack >= 2:
                raise ValueError('先确认原插件收到有效 IQ，并将天线指向参考天区')
        if operation == 'save':
            path = application_directory() / 'exports' / f'ifaverage_mcp_{uuid.uuid4().hex}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            def save():
                status = bridge.request('average', action='save', path=str(path))
                if not path.is_file():
                    raise RuntimeError('原版插件没有产出保存文件')
                return dict(plugin=status, file=str(path))
            return app.survey_inbox.submit(save)
        return app.survey_inbox.submit(lambda: dict(plugin=bridge.request('average', action=operation)))
    raise ValueError('未知 IF Average 命令或参数')
