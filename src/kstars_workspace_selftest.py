"""Exercise native KStars against the App's actual loop with simulated axes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import time
import traceback

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(result_path):
    import astro_math as am
    import star_ptz_window as ptz_ui
    import theme
    from kstars_indi import APP_NAME, COORD
    from rtl_realtime_gui import MultiSourceApp
    from telescope_link_selftest import SimulatedPTZ

    output = Path(result_path).resolve()
    runtime = output.parent / ('sky_preview_' + str(time.time_ns()))
    runtime.mkdir(parents=True)
    os.environ['RTL_SDR_DATA_DIR'] = str(runtime)
    report = dict(ok=False, synthetic=True, physical_ptz_moved=False, serial_objects_created=0)
    theme.enable_dpi_awareness()
    root = MultiSourceApp(observatory=True)
    root.update()
    sky = ptz_ui._instance
    require(sky is not None and hasattr(sky,'_kstars_link_btn'), 'Observatory startup did not open the KStars toolbar')
    for source in root.windows:
        source.withdraw()
    sky.withdraw()
    sky._cfg.update(pan_c=180., tilt_c=45., az_c=180., el_c=45., az_sign=1, el_sign=1,
                    tilt_min=.3, tilt_max=73.5, pan_drive_sign=1, tilt_drive_sign=1)
    sky._pan_limits = dict(low=.5, high=303.3)
    sky.ptz = SimulatedPTZ()
    viewer = sky._kstars
    pool = ThreadPoolExecutor(max_workers=1)

    def pump():
        root.update()
        sky._mount_tick()
        time.sleep(.025)

    def wait_for(test, seconds=10):
        until = time.monotonic() + seconds
        while not test():
            if time.monotonic() >= until:
                raise RuntimeError(f'Timeout: {sky._kstars_status.get()} | {sky.log_var.get()}')
            pump()

    def dbus(method, *args, indi=True, require_true=True):
        future = pool.submit(viewer._dbus, method, *args, indi=indi, require_true=require_true)
        wait_for(future.done)
        return future.result()

    name = f'string:{APP_NAME}'

    def switch(prop, key):
        dbus('setSwitch', name, f'string:{prop}', f'string:{key}', 'string:On')
        dbus('sendProperty', name, f'string:{prop}')

    def target(az, el):
        at = datetime.now(timezone.utc)
        lst = am.lst_deg(am.julian_day(at), sky._site_lon())
        ra, dec = am.alt_az_to_ra_dec(az, el, sky._site_lat(), lst)
        dbus('setNumber', name, f'string:{COORD}', 'string:RA', f'double:{ra/15}')
        dbus('setNumber', name, f'string:{COORD}', 'string:DEC', f'double:{dec}')
        dbus('sendProperty', name, f'string:{COORD}')

    try:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            sky.mount_port_var.set(str(probe.getsockname()[1]))
        sky._kstars_link()
        wait_for(lambda: not sky._kstars_busy, seconds=43)
        if not viewer.running or viewer.bridge is None:
            raise RuntimeError(sky.log_var.get())
        report['viewer_pid'] = viewer.viewer.pid
        report['dimensions'] = dbus('getSkyMapDimensions', indi=False, require_true=False)
        report['offline_dss'] = bool(re.search(r'\bboolean\s+true\b',
                                    dbus('getOption', 'string:HIPSUseOfflineSource', indi=False, require_true=False)))
        require(report['offline_dss'], 'KStars did not load the bundled DSS source')
        require(not sky._mount_server.status()['allow_motion'], 'Connection must start read-only')
        switch('ON_COORD_SET', 'SLEW')
        target(184., 46.)
        wait_for(lambda: 'Alert' in dbus('getPropertyState', name, f'string:{COORD}', require_true=False))
        require(sky.ptz.moves == 0, 'A read-only Goto moved the simulated axes')
        report['read_only_gate'] = True
        sky.mount_allow_var.set(True)
        sky._mount_allow_changed()
        target(184., 46.)
        wait_for(lambda: sky.ptz.moves > 0 and sky._goto_state is not None and sky._goto_state['arrived'], seconds=18)
        report['arrived'] = sky._goto_state
        wait_for(lambda: 'Ok' in dbus('getPropertyState', name, f'string:{COORD}', require_true=False))
        # Slew a second time so the abort is required to stop an active move.
        sky.mount_allow_var.set(True)
        sky._mount_allow_changed()
        target(206., 49.)
        wait_for(sky._goto_busy)
        server = sky._mount_server
        ack_count = len([r for r in server.mutation_log if r['path'].endswith('/abortslew')])
        switch('TELESCOPE_ABORT_MOTION', 'ABORT')
        def aborted():
            acks = [r for r in server.mutation_log if r['path'].endswith('/abortslew')]
            return len(acks) > ack_count and acks[-1]['error'] == 0 and not sky._goto_busy() and not sky.track_var.get()
        wait_for(aborted)
        wait_for(lambda: 'Ok' in dbus('getPropertyState', name, 'string:TELESCOPE_ABORT_MOTION', require_true=False))
        sky._kstars_link()
        wait_for(lambda: not sky._kstars_busy and viewer.bridge is None and not server.status()['connected'])
        report.update(ok=True, abort_verified=True, simulated_moves=sky.ptz.moves,
                      disconnected=True, position=sky._mount_adapter.snapshot())
    except Exception:
        report['error'] = traceback.format_exc()
    finally:
        sky._on_close()
        root.destroy()
        pool.shutdown()
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return 0 if report['ok'] else 1
