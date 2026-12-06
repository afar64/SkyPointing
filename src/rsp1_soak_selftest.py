"""Explicit receive-only hardware soak of the packaged RSP1 path."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

from signal_diagnostics import pipeline_issues


SOAK_SECONDS = 30 * 60


def run(result_path):
    destination = Path(result_path)
    runtime = destination.parent / ('rsp1_soak_' + str(time.time_ns()))
    runtime.mkdir(parents=True, exist_ok=False)
    os.environ['RTL_SDR_DATA_DIR'] = str(runtime)
    result = dict(ok=False, device_test='RSP1_USB', requested_seconds=SOAK_SECONDS,
                  executable=sys.executable, runtime=str(runtime))
    root = source = None
    try:
        duration = int(os.environ.get('RTL_SDR_RSP1_SOAK_SECONDS', SOAK_SECONDS))
        if not 1 <= duration <= 3600:
            raise ValueError('RSP1 soak duration must be in 1..3600 seconds')
        result['requested_seconds'] = duration
        if os.environ.get('RSP1_FAKE_STREAM_SUCCESS') or os.environ.get('RSP1_CAPTURE_EXE'):
            raise RuntimeError('Hardware soak requires the packaged RSP1 helper without overrides')
        import tkinter as tk
        from tkinter import messagebox
        import theme
        from app_settings import SOURCE_MODE_RSP1
        from ifaverage_plugin import IFAveragePlugin
        from integration import MANUAL_AVERAGE_METHOD
        from spectrum_window import SpectrumWindow

        theme.configure_matplotlib()
        root = tk.Tk()
        root.withdraw()
        theme.apply(root)
        messagebox.showwarning = messagebox.showerror = lambda title, text, **_: result.update(last_dialog=text)
        source = SpectrumWindow(root, settings={
            'mode': SOURCE_MODE_RSP1, 'center_hz': 1419.5e6, 'fs_mhz': '1.5', 'bw_mhz': '1.536',
            'agc': False, 'gain_db': '40', 'lna_state': '0', 'fft_average_frames': 8,
            'integration_method': MANUAL_AVERAGE_METHOD,
        })
        source.withdraw()
        source._set_nfft(8192)
        bridge = source.ifaverage_plugin = IFAveragePlugin(hidden=True)
        bridge.start()
        deadline = time.monotonic() + 12
        while bridge.ready is None and bridge.alive and time.monotonic() < deadline:
            root.update()
            time.sleep(.02)
        if not bridge.ready or not bridge.ready.get('integration_checkpoints'):
            raise RuntimeError(bridge.status_text)
        if not bridge.request('average', action='unlimited')['unlimited_average']:
            raise RuntimeError('Actual plugin did not enter unlimited mode')
        source.start_receiver()
        if not source.running:
            raise RuntimeError(result.get('last_dialog') or source.status_var.get())
        source.open_integration_window()
        source.integration_window.withdraw()
        started = time.monotonic()
        next_sample = started
        issue_counts = {}
        previous_frames = [0, 0]
        last_progress = [started, started]
        with (runtime / 'progress.jsonl').open('x', encoding='utf-8', buffering=1) as log:
            while True:
                root.update()
                now = time.monotonic()
                if now >= next_sample:
                    pipeline = source.diagnostics_progress(now)
                    issues = pipeline_issues(pipeline)
                    for issue in issues:
                        issue_counts[issue] = issue_counts.get(issue, 0) + 1
                    rf = source.receiver
                    if rf is None:
                        raise RuntimeError(source.status_var.get())
                    host = pipeline['ifaverage']['host'] or {}
                    frames = [source.integration.frame_count, host.get('window_frames') or 0]
                    for index in range(2):
                        if frames[index] > previous_frames[index]:
                            last_progress[index] = now
                    previous_frames = frames
                    sample = dict(wall_seconds=now-started, issues=issues, pipeline=pipeline,
                                  app_frames=frames[0], app_effective_seconds=source.integration.elapsed_seconds,
                                  native_api_samples=rf.api_samples_total, native_missing_samples=rf.missing_api_samples,
                                  native_queue_dropped_samples=rf.native_queue_dropped_samples)
                    log.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
                    result.update(last=sample, issue_counts=issue_counts)
                    if source.analysis_error or not bridge.alive or now-min(last_progress) > 15:
                        raise RuntimeError(source.analysis_error or f'App/plugin FFT counts {frames}: {bridge.status_text}')
                    if now-started >= duration:
                        break
                    next_sample = now + 2
                time.sleep(.005)
        source.stop_integration()
        bridge.request('average', action='stop')
        # Check a tuner boundary only after the steady-state run has finished.
        old_epoch = source.analysis_epoch
        source.freq_var.set('1420.100000')
        source.apply_frequency()
        if source.analysis_epoch == old_epoch or source.center_hz != 1420.1e6:
            raise RuntimeError(result.get('last_dialog') or 'RSP1 retune failed')
        source.start_integration()
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            root.update()
            host = bridge.request('status')
            if (source.integration.frame_count > 0 and host['center_hz'] == 1420.1e6
                    and host['unlimited_frame_count'] > 0):
                result['retune'] = dict(analysis_epoch=source.analysis_epoch, center_hz=source.center_hz,
                                        app_frames=source.integration.frame_count,
                                        plugin_frames=host['unlimited_frame_count'])
                break
            time.sleep(.03)
        else:
            raise RuntimeError('RSP1 retuned but one of the integrators did not resume')
        source.stop_integration()
        bridge.request('average', action='stop')
        result['ok'] = True
    except Exception:
        result['error'] = traceback.format_exc()
    finally:
        try:
            if source is not None:
                source._on_close()
            if root is not None:
                root.destroy()
            folder = runtime / 'exports' / 'integration_checkpoints' / 'channel_0'
            checkpoints = []
            for path in folder.glob('*.json'):
                item = json.loads(path.read_text(encoding='utf-8'))
                center = item.get('center_frequency_hz') or item['receiver_config']['center_frequency_hz']
                checkpoints.append(dict(path=str(path), kind=path.name.split('_', 1)[0], center_hz=center,
                                        frame_count=item['frame_count'], effective_seconds=item['effective_seconds']))
            result['checkpoints'] = checkpoints
            if result['ok'] and {(data['kind'], data['center_hz']) for data in checkpoints} != {
                    (kind, center) for kind in ('app', 'ifaverage') for center in (1419.5e6, 1420.1e6)}:
                result.update(ok=False, error='Expected separate App and plugin checkpoints at both frequencies')
        except Exception:
            result.update(ok=False, cleanup_error=traceback.format_exc())
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if result['ok'] else 1
