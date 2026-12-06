"""Hardware-free smoke test that also runs inside the frozen exe.

Set ``RTL_SDR_SELFTEST=<result file>`` and start the program: instead of the
normal GUI it opens one spectrum window against a local fake RTL-TCP server,
the integration panel (polynomial baseline), the star chart window and
segmented spectrum recording. It writes a JSON result and exits.  Used to check that excluding packages from
the PyInstaller build did not remove anything the app needs.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _fake_server(stop: threading.Event) -> int:
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(0.3)
    port = srv.getsockname()[1]
    rng = np.random.default_rng(1)
    n = np.arange(96_000)
    iq = 0.03 * np.exp(2j * np.pi * 0.07 * n) + 0.05 * (rng.standard_normal(n.size) + 1j * rng.standard_normal(n.size))
    block = np.empty(n.size * 2, np.uint8)
    block[0::2] = np.clip(127.5 + 127 * iq.real, 0, 255).astype(np.uint8)
    block[1::2] = np.clip(127.5 + 127 * iq.imag, 0, 255).astype(np.uint8)
    data = block.tobytes()

    def run() -> None:
        while not stop.is_set():
            try:
                client, _ = srv.accept()
            except socket.timeout:
                continue
            try:
                client.sendall(b"RTL0" + struct.pack(">II", 5, 29))
                t0, sent = time.perf_counter(), 0
                while not stop.is_set():
                    client.sendall(data)
                    sent += n.size
                    lag = sent / 2.4e6 - (time.perf_counter() - t0)
                    if lag > 0:
                        time.sleep(lag)
            except OSError:
                pass
            finally:
                client.close()
        srv.close()

    threading.Thread(target=run, daemon=True).start()
    return port


def run(result_path: str, seconds: float = 8.0) -> int:
    started = time.perf_counter()
    result: dict = {"ok": False, "steps": {}}
    stop = threading.Event()
    # Settings, logs and star_ptz.json go to a throwaway folder, never to the
    # user's real files beside the exe.
    import os
    import tempfile

    data_dir = tempfile.mkdtemp(prefix="rtl_sdr_selftest_")
    os.environ["RTL_SDR_DATA_DIR"] = data_dir
    def checkpoint(stage):
        result['stage'] = stage
        Path(result_path + '.progress.json').write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    diagnostic = open(result_path + '.threads.txt', 'w', encoding='utf-8')
    import faulthandler
    faulthandler.dump_traceback_later(40, file=diagnostic)
    checkpoint('starting')
    try:
        import theme
        theme.enable_dpi_awareness()
        import tkinter as tk
        import rtl_realtime_gui as gui

        result["steps"]["import_s"] = round(time.perf_counter() - started, 2)
        port = _fake_server(stop)
        root = tk.Tk()
        root.withdraw()
        def callback_error(kind, value, tb):
            result['error'] = ''.join(traceback.format_exception(kind, value, tb))
            result['ok'] = False
            root.quit()
        root.report_callback_exception = callback_error
        theme.apply(root)
        win = gui.SpectrumWindow(root, slot=0, settings={
            "mode": gui.SOURCE_MODE_REMOTE, "remote_host": "127.0.0.1", "remote_port": port,
            "fs_mhz": "2.400", "agc": False,
            "integration_method": "IF Average",
            "if_intermediate_frames": "32", "if_dynamic_groups": "32",
        })
        root.update()
        result["steps"]["window_s"] = round(time.perf_counter() - started, 2)
        render_ms: list[float] = []
        original_draw = win._draw_plots

        def timed_draw() -> None:
            before = win._plot_render_count
            t = time.perf_counter()
            original_draw()
            if win._plot_render_count != before:  # skip "no new frame" calls
                render_ms.append((time.perf_counter() - t) * 1000.0)

        win._draw_plots = timed_draw
        win.open_integration_window(auto_start=True)
        win.integration_degree_var.set("3")
        win.integration_display_mode_var.set("积分残差谱")
        win._on_integration_display_mode_changed()
        win.open_star_window()
        import star_ptz_window

        sky = star_ptz_window._instance
        checkpoint('sky_created')
        # Exercise the bundled pointing module and persisted model without
        # connecting a serial port or commanding a real antenna.
        import pointing_model as pm
        points = [dict(pan=p, tilt=t, az=(p + 35) % 360, el=t + 12)
                  for p, t in [(0, 10), (90, 35), (180, 60), (270, 20), (310, 45)]]
        sky._cfg.update(calibration_samples=points,
                        validation_samples=[dict(pan=24, tilt=31, az=59, el=43, label='held out')],
                        pointing_model=pm.fit(points))
        sky._save_cfg()
        sky._on_close()
        sky = star_ptz_window.open_window(root, spectrum=win)
        az, el = sky._az_el_from_pan_tilt(24, 31)
        result['steps']['pointing_model_reload'] = (
            abs(az-59) < .001 and abs(el-43) < .001
            and len(sky._cfg['calibration_samples']) == 5
            and len(sky._cfg['validation_samples']) == 1)
        checkpoint('pointing_reloaded')
        sky.deiconify()
        sky.chart.request_redraw()
        root.update_idletasks()
        archive = None

        def finish() -> None:
            checkpoint('finishing')
            result["steps"]["rate_msps"] = round(win.measured_rate_msps, 3)
            result["steps"]["fft_frames"] = win.analysis_frames
            result['steps']['fft_samples'] = win.analysis_samples
            result['steps']['received_samples'] = win.samples_total
            result['steps']['fft_sample_utilization'] = win.analysis_samples/max(win.samples_total,1)
            result['steps']['iq_dropped_chunks'] = win.receiver.dropped_chunks
            result['steps']['discarded_partial_samples'] = win.analysis_gap_discarded_samples
            result["steps"]["display_fps"] = round(win._display_fps, 1)
            result["steps"]["render_ms"] = round(win._plot_render_time_ms, 1)
            if render_ms:
                ordered = sorted(render_ms)
                result["steps"]["render_ms_median"] = round(ordered[len(ordered) // 2], 1)
                result["steps"]["frames_drawn"] = len(ordered)
            result["steps"]["canvas_px"] = list(win.canvas.get_width_height(physical=True))
            result["steps"]["scale"] = round(theme.SCALE, 2)
            result["steps"]["integration_frames"] = win.integration.frame_count
            exported = win._integration_export_payload()
            result['steps']['averaging'] = exported.get('averaging')
            result['steps']['power_unit'] = exported['power_unit']
            result["steps"]["baseline_drawn"] = bool(
                win.integration_baseline_line is not None and len(win.integration_baseline_line.get_xdata())
            )
            result["steps"]["status"] = win.status_var.get()
            result["steps"]["sky_items"] = len(sky.chart.find_all())
            result["steps"]["sky_render_ms"] = round(sky.chart.render_ms, 1)
            result["ok"] = (win.analysis_frames > 20 and win.integration.frame_count > 0
                            and result['steps']['fft_sample_utilization'] > .95
                            and result["steps"]["sky_items"] > 50
                            and exported['averaging']['domain'] == 'rms_amplitude'
                            and exported['power_unit'] == 'dBFS/Hz'
                            and result['steps']['pointing_model_reload'])
            win.stop_receiver()
            checkpoint('receiver_stopped')
            begin_archive_replay()

        def begin_archive_replay() -> None:
            # Exercise the live FFT/GUI path with a finite replay. Its exact
            # sample count is independent of the stress test's TCP drops.
            nonlocal archive
            win._reset_analysis_stream()
            win.analysis_nfft = 512
            win.sample_rate_hz = 4096.0
            win.receiver = SimpleNamespace(initialized=True, last_error='', stop=lambda: None)
            win.running = True
            win._start_analysis_worker()
            win.spectral_archive_interval_var.set('1')
            win.toggle_spectral_archive()
            archive = win.spectral_archive
            if archive is None or not archive.accepting:
                raise RuntimeError('failed to start segmented spectrum recording')
            samples = np.arange(512, dtype=np.int16)
            deadline = time.monotonic() + 10.0

            def feed(label, then):
                win.spectral_archive_label_var.set(label)
                win._spectral_archive_label_changed()
                target = win.analysis_frames + 8
                for _ in range(8):
                    win.iq_queue.put_nowait((samples, samples[::-1]))

                def wait_for_frames():
                    if win.analysis_frames >= target:
                        then()
                    elif time.monotonic() >= deadline:
                        raise TimeoutError('spectrum replay did not finish the FFT batch')
                    else:
                        root.after(20, wait_for_frames)

                root.after(20, wait_for_frames)

            def close_replay():
                win._on_close()
                check_archive(deadline)

            feed('Target ON', lambda: feed('Reference OFF', close_replay))

        def check_archive(deadline: float) -> None:
            if win.winfo_exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('window did not close after the spectrum archive was stopped')
                root.after(50, check_archive, deadline)
                return
            manifest = json.loads(archive.manifest_path.read_text(encoding='utf-8'))
            segments = manifest['segments']
            labels = {segment['label'] for segment in segments if segment['complete']}
            frame_count = sum(segment['frame_count'] for segment in segments)
            last_id = segments[-1]['last_analysis_frame_id'] if segments else 0
            first_id = segments[0]['first_analysis_frame_id'] if segments else 0
            psd_ok = False
            if segments:
                with np.load(archive.session_path / segments[0]['file'], allow_pickle=False) as stored:
                    psd_ok = (stored['mean_power_linear'].shape == stored['unflagged_exposure_seconds'].shape
                              and np.isfinite(stored['mean_power_linear']).all()
                              and np.all(stored['unflagged_exposure_seconds'] > 0))
            result['steps']['spectral_archive'] = {
                'state': manifest['state'], 'error': manifest.get('error'),
                'stop_reason': manifest['stop_reason'], 'segments': len(segments),
                'frame_count': frame_count, 'complete_labels': sorted(labels),
                'psd_ok': bool(psd_ok), 'continuous_frame_ids': last_id - first_id + 1 == frame_count,
            }
            result['ok'] &= bool(
                manifest['state'] == 'stopped' and manifest['stop_reason'] == 'app_closed'
                and labels == {'Target ON', 'Reference OFF'} and psd_ok
                and last_id - first_id + 1 == frame_count == 16)
            checkpoint('archive_verified')
            check_hi_line_validation()

        def check_hi_line_validation():
            from hi_line_panel import HiLinePanel
            from hi_line_live_panel import HiLineLivePanel
            from hi_line_selftest import make_archive
            from hi_line_validation import live_preview

            synthetic = Path(data_dir) / 'hi_validation_simulated'
            observation = make_archive(synthetic, seed=20, include_motion=True)
            repeat = make_archive(synthetic, seed=21, seconds_offset=140, tuning_mhz=1420.75)
            panel = HiLinePanel(root)
            panel.select_manifest(observation)
            panel.select_manifest(repeat, repeat=True)
            panel.analyze_button.invoke()
            deadline = time.monotonic() + 10.0

            def finish_hi_line():
                if panel.report is None:
                    if time.monotonic() >= deadline or not panel._busy:
                        raise RuntimeError(panel.detail_var.get() or 'HI validation timed out')
                    root.after(60, finish_hi_line)
                    return
                report = panel.report
                payload = report.payload()
                json.dumps(payload, allow_nan=False)
                candidate = report.main.candidate
                steps = dict(frequency_mhz=candidate.frequency_mhz, width_khz=candidate.width_khz,
                             exposures=report.main.exposure_seconds, repeat_agrees=report.repeat_agrees, retune_status=report.retune_status,
                             injection_rows=len(panel.injection_rows.get_children()),
                             input_provenance=payload['target']['input_provenance'])
                result['steps']['hi_line_validation'] = steps
                result['ok'] &= bool(abs(steps['frequency_mhz'] - 1420.485752) <= .006
                                     and steps['width_khz'] == 60 and steps['retune_status'] == 'agrees'
                                     and steps['exposures'] == (20., 40., 20.)
                                     and steps['injection_rows'] == 12 and steps['input_provenance'] == 'SIMULATED')
                panel.canvas.draw()
                panel.destroy()
                live = HiLineLivePanel(root)
                live.result = live_preview(observation)
                live._draw()
                live.canvas.draw()
                target = np.asarray(live.target_line.get_ydata())
                off = np.asarray(live.off_line.get_ydata())
                good = bool(live.result.simulated and np.isfinite(target).sum() > 50
                            and np.isfinite(off).sum() > 50 and np.nanmax(target) > 3.)
                result['steps']['hi_line_live'] = dict(ok=good, exposures=live.effective)
                result['ok'] &= good
                live.destroy()
                checkpoint('hi_line_verified')
                root.quit()

            root.after(60, finish_hi_line)

        def start_stress_test(deadline: float) -> None:
            # Let Tk lay out and draw the recreated sky window before the TCP
            # stream begins. Startup work otherwise competes with the timed run.
            if len(sky.chart.find_all()) <= 50:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f'sky chart did not render: state={sky.state()}, '
                        f'size={sky.chart.winfo_width()}x{sky.chart.winfo_height()}')
                sky.chart.request_redraw()
                root.after(50, start_stress_test, deadline)
                return
            win.start_receiver()
            if not win.running:
                raise RuntimeError('failed to start the loopback RTL-TCP receiver')
            checkpoint('stress_started')
            root.after(int(seconds * 1000), finish)

        root.after_idle(start_stress_test, time.monotonic() + 10.0)
        checkpoint('mainloop')
        root.mainloop()
        root.destroy()
    except Exception:
        result["ok"] = False
        result["error"] = traceback.format_exc()
    finally:
        faulthandler.cancel_dump_traceback_later()
        diagnostic.close()
        stop.set()
        result['runtime_directory'] = data_dir
        result["total_s"] = round(time.perf_counter() - started, 2)
        Path(result_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["ok"] else 1
