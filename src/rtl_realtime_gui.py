#!/usr/bin/env python3
"""Realtime RTL-SDR spectrum and raw IQ viewer: application entry point.

The implementation lives in ``spectrum_window`` (one source window),
``integration_panel``, ``integration``, ``dsp`` and ``app_settings``.  Names
are re-exported here so existing scripts and tests keep importing them from
``rtl_realtime_gui``.
"""

from __future__ import annotations

import os
import sys
import time
import tkinter as tk

import theme

theme.configure_matplotlib()

from ai_diagnostics import AiDiagnostics, POLL_MS  # noqa: E402
from app_settings import (  # noqa: E402
    SLOT_COUNT,
    SOURCE_MODE_LOCAL,
    SOURCE_MODE_REMOTE,
    application_directory,
    hz_to_mhz_text,
    load_source_settings,
    mhz_text_to_hz,
    save_source_settings,
)
from dsp import (  # noqa: E402
    IQChunkReader,
    SharpIQBalancer,
    blackman_harris_window,
    compute_power_spectrum,
    measure_image_ratio_db,
    measure_ppm,
    sharp_smooth_copy,
)
from integration import (  # noqa: E402
    HI_REST_FREQ_MHZ,
    RFI_DEFAULT_THRESHOLD_DB,
    RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB,
    BackgroundReference,
    NoncoherentIntegrator,
    TotalPowerRecorder,
    blank_range_values,
    compress_curve_for_display,
    detect_narrow_spikes_mask,
    excise_narrow_spikes_db,
    fit_arpls_baseline,
    fit_polynomial_baseline,
    fit_spectral_baseline,
    hann_correlated_window_variance,
    integration_start_status,
    measure_spectral_line_window,
    merge_frequency_ranges,
    nearest_curve_point,
    normalize_baseline_method,
    normalize_baseline_degree,
    parse_integration_minutes,
    polynomial_residual,
    rfi_detect_and_excise_db,
    rfi_single_frame_chi2_bias,
    rfi_threshold_warning,
    rolling_floor_db,
)
from spectrum_window import PLOT_NFFT, UPDATE_INTERVAL_MS, SpectrumWindow  # noqa: E402

# Historical name of the source window class.
Rsp1Gui = SpectrumWindow

__all__ = [
    "BackgroundReference",
    "HI_REST_FREQ_MHZ",
    "IQChunkReader",
    "MultiSourceApp",
    "NoncoherentIntegrator",
    "PLOT_NFFT",
    "RFI_DEFAULT_THRESHOLD_DB",
    "RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB",
    "Rsp1Gui",
    "SOURCE_MODE_LOCAL",
    "SOURCE_MODE_REMOTE",
    "SharpIQBalancer",
    "SpectrumWindow",
    "TotalPowerRecorder",
    "UPDATE_INTERVAL_MS",
    "application_directory",
    "blackman_harris_window",
    "blank_range_values",
    "compress_curve_for_display",
    "compute_power_spectrum",
    "detect_narrow_spikes_mask",
    "excise_narrow_spikes_db",
    "fit_arpls_baseline",
    "fit_polynomial_baseline",
    "fit_spectral_baseline",
    "hann_correlated_window_variance",
    "hz_to_mhz_text",
    "integration_start_status",
    "load_source_settings",
    "main",
    "measure_image_ratio_db",
    "measure_ppm",
    "measure_spectral_line_window",
    "merge_frequency_ranges",
    "mhz_text_to_hz",
    "nearest_curve_point",
    "normalize_baseline_degree",
    "normalize_baseline_method",
    "parse_integration_minutes",
    "polynomial_residual",
    "rfi_detect_and_excise_db",
    "rfi_single_frame_chi2_bias",
    "rfi_threshold_warning",
    "rolling_floor_db",
    "save_source_settings",
    "sharp_smooth_copy",
]


class MultiSourceApp(tk.Tk):
    """Root application owning one independent source window per slot.

    Each slot keeps its own receiver backend, DSP pipeline, plots, integration
    workspace, and persisted source settings. In spectrum mode channel 0
    opens at startup and closing all channels exits. In observatory mode
    the sky workspace owns the lifetime and opens channels on demand.
    """

    def __init__(self, *, ad9361_ptz: bool = False, observatory: bool = False) -> None:
        super().__init__()
        self.diagnostics: AiDiagnostics | None = None
        self.survey_inbox = None
        self.diagnostics_start_error = None
        self._diagnostic_after = None
        self._diagnostic_states = {}
        self.withdraw()
        self.title("RTL-SDR Multi-Source")
        theme.apply(self)
        self.slots = load_source_settings()
        if ad9361_ptz:
            from app_settings import SOURCE_MODE_AD9361
            # Runtime selection only; do not overwrite another saved source.
            saved=next((dict(s) for s in self.slots if s.get('mode')==SOURCE_MODE_AD9361),{})
            self.slots[0]={**dict(mode=SOURCE_MODE_AD9361,center_hz=1420655751.,
                fs_mhz='2.5',bw_mhz='2',gain_db='60',agc=False,rtl_agc=False,ppm='0',
                ad9361_protocol='HIS2',ad9361_board_host='192.168.1.10',
                ad9361_bind_host='0.0.0.0',ad9361_port='1234',integration_method='IF Average',
                if_intermediate_frames='8',if_dynamic_groups='8'),**saved}
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        self.screen_size = (screen_w, screen_h)
        # Single startup window: a large fixed default (2560x1600 for
        # high-DPI screens), clamped to the actual display.
        self.default_size = (min(2560, screen_w - theme.px(8)),
                             min(1600, screen_h - theme.px(60)))
        self.windows: list[SpectrumWindow] = []
        self.observatory = None
        self._closing_observatory = False
        if observatory and not ad9361_ptz:
            self._open_observatory()
        else:
            self._open_slot(0)
            if ad9361_ptz:
                self.after_idle(self._open_ad9361_ptz)
        try:
            self.diagnostics = AiDiagnostics(application_directory())
        except OSError as exc:
            self.diagnostics_start_error = str(exc)
        else:
            self.diagnostics.record("app", "started", "App diagnostics started")
            if {'--survey-control', '--mcp-control'}.intersection(sys.argv[1:]) or os.environ.get('RTL_SDR_SURVEY_CONTROL') == '1':
                from survey_script import SurveyInbox
                try:
                    self.survey_inbox = SurveyInbox(application_directory(), self.diagnostics.status(), self._survey_command)
                except (OSError, ValueError) as exc:
                    self.diagnostics.record('survey_control', 'startup_error', str(exc))
            if self.diagnostics.discovery_error:
                self.diagnostics.record("app", "discovery_error", self.diagnostics.discovery_error)
            self._sync_diagnostic_sources()
            self._diagnostic_tick()

    def _sync_diagnostic_sources(self) -> None:
        if self.diagnostics is not None:
            self.diagnostics.set_pipeline_sources({window.slot: window.diagnostics_progress for window in self.windows})

    def _diagnostic_tick(self) -> None:
        diagnostics = self.diagnostics
        try:
            now = time.monotonic()
            by_slot = {window.slot: window for window in self.windows}
            channels = [by_slot[slot].diagnostics_snapshot(now) if slot in by_slot else
                        {"slot": slot, "state": "window_closed"} for slot in range(SLOT_COUNT)]
            sky = self.observatory or getattr(sys.modules.get("star_ptz_window"), "_instance", None)
            pointing = sky.diagnostics_snapshot() if sky is not None and sky._root() is self else None
            diagnostics.publish({"mode": "observatory" if self.observatory is not None else "spectrum",
                                 "channels": channels, "pointing": pointing,
                                 "survey_control": self.survey_inbox.path.name if self.survey_inbox else None})
            if self.survey_inbox is not None:
                self.survey_inbox.poll()
            for channel in channels:
                slot = channel["slot"]
                self._record_diagnostic_change("source", slot, channel["state"],
                                               channel.get("source_error") or channel.get("analysis_error"))
                tuning = channel.get("applied_tuning")
                if tuning is not None:
                    setting = (f"{channel['source']}; epoch {channel['analysis_epoch']}; "
                               f"center {tuning['center_hz']:g} Hz; rate {tuning['sample_rate_hz']:g} Hz; "
                               f"FFT {channel['fft_bins']}")
                    self._record_diagnostic_change("configuration", slot, "applied", setting)
                else:
                    self._diagnostic_states.pop(("configuration", slot), None)
                integration = channel.get("integration")
                if integration:
                    self._record_diagnostic_change("integration", slot, integration["state"], integration["error"])
                bridge = channel.get("ifaverage_bridge")
                if bridge:
                    self._record_diagnostic_change("ifaverage_bridge", slot, bridge["state"], bridge["message"])
            if pointing:
                scan = pointing["scan"]
                self._record_diagnostic_change("scan", None, scan["phase"], scan["type"])
        except Exception as exc:
            diagnostics.capture_failed(exc)
        finally:
            self._diagnostic_after = self.after(POLL_MS, self._diagnostic_tick)

    def _survey_command(self, action, options):
        from observatory_control import COMMANDS, dispatch
        sky = self.observatory or getattr(sys.modules.get('star_ptz_window'), '_instance', None)
        if sky is not None and sky._root() is not self:
            sky = None
        fault = getattr(sky, '_mcp_motion_fault', None)
        if fault and action in ('mount_slew', 'mount_slew_encoder', 'mount_pulse', 'prepare', 'start'):
            raise RuntimeError(f'云台停止或通信异常，MCP 运动已锁定：{fault}')
        if action in COMMANDS:
            return dispatch(self, sky, action, options)
        if action == 'preview':
            import time
            from survey_script import survey_plan
            if sky is None or not sky._calibrated():
                raise ValueError('需要已校准的星图，预览不会连接或转动云台')
            return dict(motion=False, targets=survey_plan(sky._cfg, sky._pan_limits, time.time(), **options))
        if action in ('prepare', 'start') and self.survey_inbox is not None and self.survey_inbox.pending is not None:
            raise RuntimeError('IF Average 指令仍在执行，请稍后开始巡天')
        if action == 'prepare':
            from survey_script import safe_limits
            if set(options) != {'slot'} or type(options['slot']) is not int:
                raise ValueError('prepare 需要指定通道编号')
            source = next((w for w in self.windows if w.slot == options['slot'] and w.running), None)
            if source is None:
                raise ValueError('请先启动指定通道的接收源')
            if sky is None:
                source.open_star_window()
                sky = getattr(sys.modules['star_ptz_window'], '_instance', None)
            if sky is None or sky._survey is not None or sky.track_var.get():
                raise ValueError('星图不可用或云台正在工作')
            if sky.spectrum is not source:
                raise ValueError('星图已绑定到另一接收通道')
            safe_limits(sky._cfg, sky._pan_limits)
            if not sky._calibrated():
                raise ValueError('请先设定天空标定')
            if not sky.com_port_var.get().strip():
                raise ValueError('请先选定已验证的本地云台串口')
            if not (sky.ptz is not None and sky.ptz.connected):
                if sky.transport_var.get() != '本地 COM':
                    raise ValueError('脚本 prepare 仅允许连接已设置的本地 COM')
                sky._connect(quiet=True)
            plugin=source.ifaverage_plugin
            if plugin is None or not plugin.alive:
                source.open_ifaverage_plugin(quiet=True)
                plugin=source.ifaverage_plugin
            return dict(connected=bool(sky.ptz and sky.ptz.connected), slot=source.slot,
                        plugin_ready=bool(plugin and plugin.ready and not plugin.failed))
        if action == 'start':
            if sky is None:
                raise ValueError('请先用 prepare 打开星图并连接云台')
            return sky._script_queue_start(options)
        if action not in ('status', 'stop') or options:
            raise ValueError('未知的脚本巡天指令或参数')
        q = getattr(sky, '_observation_engine', None)
        if action == 'stop' and q is not None and q.adapter.scripted and q.active:
            sky._queue_stop()
        if q is None or not q.adapter.scripted:
            return dict(state='idle', scripted=False, pointing=sky.diagnostics_snapshot() if sky is not None else None)
        return dict(state=q.state, scripted=True, reason=q.reason, plan=str(q.path),
                    run_id=q.run_id, index=q.index, jobs=q.jobs)

    def _record_diagnostic_change(self, component: str, slot: int | None, state: str,
                                  detail: str | None) -> None:
        key = (component, slot)
        if self._diagnostic_states.get(key) != (state, detail):
            self._diagnostic_states[key] = (state, detail)
            self.diagnostics.record(component, state, detail or state, slot=slot)

    def report_callback_exception(self, exc, value, tb) -> None:
        if self.diagnostics is not None:
            self.diagnostics.record("ui", "callback_error", f"{exc.__name__}: {value}")
        super().report_callback_exception(exc, value, tb)

    def destroy(self) -> None:
        if self.survey_inbox is not None:
            self.survey_inbox.close()
        if self._diagnostic_after is not None:
            self.after_cancel(self._diagnostic_after)
            self._diagnostic_after = None
        if self.diagnostics is not None:
            self.diagnostics.close()
            self.diagnostics = None
        super().destroy()

    def _open_observatory(self) -> None:
        import star_ptz_window

        self.observatory = star_ptz_window.open_window(self, open_spectrum=self._open_observatory_spectrum)
        self.observatory.protocol("WM_DELETE_WINDOW", self._close_observatory)

    def _open_observatory_spectrum(self) -> None:
        sky = self.observatory
        source = sky.spectrum
        if source not in self.windows:
            source = next(iter(self.windows), None)
            if source is None:
                source = self._open_slot(0)
            sky._set_workspace_source(source)
        source.deiconify()
        source.lift()
        source.focus_set()

    def _close_observatory(self) -> None:
        if self.observatory is None or self._closing_observatory:
            return
        self._closing_observatory = True
        self.observatory._on_close()
        self.observatory = None
        if not self.windows:
            self.after_idle(self.destroy)
        for source in list(self.windows):
            source._on_close()

    def _open_ad9361_ptz(self) -> None:
        import star_ptz_window
        self.windows[0].open_star_window()
        sky=star_ptz_window._instance
        if sky is not None:
            sky.sharp_backend_var.set('App 接收源')
            job=sky._cfg.get('solar_scan_job')
            if (isinstance(job,dict) and job.get('status')=='armed'
                    and job.get('spec',{}).get('source_mode')!='AD9361 UDP'):
                sky._cfg['solar_scan_job']={**job,'status':'needs_rearm_for_ad9361'}
                sky._beam_job_label()

    def _open_slot(self, slot: int) -> SpectrumWindow:
        settings = dict(self.slots[slot])
        if not settings.get("geometry"):
            win_w, win_h = self.default_size
            if slot == 0:
                pos_x, pos_y = theme.px(4), theme.px(24)
            else:
                # Additional channels open at the right edge, on top.
                pos_x = max(theme.px(4), self.screen_size[0] - win_w - theme.px(8))
                pos_y = theme.px(24)
            settings["geometry"] = f"{win_w}x{win_h}+{pos_x}+{pos_y}"
            settings["dpi_scale"] = theme.SCALE
        window = SpectrumWindow(
            self,
            slot=slot,
            settings=settings,
            on_close_callback=self._on_window_closed,
            on_add_channel=self.open_next_channel,
        )
        self.windows.append(window)
        self._sync_diagnostic_sources()
        return window

    def open_next_channel(self) -> None:
        """Open the next closed channel window, or raise the existing one."""
        open_slots = {window.slot for window in self.windows}
        for slot in range(SLOT_COUNT):
            if slot not in open_slots:
                window = self._open_slot(slot)
                window.lift()
                window.focus_set()
                return
        other = next((window for window in self.windows if window.slot != 0), None)
        if other is not None:
            other.lift()

    def _on_window_closed(self, window: SpectrumWindow) -> None:
        if window in self.windows:
            self.windows.remove(window)
            self._sync_diagnostic_sources()
        if self._closing_observatory:
            if not self.windows:
                self.after_idle(self.destroy)
            return
        sky = self.observatory
        if sky is not None:
            self.slots[window.slot] = load_source_settings()[window.slot]
            if sky.spectrum is window:
                if sky._survey is not None:
                    sky._survey_stop()
                sky._set_workspace_source(None)
            return
        if not self.windows:
            # Defer past the closing window's own destroy() so the root is
            # never torn down from inside a live widget callback.
            self.after_idle(self.destroy)


def main(*, ad9361_ptz: bool = False, observatory: bool = False) -> int:
    theme.enable_dpi_awareness()
    app = MultiSourceApp(ad9361_ptz=ad9361_ptz,observatory=observatory)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
