"""Non-coherent integration window, mixed into the spectrum window.

The methods here read and write the spectrum window's state (FFT frames,
receiver configuration, Tk variables), so this is a mixin rather than a
standalone widget.
"""

from __future__ import annotations

import json
import time
import tkinter as tk
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import theme
from plot_blit import BlitManager
from plot_limits import stable_limits
from app_settings import SOURCE_MODE_RSP1, SOURCE_MODE_AD9361, SOURCE_MODE_RSA, application_directory, mhz_text_to_hz
from rsp1_native_integration import NativeNoncoherentIntegrator
from integration import (
    HI_REST_FREQ_MHZ,
    INTEGRATION_DISPLAY_POINTS,
    MANUAL_AVERAGE_METHOD,
    RFI_DEFAULT_THRESHOLD_DB,
    RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB,
    NoncoherentIntegrator,
    IFAverageIntegrator,
    blank_range_values,
    compress_curve_for_display,
    fit_spectral_baseline,
    integration_start_status,
    measure_spectral_line_window,
    merge_frequency_ranges,
    nearest_curve_point,
    normalize_baseline_method,
    normalize_baseline_degree,
    parse_integration_minutes,
    parse_background_ratio,
    rfi_threshold_warning,
    rolling_floor_db,
)
from signal_diagnostics import INTEGRATION_QUEUE_LIMIT
from integration_checkpoints import CHECKPOINT_INTERVAL_SECONDS
from spectral_archive import SpectralArchive

INTEGRATION_PLOT_UPDATE_INTERVAL_S = 1.0 / 2.0
DOPPLER_LINE_COLOR = "#ffcc66"   # dotted line: expected local hydrogen line


def _manual_average_status(average, receiver_running):
    state = ('已停止' if average.finished else '已暂停' if average.paused else
             '累计中' if average.frame_count else '等待 FFT' if receiver_running else '等待接收启动')
    return (f'累计平均 · {state} · 有效 {average.elapsed_seconds / 60.0:.3f} 分钟'
            f' · {average.frame_count:,} FFT · 手动停止')


def _line_metric_frame_count(integration) -> int:
    """Use the frames in the displayed window for noise statistics."""
    if isinstance(integration, IFAverageIntegrator):
        return max(1, int(integration.window_frame_count))
    return max(1, int(integration.frame_count))


def _mark_integration_consumed(panel, count):
    if count:
        epoch = getattr(panel, 'analysis_epoch', 0)
        previous_epoch, previous_count, _ = getattr(panel, '_diagnostic_integration_drain', (epoch, 0, None))
        panel._diagnostic_integration_drain = (epoch, count + (previous_count if previous_epoch == epoch else 0),
                                               time.monotonic())


class IntegrationPanelMixin:
    def _spectral_archive_receiver_config(self):
        config = self._background_config()
        # Display averaging is independent of the raw Hann periodograms.
        for key in ('averaging_mode', 'intermediate_frames', 'dynamic_groups'):
            config.pop(key, None)
        return config

    def _refresh_spectral_archive_context(self, *, configuration=False):
        archive = self.spectral_archive
        if archive is None or not archive.accepting:
            return
        pointing = self._pointing_snapshot()
        if pointing is not None:
            pointing = dict(pointing, snapshot_utc=datetime.now(timezone.utc).isoformat())
        diagnostics = self._source_diagnostics_snapshot() or {}
        config = self._spectral_archive_receiver_config() if configuration else None
        with self.analysis_lock:
            self._spectral_archive_pointing = pointing
            self._spectral_archive_diagnostics = diagnostics
            if config is not None:
                self._spectral_archive_config = config

    def _spectral_archive_capture(self, epoch, nfft, sample_rate, center_hz, rfi):
        """Freeze the metadata for an IQ frame without calling Tk from the FFT worker."""
        with self.analysis_lock:
            archive = self.spectral_archive
            if archive is None or not archive.accepting:
                return None
            config = dict(self._spectral_archive_config)
            label = self._spectral_archive_label
            pointing = self._spectral_archive_pointing
            diagnostics = self._spectral_archive_diagnostics
        enabled, window, threshold = rfi
        config.update(center_frequency_hz=round(float(center_hz), 3),
                      sample_rate_hz=round(float(sample_rate), 3), nfft=nfft,
                      rfi_excision=enabled, rfi_window_bins=window, rfi_threshold_db=threshold)
        profile = getattr(self, '_his2_profile_pending', None)
        if config.get('transport_protocol') == 'HIS2' and profile:
            config.update(radio_metadata=profile, bandwidth_hz=profile['bandwidth_hz'],
                          rx_gain_db=profile['gain_db'], agc=False,
                          configuration_authority='HIS2_firmware_radio_readback')
        return archive, label, {'analysis_epoch': epoch, 'receiver_config': config,
                                'pointing': pointing, 'source_diagnostics': diagnostics}

    def _spectral_archive_label_changed(self):
        if self._hi_line_owns_archive():
            return
        label = self.spectral_archive_label_var.get()
        with self.analysis_lock:
            self._spectral_archive_label = label

    def _check_spectral_archive_diagnostics(self, *, planned_rtl_resets=0):
        archive = self.spectral_archive
        if archive is None or not archive.accepting:
            return
        previous = self._spectral_archive_counter_base
        current = self._source_diagnostics_snapshot() or {}
        self._spectral_archive_counter_base = current
        counter_names = (
            'receiver_dropped_blocks', 'missing_api_samples', 'native_queue_dropped_samples',
            'gui_dropped_blocks', 'missing_blocks', 'incomplete_blocks', 'records_rejected',
            'invalid_packets', 'dropped_samples', 'bridge_dropped_blocks',
            'reset_events', 'invalid_sample_blocks',
        )
        issues = []
        for name in counter_names:
            before, after = previous.get(name), current.get(name)
            if isinstance(before, (int, float)) and isinstance(after, (int, float)):
                delta = after - before
                if name == 'reset_events':
                    delta -= planned_rtl_resets
                if delta > 0:
                    issues.append(f'{name} increased by {delta:g}')
        if issues:
            archive.mark_incomplete('; '.join(issues))

    def _request_spectral_archive_stop(self, reason, *, error=None):
        archive = self.spectral_archive
        if archive is None or not archive.accepting:
            return
        with self.analysis_lock:
            # Published frames are already in the archive queue. FFTs still
            # being computed and unprocessed IQ fall outside this boundary.
            self._check_spectral_archive_diagnostics()
            if not error and not getattr(self.receiver, 'initialized', False):
                reason = 'receiver_error'
                error = getattr(self.receiver, 'last_error', '') or 'receiver stopped unexpectedly'
            elif not error and self.analysis_error:
                reason, error = 'analysis_error', self.analysis_error
            if error:
                archive.mark_incomplete(error)
            archive.stop(reason)
        self._refresh_spectral_archive_status()

    def toggle_spectral_archive(self):
        if self._hi_line_owns_archive():
            return
        archive = self.spectral_archive
        if archive is not None and archive.accepting:
            self._request_spectral_archive_stop('manual_stop')
            return
        if archive is not None and archive.status['state'] == 'stopping':
            return
        if not self.running or not getattr(self.receiver, 'initialized', False) or self.analysis_error:
            messagebox.showinfo('分段谱存档', '请先连接接收机并开始采集。', parent=self.integration_window)
            return
        try:
            self._start_spectral_archive(float(self.spectral_archive_interval_var.get()),
                                         self.spectral_archive_label_var.get())
        except (OSError, TypeError, ValueError) as exc:
            messagebox.showerror('分段谱存档', str(exc), parent=self.integration_window)

    def _start_spectral_archive(self, interval, label, *, hi_settings=None):
        previous = self.spectral_archive
        if previous is not None and previous.status['state'] in ('recording', 'stopping'):
            raise ValueError('当前已有一份存档正在采集或保存。')
        if not self.running or not getattr(self.receiver, 'initialized', False) or self.analysis_error:
            raise ValueError('请先连接接收机并开始采集。')
        config = self._spectral_archive_receiver_config()
        if hi_settings is not None:
            from hi_line_validation import check_live_setup
            frequency = self.frequency_axis.get(self.analysis_nfft, self.sample_rate_hz, self.center_hz)
            check_live_setup(frequency, config, hi_settings)
        pointing = self._pointing_snapshot()
        diagnostics = self._source_diagnostics_snapshot() or {}
        archive = SpectralArchive(application_directory() / 'exports' / 'spectral_sessions', interval, {
            'analysis_epoch': self.analysis_epoch,
            'receiver_config': config,
            'pointing': pointing,
            'source_diagnostics': diagnostics,
        })
        with self.analysis_lock:
            self._spectral_archive_counter_base = diagnostics
            self._spectral_archive_config = config
            self._spectral_archive_pointing = pointing
            self._spectral_archive_diagnostics = diagnostics
            self._spectral_archive_label = label
            self._hi_line_live_archive = archive if hi_settings is not None else None
            self._hi_line_role_started = time.monotonic()
            self.spectral_archive = archive
        self._refresh_spectral_archive_status()
        return archive

    def _hi_line_owns_archive(self):
        archive = getattr(self, '_hi_line_live_archive', None)
        return (archive is not None and archive is self.spectral_archive
                and archive.status['state'] in ('recording', 'stopping'))

    def _set_live_hi_role(self, archive, label):
        if archive is not self.spectral_archive or not archive.accepting:
            raise ValueError('当前氢线存档已结束。')
        pointing = self._pointing_snapshot()
        with self.analysis_lock:
            self._spectral_archive_label = label
            self._spectral_archive_pointing = pointing
            self._hi_line_role_started = time.monotonic()

    def _refresh_spectral_archive_status(self):
        archive = getattr(self, 'spectral_archive', None)
        button = getattr(self, 'spectral_archive_button', None)
        status_var = getattr(self, 'spectral_archive_status_var', None)
        if archive is None:
            if status_var is not None:
                status_var.set('未记录')
            if button is not None:
                button.configure(text='开始存档', state=tk.NORMAL)
            return
        status = archive.status
        if status['state'] == 'recording':
            text = (f"记录中 · {status['segments']} 段 · "
                    f"当前 {status['current_effective_seconds']:.1f} s · {status['path']}")
            if status['error']:
                text += f" · 完整性异常：{status['error']}"
            button_text, button_state = '停止存档', tk.NORMAL
        elif status['state'] == 'stopping':
            text = f"正在结束并落盘 · {status['path']}"
            button_text, button_state = '正在保存', tk.DISABLED
        elif status['state'] == 'incomplete':
            text = f"存档不完整：{status['error'] or '写入失败'} · {status['path']}"
            button_text, button_state = '开始新存档', tk.NORMAL
        else:
            text = f"已保存 {status['segments']} 段 · {status['path']}"
            button_text, button_state = '开始新存档', tk.NORMAL
        if status_var is not None:
            status_var.set(text)
        live_owns = self._hi_line_owns_archive()
        if button is not None:
            button.configure(text='由实时氢线控制' if live_owns else button_text,
                             state=tk.DISABLED if live_owns else button_state)
        label_combo = getattr(self, 'spectral_archive_label_combo', None)
        if label_combo is not None:
            label_combo.configure(state=tk.DISABLED if live_owns else 'readonly')

    def _checkpoint_integration(self, reason='periodic'):
        writer = getattr(self, '_integration_checkpoint_writer', None)
        if writer is None:
            return
        integration = self.integration
        frequency = self.integration_frequency_mhz
        if isinstance(integration, IFAverageIntegrator) or not integration.frame_count or frequency is None:
            return
        now = time.monotonic()
        try:
            run = self._checkpoint_run
            if run is None:
                run = self._checkpoint_run = {
                    'id': f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:12]}',
                    'receiver_config': self._background_config(), 'first_pointing': self._pointing_snapshot(),
                    'next_at': 0.0, 'submitted': None,
                }
            stamp = (integration.frame_count, integration.finished)
            if stamp == run['submitted'] or (reason == 'periodic' and now < run['next_at']):
                return
            linear = integration.average_linear()
            if linear is None or frequency.shape != linear.shape:
                raise ValueError('Checkpoint frequency axis does not match spectrum')
            config = run['receiver_config']
            payload = {
                'format_version': 1, 'checkpoint_scope': 'cumulative_since_run_start',
                'run_id': run['id'], 'reason': reason, 'capture_kind': 'target',
                'integration_backend': 'app_rsp1_native' if self._integration_uses_native_power() else 'app_python',
                'mode': 'manual_stop' if integration.manual_stop else 'timed',
                'analysis_epoch': self.analysis_epoch, 'slot': self.slot,
                'receiver_config': config, 'power_unit': getattr(integration, 'power_unit', 'dBFS/Hz'),
                'frame_count': int(integration.frame_count), 'effective_seconds': float(integration.elapsed_seconds),
                'frequency_mhz': frequency.copy(), 'average_power_linear': linear.copy(),
                'background_applied_to_raw_psd': False, 'finished': bool(integration.finished),
                'first_pointing': run['first_pointing'], 'pointing_at_snapshot': self._pointing_snapshot(),
                'receiver_dropped_blocks': getattr(self.receiver, 'dropped_chunks', None),
                'fft_discarded_partial_samples': self.analysis_gap_discarded_samples,
            }
            if self.background.finished and self.background.config == config:
                reference = self.background.reference_linear()
                if reference is not None:
                    payload['background_reference'] = {
                        'frequency_mhz': self.background.frequency_mhz.copy(), 'power_linear': reference.copy(),
                        'effective_seconds': self.background.elapsed_seconds,
                        'frame_count': self.background.frame_count, 'file': self.background_file,
                    }
            if writer.submit(run['id'], payload):
                run['submitted'] = stamp
            run['next_at'] = now + CHECKPOINT_INTERVAL_SECONDS
        except (ValueError, TypeError, AttributeError, OSError) as exc:
            writer.fail(f'{type(exc).__name__}: {exc}')

    def _finish_checkpoint_run(self, reason):
        self._checkpoint_integration(reason)
        self._checkpoint_run = None

    def _reset_integration_run(self, duration, reason):
        self._finish_checkpoint_run(reason)
        self.integration.reset(duration)
        self._integration_started_at = time.monotonic()
        self._integration_finished_at = None
        with self.analysis_lock:
            self.integration_pending.clear()
        self.integration_frequency_mhz = None
        self.integration_plot_cache = None
        self.integration_display_cache = None

    def _freeze_integration_run(self, reason):
        self.integration.stop()
        self._integration_finished_at = getattr(self, '_integration_finished_at', None) or time.monotonic()
        self._checkpoint_integration(reason)

    def _configure_integration_backend(self) -> None:
        native = (getattr(self.receiver, 'continuous_fft', False) if self.receiver is not None
                  else self.source_mode_var.get() == SOURCE_MODE_RSP1)
        continuous = self.integration_method_var.get() == 'IF Average'
        manual = self.integration_method_var.get() == MANUAL_AVERAGE_METHOD
        current_continuous = isinstance(self.integration, IFAverageIntegrator)
        current_native = (self.integration.native_backend if current_continuous
                          else isinstance(self.integration, NativeNoncoherentIntegrator))
        intermediate = int(self.if_intermediate_var.get()) if continuous else 1
        dynamic = int(self.if_dynamic_var.get()) if continuous else 1
        changed = (current_continuous != continuous or native != current_native or
                   manual != self.integration.manual_stop or
                   (continuous and (self.integration.intermediate_frames != intermediate or
                                    self.integration.dynamic_groups != dynamic)))
        if changed:
            duration = self.integration.duration_seconds
            if continuous:
                factory = (lambda seconds: NativeNoncoherentIntegrator(seconds, self.sample_rate_hz)) if native else NoncoherentIntegrator
                candidate = IFAverageIntegrator(intermediate, dynamic, factory, native,
                                               average_domain='rms_amplitude')
                candidate.validate_size(self.analysis_nfft)
                candidate.duration_seconds = duration
            else:
                candidate = (NativeNoncoherentIntegrator(duration, self.sample_rate_hz,manual_stop=manual)
                             if native else NoncoherentIntegrator(duration,manual_stop=manual))
            if not native:
                candidate.power_unit = 'dBFS/Hz'
            finish = getattr(self, '_finish_checkpoint_run', None)
            if finish is not None:
                finish('integration_mode_changed')
            if hasattr(self.integration, 'close'):
                self.integration.close()
            self.integration = candidate
            self._integration_started_at = self._integration_finished_at = None
            self._stopped_analysis_config = None
            self.integration_frequency_mhz = None
            self.integration_plot_cache = None
            self.integration_display_cache = None
        if native:
            self.integration.sample_rate_hz = self.sample_rate_hz
        self.integration.power_unit = ('relative_API_IQ_unit_squared_per_Hz'
            if self.source_mode_var.get()==SOURCE_MODE_RSA else 'dBFS/Hz')
        unit = getattr(self.integration, 'power_unit', 'dBFS-bin')
        for name in ('integration_ax', 'radiometer_ax'):
            ax = getattr(self, name, None)
            if ax is not None:
                ax.set_ylabel(f'平均功率 ({unit})')

    def _integration_uses_native_power(self):
        return (isinstance(self.integration, NativeNoncoherentIntegrator) or
                isinstance(self.integration, IFAverageIntegrator) and self.integration.native_backend)

    def open_hi_line_validation(self):
        panel = getattr(self, "_hi_line_panel", None)
        if panel is None or not panel.winfo_exists():
            from hi_line_panel import HiLinePanel
            panel = self._hi_line_panel = HiLinePanel(self.integration_window or self)
        panel.deiconify()
        panel.lift()
        return panel

    def open_live_hi_line(self):
        panel = getattr(self, '_live_hi_panel', None)
        if panel is None or not panel.winfo_exists():
            from hi_line_live_panel import HiLineLivePanel
            panel = self._live_hi_panel = HiLineLivePanel(self)
        panel.deiconify()
        panel.lift()
        return panel

    def open_integration_window(self, auto_start: bool = False) -> None:
        self._configure_integration_backend()
        if self.integration_window is not None and self.integration_window.winfo_exists():
            self.integration_window.deiconify()
            self.integration_window.lift()
            self.integration_blit.invalidate()
            if auto_start:
                self.start_integration()
            elif self.integration.frame_count == 0 and not self.integration.finished:
                self.start_integration()
            return

        window = tk.Toplevel(self)
        theme.style_window(window)
        window.title(f"非相干积分 · 通道{self.slot}")
        window.geometry(f"{theme.px(1080)}x{theme.px(760)}")
        window.minsize(theme.px(860), theme.px(600))
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        # Updates are skipped while the panel is withdrawn or minimized, so
        # repaint everything whenever it becomes visible again.
        window.bind("<Map>", self._on_integration_window_mapped)
        self.integration_window = window
        pad = theme.px(10)

        bar = ttk.Frame(window, padding=(pad, pad, pad, theme.px(6)))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(bar, text="积分", style="Section.TLabel").pack(side=tk.LEFT, padx=(0, pad))
        ttk.Label(bar, text="时长 (分钟)", style="Muted.TLabel").pack(side=tk.LEFT)
        self.integration_duration_entry = ttk.Entry(bar, textvariable=self.integration_duration_var, width=7)
        self.integration_duration_entry.pack(side=tk.LEFT, padx=(4, 6))
        ttk.Button(bar, text="开始 / 重置", style="Accent.TButton", command=self.start_integration).pack(side=tk.LEFT)
        self.integration_pause_button = ttk.Button(
            bar, text="暂停", command=self.toggle_integration_pause, state=tk.DISABLED
        )
        self.integration_pause_button.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="导出", style="Small.TButton", command=self.export_integration).pack(
            side=tk.LEFT, padx=(4, 0)
        )
        ttk.Button(bar, text="总功率", style="Small.TButton", command=self.open_radiometer_window).pack(
            side=tk.LEFT, padx=(4, 0)
        )
        ttk.Separator(bar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=pad)
        ttk.Label(bar, text="显示", style="Muted.TLabel").pack(side=tk.LEFT)
        mode_combo = ttk.Combobox(
            bar,
            textvariable=self.integration_display_mode_var,
            values=("积分谱", "背景参考", "校准后谱", "基线", "积分残差谱"),
            state="readonly",
            width=10,
        )
        mode_combo.pack(side=tk.LEFT, padx=(4, 6))
        mode_combo.bind("<<ComboboxSelected>>", self._on_integration_display_mode_changed)
        ttk.Label(bar, text="基线阶数", style="Muted.TLabel").pack(side=tk.LEFT)
        degree_entry = ttk.Spinbox(
            bar, from_=0, to=20, textvariable=self.integration_degree_var, width=4,
            command=self._update_integration_plot,
        )
        degree_entry.pack(side=tk.LEFT, padx=(4, 0))
        degree_entry.bind("<Return>", lambda _event: self._update_integration_plot())

        baseline_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(6)))
        baseline_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(baseline_bar, text="基线处理", style="Section.TLabel").pack(
            side=tk.LEFT, padx=(0, pad)
        )
        ttk.Label(baseline_bar, text="方法", style="Muted.TLabel").pack(side=tk.LEFT)
        baseline_combo = ttk.Combobox(
            baseline_bar,
            textvariable=self.integration_baseline_method_var,
            values=("稳健多项式", "arPLS"),
            state="readonly",
            width=12,
        )
        baseline_combo.pack(side=tk.LEFT, padx=(4, 10))
        baseline_combo.bind("<<ComboboxSelected>>", self._on_baseline_settings_changed)
        ttk.Checkbutton(
            baseline_bar,
            text="自动保护氢线",
            variable=self.hydrogen_protection_var,
            command=self._on_baseline_settings_changed,
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(baseline_bar, text="±", style="Muted.TLabel").pack(side=tk.LEFT)
        hydrogen_width_entry = ttk.Entry(
            baseline_bar, textvariable=self.hydrogen_protection_width_var, width=7
        )
        hydrogen_width_entry.pack(side=tk.LEFT, padx=(2, 4))
        hydrogen_width_entry.bind("<Return>", lambda _event: self._on_baseline_settings_changed())
        ttk.Label(baseline_bar, text="MHz（按指向或 1420.406 静止频回退）", style="Muted.TLabel").pack(side=tk.LEFT)
        if getattr(self, "baseline_warning_var", None) is not None:
            ttk.Label(baseline_bar, textvariable=self.baseline_warning_var, style="Muted.TLabel").pack(
                side=tk.LEFT, padx=(8, 0)
            )

        average_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(6)))
        average_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(average_bar,text='平均方式',style='Section.TLabel').pack(side=tk.LEFT,padx=(0,8))
        self.integration_method_combo = ttk.Combobox(average_bar,textvariable=self.integration_method_var,
            values=('定时累计','IF Average',MANUAL_AVERAGE_METHOD),state='readonly',width=23)
        self.integration_method_combo.pack(side=tk.LEFT,padx=(0,10))
        self.integration_method_combo.bind('<<ComboboxSelected>>',lambda _event:self.start_integration())
        self.integration_stop_button = ttk.Button(average_bar,text='停止累计',
            command=self.stop_integration,state=tk.DISABLED)
        self.integration_stop_button.pack(side=tk.LEFT,padx=(0,10))
        ttk.Label(average_bar,text='Intermediate average',style='Muted.TLabel').pack(side=tk.LEFT)
        self.if_intermediate_entry = ttk.Entry(average_bar,textvariable=self.if_intermediate_var,width=7)
        self.if_intermediate_entry.pack(side=tk.LEFT,padx=(4,10))
        ttk.Label(average_bar,text='Dynamic averaging（组）',style='Muted.TLabel').pack(side=tk.LEFT)
        self.if_dynamic_entry = ttk.Entry(average_bar,textvariable=self.if_dynamic_var,width=7)
        self.if_dynamic_entry.pack(side=tk.LEFT,padx=(4,8))
        ttk.Button(average_bar,text='应用 / 重置',command=self.start_integration).pack(side=tk.LEFT)
        for entry in (self.if_intermediate_entry,self.if_dynamic_entry):
            entry.bind('<Return>',lambda _event:self.start_integration())

        view_bar = ttk.Frame(window,padding=(pad,0,pad,theme.px(6)))
        view_bar.pack(side=tk.TOP,fill=tk.X)
        ttk.Label(view_bar,text='FFT resolution',style='Muted.TLabel').pack(side=tk.LEFT)
        fft_combo = ttk.Combobox(view_bar,textvariable=self.nfft_var,state='readonly',width=9,
            values=tuple(2**i for i in range(9,19)))
        fft_combo.pack(side=tk.LEFT,padx=(4,12))
        fft_combo.bind('<<ComboboxSelected>>',lambda _event:self._set_nfft(self.nfft_var.get()))
        ttk.Label(view_bar,text='Gain（显示）',style='Muted.TLabel').pack(side=tk.LEFT)
        for variable, start, end in ((self.integration_display_gain_var,.1,20),
                                     (self.integration_display_level_var,-120,120)):
            if variable is self.integration_display_level_var:
                ttk.Label(view_bar,text='Level（dB）',style='Muted.TLabel').pack(side=tk.LEFT)
            entry=ttk.Spinbox(view_bar,textvariable=variable,from_=start,to=end,width=6,
                             increment=.5,command=self._update_integration_plot)
            entry.pack(side=tk.LEFT,padx=(4,12))
            entry.bind('<Return>',lambda _event:self._update_integration_plot())
        ttk.Label(view_bar,text='Gain / Level 仅调整纵轴',
                  style='Muted.TLabel').pack(side=tk.LEFT)

        bg_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(6)))
        bg_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(bg_bar, text="背景参考", style="Section.TLabel").pack(side=tk.LEFT, padx=(0, pad))
        ttk.Label(bg_bar, text="时长 (分钟)", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(bg_bar, textvariable=self.background_duration_var, width=6).pack(side=tk.LEFT, padx=(4, 6))
        self.background_capture_button = ttk.Button(
            bg_bar, text="采集背景", command=self.start_background_capture
        )
        self.background_capture_button.pack(side=tk.LEFT)
        for text, command in (
            ("停止", self.stop_background_capture),
            ("保存", self.save_background),
            ("加载", self.load_background),
            ("清除", self.clear_background),
        ):
            ttk.Button(bg_bar, text=text, style="Small.TButton", command=command).pack(side=tk.LEFT, padx=(4, 0))
        self.background_apply_check = ttk.Checkbutton(
            bg_bar, text="应用背景", variable=self.background_apply_var,
            command=self._on_background_apply_changed,
        )
        self.background_apply_check.pack(side=tk.LEFT, padx=(pad, 4))
        ttk.Label(bg_bar, text="参考缩放 %（>0）", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(bg_bar, textvariable=self.background_ratio_var, width=5).pack(side=tk.LEFT, padx=(4, 0))

        archive_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(6)))
        archive_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(archive_bar, text='分段谱存档', style='Section.TLabel').pack(side=tk.LEFT, padx=(0, pad))
        ttk.Label(archive_bar, text='每段有效秒数', style='Muted.TLabel').pack(side=tk.LEFT)
        ttk.Combobox(
            archive_bar, textvariable=self.spectral_archive_interval_var,
            values=('10', '30', '60'), state='readonly', width=5,
        ).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Label(archive_bar, text='观测段', style='Muted.TLabel').pack(side=tk.LEFT)
        self.spectral_archive_label_combo = ttk.Combobox(
            archive_bar, textvariable=self.spectral_archive_label_var,
            values=('Target ON', 'Reference OFF', 'Calibration', 'Other'),
            state='readonly', width=14,
        )
        self.spectral_archive_label_combo.pack(side=tk.LEFT, padx=(4, 8))
        self.spectral_archive_label_combo.bind(
            '<<ComboboxSelected>>', lambda _event: self._spectral_archive_label_changed())
        self.spectral_archive_button = ttk.Button(
            archive_bar, text='开始存档', command=self.toggle_spectral_archive,
        )
        self.spectral_archive_button.pack(side=tk.LEFT)
        ttk.Button(archive_bar, text="实时氢线…", command=self.open_live_hi_line).pack(
            side=tk.LEFT, padx=(theme.px(8), 0))
        ttk.Button(archive_bar, text="氢线验证…", command=self.open_hi_line_validation).pack(
            side=tk.LEFT, padx=(theme.px(8), 0))
        archive_status_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(4)))
        archive_status_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(archive_status_bar, textvariable=self.spectral_archive_status_var,
                  style='Muted.TLabel', anchor=tk.W, wraplength=theme.px(1000)).pack(
                      side=tk.LEFT, fill=tk.X, expand=True)

        processing_bar = ttk.Frame(window,padding=(pad,0,pad,theme.px(6)))
        processing_bar.pack(side=tk.TOP,fill=tk.X)
        ttk.Checkbutton(
            processing_bar, text="去噪声底", variable=self.floor_flatten_var, command=self._update_integration_plot
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(processing_bar, text="窗(bin)", style="Muted.TLabel").pack(side=tk.LEFT)
        floor_entry = ttk.Entry(processing_bar, textvariable=self.floor_window_var, width=7)
        floor_entry.pack(side=tk.LEFT, padx=(4, 0))
        floor_entry.bind("<Return>", lambda _event: self._on_rfi_settings_changed())
        ttk.Checkbutton(
            processing_bar, text="RFI切除", variable=self.rfi_excise_var, command=self._on_rfi_settings_changed
        ).pack(side=tk.LEFT, padx=(pad, 4))
        ttk.Label(processing_bar, text="门限(dB)", style="Muted.TLabel").pack(side=tk.LEFT)
        rfi_entry = ttk.Entry(processing_bar, textvariable=self.rfi_threshold_var, width=4)
        rfi_entry.pack(side=tk.LEFT, padx=(4, 0))
        rfi_entry.bind("<Return>", lambda _event: self._on_rfi_settings_changed())
        if getattr(self, "rfi_warning_var", None) is not None:
            ttk.Label(processing_bar, textvariable=self.rfi_warning_var, style="Muted.TLabel").pack(
                side=tk.LEFT, padx=(8, 0)
            )

        guard_bar = ttk.Frame(window, padding=(pad, 0, pad, theme.px(6)))
        guard_bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(guard_bar, text="保护频段", style="Section.TLabel").pack(side=tk.LEFT, padx=(0, pad))
        ttk.Entry(guard_bar, textvariable=self.background_protection_low_var, width=12).pack(side=tk.LEFT)
        ttk.Label(guard_bar, text="–", style="Muted.TLabel").pack(side=tk.LEFT, padx=4)
        ttk.Entry(guard_bar, textvariable=self.background_protection_high_var, width=12).pack(side=tk.LEFT)
        ttk.Label(guard_bar, text="MHz", style="Muted.TLabel").pack(side=tk.LEFT, padx=(4, 6))
        ttk.Button(guard_bar, text="添加", style="Small.TButton", command=self.add_background_protection).pack(side=tk.LEFT)
        ttk.Button(guard_bar, text="清空", style="Small.TButton", command=self.clear_background_protection).pack(
            side=tk.LEFT, padx=(4, 0)
        )
        ttk.Checkbutton(
            guard_bar, text="挖除显示", variable=self.display_blank_var, command=self._update_integration_plot
        ).pack(side=tk.LEFT, padx=(pad, 0))
        ttk.Label(guard_bar, text="也可在下方图中按住左键拖选", style="Muted.TLabel").pack(side=tk.LEFT, padx=pad)

        status_bar = ttk.Frame(window, style="App.TFrame", padding=(pad, theme.px(4)))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(status_bar, textvariable=self.integration_status_var, style="Status.TLabel").pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )
        ttk.Label(status_bar, textvariable=self.background_status_var, style="Status.TLabel").pack(side=tk.RIGHT)

        figure = Figure(figsize=(10.0, 6.0), dpi=theme.figure_dpi())
        theme.style_figure(figure)
        self.integration_ax = figure.add_subplot(1, 1, 1)
        theme.style_axes(self.integration_ax)
        self.integration_line, = self.integration_ax.plot([], [], lw=1.0, color=theme.INTEGRATION)
        self.integration_baseline_line, = self.integration_ax.plot(
            [], [], lw=1.1, linestyle="--", color=theme.BASELINE
        )
        self.integration_residual_line, = self.integration_ax.plot([], [], lw=1.0, color=theme.RESIDUAL)
        self.integration_baseline_line.set_visible(False)
        self.integration_residual_line.set_visible(False)
        self.doppler_line = self.integration_ax.axvline(
            0.0, color=DOPPLER_LINE_COLOR, lw=1.0, linestyle=":", visible=False
        )
        self.integration_ax.set_title("积分谱", loc="left",color=theme.TEXT)
        self.integration_ax.set_xlabel("频率 (MHz)")
        self.integration_ax.set_ylabel(f"平均功率 ({getattr(self.integration, 'power_unit', 'dBFS-bin')})")
        figure.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.10)
        self.integration_cursor_line = self.integration_ax.axvline(
            0.0, color=theme.CURSOR, linewidth=0.9, linestyle="--", visible=False
        )
        (self.integration_cursor_marker,) = self.integration_ax.plot(
            [], [], marker="o", markersize=5, color=theme.CURSOR, linestyle="none", visible=False
        )
        self.integration_cursor_text = theme.label_box(self.integration_ax, 0.99, 0.97, "", theme.CURSOR, ha="right")
        self.integration_canvas = FigureCanvasTkAgg(figure, master=window)
        theme.fix_canvas_dpi(self.integration_canvas)
        self.integration_canvas.get_tk_widget().configure(background=theme.PLOT_FIG, highlightthickness=0)
        self.integration_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad)
        self.integration_canvas.mpl_connect("motion_notify_event", self._on_integration_mouse_motion)
        self.integration_canvas.mpl_connect("axes_leave_event", self._on_integration_axes_leave)
        self.integration_canvas.mpl_connect("button_press_event", self._on_integration_button_press)
        self.integration_canvas.mpl_connect("button_release_event", self._on_integration_button_release)
        self.integration_blit = BlitManager(
            self.integration_canvas,
            {
                self.integration_ax: (
                    self.integration_line,
                    self.integration_baseline_line,
                    self.integration_residual_line,
                    self.doppler_line,
                    self.integration_cursor_line,
                    self.integration_cursor_marker,
                    self.integration_cursor_text,
                ),
            },
        )
        self.integration_canvas.draw_idle()
        # Opening the panel starts a live integration immediately.  The status
        # text distinguishes waiting for the receiver from waiting for its first
        # FFT frame, so a blank plot is not mistaken for a dead button.
        self.start_integration()

    def start_integration(self) -> None:
        try:
            self._configure_integration_backend()
            self._sync_rfi_settings()
            duration = (self.integration.duration_seconds if isinstance(self.integration,IFAverageIntegrator)
                        or self.integration.manual_stop
                        else parse_integration_minutes(self.integration_duration_var.get()))
        except (ValueError, TypeError):
            if self.integration_method_var.get() == 'IF Average' and hasattr(self,'if_intermediate_entry'):
                self.if_intermediate_entry.configure(state=tk.NORMAL)
                self.if_dynamic_entry.configure(state=tk.NORMAL)
            messagebox.showerror('积分参数错误','检查分钟数和平均次数；动态平均缓存最多 128 MiB。',parent=self)
            return
        self._reset_integration_run(duration, 'new_integration')
        if self.integration.manual_stop:
            self.integration_status_var.set(_manual_average_status(self.integration,self.running))
        elif isinstance(self.integration,IFAverageIntegrator):
            self.integration_status_var.set(
                f'IF Average · 等待 FFT · Intermediate {self.integration.intermediate_frames}'
                f' × Dynamic {self.integration.dynamic_groups} 组'
                f' = {self.integration.intermediate_frames*self.integration.dynamic_groups} FFT')
        else:
            self.integration_status_var.set(integration_start_status(self.running, duration / 60.0))
        if hasattr(self, "integration_pause_button"):
            self.integration_pause_button.configure(state=tk.DISABLED, text="暂停")
            continuous = isinstance(self.integration,IFAverageIntegrator)
            self.integration_duration_entry.configure(state=tk.DISABLED if continuous or self.integration.manual_stop else tk.NORMAL)
            for entry in (self.if_intermediate_entry,self.if_dynamic_entry):
                entry.configure(state=tk.NORMAL if continuous else tk.DISABLED)
        if hasattr(self,'integration_stop_button'):
            self.integration_stop_button.configure(state=tk.NORMAL if self.integration.manual_stop else tk.DISABLED)
        self.save_slot_settings()
        self._update_integration_plot()

    def toggle_integration_pause(self) -> None:
        if self.integration.toggle_pause():
            if self.integration.manual_stop:
                self.integration_status_var.set(_manual_average_status(self.integration,getattr(self,'running',False)))
                return
            state = "已暂停" if self.integration.paused else "运行中"
            self.integration_status_var.set(
                f"非相干积分：{self.integration.elapsed_seconds / 60.0:.2f} / "
                f"{self.integration.duration_seconds / 60.0:g} 分钟（{state}）"
            )

    def stop_integration(self) -> None:
        if not self.integration.manual_stop:return
        self._freeze_integration_run('manual_stop')
        self.integration_status_var.set(_manual_average_status(self.integration,self.running))
        if hasattr(self,'integration_pause_button'):
            self.integration_pause_button.configure(state=tk.DISABLED,text='暂停')
        if hasattr(self,'integration_stop_button'):
            self.integration_stop_button.configure(state=tk.DISABLED)
        self._update_integration_plot()

    def _background_config(self) -> dict[str, float | int | bool]:
        saved = getattr(self, '_stopped_analysis_config', None)
        if not getattr(self, 'running', False) and saved is not None:
            return dict(saved)
        # Same parser as start/apply gain.  Text that does not parse (the
        # user is mid-edit) counts as a different configuration rather than
        # raising from every Tk tick.
        try:
            gain = self._gain_value()
        except (TypeError, ValueError):
            gain = None
        receiver = getattr(self,'receiver',None) if getattr(self,'running',False) else None
        def applied(name, default):
            return getattr(receiver,name,default) if receiver is not None else default
        try:
            bandwidth = mhz_text_to_hz(self.bw_var.get())
        except (TypeError,ValueError):
            bandwidth = None
        bandwidth = applied('bandwidth_hz',getattr(self,'_applied_bandwidth_hz',bandwidth) if receiver is not None else bandwidth)
        try:
            lna_state = int(self.lna_var.get())
        except (TypeError,ValueError):
            lna_state = None
        config = {
            'reference_contract_version':2,
            "center_frequency_hz": round(float(self.center_hz), 3),
            "sample_rate_hz": round(float(self.sample_rate_hz), 3),
            "nfft": int(self.analysis_nfft),
            "bandwidth_hz": None if bandwidth is None else round(bandwidth,3),
            "agc": bool(applied('agc',self.agc_var.get())),
            'rtl_agc': bool(applied('rtl_agc',self.rtl_agc_var.get())),
            "gain_reduction_db": applied('gain_reduction_applied',applied('gain_db',gain)),
            "lna_state": applied('lna_state',lna_state),
            "ppm": round(float(applied('ppm',self._ppm_value())), 1),
            "rfi_excision": bool(self.rfi_excise_enabled),
            "rfi_threshold_db": round(float(self.rfi_excise_threshold_db), 3) if self.rfi_excise_enabled else 0.,
            'rfi_window_bins':int(self.rfi_excise_window_bins) if self.rfi_excise_enabled else 0,
            'source_mode':self.source_mode_var.get(),
            'remote_host':getattr(self,'remote_host',None) or '',
            'remote_port':int(getattr(self,'remote_port',0) or 0),
            'device_serial':str(getattr(self.receiver,'serial','') or getattr(self,'_last_device_serial','')),
            'agc_setpoint':str(applied('agc_setpoint',self.agc_setpoint_var.get())),
            'power_unit':'dBFS/Hz',
            'spectrum_backend':'rtl_python_hann_psd_v2',
            'fft_window':'hann',
            'averaging_mode':('rms_amplitude' if isinstance(getattr(self,'integration',None),IFAverageIntegrator) else 'power'),
            'intermediate_frames':getattr(getattr(self,'integration',None),'intermediate_frames',1),
            'dynamic_groups':getattr(getattr(self,'integration',None),'dynamic_groups',1),
        }
        if self.source_mode_var.get() not in (SOURCE_MODE_AD9361, SOURCE_MODE_RSA):
            config['fft_dc_removal'] = 'complex_frame_mean'
        if self.source_mode_var.get() == SOURCE_MODE_RSP1:
            config['rtl_agc'] = False
        if self._integration_uses_native_power():
            config.update(power_unit='dBFS/Hz', spectrum_backend='rsp1_cpp_hann_psd_v1')
        if self.source_mode_var.get() == SOURCE_MODE_AD9361:
            config.update(spectrum_backend='ad9361_udp_hann_psd_v1',adc_bits=12,
                          block_samples=8192,capture_mode='discontinuous_blocks',
                          configuration_authority=getattr(receiver,'configuration_authority','user_declared_not_read_back'),
                          rx_gain_db=config['gain_reduction_db'],gain_reduction_db=None,
                          rtl_agc=False,ppm=0.,lna_state=0,agc_setpoint='unused')
            if getattr(receiver,'protocol','HIS1')=='HIS2':
                config.update(spectrum_backend='ad9361_his2_hann_psd_v1',
                    transport_protocol='HIS2',board_endpoint=list(receiver.endpoint),
                    radio_metadata=dict(receiver.radio_metadata) if receiver.radio_metadata else None)
        if self.source_mode_var.get()==SOURCE_MODE_RSA:
            config.update(power_unit='relative_API_IQ_unit_squared_per_Hz',
                spectrum_backend='rsa_api_iqblk_float32_hann_psd_v1',gain_reduction_db=None,
                reference_level_dbm=applied('reference_dbm',gain),
                sample_format='float32',iq_normalization_scale=1.,
                capture_mode='independent_records',absolute_rf_power_calibrated=False,
                agc=False,rtl_agc=False,ppm=0.,lna_state=None,agc_setpoint='unused')
        return config

    def _background_config_matches(self) -> bool:
        current = self._background_config()
        stored = dict(self.background.config or {})
        # Older files lack source identity and the scientific PSD definition;
        # never silently reuse them across this processing-version boundary.
        return stored == current

    def add_background_protection(self) -> None:
        try:
            low = float(self.background_protection_low_var.get())
            high = float(self.background_protection_high_var.get())
            if not np.isfinite(low) or not np.isfinite(high):
                raise ValueError
            low, high = sorted((low, high))
            if high <= low:
                raise ValueError
        except (TypeError, ValueError):
            messagebox.showerror("保护频段", "请输入有效的起止频率（MHz），且终点必须大于起点。")
            return
        self.background_protected_ranges.append((low, high))
        self.background_status_var.set(
            f"背景保护频段：{', '.join(f'{a:g}-{b:g} MHz' for a, b in self.background_protected_ranges)}"
        )

    def clear_background_protection(self) -> None:
        self.background_protected_ranges.clear()
        self.background_protection_low_var.set("")
        self.background_protection_high_var.set("")
        self._update_background_status()

    def _update_background_status(self) -> None:
        if self.background.capturing:
            self.background_status_var.set(
                f"背景参考：采集中 {self.background.elapsed_seconds / 60.0:.2f} / "
                f"{self.background.duration_seconds / 60.0:g} 分钟（{self.background.frame_count} 帧）"
            )
        elif self.background.reference_linear() is None:
            self.background_status_var.set(
                "背景参考：采集不足一组，请增加时长或减少 Intermediate。"
                if self.background.frame_count else "背景参考：未采集")
        elif not self._background_config_matches():
            self.background_apply_var.set(False)
            self.background_status_var.set("背景参考：配置已变化，已失效")
        elif self.background.finished:
            state = "已应用" if self.background_apply_var.get() else "已完成"
            self.background_status_var.set(
                f"背景参考：{state}（{self.background.frame_count} 帧，低于背景点 {self.background_below_count}）"
            )

    def start_background_capture(self) -> None:
        self._sync_rfi_settings()
        try:
            duration = parse_integration_minutes(self.background_duration_var.get())
            config = self._background_config()
            previous_duration = self.background.duration_seconds
            self.background.duration_seconds = duration
            try:
                self.background.start(config, self.background_protected_ranges)
            except (ValueError, TypeError, MemoryError):
                self.background.duration_seconds = previous_duration
                raise
        except (ValueError, TypeError, MemoryError) as exc:
            messagebox.showerror("背景参数错误", f"背景时长或接收配置无效：{exc}")
            return
        self.background_file = None   # only a valid new capture replaces a file
        with self.analysis_lock:
            self.integration_pending.clear()
        self.background_apply_var.set(False)
        self.background_status_var.set(
            f"背景参考：等待 FFT 数据（0.0 / {duration / 60.0:g} 分钟）"
        )
        if self.background_capture_button is not None:
            self.background_capture_button.configure(state=tk.DISABLED, text="采集中")

    def stop_background_capture(self) -> None:
        self.background.stop()
        if self.background_capture_button is not None:
            self.background_capture_button.configure(state=tk.NORMAL, text="采集背景")
        self._update_background_status()
        self._update_integration_plot()

    def clear_background(self) -> None:
        self.background.reset()
        self.background_file = None
        self.background_apply_var.set(False)
        self.background_below_count = 0
        if self.background_capture_button is not None:
            self.background_capture_button.configure(state=tk.NORMAL, text="采集背景")
        self._update_background_status()
        self._update_integration_plot()

    def save_background(self) -> None:
        try:
            payload = self.background.to_json()
        except ValueError as exc:
            messagebox.showwarning("保存背景", str(exc))
            return
        out_dir = application_directory() / "backgrounds"
        out_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"background_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path = filedialog.asksaveasfilename(
            title="保存背景参考", initialdir=str(out_dir), initialfile=default_name,
            defaultextension=".json", filetypes=(("JSON", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.background_status_var.set(f"背景参考：已保存 {path}")
        except OSError as exc:
            messagebox.showerror("保存背景失败", str(exc))

    def open_radiometer_window(self) -> None:
        if self.radiometer_window is not None and self.radiometer_window.winfo_exists():
            self.radiometer_window.deiconify()
            self.radiometer_window.lift()
            return
        window = tk.Toplevel(self)
        window.title("总功率辐射计")
        theme.style_window(window)
        window.geometry(f"{theme.px(860)}x{theme.px(480)}")
        pad = theme.px(8)
        bar = ttk.Frame(window, padding=(pad, pad, pad, theme.px(6)))
        bar.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(bar, text="频段 MHz", style="Muted.TLabel").pack(side=tk.LEFT)
        r_start = ttk.Entry(bar, textvariable=self.radiometer_start_var, width=10)
        r_start.pack(side=tk.LEFT, padx=(4, 4))
        ttk.Label(bar, text="–").pack(side=tk.LEFT)
        r_stop = ttk.Entry(bar, textvariable=self.radiometer_stop_var, width=10)
        r_stop.pack(side=tk.LEFT, padx=(4, 8))
        self.radiometer_record_btn = ttk.Button(
            bar, text="开始记录", style="Accent.TButton", command=self.toggle_radiometer_record
        )
        self.radiometer_record_btn.pack(side=tk.LEFT)
        self.radiometer_segment_btn = ttk.Button(
            bar, text="当前段：ON", style="Small.TButton", command=self.toggle_radiometer_segment
        )
        self.radiometer_segment_btn.pack(side=tk.LEFT, padx=(theme.px(4), 0))
        ttk.Button(bar, text="清除", style="Small.TButton", command=self.clear_radiometer).pack(
            side=tk.LEFT, padx=(theme.px(4), 0)
        )
        ttk.Label(bar, textvariable=self.radiometer_value_var, style="MetricValue.TLabel").pack(
            side=tk.LEFT, padx=(theme.px(10), 0)
        )
        r_start.bind("<Return>", lambda _event: self._radiometer_band_changed())
        r_stop.bind("<Return>", lambda _event: self._radiometer_band_changed())

        figure = Figure(figsize=(7.6, 4.2), dpi=theme.figure_dpi())
        theme.style_figure(figure)
        self.radiometer_ax = figure.add_subplot(1, 1, 1)
        theme.style_axes(self.radiometer_ax)
        self.radiometer_ax.set_xlabel("记录时长 (分钟)")
        self.radiometer_ax.set_ylabel(f"频段平均功率 ({getattr(self.integration, 'power_unit', 'dBFS-bin')})")
        (self.radiometer_line,) = self.radiometer_ax.plot([], [], lw=1.0, color=theme.INTEGRATION)
        self.radiometer_canvas = FigureCanvasTkAgg(figure, master=window)
        theme.fix_canvas_dpi(self.radiometer_canvas)
        self.radiometer_canvas.get_tk_widget().configure(background=theme.PLOT_FIG, highlightthickness=0)
        self.radiometer_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad, pady=(0, pad))
        self.radiometer_window = window
        self._radiometer_limits = {}
        self._radiometer_plot()
        self.after(250, self._radiometer_tick)

    def _radiometer_band(self) -> tuple[float, float] | None:
        try:
            f1 = mhz_text_to_hz(self.radiometer_start_var.get()) / 1e6
            f2 = mhz_text_to_hz(self.radiometer_stop_var.get()) / 1e6
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(f1) and np.isfinite(f2)) or f2 <= f1:
            return None
        return f1, f2

    def _radiometer_band_changed(self) -> None:
        band = self._radiometer_band()
        if band is not None and self.radiometer.recording:
            # Live band change keeps the recording and re-resolves the bins.
            self.radiometer.set_band(*band)

    def toggle_radiometer_record(self) -> None:
        if self.radiometer.recording:
            self.radiometer.stop()
            self.radiometer_record_btn.configure(text="开始记录")
            return
        band = self._radiometer_band()
        if band is None:
            messagebox.showerror("总功率辐射计", "请输入有效的起始/终止频率（MHz），终点需大于起点。")
            return
        self.radiometer.start(*band)
        self.radiometer_record_btn.configure(text="停止记录")
        self.radiometer_segment_btn.configure(text="当前段：ON")
        self._radiometer_limits = {}
        self._radiometer_plot()

    def toggle_radiometer_segment(self) -> None:
        """Switch the ongoing radiometer span between ON and OFF."""
        label = "off" if self.radiometer.segment_label == "on" else "on"
        self.radiometer.set_segment(label)
        self.radiometer_segment_btn.configure(
            text=f"当前段：{label.upper()}"
        )

    def clear_radiometer(self) -> None:
        self.radiometer.reset()
        self._radiometer_limits = {}
        self._radiometer_plot()

    def _radiometer_tick(self) -> None:
        window = self.radiometer_window
        if window is None or not window.winfo_exists():
            self.radiometer_window = None
            return
        now = time.perf_counter()
        if now - self._radiometer_plot_time >= 0.5:
            self._radiometer_plot_time = now
            self._radiometer_plot()
        self.after(250, self._radiometer_tick)

    def _radiometer_plot(self) -> None:
        if self.radiometer_line is None or self.radiometer_ax is None or self.radiometer_canvas is None:
            return
        t, db = self.radiometer.series()
        self.radiometer_line.set_data(t / 60.0, db)
        band = self.radiometer.band_mhz
        latest = self.radiometer.latest_db()
        if latest is not None and band:
            self.radiometer_value_var.set(
                f"当前 {latest:.2f} dB（{band[1] - band[0]:.3f} MHz，{self.radiometer.frame_count} 帧）"
            )
        elif self.radiometer.recording:
            self.radiometer_value_var.set("记录中，等待频段内数据…")
        else:
            self.radiometer_value_var.set("未在记录")
        if t.size:
            x_limits = (0.0, max(float(t[-1]) / 60.0, 0.5))
            data_range = (float(np.min(db)), float(np.max(db)))
        else:
            x_limits = (0.0, 1.0)
            data_range = (-80.0, -60.0)
        stats = self.radiometer.on_off_stats()
        if stats is not None:
            on_mean, off_mean, diff = stats
            self.radiometer_value_var.set(
                f"ON {on_mean:.2f} dB  OFF {off_mean:.2f} dB  差值 {diff:+.2f} dB"
            )
        self._set_integration_limits(self.radiometer_ax, x_limits, data_range)
        self.radiometer_canvas.draw_idle()

    def _integration_export_payload(self) -> dict:
        """Compose the exportable snapshot of the current integration.

        A radiometer-only session (no accumulated spectrum) is also
        exportable; the spectrum fields are simply omitted then.
        """
        frequency = self.integration_frequency_mhz
        average_linear = self.integration.average_linear()
        has_spectrum = (
            frequency is not None and average_linear is not None
            and self.integration.frame_count > 0
        )
        if not has_spectrum and not self.radiometer.frame_count:
            raise ValueError("尚无积分数据")
        created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        payload: dict = {
            "format_version": 1,
            "capture_id": f"cap_{time.strftime('%Y%m%d_%H%M%S')}",
            "created_at": created,
            "power_unit": getattr(self.integration, 'power_unit', 'dBFS-bin'),
            "integration_backend": ('F:/RSP1 C++ IncoherentIntegrator'
                                    if self._integration_uses_native_power()
                                    else 'python_noncoherent'),
        }
        if isinstance(self.integration,IFAverageIntegrator):
            payload['averaging'] = self.integration.averaging_metadata()
            payload['display_controls'] = dict(gain=self._integration_display_controls()[0],
                                              level_db=self._integration_display_controls()[1],
                                              display_only=True)
        elif self.integration.manual_stop:
            payload['averaging'] = dict(mode='cumulative_average',domain='linear_power',
                stopping='manual',retention='all_accepted_frames',
                finished=bool(self.integration.finished),fixed_memory=True)
        if has_spectrum:
            receiver_config = self._background_config()
            frequency = np.asarray(frequency, dtype=np.float64)
            average_linear = np.asarray(average_linear, dtype=np.float64)
            if frequency.size != average_linear.size:
                raise ValueError("积分频率轴与功率长度不一致")
            with np.errstate(divide="ignore", invalid="ignore"):
                average_db = (10.0 * np.log10(average_linear)).astype(np.float64)
            payload.update({
                "frequency_mhz": frequency.tolist(),
                "average_power_linear": average_linear.tolist(),
                "average_db": average_db.tolist(),
                "frame_count": int(self.integration.frame_count),
                "elapsed_seconds": float(self.integration.elapsed_seconds),
                "duration_seconds": None if self.integration.manual_stop else float(self.integration.duration_seconds),
                "paused": bool(self.integration.paused),
                "finished": bool(self.integration.finished),
                "nfft": receiver_config['nfft'],
                "center_frequency_hz": receiver_config['center_frequency_hz'],
                "sample_rate_hz": receiver_config['sample_rate_hz'],
                "receiver_config": receiver_config,
            })
            expected_line, hp_source = self._hydrogen_protection_target()
            protected_ranges = self._baseline_protected_ranges()
            prot_warning = self._baseline_protection_warning(protected_ranges, frequency)
            payload["baseline_processing"] = {
                "method": self._integration_baseline_method(),
                "polynomial_degree": self._integration_degree(),
                "protected_ranges_mhz": [list(item) for item in protected_ranges],
                "auto_hydrogen_protection": bool(
                    getattr(self, "hydrogen_protection_var", None).get()
                    if getattr(self, "hydrogen_protection_var", None) is not None
                    else False
                ),
                "hydrogen_protection_source": hp_source,
                "expected_line_mhz": expected_line,
                "hydrogen_half_width_mhz": self._hydrogen_protection_width_mhz(),
                "protection_warning": prot_warning,
                "raw_average_unchanged": True,
            }
            weff = (
                self.integration.channel_exposure_fraction()
                if hasattr(self.integration, "channel_exposure_fraction")
                else None
            )
            f_min, f_max = float(np.min(frequency)), float(np.max(frequency))
            in_band_windows = [
                rng for rng in protected_ranges if rng[1] > f_min and rng[0] < f_max
            ]
            if in_band_windows:
                metrics = measure_spectral_line_window(
                    frequency,
                    average_linear,
                    in_band_windows[0],
                    n_frames=_line_metric_frame_count(self.integration),
                    channel_exposure_fraction=weff,
                    unprotected_baseline=(prot_warning is not None),
                )
                if metrics is not None:
                    payload["line_window_metrics"] = metrics
            if self.background_apply_var.get() and self._background_config_matches():
                ratio = parse_background_ratio(self.background_ratio_var.get())
                corrected = self.background.corrected_db(frequency, average_linear, ratio)
                if corrected is not None:
                    payload["corrected_db"] = np.asarray(corrected[0], dtype=np.float64).tolist()
                    payload["background_ratio"] = ratio
                    # Embed the actual background used: the corrected curve is
                    # a ratio against it and cannot be re-analysed without it.
                    payload["background_file"] = self.background_file or ""
                    payload['background_reference_method'] = self.background.reference_method
                    payload['background_frame_count'] = self.background.frame_count
                    payload['background_elapsed_seconds'] = self.background.elapsed_seconds
                    payload["background_power_linear"] = np.asarray(
                        self.background.reference_linear(), dtype=np.float64).tolist()
                    payload["background_frequency_mhz"] = np.asarray(
                        self.background.frequency_mhz, dtype=np.float64).tolist()
        pointing = self._pointing_snapshot()
        if pointing is not None:
            payload["pointing"] = pointing
        if self.radiometer.frame_count:
            t, db = self.radiometer.series()
            radiometry = {
                "band_mhz": [float(band) for band in self.radiometer.band_mhz]
                if self.radiometer.band_mhz else [],
                "elapsed_s": t.tolist(),
                "power_db": db.tolist(),
                "frame_count": int(self.radiometer.frame_count),
                "segments": [
                    {"start_s": float(seg["start"]), "end_s": float(seg["end"]),
                     "label": seg["label"]}
                    for seg in self.radiometer.segments
                ],
            }
            stats = self.radiometer.on_off_stats()
            if stats is not None:
                radiometry["on_mean_db"], radiometry["off_mean_db"], \
                    radiometry["on_off_difference_db"] = (round(v, 3) for v in stats)
            payload["radiometry"] = radiometry
        # Explicit either way: average_power_linear is POST-excision when
        # enabled — downstream analysis must know without guessing.
        rfi_warning = (
            rfi_threshold_warning(self.rfi_excise_threshold_db)
            if self.rfi_excise_enabled
            else None
        )
        rfi_payload: dict = {
            "enabled": bool(self.rfi_excise_enabled),
            "mode": (
                "exposure_weighted_mask"
                if type(self.integration) is NoncoherentIntegrator
                else "flag_and_replace_fallback"
            ),
            "threshold_db": round(float(self.rfi_excise_threshold_db), 3),
            "window_bins": int(self.rfi_excise_window_bins),
            "safe_single_frame_min_db": RFI_MIN_SAFE_SINGLE_FRAME_THRESHOLD_DB,
            "warning": rfi_warning,
        }
        if has_spectrum and hasattr(self.integration, "exposure_ledger_summary"):
            target_win = in_band_windows[0] if in_band_windows else None
            ledger = self.integration.exposure_ledger_summary(frequency, target_win)
            if ledger is not None:
                rfi_payload["exposure_ledger"] = ledger
            if (
                weff is not None
                and (self.rfi_excise_enabled or getattr(self.integration, "masked_bin_events", 0) > 0)
            ):
                rfi_payload["channel_exposure_fraction"] = weff.tolist()
        payload["rfi_excision"] = rfi_payload
        diagnostics = self._source_diagnostics_snapshot() if hasattr(self,'_source_diagnostics_snapshot') else None
        if diagnostics is not None:
            payload['source_diagnostics'] = diagnostics
        # Link the running raw-IQ recording, if any, into this capture.
        if getattr(self, "save_path", None) is not None:
            payload["iq_file"] = Path(self.save_path).name
            payload["iq_samples"] = int(self.save_samples) if self.save_samples is not None else 0
        return payload

    def _pointing_snapshot(self) -> dict | None:
        """Antenna pointing metadata from the star/PTZ window, or None.

        For a single-dish drift-scan or tracked observation the pointing is
        the most important analysis metadata, so the export records where
        the antenna was (Az/El) and what sky coordinates that is (RA/Dec
        plus LST), without ever letting PTZ trouble break the export.
        """
        try:
            import star_ptz_window
            import astro_math as am

            instance = getattr(star_ptz_window, "_instance", None)
            chart = getattr(instance, "chart", None) if instance is not None else None
            azel = getattr(chart, "antenna_azel", None) if chart is not None else None
            if azel is None:
                return None
            lat, lon = instance._site_lat(), instance._site_lon()
            jd = am.julian_day(datetime.now(timezone.utc))
            lst = am.lst_deg(jd, lon)
            ra, dec = am.alt_az_to_ra_dec(float(azel[0]), float(azel[1]), lat, lst)
            selection = getattr(chart, "selection", None)
            f_hz, v_lsr, l_gal, b_gal = am.local_hydrogen_line(ra, dec, jd)
            return {
                "az_deg": round(float(azel[0]), 3),
                "el_deg": round(float(azel[1]), 3),
                "ra_deg": round(float(ra), 4),
                "dec_deg": round(float(dec), 4),
                "lst_deg": round(float(lst), 4),
                "gal_l_deg": round(float(l_gal), 3),
                "gal_b_deg": round(float(b_gal), 3),
                "v_lsr_kms": round(float(v_lsr), 2),
                "expected_line_mhz": round(f_hz / 1e6, 6),
                "site_lat_deg": round(float(lat), 5),
                "site_lon_deg": round(float(lon), 5),
                "target": (selection or {}).get("name"),
            }
        except Exception:
            return None

    def export_integration(self) -> None:
        try:
            payload = self._integration_export_payload()
        except ValueError as exc:
            messagebox.showwarning("导出积分", str(exc))
            return
        out_dir = application_directory() / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        center_mhz = self.center_hz / 1e6
        default_name = f"integration_{center_mhz:.4f}MHz_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path = filedialog.asksaveasfilename(
            title="导出积分结果", initialdir=str(out_dir), initialfile=default_name,
            defaultextension=".json", filetypes=(("JSON", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("导出积分失败", str(exc))
            return
        self.integration_status_var.set(f"积分结果：已导出 {path}")

    def load_background(self) -> None:
        path = filedialog.askopenfilename(
            title="加载背景参考", initialdir=str(application_directory() / "backgrounds"),
            filetypes=(("JSON", "*.json"), ("All files", "*.*")),
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            self.background.load_json(payload)
            self.background_file = Path(path).name
            self.background_protected_ranges = list(self.background.protected_ranges)
            self.background_apply_var.set(self._background_config_matches())
            self._update_background_status()
            self._update_integration_plot()
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            messagebox.showerror("加载背景失败", str(exc))

    def _on_background_apply_changed(self) -> None:
        if self.background_apply_var.get() and not self._background_config_matches():
            self.background_apply_var.set(False)
            messagebox.showwarning("背景已失效", "当前中心频率、采样率、FFT 或增益配置与背景不一致，请重新采集或加载匹配背景。")
        self._update_background_status()
        self._update_integration_plot()

    def _on_integration_display_mode_changed(self, _event=None) -> None:
        self.integration_display_mode = self.integration_display_mode_var.get()
        self.integration_display_cache = None
        self._update_integration_plot()

    def _on_baseline_settings_changed(self, _event=None) -> None:
        self.integration_plot_cache = None
        self.integration_display_cache = None
        self._update_integration_plot()

    def _integration_baseline_method(self) -> str:
        variable = getattr(self, "integration_baseline_method_var", None)
        method = normalize_baseline_method(variable.get() if variable is not None else "arPLS")
        if variable is not None:
            variable.set(method)
        return method

    def _hydrogen_protection_width_mhz(self) -> float:
        try:
            value = float(self.hydrogen_protection_width_var.get())
        except (TypeError, ValueError):
            return 0.75
        if not np.isfinite(value) or value <= 0.0:
            return 0.75
        return max(0.01, min(value, 5.0))

    def _active_frequency_span_mhz(self, frequency_mhz: np.ndarray | None = None) -> tuple[float, float] | None:
        freq = frequency_mhz if frequency_mhz is not None else getattr(self, "integration_frequency_mhz", None)
        if freq is not None:
            arr = np.asarray(freq, dtype=np.float64)
            if arr.ndim == 1 and arr.size >= 2 and np.all(np.isfinite(arr[[0, -1]])):
                return (float(min(arr[0], arr[-1])), float(max(arr[0], arr[-1])))
        center = getattr(self, "center_hz", None)
        rate = getattr(self, "sample_rate_hz", None)
        if center is not None and rate is not None and np.isfinite(center) and np.isfinite(rate) and rate > 0.0:
            half = 0.5 * float(rate)
            return ((float(center) - half) / 1.0e6, (float(center) + half) / 1.0e6)
        return None

    def _hydrogen_protection_target(
        self, frequency_mhz: np.ndarray | None = None
    ) -> tuple[float | None, str]:
        """Return (target_mhz, source) for automatic 21 cm H I protection.

        Uses antenna-pointing Doppler frequency when the Star/PTZ window is
        active; otherwise falls back to the 1420.405752 MHz rest frequency
        whenever the active passband spans the 21 cm band so baseline fitting
        never silently loses protection.
        """
        var = getattr(self, "hydrogen_protection_var", None)
        if var is None or not var.get():
            return None, "disabled"
        expected = self._expected_line_mhz()
        if expected is not None and np.isfinite(expected):
            return float(expected), "pointing_doppler"
        span = self._active_frequency_span_mhz(frequency_mhz)
        if span is not None and span[0] <= HI_REST_FREQ_MHZ <= span[1]:
            return HI_REST_FREQ_MHZ, "rest_frequency_fallback"
        return None, "out_of_band"

    def _baseline_protected_ranges(self) -> tuple[tuple[float, float], ...]:
        ranges = list(self.background_protected_ranges)
        target, _source = self._hydrogen_protection_target()
        if target is not None and np.isfinite(target):
            width = self._hydrogen_protection_width_mhz()
            ranges.append((target - width, target + width))
        return merge_frequency_ranges(ranges)

    def _baseline_protection_warning(
        self,
        protected_ranges: tuple[tuple[float, float], ...],
        frequency_mhz: np.ndarray | None = None,
    ) -> str | None:
        """Warn when the active spectrum spans 21 cm H I with no line protection."""
        span = self._active_frequency_span_mhz(frequency_mhz)
        if span is None or not (span[0] <= HI_REST_FREQ_MHZ <= span[1]):
            return None
        target = self._expected_line_mhz()
        check_freq = float(target) if (target is not None and np.isfinite(target)) else HI_REST_FREQ_MHZ
        for lo, hi in protected_ranges:
            if lo <= check_freq <= hi:
                return None
        return "警告：当前波段含 21 cm 氢线但未设保护频段，基线拟合可能吸收谱线"

    def _integration_degree(self) -> int:
        degree = normalize_baseline_degree(self.integration_degree_var.get())
        self.integration_degree_var.set(str(degree))
        return degree

    def _floor_window_bins(self) -> int:
        """Parse the rolling-floor window in spectrum bins; 0 disables it."""
        try:
            value = int(float(self.floor_window_var.get()))
        except (TypeError, ValueError):
            return 0
        if value <= 0:
            return 0
        return max(32, min(value, 1_048_576))

    def _apply_display_flatten(self, display_y: np.ndarray, total_bins: int) -> np.ndarray:
        """Subtract a rolling noise floor from the plotted copy of the curve.

        Works on the display-resolution copy only; the raw and accumulated
        data never change.  Baseline and residual modes already flatten via
        their polynomial fit, and 背景参考 is shown as captured, so those
        modes pass through untouched.
        """
        if not self.floor_flatten_var.get():
            return display_y
        if self.integration_display_mode in ("基线", "积分残差谱", "背景参考"):
            return display_y
        window_bins = self._floor_window_bins()
        if window_bins <= 0 or total_bins <= 0 or display_y.size < 16:
            return display_y
        window_columns = int(round(window_bins * display_y.size / max(total_bins, 1)))
        floor = rolling_floor_db(display_y, window_columns)
        if floor is None:
            return display_y
        return display_y - floor

    def _apply_display_blank(self, display_x: np.ndarray, display_y: np.ndarray | None) -> np.ndarray | None:
        """Hole out plotted points inside the protected frequency ranges."""
        if display_y is None:
            return None
        if not self.display_blank_var.get() or not self.background_protected_ranges:
            return display_y
        return blank_range_values(display_x, display_y, self.background_protected_ranges)

    def _rfi_threshold_db(self) -> float:
        """Parse the RFI excision threshold in dB above the median floor; 0 disables it."""
        try:
            value = float(self.rfi_threshold_var.get())
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(value) or value <= 0.0:
            return 0.0
        return max(1.0, min(value, 60.0))

    def _sync_rfi_settings(self) -> None:
        """Mirror the RFI excision Tk vars into worker-readable attributes."""
        threshold = self._rfi_threshold_db()
        window = self._floor_window_bins()
        self.rfi_excise_threshold_db = threshold if threshold > 0.0 else RFI_DEFAULT_THRESHOLD_DB
        self.rfi_excise_window_bins = window if window > 0 else 16384
        self.rfi_excise_enabled = bool(self.rfi_excise_var.get()) and window > 0
        warn_var = getattr(self, "rfi_warning_var", None)
        if warn_var is not None:
            warning = (
                rfi_threshold_warning(self.rfi_excise_threshold_db)
                if self.rfi_excise_enabled
                else None
            )
            warn_var.set(warning or "")

    def _on_rfi_settings_changed(self) -> None:
        before = ((True,self.rfi_excise_threshold_db,self.rfi_excise_window_bins)
                  if self.rfi_excise_enabled else (False,))
        window = self._floor_window_bins()
        enabled = bool(self.rfi_excise_var.get()) and window > 0
        after = (True,self._rfi_threshold_db() or RFI_DEFAULT_THRESHOLD_DB,window) if enabled else (False,)
        changed = before != after
        streaming = bool(getattr(self, 'running',False) and getattr(self,'receiver',None) is not None)
        if changed and streaming:
            self._stop_analysis_worker()
        self._sync_rfi_settings()
        if changed:
            self._reset_analysis_stream()
        if changed and streaming:
            self._start_analysis_worker()
        # Excision is part of the capture configuration: a toggle mid-run
        # invalidates a captured background exactly like a gain change.
        self._update_background_status()
        self._update_integration_plot()

    def _integration_plot_visible(self) -> bool:
        """Return True when the integration window exists and is on screen.

        A minimized (iconified) Toplevel is unmapped, so ``winfo_viewable``
        returns False; the stale timestamp then makes the next mapped tick
        redraw immediately.
        """
        window = self.integration_window
        if window is None:
            return False
        try:
            return bool(window.winfo_exists()) and bool(window.winfo_viewable())
        except tk.TclError:
            return False

    def _update_integration(self) -> None:
        # Opening the panel resets the accumulator, so frames that arrive
        # before it was ever opened would be discarded anyway.  Skipping
        # them saves a 65536-bin power conversion per FFT frame on the Tk
        # thread.  Once opened, integration keeps running while hidden.
        observer=getattr(self,'beam_observer',None)
        if self.integration_window is None and not self.background.capturing \
                and not self.radiometer.recording and observer is None:
            with self.analysis_lock:
                count = len(self.integration_pending)
                self.integration_pending.clear()
            _mark_integration_consumed(self, count)
            return
        with self.analysis_lock:
            batch_size = min(INTEGRATION_QUEUE_LIMIT, len(self.integration_pending))
        fs_hz = max(float(self.sample_rate_hz), 1.0)
        batch_started = time.perf_counter()
        drained = 0
        for index in range(batch_size):
            if index and time.perf_counter()-batch_started > .012:
                break
            with self.analysis_lock:
                if not self.integration_pending:
                    break
                frame = self.integration_pending.popleft()
            drained += 1
            freq_mhz, power_db, _nfft, frame_samples = frame
            rfi_valid_mask = getattr(frame, "rfi_valid_mask", None)
            raw_power_db = getattr(frame, "raw_power_db", None)
            # True effective exposure: actual samples per FFT frame over the
            # sample rate — not the nominal FFT timer period, which skips
            # samples in some parameter combinations.
            frame_seconds = float(frame_samples) / fs_hz
            if observer is not None:
                observer(frame,frame_seconds)
            if self.radiometer.recording:
                # Sampling is independent of integration/background state.
                self.radiometer.add(freq_mhz, power_db, frame_seconds)
            freq_mhz = np.asarray(freq_mhz, dtype=np.float64)
            power_db = np.asarray(power_db, dtype=np.float32)
            masked_power_db = (
                np.asarray(raw_power_db, dtype=np.float32)
                if (rfi_valid_mask is not None and raw_power_db is not None)
                else power_db
            )
            if freq_mhz.ndim != 1 or power_db.ndim != 1 or freq_mhz.size != power_db.size:
                self.integration_update_error = (
                    f"积分帧尺寸不一致（频率 {freq_mhz.shape}，功率 {power_db.shape}）"
                )
                continue
            if self.background.capturing:
                captured = self.background.add(
                    freq_mhz,
                    masked_power_db,
                    frame_seconds,
                    self._background_config(),
                    valid_mask=rfi_valid_mask,
                )
                if not captured and not self._background_config_matches():
                    self.background.stop()
                    self.background_status_var.set("背景参考：采集因配置变化失效")
                    if self.background_capture_button is not None:
                        self.background_capture_button.configure(state=tk.NORMAL, text="采集背景")
                if not self.background.capturing:
                    if self.background_capture_button is not None:
                        self.background_capture_button.configure(state=tk.NORMAL, text="采集背景")
                    self._update_background_status()
                # Background capture and target integration are mutually
                # exclusive: the receiver keeps streaming, but these frames
                # must not enter the target accumulator.
                continue
            if self.integration.paused or self.integration.finished:
                continue
            # If the user changes NFFT while integration is running, discard
            # the old accumulator.  Mixing bin counts produces Matplotlib's
            # shape-mismatch error and leaves the panel looking frozen.
            previous_frequency = getattr(self, 'integration_frequency_mhz', None)
            if previous_frequency is not None and previous_frequency.shape != power_db.shape:
                finish = getattr(self, '_finish_checkpoint_run', None)
                if finish is not None:
                    finish('fft_size_changed')
                self.integration.reset(self.integration.duration_seconds)
                self._integration_started_at = self._integration_finished_at = None
                self.integration_plot_cache = None
                self.integration_display_cache = None
            self.integration_frequency_mhz = freq_mhz
            if type(self.integration) is NoncoherentIntegrator and rfi_valid_mask is not None:
                added = self.integration.add(masked_power_db, frame_seconds, valid_mask=rfi_valid_mask)
            else:
                added = self.integration.add(power_db, frame_seconds)
            if added:
                if getattr(self, '_integration_started_at', None) is None:
                    self._integration_started_at = time.monotonic()
                    self._integration_finished_at = None
                if self.integration.finished:
                    self._integration_finished_at = time.monotonic()
            # Other consumers still need the remainder of this batch after
            # the independent display accumulator reaches its duration.
        self.integration_pending_seen += drained
        _mark_integration_consumed(self, drained)
        checkpoint = getattr(self, '_checkpoint_integration', None)
        if drained and checkpoint is not None:
            checkpoint('completed' if self.integration.finished else 'periodic')
        self._update_background_status()
        if self.integration.frame_count:
            continuous = isinstance(self.integration,IFAverageIntegrator)
            if self.integration.finished:
                state = "已完成"
            elif self.integration.paused:
                state = "已暂停"
            else:
                state = "运行中"
            if self.integration.manual_stop:
                self.integration_status_var.set(_manual_average_status(self.integration,self.running))
            elif continuous:
                mode = '已暂停' if self.integration.paused else '滚动更新'
                self.integration_status_var.set(
                    f'IF Average · {mode} · 组 {self.integration.filled_groups}/{self.integration.dynamic_groups}'
                    f' · Intermediate {self.integration.partial_frame_count}/{self.integration.intermediate_frames}'
                    f' · 有效 {self.integration.window_frame_count} FFT / {self.integration.window_seconds:.2f} s'
                    f' · 总计 {self.integration.frame_count} FFT')
            else:
                self.integration_status_var.set(
                    f"非相干积分：{self.integration.elapsed_seconds / 60.0:.2f} / "
                    f"{self.integration.duration_seconds / 60.0:g} 分钟（{state}，"
                    f"{self.integration.frame_count} 帧）"
                )
            if hasattr(self, "integration_pause_button"):
                self.integration_pause_button.configure(
                    state=tk.NORMAL if not self.integration.finished else tk.DISABLED,
                    text="继续" if self.integration.paused else "暂停",
                )
        elif getattr(self.integration,'manual_stop',False):
            self.integration_status_var.set(_manual_average_status(self.integration,getattr(self,'running',False)))
        elif self.integration_window is not None and self.integration_window.winfo_exists():
            if self.running:
                self.integration_status_var.set(
                    f"非相干积分：等待 FFT 数据（0.0 / {self.integration.duration_seconds / 60.0:g} 分钟；"
                    f"FFT {self.analysis_frames} 帧，已取 {self.integration_pending_seen} 帧）"
                )
            else:
                self.integration_status_var.set(
                    integration_start_status(
                        self.running, self.integration.duration_seconds / 60.0
                    )
                )
        if hasattr(self,'integration_stop_button'):
            self.integration_stop_button.configure(
                state=tk.NORMAL if self.integration.manual_stop and not self.integration.finished else tk.DISABLED)
        try:
            # Accumulation never depends on visibility; only the redraw does.
            # A hidden or minimized window must not tax the shared Tk thread
            # (ADR 0002 budget), so skip until it is mapped again.
            if self._integration_plot_visible() and not self._hi_line_owns_archive() and (
                time.perf_counter() - self._last_integration_plot_time >= INTEGRATION_PLOT_UPDATE_INTERVAL_S
            ):
                self._update_integration_plot()
        except Exception as exc:
            detail = traceback.format_exc()
            self.integration_update_error = f"积分绘图异常: {type(exc).__name__}: {exc}"
            try:
                log_path = application_directory() / "integration_error.log"
                log_path.write_text(detail, encoding="utf-8")
            except OSError:
                pass
            if self.integration_window is not None and self.integration_window.winfo_exists():
                self.integration_status_var.set(self.integration_update_error)

    def _update_integration_plot(self) -> None:
        if self.integration_line is None or self.integration_ax is None:
            return
        average_linear = self.integration.average_linear()
        if average_linear is None or self.integration_frequency_mhz is None:
            return
        frequency = np.asarray(self.integration_frequency_mhz, dtype=np.float64)
        average_linear = np.asarray(average_linear, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            average_db = (10.0 * np.log10(average_linear)).astype(np.float32)
        # A live NFFT change can leave one old frame in the pending deque.
        # Never pass mismatched axes to Matplotlib or the baseline fitter.
        if frequency.ndim != 1 or average_db.ndim != 1 or frequency.size != average_db.size:
            self.integration_update_error = (
                f"积分绘图等待尺寸同步（频率 {frequency.size}，功率 {average_db.size}）"
            )
            return
        corrected_db = None
        below_count = 0
        if self.background_apply_var.get() and self._background_config_matches():
            try:
                ratio = parse_background_ratio(self.background_ratio_var.get())
            except (TypeError, ValueError) as exc:
                self.background_status_var.set(f'背景参考：{exc}')
                return
            corrected = self.background.corrected_db(frequency, average_linear, ratio)
            if corrected is not None:
                corrected_db, below_count = corrected
                self.background_below_count = below_count
        analysis_db = corrected_db if corrected_db is not None else average_db
        ratio_percent = ratio * 100.0 if corrected_db is not None else None
        degree = self._integration_degree()
        baseline_method = self._integration_baseline_method()
        protected_ranges = self._baseline_protected_ranges()
        bwarn_var = getattr(self, "baseline_warning_var", None)
        if bwarn_var is not None:
            prot_warn = self._baseline_protection_warning(protected_ranges, frequency)
            bwarn_var.set(prot_warn or "")
        cache_key = (
            self.integration.frame_count,
            degree,
            baseline_method,
            protected_ranges,
            id(frequency),
            bool(corrected_db is not None),
            ratio_percent,
        )
        display_state = (
            self._integration_display_controls(),
            bool(self.floor_flatten_var.get()),
            self._floor_window_bins(),
            bool(self.display_blank_var.get()),
            tuple(self.background_protected_ranges) if self.display_blank_var.get() else (),
        )
        display_key = (cache_key, self.integration_display_mode, display_state)
        if self.integration_display_cache is not None and self.integration_display_cache[0] == display_key:
            return
        needs_baseline = self.integration_display_mode in ("基线", "积分残差谱")
        if needs_baseline:
            if self.integration_plot_cache is None or self.integration_plot_cache[0] != cache_key:
                baseline = fit_spectral_baseline(
                    frequency,
                    analysis_db,
                    baseline_method,
                    degree,
                    protected_ranges,
                )
                residual = (
                    (
                        10.0
                        * np.log10(
                            np.power(10.0, analysis_db.astype(np.float64) / 10.0)
                            / np.power(10.0, baseline.astype(np.float64) / 10.0)
                        )
                    ).astype(np.float32)
                    if baseline is not None
                    else None
                )
                self.integration_plot_cache = (cache_key, baseline, residual)
            else:
                _, baseline, residual = self.integration_plot_cache
        else:
            baseline = None
            residual = None
        display_frequency, display_average = compress_curve_for_display(
            frequency, average_db, INTEGRATION_DISPLAY_POINTS, reducer="mean"
        )
        _, display_corrected = compress_curve_for_display(
            frequency, corrected_db, INTEGRATION_DISPLAY_POINTS, reducer="mean"
        ) if corrected_db is not None else (display_frequency, None)
        _, display_background = compress_curve_for_display(
            frequency,
            10.0 * np.log10(np.maximum(np.interp(frequency, self.background.frequency_mhz, self.background.reference_linear()), np.finfo(float).tiny))
            if self.background.reference_linear() is not None and self.background.frequency_mhz is not None else None,
            INTEGRATION_DISPLAY_POINTS,
            reducer="mean",
        ) if self.background.reference_linear() is not None and self.background.frequency_mhz is not None else (display_frequency, None)
        display_baseline = (
            compress_curve_for_display(frequency, baseline, INTEGRATION_DISPLAY_POINTS, reducer="mean")[1]
            if baseline is not None
            else None
        )
        display_residual = (
            compress_curve_for_display(frequency, residual, INTEGRATION_DISPLAY_POINTS, reducer="absmax")[1]
            if residual is not None
            else None
        )
        self.integration_display_cache = (
            display_key, display_frequency, display_average, display_baseline, display_residual,
            display_background, display_corrected,
        )
        display_average = self._apply_display_blank(display_frequency, display_average)
        display_corrected = self._apply_display_blank(display_frequency, display_corrected)
        display_background = self._apply_display_blank(display_frequency, display_background)
        display_baseline = self._apply_display_blank(display_frequency, display_baseline)
        display_residual = self._apply_display_blank(display_frequency, display_residual)
        layout_changed = False
        x_limits = (float(display_frequency[0]), float(display_frequency[-1]))
        if self.integration_display_mode == "背景参考" and display_background is not None:
            display_y = display_background
        elif self.integration_display_mode == "校准后谱" and display_corrected is not None:
            display_y = display_corrected
        else:
            display_y = display_average
        display_y = self._apply_display_flatten(display_y, frequency.size)
        self.integration_line.set_data(display_frequency, display_y)
        baseline_x = display_frequency if display_baseline is not None else []
        baseline_y = display_baseline if display_baseline is not None else []
        self.integration_baseline_line.set_data(baseline_x, baseline_y)
        self.integration_baseline_line.set_visible(
            self.integration_display_mode in ("基线", "积分残差谱") and baseline is not None
        )
        residual_x = display_frequency if display_residual is not None else []
        residual_y = display_residual if display_residual is not None else []
        self.integration_residual_line.set_data(residual_x, residual_y)
        self.integration_residual_line.set_visible(
            self.integration_display_mode == "积分残差谱" and residual is not None
        )
        self.integration_line.set_visible(self.integration_display_mode in ("积分谱", "背景参考", "校准后谱"))
        if self.integration_display_mode == "基线" and display_baseline is not None:
            visible_y = display_baseline
        elif self.integration_display_mode == "积分残差谱" and display_residual is not None:
            visible_y = display_residual
        else:
            visible_y = display_y
        finite_visible = np.asarray(visible_y, dtype=np.float64)
        finite_visible = finite_visible[np.isfinite(finite_visible)]
        if finite_visible.size:
            layout_changed |= self._set_integration_limits(
                self.integration_ax, x_limits, (float(np.min(finite_visible)), float(np.max(finite_visible)))
            )
        if self.integration_ax.get_title(loc="left") != self.integration_display_mode:
            self.integration_ax.set_title(self.integration_display_mode, loc="left",color=theme.TEXT)
            layout_changed = True
        if layout_changed:
            self.integration_blit.invalidate()
        self._update_doppler_line()
        self._refresh_integration_canvas()
        self._last_integration_plot_time = time.perf_counter()

    def _expected_line_mhz(self) -> float | None:
        """Expected local hydrogen line frequency for the current antenna
        pointing, or None when the star window / antenna is unknown."""
        try:
            import star_ptz_window
            import astro_math as am

            instance = getattr(star_ptz_window, "_instance", None)
            chart = getattr(instance, "chart", None) if instance is not None else None
            azel = getattr(chart, "antenna_azel", None) if chart is not None else None
            if azel is None:
                return None
            jd = am.julian_day(datetime.now(timezone.utc))
            lst = am.lst_deg(jd, instance._site_lon())
            ra, dec = am.alt_az_to_ra_dec(azel[0], azel[1], instance._site_lat(), lst)
            f_hz, _v, _l, _b = am.local_hydrogen_line(ra, dec, jd)
            return f_hz / 1e6
        except Exception:
            return None

    def _update_doppler_line(self) -> None:
        if self.doppler_line is None:
            return
        expected = self._expected_line_mhz()
        if expected is None:
            self.doppler_line.set_visible(False)
            return
        self.doppler_line.set_xdata([expected, expected])
        self.doppler_line.set_visible(True)

    def _set_integration_limits(self, ax, xlim: tuple[float, float], data_range: tuple[float, float]) -> bool:
        """Apply x limits and hysteresis y limits; return True if either moved."""
        previous = self._integration_limits.get(ax)
        ylim = stable_limits(
            previous[1] if previous else None, *data_range, pad_fraction=0.08, min_pad=3.0
        )
        gain, level = self._integration_display_controls()
        midpoint = (ylim[0]+ylim[1])*.5 + level
        half_span = (ylim[1]-ylim[0])*.5 / gain
        applied = (midpoint-half_span,midpoint+half_span)
        if previous == (xlim, ylim) and tuple(ax.get_ylim()) == applied:
            return False
        ax.set_xlim(*xlim)
        ax.set_ylim(*applied)
        self._integration_limits[ax] = (xlim, ylim)
        return True

    def _integration_display_controls(self):
        try:
            gain=float(self.integration_display_gain_var.get())
            level=float(self.integration_display_level_var.get())
        except (ValueError,TypeError):
            return 1.,0.
        if not np.isfinite(gain) or not np.isfinite(level):
            return 1.,0.
        return max(.1,min(gain,20.)),max(-120.,min(level,120.))

    def _refresh_integration_canvas(self) -> None:
        window = self.integration_window
        if self.integration_canvas is None or window is None or not window.winfo_viewable():
            # Nothing reached the screen: do not let the display cache claim
            # this state was drawn.  <Map> repaints when the panel returns.
            self.integration_display_cache = None
            return
        self.integration_blit.update()

    def _on_integration_window_mapped(self, event) -> None:
        if event.widget is not self.integration_window or self.integration_canvas is None:
            return
        self.integration_display_cache = None
        self.integration_blit.invalidate()
        self.integration_canvas.draw_idle()

    def _on_integration_mouse_motion(self, event) -> None:
        if event.inaxes is not self.integration_ax or event.xdata is None:
            self._hide_integration_cursor()
            return
        if self.integration_line is None:
            return
        cursor_line = self.integration_line
        cursor_label = getattr(self.integration, 'power_unit', 'dBFS-bin')
        if self.integration_display_mode == "基线" and self.integration_baseline_line is not None:
            cursor_line = self.integration_baseline_line
            cursor_label += " baseline"
        elif self.integration_display_mode == "积分残差谱" and self.integration_residual_line is not None:
            cursor_line = self.integration_residual_line
            cursor_label = "dB residual"
        point = nearest_curve_point(
            np.asarray(cursor_line.get_xdata()),
            np.asarray(cursor_line.get_ydata()),
            float(event.xdata),
        )
        if point is None:
            self._hide_integration_cursor()
            return
        frequency_mhz, power_db = point
        if self.integration_cursor_line is not None:
            self.integration_cursor_line.set_xdata([frequency_mhz, frequency_mhz])
            self.integration_cursor_line.set_visible(True)
        if self.integration_cursor_marker is not None:
            self.integration_cursor_marker.set_data([frequency_mhz], [power_db])
            self.integration_cursor_marker.set_visible(True)
        if self.integration_cursor_text is not None:
            self.integration_cursor_text.set_text(
                f"{frequency_mhz:.6f} MHz\n{power_db:.2f} {cursor_label}"
            )
            self.integration_cursor_text.set_visible(True)
        self._refresh_integration_canvas()

    def _hide_integration_cursor(self) -> None:
        changed = False
        for artist in (
            self.integration_cursor_line,
            self.integration_cursor_marker,
            self.integration_cursor_text,
        ):
            if artist is not None and artist.get_visible():
                artist.set_visible(False)
                changed = True
        if changed:
            self._refresh_integration_canvas()

    def _on_integration_axes_leave(self, _event) -> None:
        self._hide_integration_cursor()

    def _on_integration_button_press(self, event) -> None:
        if event.inaxes is self.integration_ax and event.button == 1 and event.xdata is not None:
            self.integration_protection_drag_start = float(event.xdata)

    def _on_integration_button_release(self, event) -> None:
        start = self.integration_protection_drag_start
        self.integration_protection_drag_start = None
        if start is None or event.inaxes is not self.integration_ax or event.button != 1 or event.xdata is None:
            return
        low, high = sorted((start, float(event.xdata)))
        if high - low <= 0.0:
            return
        self.background_protected_ranges.append((low, high))
        self.background_protection_low_var.set(f"{low:.6f}")
        self.background_protection_high_var.set(f"{high:.6f}")
        self.background_status_var.set(
            f"背景保护频段：{', '.join(f'{a:g}-{b:g} MHz' for a, b in self.background_protected_ranges)}"
        )
