"""Observe and preview an OFF / ON / OFF cycle using the existing spectrum archive."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import ttk
from zipfile import BadZipFile

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import theme
from hi_line_validation import OFF, ON, Settings, live_preview
from plot_limits import stable_limits


# (archive label, completed exposure index, instruction, next action)
_STAGES = (
    (OFF, 0, '先将天线指向参考天空。', '开始采参考'),
    ('Other', 0, '正在采第一段参考。', '采完参考，转向目标'),
    (ON, None, '转向目标，等天线停稳后开始采集。', '已停稳，开始采目标'),
    ('Other', 1, '正在采目标，谱图使用第一段参考预览。', '采完目标，转回参考'),
    (OFF, None, '回到原参考方向，等天线停稳后开始采集。', '已停稳，补采参考'),
    (None, 2, '正在补采参考，谱图随已保存的参考谱更新。', '完成并保存'),
)


class HiLineLivePanel(tk.Toplevel):
    segment_seconds = 10

    def __init__(self, spectrum):
        super().__init__(spectrum)
        self.spectrum = spectrum
        self.settings = Settings()
        self.archive = None
        self.stage = 0
        self.result = None
        self._requested = None
        self._pending = False
        self._updates = queue.SimpleQueue()
        self._read_error = ''
        self.title('21 cm 实时氢线')
        width = min(theme.px(960), self.winfo_screenwidth() - theme.px(34))
        height = min(theme.px(620), self.winfo_screenheight() - theme.px(76))
        self.geometry(f'{width}x{height}')
        self.minsize(min(width, theme.px(700)), min(height, theme.px(430)))
        self.protocol('WM_DELETE_WINDOW', self.destroy)
        theme.style_window(self)
        self._build()
        self._show_progress(None)
        self._timer = self.after(250, self._poll)

    def _build(self):
        pad = theme.px(12)
        bar = ttk.Frame(self, padding=(pad, pad, pad, pad//2))
        bar.pack(fill=tk.X)
        self.progress = tk.StringVar(self)
        self.detail = tk.StringVar(self)
        ttk.Label(bar, textvariable=self.progress, style='Section.TLabel').pack(anchor=tk.W)
        ttk.Label(bar, textvariable=self.detail, style='Muted.TLabel', wraplength=theme.px(640)).pack(
            anchor=tk.W, pady=(pad//2, 0))
        buttons = ttk.Frame(self, padding=(pad, pad//2, pad, pad//2))
        buttons.pack(side=tk.BOTTOM, fill=tk.X)
        self.advance_button = ttk.Button(buttons, command=self.advance)
        self.advance_button.pack(side=tk.LEFT)
        self.review_button = ttk.Button(buttons, text='打开氢线验证…', command=self.review, state=tk.DISABLED)
        self.review_button.pack(side=tk.RIGHT)
        self.exposure = tk.StringVar(self)
        ttk.Label(buttons, textvariable=self.exposure, style='Muted.TLabel').pack(side=tk.LEFT, padx=pad)
        figure = Figure(facecolor=theme.PLOT_FIG, layout='constrained')
        self.axes = figure.subplots()
        theme.style_axes(self.axes)
        self.axes.ticklabel_format(axis='x', style='plain', useOffset=False)
        center = self.settings.line_center_mhz
        half = self.settings.half_width_khz / 1000
        self.axes.set(xlim=(center-half, center+half), ylim=(-.2, .2),
                      xlabel='绝对接收频率 (MHz)', ylabel='相对功率 (%)')
        self.axes.axhline(0, color=theme.MUTED, linewidth=.7)
        self.axes.axvline(center, color=theme.MUTED, linewidth=.7, linestyle=':', label='H I 静止频率')
        self.target_line, = self.axes.plot([], [], label='目标 / 参考 − 1', color=theme.SPECTRUM, lw=1.5)
        self.off_line, = self.axes.plot([], [], label='参考后 / 参考前 − 1', color=theme.BASELINE, lw=1.)
        legend = self.axes.legend(loc='upper right', facecolor=theme.PANEL, edgecolor=theme.BORDER)
        for label in legend.get_texts():
            label.set_color(theme.TEXT)
        self.canvas = FigureCanvasTkAgg(figure, self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=pad)
        self.canvas.draw_idle()

    def _draw(self):
        if self.result is not None and self.result.target_difference is not None:
            frequency = self.result.frequency_mhz
            x0, x1 = self.axes.get_xlim()
            in_view = (frequency >= x0) & (frequency <= x1)
            plotted = []
            for curve, values in ((self.target_line, self.result.target_difference),
                                  (self.off_line, self.result.off_difference)):
                if values is None:
                    curve.set_data([], [])
                else:
                    percent = values * 100
                    curve.set_data(frequency, percent)
                    plotted.extend(percent[in_view & np.isfinite(percent)])
            if plotted:
                low, high = np.percentile(plotted, [1, 99])
                self.axes.set_ylim(stable_limits(self.axes.get_ylim(), min(low, 0.), max(high, 0.),
                                                 min_pad=.02))
        else:
            self.target_line.set_data([], [])
            self.off_line.set_data([], [])
            self.axes.set_ylim(-.2, .2)
        self.canvas.draw_idle()

    @property
    def effective(self):
        return self.result.effective_seconds if self.result is not None else (0., 0., 0.)

    def advance(self):
        try:
            if self.stage == 0:
                archive = self.spectrum._start_spectral_archive(
                    self.segment_seconds, OFF, hi_settings=self.settings)
                self.archive = archive
                self._requested = None
                self._read_error = ''
                self.result = None
                self._draw()
            else:
                label, index, _, _ = _STAGES[self.stage]
                if index is not None and not self.effective[index]:
                    return
                if label is None:
                    self.spectrum._request_spectral_archive_stop('hi_line_complete')
                else:
                    self.spectrum._set_live_hi_role(self.archive, label)
            self.stage += 1
            self._show_progress(self.archive.status)
        except (OSError, TypeError, ValueError) as exc:
            self.detail.set(str(exc))

    def _poll(self):
        archive = self.archive
        if archive is not None:
            while not self._updates.empty():
                completed, preview, error = self._updates.get_nowait()
                self._pending = False
                if completed is archive:
                    self._read_error = error
                    if preview is not None:
                        self.result = preview
                        self._draw()
            status = archive.status
            revision = status['segments'], status['state']
            if (not self._pending and revision != self._requested
                    and status['segments'] and not status['error']):
                self._requested = revision
                self._pending = True
                threading.Thread(target=self._read, args=(archive,), name='hi-line-preview', daemon=True).start()
            self._show_progress(status)
        self._timer = self.after(300, self._poll)

    def _read(self, archive):
        try:
            preview = live_preview(archive.manifest_path, self.settings, manifest=archive.manifest_snapshot())
        except (OSError, TypeError, ValueError, BadZipFile) as exc:
            self._updates.put((archive, None, str(exc)))
        else:
            self._updates.put((archive, preview, ''))

    def _show_progress(self, status):
        seconds = self.effective
        self.exposure.set(f'有效曝光  参考前 {seconds[0]:.1f} s  ·  目标 {seconds[1]:.1f} s  ·  参考后 {seconds[2]:.1f} s')
        if status is None:
            self.progress.set('准备采集参考')
            self.detail.set('建议中心 1420.050 MHz、2 MS/s、8192 点 FFT、固定增益。每保存一段谱更新预览。')
            self.advance_button.configure(text=_STAGES[0][3], state=tk.NORMAL)
            return
        state = status['state']
        if state in ('incomplete', 'stopped'):
            ready = state == 'stopped' and self.result is not None and all(seconds) and not self._read_error
            self.progress.set('观测已保存' if ready else ('存档不完整' if state == 'incomplete' else '采集已结束'))
            self.detail.set(status['error'] or self._read_error or str(self.archive.manifest_path))
            self.stage = 0
            self.advance_button.configure(text='开始新一组参考', state=tk.NORMAL)
            self.review_button.configure(state=tk.NORMAL if ready else tk.DISABLED)
            return
        if state == 'stopping' or self.stage >= len(_STAGES):
            self.progress.set('正在保存最后一段频谱')
            self.advance_button.configure(state=tk.DISABLED)
            return
        _, index, text, action = _STAGES[self.stage]
        if self.result is not None and self.result.simulated:
            text = '合成数据 · ' + text
        self.progress.set(text)
        self.detail.set(self._read_error or f"已保存 {status['segments']} 段 · 当前段 {status['current_effective_seconds']:.1f} s")
        self.advance_button.configure(text=action, state=tk.NORMAL if index is None or seconds[index] else tk.DISABLED)
        self.review_button.configure(state=tk.DISABLED)

    def review(self):
        if self.archive is not None:
            self.spectrum.open_hi_line_validation().select_manifest(self.archive.manifest_path)

    def destroy(self):
        if self.archive is not None and self.archive is self.spectrum.spectral_archive and self.archive.accepting:
            self.spectrum._request_spectral_archive_stop('hi_line_panel_closed')
        if getattr(self, '_timer', None) is not None:
            self.after_cancel(self._timer)
            self._timer = None
        super().destroy()
