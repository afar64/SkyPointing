"""Tk view for offline 21 cm verification."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from zipfile import BadZipFile

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from app_settings import application_directory
import theme
from hi_line_validation import Settings, find_cycles, validate


class HiLinePanel(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("21 cm 氢线验证")
        width = min(theme.px(1010), self.winfo_screenwidth() - theme.px(28))
        height = min(theme.px(755), self.winfo_screenheight() - theme.px(75))
        self.geometry(f"{width}x{height}")
        self.minsize(min(theme.px(735), width), min(theme.px(535), height))
        theme.style_window(self)
        self._cycles = [[], []]
        self._picked = [tk.StringVar(self, "") for _ in self._cycles]
        self._files = [tk.StringVar(self, "未选择") for _ in self._cycles]
        self._choices = []
        self._input_widgets = []
        self._controls = ()
        self._results = queue.Queue(maxsize=1)
        self.report = None
        self._busy = False
        self._poll_token = None
        default = Settings()
        self._center = tk.StringVar(self, f"{default.line_center_mhz:.6f}")
        self._half = tk.StringVar(self, f"{default.half_width_khz:g}")
        self._bin = tk.StringVar(self, f"{default.bin_khz:g}")
        self._dc = tk.StringVar(self, f"{default.dc_khz:g}")
        self._clean = tk.BooleanVar(self, default.use_clean_power)
        self._blank_text = tk.StringVar(self, "未选空白观测")
        self.status_var = tk.StringVar(self, "请选择包含 OFF → ON → OFF 的已停止存档。")
        self.detail_var = tk.StringVar(self, "")
        self._build()

    def _build(self):
        pad = theme.px(10)
        pane = ttk.Frame(self, padding=(pad, pad, pad, 0))
        pane.pack(side=tk.TOP, fill=tk.X)
        pane.columnconfigure(2, weight=1)
        ttk.Label(pane, text="21 cm 氢线验证", style="Section.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, pad//2))
        for index, label in enumerate(("主测", "复测（可换中心频率）")):
            row = index + 1
            ttk.Label(pane, text=label).grid(row=row, column=0, sticky="w", padx=(0, pad))
            button = ttk.Button(pane, text="选存档…", command=lambda i=index: self._pick_cycle(i))
            button.grid(row=row, column=1, sticky="ew", padx=(0, pad//2), pady=2)
            self._input_widgets.append((button, "normal"))
            ttk.Label(pane, textvariable=self._files[index], style="Muted.TLabel").grid(row=row, column=2, sticky="w")
            combo = ttk.Combobox(pane, textvariable=self._picked[index], state="readonly", width=29)
            combo.grid(row=row, column=3, sticky="e", padx=(pad//2, 0))
            combo.bind("<<ComboboxSelected>>", self._clear_result)
            self._choices.append(combo)
            self._input_widgets.append((combo, "readonly"))
        clear = ttk.Button(pane, text="清除", style="Small.TButton", command=self._clear_repeat)
        clear.grid(row=2, column=4, padx=(pad//2, 0))
        self._input_widgets.append((clear, "normal"))
        blank = ttk.Button(pane, text="空白观测…", command=self._pick_controls)
        blank.grid(row=3, column=1, sticky="ew", padx=(0, pad//2), pady=2)
        self._input_widgets.append((blank, "normal"))
        ttk.Label(pane, textvariable=self._blank_text, style="Muted.TLabel").grid(row=3, column=2, columnspan=2, sticky="w")
        clear = ttk.Button(pane, text="清除", style="Small.TButton", command=self._clear_controls)
        clear.grid(row=3, column=4, padx=(pad//2, 0))
        self._input_widgets.append((clear, "normal"))

        toolbar = ttk.Frame(self, padding=(pad, pad//2, pad, pad//2))
        toolbar.pack(side=tk.TOP, fill=tk.X)
        parameters = ttk.Frame(toolbar)
        parameters.pack(side=tk.TOP, fill=tk.X)
        actions = ttk.Frame(toolbar)
        actions.pack(side=tk.TOP, fill=tk.X, pady=(pad//2, 0))
        for label, value, width in (("搜索 MHz", self._center, 12), ("半宽 kHz", self._half, 5),
                                    ("并道 kHz", self._bin, 4), ("中心屏蔽 ±kHz", self._dc, 4)):
            ttk.Label(parameters, text=label, style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 3))
            entry = ttk.Entry(parameters, textvariable=value, width=width)
            entry.pack(side=tk.LEFT, padx=(0, pad//2))
            self._input_widgets.append((entry, "normal"))
            value.trace_add("write", self._clear_result)
        clean = ttk.Checkbutton(actions, text="排除已标记 RFI", variable=self._clean, command=self._clear_result)
        clean.pack(side=tk.LEFT)
        self._input_widgets.append((clean, "normal"))
        self.analyze_button = ttk.Button(actions, text="分析", style="Accent.TButton", command=self.start)
        self.analyze_button.pack(side=tk.RIGHT)
        self.export_button = ttk.Button(actions, text="导出 JSON…", command=self._export, state="disabled")
        self.export_button.pack(side=tk.RIGHT, padx=(0, pad//2))

        bottom = ttk.Frame(self, padding=(pad, pad//2))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bottom, textvariable=self.status_var, style="Section.TLabel").pack(anchor="w")
        details = ttk.Label(bottom, textvariable=self.detail_var, style="Muted.TLabel", justify="left")
        details.pack(anchor="w", fill=tk.X)
        bottom.bind("<Configure>", lambda event: details.configure(wraplength=max(1, event.width - 2 * pad)))

        tabs = ttk.Notebook(self)
        tabs.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=pad)
        plot = ttk.Frame(tabs)
        tabs.add(plot, text="频谱与复测")
        self.figure = Figure(figsize=(8.6, 4.5), dpi=100)
        self.figure.subplots_adjust(left=.095, right=.985, bottom=.11, top=.96, hspace=.12)
        self.raw_ax, self.res_ax = self.figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.45]})
        theme.style_figure(self.figure)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        nav = NavigationToolbar2Tk(self.canvas, plot, pack_toolbar=False)
        nav.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        table = ttk.Frame(tabs, padding=pad)
        tabs.add(table, text="注入回收")
        self._injection_label = ttk.Label(table, style="Muted.TLabel")
        self._injection_label.pack(anchor="w", pady=(0, pad//2))
        cols = ("width", "injected", "hits", "amplitude", "error")
        self.injection_rows = ttk.Treeview(table, columns=cols, show="headings", height=12)
        for key, title in zip(cols, ("线宽 kHz", "注入峰高 dB", "找回 / 注入", "振幅保留中值", "峰位误差中值 kHz")):
            self.injection_rows.heading(key, text=title)
            self.injection_rows.column(key, width=theme.px(120), anchor="center")
        self.injection_rows.pack(fill=tk.BOTH, expand=True)
        self._draw(None)

    def select_manifest(self, path, *, repeat=False):
        index = 1 if repeat else 0
        cycles = find_cycles(path)
        self._cycles[index] = cycles
        self._choices[index].configure(values=[cycle.caption for cycle in cycles])
        self._choices[index].current(0)
        self._files[index].set(cycles[0].manifest.parent.name)
        self._clear_result()

    def _file_options(self):
        directory = application_directory() / "exports" / "spectral_sessions"
        initial = directory if directory.is_dir() else application_directory()
        return dict(parent=self, initialdir=initial, filetypes=[("观测存档 · manifest.json", "*.json")])

    def _pick_cycle(self, index):
        path = filedialog.askopenfilename(title="打开分段功率谱存档", **self._file_options())
        if path:
            try:
                self.select_manifest(path, repeat=bool(index))
            except (OSError, ValueError) as exc:
                messagebox.showerror("无法打开存档", str(exc), parent=self)

    def _pick_controls(self):
        paths = filedialog.askopenfilenames(title="选择独立空白观测，允许多选", **self._file_options())
        if paths:
            self._controls = tuple(paths)
            self._blank_text.set(f"已选择 {len(paths)} 份空白存档")
            self._clear_result()

    def _clear_controls(self):
        self._controls = ()
        self._blank_text.set("未选空白观测")
        self._clear_result()

    def _clear_repeat(self):
        self._cycles[1] = []
        self._files[1].set("未选择")
        self._picked[1].set("")
        self._choices[1].configure(values=())
        self._clear_result()

    def _clear_result(self, *_):
        if self.report is not None:
            self.report = None
            self.export_button.configure(state="disabled")
            self.detail_var.set("")
            self._draw(None)
            self._fill_injections(None)
        if self._cycles[0]:
            self.status_var.set("点击‘分析’计算校正谱和弱线对照。")

    def start(self):
        if self._busy:
            return
        main_index = self._choices[0].current()
        repeat_index = self._choices[1].current()
        if main_index < 0:
            self.status_var.set("请先选择主测的 manifest.json。")
            return
        try:
            settings = Settings(float(self._center.get()), float(self._half.get()), float(self._bin.get()),
                                float(self._dc.get()), self._clean.get())
        except ValueError as exc:
            self.status_var.set(str(exc))
            return
        main = self._cycles[0][main_index]
        repeat = self._cycles[1][repeat_index] if repeat_index >= 0 else None
        controls, results = self._controls, self._results
        self._clear_result()
        self._busy = True
        self.analyze_button.configure(state="disabled")
        for widget, _ in self._input_widgets:
            widget.configure(state="disabled")
        self.status_var.set("正在合并谱段、校正参考并运行注入回收…")

        def work():
            try:
                results.put((validate(main, settings, repeat_cycle=repeat, controls=controls), None))
            except (OSError, ValueError, BadZipFile, EOFError) as exc:
                results.put((None, str(exc)))
            except Exception:
                # Keep the window recoverable when an unexpected error occurs.
                import logging
                logging.exception("21 cm validation failed")
                results.put((None, "分析遇到异常。请检查所选存档。"))

        threading.Thread(target=work, name="hi-line-validation", daemon=True).start()
        self._poll_token = self.after(60, self._poll)

    def destroy(self):
        if self._poll_token is not None:
            self.after_cancel(self._poll_token)
            self._poll_token = None
        # TkAgg schedules idle draws on its canvas, including during resize.
        # Cancel them before the canvas's Tcl command is destroyed.
        canvas = getattr(self, "canvas", None)
        idle = getattr(canvas, "_idle_draw_id", None)
        if idle is not None:
            canvas.get_tk_widget().after_cancel(idle)
            canvas._idle_draw_id = None
        super().destroy()

    def _poll(self):
        self._poll_token = None
        try:
            report, error = self._results.get_nowait()
        except queue.Empty:
            self._poll_token = self.after(60, self._poll)
            return
        self._busy = False
        self.analyze_button.configure(state="normal")
        for widget, state in self._input_widgets:
            widget.configure(state=state)
        if error is not None:
            self.status_var.set("存档分析失败")
            self.detail_var.set(error)
            return
        self.show_report(report)

    def show_report(self, report):
        self.report = report
        item = report.main
        prefix = "合成示例 · " if item.cycle.simulated else ""
        self.status_var.set(prefix + report.verdict)
        effective = " / ".join(f"{s:.1f}" for s in item.exposure_seconds)
        context = f"OFF / ON / OFF 有效 {effective} s    |    线窗覆盖 {item.coverage:.0%}    |    参考线外 RMS {item.off_sideband_rms:.2%}"
        if item.candidate is not None:
            peak = item.candidate
            context += f"    |    {peak.frequency_mhz:.6f} MHz  ·  {peak.width_khz:g} kHz  ·  分数 {peak.score:.1f}"
        if item.off_candidate is not None:
            context += f"    |    参考差分数 {item.off_candidate.score:.1f}"
        if report.repeat is not None:
            if report.retune_status == 'same_tuning':
                context += "\n同频复测" + ("相符" if report.repeat_agrees else "未通过一致性检查")
            elif report.retune_status == 'shift_too_small':
                context += f"\n中心频率差 {report.retune_delta_hz / 1000:g} kHz，换频幅度不足"
            else:
                context += f"\n换频 {report.retune_delta_hz / 1000:g} kHz，宽峰绝对频率"
                context += "相符" if report.retune_status == 'agrees' else "未通过一致性检查"
        if report.split_agrees is not None:
            context += "    |    ON 前后两组" + ("相符" if report.split_agrees else "一致性不足")
        if report.empirical_tail is not None:
            n = len(report.blank_results)
            context += f"    |    空白候选达到主测 {report.blank_exceedances}/{n}，经验尾率 {report.empirical_tail:.1%}"
            if n < 19:
                context += "（样本少）"
        else:
            context += "    |    空白对照不足，待验证误报率"
        if report.incomplete_controls:
            context += f"\n跳过 {len(report.incomplete_controls)} 组空白 · {report.incomplete_controls[0]}"
        if not item.cleaned:
            context += "\n本组使用原始均谱，保留已标记 RFI。"
        if item.pointing[1] is None or report.repeat is not None and report.repeat.pointing[1] is None:
            context += "\n存档缺少目标指向，天区归属需核对。"
        self.detail_var.set(context)
        self._draw(report)
        self._fill_injections(report)
        self.export_button.configure(state="normal")

    def _legend(self, ax):
        legend = ax.legend(loc="upper right", fontsize=8, facecolor=theme.PANEL, edgecolor=theme.BORDER)
        for text in legend.get_texts():
            text.set_color(theme.TEXT)

    def _draw(self, report):
        for ax in (self.raw_ax, self.res_ax):
            ax.clear()
            theme.style_axes(ax)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        self.raw_ax.tick_params(labelbottom=False)
        self.raw_ax.set_ylabel("原始功率 (dB)")
        self.res_ax.set_ylabel("相对线性功率 (%)")
        self.res_ax.set_xlabel("绝对接收频率 (MHz)")
        if report is None:
            self.canvas.draw_idle()
            return
        main = report.main
        freq = main.frequency_mhz
        with np.errstate(divide="ignore", invalid="ignore"):
            for power, name, color in zip(main.raw_power, ("OFF 前", "ON", "OFF 后"), (theme.MUTED, theme.SPECTRUM, theme.BASELINE)):
                self.raw_ax.plot(freq, 10*np.log10(power), linewidth=0.9, color=color, label=name)
        self.res_ax.axhline(0, color=theme.MUTED, linewidth=.65)
        self.res_ax.plot(freq, 100*main.off_difference, color=theme.BASELINE, alpha=.8, label="OFF 后 / OFF 前", linewidth=.9)
        for i, residual in enumerate(main.split_residuals):
            self.res_ax.plot(freq, 100*residual, color=("#628cae", "#7c9281")[i], alpha=.59, linewidth=.8, label=f"ON {'前' if i == 0 else '后'}半组")
        self.res_ax.plot(freq, 100*main.corrected, color=theme.SPECTRUM, label="主测校正", linewidth=1.45)
        repeat = report.repeat
        if repeat is not None:
            self.res_ax.plot(repeat.frequency_mhz, 100*repeat.corrected, color=theme.RESIDUAL, label="复测校正", linewidth=1.15)
        for ax in (self.raw_ax, self.res_ax):
            half = report.settings.half_width_khz / 1000
            center = report.settings.line_center_mhz
            ax.axvspan(center-half, center+half, color=theme.ACCENT, alpha=.07)
            if main.candidate is not None and main.candidate.score >= report.screening_score:
                ax.axvline(main.candidate.frequency_mhz, color=theme.SPECTRUM, linewidth=.8, linestyle=":")
            self._legend(ax)
        self.res_ax.set_xlim(freq[0], freq[-1])
        self.canvas.draw_idle()

    def _fill_injections(self, report):
        for row in self.injection_rows.get_children():
            self.injection_rows.delete(row)
        self._injection_label.configure(text="")
        if report is None:
            return
        self._injection_label.configure(text=f"软件注入 · {report.injection_basis} · 按频率和线宽做相同搜索")
        for row in report.injections:
            fraction = row["median_amplitude_fraction"]
            error = row["median_abs_peak_error_khz"]
            self.injection_rows.insert("", "end", values=(f"{row['width_khz']:g}", f"{row['input_peak_db']:.2f}",
                f"{row['recovered']} / {row['trials']}", "—" if fraction is None else f"{fraction:.1%}",
                "—" if error is None else f"{error:.1f}"))

    def _export(self):
        if self.report is None:
            return
        name = f"hi_line_validation_{datetime.now():%Y%m%d_%H%M%S}.json"
        path = filedialog.asksaveasfilename(parent=self, title="保存氢线验证报告", initialfile=name,
                                           defaultextension=".json", confirmoverwrite=True,
                                           filetypes=[("JSON 报告", "*.json")])
        if not path:
            return
        try:
            report = self.report.payload()
            sources = [self.report.main.cycle.manifest, *(Path(p) for p in self._controls)]
            if self.report.repeat is not None:
                sources.append(self.report.repeat.cycle.manifest)
            destination = Path(path).resolve()
            if destination.suffix.lower() != ".json":
                raise ValueError("请使用 .json 扩展名保存报告。")
            if destination.name.casefold() == "manifest.json" or any(destination == source.resolve() for source in sources):
                raise ValueError("请为报告选择一个新的文件名，保留原始观测存档。")
            Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法导出报告", str(exc), parent=self)
        else:
            self.detail_var.set(f"报告已保存至 {path}")
