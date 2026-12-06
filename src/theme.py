"""Dark instrument theme for ttk widgets and Matplotlib axes.

Call ``enable_dpi_awareness()`` before the first Tk root is created and
``apply(root)`` right after.  Without DPI awareness Windows bitmap-stretches
the whole window on scaled displays (150 % on 4K), which blurs every glyph.
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

import matplotlib

BG = "#0e1319"
PANEL = "#141b23"
PANEL_ALT = "#1b2531"
HOVER = "#243142"
BORDER = "#283543"
TEXT = "#d7dee7"
MUTED = "#8090a2"
ACCENT = "#36b9e8"
ACCENT_DIM = "#1d6a8a"
GOOD = "#41c47e"
WARN = "#e8ab3c"
BAD = "#e8584f"

PLOT_BG = "#0a0f15"
PLOT_FIG = PANEL
GRID = "#1f2c3a"
SPECTRUM = "#52d3ff"
I_TRACE = "#ffa24a"
Q_TRACE = "#52d3ff"
CURSOR = "#ff6262"
CURSOR2 = "#62e391"
BASELINE = "#e8ab3c"
RESIDUAL = "#62e391"
INTEGRATION = "#52d3ff"
WATERFALL_CMAP = "inferno"

UI_FONT = "Microsoft YaHei UI"
MONO_FONT = "Consolas"

# Ratio of the display DPI to 96; set by apply().
SCALE = 1.0


def enable_dpi_awareness() -> None:
    """Opt into system-DPI awareness so Tk renders at native resolution."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def px(value: float) -> int:
    """Scale a layout size given in 96-DPI pixels to the current display."""
    return int(round(value * SCALE))


def scale_geometry(geometry: str, factor: float) -> str:
    """Scale a Tk ``WxH+X+Y`` geometry string by ``factor``."""
    try:
        size, _, rest = geometry.partition("+")
        width, height = (int(v) for v in size.split("x"))
    except ValueError:
        return geometry
    scaled = f"{int(width * factor)}x{int(height * factor)}"
    if rest:
        offsets = [int(int(v) * factor) for v in rest.split("+") if v.lstrip("-").isdigit()]
        scaled += "".join(f"+{v}" for v in offsets)
    return scaled


def configure_matplotlib() -> None:
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "Noto Sans SC",
        "SimHei",
        "DengXian",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def apply(root: tk.Misc) -> None:
    """Install fonts and ttk styles on ``root`` (idempotent)."""
    global SCALE
    SCALE = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)

    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(name).configure(family=UI_FONT, size=9)
        except tk.TclError:
            pass
    tkfont.nametofont("TkFixedFont").configure(family=MONO_FONT, size=9)

    style = ttk.Style(root)
    style.theme_use("clam")
    body = (UI_FONT, 9)
    style.configure(
        ".",
        background=PANEL,
        foreground=TEXT,
        fieldbackground=PANEL_ALT,
        bordercolor=BORDER,
        lightcolor=PANEL,
        darkcolor=PANEL,
        troughcolor=BG,
        focuscolor=ACCENT_DIM,
        selectbackground=ACCENT_DIM,
        selectforeground=TEXT,
        insertcolor=TEXT,
        arrowcolor=TEXT,
        font=body,
    )
    style.map(".", foreground=[("disabled", MUTED)])

    style.configure("TFrame", background=PANEL)
    style.configure("App.TFrame", background=BG)
    style.configure("Bar.TFrame", background=PANEL)
    style.configure("TLabel", background=PANEL, foreground=TEXT)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Section.TLabel", foreground=ACCENT, font=(UI_FONT, 9, "bold"))
    style.configure("Metric.TLabel", foreground=MUTED, font=(UI_FONT, 8))
    style.configure("MetricValue.TLabel", foreground=TEXT, font=(MONO_FONT, 10))
    style.configure("Status.TLabel", background=BG, foreground=MUTED)
    for name, color in (("Idle", MUTED), ("Live", GOOD), ("Error", BAD), ("Busy", WARN)):
        style.configure(f"{name}.Pill.TLabel", background=PANEL, foreground=color, font=(UI_FONT, 9, "bold"))

    style.configure("TButton", background=PANEL_ALT, bordercolor=BORDER, padding=(px(9), px(3)))
    style.map(
        "TButton",
        background=[("disabled", PANEL), ("pressed", ACCENT_DIM), ("active", HOVER)],
        bordercolor=[("focus", ACCENT_DIM)],
    )
    style.configure("Accent.TButton", background=ACCENT_DIM, foreground="#ffffff", font=(UI_FONT, 9, "bold"))
    style.map("Accent.TButton", background=[("disabled", PANEL), ("pressed", ACCENT_DIM), ("active", ACCENT)])
    style.configure("Danger.TButton", background="#7c2d29", foreground="#ffffff", font=(UI_FONT, 9, "bold"))
    style.map("Danger.TButton", background=[("pressed", "#5e211e"), ("active", BAD)])
    style.configure("Toggle.TButton", background=PANEL_ALT)
    style.map("Toggle.TButton", background=[("selected", ACCENT_DIM), ("active", HOVER)])
    style.configure("Small.TButton", padding=(px(5), px(1)))

    for widget in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(widget, fieldbackground=PANEL_ALT, foreground=TEXT, bordercolor=BORDER, padding=px(3))
        style.map(
            widget,
            fieldbackground=[("disabled", PANEL), ("readonly", PANEL_ALT)],
            foreground=[("disabled", MUTED)],
            bordercolor=[("focus", ACCENT)],
        )
    style.map("TCombobox", selectbackground=[("readonly", PANEL_ALT)], selectforeground=[("readonly", TEXT)])
    style.configure("Freq.TEntry", foreground=ACCENT, fieldbackground=BG, padding=(px(6), px(2)))
    root.option_add("*TCombobox*Listbox.background", PANEL_ALT)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", body)

    style.configure("TCheckbutton", background=PANEL, indicatorbackground=PANEL_ALT, indicatorforeground=ACCENT)
    style.map("TCheckbutton", background=[("active", PANEL)], indicatorbackground=[("selected", PANEL_ALT)])
    style.configure("TLabelframe", background=PANEL, bordercolor=BORDER)
    style.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT, font=(UI_FONT, 9, "bold"))
    style.configure("TSeparator", background=BORDER)
    style.configure("Vertical.TScrollbar", background=PANEL_ALT, troughcolor=PANEL, arrowcolor=MUTED)

    if isinstance(root, (tk.Tk, tk.Toplevel)):
        root.configure(background=BG)


def figure_dpi(base: float = 100.0) -> float:
    """Figure DPI that gives 96-DPI-sized text on the current display."""
    return base * SCALE


def fix_canvas_dpi(canvas) -> None:
    """Stop Matplotlib's own HiDPI scaling on a FigureCanvasTkAgg.

    With a DPI-aware process Tk widget sizes are already physical pixels,
    but Matplotlib's <Map> handler multiplies the figure size by the Tk
    scaling again, so the figure overflows the widget and the lower axes
    are cut off.  Figures here get their DPI from figure_dpi() instead.
    """
    canvas.get_tk_widget().unbind("<Map>")
    if getattr(canvas, "device_pixel_ratio", 1) != 1:
        canvas._set_device_pixel_ratio(1)


def style_window(window: tk.Misc) -> None:
    window.configure(background=BG)


def style_figure(figure) -> None:
    figure.patch.set_facecolor(PLOT_FIG)


def style_axes(ax, *, grid: bool = True) -> None:
    ax.set_facecolor(PLOT_BG)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_fontsize(8.5)
    ax.yaxis.label.set_fontsize(8.5)
    ax.title.set_color(TEXT)
    ax.title.set_fontsize(9.5)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.6)


def label_box(ax, x: float, y: float, text: str, color: str, ha: str = "left"):
    """Readout text box drawn inside an axes (cursor and marker values)."""
    return ax.text(
        x, y, text, transform=ax.transAxes, fontsize=8.5, color=color, va="top", ha=ha,
        # Consolas has no CJK glyphs; Matplotlib falls back per glyph.
        family=[MONO_FONT, "Microsoft YaHei", "SimHei", "DejaVu Sans Mono"],
        bbox=dict(boxstyle="round,pad=0.35", fc=PANEL, ec=BORDER, alpha=0.92),
        visible=False,
    )
