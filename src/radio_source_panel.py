"""Radio-source observing positions on the App's mean sidereal sky."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import tkinter as tk
from tkinter import ttk

import astro_math as am
import theme


BEIJING = timezone(timedelta(hours=8))
SIDEREAL_DEG_PER_HOUR = 360.98564736629 / 24


@dataclass(frozen=True)
class RadioSource:
    name: str
    ra_deg: float
    dec_deg: float


RADIO_SOURCES = (
    RadioSource('仙后座 A (Cas A)', 350.8500, 58.8150),
    RadioSource('天鹅座 A (Cyg A)', 299.8667, 40.7339),
    RadioSource('金牛座 A (Tau A)', 83.6333, 22.0144),
    RadioSource('室女座 A (Vir A)', 187.7042, 12.3911),
    RadioSource('仙女座星系 (M31)', 10.6846, 41.2692),
    RadioSource('天鹅座银道面 HI (l=80°, b=0°)', *am.galactic_to_equatorial(80, 0)),
)


@dataclass(frozen=True)
class SourcePosition:
    source: RadioSource
    ra_deg: float
    az_deg: float
    elevation_deg: float
    hour_angle_deg: float
    hours_to_transit: float
    transit_elevation_deg: float
    slew_deg: tuple[float, float] | None


def radio_source_positions(at, latitude, longitude, *, sort='altitude', route=None,
                           sources=RADIO_SOURCES):
    from telescope_coordinates import j2000_to_date

    if at.utcoffset() is None:
        raise ValueError('观测时刻需要时区')
    lst = am.lst_deg(am.julian_day(at), longitude)
    rows = []
    for item in sources:
        ra, dec = j2000_to_date(item.ra_deg, item.dec_deg, at)
        az, el = am.ra_dec_to_alt_az(ra, dec, latitude, lst)
        ha = am.wrap180(lst - ra)
        transit = 0.0 if abs(ha) < 1e-8 else (-ha) % 360 / SIDEREAL_DEG_PER_HOUR
        slew = route(az, el) if route is not None and el > 0 else None
        rows.append(SourcePosition(item, ra, az, el, ha, transit, 90 - abs(latitude - dec), slew))

    if sort == 'altitude':
        key = lambda row: -row.elevation_deg
    elif sort == 'transit':
        key = lambda row: row.hours_to_transit
    elif sort == 'slew':
        key = lambda row: (max(row.slew_deg) if row.slew_deg is not None else float('inf'),
                           -row.elevation_deg)
    else:
        raise ValueError('未知排序方式')
    return lst, sorted(rows, key=lambda row: (row.elevation_deg <= 0, key(row)))


def format_ra(degrees):
    hours, remainder = divmod(round(degrees * 240) % 86400, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def show_radio_sources(parent, site, route_factory, select_source, open_integration):
    window = tk.Toplevel(parent)
    window.title('射电源表 · 本地恒星时')
    window.geometry(f'{theme.px(970)}x{theme.px(350)}')
    window.minsize(theme.px(790), theme.px(280))
    controls = ttk.Frame(window, padding=theme.px(8))
    controls.pack(fill='x')
    ttk.Label(controls, text='北京时间（留空为实时）').pack(side='left')
    timestamp = ttk.Entry(controls, width=20)
    timestamp.pack(side='left', padx=theme.px(5))
    modes = {'最高仰角': 'altitude', '下次中天': 'transit', '最少转动': 'slew'}
    sort = ttk.Combobox(controls, values=list(modes), width=12, state='readonly')
    sort.current(0)
    sort.pack(side='left', padx=theme.px(5))
    ttk.Label(controls, text='最低仰角 °（可留空）').pack(side='left')
    min_elevation = ttk.Spinbox(controls, from_=0, to=90, width=4)
    min_elevation.pack(side='left', padx=theme.px(5))
    status = tk.StringVar(window)
    ttk.Label(window, textvariable=status, padding=theme.px(8)).pack(fill='x')

    columns = ('name', 'ra', 'ha', 'az', 'el', 'transit', 'peak', 'slew')
    table = ttk.Treeview(window, columns=columns, show='headings', selectmode='browse')
    for column, label, width in zip(columns,
            ('目标', '当日赤经', '时角 (h)', '方位', '仰角', '下次中天', '中天仰角', '水平 / 俯仰转角'),
            (232, 82, 73, 68, 68, 112, 81, 126), strict=True):
        table.heading(column, text=label)
        table.column(column, width=theme.px(width), minwidth=theme.px(52),
                     anchor='w' if column == 'name' else 'center')
    table.pack(fill='both', expand=True, padx=theme.px(8))
    footer = ttk.Frame(window, padding=theme.px(8))
    footer.pack(fill='x')
    rows = {}

    def update_actions(event=None):
        selected = table.selection()
        row = rows.get(selected[0]) if selected else None
        locate.configure(state='normal' if row else 'disabled')

    def choose(event=None):
        selected = table.selection()
        if selected and selected[0] in rows:
            select_source(rows[selected[0]].source)

    def refresh(event=None):
        text = timestamp.get().strip()
        try:
            at = (datetime.strptime(text, '%Y-%m-%d %H:%M').replace(tzinfo=BEIJING)
                  if text else datetime.now(BEIJING))
            minimum_text = min_elevation.get().strip()
            minimum = float(minimum_text) if minimum_text else None
            if minimum is not None and not 0 <= minimum <= 90:
                raise ValueError('最低仰角须为 0–90°')
            lat, lon = site()
            route = None if text else route_factory()
            lst, positions = radio_source_positions(at, lat, lon, sort=modes[sort.get()], route=route)
        except (ValueError, OverflowError) as error:
            status.set(f'时刻格式 YYYY-MM-DD HH:MM。{error}')
            for ident in table.get_children():
                table.delete(ident)
            rows.clear()
            update_actions()
            return
        mode = '预览' if text else '实时'
        suffix = (' · 选中后星图显示当前时刻' if text else
                  ' · 需云台校准和实时角度才能估算转角' if route is None else '')
        status.set(f'{mode} · LMST {format_ra(lst)} · 北京时间 {at:%Y-%m-%d %H:%M:%S}{suffix}')
        positions = [row for row in positions if minimum is None or row.elevation_deg >= minimum]
        rows.clear()
        rows.update((row.source.name, row) for row in positions)
        for ident in table.get_children():
            if ident not in rows:
                table.delete(ident)
        for index, row in enumerate(positions):
            ident = row.source.name
            transit = at + timedelta(hours=row.hours_to_transit)
            if row.slew_deg is not None:
                slew = ' / '.join(f'{value:.1f}°' for value in row.slew_deg)
            elif row.elevation_deg <= 0:
                slew = '地平线下'
            else:
                slew = '当前不可达' if route else '—'
            values = (ident, format_ra(row.ra_deg), f'{row.hour_angle_deg / 15:+.2f}',
                      f'{row.az_deg:.1f}°', f'{row.elevation_deg:.1f}°',
                      f'{transit:%m-%d %H:%M}', f'{row.transit_elevation_deg:.1f}°', slew)
            if table.exists(ident):
                table.item(ident, values=values)
                table.move(ident, '', index)
            else:
                table.insert('', index, iid=ident, values=values)
        update_actions()

    def tick():
        nonlocal timer
        if not timestamp.get().strip():
            refresh()
        timer = window.after(2000, tick)

    def cancel_timer(event):
        if event.widget is window:
            window.after_cancel(timer)

    ttk.Button(controls, text='计算 / 刷新', command=refresh).pack(side='left')
    ttk.Button(controls, text='回到实时', command=lambda: (timestamp.delete(0, 'end'), refresh())).pack(side='left')
    footer_status = tk.StringVar(window, value='仅在星图中选中目标，不控制设备。')
    ttk.Label(footer, textvariable=footer_status).pack(side='left')
    ttk.Button(footer, text='打开积分', command=open_integration).pack(side='right')
    locate = ttk.Button(footer, text='在星图选中', command=choose)
    locate.pack(side='right')
    timestamp.bind('<Return>', refresh)
    timestamp.bind('<KeyRelease>', update_actions)
    min_elevation.configure(command=refresh)
    min_elevation.bind('<Return>', refresh)
    sort.bind('<<ComboboxSelected>>', refresh)
    table.bind('<<TreeviewSelect>>', update_actions)
    table.bind('<Double-1>', choose)
    timer = window.after(2000, tick)
    window.bind('<Destroy>', cancel_timer, add='+')
    refresh()
    return window
