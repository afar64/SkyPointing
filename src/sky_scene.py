"""Sky content for the sky chart, precomputed once as numpy arrays.

Stars and constellation figures come from star_data (d3-celestial /
Hipparcos), constellation names from sky_data.  The Milky Way is a smooth
procedural band in galactic coordinates (wider and brighter toward the
galactic centre), not survey data: it shows where the plane lies, which is
what hydrogen-line pointing needs.
"""

from __future__ import annotations

import math

import numpy as np

import astro_math as am
import sky_projection as sp
from sky_data import CONSTELLATIONS
from star_data import CONSTELLATION_LINES, STARS

# Chinese names for bright stars (keys match star_data names verbatim).
CN_STAR_NAMES = {
    'Sirius': '天狼星', 'Canopus': '老人星', 'Arcturus': '大角星', 'Rigil Kentaurus': '南门二',
    'Vega': '织女一', 'Capella': '五车二', 'Rigel': '参宿七', 'Procyon': '南河三',
    'Achernar': '水委一', 'Betelgeuse': '参宿四', 'Hadar': '马腹一', 'Acrux': '十字架二',
    'Altair': '河鼓二', 'Aldebaran': '毕宿五', 'Spica': '角宿一', 'Antares': '心宿二',
    'Pollux': '北河三', 'Mimosa': '十字架三', 'Deneb': '天津四', 'Fomalhaut': '北落师门',
    'Regulus': '轩辕十四', 'Adhara': '弧矢七', 'Bellatrix': '参宿五', 'Elnath': '五车五',
    'Castor': '北河二', 'Gacrux': '十字架一', 'Shaula': '尾宿八', 'Alnilam': '参宿二',
    'Alnitak': '参宿一', 'Mintaka': '参宿三', 'Mirfak': '天船三', 'Polaris': '北极星',
    'Dubhe': '天枢', 'Merak': '天璇', 'Phecda': '天玑', 'Megrez': '天权', 'Alioth': '玉衡',
    'Mizar': '开阳', 'Alkaid': '摇光', 'Alphecca': '贯索四', 'Albireo': '辇道增七',
    'Algol': '大陵五', 'Alcyone': '昴宿六', 'Alphard': '星宿一', 'Denebola': '五帝座一',
    'Hamal': '娄宿三', 'Diphda': '土司空', 'Nunki': '斗宿四', 'Kaus Australis': '箕宿三',
    'Sadr': '天津一', 'Enif': '危宿三', 'Scheat': '室宿二', 'Markab': '室宿一',
    'Kochab': '北极二', 'Pherkad': '北极一', 'Tarazed': '河鼓三', 'Mirach': '奎宿九',
    'Alhena': '井宿三', 'Menkalinan': '五车三', 'Eltanin': '天棓四', 'Algieba': '轩辕十二',
}

_BV_STOPS = [(-0.33, (155, 176, 255)), (-0.15, (170, 191, 255)), (0.00, (202, 215, 255)),
             (0.30, (229, 232, 255)), (0.58, (255, 244, 234)), (0.81, (255, 210, 161)),
             (1.40, (255, 180, 110)), (2.00, (255, 150, 90))]

LINE_STEP_DEG = 2.5     # constellation / plane polylines are subdivided to this


def bv_to_rgb(bv) -> tuple[int, int, int]:
    if bv is None:
        return (232, 243, 255)
    if bv <= _BV_STOPS[0][0]:
        return _BV_STOPS[0][1]
    for (x0, c0), (x1, c1) in zip(_BV_STOPS, _BV_STOPS[1:]):
        if bv <= x1:
            t = (bv - x0) / (x1 - x0)
            return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))
    return _BV_STOPS[-1][1]


def _subdivide(vecs: np.ndarray, step_deg: float) -> np.ndarray:
    """Insert points along each great-circle segment so none exceeds step."""
    out = [vecs[0]]
    for a, b in zip(vecs[:-1], vecs[1:]):
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))
        n = max(1, int(math.ceil(ang / step_deg)))
        for t in np.linspace(0.0, 1.0, n + 1)[1:]:
            v = a * (1.0 - t) + b * t
            out.append(v / np.linalg.norm(v))
    return np.asarray(out)


def _polylines(polys) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate polylines; ``starts`` marks the first point of each."""
    pts, starts = [], []
    for poly in polys:
        if len(poly) < 2:
            continue
        starts.append(len(pts))
        pts.extend(_subdivide(poly, LINE_STEP_DEG))
    begin = np.zeros(len(pts), dtype=bool)
    begin[starts] = True
    return np.asarray(pts), begin


class Catalog:
    """Everything drawn on the sky chart, as equatorial unit vectors."""

    def __init__(self) -> None:
        order = sorted(range(len(STARS)), key=lambda i: STARS[i][2])  # bright first
        stars = [STARS[i] for i in order]
        self.star_vec = sp.radec_to_vec([s[0] % 360.0 for s in stars], [s[1] for s in stars])
        self.star_ra = np.array([s[0] % 360.0 for s in stars])
        self.star_dec = np.array([s[1] for s in stars])
        self.star_mag = np.array([s[2] for s in stars], dtype=np.float64)
        self.star_rgb = np.array([bv_to_rgb(s[3]) for s in stars], dtype=np.float64)
        self.star_name = [s[4] or "" for s in stars]
        self.star_label = [CN_STAR_NAMES.get(s[4], "") for s in stars]

        self.line_vec, self.line_begin = _polylines(
            [sp.radec_to_vec([p[0] % 360.0 for p in poly], [p[1] for p in poly])
             for poly in CONSTELLATION_LINES]
        )
        self.con_vec = sp.radec_to_vec([c[1] for c in CONSTELLATIONS], [c[2] for c in CONSTELLATIONS])
        self.con_ra = np.array([c[1] for c in CONSTELLATIONS])
        self.con_dec = np.array([c[2] for c in CONSTELLATIONS])
        self.con_name = [c[4] for c in CONSTELLATIONS]
        self.con_en = [c[3] for c in CONSTELLATIONS]

        plane = sp.galactic_to_vec(np.arange(0.0, 360.0 + 1e-9, 2.0), 0.0)
        self.plane_vec, self.plane_begin = _polylines([plane])
        # Equatorial grid, highlighted on the chart: RA meridians every 2 h
        # and declination circles every 30 deg.  The celestial equator gets
        # its own polyline so the chart can draw it brighter.
        ra_meridians = []
        for ra in np.arange(0.0, 360.0, 30.0):
            decs = np.arange(-84.0, 84.0 + 1e-9, 4.0)
            ra_meridians.append(sp.radec_to_vec(np.full(decs.size, ra), decs))
        dec_circles = []
        for dec in np.arange(-60.0, 60.0 + 1e-9, 30.0):
            ras = np.arange(0.0, 360.0 + 1e-9, 4.0)
            dec_circles.append(sp.radec_to_vec(ras, np.full(ras.size, dec)))
        self.grid_vec, self.grid_begin = _polylines(ra_meridians + dec_circles)
        self.equator_vec, self.equator_begin = _polylines(
            [sp.radec_to_vec(np.arange(0.0, 360.0 + 1e-9, 4.0), 0.0)]
        )
        self.gc_vec = sp.radec_to_vec(*am.GALACTIC_CENTER)
        self.gc_radec = am.GALACTIC_CENTER
        self.mw_layers = _milky_way_layers()


# Milky Way band: (half-width scale, brightness 0..1).  Outer layers first.
_MW_LAYERS = ((1.0, 0.22), (0.62, 0.42), (0.32, 0.70))
_MW_L_STEP = 6.0


def _mw_half_width(l_deg: np.ndarray) -> np.ndarray:
    """Band half-width in degrees: ~16 deg toward the bulge, ~6 deg opposite."""
    c = np.cos(np.radians(l_deg))
    bulge = np.exp(-((((l_deg + 180.0) % 360.0) - 180.0) / 28.0) ** 2)
    return 9.0 + 3.0 * c + 7.0 * bulge


def _mw_brightness(l_deg: float) -> float:
    """0.55 (anticentre) .. 1.0 (Sagittarius / Scorpius)."""
    return 0.55 + 0.45 * math.exp(-((((l_deg + 180.0) % 360.0) - 180.0) / 60.0) ** 2)


def _milky_way_layers():
    """List of layers; each layer is a list of (vertices (n,3), brightness)."""
    layers = []
    for scale, glow in _MW_LAYERS:
        patches = []
        for l0 in np.arange(0.0, 360.0, _MW_L_STEP):
            ls = np.linspace(l0, l0 + _MW_L_STEP, 4)
            hw = _mw_half_width(ls) * scale
            upper = sp.galactic_to_vec(ls, hw)
            lower = sp.galactic_to_vec(ls[::-1], -hw[::-1])
            # Short vertical sides; the long edges are already ~2 deg apart.
            right = sp.galactic_to_vec(np.full(5, ls[-1]), np.linspace(hw[-1], -hw[-1], 5))[1:-1]
            left = sp.galactic_to_vec(np.full(5, ls[0]), np.linspace(-hw[0], hw[0], 5))[1:-1]
            ring = np.concatenate([upper, right, lower, left])
            patches.append((ring, glow * _mw_brightness(l0 + _MW_L_STEP / 2)))
        layers.append(patches)
    return layers


_CATALOG: Catalog | None = None


def catalog() -> Catalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = Catalog()
    return _CATALOG
