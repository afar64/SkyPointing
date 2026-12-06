"""Projection math for the draggable sky chart (numpy, no Tk).

Frames:
- equatorial: unit vectors, x toward RA 0, z toward the celestial pole;
- horizon ENU: x east, y north, z up; azimuth from north toward east,
  as in astro_math;
- camera: x screen-right, y screen-up, z along the line of sight, no roll.

Projection is stereographic about the line of sight,
    screen offset = k * (cx, cy) / (1 + cz),   k = (h / 2) / tan(fov / 4),
so the vertical field of view is ``fov`` and wide views stay free of the
edge stretching a gnomonic projection shows.
"""

from __future__ import annotations

import math

import numpy as np

# Equatorial (J2000) -> galactic rotation; its transpose goes back.  Same
# frame as astro_math (NGP 192.85948, +27.12825; l_NCP 122.93192).
_EQ_TO_GAL = np.array([
    [-0.0548755604, -0.8734370902, -0.4838350155],
    [0.4941094279, -0.4448296300, 0.7469822445],
    [-0.8676661490, -0.1980763734, 0.4559837762],
])


def radec_to_vec(ra_deg, dec_deg) -> np.ndarray:
    ra, dec = np.broadcast_arrays(np.radians(np.asarray(ra_deg, dtype=np.float64)),
                                  np.radians(np.asarray(dec_deg, dtype=np.float64)))
    cd = np.cos(dec)
    return np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)], axis=-1)


def galactic_to_vec(l_deg, b_deg) -> np.ndarray:
    """Galactic (l, b) -> equatorial unit vectors."""
    l, b = np.broadcast_arrays(np.radians(np.asarray(l_deg, dtype=np.float64)),
                               np.radians(np.asarray(b_deg, dtype=np.float64)))
    cb = np.cos(b)
    gal = np.stack([cb * np.cos(l), cb * np.sin(l), np.sin(b)], axis=-1)
    return gal @ _EQ_TO_GAL


def vec_to_radec(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    ra = math.degrees(math.atan2(v[1], v[0])) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, float(v[2])))))
    return ra, dec


def horizon_matrix(lat_deg: float, lst_deg: float) -> np.ndarray:
    """3x3 matrix taking equatorial unit vectors to horizon ENU vectors."""
    t, p = math.radians(lst_deg), math.radians(lat_deg)
    st, ct, sp, cp = math.sin(t), math.cos(t), math.sin(p), math.cos(p)
    return np.array([
        [-st, ct, 0.0],
        [-sp * ct, -sp * st, cp],
        [cp * ct, cp * st, sp],
    ])


def azel_to_vec(az_deg, el_deg) -> np.ndarray:
    a, e = np.broadcast_arrays(np.radians(np.asarray(az_deg, dtype=np.float64)),
                               np.radians(np.asarray(el_deg, dtype=np.float64)))
    ce = np.cos(e)
    return np.stack([ce * np.sin(a), ce * np.cos(a), np.sin(e)], axis=-1)


def vec_to_azel(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=np.float64)
    az = math.degrees(math.atan2(v[0], v[1])) % 360.0
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(v[2])))))
    return az, el


def camera_matrix(az0: float, el0: float) -> np.ndarray:
    """Rows: screen right, screen up and line of sight, in ENU."""
    a, e = math.radians(az0), math.radians(el0)
    sa, ca, se, ce = math.sin(a), math.cos(a), math.sin(e), math.cos(e)
    return np.array([
        [ca, -sa, 0.0],
        [-se * sa, -se * ca, ce],
        [ce * sa, ce * ca, se],
    ])


def stereo_scale(fov_deg: float, height: float) -> float:
    return (height / 2.0) / math.tan(math.radians(fov_deg) / 4.0)


def screen_to_camera(x, y, cx: float, cy: float, k: float) -> np.ndarray:
    """Inverse stereographic: screen points -> camera-frame unit vectors."""
    X, Y = np.broadcast_arrays((x - cx) / k, (cy - y) / k)
    r2 = X * X + Y * Y
    return np.stack((2.0 * X, 2.0 * Y, 1.0 - r2), axis=-1) / (1.0 + r2[..., None])


def solve_drag(world, cam_dir, el_prev: float, el_min: float, el_max: float):
    """View (az0, el0) that puts ENU direction ``world`` on camera-frame
    direction ``cam_dir`` (the pointer), with no roll.  Closed form, so long
    drags do not drift.

    Returns (az0, el0, exact).  ``exact`` is False when no roll-free view in
    [el_min, el_max] can reach it (the point is higher above the pointer
    than the zenith allows): then el0 is the nearest reachable elevation and
    az0 still follows the pointer horizontally.  None only if degenerate
    (the pointer ray is straight left or right of the line of sight)."""
    px, py, pz = (float(v) for v in cam_dir)
    wz = float(world[2])
    amp = math.hypot(py, pz)
    if amp < 1e-12:
        return None
    # Elevation: up-component of the pointer ray equals the world's,
    # py*cos(e) + pz*sin(e) = amp*cos(e - phi) = wz.
    phi = math.atan2(pz, py)
    ratio = wz / amp
    exact = abs(ratio) <= 1.0
    d = math.acos(max(-1.0, min(1.0, ratio)))
    lo, hi = math.radians(el_min), math.radians(el_max)
    prev = math.radians(el_prev)
    best = None
    roots = [(c + math.pi) % (2.0 * math.pi) - math.pi for c in (phi + d, phi - d)]
    for cand in roots:
        if -math.pi / 2 <= cand <= math.pi / 2:
            if best is None or abs(cand - prev) < abs(best - prev):
                best = cand
    if best is None:
        # Both roots lie past a pole: clamp to the limit nearest to them,
        # so the view still moves as far as it can.
        exact = False
        best = hi if max(roots, key=abs) > 0 else lo
    e = min(hi, max(lo, best))
    exact = exact and e == best
    # Azimuth: (Ay + i*Ax) = (w + i*px) * exp(i*a), w = pz*cos(e) - py*sin(e).
    w = pz * math.cos(e) - py * math.sin(e)
    a = math.atan2(float(world[0]), float(world[1])) - math.atan2(px, w)
    return math.degrees(a) % 360.0, math.degrees(e), exact


def parallel_circle(el_deg: float, el0: float, cy: float, k: float) -> tuple[float, float]:
    """Screen circle (centre y, radius) of the elevation parallel ``el_deg``
    for a view at elevation ``el0``.  The centre is on the vertical through
    the screen centre.  Valid for el_deg > -el0 (the parallel does not pass
    behind the viewer); the cap el >= el_deg is the inside of the circle."""
    front = math.radians(el_deg - el0)            # through the line of sight
    back = math.radians(180.0 - el_deg - el0)     # over the zenith
    y1 = cy - k * math.tan(front / 2.0)
    y2 = cy - k * math.tan(back / 2.0)
    return (y1 + y2) / 2.0, abs(y1 - y2) / 2.0


def disk_rect_polygon(xc: float, yc: float, r: float, w: float, h: float, n: int = 96):
    """Flat [x0, y0, x1, y1, ...] outline of disk ∩ [0, w] x [0, h], or None."""
    smin = max(0.0, -yc, yc - h)
    if smin >= r:
        return None
    half = math.sqrt(r * r - smin * smin)
    x0, x1 = max(0.0, xc - half), min(w, xc + half)
    if x1 <= x0:
        return None
    xs = np.linspace(x0, x1, n)
    s = np.sqrt(np.maximum(r * r - (xs - xc) ** 2, 0.0))
    top = np.clip(yc - s, 0.0, h)
    bottom = np.clip(yc + s, 0.0, h)
    pts = np.concatenate([np.stack([xs, top], 1), np.stack([xs[::-1], bottom[::-1]], 1)])
    return pts.ravel().tolist()
