"""Astronomy math for the star chart window (dependency-free).

Conventions:
- Azimuth measured from North, increasing toward East (compass convention,
  matching the chart dial where North is up and East is right).
- Elevation from horizon, positive up.
- All angles in degrees unless a name says otherwise.
- UT datetimes are naive (treated as UTC).

Accuracy targets: sub-arcminute for star coordinate rotation, ~0.01 deg for
the low-precision solar position (Meeus) - ample for antenna pointing.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

# Galactic frame constants (IAU 1958): NGP position and the position angle
# of the galactic center direction on the equatorial sphere.
_NGP_RA = 192.85948
_NGP_DEC = 27.12825
_L_NCP = 122.93192
GALACTIC_CENTER = (266.40500, -28.93600)  # (RA, Dec) of Sgr A*
# Solar motion relative to the Local Standard of Rest (IAU tradition):
# 20 km/s toward the apex at galactic (l, b) = (56.25, +22.99).
SOLAR_APEX_L_DEG = 56.25
SOLAR_APEX_B_DEG = 22.99
SOLAR_MOTION_KMS = 20.0
EARTH_ORBIT_KMS = 29.78
C_KMS = 299792.458
HYDROGEN_LINE_HZ = 1420405751.7   # 21 cm rest frequency


def wrap360(x: float) -> float:
    return x % 360.0


def wrap180(x: float) -> float:
    """Wrap to (-180, 180]."""
    return (x + 180.0) % 360.0 - 180.0


def julian_day(utc_dt: datetime) -> float:
    """Julian Day from a (naive-UTC) datetime."""
    if utc_dt.tzinfo is not None:
        utc_dt = utc_dt.astimezone(timezone.utc).replace(tzinfo=None)
    y, m = utc_dt.year, utc_dt.month
    d = utc_dt.day + (utc_dt.hour + utc_dt.minute / 60.0
                      + (utc_dt.second + utc_dt.microsecond / 1e6) / 3600.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def gmst_deg(jd: float) -> float:
    """Greenwich Mean Sidereal Time in degrees."""
    return wrap360(280.46061837 + 360.98564736629 * (jd - 2451545.0))


def lst_deg(jd: float, lon_east_deg: float) -> float:
    """Local Sidereal Time in degrees for a longitude (east positive)."""
    return wrap360(gmst_deg(jd) + lon_east_deg)


def ra_dec_to_alt_az(ra_deg: float, dec_deg: float, lat_deg: float,
                     lst_deg_value: float) -> tuple[float, float]:
    """Equatorial to horizontal. Returns (azimuth, elevation) in degrees."""
    h = math.radians(wrap180(lst_deg_value - ra_deg))   # hour angle
    dec = math.radians(dec_deg)
    lat = math.radians(lat_deg)
    x_east = -math.cos(dec) * math.sin(h)
    y_north = math.sin(dec) * math.cos(lat) - math.cos(dec) * math.sin(lat) * math.cos(h)
    z_up = math.sin(dec) * math.sin(lat) + math.cos(dec) * math.cos(lat) * math.cos(h)
    el = math.degrees(math.asin(max(-1.0, min(1.0, z_up))))
    az = math.degrees(math.atan2(x_east, y_north)) % 360.0
    return az, el


def alt_az_to_ra_dec(az_deg: float, el_deg: float, lat_deg: float,
                     lst_deg_value: float) -> tuple[float, float]:
    """Horizontal to equatorial (inverse of ra_dec_to_alt_az)."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    lat = math.radians(lat_deg)
    x_east = math.cos(el) * math.sin(az)
    y_north = math.cos(el) * math.cos(az)
    z_up = math.sin(el)
    sin_dec = math.sin(lat) * z_up + math.cos(lat) * y_north
    sin_dec = max(-1.0, min(1.0, sin_dec))
    dec = math.degrees(math.asin(sin_dec))
    cos_dec = math.sqrt(max(1e-12, 1.0 - sin_dec * sin_dec))
    sin_h = -x_east / cos_dec
    cos_h = (z_up * math.cos(lat) - y_north * math.sin(lat)) / cos_dec
    h = math.degrees(math.atan2(sin_h, cos_h))
    return wrap360(lst_deg_value - h), dec


def sun_ra_dec(jd: float) -> tuple[float, float]:
    """Low-precision solar position (Meeus, ~0.01 deg)."""
    n = jd - 2451545.0
    mean_lon = 280.460 + 0.9856474 * n
    mean_anom = math.radians(357.528 + 0.9856003 * n)
    ecl_lon = mean_lon + 1.915 * math.sin(mean_anom) + 0.020 * math.sin(2 * mean_anom)
    obliq = math.radians(23.439 - 0.0000004 * n)
    lam = math.radians(ecl_lon)
    ra = math.degrees(math.atan2(math.cos(obliq) * math.sin(lam), math.cos(lam))) % 360.0
    dec = math.degrees(math.asin(math.sin(obliq) * math.sin(lam)))
    return ra, dec


def galactic_plane_points(step_deg: float = 5.0) -> list[tuple[float, float]]:
    """Sample the galactic equator (b=0) as (RA, Dec) points."""
    out = []
    l = 0.0
    while l < 360.0:
        out.append(galactic_to_equatorial(l, 0.0))
        l += step_deg
    return out


def galactic_to_equatorial(l_deg: float, b_deg: float) -> tuple[float, float]:
    """Galactic (l, b) to equatorial (RA, Dec), IAU 1958 frame."""
    l = math.radians(l_deg)
    b = math.radians(b_deg)
    d_ngp = math.radians(_NGP_DEC)
    l_ncp = math.radians(_L_NCP)
    sin_dec = (math.sin(d_ngp) * math.sin(b)
               + math.cos(d_ngp) * math.cos(b) * math.cos(l_ncp - l))
    sin_dec = max(-1.0, min(1.0, sin_dec))
    dec = math.degrees(math.asin(sin_dec))
    y = math.sin(l_ncp - l) * math.cos(b)
    x = (math.cos(d_ngp) * math.sin(b)
         - math.sin(d_ngp) * math.cos(b) * math.cos(l_ncp - l))
    ra = (_NGP_RA + math.degrees(math.atan2(y, x))) % 360.0
    return ra, dec


def _unit_vector(ra_deg: float, dec_deg: float) -> tuple[float, float, float]:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    return (math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec))


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def equatorial_to_galactic(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    """Equatorial (RA, Dec) to galactic (l, b).

    Vector inverse built on the same frame constants as
    :func:`galactic_to_equatorial` (the pole from ``_NGP_*`` and the l = 0
    direction taken from that function itself), so the round trip is exact.
    """
    v = _unit_vector(ra_deg, dec_deg)
    n = _unit_vector(_NGP_RA, _NGP_DEC)
    g = _unit_vector(*galactic_to_equatorial(0.0, 0.0))
    y = _cross(n, g)
    y_len = math.sqrt(_dot(y, y))
    y = (y[0] / y_len, y[1] / y_len, y[2] / y_len)
    sin_b = max(-1.0, min(1.0, _dot(v, n)))
    b = math.degrees(math.asin(sin_b))
    l = math.degrees(math.atan2(_dot(v, y), _dot(v, g))) % 360.0
    return l, b


def doppler_corrections_kms(ra_deg: float, dec_deg: float, jd: float) -> tuple[float, float, float]:
    """Radial-velocity corrections (receding positive, km/s) converting a
    geocentric measured velocity to the Local Standard of Rest:
    ``v_lsr = v_geo + v_earth + v_sun``.

    ``v_earth`` is Earth's 29.78 km/s orbital motion projected on the line
    of sight (direction: ecliptic longitude of the Sun + 270 deg, the
    Earth's velocity vector, tangential to the Sun line so it vanishes
    toward the Sun itself).  ``v_sun`` is the 20 km/s solar motion toward
    the apex.  Earth's rotation (<0.5 km/s) is neglected.  A source in the
    direction of motion appears blueshifted, so the correction is positive
    there and the expected line frequency shifts *down*.
    """
    d = _unit_vector(ra_deg, dec_deg)
    ra_s, dec_s = sun_ra_dec(jd)
    eps = math.radians(23.4393)
    lam_s = math.atan2(math.sin(math.radians(ra_s)) * math.cos(eps)
                       + math.tan(math.radians(dec_s)) * math.sin(eps),
                       math.cos(math.radians(ra_s)))
    lam_v = lam_s + math.radians(270.0)
    v_e = (math.cos(lam_v), math.sin(lam_v) * math.cos(eps), math.sin(lam_v) * math.sin(eps))
    v_earth = EARTH_ORBIT_KMS * _dot(v_e, d)
    apex = _unit_vector(*galactic_to_equatorial(SOLAR_APEX_L_DEG, SOLAR_APEX_B_DEG))
    v_sun = SOLAR_MOTION_KMS * _dot(apex, d)
    return v_earth + v_sun, v_earth, v_sun


def local_hydrogen_line(ra_deg: float, dec_deg: float, jd: float) -> tuple[float, float, float, float]:
    """Expected observed 21 cm line frequency for zero-LSR-velocity hydrogen
    in the pointed direction.

    Returns ``(f_expected_hz, v_lsr_kms, l_deg, b_deg)``.  Gas with its own
    galactic-rotation velocity shifts the line further; this value anchors
    where local hydrogen should sit.
    """
    v_total, _v_e, _v_s = doppler_corrections_kms(ra_deg, dec_deg, jd)
    l, b = equatorial_to_galactic(ra_deg, dec_deg)
    f = HYDROGEN_LINE_HZ * (1.0 - v_total / C_KMS)
    return f, v_total, l, b
