"""Mean J2000/date precession using ERFA's existing SOFA-derived implementation.

This matches the App's mean-sidereal horizontal model. It does not introduce
atmospheric refraction, nutation or optical plate-solving corrections.
"""
from datetime import timezone
import math
import erfa
import numpy as np


def j2000_to_date_matrix(at):
    if at.tzinfo is None:
        raise ValueError('坐标变换需要带时区的UTC时间')
    at=at.astimezone(timezone.utc)
    utc=erfa.dtf2d('UTC',at.year,at.month,at.day,at.hour,at.minute,at.second+at.microsecond/1e6)
    tt=erfa.taitt(*erfa.utctai(*utc))
    return erfa.pmat76(*tt)


def _rotate(ra,dec,matrix):
    if not all(math.isfinite(v) for v in (ra,dec)) or not 0<=ra<360 or not -90<=dec<=90:
        raise ValueError('赤经须0～360°（不含360），赤纬须-90～90°')
    vector=erfa.s2c(math.radians(ra),math.radians(dec))
    lon,lat=erfa.c2s(np.asarray(matrix)@vector)
    return math.degrees(lon)%360.,math.degrees(lat)


def j2000_to_date(ra,dec,at):
    return _rotate(ra,dec,j2000_to_date_matrix(at))


def date_to_j2000(ra,dec,at):
    return _rotate(ra,dec,j2000_to_date_matrix(at).T)
