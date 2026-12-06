"""Known-value tests for astro_math (no hardware, no network)."""
import sys
import unittest
from datetime import datetime

import astro_math as am

LAT = 25.3183   # Guilin
LON = 110.4089


class AstroMathTest(unittest.TestCase):
    def test_julian_day(self):
        # J2000.0 epoch
        self.assertAlmostEqual(am.julian_day(datetime(2000, 1, 1, 12)), 2451545.0, places=5)
        # 2026-01-01 00:00 UT = 2451545.0 + 9496.5 days (26 a incl. 7 leap days - 12 h)
        self.assertAlmostEqual(am.julian_day(datetime(2026, 1, 1)), 2461041.5, places=4)
        # Seconds count as seconds (30 s = 30/86400 day).
        self.assertAlmostEqual(am.julian_day(datetime(2000, 1, 1, 12, 0, 30)) - 2451545.0,
                               30.0 / 86400.0, places=8)

    def test_gmst_j2000(self):
        # GMST at 2000-01-01 12:00 UT = 18h41m50.55s = 280.46 deg
        self.assertAlmostEqual(am.gmst_deg(2451545.0), 280.46061837, places=3)

    def test_meridian_culmination(self):
        # When LST == RA the object culminates. For dec < lat it passes south
        # of the zenith (az = 180); for dec > lat it passes north (az = 0).
        # Elevation at upper culmination = 90 - |lat - dec|.
        for dec in (-40.0, 0.0, 10.0, 40.0):
            az, el = am.ra_dec_to_alt_az(120.0, dec, LAT, 120.0)
            expect_az = 180.0 if dec < LAT else 0.0
            self.assertAlmostEqual(az, expect_az, places=6, msg=f"dec={dec}")
            self.assertAlmostEqual(el, 90.0 - abs(LAT - dec), places=6, msg=f"dec={dec}")

    def test_polaris_rough_altitude(self):
        # Polaris (dec ~ 89.34) elevation from latitude ~ 89.34 - small term;
        # elevation should be close to the latitude regardless of LST.
        for lst in (0.0, 90.0, 200.0):
            _, el = am.ra_dec_to_alt_az(37.0, 89.34, LAT, lst)
            self.assertGreater(el, LAT - 1.5, msg=f"lst={lst}")
            self.assertLess(el, 90.0, msg=f"lst={lst}")

    def test_round_trip(self):
        lst = 213.7
        for ra in (0.0, 45.5, 190.2, 350.0):
            for dec in (-60.0, -10.0, 5.0, 55.0):
                az, el = am.ra_dec_to_alt_az(ra, dec, LAT, lst)
                if el < 0:  # below horizon conversions stay valid mathematically
                    continue
                ra2, dec2 = am.alt_az_to_ra_dec(az, el, LAT, lst)
                self.assertAlmostEqual((ra2 - ra + 180) % 360 - 180, 0.0, places=6,
                                       msg=f"ra={ra} dec={dec}")
                self.assertAlmostEqual(dec2, dec, places=6, msg=f"ra={ra} dec={dec}")

    def test_sun_equinox(self):
        # At the 2026 vernal equinox (2026-03-20 14:46 UTC) the Sun's Dec ~ 0
        # and RA ~ 0.
        jd = am.julian_day(datetime(2026, 3, 20, 14, 46))
        ra, dec = am.sun_ra_dec(jd)
        self.assertLess(abs(dec), 0.25, msg=f"dec={dec}")
        self.assertLess(abs((ra - 0.0 + 180) % 360 - 180), 1.0, msg=f"ra={ra}")

    def test_sun_solstice(self):
        # 2026 solstice: Sun Dec ~= +23.44
        jd = am.julian_day(datetime(2026, 6, 21, 8, 24))
        _, dec = am.sun_ra_dec(jd)
        self.assertAlmostEqual(dec, 23.43, delta=0.15)

    def test_galactic_anchors(self):
        ra, dec = am.galactic_to_equatorial(0.0, 0.0)
        self.assertAlmostEqual(ra, am.GALACTIC_CENTER[0], places=1)
        self.assertAlmostEqual(dec, am.GALACTIC_CENTER[1], places=1)
        ra, dec = am.galactic_to_equatorial(122.93192, 90.0)
        self.assertAlmostEqual(ra, 192.85948, places=1)
        self.assertAlmostEqual(dec, 27.12825, places=1)

    def test_galactic_center_alt_az_roundtrip(self):
        # Galactic center through the full chain: RA/Dec -> Alt/Az -> RA/Dec
        jd = am.julian_day(datetime(2026, 11, 5, 12, 0))
        lst = am.lst_deg(jd, LON)
        ra, dec = am.GALACTIC_CENTER
        az, el = am.ra_dec_to_alt_az(ra, dec, LAT, lst)
        ra2, dec2 = am.alt_az_to_ra_dec(az, el, LAT, lst)
        self.assertAlmostEqual((ra2 - ra + 180) % 360 - 180, 0.0, places=5)
        self.assertAlmostEqual(dec2, dec, places=5)


class GalacticAndDopplerTest(unittest.TestCase):
    JD = 2460676.5  # 2026-05-01 00:00 UT, an arbitrary fixed epoch

    def test_galactic_roundtrip_exact(self):
        for l, b in ((0, 0), (90, 0), (180, 0), (270, 0), (45, 30), (300, -20),
                     (0, 88), (122.9, 5.5)):
            ra, dec = am.galactic_to_equatorial(l, b)
            l2, b2 = am.equatorial_to_galactic(ra, dec)
            self.assertAlmostEqual((l2 - l + 180) % 360 - 180, 0.0, places=6, msg=f"l={l}")
            self.assertAlmostEqual(b2, b, places=6, msg=f"b={b}")

    def test_galactic_center_maps_to_zero(self):
        l, b = am.equatorial_to_galactic(*am.GALACTIC_CENTER)
        self.assertAlmostEqual((l + 180) % 360 - 180, 0.0, delta=0.5)
        self.assertAlmostEqual(b, 0.0, delta=0.5)

    def test_sun_motion_at_apex_is_full_twenty(self):
        ra, dec = am.galactic_to_equatorial(am.SOLAR_APEX_L_DEG, am.SOLAR_APEX_B_DEG)
        _v, _ve, vs = am.doppler_corrections_kms(ra, dec, self.JD)
        self.assertAlmostEqual(vs, am.SOLAR_MOTION_KMS, delta=0.05)

    def test_earth_term_vanishes_toward_the_sun(self):
        ra, dec = am.sun_ra_dec(self.JD)
        _v, ve, _vs = am.doppler_corrections_kms(ra, dec, self.JD)
        self.assertAlmostEqual(abs(ve), 0.0, delta=1.0,
                               msg="Earth velocity is tangential to the Sun line")

    def test_correction_bounds(self):
        for ra in (0.0, 90.0, 200.0, 300.0):
            for dec in (-80.0, 0.0, 60.0):
                v, ve, vs = am.doppler_corrections_kms(ra, dec, self.JD)
                self.assertLessEqual(abs(ve), am.EARTH_ORBIT_KMS + 1e-6)
                self.assertLessEqual(abs(vs), am.SOLAR_MOTION_KMS + 1e-6)
                self.assertLessEqual(abs(v), am.EARTH_ORBIT_KMS + am.SOLAR_MOTION_KMS + 1e-6)

    def test_expected_line_matches_doppler(self):
        ra, dec = 200.0, 30.0
        v, _ve, _vs = am.doppler_corrections_kms(ra, dec, self.JD)
        f, v2, _l, _b = am.local_hydrogen_line(ra, dec, self.JD)
        self.assertAlmostEqual(v2, v, delta=1e-9)
        self.assertAlmostEqual(f, am.HYDROGEN_LINE_HZ * (1.0 - v / am.C_KMS), delta=1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
