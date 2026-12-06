"""Sky chart geometry: frames, projection, drag solver, sky gradient shapes."""

import math
import unittest

import numpy as np

import astro_math as am
import sky_projection as sp


class FrameTest(unittest.TestCase):
    def test_horizon_matrix_matches_astro_math(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            ra, dec = rng.uniform(0, 360), rng.uniform(-89, 89)
            lat, lst = rng.uniform(-80, 80), rng.uniform(0, 360)
            az, el = sp.vec_to_azel(sp.horizon_matrix(lat, lst) @ sp.radec_to_vec(ra, dec))
            az_ref, el_ref = am.ra_dec_to_alt_az(ra, dec, lat, lst)
            self.assertAlmostEqual(el, el_ref, places=6)
            if abs(el_ref) < 89.0:          # azimuth is undefined at the zenith
                self.assertAlmostEqual(am.wrap180(az - az_ref), 0.0, places=5)

    def test_galactic_centre_and_pole(self):
        ra, dec = sp.vec_to_radec(sp.galactic_to_vec(0.0, 0.0))
        self.assertAlmostEqual(ra, 266.405, delta=0.01)
        self.assertAlmostEqual(dec, -28.936, delta=0.01)
        ra, dec = sp.vec_to_radec(sp.galactic_to_vec(0.0, 90.0))
        self.assertAlmostEqual(ra, 192.859, delta=0.01)
        self.assertAlmostEqual(dec, 27.128, delta=0.01)

    def test_azel_round_trip_broadcasts(self):
        az = np.array([0.0, 90.0, 225.0])
        v = sp.azel_to_vec(az, 30.0)
        self.assertEqual(v.shape, (3, 3))
        for row, a in zip(v, az):
            back_az, back_el = sp.vec_to_azel(row)
            self.assertAlmostEqual(back_az, a, places=9)
            self.assertAlmostEqual(back_el, 30.0, places=9)

    def test_camera_looks_along_view(self):
        m = sp.camera_matrix(123.0, 40.0)
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(m @ sp.azel_to_vec(123.0, 40.0), [0, 0, 1], atol=1e-12)
        # No roll: screen-right stays horizontal.
        self.assertAlmostEqual(m[0, 2], 0.0, places=12)


def _project(world, az0, el0, cx, cy, k):
    cam = sp.camera_matrix(az0, el0) @ world
    return cx + k * cam[0] / (1 + cam[2]), cy - k * cam[1] / (1 + cam[2])


class DragTest(unittest.TestCase):
    cx, cy, k = 960.0, 600.0, sp.stereo_scale(75.0, 1200.0)

    def test_screen_to_camera_inverts_projection(self):
        for x, y in ((960, 600), (100, 50), (1800, 1150)):
            v = sp.screen_to_camera(x, y, self.cx, self.cy, self.k)
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12)
            px = self.cx + self.k * v[0] / (1 + v[2])
            py = self.cy - self.k * v[1] / (1 + v[2])
            self.assertAlmostEqual(px, x, places=6)
            self.assertAlmostEqual(py, y, places=6)

    def test_exact_solutions_put_point_under_pointer(self):
        rng = np.random.default_rng(7)
        exact = 0
        for _ in range(300):
            az0, el0 = rng.uniform(0, 360), rng.uniform(5, 80)
            x0, y0 = rng.uniform(0, 1920), rng.uniform(0, 1200)
            world = sp.camera_matrix(az0, el0).T @ sp.screen_to_camera(x0, y0, self.cx, self.cy, self.k)
            x1, y1 = x0 + rng.uniform(-300, 300), y0 + rng.uniform(-300, 300)
            sol = sp.solve_drag(world, sp.screen_to_camera(x1, y1, self.cx, self.cy, self.k),
                                el0, 0.5, 89.0)
            if sol is None or not sol[2]:
                continue
            exact += 1
            px, py = _project(world, sol[0], sol[1], self.cx, self.cy, self.k)
            self.assertAlmostEqual(px, x1, delta=1e-6)
            self.assertAlmostEqual(py, y1, delta=1e-6)
            self.assertTrue(0.5 <= sol[1] <= 89.0)
        self.assertGreater(exact, 150)

    def test_unreachable_drag_is_clamped(self):
        # The zenith is above the screen centre for every view below it, so
        # dragging it below the centre cannot be done exactly.
        world = sp.azel_to_vec(0.0, 90.0)
        sol = sp.solve_drag(world, sp.screen_to_camera(960, 900, self.cx, self.cy, self.k),
                            30.0, 0.5, 89.0)
        self.assertIsNotNone(sol)
        self.assertFalse(sol[2])
        self.assertTrue(0.5 <= sol[1] <= 89.0)


class SkyShapeTest(unittest.TestCase):
    def test_parallel_circle_passes_through_projected_points(self):
        cx, cy, k, el0 = 960.0, 600.0, 700.0, 25.0
        for el in (0.0, 10.0, 40.0, 70.0):
            yc, r = sp.parallel_circle(el, el0, cy, k)
            for az in (0.0, 30.0, 150.0):
                cam = sp.camera_matrix(0.0, el0) @ sp.azel_to_vec(az, el)
                if cam[2] <= -0.9:
                    continue
                x = cx + k * cam[0] / (1 + cam[2])
                y = cy - k * cam[1] / (1 + cam[2])
                self.assertAlmostEqual(math.hypot(x - cx, y - yc), r, delta=1e-6 * r)

    def test_disk_rect_polygon(self):
        self.assertIsNone(sp.disk_rect_polygon(-500, -500, 100, 800, 600))
        pts = np.array(sp.disk_rect_polygon(400, 300, 1000, 800, 600)).reshape(-1, 2)
        self.assertTrue((pts[:, 0] >= -1e-9).all() and (pts[:, 0] <= 800 + 1e-9).all())
        self.assertTrue((pts[:, 1] >= -1e-9).all() and (pts[:, 1] <= 600 + 1e-9).all())
        pts = np.array(sp.disk_rect_polygon(400, 300, 100, 800, 600)).reshape(-1, 2)
        np.testing.assert_allclose(np.hypot(pts[:, 0] - 400, pts[:, 1] - 300), 100, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
