"""Physical direction tests; synthetic mounts are not hardware measurements."""

import json
import math
import unittest

import numpy as np

import pointing_model as pm


def direction(az, el):
    a, e = np.radians([az, el])
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def sky_angles(v):
    return (math.degrees(math.atan2(v[1], v[0])) % 360,
            math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))))


def mounted_direction(pan, tilt, az_sign=1, el_sign=1, offset=21):
    # Independent synthetic base: yaw 37 deg, north/east tilt 2/-3 deg.
    x, y, z = np.radians([2, -3, 37])
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return sky_angles(rz @ ry @ rx @ direction(az_sign * pan, el_sign * tilt + offset))


def samples(az_sign=1, el_sign=1, offset=21):
    return [dict(pan=p, tilt=t, az=mounted_direction(p, t, az_sign, el_sign, offset)[0],
                 el=mounted_direction(p, t, az_sign, el_sign, offset)[1], label=str(i))
            for i, (p, t) in enumerate([(5, 5), (65, 35), (125, 65), (195, 20), (255, 55), (315, 40)])]


class PointingModelTests(unittest.TestCase):
    def legacy(self):
        return dict(pan_c=106.26, tilt_c=28.75, az_c=51.810127367759605,
                    el_c=85.32516925840255, az_sign=1, el_sign=1)

    def test_legacy_over_zenith_is_a_real_sky_direction(self):
        az, el = pm.forward(self.legacy(), 152.13, 45.8)
        self.assertAlmostEqual(az, 277.6801273677596)
        self.assertAlmostEqual(el, 77.62483074159745)

    def test_inverse_can_use_the_reachable_over_zenith_branch(self):
        cal = self.legacy()
        pan, tilt = pm.inverse(cal, 277.6801273677596, 77.62483074159745,
                               reference=(152.13, 45.8), tilt_limits=(0, 90))
        self.assertAlmostEqual(pan, 152.13)
        self.assertAlmostEqual(tilt, 45.8)

    def test_ordinary_legacy_mapping_and_encoder_wrap_still_work(self):
        cal = dict(pan_c=100, tilt_c=2, az_c=120, el_c=10, az_sign=1, el_sign=1)
        np.testing.assert_allclose(pm.inverse(cal, 120, 6), (100, 358), atol=1e-10)
        np.testing.assert_allclose(pm.forward(cal, 100, 358), (120, 6), atol=1e-10)

    def test_zenith_inverse_keeps_pan_when_it_is_undefined(self):
        cal = dict(pan_c=0, tilt_c=0, az_c=0, el_c=0)
        pan, tilt = pm.inverse(cal, 0, 90, reference=(231, 80), tilt_limits=(0, 90))
        self.assertAlmostEqual(pan, 231)
        self.assertAlmostEqual(tilt, 90)

    def test_model_corrects_base_tilt_and_tilt_zero_at_unseen_points(self):
        for az_sign, el_sign, offset in [(1, 1, 21), (-1, 1, 21), (1, -1, 75), (-1, -1, 75), (1, 1, 56.5)]:
            with self.subTest(signs=(az_sign, el_sign), offset=offset):
                model = pm.fit(samples(az_sign, el_sign, offset), az_sign, el_sign)
                # Serialize before evaluation: stored model must be sufficient.
                cal = dict(az_sign=az_sign, el_sign=el_sign,
                           pointing_model=json.loads(json.dumps(model)))
                for pan, tilt in [(32, 17), (148, 28), (290, 12)]:
                    predicted = pm.forward(cal, pan, tilt)
                    expected = mounted_direction(pan, tilt, az_sign, el_sign, offset)
                    self.assertLess(pm.separation(*predicted, *expected), .001)
                    recovered = pm.inverse(cal, *expected, reference=(pan + 1, tilt + 1), tilt_limits=(0, 90))
                    np.testing.assert_allclose(recovered, (pan, tilt), atol=.002)

    def test_fit_refuses_insufficient_or_degenerate_directions(self):
        for points in [samples()[:2], [dict(pan=10, tilt=t, az=20, el=t) for t in (10, 20, 30, 40)]]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                pm.fit(points)

    def test_constant_tilt_ring_does_not_enable_a_globally_ambiguous_fit(self):
        points = [dict(pan=p, tilt=5, az=(p+35) % 360, el=12) for p in (0, 90, 180, 270)]
        with self.assertRaisesRegex(ValueError, '分布|仰角|俯仰'):
            pm.fit(points)

    def test_two_opposite_meridians_do_not_determine_a_unique_global_model(self):
        points = [dict(pan=p, tilt=t, az=(p+35) % 360, el=t+7)
                  for p, t in [(0,5),(0,20),(180,5),(180,20)]]
        with self.assertRaisesRegex(ValueError, '分布|唯一|二义'):
            pm.fit(points)

    def test_fit_refuses_a_badly_aligned_sample_instead_of_hiding_it(self):
        points = samples()
        # Use a low-elevation point: azimuth near zenith is poorly defined.
        points[0]['az'] += 30
        with self.assertRaisesRegex(ValueError, '残差|误差'):
            pm.fit(points)

    def test_invalid_or_wrong_sign_persisted_model_is_not_used(self):
        model = pm.fit(samples())
        self.assertIsNotNone(pm.valid_model(model, 1, 1))
        self.assertIsNone(pm.valid_model(model, -1, 1))
        model['rotation'][0][0] = 9
        self.assertIsNone(pm.valid_model(model, 1, 1))

    def test_audit_does_not_call_single_point_calibration_verified(self):
        result = pm.audit(dict(pan_c=10, tilt_c=20, az_c=30, el_c=40,
                               az_sign=1, el_sign=1,
                               calibration_samples=[], validation_samples=[]))
        self.assertEqual(result['level'], 'single_point')
        self.assertTrue(any('单点零偏' in issue for issue in result['issues']))

    def test_audit_requires_held_out_points_and_reports_coverage(self):
        calibration = [dict(pan=p, tilt=t, az=mounted_direction(p, t)[0],
                            el=mounted_direction(p, t)[1], label=str(i))
                       for i, (p, t) in enumerate(
                           [(5, 5), (55, 35), (105, 65), (155, 20),
                            (205, 50), (255, 10), (305, 45), (350, 70)])]
        validation = [dict(pan=p, tilt=t, az=mounted_direction(p, t)[0],
                          el=mounted_direction(p, t)[1], label=f'v{i}')
                     for i, (p, t) in enumerate(
                         [(30, 25), (130, 45), (230, 60), (325, 15)])]
        model = pm.fit(calibration)
        result = pm.audit(dict(az_sign=1, el_sign=1, pointing_model=model,
                               calibration_samples=calibration,
                               validation_samples=validation))
        self.assertEqual(result['level'], 'validated')
        self.assertEqual(result['calibration_count'], 8)
        self.assertEqual(result['validation_count'], 4)
        self.assertLess(result['validation_rms_deg'], 0.01)
        self.assertGreater(result['coverage']['pan_span_deg'], 300)

    def test_audit_rejects_clustered_independent_validation_points(self):
        calibration = [dict(pan=p, tilt=t, az=mounted_direction(p, t)[0],
                            el=mounted_direction(p, t)[1])
                       for p, t in [(5, 5), (55, 35), (105, 65), (155, 20),
                                    (205, 50), (255, 10), (305, 45), (350, 70)]]
        validation = [dict(pan=p, tilt=t, az=mounted_direction(p, t)[0],
                           el=mounted_direction(p, t)[1])
                      for p, t in [(5, 25), (15, 30), (25, 35), (35, 40)]]
        model = pm.fit(calibration)
        result = pm.audit(dict(az_sign=1, el_sign=1, pointing_model=model,
                               calibration_samples=calibration,
                               validation_samples=validation))
        self.assertEqual(result['level'], 'needs_review')
        self.assertTrue(any('验证' in issue and '覆盖' in issue for issue in result['issues']))

    def test_finite_and_sky_coordinate_validation(self):
        for az, el in [(float('nan'), 30), (20, 100), (float('inf'), 40)]:
            with self.subTest(az=az, el=el), self.assertRaises(ValueError):
                pm.inverse(self.legacy(), az, el)

    def test_unreachable_tilt_is_reported_without_a_motion_command(self):
        with self.assertRaisesRegex(ValueError, '行程|范围|不可达'):
            pm.inverse(self.legacy(), 20, 10, reference=(100, 20), tilt_limits=(0, 90))


if __name__ == '__main__':
    unittest.main()
