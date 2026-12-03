import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"DOE_Calcu_process"))
import ma37b_lowar_fastpanel_beta as hybrid
import build_max37b_aero_coefficients as model


class HybridBetaTests(unittest.TestCase):
    def test_force_axes_round_trip(self):
        wind = [.6, .05, -.03]
        alpha, beta = math.radians(8.2), math.radians(5)
        body = model.wind_to_frd(wind, alpha, beta)
        np.testing.assert_allclose(hybrid.wind_from_frd(body, alpha, beta), wind, atol=1e-14)

    def test_increment_removes_fp_bias_and_uses_radians_and_frd_signs(self):
        alpha = 8.2
        wind = [.6, .05, -.03]
        baseline = [*wind, *model.wind_to_frd(wind, math.radians(alpha), 0), .01, -.02, .03]
        fp0 = dict(CFx=1., CFy=.1, CFz=2., CMx=-.4, CMy=3., CMz=.7)
        fp5 = dict(CFx=5., CFy=.12, CFz=6., CMx=-.37, CMy=7., CMz=.66)
        slopes, mixed = hybrid.combined_beta(baseline, fp0, fp5, alpha)
        h = math.radians(5)
        np.testing.assert_allclose([slopes[i] for i in (4, 6, 8)], [.02/h, -.03/h, .04/h], atol=1e-14)
        for index in (0, 3, 5, 7):
            self.assertEqual(mixed[index], baseline[index])
        self.assertAlmostEqual(mixed[4], baseline[4]+.02)
        np.testing.assert_allclose(model.wind_to_frd(mixed[:3], math.radians(alpha), h), mixed[3:6], atol=1e-14)

    def test_wake_strips_follow_their_own_surface_vertices(self):
        setup = "Wake Nodes:\n4\n0 0 0\n1 0 0\n0 1 0\n1 1 0\nWake Tris:\n0\n"
        source = np.array([[0., 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
        target = source+np.array([[.1, .2, .3], [.4, .5, .6], [0., 0., 0.]])
        original = source.copy()
        text, movement = hybrid.mapped_wakes(setup, source, target)
        rows = text.splitlines()
        wake = np.array([r.split() for r in rows[2:6]], float)
        np.testing.assert_allclose(wake[0], target[0])
        np.testing.assert_allclose(wake[2], target[1])
        np.testing.assert_allclose(wake[1]-wake[0], [1., 0., 0.])
        np.testing.assert_allclose(wake[3]-wake[2], [1., 0., 0.])
        np.testing.assert_array_equal(source, original)
        self.assertGreater(movement, 0)

    def test_detached_reference_wake_is_rejected(self):
        setup = "Wake Nodes:\n2\n10 0 0\n11 0 0\nWake Tris:\n0\n"
        source = np.array([[0., 0., 0.], [0., 1., 0.], [-1., 0., 0.]])
        with self.assertRaisesRegex(ValueError, "锚点未唯一匹配"):
            hybrid.mapped_wakes(setup, source, source)

    def test_axis_replacement_handles_multiline_values(self):
        text = "Angle of Attack\n3\n0 5\n10\nAngle of SideSlip\n3\n0 2 5\nControl Surfaces\n0\n"
        text = hybrid.replace_axis(text, "Angle of Attack", [8.2])
        text = hybrid.replace_axis(text, "Angle of SideSlip", [0., 5.])
        self.assertEqual(text, "Angle of Attack\n1\n8.199999999999999\nAngle of SideSlip\n2\n0 5\nControl Surfaces\n0\n")


if __name__ == "__main__":
    unittest.main()
