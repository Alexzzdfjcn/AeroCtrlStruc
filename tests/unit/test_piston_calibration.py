"""Offline unit tests for Fluent-calibrated wing/V-tail local piston unsteady operator."""
from __future__ import annotations

import unittest

import numpy as np

from Nastran.ch5_rt_ase.piston_unsteady import (
    apply_fluent_piston_calibration,
    unsteady_piston,
)


def _synthetic_symmetric_piston():
    components = ["l_wing", "r_wing", "l_aileron", "r_aileron", "elev", "l_tail", "r_tail", "l_rudder", "r_rudder"]
    n_box = len(components)
    centers = np.array([
        [14.0, -3.0, 0.0],
        [14.0,  3.0, 0.0],
        [16.0, -4.0, 0.0],
        [16.0,  4.0, 0.0],
        [17.0,  0.0, 0.0],
        [18.0, -2.0, 1.0],
        [18.0,  2.0, 1.0],
        [19.0, -2.2, 1.2],
        [19.0,  2.2, 1.2],
    ], dtype=float)
    normals = np.array([
        [0.0,  0.0, 1.0],
        [0.0,  0.0, 1.0],
        [0.0,  0.0, 1.0],
        [0.0,  0.0, 1.0],
        [0.0,  0.0, 1.0],
        [0.0,  0.5, 0.8660254],
        [0.0, -0.5, 0.8660254],
        [0.0,  0.5, 0.8660254],
        [0.0, -0.5, 0.8660254],
    ], dtype=float)
    areas = np.array([10.0, 10.0, 2.0, 2.0, 3.0, 4.0, 4.0, 1.5, 1.5], dtype=float)
    dcp = np.full(n_box, 3.0, dtype=float)
    h = np.zeros((n_box, 18), dtype=float)
    h[:, 2] = normals[:, 2]
    h[:, 1] = normals[:, 1]
    h[:, 3] = np.array([-3.0, 3.0, -4.0, 4.0, 0.0, -2.0, 2.0, -2.2, 2.2]) * normals[:, 2]
    h[:, 4] = -(centers[:, 0] - 15.0) * normals[:, 2]
    h[:, 5] = (centers[:, 0] - 15.0) * normals[:, 1]
    # Add 2 simple symmetric/antisymmetric elastic modes
    h[:, 6] = np.array([1.0, 1.0, 0.5, 0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
    h[:, 7] = np.array([-0.1, 0.1, -0.2, 0.2, 0.0, -1.0, 1.0, -1.2, 1.2])
    alpha = np.zeros((n_box, 21), dtype=float)
    alpha[:, 4] = normals[:, 2]
    alpha[:, 5] = -normals[:, 1]
    alpha[:, 6:18] = 0.2 * h[:, 6:18]
    # Controls: [elev, ail, rudder] (antisymmetric rudder slopes yield nonzero yaw moment on mirrored V-tail)
    alpha[4, 18] = 1.0
    alpha[2, 19] = -1.0
    alpha[3, 19] = 1.0
    alpha[7, 20] = 1.0
    alpha[8, 20] = -1.0
    q_phys = (h.T * (dcp * areas)[None, :]) @ alpha
    static = {"h_all": h, "alpha_all": alpha, "dcp_net_da": dcp, "Q_phys": q_phys}
    return static, components, centers, normals, areas


class PistonCalibrationTests(unittest.TestCase):
    def test_calibration_matches_moments_and_preserves_physics(self) -> None:
        static, comps, centers, normals, areas = _synthetic_symmetric_piston()
        qbar = 6000.0
        m_pis = qbar * static["Q_phys"][3:6, 18:21]
        m_flu = m_pis.copy()
        m_flu[1, 0] *= 0.48
        m_flu[0, 1] *= 0.46
        m_flu[2, 2] *= 0.075
        m_flu[0, 2] *= 0.05

        cal, info = apply_fluent_piston_calibration(static, comps, areas, qbar, m_flu)
        self.assertAlmostEqual(info["k_wing"], 0.47, places=12)
        self.assertAlmostEqual(info["k_vtail"], 0.075, places=12)
        self.assertAlmostEqual(info["calibrated_piston_over_fluent"]["dr_Mz"], 1.0, places=12)
        # Mirror symmetry preserved between L/R panel pairs
        for li, ri in ((0, 1), (2, 3), (5, 6), (7, 8)):
            self.assertAlmostEqual(cal["dcp_net_da"][li], cal["dcp_net_da"][ri], places=15)

        q0 = unsteady_piston(cal, centers, normals, areas, [0.0], 8.0, 10.0)[0].real
        self.assertLess(np.max(np.abs(q0[:, :21] - cal["Q_phys"])), 1e-12)
        self.assertLess(np.max(np.abs(q0[:, 21] - q0[:, 4])), 1e-12)

        q1 = unsteady_piston(cal, centers, normals, areas, [0.25], 8.0, 10.0)[0]
        diss = -q1[:, :18].imag / 0.25
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(0.5 * (diss + diss.T)))), -1e-12)


if __name__ == "__main__":
    unittest.main()
