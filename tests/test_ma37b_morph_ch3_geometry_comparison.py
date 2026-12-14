"""Offline unit tests for Chapter 3 morphing geometry reconstruction and comparison figures."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'DOE_Calcu_process'))

import plot_ma37b_morph_ch3_geometry_comparison as geom_cmp


@dataclass
class DummyMesh:
    node_ids: np.ndarray
    triangle_ids: np.ndarray
    xyz: np.ndarray
    connectivity: np.ndarray
    region_ids: np.ndarray


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _synthetic_morph_dataset():
    """Create a 12-sample synthetic wing+tail surface dataset following exact 3-DOF kinematics."""
    # Base coordinates: fuselage box (zone 5), right wing (zone 11), left wing (zone 7),
    # right V-tail (zone 12), left V-tail (zone 8)
    base_xyz = np.array([
        # Fuselage (0..3)
        [3.0, 0.0, 0.0], [28.0, 1.2, 0.0], [28.0, -1.2, 0.0], [15.0, 0.0, 1.5],
        # Right outer wing (4..6)
        [15.0, 4.8, -0.5], [21.0, 4.8, -0.5], [18.0, 7.2, -0.5],
        # Left outer wing (7..9)
        [15.0, -4.8, -0.5], [21.0, -4.8, -0.5], [18.0, -7.2, -0.5],
        # Right V-tail (10..12)
        [26.0, 2.0, 1.6], [29.5, 2.0, 1.6], [28.5, 4.1, 3.5],
        # Left V-tail (13..15)
        [26.0, -2.0, 1.6], [29.5, -2.0, 1.6], [28.5, -4.1, 3.5],
    ], dtype=float)
    conn = np.array([
        [1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4],
        [5, 6, 7],
        [8, 9, 10],
        [11, 12, 13],
        [14, 15, 16],
    ], dtype=int)
    regions = np.array([5, 5, 5, 5, 11, 7, 12, 8], dtype=int)
    nids = np.arange(1, len(base_xyz) + 1, dtype=int)
    tids = np.arange(1, len(conn) + 1, dtype=int)

    def deform(sf_deg, hl_mm, tail_deg):
        xyz = base_xyz.copy()
        sf = np.deg2rad(sf_deg)
        hl = hl_mm / 1000.0
        td = np.deg2rad(tail_deg)
        # Right wingtip shears in +X by hl, then rotates around hinge y=4.8, z=-0.5
        p_rw = np.array([15.0, 4.8, -0.5])
        v = xyz[6] - p_rw
        v = v + np.array([hl, 0.0, 0.0])
        xyz[6] = p_rw + _rot_x(sf) @ v
        # Left wingtip mirrors
        p_lw = np.array([15.0, -4.8, -0.5])
        v = xyz[9] - p_lw
        v = v + np.array([hl, 0.0, 0.0])
        xyz[9] = p_lw + _rot_x(-sf) @ v
        # Right/left V-tail tips rotate around tail root hinge
        p_rt = np.array([26.0, 2.0, 1.6])
        xyz[12] = p_rt + _rot_x(td) @ (xyz[12] - p_rt)
        p_lt = np.array([26.0, -2.0, 1.6])
        xyz[15] = p_lt + _rot_x(-td) @ (xyz[15] - p_lt)
        return DummyMesh(nids.copy(), tids.copy(), xyz, conn.copy(), regions.copy())

    samples = [
        [0.0, 0.0, 0.0],
        [-35.0, 0.0, -20.0],
        [35.0, 0.0, 25.0],
        [-20.0, 2500.0, 15.0],
        [25.0, 2500.0, -15.0],
        [10.0, 1200.0, 10.0],
        [-10.0, 1800.0, -10.0],
        [40.0, 2000.0, 30.0],
        [-40.0, 800.0, 20.0],
        [15.0, 300.0, -25.0],
        [-5.0, 2400.0, 5.0],
        [30.0, 1500.0, 28.0],
    ]
    return np.asarray(samples, float), [deform(*s) for s in samples], deform


def _synthetic_handoff():
    machs = [0.6, 1.4, 4.0, 8.0, 12.0]
    pm_xms = [
        (-3.0, 2500.0, 7.53),
        (34.89, 2500.0, 29.86),
        (8.37, 44.3, 6.75),
        (2.61, 16.4, 29.78),
        (4.61, 16.4, 27.03),
    ]
    per_mach_pf = [
        dict(Mach=ma, x_m=dict(m_wing_SF_deg=12.67, m_wing_HL_mm=2499.2, tail_deg=18.93),
             LD=2.0, trim_elevator_deg=-5.0, SM=0.05, J_Ck=0.35, cg_basic_m=[16.5, 0.0, 0.3])
        for ma in machs
    ]
    per_mach_pm = [
        dict(Mach=ma, x_m=dict(m_wing_SF_deg=xm[0], m_wing_HL_mm=xm[1], tail_deg=xm[2]),
             LD=2.1, trim_elevator_deg=-4.0, SM=0.05, J_Ck=0.34, cg_basic_m=[16.5, 0.0, 0.3])
        for ma, xm in zip(machs, pm_xms)
    ]
    return dict(
        shared_hardware=dict(
            baseline_thickness_mm=[7, 7, 7, 5],
            x_w_R_star_m=8.85,
            bare_mass_kg=31718.99,
            total_mass_kg=35718.99,
        ),
        strategies=dict(
            P_F_A_R_star_retuned=dict(K_A=1.0735, J_C=0.3741),
            P_F_R_star_knee=dict(K_A=1.0855, J_C=0.3673, per_mach=per_mach_pf),
            P_M_R_star_knee=dict(K_A=1.0873, J_C=0.3602, per_mach=per_mach_pm),
        ),
    )


class TestCh3MorphGeometryComparison(unittest.TestCase):
    def test_exact_7term_kinematic_reconstruction_and_unseen_accuracy(self):
        params, meshes, deform = _synthetic_morph_dataset()
        model = geom_cmp.fit_kinematic_mesh_model(params, meshes)
        self.assertLess(model['loocv_max_error_mm'], 1e-9)
        for unseen in ([18.5, 1750.0, 22.3], [-27.4, 910.0, -14.2], [34.89, 2500.0, 29.86]):
            xyz, norms = geom_cmp.reconstruct_xyz(model, unseen)
            truth = deform(*unseen).xyz
            self.assertLess(float(np.linalg.norm(xyz - truth, axis=1).max()) * 1000.0, 1e-9)
            self.assertGreater(float(norms.max()), 100.0)

    def test_topology_mismatch_raises(self):
        params, meshes, _ = _synthetic_morph_dataset()
        meshes[2].region_ids[0] = 99
        with self.assertRaises(ValueError):
            geom_cmp.fit_kinematic_mesh_model(params, meshes)

    def test_figure_rendering_and_layout_qa_on_synthetic_meshes(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        params, meshes, _ = _synthetic_morph_dataset()
        model = geom_cmp.fit_kinematic_mesh_model(params, meshes)
        handoff = _synthetic_handoff()
        configs = geom_cmp.extract_target_configs(handoff)
        reconstructed = {}
        for cfg in configs:
            xyz, norms = geom_cmp.reconstruct_xyz(model, cfg['params'])
            reconstructed[cfg['key']] = dict(xyz=xyz, norms_mm=norms)

        with tempfile.TemporaryDirectory() as tmp:
            for fname, builder, check_ov in (
                (geom_cmp.FIGURE_3D, geom_cmp.build_3d_gallery_figure, False),
                (geom_cmp.FIGURE_2D, geom_cmp.build_three_view_overlay_figure, True),
            ):
                fig = builder(model, configs, reconstructed, handoff)
                try:
                    qa = geom_cmp.layout_qa_figure(fig, check_axes_overlaps=check_ov)
                    self.assertEqual(qa['status'], 'PASSED')
                    out = Path(tmp) / fname
                    fig.savefig(out, dpi=150)
                    self.assertTrue(out.is_file() and out.stat().st_size > 5000)
                finally:
                    plt.close(fig)


if __name__ == '__main__':
    unittest.main()
