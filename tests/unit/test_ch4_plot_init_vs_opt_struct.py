"""Offline unit tests for Nastran/ch4_plot_init_vs_opt_struct.py (no external solvers)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Nastran import ch4_plot_init_vs_opt_struct as mod


def _build_synthetic_wing_mesh(
    *,
    t_wi: float = 7.0,
    t_wo: float = 7.0,
    t_tail: float = 7.0,
    t_wr: float = 5.0,
) -> mod.ShellMeshData:
    """Build a compact symmetric synthetic wing+V-tail shell mesh covering all sizing & fixed PIDs."""
    # Right wing swept + pre-twisted outer skin grid: y in [1.9, 7.2], 24 stations x 6 chord nodes
    ny, nx = 24, 6
    ys = np.linspace(1.9, 7.2, ny)
    coords: list[list[float]] = []
    node_grid = np.zeros((ny, nx), dtype=np.int64)
    idx = 0
    for iy, y in enumerate(ys):
        # Swept leading edge and tapered chord
        x_le = 10.0 + (y - 1.9) * math.tan(math.radians(60.0))
        chord = 10.0 - 1.15 * (y - 1.9)
        # Geometric pre-twist on outer wing (y > 4.8004)
        eta = max(0.0, (y - mod.OUTER_WING_Y_ROOT_M) / (7.2 - mod.OUTER_WING_Y_ROOT_M))
        theta_tw_rad = math.radians(12.0 * (eta ** 2))
        for ix, s in enumerate(np.linspace(0.0, 1.0, nx)):
            x = x_le + s * chord
            # Nose-up pre-twist raises LE relative to TE -> z decreases along +x
            z = -0.5 - (s - 0.5) * chord * math.tan(theta_tw_rad)
            coords.append([x, y, z])
            node_grid[iy, ix] = idx
            idx += 1

    tris: list[tuple[int, int, int]] = []
    pids: list[int] = []
    for iy in range(ny - 1):
        y_mid = 0.5 * (ys[iy] + ys[iy + 1])
        pid = 10 if y_mid < mod.OUTER_WING_Y_ROOT_M else 8
        for ix in range(nx - 1):
            n00 = int(node_grid[iy, ix])
            n10 = int(node_grid[iy + 1, ix])
            n01 = int(node_grid[iy, ix + 1])
            n11 = int(node_grid[iy + 1, ix + 1])
            tris.append((n00, n10, n11))
            pids.append(pid)
            tris.append((n00, n11, n01))
            pids.append(pid)

    # Add synthetic vertical spar web (PID 13000009), rib (13000010), V-tail skin (9), V-tail spar (13000018),
    # rudder (12), fuselage (2), left mirror patch (4, 5, 6) so all component specs exist
    def add_quad(p0, p1, p2, p3, pid_val: int) -> None:
        nonlocal idx
        base = idx
        coords.extend([p0, p1, p2, p3])
        idx += 4
        tris.append((base, base + 1, base + 2))
        pids.append(pid_val)
        tris.append((base, base + 2, base + 3))
        pids.append(pid_val)

    for iy in range(ny - 1):
        y0, y1 = float(ys[iy]), float(ys[iy + 1])
        x0 = 13.0 + (y0 - 1.9) * 1.4
        x1 = 13.0 + (y1 - 1.9) * 1.4
        add_quad([x0, y0, -0.7], [x1, y1, -0.7], [x1, y1, -0.3], [x0, y0, -0.3], 13000009)
    add_quad([14.0, 2.5, -0.7], [16.0, 2.5, -0.7], [16.0, 2.5, -0.3], [14.0, 2.5, -0.3], 13000010)
    add_quad([26.0, 2.2, 1.7], [28.0, 4.0, 3.3], [29.0, 4.0, 3.3], [27.5, 2.2, 1.7], 9)
    add_quad([26.5, 2.3, 1.7], [28.2, 3.9, 3.2], [28.2, 3.9, 3.0], [26.5, 2.3, 1.5], 13000018)
    add_quad([28.0, 2.25, 1.75], [29.5, 4.0, 3.3], [30.2, 4.0, 3.3], [29.0, 2.25, 1.75], 12)
    add_quad([5.0, -1.5, -0.5], [26.0, -1.5, -0.5], [26.0, 1.5, -0.5], [5.0, 1.5, -0.5], 2)
    add_quad([12.0, -4.0, -0.5], [16.0, -4.0, -0.5], [16.0, -2.0, -0.5], [12.0, -2.0, -0.5], 6)
    add_quad([17.0, -7.0, -0.5], [20.0, -7.0, -0.5], [20.0, -5.0, -0.5], [17.0, -5.0, -0.5], 4)
    add_quad([26.0, -4.0, 3.3], [28.0, -2.2, 1.7], [29.0, -2.2, 1.7], [27.5, -4.0, 3.3], 5)

    xyz = np.asarray(coords, dtype=np.float64)
    tri_conn = np.asarray(tris, dtype=np.int64)
    tri_pids = np.asarray(pids, dtype=np.int64)
    p0, p1, p2 = xyz[tri_conn[:, 0]], xyz[tri_conn[:, 1]], xyz[tri_conn[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_centroids = (p0 + p1 + p2) / 3.0

    pid_t = {
        2: 8.0,
        4: t_wo,
        8: t_wo,
        5: t_tail,
        9: t_tail,
        6: t_wi,
        10: t_wi,
        12: 4.0,
        13000009: t_wr,
        13000010: t_wr,
        13000018: 4.0,
    }
    tri_t = np.array([pid_t[int(p)] for p in tri_pids], dtype=np.float64)
    node_ids = np.arange(1, len(xyz) + 1, dtype=np.int64)
    return mod.ShellMeshData(
        node_ids=node_ids,
        node_id_to_idx={int(n): i for i, n in enumerate(node_ids)},
        xyz=xyz,
        tri_eids=np.arange(1, len(tri_conn) + 1, dtype=np.int64),
        tri_pids=tri_pids,
        tri_conn=tri_conn,
        tri_areas=tri_areas,
        tri_centroids=tri_centroids,
        tri_thickness_mm=tri_t,
        pid_thickness_mm=pid_t,
    )


class TestCh4PlotInitVsOptStruct(unittest.TestCase):
    def test_thickness_delta_and_topology_check(self) -> None:
        m_init = _build_synthetic_wing_mesh(t_wi=7.0, t_wo=7.0, t_tail=7.0, t_wr=5.0)
        m_opt = _build_synthetic_wing_mesh(t_wi=5.525, t_wo=3.597, t_tail=4.414, t_wr=3.941)

        diff = mod.verify_same_topology(m_init, m_opt)
        self.assertAlmostEqual(diff, 0.0, places=12)

        dt_mm, grp = mod.compute_thickness_delta(m_init, m_opt)
        self.assertAlmostEqual(grp["wi"]["delta_t_mm"], -1.475, places=3)
        self.assertAlmostEqual(grp["wo"]["delta_t_mm"], -3.403, places=3)
        self.assertAlmostEqual(grp["tail"]["delta_t_mm"], -2.586, places=3)
        self.assertAlmostEqual(grp["wr"]["delta_t_mm"], -1.059, places=3)
        self.assertTrue(np.allclose(dt_mm[m_init.tri_pids == 2], 0.0))

        # Perturbed coordinates must fail closed
        bad_xyz = m_opt.xyz.copy()
        bad_xyz[0, 2] += 0.01
        m_bad = mod.ShellMeshData(**{**m_opt.__dict__, "xyz": bad_xyz})
        with self.assertRaises(ValueError):
            mod.verify_same_topology(m_init, m_bad, coord_tol_m=1e-4)

    def test_spanwise_deflection_and_pure_elastic_twist_recovery(self) -> None:
        mesh = _build_synthetic_wing_mesh()
        xyz = mesh.xyz
        y0 = 1.9
        span = 7.2 - y0

        # Analytical field: rigid root offset + quadratic bending (60 mm tip) + linear washout (-0.30 deg tip)
        disp = np.zeros_like(xyz)
        disp[:, 2] = -0.002  # rigid root shift (must be deducted)
        for i in range(len(xyz)):
            x, y, _ = xyz[i]
            if y < y0 - 1e-6:
                continue
            s = max(0.0, (y - y0) / span)
            x_le = 10.0 + (y - y0) * math.tan(math.radians(60.0))
            chord = 10.0 - 1.15 * (y - y0)
            x_mid = x_le + 0.5 * chord
            w_bend = 0.060 * (s ** 2)
            # Negative washout twist theta(y) = -0.30 * s deg => dw/dx = -tan(theta) > 0
            tw_rad = math.radians(-0.30 * s)
            disp[i, 2] += w_bend + (x - x_mid) * (-math.tan(tw_rad))

        prof = mod.extract_spanwise_deflection_and_twist(mesh, disp, n_bins=18, side="right")
        self.assertGreaterEqual(len(prof["y_m"]), 14)
        # Check root near zero and tip accurate despite 60 deg sweep & 12 deg geometric pre-twist
        self.assertLess(abs(prof["w_mm"][0]), 1.5)
        self.assertLess(abs(prof["twist_deg"][0]), 0.03)
        y_last = float(prof["y_m"][-1])
        s_last = (y_last - y0) / span
        self.assertAlmostEqual(float(prof["w_mm"][-1]), 60.0 * (s_last ** 2), delta=1.5)
        self.assertAlmostEqual(float(prof["twist_deg"][-1]), -0.30 * s_last, delta=0.025)

    def test_component_and_spanwise_stress_stats(self) -> None:
        mesh = _build_synthetic_wing_mesh()
        vm = np.where(mesh.tri_pids == 13000009, 120.0, 45.0)
        stats = mod.compute_component_stress_stats(mesh, vm, sigma_allow_mpa=233.33)
        by_key = {r["key"]: r for r in stats}
        self.assertAlmostEqual(by_key["wr_spar"]["p995_aw_mpa"], 120.0, places=4)
        self.assertAlmostEqual(by_key["wo"]["p995_aw_mpa"], 45.0, places=4)

        sp = mod.extract_spanwise_stress_profile(mesh, vm, pids=[13000009], n_bins=10, side="right")
        self.assertTrue(len(sp["y_m"]) >= 5)
        self.assertTrue(np.allclose(sp["vm_p95_mpa"], 120.0))

    def test_modal_hook_missing_cli_and_idempotent_manifest(self) -> None:
        mesh = _build_synthetic_wing_mesh()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            hook = mod.load_sol103_modal_hook(tdp / "nonexistent.op2", mesh)
            self.assertFalse(hook["available"])

            manifest = tdp / "文件说明.txt"
            manifest.write_text("existing line\n", encoding="utf-8")
            mod._update_file_manifest(tdp, dpi=300)
            first = manifest.read_text(encoding="utf-8")
            mod._update_file_manifest(tdp, dpi=300)
            second = manifest.read_text(encoding="utf-8")
            self.assertEqual(first, second)
            self.assertIn(mod.FIG1_STEM, second)
            self.assertIn(mod.FIG2_STEM, second)
            self.assertIn(mod.SUMMARY_JSON_NAME, second)

        ap = mod.build_arg_parser()
        args = ap.parse_args(["--mach", "4.0", "--disp-scale", "15", "--vm-vmax", "160", "--dpi", "200", "--skip-modal-hook"])
        self.assertEqual(args.mach, 4.0)
        self.assertEqual(args.disp_scale, 15.0)
        self.assertEqual(args.vm_vmax, 160.0)
        self.assertEqual(args.dpi, 200)
        self.assertTrue(args.skip_modal_hook)

    def test_layout_qa_composite_detects_text_overlap(self) -> None:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3))
        try:
            ax.plot([0, 1], [0, 1], label="A")
            ax.legend(loc="upper left")
            qa_ok = mod.layout_qa_composite_figure(fig, check_text_overlaps=True)
            self.assertEqual(qa_ok["status"], "PASSED")

            # Deliberately place two overlapping text annotations
            ax.text(0.5, 0.5, "Overlap Text One")
            ax.text(0.51, 0.51, "Overlap Text Two")
            with self.assertRaises(ValueError):
                mod.layout_qa_composite_figure(fig, check_text_overlaps=True)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
