"""Offline unit tests for exact y=0 Clip-and-Mirror BDF symmetrization."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import BDF

from types import SimpleNamespace

from Nastran.ch5_rt_ase.m6_symmetric_pipeline import _check_ips_matrix_rcond, _dedup_spline_nodes_2d, _mirror_node_lookup
from Nastran.ch5_rt_ase.symmetrize_structure import audit_structure_symmetry, symmetrize_raw_bdf
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.skinless_model import validate_dependencies


def _build_asymmetric_mini_bdf(path: Path) -> None:
    """Create a synthetic asymmetric aircraft BDF covering every MA37B_RT card pattern."""
    m = BDF(debug=False)
    m.add_mat1(1, 70e9, None, 0.33, rho=0.0)
    for pid, t in ((1, 0.004), (2, 0.008), (3, 0.004), (4, 0.007), (5, 0.007),
                   (6, 0.007), (7, 0.004), (8, 0.007), (9, 0.007), (10, 0.007),
                   (11, 0.004), (12, 0.004), (13000012, 0.005), (13000018, 0.005)):
        m.add_pshell(pid, mid1=1, t=t)
    m.add_pbeam(13000005, 1, [0.0, 1.0], ["YES", "YES"], [1e-3, 1e-3], [1e-6, 1e-6], [1e-6, 1e-6], [0.0, 0.0], [1e-6, 1e-6])

    nodes = {
        # Fuselage crossing y=0 asymmetrically
        1: [0.0, -0.8, 0.0],
        2: [0.0, 0.6, 0.0],       # deliberately asymmetric y
        3: [1.0, -0.7, 0.2],
        4: [1.0, 0.9, 0.2],       # deliberately asymmetric y
        5: [2.0, 0.0, -0.3],      # on-plane node
        6: [2.0, 0.0, 0.5],       # on-plane node (vertical web)
        7: [3.0, 0.0, -0.3],      # on-plane node
        # Left & right tail/rudder (asymmetric topology on right side)
        10: [2.0, -0.6, 0.2],
        11: [2.0, -1.5, 0.8],
        12: [3.0, -1.0, 0.5],
        13: [3.0, -1.8, 1.0],
        20: [2.0, 0.6, 0.2],
        21: [2.0, 1.4, 0.8],
        22: [3.0, 1.0, 0.5],
        23: [3.0, 1.9, 1.0],
        24: [2.5, 1.2, 0.6],      # extra asymmetric node on right tail only
        # RBE3 refgrids (2-tier hierarchy: skin -> frame 30/31 -> bulkhead 33)
        30: [2.2, -0.5, 0.3],     # left frame refgrid (tier 1)
        31: [2.2, 0.5, 0.3],      # right frame refgrid (tier 1)
        32: [1.5, 0.0, 0.0],      # centerline refgrid (tier 1)
        33: [2.2, -0.1, 0.5],     # left bulkhead refgrid (tier 2, depends on tier 1!)
        34: [2.2, 0.1, 0.5],      # right bulkhead refgrid (tier 2)
    }
    for nid, xyz in nodes.items():
        m.add_grid(nid, xyz)

    # Crossing CTRIA3 (PID 2)
    m.add_ctria3(1, 2, [1, 2, 3])
    m.add_ctria3(2, 2, [2, 4, 3])
    # Centerline on-plane web CTRIA3 (PID 13000012)
    m.add_ctria3(3, 13000012, [5, 6, 7])
    # Left tail (PID 5) and rudder (PID 11)
    m.add_ctria3(4, 5, [10, 11, 12])
    m.add_ctria3(5, 11, [11, 13, 12])
    # Right tail (PID 9) with extra split triangle (deliberately asymmetric count)
    m.add_ctria3(6, 9, [20, 21, 24])
    m.add_ctria3(7, 9, [21, 22, 24])
    m.add_ctria3(8, 9, [20, 24, 22])
    m.add_ctria3(9, 12, [21, 23, 22])
    # Wing/elevator/aileron minimal placeholders for pair audit
    m.add_ctria3(10, 3, [1, 10, 3])
    m.add_ctria3(11, 7, [2, 20, 4])
    m.add_ctria3(12, 4, [10, 11, 1])
    m.add_ctria3(13, 8, [20, 21, 2])
    m.add_ctria3(14, 6, [3, 10, 5])
    m.add_ctria3(15, 10, [4, 20, 5])
    # Crossing CBEAM + on-plane CBEAM + asymmetric-y left CBEAM
    m.add_cbeam(16, 13000005, [3, 4], [1.0, 0.2, 0.0], g0=None)
    m.add_cbeam(17, 13000005, [5, 6], [1.0, 0.0, 0.0], g0=None)
    m.add_cbeam(18, 13000005, [10, 11], [0.2, 0.7, 0.1], g0=None)
    # NSM=19103 per element
    for eid in range(1, 19):
        m.add_nsm(19103, "ELEMENT", eid, 12.5 if eid <= 15 else 3.5)
    # Zero-mass CONM2 rotational inertia on every node (with asymmetric off-diagonals)
    for nid in nodes:
        m.add_conm2(100 + nid, nid, 0.0, cid=0, X=[0.0, 0.0, 0.0], I=[1e-4, 2e-5, 3e-4, -1e-5, 4e-5, 5e-4])
    # RBE3: tier-1 skin->frame (left spanning across y=0, right asymmetric, centerline asymmetric support)
    m.add_rbe3(201, 30, "123456", [1.0], ["123"], [[10, 11, 12, 4]])
    m.add_rbe3(202, 31, "123456", [1.0], ["123"], [[20, 21, 22, 24]])
    m.add_rbe3(203, 32, "123456", [1.0], ["123"], [[1, 3, 5, 6, 24]])
    # Tier-2 hierarchical RBE3: depends on tier-1 refgrids 30, 31 (right side), 32 (centerline)
    m.add_rbe3(204, 33, "123", [1.0], ["123"], [[30, 32, 31]])
    m.add_rbe3(205, 34, "123", [1.0], ["123"], [[31, 32, 30]])
    m.write_bdf(str(path), size=16, is_double=True, enddata=True)


class SymmetrizeStructureTests(unittest.TestCase):
    def test_clip_and_mirror_enforces_exact_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw.bdf"
            dst = Path(tmp) / "sym.bdf"
            _build_asymmetric_mini_bdf(src)
            audit = symmetrize_raw_bdf(src, dst, keep_side="left")
            self.assertTrue(audit["symmetric_ok"])
            self.assertEqual(audit["crossing_elements"], 0)
            self.assertEqual(audit["rbe3_counts"]["left"], audit["rbe3_counts"]["right"])
            self.assertEqual(audit["tail_root_rbe3_counts"]["left"], audit["tail_root_rbe3_counts"]["right"])
            self.assertLess(audit["abs_y_cg_m"], 1e-12)
            self.assertLess(audit["abs_Ixy_over_Ixx"], 1e-12)
            self.assertLess(audit["abs_Iyz_over_Ixx"], 1e-12)
            self.assertEqual(audit["ill_conditioned_rbe3_count"], 0)
            self.assertGreater(audit["min_rbe3_rcond"], 1e-4)

            sym = read_bdf_no_xref(dst, punch=True)
            validate_dependencies(sym)
            # Global Nastran EID namespace must be strictly disjoint across elements, rigids, masses
            e_ids, r_ids, m_ids = set(sym.elements), set(sym.rigid_elements), set(sym.masses)
            self.assertEqual(len(e_ids) + len(r_ids) + len(m_ids), len(e_ids | r_ids | m_ids))
            # Left/right off-plane beam orientation vectors must keep original y on left and -y on right
            l_beams = [e for e in sym.elements.values() if e.type == "CBEAM" and np.allclose(e.x, [0.2, 0.7, 0.1])]
            r_beams = [e for e in sym.elements.values() if e.type == "CBEAM" and np.allclose(e.x, [0.2, -0.7, 0.1])]
            self.assertEqual(len(l_beams), 1)
            self.assertEqual(len(r_beams), 1)
            self.assertLess(np.mean([sym.nodes[n].xyz[1] for n in l_beams[0].node_ids]), 0.0)
            self.assertGreater(np.mean([sym.nodes[n].xyz[1] for n in r_beams[0].node_ids]), 0.0)
            # On-plane web triangle must be kept once (not duplicated)
            web_tris = [e for e in sym.elements.values() if e.type == "CTRIA3" and e.pid == 13000012]
            self.assertEqual(len(web_tris), 1)
            # Centerline RBE3 support must be mirror-closed
            mid_rbe = [r for r in sym.rigid_elements.values() if abs(sym.nodes[r.refgrid].xyz[1]) < 1e-12]
            self.assertEqual(len(mid_rbe), 1)
            sup_y = sorted(round(float(sym.nodes[g].xyz[1]), 9) for grp in mid_rbe[0].Gijs for g in grp)
            self.assertEqual(sup_y, [-y for y in reversed(sup_y)])
            # Re-audit written file independently
            reaudit = audit_structure_symmetry(sym)
            self.assertTrue(reaudit["symmetric_ok"])

    def test_dedup_spline_nodes_2d_removes_upper_lower_duplicates(self) -> None:
        m = BDF(debug=False)
        # Mirrored horizontal elevator patch with coincident upper/lower skin nodes
        coords = {
            1: [28.0, -1.5, -0.8], 2: [28.0, -1.5, -0.5],
            3: [28.0, -0.5, -0.8], 4: [28.0, -0.5, -0.5],
            5: [30.0, -1.5, -0.8], 6: [30.0, -1.5, -0.5],
            7: [30.0, -0.5, -0.8],
            11: [28.0, 1.5, -0.8], 12: [28.0, 1.5, -0.5],
            13: [28.0, 0.5, -0.8], 14: [28.0, 0.5, -0.5],
            15: [30.0, 1.5, -0.8], 16: [30.0, 1.5, -0.5],
            17: [30.0, 0.5, -0.8],
        }
        for nid, xyz in coords.items():
            m.add_grid(nid, xyz)
        mirror = _mirror_node_lookup(m)
        p1, p4 = np.array([28.0, -1.5, -0.65]), np.array([28.0, 1.5, -0.65])
        left_side = sorted({n if m.nodes[n].xyz[1] <= 1e-6 else mirror[n] for n in coords})
        dedup_left = _dedup_spline_nodes_2d(p1, p4, left_side, m, min_2d_dist=5e-3)
        sym_nodes = sorted(set(dedup_left) | {mirror[n] for n in dedup_left})
        self.assertEqual(len(sym_nodes), 8)
        self.assertEqual({mirror[n] for n in sym_nodes}, set(sym_nodes))
        caero = SimpleNamespace(p1=p1, p4=p4)
        md, rc = _check_ips_matrix_rcond(caero, sym_nodes, m)
        self.assertGreaterEqual(md, 0.99)
        self.assertGreater(rc, 1e-4)


if __name__ == "__main__":
    unittest.main()
