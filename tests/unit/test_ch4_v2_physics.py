"""Offline unit tests for Ch4 v2 physics upgrades: symmetry, frame stations, Fluent piston calibration, 2.5g physical loads, and stress recovery."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.ch4_aero_static import (
    AEROS_FRD_RCSID,
    VTAIL_COMPONENTS,
    build_maneuver_nodal_forces,
    build_symmetric_aero_model_for_case,
    compute_ch4_fluent_caero_interference,
    compute_ch4_fluent_piston_calibration,
    compute_piston_theory_static_q,
    extract_sol144_2p5g_nodal_forces,
    load_ch3_fluent_rigid_aero,
    parse_sol101_stress_and_tip,
    parse_sol144_aerof_box_forces,
    prepare_sol144_2p5g_load_deck,
    solve_maneuver_2p5g_trim,
    summarize_fluent_12zone_wall_forces,
    symmetrize_nodal_forces,
    transfer_rigid_aero_21_to_cg,
)
from Nastran.ch4_config import (
    BASE_KNEE_MSH,
    CH3_SURROGATES_MAT,
    CH4_OUTPUT_ROOT,
    CH4_V2_OUTPUT_ROOT,
    FLIGHT_CONDITIONS_V2,
    FLUENT_16_CSV,
    MASS_NS_KG,
)
from Nastran.ch4_structure import (
    build_symmetric_ch4_structure,
    list_symmetric_fuselage_frame_stations,
    mirror_node_lookup,
)
from Nastran.ch4_v2_diagnostics import (
    replay_legacy_maneuver_load_diagnostics,
    weighted_percentile,
)
from Nastran.pynastran_adapter import read_bdf_no_xref


def _build_asymmetric_aircraft_bdf(path: Path, *, nsm_frozen: bool = True) -> None:
    """Create a synthetic asymmetric aircraft BDF with fuselage frames (bulkhead + ring), wing/tail skins, RBE3s, and all 4 sizing groups."""
    m = BDF(debug=False)
    rho = 0.0 if nsm_frozen else 2700.0
    m.add_mat1(1, 70e9, None, 0.33, rho=rho)
    # 12 skin PIDs + wingroot web PIDs (13000009/13000010) + centerline web (13000012)
    for pid, t in (
        (1, 0.004), (2, 0.008), (3, 0.004), (4, 0.007), (5, 0.007),
        (6, 0.007), (7, 0.004), (8, 0.007), (9, 0.007), (10, 0.007),
        (11, 0.004), (12, 0.004), (13000009, 0.005), (13000010, 0.005), (13000012, 0.005),
    ):
        m.add_pshell(pid, mid1=1, t=t)
    for bpid in (13000005, 13000007):
        m.add_pbeam(bpid, 1, [0.0, 1.0], ["YES", "YES"], [1e-3, 1e-3], [1e-6, 1e-6], [1e-6, 1e-6], [0.0, 0.0], [1e-6, 1e-6])

    # Two transverse fuselage frames in [6.0, 11.5] m:
    # - x = 6.6136 m: primary bulkhead frame (PID 13000005) with 8 direct independent nodes
    # - x = 8.4574 m: ring frame (PID 13000005) whose 8 CBEAM ring nodes are RBE3 refgrids tied to fuselage skin nodes!
    # Plus one aft frame at x = 25.854 m for SOL 144 3-2-1 SUPORT1 testing
    nodes: dict[int, list[float]] = {}
    nid = 1

    def add_ring(x: float, r_y: float, r_z: float) -> list[int]:
        nonlocal nid
        pts = [
            [x, 0.0, -r_z],
            [x, -r_y, -0.5 * r_z],
            [x, -r_y, 0.5 * r_z],
            [x, 0.0, r_z],
            [x, r_y, 0.5 * r_z],
            [x, r_y, -0.5 * r_z],
        ]
        ids = []
        for p in pts:
            nodes[nid] = p
            ids.append(nid)
            nid += 1
        return ids

    f1 = add_ring(6.6136, 1.2, 0.8)   # bulkhead direct indep nodes (6 nodes, rank 6)
    f2_skin_a = add_ring(8.2574, 1.25, 0.85)  # skin ring fore of frame 2
    f2_skin_b = add_ring(8.6574, 1.25, 0.85)  # skin ring aft of frame 2
    f2_beam = add_ring(8.4574, 1.20, 0.80)    # frame 2 CBEAM nodes (will be RBE3 refgrids!)
    f3 = add_ring(25.854, 1.1, 0.7)           # aft primary frame for SOL 144 SUPORT1

    # Add slightly asymmetric right-side skin perturbation that symmetrization will replace cleanly
    # Wing & tail & elev & rudder nodes (left side defines exact symmetric geometry)
    # Inner wing (PID 6/10): y in [-3.5, -1.2], x in [12, 18]
    # Outer wing (PID 4/8): y in [-7.2, -3.5], x in [15, 21]
    # Aileron (PID 3/7), Tail (PID 5/9), Rudder (PID 11/12), Elev (PID 1)
    def add_pt(xyz: list[float]) -> int:
        nonlocal nid
        nodes[nid] = xyz
        nid += 1
        return nid - 1

    # Left wing inner & outer & aileron
    lw_r_le = add_pt([12.0, -1.2, 0.0])
    lw_r_te = add_pt([18.0, -1.2, 0.0])
    lw_m_le = add_pt([15.0, -3.5, 0.0])
    lw_m_te = add_pt([19.5, -3.5, 0.0])
    lw_t_le = add_pt([18.0, -7.2, -0.2])
    lw_t_te = add_pt([21.5, -7.2, -0.1])
    la_te = add_pt([20.2, -3.5, 0.0])
    # Left tail & rudder
    lt_r_le = add_pt([23.0, -1.1, 0.2])
    lt_r_te = add_pt([26.5, -1.1, 0.2])
    lt_t_le = add_pt([26.0, -3.5, 1.6])
    lt_t_te = add_pt([28.5, -3.5, 1.6])
    lr_te = add_pt([29.3, -3.5, 1.6])
    # Centerline & elevator
    el_l_le = add_pt([27.0, -1.0, -0.2])
    el_l_te = add_pt([28.5, -1.0, -0.2])
    el_c_le = add_pt([27.0, 0.0, -0.2])
    el_c_te = add_pt([28.5, 0.0, -0.2])
    el_r_le = add_pt([27.0, 1.0, -0.2])
    el_r_te = add_pt([28.5, 1.0, -0.2])
    # Right side deliberately perturbed asymmetrically in y
    rw_r_le = add_pt([12.0, 1.2, 0.0])
    rw_r_te = add_pt([18.0, 1.2, 0.0])
    rw_m_le = add_pt([15.0, 3.6, 0.0])   # asymmetric!
    rw_m_te = add_pt([19.5, 3.6, 0.0])
    rw_t_le = add_pt([18.0, 7.1, -0.2])  # asymmetric!
    rw_t_te = add_pt([21.5, 7.1, -0.1])
    ra_te = add_pt([20.2, 3.6, 0.0])
    rt_r_le = add_pt([23.0, 1.1, 0.2])
    rt_r_te = add_pt([26.5, 1.1, 0.2])
    rt_t_le = add_pt([26.0, 3.4, 1.6])   # asymmetric!
    rt_t_te = add_pt([28.5, 3.4, 1.6])
    rr_te = add_pt([29.3, 3.4, 1.6])
    # Wing root internal webs (PID 13000009, 13000010)
    wr_l_z = add_pt([15.0, -1.2, 0.6])
    wr_r_z = add_pt([15.0, 1.2, 0.6])

    for k, xyz in nodes.items():
        m.add_grid(k, xyz)

    eid = 1

    def add_tri(pid: int, n1: int, n2: int, n3: int) -> None:
        nonlocal eid
        m.add_ctria3(eid, pid, [n1, n2, n3])
        eid += 1

    def add_beam_ring(ring: list[int], pid: int) -> None:
        nonlocal eid
        for a, b in zip(ring, ring[1:] + ring[:1]):
            m.add_cbeam(eid, pid, [a, b], [1.0, 0.0, 0.0], g0=None)
            eid += 1

    # Frame CBEAM rings
    add_beam_ring(f1, 13000005)
    add_beam_ring(f2_beam, 13000005)
    add_beam_ring(f3, 13000005)
    # Fuselage skin (PID 2) connecting rings
    for rA, rB in ((f1, f2_skin_a), (f2_skin_a, f2_skin_b), (f2_skin_b, f3)):
        for i in range(len(rA)):
            j = (i + 1) % len(rA)
            add_tri(2, rA[i], rA[j], rB[i])
            add_tri(2, rA[j], rB[j], rB[i])

    # Lifting-surface skins (all 11 surfaces + root webs)
    add_tri(6, lw_r_le, lw_r_te, lw_m_le)
    add_tri(6, lw_r_te, lw_m_te, lw_m_le)
    add_tri(4, lw_m_le, lw_m_te, lw_t_le)
    add_tri(4, lw_m_te, lw_t_te, lw_t_le)
    add_tri(3, lw_r_te, la_te, lw_m_te)
    add_tri(5, lt_r_le, lt_r_te, lt_t_le)
    add_tri(5, lt_r_te, lt_t_te, lt_t_le)
    add_tri(11, lt_r_te, lr_te, lt_t_te)
    add_tri(1, el_l_le, el_c_le, el_l_te)
    add_tri(1, el_c_le, el_c_te, el_l_te)
    add_tri(1, el_c_le, el_r_le, el_c_te)
    add_tri(1, el_r_le, el_r_te, el_c_te)

    add_tri(10, rw_r_le, rw_m_le, rw_r_te)
    add_tri(10, rw_r_te, rw_m_le, rw_m_te)
    add_tri(8, rw_m_le, rw_t_le, rw_m_te)
    add_tri(8, rw_m_te, rw_t_le, rw_t_te)
    add_tri(7, rw_r_te, rw_m_te, ra_te)
    add_tri(9, rt_r_le, rt_t_le, rt_r_te)
    add_tri(9, rt_r_te, rt_t_le, rt_t_te)
    add_tri(12, rt_r_te, rt_t_te, rr_te)

    add_tri(13000009, lw_r_le, lw_r_te, wr_l_z)
    add_tri(13000010, rw_r_le, wr_r_z, rw_r_te)
    # On-plane centerline keel web
    add_tri(13000012, f1[0], f1[3], f2_skin_a[0])

    # Tie EVERY node of frame 2 ring (f2_beam) to adjacent independent fuselage skin nodes via RBE3!
    rbe_eid = eid + 100
    for idx_n, bn in enumerate(f2_beam):
        prev_i = (idx_n - 1) % len(f2_skin_a)
        next_i = (idx_n + 1) % len(f2_skin_a)
        sup = sorted({f2_skin_a[idx_n], f2_skin_b[idx_n], f2_skin_a[prev_i], f2_skin_b[next_i]})
        m.add_rbe3(rbe_eid, bn, "123456", [1.0], ["123"], [sup])
        rbe_eid += 1

    from pyNastran.bdf.case_control_deck import CaseControlDeck

    if nsm_frozen:
        for e_k, elem in m.elements.items():
            val = 2700.0 * float(m.properties[elem.pid].t) if elem.type == "CTRIA3" else 2700.0 * 1e-3
            m.add_nsm(19103, "ELEMENT", int(e_k), val)
        conm_eid = rbe_eid + 100
        for nk in sorted(m.nodes):
            m.add_conm2(conm_eid, nk, 0.0, cid=0, X=[0.0, 0.0, 0.0], I=[1e-4, 0.0, 1e-4, 0.0, 0.0, 1e-4])
            conm_eid += 1
        m.case_control_deck = CaseControlDeck(["ECHO = NONE", "NSM = 19103"])
    else:
        m.case_control_deck = CaseControlDeck(["ECHO = NONE"])
    m.sol = 103
    m.write_bdf(str(path), size=16, is_double=True, enddata=True)


def _build_synthetic_symmetric_aero_cache() -> dict[str, np.ndarray]:
    """Build a strictly y=0 mirror-symmetric 11-surface CAERO cache for offline physics tests."""
    rows = [
        ("l_wing",    [14.0, -2.5, 0.0], [0.0, 0.0, 1.0], 18.0, [0.0, 0.0, 0.0]),
        ("r_wing",    [14.0,  2.5, 0.0], [0.0, 0.0, 1.0], 18.0, [0.0, 0.0, 0.0]),
        ("l_m_wing",  [18.0, -5.5, -0.1], [0.0, 0.0, 1.0], 12.0, [0.0, 0.0, 0.0]),
        ("r_m_wing",  [18.0,  5.5, -0.1], [0.0, 0.0, 1.0], 12.0, [0.0, 0.0, 0.0]),
        ("l_aileron", [19.5, -4.5, 0.0], [0.0, 0.0, 1.0],  3.5, [0.0, -1.0, 0.0]),
        ("r_aileron", [19.5,  4.5, 0.0], [0.0, 0.0, 1.0],  3.5, [0.0,  1.0, 0.0]),
        ("elev",      [27.8, -0.5, -0.2], [0.0, 0.0, 1.0],  4.0, [1.0, 0.0, 0.0]),
        ("elev",      [27.8,  0.5, -0.2], [0.0, 0.0, 1.0],  4.0, [1.0, 0.0, 0.0]),
        ("l_tail",    [25.5, -2.2, 1.0], [0.0,  0.5, 0.8660254], 4.5, [0.0, 0.0, 0.0]),
        ("r_tail",    [25.5,  2.2, 1.0], [0.0, -0.5, 0.8660254], 4.5, [0.0, 0.0, 0.0]),
        ("l_rudder",  [27.8, -2.6, 1.3], [0.0,  0.5, 0.8660254], 1.8, [0.0, 0.0, -1.0]),
        ("r_rudder",  [27.8,  2.6, 1.3], [0.0, -0.5, 0.8660254], 1.8, [0.0, 0.0,  1.0]),
    ]
    comps = np.asarray([r[0] for r in rows])
    centers = np.asarray([r[1] for r in rows], dtype=float)
    normals = np.asarray([r[2] for r in rows], dtype=float)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    areas = np.asarray([r[3] for r in rows], dtype=float)
    d1 = np.asarray([r[4] for r in rows], dtype=float)
    return {
        "box_ids": np.arange(21000001, 21000001 + len(rows), dtype=int),
        "centers": centers,
        "normals": normals,
        "areas": areas,
        "components": comps,
        "D1JE_dlm": d1,
        "D1JE_z51": d1,
    }


class TestCh4V2Physics(unittest.TestCase):

    def test_weighted_percentile_exactness(self) -> None:
        # 100 tiny elements at 200 MPa (area=0.0001) + 100 large elements at 50 MPa (area=1.0)
        vals = np.array([50.0] * 100 + [200.0] * 100)
        areas = np.array([1.0] * 100 + [1e-4] * 100)
        p95_unw = float(np.percentile(vals, 95.0))
        p95_aw = weighted_percentile(vals, areas, 95.0)
        self.assertGreater(p95_unw, 190.0)
        # 99.99% of total area is at 50 MPa, so area-weighted p95 must stay strictly at 50 MPa
        self.assertAlmostEqual(p95_aw, 50.0, places=6)
        # Equal weights match uniform order statistics closely
        u = np.linspace(0.0, 100.0, 1001)
        self.assertAlmostEqual(weighted_percentile(u, np.ones_like(u), 99.5), 99.5, places=1)

    def test_build_symmetric_ch4_structure_and_real_frame_stations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for label, nsm_frozen in (("nsm19103", True), ("rho2700", False)):
                raw = td / f"raw_{label}.bdf"
                _build_asymmetric_aircraft_bdf(raw, nsm_frozen=nsm_frozen)
                cache_raw = td / f"sym_raw_{label}.bdf"
                # Mount directly on the RBE3-linked ring frame x = 8.4574 m!
                res = build_symmetric_ch4_structure(
                    raw,
                    {"wi": 0.80, "wo": 0.65, "tail": 0.90, "wr": 1.20},
                    8.4574,
                    td / f"out_{label}.bdf",
                    symmetric_raw_bdf_cache=cache_raw,
                )
                self.assertTrue(res["uses_nsm_19103"])
                self.assertTrue(res["symmetry_audit"]["symmetric_ok"])
                self.assertEqual(
                    res["symmetry_audit"]["rbe3_counts"]["left"],
                    res["symmetry_audit"]["rbe3_counts"]["right"],
                )
                self.assertEqual(res["symmetry_audit"]["crossing_elements"], 0)
                self.assertLess(abs(res["mass_properties"]["cg_total_basic_m"][1]), 1e-12)
                self.assertEqual(res["mount"]["support_frames_x_m"], [8.4574])
                self.assertEqual(res["mount"]["support_kinds"], ["ring_frame_skin_rbe3"])
                self.assertTrue(res["mount"]["support_mirror_closed"])
                # Verify both real frames (bulkhead 6.6136 + ring frame 8.4574) are listed cleanly
                stations = list_symmetric_fuselage_frame_stations(cache_raw)
                xs = [s["x_m"] for s in stations]
                self.assertEqual(xs, [6.6136, 8.4574])
                self.assertTrue(all(s["mirror_closed"] for s in stations))
                self.assertEqual([s["support_kind"] for s in stations], ["bulkhead_direct", "ring_frame_skin_rbe3"])

                # Verify cached reuse on second mount (bulkhead 6.6136 m)
                res2 = build_symmetric_ch4_structure(
                    raw,
                    {"wi": 1.0, "wo": 1.0, "tail": 1.0, "wr": 1.0},
                    6.6136,
                    td / f"out_{label}_bh.bdf",
                    symmetric_raw_bdf_cache=cache_raw,
                )
                self.assertTrue(res2["symmetry_audit"]["reused_symmetric_raw"])
                self.assertEqual(res2["mount"]["support_frames_x_m"], [6.6136])
                self.assertEqual(res2["mount"]["support_kinds"], ["bulkhead_direct"])
                self.assertLess(abs(res2["mass_properties"]["cg_total_basic_m"][1]), 1e-12)

    def test_fluent_piston_calibration_matches_moments_and_preserves_legacy_default(self) -> None:
        cache = _build_synthetic_symmetric_aero_cache()
        centers, normals, areas, comps, d1 = (
            cache["centers"], cache["normals"], cache["areas"], cache["components"], cache["D1JE_z51"]
        )
        skin_xyz = centers.copy()
        phi_skin = np.zeros((len(skin_xyz), 3, 2), dtype=float)
        phi_skin[:, 2, 0] = (skin_xyz[:, 1] / 5.0) ** 2
        phi_skin[:, 2, 1] = skin_xyz[:, 1] / 5.0
        cg = np.array([16.5, 0.0, 0.25], dtype=float)
        qbar = 6000.0
        a_ref = math.radians(20.0)

        # Legacy default (uncalibrated) returns scalar dcp_net_da
        raw = compute_piston_theory_static_q(
            centers, normals, areas, comps, phi_skin, skin_xyz, cg, d1,
            mach=8.0, alpha_ref_rad=a_ref,
        )
        self.assertIsInstance(raw["dcp_net_da"], float)
        self.assertFalse(raw["calibration"]["calibrated"])

        # Synthetic Fluent target moments: wing scaled 0.62, V-tail scaled 0.11
        m_pis = qbar * raw["Q_phys"][3:6, -3:]
        m_flu = m_pis.copy()
        m_flu[1, 0] *= 0.64
        m_flu[0, 1] *= 0.60
        m_flu[2, 2] *= 0.11
        cal = compute_piston_theory_static_q(
            centers, normals, areas, comps, phi_skin, skin_xyz, cg, d1,
            mach=8.0, alpha_ref_rad=a_ref, fluent_moment_3x3=m_flu, qbar_pa=qbar,
        )
        self.assertTrue(cal["calibration"]["calibrated"])
        self.assertAlmostEqual(cal["calibration"]["k_wing"], 0.62, places=10)
        self.assertAlmostEqual(cal["calibration"]["k_vtail"], 0.11, places=10)
        self.assertAlmostEqual(cal["calibration"]["calibrated_piston_over_fluent"]["dr_Mz"], 1.0, places=10)
        self.assertTrue(np.all(cal["dcp_net_da"] > 0.0))
        # Explicit calibration=(k_wing, k_vtail) matches fluent_moment_3x3 identically
        cal2 = compute_piston_theory_static_q(
            centers, normals, areas, comps, phi_skin, skin_xyz, cg, d1,
            mach=8.0, alpha_ref_rad=a_ref, calibration=(0.62, 0.11),
        )
        np.testing.assert_allclose(cal["Q_phys"], cal2["Q_phys"], rtol=1e-12, atol=1e-12)

    @unittest.skipUnless(CH3_SURROGATES_MAT.is_file() and FLUENT_16_CSV.is_file(), "Ch3 MAT / Fluent CSV required")
    def test_ch4_fluent_piston_calibration_against_real_ch3_fluent_m00(self) -> None:
        cache = _build_synthetic_symmetric_aero_cache()
        cg = np.array([16.45935, 0.0, 0.2863], dtype=float)
        # Verify real Ch3 MAT native Fluent loader & provenance at Ma=8 and Ma=12
        for ma, expected_kw_range, expected_kv_range in (
            (8.0, (0.2, 1.4), (0.01, 0.8)),
            (12.0, (0.2, 1.4), (0.01, 0.8)),
        ):
            fc = next(c for c in FLIGHT_CONDITIONS_V2 if abs(c.mach - ma) < 1e-6)
            loaded = load_ch3_fluent_rigid_aero(ma, shape_id=0, cg_basic_m=cg)
            self.assertEqual(loaded["provenance"]["source"], "ch3_mat_native_fluent_high")
            loaded_csv = load_ch3_fluent_rigid_aero(ma, shape_id=0, cg_basic_m=cg, fluent_csv_path=FLUENT_16_CSV)
            self.assertEqual(loaded_csv["provenance"]["source"], "native_fluent_csv")
            np.testing.assert_allclose(loaded["aero_21"], loaded_csv["aero_21"], rtol=1e-6, atol=1e-8)

            cal_info = compute_ch4_fluent_piston_calibration(
                cache, mach=ma, q_pa=fc.q_pa, cg_basic_m=cg,
                alpha_ref_rad=loaded["alpha_ref_rad"], shape_id=0,
            )
            self.assertTrue(expected_kw_range[0] <= cal_info["k_wing"] <= expected_kw_range[1])
            self.assertTrue(expected_kv_range[0] <= cal_info["k_vtail"] <= expected_kv_range[1])
            self.assertAlmostEqual(cal_info["calibrated_piston_over_fluent"]["dr_Mz"], 1.0, places=10)
            self.assertEqual(cal_info["provenance"]["source"], "ch3_mat_native_fluent_high")

        # Exact x_m=[0,0,0] must hit shape_id=0 bit-for-bit (u in [-1, 1]^3 normalization!)
        loaded_m00_sid = load_ch3_fluent_rigid_aero(8.0, shape_id=0, cg_basic_m=cg)
        loaded_m00_xm = load_ch3_fluent_rigid_aero(8.0, x_m=[0.0, 0.0, 0.0], cg_basic_m=cg)
        self.assertEqual(loaded_m00_xm["provenance"]["source"], "ch3_mat_native_fluent_high_exact_xm")
        self.assertEqual(loaded_m00_xm["provenance"]["shape_id"], 0)
        np.testing.assert_array_equal(loaded_m00_xm["aero_21"], loaded_m00_sid["aero_21"])

        # Continuous x_m TPS interpolation works with explicit provenance
        loaded_cont = load_ch3_fluent_rigid_aero(8.0, x_m=[-10.0, 2.0, 400.0], cg_basic_m=cg)
        self.assertEqual(loaded_cont["provenance"]["source"], "ch3_mat_fluent_corrected_tps_interp")
        self.assertTrue(np.all(np.isfinite(loaded_cont["aero_21"])))

    def test_physical_v2_maneuver_loads_equilibrium_symmetry_and_no_clip_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            raw = td / "raw.bdf"
            _build_asymmetric_aircraft_bdf(raw, nsm_frozen=True)
            sres = build_symmetric_ch4_structure(raw, [1.0, 1.0, 1.0, 1.0], 8.4574, td / "sym.bdf")
            model = read_bdf_no_xref(sres["structure_bdf"], punch=True)
            cache = _build_synthetic_symmetric_aero_cache()
            cg = np.array([16.5, 0.0, 0.25], dtype=float)
            mass = 35600.0
            sref = 78.97

            # Synthetic rigid aero dict at Ma=8 (1g alpha ~ 20 deg) and Ma=1.4 (1g alpha ~ 2.5 deg)
            rigid_ma8 = {
                "alpha_ref_rad": math.radians(21.3),
                "transferred": {
                    "CX0": -0.082, "CZ0": -0.682, "Cm0": 0.02,
                    "CX_alpha": -0.05, "CZ_alpha": -3.42, "Cm_alpha": -0.18,
                    "CX_de": -0.038, "CZ_de": -0.102, "Cm_de": -0.16,
                },
            }
            # Ma=8 physical_v2 at flight q=7244.6 Pa with Fluent calibration -> smooth tangent_from_1g 2.5g trim, zero clip/clamp!
            f_ma8, diag8 = build_maneuver_nodal_forces(
                model, cache, mach=8.0, q_pa=7244.6, n_z_trim=0.89,
                total_mass_kg=mass, alpha_trim_rad=math.radians(20.1), de_trim_rad=math.radians(-3.0),
                cl_caero_flex_per_rad=1.5, cl_de_caero_flex_per_rad=0.1, sref=sref,
                load_mode="physical_v2", return_diagnostics=True,
                rigid_aero_for_trim=rigid_ma8, piston_calibration=(0.63, 0.10),
                cg_basic_m=cg, symmetrize=True,
            )
            self.assertFalse(diag8["clipped"])
            self.assertFalse(diag8["clamped"])
            self.assertEqual(diag8["trim_info"]["trim_model"], "tangent_cl_projection_from_1g")
            self.assertAlmostEqual(diag8["trim_info"]["cm_residual"], 0.0, places=12)
            self.assertLess(diag8["alpha_man_deg"], 2.5 * 20.1)  # true 2.5g trim, NOT 2.5 * alpha_trim!
            self.assertAlmostEqual(diag8["k_wing"], 0.63)
            self.assertAlmostEqual(diag8["k_vtail"], 0.10)
            tot_fz8 = sum(float(v[2]) for v in f_ma8.values())
            self.assertAlmostEqual(tot_fz8, diag8["target_lift_N"], delta=1e-4)
            self.assertLess(diag8["symmetry_stats"]["Fy_over_Fz"], 1e-12)
            self.assertLess(diag8["symmetry_stats"]["Mx_over_Fz_m"], 1e-12)
            self.assertLess(diag8["symmetry_stats"]["Mz_over_Fz_m"], 1e-12)

            # Smooth monotonic zero-cliff sweep across the former ~48 deg -CZ*cos(a) fold boundary at Ma=8 & Ma=12!
            for ma_hi, q_hi, nz_hi in ((8.0, 7244.6, 0.89), (12.0, 5943.35, 0.75)):
                prev_a = -1e9
                steps = []
                for mass_sweep in np.linspace(32000.0, 42000.0, 21):
                    ts = solve_maneuver_2p5g_trim(
                        q_pa=q_hi, sref=sref, n_z_trim=nz_hi, total_mass_kg=float(mass_sweep),
                        alpha_ref_rad=rigid_ma8["alpha_ref_rad"],
                        cx0=-0.082, cz0=-0.682, cm0=0.02,
                        cx_alpha=-0.05, cz_alpha=-3.42, cm_alpha=-0.18,
                        cx_de=-0.038, cz_de=-0.102, cm_de=-0.16,
                        mach=ma_hi, maneuver_factor=2.5,
                    )
                    self.assertEqual(ts["trim_model"], "tangent_cl_projection_from_1g")
                    self.assertAlmostEqual(ts["cm_residual"], 0.0, places=12)
                    self.assertGreater(ts["alpha_man_deg"], prev_a)
                    if prev_a > -1e8:
                        steps.append(ts["alpha_man_deg"] - prev_a)
                    prev_a = ts["alpha_man_deg"]
                # Every 500 kg mass increment must produce a smooth, bounded alpha step (zero 12 deg cliff!)
                self.assertLess(max(steps), 1.5)
                self.assertGreater(min(steps), 0.2)
                self.assertLess(max(steps) / min(steps), 1.25)

            # Ma <= 4 still uses exact nonlinear_body_axis_exact
            t_ma4 = solve_maneuver_2p5g_trim(
                q_pa=15265.16, sref=sref, n_z_trim=1.0, total_mass_kg=mass,
                alpha_ref_rad=math.radians(12.0),
                cx0=-0.05, cz0=-0.40, cm0=0.01,
                cx_alpha=-0.04, cz_alpha=-2.20, cm_alpha=-0.15,
                cx_de=-0.02, cz_de=-0.06, cm_de=-0.12,
                mach=4.0, maneuver_factor=2.5,
            )
            self.assertEqual(t_ma4["trim_model"], "nonlinear_body_axis_exact")
            self.assertAlmostEqual(t_ma4["cl_residual"], 0.0, places=11)
            self.assertAlmostEqual(t_ma4["cm_residual"], 0.0, places=11)

            # Extreme low-q fallback check: tangent_cl_projection still converges with Cm==0
            t_lowq = solve_maneuver_2p5g_trim(
                q_pa=5500.0, sref=sref, n_z_trim=0.89, total_mass_kg=mass,
                alpha_ref_rad=rigid_ma8["alpha_ref_rad"],
                cx0=-0.082, cz0=-0.682, cm0=0.02,
                cx_alpha=-0.05, cz_alpha=-3.42, cm_alpha=-0.18,
                cx_de=-0.038, cz_de=-0.102, cm_de=-0.16,
            )
            self.assertEqual(t_lowq["trim_model"], "tangent_cl_projection")
            self.assertAlmostEqual(t_lowq["cm_residual"], 0.0, places=12)

            # MATLAB ch4_static_query.m parity check: dC_el_alpha multiplies total alpha = a0 + (a - a0)
            a0 = rigid_ma8["alpha_ref_rad"]
            dc_el_a = [0.002, 0.0, -0.12, 0.0, -0.05, 0.0]
            dc_el_de = [0.0, 0.0, -0.01, 0.0, 0.015, 0.0]
            t_el = solve_maneuver_2p5g_trim(
                q_pa=7244.6, sref=sref, n_z_trim=0.89, total_mass_kg=mass,
                alpha_ref_rad=a0, maneuver_factor=1.0,
                cx0=-0.082, cz0=-0.682, cm0=0.02,
                cx_alpha=-0.05, cz_alpha=-3.42, cm_alpha=-0.18,
                cx_de=-0.038, cz_de=-0.102, cm_de=-0.16,
                dC_el_alpha=dc_el_a, dC_el_de=dc_el_de,
            )
            a_t, de_t = t_el["alpha_man_rad"], t_el["de_man_rad"]
            # Check exact total-alpha equilibrium: C(a,de) = C0_rig + C_a_rig*(a-a0) + dC_el_a*a + (C_de_rig + dC_el_de)*de
            cx_tot = -0.082 + (-0.05) * (a_t - a0) + dc_el_a[0] * a_t + (-0.038 + dc_el_de[0]) * de_t
            cz_tot = -0.682 + (-3.42) * (a_t - a0) + dc_el_a[2] * a_t + (-0.102 + dc_el_de[2]) * de_t
            cm_tot = 0.02 + (-0.18) * (a_t - a0) + dc_el_a[4] * a_t + (-0.16 + dc_el_de[4]) * de_t
            cl_tot = cx_tot * math.sin(a_t) - cz_tot * math.cos(a_t)
            self.assertAlmostEqual(cm_tot, 0.0, places=12)
            self.assertAlmostEqual(cl_tot, t_el["cl_target"], places=12)

            # Ma=1.4 physical_v2 with uncalibrated CAERO1 -> zero [25%, 95%] clamp even when surface lift share < 25%!
            q_phys = np.zeros((8, 11), dtype=float)
            q_phys[2, 4] = -140.0   # CZ_alpha * S
            q_phys[4, 4] = -30.0    # Cm_alpha * S * c
            q_phys[2, 8] = -25.0    # CZ_de * S
            q_phys[6, 4] = 8.0
            q_phys[2, 6] = -3.0
            k_ee = np.diag([1.0e5, 2.0e5])
            f_ma14, diag14 = build_maneuver_nodal_forces(
                model, cache, mach=1.4, q_pa=22900.0, n_z_trim=1.0,
                total_mass_kg=mass, alpha_trim_rad=math.radians(2.5), de_trim_rad=math.radians(-10.0),
                cl_caero_flex_per_rad=1.8, cl_de_caero_flex_per_rad=0.3, sref=sref,
                load_mode="physical_v2", return_diagnostics=True,
                alpha_man_rad=math.radians(6.0), de_man_rad=math.radians(-22.0),
                q_phys=q_phys, k_ee_e0=k_ee, e_ratio=1.0, cg_basic_m=cg,
                caero_interference=(1.0, 1.0), symmetrize=True,
            )
            self.assertFalse(diag14["clipped"])
            self.assertFalse(diag14["clamped"])
            self.assertEqual(diag14["load_submode"], "coupled_caero_qphys_2p5g")
            # Raw share is intentionally below 25% here and MUST NOT be clamped up to 25%!
            self.assertLess(diag14["surface_lift_fraction"], 0.25)
            tot_fz14 = sum(float(v[2]) for v in f_ma14.values())
            self.assertAlmostEqual(tot_fz14, diag14["target_lift_N"], delta=1e-4)
            self.assertLess(diag14["symmetry_stats"]["Fy_over_Fz"], 1e-12)

            # Ma=1.4 physical_v2 with Fluent-anchored caero_interference="auto" restores ~74% lifting-surface share
            rigid_ma14 = {
                "alpha_ref_rad": math.radians(3.40),
                "transferred": {
                    "CX0": -0.04, "CZ0": -0.287, "Cm0": 0.01,
                    "CX_alpha": -0.02, "CZ_alpha": -4.85, "Cm_alpha": -0.14,
                    "CX_de": -0.01, "CZ_de": -0.10309, "Cm_de": -0.11,
                },
            }
            q_phys_14 = np.zeros((8, 11), dtype=float)
            q_phys_14[2, 4] = -1.885428 * sref
            q_phys_14[4, 4] = -0.10 * sref * 15.0
            q_phys_14[2, 8] = -0.204470 * sref
            f_ma14_cal, diag14_cal = build_maneuver_nodal_forces(
                model, cache, mach=1.4, q_pa=22652.25, n_z_trim=1.0,
                total_mass_kg=mass, alpha_trim_rad=math.radians(3.40), de_trim_rad=0.0,
                cl_caero_flex_per_rad=1.88, cl_de_caero_flex_per_rad=0.20, sref=sref,
                load_mode="physical_v2", return_diagnostics=True,
                rigid_aero_for_trim=rigid_ma14, q_phys=q_phys_14, k_ee_e0=k_ee, e_ratio=1.0,
                cg_basic_m=cg, caero_interference="auto", symmetrize=True,
            )
            self.assertFalse(diag14_cal["clipped"])
            self.assertFalse(diag14_cal["clamped"])
            self.assertAlmostEqual(diag14_cal["k_surf_interf"], 1.9135, delta=0.02)
            self.assertAlmostEqual(diag14_cal["k_de"], 0.5042, delta=0.02)
            self.assertTrue(0.65 <= diag14_cal["surface_lift_fraction"] <= 0.85)
            self.assertAlmostEqual(sum(float(v[2]) for v in f_ma14_cal.values()), diag14_cal["target_lift_N"], delta=1e-4)
            self.assertLess(diag14_cal["symmetry_stats"]["Fy_over_Fz"], 1e-12)
            # Also verify compute_ch4_fluent_caero_interference fallback when JSON path is absent
            fb = compute_ch4_fluent_caero_interference(0.6, cz_caero_de=-0.169, rigid_aero_for_trim={"CZ_de": -0.199}, fluent_1g_json=td / "missing.json")
            self.assertTrue(fb["calibrated"])
            self.assertEqual(fb["provenance"]["source"], "builtin_m00_fluent_1g_wall_force_anchor")
            self.assertFalse(fb["provenance"]["per_shape_override"])
            self.assertAlmostEqual(fb["k_surf_interf"], 1.895, delta=0.01)
            self.assertAlmostEqual(fb["k_de"], 0.199 / 0.169, delta=1e-4)

            # Step 9 Stage B per-shape native Fluent 12-zone REF wall-force override hook
            zones_pf = {
                "l_wing": 92000.0, "r_wing": 92000.0,
                "l_m_wing": 58000.0, "r_m_wing": 58000.0,
                "l_aileron": 7200.0, "r_aileron": 7200.0,
                "l_tail": 7600.0, "r_tail": 7600.0,
                "elev": 18400.0,
                "l_rudder": -800.0, "r_rudder": -800.0,
                "fuslage": 124000.0,
            }
            zsum = summarize_fluent_12zone_wall_forces(zones_pf)
            exp_surf_fz = 2.0 * (92000.0 + 58000.0 + 7200.0 + 7600.0 - 800.0) + 18400.0
            self.assertAlmostEqual(zsum["lifting_surfaces_fz_N"], exp_surf_fz, places=6)
            self.assertAlmostEqual(zsum["fuselage_fz_N"], 124000.0, places=6)
            self.assertAlmostEqual(zsum["lifting_surface_fz_fraction"], exp_surf_fz / (exp_surf_fz + 124000.0), places=10)
            # Missing lifting-surface zone must fail closed
            with self.assertRaises(ValueError):
                summarize_fluent_12zone_wall_forces({k: v for k, v in zones_pf.items() if k != "elev"})

            # Shape-specific override uses shape's OWN q_phys[2,4]/sref (NOT M00 default) & native CZ_de!
            q_phys_pf = np.zeros((8, 11), dtype=float)
            cz_a_pf = -1.72
            cz_de_pf = -0.195
            q_phys_pf[2, 4] = cz_a_pf * sref
            q_phys_pf[4, 4] = -0.09 * sref * 15.0
            q_phys_pf[2, 8] = cz_de_pf * sref
            override_pf = {
                "config_name": "PF_S_star",
                "source": "step9_native_fluent_12zone_ref",
                "source_file": "PF_S_star/Ma1p4/REF/forces_moments.out",
                "alpha_deg": 3.25,
                "zone_fz_basic_N": zones_pf,
                "cz_fluent_de": -0.112,
            }
            f_pf, diag_pf = build_maneuver_nodal_forces(
                model, cache, mach=1.4, q_pa=22652.25, n_z_trim=1.0,
                total_mass_kg=mass, alpha_trim_rad=math.radians(3.25), de_trim_rad=0.0,
                cl_caero_flex_per_rad=1.72, cl_de_caero_flex_per_rad=0.195, sref=sref,
                load_mode="physical_v2", return_diagnostics=True,
                rigid_aero_for_trim=rigid_ma14, q_phys=q_phys_pf, k_ee_e0=k_ee, e_ratio=1.0,
                cg_basic_m=cg, caero_interference="auto", fluent_lift_share_override=override_pf, symmetrize=True,
            )
            exp_k_pf = exp_surf_fz / (22652.25 * sref * (-cz_a_pf) * math.radians(3.25))
            self.assertFalse(diag_pf["clipped"])
            self.assertFalse(diag_pf["clamped"])
            self.assertAlmostEqual(diag_pf["k_surf_interf"], exp_k_pf, places=10)
            self.assertAlmostEqual(diag_pf["k_de"], -0.112 / cz_de_pf, places=10)
            prov = diag_pf["caero_interference"]["provenance"]
            self.assertTrue(prov["per_shape_override"])
            self.assertEqual(prov["source"], "step9_native_fluent_12zone_ref")
            self.assertEqual(prov["config_name"], "PF_S_star")
            self.assertEqual(prov["cz_caero_alpha_source"], "shape_q_phys")
            self.assertEqual(prov["k_de_source"], "override_native_fluent_cz_de_over_caero")
            self.assertEqual(prov["wall_force_input"], "12zone_fz_basic_N")
            self.assertAlmostEqual(sum(float(v[2]) for v in f_pf.values()), diag_pf["target_lift_N"], delta=1e-4)
            self.assertLess(diag_pf["symmetry_stats"]["Fy_over_Fz"], 1e-12)

            # Multi-Mach container & fraction-only override also work cleanly
            ov_multi = {
                "source": "step9_fraction_container",
                "per_mach": {
                    "Ma1p4": {
                        "alpha_deg": 3.25,
                        "lifting_surface_fz_fraction": zsum["lifting_surface_fz_fraction"],
                        "total_fz_N": zsum["total_fz_N"],
                    }
                },
            }
            c_multi = compute_ch4_fluent_caero_interference(
                1.4,
                cz_caero_alpha_shape=cz_a_pf,
                cz_caero_de=cz_de_pf,
                rigid_aero_for_trim=rigid_ma14,
                fluent_lift_share_override=ov_multi,
                q_pa=22652.25,
                sref=sref,
            )
            self.assertAlmostEqual(c_multi["k_surf_interf"], exp_k_pf, places=10)
            self.assertEqual(c_multi["provenance"]["wall_force_input"], "lifting_surface_fz_fraction")
            self.assertEqual(c_multi["provenance"]["source"], "step9_fraction_container")

            # Strongly twisted wing (+11.57 deg, small alpha_ref=2.35 deg): REF + ALPHA_p5 affine mode
            # separates zero-AoA twist lift Fz_surf_0 from alpha-slope and reproduces BOTH REF and ALPHA_p5 exactly!
            q_phys_tw = np.zeros((8, 11), dtype=float)
            cz_a_tw = -1.364
            q_phys_tw[2, 4] = cz_a_tw * sref
            q_phys_tw[4, 4] = -0.08 * sref * 15.0
            q_phys_tw[2, 8] = -0.19 * sref
            fz_ref_tw = 260000.0   # 130 kN zero-AoA twist + 55.3 kN/deg * 2.35 deg
            fz_p5_tw = 536500.0    # +276.5 kN over +5 deg
            zones_tw_ref = {k: v * (fz_ref_tw / exp_surf_fz) if k != "fuslage" else 85000.0 for k, v in zones_pf.items()}
            zones_tw_p5 = {k: v * (fz_p5_tw / exp_surf_fz) if k != "fuslage" else 175000.0 for k, v in zones_pf.items()}
            ov_tw = {
                "config_name": "PM_S_star_Ma1p4",
                "source": "step9_native_fluent_ref_and_alpha_p5",
                "alpha_deg": 2.35,
                "zone_fz_basic_N": zones_tw_ref,
                "alpha_p5_zone_fz_basic_N": zones_tw_p5,
                "delta_alpha_deg": 5.0,
                "cz_fluent_de": -0.105,
            }
            c_tw = compute_ch4_fluent_caero_interference(
                1.4,
                cz_caero_alpha_shape=cz_a_tw,
                cz_caero_de=-0.19,
                fluent_lift_share_override=ov_tw,
                q_pa=22652.25,
                sref=sref,
            )
            exp_slope = (fz_p5_tw - fz_ref_tw) / math.radians(5.0)
            exp_k_tw = exp_slope / (22652.25 * sref * (-cz_a_tw))
            exp_fz0 = fz_ref_tw - exp_slope * math.radians(2.35)
            self.assertEqual(c_tw["provenance"]["slope_mode"], "fluent_ref_alpha_p5_affine")
            self.assertAlmostEqual(c_tw["k_surf_interf"], exp_k_tw, places=10)
            self.assertLess(c_tw["k_surf_interf"], 2.0)  # pure slope ~1.30, NOT inflated ~3.5+ secant!
            self.assertAlmostEqual(c_tw["fz_surf_zero_N"], exp_fz0, places=4)
            self.assertGreater(c_tw["fz_surf_zero_N"], 1.0e5)
            # Rigid check at alpha=alpha_ref and alpha=alpha_ref+5 deg reproduces REF & ALPHA_p5 wall forces identically!
            for a_chk, fz_exp in ((2.35, fz_ref_tw), (7.35, fz_p5_tw)):
                _, d_chk = build_maneuver_nodal_forces(
                    model, cache, mach=1.4, q_pa=22652.25, n_z_trim=1.0,
                    total_mass_kg=mass, alpha_trim_rad=math.radians(2.35), de_trim_rad=0.0,
                    cl_caero_flex_per_rad=-cz_a_tw, cl_de_caero_flex_per_rad=0.19, sref=sref,
                    load_mode="physical_v2", return_diagnostics=True,
                    alpha_man_rad=math.radians(a_chk), de_man_rad=0.0,
                    q_phys=q_phys_tw, k_ee_e0=k_ee, e_ratio=1.0, cg_basic_m=cg,
                    caero_interference="auto", fluent_lift_share_override=ov_tw, symmetrize=True,
                )
                self.assertAlmostEqual(d_chk["surf_fz_N"], fz_exp, delta=1.0)
                self.assertAlmostEqual(d_chk["fz_surf_zero_N"], exp_fz0, delta=1.0)

            # Reject missing true trim inputs in physical_v2 (fail closed)
            with self.assertRaises(ValueError):
                build_maneuver_nodal_forces(
                    model, cache, mach=8.0, q_pa=6500.0, n_z_trim=0.89,
                    total_mass_kg=mass, alpha_trim_rad=math.radians(20.1), de_trim_rad=math.radians(-3.0),
                    cl_caero_flex_per_rad=1.5, cl_de_caero_flex_per_rad=0.1, sref=sref,
                    load_mode="physical_v2",
                )

    def test_prepare_sol144_2p5g_load_deck_and_aerof_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            raw = td / "raw.bdf"
            _build_asymmetric_aircraft_bdf(raw, nsm_frozen=True)
            sres = build_symmetric_ch4_structure(raw, [1.0] * 4, 8.4574, td / "structure.bdf")
            # Minimal dummy aero include + caero patches for deck generation
            (td / "aero.bdf").write_text("$ dummy aero\n", encoding="ascii")
            caero = SimpleNamespace(
                patches=[
                    SimpleNamespace(component_name="elev", p1=np.array([27.0, -1.0, -0.2]), p4=np.array([27.0, 1.0, -0.2]), box_ids=[21000001]),
                    SimpleNamespace(component_name="l_aileron", p1=np.array([19.0, -4.5, 0.0]), p4=np.array([19.0, -3.5, 0.0]), box_ids=[21000002]),
                    SimpleNamespace(component_name="r_aileron", p1=np.array([19.0, 3.5, 0.0]), p4=np.array([19.0, 4.5, 0.0]), box_ids=[21000003]),
                    SimpleNamespace(component_name="l_rudder", p1=np.array([27.5, -2.5, 1.2]), p4=np.array([28.5, -3.2, 1.6]), box_ids=[21000004]),
                    SimpleNamespace(component_name="r_rudder", p1=np.array([27.5, 2.5, 1.2]), p4=np.array([28.5, 3.2, 1.6]), box_ids=[21000005]),
                ]
            )
            deck_path = prepare_sol144_2p5g_load_deck(
                td / "sol144", "../structure.bdf", "../aero.bdf", caero,
                mach=0.6, q_pa=13613.0, cg_m=[16.5, 0.0, 0.25],
                uses_nsm_19103=True, e_ratio=1.0, n_z_trim=1.0, maneuver_factor=2.5,
            )
            text = deck_path.read_text(encoding="utf-8")
            self.assertIn("ELASTIC_1G_TRIM_AEQR1", text)
            self.assertIn("ELASTIC_2P5G_TRIM_AEQR1", text)
            self.assertIn("AEROF = ALL", text)
            self.assertIn("GPFORCE(PLOT) = ALL", text)
            trim_txt = (td / "sol144" / "sol144_2p5g_trim.bdf").read_text(encoding="utf-8")
            self.assertIn("URDD3-24.5166", trim_txt)

            # Fail-closed sign check: inverted SOL 144 AEROF (negative T3 when rcsid=0 ran -2.5g) must be rejected
            model = read_bdf_no_xref(sres["structure_bdf"], punch=True)
            cache = _build_synthetic_symmetric_aero_cache()
            header = (
                "1   SUBCASE 2\n"
                "    AERODYNAMIC FORCES ON THE AERODYNAMIC ELEMENTS\n"
                "   INDEX   GRID-ID   LABEL      T1           T2           T3\n"
            )
            neg_rows = "".join(
                f"   {idx:4d}   {int(b):8d}   LS   0.000000E+00   0.000000E+00  -7.500000E+04\n"
                for idx, b in enumerate(cache["box_ids"], start=1)
            )
            pos_rows = "".join(
                f"   {idx:4d}   {int(b):8d}   LS   0.000000E+00   0.000000E+00   7.500000E+04\n"
                for idx, b in enumerate(cache["box_ids"], start=1)
            )
            footer = "\n * * * END OF JOB * * *\n"
            f06_neg = td / "neg_aerof.f06"
            f06_pos = td / "pos_aerof.f06"
            f06_neg.write_text(header + neg_rows + footer, encoding="ascii")
            f06_pos.write_text(header + pos_rows + footer, encoding="ascii")
            with self.assertRaisesRegex(ValueError, str(AEROS_FRD_RCSID)):
                extract_sol144_2p5g_nodal_forces(f06_neg, model, cache, subcase_id=2, target_total_lift_n=873858.0, symmetrize=True)
            fn_pos, d_pos = extract_sol144_2p5g_nodal_forces(f06_pos, model, cache, subcase_id=2, target_total_lift_n=873858.0, symmetrize=True)
            self.assertGreater(d_pos["surf_fz_N"], 0.0)
            self.assertAlmostEqual(sum(float(v[2]) for v in fn_pos.values()), 873858.0, delta=1e-4)
            self.assertLess(d_pos["symmetry_stats"]["Fy_over_Fz"], 1e-12)

    @unittest.skipUnless(
        BASE_KNEE_MSH.is_file()
        and (CH4_V2_OUTPUT_ROOT / "step3_baseline_verify" / "xns_8p4574" / "structure.bdf").is_file(),
        "Real M00_ref surface mesh and symmetrized Step 3 structure.bdf required",
    )
    def test_build_symmetric_aero_frd_rcsid_and_zona51_bounded_subdivision(self) -> None:
        sym_bdf = CH4_V2_OUTPUT_ROOT / "step3_baseline_verify" / "xns_8p4574" / "structure.bdf"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for sub, exp_boxes in ((3, 2058), (4, 3342)):
                res = build_symmetric_aero_model_for_case(
                    BASE_KNEE_MSH,
                    sym_bdf,
                    td / f"aero_sub{sub}",
                    sref=78.9707,
                    cref=15.05,
                    bref=14.40,
                    cg_m=[16.459, 0.0, 0.286],
                    subdivision=sub,
                )
                self.assertEqual(res["box_count"], exp_boxes)
                self.assertEqual(res["aeros_rcsid"], AEROS_FRD_RCSID)
                aero_bdf = read_bdf_no_xref(res["aero_bdf"], punch=True)
                self.assertEqual(aero_bdf.aeros.acsid, 0)
                self.assertEqual(aero_bdf.aeros.rcsid, AEROS_FRD_RCSID)
                c268 = aero_bdf.coords[AEROS_FRD_RCSID]
                np.testing.assert_allclose(c268.e1, [16.459, 0.0, 0.286], atol=1e-9)
                np.testing.assert_allclose(c268.e2, [16.459, 0.0, -0.714], atol=1e-9)
                np.testing.assert_allclose(c268.e3, [15.459, 0.0, 0.286], atol=1e-9)
                self.assertLess(max(v["rel_diff"] for v in res["area_symmetry"].values()), 1e-12)
                for comp in ("l_wing", "r_wing", "l_m_wing", "r_m_wing", "l_aileron", "r_aileron"):
                    self.assertGreater(res["box_aspect_audit"][comp]["min_beta14_dy_over_dx"], 1.0)

    @unittest.skipUnless(
        (CH4_OUTPUT_ROOT / "step4_ch3_inheritance" / "M00_ref" / "sol101_2p5g" / "main_sol101.op2").is_file()
        and (CH4_OUTPUT_ROOT / "step3_baseline_verify" / "xns_8p550" / "sol144_Ma0p6_321" / "main_sol144.f06").is_file(),
        "Read-only legacy OP2/F06 fixtures required",
    )
    def test_upgraded_parse_sol101_and_sol144_aerof_on_readonly_legacy_outputs(self) -> None:
        # 1. Verify upgraded parse_sol101_stress_and_tip on legacy Step 4 M00_ref OP2 (READ-ONLY)
        import json

        m4 = json.loads((CH4_OUTPUT_ROOT / "step4_ch3_inheritance" / "step4_meta.json").read_text(encoding="utf-8"))
        cdir = CH4_OUTPUT_ROOT / "step4_ch3_inheritance" / "M00_ref"
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        res = parse_sol101_stress_and_tip(
            cdir / "sol101_2p5g" / "main_sol101.op2",
            m4["configs"]["M00_ref"]["monitors"],
            [1.0, 1.0, 0.85, 0.85, 0.85],
            struct_model=struct,
        )
        self.assertEqual(len(res), 5)
        sc4 = res[3]  # Ma=8 subcase
        self.assertIn("vm_p995_area_weighted_mpa", sc4)
        self.assertIn("vm_max_eid", sc4)
        self.assertIn("vm_max_pid", sc4)
        self.assertIn("cbeam_stress", sc4)
        self.assertGreater(sc4["vm_p995_area_weighted_mpa"], 10.0)
        self.assertEqual(sc4["lifting_surface_by_group"]["wr"]["max_eid"], 12151269)
        self.assertEqual(sc4["lifting_surface_by_group"]["wr"]["max_pid"], 13000010)
        self.assertAlmostEqual(sc4["cbeam_stress"]["max_mpa"], 44.43, delta=0.1)
        self.assertGreater(sc4["cbeam_stress"]["p995_length_weighted_mpa"], 1.0)

        # 2. Verify native SOL 144 AEROF parser on legacy Step 3 Ma=0.6 F06 (READ-ONLY)
        s3 = CH4_OUTPUT_ROOT / "step3_baseline_verify" / "xns_8p550"
        cache3 = dict(np.load(s3 / "aero_sub3" / "aero_geometry_cache.npz"))
        bf = parse_sol144_aerof_box_forces(s3 / "sol144_Ma0p6_321" / "main_sol144.f06", cache3, subcase_id=2)
        self.assertAlmostEqual(float(np.sum(bf[:, 2])), 35665.307232 * 9.80665, delta=1.0)


if __name__ == "__main__":
    unittest.main()
