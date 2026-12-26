"""Independent contract & regression verification suite for Chapter 4 v2 Redesign (ch4-verifier).

Covers locked user decisions across:
1. Thermal presets (T177_2024T3, ALL_MACH_T177, LEGACY_RE05), sigma_ratio decoupling, and Ch5 linkage.
2. Dual-node authorized caps (6002=68, 3389=224, 32-license ceiling) and ch4_dual_remote reliability guards.
3. Physics invariants: y=0 symmetry, real frame stations, Fluent piston calibration, [-1, 1]^3 x_m lookup,
   MATLAB-parity coupled 2.5g trim (including dC_el_alpha * a0), and physical_v2 load equilibrium/symmetry.
4. MATLAB run_ch4_coopt.m contract (unbiased sampling, 2D Pareto, discrete frames, margins, 61-hull, 2x2 retune,
   all-Mach 177C soak) and ch4_v2_pipeline.py DOE/isolation/non-Step-9 invariants.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Nastran import ch4_config, ch4_dual_remote, ch4_v2_pipeline
from Nastran.ch4_aero_static import (
    build_maneuver_nodal_forces,
    compute_piston_theory_static_q,
    load_ch3_fluent_rigid_aero,
    solve_maneuver_2p5g_trim,
)
from Nastran.ch4_structure import (
    build_symmetric_ch4_structure,
    list_symmetric_fuselage_frame_stations,
)
from Nastran.ch5_rt_ase import config as ch5_config
from Nastran.ch5_rt_ase.thermal_modulus_sweep import (
    ALLOW_E0_MPA,
    scale_thermal_modulus_parameters,
)
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.rt_common import baseline, cluster
from tests.unit.test_ch4_v2_physics import (
    _build_asymmetric_aircraft_bdf,
    _build_synthetic_symmetric_aero_cache,
)

REPO_ROOT = baseline.REPO_ROOT


class Ch4V2ThermalAndIsolationContractTests(unittest.TestCase):
    def test_locked_thermal_presets_and_sigma_decoupling(self) -> None:
        v2 = baseline.get_flight_conditions("T177_2024T3")
        self.assertEqual([fc.mach for fc in v2], [0.6, 1.4, 4.0, 8.0, 12.0])
        self.assertEqual([fc.e_ratio for fc in v2], [1.0, 1.0, 0.85, 0.85, 0.85])
        self.assertEqual([fc.sigma_ratio for fc in v2], [1.0, 1.0, 0.85, 0.85, 0.85])
        self.assertAlmostEqual(v2[0].e_gpa, 70.0, places=9)
        self.assertAlmostEqual(v2[0].sigma_allow_mpa, 700.0 / 3.0, places=6)
        for fc in v2[2:]:
            self.assertAlmostEqual(fc.e_gpa, 59.5, places=9)
            self.assertAlmostEqual(fc.sigma_allow_mpa, (700.0 / 3.0) * 0.85, places=6)

        soak = baseline.get_flight_conditions("ALL_MACH_T177")
        self.assertEqual([fc.e_ratio for fc in soak], [0.85] * 5)
        self.assertEqual([fc.sigma_ratio for fc in soak], [0.85] * 5)

        legacy = baseline.get_flight_conditions("LEGACY_RE05")
        self.assertEqual([fc.e_ratio for fc in legacy], [1.0, 1.0, 0.8, 0.5, 0.5])
        self.assertEqual([fc.sigma_ratio for fc in legacy], [1.0, 1.0, 0.8, 0.5, 0.5])
        self.assertEqual(ch4_config.FLIGHT_CONDITIONS, legacy)

        # Decoupling invariant: varying e_ratio keeps sigma_ratio and sigma_allow_mpa fixed
        ma8_re05 = dataclasses.replace(v2[3], e_ratio=0.50)
        self.assertAlmostEqual(ma8_re05.e_gpa, 35.0, places=9)
        self.assertAlmostEqual(ma8_re05.sigma_ratio, 0.85, places=9)
        self.assertAlmostEqual(ma8_re05.sigma_allow_mpa, (700.0 / 3.0) * 0.85, places=6)

    def test_ch5_robustness_boundary_preserved_with_decoupled_sigma_allow(self) -> None:
        cfg = ch5_config.load_config()
        self.assertEqual([c["E_GPa"] for c in cfg["conditions"]], [70, 70, 56, 35, 35])
        self.assertEqual([c["E_nominal_GPa"] for c in cfg["conditions"]], [70, 70, 59.5, 59.5, 59.5])
        exp_allow = [700.0 / 3.0, 700.0 / 3.0, (700.0 / 3.0) * 0.85, (700.0 / 3.0) * 0.85, (700.0 / 3.0) * 0.85]
        for cond, exp in zip(cfg["conditions"], exp_allow):
            self.assertAlmostEqual(cond["sigma_allow_MPa"], exp, places=4)
        _, _, allow_re05 = scale_thermal_modulus_parameters([10.0], [100.0], 59.5, 35.0, decouple_sigma_allow=True)
        self.assertAlmostEqual(allow_re05, ALLOW_E0_MPA * 0.85, places=6)

        for rel in (
            "matlab/ch5_rt_ase/run_ch5_rt_m6_c5_eval.m",
            "matlab/ch5_rt_ase/run_ch5_rt_thermal_modulus_sweep.m",
        ):
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("options.DecoupleSigmaAllow (1,1) logical = true", src)

    def test_strict_v2_output_isolation_blocks_legacy_root(self) -> None:
        self.assertEqual(ch4_config.CH4_V2_OUTPUT_ROOT.name, "MA37B_RT_Ch4_Static_Aeroelastic_v2")
        self.assertEqual(ch4_config.CH4_LEGACY_OUTPUT_ROOT.name, "MA37B_RT_Ch4_Static_Aeroelastic")
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_output_path(ch4_config.CH4_LEGACY_OUTPUT_ROOT / "step5_doe_7d" / "bad.json")
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_output_path(ch4_config.CH4_V2_OUTPUT_ROOT / ".." / "MA37B_RT_Ch4_Static_Aeroelastic" / "x.json")


class Ch4V2DualNodeAndRemoteGuardTests(unittest.TestCase):
    def test_authorized_caps_and_license_safety(self) -> None:
        self.assertEqual(cluster.AUTHORIZED_NODE_THREAD_CAPS["6002"], 68)
        self.assertEqual(cluster.AUTHORIZED_NODE_THREAD_CAPS["3389"], 224)
        for node, exp_threads in (("6002", 68), ("3389", 224)):
            spec = ch4_dual_remote.get_ch4_node_spec(node)
            self.assertEqual(spec["max_total_threads"], exp_threads)
            self.assertEqual(spec["max_licenses"], 32)
            self.assertEqual(spec["max_parallel_tokens"], 32)
            self.assertIn("MA37B_RT_Ch4_Static_Aeroelastic_v2", spec["remote_root"])
            b1 = ch4_dual_remote.validate_ch4_node_budget(node, 180, smp=1)
            self.assertEqual(b1, {"workers": 32, "smp": 1, "total_threads": 32})
            b2 = ch4_dual_remote.validate_ch4_node_budget(node, 180, smp=2)
            self.assertEqual(b2, {"workers": 16, "smp": 2, "total_threads": 32})

    def test_duplicate_rel_dir_rejected_and_poll_toctou_closed(self) -> None:
        dup_jobs = [
            {"id": "j1", "rel_dir": "samples/D00/sol103", "bdf": "a.bdf"},
            {"id": "j2", "rel_dir": "samples/D00/sol103", "bdf": "b.bdf"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate job rel_dir"):
            ch4_dual_remote.validate_ch4_jobs("b1", dup_jobs)

        # Simulate worker completing between initial read_json (RUNNING) and kill -0 (DEAD)
        reads = [
            {"state": "RUNNING", "node": "3389", "batch_name": "b1", "pid": 9999, "done": 1, "total": 2},
            {"state": "COMPLETED", "node": "3389", "batch_name": "b1", "pid": 9999, "done": 2, "total": 2},
        ]

        class _RaceClient:
            def __init__(self, node, **kwargs):
                self.node = node

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read_json(self, rel):
                return reads.pop(0)

            def command(self, cmd, **kwargs):
                return "DEAD\n"

        with patch.object(ch4_dual_remote, "Ch4NodeClient", _RaceClient):
            snap = ch4_dual_remote.poll_node_batch("3389", "b1", pid=9999, password="x")
        self.assertEqual(snap["state"], "COMPLETED")
        self.assertEqual(snap["done"], 2)


class Ch4V2PhysicsInvariantsTests(unittest.TestCase):
    @unittest.skipUnless(ch4_config.CH3_SURROGATES_MAT.is_file(), "Ch3 surrogates MAT required")
    def test_load_ch3_fluent_rigid_aero_xm_uses_minus1_plus1_normalization(self) -> None:
        # Regression gate for [-1, 1]^3 coordinate normalization in load_ch3_fluent_rigid_aero:
        # querying x_m=[0, 0, 0] must match shape_id=0 (M00_ref) identically!
        by_id = load_ch3_fluent_rigid_aero(8.0, shape_id=0)
        by_xm = load_ch3_fluent_rigid_aero(8.0, x_m=[0.0, 0.0, 0.0])
        self.assertIn("exact_xm", by_xm["provenance"]["source"])
        self.assertEqual(by_xm["provenance"]["shape_id"], 0)
        np.testing.assert_allclose(by_xm["aero_21"], by_id["aero_21"], rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(by_xm["sref"], by_id["sref"], places=12)

    def test_solve_maneuver_2p5g_trim_matches_matlab_elastic_c0_convention(self) -> None:
        # Regression gate for MATLAB ch4_static_query.m:91 parity:
        # C(a, de) = C0_rig + C_a_rig*(a - a0) + dC_el_alpha*a + (C_de_rig + dC_el_de)*de.
        a0 = math.radians(21.3)
        q_pa, sref, mass, nz = 7299.56, 78.97, 35665.3, 0.89
        cx0, cz0, cm0 = -0.08, -0.68, 0.02
        cxa, cza, cma = -0.05, -3.40, -0.18
        cxde, czde, cmde = -0.03, -0.10, -0.16
        dc_a = np.array([0.005, 0.0, -0.12, 0.0, 0.04, 0.0])
        dc_de = np.array([0.0, 0.0, 0.005, 0.0, 0.01, 0.0])

        res = solve_maneuver_2p5g_trim(
            q_pa=q_pa,
            sref=sref,
            n_z_trim=nz,
            total_mass_kg=mass,
            alpha_ref_rad=a0,
            cx0=cx0,
            cz0=cz0,
            cm0=cm0,
            cx_alpha=cxa,
            cz_alpha=cza,
            cm_alpha=cma,
            cx_de=cxde,
            cz_de=czde,
            cm_de=cmde,
            dC_el_alpha=dc_a,
            dC_el_de=dc_de,
            maneuver_factor=1.0,
        )
        self.assertEqual(res["trim_model"], "nonlinear_body_axis_exact")
        a = res["alpha_man_rad"]
        de = res["de_man_rad"]
        # Exact MATLAB ch4_static_query.m equations
        cx = cx0 + cxa * (a - a0) + dc_a[0] * a + (cxde + dc_de[0]) * de
        cz = cz0 + cza * (a - a0) + dc_a[2] * a + (czde + dc_de[2]) * de
        cm = cm0 + cma * (a - a0) + dc_a[4] * a + (cmde + dc_de[4]) * de
        cl = cx * math.sin(a) - cz * math.cos(a)
        cl_tgt = nz * mass * 9.80665 / (q_pa * sref)
        self.assertAlmostEqual(cm, 0.0, places=11)
        self.assertAlmostEqual(cl, cl_tgt, places=11)

    def test_symmetry_piston_calibration_and_physical_v2_equilibrium(self) -> None:
        cache = _build_synthetic_symmetric_aero_cache()
        centers, normals, areas, comps, d1 = (
            cache["centers"],
            cache["normals"],
            cache["areas"],
            cache["components"],
            cache["D1JE_z51"],
        )
        phi_skin = np.zeros((len(centers), 3, 1), dtype=float)
        phi_skin[:, 2, 0] = (centers[:, 1] / 5.0) ** 2
        cg = np.array([16.5, 0.0, 0.25], dtype=float)
        raw = compute_piston_theory_static_q(
            centers, normals, areas, comps, phi_skin, centers, cg, d1, mach=12.0, alpha_ref_rad=math.radians(21.0)
        )
        m_pis = 5943.35 * raw["Q_phys"][3:6, -3:]
        m_flu = m_pis.copy()
        m_flu[1, 0] *= 0.46
        m_flu[0, 1] *= 0.44
        m_flu[2, 2] *= 0.06
        cal = compute_piston_theory_static_q(
            centers,
            normals,
            areas,
            comps,
            phi_skin,
            centers,
            cg,
            d1,
            mach=12.0,
            alpha_ref_rad=math.radians(21.0),
            fluent_moment_3x3=m_flu,
            qbar_pa=5943.35,
        )
        self.assertAlmostEqual(cal["calibration"]["k_wing"], 0.45, places=10)
        self.assertAlmostEqual(cal["calibration"]["k_vtail"], 0.06, places=10)
        self.assertAlmostEqual(cal["calibration"]["calibrated_piston_over_fluent"]["dr_Mz"], 1.0, places=10)
        self.assertTrue(np.all(cal["dcp_net_da"] > 0.0))

        with tempfile.TemporaryDirectory() as td:
            raw_bdf = Path(td) / "raw.bdf"
            sym_bdf = Path(td) / "sym.bdf"
            _build_asymmetric_aircraft_bdf(raw_bdf, nsm_frozen=True)
            sres = build_symmetric_ch4_structure(raw_bdf, [0.7, 0.7, 0.9, 0.7], 8.4574, sym_bdf)
            self.assertTrue(sres["symmetry_audit"]["symmetric_ok"])
            self.assertLess(abs(sres["mass_properties"]["cg_total_basic_m"][1]), 1e-12)
            self.assertEqual(
                sres["symmetry_audit"]["rbe3_counts"]["left"],
                sres["symmetry_audit"]["rbe3_counts"]["right"],
            )
            stations = [s["x_m"] for s in list_symmetric_fuselage_frame_stations(sres["symmetric_raw_bdf"])]
            self.assertEqual(stations, [6.6136, 8.4574])

            model = read_bdf_no_xref(sym_bdf, punch=True)
            f_nodes, diag = build_maneuver_nodal_forces(
                model,
                cache,
                mach=12.0,
                q_pa=5943.35,
                n_z_trim=0.75,
                total_mass_kg=35000.0,
                alpha_trim_rad=math.radians(21.0),
                de_trim_rad=math.radians(-2.5),
                cl_caero_flex_per_rad=1.4,
                cl_de_caero_flex_per_rad=0.08,
                sref=78.97,
                load_mode="physical_v2",
                return_diagnostics=True,
                alpha_man_rad=math.radians(32.0),
                de_man_rad=math.radians(-6.0),
                piston_calibration=(0.45, 0.06),
                cg_basic_m=cg,
                symmetrize=True,
            )
            self.assertFalse(diag["clipped"])
            self.assertFalse(diag["clamped"])
            self.assertAlmostEqual(sum(float(v[2]) for v in f_nodes.values()), diag["target_lift_N"], delta=1e-4)
            self.assertLess(diag["symmetry_stats"]["Fy_over_Fz"], 1e-12)
            self.assertLess(diag["symmetry_stats"]["Mx_over_Fz_m"], 1e-12)
            self.assertLess(diag["symmetry_stats"]["Mz_over_Fz_m"], 1e-12)


class Ch4V2MatlabAndPipelineStaticContractTests(unittest.TestCase):
    def test_run_ch4_coopt_contract_no_prior_bias_and_v2_features_present(self) -> None:
        src = (REPO_ROOT / "matlab/ch4_static/run_ch4_coopt.m").read_text(encoding="utf-8")
        # Deleted biased Halton prior & group priority order
        self.assertNotIn("projectHardware(child4", src)
        self.assertNotIn("[2 3 1 4]", src)
        self.assertNotRegex(src, r"1\.3\s*\+\s*0\.2\s*\*")
        # Required Ch4 v2 constructs
        for token in (
            "2d_pareto_normalized_utopia_knee_KA_vs_neg_bare_mass",
            "xns_discrete_stations",
            "6.6136, 7.5395, 8.4574, 9.3681, 10.2722, 11.1705",
            "stress_ratio_limit",
            "trim_elevator_limit_deg",
            "sm_min_ma0p6",
            "require_convex_hull",
            "ch4_build_hull",
            "ch4_check_hull",
            "factorial_2x2",
            "Delta_int",
            "thermal_soak_all_mach_177C",
            "MA37B_RT_Ch4_Static_Aeroelastic_v2/step6_7_coopt",
        ):
            self.assertIn(token, src)
        # Ensure 0.94 appears ONLY in option default (not hardcoded in 4 places)
        code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("%")]
        hits_094 = [ln for ln in code_lines if re.search(r"\b0\.94\b", ln)]
        self.assertEqual(len(hits_094), 1, f"Expected single parameterized 0.94 default, got: {hits_094}")

    def test_ch4_v2_pipeline_doe_and_stop_before_step9_contract(self) -> None:
        plan = ch4_v2_pipeline.build_doe120_plan(output_path=None)
        self.assertEqual((plan["train_full_box_count"], plan["train_lightweight_count"], plan["holdout_count"]), (80, 20, 20))
        train_mids = {s["morph_id"] for s in plan["samples"] if s["split"] == "train"}
        holdout_mids = {s["morph_id"] for s in plan["samples"] if s["split"] == "holdout"}
        self.assertFalse(train_mids & holdout_mids)

        # CLI must not offer Step 9 (60-case Fluent)
        with self.assertRaises(SystemExit):
            ch4_v2_pipeline._parse_args(["--step", "step9"])
        self.assertEqual(ch4_v2_pipeline.V2_THERMAL_PROFILE, "T177_2024T3")
        self.assertEqual(
            ch4_v2_pipeline.V2_REAL_FRAME_STATIONS_M,
            (6.6136, 7.5395, 8.4574, 9.3681, 10.2722, 11.1705),
        )


class Ch4V2Step9PreDeployContractTests(unittest.TestCase):
    def test_step9_isolation_guards_and_dual_node_fluent_caps(self) -> None:
        self.assertEqual(ch4_config.CH4_V2_STEP9_FLUENT_NODES, ("3389", "6002"))
        self.assertEqual(ch4_config.CH4_V2_STEP9_DIR.name, "step9_aero_backsub")
        self.assertEqual(ch4_config.CH4_V2_STEP9_VAL_ROOT.name, "MA37B_RT_Ch4_v2_Backsub_Validation")
        self.assertEqual(ch4_config.CH4_V2_STEP9_FLUENT_ROOT.name, "MA37B_RT_Ch4_v2_Backsub_Fluent_60cases")

        # Strict containment blocks legacy Step 9 & legacy ModelDesign paths
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_output_path(ch4_config.CH4_LEGACY_OUTPUT_ROOT / "step9_aero_backsub" / "x.json")
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_asset_path(
                ch4_config.MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_Static_Backsub_Fluent_60cases" / "x.json",
                kind="fluent",
            )
        with self.assertRaises(ValueError):
            ch4_config.ch4_v2_step9_asset_path(
                ch4_config.MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_Static_Backsub_Validation" / "x.msh",
                kind="validation",
            )

        # Node 6001 strictly rejected; 3389 primary 4x56=224 & fallback 3x72=216; 6002 1x68=68
        with self.assertRaises(ValueError):
            ch4_config.get_ch4_v2_fluent_node_spec("6001")
        with self.assertRaises(ValueError):
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=0)
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=4),
            {"workers": 4, "nproc": 56, "total_threads": 224},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("3389", available_licenses=3),
            {"workers": 3, "nproc": 72, "total_threads": 216},
        )
        self.assertEqual(
            ch4_config.resolve_ch4_v2_fluent_plan("6002", available_licenses=1),
            {"workers": 1, "nproc": 68, "total_threads": 68},
        )
        for node in ("3389", "6002"):
            spec = ch4_config.get_ch4_v2_fluent_node_spec(node)
            self.assertEqual(spec["remote_root"], "/home/panx/Documents/MA37B_RT_Ch4_v2_Backsub_Fluent_60cases")

    def test_step9_affine_12zone_wall_force_calibration_reproduces_ref_and_p5(self) -> None:
        from Nastran.ch4_aero_static import (
            LIFTING_SURFACES,
            compute_ch4_fluent_caero_interference,
            summarize_fluent_12zone_wall_forces,
        )

        # Construct twisted wing (alpha_ref=2.35 deg, large zero-AoA twist lift Fz0=120 kN, pure slope 3.2e6 N/rad)
        q_pa, sref = 19211.0, 77.5
        a_ref_deg, da_deg = 2.35, 5.0
        fz0_surf = 120000.0
        slope_surf = 3.2e6
        fz_ref_surf = fz0_surf + slope_surf * math.radians(a_ref_deg)
        fz_p5_surf = fz0_surf + slope_surf * math.radians(a_ref_deg + da_deg)
        zones_ref = {z: fz_ref_surf / len(LIFTING_SURFACES) for z in LIFTING_SURFACES}
        zones_ref["fuslage"] = 90000.0
        zones_p5 = {z: fz_p5_surf / len(LIFTING_SURFACES) for z in LIFTING_SURFACES}
        zones_p5["fuslage"] = 180000.0

        s_ref = summarize_fluent_12zone_wall_forces(zones_ref)
        self.assertAlmostEqual(s_ref["lifting_surfaces_fz_N"], fz_ref_surf, places=6)
        cal = compute_ch4_fluent_caero_interference(
            1.4,
            cz_caero_alpha_shape=-1.364,
            cz_caero_de=-0.22,
            fluent_lift_share_override={
                "alpha_ref_deg": a_ref_deg,
                "alpha_p5_deg": a_ref_deg + da_deg,
                "q_pa": q_pa,
                "sref": sref,
                "zone_fz_basic_N": zones_ref,
                "alpha_p5_zone_fz_basic_N": zones_p5,
                "cz_fluent_de": -0.18,
            },
            q_pa=q_pa,
            sref=sref,
        )
        self.assertEqual(cal["provenance"]["slope_mode"], "fluent_ref_alpha_p5_affine")
        self.assertAlmostEqual(cal["fz_surf_zero_N"], fz0_surf, places=4)
        exp_k = slope_surf / (q_pa * sref * 1.364)
        self.assertAlmostEqual(cal["k_surf_interf"], exp_k, places=10)
        # Exact reproduction at both alpha_ref and alpha_ref + 5 deg
        rec_ref = cal["fz_surf_zero_N"] + cal["k_surf_interf"] * q_pa * sref * 1.364 * math.radians(a_ref_deg)
        rec_p5 = cal["fz_surf_zero_N"] + cal["k_surf_interf"] * q_pa * sref * 1.364 * math.radians(a_ref_deg + da_deg)
        self.assertAlmostEqual(rec_ref, fz_ref_surf, places=4)
        self.assertAlmostEqual(rec_p5, fz_p5_surf, places=4)

    def test_step9_matlab_and_python_static_contracts(self) -> None:
        m_src = (REPO_ROOT / "matlab/ch4_static/ch4_step9_aero_backsub_eval.m").read_text(encoding="utf-8")
        for tok in (
            "direct_hf",
            "ch4_build_hull",
            "ch4_check_hull",
            "inside_61_hull",
            "hull_signed_dist",
            "T177_2024T3",
            "thermal_soak_all_mach_177C",
            "identity_already_at_target_rE",
            "native_soak_increments",
        ):
            self.assertIn(tok, m_src)

        p_src = (REPO_ROOT / "Nastran/ch4_v2_step9_fluent.py").read_text(encoding="utf-8")
        for tok in (
            "CH4_V2_STEP9_FLUENT_NODES",
            "wall_forces_zones.out",
            "fx-frd-zones",
            "fz-frd-zones",
            "if synced:",
            "fluent_lift_share_override=wf_override",
        ):
            self.assertIn(tok, p_src)
        # Ensure Stage B recalibration & SOL 101 use shape-specific fluent_rig["sref"] (not baseline refs["sref"])
        self.assertNotIn('sref=refs["sref"]', p_src)


if __name__ == "__main__":
    unittest.main()
