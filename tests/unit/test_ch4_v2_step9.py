"""Unit tests for isolated Ch4 v2 Step 9 dual-node Fluent & dual-source backsubstitution."""

from __future__ import annotations

import json
import math
import unittest

from Nastran import ch4_v2_step9_fluent as s9
from Nastran.ch4_aero_static import compute_ch4_fluent_caero_interference


SAMPLE_WALL_FORCES_OUT = '''"wall-forces-zones"
"Iteration" "fx-frd-zones etc.."
("Iteration" "fx-frd-zones(elev)" "fx-frd-zones(fuslage)" "fx-frd-zones(l_aileron)" "fx-frd-zones(l_m_wing)" "fx-frd-zones(l_tail)" "fx-frd-zones(l_wing)" "fx-frd-zones(r_aileron)" "fx-frd-zones(r_m_wing)" "fx-frd-zones(r_tail)" "fx-frd-zones(r_wing)" "fx-frd-zones(l_rudder)" "fx-frd-zones(r_rudder)" "fz-frd-zones(elev)" "fz-frd-zones(fuslage)" "fz-frd-zones(l_aileron)" "fz-frd-zones(l_m_wing)" "fz-frd-zones(l_tail)" "fz-frd-zones(l_wing)" "fz-frd-zones(r_aileron)" "fz-frd-zones(r_m_wing)" "fz-frd-zones(r_tail)" "fz-frd-zones(r_wing)" "fz-frd-zones(l_rudder)" "fz-frd-zones(r_rudder)")
801 -1164.1 -84909.2 -701.9 -4821.3 -927.9 -4394.0 -701.4 -4847.3 -936.1 -4357.5 -471.4 -471.9 -9280.4 -202660.7 -9420.0 -51165.3 -5606.8 -75142.7 -9369.0 -51229.3 -5509.5 -74923.2 -1531.3 -1536.9
802 -1164.12 -84909.05 -701.97 -4821.32 -927.92 -4394.04 -701.41 -4847.36 -936.13 -4357.47 -471.39 -471.87 -9280.29 -202660.74 -9419.98 -51165.33 -5606.80 -75142.67 -9369.04 -51229.36 -5509.51 -74923.17 -1531.27 -1536.87
'''

SAMPLE_LMSTAT_22 = """
Users of anshpc_pack:  (Total of 100 licenses issued;  Total of 78 licenses in use)
Users of cfd_base:  (Total of 100 licenses issued;  Total of 21 licenses in use)
Users of cfd_solve_level1:  (Total of 100 licenses issued;  Total of 21 licenses in use)
Users of cfd_solve_level2:  (Total of 100 licenses issued;  Total of 21 licenses in use)
"""

SAMPLE_LMSTAT_10 = """
Users of anshpc_pack:  (Total of 100 licenses issued;  Total of 90 licenses in use)
Users of cfd_base:  (Total of 100 licenses issued;  Total of 21 licenses in use)
Users of cfd_solve_level1:  (Total of 100 licenses issued;  Total of 21 licenses in use)
Users of cfd_solve_level2:  (Total of 100 licenses issued;  Total of 21 licenses in use)
"""


def _mock_60_cases() -> list[dict]:
    cases = []
    idx = 0
    states = (
        ("REF", "Zero"),
        ("ALPHA_p5", "Zero"),
        ("BETA_p5", "Zero"),
        ("DE_p15", "De_p15"),
        ("DA_p10", "Da_p10"),
        ("DR_p15", "Dr_p15"),
    )
    for gid, _cfg, _sk, machs in s9.GEOM_MAP:
        for ma in machs:
            mtag = format(ma, "g").replace(".", "p")
            for st, var in states:
                idx += 1
                cases.append(
                    {
                        "index": idx,
                        "case_id": f"MA37B_Fluent_{gid}_Ma{mtag}_{st}",
                        "geometry_id": gid,
                        "mach": ma,
                        "state": st,
                        "mesh": f"MA37B_RT_Ch4_v2_Backsub_Validation_{gid}/{var}/MA37B_RT_Ch4_v2_Backsub_Validation_{gid}_external.cas",
                    }
                )
    return cases


class Ch4V2Step9UnitTests(unittest.TestCase):
    def test_adopted_v2_points_and_symmetric_mass(self) -> None:
        handoff, meta, pts = s9.adopted_ch4_v2_points()
        self.assertEqual(len(pts), 10)
        self.assertTrue(handoff["adopted_shared_hardware"]["x_w_S_star_is_real_frame_station"])
        self.assertAlmostEqual(handoff["adopted_shared_hardware"]["x_w_S_star_m"], 6.6136, places=4)
        for gid in range(1, 7):
            ms = s9.mass_state_from_step8_v2(gid, meta)
            self.assertGreater(ms["bare_mass_kg"], 25000.0)
            self.assertLess(abs(ms["cg_basic_m"][1]), 1e-12)
            self.assertEqual(len(ms["inertia_cg_kg_m2"]), 6)

    def test_dual_node_split_4x56_and_3x72_fallback_zero_6001(self) -> None:
        cases = _mock_60_cases()
        sp4 = s9.build_v2_split_manifest(cases, available_licenses_by_node={"3389": 7, "6002": 32})
        self.assertEqual(set(sp4["nodes"]), {"3389", "6002"})
        self.assertNotIn("6001", sp4["nodes"])
        n3 = sp4["nodes"]["3389"]
        n6 = sp4["nodes"]["6002"]
        self.assertEqual(n3["cases"], 48)
        self.assertEqual(len(n3["meshes"]), 16)
        self.assertEqual(len(n3["workers"]), 4)
        self.assertEqual([w["nproc"] for w in n3["workers"]], [56, 56, 56, 56])
        self.assertEqual([len(w["case_ids"]) for w in n3["workers"]], [12, 12, 12, 12])
        self.assertEqual(n3["total_threads"], 224)
        self.assertEqual(n6["cases"], 12)
        self.assertEqual(len(n6["meshes"]), 8)
        self.assertEqual(len(n6["workers"]), 1)
        self.assertEqual(n6["workers"][0]["nproc"], 68)
        self.assertEqual(n6["license_server"], "1055@192.168.110.5")

        # Auto-fallback on 3389 when only 3 concurrent Fluent workers are licensed
        sp3 = s9.build_v2_split_manifest(cases, available_licenses_by_node={"3389": 3, "6002": 1})
        self.assertEqual(len(sp3["nodes"]["3389"]["workers"]), 3)
        self.assertEqual([w["nproc"] for w in sp3["nodes"]["3389"]["workers"]], [72, 72, 72])
        self.assertEqual([len(w["case_ids"]) for w in sp3["nodes"]["3389"]["workers"]], [18, 18, 12])
        self.assertEqual(sp3["nodes"]["3389"]["total_threads"], 216)

    def test_lmstat_capacity_parser_and_watchdog_reserve(self) -> None:
        c22 = s9.parse_lmstat_fluent_capacity(SAMPLE_LMSTAT_22)
        self.assertEqual(c22["solver_free"], 79)
        self.assertEqual(c22["anshpc_pack_free"], 22)
        self.assertEqual(c22["max_concurrent_workers"], 7)

        c10 = s9.parse_lmstat_fluent_capacity(SAMPLE_LMSTAT_10)
        self.assertEqual(c10["anshpc_pack_free"], 10)
        self.assertEqual(c10["max_concurrent_workers"], 3)

        self.assertEqual(s9._watchdog_reserve_cores("6002", 68, 72), 2)
        self.assertLess(68 + s9._watchdog_reserve_cores("6002", 68, 72), 72)
        self.assertEqual(s9._watchdog_reserve_cores("3389", 56, 256), 16)

    def test_parse_wall_forces_and_affine_caero_override(self) -> None:
        parsed = s9.parse_wall_forces_zones_out(SAMPLE_WALL_FORCES_OUT, expected_iteration=802)
        self.assertEqual(parsed["iteration"], 802)
        self.assertGreater(parsed["zone_fz_basic_N"]["l_wing"], 75000.0)
        self.assertAlmostEqual(parsed["summary"]["total_fz_N"], -parsed["net_fz_frd_N"], places=1)
        self.assertAlmostEqual(parsed["summary"]["lifting_surface_fz_fraction"], 0.5925, delta=0.002)
        with self.assertRaises(ValueError):
            s9.parse_wall_forces_zones_out(SAMPLE_WALL_FORCES_OUT, expected_iteration=999)

        # Build REF + ALPHA_p5 per-shape override and verify exact affine calibration hook in ch4_aero_static
        ref_wf = {
            "alpha_deg": 2.35,
            "alpha_ref_deg": 2.35,
            "q_pa": 22745.0,
            "sref_m2": 52.8,
            "zone_fz_basic_N": parsed["zone_fz_basic_N"],
        }
        a5_zones = {k: v * 1.45 for k, v in parsed["zone_fz_basic_N"].items()}
        a5_wf = dict(ref_wf, alpha_deg=7.35, zone_fz_basic_N=a5_zones)
        wf_cases = {
            "MA37B_Fluent_3_Ma1p4_REF": ref_wf,
            "MA37B_Fluent_3_Ma1p4_ALPHA_p5": a5_wf,
        }
        ov = s9._build_per_shape_wall_force_override(
            3, 1.4, "PM_S_star_Ma1p4", {"CZ_delta_e_per_rad": -0.32}, wf_cases
        )
        self.assertIn("alpha_p5_zone_fz_basic_N", ov)
        self.assertIn("dfz_surf_dalpha_N_per_rad", ov)
        cal = compute_ch4_fluent_caero_interference(
            1.4,
            cz_caero_alpha_shape=-1.364,
            cz_caero_de=-0.22,
            fluent_lift_share_override=ov,
            q_pa=22745.0,
            sref=52.8,
        )
        self.assertIn(cal["provenance"]["slope_mode"], {"fluent_ref_alpha_p5_affine", "fluent_explicit_slope_affine"})
        self.assertTrue(cal["provenance"]["per_shape_override"])
        self.assertTrue(math.isfinite(cal["k_surf_interf"]) and 0.4 <= cal["k_surf_interf"] <= 3.5)
        self.assertTrue(math.isfinite(cal["fz_surf_zero_N"]))

    def test_portable_runner_12zone_injection_and_cli_check(self) -> None:
        with s9.isolated_v2_pipeline() as (_base, _doe, _p, pkg, _h, _m, _pts):
            runner_src = pkg.portable_runner()
        self.assertIn("fx-frd-zones", runner_src)
        self.assertIn("fz-frd-zones", runner_src)
        self.assertIn(s9.WALL_FORCES_REPORT_FILE, runner_src)
        self.assertIn(s9.WALL_FORCES_JSON_SUFFIX, runner_src)
        self.assertIn("MA37B_RT_Ch4_v2_Backsub_Fluent_60cases", runner_src)

        args = s9._parse_args(["check"])
        self.assertEqual(args.stage, "check")
        self.assertFalse(args.run)
        args_ref = s9._parse_args(["refresh-gid", "--only-gid", "4"])
        self.assertEqual(args_ref.only_gids_set, {4})
        with self.assertRaises(SystemExit):
            s9._parse_args(["refresh-gid"])
        with self.assertRaises(SystemExit):
            s9._parse_args(["stage-a", "--plots-only"])


if __name__ == "__main__":
    unittest.main()
