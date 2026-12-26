from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from Nastran import ch4_v2_pipeline as p
from Nastran.ch4_config import (
    CH4_OUTPUT_ROOT,
    CH4_V2_OUTPUT_ROOT,
    SIZING_KEYS,
    ch4_v2_output_path,
    load_ch3_strategies_with_trim,
)


class Ch4V2PipelineUnitTests(unittest.TestCase):
    def test_doe120_plan_counts_bounds_and_zero_leakage(self) -> None:
        plan = p.build_doe120_plan(output_path=None)
        self.assertEqual(plan["total_count"], 120)
        self.assertEqual(plan["train_count"], 100)
        self.assertEqual(plan["train_full_box_count"], 80)
        self.assertEqual(plan["train_lightweight_count"], 20)
        self.assertEqual(plan["holdout_count"], 20)
        self.assertEqual(len(plan["samples"]), 120)

        train_mids = {s["morph_id"] for s in plan["samples"] if s["split"] == "train"}
        holdout_mids = {s["morph_id"] for s in plan["samples"] if s["split"] == "holdout"}
        self.assertEqual(len(train_mids), 20)
        self.assertEqual(holdout_mids, {3, 31, 36, 60})
        self.assertFalse(train_mids & holdout_mids)

        d00 = plan["samples"][0]
        self.assertEqual(d00["sample_id"], "D00")
        self.assertEqual(d00["morph_id"], 0)
        for k in SIZING_KEYS:
            self.assertAlmostEqual(d00["x_s"][k], 1.0, places=12)

        lw = [s for s in plan["samples"] if s["subset"] == "lightweight_corner_train"]
        self.assertEqual(len(lw), 20)
        self.assertEqual({s["morph_id"] for s in lw}, train_mids)
        for s in lw:
            self.assertTrue(0.50 <= s["x_s"]["wi"] <= 0.78)
            self.assertTrue(0.50 <= s["x_s"]["wo"] <= 0.78)
            self.assertTrue(0.50 <= s["x_s"]["wr"] <= 0.78)
            self.assertTrue(0.50 <= s["x_s"]["tail"] <= 1.15)
            self.assertAlmostEqual(s["x_ns_m"], p.V2_X_NS_DOE_REF_M, places=6)

    def test_xw_audit_plan_uses_real_frame_stations(self) -> None:
        xw = p.build_xw_cg_stress_audit_plan(output_path=None)
        self.assertEqual(xw["total_cases"], 9)
        self.assertEqual(len(xw["cases"]), 9)
        stations = {round(c["x_ns_m"], 4) for c in xw["cases"]}
        self.assertEqual(stations, {6.6136, 7.5395, 8.4574})
        self.assertTrue(stations.issubset(set(p.V2_REAL_FRAME_STATIONS_M)))

    def test_ch3_inherited_configs_from_updated_handoff(self) -> None:
        ch3 = load_ch3_strategies_with_trim()
        cfgs = p._build_ch3_inherited_configs(ch3)
        self.assertEqual(len(cfgs), 7)
        names = [c["name"] for c in cfgs]
        self.assertEqual(names[0], "M00_ref")
        self.assertEqual(names[1], "PF_R_star")
        for c in cfgs:
            for ma in c["machs"]:
                row = c["per_mach_ch3"][ma]
                self.assertIn("trim_alpha_deg", row)
                self.assertIn("trim_elevator_deg", row)

    def test_audit_local_f06_and_logs_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ok_dir = root / "case_ok"
            ok_dir.mkdir()
            (ok_dir / "main_sol145.f06").write_text("NORMAL RUN\nEND OF JOB\n", encoding="utf-8")
            (ok_dir / "main_sol145.log").write_text("Analysis complete 0\n", encoding="utf-8")
            (ok_dir / "native_basis_compact.npz").write_bytes(b"npz")
            (ok_dir / "gaf_001.op4").write_text("1", encoding="utf-8")

            bad_dir = root / "case_fatal"
            bad_dir.mkdir()
            (bad_dir / "main_sol103.f06").write_text("USER FATAL MESSAGE 999\nEND OF JOB\n", encoding="utf-8")
            (bad_dir / "main_sol103.log").write_text("Analysis complete 20\n", encoding="utf-8")

            jobs = [
                {
                    "id": "j_ok",
                    "rel_dir": "case_ok",
                    "bdf": "main_sol145.bdf",
                    "required_outputs": ["native_basis.op4", "gaf_001.op4"],
                },
                {
                    "id": "j_bad",
                    "rel_dir": "case_fatal",
                    "bdf": "main_sol103.bdf",
                    "required_outputs": [".op2"],
                },
            ]
            res = p._audit_local_f06_and_logs(root, jobs)
            self.assertEqual(res["checked"], 2)
            self.assertEqual(res["passed"], 1)
            self.assertEqual(res["failed"], 1)
            reasons = set(res["failures"][0]["reasons"])
            self.assertIn("f06_FATAL", reasons)
            self.assertIn("log_nonzero_completion", reasons)
            self.assertIn("missing_.op2", reasons)

    def test_summarize_xw_stress_cg_audit(self) -> None:
        fake: dict[str, dict] = {}
        for xw, scale in ((6.6136, 1.04), (7.5395, 1.02), (8.4574, 1.00)):
            cid = f"XW_M00_ref_{p._xns_tag(xw)}"
            fake[cid] = {
                "morph_case": "M00_ref",
                "x_ns_m": xw,
                "freq_hz_first6": [4.0 * (1.0 + 0.01 * (scale - 1.0))] * 6,
                "per_mach": {
                    fc.name: {
                        "eta_de_caero": 0.90,
                        "maneuver_2p5g_stress": {
                            "lifting_surface_max_p995_area_weighted_mpa": 100.0 * scale,
                            "lifting_surface_max_p995_unweighted_mpa": 105.0 * scale,
                        },
                        "maneuver_2p5g_load_diagnostics": {
                            "alpha_man_deg": 5.0,
                            "de_man_deg": -2.0,
                            "surface_lift_fraction": 0.65,
                        },
                    }
                    for fc in p.V2_FLIGHT_CONDITIONS
                },
            }
        s = p.summarize_xw_stress_cg_audit(fake)
        self.assertAlmostEqual(s["max_abs_stress_shift_pct"], 4.0, places=6)
        self.assertAlmostEqual(s["max_abs_eta_de_shift"], 0.0, places=9)

    def test_mode_mirror_symmetry_classification(self) -> None:
        # 4 nodes: [left wing, right wing, left V-tail, right V-tail, centerline]
        # Symmetric V-tail mode (wingtips nodal = 0, V-tail +ux, -uy on mirror, +uz)
        u_sym = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.4, 0.8], [0.1, -0.4, 0.8], [0.2, 0.0, 0.3]],
            dtype=float,
        )
        mir_idx = [1, 0, 3, 2, 4]
        r_s, k_s = p._classify_mode_mirror_symmetry(u_sym, u_sym[mir_idx])
        self.assertEqual(k_s, "S")
        self.assertAlmostEqual(r_s, 1.0, places=12)

        # Antisymmetric V-tail/fuselage lateral mode (-ux, +uy, -uz on mirror; centerline uy != 0)
        u_anti = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.5, 0.7], [-0.1, 0.5, -0.7], [0.0, 0.3, 0.0]],
            dtype=float,
        )
        r_a, k_a = p._classify_mode_mirror_symmetry(u_anti, u_anti[mir_idx])
        self.assertEqual(k_a, "A")
        self.assertAlmostEqual(r_a, -1.0, places=12)

        # Mixed mode (only left side moves)
        u_mix = np.array(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            dtype=float,
        )
        r_m, k_m = p._classify_mode_mirror_symmetry(u_mix, u_mix[mir_idx])
        self.assertEqual(k_m, "MIXED")
        self.assertAlmostEqual(r_m, 0.0, places=12)

    def test_cli_validation_and_v2_path_isolation(self) -> None:
        args = p._parse_args(["--step", "step5", "--nodes", "3389,6002", "--smp", "1"])
        self.assertEqual(args.nodes_tuple, ("3389", "6002"))
        self.assertEqual(args.stress_metric, "area_weighted")
        with self.assertRaises(SystemExit):
            p._parse_args(["--step", "step5", "--postprocess-only", "--run"])
        with self.assertRaises(SystemExit):
            p._parse_args(["--step", "step5", "--plots-only"])
        with self.assertRaises(SystemExit):
            p._parse_args(["--step", "step3", "--nodes", "9999"])
        with self.assertRaises(ValueError):
            ch4_v2_output_path(CH4_OUTPUT_ROOT / "step5_doe_7d" / "foo.json")
        self.assertTrue(str(p.V2_STEP5_DIR).startswith(str(CH4_V2_OUTPUT_ROOT)))


if __name__ == "__main__":
    unittest.main()
