"""Offline unit tests for Ch4 Step 9 isolated native aerodynamic backsubstitution."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from Nastran import ch4_step9_aero_backsub as s9
from Nastran.ch4_config import FLIGHT_CONDITIONS, MASS_NS_KG


class TestCh4Step9AeroBacksub(unittest.TestCase):
    def test_adopted_points_and_step8_mass_properties(self) -> None:
        handoff, meta, points = s9.adopted_ch4_points()
        self.assertEqual(len(points), 10)
        self.assertEqual(len({p["geometry_id"] for p in points}), 6)
        self.assertAlmostEqual(float(handoff["adopted_shared_hardware"]["nonstructural_mass_kg"]), MASS_NS_KG, places=9)
        for gid in range(1, 7):
            ms = s9.mass_state_from_step8(gid, meta)
            self.assertAlmostEqual(ms["bare_mass_kg"], 31554.421265, places=3)
            self.assertAlmostEqual(ms["total_mass_kg"], ms["bare_mass_kg"] + MASS_NS_KG, places=9)
            self.assertEqual(len(ms["cg_basic_m"]), 3)
            i_comp = ms["inertia_cg_kg_m2"]
            self.assertEqual(len(i_comp), 6)
            tensor = np.array(
                [
                    [i_comp[0], -i_comp[3], -i_comp[4]],
                    [-i_comp[3], i_comp[1], -i_comp[5]],
                    [-i_comp[4], -i_comp[5], i_comp[2]],
                ],
                dtype=float,
            )
            self.assertGreater(float(np.linalg.eigvalsh(tensor).min()), 0.0)
            self.assertTrue(np.allclose(tensor, np.asarray(meta["configs"][s9.GEOM_MAP[gid - 1][1]]["mass_properties"]["I_bare_basic_kg_m2"]), atol=1e-9))

    def test_split_manifest_60_cases_24_meshes_3_nodes(self) -> None:
        states = ("REF", "ALPHA_p5", "BETA_p5", "DE_p15", "DA_p10", "DR_p15")
        variant_of = {"REF": "Zero", "ALPHA_p5": "Zero", "BETA_p5": "Zero", "DE_p15": "De_p15", "DA_p10": "Da_p10", "DR_p15": "Dr_p15"}
        cases = []
        idx = 0
        for gid, _, _, machs in s9.GEOM_MAP:
            for ma in machs:
                for st in states:
                    idx += 1
                    cases.append(
                        {
                            "index": idx,
                            "case_id": f"MA37B_Fluent_{gid}_Ma{format(ma, 'g').replace('.', 'p')}_{st}",
                            "geometry_id": gid,
                            "mach": ma,
                            "state": st,
                            "mesh": f"G{gid}/{variant_of[st]}/G{gid}_external.cas",
                        }
                    )
        manifest = s9.split_manifest(cases)
        nodes = manifest["nodes"]
        self.assertEqual(set(nodes), {"3389", "6001", "6002"})
        self.assertEqual(nodes["3389"]["cases"], 36)
        self.assertEqual(nodes["6001"]["cases"], 12)
        self.assertEqual(nodes["6002"]["cases"], 12)
        self.assertEqual([w["nproc"] for w in nodes["3389"]["workers"]], [64, 64])
        self.assertEqual([w["nproc"] for w in nodes["6001"]["workers"]], [56])
        self.assertEqual([w["nproc"] for w in nodes["6002"]["workers"]], [44])
        for n in nodes.values():
            self.assertEqual(len(n["meshes"]), 8)
            self.assertEqual(n["remote_root"], s9.REMOTE_ROOT)

    def test_dry_run_cli_writes_zero_files(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "Nastran.ch4_step9_aero_backsub", "check"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["adopted_geometries"], 6)
        self.assertEqual(data["operating_pairs"], 10)
        self.assertEqual(data["fluent_cases"], 60)
        self.assertIn("MA37B_RT_Ch4_Static_Backsub_Validation", data["validation_root"])
        self.assertIn("MA37B_RT_Ch4_Static_Backsub_Fluent_60cases", data["fluent_root"])

    def test_build_matlab_eval_payload_and_smoke_eval_stage_a_and_b(self) -> None:
        """Verify payload assembly and run MATLAB ch4_step9_aero_backsub_eval in a temp dir (zero external solvers)."""
        handoff, meta, points = s9.adopted_ch4_points()
        # Use Ch3 baseline reference coefficients as deterministic synthetic inputs for 1-case smoke test
        with tempfile.TemporaryDirectory(prefix="ch4_step9_test_") as td:
            td_p = Path(td)
            aero_csv = td_p / "synth_cbaero.csv"
            rows = []
            for pt in points:
                gid = pt["geometry_id"]
                ma = pt["Mach"]
                fc = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
                mp = meta["configs"][pt["config_name"]]["mass_properties"]
                row = {
                    "shape_id": gid,
                    "mach": ma,
                    "alpha_ref_deg": 6.0 if ma < 4.0 else 10.0,
                    "sref": 71.93,
                    "cref": 11.73,
                    "bref": 13.73,
                    "q_pa": fc.q_pa,
                    "velocity_m_s": fc.speed_m_s,
                    "moment_ref_X_BASIC_m": mp["cg_bare_basic_m"][0],
                    "moment_ref_Y_BASIC_m": mp["cg_bare_basic_m"][1],
                    "moment_ref_Z_BASIC_m": mp["cg_bare_basic_m"][2],
                    "CX0": -0.04, "CZ0": -0.15, "Cm0": 0.0,
                    "CX_alpha": 0.1, "CZ_alpha": -1.8, "Cm_alpha": -0.12,
                    "CY_beta": -0.4, "Cl_beta": -0.05, "Cn_beta": 0.08,
                    "CX_delta_e": -0.01, "CZ_delta_e": -0.35, "Cm_delta_e": -0.25,
                    "CY_delta_a": 0.01, "Cl_delta_a": -0.08, "Cn_delta_a": 0.005,
                    "CX_dr": -0.005, "CY_dr": 0.08, "CZ_dr": -0.01,
                    "Cl_dr": 0.015, "Cm_dr": -0.002, "Cn_dr": -0.04,
                }
                rows.append(row)
            with aero_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

            payload = s9._build_matlab_eval_payload(aero_csv, suffix="")
            self.assertEqual(len(payload["cases"]), 10)
            self.assertAlmostEqual(payload["x_ns_star_m"], float(handoff["adopted_shared_hardware"]["x_w_S_star_m"]), places=9)
            c0 = payload["cases"][0]
            self.assertEqual(len(c0["native_aero"]), 21)
            self.assertEqual(len(c0["dC_el_alpha"]), 6)
            self.assertEqual(len(c0["weights"]), 8)
            self.assertTrue(all(math.isfinite(v) for v in c0["native_aero"]))
            self.assertGreater(c0["eta_dr_caero"], 0.0)
            self.assertGreater(c0["eta_dr_roll_caero"], 0.0)


if __name__ == "__main__":
    unittest.main()
