"""Offline zero-solver unit tests for Chapter 5 closing diagnostics and synthesis."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from Nastran.ch5_rt_ase.ch5_closing_diagnostics import parse_bdf_shell_topology
from Nastran.ch5_rt_ase.ch5_synthesis import (
    MACHS,
    _as_str_list,
    _flatten_records,
    build_summary_json,
    render_figures,
    render_report_md,
)
from Nastran.ch5_rt_ase.thermal_modulus_sweep import (
    REDUCTION_GRID,
    build_ch4_stress_linkage,
    run_postprocess,
    scale_thermal_modulus_parameters,
)


class ThermalModulusSweepTests(unittest.TestCase):
    def test_scale_thermal_modulus_parameters_matches_physical_laws(self) -> None:
        freq, wrbm, allow = scale_thermal_modulus_parameters([10.0, 20.0], [100.0, -50.0], 56.0, 35.0)
        self.assertAlmostEqual(float(freq[0]), 10.0 * (35.0 / 56.0) ** 0.5, places=6)
        self.assertAlmostEqual(float(wrbm[0]), 100.0 * (35.0 / 56.0), places=6)
        self.assertAlmostEqual(allow, 233.33333333333334 * 0.5, places=6)

    def test_build_ch4_stress_linkage_and_synthetic_postprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            sweep_dir = root / "sweep"
            sweep_dir.mkdir(parents=True)

            def _mk_stress(p995: float) -> dict:
                return {"maneuver_2p5g_stress": {"sigma_allow_mpa": 116.67, "lifting_surface_max_p995_mpa": p995, "stress_ratio_p995": p995 / 116.67}}

            s4 = {"configs": {k: {"per_mach": {t: _mk_stress(120.0 if t == "Ma8p0" else 70.0) for t in ("Ma4p0", "Ma8p0", "Ma12p0")}} for k in ("M00_ref", "PF_R_star", "PM_R_star_Ma4p0", "PM_R_star_Ma8p0", "PM_R_star_Ma12p0")}}
            s8 = {"native_configs": {k: {"per_mach": {t: _mk_stress(110.0 if t == "Ma8p0" else 60.0) for t in ("Ma4p0", "Ma8p0", "Ma12p0")}} for k in ("M00_ref_S", "PF_S_star", "PM_S_star_Ma4p0", "PM_S_star_Ma8p0", "PM_S_star_Ma12p0")}}
            p4, p8 = root / "s4.json", root / "s8.json"
            p4.write_text(json.dumps(s4), encoding="utf-8")
            p8.write_text(json.dumps(s8), encoding="utf-8")

            link = build_ch4_stress_linkage(p4, p8)
            self.assertEqual(len(link["entries"]), 18)

            for mach, tag in ((4.0, "4p0"), (8.0, "8p0"), (12.0, "12p0")):
                rows, crvs = [], []
                for red in REDUCTION_GRID:
                    e_new = 70.0 * (1.0 - red / 100.0)
                    for ctrl in ("C1_opt", "C4", "C4p"):
                        ase_ok = red <= 30 and ctrl != "C1_opt"
                        rows.append({
                            "shape_name": f"PM_D_star_Ma{tag}", "mach": mach, "reduction_pct": red,
                            "E_GPa": e_new, "sigma_allow_MPa": 233.333333 * (e_new / 70.0), "f1_Hz": 5.89 * (e_new / 70.0) ** 0.5,
                            "controller": ctrl, "ase_pass": ase_ok, "subspace_ase_pass": ase_ok, "native_static_scaled_pass": True,
                            "sigma_max": -0.01, "GM_min_dB": 9.0, "PM_min_deg": 50.0 if ase_ok else 38.0,
                            "L_peak_el_dB": -8.0 if ase_ok else 1.0, "min_elastic_zeta": 1e-4, "min_qF_ratio": 3.0,
                            "min_single_closed_mac": 0.99, "min_subspace_closed_mac": 0.99,
                            "J_C": 0.30, "J_S_D_component": 0.55, "GLA_percent": 30.0,
                            "wrbm_rms_Nm": 1000.0, "tip_rms_m": 0.002, "gust_stress_ratio": 0.4,
                            "static_2p5g_stress_ratio_scaled": 0.8,
                            "failed_gates": [] if ase_ok else ["pm_a"],
                            "flight_quality": {"pitch_t90_s": 1.0, "pitch_overshoot_pct": 1.0, "pitch_dr_peak_deg": 0.01, "roll_t90_s": 1.5, "roll_overshoot_pct": 0.5, "roll_hold_error_pct": 0.2, "roll_end_error_pct": 0.2, "r1_pass": ase_ok},
                        })
                        t = [0.0, 1.0, 5.0]
                        crvs.append({
                            "shape_name": f"PM_D_star_Ma{tag}", "mach": mach, "reduction_pct": red, "E_GPa": e_new,
                            "controller": ctrl, "ase_pass": ase_ok, "subspace_ase_pass": ase_ok,
                            "pitch_step": {"valid": True, "time_s": t, "alpha_deg": [0.0, 1.0, 2.0], "beta_deg": [0.0, 0.0, 0.0], "phi_deg": [0.0, 0.0, 0.0], "de_deg": [0.0, -2.0, -1.0], "da_deg": [0.0, 0.0, 0.0], "dr_deg": [0.0, 0.0, 0.0]},
                            "roll_step": {"valid": True, "time_s": t, "alpha_deg": [0.0, 0.0, 0.0], "beta_deg": [0.0, 0.1, 0.0], "phi_deg": [0.0, 2.5, 5.0], "de_deg": [0.0, 0.0, 0.0], "da_deg": [0.0, 1.0, 0.2], "dr_deg": [0.0, -0.5, 0.0]},
                        })
                (sweep_dir / f"thermal_sweep_Ma{tag}.json").write_text(json.dumps(rows), encoding="utf-8")
                (sweep_dir / f"thermal_sweep_curves_Ma{tag}.json").write_text(json.dumps(crvs), encoding="utf-8")

            summary = run_postprocess(sweep_dir, step4_path=p4, step8_path=p8, baseline_summary_path=root / "none.json")
            self.assertEqual(summary["record_count"], 54)
            res_dir = sweep_dir / "results_analysis"
            self.assertTrue((res_dir / "fig_thermal_modulus_metrics_sweep.png").stat().st_size > 10_000)
            self.assertTrue((res_dir / "fig_thermal_modulus_btt_responses.png").stat().st_size > 10_000)
            self.assertTrue((res_dir / "thermal_modulus_sweep_report.md").is_file())


if __name__ == "__main__":
    unittest.main()
