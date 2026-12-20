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


class ClosingDiagnosticsTests(unittest.TestCase):
    def test_parse_bdf_shell_topology_handles_large_rbe3_and_small_ctria3(self) -> None:
        sample = """$ synthetic test bdf
GRID*                 10                1.0000000000D+002.0000000000D+00
*       3.0000000000D+00
GRID*                 11                1.1000000000D+002.0000000000D+00
*       3.0000000000D+00
GRID*                 12                1.0000000000D+002.1000000000D+00
*       3.0000000000D+00
GRID*                 99                1.0500000000D+002.0500000000D+00
*       3.0000000000D+00
CTRIA3      500113000012      10      11      12
CTRIA3,5002,13000022,10,12,11
RBE3*           14000001                              99          123456
*                     1.             123              10              11
*                     12
"""
        with tempfile.TemporaryDirectory() as tmp:
            bdf = pathlib.Path(tmp) / "test.bdf"
            bdf.write_text(sample, encoding="utf-8")
            grids, shells, rbe_ref, rbe_ind = parse_bdf_shell_topology(bdf)
        self.assertEqual(set(grids.keys()), {10, 11, 12, 99})
        self.assertAlmostEqual(grids[10][2], 3.0)
        self.assertEqual(shells[5001], (13000012, [10, 11, 12]))
        self.assertEqual(shells[5002], (13000022, [10, 12, 11]))
        self.assertEqual(rbe_ref, {99})
        self.assertEqual(rbe_ind, {10, 11, 12})


class SynthesisUnitTests(unittest.TestCase):
    def test_flatten_and_as_str_list(self) -> None:
        nested = [[{"id": r * 5 + c} for c in range(5)] for r in range(3)]
        flat = _flatten_records(nested)
        self.assertEqual(len(flat), 15)
        self.assertEqual(flat[14]["id"], 14)
        self.assertEqual(_as_str_list(None), [])
        self.assertEqual(_as_str_list("pm_a;r1_quality"), ["pm_a", "r1_quality"])
        self.assertEqual(_as_str_list(["modal_tracking"]), ["modal_tracking"])

    def test_build_summary_figures_and_report_strict_json_zero_warnings(self) -> None:
        def _mk_rec(shape: str, mach: float, ctrl: str, feasible: bool = True, jc: float = 0.25, jsd: float = 0.50, gla: float = 35.0, dr: float = 0.01) -> dict:
            return {
                "shape_name": shape,
                "mach": mach,
                "controller": ctrl,
                "zeta_s": 0.0,
                "imu_station": "imu_fwd",
                "feasible": feasible,
                "feasible_subspace_mac": feasible,
                "sigma_max": -0.05,
                "GM_dB": [10.0, 9.0, 11.0],
                "PM_deg": [55.0, 52.0, 60.0],
                "L_peak_el_dB": -8.5,
                "K_A_mach": 1.10,
                "J_C": jc,
                "J_S_D_component": jsd,
                "GLA_percent": gla,
                "flight_quality": {"pitch_dr_peak_deg": dr, "roll_t90_s": 0.8, "roll_hold_error_pct": 0.2, "roll_end_error_pct": 0.2, "r1_pass": dr <= 0.1},
                "subspace_diag": {"min_subspace_closed_mac": 0.99, "min_subspace_open_mac": 0.99, "min_cl_ol_mac": 0.999},
                "failed_gates": [] if feasible else ["r1_quality"],
            }

        m4_native_metrics = []
        m5_subspace = []
        m5_c1_opt, m5_c4p_fwd_z0, m5_c4p_mid_z0 = [], [], []
        m5_sstar64_c4, m5_sstar64_c4p, m2_sstar_csv, m4_native_cmp = [], [], [], []
        for idx, m in enumerate(MACHS):
            pm_tag = f"PM_D_star_Ma{str(f'{m:g}').replace('.', 'p') if m < 4 else str(int(m)) + 'p0'}"
            pm_stag = f"PM_S_star_Ma{str(f'{m:g}').replace('.', 'p') if m < 4 else str(int(m)) + 'p0'}"
            for sn in ("PF_D_star", pm_tag):
                feas = sn != "PF_D_star"
                m4_native_metrics.append({
                    "shape_name": sn, "mach": str(m), "controller": "C4", "zeta_s": "0.0",
                    "feasible": str(feas), "sigma_max_per_s": "-0.05", "min_GM_dB": "9.0",
                    "min_PM_deg": "52.0", "max_L_peak_el_dB": "-8.0", "min_qF_ratio": "4.0",
                    "minimum_elastic_zeta": "0.01", "minimum_closed_tracking_MAC": "0.75" if sn == "PF_D_star" else "0.99",
                    "minimum_open_tracking_MAC": "0.75" if sn == "PF_D_star" else "0.99",
                    "K_A_mach": "1.10" if sn.startswith("PM") else "1.07",
                    "J_C": "0.26", "J_S_D_component": "0.52", "GLA_percent": "40.0",
                    "WRBM_RMS_Nm": "1000.0", "tip_RMS_m": "0.005", "pitch_dr_peak_deg": "0.02",
                    "roll_t90_s": "0.8", "roll_hold_error_pct": "0.2", "roll_end_error_pct": "0.2",
                    "r1_pass": "True", "failed_gates": "modal_tracking" if sn == "PF_D_star" else "",
                })
                m5_subspace.append({
                    "shape_name": sn, "mach": m, "zeta_s": 0.0,
                    "min_single_closed_mac": 0.75 if sn == "PF_D_star" else 0.99,
                    "min_subspace_closed_mac": 0.985,
                    "single_basis_tracking_pass": sn != "PF_D_star",
                    "non_mac_gates_pass": True, "physical_subspace_tracking_pass": True,
                })
                m5_c1_opt.append(_mk_rec(sn, m, "C1_opt", feasible=True, dr=0.002))
                m5_c4p_fwd_z0.append(_mk_rec(sn, m, "C4p", feasible=True, dr=0.02))
                m5_c4p_mid_z0.append(_mk_rec(sn, m, "C4p", feasible=True, dr=0.02))
            for sname in ("M00_ref_S", "PF_S_star", pm_stag):
                m2_sstar_csv.append({
                    "case_name": sname, "mach": str(m), "label": "C4", "zeta_s": "0",
                    "feasible": "False", "sigma_max": "-0.02", "PM_min_deg": "46.0",
                    "L_peak_el_dB": "-7.0", "J_C": "0.35", "J_S_D_component": "0.60",
                    "GLA_percent": "20.0", "failed_gates": "r1_quality",
                })
                m5_sstar64_c4.append(_mk_rec(sname, m, "C4", feasible=(m < 4.5), jc=0.33, jsd=0.58))
                m5_sstar64_c4p.append(_mk_rec(sname, m, "C4p", feasible=(m < 4.5), jc=0.32, jsd=0.57))
            m4_native_cmp.append({
                "source": "M3_D3_04", "shape_name": "M00_ref", "mach": str(m),
                "feasible": str(m < 4.5), "J_C": "0.40", "J_S_D_component": "0.75",
                "GLA_percent": "10.0", "min_PM_deg": "50.0", "L_peak_el_dB": "-7.0",
            })

        data = {
            "ch4_handoff": {
                "adopted_shared_hardware": {
                    "x_g_star_mm": {"Lhead": -529.241, "Hbody": 11.284, "Wbody": -299.659},
                    "x_s_S_star": {"wi": 1.0543, "wo": 0.5186, "tail": 1.0091, "wr": 1.5},
                    "x_w_S_star_m": 6.849, "bare_mass_kg": 31554.42, "total_mass_kg": 35554.42,
                    "bare_mass_base_kg": 31665.31,
                },
                "strategies": {
                    k: {"native_K_A": 1.11, "per_mach": [{"Mach": m, "native_LD_ratio": 1.11} for m in MACHS]}
                    for k in ("M00_ref_on_S", "P_F_S_star_knee", "P_M_S_star_knee")
                },
            },
            "m1_modal": {"basis_status": "PASS", "selected_mode_ids": [7, 8, 9], "baseline_frequencies_Hz": [5.890877], "rbe_asymmetry_audit": {"left_rbe_count": 134, "right_rbe_count": 92}, "imu_stations_m": [6.614, 17.347, 24.353]},
            "m2_summary": {"adopted_subdivision": 7, "mesh_comparison_levels": [6, 7], "rfa_final_pass": 15, "pk_closure_pass": 15, "pk_minimum_mac_all15": 0.9979, "causal_gust_reference_basic_m": 10.0},
            "m2_mesh": [{"Qhh_max_relative": "0.0356"}],
            "m2_sstar_csv": m2_sstar_csv,
            "m3_selected": {"candidate": {"id": "D3_04", "structure": "S0", "x_s": [1.0543, 0.5186, 1.0091, 1.5], "x_w_m": 8.457}},
            "m3_candidates": [{} for _ in range(10)],
            "m3_ranking": [{"models_pass": "True"}],
            "m3_native": [{"subdivision": "7", "min_pk_mac": "0.998"}],
            "m3_d304_mass": {"bare_mass_kg": 31554.47, "total_mass_kg": 35554.47},
            "m4_summary": {"doe_evaluation_count": 24, "d5_evaluation_count": 75, "d5_model_pass_count": 15, "d5_expected_model_count": 15, "controller_counts": [], "failed_gate_counts": {}},
            "m4_domain": {"cooptimization": {"strict_all5_feasible": False}, "domains": {"C4_z00": {"per_mach": [0.2, 0.2, 0.1, 0.0, 0.0]}, "C4_z01": {"per_mach": [0.3, 0.3, 0.2, 0.0, 0.0]}}},
            "m4_blind": {"models": {"C4_z00_Ma0p6": {"blind_metrics": {"K_A_mach": {"RMS": 0.004, "max_absolute": 0.01}, "J_C": {"RMS": 0.007, "max_absolute": 0.02}, "J_S_D_component": {"RMS": 0.05, "max_absolute": 0.1}}}}},
            "m4_plan": {"shapes": [{"shape_name": "PF_D_star", "x_m": [10.0, -2.0, 500.0]}]},
            "m4_model_val": [{"minimum_PK_MAC": "0.9975"}],
            "m4_native_metrics": m4_native_metrics,
            "m4_native_cmp": m4_native_cmp,
            "m5_stress": {
                "status": "STRESS_HOTSPOT_DIAGNOSTICS_COMPLETE",
                "gate_convention": "p99.5",
                "global_worst_case": {
                    "shape_name": "PM_D_star_Ma8p0", "mach": 8.0, "fiber_count": 253762, "sigma_allow_MPa": 116.67,
                    "trim_ratio_percentiles": {"p90": 0.08, "p95": 0.12, "p99": 0.28, "p99_5": 0.39, "p99_9": 0.93, "max": 3.72},
                    "trim_exceed_1_count": 214, "trim_exceed_1_percent": 0.0843,
                    "c4_z00_trim_plus_gust_p99_5": 0.4013, "c4_z00_trim_plus_gust_max": 3.8034,
                    "top_k_pid_breakdown": [{"pid": 13000022, "role": "web", "count_in_top20": 10}],
                    "worst_element_id": 12100357, "worst_element_pid": 13000022,
                },
            },
            "m5_stress_top": [{"shape_name": "PM_D_star_Ma8p0", "mach": "8.0", "attached_to_rbe3": "True", "min_dist_to_rbe3_m": "0.0021"}],
            "m5_subspace": m5_subspace,
            "m5_c1_opt": m5_c1_opt,
            "m5_c4p_fwd_z0": m5_c4p_fwd_z0,
            "m5_c4p_fwd_z1": m5_c4p_fwd_z0,
            "m5_c4p_mid_z0": m5_c4p_mid_z0,
            "m5_sstar64_c4": m5_sstar64_c4,
            "m5_sstar64_c4p": m5_sstar64_c4p,
            "m5_stage2_d4": None,
        }
        cfg = {"objective": {"w_k": [0.2] * 5}, "hardware": {"mass_struct_max_kg": 31665.31}}
        summary = build_summary_json(data, cfg)
        dumped = json.dumps(summary, ensure_ascii=False, allow_nan=False)
        self.assertNotIn("NaN", dumped)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = pathlib.Path(tmp)
            figs = render_figures(data, summary, out_dir)
            self.assertEqual(len(figs), 3)
            for name in figs:
                p = out_dir / name
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 10_000)
            rep = render_report_md(summary, figs, out_dir)
            txt = rep.read_text(encoding="utf-8")
            self.assertNotIn("None", txt)
            self.assertIn(r"\mathrm{Ma}", txt)
            self.assertIn(r"\Delta", txt)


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
