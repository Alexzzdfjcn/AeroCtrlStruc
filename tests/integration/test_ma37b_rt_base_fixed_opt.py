"""离线合成夹具：数据核验、完整后处理、图版QA与写入边界。"""
import ast
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from DOE_Calcu_process import run_ma37b_rt_base_fixed_opt as rt


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def inputs_fixture(source):
    from Nastran.wide_mach_atmosphere import atmosphere

    mass = []
    for shape in range(61):
        mass.append(dict(shape_id=shape, Lhead=shape, Hbody=shape/2, Wbody=-shape/3,
                         bare_mass_kg=32000., nonstructural_mass_kg=4000., total_mass_kg=36000.,
                         cg_x_m=17., cg_y_m=0., cg_z_m=.3))
    low, high, cases = [], [], []
    state_values = {"REF": (0, 0, 0, 0, 0), "ALPHA_p5": (5, 0, 0, 0, 0), "BETA_p5": (0, 5, 0, 0, 0),
                    "DE_p15": (0, 0, 15, 0, 0), "DA_p10": (0, 0, 0, 10, 0), "DR_p15": (0, 0, 0, 0, 15)}
    for mach, height, nz in zip(rt.MACHS, rt.HEIGHTS, rt.LOADS):
        atm = atmosphere(height*1000); speed = mach*atm["speed_of_sound_m_s"]
        q = .5*atm["density_kg_m3"]*speed**2
        for s in mass:
            l = dict(s, mach=mach, height_km=height, load_factor=nz, alpha_ref_deg=5., sref=82., cref=8., bref=15., q_pa=q)
            l.update({name: .01*(i+1)+s["shape_id"]*.0001 for i, name in enumerate(rt.COEFFICIENTS)})
            low.append(l)
            if s["shape_id"] not in rt.TRAIN | rt.HOLDOUT:
                continue
            h = dict(geometry_id=s["shape_id"], sample_use="拟合" if s["shape_id"] in rt.TRAIN else "独立验证",
                     lhead_mm=s["Lhead"], hbody_mm=s["Hbody"], wbody_mm=s["Wbody"], mach=mach,
                     height_km=height, load_factor=nz, mass_kg=36000., alpha_ref_deg=5., complete_six_states=True)
            h.update({state+"_status": "MONITOR_CONVERGED" for state in state_values})
            h.update({name if name.endswith("0") else name+"_per_rad": l[name]+.001 for name in rt.COEFFICIENTS})
            high.append(h)
            for state, values in state_values.items():
                c = {k: h[k] for k in ("geometry_id", "sample_use", "lhead_mm", "hbody_mm", "wbody_mm", "mach", "height_km", "load_factor", "mass_kg", "alpha_ref_deg")}
                c.update(case_id=f"{s['shape_id']}_{mach}_{state}", state=state, sref_m2=82., cref_m=8., bref_m=15., q_pa=q,
                         moment_origin_basic_m=[17., 0., .3], bare_mass_kg=32000., nonstructural_mass_kg=4000., total_mass_kg=36000.)
                c.update(dict(zip(("delta_alpha_deg", "beta_deg", "delta_e_deg", "delta_a_deg", "delta_r_deg"), values)))
                c["alpha_deg"] = 5 + values[0]; cases.append(c)
    root = source / "MA37B_RT_DOE_Base_61/results_analysis"
    write_csv(root / "structure_mass_properties.csv", mass)
    write_csv(root / "rt_base_61_cbaero_model_coefficients.csv", low)
    root = source / "MA37B_RT_Base_Fluent_5Mach_6states"
    write_csv(root / "results_analysis/MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv", high)
    rt.write_json(root / "cases_manifest.json", dict(coefficient_frame="FRD", mesh_unit="mm", cases=cases))
    mesh_root = source / "sculptor/MA37B_Base_New_RudderTwist"; mesh_root.mkdir(parents=True)
    stem = mesh_root / mesh_root.name
    cp = [[x, y, z, 1] for z in (-3000, 3000) for y in (-8000, 8000) for x in (0, 6000, 12000, 18000, 24000, 30000)]
    vol = "NUB 1\nNAME body\nNUBDEG 3 1 1\nNUBCPT 6 2 2\nCPT\n" + "\n".join(f"{i} "+" ".join(map(str, p)) for i, p in enumerate(cp)) + "\nENDCPT\nENDNUB\n"
    stem.with_suffix(".vol").write_text(vol, encoding="utf-8")
    stem.with_suffix(".def").write_text("deform_by_group Lhead 0\ndeform_by_group Hbody 0\ndeform_by_group Wbody 0\n", encoding="utf-8")
    xyz = np.array([[2, 0, 0], [26, -7, 0], [26, 7, 0], [18, 0, 2.5]], float)
    triangles = np.array([[1, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]]*3)
    words = [4, 12, 0, *xyz.T.ravel(), *triangles.ravel(), *np.column_stack([np.zeros(12), np.arange(1, 13)]).ravel()]
    stem.with_suffix(".msh").write_text(" ".join(map(str, words)), encoding="utf-8")


def results_fixture(root):
    folders = [root / f for f in ("stage1_multifidelity", "stage2_4d_kriging", "stage3_r1_3ch_selection", "results_analysis")]
    for folder in folders:
        folder.mkdir(parents=True)
    comparison, residuals, corrected = [], [], []
    for mach in rt.MACHS:
        for i, name in enumerate(rt.COEFFICIENTS):
            truth = np.array(sorted(rt.TRAIN | rt.HOLDOUT), float)*.001+.01*(i+1)
            lo = truth+.002; prediction = truth+.001
            comparison.append(dict(Mach=mach, coefficient=name, RMSE_CBAERO=.002, RMSE_corrected=.001, training_LOOCV_RMSE=.001, model="mean"))
            for geometry, t, l, p in zip(sorted(rt.TRAIN | rt.HOLDOUT), truth, lo, prediction):
                residuals.append(dict(geometry_id=geometry, sample_use="拟合" if geometry in rt.TRAIN else "独立验证", Mach=mach,
                                      coefficient=name, low=l, truth=t, prediction=p, residual=p-t))
        for geometry in range(61):
            corrected.append(dict(shape_id=geometry, mach=mach, **{n: .01 for n in rt.COEFFICIENTS}))
    write_csv(folders[0]/"holdout_comparison.csv", comparison); write_csv(folders[0]/"predictions_and_residuals.csv", residuals)
    write_csv(folders[0]/"corrected_all_geometries.csv", corrected)
    write_csv(folders[0]/"condition_summary.csv", [dict(Mach=m, improved_coefficients=21) for m in rt.MACHS])
    write_csv(folders[1]/"kriging_accuracy.csv", [dict(quantity=f"quantity_{i}", LOO_RMSE=.01, LOO_Q2=.99, LOO_NRMSE=.001) for i in range(117)])
    write_csv(folders[1]/"loo_end_to_end.csv", [dict(KA_exact=1+i/1000, KA_LOO=1+i/1000+.001, KA_error=.001, peak_error_deg=.01) for i in range(61)])
    search = []
    for method in ("PSO", "NSGA2"):
        for seed in (11, 23, 37, 53, 71):
            search.extend(dict(method=method, seed=seed, KA=1+i/100000, peak_de_deg=5+i/1000, violation=0) for i in range(4000))
    write_csv(folders[1]/"all_search_evaluations.csv", search)
    write_csv(folders[1]/"pareto_front.csv", [dict(KA=1+i/1000, peak_de_deg=5+i/10) for i in range(10)])
    write_csv(folders[1]/"static_representatives.csv", [dict(strategy="NSGA2_Knee", KA=1.05)])
    rows = []
    for strategy in ("Adopted_RT_Knee", "Shape0_at_adopted_xns"):
        for mach in rt.MACHS:
            r = dict(strategy=strategy, Mach=mach, r1_pass=True, no_saturation=True, sigma_max=-1,
                     static_feasible=True, trim_sample_covered=True, pitch_t90_s=.398, pitch_overshoot_pct=2,
                     pitch_hold_error_pct=0, roll_t90_s=.398, roll_hold_reach_pct=100, roll_overshoot_pct=1,
                     roll_hold_error_pct=0., roll_end_error_pct=0., roll_end_value_deg=0.,
                     roll_undershoot_deg=0., LD=3., trim_elevator_deg=5., SM=.1)
            r.update(J_alpha=0., J_phi=0., J_Ck=0., beta_peak_deg=0., roll_beta_peak_deg=0.,
                     pitch_dr_peak_deg=0., pitch_da_peak_deg=0., pitch_beta_peak_deg=0., pitch_phi_peak_deg=0.,
                     aileron_peak_deg=8., rudder_peak_deg=12., KA=1.05)
            r.update(LD_ratio=1.05, Cn_beta_dynamic=.1, detLN=.01, LCDP=.1, elevator_peak_deg=10.,
                     elevator_rate_peak_deg_s=30., aileron_rate_peak_deg_s=30., rudder_rate_peak_deg_s=30.)
            r.update({n: 10 for n in ("GM_e_dB", "GM_a_dB", "GM_r_dB")}); r.update({n: 60 for n in ("PM_e_deg", "PM_a_deg", "PM_r_deg")})
            r.update({f"weight_{i}": 1 for i in range(1, 9)}); rows.append(r)
            r["K_json"] = json.dumps(np.zeros((3, 8)).tolist())
    for name in ("representative_closed_loop", "all_closed_loop", "selected_closed_loop"):
        write_csv(folders[2]/(name+".csv"), rows)
    write_csv(folders[2]/"xns_scan.csv", [dict(geometry_candidate=1, x_ns_m=8+i*.05, KA=1+i*.001, peak_de_deg=5+i*.01, all_r1_pass=i>1) for i in range(12)])
    trajectories = []
    t = np.linspace(0, 15, 7501); f = rt.command_fraction(t)
    for strategy in ("Adopted_RT_Knee", "Shape0_at_adopted_xns"):
        for mach in rt.MACHS:
            for trial in ("pitch", "roll"):
                T = pd.DataFrame(dict(time_s=t, alpha_rad=np.deg2rad(5+2*f*(trial == "pitch")), beta_rad=np.zeros_like(t),
                                      p_rad_s=np.zeros_like(t), q_rad_s=np.zeros_like(t), r_rad_s=np.zeros_like(t),
                                      phi_rad=np.deg2rad(5*f*(trial == "roll")), elevator_rad=np.deg2rad(5-f),
                                      aileron_rad=np.deg2rad(f*(trial == "roll")), rudder_rad=np.deg2rad(.5*f*(trial == "roll")), strategy=strategy, Mach=mach, trial=trial))
                trajectories.append(T)
    pd.concat(trajectories).to_csv(folders[2]/"selected_trajectories.csv", index=False)
    a = dict(geometry_candidate=1, Lhead_mm=200., Hbody_mm=100., Wbody_mm=30., x_ns_m=8.3, KA=1.05, peak_de_deg=5.1)
    rt.write_json(folders[3]/"matlab_summary.json", dict(status="COMPLETED", adopted=a, reference_ld=[3]*5, solver_calls=0, smoke_mode=False))


class TestRTBase(unittest.TestCase):
    def test_roll_settling_and_terminal_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); results_fixture(root); data = rt.load_results(root)
            path = root/"stage3_r1_3ch_selection/selected_closed_loop.csv"
            selected = pd.read_csv(path)
            for field, value in (("roll_hold_error_pct", 3.1), ("roll_end_error_pct", 3.1),
                                 ("roll_overshoot_pct", 10.1), ("roll_t90_s", 4.01),
                                 ("roll_end_value_deg", .081)):
                changed = selected.copy(); changed[field] = changed[field].astype(float)
                changed.loc[changed.Mach.eq(12), field] = value
                changed.to_csv(path, index=False)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    rt.load_results(root)
            for time in (8., 15.):
                changed = {**data, "selected_trajectories": data["selected_trajectories"].copy()}
                part = changed["selected_trajectories"]
                part.loc[part.trial.eq("roll") & part.time_s.eq(time), "phi_rad"] += np.deg2rad(.2)
                with self.subTest(time=time), self.assertRaisesRegex(ValueError, "保持或15s归零"):
                    rt.audit_trajectories(changed)

    def test_pitch_decoupling_and_beta_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); results_fixture(root)
            data = rt.load_results(root)
            original = data["selected_trajectories"].copy()
            data["selected_trajectories"].loc[data["selected_trajectories"].trial.eq("pitch"), "rudder_rad"] = np.deg2rad(.2)
            with self.assertRaisesRegex(ValueError, "纯俯仰"):
                rt.audit_trajectories(data)
            data["selected_trajectories"] = original
            data["selected_trajectories"].loc[data["selected_trajectories"].trial.eq("roll"), "beta_rad"] = np.deg2rad(2.)
            with self.assertRaisesRegex(ValueError, "侧滑"):
                rt.audit_trajectories(data)
            path = root/"stage3_r1_3ch_selection/selected_closed_loop.csv"
            selected = pd.read_csv(path); selected["weight_4"] = selected.weight_4.astype(float)
            selected.loc[selected.strategy.eq("Adopted_RT_Knee"), "weight_4"] = .01
            selected.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "权重"):
                rt.load_results(root)

    def test_figure_symbols_and_negative_heatmap(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
        from matplotlib.patches import Rectangle
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); results_fixture(root); data = rt.load_results(root)
            table = data["holdout_comparison"]
            table.loc[table.Mach.eq(12) & table.coefficient.eq("Cn_dr"), "RMSE_corrected"] = .0024
            fig = rt.plot_validation(data); heat = fig.axes[0]
            self.assertEqual(set(rt.COEFFICIENT_SYMBOLS), set(rt.COEFFICIENTS))
            self.assertIsInstance(heat.images[0].norm, TwoSlopeNorm)
            self.assertEqual((heat.images[0].norm.vmin, heat.images[0].norm.vcenter, heat.images[0].norm.vmax), (-25, 0, 100))
            self.assertEqual(sum(isinstance(p, Rectangle) for p in heat.patches), 1)
            self.assertEqual(len([t for t in heat.texts if t.get_text().endswith("%")]), 105)
            self.assertTrue(all(t.get_text().startswith("$") for t in heat.get_xticklabels()))
            self.assertEqual(rt.layout_qa(fig)["panel_labels"], list("abcd"))
            plt.close(fig)

    def test_parser_defaults_and_invalid_smoke(self):
        self.assertEqual(rt.build_parser().parse_args([]).results_dir, rt.DEFAULT_RESULTS)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            rt.main(["--smoke-mode"])
        self.assertEqual(caught.exception.code, 2)

    def test_command_timing(self):
        np.testing.assert_allclose(rt.command_fraction([0, 1, 1.25, 1.5, 8, 8.25, 8.5, 15]), [0, 0, .5, 1, 1, .5, 0, 0], atol=1e-15)

    def test_vnote_lint(self):
        self.assertEqual(rt.lint_vnote(r"$\lvert\delta_e\rvert\le15^\circ$"), {"status": "PASSED"})
        for value in (r"\(x\)", "δe ≤ 15°", "$ x$", "$|x|$", "$$x$$", "$x"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rt.lint_vnote(value)

    def test_input_bom_and_manifest_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary); inputs_fixture(source)
            self.assertEqual(rt.audit_inputs(source)["converged_states"], 480)
            path = source/"MA37B_RT_Base_Fluent_5Mach_6states/cases_manifest.json"
            manifest = rt.read_json(path); manifest["cases"][0]["moment_origin_basic_m"][2] += .1; rt.write_json(path, manifest)
            with self.assertRaisesRegex(ValueError, "矩心"):
                rt.audit_inputs(source)

    def test_no_external_solver_calls(self):
        tree = ast.parse(Path(rt.__file__).read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess"]
        self.assertEqual(len(calls), 1)
        source = Path(rt.__file__).read_text(encoding="utf-8")
        self.assertIn('[executable, "-batch", code]', source)
        for name in ("ssh", "sculptor.exe", "cbaero.exe", "fluent.exe", "nastran.exe", "pointwise.exe"):
            self.assertNotIn(name, source.lower())

    def test_layout_rejects_overlap(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.text(.5, .5, "one"); ax.text(.5, .5, "two")
        with self.assertRaises(ValueError):
            rt.layout_qa(fig)
        plt.close(fig)

    def test_fixture_end_to_end_300dpi_and_no_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"results"; source = Path(temporary)/"source"
            inputs_fixture(source); results_fixture(root)
            reused = {}
            for stage in ("stage1_multifidelity", "stage2_4d_kriging"):
                (root/stage/"文件说明.txt").write_text("既有阶段说明保持原样\n", encoding="utf-8")
                reused.update({p: p.read_bytes() for p in (root/stage).iterdir() if p.is_file()})
            with patch.object(rt.subprocess, "run", side_effect=AssertionError("不可调用外部程序")):
                result = rt.postprocess(root, source=source)
            self.assertTrue(all(p.read_bytes() == content for p, content in reused.items()))
            self.assertEqual(result["solver_calls"], 0)
            self.assertEqual(len(result["layout_qa"]), 5)
            for name, qa in result["layout_qa"].items():
                self.assertEqual(qa["status"], "PASSED", name)
                self.assertEqual((qa["outside"], qa["overlaps"], qa["legend_data"]), (0, 0, 0))
                self.assertAlmostEqual(qa["dpi_metadata"][0], 300, places=2)
                expected = 16 if "roll_3ch" in name else 8 if "pitch_responses" in name else 4
                self.assertEqual(len(qa["panel_labels"]), expected)
            rt.lint_vnote((root/"results_analysis/ma37b_rt_base_fixed_opt_report.md").read_text(encoding="utf-8"))
            handoff = rt.read_json(root/"results_analysis/x_b_star_rt_candidate.json")
            self.assertEqual(handoff["x_s0_mm"], [7, 7, 7, 5])
            self.assertEqual(handoff["morphing_domain"]["wing_tip_twist_deg"], [-15, 15])
            self.assertEqual(handoff["control"]["closed_loop_states"], 14)
            self.assertEqual(handoff["native_backsubstitution_status"], "PENDING")
            self.assertEqual(handoff["rudder_model"]["even_source_rows"], [1, 3, 5])
            self.assertEqual(handoff["btt_quality"]["log10_weight_lower"][3], 0)
            self.assertEqual(handoff["btt_quality"]["rank_beta_penalty_per_deg"], .02)
            self.assertEqual(handoff["btt_quality"]["roll_end_error_limit_pct"], 3)
            self.assertEqual(handoff["btt_quality"]["duration_s"], 15)
            self.assertEqual(len(handoff["performance"]["roll_tracking"]), 5)
            self.assertEqual(handoff["performance"]["roll_tracking"][-1]["roll_end_error_pct"], 0)
            self.assertEqual(result["trajectory_audit"]["status"], "PASSED")
            path = root/"results_analysis/matlab_summary.json"; summary = rt.read_json(path); summary["smoke_mode"] = True; rt.write_json(path, summary)
            with self.assertRaisesRegex(ValueError, "冒烟"):
                rt.load_results(root)


if __name__ == "__main__":
    unittest.main()
