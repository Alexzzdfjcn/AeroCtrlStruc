#!/usr/bin/env python3
"""第 3 章（§3.3–§3.4，R4–R7）Python 汇总、绘图、报告与接口导出离线单元测试。"""
import csv
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'DOE_Calcu_process'))

import run_ma37b_morph_ch3_coopt as coopt  # noqa: E402


def write_csv(path, fieldnames, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_synthetic_matlab_outputs(rdir):
    """在临时目录构造与 morph_ch3_export.m 完全同构的最小自包含夹具。"""
    rdir = Path(rdir)
    rdir.mkdir(parents=True, exist_ok=True)

    # 1. Stage-1 & Stage-2 metrics
    s1_rows = []
    for ma in coopt.MACHS:
        for coef in ('CD0', 'CL0', 'Cm0', 'Cm_de_pos', 'Cm_de_neg'):
            s1_rows.append({
                'Mach': ma, 'coefficient': coef,
                'validation_rmse': 0.012, 'fluent_only_validation_rmse': 0.035,
            })
    write_csv(rdir / 'multifidelity_stage1_metrics.csv',
              ['Mach', 'coefficient', 'validation_rmse', 'fluent_only_validation_rmse'], s1_rows)
    write_csv(rdir / 'multifidelity_stage2_metrics.csv',
              ['Mach', 'coefficient', 'loocv_rmse'],
              [{'Mach': 0.6, 'coefficient': 'CD0', 'loocv_rmse': 0.004}])
    write_csv(rdir / 'multifidelity_61_corrected_aero.csv',
              ['id', 'case', 'Mach', 'CD0'],
              [{'id': 0, 'case': 'M00_ref', 'Mach': 0.6, 'CD0': 0.05}])

    # 2. Holdout 4-config aero & closed-loop (20 pts per model)
    aero_rows = []
    models_aero = ('True Fluent', 'CBAERO', 'Fluent-only', 'MF Stage-1', 'MF Stage-2 (57-pt out-of-sample)')
    err_scale = {'True Fluent': 0.0, 'CBAERO': 0.12, 'Fluent-only': 0.06,
                 'MF Stage-1': 0.015, 'MF Stage-2 (57-pt out-of-sample)': 0.02}
    for cid, cname in ((38, 'M38'), (55, 'M55'), (56, 'M56'), (58, 'M58')):
        for ma in coopt.MACHS:
            for coef, base_v in (('CL0', 0.3 + 0.02 * cid / 50.0), ('Cm0', -0.05 - 0.01 * ma / 12.0)):
                for m in models_aero:
                    e = err_scale[m] * (1.0 if cid % 2 == 0 else -1.0)
                    aero_rows.append({
                        'id': cid, 'case': cname, 'Mach': ma, 'coefficient': coef,
                        'model': m, 'true_fluent': base_v, 'signed_error': e,
                    })
    write_csv(rdir / 'holdout_4pt_aero_comparison.csv',
              ['id', 'case', 'Mach', 'coefficient', 'model', 'true_fluent', 'signed_error'], aero_rows)

    cl_fields = [
        'id', 'case', 'Mach', 'model',
        'true_static_feasible', 'static_feasible',
        'true_R1_feasible', 'R1_feasible', 'R1_feasible_equal',
        'true_all_feasible', 'all_feasible',
        'true_LD', 'LD', 'LD_error',
        'true_trim_elevator_deg', 'trim_elevator_deg', 'trim_elevator_deg_error',
        'trim_alpha_deg_error', 'SM_error', 'Cn_beta_dynamic_error',
        'true_J_Ck', 'J_Ck', 'J_Ck_error', 'shared_true_xc_J_Ck_error',
        'GM_min_db_error', 'PM_min_deg_error',
    ]
    cl_rows = []
    for m in ('MF Stage-1', 'MF Stage-2 (57-pt out-of-sample)'):
        for cid, cname in ((38, 'M38'), (55, 'M55'), (56, 'M56'), (58, 'M58')):
            for k, ma in enumerate(coopt.MACHS):
                infeas = (cid == 56 and ma == 4.0)
                t_ld = 2.6 - 0.1 * k + 0.002 * cid
                t_de = -45.0 if infeas else (-8.0 - 1.2 * k + 0.03 * cid)
                t_jc = 0.56 - 0.02 * k + 0.0005 * cid
                de_err = 3.2 if infeas else 0.25
                ld_err = 0.015
                jc_err = 0.004
                cl_rows.append({
                    'id': cid, 'case': cname, 'Mach': ma, 'model': m,
                    'true_static_feasible': not infeas, 'static_feasible': not infeas,
                    'true_R1_feasible': not infeas, 'R1_feasible': not infeas, 'R1_feasible_equal': True,
                    'true_all_feasible': not infeas, 'all_feasible': not infeas,
                    'true_LD': t_ld, 'LD': t_ld + ld_err, 'LD_error': ld_err,
                    'true_trim_elevator_deg': t_de, 'trim_elevator_deg': t_de + de_err, 'trim_elevator_deg_error': de_err,
                    'trim_alpha_deg_error': 0.04, 'SM_error': 0.005, 'Cn_beta_dynamic_error': 0.0002,
                    'true_J_Ck': t_jc, 'J_Ck': t_jc + jc_err, 'J_Ck_error': jc_err,
                    'shared_true_xc_J_Ck_error': 0.005, 'GM_min_db_error': 0.25, 'PM_min_deg_error': 0.40,
                })
    write_csv(rdir / 'holdout_4pt_closedloop_comparison.csv', cl_fields, cl_rows)

    # 3. Strict non-dominated Pareto fronts (PF dominated by PM)
    pf_pts = [(1.070, 0.520), (1.082, 0.524), (1.090, 0.538)]
    pm_pts = [(1.080, 0.506), (1.095, 0.514), (1.104, 0.528), (1.110, 0.542)]
    pf_fields = ['K_A', 'J_C', 'candidate_id_Ma0.6', 'candidate_id_Ma1.4',
                 'candidate_id_Ma4', 'candidate_id_Ma8', 'candidate_id_Ma12']
    write_csv(rdir / 'pareto_PF_joint.csv', pf_fields, [
        {'K_A': ka, 'J_C': jc, 'candidate_id_Ma0.6': i + 1, 'candidate_id_Ma1.4': i + 1,
         'candidate_id_Ma4': i + 1, 'candidate_id_Ma8': i + 1, 'candidate_id_Ma12': i + 1}
        for i, (ka, jc) in enumerate(pf_pts)
    ])
    write_csv(rdir / 'pareto_PM_joint.csv', pf_fields, [
        {'K_A': ka, 'J_C': jc, 'candidate_id_Ma0.6': i + 10, 'candidate_id_Ma1.4': i + 20,
         'candidate_id_Ma4': i + 30, 'candidate_id_Ma8': i + 40, 'candidate_id_Ma12': i + 50}
        for i, (ka, jc) in enumerate(pm_pts)
    ])
    write_csv(rdir / 'pareto_PM_per_mach.csv',
              ['candidate_id', 'Mach', 'm_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg'],
              [{'candidate_id': 10 + k, 'Mach': ma, 'm_wing_SF_deg': 5.0 * k,
                'm_wing_HL_mm': 500.0 * k, 'tail_deg': 10.0} for k, ma in enumerate(coopt.MACHS)])

    # 4. 10 strategies summary & per-Mach details
    strat_specs = [
        (coopt.STRAT_BASE_DEF, 1.000, 0.600, False, 4, 4),
        (coopt.STRAT_BASE_OPT, 1.000, 0.529, False, 4, 5),
        (coopt.STRAT_PF_SEQ, 1.090, 0.538, True, 5, 5),
        (coopt.STRAT_PM_SEQ, 1.110, 0.542, True, 5, 5),
        (coopt.STRAT_PF_KNEE, 1.082, 0.524, True, 5, 5),
        (coopt.STRAT_PM_KNEE, 1.095, 0.514, True, 5, 5),
        (coopt.STRAT_PM_MAX, 1.110, 0.542, True, 5, 5),
        (coopt.STRAT_PM_MIN, 1.080, 0.506, True, 5, 5),
        (coopt.STRAT_PF_DISC, 1.076, 0.528, True, 5, 5),
        (coopt.STRAT_PM_DISC, 1.088, 0.519, True, 5, 5),
    ]
    write_csv(rdir / 'strategy_comparison_summary.csv',
              ['strategy', 'K_A', 'J_C', 'all_feasible', 'static_feasible_count', 'R1_feasible_count',
               'x_ns_m', 'response_elevator_in_15deg', 'response_aileron_in_10deg',
               'xc_evaluations_per_condition', 'status'],
              [{
                  'strategy': name, 'K_A': ka, 'J_C': jc, 'all_feasible': ok,
                  'static_feasible_count': sc, 'R1_feasible_count': rc, 'x_ns_m': 7.35,
                  'response_elevator_in_15deg': True, 'response_aileron_in_10deg': True,
                  'xc_evaluations_per_condition': 73, 'status': 'EVALUATED',
              } for name, ka, jc, ok, sc, rc in strat_specs])

    det_fields = [
        'strategy', 'Mach', 'n_z', 'm_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg',
        'xc_attitude', 'xc_integral', 'xc_input',
        'mass_kg', 'cg_basic_x_m', 'cg_basic_y_m', 'cg_basic_z_m',
        'Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2',
        'trim_alpha_deg', 'trim_elevator_deg', 'LD', 'LD_ratio', 'SM',
        'Cn_beta_dynamic', 'LCDP', 'J_Ck', 'GM_min_db', 'PM_min_deg',
        'elevator_peak_deg', 'aileron_peak_deg', 'beta_peak_deg',
        'pitch_rise_time_90_s', 'pitch_overshoot_pct', 'pitch_hold_end_deg',
        'pitch_hold_error_pct', 'roll_hold_end_deg', 'roll_hold_reach_pct', 'fq_pass',
        'static_feasible', 'R1_feasible', 'all_feasible',
        'trim_elevator_in_15deg', 'response_elevator_in_15deg', 'response_aileron_in_10deg',
        'nearest_sample_id', 'nearest_distance_u', 'inside_training_hull',
    ]
    nz_list = (1.0, 1.0, 1.0, 0.89, 0.75)
    det_rows = []
    for name, ka, jc, ok, _, _ in strat_specs:
        for k, ma in enumerate(coopt.MACHS):
            is_base = name in (coopt.STRAT_BASE_DEF, coopt.STRAT_BASE_OPT)
            sf = 0.0 if is_base else (22.0 if 'P_F' in name else (-10.0 + 12.0 * k))
            hl = 0.0 if is_base else (1200.0 if 'P_F' in name else (300.0 + 450.0 * k))
            tl = 0.0 if is_base else (26.0 if 'P_F' in name else (8.0 + 5.0 * k))
            de = -31.19 if (is_base and ma == 4.0) else (-6.5 - 1.5 * k)
            stat_ok = not (is_base and ma == 4.0)
            det_rows.append({
                'strategy': name, 'Mach': ma, 'n_z': nz_list[k],
                'm_wing_SF_deg': sf, 'm_wing_HL_mm': hl, 'tail_deg': tl,
                'xc_attitude': 4.0, 'xc_integral': 1.0, 'xc_input': 16.0,
                'mass_kg': 35535.26710577486, 'cg_basic_x_m': 11.2, 'cg_basic_y_m': 0.0, 'cg_basic_z_m': 0.1,
                'Ixx_kg_m2': 1.2e5, 'Iyy_kg_m2': 8.5e5, 'Izz_kg_m2': 9.1e5,
                'Ixy_kg_m2': 0.0, 'Ixz_kg_m2': 1.5e4, 'Iyz_kg_m2': 0.0,
                'trim_alpha_deg': 6.0 + 1.5 * k, 'trim_elevator_deg': de,
                'LD': 2.8 - 0.18 * k, 'LD_ratio': ka, 'SM': 0.04 + 0.01 * k,
                'Cn_beta_dynamic': 0.02 + 0.005 * k, 'LCDP': 0.01,
                'J_Ck': jc + 0.01 * (k - 2), 'GM_min_db': 10.0 + 3.0 * k, 'PM_min_deg': 59.5 + 1.0 * k,
                'elevator_peak_deg': abs(de) + 2.5, 'aileron_peak_deg': 4.2, 'beta_peak_deg': 0.25,
                'pitch_rise_time_90_s': 'Inf' if (name == coopt.STRAT_BASE_DEF and ma == 12.0) else (1.1 + 0.3 * k),
                'pitch_overshoot_pct': 6.5 + 0.6 * k,
                'pitch_hold_end_deg': 1.99, 'pitch_hold_error_pct': 0.5,
                'roll_hold_end_deg': 4.8 - 0.05 * k, 'roll_hold_reach_pct': 96.0 - 1.0 * k,
                'fq_pass': stat_ok and name != coopt.STRAT_BASE_DEF,
                'static_feasible': stat_ok, 'R1_feasible': stat_ok and name != coopt.STRAT_BASE_DEF, 'all_feasible': stat_ok and name != coopt.STRAT_BASE_DEF,
                'trim_elevator_in_15deg': abs(de) <= 15.0,
                'response_elevator_in_15deg': abs(de) + 2.5 <= 15.0,
                'response_aileron_in_10deg': True,
                'nearest_sample_id': 12 + k, 'nearest_distance_u': 0.08 + 0.01 * k,
                'inside_training_hull': True,
            })
    write_csv(rdir / 'strategy_per_mach_details.csv', det_fields, det_rows)

    write_csv(rdir / 'contribution_decomposition.csv',
              ['from_strategy', 'to_strategy', 'effect', 'delta_K_A', 'delta_J_C', 'both_feasible'],
              [{'from_strategy': coopt.STRAT_PF_KNEE, 'to_strategy': coopt.STRAT_PM_KNEE,
                'effect': 'allow_per_Mach_morph_with_equal_controller_freedom',
                'delta_K_A': 0.013, 'delta_J_C': -0.010, 'both_feasible': True}])

    # 5. Selected trajectories (alpha trial at Ma 0.6, 1.4, 4, 12)
    tr_rows = []
    for strat in (coopt.STRAT_BASE_OPT, coopt.STRAT_PF_KNEE, coopt.STRAT_PM_KNEE):
        for ma in (0.6, 1.4, 4.0, 12.0):
            for step in range(76):
                t = step * 0.2
                da_deg = 2.0 if 1.5 <= t <= 8.0 else 0.0
                de_deg = -10.0 - 2.0 * (1.0 if 1.0 <= t <= 2.0 else 0.0)
                tr_rows.append({
                    'time_s': t, 'alpha_rad': (8.0 + da_deg) * 3.1415926535 / 180.0,
                    'beta_rad': 0.0, 'phi_rad': 0.0,
                    'elevator_rad': de_deg * 3.1415926535 / 180.0, 'aileron_rad': 0.0,
                    'strategy': strat, 'Mach': ma, 'trial': 'alpha',
                })
                # 同步写入滚转阶跃轨迹（覆盖图 5 绘图与报告动态指标汇总）
                if ma >= 4.0 and 1.0 <= t < 2.2:
                    dphi_deg = -1.8 if strat == coopt.STRAT_PM_KNEE else -2.2
                elif 1.5 <= t <= 8.0:
                    dphi_deg = 4.9 if ma >= 4.0 else 5.0
                else:
                    dphi_deg = 0.0
                beta_deg = (0.7 if strat == coopt.STRAT_PM_KNEE else 0.9) * (1.0 if 1.2 <= t <= 2.4 else 0.0)
                ail_deg = (6.5 if strat == coopt.STRAT_PM_KNEE else 8.5) * (1.0 if 1.0 <= t <= 2.0 else 0.0)
                tr_rows.append({
                    'time_s': t, 'alpha_rad': 8.0 * 3.1415926535 / 180.0,
                    'beta_rad': beta_deg * 3.1415926535 / 180.0,
                    'phi_rad': dphi_deg * 3.1415926535 / 180.0,
                    'elevator_rad': -10.0 * 3.1415926535 / 180.0,
                    'aileron_rad': ail_deg * 3.1415926535 / 180.0,
                    'strategy': strat, 'Mach': ma, 'trial': 'roll',
                })
    write_csv(rdir / 'selected_trajectories.csv',
              ['time_s', 'alpha_rad', 'beta_rad', 'phi_rad', 'elevator_rad', 'aileron_rad', 'strategy', 'Mach', 'trial'],
              tr_rows)

    # 6. Back-substitution candidates
    write_csv(rdir / 'backsubstitution_candidates.csv',
              ['m_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg', 'nearest_sample_id',
               'nearest_distance_u', 'inside_training_hull', 'status',
               'is_representative_strategy', 'used_by_strategies', 'used_at_machs'],
              [
                  {'m_wing_SF_deg': 22.0, 'm_wing_HL_mm': 1200.0, 'tail_deg': 26.0,
                   'nearest_sample_id': 12, 'nearest_distance_u': 0.09, 'inside_training_hull': True,
                   'status': 'SURROGATE_SELECTED_NATIVE_BACKSUBSTITUTION_REQUIRED',
                   'is_representative_strategy': 'true', 'used_by_strategies': coopt.STRAT_PF_KNEE,
                   'used_at_machs': '0.6;1.4;4;8;12'},
                  {'m_wing_SF_deg': 2.0, 'm_wing_HL_mm': 750.0, 'tail_deg': 13.0,
                   'nearest_sample_id': 23, 'nearest_distance_u': 0.07, 'inside_training_hull': True,
                   'status': 'SURROGATE_SELECTED_NATIVE_BACKSUBSTITUTION_REQUIRED',
                   'is_representative_strategy': 'true', 'used_by_strategies': coopt.STRAT_PM_KNEE,
                   'used_at_machs': '1.4'},
                  {'m_wing_SF_deg': 35.0, 'm_wing_HL_mm': 1800.0, 'tail_deg': 22.0,
                   'nearest_sample_id': 40, 'nearest_distance_u': 0.11, 'inside_training_hull': False,
                   'status': 'SURROGATE_SELECTED_NATIVE_BACKSUBSTITUTION_REQUIRED',
                   'is_representative_strategy': 'false', 'used_by_strategies': 'Pareto_front_only',
                   'used_at_machs': '4'},
              ])

    # 7. MATLAB summary JSON
    (rdir / 'chapter3_coopt_summary.json').write_text(json.dumps({
        'status': 'COMPLETED_WITH_SURROGATE_AND_COVERAGE_LIMITATIONS',
        'bare_mass_kg': 31535.26710577486,
        'nonstructural_mass_kg': 4000.0,
        'total_mass_kg': 35535.26710577486,
        'x_ns_m': 7.35,
        'controller_grid_evaluations': 49,
        'controller_local_evaluations': 24,
        'flying_qualities_limits': {
            'pitch_rise_time_90_max_s': 3.0,
            'pitch_overshoot_max_pct': 15.0,
            'pitch_hold_error_max_pct': 5.0,
            'roll_hold_reach_min_pct': 85.0,
        },
        'xc_bounds': {
            'lower': [0.001, 0.0625, 0.004],
            'upper': [16.0, 4096.0, 256.0],
        },
        'external_solver_calls': 0,
        'rk4_backend': 'MEX_C_TEMPDIR',
    }, indent=2), encoding='utf-8')


class TestCh3MorphCooptPostprocess(unittest.TestCase):
    def test_report_recomputes_baseline_feasibility_narrative(self):
        with tempfile.TemporaryDirectory() as tmp:
            build_synthetic_matlab_outputs(tmp)
            data,audit=coopt.load_and_audit_results(tmp)
            for row in data['strategies']:
                if row['strategy'] in (coopt.STRAT_BASE_DEF,coopt.STRAT_BASE_OPT):
                    row['static_feasible_count']=5
            for row in data['details']:
                if row['strategy'] in (coopt.STRAT_BASE_DEF,coopt.STRAT_BASE_OPT) and float(row['Mach'])==4:
                    row.update(trim_elevator_deg=-12.,static_feasible=True,R1_feasible=True)
            handoff=coopt.build_chapter4_handoff(data,audit)
            report=coopt.generate_report(tmp,data,audit,handoff,{})
            text=report.read_text(encoding='utf-8')
            self.assertIn('其五工况静态可行数为 5/5',text)
            self.assertIn('处于静配平舵限内',text)
            self.assertNotIn('仅 4/5 静态可行',text)
            self.assertNotIn('控制器无法消除',text)

    def test_parametric_hardware_propagates_to_all_products(self):
        from matplotlib.figure import Figure
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp)/'results_analysis'
            build_synthetic_matlab_outputs(rdir)
            summary = json.loads((rdir/'chapter3_coopt_summary.json').read_text(encoding='utf-8'))
            summary.update(x_ns_m=8.5, bare_mass_kg=32001., total_mass_kg=36001.,
                           baseline_thickness_mm=[7,7,7,5], reference_ld=[2,3,4,5,6],
                           legacy_reference_ld=[3,4,5,6,7], mass_csv='new_mass.csv')
            (rdir/'chapter3_coopt_summary.json').write_text(json.dumps(summary), encoding='utf-8')
            xb = Path(tmp)/'adopted.json'
            xb.write_text(json.dumps(dict(parameters_mm=[1,2,3], x_ns_m=8.5,
                                         x_s0_reference='UniformLiftingSurface_7_7_7_5_mm')), encoding='utf-8')
            calibration = Path(tmp)/'calibration.json'
            calibration.write_text(json.dumps(dict(calibration_rule='feasible Pareto Knee')), encoding='utf-8')
            texts = []
            original = Figure.savefig
            def capture(figure, *args, **kwargs):
                from matplotlib.text import Text
                texts.extend(t.get_text() for t in figure.findobj(Text))
                return original(figure, *args, **kwargs)
            with patch.object(Figure, 'savefig', capture), patch.object(coopt.subprocess, 'run', side_effect=AssertionError('unexpected solver')):
                self.assertEqual(coopt.main(['--results-dir', str(rdir), '--x-b-star', str(xb),
                                            '--calibration-summary', str(calibration)]), 0)
            hardware = coopt.read_json(rdir/'chapter3_adopted_morph_strategies.json')['shared_hardware']
            self.assertEqual(hardware['x_w_R_star_m'], 8.5)
            self.assertEqual(hardware['x_ns_basic_m'], [8.5,0,0])
            self.assertEqual(hardware['baseline_thickness_mm'], [7,7,7,5])
            self.assertEqual(hardware['bare_mass_kg'], 32001.)
            self.assertEqual(hardware['reference_ld'], [2,3,4,5,6])
            self.assertEqual(hardware['legacy_reference_ld'], [3,4,5,6,7])
            self.assertEqual(hardware['x_g_star_mm'], [1,2,3])
            md = (rdir/'ma37b_morph_ch3_coopt_report.md').read_text(encoding='utf-8')
            task = (rdir.parent/'任务说明.txt').read_text(encoding='utf-8')
            current_md = '\n'.join(line for line in md.splitlines() if not line.startswith('| 纵向站位 (m) |'))
            for content in [current_md, task, '\n'.join(texts), json.dumps(hardware)]:
                for stale in ('7.35', '31535.27', '35535.27', '{xns:'):
                    self.assertNotIn(stale, content)
            self.assertIn('8.500', md)
            self.assertTrue(any('8.500' in text for text in texts))
            for bad in (r'\(', r'\)', r'\[', r'\]', '≤', '≥', 'δ'):
                self.assertNotIn(bad, md)

    def test_cli_matlab_options_and_quoting(self):
        with tempfile.TemporaryDirectory(prefix="quote'") as tmp:
            executable = Path(tmp)/'matlab.exe'; executable.touch()
            with patch.object(coopt.subprocess, 'run') as run:
                run.return_value.returncode = 0
                coopt.run_matlab_engine(executable, Path(tmp), True, x_ns_m=8.5,
                                        mass_csv="C:/mass'new.csv", baseline_thickness_mm=[7,7,7,5],
                                        reference_ld_mat='ref.mat', x_b_star_file='new.json', expected_bare_mass_kg=32001.)
            args = run.call_args.args[0]
            self.assertEqual(args[1], '-batch')
            self.assertIn("'x_ns_m',8.5", args[2])
            self.assertIn("C:/mass''new.csv", args[2])
            self.assertIn("'baseline_thickness_mm',[7 7 7 5]", args[2])
            self.assertIn("'expected_bare_mass_kg',32001", args[2])

    def test_invalid_hardware_and_mismatched_existing_summary(self):
        for flag, values in (('--x-ns-m',['nan']),('--x-ns-m',['12']),
                             ('--baseline-thickness-mm',['7','7','-1','5']),
                             ('--expected-bare-mass-kg',['inf'])):
            with self.assertRaises(SystemExit):
                coopt.main([flag]+values)
        with tempfile.TemporaryDirectory() as tmp:
            build_synthetic_matlab_outputs(tmp)
            with self.assertRaises(ValueError):
                coopt.main(['--results-dir',tmp,'--x-ns-m','8.5','--no-figures'])

    def test_cli_smoke_mode_requires_run_matlab(self):
        with self.assertRaises(SystemExit) as cm:
            coopt.main(['--smoke-mode'])
        self.assertEqual(cm.exception.code, 2)

    def test_missing_matlab_files_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                coopt.load_and_audit_results(Path(tmp))

    def test_dominated_pareto_front_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / 'results_analysis'
            build_synthetic_matlab_outputs(rdir)
            # 注入被支配点：(1.080, 0.530) 被 (1.082, 0.524) 严格支配
            write_csv(rdir / 'pareto_PF_joint.csv',
                      ['K_A', 'J_C', 'candidate_id_Ma0.6', 'candidate_id_Ma1.4',
                       'candidate_id_Ma4', 'candidate_id_Ma8', 'candidate_id_Ma12'],
                      [
                          {'K_A': 1.082, 'J_C': 0.524, 'candidate_id_Ma0.6': 1, 'candidate_id_Ma1.4': 1,
                           'candidate_id_Ma4': 1, 'candidate_id_Ma8': 1, 'candidate_id_Ma12': 1},
                          {'K_A': 1.080, 'J_C': 0.530, 'candidate_id_Ma0.6': 2, 'candidate_id_Ma1.4': 2,
                           'candidate_id_Ma4': 2, 'candidate_id_Ma8': 2, 'candidate_id_Ma12': 2},
                      ])
            with self.assertRaises(ValueError):
                coopt.load_and_audit_results(rdir)

    def test_full_pipeline_handoff_figures_and_vnote_latex_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            task_root = Path(tmp) / 'MA37B_Morph_Ch3_Test'
            rdir = task_root / 'results_analysis'
            build_synthetic_matlab_outputs(rdir)

            rc = coopt.main(['--results-dir', str(rdir)])
            self.assertEqual(rc, 0)

            # 校验核心产物与零外部求解调用
            summary = json.loads((rdir / 'analysis_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'], 'COMPLETED')
            self.assertEqual(summary['external_cfd_geometry_calls'], 0)
            self.assertFalse(summary['matlab_invoked_by_python'])
            self.assertEqual(len(summary['figure_layout_qa']), 5)
            self.assertIn('fig_ch3_roll_time_responses.png', summary['figure_layout_qa'])
            for fname, qa in summary['figure_layout_qa'].items():
                self.assertEqual(qa['status'], 'PASSED', fname)
                self.assertTrue((rdir / fname).is_file(), fname)
                self.assertEqual(qa['dpi'], [300.0, 300.0], fname)

            # 校验第 4 章继承 JSON（仅含代表策略优先回代候选，不含 Pareto_front_only）
            handoff = json.loads((rdir / 'chapter3_adopted_morph_strategies.json').read_text(encoding='utf-8'))
            self.assertEqual(handoff['shared_hardware']['x_w_R_star_m'], 7.35)
            self.assertEqual(handoff['flight_envelope']['controller_budget']['total_per_condition'], 73)
            self.assertEqual(handoff['flight_envelope']['flying_qualities_limits']['pitch_rise_time_90_max_s'], 3.0)
            self.assertEqual(len(handoff['priority_backsubstitution_candidates']), 2)
            self.assertEqual(len(handoff['strategies']['P_M_R_star_knee']['per_mach']), 5)
            self.assertTrue(all(m['fq_pass'] for m in handoff['strategies']['P_M_R_star_knee']['per_mach']))

            # 校验说明文件写入到正确位置（文件说明在 results_analysis，任务说明在父级）
            self.assertTrue((rdir / '文件说明.txt').is_file())
            self.assertTrue((task_root / '任务说明.txt').is_file())
            self.assertIn('ma37b_morph_ch3_coopt_report.md', (rdir / '文件说明.txt').read_text(encoding='utf-8'))
            self.assertIn('Python 后处理汇总', (task_root / '任务说明.txt').read_text(encoding='utf-8'))

            # 校验研究报告 VNote LaTeX 兼容性与去防御性规则
            md = (rdir / 'ma37b_morph_ch3_coopt_report.md').read_text(encoding='utf-8')
            self.assertNotIn(r'\(', md)
            self.assertNotIn(r'\)', md)
            self.assertNotIn(r'\[', md)
            self.assertNotIn(r'\]', md)
            self.assertNotIn('COMPLETED_WITH_', md)
            # 禁止 Unicode 数学符号出现在正文（允许常规中文与反引号代码之外）
            for bad_ch in ('α', 'β', 'δ', 'φ', 'λ', 'Λ', 'Γ', '≤', '≥', '≡', '±'):
                self.assertNotIn(bad_ch, md, f'发现禁用 Unicode 数学符: {bad_ch}')
            self.assertIn('fig_ch3_roll_time_responses.png', md)
            # 检查表格行中每个 $...$ 内不含裸竖线 `|`
            for line in md.splitlines():
                if line.startswith('|'):
                    for m in re.finditer(r'\$([^$]+)\$', line):
                        self.assertNotIn('|', m.group(1), f'表格公式含裸竖线: {line}')
                        self.assertEqual(m.group(1), m.group(1).strip(), f'行内公式首尾含空格: {m.group(0)}')

    def test_no_figures_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / 'results_analysis'
            build_synthetic_matlab_outputs(rdir)
            rc = coopt.main(['--results-dir', str(rdir), '--no-figures'])
            self.assertEqual(rc, 0)
            summary = json.loads((rdir / 'analysis_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['figure_layout_qa'], {})
            self.assertTrue((rdir / 'ma37b_morph_ch3_coopt_report.md').is_file())


if __name__ == '__main__':
    unittest.main()
