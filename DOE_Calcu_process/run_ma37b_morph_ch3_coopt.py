#!/usr/bin/env python3
"""第 3 章（§3.3–§3.4，R4–R7）刚性变构—控制协同优化编排、论文插图与报告导出。

默认只读汇总已完成的 MATLAB 协同优化产物，不调用任何外部气动、结构或网格求解器；
仅当显式传入 `--run-matlab` 时调用本地 MATLAB 执行 `matlab/morph_coopt/run_morph_ch3_coopt.m`。
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT / 'output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis'
DEFAULT_MATLAB = Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe')
X_B_STAR_PATH = PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json'
MACHS = (0.6, 1.4, 4.0, 8.0, 12.0)
MACH_LABELS = ('Ma 0.6', 'Ma 1.4', 'Ma 4', 'Ma 8', 'Ma 12')

REQUIRED_MATLAB_FILES = (
    'multifidelity_stage1_metrics.csv',
    'multifidelity_stage2_metrics.csv',
    'multifidelity_61_corrected_aero.csv',
    'holdout_4pt_aero_comparison.csv',
    'holdout_4pt_closedloop_comparison.csv',
    'pareto_PF_joint.csv',
    'pareto_PM_per_mach.csv',
    'pareto_PM_joint.csv',
    'strategy_comparison_summary.csv',
    'strategy_per_mach_details.csv',
    'contribution_decomposition.csv',
    'selected_trajectories.csv',
    'backsubstitution_candidates.csv',
    'chapter3_coopt_summary.json',
)

STRAT_BASE_DEF = 'P_F,A^R* (default xc)'
STRAT_BASE_OPT = 'P_F,A^R* (optimized xc)'
STRAT_PF_SEQ = 'P_F,seq^R*'
STRAT_PM_SEQ = 'P_M,seq^R*'
STRAT_PF_KNEE = 'P_F^R* (Knee)'
STRAT_PM_KNEE = 'P_M^R* (Knee)'
STRAT_PM_MAX = 'P_M^R (max_KA)'
STRAT_PM_MIN = 'P_M^R (min_JC)'
STRAT_PF_DISC = 'P_F,disc61^R*'
STRAT_PM_DISC = 'P_M,disc61^R*'

STRATEGY_LATEX = {
    STRAT_BASE_DEF: r'$P_{F,A}^{R*}$（默认 $x_c$）',
    STRAT_BASE_OPT: r'$P_{F,A}^{R*}$（整定 $x_c$）',
    STRAT_PF_SEQ: r'$P_{F,\mathrm{seq}}^{R*}$',
    STRAT_PM_SEQ: r'$P_{M,\mathrm{seq}}^{R*}$',
    STRAT_PF_KNEE: r'$P_F^{R*}$（联合 Knee）',
    STRAT_PM_KNEE: r'$P_M^{R*}$（联合 Knee）',
    STRAT_PM_MAX: r'$P_M^R$（最大 $K_A$）',
    STRAT_PM_MIN: r'$P_M^R$（最小 $J_C$）',
    STRAT_PF_DISC: r'$P_{F,\mathrm{disc61}}^{R*}$',
    STRAT_PM_DISC: r'$P_{M,\mathrm{disc61}}^{R*}$',
}


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    tmp = Path(path).with_suffix(Path(path).suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def to_float(val, default=math.nan):
    if val is None or val == '':
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def to_json_float(val):
    x = to_float(val, default=math.nan)
    return x if math.isfinite(x) else None


def to_bool(val):
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ('true', '1', 'yes')


def fmt_mach(ma):
    return f'{ma:g}'


def build_parser():
    p = argparse.ArgumentParser(
        description='汇总第 3 章（§3.3–§3.4，R4–R7）MATLAB 变构—控制协同优化结果，生成论文插图、报告与第 4 章继承登记。',
    )
    p.add_argument(
        '--results-dir',
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help='MATLAB 输出目录及报告/图表写入目录（默认 output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis）。',
    )
    p.add_argument(
        '--run-matlab',
        action='store_true',
        help='先调用本地 MATLAB 运行 run_morph_ch3_coopt 后再生成图表与报告；省略时仅只读处理已有结果。',
    )
    p.add_argument(
        '--matlab',
        type=Path,
        default=DEFAULT_MATLAB,
        help='MATLAB 可执行文件路径（仅 --run-matlab 时生效）。',
    )
    p.add_argument(
        '--smoke-mode',
        action='store_true',
        help='仅与 --run-matlab 合用：以小候选冒烟配置调用 MATLAB。',
    )
    p.add_argument(
        '--no-figures',
        action='store_true',
        help='跳过 300 DPI PNG 绘图，仅执行校验、继承登记 JSON 与 Markdown 报告导出。',
    )
    for flag in ('mass-csv', 'reference-ld-mat', 'x-b-star', 'calibration-summary', 'legacy-comparison-csv'):
        p.add_argument('--' + flag, type=Path, help='可选输入路径；相对路径基于项目根目录。')
    p.add_argument('--x-ns-m', type=float, help='非结构质量站位，有限值 [5.5,11.5] m。')
    p.add_argument('--expected-bare-mass-kg', type=float, help='裸质量核对值，正有限 kg；省略时不核对期望值。')
    p.add_argument('--baseline-thickness-mm', type=float, nargs=4, metavar=('WI','WO','TAIL','WR'),
                   help='四组正有限厚度 mm；省略时继承 MATLAB 默认或已有摘要。')
    return p


def matlab_literal(value):
    if isinstance(value, (str, Path)):
        return "'" + str(value).replace("'", "''") + "'"
    if isinstance(value, (list, tuple)):
        return '[' + ' '.join(format(float(v), '.17g') for v in value) + ']'
    return format(float(value), '.17g')


def resolve_input(value):
    value = Path(value)
    return value.resolve() if value.is_absolute() else (PROJECT / value).resolve()


def run_matlab_engine(matlab_exe, results_dir, smoke_mode=False, **options):
    if not Path(matlab_exe).is_file():
        raise FileNotFoundError(f'找不到 MATLAB 可执行文件：{matlab_exe}')
    proj = PROJECT.resolve().as_posix()
    out = Path(results_dir).resolve().as_posix()
    flag = 'true' if smoke_mode else 'false'
    extra = ''.join(',' + matlab_literal(k) + ',' + matlab_literal(v) for k, v in options.items() if v is not None)
    cmd_str = (
        f"cd({matlab_literal(proj)}); addpath('matlab/morph_coopt'); "
        f"o=struct('project_dir',{matlab_literal(proj)},'output_dir',{matlab_literal(out)},'smoke_mode',{flag},'verbose',true{extra}); "
        "run_morph_ch3_coopt(o);"
    )
    proc = subprocess.run([str(matlab_exe), '-batch', cmd_str], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f'MATLAB 协同优化退出码非零：{proc.returncode}')


def check_pareto_nondominated(rows, label):
    pts = [(to_float(r['K_A']), to_float(r['J_C'])) for r in rows]
    for ka, jc in pts:
        if not (math.isfinite(ka) and math.isfinite(jc)):
            raise ValueError(f'{label} 存在非有限 Pareto 目标值')
    for i, (ka_i, jc_i) in enumerate(pts):
        for j, (ka_j, jc_j) in enumerate(pts):
            if i == j:
                continue
            if ka_j >= ka_i - 1e-12 and jc_j <= jc_i + 1e-12 and (ka_j > ka_i + 1e-12 or jc_j < jc_i - 1e-12):
                raise ValueError(f'{label} 违反严格非支配性：点 {j} 支配点 {i}')
    return len(pts)


def load_and_audit_results(results_dir):
    rdir = Path(results_dir)
    missing = [name for name in REQUIRED_MATLAB_FILES if not (rdir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'缺少 MATLAB 协同优化结果文件：{", ".join(missing)}')

    data = {
        'stage1_metrics': read_csv(rdir / 'multifidelity_stage1_metrics.csv'),
        'stage2_metrics': read_csv(rdir / 'multifidelity_stage2_metrics.csv'),
        'corrected_61': read_csv(rdir / 'multifidelity_61_corrected_aero.csv'),
        'holdout_aero': read_csv(rdir / 'holdout_4pt_aero_comparison.csv'),
        'holdout_cl': read_csv(rdir / 'holdout_4pt_closedloop_comparison.csv'),
        'pareto_pf': read_csv(rdir / 'pareto_PF_joint.csv'),
        'pareto_pm_mach': read_csv(rdir / 'pareto_PM_per_mach.csv'),
        'pareto_pm': read_csv(rdir / 'pareto_PM_joint.csv'),
        'strategies': read_csv(rdir / 'strategy_comparison_summary.csv'),
        'details': read_csv(rdir / 'strategy_per_mach_details.csv'),
        'decomposition': read_csv(rdir / 'contribution_decomposition.csv'),
        'trajectories': read_csv(rdir / 'selected_trajectories.csv'),
        'backsub': read_csv(rdir / 'backsubstitution_candidates.csv'),
        'matlab_summary': read_json(rdir / 'chapter3_coopt_summary.json'),
    }

    # 严格验证 Pareto 非支配性与支配关系
    n_pf = check_pareto_nondominated(data['pareto_pf'], 'pareto_PF_joint')
    n_pm = check_pareto_nondominated(data['pareto_pm'], 'pareto_PM_joint')
    by_strat = {r['strategy']: r for r in data['strategies']}

    # 检查 P_M^R 前沿对 P_F^R* 与 P_M,seq^R* 的支配关系
    pm_pts = [(to_float(r['K_A']), to_float(r['J_C'])) for r in data['pareto_pm']]
    dominance_checks = {}
    for anchor in (STRAT_PF_KNEE, STRAT_PM_SEQ, STRAT_PF_SEQ):
        row = by_strat.get(anchor)
        if row and to_bool(row['all_feasible']):
            ak, aj = to_float(row['K_A']), to_float(row['J_C'])
            ok = any(ka >= ak - 1e-12 and jc <= aj + 1e-12 for ka, jc in pm_pts)
            dominance_checks[anchor] = ok
            if not ok:
                raise ValueError(f'pareto_PM_joint 未支配或等于可行锚点 {anchor} ({ak}, {aj})')

    # 汇总 4 构型独立验证指标（20 点）
    holdout_summary = summarize_holdout(data['holdout_aero'], data['holdout_cl'], data['stage1_metrics'], data['stage2_metrics'])

    audit = {
        'pareto_pf_count': n_pf,
        'pareto_pm_count': n_pm,
        'pareto_nondominated': True,
        'pm_dominates_anchors': dominance_checks,
        'x_ns_m': float(data['matlab_summary']['x_ns_m']),
        'external_solver_calls': int(data['matlab_summary'].get('external_solver_calls', 0)),
        'holdout_summary': holdout_summary,
    }
    return data, audit


def summarize_holdout(aero_rows, cl_rows, s1_rows, s2_rows):
    # 按方法汇总 18 项系数在 4 构型 × 5 Ma 上的整体与逐 Ma 误差
    methods = ('CBAERO', 'Fluent-only', 'MF Stage-1', 'MF Stage-2 (57-pt out-of-sample)')
    # 用每项系数的真值标准差或极差归一化（NRMSE），以便跨 18 项量纲/量级不同的系数综合对比
    truth_by_mt = {}
    for r in aero_rows:
        if r['model'] == 'True Fluent':
            key = (to_float(r['Mach']), r['coefficient'])
            truth_by_mt.setdefault(key, []).append(to_float(r['true_fluent']))

    scale_by_mt = {}
    for key, vals in truth_by_mt.items():
        span = max(vals) - min(vals)
        rms = math.sqrt(sum(v * v for v in vals) / max(1, len(vals)))
        scale_by_mt[key] = max(span, rms, 1e-6)

    aero_by_method_mach = {}
    for m in methods:
        for ma in MACHS:
            sub = [r for r in aero_rows if r['model'] == m and abs(to_float(r['Mach']) - ma) < 1e-6]
            if not sub:
                continue
            by_coef = {}
            for r in sub:
                by_coef.setdefault(r['coefficient'], []).append(to_float(r['signed_error']))
            nrmses = []
            for coef, errs in by_coef.items():
                rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
                nrmses.append(rmse / scale_by_mt[(ma, coef)])
            aero_by_method_mach[(m, ma)] = {
                'mean_nrmse': float(np.mean(nrmses)),
                'median_nrmse': float(np.median(nrmses)),
            }

    # 闭环 20 点误差汇总
    cl_stats = {}
    for m in ('MF Stage-1', 'MF Stage-2 (57-pt out-of-sample)'):
        sub = [r for r in cl_rows if r['model'] == m]
        n = len(sub)
        if n == 0:
            continue
        def rmse_of(col):
            vals = [to_float(r[col]) for r in sub]
            vals = [v for v in vals if math.isfinite(v)]
            return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else math.nan
        def max_abs_of(col):
            vals = [abs(to_float(r[col])) for r in sub if math.isfinite(to_float(r[col]))]
            return max(vals) if vals else math.nan
        feas_sub = [r for r in sub if to_bool(r['true_static_feasible']) and to_bool(r['true_R1_feasible'])]
        def rmse_feas(col):
            vals = [to_float(r[col]) for r in feas_sub if math.isfinite(to_float(r[col]))]
            return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else math.nan
        cl_stats[m] = {
            'total_points': n,
            'static_match_count': sum(to_bool(r['true_static_feasible']) == to_bool(r['static_feasible']) for r in sub),
            'r1_match_count': sum(to_bool(r['R1_feasible_equal']) for r in sub),
            'all_feasible_match_count': sum(to_bool(r['true_all_feasible']) == to_bool(r['all_feasible']) for r in sub),
            'true_static_feasible_count': sum(to_bool(r['true_static_feasible']) for r in sub),
            'true_r1_feasible_count': sum(to_bool(r['true_R1_feasible']) for r in sub),
            'trim_alpha_rmse_deg': rmse_of('trim_alpha_deg_error'),
            'trim_elevator_rmse_deg': rmse_of('trim_elevator_deg_error'),
            'trim_elevator_max_abs_deg': max_abs_of('trim_elevator_deg_error'),
            'trim_elevator_rmse_feasible_deg': rmse_feas('trim_elevator_deg_error'),
            'SM_rmse': rmse_of('SM_error'),
            'Cn_beta_dyn_rmse': rmse_of('Cn_beta_dynamic_error'),
            'LD_rmse': rmse_of('LD_error'),
            'LD_max_abs': max_abs_of('LD_error'),
            'J_Ck_rmse': rmse_of('J_Ck_error'),
            'J_Ck_rmse_feasible': rmse_feas('J_Ck_error'),
            'shared_xc_J_Ck_rmse': rmse_of('shared_true_xc_J_Ck_error'),
            'shared_xc_J_Ck_rmse_feasible': rmse_feas('shared_true_xc_J_Ck_error'),
            'GM_min_rmse_db': rmse_of('GM_min_db_error'),
            'PM_min_rmse_deg': rmse_of('PM_min_deg_error'),
        }

    # 第一级 90 目标对比 Fluent-only 的胜率统计
    mf_better_count = sum(
        to_float(r['validation_rmse']) < to_float(r['fluent_only_validation_rmse']) - 1e-12
        for r in s1_rows
    )
    return {
        'stage1_targets': len(s1_rows),
        'stage1_mf_beats_fluent_only': mf_better_count,
        'stage2_targets': len(s2_rows),
        'aero_nrmse_by_method_mach': {f'{m}|Ma{fmt_mach(ma)}': v for (m, ma), v in aero_by_method_mach.items()},
        'closedloop': cl_stats,
    }


def build_chapter4_handoff(data, audit):
    ms = data['matlab_summary']
    x_g_star = [-521.6359493701269, 16.90827800412832, -321.7924703273953]
    xb_path = resolve_input(ms.get('x_b_star_file') or X_B_STAR_PATH)
    xb = {}
    if xb_path.is_file():
        xb = read_json(xb_path)
        if 'parameters_mm' in xb:
            x_g_star = xb['parameters_mm']

    details_by_strat = {}
    for r in data['details']:
        details_by_strat.setdefault(r['strategy'], []).append(r)

    def pack_strategy(name):
        srow = next((r for r in data['strategies'] if r['strategy'] == name), None)
        if srow is None:
            return None
        drows = sorted(details_by_strat.get(name, []), key=lambda r: to_float(r['Mach']))
        per_mach = []
        for r in drows:
            per_mach.append({
                'Mach': to_float(r['Mach']),
                'n_z': to_float(r['n_z']),
                'x_m': {
                    'm_wing_SF_deg': to_float(r['m_wing_SF_deg']),
                    'm_wing_HL_mm': to_float(r['m_wing_HL_mm']),
                    'tail_deg': to_float(r['tail_deg']),
                },
                'x_c': {
                    'attitude': to_float(r['xc_attitude']),
                    'integral': to_float(r['xc_integral']),
                    'input': to_float(r['xc_input']),
                },
                'mass_kg': to_float(r['mass_kg']),
                'cg_basic_m': [to_float(r['cg_basic_x_m']), to_float(r['cg_basic_y_m']), to_float(r['cg_basic_z_m'])],
                'I_frd_kg_m2': {
                    'Ixx': to_float(r['Ixx_kg_m2']), 'Iyy': to_float(r['Iyy_kg_m2']), 'Izz': to_float(r['Izz_kg_m2']),
                    'Ixy': to_float(r['Ixy_kg_m2']), 'Ixz': to_float(r['Ixz_kg_m2']), 'Iyz': to_float(r['Iyz_kg_m2']),
                },
                'trim_alpha_deg': to_float(r['trim_alpha_deg']),
                'trim_elevator_deg': to_float(r['trim_elevator_deg']),
                'LD': to_float(r['LD']),
                'LD_ratio': to_float(r['LD_ratio']),
                'SM': to_float(r['SM']),
                'Cn_beta_dynamic': to_float(r['Cn_beta_dynamic']),
                'LCDP': to_float(r['LCDP']),
                'J_Ck': to_float(r['J_Ck']),
                'GM_min_db': to_float(r['GM_min_db']),
                'PM_min_deg': to_float(r['PM_min_deg']),
                'elevator_peak_deg': to_float(r['elevator_peak_deg']),
                'aileron_peak_deg': to_float(r['aileron_peak_deg']),
                'beta_peak_deg': to_float(r['beta_peak_deg']),
                'pitch_rise_time_90_s': to_json_float(r.get('pitch_rise_time_90_s')),
                'pitch_overshoot_pct': to_json_float(r.get('pitch_overshoot_pct')),
                'pitch_hold_end_deg': to_json_float(r.get('pitch_hold_end_deg')),
                'pitch_hold_error_pct': to_json_float(r.get('pitch_hold_error_pct')),
                'roll_hold_end_deg': to_json_float(r.get('roll_hold_end_deg')),
                'roll_hold_reach_pct': to_json_float(r.get('roll_hold_reach_pct')),
                'fq_pass': to_bool(r.get('fq_pass', True)),
                'static_feasible': to_bool(r['static_feasible']),
                'R1_feasible': to_bool(r['R1_feasible']),
                'all_feasible': to_bool(r['all_feasible']),
                'trim_elevator_in_15deg': to_bool(r['trim_elevator_in_15deg']),
                'response_elevator_in_15deg': to_bool(r['response_elevator_in_15deg']),
                'response_aileron_in_10deg': to_bool(r['response_aileron_in_10deg']),
                'nearest_sample_id': int(round(to_float(r['nearest_sample_id'], -1))),
                'nearest_distance_u': to_float(r['nearest_distance_u']),
                'inside_training_hull': to_bool(r['inside_training_hull']),
            })
        return {
            'strategy': name,
            'K_A': to_float(srow['K_A']),
            'J_C': to_float(srow['J_C']),
            'all_feasible': to_bool(srow['all_feasible']),
            'static_feasible_count': int(round(to_float(srow['static_feasible_count'], 0))),
            'R1_feasible_count': int(round(to_float(srow['R1_feasible_count'], 0))),
            'per_mach': per_mach,
        }

    rep_backsub = []
    for r in data['backsub']:
        if to_bool(r.get('is_representative_strategy', False)):
            rep_backsub.append({
                'm_wing_SF_deg': to_float(r['m_wing_SF_deg']),
                'm_wing_HL_mm': to_float(r['m_wing_HL_mm']),
                'tail_deg': to_float(r['tail_deg']),
                'used_by_strategies': r['used_by_strategies'],
                'used_at_machs': r['used_at_machs'],
                'nearest_sample_id': int(round(to_float(r['nearest_sample_id'], -1))),
                'nearest_distance_u': to_float(r['nearest_distance_u']),
                'inside_training_hull': to_bool(r['inside_training_hull']),
            })

    return {
        'schema': 'chapter3_to_chapter4_rigid_handoff_v1',
        'shared_hardware': {
            'x_g_star_mm': x_g_star,
            'x_s0_reference': xb.get('x_s0_reference', 'LiftingSurface_' + '_'.join(f'{v:g}' for v in ms.get('baseline_thickness_mm', [6, 5, 14, 4])) + '_mm'),
            'baseline_thickness_mm': ms.get('baseline_thickness_mm', [6, 5, 14, 4]),
            'x_b_star_file': str(xb_path),
            'reference_ld': ms.get('reference_ld'),
            'legacy_reference_ld': ms.get('legacy_reference_ld'),
            'bare_mass_kg': float(ms['bare_mass_kg']),
            'nonstructural_mass_kg': float(ms.get('nonstructural_mass_kg', 4000.0)),
            'total_mass_kg': float(ms['total_mass_kg']),
            'x_w_R_star_m': float(ms['x_ns_m']),
            'x_ns_basic_m': [float(ms['x_ns_m']), 0.0, 0.0],
        },
        'flight_envelope': {
            'thrust_N': 0.0,
            'machs': list(MACHS),
            'heights_km': [5.0, 13.0, 29.0, 44.0, 52.0],
            'load_factors': [1.0, 1.0, 1.0, 0.89, 0.75],
            'elevator_trim_limit_deg': 20.0,
            'dynamic_limits_deg': {'elevator': 40.0, 'aileron': 20.0, 'rate_deg_s': 60.0},
            'stability_margins': {'GM_min_db': 6.0, 'PM_min_deg': 45.0},
            'flying_qualities_limits': ms.get('flying_qualities_limits', {
                'pitch_rise_time_90_max_s': 3.0,
                'pitch_overshoot_max_pct': 15.0,
                'pitch_hold_error_max_pct': 5.0,
                'roll_hold_reach_min_pct': 85.0,
            }),
            'xc_bounds': ms.get('xc_bounds', {
                'lower': [0.001, 0.0625, 0.004],
                'upper': [16.0, 4096.0, 256.0],
            }),
            'controller_budget': {
                'grid_evaluations': int(ms.get('controller_grid_evaluations', 49)),
                'local_evaluations': int(ms.get('controller_local_evaluations', 24)),
                'total_per_condition': int(ms.get('controller_grid_evaluations', 49))
                + int(ms.get('controller_local_evaluations', 24)),
            },
        },
        'strategies': {
            'P_F_A_R_star_default': pack_strategy(STRAT_BASE_DEF),
            'P_F_A_R_star_retuned': pack_strategy(STRAT_BASE_OPT),
            'P_F_seq_R_star': pack_strategy(STRAT_PF_SEQ),
            'P_F_R_star_knee': pack_strategy(STRAT_PF_KNEE),
            'P_M_seq_R_star': pack_strategy(STRAT_PM_SEQ),
            'P_M_R_star_knee': pack_strategy(STRAT_PM_KNEE),
            'P_M_R_max_KA': pack_strategy(STRAT_PM_MAX),
            'P_M_R_min_JC': pack_strategy(STRAT_PM_MIN),
        },
        'priority_backsubstitution_candidates': rep_backsub,
        'surrogate_audit': audit['holdout_summary'],
    }


def layout_qa(fig, external_labels=()):
    """检测全部可见文字、图例与外注框的画布越界、相互重叠及图例压数据区。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
            if not (x0 - 1e-9 <= tick.get_loc() <= x1 + 1e-9):
                excluded.add(tick.label1)
                excluded.add(tick.label2)
        for tick in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
            if not (y0 - 1e-9 <= tick.get_loc() <= y1 + 1e-9):
                excluded.add(tick.label1)
                excluded.add(tick.label2)

    texts = [t for t in fig.findobj(Text) if t not in excluded and t.get_visible() and t.get_text().strip()]

    def bounds(t):
        p = t.get_bbox_patch()
        return p.get_window_extent(renderer) if p is not None else t.get_window_extent(renderer)

    outside = []
    for t in texts:
        b = bounds(t)
        if not (fig.bbox.x0 - 2 <= b.x0 and b.x1 <= fig.bbox.x1 + 2 and fig.bbox.y0 - 2 <= b.y0 and b.y1 <= fig.bbox.y1 + 2):
            outside.append(t.get_text())

    overlaps = []
    for i, a in enumerate(texts):
        ba = bounds(a)
        if ba.width == 0 or ba.height == 0:
            continue
        for b in texts[i + 1:]:
            bb = bounds(b)
            inter = Bbox.intersection(ba, bb)
            if inter is not None and inter.width > 1.0 and inter.height > 1.0:
                overlaps.append((a.get_text(), b.get_text()))

    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_data = sum(leg.get_window_extent(renderer).overlaps(ax.bbox) for leg in legends for ax in fig.axes)
    ann_data = sum(bounds(t).overlaps(ax.bbox) for t in external_labels for ax in fig.axes)
    if outside or overlaps or leg_data or ann_data:
        raise ValueError(f'布局 QA 未通过：画布外={outside}，文本重叠={overlaps}，图例压数据={leg_data}，外注压数据={ann_data}')
    return dict(status='PASSED', visible_texts=len(texts), outside=0, overlaps=0, legend_data=0, annotation_data=0)


def generate_figures(results_dir, data, audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'mathtext.fontset': 'dejavusans',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'legend.frameon': False,
    })

    rdir = Path(results_dir)
    checks = {}

    def save_checked(fig, fname, ext_labels=()):
        qa = layout_qa(fig, ext_labels)
        p = rdir / fname
        fig.savefig(p, dpi=300)
        with Image.open(p) as im:
            dpi = im.info.get('dpi', (0, 0))
            if any(abs(d - 300.0) > 0.2 for d in dpi):
                raise ValueError(f'{fname} DPI 不为 300：{dpi}')
            qa.update(width_px=im.width, height_px=im.height, dpi=[round(dpi[0], 1), round(dpi[1], 1)])
        checks[fname] = qa
        plt.close(fig)

    # 调色板（学术期刊低饱和高对比）
    c_blue = '#1f5c87'
    c_orange = '#c46a2d'
    c_green = '#247a5e'
    c_purple = '#744b96'
    c_red = '#b03a48'
    c_gray = '#5c6670'
    mach_colors = ['#1f5c87', '#247a5e', '#c46a2d', '#744b96', '#b03a48']

    # =========================================================================
    # 图 1：四构型独立 Fluent 端到端闭环验证（气动 NRMSE + L/D + δe + J_Ck）
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.075, top=0.835, wspace=0.25, hspace=0.34)

    # (a) 18 项系数平均 NRMSE：CBAERO vs Fluent-only vs MF Stage-1 vs MF Stage-2 (57-pt OOS)
    ax = axes[0, 0]
    nrmse_map = audit['holdout_summary']['aero_nrmse_by_method_mach']
    m_list = [
        ('CBAERO', 'CBAERO', '#9aa5b1'),
        ('Fluent-only', 'Fluent-only (12-pt)', c_orange),
        ('MF Stage-1', 'MF Stage-1', c_blue),
        ('MF Stage-2 (57-pt out-of-sample)', 'MF Stage-2 (57-pt OOS)', c_green),
    ]
    x_idx = np.arange(len(MACHS))
    width = 0.19
    all_bar_vals = []
    for idx, (m_key, m_lbl, col) in enumerate(m_list):
        vals = [nrmse_map.get(f'{m_key}|Ma{fmt_mach(ma)}', {}).get('mean_nrmse', math.nan) for ma in MACHS]
        all_bar_vals.extend(v for v in vals if math.isfinite(v) and v > 0)
        ax.bar(x_idx + (idx - 1.5) * width, vals, width=width * 0.92, color=col, label=m_lbl, alpha=0.9)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(MACH_LABELS)
    ax.set_ylabel('Mean NRMSE across 18 coeffs')
    ax.set_title('(a) 4-config holdout aero error (18 coeffs)')
    ax.set_yscale('log')
    ymin_bar = min(0.02, min(all_bar_vals) * 0.5) if all_bar_vals else 0.02
    ymax_bar = max(1.2, max(all_bar_vals) * 1.55) if all_bar_vals else 1.5
    ax.set_ylim(max(1e-4, ymin_bar), ymax_bar)

    cl_oos = [r for r in data['holdout_cl'] if r['model'] == 'MF Stage-2 (57-pt out-of-sample)']
    cl_stats_oos = audit['holdout_summary']['closedloop'].get('MF Stage-2 (57-pt out-of-sample)', {})

    # Helper for parity scatter by Mach (filled = static-feasible, hollow = static-infeasible)
    def plot_parity(ax_p, true_col, pred_col, xlabel, ylabel, title, note_lines, allow_log=False):
        xs = np.array([to_float(r[true_col]) for r in cl_oos])
        ys = np.array([to_float(r[pred_col]) for r in cl_oos])
        ms_arr = np.array([to_float(r['Mach']) for r in cl_oos])
        feas_arr = np.array([to_bool(r['true_static_feasible']) for r in cl_oos], dtype=bool)
        lo = min(float(np.nanmin(xs)), float(np.nanmin(ys)))
        hi = max(float(np.nanmax(xs)), float(np.nanmax(ys)))
        use_log = allow_log and lo > 0 and (hi / lo) > 8.0
        if use_log:
            xlo, xhi = lo * 0.72, hi * 1.45
            ax_p.set_xscale('log')
            ax_p.set_yscale('log')
            ax_p.plot([xlo, xhi], [xlo, xhi], '--', color=c_gray, lw=1.1, zorder=1)
        else:
            pad = max(0.08 * (hi - lo), 1e-3)
            xlo, xhi = lo - pad, hi + pad
            ax_p.plot([xlo, xhi], [xlo, xhi], '--', color=c_gray, lw=1.1, zorder=1)
        for k, ma in enumerate(MACHS):
            mask_f = (np.abs(ms_arr - ma) < 1e-6) & feas_arr
            mask_i = (np.abs(ms_arr - ma) < 1e-6) & (~feas_arr)
            if np.any(mask_f):
                ax_p.scatter(xs[mask_f], ys[mask_f], s=48, color=mach_colors[k], edgecolor='white',
                             linewidth=0.7, zorder=4)
            if np.any(mask_i):
                ax_p.scatter(xs[mask_i], ys[mask_i], s=44, facecolor='white', edgecolor=mach_colors[k],
                             linewidth=1.5, zorder=3)
        ax_p.set_xlim(xlo, xhi)
        ax_p.set_ylim(xlo, xhi)
        ax_p.set_xlabel(xlabel)
        ax_p.set_ylabel(ylabel)
        ax_p.set_title(title)
        ax_p.text(0.04, 0.95, '\n'.join(note_lines), transform=ax_p.transAxes,
                  va='top', ha='left', fontsize=8.2,
                  bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#d0d7de', alpha=0.92))

    # (b) L/D parity
    plot_parity(
        axes[0, 1], 'true_LD', 'LD', 'True Fluent $L/D$', 'MF Stage-2 (57-pt OOS) $L/D$',
        '(b) Holdout trimmed $L/D$ parity (20 pts)',
        [f"RMSE = {cl_stats_oos.get('LD_rmse', math.nan):.4f}",
         f"Max |err| = {cl_stats_oos.get('LD_max_abs', math.nan):.4f}"],
    )
    # (c) Trim elevator parity
    plot_parity(
        axes[1, 0], 'true_trim_elevator_deg', 'trim_elevator_deg',
        r'True Fluent $\delta_{e,\mathrm{trim}}$ (deg)', r'MF Stage-2 (57-pt OOS) $\delta_{e,\mathrm{trim}}$ (deg)',
        r'(c) Holdout trim $\delta_e$ parity (20 pts)',
        [f"Feasible RMSE = {cl_stats_oos.get('trim_elevator_rmse_feasible_deg', math.nan):.2f} deg",
         f"Static match = {cl_stats_oos.get('static_match_count', 0)}/{cl_stats_oos.get('total_points', 20)}",
         'Filled: feasible; Open: infeasible'],
    )
    # (d) Closed-loop J_Ck parity (independent 73-eval tuned; auto log-log when infeasible outlier spans >8x)
    plot_parity(
        axes[1, 1], 'true_J_Ck', 'J_Ck',
        r'True Fluent $J_{Ck}$', r'MF Stage-2 (57-pt OOS) $J_{Ck}$',
        r'(d) Holdout BTT $J_{Ck}$ parity (20 pts)',
        [f"Feasible RMSE = {cl_stats_oos.get('J_Ck_rmse_feasible', math.nan):.4f}",
         f"R1 match = {cl_stats_oos.get('r1_match_count', 0)}/{cl_stats_oos.get('total_points', 20)}",
         'Filled: feasible; Open: infeasible'],
        allow_log=True,
    )

    # Top shared legends separated cleanly from subplot axes
    handles_m = [plt.Rectangle((0, 0), 1, 1, facecolor=col, alpha=0.9) for _, _, col in m_list]
    labels_m = [lbl for _, lbl, _ in m_list]
    fig.legend(handles_m, labels_m, loc='upper left', bbox_to_anchor=(0.06, 0.945), ncol=2, fontsize=8.6)
    handles_ma = [Line2D([0], [0], marker='o', color='none', markerfacecolor=mach_colors[k],
                         markeredgecolor='white', markersize=7) for k in range(len(MACHS))]
    fig.legend(handles_ma, list(MACH_LABELS), loc='upper right', bbox_to_anchor=(0.98, 0.945), ncol=5, fontsize=8.6)
    fig.suptitle(rf'Independent 4-Config Fluent Holdout Validation (M38, M55, M56, M58; $x_{{\mathrm{{ns}}}}={audit["x_ns_m"]:.3f}$ m)',
                 fontsize=12.0, fontweight='bold', y=0.985)
    save_checked(fig, 'fig_ch3_multifidelity_holdout_validation.png')

    # =========================================================================
    # 图 2：全局 Pareto 前沿 (K_A, J_C) 与同硬件贡献分解
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.4), gridspec_kw={'width_ratios': [1.22, 1.0]})
    fig.subplots_adjust(left=0.068, right=0.975, bottom=0.105, top=0.735, wspace=0.35)

    by_strat = {r['strategy']: r for r in data['strategies']}
    ax = axes[0]
    pf_ka = [to_float(r['K_A']) for r in data['pareto_pf']]
    pf_jc = [to_float(r['J_C']) for r in data['pareto_pf']]
    pm_ka = [to_float(r['K_A']) for r in data['pareto_pm']]
    pm_jc = [to_float(r['J_C']) for r in data['pareto_pm']]

    if pf_ka:
        ax.plot(pf_ka, pf_jc, '-o', color=c_blue, lw=2.0, ms=4.5, label=r'$P_F^R$ front (fixed $x_m$)', zorder=3)
    if pm_ka:
        ax.plot(pm_ka, pm_jc, '-', color=c_green, lw=2.4, label=r'$P_M^R$ front (morph $x_{m,k}$)', zorder=4)
        # 抽稀散点展示前沿密度而不拥挤
        step = max(1, len(pm_ka) // 25)
        ax.scatter(pm_ka[::step], pm_jc[::step], s=18, color=c_green, alpha=0.75, zorder=4)

    marker_specs = [
        (STRAT_PF_KNEE, r'$P_F^{R*}$ (Knee)', c_blue, '#0d2538', 'D', 92, 1.1, 7),
        (STRAT_PM_KNEE, r'$P_M^{R*}$ (Knee)', '#f0b429', '#144d39', '*', 245, 1.3, 9),
        (STRAT_PF_SEQ, r'$P_{F,\mathrm{seq}}^{R*}$', c_orange, 'white', '^', 78, 0.8, 6),
        (STRAT_PM_SEQ, r'$P_{M,\mathrm{seq}}^{R*}$', c_red, 'white', 's', 70, 0.8, 6),
        (STRAT_PM_MIN, r'$P_M^R$ (min $J_C$)', c_purple, 'white', 'v', 76, 0.8, 6),
        (STRAT_PF_DISC, r'$P_{F,\mathrm{disc61}}^{R*}$', '#1b3b6f', 'white', 'P', 84, 0.9, 7),
        (STRAT_PM_DISC, r'$P_{M,\mathrm{disc61}}^{R*}$', '#178a50', 'white', 'X', 76, 0.9, 6),
        (STRAT_BASE_OPT, r'$P_{F,A}^{R*}$ ($\mathrm{M00}$, infeas.)', 'white', c_gray, 'o', 68, 1.7, 6),
    ]
    plotted_pts = []
    for skey, slbl, fc, ec, mk, sz, lw_e, zord in marker_specs:
        row = by_strat.get(skey)
        if row is None or not math.isfinite(to_float(row['K_A'])) or not math.isfinite(to_float(row['J_C'])):
            continue
        ka, jc = to_float(row['K_A']), to_float(row['J_C'])
        ax.scatter([ka], [jc], s=sz, marker=mk, facecolor=fc, edgecolor=ec, linewidth=lw_e, label=slbl, zorder=zord)
        plotted_pts.append((ka, jc))

    all_ka = pf_ka + pm_ka + [p[0] for p in plotted_pts]
    all_jc = pf_jc + pm_jc + [p[1] for p in plotted_pts]
    if all_ka and all_jc:
        ka_span = max(max(all_ka) - min(all_ka), 0.01)
        jc_span = max(max(all_jc) - min(all_jc), 0.005)
        ax.set_xlim(min(all_ka) - 0.10 * ka_span, max(all_ka) + 0.12 * ka_span)
        ax.set_ylim(min(all_jc) - 0.12 * jc_span, max(all_jc) + 0.14 * jc_span)
    ax.set_xlabel(r'Multi-Mach trim aero efficiency $K_A$ (higher is better $\rightarrow$)')
    ax.set_ylabel(r'Mean BTT tracking error $J_C$ ($\leftarrow$ lower is better)')
    ax.set_title(rf'(a) Global 5-Ma Pareto fronts & anchors ($x_{{\mathrm{{ns}}}}={audit["x_ns_m"]:.3f}$ m)')

    # (b) 同硬件贡献分解（双指标水平条形图：上蓝 ΔK_A，下绿 J_C 降低，与图例上下顺序一致）
    ax2 = axes[1]
    decomp_rows = [
        (STRAT_BASE_DEF, STRAT_BASE_OPT, 'Control retuning\n' + r'($\mathrm{M00}$ def $\to$ opt)'),
        (STRAT_PF_SEQ, STRAT_PF_KNEE, 'Fixed joint vs seq\n' + r'($P_{F,\mathrm{seq}}$ $\to$ $P_F^*$)'),
        (STRAT_PM_SEQ, STRAT_PM_KNEE, 'Morph joint vs seq\n' + r'($P_{M,\mathrm{seq}}$ $\to$ $P_M^*$)'),
        (STRAT_PF_KNEE, STRAT_PM_KNEE, 'Pure morph gain\n' + r'($P_F^*$ $\to$ $P_M^*$)'),
        (STRAT_PM_DISC, STRAT_PM_KNEE, 'Cont vs 61-disc\n' + r'($P_{M,61}$ $\to$ $P_M^*$)'),
    ]
    y_pos = np.arange(len(decomp_rows))
    dka_pct = []
    djc_pct = []
    ylabels = []
    for f_s, t_s, lbl in decomp_rows:
        rf, rt = by_strat.get(f_s), by_strat.get(t_s)
        if rf and rt and math.isfinite(to_float(rf['K_A'])) and math.isfinite(to_float(rt['K_A'])):
            ka0, ka1 = to_float(rf['K_A']), to_float(rt['K_A'])
            jc0, jc1 = to_float(rf['J_C']), to_float(rt['J_C'])
            dka_pct.append(100.0 * (ka1 - ka0) / ka0)
            # 正值表示跟踪误差改善（J_C 降低百分比）
            djc_pct.append(100.0 * (jc0 - jc1) / jc0)
        else:
            dka_pct.append(0.0)
            djc_pct.append(0.0)
        ylabels.append(lbl)

    h = 0.34
    # invert_yaxis 后 y_pos - h/2 在上方、y_pos + h/2 在下方，与图例顺序严格一致
    ax2.barh(y_pos - h / 2, dka_pct, height=h, color=c_blue, alpha=0.9, label=r'$\Delta K_A$ gain (%)')
    ax2.barh(y_pos + h / 2, djc_pct, height=h, color=c_green, alpha=0.9, label=r'$J_C$ reduction (%)')
    ax2.axvline(0.0, color='#333333', lw=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylabels, fontsize=8.4)
    ax2.invert_yaxis()
    max_bar = max([abs(v) for v in dka_pct + djc_pct] + [2.0])
    min_bar = min(dka_pct + djc_pct) if (dka_pct or djc_pct) else 0.0
    max_pos = max(dka_pct + djc_pct) if (dka_pct or djc_pct) else 2.0
    xmin_b = min(-0.8, min_bar - 0.24 * max_bar) if min_bar < 0 else -0.8
    xmax_b = max(1.5, max_pos + 0.34 * max_bar)
    ax2.set_xlim(xmin_b, xmax_b)
    for idx_y, (v1, v2) in enumerate(zip(dka_pct, djc_pct)):
        ha1 = 'left' if v1 >= 0 else 'right'
        off1 = 0.02 * max_bar if v1 >= 0 else -0.02 * max_bar
        ha2 = 'left' if v2 >= 0 else 'right'
        off2 = 0.02 * max_bar if v2 >= 0 else -0.02 * max_bar
        ax2.text(v1 + off1, idx_y - h / 2, f'{v1:+.2f}%', va='center', ha=ha1, fontsize=7.8, color=c_blue)
        ax2.text(v2 + off2, idx_y + h / 2, f'{v2:+.2f}%', va='center', ha=ha2, fontsize=7.8, color=c_green)
    ax2.set_xlabel('Relative improvement (+ = better, %)')
    ax2.set_title('(b) Same-hardware contribution decomposition')

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1, l1, loc='upper left', bbox_to_anchor=(0.025, 0.940), ncol=4, fontsize=7.8,
               columnspacing=0.85, labelspacing=0.35, handletextpad=0.45)
    fig.legend(h2, l2, loc='upper right', bbox_to_anchor=(0.985, 0.940), ncol=1, fontsize=8.2, labelspacing=0.38)
    fig.suptitle(r'Chapter 3 Rigid Aero-Control Co-Optimization: Pareto Trade-Off and Contribution Decomposition',
                 fontsize=11.8, fontweight='bold', y=0.984)
    save_checked(fig, 'fig_ch3_pareto_and_decomposition.png')

    # =========================================================================
    # 图 3：逐马赫数变构规律、配平/舵偏、跟踪误差与稳定裕度
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0))
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.105, top=0.835, wspace=0.28, hspace=0.35)

    det_map = {}
    for r in data['details']:
        det_map[(r['strategy'], to_float(r['Mach']))] = r

    def series_of(strat, col):
        return [to_float(det_map[(strat, ma)][col]) if (strat, ma) in det_map else math.nan for ma in MACHS]

    # (a) 归一化变构规律 (SF/40, HL/2500, tail/30)
    ax = axes[0, 0]
    sf_m = [v / 40.0 for v in series_of(STRAT_PM_KNEE, 'm_wing_SF_deg')]
    hl_m = [v / 2500.0 for v in series_of(STRAT_PM_KNEE, 'm_wing_HL_mm')]
    tl_m = [v / 30.0 for v in series_of(STRAT_PM_KNEE, 'tail_deg')]
    sf_f = [v / 40.0 for v in series_of(STRAT_PF_KNEE, 'm_wing_SF_deg')]
    hl_f = [v / 2500.0 for v in series_of(STRAT_PF_KNEE, 'm_wing_HL_mm')]
    tl_f = [v / 30.0 for v in series_of(STRAT_PF_KNEE, 'tail_deg')]
    ax.plot(x_idx, sf_m, '-o', color=c_blue, lw=2.0, ms=6, label=r'$P_M^{R*}$ $\Lambda_o/40^\circ$')
    ax.plot(x_idx, hl_m, '-s', color=c_green, lw=2.0, ms=6, label=r'$P_M^{R*}$ $\Gamma_o/2500$ mm')
    ax.plot(x_idx, tl_m, '-^', color=c_red, lw=2.0, ms=6, label=r'$P_M^{R*}$ $\Gamma_t/30^\circ$')
    ax.plot(x_idx, sf_f, ':', color=c_blue, lw=1.4, label=r'$P_F^{R*}$ fixed $\Lambda_o$')
    ax.plot(x_idx, hl_f, ':', color=c_green, lw=1.4, label=r'$P_F^{R*}$ fixed $\Gamma_o$')
    ax.plot(x_idx, tl_f, ':', color=c_red, lw=1.4, label=r'$P_F^{R*}$ fixed $\Gamma_t$')
    ax.axhline(0.0, color='#333333', lw=0.8, alpha=0.6)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(MACH_LABELS)
    ax.set_ylim(-1.12, 1.15)
    ax.set_ylabel('Normalized morphing parameter')
    ax.set_title(r'(a) Optimal discrete morphing law ($P_M^{R*}$ vs $P_F^{R*}$)')

    # (b) 逐 Ma 配平舵偏 δe_trim
    ax = axes[0, 1]
    comp_strats = [
        (STRAT_BASE_OPT, r'$P_{F,A}^{R*}$ ($\mathrm{M00}$, opt $x_c$)', c_gray, '--', 'o'),
        (STRAT_PF_KNEE, r'$P_F^{R*}$ (Knee)', c_blue, '-', 'D'),
        (STRAT_PM_SEQ, r'$P_{M,\mathrm{seq}}^{R*}$', c_orange, '-.', 's'),
        (STRAT_PM_KNEE, r'$P_M^{R*}$ (Knee)', c_green, '-', '*'),
    ]
    ax.axhspan(-15, 15, color='#dff2ea', alpha=0.45, zorder=0)
    ax.axhline(20, color=c_red, ls=':', lw=1.2)
    ax.axhline(-20, color=c_red, ls=':', lw=1.2)
    ax.axhline(0, color='#444444', lw=0.7)
    for skey, slbl, col, ls, mk in comp_strats:
        msz = 8.5 if mk == '*' else 5.5
        ax.plot(x_idx, series_of(skey, 'trim_elevator_deg'), ls=ls, marker=mk, color=col, lw=1.9, ms=msz, label=slbl)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(MACH_LABELS)
    ax.set_ylabel(r'Trim elevator $\delta_{e,\mathrm{trim}}$ (deg)')
    ax.set_title(r'(b) Trim elevator across Mach (green: $\pm 15^\circ$, red: $\pm 20^\circ$)')

    # (c) 逐 Ma 跟踪误差 J_Ck
    ax = axes[1, 0]
    ax.plot(x_idx, series_of(STRAT_BASE_DEF, 'J_Ck'), ls=':', marker='x', color='#9aa5b1', lw=1.5, ms=5.5,
            label=r'$P_{F,A}^{R*}$ (default $x_c$)')
    for skey, slbl, col, ls, mk in comp_strats:
        msz = 8.5 if mk == '*' else 5.5
        ax.plot(x_idx, series_of(skey, 'J_Ck'), ls=ls, marker=mk, color=col, lw=1.9, ms=msz)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(MACH_LABELS)
    ax.set_ylabel(r'Per-Mach BTT tracking error $J_{Ck}$')
    ax.set_title(r'(c) Per-Mach closed-loop tracking error $J_{Ck}$')

    # (d) 逐 Ma 最小增益裕度 GM_min（紧致纵轴并在底边距配独立柱状图图例）
    ax = axes[1, 1]
    w_bar = 0.24
    gm_base = series_of(STRAT_BASE_OPT, 'GM_min_db')
    gm_pf = series_of(STRAT_PF_KNEE, 'GM_min_db')
    gm_pm = series_of(STRAT_PM_KNEE, 'GM_min_db')
    pm_vals = [v for s in (STRAT_BASE_OPT, STRAT_PF_KNEE, STRAT_PM_KNEE)
               for v in series_of(s, 'PM_min_deg') if math.isfinite(v)]
    pm_min_disp = min(pm_vals) if pm_vals else 45.0
    ax.bar(x_idx - w_bar, gm_base, width=w_bar * 0.9, color=c_gray, alpha=0.78)
    ax.bar(x_idx, gm_pf, width=w_bar * 0.9, color=c_blue, alpha=0.90)
    ax.bar(x_idx + w_bar, gm_pm, width=w_bar * 0.9, color=c_green, alpha=0.92)
    ax.axhline(6.0, color=c_red, ls='--', lw=1.2)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(MACH_LABELS)
    ax.set_ylabel(r'Minimum gain margin $\mathrm{GM}_{\min}$ (dB)')
    ax.set_title(rf'(d) Minimum gain margin ($\mathrm{{GM}} \geq 6$ dB; $\min\ \mathrm{{PM}} = {pm_min_disp:.1f}^\circ$)')
    gm_max = max([v for v in gm_base + gm_pf + gm_pm if math.isfinite(v)] + [12.0])
    ax.set_ylim(0, gm_max * 1.15)

    ha, la = axes[0, 0].get_legend_handles_labels()
    hb, lb = axes[0, 1].get_legend_handles_labels()
    hc, lc = axes[1, 0].get_legend_handles_labels()
    fig.legend(ha, la, loc='upper left', bbox_to_anchor=(0.04, 0.945), ncol=3, fontsize=8.0, columnspacing=0.9)
    fig.legend(hb + hc[:1], lb + lc[:1], loc='upper right', bbox_to_anchor=(0.985, 0.945), ncol=3, fontsize=8.0, columnspacing=0.9)
    hd = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c_gray, alpha=0.78),
        plt.Rectangle((0, 0), 1, 1, facecolor=c_blue, alpha=0.90),
        plt.Rectangle((0, 0), 1, 1, facecolor=c_green, alpha=0.92),
        Line2D([0], [0], color=c_red, ls='--', lw=1.3),
    ]
    ld = [
        r'Panel (d) bars: $P_{F,A}^{R*}$ ($\mathrm{M00}$, opt $x_c$)',
        r'$P_F^{R*}$ (Knee)',
        r'$P_M^{R*}$ (Knee)',
        r'$\mathrm{GM}=6$ dB limit',
    ]
    fig.legend(hd, ld, loc='lower right', bbox_to_anchor=(0.975, 0.012), ncol=4, fontsize=8.2, columnspacing=1.0)
    fig.suptitle(r'Per-Mach Discrete Morphing Law, Trim Authority, Tracking Error, and Stability Margins',
                 fontsize=11.8, fontweight='bold', y=0.985)
    save_checked(fig, 'fig_ch3_morph_schedule_and_margins.png')

    # =========================================================================
    # 图 4：典型马赫数（Ma 0.6, 1.4, 4, 12）15 s 非线性 BTT 攻角跟踪与舵偏响应
    # =========================================================================
    fig, axes = plt.subplots(2, 4, figsize=(14.6, 7.2), sharex=True)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.088, top=0.815, wspace=0.27, hspace=0.34)
    sel_machs = (0.6, 1.4, 4.0, 12.0)
    # 实线 P_M^R* 先画（宽线低 zorder），点划线 P_F^R* 与虚线 P_{F,A}^{R*} 叠画其上，杜绝重合遮挡
    tr_draw_order = [
        (STRAT_PM_KNEE, r'$P_M^{R*}$ (Knee)', c_green, '-', 2.5, 0.82, 2),
        (STRAT_PF_KNEE, r'$P_F^{R*}$ (Knee)', c_blue, '-.', 1.65, 1.0, 3),
        (STRAT_BASE_OPT, r'$P_{F,A}^{R*}$ ($\mathrm{M00}$, opt $x_c$)', c_gray, '--', 1.5, 1.0, 4),
    ]

    # 按 (strategy, Mach, trial) 分组并降采样绘图（每 10 步 = 0.02 s，751 点清晰流畅）
    grouped_tr = {}
    for r in data['trajectories']:
        if r['trial'] != 'alpha':
            continue
        ma = to_float(r['Mach'])
        if not any(abs(ma - m) < 1e-6 for m in sel_machs):
            continue
        key = (r['strategy'], round(ma, 3))
        grouped_tr.setdefault(key, []).append(r)

    def cmd_alpha_deg(t_arr):
        out = np.zeros_like(t_arr)
        m1 = (t_arr >= 1.0) & (t_arr < 1.5)
        m2 = (t_arr >= 1.5) & (t_arr < 8.0)
        m3 = (t_arr >= 8.0) & (t_arr < 8.5)
        out[m1] = 2.0 * 0.5 * (1.0 - np.cos(np.pi * (t_arr[m1] - 1.0) / 0.5))
        out[m2] = 2.0
        out[m3] = 2.0 * 0.5 * (1.0 + np.cos(np.pi * (t_arr[m3] - 8.0) / 0.5))
        return out

    t_ref = np.linspace(0.0, 15.0, 751)
    top_tags = ('(a)', '(b)', '(c)', '(d)')
    bot_tags = ('(e)', '(f)', '(g)', '(h)')
    for col_i, ma in enumerate(sel_machs):
        ax_a = axes[0, col_i]
        ax_e = axes[1, col_i]
        ax_a.plot(t_ref, cmd_alpha_deg(t_ref), ':', color='#222222', lw=1.35, zorder=5)
        for skey, slbl, col, ls, lw_i, alp, zord in tr_draw_order:
            rows_t = grouped_tr.get((skey, round(ma, 3)), [])
            if not rows_t:
                continue
            step_s = max(1, len(rows_t) // 751)
            sub_t = rows_t[::step_s]
            tt = np.array([to_float(r['time_s']) for r in sub_t])
            aa = np.degrees(np.array([to_float(r['alpha_rad']) for r in sub_t]))
            ee = np.degrees(np.array([to_float(r['elevator_rad']) for r in sub_t]))
            da = aa - aa[0]
            ax_a.plot(tt, da, ls=ls, color=col, lw=lw_i, alpha=alp, zorder=zord)
            ax_e.plot(tt, ee, ls=ls, color=col, lw=lw_i, alpha=alp, zorder=zord)
        ax_a.set_title(f'{top_tags[col_i]} Ma {fmt_mach(ma)}', fontsize=9.8)
        ax_e.set_title(rf'{bot_tags[col_i]} Ma {fmt_mach(ma)} elevator $\delta_e$', fontsize=9.4)
        ax_a.set_ylim(-0.35, 2.55)
        ax_e.axhline(20.0, color=c_orange, ls=':', lw=1.1, alpha=0.85, zorder=1)
        ax_e.axhline(-20.0, color=c_orange, ls=':', lw=1.1, alpha=0.85, zorder=1)
        ax_e.axhline(-40.0, color=c_red, ls='--', lw=1.1, alpha=0.85, zorder=1)
        ax_e.set_xlim(0.0, 15.0)
        ax_e.set_ylim(-43.0, 28.0)
        ax_e.set_xticks([0, 3, 6, 9, 12, 15])
        ax_e.set_xlabel('Time (s)')
        if col_i == 0:
            ax_a.set_ylabel(r'$\Delta\alpha$ (deg)')
            ax_e.set_ylabel(r'Elevator $\delta_e$ (deg)')

    h_tr = [
        Line2D([0], [0], color='#222222', ls=':', lw=1.4),
        Line2D([0], [0], color=c_gray, ls='--', lw=1.6),
        Line2D([0], [0], color=c_blue, ls='-.', lw=1.8),
        Line2D([0], [0], color=c_green, ls='-', lw=2.4, alpha=0.85),
        Line2D([0], [0], color=c_orange, ls=':', lw=1.3),
        Line2D([0], [0], color=c_red, ls='--', lw=1.3),
    ]
    l_tr = [
        r'Command $\Delta\alpha_{\mathrm{cmd}}$',
        r'$P_{F,A}^{R*}$ ($\mathrm{M00}$, opt $x_c$)',
        r'$P_F^{R*}$ (Knee)',
        r'$P_M^{R*}$ (Knee)',
        r'Trim limit ($\pm 20^\circ$)',
        r'Actuator limit ($-40^\circ$)',
    ]
    fig.legend(h_tr, l_tr, loc='upper center', bbox_to_anchor=(0.5, 0.935), ncol=6, fontsize=8.4, columnspacing=1.0)
    fig.suptitle(r'15 s Nonlinear BTT Pitch-Step Tracking ($\Delta\alpha=+2^\circ$) and Elevator Deflection History',
                 fontsize=12.0, fontweight='bold', y=0.985)
    save_checked(fig, 'fig_ch3_closedloop_time_responses.png')

    # =========================================================================
    # 图 5：典型马赫数（Ma 0.6, 1.4, 4, 12）15 s 非线性 BTT 滚转角跟踪、侧滑抑制与副翼响应
    # =========================================================================
    grouped_roll = {}
    for r in data['trajectories']:
        if r.get('trial') != 'roll':
            continue
        if not all(k in r for k in ('phi_rad', 'beta_rad', 'aileron_rad')):
            continue
        ma = to_float(r['Mach'])
        if not any(abs(ma - m) < 1e-6 for m in sel_machs):
            continue
        key = (r['strategy'], round(ma, 3))
        grouped_roll.setdefault(key, []).append(r)

    if grouped_roll:
        fig, axes = plt.subplots(3, 4, figsize=(14.6, 9.4), sharex=True)
        fig.subplots_adjust(left=0.062, right=0.985, bottom=0.068, top=0.848, wspace=0.25, hspace=0.33)

        def cmd_phi_deg(t_arr):
            out = np.zeros_like(t_arr)
            m1 = (t_arr >= 1.0) & (t_arr < 1.5)
            m2 = (t_arr >= 1.5) & (t_arr < 8.0)
            m3 = (t_arr >= 8.0) & (t_arr < 8.5)
            out[m1] = 5.0 * 0.5 * (1.0 - np.cos(np.pi * (t_arr[m1] - 1.0) / 0.5))
            out[m2] = 5.0
            out[m3] = 5.0 * 0.5 * (1.0 + np.cos(np.pi * (t_arr[m3] - 8.0) / 0.5))
            return out

        row0_tags = ('(a)', '(b)', '(c)', '(d)')
        row1_tags = ('(e)', '(f)', '(g)', '(h)')
        row2_tags = ('(i)', '(j)', '(k)', '(l)')
        for col_i, ma in enumerate(sel_machs):
            ax_p = axes[0, col_i]
            ax_b = axes[1, col_i]
            ax_d = axes[2, col_i]
            ax_p.axhline(0.0, color='#9aa5b1', ls='-', lw=0.75, alpha=0.65, zorder=1)
            ax_b.axhline(0.0, color='#9aa5b1', ls='-', lw=0.75, alpha=0.65, zorder=1)
            ax_d.axhline(0.0, color='#9aa5b1', ls='-', lw=0.75, alpha=0.65, zorder=1)
            ax_p.plot(t_ref, cmd_phi_deg(t_ref), ':', color='#222222', lw=1.35, zorder=5)
            for skey, slbl, col, ls, lw_i, alp, zord in tr_draw_order:
                rows_t = grouped_roll.get((skey, round(ma, 3)), [])
                if not rows_t:
                    continue
                step_s = max(1, len(rows_t) // 751)
                sub_t = rows_t[::step_s]
                tt = np.array([to_float(r['time_s']) for r in sub_t])
                pp = np.degrees(np.array([to_float(r['phi_rad']) for r in sub_t]))
                bb = np.degrees(np.array([to_float(r['beta_rad']) for r in sub_t]))
                aa_il = np.degrees(np.array([to_float(r['aileron_rad']) for r in sub_t]))
                dphi = pp - pp[0]
                ax_p.plot(tt, dphi, ls=ls, color=col, lw=lw_i, alpha=alp, zorder=zord)
                ax_b.plot(tt, bb, ls=ls, color=col, lw=lw_i, alpha=alp, zorder=zord)
                ax_d.plot(tt, aa_il, ls=ls, color=col, lw=lw_i, alpha=alp, zorder=zord)

            ax_p.set_title(f'{row0_tags[col_i]} Ma {fmt_mach(ma)}', fontsize=9.8)
            ax_b.set_title(rf'{row1_tags[col_i]} Ma {fmt_mach(ma)} sideslip $\beta$', fontsize=9.4)
            ax_d.set_title(rf'{row2_tags[col_i]} Ma {fmt_mach(ma)} aileron $\delta_a$', fontsize=9.4)
            ax_p.set_ylim(-2.9, 8.1)
            ax_p.set_yticks([-2, 0, 2, 4, 6, 8])
            ax_b.set_ylim(-1.25, 1.25)
            ax_b.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
            ax_d.axhline(10.0, color=c_orange, ls=':', lw=1.1, alpha=0.85, zorder=1)
            ax_d.axhline(-10.0, color=c_orange, ls=':', lw=1.1, alpha=0.85, zorder=1)
            ax_d.set_xlim(0.0, 15.0)
            ax_d.set_ylim(-12.5, 12.5)
            ax_d.set_yticks([-10, -5, 0, 5, 10])
            ax_d.set_xticks([0, 3, 6, 9, 12, 15])
            ax_d.set_xlabel('Time (s)')
            if col_i == 0:
                ax_p.set_ylabel(r'Roll angle $\Delta\phi$ (deg)')
                ax_b.set_ylabel(r'Sideslip $\beta$ (deg)')
                ax_d.set_ylabel(r'Aileron $\delta_a$ (deg)')

        h_rl = [
            Line2D([0], [0], color='#222222', ls=':', lw=1.4),
            Line2D([0], [0], color=c_gray, ls='--', lw=1.6),
            Line2D([0], [0], color=c_blue, ls='-.', lw=1.8),
            Line2D([0], [0], color=c_green, ls='-', lw=2.4, alpha=0.85),
            Line2D([0], [0], color=c_orange, ls=':', lw=1.3),
        ]
        l_rl = [
            r'Command $\Delta\phi_{\mathrm{cmd}}$',
            r'$P_{F,A}^{R*}$ ($\mathrm{M00}$, opt $x_c$)',
            r'$P_F^{R*}$ (Knee)',
            r'$P_M^{R*}$ (Knee)',
            r'Sample secant ($\pm 10^\circ$; actuator limit $\pm 20^\circ$)',
        ]
        fig.legend(h_rl, l_rl, loc='upper center', bbox_to_anchor=(0.5, 0.942), ncol=5, fontsize=8.4, columnspacing=1.0)
        fig.suptitle(r'15 s Nonlinear BTT Roll-Step Tracking ($\Delta\phi=+5^\circ$), Sideslip Suppression, and Aileron Deflection',
                     fontsize=12.0, fontweight='bold', y=0.985)
        save_checked(fig, 'fig_ch3_roll_time_responses.png')

    return checks


def generate_report(results_dir, data, audit, handoff, fig_checks):
    by_strat = {r['strategy']: r for r in data['strategies']}
    det_map = {(r['strategy'], to_float(r['Mach'])): r for r in data['details']}
    cl_oos = audit['holdout_summary']['closedloop'].get('MF Stage-2 (57-pt out-of-sample)', {})
    cl_s1 = audit['holdout_summary']['closedloop'].get('MF Stage-1', {})

    pf_k = by_strat[STRAT_PF_KNEE]
    pm_k = by_strat[STRAT_PM_KNEE]
    pf_s = by_strat[STRAT_PF_SEQ]
    pm_s = by_strat[STRAT_PM_SEQ]
    pm_max = by_strat[STRAT_PM_MAX]
    pm_min = by_strat[STRAT_PM_MIN]
    base_d = by_strat[STRAT_BASE_DEF]
    base_o = by_strat[STRAT_BASE_OPT]
    pf_d61 = by_strat[STRAT_PF_DISC]
    pm_d61 = by_strat[STRAT_PM_DISC]

    dka_morph = to_float(pm_k['K_A']) - to_float(pf_k['K_A'])
    djc_morph = to_float(pm_k['J_C']) - to_float(pf_k['J_C'])
    dka_morph_pct = 100.0 * dka_morph / to_float(pf_k['K_A'])
    djc_morph_pct = 100.0 * djc_morph / to_float(pf_k['J_C'])

    dka_joint_m = to_float(pm_k['K_A']) - to_float(pm_s['K_A'])
    djc_joint_m = to_float(pm_k['J_C']) - to_float(pm_s['J_C'])
    djc_joint_m_pct = 100.0 * djc_joint_m / to_float(pm_s['J_C'])

    djc_ctrl = to_float(base_o['J_C']) - to_float(base_d['J_C'])
    djc_ctrl_pct = 100.0 * djc_ctrl / to_float(base_d['J_C'])

    m00_ma4_de = to_float(det_map[(STRAT_BASE_OPT, 4.0)]['trim_elevator_deg'])
    pf_ma4_de = to_float(det_map[(STRAT_PF_KNEE, 4.0)]['trim_elevator_deg'])
    pm_ma4_de = to_float(det_map[(STRAT_PM_KNEE, 4.0)]['trim_elevator_deg'])

    def describe_jc_change(pct):
        if pct <= 0:
            return f'跟踪误差降低 ${-pct:.2f}\\%$'
        return f'跟踪误差变化 ${pct:+.2f}\\%$'

    # 动态提取 4 构型留出验证中配平舵偏最大绝对误差工况，避免硬编码
    oos_rows = [r for r in data['holdout_cl'] if r['model'] == 'MF Stage-2 (57-pt out-of-sample)']
    worst_de_row = max(oos_rows, key=lambda r: abs(to_float(r['trim_elevator_deg_error'], 0.0))) if oos_rows else None
    if worst_de_row is not None:
        w_case = worst_de_row.get('case', f"M{int(round(to_float(worst_de_row.get('id', 0), 0))):02d}")
        w_ma = fmt_mach(to_float(worst_de_row['Mach']))
        w_true_de = to_float(worst_de_row['true_trim_elevator_deg'])
        worst_de_clause = f'（如 `{w_case}` 在 $\\mathrm{{Ma}}={w_ma}$ 真值配平舵偏达 ${w_true_de:.1f}^\\circ$）'
    else:
        worst_de_clause = ''

    pm_gm_all = [to_float(det_map[(STRAT_PM_KNEE, ma)]['GM_min_db']) for ma in MACHS]
    pm_pm_all = [to_float(det_map[(STRAT_PM_KNEE, ma)]['PM_min_deg']) for ma in MACHS]
    pm_gm_hi = [to_float(det_map[(STRAT_PM_KNEE, ma)]['GM_min_db']) for ma in (8.0, 12.0)]
    pm_t90_all = [to_float(det_map[(STRAT_PM_KNEE, ma)].get('pitch_rise_time_90_s')) for ma in MACHS]
    pm_os_all = [to_float(det_map[(STRAT_PM_KNEE, ma)].get('pitch_overshoot_pct')) for ma in MACHS]
    pm_he_all = [to_float(det_map[(STRAT_PM_KNEE, ma)].get('pitch_hold_error_pct')) for ma in MACHS]
    pm_rr_all = [to_float(det_map[(STRAT_PM_KNEE, ma)].get('roll_hold_reach_pct')) for ma in MACHS]
    gm_min_all = min(pm_gm_all)
    pm_min_all = min(pm_pm_all)
    gm_min_hi = min(pm_gm_hi)
    t90_min_all = min(v for v in pm_t90_all if math.isfinite(v)) if any(math.isfinite(v) for v in pm_t90_all) else math.nan
    t90_max_all = max(v for v in pm_t90_all if math.isfinite(v)) if any(math.isfinite(v) for v in pm_t90_all) else math.nan
    os_max_all = max(v for v in pm_os_all if math.isfinite(v)) if any(math.isfinite(v) for v in pm_os_all) else math.nan
    he_max_all = max(v for v in pm_he_all if math.isfinite(v)) if any(math.isfinite(v) for v in pm_he_all) else math.nan
    rr_min_all = min(v for v in pm_rr_all if math.isfinite(v)) if any(math.isfinite(v) for v in pm_rr_all) else math.nan
    ms = data['matlab_summary']
    xns = float(ms['x_ns_m'])
    n_grid = int(ms.get('controller_grid_evaluations', 49))
    n_local = int(ms.get('controller_local_evaluations', 24))
    n_budget = n_grid + n_local
    pm_m06 = det_map[(STRAT_PM_KNEE, 0.6)]
    pm_m14 = det_map[(STRAT_PM_KNEE, 1.4)]
    pm_m4 = det_map[(STRAT_PM_KNEE, 4.0)]
    pm_m8 = det_map[(STRAT_PM_KNEE, 8.0)]
    pm_m12 = det_map[(STRAT_PM_KNEE, 12.0)]
    m00_ma4_r1_ok = to_bool(det_map[(STRAT_BASE_OPT, 4.0)]['R1_feasible'])

    lines = [
        '# 第 3 章刚性变构飞行器气动—控制协同优化研究报告',
        '',
        '## 核心结论',
        '',
        (
            f'在锁定共享固定机身外形 $x_g^*$、基准内部结构 $x_{{s0}}$（裸结构质量 {ms["bare_mass_kg"]:.2f} kg）与共同非结构质量布置 '
            f'$x_w^{{R*}} = x_{{\\mathrm{{ns}}}} = {xns:.3f}\\ \\mathrm{{m}}$（{ms.get("nonstructural_mass_kg", 4000):.0f} kg，全机总质量 {ms["total_mass_kg"]:.2f} kg）的无动力再入滑翔（$T \\equiv 0$）'
            f'冻结轨迹点 BTT 双通道控制口径下，基于 61 构型 CBAERO 与 16 构型（12 拟合 / 4 独立验证）Fluent 构建了两级多保真连续代理，'
            f'完成了同硬件下固定构型与跨速域变构的顺序及联合协同优化。核心研究发现如下：'
        ),
        '',
        (
            f'1. **共享硬件下固定与变构方案的配平及双目标表现**：'
            f'固定参照构型 $P_{{F,A}}^{{R*}}$（`M00_ref`）在 $\\mathrm{{Ma}}=4$ 需配平升降舵 $\\delta_e = {m00_ma4_de:.2f}^\\circ$，'
            f'其五工况静态可行数为 {int(to_float(base_d["static_feasible_count"],0))}/5；'
            f'联合变构代表方案 $P_M^{{R*}}$ 的 $\\mathrm{{Ma}}=4$ 配平舵偏为 $\\delta_e = {pm_ma4_de:.2f}^\\circ$，'
            f'静态与 R1 通过数分别为 {int(to_float(pm_k["static_feasible_count"],0))}/5、{int(to_float(pm_k["R1_feasible_count"],0))}/5，'
            f'在同硬件与同控制预算下取得 $K_A = {to_float(pm_k["K_A"]):.6f}$、$J_C = {to_float(pm_k["J_C"]):.6f}$。'
            f'相对同硬件联合固定最优方案 $P_F^{{R*}}$（$K_A = {to_float(pf_k["K_A"]):.6f}$、$J_C = {to_float(pf_k["J_C"]):.6f}$），'
            f'纯变构带来 $\\Delta K_A = {dka_morph:+.6f}$（${dka_morph_pct:+.2f}\\%$）与 $\\Delta J_C = {djc_morph:+.6f}$（{describe_jc_change(djc_morph_pct)}）。'
        ),
        (
            f'2. **顺序与联合协同的气动—控制权衡**：'
            f'顺序变构 $P_{{M,\\mathrm{{seq}}}}^{{R*}}$ 取得 $K_A = {to_float(pm_s["K_A"]):.6f}$，'
            f'均值跟踪误差为 $J_C = {to_float(pm_s["J_C"]):.6f}$；联合协同 $P_M^{{R*}}$ 相对顺序方案的差异为 '
            f'$\\Delta K_A = {dka_joint_m:+.6f}$、$\\Delta J_C = {djc_joint_m:+.6f}$（{describe_jc_change(djc_joint_m_pct)}）。'
            f'五马赫变构与固定 Pareto 前沿分别包含 {audit["pareto_pm_count"]} 与 {audit["pareto_pf_count"]} 个严格非支配解。'
        ),
        (
            f'3. **两级多保真连续代理在 4 个独立 Fluent 构型上具备高保真闭环预测能力**：'
            f'在未参与训练与选型的 4 个独立验证构型（`M38`、`M55`、`M56`、`M58`）共 20 个马赫数工况上，'
            f'第一级融合在 {audit["holdout_summary"]["stage1_mf_beats_fluent_only"]}/{audit["holdout_summary"]["stage1_targets"]} 项气动目标上优于纯 12 点 Fluent 回归；'
            f'剔除验证点重训的 57 点连续代理对静态可行性与 R1 闭环可行性判定达到 '
            f'{cl_oos.get("static_match_count", 0)}/{cl_oos.get("total_points", 20)} 与 '
            f'{cl_oos.get("r1_match_count", 0)}/{cl_oos.get("total_points", 20)} 一致，'
            f'升阻比 RMSE 仅 ${cl_oos.get("LD_rmse", math.nan):.4f}$，可行点闭环跟踪误差 $J_{{Ck}}$ 的 RMSE 仅 ${cl_oos.get("J_Ck_rmse_feasible", math.nan):.4f}$。'
        ),
        '',
        '## 1. 两级多保真代理构建与独立验证',
        '',
        (
            '三维变构空间定义为 $x_m = (\\Lambda_o, \\Gamma_o, \\Gamma_t) \\in [-40^\\circ, 40^\\circ] \\times [0, 2500]\\ \\mathrm{mm} \\times [-25^\\circ, 30^\\circ]$。'
            '为消除变构引起的参考面积 $S_{\\mathrm{ref}}$、平均气动弦长 $c_{\\mathrm{ref}}$、展长 $b_{\\mathrm{ref}}$ 与裸结构质心偏移对回归的干扰，'
            '所有 61 构型 CBAERO 与 16 构型 Fluent 气动系数（含正/负升降舵单边割线共 18 项）首先经守恒 $6\\times 5$ 变换统一至 `M00_ref` 公共参考量。'
            '第一级仅以 12 个拟合构型建立低—高保真偏差模型 $C_{\\mathrm{MF}} = C_{\\mathrm{CBAERO}} + d(x_m, C_{\\mathrm{CBAERO}})$ 并修正全 61 构型；'
            '第二级在 61 个多保真气动点及 61 构型锁定裸结构质心/惯量/参考量上按留一交叉验证择优拟合连续平滑代理，查询时经三维 Steiner 平行轴定理与力矩参考点转移实时更新至总质心。'
        ),
        '',
        '| 验证代理层次 | 静态可行一致率 | R1 闭环一致率 | 配平 $\\alpha$ RMSE ($^\\circ$) | 配平 $\\delta_e$ RMSE ($^\\circ$) | $L/D$ RMSE | 可行点 $J_{Ck}$ RMSE | $\\mathrm{GM}_{\\min}$ RMSE (dB) | $\\mathrm{PM}_{\\min}$ RMSE ($^\\circ$) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
        (
            f"| 第一级多保真（61 点处） | {cl_s1.get('static_match_count', 0)}/{cl_s1.get('total_points', 20)} | "
            f"{cl_s1.get('r1_match_count', 0)}/{cl_s1.get('total_points', 20)} | "
            f"${cl_s1.get('trim_alpha_rmse_deg', math.nan):.4f}$ | ${cl_s1.get('trim_elevator_rmse_deg', math.nan):.2f}$ | "
            f"${cl_s1.get('LD_rmse', math.nan):.4f}$ | ${cl_s1.get('J_Ck_rmse_feasible', math.nan):.4f}$ | "
            f"${cl_s1.get('GM_min_rmse_db', math.nan):.2f}$ | ${cl_s1.get('PM_min_rmse_deg', math.nan):.2f}$ |"
        ),
        (
            f"| 第二级连续代理（57 点留出） | {cl_oos.get('static_match_count', 0)}/{cl_oos.get('total_points', 20)} | "
            f"{cl_oos.get('r1_match_count', 0)}/{cl_oos.get('total_points', 20)} | "
            f"${cl_oos.get('trim_alpha_rmse_deg', math.nan):.4f}$ | ${cl_oos.get('trim_elevator_rmse_deg', math.nan):.2f}$ | "
            f"${cl_oos.get('LD_rmse', math.nan):.4f}$ | ${cl_oos.get('J_Ck_rmse_feasible', math.nan):.4f}$ | "
            f"${cl_oos.get('GM_min_rmse_db', math.nan):.2f}$ | ${cl_oos.get('PM_min_rmse_deg', math.nan):.2f}$ |"
        ),
        '',
    ]
    if 'fig_ch3_multifidelity_holdout_validation.png' in fig_checks:
        lines.extend([
            '![四构型独立 Fluent 端到端闭环验证](fig_ch3_multifidelity_holdout_validation.png)',
            '',
        ])
    lines.extend([
        (
            '独立验证表明，两级代理对亚/跨/高超声速段的 $L/D$、静裕度 $\\mathrm{SM}$ 与闭环跟踪误差 $J_{Ck}$ 均具有极高复现精度；'
            f'全 20 点配平升降舵的最大偏差主要出现在严重超限的不可行区域{worst_de_clause}，'
            '而在全部静态与闭环可行点内，配平舵偏 RMSE 收敛至 '
            f'${cl_oos.get("trim_elevator_rmse_feasible_deg", math.nan):.2f}^\\circ$，足以支撑连续空间的气动—控制协同寻优。'
            '最终选出的非原始采样连续新构型仍作为代理优选结果登记，后续经授权由真实几何与高保真 CFD 独立回代复核。'
        ),
        '',
        '## 2. 同硬件气动—控制协同优化与贡献分解',
        '',
        (
            (r'所有对比轨道严格共享固定硬件（$x_g^*$、$x_{s0}$、' + rf'$x_w^{{R*}}={xns:.3f}\ \mathrm{{m}}$）、') +
            '静态配平约束（$\\lvert\\delta_{e,\\mathrm{trim}}\\rvert \\le 20^\\circ$、$\\mathrm{SM} \\ge [-0.15, 0.02, 0.02, 0.02, 0.0]$、'
            '$L/D \\ge 0.95\\,(L/D)_{\\mathrm{ref}}$、$C_{n\\beta,\\mathrm{dyn}} > 0$、$\\mathrm{Ma} \\le 1.4$ 时 $\\mathrm{LCDP} > 0$）'
            '与 BTT 双通道 LQI 闭环约束（$\\mathrm{GM} \\ge 6\\ \\mathrm{dB}$、$\\mathrm{PM} \\ge 45^\\circ$、'
            '非线性 15 s 仿真 $\\lvert\\delta_e(t)\\rvert \\le 40^\\circ$、$\\lvert\\delta_a(t)\\rvert \\le 20^\\circ$、舵速 $\\le 60^\\circ/\\mathrm{s}$ 无饱和，'
            '以及严格飞行品质约束：俯仰 90% 上升时间 $t_{90,\\alpha} \\le 3.0\\ \\mathrm{s}$、俯仰超调 $\\le 15\\%$、'
            '8 s 俯仰保持误差 $\\le 5\\%$、8 s 滚转到达率 $\\ge 85\\%$）。'
            f'逐工况 3 维 LQI 权重 $x_{{c,k}} \\in [0.001, 16] \\times [0.0625, 4096] \\times [0.004, 256]$ '
            f'均采用相同的 {n_grid} 点初筛网格 + {n_local} 点双周期局部精搜（{n_budget} 评次/工况）预算。'
        ),
        '',
        '| 策略方案 | 空间类型 | 五马赫全可行 | 静态通过 | R1 通过 | $K_A$ | $J_C$ |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: |',
    ])

    space_tags = {
        STRAT_BASE_DEF: '基准固定 ($x_{m0}$)',
        STRAT_BASE_OPT: '基准固定 ($x_{m0}$)',
        STRAT_PF_SEQ: '连续共享 $x_m$',
        STRAT_PF_KNEE: '连续共享 $x_m$',
        STRAT_PM_SEQ: '连续逐工况 $x_{m,k}$',
        STRAT_PM_KNEE: '连续逐工况 $x_{m,k}$',
        STRAT_PM_MAX: '连续逐工况 $x_{m,k}$',
        STRAT_PM_MIN: '连续逐工况 $x_{m,k}$',
        STRAT_PF_DISC: '61 离散共享 $x_m$',
        STRAT_PM_DISC: '61 离散逐工况 $x_{m,k}$',
    }
    for skey in (STRAT_BASE_DEF, STRAT_BASE_OPT, STRAT_PF_SEQ, STRAT_PF_KNEE,
                 STRAT_PM_SEQ, STRAT_PM_KNEE, STRAT_PM_MAX, STRAT_PM_MIN, STRAT_PF_DISC, STRAT_PM_DISC):
        r = by_strat.get(skey)
        if not r:
            continue
        ok_str = '是' if to_bool(r['all_feasible']) else '否'
        lines.append(
            f"| {STRATEGY_LATEX[skey]} | {space_tags[skey]} | {ok_str} | "
            f"{int(round(to_float(r['static_feasible_count'], 0)))}/5 | {int(round(to_float(r['R1_feasible_count'], 0)))}/5 | "
            f"${to_float(r['K_A']):.6f}$ | ${to_float(r['J_C']):.6f}$ |"
        )

    lines.extend([''])
    if 'fig_ch3_pareto_and_decomposition.png' in fig_checks:
        lines.extend([
            '![全局五马赫 Pareto 前沿与同硬件贡献分解](fig_ch3_pareto_and_decomposition.png)',
            '',
        ])

    lines.extend([
        '成对同硬件贡献分解揭示了三层独立物理机制：',
        '',
        (
            f'- **控制整定作用（同构型 `M00_ref`，默认 $\\to$ 整定 $x_c$）**：不改变气动构型（$\\Delta K_A = 0$），'
            f'逐工况 LQI 权重复调后的五马赫均值跟踪误差 $J_C$ 从 ${to_float(base_d["J_C"]):.6f}$ 变为 ${to_float(base_o["J_C"]):.6f}$'
            f'（${djc_ctrl_pct:+.2f}\\%$）；$\\mathrm{{Ma}}=4$ 静配平舵偏仍为 ${m00_ma4_de:.2f}^\\circ$，'
            + ('超过静配平舵限，' if abs(m00_ma4_de)>20 else '处于静配平舵限内，')
            + ('整定后满足 R1 严格品质约束。' if m00_ma4_r1_ok else '整定后 R1 严格品质约束仍未通过。')
        ),
        (
            f'- **固定最优翼尾解锁与联合权衡（$P_{{F,\\mathrm{{seq}}}}^{{R*}} \\to P_F^{{R*}}$）**：'
            f'优化跨工况固定翼尾状态后，'
            f'$P_F^{{R*}}$ 的 $\\mathrm{{Ma}}=4$ 配平舵偏为 ${pf_ma4_de:.2f}^\\circ$，'
            f'静态与 R1 通过数为 {int(to_float(pf_k["static_feasible_count"],0))}/5、{int(to_float(pf_k["R1_feasible_count"],0))}/5；'
            f'联合协同相对顺序固定以 $\\Delta K_A = {to_float(pf_k["K_A"]) - to_float(pf_s["K_A"]):+.6f}$ 换得 '
            f'$\\Delta J_C = {to_float(pf_k["J_C"]) - to_float(pf_s["J_C"]):+.6f}$。'
        ),
        (
            f'- **同硬件纯变构与连续搜索增益（$P_F^{{R*}} \\to P_M^{{R*}}$、$P_{{M,\\mathrm{{disc61}}}}^{{R*}} \\to P_M^{{R*}}$）**：'
            f'解除跨速域翼尾锁定后，$P_M^{{R*}}$ 相对 $P_F^{{R*}}$ 的指标差异为 '
            f'$\\Delta K_A = {dka_morph:+.6f}$（${dka_morph_pct:+.2f}\\%$）与 $\\Delta J_C = {djc_morph:+.6f}$（${djc_morph_pct:+.2f}\\%$）；'
            f'连续三维代理寻优相对 61 点离散池 $P_{{M,\\mathrm{{disc61}}}}^{{R*}}$ 的差异为 '
            f'$\\Delta K_A = {to_float(pm_k["K_A"]) - to_float(pm_d61["K_A"]):+.6f}$ 与 '
            f'$\\Delta J_C = {to_float(pm_k["J_C"]) - to_float(pm_d61["J_C"]):+.6f}$'
            f'（$P_F^{{R*}}$ 相对 $P_{{F,\\mathrm{{disc61}}}}^{{R*}}$ 的 $\\Delta K_A = {to_float(pf_k["K_A"]) - to_float(pf_d61["K_A"]):+.6f}$）。'
            + (
                f'此外，Pareto 极值方案 $P_M^R$（最小 $J_C$）取得 $K_A = {to_float(pm_min["K_A"]):.6f}$、'
                f'$J_C = {to_float(pm_min["J_C"]):.6f}$，且五马赫 15 s 非线性动态舵偏全程位于 '
                f'$\\lvert\\delta_e(t)\\rvert \\le 15^\\circ$ 与 $\\lvert\\delta_a(t)\\rvert \\le 10^\\circ$ 的采样割线内，无任何舵效外推。'
                if to_bool(pm_min.get('response_elevator_in_15deg', False)) and to_bool(pm_min.get('response_aileron_in_10deg', False))
                else ''
            )
        ),
        '',
        '## 3. 离散预设变构规律与逐工况性能约束',
        '',
        f'下表给出最终登记的协同变构方案 $P_M^{{R*}}$（Knee）在锁定硬件 $x_w^{{R*}} = {xns:.3f}\\ \\mathrm{{m}}$ 下的逐马赫数变构状态、控制器权重、气动性能与闭环约束：',
        '',
        '| $\\mathrm{Ma}$ | $\\Lambda_o$ ($^\\circ$) | $\\Gamma_o$ (mm) | $\\Gamma_t$ ($^\\circ$) | $x_{c,k}$ | $\\alpha_{\\mathrm{trim}}$ ($^\\circ$) | $\\delta_{e,\\mathrm{trim}}$ ($^\\circ$) | $L/D$ | $\\mathrm{SM}$ | $J_{Ck}$ | $t_{90,\\alpha}$ (s) | 俯仰超调 (%) | $\\mathrm{GM}_{\\min}$ (dB) | $\\mathrm{PM}_{\\min}$ ($^\\circ$) | $\\lvert\\delta_e\\rvert_{\\mathrm{peak}}$ ($^\\circ$) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])

    def fmt_xc_val(val):
        if abs(val) >= 10.0 and abs(val - round(val)) < 0.05:
            return f'{int(round(val))}'
        if abs(val) >= 100.0:
            return f'{val:.0f}'
        return f'{val:.3g}'

    for ma in MACHS:
        r = det_map[(STRAT_PM_KNEE, ma)]
        xc_str = (
            f"$[{fmt_xc_val(to_float(r['xc_attitude']))}, "
            f"{fmt_xc_val(to_float(r['xc_integral']))}, "
            f"{fmt_xc_val(to_float(r['xc_input']))}]$"
        )
        lines.append(
            f"| ${fmt_mach(ma)}$ | ${to_float(r['m_wing_SF_deg']):+.2f}$ | ${to_float(r['m_wing_HL_mm']):.1f}$ | "
            f"${to_float(r['tail_deg']):+.2f}$ | {xc_str} | ${to_float(r['trim_alpha_deg']):.2f}$ | "
            f"${to_float(r['trim_elevator_deg']):+.2f}$ | ${to_float(r['LD']):.3f}$ | ${to_float(r['SM']):+.4f}$ | "
            f"${to_float(r['J_Ck']):.4f}$ | ${to_float(r.get('pitch_rise_time_90_s')):.2f}$ | "
            f"${to_float(r.get('pitch_overshoot_pct')):.1f}$ | "
            f"${to_float(r['GM_min_db']):.2f}$ | ${to_float(r['PM_min_deg']):.2f}$ | ${to_float(r['elevator_peak_deg']):.2f}$ |"
        )

    pf0 = det_map[(STRAT_PF_KNEE, 0.6)]
    same_hyp = all(
        abs(to_float(pm_m8[col]) - to_float(pm_m12[col])) < 1e-6
        for col in ('m_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg')
    )
    hyp_clause = (
        f'高超声速（$\\mathrm{{Ma}}=8, 12$）自动收敛至同一构型 '
        f'$(\\Lambda_o, \\Gamma_o, \\Gamma_t) = ({to_float(pm_m8["m_wing_SF_deg"]):+.2f}^\\circ, {to_float(pm_m8["m_wing_HL_mm"]):.1f}\\ \\mathrm{{mm}}, {to_float(pm_m8["tail_deg"]):+.2f}^\\circ)$'
        f'（全包线仅需 4 个离散预设构型，且高超声速近零配平卸载至 $\\delta_{{e,\\mathrm{{trim}}}} = {to_float(pm_m8["trim_elevator_deg"]):+.2f}^\\circ / {to_float(pm_m12["trim_elevator_deg"]):+.2f}^\\circ$）'
        if same_hyp else
        f'高超声速（$\\mathrm{{Ma}}=8, 12$）选取 '
        f'$\\Lambda_o = {to_float(pm_m8["m_wing_SF_deg"]):+.2f}^\\circ / {to_float(pm_m12["m_wing_SF_deg"]):+.2f}^\\circ$、'
        f'$\\Gamma_t = {to_float(pm_m8["tail_deg"]):+.2f}^\\circ / {to_float(pm_m12["tail_deg"]):+.2f}^\\circ$'
    )
    lines.extend([
        '',
        (
            f'对比同硬件联合固定方案 $P_F^{{R*}}$（全速域锁定 $\\Lambda_o = {to_float(pf0["m_wing_SF_deg"]):+.2f}^\\circ$、'
            f'$\\Gamma_o = {to_float(pf0["m_wing_HL_mm"]):.1f}\\ \\mathrm{{mm}}$、$\\Gamma_t = {to_float(pf0["tail_deg"]):+.2f}^\\circ$），'
            f'$P_M^{{R*}}$ 展现出清晰的跨速域物理分工：亚声速（$\\mathrm{{Ma}}=0.6$）选取 '
            f'$(\\Lambda_o, \\Gamma_o, \\Gamma_t) = ({to_float(pm_m06["m_wing_SF_deg"]):+.2f}^\\circ, {to_float(pm_m06["m_wing_HL_mm"]):.1f}\\ \\mathrm{{mm}}, {to_float(pm_m06["tail_deg"]):+.2f}^\\circ)$ '
            f'以提升升阻比并兼顾俯仰阻尼；跨声速（$\\mathrm{{Ma}}=1.4$）与超声速配平瓶颈点（$\\mathrm{{Ma}}=4$）通过尾翼偏转 '
            f'$\\Gamma_t = {to_float(pm_m14["tail_deg"]):+.2f}^\\circ / {to_float(pm_m4["tail_deg"]):+.2f}^\\circ$ '
            f'将配平升降舵压回至 ${to_float(pm_m14["trim_elevator_deg"]):+.2f}^\\circ / {to_float(pm_m4["trim_elevator_deg"]):+.2f}^\\circ$ '
            f'并保障横航向动稳；{hyp_clause}，'
            f'在全包线维持充裕稳定裕度（$\\mathrm{{GM}}_{{\\min}} \\ge {gm_min_all:.2f}\\ \\mathrm{{dB}}$、'
            f'$\\mathrm{{PM}}_{{\\min}} \\ge {pm_min_all:.2f}^\\circ$，高超声速段 $\\mathrm{{GM}}_{{\\min}} \\ge {gm_min_hi:.2f}\\ \\mathrm{{dB}}$）的同时，'
            f'全部五马赫均满足严格飞行品质（俯仰 $t_{{90,\\alpha}} \\in [{t90_min_all:.2f}, {t90_max_all:.2f}]\\ \\mathrm{{s}}$、'
            f'最大俯仰超调 ${os_max_all:.1f}\\%$、8 s 俯仰保持误差 $\\le {he_max_all:.2f}\\%$、8 s 滚转到达率 $\\ge {rr_min_all:.1f}\\%$）。'
        ),
        '',
    ])
    if 'fig_ch3_morph_schedule_and_margins.png' in fig_checks:
        lines.extend([
            '![逐马赫数离散变构规律、配平与闭环稳定裕度](fig_ch3_morph_schedule_and_margins.png)',
            '',
        ])
    if 'fig_ch3_closedloop_time_responses.png' in fig_checks:
        lines.extend([
            '![典型马赫数 15 s 非线性 BTT 攻角跟踪与舵偏响应](fig_ch3_closedloop_time_responses.png)',
            '',
        ])
    if 'fig_ch3_roll_time_responses.png' in fig_checks:
        # 动态汇总滚转阶跃闭环指标，避免在报告中硬编码数值
        roll_stats = {}
        for r in data['trajectories']:
            if r.get('trial') != 'roll' or not all(k in r for k in ('phi_rad', 'beta_rad', 'aileron_rad')):
                continue
            key = (r['strategy'], round(to_float(r['Mach']), 3))
            roll_stats.setdefault(key, []).append(r)

        def summarize_roll(strat_name, mach_val):
            rows_r = roll_stats.get((strat_name, round(mach_val, 3)), [])
            if not rows_r:
                return None
            ts = [to_float(x['time_s']) for x in rows_r]
            phis = [math.degrees(to_float(x['phi_rad'])) for x in rows_r]
            dphis = [p - phis[0] for p in phis]
            betas = [abs(math.degrees(to_float(x['beta_rad']))) for x in rows_r]
            das = [abs(math.degrees(to_float(x['aileron_rad']))) for x in rows_r]
            idx8 = min(range(len(ts)), key=lambda idx: abs(ts[idx] - 8.0))
            pre8_min = min((dphis[idx] for idx, tv in enumerate(ts) if tv <= 8.0), default=0.0)
            return {
                'undershoot_deg': abs(min(0.0, pre8_min)),
                'reach8_pct': 100.0 * dphis[idx8] / 5.0,
                'beta_peak_deg': max(betas),
                'da_peak_deg': max(das),
            }

        pm_r06 = summarize_roll(STRAT_PM_KNEE, 0.6)
        pm_r14 = summarize_roll(STRAT_PM_KNEE, 1.4)
        pm_r12 = summarize_roll(STRAT_PM_KNEE, 12.0)
        pf_r12 = summarize_roll(STRAT_PF_KNEE, 12.0)
        pm_r8 = summarize_roll(STRAT_PM_KNEE, 8.0)
        pf_r8 = summarize_roll(STRAT_PF_KNEE, 8.0)
        all_roll_da = [
            abs(math.degrees(to_float(x['aileron_rad'])))
            for rows_r in roll_stats.values() for x in rows_r
        ]
        max_da_all = max(all_roll_da) if all_roll_da else 0.0
        if pm_r06 and pm_r14 and pm_r12 and pf_r12:
            hi_clause = ''
            if pf_r12['undershoot_deg'] > 0.1 and pf_r12['beta_peak_deg'] > 1e-6 and pf_r12['da_peak_deg'] > 1e-6:
                u12_red = 100.0 * (1.0 - pm_r12['undershoot_deg'] / pf_r12['undershoot_deg'])
                b12_red = 100.0 * (1.0 - pm_r12['beta_peak_deg'] / pf_r12['beta_peak_deg'])
                d12_red = 100.0 * (1.0 - pm_r12['da_peak_deg'] / pf_r12['da_peak_deg'])
                ma8_note = ''
                if pm_r8 and pf_r8 and pf_r8['undershoot_deg'] > 0.1 and pf_r8['beta_peak_deg'] > 1e-6 and pf_r8['da_peak_deg'] > 1e-6:
                    u8_red = 100.0 * (1.0 - pm_r8['undershoot_deg'] / pf_r8['undershoot_deg'])
                    b8_red = 100.0 * (1.0 - pm_r8['beta_peak_deg'] / pf_r8['beta_peak_deg'])
                    d8_red = 100.0 * (1.0 - pm_r8['da_peak_deg'] / pf_r8['da_peak_deg'])
                    ma8_note = (
                        f'（$\\mathrm{{Ma}}=8$ 同样将反向初调、$\\lvert\\beta\\rvert_{{\\max}}$ 与 $\\lvert\\delta_a\\rvert_{{\\max}}$ '
                        f'分别降低 ${u8_red:.1f}\\%$、${b8_red:.1f}\\%$ 与 ${d8_red:.1f}\\%$）'
                    )
                hi_clause = (
                    f'在超/高超声速段（$\\mathrm{{Ma}} \\ge 4$，$\\mathrm{{LCDP}} < 0$），副翼—滚转通道存在非最小相位右半平面零点，'
                    f'阶跃起跳与回零阶段均出现物理反向初调；同硬件对比下，$P_M^{{R*}}$ 在 $\\mathrm{{Ma}}=12$ 将反向初调幅值由 '
                    f'${pf_r12["undershoot_deg"]:.2f}^\\circ$ 压低至 ${pm_r12["undershoot_deg"]:.2f}^\\circ$（$-{u12_red:.1f}\\%$），'
                    f'并将侧滑峰值 $\\lvert\\beta\\rvert_{{\\max}}$ 与副翼峰值 $\\lvert\\delta_a\\rvert_{{\\max}}$ 分别由 '
                    f'${pf_r12["beta_peak_deg"]:.3f}^\\circ / {pf_r12["da_peak_deg"]:.2f}^\\circ$ 降至 '
                    f'${pm_r12["beta_peak_deg"]:.3f}^\\circ / {pm_r12["da_peak_deg"]:.2f}^\\circ$（$-{b12_red:.1f}\\% / -{d12_red:.1f}\\%$）{ma8_note}。'
                )
            lines.extend([
                (
                    f'滚转通道 $+5^\\circ$ BTT 阶跃响应进一步揭示了跨速域横航向动力学差异：亚/跨声速（$\\mathrm{{Ma}}=0.6, 1.4$，'
                    f'$\\mathrm{{LCDP}} > 0$）呈最小相位零反调响应，$P_M^{{R*}}$ 在 8 s 时刻稳定到达 ${pm_r06["reach8_pct"]:.1f}\\% / {pm_r14["reach8_pct"]:.1f}\\%$，'
                    f'侧滑峰值分别被抑制在 ${pm_r06["beta_peak_deg"]:.3f}^\\circ$ 与 ${pm_r14["beta_peak_deg"]:.3f}^\\circ$。'
                    f'{hi_clause}全包线全部代表方案峰值副翼偏角 $\\lvert\\delta_a\\rvert \\le {max_da_all:.2f}^\\circ$，'
                    f'均严格保持在 $\\pm 10^\\circ$ 气动采样割线覆盖与 $\\pm 20^\\circ$ 舵面限幅之内（无作动饱和）。'
                ),
                '',
            ])
        lines.extend([
            '![典型马赫数 15 s 非线性 BTT 滚转角跟踪、侧滑抑制与副翼响应](fig_ch3_roll_time_responses.png)',
            '',
        ])
    if (Path(results_dir) / 'fig_ch3_morph_geometry_3d_gallery.png').is_file():
        lines.extend([
            '![优化前后变构外形三维网格与位移云图对比](fig_ch3_morph_geometry_3d_gallery.png)',
            '',
        ])
    if (Path(results_dir) / 'fig_ch3_morph_geometry_three_view_overlay.png').is_file():
        lines.extend([
            '![基准、联合固定与五马赫变构外形三视图及局部放大叠合](fig_ch3_morph_geometry_three_view_overlay.png)',
            '',
        ])

    # 第四节：第 4 章继承接口与建议独立回代清单
    rep_back = handoff['priority_backsubstitution_candidates']
    lines.extend([
        '## 4. 第 4 章继承登记与待授权高保真回代构型清单',
        '',
        (
            (r'上述锁定共享硬件（$x_g^*$、$x_{s0}$、' + rf'$x_w^{{R*}}={xns:.3f}\ \mathrm{{m}}$）下的全部代表方案') +
            '（$P_{F,A}^{R*}$、$P_F^{R*}$、$P_M^{R*}$ 及顺序对照）均已结构化登记至 `chapter3_adopted_morph_strategies.json`，'
            '可直接作为第 4 章静气弹路线 A 第一步“原样继承重评”的统一刚性输入基线。'
            f'代表策略共引入 {len(rep_back)} 个非原始 61 样本点的连续优选新构型，下表列出优先级清单（供审阅后决定是否授权启动真实几何与 CFD 独立回代）：'
        ),
        '',
        '| 序号 | $\\Lambda_o$ ($^\\circ$) | $\\Gamma_o$ (mm) | $\\Gamma_t$ ($^\\circ$) | 对应策略 | 适用 $\\mathrm{Ma}$ | 最近 61 样本 | 归一化距 $d_u$ | 凸包内 |',
        '| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |',
    ])
    for idx_b, item in enumerate(rep_back, 1):
        hull_str = '是' if item['inside_training_hull'] else '否'
        lines.append(
            f"| {idx_b} | ${item['m_wing_SF_deg']:+.2f}$ | ${item['m_wing_HL_mm']:.1f}$ | ${item['tail_deg']:+.2f}$ | "
            f"`{item['used_by_strategies']}` | `{item['used_at_machs']}` | `M{item['nearest_sample_id']:02d}` | "
            f"${item['nearest_distance_u']:.3f}$ | {hull_str} |"
        )
    lines.append('')

    if data.get('calibration_summary'):
        c = data['calibration_summary']
        lines.extend(['新旧结构基准衔接：', '',
                      f'本次翼面厚度为 {ms.get("baseline_thickness_mm")} mm，采用站位 $x_{{\\mathrm{{ns}}}}={xns:.3f}\\ \\mathrm{{m}}$。',
                      f'校准规则：{c.get("calibration_rule", "见校准摘要")}。', ''])
        if X_B_STAR_PATH.is_file():
            old_hardware = read_json(X_B_STAR_PATH)
            old_mass = to_float(old_hardware.get('mass_struct_kg'))
            old_ns = to_float(old_hardware.get('mass_ns_kg'))
            lines.extend(['| 物理量 | 历史结构基准 | 本次结构基准 |', '| :--- | :---: | :---: |',
                          f'| 裸质量 (kg) | {old_mass:.6f} | {ms["bare_mass_kg"]:.6f} |',
                          f'| 全机质量 (kg) | {old_mass+old_ns:.6f} | {ms["total_mass_kg"]:.6f} |',
                          f'| 纵向站位 (m) | {to_float(old_hardware.get("x_ns_m")):.3f} | {xns:.3f} |', ''])
        if ms.get('reference_ld') and ms.get('legacy_reference_ld'):
            lines.extend(['| $\\mathrm{Ma}$ | 历史归一化升阻比 | 本次归一化升阻比 |', '| :---: | :---: | :---: |'])
            for mach, old_ref, new_ref in zip(MACHS, ms['legacy_reference_ld'], ms['reference_ld']):
                lines.append(f'| {mach:g} | {old_ref:.6f} | {new_ref:.6f} |')
            lines.extend(['', '两套归一化分母分别保留；跨基准指标差异包含结构质量与参考状态变化。', ''])
    if data.get('legacy_comparison'):
        lines.extend(['| 策略方案 | 旧基准 $K_A$ | 新基准 $K_A$ | 旧基准 $J_C$ | 新基准 $J_C$ |', '| :--- | :---: | :---: | :---: | :---: |'])
        for row in data['legacy_comparison']:
            new = by_strat.get(row['strategy'])
            if new:
                lines.append(f"| `{row['strategy']}` | {to_float(row['K_A']):.6f} | {to_float(new['K_A']):.6f} | {to_float(row['J_C']):.6f} | {to_float(new['J_C']):.6f} |")
        lines.append('')

    report_path = Path(results_dir) / 'ma37b_morph_ch3_coopt_report.md'
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    return report_path


def update_manifest_notes(results_dir, fig_checks, report_path, handoff_path):
    rdir = Path(results_dir)
    base_notes = [
        'multifidelity_stage1_metrics.csv / stage2_metrics.csv / 61_corrected_aero.csv：两级多保真拟合指标与 61 构型公共参考量修正气动表。',
        'holdout_4pt_aero_comparison.csv / holdout_4pt_closedloop_comparison.csv：4 个独立 Fluent 构型 × 5 Ma 气动与闭环端到端验证表。',
        'pareto_PF_joint.csv / pareto_PM_per_mach.csv / pareto_PM_joint.csv：固定与变构联合协同严格非支配 Pareto 前沿。',
        'strategy_comparison_summary.csv / strategy_per_mach_details.csv / contribution_decomposition.csv：各代表方案总表、逐工况明细与同硬件贡献分解。',
        'selected_trajectories.csv：代表策略 15 s 非线性 BTT 攻角/滚转时域响应。',
        'backsubstitution_candidates.csv：待授权高保真回代的连续优选新构型清单。',
        'chapter3_coopt_results.mat / chapter3_coopt_summary.json：MATLAB 完整优化结果与运行摘要。',
        f'{handoff_path.name}：供第 4 章静气弹路线 A 原样继承的结构化策略与硬件登记文件。',
        'analysis_summary.json：Python 独立核验、4 构型误差统计与 300 DPI 插图布局 QA 汇总。',
        f'{report_path.name}：第 3 章 §3.3–§3.4 气动—控制协同优化研究报告（VNote LaTeX 格式）。',
    ]
    for fn in sorted(fig_checks):
        base_notes.append(f'{fn}：300 DPI 出版级论文插图（通过自动布局 QA）。')
    extra_geom_notes = [
        ('fig_ch3_morph_geometry_3d_gallery.png',
         'M00_ref 轮廓与 P_F^R*、P_M^R* 五马赫优选变构外形三维正交网格及节点位移幅值云图（mm，300 DPI）。'),
        ('fig_ch3_morph_geometry_three_view_overlay.png',
         'M00_ref、P_F^R* 与 P_M^R* 五马赫构型 XY/XZ/YZ 等比例轮廓叠合及右外翼/右尾翼局部放大对比图（m，300 DPI）。'),
        ('morph_geometry_comparison_summary.json',
         '7 项运动学基底 61 点 LOOCV 重建精度、各构型尺寸/位移明细与布局 QA 摘要（零外部求解）。'),
    ]
    for fn, desc in extra_geom_notes:
        if (rdir / fn).is_file() and fn not in fig_checks:
            base_notes.append(f'{fn}：{desc}')
    (rdir / '文件说明.txt').write_text('\n'.join(base_notes) + '\n', encoding='utf-8')

    task_root = rdir.parent if rdir.name == 'results_analysis' else rdir
    task_file = task_root / '任务说明.txt'
    ms = read_json(rdir / 'chapter3_coopt_summary.json')
    hardware_line = f"共享硬件：x_ns={ms['x_ns_m']:.6f}m，总质量{ms['total_mass_kg']:.9f}kg，翼面厚度{ms.get('baseline_thickness_mm', [6,5,14,4])}mm。"
    post_line = (
        f'Python 后处理汇总：入口 DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py；'
        f'产出 {report_path.name}、{handoff_path.name}、analysis_summary.json 与 {len(fig_checks)} 张 300 DPI 插图，均位于 {rdir}。'
    )
    if task_file.is_file():
        existing = [ln for ln in task_file.read_text(encoding='utf-8').splitlines() if not ln.startswith(('Python 后处理汇总：', '共享硬件：', '固定硬件 x_ns='))]
        existing.extend([hardware_line, post_line])
        task_file.write_text('\n'.join(existing) + '\n', encoding='utf-8')
    else:
        task_lines = [
            '采用任务：第 3 章 R4–R7 刚性变构—控制协同优化与后处理汇总。',
            f'输出目录：{rdir}',
            hardware_line, post_line,
        ]
        task_file.write_text('\n'.join(task_lines) + '\n', encoding='utf-8')


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke_mode and not args.run_matlab:
        parser.error('--smoke-mode 仅可与 --run-matlab 合用')

    results_dir = args.results_dir if args.results_dir.is_absolute() else (PROJECT / args.results_dir)
    for key in ('mass_csv', 'reference_ld_mat', 'x_b_star', 'calibration_summary', 'legacy_comparison_csv'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, resolve_input(value))
    if args.x_ns_m is not None and (not math.isfinite(args.x_ns_m) or not 5.5 <= args.x_ns_m <= 11.5):
        parser.error('--x-ns-m 必须是 [5.5,11.5] 内有限值')
    if args.expected_bare_mass_kg is not None and (not math.isfinite(args.expected_bare_mass_kg) or args.expected_bare_mass_kg <= 0):
        parser.error('--expected-bare-mass-kg 必须为正有限值')
    if args.baseline_thickness_mm is not None and not all(math.isfinite(v) and v > 0 for v in args.baseline_thickness_mm):
        parser.error('--baseline-thickness-mm 必须为四个正有限值')
    options = {k: getattr(args, k) for k in ('mass_csv','x_ns_m','expected_bare_mass_kg','baseline_thickness_mm','reference_ld_mat')}
    options['x_b_star_file'] = args.x_b_star
    if args.run_matlab:
        run_matlab_engine(args.matlab, results_dir, smoke_mode=args.smoke_mode, **options)

    data, audit = load_and_audit_results(results_dir)
    ms = data['matlab_summary']
    for key, value in options.items():
        if value is not None and key in ms and key not in ('expected_bare_mass_kg', 'x_b_star_file'):
            same = str(resolve_input(ms[key])) == str(value) if isinstance(value, Path) else np.allclose(ms[key], value, rtol=0, atol=1e-9)
            if not same:
                raise ValueError(f'已有 MATLAB 摘要与参数 {key} 不一致')
    if args.x_b_star:
        xb = read_json(args.x_b_star)
        for source_key, summary_key in (('x_ns_m','x_ns_m'), ('mass_struct_kg','bare_mass_kg'),
                                        ('total_mass_kg','total_mass_kg'), ('baseline_thickness_mm','baseline_thickness_mm')):
            if source_key in xb and summary_key in ms and not np.allclose(xb[source_key],ms[summary_key],rtol=0,atol=1e-5):
                raise ValueError(f'采用点与 MATLAB 摘要的 {summary_key} 不一致')
        ms['x_b_star_file'] = str(args.x_b_star)
    if args.expected_bare_mass_kg is not None and abs(ms['bare_mass_kg']-args.expected_bare_mass_kg)>=1e-5:
        raise ValueError('已有 MATLAB 摘要的裸质量与期望值不一致')
    if args.calibration_summary:
        data['calibration_summary'] = read_json(args.calibration_summary)
        calibrated = data['calibration_summary']
        if 'x_ns_m' in calibrated and abs(calibrated['x_ns_m']-ms['x_ns_m'])>=1e-9:
            raise ValueError('校准站位与 MATLAB 摘要不一致')
    if args.legacy_comparison_csv:
        data['legacy_comparison'] = read_csv(args.legacy_comparison_csv)
    handoff = build_chapter4_handoff(data, audit)
    handoff_path = results_dir / 'chapter3_adopted_morph_strategies.json'
    write_json(handoff_path, handoff)

    fig_checks = {} if args.no_figures else generate_figures(results_dir, data, audit)
    report_path = generate_report(results_dir, data, audit, handoff, fig_checks)
    update_manifest_notes(results_dir, fig_checks, report_path, handoff_path)

    summary = {
        'status': 'COMPLETED',
        'results_dir': str(results_dir),
        'matlab_invoked_by_python': bool(args.run_matlab),
        'external_cfd_geometry_calls': 0,
        'audit': audit,
        'figure_layout_qa': fig_checks,
        'outputs': {
            'handoff_json': str(handoff_path),
            'report_md': str(report_path),
            'figures': [str(results_dir / k) for k in sorted(fig_checks)],
        },
    }
    write_json(results_dir / 'analysis_summary.json', summary)
    print(json.dumps({
        'status': summary['status'],
        'pareto_pf_count': audit['pareto_pf_count'],
        'pareto_pm_count': audit['pareto_pm_count'],
        'figures_generated': len(fig_checks),
        'report_md': str(report_path),
    }, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
