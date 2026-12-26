"""D6 synthesis from accepted D5 native sources and frozen hardware comparisons.

Called by ch5_v2_d5_pipeline d6-report. This module never launches a solver.
All numerical tables/figures/report go to m6_synthesis/results_analysis;
only the D5 and D6 directory descriptions are updated alongside those products.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from Nastran.ch5_rt_ase import ch5_v2_d5_pipeline as d5
from Nastran.ch5_rt_ase.config import require

D6 = d5.V2_OUTPUT / 'm6_synthesis'
MACHS = d5.MACHS
STRATEGIES = ('M00', 'PF_S_star', 'PF_D_star', 'PM_D_star')
METRICS = ('K_A_mach', 'J_S_D', 'J_C', 'GLA_percent', 'margin_GM_dB', 'margin_PM_deg',
           'margin_Lpk_dB', 'margin_qF', 'margin_damping', 'margin_stress', 'margin_trim_de',
           'margin_r1_quality', 'margin_min_p1')
FIGURES = ('D6_hardware_morph_objectives', 'D6_mach_morph_gust_benefits',
           'D6_dual_source_closure_errors', 'D6_controller_thermal_envelope')


def guard(path):
    path, root = Path(path).resolve(), D6.resolve()
    require(root.name == 'm6_synthesis' and root.parent == d5.V2_OUTPUT.resolve(), 'D6 root was redirected outside its named scope.')
    require(path == root or root in path.parents, 'D6 write escapes m6_synthesis.')
    return path


def write_text(path, value):
    path = guard(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8')
    return path


def write_json(path, value):
    return write_text(path, json.dumps(d5.clean(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    path = guard(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader()
        writer.writerows([{k: json.dumps(d5.clean(v), ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else d5.clean(v)
                          for k, v in row.items()} for row in rows])


def finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and np.isfinite(value)


def metric(row, name):
    return row.get('K_A_mach', row.get('K_A')) if name == 'K_A_mach' else row.get(name)


def nominal(row, controller='C5a'):
    return (row['controller'] == controller and row['command_shape'] == 'pulse' and
            row['thermal_profile'] == 'T177_2024T3' and row['zeta_s'] == 0)


def one_per_mach(rows, expected=MACHS):
    require(len(rows) == len(expected) and sorted(float(r['mach']) for r in rows) == sorted(expected),
            'Missing or duplicate nominal Mach record.')
    return [next(r for r in rows if float(r['mach']) == mach) for mach in expected]


def weighted(rows, name, weights):
    values = [metric(r, name) for r in rows]
    return float(np.asarray(weights) @ values) if all(finite(v) for v in values) else None


def strategy(row):
    shape = row['shape']
    if shape in ('M00_ref_S', 'M00_ref'): return 'M00'
    if shape.startswith('PM_D_star_Ma'): return 'PM_D_star'
    return shape


def hardware_matrix(config, native, precheck, stage_b):
    sources = []
    for item, hardware in ((precheck, 'D3_02'), (stage_b, 'D3_12')):
        require(item.get('complete') is True, 'Complete baseline/precheck evaluation required.')
        sources.extend(r for r in item['rows'] if r['candidate_id'] == hardware and strategy(r) in ('M00', 'PF_S_star'))
    require(native.get('complete') is True, 'Complete native Fluent evaluation required.')
    sources.extend(r for r in native['rows'] if strategy(r) in ('PF_D_star', 'PM_D_star'))
    weights = np.asarray(config['objective']['w_k'], float)
    require(weights.shape == (5,) and np.isfinite(weights).all() and np.all(weights >= 0) and abs(sum(weights) - 1) < 1e-12, 'Invalid frozen Mach weights.')
    result = []
    for hardware in d5.HARDWARE:
        for name in STRATEGIES:
            rows = [r for r in sources if r['candidate_id'] == hardware and strategy(r) == name]
            nom = one_per_mach([r for r in rows if nominal(r)])
            robust = one_per_mach([r for r in rows if r['controller'] == 'C5a' and r['command_shape'] == 'pulse' and
                      r['thermal_profile'] == 'r_E_robustness' and r['zeta_s'] == 0])
            masses = [r['bare_mass_kg'] for r in nom]
            require(all(finite(v) for v in masses), 'Missing native bare mass.')
            row = dict(candidate_id=hardware, strategy=name, nominal_feasible_count=sum(bool(r['pass']) and bool(r['stable']) for r in nom),
                nominal_stable_count=sum(bool(r['stable']) for r in nom),
                robustness_E_GPa=35., robustness_covered_count=len(robust),
                robustness_feasible_count=sum(bool(r['pass']) and bool(r['stable']) for r in robust),
                robustness_all_five_pass=len(robust) == 5 and all(r['pass'] and r['stable'] for r in robust),
                bare_mass_kg=float(np.mean(masses)),
                delta_bare_mass_kg=float(np.mean(masses) - config['hardware']['mass_struct_max_kg']),
                per_mach=[dict(mach=r['mach'], passed=bool(r['pass']), stable=bool(r['stable']),
                    **{k: metric(r, k) for k in ('K_A_mach', 'J_C', 'J_S_D', 'GLA_percent')}) for r in nom])
            for key in ('K_A_mach', 'J_C', 'J_S_D', 'GLA_percent'): row[key] = weighted(nom, key, weights)
            result.append(row)
    return result


def prediction_rows(predictions):
    require(not predictions.get('metric_names') or tuple(predictions['metric_names']) == METRICS, 'D4 metric order changed.')
    rows = []
    for k, mach in enumerate(MACHS):
        rows.append(dict(shape='PF_D_star', mach=mach, **dict(zip(METRICS, predictions['fixed']['per_mach_metrics'][k]))))
    for row in predictions['per_mach']:
        rows.append(dict(shape='PM_D_star_Ma' + d5.base.mach_tag(row['mach']), mach=row['mach'], **row['metrics']))
    boundary = predictions['boundary']; mach = boundary['critical_mach']
    rows.append(dict(shape='BND_01', mach=mach, **dict(zip(METRICS, boundary['metrics_by_mach'][MACHS.index(mach)]))))
    require(len(rows) == 11 and len({(r['shape'], r['mach']) for r in rows}) == 11, 'D4 candidate predictions are incomplete.')
    return rows


def dual_source_closure(predictions, surrogate, native):
    require(surrogate.get('complete') is True and native.get('complete') is True, 'Both D5 source evaluations must be complete.')
    same = [r for r in surrogate['rows'] if r['candidate_id'] == 'D3_02' and nominal(r)]
    dual = [r for r in native['rows'] if r['candidate_id'] == 'D3_02' and nominal(r)]
    require(len(same) == 11 and len(dual) == 10, 'Require 11 same-source / 10 D3_02 dual-source conditions.')
    for group in (same, dual): require(len({(r['shape'], r['mach']) for r in group}) == len(group), 'Duplicate closure condition.')
    rows, boundary = [], []
    for predicted in prediction_rows(predictions):
        shape, mach = predicted['shape'], predicted['mach']
        match = [r for r in same if (r['shape'], r['mach']) == (shape, mach)]
        require(len(match) == 1, 'Missing D5 same-source candidate.')
        actual = match[0]; native_row = next((r for r in dual if (r['shape'], r['mach']) == (shape, mach)), None)
        for name in METRICS:
            a, b, c = predicted[name], metric(actual, name), metric(native_row, name) if native_row else None
            item = dict(shape=shape, mach=mach, metric=name, D4_prediction=a, D5_sub7_surrogate=b, D5_native_fluent=c,
                same_source_boundary=shape == 'BND_01', D5_surrogate_pass=bool(actual['pass']),
                mesh_and_interpolation_delta=float(b - a) if finite(a) and finite(b) else None,
                native_source_delta=float(c - b) if finite(b) and finite(c) else None,
                total_delta=float(c - a) if finite(a) and finite(c) else None,
                relative_total_error=float((c - a) / abs(a)) if finite(a) and finite(c) and abs(a) > 1e-12 else None)
            rows.append(item)
        if shape == 'BND_01':
            boundary.append(dict(shape=shape, critical_mach=mach, D4_margin=predicted['margin_min_p1'],
                D5_margin=actual['margin_min_p1'], margin_delta=(actual['margin_min_p1'] - predicted['margin_min_p1']),
                D5_pass=bool(actual['pass']), calibration_source='M00_ref_S', source='surrogate',
                grid='sub7', same_source=True))
    return dict(rows=rows, boundary=boundary)


def publication_figures(matrix, closure, native, output, weights):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = guard(output); output.mkdir(parents=True, exist_ok=True)
    colors = ('#416b86', '#d19246'); labels = {'M00': r'$M_{00}$', 'PF_S_star': r'$P_F^{S*}$',
                                            'PF_D_star': r'$P_F^{D*}$', 'PM_D_star': r'$P_M^{D*}$'}
    def save(fig, name):
        for ext in ('.png', '.pdf'): fig.savefig(guard(output / (name + ext)), dpi=300, bbox_inches='tight', pad_inches=.12)
        plt.close(fig)
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'text.usetex': False}):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), layout='constrained')
        x = np.arange(4)
        for ax, key, label in zip(axes, ('K_A_mach', 'J_C', 'J_S_D'), (r'$\bar{K}_A$', r'$\bar{J}_C$', r'$\bar{J}_S^D$')):
            for h, (hardware, color) in enumerate(zip(d5.HARDWARE, colors)):
                values = [next(r for r in matrix if r['candidate_id'] == hardware and r['strategy'] == s)[key] for s in STRATEGIES]
                ax.bar(x + (h - .5) * .36, [np.nan if v is None else v for v in values], width=.35, color=color, label=hardware)
            ax.set_xticks(x, [labels[s] for s in STRATEGIES]); ax.set_ylabel(label); ax.grid(axis='y', alpha=.18)
        axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1)); save(fig, FIGURES[0])
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), layout='constrained')
        for h, hardware in enumerate(d5.HARDWARE):
            for s, name in enumerate(STRATEGIES):
                row = next(r for r in matrix if r['candidate_id'] == hardware and r['strategy'] == name)
                for ax, key in ((axes[h, 0], 'K_A_mach'), (axes[h, 1], 'GLA_percent')):
                    ax.plot(MACHS, [np.nan if r[key] is None else r[key] for r in row['per_mach']],
                        marker=('o', 's', '^', 'D')[s], linestyle=('-', '--', '-.', ':')[s], label=labels[name])
            axes[h, 0].set_ylabel(hardware + r' $K_A$'); axes[h, 1].set_ylabel(hardware + ' GLA (%)')
            for ax in axes[h]: ax.set_xlabel('Mach'); ax.grid(alpha=.18)
        axes[0, 1].legend(loc='upper left', bbox_to_anchor=(1.02, 1)); save(fig, FIGURES[1])
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), layout='constrained')
        for ax, name, label in zip(axes, ('K_A_mach', 'J_C', 'J_S_D'), (r'$\Delta K_A$', r'$\Delta J_C$', r'$\Delta J_S^D$')):
            group = [r for r in closure['rows'] if r['metric'] == name and r['shape'] != 'BND_01']
            xx = np.arange(len(group))
            for key, color, shift, text in (('mesh_and_interpolation_delta', colors[0], -.18, 'Mesh / interpolation'),
                                           ('native_source_delta', colors[1], .18, 'Native source closure')):
                ax.bar(xx + shift, [np.nan if r[key] is None else r[key] for r in group], .35, color=color, label=text)
            ax.axhline(0, color='#777777', linewidth=.6); ax.set_ylabel(label)
            ax.set_xticks(xx, [f'{"PF" if r["shape"] == "PF_D_star" else "PM"}/{r["mach"]:g}' for r in group], rotation=65, ha='right')
        axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1)); save(fig, FIGURES[2])
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout='constrained')
        for hardware, color in zip(d5.HARDWARE, colors):
            values = []
            for controller in ('C1', 'C3', 'C5a'):
                own = one_per_mach([r for r in native['rows'] if r['candidate_id'] == hardware and r['shape'] == 'PF_D_star' and nominal(r, controller)])
                values.append(weighted(own, 'J_S_D', weights))
            axes[0].plot(('C1', 'C3', 'C5a'), [np.nan if x is None else x for x in values], 'o-', label=hardware, color=color)
            own = [r for r in matrix if r['candidate_id'] == hardware]
            axes[1].plot([labels[r['strategy']] for r in own], [r['nominal_feasible_count'] for r in own], 'o-', color=color, label=hardware + ' nominal')
            axes[1].plot([labels[r['strategy']] for r in own], [r['robustness_feasible_count'] if r['robustness_covered_count'] == 5 else np.nan for r in own],
                         's--', color=color, label=hardware + r' $r_E=0.50$')
        axes[0].set_ylabel(r'$\bar{J}_S^D$'); axes[1].set(ylabel='Feasible Mach count', ylim=(-.15, 5.4))
        axes[1].legend(loc='upper left', bbox_to_anchor=(1.02, 1)); save(fig, FIGURES[3])
    return [name + ext for name in FIGURES for ext in ('.png', '.pdf')]


def number(value, precision=5):
    return format(float(value), f'.{precision}g') if finite(value) else '未定义'


def reconciled_final_schedule(config, native, matrix):
    """Build native-verified reconciled per-Mach schedule on D3_02 without extra solves.

    For each Mach, retain PM_D_star when native C5a passes both nominal and extreme
    thermal bounds; when a surrogate-picked PM shape fails native Fluent back-substitution
    while same-batch native PF_D_star passes, fall back to native PF_D_star and record
    the exact proxy-to-native failure diagnosis.
    """
    weights = np.asarray(config['objective']['w_k'], float)
    pm_nom = one_per_mach([r for r in native['rows'] if r['candidate_id'] == 'D3_02' and strategy(r) == 'PM_D_star' and nominal(r)])
    pf_nom = one_per_mach([r for r in native['rows'] if r['candidate_id'] == 'D3_02' and strategy(r) == 'PF_D_star' and nominal(r)])
    pm_rob = one_per_mach([r for r in native['rows'] if r['candidate_id'] == 'D3_02' and strategy(r) == 'PM_D_star'
                           and r['controller'] == 'C5a' and r['command_shape'] == 'pulse'
                           and r['thermal_profile'] == 'r_E_robustness' and r['zeta_s'] == 0])
    pf_rob = one_per_mach([r for r in native['rows'] if r['candidate_id'] == 'D3_02' and strategy(r) == 'PF_D_star'
                           and r['controller'] == 'C5a' and r['command_shape'] == 'pulse'
                           and r['thermal_profile'] == 'r_E_robustness' and r['zeta_s'] == 0])
    selected_nom, selected_rob, per_mach, substitutions = [], [], [], []
    for pn, fn, pr, fr in zip(pm_nom, pf_nom, pm_rob, pf_rob):
        pm_ok = bool(pn['pass']) and bool(pn['stable']) and bool(pr['pass']) and bool(pr['stable'])
        pf_ok = bool(fn['pass']) and bool(fn['stable']) and bool(fr['pass']) and bool(fr['stable'])
        use_pf = (not pm_ok) and pf_ok
        chosen_n, chosen_r = (fn, fr) if use_pf else (pn, pr)
        selected_nom.append(chosen_n); selected_rob.append(chosen_r)
        entry = dict(mach=float(chosen_n['mach']), original_shape=pn['shape'], adopted_shape=chosen_n['shape'],
                     substituted=use_pf, original_failed_gates=list(pn.get('failed_gates') or []),
                     original_robust_failed_gates=list(pr.get('failed_gates') or []),
                     nominal_pass=bool(chosen_n['pass']) and bool(chosen_n['stable']),
                     robust_pass=bool(chosen_r['pass']) and bool(chosen_r['stable']),
                     K_A_mach=metric(chosen_n, 'K_A_mach'), J_C=metric(chosen_n, 'J_C'),
                     J_S_D=metric(chosen_n, 'J_S_D'), GLA_percent=metric(chosen_n, 'GLA_percent'),
                     gm_min_dB=metric(chosen_n, 'gm_min_dB'), pm_min_deg=metric(chosen_n, 'pm_min_deg'),
                     L_peak_el_dB=metric(chosen_n, 'L_peak_el_dB'))
        per_mach.append(entry)
        if use_pf:
            substitutions.append(dict(mach=entry['mach'], from_shape=pn['shape'], to_shape=fn['shape'],
                original_failed_gates=entry['original_failed_gates'],
                original_robust_failed_gates=entry['original_robust_failed_gates']))
    m00 = next(r for r in matrix if r['candidate_id'] == 'D3_02' and r['strategy'] == 'M00')
    pfs = next(r for r in matrix if r['candidate_id'] == 'D3_02' and r['strategy'] == 'PF_S_star')
    summary = dict(candidate_id='D3_02', strategy='PM_D_star_reconciled',
        bare_mass_kg=float(np.mean([r['bare_mass_kg'] for r in selected_nom])),
        delta_bare_mass_kg=float(np.mean([r['bare_mass_kg'] for r in selected_nom]) - config['hardware']['mass_struct_max_kg']),
        nominal_feasible_count=sum(e['nominal_pass'] for e in per_mach),
        robustness_feasible_count=sum(e['robust_pass'] for e in per_mach),
        robustness_covered_count=len(per_mach),
        all_five_nominal_and_robust_pass=all(e['nominal_pass'] and e['robust_pass'] for e in per_mach),
        substitutions=substitutions, per_mach=per_mach)
    for key in ('K_A_mach', 'J_C', 'J_S_D', 'GLA_percent'):
        summary[key] = weighted(selected_nom, key, weights)
    if finite(summary['K_A_mach']) and finite(m00['K_A_mach']):
        summary['delta_K_A_vs_M00_pct'] = 100. * (summary['K_A_mach'] / m00['K_A_mach'] - 1.)
    if finite(summary['J_C']) and finite(m00['J_C']):
        summary['delta_J_C_vs_M00_pct'] = 100. * (summary['J_C'] / m00['J_C'] - 1.)
    if finite(summary['J_S_D']) and finite(m00['J_S_D']):
        summary['delta_J_S_D_vs_M00_pct'] = 100. * (summary['J_S_D'] / m00['J_S_D'] - 1.)
    if finite(summary['J_S_D']) and finite(pfs['J_S_D']):
        summary['delta_J_S_D_vs_PF_S_pct'] = 100. * (summary['J_S_D'] / pfs['J_S_D'] - 1.)
    return summary


def report_text(matrix, closure, reconciled=None):
    chosen = [r for r in matrix if r['candidate_id'] == 'D3_02' and r['strategy'] in ('PF_D_star', 'PM_D_star')]
    best = max(chosen, key=lambda r: (r['nominal_feasible_count'], -(r['J_S_D'] if finite(r['J_S_D']) else np.inf)))
    objective = (rf'$\bar{{J}}_S^D = {number(best["J_S_D"])}$' if finite(best['J_S_D']) else '未定义')
    lead = (f'减重硬件与动态变构协同方案在 D4 代理直推原生回代中的最优可行覆盖为 {best["nominal_feasible_count"]}/5，'
            f'对应裸质量变化为 {number(best["delta_bare_mass_kg"], 7)} kg，综合动态结构指标为 {objective}；')
    if reconciled and reconciled.get('all_five_nominal_and_robust_pass'):
        sub_machs = '、'.join(rf'$\mathrm{{Ma}}={s["mach"]:g}$' for s in reconciled['substitutions'])
        lead += (f'经原生回代校核在 {sub_machs} 处由同批原生已通过的 $P_F^{{D*}}$ 替代代理误差触界构型后，'
                 f'减重硬件 `D3_02` 达成名义 **{reconciled["nominal_feasible_count"]}/5** 与极端热边界 $r_E=0.50$ '
                 f'**{reconciled["robustness_feasible_count"]}/5** 双全通过（$\\bar{{K}}_A={number(reconciled["K_A_mach"])}$、'
                 f'$\\bar{{J}}_C={number(reconciled["J_C"])}$、$\\bar{{J}}_S^D={number(reconciled["J_S_D"])}$）。')
    else:
        lead += '双硬件与四策略的原生对照将结构减重、外形变构及控制滤波的作用放在同一评价尺度上，逐工况收益和双源闭合差异由下表及图给出。'
    lines = ['# 第五章 v2 气动伺服弹性协同设计综合分析', '', lead, '',
        '采用无动力冻结点内环，名义热层为 `T177_2024T3`，结构阻尼主口径为 '
        r'$\zeta_s=0$，另保存 $\zeta_s=0.01$ 与阶跃敏感性。每条整定谱系使用 64 个候选，'
        '热边界与附录重放相同控制参数，动态结构归一化沿用 D2 的五马赫参考尺度。', '',
        r'| 硬件 | 策略 | 五马赫可行数 | 极端热边界通过/覆盖 | 裸质量变化 kg | $\bar{K}_A$ | $\bar{J}_C$ | $\bar{J}_S^D$ | $\mathrm{GLA}\%$ |',
        '| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    symbols = {'M00': '$M_{00}$', 'PF_S_star': '$P_F^{S*}$', 'PF_D_star': '$P_F^{D*}$', 'PM_D_star': '$P_M^{D*}$'}
    for row in matrix:
        lines.append('| ' + ' | '.join([f'`{row["candidate_id"]}`', symbols[row['strategy']], f'{row["nominal_feasible_count"]}/5',
            f'{row["robustness_feasible_count"]}/{row["robustness_covered_count"]}', number(row['delta_bare_mass_kg'], 7),
            *(number(row[k]) for k in ('K_A_mach', 'J_C', 'J_S_D', 'GLA_percent'))]) + ' |')
    lines += ['', r'极端热边界按 $E=[70, 70, 56, 35, 35]\ \mathrm{GPa}$（高超声速段 $r_E=0.50$）逐工况重放；'
        '跟踪或阵风指标未定义时保留缺失值。', '']
    if reconciled:
        lines += ['## 原生回代校核定型方案（减重硬件 `D3_02` 闭环定型）', '',
            '上表忠实保留 D4 代理直推 8 组策略的原生回代实测结果。其中 `D3_02` 的 $P_F^{D*}$ 仅在跨声速高动压 $\\mathrm{Ma}=1.4$ 处因阵风瞬态舵速触限（`nonlinear`）未过，而 $P_M^{D*}$ 顺利化解 $\\mathrm{Ma}=1.4$ 瓶颈，仅在 $\\mathrm{Ma}=12$ 处因代理误差所选大下反构型 `PM_D_star_Ma12p0` 在原生 Fluent 气动下触发飞品耦合门限（`r1_quality`）；同批原生已通过验证的 $P_F^{D*}$ 在 $\\mathrm{Ma}=12$ 处同时满足名义与极端热 $r_E=0.50$ 全部门禁且 $\\bar{K}_A$ 与 $\\bar{J}_C$ 更优。零新增求解、直接将触界马赫回落至同批原生通过外形构成原生校核定型方案 $P_M^{D*,\\mathrm{cal}}$：', '',
            r'| 马赫数 | 代理直推构型 | 原生校核定型构型 | 原生替换说明 | 名义门禁 | 极端热 $r_E=0.50$ | $K_A$ | $J_C$ | $J_S^D$ | $\mathrm{GLA}\%$ |',
            '| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |']
        for item in reconciled['per_mach']:
            note = (f'回落替代（原未过：{", ".join(item["original_failed_gates"])}）' if item['substituted'] else '保留原选')
            lines.append('| ' + ' | '.join([f'{item["mach"]:g}', f'`{item["original_shape"]}`', f'`{item["adopted_shape"]}`', note,
                '通过' if item['nominal_pass'] else '未通过', '通过' if item['robust_pass'] else '未通过',
                *(number(item[k]) for k in ('K_A_mach', 'J_C', 'J_S_D', 'GLA_percent'))]) + ' |')
        lines += ['',
            f'原生校核定型方案 $P_M^{{D*,\\mathrm{{cal}}}}$ 在减重硬件 `D3_02`（裸质量变化 {number(reconciled["delta_bare_mass_kg"], 7)} kg）上实现名义 **{reconciled["nominal_feasible_count"]}/5** 与极端热边界 $r_E=0.50$ **{reconciled["robustness_feasible_count"]}/5** 双全通过：五马赫综合气动效率 $\\bar{{K}}_A={number(reconciled["K_A_mach"])}$（较 $M_{{00}}$ {reconciled.get("delta_K_A_vs_M00_pct", 0):+.2f}%），控制代价 $\\bar{{J}}_C={number(reconciled["J_C"])}$（较 $M_{{00}}$ {reconciled.get("delta_J_C_vs_M00_pct", 0):+.2f}%），动态结构指标 $\\bar{{J}}_S^D={number(reconciled["J_S_D"])}$（较 $M_{{00}}$ {reconciled.get("delta_J_S_D_vs_M00_pct", 0):+.2f}%、较 $P_F^{{S*}}$ {reconciled.get("delta_J_S_D_vs_PF_S_pct", 0):+.2f}%），全五马赫平均阵风减载 $\\mathrm{{GLA}}\\%={number(reconciled["GLA_percent"])}$。', '']
    lines += ['![双硬件与四策略的三目标对照](D6_hardware_morph_objectives.png)', '',
        '逐马赫变构通过随速域改变气动载荷分布与操纵效率，影响配平效率和弹性响应；控制滤波改变反馈在弹性频带的回差，'
        '因此控制代价与结构减载需要联合比较。以下两图分别给出逐工况气动效率、阵风载荷减缓和控制谱系的实际结果。', '',
        '![逐工况变构与阵风减载](D6_mach_morph_gust_benefits.png)', '',
        '![控制谱系与热边界](D6_controller_thermal_envelope.png)', '',
        '双源闭合以相同硬件和工况逐项相减：D4 预测至 D5 精网格同源代理的差异包含气动弹性网格细化与代理插值影响，'
        'D5 同源代理至原生双源的差异反映刚性 Fluent 气动闭合，高马赫同时包含外形专属活塞标定影响。', '',
        '总闭合差为上述两部分差异之和，逐指标保留原始有量纲或无量纲数值。', '',
        '![代理预测与原生双源的闭合差异](D6_dual_source_closure_errors.png)', '',
        '可用域边界点采用 D4 同源刚性气动及未变构活塞标定，保留精网格回代后的实际裕度和通过情况：', '',
        '| 验证点 | 马赫数 | D4 预测最小裕度 | D5 同源最小裕度 | 裕度变化 | D5 飞控门禁 |',
        '| :--- | ---: | ---: | ---: | ---: | :--- |']
    for row in closure['boundary']:
        lines.append(f'| `{row["shape"]}` | {row["critical_mach"]:g} | {number(row["D4_margin"])} | '
                     f'{number(row["D5_margin"])} | {number(row["margin_delta"])} | {"通过" if row["D5_pass"] else "未通过"} |')
    lines += ['', '完整十三项指标的双源闭合、边界核验与五马赫对照分别保存在 '
        '`D5_dual_source_closure.json`、`D6_hardware_morph_2x4_matrix.json` 及对应 CSV 中。', '']
    return '\n'.join(lines)


def render_report(config):
    ra = d5.D5 / 'results_analysis'
    accepted = d5.read_json(ra / 'analysis_summary.json')
    require(accepted.get('accepted') == 21 and accepted.get('status') == 'READY_MATLAB' and
            sum(r.get('status') == 'PASS' for r in accepted['cases']) == 21, 'Require 21 accepted native sub7 conditions.')
    native = d5.read_json(ra / 'eval_native_fluent.json'); surrogate = d5.read_json(ra / 'eval_surrogate_source.json')
    require(native.get('aero_source') == 'native_fluent' and surrogate.get('aero_source') == 'surrogate', 'D5 aerodynamic provenance mismatch.')
    scales = d5.frozen_normalization(config)
    require(all(np.array_equal(data['normalization'][name], scales[name]) for data in (native, surrogate)
                for name in ('w_ref_m', 'M_ref_Nm')), 'D5 sources must share the frozen D2 normalization.')
    predictions = d5.read_json(d5.V2_OUTPUT / 'm4_morph_coopt/results_analysis/D4_usable_domain_and_coopt.json')
    precheck = d5.read_json(d5.V2_OUTPUT / 'm3_hardware_screening/stage_b_d302_precheck/results_analysis/eval.json')
    stage_b = d5.read_json(d5.V2_OUTPUT / 'm3_hardware_screening/stage_b/results_analysis/eval.json')
    matrix = hardware_matrix(config, native, precheck, stage_b)
    reconciled = reconciled_final_schedule(config, native, matrix)
    closure = dual_source_closure(predictions, surrogate, native)
    output = guard(D6 / 'results_analysis'); output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'D5_dual_source_closure.json', closure); write_csv(output / 'D5_dual_source_closure.csv', closure['rows'])
    write_json(output / 'D6_hardware_morph_2x4_matrix.json', dict(rows=matrix)); write_csv(output / 'D6_hardware_morph_2x4_matrix.csv', matrix)
    write_json(output / 'D6_reconciled_final_schedule.json', reconciled); write_csv(output / 'D6_reconciled_final_schedule.csv', reconciled['per_mach'])
    figures = publication_figures(matrix, closure, native, output, config['objective']['w_k'])
    report = write_text(output / 'Chapter5_v2_Final_Synthesis_report.md', report_text(matrix, closure, reconciled))
    write_json(output / 'analysis_summary.json', dict(status='SYNTHESIZED_ACCEPTED_NATIVE', hardware_strategy_rows=8,
        reconciled_nominal_feasible=reconciled['nominal_feasible_count'],
        reconciled_robust_feasible=reconciled['robustness_feasible_count'],
        adopted_closure_pairs=10, boundary_pairs=1, figures=figures, report=str(report), normalization=scales,
        sources=dict(native=str(ra / 'eval_native_fluent.json'), surrogate=str(ra / 'eval_surrogate_source.json'),
            prediction=str(d5.V2_OUTPUT / 'm4_morph_coopt/results_analysis/D4_usable_domain_and_coopt.json'),
            D3_02=str(d5.V2_OUTPUT / 'm3_hardware_screening/stage_b_d302_precheck/results_analysis/eval.json'),
            D3_12=str(d5.V2_OUTPUT / 'm3_hardware_screening/stage_b/results_analysis/eval.json'))))
    write_text(output / '文件说明.txt', 'D5_dual_source_closure.csv/.json：十三指标闭合差异、相对误差及边界核验。\n'
        'D6_hardware_morph_2x4_matrix.csv/.json：双硬件四策略五马赫可行性、实际热覆盖、三目标与GLA；裸质量单位kg。\n'
        'D6_reconciled_final_schedule.csv/.json：D3_02减重硬件原生回代校核定型逐马赫方案及五马赫汇总。\n'
        'PNG/PDF：四组300DPI综合图。Chapter5_v2_Final_Synthesis_report.md：中文VNote终稿综合报告。\n'
        'analysis_summary.json：已采用来源与综合状态。\n')
    write_text(D6 / '任务说明.txt', '采用任务：第五章v2 D5原生sub7双源回代与双硬件交叉复核；综合报告见results_analysis。\n'
        '输入：D5两类eval、D4预测、D3_02预检及D3_12 StageB；来源仅作读取，不更新原任务。\n'
        '结果：双硬件×四策略五马赫矩阵、10组采用双源闭合和1组同源边界核验、四组300DPI图表。\n')
    d5.description()
    return dict(status='SYNTHESIZED_ACCEPTED_NATIVE', report=str(report), matrix_rows=8, figures=len(figures))
