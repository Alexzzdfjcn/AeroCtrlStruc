"""Evidence-driven D1--D3 v2 publication figures, tables and Chinese report."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def finite(value):
    return isinstance(value, (int, float)) and np.isfinite(value)


def number(value, digits=4):
    return f'{value:.{digits}f}' if finite(value) else '—'


def weighted(rows, key, machs, weights, conservative='max'):
    values = []
    for mach in machs:
        group = [r.get(key) for r in rows if r['mach'] == mach]
        if not group or not all(finite(v) for v in group):
            return None
        values.append((max if conservative == 'max' else min)(group))
    return float(np.dot(weights, values))


def summarize(rows, machs, weights):
    """Count a Mach feasible only when every geometry in the group passes."""
    groups = [[r for r in rows if r['mach'] == mach] for mach in machs]
    result = dict(feasible_mach_count=sum(bool(g) and all(r['pass'] for r in g) for g in groups),
                  stable_mach_count=sum(bool(g) and all(r['stable'] for r in g) for g in groups),
                  J_S_D=weighted(rows, 'J_S_D', machs, weights), J_C=weighted(rows, 'J_C', machs, weights),
                  K_A=weighted(rows, 'K_A', machs, weights, 'min'))
    for key, function in [('gm_min_dB', min), ('pm_min_deg', min), ('L_peak_el_dB', max),
                          ('stress_ratio', max), ('qF_over_qnom', min), ('modal_damping_min', min)]:
        values = [r[key] for r in rows if finite(r.get(key))]
        result[key] = float(function(values)) if values else None
    result['failed_gates'] = dict(Counter(g for r in rows for g in r.get('failed_gates', [])))
    return result


def comparison_table(rows, group_keys, machs, weights):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    return [dict(zip(group_keys, key), **summarize(group, machs, weights)) for key, group in groups.items()]


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items() if k in fields})


def model_validation(root, conditions):
    from Nastran.ch5_rt_ase.ch5_v2_pipeline import read_json, require
    rows = []
    for shape, mach in conditions:
        directory = root / shape / (('gaf_sub7_Ma' if mach <= 4 else 'piston_Ma') + str(float(mach)).replace('.', 'p'))
        final = read_json(directory / 'rfa_final_validation.json')
        hold = read_json(directory / 'rfa_holdout_validation.json')
        pk = read_json(directory / ('RFA_native_PK_validation.json' if mach <= 4 else 'piston_PK_validation.json'))
        require(final['status'] == pk['status'] == 'PASS', 'Publication needs accepted current RFA and PK results.')
        errors = final['final_blind'].values()
        poles = [row[method] for row in pk['rows'] for method in ('MS-PK', 'MS-p')]
        require(len(pk['rows']) == 12, 'Publication needs all twelve elastic PK roots.')
        training = hold.get('pole_preservation', {})
        require(mach > 4 or training.get('training_msp_pass') is True, 'Training MSP acceptance is required.')
        rows.append(dict(shape=shape, mach=mach, order=final['order'],
            realized_state_count_zeta0=final.get('realization', {}).get('0.0', {}).get('state_count'),
            final_blind_rms_max_relative=max(e['rms_relative'] for e in errors),
            final_blind_point_max_relative=max(e['point_max_relative'] for e in final['final_blind'].values()),
            training_mac_min=training.get('minimum_training_mac'),
            training_msp_growth_max_relative=training.get('maximum_training_msp_growth_relative'),
            pk_frequency_max_relative=max(p['frequency_relative_error'] for p in poles),
            pk_damping_max_absolute=max(p['damping_absolute_error'] for p in poles),
            pk_mac_min=min(p['MAC'] for p in poles), pk_reference='NATIVE_NASTRAN' if mach <= 4 else 'AFFINE_PISTON_QEP',
            status='PASS'))
    return rows


def spread_labels(ax, points, labels):
    """Place twelve labels on fixed lanes; connectors retain point identity."""
    order = np.argsort([p[1] for p in points], kind='stable')
    for rank, i in enumerate(order):
        side = rank % 2
        ax.annotate(labels[i], points[i], xytext=(.02 if not side else .98, .08 + .84 * rank / max(1, len(order) - 1)),
                    textcoords='axes fraction', ha='left' if not side else 'right', va='center', fontsize=7,
                    bbox=dict(boxstyle='round,pad=.16', fc='white', ec='none', alpha=.88),
                    arrowprops=dict(arrowstyle='-', color='.55', lw=.55), annotation_clip=False)


def make_map(out, ranked, finalists):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout='constrained')
    ids = [r['candidate_id'].replace('D3_', '') for r in ranked]
    for ax, xkey, ykey, xlabel, ylabel, panel in [
            (axes[0, 0], 'bare_mass_kg', 'J_S_D', r'Bare mass $m_b$ (kg)', r'$J_S^D$', '(a) Mass--response tradeoff'),
            (axes[1, 0], 'x_w_m', 'f1_Hz', r'Mass station $x_w$ (m)', r'Minimum nominal $f_1$ (Hz)', '(c) Station--frequency relation'),
            (axes[1, 1], 'K_A', 'J_C', r'$K_A$', r'$J_C$', '(d) Aero/control tradeoff')]:
        xy = [(r[xkey], r[ykey] if finite(r.get(ykey)) else np.nan) for r in ranked]
        points = ax.scatter(*np.array(xy).T, c=[r['nominal_feasible_count'] for r in ranked],
                            vmin=0, vmax=5, cmap='viridis', s=55, edgecolor='white', linewidth=.6, zorder=3)
        valid = [i for i, p in enumerate(xy) if finite(p[0]) and finite(p[1])]
        spread_labels(ax, [xy[i] for i in valid], [ids[i] for i in valid])
        for row in finalists:
            if finite(row.get(xkey)) and finite(row.get(ykey)):
                coarse = next(r for r in ranked if r['candidate_id'] == row['candidate_id'])
                if finite(coarse.get(xkey)) and finite(coarse.get(ykey)):
                    ax.annotate('', xy=(row[xkey], row[ykey]), xytext=(coarse[xkey], coarse[ykey]),
                                arrowprops=dict(arrowstyle='->', color='#b13b2e', lw=.8, alpha=.65), zorder=2)
                ax.scatter(row[xkey], row[ykey], marker='*', s=160, facecolor='none', edgecolor='#b13b2e', linewidth=1.3, zorder=5)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=panel)
        ax.grid(alpha=.18, zorder=0)
        ax.margins(x=.16, y=.16)
        ax.ticklabel_format(useOffset=False, style='plain', axis='both')
    ax = axes[0, 1]
    indices = np.arange(len(ranked))
    for shift, key, color, label in [(-.25, 'nominal_feasible_count', '#276a83', 'Nominal, zero damping'),
                                   (0, 'robustness_stable_feasible_count', '#ddad45', 'Extreme thermal boundary'),
                                   (.25, 'sensitivity_feasible_count', '#7ca678', 'Nominal, 1% damping')]:
        ax.bar(indices + shift, [r[key] for r in ranked], width=.23, color=color, label=label)
    ax.set(xticks=indices, xticklabels=ids, yticks=range(6), ylim=(0, 6.15), xlabel='Candidate ID (D3_)',
           ylabel='Feasible Mach count / 5', title='(b) Pre-registered feasibility hierarchy')
    ax.legend(loc='upper center', fontsize=7, ncols=1, frameon=False)
    ax.grid(axis='y', alpha=.18)
    fig.colorbar(points, ax=[axes[0, 0], axes[1, 0], axes[1, 1]], shrink=.72, pad=.025,
                 label='Nominal C5a feasible Mach count / 5', ticks=range(6))
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='', color='#276a83', label='Stage A: M00, sub4'),
                        Line2D([], [], marker='*', linestyle='', markerfacecolor='none', color='#b13b2e',
                               markersize=11, label='Stage B: dual geometry, sub7')],
               loc='outside lower center', ncols=2, frameon=False)
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'Hardware_ASE_Evolution_Map.{extension}', dpi=300)
    plt.close(fig)


def make_inheritance_map(out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    controllers = ['C1', 'C2', 'C3', 'C4', 'C4p', 'C5a']
    strategies = ['M00', 'P_F', 'P_M']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for ax, layer, title in zip(axes, ['T177_2024T3', 'r_E_robustness'],
                               ['(a) Nominal thermal layer', '(b) Extreme thermal boundary']):
        values = np.array([[next(r['feasible_mach_count'] for r in summary
            if r['strategy'] == strategy and r['controller'] == controller and r['thermal_profile'] == layer
            and r['zeta_s'] == 0 and r['command_shape'] == 'pulse') for controller in controllers] for strategy in strategies])
        chart = ax.imshow(values, vmin=0, vmax=5, cmap='YlGnBu', aspect='auto')
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, f'{values[i,j]}/5', ha='center', va='center',
                    color='white' if values[i,j] >= 3 else '#153748', fontsize=12)
        ax.set(xticks=range(6), xticklabels=controllers, yticks=range(3),
               yticklabels=['M00', r'$P_F$', r'$P_M$'], title=title, xlabel='Controller lineage')
    axes[0].set_ylabel('Inherited geometry strategy')
    fig.colorbar(chart, ax=axes, ticks=range(6), shrink=.85, label='Feasible Mach count / 5')
    fig.suptitle('Pulse-aligned inheritance: zero structural damping', fontsize=12)
    for extension in ('png', 'pdf'):
        fig.savefig(out / f'D2_Pulse_Inheritance_Comparison.{extension}', dpi=300)
    plt.close(fig)


def render_report(config, ranked, finalists, feedback):
    from Nastran.ch5_rt_ase.ch5_v2_pipeline import read_json, write_json, V2_OUTPUT, require, hardware_mass
    out = V2_OUTPUT / 'results_analysis'
    m2 = Path(config['m2_output_dir'])
    m3 = Path(config['m3_output_dir'])
    d2 = read_json(m2 / 'results_analysis/eval.json')
    stage_a = read_json(m3 / 'stage_a/results_analysis/eval.json')
    stage_b = read_json(m3 / 'stage_b/results_analysis/eval.json')
    d308 = read_json(m3 / 'stage_a/D3_08_M00_ref_S/gaf_sub4_Ma0p6/rfa_holdout_validation.json')
    mesh = read_json(m2 / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json')
    require(d2['complete'] and stage_a['complete'] and stage_b['complete'] and mesh['status'] == 'PASS',
            'Complete D2/Stage A/Stage B evaluations and official mesh acceptance are required.')
    out.mkdir(parents=True, exist_ok=True)
    machs = [c['mach'] for c in config['conditions']]
    weights = config['objective']['w_k']
    d2_rows = [dict(r, strategy='P_M' if r['shape'].startswith('PM_') else 'P_F' if r['shape'] == 'PF_S_star' else 'M00')
               for r in d2['rows']]
    validation = model_validation(m2, list(dict.fromkeys((r['shape'], r['mach']) for r in d2_rows)))
    d2_summary = comparison_table(d2_rows, ['strategy', 'controller', 'thermal_profile', 'zeta_s', 'command_shape'], machs, weights)
    a_summary = comparison_table(stage_a['rows'], ['candidate_id', 'controller', 'thermal_profile', 'zeta_s', 'command_shape'], machs, weights)
    b_rows = [r for r in stage_b['rows'] if r['controller'] in ('C5a', 'C5b')]
    b_summary = comparison_table(b_rows, ['candidate_id', 'shape', 'controller', 'thermal_profile', 'zeta_s', 'command_shape'], machs, weights)
    reference = next(r for r in ranked if r['candidate_id'] == 'D3_01')
    feedback['screened_frequency_range_Hz'] = [min(r['f1_Hz'] for r in ranked), max(r['f1_Hz'] for r in ranked)]
    feedback['screened_station_range_m'] = [min(r['x_w_m'] for r in ranked), max(r['x_w_m'] for r in ranked)]
    feedback['finalist_design_differences'] = [dict(candidate_id=r['candidate_id'],
        delta_bare_mass_vs_D3_01_kg=r['bare_mass_kg'] - reference['bare_mass_kg'],
        delta_K_A_M00_vs_D3_01=weighted([x for x in stage_b['rows'] if x['candidate_id'] == r['candidate_id']
            and x['shape'] == 'M00_ref_S' and x['controller'] == 'C5a' and x['thermal_profile'] == 'T177_2024T3'
            and x['zeta_s'] == 0 and x['command_shape'] == 'pulse'], 'K_A', machs, weights, 'min') - reference['K_A'],
        nominal_feasible_count=r['nominal_feasible_count']) for r in finalists]
    constraint_rows = []
    for row in stage_b['rows']:
        if row['controller'] != 'C5a' or row['thermal_profile'] != 'T177_2024T3' or row['zeta_s'] != 0 or row['command_shape'] != 'pulse':
            continue
        record = {key: row.get(key) for key in ('candidate_id', 'shape', 'mach', 'pass', 'stable',
            'pitch_t90_s', 'roll_t90_s', 'pitch_overshoot_pct', 'roll_overshoot_pct', 'roll_end_error_pct', 'failed_gates')}
        for target, key, limit, sign in [('gm_margin_dB', 'gm_min_dB', 6., 1),
                ('pm_margin_deg', 'pm_min_deg', 45., 1), ('elastic_return_margin_dB', 'L_peak_el_dB', -6., -1),
                ('stress_ratio_margin', 'stress_ratio', 1., -1), ('pitch_t90_margin_s', 'pitch_t90_s', 3., -1)]:
            record[target] = sign * (row[key] - limit) if finite(row.get(key)) else None
        record['roll_t90_margin_s'] = 4.5 - row['roll_t90_s'] if row['mach'] == 12 and finite(row.get('roll_t90_s')) else None
        constraint_rows.append(record)
    feedback['nominal_C5a_constraints'] = constraint_rows
    for bracket in feedback.get('critical_frequency_station_brackets', []):
        failed = next(r for r in ranked if r['structure'] == bracket['structure']
                      and r['x_w_m'] == bracket['failed_station_m'])
        bracket['failed_candidate_id'] = failed['candidate_id']
        bracket['failed_gates_by_mach'] = {str(r['mach']): r['failed_gates'] for r in stage_a['rows']
            if r['candidate_id'] == failed['candidate_id'] and r['controller'] == 'C5a'
            and r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0 and not r['pass']}
    stage_a_table = []
    for place, row in enumerate(ranked, 1):
        hardware = next(c for c in config['hardware']['candidates'] if c['id'] == row['candidate_id'])
        x_s = config['hardware']['structures'][hardware['structure']]
        design_mass = hardware_mass(config, x_s)
        stage_a_table.append(dict(rank=place, **row, x_s=x_s, design_bare_mass_kg=design_mass,
                                 design_mass_margin_kg=config['hardware']['mass_struct_max_kg'] - design_mass))
        source = m3 / f'stage_a/{row["candidate_id"]}_M00_ref_S/hardware_mass_properties.json'
        if source.is_file():
            native = read_json(source)
            stage_a_table[-1].update(cg_total_basic_m=native['cg_total_basic_m'],
                                     I_total_frd_kg_m2=native['I_total_frd_kg_m2'])
    write_csv(out / 'D2_seven_shapes_six_controllers.csv', d2_rows)
    write_csv(out / 'D1_RFA_PK_validation.csv', validation)
    write_csv(out / 'D2_strategy_controller_summary.csv', d2_summary)
    write_csv(out / 'StageA_twelve_hardware_ranking.csv', stage_a_table)
    write_csv(out / 'StageA_all_controller_conditions.csv', stage_a['rows'])
    write_csv(out / 'StageA_hardware_controller_summary.csv', a_summary)
    write_csv(out / 'StageB_pulse_step_C5a_C5b.csv', b_rows)
    write_csv(out / 'StageB_all_controller_conditions.csv', stage_b['rows'])
    write_csv(out / 'StageB_geometry_controller_summary.csv', b_summary)
    write_csv(out / 'RouteA_nominal_constraint_feedback.csv', constraint_rows)
    make_map(out, ranked, finalists)
    make_inheritance_map(out, d2_summary)
    selected = finalists[0]
    adopted = selected['nominal_feasible_count'] == 5
    lock = dict(schema='ch5_v2_d3_hardware_lock_v1', status='LOCKED' if adopted else 'NO_NOMINAL_FEASIBLE_FINALIST',
                candidate_id=selected['candidate_id'] if adopted else None, finalists=[r['candidate_id'] for r in finalists],
                hardware=next((r for r in stage_a_table if r['candidate_id'] == selected['candidate_id']), None) if adopted else None,
                stage_b=selected, route_a=feedback)
    write_json(out / 'd3_hardware_lock.json', lock)
    summary = dict(status='D3_HARDWARE_LOCKED' if adopted else 'D3_SCREENING_COMPLETE_NO_FEASIBLE_HARDWARE',
                   counts=dict(D2_conditions=15, D2_records=len(d2['rows']), StageA_conditions=60,
                               StageA_records=len(stage_a['rows']), StageB_conditions=20, StageB_records=len(stage_b['rows'])),
                   official_mesh=mesh, ranking=ranked, finalists=finalists, route_a=feedback,
                   D1_model_validation=validation, D2_summary=d2_summary, StageA_summary=a_summary, StageB_summary=b_summary, hardware_lock=lock)
    write_json(out / 'analysis_summary.json', summary)
    if adopted:
        opening = (f'全五马赫双几何复核采用 `{selected["candidate_id"]}` 作为 D3 锁定硬件。'
                   f'其名义零结构阻尼下 C5a 在全部五个马赫点同时满足两种几何的硬门槛，'
                   f'极端热扰动边界保持 {selected["robustness_stable_feasible_count"]}/5 工况稳定且可行，'
                   f'1% 阻尼敏感性为 {selected["sensitivity_feasible_count"]}/5；'
                   f'双几何保守聚合得到 $J_S^D={number(selected["J_S_D"])}$、$J_C={number(selected["J_C"])}$。')
    else:
        opening = (f'预注册排序将 `{ranked[0]["candidate_id"]}` 与 `{ranked[1]["candidate_id"]}` 送入双几何精网格复核，'
                   f'精核中 `{finalists[0]["candidate_id"]}` 的名义全域可行数为 {finalists[0]["nominal_feasible_count"]}/5，'
                   f'`{finalists[1]["candidate_id"]}` 为 {finalists[1]["nominal_feasible_count"]}/5。D3 已完成有限硬件网格的比较与约束反馈，'
                   '当前结果保留入围硬件，尚未形成可锁定的全五马赫双几何解。')
    text = opening + '\n\n'
    text += ('## 铰链对齐构网与原生收敛证据\n\n'
             '19-patch 离散将控制面铰链与相邻承力面的条带边界对齐，左右网格采用严格镜像构造，'
             '结构插值节点在 IPS 二维平面内去重。该构造使网格加密主要改变面元尺度，'
             '从而可在相同物理模态坐标中比较广义气动力、舵面输入和对流阵风列。'
             '官方收敛检查采用末两档 sub6/sub7 与原生 PK；各项相对差异均须严格小于 5%。\n\n'
             '| $\\mathrm{Ma}$ | GAF 最大相对差异/% | PK 频率差异/% | PK 阻尼差异/% | 最小 MAC |\n'
             '|---:|---:|---:|---:|---:|\n')
    for row in mesh['cases']:
        text += (f'| {row["mach"]:g} | {100*max(e["maximum_relative"] for e in row["gaf"].values()):.4f} | '
                 f'{100*row["pk"]["frequency_max_relative"]:.4f} | {100*row["pk"]["damping_max_relative"]:.4f} | '
                 f'{row["pk"]["minimum_MAC"]:.6f} |\n')
    geometry = [m2 / f'M00_ref_S/aero_sub{level}/aligned_geometry_validation.json' for level in (6, 7)]
    if all(p.is_file() for p in geometry):
        coarse, fine = [read_json(p) for p in geometry]
        text += (f'\n基准几何的 sub6 与 sub7 分别包含 {coarse["box_count"]:,}、{fine["box_count"]:,} 个面元，'
                 f'均由 {fine["patch_count"]} 个铰链对齐分区组成，总面积同为 {fine["area_m2"]:.6f} 平方米。'
                 f'相对生成器来源面积的变化为 {100*fine["area_relative_error"]:.4f}%，'
                 f'铰轴镜像闭合的最大调整为 {1000*fine["hinge_mirror_adjustment_max_m"]:.4f} mm。\n')
    text += ('\n七个继承外形与十二候选硬件的自身模态均保持 `6 S / 6 A / 0 MIXED`，另含六个刚体广义坐标。'
             '每档保留 28 个原生约化频率及 12 个弹性根。sub6 服务于网格与原生 PK 比较；'
             '控制评价统一采用 sub7。Stage B 的 sub4/sub7 比较另存于 `mesh_validation.json` 的 '
             '`screening_fidelity_audit`，用于解释粗筛与精核差异。\n\n')
    calibrations = []
    for shape, mach in dict.fromkeys((r['shape'], r['mach']) for r in d2_rows if r['mach'] >= 8):
        path = m2 / shape / f'piston_Ma{str(float(mach)).replace(".", "p")}/piston_calibration.json'
        if path.is_file():
            calibration = read_json(path)
            calibrations.append((shape, mach, calibration['source_k_wing'], calibration['source_k_vtail']))
    if calibrations:
        text += ('高马赫采用第 4 章 v2 原生 Fluent 外形标定的翼面/V 尾区域活塞因子，'
                 '在相同自身结构模态上组装非定常算子，并完成解析 PK 一致性检查。'
                 '物理阵风统一采用因果对流参考 $x_{\\mathrm{ref}}=10.0\\ \\mathrm{m}$。\n\n'
                 '| 外形 | $\\mathrm{Ma}$ | $k_{\\mathrm{wing}}$ | $k_{\\mathrm{vtail}}$ |\n|---|---:|---:|---:|\n')
        for shape, mach, wing, tail in calibrations:
            text += f'| `{shape}` | {mach:g} | {wing:.6f} | {tail:.6f} |\n'
        text += '\n'
    if validation:
        text += ('sub7 的最小状态拟合在留出集选阶后一次性解封最终盲测。下表按机械、舵面与阵风三个分块取最差误差，'
                 'RMS 门限为 1%，逐点门限为 5%；阶次为机械/舵面实极点阶次，另保留因果阵风专用状态，'
                 '实现后的总状态数另列于 CSV。原生 PK 对比同时保留 MS-PK 与 MS-p 两种延拓。\n\n'
                 '| 外形 | $\\mathrm{Ma}$ | RFA 阶次 | 盲测最大 RMS/% | 盲测最大逐点/% | PK 最大频差/% | PK 最小 MAC |\n'
                 '|---|---:|---:|---:|---:|---:|---:|\n')
        for row in validation:
            text += (f'| `{row["shape"]}` | {row["mach"]:g} | {row["order"]} | '
                     f'{100*row["final_blind_rms_max_relative"]:.4f} | {100*row["final_blind_point_max_relative"]:.4f} | '
                     f'{100*row["pk_frequency_max_relative"]:.6f} | {row["pk_mac_min"]:.6f} |\n')
        text += '\n低马赫对比源为 Nastran 原生 PK，高马赫为同源仿射活塞二次特征值问题；完整指标见 `D1_RFA_PK_validation.csv`。\n\n'
    text += ('## 七外形继承与跨章脉冲对齐\n\n'
             '七种外形由基准、固定变构方案和五个逐马赫变构方案构成，组成 15 个评价工况。'
             '各点沿用无动力 $T\\equiv0$、冻结速压的准定常刚体内环，在自身模态与非定常气动算子上接入 ASE 反馈；'
             '非线性机动沿用既有三舵面气动插值/外推模型与总舵偏、速率限制。'
             'C1/C2 承接原增益，C3/C4/C4p/C5a 在相同 64 候选预算下整定；名义热层和零阻尼整定后，'
             '权重及滤波/前馈设计参数原样重放极端热扰动与 1% 阻尼敏感性，由同一构造器在相应热层模型上生成闭环。'
             '主指令沿用第 3、4 章的对称余弦渐变脉冲：'
             '低马赫窗口 15 s，高马赫窗口 20 s。\n\n'
             '| $\\mathrm{Ma}$ | 名义弹性模量/GPa | 极端热边界弹性模量/GPa | 独立许用应力/MPa |\n'
             '|---:|---:|---:|---:|\n')
    for c in config['conditions']:
        text += f'| {c["mach"]:g} | {c["E_nominal_GPa"]:g} | {c["E_robustness_GPa"]:g} | {c["sigma_allow_nominal_MPa"]:.6f} |\n'
    text += ('\n硬门槛采用名义热层；热边界在固定控制参数下解析缩放。闭环须严格稳定，增益裕度至少 6 dB、'
             '相位裕度至少 $45^\\circ$，弹性单通道与 MIMO 返回峰值均不超过 −6 dB，'
             '同时满足逐模态阻尼保持、随机阵风应力与舵机余量、非线性机动及阵风无饱和、R1 飞行品质与速压门控。'
             '逐模态阈值取 $\\max(0,\\zeta_{\\mathrm{ol},j}-0.001)$；$\\mathrm{Ma}\\le1.4$ 时原开环阻尼至少 0.005 的模态另保持 0.005 下限。'
             '三个舵面总位置限值为 $[40^\\circ,20^\\circ,30^\\circ]$，速率限值均为 $60^\\circ/\\mathrm{s}$。'
             'CSV 的 `qF_over_qnom` 保存闭环弹性临界速压比的扫描下界，数值 4 表示扫描至四倍名义速压弹性根仍稳定的右删失结果。\n\n'
             '$J_S^D$ 对所有外形与硬件使用 D2 基准外形冻结的五马赫尺度：\n\n'
             '$$\nJ_S^D=\\omega_m\\frac{w_{\\mathrm{man,rms}}}{w_{\\mathrm{ref}}}'
             '+\\omega_g\\left(\\gamma_M\\frac{M_{\\mathrm{gust,rms}}}{M_{\\mathrm{ref}}}'
             '+\\gamma_w\\frac{w_{\\mathrm{gust,rms}}}{w_{\\mathrm{ref}}}\\right).\n$$\n\n')
    if 'normalization' in d2:
        text += '| $\\mathrm{Ma}$ | $w_{\\mathrm{ref}}$/mm | $M_{\\mathrm{ref}}$/(kN m) | 尺度来源控制器 |\n|---:|---:|---:|---|\n'
        for j, mach in enumerate(machs):
            n = d2['normalization']
            text += f'| {mach:g} | {1000*n["w_ref_m"][j]:.6f} | {n["M_ref_Nm"][j]/1000:.6f} | {n["controllers"][j]} |\n'
        text += '\n'
    text += '$\\mathbf{w}=[' + ','.join(f'{v:g}' for v in weights) + ']$ 为固定五马赫权重，全部控制器与硬件共用。\n\n'
    text += ('| 策略 | 控制器 | 名义可行数 | $J_S^D$ | $J_C$ | 最小 GM/dB | 最小 PM/deg | 最大弹性返回/dB | 最大应力比 |\n'
             '|---|---|---:|---:|---:|---:|---:|---:|---:|\n')
    primary = lambda r: r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0
    for row in (r for r in d2_summary if primary(r)):
        text += (f'| {row["strategy"]} | {row["controller"]} | {row["feasible_mach_count"]}/5 | '
                 f'{number(row["J_S_D"])} | {number(row["J_C"])} | {number(row["gm_min_dB"],2)} | {number(row["pm_min_deg"],2)} | '
                 f'{number(row["L_peak_el_dB"],2)} | {number(row["stress_ratio"])} |\n')
    d2_c5 = [r for r in d2_summary if primary(r) and r['controller'] == 'C5a']
    text += '\nC5a 的三策略可行工况数为 ' + '、'.join(f'{r["strategy"]} {r["feasible_mach_count"]}/5' for r in d2_c5) + '。'
    base = next(r for r in d2_c5 if r['strategy'] == 'M00')
    for row in (r for r in d2_c5 if r['strategy'] != 'M00'):
        if all(finite(r.get(k)) and r[k] > 0 for r in (base, row) for k in ('J_S_D', 'J_C')):
            text += (f'{row["strategy"]} 相对基准的五马赫脉冲控制代价降低 '
                     f'{100*(1-row["J_C"]/base["J_C"]):.2f}%，结构响应目标降低 '
                     f'{100*(1-row["J_S_D"]/base["J_S_D"]):.2f}%。')
    text += ('构型差异同时改变刚性配平、控制效率和弹性反馈通道，因而继承结论由完整硬门槛共同决定。'
             '全部控制器的热层、阻尼与逐马赫指标见 `D2_seven_shapes_six_controllers.csv`。\n\n')
    text += '![脉冲对齐的六控制器继承比较](D2_Pulse_Inheritance_Comparison.png)\n\n'
    lineage = {}
    for controller in config['controllers']['inheritance']:
        group = [r for r in d2_rows if primary(r) and r['controller'] == controller]
        lineage[controller] = dict(stable=sum(r['stable'] for r in group), feasible=sum(r['pass'] for r in group),
                                   failures=Counter(g for r in group for g in r['failed_gates']))
    text += ('汇合三种策略的 15 个名义工况，C1 的稳定/可行数量为 '
             f'{lineage["C1"]["stable"]}/15 与 {lineage["C1"]["feasible"]}/15，'
             f'C2 为 {lineage["C2"]["stable"]}/15 与 {lineage["C2"]["feasible"]}/15，'
             f'C3 为 {lineage["C3"]["stable"]}/15 与 {lineage["C3"]["feasible"]}/15。'
             f'C1 的弹性 MIMO 返回约束触发 {lineage["C1"]["failures"]["elastic_return_mimo"]} 次，'
             f'C3 触发 {lineage["C3"]["failures"]["elastic_return_mimo"]} 次，'
             '反映出静态继承与仅调权重均不能替代弹性反馈通道的频域整形。'
             f'C4、C4p、C5a 的可行数分别为 {lineage["C4"]["feasible"]}/15、'
             f'{lineage["C4p"]["feasible"]}/15、{lineage["C5a"]["feasible"]}/15。'
             '控制器自由度增加与固定预算下的可行数并不必然单调对应，'
             '响应速度、前馈作用和执行机构余量之间的权衡仍须以完整非线性复核判定。\n\n')
    nominal = {(r['shape'], r['mach']): r for r in d2_rows if primary(r) and r['controller'] == 'C5a'}
    diagnostic_path = m2 / 'results_analysis/C5a_PF_Ma1p4_nonlinear_diagnostic.json'
    inherited = nominal.get(('PF_S_star', 1.4))
    if diagnostic_path.is_file() and inherited and inherited['failed_gates'] == ['nonlinear']:
        diagnostic = read_json(diagnostic_path)
        if (np.array_equal(diagnostic['weights'], inherited['weights'])
                and np.array_equal(diagnostic['filter_parameters'], inherited['filter_parameters'])):
            clipped = [r for r in diagnostic['gust'] if not r['no_saturation']]
            if clipped:
                trace = clipped[0]
                channel = int(np.argmax(trace['saturation_duration_s']))
                control = ('升降舵', '副翼', '方向舵')[channel]
                text += (f'固定变构外形在 $\\mathrm{{Ma}}=1.4$ 的 C5a 继承点仅由非线性门控失效。'
                         f'保持获选控制参数重放，{trace["gradient_m"]:g} m 梯度阵风使{control}速率达到 '
                         f'${trace["actuator_rate_peak_deg_s"][channel]:.3f}^\\circ/\\mathrm{{s}}$，'
                         f'限幅持续约 {1000*trace["saturation_duration_s"][channel]:.3f} ms。'
                         '该点的线性裕度、弹性返回与应力合格，执行机构速率约束成为外形继承的控制因素。'
                         '该诊断直接重放获选参数，额外整定候选为零；原始诊断见 '
                         '`../m2_pilot_and_inheritance/results_analysis/C5a_PF_Ma1p4_nonlinear_diagnostic.json`。\n\n')
    quality_path = m2 / 'results_analysis/C5a_PF_Ma12_quality_diagnostic.json'
    inherited = nominal.get(('PF_S_star', 12.))
    if quality_path.is_file() and inherited and inherited['failed_gates'] == ['r1_quality']:
        diagnostic = read_json(quality_path)
        quality = diagnostic['flight_quality']
        if (np.array_equal(diagnostic['weights'], inherited['weights'])
                and np.array_equal(diagnostic['filter_parameters'], inherited['filter_parameters'])
                and np.isclose(quality['J_Ck'], inherited['J_C'], rtol=1e-12, atol=1e-12)):
            text += (f'固定变构在 $\\mathrm{{Ma}}=12$ 的 C5a 工况另由滚转侧滑品质控制：'
                     f'侧滑峰值为 ${quality["roll_beta_peak_deg"]:.4f}^\\circ$，超过高马赫 R1 的 $1.2^\\circ$ 门限；'
                     f'俯仰与滚转响应时间分别为 {quality["pitch_t90_s"]:.2f} s 与 {quality["roll_t90_s"]:.2f} s。'
                     '该点闭环稳定、响应有界且未饱和，线性裕度、弹性返回和应力均合格。'
                     '双几何精核因此同时保留刚体飞行品质与 ASE 约束。固定参数重放记录见 '
                     '`../m2_pilot_and_inheritance/results_analysis/C5a_PF_Ma12_quality_diagnostic.json`。\n\n')
    thermal_examples = [r for r in d2_rows if r['controller'] == 'C5a' and r['zeta_s'] == 0
        and r['thermal_profile'] == 'r_E_robustness' and r['stable'] and not r['pass']
        and set(r['failed_gates']) == {'elastic_return_mimo'} and nominal[(r['shape'], r['mach'])]['pass']]
    if thermal_examples:
        boundary = max(thermal_examples, key=lambda r: r['L_peak_el_dB'])
        base = nominal[(boundary['shape'], boundary['mach'])]
        sensitivity = next(r for r in d2_rows if r['shape'] == boundary['shape'] and r['mach'] == boundary['mach']
            and r['controller'] == 'C5a' and r['zeta_s'] == .01 and r['thermal_profile'] == 'r_E_robustness')
        text += (f'一项清晰的热敏感对照是 `{boundary["shape"]}`、$\\mathrm{{Ma}}={boundary["mach"]:g}$：'
                 f'相同控制参数下，$E$ 从 {base["E_GPa"]:g} GPa 降至 {boundary["E_GPa"]:g} GPa，'
                 f'弹性 MIMO 返回峰值从 {base["L_peak_el_dB"]:.3f} dB 升至 {boundary["L_peak_el_dB"]:.3f} dB。'
                 f'此时闭环仍稳定，最小增益裕度 {boundary["gm_min_dB"]:.3f} dB、相位裕度 '
                 f'${boundary["pm_min_deg"]:.3f}^\\circ$ 均合格，独立许用应力下的应力比为 {boundary["stress_ratio"]:.4f}；'
                 '失败仅由弹性 MIMO 返回约束触发。'
                 f'同热层加入 1% 结构阻尼后，峰值为 {sensitivity["L_peak_el_dB"]:.3f} dB，'
                 f'全部约束{"通过" if sensitivity["pass"] else "仍未通过"}。'
                 '该对照将热软化引起的模态频移与阻尼敏感性分开，支持以零结构阻尼作为硬件筛选主口径。\n\n')
    text += ('## 物理硬件网格与预注册排序\n\n'
             '12 个候选由六类厚度分配及四个镜像闭合的真实机身框站位构成。'
             '裸质量上限为 31665.307232 kg，挂载非结构质量为 4000 kg。'
             '同一厚度方案的站位对照保持裸质量不变，主要改变质心、惯量与模态耦合；'
             '根部、外翼和尾部厚度分配则同时改变质量与局部承载刚度。下表采用原生对称模型的裸质量，'
             '与跨章设计交接中的解析质量分别保留。\n\n'
             '| 名次 | 算例 | 厚度方案 | 框站位/m | 裸质量/kg | 名义/5 | 鲁棒/5 | 1%阻尼/5 | $J_S^D$ | $J_C$ | $f_1$/Hz |\n'
             '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n')
    for place, row in enumerate(ranked, 1):
        text += (f'| {place} | `{row["candidate_id"]}` | `{row["structure"]}` | {row["x_w_m"]:.4f} | '
                 f'{row["bare_mass_kg"]:.3f} | {row["nominal_feasible_count"]} | {row["robustness_stable_feasible_count"]} | '
                 f'{row["sensitivity_feasible_count"]} | {number(row["J_S_D"])} | {number(row["J_C"])} | {row["f1_Hz"]:.4f} |\n')
    inherited = next(r for r in ranked if r['candidate_id'] == 'D3_01')
    for candidate in ('D3_05', 'D3_08', 'D3_10', 'D3_11'):
        alternative = next(r for r in ranked if r['candidate_id'] == candidate)
        dm = alternative['bare_mass_kg'] - inherited['bare_mass_kg']
        df = 100 * (alternative['f1_Hz'] / inherited['f1_Hz'] - 1)
        text += (f'\n同为 6.6136 m 前站位，`{candidate}`（`{alternative["structure"]}`）相对继承硬件的裸质量'
                 f'{"增加" if dm >= 0 else "减少"} {abs(dm):.3f} kg，名义最低一阶频率'
                 f'{"提高" if df >= 0 else "降低"} {abs(df):.2f}%；名义/热边界可行数为 '
                 f'{alternative["nominal_feasible_count"]}/5、{alternative["robustness_stable_feasible_count"]}/5，'
                 f'结构响应目标为 {number(alternative["J_S_D"])}，控制代价为 {number(alternative["J_C"])}。\n')
    text += ('\n排序依次最大化名义 C5a 零阻尼可行工况数、极端热扰动稳定且可行工况数、'
             '名义 1% 阻尼可行工况数，再最小化 $J_S^D$、$J_C$ 和裸质量。'
             '$f_1$ 为五马赫名义热层中的最低一阶频率。该分层规则先保证物理约束，再比较性能代价。\n\n'
             '![硬件与 ASE 性能进化图](Hardware_ASE_Evolution_Map.png)\n\n'
             '图中圆点为 Stage A 基准几何 sub4，颜色对应名义 C5a 可行马赫数；空心星号为 Stage B 双几何 sub7，'
             '箭头连接同一硬件的两阶段结果。Stage B 的响应与控制代价取每个马赫两种几何中的较差值再加权，'
             '气动效率取较低值，一阶频率取全部名义工况的最低值，质量坐标采用基准几何硬件值。\n\n')
    text += ('同厚度方案的站位对照可直接分离质量重分布效应。下表采用名义零阻尼 C5a 的五马赫聚合量，'
             '频率取名义热层最小一阶频率；各马赫的阻尼、裕度、应力与约束失败原因见 '
             '`StageA_all_controller_conditions.csv`。\n\n'
             '| 厚度方案 | 站位对照/m | $\\Delta f_1$/Hz | 可行数变化 | $\\Delta J_S^D$ | $\\Delta J_C$ |\n'
             '|---|---|---:|---|---:|---:|\n')
    for structure in dict.fromkeys(r['structure'] for r in ranked):
        group = sorted((r for r in ranked if r['structure'] == structure), key=lambda r: r['x_w_m'])
        for a, b in zip(group, group[1:]):
            difference = lambda key: b[key] - a[key] if finite(a.get(key)) and finite(b.get(key)) else None
            text += (f'| `{structure}` | ${a["x_w_m"]:.4f}\\to{b["x_w_m"]:.4f}$ | '
                     f'{number(difference("f1_Hz"))} | ${a["nominal_feasible_count"]}\\to'
                     f'{b["nominal_feasible_count"]}$ | {number(difference("J_S_D"))} | {number(difference("J_C"))} |\n')
    station_pair = [next(r for r in stage_a_table if r['candidate_id'] == key) for key in ('D3_01', 'D3_02')]
    if all('cg_total_basic_m' in r and 'I_total_frd_kg_m2' in r for r in station_pair):
        a, b = station_pair
        text += (f'\nS0_v2 从前两站位的对照进一步显示，裸质量保持 {a["bare_mass_kg"]:.3f} kg，'
                 f'总质心纵向移动 {b["cg_total_basic_m"][0]-a["cg_total_basic_m"][0]:.4f} m，'
                 f'俯仰惯量从 {a["I_total_frd_kg_m2"][1][1]:.1f} 降至 {b["I_total_frd_kg_m2"][1][1]:.1f} 千克平方米，'
                 f'而最低一阶频率仅变化 {b["f1_Hz"]-a["f1_Hz"]:.5f} Hz。'
                 '该对照将站位带来的质心、惯量与控制重整定作用，同厚度刚度分配变化分开；'
                 '热边界可行数差异需结合这些通道共同解释。\n\n')
    failures = Counter(g for r in stage_a['rows'] if r['controller'] == 'C5a' and primary(r)
                       for g in r.get('failed_gates', []))
    text += '\nStage A 名义 C5a 的主要约束触发次数为 ' + '、'.join(
        f'`{gate}`：{count}' for gate, count in failures.most_common(8)) + '。'
    text += ('这些次数按工况计数，同一工况可同时触发多项约束；质量、频率与性能的关系需结合具体约束判断，'
             '单独提高一阶频率不能替代全模态阻尼、返回差裕度及飞行品质检查。\n\n')
    tracking = [r for r in stage_a['rows'] if r['controller'] == 'C5a' and primary(r)
                and r['stable'] and 'modal_tracking' in r.get('failed_gates', [])]
    if tracking:
        text += (f'其中 {len(tracking)} 个名义 C5a 工况闭环稳定，但未满足模态 MAC 身份匹配门控。'
                 '这些点按匹配未确认保留为未通过，排序遵守相同严格规则；其状态与正实部引起的物理失稳分开记录。\n\n')
    text += (f'D3_08 在阶次 {d308["order"]} 下通过了严格训练极点与留出/盲测验收，训练 MSP 最大增长率相对差异为 '
             f'{100*d308["pole_preservation"]["maximum_training_msp_growth_relative"]:.4f}%，最小 MAC 为 '
             f'{d308["pole_preservation"]["minimum_training_mac"]:.6f}；阶次扩展保留了原 RMS、逐点、MAC 与极点增长率门限。\n\n'
             '## 双几何精核与阶跃附录\n\n'
             'Top-2 同时在基准与固定变构几何上完成 sub7 复核；每套硬件使用自身模态和应力恢复。'
             '若入围硬件为 D3_01，则复用经核验的 D2 同硬件数据包。'
             '阶跃附录采用低马赫 10 s、高马赫 15 s 的理想单阶跃，重放脉冲整定得到的参数，'
             '用于识别指令形状敏感性；C5b 获得独立但同样为 64 候选的整定机会。\n\n'
             '| 算例 | 几何 | 控制器 | 指令 | 名义可行数 | $J_S^D$ | $J_C$ | 最小 GM/dB | 最小 PM/deg |\n'
             '|---|---|---|---|---:|---:|---:|---:|---:|\n')
    for row in (r for r in b_summary if primary(r)):
        text += (f'| `{row["candidate_id"]}` | `{row["shape"]}` | {row["controller"]} | {row["command_shape"]} | '
                 f'{row["feasible_mach_count"]}/5 | {number(row["J_S_D"])} | {number(row["J_C"])} | '
                 f'{number(row["gm_min_dB"],2)} | {number(row["pm_min_deg"],2)} |\n')
    text += ('\n控制器与指令的逐工况对照保存于 `StageB_pulse_step_C5a_C5b.csv`。'
             '热扰动仅通过 $\\sqrt{E/E_0}$ 频率缩放和 $E/E_0$ WRBM 缩放传递，'
             '许用应力始终采用名义热层独立给定值；热边界与阻尼敏感性由相同参数的重放记录直接比较。\n\n'
             '## Route-A 约束反馈与硬件锁定\n\n')
    if adopted:
        text += (f'同一基准几何下，相对继承硬件得到 $\\Delta m_{{\\mathrm{{ASE}}}}={feedback["delta_m_ASE"]:.3f}\\ \\mathrm{{kg}}$、'
                 f'$\\Delta K_{{A,\\mathrm{{ASE}}}}={feedback["delta_K_A_ASE"]:.6f}$。'
                 '这两项量分别表征满足 ASE 约束后的硬件质量修正和配平气动效率修正。\n\n')
        brackets = feedback['critical_frequency_station_brackets']
        if brackets:
            tight = min(brackets, key=lambda r: abs(r['feasible_station_m'] - r['failed_station_m']))
            text += (f'同厚度方案 `{tight["structure"]}` 的最近可行/失效框站位为 '
                     f'{tight["feasible_station_m"]:.4f} m 与 {tight["failed_station_m"]:.4f} m，'
                     f'相应一阶频率括定为 {tight["frequency_bracket_Hz"][0]:.4f}–{tight["frequency_bracket_Hz"][1]:.4f} Hz。'
                     '该括定保留离散框站位含义。\n\n')
        else:
            text += '现有离散点未形成同厚度方案的可行/失效频率—站位括定，硬件锁定采用已验证离散点。\n\n'
        text += f'建议将 `{selected["candidate_id"]}` 的厚度与挂载站位作为 D3 锁定输入，具体参数、双几何指标和 Route-A 反馈见 `d3_hardware_lock.json`。\n'
    else:
        text += ('当前有限硬件网格与固定 64 候选整定预算下，尚未得到名义全五马赫双几何合格硬件，硬件锁定文件保留未锁定状态及两项精核结果。'
                 '$\\Delta m_{\\mathrm{ASE}}$ 与 $\\Delta K_{A,\\mathrm{ASE}}$ 保持未定义，'
                 '候选硬件相对继承基准的设计质量差另外保留于 `finalist_design_differences`。'
                 f'已考察名义最低一阶频率 $f_1\\in[{feedback["screened_frequency_range_Hz"][0]:.4f},'
                 f'{feedback["screened_frequency_range_Hz"][1]:.4f}]\\ \\mathrm{{Hz}}$、站位 '
                 f'$x_w\\in[{feedback["screened_station_range_m"][0]:.4f},{feedback["screened_station_range_m"][1]:.4f}]\\ \\mathrm{{m}}$，'
                 '当前双几何可行端点不足以括定可锁定解的临界边界。'
                 '逐工况裕度与剩余约束见 `RouteA_nominal_constraint_feedback.csv`，用于 Route-A 约束修正。\n\n'
                 '| 未锁定入围硬件 | 设计裸质量差/kg | 同基准几何 $\\Delta K_A$ | 双几何名义可行数 |\n'
                 '|---|---:|---:|---:|\n')
        for difference in feedback['finalist_design_differences']:
            text += (f'| `{difference["candidate_id"]}` | {difference["delta_bare_mass_vs_D3_01_kg"]:.3f} | '
                     f'{difference["delta_K_A_M00_vs_D3_01"]:.6f} | {difference["nominal_feasible_count"]}/5 |\n')
    (out / 'Hardware_ASE_Evolution_report.md').write_text(text, encoding='utf-8')
    descriptions = {
        'Hardware_ASE_Evolution_Map.png': '300 DPI 硬件—ASE 进化图，质量 kg、站位 m、频率 Hz；PDF 为矢量版。',
        'Hardware_ASE_Evolution_Map.pdf': '可用于排版的进化图 PDF，与 PNG 使用相同数据。',
        'D2_Pulse_Inheritance_Comparison.png / .pdf': 'D2 三策略六控制器在名义/极端热层的零结构阻尼可行马赫数，PNG为300 DPI。',
        'Hardware_ASE_Evolution_report.md': 'D1–D3 中文综合报告与 Route-A 约束反馈。',
        'D2_seven_shapes_six_controllers.csv': '七外形、六控制器、双热层与双阻尼逐工况指标；失稳响应保留为空值。',
        'D1_RFA_PK_validation.csv': 'D1/D2 15 组 sub7 模型的 RFA 盲测、训练 MSP 与原生/解析 PK 验证指标；误差为相对值，阻尼误差为绝对值。',
        'D2_strategy_controller_summary.csv': 'M00/P_F/P_M 五马赫加权汇总；可行数和裕度按对应组统计。',
        'StageA_twelve_hardware_ranking.csv': '12 硬件预注册排序、厚度分配、质量 kg、站位 m 与频率 Hz。',
        'StageA_all_controller_conditions.csv': 'Stage A 三控制器逐工况完整指标、热层、阻尼与约束失败原因。',
        'StageA_hardware_controller_summary.csv': 'Stage A 十二硬件各控制器、热层与阻尼的五马赫加权指标及可行数。',
        'StageB_pulse_step_C5a_C5b.csv': 'Stage B 双几何 C5a/C5b 的 pulse/step、热层和阻尼逐工况结果。',
        'StageB_all_controller_conditions.csv': 'Stage B C4/C4p/C5a/C5b 的全部逐工况记录与核心性能诊断。',
        'StageB_geometry_controller_summary.csv': 'Stage B 按硬件、几何、控制器、指令与热层汇总。',
        'RouteA_nominal_constraint_feedback.csv': 'Stage B 名义零阻尼 C5a/pulse 的逐工况约束裕度，正值为剩余裕度，负值为超限；Ma12滚转响应时间门限4.5s。',
        'd3_hardware_lock.json': '硬件锁定状态、实际入围解与 Route-A 反馈；未全域可行时保留未锁定状态。',
        'analysis_summary.json': 'D1–D3 当前验收状态、官方网格指标、排序与锁定摘要。',
    }
    (out / '文件说明.txt').write_text('\n'.join(f'{name}：{meaning}' for name, meaning in descriptions.items()) + '\n', encoding='utf-8')
    for folder, label in [(m2 / 'results_analysis', 'D1/D2 七外形 15 工况'),
                          (m3 / 'stage_a/results_analysis', 'Stage A 十二硬件 60 工况'),
                          (m3 / 'stage_b/results_analysis', 'Stage B Top-2 双几何 20 工况')]:
        (folder / '文件说明.txt').write_text(
            f'{label}。\nmanifest.json：原生任务与波次；evaluator_input.json：已通过原生验收的 MATLAB 输入。\n'
            'analysis_summary.json：当前原生/拟合/PK 状态；remote_status.json：最后一次远端回收状态。\n'
            'eval.json：正式全量评价、逐行物理指标与完整性标记；eval_case_*.mat：按工况保存的可恢复检查点，输入或协议变化即失效。\n'
            'eval_worker_*.json：本地分工计算记录，仅正式 eval.json 用于排名与报告。\n'
            'qF_over_qnom 保存闭环弹性临界速压比下界；取值4表示扫描至四倍名义速压弹性根仍稳定的右删失结果。\n'
            '*_diagnostic.m / .json / .log（若存在）：固定获选参数或继承增益的专项重放脚本、必要诊断与日志，额外整定候选为零。\n'
            'ranking.json（若存在）：预注册硬件排序；mesh_validation.json（若存在）：官方网格门控与粗筛保真度诊断。\n'
            '*.log：本轮后处理、MATLAB 与轻量补算运行日志。\n', encoding='utf-8')
    return summary
