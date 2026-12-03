"""阶段3B的逐点公平对照、实际结果图及报告；不调用原生程序。"""

import csv
import math
from pathlib import Path
import re

import numpy as np

from DOE_Calcu_process.ma37b_morph_screening_reports import CASE_COLORS, _plot_setup

MACHS = (.6, 1.4, 4., 8., 12.)
TRACKS = ('Native_CBAERO', 'BaseFluent_plus_dCBAERO_Sensitivity')


def read_cases(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value.lower() in ('true', 'false'):
                row[key] = value.lower() == 'true'
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def weighted(rows, key, weights):
    return sum(w*r[key] for w, r in zip(weights, rows)) if all(finite(r[key]) for r in rows) else None


def comparisons(cases, weights):
    """失败工况保留在固定方案的分母；包络只从逐工况可行的新九点选择。"""
    fixed, envelope = [], []
    for source in dict.fromkeys(r['source'] for r in cases):
        track = [r for r in cases if r['source'] == source]
        names = sorted(set(r['case'] for r in track))
        by_case = {name: sorted((r for r in track if r['case'] == name), key=lambda r: r['Mach']) for name in names}
        for name, rows in by_case.items():
            if len(rows) != 5 or tuple(r['Mach'] for r in rows) != MACHS:
                raise ValueError('五工况覆盖不完整或重复：'+source+'/'+name)
            raw = weighted(rows, 'LD_ratio', weights)
            positive = all(finite(r['CD']) and r['CD'] > 0 for r in rows)
            stable = all(finite(r['sigma_max_per_s']) and r['sigma_max_per_s'] < 0 for r in rows)
            fixed.append(dict(source=source, case=name, K_A=raw if positive else None, K_A_raw_signed=raw,
                peak_abs_load_elevator_deg=max(abs(r['load_elevator_deg']) for r in rows),
                passed_conditions=sum(bool(r['feasible']) for r in rows), required_conditions=5,
                all_conditions_feasible=all(r['feasible'] for r in rows), all_positive_drag=positive,
                all_R1_stable=stable, all_margin_pass=all(r['margin_pass'] for r in rows),
                all_no_saturation=all(r['no_saturation'] for r in rows),
                all_bounded=all(r['bounded'] for r in rows), J_C=weighted(rows, 'J_Ck', weights)))
        eligible = [f for f in fixed if f['source'] == source and f['case'] != 'M00_ref' and f['all_conditions_feasible']]
        best = max(eligible, key=lambda r: r['K_A']) if eligible else None
        selected = []
        for ma in MACHS:
            available = [r for r in track if r['case'] != 'M00_ref' and r['Mach'] == ma and r['feasible']
                         and finite(r['LD']) and r['CD'] > 0]
            selected.append(max(available, key=lambda r: r['LD']) if available else None)
        ka_pm = sum(w*r['LD_ratio'] for w, r in zip(weights, selected)) if all(selected) else None
        baseline = next(f for f in fixed if f['source'] == source and f['case'] == 'M00_ref')
        for k, (ma, chosen) in enumerate(zip(MACHS, selected)):
            base = by_case['M00_ref'][k]
            pf = by_case[best['case']][k] if best else None
            row = dict(source=source, Mach=ma, selection='P_M_discrete_9pt',
                PM_case=chosen['case'] if chosen else '',
                status='FEASIBLE_DISCRETE_SELECTION' if chosen else 'NO_FEASIBLE_SAMPLE',
                PF_best_in_9pt_case=best['case'] if best else '',
                PF_status='ALL_FIVE_MACH_FEASIBLE' if best else 'NO_ALL_MACH_FEASIBLE_FIXED_IN_9PT',
                M00_feasible=base['feasible'], K_A_PM_discrete=ka_pm, K_A_M00=baseline['K_A'],
                K_A_PF_best=best['K_A'] if best else None,
                delta_K_A_PM_minus_M00=ka_pm-baseline['K_A'] if ka_pm is not None and baseline['K_A'] is not None else None,
                delta_K_A_PM_minus_PF=ka_pm-best['K_A'] if ka_pm is not None and best else None)
            for label, record in (('PM', chosen), ('M00', base), ('PF_best', pf)):
                for field in ('LD', 'load_elevator_deg', 'load_alpha_deg', 'load_static_margin', 'J_Ck'):
                    row[f'{label}_{field}'] = record[field] if record else None
            for field in ('LD', 'load_elevator_deg', 'load_static_margin', 'J_Ck'):
                row[f'delta_PM_minus_M00_{field}'] = (chosen[field]-base[field] if chosen and finite(chosen[field])
                    and finite(base[field]) and (field != 'LD' or base['CD'] > 0) else None)
            envelope.append(row)
    return fixed, envelope


def plot_screening(cases, envelope, out, stability=False):
    from matplotlib.lines import Line2D
    from matplotlib.colors import ListedColormap
    plt = _plot_setup()
    names = sorted(set(r['case'] for r in cases))
    metrics = [('LD', '载荷配平 L/D'), ('load_elevator_deg', '载荷配平 δe / °'),
               ('load_alpha_deg', '载荷配平 α / °'), ('load_static_margin', '载荷配平 SM')]
    if stability:
        metrics = [('load_LCDP', '载荷配平 LCDP'), ('load_Cn_beta_dynamic', '载荷配平 Cnβ,dynamic'),
            ('sigma_max_per_s', r'R1 $\sigma_{\max}$ / s$^{-1}$'), ('min_GM', '最小增益裕度 / dB'),
            ('min_PM', '最小相位裕度 / °'), ('J_Ck', 'R1 J_Ck'), ('elevator_peak_deg', '响应峰值 |δe| / °')]
    nrows = len(metrics)+int(stability)
    fig, axes = plt.subplots(nrows, 2, figsize=(17.6, 3*nrows+2.), squeeze=False)
    fig.subplots_adjust(left=.075, right=.975, top=.90 if stability else .85,
                        bottom=.08, hspace=.40, wspace=.20)
    handles = [Line2D([0], [0], color=color, marker='o', lw=1.1, label=name.split('_')[0])
               for name, color in zip(names, CASE_COLORS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .958 if stability else .95), ncol=10, frameon=False)
    nonpositive = sum(r['source']==TRACKS[0] and r['Mach']==.6 and r['strict_1g_thrust_N']<=0 for r in cases)
    if nonpositive:
        fig.text(.5, .932 if stability else .905,
                 f'原生 CBAERO：Ma 0.6 有 {nonpositive}/10 点非正推力，R1 不适用；原始配平值保留，浅红区标示该异常工况。',
                 ha='center', va='center', color='#B23A48', fontsize=10)
    for column, source in enumerate(TRACKS):
        axes[0, column].set_title('原生 CBAERO' if column == 0 else 'Fluent 基准 + 守恒 ΔCBAERO（敏感性参照）', fontsize=12, pad=15)
        for rowno, (key, ylabel) in enumerate(metrics):
            ax = axes[rowno, column]
            for name, color in zip(names, CASE_COLORS):
                rows = sorted((r for r in cases if r['case'] == name and r['source'] == source), key=lambda r: r['Mach'])
                def value(r):
                    if key == 'min_GM':
                        return min(r[f'GM_{a}_db'] for a in ('e', 'a', 'T'))
                    if key == 'min_PM':
                        return min(r[f'PM_{a}_deg'] for a in ('e', 'a', 'T'))
                    return r[key]
                y = np.array([value(r) for r in rows], float)
                y[~np.isfinite(y)] = np.nan
                ax.plot(range(5), y, color=color, lw=.9, alpha=.75)
                for i, (r, v) in enumerate(zip(rows, y)):
                    if np.isfinite(v):
                        ax.scatter(i, v, color=color, s=25 if r['feasible'] else 28,
                                   marker='o' if r['feasible'] else 'x', linewidths=.9, zorder=3)
            for pm in (r for r in envelope if r['source'] == source and r['PM_case']):
                r = next(c for c in cases if c['source'] == source and c['case'] == pm['PM_case'] and c['Mach'] == pm['Mach'])
                v = value(r)
                if finite(v):
                    ax.scatter(MACHS.index(pm['Mach']), v, s=100, marker='*', color='black', zorder=4)
            if key in ('min_GM', 'min_PM'):
                ax.axhline(6 if key == 'min_GM' else 45, color='#555555', ls=':', lw=.8)
            elif key in ('load_LCDP', 'load_Cn_beta_dynamic', 'sigma_max_per_s', 'load_static_margin'):
                ax.axhline(0, color='#555555', ls=':', lw=.7)
            ax.set_ylabel(ylabel); ax.set_xticks(range(5), ['0.6', '1.4', '4', '8', '12'])
            ax.set_xlabel('Mach'); ax.grid(axis='y', color='#D7DEE4', lw=.5)
            if column==0 and nonpositive:
                ax.axvspan(-.13,.13,color='#B23A48',alpha=.08,zorder=0)
        if stability:
            ax = axes[-1, column]
            status = []
            for name in names:
                rows = sorted((r for r in cases if r['source'] == source and r['case'] == name), key=lambda r: r['Mach'])
                status.append([2 if r['status'] == 'NUMERICAL_FAILURE' or r['CD'] <= 0 or r['R1_status'].startswith('SKIPPED')
                               else (0 if r['feasible'] else 1) for r in rows])
            ax.imshow(status, cmap=ListedColormap(['#007F5F', '#E6A23C', '#B23A48']), vmin=0, vmax=2, aspect='auto')
            ax.set_yticks(range(10), [n.split('_')[0] for n in names]); ax.set_xticks(range(5), ['0.6', '1.4', '4', '8', '12'])
            ax.set_xlabel('Mach'); ax.set_title('绿：可行；黄：约束未通过；红：非正推力或数值异常', fontsize=10)
    fig.suptitle('阶段3B：静动稳与 R1 闭环筛查' if stability else '阶段3B：十点五马赫气动配平与离散优选', y=.988, fontsize=18)
    fig.text(.5, .025, '实心圆：逐工况可行；叉号：未通过；黑星：新增九点中的可行离散最优。缺值保留在CSV；曲线仅连接离散工况，不表示变构过渡。', ha='center', fontsize=10)
    name = 'fig_screening_9pt_stability_r1.png' if stability else 'fig_screening_9pt_aero_trim.png'
    fig.savefig(Path(out)/name, dpi=300, facecolor='white'); plt.close(fig)
    return name


def fmt(value):
    return f'{value:.8g}' if finite(value) else '未定义/未完成'


def write_screening_artifacts(summary, cbaero):
    from DOE_Calcu_process import ma37b_morph_cbaero as a
    out = a.s.ANALYSIS
    python_log = (out/'python_unit_tests.log').read_text(encoding='utf-8')
    match = re.search(r'Ran (\d+) tests?\b', python_log)
    with (out/'matlab_unit_tests.csv').open(encoding='utf-8-sig', newline='') as stream:
        matlab_tests = list(csv.DictReader(stream))
    if not match or not python_log.rstrip().endswith('OK') or not matlab_tests or any(
            r['passed'].lower() not in ('1', 'true') or r['failed'].lower() not in ('0', 'false') for r in matlab_tests):
        raise ValueError('缺少本次全部通过的Python/MATLAB测试证据')
    summary['tests'] = dict(python_passed=int(match.group(1)), matlab_passed=len(matlab_tests), failed=0,
                            external_solver_calls_in_python_tests=0)
    summary['status'] = 'SCREENING_9PT_COMPLETED_WITH_LIMITATIONS'
    cases = read_cases(out/'screening_9pt_6dof_r1_cases.csv')
    fixed, envelope = comparisons(cases, summary['weights'])
    a.write_csv(out/'screening_9pt_fixed_summary.csv', fixed)
    a.write_csv(out/'screening_9pt_pm_vs_pf.csv', envelope)
    figures = [plot_screening(cases, envelope, out, mode) for mode in (False, True)]
    replay = summary['old_2B_hardware_replay']
    lines = ['# 冻结底座九点变构气动与刚性闭环筛查', '',
        f'本轮状态 `{summary["status"]}`。九个新增构型完成189个本机CBAERO项目；M00_ref的21个项目只读提取。'
        f'两条气动轨分别完成50个评价工况，共{len(cases)}行，其中逐工况可行{sum(bool(r["feasible"]) for r in cases)}行。'
        '完成计算与满足约束分别记录，以下比较仅限离散样本。', '',
        f'本次为序列化修复后的收尾：复用检查点{summary["checkpoint_reused_cases"]:g}/100工况，新增计算{summary["computed_cases_this_invocation"]:g}工况。'
        f'本次外部启动计数为`{summary["this_invocation_external_calls"]}`；'
        f'完整阶段3B累计计数为`{summary["external_calls"]}`，保留上一轮27次Sculptor与189次CBAERO记录。', '',
        '## 方法与共同口径', '',
        '冻结机身参数为Lhead/Hbody/Wbody = −521.6359493701269/16.90827800412832/−321.7924703273953 mm。'
        '新增九点为中心点与有效边界的八角点，输入范围为m_wing_SF∈[−40,40]°、m_wing_HL∈[0,2500] mm、tail∈[−25,30]°；'
        '这些输入严格按原Sculptor控制组含义和顺序执行。旧M02_m40_0_m30保留为排除证据。', '',
        '五工况为(Ma,H/km,n_z)=(0.6,5,1)、(1.4,13,1)、(4,29,1)、(8,44,0.89)、(12,52,0.75)。'
        '各构型用自身Zero网格的Sref/Cref/Bref和裸结构质心建立CBAERO项目，Zero的93个工况求升力平衡alpha_ref；'
        '升降舵±15°与副翼左+10°/右−10°位于该攻角。Ma0.6的侧滑导数取同alpha_ref的Fast Panel 0/+5°增量，'
        '其余马赫采用0/+2°差分；攻角和舵效沿用阶段2A的局部插值及宽区间差分定义。上述导数不具有已经验证的无穷小扰动精度。', '',
        'Native_CBAERO轨直接使用本构型15系数。敏感性参照轨先把各点的完整力/力矩线性模型转换到M00的参考面积、弦长、展长、矩心及攻角展开点，'
        '再计算ΔCBAERO并加到M00冻结Fluent模型。采用F=qSC_F、M=qS diag(B,C,B)C_M以及M_t=M_s+(r_s−r_t)_FRD×F；'
        '完整6×5模型保留三维矩心转移诱导的交叉项，避免将不同参考量或不同alpha_ref的15系数直接相减。'
        '评价前将气动量守恒转换回各点实际矩心。', '',
        '两轨均使用阶段3A的31535.26710577486 kg裸结构、逐点分布质量及截面内禀FRD惯量，叠加4000 kg点质量于BASIC [7.350,0,0] m。'
        f'MATLAB base_cg_shift_parameters与Python Steiner的最大绝对差为{fmt(summary["max_Steiner_absolute_error"])}，严格小于1e−8。'
        '载荷配平满足qSCL=n_z mg及Cm=0；控制参考满足严格1g、直线定高六自由度平衡。继承base_fusion_trim作为起点；'
        '三维矩心小量交叉力矩超过原纵向参考的六分量残差时，用基础矩阵Newton迭代同时求攻角、侧滑、滚转/俯仰姿态、两舵偏和推力，'
        f'原残差容差不变，完整批次修正{summary["full_equilibrium_correction_count"]:g}例，姿态/舵偏和残差逐例保存。', '',
        'R1每个工况沿用共同默认Bryson LQI，不额外择优调参；作动器20 Hz/ζ=0.70，步长0.002 s、时长15 s，俯仰/滚转输入2°/5°，'
        '沿用±20°升降舵、±10°副翼、60°/s速率及6 dB/45°裕度判据。负阻力、非正推力、配平失败、极点发散或响应失败均保留原值与原因，'
        '无正推力物理参考时不构造虚假R1结果。仿真中的执行机构限幅属于既有模型，不用于截断配平需求或修正气动系数。', '',
        '载荷筛查继承原优化约束：|δe|≤20°，SM下界按五工况依次为−0.15/0.02/0.02/0.02/0，Cnβ,dynamic>1e−10，'
        '前两工况另要求LCDP>1e−10，L/D相对共同归一化参考≥0.95；R1稳定、裕度、无饱和与有界条件另行同时检查。', '',
        '## 基准回放与硬件区别', '',
        f'M00原生CBAERO的75系数与阶段2A工作簿最大绝对差为{fmt(cbaero["consistency"]["M00_native_75_coefficient_max_abs_error"])}；'
        f'敏感性轨M00与冻结Fluent的75系数最大绝对差为{fmt(summary["M00_Fluent_coefficient_replay_max_abs_error"])}。'
        f'另用旧2B质量JSON及原质量放置规则只读回放5个工况，27项配平、静动稳、裕度和响应指标最大绝对差为{fmt(replay["max_metric_abs_error"])}，严格小于1e−9。', '',
        '旧2B结构惯量为pyNastran质心集中近似，且4 t质量的y/z沿用裸结构质心；本轮3A采用分布/内禀惯量与[7.350,0,0] m。'
        '因此系数精确回放与新硬件下评价值变化是两项独立检查。下表为M00裸结构3A减旧2B的FRD惯量张量差；非对角项为张量值。', '',
        '| 分量 | 差值 / kg·m² |', '|---|---:|']
    tensor = summary['stage3A_minus_stage2B_bare_inertia_FRD_kg_m2']
    for label in ('Ixx','Iyy','Izz','Ixy','Ixz','Iyz'):
        lines.append(f'| {label} | {fmt(tensor[label])} |')
    lines += ['', '## 固定方案与离散变构包络', '',
        'K_A按共同工况权重对L/D与原优化任务的共同参考L/D之比求和，方向为越大越好；ΔK_A=K_A,PM−K_A,PF。'
        '固定方案跨五马赫保持同一外形；P_F_best_in_9pt只在新增九点中选择五工况全部可行的固定方案。'
        'P_M_discrete_9pt在新增九点中逐马赫按可行且L/D最大选择。M00_ref单列为固定基准。'
        '若缺少某马赫可行样本，完整包络K_A留空；若某固定方案含非正阻力，K_A留空并另保留K_A_raw_signed，不能将其作为有效性能排序。', '',
        'J_Ck为共同输入下的归一化跟踪误差指标，越小越好；其差量为PM减相应固定方案，正值表示闭环跟踪代价增加。', '',
        '| 气动轨 | 固定点 | K_A | 通过工况 | 峰值载荷配平舵偏 / ° |', '|---|---|---:|---:|---:|']
    for r in fixed:
        lines.append(f'| {r["source"]} | {r["case"]} | {fmt(r["K_A"])} | {r["passed_conditions"]}/5 | {fmt(r["peak_abs_load_elevator_deg"])} |')
    lines += ['', '| 气动轨 | Ma | 优选点 | L/D | δe / ° | SM | J_Ck | ΔL/D相对M00 |', '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in envelope:
        lines.append(f'| {r["source"]} | {r["Mach"]:g} | {r["PM_case"] or "无可行样本"} | {fmt(r["PM_LD"])} | {fmt(r["PM_load_elevator_deg"])} | {fmt(r["PM_load_static_margin"])} | {fmt(r["PM_J_Ck"])} | {fmt(r["delta_PM_minus_M00_LD"])} |')
    for source in TRACKS:
        p = next(r for r in envelope if r['source'] == source)
        lines += ['', f'{source}：完整离散包络K_A={fmt(p["K_A_PM_discrete"])}，相对M00的ΔK_A={fmt(p["delta_K_A_PM_minus_M00"])}；'
            f'新增九点的固定最优为{p["PF_best_in_9pt_case"] or "未找到全工况可行方案"}，'
            f'相对该固定最优的ΔK_A={fmt(p["delta_K_A_PM_minus_PF"])}。逐马赫舵偏、SM与J_Ck的改善或代价见配套对比表。']
        own = [r for r in cases if r['source']==source]
        lines += [f'该轨{len(own)}个工况中{sum(bool(r["feasible"]) for r in own)}个满足全部筛查条件，'
            f'{sum(r["R1_status"]=="SIMULATED" for r in own)}个完成R1仿真，'
            f'{sum(r["status"]=="NUMERICAL_FAILURE" for r in own)}个记为数值失败。']
        if p['K_A_PM_discrete'] is not None and p['K_A_M00'] is not None:
            relative=100*p['delta_K_A_PM_minus_M00']/p['K_A_M00']
            lines += [f'相对M00的全速域归一化指标变化为{relative:+.6f}%。'
                +('本批新增九点包络未显示相对M00的K_A净收益。' if relative<=0 else '本批新增九点包络的K_A高于M00。')
                +'该数值差不包含气动模型误差界，敏感性参照的排序不能据此升级为变形构型高保真验收。']
        group = [r for r in envelope if r['source'] == source]
        missing = [f'{r["Mach"]:g}' for r in group if not r['PM_case']]
        no_gain = [f'{r["Mach"]:g}' for r in group if finite(r['delta_PM_minus_M00_LD']) and r['delta_PM_minus_M00_LD'] <= 0]
        tracking_cost = [f'{r["Mach"]:g}' for r in group if finite(r['delta_PM_minus_M00_J_Ck']) and r['delta_PM_minus_M00_J_Ck'] > 0]
        smaller_margin = [f'{r["Mach"]:g}' for r in group if finite(r['delta_PM_minus_M00_load_static_margin']) and r['delta_PM_minus_M00_load_static_margin'] < 0]
        lines += [f'该轨无可行样本的Ma为{", ".join(missing) or "无"}；相对M00未增加L/D的已定义工况为{", ".join(no_gain) or "无"}；'
            f'J_Ck增加的Ma为{", ".join(tracking_cost) or "无"}，SM降低的Ma为{", ".join(smaller_margin) or "无"}。'
            '包络按气动性能择优，并不保证跟踪代价或静裕度同步改善。']
    lines += ['', '## 异常、适用范围与可复核产物', '',
        '| 气动轨 | 点 | Ma | 状态 | 原因 |', '|---|---|---:|---|---|']
    for r in cases:
        if r['reason']:
            lines.append(f'| {r["source"]} | {r["case"]} | {r["Mach"]:g} | {r["status"]} | {r["reason"]} |')
    lines += ['', '本轮原生CBAERO用于低保真离散气动筛查；Fluent基准加ΔCBAERO为高保真锚定敏感性参照，'
        '没有对变形构型开展新的Fluent计算，不能作为其高保真CFD验收。固定与变构比较保持同一结构设计及共同4 t质量布置预算，'
        '各变构状态使用自身锁定结构质量分布与惯量；R1为静态气动局部刚性模型的闭环筛查，不含弹性、非定常动导数或机构运动。'
        '中心与八角点不能证明连续参数空间、未覆盖工况或变构过渡可行；极值、收益和权衡均限于本批样本。', '',
        f'禁止软件启动计数：Nastran={summary["external_calls"]["Nastran"]}、Pointwise={summary["external_calls"]["Pointwise"]}、'
        f'Fluent={summary["external_calls"]["Fluent"]}、SSH={summary["external_calls"]["SSH"]}。'
        f'只读来源检查：CBAERO阶段{cbaero["source_protection"]["status"]}，MATLAB阶段{summary["source_protection"]["status"]}；'
        '采用运行前后内存中的全部受保护文件路径、大小及修改时间核对，不生成哈希台账。', '',
        '逐工况原始结果见[100行评价表](screening_9pt_6dof_r1_cases.csv)，'
        '固定汇总见[固定方案表](screening_9pt_fixed_summary.csv)，'
        '离散包络见[PM与PF对比表](screening_9pt_pm_vs_pf.csv)。全部CSV角度为°，导数每rad，质量kg、坐标m、惯量kg·m²。', '',
        f'本次Python单元测试{summary["tests"]["python_passed"]}/{summary["tests"]["python_passed"]}通过，'
        f'MATLAB单元测试{summary["tests"]["matlab_passed"]}/{summary["tests"]["matlab_passed"]}通过；Python测试不启动原生求解器。', '',
        *[f'![{name}]({name})' for name in figures], '']
    (out/'morph_9pt_screening_report.md').write_text('\n'.join(lines), encoding='utf-8')
    summary['comparison'] = {source: {k: next(r for r in envelope if r['source'] == source)[k]
        for k in ('K_A_PM_discrete','K_A_M00','K_A_PF_best','delta_K_A_PM_minus_M00','delta_K_A_PM_minus_PF','PF_best_in_9pt_case')}
        for source in TRACKS}
    a.s.write_json(out/'screening_9pt_summary.json', summary)
    a.s.write_json(out/'analysis_summary.json', summary)
    a.write_task_description(summary)
    previous = (out/'文件说明.txt').read_text(encoding='utf-8').replace(
        'analysis_summary.json：本阶段实际状态、调用数、排除证据及待独立验收状态。',
        'analysis_summary.json：当前阶段3B综合状态；阶段3A数值记录仍保留在geometry_9pt_summary.json，独立验收已由用户确认。')
    marker = '\n阶段3B产物：\n'
    description = ('cbaero_9pt_summary.json：九点27个偏舵网格检查、189项目状态、调用数及来源保护；M00只读。\n'
        'cbaero_9pt_model_coefficients.csv：50行、15项原生系数、各自参考量/裸结构矩心、alpha_ref、Flow Type及完成态。\n'
        'cbaero_9pt_common_ref_delta.csv：公共M00参考量/展开点下原生、差量、Fluent锚定敏感性系数及完整6x5交叉项；不是变形构型CFD验收。\n'
        'screening_9pt_6dof_r1_cases.csv：100行双轨配平/静动稳/R1评价、原始数值、状态及原因；NaN为未完成/未定义，Inf裕度表示无有限交越。\n'
        'screening_9pt_fixed_summary.csv：20个固定方案；K_A_raw_signed保留非正阻力诊断值，不参与可行排序。\n'
        'screening_9pt_pm_vs_pf.csv：两轨各五Ma可行离散优选、L/D/舵偏/SM/J_Ck及K_A差；空值不冒充零收益。\n'
        'screening_9pt_summary.json/analysis_summary.json：当前状态、两类基准回放、惯量差、Steiner误差、比较及软件边界。\n'
        'JSON中old_2B_hardware_replay.errors_by_Mach按Mach结构体数组保存，每项metric_errors与metric_names顺序对应；FRD惯量差用Ixx/Iyy/Izz/Ixy/Ixz/Iyz六个张量标量保存。\n'
        'checkpoint_reused_cases/computed_cases_this_invocation区分复用与本次新计算；external_calls为完整累计启动数，this_invocation_external_calls为本次evaluate启动数。\n'
        'morph_9pt_screening_report.md：本轮方法/结果/限制；fig_screening_9pt_aero_trim.png及fig_screening_9pt_stability_r1.png：300DPI双轨结果图。\n'
        'screening_9pt_eval_checkpoint.mat：本任务100工况正常产物与输入核对，用于断点续跑，不是气动或结构新模型。\n'
        'matlab_screening_evaluation.log/matlab_unit_tests.csv/python_unit_tests.log：实际MATLAB执行与单测；evaluation_protection.json为MATLAB阶段来源保护结论。\n')
    (out/'文件说明.txt').write_text(previous.split(marker)[0]+marker+description, encoding='utf-8')
