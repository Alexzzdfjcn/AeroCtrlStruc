"""Compact native-root tables, figures and Chinese report for current Ma4 flutter."""

from pathlib import Path

import numpy as np

from Nastran.flutter_diagnostics import write_csv
from Nastran.output_layout import plot_path, write_result_text


ROOT_FIELDS = ['velocity_m_s', 'dynamic_pressure_pa', 'mach', 'density_kg_m3',
    'matched_branch_id', 'branch', 'root_type', 'root_class', 'frequency_hz',
    'nastran_damping_g', 'eigenvalue_real', 'eigenvalue_imag', 'P_RB', 'P_EL',
    'dominant_mode', 'second_mode', 'stability_status', 'sigma_tolerance', 'g_tolerance',
    'branch_mac', 'match_type', 'match_unique', 'representative',
    'physical_elastic_deformation_ratio',
    'vector_status',
    'raw_k', 'raw_g', 'raw_sigma', 'raw_omega', 'native_f06', 'native_op2']
FIGURES = ('flutter_vg_vf.png', 'flutter_root_locus.png', 'critical_modal_participation.png')


def curves(root, rows, critical, status, *, flight_condition=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = {}
    for row in rows:
        if row.get('representative', True) and row['root_type'] == 'oscillatory':
            groups.setdefault(row.get('matched_branch_id', row['branch']), []).append(row)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    locus, axis = plt.subplots(figsize=(10, 6))
    labelled = set()
    for identity, group in groups.items():
        group = sorted(group, key=lambda r: r['velocity_m_s'])
        is_elastic = max(r['P_EL'] for r in group) >= .5
        column = 0 if is_elastic else 1
        label = 'Elastic-dominated' if is_elastic else 'Rigid-dominated / mixed'
        highlight = critical and identity == critical['matched_branch_id']
        color = '#c53c35' if highlight else '#466b83' if is_elastic else '#ad792a'
        alpha, width = (1., 2.) if highlight else (.45, .8)
        v = [r['velocity_m_s'] for r in group]
        axes[0, column].plot(v, [r['nastran_damping_g'] for r in group], color=color, alpha=alpha, lw=width)
        axes[1, column].plot(v, [r['frequency_hz'] for r in group], color=color, alpha=alpha, lw=width)
        axis.plot([r['eigenvalue_real'] for r in group], [abs(r['eigenvalue_imag']) for r in group],
                  color=color, alpha=alpha, lw=width, label=label if label not in labelled else None)
        labelled.add(label)
    for col, title in enumerate(('Elastic-dominated branches', 'Rigid-dominated / mixed branches')):
        axes[0, col].axhline(0., color='black', lw=.8)
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel('Native PK damping g')
        axes[1, col].set_ylabel('Frequency (Hz)')
        axes[1, col].set_xlabel('Velocity (m/s), 30 km, Mach=V/a' if flight_condition else
                               'Parameter velocity (m/s), fixed Mach 4')
    real = [r for r in rows if r['root_type'] == 'real']
    if real:
        axis.scatter([r['eigenvalue_real'] for r in real], np.zeros(len(real)), s=8,
                     color='#777777', alpha=.5, label='Real roots (including scalar-only output)')
    axis.axvline(0., color='black', lw=.8)
    axis.set_xlabel('Growth rate sigma (1/s)')
    axis.set_ylabel('Angular frequency |omega| (rad/s)')
    if critical:
        for ax in axes.flat:
            ax.axvspan(critical['v_lower_m_s'], critical['v_upper_m_s'], color='#c53c35', alpha=.15)
            ax.axvline(critical['velocity_m_s'], color='#c53c35', ls='--', lw=1.)
    for ax in [*axes.flat, axis]:
        ax.grid(alpha=.2)
    axis.legend(fontsize=8)
    title = f'Mach 4, rho=0.01801 kg/m3, 6 rigid + 44 elastic modes\n{status}'
    if flight_condition:
        title = f'30 km, rho={flight_condition["density_kg_m3"]} kg/m3, 6 rigid + 44 elastic modes\n{status}'
        if critical and critical.get('physical_classification'):
            title += '\n'+critical['physical_classification']
        reference = flight_condition['reference_mach']*flight_condition['speed_of_sound_m_s']
        for ax in axes.flat:
            ax.axvline(reference, color='#498459', ls=':', lw=1.)
        for ax in axes[0]:
            ax.text(reference, .98, ' Ma4 design point', color='#498459', fontsize=8,
                    rotation=90, va='top', transform=ax.get_xaxis_transform())
        reference_rows = [r for r in rows if r['root_type'] == 'oscillatory'
                          and abs(r['velocity_m_s']-reference) < 1e-6]
        axis.scatter([r['eigenvalue_real'] for r in reference_rows],
                     [abs(r['eigenvalue_imag']) for r in reference_rows], s=22,
                     facecolors='none', edgecolors='#498459', label='Ma4 design point')
        axis.legend(fontsize=8)
    fig.suptitle(title)
    locus.suptitle(title)
    fig.text(.5, .01, 'Panels describe modal content; all oscillatory branches were inspected.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0., .03, 1., 1.))
    locus.tight_layout()
    fig.savefig(plot_path(root/FIGURES[0]), dpi=180)
    locus.savefig(plot_path(root/FIGURES[1]), dpi=180)
    plt.close(fig)
    plt.close(locus)


def participation(root, rows, critical):
    import matplotlib.pyplot as plt
    selected = next(r for r in rows if r['native_f06'] == critical['native_f06']
                    and abs(r['velocity_m_s']-critical['velocity_m_s']) < 1e-6
                    and (critical.get('matched_branch_id') is None or
                         r.get('matched_branch_id') == critical['matched_branch_id'])
                    and r['dominant_mode'] == critical['dominant_mode'])
    weights = abs(selected['coefficients'])**2
    weights /= weights.sum()
    records = [dict(mode=i+1, classification='RIGID_BODY' if i < 6 else 'ELASTIC',
                    participation_fraction=float(w)) for i, w in enumerate(weights)]
    fig, axis = plt.subplots(figsize=(10, 4))
    indices = np.argsort(weights)[-10:][::-1]
    axis.bar(np.arange(len(indices)), 100*weights[indices],
             color=['#b59a68' if i < 6 else '#466b83' for i in indices])
    axis.set_xticks(np.arange(len(indices)), [str(i+1) for i in indices])
    axis.set_xlabel('Original native normal-mode number')
    axis.set_ylabel('Modal mass participation (%)')
    axis.set_title(f'Critical native shape at V={critical["velocity_m_s"]:.3f} m/s\n'
                   f'Rigid {100*critical["P_RB"]:.4g}%, elastic {100*critical["P_EL"]:.4g}%')
    axis.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(plot_path(root/FIGURES[2]), dpi=180)
    plt.close(fig)
    return records


def publish(root, result, rows, source):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    critical = result.get('critical')
    def table(name, records, fields):
        write_csv(root/name, [{k: row.get(k) for k in fields} for row in records], fields)
    table('flutter_roots.csv', rows, ROOT_FIELDS)
    table('velocity_refinement.csv', result.get('refinement_history', []),
        ['iteration', 'v_lower_m_s', 'v_upper_m_s', 'v_estimate_m_s',
         'lower_growth_s_inverse', 'upper_growth_s_inverse', 'lower_g', 'upper_g'])
    critical_fields = ['velocity_m_s', 'dynamic_pressure_pa', 'frequency_hz', 'v_lower_m_s',
        'v_upper_m_s', 'bracket_relative_width', 'matched_branch_id', 'dominant_mode',
        'second_mode', 'P_RB', 'P_EL', 'root_class', 'status', 'native_f06', 'native_op2']
    table('flutter_critical.csv', [critical] if critical else [], critical_fields)
    modes = []
    if source:
        modes = [dict(r, classification='RIGID_BODY' if m <= 6 else 'ELASTIC')
                 for m, r in source['modes'].items()]
    table('retained_normal_modes.csv', modes,
        ['mode', 'frequency_hz', 'eigenvalue', 'generalized_mass', 'classification'])
    if rows:
        curves(root, rows, critical, result['flutter_status'])
    else:
        for name in FIGURES[:2]:
            (root/'results_analysis'/name).unlink(missing_ok=True)
    weights = participation(root, rows, critical) if critical else []
    table('critical_modal_participation.csv', weights,
              ['mode', 'classification', 'participation_fraction'])
    if not critical:
        (root/'results_analysis'/FIGURES[2]).unlink(missing_ok=True)
    lines = ['# 当前结构Ma=4线性颤振速度搜索', '',
        f'本次执行状态：**{result["status"]}**；原生数值状态：**{result["numerical_status"]}**；'
        f'颤振判定：**{result["flutter_status"]}**。', '',
        '固定Ma=4、参考密度0.01801 kg/m³，采用当前未变形材料结构与原连接，'
        '包含6阶刚体和44阶弹性模态。零结构阻尼，不引入1g配平预变形、预应力或舵偏。', '',
        '**本报告的速度是固定Mach参数速度；不代表同一大气状态下实际加速航迹。**', '',
        '## 主要结果', '']
    if result.get('error'):
        lines += ['本次检查失败，未发布颤振速度。具体原因：'+result['error'], '']
    elif critical:
        lines += [f'当前44阶弹性模态截断下，候选边界估计速度为 **{critical["velocity_m_s"]:.6f} m/s**，'
                  f'动压 **{critical["dynamic_pressure_pa"]:.6f} Pa**，频率 **{critical["frequency_hz"]:.6f} Hz**。',
            f'原生速度括区：{critical["v_lower_m_s"]:.6f}～{critical["v_upper_m_s"]:.6f} m/s，'
            f'相对宽度{100*critical["bracket_relative_width"]:.5f}%。',
            f'两端原生增长率：{critical["lower_growth_s_inverse"]:.9g}、'
            f'{critical["upper_growth_s_inverse"]:.9g} s⁻¹；原生g：'
            f'{critical["lower_g"]:.9g}、{critical["upper_g"]:.9g}。',
            f'主要原生模态：{critical["dominant_mode"]}、{critical["second_mode"]}；'
            f'刚体参与率{100*critical["P_RB"]:.6f}%，弹性参与率{100*critical["P_EL"]:.6f}%。',
            '速度估计由括区内g线性插值得到；估计速度已另作原生SOL145及物理复振型核对，'
            '括区表示本次离散搜索尺度，不是物理误差界。', '']
    elif result['status'] == 'PREPARED_NOT_RUN':
        lines += ['已准备单点原生输入，尚未执行求解，不能给出颤振速度。', '']
    else:
        interval = result.get('search_range_m_s', [])
        lines += [f'当前44阶弹性模态截断下，已查速度范围：{interval} m/s。本次没有可发布的可信过零速度，'
                  '不外推临界速度，也不以无过零代替全模型稳定结论。', '']
    if rows:
        velocities = sorted({r['velocity_m_s'] for r in rows})
        pressures = [.5*.01801*v*v for v in (velocities[0], velocities[-1])]
        lines += [f'实际检查{len(velocities)}个不同速度点，动压范围{pressures[0]:.2f}～{pressures[1]:.2f} Pa。'
                  '图中按模态组成分栏仅为便于阅读，不据此排除刚弹耦合振荡。', '']
    if result.get('positive_oscillatory_root_records'):
        lines += [f'共有{result["positive_oscillatory_root_records"]}条正增长振荡根记录，'
            f'其中{result["positive_elastic_coordinate_oscillatory_records"]}条的弹性坐标超过本次数值筛选尺度，'
            f'{result["positive_elastic_dominated_oscillatory_records"]}条为弹性主导。'
            '坐标筛选尺度不等于物理稳定性边界，以上根全部保留。', '']
        growing_at_lower = result.get('positive_oscillatory_at_lower_bound', [])
        if growing_at_lower:
            lines += ['**搜索下限已经存在振荡正增长，首个可信振荡失稳边界尚未确定；'
                      '不能据未检出过零给出“颤振速度大于搜索上限”的结论。**', '',
                '下表比较下限正增长分支与搜索末端的同一分支。', '',
                '|参数速度 / m/s|频率 / Hz|增长率 / s⁻¹|原生g|弹性质量参与率|',
                '|---:|---:|---:|---:|---:|']
            for first in growing_at_lower:
                same = [r for r in rows if r.get('matched_branch_id') == first['matched_branch_id']]
                ends = [first, max(same, key=lambda r: r['velocity_m_s'])] if same else [first]
                for r in ends:
                    lines += [f'|{r["velocity_m_s"]:.6f}|{r["frequency_hz"]:.8g}|'
                        f'{r["eigenvalue_real"]:.8g}|{r["nastran_damping_g"]:.8g}|{r["P_EL"]:.8g}|']
            lines += ['', '当前低频正增长分支的刚体／弹性组成见原生坐标与物理振型检查；'
                      '不把少量弹性参与删除后宣称其稳定，也不直接将其称为弹性颤振。', '']
        for name, job in result.get('jobs', {}).items():
            for check in job.get('physical_vectors', {}).get('positive_oscillatory_roots', []):
                lines += [f'原生物理复振型核查（{name}，V={check["velocity_m_s"]:.6f} m/s）：'
                    f'正增长根频率{check["frequency_hz"]:.8g} Hz，'
                    f'公共模态子空间重构残差{check["projection_residual"]:.6g}，'
                    f'扣除刚体运动后的弹性平移／总平移范数比'
                    f'{check["physical_elastic_deformation_ratio"]:.6g}。该比值为归一化振型组成，不是实际变形幅值。', '']
    if result.get('lower_bound_status') == 'UNSTABLE_AT_SEARCH_LOWER_BOUND':
        lines += ['**搜索下限已有弹性或刚弹耦合振荡增长，首个失稳边界尚未确定。**', '']
    if result.get('positive_real_root_records', 0):
        lines += [f'另有{result["positive_real_root_records"]}条正增长实根记录，'
                  '应与弹性振荡颤振分开解释；不能据此报告全模型渐近稳定。', '']
    if result.get('positive_rigid_oscillatory_records', 0):
        lines += [f'上述振荡正增长中有{result["positive_rigid_oscillatory_records"]}条的'
                  '弹性坐标未达到本次可辨筛选尺度。保留为飞行动力学／近刚体根问题，'
                  '不把它们命名为弹性颤振，也不因此宣称完整模型稳定。', '']
    if result.get('near_rigid_crossings'):
        lines += ['存在弹性坐标小到不足以可靠归因的近刚体振荡过零，详见摘要near_rigid_crossings。'
                  '这些记录保留为未解决，不能用它们证明稳定，也不能忽略更早的未解决边界后声称已找到首个颤振速度。', '']
    if result.get('unclassified_real_root_records'):
        lines += [f'另列{result["unclassified_real_root_records"]}条LESS CRITICAL REAL ROOTS原生实根。'
                  '该打印表没有对应模态特征向量，保留实根数值和未归属状态，不推断其刚体／弹性参与率。', '']
    lines += ['## 输入与本次检查', '',
        '九个升力面使用7296个CAERO1/ZONA51 box及原SPLINE，不包含机身非定常气动力或厚度效应。'
        '没有读取CBAERO定常压力或SOL144刚性数据库作为非定常气动力。',
        ('本次已通过原生正常结束、完整性与有限性、质量和质心、模态基底、频率覆盖、'
         'g／增长率／频率一致性检查；分支识别结果见颤振判定，原生物理复振型仅在完成的单点／临界任务核对。'
         if result['numerical_status'] == 'PASS' else
         '尚未完成本次原生数值验收；已准备或失败任务的具体状态见摘要jobs，不据已有文件推断通过。'),
        'PK使用TCUB、EPS=1e-5；网格、容差和模态数量复核均为NOT_RUN。'
        '7296在静配平中的网格证据不自动成为本次非定常颤振的网格收敛证据。', '']
    if source:
        records = source['records']
        lines += [f'实际材料质量：{source["mass"]["mass_kg"]:.8f} kg；质心：{source["mass"]["cg_m"]} m。',
            f'结构继承：`{records["source_structure"]}`。',
            f'气动几何输入：`{records["aero_geometry"]}`。',
            f'只读SOL103来源：`{records["modal_source_dir"]}`；用于来源与物理基底校核，'
            '不表示MSC求解器直接从旧OP2重启动。',
            f'来源任务状态：{records["source_status"]}；历史压力来源警告：{records.get("source_warning")}。'
            '该压力来源没有参与本次非定常求解。', '']
    lines += ['## 最终结果与GUI加载', '',
        f'最终算例：{result.get("final_case")}；目录：`{result.get("final_directory")}`。',
        ('GUI同时加载该目录的main_sol145.bdf与main_sol145.op2，选择原生复特征向量；'
         '模态位移为归一化振型，不是实际振幅。' if critical else
         '本次final_case仅标识搜索汇总末段，不是临界速度或临界振型。未发布临界GUI路径。'),
        '原1g最终采用任务及全部来源原生文件继续保留，本任务不替换其配平结果。', '',
        '主要数据见flutter_roots.csv、flutter_critical.csv、velocity_refinement.csv与'
        'critical_modal_participation.csv。单位分别为m/s、Pa、Hz、s⁻¹；参与率为无量纲。', '']
    pilot = result.get('jobs', {}).get('pilot', {})
    if not critical and pilot.get('physical_vectors', {}).get('status') == 'PASS':
        lines += [f'若查看参考速度下已核查的原生复振型，GUI加载`{pilot["directory"]}/main_sol145.bdf`'
                  f'与`{pilot["directory"]}/main_sol145.op2`。这是参考单点，不是临界振型。', '']
    if rows:
        lines += ['![V-g和V-f](flutter_vg_vf.png)', '', '![根轨迹](flutter_root_locus.png)', '']
    if critical:
        lines += ['![临界模态参与](critical_modal_participation.png)', '']
    write_result_text(root/'flutter_report.md', '\n'.join(lines), encoding='utf-8')
