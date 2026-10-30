"""Paired Mach/velocity flutter tables, plots and source-aware Chinese report."""

from pathlib import Path

import numpy as np

from Nastran.current_flutter_results import ROOT_FIELDS, curves, participation
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_speed import resolved_sign
from Nastran.output_layout import plot_path, write_result_text


def publish(root, result, rows, source):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    candidate = result.get('critical') or result.get('candidate_boundary')
    def table(name, records, fields):
        write_csv(root/name, [{k: row.get(k) for k in fields} for row in records], fields)
    table('flutter_roots.csv', rows, ROOT_FIELDS)
    states = []
    for velocity in sorted({r['velocity_m_s'] for r in rows}):
        group = [r for r in rows if r['velocity_m_s'] == velocity]
        oscillatory = [r for r in group if r['root_type'] == 'oscillatory']
        states.append(dict(mach=group[0]['mach'], velocity_m_s=velocity,
            dynamic_pressure_pa=group[0]['dynamic_pressure_pa'], oscillatory_root_count=len(oscillatory),
            positive_oscillatory_count=sum(resolved_sign(r) == 1 for r in oscillatory),
            negative_oscillatory_count=sum(resolved_sign(r) == -1 for r in oscillatory),
            near_neutral_oscillatory_count=sum(resolved_sign(r) == 0 for r in oscillatory),
            elastic_dominated_positive_count=sum(resolved_sign(r) == 1 and r['P_EL'] >= .99 for r in oscillatory),
            elastic_dominated_near_neutral_count=sum(resolved_sign(r) == 0 and r['P_EL'] >= .99 for r in oscillatory),
            positive_real_count=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance'] for r in group)))
    table('flutter_state_summary.csv', states, ['mach', 'velocity_m_s', 'dynamic_pressure_pa',
        'oscillatory_root_count', 'positive_oscillatory_count', 'negative_oscillatory_count',
        'near_neutral_oscillatory_count', 'elastic_dominated_positive_count',
        'elastic_dominated_near_neutral_count', 'positive_real_count'])
    result['near_neutral_oscillatory_root_records'] = sum(r['near_neutral_oscillatory_count'] for r in states)
    boundary_fields = ['mach', 'velocity_m_s', 'dynamic_pressure_pa', 'frequency_hz',
        'v_lower_m_s', 'v_upper_m_s', 'lower_growth_s_inverse', 'upper_growth_s_inverse',
        'lower_g', 'upper_g', 'bracket_relative_width', 'matched_branch_id', 'dominant_mode',
        'second_mode', 'P_RB', 'P_EL', 'native_growth_s_inverse', 'native_damping_g',
        'physical_classification', 'status', 'first_boundary_status', 'native_f06', 'native_op2']
    table('flutter_critical.csv', [result['critical']] if result.get('critical') else [], boundary_fields)
    table('flutter_candidates.csv', [*result.get('candidates', []), *([candidate] if candidate else [])], boundary_fields)
    table('velocity_refinement.csv', result.get('refinement_history', []),
        ['iteration', 'v_lower_m_s', 'v_upper_m_s', 'v_estimate_m_s',
         'lower_growth_s_inverse', 'upper_growth_s_inverse', 'lower_g', 'upper_g'])
    table('flutter_search_history.csv', [dict(case=name, **job) for name, job in result['jobs'].items()],
        ['case', 'status', 'mach', 'altitude_m', 'velocity_m_s', 'dynamic_pressure_pa',
         'reused_native', 'elapsed_seconds', 'directory', 'error'])
    modes = [dict(r, classification='RIGID_BODY' if m <= 6 else 'ELASTIC') for m, r in source['modes'].items()] if source else []
    table('retained_normal_modes.csv', modes, ['mode', 'frequency_hz', 'eigenvalue', 'generalized_mass', 'classification'])
    participation_rows = []
    for row in rows:
        if row.get('coefficients') is not None:
            weights = abs(row['coefficients'])**2
            weights /= weights.sum()
            participation_rows += [dict(mach=row['mach'], velocity_m_s=row['velocity_m_s'],
                branch=row['branch'], matched_branch_id=row.get('matched_branch_id'), mode=i+1,
                classification='RIGID_BODY' if i < 6 else 'ELASTIC', participation_fraction=float(w))
                for i, w in enumerate(weights)]
    table('flutter_modal_participation.csv', participation_rows,
        ['mach', 'velocity_m_s', 'branch', 'matched_branch_id', 'mode', 'classification', 'participation_fraction'])
    if rows:
        curves(root, rows, candidate, result['flutter_status'], flight_condition=result['flight_condition'])
    else:
        for name in ('flutter_vg_vf.png', 'flutter_root_locus.png'):
            (root/'results_analysis'/name).unlink(missing_ok=True)
    weights = participation(root, rows, candidate) if candidate else []
    table('critical_modal_participation.csv', weights, ['mode', 'classification', 'participation_fraction'])
    if not candidate:
        (root/'results_analysis/critical_modal_participation.png').unlink(missing_ok=True)
    if candidate:
        import matplotlib.pyplot as plt
        selected = [r for r in rows if r.get('matched_branch_id') == candidate['matched_branch_id']
            and r['root_type'] == 'oscillatory' and candidate['v_lower_m_s'] <= r['velocity_m_s'] <= candidate['v_upper_m_s']]
        selected.sort(key=lambda r: r['velocity_m_s'])
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for ax, key, label in zip(axes, ('nastran_damping_g', 'frequency_hz'), ('Native g', 'Frequency (Hz)')):
            ax.plot([r['velocity_m_s'] for r in selected], [r[key] for r in selected], 'o-', color='#466b83')
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0].axhline(0, color='black', lw=.8)
        axes[1].set_xlabel('Velocity (m/s), 30 km, Mach=V/a')
        fig.suptitle('Native candidate bracket; current 44 elastic modes')
        fig.tight_layout()
        fig.savefig(plot_path(root/'flutter_candidate_bracket.png'), dpi=180)
        plt.close(fig)
    else:
        (root/'results_analysis/flutter_candidate_bracket.png').unlink(missing_ok=True)
    lines = ['# 最新结构30 km整机线性颤振', '',
        f'本次执行状态：**{result["status"]}**；原生数值状态：**{result["numerical_status"]}**；'
        f'边界搜索状态：**{result["flutter_status"]}**。', '',
        '固定30 km大气：ρ=0.01801 kg/m³、a=301.8057 m/s；各点Mach=V/a、q=ρV²/2。'
        '初始Ma2～6，步长0.25；参考Ma4对应1207.2228 m/s、13123.768934 Pa。', '',
        '使用最新未变形结构、6阶刚体＋44阶弹性模态、7296气动box及原SPLINE；'
        '九个升力面采用ZONA51，不包含机身非定常气动力及厚度效应。'
        '零结构阻尼，无配平预应力、10°攻角配平舵偏或热效应。'
        '操纵面保留结构连接；本次不是已逐点完成1g配平的飞行航迹。', '', '## 计算结果', '']
    if result.get('error'):
        lines += ['本次检查失败，未发布颤振速度：'+result['error'], '']
    elif result['status'] == 'PREPARED_NOT_RUN':
        lines += ['输入准备完成，未启动求解器。', '']
    elif result.get('critical'):
        c = result['critical']
        lines += [f'当前44阶弹性模态截断下，首个可信振荡边界估计：Ma **{c["mach"]:.8f}**，'
            f'V **{c["velocity_m_s"]:.6f} m/s**，q **{c["dynamic_pressure_pa"]:.6f} Pa**，'
            f'f **{c["frequency_hz"]:.6f} Hz**；分类：{c["physical_classification"]}。', '']
        if c['physical_classification'] == 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE':
            lines += ['**该边界为刚体主导的振荡失稳，伴可分辨的微弱弹性响应。'
                '经典结构弯扭颤振尚未确认，不能仅凭非零弹性分量把该边界命名为已确认的结构颤振速度。**'
                '保留其原生过零和物理振型；本阶段没有增加刚体子系统对照、1g配平或控制分析来判定失稳成因。', '']
    else:
        lines += [f'已检查Mach范围：{result.get("search_mach_range")}；速度范围：{result.get("search_range_m_s")} m/s。'
            '本次没有可发布的首个可信失稳速度，不外推搜索范围之外的临界值。', '']
    if candidate:
        c = candidate
        lines += [f'已细化候选的原生数据：Ma={c["mach"]:.8f}，V={c["velocity_m_s"]:.6f} m/s，'
            f'q={c["dynamic_pressure_pa"]:.6f} Pa，f={c["frequency_hz"]:.6f} Hz。',
            f'原生括区：{c["v_lower_m_s"]:.6f}～{c["v_upper_m_s"]:.6f} m/s，'
            f'相对宽度{100*c["bracket_relative_width"]:.5f}%；两端增长率'
            f'{c["lower_growth_s_inverse"]:.9g}、{c["upper_growth_s_inverse"]:.9g} s⁻¹；'
            f'原生g={c["lower_g"]:.9g}、{c["upper_g"]:.9g}。',
            f'主要原生模态{c["dominant_mode"]}、{c["second_mode"]}；刚体参与率{c["P_RB"]:.8g}、'
            f'弹性参与率{c["P_EL"]:.8g}；物理分类：{c["physical_classification"]}。',
            f'估计点另算的原生增长率{c["native_growth_s_inverse"]:.9g} s⁻¹、原生g={c["native_damping_g"]:.9g}，'
            '保留实际残余值，不强制写为零。',
            '括区表示本次搜索尺度，不是物理误差界；插值估计点已另算原生复振型。', '']
        if c.get('physical_check'):
            check = c['physical_check']
            lines += [f'原生OP2在所核查自由度上的50维物理基底重构相对残差：{check["projection_residual"]:.8g}；'
                f'扣除六维刚体空间后，弹性平移范数／总平移范数：{check["physical_elastic_deformation_ratio"]:.8g}。'
                '后者表示归一化复振型组成，不是飞行中的实际位移幅值。', '']
    lines += [f'经典弹性颤振状态：{result.get("elastic_flutter_status", "NOT_RUN")}；'
        f'刚弹耦合颤振状态：{result.get("coupled_flutter_status", "NOT_RUN")}；'
        f'刚体根状态：{result.get("rigid_body_status", "NOT_RUN")}。',
        f'正增长振荡根记录：{result.get("positive_oscillatory_root_records", 0)}；'
        f'正增长实根记录：{result.get("positive_real_root_records", 0)}。'
        '保留所有刚体、混合及实根，不因没有弹性过零而宣称整机稳定。', '']
    at_lower = result.get('positive_oscillatory_at_lower_bound', [])
    if at_lower:
        lines += ['**最低扫描点已存在振荡正增长，首个失稳边界留空。**', '',
            '|Mach|速度/(m/s)|频率/Hz|增长率/(1/s)|原生g|弹性参与率|', '|---:|---:|---:|---:|---:|---:|']
        lines += [f'|{r["mach"]:.6g}|{r["velocity_m_s"]:.6f}|{r["frequency_hz"]:.9g}|'
            f'{r["eigenvalue_real"]:.9g}|{r["nastran_damping_g"]:.9g}|{r["P_EL"]:.9g}|' for r in at_lower]
        lines += ['']
    if result.get('unresolved_intervals_m_s'):
        lines += ['尚未确认分支身份的速度区间：'+str(result['unresolved_intervals_m_s'])+' m/s。', '']
    if states:
        if states[0]['positive_real_count']:
            lines += ['最低采样点另有正实根，其物理成因尚未单独确认；'
                '本报告的振荡过零不表示整机从完全稳定到不稳定的首次转变。'
                '这些实根的原生值保留在完整根表中。', '']
        lines += ['各实际采样点的根状态如下。近中性按既定数值分辨尺度记录，不能等同于稳定或颤振。', '',
            '|Mach|速度/(m/s)|正增长振荡根|近中性振荡根|其中弹性主导近中性根|正增长实根|',
            '|---:|---:|---:|---:|---:|---:|']
        lines += [f'|{r["mach"]:.8g}|{r["velocity_m_s"]:.6f}|{r["positive_oscillatory_count"]}|'
            f'{r["near_neutral_oscillatory_count"]}|{r["elastic_dominated_near_neutral_count"]}|'
            f'{r["positive_real_count"]}|' for r in states]
        lines += ['']
    lines += ['## 来源、检查与结论边界', '']
    if source:
        records = source['records']
        lines += [f'实际材料积分质量：{source["mass"]["mass_kg"]:.8f} kg；质心：{source["mass"]["cg_m"]} m。',
            f'结构继承：`{records["source_structure"]}`。', f'气动几何输入：`{records["aero_geometry"]}`。',
            f'只读SOL103来源：`{records["modal_source_dir"]}`，用于来源、质量、刚体空间和物理基底校核。',
            'SOL145内部重新提取必要正常模态；没有把旧OP2当作求解器重启动。'
            '材料积分与原生GRDPNT惯量口径分别保留，SOL145与来源SOL103的原生口径核对。', '']
    lines += [('本次原生正常结束、ZONA51调用、完整性与有限性、质量／质心／惯量、50阶模态、'
        '同结构来源的物理刚体空间及本次PHDH六维秩／近零频谱、根清单、公共基底、频率覆盖及g／增长率一致性检查通过。'
        if result['numerical_status'] == 'PASS' else '本次尚未通过完整原生数值验收，具体原因见状态与算例记录。'),
        f'PK使用TCUB、EPS=1e-5；候选速度括区相对宽度目标≤'
        f'{100*result["scan_definition"]["relative_velocity_bracket"]:g}%；网格、模态数量和容差复核均NOT_RUN。'
        '静气弹网格证据不自动代表本次非定常气动网格收敛。'
        '参与率来自MASS归一化模态坐标，不是单元应变能占比。', '', '## GUI与文件', '',
        f'最终选定算例：{result.get("final_case")}；目录：`{result.get("final_directory")}`。',
        ('该目录为临界估计工况。' if result.get('critical') else '该目录为Ma4参考工况，不是临界振型。'),
        '已完成物理复振型输出的算例可同时加载main_sol145.bdf与main_sol145.op2；'
        '选择原生复特征向量，位移为归一化振型，不能解释为实际振幅。',
        f'最接近中性的实际根记录：{result.get("nearest_neutral")}。',
        '旧1g及旧颤振任务保持原状，本任务不替换其结果。', '']
    if result.get('final_directory'):
        directory = Path(result['final_directory'])
        lines += [f'GUI几何输入：`{directory/"main_sol145.bdf"}`。',
            f'GUI原生复振型：`{directory/"main_sol145.op2"}`。', '']
    if rows:
        lines += ['![V-g与V-f](flutter_vg_vf.png)', '', '![复平面根轨迹](flutter_root_locus.png)', '']
    if candidate:
        lines += ['![候选括区](flutter_candidate_bracket.png)', '', '![候选模态参与](critical_modal_participation.png)', '']
    write_result_text(root/'flutter_report.md', '\n'.join(lines), encoding='utf-8')
