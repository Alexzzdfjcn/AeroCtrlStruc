"""Native Step-2 evidence, pressure envelopes and explicit incomplete states."""

import json
from pathlib import Path

import numpy as np

from Nastran.wide_mach_atmosphere import MACHS
from Nastran.wide_mach_results import serial, write_table


def root_table(rows):
    fields = ('source_case', 'result_origin', 'subcase', 'mach', 'dynamic_pressure_pa', 'velocity_m_s',
        'density_kg_m3', 'altitude_m', 'branch', 'matched_branch_id', 'root_type', 'root_class',
        'frequency_hz', 'nastran_damping_g', 'eigenvalue_real', 'eigenvalue_imag', 'P_RB', 'P_EL',
        'dominant_mode', 'second_mode', 'sigma_tolerance', 'g_tolerance', 'match_type', 'match_unique',
        'branch_mac', 'native_f06', 'native_op2')
    return [dict(root_index=i, **{k: r.get(k) for k in fields}) for i, r in enumerate(rows)]


def plot(path, rows, *, pressure=False, trajectory=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), constrained_layout=True)
    for ax, mach in zip(axes.flat, MACHS):
        group = [r for r in rows if r['mach'] == mach and r['root_type'] == 'oscillatory'
            and r.get('matched_branch_id') not in ('', None)]
        identities = {r['matched_branch_id'] for r in group}
        ranked = sorted(identities, key=lambda b: max(r['nastran_damping_g'] for r in group
            if r['matched_branch_id'] == b), reverse=True)[:10]
        for branch in ranked:
            values = sorted([r for r in group if r['matched_branch_id'] == branch],
                key=lambda r: r['dynamic_pressure_pa'])
            color = '#cc5b37' if np.mean([r['P_RB'] for r in values]) > .5 else '#2473a6'
            x = ([r['eigenvalue_real'] for r in values] if trajectory else
                 [r['dynamic_pressure_pa']/1000 if pressure else r['velocity_m_s'] for r in values])
            y = [r['eigenvalue_imag'] if trajectory else r['nastran_damping_g'] for r in values]
            ax.plot(x, y, '.-', color=color, alpha=.65, lw=.8, ms=2)
        ax.axvline(0, color='.5', lw=.6) if trajectory else ax.axhline(0, color='.5', lw=.6)
        ax.set_title(f'Mach {mach:g}'+(' / NOT RUN' if not group else ''), fontsize=10)
        ax.set_xlabel('growth [1/s]' if trajectory else 'q [kPa]' if pressure else 'V [m/s]', fontsize=8)
        ax.set_ylabel('omega [rad/s]' if trajectory else 'native g (positive = growth)', fontsize=8)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3))
        ax.grid(alpha=.2)
    axes.flat[-1].axis('off')
    axes.flat[-1].text(0, .8, 'Orange: rigid dominated\nBlue: elastic dominated\n10 greatest-g observed branches\nper Mach, NOT a core-mode SET1.\n\nEqual V can have different q\non isothermal atmosphere layers.', fontsize=10)
    fig.suptitle('MA37 / current 44 elastic modes / '+('root trajectories' if trajectory else
        'pressure continuation' if pressure else 'matched atmospheric V-g'), fontsize=14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def frequency_plot(path, rows):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 4, figsize=(17, 13), constrained_layout=True)
    for ax, mach in zip(axes.flat, MACHS):
        group = [r for r in rows if r['mach'] == mach and r['root_type'] == 'oscillatory'
            and r.get('matched_branch_id') not in ('', None)]
        for identity in {r['matched_branch_id'] for r in group}:
            values = sorted([r for r in group if r['matched_branch_id'] == identity], key=lambda r: r['dynamic_pressure_pa'])
            ax.plot([r['velocity_m_s'] for r in values], [r['frequency_hz'] for r in values], '.-', lw=.6, ms=2, alpha=.6)
        ax.set_title(f'Mach {mach:g}'+(' / NOT RUN' if not group else ''), fontsize=10)
        ax.set_xlabel('V [m/s]', fontsize=8)
        ax.set_ylabel('f [Hz]', fontsize=8)
        ax.grid(alpha=.2)
    axes.flat[-1].axis('off')
    fig.suptitle('MA37 / V-f / 50 structural coordinates; equal V may have different q')
    fig.savefig(path, dpi=150)
    plt.close(fig)


def publish(root, config, result, rows, envelopes, boundaries):
    root = Path(root)
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    completed = {e['mach']: e for e in envelopes}
    envelope = [completed.get(m, dict(mach=m, scan_status='NOT_COMPLETED',
        elastic_status='NOT_EVALUATED', rigid_oscillation_status='NOT_EVALUATED')) for m in MACHS]
    tables = dict(wide_mach_stability_envelope=envelope, native_flutter_roots=root_table(rows),
        native_task_status=[dict(case=k, **v) for k, v in result['jobs'].items()],
        native_matrix_index=result['matrix_index'], optimization_mach_anchors=result['anchors'],
        candidate_brackets=[{k: v for k, v in b.items() if k not in ('history', 'physical_check')} for b in boundaries],
        candidate_refinement_history=[dict(mach=b.get('mach'), candidate=i, **h)
            for i, b in enumerate(boundaries) for h in b.get('history', [])])
    for name, data in tables.items():
        write_table(analysis/(name+'.csv'), data)
    have = np.array([r.get('coefficients') is not None for r in rows], dtype=bool)
    coefficients = np.array([r['coefficients'] if r.get('coefficients') is not None else np.zeros(50, complex)
        for r in rows], dtype=complex).reshape((-1, 50))
    np.savez_compressed(analysis/'native_root_coordinates.npz', coefficients=coefficients,
        vector_available=have, mode_ids=np.arange(1, 51), modal_weights=abs(coefficients)**2)
    if rows:
        plot(analysis/'wide_mach_vg_vf_summary.png', rows)
        plot(analysis/'wide_mach_pressure_damping.png', rows, pressure=True)
        plot(analysis/'wide_mach_root_trajectories.png', rows, trajectory=True)
        frequency_plot(analysis/'wide_mach_vf.png', rows)
    result.update(config_path=str(config.config_path), envelopes=envelope,
        completed_root_scan_tasks=sum(j['status'] == 'PASS' and j['task_kind'] == 'ROOT_SCAN' for j in result['jobs'].values()),
        completed_matrix_export_tasks=sum(j['status'] == 'PASS' and j['task_kind'] == 'CONTROL_MATRIX_EXPORT' for j in result['jobs'].values()),
        positive_real_root_records=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance'] for r in rows),
        actual_root_records=len(rows), gui=None)
    if result['final_directory']:
        result['gui'] = dict(bdf=str(Path(result['final_directory'])/'main_sol145.bdf'),
            op2=str(Path(result['final_directory'])/'main_sol145.op2'), subcase=result.get('final_subcase', 1))
    lines = ['# 阶段1第二步：增量SOL145与宽Mach稳定性包线', '',
        f'门禁1：APPROVED；执行状态：{result["status"]}；原生数值状态：{result["numerical_status"]}。',
        f'本次实际求解器调用{result["solver_calls"]}次；读取既有30 km算例{result.get("reused_native_cases", 0)}项。',
        f'最终选择：{result.get("final_case")}；目录：{result.get("final_directory")}。', '',
        '## 输入及本次口径', '',
        '采用23,489.480352 kg带承力蒙皮的内部板修订模型、6刚体＋44弹性MASS模态及7296气动box。',
        '结构、连接、网格不变；未变形、无预应力、零结构阻尼，忽略机身非定常气动力。',
        '各Mach沿US1976匹配动压／高度／密度／速度，150 kPa已含1.32裕度；不使用负高度补足低Mach不可达动压。',
        '原22个30 km工况保留原精确值并只读复用；根跟踪按动压排序，等温层可能多个动压对应相同速度。',
        '近声速结果只作线性探路；高超声速结果为冷态薄升力面扩展。高超声速活塞理论离线对照本轮未实施，不属于本次原生包线验收。', '',
        '## 数值完成与稳定性', '',
        'PK／TCUB，EPS=1e-5；括区相对宽度目标≤1%，未提高模态数或自动收紧容差。',
        f'匹配补点{result["matching_extra_points"]}/32；约化频率补表{result["frequency_extensions"]}/2；每候选细化最多16轮。',
        '刚体主导振荡、刚弹耦合、弹性主导及实根分别保留。正增长实根不称为弹性颤振；存在正增长根时不能宣称整机稳定。',
        '无过零仅表示实际搜索范围内未检出。最低点已经失稳、分支身份或更早区间未解决时，不发布首个边界。', '',
        '|Mach|扫描状态|弹性状态|实测q上限kPa|弹性临界q kPa|最大q下最差g|',
        '|---:|---|---|---:|---:|---:|']
    for e in envelope:
        fmt = lambda key, factor=1: '' if e.get(key) is None else f'{e[key]*factor:.7g}'
        lines.append(f'|{e["mach"]:g}|{e["scan_status"]}|{e["elastic_status"]}|{fmt("q_max_pa", .001)}|'
            f'{fmt("q_f_elastic_pa", .001)}|{fmt("max_tested_q_g")}|')
    lines += ['', '## 矩阵、四锚点及后续边界', '',
        'Qhh及Qhδ来自本轮原生OP4，结构块与控制扩展块在共同MASS基底上核对；PHDH是模态变换，不是GAF。',
        '每Mach压缩矩阵含Qhh/Qee/Qre/Qer/Qhδ、GDKI/GPIK投影及D1JE/D2JE；输入为rad，气动力矩阵按单位动压归一。',
        '四组锚点优先采用可信弹性／耦合边界；否则在组内最高共同实测动压比较，不用插值阻尼冒充原生值。',
        '核心模态、SET1、MS／Roger及Ap验证均NOT_RUN_CURRENT_SCOPE；原预筛和历史秩容量表不代表本轮最终筛选。',
        '网格、模态数量及容差复核均NOT_RUN；结论限定于当前44阶弹性模态截断、未变形线性模型。', '',
        '四锚点：'+json.dumps(result['anchors'], ensure_ascii=False, default=serial), '',
        'GUI：'+json.dumps(result.get('gui'), ensure_ascii=False, default=serial), '']
    if result.get('error'):
        lines += ['## 停止原因', '', result['error'], '',
            '未完成的Mach和矩阵任务不发布通过结论；已有原生文件保留，其他历史表图不作为本次验收。', '']
    (analysis/'stage1_pathfinding_report.md').write_text('\n'.join(lines), encoding='utf-8')
    result['outputs'] = [name+'.csv' for name in tables]+['native_root_coordinates.npz', 'stage1_pathfinding_report.md']
    if rows:
        result['outputs'] += ['wide_mach_vg_vf_summary.png', 'wide_mach_pressure_damping.png',
            'wide_mach_root_trajectories.png', 'wide_mach_vf.png']
    (analysis/'analysis_summary.json').write_text(json.dumps(result, ensure_ascii=False,
        indent=2, default=serial, allow_nan=False)+'\n', encoding='utf-8')
    descriptions = ['本次为门禁1已批准后的第二步；采用对象和失败原因见analysis_summary.json。',
        'native_flutter_roots.csv：完整原生根；q为Pa，V为m/s，频率Hz，实／虚部s^-1，g无量纲，正值表示增长。',
        'native_root_coordinates.npz：与根表root_index对应的50维公共MASS坐标及参与量；vector_available=false的行不含已知振型。',
        'native_matrix_index.csv：实际Mach、约化频率与原生OP4对应关系，无哈希台账。',
        'mach_*_generalized_matrices.npz：仅成功导出的Mach；原生Q按单位动压、控制按rad；包含6刚体＋44弹性，未做模态截断。',
        'wide_mach_stability_envelope.csv：逐Mach实际覆盖、刚体／弹性状态及最大动压下指标。',
        'native_task_status.csv：根扫描和矩阵导出的完成、复用、失败及未完成状态分别记录。',
        'candidate_brackets.csv／candidate_refinement_history.csv：原生两端值、估计点、1%括区及细化历史。',
        'optimization_mach_anchors.csv：四组锚点及实际比较工况，缺项不虚构。',
        'V-g／V-f和q-g图均沿实际匹配工况连线；等温层同V不同q不是重复算例。',
        '原第一步预筛、历史MS容量表和step1_readonly_audit_report.md保留为历史审计，不表示核心模态或RFA已完成。']
    (analysis/'文件说明.txt').write_text('\n'.join(descriptions)+'\n', encoding='utf-8')
    guide = ['最终采用任务', f'父级任务：{root}', f'算例：{result["final_case"]}',
        f'目录：{result["final_directory"]}', '网格：7296；50阶MASS；PK EPS=1e-5；括区目标≤1%。',
        f'状态：{result["status"]}／数值{result["numerical_status"]}；DIAGNOSTIC_ONLY。',
        '报告：results_analysis/stage1_pathfinding_report.md', '', '任务引用与复用关系']
    for key, purpose in [('structure_result_dir', '结构继承及SOL103原生质量／50阶模态核验；不读取其配平载荷'),
        ('flutter_result_dir', '只读复用22项30km根、物理复振型及气动几何；不重新提交'),
        ('ase_definition_dir', '旧通道定义历史对照；不复用旧数值矩阵'),
        ('historical_ms_dir', '历史容量证据；本轮不运行RFA')]:
        guide.append(f'{result["sources"][key]} → 本任务 → {purpose}')
    guide += ['', '当前原生算例及状态']
    guide += [f'{name}：{state["task_kind"]}，Ma={state["mach"]}，{state["status"]}；{state.get("error", "")}'
        for name, state in result['jobs'].items()]
    guide += ['', '主算例：每Mach的pressure_scan；控制矩阵：control_matrix_export，仅导出不作根扫描。',
        'matching/refine/neutral/critical子目录为实际发生的自适应SOL145，均保持当前结构与网格。',
        '未列出的历史／旧目录本次未参与。第一步“待批准”文字为当时记录，本轮门禁1已批准。',
        '无--run仅第一步审计；--run执行第二步；--postprocess-only不生成输入、不启动求解，缺项停止。',
        '原静气弹最终采用任务不变；无蒙皮诊断不参与；不自动接续核心筛选、RFA或其他序列。']
    (root/'任务说明.txt').write_text('\n'.join(guide)+'\n', encoding='utf-8')
