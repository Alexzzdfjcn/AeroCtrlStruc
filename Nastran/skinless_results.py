"""Chinese diagnostic products for the mass-retaining skeleton, without adopting it for flight."""

import json
from collections import Counter, defaultdict

import numpy as np

from Nastran.sol144_results import write_csv


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def edges(model):
    # Keep every beam and shell boundary; decimate only interior triangulation.
    shell = Counter(); beams = set()
    for e in model.elements.values():
        ns = e.node_ids
        if e.type == 'CBEAM':
            beams.add(tuple(sorted(ns)))
        else:
            shell.update(tuple(sorted((ns[i], ns[(i+1) % len(ns)]))) for i in range(len(ns)))
    boundary = {pair for pair, count in shell.items() if count != 2}
    inside = sorted(pair for pair, count in shell.items() if count == 2)
    return sorted(beams|boundary|set(inside[::max(1, len(inside)//14000)]))


def geometry_figures(root, before, model, connections):
    from matplotlib.collections import LineCollection
    plt = plotting()
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    for col, (title, current) in enumerate((('来源：承力蒙皮与内部板', before), ('诊断：骨架＋无刚度质量', model))):
        pairs = edges(current)
        points = np.array([[current.nodes[n].xyz for n in pair] for pair in pairs])
        for row, dims in enumerate(((0, 1), (0, 2))):
            axis = axes[row, col]
            axis.add_collection(LineCollection(points[:, :, dims], linewidths=.3, colors='#386b94', alpha=.65))
            axis.autoscale(); axis.set_aspect('equal', adjustable='datalim')
            axis.set(xlabel='X / m', ylabel=('Y / m' if row == 0 else 'Z / m'), title=title)
    fig.tight_layout(); fig.savefig(root/'results_analysis/structure_before_after.png', dpi=150); plt.close(fig)
    fig, axis = plt.subplots(figsize=(12, 5))
    pairs = edges(model)
    points = np.array([[model.nodes[n].xyz for n in pair] for pair in pairs])
    axis.add_collection(LineCollection(points[:, :, :2], linewidths=.25, colors='#a2adb6', alpha=.5))
    joint_lines = []
    for row in connections:
        if row.get('kind') == 'ROOT_RELATIVE_ROTATION_MPC':
            joint_lines += [[model.nodes[row['reference_grid']].xyz[:2], model.nodes[int(n)].xyz[:2]] for n in row['support_nodes'].split()]
        else:
            r = model.rigid_elements[row['eid']]
            joint_lines += [[model.nodes[r.refgrid].xyz[:2], model.nodes[n].xyz[:2]] for ids in r.Gijs for n in ids]
    if joint_lines:
        axis.add_collection(LineCollection(joint_lines, colors='#d05236', linewidths=.7))
    axis.autoscale(); axis.set_aspect('equal', adjustable='datalim')
    axis.set(xlabel='X / m', ylabel='Y / m', title='新增翼根／操纵面局部接口（红色）；质量插值不作为承力连接')
    fig.tight_layout(); fig.savefig(root/'results_analysis/structural_connections.png', dpi=150); plt.close(fig)


def modal_products(root, model, roles, rows, table, *, numerical_status):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    plt = plotting()
    index = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    node_roles, node_owners = defaultdict(set), defaultdict(set)
    for eid, e in model.elements.items():
        role, owners = roles[eid]
        for n in e.node_ids:
            node_roles[n].add(role); node_owners[n].update(owners)
    physical = sorted(node_roles)
    physical_indices = [index[n] for n in physical]
    pairs = edges(model)
    xyz = np.array([[model.nodes[n].xyz for n in pair] for pair in pairs])
    pair_indices = np.array([[index[n] for n in pair] for pair in pairs])
    low, high = xyz.reshape(-1, 3).min(0), xyz.reshape(-1, 3).max(0)
    selected = [r for r in rows if r['classification'] == 'ELASTIC'][:20]
    for row in rows:
        i = list(map(int, table.modes)).index(row['mode'])
        u = table.data[i, physical_indices, :3]
        peak = int(np.argmax(np.linalg.norm(u, axis=1))); nid = physical[peak]
        row.update(native_numerical_status=numerical_status, peak_material_grid=nid, peak_roles='; '.join(sorted(node_roles[nid])),
                   peak_components=' '.join(sorted(node_owners[nid])),
                   dominant_translation_axis='XYZ'[int(np.argmax(np.sum(u*u, axis=0)))])
        names = dict(fuselage='机身', l_wing='左主翼', r_wing='右主翼', l_m_wing='左变形翼', r_m_wing='右变形翼',
            l_tail='左尾翼', r_tail='右尾翼', l_aileron='左副翼', r_aileron='右副翼', elev='升降舵')
        component_text = '、'.join(names.get(name, name) for name in sorted(node_owners[nid]))
        row['interpretation'] = (('六维整体刚体运动；保留原生近零特征值。' if numerical_status == 'PASS' else
            '近零刚体候选；整体模态验收未通过，保留原生特征值供定位。') if row['classification'] == 'RIGID_BODY' else
            f'材料节点峰值位于{component_text}，角色{row["peak_roles"]}；平移平方范数以BASIC {row["dominant_translation_axis"]}方向为主。'
            '此定位不是有效模态质量；弯曲、扭转或局部板振动需结合振型图判断。')
        if row not in selected:
            continue
        translations = table.data[i, :, :3]
        amplitude = float(np.linalg.norm(u, axis=1).max())
        factor = .03*np.linalg.norm(high-low)/amplitude
        moved = xyz+factor*translations[pair_indices]
        fig = plt.figure(figsize=(12, 6)); axis = fig.add_subplot(111, projection='3d')
        axis.add_collection3d(Line3DCollection(xyz, colors='#999999', linewidths=.2, alpha=.3))
        colored = Line3DCollection(moved, cmap='viridis', linewidths=.55)
        colored.set_array(np.linalg.norm(translations[pair_indices], axis=2).mean(1)/amplitude)
        colored.set_clim(0, 1); axis.add_collection3d(colored)
        point = np.asarray(model.nodes[nid].xyz)+factor*translations[index[nid]]
        axis.scatter(*point, color='#c73328', s=15)
        for j, name in enumerate('xyz'):
            getattr(axis, 'set_'+name+'lim')(low[j]-.3, high[j]+.3)
        axis.set_box_aspect(np.maximum(high-low, 1)); axis.view_init(elev=23, azim=-58)
        axis.set(xlabel='X / m', ylabel='Y / m', zlabel='Z / m',
            title=('原生验收未通过，仅供定位；' if numerical_status != 'PASS' else '')+f'保留质量的无蒙皮骨架：原生模态{row["mode"]}，{row["frequency_hz"]:.6g} Hz\nMASS归一化振型 × {factor:.5g}；非实际振幅')
        fig.colorbar(colored, ax=axis, shrink=.65, pad=.1, label='材料节点平移 / 材料节点最大平移')
        path = root/f'results_analysis/mode_{row["mode"]:02d}.png'
        fig.savefig(path, dpi=150); plt.close(fig)
        row.update(image=path.name, display_factor=float(factor))
    write_csv(root/'results_analysis/modal_frequencies.csv', rows)
    fig, axis = plt.subplots(figsize=(10, 4))
    elastic = [r for r in rows if r['classification'] == 'ELASTIC']
    axis.plot([r['mode'] for r in elastic], [r['frequency_hz'] for r in elastic], '.-')
    axis.set(xlabel='原生模态编号', ylabel='频率 / Hz', title=('验收未通过，仅供定位；' if numerical_status != 'PASS' else '')+
        '无蒙皮骨架弹性模态频谱（不作为与原模型相同的门槛）')
    axis.grid(alpha=.3); fig.tight_layout(); fig.savefig(root/'results_analysis/modal_frequencies.png', dpi=150); plt.close(fig)


def publish(root, summary, model, roles, rows, table):
    analysis = root/'results_analysis'
    if summary.get('gui'):
        summary['gui'].update(mode_results_available=table is not None,
            numerical_status=summary['numerical_status'])
    if table is None:
        stale = [analysis/'modal_frequencies.csv', analysis/'modal_frequencies.png', *analysis.glob('mode_[0-9][0-9].png')]
        for path in stale:
            if path.is_file() and path.resolve().parent == analysis.resolve():
                path.unlink()
    if table is not None:
        modal_products(root, model, roles, rows, table, numerical_status=summary['numerical_status'])
    lines = ['# 保留质量的无蒙皮骨架SOL103诊断', '',
        f'流程状态：**{summary["status"]}**；数值状态：**{summary["numerical_status"]}**；用途：**DIAGNOSTIC_ONLY**。', '',
        '宽速域ASE暂停于门禁1，本次不新增SOL101／144／145、CBTPS或CBAERO。原承力蒙皮与历史结果保留。', '',
        '## 修改与质量', '',
        '全部蒙皮、13000012／13000022贯通板和机身纵向盒体附属梁移除刚度；被移除构件的质量均保留。'
        '必要尾翼贯通梁、机身框梁、13000024隔板及其他翼面腹板和翼肋保留。', '',
        f'模型数量：{summary.get("model_counts", {})}。', '',
        '| 来源角色 | 移除单元数 | 等效质量 kg |', '|---|---:|---:|']
    lines += [f'| {r["role"]} | {r["count"]} | {r["mass_kg"]:.9f} |' for r in summary.get('stiffness_changes', [])]
    for label, key in [('来源积分', 'mass_before'), ('骨架＋CONM2积分', 'mass_properties')]:
        if key in summary:
            mass = summary[key]
            lines += ['', f'{label}：质量 **{mass["mass_kg"]:.9f} kg**；质心 **{mass["cg_m"]} m**；完整质心惯量 **{mass["inertia_cg_kg_m2"]} kg·m²**。']
    lines += ['', '逐移除单元在原质量中心设置CONM2及质心惯量，按所属构件局部插值。'
        'CONM2非对角字段采用原生积惯量符号；低于MSC可表示范围1e-38的舍入积惯量置零。'
        '质量附件优先使用同一构件最近12个材料节点，必要时24／48个，避免以狭长三节点组三点重构转角。'
        '这种插值不约束支持节点彼此运动，承力连接范围不变。保留刚体质量矩不等于原壳模型完整弹性质量矩阵相同。'
        '新增GRID来自逐单元质量中心；质量点由局部插值消元，不提供弹性刚度。', '',
        '## 连接与原生检查', '',
        f'保留原有材料支撑连接 {summary.get("retained_original_connections", "未完成")} 条；新增或重建结构接口 '
        f'{summary.get("added_structural_connections", "未完成")} 条；质量附件 {summary.get("equivalent_mass_count", "未完成")} 个。', '',
        '操纵面仅选择原蒙皮公共接缝最近的骨架节点排，沿用结构锁定，不锁定整个舵面。'
        '少量局部接口使用实际梁的转角支撑；没有扩大到远处蒙皮或施加整机固支。'
        '质量附件不参与承力连通性判据。'
        '去蒙皮后的右翼原RBE3 14014797只有123平移，接口刚体运动审计发现9个可容许刚体运动。'
        '保留该RBE3及原机身四个支持节点，使用原参考点相邻的完整翼根三角形，通过三条内部相对转角MPC传递纯力偶。'
        '所有MPC仅涉及平移，避免将壳钻转当作真实传矩刚度；它们连接翼身而不约束到空间。', '',
        f'整体接口运动审计：{summary.get("relative_motion_check", "NOT_RUN")}。', '',
        f'预检：{summary["precheck_status"]}；连接检查：{summary.get("connection_checks", {})}。', '',
        f'原生任务：{summary.get("jobs", {})}。', '',
        f'Lanczos MAXSET={summary.get("lanczos_maxset")}，MSGLVL={summary.get("lanczos_diagnostic_level")}；这是块工作区／诊断设置，ND仍50、SHFSCL仍8.0。', '',
        f'搜索上限 {summary.get("modal_search_upper_hz")} Hz；无正的低频下限，目标最低50阶。'
        '同模型首次有界搜索在2.666667 Hz处计数457个根，已输出50阶最高0.1641691 Hz；'
        '当前上限按该原生频谱设置，减少无关较高根的提取。完整50阶及刚体空间仍须本次原生结果确认。', '',
        f'模态检查：{summary.get("modal", {}).get("modal_check", "NOT_RUN")}。']
    for row in summary.get('modal', {}).get('factor_warning_rows', []):
        lines += ['', f'原生4698：GRID {row["grid"]}／{row["dof"]}，BASIC坐标 {row["coordinates_m"]} m，'
            f'对角比 {row["diagonal_ratio"]:.7g}；移频矩阵分解警告保留为未解决，不能直接据此认定物理机构。']
    if summary.get('modal_data_status') == 'DIAGNOSTIC_FROM_UNACCEPTED_NATIVE':
        lines += ['', '**下列模态表与图来自未通过原生验收的输出，仅供定位；整体数值状态仍FAIL，不作有效模态交付。**']
    if summary.get('initial_native_failure'):
        lines += ['', '初次原生失败：'+summary['initial_native_failure']]
    if summary.get('error'):
        lines += ['', '**未通过原因：'+summary['error']+'**']
    lines += ['', '## 模态结果', '', '| 原生编号 | 频率 Hz | 分类 | 刚体拟合残差 | 材料峰值构件 | 解释 |', '|---:|---:|---|---:|---|---|']
    lines += [f'| {r["mode"]} | {r["frequency_hz"]:.9g} | {r["classification"]} | {r["rigid_fit_residual"]:.6g} | {r.get("peak_components", "")} | {r.get("interpretation", "")} |'
              for r in rows if r['classification'] != 'ELASTIC' or r in [x for x in rows if x['classification'] == 'ELASTIC'][:20]]
    lines += ['', '## 用途与文件', '',
        '本模型是不计蒙皮及选定内部构件刚度的质量保留诊断，不替换原静气弹或颤振基准。'
        '没有独立等效刚度验证，不能把新频率作为原承力蒙皮飞行器的准确频率，也不能由SOL103推断颤振速度。', '',
        f'GUI加载BDF：{root/"sol103/main_sol103.bdf"}；结果：{root/"sol103/main_sol103.op2"}。'
        '只有数值检查通过时作为本诊断的已验收模态；失败原生文件仅用于定位。', '',
        '振型图按标注比例放大MASS归一化振型，不是实际位移幅值。网格、模态数量和容差复核均NOT_RUN。']
    (analysis/'skinless_sol103_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))+'\n', encoding='utf-8')
    task = [f'最终采用任务：{root}\n具体算例：sol103\n用途：DIAGNOSTIC_ONLY，不替换原飞行基准\n'
        f'网格：结构骨架；不涉及气动网格或AESTOL\n状态：{summary["status"]}；数值：{summary["numerical_status"]}\n'
        f'报告：{analysis/"skinless_sol103_report.md"}\n',
        '任务引用与复用关系（来源任务／文件 → 使用任务 → 数据用途 → 本次处理状态）',
        f'{summary["sources"]["source_structure"]} → 本任务structure.bdf → 结构继承、去目标刚度并保留质量 → 只读来源／独立改模',
        f'{summary["sources"]["role_records"]} → 本任务 → 构件范围与质量所属区域 → 只读使用',
        f'{summary["sources"]["source_modal_op2"]} → 本任务来源门槛 → 原结构模态检查，不能充当新结果 → 只读核验',
        f'{root/"structure.bdf"} → sol103/main_sol103.bdf → 新骨架与等效质量输入 → 本次准备',
        'sol103/initial_mass_projection_failure：初次失败原生日志，未采用、不复用；不作为当前输入结果。',
        'sol103/root_rotation_failure、sol103/default_lanczos_failure：连接与默认提取阶段的失败日志，均不复用。',
        'sol103/wide_search_failure：无上限搜索的500个未采用根导致7340，失败、不复用。',
        'sol103/broad_window_diagnostic：2.666667 Hz上限的50阶原生诊断，近零向量／谱分离未验收，未作为有效结果复用。',
        'sol103：新模型自由—自由50阶MASS；SHFSCL=8.0，不是低频下限；无气动、配平和热预应力。',
        'results_analysis：质量等效、连接、数值检查与模态图表。其他历史任务本次未求解。',
        f'原生作业状态：{summary.get("jobs", {})}；来源保护：{summary["source_preservation_status"]}。']
    (root/'任务说明.txt').write_text('\n\n'.join(task)+'\n', encoding='utf-8')
    guide = ['本任务单位为SI。', 'analysis_summary.json：预检、原生数值、来源、质量和诊断状态，final_case=sol103。',
        'skinless_sol103_report.md：中文报告，明确诊断边界与失败原因。',
        'removed_stiffness_and_retained_mass.csv：移除刚度的构件角色、数量和保留质量（kg）。',
        'equivalent_mass_mapping.csv：每个移除单元对应CONM2／GRID／插值、坐标m、质量kg及局部支持。',
        'mass_conservation.csv：质量、质心及完整惯量张量的相对差，写卡回读后核对。',
        'structural_interface_connections.csv：新增承力接口，半径m、条件数和刚体重现残差；不包括质量附件。',
        'retained_element_roles.csv：保留材料单元与原角色。',
        '新增三条MPC为内部翼身相对转角传力，不是配平参考，不得与配平MPC一起删除。',
        'structure_before_after.png／structural_connections.png：结构和局部接口位置，图形抽样不改变原生模型。',
        'modal_frequencies.csv／png、mode_*.png：实际原生频率Hz、分类和前20阶弹性振型；未求解或失败时不虚构。']
    if table is None:
        guide[-1] = '本次没有可读取的完整模态数据，未生成频率表与振型图；不完整OP2不得作为50阶结果使用。'
    (analysis/'文件说明.txt').write_text('\n'.join(guide)+'\n', encoding='utf-8')
