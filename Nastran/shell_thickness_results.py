"""Necessary tables, plots and Chinese report for the thickness-revised model."""

from pathlib import Path

import numpy as np

from Nastran.aerodynamic_twist import extract_twist, prepare_sections, twist_metrics
from Nastran.output_layout import plot_path, write_result_text
from Nastran.sol103_shell_wingbox import plot_modes
from Nastran.sol144_results import write_csv
from Nastran.sol144_shell_wingbox import displacement_summary
from Nastran.structure_trim import derivative_contributions
from Nastran.wingbox_stiffness import read_measurements


GROUP_NAMES = dict(fuselage_skin='机身蒙皮 2 mm', lifting_surface_skin='全部翼面蒙皮 1.5 mm',
                  spar_web='翼面梁腹板 2 mm', rib_panel='翼面翼肋 1.2 mm')


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def write_gui_geometry(root, title='MA37 thickness revised GUI geometry only'):
    # A display deck is not a SOL101 analysis job and must not register as one.
    write_result_text(root/'gui_geometry.bdf',
        f"SOL 101\nCEND\nTITLE = {title}\nECHO = NONE\n"
        "BEGIN BULK\nINCLUDE 'structure.bdf'\nENDDATA\n", encoding='ascii')


def publish_modes(root, model, table, rows, roles, variant='thickness_revised'):
    selected = [r for r in rows if r['classification'] == 'ELASTIC'][:20]
    internal_peaks = {r['peak_grid'] for r in selected if r.get('peak_component') == 'INTERNAL_OR_REFERENCE'}
    locations = {n: set() for n in internal_peaks}
    for eid, (role, owners) in roles.items():
        if eid in model.elements:
            for nid in internal_peaks.intersection(model.elements[eid].node_ids):
                locations[nid].add((' '.join(owners), role))
    for row in selected:
        if row['peak_grid'] in locations:
            detail = '; '.join(f'{owner}: {role}' for owner, role in sorted(locations[row['peak_grid']]))
            row['peak_internal_roles'] = detail
            row['interpretation'] += ' 内部峰值归属：'+detail+'；表面振型解释仅描述蒙皮响应。'
    figures = plot_modes(model, table, selected, root/'results_analysis', variant, mode_count=20)
    for row, figure in zip(selected, figures):
        row.update(image=Path(figure['image']).name, display_factor=figure['display_factor'])
    write_csv(root/'results_analysis/modal_frequencies.csv', rows)


def plot_thickness(root, model, roles):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.patches import Patch
    from Nastran.shell_thickness_revision import thickness_group
    groups = {g: [] for g in [*GROUP_NAMES, None]}
    for element in model.elements.values():
        if element.type == 'CTRIA3':
            groups[thickness_group(element, roles)].append(element)
    plt = plotting()
    fig = plt.figure(figsize=(12, 7))
    axis = fig.add_subplot(111, projection='3d')
    colors = ['#4878b5', '#f19a38', '#5baf72', '#cb6073', '#c6c6c6']
    for (group, elements), color in zip(groups.items(), colors):
        shown = elements[::max(1, len(elements)//7000)]
        faces = [[model.nodes[n].xyz for n in e.node_ids] for e in shown]
        axis.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors='none', alpha=.65))
    xyz = np.array([n.xyz for n in model.nodes.values()])
    for i, label in enumerate('XYZ'):
        getattr(axis, 'set_'+label.lower()+'lim')(xyz[:, i].min(), xyz[:, i].max())
    axis.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1.))
    axis.view_init(elev=27, azim=-55)
    axis.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)',
             title='厚度修订范围（图形抽样显示，原生网格及连接不变）')
    handles = [Patch(color=c, label=GROUP_NAMES.get(g, '保留原厚度的机身内部板'))
               for g, c in zip(groups, colors)]
    axis.legend(handles=handles, loc='upper left', fontsize=9)
    fig.tight_layout()
    fig.savefig(plot_path(root/'results_analysis/thickness_regions.png'), dpi=160)
    plt.close(fig)


def publish_results(root, summary, before, model, roles, modal_rows, case, aero):
    analysis = root/'results_analysis'
    masses = [dict(version=v, **m) for v, m in
              (('BEFORE_MATERIAL', summary['mass_before']), ('REVISED_MATERIAL', summary['mass_properties']))]
    if summary.get('modal', {}).get('native_mass_properties'):
        masses.append(dict(version='REVISED_NATIVE_SOL103', **summary['modal']['native_mass_properties']))
    write_csv(analysis/'structure_mass_comparison.csv', masses)
    plot_thickness(root, before, roles)
    plt = plotting()
    fig, axis = plt.subplots(figsize=(6, 4))
    values = [summary['mass_before']['mass_kg']/1000., summary['mass_properties']['mass_kg']/1000.]
    axis.bar(['修改前', '壳厚修订'], values, color=['#879aaa', '#4878b5'])
    for x, value in enumerate(values):
        axis.text(x, value+.2, f'{value:.4f} t', ha='center')
    axis.set(ylabel='材料自重 / t', title='质量对照（不补足旧目标总质量）', ylim=(0, max(values)*1.15))
    fig.tight_layout()
    fig.savefig(plot_path(analysis/'mass_comparison.png'), dpi=160)
    plt.close(fig)
    write_gui_geometry(root)
    summary['gui'] = dict(geometry=str(root/'gui_geometry.bdf'),
        modal_op2=str(root/'sol103/main_sol103.op2'), trim_op2=str(root/'mesh_7296/main_sol144.op2'),
        trim_usage='ACCEPTED' if summary['numerical_status'] == 'PASS' else 'DIAGNOSTIC_ONLY')
    if case is not None:
        def tagged(rows):
            return [dict(row, case='mesh_7296', numerical_status=summary['numerical_status'],
                         adoption_status=summary['adoption_status']) for row in rows]
        displacement = displacement_summary(case, model, aero)
        summary['displacement'] = displacement
        write_csv(analysis/'native_displacement_summary.csv', tagged([displacement]))
        write_csv(analysis/'trim_solution_summary.csv', tagged(list(case['trim'].values())))
        write_csv(analysis/'sol144_aerodynamic_coefficients.csv', tagged(case['coefficients']))
        write_csv(analysis/'sol144_aerodynamic_forces.csv', tagged(case['loads']))
        contributions = derivative_contributions(case, 'thickness_revised')
        if any(r.get('status') == 'FAIL' for r in contributions):
            raise ValueError('Native elastic load reconstruction failed.')
        write_csv(analysis/'elastic_increment_contributions.csv', tagged(contributions))
        layout = Path(summary['sources']['role_records']).parent/'wing_skeleton_summary.csv'
        measurements = read_measurements(model, layout, roles)
        sections = prepare_sections(model, measurements)
        table = next(iter(case['displacements'].values()))
        twist = extract_twist(model, table, sections, variant='thickness_revised', case='mesh_7296')
        write_csv(analysis/'wing_relative_deformation.csv', tagged(twist))
        summary['wing_response'] = twist_metrics(twist)
        write_csv(analysis/'native_balance.csv', tagged([case['balance']]))
        write_csv(analysis/'reference_motion.csv', tagged([case['reference']]))
        diagnostic = summary['adoption_status'] != 'ADOPTED'
        plot_displacement(root, model, table, diagnostic=diagnostic)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for side, label in (('left', '左翼'), ('right', '右翼')):
            selected = sorted((r for r in twist if r['side'] == side and
                              r['chord_definition'] == 'COMPLETE_WING_CHORD'), key=lambda r: abs(r['y_m']))
            x = [abs(r['y_m']) for r in selected]
            axes[0].plot(x, [1000*r['relative_section_heave_m'] for r in selected], label=label)
            axes[1].plot(x, [r['relative_twist_deg'] for r in selected], label=label)
        for axis, label in zip(axes, ['翼根相对挠度 / mm', '翼根相对弦线转角 / °']):
            axis.set(xlabel='绝对展向坐标 |Y| / m', ylabel=label)
            axis.grid(alpha=.25)
            axis.legend()
        fig.suptitle('Ma4 / 30 km / 攻角10°：扣除同侧翼根参考运动'+('（诊断用，未采用）' if diagnostic else ''))
        fig.tight_layout()
        fig.savefig(plot_path(analysis/'wing_relative_deformation.png'), dpi=160)
        plt.close(fig)
    write_report(root, summary, modal_rows)


def plot_displacement(root, model, table, *, diagnostic=False):
    plt = plotting()
    ids = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    skin = sorted({n for e in model.elements.values() if e.type == 'CTRIA3' and 1 <= e.pid <= 10
                   for n in e.node_ids})
    xyz = np.array([model.nodes[n].xyz for n in skin])
    displacement = np.array([table.data[0, ids[n], :3] for n in skin])
    moved = xyz+displacement
    fig = plt.figure(figsize=(11, 6))
    axis = fig.add_subplot(111, projection='3d')
    dots = axis.scatter(*moved.T, c=1000*np.linalg.norm(displacement, axis=1), cmap='viridis', s=2)
    axis.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1.))
    axis.view_init(elev=25, azim=-60)
    axis.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)',
        title='Ma4 / 30 km / 攻角10°：原生位移（坐标显示比例 ×1）'+('；诊断用，未采用' if diagnostic else ''))
    fig.colorbar(dots, ax=axis, label='实际平移合量 / mm', shrink=.65)
    fig.tight_layout()
    fig.savefig(plot_path(root/'results_analysis/native_displacement.png'), dpi=160)
    plt.close(fig)


def write_report(root, summary, modes):
    lines = ['# 壳厚修订整机：自由模态与10°静气弹配平', '',
        f'流程状态：**{summary["status"]}**；原生数值状态：**{summary["numerical_status"]}**；'
        f'采用状态：**{summary["adoption_status"]}**。', '',
        '当前任务仅改变已确认角色的PSHELL厚度及应力恢复位置；材料、梁截面与偏置、节点、连接、'
        '壳中面和拓扑保持原值。机身内部贯通承力板、纵向承力盒和隔框保持原厚度。', '',
        '最终选择算例为 `mesh_7296`，数值验收通过后采用；原1g与既有颤振结果属于修改前厚度版本，'
        '本次不重新计算这些历史工况。']
    if summary.get('error'):
        lines += ['', '**未通过原因：** '+summary['error'],
            '未通过验收的配平不作为最终采用解；完整、有限的原生数值及下列图表仅用于诊断。']
    if summary.get('mass_properties'):
        old, new = summary['mass_before'], summary['mass_properties']
        lines += ['', '## 厚度与质量', '', '| 对象 | 修改壳单元数 | 新厚度 |', '|---|---:|---:|']
        thicknesses = {r['group']: r['thickness_m'] for r in summary['thickness_changes']}
        lines += [f'| {GROUP_NAMES[g]} | {n:,} | {thicknesses[g]*1000:g} mm |'
                  for g, n in summary['thickness_counts'].items()]
        lines += ['', f'共修改{summary["modified_shell_count"]:,}个壳单元；其余{summary["unchanged_shell_count"]:,}个壳单元厚度保留。',
            f'积分质量：{old["mass_kg"]:.6f} → **{new["mass_kg"]:.6f} kg**；'
            f'减重{old["mass_kg"]-new["mass_kg"]:.6f} kg（{100*(1-new["mass_kg"]/old["mass_kg"]):.3f}%）。',
            f'新质心 BASIC XYZ（m）：{new["cg_m"]}。惯量沿既有材料体积分及原生GRDPNT口径分别记录。',
            '![厚度分区](thickness_regions.png)', '![质量对照](mass_comparison.png)']
    lines += ['', '## 自由—自由SOL103', '',
        '本次模态验收状态：'+str(summary.get('modal_status', 'NOT_RUN'))+'。',
        '提取50阶，区分六阶刚体与44阶弹性；检查物理六维刚体空间、频谱间隔、异常特征值、完整性与质量。'
        '前20阶弹性模态按整机实际模态解释，不以旧频率或MAC作验收目标。振型图为质量归一化振型乘显示比例，'
        '不是实际振动幅值。局部形态是检查线索，不自动等于断连或机构。'
        '形态解释依据表面平移、弦向变化和峰值位置；内部构件峰值单列角色与所属部件，蒙皮颜色很弱不等于无内部运动。']
    elastic = [r for r in modes if r['classification'] == 'ELASTIC']
    if elastic:
        lines += ['', f'44阶弹性频率范围：**{elastic[0]["frequency_hz"]:.7g}～{elastic[-1]["frequency_hz"]:.7g} Hz**。', '',
            '| 弹性阶次 | 原生模态 | 频率/Hz | 形态解释 |', '|---:|---:|---:|---|']
        lines += [f'| {i} | {r["mode"]} | {r["frequency_hz"]:.7g} | {r.get("interpretation", "")} |'
                  for i, r in enumerate(elastic[:20], 1)]
        for row in elastic[:20]:
            if row.get('image'):
                lines += ['', f'![原生模态{row["mode"]}，{row["frequency_hz"]:.5g} Hz]({row["image"]})']
    lines += ['', '## 固定10°攻角SOL144', '',
        '原生作业结束状态：'+str(summary.get('jobs', {}).get('mesh_7296', {}).get('native_completion_status', 'NOT_RUN'))+
        '；整体数值验收：'+str(summary['numerical_status'])+'。',
        'Ma=4，高度30 km，ρ=0.01801 kg/m³，a=301.8057 m/s，V=1207.2228 m/s，q=13123.768934 Pa。'
        '九个CAERO/ZONA51升力面、7296个box，忽略机身气动力和厚度效应；不读取CBAERO压力及旧刚性数据库。',
        '固定攻角10°、PITCH=0、URDD5=0，自由求解ELEV与URDD3；不增加1g条件。'
        '按新质心重建机身面积加权平均四条MPC，保留原两点竖向SUPORT，释放纯升沉和俯仰。']
    if summary.get('trim_state'):
        trim = summary['trim_state']
        raw = float(trim['URDD3']['value'])
        lines += ['', f'舵偏：**{float(trim["ELEV"]["value_deg"]):.8f}°**；舵限状态：**{summary["elevator_status"]}**（±30°，不截断）。',
            f'原生URDD3：**{raw:.9g}**；BASIC向上法向载荷因子：**{float(trim["URDD3"]["normal_load_factor"]):.9g}**。',
            f'最大原生平移：**{1000*summary["displacement"]["max_native_translation_m"]:.6f} mm**；'
            f'GRID {summary["displacement"]["peak_grid"]}。',
            f'原生MPC最大残差：{summary["native_reference"]["max_mpc_residual_m"]:.5g} m；'
            f'OP2舍入尺度：{summary["native_reference"]["max_mpc_rounding_bound_m"]:.5g} m。',
            '刚性、弹性增量与总载荷／系数见CSV；增量按攻角、惯性及舵偏贡献拆解。'
            '翼根相对挠度／扭转采用上下蒙皮交线中点定义弦线，剔除同侧翼根参考运动。',
            '![原生位移](native_displacement.png)',
            '![翼根相对响应](wing_relative_deformation.png)']
        if summary.get('iteration_checks'):
            lines += ['', '| 原生数值检查 | 数值 | 标准 | 状态 |', '|---|---|---|---|']
            lines += [f'| {r["check"]} | {r["value"]} | {r["limit"]} | {r["status"]} |'
                      for r in summary['iteration_checks']]
            metrics = {r['check']: r for r in summary['iteration_checks']}
            if 'requested_iteration_tolerance' in metrics and 'static_aeroelastic_equation_residual' in metrics:
                requested = metrics['requested_iteration_tolerance']
                load = metrics['static_aeroelastic_equation_residual']
                lines += ['', f'原生相对迭代MAX. ERROR为{requested["value"]:.7g}，'
                    f'AESTOL标准为{requested["limit"]:.7g}；独立MAXIMUM LOAD EPSILON为{load["value"]:.7g}，'
                    f'沿用的验收标准为{load["limit"]:.7g}。两项分别判断，不用其中一项通过替代另一项。']
    lines += ['', '## 计算边界与文件', '',
        '网格验证：NOT_RUN；容差复核：NOT_RUN；模态数量复核：NOT_RUN。AESTOL=1e-8。'
        '本次未运行SOL101、SOL145、CBTPS或CBAERO。',
        f'最终算例目录：`{root/"mesh_7296"}`。',
        f'GUI几何：`{root/"gui_geometry.bdf"}`；模态：`{root/"sol103/main_sol103.op2"}`；'
        f'配平：`{root/"mesh_7296/main_sol144.op2"}`。',
        'SOL103通过后可加载模态OP2。未通过配平验收的OP2仅用于诊断显示，不作为采用解；原生输入也可直接加载对应main BDF。']
    write_result_text(root/'results_analysis/thickness_revision_report.md', '\n'.join(lines)+'\n', encoding='utf-8')
