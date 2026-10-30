"""Chinese report and necessary geometry/native-response products for revised plates."""

from pathlib import Path

import numpy as np

from Nastran.aerodynamic_twist import extract_twist, prepare_sections, twist_metrics
from Nastran.internal_plate_mesh import COARSE_PIDS, PLATE_PIDS
from Nastran.output_layout import plot_path, write_result_text
from Nastran.shell_thickness_results import plotting, plot_displacement, write_gui_geometry
from Nastran.sol144_results import write_csv
from Nastran.sol144_shell_wingbox import displacement_summary
from Nastran.structure_trim import derivative_contributions
from Nastran.wingbox_stiffness import read_measurements


def mesh_plot(root, before, model, pids, filename, title):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    from matplotlib.ticker import MaxNLocator
    plt = plotting()
    fig = plt.figure(figsize=(14, 3.8))
    points = []
    for i, (version, data) in enumerate((('修改前', before), ('修改后', model)), 1):
        axis = fig.add_subplot(1, 2, i, projection='3d')
        count = 0
        for pid, color in zip(pids, ['#31688e', '#d95f02', '#238b45', '#88419d', '#8c510a', '#bc3b62']):
            elements = [e for e in data.elements.values() if e.type == 'CTRIA3' and e.pid == pid]
            count += len(elements)
            chosen = elements[::max(1, len(elements)//6500)]
            faces = [np.asarray([data.nodes[n].xyz for n in e.node_ids]) for e in chosen]
            if faces:
                axis.add_collection3d(Line3DCollection([p[[0, 1, 2, 0]] for p in faces], colors=color, linewidths=.25))
                points.extend(faces)
        bounds = np.concatenate(points)
        for k, label in enumerate('xyz'):
            lo, hi = bounds[:, k].min(), bounds[:, k].max()
            getattr(axis, 'set_'+label+'lim')(lo-.02, hi+.02)
        axis.set_box_aspect(np.maximum(np.ptp(bounds, axis=0), .6))
        for a in (axis.xaxis, axis.yaxis, axis.zaxis):
            a.set_major_locator(MaxNLocator(3))
        axis.tick_params(labelsize=8, pad=1)
        axis.view_init(elev=26, azim=-65)
        axis.set(xlabel='X / m', ylabel='Y / m', zlabel='Z / m', title=f'{version}：{count:,}个三角形')
    fig.suptitle(title+'（仅抽样显示网格线，数量按完整模型统计）')
    fig.tight_layout()
    fig.savefig(plot_path(root/'results_analysis'/filename), dpi=170, bbox_inches='tight')
    plt.close(fig)


def publish_geometry(root, summary, before, model):
    analysis = root/'results_analysis'
    write_gui_geometry(root, title='MA37 revised internal plates GUI geometry only')
    summary['gui'] = dict(geometry=str(root/'gui_geometry.bdf'), modal_op2=str(root/'sol103/main_sol103.op2'),
        trim_op2=str(root/'mesh_7296/main_sol144.op2'),
        trim_usage='ACCEPTED' if summary['numerical_status'] == 'PASS' else 'DIAGNOSTIC_ONLY')
    write_mass(root, summary)
    mesh_plot(root, before, model, PLATE_PIDS, 'central_plate_mesh.png', '承力盒取消上下双层和侧壁，重建单层中面板')
    mesh_plot(root, before, model, COARSE_PIDS, 'wing_internal_mesh.png', '六类内部腹板／翼肋网格对照，实际构件保留')


def write_mass(root, summary):
    masses = [dict(version=v, **mass) for v, mass in
              (('SOURCE_THICKNESS_REVISED', summary['mass_before']), ('INTERNAL_PLATE_REVISED', summary['mass_properties']))]
    if summary.get('modal', {}).get('native_mass_properties'):
        masses.append(dict(version='REVISED_NATIVE_SOL103', **summary['modal']['native_mass_properties']))
    write_csv(root/'results_analysis/structure_mass_comparison.csv', masses)


def publish_results(root, summary, before, model, roles, modes, case, aero):
    analysis = root/'results_analysis'
    write_mass(root, summary)
    summary['gui']['trim_usage'] = 'ACCEPTED' if summary['numerical_status'] == 'PASS' else 'DIAGNOSTIC_ONLY'
    if case is not None:
        def tagged(rows):
            return [dict(row, case='mesh_7296', numerical_status=summary['numerical_status'], adoption_status=summary['adoption_status']) for row in rows]
        summary['displacement'] = displacement_summary(case, model, aero)
        for name, rows in (
            ('native_displacement_summary.csv', [summary['displacement']]),
            ('trim_solution_summary.csv', list(case['trim'].values())),
            ('sol144_aerodynamic_coefficients.csv', case['coefficients']),
            ('sol144_aerodynamic_forces.csv', case['loads']),
            ('native_balance.csv', [case['balance']]), ('reference_motion.csv', [case['reference']])):
            write_csv(analysis/name, tagged(rows))
        contributions = derivative_contributions(case, 'internal_plate_revised')
        if any(r.get('status') == 'FAIL' for r in contributions):
            raise ValueError('Native elastic load reconstruction failed.')
        write_csv(analysis/'elastic_increment_contributions.csv', tagged(contributions))
        layout = Path(summary['sources']['role_records']).parent/'wing_skeleton_summary.csv'
        measurements = read_measurements(model, layout, roles)
        sections = prepare_sections(model, measurements)
        table = next(iter(case['displacements'].values()))
        response = extract_twist(model, table, sections, variant='internal_plate_revised', case='mesh_7296')
        write_csv(analysis/'wing_relative_deformation.csv', tagged(response))
        summary['wing_response'] = twist_metrics(response)
        diagnostic = summary['adoption_status'] != 'ADOPTED'
        plot_displacement(root, model, table, diagnostic=diagnostic)
        plt = plotting()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for side, label in (('left', '左翼'), ('right', '右翼')):
            selected = sorted((r for r in response if r['side'] == side and r['chord_definition'] == 'COMPLETE_WING_CHORD'),
                              key=lambda r: abs(r['y_m']))
            x = [abs(r['y_m']) for r in selected]
            axes[0].plot(x, [1000*r['relative_section_heave_m'] for r in selected], label=label)
            axes[1].plot(x, [r['relative_twist_deg'] for r in selected], label=label)
        for axis, label in zip(axes, ['翼根相对挠度 / mm', '翼根相对弦线转角 / °']):
            axis.set(xlabel='绝对展向坐标 |Y| / m', ylabel=label)
            axis.grid(alpha=.25)
            axis.legend()
        fig.suptitle('内部板修订：30 km、Ma4、10°'+('（诊断用，未采用）' if diagnostic else ''))
        fig.tight_layout()
        fig.savefig(plot_path(analysis/'wing_relative_deformation.png'), dpi=160)
        plt.close(fig)
    write_report(root, summary, modes)


def write_report(root, summary, modes):
    lines = ['# 内部承力板单层化、减网格及整机模态／10°配平', '',
        f'流程状态：**{summary["status"]}**；数值状态：**{summary["numerical_status"]}**；采用状态：**{summary["adoption_status"]}**。', '',
        '结构来源为24.765 t厚度修订模型。来源SOL103通过；来源SOL144的载荷ε略超旧门槛，仅作为历史诊断，'
        '本次不复用其模态或配平解代替新模型求解。', '',
        'PSHELL 13000012与13000022按原上下表面配对重建随中面起伏的4 mm单层板，取消上下双层和侧壁，'
        '保留膜内及弯曲能力；这是结构设计改变。其余六类腹板／翼肋仅减网格，是离散简化。'
        '全部蒙皮、13000024隔板、材料及梁截面／偏置／节点保持原状。不补回取消板面的质量。']
    if summary.get('error'):
        lines += ['', '**未通过原因：** '+summary['error'], '失败结果不作为采用解；已有完整有限数值仅用于诊断。']
    if summary.get('mesh_changes'):
        lines += ['', '## 板面与网格', '', '| PSHELL | 处理 | 原单元数 | 新单元数 | 原面积/m² | 新面积/m² |', '|---|---|---:|---:|---:|---:|']
        lines += [f'| {r["pid"]} | {r["treatment"]} | {r["before_elements"]} | {r["after_elements"]} | '
                  f'{r["before_area_m2"]:.8g} | {r["after_area_m2"]:.8g} |' for r in summary['mesh_changes']]
        coarse = [r for r in summary['mesh_changes'] if r['treatment'] == 'COPLANAR_COARSENING']
        old, new = sum(r['before_elements'] for r in coarse), sum(r['after_elements'] for r in coarse)
        lines += ['', f'六类内部板共{old:,} → {new:,}个单元，减少{100*(1-new/old):.3f}%。'
            '约50%为目标，原连接节点、几何边界和网格质量限制优先；未达到目标的区域及原因见数量表。',
            '偏置接口的局部RBE3仅采用原材料接口节点；原蒙皮耦合继承原RBE3支持分支。'
            '未增加刚性连接区或扩大蒙皮约束，检查依赖环、从属自由度、运动基秩及写卡回读。',
            f'新增／重映射局部插值连接：{summary["interpolation_connections"]}。',
            '上下板面投影不重合时沿同一原轮廓进行最近边缘配对；最大配对距离及接口投影合并位移见逐属性表。'
            '先求原生三角面投影并集、再以1e-6 m量化轮廓，避免逐三角形量化产生虚假微孔。'
            '按来源2e-5 m接口精度整理新中面轮廓和投影点，保留真实洞口；原蒙皮、隔板和梁节点不做此处理。',
            '新中面板允许沿原轮廓细分边界，投影接口显式插入二维约束线段；'
            '二维及三维形状因子（最长边平方／二倍面积）上限100，用于阻止数值薄片。'
            '粗化板共享边界仍保持。原生警告和失败检查未放宽，未提高MAXRATIO或使用BAILOUT。',
            '![承力盒中面板](central_plate_mesh.png)', '![内部板网格](wing_internal_mesh.png)']
        for row in summary['mesh_changes']:
            if row['treatment'] == 'SINGLE_MIDSURFACE':
                lines += [f'PSHELL {row["pid"]}：上下边缘最大投影配对距离'
                    f'{1000*row["maximum_pairing_projection_gap_m"]:.6f} mm；原成对接口投影合并最大位移'
                    f'{1000*row["maximum_paired_joint_xy_shift_m"]:.6f} mm。'
                    '不重合边缘采用同一原轮廓内的局部最近边缘配对，属于本次中面几何构造口径。']
    if summary.get('mass_properties'):
        old, new = summary['mass_before'], summary['mass_properties']
        lines += ['', '## 质量与模态', '', f'材料积分质量：{old["mass_kg"]:.6f} → **{new["mass_kg"]:.6f} kg**。',
            f'新质心BASIC XYZ（m）：{new["cg_m"]}。原生GRDPNT及惯量口径另列于质量表。']
    lines += ['', 'SOL103状态：'+str(summary.get('modal_status', 'NOT_RUN'))+'。',
        '自由—自由提取50阶，区分六阶刚体与44阶弹性，检查六维刚体空间及频谱间隔。'
        '前20阶弹性振型按实际响应解释；局部振型不自动判失败，不用旧频率或MAC作为验收目标。'
        '图为归一化振型乘显示比例，不是实际振动幅值。']
    elastic = [r for r in modes if r['classification'] == 'ELASTIC']
    if elastic:
        lines += ['', f'44阶弹性频率范围：**{elastic[0]["frequency_hz"]:.7g}～{elastic[-1]["frequency_hz"]:.7g} Hz**。', '',
            '| 弹性阶次 | 原生模态 | Hz | 解释 |', '|---:|---:|---:|---|']
        lines += [f'| {i} | {r["mode"]} | {r["frequency_hz"]:.7g} | {r.get("interpretation", "")} |' for i, r in enumerate(elastic[:20], 1)]
        for row in elastic[:20]:
            if row.get('image'):
                lines += ['', f'![原生模态{row["mode"]}]({row["image"]})']
    lines += ['', '## 固定10°攻角SOL144', '',
        'Ma=4，高度30 km，ρ=0.01801 kg/m³，a=301.8057 m/s，V=1207.2228 m/s，q=13123.768934 Pa。'
        '九个CAERO/ZONA51升力面、7296个box，忽略机身气动力；不读取CBAERO压力或旧刚性数据库。',
        '固定攻角10°、PITCH／URDD5=0，ELEV与URDD3自由，不增加1g条件。'
        '按新质心重建机身面积平均参考，保留两点竖向SUPORT及升沉、俯仰释放。',
        'AESTOL=1e-8；独立载荷ε上限明确放宽为1e-5。其他原生完成、完整性、有限性、质量、平衡和MPC检查保留。'
        '数值检查尺度不是物理简化误差界；本次没有证明单层化或减网格的物理误差足够小。']
    if summary.get('trim_state'):
        trim = summary['trim_state']
        lines += ['', f'舵偏：**{float(trim["ELEV"]["value_deg"]):.8f}°**；{summary["elevator_status"]}（±30°，不截断）。',
            f'原生URDD3：**{float(trim["URDD3"]["value"]):.9g}**；BASIC向上载荷因子：'
            f'**{float(trim["URDD3"]["normal_load_factor"]):.9g}**。',
            f'最大原生平移：**{1000*summary["displacement"]["max_native_translation_m"]:.6f} mm**，'
            f'GRID {summary["displacement"]["peak_grid"]}。',
            '刚性、弹性增量、总量及攻角／惯性／舵偏贡献见结果表；翼根相对挠度与扭转扣除同侧参考运动。',
            '![原生位移](native_displacement.png)', '![翼根相对响应](wing_relative_deformation.png)', '',
            '| 数值检查 | 值 | 上限 | 状态 |', '|---|---|---|---|']
        lines += [f'| {r["check"]} | {r["value"]} | {r["limit"]} | {r["status"]} |' for r in summary['iteration_checks']]
    lines += ['', '## 文件与使用', '',
        f'最终候选算例：`mesh_7296`；目录：`{root/"mesh_7296"}`。验收通过后才标为采用。',
        f'GUI几何：`{root/"gui_geometry.bdf"}`；模态：`{root/"sol103/main_sol103.op2"}`；'
        f'配平：`{root/"mesh_7296/main_sol144.op2"}`。原生main BDF也可直接加载。',
        '网格／容差／模态数量复核均NOT_RUN。仅运行必要SOL103和SOL144，不运行SOL101／145、CBTPS／CBAERO。'
        '原1g及既有颤振任务继续保留，本次不切换这些历史工况。']
    write_result_text(root/'results_analysis/internal_plate_revision_report.md', '\n'.join(lines)+'\n', encoding='utf-8')
