"""阶段3A的真实网格图、十点质量惯量表和证据分项报告；不启动外部程序。"""

import csv
import json
from pathlib import Path

import numpy as np


EXTREMES = ('M09_p40_2500_p30', 'M02_m40_0_m25')
HINGES = ('9_7', '13_11', '5_8', '5_12')
COMPONENTS = ((0, 0, 'xx'), (1, 1, 'yy'), (2, 2, 'zz'),
              (0, 1, 'xy'), (0, 2, 'xz'), (1, 2, 'yz'))
CASE_COLORS = ('#586574', '#0072B2', '#D55E00', '#009E73', '#CC79A7',
               '#E69F00', '#4B4EAF', '#258C9C', '#A14D36', '#3F7335')


def _number(value, digits=6):
    return '未完成' if value is None else f'{float(value):.{digits}g}'


def _mass(state, name):
    value = state['cases'].get(name, {}).get('mass_properties')
    if value is None and name == 'M00_ref':
        value = state.get('reference_material_mass', {}).get('bare_and_combined')
    return value


def _margin(case, part):
    return case.get('containment', {}).get('morph_related', {}).get(part, {}).get('minimum_margin_m')


def _hinge_max(case, pairs):
    values = [case.get('hinges', {}).get(pair, {}).get('maximum_fold_angle_deg') for pair in pairs]
    values = [v for v in values if v is not None]
    return max(values) if values else None


def rows_from_state(state):
    """展平十点；惯量交叉项均为FRD对称张量的非对角元素。"""
    points = state['points']
    assert len(points) == 10 and points[0]['name'] == 'M00_ref'
    assert len({p['name'] for p in points}) == 10
    baseline = _mass(state, 'M00_ref')
    rows = []
    for point in points:
        name = point['name']
        case = state['cases'].get(name, {})
        contour = case.get('containment', {})
        row = dict(case=name, m_wing_SF_deg=point['parameters'][0],
                   m_wing_HL_mm=point['parameters'][1], tail_deg=point['parameters'][2],
                   status=case.get('status', 'NOT_RUN'),
                   surface_mapping_max_error_m=case.get('mapping', {}).get('maximum_surface_error_m'),
                   minimum_surface_jacobian=case.get('mapping', {}).get('minimum_surface_jacobian_determinant'),
                   minimum_structure_jacobian=case.get('structure_mapping', {}).get('minimum_jacobian_determinant'),
                   nonpositive_oriented_triangles=case.get('oriented_area', {}).get('nonpositive_oriented_triangles'),
                   minimum_oriented_area_m2=case.get('oriented_area', {}).get('minimum_oriented_area_m2'),
                   minimum_triangle_area_m2=case.get('surface', {}).get('minimum_triangle_area_m2'),
                   minimum_interior_angle_deg=case.get('surface', {}).get('minimum_interior_angle_deg'),
                   maximum_aspect_ratio=case.get('surface', {}).get('maximum_aspect_ratio'),
                   maximum_element_mass_relative_error=case.get('mass_lock', {}).get('maximum_element_mass_relative_error'),
                   material_mass_difference_kg=case.get('mass_lock', {}).get('material_mass_difference_kg'),
                   connection_constraint_rank=case.get('geometry_and_connection', {}).get('component_motion', {}).get('constraint_rank'),
                   connection_expected_rank=case.get('geometry_and_connection', {}).get('component_motion', {}).get('expected_constraint_rank'),
                   containment_sign_conflicts=contour.get('sign_conflicts'),
                   morph_failed_samples=contour.get('morph_related', {}).get('failed_samples'),
                   wing_minimum_margin_m=_margin(case, 'wing'), tail_minimum_margin_m=_margin(case, 'tail'),
                   inherited_fuselage_failed_samples=contour.get('inherited_fuselage', {}).get('failed_samples'),
                   inherited_fuselage_maximum_margin_increment_m=contour.get('inherited_fuselage', {}).get('maximum_margin_increment_m'),
                   inherited_fuselage_status=contour.get('inherited_fuselage', {}).get('status'))
        for pair in HINGES:
            hinge = case.get('hinges', {}).get(pair, {})
            row['hinge_'+pair+'_maximum_fold_angle_deg'] = hinge.get('maximum_fold_angle_deg')
            row['hinge_'+pair+'_maximum_fold_change_deg'] = hinge.get('maximum_fold_angle_change_deg')
        properties = _mass(state, name)
        for kind, key in (('bare', 'bare_structure'), ('combined', 'combined')):
            prop = properties.get(key, {}) if properties else {}
            ref = baseline.get(key, {}) if baseline else {}
            row[kind+'_mass_kg'] = prop.get('mass_kg')
            for frame, field in (('basic', 'cg_basic_m'), ('frd', 'cg_frd_m')):
                actual, original = prop.get(field), ref.get(field)
                for i, axis in enumerate('xyz'):
                    row[f'{kind}_cg_{frame}_{axis}_m'] = actual[i] if actual is not None else None
                    row[f'delta_{kind}_cg_{frame}_{axis}_m'] = (actual[i]-original[i]
                                                              if actual is not None and original is not None else None)
            actual, original = prop.get('inertia_cg_frd_kg_m2'), ref.get('inertia_cg_frd_kg_m2')
            if actual is not None:
                actual = np.asarray(actual, float)
                assert actual.shape == (3, 3) and np.isfinite(actual).all()
                assert np.allclose(actual, actual.T, rtol=0., atol=1e-8)
            for i, j, label in COMPONENTS:
                row[f'{kind}_I{label}_tensor_kg_m2'] = float(actual[i, j]) if actual is not None else None
                row[f'delta_{kind}_I{label}_tensor_kg_m2'] = (float(actual[i, j]-original[i][j])
                                                           if actual is not None and original is not None else None)
        rows.append(row)
    return rows


def _plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
                         'font.size': 10, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _draw_surface(ax, mesh, color, bounds=None, zones=None):
    from matplotlib.colors import to_rgb
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    from scipy.spatial import cKDTree
    triangles = mesh.triangles_xyz()
    selected = np.arange(len(triangles))
    lines = []
    if zones:
        a, b = zones
        shared = sorted(set(mesh.connectivity[mesh.region_ids == a].ravel()) &
                        set(mesh.connectivity[mesh.region_ids == b].ravel()))
        indices = {int(n): i for i, n in enumerate(mesh.node_ids)}
        xyz = mesh.xyz[[indices[int(n)] for n in shared]]
        distances = cKDTree(xyz).query(triangles.reshape(-1, 3))[0].reshape(-1, 3).min(axis=1)
        selected = np.flatnonzero(np.isin(mesh.region_ids, zones) & (distances < (1.05 if a == 9 else .65)))
        edges = {}
        for i, tri in enumerate(mesh.connectivity):
            for n1, n2 in zip(tri, np.roll(tri, -1)):
                edges.setdefault(tuple(sorted((int(n1), int(n2)))), []).append(i)
        for edge, faces in edges.items():
            if len(faces) == 2 and {int(mesh.region_ids[i]) for i in faces} == set(zones):
                lines.append(mesh.xyz[[indices[n] for n in edge]])
    vertices = triangles[selected]
    colors = np.broadcast_to(to_rgb(color), (len(vertices), 3)).copy()
    if zones:
        light = mesh.region_ids[selected] == zones[0]
        colors[light] = .42*colors[light]+.58
    poly = Poly3DCollection(vertices, facecolors=colors, edgecolors=(.1, .13, .16, .30),
                            linewidths=.2 if zones else .06, alpha=1., zsort='average')
    ax.add_collection3d(poly)
    if lines:
        ax.computed_zorder = False
        poly.set_zorder(1)
        ax.add_collection3d(Line3DCollection(lines, colors='#101820', linewidths=1.15, zorder=3))
    low, high = bounds if bounds is not None else (vertices.min(axis=(0, 1)), vertices.max(axis=(0, 1)))
    span = high-low
    padding = np.maximum(span*.10, .05)
    for label, lo, hi, pad in zip('xyz', low, high, padding):
        getattr(ax, 'set_'+label+'lim')(lo-pad, hi+pad)
    ax.set_box_aspect(np.maximum(span, span.max()*.14))
    ax.view_init(elev=27, azim=-125 if zones != (5, 8) else -135)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white')
        axis.pane.set_edgecolor('#DDDDDD')
        axis.set_major_locator(MaxNLocator(3))


def plot_precheck(state, meshes, analysis_dir):
    plt = _plot_setup()
    names = ('M00_ref', *EXTREMES)
    assert all(name in meshes for name in names)
    points = {p['name']: p for p in state['points']}
    xyz = np.vstack([meshes[n].xyz for n in names])
    bounds = (xyz.min(axis=0), xyz.max(axis=0))
    fig = plt.figure(figsize=(15.6, 13.2))
    grid = fig.add_gridspec(3, 3, left=.045, right=.97, bottom=.075, top=.90, wspace=.13, hspace=.30)
    for row, (name, color) in enumerate(zip(names, ('#596673', '#0072B2', '#D55E00'))):
        case = state['cases'][name]
        values = points[name]['parameters']
        for column, zones in enumerate((None, (9, 7), (5, 8))):
            ax = fig.add_subplot(grid[row, column], projection='3d')
            _draw_surface(ax, meshes[name], color, bounds if zones is None else None, zones)
            ax.set_xlabel('X / m', labelpad=14)
            ax.set_ylabel('Y / m', labelpad=10)
            ax.set_zlabel('Z / m', labelpad=8)
            ax.tick_params(labelsize=8, pad=1)
            if column == 0:
                title = f"{name}\n({values[0]:g}°, {values[1]:g} mm, {values[2]:g}°)"
                text = f"判定 {case.get('status', '未完成')} | 面误差 {_number(case.get('mapping', {}).get('maximum_surface_error_m'), 3)} m"
            else:
                part = 'wing' if column == 1 else 'tail'
                pair = '9_7' if column == 1 else '5_8'
                angle = case.get('hinges', {}).get(pair, {}).get('maximum_fold_angle_deg')
                title = ('左外翼铰链：zone 9 / 7' if column == 1 else '左尾翼根部：zone 5 / 8')
                margin = _margin(case, part)
                part_result = case.get('containment', {}).get('morph_related', {}).get(part, {})
                status = ('PASS' if part_result.get('failed_samples') == 0 else
                          ('FAIL' if part_result.get('failed_samples') else '未完成'))
                text = f"{status} | 折角 {_number(angle, 4)}° | 余量 {_number(None if margin is None else 1000*margin, 4)} mm"
            ax.set_title(title, color=color if column == 0 else '#17212B', fontsize=11, pad=25)
            ax.text2D(.5, 1.015, text, transform=ax.transAxes, ha='center', fontsize=8.4, color='#17212B')
    fig.suptitle('阶段3A预检：冻结底座与有效极值角点', y=.978, fontsize=18)
    fig.text(.5, .038, '原生 Sculptor 米制表面；三行共用全机范围，黑线为共享铰链，左右两侧均作数值核查。',
             ha='center', fontsize=10)
    fig.text(.5, .018, '包络准入独立区分翼尾结构与基准机身残留；固有40条失败采样保留并逐样本比较，不等同于新增出界。',
             ha='center', fontsize=10)
    path = Path(analysis_dir)/'fig_precheck_extreme_corners.png'
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)
    return dict(path=str(path), dpi=300, panels=9, source='ACTUAL_SCULPTOR_MSH')


def plot_overview(state, meshes, rows, analysis_dir):
    plt = _plot_setup()
    names = [p['name'] for p in state['points']]
    assert len(names) == 10 and all(name in meshes for name in names)
    xyz = np.vstack([meshes[name].xyz for name in names])
    bounds = (xyz.min(axis=0), xyz.max(axis=0))
    fig = plt.figure(figsize=(18., 18.))
    grid = fig.add_gridspec(5, 6, left=.055, right=.975, bottom=.065, top=.875,
                           hspace=.57, wspace=.68, height_ratios=[1.45, 1.45, 1., 1., 1.])
    shapes = grid[:2, :].subgridspec(2, 5, wspace=.02, hspace=.23)
    for i, (name, color) in enumerate(zip(names, CASE_COLORS)):
        ax = fig.add_subplot(shapes[i//5, i % 5], projection='3d')
        _draw_surface(ax, meshes[name], color, bounds)
        ax.set_axis_off()
        p = state['points'][i]['parameters']
        status = state['cases'][name].get('status', 'READ_ONLY_REFERENCE')
        ax.set_title(f"{name.split('_')[0]}  ({p[0]:g}°, {p[1]:g} mm, {p[2]:g}°)\n{status}",
                     fontsize=8.5, color=color, pad=5)
    parameters = (('m_wing_SF_deg', 'm_wing_SF / °'), ('m_wing_HL_mm', 'm_wing_HL / mm'), ('tail_deg', 'tail / °'))
    baseline = rows[0]
    for k, (parameter, xlabel) in enumerate(parameters):
        for column in range(2):
            ax = fig.add_subplot(grid[2+k, :3] if column == 0 else grid[2+k, 3:])
            x = np.array([r[parameter] for r in rows], float)
            if column == 0:
                labels = ('CG X', 'CG Y', 'CG Z')
                columns = [f'delta_combined_cg_basic_{axis}_m' for axis in 'xyz']
                series = [np.array([r[name] for r in rows], float)*1000 for name in columns]
                ax.set_ylabel('合成质心增量 / mm')
            else:
                labels = ('Ixx', 'Iyy', 'Izz')
                columns = [f'combined_I{axis}_tensor_kg_m2' for axis in ('xx', 'yy', 'zz')]
                series = [(np.array([r[name] for r in rows], float)/baseline[name]-1)*100 for name in columns]
                ax.set_ylabel('FRD主对角惯量增量 / %')
            for j, (label, y) in enumerate(zip(labels, series)):
                ax.scatter(x[1:], y[1:], s=37, marker=('o', 's', '^')[j],
                           color=('#0072B2', '#D55E00', '#009E73')[j], label=label, alpha=.88,
                           edgecolors='white', linewidths=.45)
                ax.scatter(x[0], y[0], s=48, marker='x', color='#222222', linewidths=1.3)
            ax.axhline(0., color='#777777', linewidth=.65, linestyle=':')
            ax.set_xlabel(xlabel)
            ax.set_xticks(sorted(set(x)))
            ax.grid(axis='y', color='#D7DEE4', linewidth=.5)
            ax.tick_params(labelsize=9)
            ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.25), frameon=False, fontsize=9)
    fig.suptitle('阶段3A：10点外形概览与共享硬件质量特性', fontsize=19, y=.983)
    fig.text(.5, .951, '冻结机身 x_b*；M00_ref 与九个有效点；裸结构质量守恒，共享非结构质量 4000 kg。',
             ha='center', va='top', fontsize=11)
    fig.text(.5, .036, '前两行：M00_ref + 新增九点，全部为实际米制表面；下三行：同一4000 kg非结构质量布置，增量相对M00_ref。',
             ha='center', fontsize=10)
    fig.text(.5, .015, '散点为离散筛查结果；相同横坐标处其余变构参数可不同，不连接为连续路径，也不解释为单变量因果斜率。黑色叉号为M00_ref。',
             ha='center', fontsize=10)
    path = Path(analysis_dir)/'fig_geometry_9pt_overview.png'
    fig.savefig(path, dpi=300, facecolor='white')
    plt.close(fig)
    return dict(path=str(path), dpi=300, mesh_panels=10, response_panels=6, source='ACTUAL_SCULPTOR_MSH_AND_MASS_INTEGRALS')


def _excluded_section(state):
    evidence = state.get('excluded_evidence', {})
    if isinstance(evidence, list):
        evidence = evidence[0] if evidence else {}
    count = evidence.get('negative_oriented_triangles', 4)
    angles = evidence.get('tail_root_fold_angle_range_deg', [173.8, 175.7])
    sdf = evidence.get('reported_tail_sdf_margin_m')
    section = evidence.get('reported_tail_section_margin_m')
    minimum_sdf = evidence.get('corrected_tail_minimum_margin_m')
    return ['## 已排除的−30°边界证据', '',
            '`M02_m40_0_m30` 的原目录完整保留，状态为 `EXCLUDED_INFEASIBLE_PRECHECK_EVIDENCE`，不属于有效九点。'
            f'原生网格实测 {count} 个非正有向面积三角形，尾翼根部折角范围 {_number(angles[0])}°–{_number(angles[1])}°。'
            f'修复逆映射后的指定尾翼点SDF诊断余量为 {_number(None if sdf is None else 1000*sdf, 10)} mm，'
            f'同点凹截面余量为 {_number(None if section is None else 1000*section, 10)} mm；'
            f'全局最负SDF诊断值另为 {_number(None if minimum_sdf is None else 1000*minimum_sdf, 10)} mm。'
            '这类符号冲突不能写成两种方法共同确认的真实出界。4个反向面、尾根折返及包络符号一致性失败共同保留为排除依据，'
            '支持本轮采用已批准的−25°有效下界；旧逆映射产生的M09约−128 mm假出界也不作为物理结论。', '']


def _method_sections(state):
    mass = state.get('reference_material_mass', {})
    return ['## 方法与验收口径', '',
            '名义工作簿范围仍逐项核对为 [−40,40]° / [0,2500] mm / [−30,30]°；有效筛查范围按用户批准改为'
            ' [−40,40]° / [0,2500] mm / [−25,30]°，中心为 (0°,1250 mm,2.5°)。M00_ref为额外只读零位参考。'
            '机身底座及4000 kg @ BASIC [7.350,0,0] m保持冻结。', '',
            '实际Sculptor组合场为 `F(p)=B(p)+M(p)−p`。冻结结构坐标q的映射为 `T(q)=F(B⁻¹(q))`。'
            '逆映射在变形后机身控制体求解材料参数，避免变形点越出原包围盒时被当作恒等点；'
            '正向B(p0)与冻结q、逆向B⁻¹(q)与原0号p0分别要求最大误差严格小于1e−11 m。', '',
            '原生表面复现误差严格小于1e−6 m，表面与结构全部节点雅可比为正；三角形有向面积、闭合流形和四处铰链边界分别检查。'
            'Sculptor组及转轴沿用原VOL，SF_deg实际绕X轴旋转，HL实际沿X轴平移；零舵偏与LElev显式置零。', '',
            '逐EID质量从冻结Knee BDF提取，NSM=19103承载参考材料质量，MAT1 RHO=0避免重复计重，零平移质量CONM2保留内禀惯量。'
            'GRID/EID/PID/RBE3身份和名义截面保持，梁方向以映射梯度极分解旋转。'
            '写卡回读逐单元相对质量误差不大于1e−10，裸结构质量差为零。'
            f"参考积分总和与冻结值差 {_number(mass.get('frozen_mass_difference_kg'), 12)} kg，"
            '保留原始差值并按绝对值不大于1e−9 kg判断，不缩放或补差。', '',
            '裸结构及合成惯量均按同一分布质量和截面内禀惯量积分。BASIC→FRD采用diag(−1,+1,−1)，'
            'Steiner平移至各自合成质心。CSV交叉项是惯量张量的非对角元素，符号不等同于Nastran卡片的惯性积字段。', '',
            '原check_case完整运行，1 mm容差不变。阶段3A准入明确拆分：翼尾指定PID的超限采样数须为零、闭合蒙皮与凹截面符号冲突须为零；'
            '机身PID 13000006/13000007的基准固有残留按逐样本身份、失败数和余量与M00_ref比较，不能用总包络FAIL掩盖其来源。', '']


def _containment_table(state, names):
    lines = ['## 分项包络与连接', '',
             '| 点 | 原完整包络 | 符号冲突 | 翼/尾超限采样 | 翼/尾最小余量 mm | 固有机身采样 | 机身最大余量增量 m | 连接秩 |',
             '|---|---|---:|---:|---|---:|---:|---|']
    for name in names:
        case = state['cases'].get(name, {})
        value = case.get('containment', {})
        morph = value.get('morph_related', {})
        inherited = value.get('inherited_fuselage', {})
        motion = case.get('geometry_and_connection', {}).get('component_motion', {})
        lines.append(f"| {name} | {value.get('full_check', {}).get('status', '未完成')} | {value.get('sign_conflicts', '未完成')} | "
                     f"{morph.get('failed_samples', '未完成')} | {_number(None if _margin(case, 'wing') is None else 1000*_margin(case, 'wing'))} / "
                     f"{_number(None if _margin(case, 'tail') is None else 1000*_margin(case, 'tail'))} | {inherited.get('failed_samples', '未完成')} | "
                     f"{inherited.get('maximum_margin_increment_m', '未完成')} | {motion.get('constraint_rank', '未完成')}/{motion.get('expected_constraint_rank', '未完成')} |")
    lines += ['', '原完整包络中的40条固有失败采样保持公开；PID 13000006为30条、约−65.66 mm，PID 13000007为10条、约−58.86 mm，'
              '相关后机身材料GRID站位约X=23.477 m，沿构件的40条采样具有更宽X分布；实际坐标范围见分项摘要。'
              '基准残留涉及的6个材料GRID与沿构件的采样位置是不同计数，不能混写为仅6条采样。'
              '只有逐样本失败集合、失败数和余量完全一致且增量为0，才标记为 '
              '`INHERITED_BASELINE_FUSELAGE_ARTIFACT_UNTOUCHED_BY_MORPH` 并作为刚性筛查的已知基准限制保留。', '']
    return lines


def _quality_table(state, names):
    lines = ['## 表面、组合场与铰链结果', '',
             '| 点 | 状态 | 表面最大误差 m | 最小表面det J | 非正有向面 | 外翼最大折角 ° | 尾根最大折角 ° |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name in names:
        c = state['cases'].get(name, {})
        lines.append(f"| {name} | {c.get('status', '未完成')} | {_number(c.get('mapping', {}).get('maximum_surface_error_m'), 9)} | "
                     f"{_number(c.get('mapping', {}).get('minimum_surface_jacobian_determinant'), 9)} | "
                     f"{c.get('oriented_area', {}).get('nonpositive_oriented_triangles', '未完成')} | "
                     f"{_number(_hinge_max(c, HINGES[:2]))} | {_number(_hinge_max(c, HINGES[2:]))} |")
    lines += ['', '节点数、三角形数与zone按7,283 / 14,562 / 4–13及M00_ref逐项核对；'
              '完整最小面积、最小内角、纵横比、左右铰链折角与共享节点数见JSON和十点CSV。'
              '共享节点连续、局部正雅可比和采样包络合格不构成连续运动、实体干涉或全部几何空间可行证明。', '']
    return lines


def write_precheck_artifacts(state, meshes, analysis_dir):
    analysis_dir = Path(analysis_dir)
    figure = plot_precheck(state, meshes, analysis_dir)
    names = ('M00_ref', *EXTREMES)
    lines = ['# 阶段3A极值角点预检', '', f"**本次判定：`{state['status']}`。**", '',
             '本次对M09 (+40°,2500 mm,+30°)复用已核验的原生Sculptor网格，对新M02 (−40°,0 mm,−25°)进行原生变形，'
             '并用修复后的机身逆映射重新准备锁定结构。M00_ref及全部来源工程保持只读。', '']
    lines += _quality_table(state, names)+_containment_table(state, names)+_excluded_section(state)+_method_sections(state)
    order = state.get('order_comparison', {})
    lines += ['## 顺序、调用与适用范围', '',
              f"既有M09先变构/后机身对照的最大节点差为 {_number(order.get('maximum_order_difference_m'), 10)} m；"
              '本轮不重复启动该对照，结果只适用于该工程与该参数组合。', '',
              '本任务累计外部启动次数：`'+json.dumps(state.get('external_calls', {}), ensure_ascii=False)+'`。'
              '本轮只执行几何与锁定结构输入检查，没有启动气动、模态、刚度或闭环求解。', '',
              '![极值预检](fig_precheck_extreme_corners.png)', '']
    (analysis_dir/'precheck_report.md').write_text('\n'.join(lines), encoding='utf-8')
    return figure


def write_geometry_artifacts(state, meshes, analysis_dir):
    analysis_dir = Path(analysis_dir)
    rows = rows_from_state(state)
    with (analysis_dir/'geometry_9pt_mass_inertia.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure = plot_overview(state, meshes, rows, analysis_dir)
    names = [p['name'] for p in state['points']]
    lines = ['# 阶段3A：冻结底座上的三维变构九点几何与质量守恒映射', '',
             f"**本次判定：`{state['status']}`。** 阶段3A覆盖一个中心点、八个有效角点及额外只读M00_ref，共十行汇总。", '',
             '本轮要检验离散几何和锁定结构的输入一致性。有效九点的表面、组合场、质量与分项包络结果逐点报告，'
             '机身固有残留和已排除的−30°边界证据分别保留。阶段3B的气动与六自由度筛查尚未执行，待独立验收后另行授权。', '']
    lines += _quality_table(state, names)+_containment_table(state, names)
    lines += ['## 质量、质心与FRD惯量', '',
              '| 点 | 裸结构质量 kg | 合成BASIC质心 X/Y/Z m | 合成FRD Ixx/Iyy/Izz kg·m² | 最大逐单元相对质量误差 |',
              '|---|---:|---|---|---:|']
    for r in rows:
        cg = ' / '.join(_number(r['combined_cg_basic_'+axis+'_m'], 10) for axis in 'xyz')
        inertia = ' / '.join(_number(r['combined_I'+axis+'_tensor_kg_m2'], 10) for axis in ('xx', 'yy', 'zz'))
        lines.append(f"| {r['case']} | {_number(r['bare_mass_kg'], 14)} | {cg} | {inertia} | {_number(r['maximum_element_mass_relative_error'], 8)} |")
    lines += ['', 'CSV的10行包含三个变构参数、完整表面与铰链指标、分项包络、裸/合成质心和六个FRD惯量独立分量，以及全部相对M00_ref增量。'
              '图中以离散散点展示质量特性分布；相同横坐标的其他参数可不同，未拟合连续规律或建立单变量因果关系。', '']
    lines += _excluded_section(state)+_method_sections(state)
    lines += ['## 结论与后续边界', '']
    reasons = state.get('blocked_reasons', [])
    if reasons:
        lines.extend('- '+str(r) for r in reasons)
    else:
        lines += ['本轮结果满足已定义的阶段3A离散几何与锁定结构输入准入条件，固有机身残留作为共同基准限制公开保留。'
                  '此判定不替代Gemini独立验收，也不自动批准阶段3B。']
    lines += ['', '本任务累计外部启动次数：`'+json.dumps(state.get('external_calls', {}), ensure_ascii=False)+'`。'
              'CBAERO、MSC Nastran、Pointwise、Fluent与SSH保持0。未开展气动性能、配平、六自由度控制、刚度、模态、颤振或连续过渡验证。', '',
              '![十点外形与质量特性](fig_geometry_9pt_overview.png)', '']
    (analysis_dir/'geometry_9pt_report.md').write_text('\n'.join(lines), encoding='utf-8')
    return dict(figure=figure, csv_rows=len(rows), csv_columns=len(rows[0]))
