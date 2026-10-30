"""Prepare and solve only the independent, self-weight MA37 concept SOL103."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from Nastran.beam_plate_geometry import Builder, material_mass, precheck, require
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.shell_thickness_revision import fresh_native
from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, rigid_residuals
from Nastran.structure_native import _op2, native_mass_properties_f06, solver_messages
from Nastran.runner import run_nastran


LABEL = 'BEAM_PLATE_CONCEPT_SOL103'


def settings(config):
    options = config.beam_plate_concept_sol103
    if options.get('model_variant') == 'physical_box_beam_lumped_mass':
        from Nastran.beam_plate_lumped_mass import settings as mass_settings
        return mass_settings(config)
    if options.get('model_variant') == 'physical_box_beam':
        from Nastran.beam_plate_physical_geometry import check_settings
        return check_settings(config)
    require(options.get('model_variant', 'legacy_solid_rectangle') == 'legacy_solid_rectangle',
            'Unknown concept model variant.')
    root = config.output_dir_path.resolve()
    source = (config.base_dir/options['source_result_dir']).resolve()
    require(config.unit_system == 'SI' and options.get('normal_modes') == 50 and
            options.get('shell_target_edge_m') == .3 and
            np.isfinite(options.get('modal_shift_scale_hz', 0.)) and options['modal_shift_scale_hz'] > 0.,
            'Concept SOL103 requires SI / 0.30 m mesh / 50 MASS modes and a positive numerical shift estimate.')
    require(root.name == 'MA37_beam_plate_concept_sol103' and root.parent == source.parent and
            not root.is_relative_to(source) and not source.is_relative_to(root),
            'Use the independent, fixed concept output directory beside the protected source.')
    require(not config.active_mass_case and not config.mass_cases,
            'This first concept case is structural self-weight only.')
    require('sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,
            'Native mapio=no / report / timing arguments are required.')
    return dict(options, root=root, source=source)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)


def native_completion(directory, rigid_check=None):
    for suffix in ('f06', 'f04', 'log', 'op2'):
        p = directory/('main_sol103.'+suffix)
        require(p.is_file() and p.stat().st_size, 'Missing native result: '+str(p))
    f06 = (directory/'main_sol103.f06').read_text(errors='replace')
    log = (directory/'main_sol103.log').read_text(errors='replace')
    require('END OF JOB' in f06 and re.search(r'Analysis complete\s+0', log), 'Native normal completion is missing.')
    unresolved = [r for suffix in ('f06', 'f04', 'log')
                  for r in solver_messages(directory/('main_sol103.'+suffix)) if r['status'] in ('FAIL', 'UNVERIFIED')]
    if not unresolved:
        return 'NO_UNRESOLVED_MESSAGES'
    # Only resolve the singular free-free shift warning after physical verification.
    require(rigid_check is not None and rigid_check['status'] == 'PASS', 'Unresolved native messages require rigid-space verification.')
    allowed = all(re.search(r'USER WARNING MESSAGE\s+4698(?:\.0)?\b', r['message']) or
                  r['message'].strip() == 'Warning/Fatal Message Summary           Occurrence'
                  for r in unresolved)
    require(allowed and 'FATAL MESSAGE' not in f06+log, 'Unresolved native messages other than free-free 4698.')
    return '4698_REVIEWED_WITH_SIX_PHYSICAL_RIGID_MODES_AND_SPECTRAL_SEPARATION'


def read_modes(model, directory, mass):
    native = native_mass_properties_f06(directory/'main_sol103.f06')
    checks = mass_checks(mass, native, 'beam_plate_concept')
    require(all(r['status'] == 'PASS' for r in checks), 'Native and concept material mass / CG / inertia differ.')
    output = _op2(directory/'main_sol103.op2', ['eigenvectors'])
    require(len(output.eigenvectors) == 1, 'Missing or ambiguous SOL103 eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    require({int(n) for n, kind in table.node_gridtype if int(kind) == 1} == set(model.nodes),
            'OP2 GRID coverage differs from the concept BDF.')
    records = read_modal_eigenvalues_f06(directory/'main_sol103.f06')
    rows, _ = classify_modes(records, model, table, 'beam_plate_concept', directory/'main_sol103.f06')
    residuals, vectors = rigid_residuals(model, table)
    check = identify_physical_rigid_modes(rows, residuals, vectors)
    require(len(rows) == 50 and all(abs(r['generalized_mass']-1.) < 1e-5 for r in rows),
            'Expected exactly 50 native MASS-normalized modes.')
    warning = native_completion(directory, check)
    return dict(status=check['status'], modal_check=check, native_warning_status=warning, native_mass_properties=native,
                mass_checks=checks), rows, table


def descriptions(builder, rows, table):
    model = builder.model
    indices = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
    node_components = {}
    for eid, (_, component) in builder.roles.items():
        for nid in model.elements[eid].node_ids:
            node_components.setdefault(nid, set()).add(component)
    elastic_order = 0
    for index, row in enumerate(rows):
        if row['classification'] != 'ELASTIC':
            continue
        elastic_order += 1
        u = np.asarray(table.data[index, :, :3], dtype=float)
        square = np.sum(u*u, axis=1)
        peak = int(np.argmax(square))
        nid = int(table.node_gridtype[peak, 0])
        component = '/'.join(sorted(node_components[nid]))
        axes = np.sum(u*u, axis=0)
        axes /= max(float(axes.sum()), 1e-30)
        area = {'main_carrythrough': '主翼贯通段', 'tail_carrythrough': '尾部贯通段',
            'l_wing': '左固定翼', 'r_wing': '右固定翼', 'l_m_wing': '左变形翼',
            'r_m_wing': '右变形翼', 'l_tail': '左尾翼', 'r_tail': '右尾翼',
            'l_aileron': '左副翼', 'r_aileron': '右副翼', 'elev': '升降舵', 'body': '机身'}
        location = '／'.join(area.get(c, c) for c in sorted(node_components[nid]))
        row.update(elastic_order=elastic_order, peak_grid=nid, peak_component=component,
            peak_xyz_m=model.nodes[nid].xyz.tolist(),
            translation_squared_xyz_fraction=axes.tolist(),
            interpretation=f'最大平移位于{location}；主要全局位移方向为{"XYZ"[int(np.argmax(axes))]}。'
                '该方向指标由节点平移平方统计得到，不是模态有效质量；局部形态结合振型图判断。')
        panel_motion = []
        for panel in builder.panels:
            twist, heave = [], []
            for r in panel['mesh']:
                if r['cuts'][2]-r['cuts'][1] < 1e-5:
                    continue
                ns = [r['ids'][int(np.argmin(abs(np.asarray(r['xs'])-r['cuts'][k])))] for k in (1, 2)]
                displacement = [u[indices[n], 2] for n in ns]
                twist.append(abs(displacement[1]-displacement[0]))
                heave.append(abs((displacement[1]+displacement[0])/2))
            panel_motion.append(dict(component=panel['name'],
                front_rear_z_difference_per_peak=float(max(twist, default=0.)/max(np.sqrt(square.max()), 1e-30)),
                section_mean_z_per_peak=float(max(heave, default=0.)/max(np.sqrt(square.max()), 1e-30))))
        row['panel_motion_diagnostics'] = panel_motion


def reuse_shape_review(rows, previous, reused):
    if not reused:
        return False
    old = {int(r['mode']): r for r in previous if r.get('shape_review_status') == 'VISUAL_REVIEWED'}
    selected = [r for r in rows if r['classification'] == 'ELASTIC'][:20]
    for row in selected:
        prior = old.get(row['mode'])
        if prior and float(prior['frequency_hz']) == row['frequency_hz']:
            row.update(interpretation=prior['interpretation'], shape_review_status='VISUAL_REVIEWED')
    return len(selected) == 20 and all(r.get('shape_review_status') == 'VISUAL_REVIEWED' for r in selected)


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams['font.family'] = FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def draw(builder, directory, rows=(), table=None, extra_modes=()):
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    from matplotlib.patches import Patch
    model = builder.model
    plt = plotting()
    colors = {'l_aileron': '#ef95d0', 'r_aileron': '#ef95d0', 'elev': '#b7e56b',
              'main_carrythrough': '#86bafa', 'tail_carrythrough': '#86bafa'}
    shells = [e for e in model.elements.values() if e.type in ('CTRIA3', 'CQUAD4')]
    beams = [e for e in model.elements.values() if e.type == 'CBEAM']
    all_xyz = np.asarray([n.xyz for n in model.nodes.values()])
    lo, hi = all_xyz.min(0), all_xyz.max(0)
    def geometry(axis, displacement=None, factor=0., dim=3, color_axis=2, peak=1.):
        def coords(e):
            return np.asarray([model.nodes[n].xyz+(factor*displacement[n] if displacement is not None else 0.)
                               for n in e.node_ids])
        joints = []
        if getattr(builder, 'model_variant', '') == 'physical_box_beam':
            for r in model.rigid_elements.values():
                if r.type != 'RBE2':
                    continue
                for n in r.Gmi:
                    joints.append(np.array([model.nodes[k].xyz+(factor*displacement[k] if displacement is not None else 0.)
                                            for k in (r.gn, n)]))
        if dim == 3:
            faces = [coords(e) for e in shells]
            fc = [colors.get(builder.roles[e.eid][1], '#62a0f2') for e in shells] if displacement is None else [
                plt.get_cmap('coolwarm')(.5+.5*np.mean([displacement[n][color_axis] for n in e.node_ids])/peak)
                for e in shells]
            axis.add_collection3d(Poly3DCollection(faces, facecolors=fc, edgecolors='#4680b4', linewidths=.13, alpha=.65))
            if joints:
                axis.add_collection3d(Line3DCollection(joints, colors='#e89218', linewidths=1.2))
            for body, color in ((False, '#d62728'), (True, '#222222')):
                lines = [coords(e) for e in beams if (builder.roles[e.eid][1] == 'body') == body]
                axis.add_collection3d(Line3DCollection(lines, colors=color, linewidths=1.1 if body else .65))
            for i, name in enumerate('xyz'):
                getattr(axis, 'set_'+name+'lim')(lo[i]-.5, hi[i]+.5)
            axis.set_box_aspect(np.maximum(hi-lo, 1.))
            axis.set(xlabel='X / m', ylabel='Y / m', zlabel='Z / m')
            axis.view_init(25, -58)
        else:
            if joints:
                axis.add_collection(LineCollection([p[:, :2] for p in joints], colors='#e89218', linewidths=1.2))
            for e in shells:
                p = coords(e)
                axis.fill(p[:, 0], p[:, 1], color=colors.get(builder.roles[e.eid][1], '#62a0f2'), alpha=.7)
            for body, color in ((False, '#d62728'), (True, '#222222')):
                lines = [coords(e)[:, :2] for e in beams if (builder.roles[e.eid][1] == 'body') == body]
                axis.add_collection(LineCollection(lines, colors=color, linewidths=.9))
            axis.set(xlabel='X / m', ylabel='Y / m', xlim=(lo[0]-.5, hi[0]+.5), ylim=(lo[1]-.5, hi[1]+.5))
            axis.set_aspect('equal')
    for dim, name in ((3, 'concept_model_3d.png'), (2, 'concept_model_planform.png')):
        fig = plt.figure(figsize=(13, 7))
        ax = fig.add_subplot(111, projection='3d' if dim == 3 else None)
        geometry(ax, dim=dim)
        ax.set_title(getattr(builder, 'model_label', '独立薄壁箱梁—薄板—分段机身梁（橙色为局部RBE2）') if getattr(builder, 'model_variant', '') == 'physical_box_beam'
                     else '首版单层板—内部梁—分段机身梁结构（仅结构自重）')
        ax.legend(handles=[Patch(color='#62a0f2', label='单层承载板／贯通板'),
            Patch(color='#ef95d0', label='副翼'), Patch(color='#b7e56b', label='升降舵'),
            Patch(color='#d62728', label='内部梁肋'), Patch(color='#222222', label='机身梁')], fontsize=9)
        fig.tight_layout(); fig.savefig(directory/name, dpi=150); plt.close(fig)
    if table is None:
        return
    indices = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
    mode_indices = {int(n): i for i, n in enumerate(table.modes)}
    selected = [r for r in rows if r['classification'] == 'ELASTIC']
    for row in [r for r in selected if r in selected[:20] or r['mode'] in extra_modes]:
        values = table.data[mode_indices[row['mode']], :, :3]
        peak = float(np.linalg.norm(values, axis=1).max())
        factor = .45/max(peak, 1e-30)
        displacement = {n: values[i] for n, i in indices.items()}
        fig = plt.figure(figsize=(12, 7)); ax = fig.add_subplot(111, projection='3d')
        color_axis = int(np.argmax(row['translation_squared_xyz_fraction']))
        geometry(ax, displacement, factor, color_axis=color_axis, peak=peak)
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(-1., 1.), cmap='coolwarm'), ax=ax, shrink=.55, pad=.06)
        colorbar.set_label(f'BASIC {"XYZ"[color_axis]} 模态位移 / 最大三维平移')
        ax.set_title(f'弹性第{row["elastic_order"]}阶（原生MODE {row["mode"]}），{row["frequency_hz"]:.6g} Hz\n'
                     f'MASS归一化，显示倍数 {factor:.5g}；显示最大平移0.45 m，不代表实际响应幅值')
        fig.tight_layout()
        image = f'elastic_mode_{row["elastic_order"]:02d}.png'
        fig.savefig(directory/image, dpi=140); plt.close(fig)
        row.update(image=image, display_factor=factor)
    from matplotlib.collections import PolyCollection
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    fig, axes = plt.subplots(5, 4, figsize=(16, 13), layout='constrained')
    for ax, row in zip(axes.flat, [r for r in rows if r['classification'] == 'ELASTIC'][:20]):
        u = table.data[mode_indices[row['mode']], :, :3]
        peak = float(np.linalg.norm(u, axis=1).max())
        faces = [np.asarray([model.nodes[n].xyz[:2] for n in e.node_ids]) for e in shells]
        values = [np.mean([u[indices[n], 2] for n in e.node_ids])/peak for e in shells]
        pc = PolyCollection(faces, array=np.asarray(values), cmap='coolwarm', norm=Normalize(-1., 1.), edgecolors='none')
        ax.add_collection(pc)
        body = [e for e in beams if builder.roles[e.eid][1] == 'body']
        ax.add_collection(LineCollection([[model.nodes[n].xyz[:2] for n in e.node_ids] for e in body], colors='#555555', linewidths=.6))
        ax.set(xlim=(lo[0]-.5, hi[0]+.5), ylim=(lo[1]-.5, hi[1]+.5), aspect='equal',
               title=f'E{row["elastic_order"]} / MODE {row["mode"]} / {row["frequency_hz"]:.5g} Hz')
        ax.tick_params(labelsize=7)
    fig.colorbar(ScalarMappable(norm=Normalize(-1., 1.), cmap='coolwarm'), ax=axes.ravel().tolist(), shrink=.6,
                 label='BASIC Z 模态位移 / 该阶最大三维平移')
    fig.suptitle('前20阶弹性模态：俯视位置上的归一化Z位移分布（颜色不是实际变形幅值）', fontsize=14)
    fig.savefig(directory/'modal_overview.png', dpi=160); plt.close(fig)


def publish(root, summary, builder=None, rows=(), table=None):
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    if builder is not None:
        write_csv(analysis/'beam_section_parameters.csv', builder.sections)
        write_csv(analysis/'interface_connections.csv', builder.connections)
        write_csv(analysis/'element_roles.csv', [dict(element_id=eid, role=r, component=c)
            for eid, (r, c) in builder.roles.items()])
        write_csv(analysis/'plate_parameters.csv', [dict(property_id=pid, thickness_m=p.t,
            material_id=p.mid1, material_E_Pa=builder.model.materials[p.mid1].e,
            density_kg_m3=builder.model.materials[p.mid1].rho) for pid, p in builder.model.properties.items()
            if p.type == 'PSHELL'])
        draw(builder, analysis, rows, table)
        if summary.get('mass_properties'):
            pid_component = {e.pid: builder.roles[e.eid][1] for e in builder.model.elements.values()}
            masses = Counter()
            for pid, m in summary['mass_properties']['property_mass_kg'].items():
                masses[pid_component[int(pid)]] += m
            write_csv(analysis/'component_mass.csv', [dict(component=c, mass_kg=float(m)) for c, m in masses.items()])
    if rows:
        write_csv(analysis/'modal_frequencies.csv', rows)
    write_report(root, summary, rows)
    (analysis/'文件说明.txt').write_text(
        '本目录为MA37首版单层板＋梁概念模型的结构自重SOL103结果。\n'
        'analysis_summary.json：本次准备、原生完成、数值与工程评价分别记录；未运行不记为通过。\n'
        'component_mass.csv：各部件结构自重，kg；无设备、燃油或配重。\n'
        'beam_section_parameters.csv：实际梁截面与来源估算，面积m²、惯性矩及扭转常数m⁴、长度m。\n'
        'plate_parameters.csv：单层板及贯通板厚度m、材料弹性模量Pa与密度kg/m³。\n'
        'interface_connections.csv：五处机身—板局部连接的支持节点、六维秩及刚体重现残差。\n'
        'element_roles.csv：新结构材料单元的角色和所属部件。\n'
        'modal_frequencies.csv：原生编号、特征值s⁻²、频率Hz、广义质量及形态诊断；节点位移平方比例不是有效模态质量。\n'
        'concept_model_3d.png／concept_model_planform.png：新结构三维与俯视图，颜色区分板、梁和舵面。\n'
        'elastic_mode_*.png：前20阶弹性振型，MASS归一化，显示倍数见标题，不是实际飞行变形。\n'
        'modal_overview.png：前20阶模态在俯视位置上的归一化Z位移分布，便于辨认同相／反相及板面局部波形。\n'
        'concept_modal_report.md：方法、结果、形态与适用范围。原生BDF/F06/F04/log/OP2位于父目录sol103。\n'
        f'pyNastranGUI模型输入：{summary["gui"]["bdf"]}\n'
        f'pyNastranGUI模态结果：{summary["gui"]["op2"]}\n', encoding='utf-8')
    (root/'任务说明.txt').write_text(
        '最终任务：MA37_beam_plate_concept_sol103；算例：sol103；0.30 m单层板网格；50阶MASS；COUPMASS=1。\n'
        f'Lanczos采用MSC默认收敛容差；SHFSCL={summary["modal_shift_scale_hz"]:.6g} Hz为数值估计；V1、V2均空。\n'
        f'本次状态：{summary["status"]}；数值状态：{summary["numerical_status"]}；报告：results_analysis/concept_modal_report.md。\n'
        f'来源：{summary["sources"]["structure"]} → 本任务；仅引用外形、材料及截面站位，不复用旧模态结果。\n'
        '顺序：读取来源 → 新梁板结构生成／回读检查 → 仅--run执行SOL103 → 读取F06/OP2及报告。\n'
        '根目录structure.bdf为唯一求解结构输入；sol103为自由—自由结构自重模态，依赖../structure.bdf；results_analysis存必要表、图和报告。\n'
        '新设计单层板不是原翼盒的严格等效；机身单室梁不叠加旧框梁质量，连接补丁不计为金属材料。\n'
        '发动机、设备、燃油、外载、气动、预应力、SOL101/144/145、ASE、控制优化本次未参与。其他历史目录本次未参与。\n', encoding='utf-8')
    summary['files'] = sorted({*(p.name for p in analysis.iterdir() if p.is_file()), 'analysis_summary.json'})
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


def write_report(root, s, rows):
    analysis = root/'results_analysis'
    lines = ['# 首版全机梁板结构与自由模态', '',
        f'本次执行状态：{s["status"]}；原生状态：{s["native_status"]}；数值状态：{s["numerical_status"]}。', '',
        '本模型面向固定构型的概念设计，以新单层承载板、内部梁和分段机身梁描述全机结构。'
        '几何与材料参考当前带蒙皮结构；本版不要求复现原翼盒的刚度、质量或模态。', '',
        '## 建模方法', '',
        '翼面及舵面为1.5 mm均质铝板，主翼及尾部贯通板为4 mm；材料E=70 GPa、ν=0.33、ρ=2700 kg/m³。'
        '梁采用长短边比5的实心矩形，长边沿板法向，以实际截面计算面积、惯性矩和Saint-Venant扭转常数。'
        '当地原外形厚度的80%限制截面高度；闭合端面无法取得垂直上下皮交点时，使用已有物理截面厚度插值。'
        '翼面投影边界简化尺度为3 mm，仅合并总面积小于1e-6 m²的投影精度缝隙。'
        '不足1 cm的邻近离散站位按统一规则合并，并同步移动边界，避免将几何微小差异拉伸为贯穿翼面的狭长单元；'
        f'本次最大展向站位调整为{s.get("maximum_station_adjustment_m", 0.):.6g} m。', '',
        '机身使用2 mm单室薄壁等效截面，扭转常数由闭口薄壁公式得到。'
        '截面外形来自原模型真实承力框的完整外轮廓，区间内线性插值截面属性，首尾按原机身几何包络缩放最近有效框线。'
        '2 mm是概念梁截面的等效壁厚，不生成任何机身蒙皮壳单元，也不叠加原框梁质量或在开孔处增加壳材料。'
        '机身轴线采用局部RBE3连接贯通板和升降舵，副翼与主翼共节点锁定，变形翼按当前构型锁定。', '',
        'SOL103为自由—自由、无气动和无预应力的结构自重分析，提取最低50阶MASS模态。'
        '采用COUPMASS=1耦合质量矩阵；CBEAM未计入的截面横向转动惯量由同一梁材料ρI推得，'
        '以零质量、仅含转动惯量的CONM2表示，不引入设备质量或配重，不重复计入梁轴向扭转惯量。'
        'Lanczos不设正频率下限或人为低频上限，采用MSC默认收敛容差；'
        f'SHFSCL={s.get("modal_shift_scale_hz", 8.):.6g} Hz仅作为数值提取估计。'
        '六阶刚体结合物理拟合、运动秩和频谱间隔识别；原生近零正负特征值保留。', '',
        '## 结果', '', f'任务状态：{s["status"]}；原生状态：{s["native_status"]}；数值状态：{s["numerical_status"]}。']
    if s.get('error'):
        lines += ['', '本次未解决问题：'+s['error']]
    if s.get('mass_properties'):
        mass = s['mass_properties']
        cg = ', '.join(f'{v:.8g}' for v in mass['cg_m'])
        counts = s['precheck']['model_counts']
        lines += ['', f'新结构自重为{mass["mass_kg"]:.6f} kg，质心BASIC坐标为({cg}) m。'
            '它只包含本版显式梁板的材料质量，未补至原23.489 t或历史79 t，也不包含发动机、燃油和设备。',
            '', f'模型包含{counts["grids"]}个GRID、{counts["CQUAD4"]}个CQUAD4、{counts["CTRIA3"]}个CTRIA3、'
            f'{counts["CBEAM"]}个CBEAM及{counts["RBE3"]}个局部RBE3连接。'
            f'另有{counts["structural_rotary_inertia_cards"]}张零质量结构转动惯量卡，不属于附加配重。', '',
            '![结构俯视图](concept_model_planform.png)', '', '![结构三维图](concept_model_3d.png)']
        if s.get('modal'):
            lines += ['', '材料积分的质心惯量张量如下，单位为kg·m²，采用BASIC坐标；交叉项为惯量张量的实际非对角项。', '',
                '| 行／列 | X | Y | Z |', '|---|---:|---:|---:|']
            lines += [f'|{axis}|'+ '|'.join(f'{v:.7g}' for v in row)+'|'
                      for axis, row in zip('XYZ', mass['inertia_cg_kg_m2'])]
            lines += ['', '与原生GRDPNT结果的独立核对如下，质量和质心采用相对欧氏范数，完整惯量采用相对Frobenius范数。', '',
                '| 核对量 | 相对差 | 数值判据 | 状态 |', '|---|---:|---:|---|']
            names = {'mass_kg': '质量', 'cg_m': '质心', 'inertia_cg_kg_m2': '完整质心惯量'}
            lines += [f'|{names[r["quantity"]]}|{r["relative_difference"]:.6g}|{r["limit"]:.6g}|{r["status"]}|'
                      for r in s['modal']['mass_checks']]
    if rows:
        elastic = [r for r in rows if r['classification'] == 'ELASTIC']
        rigid = [r for r in rows if r['classification'] == 'RIGID_BODY']
        check = s['modal']['modal_check']
        lines += ['', f'六维刚体运动矩阵秩为{check["rigid_motion_rank"]}；'
            f'刚体模态物理拟合最大相对残差为{max(r["rigid_fit_residual"] for r in rigid):.6g}（判据1e-4）；'
            f'最高刚体／最低弹性频率比为{check["rigid_to_elastic_frequency_ratio"]:.6g}（判据0.01）。']
        if all(r.get('shape_review_status') == 'VISUAL_REVIEWED' for r in elastic[:20]) and len(elastic) >= 20:
            lines += ['前20阶弹性形态已结合归一化位移图复核，未发现额外近零机构。']
        lines += ['', f'共读取{len(rows)}阶原生模态，其中{len(rows)-len(elastic)}阶识别为刚体、{len(elastic)}阶为弹性。', '',
                  '| 弹性阶次 | 原生MODE | 频率/Hz | 形态诊断 |', '|---|---|---:|---|']
        lines += [f'|{r["elastic_order"]}|{r["mode"]}|{r["frequency_hz"]:.7g}|{r["interpretation"]}|' for r in elastic[:20]]
        lines += ['', '![前20阶模态总览](modal_overview.png)']
        for r in elastic[:20]:
            if r.get('image'):
                lines += ['', f'### 弹性第{r["elastic_order"]}阶：原生MODE {r["mode"]}', '',
                          r['interpretation'], '', f'![振型]({r["image"]})']
    lines += ['', '## 工程判断与适用范围', '',
        '原生完成、数值检查和工程解释分别记录。局部板振动本身不作为机构或不合理结构的证据，'
        '也不通过调整材料或配重将频率调回旧模型。该单层板模型与原闭合翼盒具有不同的承载机制。'
        '在缺少设备、燃油和载荷质量之前，结果仅代表结构自重模态，不能作为完整飞行质量状态。', '',
        '本轮不进行静力刚度、强度、屈曲、静气弹、颤振、气动网格、模态数量或求解容差收敛验证；'
        '不进行控制设计，也不更换原结构及既有ASE模型的采用关系。', '',
        'GUI加载：sol103/main_sol103.bdf及同目录main_sol103.op2。振型图是归一化形态，显示最大平移0.45 m。']
    if s.get('gui_input_check', {}).get('conm2_validator_warning_count'):
        lines += ['', '标准pyNastran读卡已完成。当前安装版本的CONM2验证器对积惯量采用的符号与Nastran惯量张量不同，'
            '会对部分零质量转动惯量卡给出负特征值提示；本程序按Nastran符号在双精度下另行核验，实际张量半正定，'
            'MSC原生结果无对应惯量警告。此提示不影响本次BDF读取，未据此修改材料或求解结果。']
    if rows:
        elastic = [r for r in rows if r['classification'] == 'ELASTIC']
        low = [r for r in elastic if r['frequency_hz'] < 1.]
        central = [r['elastic_order'] for r in elastic[:20] if 'carrythrough' in r.get('peak_component', '')]
        lines += ['', f'本版共有{len(low)}阶弹性模态低于1 Hz，第一弹性频率{elastic[0]["frequency_hz"]:.8g} Hz。'
            f'前20阶中，弹性阶次{central}的最大平移位于中央贯通板或其边界。'
            '这说明本版单层板与局部安装连接存在显著柔性。主翼／尾翼低频面外运动、舵面弦向差动及中央板局部波形均可辨认，'
            '但不能据此确认它已满足实际飞行载荷下的刚度要求。后续结构设计应重点核查中央板支撑及舵面安装的物理合理性，'
            '本轮不通过人为提高刚度消除这些低频结果。']
    (analysis/'concept_modal_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run_concept(config, *, run_requested=False):
    if config.beam_plate_concept_sol103.get('model_variant') == 'physical_box_beam_lumped_mass':
        from Nastran.beam_plate_mass_sol103 import run_mass_concept
        return run_mass_concept(config, run_requested=run_requested)
    if config.beam_plate_concept_sol103.get('model_variant') == 'physical_box_beam':
        from Nastran.beam_plate_physical import run_physical
        return run_physical(config, run_requested=run_requested)
    options = settings(config)
    root, source = options['root'], options['source']
    protected = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in source.rglob('*') if p.is_file()}
    root.mkdir(parents=True, exist_ok=True)
    directory = root/'sol103'; directory.mkdir(exist_ok=True)
    summary = dict(label=LABEL, status='PREPARING', native_status='NOT_RUN', numerical_status='NOT_RUN',
        engineering_status='NOT_REVIEWED', adoption_status='INDEPENDENT_CONCEPT_MODEL',
        run_requested=run_requested, solver_calls=0, final_case='sol103', final_directory=str(directory),
        normal_modes=50, normalization='MASS', mesh_status='NOT_RUN', tolerance_status='NOT_RUN',
        modal_count_status='NOT_RUN', mass_case='STRUCTURAL_SELF_WEIGHT_ONLY',
        sources=dict(structure=str(source/'structure.bdf'), modal_result_use='NOT_REUSED'),
        gui=dict(bdf=str(directory/'main_sol103.bdf'), op2=str(directory/'main_sol103.op2')))
    previous = root/'results_analysis/analysis_summary.json'
    if previous.is_file():
        old = json.loads(previous.read_text(encoding='utf-8'))
        notes = list(old.get('previous_run_notes', []))
        if old.get('status') == 'FAIL' and old.get('error') and old['error'][:400] not in notes:
            notes.append(old['error'][:400])
        summary['previous_run_notes'] = notes
    review_path = root/'results_analysis/modal_frequencies.csv'
    previous_review = []
    if review_path.is_file():
        with review_path.open(encoding='utf-8-sig', newline='') as stream:
            previous_review = list(csv.DictReader(stream))
    summary['modal_shift_scale_hz'] = options['modal_shift_scale_hz']
    summary['mass_matrix_formulation'] = 'COUPMASS_1_PLUS_KNOWN_TRANSVERSE_BEAM_ROTARY_INERTIA'
    builder = None; rows = []; table = None
    try:
        prior = json.loads((source/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        require(prior.get('modal_status') == 'PASS', 'Source structural identity has no accepted modal record.')
        builder = Builder(source, options['shell_target_edge_m'])
        builder.build()
        summary['precheck'] = precheck(builder.model)
        mass = material_mass(builder.model)
        with preserve_identical_inputs([root/'structure.bdf', directory/'main_sol103.bdf']):
            builder.model.write_bdf(str(root/'structure.bdf'), size=16)
            write_case_control_deck(directory/'main_sol103.bdf', 103, 'MA37 concept beam plate self weight free free', [],
                ['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1', 'METHOD=1', 'DISPLACEMENT(PLOT)=ALL'],
                ['PARAM,POST,-1', 'PARAM,GRDPNT,0', 'PARAM,COUPMASS,1',
                 f'EIGRL,1,,,50,,,{options["modal_shift_scale_hz"]},MASS', "INCLUDE '../structure.bdf'"])
        from pyNastran.bdf.bdf import BDF
        # CONM2.validate in this pyNastran version tests unsigned products in
        # float32; precheck uses the signed tensor in float64 instead.
        reread = BDF(debug=False); reread.read_bdf(str(root/'structure.bdf'), punch=True, validate=False)
        precheck(reread)
        checked = material_mass(reread)
        require(all(np.allclose(mass[k], checked[k], rtol=1e-10, atol=1e-9)
                    for k in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')), 'Material mass changed on BDF roundtrip.')
        builder.model = reread
        summary.update(mass_properties=checked, input_status='PASS',
            height_interpolations=builder.height_interpolations,
            maximum_station_adjustment_m=builder.maximum_station_adjustment_m,
            fuselage_section_model='FRAME_OUTLINE_SINGLE_CELL_BEAM_NO_FUSELAGE_SHELLS',
            fuselage_frame_stations_m=[r[0] for r in builder.frame_profiles],
            fuselage_section_interpolation='LINEAR_PROPERTIES_WITH_GEOMETRIC_ENVELOPE_SCALING_AT_ENDS',
            source_structural_mass_kg=prior['mass_properties']['mass_kg'])
        if run_requested:
            inputs = [root/'structure.bdf', directory/'main_sol103.bdf']
            reused = False
            if fresh_native(directory, 103, inputs):
                try:
                    modal, rows, table = read_modes(reread, directory, checked)
                    reused = modal['status'] == 'PASS'
                except (ValueError, RuntimeError):
                    pass
            summary['reused_native'] = reused
            if not reused:
                summary['solver_calls'] += 1
                result = run_nastran(directory, config, bdf_filename='main_sol103.bdf')
                require(result.returncode == 0 and not result.has_fatal and not result.timed_out,
                        'Native Nastran execution did not complete normally.')
                summary['native_status'] = 'NORMAL_END_PENDING_VALIDATION'
                require(fresh_native(directory, 103, inputs), 'Native outputs predate concept inputs.')
                modal, rows, table = read_modes(reread, directory, checked)
                summary['elapsed_seconds'] = result.elapsed_seconds
            summary.update(native_status='PASS', modal=modal, numerical_status=modal['status'])
            descriptions(builder, rows, table)
            summary['status'] = 'PASS' if modal['status'] == 'PASS' else 'FAIL'
            summary['engineering_status'] = 'MODE_SHAPES_REQUIRE_REVIEW'
            if reuse_shape_review(rows, previous_review, reused):
                summary['engineering_status'] = 'FIRST_CONCEPT_REVIEWED_WITH_FLEXIBILITY_LIMITATIONS'
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
    except Exception as exc:
        if summary['solver_calls'] and summary['native_status'] == 'NOT_RUN':
            summary['native_status'] = 'FAIL'
        if summary['native_status'] == 'NORMAL_END_PENDING_VALIDATION':
            summary['native_status'] = 'NORMAL_END_WITH_FAILED_VALIDATION'
        summary.update(status='FAIL', error=str(exc),
            numerical_status='FAIL' if summary['native_status'] in ('PASS', 'NORMAL_END_WITH_FAILED_VALIDATION') else 'NOT_RUN')
        if summary.get('input_status') != 'PASS':
            summary['input_status'] = 'FAIL'
        print('Concept SOL103 failed: '+str(exc), flush=True)
    finally:
        summary['source_preservation_status'] = 'PASS' if all(p.is_file() and
            (p.stat().st_size, p.stat().st_mtime_ns) == stamp for p, stamp in protected.items()) else 'FAIL'
        if summary['source_preservation_status'] != 'PASS':
            summary.update(status='FAIL', numerical_status='FAIL', error='Protected source files changed.')
        publish(root, summary, builder if summary.get('input_status') == 'PASS' else None, rows, table)
    return summary
