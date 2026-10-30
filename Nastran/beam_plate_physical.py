"""Scoped physical-box-beam branch of the existing concept SOL103 entry."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.beam_plate_concept import (write_csv, read_modes, descriptions, draw,
    reuse_shape_review)
from Nastran.beam_plate_geometry import material_mass, require
from Nastran.beam_plate_physical_geometry import PhysicalBuilder, check_settings, physical_precheck
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.modal_diagnostics import _modal_energy_records
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.structure_native import _op2


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def continuity_check(builder):
    """Verify both material spars cross the centre and reach both wing roots."""
    result = []
    for parts, label in (({'l_wing', 'r_wing', 'l_m_wing', 'r_m_wing', 'main_carrythrough'}, 'main'),
                         ({'l_tail', 'r_tail', 'tail_carrythrough'}, 'tails')):
        for side in (1, 2):
            ids = [s['element_id'] for s in builder.sections if s['component'] in parts and s.get('spar_side') == side]
            graph = defaultdict(set)
            for eid in ids:
                a, b = builder.model.elements[eid].node_ids
                graph[a].add(b); graph[b].add(a)
            require(bool(graph), 'Missing physical carrythrough spar.')
            seen = set(); pending = [next(iter(graph))]
            while pending:
                n = pending.pop()
                if n not in seen:
                    seen.add(n); pending.extend(graph[n]-seen)
            y = [builder.model.nodes[n].xyz[1] for n in seen]
            require(seen == set(graph) and min(y) < 0 < max(y) and min(abs(v) for v in y) < 1e-7,
                    'A physical front/rear spar is interrupted through the carrythrough.')
            result.append(dict(panel=label, spar_side=side, status='PASS', elements=len(ids),
                minimum_y_m=float(min(y)), maximum_y_m=float(max(y))))
    return result


def modal_energy(builder, directory, modes):
    out = _op2(directory/'main_sol103.op2', ['strain_energy.*'])
    energy = defaultdict(lambda: defaultdict(float)); covered = defaultdict(set)
    elastic = {r['mode'] for r in modes if r['classification'] == 'ELASTIC'}
    for tables in vars(out.op2_results.strain_energy).values():
        if not isinstance(tables, dict):
            continue
        for table in tables.values():
            for mode, eid, value in _modal_energy_records(table):
                if mode not in elastic:
                    continue
                require(eid in builder.roles, 'Unmapped physical modal-energy element '+str(eid))
                scale = next(r['eigenvalue']/2 for r in modes if r['mode'] == mode)
                require(value >= -1e-10*max(abs(scale), 1.), 'Significant negative physical element strain energy.')
                role, comp = builder.roles[eid]
                energy[mode][(comp, role)] += value
                covered[mode].add(eid)
    rows = []
    for mode in modes:
        if mode['classification'] != 'ELASTIC':
            continue
        number = mode['mode']; total = sum(energy[number].values())
        require(total > 0 and covered[number] == set(builder.model.elements), 'Incomplete physical modal strain-energy coverage.')
        expected = mode['eigenvalue']/2
        error = abs(total-expected)/max(abs(expected), 1e-30)
        require(error < 1e-3, 'Native modal strain energy differs from MASS-normalized eigenvalue/2.')
        selected = sorted(energy[number].items(), key=lambda p: p[1], reverse=True)
        mode['component_energy'] = [dict(component=c, role=r, fraction=float(v/total)) for (c, r), v in selected]
        mode['strain_energy_relative_error'] = float(error)
        for (comp, role), value in selected:
            rows.append(dict(mode=number, component=comp, role=role, strain_energy_J=float(value),
                fraction=float(value/total), total_energy_J=float(total), eigenvalue_half_relative_error=float(error)))
    return rows


def validate_mode_table(rows, table):
    require(np.isfinite(table.data).all(), 'Nonfinite physical modal vectors.')
    require([r['mode'] for r in rows] == list(map(int, table.modes)) == list(range(1, 51)),
            'Physical F06/OP2 mode numbering differs.')
    require(all(np.isfinite([r['eigenvalue'], r['frequency_hz'], r['generalized_mass']]).all() for r in rows),
            'Nonfinite physical native modal values.')
    require(all(r['eigenvalue'] > 0 for r in rows if r['classification'] == 'ELASTIC'),
            'A physical elastic mode has a nonpositive eigenvalue.')


def frequency_estimates(builder):
    """Independent beam Rayleigh and simply-supported plate scale references."""
    model = builder.model
    data = [(e, builder.roles[eid], e.Mass(), e.Centroid()) for eid, e in model.elements.items()]
    result = []
    for parts, family, panel_name in (({'l_wing', 'l_m_wing', 'l_aileron'}, 'main', 'main'),
                                       ({'l_tail'}, 'tail', 'tails')):
        material = [(e, role, mass, point) for e, (role, comp), mass, point in data if comp in parts]
        primary = [(e, mass, point) for e, role, mass, point in material if role == 'spar']
        points = np.array([model.nodes[n].xyz for e, _, _ in primary for n in e.node_ids])
        root, tip = abs(points[:, 1]).min(), abs(points[:, 1]).max(); L = tip-root
        require(L > 0, 'Zero span in independent frequency estimate.')
        curvature_energy = torsion_energy = mass_bend = mass_twist = 0.
        panels = [p for p in builder.panels if p['name'] == panel_name or p['name'] == 'l_m_wing']
        for e, role, mass, point in material:
            distance = float(np.clip(abs(point[1])-root, 0., L))
            f = distance**2*(3*L-distance)/(2*L**3)
            mass_bend += mass*f*f
            panel = min(panels, key=lambda p: min(abs(r['y']-point[1]) for r in p['mesh']))
            row = min(panel['mesh'], key=lambda r: abs(r['y']-point[1]))
            axis = np.mean([model.nodes[builder.spar_node(row, k)].xyz for k in (1, 2)], axis=0)
            radius2 = (point[0]-axis[0])**2+(point[2]-axis[2])**2
            mass_twist += mass*radius2*np.sin(np.pi*distance/(2*L))**2
            if role == 'spar':
                prop = model.properties[e.pid]
                a, b = [model.nodes[n].xyz for n in e.node_ids]
                length = np.linalg.norm(b-a); cosine = abs(b[1]-a[1])/length
                curvature_energy += 70e9*prop.i2[0]*(3*(L-distance)/L**3)**2*length*cosine**4
                torsion_energy += (70e9/2.66)*prop.j[0]*(np.pi/(2*L)*np.cos(np.pi*distance/(2*L)))**2*length*cosine**2
        result += [dict(family=family+'_bending', frequency_hz=float(np.sqrt(curvature_energy/mass_bend)/(2*np.pi)),
                       reference='CANTILEVER_STATIC_SHAPE_RAYLEIGH_PRIMARY_SPARS', span_m=float(L)),
                   dict(family=family+'_torsion', frequency_hz=float(np.sqrt(torsion_energy/mass_twist)/(2*np.pi)),
                       reference='PRIMARY_SPARS_SAINT_VENANT_SINE_TRIAL', span_m=float(L))]
    body = [(e, mass, point) for e, (_, comp), mass, point in data if comp == 'body']
    lo, hi = min(p[0] for _, _, p in body), max(p[0] for _, _, p in body)
    L = hi-lo
    x = np.array([(p[0]-lo)/L for _, _, _, p in data]); masses = np.array([m for _, _, m, _ in data])
    design = np.column_stack((np.ones(len(x)), x))
    coeff = np.linalg.lstsq(design*np.sqrt(masses[:, None]), x*x*np.sqrt(masses), rcond=None)[0]
    shape = x*x-design@coeff
    stiffness = sum(70e9*model.properties[e.pid].i2[0]*e.Length()*(2/L**2)**2 for e, _, _ in body)
    result.append(dict(family='body_bending', frequency_hz=float(np.sqrt(stiffness/np.dot(masses, shape*shape))/(2*np.pi)),
        reference='FREE_FREE_QUADRATIC_RAYLEIGH_RIGID_SPACE_REMOVED_ALL_MATERIAL_MASS', span_m=float(L)))
    panel = next(p for p in builder.panels if p['name'] == 'main')
    pitch = max(np.diff(panel['ribs'])); width = max(r['cuts'][2]-r['cuts'][1] for r in panel['mesh'])
    t = builder.design['plate_thickness_m']; D = 70e9*t**3/(12*(1-.33**2))
    result.append(dict(family='plate_local', frequency_hz=float(np.pi/2*np.sqrt(D/(2700*t))*(pitch**-2+width**-2)),
        reference='SIMPLY_SUPPORTED_RECTANGLE_LARGEST_MAIN_BAY', span_m=float(pitch), chord_m=float(width)))
    return result


def correlate_estimates(estimates, modes):
    checks = []
    for estimate in estimates:
        selected = [r for r in modes if r.get('reference_family') == estimate['family']]
        for row in selected:
            ratio = row['frequency_hz']/estimate['frequency_hz']
            checks.append(dict(family=estimate['family'], mode=row['mode'], native_frequency_hz=row['frequency_hz'],
                estimate_frequency_hz=estimate['frequency_hz'], native_to_estimate_ratio=float(ratio),
                status='PASS_ORDER_OF_MAGNITUDE' if .1 <= ratio <= 10. else 'UNEXPLAINED_ORDER_OF_MAGNITUDE_DIFFERENCE'))
    return checks


def section_motions(builder, rows, table):
    """Signed spar-line section motions in the actual panel tangent frame."""
    if table is None:
        return []
    grids = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
    modes = {int(n): i for i, n in enumerate(table.modes)}
    values = []
    for mode in [r for r in rows if r['classification'] == 'ELASTIC'][:20]:
        motion = np.asarray(table.data[modes[mode['mode']]], dtype=float)
        for panel in builder.panels:
            for row in panel['mesh']:
                front, rear = [builder.spar_node(row, k) for k in (1, 2)]
                chord = builder.model.nodes[rear].xyz-builder.model.nodes[front].xyz
                if np.linalg.norm(chord) < 1e-5:
                    continue
                slope = (panel['z'](row['y']+1e-4)-panel['z'](row['y']-1e-4))/2e-4
                span = np.array([0., 1., slope]); span /= np.linalg.norm(span)
                normal = np.cross(chord, span); normal /= np.linalg.norm(normal)
                a, b = motion[grids[front]], motion[grids[rear]]
                mean = (a+b)/2
                values.append(dict(mode=mode['mode'], panel=panel['name'], station_y_m=float(row['y']),
                    front_grid=front, rear_grid=rear,
                    mean_ux=float(mean[0]), mean_uy=float(mean[1]), mean_uz=float(mean[2]),
                    normal_heave=float(mean[:3]@normal),
                    chord_twist_rad=float((b[:3]-a[:3])@normal/(np.cross(span, chord)@normal)),
                    mean_span_rotation_rad=float(mean[3:]@span),
                    amplitude_basis='MASS_NORMALIZED_EIGENVECTOR_NOT_PHYSICAL_RESPONSE'))
    return values


def publish(root, summary, builder, rows=(), table=None, energy=()):
    analysis = root/'results_analysis'; analysis.mkdir(exist_ok=True)
    if builder is not None and summary.get('input_status') == 'PASS':
        write_csv(analysis/'beam_section_parameters.csv', builder.sections)
        write_csv(analysis/'interface_connections.csv', builder.connections)
        write_csv(analysis/'aileron_seam_nodes.csv', builder.seam_duplicates)
        write_csv(analysis/'spar_position_adjustments.csv', builder.spar_adjustments)
        write_csv(analysis/'rib_stations.csv', [dict(panel=p['name'], station_y_m=y) for p in builder.panels for y in p['ribs']])
        write_csv(analysis/'element_roles.csv', [dict(element_id=eid, role=r, component=c) for eid, (r, c) in builder.roles.items()])
        write_csv(analysis/'plate_parameters.csv', [dict(property_id=p.pid, thickness_m=p.t) for p in builder.model.properties.values() if p.type == 'PSHELL'])
        values = defaultdict(float)
        for eid, e in builder.model.elements.items():
            values[builder.roles[eid][1]] += e.Mass()
        write_csv(analysis/'component_mass.csv', [dict(component=c, mass_kg=float(v)) for c, v in values.items()])
        shaped = rows if table is not None and all('elastic_order' in r and 'translation_squared_xyz_fraction' in r
            for r in rows if r['classification'] == 'ELASTIC') else ()
        draw(builder, analysis, shaped, table if shaped else None)
        write_csv(analysis/'modal_section_motion.csv', section_motions(builder, shaped, table if shaped else None))
    write_csv(analysis/'modal_frequencies.csv', rows)
    write_csv(analysis/'modal_strain_energy.csv', energy)
    write_csv(analysis/'independent_frequency_estimates.csv', summary.get('frequency_estimates', []))
    write_csv(analysis/'frequency_scale_checks.csv', summary.get('frequency_scale_checks', []))
    write_report(root, summary, rows)
    (analysis/'文件说明.txt').write_text(
        '本目录为独立薄壁箱梁—薄板结构自重SOL103。有效状态以analysis_summary.json为准。\n'
        'beam_section_parameters.csv：实际面积m²、惯性矩/闭口扭转常数m⁴、有效剪切面积m²及PBEAM剪切系数。\n'
        'component_mass.csv／plate_parameters.csv：新设计材料自重kg和板厚m；不继承旧质量。\n'
        'rib_stations.csv／interface_connections.csv／aileron_seam_nodes.csv：物理肋站、局部RBE2安装及分开的副翼接缝节点。\n'
        'modal_frequencies.csv：原生编号、特征值、频率Hz、物理刚体识别及前20阶形态解释。\n'
        'modal_strain_energy.csv：原生单元能量按部件与角色汇总，占比及与特征值/2核对。\n'
        'modal_section_motion.csv：前20阶各展向截面的有符号平均平移、法向平移、前后梁弦线转角及节点展向转角；MASS归一化幅值，不是实际响应。\n'
        'independent_frequency_estimates.csv／frequency_scale_checks.csv：独立频率量级参考及按振型身份关联的检查，不是旧模型对照。\n'
        'concept_model_*.png／elastic_mode_*.png／modal_overview.png：模型和前20阶振型；标题标明显示比例。\n'
        'physical_modal_report.md：方法、结果与工程解释。\n'
        f'GUI BDF：{root / "sol103/main_sol103.bdf"}\n'
        +(f'GUI OP2（本次数值检查通过）：{root / "sol103/main_sol103.op2"}\n'
          if summary['numerical_status'] == 'PASS' else '本次未发布有效OP2，不能以历史文件存在判断求解成功。\n')+
        f'本次原生/数值/工程状态：{summary["native_status"]}/{summary["numerical_status"]}/{summary["engineering_status"]}。\n', encoding='utf-8')
    (root/'任务说明.txt').write_text(
        f'最终父级任务：MA37_beam_plate_physical_sol103；算例：sol103；本次状态：{summary["status"]}。\n'
        '入口beam_plate_concept_sol103，分支physical_box_beam；配置project_config_beam_plate_physical_sol103.json。\n'
        '0.30 m网格，50阶MASS，V1/V2空，SHFSCL=8 Hz仅数值估计，MSC默认Lanczos收敛容差。\n'
        f'来源：{summary["source_structure"]} → 仅几何/截面站位及机身闭合框轮廓；不使用其质量、刚度识别或模态结果。\n'
        f'部件角色依赖：{Path(summary["source_structure"]).parent / "results_analysis/revised_element_roles.csv"} → 几何构件及闭合框识别。\n'
        f'梁站位依赖：{root.parent / "MA37_analysis/diagnostics/wing_skeleton_summary.csv"} → 前后梁线与主要截面安装位置；未复用该任务计算结果。\n'
        '顺序：新结构生成/写卡回读 → 仅--run执行SOL103 → 原生/质量/刚体/能量/形态/量级核对。\n'
        '根目录structure.bdf为唯一公共结构；sol103为原生输入输出；results_analysis为必要表图与报告。\n'
        '报告results_analysis/physical_modal_report.md。结构自重口径，无设备/燃油/配重；无SPC、气动、载荷或预应力。\n'
        '来源结构、原4.96t首版、等效模型及其他历史任务本次未参与、不改写、不切换采用关系。\n', encoding='utf-8')
    (analysis/'analysis_summary.json').write_text(json.dumps(plain(summary), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_report(root, s, rows):
    lines = ['# 独立双梁—薄板全机结构与SOL103', '',
        f'本次状态：{s["status"]}；原生：{s["native_status"]}；数值：{s["numerical_status"]}；工程解释：{s["engineering_status"]}。', '',
        '本模型采用1.5 mm单层铝板、4 mm贯通板、显式前后箱梁及横向箱形梁肋。'
        'E=70 GPa，ν=0.33，ρ=2700 kg/m³。五个给定外形厚度作为新设计可用高度，前后梁高为其80%、宽为梁高50%；'
        '横梁高为前后梁高80%、宽为自身高度25%。面积与惯性矩由空心矩形几何计算，J由壁中线闭口公式计算，'
        '有效剪切面积由单位剪流能量积分获得。', '',
        '机身用闭合框几何定义2 mm新设计单室梁，不生成机身蒙皮壳，也不叠加旧框梁质量。'
        '截面属性在有效框站间插值，首尾依实际外形包络缩放。梁轴取形心，横向剪切采用两个方向的有效面积；'
        '截面的非对角剪切柔度记录为近似诊断。', '',
        '主翼及尾翼贯通板采用根部端点构成的直线四边形边界。前后梁连续跨过机身，并以局部RBE2直接连接机身梁站。'
        '副翼保持独立接缝节点，在物理安装站由机翼后梁连接副翼前梁，锁定123456；升降舵仅安装线锁定，舵面保持弹性。', '',
        '本次只执行自由—自由SOL103，50阶MASS，V1/V2空、SHFSCL=8 Hz。COUPMASS=1；'
        '同一梁材料的截面横向转动惯量用零质量CONM2补充，未添加设备、燃油或配重。'
        '独立几何积分质量矩与原生输出采用1e-3相对范数判据；物理刚体识别沿用项目秩、拟合及频谱间隔检查。', '']
    if s.get('error'):
        lines += ['本次未解决问题：'+s['error'], '']
    if s.get('mass_properties'):
        m = s['mass_properties']
        lines += [f'新材料结构自重：{m["mass_kg"]:.6f} kg；质心BASIC坐标：{m["cg_m"]} m。', '',
                  f'模型规模：{s["precheck"]["model_counts"]}。', '',
                  '![模型俯视](concept_model_planform.png)', '', '![三维模型](concept_model_3d.png)']
    if s.get('modal'):
        lines += ['', '| 质量核对量 | 相对范数差 | 状态 |', '|---|---:|---|']
        lines += [f'|{r["quantity"]}|{r["relative_difference"]:.6g}|{r["status"]}|' for r in s['modal']['mass_checks']]
        lines += ['', '物理刚体检查：'+str(s['modal']['modal_check'])+'。']
        fits = [r['rigid_fit_residual'] for r in rows if r['classification'] == 'RIGID_BODY']
        if fits:
            lines += [f'六阶刚体的最大物理拟合残差为{max(fits):.6g}；近零特征值正负号保留在频率表中。'
                      '组件约束检查仅允许六个全机整体运动，没有额外的组件相对刚体运动。']
    if s.get('modal_energy_check'):
        e = s['modal_energy_check']
        lines += [f'全部{e["elastic_modes"]}阶弹性模态均覆盖{e["elements_per_mode"]}个材料单元的原生应变能；'
                  f'能量总和相对λ/2的最大误差为{e["maximum_relative_error"]:.6g}。'
                  'ESE输出阈值取0并保留微小正负能量，避免输出筛选造成构件能量遗漏。']
    elastic = [r for r in rows if r['classification'] == 'ELASTIC']
    if elastic:
        rigid_count = sum(r['classification'] == 'RIGID_BODY' for r in rows)
        lines += ['', f'读取{len(rows)}阶：{rigid_count}阶刚体＋{len(elastic)}阶弹性；最低弹性频率{elastic[0]["frequency_hz"]:.7g} Hz。', '',
                  '| 弹性阶次 | 原生MODE | 频率/Hz | 形态说明 |', '|---|---|---:|---|']
        lines += [f'|{r.get("elastic_order", i)}|{r["mode"]}|{r["frequency_hz"]:.7g}|{r.get("interpretation", "形态检查尚未完成")}|' for i, r in enumerate(elastic[:20], 1)]
        if all('elastic_order' in r for r in elastic[:20]):
            lines += ['', '![前20阶弹性模态](modal_overview.png)']
    if s.get('frequency_estimates'):
        lines += ['', '| 参考类型 | 独立估算/Hz | 假设 |', '|---|---:|---|']
        lines += [f'|{r["family"]}|{r["frequency_hz"]:.6g}|{r["reference"]}|' for r in s['frequency_estimates']]
        lines += ['', '上述估算使用新模型材料和截面。翼面弯曲采用悬臂静挠度试函数，扭转仅含前后梁Saint-Venant项；'
                  '机身采用扣除质量加权刚体空间的自由梁二次试函数；局部板参考简支矩形。'
                  '材料单元质心集中用于试函数积分，悬臂参考不含贯通段及机身柔度。'
                  '它们用于数量级核查，不代表全机相同边界的精确解，也不是与旧模型的等效验收。']
    if s.get('frequency_scale_checks'):
        lines += ['', '| 类型 | 原生MODE | 原生/估算 | 状态 |', '|---|---:|---:|---|']
        lines += [f'|{r["family"]}|{r["mode"]}|{r["native_to_estimate_ratio"]:.5g}|{r["status"]}|' for r in s['frequency_scale_checks']]
    if s['engineering_status'] == 'REVIEWED_STRUCTURAL_SELF_WEIGHT_CONCEPT':
        by_mode = {r['mode']: r for r in elastic}
        def fraction(mode, role, component=None):
            return 100*sum(e['fraction'] for e in by_mode[mode]['component_energy']
                if e['role'] == role and (component is None or e['component'] == component))
        body_reference = next(r['frequency_hz'] for r in s['frequency_estimates'] if r['family'] == 'body_bending')
        lines += ['', '本版在结构自重及当前锁定构型下，未发现明确的机构、断连或超过一个数量级而未解释的频率异常。'
                  '主翼、尾翼弯曲及扭转与独立估算处于相同数量级；局部板—梁肋弯曲在所提取的低阶频带内出现，符合薄板与离散支承共同承载的模型形式。', '',
                  f'MODE 7的主翼贯通梁约占{fraction(7, "spar", "main_carrythrough"):.1f}%应变能；MODE 8、9的尾翼贯通梁分别约占'
                  f'{fraction(8, "spar", "tail_carrythrough"):.1f}%、{fraction(9, "spar", "tail_carrythrough"):.1f}%。'
                  '因此，最低整体弯曲频率受贯通区柔度明显影响，低于不含贯通段柔度的翼面悬臂估算。'
                  f'MODE 11、12中翼肋及贯通肋共同承担约{fraction(11, "rib"):.1f}%、{fraction(12, "rib"):.1f}%应变能，'
                  '说明扭转同时激发弦向梁肋弯曲，不能只用两条梁的GJ解释其频率。', '',
                  'MODE 19及22～26包含贯通区、内翼和根部前缘的多波腹局部弯曲；'
                  f'MODE 24～26的薄板应变能占比为{fraction(24, "single_layer_plate"):.1f}%、'
                  f'{fraction(25, "single_layer_plate"):.1f}%及{fraction(26, "single_layer_plate"):.1f}%。'
                  '这些模态已保留并逐阶说明。若后续需要抑制此类局部振动，应围绕当地支承间距和根部承力布局提出新的物理设计，不能在本轮删除模态或人为调高材料模量。', '',
                  f'自由机身梁的独立弯曲估算约{body_reference:.3g} Hz，高于本次50阶最高频率{elastic[-1]["frequency_hz"]:.6g} Hz；'
                  '本轮未单独确认一支纯机身主导的弯曲模态。'
                  '它只提供截面刚度与全机材料质量的量级参考，不作为已完成的机身动态验证。'
                  '当前一般机身梁保留两个对角有效剪切面积，非对角剪切柔度近似的数值见构件参数表。']
    lines += ['', '前20阶形态解释结合位移图、截面平移/转角及原生构件应变能。归一化图的最大显示平移为0.45 m，'
              '显示倍数逐图标注。局部板模态不自动判失败；数量级差异或未解释的异常不标为工程通过。', '',
              '本版结论仅针对新设计结构自重及低阶动力学。没有开展强度、屈曲、飞行载荷、SOL101、气动、颤振或控制验证。', '',
              f'来源及历史成果保护检查：{s.get("source_preservation_status", "NOT_RUN")}。']
    (root/'results_analysis/physical_modal_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run_physical(config, *, run_requested=False):
    options = check_settings(config); root, source = options['root'], options['source']
    protected_dirs = [source, source.parent/'MA37_beam_plate_concept_sol103', source.parent/'MA37_equivalent_plate_structure']
    protected = {p: (p.stat().st_size, p.stat().st_mtime_ns) for d in protected_dirs for p in d.rglob('*') if p.is_file()}
    directory = root/'sol103'; directory.mkdir(parents=True, exist_ok=True)
    analysis = root/'results_analysis'; analysis.mkdir(exist_ok=True)
    previous = []
    if (analysis/'modal_frequencies.csv').is_file():
        with (analysis/'modal_frequencies.csv').open(encoding='utf-8-sig') as stream:
            previous = list(csv.DictReader(stream))
    s = dict(label='BEAM_PLATE_CONCEPT_SOL103', model_variant='physical_box_beam', status='PREPARING',
        run_requested=run_requested, solver_calls=0, native_status='NOT_RUN', numerical_status='NOT_RUN',
        engineering_status='NOT_REVIEWED', input_status='NOT_RUN', source_structure=str(source/'structure.bdf'),
        final_case='sol103', final_directory=str(directory), mass_case='NEW_MATERIAL_SELF_WEIGHT_ONLY',
        normalization='MASS', normal_modes=50, modal_shift_scale_hz=8., mesh_convergence_status='NOT_RUN',
        modal_count_convergence_status='NOT_RUN', tolerance_convergence_status='NOT_RUN')
    builder = None; rows = []; table = None; energies = []
    try:
        print('Building independent physical box beams and thin plates.', flush=True)
        builder = PhysicalBuilder(source, options['physical_design'], options['shell_target_edge_m'])
        builder.build(); s['precheck'] = physical_precheck(builder)
        s['spar_continuity'] = continuity_check(builder)
        mass = material_mass(builder.model)
        with preserve_identical_inputs([root/'structure.bdf', directory/'main_sol103.bdf']):
            builder.model.write_bdf(str(root/'structure.bdf'), size=16)
            write_case_control_deck(directory/'main_sol103.bdf', 103, 'MA37 physical box beam thin plate free free', [],
                ['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1', 'METHOD=1', 'DISPLACEMENT(PLOT)=ALL', 'ESE(PLOT,THRESH=0.)=ALL'],
                ['PARAM,POST,-1', 'PARAM,GRDPNT,0', 'PARAM,COUPMASS,1', 'PARAM,XFLAG,16384',
                 'EIGRL,1,,,50,,,8.,MASS', "INCLUDE '../structure.bdf'"])
        reread = BDF(debug=False); reread.read_bdf(str(root/'structure.bdf'), punch=True, validate=False)
        builder.model = reread; s['precheck'] = physical_precheck(builder)
        checked = material_mass(reread)
        require(all(np.allclose(mass[k], checked[k], rtol=1e-10, atol=1e-8)
            for k in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')), 'Physical material mass moments changed on BDF roundtrip.')
        s.update(input_status='PASS', mass_properties=checked, physical_design=options['physical_design'])
        s['frequency_estimates'] = frequency_estimates(builder)
        if not run_requested:
            s['status'] = 'PREPARED_NOT_RUN'
            return s
        inputs = [root/'structure.bdf', directory/'main_sol103.bdf']; reused = False
        if fresh_native(directory, 103, inputs):
            try:
                modal, rows, table = read_modes(reread, directory, checked)
                validate_mode_table(rows, table)
                descriptions(builder, rows, table)
                energies = modal_energy(builder, directory, rows)
                reused = modal['status'] == 'PASS'
            except (ValueError, RuntimeError):
                pass
        s['reused_native'] = reused
        if not reused:
            print('Running physical-concept SOL103 (50 MASS modes).', flush=True)
            s['solver_calls'] += 1
            result = run_nastran(directory, config, bdf_filename='main_sol103.bdf')
            require(result.returncode == 0 and not result.has_fatal and not result.timed_out, 'Physical-concept native SOL103 failed.')
            s['native_status'] = 'NORMAL_END_PENDING_VALIDATION'
            require(fresh_native(directory, 103, inputs), 'Physical SOL103 outputs predate current inputs.')
            modal, rows, table = read_modes(reread, directory, checked)
            validate_mode_table(rows, table)
            descriptions(builder, rows, table)
            energies = modal_energy(builder, directory, rows)
        s.update(native_status='PASS', numerical_status=modal['status'], modal=modal)
        s['modal_energy_check'] = dict(status='PASS', elastic_modes=len([r for r in rows if r['classification'] == 'ELASTIC']),
            elements_per_mode=len(reread.elements), maximum_relative_error=max(
                (r['strain_energy_relative_error'] for r in rows if 'strain_energy_relative_error' in r), default=0.))
        reviewed = reuse_shape_review(rows, previous, reused)
        if reused:
            old = {int(r['mode']): r for r in previous}
            for r in rows:
                if r.get('shape_review_status') == 'VISUAL_REVIEWED' and old[r['mode']].get('reference_family'):
                    r['reference_family'] = old[r['mode']]['reference_family']
        s['frequency_scale_checks'] = correlate_estimates(s['frequency_estimates'], rows)
        abnormal = any(r['status'] != 'PASS_ORDER_OF_MAGNITUDE' for r in s['frequency_scale_checks'])
        s['engineering_status'] = ('UNEXPLAINED_FREQUENCY_SCALE' if abnormal else
            'REVIEWED_STRUCTURAL_SELF_WEIGHT_CONCEPT' if reviewed and s['frequency_scale_checks'] else 'FIRST_20_SHAPES_REQUIRE_REVIEW')
        s['shape_review_scope'] = dict(elastic_modes=20 if reviewed else 0,
            evidence='SIGNED_SECTION_MOTIONS_NATIVE_ENERGY_AND_MODE_IMAGES',
            acceptance_scope='CONCEPT_STRUCTURAL_SELF_WEIGHT_LOW_ORDER_DYNAMICS')
        s['status'] = ('FAIL' if modal['status'] != 'PASS' or abnormal else
                       'PASS' if s['engineering_status'] == 'REVIEWED_STRUCTURAL_SELF_WEIGHT_CONCEPT' else
                       'NUMERICAL_PASS_ENGINEERING_REVIEW_PENDING')
    except Exception as exc:
        s.update(status='FAIL', error=str(exc))
        if s['native_status'] == 'NORMAL_END_PENDING_VALIDATION':
            s.update(native_status='NORMAL_END_WITH_FAILED_VALIDATION', numerical_status='FAIL')
        elif s['solver_calls'] and s['native_status'] == 'NOT_RUN':
            s['native_status'] = 'FAIL'
        print('Physical concept: '+str(exc), flush=True)
    finally:
        s['source_preservation_status'] = 'PASS' if all(p.is_file() and (p.stat().st_size, p.stat().st_mtime_ns) == v
            for p, v in protected.items()) else 'FAIL'
        if s['source_preservation_status'] != 'PASS':
            s.update(status='FAIL', error='Protected geometry or historical results changed.')
        publish(root, s, builder, rows, table, energies)
    return s
