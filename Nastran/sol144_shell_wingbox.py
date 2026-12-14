"""Concept-design modal review and native Ma=4 trim of the shell wing box."""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np

from Nastran.caero_convergence import nested_refinement
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.output_layout import describe_task_directory, output_entry, write_result_text
from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, plot_modes, shape_diagnostics
from Nastran.sol144_ma4 import FLIGHT, comparison_rows
from Nastran.sol144_results import write_csv
from Nastran.structure_native import _connection_rows_accepted, _op2, native_mass_properties_f06
from Nastran.structure_sections import SKIN_PIDS, _connection_audit, _model_mass
from Nastran.structure_trim import (_read_structure, _solve_job, derivative_contributions,
                                    prepare_job)
from Nastran.structure_verification import write_rows


LABEL = 'CONCEPT_DESIGN_SHELL_WINGBOX_TRIM'
MODE_COUNT = 20
GROUPS = {
    '主翼及变形翼': ('l_wing', 'r_wing', 'l_m_wing', 'r_m_wing'),
    '平尾': ('l_tail', 'r_tail'),
    '操纵面': ('l_aileron', 'r_aileron', 'elev', 'l_rudder', 'r_rudder'),
    '机身': ('fuselage',),
}


def describe_modes(model, table, rows):
    """Describe surface translations and chordwise variation, without a MAC gate."""
    positions = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    components = {name: set() for name in SKIN_PIDS}
    by_pid = {pid: name for name, pid in SKIN_PIDS.items()}
    for element in model.elements.values():
        if element.pid in by_pid and element.type in ('CTRIA3', 'CQUAD4'):
            components[by_pid[element.pid]].update(element.node_ids)
    diagnostics = {row['mode']: row for row in shape_diagnostics(model, table, rows)}
    elastic = sorted((row for row in rows if row['classification'] == 'ELASTIC'),
                     key=lambda row: (row['frequency_hz'], row['mode']))[:MODE_COUNT]
    indices_by_mode = {int(mode): index for index, mode in enumerate(table.modes)}
    for order, row in enumerate(elastic, 1):
        index = indices_by_mode[row['mode']]
        u = np.asarray(table.data[index, :, :3], dtype=float)
        power = {name: float(np.sum(u[[positions[n] for n in ids]]**2))
                 for name, ids in components.items() if ids}
        group = max(GROUPS, key=lambda name: sum(power.get(c, 0.) for c in GROUPS[name]))
        dominant = max((name for name in GROUPS[group] if name in power), key=power.get)
        node_ids = sorted(components[dominant])
        xyz = np.array([model.nodes[n].xyz for n in node_ids])
        vector = u[[positions[n] for n in node_ids]]
        direction = 'XYZ'[int(np.argmax(np.sum(vector**2, axis=0)))]
        # Fit vertical displacement against local chord in spanwise strips.
        # The ratio describes shape only; it is not an acceptance threshold.
        twists, bending = [], []
        if direction == 'Z' and group in ('主翼及变形翼', '平尾', '操纵面'):
            span = np.abs(xyz[:, 1])
            bounds = np.linspace(span.min(), span.max()+1e-10, 9)
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                mask = (span >= lo) & (span < hi)
                if np.count_nonzero(mask) < 6:
                    continue
                x = xyz[mask, 0]
                matrix = np.column_stack((np.ones(len(x)), x-x.mean()))
                w, slope = np.linalg.lstsq(matrix, vector[mask, 2], rcond=None)[0]
                bending.append(w)
                twists.append(.5*np.ptp(x)*slope)
        ratio = float(np.linalg.norm(twists)/max(np.linalg.norm(bending), 1e-30)) if twists else None
        if ratio is not None:
            character = '弯扭耦合' if ratio >= .35 else '竖向弯曲为主'
        else:
            character = {'X': '纵向／面内运动', 'Y': '侧向／面内运动', 'Z': '竖向运动'}[direction]
        cue = diagnostics[row['mode']]
        row.update(elastic_order=order, dominant_group=group, dominant_component=dominant,
            dominant_translation_axis=direction, chordwise_twist_to_bending_ratio=ratio if ratio is not None else '',
            interpretation=f'{group}{character}；峰值位于{cue["peak_component"]}。',
            peak_grid=cue['peak_grid'], peak_component=cue['peak_component'],
            node_translation_participation_ratio=cue['node_translation_participation_ratio'],
            localization_hint=cue['status'], review_status='USABLE_FOR_CONCEPT_TRIM')
    return elastic


def review_modal_source(source, destination):
    source = Path(source).resolve()
    for name in ('structure.bdf', 'main_sol103.bdf', 'main_sol103.f06', 'main_sol103.f04',
                 'main_sol103.log', 'main_sol103.op2'):
        path = source/name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing modal source: {path}')
    messages = '\n'.join((source/f'main_sol103.{suffix}').read_text(errors='replace')
                         for suffix in ('f06', 'f04', 'log'))
    if 'FATAL' in messages.upper() or 'END OF JOB' not in messages or 'Analysis complete' not in messages:
        raise ValueError('Modal source did not complete normally.')
    if any((source/'main_sol103.op2').stat().st_mtime_ns < (source/name).stat().st_mtime_ns
           for name in ('main_sol103.bdf', 'structure.bdf')):
        raise ValueError('Modal inputs are newer than the native OP2; rerun the new structure SOL103.')
    model = _read_structure(source/'structure.bdf')
    if (model.spcs or model.spcadds or model.mpcs or model.mpcadds or model.suport
            or model.suport1 or model.loads or model.load_combinations):
        raise ValueError('The modal source must be free-free and unloaded.')
    connections = _connection_audit(model)
    if not _connection_rows_accepted(connections):
        raise ValueError('Disconnected material or missing connection GRID.')
    if any(not np.isfinite(node.xyz).all() for node in model.nodes.values()):
        raise ValueError('Nonfinite structural coordinates.')
    ledger = _model_mass(model)
    native = native_mass_properties_f06(source/'main_sol103.f06')
    if any(row['status'] != 'PASS' for row in mass_checks(ledger, native, 'rebuilt')):
        raise ValueError('Structural mass, CG or inertia does not agree with the modal source.')
    if np.min(np.linalg.eigvalsh(ledger['inertia_cg_kg_m2'])) <= 0:
        raise ValueError('Structural inertia is not positive definite.')
    output = _op2(source/'main_sol103.op2', ['eigenvectors'])
    if len(output.eigenvectors) != 1:
        raise ValueError('Missing or ambiguous native eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    native_grids = {int(n) for n, kind in table.node_gridtype if int(kind) == 1}
    if set(model.nodes) != native_grids:
        raise ValueError('Native OP2 GRID identities differ from the structural source.')
    records = read_modal_eigenvalues_f06(source/'main_sol103.f06')
    rows, check = classify_modes(records, model, table, 'rebuilt', source/'main_sol103.f06',
                                 minimum_elastic=MODE_COUNT)
    write_rows(destination/'modal_frequencies.csv', rows)
    if check['status'] != 'PASS':
        raise ValueError(f'Modal anomalies prevent trim: {check}')
    reviewed = describe_modes(model, table, rows)
    print('Reusing native SOL103; rendering the first 20 elastic modes...', flush=True)
    figures = plot_modes(model, table, reviewed, destination, 'rebuilt', mode_count=MODE_COUNT)
    for row, figure in zip(reviewed, figures):
        row.update(image=Path(figure['image']).name, display_factor=figure['display_factor'])
    write_rows(destination/'modal_frequencies.csv',
               [row for row in rows if row['classification'] == 'RIGID_BODY']+reviewed)
    masses = [{**{'source': origin}, **{key: value[key] for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')}}
              for origin, value in (('MATERIAL_INTEGRATION', ledger), ('NATIVE_SOL103_F06', native))]
    write_rows(destination/'structure_mass_properties.csv', masses)
    return dict(status='USABLE_FOR_CONCEPT_TRIM', source_dir=str(source), check=check,
        mass_properties=masses[0], modes=reviewed, structure=source/'structure.bdf', model=model)


def aerodynamic_meshes(bundle, config, *, counts=(7296, 29184)):
    with Path(bundle).open('rb') as stream:
        model = pickle.load(stream)['model']
    meshes = {}
    for _ in range(5):
        count = sum(len(patch.box_ids) for patch in model.patches)
        if count in counts:
            meshes[count] = model
        if count >= max(counts):
            break
        model = nested_refinement(model, config)
    if set(meshes) != set(counts):
        raise ValueError('Expected nested aerodynamic meshes with box counts: '+str(counts))
    return meshes


def displacement_summary(case, model, caero):
    if len(case['displacements']) != 1:
        raise ValueError('Expected one static displacement table.')
    table = next(iter(case['displacements'].values()))
    if table.data.shape[0] != 1:
        raise ValueError('Expected one native static trim state.')
    ids = [(i, int(n)) for i, (n, kind) in enumerate(table.node_gridtype)
           if int(kind) == 1 and int(n) in model.nodes]
    translations = np.asarray(table.data[0, [i for i, _ in ids], :3], dtype=float)
    peak = int(np.argmax(np.linalg.norm(translations, axis=1)))
    positions = {n: i for i, (_, n) in enumerate(ids)}
    coupled = sorted({nid for nodes in caero.spline_structural_nodes.values() for nid in nodes})
    xyz = np.array([model.nodes[nid].xyz for nid in coupled])
    xyz -= xyz.mean(axis=0)
    mapping = np.zeros((len(coupled), 3, 6)); mapping[:, :, :3] = np.eye(3)
    x, y, z = xyz.T
    mapping[:, 0, 4], mapping[:, 0, 5] = z, -y
    mapping[:, 1, 3], mapping[:, 1, 5] = -z, x
    mapping[:, 2, 3], mapping[:, 2, 4] = y, -x
    mapping = mapping.reshape(-1, 6)
    u = translations[[positions[nid] for nid in coupled]]
    q = np.linalg.lstsq(mapping, u.ravel(), rcond=None)[0]
    residual = u-(mapping@q).reshape(-1, 3)
    return dict(case=Path(case['directory']).name,
        max_native_translation_m=float(np.linalg.norm(translations[peak])), peak_grid=ids[peak][1],
        max_coupled_translation_m=float(np.linalg.norm(u, axis=1).max()),
        max_coupled_rigid_fit_residual_m=float(np.linalg.norm(residual, axis=1).max()),
        fitted_rigid_rotation_rad=q[3:].tolist(),
        residual_definition='GEOMETRIC_RIGID_MOTION_FIT_ON_SPLINE_GRIDS',
        source_op2=str(Path(case['directory'])/'main_sol144.op2'))


def write_report(root, summary, review, final, contributions, mesh_rows, tolerance_rows):
    lines = ['# MA37 无帽梁壳翼盒：20阶模态与Ma=4配平', '',
        f'计算状态：**{summary["status"]}**。用于概念设计阶段的结构与气动弹性优化。', '',
        '## 模型与计算方法', '',
        '采用闭合承力壳翼盒，沿用当前壳厚度、材料和连接；仅计壳、梁材料自重。'
        '新结构独立检查，不进行新旧振型匹配，也不以旧模型频率为目标。', '',
        'Ma=4，高度10 km，T=226.649 K，ρ=0.01801 kg/m³，P=1171.95 Pa，a=301.8057 m/s；'
        'V=1207.2228 m/s，q=13123.768934 Pa。九个升力面采用ZONA51，机身气动力忽略。'
        '攻角固定10°，舵偏与垂向载荷因子自由求解。', '']
    if review:
        mass = review['mass_properties']
        lines += [f'结构质量：{mass["mass_kg"]:.6f} kg；质心（BASIC，m）：{mass["cg_m"]}。', '',
            '## 前20阶弹性模态', '',
            '六阶刚体运动独立识别；未发现额外近零机构或负弹性特征值。'
            '表中形态由表面平移和展向条带弦向变化辅助识别，结合图检查。'
            '振型采用原生质量归一化，图中放大比例仅用于显示。', '',
            '| 弹性阶次 | 原生编号 | 频率 Hz | 主要形态 | 振型图 |', '|---:|---:|---:|---|---|']
        for row in review['modes']:
            lines.append(f'| {row["elastic_order"]} | {row["mode"]} | {row["frequency_hz"]:.6f} | '
                         f'{row["interpretation"]} | [查看]({row["image"]}) |')
        lines += ['', f'模态判断：**{review["status"]}**。前20阶运动位置与承力构件对应，'
            '局部振型提示用于解释形态，不作为统一的频率或集中度门槛。', '']
    if final:
        lines += ['## 配平与变形', '',
            f'最终结果目录：`{Path(final["directory"]).name}`。', '',
            f'舵偏：{float(final["trim"]["ELEV"]["value_deg"]):.8g}°；'
            f'垂向载荷因子：{float(final["trim"]["URDD3"]["normal_load_factor"]):.8g}。', '',
            '| 坐标系／系数 | 刚性 | 弹性增量 | 弹性总量 |', '|---|---:|---:|---:|']
        for row in final['coefficients']:
            if (row['coordinate_system'], row['coefficient']) in [('WIND', 'CL'), ('WIND', 'CD'), ('BODY', 'CZ'), ('BODY', 'CMY')]:
                lines.append(f'| {row["coordinate_system"]}/{row["coefficient"]} | {row["rigid"]:.9g} | '
                             f'{row["elastic_increment"]:.9g} | {row["elastic_total"]:.9g} |')
        displacement = final['displacement_summary']
        lines += ['', f'原生最大平移：{1000*displacement["max_native_translation_m"]:.6g} mm；'
            f'气动耦合节点去除拟合刚体运动后的最大残差：'
            f'{1000*displacement["max_coupled_rigid_fit_residual_m"]:.6g} mm。', '',
            '刚性列与弹性列采用同一配平攻角、舵偏和加速度状态，差值用于分离弹性作用。'
            '拟合刚体运动后的位移残差用于解释结构变形，不改变原生配平结果。', '',
            '## 弹性增量的来源', '',
            '| 系数 | 攻角贡献 | 加速度贡献 | 舵偏贡献 | 合计 |', '|---|---:|---:|---:|---:|']
        for coefficient in ('CZ', 'CMY'):
            values = {row['variable']: row['increment_contribution'] for row in contributions
                      if row['coefficient'] == coefficient}
            lines.append(f'| {coefficient} | {values["ANGLEA"]:.9g} | {values["URDD3"]:.9g} | '
                         f'{values["ELEV"]:.9g} | {values["SUM"]:.9g} |')
        for coefficient in ('CL', 'CD'):
            row = next(r for r in final['coefficients'] if r['coordinate_system']=='WIND' and r['coefficient']==coefficient)
            relative = abs(row['elastic_increment']/row['rigid']) if row['rigid'] else None
            lines.append(f'{coefficient}弹性增量相对刚性量的幅值：{relative:.4%}。' if relative is not None
                         else f'{coefficient}刚性量接近零，采用绝对增量解释。')
        cz = {row['variable']: row['increment_contribution'] for row in contributions
              if row['coefficient'] == 'CZ'}
        if cz['ANGLEA'] and cz['ANGLEA']*(cz['URDD3']+cz['ELEV']) < 0:
            cancellation = abs((cz['URDD3']+cz['ELEV'])/cz['ANGLEA'])
            lines += ['', f'CZ的加速度与舵偏贡献合计抵消了攻角贡献的{cancellation:.2%}，'
                '因此净弹性增量明显小于各单项贡献。这一抵消由原生导数与配平变量重构，'
                '并已与原生弹性增量核对。']
        lines += ['', '最大平移反映弯曲和整体运动，不能直接等同于气动入射角变化；'
            '总气动力增量还取决于局部弦向变形及配平贡献。'
            '当前俯仰力矩的弹性增量几乎抵消了刚性残余力矩，不能将所有弹性作用都描述为很小。', '']
        cx = next((r for r in final['coefficients'] if r['coordinate_system']=='BODY'
                   and r['coefficient']=='CX'), None)
        if cx is not None and cx['rigid'] == cx['elastic_total'] == 0:
            lines += ['本算例BODY/CX为零，CL与CD来自法向气动力按攻角的投影，'
                '所以两者相对增量相同；此处CD不代表含机身气动力的完整飞机阻力。', '']
    lines += ['## 数值检查', '',
        f'气动网格比较：**{summary.get("mesh_status", "NOT_RUN")}**；'
        f'求解容差复核：**{summary.get("solver_tolerance_status", "NOT_RUN")}**。', '',
        '7296与29184个box比较沿用严格小于5%的相对量规则；近零量使用现有绝对量规则。'
        '容差复核沿用既有判据。', '']
    if mesh_rows:
        relative = max((row for row in mesh_rows if row.get('relative_difference') is not None
                        and row.get('criterion') != 'ABSOLUTE'),
                       key=lambda row: row['relative_difference'], default=None)
        if relative is not None:
            lines += [f'网格比较共{len(mesh_rows)}项，最大相对变化为'
                f'{relative["relative_difference"]:.4%}（{relative["label"]}）。', '']
    if tolerance_rows:
        lines += [f'容差复核共{len(tolerance_rows)}项，最大绝对变化为'
            f'{max(row["absolute_difference"] for row in tolerance_rows):.6g}；'
            '零差值表示原生打印精度内一致。', '']
    failed = [row for row in mesh_rows+tolerance_rows if row['status'] != 'PASS']
    if failed:
        lines += ['| 未通过指标 | 相对变化 | 绝对变化 |', '|---|---:|---:|']
        lines += [f'| {row["label"]} | {row.get("relative_difference", "")} | {row["absolute_difference"]} |' for row in failed]
    if summary.get('error'):
        lines += ['', f'失败原因：{summary["error"]}。']
    write_result_text(root/'sol144_shell_wingbox_report.md', '\n'.join(lines)+'\n', encoding='utf-8')


@output_entry
def run_trim(config, *, run_requested=False):
    root = config.output_dir_path.resolve()
    settings = config.sol144_shell_wingbox
    summary = dict(label=LABEL, status='PREPARING', run_requested=bool(run_requested),
        flight_condition=FLIGHT, modal_status='NOT_CHECKED', jobs={})
    review, final, contributions, mesh_rows, tolerance_rows = None, None, [], [], []
    # Overwrite only this entry's summaries; preparation/failure cannot inherit success.
    for name, fields in [('modal_frequencies.csv', ('mode', 'frequency_hz', 'classification')),
        ('structure_mass_properties.csv', ('source', 'mass_kg', 'cg_m')),
        ('trim_states.csv', ('case', 'status', 'elev_deg', 'normal_load_factor')),
        ('sol144_aerodynamic_coefficients.csv', ('coordinate_system', 'coefficient', 'rigid', 'elastic_increment', 'elastic_total')),
        ('sol144_aerodynamic_forces.csv', ('component', 'quantity', 'rigid', 'elastic_increment', 'elastic_total')),
        ('elastic_increment_contributions.csv', ('coefficient', 'variable', 'increment_contribution')),
        ('mesh_convergence.csv', ('label', 'status')),
        ('solver_tolerance.csv', ('label', 'status')),
        ('static_displacements.csv', ('case', 'max_native_translation_m'))]:
        write_rows(root/name, [], fields)
    try:
        review = review_modal_source(settings['modal_source_dir'], root)
        summary.update(modal_status=review['status'], modal_source_dir=review['source_dir'],
            modal_check=review['check'], mass_properties=review['mass_properties'])
        mass, cg = review['mass_properties']['mass_kg'], tuple(review['mass_properties']['cg_m'])
        meshes = aerodynamic_meshes(settings['caero_bundle'], config)
        cases, states, deformations = [], [], []
        for name, count, tolerance in [('mesh_7296', 7296, config.sol144_aestol),
                ('mesh_29184', 29184, config.sol144_aestol),
                ('tolerance_1e-9', 29184, min(config.sol144_aestol, 1e-9))]:
            directory = root/name
            local = copy.deepcopy(config); local.sol144_aestol = tolerance
            job = dict(status='PREPARING', solution=144, directory=str(directory),
                       box_count=count, sol144_aestol=tolerance)
            summary['jobs'][name] = job
            describe_task_directory(directory, '新壳翼盒固定攻角配平；两档气动网格及收紧AESTOL分别比较。',
                parameters={'气动box数': count, 'AESTOL': tolerance}, inputs=[review['structure']], state=job)
            write_result_text(directory/'analysis_summary.json', json.dumps(
                dict(job, status='RUNNING' if run_requested else 'PREPARING'), indent=2), encoding='utf-8')
            if not run_requested:
                prepare_job(local, review['structure'], meshes[count], mass, cg, directory, compact=True)
                job['status'] = 'PREPARED_NOT_RUN'
                continue
            job['status'] = 'RUNNING'
            case = _solve_job(local, review['structure'], meshes[count], mass, cg, directory, compact=True)
            deformation = displacement_summary(case, review['model'], meshes[count])
            case['displacement_summary'] = deformation
            job.update(status='PASS', elapsed_seconds=case['elapsed_seconds'], balance=case['balance'])
            states.append(dict(case['balance'], case=name, status='PASS', mass_kg=mass,
                elev_deg=float(case['trim']['ELEV']['value_deg']),
                normal_load_factor=float(case['trim']['URDD3']['normal_load_factor']),
                angle_of_attack_deg=float(case['trim']['ANGLEA']['value_deg']),
                aerodynamic_boxes=count, sol144_aestol=tolerance))
            job['trim_state'] = states[-1]
            deformations.append(deformation)
            cases.append(case)
            write_rows(root/'trim_states.csv', states)
            write_rows(root/'static_displacements.csv', deformations)
            if len(cases) == 2:
                mesh_rows = comparison_rows(cases[0], cases[1], 7296, 29184)
                write_csv(root/'mesh_convergence.csv', mesh_rows)
                summary['mesh_status'] = 'PASS' if all(r['status']=='PASS' for r in mesh_rows) else 'MESH_NOT_CONVERGED'
        if run_requested:
            final = cases[-1]
            tolerance_rows = comparison_rows(cases[-2], final, 29184, 29184, mesh=False)
            write_csv(root/'solver_tolerance.csv', tolerance_rows)
            summary['solver_tolerance_status'] = 'PASS' if all(r['status']=='PASS' for r in tolerance_rows) else 'FAIL'
            contributions = derivative_contributions(final, 'rebuilt')
            write_rows(root/'elastic_increment_contributions.csv', contributions)
            write_csv(root/'sol144_aerodynamic_coefficients.csv', final['coefficients'])
            write_csv(root/'sol144_aerodynamic_forces.csv', final['loads'])
            summary.update(final_directory=final['directory'], trim_state=states[-1],
                status='PASS' if summary['mesh_status']==summary['solver_tolerance_status']=='PASS'
                    and all(r.get('status') != 'FAIL' for r in contributions) else 'NUMERICAL_VALIDATION_FAILED')
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc))
        for job in summary['jobs'].values():
            if job['status'] in ('RUNNING', 'PREPARING'):
                job.update(status='FAIL', error=str(exc))
    finally:
        write_report(root, summary, review, final, contributions, mesh_rows, tolerance_rows)
    return summary
