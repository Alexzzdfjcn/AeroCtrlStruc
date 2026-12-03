"""阶段3B：隔离的本机CBAERO项目、守恒参考量转换与MATLAB入口。"""

import csv
from itertools import product
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from DOE_Calcu_process import run_ma37b_morph_9pt_screening as s
from DOE_Calcu_process.run_ma37b_knee_backsubstitution import FLIGHTS

COEFFICIENTS = ('CX0', 'CX_alpha', 'CX_delta_e', 'CZ0', 'CZ_alpha', 'CZ_delta_e',
                'Cm0', 'Cm_alpha', 'Cm_delta_e', 'CY_beta', 'CY_delta_a',
                'Cl_beta', 'Cl_delta_a', 'Cn_beta', 'Cn_delta_a')
POSITIONS = ((0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2),
             (4, 0), (4, 1), (4, 2), (1, 3), (1, 4), (3, 3), (3, 4), (5, 3), (5, 4))
FULL_NAMES = tuple(f'full_{axis}_{term}' for axis in ('CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn')
                   for term in ('0', 'alpha', 'delta_e', 'beta', 'delta_a'))
VARIANTS = (('De_m15', -15., 0.), ('De_p15', 15., 0.), ('Da_p10', 0., 10.))
BASE = s.REFERENCE.parent
OLD = s.FREEZE.parent


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coefficient_matrix(values):
    matrix = np.zeros((6, 5))
    for index, value in zip(POSITIONS, values):
        matrix[index] = value
    return matrix


def common_reference(matrix, source, target):
    """q消去后的完整6×5力/力矩变换，包含展开点平移和全部诱导交叉项。"""
    result = np.asarray(matrix, float).copy()
    if (all(source[k] == target[k] for k in ('sref', 'cref', 'bref', 'alpha0')) and
            np.array_equal(source['cg'], target['cg'])):
        return result
    result[:, 0] += result[:, 1]*(target['alpha0']-source['alpha0'])
    arm = np.diag([-1., 1., -1.])@(np.asarray(source['cg'])-target['cg'])
    ratio = source['sref']/target['sref']
    ls = np.array([source['bref'], source['cref'], source['bref']])
    lt = np.array([target['bref'], target['cref'], target['bref']])
    result[3:] = ratio*(ls[:, None]*result[3:]+np.cross(arm, result[:3].T).T)/lt[:, None]
    result[:3] *= ratio
    if not np.isfinite(result).all():
        raise ValueError('公共参考量转换产生非有限值')
    return result


def reference(row):
    return dict(sref=row['Sref (m2)'], cref=row['Cref (m)'], bref=row['Bref (m)'],
                cg=[row[k] for k in ('Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)')],
                alpha0=row['alpha0 (rad)'])


def geometry_state():
    state = s.read_json(s.ANALYSIS/'geometry_9pt_summary.json')
    if state['status'] != 'GEOMETRY_9PT_PASS' or state['points'] != s.points_table():
        raise ValueError('阶段3A尚未通过或有效九点表不一致')
    with (s.ANALYSIS/'geometry_9pt_mass_inertia.csv').open(encoding='utf-8-sig', newline='') as stream:
        csv_rows = list(csv.DictReader(stream))
    if len(csv_rows) != 10 or {r['case'] for r in csv_rows} != {p['name'] for p in s.points_table()}:
        raise ValueError('3A质量CSV的十点身份不完整或重复')
    for p in s.points_table():
        mass = state['cases'][p['name']]['mass_properties']['bare_structure']
        if mass['mass_kg'] != s.MASS:
            raise ValueError('锁定质量改变：'+p['name'])
        row = next(r for r in csv_rows if r['case'] == p['name'])
        for prefix, item in (('bare', mass), ('combined', state['cases'][p['name']]['mass_properties']['combined'])):
            if (abs(float(row[prefix+'_mass_kg'])-item['mass_kg']) >= 1e-8 or
                    max(abs(float(row[f'{prefix}_cg_basic_{axis}_m'])-value)
                        for axis, value in zip('xyz', item['cg_basic_m'])) >= 1e-8 or
                    max(abs(float(row[f'{prefix}_I{axis}_tensor_kg_m2'])-item['inertia_cg_frd_kg_m2'][i][j])
                        for axis, i, j in (('xx',0,0),('yy',1,1),('zz',2,2),('xy',0,1),('xz',0,2),('yz',1,2))) >= 1e-8):
                raise ValueError('3A质量JSON与CSV的FRD张量/质心不一致：'+p['name'])
    s.validate_freeze(s.read_json(s.FREEZE))
    return state


def shape(point, variant='Zero'):
    name = point['name']
    if point['reuse_only']:
        stem = 'MA37B_Base_Knee'+('' if variant == 'Zero' else '_'+variant)
        folder = BASE/variant
        mesh = folder/(stem+'.msh')
    else:
        stem = name+('' if variant == 'Zero' else '_'+variant)
        folder = s.EXTERNAL/name/variant
        mesh = s.EXTERNAL/name/(name+'.msh') if variant == 'Zero' else folder/(stem+'.msh')
    de, da = next(((de, da) for v, de, da in VARIANTS if v == variant), (0., 0.))
    return dict(id=int(name[1:3]), name=stem, folder=folder, msh=mesh,
                parameters=s.BODY, delta_e=de, delta_a=da)


def cases_for(point, geometry, trims=None):
    from DOE_Calcu_process.generate_max37b_conditions import read_flight_points, geometry_reference
    cfg = s.read_json(s.ZERO.parent/'workflow_config.json')
    flights = read_flight_points(cfg['flight_points'])
    if [(p['mach'], p['height'], p.get('load_factor', 1.)) for p in flights] != list(FLIGHTS):
        raise ValueError('五工况与阶段2A不一致')
    refs = geometry_reference(shape(point)['msh'])
    mass = geometry['cases'][point['name']]['mass_properties']['bare_structure']
    # M00原生结果采用旧JSON质心；其与3A积分质心的微量差在后续守恒变换中保留。
    cg = (s.read_json(s.REFERENCE/'structure/results_analysis/mass_properties.json')['cg_m']
          if point['reuse_only'] else mass['cg_basic_m'])
    rows = []
    for p in flights:
        alphas, betas = ([trims[p['mach']]], [0.]) if trims else (p['alphas'], p['betas'])
        for alpha, beta in product(alphas, betas):
            rows.append(dict(case_id=str(len(rows)), height_km=p['height'], mach=p['mach'],
                rho=p['rho'], sound_speed=p['sound'], q_kpa=p['q_kpa'], q_bar=p['q_kpa']/100.,
                mass_kg=s.MASS, cg_m=cg, load_factor=p.get('load_factor', 1.),
                sref=refs[0], cref=refs[1], bref=refs[2], alpha_deg=alpha, beta_deg=beta))
    return rows


def prepare_projects(point, variants, cases):
    import batch_max37b_cbaero as batch
    from prepare_max37b_cbaero import plan_projects, write_project
    cfg = s.read_json(s.ZERO.parent/'workflow_config.json')
    for variant in variants:
        item = shape(point, variant)
        for ma, _, _ in FLIGHTS:
            plans = plan_projects([item], {item['name']: [c for c in cases if c['mach'] == ma]},
                                  cfg['templates_by_mach'][str(ma)])
            for plan in plans:
                write_project(plan)
                refs, axes = batch.read_control(plan['input'])
                batch.prepare_text(dict(input=plan['input'], mesh=plan['mesh'], references=refs, axes=axes),
                                   batch.load_template(cfg['setup']))


def run_projects(root, state, resume):
    import batch_max37b_cbaero as batch
    from cbaero_native_compat import supported
    executable = batch.program('cbaero')
    if not supported(executable):
        raise ValueError('本轮只允许已逐字节确认的本机CBAERO 6.0.5')
    original = batch._run_solver_once
    def counted(*args, **kwargs):
        state['external_calls']['CBAERO'] += 1
        s.write_json(s.ANALYSIS/'cbaero_9pt_summary.json', state)
        return original(*args, **kwargs)
    batch._run_solver_once = counted
    try:
        args = ['--root', str(root), '--solver-mode', 'auto', '--run']
        if resume:
            args.append('--resume')
        if batch.main(args):
            raise RuntimeError('CBAERO项目未通过；失败现场保留：'+str(root))
    finally:
        batch._run_solver_once = original


def extract_variant(point, variant, cases):
    from extract_cbaero_coefficients import load_completion_records, extract_project, COEFFICIENTS as raw_names
    from prepare_max37b_cbaero import project_tag
    item = shape(point, variant)
    records = load_completion_records(item['folder'])
    rows = []
    for ma, height, _ in FLIGHTS:
        group = [c for c in cases if c['mach'] == ma]
        tag = project_tag(height, ma)
        path = item['folder']/'CBAERO'/tag/(item['name']+'_'+tag+'.cbaero')
        record = records.get(path.relative_to(item['folder']).as_posix())
        values = extract_project(path, item, group, record)
        if 'CBAERO v6.0.5' not in path.with_suffix('.solver.log').read_text(errors='replace'):
            raise ValueError('原生日志版本不为6.0.5：'+str(path))
        for case in group:
            rows.append(dict(case, **dict(zip(raw_names, values[int(case['case_id'])]))))
    return rows


def alpha_reference(point, geometry):
    from extract_cbaero_coefficients import calculate_alpha_trim, COEFFICIENTS as raw_names
    cases = cases_for(point, geometry)
    rows = extract_variant(point, 'Zero', cases)
    points = []
    for ma, _, _ in FLIGHTS:
        group = [c for c in cases if c['mach'] == ma]
        values = {int(r['case_id']): tuple(r[c] for c in raw_names) for r in rows if r['mach'] == ma}
        alpha, note = calculate_alpha_trim(group, values, s.MASS, group[0]['load_factor'])
        if alpha is None:
            raise ValueError(point['name']+': '+note)
        points.append(dict(group[0], alpha_deg=alpha, note=note))
    return points, rows


def fastpanel(point, alpha, state=None, resume=True):
    import batch_max37b_cbaero as batch
    import ma37b_lowar_fastpanel_beta as fp
    from prepare_ma37b_base_cbaero import write_content
    item = shape(point)
    folder = BASE/'FastPanel' if point['reuse_only'] else s.EXTERNAL/point['name']/'FastPanel'
    path = folder/(item['name']+'_FastPanel.cbaero')
    movement = None
    if state is not None:
        folder.mkdir(exist_ok=True)
        zero = item['folder']/'CBAERO/H5km_Ma0p6'/(item['name']+'_H5km_Ma0p6.cbaero')
        control = fp.replace_axis(zero.read_text(encoding='ascii'), 'Angle of Attack', [alpha])
        control = fp.replace_axis(control, 'Angle of SideSlip', [0., 5.])
        write_content(path, control.encode('ascii'))
        write_content(path.with_suffix('.msh'), item['msh'].read_bytes())
        template = batch.load_template(s.ZERO.parent/'FastPanel_reference/reference.stp')
        setup, movement = fp.mapped_wakes(template['data']['.stp'].decode('ascii'),
            fp.mesh_points(template['source'].with_suffix('.msh')), fp.mesh_points(item['msh']))
        refs, axes = batch.read_control(path)
        batch.prepare_text(dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes),
                           dict(template, data=dict(template['data'], **{'.stp': setup.encode('ascii')})))
        run_projects(folder, state, resume)
    records = s.read_json(folder/'results_analysis/analysis_summary.json')['projects']
    refs, axes = batch.read_control(path)
    zero_path = item['folder']/'CBAERO/H5km_Ma0p6'/(item['name']+'_H5km_Ma0p6.cbaero')
    zero_refs, zero_axes = batch.read_control(zero_path)
    if (axes[0] != (.6,) or axes[1] != zero_axes[1] or axes[3] != (0., 5.) or
            len(axes[2]) != 1 or abs(axes[2][0]-alpha) >= 1e-10 or
            any(abs(refs[k]-zero_refs[k]) >= 1e-12 for k in ('Sref','Cref','Bref','X_cg','Y_cg','Z_cg')) or
            path.with_suffix('.msh').read_bytes() != item['msh'].read_bytes()):
        raise ValueError('FastPanel的网格/参考量/alpha_ref/侧滑工况与Zero不一致')
    if 'CBAERO v6.0.5' not in path.with_suffix('.solver.log').read_text(errors='replace'):
        raise ValueError('FastPanel原生日志版本不为6.0.5')
    project = dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes)
    batch.verify_reusable_result(project, next(r for r in records if Path(r['project']).name == path.name))
    return fp.native_values(project), movement


def extract_model(point, geometry):
    import ma37b_base_workflow as base
    import build_max37b_aero_coefficients as build
    import ma37b_lowar_fastpanel_beta as fp
    from extract_cbaero_coefficients import COEFFICIENTS as raw_names, EXTRA_HEADERS, SUCCESS
    points, raw_zero = alpha_reference(point, geometry)
    trims = {p['mach']: p['alpha_deg'] for p in points}
    headers = base.condition_headers(dict(columns=list(base.BODY_COLUMNS), structure_config=True))
    def convert(variant, rows):
        item = shape(point, variant)
        return [dict(zip((*headers, *EXTRA_HEADERS), [int(r['case_id']), *s.BODY,
            r['sref'], r['cref'], r['bref'], base.cg_text(r['cg_m']), r['height_km'], r['rho'],
            r['sound_speed'], r['mach'], r['q_kpa'], r['alpha_deg'], r['beta_deg'], item['delta_e'],
            item['delta_a'], r['mass_kg'], r['load_factor'], trims[r['mach']],
            *(r[c] for c in raw_names), item['id'], variant, SUCCESS, ''])) for r in rows]
    zero = convert('Zero', raw_zero)
    delta = []
    for variant, _, _ in VARIANTS:
        delta.extend(convert(variant, extract_variant(point, variant, cases_for(point, geometry, trims))))
    item = shape(point)
    sheets, _ = build.make_sheets(zero, delta, [item], {item['name']: points}, item['folder'],
        shape(point, 'De_p15')['folder'], parameter_columns=base.BODY_COLUMNS, condition_headers=headers,
        identifier=build.BASE_IDENTIFIER)
    table = next(v for v in sheets if v['name'] == '模型系数')
    values, _ = fastpanel(point, trims[.6])
    c0, _, _ = build.curve_at([r for r in zero if r['Ma'] == .6 and r['Beta (deg)'] == 0], trims[.6], 0)
    beta, _ = fp.combined_beta(c0, values[0], values[1], trims[.6])
    rows = []
    for values in table['rows']:
        row = dict(zip(table['headers'], values))
        if row['Ma'] == .6:
            row.update(zip(('CY_beta', 'Cl_beta', 'Cn_beta'), (beta[4], beta[6], beta[8])))
            row['适用状态'] = 'Low AR纵向/舵效 + Fast Panel侧滑增量'
            row['质量提示'] = '同alpha_ref的Fast Panel侧滑0/+5度增量；定常局部近似，工程精度未独立验证'
            if c0[1] < 0:
                row['质量提示'] += '；CD<0原值保留'
        from prepare_max37b_cbaero import project_tag
        control = item['folder']/'CBAERO'/project_tag(row['H (km)'], row['Ma'])
        control = control/(item['name']+'_'+control.name+'.cbaero')
        text = control.read_text(encoding='ascii')
        flow_type = int(re.search(r'(?m)^\s*flotyp\s*=\s*(\d+)', text).group(1))
        setup = control.with_suffix('.stp').read_text(encoding='ascii')
        low_method = int(re.search(r'(?m)^LowSpeedMethod:\s*(\d+)', setup).group(1))
        row.update(case=point['name'], m_wing_SF_deg=point['parameters'][0],
                   m_wing_HL_mm=point['parameters'][1], tail_deg=point['parameters'][2],
                   Flow_Type=flow_type, LowSpeedMethod=low_method,
                   beta_method='Fast_Panel_0_to_5deg' if row['Ma'] == .6 else 'native_0_to_2deg',
                   completion_state='OUTPUT_CHECKS_PASSED',
                   n_z=next(n for m, _, n in FLIGHTS if m == row['Ma']))
        if not all(math.isfinite(row[c]) for c in COEFFICIENTS):
            raise ValueError('15系数缺失：'+point['name'])
        rows.append(row)
    return rows


def common_tables(native):
    from openpyxl import load_workbook
    book = load_workbook(BASE/'results_analysis/NSGA2_Knee_native_aero_coefficients.xlsx', read_only=True, data_only=True)
    try:
        table = list(book['模型系数'].values)
        old = [dict(zip(table[0], r)) for r in table[1:]]
    finally:
        book.close()
    errors = [abs(r[c]-next(o for o in old if o['Ma'] == r['Ma'])[c])
              for r in native if r['case'] == 'M00_ref' for c in COEFFICIENTS]
    if max(errors) >= 1e-12:
        raise ValueError('M00原生75系数不能复现阶段2A工作簿')
    frozen = s.read_json(s.FREEZE)
    with Path(frozen['fluent_coefficients']).open(encoding='utf-8-sig', newline='') as stream:
        fluent = list(csv.DictReader(stream))
    result, wrench_errors, roundtrip_errors = [], [], []
    for row in native:
        baseline = next(r for r in native if r['case'] == 'M00_ref' and r['Ma'] == row['Ma'])
        target = reference(baseline)
        own = reference(row)
        original = coefficient_matrix([row[c] for c in COEFFICIENTS])
        transformed = common_reference(original, own, target)
        roundtrip_errors.append(float(np.max(np.abs(common_reference(transformed, target, own)-original))))
        alpha = target['alpha0']+.03
        src = original@np.array([1., alpha-own['alpha0'], .07, .04, .05])
        dst = transformed@np.array([1., alpha-target['alpha0'], .07, .04, .05])
        force = own['sref']*src[:3]
        arm = np.diag([-1., 1., -1.])@(np.asarray(own['cg'])-target['cg'])
        moment = own['sref']*np.array([own['bref'], own['cref'], own['bref']])*src[3:]+np.cross(arm, force)
        wrench_errors.append(float(np.max(np.abs(np.r_[target['sref']*dst[:3]-force,
            target['sref']*np.array([target['bref'], target['cref'], target['bref']])*dst[3:]-moment]))))
        delta = transformed-coefficient_matrix([baseline[c] for c in COEFFICIENTS])
        high = next(f for f in fluent if float(f['mach']) == row['Ma'])
        if (abs(float(high['alpha_ref_deg'])-baseline['alpha_trim (deg)']) >= 1e-10 or
                abs(float(high['mass_kg'])-s.MASS) >= 1e-8 or
                str(high['complete_five_states']).lower() not in ('true', '1')):
            raise ValueError('冻结Fluent的参考攻角、质量或五状态覆盖不一致')
        anchor = coefficient_matrix([float(high[c+('_per_rad' if '_' in c else '')]) for c in COEFFICIENTS])
        anchored = anchor+delta
        result.append(dict(case=row['case'], Ma=row['Ma'], alpha_ref_deg=math.degrees(target['alpha0']),
            alpha_native_ref_deg=row['alpha_trim (deg)'], Sref_native_m2=own['sref'],
            Cref_native_m=own['cref'], Bref_native_m=own['bref'],
            Sref_common_m2=target['sref'], Cref_common_m=target['cref'], Bref_common_m=target['bref'],
            **{f'cg_common_{a}_m': v for a, v in zip('xyz', target['cg'])},
            **{f'true_bare_cg_{a}_m': row[k] for a, k in zip('xyz', ('Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)'))},
            **{f'delta_cg_{a}_m': row[k]-v for a, k, v in zip('xyz', ('Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)'), target['cg'])},
            **{f'CBAERO_common_{c}': transformed[i] for c, i in zip(COEFFICIENTS, POSITIONS)},
            **{f'dCBAERO_common_{c}': delta[i] for c, i in zip(COEFFICIENTS, POSITIONS)},
            **{c: anchored[i] for c, i in zip(COEFFICIENTS, POSITIONS)},
            **dict(zip(FULL_NAMES, anchored.ravel())),
            **{f'delta_{c}': v for c, v in zip(FULL_NAMES, delta.ravel())},
            interpretation='BaseFluent_plus_dCBAERO_Sensitivity_NOT_MORPHED_CFD_ACCEPTANCE'))
    anchor_error = max(abs(r[c]-float(next(f for f in fluent if float(f['mach']) == r['Ma'])[c+('_per_rad' if '_' in c else '')]))
                       for r in result if r['case'] == 'M00_ref' for c in COEFFICIENTS)
    if anchor_error >= 1e-10:
        raise ValueError('M00敏感性参考不能精确复现冻结Fluent系数')
    if max(wrench_errors) >= 1e-10 or max(roundtrip_errors) >= 1e-12:
        raise ValueError('实际50行公共参考量力/力矩守恒或往返检查失败')
    return result, dict(M00_native_75_coefficient_max_abs_error=max(errors),
                        M00_Fluent_anchor_75_coefficient_max_abs_error=anchor_error,
                        maximum_wrench_conservation_abs_error_q_equals_one=max(wrench_errors),
                        maximum_reference_roundtrip_abs_error=max(roundtrip_errors),
                        reference_transform='FULL_6_BY_5_FRD_WRENCH_AND_ALPHA_ORIGIN')


def write_task_description(state):
    text = (f'本次采用父级任务 MA37B_Morph_9pt_Screening；阶段3B/{state.get("stage", "cbaero")}，状态{state["status"]}。\n'
        f'报告和综合结果唯一位置：{s.ANALYSIS}；阶段3A已GEOMETRY_9PT_PASS并经用户确认Gemini21/21验收。\n'
        '原生网格7283节点/14562三角形/zone4–13；参数有效范围[-40,40]deg/[0,2500]mm/[-25,30]deg。\n'
        '阶段3B不重跑结构检查；每点裸结构31535.26710577486kg，非结构4000kg@BASIC[7.350,0,0]m；采用3A分布/内禀惯量。\n'
        '入口：DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage cbaero --run --resume，后接--stage evaluate --run --resume。\n'
        f'{s.SOURCE} -> Sculptor_source只读来源工作副本；{s.FREEZE} -> 冻结机身参数/采用质量预算。\n'
        f'{s.REFERENCE} -> M00_ref原生网格、21项气动和旧2B质量JSON只读；{s.ZERO.parent} -> 飞行工况及templates_by_mach/FastPanel设置只读。\n'
        f'{OLD} -> 冻结Fluent系数与旧硬件回放只读；geometry_9pt_summary.json及geometry_9pt_mass_inertia.csv -> 各点精确硬件。\n'
        'M01_center先跑通，随后M02_m40_0_m25..M09_p40_2500_p30串行；每点根部CAS/MSH及structure为3A继承，本次不重写。\n'
        '各有效点/Zero/CBAERO为5个零舵偏项目；De_m15、De_p15、Da_p10为3个偏舵原生Sculptor及各5个CBAERO项目；FastPanel为Ma0.6侧滑0/+5度项目。\n'
        'alpha_reference.json为各点93个Zero工况提取的5个升力平衡攻角；不是联立俯仰配平；189个新项目/990个原生工况。\n'
        'CBAERO沿用阶段2A气动设置/容差，本机6.0.5；direct兼容保护与已识别析构失败的单次cases复核沿用原批处理，无线程/方法新增调参。\n'
        '网格映射误差<1e-6m且有向面积>0；M00原生75系数误差<1e-12、Fluent锚定<1e-10、旧2B硬件回放<1e-9、Steiner合成<1e-8。\n'
        'evaluate读取100个工况（2轨x10点x5Ma），R1沿用20Hz/0.70、dt0.002s/15s及同一默认Bryson LQI；失败逐例保留，不能解释为工程通过。\n'
        'MATLAB配平原容差1e-8、Jacobian步长减半误差1e-6、极点判断尺度1e-7/s；载荷舵限20deg与严格1g物理舵限30deg分别检查。\n'
        'M02_m40_0_m30排除证据只读；M00_ref/structure是前序包络检查副本，本次不参与写入；其它既有预检/历史任务目录本次未参与。\n'
        f'本阶段累计调用：{state.get("external_calls",{})}；Nastran、Pointwise、Fluent、SSH均禁止启动。\n')
    if state.get('stage') == 'evaluate':
        text += (f'本次evaluate调用：{state.get("this_invocation_external_calls",{})}；'
                 f'检查点复用{state.get("checkpoint_reused_cases",0):g}/100工况，本次新计算{state.get("computed_cases_this_invocation",0):g}工况。'
                 '先前27份网格与189项目已完成，本次只读复用；未重新启动Sculptor/CBAERO或其它禁止软件。\n')
    for root in (s.OUTPUT, s.EXTERNAL):
        (root/'任务说明.txt').write_text(text, encoding='utf-8')


def run_cbaero_stage(run=False, resume=False, postprocess=False):
    geometry = geometry_state()
    if not run and not postprocess:
        return dict(status='PREPARED_NOT_RUN', stage='cbaero', required_projects=189, new_meshes=27)
    before = s.source_snapshot()
    path = s.ANALYSIS/'cbaero_9pt_summary.json'
    previous = s.read_json(path) if path.exists() else {}
    state = dict(status='CBAERO_9PT_RUNNING', stage='cbaero', summary_filename=path.name,
        external_calls=previous.get('external_calls', dict(Sculptor=0, CBAERO=0, MATLAB=0, Nastran=0, Pointwise=0, Fluent=0, SSH=0)),
        cases=previous.get('cases', {}), required_projects=189, read_only_M00_projects=21,
        geometry_acceptance='GEOMETRY_9PT_PASS_USER_CONFIRMED_GEMINI_21_OF_21', failure_reasons=[])
    if postprocess and previous.get('source_protection'):
        state['native_execution_source_protection'] = previous.get('native_execution_source_protection', previous['source_protection'])
    write_task_description(state)
    try:
        for point in s.points_table()[1:]:
            name = point['name']
            case = state['cases'].setdefault(name, dict(meshes={}))
            if run:
                zero = s.read_native_msh(shape(point)['msh'])
                original = s.read_native_msh(s.ZERO/(s.ZERO.name+'.msh'))
                for variant, de, da in VARIANTS:
                    item = shape(point, variant)
                    mesh = s.native_geometry(dict(point, name=item['name']), item['folder'], state,
                                             delta_e=de, delta_a=da)
                    field = s.load_fields(point, de, da)
                    checks = dict(surface=s.surface_check(mesh, zero), mapping=s.field_check(field, original, mesh),
                                  oriented_area=s.oriented_area_check(field, original, mesh), hinges=s.hinge_check(mesh, zero))
                    case['meshes'][variant] = checks
                    s.write_json(path, state)
                    if any(checks[k]['status'] != 'PASS' for k in ('surface', 'mapping', 'oriented_area')):
                        raise ValueError(name+'/'+variant+': 偏舵几何拓扑/流形/有向面积检查失败')
                prepare_projects(point, ['Zero'], cases_for(point, geometry))
                run_projects(shape(point)['folder'], state, resume)
            points, _ = alpha_reference(point, geometry)
            alpha_path = s.EXTERNAL/name/'alpha_reference.json'
            if alpha_path.exists():
                if s.read_json(alpha_path) != points:
                    raise ValueError('已有alpha_reference.json与当前原生Zero提取不同，未覆盖：'+name)
            elif run:
                s.write_json(alpha_path, points)
            else:
                raise FileNotFoundError(alpha_path)
            if run:
                trims = {p['mach']: p['alpha_deg'] for p in points}
                prepare_projects(point, [v for v, _, _ in VARIANTS], cases_for(point, geometry, trims))
                for variant, _, _ in VARIANTS:
                    run_projects(shape(point, variant)['folder'], state, resume)
                _, movement = fastpanel(point, trims[.6], state, resume)
                case['wake_anchor_max_movement_m'] = movement
            case['coefficients'] = extract_model(point, geometry)
            projects = []
            for variant in ('Zero', *(v for v, _, _ in VARIANTS), 'FastPanel'):
                folder = (s.EXTERNAL/name/'FastPanel' if variant == 'FastPanel' else shape(point, variant)['folder'])
                for record in s.read_json(folder/'results_analysis/analysis_summary.json')['projects']:
                    projects.append(dict(variant=variant, **record, input=str(folder/record['project'])))
            if len(projects) != 21 or sum(r['case_count'] for r in projects) != 110 or any(
                    r['state'] != 'OUTPUT_CHECKS_PASSED' or r['native_exit_code'] != 0 for r in projects):
                raise ValueError('21项目/110工况正常完成记录不完整：'+name)
            case['projects'] = projects
            case['status'] = 'OUTPUT_CHECKS_PASSED'
            s.write_json(path, state)
            print('CBAERO_POINT_VALIDATED '+name+' 21/21', flush=True)
        native = extract_model(s.points_table()[0], geometry)
        for point in s.points_table()[1:]:
            native.extend(state['cases'][point['name']]['coefficients'])
        common, checks = common_tables(native)
        write_csv(s.ANALYSIS/'cbaero_9pt_model_coefficients.csv', native)
        write_csv(s.ANALYSIS/'cbaero_9pt_common_ref_delta.csv', common)
        meshes = [m for c in state['cases'].values() for m in c['meshes'].values()]
        if len(meshes) != 27 or any(m[k]['status'] != 'PASS' for m in meshes for k in ('surface', 'mapping', 'oriented_area')):
            raise ValueError('27个偏舵网格完成态不完整，不能采用气动表')
        state.update(status='CBAERO_9PT_PASS', passed_projects=189, native_conditions=990,
            coefficient_rows=len(native), consistency=checks,
            mesh_checks=dict(passed=27, minimum_scalar_area_m2=min(m['surface']['minimum_triangle_area_m2'] for m in meshes),
                nonpositive_oriented_triangles=sum(m['oriented_area']['nonpositive_oriented_triangles'] for m in meshes),
                Da_p10_outer_hinge_status='PASS_POSITIVE_ORIENTED_AREA_AND_UNCHANGED_MANIFOLD',
                definition='9_7/13_11实际相邻面折角/面积逐点保存；全表面对解析法向的正投影排除异常翻转'))
    except Exception as error:
        state.update(status='CBAERO_9PT_BLOCKED_WITH_REASON', failure_reasons=[str(error)])
        print(state['failure_reasons'][0], flush=True)
    finally:
        after = s.source_snapshot()
        state['source_protection'] = dict(status='PASS' if before == after else 'FAIL', checked_files=len(before),
                                         method='IN_MEMORY_SIZE_AND_MTIME_BEFORE_AFTER')
        if run:
            state['native_execution_source_protection'] = dict(state['source_protection'])
        elif postprocess:
            state['postprocess_source_protection'] = dict(state['source_protection'])
            if state.get('native_execution_source_protection', {}).get('status') == 'FAIL':
                state['source_protection']['status'] = 'FAIL'
        if state['source_protection']['status'] != 'PASS':
            state['status'] = 'CBAERO_9PT_BLOCKED_WITH_REASON'
            state['failure_reasons'].append('只读来源保护检查失败')
        s.write_json(path, state)
        s.write_json(s.ANALYSIS/'analysis_summary.json', state)
        write_task_description(state)
    return state


def run_evaluate_stage(run=False, resume=False):
    geometry_state()
    state = s.read_json(s.ANALYSIS/'cbaero_9pt_summary.json')
    if state['status'] != 'CBAERO_9PT_PASS':
        raise ValueError('必须先通过全部九点CBAERO与公共参考量检查')
    if not run:
        return dict(status='PREPARED_NOT_RUN', stage='evaluate', conditions=100)
    before = s.source_snapshot()
    request = dict(native_csv=str(s.ANALYSIS/'cbaero_9pt_model_coefficients.csv'),
        common_csv=str(s.ANALYSIS/'cbaero_9pt_common_ref_delta.csv'),
        geometry_csv=str(s.ANALYSIS/'geometry_9pt_mass_inertia.csv'),
        frozen_mat=str(OLD/'knee_backsubstitution_results.mat'),
        old_mass_json=str(s.REFERENCE/'structure/results_analysis/mass_properties.json'),
        output_dir=str(s.ANALYSIS), resume=resume, implementation_version=1)
    s.write_json(s.OUTPUT/'evaluation_request.json', request)
    matlab = shutil.which('matlab') or r'D:\Program Files\MATLAB\R2026b\bin\matlab.exe'
    command = "addpath('"+str(s.PROJECT/'matlab/rigid6dof').replace("'", "''")+"');run_morph_9pt_screening_eval('"+str(s.OUTPUT/'evaluation_request.json').replace("'", "''")+"');"
    state['external_calls']['MATLAB'] += 1
    s.write_json(s.ANALYSIS/'cbaero_9pt_summary.json', state)
    try:
        with (s.ANALYSIS/'matlab_screening_evaluation.log').open('wb') as stream:
            subprocess.run([matlab, '-batch', command], cwd=s.OUTPUT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = s.read_json(s.ANALYSIS/'screening_9pt_summary.json')
    finally:
        protection = dict(status='PASS' if before == s.source_snapshot() else 'FAIL', checked_files=len(before),
                          method='IN_MEMORY_SIZE_AND_MTIME_BEFORE_AFTER')
        s.write_json(s.ANALYSIS/'evaluation_protection.json', protection)
    result.update(stage='evaluate', external_calls=state['external_calls'], source_protection=protection,
                  this_invocation_external_calls=dict(Sculptor=0,CBAERO=0,MATLAB=1,Nastran=0,Pointwise=0,Fluent=0,SSH=0))
    if protection['status'] != 'PASS':
        result['status'] = 'EVALUATION_FAILED_SOURCE_PROTECTION'
        s.write_json(s.ANALYSIS/'analysis_summary.json', result)
        return result
    s.write_json(s.ANALYSIS/'analysis_summary.json', result)
    from DOE_Calcu_process.ma37b_morph_screening_results import write_screening_artifacts
    write_screening_artifacts(result, state)
    return result
