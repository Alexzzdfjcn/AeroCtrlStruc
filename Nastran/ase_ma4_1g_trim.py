"""Ma4/30 km one-g CAERO trim followed by a single-point ASE audit."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran import ase_single_point_interface as source_audit
from Nastran import current_flutter as native
from Nastran.ase_single_point_resolution import preserve_snapshot
from Nastran.caero_model import write_trim_solution_summary
from Nastran.cbaero_one_g import check_trim_state
from Nastran.pynastran_adapter import format_bdf_card
from Nastran.runner.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.sol144_results import extract_aerodynamic_results, print_half_width
from Nastran.structure_native import _op2, native_mass_properties_f06
from Nastran.structure_trim import native_mass_check
from Nastran.trim_diagnostics import write_trim_audit
from Nastran.trim_mean_reference import displacement_reference


LABEL = 'ASE_MA4_1G_TRIM'
OUTPUT = 'MA37_internal_plate_Ma4_1g_trim_ase_state_space'
FLIGHT = dict(mach=4., altitude_m=30000., density_kg_m3=.01801,
    velocity_m_s=1207.2228, dynamic_pressure_Pa=13123.768934)


def require(value, message):
    if not value:
        raise ValueError(message)


def settings(config):
    options = config.ase_ma4_1g_trim
    declared = config.output_dir_path
    parent = (config.base_dir/'output').resolve()
    require(declared.name == OUTPUT and not declared.is_symlink() and declared.parent.resolve() == parent,
        'ASE 1g输出目录必须是独立的固定任务目录。')
    root = declared.resolve()
    require(root.parent == parent and root.name == OUTPUT, 'ASE 1g输出目录解析后不安全。')
    require(config.unit_system == 'SI' and options.get('normal_modes') == 50
        and options.get('target_upward_load_factor') == 1., 'ASE 1g模型、单位或载荷因子不一致。')
    for field, value in [('aepress_mach', 4.), ('rho_inf', .01801), ('v_inf', 1207.2228),
                         ('q_inf', 13123.768934), ('sol144_aestol', 1e-8),
                         ('sol144_load_epsilon_limit', 1e-5)]:
        require(math.isclose(float(getattr(config, field)), value, rel_tol=1e-12),
            'ASE 1g配置不一致：'+field)
    require(config.sol144_aesmeth == 'ITER' and config.sol144_aesmaxit == 100
        and config.control_surface_trim_angle_limit_deg == 30., '配平迭代或舵限配置不一致。')
    require(options.get('source_result_dir') == 'output/MA37_internal_plate_revised_Ma4_AoA10'
        and options.get('source_interface_dir') == 'output/MA37_ase_single_point_ma4_interface_resolution',
        'ASE 1g来源不是当前结构与单点接口。')
    require([options.get(k) for k in ('actuator_natural_frequency_hz', 'actuator_damping_ratio',
        'actuator_dc_gain', 'actuator_parameter_status')] == [20., .7, 1., 'VERIFICATION_ONLY']
        and options.get('lag_count_candidates') == [6, 8, 10, 12], '执行机构或RFA候选配置不一致。')
    return root


def trim_control_bytes(source_path):
    original = Path(source_path).read_text(encoding='utf-8')
    marker = original.find('$PARAMS')
    require(marker >= 0 and original.lstrip().startswith('TRIM'), '来源舵面文件缺少原生TRIM或控制卡。')
    fields = ['TRIM', 1, 4., FLIGHT['dynamic_pressure_Pa'], 'PITCH', 0., 'URDD3', -1., 1., 'URDD5', 0.]
    return (''.join(format_bdf_card(fields, size=16))+original[marker:]).encode('utf-8')


def expected_inputs(paths):
    final = paths['source']/'mesh_7296'
    return {'structure.bdf': (paths['source']/'structure.bdf').read_bytes(),
        'mesh_7296/main_sol144.bdf': (final/'main_sol144.bdf').read_bytes(),
        'mesh_7296/constraints.bdf': (final/'constraints.bdf').read_bytes(),
        'mesh_7296/caero_aerodynamic_model.bdf': (final/'caero_aerodynamic_model.bdf').read_bytes(),
        'mesh_7296/caero_trim.bdf': trim_control_bytes(final/'caero_trim.bdf')}


def prepare_inputs(root, expected, *, postprocess_only=False):
    for name, data in expected.items():
        path = root/name
        if postprocess_only:
            require(path.is_file() and path.read_bytes() == data, '纯后处理缺少或不一致的输入：'+str(path))
        elif not path.is_file() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    deck = native._read_model(root/'mesh_7296/caero_trim.bdf')
    require(len(deck.trims) == 1, '1g TRIM卡缺失。')
    trim = next(iter(deck.trims.values()))
    fixed = dict(zip(trim.labels, trim.uxs))
    require(fixed == {'PITCH': 0., 'URDD3': -1., 'URDD5': 0.}
        and np.isclose(trim.mach, 4.) and np.isclose(trim.q, FLIGHT['dynamic_pressure_Pa']),
        '1g TRIM写卡回读不一致。')
    return [root/name for name in expected]


def read_trim_rows(text):
    pattern = (r'^\s*\d+\s+(ANGLEA|PITCH|URDD3|URDD5|ELEV)\s+.*?\b(FIXED|FREE)\s+'
        r'([+-]?[\d.]+[ED][+-]?\d+)\s+(.+?)\s*$')
    matches = re.findall(pattern, text, re.M)
    require(len(matches) == 5 and len({r[0] for r in matches}) == 5, '原生F06配平变量不完整或重复。')
    rows = [dict(label=label, state=state, value=float(value.replace('D', 'E')),
        raw_value=value, units=unit.strip())
        for label, state, value, unit in matches]
    values = {row['label']: row['value'] for row in rows}
    require(np.isfinite(list(values.values())).all(), '原生配平变量非有限。')
    check_trim_state(values, rows, 1.)
    require(all(next(r for r in rows if r['label'] == key)['units'].startswith('RADIANS')
        for key in ('ANGLEA', 'ELEV')), '攻角或舵偏不是rad。')
    return rows, values


def read_one_g(config, source, directory, analysis, *, flight=None, reference_model=None,
               symmetry_diagnostic_only=False):
    text = (directory/'main_sol144.f06').read_text(errors='replace')
    checks = native_mass_check(text, source['mass']['mass_kg'], source['mass']['cg_m'])
    require(all(r['status'] == 'PASS' for r in checks), 'SOL144质量或质心不一致。')
    m = native_mass_properties_f06(directory/'main_sol144.f06')
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        require(np.allclose(m[key], source['native_mass'][key], rtol=2e-6, atol=2e-6),
            'SOL144与SOL103原生质量属性不一致：'+key)
    rows, values = read_trim_rows(text)
    with (analysis/'trim_variables.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['label', 'state', 'value', 'raw_value', 'units'])
        writer.writeheader()
        writer.writerows(rows)
    write_trim_solution_summary(directory/'main_sol144.f06', analysis/'trim_solution_summary.csv', 30.)
    aero = source['aero']
    metadata = SimpleNamespace(monitor_components={p.name: p.label.strip() for p in aero.monitor_points if p.name != 'TOTAL'},
        aeros_reference_values=(aero.aeros.cref, aero.aeros.bref, aero.aeros.sref),
        aeros_reference_origin=source['mass']['cg_m'])
    checked = write_trim_audit(directory/'main_sol144.f06', metadata, config,
        actual_mass_kg=source['mass']['mass_kg'], save_details=False)
    symmetry = [r for r in checked['checks'] if r['check'].startswith('symmetric_load_')]
    numerical = [r for r in checked['checks'] if r['check'] not in ('control_authority', 'small_disturbance_range')
        and not (symmetry_diagnostic_only and r in symmetry)]
    require(numerical and all(r['status'] == 'PASS' for r in numerical),
        'SOL144数值或平衡检查失败：'+str([r for r in numerical if r['status'] != 'PASS']))
    alpha_print = next(row['raw_value'] for row in rows if row['label'] == 'ANGLEA')
    _, _, extraction = extract_aerodynamic_results(directory/'main_sol144.f06',
        directory/'caero_aerodynamic_model.bdf', FLIGHT if flight is None else flight, analysis, native_alpha_rad=values['ANGLEA'],
        native_alpha_half_width_rad=print_half_width(alpha_print))
    output = _op2(directory/'main_sol144.op2', ['displacements'])
    require(len(output.displacements) == 1, '原生静配平位移不唯一。')
    table = next(iter(output.displacements.values()))
    require(table.data.shape == (1, len(table.node_gridtype), 6) and np.isfinite(table.data).all()
        and {int(n) for n, kind in table.node_gridtype if int(kind) == 1} == set(source['model'].nodes),
        '原生静配平位移不完整或非有限。')
    reference = displacement_reference(source['model'] if reference_model is None else reference_model, source['mass']['cg_m'], table,
        constraints=directory/'constraints.bdf')
    require(reference['status'] == 'PASS', '机身平均参考MPC残差未通过。')
    np.savez_compressed(analysis/'trim_displacement.npz', node_gridtype=table.node_gridtype,
        displacement_m_rad=table.data, note='SOL144 native physical grid displacement; reference constraints retained')
    elevator_deg = math.degrees(values['ELEV'])
    return dict(status='PASS', values=values, rows=rows, alpha_deg=math.degrees(values['ANGLEA']),
        elevator_deg=elevator_deg, normal_load_factor=-values['URDD3'],
        elevator_status='WITHIN_ELEVATOR_LIMIT' if abs(elevator_deg) <= 30.+1e-6 else 'OUTSIDE_ELEVATOR_LIMIT',
        elevator_delta_min_deg=-30.-elevator_deg, elevator_delta_max_deg=30.-elevator_deg,
        balance=checked['balance'], numerical_checks=numerical, symmetry_checks=symmetry,
        symmetry_status='PASS' if all(r['status']=='PASS' for r in symmetry) else 'UNRESOLVED_ASYMMETRY',
        extraction_checks=len(extraction),
        physical_warnings=[r for r in checked['checks'] if r['check'] == 'small_disturbance_range' and r['status'] != 'PASS'],
        reference=reference, max_translation_m=float(np.max(np.linalg.norm(table.data[0, :, :3], axis=1))))


def write_outputs(root, summary):
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
        default=source_audit.json_value), encoding='utf-8')
    error = summary.get('error', '')
    trim = summary.get('trim', {})
    lines = ['# Ma4／30 km近似1g配平与单点ASE状态空间', '',
        f'任务状态：**{summary["status"]}**；SOL144数值状态：**{summary["trim_numerical_status"]}**；'
        f'ASE状态空间验证：**{summary["ASE_STATE_SPACE_VALIDATED"]}**。',
        '本任务采用23,489.48 kg带蒙皮结构、Ma4、30 km、q=13123.768934 Pa、7296 box。',
        '仅法向1g和俯仰平衡，不包含机身气动力、推力和完整六自由度平衡。',
        '动力学采用配平偏置的未变形线性模型，不加入配平预应力或变形气动几何。', '']
    if trim:
        lines += ['## 静气弹配平', f'攻角：{trim["alpha_deg"]:.8f}°；舵偏：{trim["elevator_deg"]:.8f}°；'
            f'向上载荷因子：{trim["normal_load_factor"]:.8f}；舵限状态：{trim["elevator_status"]}。',
            f'相对配平点的舵程：{trim["elevator_delta_min_deg"]:.8f}°至{trim["elevator_delta_max_deg"]:.8f}°。',
            f'最大原生平移：{trim["max_translation_m"]:.8g} m；平衡数据见摘要。', '']
        if trim.get('physical_warnings'):
            lines += ['攻角超过原小扰动提示值10°；该提示值不是气动误差界，本次没有验证大攻角线性气动的适用性。', '']
    state = summary.get('ase', {})
    lines += ['## 状态空间', f'状态：{state.get("status", "NOT_RUN")}。',
        '执行机构为20 Hz、阻尼比0.7、增益1的验证假设；IMU为暂定机身框梁节点。',
        '结构阻尼为零；不将六阶刚体结构模态视为完整飞行动力学。',
        '拟合、实现和原生极点均通过后才允许标记已验证；失败结果仅用于诊断。']
    if state.get('selected_lag_count'):
        lines += [f'所选Roger滞后项：{state["selected_lag_count"]}；状态数：{state.get("state_count")}；'
            f'频域拟合：{state.get("rfa_fit_status")}；有效质量：{state.get("effective_mass_status")}；'
            f'实现回收：{state.get("realization_closure_status")}；原生极点：{state.get("native_pole_status")}。',
            f'频带k={state.get("band_k_min"):.6g}～{state.get("band_k_max"):.6g}；'
            f'原生表{state.get("interpolation", {}).get("original_k_count")}点、矩阵导出表'
            f'{state.get("interpolation", {}).get("expanded_k_count")}点，插值对照见native_pk_table_comparison.csv。',
            'RFA各候选、训练／留出／盲检残差和极点对照分别见相关CSV；接近零的重复根按子空间和重数核查。']
        if state.get('native_pole_matching'):
            match = state['native_pole_matching']
            lines += [f'常规原生根匹配通过：{match["regular_pass_count"]}条；'
                f'近零重复实根未确认：{match["unresolved_near_zero_count"]}条。'
                '近零分组尺度为1e-3 s⁻¹，仅用于数值诊断，不能判定飞行稳定性。']
            if 'native_pole_count' in match:
                lines += [f'完整原生结构极点{match["native_pole_count"]}个，其中附加实根'
                          f'{match["supplemental_real_count"]}条。']
            positive = [row for row in match['near_zero_state_roots'] if row['real_per_s'] > 0]
            if positive:
                lines += [f'候选状态空间存在近零正实部，最大值为'
                    f'{max(row["real_per_s"] for row in positive):.6g} s⁻¹；'
                    '其身份尚未确认，不能据此宣称整机稳定或认定已验证的物理失稳。']
        if state.get('maximum_normalized_rms_by_phase'):
            lines += [f'各频率角色最大分块归一化RMS：{state["maximum_normalized_rms_by_phase"]}；'
                f'盲检单点最差误差／限值比：{state["blind_worst_gate_ratio"]:.6g}。']
    if error:
        lines += ['', '## 未完成原因', str(error)]
    if state.get('error'):
        lines += ['', '## 状态空间未完成原因', str(state['error'])]
    (analysis/'ase_1g_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (analysis/'文件说明.txt').write_text('analysis_summary.json：配平及ASE状态。\n'
        'ase_1g_report.md：中文报告。\ntrim_variables.csv及trim_solution_summary.csv：原生配平变量。\n'
        'trim_displacement.npz：原生GRID和静配平位移，平移m、转角rad。\n'
        'sol144_aerodynamic_forces.csv及sol144_aerodynamic_coefficients.csv：载荷与系数。\n'
        'rfa_candidates.csv、rfa_fit_summary.csv及rfa_frequency_residual.csv：RFA候选和频域验收。\n'
        'state_space_native_comparison.csv及native_pk_table_comparison.csv：极点和插值对照。\n'
        'ase_state_space_candidate.npz为未验证候选；状态空间文件仅在对应阶段实际生成时有效。\n', encoding='utf-8')
    (root/'任务说明.txt').write_text('最终采用任务\n'
        f'父级：{root}；算例：mesh_7296；7296 box、AESTOL=1e-8；状态：{summary["status"]}。\n'
        f'报告：{analysis/"ase_1g_report.md"}\n\n任务引用与复用关系\n'
        '内部板修订structure.bdf及已验收SOL103 → 本任务 → 结构与模态输入，只读继承。\n'
        '内部板修订mesh_7296 → 本任务 → 气动几何、操纵面和参考约束，只读继承并重算1g SOL144。\n'
        'Ma4单点接口 → 本任务 → 原生非定常气动力、舵面及暂定IMU映射，只读复用。\n'
        '30 km Ma4 SOL145 → 本任务 → 原生根和基底核对，只读复用。\n'
        '本任务不运行SOL103／145、CBTPS或CBAERO；不恢复已取消宽Mach任务。\n', encoding='utf-8')


def run_ase(config, *, run_requested=False, postprocess_only=False):
    require(not (run_requested and postprocess_only), '--run与--postprocess-only互斥。')
    root = settings(config)
    paths = source_audit.paths_for(config.base_dir)
    interface = config.base_dir/config.ase_ma4_1g_trim['source_interface_dir']
    before = preserve_snapshot(paths, (interface,))
    summary = dict(label=LABEL, status='PREPARING', trim_numerical_status='NOT_RUN',
        ASE_STATE_SPACE_VALIDATED=False, solver_calls=0, final_case=None, final_directory=None,
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        run_requested=bool(run_requested), postprocess_only=bool(postprocess_only), flight=FLIGHT)
    try:
        source_audit.ensure_windows_username()
        _, source, _ = source_audit.load_source(paths)
        interface_summary = source_audit.read_json(interface/'results_analysis/analysis_summary.json')
        require(interface_summary.get('status') == 'PASS_WITH_ASSUMED_IMU'
            and interface_summary.get('full_modal_basis_alignment_status') == 'PASS_PHYSICAL_RECONSTRUCTION',
            '当前结构的50阶基底或暂定IMU接口未通过。')
        inputs = prepare_inputs(root, expected_inputs(paths), postprocess_only=postprocess_only)
        analysis = root/'results_analysis'
        analysis.mkdir(parents=True, exist_ok=True)
        directory = root/'mesh_7296'
        if not (run_requested or postprocess_only):
            summary['status'] = 'PREPARED_NOT_RUN'
        else:
            reuse = fresh_native(directory, 144, inputs)
            if reuse:
                try:
                    native.completed(directory, 'main_sol144', zona=True)
                    trim = read_one_g(config, source, directory, analysis)
                except (ValueError, RuntimeError, OSError):
                    reuse = False
            if not reuse:
                require(not postprocess_only, '纯后处理缺少已完成且通过验收的1g原生结果。')
                summary['solver_calls'] += 1
                print('MSC SOL144 one-g:', directory, flush=True)
                result = run_nastran(directory, config, bdf_filename='main_sol144.bdf')
                native.completed(directory, 'main_sol144', result, zona=True)
                require(fresh_native(directory, 144, inputs), 'SOL144结果早于输入或不完整。')
                trim = read_one_g(config, source, directory, analysis)
            summary.update(trim=trim, trim_numerical_status='PASS', reused_native=reuse)
            if trim['elevator_status'] != 'WITHIN_ELEVATOR_LIMIT':
                summary.update(status='OUTSIDE_ELEVATOR_LIMIT', error='1g配平舵偏越限，不发布可用ASE模型。')
            else:
                from Nastran.ase_ma4_1g_state import run_state
                state = run_state(config, paths, interface, source, trim, analysis)
                summary.update(ase=state, ASE_STATE_SPACE_VALIDATED=bool(state.get('validated')),
                    status='PASS' if state.get('validated') else 'ASE_UNRESOLVED',
                    final_case='mesh_7296', final_directory=str(directory))
        summary['source_preservation_status'] = 'PASS' if before == preserve_snapshot(paths, (interface,)) else 'FAIL'
        require(summary['source_preservation_status'] == 'PASS', '来源目录被修改。')
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc), final_case=None, final_directory=None,
            ASE_STATE_SPACE_VALIDATED=False)
    if summary['status'] in ('FAIL', 'OUTSIDE_ELEVATOR_LIMIT'):
        for name in ('ase_state_space.npz', 'ase_state_space_candidate.npz'):
            path = root/'results_analysis'/name
            if path.is_file():
                path.unlink()
    write_outputs(root, summary)
    return summary
