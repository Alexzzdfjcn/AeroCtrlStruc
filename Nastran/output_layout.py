"""Compact analysis outputs, fixed case directories and legacy result readers."""

from __future__ import annotations

import csv
import io
import json
import shutil
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from Nastran.task_description import write_task_description


ANALYSIS_DIR = 'results_analysis'
ANALYSIS_SUFFIXES = {'.csv', '.md', '.png', '.svg', '.pdf', '.json', '.npz', '.vtk'}
OMITTED_NAMES = {
    'solver_message_audit.csv', 'solver_completion_audit.csv', 'solver_warnings.csv',
    'solver_warning_summary.csv', 'flutter_warning_summary.csv',
    'evidence_manifest.csv', 'reference_evidence.csv', 'frozen_inputs.csv',
    'source_manifest.json', 'run_config.json', 'native_run.json', 'job.json',
    'managed_diagnostics.json', 'latest_run.json', 'screening_summary.json',
    'section_properties.csv', 'section_geometry_audit.csv', 'connection_audit.csv',
    'removed_cap_elements.csv', 'structure_invariants.csv', 'native_mass_validation.csv',
    'modal_figures.csv', 'modal_shape_diagnostics.csv',
    'sol144_extraction_validation.csv', 'pynastran_performance_summary.csv',
    'job_evidence.csv', 'frozen_inputs_before.csv', 'frozen_inputs_after.csv',
    'native_mass_audit.csv', 'root_inventory.csv', 'k_coverage.csv',
    'deliverable_evidence.csv', 'frozen_evidence_audit.csv', 'source_audit.json',
    'reference_inputs.csv',
}
_tables = {}
_texts = {}
_session = ContextVar('analysis_output_session', default=None)


def omitted(path):
    name = Path(path).name.lower()
    if name.endswith('.tmp'):
        name = name[:-4]
    return (name in OMITTED_NAMES or 'hash' in name or name.endswith('_acceptance.csv')
            or name.endswith(('_invariance.csv', '_invariants.csv', '_checks.csv', '_quality.csv')))


def result_path(path):
    """Place a derived artifact alongside its case's other analysis results."""
    path = Path(path)
    suffix = path.with_suffix('').suffix if path.suffix == '.tmp' else path.suffix
    if suffix.lower() not in ANALYSIS_SUFFIXES:
        return path
    if path.parent.name == ANALYSIS_DIR:
        return path
    if path.parent.name == 'diagnostics':
        return path.parent.parent / ANALYSIS_DIR / path.name
    return path.parent / ANALYSIS_DIR / path.name


def locate_result(path):
    """Prefer compact outputs, then read historical root/diagnostics files."""
    path = Path(path)
    new = result_path(path)
    candidates = [new, path]
    if new.parent.name == ANALYSIS_DIR:
        candidates += [new.parent.parent / new.name, new.parent.parent / 'diagnostics' / new.name]
    return next((p for p in candidates if p.is_file()), new)


def result_exists(path):
    key = str(result_path(path).resolve())
    if key in _tables or key in _texts or locate_result(path).exists():
        return True
    if omitted(path) and Path(path).suffix == '.csv':
        try:
            read_rows(path)
            return True
        except FileNotFoundError:
            pass
    return False


def result_is_file(path):
    return result_exists(path) if Path(path).suffix in ANALYSIS_SUFFIXES else Path(path).is_file()


def plot_path(path):
    return _register(result_path(path))


def replace_result(source, destination):
    source, destination = result_path(source), result_path(destination)
    result = source.replace(destination)
    session = _session.get()
    if session is not None:
        session['files'].discard(source.resolve())
        session['files'].add(destination.resolve())
    return result


def unlink_result(path, *args, **kwargs):
    # Cleanup targets the new layout only; historical root/diagnostics files survive.
    return result_path(path).unlink(*args, **kwargs)


def copy_result(source, destination, *args, **kwargs):
    source = locate_result(source)
    destination = Path(destination)
    if destination.is_dir():
        destination /= source.name
    destination = result_path(destination)
    if source.resolve() == destination.resolve():
        return str(destination)
    return shutil.copy2(source, _register(destination), *args, **kwargs)


def _register(path):
    path = Path(path)
    session = _session.get()
    if session is not None:
        resolved = path.resolve()
        if not resolved.is_relative_to(session['root']):
            raise ValueError(f'Refusing to write analysis outside the current output directory: {path}')
        session['files'].add(resolved)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _TableBuffer(io.StringIO):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def close(self):
        if not self.closed:
            _tables[str(self.path.resolve())] = list(csv.DictReader(io.StringIO(self.getvalue())))
        super().close()


def open_result(path, mode='r', *args, **kwargs):
    path = Path(path)
    writing = any(c in mode for c in 'wax+')
    if writing:
        target = result_path(path)
        if target.suffix == '.csv' and omitted(target):
            return _TableBuffer(target)
        return _register(target).open(mode, *args, **kwargs)
    key = str(result_path(path).resolve())
    if key in _tables and 'b' not in mode:
        rows = _tables[key]
        stream = io.StringIO()
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.seek(0)
        return stream
    if path.suffix == '.csv' and omitted(path) and not locate_result(path).is_file():
        rows = read_rows(path)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
        stream.seek(0)
        return stream
    if path.suffix == '.csv' and 'b' not in mode:
        kwargs['encoding'] = 'utf-8-sig'
    return locate_result(path).open(mode, *args, **kwargs)


def write_result_text(path, data, *args, **kwargs):
    target = result_path(path)
    if omitted(target):
        _texts[str(target.resolve())] = data
        return len(data)
    if target.suffix == '.md' or target.name.endswith('.md.tmp'):
        lines = data.splitlines()
        retained = [line for line in lines if '哈希' not in line and
                    not any(name in line for name in OMITTED_NAMES if name.endswith('.csv'))]
        if len(retained) != len(lines):
            retained += ['', '必要检查在程序内完成；最终计算状态见 `analysis_summary.json`。']
        data = '\n'.join(retained) + '\n'
    return _register(target).write_text(data, *args, **kwargs)


def write_result_bytes(path, data):
    if omitted(path):
        return len(data)
    return _register(result_path(path)).write_bytes(data)


def read_result_text(path, *args, **kwargs):
    key = str(result_path(path).resolve())
    if key in _texts:
        return _texts[key]
    if Path(path).suffix == '.csv' and omitted(path) and not locate_result(path).is_file():
        with open_result(path, encoding='utf-8-sig') as stream:
            return stream.read()
    return locate_result(path).read_text(*args, **kwargs)


def read_rows(path):
    key = str(result_path(path).resolve())
    if key in _tables:
        return _tables[key]
    target = locate_result(path)
    if target.is_file():
        with target.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    summary = target.parent / 'analysis_summary.json'
    if summary.is_file():
        state = json.loads(summary.read_text(encoding='utf-8'))
        gates = state.get('gates', {}).get(target.name)
        if gates is not None:
            return gates
    raise FileNotFoundError(target)


def write_table(path, rows, fields=None, **kwargs):
    rows = list(rows)
    fields = list(fields or dict.fromkeys(k for row in rows for k in row))
    target = result_path(path)
    if omitted(target):
        _tables[str(target.resolve())] = rows
        return target
    with open_result(target, 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, **kwargs)
        writer.writeheader()
        writer.writerows(rows)
    return target


def _serial(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def describe_task_directory(directory, purpose=None, *, parameters=None, inputs=(),
                            outputs=(), depends_on=(), state=None):
    """Register current task metadata in memory, including preparation and failure paths."""
    session = _session.get()
    if session is None:
        return
    directory = Path(directory).resolve()
    if not directory.is_relative_to(session['root']):
        return
    item = session['tasks'].setdefault(directory, {'state': {'status': 'INPUT_PREPARED'}})
    if purpose:
        item['purpose'] = purpose
    item.setdefault('parameters', {}).update(parameters or {})
    for key, values in (('inputs', inputs), ('outputs', outputs), ('depends_on', depends_on)):
        if values:
            item[key] = tuple(dict.fromkeys([*item.get(key, ()), *map(str, values)]))
    if state is not None:
        item['state'] = state


def finish_results(root, result=None, error=None, files=(), config=None):
    root = Path(root).resolve()
    directories = {root / ANALYSIS_DIR}
    directories.update(p.parent for p in files if p.parent.name == ANALYSIS_DIR)
    for directory in sorted(directories):
        directory.mkdir(parents=True, exist_ok=True)
        gates = {}
        for key, rows in _tables.items():
            if Path(key).parent == directory and omitted(key):
                # Only dependency gates survive; detailed validation records stay in memory.
                selected = [{k: row[k] for k in ('check', 'status', 'reason') if k in row}
                            for row in rows if 'check' in row and
                            ('gate' in str(row['check']) or Path(key).name.endswith('_acceptance.csv'))]
                if selected:
                    gates[Path(key).name] = selected
        state = {'status': 'FAIL' if error else 'PREPARED_NOT_RUN', 'gates': gates}
        if config is not None:
            state['solution'] = getattr(config, 'analysis_solution', '')
            state['conditions'] = {k: getattr(config, k) for k in
                ('unit_system', 'aepress_mach', 'rho_inf', 'v_inf', 'q_inf', 'trim_angle_of_attack_deg')
                if hasattr(config, k)}
        if isinstance(result, dict):
            if result.get('label') in ('CBAERO_HYBRID_TRIM', 'CURRENT_SKIN_CONNECTION_STIFFNESS', 'CURRENT_MA4_FLUTTER', 'CURRENT_30KM_FLUTTER', 'SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION'):
                state.update(result)
                for key in ('rho_inf','v_inf'):
                    if state.get('conditions',{}).get(key)==0.:
                        state['conditions'].pop(key)
            for key in ('status', 'label', 'run_requested', 'physical_acceptance_status',
                        'geometry_status', 'stage1', 'stage2', 'stage3', 'stage4', 'stage5',
                        'BASELINE_FLUTTER_FOUND', 'SENSITIVITY_FLUTTER_FOUND', 'error',
                         'flight_condition', 'case_directories', 'evaluation_status',
                         'modal_status', 'modal_source_dir', 'modal_check', 'mass_properties',
                          'mesh_status', 'solver_tolerance_status', 'trim_state', 'final_directory', 'final_case',
                           'source_structure', 'fixture', 'stiffness_checks',
                           'repair_summary', 'sensitivity_cases'):
                if key in result:
                    state[key] = result[key]
            if 'status' not in result:
                if 'evaluation_status' in result:
                    state['status'] = result['evaluation_status']
                stages = [result[k] for k in ('stage1', 'stage2', 'stage3', 'stage4', 'stage5') if k in result]
                if stages:
                    state['status'] = 'PASS' if all(s == 'PASS' for s in stages) else (
                        'FAIL' if 'FAIL' in stages else 'PREPARED_NOT_RUN')
            state.update({k: v for k, v in result.items() if k.endswith('_VALIDATED') and
                          isinstance(v, (bool, str))})
            if 'jobs' in result:
                state['cases'] = {k: {field: job[field] for field in ('status', 'solution', 'directory', 'box_count', 'sol144_aestol')
                                     if field in job} for k, job in result['jobs'].items()}
                case = next((job for job in result['jobs'].values()
                    if Path(job.get('directory', root)).resolve() == directory.parent), None)
                if case is not None:
                    for key in ('trim_state', 'final_directory', 'cases'):
                        state.pop(key, None)
                    state.update({k: case[k] for k in ('status', 'solution', 'box_count',
                        'sol144_aestol', 'elapsed_seconds', 'balance', 'trim_state', 'error') if k in case})
        elif result is not None:
            run = getattr(result, 'nastran_run', None)
            state['status'] = 'PASS' if run is not None and not run.has_fatal and run.returncode == 0 else 'PREPARED_NOT_RUN'
        if error:
            state.update(status='FAIL', error=str(error))
        if (getattr(config,'analysis_solution','')=='sol144_cbaero_hybrid' and
                directory==root/'pilot_1g'/ANALYSIS_DIR):
            # The preceding native gate has its own outcome, independent of a
            # later full-model limit violation or failure.
            state=json.loads((directory/'analysis_summary.json').read_text(encoding='utf-8'))
        candidates = sorted(p for p in files if p.parent == directory and p.is_file()
                            and p.name != 'analysis_summary.json')
        state['outputs'] = [p.name for p in candidates]
        (directory / 'analysis_summary.json').write_text(json.dumps(state, ensure_ascii=False,
            indent=2, default=_serial), encoding='utf-8')
        descriptions = [f'算例／汇总目录：{directory.parent.name}。',
                        '本目录仅保存本次分析的必要结果。', '']
        if state.get('label') in ('SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION'):
            descriptions += [f'总体数值状态：{state.get("numerical_status")}；配平采用状态：{state.get("adoption_status")}；'
                f'SOL103状态：{state.get("modal_status", "NOT_RUN")}。',
                '配平表的numerical_status／adoption_status标明整算例状态；status字段仅表示表内局部检查或提取状态。', '']
        for path in candidates:
            if path.suffix == '.csv':
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    fields = next(csv.reader(stream), [])
                units = []
                for suffix, unit in (('_hz', 'Hz'), ('_kg', 'kg'), ('_pa', 'Pa'),
                                     ('_m', 'm'), ('_rad', 'rad'), ('_deg', '°'), ('_s_inverse', 's⁻¹')):
                    if any(field.lower().endswith(suffix) for field in fields):
                        units.append(unit)
                detail = '结果表；字段：' + '、'.join(fields[:12])
                detail += '；单位：' + ('、'.join(units) if units else '见字段及报告；比值和系数无量纲')
                if path.name in ('caero_control_effectiveness.csv','caero_alpha_effectiveness.csv'):
                    detail='各气动网格的原生CAERO'+('攻角' if 'alpha' in path.name else '升降舵')+'导数；载荷N/rad或N·m/rad，系数1/rad；含小角度步长核对。'
                if path.name=='numerical_comparison.csv' and state.get('historical_validation'):
                    detail='历史网格／容差对照；本次未重新计算或验证，不参与最终任务选择。'
                if path.name=='left_right_displacement.csv':
                    detail='同一组镜像蒙皮节点的修复前／后原生Z位移、统一机身参考位移与左右差；位移mm，坐标m，GRID为原生节点号。'
                if path.name=='reference_comparison.csv':
                    detail='参考修复前／后的配平角度、最大平移、左右差RMS及机身平均转角；角度deg、平移mm、MPC残差m，平衡误差无量纲。'
                if path.name=='connection_patch_changes.csv':
                    detail='诊断模型实际蒙皮补丁范围、分支保留原因与调整状态；坐标和半径m，rank为运动基秩，condition及重现残差无量纲。'
                if path.name=='connection_region_response.csv':
                    detail='同一机械夹持下各蒙皮区域的节点平移差RMS和峰值m，relative为相对原连接平移RMS；不等于1g配平误差。'
                if path.name=='stiffness_comparison.csv':
                    detail='相同外载与夹持下的原始／翼根相对响应、EI/GJ及应变能变化；位移m、转角rad、刚度N·m²、能量J；relative_change为相对变化。'
                if path.name=='strain_energy_comparison.csv':
                    detail='相同外载下各构件组的应变能J及其相对变化、能量占比及占比变化；fraction_change为占比差，乘100为百分点。'
                if state.get('label') in ('SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION'):
                    detail = {
                        'shell_thickness_changes.csv': '本次四类壳厚修改；来源／新PID、单元数、原厚度／新厚度及z1/z2应力恢复位置，长度m。',
                        'structure_mass_comparison.csv': '修改前后材料积分与新模型原生GRDPNT；质量kg，质心m，质心惯量矩阵kg·m²；分项属性质量kg。',
                        'modal_frequencies.csv': '新厚度50阶自由模态；实际原生编号、刚体／弹性分类、频率Hz、刚体拟合残差及前20阶弹性振型解释与显示比例。',
                        'trim_solution_summary.csv': '7296网格固定10°配平变量；角度rad／deg，URDD3为原生值，normal_load_factor为其相反数（BASIC向上）。',
                        'sol144_aerodynamic_coefficients.csv': '7296网格同一配平状态的刚性、弹性增量与总气动系数；BODY／WIND轴系、原生打印值及舍入界；系数无量纲。',
                        'sol144_aerodynamic_forces.csv': '九升力面及TOTAL在新质心处的刚性、弹性增量与总气动载荷；力N、力矩N·m，BASIC轴系。',
                        'elastic_increment_contributions.csv': '攻角、舵偏与URDD3的弹性增量贡献；角导数按rad、载荷因子无量纲，求和按原生打印精度核对。',
                        'native_displacement_summary.csv': '7296配平原生最大平移及GRID；平移m、几何拟合转角rad，不对左右位移强制镜像。',
                        'wing_relative_deformation.csv': '7296配平左右展向弦线、原生／翼根相对挠度和扭转；坐标／位移m、转角deg，弦线由上下蒙皮交点中点定义。',
                        'native_balance.csv': '7296配平垂向及俯仰平衡；气动力N、质心力矩N·m、质量kg，残差比与法向载荷因子无量纲。',
                        'reference_motion.csv': '7296配平机身面积平均平移m、转角rad及原生MPC残差／OP2舍入界m。',
                    }.get(path.name, detail)
                if state.get('label') == 'INTERNAL_PLATE_REVISION':
                    detail = {
                        'modal_frequencies.csv': '内部板修订整机50阶自由模态；原生编号、刚体／弹性、Hz及前20阶解释和显示比例。',
                        'internal_plate_mesh_changes.csv': '逐属性单层化／纯粗化前后单元数、面积m²、厚度m和保留原因；几何改变与离散减量分列。',
                        'plate_interface_connections.csv': '中面板实际局部接口；原接口GRID、传力分支、运动基秩、归一化条件数和刚体运动重现残差。',
                        'revised_element_roles.csv': '新模型全部材料单元的实际角色与所属部件，用于后续读取当前结构。',
                    }.get(path.name, detail)
                if state.get('label') in ('CURRENT_MA4_FLUTTER', 'CURRENT_30KM_FLUTTER'):
                    detail = {
                        'flutter_roots.csv': '逐速度原生根、模态参与率与匹配状态；速度m/s，动压Pa，密度kg/m³，频率Hz，特征值实／虚部s⁻¹；g、k及参与率无量纲；raw字段保留原生打印值。',
                        'flutter_critical.csv': '已验收候选及速度括区；速度m/s，动压Pa，频率Hz，参与率及括区相对宽度无量纲；无候选时只有表头。',
                        'velocity_refinement.csv': '候选细化过程；速度与括区m/s，增长率s⁻¹，原生g无量纲；未细化时只有表头。',
                        'critical_modal_participation.csv': '已验收临界振型的原生模态号及质量参与率（无量纲）；无候选时只有表头。',
                        'retained_normal_modes.csv': '六阶刚体及44阶弹性正常模态；频率Hz，特征值s⁻²，MASS归一化广义质量为1；保留原生编号。',
                    }.get(path.name, detail)
                if state.get('label') == 'CURRENT_30KM_FLUTTER':
                    detail = {
                        'flutter_state_summary.csv': '各实际Mach／速度点的振荡根、正增长及近中性根数量；速度m/s、动压Pa，Mach及根数量无量纲；近中性不等于稳定。',
                        'flutter_candidates.csv': '粗扫与细化的振荡过零候选及身份状态；速度m/s、动压Pa、频率Hz、增长率s⁻¹，g及参与率无量纲；未确认候选不作为首个边界。',
                        'flutter_search_history.csv': '各独立算例的Mach、高度m、速度m/s、动压Pa、耗时s、复用状态、目录及失败原因。',
                        'flutter_modal_participation.csv': '各实际Mach／速度和根的50阶原生模态质量坐标组成；速度m/s，participation_fraction无量纲，不是单元应变能占比。',
                        'critical_modal_participation.csv': '候选物理复振型的50阶原生模态号及质量坐标参与率（无量纲）；临界性及失稳类型见摘要与报告。',
                    }.get(path.name, detail)
            elif path.suffix in {'.png', '.svg', '.pdf'}:
                detail = '结果图；坐标、单位及显示比例见图中标注。'
            elif path.suffix in {'.npz'}:
                detail = '后续分析所需的数值矩阵及索引。'
            else:
                detail = '分析说明及必要结论。'
            descriptions.append(f'{path.name}：{detail}')
        descriptions += ['', 'analysis_summary.json：最终计算状态、必要依赖门槛与本次结果文件列表。',
             '原生 BDF/INCLUDE、F06、F04、log、OP2/OP4 位于对应算例目录；OP2结果类型及单位见报告，模态振型为原生归一化结果。']
        if state.get('final_case'):
            title='候选算例（本次未采用）：' if state.get('adoption_status')=='NOT_ADOPTED' else '最终采用算例：'
            if state.get('label') == 'CURRENT_MA4_FLUTTER' and not state.get('critical'):
                title = '搜索汇总末段（不是临界振型）：'
            if state.get('label') == 'CURRENT_30KM_FLUTTER' and not state.get('critical'):
                title = 'Ma4参考算例（不是临界振型）：'
            descriptions += [title+state['final_case']+'；结果目录：'+state['final_directory'],
                             '任务之间的引用／复用关系见父级任务说明.txt。']
        (directory / '文件说明.txt').write_text('\n'.join(descriptions)+'\n', encoding='utf-8')
        if directory == root / ANALYSIS_DIR:
            root_state = state
    return root_state


def output_entry(function):
    """Finalize even failed/preparation-only entries, without relocating history."""
    @wraps(function)
    def wrapped(config, *args, **kwargs):
        if getattr(config, 'analysis_solution', '') == 'skinless_mass_retained_sol103':
            raise ValueError("skinless_mass_retained_sol103 is retired; see docs/project_cleanup.md.")
        if (getattr(config, 'analysis_solution', '') == 'sol145_current_flutter' and
                getattr(config, 'sol145_current_flutter', {}).get('flight_path_mode') == 'fixed_mach_qscan'):
            # This independent entry publishes its native/reuse states itself.
            return function(config, *args, **kwargs)
        if getattr(config, 'analysis_solution', '') in ('current_structure_15km_ase', 'skin_geometry_low_modes_sol103', 'skin_bending_regularization_sol103', 'skin_flange_connection_revision', 'equivalent_plate_structure', 'beam_plate_concept_sol103', 'stage1_wide_mach_pathfinding', 'ase_ma4_1g_trim', 'ase_ma4_1g_pole_repair', 'ase_ma4_1g_rigid_root_diagnostic'):
            # The read-only gate owns its summary; never overwrite its prior state before source checks.
            return function(config, *args, **kwargs)
        if getattr(config, 'analysis_solution', '') == 'internal_plate_revision':
            from Nastran.internal_plate_revision import settings
            settings(config)
        if getattr(config, 'analysis_solution', '') == 'shell_thickness_revision':
            from Nastran.shell_thickness_revision import settings
            settings(config)
        if getattr(config, 'analysis_solution', '') == 'sol145_current_flutter':
            from Nastran.current_flutter import settings
            settings(config)  # Reject output/source overlap before writing the pending summary.
        if getattr(config, 'sol101_shell_wingbox_stiffness', {}).get('comparison_mode') == 'current_skin_connection':
            from Nastran.skin_connection_stiffness import check_output
            check_output(config)
        root = config.output_dir_path.resolve()
        current = _session.get()
        if current is not None and root.is_relative_to(current['root']):
            return function(config, *args, **kwargs)
        _tables.clear()
        _texts.clear()
        session = {'root': root, 'files': set(), 'tasks': {}}
        token = _session.set(session)
        result, error = None, None
        try:
            root.mkdir(parents=True, exist_ok=True)
            pending = root / ANALYSIS_DIR / 'analysis_summary.json'
            pending.parent.mkdir(parents=True, exist_ok=True)
            pending.write_text('{"status": "RUNNING", "gates": {}}', encoding='utf-8')
            requested = kwargs.get('run_requested', kwargs.get('run_sol144'))
            write_task_description(root, config=config, summary={'status': 'RUNNING'},
                                   run_requested=requested)
            result = function(config, *args, **kwargs)
            generated = getattr(result, 'generated_files', {})
            for key, path in list(generated.items()):
                target = locate_result(path)
                if omitted(target) or not target.is_file():
                    generated.pop(key)
                else:
                    generated[key] = target
                    if target.resolve().is_relative_to(root):
                        session['files'].add(target.resolve())
            return result
        except Exception as exc:
            error = exc
            raise
        finally:
            try:
                state = finish_results(root, result, error, session['files'], config)
                write_task_description(root, config=config, result=result, summary=state,
                    tasks=session['tasks'], files=session['files'], run_requested=kwargs.get(
                        'run_requested', kwargs.get('run_sol144')))
            finally:
                _session.reset(token)
    return wrapped
