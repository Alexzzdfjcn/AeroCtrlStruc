"""Isolated preliminary wing-box verification with explicit stage gates."""

from __future__ import annotations

from Nastran.output_layout import result_path

from Nastran.output_layout import open_result, output_entry, write_result_text

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from Nastran.sol144_ma4 import FLIGHT, SOURCE_HASHES, supplied_config


LABEL = 'PRELIMINARY_STRUCTURE_VERIFICATION'


def file_hash(path):
    digest = hashlib.sha256()
    with open_result(Path(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_rows(path, rows, fields=('status', 'reason')):
    rows = list(rows)
    columns = list(dict.fromkeys(key for row in rows for key in row)) or list(fields)
    with open_result(Path(path), 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(Path(path))


def json_value(value):
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    if hasattr(value, 'tolist'):
        return value.tolist()
    return value


def protected_inputs(config):
    options = config.structure_stiffness_verification
    source = (config.base_dir / options.get('source_dir', 'output/MA37_analysis')).resolve()
    history = (config.base_dir / options.get('history_dir', 'output/MA37_Ma4_AoA10_sol144')).resolve()
    output = config.output_dir_path.resolve()
    for protected in (source, history):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError('Verification output overlaps a protected source or historical result.')
    from Nastran.output_layout import locate_result
    required = [source/name for name in SOURCE_HASHES]
    required += [locate_result(source/'diagnostics'/name) for name in
        ('structural_property_roles.csv', 'surface_box_geometry.csv', 'internal_structure_containment.csv',
         'wing_skeleton_summary.csv', 'control_surface_box_summary.csv', 'tail_box_summary.csv')]
    for path in required:
        if not path.is_file():
            raise ValueError(f'Missing structural source: {path}')
    return source, {p.resolve(): (p.stat().st_size, p.stat().st_mtime_ns) for p in required}


def validate_case(config):
    supplied_config(config.config_path)
    if config.active_mass_case or config.mass_cases:
        raise ValueError('This verification requires structure self-weight without a target mass case.')
    options = config.structure_stiffness_verification
    if options.get('rectangle_aspect_ratio', 5.) != 5.:
        raise ValueError('The approved preliminary rectangular aspect ratio is 5.')
    if config.wing_spar_cap_stiffness_factor != 1. or config.tail_skeleton_stiffness_factor != 1.:
        raise ValueError('Rebuilt section dimensions must not be multiplied by empirical stiffness factors.')
    if options.get('mass_scope', 'STRUCTURE_SELF_WEIGHT') != 'STRUCTURE_SELF_WEIGHT':
        raise ValueError('Only the approved structural self-weight scope is supported.')


def stopped_outputs(directory, reason):
    for name, fields in {
        'static_compliance.csv': ('component', 'variant', 'load', 'station', 'displacement_m', 'twist_rad', 'status'),
        'modal_comparison.csv': ('variant', 'mode', 'frequency_hz', 'reference_mode', 'mac', 'status'),
        'sol144_aerodynamic_coefficients.csv': ('variant', 'coordinate_system', 'coefficient', 'rigid', 'elastic_increment', 'elastic_total'),
        'sol144_aerodynamic_forces.csv': ('variant', 'component', 'quantity', 'rigid', 'elastic_increment', 'elastic_total'),
    }.items():
        write_rows(directory / name, [], fields)
    return {'static': {'status': 'NOT_RUN', 'reason': reason},
            'modal': {'status': 'NOT_RUN', 'reason': reason},
            'trim': {'status': 'NOT_RUN', 'reason': reason}}


def write_report(directory, summary, prepared):
    lines = ['# MA37 翼盒预研结构验证', '',
        f'评价身份：**{LABEL}**；当前状态：**{summary["status"]}**。', '',
        '本轮仅采用结构自重。发动机、燃油、设备、载荷及旧的补偿质量未计入；'
        '机身骨架仍采用历史等效属性，并未得到真实结构标定。', '',
        '目标范围为主翼、变形翼、操纵面、平尾及翼根贯通结构。矩形梁帽保留未增强名义面积，'
        '宽厚比为 5；主翼帽为 200×40 mm。局部惯性矩与 Saint-Venant 扭转常数独立计算。', '',
        '## 阶段验收', '', '| 阶段 | 状态 |', '|---|---|',
        f'| 截面与几何 | {prepared["status"]} |']
    for stage in ('static', 'modal', 'trim'):
        lines.append(f'| {stage} | {summary[stage]["status"]} |')
        if summary[stage].get('reason'):
            lines.append(f'| {stage} 原因 | {summary[stage]["reason"]} |')
    lines.extend(['', '通过状态只表示预研假设下的内部一致性及数值核对，不能代替实际结构或试验标定。', '',
        '## 模型质量账目', '', '未验收候选的积分质量不作为可行设计或实物质量结论。', '',
        '| 模型 | 质量 kg | 质心 m |', '|---|---:|---|'])
    for name, mass in prepared.get('masses', {}).items():
        lines.append(f'| {name} | {mass.get("mass_kg", "")} | {mass.get("cg_m", "")} |')
    failures = [row for row in prepared.get('geometry_audit', []) if row.get('status') != 'PASS']
    if failures:
        lines.extend(['', '## 几何未通过的证据', '',
            '所选截面存在容纳或重叠问题。本轮没有缩小截面、改变宽厚比或调整材料模量。'
            '后续静力、模态和配平阶段未启动，因此不生成新的求解数值或通过结论。', '',
            '完整位置、尺寸和判据见 `section_geometry_audit.csv`。同一构件可能有容纳与重叠两类记录，'
            '以下数量为审计记录数，不作构件重数统计。', '',
            '| 审计状态 | 记录数 |', '|---|---:|'])
        lines.extend(f'| {state} | {count} |' for state, count in
                     Counter(row['status'] for row in prepared['geometry_audit']).items())
        lines.extend(['', '容纳记录的数值表示角点超出曲面区间的量；实体交集记录表示 SAT 候选轴的'
                      '最小投影区间重叠量，不解释为精确嵌入深度或最小分离位移。', '',
                      '| 原生单元 | 组件 | 状态 | 超出或投影重叠 mm | 原因 |', '|---|---|---|---:|---|'])
        examples = sorted(failures, key=lambda row: float(row.get('max_violation_m') or 0), reverse=True)[:12]
        for row in examples:
            value = row.get('max_violation_m')
            millimeters = f'{float(value)*1000:.3f}' if value not in (None, '') else ''
            lines.append(f'| {row.get("element_id", "")} | {row.get("component", "")} | '
                         f'{row["status"]} | {millimeters} | {row.get("reason", "")} |')
    lines.extend(['', '## 来流与配平口径', '',
        f'Ma=4，攻角 10°，V={FLIGHT["velocity_m_s"]} m/s，q={FLIGHT["dynamic_pressure_Pa"]:.9f} Pa。'
        '保留九个升力面、ZONA51，并忽略机身气动力。若进入配平阶段，舵偏与垂向载荷因子自由求解，'
        '重量与参考点使用新模型实际质量与质心，不增加 1g 条件。', '',
        '气动网格采用 7296、29184 两档及严格小于 5% 的判据；求解容差核对保留既有规则。', '',
        '## 数据与保护', '',
        f'冻结来源与历史证据哈希核对：**{summary.get("protected_hashes_status", "NOT_RUN")}**；'
        f'受保护文件数：{summary.get("protected_file_count", "")}。', '',
        '截面表、几何／连接审计、质量表、原生作业目录和阶段状态全部保存在本次独立目录。'
        '未运行阶段的 CSV 仅保留表头。冻结来源与历史原生结果的前后哈希见 `protected_hashes.csv`，'
        '候选模型输入哈希见 `generated_model_hashes.csv`。', ''])
    write_result_text(directory / 'structure_validation_report.md', '\n'.join(lines), encoding='utf-8')


@output_entry
def run_verification(config, *, run_requested=False):
    from Nastran.structure_sections import prepare_structures

    validate_case(config)
    source, protected = protected_inputs(config)
    root = config.output_dir_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root
    options = dict(config.structure_stiffness_verification)
    options['source_dir'] = str(source)
    config.structure_stiffness_verification = options
    summary = {'label': LABEL, 'status': 'PREPARING', 'run_requested': bool(run_requested),
               'mass_scope': 'STRUCTURE_SELF_WEIGHT', 'directory': str(directory)}
    prepared = {'status': 'NOT_RUN'}
    try:
        prepared = prepare_structures(config, directory)
        summary['geometry_status_counts'] = dict(Counter(row['status'] for row in prepared.get('geometry_audit', [])))
        summary['connection_status_counts'] = dict(Counter(row['status'] for row in prepared.get('connection_audit', [])))
        summary['rebuilt_section_count'] = len(prepared.get('sections', []))
        summary['candidate_mass_properties'] = prepared.get('masses', {})
        write_rows(directory / 'section_properties.csv', prepared.get('sections', []))
        write_rows(directory / 'section_geometry_audit.csv', prepared.get('geometry_audit', []))
        write_rows(directory / 'connection_audit.csv', prepared.get('connection_audit', []))
        write_rows(directory / 'structure_mass_properties.csv', [dict(variant=k, **json_value(v))
            for k, v in prepared.get('masses', {}).items()])
        if prepared['status'] != 'PASS':
            summary.update(stopped_outputs(directory, prepared['status']))
            summary['status'] = prepared['status']
        else:
            from Nastran.structure_native import run_structural_checks
            native = run_structural_checks(config, prepared, directory / 'structural_checks', run_requested)
            summary['structural_checks'] = native
            summary['static'] = {'status': native.get('static_status', native['status']),
                                 'reason': native.get('reason', '')}
            summary['modal'] = {'status': native.get('modal_status', native['status']),
                                'reason': native.get('reason', '')}
            prepared['gate_status'] = native['status']
            if native['status'] == 'PASS':
                from Nastran.structure_trim import run_rebuilt_trim
                summary['trim'] = run_rebuilt_trim(config, prepared, directory / 'trim', run_requested)
                summary['status'] = summary['trim']['status']
            else:
                summary['trim'] = {'status': 'NOT_RUN', 'reason': native['status']}
                summary['status'] = native['status']
    except Exception as exc:
        summary.update(status='VERIFICATION_FAILED', error=str(exc))
        summary.setdefault('static', {'status': 'NOT_RUN'})
        summary.setdefault('modal', {'status': 'NOT_RUN'})
        summary.setdefault('trim', {'status': 'NOT_RUN'})
        raise
    finally:
        if any(not p.is_file() or (p.stat().st_size, p.stat().st_mtime_ns) != stamp for p,stamp in protected.items()):
            summary.update(status='PROTECTED_SOURCE_CHANGED', error='A protected source changed during preparation.')
        write_result_text(directory / 'verification_summary.json', 
            json.dumps(json_value(summary), ensure_ascii=False, indent=2), encoding='utf-8')
        write_report(directory, summary, prepared)
    if summary['status'] == 'PROTECTED_SOURCE_CHANGED':
        raise RuntimeError('A protected source changed during preparation.')
    return summary
