"""阶段3A包络分项；保留原完整检查及基准机身残留，不调用求解器。"""

import csv
import json
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.locked_morph_containment import ClosedSurfaceMargin, check_case


WING_PIDS = (13000009, 13000010, 13000014, 13000015, 13000027)
TAIL_PIDS = (13000018, 13000019, 13000022, 13000028, 13000029)
MORPH_PIDS = WING_PIDS+TAIL_PIDS
ARTIFACT_PIDS = (13000006, 13000007)
ARTIFACT_STATUS = 'INHERITED_BASELINE_FUSELAGE_ARTIFACT_UNTOUCHED_BY_MORPH'
TASK_ROOT = Path('E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_9pt_Screening')


def read_pid_rows(case_dir):
    with (case_dir/'results_analysis/material_containment.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {int(r['pid']): dict(pid=int(r['pid']), role=r['role'], samples=int(r['samples']),
                                   failed_samples=int(r['failed_samples']), minimum_margin_m=float(r['minimum_margin_m']))
                for r in csv.DictReader(stream)}


def artifact_samples(model, tolerance):
    """以原check_case同一10位坐标约定，独立复核PID6/7失败样本身份。"""
    samples, keys, endpoints = [], [], []
    for eid in sorted(model.elements):
        element = model.elements[eid]
        if element.pid not in ARTIFACT_PIDS:
            continue
        points = np.array([model.nodes[n].xyz for n in element.node_ids])
        if element.type != 'CBEAM':
            raise ValueError('基准机身残留PID不再是既有梁：'+str(element.pid))
        for index, t in enumerate(np.linspace(0., 1., 5)):
            samples.append(points[0]+t*(points[1]-points[0]))
            keys.append((int(element.pid), int(eid), index))
            endpoints.append(element.node_ids[0] if index == 0 else element.node_ids[1] if index == 4 else None)
    if not samples:
        raise ValueError('未找到基准机身PID6/7采样输入')
    samples = np.round(np.asarray(samples), 10)
    unique, inverse = np.unique(samples, axis=0, return_inverse=True)
    surface = ClosedSurfaceMargin(model)
    unique_margin = np.fromiter((surface.margin(p) for p in unique), float, count=len(unique))
    if not np.isfinite(unique_margin).all():
        raise ValueError('机身残留复核出现非有限距离')
    margins = unique_margin[inverse]
    failed = margins < -tolerance
    records = {keys[i]: (tuple(map(float, samples[i])), float(margins[i])) for i in np.flatnonzero(failed)}
    grids = sorted({int(endpoints[i]) for i in np.flatnonzero(failed) if endpoints[i] is not None})
    return records, grids


def compare_artifacts(current, baseline):
    """严格比较失败采样键、10位坐标和原始距离，不将容差误当零增量。"""
    same_keys = current.keys() == baseline.keys()
    same_coordinates = same_keys and all(current[k][0] == baseline[k][0] for k in current)
    deltas = [current[k][1]-baseline[k][1] for k in current.keys() & baseline.keys()]
    maximum = float(max(map(abs, deltas), default=0.))
    return dict(sample_identity_match=bool(same_keys and same_coordinates),
                maximum_margin_increment_m=maximum,
                exact_sample_margin_match=bool(same_keys and maximum == 0.))


def group_rows(rows, pids):
    selected = [rows[p] for p in pids]
    failed = sum(row['failed_samples'] for row in selected)
    minimum = min(row['minimum_margin_m'] for row in selected)
    return dict(status='PASS' if failed == 0 else 'FAIL', failed_samples=failed,
                minimum_margin_m=minimum,
                minimum_margin_mm=1000*minimum,
                all_pid_minima_strictly_positive=all(row['minimum_margin_m'] > 0 for row in selected),
                by_pid=selected)


def inspect_containment(case_dir, config, baseline=None):
    """返回(stage_state, in_memory_comparison_data)，case_dir只能为本任务工作目录。

    基准源BDF须先只读复制到本任务M00_ref/structure/main_sol103.bdf；原check_case
    会向该工作目录写其完整结果。baseline为首次M00返回的comparison_data，不能用摘要
    猜测或替代。原check_case的任何异常原样抛出，不能因已知40条残留吞掉符号冲突。
    """
    case_dir = Path(case_dir).resolve()
    if not case_dir.is_relative_to(TASK_ROOT.resolve()):
        raise ValueError('原包络检查只允许写入本任务独立目录，禁止直接检查历史来源目录')
    if config.internal_structure_containment_tolerance != .001:
        raise ValueError('阶段3A包络必须沿用来源配置的0.001m容差')
    full = check_case(case_dir, config)
    rows = read_pid_rows(case_dir)
    if not set(MORPH_PIDS+ARTIFACT_PIDS) <= set(rows):
        raise ValueError('完整包络结果缺少指定翼尾或机身PID')
    model = read_bdf(case_dir/'main_sol103.bdf', xref=False, debug=False)
    records, grids = artifact_samples(model, .001)
    expected_counts = {13000006: 30, 13000007: 10}
    artifact_rows = [dict(rows[pid]) for pid in ARTIFACT_PIDS]
    counts_match = all(rows[pid]['failed_samples'] == expected_counts[pid] for pid in ARTIFACT_PIDS)
    record_counts_match = all(sum(k[0] == pid for k in records) == rows[pid]['failed_samples'] for pid in ARTIFACT_PIDS)
    comparison = dict(rows=rows, failed_records=records, failed_material_grid_nodes=grids)
    inherited = dict(status=ARTIFACT_STATUS, failed_samples=sum(rows[p]['failed_samples'] for p in ARTIFACT_PIDS),
                     failed_material_grid_nodes=grids, failed_material_grid_node_count=len(grids),
                     unique_failed_sample_positions=len({v[0] for v in records.values()}),
                     expected_failed_samples_by_pid=expected_counts,
                     by_pid=artifact_rows, expected_counts_match=counts_match,
                     independently_reconstructed_counts_match=record_counts_match)
    if baseline is None:
        exact = dict(sample_identity_match=True, maximum_margin_increment_m=0., exact_sample_margin_match=True)
        inherited['comparison_status'] = 'BASELINE_REFERENCE'
        for row in artifact_rows:
            row.update(baseline_failed_samples=row['failed_samples'], failed_sample_increment=0,
                       baseline_minimum_margin_m=row['minimum_margin_m'], minimum_margin_increment_m=0.)
    else:
        exact = compare_artifacts(records, baseline['failed_records'])
        inherited['comparison_status'] = 'EXACT_BASELINE_SAMPLE_COMPARISON'
        for row in artifact_rows:
            prior = baseline['rows'][row['pid']]
            row.update(baseline_failed_samples=prior['failed_samples'],
                       failed_sample_increment=row['failed_samples']-prior['failed_samples'],
                       baseline_minimum_margin_m=prior['minimum_margin_m'],
                       minimum_margin_increment_m=row['minimum_margin_m']-prior['minimum_margin_m'])
    inherited.update(exact)
    inherited_pass = (counts_match and record_counts_match and exact['sample_identity_match']
                      and exact['exact_sample_margin_match'] and len(grids) == 6
                      and all(r['failed_sample_increment'] == 0 and r['minimum_margin_increment_m'] == 0.
                              for r in artifact_rows))
    if not inherited_pass:
        inherited['status'] = 'FAIL_BASELINE_ARTIFACT_CHANGED_OR_UNCONFIRMED'
    wing, tail = group_rows(rows, WING_PIDS), group_rows(rows, TAIL_PIDS)
    morph_failed = wing['failed_samples']+tail['failed_samples']
    other_failed = sum(r['failed_samples'] for pid, r in rows.items() if pid not in ARTIFACT_PIDS+MORPH_PIDS)
    passed = inherited_pass and morph_failed == 0 and other_failed == 0 and full['failed_samples'] == 40
    state = dict(status='PASS' if passed else 'FAIL', full_check=full, sign_conflicts=0,
                 sign_conflict_scope='ORIGINAL_COMPLETE_CHECK_CASE_PROBES',
                 scope='STAGE3A_RIGID_SCREENING_WITH_EXPLICIT_INHERITED_BASELINE_ARTIFACT',
                 tolerance_m=.001, full_raw_status=full['status'],
                 morph_related=dict(status='PASS' if morph_failed == 0 else 'FAIL', failed_samples=morph_failed,
                                    minimum_margin_m=min(wing['minimum_margin_m'], tail['minimum_margin_m']),
                                    wing=wing, tail=tail, by_pid=[rows[p] for p in MORPH_PIDS]),
                 inherited_fuselage=inherited, other_pid_failed_samples=other_failed,
                 note='原完整包络40条失败保留；仅经逐样本零增量核实的既有机身残留不阻断阶段3刚性筛查。')
    (case_dir/'results_analysis/containment_split_summary.json').write_text(
        json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return state, comparison
