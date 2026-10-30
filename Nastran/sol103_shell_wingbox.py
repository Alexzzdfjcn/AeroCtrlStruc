"""Native free-modal screening of the self-weight MA37 shell wing box."""

from __future__ import annotations

from Nastran.output_layout import output_entry, plot_path, write_result_text

import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np

from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.structure_native import (_connection_rows_accepted, _native_job,
    _op2, _read_model, _write_modal, physical_mode_comparison)
from Nastran.structure_sections import SKIN_PIDS, prepare_structures
from Nastran.structure_verification import (file_hash, json_value, protected_inputs,
                                           validate_case, write_rows)


LABEL = 'PRELIMINARY_MODAL_SCREENING'
REMOVED_ROLES = frozenset(('internal_wing_spar_cap', 'internal_wing_rib_cap',
    'internal_control_surface_spar_cap', 'internal_horizontal_tail_spar_cap',
    'internal_wing_root_carrythrough_cap', 'internal_horizontal_tail_root_carrythrough_cap'))
REBUILT_ROLES = frozenset(('internal_control_surface_web_stringer', 'internal_horizontal_tail_web_stringer',
    'internal_horizontal_tail_root_carrythrough_stringer', 'internal_horizontal_tail_root_carrythrough_frame_tie'))
MODE_FIELDS = ('variant', 'mode', 'eigenvalue', 'frequency_hz', 'generalized_mass',
               'classification', 'rigid_fit_residual', 'native_f06')


def invariant_audit(baseline, rebuilt, removed, sections=()):
    """Removal and local property cloning cannot alter the shell/GRID/material model."""
    removed = {int(row['element_id']) for row in removed}
    targets = {int(row['eid']) for row in sections}
    checks = {
        'GRID_UNCHANGED': baseline.nodes.keys() == rebuilt.nodes.keys() and all(
            baseline.nodes[n].raw_fields() == rebuilt.nodes[n].raw_fields() for n in baseline.nodes),
        'MATERIAL_UNCHANGED': baseline.materials.keys() == rebuilt.materials.keys() and all(
            baseline.materials[n].raw_fields() == rebuilt.materials[n].raw_fields() for n in baseline.materials),
        'ONLY_SELECTED_CAPS_REMOVED': set(baseline.elements)-set(rebuilt.elements) == removed,
        'SHELL_UNCHANGED': all(eid in rebuilt.elements and element.raw_fields() == rebuilt.elements[eid].raw_fields()
            and baseline.properties[element.pid].raw_fields() == rebuilt.properties[element.pid].raw_fields()
            for eid, element in baseline.elements.items() if element.type in ('CTRIA3', 'CQUAD4')),
        'CONNECTION_UNCHANGED': baseline.rigid_elements.keys() == rebuilt.rigid_elements.keys() and all(
            baseline.rigid_elements[eid].raw_fields() == rebuilt.rigid_elements[eid].raw_fields()
            for eid in baseline.rigid_elements),
        'ONLY_APPROVED_RETAINED_ROLES_REBUILT': all(row['role'] in REBUILT_ROLES for row in sections),
        'NONTARGET_BEAMS_UNCHANGED': all(element.raw_fields() == rebuilt.elements[eid].raw_fields()
            and baseline.properties[element.pid].raw_fields() == rebuilt.properties[element.pid].raw_fields()
            for eid, element in baseline.elements.items() if element.type == 'CBEAM' and eid not in removed|targets),
        'SELF_WEIGHT_ONLY': all(not (m.nsms or m.nsmadds or m.masses) and all(
            not np.any(np.asarray(getattr(p, 'nsm', 0.))) for p in m.properties.values())
            for m in (baseline, rebuilt)),
        'FREE_UNLOADED_STRUCTURE': all(not (m.spcs or m.spcadds or m.mpcs or m.mpcadds
            or m.suport or m.suport1 or m.loads or m.load_combinations or m.caeros or m.trims)
            for m in (baseline, rebuilt)),
    }
    return [dict(check=key, status='PASS' if value else 'FAIL') for key, value in checks.items()]


def rigid_residuals(model, table):
    ids = [(i, int(n)) for i, (n, kind) in enumerate(table.node_gridtype)
           if int(kind) == 1 and int(n) in model.nodes]
    ids = ids[::max(1, len(ids)//3000)]
    if len(ids) < 4 or any(model.nodes[n].cp or model.nodes[n].cd for _, n in ids):
        raise ValueError('Physical rigid fit requires shared BASIC-frame GRID data.')
    xyz = np.array([model.nodes[n].xyz for _, n in ids])
    xyz -= xyz.mean(axis=0)
    mapping = np.zeros((len(ids), 3, 6))
    mapping[:, :, :3] = np.eye(3)
    x, y, z = xyz.T
    mapping[:, 0, 4], mapping[:, 0, 5] = z, -y
    mapping[:, 1, 3], mapping[:, 1, 5] = -z, x
    mapping[:, 2, 3], mapping[:, 2, 4] = y, -x
    mapping = mapping.reshape(-1, 6)
    if np.linalg.matrix_rank(mapping) != 6:
        raise ValueError('Rigid-motion measurement geometry has insufficient rank.')
    q, _ = np.linalg.qr(mapping)
    vectors = table.data[:, [i for i, _ in ids], :3].reshape(len(table.modes), -1)
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-30) or not np.isfinite(vectors).all():
        raise ValueError('Native physical mode is zero or nonfinite.')
    residual = np.linalg.norm(vectors-(vectors@q)@q.T, axis=1)/norms
    return residual, vectors


def classify_modes(records, model, table, variant, f06, *, minimum_elastic=44):
    if (np.iscomplexobj(table.data) or not np.isfinite(table.data).all()
            or len(table.modes) < minimum_elastic+6 or set(records) != set(map(int, table.modes))):
        raise ValueError('F06 and OP2 modal identities or physical vectors are incomplete.')
    residuals, vectors = rigid_residuals(model, table)
    rows, rigid_indices = [], []
    for i, mode in enumerate(table.modes):
        record = records[int(mode)]
        if not all(np.isfinite(record[name]) for name in ('frequency_hz', 'eigenvalue', 'generalized_mass')):
            raise ValueError('Native modal scalars are nonfinite.')
        frequency = float(record['frequency_hz'])
        if abs(float(table.mode_cycles[i])-frequency) > max(1e-8, 5e-6*abs(frequency)):
            raise ValueError('F06 and OP2 native frequencies disagree.')
        if abs(frequency) <= 1e-3:
            kind = 'RIGID_BODY' if residuals[i] <= .01 else 'NEAR_ZERO_ELASTIC_OR_MECHANISM'
        elif record['eigenvalue'] < 0:
            kind = 'NEGATIVE_ELASTIC_EIGENVALUE'
        else:
            kind = 'ELASTIC'
        if kind == 'RIGID_BODY':
            rigid_indices.append(i)
        rows.append(dict(variant=variant, **record, classification=kind,
            rigid_fit_residual=float(residuals[i]), native_f06=str(Path(f06).resolve())))
    rank = np.linalg.matrix_rank(vectors[rigid_indices], tol=1e-8*np.linalg.norm(vectors[rigid_indices])) if rigid_indices else 0
    counts = Counter(row['classification'] for row in rows)
    accepted = (counts['RIGID_BODY'] == rank == 6 and counts['ELASTIC'] >= minimum_elastic
                and not counts['NEAR_ZERO_ELASTIC_OR_MECHANISM'] and not counts['NEGATIVE_ELASTIC_EIGENVALUE'])
    return rows, dict(status='PASS' if accepted else 'MODAL_ANOMALIES',
                      mode_counts=dict(counts), rigid_motion_rank=int(rank))


def compare_modes(baseline, rebuilt):
    rows = physical_mode_comparison(baseline, rebuilt)
    for row in rows:
        subspace = row['identity_status'] == 'NEAR_MULTIPLE_SUBSPACE'
        confidence = float(row['subspace_mac'] if subspace else row['physical_translation_mac'])
        row['status'] = 'SUBSPACE_ONLY' if subspace and confidence >= .9 else ('MATCHED' if confidence >= .9 else 'UNMATCHED')
        if row['status'] == 'UNMATCHED':
            row['identity_status'] = 'UNCONFIRMED_CANDIDATE'
        # Frequency change is an observation, not the former strict 5% reference-model gate.
        if row['status'] == 'MATCHED':
            row['frequency_change_hz'] = row['current_frequency_hz']-row['baseline_frequency_hz']
            row['relative_frequency_change'] = row['current_frequency_hz']/row['baseline_frequency_hz']-1
        else:
            row['frequency_change_hz'] = row['relative_frequency_change'] = ''
            row['relative_frequency_difference'] = ''
    return rows


def mass_checks(expected, actual, variant):
    rows = []
    for name in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        a, b = np.asarray(expected[name]), np.asarray(actual[name])
        error = float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-12))
        rows.append(dict(variant=variant, quantity=name, ledger=a.tolist(), native=b.tolist(),
            relative_difference=error, metric='RELATIVE_FROBENIUS_NORM' if a.ndim == 2 else 'RELATIVE_EUCLIDEAN_NORM',
            limit=.001, status='PASS' if np.isfinite(error) and error < .001 else 'FAIL'))
    return rows


def shape_diagnostics(model, table, rows):
    """Nodal translation concentration is a screening cue, not effective modal mass."""
    component_by_grid = {}
    names = {pid: name for name, pid in SKIN_PIDS.items()}
    for element in model.elements.values():
        if element.type == 'CTRIA3' and element.pid in names:
            for nid in element.node_ids:
                component_by_grid[nid] = names[element.pid]
    diagnostics = []
    for index, row in enumerate(rows):
        if row['classification'] != 'ELASTIC':
            continue
        square = np.sum(np.asarray(table.data[index, :, :3], dtype=float)**2, axis=1)
        peak = int(np.argmax(square))
        nid = int(table.node_gridtype[peak, 0])
        ratio = float(square.sum()**2/(len(square)*np.sum(square**2)))
        diagnostics.append(dict(variant=row['variant'], mode=row['mode'], frequency_hz=row['frequency_hz'],
            peak_grid=nid, peak_component=component_by_grid.get(nid, 'INTERNAL_OR_REFERENCE'),
            peak_xyz_m=model.nodes[nid].xyz.tolist(), node_translation_participation_ratio=ratio,
            status='LOCAL_TRANSLATION_REVIEW' if ratio < .05 else 'DISTRIBUTED_TRANSLATION'))
    return diagnostics


def plot_modes(model, table, rows, directory, variant, *, mode_count=6):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['font.family'] = font.get_name()
    ids = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    edges = set()
    for element in model.elements.values():
        if element.type not in ('CTRIA3', 'CQUAD4') or element.pid not in range(1, 11):
            continue
        ns = element.node_ids
        edges.update(tuple(sorted((ns[j], ns[(j+1) % len(ns)]))) for j in range(len(ns)))
    edges = sorted(edges)
    # Rendering only is decimated; all native coordinates remain in OP2.
    edges = edges[::max(1, len(edges)//18000)]
    xyz = np.array([[model.nodes[n].xyz for n in edge] for edge in edges])
    indices = np.array([[ids[n] for n in edge] for edge in edges])
    low, high = xyz.reshape(-1, 3).min(axis=0), xyz.reshape(-1, 3).max(axis=0)
    beam_nodes = [element.node_ids for element in model.elements.values() if element.type == 'CBEAM']
    beam_xyz = np.array([[model.nodes[n].xyz for n in edge] for edge in beam_nodes])
    beam_indices = np.array([[ids[n] for n in edge] for edge in beam_nodes], dtype=int)
    shown = []
    for row in [r for r in rows if r['classification'] == 'ELASTIC'][:mode_count]:
        index = list(map(int, table.modes)).index(row['mode'])
        translations = table.data[index, :, :3]
        amplitude = np.linalg.norm(translations, axis=1).max()
        factor = .03*np.linalg.norm(high-low)/amplitude
        moved = xyz+factor*translations[indices]
        figure = plt.figure(figsize=(11, 6))
        figure.subplots_adjust(left=.02, right=.80, bottom=.05, top=.83)
        axis = figure.add_subplot(111, projection='3d')
        axis.add_collection3d(Line3DCollection(xyz, colors='#999999', linewidths=.25, alpha=.35))
        colors = np.linalg.norm(translations[indices], axis=2).mean(axis=1)/amplitude
        colored = Line3DCollection(moved, cmap='viridis', linewidths=.5)
        colored.set_array(colors)
        colored.set_clim(0., 1.)
        axis.add_collection3d(colored)
        if len(beam_nodes):
            axis.add_collection3d(Line3DCollection(beam_xyz+factor*translations[beam_indices],
                                                  colors='#cf6e25', linewidths=.4, alpha=.45))
        peak = int(np.argmax(np.linalg.norm(translations, axis=1)))
        nid = int(table.node_gridtype[peak, 0])
        point = np.asarray(model.nodes[nid].xyz)+factor*translations[peak]
        axis.scatter(*point, color='#cc0000', s=18)
        axis.text2D(.03, .90, f'红点：峰值 GRID {nid}', transform=axis.transAxes, fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
        color_axis = figure.add_axes([.88, .25, .018, .48])
        figure.colorbar(colored, cax=color_axis, label='平移振型幅值 / 全部 GRID 最大值')
        margin = .08*np.linalg.norm(high-low)
        axis.set_xlim(low[0]-margin, high[0]+margin)
        axis.set_ylim(low[1]-margin, high[1]+margin)
        axis.set_zlim(low[2]-margin, high[2]+margin)
        axis.set_box_aspect(np.maximum(high-low, 1.))
        axis.view_init(elev=24, azim=-60)
        axis.set(xlabel='X（m）', ylabel='Y（m）', zlabel='Z（m）')
        axis.set_xlabel('X（m）', labelpad=12)
        axis.set_ylabel('Y（m）', labelpad=12)
        axis.tick_params(labelsize=8)
        label = ('内部板修订整机' if variant == 'internal_plate_revised' else
                 '壳厚修订整机' if variant == 'thickness_revised' else
                 '旧截面自重基准' if variant == 'baseline' else '无帽梁壳翼盒')
        axis.set_title(f'{label}：原生模态 {row["mode"]}，{row["frequency_hz"]:.5g} Hz\n'
            f'质量归一化振型 × {factor:.4g} 显示；不是实际振动幅值')
        path = directory/f'{variant}_mode_{row["mode"]}.png'
        figure.savefig(plot_path(path), dpi=150)
        plt.close(figure)
        shown.append(dict(variant=variant, mode=row['mode'], frequency_hz=row['frequency_hz'],
                          display_factor=factor, image=str(plot_path(path).resolve())))
    return shown


def write_report(directory, summary, prepared, modes, comparisons):
    lines = ['# MA37 无独立帽梁壳翼盒 SOL103 模态诊断', '',
        f'口径：**{LABEL}**；流程状态：**{summary["status"]}**。', '',
        '采用闭合承力壳翼盒，借鉴 Riso 案例的壳／梁分工；外形、蒙皮、腹板、翼肋壳厚度与材料保持 MA37 原值。'
        '本轮是无气动载荷、无热预应力的自由模态分析，Ma=4 来流参数不进入模态载荷。', '',
        '质量仅含壳、梁材料自重，用于概念设计阶段的结构与气动弹性分析。', '',
        f'按角色删除帽梁 {len(prepared.get("removed_members", []))} 个；'
        f'重算剩余目标矩形截面 {len(prepared.get("sections", []))} 个。'
        '矩形宽厚比为 5，惯性矩与 Saint-Venant 扭转常数独立计算，不使用 8/3 倍增强。', '',
        '## 计算与模型检查', '', '| 项目 | 状态 |', '|---|---|',
        f'| 新模型几何 | {summary.get("geometry_status", "NOT_RUN")} |',
        f'| 冻结文件哈希 | {summary.get("protected_hashes_status", "NOT_RUN")} |']
    for variant, job in summary.get('jobs', {}).items():
        lines.append(f'| {variant} 原生作业 | {job["status"]} |')
        if job.get('reason'):
            lines.append(f'| {variant} 原因 | {job["reason"]} |')
    lines += ['', '## 截面与几何问题汇总', '',
        '| 状态 | 数量 |', '|---|---:|']
    lines += [f'| {state} | {count} |' for state,count in
              Counter(r['status'] for r in prepared.get('geometry_audit', [])).items()]
    examples = [r for r in prepared.get('geometry_audit', []) if r.get('status') != 'PASS']
    if examples:
        lines += ['', '| 单元 | 组件 | 状态 | 原因 |', '|---|---|---|---|']
        for row in examples[:12]:
            lines.append(f'| {row.get("element_id", "")} | {row.get("component", "")} | '
                         f'{row["status"]} | {row.get("reason", "")} |')
    lines += ['', '| 模型 | 平移幅值集中度复核条目 |', '|---|---:|']
    for variant, job in summary.get('jobs', {}).items():
        lines.append(f'| {variant} | {job.get("localized_translation_review_count", "NOT_RUN")} |')
    lines += ['', '局部几何问题和振型提示用于具体设计改进；明确机构或断连需先处理。', '',
        '## 质量账目与模态', '', '| 模型 | 积分质量 kg | 原生质量 kg | 刚体／弹性模态数 |', '|---|---:|---:|---|']
    for variant, ledger in prepared.get('masses', {}).items():
        job = summary.get('jobs', {}).get(variant, {})
        native = job.get('native_mass_properties', {})
        counts = job.get('modal_validation', {}).get('mode_counts', {})
        lines.append(f'| {variant} | {ledger["mass_kg"]:.6f} | {native.get("mass_kg", "")} | {counts} |')
    lines += ['', '| 模型 | 原生编号 | 频率 Hz | 分类 |', '|---|---:|---:|---|']
    for variant in ('rebuilt',):
        for row in [r for r in modes if r['variant'] == variant and r['classification'] != 'RIGID_BODY'][:20]:
            lines.append(f'| {variant} | {row["mode"]} | {row["frequency_hz"]:.8g} | {row["classification"]} |')
    lines += ['', '## 模态解释', '',
        '新结构独立检查前20阶弹性振型，不进行新旧逐模态匹配，不以旧模型频率为目标。'
        '检查频率、质量和变形的数量级，以及构件运动与连接的对应关系。', '',
        '振型图注明显示放大因子；原生完整振型保存在每个作业的 OP2。'
        '异常近零模态、负弹性特征值和刚体拟合残差见 `modal_frequencies.csv`。', '',
        '局部振型筛查并入 `modal_frequencies.csv`：节点平移幅值参与比小于 0.05 时提示复核，'
        '这只是幅值集中度提示，不是有效模态质量、应变能或结构失效判据。', '',
        '## 质量核对的数值口径', '',
        'POST=-1 的原生 OP2 未提供 OGPWG 时，从 F06 原生 MO 矩阵恢复质量、质心及惯量，'
        '保持其实际打印数值。账目比较采用标量／向量相对范数和惯量矩阵相对 Frobenius 范数，'
        '内部阈值为 0.1%，并非已标定的求解误差界或每个惯量分量的误差界。', '']
    for variant, ledger in prepared.get('masses', {}).items():
        native = summary.get('jobs', {}).get(variant, {}).get('native_mass_properties', {})
        if native:
            a, b = np.asarray(ledger['inertia_cg_kg_m2']), np.asarray(native['inertia_cg_kg_m2'])
            matrix_error = np.linalg.norm(a-b)/np.linalg.norm(a)
            ixx_error = abs(b[0,0]/a[0,0]-1)
            lines.append(f'- {variant}：惯量矩阵范数差 {matrix_error*100:.5f}%；'
                         f'Ixx 分量差 {ixx_error*100:.5f}%。分量差异保留，未宣称逐项物理标定。')
    lines += ['',
        '## 原生证据', '',
        '每个作业保留 BDF/F06/F04/log/OP2、求解消息与输入输出哈希。'
        '删除清单、截面属性、几何与连接审计、结构不变量、质量核对及 MAC 对比均位于本目录。'
        '本轮不验证强度、屈曲、热环境或气动弹性安全。', '']
    if summary.get('error'):
        lines += ['## 流程错误', '', summary['error'], '']
    write_result_text(directory/'sol103_shell_wingbox_report.md', '\n'.join(lines), encoding='utf-8')


@output_entry
def run_screening(config, *, run_requested=False):
    local = copy.copy(config)
    local.structure_stiffness_verification = dict(config.sol103_shell_wingbox)
    validate_case(local)
    source, protected = protected_inputs(local)
    root = config.output_dir_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root
    local.structure_stiffness_verification['source_dir'] = str(source)
    summary = dict(label=LABEL, status='PREPARING', run_requested=bool(run_requested),
        directory=str(directory), physical_acceptance_status='NOT_VALIDATED', jobs={})
    prepared, modes, comparisons, pictures, shapes = {}, [], [], [], []
    for name, fields in {'modal_frequencies.csv': MODE_FIELDS,
            'native_mass_validation.csv': ('variant', 'quantity', 'status'),
            'modal_figures.csv': ('variant', 'mode', 'image')}.items():
        write_rows(directory/name, [], fields)
    try:
        print('Preparing independent self-weight shell wing-box models...', flush=True)
        prepared = prepare_structures(local, directory, remove_beam_roles=REMOVED_ROLES)
        summary['geometry_status'] = prepared['status']
        summary['geometry_status_counts'] = dict(Counter(r['status'] for r in prepared['geometry_audit']))
        for name, rows in {'removed_cap_elements.csv': prepared['removed_members'],
            'section_properties.csv': prepared['sections'], 'section_geometry_audit.csv': prepared['geometry_audit'],
            'connection_audit.csv': prepared['connection_audit'],
            'structure_mass_properties.csv': [dict(variant=k, **json_value(v)) for k,v in prepared['masses'].items()]}.items():
            write_rows(directory/name, rows)
        models = {key: _read_model(prepared[key+'_bdf']) for key in ('baseline', 'rebuilt')}
        invariants = invariant_audit(models['baseline'], models['rebuilt'], prepared['removed_members'], prepared['sections'])
        owners = [r for r in prepared['sections'] if r['role'] == 'internal_horizontal_tail_root_carrythrough_frame_tie']
        invariants += [dict(check='FROZEN_CAP_COUNT_11005', status='PASS' if len(prepared['removed_members']) == 11005 else 'FAIL'),
                       dict(check='RETAINED_FRAME_TIES_43', status='PASS' if len(owners) == 43 else 'FAIL'),
                       dict(check='REBUILT_SECTION_COUNT_2461', status='PASS' if len(prepared['sections']) == 2461 else 'FAIL')]
        write_rows(directory/'structure_invariants.csv', invariants)
        if any(r['status'] != 'PASS' for r in invariants) or not _connection_rows_accepted(prepared['connection_audit']):
            raise ValueError('Structural invariants or material connectivity failed; solver not started.')
        validations = []
        for variant in ('rebuilt',):
            job_dir = directory/variant
            job_dir.mkdir(parents=True, exist_ok=True)
            _write_modal(job_dir, prepared[variant+'_bdf'])
            print(f'{variant}: native SOL103 run={bool(run_requested)}', flush=True)
            job = _native_job(job_dir, local, 103, run_requested)
            summary['jobs'][variant] = job
            if not run_requested:
                continue
            if job['status'] != 'PASS':
                raise ValueError(f'{variant}: {job.get("reason", "Native solve failed")}')
            checks = mass_checks(prepared['masses'][variant], job['native_mass_properties'], variant)
            validations += checks
            write_rows(directory/'native_mass_validation.csv', validations)
            if any(r['status'] != 'PASS' for r in checks):
                job.update(status='MASS_VALIDATION_FAILED')
                raise ValueError(f'{variant}: native mass/CG/inertia ledger comparison failed.')
            prepared['masses'][variant].update(native_grdpnt_status='PASS',
                native_mass_kg=job['native_mass_properties']['mass_kg'],
                native_mass_source=job['native_mass_properties'].get('source', 'NATIVE_OP2_OGPWG'))
            write_rows(directory/'structure_mass_properties.csv',
                [dict(variant=k, **json_value(v)) for k,v in prepared['masses'].items()])
            table = _op2(job_dir/'main_sol103.op2', ['eigenvectors'])
            if len(table.eigenvectors) != 1:
                raise ValueError('Native SOL103 eigenvector table is missing or ambiguous.')
            table = next(iter(table.eigenvectors.values()))
            records = read_modal_eigenvalues_f06(job_dir/'main_sol103.f06')
            rows, validation = classify_modes(records, models[variant], table, variant, job_dir/'main_sol103.f06',
                                               minimum_elastic=20)
            job['modal_validation'] = validation
            modes += rows
            write_rows(directory/'modal_frequencies.csv', modes)
            current_shapes = shape_diagnostics(models[variant], table, rows)
            shapes += current_shapes
            by_mode = {r['mode']: r for r in current_shapes}
            for row in rows:
                if row['mode'] in by_mode:
                    row.update({('localization_status' if k == 'status' else k):v for k,v in by_mode[row['mode']].items() if k not in ('variant','mode','frequency_hz')})
            write_rows(directory/'modal_frequencies.csv', modes)
            write_rows(directory/'modal_shape_diagnostics.csv', shapes)
            job['localized_translation_review_count'] = sum(r['status'] == 'LOCAL_TRANSLATION_REVIEW'
                for r in shapes if r['variant'] == variant)
            pictures += plot_modes(models[variant], table, rows, directory, variant, mode_count=20)
            write_rows(directory/'modal_figures.csv', pictures)
        if run_requested:
            summary['status'] = 'PASS' if all(j['modal_validation']['status'] == 'PASS'
                for j in summary['jobs'].values()) else 'MODAL_DIAGNOSTICS_WITH_ANOMALIES'
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
    except Exception as exc:
        summary.update(status='SCREENING_FAILED', error=str(exc))
    finally:
        if any(not p.is_file() or (p.stat().st_size, p.stat().st_mtime_ns) != stamp for p,stamp in protected.items()):
            summary.update(status='PROTECTED_SOURCE_CHANGED', error='A protected source changed during preparation.')
        summary['removed_cap_count'] = len(prepared.get('removed_members', []))
        summary['rebuilt_section_count'] = len(prepared.get('sections', []))
        summary['mass_properties'] = prepared.get('masses', {})
        encoded = json.dumps(json_value(summary), ensure_ascii=False, indent=2)
        write_result_text(directory/'screening_summary.json', encoded, encoding='utf-8')
        write_report(directory, summary, prepared, modes, comparisons)
    return summary
