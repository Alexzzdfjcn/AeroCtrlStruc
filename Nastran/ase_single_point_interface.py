"""Read-only Ma4/30 km ASE data-interface audit; no solver dispatch."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import ProjectConfig
from Nastran import current_flutter as native
from Nastran.altitude_flutter import includes
from Nastran.flutter_search import REAL_ROOT_TOLERANCE, read_modal_eigenvalues_f06, read_pk_modal_vectors_f06
from Nastran.flutter_speed import align_basis, read_native_basis
from Nastran.stage1_wide_mach_pathfinding import modal_projector, op4_inventory, read_controls
from Nastran.structure_native import _op2, _read_model, native_mass_properties_f06
from Nastran.wide_mach_native import downwash, matrix_index, read_matrices
from Nastran.wide_mach_screening import element_roles, skin_areas, virtual_imu


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = 'MA37_ase_single_point_ma4_interface'
CONDITION = dict(mach=4., altitude_m=30000., density_kg_m3=.01801,
    sound_speed_m_s=301.8057, velocity_m_s=1207.2228, dynamic_pressure_pa=13123.768934)
NORMAL_MODES = 50
BOXES = 7296
ELEVATOR_BOXES = 256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ensure_windows_username():
    # cpylog/getpass requires a user name; restricted Windows hosts may supply only USERPROFILE.
    names = ('LOGNAME', 'USER', 'LNAME', 'USERNAME')
    if os.name == 'nt' and not any(os.environ.get(name) for name in names):
        profile = os.environ.get('USERPROFILE')
        if profile:
            os.environ['USERNAME'] = Path(profile).name


def paths_for(root):
    root = Path(root).resolve()
    output = root/'output'/OUTPUT
    source = root/'output/MA37_internal_plate_revised_Ma4_AoA10'
    flutter = root/'output/MA37_internal_plate_30km_sol145'
    historical = root/'output/MA37_stage1_wide_mach_pathfinding'
    return dict(root=root, output=output, source=source, flutter=flutter,
        historical=historical, case=flutter/'mach_4', scan=historical/'mach_4p00/pressure_scan',
        control=historical/'mach_4p00/control_matrix_export',
        stage_results=historical/'results_analysis',
        config=root/'project_config_sol145_internal_plate_30km.json')


def protect_paths(paths):
    target = paths['output']
    require(not target.is_symlink(), '输出目录不能是符号链接。')
    target = target.resolve()
    require(target.name == OUTPUT and target.parent == (paths['root']/'output').resolve(),
        '输出目录必须位于项目固定任务目录。')
    for key in ('source', 'flutter', 'historical'):
        source = paths[key].resolve()
        require(not target.is_relative_to(source) and not source.is_relative_to(target),
            '输出目录与来源目录重叠：'+key)


def snapshot(paths):
    """Compare metadata in memory; never create a protected-file ledger."""
    items = {}
    for key in ('source', 'flutter', 'historical'):
        root = paths[key]
        if not root.is_dir():
            items[str(root)] = None
            continue
        for p in root.rglob('*'):
            if p.is_file():
                st = p.stat()
                items[str(p)] = (st.st_size, st.st_mtime_ns)
    config = paths['config']
    if config.is_file():
        st = config.stat()
        items[str(config)] = (st.st_size, st.st_mtime_ns)
    else:
        items[str(config)] = None
    return items


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def relative_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, '被比较矩阵形状不同。')
    return float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-30))


def validate_condition_values(values):
    for key, expected in CONDITION.items():
        value = float(values[key])
        require(math.isfinite(value) and np.isclose(value, expected, rtol=1e-9, atol=1e-9),
            f'工况{key}与目标不一致：{value}，目标{expected}。')
    require(np.isclose(values['velocity_m_s'], values['mach']*values['sound_speed_m_s'], rtol=1e-10),
        'Mach、声速和速度不匹配。')
    require(np.isclose(values['dynamic_pressure_pa'],
        .5*values['density_kg_m3']*values['velocity_m_s']**2, rtol=1e-9), '密度、速度与动压不匹配。')


def validate_mkaero(cards):
    require(cards and all(np.array_equal(np.asarray(card.machs), [4.]) for card in cards),
        'MKAERO的Mach与Ma4单点不一致。')


def validate_arrays(arrays):
    shapes = dict(mach=(), reduced_frequencies=(91,), Qhh=(91, 50, 50), Qee=(91, 44, 44),
        Qre=(91, 6, 44), Qer=(91, 44, 6), Qhdelta=(91, 50),
        aero_phi=(14592, 50), force_projection=(50, 14592), D1JE=(7296, 1),
        D2JE=(7296, 1), box_ids=(7296,))
    for name, shape in shapes.items():
        require(name in arrays, '缺少Ma4矩阵：'+name)
        value = np.asarray(arrays[name])
        require(value.shape == shape and np.isfinite(value).all(), f'Ma4矩阵{name}的维数或有限性错误。')
    require(float(arrays['mach']) == 4., '气动力矩阵Mach不是4。')
    ks = arrays['reduced_frequencies']
    require(ks[0] > 0 and np.all(np.diff(ks) > 0), '约化频率表必须为正、有限且严格递增。')
    q = arrays['Qhh']
    for key, expected in [('Qee', q[:, 6:, 6:]), ('Qre', q[:, :6, 6:]), ('Qer', q[:, 6:, :6])]:
        require(np.allclose(arrays[key], expected, rtol=1e-10, atol=1e-12), key+'不等于Qhh相应分块。')
    require(len(np.unique(arrays['box_ids'])) == BOXES, '气动box编号重复或缺失。')
    require(np.linalg.norm(arrays['Qhdelta'][:, 6:]) > 1e-10, '弹性舵面广义控制列为零。')
    projection_error = relative_error(arrays['force_projection'], arrays['aero_phi'].T)
    require(projection_error <= 1e-6, '气动位移与力投影未通过互功对应检查。')
    return dict(k_count=len(ks), k_min=float(ks[0]), k_max=float(ks[-1]),
        projection_transpose_relative_error=projection_error,
        elastic_control_column_norm=float(np.linalg.norm(arrays['Qhdelta'][:, 6:])))


def validate_elevator(box_ids, selected, d1, d2, *, input_units):
    require(input_units == 'rad', '升降舵输入单位必须为rad。')
    ids, selected = np.asarray(box_ids), set(int(v) for v in selected)
    require(len(ids) == BOXES and len(set(ids.tolist())) == BOXES and len(selected) == ELEVATOR_BOXES
        and selected <= set(ids.tolist()), '升降舵box集合不完整或不属于当前气动模型。')
    mask = np.array([int(i) in selected for i in ids])
    for name, data in [('D1JE', d1), ('D2JE', d2)]:
        value = np.asarray(data).reshape(-1)
        require(value.shape == (BOXES,) and np.isfinite(value).all(), name+'下洗矩阵缺失或非有限。')
        require(np.all(value[~mask] == 0) and np.all(value[mask] != 0),
            name+'非零行与实际升降舵box不一致。')


def root_vector_comparison(projector, physical, native_coordinates):
    shape = np.asarray(physical, dtype=complex)
    native_coordinates = np.asarray(native_coordinates, dtype=complex)
    require(native_coordinates.shape == (NORMAL_MODES,) and np.isfinite(native_coordinates).all(),
        '原生复模态坐标不完整或非有限。')
    coefficient = projector.inverse@shape
    denominator = float(np.linalg.norm(shape))
    require(denominator > 0 and np.linalg.norm(coefficient) > 0 and np.linalg.norm(native_coordinates) > 0,
        '复振型或模态坐标为零。')
    residual = float(np.linalg.norm(projector.matrix@coefficient-shape)/denominator)
    mac = float(abs(np.vdot(coefficient, native_coordinates))**2/
        (np.vdot(coefficient, coefficient).real*np.vdot(native_coordinates, native_coordinates).real))
    return residual, min(mac, 1.)


def coordinate_span(vectors):
    values = np.column_stack([np.asarray(v, complex)/np.linalg.norm(v) for v in vectors])
    span = np.column_stack((values.real, values.imag))
    singular = np.linalg.svd(span, compute_uv=False)
    return dict(oscillatory_vector_count=len(vectors), real_span_rank=int(np.linalg.matrix_rank(span)),
        largest_singular_value=float(singular[0]), smallest_singular_value=float(singular[-1]),
        condition_number=float(singular[0]/singular[-1]) if singular[-1] else None,
        interpretation='实数张成空间条件数仅用于识别覆盖病态，不证明完整D集映射。')


def load_source(paths):
    config = ProjectConfig.from_json(paths['config'])
    require(config.unit_system == 'SI', '参考配置不是SI单位。')
    source = native.source_inputs(config, dict(source=paths['source'], flight_path_mode='constant_altitude'))
    require(np.isclose(source['mass']['mass_kg'], 23489.480352, rtol=1e-8), '来源质量不是当前23.489 t结构。')
    require(list(source['modes']) == list(range(1, 51)), 'SOL103模态编号不是1～50。')
    output = _op2(Path(source['records']['modal_source_dir'])/'main_sol103.op2', ['eigenvectors'])
    basis = next(table for table in output.eigenvectors.values() if not np.iscomplexobj(table.data))
    require(list(basis.modes) == list(range(1, 51)) and np.isfinite(basis.data).all(),
        'SOL103物理模态不完整、顺序错误或非有限。')
    return config, source, basis


def select_reference_case(summary, case_directory):
    case = summary.get('cases', {}).get('mach_4', {})
    job = summary.get('jobs', {}).get('mach_4', {})
    require(summary.get('numerical_status') == 'PASS' and case.get('status') == job.get('status') == 'PASS',
        '30 km/Ma4原生算例未通过数值检查。')
    require(Path(case.get('directory', '')).resolve() == Path(job.get('directory', '')).resolve()
        == case_directory.resolve(), 'Ma4算例目录不一致。')
    return job


def check_flight(paths, config, source):
    summary = read_json(paths['flutter']/'results_analysis/analysis_summary.json')
    case = select_reference_case(summary, paths['case'])
    deck = paths['case']/'main_sol145.bdf'
    tree = includes(deck)
    for expected in (paths['flutter']/'structure.bdf', paths['flutter']/'aero_flutter.bdf',
            paths['case']/'flutter_parameters.bdf'):
        require(expected.resolve() in tree, 'Ma4实际INCLUDE缺少：'+str(expected))
    require((paths['flutter']/'structure.bdf').read_bytes() == (paths['source']/'structure.bdf').read_bytes()
        == (paths['historical']/'structure.bdf').read_bytes(), 'SOL103、30 km与Ma4矩阵结构输入不一致。')
    require((paths['flutter']/'aero_flutter.bdf').read_bytes() ==
        (paths['historical']/'aero_flutter.bdf').read_bytes(), '30 km与Ma4矩阵气动输入不一致。')
    native.completed(paths['case'], 'main_sol145', zona=True)
    require(native.fresh_native(paths['case'], tree), '30 km/Ma4结果早于实际输入或缺失。')
    model = _read_model(paths['case']/'flutter_parameters.bdf')
    aero = _read_model(paths['flutter']/'aero_flutter.bdf')
    require(aero.aero is not None and not any((aero.spcs, aero.mpcs, aero.suport, aero.suport1,
        aero.trims, aero.loads)), '动态气动输入含配平约束或载荷。')
    for attribute in ('caeros', 'splines', 'sets', 'paeros', 'aefacts', 'coords'):
        left = {k: v.raw_fields() for k, v in getattr(aero, attribute).items()}
        right = {k: v.raw_fields() for k, v in getattr(source['aero'], attribute).items()}
        require(left == right, '动态气动几何或SPLINE映射不一致：'+attribute)
    require(len(model.flutters) == 1, '单点必须恰有一个FLUTTER卡。')
    flutter = next(iter(model.flutters.values()))
    require(flutter.method == 'PK' and flutter.nvalue == 50 and flutter.epsilon == 1e-5,
        '单点PK设置或模态数量不一致。')
    cards = [line.split() for line in (paths['case']/'flutter_parameters.bdf').read_text().splitlines()
        if line.startswith('FLUTTER')]
    require(len(cards) == 1 and len(cards[0]) >= 7 and cards[0][6] == 'TCUB',
        '原始FLUTTER卡未确认TCUB。')
    eig = model.methods.get(1)
    require(eig is not None and eig.nd == 50 and eig.norm == 'MASS' and eig.shfscl == 8.,
        'SOL145必须为50阶MASS、SHFSCL=8.0。')
    validate_mkaero(model.mkaeros)
    density = model.flfacts[flutter.density].factors
    mach = model.flfacts[flutter.mach].factors
    velocity = model.flfacts[flutter.reduced_freq_velocity].factors
    require(len(density) == len(mach) == len(velocity) == 1, '单点FLFACT不是一组匹配工况。')
    cfg = config.sol145_current_flutter
    values = dict(mach=float(mach[0]), altitude_m=float(cfg['altitude_m']),
        density_kg_m3=float(density[0]*aero.aero.rho_ref), sound_speed_m_s=float(cfg['speed_of_sound_m_s']),
        velocity_m_s=abs(float(velocity[0])), dynamic_pressure_pa=float(case['dynamic_pressure_pa']))
    validate_condition_values(values)
    require(np.isclose(aero.aero.rho_ref, .01801) and np.isclose(aero.aero.cref, source['aero'].aeros.cref),
        'AERO参考密度或参考弦长不一致。')
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        actual = native_mass_properties_f06(paths['case']/'main_sol145.f06')[key]
        require(np.allclose(actual, source['native_mass'][key], rtol=2e-6, atol=2e-6),
            'SOL145与SOL103原生质量口径不一致：'+key)
    return dict(**values, aero_reference_density_kg_m3=float(aero.aero.rho_ref),
        reference_chord_m=float(aero.aero.cref), half_chord_m=float(aero.aero.cref/2),
        structural_damping=0., normal_modes=50, rigid_modes=6, elastic_modes=44,
        aero_boxes=BOXES, input_tree=[str(p) for p in tree], source_case_status=case['status'])


def check_native_bases(paths, source):
    phi_30, mass_30, stiff_30 = read_native_basis(paths['case']/'native_basis.op4', NORMAL_MODES)
    phi_scan, mass_scan, stiff_scan = read_native_basis(paths['scan']/'native_basis.op4', NORMAL_MODES)
    for name, mass in [('30 km', mass_30), ('气动矩阵', mass_scan)]:
        require(mass.shape == (50, 50) and np.max(abs(mass-np.eye(50))) < 1e-5,
            name+'模态质量不是50阶MASS归一化。')
    transform, residual = align_basis(phi_30, phi_scan, NORMAL_MODES)
    stiffness_error = relative_error(stiff_scan, transform.T@stiff_30@transform)
    require(stiffness_error <= 1e-5, '30 km与气动矩阵的模态刚度不一致。')
    native_modes = read_modal_eigenvalues_f06(paths['case']/'main_sol145.f06')
    require(list(native_modes) == list(range(1, 51)), 'SOL145模态特征值编号不完整。')
    for name, modes in [('SOL103', source['modes']), ('SOL145', native_modes)]:
        expected = [modes[i]['eigenvalue'] for i in range(1, 51)]
        require(np.allclose(np.diag(stiff_30), expected, rtol=2e-6, atol=1e-6),
            name+'特征值与Ma4原生模态刚度不一致。')
    return dict(alignment_residual=residual, transform_from_matrix_to_30km=transform,
        mass_30km=mass_30, stiffness_30km=stiff_30, pressure_basis=phi_scan,
        orthogonality_error=float(np.linalg.norm(transform.T@transform-np.eye(50))),
        stiffness_relative_error=stiffness_error)


def check_aero_control(paths, source, native_bases):
    summary = read_json(paths['stage_results']/'analysis_summary.json')
    for task, directory in [('mach_4p00/pressure_scan', paths['scan']),
            ('mach_4p00/control_matrix_export', paths['control'])]:
        job = summary.get('jobs', {}).get(task, {})
        require(job.get('status') == 'PASS' and job.get('mach') == 4 and job.get('box_count') == BOXES,
            'Ma4单项原生结果未通过：'+task)
        require(Path(job.get('directory', '')).resolve() == directory.resolve(), '原生任务路径不一致：'+task)
        tree = includes(directory/'main_sol145.bdf')
        for shared in (paths['historical']/'structure.bdf', paths['historical']/'aero_flutter.bdf'):
            require(shared.resolve() in tree, 'Ma4导出实际INCLUDE缺少共享输入：'+str(shared))
        native.completed(directory, 'main_sol145', zona=True)
        require(native.fresh_native(directory, tree), 'Ma4导出结果早于输入或缺失：'+task)
    job = summary['jobs']['mach_4p00/control_matrix_export']
    require(job.get('native_completion_status') == 'MATRIX_EXPORT_COMPLETE_NOT_A_ROOT_SCAN'
        and 'WIDE CONTROL EXPORT COMPLETE - NO ROOT SCAN' in
        (paths['control']/'main_sol145.f06').read_text(errors='replace'), '控制矩阵原生完成标记缺失。')
    require(job.get('input_units') == 'rad' and 'unit dynamic pressure' in job.get('normalization', ''),
        '升降舵输入单位或动压归一化记录不一致。')
    matrix_path = paths['stage_results']/'mach_4p00_generalized_matrices.npz'
    with np.load(matrix_path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    info = validate_arrays(arrays)
    controls, elevator_rows, _ = read_controls(source)
    elevator_ids = [int(row['box_id']) for row in elevator_rows]
    validate_elevator(arrays['box_ids'], elevator_ids, arrays['D1JE'], arrays['D2JE'],
        input_units=job['input_units'])
    expected = downwash(source, controls, elevator_rows)
    require(np.array_equal(arrays['box_ids'], expected['box_ids']), 'box行顺序与当前气动几何不一致。')
    for name, key in [('D1JE', 'd1'), ('D2JE', 'd2')]:
        require(np.allclose(arrays[name], expected[key], rtol=1e-9, atol=1e-12),
            '升降舵几何与下洗映射不一致：'+name)
    basis = read_matrices(paths['control']/'native_basis.op4')
    required = {'MHH', 'KHH', 'PHDH', 'GDKI', 'GPIK', 'D1JE', 'D2JE', 'EPHI'}
    require(required <= set(basis), '控制原生基底缺少矩阵：'+str(sorted(required-set(basis))))
    require(basis['EPHI'].shape == (1, 51) and np.allclose(basis['EPHI'], np.eye(1, 51, 50), atol=1e-12),
        '控制EPOINT/模态映射不唯一。')
    require(basis['MHH'].shape == basis['KHH'].shape == (51, 51)
        and np.max(abs(basis['MHH'][-1])) < 1e-12 and np.max(abs(basis['KHH'][-1])) < 1e-12,
        '控制输入坐标含人工质量/刚度。')
    for name in ('D1JE', 'D2JE'):
        require(np.allclose(basis[name], arrays[name], rtol=1e-9, atol=1e-12),
            '原生控制下洗与汇总不一致：'+name)
    extra = np.flatnonzero(abs(basis['PHDH'][:, -1]) > 1e-10)
    require(len(extra) == 1, '控制EPOINT的物理行不唯一。')
    physical = np.delete(basis['PHDH'][:, :50], extra, axis=0)
    physical = physical[np.linspace(0, len(physical)-1, min(6000, len(physical)), dtype=int)]
    transform, residual = align_basis(native_bases['pressure_basis'], physical, NORMAL_MODES)
    inverse = np.linalg.inv(transform)
    require(np.linalg.norm(transform.T@basis['MHH'][:50, :50]@transform-np.eye(50)) < 1e-3,
        '控制导出的物理模态质量基底不一致。')
    require(relative_error(basis['GDKI']@inverse, arrays['aero_phi']) <= 1e-6 and
        relative_error(inverse.T@basis['GPIK'], arrays['force_projection']) <= 1e-6,
        '原生气动位移或力投影与汇总不一致。')
    scan_index = matrix_index(paths['scan'], 4., arrays['reduced_frequencies'])
    ctrl_index = matrix_index(paths['control'], 4., arrays['reduced_frequencies'])
    comparisons = []
    for index in (0, 45, 90):
        scan = read_matrices(Path(scan_index[index]['native_file']))['QHH']
        control = read_matrices(Path(ctrl_index[index]['native_file']))['QHH']
        require(scan.shape == (50, 50) and control.shape == (51, 51) and
            np.max(abs(control[-1])) < 1e-12, '原生QHH维数或控制方程行错误。')
        errors = dict(qhh=relative_error(scan, arrays['Qhh'][index]),
            control_structure=relative_error(inverse.T@control[:50, :50]@inverse, arrays['Qhh'][index]),
            qhdelta=relative_error(inverse.T@control[:50, -1], arrays['Qhdelta'][index]))
        require(max(errors.values()) <= 1e-6, '原生与汇总气动力/舵面列在k索引%d不一致：%s' % (index, errors))
        comparisons.append(dict(k_index=index, reduced_frequency=float(arrays['reduced_frequencies'][index]),
            scan_op4=scan_index[index]['native_file'], control_op4=ctrl_index[index]['native_file'], **errors))
    info.update(control_alignment_residual=residual, sampled_native_op4=comparisons,
        matrix_path=str(matrix_path), k_values=arrays['reduced_frequencies'],
        control_definition={k: v for k, v in controls.items() if k != 'native_generalized_force_status'},
        elevator_box_count=len(elevator_ids), input_units='rad',
        normalization='Q per unit dynamic pressure; D2JE uses half reference chord')
    return info


def check_physical_basis(paths, source, basis, condition, aero_info, *, expected_count=46):
    projector = modal_projector(basis)
    output = _op2(paths['case']/'main_sol145.op2', ['eigenvectors'])
    tables = [v for v in output.eigenvectors.values() if np.iscomplexobj(v.data) and v.isubcase == 1]
    require(len(tables) == 1, 'Ma4原生复振型表缺失或不唯一。')
    table = tables[0]
    cutoff = 1e-5 if expected_count is not None else REAL_ROOT_TOLERANCE
    vectors = [v for v in read_pk_modal_vectors_f06(paths['case']/'main_sol145.f06')
        if v['subcase'] == 1 and abs(v['eigenvalue'].imag) > cutoff]
    actual = [i for i, omega in enumerate(table.eigis) if abs(omega) > cutoff]
    require(len(actual) == len(vectors) and len(actual) > 0
        and (expected_count is None or len(actual) == expected_count), 'Ma4单点振荡复振型数量不完整。')
    costs = np.array([[abs(complex(table.eigrs[i], abs(table.eigis[i]))-v['eigenvalue'])
        for v in vectors] for i in actual])
    indices = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    require(all(n in indices for n, _ in projector.dofs), 'OP2复振型缺少模态投影GRID。')
    rows, coordinates = [], []
    for ai, vi in zip(*linear_sum_assignment(costs)):
        i, vector = actual[ai], vectors[vi]
        pole = complex(table.eigrs[i], abs(table.eigis[i]))
        require(costs[ai, vi] <= max(.001, .001*abs(pole)), 'F06和OP2复振型特征值无法匹配。')
        shape = np.array([table.data[i, indices[n], c] for n, c in projector.dofs])
        if table.eigis[i] < 0:
            shape = shape.conjugate()
        residual, mac = root_vector_comparison(projector, shape, vector['coordinates'])
        require(residual <= 1e-3 and mac >= .9999,
            'SOL103投影与SOL145原生复模态坐标不一致：POINT '+str(table.modes[i]))
        reduced_frequency = abs(table.eigis[i])*condition['half_chord_m']/condition['velocity_m_s']
        require(aero_info['k_min'] <= reduced_frequency <= aero_info['k_max'],
            '原生振荡根超出Ma4气动力频率表。')
        rows.append(dict(native_point=int(table.modes[i]), frequency_hz=float(abs(table.eigis[i])/(2*np.pi)),
            eigenvalue_real=float(table.eigrs[i]), eigenvalue_imag=float(abs(table.eigis[i])),
            reduced_frequency=float(reduced_frequency), eigenvalue_match_error=float(costs[ai, vi]),
            physical_projection_residual=residual, coordinate_complex_mac=mac))
        coordinates.append(vector['coordinates'])
    span = coordinate_span(coordinates)
    span.update(minimum_root_mac=min(r['coordinate_complex_mac'] for r in rows),
        maximum_physical_projection_residual=max(r['physical_projection_residual'] for r in rows),
        k_root_min=min(r['reduced_frequency'] for r in rows),
        k_root_max=max(r['reduced_frequency'] for r in rows))
    inventory = op4_inventory(paths['case']/'native_basis.op4')
    phd = [r for r in inventory if r['matrix'] == 'PHDH']
    require(len(phd) == 1 and phd[0]['columns'] == 50, '原生PHDH矩阵清单不完整。')
    dependent = {(element.refgrid, int(component)) for element in source['model'].rigid_elements.values()
        if element.type == 'RBE3' for component in str(element.refc)}
    grid_count = len([1 for _, kind in basis.node_gridtype if kind == 1])
    span.update(phdh_rows=int(phd[0]['rows']), grid_dof_count=6*grid_count,
        rbe3_dependent_dof_count=len(dependent),
        approximate_independent_grid_dofs=6*grid_count-len(dependent),
        candidate_dof_count_minus_phdh_rows=6*grid_count-len(dependent)-int(phd[0]['rows']),
        explicit_native_dof_map='NOT_AVAILABLE_IN_AUDITED_BASIS_OP4',
        full_50_coordinate_alignment='UNRESOLVED')
    return span, rows


def validate_sensor_support(rows, model, basis):
    ids = [int(row['grid']) for row in rows]
    require(len(ids) == len(set(ids)) == 137, '虚拟IMU支撑节点记录数量或编号错误。')
    available = {int(n) for n, kind in basis.node_gridtype if kind == 1}
    missing = sorted(set(ids)-set(model.nodes) | (set(ids)-available))
    require(not missing, '缺少虚拟IMU支持GRID：'+', '.join(str(n) for n in missing[:10]))


def check_virtual_sensor(paths, source, basis):
    original = read_csv(paths['stage_results']/'virtual_imu_support_nodes.csv')
    validate_sensor_support(original, source['model'], basis)
    role_path = paths['source']/'results_analysis/revised_element_roles.csv'
    roles = element_roles(role_path, source['model'])
    regions = skin_areas(source['model'], roles)
    pitch, normal, residual, info, supports = virtual_imu(source['model'], basis,
        source['mass']['cg_m'], regions['fuselage'])
    require(info['node_count'] == 137 and info['kinematic_rank'] == 6
        and info['rigid_reproduction_residual'] <= 1e-9, '虚拟IMU支撑节点、秩或刚体运动重现失败。')
    require(all(np.asarray(a).shape == (50,) and np.isfinite(a).all() for a in (pitch, normal, residual)),
        '虚拟IMU的50阶模态映射不完整或非有限。')
    require([int(row['grid']) for row in original] == [row['grid'] for row in supports],
        '虚拟IMU支持节点与原始记录不一致。')
    for a, b in zip(original, supports):
        for key in ('x_m', 'y_m', 'z_m', 'area_weight_m2'):
            require(np.isclose(float(a[key]), b[key], rtol=1e-10, atol=1e-12),
                f'虚拟IMU支撑节点{a["grid"]}的{key}不一致。')
    old = {int(r['mode_id']): r for r in read_csv(paths['stage_results']/'modal_screening_ranking.csv')}
    require(set(old) == set(range(7, 51)), '既有44阶虚拟IMU预筛表不完整。')
    for mode in range(7, 51):
        i = mode-1
        require(np.isclose(pitch[i], float(old[mode]['imu_pitch_slope_rad_per_modal_coordinate']),
                rtol=1e-6, atol=1e-11) and
            np.isclose(normal[i], float(old[mode]['imu_normal_displacement_m_per_modal_coordinate']),
                rtol=1e-6, atol=1e-11), f'虚拟IMU与既有SOL103映射不一致：模态{mode}')
    rows = [dict(mode_id=i+1, source_basis='SOL103_NATIVE_MASS',
        mode_type='RIGID_BODY' if i < 6 else 'ELASTIC',
        frequency_hz=float(source['modes'][i+1]['frequency_hz']),
        pitch_angle_rad_per_modal_coordinate=float(pitch[i]),
        basic_z_displacement_m_per_modal_coordinate=float(normal[i]),
        local_rigid_motion_fit_relative_residual=float(residual[i]),
        sensor_type='VIRTUAL_AREA_AVERAGE_NOT_HARDWARE') for i in range(50)]
    info.update(maximum_modal_patch_fit_relative_residual=float(np.max(residual)),
        source_basis='SOL103_NATIVE_MASS', map_to_aero_basis='UNRESOLVED',
        output_pitch_rate='pitch_rate = C_pitch_angle @ eta_dot (rad/s)',
        output_basic_z_acceleration='a_z = C_z_displacement @ eta_ddot (m/s^2)',
        normal_acceleration_note='BASIC Z惯性运动学加速度，不等同含重力/姿态修正的真实IMU比力或载荷因子。',
        physical_imu_status='NOT_AVAILABLE')
    return info, rows


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_value, allow_nan=False)+'\n',
        encoding='utf-8')


def publish(paths, result, context):
    root = paths['output']
    folder = root/'results_analysis'
    folder.mkdir(parents=True, exist_ok=True)
    checks = result['checks']
    source = context.get('source')
    condition = context.get('condition')
    native_bases = context.get('native_bases')
    aero = context.get('aero')
    physical = context.get('physical')
    sensor = context.get('sensor')
    modal_rows = []
    if source is not None:
        for mode, info in source['modes'].items():
            modal_rows.append(dict(mode_id=mode, mode_type='RIGID_BODY' if mode <= 6 else 'ELASTIC',
                frequency_hz=info['frequency_hz'], eigenvalue=info['eigenvalue'],
                generalized_mass=info['generalized_mass'], source_basis='SOL103_NATIVE_MASS',
                aero_basis_mapping=result['full_modal_basis_alignment_status']))
    sensor_rows = context.get('sensor_rows', [])
    physical_rows = context.get('physical_rows', [])
    write_csv(folder/'modal_mapping.csv', modal_rows, ['mode_id', 'mode_type', 'frequency_hz', 'eigenvalue',
        'generalized_mass', 'source_basis', 'aero_basis_mapping'])
    write_csv(folder/'sensor_modal_mapping.csv', sensor_rows, ['mode_id', 'source_basis', 'mode_type', 'frequency_hz',
        'pitch_angle_rad_per_modal_coordinate', 'basic_z_displacement_m_per_modal_coordinate',
        'local_rigid_motion_fit_relative_residual', 'sensor_type'])
    write_csv(folder/'physical_root_basis_checks.csv', physical_rows, ['native_point', 'frequency_hz',
        'eigenvalue_real', 'eigenvalue_imag', 'reduced_frequency', 'eigenvalue_match_error',
        'physical_projection_residual', 'coordinate_complex_mac'])
    write_csv(folder/'interface_checks.csv', [dict(check=k, **v) for k, v in checks.items()],
        ['check', 'status', 'detail'])
    source_records = source['records'] if source is not None else None
    manifest = dict(schema_version=1, interface_status=result['interface_status'],
        diagnostic_only=True, directly_usable_for_closed_loop=False,
        closed_loop_assembly_status='BLOCKED', source_records=source_records,
        operating_point=condition, structural_basis='SOL103_NATIVE_MASS_MODES_1_TO_50',
        aerodynamic_basis='MA4_PRESSURE_SOL145_NATIVE_MASS_MODES_1_TO_50',
        full_basis_mapping_status=result['full_modal_basis_alignment_status'],
        units=dict(mach='dimensionless', altitude='m', density='kg/m^3', velocity='m/s',
            dynamic_pressure='Pa', reference_chord='m', frequency='Hz', reduced_frequency='dimensionless',
            elevator_deflection='rad', pitch_rate='rad/s', basic_z_acceleration='m/s^2',
            modal_coordinate='MSC Nastran MASS-normalized generalized coordinate; not assumed to be metres'),
        aerodynamic_data=(dict(path=aero['matrix_path'], mach=4.,
            reduced_frequency_count=aero['k_count'], reduced_frequency_min=aero['k_min'],
            reduced_frequency_max=aero['k_max'],
            arrays=dict(Qhh='(91,50,50)', Qee='(91,44,44)', Qre='(91,6,44)',
                Qer='(91,44,6)', Qhdelta='(91,50)', aero_phi='(14592,50)',
                force_projection='(50,14592)', D1JE='(7296,1)', D2JE='(7296,1)'),
            domain='FREQUENCY_DOMAIN',
            dynamic_pressure_normalization='Q per unit dynamic pressure; multiply q_inf exactly once',
            control_column_units='modal generalized force per Pa and per radian of elevator input',
            generalized_force='F_h(i*omega) = q_inf * (Qhh(i*k) @ eta(i*omega) + Qhdelta(i*k) * delta_e(i*omega))',
            frequency_definition='k = omega * (reference_chord/2) / velocity',
            elevator=aero['control_definition'], elevator_input_units='rad') if aero else None),
        virtual_sensor=(dict(mapping_file=str(folder/'sensor_modal_mapping.csv'), source_basis=sensor['source_basis'],
            type=sensor['definition'], physical_sensor_status='NOT_AVAILABLE',
            coordinate_system=sensor['coordinate_system'], origin_basic_m=sensor['origin_basic_m'],
            node_count=sensor['node_count'], pitch_rate=sensor['output_pitch_rate'],
            basic_z_acceleration=sensor['output_basic_z_acceleration'],
            warning=sensor['normal_acceleration_note'], map_to_aero_basis='UNRESOLVED') if sensor else None),
        blockers=result['blockers'])
    write_json(folder/'ase_interface_manifest.json', manifest)
    write_json(folder/'analysis_summary.json', result)

    lines = ['# Ma4／30 km单点ASE数据接口核对', '',
        f'任务状态：{result["status"]}；接口状态：{result["interface_status"]}；'
        f'数值核对：{result["numerical_status"]}；求解器调用：0次。',
        '本任务核对既有数据，不能据此宣称状态空间或闭环模型已验证。', '',
        '## 数据与工况', '']
    if source and condition:
        lines += [f'当前带蒙皮结构材料积分质量为{source["mass"]["mass_kg"]:.6f} kg，'
            f'质心BASIC XYZ={source["mass"]["cg_m"]} m；SOL103包含六阶刚体和44阶弹性MASS模态。',
            f'Ma={condition["mach"]:g}，高度{condition["altitude_m"]:g} m，'
        f'ρ={condition["density_kg_m3"]:g} kg/m³，V={condition["velocity_m_s"]:.4f} m/s，'
            f'q={condition["dynamic_pressure_pa"]:.6f} Pa。采用未变形、无预应力、零结构阻尼的线性模型；'
            '未继承10°静配平载荷、舵偏或约束。']
    else:
        lines.append('结构或工况资料不完整，未发布单点数据通过结论。')
    if aero:
        lines += [f'7296个ZONA51气动box中，升降舵AELIST包含{aero["elevator_box_count"]}个box；'
            f'舵偏单位为{aero["input_units"]}。Ma4气动力和控制列包含{aero["k_count"]}个频点，'
            f'k范围为{aero["k_min"]:g}～{aero["k_max"]:.6f}。',
            '气动力按单位动压归一化；在对应MASS坐标和舵偏约定下，使用时将q乘一次。'
            '低、中、高三个频点的原生OP4已分别与汇总矩阵核对。机身没有非定常气动网格。']
    if native_bases:
        lines.append(f'30 km与Ma4气动导出的原生模态基底对齐残差为{native_bases["alignment_residual"]:.6g}。')
    if physical:
        lines += [f'{physical["oscillatory_vector_count"]}个原生振荡复振型的SOL103物理投影最小复MAC为'
            f'{physical["minimum_root_mac"]:.15g}，最大物理重构残差为'
            f'{physical["maximum_physical_projection_residual"]:.6g}。',
            f'这些振荡向量张成的实数空间条件数约为{physical["condition_number"]:.6g}；'
            f'已检查的原生PHDH有{physical["phdh_rows"]}行，'
            f'按GRID与RBE3从属自由度粗计为{physical["approximate_independent_grid_dofs"]}项，'
            '相差的自由度性质尚未确认。现有抽查不能证明完整50阶逐坐标对应。']
    if sensor:
        lines += [f'虚拟IMU采用质心附近{sensor["node_count"]}个机身蒙皮节点的面积加权运动，'
            f'刚体运动重现残差为{sensor["rigid_reproduction_residual"]:.6g}；'
            f'50阶中最大局部拟合相对残差为{sensor["maximum_modal_patch_fit_relative_residual"]:.6g}。',
            '该映射仅表示局部平均运动，不等同实际IMU安装位置。俯仰角速率为Cθ·η̇，'
            'BASIC Z向运动学加速度为Cz·η̈；后者不等同已包含重力和姿态修正的传感器比力。']
    lines += ['', '## 检查结果与阻塞', '', '| 检查 | 状态 | 说明 |', '|---|---|---|']
    names = dict(structure_modal='结构与SOL103', condition='目标工况', native_bases='SOL145原生基底',
        aero='非定常气动与舵面', physical_modal_coordinates='46个振荡根的模态坐标',
        virtual_sensor='虚拟IMU', full_50_coordinate_mapping='完整50阶坐标映射',
        physical_sensor='实际IMU', source_preservation='来源保护')
    for name, record in checks.items():
        lines.append(f'| {names.get(name, name)} | {record["status"]} | {str(record["detail"]).replace("|", "/")} |')
    lines += ['', '当前阻塞：', '']
    lines += ['- '+item for item in result['blockers']] if result['blockers'] else ['- 无。']
    lines += ['', '具体数据、矩阵来源、模态基底及单位见`ase_interface_manifest.json`和相关CSV。'
        '未开展RFA、控制器、状态空间极点或网格／模态数量／容差验证。', '']
    (folder/'ase_interface_report.md').write_text('\n'.join(lines), encoding='utf-8')
    description = ['analysis_summary.json：核对状态、数值结果、阻塞项和实际来源；solver_calls=0。',
        'ase_interface_manifest.json：单点工况、数据位置、矩阵形状、单位和基底使用约束。',
        'interface_checks.csv：结构、工况、气动、基底及传感器逐项状态。',
        'modal_mapping.csv：SOL103原生50阶编号、频率Hz及基底对应状态。',
        'sensor_modal_mapping.csv：虚拟IMU每阶俯仰角rad/模态坐标、BASIC Z位移m/模态坐标及局部拟合残差。',
        'physical_root_basis_checks.csv：原生振荡根频率Hz、特征值s^-1、约化频率、物理投影残差和复MAC。',
        'ase_interface_report.md：中文核对结果和缺项；不代表闭环模型已验证。']
    (folder/'文件说明.txt').write_text('\n'.join(description)+'\n', encoding='utf-8')
    guide = ['最终采用任务', f'父级：{root}', f'算例：{result.get("final_case")}；状态：{result["status"]}。',
        '范围：Ma4／30 km数据接口诊断；50阶MASS、7296气动box，原生PK／TCUB EPS=1e-5。',
        '报告：results_analysis/ase_interface_report.md', '', '任务引用与复用关系',
        f'{paths["source"]}/structure.bdf 与 sol103 → 本任务 → 结构继承及实际模态检查 → 只读核对。',
        f'{paths["case"]} → 本任务 → 30 km／Ma4原生工况、质量和复振型 → 只读核对。',
        f'{paths["scan"]} 与 {paths["control"]} → 本任务 → 已完成Ma4气动力和舵面矩阵 → 单项结果只读核对。',
        f'{paths["stage_results"]}/virtual_imu_support_nodes.csv → 本任务 → 虚拟传感器支持节点 → 只读核对。',
        '已取消宽Mach任务保持取消；历史79 t／Ma0.6传感器和气动力数值不作为本模型输入。',
        '执行：D:\\anaconda3\\envs\\pyNastran\\python.exe -X utf8 -B -m Nastran.ase_single_point_interface；只写本目录，不调用求解器。',
        '各项状态和阻塞见results_analysis/analysis_summary.json。']
    (root/'任务说明.txt').write_text('\n'.join(guide)+'\n', encoding='utf-8')


def run_audit(root=ROOT):
    ensure_windows_username()
    paths = paths_for(root)
    protect_paths(paths)
    before = snapshot(paths)
    context = {}
    result = dict(label='MA4_30KM_ASE_SINGLE_POINT_INTERFACE', status='IN_PROGRESS',
        numerical_status='NOT_RUN', interface_status='NOT_RUN', solver_calls=0,
        final_case=None, final_directory=None, adoption_status='NOT_ADOPTED',
        full_modal_basis_alignment_status='NOT_RUN', physical_sensor_status='NOT_RUN',
        state_space_status='NOT_RUN', rfa_status='NOT_RUN', controller_status='NOT_RUN',
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        cancelled_wide_mach_task_status='UNCHANGED_CANCELLED', checks={}, blockers=[])

    def stage(name, dependencies, fn):
        missing = [key for key in dependencies if key not in context]
        if missing:
            result['checks'][name] = dict(status='BLOCKED', detail='缺少前置检查：'+', '.join(missing))
            return
        try:
            value = fn()
            if name == 'structure_modal':
                context['config'], context['source'], context['basis'] = value
            elif name == 'physical_modal_coordinates':
                context['physical'], context['physical_rows'] = value
            elif name == 'virtual_sensor':
                context['sensor'], context['sensor_rows'] = value
            else:
                context[name] = value
            details = dict(structure_modal='结构版本、质量、50阶模态及六维刚体空间通过。',
                condition='实际INCLUDE、Ma4／30 km与SI工况通过。',
                native_bases='30 km与气动导出基底、模态质量及特征值通过。',
                aero='91个频点索引及矩阵检查通过，3个频点对照原生OP4。',
                physical_modal_coordinates='46个振荡根完成物理投影及逐根复MAC检查。',
                virtual_sensor='137节点虚拟IMU及50阶SOL103模态映射通过诊断检查。')
            result['checks'][name] = dict(status='PASS', detail=details[name])
        except Exception as error:
            text = str(error)
            missing_input = isinstance(error, FileNotFoundError) or any(x in text.lower() for x in
                ('missing', 'no such file', '缺少', '缺失', '未读到'))
            result['checks'][name] = dict(status='BLOCKED' if missing_input else 'FAIL',
                detail=type(error).__name__+': '+text)

    stage('structure_modal', [], lambda: load_source(paths))
    stage('condition', ['config', 'source'], lambda: check_flight(paths, context['config'], context['source']))
    stage('native_bases', ['source', 'condition'], lambda: check_native_bases(paths, context['source']))
    stage('aero', ['source', 'native_bases'], lambda: check_aero_control(paths, context['source'], context['native_bases']))
    stage('physical_modal_coordinates', ['source', 'basis', 'condition', 'aero'], lambda:
        check_physical_basis(paths, context['source'], context['basis'], context['condition'], context['aero']))
    stage('virtual_sensor', ['source', 'basis'], lambda: check_virtual_sensor(paths, context['source'], context['basis']))

    if 'physical' in context:
        result['full_modal_basis_alignment_status'] = 'UNRESOLVED'
        result['checks']['full_50_coordinate_mapping'] = dict(status='UNRESOLVED',
            detail='已核查原生PHDH未提供完整D集GRID/分量顺序；46个振荡样本张成空间病态，无法独立证明全部50阶。')
        result['blockers'].append('完整50阶SOL103与气动基底的原生自由度顺序尚未可靠确认，禁止直接拼接传感器映射与气动矩阵。')
    else:
        result['full_modal_basis_alignment_status'] = 'BLOCKED'
        result['checks']['full_50_coordinate_mapping'] = dict(status='BLOCKED', detail='物理模态坐标核对未完成。')
        result['blockers'].append('物理模态基底核对未完成，不能拼接传感器与气动矩阵。')
    result['physical_sensor_status'] = 'NOT_AVAILABLE' if 'sensor' in context else 'BLOCKED'
    result['checks']['physical_sensor'] = dict(status=result['physical_sensor_status'],
        detail='未提供当前结构的实际IMU安装点、朝向与传感器模型；虚拟面积平均映射仅作诊断。')
    result['blockers'].append('当前结构的实际IMU安装点、方向与测量模型未确认。')
    try:
        preserved = before == snapshot(paths)
    except OSError as error:
        preserved = False
        result['checks']['source_preservation'] = dict(status='FAIL', detail='来源复核失败：'+str(error))
    else:
        result['checks']['source_preservation'] = dict(status='PASS' if preserved else 'FAIL',
            detail='来源和历史目录文件大小及修改时间未变。' if preserved else '来源或历史目录的文件发生变化。')
    result['source_preservation_status'] = 'PASS' if preserved else 'FAIL'
    states = [r['status'] for r in result['checks'].values()]
    if 'FAIL' in states:
        result.update(status='FAIL', numerical_status='FAIL', interface_status='FAIL')
    elif 'BLOCKED' in states:
        result.update(status='BLOCKED', numerical_status='BLOCKED', interface_status='BLOCKED')
    else:
        result.update(status='PARTIAL', numerical_status='PASS', interface_status='PARTIAL',
            final_case='Ma4_30km_single_point_interface', final_directory=str(paths['output']),
            adoption_status='DIAGNOSTIC_ONLY')
    result['condition'] = context.get('condition')
    if 'source' in context:
        result['mass_properties'] = context['source']['mass']
        result['source_records'] = context['source']['records']
    if 'native_bases' in context:
        result['native_basis_check'] = {k: context['native_bases'][k] for k in
            ('alignment_residual', 'orthogonality_error', 'stiffness_relative_error')}
    if 'aero' in context:
        result['aerodynamic_check'] = context['aero']
    if 'physical' in context:
        result['physical_modal_check'] = context['physical']
    if 'sensor' in context:
        result['virtual_sensor'] = context['sensor']
    publish(paths, result, context)
    return result


def main():
    result = run_audit()
    print('Ma4/30 km ASE interface:', result['status'],
        'numerical:', result['numerical_status'], 'solver_calls:', result['solver_calls'])
    for item in result['blockers']:
        print('BLOCKER:', item)
    return 2 if result['status'] in ('FAIL', 'BLOCKED') else 0


if __name__ == '__main__':
    raise SystemExit(main())
