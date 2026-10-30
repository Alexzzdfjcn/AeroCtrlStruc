"""Resolve the Ma4/30 km modal coordinates and define a provisional IMU.

Only existing native results are read. No solver, model generation or cleanup is
dispatched by this entry point.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran import ase_single_point_interface as audit
from Nastran import current_flutter as native
from Nastran.altitude_flutter import includes
from Nastran.flutter_search import read_pk_modal_vectors_f06
from Nastran.flutter_speed import align_basis, read_native_basis
from Nastran.structure_native import _op2


OUTPUT = 'MA37_ase_single_point_ma4_interface_resolution'
PILOT = 'mach_4p00/pilot_q_400kpa_buffered_io'
IMU_GRID = 11031272
IMU_SUPPORT = {12061162, 12061163}
NMODES = 50


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(),
        '待比较数据维度不一致或非有限。')
    return float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-30))


def fit_transform(native_coordinates, projected_coordinates):
    """Fit source coordinates = T @ 30 km coordinates, retaining complex phase."""
    x, y = np.asarray(native_coordinates), np.asarray(projected_coordinates)
    require(x.shape == y.shape and x.ndim == 2 and x.shape[0] == NMODES,
        '模态坐标矩阵维度错误。')
    require(np.isfinite(x).all() and np.isfinite(y).all(), '模态坐标包含非有限值。')
    xr, yr = np.column_stack((x.real, x.imag)), np.column_stack((y.real, y.imag))
    singular = np.linalg.svd(xr, compute_uv=False)
    require(len(singular) == NMODES and singular[-1] > 0, '原生根不能覆盖完整50阶坐标。')
    condition = float(singular[0]/singular[-1])
    require(condition <= 1e4, f'原生根的坐标覆盖病态，条件数={condition:.6g}。')
    raw = np.linalg.lstsq(xr.T, yr.T, rcond=None)[0].T
    orthogonality = float(np.linalg.norm(raw.T@raw-np.eye(NMODES)))
    require(orthogonality <= 1e-3, f'原生坐标变换不满足MASS基底正交性：{orthogonality:.6g}。')
    u, _, vh = np.linalg.svd(raw)
    transform = u@vh
    residual = relative(transform@x, y)
    require(residual <= 1e-3, f'50阶坐标重建残差过大：{residual:.6g}。')
    return transform, dict(rank=int(np.linalg.matrix_rank(xr)), condition_number=condition,
        raw_orthogonality_error=orthogonality, coordinate_relative_residual=residual,
        polar_correction_relative=relative(transform, raw))


def validate_reconstruction(phi, transform, coordinates, physical, label):
    prediction = phi@transform@coordinates
    total = relative(prediction, physical)
    denominator = np.maximum(np.linalg.norm(physical, axis=0), 1e-30)
    per_root = np.linalg.norm(prediction-physical, axis=0)/denominator
    worst = float(np.max(per_root))
    require(total <= 1e-3 and worst <= 1e-3,
        f'{label}物理振型重现未通过：总体={total:.6g}，单根最大={worst:.6g}。')
    return dict(relative_residual=total, max_root_relative_residual=worst)


def select_grids(basis):
    ids = sorted(int(n) for n, kind in basis.node_gridtype if kind == 1)
    require(len(ids) >= 2000, 'SOL103物理GRID不足以独立分组。')
    selected = [ids[i] for i in np.linspace(0, len(ids)-1, 2000, dtype=int)]
    return selected[::2], selected[1::2]


def physical_basis(basis, ids):
    positions = {int(n): i for i, (n, kind) in enumerate(basis.node_gridtype) if kind == 1}
    require(all(n in positions for n in ids), 'SOL103缺少物理投影节点。')
    return np.asarray(basis.data[:, [positions[n] for n in ids], :]).reshape(NMODES, -1).T.astype(float)


def native_vectors(directory, train, test, coordinate_map, sensor_grid=IMU_GRID):
    output = _op2(directory/'main_sol145.op2', ['eigenvectors'])
    tables = [v for v in output.eigenvectors.values() if np.iscomplexobj(v.data) and v.isubcase == 1]
    require(len(tables) == 1, 'SOL145缺少唯一的SUBCASE 1原生复振型表。')
    table = tables[0]
    vectors = [v for v in read_pk_modal_vectors_f06(directory/'main_sol145.f06') if v['subcase'] == 1]
    require(len(vectors) == len(table.eigrs) == NMODES, '原生振型未包含50条根。')
    costs = np.array([[abs(complex(table.eigrs[i], abs(table.eigis[i]))-v['eigenvalue'])
        for v in vectors] for i in range(NMODES)])
    ii, jj = linear_sum_assignment(costs)
    for i, j in zip(ii, jj):
        pole = complex(table.eigrs[i], abs(table.eigis[i]))
        require(costs[i, j] <= max(.001, .001*abs(pole)), 'F06与OP2原生根无法对应。')
    positions = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    require(all(n in positions for n in train+test+[sensor_grid]), 'SOL145物理振型缺少指定GRID。')
    coordinates = np.column_stack([vectors[j]['coordinates'] for j in jj])
    require(coordinates.shape == (NMODES, NMODES) and np.isfinite(coordinates).all(),
        '原生广义坐标缺失或非有限。')
    scale = np.linalg.norm(coordinates, axis=0)
    require(np.all(scale > 0), '原生广义坐标存在零向量。')
    coordinates = coordinate_map@coordinates/scale
    shapes = table.data[ii, :, :].copy()
    negative = np.asarray(table.eigis)[ii] < 0
    shapes[negative] = shapes[negative].conj()
    def extract(ids):
        return shapes[:, [positions[n] for n in ids], :].reshape(NMODES, -1).T/scale
    sensor = shapes[:, positions[sensor_grid], :].T/scale
    return coordinates, extract(train), extract(test), sensor, dict(
        root_count=NMODES, real_root_count=int(np.count_nonzero(np.abs(np.asarray(table.eigis)) < 1e-5)),
        oscillatory_root_count=int(np.count_nonzero(np.abs(np.asarray(table.eigis)) >= 1e-5)),
        max_f06_op2_eigenvalue_difference=float(np.max(costs[ii, jj])))


def validate_pilot_point(density_ratio, mach, velocity, reference_density):
    values = (density_ratio, mach, velocity, reference_density)
    require(all(np.isfinite(v) for v in values) and density_ratio > 0 and reference_density > 0,
        '400 kPa验证工况数据非有限或密度无效。')
    pressure = .5*density_ratio*reference_density*abs(velocity)**2
    require(np.isclose(mach, 4., rtol=0, atol=1e-12) and np.isclose(pressure, 400000., rtol=1e-8),
        f'独立验证工况不是Ma4／400 kPa：Mach={mach}，q={pressure:.9g} Pa。')
    return float(pressure)


def check_pilot(paths):
    qscan = paths['root']/'output/MA37_internal_plate_Ma4_qscan_sol145'
    summary = audit.read_json(qscan/'results_analysis/analysis_summary.json')
    record = summary.get('jobs', {}).get(PILOT, {})
    directory = qscan/PILOT
    require(summary.get('numerical_status') == 'PASS' and record.get('status') == 'PASS'
        and Path(record.get('directory', '')).resolve() == directory.resolve()
        and float(summary.get('mach', 0)) == 4., '400 kPa独立复核算例未通过或工况不匹配。')
    tree = includes(directory/'main_sol145.bdf')
    require((qscan/'structure.bdf').resolve() in tree and (qscan/'aero_flutter.bdf').resolve() in tree,
        '400 kPa算例缺少实际结构或气动INCLUDE。')
    require((qscan/'structure.bdf').read_bytes() == (paths['source']/'structure.bdf').read_bytes()
        and (qscan/'aero_flutter.bdf').read_bytes() == (paths['flutter']/'aero_flutter.bdf').read_bytes(),
        '400 kPa算例与单点结构或气动几何不一致。')
    model = audit._read_model(directory/'flutter_parameters.bdf')
    aero_model = audit._read_model(qscan/'aero_flutter.bdf')
    require(len(model.flutters) == 1 and aero_model.aero is not None, '400 kPa参数卡不完整。')
    flutter = next(iter(model.flutters.values()))
    density = model.flfacts[flutter.density].factors
    mach = model.flfacts[flutter.mach].factors
    velocity = model.flfacts[flutter.reduced_freq_velocity].factors
    require(len(density) == len(mach) == len(velocity) == 1, '400 kPa验证算例不是单个工况。')
    validate_pilot_point(float(density[0]), float(mach[0]), float(velocity[0]), float(aero_model.aero.rho_ref))
    native.completed(directory, 'main_sol145', zona=True)
    require(native.fresh_native(directory, tree), '400 kPa原生结果缺失或早于输入。')
    return qscan, directory


def imu_definition(source, basis, paths):
    model = source['model']
    require(IMU_GRID in model.nodes, f'暂定IMU节点{IMU_GRID}不存在。')
    node = model.nodes[IMU_GRID]
    require(node.cd == 0, '暂定IMU节点的输出坐标系不是BASIC。')
    roles = {int(row['element_id']): row for row in
        audit.read_csv(paths['source']/'results_analysis/revised_element_roles.csv')}
    for eid in IMU_SUPPORT:
        element = model.elements.get(eid)
        require(element is not None and element.type == 'CBEAM' and IMU_GRID in element.node_ids
            and roles.get(eid, {}).get('role') == 'internal_fuselage_frame',
            f'暂定IMU安装点缺少机身框梁支撑：{eid}。')
    matches = [i for i, (n, kind) in enumerate(basis.node_gridtype) if int(n) == IMU_GRID and kind == 1]
    require(len(matches) == 1, 'SOL103缺少暂定IMU节点或节点重复。')
    modes = np.asarray(basis.data[:, matches[0], :], dtype=float)
    require(modes.shape == (NMODES, 6) and np.isfinite(modes).all(), 'IMU节点模态数据缺失或非有限。')
    require(np.linalg.norm(modes[:6, 4]) > 0 and np.linalg.norm(modes[:6, 2]) > 0,
        'IMU节点的刚体俯仰或Z向平移映射缺失。')
    origin = np.asarray(node.get_position(), dtype=float)
    cg = np.asarray(source['mass']['cg_m'], dtype=float)
    return modes, dict(grid=IMU_GRID, position_basic_m=origin.tolist(), cg_basic_m=cg.tolist(),
        offset_from_cg_basic_m=(origin-cg).tolist(), supporting_cbeam_ids=sorted(IMU_SUPPORT),
        axes='传感器轴与未变形BASIC坐标系一致；俯仰角速率取+Y，法向量取+Z',
        physical_installation_status='DESIGN_ASSUMPTION_NOT_HARDWARE_CONFIRMED',
        model='理想质量忽略的点式传感器；未包含噪声、带宽、延迟和结构安装座',
        gyroscope='delta_omega_y = C_ry @ eta_dot，rad/s',
        accelerometer='delta_a_basic_z = C_uz @ eta_ddot，m/s^2',
        specific_force='f_sensor = R_sensor_from_basic @ (a_basic - g_basic)；若基准轴与BASIC一致、'
            '基准惯性加速度为0且重力沿BASIC -Z，f_z的增量一阶等于delta_a_basic_z，'
            '基准值为+9.80665 m/s^2。一般情况须按完整姿态和基准加速度重算。')


def preserve_snapshot(paths, extra):
    result = audit.snapshot(paths)
    for root in extra:
        if not root.is_dir():
            result[str(root)] = None
        else:
            for file in root.rglob('*'):
                if file.is_file():
                    stat = file.stat()
                    result[str(file)] = (stat.st_size, stat.st_mtime_ns)
    return result


def write_failure(output, message):
    folder = output/'results_analysis'
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('basis_transform.npz', 'imu_modal_mapping.csv'):
        path = folder/name
        if path.is_file():
            path.unlink()
    result = dict(status='FAIL', interface_ready=False, solver_calls=0, errors=[message],
        state_space_status='NOT_RUN', controller_status='NOT_RUN')
    (folder/'analysis_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (folder/'ase_interface_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    (folder/'ase_resolution_report.md').write_text('# Ma4／30 km单点ASE接口核对\n\n状态：FAIL。\n\n'+message+'\n', encoding='utf-8')
    (folder/'文件说明.txt').write_text('analysis_summary.json与ase_interface_manifest.json：失败状态和原因。\n'
        'ase_resolution_report.md：失败说明。\n', encoding='utf-8')
    (output/'任务说明.txt').write_text('最终采用任务：无。\n本次Ma4／30 km单点接口检查失败，未调用求解器。\n'
        '原因：'+message+'\n', encoding='utf-8')
    return result


def run(root=audit.ROOT):
    paths = audit.paths_for(root)
    output = paths['root']/'output'/OUTPUT
    require(not output.is_symlink() and output.resolve().parent == (paths['root']/'output').resolve(),
        '接口输出目录不安全。')
    previous = paths['output']
    qscan_path = paths['root']/'output/MA37_internal_plate_Ma4_qscan_sol145'
    before = preserve_snapshot(paths, (previous, qscan_path))
    audit.ensure_windows_username()
    try:
        config, source, basis = audit.load_source(paths)
        condition = audit.check_flight(paths, config, source)
        bases = audit.check_native_bases(paths, source)
        aero = audit.check_aero_control(paths, source, bases)
        _, pilot = check_pilot(paths)
        train, heldout = select_grids(basis)
        phi_train, phi_heldout = physical_basis(basis, train), physical_basis(basis, heldout)
        for name, phi in [('训练节点', phi_train), ('留出节点', phi_heldout)]:
            require(np.linalg.matrix_rank(phi) == NMODES and np.linalg.cond(phi) <= 1e4,
                name+'物理模态投影秩不足或病态。')
        x, y, z, sensor30, roots30 = native_vectors(paths['case'], train, heldout, np.eye(NMODES))
        transform30, fit = fit_transform(x, np.linalg.pinv(phi_train, rcond=1e-10)@y)
        train_check = validate_reconstruction(phi_train, transform30, x, y, '30 km训练节点')
        heldout_check = validate_reconstruction(phi_heldout, transform30, x, z, '30 km留出节点')
        phi30, _, stiffness30 = read_native_basis(paths['case']/'native_basis.op4', NMODES)
        phi_pilot, _, _ = read_native_basis(pilot/'native_basis.op4', NMODES)
        pilot_to_30, pilot_basis_residual = align_basis(phi30, phi_pilot, NMODES)
        xp, yp, zp, sensor_pilot, roots_pilot = native_vectors(pilot, train, heldout, pilot_to_30)
        pilot_train = validate_reconstruction(phi_train, transform30, xp, yp, '400 kPa训练节点')
        pilot_heldout = validate_reconstruction(phi_heldout, transform30, xp, zp, '400 kPa留出节点')
        source_stiffness = np.diag([source['modes'][i]['eigenvalue'] for i in range(1, 51)])
        stiffness_error = relative(transform30.T@source_stiffness@transform30, stiffness30)
        require(stiffness_error <= 1e-5, f'变换后的模态刚度不一致：{stiffness_error:.6g}。')
        imu_modes, imu = imu_definition(source, basis, paths)
        sensor30_check = validate_reconstruction(imu_modes.T, transform30, x, sensor30, '30 km IMU节点')
        sensor_pilot_check = validate_reconstruction(imu_modes.T, transform30, xp, sensor_pilot, '400 kPa IMU节点')
        transform_aero = transform30@bases['transform_from_matrix_to_30km']
        require(np.linalg.norm(transform_aero.T@transform_aero-np.eye(NMODES)) <= 1e-3,
            '气动坐标变换未保持MASS正交性。')
        if before != preserve_snapshot(paths, (previous, qscan_path)):
            raise ValueError('来源或历史目录文件大小／修改时间发生变化。')
        result = dict(status='PASS_WITH_ASSUMED_IMU', numerical_status='PASS', interface_ready=True,
            full_modal_basis_alignment_status='PASS_PHYSICAL_RECONSTRUCTION',
            native_d_set_order_status='NOT_AVAILABLE_NOT_REQUIRED_FOR_RECONSTRUCTION',
            physical_sensor_status=imu['physical_installation_status'], solver_calls=0,
            source_preservation_status='PASS', final_case='Ma4_30km_single_point',
            final_directory=str(output), adoption_status='DIAGNOSTIC_INTERFACE_ONLY',
            rfa_status='NOT_RUN', state_space_status='NOT_RUN', controller_status='NOT_RUN',
            mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
            condition=condition, basis_fit=fit, roots_30km=roots30, roots_400kpa=roots_pilot,
            train=train_check, heldout=heldout_check, pilot_train=pilot_train,
            pilot_heldout=pilot_heldout, imu_30km=sensor30_check, imu_400kpa=sensor_pilot_check,
            pilot_native_basis_residual=pilot_basis_residual, stiffness_relative_error=stiffness_error,
            imu=imu)
        return publish(output, paths, source, bases, aero, imu_modes, transform30, transform_aero, result)
    except (OSError, ValueError, KeyError, StopIteration, np.linalg.LinAlgError) as error:
        return write_failure(output, str(error))


def publish(output, paths, source, bases, aero, imu_modes, transform30, transform_aero, result):
    folder = output/'results_analysis'
    folder.mkdir(parents=True, exist_ok=True)
    gyro = imu_modes[:, 4]@transform_aero
    normal = imu_modes[:, 2]@transform_aero
    np.savez_compressed(folder/'basis_transform.npz', sol103_from_30km=transform30,
        sol103_from_aero=transform_aero, imu_pitch_angle_per_aero_coordinate=gyro,
        imu_z_displacement_per_aero_coordinate=normal)
    rows = [dict(sol103_mode_id=i+1, aero_coordinate_id=i+1,
        sol103_frequency_hz=float(source['modes'][i+1]['frequency_hz']),
        sol103_pitch_angle_rad_per_coordinate=float(imu_modes[i, 4]),
        sol103_z_displacement_m_per_coordinate=float(imu_modes[i, 2]),
        aero_pitch_angle_rad_per_coordinate=float(gyro[i]),
        aero_z_displacement_m_per_coordinate=float(normal[i])) for i in range(NMODES)]
    audit.write_csv(folder/'imu_modal_mapping.csv', rows, list(rows[0]))
    manifest = dict(status=result['status'], interface_ready=True, directly_usable_for_closed_loop=False,
        modal_transform_file=str(folder/'basis_transform.npz'),
        convention='eta_SOL103 = sol103_from_aero @ eta_aero；Qhh和Qhdelta保持气动原生基底。',
        source_30km_to_aero_basis=bases['transform_from_matrix_to_30km'].tolist(),
        aerodynamic_matrix_file=aero['matrix_path'], dynamic_pressure_pa=result['condition']['dynamic_pressure_pa'],
        force='F_h(iω)=q∞[Qhh(ik)η_aero(iω)+Qhδ(ik)δe(iω)]；Q按单位动压归一化，δe为rad。',
        imu_modal_mapping_file=str(folder/'imu_modal_mapping.csv'), imu=result['imu'],
        physical_sensor_status=result['physical_sensor_status'],
        closed_loop_status='NOT_VALIDATED: RFA、状态空间和控制器尚未建立或验收。')
    for name, content in [('analysis_summary.json', result), ('ase_interface_manifest.json', manifest)]:
        (folder/name).write_text(json.dumps(content, ensure_ascii=False, indent=2, default=audit.json_value),
            encoding='utf-8')
    report = f'''# Ma4／30 km单点ASE模态与IMU接口核对

## 结果与范围

单点接口状态 **{result['status']}**，数值状态 **{result['numerical_status']}**。结构为23,489.480352 kg带蒙皮整机，50阶MASS模态包含六阶刚体及44阶弹性；气动模型为7296 box。Ma4、30 km，ρ=0.01801 kg/m³、V=1207.2228 m/s、q=13123.768934 Pa。未调用求解器。

## 50阶模态坐标

使用30 km原生50条根（{result['roots_30km']['oscillatory_root_count']}条振荡、{result['roots_30km']['real_root_count']}条实根）及对应物理振型，分1000个训练节点和1000个留出节点估计SOL103与SOL145的MASS坐标变换。4条实根中有两对原生结果重复，不将其视为四个独立方向；完整覆盖由所有根的实部／虚部矩阵秩和独立算例检查。根坐标覆盖条件数为{result['basis_fit']['condition_number']:.6g}；原始变换正交性残差{result['basis_fit']['raw_orthogonality_error']:.6g}，经最近正交矩阵修正后变换刚度相对残差{result['stiffness_relative_error']:.6g}。30 km留出节点物理振型重现相对残差为{result['heldout']['relative_residual']:.6g}，单根最大{result['heldout']['max_root_relative_residual']:.6g}。

独立使用已验收的Ma4、400 kPa原生算例检查：先以PHDH对齐其与30 km原生基底，对齐残差{result['pilot_native_basis_residual']:.6g}；留出节点重现相对残差{result['pilot_heldout']['relative_residual']:.6g}，单根最大{result['pilot_heldout']['max_root_relative_residual']:.6g}。这些数值尺度用于接口检查，不是物理误差界。原生D集GRID／分量顺序仍未提取；本次以物理振型重建完整坐标，不宣称已恢复该顺序。

变换方向为 η_SOL103 = T η_aero，T见basis_transform.npz。Qhh和Qhδ保持原气动基底；频域广义气动力按单位动压归一化，使用时q只乘一次，升降舵输入单位rad。

## 暂定IMU

用户确认尚无实际安装信息，故为仿真暂定机身框梁节点 **GRID {IMU_GRID}**，BASIC坐标{result['imu']['position_basic_m']} m，支撑梁为{result['imu']['supporting_cbeam_ids']}。其相对质心偏置{result['imu']['offset_from_cg_basic_m']} m；测点不是质心，也不是实物安装确认。传感器轴与未变形BASIC一致，+Y测俯仰角速率，+Z测法向加速度。点式传感器不增加质量和结构连接。

输出角速率为 C_ry η̇，Z向运动学加速度为 C_uz η̈。一般比力按 f_sensor=R_sensor←basic(a_basic−g_basic) 计算；仅在基准轴与BASIC一致、基准惯性加速度为0且重力沿−Z时，其Z分量增量一阶等于上述Z向运动学加速度，基准值+9.80665 m/s²。当前未建传感器噪声、带宽、延迟或安装座；实际安装位置和方向需在硬件设计时确认。两工况IMU节点物理振型总体重现残差分别为{result['imu_30km']['relative_residual']:.6g}和{result['imu_400kpa']['relative_residual']:.6g}。

## 结论边界

本次解决仿真数据所需的50阶坐标对应，并提供暂定点式IMU接口；它不是实物安装验收。RFA、状态空间实现、控制器与闭环性能均未运行，不能据此宣称ASE模型或闭环控制已验证。未增加网格、模态数量和容差复核。
'''
    (folder/'ase_resolution_report.md').write_text(report, encoding='utf-8')
    (folder/'文件说明.txt').write_text('analysis_summary.json：状态与数值检查。\n'
        'ase_interface_manifest.json：工况、引用关系、单位与接口约定。\n'
        'basis_transform.npz：SOL103／30 km／气动基底变换及IMU映射。\n'
        'imu_modal_mapping.csv：50阶源基底和气动基底的角位移及Z位移映射；单位为rad或m每模态坐标；'
        '同一行按各自编号并列，基底对应关系以变换矩阵为准。\n'
        'ase_resolution_report.md：中文核对结果与局限。\n', encoding='utf-8')
    (output/'任务说明.txt').write_text('最终采用任务\n'
        f'父级：{output}\n算例：Ma4_30km_single_point；7296 box；PK EPS=1e-5；'
        f'状态：{result["status"]}；报告：{folder/"ase_resolution_report.md"}\n\n'
        '任务引用与复用关系\n'
        f'{paths["source"]}/structure.bdf及sol103 → 本任务 → 结构、物理模态与质量 → 只读复用。\n'
        f'{paths["case"]} → 本任务 → 30 km原生根、物理振型与基底 → 只读复用。\n'
        f'{paths["scan"]}及{paths["control"]} → 本任务 → 既有Ma4气动／升降舵数据 → 只读复核；宽Mach阶段保持取消。\n'
        f'{pilot_directory(paths)} → 本任务 → 400 kPa独立基底和物理振型复核 → 只读复用。\n'
        f'{paths["output"]} → 本任务 → 前次审计与阻塞记录 → 保留。\n'
        'IMU安装为用户同意的暂定设计假设，不等同实物确认。未调用求解器。\n', encoding='utf-8')
    return result


def pilot_directory(paths):
    return paths['root']/'output/MA37_internal_plate_Ma4_qscan_sol145'/PILOT


def main():
    result = run()
    print('Ma4/30 km ASE interface:', result['status'], 'solver_calls:', result['solver_calls'])
    for error in result.get('errors', []):
        print('ERROR:', error)
    return 0 if result['status'] == 'PASS_WITH_ASSUMED_IMU' else 1


if __name__ == '__main__':
    raise SystemExit(main())
