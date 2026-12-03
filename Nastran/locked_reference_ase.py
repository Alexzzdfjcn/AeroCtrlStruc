"""Latest locked shape-0, 16 structural coordinates and two-control Ma4 ASE."""

import argparse
import copy
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat, savemat
from scipy.optimize import brentq, root as solve_root

from config import ProjectConfig
from mesh.mesh_preprocess import prepare_surface_mesh
from project_io.surface_reader import read_surface_mesh
from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.ase_elevator import box_geometry
from Nastran.flutter_speed import cache_key_scale
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include
from Nastran.runner import run_nastran
from Nastran.structure_native import native_mass_properties_f06
from Nastran.wide_mach_atmosphere import pressure_state


BASE = Path(__file__).resolve().parents[1]
T_BODY = np.diag([-1., 1., -1.])
MODE_IDS = np.array([7, 9, 11, 14, 16, 8, 10, 12, 13, 15])
EPOINT_IDS = (29000001, 29000002)


def keep(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = data.encode('utf-8') if isinstance(data, str) else data
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def dump(path, data):
    keep(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def coefficients(workbook):
    import openpyxl
    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    def rows(sheet):
        it = book[sheet].values; head = next(it)
        return [dict(zip(head, r)) for r in it if r[0] is not None]
    try:
        ds = [r for r in rows('静态导数') if r['外形序号'] == 0 and r['Ma'] == 4]
        us = [r for r in rows('舵效差分') if r['外形序号'] == 0 and r['Ma'] == 4]
        ref = [r for r in rows('参考点系数') if r['外形序号'] == 0 and r['Ma'] == 4]
        if len(ds) != 9 or len(us) != 9 or len(ref) != 1:
            raise ValueError('Nonunique shape0/Ma4 workbook inputs.')
        c0 = np.zeros(6); angles = np.zeros((6, 2)); controls = np.zeros((6, 2))
        for i, name in enumerate(('CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn')):
            d, = [r for r in ds if r['系数'] == name]
            u, = [r for r in us if r['系数'] == name]
            j = 0 if i in (0, 2, 4) else 1
            c0[i] = d['C0'] if j == 0 else 0.
            angles[i, j] = d['dC_dalpha (1/rad)' if j == 0 else 'dC_dbeta_right (1/rad)']
            controls[i, j] = u['dC_dde (1/rad)' if j == 0 else 'dC_dda_plus (1/rad)']
        c0 -= angles[:, 0]*ref[0]['alpha0 (rad)']
        return dict(C0=c0, angle_gain=angles, control_gain=controls,
                    alpha_bounds_deg=[ds[0]['alpha_low (deg)'], ds[0]['alpha_high (deg)']])
    finally:
        book.close()


def rigid_trim(pressure, mass, cg, aero):
    arm = T_BODY @ -np.asarray(cg); weight = mass*9.80665
    def residual(y):
        a, b, roll, de, da, thrust = y
        v = np.array([np.cos(a)*np.cos(b), np.sin(b), np.sin(a)*np.cos(b)])
        pitch = np.arctan2(np.sin(roll)*v[1]+np.cos(roll)*v[2], v[0])
        c = aero['C0']+aero['angle_gain']@np.array([a, b])+aero['control_gain']@np.array([de, da])
        force = pressure*81.6003*c[:3]
        moment = pressure*81.6003*np.array([15., 8.3382, 15.])*c[3:]+np.cross(arm, force)
        gravity = weight*np.array([-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)])
        return np.r_[(force+gravity+np.array([thrust*weight, 0., 0.]))/weight,
                     moment/(weight*np.array([15., 8.3382, 15.]))]
    result = solve_root(residual, [np.deg2rad(8.), 0., 0., np.deg2rad(15.), 0., .5], tol=1e-11)
    error = float(np.max(np.abs(residual(result.x))))
    if not np.isfinite(result.x).all() or error > 1e-9:
        raise ValueError('Rigid trim did not converge: '+str(error))
    a, b, roll, de, da, thrust = result.x
    return dict(alpha_rad=a, beta_rad=b, roll_rad=roll, elevator_rad=de, aileron_rad=da,
                thrust_n=thrust*weight, scaled_residual=error,
                alpha_within_samples=bool(np.deg2rad(aero['alpha_bounds_deg'][0]) <= a <= np.deg2rad(aero['alpha_bounds_deg'][1])),
                elevator_within_samples=bool(abs(de) <= np.deg2rad(15.)),
                actuator_position_feasible=bool(abs(de) <= np.deg2rad(20.) and abs(da) <= np.deg2rad(20.)))


def select_point(options, mass, cg, aero):
    target = np.deg2rad(options['rigid_trim_elevator_target_deg'])
    q = brentq(lambda q: rigid_trim(q, mass, cg, aero)['elevator_rad']-target, 13123.768934, 150000., xtol=1e-7)
    trim = rigid_trim(q, mass, cg, aero)
    if not (trim['alpha_within_samples'] and trim['elevator_within_samples'] and trim['actuator_position_feasible']):
        raise ValueError('Selected rigid point is outside sampled aerodynamic/control bounds.')
    return pressure_state(4., q), trim


def bulk_structure(source):
    text = Path(source).read_text(encoding='ascii')
    bulk = re.split(r'(?m)^BEGIN BULK\s*$', text, maxsplit=1)[1]
    lines = []; skip = False
    for line in bulk.splitlines():
        name = line[:8].strip().rstrip('*')
        if name and not name.startswith(('$', '+', '*')):
            width = 16 if line[:8].strip().endswith('*') else 8
            parameter = line[8:8+width].strip().upper() if name == 'PARAM' else ''
            skip = name in {'EIGRL', 'EIGR', 'ENDDATA'} or (name == 'PARAM' and parameter in {'POST', 'GRDPNT', 'LMODES', 'VREF'})
        if not skip:
            lines.append(line)
    return '\n'.join(lines).strip()+'\n'


def control_downwash(caero, aero, cref):
    geometry = box_geometry(aero); ids = sorted(geometry); index = {b: i for i, b in enumerate(ids)}
    d1 = np.zeros((len(ids), 2)); d2 = np.zeros_like(d1); definitions = []
    for label, components, signs in [('ELEV', ['elev'], [1.]), ('AIL', ['l_aileron', 'r_aileron'], [1., -1.])]:
        col = 0 if label == 'ELEV' else 1
        for component, sign in zip(components, signs):
            patches = [p for p in caero.patches if p.component_name == component]
            endpoints = np.array([x for p in patches for x in (p.p1, p.p4)])
            first, last = endpoints[np.argmin(endpoints[:, 1])], endpoints[np.argmax(endpoints[:, 1])]
            axis = last-first; axis /= np.linalg.norm(axis)
            selected = [bid for p in patches for bid in p.box_ids]
            for bid in selected:
                g = geometry[bid]; normal = -g['normal']; corners = g['corners']
                le = (corners[0]+corners[1])/2; te = (corners[2]+corners[3])/2
                cp = le+.95*(te-le)  # ZONA51 collocation point, not subsonic DLM 75%.
                displacement = np.cross(axis, cp-first)
                j = index[bid]
                d1[j, col] = -sign*normal@np.cross(axis, [1., 0., 0.])
                d2[j, col] = -sign*normal@displacement/(.5*cref)
            definitions.append(dict(label=label, component=component, sign=sign, axis_basic=axis.tolist(),
                                    origin_basic_m=first.tolist(), box_count=len(selected)))
    if any(np.linalg.norm(d1[:, j]) == 0 or np.linalg.norm(d2[:, j]) == 0 for j in range(2)):
        raise ValueError('Missing control downwash.')
    return d1, d2, ids, definitions


def write_native(directory, options, point, downwash=None):
    directory.mkdir(parents=True, exist_ok=True)
    n = options['native_modes']; ks = options['k_values']; bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=n, norm='MASS', shfscl=8.)
    for key, value in [('POST', -1), ('GRDPNT', 0), ('LMODES', n), ('VREF', 1.)]:
        bulk.add_param(key, [value])
    bulk.add_aero(point['velocity_m_s'], 8.3382, point['density_kg_m3'], acsid=0, sym_xz=0, sym_xy=0)
    for start in range(0, len(ks), 8):
        bulk.add_mkaero1([4.], ks[start:start+8])
    bulk.add_flfact(23001, [1.]); bulk.add_flfact(23002, [4.]); bulk.add_flfact(23003, [-point['velocity_m_s']])
    flutter = bulk.add_flutter(25001, 'PK', 23001, 23002, 23003, nvalue=n, epsilon=1e-5)
    flutter.imethod = 'TCUB'
    write_bulk_include(bulk, directory/'flutter_parameters.bdf', size=16, is_double=True)
    assignments = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=FORMATTED",
                   "ASSIGN OUTPUT4='native_pk_vectors.op4',UNIT=91,FORM=FORMATTED"]
    assignments += [f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED" for i in range(1, len(ks)+1)]
    scale = cache_key_scale(ks)
    dmap = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'", f'IKBAR=NINT({scale:.1E}*KBAR) $',
            "ALTER 'SDR1.*QHH'", 'TYPE PARM,,I,N,ASEUNIT $', 'ASEUNIT=100+CNTR $',
            ('OUTPUT4 QHH,QKH,,,//0/ASEUNIT/0//17 $' if downwash is not None else 'OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $'),
            "MESSAGE //'LOCKED GAF'/CNTR/MACHNO/KBAR $",
            "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $", "ALTER 'sys108 = getsys'",
            'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $']
    extras = []
    if downwash is not None:
        control = new_bulk_model(); control.add_epoint(list(EPOINT_IDS))
        for name, matrix in zip(('D1JE', 'D2JE'), downwash):
            rows, cols = matrix.shape
            control.add_dmi(name, 2, 2, 2, rows, cols, [j+1 for j in range(cols) for _ in range(rows)],
                            list(range(1, rows+1))*cols, matrix.T.ravel().tolist())
        write_bulk_include(control, directory/'control_downwash.bdf', size=16, is_double=True)
        extras = ["INCLUDE 'control_downwash.bdf'"]
        dmap += ['OUTPUT4 GDKI,GPIK,D1JE,D2JE,//0/90/0//17 $',
                 "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $", 'OUTPUT4 EPHI,,,,//0/90/0//17 $',
                 "MESSAGE //'LOCKED TWO CONTROL EXPORT COMPLETE - NO ROOT SCAN' $", 'EXIT $']
    else:
        dmap += ["ALTER 'EQUIVX.*KXHH'", 'OUTPUT4 KXHH,,,,//0/91/0//17 $']
    dmap += ['ENDALTER', 'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
             f'IKBAR=NINT({scale:.1E}*KBAR) $', 'ENDALTER', 'DIAG 50']
    text = '\n'.join(assignments+['SOL 145']+dmap+['CEND', 'TITLE = Locked reference0 Ma4 5S5A ASE',
        'ECHO = NONE', 'RESVEC = NO', 'NSM = 19103', 'SUBCASE 1', ' METHOD = 1', ' FMETHOD = 25001',
        ' SVECTOR(PLOT) = ALL', ' DISPLACEMENT(PLOT) = ALL', 'BEGIN BULK',
        "INCLUDE '../structure.bdf'", "INCLUDE '../aero.bdf'", "INCLUDE 'flutter_parameters.bdf'", *extras, 'ENDDATA', ''])
    keep(directory/'main_sol145.bdf', text)


def prepare(config_path):
    os.environ.setdefault('USERNAME', 'PC')
    options = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if options['native_modes'] != 16 or options['mach'] != 4:
        raise ValueError('This entry uses Mach4 and the first16 source modes.')
    if options['structural_damping_ratio'] != 0:
        raise ValueError('The native PK reference uses zero structural damping; a damped native reference is not implemented in this entry.')
    output = (BASE/options['output_dir']).resolve(); source = (BASE/options['source_case']).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('ASE output overlaps its structural source.')
    analysis = output/'results_analysis'; analysis.mkdir(parents=True, exist_ok=True)
    summary = json.loads((source/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    if summary['native_103_status'] != 'NORMAL_END' or summary['modal_basis_selection']['status'] != 'PASS':
        raise ValueError('Source modal basis has not passed.')
    mass = summary['mass_check']['mass_properties']
    basis = loadmat(source/'results_analysis/modal_basis_5S5A.mat', squeeze_me=True)
    if not np.array_equal(basis['native_mode_ids'], MODE_IDS):
        raise ValueError('Modal source/order differs.')
    aero_data = coefficients(BASE.parent/'ModelDesign/Aerodynamic_calculation/MAX37B_AeroCoefficients.xlsx')
    point, trim = select_point(options, mass['mass_kg'], mass['cg_m'], aero_data)
    original_trim = rigid_trim(13123.768934, mass['mass_kg'], mass['cg_m'], aero_data)
    from pyNastran.bdf.bdf import read_bdf
    model = read_bdf(source/'main_sol103.bdf', xref=False, debug=False)
    frame = {n for e in model.elements.values() if e.type == 'CBEAM' and e.pid == 13000005 for n in e.node_ids}
    imu = min(frame, key=lambda n: (abs(model.nodes[n].xyz[1]) > 1e-6,
                                  np.linalg.norm(model.nodes[n].xyz-np.asarray(mass['cg_m']))))
    sensor_index = list(basis['node_gridtype'][:, 0]).index(imu)
    imu_phi = T_BODY@basis['phi'][sensor_index, :3, :]
    imu_psi = T_BODY@basis['phi'][sensor_index, 3:, :]
    inertia_body = T_BODY@np.array(mass['inertia_cg_kg_m2'])@T_BODY
    bundle = dict(massKg=mass['mass_kg'], cgBasicM=np.array(mass['cg_m']), inertiaBasicKgM2=np.array(mass['inertia_cg_kg_m2']),
                  inertiaBodyKgM2=inertia_body, basicToBody=T_BODY, Sref=81.6003, Cref=8.3382, Bref=15.,
                  rho=point['density_kg_m3'], soundSpeed=point['speed_of_sound_m_s'], speed=point['velocity_m_s'],
                  altitudeM=point['altitude_m'], qbar=point['dynamic_pressure_pa'], native_mode_ids=MODE_IDS,
                  frequencyHz=basis['frequency_hz'], M_modal=basis['M_modal'], K_modal=basis['K_modal'],
                  imuGrid=imu, imuBasicM=model.nodes[imu].xyz, imuPhiBody=imu_phi, imuPsiBody=imu_psi,
                  imuArmBody=T_BODY@(model.nodes[imu].xyz-np.array(mass['cg_m'])),
                  C0=aero_data['C0'], angleGain=aero_data['angle_gain'], controlGain=aero_data['control_gain'])
    savemat(analysis/'aircraft_inputs.mat', bundle, do_compression=True)
    keep(output/'structure.bdf', bulk_structure(source/'main_sol103.bdf'))
    cfg = ProjectConfig.from_json(BASE/options['geometry_config'])
    cfg.fuselage_aerodynamics_enabled = False; cfg.caero2_enabled = False
    cfg.caero_mesh_convergence_enabled = False
    cfg.aeros_cref = 8.3382; cfg.aeros_bref = 15.; cfg.aeros_sref = 81.6003
    cfg.aesurf_variables = []
    mesh = prepare_surface_mesh(read_surface_mesh(cfg.input_mesh_path, cfg.input_format), cfg, mesh_role='structural')
    for node in mesh.nodes:
        if node.structural_nid not in model.nodes or not np.allclose(node.xyz, model.nodes[node.structural_nid].xyz, rtol=0, atol=1e-7):
            raise ValueError('Raw shape0 skin/structural GRID mismatch.')
    caero = build_caero_model(mesh, cfg, SimpleNamespace(center_of_gravity_xyz=tuple(mass['cg_m'])))
    factor = options['aero_subdivision']
    next_box = cfg.caero_id_offset
    for patch in caero.patches:
        def subdivide(values):
            return [a+(b-a)*j/factor for a, b in zip(values[:-1], values[1:]) for j in range(factor)]+[1.]
        patch.span_fractions = subdivide(patch.span_fractions or np.linspace(0., 1., patch.nspan+1).tolist())
        patch.chord_fractions = subdivide(patch.chord_fractions or np.linspace(0., 1., patch.nchord+1).tolist())
        patch.nspan, patch.nchord = len(patch.span_fractions)-1, len(patch.chord_fractions)-1
        patch.eid = next_box
        patch.box_ids = list(range(next_box, next_box+patch.nspan*patch.nchord))
        next_box += len(patch.box_ids)
    write_caero_aerodynamic_model(caero, mesh, cfg, output/'aero.bdf', include_component_monitors=False)
    native_aero = read_bdf(output/'aero.bdf', punch=True, xref=False, debug=False)
    d1, d2, box_ids, definitions = control_downwash(caero, native_aero, 8.3382)
    np.savez_compressed(analysis/'control_geometry.npz', D1JE=d1, D2JE=d2, box_ids=box_ids)
    for name, ctrl in [('pk_reference', None), ('control_export', (d1, d2))]:
        write_native(output/name, options, point, ctrl)
    state = dict(status='PREPARED_NOT_RUN', source_case=str(source), output_dir=str(output), mass_properties=mass,
                 point=point, rigid_trim=trim, original_30km_rigid_trim=original_trim,
                 imu=dict(grid=imu, xyz_basic_m=model.nodes[imu].xyz.tolist(), provisional=True),
                 mode_ids=MODE_IDS.tolist(), aerodynamic_boxes=len(box_ids), caero_patches=len(caero.patches),
                 control_definitions=definitions, control_sign_status='GEOMETRIC_PENDING_NATIVE_AND_SOURCE_CHECK',
                 structural_damping_ratio=options['structural_damping_ratio'], numerical_status='INPUTS_PREPARED',
                 cases={}, solver_calls=0, ase_validated=False, closed_loop_status='NOT_RUN')
    previous = analysis/'analysis_summary.json'
    if previous.is_file():
        old = json.loads(previous.read_text(encoding='utf-8'))
        state['solver_calls'] = old.get('solver_calls', 0)
        state['native_attempts'] = old.get('native_attempts', [])
    dump(previous, state)
    keep(output/'任务说明.txt', '最终采用任务：最新0号锁定结构Ma4/5S+5A ASE；当前状态PREPARED_NOT_RUN。\n'
         +'结构来源：'+str(source)+'；只读继承材料、连接、NSM19103和截面内禀惯量。\n'
         +'入口：python -B -m Nastran.locked_reference_ase --config project_config_locked_reference_ase.json；--run才提交SOL145。\n'
         +'闭环候选工况：Ma4标准大气，按刚性平飞升降舵10deg选取；详见results_analysis/analysis_summary.json。30km外推诊断解不采用。\n'
         +'structure.bdf为本任务唯一结构bulk；aero.bdf为0号实际网格的CAERO/SPLINE；pk_reference为独立PK根与GAF；control_export为双控制列导出，不完成根扫描；results_analysis为质量包、矩阵、表图与报告。\n'
         +'网格/模态数/容差复核本次未参与。原结构、旧ASE和历史目录保持。\n')
    keep(analysis/'文件说明.txt', 'aircraft_inputs.mat：统一的SI质量/质心/惯量、环境、刚性静气动、10阶模态及暂定IMU映射。\n'
         +'control_geometry.npz：单位rad的两列D1JE/D2JE与气动box编号。\nanalysis_summary.json：实际准备/求解/验证状态，工况和来源。\n')
    state['aerodynamic_scope'] = dict(static_source_mach=4., static_source_altitude_m=30000.,
        static_coefficients_frozen_with_altitude=True, elastic_and_unsteady_source='ZONA51_LIFTING_SURFACES',
        fuselage_elastic_unsteady_aerodynamics=False, physical_control_mass_coupling=False)
    publish(output, state)
    return options, cfg, output, state


def publish(output, state):
    dump(output/'results_analysis/analysis_summary.json', state)
    point=state['point']
    text=('最终采用父级任务：最新0号锁定结构Ma4/5S+5A ASE。\n'
          +'本次状态：'+state['status']+'；ASE数值实现验证='+str(state['ase_validated'])+'；工程／飞行适用性未确立。\n'
          +'工况：Ma=4；几何高度='+str(point['altitude_m'])+'m；位势高度='+str(point['geopotential_altitude_m'])+'m；q='+str(point['dynamic_pressure_pa'])+'Pa；V='+str(point['velocity_m_s'])+'m/s。\n'
          +'网格：7296个CAERO1/ZONA51 box、九个物理升力面部件；结构16阶、PK TCUB/EPS=1e-5。\n'
          +'报告：results_analysis/ase_baseline_report.md；数据：results_analysis；当前精确状态及失败原因见analysis_summary.json。\n'
          +'来源：'+state['source_case']+'，只读继承材料、连接、NSM19103、内禀惯量及COUPMASS=1；既有SOL103只读复用。\n'
          +'入口：python -B -m Nastran.locked_reference_ase --config project_config_locked_reference_ase.json；--run才提交；--postprocess-only不补算。\n'
          +'structure.bdf为本任务唯一真实结构bulk；aero.bdf为当前外形CAERO/SPLINE；pk_reference提供原36点GAF，其全近零表PK根不作为最终参考；control_export为同36点双控制导出；gaf_refinement补19点；gaf_final_blind为最终6点独立盲检。\n'
          +'pk_gaf_replay仅将已核验MHH/KHH/GAF回灌原生PK，采用k>=0.001并排除当前独立盲检点；其最小载体网格不作为真实结构或质量来源。results_analysis为结果矩阵、表图和报告。\n'
          +'本次子任务状态：'+json.dumps(state.get('cases',{}),ensure_ascii=False)+'。\n'
          +'刚性CBAERO系数冻结于原Ma4/30km样本；高度变化只调度环境及动压，未验证Reynolds数变化效应。\n'
          +'旧静弹/颤振/ASE及其他构型本次未参与；网格、模态数和容差复核未运行。\n')
    keep(output/'任务说明.txt', text)


def run(config_path, *, run_requested=False, postprocess_only=False):
    raw = json.loads(Path(config_path).read_text(encoding='utf-8'))
    task_dir = BASE/raw['output_dir']
    managed = [task_dir/'aero.bdf']+[task_dir/case/name for case in ('pk_reference', 'control_export') for name in ('flutter_parameters.bdf', 'control_downwash.bdf')]
    with preserve_identical_inputs(managed):
        options, cfg, output, state = prepare(config_path)
    if not (run_requested or postprocess_only):
        return state
    os.environ.setdefault('COMSPEC', 'C:/Windows/System32/cmd.exe')
    os.environ.setdefault('USERNAME', 'PC')
    for name in ('pk_reference', 'control_export'):
        directory = output/name; deps = [directory/'main_sol145.bdf', directory/'flutter_parameters.bdf', output/'structure.bdf', output/'aero.bdf']
        if name == 'control_export': deps.append(directory/'control_downwash.bdf')
        latest = max(p.stat().st_mtime_ns for p in deps)
        fresh = all((directory/('main_sol145'+ext)).is_file() and (directory/('main_sol145'+ext)).stat().st_mtime_ns >= latest
                    for ext in ('.f06', '.op2', '.f04', '.log'))
        if not fresh:
            if not run_requested:
                raise ValueError('Missing or stale native output: '+name)
            scratch = Path('D:/SCRATCH/MA37_locked_reference_ASE')/name
            scratch.mkdir(parents=True, exist_ok=True)
            actual = copy.copy(cfg)
            actual.nastran_command_args = ['memory=16gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
                                          'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+scratch.as_posix()]
            state['status'] = 'RUNNING_NATIVE'; state['cases'][name] = dict(status='RUNNING')
            state['solver_calls'] += 1
            publish(output, state)
            print('LOCKED_ASE_NATIVE '+name, flush=True)
            result = run_nastran(directory, actual, bdf_filename='main_sol145.bdf')
            if result.returncode or result.timed_out or result.has_fatal:
                state['status'] = 'NATIVE_FAILED'; state['cases'][name] = dict(status='FAILED', reason='Nastran execution failed')
                publish(output, state)
                raise ValueError('Native execution failed: '+name)
        text = (directory/'main_sol145.f06').read_text(errors='replace')
        log = (directory/'main_sol145.log').read_text(errors='replace')
        if 'END OF JOB' not in text or 'FATAL MESSAGE' in text or not re.search(r'Analysis complete\s+0', log) or 'ZONA51' not in log:
            raise ValueError('Native completion/ZONA51 check failed: '+name)
        props = native_mass_properties_f06(directory/'main_sol145.f06')
        for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
            if not np.allclose(props[key], state['mass_properties'][key], rtol=3e-6, atol=3e-6):
                raise ValueError('Native/source mass mismatch: '+key)
        state['cases'][name] = dict(status='NORMAL_END_PENDING_MATRIX_CHECKS', reused_native=fresh)
        publish(output, state)
    state['status'] = 'NATIVE_COMPLETE_ANALYSIS_PENDING'
    publish(output, state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(BASE/'project_config_locked_reference_ase.json'))
    group = parser.add_mutually_exclusive_group(); group.add_argument('--run', action='store_true'); group.add_argument('--postprocess-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.config, run_requested=args.run, postprocess_only=args.postprocess_only), ensure_ascii=False, indent=2))
