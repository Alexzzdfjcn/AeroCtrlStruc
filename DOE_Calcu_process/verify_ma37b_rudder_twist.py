"""MA37B 12 区结构与 Sculptor 材料映射离线核验；参数详见同名 README。"""

import argparse
import copy
import csv
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from config import ProjectConfig
from mesh.mesh_preprocess import prepare_surface_mesh
from project_io.surface_reader import read_surface_mesh
from project_io.cbaero_fem_reader import read_native_msh
from pyNastran.bdf.bdf import read_bdf
from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model, write_caero_diagnostics
from Nastran.generated_structure_validation import check_model
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.internal_structure import augment_with_internal_structure
from Nastran.locked_morph_containment import ClosedSurfaceMargin, skin_elements
from Nastran.reference_material_mass import assign_reference_mass, reference_element_masses, mass_moments
from Nastran.sculptor_material_map import SculptorMaterialMap, transform_structure
from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
from DOE_Calcu_process.ma37b_morph_mass_io import write_conserved_input
from DOE_Calcu_process.run_ma37b_morph_9pt_screening import CombinedMap, FromFrozenMap

DEFAULT_SCULPTOR = Path('E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/sculptor/MA37B_Base_New_RudderTwist')
NAMES = ('elev', 'fuselage', 'l_aileron', 'l_m_wing', 'l_tail', 'l_wing',
         'r_aileron', 'r_m_wing', 'r_tail', 'r_wing', 'l_rudder', 'r_rudder')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validate_schema(config):
    for pid, name in enumerate(NAMES, 1):
        region = f'region_{pid+3}'
        if (config.component_pid_map.get(region) != pid or config.component_cmpid_map.get(region) != pid
                or config.component_name_map.get(region) != name):
            raise ValueError('12 区身份不一致：'+region)
    if set(config.component_pid_map) != {f'region_{i}' for i in range(4, 16)}:
        raise ValueError('必须完整且仅包含 region_4..region_15')
    for name, parent in [('l_rudder', 'l_tail'), ('r_rudder', 'r_tail')]:
        region = 'region_14' if name.startswith('l_') else 'region_15'
        if (config.component_thickness_map[region] != .004
                or config.beam_component_role_map.get(name) != 'control_surface'
                or config.beam_component_parent_map.get(name) != parent):
            raise ValueError('方向舵厚度、角色或父部件不一致：'+name)
    if set(config.caero_surface_components) != set(NAMES)-{'fuselage'}:
        raise ValueError('CAERO 必须包含 11 个升力面部件')


def configure_sol103(model, method_id=1):
    """Fix this verification deck's free-free extraction, retaining reference NSM selection."""
    model.sol = 103
    model.punch = False
    model.card_count['ENDDATA'] = 1
    if method_id in model.methods:
        model.methods[method_id].v1 = -1.0
        model.methods[method_id].nd = 50
    else:
        model.add_eigrl(method_id, v1=-1.0, nd=50, norm='MASS')
    for key, value in (('POST', -1), ('GRDPNT', 0)):
        if key in model.params:
            model.params[key].values = [value]
        else:
            model.add_param(key, [value])
    subcase = model.case_control_deck.subcases[1]
    subcase.add('METHOD', method_id, [], 'STRESS-type')
    subcase.add('DISPLACEMENT', 'ALL', ['PLOT'], 'STRESS-type')
    if model.spcs or model.suport or any('SPC' in s.params for s in model.case_control_deck.subcases.values()):
        raise ValueError('SOL103 核验要求自由边界，不接受 SPC/SUPORT')


def validate_portable_deck(path):
    text = path.read_text(encoding='utf-8')
    for filename in re.findall(r"(?im)^\s*INCLUDE\s+['\"]([^'\"]+)['\"]", text):
        if ':' in filename or '\\' in filename or '/' in filename or not (path.parent/filename).is_file():
            raise ValueError('INCLUDE 必须是存在的同目录裸文件名：'+filename)
    if re.search(r'(?im)^[^$\n]*[A-Z]:[\\/]', text):
        raise ValueError('输入包含 Windows 绝对路径')
    return read_bdf(str(path), xref=True, validate=True, debug=False)


def prepare_sol144(model, mesh, config, folder, cg):
    """Prepare and cross-reference one Ma=4/30 km/10 degree Linux-portable job."""
    from pyNastran.bdf.bdf import BDF
    from Nastran.trim_support import select_trim_references, trim_reference_equations
    from Nastran.pynastran_adapter import write_bulk_include
    from Nastran.caero_model import write_caero_trim
    from Nastran.case_control import write_main_sol144_caero
    from Nastran.sol144_ma4 import FLIGHT
    from Nastran.reference_material_mass import NSM_ID

    folder.mkdir(parents=True, exist_ok=True)
    local = copy.deepcopy(config)
    local.output_dir = str(folder)
    local.aepress_mach = FLIGHT['mach']
    local.rho_inf, local.v_inf = FLIGHT['density_kg_m3'], FLIGHT['velocity_m_s']
    local.q_inf, local.p_inf = FLIGHT['dynamic_pressure_Pa'], FLIGHT['pressure_Pa']
    local.reference_point = tuple(cg)
    local.aeros_reference_origin = 'structural_cg'
    local.trim_case_type, local.trim_angle_of_attack_deg = 'fixed_alpha_pitch_trim', 10.0
    local.trim_aeqr = 1.0
    local.param_post = -1
    local.sol144_aesmeth, local.sol144_aestol, local.sol144_aesmaxit = 'ITER', 1e-8, 100
    local.sol144_iter_parameter_override = True
    local.active_mass_case = ''
    source = copy.deepcopy(model)
    source.uncross_reference()
    mesh = copy.deepcopy(mesh)
    for node in mesh.nodes:
        node.xyz = tuple(source.nodes[node.structural_nid].xyz)
    if source.mpcs:
        raise ValueError('结构已有内部 MPC，不能在纯结构导出时丢弃')
    structure = BDF(debug=False)
    structure.punch = True
    for field in ('nodes', 'elements', 'properties', 'materials', 'rigid_elements', 'masses', 'nsms', 'nsmadds'):
        setattr(structure, field, getattr(source, field))
    if 'COUPMASS' in source.params:
        structure.params['COUPMASS'] = source.params['COUPMASS']
    structure.write_bdf(str(folder/'structure.bdf'), size=16, is_double=False, enddata=False)
    proxy = SimpleNamespace(center_of_gravity_xyz=tuple(cg),
        modal_rbe3_connections=[SimpleNamespace(refgrid=r.refgrid) for r in source.rigid_elements.values()],
        modal_rbe2_connections=[])
    a, b, c, condition = select_trim_references(mesh, proxy)
    if not np.isfinite(condition):
        raise ValueError('配平参考条件数非有限')
    relations = trim_reference_equations(mesh, (a, b, c), cg)
    constraints = BDF(debug=False)
    constraints.punch = True
    constraints.add_suport([a, b], ['3', '3'])
    constraints.add_param('SUPDOF', [35])
    constraints.add_param('GRDPNT', [0])
    for (nid, component), coefficients in zip(((a,'1'), (a,'2'), (b,'2'), (c,'3')), relations):
        if np.max(abs(coefficients)) < 1e-12:
            constraints.add_spc1(local.spc_id, component, [nid])
        else:
            constraints.add_mpc(local.spc_id, [nid, a, b], [component, '3', '3'],
                                [1., -float(coefficients[0]), -float(coefficients[1])])
    write_bulk_include(constraints, folder/'structure_constraints_trim.bdf', size=16)
    caero = build_caero_model(mesh, local, proxy)
    components = {p.component_name for p in caero.patches}
    if components != set(NAMES)-{'fuselage'}:
        raise ValueError('SOL144 缺少升力面部件')
    write_caero_aerodynamic_model(caero, mesh, local, folder/'aero_model.bdf')
    fixed = [dict(label='ANGLEA', value=float(np.deg2rad(10.)))]
    fixed.extend(dict(label=name, value=0.) for name in ('PITCH', 'URDD5', 'LRUDDER', 'RRUDDER'))
    write_caero_trim(caero, local, folder/'aero_trim.bdf', trim_variables=fixed, aeqr=1.)
    local.extra_case_control_lines_sol144 = list(local.extra_case_control_lines_sol144)
    if source.nsms:
        if set(source.nsms) != {NSM_ID}:
            raise ValueError('映射结构必须使用既有参考质量集')
        local.extra_case_control_lines_sol144.append(f'NSM = {NSM_ID}')
    main = write_main_sol144_caero(local, folder/'main_sol144.bdf', 'structure.bdf', None,
                                   'structure_constraints_trim.bdf', 'aero_model.bdf', 'aero_trim.bdf')
    checked = validate_portable_deck(main)
    trim = checked.trims[local.trim_id]
    labels = {v.label for v in checked.aestats.values()} | {v.label for v in checked.aesurf.values()}
    free = labels - set(trim.labels)
    if free != {'ELEV', 'URDD3'} or len(trim.labels) != len(labels)-2:
        raise ValueError('TRIM 未准确保留 ELEV/URDD3 两个自由变量')
    state = dict(status='PREPARED_NOT_RUN', cross_reference='PASS', lifting_component_count=len(components),
        rigid_reference_rank=6, reference_condition_number=condition, reference_grids=[a,b,c],
        released_rigid_dofs='35', fixed_trim_variables=dict(zip(trim.labels, map(float, trim.uxs))),
        free_trim_variables=sorted(free), flight=dict(FLIGHT, altitude_label_m=30000.),
        mpc_equations=len(constraints.mpcs.get(local.spc_id, [])), solver_calls=0)
    results = folder/'results_analysis'
    results.mkdir(exist_ok=True)
    write_json(results/'analysis_summary.json', state)
    (results/'文件说明.txt').write_text('analysis_summary.json：Ma4/30km/攻角10度输入准备、配平自由度、参考秩及交叉引用检查。\n算例根目录 main_sol144.bdf 引用同目录四个输入文件；structure.bdf保留材料、连接及参考质量。\n', encoding='utf-8')
    return state


def build_baseline(config, folder):
    """与 ma37b_structure_mass.build_mass 相同的生成路径，仅写 SOL103 输入。"""
    from Nastran.structural_model import write_structural_model_modal
    from Nastran.spline_writer import write_surface_beam_modal_coupling
    from Nastran.case_control import write_main_sol103

    folder.mkdir(parents=True, exist_ok=True)
    config = copy.deepcopy(config)
    config.output_dir = str(folder)
    config.active_mass_case = ''
    config.sol101_enabled = config.sol144_enabled = config.sol145_enabled = False
    config.sol103_enabled = config.shell_wingbox_generation_enabled = True
    config.sol103_boundary_mode = 'free_free'
    mesh = prepare_surface_mesh(read_surface_mesh(config.input_mesh, 'cbaero_msh'), config, mesh_role='structural')
    if {c.component_name for c in mesh.components} != set(NAMES):
        raise ValueError('输入网格未覆盖完整 12 区')
    internal = augment_with_internal_structure(mesh, None, config)
    roles = {}
    for e in internal.beam_elements+internal.internal_shell_elements:
        roles.setdefault(e.pid, set()).add(e.component_name)
    roles = {pid: '; '.join(sorted(values)) for pid, values in roles.items()}
    material = write_structural_model_modal(mesh, config, folder/'material.bdf', internal)
    connections = write_surface_beam_modal_coupling(config, folder/'connections.bdf', internal)
    path = write_main_sol103(config, folder/'main_sol103.bdf', material.name, connections.name, '')
    model = read_bdf(str(path), xref=False, validate=True, debug=False)
    configure_sol103(model, config.eigrl_id)
    model.write_bdf(str(path), size=16, is_double=False, enddata=True)
    if re.search(r'(?im)^\s*INCLUDE\b', path.read_text(encoding='utf-8')):
        raise ValueError('合并后的 SOL103 输入仍含 INCLUDE')
    model = validate_portable_deck(path)
    material.unlink()
    connections.unlink()
    checks = check_model(model, roles)
    checks['rbe3_patch_rank'] = check_rbe3_ranks(model)
    return model, mesh, internal, roles, checks


def check_rbe3_ranks(model):
    worst = 1.
    for r in model.rigid_elements.values():
        ids = [n for group in r.Gijs for n in group]
        if any(str(c) != '123' for c in r.comps):
            raise ValueError('本入口要求 RBE3 支撑分量为 123')
        matrix, _ = rigid_patch_matrix([model.nodes[n].xyz for n in ids], model.nodes[r.refgrid].xyz)
        if not any(c in str(r.refc) for c in '456'):
            matrix = matrix[:, :3]
        singular = np.linalg.svd(matrix, compute_uv=False)
        ratio = float(singular[-1]/singular[0])
        if len(singular) < matrix.shape[1] or ratio <= 1e-9:
            raise ValueError(f'RBE3 {r.eid} 支撑秩不足')
        worst = min(worst, ratio)
    return dict(status='PASS', count=len(model.rigid_elements), minimum_singular_ratio=worst)


def containment(model, config, roles, owners, baseline=None):
    """全部内部单元采样；继承机身与翼/尾/舵分报，并比较机身逐样本增量。"""
    surface = ClosedSurfaceMargin(model, config)
    skin_ids = {e.eid for e in skin_elements(model, config)}
    rows, margins = [], {}
    for e in model.elements.values():
        if e.eid in skin_ids:
            continue
        points = np.asarray([model.nodes[n].xyz for n in e.node_ids])
        if e.type in ('CTRIA3', 'CQUAD4'):
            samples = np.vstack((points, (points+np.roll(points, -1, axis=0))/2, points.mean(axis=0)))
        else:
            samples = np.asarray([points[0]+t*(points[1]-points[0]) for t in np.linspace(0., 1., 5)])
        values = np.asarray([surface.margin(p) for p in samples])
        if not np.isfinite(values).all():
            raise ValueError('包容距离非有限')
        margins[e.eid] = values
        role = roles.get(e.pid, '')
        components = owners.get(e.eid, ())
        group = 'inherited_fuselage' if 'internal_fuselage' in role else 'wing_tail_rudder'
        failed = values < -config.internal_structure_containment_tolerance
        worsened = ((values < baseline[e.eid]-1e-9) & failed) if baseline is not None else np.zeros(len(values), bool)
        rows.append(dict(element_id=e.eid, pid=e.pid, role=role, components=' '.join(components),
                         group=group, samples=len(values), failed_samples=int(failed.sum()),
                         minimum_margin_m=float(values.min()), worsened_failed_samples=int(worsened.sum())))
    if not rows:
        raise ValueError('没有内部结构包容样本')
    moving = sum(r['failed_samples'] for r in rows if r['group'] == 'wing_tail_rudder')
    body = sum(r['failed_samples'] for r in rows if r['group'] == 'inherited_fuselage')
    worsening = sum(r['worsened_failed_samples'] for r in rows if r['group'] == 'inherited_fuselage')
    return dict(status='FAIL' if moving or worsening else 'PASS', closed_manifold=True,
                wing_tail_rudder_failed_samples=moving, inherited_fuselage_failed_samples=body,
                inherited_fuselage_worsened_samples=worsening, full_containment_status='FAIL' if moving or body else 'PASS',
                tolerance_m=config.internal_structure_containment_tolerance), rows, margins


def verify_caero(mesh, config, cg, folder):
    caero = build_caero_model(mesh, config, SimpleNamespace(center_of_gravity_xyz=tuple(cg)))
    components = {p.component_name for p in caero.patches}
    if components != set(NAMES)-{'fuselage'}:
        raise ValueError('CAERO 升力面部件覆盖不完整')
    for name in ('l_rudder', 'r_rudder'):
        controls = [c for c in caero.controls if name in (c.left_component, c.right_component)]
        if not controls:
            raise ValueError('方向舵缺少 AESURF/CORD2R：'+name)
    path = write_caero_aerodynamic_model(caero, mesh, config, folder/'aero_model.bdf')
    cards = read_bdf(str(path), punch=True, xref=False, validate=True, debug=False)
    if len(cards.splines) != len(caero.patches) or any(s.type != 'SPLINE1' for s in cards.splines.values()):
        raise ValueError('CAERO/SPLINE1 写卡不完整')
    for coord in cards.coords.values():
        if coord.cid:
            coord.setup()
            if not np.allclose(coord.beta()@coord.beta().T, np.eye(3), atol=1e-12):
                raise ValueError('铰轴 CORD2R 非正交')
    write_caero_diagnostics(caero, folder/'results_analysis')
    return dict(status='PASS', lifting_components=sorted(components), lifting_component_count=len(components),
                caero1_count=len(caero.patches), spline1_count=len(cards.splines),
                hinge_coordinate_ids=[c.left_cid for c in caero.controls],
                maximum_boundary_fit_error_ratio=max(p.boundary_fit_error_ratio for p in caero.patches))


def load_field(volume, definition):
    operations = re.findall(r'deform_by_group\s+(\S+)\s+(\S+)', definition.read_text(encoding='utf-8-sig'))
    body_names = ('Lhead', 'Hbody', 'Wbody')
    body_values = dict.fromkeys(body_names, '0')
    body_values.update((k, v) for k, v in operations if k in body_names)
    with TemporaryDirectory() as temporary:
        path = Path(temporary)/'field.def'
        path.write_text('\n'.join(f'deform_by_group {k} {v}' for k, v in body_values.items()), encoding='utf-8')
        body = SculptorBodyMap.from_files(volume, path)
        path.write_text('\n'.join(f'deform_by_group {k} {v}' for k, v in operations if k not in body_names), encoding='utf-8')
        morph = SculptorMaterialMap.from_files(volume, path)
    return CombinedMap(body, morph)


def verify_surface(source, target, field):
    if (source.xyz.shape != target.xyz.shape or not np.array_equal(source.connectivity, target.connectivity)
            or not np.array_equal(source.region_ids, target.region_ids)):
        raise ValueError('变形网格节点、拓扑或区域身份变化')
    mapped, gradient = field.apply(source.xyz, jacobian=True)
    error = float(np.linalg.norm(mapped-target.xyz, axis=1).max())
    frozen = FromFrozenMap(field).apply(field.body.apply(source.xyz))
    inverse_error = float(np.linalg.norm(frozen-mapped, axis=1).max())
    if error > 1e-6 or inverse_error > 1e-9:
        raise ValueError(f'原生表面复现超差：{error:g} m；冻结逆映射差：{inverse_error:g} m')
    return dict(status='PASS', maximum_error_m=error, frozen_inverse_error_m=inverse_error,
                minimum_jacobian_determinant=float(np.linalg.det(gradient).min()))


def resolve_path(path):
    return (PROJECT/path).resolve() if not path.is_absolute() else path.resolve()


def run(args):
    config_path, output = resolve_path(args.config), resolve_path(args.output_dir)
    sculptor = resolve_path(args.sculptor_dir)
    cases_dir = resolve_path(args.cases_dir) if args.cases_dir else None
    config = ProjectConfig.from_json(config_path)
    validate_schema(config)
    config.input_mesh = str(resolve_path(Path(config.input_mesh)))
    sources = [sculptor, Path(config.input_mesh), config_path]+([cases_dir] if cases_dir else [])
    if any(output == p or output in p.parents or p in output.parents for p in sources):
        raise ValueError('输出目录必须独立于输入来源')
    marker = output/'任务说明.txt'
    if output.exists() and any(output.iterdir()) and (not marker.is_file() or not marker.read_text(encoding='utf-8').startswith('MA37B 12区离线核验')):
        raise ValueError('输出目录已有非本脚本管理的文件，请指定独立 --output-dir')
    analysis = output/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    state = dict(status='FAIL', config=str(config_path), input_mesh=config.input_mesh, sculptor_dir=str(sculptor),
                 solver_calls=0, native_status='NOT_RUN', cases=[])
    rows = []
    try:
        folder = output/'baseline_structure'
        model, mesh, internal, roles, checks = build_baseline(config, folder)
        results = folder/'results_analysis'
        results.mkdir(exist_ok=True)
        write_csv(results/'structural_property_roles.csv', [dict(pid=k, role=v) for k, v in sorted(roles.items())])
        baseline, detail, baseline_margins = containment(model, config, roles, internal.internal_element_owner_components)
        write_csv(results/'material_containment.csv', detail)
        state['baseline'] = dict(structure=checks, containment=baseline)
        state['baseline']['caero'] = verify_caero(mesh, config, checks['cg_m'], folder)
        if args.prepare_sol144 and baseline['status'] == 'PASS':
            state['baseline']['sol144'] = prepare_sol144(model, mesh, config, folder/'sol144', checks['cg_m'])
        write_json(results/'analysis_summary.json', state['baseline'])
        (results/'文件说明.txt').write_text('analysis_summary.json：基准结构、11部件CAERO与包容检查。\nstructural_property_roles.csv：内部属性PID及角色。\nmaterial_containment.csv：逐单元采样数量、失败数和最小距离m，分机身与翼尾舵。\n其余 caero_*.csv/json：面片投影拟合、网格质量和SPLINE耦合。\n', encoding='utf-8')
        model.uncross_reference()
        masses = reference_element_masses(model)
        if cases_dir:
            files = sorted(cases_dir.rglob('*.msh'))
            if not files:
                raise ValueError('--cases-dir 中没有 .msh')
            volumes = sorted(sculptor.glob('*.vol'))
            if len(volumes) != 1:
                raise ValueError('--sculptor-dir 必须包含唯一 .vol')
            source = read_native_msh(config.input_mesh)
            used_names = set()
            for msh in files:
                name = msh.relative_to(cases_dir).with_suffix('').as_posix().replace('/', '__')
                if name.casefold() in used_names:
                    raise ValueError('角点相对路径产生重复输出名：'+name)
                used_names.add(name.casefold())
                case = dict(name=name, status='FAIL', mesh=str(msh), definition=str(msh.with_suffix('.def')))
                state['cases'].append(case)
                try:
                    field = load_field(volumes[0], msh.with_suffix('.def'))
                    case['surface'] = verify_surface(source, read_native_msh(msh), field)
                    mapped = copy.deepcopy(model)
                    case['mapping'] = transform_structure(mapped, field)
                    case['structure'] = check_model(mapped, roles)
                    case['structure']['rbe3_patch_rank'] = check_rbe3_ranks(mapped)
                    mapped.uncross_reference()
                    case['containment'], detail, _ = containment(mapped, config, roles, internal.internal_element_owner_components, baseline_margins)
                    target_folder = output/'deformed_cases'/name
                    target_results = target_folder/'results_analysis'
                    target_results.mkdir(parents=True, exist_ok=True)
                    write_csv(target_results/'material_containment.csv', detail)
                    target_mesh = copy.deepcopy(mesh)
                    for node in target_mesh.nodes:
                        node.xyz = tuple(mapped.nodes[node.structural_nid].xyz)
                    case['caero'] = verify_caero(target_mesh, config, mass_moments(mapped, masses)['cg_m'], target_folder)
                    assign_reference_mass(mapped, masses)
                    configure_sol103(mapped, config.eigrl_id)
                    case['mass_conservation'] = write_conserved_input(mapped, target_folder/'main_sol103.bdf', masses)
                    portable = validate_portable_deck(target_folder/'main_sol103.bdf')
                    case['status'] = case['containment']['status']
                    if args.prepare_sol144 and case['status'] == 'PASS':
                        case['sol144'] = prepare_sol144(portable, target_mesh, config, target_folder/'sol144',
                            case['mass_conservation']['mass_properties']['cg_m'])
                except Exception as error:
                    case['error'] = str(error)
                target_results = output/'deformed_cases'/name/'results_analysis'
                target_results.mkdir(parents=True, exist_ok=True)
                write_json(target_results/'analysis_summary.json', case)
                products = [p.name for p in target_results.iterdir() if p.is_file() and p.name != '文件说明.txt']
                (target_results/'文件说明.txt').write_text('本角点状态：'+case['status']+'。\nanalysis_summary.json：本角点的表面复现、雅可比、质量守恒、连接、包容与CAERO检查及失败原因。\n实际文件：'+', '.join(sorted(products))+'。\n包容距离m；CAERO表给出部件、面片、投影拟合与SPLINE耦合；main_sol103.bdf在算例根目录，采用参考单元质量。\n', encoding='utf-8')
                rows.append(dict(case=name, status=case['status'], error=case.get('error', ''),
                                 surface_error_m=case.get('surface', {}).get('maximum_error_m'),
                                 minimum_jacobian=case.get('mapping', {}).get('minimum_jacobian_determinant'),
                                 mass_relative_error=case.get('mass_conservation', {}).get('maximum_element_mass_relative_error')))
        state['deformed_cases_status'] = 'CHECKED' if cases_dir else 'NOT_REQUESTED'
        state['status'] = 'PASS' if baseline['status'] == 'PASS' and all(c['status'] == 'PASS' for c in state['cases']) else 'FAIL'
    except Exception as error:
        state['error'] = str(error)
    finally:
        write_json(analysis/'analysis_summary.json', state)
        base = state.get('baseline', {})
        base_status = 'PASS' if base.get('containment', {}).get('status') == 'PASS' and base.get('caero', {}).get('status') == 'PASS' else 'FAIL'
        write_csv(analysis/'case_summary.csv', [dict(case='baseline_structure', status=base_status)]+rows)
        (analysis/'文件说明.txt').write_text('analysis_summary.json：本轮来源、基准及角点核验状态、容差与简短失败原因。\ncase_summary.csv：基准与各角点状态、表面误差m、最小雅可比和逐单元质量相对误差。\n', encoding='utf-8')
        directories = [p.name for p in output.iterdir() if p.is_dir()]
        case_states = {c['name']: c for c in state['cases']}
        descriptions = []
        for directory in directories:
            if directory == 'results_analysis':
                descriptions.append(directory+'：本轮汇总。')
            elif directory == 'baseline_structure':
                descriptions.append(directory+'：本轮生成基准结构；'+base_status+'；原生结果不复用。')
            elif directory == 'deformed_cases':
                descriptions.append(directory+'：参考基准硬件映射，逐单元质量固定；子算例 main_sol103.bdf、aero_model.bdf 与 results_analysis。')
                for child in sorted((output/directory).iterdir()):
                    if child.is_dir():
                        case = case_states.get(child.name)
                        descriptions.append(directory+'/'+child.name+'：'+(case['status']+'；来源 '+case['mesh']+' / '+case['definition'] if case else '本次未参与。'))
            else:
                descriptions.append(directory+'：本次未参与。')
        marker.write_text('MA37B 12区离线核验\n采用任务：'+str(output)+'\n基准：baseline_structure；输入网格：'+config.input_mesh+
                          '\n状态：'+state['status']+'；原生求解：NOT_RUN；报告：results_analysis/analysis_summary.json'+
                          '\n来源配置：'+str(config_path)+' → baseline_structure（结构参数继承，重新生成输入）。'+
                          '\n来源控制体：'+str(sculptor)+' → deformed_cases（定义材料场）；角点目录：'+str(cases_dir)+
                          '\n顺序：生成基准 → 结构/连接/分组包容/11部件CAERO → 角点表面复现/映射/参考质量/连接/包容/CAERO。'+
                          '\n容差：表面1e-6m、材料反解1e-9m、单元质量相对1e-10、包容'+str(config.internal_structure_containment_tolerance)+'m。'+
                          ('\nsol144：各通过算例的 sol144/ 为Ma4/30km/攻角10度输入；本轮仅准备并交叉引用。' if args.prepare_sol144 else '')+
                          '\n'+ '\n'.join(descriptions)+'\n', encoding='utf-8')
    return state


def extract_native_case(case_dir):
    """Read returned native artifacts only; return data without writing or launching a solver."""
    from pyNastran.op2.op2 import read_op2
    from cpylog import SimpleLogger
    from Nastran.flutter_search import read_modal_eigenvalues_f06
    from Nastran.sol103_shell_wingbox import classify_modes
    from Nastran.structure_native import native_mass_properties_f06
    from Nastran.sol144_results import aerodynamic_coefficients
    from Nastran.trim_diagnostics import FLOAT, monitor_loads

    case_dir = Path(case_dir)
    logger = SimpleLogger(level='error', log_func=lambda *args: None)
    result = dict(case_dir=str(case_dir), solver_calls=0, solutions={})
    for solution, folder in ((103, case_dir), (144, case_dir/'sol144')):
        stem = f'main_sol{solution}'
        files = {suffix: folder/(stem+'.'+suffix) for suffix in ('f06', 'op2', 'f04', 'log')}
        missing = [key for key, path in files.items() if not path.is_file() or not path.stat().st_size]
        state = dict(status='NOT_RUN' if len(missing) == 4 else 'INCOMPLETE', missing_outputs=missing)
        result['solutions'][str(solution)] = state
        if missing:
            continue
        try:
            texts = {key: path.read_text(encoding='utf-8', errors='replace')
                     for key, path in files.items() if key != 'op2'}
            has_fatal = (
                'FATAL' in texts['f06'].upper()
                or any(re.search(r'(?i)(?:USER|SYSTEM)\s+FATAL\s+MESSAGE|\bFATAL\s+ERROR\b', texts[k]) for k in ('f04', 'log'))
            )
            if 'END OF JOB' not in texts['f06'] or has_fatal:
                raise ValueError('原生作业正常结束未确认，或存在 FATAL')
            state['solver_completion'] = 'CONFIRMED'
            output = read_op2(str(files['op2']), debug=False, log=logger)
            if solution == 103:
                records = read_modal_eigenvalues_f06(files['f06'])
                model = read_bdf(str(folder/(stem+'.bdf')), xref=False, validate=True, debug=False, log=logger)
                if len(output.eigenvectors) != 1:
                    raise ValueError('原生模态 OP2 缺失或有多个基底')
                table = next(iter(output.eigenvectors.values()))
                rows, checks = classify_modes(records, model, table, case_dir.name, files['f06'], minimum_elastic=20)
                state.update(modes=rows, modal_check=checks, mass=native_mass_properties_f06(files['f06']),
                             status='PASS' if checks['status'] == 'PASS' else 'FAIL')
            else:
                trim_deck = read_bdf(str(folder/'aero_trim.bdf'), punch=True, xref=False, debug=False, log=logger)
                trim = next(iter(trim_deck.trims.values()))
                prescribed = dict(zip(trim.labels, trim.uxs))
                if (abs(trim.mach-4.) > 1e-12 or abs(trim.q-13123.768934002761) > 1e-7
                        or set(trim.labels) != {'ANGLEA','PITCH','URDD5','LRUDDER','RRUDDER'}
                        or abs(prescribed['ANGLEA']-np.deg2rad(10.)) > 1e-12
                        or any(prescribed[k] != 0. for k in prescribed if k != 'ANGLEA')):
                    raise ValueError('返回配平输入与Ma4/30km/攻角10度不一致')
                state['coefficients'] = aerodynamic_coefficients(texts['f06'])
                state['monitor_loads'] = {key: value.tolist() for key, value in monitor_loads(texts['f06']).items()}
                state['monitor_load_axes'] = ['FX','FY','FZ','MX','MY','MZ']
                state['monitor_load_columns'] = ['rigid','elastic_total']
                state['monitor_load_units'] = ['N','N','N','N m','N m','N m']
                if 'TOTAL' not in state['monitor_loads']:
                    raise ValueError('原生 TOTAL 气动载荷表缺失')
                state['trim_solution'] = {}
                for label, value in re.findall(r'(?m)^\s*\d+\s+(ANGLEA|PITCH|URDD3|URDD5|ELEV|LRUDDER|RRUDDER)\s+.*?(?:FIXED|FREE)\s+('+FLOAT+r')\b', texts['f06']):
                    state['trim_solution'][label] = float(value.replace('D', 'E'))
                if not {'ELEV','URDD3'} <= state['trim_solution'].keys() or not output.displacements:
                    raise ValueError('原生配平自由变量或 OP2 静位移缺失')
                if not all(np.isfinite(v) for v in state['trim_solution'].values()):
                    raise ValueError('原生配平变量非有限')
                displacements = [v.data[:, :, :3] for v in output.displacements.values()]
                if any(not np.isfinite(v).all() for v in displacements):
                    raise ValueError('原生静位移非有限')
                state['maximum_translation_m'] = float(max(np.linalg.norm(v, axis=2).max() for v in displacements))
                state['mass'] = native_mass_properties_f06(files['f06'])
                state['status'] = 'PASS'
        except Exception as error:
            state.update(status='FAIL', error=str(error))
    result['status'] = 'PASS' if all(s['status'] == 'PASS' for s in result['solutions'].values()) else 'INCOMPLETE_OR_FAILED'
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('project_config_rudder_twist_baseline.json'), help='12区基准JSON配置；相对项目根目录')
    p.add_argument('--sculptor-dir', type=Path, default=DEFAULT_SCULPTOR, help='唯一.vol所在目录，只读')
    p.add_argument('--output-dir', type=Path, default=Path('output/MA37B_RudderTwist_Baseline_Validation'), help='本脚本独立输出根目录')
    p.add_argument('--cases-dir', type=Path, help='递归查找同名.msh/.def角点对；省略只核验基准')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--prepare-sol144', action='store_true', help='为通过算例准备Ma4/30km/攻角10度Linux配平输入，仅离线检查')
    mode.add_argument('--extract-native', type=Path, metavar='CASE_DIR', help='只读提取返回的SOL103及sol144/原生结果，JSON输出到标准输出')
    return p


def main():
    args = parser().parse_args()
    state = extract_native_case(resolve_path(args.extract_native)) if args.extract_native else run(args)
    print(json.dumps(state if args.extract_native else dict(status=state['status'], error=state.get('error')),
                     ensure_ascii=False, allow_nan=False))
    return 0 if state['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
