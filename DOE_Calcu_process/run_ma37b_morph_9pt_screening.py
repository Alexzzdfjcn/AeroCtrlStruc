"""冻结x_b*：阶段3A九点几何/质量检查与阶段3B本机气动/刚性闭环筛查。"""

import argparse
import contextlib
import io
import json
import math
import re
import shutil
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from DOE_Calcu_process.batch_sculptor_doe import (
    cas_nodes, excel_rows, find_executable, make_def, only_file, read_text, run_bat,
)
from DOE_Calcu_process.ma37b_base_workflow import group_values, source_groups
from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
from Nastran.sculptor_material_map import SculptorMaterialMap
from project_io.cbaero_fem_reader import read_native_msh

DATA = Path('E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation')
SOURCE = DATA / 'sculptor/MA37B_Base_New'
ZERO = DATA / 'MA37B_DOE_Base_New/MA37B_DOE_Base_New_0'
REFERENCE = DATA / 'MA37B_Base_Knee_Validation/Zero'
EXTERNAL = DATA / 'MA37B_Morph_9pt_Screening'
OUTPUT = PROJECT / 'output/MA37B_Morph_9pt_Screening'
ANALYSIS = OUTPUT / 'results_analysis'
FREEZE = PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json'
BODY = (-521.6359493701269, 16.90827800412832, -321.7924703273953)
MASS = 31535.26710577486
BODY_NAMES = ('Lhead', 'Hbody', 'Wbody')
MORPH_NAMES = ('m_wing_SF_deg', 'm_wing_HL', 'tail_deg')
EXTREMES = ('M09_p40_2500_p30', 'M02_m40_0_m25')
EFFECTIVE_BOUNDS = ((-40., 40.), (0., 2500.), (-25., 30.))
HINGES = ((9, 7), (13, 11), (5, 8), (5, 12))


def points_table():
    rows = [dict(name='M00_ref', parameters=[0., 0., 0.], reuse_only=True),
            dict(name='M01_center', parameters=[0., 1250., 2.5], reuse_only=False)]
    for number, (sweep, height, tail) in enumerate(product((-40, 40), (0, 2500), (-25, 30)), 2):
        s, t = ('m40' if sweep < 0 else 'p40'), ('m25' if tail < 0 else 'p30')
        rows.append(dict(name=f'M{number:02d}_{s}_{height}_{t}',
                         parameters=[float(sweep), float(height), float(tail)], reuse_only=False))
    return rows


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate_freeze(value):
    expected = dict(status='ADOPTED_DISCRETE_BASELINE', parameters_mm=list(BODY),
                    mass_struct_kg=MASS, mass_ns_kg=4000., x_ns_m=7.35)
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('冻结 x_b* 的状态、参数或质量布置与指定值不一致')
    return expected


def check_inputs():
    frozen = validate_freeze(read_json(FREEZE))
    workflow_path = ZERO / 'workflow_config.json'
    if not workflow_path.exists():
        workflow_path = ZERO.parent / 'workflow_config.json'
    workflow = read_json(workflow_path)
    config_path = ZERO.parent / 'structure_config.json'
    if Path(workflow['structure_config']).resolve() != config_path.resolve():
        raise ValueError('workflow 的结构配置与指定来源不一致')
    tolerance = read_json(config_path)['internal_structure_containment_tolerance']
    from config import ProjectConfig
    config = ProjectConfig.from_json(config_path)
    if config.internal_structure_containment_tolerance != tolerance or tolerance != .001:
        raise ValueError('ProjectConfig 与原结构配置的 1 mm 包络容差不一致')
    ranges = {r['param']: [float(r['min']), float(r['max'])]
              for r in excel_rows(DATA/'MAX37B_sculptor_param.xlsx', ('param', 'min', 'max'))}
    for key, limits in zip(MORPH_NAMES, ((-40., 40.), (0., 2500.), (-30., 30.))):
        for side in ('L_', 'R_'):
            if ranges.get(side+key) != list(limits):
                raise ValueError('参数工作簿范围不一致：'+side+key)
    needed = [ZERO/(ZERO.name+'.msh'), ZERO/'structure/structure.bdf',
              ZERO/'structure/results_analysis/structural_property_roles.csv',
              REFERENCE/'MA37B_Base_Knee.msh', REFERENCE/'structure/structure.bdf',
              REFERENCE/'structure/results_analysis/mass_properties.json']
    for path in needed:
        if not path.is_file():
            raise FileNotFoundError(path)
    return config, dict(freeze=frozen, workflow_config=str(workflow_path),
                        structure_config=str(config_path), containment_tolerance_m=tolerance,
                        source_sculptor=str(SOURCE), reference_zero=str(ZERO), reference_knee=str(REFERENCE),
                        nominal_workbook_bounds=[[-40.,40.],[0.,2500.],[-30.,30.]],
                        user_approved_effective_bounds=[list(v) for v in EFFECTIVE_BOUNDS])


def source_snapshot():
    paths = [p for p in SOURCE.iterdir() if p.is_file()]
    paths += [FREEZE, DATA/'MAX37B_sculptor_param.xlsx', ZERO.parent/'workflow_config.json',
              ZERO.parent/'structure_config.json', ZERO/(ZERO.name+'.msh'), ZERO/'structure/structure.bdf',
              ZERO/'structure/results_analysis/structural_property_roles.csv', REFERENCE/'MA37B_Base_Knee.msh',
              REFERENCE/'structure/structure.bdf', REFERENCE/'structure/results_analysis/mass_properties.json']
    for root in (SOURCE, ZERO.parent, REFERENCE.parent, FREEZE.parents[1],
                 DATA/'MA37B_Base_Knee_Fluent_5Mach_5states', EXTERNAL/'M02_m40_0_m30'):
        if root.is_dir():
            paths.extend(p for p in root.rglob('*') if p.is_file())
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


def parameters(point, morph_first=False, delta_e=0., delta_a=0.):
    row = dict(zip(BODY_NAMES, BODY))
    row.update(zip(MORPH_NAMES, point['parameters']))
    values = group_values({}, row, source_groups(SOURCE), delta_e, delta_a)
    if morph_first:
        values = {**{k: v for k, v in values.items() if k not in BODY_NAMES},
                  **{k: values[k] for k in BODY_NAMES}}
    return values


def copy_source():
    shared = EXTERNAL / 'Sculptor_source'
    shared.mkdir(parents=True, exist_ok=True)
    for source in SOURCE.iterdir():
        if not source.is_file():
            continue
        target = shared/source.name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError('Sculptor 工作副本与只读来源不一致：'+str(target))
        if not target.exists():
            shutil.copy2(source, target)
    return shared


def native_geometry(point, folder, state, morph_first=False, delta_e=0., delta_a=0.):
    from DOE_Calcu_process.cas2msh import convert_one
    shared = copy_source()
    folder.mkdir(parents=True, exist_ok=True)
    name = point['name']
    definition = folder/(name+'.def')
    cas = folder/(name+'.cas')
    content = make_def(read_text(only_file(SOURCE, '.def')), only_file(shared, '.mdf').name,
                       parameters(point, morph_first, delta_e, delta_a), cas.as_posix())
    if definition.exists() and read_text(definition).splitlines() != content.splitlines():
        raise ValueError('已有 DEF 与本次定义不同，保留现场：'+str(definition))
    if not definition.exists():
        definition.write_text(content, encoding='ascii')
    log = folder/(name+'.log')
    if cas.exists() != log.exists():
        raise ValueError('不完整的 Sculptor 现场，保留并阻止自动覆盖：'+str(folder))
    if not cas.exists():
        exe = find_executable(None, '')
        if 'Sculptor-3.8' not in exe.as_posix():
            raise ValueError('本轮只允许 Sculptor 3.8：'+str(exe))
        bat = folder/(name+'.bat')
        bat.write_text('@echo off\nsetlocal\n'+f'cd /d "{shared}"\n'+
                       f'start "" /wait "{exe}" -d "{definition}"\nexit /b %errorlevel%\n', encoding='ascii')
        state['external_calls']['Sculptor'] += 1
        write_json(ANALYSIS/state.get('summary_filename', 'precheck_summary.json'), state)
        print('SCULPTOR_START '+name+(' morph_first' if morph_first else ' body_first'), flush=True)
        run_bat(bat, 600)
    if (cas_nodes(cas) != cas_nodes(only_file(shared, '.cas')) or
            not re.search(r'(?m)^Finished processing .*'+re.escape(name)+r'\.def\.\s*$', read_text(log))):
        raise ValueError('Sculptor 原生节点数或正常结束标记不完整：'+str(folder))
    if not re.search(r'(?m)^Version:\s+3\.8(?:\.|\s|$)', read_text(log)):
        raise ValueError('原生日志未确认 Sculptor 3.8：'+str(log))
    msh = folder/(name+'.msh')
    with TemporaryDirectory(dir=folder, prefix='.mesh_check_') as temporary:
        with contextlib.redirect_stdout(io.StringIO()):
            converted = convert_one(cas, Path(temporary), .001)
        if msh.exists() and msh.read_bytes() != converted.read_bytes():
            raise ValueError('已有MSH与原生CAS米制转换不一致，保留现场：'+str(msh))
        if not msh.exists():
            shutil.copy2(converted, msh)
    print('SCULPTOR_GEOMETRY_READY '+name, flush=True)
    return read_native_msh(msh)


class CombinedMap:
    """冻结材料坐标上的加性多控制体场 F=B+M-I；由原生节点独立验真。"""
    def __init__(self, body, morph):
        self.body, self.morph = body, morph

    def apply(self, points, *, jacobian=False):
        points = np.asarray(points, float).reshape(-1, 3)
        b, jb = self.body.apply(points, jacobian=True)
        m, jm = self.morph.apply(points, jacobian=True)
        mapped, gradient = b+m-points, jb+jm-np.eye(3)
        if not np.isfinite(mapped).all() or np.any(np.linalg.det(gradient) <= 0):
            raise ValueError('组合场存在非有限值或非正雅可比')
        return (mapped, gradient) if jacobian else mapped


def inverse_body(body, points):
    points = np.asarray(points, float).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError('冻结机身场逆映射输入非有限')
    length, height, width = body.parameters
    span = body.hi-body.lo
    lower = body.lo+np.array([length, -width, 0.])
    upper = body.hi+np.array([0., width, height])
    scale_y, scale_z = 1+2*width/span[1], 1+height/span[2]
    if scale_y <= 0 or scale_z <= 0 or upper[0] <= lower[0]:
        raise ValueError('变形后机身控制体不具有正向可逆范围')
    original = points.copy()
    inside = np.all((points >= lower-1e-7) & (points <= upper+1e-7), axis=1)
    q = points[inside]
    if len(q):
        # 在变形后的控制体中求参数坐标，避免外扩点被原控制体误当作恒等区。
        u = np.clip((q[:, 0]-lower[0])/(upper[0]-lower[0]), 0., 1.)
        for _ in range(30):
            derivative = body.dx(u)+length*body.dhead(u)
            if np.any(derivative <= 0):
                raise ValueError('变形后机身纵向控制体不是单调映射')
            correction = (body.longitudinal(u)+length*body.head(u)-q[:, 0])/derivative
            u -= correction
            if np.max(np.abs(correction), initial=0.) < 1e-14:
                break
        original[inside, 0] = body.longitudinal(u)
        original[inside, 1] = body.lo[1]+(q[:, 1]-lower[1])/scale_y
        original[inside, 2] = body.lo[2]+(q[:, 2]-lower[2])/scale_z
    if np.max(np.linalg.norm(body.apply(original)-points, axis=1), initial=0.) >= 1e-11:
        raise ValueError('冻结机身场逆映射未收敛')
    return original


class FromFrozenMap:
    def __init__(self, combined):
        self.combined = combined

    def apply(self, points, *, jacobian=False):
        original = inverse_body(self.combined.body, points)
        mapped, jf = self.combined.apply(original, jacobian=True)
        _, jb = self.combined.body.apply(original, jacobian=True)
        gradient = jf@np.linalg.inv(jb)
        # 不受翼尾场作用的材料点原样保留冻结坐标，避免逆/正映射舍入扰动继承机身。
        unmoved = np.all(self.combined.morph.apply(original) == original, axis=1)
        mapped[unmoved] = np.asarray(points).reshape(-1, 3)[unmoved]
        return (mapped, gradient) if jacobian else mapped


def load_fields(point, delta_e=0., delta_a=0.):
    with TemporaryDirectory(dir=OUTPUT, prefix='.field_') as temp:
        definition = Path(temp)/'body.def'
        definition.write_text('\n'.join(f'deform_by_group {k} {v:.17g}'
                                        for k, v in zip(BODY_NAMES, BODY)), encoding='ascii')
        body = SculptorBodyMap.from_files(only_file(SOURCE, '.vol'), definition)
        definition.write_text('\n'.join(f'deform_by_group {k} {v:.17g}' for k, v in parameters(point, delta_e=delta_e, delta_a=delta_a).items()
                                        if k not in BODY_NAMES), encoding='ascii')
        morph = SculptorMaterialMap.from_files(only_file(SOURCE, '.vol'), definition)
    return CombinedMap(body, morph)


def field_check(field, zero, target):
    mapped, gradient = field.apply(zero.xyz, jacobian=True)
    errors = np.linalg.norm(mapped-target.xyz, axis=1)
    candidates = {'additive_B_plus_M_minus_I': float(errors.max()),
                  'serial_M_after_B': float(np.linalg.norm(field.morph.apply(field.body.apply(zero.xyz))-target.xyz, axis=1).max()),
                  'serial_B_after_M': float(np.linalg.norm(field.body.apply(field.morph.apply(zero.xyz))-target.xyz, axis=1).max())}
    return dict(status='PASS' if errors.max() < 1e-6 else 'FAIL', maximum_surface_error_m=float(errors.max()),
                rms_surface_error_m=float(np.sqrt(np.mean(errors**2))), strict_tolerance_m=1e-6,
                minimum_surface_jacobian_determinant=float(np.linalg.det(gradient).min()),
                composition_candidates_max_error_m=candidates)


def triangle_geometry(mesh):
    vertices = mesh.triangles_xyz()
    edges = np.roll(vertices, -1, axis=1)-vertices
    lengths = np.linalg.norm(edges, axis=2)
    cross = np.cross(edges[:, 0], -edges[:, 2])
    areas = np.linalg.norm(cross, axis=1)/2
    normals = cross/np.maximum(2*areas[:, None], np.finfo(float).tiny)
    cosine = (lengths**2+np.roll(lengths, 1, axis=1)**2-np.roll(lengths, -1, axis=1)**2)/(
        2*lengths*np.roll(lengths, 1, axis=1))
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    aspect = lengths.max(axis=1)**2/(2*np.maximum(areas, np.finfo(float).tiny))
    return areas, normals, angles, aspect


def edge_incidence(mesh):
    edges = {}
    for i, triangle in enumerate(mesh.connectivity):
        for a, b in zip(triangle, np.roll(triangle, -1)):
            edges.setdefault(tuple(sorted((int(a), int(b)))), []).append((i, 1 if a < b else -1))
    return edges


def vertex_manifold(mesh):
    links = {int(n): {} for n in mesh.node_ids}
    for tri in mesh.connectivity:
        for i in range(3):
            a, b = int(tri[(i+1) % 3]), int(tri[(i+2) % 3])
            link = links[int(tri[i])]
            link.setdefault(a, []).append(b)
            link.setdefault(b, []).append(a)
    bad = 0
    for link in links.values():
        pending = [next(iter(link))] if link else []
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            pending.extend(link[node])
        bad += not link or len(seen) != len(link) or any(len(v) != 2 for v in link.values())
    pending_nodes = set(links)
    components = 0
    while pending_nodes:
        components += 1
        pending = [pending_nodes.pop()]
        while pending:
            for neighbor in links[pending.pop()]:
                if neighbor in pending_nodes:
                    pending_nodes.remove(neighbor)
                    pending.append(neighbor)
    return dict(nonmanifold_vertices=bad, connected_components=components)


def surface_check(mesh, reference):
    areas, normals, angles, aspect = triangle_geometry(mesh)
    edges = edge_incidence(mesh)
    topology = (np.array_equal(mesh.node_ids, reference.node_ids) and
                np.array_equal(mesh.connectivity, reference.connectivity) and
                np.array_equal(mesh.region_ids, reference.region_ids))
    boundary = sum(len(v) == 1 for v in edges.values())
    nonmanifold = sum(len(v) != 2 for v in edges.values())
    winding = sum(len(v) == 2 and v[0][1] == v[1][1] for v in edges.values())
    vertices = vertex_manifold(mesh)
    volume = float(np.einsum('ij,ij->i', mesh.triangles_xyz()[:, 0],
                    np.cross(mesh.triangles_xyz()[:, 1], mesh.triangles_xyz()[:, 2])).sum()/6)
    passed = (topology and len(mesh.xyz) == 7283 and len(areas) == 14562 and
              set(mesh.region_ids) == set(range(4, 14)) and not nonmanifold and not winding and
              vertices['nonmanifold_vertices'] == 0 and vertices['connected_components'] == 1 and
              np.isfinite(mesh.xyz).all() and np.all(areas > 0) and volume > 0)
    return dict(status='PASS' if passed else 'FAIL', nodes=len(mesh.xyz), triangles=len(areas),
                zones=sorted(map(int, set(mesh.region_ids))), topology_identical=bool(topology),
                boundary_edges=boundary, nonmanifold_edges=nonmanifold, inconsistent_winding_edges=winding,
                zero_area_triangles=int((areas <= 0).sum()), minimum_triangle_area_m2=float(areas.min()),
                **vertices, euler_characteristic=len(mesh.xyz)-len(edges)+len(areas),
                minimum_interior_angle_deg=float(angles.min()), maximum_aspect_ratio=float(aspect.max()),
                aspect_definition='longest_edge / corresponding_altitude', signed_enclosed_volume_m3=volume)


def hinge_check(mesh, reference):
    edges = edge_incidence(mesh)
    areas, normals, _, _ = triangle_geometry(mesh)
    _, reference_normals, _, _ = triangle_geometry(reference)
    rows = {}
    for a, b in HINGES:
        selected = [key for key, faces in edges.items() if len(faces) == 2 and
                    {int(mesh.region_ids[v[0]]) for v in faces} == {a, b}]
        shared = (set(mesh.connectivity[mesh.region_ids == a].ravel()) &
                  set(mesh.connectivity[mesh.region_ids == b].ravel()))
        current, original, adjacent = [], [], set()
        for key in selected:
            i, j = [v[0] for v in edges[key]]
            adjacent.update((i, j))
            current.append(np.degrees(np.arccos(np.clip(normals[i]@normals[j], -1, 1))))
            original.append(np.degrees(np.arccos(np.clip(reference_normals[i]@reference_normals[j], -1, 1))))
        rows[f'{a}_{b}'] = dict(shared_boundary_nodes=len(shared), shared_edges=len(selected),
                                shared_node_step_m=0. if shared else None,
                                maximum_fold_angle_deg=float(max(current)) if current else None,
                                maximum_fold_angle_change_deg=float(np.max(np.abs(np.array(current)-original))) if current else None,
                                adjacent_minimum_area_m2=float(areas[list(adjacent)].min()) if adjacent else None,
                                folded_edges_over_90deg=int(np.count_nonzero(np.array(current) > 90)),
                                note='同一拓扑节点的几何连续性；折角按实际相邻面法向统计，不能据此假定切向连续')
    return rows


def oriented_area_check(field, zero, target):
    triangles = zero.triangles_xyz()
    _, jacobian = field.apply(triangles.mean(axis=1), jacobian=True)
    source_normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    transported = np.linalg.solve(np.swapaxes(jacobian, 1, 2), source_normal[..., None])[..., 0]
    transported /= np.linalg.norm(transported, axis=1)[:, None]
    actual = target.triangles_xyz()
    actual_cross = np.cross(actual[:, 1]-actual[:, 0], actual[:, 2]-actual[:, 0])
    signed = np.einsum('ni,ni->n', actual_cross, transported)/2
    return dict(status='PASS' if np.all(signed > 0) else 'FAIL',
                minimum_oriented_area_m2=float(signed.min()),
                nonpositive_oriented_triangles=int(np.count_nonzero(signed <= 0)),
                nonpositive_faces=[dict(triangle_id=int(target.triangle_ids[i]), zone=int(target.region_ids[i]),
                                       oriented_area_m2=float(signed[i]), centroid_m=actual[i].mean(axis=0).tolist())
                                   for i in np.flatnonzero(signed <= 0)],
                definition='实际三角形面积向量在组合场逆转置传递参考法向上的投影；三维标量面积本身无负号')


def combine_mass(properties, mass_ns=4000., x_ns=7.35):
    mass = float(properties['mass_kg'])
    cg = np.asarray(properties['cg_m'], float)
    tensor = np.asarray(properties['inertia_cg_kg_m2'], float)
    point = np.array([x_ns, 0., 0.])
    total = mass+mass_ns
    center = (mass*cg+mass_ns*point)/total
    for value, position in ((mass, cg), (mass_ns, point)):
        delta = position-center
        tensor = tensor+value*(np.dot(delta, delta)*np.eye(3)-np.outer(delta, delta))
    # BASIC +X向后/+Y向右/+Z向上；FRD=(-X,+Y,-Z)，原点相同。
    rotation = np.diag([-1., 1., -1.])
    return dict(mass_kg=total, cg_basic_m=center.tolist(), cg_frd_m=(rotation@center).tolist(),
                inertia_cg_frd_kg_m2=(rotation@tensor@rotation.T).tolist(),
                nonstructural_mass_kg=mass_ns, nonstructural_position_basic_m=point.tolist(),
                nonstructural_intrinsic_inertia_kg_m2=0.)


def mass_comparison(properties, baseline):
    rotation = np.diag([-1., 1., -1.])
    tensor = rotation@np.asarray(properties['inertia_cg_kg_m2'])@rotation.T
    reference_tensor = rotation@np.asarray(baseline['inertia_cg_kg_m2'])@rotation.T
    combined, combined0 = combine_mass(properties), combine_mass(baseline)
    return dict(bare_structure=dict(mass_kg=properties['mass_kg'], cg_basic_m=properties['cg_m'],
                    cg_frd_m=(rotation@np.asarray(properties['cg_m'])).tolist(),
                    inertia_cg_frd_kg_m2=tensor.tolist(),
                    delta_cg_basic_m=(np.asarray(properties['cg_m'])-baseline['cg_m']).tolist(),
                    delta_inertia_cg_frd_kg_m2=(tensor-reference_tensor).tolist()),
                combined=combined,
                delta_combined_cg_basic_m=(np.asarray(combined['cg_basic_m'])-combined0['cg_basic_m']).tolist(),
                delta_combined_inertia_cg_frd_kg_m2=(np.asarray(combined['inertia_cg_frd_kg_m2'])-
                                                  combined0['inertia_cg_frd_kg_m2']).tolist())


def prepare_reference(body):
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.reference_material_mass import reference_element_masses, mass_moments
    original = read_bdf(ZERO/'structure/structure.bdf', xref=False, debug=False)
    reference = read_bdf(REFERENCE/'structure/structure.bdf', xref=False, debug=False)
    if (original.nodes.keys() != reference.nodes.keys() or
            original.elements.keys() != reference.elements.keys() or
            any(n.cp != 0 or n.cd != 0 for n in reference.nodes.values())):
        raise ValueError('冻结结构与 0 号的 GRID/EID 或 BASIC 坐标接口不一致')
    ids = list(reference.nodes)
    predicted = body.apply([original.nodes[n].xyz for n in ids])
    error = float(np.linalg.norm(predicted-np.array([reference.nodes[n].xyz for n in ids]), axis=1).max())
    inverse_error = float(np.linalg.norm(inverse_body(body, [reference.nodes[n].xyz for n in ids])-
                                           np.array([original.nodes[n].xyz for n in ids]), axis=1).max())
    if error >= 1e-11 or inverse_error >= 1e-11:
        raise ValueError('冻结结构未复现机身场：'+str(error))
    masses = reference_element_masses(reference)
    baseline = mass_moments(reference, masses)
    recorded = read_json(REFERENCE/'structure/results_analysis/mass_properties.json')
    if recorded['mass_kg'] != MASS:
        raise ValueError('冻结结构质量摘要不等于指定 x_b* 质量')
    np.savez(ANALYSIS/'reference_element_masses.npz', element_ids=np.array(list(masses)),
             mass_kg=np.array(list(masses.values())))
    total = math.fsum(masses.values())
    state = dict(status='PASS' if abs(total-MASS) <= 1e-9 else 'MASS_TOTAL_MISMATCH',
                 material_elements=len(masses), integrated_material_mass_kg=total,
                 frozen_mass_kg=MASS, frozen_mass_difference_kg=total-MASS,
                 moments_integrator_mass_kg=baseline['mass_kg'],
                 total_method='math.fsum(reference_element_masses.values())',
                 exact_frozen_total_match=total == MASS,
                 frozen_total_within_tolerance=abs(total-MASS) <= 1e-9, total_tolerance_kg=1e-9,
                 frozen_grid_body_map_max_error_m=error,
                 frozen_grid_inverse_max_error_m=inverse_error,
                 bare_and_combined=mass_comparison(baseline, baseline),
                 note='参考逐单元质量由冻结 BDF 原始密度/尺寸积分，未缩放、补差或截断。')
    return reference, masses, baseline, state


def validate_structure(point, field, reference, masses, baseline, config, case, baseline_containment=None):
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.generated_structure_validation import check_model
    from DOE_Calcu_process.ma37b_morph_containment import inspect_containment
    from Nastran.locked_morph_dual import clone_hardware, protected_geometry, read_roles
    from DOE_Calcu_process.ma37b_morph_mass_io import write_conserved_input
    from Nastran.reference_material_mass import assign_reference_mass, check_reference_mass, element_geometry
    from Nastran.sculptor_material_map import transform_structure
    folder = EXTERNAL/point['name']/'structure'
    results = folder/'results_analysis'
    results.mkdir(parents=True, exist_ok=True)
    roles_source = ZERO/'structure/results_analysis/structural_property_roles.csv'
    shutil.copy2(roles_source, results/'structural_property_roles.csv')
    roles = read_roles(roles_source)
    model = clone_hardware(reference)
    original0 = read_bdf(ZERO/'structure/structure.bdf', xref=False, debug=False)
    ids = list(reference.nodes)
    p0 = np.array([original0.nodes[n].xyz for n in ids])
    q0 = np.array([reference.nodes[n].xyz for n in ids])
    forward_error = float(np.linalg.norm(field.body.apply(p0)-q0, axis=1).max())
    inverse_error = float(np.linalg.norm(inverse_body(field.body, q0)-p0, axis=1).max())
    if forward_error >= 1e-11 or inverse_error >= 1e-11:
        raise ValueError('冻结结构正/逆映射逐GRID比对未达到严格1e-11m')
    print('STRUCTURE_MAP '+point['name'], flush=True)
    mapped = transform_structure(model, FromFrozenMap(field))
    if mapped['minimum_jacobian_determinant'] <= 0:
        raise ValueError('结构 GRID 上的组合场雅可比非正')
    case['structure_mapping'] = mapped
    mapped.update(frozen_forward_grid_error_m=forward_error, frozen_inverse_grid_error_m=inverse_error)
    case['hardware_protection'] = protected_geometry(reference, model)
    print('STRUCTURE_CONNECTION_CHECK '+point['name'], flush=True)
    case['geometry_and_connection'] = check_model(model, roles)
    model.uncross_reference()
    print('REFERENCE_MASS_LOCK '+point['name'], flush=True)
    assign_reference_mass(model, masses)
    bdf = folder/'main_sol103.bdf'
    case['mass_lock'] = write_conserved_input(model, bdf, masses)
    checked = read_bdf(bdf, xref=False, debug=False)
    readback = check_reference_mass(checked, masses)
    # 同一真实材料质量字典逐项积分；另外独立汇总 NSM*实际长度/面积，保留舍入差。
    actual_nsm_total = math.fsum(card.value*element_geometry(checked, checked.elements[card.id])[0]
                                  for card in checked.nsms[19103])
    case['mass_lock'].update(material_mass_difference_kg=readback['mass_properties']['mass_kg']-baseline['mass_kg'],
                             actual_nsm_sum_kg=actual_nsm_total,
                             actual_nsm_sum_minus_reference_kg=actual_nsm_total-math.fsum(masses.values()))
    if (readback['mass_properties']['mass_kg'] != baseline['mass_kg'] or
            readback['maximum_element_mass_relative_error'] > 1e-10):
        raise ValueError('写卡回读后逐单元参考质量不守恒')
    for mid, material in checked.materials.items():
        material.rho = reference.materials[mid].rho
    case['readback_hardware_protection'] = protected_geometry(reference, checked)
    if (checked.coords.keys() != reference.coords.keys() or checked.mpcs.keys() != reference.mpcs.keys() or
            any([c.raw_fields() for c in cards] != [c.raw_fields() for c in reference.mpcs[sid]]
                for sid, cards in checked.mpcs.items())):
        raise ValueError('写卡回读改变了坐标系或 MPC 身份')
    case['readback_connection'] = check_model(checked, roles)
    case['mass_properties'] = mass_comparison(readback['mass_properties'], baseline)
    print('CONTAINMENT_CHECK '+point['name'], flush=True)
    case['containment'], _ = inspect_containment(folder, config, baseline_containment)
    for name in ('containment_diagnostic.json', 'material_containment_diagnostic.csv'):
        obsolete = (results/name).resolve()
        if obsolete.parent == results.resolve() and obsolete.is_file():
            obsolete.unlink()
    case['structure_bdf'] = str(bdf)
    write_json(results/'precheck_structure.json', case)
    write_structure_description(folder)


def write_structure_description(folder):
    results = folder/'results_analysis'
    (results/'文件说明.txt').write_text(
        'main_sol103.bdf 位于上级目录，是仅供本地输入检查的锁定结构；本轮 Nastran 调用为 0。\n'
        'precheck_structure.json：组合映射、连接/六维刚体运动秩、NSM=19103逐单元质量、'
        '零平移质量CONM2内禀惯量、裸结构/合成FRD惯量kg·m²及包络状态。\n'
        'structural_property_roles.csv：只读继承0号PID角色。原包络检查正常返回时写material_containment.csv与'
        'containment_summary.json；原检查异常时写material_containment_diagnostic.csv与containment_diagnostic.json，'
        '保留原失败，不以补充诊断替换。容差0.001m。\n', encoding='utf-8')


def finalize_state(state):
    reasons = list(state['blocked_reasons'])
    if state['cases'].get('M00_ref', {}).get('containment', {}).get('status') != 'PASS':
        reasons.append('M00_ref: 基准分项包络未通过')
    if state['cases'].get('M00_ref', {}).get('geometry_and_connection', {}).get('status') != 'PASS':
        reasons.append('M00_ref: 基准连接检查未通过')
    names = EXTREMES if state.get('stage') != 'geometry' else tuple(p['name'] for p in points_table()[1:])
    for name in names:
        case = state['cases'].get(name, {})
        for key in ('surface', 'mapping', 'oriented_area', 'geometry_and_connection',
                    'readback_connection', 'mass_lock', 'containment'):
            if case.get(key, {}).get('status') != 'PASS':
                detail = case.get(key, {}).get('failure_reason', '')
                reasons.append(name+': '+key+' 未通过'+('；'+detail if detail else ''))
    if state.get('reference_material_mass', {}).get('status') != 'PASS':
        reasons.append('参考逐单元质量积分总和与冻结质量差超过1e-9kg')
    if state.get('source_protection', {}).get('status') == 'FAIL':
        reasons.append('只读来源大小或修改时间发生变化，需核对')
    state['blocked_reasons'] = list(dict.fromkeys(reasons))
    stage = 'GEOMETRY_9PT' if state.get('stage') == 'geometry' else 'PRECHECK'
    state['status'] = stage+'_BLOCKED_WITH_REASON' if reasons else stage+'_PASS'
    for name in names:
        if name in state['cases']:
            state['cases'][name]['status'] = ('BLOCKED_WITH_REASON' if any(reason.startswith(name+':') for reason in reasons)
                                             else 'PASS')
    state['point_execution'] = {p['name']: ('READ_ONLY_REUSED' if p['reuse_only'] else
                               state['cases'].get(p['name'], {}).get('status', 'NOT_RUN')) for p in points_table()}
    return state


def excluded_evidence(reference):
    """在内存重算被排除点；原-30目录和旧错误结构均保留，不写入。"""
    from Nastran.locked_morph_dual import clone_hardware
    from Nastran.sculptor_material_map import transform_structure
    from Nastran.locked_morph_containment import ClosedSurfaceMargin
    from Nastran.fuselage_box import SurfaceSections
    from types import SimpleNamespace
    point = dict(name='M02_m40_0_m30', parameters=[-40., 0., -30.])
    mesh = read_native_msh(EXTERNAL/point['name']/(point['name']+'.msh'))
    ref = read_native_msh(REFERENCE/'MA37B_Base_Knee.msh')
    zero = read_native_msh(ZERO/(ZERO.name+'.msh'))
    field = load_fields(point)
    model = clone_hardware(reference)
    transform_structure(model, FromFrozenMap(field))
    surface = ClosedSurfaceMargin(model)
    samples = []
    tail_pids = (13000018, 13000019, 13000022, 13000028, 13000029)
    for e in model.elements.values():
        if e.pid not in tail_pids:
            continue
        p = np.array([model.nodes[n].xyz for n in e.node_ids])
        values = (np.vstack([p, (p+np.roll(p,-1,axis=0))/2, p.mean(axis=0)]) if e.type=='CTRIA3'
                  else np.array([p[0]+t*(p[1]-p[0]) for t in np.linspace(0,1,5)]))
        samples.extend(values)
    unique = np.unique(np.round(samples, 10), axis=0)
    margins = np.fromiter((surface.margin(p) for p in unique), float, count=len(unique))
    hinges = hinge_check(mesh, ref)
    area = oriented_area_check(field, zero, mesh)
    probe = np.array([26.1950744237, -2.2586115758, 1.5389480006])
    config, _ = check_inputs()
    skin = [SimpleNamespace(node_refs=e.node_ids) for e in model.elements.values() if e.pid<=10]
    sections = SurfaceSections(SimpleNamespace(elements=skin,
        node_by_ref=lambda n:SimpleNamespace(xyz=model.nodes[n].xyz)),config)
    return dict(status='EXCLUDED_INFEASIBLE_PRECHECK_EVIDENCE', case=point['name'],
                source_directory=str(EXTERNAL/point['name']), parameters=point['parameters'],
                negative_oriented_triangles=area['nonpositive_oriented_triangles'], oriented_area=area,
                tail_root_fold_angle_range_deg=[hinges['5_8']['maximum_fold_angle_deg'],
                                                hinges['5_12']['maximum_fold_angle_deg']],
                corrected_tail_minimum_margin_m=float(margins.min()),
                reported_tail_sdf_margin_m=surface.margin(probe),
                reported_tail_section_margin_m=sections.margin(probe),
                reported_tail_probe_m=probe.tolist(), reported_tail_eid=12041644, reported_tail_pid=13000019,
                containment_status='SIGN_CONFLICT_NOT_CONFIRMED_PHYSICAL_OUTSIDE',
                correction='FIXED_INVERSE_BODY; prior M09 -128mm result withdrawn as mapping bug',
                original_directory_preserved=True)


def prepare_baseline(reference, baseline, config):
    from DOE_Calcu_process.ma37b_morph_containment import inspect_containment
    folder = EXTERNAL/'M00_ref/structure'
    results = folder/'results_analysis'
    results.mkdir(parents=True, exist_ok=True)
    source = REFERENCE/'structure/structure.bdf'
    target = folder/'main_sol103.bdf'
    if not target.exists() or target.read_bytes() != source.read_bytes():
        shutil.copy2(source, target)
    shutil.copy2(ZERO/'structure/results_analysis/structural_property_roles.csv', results/'structural_property_roles.csv')
    containment, comparison = inspect_containment(folder, config)
    mesh = read_native_msh(REFERENCE/'MA37B_Base_Knee.msh')
    from Nastran.generated_structure_validation import check_model
    from Nastran.locked_morph_dual import read_roles
    connection = check_model(reference, read_roles(results/'structural_property_roles.csv'))
    reference.uncross_reference()
    case = dict(status='READ_ONLY_REUSED', reuse_only=True, surface=surface_check(mesh, mesh),
                hinges=hinge_check(mesh, mesh), mapping=dict(status='PASS',maximum_surface_error_m=0.),
                oriented_area=dict(status='PASS',nonpositive_oriented_triangles=0,nonpositive_faces=[]),
                geometry_and_connection=connection, containment=containment,
                mass_properties=mass_comparison(baseline, baseline))
    field = load_fields(points_table()[0])
    zero = read_native_msh(ZERO/(ZERO.name+'.msh'))
    case['mapping'] = field_check(field, zero, mesh)
    case['oriented_area'] = oriented_area_check(field, zero, mesh)
    case['structure_mapping'] = dict(minimum_jacobian_determinant=1., maximum_jacobian_determinant=1.,
        representation='READ_ONLY_REFERENCE_NO_MORPH')
    case['mass_lock'] = dict(maximum_element_mass_relative_error=0., material_mass_difference_kg=0.,
        representation='BASELINE_SELF_COMPARISON_PHYSICAL_DENSITY_NOT_RELOCKED')
    write_json(results/'precheck_structure.json', case)
    write_structure_description(folder)
    return case, comparison


def _structure_worker(point, case, baseline, comparison):
    """固定最多三进程的纯本地输入检查；此入口没有原生程序调用。"""
    from pyNastran.bdf.bdf import read_bdf
    config, _ = check_inputs()
    reference = read_bdf(REFERENCE/'structure/structure.bdf', xref=False, debug=False)
    with np.load(ANALYSIS/'reference_element_masses.npz') as ledger:
        masses = dict(zip(map(int, ledger['element_ids']), map(float, ledger['mass_kg'])))
    validate_structure(point, load_fields(point), reference, masses, baseline, config, case, comparison)
    return case


def write_outputs(state, meshes):
    from DOE_Calcu_process.ma37b_morph_screening_reports import write_precheck_artifacts, write_geometry_artifacts
    geometry = state['stage']=='geometry'
    state['artifacts'] = (write_geometry_artifacts if geometry else write_precheck_artifacts)(state, meshes, ANALYSIS)
    write_json(ANALYSIS/state['summary_filename'], state)
    write_json(ANALYSIS/'analysis_summary.json', dict(status=state['status'], stage=state['stage'],
        external_calls=state['external_calls'], point_execution=state['point_execution'],
        failure_reasons=state['blocked_reasons'], excluded_evidence=state['excluded_evidence'],
        independent_acceptance='PENDING_GEMINI', stage3b='SEPARATE_CBAERO_EVALUATE_ENTRY'))
    text = (f'本次采用父级任务 MA37B_Morph_9pt_Screening，阶段{state["stage"]}，状态{state["status"]}。\n'
        f'固定网格7283节点/14562三角形/zone4–13；映射<1e-6m，正/逆GRID<1e-11m，逐EID质量<=1e-10，参考质量总和差<=1e-9kg；包络0.001m不放宽。\n'
        f'有效范围{list(EFFECTIVE_BOUNDS)}；名义工作簿tail仍为[-30,30]，未修改。\n'
        f'冻结来源{FREEZE} -> 参数/质量；{SOURCE} -> Sculptor_source工作副本；{ZERO} -> 0号对应GRID与角色；{REFERENCE} -> 只读M00网格/结构/参考质量。\n'
        'M00_ref/structure只为本次完整包络检查保存源结构工作副本；源Knee目录零写入。\n'
        'M01_center与M02..M09为九个有效点，各目录原生CAS/DEF/BAT/log/MSH，structure/main_sol103.bdf为质量锁定输入（不代表启动SOL103）。\n'
        'M02_m40_0_m30保留为EXCLUDED_INFEASIBLE_PRECHECK_EVIDENCE：4负有向面积、尾根173.8–175.7度、尾部SDF诊断负余量约82.65mm但同点凹截面为正，符号冲突不能作已确认物理出界；未删除或覆盖。\n'
        '完整check_case原始40个机身失败样本始终保留；PID13000006/7各30/10样本涉及6个材料节点，逐样本相对M00完全零增量后，不阻断刚性筛查。\n'
        f'执行状态：{state["point_execution"]}\n'
        f'报告位置{ANALYSIS}；results_analysis综合图文/CSV/JSON；嵌套structure/results_analysis说明本算例输入与包络分项。其余历史DOE/Knee/Fluent/回代成果本次未参与。\n'
        f'累计原生调用{state["external_calls"]}。Gemini独立验收待完成；阶段3B的CBAERO/6DOF未运行。\n')
    for root in (OUTPUT,EXTERNAL):
        (root/'任务说明.txt').write_text(text,encoding='utf-8')
    (ANALYSIS/'文件说明.txt').write_text(
        'precheck_summary.json/precheck_report.md/fig_precheck_extreme_corners.png：修正后的M09/M02_m25极值预检，300DPI。\n'
        'geometry_9pt_summary.json/geometry_9pt_report.md/geometry_9pt_mass_inertia.csv/fig_geometry_9pt_overview.png：实际完成后生成的十点几何、质量、质心m及FRD惯量kg·m²和增量，300DPI。\n'
        'analysis_summary.json：本阶段实际状态、调用数、排除证据及待独立验收状态。reference_element_masses.npz：冻结BDF逐EID质量输入，不补差。\n'
        'order_comparison.json：历史本任务M09两种顺序实测差0m。M02_m40_0_m30排除证据保留在两份摘要/报告，不属有效九点。\n',encoding='utf-8')
    (EXTERNAL/'results_analysis').mkdir(exist_ok=True)
    (EXTERNAL/'results_analysis/文件说明.txt').write_text('各点目录保存原生Sculptor及锁定结构；综合分析唯一位于'+str(ANALYSIS)+'。M02_m40_0_m30为排除证据，M00_ref为只读来源工作副本。\n',encoding='utf-8')


def run_stage(stage, run):
    config, inputs = check_inputs()
    if not run:
        return dict(status='PREPARED_NOT_RUN',stage=stage,inputs=inputs,points=points_table(),
                    external_calls=dict(Sculptor=0,CBAERO=0,Nastran=0,Pointwise=0,Fluent=0,SSH=0))
    before = source_snapshot()
    OUTPUT.mkdir(exist_ok=True); EXTERNAL.mkdir(exist_ok=True)
    prepath = ANALYSIS/'precheck_summary.json'
    previous = read_json(prepath) if prepath.exists() else {}
    if stage=='geometry' and previous.get('status')!='PRECHECK_PASS':
        raise ValueError('必须先完成修正后的 PRECHECK_PASS 才能执行阶段3A全九点')
    gpath = ANALYSIS/'geometry_9pt_summary.json'
    prior_geo = read_json(gpath) if gpath.exists() else {}
    calls = max((previous.get('external_calls',{}),prior_geo.get('external_calls',{})),
                key=lambda c:c.get('Sculptor',0))
    calls = dict(calls) if calls else dict(Sculptor=0,CBAERO=0,Nastran=0,Pointwise=0,Fluent=0,SSH=0)
    state = dict(status=stage.upper()+'_RUNNING',stage=stage,inputs=inputs,points=points_table(),
        summary_filename='geometry_9pt_summary.json' if stage=='geometry' else 'precheck_summary.json',
        external_calls=calls,cases={},blocked_reasons=[],mapping_version='INVERSE_DEFORMED_CAGE_V2')
    if (ANALYSIS/'order_comparison.json').exists():
        state['order_comparison']=read_json(ANALYSIS/'order_comparison.json')
    zero=read_native_msh(ZERO/(ZERO.name+'.msh')); ref=read_native_msh(REFERENCE/'MA37B_Base_Knee.msh')
    meshes={'M00_ref':ref}
    field=load_fields(points_table()[-1])
    reference,masses,baseline,state['reference_material_mass']=prepare_reference(field.body)
    state['cases']['M00_ref'],comparison=prepare_baseline(reference,baseline,config)
    state['excluded_evidence']=(previous['excluded_evidence'] if stage=='geometry' else excluded_evidence(reference))
    selected=points_table()[1:] if stage=='geometry' else [next(p for p in points_table() if p['name']==n) for n in EXTREMES]
    pending=[]
    for point in selected:
        name=point['name']
        mesh=native_geometry(point,EXTERNAL/name,state); meshes[name]=mesh
        if stage=='geometry' and name in previous['cases'] and previous['cases'][name].get('status')=='PASS':
            case=dict(previous['cases'][name]); case['structure_reuse']='VERIFIED_PRECHECK_RESULT'
            if case.get('mapping_version')!='INVERSE_DEFORMED_CAGE_V2':
                raise ValueError('预检结构映射版本不一致')
            bdf=EXTERNAL/name/'structure/main_sol103.bdf'
            if not bdf.exists() or bdf.stat().st_mtime_ns != case['containment']['full_check']['input_mtime_ns']:
                raise ValueError('预检结构输入时间关系失效，不能复用：'+name)
            state['cases'][name]=case
            write_json(ANALYSIS/state['summary_filename'],state)
            continue
        field=load_fields(point)
        case=dict(surface=surface_check(mesh,ref),hinges=hinge_check(mesh,ref),mapping=field_check(field,zero,mesh),
                  oriented_area=oriented_area_check(field,zero,mesh),parameters=point['parameters'],mapping_version=state['mapping_version'])
        state['cases'][name]=case
        if all(case[k]['status']=='PASS' for k in ('surface','mapping','oriented_area')):
            pending.append((point,case))
        else:
            state['blocked_reasons'].append(name+': 几何质量检查未通过')
        write_json(ANALYSIS/state['summary_filename'],state)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(_structure_worker,p,c,baseline,comparison):p['name'] for p,c in pending}
        for future in as_completed(futures):
            name=futures[future]
            try:
                state['cases'][name]=future.result()
            except Exception as error:
                state['cases'][name]['structure_error']=str(error)
                state['blocked_reasons'].append(name+': '+str(error))
            write_json(ANALYSIS/state['summary_filename'],state)
            print('STRUCTURE_CHECK_FINISHED '+name,flush=True)
    state['source_protection']=dict(status='PASS' if before==source_snapshot() else 'FAIL',checked_files=len(before),
                                   method='IN_MEMORY_SIZE_AND_MTIME_BEFORE_AFTER')
    finalize_state(state)
    write_outputs(state,meshes)
    return state


def run_precheck(run):
    return run_stage('precheck',run)


def run_geometry(run):
    return run_stage('geometry',run)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', required=True, choices=('precheck', 'geometry', 'cbaero', 'evaluate'),
                        help='precheck极值预检、geometry阶段3A；cbaero本机气动；evaluate本机MATLAB')
    parser.add_argument('--run', action='store_true', help='按阶段调用本机Sculptor 3.8/CBAERO 6.0.5/MATLAB')
    parser.add_argument('--resume', action='store_true', help='仅cbaero/evaluate：重新核验并复用正常产物，失败现场不覆盖')
    parser.add_argument('--postprocess-only', action='store_true', help='仅cbaero：只读原生结果并提取，缺项报错，不补算')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.stage not in ('cbaero', 'evaluate'):
        parser.error('--resume仅用于cbaero/evaluate')
    if args.postprocess_only and (args.stage != 'cbaero' or args.run):
        parser.error('--postprocess-only仅用于cbaero且与--run互斥')
    if args.stage in ('cbaero', 'evaluate'):
        from DOE_Calcu_process.ma37b_morph_cbaero import run_cbaero_stage, run_evaluate_stage
        state = (run_cbaero_stage(args.run, args.resume, args.postprocess_only) if args.stage == 'cbaero'
                 else run_evaluate_stage(args.run, args.resume))
        print(state['status'], flush=True)
        return 1 if 'BLOCKED' in state['status'] or 'FAILED' in state['status'] else 0
    state = (run_precheck if args.stage == 'precheck' else run_geometry)(args.run)
    print(state['status'], flush=True)
    return 1 if 'BLOCKED' in state['status'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
