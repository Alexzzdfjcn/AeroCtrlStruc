"""Chapter 5 density-integrated MA37B structure and free-free SOL103 basis.

No arguments prepare only. --run permits SOL103; --postprocess-only reads
existing decks/results without preparation, cleanup, or solver submission.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.runner import run_nastran
from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
from Nastran.skinless_model import mass_properties as material_mass_properties
from Nastran.skinless_model import relative_motion_audit, validate_dependencies
from Nastran.sol103_shell_wingbox import rigid_residuals
from Nastran.structure_native import _op2, native_mass_properties_f06
from Nastran.structure_sections import _closest_on_triangle


WORKSPACE = Path(__file__).resolve().parents[1]
VARIANTS = {'E05': .5, 'E10': 1.}
T_FRD = np.diag([-1., 1., -1.])
LIMITS = dict(mass_relative=1e-5, inertia_relative=1e-3, mathematical_relative=1e-12,
              frequency_ratio_relative=1e-4, mac_min=.9999,
              parity_min=.95, lifting_surface_amplitude_min=.05, mirror_area_min=.95, mirror_gap_m=.005,
              rigid_fit=1e-4, rigid_spectral_ratio=.01)
INERTIA_EXPLANATION = ('解析体积积分包含梁截面转动惯量及壳厚t²/12项；本轮独立复核确认，'
    'MSC Nastran CTRIA3/CBEAM耦合质量未计入这些截面/厚度转动惯量项，因此保留原生与解析惯量的精确差异。')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bdf_fields_equal(a, b):
    if isinstance(a, (list, tuple, np.ndarray)):
        return len(a)==len(b) and all(bdf_fields_equal(x,y) for x,y in zip(a,b))
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        # pyNastran D-format uses 10 significant digits for negative values, 11 for positive values.
        return a is not None and b is not None and math.isclose(a,b,rel_tol=5.1e-10,abs_tol=1e-14)
    return a == b


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=WORKSPACE/'project_config_ch5_unpowered_ase.json',
                   help='JSON configuration; relative paths inside JSON resolve against its directory.')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--run', action='store_true', help='Submit necessary SOL103 cases, then verify.')
    group.add_argument('--postprocess-only', action='store_true', help='Read and verify existing results only.')
    return p


def load_config(path):
    path = Path(path).resolve()
    c = json.loads(path.read_text(encoding='utf-8'))
    for key in ('source_bdf', 'reference_csv', 'output_dir', 'nastran_executable', 'scratch_root'):
        value = Path(c[key])
        c[key] = value.resolve() if value.is_absolute() else (path.parent/value).resolve()
    require(c['output_dir'] == WORKSPACE/'output/MA37B_Base_Knee_Ch5_Unpowered_ASE',
            'Only the authorized fixed Stage 1 output directory may be written.')
    require(c['smp'] > 0 and c['timeout_seconds'] > 0, 'smp and timeout_seconds must be positive.')
    require(c['mass_mount'] == dict(mass_kg=4000., position_basic_m=[8.839, 0., 0.]),
            'Stage 1 requires the authorized 4000 kg BASIC (8.839,0,0) mount.')
    c['config_path'] = str(path)
    return c


def write_changed(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding='utf-8') != content:
        path.write_text(content, encoding='utf-8', newline='\n')


def write_json(path, value):
    write_changed(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}.')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_changed(path, '\ufeff'+stream.getvalue())


def add_point_mass(properties, mass, point):
    m0, c0 = properties['mass_kg'], np.asarray(properties['cg_m'])
    inertia = np.asarray(properties['inertia_cg_kg_m2'])
    point = np.asarray(point)
    center = (m0*c0+mass*point)/(m0+mass)
    for value, delta in ((m0, c0-center), (mass, point-center)):
        inertia = inertia+value*(delta.dot(delta)*np.eye(3)-np.outer(delta, delta))
    return dict(mass_kg=m0+mass, cg_m=center.tolist(), inertia_cg_kg_m2=inertia.tolist())


def centroid_mass_properties(model):
    """Reproduce Chapter 3 pyNastran centroid-lumped material mass convention."""
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
    model.cross_reference()
    mass, cg, values = mass_properties(model)
    xx, yy, zz, xy, xz, yz = values
    result = dict(mass_kg=float(mass), cg_m=cg.tolist(),
                  inertia_cg_kg_m2=[[xx, -xy, -xz], [-xy, yy, -yz], [-xz, -yz, zz]])
    model.uncross_reference()
    return result


def reference_properties(path, x_ns):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if abs(float(r['x_ns_m'])-x_ns) < 1e-9]
    require(bool(rows), f'No x_ns={x_ns} reference row.')
    keys = ['mass_kg', 'cg_basic_x_m', 'cg_basic_y_m', 'cg_basic_z_m',
            'Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2']
    values = np.asarray([[float(r[k]) for k in keys] for r in rows])
    require(np.allclose(values, values[0], rtol=1e-12, atol=1e-12), 'Reference hardware differs between Mach rows.')
    m, x, y, z, xx, yy, zz, xy, xz, yz = values[0]
    body = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    return dict(mass_kg=m, cg_m=[x, y, z], inertia_cg_kg_m2=(T_FRD@body@T_FRD.T).tolist())


def compare_mass(actual, expected, *, mathematical=False):
    checks = {}
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        require(np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite mass property.')
        delta = np.abs(a-b)
        relative = delta/np.maximum(np.abs(b), 1e-12)
        checks[key] = dict(actual=a.tolist(), reference=b.tolist(), absolute_error=delta.tolist(),
                           signed_error=(a-b).tolist(), signed_relative_error=((a-b)/np.maximum(np.abs(b),1e-12)).tolist(),
                           component_relative_error=relative.tolist(), max_relative_error=float(relative.max()),
                           norm_relative_error=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12)))
        item = checks[key]
        if mathematical:
            item.update(criterion='MAX_COMPONENT_RELATIVE_ERROR', limit=LIMITS['mathematical_relative'],
                        status='PASS' if item['max_relative_error']<LIMITS['mathematical_relative'] else 'FAIL')
        elif key == 'inertia_cg_kg_m2':
            diagonal = np.diag(relative)
            item.update(criterion='FROBENIUS_AND_PRINCIPAL_DIAGONAL_RELATIVE_ERROR',
                        diagonal_relative_error=diagonal.tolist(), max_diagonal_relative_error=float(diagonal.max()),
                        limit=LIMITS['inertia_relative'],
                        status='PASS' if item['norm_relative_error']<LIMITS['inertia_relative']
                        and diagonal.max()<LIMITS['inertia_relative'] else 'FAIL')
        else:
            item.update(criterion='MAX_COMPONENT_RELATIVE_ERROR', limit=LIMITS['mass_relative'],
                        status='PASS' if item['max_relative_error']<LIMITS['mass_relative'] else 'FAIL')
    result = dict(status='PASS' if all(v['status']=='PASS' for v in checks.values()) else 'FAIL',
                  comparison='CHAPTER3_ANALYTICAL_STEINER' if mathematical else 'NATIVE_F06_TO_ANALYTICAL_VOLUME',
                  limit=LIMITS['mathematical_relative'] if mathematical else LIMITS['mass_relative'], quantities=checks)
    if not mathematical:
        result.update(inertia_limit=LIMITS['inertia_relative'], physical_explanation=INERTIA_EXPLANATION,
                      stage2_3_consistency=dict(status='NOT_RUN', reference='NATIVE_INERTIA_TENSOR_AND_SOL145_MHH',
                                               relative_limit=1e-6))
    return result


def frame_rings(model, pids):
    rings = defaultdict(set)
    for e in model.elements.values():
        if e.type != 'CBEAM' or e.pid not in pids:
            continue
        xyz = np.array([model.nodes[n].xyz for n in e.node_ids])
        if np.ptp(xyz[:, 0]) < 1e-5:
            rings[round(float(xyz[:, 0].mean()), 4)].update(e.node_ids)
    return rings


def mount_mass(model, mount):
    require(all(r.type == 'RBE3' and not r.Gmi for r in model.rigid_elements.values()),
            'Stage 1 requires audited default RBE3 dependent sets.')
    validate_dependencies(model)
    refs = {r.refgrid for r in model.rigid_elements.values()}
    rings = frame_rings(model, {13000005, 13000007})
    choices, skipped = [], []
    point = np.array(mount['position_basic_m'])
    for x, nodes in sorted(rings.items(), key=lambda item: abs(item[0]-point[0])):
        support = sorted(nodes-refs)
        if len(support) < 3:
            skipped.append(dict(x_m=x, independent_nodes=len(support), total_nodes=len(nodes)))
            continue
        xyz = np.array([model.nodes[n].xyz for n in support])
        design, _ = rigid_patch_matrix(xyz, point)
        if np.linalg.matrix_rank(design) != 6:
            continue
        # Retain both sides and upper/lower frame arcs, not a small one-sided patch.
        if not (xyz[:, 1].min() < 0 < xyz[:, 1].max() and xyz[:, 2].min() < 0 < xyz[:, 2].max()):
            continue
        choices.append((x, support, design))
        break
    require(bool(choices), 'No full-rank real fuselage frame ring with independent GRID supports.')
    x, support, design = choices[0]
    nid = max(model.nodes)+1
    eid = max([*model.elements, *model.rigid_elements, *model.masses], default=0)+1
    model.add_grid(nid, point)
    model.add_conm2(eid, nid, mount['mass_kg'], cid=0, X=[0., 0., 0.], I=[0.]*6)
    model.add_rbe3(eid+1, nid, '123456', [1.], ['123'], [support])
    validate_dependencies(model)
    require(nid not in refs and not set(support)&refs, 'Mass mount RBE3 has dependent supports.')
    singular = np.linalg.svd(design, compute_uv=False)
    residual = float(np.linalg.norm(np.linalg.pinv(design)@design-np.eye(6)))
    require(residual < 1e-10, 'Mass mount cannot reproduce six rigid motions.')
    return dict(grid_id=nid, conm2_id=eid, rbe3_id=eid+1, position_basic_m=point.tolist(),
                mass_kg=mount['mass_kg'], intrinsic_inertia_kg_m2=[0.]*6,
                support_frame_x_m=x, support_grid_ids=support, support_count=len(support),
                skipped_nearer_frames=skipped, patch_rank=6, condition_number=float(singular[0]/singular[-1]),
                rigid_reproduction_residual=residual, dependency_check='PASS')


def measurement_points(model):
    frames = frame_rings(model, {13000005})
    points = {}
    for name, target, bounds in [('imu_fwd', 7., (6., 8.)), ('imu_mid', 16.5, (16., 17.)),
                                  ('imu_aft', 24., (23., 25.))]:
        x = min(frames, key=lambda p: (0 if bounds[0] <= p <= bounds[1] else 1, abs(p-target)))
        ventral = [n for n in frames[x] if model.nodes[n].xyz[2] < 0]
        require(bool(ventral), f'{name} has no real ventral-keel frame node.')
        nid = min(ventral, key=lambda n: (abs(model.nodes[n].xyz[1]), model.nodes[n].xyz[2], n))
        xyz = model.nodes[nid].xyz
        require(abs(xyz[1]) < .01, f'{name} is not near the fuselage centerline.')
        points[name] = dict(grid_id=nid, xyz_basic_m=xyz.tolist(),
                            xyz_frd_from_basic_origin_m=(T_FRD@xyz).tolist(), main_frame_x_m=x,
                            structural_line='VENTRAL_KEEL', requested_x_range_m=list(bounds),
                            inside_requested_x_range=bool(bounds[0]<=xyz[0]<=bounds[1]))
    for side, inner_pid, outer_pid in [('left', 6, 4), ('right', 10, 8)]:
        by_pid = {pid: {n for e in model.elements.values() if e.type=='CTRIA3' and e.pid==pid
                       for n in e.node_ids} for pid in (inner_pid,outer_pid)}
        tip = max(by_pid[inner_pid]|by_pid[outer_pid], key=lambda n: (abs(model.nodes[n].xyz[1]), -n))
        ymin = min(abs(model.nodes[n].xyz[1]) for n in by_pid[inner_pid])
        roots = [n for n in by_pid[inner_pid] if abs(abs(model.nodes[n].xyz[1])-ymin) < 1e-5]
        root = min(roots, key=lambda n: np.linalg.norm(model.nodes[n].xyz[[0, 2]]-model.nodes[tip].xyz[[0, 2]]))
        for label, nid in [('wingtip', tip), ('wingroot', root)]:
            pid = inner_pid if label=='wingroot' else outer_pid if nid in by_pid[outer_pid] else inner_pid
            points[f'{side}_{label}'] = dict(grid_id=nid, xyz_basic_m=model.nodes[nid].xyz.tolist(), skin_pid=pid)
    return points


def prepare_case(model, directory, alpha):
    directory = Path(directory)
    for material in model.materials.values():
        require(material.type == 'MAT1' and np.isclose(material.nu, .33) and material.rho == 2700.,
                'Unexpected source material; no automatic material replacement allowed.')
        material.e = 70e9*alpha
        material.g = material.e/(2*(1+material.nu))
    model.params.clear()
    model.methods.clear()
    model.case_control_deck = None
    model.executive_control_lines = []
    model.system_command_lines = []
    model.sol = None
    model.punch = True
    stream = io.StringIO()
    model.write_bdf(stream, size=16, is_double=True, write_header=False, enddata=False, close=False)
    write_changed(directory/'structure.bdf', f'$ equivalent/thermal stiffness alpha_E={alpha:.2f}\n'+stream.getvalue())
    deck = ('SOL 103\nCEND\nTITLE = CH5 MA37B UNPOWERED FREE FREE\nECHO = NONE\nRESVEC = NO\n'
            'SUBCASE 1\n METHOD = 1\n DISPLACEMENT(PLOT) = ALL\nBEGIN BULK\n'
            'PARAM,COUPMASS,1\nPARAM,GRDPNT,0\nPARAM,POST,-1\n'
            "EIGRL,1,,,50,,,8.0,MASS\nINCLUDE 'structure.bdf'\nENDDATA\n")
    write_changed(directory/'main_sol103.bdf', deck)
    check = read_bdf_no_xref(directory/'main_sol103.bdf')
    check.validate()
    require(len(check.nodes) == len(model.nodes) and len(check.elements) == len(model.elements)
            and len(check.rigid_elements) == len(model.rigid_elements) and len(check.masses) == 1,
            'Deck readback topology mismatch.')
    for collection in ('nodes', 'elements', 'rigid_elements', 'properties', 'masses'):
        before, after = getattr(model, collection), getattr(check, collection)
        require(before.keys()==after.keys() and all(bdf_fields_equal(card.raw_fields(),after[key].raw_fields())
                    for key,card in before.items()), f'{collection} fields changed during deck readback.')
    for material in check.materials.values():
        require(material.e == 70e9*alpha and np.isclose(material.g, material.e/(2*(1+material.nu)), rtol=1e-12)
                and material.nu == .33 and material.rho == 2700., 'MAT1 readback mismatch.')
    require(not(check.spcs or check.mpcs or check.suport or check.suport1 or check.loads), 'Deck is not free-free.')
    validate_dependencies(check)
    return check


def native_completion(directory):
    directory = Path(directory)
    stem = directory/'main_sol103'
    paths = [stem.with_suffix(s) for s in ('.f06', '.op2', '.log')]
    require(all(p.is_file() and p.stat().st_size for p in paths), f'Native outputs incomplete: {directory}')
    inputs = [directory/'structure.bdf', stem.with_suffix('.bdf')]
    require(min(p.stat().st_mtime for p in paths) >= max(p.stat().st_mtime for p in inputs),
            f'Native outputs predate their inputs: {directory}')
    f06, log = paths[0].read_text(errors='replace'), paths[2].read_text(errors='replace')
    require('END OF JOB' in f06 and 'FATAL MESSAGE' not in (f06+log).upper()
            and re.search(r'Analysis\s+complete\s+0\b', log, re.I), f'Native completion check failed: {directory}')
    return dict(status='PASS', end_of_job=True, fatal_message=False, analysis_complete=0,
                warnings=sorted(set(re.findall(r'\*\*\*[^\n]*WARNING MESSAGE[^\n]*', f06))))


def solve_case(c, name):
    directory = c['output_dir']/f'sol103_{name}'
    try:
        native_completion(directory)
        return dict(status='NATIVE_COMPLETED', reused=True)
    except ValueError:
        pass
    scratch = c['scratch_root']/f'sol103_{name}'
    scratch.mkdir(parents=True, exist_ok=True)
    solver = SimpleNamespace(nastran_executable=str(c['nastran_executable']), nastran_run_mode='in_place',
        nastran_command_args=[f'memory={c["memory"]}', f'smp={c["smp"]}', f'sdir={scratch}',
            'sysfield=mapio=no,report=yes,timing=yes', 'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'batch=no'],
        nastran_cleanup_previous_results=True, aerodynamic_source='none', nastran_output_subdir='diagnostics',
        nastran_timeout_seconds=c['timeout_seconds'])
    print(f'{name}: submitting SOL103, scratch={scratch}', flush=True)
    result = run_nastran(directory, solver, bdf_filename='main_sol103.bdf')
    require(result.returncode == 0, f'Solver return code {result.returncode}.')
    native_completion(directory)
    return dict(status='NATIVE_COMPLETED', reused=False, elapsed_seconds=result.elapsed_seconds)


def read_case(directory, expected, alpha=None):
    native = native_completion(directory)
    model = read_bdf_no_xref(Path(directory)/'main_sol103.bdf')
    model.validate()
    validate_dependencies(model)
    require(not(model.spcs or model.mpcs or model.suport or model.suport1 or model.loads
                or model.nsms or model.nsmadds), 'Prepared deck is not free-free / density integrated.')
    require(len(model.masses) == 1, 'Prepared deck must have one nonstructural point mass.')
    mass = next(iter(model.masses.values()))
    require(mass.type == 'CONM2' and mass.mass == 4000. and mass.cid == 0 and not np.any(mass.I)
            and not np.any(mass.X) and np.allclose(model.nodes[mass.nid].xyz, [8.839, 0., 0.], rtol=0, atol=1e-12),
            'Prepared mass mount differs from the authorized definition.')
    mount_links = [r for r in model.rigid_elements.values() if r.refgrid == mass.nid]
    refs = {r.refgrid for r in model.rigid_elements.values()}
    require(len(mount_links)==1 and str(mount_links[0].refc)=='123456'
            and all(str(comp)=='123' for comp in mount_links[0].comps)
            and not {n for group in mount_links[0].Gijs for n in group}&refs, 'Invalid mass-mount dependency.')
    require(all(model.params[key].values == [value] for key,value in [('COUPMASS',1),('GRDPNT',0),('POST',-1)])
            and model.methods[1].nd == 50 and model.methods[1].norm == 'MASS' and model.methods[1].shfscl == 8.,
            'Prepared SOL103 settings changed.')
    if alpha is not None:
        require(all(m.type=='MAT1' and m.e==70e9*alpha and m.nu==.33 and m.rho==2700.
                    and np.isclose(m.g,m.e/(2*(1+m.nu)),rtol=1e-12) for m in model.materials.values()),
                'Prepared MAT1 does not match the selected stiffness variant.')
    records = read_modal_eigenvalues_f06(Path(directory)/'main_sol103.f06')
    output = _op2(Path(directory)/'main_sol103.op2', ['eigenvectors', 'grid_point_weight'])
    require(len(output.eigenvectors) == 1, 'Missing/ambiguous OP2 eigenvector table.')
    table = next(iter(output.eigenvectors.values()))
    require(len(table.modes) == 50 and set(map(int, table.modes)) == set(records), 'Need exactly 50 matching native modes.')
    require(not np.iscomplexobj(table.data) and np.isfinite(table.data).all(), 'Invalid native mode shapes.')
    residuals, vectors = rigid_residuals(model, table)
    rows = []
    for i, mode in enumerate(table.modes):
        r = records[int(mode)].copy()
        require(abs(table.mode_cycles[i]-r['frequency_hz']) <= max(1e-8, 5e-6*abs(r['frequency_hz'])), 'F06/OP2 frequency mismatch.')
        require(abs(r['generalized_mass']-1.) < 1e-5, 'Native basis is not mass normalized.')
        r.update(classification='ELASTIC' if r['eigenvalue'] > 0 else 'NEGATIVE_ELASTIC_EIGENVALUE',
                 rigid_fit_residual=float(residuals[i]))
        rows.append(r)
    rigid = identify_physical_rigid_modes(rows, residuals, vectors)
    native_mass = native_mass_properties_f06(Path(directory)/'main_sol103.f06')
    native.update(modal_check=rigid, native_mass=native_mass, mass_comparison=compare_mass(native_mass, expected))
    native['rigid_modes'] = [r for r in rows if r['classification']=='RIGID_BODY']
    return model, table, rows, native


def mirror_correlations(model, table):
    """Reflect onto actual opposite skin facets, including nonmatching node meshes."""
    partner = {1:1, 2:2, 3:7, 7:3, 4:8, 8:4, 5:9, 9:5, 6:10, 10:6}
    by_pid, areas = defaultdict(list), defaultdict(lambda: defaultdict(float))
    lookup = {int(n): i for i,(n,kind) in enumerate(table.node_gridtype) if kind==1}
    for e in model.elements.values():
        if e.type == 'CTRIA3' and e.pid in partner:
            by_pid[e.pid].append(e)
            a,b,c = [model.nodes[n].xyz for n in e.node_ids]
            area = np.linalg.norm(np.cross(b-a,c-a))/2
            for n in e.node_ids:
                areas[e.pid][n] += area/3
    left, right, weights, shape_weights, geometry = [], [], [], [], []
    total_area = sum(sum(v.values()) for v in areas.values())
    for pid, opposite in partner.items():
        if not by_pid[pid] or not by_pid[opposite]:
            continue
        elements = by_pid[opposite]
        triangles = np.array([[model.nodes[n].xyz for n in e.node_ids] for e in elements])
        tree = cKDTree(triangles.mean(axis=1))
        nodes = sorted(areas[pid])
        reflected = np.array([model.nodes[n].xyz for n in nodes])*[1.,-1.,1.]
        _, candidates = tree.query(reflected, k=min(32,len(elements)))
        candidates = np.asarray(candidates).reshape(len(nodes),-1)
        accepted, gaps, accepted_gaps = 0, [], []
        for nid, point, choices in zip(nodes, reflected, candidates):
            closest, distance2 = _closest_on_triangle(point, triangles[choices])
            k = int(np.argmin(distance2))
            gap = float(np.sqrt(distance2[k]))
            gaps.append(gap)
            if gap > LIMITS['mirror_gap_m']:
                continue
            triangle = triangles[choices[k]]
            uv = np.linalg.lstsq((triangle[1:]-triangle[0]).T, closest[k]-triangle[0], rcond=None)[0]
            bary = np.clip([1-uv.sum(),*uv],0.,1.)
            bary /= bary.sum()
            left.append(lookup[nid])
            right.append([lookup[n] for n in elements[choices[k]].node_ids])
            weights.append(areas[pid][nid])
            shape_weights.append(bary)
            accepted_gaps.append(gap)
            accepted += 1
        geometry.append(dict(pid=pid, opposite_pid=opposite, source_nodes=len(nodes),
                             accepted_nodes=accepted, rejected_nodes=len(nodes)-accepted,
                             maximum_gap_m=max(gaps,default=0.),
                             maximum_accepted_gap_m=max(accepted_gaps,default=0.)))
    require(bool(left), 'No physical mirror-surface samples.')
    left, right, weights, bary = np.array(left), np.array(right), np.array(weights), np.array(shape_weights)
    correlations = []
    for offset, sign in [(0,np.array([1.,-1.,1.])),(3,np.array([-1.,1.,-1.]))]:
        a = np.asarray(table.data[:,left,offset:offset+3],dtype=float)
        b = np.sum(table.data[:,right,offset:offset+3]*bary[None,:,:,None],axis=2)*sign
        numerator = 2*np.sum(weights[None,:,None]*a*b,axis=(1,2))
        denominator = np.sum(weights[None,:,None]*(a*a+b*b),axis=(1,2))
        correlations.append(np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0))
    return *correlations, dict(method='AREA_WEIGHTED_REFLECTION_TO_ACTUAL_SKIN_TRIANGLES',
        matched_skin_area_fraction=float(weights.sum()/total_area), matching_tolerance_m=LIMITS['mirror_gap_m'],
        triangle_candidates=32, sample_count=len(left), components=geometry)


def select_basis_modes(rows):
    ordered = sorted((i for i,r in enumerate(rows) if r['classification']=='ELASTIC'),
                     key=lambda i: (rows[i]['frequency_hz'],rows[i]['mode']))
    selected = []
    for sign in (1.,-1.):
        selected.extend([i for i in ordered if sign*rows[i]['mirror_correlation']>=LIMITS['parity_min']
            and max(rows[i]['wing_max_amplitude_ratio'],rows[i]['tail_max_amplitude_ratio'])
            >=LIMITS['lifting_surface_amplitude_min']][:5])
    return selected


def analyze_pair(c, summary):
    expected = reference_properties(c['reference_csv'], c['mass_mount']['position_basic_m'][0])
    cases = {name: read_case(c['output_dir']/f'sol103_{name}', expected, alpha) for name,alpha in VARIANTS.items()}
    if summary['status']=='READING' or 'source_mass_volume_convention' not in summary:
        source = read_bdf_no_xref(c['source_bdf'])
        summary['source_mass_volume_convention'] = material_mass_properties(source)
        del source
    mounted = add_point_mass(summary['source_mass_volume_convention'], c['mass_mount']['mass_kg'],
                             c['mass_mount']['position_basic_m'])
    summary['mounted_mass_volume_convention'] = mounted
    summary['chapter3_mathematical_check'] = compare_mass(mounted, expected, mathematical=True)
    require(summary['chapter3_mathematical_check']['status']=='PASS', 'Strict Chapter 3 analytical/Steiner check failed.')
    model, t05, rows, native05 = cases['E05']
    _, t10, rows10, native10 = cases['E10']
    require(np.array_equal(t05.node_gridtype, t10.node_gridtype), 'E05/E10 OP2 GRID order mismatch.')
    elastic05 = [i for i, r in enumerate(rows) if r['classification'] == 'ELASTIC']
    elastic10 = [i for i, r in enumerate(rows10) if r['classification'] == 'ELASTIC']
    a = t05.data[elastic05, :, :3].reshape(len(elastic05), -1).astype(float)
    b = t10.data[elastic10, :, :3].reshape(len(elastic10), -1).astype(float)
    a /= np.linalg.norm(a, axis=1)[:, None]
    b /= np.linalg.norm(b, axis=1)[:, None]
    mac = np.clip((a@b.T)**2,0.,1.)
    ii, jj = linear_sum_assignment(-mac)
    mapping = {elastic05[i]: elastic10[j] for i, j in zip(ii, jj)}
    lookup = {int(n): i for i, (n, kind) in enumerate(t05.node_gridtype) if kind == 1}
    parity, parity_rot, mirror = mirror_correlations(model, t05)
    regions = {'fuselage': {2}, 'wing': {3, 4, 6, 7, 8, 10}, 'tail': {1, 5, 9}}
    region_indices = {key: [lookup[n] for n in {n for e in model.elements.values()
        if e.type == 'CTRIA3' and e.pid in pids for n in e.node_ids}] for key, pids in regions.items()}
    comparisons = []
    for i in elastic05:
        j = mapping[i]
        amplitude = np.linalg.norm(t05.data[i, :, :3], axis=1)
        r = rows[i]
        ratio = r['frequency_hz']/rows10[j]['frequency_hz']
        r.update(mirror_correlation=float(parity[i]), rotation_mirror_correlation=float(parity_rot[i]),
                 symmetry='S' if parity[i]>=LIMITS['parity_min'] else 'A' if parity[i]<=-LIMITS['parity_min'] else 'MIXED')
        for key, idx in region_indices.items():
            r[key+'_max_amplitude_ratio'] = float(amplitude[idx].max()/amplitude.max())
        lifting = max(r['wing_max_amplitude_ratio'],r['tail_max_amplitude_ratio'])
        comparisons.append(dict(native_mode_E05=r['mode'], native_mode_E10=rows10[j]['mode'],
            frequency_E05_hz=r['frequency_hz'], frequency_E10_hz=rows10[j]['frequency_hz'],
            ratio=ratio, ratio_relative_error=abs(ratio/np.sqrt(.5)-1), MAC=float(mac[elastic05.index(i), elastic10.index(j)]),
            symmetry=r['symmetry'], mirror_correlation=r['mirror_correlation'],
            rotation_mirror_correlation=r['rotation_mirror_correlation'],
            fuselage_max_amplitude_ratio=r['fuselage_max_amplitude_ratio'],
            wing_max_amplitude_ratio=r['wing_max_amplitude_ratio'], tail_max_amplitude_ratio=r['tail_max_amplitude_ratio'],
            lifting_surface_max_amplitude_ratio=lifting,
            basis_eligible=bool(lifting>=LIMITS['lifting_surface_amplitude_min'] and r['symmetry']!='MIXED'),
            selection_exclusion_reason='NONLIFTING_LOCAL_MODE' if lifting<LIMITS['lifting_surface_amplitude_min']
                else 'MIXED_PARITY' if r['symmetry']=='MIXED' else ''))
    selected = select_basis_modes(rows)
    count_ok = len(selected) == 10
    coverage_ok = mirror['matched_skin_area_fraction'] >= LIMITS['mirror_area_min']
    complete = count_ok and coverage_ok
    basis_status = 'PASS' if complete else 'CANDIDATE_5S5A_WITH_MIRROR_COVERAGE_LIMITATIONS' if count_ok else 'FAIL_INSUFFICIENT_5S5A'
    frequency_ok = all(r['ratio_relative_error']<LIMITS['frequency_ratio_relative'] and r['MAC']>LIMITS['mac_min'] for r in comparisons)
    accepted = complete and frequency_ok and all(native['modal_check']['status']=='PASS' and
        native['mass_comparison']['status']=='PASS' for native in (native05, native10))
    overall_status = 'PASS' if accepted else 'COMPLETED_WITH_ACCEPTANCE_FAILURES'
    labels = [f'S{i+1}' for i in range(min(5, sum(rows[k]['symmetry']=='S' for k in selected)))]+[
              f'A{i+1}' for i in range(min(5, sum(rows[k]['symmetry']=='A' for k in selected)))]
    selected_rows = []
    for label, i in zip(labels, selected):
        row = next(r for r in comparisons if r['native_mode_E05']==rows[i]['mode']).copy()
        row['basis_label'] = label
        selected_rows.append(row)
    points = measurement_points(model)
    slopes = []
    results = c['output_dir']/'results_analysis'
    for name, (_, table, all_rows, native) in cases.items():
        chosen = selected if name == 'E05' else [mapping[i] for i in selected]
        data = np.asarray(table.data[chosen], dtype=float)
        # The dominant physical translation has positive sign; E10 uses the E05 phase.
        for k, i in enumerate(selected):
            v = t05.data[i, :, :3].ravel()
            sign = 1. if v[np.argmax(np.abs(v))]>=0 else -1.
            if name == 'E10' and np.dot(t05.data[i, :, :3].ravel(), data[k, :, :3].ravel()) < 0:
                sign *= -1
            data[k] *= sign
        frd = data.copy()
        frd[:, :, :3] = data[:, :, :3]@T_FRD.T
        frd[:, :, 3:] = data[:, :, 3:]@T_FRD.T
        imus = ['imu_fwd', 'imu_mid', 'imu_aft']
        monitors = ['left_wingtip', 'left_wingroot', 'right_wingtip', 'right_wingroot']
        imu_idx = [lookup[points[n]['grid_id']] for n in imus]
        monitor_idx = [lookup[points[n]['grid_id']] for n in monitors]
        relative = []
        for side in ('left', 'right'):
            tip, root = [lookup[points[f'{side}_{part}']['grid_id']] for part in ('wingtip', 'wingroot')]
            arm = T_FRD@(np.asarray(points[f'{side}_wingtip']['xyz_basic_m'])-points[f'{side}_wingroot']['xyz_basic_m'])
            relative.append(frd[:, tip, :3]-frd[:, root, :3]-np.cross(frd[:, root, 3:], arm))
        ids = np.array([all_rows[i]['mode'] for i in chosen])
        savemat(results/f'modal_basis_{name}.mat', dict(
            variant=name, alpha_E=VARIANTS[name], mode_labels=np.array(labels, dtype=object),
            basis_selection_status=basis_status, stage1_status=overall_status,
            native_mass_reference_status=native['mass_comparison']['status'],
            mirror_geometry_status='PASS' if coverage_ok else 'INSUFFICIENT_COVERAGE',
            source_bdf=str(c['source_bdf']), source_op2=str(c['output_dir']/f'sol103_{name}/main_sol103.op2'),
            native_mode_ids=ids, frequencies_hz=np.array([all_rows[i]['frequency_hz'] for i in chosen]),
            omega_rad_s=2*np.pi*np.array([all_rows[i]['frequency_hz'] for i in chosen]),
            modal_mass=np.ones(len(chosen)), modal_damping=np.zeros(len(chosen)),
            N_modes=max(ids, default=0), native_modes=np.arange(1, max(ids, default=0)+1),
            grid_ids=table.node_gridtype[:, 0], xyz_basic_m=np.array([model.nodes[int(n)].xyz for n in table.node_gridtype[:, 0]]),
            phi_basic=data[:, :, :3], psi_basic=data[:, :, 3:], phi_frd=frd[:, :, :3], psi_frd=frd[:, :, 3:],
            T_basic_to_frd=T_FRD, imu_names=np.array(imus, dtype=object), imu_grid_ids=np.array([points[n]['grid_id'] for n in imus]),
            imu_xyz_basic_m=np.array([points[n]['xyz_basic_m'] for n in imus]),
            imu_phi_frd=frd[:, imu_idx, :3], imu_psi_frd=frd[:, imu_idx, 3:],
            monitor_names=np.array(monitors, dtype=object), monitor_grid_ids=np.array([points[n]['grid_id'] for n in monitors]),
            monitor_skin_pids=np.array([points[n]['skin_pid'] for n in monitors]),
            monitor_xyz_basic_m=np.array([points[n]['xyz_basic_m'] for n in monitors]),
            monitor_phi_frd=frd[:, monitor_idx, :3], monitor_psi_frd=frd[:, monitor_idx, 3:],
            wingtip_relative_phi_frd=np.stack(relative, axis=1),
            mass_kg=native['native_mass']['mass_kg'], cg_basic_m=native['native_mass']['cg_m'],
            inertia_cg_frd_kg_m2=T_FRD@native['native_mass']['inertia_cg_kg_m2']@T_FRD.T,
            normalization='Nastran MASS; positive dominant E05 translation; E10 phase aligned',
            array_order='mode, station_or_grid, component; phi/psi per mass-normalized generalized coordinate'), do_compression=True)
        for station, idx in zip(imus, imu_idx):
            for label, k, mode in zip(labels, range(len(chosen)), ids):
                phi, psi = frd[k, idx, :3], frd[k, idx, 3:]
                slopes.append(dict(variant=name, station=station, grid_id=points[station]['grid_id'],
                    x_basic_m=points[station]['xyz_basic_m'][0], y_basic_m=points[station]['xyz_basic_m'][1],
                    z_basic_m=points[station]['xyz_basic_m'][2], basis_label=label, native_mode=int(mode),
                    phi_x_frd=phi[0], phi_y_frd=phi[1], phi_z_frd=phi[2],
                    psi_x_frd=psi[0], psi_y_frd=psi[1], psi_z_frd=psi[2]))
    write_csv(results/'selected_modes_E05_E10.csv', selected_rows)
    write_csv(results/'imu_station_slopes.csv', slopes)
    write_csv(results/'all_elastic_modes_E05_E10.csv', comparisons)
    summary.update(cases={name:case[3] for name,case in cases.items()}, measurement_points=points,
        selected_modes=selected_rows, mirror_sampling=mirror, all_elastic_modes=comparisons,
        N_modes=max((r['native_mode_E05'] for r in selected_rows), default=0),
        frequency_mac_check='PASS' if frequency_ok else 'FAIL',
        basis_selection=basis_status,
        mirror_geometry_check='PASS' if coverage_ok else 'INSUFFICIENT_COVERAGE')
    summary['status'] = overall_status
    summary['failure_reasons'] = []
    for name,native in [('E05',native05),('E10',native10)]:
        if native['mass_comparison']['status']!='PASS':
            summary['failure_reasons'].append(f'{name}: native mass/CG or tensor-norm/diagonal inertia check failed.')
        if native['modal_check']['status']!='PASS':
            summary['failure_reasons'].append(f'{name}: physical rigid/elastic modal check failed.')
    if not frequency_ok:
        summary['failure_reasons'].append('Elastic frequency scaling / MAC check failed.')
    if not complete:
        summary['failure_reasons'].append(summary['basis_selection'])


def write_documentation(c, summary):
    root, results = c['output_dir'], c['output_dir']/'results_analysis'
    text = f'''第五章 MA37B_Base_Knee 无动力 BTT-ASE：Stage 1
最终父级：{root}
主算例 sol103_E05（alpha_E=0.50，E=35 GPa）；对照 sol103_E10（alpha_E=1.00，E=70 GPa）。
网格：只读继承第三章锁定基准零舵偏原网格，不重划分。EIGRL 50 阶 MASS，SHFSCL=8.0；自由—自由。
当前状态：{summary['status']}。数值尺度见 results_analysis/structure_modal_summary.json 中 limits；原生完成与验收分列。
本次执行方式：{summary.get('execution_mode','UNKNOWN')}；本次求解器调用次数：{summary['solver_calls_this_invocation']}。
Round 1采用已有sol103_E05/E10原生输出，仅修订后处理与验收；本轮禁止生成/修改BDF及提交SOL103，使用--postprocess-only。
报告与使用说明：本文件；数值表、MAT 和摘要均在 results_analysis。

来源与依赖
{c['source_bdf']} → 初始挂重建模时两算例的 structure.bdf：继承全部节点、材料单元、几何、截面、偏置与原连接；新增独立GRID+4000kg CONM2+RBE3，仅E/G按alpha_E成比例变化。本轮只读复用这些已完成原生算例。
{c['reference_csv']} → 质量、BASIC质心及FRD质心惯量参考；只读取x_ns=8.839行，不复用第三章求解结果。
来源结构的 results_analysis/structural_property_roles.csv 与 mass_properties.json 仅用于核对属性角色、材料自重及质量定义。
sol103_E05/、sol103_E10/：各保留一份结构输入、main_sol103.bdf及原生F06/F04/log/OP2；后者为对照算例。
results_analysis/：父级综合比较和模态基底。其他历史目录本次未参与；Stage 2/3未执行。

入口与参数（无交互菜单）
Python：D:/anaconda3/envs/pyNastran/python.exe；工作目录为本worktree。
python -X utf8 -B -m Nastran.ch5_unpowered_ase_structure
无参数仅准备，退出0表示输入及回读检查通过，不表示已求解。
无参数准备及--run属于初始建模能力说明，可能更新输入；Round 1不使用这两种方式。
--config PATH：单值JSON路径，无别名；重复指定时最后值生效，不作多值累积；默认本worktree/project_config_ch5_unpowered_ase.json。
--run：布尔开关，默认false，重复仍为true；仅提交必要SOL103，已有输入一致且原生完整、时间关系有效的结果可只读复用，再重新验收。
--postprocess-only：布尔开关，默认false，重复仍为true；与--run互斥，在任何生成/清理/提交前分派；缺失或过期结果报失败，不补算。
-h/--help：显示解析器帮助并退出。无工况筛选、单算例选择、迭代或自动重试参数。两结构算例均参与；飞行工况不进入自由模态求解。
初始建模阶段实际求解（Round 1禁止执行）：python -X utf8 -B -m Nastran.ch5_unpowered_ase_structure --config project_config_ch5_unpowered_ase.json --run
仅检查/提取：python -X utf8 -B -m Nastran.ch5_unpowered_ase_structure --config project_config_ch5_unpowered_ase.json --postprocess-only
退出码：0为准备通过或全部验收通过；1为运行/读取/验收失败；2为CLI解析错误。

JSON全部设置与路径规则
source_bdf、reference_csv：必填单字符串，只读输入路径；默认值见本任务来源段。
output_dir：必填字符串，限定本worktree/output/MA37B_Base_Knee_Ch5_Unpowered_ASE。
nastran_executable：必填单字符串，默认{c['nastran_executable']}。
scratch_root：必填单字符串，默认{c['scratch_root']}；按sol103_E05与sol103_E10隔离，只供求解器工作文件，不作为结果来源。
memory：必填MSC内存字符串，默认16gb；smp：必填正整数，默认8；timeout_seconds：必填正数，单位s，默认14400。
mass_mount.mass_kg：必填数值kg，固定4000；mass_mount.position_basic_m：必填三个数值m，固定[8.839,0,0]，不接受改变。
flight_conditions：共享工况对象列表，每项mach、height_km、n_z为数值（无量纲、km、无量纲），默认Ma0.6/1.4/4/8/12对应5/13/29/44/52km及1/1/1/0.89/0.75；Stage1不消费此列表。
shared_model：共享元数据；thrust_N=0，inputs=[delta_e,delta_a]，default_imu=imu_fwd，trajectory_point_frozen=true；Stage1无推力或气动求解。
各JSON字段均无省略默认，不使用环境变量覆盖；JSON中相对路径相对于JSON文件目录，--config相对路径相对于当前工作目录；命令行仅选择配置及运行方式。
固定模型设置：MAT1 E0=70GPa、nu=0.33、rho=2700；alpha_E=0.5/1.0；G=E/[2(1+nu)]；CONM2自身惯量0；COUPMASS=1、GRDPNT=0、POST=-1；50阶，SHFSCL=8.0。
固定求解设置：sysfield=mapio=no,report=yes,timing=yes及sysfield=SCR*(BUFFIO=YES,RAW=YES)，batch=no（等待完成，不弹交互窗）；未开放其他求解参数。
重复准备仅更新内容变化的输入；不建时间戳目录、不归档快照。输入改变后旧结果不通过时间检查；--run可在当前算例清理并替换同名受管理原生文件。失败后重试同一--run命令，已正常结束算例不重提。

方法、判据及解释边界
真实框节点按PID13000005主框/13000007次框筛选，环内去除所有原RBE3 REFGRID，选最近可保持6维刚体运动的上下/左右完整支持环。新参考GRID唯一，REFC=123456，Ci=123，不添加SPC/MPC或夹持。
IMU从主框实际节点选取；优先指定X区间内距目标最近框，再取z<0腹脊侧|y|最小节点；同中线处取最小z的外包络腹脊节点，避免混入隔板内部加强环。无区间内框时报告最近实际主框。三站位统一腹脊线，坐标和区间偏差见摘要。
左右翼尖分别从PID{{4,6}}和{{8,10}}真实蒙皮节点取最大|y|，覆盖外变构翼；翼根仍取内翼PID6/10最小|y|节点。摘要与MAT均记录实际监测点PID。
解析体积积分+挂重Steiner与第三章CSV逐分量相对误差严格小于1e-12；原生F06总质量及BASIC质心逐分量相对误差严格小于1e-5。
原生惯量采用Frobenius张量相对范数<1e-3且Ixx/Iyy/Izz各自主对角相对误差<1e-3；非对角量仍报告绝对、带符号及相对差异，不以微弱Iyz逐项相对误差判失败。
BASIC→FRD采用T=diag(-1,1,-1)，惯量按T I T^T转换；CSV非对角量已是FRD张量元素，不能再次按产品惯量取反。
原生总质量/质心/惯量从GRDPNT=0的F06原点6×6 MO矩阵恢复，报告打印精度；第三章CSV采用连续材料体积及梁截面/偏置积分，来源旧JSON的pyNastran质心集总惯量仅作差异说明，不替代CSV。
{INERTIA_EXPLANATION}
Stage 2/3将采用原生惯量张量，核对同轴系、同模态归一化下SOL145 MHH一致性至相对误差<1e-6；本轮状态NOT_RUN，不据本轮SOL103代替该验证。
物理刚体依平移拟合残差<1e-4、六维秩及刚体/弹性频率比<0.01识别，保留负近零原生特征值；其余须44阶正弹性，广义质量为1。
E05/E10全部44阶弹性以平移MAC最大一一匹配；频率比/sqrt(0.5)误差<1e-4且MAC>0.9999。
蒙皮面积加权Y平移镜像相关系数>=0.95为S、<=-0.95为A，同时保存转动镜像相关系数；通过对侧真实三角形插值处理不对应节点，每点搜索最近32个三角形，投影间隙<=5mm，覆盖蒙皮面积>=95%。
先要求max(wing_max_amplitude_ratio,tail_max_amplitude_ratio)>=0.05，排除无升力面参与的纯机身/尾端隔板局部模态，再按频率取最低5S+5A；不混合或人为对称化。全部44阶仍登记在CSV，附升力面幅值及排除原因；幅值占比不是能量占比。
几何摘要按PID记录全部投影的最大实际间隙、接受样本最大间隙和拒绝节点数，不隐藏超过5mm的未匹配区域。
MAT振型为MASS归一化，每列广义坐标的物理量按数组维度mode,grid/station,component存储；非实际振幅。E05最大平移分量取正、E10对齐相位。
翼尖相对位移恢复矩阵：phi_tip-phi_root-psi_root×(r_tip-r_root)，扣除翼根平移及转动参考运动；仅含所选弹性模态，不含六阶刚体。
E05为等效/热致刚度折减假设；没有温度场、热预应力、气动或闭环计算，不能据此宣称颤振或ASE稳定。
'''
    if summary.get('failure_reasons'):
        text += '\n本次未通过项：\n'+'\n'.join(summary['failure_reasons'])+'\n'
    if summary.get('cases') and summary.get('selected_modes'):
        text += '\n本次结果：\n'
        for name,native in summary['cases'].items():
            text += f"{name} 原生={native['status']}，模态检查={native['modal_check']}，质量/惯量对比={native['mass_comparison']['status']}。\n"
            q = native['mass_comparison']['quantities']
            inertia = q['inertia_cg_kg_m2']
            text += f"质量相对误差={q['mass_kg']['max_relative_error']:.12e}，质心最大相对误差={q['cg_m']['max_relative_error']:.12e}，惯量Frobenius相对误差={inertia['norm_relative_error']:.12e}。\n"
            for i,label in enumerate(('Ixx','Iyy','Izz')):
                text += f"{label}：原生={inertia['actual'][i][i]:.12g}，解析={inertia['reference'][i][i]:.12g} kg·m²，带符号相对偏差={inertia['signed_relative_error'][i][i]:.12e}。\n"
        math_error = max(q['max_relative_error'] for q in summary['chapter3_mathematical_check']['quantities'].values())
        text += f"第三章解析体积积分+Steiner严格核验：{summary['chapter3_mathematical_check']['status']}，最大逐分量相对误差={math_error:.12e}，判据<1e-12。\n"
        text += f"5S+5A选取状态={summary['basis_selection']}，N_modes={summary['N_modes']}，镜像覆盖={summary['mirror_sampling']['matched_skin_area_fraction']:.6%}。\n"
        for row in summary['selected_modes']:
            text += f"{row['basis_label']}：原生{row['native_mode_E05']}，E05={row['frequency_E05_hz']}Hz，E10={row['frequency_E10_hz']}Hz，镜像相关={row['mirror_correlation']:.8f}。\n"
        text += 'MAT的basis_selection_status与实际选中状态同步；stage1_status记录整体验收，转动镜像相关另列CSV。\n'
        for component in summary['mirror_sampling']['components']:
            text += f"PID{component['pid']}→PID{component['opposite_pid']}：接受{component['accepted_nodes']}/{component['source_nodes']}节点，最大实际间隙={component['maximum_gap_m']:.9g}m，最大接受间隙={component['maximum_accepted_gap_m']:.9g}m。\n"
    write_changed(root/'任务说明.txt', text)
    write_changed(results/'文件说明.txt', '''本目录对应第五章挂重结构Stage1，SI单位。
structure_modal_summary.json：状态、来源、挂重连接、原生完成、刚体秩、质量误差、镜像分类、测点与判据。
analysis_summary.json：同一最终状态与简短失败原因，供固定目录工具读取。
selected_modes_E05_E10.csv：选中5S+5A的原生编号、Hz频率、频率比、MAC、镜像相关及各部件最大幅值/全模型最大幅值（非能量占比）。
all_elastic_modes_E05_E10.csv：全部44阶弹性的相同对比，另列升力面最大幅值占比、基底资格与排除原因，不隐藏局部尾板或混合模态。
imu_station_slopes.csv：三站位、两刚度的平移phi及转动psi，FRD体轴，MASS归一化单位广义坐标下值。
modal_basis_E05.mat、modal_basis_E10.mat：网格、5S+5A完整振型及腹脊IMU/真实外翼尖/内翼根部恢复矩阵，monitor_skin_pids记录实际PID；mode×point×component，phi为m/广义坐标、psi为rad/广义坐标。数组、归一化、basis_selection_status及stage1_status在MAT内。
MAT及CSV在原生可读时导出，但不替代JSON验收状态；JSON非PASS时不得标记为已通过的后续ASE基底。
''')


def execute(c, *, run=False, postprocess_only=False):
    root = c['output_dir']
    results = root/'results_analysis'
    results.mkdir(parents=True, exist_ok=True)
    summary = dict(status='READING' if postprocess_only else 'PREPARING', config_path=c['config_path'],
                   execution_mode='POSTPROCESS_ONLY' if postprocess_only else 'RUN' if run else 'PREPARE_ONLY',
                   source_bdf=str(c['source_bdf']), reference_csv=str(c['reference_csv']),
                   limits=LIMITS, solver_calls_this_invocation=0, cases={})
    if postprocess_only and (results/'structure_modal_summary.json').is_file():
        old = json.loads((results/'structure_modal_summary.json').read_text(encoding='utf-8'))
        for key in ('mount', 'source_mass_centroid_convention', 'source_mass_volume_convention',
                    'mounted_mass_volume_convention', 'chapter3_mathematical_check', 'component_motion'):
            if key in old:
                summary[key] = old[key]
    write_json(results/'analysis_summary.json', dict(status=summary['status'], solver_calls_this_invocation=0))
    try:
        if not postprocess_only:
            print('Reading locked source and validating density mass / connections.', flush=True)
            model = read_bdf_no_xref(c['source_bdf'])
            require(not(model.masses or model.nsms or model.nsmadds or model.spcs or model.mpcs or model.suport
                        or model.suport1 or model.loads), 'Source must be an unloaded, density-only free structure.')
            require(all(not np.any(np.asarray(getattr(p, 'nsm', 0.))) for p in model.properties.values()), 'Source has property NSM.')
            require(all(n.cp == n.cd == 0 and not n.ps for n in model.nodes.values()), 'Expected unconstrained BASIC GRID.')
            require(all(m.e == 70e9 for m in model.materials.values()), 'Source E0 differs from 70 GPa.')
            summary['source_mass_centroid_convention'] = centroid_mass_properties(model)
            source_mass = material_mass_properties(model)
            require(abs(source_mass['mass_kg']/31535.26710577486-1)<1e-8, 'Source bare material mass mismatch.')
            summary['source_mass_volume_convention'] = source_mass
            mounted = add_point_mass(source_mass, c['mass_mount']['mass_kg'], c['mass_mount']['position_basic_m'])
            summary['mounted_mass_volume_convention'] = mounted
            summary['chapter3_mathematical_check'] = compare_mass(mounted, reference_properties(c['reference_csv'], 8.839), mathematical=True)
            require(summary['chapter3_mathematical_check']['status']=='PASS', 'Steiner/FRD reference mathematics mismatch.')
            summary['component_motion'] = relative_motion_audit(model)
            require(summary['component_motion']['status']=='PASS', 'Source component motion is not exactly six-dimensional.')
            summary['mount'] = mount_mass(model, c['mass_mount'])
            summary['measurement_points'] = measurement_points(model)
            for name, alpha in VARIANTS.items():
                print(f'{name}: preparing and reading back deck.', flush=True)
                prepare_case(model, root/f'sol103_{name}', alpha)
                summary['cases'][name] = dict(status='PREPARED_NOT_RUN', alpha_E=alpha)
            summary['status'] = 'PREPARED_NOT_RUN'
            write_json(results/'structure_modal_summary.json', summary)
        if run:
            summary['status'] = 'SOLVING'
            for name in VARIANTS:
                summary['cases'][name]['status'] = 'RUNNING_OR_CHECKING_REUSE'
                write_json(results/'structure_modal_summary.json', summary)
                job = solve_case(c, name)
                summary['cases'][name].update(job)
                summary['solver_calls_this_invocation'] += int(not job['reused'])
                write_json(results/'structure_modal_summary.json', summary)
        if run or postprocess_only:
            analyze_pair(c, summary)
    except Exception as exc:
        summary.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
    write_json(results/'structure_modal_summary.json', summary)
    write_json(results/'analysis_summary.json', dict(status=summary['status'], error=summary.get('error'),
        failure_reasons=summary.get('failure_reasons',[]),
        solver_calls_this_invocation=summary['solver_calls_this_invocation'],
        summary='structure_modal_summary.json', stage2_3='NOT_RUN'))
    write_documentation(c, summary)
    print(f"Stage 1: {summary['status']}"+(' '+summary['error'] if summary.get('error') else ''), flush=True)
    return summary


def main(argv=None):
    args = parser().parse_args(argv)
    c = load_config(args.config)
    summary = execute(c, run=args.run, postprocess_only=args.postprocess_only)
    return 0 if summary['status'] in ('PREPARED_NOT_RUN', 'PASS') else 1


if __name__ == '__main__':
    raise SystemExit(main())
