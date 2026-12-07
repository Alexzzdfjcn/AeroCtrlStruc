"""第五章 Stage 2：双工况 ZONA51 导出、隔离盲检的 Roger 拟合及原生 PK。"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import block_diag, eig
from scipy.optimize import linear_sum_assignment
from pyNastran.op4.op4 import OP4
from pyNastran.op2.result_objects.matrix import Matrix

from config import ProjectConfig
from mesh.mesh_preprocess import prepare_surface_mesh
from project_io.surface_reader import read_surface_mesh
from project_io.cbaero_fem_reader import read_native_msh
from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.ch5_unpowered_ase_structure import (
    WORKSPACE, T_FRD, require, load_config as stage1_config, write_changed, write_json,
    write_csv, native_completion as stage1_completion,
)
from Nastran.flutter_speed import cache_key_scale
from Nastran.flutter_search import read_pk_modal_vectors_f06
from Nastran.locked_reference_ase import control_downwash
from Nastran.locked_reference_ase_analysis import roger_basis, fit_errors, rel
from Nastran.locked_reference_ase_realization import roger_realization, physical_coefficients
from Nastran.pynastran_adapter import read_bdf_no_xref, new_bulk_model, write_bulk_include
from Nastran.runner import run_nastran
from Nastran.structure_native import _op2, native_mass_properties_f06
from Nastran.wide_mach_native import read_matrices

MODE_IDS = np.array([7, 9, 12, 15, 22, 8, 10, 14, 16, 18])
EPOINT_IDS = [99000001, 99000002]
STATIC_SOURCE = 'EXTRAPOLATED_EVEN_LOW_K_REAL_AND_IMAG_OVER_K_FROM_1e-6_1e-5_1e-4'
BLOCKS = [('RR', slice(0, 6), slice(0, 6)), ('RE', slice(0, 6), slice(6, 16)),
          ('ER', slice(6, 16), slice(0, 6)), ('EE', slice(6, 16), slice(6, 16)),
          ('RC', slice(0, 6), slice(16, 18)), ('EC', slice(6, 16), slice(16, 18))]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=WORKSPACE/'project_config_ch5_unpowered_ase.json',
                   help='JSON；内部相对路径以配置所在目录为基准。')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true', help='准备、提交必要 SOL145、拟合并验证。')
    modes.add_argument('--postprocess-only', action='store_true', help='只读原生输入输出并重新验证；不准备或求解。')
    return p


def sampling(point):
    groups = [np.asarray(point[k], float) for k in ('train', 'holdout', 'final_blind')]
    all_k = np.sort(np.concatenate(groups))
    cache_key_scale(all_k)
    require(all(np.all(np.diff(k) > 0) for k in groups), 'Sampling groups must be sorted and unique.')
    require(all_k[-1] == point['k_max'], 'k_max differs from the prescribed table.')
    require(set([1e-6, 1e-5, 1e-4]) <= set(groups[0]), 'Static anchors must be training points.')
    require(set(point['base_check_k']) <= set(groups[0]) | set(groups[1]), 'Base check leaks blind data.')
    return all_k, {label: np.flatnonzero(np.isin(all_k, values))
                   for label, values in zip(('train', 'holdout', 'final_blind'), groups)}


def load_config(path):
    c = stage1_config(path)
    s = c['stage2_gaf_rfa']
    for key in ('surface_mesh', 'geometry_config', 'rigid_reference_csv', 'atmosphere_reference_mat'):
        p = Path(s[key]); s[key] = p.resolve() if p.is_absolute() else (Path(path).resolve().parent/p).resolve()
    s['control_meshes'] = {key: (Path(path).resolve().parent/val).resolve() for key, val in s['control_meshes'].items()}
    require(s['native_modes'] == 22 and np.array_equal(s['selected_native_mode_ids'], MODE_IDS), 'Stage 1 basis differs.')
    require(s['structural_damping_ratio'] == 0 and s['aero_subdivision'] == 4, 'Authorized zero damping / mesh factor differs.')
    require(c['memory'] == '16gb' and c['smp'] == 8, 'Authorized native memory/thread settings differ.')
    require(s.get('memory', c['memory']) in ('8gb', '16gb'), 'Stage 2 memory must be 8gb or 16gb.')
    require(c['scratch_root'].drive.lower() != 'c:', 'scratch_root must stay off C: drive.')
    require(s.get('timeout_seconds', c['timeout_seconds']) > 0, 'Stage 2 timeout_seconds must be positive.')
    require([(p['name'], p['mach'], p['altitude_m']) for p in s['conditions']] ==
            [('Ma1p4', 1.4, 13000.), ('Ma4p0', 4., 29000.)], 'Only the two authorized conditions are supported.')
    for p in s['conditions']:
        sampling(p)
        counts = p.get('roger_lag_counts', s['roger_lag_counts'])
        require(counts == sorted(set(counts)) and all(n in (12, 16, 20, 24) for n in counts), 'Invalid predeclared lag counts.')
    return c


def reference_points(c):
    s = c['stage2_gaf_rfa']
    with s['rigid_reference_csv'].open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['case'] == 'M00_ref']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        records = loadmat(s['atmosphere_reference_mat'], simplify_cells=True, variable_names=['records'])['records']
    result = []
    for point in s['conditions']:
        matching = [r for r in rows if float(r['Ma']) == point['mach'] and 1000*float(r['H (km)']) == point['altitude_m']]
        require(bool(matching), 'Missing M00_ref condition.')
        refs = [{key: float(r[col]) for key, col in [('Sref', 'Sref (m2)'), ('Cref', 'Cref (m)'),
                 ('Bref', 'Bref (m)'), ('qbar', 'q (Pa)')]} for r in matching]
        require(all(r == refs[0] for r in refs), 'Ambiguous M00_ref reference values.')
        atmosphere = [r['P'] for r in records if r['P']['altitude0'] == point['altitude_m']
                      and abs(r['P']['speed0']/r['P']['soundSpeed']-point['mach']) < 1e-12]
        require(bool(atmosphere), 'Missing exact atmosphere in backsubstitution MAT.')
        exact = [{key: float(p[col]) for key, col in [('rho', 'rho'), ('speed', 'speed0'), ('soundSpeed', 'soundSpeed')]}
                 for p in atmosphere]
        require(all(r == exact[0] for r in exact), 'Ambiguous atmosphere reference.')
        p = dict(point, **refs[0], **exact[0])
        p['tau'] = p['Cref']/(2*p['speed'])
        p['q_consistency_relative_error'] = abs(.5*p['rho']*p['speed']**2/p['qbar']-1)
        require(p['q_consistency_relative_error'] < 1e-9, 'Exact rho/V/q references are inconsistent.')
        result.append(p)
    return result


def stage1_sources(c):
    root = c['output_dir']; result = root/'results_analysis'
    s = json.loads((result/'structure_modal_summary.json').read_text(encoding='utf-8'))
    require(s['status'] == 'PASS' and s['N_modes'] == 22, 'Stage 1 has not passed.')
    require([r['native_mode_E05'] for r in s['selected_modes']] == MODE_IDS.tolist(), 'Selected mode identities differ.')
    require(min(r['MAC'] for r in s['selected_modes']) >= .999999999999996, 'E05/E10 invariance is unverified.')
    for variant in ('E05', 'E10'):
        stage1_completion(root/f'sol103_{variant}')
    return s


def check_control_geometry(s, definitions):
    baseline = read_native_msh(s['surface_mesh']); checks = []
    for case, component, region, degrees in [('De_p15', 'elev', 4, 15.), ('De_m15', 'elev', 4, -15.),
                                            ('Da_p10', 'l_aileron', 6, 10.), ('Da_p10', 'r_aileron', 10, -10.)]:
        sample = read_native_msh(s['control_meshes'][case])
        require(np.array_equal(baseline.connectivity, sample.connectivity) and
                np.array_equal(baseline.region_ids, sample.region_ids), 'Source control topology changed.')
        ids = np.unique(baseline.connectivity[baseline.region_ids == region])-1
        x, y = baseline.xyz[ids], sample.xyz[ids]
        u, _, vh = np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
        rot = vh.T@u.T
        if np.linalg.det(rot) < 0:
            vh[-1] *= -1; rot = vh.T@u.T
        angle = np.arccos(np.clip((np.trace(rot)-1)/2, -1., 1.))
        axis = np.array([rot[2, 1]-rot[1, 2], rot[0, 2]-rot[2, 0], rot[1, 0]-rot[0, 1]])/(2*np.sin(angle))
        shift = y.mean(0)-rot@x.mean(0)
        error = float(np.max(np.linalg.norm(x@rot.T+shift-y, axis=1)))
        definition = next(d for d in definitions if d['component'] == component)
        declared = np.asarray(definition['axis_basic'])*np.sign(degrees)
        alignment = float(axis@declared)
        origin = np.asarray(definition['origin_basic_m'])
        hinge_error = float(np.linalg.norm(rot@origin+shift-origin))
        require(alignment > .99, 'Control axis/sign differs from the declared unit-rad input.')
        checks.append(dict(case=case, component=component, source_mesh=str(s['control_meshes'][case]),
            input_deg=degrees, fitted_angle_deg=float(np.rad2deg(angle)),
            fitted_angle_difference_deg=float(np.rad2deg(angle)-abs(degrees)), fitted_axis_basic=axis.tolist(),
            axis_alignment=alignment, maximum_rigid_fit_error_m=error, caero_hinge_motion_m=hinge_error,
            interpretation='CAERO_LINEAR_RIGID_CONTROL_APPROXIMATION' if component == 'elev' else 'SOURCE_RIGID_ROTATION_CONFIRMED'))
    return dict(status='SIGN_CONFIRMED_WITH_ELEVATOR_GEOMETRY_APPROXIMATION', rows=checks,
                downwash_control_point_chord_fraction=.95, units='unit rad', definitions=definitions)


def prepare_aero(c, points, source):
    s = c['stage2_gaf_rfa']; cfg = ProjectConfig.from_json(s['geometry_config'])
    cfg.input_mesh = str(s['surface_mesh'])
    cfg.fuselage_aerodynamics_enabled = cfg.caero2_enabled = cfg.caero_mesh_convergence_enabled = False
    cfg.aesurf_variables = []
    cfg.spline_enabled = True
    cfg.aeros_sref, cfg.aeros_cref, cfg.aeros_bref = (points[0][k] for k in ('Sref', 'Cref', 'Bref'))
    mesh = prepare_surface_mesh(read_surface_mesh(s['surface_mesh'], cfg.input_format), cfg, mesh_role='structural')
    structure = read_bdf_no_xref(c['output_dir']/'sol103_E05/main_sol103.bdf')
    gap = max(np.linalg.norm(np.asarray(n.xyz)-structure.nodes[n.structural_nid].xyz) for n in mesh.nodes)
    require(gap < 1e-7, 'Surface / Stage 1 structural GRID coordinates differ.')
    caero = build_caero_model(mesh, cfg, SimpleNamespace(center_of_gravity_xyz=tuple(source['cases']['E05']['native_mass']['cg_m'])))
    require(len({p.component_name for p in caero.patches}) == 9, 'Expected nine lifting surfaces.')
    next_box = cfg.caero_id_offset
    for patch in caero.patches:
        for axis in ('span', 'chord'):
            values = getattr(patch, axis+'_fractions') or np.linspace(0, 1, getattr(patch, 'n'+axis)+1).tolist()
            values = [a+(b-a)*j/s['aero_subdivision'] for a, b in zip(values[:-1], values[1:])
                      for j in range(s['aero_subdivision'])]+[1.]
            setattr(patch, axis+'_fractions', values); setattr(patch, 'n'+axis, len(values)-1)
        patch.eid = next_box
        patch.box_ids = list(range(next_box, next_box+patch.nspan*patch.nchord)); next_box += len(patch.box_ids)
    for point in points:
        folder = c['output_dir']/('gaf_'+point['name']); folder.mkdir(parents=True, exist_ok=True)
        with preserve_identical_inputs([folder/'aero.bdf']):
            write_caero_aerodynamic_model(caero, mesh, cfg, folder/'aero.bdf', include_component_monitors=False)
    aero = read_bdf_no_xref(c['output_dir']/('gaf_'+points[0]['name'])/'aero.bdf', punch=True)
    d1, d2, ids, definitions = control_downwash(caero, aero, points[0]['Cref'])
    require(aero_box_count(aero) == len(ids), 'Written CAERO box count differs from downwash rows.')
    check = check_control_geometry(s, definitions)
    write_json(c['output_dir']/'results_analysis/control_source_geometry_check.json', check)
    for point in points:
        folder = c['output_dir']/('gaf_'+point['name'])
        np.savez_compressed(folder/'control_geometry.npz', D1JE=d1, D2JE=d2, box_ids=ids)
        for name, ks, ctrl in [('control_export', sampling(point)[0], (d1, d2)),
                                ('base_check', point['base_check_k'], None)]:
            prepare_export(c, point, folder/name, ks, ctrl)
    return dict(box_count=len(ids), patches=len(caero.patches), lifting_surfaces=9,
                component_geometry_checks=caero.component_fit_rows, maximum_skin_grid_gap_m=float(gap)), check


def aero_box_count(aero):
    return sum((p.nspan or len(aero.aefacts[p.lspan].fractions)-1)*
               (p.nchord or len(aero.aefacts[p.lchord].fractions)-1) for p in aero.caeros.values())


def prepare_export(c, point, case, ks, downwash):
    case.mkdir(parents=True, exist_ok=True); n = 22; bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=n, norm='MASS', shfscl=8.)
    for key, val in [('POST', -1), ('GRDPNT', 0), ('LMODES', n), ('VREF', 1.), ('COUPMASS', 1)]:
        bulk.add_param(key, [val])
    bulk.add_aero(point['speed'], point['Cref'], point['rho'], acsid=0, sym_xz=0, sym_xy=0)
    for start in range(0, len(ks), 8): bulk.add_mkaero1([point['mach']], list(ks[start:start+8]))
    bulk.add_flfact(1, [1.]); bulk.add_flfact(2, [point['mach']]); bulk.add_flfact(3, [-point['speed']])
    bulk.add_flutter(12, 'PK', 1, 2, 3, nvalue=n, epsilon=1e-5).imethod = 'TCUB'
    with preserve_identical_inputs([case/'flutter_parameters.bdf']):
        write_bulk_include(bulk, case/'flutter_parameters.bdf', size=16, is_double=True)
    assignments = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=FORMATTED"]
    assignments += [f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED" for i in range(1, len(ks)+1)]
    scale = cache_key_scale(ks)
    dmap = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'", f'IKBAR=NINT({scale:.1E}*KBAR) $',
            "ALTER 'SDR1.*QHH'", 'TYPE PARM,,I,N,ASEUNIT $', 'ASEUNIT=100+CNTR $',
            'OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $', "MESSAGE //'CH5 GAF'/CNTR/MACHNO/KBAR $",
            "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $", "ALTER 'sys108 = getsys'",
            'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $']
    extras = []
    if downwash is not None:
        control = new_bulk_model(); control.add_epoint(EPOINT_IDS)
        for name, matrix in zip(('D1JE', 'D2JE'), downwash):
            nr, nc = matrix.shape
            control.add_dmi(name, 2, 2, 2, nr, nc, [j+1 for j in range(nc) for _ in range(nr)],
                            list(range(1, nr+1))*nc, matrix.T.ravel().tolist())
        with preserve_identical_inputs([case/'control_downwash.bdf']):
            write_bulk_include(control, case/'control_downwash.bdf', size=16, is_double=True)
        extras = ["INCLUDE 'control_downwash.bdf'"]
        dmap += ["UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $", 'OUTPUT4 EPHI,,,,//0/90/0//17 $']
    dmap += ["MESSAGE //'CH5 EXPORT COMPLETE - NO ROOT SCAN' $", 'EXIT $', 'ENDALTER',
             'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'", f'IKBAR=NINT({scale:.1E}*KBAR) $', 'ENDALTER', 'DIAG 50']
    structure = os.path.relpath(c['output_dir']/'sol103_E05/structure.bdf', case).replace('\\', '/')
    write_changed(case/'main_sol145.bdf', '\n'.join(assignments+['SOL 145']+dmap+[
        'CEND', 'TITLE = CH5 '+point['name']+' '+case.name, 'ECHO = NONE', 'RESVEC = NO',
        'SUBCASE 1', ' METHOD = 1', ' FMETHOD = 12', ' DISPLACEMENT(PLOT) = ALL', 'BEGIN BULK',
        f"INCLUDE '{structure}'", "INCLUDE '../aero.bdf'", "INCLUDE 'flutter_parameters.bdf'", *extras, 'ENDDATA', '']))


def native_check(case, dependencies, point, ks, *, mass=None, replay=False):
    paths = [case/('main_sol145'+ext) for ext in ('.f06', '.f04', '.log', '.op2')]
    paths += [case/('modal_gaf_replay.op4' if replay else 'native_basis.op4')]
    if not replay: paths += [case/f'gaf_{i:03d}.op4' for i in range(1, len(ks)+1)]
    require(all(p.is_file() and p.stat().st_size for p in paths), f'Incomplete native outputs: {case.name}')
    require(min(p.stat().st_mtime_ns for p in paths if p not in dependencies) >=
            max(p.stat().st_mtime_ns for p in dependencies), f'Stale native outputs: {case.name}')
    text = (case/'main_sol145.f06').read_text(errors='replace'); log = (case/'main_sol145.log').read_text(errors='replace')
    require('END OF JOB' in text and 'FATAL MESSAGE' not in (text+log).upper() and
            re.search(r'Analysis\s+complete\s+0\b', log, re.I), f'Native completion failed: {case.name}')
    require(replay or 'ZONA51' in log, 'Native task did not invoke ZONA51.')
    label = 'CH5 REPLAY' if replay else 'CH5 GAF'
    trace = re.findall(label+r'\s*(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)', text)
    require(len(trace) == len(ks), f'Incomplete {label} Mach/k trace.')
    start_counter = 0 if replay else 1
    require(all(int(i) == j+start_counter and abs(float(m)-point['mach']) < 1e-7 and abs(float(k)/ks[j]-1) < 6e-7
                for j, (i, m, k) in enumerate(trace)), 'Native Mach/k/counter mismatch.')
    checks = dict(status='PASS', end_of_job=True, analysis_complete=0, zona51=not replay, frequency_count=len(ks))
    if mass is not None:
        actual = native_mass_properties_f06(case/'main_sol145.f06')
        errors = {key: rel(np.asarray(actual[key]), np.asarray(mass[key]))
                  for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')}
        require(max(errors.values()) < 3e-6, 'Native GAF mass / CG / inertia differs from Stage 1.')
        checks.update(native_mass=actual, mass_relative_errors=errors)
    return checks


def configure_runtime_temp(c):
    tmp_dir = Path(c['scratch_root'])/'tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    text = str(tmp_dir)
    for key in ('TEMP', 'TMP', 'TMPDIR'):
        os.environ[key] = text
    tempfile.tempdir = text
    return tmp_dir


def solve(c, point, case, ks, dependencies, *, run=False, mass=None, replay=False):
    try:
        check = native_check(case, dependencies, point, ks, mass=mass, replay=replay)
        return dict(check, reused=True, solver_calls=0)
    except ValueError:
        if not run: raise
    configure_runtime_temp(c)
    scratch = c['scratch_root']/case.name
    if not replay: scratch = c['scratch_root']/case.parent.name/case.name
    scratch.mkdir(parents=True, exist_ok=True)
    memory = c['stage2_gaf_rfa'].get('memory', c['memory'])
    solver = SimpleNamespace(nastran_executable=str(c['nastran_executable']), nastran_run_mode='in_place',
        nastran_command_args=[f'memory={memory}', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
                             'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'batch=no', 'sdir='+scratch.as_posix()],
        nastran_cleanup_previous_results=True, aerodynamic_source='none', nastran_output_subdir='diagnostics',
        nastran_timeout_seconds=c['stage2_gaf_rfa'].get('timeout_seconds', c['timeout_seconds']))
    print(f'SOL145 START {case}: Ma={point["mach"]}, nk={len(ks)}', flush=True)
    c['_solver_calls'] = c.get('_solver_calls', 0)+1
    result = run_nastran(case, solver, bdf_filename='main_sol145.bdf')
    require(result.returncode == 0 and not result.timed_out and not result.has_fatal, f'Native solver failed: {case.name}')
    check = native_check(case, dependencies, point, ks, mass=mass, replay=replay)
    return dict(check, reused=False, solver_calls=1, elapsed_seconds=result.elapsed_seconds)


def explicit_source_basis(model, table, count=22):
    require(not (model.spcs or model.mpcs or model.spoints or model.epoints), 'Unsupported source eliminated/scalar DOFs.')
    require(all(r.type == 'RBE3' and not r.Gmi for r in model.rigid_elements.values()), 'Unsupported source dependency.')
    require(all(n.cp == n.cd == 0 for n in model.nodes.values()), 'Expected BASIC structural coordinates.')
    dependent = {(r.refgrid, int(j)) for r in model.rigid_elements.values() for j in str(r.refc)}
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    dofs = [(n, j) for n in sorted(model.nodes) for j in range(1, 7) if (n, j) not in dependent]
    data = np.asarray(table.data[:count], float)
    raw = np.array([data[:, lookup[n], j-1] for n, j in dofs])
    # MSC Nastran default AUTOSPC moves zero-stiffness coplanar shell drilling DOFs (j >= 4) into the S-set.
    zero_mask = np.all(raw == 0., axis=1)
    zero_dofs = [dofs[i] for i in np.flatnonzero(zero_mask)]
    require(all(j >= 4 for _, j in zero_dofs), f'Unexpected zero-displacement translational DOFs in source OP2: {zero_dofs[:10]}')
    active = np.flatnonzero(~zero_mask)
    return raw[active], [dofs[i] for i in active], lookup, zero_dofs


def align_basis(source, target):
    require(source.shape == target.shape, 'Explicit/native d-set shape mismatch.')
    ids = np.linspace(0, len(source)-1, min(6000, len(source)), dtype=int)
    transform = np.linalg.lstsq(source[ids[::2]], target[ids[::2]], rcond=1e-12)[0]
    error = max(rel(source@transform, target), rel(source[ids[1::2]]@transform, target[ids[1::2]]))
    require(error < 1e-3 and np.linalg.cond(transform) < 1e3, 'PHDH alignment residual/condition failed.')
    return transform, error


def reduce_basis(mass, stiffness, transform, selected, signs, eigen05, eigen10, rigid_from_physical):
    """22 native -> 6 MASS rigid + Stage 1 signed 5S5A, plus FRD CG map."""
    selector = np.zeros((22, 16)); selector[:6, :6] = np.eye(6)
    selector[selected-1, np.arange(6, 16)] = signs
    projection = np.linalg.solve(transform, selector)
    m = projection.T@mass@projection
    k = projection.T@stiffness@projection
    mass_error = rel(m, np.eye(16))
    stiffness_error = max(rel(k[6:, 6:], np.diag(eigen05[selected-1])),
                          float(np.max(abs(np.diag(k)[6:]/eigen05[selected-1]-1))))
    require(mass_error < 1e-5 and stiffness_error < 1e-5, 'Projected MASS/stiffness check failed.')
    require(np.max(abs(2*eigen05[selected-1]/eigen10[selected-1]-1)) < 1e-5, 'E10 exact stiffness scaling failed.')
    # Six physical rigid motions have exactly zero stiffness; native roundoff is not an elastic spring.
    k[:6, :] = 0.; k[:, :6] = 0.
    h = block_diag(rigid_from_physical, np.eye(10))
    return dict(projection=projection, native_mass=m, K_E05=k, K_E10=2*k, native_from_physical=h,
                mass=h.T@m@h, stiffness_E05=h.T@k@h, stiffness_E10=2*h.T@k@h), dict(
        mass_normalization_relative_error=mass_error, elastic_stiffness_relative_error=stiffness_error,
        E10_eigenvalue_relative_error=float(np.max(abs(2*eigen05[selected-1]/eigen10[selected-1]-1))))


def physical_mass_checks(matrix, reference):
    inertia = T_FRD@reference['inertia_cg_kg_m2']@T_FRD.T
    expected = block_diag(reference['mass_kg']*np.eye(3), inertia, np.eye(10))
    scale = np.diag(1/np.sqrt(np.diag(expected)))
    mass = float(np.trace(matrix[:3, :3])/3)
    coupling = matrix[:3, 3:6]/mass
    offset = .5*np.array([coupling[1, 2]-coupling[2, 1], coupling[2, 0]-coupling[0, 2], coupling[0, 1]-coupling[1, 0]])
    cg_error = float(np.linalg.norm(offset)/max(np.linalg.norm(reference['cg_m']), 1.))
    center_inertia = matrix[3:6, 3:6]-mass*(np.dot(offset, offset)*np.eye(3)-np.outer(offset, offset))
    checks = dict(physical_mass_relative_error=rel(scale@matrix@scale, scale@expected@scale),
        physical_mass_diagonal_max_relative_error=float(np.max(abs(np.diag(matrix)/np.diag(expected)-1))),
        physical_cg_relative_error=cg_error, physical_cg_offset_frd_m=offset.tolist(),
        recovered_cg_basic_m=(np.asarray(reference['cg_m'])+T_FRD.T@offset).tolist(),
        physical_inertia_relative_error=rel(center_inertia, inertia))
    require(max(checks[k] for k in ('physical_mass_relative_error', 'physical_mass_diagonal_max_relative_error',
            'physical_cg_relative_error', 'physical_inertia_relative_error')) < 1e-5,
            'Physical mass/CG/FRD inertia tensor check failed.')
    return checks


def projection_data(c, point, source):
    folder = c['output_dir']/('gaf_'+point['name'])
    base = read_matrices(folder/'base_check/native_basis.op4')
    cb = read_matrices(folder/'control_export/native_basis.op4')
    require(base['MHH'].shape == (22, 22) and cb['MHH'].shape == (24, 24), 'Expected 22/24 native coordinates.')
    require(all(np.isfinite(v).all() for b in (base, cb) for v in b.values()), 'Nonfinite native basis matrix.')
    ephi = cb['EPHI']
    require(ephi.shape == (2, 24) and np.linalg.norm(ephi[:, :22]) < 1e-12 and
            np.linalg.matrix_rank(ephi[:, 22:]) == 2, 'Invalid EPOINT kinematic basis.')
    erows = np.flatnonzero(np.any(abs(cb['PHDH'][:, 22:]) > 1e-10, axis=1))
    require(len(erows) == 2, 'Invalid EPOINT rows in PHDH.')
    control_phi = np.delete(cb['PHDH'][:, :22], erows, axis=0)
    t_control, control_residual = align_basis(base['PHDH'], control_phi)
    inverse = np.linalg.inv(t_control)
    model = read_bdf_no_xref(c['output_dir']/'sol103_E05/main_sol103.bdf')
    table05, = _op2(c['output_dir']/'sol103_E05/main_sol103.op2', ['eigenvectors']).eigenvectors.values()
    table10, = _op2(c['output_dir']/'sol103_E10/main_sol103.op2', ['eigenvectors']).eigenvectors.values()
    source_phi, dofs, lookup, autospc_dofs = explicit_source_basis(model, table05)
    t_source, source_residual = align_basis(source_phi, base['PHDH'])
    packet = loadmat(c['output_dir']/'results_analysis/modal_basis_E05.mat', squeeze_me=True)
    require(np.array_equal(packet['native_mode_ids'], MODE_IDS), 'Stage 1 MAT identities differ.')
    signs = []
    for j, mode in enumerate(MODE_IDS):
        raw = np.asarray(table05.data[mode-1, :, :3], float)
        signed = packet['phi_basic'][j]
        sign = 1. if np.vdot(raw, signed).real >= 0 else -1.
        require(rel(raw*sign, signed) < 1e-10, 'Stage 1 signed modal shape differs from source OP2.')
        signs.append(sign)
    mass = source['cases']['E05']['native_mass']; cg = np.asarray(mass['cg_m'])
    rigid = np.zeros((len(dofs), 6))
    for i, (nid, j) in enumerate(dofs):
        arm = model.nodes[nid].xyz-cg
        skew = np.array([[0., -arm[2], arm[1]], [arm[2], 0., -arm[0]], [-arm[1], arm[0], 0.]])
        if j <= 3:
            rigid[i, :3] = T_FRD[j-1]; rigid[i, 3:] = (-skew@T_FRD)[j-1]
        else:
            rigid[i, 3:] = T_FRD[j-4]
    ids = np.linspace(0, len(dofs)-1, min(12000, len(dofs)), dtype=int)
    rr = np.linalg.lstsq(source_phi[ids, :6], rigid[ids], rcond=1e-12)[0]
    rigid_error = rel(source_phi[:, :6]@rr, rigid)
    require(rigid_error < 1e-5, 'FRD CG rigid motion reconstruction failed.')
    data, checks = reduce_basis(base['MHH'], base['KHH'], t_source, MODE_IDS, signs,
                               np.asarray(table05.eigns), np.asarray(table10.eigns), rr)
    checks.update(physical_mass_checks(data['mass'], mass))
    checks.update(source_alignment_residual=source_residual, control_alignment_residual=control_residual,
                  rigid_motion_residual=rigid_error, autospc_eliminated_rotational_dofs=autospc_dofs)
    k, sets = sampling(point); nonblind = np.setdiff1d(np.arange(len(k)), sets['final_blind'])
    raw = np.full((len(k), 16, 18), np.nan+0j)
    p = data['projection']; control_map = np.linalg.inv(ephi[:, 22:])
    for i in nonblind:
        q = read_matrices(folder/'control_export'/f'gaf_{i+1:03d}.op4')['QHH']
        require(q.shape == (24, 24) and np.isfinite(q).all(), 'Incomplete control-export GAF.')
        structural = inverse.T@q[:22, :22]@inverse
        raw[i] = np.hstack((p.T@structural@p, p.T@inverse.T@q[:22, 22:]@control_map))
    errors = []
    for j, ki in enumerate(point['base_check_k']):
        i = int(np.flatnonzero(k == ki)[0])
        qb = read_matrices(folder/'base_check'/f'gaf_{j+1:03d}.op4')['QHH']
        qc = read_matrices(folder/'control_export'/f'gaf_{i+1:03d}.op4')['QHH']
        require(qb.shape == (22, 22) and np.isfinite(qb).all(), 'Incomplete base-check GAF.')
        errors.append(rel(inverse.T@qc[:22, :22]@inverse, qb))
    require(max(errors) < 1e-6, 'Adding EPOINT changed structural aerodynamic blocks.')
    data.update(k=k, raw_Q=raw, control_inverse=inverse, control_map=control_map)
    checks.update(control_structural_block_max_relative_error=max(errors), status='PASS')
    return data, checks


def read_final_blind(c, point, data):
    """Called only after the smallest eligible order has been committed."""
    _, sets = sampling(point); p = data['projection']; inverse = data['control_inverse']
    for i in sets['final_blind']:
        q = read_matrices(c['output_dir']/('gaf_'+point['name'])/'control_export'/f'gaf_{i+1:03d}.op4')['QHH']
        require(q.shape == (24, 24) and np.isfinite(q).all(), 'Incomplete final blind GAF.')
        data['raw_Q'][i] = np.hstack((p.T@inverse.T@q[:22, :22]@inverse@p,
                                     p.T@inverse.T@q[:22, 22:]@data['control_map']))


def replay_indices(point):
    k, sets = sampling(point)
    return np.flatnonzero((k >= .001) & ~np.isin(np.arange(len(k)), sets['final_blind']))


def prepare_replay(c, point, variant, data):
    case = c['output_dir']/f'pk_replay_{point["name"]}_{variant}'; case.mkdir(parents=True, exist_ok=True)
    m = new_bulk_model()
    for n in range(1, 17):
        m.add_grid(n, [float((n-1) % 4), float((n-1)//4), 0.])
        m.add_cmass2(1000+n, 1., [n, 0], c1=3, c2=0); m.add_celas2(2000+n, float(n), [n, 0], c1=3, c2=0)
    m.add_spc1(1, '12456', list(range(1, 17))); m.add_eigrl(1, nd=16, norm='MASS')
    for key, val in [('POST', -1), ('LMODES', 16), ('VREF', 1.)]: m.add_param(key, [val])
    m.add_aero(point['speed'], point['Cref'], point['rho'], acsid=0)
    m.add_paero1(1); m.add_caero1(100, 1, 1, [0., 0., 0.], 3., [0., 3., 0.], 3., nspan=1, nchord=1)
    m.add_set1(300, list(range(1, 17))); m.add_spline1(200, 100, 100, 100, 300, dz=0.)
    m.add_flfact(1, [1.]); m.add_flfact(2, [point['mach']]); m.add_flfact(3, [-point['speed']])
    m.add_flutter(12, 'PK', 1, 2, 3, nvalue=16, epsilon=1e-5).imethod = 'TCUB'
    indices = replay_indices(point); ks = data['k'][indices]
    for start in range(0, len(ks), 8): m.add_mkaero1([point['mach']], ks[start:start+8].tolist())
    basis = dict(MHH=Matrix('MHH', form=2, data=data['native_mass']),
                 KHH=Matrix('KHH', form=2, data=data['K_'+variant]))
    gaf = {f'Q{j+1:04d}': Matrix(f'Q{j+1:04d}', form=2, data=data['raw_Q'][i, :, :16]) for j, i in enumerate(indices)}
    # Keep basis and sequential QHH streams separate, as in the existing native replay.
    for filename, matrices in [('modal_basis_replay.op4', basis), ('modal_gaf_replay.op4', gaf)]:
        path = case/filename
        with preserve_identical_inputs([path]):
            OP4(debug=False).write_op4(path, matrices, name_order=list(matrices), precision='double', is_binary=False)
        recovered = read_matrices(path)
        require(all(np.allclose(recovered[key], value.data, rtol=1e-14, atol=1e-16) for key, value in matrices.items()),
                'Replay OP4 roundtrip failed.')
    buffer = io.StringIO(); m.write_bdf(buffer, size=16, is_double=True, close=False)
    bulk = buffer.getvalue().split('BEGIN BULK')[-1].replace('ENDDATA', '').strip()
    write_changed(case/'main_sol145.bdf', '\n'.join([
        "ASSIGN INPUTT4='modal_basis_replay.op4',UNIT=90,FORM=FORMATTED",
        "ASSIGN INPUTT4='modal_gaf_replay.op4',UNIT=101,FORM=FORMATTED", 'SOL 145',
        'COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'dbstatus qhhl'", 'DELETE /MHH,KHH,,, $',
        'INPUTT4 /MHH,KHH,,,/2/90/-1 $', 'dbstatus qhhl//S,N,NOQHHL $', "ALTER 'IKBAR=NINT'",
        'IKBAR=NINT(1.0E8*KBAR) $', 'DELETE /QHH,QKH,,, $', 'INPUTT4 /QHH,,,,/1/101/0 $',
        'EQUIVX QHH/QKH/ALWAYS $', "MESSAGE //'CH5 REPLAY'/CNTR/MACHNO/KBAR $", 'ENDALTER', 'DIAG 50',
        'CEND', 'TITLE = CH5 16 coordinate matrix replay '+point['name']+' '+variant,
        'ECHO = NONE', 'SPC = 1', 'METHOD = 1', 'SUBCASE 1', ' FMETHOD = 12', 'BEGIN BULK', bulk, 'ENDDATA', '']))
    return case, ks


def fit_roger(point, samples, count, options):
    k, sets = sampling(point); train = sets['train']; kt = k[train]
    values = samples[train]
    require(np.isfinite(values).all(), 'Nonfinite training samples.')
    low = np.array([int(np.flatnonzero(kt == v)[0]) for v in (1e-6, 1e-5, 1e-4)])
    design = np.column_stack((np.ones(3), (kt[low]/1e-4)**2))
    static = np.linalg.lstsq(design, values[low].real.reshape(3, -1), rcond=None)[0][0].reshape(16, 18)
    derivative = np.linalg.lstsq(design, (values[low].imag/kt[low, None, None]).reshape(3, -1), rcond=None)[0][0].reshape(16, 18)
    beta = np.geomspace(options['beta_min'], max(options['beta_max_floor'], options['beta_kmax_factor']*point['k_max']), count)
    p = 1j*kt
    basis = np.column_stack([p*p, *[p/(p+b)-p/b for b in beta]])
    remainder = values-static-1j*kt[:, None, None]*derivative
    # Only training frequencies determine both interval and amplitude weights.
    spacing = np.diff(np.log(kt)); weight = np.sqrt(np.r_[spacing[0]/2, (spacing[:-1]+spacing[1:])/2, spacing[-1]/2])
    coefficient = np.zeros((3+count, 16, 18)); conditions = []
    for _, rows, cols in BLOCKS:
        part = values[:, rows, cols]; rest = remainder[:, rows, cols]
        factors = []
        for target in (part.real, part.imag):
            amplitude = np.linalg.norm(target.reshape(len(kt), -1), axis=1)
            factors.append(weight/np.maximum(amplitude, max(amplitude.max()*1e-6, 1e-30)))
        b = np.vstack((basis.real*factors[0][:, None], basis.imag*factors[1][:, None]))
        y = np.vstack(((rest.real*factors[0][:, None, None]).reshape(len(kt), -1),
                       (rest.imag*factors[1][:, None, None]).reshape(len(kt), -1)))
        scales = np.linalg.norm(b, axis=0)
        fitted = (np.linalg.lstsq(b/scales, y, rcond=1e-13)[0]/scales[:, None]).reshape((1+count,)+part.shape[1:])
        coefficient[0, rows, cols] = static[rows, cols]
        coefficient[1, rows, cols] = derivative[rows, cols]-np.sum(fitted[1:]/beta[:, None, None], axis=0)
        coefficient[2:, rows, cols] = fitted
        conditions.append(float(np.linalg.cond(b/scales)))
    return beta, coefficient, dict(design_condition=max(conditions), static_limit_source=STATIC_SOURCE,
        beta_source='PREDECLARED_FIXED_GEOMETRIC', training_count=len(train), static_anchor_count=3)


def pk_ik_branch(ref, ref_vec, pk_context):
    """Solve imaginary-axis Q_roger(i*k) PK eigenvalue iteratively for one matched branch."""
    mass, stiffness = pk_context['mass'], pk_context['stiffness']
    coeff, beta = pk_context['coeff'][:, :, :16], pk_context['beta']
    qbar, tau = pk_context['qbar'], pk_context['tau']
    k_cur = float(ref.imag * tau)
    lam_pk, mac_best = ref, 0.0
    ref_norm2 = float(np.sum(abs(ref_vec)**2))
    for _ in range(6):
        q_ik = np.einsum('l,lij->ij', roger_basis([k_cur], beta)[0], coeff)
        c_aero = -qbar * (tau / max(k_cur, 1e-12)) * q_ik.imag
        k_eff = stiffness - qbar * q_ik.real
        a_pk = np.block([[np.zeros((16, 16)), np.eye(16)],
                         [-np.linalg.solve(mass, k_eff), -np.linalg.solve(mass, c_aero)]])
        vals_pk, vecs_pk = eig(a_pk)
        cand = np.flatnonzero(vals_pk.imag > .05)
        require(len(cand) > 0, 'Missing oscillatory branch in Roger-PK(ik) operator.')
        u_pk = vecs_pk[:16, cand]
        mac_pk = abs(ref_vec.conj() @ u_pk)**2 / (ref_norm2 * np.sum(abs(u_pk)**2, axis=0))
        best = int(np.argmin(abs(vals_pk[cand].imag / ref.imag - 1.) + 1. - mac_pk))
        lam_pk, mac_best = vals_pk[cand[best]], float(mac_pk[best])
        k_new = float(lam_pk.imag * tau)
        if abs(k_new - k_cur) <= 1e-12 * max(1., k_cur): break
        k_cur = k_new
    return lam_pk, mac_best


def match_pk(a, native, options, *, pk_context=None):
    values, vectors = eig(a); candidates = np.flatnonzero(values.imag > .05)
    native = [r for r in native if r['eigenvalue'].imag > .05]
    require(len(native) >= 10 and len(candidates) >= len(native), 'Missing comparable oscillatory branches.')
    v = np.array([r['coordinates'] for r in native]); require(v.shape == (len(native), 16), 'Native PK coordinate size differs.')
    elastic_rank = int(np.linalg.matrix_rank(v[:, 6:], tol=1e-6*np.linalg.norm(v[:, 6:])))
    require(elastic_rank == 10, 'Native oscillatory roots do not span ten elastic branches.')
    u = vectors[:16, candidates]
    mac = abs(v.conj()@u)**2/(np.sum(abs(v)**2, axis=1)[:, None]*np.sum(abs(u)**2, axis=0)[None, :])
    reference = np.array([r['eigenvalue'] for r in native])
    cost = abs(values[candidates].imag[None, :]/reference.imag[:, None]-1)+1-mac
    ii, jj = linear_sum_assignment(cost); rows = []
    rel_damp_tol = float(options.get('pk_damping_ratio_relative_tolerance', 0.05))
    rigid_ik_tol = float(options.get('pk_rigid_damping_ratio_absolute_tolerance', 5e-4))
    for i, j in zip(ii, jj):
        ref, actual = reference[i], values[candidates[j]]
        elastic_frac = float(np.sum(abs(v[i, 6:])**2) / max(float(np.sum(abs(v[i])**2)), 1e-30))
        is_elastic = bool(elastic_frac >= 0.5)
        z_ref, z_p = float(-ref.real/abs(ref)), float(-actual.real/abs(actual))
        frequency = float(abs(actual.imag/ref.imag-1)); damping = float(abs(z_p-z_ref))
        damping_limit = float(max(options['pk_damping_ratio_absolute_tolerance'], rel_damp_tol*abs(z_ref)))
        growth = float(abs(actual.real-ref.real))
        limit = max(options['pk_growth_absolute_tolerance_per_s'], options['pk_growth_relative_tolerance']*abs(ref.real))
        same_sign = bool(np.sign(actual.real) == np.sign(ref.real))
        p_passed = (frequency <= options['pk_frequency_relative_tolerance'] and damping <= damping_limit
                    and growth <= limit and mac[i, j] >= options['pk_modal_mac_minimum'] and same_sign)
        ik_fields = dict(rfa_pk_ik_damping_ratio=None, pk_ik_damping_ratio_error=None,
                         pk_ik_damping_ratio_limit=None, pk_ik_frequency_relative_error=None,
                         pk_ik_modal_mac=None, p_vs_pk_continuation_shift=None, pk_ik_passed=True)
        if pk_context is not None:
            lam_pk, mac_pk = pk_ik_branch(ref, v[i], pk_context)
            z_pk = float(-lam_pk.real/abs(lam_pk))
            ik_freq = float(abs(lam_pk.imag/ref.imag-1.))
            ik_damp = float(abs(z_pk-z_ref))
            ik_limit = float(options['pk_damping_ratio_absolute_tolerance'] if is_elastic else rigid_ik_tol)
            ik_same = bool(np.sign(lam_pk.real) == np.sign(ref.real))
            ik_ok = (ik_freq <= options['pk_frequency_relative_tolerance'] and ik_damp <= ik_limit
                     and mac_pk >= options['pk_modal_mac_minimum'] and ik_same)
            ik_fields = dict(rfa_pk_ik_damping_ratio=z_pk, pk_ik_damping_ratio_error=ik_damp,
                             pk_ik_damping_ratio_limit=ik_limit, pk_ik_frequency_relative_error=ik_freq,
                             pk_ik_modal_mac=mac_pk, p_vs_pk_continuation_shift=float(abs(z_p-z_pk)),
                             pk_ik_passed=bool(ik_ok))
        passed = bool(p_passed and ik_fields['pk_ik_passed'])
        rows.append(dict(native_ordinal=native[i]['native_vector_ordinal'], is_elastic_branch=is_elastic,
            native_sigma_per_s=float(ref.real), native_frequency_hz=float(ref.imag/(2*np.pi)),
            native_damping_ratio=z_ref, rfa_sigma_per_s=float(actual.real),
            rfa_frequency_hz=float(actual.imag/(2*np.pi)), rfa_p_damping_ratio=z_p,
            frequency_relative_error=frequency, damping_ratio_absolute_error=damping,
            damping_ratio_limit=damping_limit, growth_absolute_error_per_s=growth,
            growth_limit_per_s=float(limit), modal_mac=float(mac[i, j]), growth_same_sign=same_sign,
            **ik_fields, passed=passed))
    return rows, values


def frequency_recovery(a, b, data, variant, coeff, beta, point):
    """Eliminate actual realization lag rows, then compare the 16x16 harmonic operator."""
    mass, stiffness = data['native_mass'], data['K_'+variant]
    q, tau = point['qbar'], point['tau']; effective = mass-q*tau*tau*coeff[2, :, :16]
    errors = []
    for ki in data['k']:
        s = 1j*ki/tau; harmonic = np.vstack((np.eye(2), s*np.eye(2), s*s*np.eye(2)))
        dynamic = s*s*np.eye(16)-a[16:32, :16]-s*a[16:32, 16:32]
        rhs = b[16:32]@harmonic
        for j in range(len(beta)):
            z = slice((2+j)*16, (3+j)*16)
            diagonal = np.diag(a[z, z])
            require(rel(a[z, z], np.diag(diagonal)) < 1e-15, 'Realization lag block is not diagonal.')
            dynamic -= a[16:32, z]@((a[z, :16]+s*a[z, 16:32])/(s-diagonal)[:, None])
            rhs += a[16:32, z]@((b[z]@harmonic)/(s-diagonal)[:, None])
        direct = np.einsum('l,lij->ij', roger_basis([ki], beta)[0], coeff)
        expected = s*s*mass+stiffness-q*direct[:, :16]
        errors.extend((rel(effective@dynamic, expected), rel(effective@rhs, q*direct[:, 16:])))
        if ki >= .001: errors.append(rel(np.linalg.solve(dynamic, rhs), np.linalg.solve(expected, q*direct[:, 16:])))
    return max(errors)


def errors_pass(rows, options):
    return all(r['rms'] <= options['frequency_rms_tolerance'] and
               r['maximum_point'] <= options['frequency_point_tolerance'] for r in rows)


def select_model(c, point, data, native):
    options = c['stage2_gaf_rfa']; _, sets = sampling(point); records = []
    for count in point.get('roger_lag_counts', options['roger_lag_counts']):
        beta, coeff, details = fit_roger(point, data['raw_Q'], count, options)
        errors = fit_errors(data['k'], data['raw_Q'], coeff, beta, sets['holdout'])
        roots, checks = {}, {}
        for variant in ('E05', 'E10'):
            a, b, check = roger_realization(data['native_mass'], data['K_'+variant], np.zeros((16, 16)),
                                           coeff, beta, point['qbar'], point['tau'])
            ctx = dict(mass=data['native_mass'], stiffness=data['K_'+variant], coeff=coeff, beta=beta,
                       qbar=point['qbar'], tau=point['tau'])
            rows, _ = match_pk(a, native[variant], options, pk_context=ctx)
            roots[variant] = rows; checks[variant] = check
        passed = errors_pass(errors, options) and all(r['passed'] for rows in roots.values() for r in rows)
        records.append(dict(lag_count=count, holdout_pass=errors_pass(errors, options),
            pk_pass=all(r['passed'] for rows in roots.values() for r in rows), eligible=passed,
            holdout_errors=errors, pk_comparison=roots, realization=checks, **details))
        print(f'{point["name"]}: lag={count}, holdout_rms={max(r["rms"] for r in errors):.6g}, '
              f'PK={[sum(r["passed"] for r in roots[v]) for v in roots]}, eligible={passed}', flush=True)
        if passed: return beta, coeff, records
    raise ValueError('No predeclared Roger candidate passed holdout and both native PK cases: '+json.dumps(records))


def commit_selection(c, point, beta, coeff, records):
    folder = c['output_dir']/'results_analysis'
    selection = folder/f'stage2_model_selection_{point["name"]}.json'
    fit = folder/f'stage2_selected_{point["name"]}.npz'
    inputs = json.loads(Path(c['config_path']).read_text(encoding='utf-8'))['stage2_gaf_rfa']
    if selection.is_file():
        previous = json.loads(selection.read_text(encoding='utf-8'))
        if previous.get('final_blind_evaluated'):
            old = np.load(fit)
            require(previous['predeclared_inputs'] == inputs and np.array_equal(old['beta'], beta) and
                    np.allclose(old['coefficients'], coeff, rtol=1e-12, atol=1e-12),
                    'Final blind was already evaluated; changing the frozen design/fit would leak the blind set.')
            return previous
    result = dict(selected_lag_count=len(beta), predeclared_inputs=inputs, candidates=records,
                  final_blind_evaluated=False, final_blind_used_in_training=False, final_blind_used_in_pk=False)
    np.savez_compressed(fit, beta=beta, coefficients=coeff)
    write_json(selection, result)
    return result


def export_packet(c, point, variant, data, coeff, beta, native, blind_pass):
    mass, stiffness = data['native_mass'], data['K_'+variant]
    a, b, checks = roger_realization(mass, stiffness, np.zeros((16, 16)), coeff, beta, point['qbar'], point['tau'])
    error = frequency_recovery(a, b, data, variant, coeff, beta, point)
    require(error < c['stage2_gaf_rfa']['realization_frequency_tolerance'], 'Realization frequency recovery failed.')
    ctx = dict(mass=mass, stiffness=stiffness, coeff=coeff, beta=beta, qbar=point['qbar'], tau=point['tau'])
    rows, poles = match_pk(a, native, c['stage2_gaf_rfa'], pk_context=ctx)
    passed = blind_pass and all(r['passed'] for r in rows)
    elastic_ik = [r['pk_ik_damping_ratio_error'] for r in rows if r['is_elastic_branch'] and r['pk_ik_damping_ratio_error'] is not None]
    all_ik = [r['pk_ik_damping_ratio_error'] for r in rows if r['pk_ik_damping_ratio_error'] is not None]
    shifts = [r['p_vs_pk_continuation_shift'] for r in rows if r['p_vs_pk_continuation_shift'] is not None]
    checks.update(frequency_recovery_max_relative_error=error, comparable_oscillatory_roots=len(rows),
                  physical_elastic_subspace_rank=10, pk_pass=all(r['passed'] for r in rows),
                  maximum_frequency_relative_error=max(r['frequency_relative_error'] for r in rows),
                  maximum_damping_ratio_absolute_error=max(r['damping_ratio_absolute_error'] for r in rows),
                  maximum_pk_ik_elastic_damping_ratio_error=max(elastic_ik) if elastic_ik else None,
                  maximum_pk_ik_damping_ratio_error=max(all_ik) if all_ik else None,
                  maximum_p_vs_pk_continuation_shift=max(shifts) if shifts else None,
                  maximum_growth_absolute_error_per_s=max(r['growth_absolute_error_per_s'] for r in rows),
                  minimum_modal_mac=min(r['modal_mac'] for r in rows))
    checks['native_roots'] = [dict(native_ordinal=r['native_vector_ordinal'], sigma_per_s=float(r['eigenvalue'].real),
        omega_rad_s=float(r['eigenvalue'].imag)) for r in native]
    checks['native_positive_growth_oscillatory_roots'] = sum(r['eigenvalue'].real > 0 and r['eigenvalue'].imag > .05 for r in native)
    checks['native_positive_growth_real_roots'] = sum(r['eigenvalue'].real > 1e-3 and r['eigenvalue'].imag <= .05 for r in native)
    checks['rfa_maximum_pole_real_per_s'] = float(poles.real.max())
    checks['rfa_positive_poles_above_1e_3_per_s'] = int(np.sum(poles.real > 1e-3))
    keys = ['variant', 'alpha_E', 'mode_labels', 'native_mode_ids', 'frequencies_hz',
            'imu_names', 'imu_grid_ids', 'imu_xyz_basic_m', 'imu_phi_frd', 'imu_psi_frd',
            'monitor_names', 'monitor_grid_ids', 'monitor_skin_pids', 'monitor_xyz_basic_m',
            'monitor_phi_frd', 'monitor_psi_frd', 'wingtip_relative_phi_frd', 'normalization',
            'T_basic_to_frd', 'mass_kg', 'cg_basic_m', 'inertia_cg_frd_kg_m2', 'source_op2']
    metadata = loadmat(c['output_dir']/f'results_analysis/modal_basis_{variant}.mat',
                       squeeze_me=True, variable_names=keys)
    metadata = {k: v for k, v in metadata.items() if not k.startswith('__')}
    packet = dict(metadata, A=a, B=b, physical_coefficients=physical_coefficients(coeff, data['native_from_physical']),
        coefficients_mass=coeff, beta=beta, physical_mass=data['mass'], physical_stiffness=data['stiffness_'+variant],
        mass_matrix=mass, stiffness_matrix=stiffness, native_from_physical=data['native_from_physical'],
        physical_from_native=np.linalg.inv(data['native_from_physical']), projection_22_to_16=data['projection'],
        **{k: point[k] for k in ('tau', 'qbar', 'rho', 'speed', 'soundSpeed', 'mach', 'altitude_m', 'Sref', 'Cref', 'Bref')},
        k_samples=data['k'], poles=poles, validation_pass=passed, static_limit_source=STATIC_SOURCE,
        mass_coordinate_native_mode_ids=np.r_[np.arange(1, 7), MODE_IDS],
        mass_coordinate_frequencies_hz=np.r_[np.zeros(6), metadata['frequencies_hz']],
        state_order='xi_MASS16,xi_dot_MASS16,force_lag16_per_beta; first6 source rigid coordinates',
        physical_coordinate_order='FRD_CG_translation_xyz,FRD_CG_rotation_xyz,Stage1_signed_S1-S5_A1-A5',
        input_order='delta_e,delta_a,delta_e_dot,delta_a_dot,delta_e_ddot,delta_a_ddot; rad,rad/s,rad/s^2',
        source_stage1_status='PASS', stage2_validation_pass=passed,
        unsteady_scope='ZONA51 nine lifting surfaces; frozen flight point; zero structural damping')
    savemat(c['output_dir']/f'results_analysis/gaf_rfa_{point["name"]}_{variant}.mat', packet, do_compression=True)
    return checks, rows


def append_section(path, marker, text):
    previous = path.read_text(encoding='utf-8') if path.is_file() else ''
    previous = previous.split(marker)[0].rstrip()
    write_changed(path, previous+'\n\n'+marker+'\n'+text.rstrip()+'\n')


def documentation(c, summary):
    root = c['output_dir']; options = c['stage2_gaf_rfa']
    lines = [f'最终父级：{root}；Stage 2 状态：{summary["status"]}；Stage 1 采用记录保留在前文。',
        '本轮使用 sol103_E05/structure.bdf 及 E05/E10 原生 OP2 和 MASS 振型；只读继承，不重新生成或覆盖。',
        '几何模板仅用于 CAERO/SPLINE：'+str(options['geometry_config']),
        '零舵偏与正负升降舵、差动副翼来源：'+str(options['surface_mesh'])+'；control_meshes 见配置。',
        '刚性参考量及 q：'+str(options['rigid_reference_csv'])+'，仅 M00_ref；大气 rho/a/V：'+str(options['atmosphere_reference_mat'])+'。',
        '第三章文件只提供参考量和大气，不把其全部定常气动或质量配置视为已用于本任务。',
        '入口：D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_gaf_rfa',
        '--config：Path，默认本 worktree 根目录 project_config_ch5_unpowered_ase.json；不重复、多值不支持；内部相对路径以 JSON 所在目录为基准。',
        '无参数：无交互菜单，准备两套 aero.bdf 和四套 GAF 导出输入，不启动求解器；PK 回灌依赖完成的原生 GAF，准备状态会明确说明。',
        '--run：bool，默认 false；提交缺失、输入已变或未通过原生验收的必要 SOL145，随后完成矩阵检查、回灌、选阶、一次性 final_blind 及实现复验。',
        '--postprocess-only：bool，默认 false；与 --run 互斥；只读已有原生任务及回灌输入，不准备、不提交，重新生成 Stage 2 验证产物。',
        '两开关均无别名，不可带值；不支持命令行筛选单工况、仅提取部分模态、后台界面或单独重算开关。',
        '常用组合：无参数（仅准备）；--config project_config_ch5_unpowered_ase.json --run（计算或失败重试）；同配置 --postprocess-only（仅复验）。',
        '退出码：PASS 或 PREPARED_NOT_RUN 为 0；缺文件、过期、原生失败或任何验收失败为 1；CLI 互斥/解析错误为 2。',
        '运行顺序：Stage 1 门槛 → 两工况 control_export/base_check → 22→16 检查 → 四套原生矩阵 PK → train 拟合/holdout+双刚度 PK 选阶 → final_blind → 显式实现 → MAT。',
        '固定子目录：gaf_Ma1p4 与 gaf_Ma4p0 各保存一份 aero.bdf 和控制下洗；control_export 为22+2 EPOINT；base_check 为22阶、10频点；',
        'pk_replay_Ma1p4_E05、pk_replay_Ma1p4_E10、pk_replay_Ma4p0_E05、pk_replay_Ma4p0_E10 为16维载体矩阵回灌，不是整机结构模型；results_analysis 为本轮综合产物。',
        '恢复/复用：输入内容相同保留时间；仅对本入口管理且原生结束/时间关系/输出及矩阵核验通过的任务复用。失败 --run 重试对应任务；不自动归档和递归删除。',
        '父级已有 sol103_E05/E10 为只读结构/模态依赖；其他历史目录本次未参与。',
        '原生参数固定 smp=8、batch=no、mapio=no/report=yes/timing=yes、SCR*(BUFFIO=YES,RAW=YES)，scratch_root/<case> 隔离（当前在 D 盘，避免占用 C 盘）。',
        '配置根字段 nastran_executable(Path)、scratch_root(Path，禁止 C 盘)沿用；output_dir 固定本任务；根 memory/smp 限定16gb/8。',
        'Stage 2 memory：允许 8gb/16gb，当前为 8gb（高于实测 3.73 GB 工作集与 1.05 GB 分解建议内存，避免迫使 C 盘页面文件扩容）；省略时继承根字段 16gb。',
        'Stage 2 timeout_seconds：正秒，当前28800（8小时/原生任务），优先于根字段；省略时继承根字段14400。根字段及Stage1行为不变。',
        'Stage 1 其余字段原义不变。stage2_gaf_rfa 参数（以下均为 JSON、非 CLI，可重复项仅数组多值）：',
        'surface_mesh、geometry_config、rigid_reference_csv、atmosphere_reference_mat：必填 Path；control_meshes：必填 De_p15/De_m15/Da_p10 到 Path 的对象。',
        'aero_subdivision：int=4；expected_caero_patches：int=23（已批准的实际宏面数；不一致时拒绝提交）；native_modes：int=22；',
        '9升力面组成：l_tail/r_tail各6宏面，l_wing/r_wing各1，l_m_wing/r_m_wing各2，l_aileron/r_aileron各2，elev为1，合计23宏面、6688 box。',
        '相对于旧0号外形的宏面差异来自采用x_g*的Knee尾翼几何；保留projected_zone_boundary模板及边界拟合限制。',
        'selected_native_mode_ids：固定顺序10原生编号；structural_damping_ratio：float=0；此任务不得改变。',
        'conditions：必填两个对象；name/mach/altitude_m 固定 Ma1p4/1.4/13000、Ma4p0/4/29000；k_max 为无量纲上限3.5、2.0。',
        'train/holdout/final_blind：正数严格升序无重复数组，三者不交叉，静态锚点1e-6/1e-5/1e-4必须在train；base_check_k 为10个train/holdout频点。',
        'roger_lag_counts：拟合前声明的升序整数候选[12,16,20,24]；condition同名字段优先；按holdout和双刚度PK均通过的最小阶数选取，不得依据final_blind调参。',
        'beta_min=0.005、beta_max_floor=5.0、beta_kmax_factor=2.5：正无量纲数；稳定实根以几何级数覆盖[beta_min,max(beta_max_floor,beta_kmax_factor*k_max)]。',
        'frequency_rms_tolerance=0.01、frequency_point_tolerance=0.05：各RR/RE/ER/EE/RC/EC实虚部相对Frobenius RMS和逐点上限；近零分量分母底限沿用历史纯函数fit_errors。',
        'realization_frequency_tolerance=1e-6：相对回收误差；有效质量条件数<1e8、加速度线性消元残差<1e-10固定。',
        'pk_frequency_relative_tolerance=0.01；pk_damping_ratio_absolute_tolerance=1e-4；pk_damping_ratio_relative_tolerance=0.05；',
        'pk_rigid_damping_ratio_absolute_tolerance=5e-4；pk_growth_absolute_tolerance_per_s=1e-3 (1/s)；pk_growth_relative_tolerance=0.05；pk_modal_mac_minimum=0.99。',
        'PK 核验同时执行两项检查：①虚轴 Roger-PK(ik) 同口径核验（10 阶弹性分支严格要求 |Δζ_ik|≤1e-4，强阻尼低频刚体振荡分支 ≤5e-4）；②离虚轴 Roger-p(eig(A)) 状态空间极点核验（|Δζ_p|≤max(1e-4, 5%|ζ|)，与增长率 max(1e-3, 5%|σ|) 对偶，并在 CSV 单独输出 p_vs_pk_continuation_shift 量化拉普拉斯解析延拓偏移）。',
        '只接受频带内可比振荡根imag>0.05 rad/s，数量由实际原生输出确定并验证10维弹性子空间，不硬编码12；近零/实根不作为颤振验证。',
        '环境变量：自动将 TEMP/TMP/TMPDIR 及 Python tempfile.tempdir 重定向至 scratch_root/tmp（脱离 C 盘）；仅未设置时补 USERNAME=PC 和 COMSPEC=C:/Windows/System32/cmd.exe；无随机拟合。',
        '固定模型：九升力面、无机身非定常气动；ZONA51 95%弦长点，ELEV=elev +1，AIL=left +1/right -1，单位rad。',
        '静态极限是三个近零k点的偶次外推，不是原生k=0；E10在已核实振型不变的前提下精确使用2*K_E05，并以E10原生特征值独立交叉核对。',
        'MAT的A/B采用16维MASS位移、速度和每滞后16维气动力状态；B有两舵面的位移/速度/加速度6列，Stage3舵机实现须按input_order接入。',
        'physical_coefficients/mass/stiffness属于FRD质心6刚体+Stage1有符号10模态；native_from_physical/physical_from_native给出双向变换；不可直接混用两套坐标。',
        '本轮仅验证给定网格/频带/冻结点的线性开环气弹模型与原生PK一致性；不证明闭环、全弹道、变构过渡、非线性六自由度或工程气动精度。']
    lines += ['本次结果：'+json.dumps(summary.get('conditions', {}), ensure_ascii=False, indent=2)]
    lines += ['执行记录：'+note for note in summary.get('execution_notes', [])]
    if summary.get('failure_reason'): lines += ['失败原因：'+summary['failure_reason']]
    append_section(root/'任务说明.txt', '===== Stage 2：GAF / Roger / 四组合原生 PK =====', '\n'.join(lines))
    append_section(root/'results_analysis/文件说明.txt', '===== Stage 2 产物 =====', '\n'.join([
        'gaf_rfa_Ma1p4_E05/E10.mat、gaf_rfa_Ma4p0_E05/E10.mat：Stage3输入，SI；模型、坐标变换、极点、验证状态和Stage1传感器/翼尖元数据。',
        'stage2_gaf_rfa_summary.json：本次状态、精确工况、原生结束、基底/质量/刚度、RFA及PK检查；失败不表示数值通过。',
        'stage2_pk_comparison.csv：逐组合逐原生振荡根，频率Hz、增长率1/s、阻尼比绝对误差、频率相对误差和MAC。',
        'stage2_rfa_errors.csv：逐工况、train/holdout/final_blind、矩阵块及实虚部的相对RMS/最大逐点误差。',
        'control_source_geometry_check.json：实际带舵偏网格刚性旋转拟合、旋转正向、轴和CAERO几何近似。',
        'stage2_model_selection_Ma*.json、stage2_selected_Ma*.npz：盲检前锁定的候选、参数、模型与是否已盲检；阻止盲检后改参数重选。',
        'stage2_native_Ma*.npz：已对齐22→16投影、MASS/FRD质量刚度和完整原生k/Q数据；final_blind仅选阶后读取。',
        '各PK目录modal_basis_replay.op4为MHH/KHH，modal_gaf_replay.op4按k顺序保存非盲检QHH；分别由INPUTT4的90/101单元读取。',
        'gaf_Ma*/control_geometry.npz：unit-rad D1JE/D2JE及box编号；原生BDF/F06/F04/log/OP2/OP4保留在各独立算例。',
        '完整参数、默认行为、运行示例和边界见父级任务说明.txt的Stage2段；前文Stage1记录保持。']))


def execute(c, *, run=False, postprocess_only=False):
    require(not (run and postprocess_only), '--run and --postprocess-only are mutually exclusive.')
    os.environ.setdefault('USERNAME', 'PC'); os.environ.setdefault('COMSPEC', 'C:/Windows/System32/cmd.exe')
    configure_runtime_temp(c)
    c['_solver_calls'] = 0
    summary = dict(status='READING' if postprocess_only else 'PREPARING', execution_mode=
                   'POSTPROCESS_ONLY' if postprocess_only else 'RUN' if run else 'DRY_RUN', solver_calls_this_invocation=0,
                   config_path=c['config_path'], conditions={}, cases={}, failure_reason=None)
    root = c['output_dir']; analysis = root/'results_analysis'; analysis.mkdir(parents=True, exist_ok=True)
    previous = analysis/'stage2_gaf_rfa_summary.json'
    if previous.is_file():
        summary['execution_notes'] = json.loads(previous.read_text(encoding='utf-8')).get('execution_notes', [])
    try:
        source = stage1_sources(c); points = reference_points(c)
        if not postprocess_only:
            geometry, controls = prepare_aero(c, points, source)
        else:
            controls = json.loads((analysis/'control_source_geometry_check.json').read_text(encoding='utf-8'))
            controls = check_control_geometry(c['stage2_gaf_rfa'], controls['definitions'])
            write_json(analysis/'control_source_geometry_check.json', controls)
            previous = json.loads((analysis/'stage2_gaf_rfa_summary.json').read_text(encoding='utf-8'))
            geometry = previous['geometry']
            for point in points:
                aero = read_bdf_no_xref(root/('gaf_'+point['name'])/'aero.bdf', punch=True)
                require(len(aero.caeros) == c['stage2_gaf_rfa']['expected_caero_patches'] and aero_box_count(aero) == geometry['box_count'],
                        'Existing CAERO mesh differs.')
        summary.update(geometry=geometry, control_sign_status=controls['status'])
        require(geometry['patches'] == c['stage2_gaf_rfa']['expected_caero_patches'],
                f'Expected {c["stage2_gaf_rfa"]["expected_caero_patches"]} patches, actual {geometry["patches"]}; geometric clarification required before solving.')
        if not (run or postprocess_only):
            summary.update(status='PREPARED_NOT_RUN', pending='Native GAF required before PK replay preparation / fitting.')
            return summary
        for point in points:
            name = point['name']; folder = root/('gaf_'+name); k, sets = sampling(point)
            summary['conditions'][name] = {key: point[key] for key in ('mach', 'altitude_m', 'rho', 'speed', 'soundSpeed', 'qbar', 'tau', 'Sref', 'Cref', 'Bref', 'q_consistency_relative_error')}
            summary['conditions'][name].update(k_count=len(k), train_count=len(sets['train']), holdout_count=len(sets['holdout']),
                                             final_blind_count=len(sets['final_blind']), k_min=float(k[0]), k_max=float(k[-1]))
            for child, ks in [('control_export', k), ('base_check', point['base_check_k'])]:
                case = folder/child
                deps = [case/'main_sol145.bdf', case/'flutter_parameters.bdf', folder/'aero.bdf', root/'sol103_E05/structure.bdf']
                if child == 'control_export': deps.append(case/'control_downwash.bdf')
                summary['cases'][name+'/'+child] = solve(c, point, case, ks, deps, run=run,
                                                         mass=source['cases']['E05']['native_mass'])
                write_json(analysis/'stage2_gaf_rfa_summary.json', dict(summary, solver_calls_this_invocation=c['_solver_calls']))
            data, checks = projection_data(c, point, source)
            summary['conditions'][name]['matrix_checks'] = checks
            native = {}
            for variant in ('E05', 'E10'):
                if postprocess_only:
                    case = root/f'pk_replay_{name}_{variant}'; indices = replay_indices(point); ks = k[indices]
                    basis = read_matrices(case/'modal_basis_replay.op4')
                    recovered = read_matrices(case/'modal_gaf_replay.op4')
                    require(rel(basis['MHH'], data['native_mass']) < 1e-13 and
                            rel(basis['KHH'], data['K_'+variant]) < 1e-13 and all(
                                rel(recovered[f'Q{j+1:04d}'], data['raw_Q'][i, :, :16]) < 1e-13 for j, i in enumerate(indices)),
                            'Replay input matrices differ from checked unblinded GAF.')
                else:
                    case, ks = prepare_replay(c, point, variant, data)
                deps = [case/'main_sol145.bdf', case/'modal_basis_replay.op4', case/'modal_gaf_replay.op4']
                summary['cases'][case.name] = solve(c, point, case, ks, deps, run=run, replay=True)
                native[variant] = read_pk_modal_vectors_f06(case/'main_sol145.f06')
            beta, coeff, records = select_model(c, point, data, native)
            selection = commit_selection(c, point, beta, coeff, records)
            read_final_blind(c, point, data)
            errors = []
            for label, indices in sets.items():
                rows = fit_errors(k, data['raw_Q'], coeff, beta, indices)
                errors.extend(dict(condition=name, dataset=label, lag_count=len(beta), **row) for row in rows)
                summary['conditions'][name][label+'_maximum_rms'] = max(r['rms'] for r in rows)
                summary['conditions'][name][label+'_maximum_point'] = max(r['maximum_point'] for r in rows)
            blind_pass = errors_pass([r for r in errors if r['dataset'] == 'final_blind'], c['stage2_gaf_rfa'])
            selection.update(final_blind_evaluated=True, final_blind_pass=blind_pass)
            write_json(analysis/f'stage2_model_selection_{name}.json', selection)
            summary['conditions'][name].update(selected_lag_count=len(beta), final_blind_pass=blind_pass, combinations={})
            summary.setdefault('_errors', []).extend(errors)
            for variant in ('E05', 'E10'):
                check, rows = export_packet(c, point, variant, data, coeff, beta, native[variant], blind_pass)
                summary['conditions'][name]['combinations'][variant] = check
                summary.setdefault('_pk', []).extend(dict(condition=name, variant=variant, **r) for r in rows)
            np.savez_compressed(analysis/f'stage2_native_{name}.npz', **data)
            require(blind_pass, 'Final blind failed; frozen model cannot be tuned against this blind set.')
        summary['status'] = 'PASS'
    except Exception as exc:
        summary.update(status='FAIL', failure_reason=str(exc)[:24000])
    finally:
        summary['solver_calls_this_invocation'] = c['_solver_calls']
        if '_errors' in summary: write_csv(analysis/'stage2_rfa_errors.csv', summary.pop('_errors'))
        if '_pk' in summary: write_csv(analysis/'stage2_pk_comparison.csv', summary.pop('_pk'))
        write_json(analysis/'stage2_gaf_rfa_summary.json', summary)
        documentation(c, summary)
    return summary


def main(argv=None):
    args = parser().parse_args(argv)
    result = execute(load_config(args.config), run=args.run, postprocess_only=args.postprocess_only)
    print(json.dumps({key: result[key] for key in ('status', 'solver_calls_this_invocation', 'failure_reason')}, ensure_ascii=False, indent=2))
    return 0 if result['status'] in ('PASS', 'PREPARED_NOT_RUN') else 1


if __name__ == '__main__':
    raise SystemExit(main())
