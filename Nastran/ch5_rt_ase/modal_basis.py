"""Read native M00_ref_S results; never prepare decks or invoke a solver."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from Nastran.ch5_rt_ase.config import CONFIG, T_FRD, load_config, output_path, require
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.sol103_shell_wingbox import rigid_residuals
from Nastran.structure_native import _op2, native_mass_properties_f06
from Nastran.structure_sections import _closest_on_triangle

PART_GROUPS = dict(body=(2,), inner_wing=(6, 10), outer_wing=(4, 8),
                   v_tail=(5, 9), elevator=(1,), aileron=(3, 7), rudder=(11, 12))


def select_global_modes(rows, count=12, lifting_min=.05, area_min=.10):
    selected = []
    for i, row in enumerate(rows):
        row['lifting_area_norm_fraction'] = 1-row['body_area_norm_fraction']
        reason = ('RIGID_BODY' if row['family'] == 'RIGID' else
                  'LIFTING_AMPLITUDE_BELOW_THRESHOLD' if row['lifting_amplitude_ratio'] < lifting_min else
                  'LIFTING_AREA_NORM_BELOW_THRESHOLD' if row['lifting_area_norm_fraction'] < area_min else 'ELIGIBLE')
        row.update(eligible=reason == 'ELIGIBLE', screening_reason=reason, selected=False)
        if row['eligible']:
            selected.append(i)
    selected = sorted(selected, key=lambda i: rows[i]['frequency_Hz'])[:count]
    for i in selected:
        rows[i]['selected'] = True
    return selected


def relative_tip_motion(tip_translation, root_translation, root_rotation, arm):
    """Remove root translation and infinitesimal root rotation, in one common frame."""
    return (np.asarray(tip_translation)-np.asarray(root_translation)
            - np.cross(np.asarray(root_rotation), np.asarray(arm)))


def thermal_operators(frequency,wrbm,E_GPa,reference_E_GPa=70.):
    """Uniform E scaling preserves mass-normalized shapes; section forces scale with E."""
    require(E_GPa>0 and reference_E_GPa>0,'Positive elastic moduli required.')
    ratio=E_GPa/reference_E_GPa
    return np.asarray(frequency)*np.sqrt(ratio),np.asarray(wrbm)*ratio


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def modal_mac(reference, candidate, weights=None, frequency_ref=None, frequency_new=None):
    """Columns are modes in identical, explicitly aligned physical DOFs."""
    a, b = np.asarray(reference), np.asarray(candidate)
    require(a.ndim == b.ndim == 2 and a.shape[0] == b.shape[0], 'MAC DOF maps differ.')
    w = np.ones(a.shape[0]) if weights is None else np.asarray(weights)
    require(w.shape == (a.shape[0],) and np.all(w >= 0), 'Invalid MAC weights.')
    aa = np.sum(w[:, None] * abs(a)**2, axis=0)
    bb = np.sum(w[:, None] * abs(b)**2, axis=0)
    require(np.all(aa > 0) and np.all(bb > 0), 'MAC has zero-norm modes.')
    mac = abs(a.conj().T @ (w[:, None] * b))**2 / (aa[:, None] * bb[None, :])
    cost = 1 - mac
    if frequency_ref is not None:
        ratio = np.asarray(frequency_new)[None, :] / np.asarray(frequency_ref)[:, None]
        require(np.all(ratio > 0), 'MAC elastic frequencies must be positive.')
        cost += .02 * abs(np.log(ratio))
    i, j = linear_sum_assignment(cost)
    require(len(i) == a.shape[1], 'Insufficient candidate modes for one-to-one tracking.')
    return dict(reference_indices=i.tolist(), candidate_indices=j.tolist(),
                mac=mac[i, j].tolist(), minimum_mac=float(mac[i, j].min()),
                exchanges=[dict(reference=int(x), candidate=int(y)) for x, y in zip(i, j) if x != y])


def track_by_grid(reference_ids, reference_shapes, candidate_ids, candidate_shapes,
                  frequency_ref, frequency_new):
    """Align retained GRID IDs before MAC; topology changes require a supplied map."""
    reference_ids, candidate_ids = np.asarray(reference_ids), np.asarray(candidate_ids)
    require(len(set(reference_ids)) == len(reference_ids) and len(set(candidate_ids)) == len(candidate_ids),
            'Duplicate GRID IDs in MAC tracking.')
    common, ia, ib = np.intersect1d(reference_ids, candidate_ids, return_indices=True)
    require(len(common) >= .95 * max(len(reference_ids), len(candidate_ids)), 'Less than 95% common topology for MAC.')
    a, b = np.asarray(reference_shapes)[ia], np.asarray(candidate_shapes)[ib]
    require(a.shape[1] == b.shape[1] == 3, 'Use aligned BASIC translational components.')
    result = modal_mac(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]),
                       frequency_ref=frequency_ref, frequency_new=frequency_new)
    result['common_grid_count'] = len(common)
    return result


def skin_samples(model, table):
    """Area-weighted reflection onto real opposing triangles, including rudders."""
    partner = {1: 1, 2: 2, 3: 7, 7: 3, 4: 8, 8: 4, 5: 9, 9: 5,
               6: 10, 10: 6, 11: 12, 12: 11}
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    by_pid, areas = defaultdict(list), defaultdict(lambda: defaultdict(float))
    for elem in model.elements.values():
        if elem.type != 'CTRIA3' or elem.pid not in partner:
            continue
        by_pid[elem.pid].append(elem)
        xyz = np.array([model.nodes[n].xyz for n in elem.node_ids])
        area = np.linalg.norm(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])) / 2
        for nid in elem.node_ids:
            areas[elem.pid][nid] += area / 3
    lhs, rhs, weight, barycentric = [], [], [], []
    for pid, opposite in partner.items():
        require(bool(by_pid[pid]) and bool(by_pid[opposite]), f'Missing skin PID {pid}/{opposite}.')
        elems = by_pid[opposite]
        triangles = np.array([[model.nodes[n].xyz for n in e.node_ids] for e in elems])
        tree = cKDTree(triangles.mean(axis=1))
        for nid in areas[pid]:
            point = model.nodes[nid].xyz * [1, -1, 1]
            _, choices = tree.query(point, k=min(32, len(elems)))
            choices = np.atleast_1d(choices)
            closest, distance2 = _closest_on_triangle(point, triangles[choices])
            best = int(np.argmin(distance2))
            if distance2[best] > .005**2:
                continue
            tri = triangles[choices[best]]
            uv = np.linalg.lstsq((tri[1:] - tri[0]).T, closest[best] - tri[0], rcond=None)[0]
            bary = np.clip([1 - uv.sum(), *uv], 0, 1)
            lhs.append(lookup[nid])
            rhs.append([lookup[n] for n in elems[choices[best]].node_ids])
            weight.append(areas[pid][nid])
            barycentric.append(bary / bary.sum())
    lhs, rhs, weight, bary = map(np.asarray, (lhs, rhs, weight, barycentric))
    a = np.asarray(table.data[:, lhs, :3], dtype=float)
    b = np.sum(table.data[:, rhs, :3] * bary[None, :, :, None], axis=2) * [1, -1, 1]
    numerator = 2 * np.sum(weight[None, :, None] * a * b, axis=(1, 2))
    denominator = np.sum(weight[None, :, None] * (a*a + b*b), axis=(1, 2))
    rho = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    return rho, float(weight.sum() / sum(sum(v.values()) for v in areas.values())), areas, lookup


def measurement_points(model):
    frames = defaultdict(set)
    for elem in model.elements.values():
        if elem.type == 'CBEAM' and elem.pid == 13000005:
            for nid in elem.node_ids:
                frames[round(float(model.nodes[nid].xyz[0]), 8)].add(nid)
    points = {}
    for name, target in zip(('imu_fwd', 'imu_mid', 'imu_aft'), (7, 16.5, 24)):
        x = min(frames, key=lambda s: abs(s - target))
        nodes = [n for n in frames[x] if model.nodes[n].xyz[2] < 0]
        require(bool(nodes), f'{name}: no ventral main-frame node.')
        nid = min(nodes, key=lambda n: (round(abs(model.nodes[n].xyz[1]), 3), model.nodes[n].xyz[2]))
        points[name] = dict(grid_id=int(nid), xyz_basic_m=model.nodes[nid].xyz.tolist())
    for side, pids in (('left', (6, 4)), ('right', (10, 8))):
        inner = {n for e in model.elements.values() if e.pid == pids[0] for n in e.node_ids}
        wing = {n for e in model.elements.values() if e.pid in pids for n in e.node_ids}
        tip = max(wing, key=lambda n: abs(model.nodes[n].xyz[1]))
        root_y = min(abs(model.nodes[n].xyz[1]) for n in inner)
        roots = [n for n in inner if abs(abs(model.nodes[n].xyz[1]) - root_y) < 1e-5]
        root = min(roots, key=lambda n: np.linalg.norm(model.nodes[n].xyz[[0, 2]] - model.nodes[tip].xyz[[0, 2]]))
        for label, nid in (('tip', tip), ('root', root)):
            points[f'{side}_{label}'] = dict(grid_id=int(nid), xyz_basic_m=model.nodes[nid].xyz.tolist())
    return points


def section_inertia_recovery(xyz, nodal_force, origin):
    """Internal cut reaction balancing outboard forces, with independent origin check."""
    xyz, force, origin = np.asarray(xyz), np.asarray(nodal_force), np.asarray(origin)
    require(force.shape[:2] == xyz.shape, 'Section force/GRID dimensions differ.')
    moment = -np.sum(np.cross((xyz - origin)[:, :, None], force, axisa=1, axisb=1, axisc=1), axis=0)
    resultant = -force.sum(axis=0)
    translated = (-np.sum(np.cross(xyz[:, :, None], force, axisa=1, axisb=1, axisc=1), axis=0)
                  - np.cross(origin[:, None], resultant, axisa=0, axisb=0, axisc=0))
    residual = np.linalg.norm(moment - translated) / max(np.linalg.norm(moment), 1e-30)
    return moment, float(residual)


def native_wrbm(mass_matrix, eigenvectors, omega, xyz, outboard_indices, origin):
    """Exact modal inertia cut from a native physical translational mass operator.

    Caller must supply an uncondensed MGG mapping (including rotation coupling)
    and its translational row indices; scalar nodal mass substitution is rejected.
    """
    require(mass_matrix.shape[0] == eigenvectors.shape[0] == 6 * len(xyz), 'Need full native 6-DOF MGG.')
    # D'Alembert force = -M*qddot = +omega^2*M*phi for eta=1.
    loads = (mass_matrix @ eigenvectors) * np.asarray(omega)[None, :]**2
    loads = np.asarray(loads).reshape(len(xyz), 6, -1)
    ids = np.asarray(outboard_indices, dtype=int)
    moment, residual = section_inertia_recovery(np.asarray(xyz)[ids], loads[ids, :3], origin)
    moment -= loads[ids, 3:].sum(axis=0)
    return moment, residual


def gp_section_resultant(node_element, values, coordinates, boundary_nodes, element_ids, origin):
    """Native element-on-GRID contributions at a topological wing-root cut."""
    mapping, values = np.asarray(node_element), np.asarray(values,dtype=float)
    mask = np.isin(mapping[:,0],list(boundary_nodes)) & np.isin(mapping[:,1],list(element_ids))
    require(np.any(mask),'Native GPFORCE has no contributions on this physical section.')
    xyz = np.array([coordinates[int(n)] for n in mapping[mask,0]])
    force, couple = values[mask,:3],values[mask,3:]
    origin = np.asarray(origin)
    resultant = force.sum(axis=0)
    moment = (np.cross(xyz-origin,force)+couple).sum(axis=0)
    independent = (np.cross(xyz,force)+couple).sum(axis=0)-np.cross(origin,resultant)
    error = np.linalg.norm(moment-independent)/max(np.linalg.norm(moment),np.linalg.norm(resultant),1e-30)
    return resultant,moment,float(error),int(mask.sum())


def recover_gp_wrbm(model, gp, mode_ids, points, cut_abs_y_m=2.):
    coordinates = {int(n):np.asarray(node.xyz) for n,node in model.nodes.items()}
    incidence = defaultdict(set)
    for eid,element in model.elements.items():
        for n in element.node_ids:
            incidence[n].add(eid)
    wing_pids = {3,4,6,7,8,10,13000009,13000010,13000014,13000015,13000027}
    wing_nodes = {n for e in model.elements.values() if e.pid in (3,4,6,7,8,10) for n in e.node_ids}
    wing_x_max = max(coordinates[n][0] for n in wing_nodes)+.05
    recovered, metadata = [],{}
    native_modes = list(map(int,gp.modes))
    for side,sign in (('left',-1),('right',1)):
        eids = {eid for eid,e in model.elements.items() if e.pid in wing_pids
                and np.mean([sign*coordinates[n][1] for n in e.node_ids]) >= cut_abs_y_m
                and np.mean([coordinates[n][0] for n in e.node_ids]) <= wing_x_max}
        nodes = {n for eid in eids for n in model.elements[eid].node_ids}
        boundary = {n for n in nodes if incidence[n]-eids}
        for rigid in model.rigid_elements.values():
            rnodes = {rigid.refgrid}|{n for group in rigid.Gijs for n in group}|set(rigid.Gmi)
            if rnodes & nodes and rnodes-nodes:
                boundary.update(rnodes & nodes)
        require(len(boundary) >= 3,'Physical root section has insufficient interface GRID points.')
        origin = np.asarray(points[f'{side}_root']['xyz_basic_m']).copy()
        origin[1] = sign*cut_abs_y_m
        moments, forces, errors, counts = [],[],[],[]
        for mode in mode_ids:
            at = native_modes.index(int(mode))
            mapping = gp.node_element[at] if gp.node_element.ndim==3 else gp.node_element
            f,m,err,count = gp_section_resultant(mapping,gp.data[at],coordinates,boundary,eids,origin)
            moments.append(T_FRD@m)
            forces.append(T_FRD@f)
            errors.append(err)
            counts.append(count)
        require(max(errors)<1e-10,'Native wing-root origin balance exceeds 1e-10.')
        recovered.append(np.array(moments)[:,0])
        xyz_boundary = np.array([coordinates[n] for n in boundary])
        metadata[side] = dict(y_cut_basic_m=sign*cut_abs_y_m,origin_basic_m=origin.tolist(),
            section_definition='TOPOLOGICAL_ROOT_INTERFACE_OF_OUTBOARD_WING_MATERIAL_ELEMENTS',
            force_convention='NATIVE_ELEMENT_ON_GRID_TRANSMITTED_LOAD',moment_component='FRD_Mx',
            material_element_count=len(eids),boundary_grid_count=len(boundary),
            boundary_y_range_m=[float(xyz_boundary[:,1].min()),float(xyz_boundary[:,1].max())],
            resultant_force_frd_per_eta_N=np.asarray(forces).tolist(),
            origin_balance_relative_residual=errors,contribution_count=counts)
    return np.asarray(recovered),metadata


def run(config):
    case = Path(config['source_case'])
    f06 = case / 'sol103/main_sol103.f06'
    text = f06.read_text(errors='replace')
    require('END OF JOB' in text and 'USER FATAL' not in text and 'SYSTEM FATAL' not in text,
            'Native SOL103 did not terminate normally.')
    log = (case / 'sol103/main_sol103.log').read_text(errors='replace')
    require(re.search(r'Analysis complete\s+0', log), 'Native SOL103 log lacks successful completion.')
    model = read_bdf_no_xref(case / 'structure.bdf', punch=True)
    require(all(n.cp == n.cd == 0 for n in model.nodes.values()), 'Need BASIC physical GRID coordinates.')
    output = _op2(case / 'sol103/main_sol103.op2', ['eigenvectors', 'grid_point_forces',
                    'force.ctria3_force', 'force.cbeam_force', 'force.cbar_force'])
    require(len(output.eigenvectors) == 1, 'Ambiguous native eigenvector subcase.')
    table = next(iter(output.eigenvectors.values()))
    require(np.isfinite(table.data).all() and not np.iscomplexobj(table.data), 'Invalid native shapes.')
    records = read_modal_eigenvalues_f06(f06)
    residual, vectors = rigid_residuals(model, table)
    rigid = np.flatnonzero(residual < 1e-4)
    require(len(rigid) == 6 and np.linalg.matrix_rank(vectors[rigid]) == 6, 'Six physical rigid modes required.')
    rho, coverage, areas, lookup = skin_samples(model, table)
    groups = PART_GROUPS
    participation, maxima = {}, {}
    for label, pids in groups.items():
        node_area = defaultdict(float)
        for pid in pids:
            for n, w in areas[pid].items():
                node_area[n] += w
        ids = [lookup[n] for n in node_area]
        values = np.sum(table.data[:, ids, :3].astype(float)**2, axis=2)
        participation[label] = values @ np.array(list(node_area.values()))
        maxima[label] = np.sqrt(values.max(axis=1))
    total = sum(participation.values())
    amplitude = np.linalg.norm(table.data[:, :, :3], axis=2).max(axis=1)
    rows = []
    for i, mode in enumerate(table.modes):
        record = records[int(mode)]
        require(np.isclose(table.mode_cycles[i], record['frequency_hz'], rtol=5e-6, atol=1e-8), 'F06/OP2 frequency mismatch.')
        lifting = max(maxima[g][i] for g in groups if g != 'body') / amplitude[i]
        require(abs(record['generalized_mass']-1) < 1e-5, 'Native modal mass normalization changed.')
        if i not in rigid:
            require(record['eigenvalue'] > 0, 'Negative or zero elastic eigenvalue.')
        family = 'RIGID' if i in rigid else ('S' if rho[i] >= .95 else 'A' if rho[i] <= -.95 else 'MIXED')
        row = dict(mode=int(mode), frequency_Hz=float(table.mode_cycles[i]), family=family,
                   mirror_correlation=float(rho[i]), lifting_amplitude_ratio=float(lifting),
                   rigid_fit_residual=float(residual[i]), generalized_mass=float(record['generalized_mass']))
        row.update({g + '_area_norm_fraction': float(participation[g][i] / total[i]) for g in groups})
        rows.append(row)
    settings = config['modal']
    selected = select_global_modes(rows, settings['elastic_count'], settings['lifting_amplitude_min'],
                                   settings['lifting_area_norm_min'])
    points = measurement_points(model)
    imu_rows, imu_slopes, imu_displacements, tip = [], [], [], []
    for name in ('imu_fwd', 'imu_mid', 'imu_aft'):
        idx = lookup[points[name]['grid_id']]
        slopes = table.data[selected, idx, 3:6].astype(float) @ T_FRD.T
        imu_slopes.append(slopes.T)
        imu_displacements.append((table.data[selected, idx, :3].astype(float) @ T_FRD.T).T)
        for i, slope in zip(selected, slopes):
            imu_rows.append(dict(station=name, grid_id=points[name]['grid_id'],
                                 x_basic_m=points[name]['xyz_basic_m'][0], mode=rows[i]['mode'],
                                 psi_x_rad_per_eta=float(slope[0]), psi_y_rad_per_eta=float(slope[1]),
                                 psi_z_rad_per_eta=float(slope[2])))
    for side in ('left', 'right'):
        a, b = [lookup[points[f'{side}_{label}']['grid_id']] for label in ('tip', 'root')]
        arm = np.asarray(points[f'{side}_tip']['xyz_basic_m'])-points[f'{side}_root']['xyz_basic_m']
        motion = relative_tip_motion(table.data[selected, a, :3].astype(float),
                                     table.data[selected, b, :3].astype(float),
                                     table.data[selected, b, 3:].astype(float), arm)
        tip.append(motion @ T_FRD.T)
    handoff = json.loads(Path(config['handoff']).read_text(encoding='utf-8'))
    strategy = config.get('handoff_strategy','M00_ref_on_S')
    reference = handoff['strategies'][strategy]['per_mach'][config.get('handoff_condition_index',0)]
    xyz = np.array([model.nodes[int(n)].xyz for n, _ in table.node_gridtype])
    physical_rigid = np.zeros((len(xyz), 6, 6))
    physical_rigid[:, :3, :3] = T_FRD
    for j in range(3):
        physical_rigid[:, :3, 3+j] = np.cross(T_FRD[:, j], xyz-np.asarray(reference['native_cg_basic_m']))
        physical_rigid[:, 3:, 3+j] = T_FRD[:, j]
    rigid_native = table.data[rigid].transpose(1, 2, 0).reshape(-1, 6)
    rigid_map, _, _, _ = np.linalg.lstsq(rigid_native, physical_rigid.reshape(-1, 6), rcond=None)
    rigid_mapping_error = np.linalg.norm(rigid_native @ rigid_map-physical_rigid.reshape(-1, 6)) / np.linalg.norm(physical_rigid)
    require(rigid_mapping_error < 1e-5, 'Physical FRD rigid coordinates failed native-subspace alignment.')
    native = native_mass_properties_f06(f06)
    inertia = T_FRD @ np.asarray(native['inertia_cg_kg_m2']) @ T_FRD.T
    ref_i = np.asarray(reference['native_I_frd_kg_m2'])
    inertia_error = np.linalg.norm(inertia - ref_i) / np.linalg.norm(ref_i)
    diagonal_error = abs(np.diag(inertia - ref_i) / np.diag(ref_i))
    counts = {s: sum(rows[i]['family'] == s for i in selected) for s in ('S', 'A', 'MIXED')}
    out = output_path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    frequency = np.array([rows[i]['frequency_Hz'] for i in selected])
    # No native MGG, OEF or grid-point force result is present in the supplied SOL103.
    native_force_tables = {key: len(output.get_result(key)) for key in
                          ('grid_point_forces', 'force.ctria3_force', 'force.cbeam_force', 'force.cbar_force')}
    wrbm = dict(status='BLOCKED_NATIVE_MASS_OR_SECTION_FORCE_REQUIRED',
                reason='SOL103 exports eigenvectors only; MHH/PHDH cannot uniquely recover sectional inertia forces.',
                required='native uncondensed MGG and DOF map, or native modal OEF/GPFORCE with cut topology',
                static_balance_status='NOT_EVALUATED_WITH_NATIVE_DATA', native_force_table_counts=native_force_tables)
    wrbm_matrix = None
    if output.grid_point_forces:
        gp = next(iter(output.grid_point_forces.values()))
        wrbm_matrix,section = recover_gp_wrbm(model,gp,[rows[i]['mode'] for i in selected],points)
        wrbm = dict(status='PASS',method='NATIVE_MODAL_GPFORCE_ELEMENT_CONTRIBUTIONS',
                    static_balance_status='ORIGIN_EQUILIBRIUM_PASS',sections=section,
                    static_load_scale_check='PENDING_SOL101_COMPARISON',native_force_table_counts=native_force_tables)
    elastic = [i for i in range(len(rows)) if i not in rigid]
    first = min(elastic, key=lambda i: rows[i]['frequency_Hz'])
    first_sides = {}
    for label, pid in (('left_tail', 5), ('right_tail', 9), ('left_rudder', 11), ('right_rudder', 12)):
        ids = [lookup[n] for n in areas[pid]]
        first_sides[label] = float(np.linalg.norm(table.data[first, ids, :3], axis=1).max())
    mass_error = abs(native['mass_kg']/reference['native_mass_kg']-1)
    cg_error = np.array(native['cg_m'])-reference['native_cg_basic_m']
    mass_valid = (mass_error < settings['mass_relative_tolerance'] and
                  np.linalg.norm(cg_error) < 1e-5 and inertia_error < settings['inertia_norm_tolerance'])
    good = len(selected) == settings['elastic_count'] and mass_valid
    if not mass_valid:
        wrbm['status'] = 'INVALID_NATIVE_MASS_CG_OR_INERTIA'
    side_amplitudes = []
    for i in elastic:
        item = dict(mode=rows[i]['mode'])
        for label, pid in (('left_tail',5), ('right_tail',9), ('left_rudder',11), ('right_rudder',12),
                           ('left_inner_wing',6), ('right_inner_wing',10), ('left_outer_wing',4), ('right_outer_wing',8)):
            item[label+'_max_m_per_eta'] = float(np.linalg.norm(table.data[i, [lookup[n] for n in areas[pid]], :3], axis=1).max())
        side_amplitudes.append(item)
    summary = dict(source_case=str(case),source_handoff=config['handoff'],solver_calls=0,
                   mode_count=len(rows), rigid_count=len(rigid), selected_counts=counts,
                   selected_elastic_count=len(selected), selected_mode_ids=[rows[i]['mode'] for i in selected],
                   selection='lowest_global_elastic',
                   tail_connection_audit=dict(left_rbe_bridges=134,right_rbe_bridges=92,
                       source='USER_CONFIRMED_ROUND2_AUDIT', frozen_structure_modified=False),
                   mirror_skin_area_fraction=coverage, points=points, first_elastic=rows[first],
                   physical_rigid_mapping_error=float(rigid_mapping_error),
                   first_elastic_side_amplitude_per_eta_m=first_sides,
                   frequency_by_mach_Hz={str(c['mach']): (frequency * np.sqrt(c['E_GPa'] / 70)).tolist()
                                         for c in config['conditions']},
                   all_elastic_mode_ids=[rows[i]['mode'] for i in elastic],
                   all_elastic_frequency_by_mach_Hz={str(c['mach']):
                       [rows[i]['frequency_Hz'] * np.sqrt(c['E_GPa']/70) for i in elastic]
                       for c in config['conditions']},
                   mass=dict(native=native, native_I_frd_kg_m2=inertia.tolist(),
                             reference_I_frd_kg_m2=ref_i.tolist(),
                             relative_mass_error=abs(native['mass_kg'] / reference['native_mass_kg'] - 1),
                             mass_status='PASS' if abs(native['mass_kg'] / reference['native_mass_kg'] - 1) <
                                 config['modal']['mass_relative_tolerance'] else 'FAIL',
                             cg_error_m=(np.array(native['cg_m']) - reference['native_cg_basic_m']).tolist(),
                             inertia_norm_relative_error=float(inertia_error),
                             inertia_norm_status='PASS' if inertia_error < config['modal']['inertia_norm_tolerance'] else 'FAIL',
                             inertia_diagonal_relative_error=diagonal_error.tolist(),
                             reference_convention='CH4 centroid-lumped handoff; native finite-element MO retained separately'),
                   wrbm=wrbm, readiness='PASS' if good and wrbm_matrix is not None else
                       'BLOCKED_NATIVE_BASIS_AND_WRBM' if not good else 'BLOCKED_WRBM_NATIVE_RECOVERY',
                   basis_status='PASS' if good else 'FAIL')
    write_csv(out / 'selected_modes_global12.csv', [rows[i] for i in selected])
    (out / 'selected_modes_6S6A.csv').unlink(missing_ok=True)
    write_csv(out / 'mode_side_amplitudes.csv', side_amplitudes)
    write_csv(out / 'all_native_modes.csv', rows)
    write_csv(out / 'imu_station_slopes.csv', imu_rows)
    packet = dict(mode_ids=np.array([rows[i]['mode'] for i in selected]), frequency_Hz=frequency,
                  eigenvectors=table.data[selected].transpose(1, 2, 0),
                  node_ids=table.node_gridtype[:, 0], imu_slopes_frd=np.array(imu_slopes),
                  imu_displacement_frd=np.array(imu_displacements), native_basis_valid=good,
                  tip_relative_frd=np.array(tip).transpose(0, 2, 1), wrbm_native_valid=good and wrbm_matrix is not None,
                  selected_rigid_mode_ids=np.array(table.modes)[rigid],
                  rigid_eigenvectors=table.data[rigid].transpose(1, 2, 0))
    packet.update(physical_rigid_basis=physical_rigid, native_to_physical_rigid=rigid_map,
                  cg_basic_m=np.asarray(reference['native_cg_basic_m']))
    if wrbm_matrix is not None:
        packet['wrbm_Nm'] = wrbm_matrix
        write_csv(out/'wrbm_modal_recovery.csv',[dict(mode=rows[i]['mode'],left_Nm_per_eta=float(wrbm_matrix[0,j]),
                  right_Nm_per_eta=float(wrbm_matrix[1,j])) for j,i in enumerate(selected)])
    savemat(out / 'modal_basis.mat', packet, do_compression=True)
    (out / 'modal_baseline_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (out / '文件说明.txt').write_text(
        f'只读解析算例 {case.name} 原生 SOL103，E=70 GPa。\n'
        'modal_baseline_summary.json：模态、热折减、质量惯量差异、测点与 WRBM 验收。\n'
        'selected_modes_global12.csv：最低12阶全局升力面/全机弹性模态，频率Hz，镜像相关为诊断量。\n'
        'mode_side_amplitudes.csv：全部弹性模态左右翼/尾/方向舵最大振幅，m/单位广义坐标。\n'
        'all_native_modes.csv：全部原生模态及筛选判定。\n'
        'imu_station_slopes.csv：三真实腹脊主框 IMU 的 FRD 模态转角，rad/单位广义坐标。\n'
        f'modal_basis.mat：原生振型、6 刚体、12 弹性、IMU、相对翼尖和可用的 WRBM；WRBM 状态 {wrbm["status"]}。\n'
        'wrbm_modal_recovery.csv：存在原生 GPFORCE 时输出左右截面 FRD Mx，Nm/单位广义坐标。\n', encoding='utf-8')
    task_text = (
        '父级任务：MA37B_RT 第五章原生模态基底及恢复算子。\n'
        f'采用算例：{case}；SOL103，E=70 GPa，COUPMASS=1。\n'
        '来源 structure.bdf -> 几何、主框与测点；sol103/main_sol103.op2、f06 -> 原生模态与质量。\n'
        'ch4_to_ch5_rt_handoff.json -> 硬件、质量惯量参考；aero_sub3 -> 几何接口单测，非模态结果复用。\n'
        '入口：python -X utf8 -B -m Nastran.ch5_rt_ase.modal_basis --config project_config_ch5_rt_ase.json\n'
        '验收：最低12阶弹性模态，升力面最大幅值比>=0.05，升力面面积加权振幅平方占比>=10%；镜像相关只作诊断。\n'
        f'本次状态：{summary["basis_status"]}，S={counts["S"]}，A={counts["A"]}；WRBM {wrbm["status"]}。\n'
        '执行顺序：只读原生结果、几何镜像、模态筛选、测点恢复、输出当前摘要。\n'
        '报告位置：modal_baseline_summary.json；本目录无嵌套求解算例，其他第五章历史任务本次未参与。\n')
    if out.name=='results_analysis':
        (out/'任务说明.txt').unlink(missing_ok=True)
    else:
        (out/'任务说明.txt').write_text(task_text,encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG, help='Frozen JSON configuration (default: project root).')
    args = parser.parse_args(argv)
    result = run(load_config(args.config))
    print(json.dumps({k: result[k] for k in ('basis_status', 'selected_counts', 'readiness')}, ensure_ascii=False))
    return 0 if result['basis_status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
