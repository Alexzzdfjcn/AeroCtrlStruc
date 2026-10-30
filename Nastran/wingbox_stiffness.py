"""Native SOL101 bending/torsion tests of the current MA37 shell wing box."""

from __future__ import annotations

import copy
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.output_layout import describe_task_directory, open_result, output_entry, write_result_text
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.wingbox_root_constraints import dependent_dofs, prepare_clamp, rigid_nodes, write_structure
from Nastran.runner import run_nastran
from Nastran.structure_native import _op2
from Nastran.structure_sections import SKIN_PIDS, _model_mass
from Nastran.structure_trim import _read_structure


LABEL = 'SHELL_WINGBOX_STIFFNESS_DIAGNOSIS'
WING_ROLES = {'internal_wing_spar_web', 'internal_wing_rib_panel'}
SIDE_PARTS = {'left': ('l_wing', 'l_m_wing'), 'right': ('r_wing', 'r_m_wing')}
AMPLITUDE = 1000.


def write_rows(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with open_result(Path(path), 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def fit_motion(points, translations):
    points = np.asarray(points, dtype=float)
    translations = np.asarray(translations, dtype=float)
    design, scale = rigid_patch_matrix(points, points.mean(axis=0))
    if len(points) < 3 or np.linalg.matrix_rank(design, tol=1e-9) < 6:
        raise ValueError('A non-collinear section is needed to measure translation and twist.')
    value = np.linalg.lstsq(design, translations.ravel(), rcond=None)[0]
    residual = translations - (design @ value).reshape(-1, 3)
    return np.r_[value[:3], value[3:]/scale], float(np.sqrt(np.mean(residual**2)))


def section_forces(points, force, moment):
    """Work-conjugate to fit_motion, without a new kinematic constraint."""
    points = np.asarray(points, dtype=float)
    design, scale = rigid_patch_matrix(points, points.mean(axis=0))
    if len(points) < 3 or np.linalg.matrix_rank(design, tol=1e-9) < 6:
        raise ValueError('The loading section cannot transmit all requested resultants.')
    target = np.r_[force, np.asarray(moment)/scale]
    forces = np.linalg.lstsq(design.T, target, rcond=None)[0].reshape(-1, 3)
    actual = np.r_[forces.sum(axis=0),
                   np.cross(points-points.mean(axis=0), forces).sum(axis=0)]
    if not np.allclose(actual, np.r_[force, moment], atol=1e-8, rtol=1e-10):
        raise ValueError('The distributed tip load lost force or moment balance.')
    return forces


def relative_motion(root, root_motion, center, motion):
    translation = motion[:3]-root_motion[:3]-np.cross(root_motion[3:], center-root)
    return np.r_[translation, motion[3:]-root_motion[3:]]


def clean_model(source):
    model = copy.deepcopy(source)
    for name in ('spcs', 'spcadds', 'mpcs', 'mpcadds', 'suport1', 'loads',
                 'load_combinations', 'methods', 'params'):
        getattr(model, name).clear()
    model.suport.clear()
    model.case_control_deck = None
    return model


def extract_wing(source, roles, side):
    parts = set(SIDE_PARTS[side])
    pids = {SKIN_PIDS[part] for part in parts}
    model = clean_model(source)
    model.elements = {eid: e for eid, e in model.elements.items() if e.pid in pids or
        (eid in roles and roles[eid][0] in WING_ROLES and parts.intersection(roles[eid][1]))}
    used = {n for e in model.elements.values() for n in e.node_ids}
    connections = {}
    for eid, card in model.rigid_elements.items():
        if card.refgrid not in used:
            continue
        if not rigid_nodes(card).issubset(used):
            raise ValueError(f'RBE3 {eid} crosses the local material boundary; it cannot be silently dropped.')
        connections[eid] = card
    model.rigid_elements = connections
    model.nodes = {n: node for n, node in model.nodes.items() if n in used}
    # The actual wing/fuselage material interface, rather than four probe corners.
    fuselage = {n for e in source.elements.values() if e.pid == SKIN_PIDS['fuselage']
                for n in e.node_ids}
    carrythrough = {n for eid, (role, _) in roles.items()
        if role == 'internal_wing_root_carrythrough_web' for n in source.elements[eid].node_ids}
    clamp = sorted(used.intersection(fuselage | carrythrough))
    if len(clamp) < 6:
        raise ValueError('The actual wing root material interface is incomplete.')
    return model, clamp


def localize_interface(model, measurements):
    rows = []
    for side, measurement in measurements.items():
        station = measurement['stations']
        index = next(i for i, s in enumerate(station) if s['name'] == 'interface')
        lo, hi = sorted((abs(station[index-1]['center'][1]), abs(station[index+1]['center'][1])))
        sign = measurement['sign']
        for card in model.rigid_elements.values():
            if card.refgrid not in measurement['material_nodes']:
                continue
            ref = np.asarray(model.nodes[card.refgrid].xyz)
            if ref[1]*sign < 0 or not lo <= abs(ref[1]) <= hi:
                continue
            ids = list(dict.fromkeys(n for group in card.Gijs for n in group))
            k = max(3, (len(ids)+1)//2)
            kept = sorted(ids, key=lambda n: (np.linalg.norm(model.nodes[n].xyz-ref), n))[:k]
            reason = 'UNCHANGED_MINIMUM_PATCH'
            if len(kept) < len(ids):
                design, _ = rigid_patch_matrix([model.nodes[n].xyz for n in kept], ref)
                if np.linalg.matrix_rank(design, tol=1e-9) < 6:
                    reason = 'UNCHANGED_RANK_DEFICIENT_SUBSET'
                else:
                    reason = 'LOCALIZED_ORIGINAL_SUPPORTS'
                    for j, group in enumerate(card.Gijs):
                        card.Gijs[j] = [n for n in group if n in set(kept)]
                    triples = [(w, c, g) for w, c, g in zip(card.weights, card.comps, card.Gijs) if g]
                    card.weights, card.comps, card.Gijs = map(list, zip(*triples))
            rows.append(dict(side=side, rbe3=card.eid, reference_grid=card.refgrid,
                original_supports=len(ids), new_supports=sum(map(len, card.Gijs)),
                ref_x_m=ref[0], ref_y_m=ref[1], ref_z_m=ref[2], status=reason))
    return rows


def read_measurements(model, layout, roles):
    with Path(layout).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    measurements = {}
    for side, parts in SIDE_PARTS.items():
        chain = '_'.join(parts)
        station_rows = sorted((r for r in rows if r['chain'] == chain and r['station_index'].strip()),
                              key=lambda r: int(r['station_index']))
        stations = []
        for row in station_rows:
            ids = [int(row[k]) for k in ('front_lower_grid', 'front_upper_grid', 'rear_lower_grid', 'rear_upper_grid')]
            xyz = np.array([model.nodes[n].xyz for n in ids])
            fit_motion(xyz, np.zeros_like(xyz))
            stations.append(dict(name=row['station_name'], nodes=ids, xyz=xyz,
                                 center=xyz.mean(axis=0)))
        if len(stations) < 3:
            raise ValueError('Missing actual wing box station records.')
        skin = {n for e in model.elements.values() if e.pid == SKIN_PIDS[parts[1]] for n in e.node_ids}
        ytip = max(abs(model.nodes[n].xyz[1]) for n in skin)
        ids = sorted(n for n in skin if abs(abs(model.nodes[n].xyz[1])-ytip) < 1e-5)
        xyz = np.array([model.nodes[n].xyz for n in ids])
        try:
            fit_motion(xyz, np.zeros_like(xyz))
            tip = dict(name='geometric_tip', nodes=ids, xyz=xyz, center=xyz.mean(axis=0))
        except ValueError:
            tip = stations[-1]
        if tip['name'] == 'geometric_tip':
            stations.append(tip)
        root = stations[0]
        measurements[side] = dict(side=side, sign=-1 if side == 'left' else 1,
            root=root, tip=tip, stations=stations, geometric_tip_y_m=ytip,
            length_m=abs(tip['center'][1]-root['center'][1]),
            material_nodes={n for eid, e in model.elements.items()
                if e.pid in {SKIN_PIDS[p] for p in parts} or (eid in roles
                    and roles[eid][0] in WING_ROLES and set(parts).intersection(roles[eid][1]))
                for n in e.node_ids})
    return measurements


def assembly_fixture(model, roles, root_center_x):
    frames = defaultdict(set)
    for eid, (role, _) in roles.items():
        if role == 'internal_fuselage_frame':
            e = model.elements[eid]
            x = round(float(np.mean([model.nodes[n].xyz[0] for n in e.node_ids])), 5)
            frames[x].update(e.node_ids)
    x = min(frames, key=lambda value: abs(value-root_center_x))
    reference_nodes = frames[x]
    ids = {n for card in model.rigid_elements.values() if card.refgrid in reference_nodes
           for group in card.Gijs for n in group}
    if len(ids) < 6:
        raise ValueError('The closed fuselage frame has no complete material support patch.')
    return sorted(ids), dict(frame_x_m=x, frame_nodes=len(reference_nodes), skin_patch_nodes=len(ids))


def prepare_deck(directory, model, clamp, measurements, sides, *, scaling=False):
    directory.mkdir(parents=True, exist_ok=True)
    fixture = prepare_clamp(model, clamp)
    model.add_param('POST', [-1])
    model.add_param('GRDPNT', [0])
    cases = ['ECHO = NONE', 'SPC = 1', 'RESVEC = NO']
    loads = []
    for side in sides:
        measurement = measurements[side]
        for factor in ((1., 2.) if scaling else (1.,)):
            for kind in ('vertical', 'torsion'):
                sid = len(loads)+1
                force = np.array([0., 0., AMPLITUDE*factor if kind == 'vertical' else 0.])
                moment = np.array([0., measurement['sign']*AMPLITUDE*factor if kind == 'torsion' else 0., 0.])
                forces = section_forces(measurement['tip']['xyz'], force, moment)
                for nid, value in zip(measurement['tip']['nodes'], forces):
                    magnitude = float(np.linalg.norm(value))
                    if magnitude > 0:
                        model.add_force(sid, nid, magnitude, value/magnitude)
                loads.append(dict(subcase=sid, side=side, kind=kind, factor=factor,
                    nodes=measurement['tip']['nodes'], forces=forces, force=force, moment=moment))
                cases += [f'SUBCASE {sid}', f'  LABEL = {side}_{kind}_{factor:g}',
                    f'  LOAD = {sid}', '  DISPLACEMENT(PLOT) = ALL',
                    '  SPCFORCES(PLOT,PRINT) = ALL', '  MPCFORCES(PLOT) = ALL',
                    '  GPFORCE(PLOT) = ALL', '  FORCE(PLOT) = ALL', '  ESE(PLOT,THRESH=0.) = ALL']
    write_structure(model, directory/'structure.bdf')
    write_case_control_deck(directory/'main_sol101.bdf', 101, 'MA37 wing box stiffness diagnosis',
                            [], cases, ["INCLUDE 'structure.bdf'"])
    return dict(directory=str(directory.resolve()), fixture=fixture, loads=loads,
                material_elements=len(model.elements), grids=len(model.nodes))


def native_job(directory, config):
    directory = Path(directory)
    local = copy.copy(config)
    local.nastran_run_mode = 'in_place'
    result = run_nastran(directory, local, bdf_filename='main_sol101.bdf')
    for suffix in ('f06', 'f04', 'log', 'op2'):
        path = directory/f'main_sol101.{suffix}'
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing current SOL101 {suffix} output.')
    text = (directory/'main_sol101.f06').read_text(errors='replace')
    log = (directory/'main_sol101.log').read_text(errors='replace')
    if result.returncode or result.timed_out or result.has_fatal or 'END OF JOB' not in text:
        raise ValueError('Native SOL101 did not complete normally.')
    if not re.search(r'Analysis complete\s+0', log):
        raise ValueError('The solver log has no normal completion record.')
    return dict(status='NATIVE_COMPLETE', solution=101, directory=str(directory.resolve()),
                elapsed_seconds=result.elapsed_seconds)


def table_for(tables, sid):
    values = [v for v in tables.values() if v.isubcase == sid]
    if len(values) != 1:
        raise ValueError(f'Missing or ambiguous OP2 subcase {sid}.')
    if not np.isfinite(values[0].data).all():
        raise ValueError(f'Nonfinite OP2 data in subcase {sid}.')
    return values[0]


def source_data(config):
    from summarize_ma37_structure import load_labels
    settings = config.sol101_shell_wingbox_stiffness
    root = config.config_path.resolve().parent
    trim = json.loads((root/settings['source_summary']).read_text(encoding='utf-8'))
    atlas = json.loads((root/settings['atlas_summary']).read_text(encoding='utf-8'))
    if trim['status'] != 'PASS':
        raise ValueError('The current Ma=4 structural source has not completed.')
    path = Path(trim['final_directory'])/'structure_self_weight.bdf'
    if not path.resolve().is_relative_to(root/'output'):
        raise ValueError('The structural source must be in this project output.')
    model = _read_structure(path)
    if model.spcs or model.mpcs or model.suport or model.suport1 or model.loads:
        raise ValueError('The source structure must be unloaded and unconstrained.')
    if any(n.cp != 0 or n.cd != 0 for n in model.nodes.values()):
        raise ValueError('This diagnostic expects the current BASIC coordinate model.')
    roles_path = Path(atlas['sources']['role_records'])
    sections_path = Path(atlas['sources']['section_records'])
    roles, sections = load_labels(model, roles_path, sections_path)
    measurements = read_measurements(model, roles_path.parent/'wing_skeleton_summary.csv', roles)
    return path, model, roles, sections, measurements


@output_entry
def run_stiffness(config, *, run_requested=False):
    if config.sol101_shell_wingbox_stiffness.get('comparison_mode') == 'current_skin_connection':
        from Nastran.skin_connection_stiffness import run_comparison
        return run_comparison(config, run_requested=run_requested)
    from Nastran.wingbox_stiffness_results import MANAGED, finish_diagnosis
    destination = config.output_dir_path
    for name in MANAGED:
        path = destination/'results_analysis'/name
        if path.is_file():
            path.unlink()
    source, model, roles, sections, measurements = source_data(config)
    mass = _model_mass(model)
    cases, jobs = {}, {}
    # Prepare and solve sequentially so each case uses a single current input/output set.
    for side in ('left', 'right'):
        local, clamp = extract_wing(model, roles, side)
        key = 'local_'+side
        describe_task_directory(destination/key, ('左' if side == 'left' else '右')+'侧独立翼盒夹根弯曲与扭转载荷试验，提取翼盒自身柔度和表观EI/GJ。',
            inputs=[source])
        cases[key] = prepare_deck(destination/key, local, clamp, measurements, [side],
                                  scaling=side == 'left')
        print(f'Prepared {key}: {len(local.elements)} material elements; {len(clamp)} clamp GRID.', flush=True)
        if run_requested:
            jobs[key] = native_job(destination/key, config)
            print(f'Native {key} completed.', flush=True)
    clamp, fixture = assembly_fixture(model, roles, np.mean([m['root']['center'][0] for m in measurements.values()]))
    for key in ('assembled', 'assembled_interface_localized'):
        describe_task_directory(destination/key, '全机装配弯扭刚度试验；'+(
            '局部化接口RBE3补丁，与原装配响应对照。' if key.endswith('localized') else '保留原接口连接，与独立翼盒柔度对照。'), inputs=[source])
        current = clean_model(model)
        changes = localize_interface(current, measurements) if key.endswith('localized') else []
        cases[key] = prepare_deck(destination/key, current, clamp, measurements, ['left', 'right'])
        cases[key]['changes'] = changes
        print(f'Prepared {key}: {len(current.elements)} material elements.', flush=True)
        if run_requested:
            jobs[key] = native_job(destination/key, config)
            print(f'Native {key} completed.', flush=True)
    summary = dict(status='PREPARED_NOT_RUN', label=LABEL, run_requested=run_requested,
        source_structure=str(source), mass_properties=mass, fixture=fixture, jobs=jobs,
        case_directories={k: c['directory'] for k, c in cases.items()})
    return finish_diagnosis(config, model, roles, sections, measurements, cases, summary)
