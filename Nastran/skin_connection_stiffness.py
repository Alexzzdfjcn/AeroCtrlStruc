"""Same-load SOL101 comparisons of the adopted structure's skin support patches."""

import copy
import csv
import json
import math
import numbers
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.output_layout import describe_task_directory
from Nastran.structure_native import native_mass_properties_f06
from Nastran.structure_sections import _closest_on_triangle, _model_mass
from Nastran.structure_trim import _read_structure
from Nastran.wingbox_root_constraints import dependent_dofs
from Nastran.wingbox_stiffness import (assembly_fixture, clean_model, native_job,
    prepare_deck, read_measurements)


LABEL = 'CURRENT_SKIN_CONNECTION_STIFFNESS'
VARIANTS = ('baseline', 'wing_interface_localized', 'skin_connections_localized')
PURPOSES = ('当前结构原连接同载荷机械响应基准。',
            '仅局部化主翼—变形翼接口附近的蒙皮RBE3补丁。',
            '局部化全机可安全缩小的蒙皮RBE3补丁，保留跨部件传力分支。')


def check_output(config):
    options = config.sol101_shell_wingbox_stiffness
    root = config.config_path.resolve().parent
    destination = config.output_dir_path.resolve()
    for key in ('source_summary', 'source_structure', 'atlas_summary', 'repaired_roles'):
        path = (root/options[key]).resolve()
        directory = path.parent.parent if path.parent.name == 'results_analysis' else path.parent
        if destination.is_relative_to(directory) or path.is_relative_to(destination):
            raise ValueError('Connection diagnosis requires an independent output directory.')


def current_source(config):
    from summarize_ma37_structure import group_elements, load_labels
    options = config.sol101_shell_wingbox_stiffness
    root = config.config_path.resolve().parent
    summary_path = (root/options['source_summary']).resolve()
    source = (root/options['source_structure']).resolve()
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    final = Path(summary['final_directory']).resolve()
    if (summary.get('numerical_status') != 'PASS' or summary.get('adoption_status') != 'ADOPTED'
            or summary.get('final_case') != 'mesh_7296'
            or summary.get('cases', {}).get('mesh_7296', {}).get('status') != 'PASS'):
        raise ValueError('The adopted 7296 source has not passed native numerical checks.')
    if source != final.parent/'structure.bdf' or summary_path != final.parent/'results_analysis/analysis_summary.json':
        raise ValueError('Source structure, summary and adopted case are inconsistent.')
    for name in ('main_sol144.bdf', 'main_sol144.f06', 'main_sol144.log', 'main_sol144.op2'):
        if not (final/name).is_file() or not (final/name).stat().st_size:
            raise ValueError('Missing adopted native source: '+str(final/name))
    if ('END OF JOB' not in (final/'main_sol144.f06').read_text(errors='replace')
            or not re.search(r'Analysis complete\s+0', (final/'main_sol144.log').read_text(errors='replace'))):
        raise ValueError('Adopted source native completion is unconfirmed.')
    if (final/'main_sol144.op2').stat().st_mtime_ns < max(
            source.stat().st_mtime_ns, (final/'main_sol144.bdf').stat().st_mtime_ns,
            (final.parent/'constraints.bdf').stat().st_mtime_ns):
        raise ValueError('Adopted source native output predates its inputs.')
    model = _read_structure(source)
    if model.spcs or model.mpcs or model.suport or model.suport1 or model.loads or model.masses:
        raise ValueError('The source must be the unloaded self-weight material structure.')
    if any(n.cp != 0 or n.cd != 0 or n.ps for n in model.nodes.values()):
        raise ValueError('The mechanical comparison requires unconstrained BASIC GRID points.')
    atlas_path = (root/options['atlas_summary']).resolve()
    atlas = json.loads(atlas_path.read_text(encoding='utf-8'))['sources']
    role_path, section_path = Path(atlas['role_records']), Path(atlas['section_records'])
    roles, _ = load_labels(model, role_path, section_path)
    repaired_path = (root/options['repaired_roles']).resolve()
    repaired = 0
    with repaired_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            eid = int(row['element_id'])
            if eid in model.elements:
                role = (row['role'], tuple(sorted(row['owner_components'].split())))
                if eid in roles and roles[eid] != role:
                    raise ValueError(f'Conflicting repaired role for element {eid}.')
                roles[eid] = role
                repaired += 1
    group_elements(model, roles)
    mass = _model_mass(model)
    expected = summary['mass_properties']
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        if not np.allclose(mass[key], expected[key], rtol=1e-10, atol=1e-10):
            raise ValueError('Current structural source mass mismatch: '+key)
    measurements = read_measurements(model, role_path.parent/'wing_skeleton_summary.csv', roles)
    records = dict(source_summary=str(summary_path), source_structure=str(source),
        role_records=str(role_path), section_records=str(section_path), repaired_roles=str(repaired_path),
        repaired_role_count=repaired, source_status=summary['status'],
        source_warning=summary.get('source_warning'), adopted_flight_directory=str(final))
    return model, roles, measurements, mass, records


def patch_quality(model, card):
    if card.type != 'RBE3' or card.Gmi or any(str(c) != '123' for c in card.comps):
        raise ValueError(f'Unsupported skin interpolation {card.eid}.')
    weights = {}
    for weight, group in zip(card.weights, card.Gijs):
        for nid in group:
            if nid in weights or weight <= 0:
                raise ValueError(f'Invalid support weights on RBE3 {card.eid}.')
            weights[nid] = float(weight)
    ids = sorted(weights)
    points = np.array([model.nodes[n].xyz for n in ids])
    design, _ = rigid_patch_matrix(points, np.asarray(model.nodes[card.refgrid].xyz))
    weight = np.repeat(np.sqrt([weights[n] for n in ids]), 3)
    weighted = design*weight[:, None]
    singular = np.linalg.svd(weighted, compute_uv=False)
    rank = int(np.count_nonzero(singular > singular[0]*1e-9))
    condition = float(singular[0]/singular[-1]) if rank == 6 else float('inf')
    error = float(np.max(abs((np.linalg.pinv(weighted)*weight)@design-np.eye(6))))
    return dict(rank=rank, condition=condition, rigid_motion_error=error,
        radius_m=float(np.linalg.norm(points-model.nodes[card.refgrid].xyz, axis=1).max()))


class SkinPatches:
    """Original triangles partitioned by property and surface connectivity."""
    def __init__(self, model):
        self.model = model
        faces = [e for e in model.elements.values() if e.type == 'CTRIA3' and 1 <= e.pid <= 10]
        parent = {}
        def find(item):
            parent.setdefault(item, item)
            if parent[item] != item:
                parent[item] = find(parent[item])
            return parent[item]
        for face in faces:
            keys = [(face.pid, n) for n in face.node_ids]
            anchor = find(keys[0])
            for key in keys[1:]:
                parent[find(key)] = anchor
        self.faces, self.node_faces, self.branches = {}, defaultdict(set), defaultdict(set)
        for face in sorted(faces, key=lambda e: e.eid):
            key = find((face.pid, face.node_ids[0]))
            self.faces[face.eid] = (key, tuple(face.node_ids))
            for nid in face.node_ids:
                self.node_faces[nid].add(face.eid)
                self.branches[nid].add(key)

    def subset(self, card):
        ids = {n for group in card.Gijs for n in group}
        branches = defaultdict(set)
        for nid in ids:
            for key in self.branches[nid]:
                branches[key].add(nid)
        candidates = defaultdict(list)
        for eid in sorted(set().union(*(self.node_faces[n] for n in ids))):
            key, nodes = self.faces[eid]
            if set(nodes) <= ids:
                candidates[key].append((eid, nodes))
        kept, reasons = set(), set()
        origin = np.asarray(self.model.nodes[card.refgrid].xyz)
        for key, original in sorted(branches.items()):
            faces = candidates[key]
            if not faces:
                kept.update(original); reasons.add('NO_COMPLETE_TRIANGLE')
                continue
            points = np.array([[self.model.nodes[n].xyz for n in nodes] for _, nodes in faces])
            _, distances = _closest_on_triangle(origin, points)
            selected = None
            for index in sorted(range(len(faces)), key=lambda i: (distances[i], faces[i][0])):
                trial = subset_card(card, set(faces[index][1]))
                quality = patch_quality(self.model, trial)
                if quality['rank'] == 6 and quality['condition'] <= 1e4 and quality['rigid_motion_error'] <= 1e-9:
                    selected = faces[index][1]
                    break
            if selected is None:
                kept.update(original); reasons.add('NO_VALID_TRIANGLE')
            else:
                kept.update(selected)
        return kept, reasons, len(branches)


def subset_card(card, kept):
    result = copy.deepcopy(card)
    triples = [(w, c, sorted(set(group)&kept)) for w, c, group in zip(card.weights, card.comps, card.Gijs)]
    triples = [(w, c, group) for w, c, group in triples if group]
    result.weights, result.comps, result.Gijs = map(list, zip(*triples))
    return result


def in_wing_interface(card, model, measurements):
    point = model.nodes[card.refgrid].xyz
    for measurement in measurements.values():
        stations = measurement['stations']
        index = next(i for i, s in enumerate(stations) if s['name'] == 'interface')
        lo, hi = sorted(abs(stations[j]['center'][1]) for j in (index-1, index+1))
        if (card.refgrid in measurement['material_nodes'] and point[1]*measurement['sign'] > 0
                and lo <= abs(point[1]) <= hi):
            return True
    return False


def localize(model, patches, measurements, protected_refs, variant):
    rows = []
    for eid, card in sorted(model.rigid_elements.items()):
        ids = {n for group in card.Gijs for n in group}
        if not ids or not ids <= patches.branches.keys():
            continue
        original = patch_quality(model, card)
        reason, branches = set(), 0
        if card.refgrid in protected_refs:
            reason.add('FIXTURE_FRAME_PRESERVED')
        elif variant == 'wing_interface_localized' and not in_wing_interface(card, model, measurements):
            reason.add('OUTSIDE_INTERFACE_SCOPE')
        else:
            kept, reason, branches = patches.subset(card)
            if kept != ids:
                trial = subset_card(card, kept)
                quality = patch_quality(model, trial)
                if quality['rank'] == 6 and quality['condition'] <= 1e4 and quality['rigid_motion_error'] <= 1e-9:
                    model.rigid_elements[eid] = trial
                else:
                    reason.add('AGGREGATE_NUMERICAL_CHECK_FAILED')
        current = model.rigid_elements[eid]
        selected = {n for group in current.Gijs for n in group}
        quality = patch_quality(model, current)
        changed = selected != ids
        if not changed and not reason:
            reason.add('MINIMUM_BRANCH_PATCH')
        xyz = model.nodes[card.refgrid].xyz
        rows.append(dict(variant=variant, rbe3=eid, reference_grid=card.refgrid,
            x_m=float(xyz[0]), y_m=float(xyz[1]), z_m=float(xyz[2]),
            original_supports=len(ids), new_supports=len(selected), branch_count=branches,
            support_properties=' '.join(map(str, sorted({key[0] for n in ids for key in patches.branches[n]}))),
            original_radius_m=original['radius_m'], new_radius_m=quality['radius_m'],
            rank=quality['rank'], condition=quality['condition'], rigid_motion_error=quality['rigid_motion_error'],
            status='LOCALIZED' if changed else 'PRESERVED', reason=';'.join(sorted(reason))))
    return rows


def same_fields(first, second):
    if len(first) != len(second):
        return False
    return all(a == b or (isinstance(a, numbers.Number) and isinstance(b, numbers.Number)
        and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)) for a, b in zip(first, second))


def verify_inputs(source, current, changed):
    for family in ('nodes', 'elements', 'properties', 'materials', 'masses', 'nsms', 'nsmadds'):
        a, b = getattr(source, family), getattr(current, family)
        if a.keys() != b.keys() or any(not same_fields(a[k].raw_fields(), b[k].raw_fields()) for k in a):
            raise ValueError('Material/geometry identity failed: '+family)
    if source.rigid_elements.keys() != current.rigid_elements.keys():
        raise ValueError('A connection was added or removed.')
    dependent, references = set(), {}
    worst = dict(condition=0., rigid_motion_error=0.)
    for eid, card in current.rigid_elements.items():
        original = source.rigid_elements[eid]
        if eid not in changed:
            if not same_fields(original.raw_fields(), card.raw_fields()):
                raise ValueError(f'Unselected connection changed: {eid}.')
        else:
            old = {(n, str(c)): w for w, c, g in zip(original.weights, original.comps, original.Gijs) for n in g}
            new = {(n, str(c)): w for w, c, g in zip(card.weights, card.comps, card.Gijs) for n in g}
            if (card.refgrid != original.refgrid or card.refc != original.refc or card.Gmi or card.Cmi
                    or not new or not new.keys() <= old.keys() or any(new[k] != old[k] for k in new)):
                raise ValueError(f'Invalid patch subset: {eid}.')
        quality = patch_quality(current, card)
        if quality['rank'] != 6 or quality['condition'] > 1e4 or quality['rigid_motion_error'] > 1e-9:
            raise ValueError(f'Interpolation numerical check failed: {eid}.')
        worst = {key: max(worst[key], quality[key]) for key in worst}
        dofs = dependent_dofs(card)
        if dependent&dofs or card.refgrid in references:
            raise ValueError(f'Duplicate dependent freedom on RBE3 {eid}.')
        dependent.update(dofs); references[card.refgrid] = card
    fixed = {(n, int(c)) for cards in current.spcs.values() for card in cards
             for n in card.nodes for c in str(card.components)}
    if fixed&dependent:
        raise ValueError('SPC and dependent freedom conflict.')
    active, done = set(), set()
    def visit(nid):
        if nid in active:
            raise ValueError('Interpolation dependency cycle.')
        if nid in done:
            return
        active.add(nid)
        for group in references[nid].Gijs:
            for n in group:
                if n in references:
                    visit(n)
        active.remove(nid); done.add(nid)
    for nid in references:
        visit(nid)
    return dict(status='PASS', material_elements=len(source.elements), grids=len(source.nodes),
        changed_connections=len(changed), max_patch_condition=worst['condition'],
        max_rigid_motion_error=worst['rigid_motion_error'])


def run_comparison(config, *, run_requested=False):
    from Nastran.skin_connection_results import MANAGED, publish, region_responses
    from Nastran.wingbox_stiffness_results import read_case
    root = config.output_dir_path.resolve()
    for name in MANAGED:
        path = root/'results_analysis'/name
        if path.is_file():
            if path.resolve().parent != root/'results_analysis' or path.is_symlink():
                raise ValueError('Managed analysis output escapes the target directory.')
            path.unlink()
    source, roles, measurements, mass, sources = current_source(config)
    source_path = Path(sources['source_structure'])
    if root == source_path.parent or root.is_relative_to(source_path.parent) or source_path.is_relative_to(root):
        raise ValueError('Connection diagnosis requires an independent output directory.')
    clamp, fixture = assembly_fixture(source, roles, np.mean([m['root']['center'][0] for m in measurements.values()]))
    protected_refs = {n for eid, (role, _) in roles.items() if role == 'internal_fuselage_frame'
        and abs(np.mean([source.nodes[n].xyz[0] for n in source.elements[eid].node_ids])-fixture['frame_x_m']) < 1e-5
        for n in source.elements[eid].node_ids}
    patches = SkinPatches(source)
    summary = dict(label=LABEL, status='PREPARED_NOT_RUN', run_requested=run_requested,
        conditions=dict(unit_system='SI'), source_structure=str(source_path), sources=sources,
        mass_properties=mass, fixture=fixture, jobs={}, case_directories={},
        comparison_reference_case='baseline', flight_model_adoption='UNCHANGED',
        adopted_flight_directory=sources['adopted_flight_directory'],
        stiffness_checks=dict(input_identity={}, patch_summary={}, numerical_status='NOT_RUN'))
    patch_rows, rows, curves, energies, transfer, regions = [], [], [], [], [], []
    baseline_loads, baseline_spcs, baseline_native_mass, baseline_fields = None, None, None, None
    for variant, purpose in zip(VARIANTS, PURPOSES):
        directory = root/variant
        job = dict(status='PREPARING', solution=101, directory=str(directory), subcases=8 if variant == 'baseline' else 4)
        summary['jobs'][variant] = job
        summary['case_directories'][variant] = str(directory)
        describe_task_directory(directory, purpose, inputs=[source_path], outputs=['main_sol101.bdf', 'structure.bdf',
            'main_sol101.f06', 'main_sol101.f04', 'main_sol101.log', 'main_sol101.op2'],
            parameters=dict(solution=101), depends_on=[sources['source_summary'], sources['repaired_roles']], state=job)
        try:
            print(f'Preparing {variant}: same material structure and fixture.', flush=True)
            model = clean_model(source)
            changes = [] if variant == 'baseline' else localize(model, patches, measurements, protected_refs, variant)
            patch_rows.extend(changes)
            changed = {r['rbe3'] for r in changes if r['status'] == 'LOCALIZED'}
            verify_inputs(source, model, changed)
            case = prepare_deck(directory, model, clamp, measurements, ['left', 'right'], scaling=variant == 'baseline')
            reread = _read_structure(directory/'structure.bdf')
            identity = verify_inputs(source, reread, changed)
            current_mass = _model_mass(reread)
            for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
                if not np.allclose(current_mass[key], mass[key], rtol=1e-10, atol=1e-10):
                    raise ValueError('Written structure mass changed: '+key)
            loads = {(v['side'], v['kind'], v['factor']): (v['nodes'], v['forces']) for v in case['loads']}
            spcs = [c.raw_fields() for cards in reread.spcs.values() for c in cards]
            if variant == 'baseline':
                baseline_loads, baseline_spcs = loads, spcs
            elif spcs != baseline_spcs or any(n != baseline_loads[k][0] or not np.array_equal(f, baseline_loads[k][1])
                    for k, (n, f) in loads.items()):
                raise ValueError('Variant loads or fixture differ from the baseline.')
            summary['stiffness_checks']['input_identity'][variant] = identity
            summary['stiffness_checks']['patch_summary'][variant] = dict(
                direct_skin_connections=len(changes) if changes else len([e for e in source.rigid_elements.values()
                    if all(n in patches.branches for g in e.Gijs for n in g)]),
                changed=len(changed), preserved_reasons=dict(Counter(
                    reason for r in changes for reason in r['reason'].split(';') if reason)))
            job['status'] = 'PREPARED_NOT_RUN'
            print(f'{variant}: input identity PASS; {len(changed)} patches localized; {len(case["loads"])} subcases.', flush=True)
            if not run_requested:
                continue
            job['status'] = 'RUNNING'
            job.update(native_job(directory, config))
            measured = native_mass_properties_f06(directory/'main_sol101.f06')
            if (not np.isclose(measured['mass_kg'], mass['mass_kg'], rtol=1e-5)
                    or not np.allclose(measured['cg_m'], mass['cg_m'], rtol=1e-5, atol=1e-5)):
                raise ValueError('Native mass or CG differs from the structural source.')
            if baseline_native_mass is None:
                baseline_native_mass = measured
            elif any(not np.allclose(measured[k], baseline_native_mass[k], rtol=1e-10, atol=1e-10)
                    for k in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')):
                raise ValueError('Native mass properties changed between variants.')
            job['native_mass_kg'] = measured['mass_kg']
            summary['mass_properties'].update(native_grdpnt_status='MASS_CG_AND_VARIANT_INVARIANCE_CHECKED',
                native_mass_kg=measured['mass_kg'], native_cg_m=measured['cg_m'])
            values, span, energy, cut, fields, warnings = read_case(variant, case, roles, measurements)
            rows += values; curves += span; energies += energy; transfer += cut
            if variant == 'baseline':
                baseline_fields = fields
            else:
                regions += region_responses(source, baseline_fields, fields, variant)
            job['reviewed_warnings'] = warnings
            if (len(values) != job['subcases'] or any(v['status'] != 'PASS' for v in values)
                    or any(v['status'] != 'BALANCED' for v in cut)):
                raise ValueError('Native balance, energy, reciprocity or scaling check failed.')
            job['status'] = 'PASS'
            print(f'{variant}: native SOL101 and all numerical checks PASS.', flush=True)
        except Exception as exc:
            job.update(status='FAIL', error=str(exc))
            summary.update(status='FAIL', error=f'{variant}: {exc}')
            summary['stiffness_checks']['numerical_status'] = 'FAIL'
            publish(root, source, measurements, summary, patch_rows, rows, curves, energies, transfer, regions)
            return summary
    if run_requested:
        summary['status'] = 'PASS'
        summary['stiffness_checks']['numerical_status'] = 'PASS'
    publish(root, source, measurements, summary, patch_rows, rows, curves, energies, transfer, regions)
    return summary
