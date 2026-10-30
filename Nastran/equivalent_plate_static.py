"""Physical load definitions, source body identification, and SOL101 verification."""

import copy
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from Nastran.beam_plate_geometry import require
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.equivalent_plate_material import identify_segment
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.structure_native import _op2, solver_messages
from Nastran.wingbox_root_constraints import prepare_clamp, rigid_nodes, write_structure
from Nastran.wingbox_stiffness import clean_model, fit_motion, relative_motion, table_for, assembly_fixture


SURFACE_TESTS = [('left_main', ('l_wing', 'l_m_wing')), ('right_main', ('r_wing', 'r_m_wing')),
    ('l_tail', ('l_tail',)), ('r_tail', ('r_tail',)), ('l_aileron', ('l_aileron',)),
    ('r_aileron', ('r_aileron',)), ('elev', ('elev',))]


def load_forces(points, reference, force, moment, *, roundoff_moments=False):
    """Only the requested resultants must lie in the load map's range."""
    points, reference = np.asarray(points), np.asarray(reference)
    A = np.zeros((6, 3*len(points)))
    for j, point in enumerate(points-reference):
        x, y, z = point
        A[:3, 3*j:3*j+3] = np.eye(3)
        A[3:, 3*j:3*j+3] = [[0., -z, y], [z, 0., -x], [-y, x, 0.]]
    L = max(float(np.ptp(points, axis=0).max()), 1e-3)
    scaled = A.copy(); scaled[3:] /= L
    target = np.r_[force, np.asarray(moment)/L]
    f = np.linalg.lstsq(scaled, target, rcond=None)[0]
    residual = np.linalg.norm(scaled@f-target)/max(np.linalg.norm(target), 1.)
    require(residual < (1e-6 if roundoff_moments else 1e-10), f'The physical loading section cannot transmit the requested force/moment; '
            f'nodes={len(points)}, residual={residual:.6g}, force={force}, moment={moment}.')
    forces = f.reshape(-1, 3)
    if roundoff_moments:
        require(np.linalg.norm(forces.sum(0)-force) < 1e-8, 'Rounded loading section changed the net force.')
        correction = np.asarray(moment)-np.cross(points-reference, forces).sum(0)
        return forces, np.tile(correction/len(points), (len(points), 1))
    return forces


def section_nodes(model, nodes, axis, value, *, band=.06, planar=False):
    nodes = sorted(nodes)
    distances = np.array([abs(model.nodes[n].xyz[axis]-value) for n in nodes])
    nearest = float(distances.min())
    ids = [n for n, d in zip(nodes, distances) if d <= max(band, nearest+1e-5)]
    if planar and len(ids) < 3:
        ids = [nodes[i] for i in np.argsort(distances)[:min(12, len(nodes))]]
    return ids


def body_frames(builder):
    from shapely.geometry import LineString, Point
    from shapely.ops import polygonize, unary_union
    frames = defaultdict(set)
    edges = defaultdict(list)
    for eid, (role, _) in builder.source_roles.items():
        if role != 'internal_fuselage_frame':
            continue
        e = builder.original.elements[eid]
        points = np.array([builder.original.nodes[n].xyz for n in e.node_ids])
        if np.ptp(points[:, 0]) > 1e-5:
            continue
        x = round(float(np.mean([builder.original.nodes[n].xyz[0] for n in e.node_ids])), 4)
        frames[x].update(e.node_ids)
        edges[x].append(LineString(points[:, 1:]))
    result = []
    for x, ids in sorted(frames.items()):
        polygons = list(polygonize(unary_union(edges[x])))
        if not polygons:
            continue
        outer = max(polygons, key=lambda p: p.area)
        ids = sorted(n for n in ids if outer.exterior.distance(Point(builder.original.nodes[n].xyz[1:])) < 1e-6)
        if len(ids) < 3:
            continue
        center = np.mean([builder.original.nodes[n].xyz for n in ids], axis=0)
        result.append(dict(x=float(center[0]), nodes=ids, center=center))
    require(len(result) >= 3, 'Insufficient real closed fuselage frames.')
    return result


def body_reference(builder):
    source = builder.original
    ids = {eid for eid in source.elements if builder.owner(eid) == 'body'}
    model = clean_model(source)
    model.elements = {eid: e for eid, e in model.elements.items() if eid in ids}
    material = {n for e in model.elements.values() for n in e.node_ids}
    kept, released = {}, []
    for eid, card in model.rigid_elements.items():
        if card.refgrid not in material:
            continue
        if rigid_nodes(card).issubset(material):
            kept[eid] = card
        else:
            released.append(eid)
    model.rigid_elements = kept
    model.nodes = {n: g for n, g in model.nodes.items() if n in material}
    return model, released


def body_fixture(builder, model, *, equivalent=False):
    frames = body_frames(builder)
    center = float(np.mean([builder.footprints[n].bounds[0]+builder.footprints[n].bounds[2]
                            for n in ('l_wing', 'r_wing')])/2)
    frame = min(frames, key=lambda f: abs(f['x']-center))
    if equivalent:
        node = min(builder.body_nodes, key=lambda n: abs(model.nodes[n].xyz[0]-frame['x']))
        return [node], dict(frame_x_m=frame['x'], center=model.nodes[node].xyz.tolist())
    body_nodes = {n for eid, e in builder.original.elements.items() if builder.owner(eid) == 'body' for n in e.node_ids}
    frame_nodes = set(frame['nodes'])
    clamp = sorted({n for card in builder.original.rigid_elements.values() if card.refgrid in frame_nodes
                    for group in card.Gijs for n in group if n in body_nodes})
    require(len(clamp) >= 6 and all(n in model.nodes for n in clamp), 'The reference frame support is incomplete.')
    return clamp, dict(frame_x_m=frame['x'], center=frame['center'].tolist())


def body_tests(builder, model, *, equivalent=False):
    frames = body_frames(builder)
    result = []
    for name, station, sign in (('body_fore', frames[0], -1), ('body_aft', frames[-1], 1)):
        axes = np.diag([sign, 1., sign])
        if equivalent:
            ids = [min(builder.body_nodes, key=lambda n: abs(model.nodes[n].xyz[0]-station['x']))]
        else:
            ids = [n for n in station['nodes'] if n in model.nodes]
        point = station['center']
        for j in range(6):
            force = axes[:, j]*1000 if j < 3 else np.zeros(3)
            moment = axes[:, j-3]*1000 if j >= 3 else np.zeros(3)
            if equivalent:
                # Direct generalized loading on a real CBEAM station.
                q = model.nodes[ids[0]].xyz
                forces = np.array([force])
                nodal_moments = np.array([moment+np.cross(point-q, force)])
            else:
                forces = load_forces([model.nodes[n].xyz for n in ids], point, force, moment)
                nodal_moments = np.zeros_like(forces)
            result.append(dict(object=name, kind=j, reference=point.tolist(), axes=axes.tolist(),
                nodes=ids, forces=forces.tolist(), nodal_moments=nodal_moments.tolist(),
                force=force.tolist(), moment=moment.tolist(), factor=1.))
    return result


def surface_tests(builder, model, *, equivalent=False):
    result = []
    for label, parts in SURFACE_TESTS:
        comp = parts[-1]
        rows = builder.layout['_'.join(parts) if len(parts) > 1 else comp]
        # Use a physical recorded outer structural section, avoiding a
        # degenerate aerodynamic tip cap.
        station = max(rows, key=lambda r: abs(float(r['lateral'])))
        xyz = np.array([builder.original.nodes[int(station[k])].xyz
                        for k in ('front_lower_grid', 'front_upper_grid', 'rear_lower_grid', 'rear_upper_grid')])
        ref = xyz.mean(0)
        normal = builder.frame(comp)[:, 2]
        span = builder.frame(comp)[:, 1]*(1 if ref[1] >= 0 else -1)
        if equivalent:
            nodes = {n for p in parts for n in builder.material_nodes(p)}
        else:
            nodes = {n for eid, e in model.elements.items() if builder.owner(eid) in parts for n in e.node_ids}
        ids = section_nodes(model, nodes, 1, ref[1])
        for kind in (0, 1):
            force = normal*1000 if kind == 0 else np.zeros(3)
            moment = span*1000 if kind == 1 else np.zeros(3)
            if equivalent:
                # A rounded midsurface row can differ from the source Y by
                # sub-microns. Retain the exact physical wrench using tiny
                # nodal bending couples, rather than moving the load point.
                forces, nodal_moments = load_forces([model.nodes[n].xyz for n in ids], ref,
                                                    force, moment, roundoff_moments=True)
            else:
                forces = load_forces([model.nodes[n].xyz for n in ids], ref, force, moment)
                nodal_moments = np.zeros_like(forces)
            result.append(dict(object=label, components=list(parts), kind=kind, reference=ref.tolist(),
                normal=normal.tolist(), span=span.tolist(), nodes=ids, forces=forces.tolist(),
                nodal_moments=nodal_moments.tolist(), force=force.tolist(), moment=moment.tolist(), factor=1.))
    doubled = copy.deepcopy(result[0])
    doubled['factor'] = 2.
    for key in ('forces', 'nodal_moments', 'force', 'moment'):
        doubled[key] = (2*np.array(doubled[key])).tolist()
    return result, doubled


def prepare_static(directory, model, clamp, loads, *, structure_path=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    m = clean_model(model)
    if any(r.type == 'RBE2' for r in m.rigid_elements.values()):
        require(all(not (r.type == 'RBE3' and r.refgrid in clamp) and
                    not (r.type == 'RBE2' and set(r.Gmi).intersection(clamp)) for r in m.rigid_elements.values()),
                'The equivalent fixture intersects a dependent connection GRID.')
        m.add_spc1(1, '123456', clamp)
        fixture = dict(clamp_nodes=clamp, fixed_dofs=6*len(clamp))
    else:
        fixture = prepare_clamp(m, clamp)
    cases = ['ECHO=NONE', 'SPC=1', 'RESVEC=NO']
    for sid, load in enumerate(loads, 1):
        load['subcase'] = sid
        for n, f, moment in zip(load['nodes'], load['forces'], load['nodal_moments']):
            length = float(np.linalg.norm(f))
            if length:
                m.add_force(sid, n, length, np.asarray(f)/length)
            length = float(np.linalg.norm(moment))
            if length:
                m.add_moment(sid, n, length, np.asarray(moment)/length)
        cases += [f'SUBCASE {sid}', f' LABEL={load["object"]}_{load["kind"]}_{load["factor"]:g}',
            f' LOAD={sid}', ' DISPLACEMENT(PLOT)=ALL', ' SPCFORCES(PLOT)=ALL',
            ' ESE(PLOT,THRESH=0.)=ALL', ' FORCE(PLOT)=ALL']
    # A reference model and an equivalent model are different physical inputs;
    # each has exactly one required structural include in its own case.
    path = directory/('conditions.bdf' if structure_path is not None else 'structure.bdf')
    deck = directory/'main_sol101.bdf'
    with preserve_identical_inputs([path, deck]):
        if structure_path is None:
            write_input_structure(m, path)
            includes = ["INCLUDE 'structure.bdf'"]
        else:
            from pyNastran.bdf.bdf import BDF
            conditions = BDF(debug=False)
            conditions.spcs, conditions.spcadds = m.spcs, m.spcadds
            conditions.loads, conditions.load_combinations = m.loads, m.load_combinations
            conditions.write_bdf(str(path), size=16)
            relative = Path(os.path.relpath(structure_path, directory)).as_posix()
            includes = [f"INCLUDE '{relative}'", "INCLUDE 'conditions.bdf'"]
        write_case_control_deck(deck, 101, 'MA37 equivalent plate structural verification', [], cases,
            ['PARAM,POST,-1', 'PARAM,GRDPNT,0', 'PARAM,COUPMASS,1', *includes])
    (directory/'load_cases.json').write_text(json.dumps(dict(loads=loads, fixture=fixture),
        ensure_ascii=False, indent=2), encoding='utf-8')
    if structure_path is not None and (directory/'structure.bdf').is_file():
        old = (directory/'structure.bdf').resolve()
        require(old.parent == directory.resolve() and directory.name == 'equivalent_sol101', 'Unsafe duplicate-input cleanup.')
        old.unlink()
    return dict(directory=str(directory.resolve()), loads=loads, fixture=fixture, model=m)


def write_input_structure(model, path):
    if any(r.type == 'RBE2' for r in model.rigid_elements.values()):
        require(not any(r.type == 'RBE3' and r.Gmi for r in model.rigid_elements.values()),
                'Mixed model needs an explicit UM serializer.')
        model.write_bdf(str(path), size=16, is_double=False)
    else:
        write_structure(model, path)


def native_job(directory, config, solution, summary):
    directory = Path(directory)
    stem = f'main_sol{solution}'
    summary['active_case'] = directory.name
    stage = summary['cases'].setdefault(directory.name, {})
    stage['status'] = 'RUNNING'
    main = directory/(stem+'.bdf')
    inputs = [main]+[(directory/ref).resolve() for ref in re.findall(r"INCLUDE\s+'([^']+)'", main.read_text())]
    reused = fresh_native(directory, solution, inputs)
    checked = None
    if reused:
        try:
            checked = check_native(directory, solution)
        except ValueError:
            reused = False
    if not reused:
        summary['solver_calls'] += 1
        result = run_nastran(directory, config, bdf_filename=stem+'.bdf')
        require(result.returncode == 0 and not result.timed_out and not result.has_fatal,
                f'Native SOL{solution} failed in {directory.name}.')
        require(fresh_native(directory, solution, inputs), 'Native results predate current inputs.')
        checked = check_native(directory, solution)
    stage['status'] = 'NATIVE_COMPLETE'
    return dict(dict(status='NATIVE_COMPLETE', native_status='PASS', reused_native=reused,
                     directory=str(directory), solution=solution),
                **(checked if isinstance(checked, dict) else {}))


def review_mat2_warnings(directory, f06):
    """Review only native MID4 notices and negligible MAT2 underflow entries."""
    from pyNastran.bdf.bdf import BDF
    from Nastran.equivalent_plate_material import check_constitutive
    require(directory.name in ('equivalent_sol101', 'sol103'), 'Unexpected generalized-material warning scope.')
    m = BDF(debug=False); m.read_bdf(str(directory.parent/'structure.bdf'), punch=True, validate=False)
    props = [p for p in m.properties.values() if p.type == 'PSHELL']
    require(all(m.materials[mid].G33 == 0. for p in props for mid in (p.mid3, p.mid4) if mid),
            'PSHELL MID3/MID4 MAT2 G33 violates the MSC native card definition.')
    coupling = {p.mid4 for p in props if p.mid4}
    other = {mid for p in props for mid in (p.mid1, p.mid2, p.mid3) if mid}
    def matrix(mid):
        a = m.materials[mid]
        return np.array([[a.G11, a.G12, a.G13], [a.G12, a.G22, a.G23], [a.G13, a.G23, a.G33]])
    lines = f06.splitlines(); counts = dict(mid4_notices=0, roundoff_underflow_notices=0)
    checked = set(); largest = 0.
    for i, line in enumerate(lines):
        if not re.search(r'USER WARNING MESSAGE\s+9994\b', line):
            continue
        end = i+1
        while end < len(lines) and end < i+9 and not re.search(r'\*\*\* .* MESSAGE', lines[end]):
            end += 1
        block = '\n'.join(lines[i+1:end])
        hit = re.search(r'MAT2 with MID=(\d+)', block)
        require(hit is not None, 'Unexplained native 9994 warning.')
        mid = int(hit[1])
        if 'not positive definite' in block:
            require(mid in coupling and mid not in other, 'Nonpositive MAT2 is used outside the coupling-only MID4 role.')
            if mid not in checked:
                for p in (p for p in props if p.mid4 == mid):
                    h = p.t
                    check_constitutive(h*matrix(p.mid1), h*h*matrix(mid),
                        h**3*p.twelveIt3/12*matrix(p.mid2), h*p.tst*matrix(p.mid3)[:2, :2], max(h, 1.))
                checked.add(mid)
            counts['mid4_notices'] += 1
        elif 'underflow' in block:
            field = re.search(r'\b(G(?:11|12|13|22|23|33)):', block)
            require(field is not None and mid in coupling|other, 'Unexplained MAT2 underflow.')
            scale = max(float(np.linalg.norm(matrix(mid))), 1e-300)
            # Nastran resets the exponent to -38. Bound even that reset value
            # well below double-precision relative resolution of this material.
            ratio = max(abs(float(getattr(m.materials[mid], field[1]))), 1e-36)/scale
            require(ratio < 1e-30, 'MAT2 underflow affects a finite material term.')
            largest = max(largest, ratio); counts['roundoff_underflow_notices'] += 1
        else:
            raise ValueError('Unexplained MAT2 warning: '+block)
    require(sum(counts.values()) > 0, 'No reviewed generalized-material warning was found.')
    return dict(status='REVIEWED', **counts, checked_full_ABD_properties=len(checked),
                maximum_reset_term_relative_bound=largest)


def check_native(directory, solution):
    stem = f'main_sol{solution}'
    for suffix in ('f06', 'f04', 'log', 'op2'):
        p = directory/(stem+'.'+suffix)
        require(p.is_file() and p.stat().st_size > 0, 'Missing native '+str(p))
    f06 = (directory/(stem+'.f06')).read_text(errors='replace')
    log = (directory/(stem+'.log')).read_text(errors='replace')
    require('END OF JOB' in f06 and re.search(r'Analysis complete\s+0', log), 'Native normal completion is missing.')
    messages = [m for suffix in ('f06', 'f04', 'log') for m in solver_messages(directory/(stem+'.'+suffix))
                if m['status'] in ('FAIL', 'UNVERIFIED')]
    review = None
    if any(re.search(r'USER WARNING MESSAGE\s+9994\b', m['message']) for m in messages):
        review = review_mat2_warnings(directory, f06)
        messages = [m for m in messages if not re.search(r'USER WARNING MESSAGE\s+9994\b', m['message']) and
                    m['message'].strip() != 'Warning/Fatal Message Summary           Occurrence']
    if solution == 103 and messages:
        provisional = all(re.search(r'USER WARNING MESSAGE\s+4698(?:\.0)?\b', m['message']) or
                          m['message'].strip() == 'Warning/Fatal Message Summary           Occurrence'
                          for m in messages)
        require(provisional and 'FATAL MESSAGE' not in f06+log, 'Unresolved native modal messages.')
        return dict(native_status='PENDING_PHYSICAL_RIGID_MODE_ACCEPTANCE', native_warning_review=review)
    require(not messages, 'Unresolved native messages: '+'; '.join(m['message'] for m in messages[:4]))
    return dict(native_status='PASS', native_warning_review=review)


def sum_resultants(model, table, reference):
    force = np.zeros(3); moment = np.zeros(3)
    for (nid, _), values in zip(table.node_gridtype, table.data[0]):
        force += values[:3]
        moment += values[3:]+np.cross(model.nodes[int(nid)].xyz-reference, values[:3])
    return force, moment


def read_static(case):
    model = case['model']
    output = _op2(Path(case['directory'])/'main_sol101.op2', ['displacements', 'spc_forces', 'strain_energy.*'])
    rows, fields, compliances = [], {}, defaultdict(dict)
    for load in case['loads']:
        sid = load['subcase']
        table = table_for(output.displacements, sid)
        ix = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
        q = table.data[0]
        require(np.isfinite(q).all(), 'Nonfinite static displacement.')
        reference = np.array(load['reference'])
        af, am = np.array(load['force']), np.array(load['moment'])
        rf, rm = sum_resultants(model, table_for(output.spc_forces, sid), reference)
        fscale = max(np.linalg.norm(af), 1000.)
        mscale = max(np.linalg.norm(am), 1000.)
        force_error = float(np.linalg.norm(af+rf)/fscale)
        moment_error = float(np.linalg.norm(am+rm)/mscale)
        work = .5*sum(np.dot(f, q[ix[n], :3])+np.dot(m, q[ix[n], 3:])
                       for n, f, m in zip(load['nodes'], load['forces'], load['nodal_moments']))
        energy = 0.
        for family in vars(output.op2_results.strain_energy).values():
            if not isinstance(family, dict) or not family:
                continue
            tables = [v for v in family.values() if v.isubcase == sid]
            if not tables:
                continue
            t = tables[0]
            # The aggregate row has no energy-density value (NaN in OP2).
            # Its reported energy, and every element energy, must be finite.
            require(np.isfinite(t.data[:, :, 0]).all(), 'Nonfinite strain energy.')
            total = t.data[0, t.element[0] == 100000000, 0]
            require(len(total) == 1, 'Ambiguous native strain-energy total.')
            energy += float(total[0])
        require(work > 0 and energy > 0, 'Nonpositive elastic work or energy.')
        energy_error = abs(energy-work)/work
        row = dict(object=load['object'], kind=load['kind'], factor=load['factor'], subcase=sid,
            force_balance_relative=force_error, moment_balance_relative=moment_error,
            external_half_work_J=work, native_strain_energy_J=energy, work_energy_relative=energy_error,
            status='PASS' if max(force_error, moment_error, energy_error) < 1e-4 else 'NUMERICAL_CHECK_FAILED')
        rows.append(row)
        fields[sid] = (ix, q.copy())
        if load['factor'] == 1.:
            compliances[load['object']][load['kind']] = load
    matrices = {}
    for name, loads in compliances.items():
        n = len(loads); C = np.zeros((n, n))
        for j, applied in loads.items():
            ix, q = fields[applied['subcase']]
            for i, observation in loads.items():
                C[i, j] = sum(np.dot(f, q[ix[nid], :3])+np.dot(m, q[ix[nid], 3:])
                    for nid, f, m in zip(observation['nodes'], observation['forces'], observation['nodal_moments']))/1e6
        diagonal = np.diag(C)
        require(np.all(diagonal > 0), 'Nonpositive diagonal compliance.')
        normalized = C/np.sqrt(np.outer(diagonal, diagonal))
        reciprocal = float(np.max(abs(normalized-normalized.T)))
        for row in rows:
            if row['object'] == name:
                row['reciprocity_relative'] = reciprocal
                if reciprocal >= 1e-4:
                    row['status'] = 'NUMERICAL_CHECK_FAILED'
        matrices[name] = C
    doubled = [r for r in case['loads'] if r['factor'] == 2.]
    for load in doubled:
        first = next(r for r in case['loads'] if r['object'] == load['object'] and r['kind'] == load['kind'] and r['factor'] == 1.)
        a, b = fields[first['subcase']][1], fields[load['subcase']][1]
        error = float(np.linalg.norm(b-2*a)/max(np.linalg.norm(b), 1e-30))
        rows[-1]['linearity_relative'] = error
        if error >= 1e-5:
            rows[-1]['status'] = 'NUMERICAL_CHECK_FAILED'
    return dict(status='PASS' if all(r['status'] == 'PASS' for r in rows) else 'FAIL',
                rows=rows, matrices=matrices, fields=fields)


def identify_body(builder, case, results):
    frames = body_frames(builder)
    fixed_x = (case['reference_frame_x_m'] if 'reference_frame_x_m' in case else
               body_fixture(builder, case['model'])[1]['frame_x_m'])
    segments = []
    for branch, sign in (('body_fore', -1), ('body_aft', 1)):
        stations = sorted((f for f in frames if sign*(f['x']-fixed_x) >= -1e-4),
                          key=lambda f: sign*f['x'])
        loads = sorted((r for r in case['loads'] if r['object'] == branch), key=lambda r: r['kind'])
        for a, b in zip(stations[:-1], stations[1:]):
            known = builder.end_body_section((a['x']+b['x'])/2, closed_required=False)
            # The beam carries EA/EI at its elastic centroid. Transform the
            # observed frame motion and the applied wrench to that same line.
            ca = np.array([a['x'], known['centroid_y_m'], known['centroid_z_m']])
            cb = np.array([b['x'], known['centroid_y_m'], known['centroid_z_m']])
            vector = cb-ca; length = float(np.linalg.norm(vector))
            x = vector/length; y = np.array([0., 1., 0.]); y -= (y@x)*x; y /= np.linalg.norm(y)
            axes = np.column_stack((x, y, np.cross(x, y)))
            end_loads, responses = [], []
            for load in loads:
                ix, q = results['fields'][load['subcase']]
                qa = fit_motion([case['model'].nodes[n].xyz for n in a['nodes']], [q[ix[n], :3] for n in a['nodes']])[0]
                qb = fit_motion([case['model'].nodes[n].xyz for n in b['nodes']], [q[ix[n], :3] for n in b['nodes']])[0]
                qa[:3] += np.cross(qa[3:], ca-a['center'])
                qb[:3] += np.cross(qb[3:], cb-b['center'])
                rel = relative_motion(ca, qa, cb, qb)
                responses.append(np.r_[rel[:3]@axes, rel[3:]@axes])
                force = np.array(load['force'])
                moment = np.array(load['moment'])+np.cross(np.array(load['reference'])-cb, force)
                end_loads.append((force@axes, moment@axes))
            try:
                fit = identify_segment(length, end_loads, responses, known)
            except ValueError as exc:
                raise ValueError(f'{branch} interval {a["x"]:.6g} -> {b["x"]:.6g}: {exc}') from exc
            segments.append(dict(x_min_m=min(a['x'], b['x']), x_max_m=max(a['x'], b['x']),
                center_a=ca.tolist(), center_b=cb.tolist(), length_m=length,
                centroid_y_m=known['centroid_y_m'], centroid_z_m=known['centroid_z_m'],
                EI_yz_Nm2=known['EI_yz_Nm2'], **fit))
    require(bool(segments), 'No identified body intervals.')
    return segments
