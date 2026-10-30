"""Measured wing-box torsional-stiffness sensitivity; native SOL101/103/145 only."""

from __future__ import annotations

from Nastran.output_layout import output_entry, copy_result, read_result_text, result_exists, write_result_text

import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.flutter_speed import (INCLUDES, SCAN_TYPES, NativeJobs, csv_rows,
    file_hash, frozen_after, require, scan_variant, solver_audit, write_csv, write_outputs)
from Nastran.flutter_search import ModalProjector
from Nastran.flutter_diagnostics import complex_mac
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner import run_nastran


SHELL_PIDS = (4, 6, 8, 10, 13000009)
BEAM_PIDS = (13000001, 13000011)
TARGET_RATIOS = (.7, .5, .3, .2)
FIXTURE = ((1318, '123'), (1066, '23'), (2261, '3'))


def read_structure(path):
    from pyNastran.bdf.bdf import read_bdf
    return read_bdf(str(path), punch=True, xref=False, validate=False, debug=False)


def membrane_angle(model, element, span_axis=None):
    """Material axis 1 is the wing reference axis projected onto the element plane."""
    points = np.array([model.nodes[n].xyz for n in element.node_ids])
    axis = points[1]-points[0]
    axis /= np.linalg.norm(axis)
    normal = np.cross(points[1]-points[0], points[2]-points[0])
    normal /= np.linalg.norm(normal)
    if abs(normal[1]) > 1-1e-8:
        return None  # Preserve transverse closing panels/ribs.
    span = np.array([0., 1., 0.] if span_axis is None else span_axis, dtype=float)
    span -= np.dot(span, normal)*normal
    if np.linalg.norm(span) <= 1e-8:
        return None  # Transverse end caps are ribs, not longitudinal shear panels.
    span /= np.linalg.norm(span)
    return math.degrees(math.atan2(np.dot(np.cross(axis, span), normal), np.dot(axis, span)))


def rewrite_cards(source, target, replacements, additions):
    """Keep untouched cards byte-for-byte, including geometry, NSM and connections."""
    lines = read_result_text(source, encoding='ascii').splitlines(keepends=True)
    result, i = [], 0
    while i < len(lines):
        line = lines[i]
        name = line[:8].strip().rstrip('*')
        width = 16 if '*' in line[:8] else 8
        key = None
        if name in ('CTRIA3', 'CQUAD4', 'CBEAM'):
            key = (name, int(line[8:8+width]))
        if key in replacements:
            result.append(replacements[key].write_card(size=16))
            i += 1
            while i < len(lines) and lines[i][:1] in ('*', '+'):
                i += 1
        else:
            result.append(line)
            i += 1
    result += [card.write_card(size=16) for card in additions]
    write_result_text(target, ''.join(result), encoding='ascii')


def modified_structure(source, target, scale, *, profile='FULL_LONGITUDINAL_BOX', span_axes=None):
    require(0 < scale <= 1, 'Shear/J multiplier must be in (0, 1].')
    target.parent.mkdir(parents=True, exist_ok=True)
    if scale == 1:
        import shutil
        copy_result(source, target)
        return []
    model = read_structure(source)
    material = model.materials[1]
    require(material.type == 'MAT1', 'The frozen wing material is no longer MAT1.')
    mid = max(model.materials)+90000000
    mat = model.add_mat8(mid, material.e, material.e, material.nu,
        g12=scale*material.g, g1z=material.g, g2z=material.g, rho=material.rho,
        a1=material.a, a2=material.a, tref=material.tref, ge=material.ge)
    additions, replacements, changes, excluded = [mat], {}, [], []
    require(profile in ('FULL_LONGITUDINAL_BOX', 'SKIN_AND_BEAM'), 'Unknown GJ calibration path.')
    shell_pids = SHELL_PIDS if profile == 'FULL_LONGITUDINAL_BOX' else SHELL_PIDS[:-1]
    target_pids = shell_pids+BEAM_PIDS
    next_pid = max(model.properties)+1
    for pid in target_pids:
        if not any(getattr(e, 'pid', None) == pid for e in model.elements.values()):
            continue
        original = model.properties[pid]
        cloned = copy.deepcopy(original)
        cloned.pid = next_pid
        next_pid += 1
        if pid in SHELL_PIDS:
            require(original.type == 'PSHELL' and original.mid1 == 1 and original.mid4 is None,
                    'Unexpected membrane or membrane-bending coupling property.')
            cloned.mid1 = mid  # MID2 (bending) and MID3 (transverse shear) stay MAT1.
        else:
            require(original.type == 'PBEAM', 'Unexpected spar beam property.')
            cloned.j = np.asarray(original.j)*scale
        additions.append(cloned)
        for eid, element in model.elements.items():
            if getattr(element, 'pid', None) != pid:
                continue
            changed = copy.deepcopy(element)
            changed.pid = cloned.pid
            if pid in SHELL_PIDS:
                require(element.type in ('CTRIA3', 'CQUAD4'), 'Unexpected wing-box shell element.')
                side = 'l' if np.mean([model.nodes[n].xyz[1] for n in element.node_ids]) < 0 else 'r'
                angle = membrane_angle(model, element, (span_axes or {}).get(side))
                if angle is None:
                    excluded.append(dict(element=eid, original_pid=pid, reason='TRANSVERSE_END_CAP'))
                    continue
                changed.theta_mcid = angle
            else:
                require(element.type == 'CBEAM', 'Unexpected wing-box beam element.')
            replacements[element.type, eid] = changed
            changes.append(dict(element=eid, card=element.type, original_pid=pid, new_pid=cloned.pid,
                parameter='MEMBRANE_G12' if pid in SHELL_PIDS else 'BEAM_J', multiplier=scale,
                calibration_path=profile,
                material_direction_degrees=getattr(changed, 'theta_mcid', ''),
                bending_material=original.mid2 if pid in SHELL_PIDS else original.mid,
                transverse_shear_material=original.mid3 if pid in SHELL_PIDS else original.mid))
    require(all(any(r['original_pid'] == pid for r in changes) for pid in target_pids
                if any(getattr(e, 'pid', None) == pid for e in model.elements.values())),
            'Wing-box target properties do not all have elements.')
    rewrite_cards(source, target, replacements, additions)
    verify_structure(model, read_structure(target), changes, scale)
    write_csv(target.parent/'modified_elements.csv', changes)
    write_csv(target.parent/'excluded_transverse_shells.csv', excluded, ['element', 'original_pid', 'reason'])
    return changes


def verify_structure(original, modified, changes, scale):
    changed = {int(r['element']): r for r in changes}
    require(original.nodes.keys() == modified.nodes.keys() and original.elements.keys() == modified.elements.keys(),
            'Sensitivity changed node or element topology.')
    for nid, node in original.nodes.items():
        require(node.raw_fields() == modified.nodes[nid].raw_fields(), 'Sensitivity changed GRID geometry.')
    for eid, element in original.elements.items():
        new = modified.elements[eid]
        if eid not in changed:
            require(element.raw_fields() == new.raw_fields(), 'Sensitivity changed an out-of-scope element.')
            continue
        fields, actual = element.raw_fields(), new.raw_fields()
        fields[2] = actual[2]
        if element.type in ('CTRIA3', 'CQUAD4'):
            # Orientation is explicitly recorded; all offsets, thicknesses and connectivity are preserved.
            fields[6 if element.type == 'CTRIA3' else 7] = actual[6 if element.type == 'CTRIA3' else 7]
        require(fields == actual, 'Sensitivity changed geometry, connectivity or shell thickness.')
        prop, new_prop = original.properties[element.pid], modified.properties[new.pid]
        if element.type == 'CBEAM':
            for name in ('A', 'i1', 'i2', 'i12', 'nsm'):
                require(np.array_equal(getattr(prop, name), getattr(new_prop, name)), 'Beam bending or mass changed.')
            require(np.allclose(new_prop.j, scale*prop.j, rtol=1e-13), 'Beam J scaling differs.')
        else:
            p, q = prop.raw_fields(), new_prop.raw_fields()
            p[1:3] = q[1:3]
            require(p == q, 'Shell bending, transverse shear, thickness or NSM changed.')
            mat = modified.materials[new_prop.mid1]
            base = original.materials[prop.mid1]
            require(mat.rho == base.rho and mat.e11 == base.e and mat.e22 == base.e
                    and mat.nu12 == base.nu and abs(mat.g12/(scale*base.g)-1) < 1e-13,
                    'Membrane material changed beyond G12.')
    for pid, prop in original.properties.items():
        require(prop.raw_fields() == modified.properties[pid].raw_fields(), 'Shared original property was modified.')
    require([r.raw_fields() for rows in original.nsms.values() for r in rows] ==
            [r.raw_fields() for rows in modified.nsms.values() for r in rows], 'NSM changed.')
    require(all(r.nsm_type == 'ELEMENT' for rows in original.nsms.values() for r in rows),
            'Property-based NSM needs explicit reassignment to cloned properties.')


def sections(source, metadata):
    model = read_structure(source)
    result = []
    for chain in ('l_wing_l_m_wing', 'r_wing_r_m_wing'):
        stations = sorted([r for r in csv_rows(metadata) if r['chain'] == chain],
                          key=lambda r: int(r['station_index']))
        require(len(stations) == 10, 'Wing section metadata is incomplete.')
        ends = []
        for row in (stations[0], stations[-1]):
            ids = [int(row[k]) for k in ('front_lower_grid', 'front_upper_grid', 'rear_lower_grid', 'rear_upper_grid')]
            xyz = np.array([model.nodes[n].xyz for n in ids])
            require(np.max(abs(xyz[:, 1]-float(row['lateral']))) < 1e-9,
                    'Wing section metadata does not match frozen GRID coordinates.')
            ends.append(dict(nodes=ids, xyz=xyz, center=xyz.mean(axis=0)))
        reference = ends[1]['center']-ends[0]['center']
        length = np.linalg.norm(reference)
        axis = reference/length
        bending = np.array([0., 0., 1.])-axis[2]*axis
        bending /= np.linalg.norm(bending)
        result.append(dict(side=chain[0], root=ends[0], tip=ends[1], length=length,
                           axis=axis, bending_direction=bending))
    fixture_xyz = np.array([model.nodes[n].xyz for n, _ in FIXTURE])
    rigid = []
    for point, (_, components) in zip(fixture_xyz, FIXTURE):
        x, y, z = point
        a = np.array([[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]])
        rigid.extend(a[int(c)-1] for c in components)
    require(np.linalg.matrix_rank(rigid) == 6, 'Static fixture does not suppress six rigid motions.')
    return result


def section_motion(section, translations):
    points = section['xyz']-section['center']
    matrices = []
    for x, y, z in points:
        matrices.append(np.array([[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]]))
    return np.linalg.lstsq(np.vstack(matrices), np.asarray(translations).ravel(), rcond=None)[0]


def static_deck(directory, measurement):
    bulk = new_bulk_model()
    bulk.add_param('POST', [-1]); bulk.add_param('GRDPNT', [0])
    for node, components in FIXTURE:
        bulk.add_spc1(1, components, [node])
    cases = ['ECHO = NONE', 'NSM = 19001', 'RESVEC = NO', 'SPC = 1']
    nodes = sorted({n for section in measurement for end in ('root', 'tip') for n in section[end]['nodes']})
    cases.append('SET 1 = '+','.join(map(str, nodes)))
    for i, section in enumerate(measurement):
        for kind in ('torsion', 'bending'):
            sid = 2*i+(1 if kind == 'torsion' else 2)
            tip = section['tip']
            xyz = tip['xyz']-tip['center']
            if kind == 'torsion':
                blocks = [np.vstack([np.eye(3), np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])])
                          for x, y, z in xyz]
                mapping = np.hstack(blocks)
                wanted = np.r_[np.zeros(3), section['axis']]
                forces = np.linalg.lstsq(mapping, wanted, rcond=None)[0].reshape(4, 3)
                require(np.linalg.norm(mapping@forces.ravel()-wanted) < 1e-12,
                        'Calibration torque is not unit magnitude along the reference axis.')
            else:
                forces = np.tile(section['bending_direction']/4, (4, 1))
            for node, force in zip(tip['nodes'], forces):
                magnitude = np.linalg.norm(force)
                if magnitude > 0:
                    bulk.add_force(sid, node, float(magnitude), force/magnitude)
            cases += [f'SUBCASE {sid}', f'  LABEL = {section["side"]} {kind} unit load',
                      f'  LOAD = {sid}', '  DISPLACEMENT(PLOT) = 1', '  SPCFORCES(PRINT) = ALL']
    write_bulk_include(bulk, directory/'static_parameters.bdf', size=16)
    write_case_control_deck(directory/'main_sol101.bdf', 101, 'Wing box unit torque and bending verification', [],
        cases, [f"INCLUDE '{name}'" for name in INCLUDES[:2]]+["INCLUDE 'static_parameters.bdf'"])


def read_compliance(op2, measurement):
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    output = read_op2(str(op2), include_results=['displacements'], debug=False,
                     build_dataframe=False, log=SimpleLogger(level='error'))
    result = {}
    for i, section in enumerate(measurement):
        for kind in ('torsion', 'bending'):
            sid = 2*i+(1 if kind == 'torsion' else 2)
            table = next(v for v in output.displacements.values() if v.isubcase == sid)
            indices = {int(n): j for j, n in enumerate(table.node_gridtype[:, 0])}
            motion = [section_motion(section[end], [table.data[0, indices[n], :3]
                      for n in section[end]['nodes']]) for end in ('root', 'tip')]
            if kind == 'torsion':
                twist = float(np.dot(motion[1][3:]-motion[0][3:], section['axis']))
                require(abs(twist) > 1e-16, 'Unmeasurable wing torsion.')
                result[section['side']+'_gj'] = section['length']/abs(twist)
                result[section['side']+'_twist'] = float(twist)
            else:
                relative = motion[1][:3]-motion[0][:3]-np.cross(motion[0][3:],
                           section['tip']['center']-section['root']['center'])
                result[section['side']+'_bending'] = float(abs(np.dot(relative, section['bending_direction'])))
    require(all(np.isfinite(v) for v in result.values()), 'Nonfinite static compliance.')
    return result


def calibrate_target(target, evaluate, baseline, *, max_iterations=20):
    """Calibrate actual left AND right wing GJ; do not substitute a material multiplier."""
    low, high, last = 1e-4, 1., None
    require(0 < max_iterations <= 20, 'GJ calibration iteration limit is invalid.')
    for iteration in range(max_iterations):
        scale = target if iteration == 0 else (low+high)/2
        actual, structure = evaluate(scale)
        ratios = [actual[s+'_gj']/baseline[s+'_gj'] for s in ('l', 'r')]
        errors = [abs(r/target-1) for r in ratios]
        bending = [abs(actual[s+'_bending']/baseline[s+'_bending']-1) for s in ('l', 'r')]
        last = dict(target_gj_ratio=target, shear_j_multiplier=scale, iterations=iteration+1,
            gj_ratio=float(np.mean(ratios)), left_gj_ratio=ratios[0], right_gj_ratio=ratios[1],
            maximum_target_error=max(errors), maximum_bending_change=max(bending), structure=str(structure),
            status='CALIBRATING', **{k: float(v) for k, v in actual.items()})
        if max(errors) <= .01:
            last['status'] = 'PASS' if max(bending) <= .02 else 'GJ_TARGET_UNREACHABLE'
            last['reason'] = '' if last['status'] == 'PASS' else 'BENDING_COMPLIANCE_CHANGE_EXCEEDS_2_PERCENT'
            return last
        if min(ratios) < target < max(ratios) and max(errors) > .01:
            # A shared scalar cannot simultaneously hit both wings at this value.
            if high-low < 1e-6:
                break
        if np.mean(ratios) > target:
            high = scale
        else:
            low = scale
    last.update(status='GJ_TARGET_UNREACHABLE', reason='GJ_CALIBRATION_NOT_CONVERGED_WITHIN_20_ITERATIONS')
    return last


def wing_shape_indices(projector, column, measurement):
    indices = {dof: index for index, dof in enumerate(projector.dofs)}
    torsion, bending = [], []
    for section in measurement:
        motion = [section_motion(section[end],
                  [[projector.matrix[indices[n, c], column] for c in range(3)]
                   for n in section[end]['nodes']]) for end in ('root', 'tip')]
        twist = np.dot(motion[1][3:]-motion[0][3:], section['axis'])
        radius = np.sqrt(np.mean(np.sum(np.cross(section['tip']['xyz']-section['tip']['center'],
                                                section['axis'])**2, axis=1)))
        torsion.append(abs(twist)*radius)
        relative = motion[1][:3]-motion[0][:3]-np.cross(motion[0][3:],
                    section['tip']['center']-section['root']['center'])
        bending.append(abs(np.dot(relative, section['bending_direction'])))
    return dict(torsion_tip_shape=float(np.linalg.norm(torsion)),
                bending_tip_shape=float(np.linalg.norm(bending)))


def physical_modal_comparison(baseline_op2, current_op2, destination, measurement):
    base = ModalProjector(baseline_op2)
    dofs = [d for d in base.dofs if d[1] < 3]
    dofs = sorted(set(dofs) | {(n, c) for section in measurement for end in ('root', 'tip')
                              for n in section[end]['nodes'] for c in range(3)})
    a = ModalProjector(baseline_op2, dofs=dofs).subset(50, exclude_rigid=True)
    b = ModalProjector(current_op2, dofs=dofs).subset(50, exclude_rigid=True)
    mac = np.array([[complex_mac(x, y) for y in b.matrix.T] for x in a.matrix.T])
    rows = []
    for i, j in zip(*linear_sum_assignment(1-mac)):
        shape = {prefix+'_'+name: value for prefix, projector, column in [('baseline', a, i), ('current', b, j)]
                 for name, value in wing_shape_indices(projector, column, measurement).items()}
        rows.append(dict(baseline_mode=int(a.modes[i]), current_mode=int(b.modes[j]), **shape,
            baseline_frequency_hz=float(a.frequencies[i]), current_frequency_hz=float(b.frequencies[j]),
            physical_translation_mac=float(mac[i, j]), common_grid_count=len(dofs)//3,
            identity_status='INDIVIDUAL' if mac[i, j] >= .8 and
            mac[i, j]-max(np.delete(mac[i], j)) >= .02 else 'UNRESOLVED_INDIVIDUAL'))
    write_csv(destination, rows)
    return rows


def run_sensitivity(config, paths, audit, run_requested):
    import copy
    local = copy.copy(config)
    local.output_dir = str(paths['sensitivity'])
    return _run_sensitivity(local, paths, audit, run_requested)


@output_entry
def _run_sensitivity(config, paths, audit, run_requested):
    baseline_dir, target = paths['baseline'], paths['sensitivity']
    saved = json.loads(read_result_text(baseline_dir/'search_results.json', encoding='utf-8'))
    baseline = next(r for r in saved['summaries'] if r['variant'] == 'baseline' and r['scan_type'] == SCAN_TYPES[1])
    require(baseline['validation_status'] == 'PASS' and baseline['status'] == 'NO_FLUTTER_CROSSING_DETECTED',
            'GJ sensitivity requires an accepted PKNL baseline with no credible crossing.')
    target.mkdir(parents=True, exist_ok=True)
    audit['sensitivity_calibration_file'] = str((target/'sensitivity_calibration.csv').resolve())
    calibration_jobs = NativeJobs(config, paths['source'], target/'calibration', audit['chord'])
    measurement_file = config.base_dir/'output/MA37_analysis/diagnostics/wing_skeleton_summary.csv'
    measurement = sections(paths['source']/INCLUDES[0], measurement_file)
    span_axes = {s['side']: s['axis'] for s in measurement}
    write_csv(target/'calibration_sections.csv', [dict(side=s['side'], reference_length_m=s['length'],
        root_xyz=';'.join(map(str, s['root']['center'])), tip_xyz=';'.join(map(str, s['tip']['center'])),
        torque_axis=';'.join(map(str, s['axis'])), bending_direction=';'.join(map(str, s['bending_direction'])),
        root_nodes=';'.join(map(str, s['root']['nodes'])), tip_nodes=';'.join(map(str, s['tip']['nodes']))) for s in measurement])
    protected = dict(file=str(measurement_file.resolve()), sha256=file_hash(measurement_file), role='WING_SECTION_METADATA')
    if not any(r['file'] == protected['file'] for r in audit['inputs']):
        audit['inputs'].append(protected)
    write_csv(target/'frozen_inputs_before.csv', audit['inputs'])
    cache, calibration, all_rows, summaries, criticals = {}, [], [], [], []
    # Ratio 1.0 reuses the current search, with no replacement normal basis or solver rerun.
    for scan in SCAN_TYPES:
        original = next(r for r in saved['summaries'] if r['variant'] == 'baseline' and r['scan_type'] == scan)
        summaries.append(dict(original, variant='gj_1.0', purpose='SENSITIVITY_VERIFICATION',
            BASELINE_FLUTTER_FOUND='', SENSITIVITY_FLUTTER_FOUND=original['BASELINE_FLUTTER_FOUND'], evidence_reused=True))
    for row in saved['rows']:
        if row['variant'] != 'baseline':
            continue
        row = dict(row, variant='gj_1.0')
        row['coefficients'] = np.array(row.pop('coefficients_real'))+1j*np.array(row.pop('coefficients_imag'))
        all_rows.append(row)
    for row in saved.get('criticals', []):
        if row['variant'] == 'baseline':
            row = dict(row, variant='gj_1.0')
            row['coefficients'] = np.array(row.pop('coefficients_real'))+1j*np.array(row.pop('coefficients_imag'))
            criticals.append(row)

    def evaluate(scale, profile='FULL_LONGITUDINAL_BOX'):
        key = float(scale), profile
        if key in cache:
            return cache[key]
        structure = target/'structures'/f'{profile}_{scale:.12g}'/INCLUDES[0]
        if not result_exists(structure):
            modified_structure(paths['source']/INCLUDES[0], structure, scale, profile=profile, span_axes=span_axes)
        calibration_jobs.structure = structure
        directory, reuse, state = calibration_jobs.directory(dict(solution=101, multiplier=scale,
            calibration_path=profile, fixture=FIXTURE, section_metadata=protected['sha256'],
            torque_axes={k: v.tolist() for k, v in span_axes.items()}), 'unit_loads')
        if not reuse:
            static_deck(directory, measurement)
            calibration_jobs.input_hashes(directory, state)
            if not run_requested:
                return None, structure
            print(f'MSC SOL101 wing-box calibration, G12/J multiplier={scale:.8g}: {directory}', flush=True)
            run = run_nastran(directory, config, bdf_filename='main_sol101.bdf')
            solver_audit(directory, 'main_sol101', run)
        else:
            solver_audit(directory, 'main_sol101')
        actual = read_compliance(directory/'main_sol101.op2', measurement)
        if not reuse or state['status'] != 'PASS':
            calibration_jobs.finish(directory, state, run if not reuse else None)
        write_csv(directory/'measured_compliance.csv', [actual])
        cache[key] = actual, structure
        return cache[key]

    if not run_requested:
        evaluate(1.)
        for ratio in TARGET_RATIOS:
            evaluate(ratio)
            summaries += [dict(variant=f'gj_{ratio}', purpose='SENSITIVITY_VERIFICATION', scan_type=scan,
                target_gj_ratio=ratio, gj_ratio='', status='PREPARED_NOT_RUN', validation_status='NOT_RUN',
                SENSITIVITY_FLUTTER_FOUND='NOT_RUN') for scan in SCAN_TYPES]
        write_outputs(target, all_rows, summaries, criticals, audit)
        frozen_after(target, audit)
        return all_rows, summaries, criticals
    base_compliance, _ = evaluate(1.)
    calibration.append(dict(target_gj_ratio=1., gj_ratio=1., status='PASS', evidence_reused=True,
        left_gj_ratio=1., right_gj_ratio=1., maximum_target_error=0., maximum_bending_change=0., **base_compliance))
    for ratio in TARGET_RATIOS:
        result = calibrate_target(ratio, evaluate, base_compliance)
        result['calibration_path'] = 'FULL_LONGITUDINAL_BOX'
        if result['status'] != 'PASS' and result['iterations'] < 20:
            previous = result
            result = calibrate_target(ratio, lambda scale: evaluate(scale, 'SKIN_AND_BEAM'),
                base_compliance, max_iterations=20-previous['iterations'])
            result['iterations'] += previous['iterations']
            result['calibration_path'] = 'SKIN_AND_BEAM'
            result['previous_path_status'] = previous['status']
            result['previous_path_bending_change'] = previous['maximum_bending_change']
        calibration.append(result)
        write_csv(target/'sensitivity_calibration.csv', calibration)
        variant = f'gj_{ratio}'
        if result['status'] != 'PASS':
            summaries += [dict(variant=variant, purpose='SENSITIVITY_VERIFICATION', scan_type=scan,
                **{k: v for k, v in result.items() if k != 'structure'}, validation_status='NOT_ACCEPTED',
                SENSITIVITY_FLUTTER_FOUND='NOT_RUN') for scan in SCAN_TYPES]
        else:
            jobs = NativeJobs(config, paths['source'], target/variant, audit['chord'], Path(result['structure']))
            modal_dir, _ = jobs.modal()
            physical_modal_comparison(Path(baseline['modal_op2']), modal_dir/'main_sol103.op2',
                                      jobs.root/'physical_modal_comparison.csv', measurement)
            new_rows, new_summaries, new_criticals = scan_variant(jobs, audit, variant, result['gj_ratio'])
            for summary in new_summaries:
                summary.update(target_gj_ratio=ratio, maximum_bending_change=result['maximum_bending_change'],
                               maximum_target_error=result['maximum_target_error'])
            all_rows += new_rows; summaries += new_summaries; criticals += new_criticals
        write_outputs(target, all_rows, summaries, criticals, audit)
    write_csv(target/'sensitivity_calibration.csv', calibration)
    frozen_after(target, audit)
    return all_rows, summaries, criticals
