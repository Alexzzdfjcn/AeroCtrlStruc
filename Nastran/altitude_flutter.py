"""Constant-atmosphere, paired Mach/velocity SOL145 on an adopted structure."""

import json
import math
import re
from pathlib import Path

import numpy as np

from Nastran import current_flutter as native
from Nastran.flutter_diagnostics import complex_mac
from Nastran.flutter_speed import crossing_brackets, resolved_sign, track_speeds
from Nastran.output_layout import describe_task_directory, write_result_text


LABEL = 'CURRENT_30KM_FLUTTER'


def settings(config):
    raw = dict(config.sol145_current_flutter)
    values = dict(flight_path_mode='constant_altitude', altitude_m=30000.,
        density_kg_m3=.01801, speed_of_sound_m_s=301.8057, reference_mach=4.,
        mach_start=2., mach_end=6., mach_step=.25, normal_modes=50,
        modal_shift_scale_hz=8., epsilon=1e-5, k_count=40, relative_velocity_bracket=.005)
    values.update(raw)
    keys = ('altitude_m', 'density_kg_m3', 'speed_of_sound_m_s', 'reference_mach',
        'mach_start', 'mach_end', 'mach_step', 'modal_shift_scale_hz', 'epsilon', 'relative_velocity_bracket')
    native.require(config.unit_system == 'SI' and all(math.isfinite(values[k]) and values[k] > 0 for k in keys),
        'Constant-altitude flutter requires positive finite SI conditions.')
    native.require(1 < values['mach_start'] < values['mach_end'] and
        values['mach_start'] <= values['reference_mach'] <= values['mach_end'] and
        values['normal_modes'] == 50 and values['epsilon'] == 1e-5 and values['k_count'] >= 8 and
        values['relative_velocity_bracket'] <= .01, 'Invalid supersonic scan or agreed PK/modal settings.')
    count = (values['mach_end']-values['mach_start'])/values['mach_step']
    native.require(np.isclose(count, round(count)) and count >= 1, 'Mach step must exactly cover the scan interval.')
    source = (config.base_dir/raw['source_result_dir']).resolve()
    target = config.output_dir_path.resolve()
    protected = [source]
    path = source/'results_analysis/analysis_summary.json'
    if path.is_file():
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('modal', {}).get('directory'):
            protected.append(Path(data['modal']['directory']).resolve())
    native.require(all(not target.is_relative_to(p) and not p.is_relative_to(target) for p in protected),
        'Flutter output overlaps a protected source directory.')
    values.update(source=source, target=target, mach=values['reference_mach'],
        velocity_start=values['mach_start']*values['speed_of_sound_m_s'],
        reference_q_pa=.5*values['density_kg_m3']*(values['reference_mach']*values['speed_of_sound_m_s'])**2)
    return values


def includes(deck, seen=None):
    """Resolve the actual quoted INCLUDE tree, rejecting missing files and cycles."""
    deck = Path(deck).resolve()
    seen = set() if seen is None else seen
    native.require(deck not in seen, 'Cyclic source INCLUDE: '+str(deck))
    native.require(deck.is_file(), 'Missing source INCLUDE: '+str(deck))
    paths = [deck]
    for _, name in re.findall(r'(?im)^\s*INCLUDE\s+([\'\"])([^\'\"]+)\1', deck.read_text(errors='replace')):
        paths += includes(deck.parent/name.strip(), seen | {deck})
    return list(dict.fromkeys(paths))


def source_layout(root, summary):
    from pyNastran.bdf.bdf import BDF
    structure = root/'structure.bdf'
    modal_deck = Path(summary['modal']['directory'])/'main_sol103.bdf'
    native.require(structure.resolve() in includes(modal_deck),
        'Actual SOL103 INCLUDE does not reference the adopted structure.')
    recorded = summary['modal'].get('structure_path', str(structure))
    native.require(Path(recorded).resolve() == structure.resolve(), 'Recorded modal structure is inconsistent.')
    bulk = BDF(debug=False)
    bulk.read_bdf(str(modal_deck), xref=False, validate=False, read_includes=False)
    method = bulk.methods.get(1)
    native.require(method is not None and method.type == 'EIGRL' and method.nd == 50 and method.norm == 'MASS',
        'Source modal extraction must retain 50 MASS-normalized modes.')
    native.require(method.shfscl == summary.get('modal_shift_scale_hz', method.shfscl),
        'Source SHFSCL differs from its summary.')
    trim_paths = includes(Path(summary['final_directory'])/'main_sol144.bdf')
    native.require(structure.resolve() in trim_paths, 'Actual trim INCLUDE does not reference the adopted structure.')
    aero = [p for p in trim_paths[1:] if re.search(r'(?m)^CAERO1(?:\*|\s|,)', p.read_text(errors='replace'))]
    native.require(len(aero) == 1, 'Actual trim INCLUDE has missing or ambiguous CAERO geometry.')
    return structure.resolve(), aero[0], trim_paths


def mach_grid(options):
    count = round((options['mach_end']-options['mach_start'])/options['mach_step'])
    return sorted(set(round(options['mach_start']+i*options['mach_step'], 12) for i in range(count+1)) |
        {options['reference_mach']})


def case_name(mach, prefix='mach'):
    return prefix+'_'+f'{mach:.12f}'.rstrip('0').rstrip('.').replace('.', 'p')


def point_options(options, mach):
    native.require(options['mach_start'] <= mach <= options['mach_end'], 'Mach point outside the agreed search range.')
    return dict(options, mach=float(mach))


def describe(options, source, name, mach, state):
    velocity = mach*options['speed_of_sound_m_s']
    state.update(mach=mach, velocity_m_s=velocity, altitude_m=options['altitude_m'],
        dynamic_pressure_pa=.5*options['density_kg_m3']*velocity**2)
    describe_task_directory(options['target']/name, '30 km固定大气，成对Mach／速度的整机自由飞行SOL145。',
        parameters=dict(solution=145, mach=mach, speeds=[velocity], altitude_m=options['altitude_m'],
            box_count=7296, normal_modes=50, epsilon=options['epsilon']),
        inputs=[options['target']/'structure.bdf', options['target']/'aero_flutter.bdf'],
        outputs=['main_sol145.bdf', 'main_sol145.f06', 'main_sol145.f04', 'main_sol145.log',
            'main_sol145.op2', 'native_basis.op4'], depends_on=[source['records']['modal_source_dir']], state=state)


class AltitudeSearch(native.NativeSearch):
    def point(self, mach, *, physical=False, prefix='mach'):
        self.options = point_options(self.options, mach)
        name = case_name(mach, prefix)
        try:
            rows = self.solve(name, [mach*self.options['speed_of_sound_m_s']], physical=physical)
            modes = native.read_modal_eigenvalues_f06(self.options['target']/name/'main_sol145.f06')
            phi, _, _ = native.read_native_basis(self.options['target']/name/'native_basis.op4', 50)
            native.require(np.linalg.matrix_rank(phi[:, :6]) == 6 and
                max(abs(modes[m]['frequency_hz']) for m in range(1, 7)) <
                .01*min(modes[m]['frequency_hz'] for m in range(7, 51)) and
                all(modes[m]['eigenvalue'] > 0 for m in range(7, 51)),
                'SOL145 native rigid rank or rigid/elastic spectral separation is invalid.')
            self.result['jobs'][name]['rigid_space_status'] = 'PASS'
            self.result['jobs'][name]['rigid_space_verification'] = (
                'IDENTICAL_FREE_STRUCTURE_SOURCE_PHYSICAL_AUDIT_AND_NATIVE_PHDH_RANK_SPECTRUM')
            return rows
        except Exception as exc:
            self.result['jobs'].setdefault(name, dict(directory=str(self.options['target']/name))).update(
                status='FAIL', error=str(exc))
            raise
        finally:
            describe(self.options, self.source, name, mach, self.result['jobs'][name])


def tracking(rows):
    tracked, ambiguous = track_speeds(rows)
    candidates = crossing_brackets(tracked)  # Inspect every oscillatory branch, including weakly mixed roots.
    speeds = sorted({r['velocity_m_s'] for r in tracked})
    relevant = set()
    for row in tracked:
        if row['root_type'] == 'oscillatory' and not row.get('match_unique', False):
            i = speeds.index(row['velocity_m_s'])
            if i:
                relevant.add((speeds[i-1], speeds[i]))
    unresolved = set(ambiguous) & relevant
    for candidate in candidates:
        if candidate['status'] != 'RESOLVED_BRACKET':
            unresolved.add((candidate['lower']['velocity_m_s'], candidate['upper']['velocity_m_s']))
    return tracked, sorted(unresolved), candidates


def merge(rows, new):
    return native.merged_rows(rows, new)


def classify_physical(root):
    """Use the native reconstruction resolution, never a fixed elastic-participation cutoff."""
    check = root['physical_check']
    ratio = check['physical_elastic_deformation_ratio']
    resolution = max(check['projection_residual'], np.finfo(np.float32).eps)
    if ratio <= 3*resolution:
        return 'UNRESOLVED_NEAR_RIGID'
    if root.get('root_class') == 'RIGID_COMPLEX':
        return 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE'
    return 'ELASTIC' if root['P_EL'] >= .99 else 'RIGID_ELASTIC_COUPLED'


def candidate_record(candidate, options):
    low, high = candidate['lower'], candidate['upper']
    return dict(matched_branch_id=candidate['matched_branch_id'], status=candidate['status'],
        velocity_m_s=candidate['velocity_m_s'], mach=candidate['velocity_m_s']/options['speed_of_sound_m_s'],
        v_lower_m_s=low['velocity_m_s'], v_upper_m_s=high['velocity_m_s'],
        lower_growth_s_inverse=low['eigenvalue_real'], upper_growth_s_inverse=high['eigenvalue_real'],
        lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'],
        lower_frequency_hz=low['frequency_hz'], upper_frequency_hz=high['frequency_hz'],
        lower_P_EL=low['P_EL'], upper_P_EL=high['P_EL'])


def search(jobs, options):
    sound = options['speed_of_sound_m_s']
    rows = jobs.point(options['reference_mach'], physical=True)
    for mach in mach_grid(options):
        if mach != options['reference_mach']:
            rows = merge(rows, jobs.point(mach))
    extra_count = 0
    while True:
        tracked, unresolved, candidates = tracking(rows)
        limit = candidates[0]['upper']['velocity_m_s'] if candidates else float('inf')
        intervals = [p for p in unresolved if p[0] < limit]
        mids = sorted({(a+b)/(2*sound) for a, b in intervals if not any(
            abs(r['velocity_m_s']-(a+b)/2) <= 1e-8 for r in rows)})
        if not mids or extra_count+len(mids) > 32:
            break
        for mach in mids:
            rows = merge(rows, jobs.point(mach, prefix='matching'))
            extra_count += 1
    jobs.result['matching_extra_points'] = extra_count
    jobs.result['unresolved_intervals_m_s'] = unresolved
    jobs.result['candidates'] = [candidate_record(c, options) for c in candidates]
    jobs.result['refinement_history'] = []
    if not candidates:
        return tracked, None, 'UNRESOLVED_BRANCH_MATCHING' if unresolved else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE'
    candidate = candidates[0]
    if candidate['status'] != 'RESOLVED_BRACKET' or any(a < candidate['upper']['velocity_m_s'] for a, b in unresolved):
        return tracked, None, 'UNRESOLVED_EARLIER_INTERVAL'
    low, high = candidate['lower'], candidate['upper']
    for iteration in range(17):
        vl, vh = low['velocity_m_s'], high['velocity_m_s']
        estimate = vl+(vh-vl)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        jobs.result['refinement_history'].append(dict(iteration=iteration, v_lower_m_s=vl, v_upper_m_s=vh,
            v_estimate_m_s=estimate, lower_growth_s_inverse=low['eigenvalue_real'],
            upper_growth_s_inverse=high['eigenvalue_real'], lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g']))
        if (vh-vl)/estimate <= options['relative_velocity_bracket']:
            mach = estimate/sound
            found = jobs.point(mach, physical=True, prefix='critical')
            scores = sorted(((complex_mac(low['coefficients'], r['coefficients']), r) for r in found
                if r.get('representative', True)), key=lambda p: p[0], reverse=True)
            if not scores or scores[0][0] < .8 or len(scores) > 1 and scores[0][0]-scores[1][0] < .02:
                return tracked, None, 'UNRESOLVED_CRITICAL_IDENTITY'
            root = scores[0][1]
            native.require(root['root_type'] == 'oscillatory', 'Critical candidate became a real root.')
            check = native.physical_check(jobs.options['target']/case_name(mach, 'critical'), root, jobs.projector)
            root['physical_check'] = check
            kind = classify_physical(root)
            slope = (high['nastran_damping_g']-low['nastran_damping_g'])/(vh-vl)
            native.require(abs(root['nastran_damping_g']) <= root['g_tolerance']+abs(slope)*(vh-vl)/2,
                'Critical native root disagrees with its bracket.')
            rows = merge(rows, found)
            tracked, unresolved, updated = tracking(rows)
            record = dict(candidate_record(dict(candidate, lower=low, upper=high, velocity_m_s=estimate), options),
                dynamic_pressure_pa=.5*options['density_kg_m3']*estimate**2,
                frequency_hz=root['frequency_hz'], bracket_relative_width=(vh-vl)/estimate,
                native_growth_s_inverse=root['eigenvalue_real'], native_damping_g=root['nastran_damping_g'],
                dominant_mode=root['dominant_mode'], second_mode=root['second_mode'], P_RB=root['P_RB'], P_EL=root['P_EL'],
                root_class=root['root_class'], physical_classification=kind, physical_check=check,
                native_op2=root['native_op2'], native_f06=root['native_f06'], final_case=case_name(mach, 'critical'),
                estimate_definition='PAIRED_MACH_VELOCITY_G_INTERPOLATION_WITH_NATIVE_SHAPE')
            jobs.result['candidate_boundary'] = record
            if kind == 'UNRESOLVED_NEAR_RIGID':
                return tracked, None, kind
            if any(a < vh for a, b in unresolved):
                return tracked, None, 'UNRESOLVED_EARLIER_INTERVAL'
            record['status'] = 'BRACKETED_CURRENT_44_ELASTIC_MODES'
            return tracked, record, record['status']
        if iteration == 16:
            return tracked, None, 'UNRESOLVED_REFINEMENT_LIMIT'
        rows = merge(rows, jobs.point((vl+vh)/(2*sound), prefix='refine'))
        tracked, unresolved, updated = tracking(rows)
        choices = [c for c in updated if c['matched_branch_id'] == candidate['matched_branch_id']
            and c['status'] == 'RESOLVED_BRACKET']
        if not choices:
            return tracked, None, 'UNRESOLVED_CROSSING'
        low, high = choices[0]['lower'], choices[0]['upper']
        if low['velocity_m_s'] == vl and high['velocity_m_s'] == vh:
            for speed in ((3*vl+vh)/4, (vl+3*vh)/4):
                rows = merge(rows, jobs.point(speed/sound, prefix='neutral'))
            tracked, unresolved, updated = tracking(rows)
            choices = [c for c in updated if c['matched_branch_id'] == candidate['matched_branch_id']
                and c['status'] == 'RESOLVED_BRACKET']
            if not choices or choices[0]['lower']['velocity_m_s'] == vl and choices[0]['upper']['velocity_m_s'] == vh:
                return tracked, None, 'UNRESOLVED_NEAR_NEUTRAL'
            low, high = choices[0]['lower'], choices[0]['upper']


def run_altitude_flutter(config, *, run_requested=False):
    from Nastran.altitude_flutter_results import publish
    options = settings(config)
    result = dict(label=LABEL, status='PREPARED_NOT_RUN', numerical_status='NOT_RUN', flutter_status='NOT_RUN',
        flight_path_mode='constant_altitude', run_requested=run_requested, jobs={}, critical=None,
        final_case=None, final_directory=None, modal_convergence_status='NOT_RUN', mesh_status='NOT_RUN',
        tolerance_status='NOT_RUN', normal_mode_count=50, elastic_mode_count=44, structural_damping=0.,
        pk_epsilon=options['epsilon'], pk_interpolation='TCUB',
        analysis_definition='CONSTANT_ATMOSPHERE_PAIRED_MACH_VELOCITY_UNDEFORMED_NO_PRESTRESS',
        flight_condition={k: options[k] for k in ('altitude_m', 'density_kg_m3', 'speed_of_sound_m_s', 'reference_mach')},
        scan_definition={k: options[k] for k in ('mach_start', 'mach_end', 'mach_step', 'relative_velocity_bracket')})
    source, protected, rows, jobs = None, None, [], None
    if run_requested:
        write_result_text(options['target']/'flutter_report.md',
            '# 最新结构30 km整机线性颤振\n\n当前状态：RUNNING。正在执行本次原生检查与计算，'
            '尚未发布最终颤振速度。以execution.log和各算例原生日志查看当前进展；'
            '本报告将在流程结束后更新。\n', encoding='utf-8')
    try:
        source = native.source_inputs(config, options)
        source['mass']['native_grdpnt_status'] = 'PASS'  # Source GRDPNT was read and checked above.
        summary = json.loads(Path(source['records']['source_summary']).read_text(encoding='utf-8'))
        native.require(summary.get('modal_shift_scale_hz') == options['modal_shift_scale_hz'],
            'SOL145 SHFSCL must match the adopted source modal extraction setting.')
        protected = native.snapshot(source['files'])
        result.update(sources=source['records'], mass_properties=source['mass'], modal_status='PASS',
            reference_velocity_m_s=options['reference_mach']*options['speed_of_sound_m_s'],
            reference_dynamic_pressure_pa=options['reference_q_pa'])
        native.prepare_shared(options, source)
        ks = native.frequency_grid(options, source)
        for mach in mach_grid(options):
            name = case_name(mach)
            directory = options['target']/name
            with native.preserve_identical_inputs([directory/'main_sol145.bdf', directory/'flutter_parameters.bdf']):
                native.write_deck(directory, point_options(options, mach),
                    [mach*options['speed_of_sound_m_s']], ks, physical=mach == options['reference_mach'])
            state = dict(status='PREPARED_NOT_RUN', solution=145, directory=str(options['target']/name), box_count=7296)
            result['jobs'][name] = state
            describe(options, source, name, mach, state)
        if run_requested:
            for attempt in range(3):
                jobs = AltitudeSearch(config, options, source, result, ks)
                try:
                    rows, critical, status = search(jobs, options)
                    # A noncritical GUI delivery needs one actual physical shape,
                    # separate from the unchanged scan inputs used for reuse.
                    if critical is None or any(r['root_type'] == 'oscillatory' and resolved_sign(r) == 1 and
                            r['mach'] == options['mach_start'] for r in rows):
                        closest = min((r for r in rows if r['root_type'] == 'oscillatory' and r.get('representative', True)),
                            key=lambda r: abs(r['nastran_damping_g']))
                        nearest_mach = closest['mach']
                        if nearest_mach != options['reference_mach'] and not any(
                                r['mach'] == nearest_mach and r.get('physical_elastic_deformation_ratio') is not None for r in rows):
                            rows = merge(rows, jobs.point(nearest_mach, physical=True, prefix='nearest'))
                            rows, unresolved, _ = tracking(rows)
                            result['unresolved_intervals_m_s'] = unresolved
                    break
                except native.FrequencyCoverageError as exc:
                    native.require(attempt < 2, 'Reduced-frequency coverage incomplete after two extensions.')
                    additions = []
                    if min(exc.required) < ks[0]:
                        additions.append(.8*min(exc.required))
                    if max(exc.required) > ks[-1]:
                        additions += np.geomspace(ks[-1], 1.25*max(exc.required), 6)[1:].tolist()
                    native.require(additions, 'Cannot extend reduced-frequency coverage.')
                    ks = native.written_k_values(sorted(set(ks+additions)))
            lower = min(r['velocity_m_s'] for r in rows)
            growing = [r for r in rows if r['root_type'] == 'oscillatory' and resolved_sign(r) == 1]
            at_lower = [r for r in growing if r['velocity_m_s'] == lower]
            fields = ('mach', 'velocity_m_s', 'frequency_hz', 'eigenvalue_real', 'nastran_damping_g',
                'P_RB', 'P_EL', 'root_class', 'matched_branch_id', 'native_f06')
            real_growth = [r for r in rows if r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance']]
            rigid_growth = [r for r in [*growing, *real_growth] if (r.get('P_RB') or 0.) >= .99]
            result.update(positive_oscillatory_root_records=len(growing), positive_real_root_records=len(real_growth),
                positive_oscillatory_at_lower_bound=[{k: r.get(k) for k in fields} for r in at_lower],
                lower_bound_status='UNSTABLE_AT_SEARCH_LOWER_BOUND' if at_lower else 'NO_RESOLVED_OSCILLATORY_GROWTH',
                elastic_flutter_status='CROSSING_NOT_CONFIRMED', coupled_flutter_status='CROSSING_NOT_CONFIRMED',
                rigid_body_status='GROWING_RIGID_DOMINATED_ROOTS' if rigid_growth else 'NO_RESOLVED_RIGID_DOMINATED_GROWTH',
                overall_stability_status='GROWING_ROOTS_PRESENT' if growing or real_growth else 'NO_RESOLVED_GROWING_ROOTS_IN_SAMPLED_POINTS',
                unclassified_real_root_records=sum(r['root_class'] == 'UNCLASSIFIED_REAL' for r in rows),
                search_range_m_s=[min(r['velocity_m_s'] for r in rows), max(r['velocity_m_s'] for r in rows)],
                search_mach_range=[min(r['mach'] for r in rows), max(r['mach'] for r in rows)])
            if critical:
                if critical['physical_classification'] == 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE':
                    result['rigid_body_oscillation_status'] = 'BRACKETED_WITH_WEAK_ELASTIC_RESPONSE'
                    result['coupled_flutter_status'] = 'NOT_CONFIRMED_RIGID_DOMINATED_OSCILLATION'
                else:
                    key = 'elastic_flutter_status' if critical['physical_classification'] == 'ELASTIC' else 'coupled_flutter_status'
                    result[key] = 'BRACKETED'
            if at_lower:
                status, critical = 'UNSTABLE_AT_SEARCH_LOWER_BOUND', None
            if critical is None and result.get('candidate_boundary'):
                result['candidate_boundary']['first_boundary_status'] = status
            result.update(critical=critical, flutter_status=status, numerical_status='PASS',
                status='PASS' if status in ('BRACKETED_CURRENT_44_ELASTIC_MODES', 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE') else 'UNRESOLVED')
            final = critical['final_case'] if critical else case_name(options['reference_mach'])
            result.update(final_case=final, final_directory=str(options['target']/final))
            closest = min((r for r in rows if r['root_type'] == 'oscillatory' and r.get('representative', True)),
                key=lambda r: abs(r['nastran_damping_g']))
            result['nearest_neutral'] = {k: closest.get(k) for k in (*fields, 'native_op2', 'branch')}
        native.require(native.snapshot(source['files']) == protected, 'A protected source file changed.')
        result['source_preservation_status'] = 'PASS'
    except Exception as exc:
        result.update(status='FAIL', numerical_status='FAIL', flutter_status='NOT_PUBLISHED', error=str(exc),
            critical=None, final_case=None, final_directory=None)
        if protected is not None:
            result['source_preservation_status'] = 'PASS' if native.snapshot(source['files']) == protected else 'FAIL'
        if jobs is not None:
            rows = jobs.rows
    result['reduced_frequency_table'] = list(ks) if source is not None and 'ks' in locals() else []
    publish(options['target'], result, rows, source)
    return result
