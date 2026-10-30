"""Approved Stage-1 increment: native SOL145/GAF and pressure envelopes only."""

import json
import os
import re
from pathlib import Path

import numpy as np

from Nastran import current_flutter as native
from Nastran import wide_mach_native as decks
from Nastran import wide_mach_search as search
from Nastran.altitude_flutter import includes
from Nastran.wide_mach_atmosphere import MACHS, frequency_plan, pressure_state, scan_matrix
from Nastran.wide_mach_results import serial


class NativeJobError(RuntimeError):
    pass


def checkpoint(root, result):
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(result, ensure_ascii=False,
        indent=2, default=serial, allow_nan=False)+'\n', encoding='utf-8')


def validate_deck(directory, points, ks, target, *, control=False):
    paths = includes(directory/'main_sol145.bdf')
    native.require(target/'structure.bdf' in paths and target/'aero_flutter.bdf' in paths,
        'Native job does not include the approved shared inputs.')
    model = native._read_model(directory/'flutter_parameters.bdf')
    method = model.methods[1]
    native.require(method.nd == 50 and method.norm == 'MASS' and method.shfscl == 8.,
        'Expected all 50 MASS modes and SHFSCL=8.')
    actual_k = sorted({float(k) for card in model.mkaeros for k in card.reduced_freqs})
    native.require(len(actual_k) == len(ks) and np.allclose(actual_k, ks, rtol=1e-14, atol=0),
        'Serialized aerodynamic frequency table differs.')
    native.require(all(len(card.machs) == 1 and np.isclose(card.machs[0], points[1]['mach'], rtol=0, atol=1e-12)
        for card in model.mkaeros), 'Aerodynamic MKAERO Mach differs from the matched flight state.')
    native.require(len(model.flutters) == len(points), 'Unexpected flutter subcase count.')
    for sid, point in points.items():
        f = model.flutters[25000+sid]
        offset = 23000+3*sid
        native.require(f.method == 'PK' and f.nvalue == 50 and abs(f.epsilon-1e-5) < 1e-12,
            'Unexpected PK settings.')
        for key, expected in [(offset, point['density_kg_m3']/decks.RHO_REF),
            (offset+1, point['mach']), (offset+2, -point['velocity_m_s'])]:
            values = model.flfacts[key].factors
            native.require(len(values) == 1 and np.isclose(values[0], expected, rtol=1e-12, atol=1e-12),
                'Unpaired or inaccurate FLFACT physical state.')
    for path in paths:
        text = path.read_text(errors='replace')
        native.require(not re.search(r'(?m)^(?:TRIM|SUPORT1?|SPC(?:1|ADD)?|MPC(?:ADD)?|FORCE\d*|PLOAD\d*|GRAV)\s*[, *]', text),
            'Unexpected trim constraint or load in dynamic input: '+str(path))
    if control:
        native.require(directory/'elevator_downwash.bdf' in paths, 'Control downwash input is missing.')
    return paths


def accepted_k_values(directory, points, ks, target):
    """Preserve a completed job's extended table before writing identical inputs."""
    if not (directory/'flutter_parameters.bdf').is_file():
        return ks
    try:
        saved = sorted({float(k) for c in native._read_model(directory/'flutter_parameters.bdf').mkaeros
            for k in c.reduced_freqs})
        if len(saved) <= len(ks) or not all(any(np.isclose(k, s, rtol=1e-14, atol=0) for s in saved) for k in ks):
            return ks
        paths = validate_deck(directory, points, saved, target)
        native.completed(directory, 'main_sol145', zona=points[1]['mach'] > 1)
        if native.fresh_native(directory, paths):
            return saved
    except (ValueError, OSError, KeyError):
        pass
    return ks


class Jobs:
    def __init__(self, config, options, source, basis, ks, result, *, postprocess_only=False):
        from Nastran.stage1_wide_mach_pathfinding import modal_projector
        self.config, self.options, self.source = config, options, source
        self.root, self.ks, self.result = options['target'], list(ks), result
        self.postprocess_only = postprocess_only
        self.projector = modal_projector(basis)
        self.common, self.case_ks, self.gafs = None, {}, {}
        self.outputs = {}

    def physical(self, row):
        if 'physical_check' in row:
            return row['physical_check']
        path = Path(row['native_op2']).parent
        output = self.outputs.get(path)
        if output is None:
            output = native._op2(path/'main_sol145.op2', ['eigenvectors'])
        try:
            check = native.physical_check(path, row, self.projector, output=output)
        except Exception as error:
            raise NativeJobError('Native physical complex shape failed: '+str(error)) from error
        row['physical_check'] = check
        return check

    def _run_native(self, directory):
        self.result['solver_calls'] += 1
        checkpoint(self.root, self.result)
        return native.run_nastran(directory, self.config, bdf_filename='main_sol145.bdf')

    def _check_native_io(self, directory, state):
        pass

    def one(self, mach, states, *, kind='pressure_scan', control=None, export_gaf=True):
        name = decks.name_for_mach(mach)+'/'+kind
        directory = self.root/name
        native.require(directory.resolve().is_relative_to(self.root.resolve()) and not directory.is_symlink(),
            'Native job directory leaves the managed output.')
        native.require(not any((directory/f).is_symlink() for f in
            ('main_sol145.bdf', 'flutter_parameters.bdf', 'elevator_downwash.bdf')),
            'Native input may not be a symbolic link.')
        ks = self.case_ks.get(mach, self.ks)
        points = {i: dict(p, subcase=i) for i, p in enumerate(states[:1] if control else states, 1)}
        state = dict(status='CHECKING_INPUTS', solution=145, directory=str(directory), mach=mach,
            task_kind='CONTROL_MATRIX_EXPORT' if control else 'ROOT_SCAN', physical_subcases=0 if control else len(points),
            normal_modes=50, box_count=7296, epsilon=1e-5, interpolation='TCUB', reused_native=False)
        self.result['jobs'][name] = state
        checkpoint(self.root, self.result)
        try:
            if self.postprocess_only:
                native.require((directory/'main_sol145.bdf').is_file(), 'Missing native job input: '+str(directory))
                parameters = native._read_model(directory/'flutter_parameters.bdf')
                ks = sorted({float(k) for card in parameters.mkaeros for k in card.reduced_freqs})
                native.require(set(self.ks) <= set(ks), 'Native job lacks a planned reduced frequency.')
            else:
                if not control:
                    ks = accepted_k_values(directory, points, ks, self.root)
                points = decks.write_deck(directory, mach, states, ks, control=control, export_gaf=export_gaf)
            paths = validate_deck(directory, points, ks, self.root, control=bool(control))
            reuse = native.fresh_native(directory, paths)
            if reuse:
                try:
                    native.completed(directory, 'main_sol145', zona=mach > 1)
                except ValueError:
                    reuse = False
            native.require(not self.postprocess_only or reuse, 'Missing, stale or failed native outputs: '+name)
            state.update(status='READING_NATIVE' if reuse else 'RUNNING', k_count=len(ks),
                k_min=min(ks), k_max=max(ks))
            checkpoint(self.root, self.result)
            print(f'{"Read native" if reuse else "MSC SOL145"} {name}: {len(points)} matched states; {len(ks)} k', flush=True)
            run = None
            if not reuse:
                run = self._run_native(directory)
            native.completed(directory, 'main_sol145', run, zona=mach > 1)
            self._check_native_io(directory, state)
            native.require(native.fresh_native(directory, paths), 'Native result predates current inputs: '+name)
            if control:
                text = (directory/'main_sol145.f06').read_text(errors='replace')
                native.require('WIDE CONTROL EXPORT COMPLETE - NO ROOT SCAN' in text,
                    'Matrix-only native completion marker is missing.')
                column, projection, index, checks = decks.control_gaf(directory, mach, ks,
                    self.common, self.gafs[mach], control)
                state.update(checks, status='PASS', reused_native=reuse,
                    native_completion_status='MATRIX_EXPORT_COMPLETE_NOT_A_ROOT_SCAN')
                return dict(column=column, projection=projection, index=index, checks=checks)
            phi, transform, residual = decks.structural_basis(directory, self.source, self.common)
            if self.common is None:
                self.common = phi
            opts = dict(density_kg_m3=decks.RHO_REF, flight_path_mode='constant_altitude')
            rows = native.native_results(directory, opts, self.source, points, ks)
            decks.align_coordinates(rows, transform)
            output = native._op2(directory/'main_sol145.op2', ['eigenvectors'])
            checks = []
            for row in rows:
                row['source_case'] = name
                row['result_origin'] = 'CURRENT_STAGE2_NATIVE'
                if row['root_type'] == 'oscillatory':
                    check = native.physical_check(directory, row, self.projector, output=output)
                    row['physical_check'] = check
                    checks.append(check)
            native.require(checks, 'No native physical oscillatory vectors.')
            if export_gaf:
                self.gafs[mach], index = decks.structural_gaf(directory, mach, ks, transform)
                self.result['matrix_index'] += [dict(task=name, **r) for r in index]
            self.case_ks[mach] = ks
            state.update(status='PASS', native_completion_status='ROOT_SCAN_COMPLETE', reused_native=reuse,
                basis_alignment_residual=residual, physical_vector_count=len(checks),
                physical_projection_residual_max=max(c['projection_residual'] for c in checks),
                root_records=len(rows), elapsed_seconds=run.elapsed_seconds if run else None)
            checkpoint(self.root, self.result)
            return rows
        except native.FrequencyCoverageError as error:
            state.update(status='REQUIRES_K_EXTENSION', error=str(error))
            raise
        except Exception as error:
            state.update(status='FAIL', error=f'{type(error).__name__}: {error}')
            checkpoint(self.root, self.result)
            raise NativeJobError(name+': '+str(error)) from error

    def scan(self, mach, states, *, kind='pressure_scan', export_gaf=True):
        for attempt in range(3):
            try:
                return self.one(mach, states, kind=kind, export_gaf=export_gaf)
            except native.FrequencyCoverageError as error:
                native.require(not self.postprocess_only, 'Native k coverage is insufficient; postprocessing cannot rerun.')
                native.require(self.result['frequency_extensions'] < 2, 'Reduced-frequency extension budget exhausted.')
                ks = self.case_ks.get(mach, self.ks)
                self.case_ks[mach] = native.written_k_values(sorted(set(ks+[min(error.required)*.8,
                    max(error.required)*1.2])))
                self.result['frequency_extensions'] += 1
        raise NativeJobError('Reduced-frequency coverage remains unresolved.')

    def point(self, mach, q, prefix):
        state = pressure_state(mach, q)
        name = prefix+'_q_'+f'{q:.9f}'.rstrip('0').rstrip('.').replace('.', 'p')
        return self.scan(mach, [state], kind=name, export_gaf=False)


def run_incremental(config, options, *, run_requested=False, postprocess_only=False):
    from Nastran import stage1_wide_mach_pathfinding as audit
    from Nastran.wide_mach_execution_results import publish
    native.require(run_requested != postprocess_only, 'Use --run or --postprocess-only for Step 2.')
    native.require(config.stage1_wide_mach_pathfinding.get('gate1_approved') is True, '门禁1尚未批准。')
    native.require(any(a.lower() == 'sysfield=mapio=no,report=yes,timing=yes' for a in config.nastran_command_args),
        'Stage 2 requires sysfield=mapio=no,report=yes,timing=yes.')
    os.environ.setdefault('USERNAME', 'PC')
    os.environ.setdefault('PATHEXT', '.COM;.EXE;.BAT;.CMD')
    os.environ.setdefault('COMSPEC', str(Path(os.environ.get('SYSTEMROOT', 'C:/Windows'))/'System32/cmd.exe'))
    root, rows, envelopes, boundaries = options['target'], [], [], []
    by_mach = {}
    result = dict(label=audit.LABEL, solution='stage1_wide_mach_pathfinding', phase='STEP2_INCREMENTAL_SOL145',
        status='RUNNING', numerical_status='RUNNING', gate1_status='APPROVED',
        run_requested=run_requested, postprocess_only=postprocess_only, solver_calls=0,
        final_case=None, final_directory=None, adoption_status='DIAGNOSTIC_ONLY',
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        modal_selection_status='NOT_RUN_CURRENT_SCOPE', rfa_status='NOT_RUN_CURRENT_SCOPE', state_space_status='NOT_RUN',
        normal_mode_count=50, elastic_mode_count=44, structural_damping=0.,
        pk_epsilon=1e-5, pk_interpolation='TCUB', relative_pressure_bracket=.01,
        matching_extra_points=0, frequency_extensions=0, jobs={}, matrix_index=[], boundaries=[], anchors=[],
        sources={k: str(v) for k, v in options.items() if k != 'target'},
        data_availability={k: 'NOT_AVAILABLE' for k in ('native_aero_phi', 'Qhh', 'Qee', 'Qre', 'Qer', 'Qhdelta')})
    protected, before, source = [], None, None
    try:
        source = native.source_inputs(config, dict(source=options['structure_result_dir'], flight_path_mode='constant_altitude'))
        native.require(np.isclose(source['mass']['mass_kg'], 23489.480352, atol=1e-5, rtol=0), 'Wrong source mass.')
        result.update(mass_properties=source['mass'], source_records=source['records'])
        modal = Path(source['records']['modal_source_dir'])
        basis = next(iter(native._op2(modal/'main_sol103.op2', ['eigenvectors']).eigenvectors.values()))
        existing = audit.audit_existing(config, options, source, basis)
        controls, boxes, control_paths = audit.read_controls(source)
        protected = list(dict.fromkeys(source['files']+existing['files']+control_paths))
        before = native.snapshot(protected)
        result.update(reused_native_cases=len(existing['states']), source_numerical_status='PASS',
            elevator_definition=controls)
        points = scan_matrix()
        ks = native.written_k_values(frequency_plan(existing['source_summary']['reduced_frequency_table'],
            max(m['frequency_hz'] for m in source['modes'].values()), source['aero'].aeros.cref, points))
        result.update(base_physical_states=len(points), base_solver_tasks=30, reduced_frequency_table=ks)
        for m in [4.]+[v for v in MACHS if v != 4.]:
            for kind, label in [('pressure_scan', 'ROOT_SCAN'), ('control_matrix_export', 'CONTROL_MATRIX_EXPORT')]:
                name = decks.name_for_mach(m)+'/'+kind
                result['jobs'][name] = dict(status='NOT_RUN', solution=145, task_kind=label,
                    mach=m, directory=str(root/name))
        checkpoint(root, result)
        if not postprocess_only:
            native.require(not any((root/f).is_symlink() for f in ('structure.bdf', 'aero_flutter.bdf')),
                'Shared inputs may not be symbolic links.')
            native.prepare_shared(dict(target=root, density_kg_m3=decks.RHO_REF), source)
        else:
            native.require((root/'structure.bdf').read_bytes() == Path(source['records']['source_structure']).read_bytes(),
                'Shared dynamic structure is missing or inconsistent.')
            dynamic = native._read_model(root/'aero_flutter.bdf')
            for attribute in ('caeros', 'splines', 'sets', 'paeros', 'aefacts', 'coords'):
                native.require({k: v.raw_fields() for k, v in getattr(dynamic, attribute).items()} ==
                    {k: v.raw_fields() for k, v in getattr(source['aero'], attribute).items()},
                    'Shared dynamic geometry changed: '+attribute)
        control = decks.downwash(source, controls, boxes)
        jobs = Jobs(config, options, source, basis, ks, result, postprocess_only=postprocess_only)
        order = [4.]+[m for m in MACHS if m != 4.]
        publish(root, config, result, [], [], [])
        for mach in order:
            states = [p for p in points if p['mach'] == mach]
            current = jobs.scan(mach, states)
            by_mach[mach] = current
            exported = jobs.one(mach, states, kind='control_matrix_export', control=control)
            result['matrix_index'] += [dict(task=decks.name_for_mach(mach)+'/control_matrix_export', **r)
                for r in exported['index']]
            analysis = root/'results_analysis'
            q = jobs.gafs[mach]
            np.savez_compressed(analysis/(decks.name_for_mach(mach)+'_generalized_matrices.npz'),
                mach=mach, reduced_frequencies=jobs.case_ks[mach], Qhh=q, Qee=q[:, 6:, 6:],
                Qre=q[:, :6, 6:], Qer=q[:, 6:, :6], Qhdelta=exported['column'], **exported['projection'])
            result['data_availability'] = {k: 'AVAILABLE_FOR_COMPLETED_MACHS' for k in result['data_availability']}
            # Existing 30 km states retain their own exact atmosphere and are never resubmitted.
            old = [dict(r, result_origin='REUSED_30KM_NATIVE') for r in existing['roots'] if abs(r['mach']-mach) < 1e-9]
            # Re-express old coordinates in the same physical MASS basis before matching.
            if old:
                old_dir = options['flutter_result_dir']/'mach_4'
                old_phi, _, _ = native.read_native_basis(old_dir/'native_basis.op4', 50)
                transform, _ = native.align_basis(jobs.common, old_phi, 50)
                decks.align_coordinates(old, transform)
                current = search.merge_pressure(old, current)
            by_mach[mach] = current
            if mach == 4.:
                result['ma4_pilot_status'] = 'PASS'
            checkpoint(root, result)
        rows = []
        for mach in order:
            current, found, unresolved = search.search_mach(by_mach[mach],
                lambda q, prefix, m=mach: jobs.point(m, q, prefix), jobs.physical, result)
            for b in found:
                b.setdefault('mach', mach)
            boundaries += found
            rows += current
            envelopes.append(search.envelope(mach, current, found, unresolved,
                [p for p in points if p['mach'] == mach]))
            result['boundaries'] = boundaries
            checkpoint(root, result)
        anchors = search.select_anchors(envelopes, rows, boundaries)
        result.update(status='COMPLETE', numerical_status='PASS', wide_mach_scan_status='COMPLETE', anchors=anchors,
            anchor_status='PASS' if all(a['status'].startswith('SELECTED_') for a in anchors) else 'UNRESOLVED')
        accepted = [b for b in boundaries if b['status'] == 'BRACKETED' and b.get('first_boundary_status') == 'RESOLVED'
            and b.get('physical_classification') in ('ELASTIC', 'RIGID_ELASTIC_COUPLED')]
        if accepted:
            final = min(accepted, key=lambda b: b['q_estimate_pa'])
            result.update(final_case=final['final_case'], final_directory=str(root/final['final_case']),
                final_selection='MINIMUM_CREDIBLE_ELASTIC_OR_COUPLED_BOUNDARY', critical_boundary=final)
        else:
            choices = [r for r in rows if r['mach'] == 4. and r['root_type'] == 'oscillatory'
                and r['root_class'] == 'ELASTIC_COMPLEX' and r.get('result_origin') == 'CURRENT_STAGE2_NATIVE']
            native.require(choices, 'No valid Ma4 elastic reference case.')
            final = min(choices, key=lambda r: abs(r['nastran_damping_g']))
            result.update(final_case=final['source_case'], final_directory=str(root/final['source_case']),
                final_subcase=final['subcase'], final_reference_q_pa=final['dynamic_pressure_pa'],
                final_selection='MA4_NATIVE_ELASTIC_OSCILLATION_NEAREST_NEUTRAL')
    except Exception as error:
        result.update(status='FAIL', numerical_status='FAIL', wide_mach_scan_status='STOPPED_ON_FAILURE',
            error=f'{type(error).__name__}: {error}', anchor_status='NOT_PUBLISHED_INCOMPLETE_SCAN')
        if result.get('ma4_pilot_status') != 'PASS':
            result['ma4_pilot_status'] = 'FAIL'
    finally:
        if by_mach:
            rows = [r for mach, base in by_mach.items() for r in search.merge_pressure(base,
                [v for v in rows if v['mach'] == mach])]
        if before is not None:
            unchanged = native.snapshot(protected) == before
            result['source_preservation_status'] = 'PASS' if unchanged else 'FAIL'
            if not unchanged:
                result.update(status='FAIL', numerical_status='FAIL', error='A protected source changed during execution.')
        result['boundaries'] = boundaries
        publish(root, config, result, rows, envelopes, boundaries)
    return result
