"""One real GAF refinement, with precommitted independent test sets."""

from __future__ import annotations

from Nastran.output_layout import output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

import re
from pathlib import Path

import numpy as np
from scipy import linalg

from Nastran.ase_actuator import csv_rows, read_matrices
from Nastran.ase_elevator import copy_deck, read_deck
from Nastran.ase_feedback import modal_coordinate_signs, public_roots
from Nastran.ase_rfa_validation import ConversionAudit, GATES, MANAGED
from Nastran.ase_state_space import require
from Nastran.ase_validation import file_hash, source_snapshot
from Nastran.flutter_diagnostics import write_csv
from Nastran.roger_rfa import evaluate, frequency_weights
from Nastran.rfa_conversion import VariableProjection, optimize_lags, residual_audit
from Nastran.runner.runner import _solver_output_lock, run_nastran


EXTRA_GATES = ('refinement_plan', 'real_solver', 'gaf_reproduction')
OUTPUTS = ('mkaero_refinement_plan.csv', 'native_gaf_index.csv', 'gaf_reproduction.csv',
    'modal_subspace_alignment.csv', 'rfa_24_36_comparison.csv', 'rfa_failure_bands.csv',
    'rfa_refinement_report.md', 'rfa_refinement_validation_summary.csv', 'solver_run.csv',
    'input_copy_manifest.csv', 'refinement_roles.npz')


def refinement_settings(raw):
    require(set(raw) <= {'added_frequency_count'}, 'Unknown RFA refinement setting.')
    require(raw.get('added_frequency_count', 12) == 12, 'This single round is limited to the approved 12 points.')
    return dict(added_frequency_count=12)


def refinement_plan(old_k, holdout_indices, old_samples, residual_rows):
    old_k = np.asarray(old_k)
    require(len(old_k) == 24 and np.all(np.diff(old_k) > 0), 'Expected the original sorted 24-point table.')
    old_hold = set(old_k[np.asarray(holdout_indices)-1])
    # Interval indices are resolved on the frozen original table, never the new GAF.
    intervals = [(19, 20, (1, 2, 3), (1,), 'HH;EL_CONTROL;EL_RB_IMAGINARY'),
                 (18, 19, (1, 2, 3), (1,), 'HH;EL_CONTROL;EL_RB_IMAGINARY'),
                 (21, 22, (1, 2, 3), (1, 3), 'HH;CONTROL_HIGH_CURVATURE'),
                 (20, 21, (2,), (), 'HH_TRANSITION_CURVATURE'),
                 (22, 23, (2,), (), 'HH_HIGH_FREQUENCY_CURVATURE'),
                 (17, 18, (2,), (), 'CORE_TRANSITION_CHECK')]
    rows = [dict(k_requested=float(k), role='OLD_HOLDOUT' if k in old_hold else 'TRAIN',
        point_origin='ORIGINAL', priority=0, interval_low=k, interval_high=k,
        reason='Preserve original frequency and pre-existing test role', main_block='') for k in old_k]
    slope = np.diff(old_samples, axis=0)/np.diff(np.log(old_k))[:, None, None]
    curvature = np.linalg.norm(np.diff(slope, axis=0).reshape(22, -1), axis=1)
    contributions = {}
    for block in ('HH', 'EL_CONTROL', 'EL_RB'):
        records = [r for r in residual_rows if r.get('lag_count') == '12'
                   and r.get('phase') == 'HOLDOUT' and r.get('block') == block and r.get('part') == 'imag']
        errors = np.array([float(r['absolute_residual'])**2 for r in records])
        indices = [int(np.argmin(abs(old_k-float(r['k'])))) for r in records]
        errors *= frequency_weights(old_k, 'log_interval')[indices]
        for r, value in zip(records, errors/max(errors.sum(), 1e-30)):
            contributions[(block, float(r['k']))] = float(value)
    for priority, (i, j, quarters, blind, block) in enumerate(intervals, 1):
        a, b = old_k[i], old_k[j]
        for quarter in quarters:
            rows.append(dict(k_requested=float(np.exp((1-quarter/4)*np.log(a)+(quarter/4)*np.log(b))),
                role='NEW_BLIND' if quarter in blind else 'TRAIN', point_origin='NEW_NATIVE_REQUIRED',
                priority=priority, interval_low=float(a), interval_high=float(b),
                reason='Geometric midpoint subdivision; role committed before new GAF access', main_block=block,
                curvature_indicator=float(max(curvature[max(i-1, 0):min(j, 22)])),
                residual_fraction=max([contributions.get((name, float(k)), 0.)
                    for name in ('HH', 'EL_CONTROL', 'EL_RB') for k in (a, b)])))
    rows.sort(key=lambda r: r['k_requested'])
    require(len(rows) == 36 and sum(r['role'] == 'TRAIN' for r in rows) == 27
            and sum(r['role'] == 'NEW_BLIND' for r in rows) == 4, 'Invalid precommitted roles.')
    return rows


def prepare_deck(source, destination, plan):
    from pyNastran.bdf.bdf import BDF, read_bdf
    from pyNastran.bdf.field_writer_16 import print_card_16
    require(not destination.is_symlink() and not any(p.is_symlink() for p in destination.rglob('*')),
            'Refusing to replace linked refinement inputs.')
    manifest = []
    copy_deck(source/'main_actuator.bdf', destination/'main_actuator.bdf', manifest)
    params_path = destination/'flutter_parameters.bdf'
    params = read_bdf(str(params_path), punch=True, xref=False, debug=False)
    original = read_result_text(params_path)
    body, replaced = re.subn(r'^MKAERO1\*?[^\n]*\n(?:(?:\*|[ +,])[^\n]*(?:\n|$))*',
                             '', original, flags=re.M)
    require(replaced == len(params.mkaeros), 'Unexpected MKAERO card layout; refusing to rewrite other parameters.')
    cards = BDF(debug=False)
    requested = [r['k_requested'] for r in plan]
    for start in range(0, len(plan), 8):
        cards.add_mkaero1([.6], requested[start:start+8])
    write_result_text(params_path, body+''.join(print_card_16(c.raw_fields()) for c in cards.mkaeros), encoding='ascii')
    actual = read_bdf(str(params_path), punch=True, xref=False, debug=False)
    written = sorted({float(k) for c in actual.mkaeros for k in c.reduced_freqs})
    require(len(written) == len(plan), 'Written MKAERO values are duplicated/missing.')
    for row, value in zip(plan, written):
        row['k_written'] = value
        require(abs(value-row['k_requested']) <= 1e-6*row['k_requested'], 'Unexpected MKAERO serialization error.')
        if row['point_origin'] == 'ORIGINAL':
            require(value == row['k_requested'], 'An original frequency was changed by serialization.')
    main = destination/'main_actuator.bdf'
    text = re.sub(r"^ASSIGN OUTPUT4='gaf_\d+\.op4'.*\n", '', read_result_text(main), flags=re.M)
    declarations = '\n'.join(f"ASSIGN OUTPUT4='gaf_{i:02d}.op4',UNIT={100+i},FORM=FORMATTED"
                             for i in range(1, len(plan)+1))
    text = text.replace('SOL 145', declarations+'\nSOL 145', 1)
    if "MESSAGE //'ASE GAF'" not in text:
        text = text.replace('OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $',
            "OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $\nMESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $")
    if 'OUTPUT4 PHDH' not in text:
        text = text.replace('OUTPUT4 D1JE,D2JE,GDKI,,//0/90/0//17 $',
            'OUTPUT4 D1JE,D2JE,GDKI,,//0/90/0//17 $\nOUTPUT4 PHDH,,,,//0/90/0//17 $')
    require(text.count("MESSAGE //'ASE GAF'") == 1 and 'OUTPUT4 PHDH' in text, 'Matrix tracing/export insertion failed.')
    write_result_text(main, text, encoding='ascii')
    for row in manifest:
        row['modified_for_refinement'] = Path(row['copy']).name in ('main_actuator.bdf', 'flutter_parameters.bdf')
        if not row['modified_for_refinement']:
            require(file_hash(Path(row['copy'])) == row['sha256'], 'A frozen physical include was changed.')
    return written, manifest


def native_index(f06, plan, directory):
    records = re.findall(r'\^\^\^ASE GAF\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)', read_result_text(f06, errors='replace'))
    require(len(records) == len(plan), 'Incomplete native Mach/k/counter trace; cannot assume file order.')
    by_k, counters = {}, set()
    for count, mach, wave in records:
        count, mach, wave = int(count), float(mach), float(wave)
        i = int(np.argmin([abs(r['k_written']-wave) for r in plan]))
        expected = plan[i]['k_written']
        require(abs(mach-.6) < 1e-10 and abs(wave-expected) <= 6e-7*expected,
                'Native trace Mach/k is inconsistent with serialized MKAERO.')
        require(i not in by_k and count not in counters, 'Duplicated native GAF trace.')
        counters.add(count)
        path = directory/f'gaf_{count:02d}.op4'
        require(result_is_file(path), f'Missing real native GAF: {path}')
        by_k[i] = dict(frequency_index=i+1, native_counter=count, Mach=mach,
            k_written=expected, k_printed=wave, role=plan[i]['role'], file=str(path), sha256=file_hash(path),
            source='MSC_NATIVE_OUTPUT4', status='PASS')
    # The shared reader uses sorted k file names; prove this convention from MSC.
    require(all(by_k[i]['native_counter'] == i+1 for i in range(len(plan))),
            'MSC counter ordering changed; explicit remapping is required.')
    return [by_k[i] for i in range(len(plan))]


def physical_alignment(reference, current):
    require(reference.shape[0] == current.shape[0] and reference.shape[1] == current.shape[1],
            'Physical d-set mapping/normal-mode dimensions differ.')
    transform, _, rank, singular = linalg.lstsq(current, reference, lapack_driver='gelsd')
    residual = np.linalg.norm(current@transform-reference)/max(np.linalg.norm(reference), 1e-30)
    require(rank == 50 and singular[0]/singular[-1] <= 1e8 and residual <= 1e-8,
            'Full physical normal-mode subspace cannot be aligned reliably.')
    require(np.linalg.norm(transform[:6, 6:])+np.linalg.norm(transform[6:, :6]) <= 1e-6,
            'Rigid/elastic normal subspaces are mixed.')
    return transform, dict(physical_residual=float(residual), rank=int(rank),
        condition=float(singular[0]/singular[-1]), transform_distance_from_identity=float(np.linalg.norm(transform-np.eye(50))))


def control_residual_rows(k, native, candidate):
    fitted = evaluate(candidate['coeff'], candidate['beta'], 1j*k)
    rows = []
    for i, wave in enumerate(k):
        for j in range(50):
            x, y = native[i, j, 50], fitted[i, j, 50]
            rows.append(dict(lag_count=candidate['count'], phase=candidate['coefficient_source'],
                k=float(wave), frequency_index=i+1, mode_id=j+1,
                classification='RIGID' if j < 6 else 'ELASTIC', native_real=x.real, native_imag=x.imag,
                fitted_real=y.real, fitted_imag=y.imag, real_residual=(y-x).real,
                imaginary_residual=(y-x).imag, absolute_residual=abs(y-x)))
    return rows


class RefinementAudit(ConversionAudit):
    def __init__(self, config, source, original, target):
        super().__init__(config, source, original, target)
        require(self.settings['lag_counts'] == [6, 8, 10, 12], 'This round compares exactly 6,8,10,12 lags.')
        self.solver_invoked = False

    def make_plan(self):
        original = self.original/'rfa_conversion_diagnostics'
        residuals = csv_rows(original/'rfa_frequency_residual.csv')
        require(result_is_file(original/'rfa_control_column_residual.csv'), 'Missing original control-column residual evidence.')
        orders = csv_rows(original/'rfa_lag_order_comparison.csv')
        require(any(r['phase'] == 'HOLDOUT' and r['lag_count'] == '12' for r in orders), 'Missing original holdout evidence.')
        n = self.native
        self.old_k, self.old_samples = n.ks.copy(), n.samples.copy()
        self.old_matrices = {k: v.copy() for k, v in n.native.items()}
        self.old_m, self.old_d, self.old_stiffness = n.m.copy(), n.d.copy(), n.k.copy()
        self.old_sensor = n.c_sensor.copy()
        self.plan = refinement_plan(n.ks, self.settings['holdout_indices'], n.samples, residuals)
        self.written, manifest = prepare_deck(n.directory, self.target/'coupled', self.plan)
        fit_weights = frequency_weights(np.asarray(self.written), 'log_interval')
        old_weights = dict(zip(self.old_k, frequency_weights(self.old_k, 'log_interval')))
        for row, weight in zip(self.plan, fit_weights):
            row['locked_frequency_weight'] = weight
            row['original_comparison_weight'] = old_weights.get(row['k_written'])
        self.tables['input_copy_manifest.csv'] = manifest
        self.tables['mkaero_refinement_plan.csv'] = self.plan
        np.savez_compressed(plot_path(self.target/'refinement_roles.npz'), k_requested=[r['k_requested'] for r in self.plan],
            k_written=self.written, roles=[r['role'] for r in self.plan],
            old_holdout_k=n.ks[np.array(self.settings['holdout_indices'])-1], frequency_weights=fit_weights)
        self.role_hash = file_hash(self.target/'refinement_roles.npz')
        return '36 serialized points; 27 training, 5 original holdout, 4 blind; roles locked before solver'

    def solve(self):
        directory = self.target/'coupled'
        # Only managed exports in this isolated copy may be replaced.
        for filename in ('native_matrices.op4', *[f'gaf_{i:02d}.op4' for i in range(1, 37)]):
            path = directory/filename
            require(path.resolve().parent == directory.resolve() and not path.is_symlink(), 'Linked solver export refused.')
            unlink_result(path, missing_ok=True)
        self.solver_invoked = True
        result = run_nastran(directory, self.config, bdf_filename='main_actuator.bdf')
        self.tables['solver_run.csv'] = [dict(returncode=result.returncode, elapsed_seconds=result.elapsed_seconds,
            timed_out=result.timed_out, has_fatal=result.has_fatal, bdf=str(result.bdf_path))]
        require(result.returncode == 0 and not result.has_fatal and not result.timed_out, 'Native solve did not succeed.')
        self.native.directory = directory
        self.messages()
        self.tables['native_gaf_index.csv'] = native_index(directory/'main_actuator.f06', self.plan, directory)
        require(file_hash(self.target/'refinement_roles.npz') == self.role_hash, 'Precommitted roles changed.')
        return 'One real SOL145 completed; 36 native GAF exports indexed from MSC Mach/k/counter trace'

    def reproduce(self):
        n = self.native
        n.dynamic = read_deck(n.directory/'main_actuator.bdf')
        n.matrices()
        # First audit the same-job PK roots in their native, unmodified coordinates.
        n.native_roots()
        basis = read_matrices(self.source/'stage2/positive/basis.op4')
        signs = modal_coordinate_signs(self.old_matrices['GDKI'], basis['GDKI'])
        previous, current = basis['PHDH'], n.native.pop('PHDH')
        require(np.array_equal(previous[-1:, 50:], np.eye(1)) and np.array_equal(current[-2:, 50:], np.eye(2))
                and not np.any(previous[:-1, 50:]) and not np.any(current[:-2, 50:]),
                'Physical d-set rows cannot be separated from the extra points.')
        transform, audit = physical_alignment(previous[:-1, :50]*signs, current[:-2, :50])
        # Bridge the physical stage2 reference to stage3 with both GDKI and GAF,
        # not GDKI alone (it has a rank-deficient rigid-motion subspace).
        bridge_error = 0.
        for i in range(24):
            q2 = read_matrices(self.source/f'stage2/positive/gaf_{i+1:02d}.op4')['QHH'][:50, :50]
            q3 = self.old_samples[i, :, :50]
            bridge_error = max(bridge_error, float(np.linalg.norm(q2*signs[:, None]*signs-q3)/max(np.linalg.norm(q3), 1e-30)))
        require(bridge_error <= 1e-6, 'Frozen stage2/stage3 modal-coordinate bridge failed.')
        full = linalg.block_diag(transform, np.eye(2))
        n.gaf = np.einsum('ab,kbc,cd->kad', full.T, n.gaf, full)
        for name in ('MHH', 'BHH', 'KHH'):
            n.native[name] = full.T@n.native[name]@full
        n.native['GDKI'] = n.native['GDKI']@transform
        n.samples = n.gaf[:, :50, :51].copy()
        for row in n.baseline:
            row['coordinates'] = linalg.solve(full, row['coordinates'])
            if 'root_subspace' in row:
                row['root_subspace'] = linalg.solve(full, row['root_subspace'])
                row['aligned_root_subspace'] = np.sqrt(np.diag(self.old_m))[:, None]*row['root_subspace'][:50]
            vector = np.sqrt(np.diag(self.old_m))*row['coordinates'][:50]
            row['matching_vector'] = vector/max(np.linalg.norm(vector), 1e-30)
        self.tables['modal_subspace_alignment.csv'] = [dict(**audit, bridge_gaf_relative_error=bridge_error, status='PASS')]
        self.old_indices = np.array([int(np.flatnonzero(n.ks == k)[0]) for k in self.old_k])
        rows = []
        for key, old in zip(('MHH', 'BHH', 'KHH'), (self.old_m, self.old_d, self.old_stiffness)):
            delta = np.linalg.norm(n.native[key][:50, :50]-old)/max(np.linalg.norm(old), 1e-30)
            rows.append(dict(matrix=key, k=None, relative_error=delta, tolerance=1e-8, status='PASS' if delta <= 1e-8 else 'FAIL'))
        for i, wave in enumerate(self.old_k):
            for name, selection in [('HH', slice(0, 50)), ('CONTROL', slice(50, 51))]:
                old = self.old_samples[i, :, selection]
                current = n.samples[self.old_indices[i], :, selection]
                delta = np.linalg.norm(current-old)/max(np.linalg.norm(old), 1e-30)
                rows.append(dict(matrix=name, k=wave, relative_error=delta, tolerance=1e-6,
                                 status='PASS' if delta <= 1e-6 else 'FAIL'))
        for name in ('D1JE', 'D2JE', 'EPHI'):
            require(np.array_equal(n.native[name], self.old_matrices[name]), f'Frozen {name} changed.')
        require(np.isfinite(n.samples).all() and not np.any(n.gaf[:, :, 51]), 'Invalid GAF or nonzero command column.')
        self.tables['gaf_reproduction.csv'] = rows
        require(all(r['status'] == 'PASS' for r in rows), 'Original-frequency GAF/structural matrix reproduction failed.')
        n.m, n.d, n.k, n.c_sensor = self.old_m, self.old_d, self.old_stiffness, self.old_sensor
        np.savez_compressed(plot_path(self.target/'native_generalized_matrices.npz'), M_h=n.m, C_h=n.d, K_h=n.k,
                            k=n.ks, Q_hh=n.samples[:, :, :50], Q_hdelta=n.samples[:, :, 50:])
        self.tables['native_system_roots.csv'] = public_roots(n.baseline)
        self.tables['positive_rigid_real_roots.csv'] = public_roots([r for r in n.baseline
            if r['root_type'] == 'real' and r['eigenvalue_real'] > 0 and r['root_class'].startswith('RIGID')])
        return f'All 36 GAF finite; original 24 and frozen M/C/K reproduced; physical rank {audit["rank"]}'

    def weights(self):
        self.training = np.array([i for i, r in enumerate(self.plan) if r['role'] == 'TRAIN'])
        self.old_holdout = np.array(self.settings['holdout_indices'])-1
        self.blind = np.array([i for i, r in enumerate(self.plan) if r['role'] == 'NEW_BLIND'])
        self.holdout = np.array([i for i, r in enumerate(self.plan) if r['role'] != 'TRAIN'])
        require(len(self.training) == 27 and len(self.blind) == 4 and len(self.old_holdout) == 5, 'Role counts changed.')
        projection = VariableProjection(self.native.ks, self.native.samples, self.training, self.settings)
        rows = [dict(kind='FREQUENCY', index=i+1, k=k, role=self.plan[i]['role'], value=w)
            for i, (k, w) in enumerate(zip(self.native.ks, frequency_weights(self.native.ks, 'log_interval')))]
        rows += [dict(kind='OLD_COMPARISON_WEIGHT', index=i+1, k=k, value=w)
            for i, (k, w) in enumerate(zip(self.old_k, frequency_weights(self.old_k, 'log_interval')))]
        for name, block in zip(('HH', 'CONTROL'), projection.blocks):
            rows += [dict(kind='BLOCK', block=name, part=part, value=block['weight'], training_normalization=scale)
                     for part, scale in zip(('real', 'imag'), block['scale'])]
        self.tables['rfa_weight_audit.csv'] = rows
        return 'Original holdout uses frozen 24-point weights/native norms; blind set separately audited'

    def messages(self):
        super().messages()
        return 'Read-only F06/F04/LOG audit of the frozen jobs and the new real SOL145 job'

    def fit(self):
        n, settings = self.native, self.settings
        projection = VariableProjection(n.ks, n.samples, self.training, settings)
        full_projection = VariableProjection(n.ks, n.samples, np.arange(len(n.ks)), settings)
        old_rows = csv_rows(self.original/'rfa_conversion_diagnostics/rfa_lag_order_comparison.csv')
        order_rows, history, comparisons = [], [], []
        for count in settings['lag_counts']:
            initial = np.geomspace(n.ks[0], n.ks[-1], count)
            initial_coeff, initial_info = projection.fit(initial)
            beta, starts = optimize_lags(projection, count, n.ks, settings)
            history += starts
            best_start = min(starts, key=lambda row: row['final_objective'])
            coeff, info = projection.fit(beta)
            phases = []
            for prefix, trial, lag, details in [('LOG_INITIAL_', initial_coeff, initial, initial_info), ('', coeff, beta, info)]:
                prediction = evaluate(trial, lag, 1j*n.ks)
                for label, ks, native, predicted, selection in [
                    ('TRAINING', n.ks, n.samples, prediction, self.training),
                    ('OLD_HOLDOUT', self.old_k, self.old_samples, prediction[self.old_indices], self.old_holdout),
                    ('NEW_BLIND', n.ks, n.samples, prediction, self.blind),
                    ('COMBINED_HOLDOUT', n.ks, n.samples, prediction, self.holdout)]:
                    summary, points = residual_audit(ks, native, predicted, settings, indices=selection, label=prefix+label)
                    order_rows += [dict(lag_count=count, **r, beta=';'.join(map(str, lag)),
                        scaled_condition=max(x['scaled_condition'] for x in details), coefficient_norm=float(np.linalg.norm(trial)),
                        optimizer_success=best_start['optimizer_success'] if not prefix else None,
                        optimizer_termination=best_start['termination'] if not prefix else 'NOT_OPTIMIZED') for r in summary]
                    self.tables.setdefault('rfa_frequency_residual.csv', []).extend(dict(lag_count=count, **r) for r in points)
                    if not prefix and label != 'COMBINED_HOLDOUT':
                        phases.extend(summary)
                    if not prefix and label == 'OLD_HOLDOUT':
                        for r in summary:
                            previous = next((x for x in old_rows if x['lag_count'] == str(count) and x['phase'] == 'HOLDOUT'
                                and x['block'] == r['block'] and x['part'] == r['part']), None)
                            comparisons.append(dict(lag_count=count, block=r['block'], part=r['part'],
                                old_24_holdout_rms=float(previous['normalized_rms']) if previous and previous['normalized_rms'] else None,
                                new_36_original_holdout_rms=r['normalized_rms'], new_status=r['status'],
                                comparison_basis='IDENTICAL_OLD_K_WEIGHTS_AND_NATIVE_NORM'))
            held_pass = all(r['status'] == 'PASS' for r in phases)
            if held_pass:
                coeff, info = full_projection.fit(beta)
            label = 'ALL_REFIT' if held_pass else 'TRAINING_FIT_ALL_POINT_DIAGNOSTIC'
            full, points = residual_audit(n.ks, n.samples, evaluate(coeff, beta, 1j*n.ks), settings, label=label)
            passed = held_pass and all(r['status'] == 'PASS' for r in full)
            self.candidates.append(dict(count=count, beta=beta, coeff=coeff, fit_pass=passed,
                objective=projection.objective(np.log(beta)), coefficient_source=label))
            self.tables.setdefault('rfa_control_column_residual.csv', []).extend(control_residual_rows(n.ks, n.samples, self.candidates[-1]))
            order_rows += [dict(lag_count=count, **r, beta=';'.join(map(str, beta)),
                scaled_condition=max(x['scaled_condition'] for x in info), coefficient_norm=float(np.linalg.norm(coeff))) for r in full]
            self.tables['rfa_lag_order_comparison.csv'] = order_rows
            self.tables['rfa_optimizer_history.csv'] = history
            self.tables['rfa_24_36_comparison.csv'] = comparisons
            self.tables.setdefault('rfa_frequency_residual.csv', []).extend(dict(lag_count=count, **r) for r in points)
            np.savez_compressed(plot_path(self.target/f'rfa_candidate_{count}.npz'), coefficients=coeff, beta=beta, k=n.ks,
                fit_pass=passed, coefficient_source=label, RFA_FREQUENCY_MODEL_VALIDATED=False, ASE_STATE_SPACE_VALIDATED=False)
            print(f'Refined Roger {count}: independent sets={held_pass}, all-point fit={passed}', flush=True)
            self.finish()
        self.failure_bands()
        require(any(c['fit_pass'] for c in self.candidates), '36 real points: no candidate passed both independent test sets; no further points/lags will be added.')
        return 'Independent original and blind holdouts plus full refit passed for at least one finite candidate'

    def failure_bands(self):
        rows = []
        for c in self.candidates:
            prediction = evaluate(c['coeff'], c['beta'], 1j*self.native.ks)
            for band, selection in [('LOW', self.native.ks < .1), ('CORE', (self.native.ks >= .1) & (self.native.ks < 2.256195)),
                                    ('HIGH', self.native.ks >= 2.256195)]:
                summary, _ = residual_audit(self.native.ks, self.native.samples, prediction, self.settings,
                    indices=np.flatnonzero(selection), label=band)
                for r in summary:
                    block = {'HH': (slice(None), slice(0, 50)), 'CONTROL': (slice(None), slice(50, 51)),
                        'EL_CONTROL': (slice(6, 50), slice(50, 51)), 'EL_RB': (slice(6, 50), slice(0, 6))}.get(r['block'])
                    if block is None:
                        continue
                    residual = getattr((prediction-self.native.samples)[selection, block[0], block[1]], r['part'])
                    rows.append(dict(lag_count=c['count'], **r, signed_mean=float(residual.mean()),
                        dominant_mode=int(np.argmax(np.linalg.norm(residual, axis=(0, 2)))+(7 if block[0].start == 6 else 1)),
                        interpretation='Residual evidence only; isolated failure is not proof of systematic bias'))
        self.tables['rfa_failure_bands.csv'] = rows

    def scaling(self):
        require(self.native.tau > 0, 'Invalid half-chord/velocity normalization.')
        self.tables['rfa_low_frequency_audit.csv'] = [dict(quantity='tau', value=self.native.tau,
            definition='p=s*CREF/(2V); p=ik; p^2=-k^2; q applied once; A0/A1 free; no measured Q(0)')]
        return 'Frozen half-chord and flight-state scaling unchanged; free polynomial terms preserved'

    def finish(self):
        gates = (*GATES, *EXTRA_GATES)
        ready = all(self.checks.get(k, {}).get('status') == 'PASS' for k in
                    ('frozen_evidence', 'native_matrices', 'native_pk_operator', 'refinement_plan', 'real_solver',
                     'gaf_reproduction', 'B_weights', 'C_candidate_fit', 'D_scaling', 'E_rfa_pk', 'solver_messages', 'H_evidence'))
        valid = ready and all(self.checks.get(k, {}).get('status') == 'PASS' for k in gates)
        summary = [dict(check=k, **self.checks.get(k, dict(status='NOT_RUN', measured='', reason='Prerequisite not passed.')),
            RFA_FREQUENCY_MODEL_VALIDATED=str(ready).upper(), ASE_STATE_SPACE_VALIDATED=str(valid).upper()) for k in gates]
        for name, rows in {**self.native.tables, **self.tables}.items():
            write_csv(self.target/name, rows, fields=None if rows else ['status', 'reason'])
        write_csv(self.target/'rfa_refinement_validation_summary.csv', summary)
        for name in ('rfa_pk_closure_comparison.csv', 'rfa_realization_closure.csv', 'ase_state_space_sol145_comparison.csv'):
            if name not in self.tables:
                write_csv(self.target/name, [dict(status='NOT_RUN', reason='Independent frequency fit prerequisite not passed.')])
        if self.selected and 'A' in self.selected:
            # Reuse the existing exporter, but never its aggregate flags/report.
            from scipy.io import savemat
            from Nastran.ase_state_space import sensor_output
            c, d = sensor_output(50, self.selected['count'], self.native.c_sensor)
            data = dict(A=self.selected['A'], B_u=self.selected['B'], C=c, D=d,
                coefficients=self.selected['coeff'], lag_parameters=self.selected['beta'],
                M_h=self.native.m, C_h=self.native.d, K_h=self.native.k, k=self.native.ks,
                ASE_STATE_SPACE_VALIDATED=valid, RFA_FREQUENCY_MODEL_VALIDATED=ready)
            np.savez_compressed(plot_path(self.target/'ase_state_space.npz'), **data)
            savemat(self.target/'ase_state_space.mat', data)
        lines = ['# MA37 真实GAF频点加密与RFA验证', '',
            f'- RFA_FREQUENCY_MODEL_VALIDATED = {str(ready).upper()}',
            f'- ASE_STATE_SPACE_VALIDATED = {str(valid).upper()}',
            f'- 真实MSC调用：{self.solver_invoked}；仅本轮一次36点求解，不继续自动补点。',
            '- Mach=0.6，q=8971.365 Pa；50阶模态、1824个box、79 t质量保持冻结。',
            '- 27点训练、原5点测试、新4点盲检独立验收；拟合通过不等于频域或状态空间通过。', '',
            '| 检查 | 状态 | 说明 |', '|---|---|---|']
        lines += [f'| {r["check"]} | {r["status"]} | {r["reason"] or r["measured"]} |' for r in summary]
        orders = self.tables.get('rfa_lag_order_comparison.csv', [])
        lines += ['', '## 独立测试结果', '| lag数 | 测试集 | 块 | 分部 | RMS | 状态 |', '|---|---|---|---|---|---|']
        lines += [f'| {r["lag_count"]} | {r["phase"]} | {r["block"]} | {r["part"]} | {r["normalized_rms"]:.4%} | {r["status"]} |'
            for r in orders if r['phase'] in ('OLD_HOLDOUT', 'NEW_BLIND') and r['block'] in ('HH', 'CONTROL', 'EL_CONTROL', 'EL_RB')
            and r['normalized_rms'] is not None]
        if self.tables.get('gaf_reproduction.csv'):
            lines += ['', '## 真实数据复现', '| 矩阵 | 最大相对误差 |', '|---|---|']
            for name in ('MHH', 'BHH', 'KHH', 'HH', 'CONTROL'):
                values = [float(r['relative_error']) for r in self.tables['gaf_reproduction.csv'] if r['matrix'] == name]
                if values:
                    lines.append(f'| {name} | {max(values):.8g} |')
        history = self.tables.get('rfa_optimizer_history.csv', [])
        if history:
            lines += ['', '## 有限优化的终止证据', '| lag数 | 初值 | 次数 | 终止 |', '|---|---|---|---|']
            lines += [f'| {r["lag_count"]} | {r["start"]} | {r["evaluations"]} | {r["termination"]} |' for r in history]
            lines.append('部分候选到达预算或约束线搜索失败；本次未通过不证明Roger族不存在可行拟合。不得据此继续自动扩大预算或lag数量。')
        if self.tables.get('rfa_failure_bands.csv'):
            lines += ['', '## 分区残差诊断', '| lag数 | 频段 | 块 | 分部 | RMS | 主导模态 |', '|---|---|---|---|---|---|']
            lines += [f'| {r["lag_count"]} | {r["phase"]} | {r["block"]} | {r["part"]} | {r["normalized_rms"]:.4%} | {r["dominant_mode"]} |'
                for r in self.tables['rfa_failure_bands.csv'] if r['lag_count'] == 12 and r['normalized_rms'] is not None]
            lines += ['低频、核心区和高频统计均来自真实GAF。结合逐频点数据判断误差是否持续同号；不能将单点或单块失败自动推广为全频系统性偏差。']
        positives = self.tables.get('positive_rigid_real_roots.csv', [])
        if positives:
            lines += ['', '## 当前正刚体实根（未过滤）']
            lines += [f'- {r["branch"]}: lambda_R={float(r["eigenvalue_real"]):.12g} s^-1，分类{r["root_class"]}。' for r in positives]
        lines += ['', '## 限制与后续',
            '- 小正刚体实根保留原始数值及分类；不表示整机稳定，不作颤振抑制或控制设计结论。',
            '- 若两套留出测试未通过，E/F/G标记NOT_RUN；停止加点和增加lag数量。',
            '- 残差分区见rfa_failure_bands.csv；只有多频点同类证据才支持系统性偏差判断。',
            '- 下一步只考虑有证据支持的分块拟合、频率权重研究或Minimum-State/Karpel，不在本轮实施。']
        write_result_text(self.target/'rfa_refinement_report.md', '\n'.join(lines)+'\n', encoding='utf-8')
        return dict(output_dir=str(self.target), solver_invoked=self.solver_invoked,
            RFA_FREQUENCY_MODEL_VALIDATED=ready, ASE_STATE_SPACE_VALIDATED=valid)


@output_entry
def run_refinement(config, *, run_requested):
    refinement_settings(config.ase_rfa_refinement)
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    original = config.output_dir_path.resolve()
    target = original/'rfa_frequency_refinement'
    require(not target.is_symlink() and not target.is_relative_to(source) and not source.is_relative_to(original),
            'Refinement output overlaps frozen evidence.')
    target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(target, 'ase_rfa_refinement'):
        for name in (*MANAGED, *OUTPUTS):
            path = target/name
            require(path.resolve().parent == target and not path.is_symlink(), 'Linked cleanup refused.')
            unlink_result(path, missing_ok=True)
        audit = RefinementAudit(config, source, original, target)
        audit.finish()
        before = source_snapshot(source)
        pass
        try:
            good = audit.check('frozen_evidence', audit.native.frozen)
            if good:
                for row in audit.native.tables['frozen_evidence_audit.csv']:
                    p = Path(row['file'])
                    if p.suffix != '.py':
                        pass
                good = audit.check('native_matrices', audit.native.matrices)
            if good:
                audit.native.sensor_map()
                good = audit.check('native_pk_operator', audit.native.native_roots)
            if good:
                good = audit.check('A_current_fit_audit', audit.current)
            if good:
                good = audit.check('refinement_plan', audit.make_plan)
            if good and run_requested:
                good = audit.check('real_solver', audit.solve)
                if good:
                    good = audit.check('solver_messages', audit.messages)
                if good:
                    good = audit.check('gaf_reproduction', audit.reproduce)
                if good:
                    good = audit.check('B_weights', audit.weights)
                if good:
                    good = audit.check('C_candidate_fit', audit.fit)
                if good and audit.check('D_scaling', audit.scaling):
                    audit.closures()
        finally:
            evidence = [dict(file=str(p), sha256_before=value, sha256_after=file_hash(p) if result_is_file(p) else '',
                status='PASS' if result_is_file(p) and file_hash(p) == value else 'FAIL') for p, value in before.items()]
            audit.tables['evidence_manifest.csv'] = evidence
            audit.check('H_evidence', lambda: require(all(r['status'] == 'PASS' for r in evidence),
                'Frozen evidence changed.') or f'{len(evidence)} protected files unchanged')
        return audit.finish()
