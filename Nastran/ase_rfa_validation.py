"""Staged conversion-chain audit; all native solver evidence remains read-only."""

from __future__ import annotations

from Nastran.output_layout import locate_result

from Nastran.output_layout import output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.io import savemat

from Nastran.ase_actuator import theoretical_poles
from Nastran.ase_feedback import public_roots
from Nastran.ase_state_space import PlantAudit, compare_poles, require, sensor_output, system_eigensystem
from Nastran.ase_validation import file_hash, solver_messages, source_snapshot
from Nastran.flutter_diagnostics import write_csv
from Nastran.roger_rfa import evaluate, fit_roger, frequency_weights, realize, settings_from_dict
from Nastran.rfa_conversion import (
    VariableProjection, conversion_settings, method_continuation, optimize_lags,
    near_repeated_groups, pk_root, pole_errors, realization_closure, residual_audit,
    subspace_mac, weighted_mac,
)
from Nastran.runner.runner import _solver_output_lock


GATES = ('frozen_evidence', 'native_matrices', 'native_pk_operator', 'A_current_fit_audit',
         'B_weights', 'C_candidate_fit', 'D_scaling', 'E_rfa_pk', 'F_realization',
         'G_poles', 'solver_messages', 'H_evidence')
TABLES = ('frozen_evidence_audit.csv', 'native_matrix_audit.csv', 'native_mode_mapping.csv',
    'ase_dynamic_reference.csv', 'sensor_mapping_audit.csv', 'sensor_modal_mapping.csv',
    'native_pk_operator_audit.csv', 'rfa_frequency_residual.csv', 'rfa_control_column_residual.csv',
    'native_system_roots.csv', 'positive_rigid_real_roots.csv',
    'rfa_mode_residual.csv', 'rfa_residual_contributions.csv', 'rfa_fit_summary.csv',
    'rfa_weight_audit.csv', 'rfa_lag_order_comparison.csv', 'rfa_optimizer_history.csv',
    'rfa_low_frequency_audit.csv', 'rfa_pk_closure_comparison.csv',
    'rfa_realization_closure.csv', 'ase_state_space_sol145_comparison.csv',
    'rfa_method_continuation.csv', 'rfa_additional_roots.csv', 'ase_state_space_roots.csv',
    'mkaero_coverage.csv', 'solver_message_audit.csv', 'evidence_manifest.csv',
    'rfa_conversion_validation_summary.csv')
MANAGED = (*TABLES, 'native_generalized_matrices.npz', 'rfa_residual_heatmap.png',
    'rfa_conversion_report.md', 'ase_state_space.npz', 'ase_state_space.mat',
    *[f'rfa_candidate_{r}.npz' for r in (4, 6, 8, 10, 12)])


def cleanup(target):
    for name in MANAGED:
        path = target/name
        require(path.resolve().is_relative_to(target) and not path.is_symlink(),
                f'Refusing linked/out-of-directory cleanup: {path}')
        unlink_result(path, missing_ok=True)


def hard_gate(root):
    if root['root_class'] == 'ACTUATOR':
        return True
    if root['root_type'] == 'real':
        return False
    pole = complex(root['eigenvalue_real'], root['eigenvalue_imag'])
    return (root['root_class'] == 'ELASTIC_COMPLEX' or abs(pole.real/abs(pole)) <= .02
            or pole.real > 0)


class ConversionAudit:
    def __init__(self, config, source, original, target):
        self.config, self.source, self.original, self.target = config, source, original, target
        self.native = PlantAudit(config, source, target)
        self.settings = conversion_settings(config.ase_rfa_validation)
        self.checks, self.tables, self.candidates = {}, {}, []
        self.selected = None
        self.reason = ''

    def check(self, name, action):
        try:
            measured = action()
            self.checks[name] = dict(status='PASS', measured=str(measured), reason='')
        except FileNotFoundError as error:
            self.checks[name] = dict(status='UNVERIFIED', measured='', reason=str(error))
        except Exception as error:
            self.checks[name] = dict(status='FAIL', measured='', reason=f'{type(error).__name__}: {error}')
        print(f'RFA {name}: {self.checks[name]}', flush=True)
        self.finish()
        return self.checks[name]['status'] == 'PASS'

    def current(self):
        native = self.native
        with np.load(locate_result(self.original/'ase_state_space.npz')) as saved:
            for key, value in [('M_h', native.m), ('C_h', native.d), ('K_h', native.k),
                               ('k', native.ks), ('Q_hh', native.samples[:, :, :50]),
                               ('Q_hdelta', native.samples[:, :, 50:])]:
                require(np.array_equal(saved[key], value), f'Frozen candidate {key} differs from native evidence.')
            self.current_coeff, self.current_beta = saved['coefficients'].copy(), saved['lag_parameters'].copy()
        fitted = evaluate(self.current_coeff, self.current_beta, 1j*native.ks)
        summary, details = residual_audit(native.ks, native.samples, fitted, self.settings, label='CURRENT_REFERENCE')
        self.tables['rfa_fit_summary.csv'] = summary
        self.tables['rfa_frequency_residual.csv'] = details
        residual = fitted-native.samples
        weights = frequency_weights(native.ks, self.settings['frequency_weighting'])
        control, modes = [], []
        for i, wave in enumerate(native.ks):
            for j in range(50):
                item = dict(k=wave, frequency_index=i+1, mode_id=j+1,
                    classification='RIGID' if j < 6 else 'ELASTIC')
                x, y = native.samples[i, j, 50], fitted[i, j, 50]
                control.append(dict(**item, native_real=x.real, native_imag=x.imag,
                    fitted_real=y.real, fitted_imag=y.imag, real_residual=(y-x).real,
                    imaginary_residual=(y-x).imag, absolute_residual=abs(y-x),
                    normalized_real_residual=abs((y-x).real)/max(abs(x.real),
                        np.max(abs(native.samples[:, j, 50].real))*1e-8, 1e-30),
                    normalized_imaginary_residual=abs((y-x).imag)/max(abs(x.imag),
                        np.max(abs(native.samples[:, j, 50].imag))*1e-8, 1e-30)))
                for part in ('real', 'imag'):
                    target = getattr(native.samples[i, j, :50], part)
                    err = getattr(residual[i, j, :50], part)
                    modes.append(dict(**item, part=part, native_row_norm=np.linalg.norm(target),
                        absolute_row_residual=np.linalg.norm(err),
                        relative_row_residual=np.linalg.norm(err)/max(np.linalg.norm(target), 1e-30),
                        complex_frobenius_row_residual=np.linalg.norm(residual[i, j, :50])))
        self.tables['rfa_control_column_residual.csv'] = control
        self.tables['rfa_mode_residual.csv'] = modes
        errors = weights[:, None]*residual[:, 6:, 50].real**2
        contributions = []
        for axis, values in [('FREQUENCY', errors.sum(axis=1)), ('MODE', errors.sum(axis=0))]:
            for index in np.argsort(-values):
                contributions.append(dict(axis=axis, frequency_index=int(index+1) if axis == 'FREQUENCY' else None,
                    k=native.ks[index] if axis == 'FREQUENCY' else None,
                    mode_id=int(index+7) if axis == 'MODE' else None,
                    weighted_squared_error=float(values[index]),
                    fraction=float(values[index]/max(errors.sum(), 1e-30)),
                    denominator='EL_CONTROL_REAL_WEIGHTED_SSE'))
        self.tables['rfa_residual_contributions.csv'] = contributions
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
        for col, part in enumerate(('real', 'imag')):
            for row, block in enumerate(('HH', 'CONTROL')):
                values = getattr(residual[:, :, :50] if row == 0 else residual[:, :, 50:], part)
                values = np.linalg.norm(values, axis=2).T
                im = axes[row, col].imshow(np.log10(np.maximum(values, 1e-16)), aspect='auto', origin='lower')
                axes[row, col].set_title(f'{block}: log10 absolute {part} row residual')
                axes[row, col].set_xlabel('Native reduced-frequency index (1..24)')
                axes[row, col].set_ylabel('Native modal index (1..50)')
                axes[row, col].set_xticks([0, 5, 11, 17, 23], [1, 6, 12, 18, 24])
                axes[row, col].set_yticks([0, 9, 19, 29, 39, 49], [1, 10, 20, 30, 40, 50])
                fig.colorbar(im, ax=axes[row, col])
        fig.savefig(plot_path(self.target/'rfa_residual_heatmap.png'), dpi=160)
        plt.close(fig)
        return 'Existing coefficients only; complete blocks and elastic-control contributions audited.'

    def weights(self):
        self.holdout = np.array(self.settings['holdout_indices'], int)-1
        require(len(self.holdout) > 0 and len(set(self.holdout)) == len(self.holdout)
                and np.all((self.holdout >= 0) & (self.holdout < 24)), 'Invalid holdout indices.')
        self.training = np.array([i for i in range(24) if i not in self.holdout])
        projection = VariableProjection(self.native.ks, self.native.samples, self.training, self.settings)
        weights = frequency_weights(self.native.ks, self.settings['frequency_weighting'])
        rows = [dict(kind='FREQUENCY', index=i+1, value=w, holdout=i in self.holdout,
                     definition=self.settings['frequency_weighting']) for i, w in enumerate(weights)]
        rows += [dict(kind='MODE', index=i+1, value=w, definition='Native modal coordinate order')
                 for i, w in enumerate(self.settings['mode_weights'] or [1.]*50)]
        for i, block in enumerate(projection.blocks):
            for part, scale in zip(('real', 'imag'), block['scale']):
                rows.append(dict(kind='BLOCK', index=i+1, block='HH' if i == 0 else 'CONTROL', part=part,
                    value=block['weight'], training_normalization=float(scale),
                    definition='Independent-entry LS; shared beta objective has equal physical block priority'))
        self.tables['rfa_weight_audit.csv'] = rows
        return 'All frequency/block/mode weights fixed before fitting; holdout GAF excluded from beta optimization.'

    def fit(self):
        n, settings = self.native, self.settings
        projection = VariableProjection(n.ks, n.samples, self.training, settings)
        all_projection = VariableProjection(n.ks, n.samples, np.arange(24), settings)
        orders, history = [], []
        for count in settings['lag_counts']:
            initial = np.geomspace(n.ks[0], n.ks[-1], count)
            initial_coeff, initial_info = projection.fit(initial)
            initial_prediction = evaluate(initial_coeff, initial, 1j*n.ks)
            initial_fit, _ = residual_audit(n.ks, n.samples, initial_prediction,
                                          settings, indices=self.training, label='LOG_INITIAL_TRAINING')
            initial_holdout, initial_points = residual_audit(n.ks, n.samples, initial_prediction,
                settings, indices=self.holdout, label='LOG_INITIAL_HOLDOUT')
            beta, starts = optimize_lags(projection, count, n.ks, settings)
            history += starts
            training_coeff, training_info = projection.fit(beta)
            prediction = evaluate(training_coeff, beta, 1j*n.ks)
            holdout, holdout_points = residual_audit(n.ks, n.samples, prediction, settings,
                                                    indices=self.holdout, label='HOLDOUT')
            training, _ = residual_audit(n.ks, n.samples, prediction, settings,
                                        indices=self.training, label='TRAINING')
            held_pass = all(r['status'] == 'PASS' for r in [*training, *holdout])
            coeff, info = all_projection.fit(beta) if held_pass else (training_coeff, training_info)
            phase = 'ALL_REFIT' if held_pass else 'TRAINING_FIT_ALL_POINT_DIAGNOSTIC'
            full, points = residual_audit(n.ks, n.samples, evaluate(coeff, beta, 1j*n.ks), settings, label=phase)
            passed = held_pass and all(r['status'] == 'PASS' for r in full)
            candidate = dict(count=count, beta=beta, coeff=coeff, fit_pass=passed,
                objective=projection.objective(np.log(beta)), coefficient_source=phase)
            self.candidates.append(candidate)
            for phase_name, summary, phase_beta, phase_coeff, phase_info in [
                    ('LOG_INITIAL_TRAINING', initial_fit, initial, initial_coeff, initial_info),
                    ('LOG_INITIAL_HOLDOUT', initial_holdout, initial, initial_coeff, initial_info),
                    ('TRAINING', training, beta, training_coeff, training_info),
                    ('HOLDOUT', holdout, beta, training_coeff, training_info),
                    (phase, full, beta, coeff, info)]:
                orders += [dict(lag_count=count, **row, beta=';'.join(map(str, phase_beta)),
                    candidate_fit_pass=passed, states=102+50*count,
                    lag_poles_per_s=';'.join(map(str, -phase_beta/n.tau)),
                    lag_poles_stable=bool(np.all(phase_beta > 0)),
                    scaled_condition=max(x['scaled_condition'] for x in phase_info),
                    coefficient_norm=float(np.linalg.norm(phase_coeff))) for row in summary]
            self.tables.setdefault('rfa_frequency_residual.csv', []).extend(
                dict(lag_count=count, **r) for r in [*initial_points, *holdout_points, *points])
            np.savez_compressed(plot_path(self.target/f'rfa_candidate_{count}.npz'), coefficients=coeff,
                beta=beta, k=n.ks, fit_pass=passed, coefficient_source=phase,
                RFA_FREQUENCY_MODEL_VALIDATED=False, ASE_STATE_SPACE_VALIDATED=False)
            print(f'Roger {count}: holdout={held_pass}, fit={passed}', flush=True)
            self.tables['rfa_lag_order_comparison.csv'] = orders
            self.tables['rfa_optimizer_history.csv'] = history
            self.finish()
        require(any(c['fit_pass'] for c in self.candidates),
                'No bounded candidate passed independent block/subblock and holdout fit gates.')
        return 'At least one candidate passed training, held-out and all-point frequency audits.'

    def scaling(self):
        n = self.native
        rows = [dict(quantity='tau', value=n.tau, units='s',
                     definition='CREF/(2*abs(physical velocity)); negative FLFACT requests eigenvectors'),
                dict(quantity='p_squared_at_ik', value='-k^2', definition='Exact identity'),
                dict(quantity='native_k_zero', value=False, definition='No native zero-frequency sample')]
        legacy, _ = fit_roger(n.ks, n.samples, self.current_beta, settings_from_dict({}))
        projection = VariableProjection(n.ks, n.samples, np.arange(24), self.settings)
        free, info = projection.fit(self.current_beta)
        for name, coeff in [('HARD_LOWEST_THREE_REFERENCE', legacy), ('FREE_SAME_BETA_REFERENCE', free),
                            *[(f'CANDIDATE_{c["count"]}', c['coeff']) for c in self.candidates]]:
            zero_estimates = []
            for count in (2, 3):
                for part in ('real', 'imag_slope'):
                    x = (n.ks[:count]/n.ks[count-1])**2
                    data = n.samples[:count].real if part == 'real' else n.samples[:count].imag/n.ks[:count, None, None]
                    design = np.column_stack([x**i for i in range(count)])
                    extrapolated = linalg.solve(design, data.reshape(count, -1))[0].reshape(50, 51)
                    limit = coeff[0] if part == 'real' else coeff[1]+np.einsum(
                        'i,ijk->jk', 1/(self.current_beta if 'REFERENCE' in name else next(
                            c['beta'] for c in self.candidates if name == f'CANDIDATE_{c["count"]}')), coeff[3:])
                    zero_estimates.append(dict(quantity=f'{part}_derived_{count}_point_difference',
                        model=name, value=np.linalg.norm(limit-extrapolated),
                        definition='Extrapolation sensitivity, NOT error against a measured k=0 matrix'))
            rows += zero_estimates
            rows += [dict(quantity='A2_HH_norm', model=name, value=np.linalg.norm(coeff[2, :, :50]),
                          definition='M_eff=M-q*tau^2*A2_hh'),
                     dict(quantity='A2_CONTROL_norm', model=name, value=np.linalg.norm(coeff[2, :, 50]),
                          definition='q*tau^2*A2_delta*actuator acceleration; includes command coefficient')]
        rows.append(dict(quantity='free_same_beta_condition', value=max(r['scaled_condition'] for r in info)))
        self.tables['rfa_low_frequency_audit.csv'] = rows
        require(n.tau > 0 and np.isfinite(n.tau), 'Invalid aerodynamic time scaling.')
        return 'Free A0/A1 and original hard constraints compared; zero-frequency truth is unavailable.'

    def pk(self, candidate):
        n, beta, coeff = self.native, candidate['beta'], candidate['coeff']
        qr = CubicSpline(n.ks, n.samples[:, :, :50].real, axis=0, bc_type='natural')
        qi = CubicSpline(n.ks, n.samples[:, :, :50].imag/n.ks[:, None, None], axis=0, bc_type='natural')
        original = lambda k: qr(k)+1j*k*qi(k)
        fitted = lambda k: evaluate(coeff, beta, [1j*k])[0, :, :50]
        comparisons, roots, paths = [], {}, {}
        groups = near_repeated_groups(n.baseline)
        grouped = {n.baseline[i]['branch'] for group in groups for i in group}
        targets = [r for r in n.baseline if r['root_class'] == 'ELASTIC_COMPLEX']
        require(len(targets) == 44, 'The frozen 44 elastic oscillatory target set is incomplete.')
        for row in n.baseline:
            if row['root_type'] != 'oscillatory' or row['root_class'] == 'ACTUATOR':
                continue
            seed = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
            vector = row['coordinates'][:50]
            initial = pk_root(seed, vector, original, n.m, n.d, n.k, self.config.q_inf, n.tau)
            native_mac = weighted_mac(vector, initial['vector'], n.m)
            initial_error = pole_errors(seed, initial['pole'], native_mac)
            original_errors = initial_error['reason'].split(';') if initial_error['reason'] else []
            initial_ok = initial_error['status'] == 'PASS' or (row['branch'] in grouped
                and original_errors == ['MAC_BELOW_0.95'])
            require(initial['converged'] and initial_ok,
                    f'Original OP4 PK root could not be independently reproduced: {row["branch"]}')
            previous = initial
            path = [initial]
            path_valid = True
            for fraction in (.25, .5, .75, 1.):
                aero = lambda k: (1-fraction)*original(k)+fraction*fitted(k)
                result = pk_root(previous['pole'], previous['vector'], aero, n.m, n.d, n.k,
                                 self.config.q_inf, n.tau)
                adjacent = weighted_mac(previous['vector'], result['vector'], n.m)
                path_valid &= result['converged'] and adjacent >= .95
                previous = result
                path.append(result)
            mac = weighted_mac(vector, previous['vector'], n.m)
            error = pole_errors(seed, previous['pole'], mac)
            covered = n.ks[0] <= previous['k'] <= n.ks[-1]
            passed = error['status'] == 'PASS' and path_valid and covered
            roots[row['branch']] = previous
            paths[row['branch']] = path
            comparisons.append(dict(lag_count=candidate['count'], native_branch=row['branch'],
                native_class=row['root_class'], validation_tier='HARD' if hard_gate(row) else 'DIAGNOSTIC',
                lambda_native_real=seed.real, lambda_native_imag=seed.imag,
                lambda_rfa_pk_real=previous['pole'].real, lambda_rfa_pk_imag=previous['pole'].imag,
                operator_residual=previous['residual'], iterations=previous['iterations'],
                path_valid=path_valid, reduced_frequency=previous['k'], coverage=covered,
                **{k: v for k, v in error.items() if k != 'status'}, status='PASS' if passed else 'FAIL',
                failure_source='' if passed else 'ROOT_IDENTITY_AMBIGUOUS' if not path_valid else 'RFA_FIT_ERROR'))
        by_branch = {r['native_branch']: r for r in comparisons}
        for group in groups:
            originals = [n.baseline[i] for i in group]
            if not all(r['branch'] in roots for r in originals):
                continue
            branches = [r['branch'] for r in originals]
            spaces = [np.column_stack([paths[b][stage]['vector'] for b in branches]) for stage in range(5)]
            original_space = np.column_stack([r['coordinates'][:50] for r in originals])
            correlation = subspace_mac(original_space, spaces[-1], n.m)
            adjacent = min(subspace_mac(x, y, n.m) for x, y in zip([original_space, *spaces[:-1]], spaces))
            converged = all(p['converged'] for b in branches for p in paths[b])
            for old in originals:
                item = by_branch[old['branch']]
                item.update(identity='SUBSPACE_SET_ONLY', single_vector_MAC=item['MAC'],
                            subspace_MAC=correlation, path_subspace_MAC_min=adjacent)
                errors = pole_errors(complex(old['eigenvalue_real'], old['eigenvalue_imag']),
                                     roots[old['branch']]['pole'], correlation)
                item.update(errors)
                if adjacent < .95 or not converged or not item['coverage']:
                    item.update(status='UNVERIFIED', failure_source='ROOT_IDENTITY_AMBIGUOUS')
                else:
                    item['failure_source'] = '' if item['status'] == 'PASS' else 'RFA_FIT_ERROR'
        self.tables.setdefault('rfa_pk_closure_comparison.csv', []).extend(comparisons)
        candidate['pk_roots'] = roots
        return all(r['status'] == 'PASS' for r in comparisons if r['validation_tier'] == 'HARD')

    def realization(self, candidate):
        n = self.native
        a, b, effective, audit = realize(n.m, n.d, n.k, candidate['coeff'], candidate['beta'],
                                        self.config.q_inf, n.tau, n.parameters)
        candidate.update(A=a, B=b, effective=effective)
        recovered, rows = realization_closure(a, b, effective, n.m, n.d, n.k, candidate['coeff'],
            candidate['beta'], n.ks, self.config.q_inf, n.tau, n.parameters)
        self.tables.setdefault('rfa_realization_closure.csv', []).extend(
            dict(lag_count=candidate['count'], **r) for r in rows)
        candidate['recovered'] = recovered
        return (all(r['status'] == 'PASS' for r in rows) and audit['condition_number'] <= 1e8
                and audit['linear_solve_relative_residual'] <= 1e-10)

    def poles(self, candidate):
        n = self.native
        numerical, _, _, _ = system_eigensystem(candidate['A'], n.m, n.k, n.parameters)
        matches, extra, _ = compare_poles(n.baseline, numerical, n.m, f'lag_{candidate["count"]}')
        by_native = {r['branch']: r for r in n.baseline}
        by_numerical = {r['index']: r for r in numerical}
        by_match = {r['native_branch']: r for r in matches}
        for group in near_repeated_groups(n.baseline):
            originals = [n.baseline[i] for i in group]
            x = np.column_stack([r['coordinates'][:50] for r in originals])
            y = np.column_stack([by_numerical[by_match[r['branch']]['state_space_index']]['coordinates'][:50]
                                 for r in originals])
            mac = subspace_mac(x, y, n.m)
            for old in originals:
                item = by_match[old['branch']]
                item.update(identity='SUBSPACE_SET_ONLY_NO_UNIQUE_DELTA', single_vector_MAC=item['MAC'],
                            subspace_MAC=mac, delta_lambda_real=None, delta_lambda_imag=None)
        histories = []
        for item in matches:
            old, new = by_native[item['native_branch']], by_numerical[item['state_space_index']]
            hard = hard_gate(old)
            item['validation_tier'] = 'HARD' if hard else 'DIAGNOSTIC'
            item['failure_source'] = '' if item['status'] == 'PASS' else 'UNRESOLVED'
            if old['root_type'] == 'oscillatory' and old['root_class'] != 'ACTUATOR':
                errors = pole_errors(complex(old['eigenvalue_real'], old['eigenvalue_imag']),
                                     complex(new['eigenvalue_real'], new['eigenvalue_imag']),
                                     item.get('subspace_MAC', item['MAC']))
                item.update(errors)
            if old['root_class'] == 'ACTUATOR':
                pole = complex(new['eigenvalue_real'], new['eigenvalue_imag'])
                theory = min(theoretical_poles(n.parameters), key=lambda p: abs(p-pole))
                item['actuator_theoretical_real'] = theory.real
                item['actuator_theoretical_imag'] = theory.imag
                item['actuator_theory_relative_error'] = abs(pole-theory)/abs(theory)
                if item['actuator_theory_relative_error'] > 1e-3:
                    item['status'], item['reason'] = 'FAIL', 'ACTUATOR_THEORY_ERROR'
            if old.get('aligned_root_subspace') is not None and item.get('subspace_MAC', 0) < .95:
                item['status'], item['reason'] = 'UNVERIFIED', 'SUBSPACE_IDENTITY_AMBIGUOUS'
            if item['status'] != 'PASS':
                item['failure_source'] = 'ROOT_IDENTITY_AMBIGUOUS' if item['MAC'] < .95 else 'UNRESOLVED'
                seed = candidate['pk_roots'].get(old['branch'])
                if seed and seed['converged']:
                    pole, vector, path = method_continuation(seed['pole'], seed['vector'],
                        candidate['coeff'], candidate['beta'], n.m, n.d, n.k, self.config.q_inf, n.tau)
                    histories += [dict(lag_count=candidate['count'], native_branch=old['branch'], **r) for r in path]
                    target = complex(new['eigenvalue_real'], new['eigenvalue_imag'])
                    closure = abs(pole-target)/max(abs(target), 1e-8)
                    final_mac = weighted_mac(vector, new['coordinates'][:50], n.m)
                    if (len(path) == 5 and all(r['status'] == 'PASS' for r in path)
                            and closure <= 1e-5 and final_mac >= .95):
                        item['failure_source'] = 'PK_RFA_METHOD_DIFFERENCE'
                        item['method_extension_relative_error'] = closure
                        if not hard:
                            item['status'] = 'DIAGNOSTIC_EXPLAINED'
                if old.get('aligned_root_subspace') is not None and item.get('subspace_MAC', 0) < .95:
                    item['status'], item['failure_source'] = 'UNVERIFIED', 'ROOT_IDENTITY_AMBIGUOUS'
            item['lag_count'] = candidate['count']
        self.tables.setdefault('ase_state_space_sol145_comparison.csv', []).extend(matches)
        self.tables.setdefault('rfa_method_continuation.csv', []).extend(histories)
        self.tables.setdefault('rfa_additional_roots.csv', []).extend(dict(lag_count=candidate['count'], **r,
            failure_source='UNRESOLVED' if r['status'] == 'FAIL_UNEXPLAINED_GROWTH' else '') for r in extra)
        self.tables['ase_state_space_roots.csv'] = [dict(lag_count=candidate['count'], **{
            k: v for k, v in r.items() if k not in ('coordinates', 'left_vector', 'matching_vector')}) for r in numerical]
        self.tables['mkaero_coverage.csv'] = [dict(index=r['index'], classification=r['root_class'],
            lambda_real=r['eigenvalue_real'], lambda_imag=r['eigenvalue_imag'],
            k=abs(r['eigenvalue_imag'])*n.tau if r['root_type'] != 'real' else None,
            status='ZERO_FREQUENCY_LIMIT' if r['root_type'] == 'real' else 'IN_TABLE' if
            n.ks[0] <= abs(r['eigenvalue_imag'])*n.tau <= n.ks[-1] else 'OUTSIDE_FROZEN_TABLE_DIAGNOSTIC')
            for r in numerical]
        return (len(matches) == len(n.baseline) and all(r['status'] in ('PASS', 'DIAGNOSTIC_EXPLAINED') for r in matches)
                and not any(r['status'] == 'FAIL_UNEXPLAINED_GROWTH' for r in extra))

    def closures(self):
        passed_e, passed_f, passed_g = False, False, False
        for candidate in self.candidates:
            if not candidate['fit_pass']:
                continue
            self.selected = candidate
            e = self.pk(candidate)
            passed_e |= e
            if not e:
                continue
            f = self.realization(candidate)
            passed_f |= f
            if not f:
                continue
            g = self.poles(candidate)
            passed_g |= g
            if g:
                break
        self.checks['E_rfa_pk'] = dict(status='PASS' if passed_e else 'FAIL', measured=passed_e,
            reason='' if passed_e else 'No frequency-fit candidate reproduced all hard-tier PK target roots.')
        self.checks['F_realization'] = dict(status='PASS' if passed_f else 'FAIL' if passed_e else 'NOT_RUN',
            measured=passed_f, reason='' if passed_f else 'Precondition or realization closure failed.')
        self.checks['G_poles'] = dict(status='PASS' if passed_g else 'FAIL' if passed_f else 'NOT_RUN',
            measured=passed_g, reason='' if passed_g else 'Precondition or layered pole verification failed.')
        self.finish()

    def messages(self):
        rows = []
        for directory in (self.source/'stage1/sol144', self.source/'stage1/sol145', self.native.directory):
            files = list(directory.glob('*.f06'))
            require(files, f'Missing native solver results: {directory}')
            for f06 in files:
                require('END OF JOB' in read_result_text(f06, errors='replace'), f'Incomplete native job: {f06}')
                for suffix in ('.f06', '.f04', '.log'):
                    path = f06.with_suffix(suffix)
                    require(result_is_file(path), f'Missing warning evidence: {path}')
                    rows += solver_messages(path)
        self.tables['solver_message_audit.csv'] = rows
        require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in rows), 'Unresolved native computational warning.')
        return 'Native results only; solver was not invoked.'

    def finish(self):
        valid = all(self.checks.get(name, {}).get('status') == 'PASS' for name in GATES)
        frequency_valid = all(self.checks.get(name, {}).get('status') == 'PASS'
                              for name in ('C_candidate_fit', 'E_rfa_pk', 'H_evidence'))
        summary = [dict(check=name, **self.checks.get(name, dict(status='NOT_RUN', measured='', reason='Prerequisite not passed.')),
            RFA_FREQUENCY_MODEL_VALIDATED=str(frequency_valid).upper(),
            ASE_STATE_SPACE_VALIDATED=str(valid).upper()) for name in GATES]
        summary.append(dict(check='ASE_STATE_SPACE_VALIDATED', status='PASS' if valid else 'FAIL',
            measured=str(valid).upper(), reason='' if valid else 'Mandatory staged gates did not all pass.',
            RFA_FREQUENCY_MODEL_VALIDATED=str(frequency_valid).upper(), ASE_STATE_SPACE_VALIDATED=str(valid).upper()))
        for name, rows in {**self.native.tables, **self.tables}.items():
            write_csv(self.target/name, rows, fields=None if rows else ['status', 'reason'])
        for name in TABLES:
            if name not in self.tables and name not in self.native.tables and name != 'rfa_conversion_validation_summary.csv':
                write_csv(self.target/name, [dict(status='NOT_RUN', reason='No evidence generated; prerequisite not passed.')])
        write_csv(self.target/'rfa_conversion_validation_summary.csv', summary)
        selected = self.selected
        if selected and 'A' in selected:
            n = self.native
            c, d = sensor_output(50, selected['count'], n.c_sensor)
            data = dict(A=selected['A'], B_u=selected['B'], C=c, D=d, B_g=np.zeros((len(c.T), 0)),
                M_h=n.m, C_h=n.d, K_h=n.k, Q_hh=n.samples[:, :, :50], Q_hdelta=n.samples[:, :, 50:],
                k=n.ks, coefficients=selected['coeff'], lag_parameters=selected['beta'],
                ASE_STATE_SPACE_VALIDATED=valid, RFA_FREQUENCY_MODEL_VALIDATED=frequency_valid,
                actuator_parameter_source='VERIFICATION_ONLY', structural_damping='ZERO')
            np.savez_compressed(plot_path(self.target/'ase_state_space.npz'), **data)
            savemat(self.target/'ase_state_space.mat', data)
        lines = ['# MA37 RFA转换链验证报告', '',
            f'- ASE_STATE_SPACE_VALIDATED = {str(valid).upper()}',
            f'- RFA_FREQUENCY_MODEL_VALIDATED = {str(frequency_valid).upper()}',
            '- Mach=0.6，q=8971.365 Pa；不调用MSC、不改写冻结基线。',
            '- 20 Hz、阻尼比0.7的执行机构仍为VERIFICATION_ONLY。',
            '- 保留完整50阶结构模态；本报告不声明控制优化或整机稳定。', '',
            '| 检查 | 状态 | 原因／实测值 |', '|---|---|---|']
        lines += [f'| {r["check"]} | {r["status"]} | {str(r.get("reason") or r.get("measured", "")).replace(chr(10), " ")} |' for r in summary]
        if self.candidates:
            lines += ['', '## 有限候选', '| lag数 | 频域及留出验收 | 训练目标 |', '|---|---|---|']
            lines += [f'| {c["count"]} | {c["fit_pass"]} | {c["objective"]:.8g} |' for c in self.candidates]
            if not any(c['fit_pass'] for c in self.candidates):
                lines += ['', '无候选通过独立验收，不推荐任何lag阶数用于正式控制模型。',
                    '较小训练误差不能替代留出检查，也不能以12项默认优于较低阶模型。']
            comparisons = self.tables.get('rfa_lag_order_comparison.csv', [])
            lines += ['', '### 留出频点误差', '| lag数 | 块 | 实/虚部 | 归一化RMS | 状态 |', '|---|---|---|---|---|']
            lines += [f'| {r["lag_count"]} | {r["block"]} | {r["part"]} | {r["normalized_rms"]:.4%} | {r["status"]} |'
                      for r in comparisons if r['phase'] == 'HOLDOUT' and r['block'] in ('HH', 'CONTROL', 'EL_CONTROL')
                      and r['normalized_rms'] is not None]
            failed = [r for r in self.tables.get('rfa_frequency_residual.csv', [])
                      if r['phase'] == 'HOLDOUT' and r['status'] == 'FAIL']
            lines += ['', '### 未通过的留出频点', '| lag数 | 块 | 部分 | k | 判据 |', '|---|---|---|---|---|']
            lines += [f'| {r.get("lag_count", "")} | {r["block"]} | {r["part"]} | {r["k"]} | {r["gate"]} |' for r in failed]
            lines += ['', '原24点覆盖约六个数量级的k范围。低训练误差与较大留出误差并存时，',
                      '只能记录插值泛化／过拟合风险，不能声称状态空间实现已被验证或已定位为错误。']
        if 'positive_rigid_real_roots.csv' in self.tables:
            lines += ['', '## 原生小正刚体实根（未过滤）']
            for r in self.tables['positive_rigid_real_roots.csv']:
                lines.append(f'- 分支 {r["branch"]}: lambda_R={r["eigenvalue_real"]:.12g} s^-1，'
                             f'分类 {r["root_class"]}；坐标来源 {r.get("vector_origin", "NOT_AVAILABLE")}。')
        if 'rfa_residual_contributions.csv' in self.tables:
            contributions = self.tables['rfa_residual_contributions.csv']
            lines += ['', '## 原候选控制列实部残差',
                '8.03%对应44阶弹性控制子块；完整50阶控制列必须单独报告。']
            for axis in ('FREQUENCY', 'MODE'):
                for r in [r for r in contributions if r['axis'] == axis][:3]:
                    lines.append(f'- {axis}: {r["k"] if axis == "FREQUENCY" else r["mode_id"]}，加权残差贡献 {r["fraction"]:.2%}。')
        lines += ['', '## 门禁与证据限制',
            '- 已存在的小正刚体实根不得归零、过滤或解释为数值误差。',
            '- 二级诊断通过不代表极点一致；未解释差异继续阻止总验收。',
            '- 原数据没有k=0；低频外推敏感性不是对真实零频矩阵的误差。',
            '- 开环机体极点不能单独验证控制列，必须通过独立控制频域及指令通道闭合。',
            '- F/G未执行时不生成新的状态空间候选，不用旧702状态结果冒充新验收。']
        write_result_text(self.target/'rfa_conversion_report.md', '\n'.join(lines)+'\n', encoding='utf-8')
        return dict(ASE_STATE_SPACE_VALIDATED=valid, RFA_FREQUENCY_MODEL_VALIDATED=frequency_valid,
                    solver_invoked=False, output_dir=str(self.target))


@output_entry
def run_rfa_validation(config):
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    original = config.output_dir_path.resolve()
    unresolved = original/'rfa_conversion_diagnostics'
    target = unresolved.resolve()
    require(not unresolved.is_symlink() and target.is_relative_to(original), 'Linked validation output refused.')
    require(not target.is_relative_to(source) and not source.is_relative_to(original), 'Output overlaps frozen stages.')
    target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(target, 'ase_rfa_validation'):
        cleanup(target)
        audit = ConversionAudit(config, source, original, target)
        audit.finish()  # A stale TRUE is revoked before reading any source.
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
                    audit.tables['native_system_roots.csv'] = public_roots(audit.native.baseline)
                    audit.tables['positive_rigid_real_roots.csv'] = public_roots([
                        r for r in audit.native.baseline if r['root_class'] == 'RIGID_REAL'
                        and r['eigenvalue_real'] > 0])
            if good and audit.check('A_current_fit_audit', audit.current) and audit.check('B_weights', audit.weights):
                fit_ok = audit.check('C_candidate_fit', audit.fit)
                scale_ok = audit.check('D_scaling', audit.scaling)
                if fit_ok and scale_ok:
                    audit.closures()
            if hasattr(audit.native, 'directory'):
                audit.check('solver_messages', audit.messages)
        except Exception as error:
            audit.checks['G_poles'] = dict(status='FAIL', measured='', reason=f'Pipeline exception: {error}')
        finally:
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            audit.tables['evidence_manifest.csv'] = [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p, h in before.items()]
            audit.check('H_evidence', lambda: require(before == after, 'Frozen source evidence changed.')
                        or f'{len(before)} protected files unchanged')
        return audit.finish()
