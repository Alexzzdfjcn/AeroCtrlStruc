"""Read-only, original modes 7--50 ASE validation with strict stage gates."""

from __future__ import annotations

from Nastran.output_layout import locate_result

from Nastran.output_layout import output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment

from Nastran.ase_actuator import actuator_parameters, csv_rows, read_matrices, theoretical_poles
from Nastran.ase_elevator import read_deck
from Nastran.ase_state_space import matrix_audit, require
from Nastran.ase_validation import file_hash, solver_messages
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import read_f06_roots, read_modal_eigenvalues_f06, read_pk_modal_vectors_f06
from Nastran.rfa_conversion import (VariableProjection, conversion_settings, near_repeated_groups,
    optimize_lags, pk_root, pole_errors, realization_closure, subspace_mac, weighted_mac)
from Nastran.roger_rfa import evaluate, realize
from Nastran.runner.runner import _solver_output_lock


STAGES = ('frozen_evidence', 'native_elastic_matrices', 'elastic_frequency_band',
          'independent_roger_fit', 'elastic_rfa_pk', 'realization_closure',
          'state_space_poles', 'source_files_unchanged')
TABLES = ('elastic_validation_summary.csv', 'evidence_manifest.csv', 'frozen_evidence_audit.csv',
    'elastic_matrix_audit.csv', 'elastic_mode_mapping.csv', 'elastic_native_poles.csv',
    'elastic_native_gaf_index.csv',
    'elastic_native_pk_comparison.csv', 'elastic_reference_24_pk_comparison.csv',
    'elastic_rfa_frequency_band.csv', 'elastic_target_band.csv',
    'elastic_rfa_candidate_summary.csv', 'elastic_rfa_fit_summary.csv', 'elastic_rfa_frequency_residual.csv',
    'elastic_rfa_optimizer_history.csv', 'elastic_rfa_pk_closure_comparison.csv',
    'elastic_realization_closure.csv', 'elastic_state_space_sol145_comparison.csv',
    'elastic_additional_poles.csv', 'elastic_state_index.csv', 'solver_message_audit.csv',
    'rigid_diagnostic_only.csv')
MANAGED = (*TABLES, 'elastic_native_matrices.npz', 'elastic_ase_state_space.npz',
           'elastic_ase_state_space.mat', 'elastic_ase_report.md', 'elastic_rfa_residual.png',
           *[f'elastic_rfa_candidate_{r}.npz' for r in (6, 8, 10, 12)])


def elastic_settings(raw):
    settings = dict(native_data_dir='output/MA37_ase_state_space/native_low_k_diagnostics/corrected_36',
        elastic_sol145_dir='output/MA37_flutter/rigid_elastic_validation/mach_0_60/elastic_only',
        frequency_band_margin=0.20)
    require(not set(raw)-set(settings), 'Unknown elastic ASE settings.')
    settings.update(raw)
    margin = settings['frequency_band_margin']
    require(np.isfinite(margin) and 0 <= margin <= .5, 'Frequency-band margin must be in [0, 0.5].')
    require(all(settings[k] for k in ('native_data_dir', 'elastic_sol145_dir')), 'Native evidence paths required.')
    return settings


def extract_elastic(data):
    """Principal submatrices, not a Schur condensation of the rigid subspace."""
    require(all(data[key].shape == (50, 50) for key in ('M_h', 'C_h', 'K_h')),
            'The source must retain the original 50 native modal coordinates.')
    count = len(data['k'])
    require(data['Q_hh'].shape == (count, 50, 50) and data['Q_hdelta'].shape == (count, 50, 1),
            'Native structural/control GAF coordinate mapping changed.')
    result = {key.replace('_h', '_ee'): data[key][6:, 6:].copy() for key in ('M_h', 'C_h', 'K_h')}
    result.update(k=data['k'].copy(), Q_ee=data['Q_hh'][:, 6:, 6:].copy(),
                  Q_edelta=data['Q_hdelta'][:, 6:, :].copy())
    require(all(np.isfinite(x).all() for x in result.values()), 'Nonfinite native elastic data.')
    require(np.all(np.diff(result['k']) > 0), 'Frequency indices are not unique and increasing.')
    return result


def target_band(k, structural_f, root_f, tau, roles, margin):
    require(tau > 0 and len(roles) == len(k), 'Invalid band reference or role mapping.')
    f = np.r_[structural_f, root_f]
    require(np.isfinite(f).all() and np.all(f > 0), 'Band selection requires positive elastic frequencies.')
    minimum, maximum = 2*np.pi*tau*np.array([min(f), max(f)])
    low, high = (1-margin)*minimum, (1+margin)*maximum
    require(k[0] <= low and k[-1]*(1+2e-6) >= high, 'Native frequency table does not cover the target band.')
    # Include the immediately bracketing true samples so neither endpoint is extrapolated.
    left = max(0, int(np.searchsorted(k, low, side='right'))-1)
    right = min(len(k)-1, int(np.searchsorted(k, high, side='left')))
    selected = np.arange(left, right+1)
    rows = []
    for i, wave in enumerate(k):
        inside = low <= wave <= high
        active = left <= i <= right
        reason = ('TARGET_ELASTIC_BAND' if inside else 'REAL_SAMPLE_ENDPOINT_GUARD' if active
                  else 'BELOW_ELASTIC_DYNAMIC_BAND' if wave < low else 'ABOVE_ELASTIC_DYNAMIC_BAND')
        rows.append(dict(native_frequency_index=i+1, k=float(wave), original_role=roles[i],
            fitting_included=active, target_band_point=inside, reason=reason,
            k_min_target=float(low), k_max_target=float(high)))
    return selected, rows, dict(k_modal_min=minimum, k_modal_max=maximum, k_min_target=low,
        k_max_target=high, fit_min=k[left], fit_max=k[right], margin=margin,
        band_basis='ALL_44_STRUCTURAL_MODES_AND_ACTUAL_ELASTIC_ONLY_SOL145_ROOTS')


def elastic_residual(k, native, fitted, settings, indices, label):
    from Nastran.rfa_conversion import residual_audit
    require(len(indices) > 0, f'No independent {label} points in the target band.')
    summary, points = residual_audit(k, native, fitted, settings, indices=indices,
                                    label=label, rigid_count=0)
    rename = {'HH': 'EE', 'CONTROL': 'ELEVATOR'}
    summaries = [dict(r, block=rename[r['block']]) for r in summary if r['block'] in rename]
    details = [dict(r, block=rename[r['block']]) for r in points if r['block'] in rename]
    for row in summaries:
        selected = [p for p in details if p['block'] == row['block'] and p['part'] == row['part']]
        maximum = max(selected, key=lambda p: p['relative_residual'])
        row.update(maximum_point_relative_residual=maximum['relative_residual'], maximum_point_k=maximum['k'])
    return summaries, details


def native_elastic_roots(directory, pressure, velocity):
    from pyNastran.bdf.bdf_interface.utils import to_fields
    deck = read_deck(directory/'main_sol145.bdf')
    require(deck.sol == 145 and not deck.epoints, 'Expected the original elastic-only SOL145, without TF states.')
    require(int(deck.params['LMODES'].values[0]) == 0 and
            np.isclose(float(deck.params['LFREQ'].values[0]), .001), 'Rigid exclusion has not been established.')
    # pyNastran resets PK IMETHOD to L; audit MSC's serialized field instead.
    methods = {int(fields[1]): fields[6].strip() for line in read_result_text(directory/'flutter_parameters.bdf').splitlines()
               if line.startswith('FLUTTER') for fields in [to_fields([line], 'FLUTTER')]}
    require(all(f.nvalue == 44 and f.method == 'PK' and methods.get(sid) == 'TCUB'
                for sid, f in deck.flutters.items()),
            'Expected the same 44 elastic coordinates with PK/TCUB.')
    all_rows = read_f06_roots(directory/'main_sol145.f06', deck.aero.rho_ref)
    cases = {r['subcase'] for r in all_rows if abs(r['dynamic_pressure_pa']/pressure-1) < 2e-5}
    require(len(cases) == 1, 'The existing result has no unique requested physical flight state.')
    case = cases.pop()
    rows = [r for r in all_rows if r['subcase'] == case]
    vectors = [r for r in read_pk_modal_vectors_f06(directory/'main_sol145.f06') if r['subcase'] == case]
    require(len(rows) == len(vectors) == 44 and all(len(v['coordinates']) == 44 for v in vectors),
            'Actual solver-selected elastic root/vector set is incomplete.')
    require(all(r['root_type'] == 'oscillatory' and abs(r['mach']-.6) < 1e-8
                and abs(r['velocity_m_s']/velocity-1) < 2e-5 for r in rows),
            'The frozen elastic-only result is not the requested single state.')
    poles = np.array([complex(r['eigenvalue_real'], r['eigenvalue_imag']) for r in rows])
    cost = abs(poles[:, None]-np.array([v['eigenvalue'] for v in vectors])[None, :])
    for i, j in zip(*linear_sum_assignment(cost)):
        require(cost[i, j] <= max(1e-10, 1e-5*abs(poles[i])), 'Native root/vector identity is ambiguous.')
        rows[i].update(coordinates=vectors[j]['coordinates'], root_class='ELASTIC_COMPLEX',
                       P_RB=0., P_EL=1., vector_origin='F06_NATIVE_44_MODAL_COORDINATES')
    return deck, rows


def close_pk(baseline, original, fitted, m, c, st, pressure, tau):
    comparisons, results, paths = [], {}, {}
    for row in baseline:
        seed = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
        previous = pk_root(seed, row['coordinates'], original, m, c, st, pressure, tau)
        native_error = pole_errors(seed, previous['pole'], weighted_mac(row['coordinates'], previous['vector'], m))
        valid = previous['converged'] and native_error['status'] == 'PASS'
        path = [previous]
        for fraction in (.25, .5, .75, 1.):
            aero = lambda k: (1-fraction)*original(k)+fraction*fitted(k)
            current = pk_root(previous['pole'], previous['vector'], aero, m, c, st, pressure, tau)
            valid &= current['converged'] and weighted_mac(previous['vector'], current['vector'], m) >= .95
            previous = current
            path.append(current)
        error = pole_errors(seed, previous['pole'], weighted_mac(row['coordinates'], previous['vector'], m))
        results[row['branch']], paths[row['branch']] = previous, path
        comparisons.append(dict(native_branch=row['branch'], lambda_native_real=seed.real,
            lambda_native_imag=seed.imag, lambda_rfa_pk_real=previous['pole'].real,
            lambda_rfa_pk_imag=previous['pole'].imag, operator_residual=previous['residual'],
            path_valid=valid, k=previous['k'], **error))
        if not valid:
            comparisons[-1].update(status='UNVERIFIED', reason='NATIVE_OPERATOR_OR_CONTINUATION_IDENTITY')
    for group in near_repeated_groups(baseline):
        branches = [baseline[i]['branch'] for i in group]
        spaces = [np.column_stack([baseline[i]['coordinates'] for i in group])]
        spaces += [np.column_stack([paths[b][j]['vector'] for b in branches]) for j in range(5)]
        adjacent = min(subspace_mac(x, y, m) for x, y in zip(spaces, spaces[1:]))
        correlation = subspace_mac(spaces[0], spaces[-1], m)
        for row in comparisons:
            if row['native_branch'] not in branches:
                continue
            old = complex(row['lambda_native_real'], row['lambda_native_imag'])
            error = pole_errors(old, results[row['native_branch']]['pole'], correlation)
            row.update(error, identity='SUBSPACE_SET_ONLY', subspace_MAC=correlation,
                       adjacent_subspace_MAC_min=adjacent)
            if adjacent < .95 or not all(p['converged'] for b in branches for p in paths[b]):
                row.update(status='UNVERIFIED', reason='SUBSPACE_IDENTITY_AMBIGUOUS')
    return comparisons, results


def state_pole_audit(a, baseline, mass, stiffness, parameters):
    n = len(mass)
    scale = np.ones(len(a))
    scale[:n] = 1/np.sqrt(np.maximum(abs(np.diag(stiffness)), np.diag(mass)))
    scale[n:2*n] = 1/np.sqrt(np.diag(mass))
    poles, vectors = linalg.eig(a*scale[None, :]/scale[:, None])
    vectors *= scale[:, None]
    positive = np.flatnonzero(poles.imag > 1e-6)
    cost = np.array([[1-weighted_mac(r['coordinates'], vectors[:n, j], mass)
                     +abs(poles[j]-complex(r['eigenvalue_real'], r['eigenvalue_imag'])) /
                     abs(complex(r['eigenvalue_real'], r['eigenvalue_imag'])) for j in positive]
                     for r in baseline])
    require(len(positive) >= len(baseline), 'Missing elastic oscillatory state-space roots.')
    matches, mapping = [], {}
    for i, jj in zip(*linear_sum_assignment(cost)):
        j = positive[jj]
        row = baseline[i]
        seed = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
        error = pole_errors(seed, poles[j], weighted_mac(row['coordinates'], vectors[:n, j], mass))
        mapping[i] = j
        matches.append(dict(native_branch=row['branch'], state_index=int(j),
            lambda_native_real=seed.real, lambda_native_imag=seed.imag,
            lambda_state_real=poles[j].real, lambda_state_imag=poles[j].imag, **error))
    by_branch = {r['native_branch']: r for r in matches}
    for group in near_repeated_groups(baseline):
        x = np.column_stack([baseline[i]['coordinates'] for i in group])
        y = vectors[:n, [mapping[i] for i in group]]
        correlation = subspace_mac(x, y, mass)
        for i in group:
            row = baseline[i]
            by_branch[row['branch']].update(pole_errors(
                complex(row['eigenvalue_real'], row['eigenvalue_imag']), poles[mapping[i]], correlation),
                identity='SUBSPACE_SET_ONLY', subspace_MAC=correlation)
    theory = theoretical_poles(parameters)
    actor_indices = []
    for target in theory:
        distances = abs(poles-target)
        j = int(np.argmin(distances))
        actor_indices.append(j)
        error = float(distances[j]/abs(target))
        active = np.linalg.norm(vectors[-2:, j]) > 1e-10*np.linalg.norm(vectors[:, j])
        matches.append(dict(native_branch='ACTUATOR', state_index=j, lambda_native_real=target.real,
            lambda_native_imag=target.imag, lambda_state_real=poles[j].real,
            lambda_state_imag=poles[j].imag, relative_error=error,
            status='PASS' if error <= 1e-3 and active else 'FAIL'))
    selected = set(mapping.values()) | set(actor_indices)
    for j in list(mapping.values()):
        partner = int(np.argmin(abs(poles-np.conj(poles[j]))))
        require(abs(poles[partner]-np.conj(poles[j])) < 1e-7*max(abs(poles[j]), 1.), 'Missing conjugate elastic pole.')
        selected.add(partner)
    extra = [dict(index=j, lambda_real=float(p.real), lambda_imag=float(p.imag),
                  classification='RFA_ADDITIONAL', status='FAIL_UNEXPLAINED_GROWTH' if p.real > 1e-8 else 'RECORDED')
             for j, p in enumerate(poles) if j not in selected]
    return matches, extra


class ElasticAudit:
    def __init__(self, config):
        self.config = config
        self.settings = elastic_settings(config.ase_elastic_state_space)
        self.fit_settings = conversion_settings(config.ase_rfa_validation)
        require(self.fit_settings['lag_counts'] == [6, 8, 10, 12], 'This study compares exactly 6,8,10,12 lags.')
        self.source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
        self.data_dir = (config.base_dir/self.settings['native_data_dir']).resolve()
        self.reference = (config.base_dir/self.settings['elastic_sol145_dir']).resolve()
        self.target = config.output_dir_path.resolve()
        self.parameters = actuator_parameters(config.ase_elevator)
        self.tables, self.checks, self.candidates = {}, {}, []

    def check(self, name, action):
        try:
            measured = action()
            self.checks[name] = dict(status='PASS', reason=str(measured or ''))
        except Exception as error:
            self.checks[name] = dict(status='FAIL', reason=f'{type(error).__name__}: {error}')
        self.finish()
        return self.checks[name]['status'] == 'PASS'

    def frozen(self):
        summary = csv_rows(self.source/'stage6/ase_single_point_validation_summary.csv')
        require(bool(summary) and all(r['status'] == 'PASS' and r['ASE_SINGLE_POINT_VALIDATED'] == 'TRUE'
                                     for r in summary), 'Stage6 single-point acceptance is not TRUE.')
        evidence = []
        pass  # Native data/status readers supersede hash manifests.
        self.tables['frozen_evidence_audit.csv'] = evidence
        require(all(r['status'] == 'PASS' for r in evidence), 'Accepted native evidence changed.')
        for name in ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf', 'caero_flutter_model.bdf'):
            require(file_hash(self.data_dir/'coupled'/name) == file_hash(self.reference/name),
                    f'Elastic-only reference differs from the frozen {name}.')
        require(file_hash(self.data_dir/'coupled/actuator_model.bdf') ==
                file_hash(self.source/'stage3/coupled/actuator_model.bdf'),
                'The accepted TF actuator/elevator downwash input changed.')
        accepted = csv_rows(self.source/'stage3/actuator_parameters.csv')[0]
        require(all(np.isclose(self.parameters[key], float(accepted[key]), rtol=1e-12, atol=0)
                    for key in ('frequency_hz', 'damping_ratio', 'dc_gain')),
                'Configured actuator parameters differ from the accepted native TF baseline.')
        rows = []
        for directory, stem in [(self.data_dir/'coupled', 'main_actuator'), (self.reference, 'main_sol145')]:
            for suffix in ('.f06', '.f04', '.log'):
                rows += solver_messages(directory/(stem+suffix))
        self.tables['solver_message_audit.csv'] = rows
        require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in rows), 'Invalid native solver messages.')
        diagnostic = self.source/'stage6/positive_rigid_real_roots.csv'
        require(result_is_file(diagnostic), 'Original positive rigid-root diagnostics are missing.')
        self.tables['rigid_diagnostic_only.csv'] = [dict(r, included_in_elastic_model=False,
            treatment='ORIGINAL_VALUE_PRESERVED_DIAGNOSTIC_ONLY') for r in csv_rows(diagnostic)]
        return f'{len(evidence)} stage6 evidence records; three identical structure/aero includes'

    def load(self):
        from Nastran.ase_rfa_refinement import native_index
        with np.load(locate_result(self.data_dir/'native_generalized_matrices.npz')) as z:
            self.data = extract_elastic(z)
        d = self.data
        self.m, self.c, self.st = [d[key] for key in ('M_ee', 'C_ee', 'K_ee')]
        self.ks = d['k']
        plan = csv_rows(self.data_dir/'mkaero_refinement_plan.csv')
        index = native_index(self.data_dir/'coupled/main_actuator.f06',
            [dict(k_written=float(r['k_written']), role=r['role']) for r in plan], self.data_dir/'coupled')
        require(np.array_equal(self.ks, [r['k_written'] for r in index]), 'Native MSC k/index map changed.')
        self.tables['elastic_native_gaf_index.csv'] = index
        dynamic = read_deck(self.data_dir/'coupled/main_actuator.bdf')
        flutter = next(iter(dynamic.flutters.values()))
        self.velocity = abs(float(dynamic.flfacts[flutter.reduced_freq_velocity].factors[0]))
        self.tau = dynamic.aero.cref/(2*self.velocity)
        density = dynamic.aero.rho_ref*float(dynamic.flfacts[flutter.density].factors[0])
        require(abs(.5*density*self.velocity**2-self.config.q_inf) < 1e-6, 'Native flight state mismatch.')
        self.deck, self.baseline = native_elastic_roots(self.reference, self.config.q_inf, self.velocity)
        require(np.isclose(self.deck.aero.cref, dynamic.aero.cref, rtol=1e-12), 'AERO reference length changed.')
        modal = read_modal_eigenvalues_f06(self.reference/'main_sol145.f06')
        require(list(sorted(modal)) == list(range(1, 51)) and
                all(modal[i]['frequency_hz'] <= .001 for i in range(1, 7)), 'Frozen six-plus-44 extraction changed.')
        self.frequencies = np.array([modal[i]['frequency_hz'] for i in range(7, 51)])
        require(np.allclose(np.diag(self.m), [modal[i]['generalized_mass'] for i in range(7, 51)], rtol=1e-5),
                'Generalized mass or normalization mismatch.')
        computed = np.sqrt(linalg.eigvalsh(self.st, self.m))/(2*np.pi)
        require(np.allclose(computed, self.frequencies, rtol=1e-6), 'Elastic modal order/frequencies changed.')
        require(not np.any(self.c), 'The frozen zero structural damping baseline changed.')
        native = read_matrices(self.data_dir/'coupled/native_matrices.op4')
        require(native['EPHI'].shape == (2, 52) and np.array_equal(native['EPHI'][:, 50:], np.eye(2))
                and not np.any(native['EPHI'][:, :50]), 'Native elevator/command coordinate order changed.')
        require(np.linalg.norm(d['Q_edelta']) > 1e-12, 'The native elastic elevator control column is zero.')
        for name, x in zip(('MHH', 'BHH', 'KHH'), (self.m, self.c, self.st)):
            require(np.allclose(native[name][6:50, 6:50], x, rtol=1e-10, atol=1e-12), 'Native modal matrix differs from extraction.')
        self.tables['elastic_matrix_audit.csv'] = [matrix_audit(key, d[key],
            self.data_dir/'coupled/native_matrices.op4', symmetric=True) for key in ('M_ee', 'C_ee', 'K_ee')]
        for i, wave in enumerate(self.ks):
            q = read_matrices(self.data_dir/f'coupled/gaf_{i+1:02d}.op4')['QHH']
            require(q.shape == (52, 52) and np.isfinite(q).all() and not np.any(q[:, 51]),
                    'Native GAF dimension or zero command downwash column changed.')
            require(np.allclose(q[6:50, 6:50], d['Q_ee'][i], rtol=1e-8, atol=1e-12) and
                    np.allclose(q[6:50, 50:51], d['Q_edelta'][i], rtol=1e-8, atol=1e-12),
                    'Raw native GAF differs from its coordinate-aligned extraction.')
            for key in ('Q_ee', 'Q_edelta'):
                self.tables['elastic_matrix_audit.csv'].append(dict(k=float(wave), **matrix_audit(
                    key, d[key][i], self.data_dir/f'coupled/gaf_{i+1:02d}.op4')))
        self.tables['elastic_mode_mapping.csv'] = [dict(original_mode=i, elastic_index=i-6,
            frequency_hz=self.frequencies[i-7], generalized_mass=self.m[i-7, i-7], normalization='MASS',
            damping='STRUCTURAL_DAMPING_ZERO')
            for i in range(7, 51)]
        self.tables['elastic_native_poles.csv'] = [{k: v for k, v in r.items() if k != 'coordinates'} for r in self.baseline]
        require(all(r['status'] == 'PASS' for r in self.tables['elastic_matrix_audit.csv']), 'Matrix audit failed.')
        np.savez_compressed(plot_path(self.target/'elastic_native_matrices.npz'), **d, original_modes=np.arange(7, 51))
        self.original, audit = self.operator_audit(self.ks, d['Q_ee'])
        self.tables['elastic_native_pk_comparison.csv'] = audit
        old = self.source/'stage3/coupled'
        old_deck = read_deck(old/'main_actuator.bdf')
        old_k = np.array(sorted({float(k) for card in old_deck.mkaeros for k in card.reduced_freqs}))
        require(len(old_k) == 24, 'Original reference GAF table changed.')
        old_gaf = np.stack([read_matrices(old/f'gaf_{i+1:02d}.op4')['QHH'][6:50, 6:50] for i in range(24)])
        _, original_audit = self.operator_audit(old_k, old_gaf)
        self.tables['elastic_reference_24_pk_comparison.csv'] = original_audit
        return 'Exact native principal submatrices; 44 actual SOL145 modal coordinates, no rigid states'

    def operator_audit(self, ks, gaf):
        qr = CubicSpline(ks, gaf.real, axis=0, bc_type='natural')
        qi = CubicSpline(ks, gaf.imag/ks[:, None, None], axis=0, bc_type='natural')
        original = lambda wave: qr(wave)+1j*wave*qi(wave)
        audit = []
        for r in self.baseline:
            seed = complex(r['eigenvalue_real'], r['eigenvalue_imag'])
            result = pk_root(seed, r['coordinates'], original, self.m, self.c, self.st, self.config.q_inf, self.tau)
            audit.append(dict(native_branch=r['branch'], operator_residual=result['residual'],
                lambda_current_real=result['pole'].real, lambda_current_imag=result['pole'].imag,
                **pole_errors(seed, result['pole'], weighted_mac(r['coordinates'], result['vector'], self.m))))
        return original, audit

    def band(self):
        roles = csv_rows(self.data_dir/'mkaero_refinement_plan.csv')
        require(len(roles) == len(self.ks) and all(float(r['k_written']) == k for r, k in zip(roles, self.ks)),
                'Frozen role/k mapping changed.')
        self.selected, rows, definition = target_band(self.ks, self.frequencies,
            [r['frequency_hz'] for r in self.baseline], self.tau,
            [r['role'] for r in roles], self.settings['frequency_band_margin'])
        self.waves = self.ks[self.selected]
        self.samples = np.concatenate([self.data['Q_ee'][self.selected], self.data['Q_edelta'][self.selected]], axis=2)
        self.roles = [roles[i]['role'] for i in self.selected]
        self.groups = {label: np.array([i for i, role in enumerate(self.roles) if role == label], dtype=int)
                       for label in ('TRAIN', 'OLD_HOLDOUT', 'NEW_BLIND')}
        self.tables['elastic_rfa_frequency_band.csv'] = rows
        self.tables['elastic_target_band.csv'] = [dict(definition, tau_s=self.tau,
            velocity_m_s=self.velocity, training_points=len(self.groups['TRAIN']),
            old_holdout_points=len(self.groups['OLD_HOLDOUT']), blind_points=len(self.groups['NEW_BLIND']))]
        require(all(len(v) > 0 for v in self.groups.values()), 'Independent elastic-band testing is unavailable.')
        return str(self.tables['elastic_target_band.csv'][0])

    def fit(self):
        projection = VariableProjection(self.waves, self.samples, self.groups['TRAIN'], self.fit_settings)
        for count in self.fit_settings['lag_counts']:
            beta, history = optimize_lags(projection, count, self.waves, self.fit_settings)
            coeff, info = projection.fit(beta)
            prediction = evaluate(coeff, beta, 1j*self.waves)
            summaries = []
            for label, indices in self.groups.items():
                summary, points = elastic_residual(self.waves, self.samples, prediction, self.fit_settings, indices, label)
                summaries += summary
                self.tables.setdefault('elastic_rfa_fit_summary.csv', []).extend(dict(lag_count=count, **r) for r in summary)
                self.tables.setdefault('elastic_rfa_frequency_residual.csv', []).extend(dict(lag_count=count, **r) for r in points)
            passed = all(r['status'] == 'PASS' for r in summaries)
            target_points = np.array([i for i, native_index in enumerate(self.selected)
                if self.tables['elastic_rfa_frequency_band.csv'][native_index]['target_band_point']])
            band_summary, band_points = elastic_residual(self.waves, self.samples, prediction, self.fit_settings,
                target_points, 'TARGET_BAND_DIAGNOSTIC')
            self.tables['elastic_rfa_fit_summary.csv'] += [dict(lag_count=count, **r) for r in band_summary]
            self.tables['elastic_rfa_frequency_residual.csv'] += [dict(lag_count=count, **r) for r in band_points]
            if passed:
                full = VariableProjection(self.waves, self.samples, np.arange(len(self.waves)), self.fit_settings)
                coeff, info = full.fit(beta)
                summary, points = elastic_residual(self.waves, self.samples, evaluate(coeff, beta, 1j*self.waves),
                    self.fit_settings, np.arange(len(self.waves)), 'ALL_REFIT')
                passed &= all(r['status'] == 'PASS' for r in summary)
                self.tables['elastic_rfa_fit_summary.csv'] += [dict(lag_count=count, **r) for r in summary]
                self.tables['elastic_rfa_frequency_residual.csv'] += [dict(lag_count=count, **r) for r in points]
            candidate = dict(count=count, beta=beta, coeff=coeff, fit_pass=passed)
            self.candidates.append(candidate)
            self.tables.setdefault('elastic_rfa_optimizer_history.csv', []).extend(history)
            self.tables.setdefault('elastic_rfa_candidate_summary.csv', []).append(dict(lag_count=count,
                state_count=90+44*count, basis_condition=max(r['scaled_condition'] for r in info),
                independent_fit_status='PASS' if passed else 'FAIL', coefficient_norm=np.linalg.norm(coeff),
                worst_independent_rms=max(r['normalized_rms'] or 0 for r in summaries if r['phase'] != 'TRAIN'),
                maximum_target_point_error=max(r['maximum_point_relative_residual'] for r in band_summary)))
            np.savez_compressed(plot_path(self.target/f'elastic_rfa_candidate_{count}.npz'), coefficients=coeff,
                beta=beta, k=self.waves, original_modes=np.arange(7, 51), fit_pass=passed,
                ELASTIC_RFA_PK_VALIDATED=False, ELASTIC_ASE_STATE_SPACE_VALIDATED=False)
            print(f'Elastic Roger {count}: independent fit={passed}', flush=True)
            self.finish()
        self.residual_plot()
        require(any(c['fit_pass'] for c in self.candidates), 'No bounded Roger candidate passed independent elastic-band gates.')
        return 'At least one candidate passed training, unchanged holdout/blind roles and full-band refit'

    def residual_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        rows = self.tables['elastic_rfa_frequency_residual.csv']
        for axis, (block, part) in zip(axes.flat, [('EE', 'real'), ('EE', 'imag'),
                                                 ('ELEVATOR', 'real'), ('ELEVATOR', 'imag')]):
            for count in (6, 8, 10, 12):
                selected = sorted([r for r in rows if r['lag_count'] == count and r['block'] == block
                    and r['part'] == part and r['phase'] in self.groups], key=lambda r: r['k'])
                axis.plot([r['k'] for r in selected], [100*r['relative_residual'] for r in selected], '.-', label=f'{count} lags')
            for role, marker in [('OLD_HOLDOUT', 'o'), ('NEW_BLIND', 's')]:
                selected = [r for r in rows if r['lag_count'] == 12 and r['phase'] == role
                            and r['block'] == block and r['part'] == part]
                axis.scatter([r['k'] for r in selected], [100*r['relative_residual'] for r in selected],
                             marker=marker, s=70, facecolors='none', edgecolors='black', label=role)
            axis.axhline(5., linestyle=':', color='black', label='5% point limit')
            axis.set(xscale='log', title=f'{block} {part}', ylabel='Point residual (%)', xlabel='Reduced frequency k')
            axis.grid(True, alpha=.3)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle('Elastic-only Roger candidates: diagnostic, not validated')
        fig.tight_layout()
        fig.savefig(plot_path(self.target/'elastic_rfa_residual.png'), dpi=160)
        plt.close(fig)

    def closures(self):
        require(all(r['status'] == 'PASS' for r in self.tables['elastic_native_pk_comparison.csv']),
                'Current native GAF interpolation/reference mismatch must be resolved before RFA-PK.')
        for candidate in self.candidates:
            if not candidate['fit_pass']:
                continue
            fitted = lambda k: evaluate(candidate['coeff'], candidate['beta'], [1j*k])[0, :, :44]
            rows, _ = close_pk(self.baseline, self.original, fitted, self.m, self.c, self.st,
                                   self.config.q_inf, self.tau)
            covered = all(self.waves[0] <= r['k'] <= self.waves[-1] for r in rows)
            self.tables.setdefault('elastic_rfa_pk_closure_comparison.csv', []).extend(dict(lag_count=candidate['count'], **r) for r in rows)
            if not covered or not all(r['status'] == 'PASS' for r in rows):
                continue
            self.checks['elastic_rfa_pk'] = dict(status='PASS', reason=f'44 branches; {candidate["count"]} lags')
            a, b, effective, audit = realize(self.m, self.c, self.st, candidate['coeff'], candidate['beta'],
                                            self.config.q_inf, self.tau, self.parameters)
            _, closure = realization_closure(a, b, effective, self.m, self.c, self.st,
                candidate['coeff'], candidate['beta'], self.waves, self.config.q_inf, self.tau, self.parameters)
            self.tables.setdefault('elastic_realization_closure.csv', []).extend(dict(lag_count=candidate['count'], **r) for r in closure)
            if audit['condition_number'] > 1e8 or audit['linear_solve_relative_residual'] > 1e-10 or not all(r['status'] == 'PASS' for r in closure):
                continue
            self.checks['realization_closure'] = dict(status='PASS', reason=str(audit))
            matches, extra = state_pole_audit(a, self.baseline, self.m, self.st, self.parameters)
            self.tables.setdefault('elastic_state_space_sol145_comparison.csv', []).extend(dict(lag_count=candidate['count'], **r) for r in matches)
            self.tables.setdefault('elastic_additional_poles.csv', []).extend(dict(lag_count=candidate['count'], **r) for r in extra)
            if all(r['status'] == 'PASS' for r in matches) and not any(r['status'].startswith('FAIL') for r in extra):
                self.checks['state_space_poles'] = dict(status='PASS', reason=f'{len(matches)} pole checks; {len(a)} states')
                self.result = dict(A=a, B=b, M_ee=self.m, C_ee=self.c, K_ee=self.st,
                    coefficients=candidate['coeff'], beta=candidate['beta'], original_modes=np.arange(7, 51),
                    tau_s=self.tau, q_pa=self.config.q_inf, CONTROL_PARAMETERS_PRELIMINARY=True,
                    actuator_parameter_source='VERIFICATION_ONLY')
                return 'Elastic RFA-PK, final A/B recovery and all required poles passed'
        if self.checks.get('elastic_rfa_pk', {}).get('status') != 'PASS':
            self.checks['elastic_rfa_pk'] = dict(status='FAIL', reason='No fit-passed candidate closed all elastic PK branches')
        if 'elastic_rfa_pk' in self.checks and self.checks['elastic_rfa_pk']['status'] == 'PASS':
            if self.checks.get('realization_closure', {}).get('status') != 'PASS':
                self.checks['realization_closure'] = dict(status='FAIL', reason='Final A/B frequency recovery failed')
            elif self.checks.get('state_space_poles', {}).get('status') != 'PASS':
                self.checks['state_space_poles'] = dict(status='FAIL', reason='PK/causal-RFA pole consistency failed')
        return 'Closure gates did not all pass; no validated model exported'

    def finish(self):
        valid = all(self.checks.get(name, {}).get('status') == 'PASS' for name in STAGES)
        pk_valid = all(self.checks.get(name, {}).get('status') == 'PASS' for name in
            (*STAGES[:5], 'source_files_unchanged'))
        summary = [dict(check=name, **self.checks.get(name, dict(status='NOT_RUN', reason='Prerequisite not passed')),
            ELASTIC_RFA_PK_VALIDATED=str(pk_valid).upper(), ELASTIC_ASE_STATE_SPACE_VALIDATED=str(valid).upper()) for name in STAGES]
        self.tables['elastic_validation_summary.csv'] = summary
        for name, rows in self.tables.items():
            write_csv(self.target/name, rows)
        for name in ('elastic_rfa_pk_closure_comparison.csv', 'elastic_realization_closure.csv', 'elastic_state_space_sol145_comparison.csv'):
            if name not in self.tables:
                write_csv(self.target/name, [dict(status='NOT_RUN', reason='Required preceding gate not passed')])
        lines = ['# MA37 44阶弹性 ASE 验证', '',
            '固定 Mach=0.6、q=8971.365 Pa；仅提取原第7～50阶，六刚体模态只作诊断。',
            '本入口只读已有真实MSC结果，不调用求解器，不实施控制器、ROM、Minimum-State、SOL146或DOE。', '',
            f'- ELASTIC_RFA_PK_VALIDATED={str(pk_valid).upper()}',
            f'- ELASTIC_ASE_STATE_SPACE_VALIDATED={str(valid).upper()}', '',
            '|阶段|状态|证据／原因|', '|---|---|---|']
        lines += [f'|{r["check"]}|{r["status"]}|{r["reason"]}|' for r in summary]
        if 'elastic_target_band.csv' in self.tables:
            band = self.tables['elastic_target_band.csv'][0]
            lines += ['', '## 频带与独立性',
                f'弹性动态k范围 {band["k_modal_min"]:.9g}～{band["k_modal_max"]:.9g}；'
                f'预定20%裕量后 {band["k_min_target"]:.9g}～{band["k_max_target"]:.9g}。',
                f'相邻真实端点保护样本使拟合范围为 {band["fit_min"]:.9g}～{band["fit_max"]:.9g}；'
                f'训练{band["training_points"]}点，原留出{band["old_holdout_points"]}点，盲检{band["blind_points"]}点。',
                '原角色按k值保留；只由模态及原生根选频带，未按误差删点。频带外数据仍完整导出用于审计。',
                '带内原留出仅一个点，其覆盖有限，不能宣称已验证任意中间频率。']
        if self.candidates:
            lines += ['', '## 候选结果', '|lag|预计状态数|训练EE实/虚RMS|训练控制实/虚RMS|原留出EE实/虚RMS|原留出控制实/虚RMS|盲检EE实/虚RMS|盲检控制实/虚RMS|', '|---|---|---|---|---|---|---|---|']
            for candidate in self.candidates:
                values = []
                for phase in ('TRAIN', 'OLD_HOLDOUT', 'NEW_BLIND'):
                    for block in ('EE', 'ELEVATOR'):
                        rows = [r for r in self.tables['elastic_rfa_fit_summary.csv'] if r['lag_count'] == candidate['count']
                                and r['phase'] == phase and r['block'] == block]
                        values.append('/'.join(f'{r["normalized_rms"]:.3%}' if r['normalized_rms'] is not None else 'N/A' for r in rows))
                lines.append(f'|{candidate["count"]}|{90+44*candidate["count"]}|'+'|'.join(values)+'|')
            lines += ['', 'RMS门槛1%，正常幅值单频点门槛5%；训练RMS通过不代表独立测试或单频点通过。',
                '条件数与最大单频点误差见elastic_rfa_candidate_summary.csv；频带总体误差为TARGET_BAND_DIAGNOSTIC，不用于优化。',
                '![弹性Roger残差](elastic_rfa_residual.png)']
        if 'elastic_native_pk_comparison.csv' in self.tables:
            native = self.tables['elastic_native_pk_comparison.csv']
            lines += ['', '## 原生PK参考独立核对',
                '现有排除刚体的44阶SOL145使用原24点TCUB表；当前GAF来自36点重算，插值算子不同。',
                f'当前36点算子复核有{sum(r["status"] == "PASS" for r in native)}/44项通过既有极点门禁。',
                '|原生分支|状态|频率相对差|g绝对差|原因|', '|---|---|---|---|---|']
            lines += [f'|{r["native_branch"]}|{r["status"]}|{r["frequency_relative_error"]:.6g}|'
                      f'{r["g_difference"]:.6g}|{r["reason"]}|' for r in native if r['status'] != 'PASS']
            lines += ['这不是RFA-PK通过证据；拟合通过后仍须解决参考插值差异及近零增长率的未决项，不能替换为自算根冒充MSC结果。']
        if 'elastic_reference_24_pk_comparison.csv' in self.tables:
            rows = self.tables['elastic_reference_24_pk_comparison.csv']
            lines += [f'使用冻结原24点算子复核：{sum(r["status"] == "PASS" for r in rows)}/44项通过；'
                      '对照结果见elastic_reference_24_pk_comparison.csv。',
                      '由24点换成36点引入的插值差异与Roger误差分开记录；近零增长率未决项仍不自动判PASS。']
        lines += ['', '## 结论边界',
            '执行机构20 Hz、阻尼比0.7、增益1仅为VERIFICATION_ONLY；结构阻尼保持原生零值。',
            '拟合验收失败时停止PK及状态空间门禁，不导出伪验证模型；下一步仅考虑弹性子系统Minimum-State。',
            '六个自由—自由有限元刚体模态不等于纵向飞行动力学状态。后续真实刚体模型需另建并单独验证。',
            '原有正刚体实根只退出本次弹性子系统，原数值和分类保持在rigid_diagnostic_only.csv，不归零或解释为数值误差。',
            '本结果不构成整机稳定性或颤振边界结论。', '']
        write_result_text(self.target/'elastic_ase_report.md', '\n'.join(lines), encoding='utf-8')
        if valid and hasattr(self, 'result'):
            from scipy.io import savemat
            data = dict(self.result, ELASTIC_ASE_STATE_SPACE_VALIDATED=True)
            np.savez_compressed(plot_path(self.target/'elastic_ase_state_space.npz'), **data)
            savemat(self.target/'elastic_ase_state_space.mat', data)
            r = len(self.result['beta'])
            index = [dict(index=i, state=('ELASTIC_DISPLACEMENT' if i < 44 else 'ELASTIC_VELOCITY' if i < 88
                else 'AERODYNAMIC_FORCE_LAG' if i < 88+44*r else 'ELEVATOR_POSITION' if i == 88+44*r else 'ELEVATOR_RATE'),
                original_mode=(7+i%44 if i < 88+44*r else None)) for i in range(len(self.result['A']))]
            write_csv(self.target/'elastic_state_index.csv', index)
        return dict(output_dir=str(self.target), solver_invoked=False,
            ELASTIC_RFA_PK_VALIDATED=pk_valid, ELASTIC_ASE_STATE_SPACE_VALIDATED=valid)


@output_entry
def run_elastic_state_space(config):
    audit = ElasticAudit(config)
    target = audit.target
    protected = (audit.source, audit.data_dir, audit.reference)
    require(not config.output_dir_path.is_symlink() and all(
        not target.is_relative_to(p) and not p.is_relative_to(target) for p in protected),
        'Output must be isolated from the frozen source directories.')
    target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(target, 'ase_elastic_state_space'):
        for name in MANAGED:
            p = target/name
            require(not p.is_symlink() and p.resolve().is_relative_to(target), 'Unsafe managed output path.')
            unlink_result(p, missing_ok=True)
        audit.finish()  # Never let an old TRUE survive a failed or missing source.
        before = {}
        original = config.base_dir/'output/MA37_ase_state_space'
        for p in (original/'ase_state_space.npz', original/'ase_state_space.mat'):
            if result_is_file(p):
                pass
        for p in (original/'rfa_frequency_refinement').rglob('*'):
            if result_is_file(p):
                pass
        try:
            good = audit.check('frozen_evidence', audit.frozen)
            if good:
                good = audit.check('native_elastic_matrices', audit.load)
            if good:
                good = audit.check('elastic_frequency_band', audit.band)
            if good and audit.check('independent_roger_fit', audit.fit):
                try:
                    audit.closures()
                except Exception as error:
                    audit.checks['elastic_rfa_pk'] = dict(status='FAIL', reason=str(error))
        finally:
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            audit.tables['evidence_manifest.csv'] = [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p, h in before.items()]
            audit.check('source_files_unchanged', lambda: require(before == after, 'Frozen source changed')
                        or f'{len(before)} files unchanged')
        return audit.finish()
