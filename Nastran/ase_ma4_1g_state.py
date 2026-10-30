"""Read-only Ma4 50-mode Roger realization about an accepted trim offset."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment

from config import ProjectConfig
from Nastran import ase_single_point_interface as audit
from Nastran.ase_state_space import compare_poles, system_eigensystem
from Nastran.current_flutter import remaining_real_roots
from Nastran.flutter_search import read_f06_roots, read_pk_modal_vectors_f06, root_classification
from Nastran.flutter_speed import read_native_basis
from Nastran.rfa_conversion import conversion_settings, optimize_lags, realization_closure, residual_audit
from Nastran.roger_rfa import (evaluate, fit_roger, frequency_weights, low_frequency_constraints,
    realize, settings_from_dict)
from Nastran.structure_native import _read_model


def require(value, message):
    if not value:
        raise ValueError(message)


def write_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def frequency_band(k, modes, native_roots, tau):
    k = np.asarray(k, dtype=float)
    actual = [abs(float(r['eigenvalue_imag']))*tau for r in native_roots if r['root_type'] == 'oscillatory']
    structural = [2*math.pi*abs(float(modes[i]['frequency_hz']))*tau for i in range(7, 51)]
    require(actual and structural and np.isfinite(k).all() and np.all(k > 0)
        and np.all(np.diff(k) > 0), '频率样本或原生模态不完整。')
    high = 1.2*max(max(actual), max(structural))
    require(high <= k[-1], '91点原生气动矩阵未覆盖20%频带裕度。')
    end = int(np.searchsorted(k, high, side='left'))
    require(end >= 12, '频带内原生气动频点不足。')
    return np.arange(end+1), high


def frequency_split(count):
    require(count >= 15, '独立频率训练／验证／盲检点不足。')
    training, holdout, blind = [], [], []
    for index in range(count):
        if index < 3 or index == count-1:
            training.append(index)
        elif index % 10 == 2:
            holdout.append(index)
        elif index % 10 == 7:
            blind.append(index)
        else:
            training.append(index)
    require(holdout and blind, '缺少独立留出或盲检频率点。')
    return np.array(training), np.array(holdout), np.array(blind)


def outputs(a, b, gyro, displacement, n=50):
    require(a.ndim == 2 and a.shape[0] == a.shape[1] and b.shape == (len(a), 1)
        and np.shape(gyro) == np.shape(displacement) == (n,), '状态空间或IMU映射维度不一致。')
    c, d = np.zeros((4, len(a))), np.zeros((4, 1))
    c[0, n:2*n] = gyro
    c[1, :] = displacement@a[n:2*n, :]
    d[1, :] = displacement@b[n:2*n, :]
    c[2, -2], c[3, -1] = 1., 1.
    return c, d


def load_roots(paths, reference_from_aero, mass):
    path = paths['case']/'main_sol145.f06'
    rows = [r for r in read_f06_roots(path, .01801) if r['subcase'] == 1]
    vectors = [r for r in read_pk_modal_vectors_f06(path) if r['subcase'] == 1]
    require(len(rows) == len(vectors) == 50, '30 km原生根或复模态坐标不是50条。')
    costs = np.array([[abs(complex(r['eigenvalue_real'], abs(r['eigenvalue_imag']))-v['eigenvalue'])
        for v in vectors] for r in rows])
    irows, jrows = linear_sum_assignment(costs)
    for i, j in zip(irows, jrows):
        row = rows[i]
        pole = complex(row['eigenvalue_real'], abs(row['eigenvalue_imag']))
        require(costs[i, j] <= max(.001, .001*abs(pole)), '原生根与广义坐标不匹配。')
        coordinate = np.linalg.solve(reference_from_aero, vectors[j]['coordinates'])
        require(coordinate.shape == (50,) and np.isfinite(coordinate).all(), '原生模态坐标缺失或非有限。')
        weighted = np.sqrt(np.diag(mass))*coordinate
        require(np.linalg.norm(weighted) > 0, '原生模态坐标为零。')
        matching = weighted/np.linalg.norm(weighted)
        rb = float(np.sum(abs(matching[:6])**2))
        row.update(coordinates=coordinate, matching_vector=matching, P_RB=rb, P_EL=1-rb,
            root_class=root_classification(1-rb, row['root_type'] == 'oscillatory'),
            vector_origin='NATIVE_F06_CONVERTED_TO_AERODYNAMIC_BASIS')
        row['summary_origin'] = 'FLUTTER_SUMMARY'
    points = {1: dict(mach=4., velocity_m_s=1207.2228, density_kg_m3=.01801)}
    for index, item in enumerate(remaining_real_roots(path, points, .01801), 1):
        rows.append(dict(subcase=1, branch=f'LESS_{index}', root_type='real',
            root_class='UNCLASSIFIED_REAL', eigenvalue_real=item['sigma'], eigenvalue_imag=0.,
            frequency_hz=0., nastran_damping_g=None, summary_origin='LESS_CRITICAL_REAL_ROOTS',
            vector_origin='NOT_REPORTED', raw_sigma=item['raw_sigma']))
    require(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in rows) == 100,
        '30 km原生汇总与附加实根未覆盖100个结构极点。')
    return rows


def pk_table_comparison(paths, ks, qhh, roots, mass, stiffness, pressure, tau):
    parameters = _read_model(paths['case']/'flutter_parameters.bdf')
    original = sorted({float(k) for card in parameters.mkaeros for k in card.reduced_freqs})
    require(len(original) >= 3, '30 km原生MKAERO频率表缺失。')
    indices = []
    for wave in original:
        found = np.flatnonzero(np.isclose(ks, wave, rtol=1e-12, atol=1e-14))
        require(len(found) == 1, f'91点矩阵缺少原生MKAERO点{wave}。')
        indices.append(int(found[0]))
    original_k, original_q = np.asarray(original), qhh[indices]
    def interpolator(k, q):
        return (CubicSpline(k, q.real, axis=0, bc_type='natural'),
                CubicSpline(k, q.imag/k[:, None, None], axis=0, bc_type='natural'))
    old_r, old_i = interpolator(original_k, original_q)
    full_r, full_i = interpolator(ks, qhh)
    old_a0, old_slope = low_frequency_constraints(original_k, original_q)
    all_a0, all_slope = low_frequency_constraints(ks, qhh)
    records = []
    for row in roots:
        if 'coordinates' not in row:
            records.append(dict(branch=row['branch'], root_type=row['root_type'],
                status='NOT_AVAILABLE', reason='NATIVE_VECTOR_NOT_REPORTED'))
            continue
        pole = complex(row['eigenvalue_real'], abs(row['eigenvalue_imag']))
        wave = abs(pole.imag)*tau
        if row['root_type'] == 'real':
            old, extended = old_a0+pole*tau*old_slope, all_a0+pole*tau*all_slope
        else:
            require(original_k[0] <= wave <= original_k[-1] and ks[0] <= wave <= ks[-1],
                '原生振荡根超出气动力频率范围。')
            old, extended = old_r(wave)+pole*tau*old_i(wave), full_r(wave)+pole*tau*full_i(wave)
        vector = row['coordinates']
        denom = (np.linalg.norm(stiffness)+abs(pole)**2*np.linalg.norm(mass)
            +pressure*np.linalg.norm(old))*np.linalg.norm(vector)
        before = float(np.linalg.norm((stiffness+pole*pole*mass-pressure*old)@vector)/max(denom, 1e-30))
        after = float(np.linalg.norm((stiffness+pole*pole*mass-pressure*extended)@vector)/max(denom, 1e-30))
        table_difference = float(np.linalg.norm(extended-old)/max(np.linalg.norm(old), 1e-30))
        records.append(dict(branch=row['branch'], root_type=row['root_type'], k=wave,
            original_operator_relative_residual=before, expanded_operator_relative_residual=after,
            interpolated_operator_relative_difference=table_difference,
            status='PASS' if before <= 1e-6 else 'UNRESOLVED_NATIVE_OPERATOR'))
    return records, dict(original_k_count=len(original_k), expanded_k_count=len(ks),
        missing_vector_count=sum(r['status'] == 'NOT_AVAILABLE' for r in records),
        status='PASS' if all(r['status'] in ('PASS', 'NOT_AVAILABLE') for r in records) else 'UNRESOLVED')


class ConstrainedProjection:
    """Optimize lag positions using training data and the same low-k constraints as fit_roger."""
    def __init__(self, k, samples, indices, settings):
        self.k = np.asarray(k)[indices]
        self.settings = settings
        weights = frequency_weights(k, settings['frequency_weighting'])[indices]
        weights /= weights.sum()
        n = samples.shape[1]
        a0, slope = low_frequency_constraints(k, samples)
        residual = samples[indices]-a0[None]-(1j*self.k)[:, None, None]*slope[None]
        self.blocks = []
        for columns in (slice(0, n), slice(n, n+1)):
            target = samples[indices, :, columns]
            rhs = residual[:, :, columns]
            scales = [np.linalg.norm(np.sqrt(weights)[:, None, None]*getattr(target, part))
                      for part in ('real', 'imag')]
            scale = np.maximum(scales, max(max(scales)*1e-12, np.finfo(float).tiny))
            factors = np.sqrt(weights)[:, None]*np.sqrt(
                [settings['real_weight'], settings['imaginary_weight']])[None, :]/scale
            values = np.vstack([(rhs.real*factors[:, 0, None, None]).reshape(len(self.k), -1),
                                (rhs.imag*factors[:, 1, None, None]).reshape(len(self.k), -1)])
            self.blocks.append(dict(factors=factors, covariance=values@values.T))

    def objective(self, log_beta):
        beta = np.exp(log_beta)
        p = 1j*self.k
        design = np.column_stack([p*p, *[p/(p+b)-p/b for b in beta]])
        value = 0.
        for block in self.blocks:
            factors = block['factors']
            matrix = np.vstack([design.real*factors[:, 0, None], design.imag*factors[:, 1, None]])
            scale = np.maximum(np.linalg.norm(matrix, axis=0), np.finfo(float).tiny)
            u, singular, _ = linalg.svd(matrix/scale, full_matrices=False)
            if singular[-1] <= 0 or singular[0]/singular[-1] > self.settings['basis_condition_limit']:
                return 1e6
            covariance = block['covariance']
            value += max(0., float(np.trace(covariance)-np.trace(u.T@covariance@u)))
        return value


def fit_candidates(k, samples, lag_counts):
    settings = settings_from_dict(dict(lag_count_candidates=lag_counts))
    gates = conversion_settings(dict(lag_counts=lag_counts, optimizer_max_iterations=35,
        optimizer_max_evaluations=300))
    train, holdout, blind = frequency_split(len(k))
    roles = [dict(index=i+1, k=float(wave), role='TRAIN' if i in train else
        'HOLDOUT' if i in holdout else 'BLIND') for i, wave in enumerate(k)]
    summaries, details, candidates = [], [], []
    projection = ConstrainedProjection(k, samples, train, gates)
    nonblind = np.array(sorted([*train, *holdout]))
    nonblind_lookup = {int(original): i for i, original in enumerate(nonblind)}
    for count in lag_counts:
        try:
            beta, history = optimize_lags(projection, count, k, gates)
            coefficients, info = fit_roger(k, samples, beta, settings, training=train)
        except (ValueError, np.linalg.LinAlgError) as exc:
            candidates.append(dict(count=count, beta=np.array([]), coefficients=None,
                info=dict(scaled_condition=None), fit_pass=False, worst_gate_ratio=float('inf'), error=str(exc)))
            print(f'Roger {count}: FIT_ERROR {exc}', flush=True)
            continue
        fitted = evaluate(coefficients, beta, 1j*k)
        all_checks, all_points = [], []
        for name, indices in [('TRAIN', train), ('HOLDOUT', holdout)]:
            local = [nonblind_lookup[int(index)] for index in indices]
            checks, points = residual_audit(k[nonblind], samples[nonblind], fitted[nonblind],
                gates, indices=local, label=name, rigid_count=6)
            for row in points:
                row['frequency_index'] = int(nonblind[int(row['frequency_index'])-1])+1
            all_checks += checks
            all_points += points
        passed = all(row['status'] == 'PASS' for row in all_checks) and info['scaled_condition'] <= 1e8
        score = max(float(row['absolute_residual'])/max(float(row['absolute_limit']), 1e-30)
                    for row in all_points)
        candidates.append(dict(count=count, beta=beta, coefficients=coefficients, info=info,
            selection_pass=passed, fit_pass=passed, worst_gate_ratio=score, optimizer_history=history))
        summaries.extend(dict(lag_count=count, **row) for row in all_checks)
        details.extend(dict(lag_count=count, **row) for row in all_points)
        print(f'Roger {count}: fit={passed}, worst_gate_ratio={score:.6g}', flush=True)
    viable = [c for c in candidates if c['coefficients'] is not None]
    selected = next((c for c in viable if c['selection_pass']), min(viable, key=lambda c: c['worst_gate_ratio']) if viable else None)
    return selected, candidates, roles, summaries, details


def blind_audit(k, samples, selected, lag_counts):
    gates = conversion_settings(dict(lag_counts=lag_counts))
    _, _, blind = frequency_split(len(k))
    checks, points = residual_audit(k, samples,
        evaluate(selected['coefficients'], selected['beta'], 1j*k), gates,
        indices=blind, label='BLIND', rigid_count=6)
    return all(row['status'] == 'PASS' for row in checks), checks, points


def compare_with_near_zero_groups(roots, numerical, mass):
    # The grouping scale organizes the audit; it is not a pole-error tolerance.
    def is_special(row):
        return row['root_type'] == 'real' and (abs(row['eigenvalue_real']) <= 1e-3
                                              or 'matching_vector' not in row)
    special = [r for r in roots if is_special(r)]
    regular = [r for r in roots if not is_special(r)]
    regular_numerical = [r for r in numerical if r['root_type'] == 'oscillatory'
                         or abs(complex(r['eigenvalue_real'], r['eigenvalue_imag'])) > 1e-3]
    comparisons, additional, _ = compare_poles(regular, regular_numerical, mass, 'Ma4_30km')
    used = {row.get('state_space_index') for row in comparisons}
    candidates = [r for r in numerical if r['index'] not in used and r['root_type'] == 'real'
                  and abs(r['eigenvalue_imag']) <= 1e-6
                  and r['root_class'] not in ('ACTUATOR', 'AERODYNAMIC_LAG')]
    def correlation(old, new):
        vector = old.get('matching_vector')
        if vector is not None:
            return float(abs(np.vdot(vector, new['matching_vector']))**2)
        space = old.get('aligned_root_subspace')
        if old.get('reconstruction_verified') and space is not None and space.shape[1] == 1:
            basis = linalg.orth(space)
            return float(np.linalg.norm(basis.conj().T@new['matching_vector'])**2)
        return None
    costs = np.full((len(special), len(candidates)), 1e6)
    for i, old in enumerate(special):
        for j, new in enumerate(candidates):
            x, y = old['eigenvalue_real'], new['eigenvalue_real']
            if (x > 0) != (y > 0) or abs(y-x) > max(1e-8, .05*abs(x)):
                continue
            mac = correlation(old, new)
            mac = mac if mac is not None else 0.
            costs[i, j] = abs(x-y)/max(abs(x), abs(y), 1e-8) + (1-mac)
    matches = ({i: j for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] < 1e6}
               if costs.size else {})
    special_rows = []
    for i, old in enumerate(special):
        row = dict(case='Ma4_30km', native_branch=old['branch'], native_class=old['root_class'],
            lambda_native_real=old['eigenvalue_real'], lambda_native_imag=old['eigenvalue_imag'],
            native_frequency_hz=old['frequency_hz'], native_g=old['nastran_damping_g'],
            native_origin=old.get('summary_origin', 'FLUTTER_SUMMARY'),
            vector_origin=old.get('vector_origin', 'NOT_REPORTED'),
            identity='NEAR_ZERO_REPEATED_SUBSPACE_NO_UNIQUE_PAIR', status='UNVERIFIED',
            reason='NATIVE_VECTOR_NOT_REPORTED_OR_REAL_ROOT_NOT_MATCHED')
        if i in matches:
            new = candidates[matches[i]]
            x, y = old['eigenvalue_real'], new['eigenvalue_real']
            mac = correlation(old, new)
            row.update(state_space_index=new['index'], lambda_ss_real=y,
                lambda_ss_imag=new['eigenvalue_imag'], MAC=mac)
            if (mac is not None and mac >= .95 and (x > 0) == (y > 0)
                    and abs(y-x) <= max(1e-8, .05*abs(x))):
                identity = ('REAL_ROOT_WITH_NATIVE_VECTOR' if old.get('matching_vector') is not None
                            else 'RECONSTRUCTED_LOW_FREQUENCY_SUBSPACE')
                row.update(status='PASS', reason='', identity=identity)
        special_rows.append(row)
    # Repeated real roots are only accepted if the whole independent vector
    # subspace, including multiplicity, is available and matches.
    for i, old in enumerate(special):
        group = [j for j, other in enumerate(special) if other['eigenvalue_real'] == old['eigenvalue_real']]
        if len(group) < 2:
            continue
        if all('matching_vector' in special[j] and j in matches for j in group):
            nv = np.column_stack([special[j]['matching_vector'] for j in group])
            sv = np.column_stack([candidates[matches[j]]['matching_vector'] for j in group])
            nb, sb = linalg.orth(nv), linalg.orth(sv)
            submac = (float(min(linalg.svdvals(nb.conj().T@sb))**2)
                      if nb.shape[1] == sb.shape[1] == len(group) else 0.)
        else:
            submac = 0.
        for j in group:
            special_rows[j]['subspace_MAC'] = submac
            if submac < .95:
                special_rows[j].update(status='UNVERIFIED',
                    reason='REPEATED_ROOT_SUBSPACE_OR_MULTIPLICITY_UNRESOLVED')
            else:
                special_rows[j]['identity'] = 'REPEATED_REAL_ROOT_SUBSPACE'
    comparisons.extend(special_rows)
    matched = {row.get('state_space_index') for row in special_rows if row['status'] == 'PASS'}
    for row in additional:
        if row['state_space_index'] in matched:
            row['status'] = 'MATCHED_NATIVE_REAL_ROOT'
    for row in numerical:
        pole = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
        if abs(pole) <= 1e-3 and pole.imag >= -1e-6 and row['index'] not in matched | used:
            existing = next((r for r in additional if r['state_space_index'] == row['index']), None)
            if existing is not None:
                existing['status'] = 'UNRESOLVED_NEAR_ZERO_CLUSTER'
            else:
                additional.append(dict(case='Ma4_30km', state_space_index=row['index'],
                    lambda_real=pole.real, lambda_imag=pole.imag, root_class=row['root_class'],
                    status='UNRESOLVED_NEAR_ZERO_CLUSTER'))
    unaccounted_growth = any(r['status'] == 'FAIL_UNEXPLAINED_GROWTH'
        or (r['status'] == 'UNRESOLVED_NEAR_ZERO_CLUSTER' and r['lambda_real'] > 0) for r in additional)
    regular_pass = (len(comparisons)-len(special_rows) == len(regular)
                    and all(row['status'] == 'PASS' for row in comparisons[:len(regular)]))
    return comparisons, additional, bool(regular_pass and not unaccounted_growth
        and all(row['status'] == 'PASS' for row in special_rows))


def run_state(config, paths, interface, source, trim, analysis):
    result = dict(status='RUNNING', validated=False, rfa_fit_status='NOT_RUN',
        state_space_status='NOT_RUN', native_pole_status='NOT_RUN', interpolation_status='NOT_RUN')
    official = analysis/'ase_state_space.npz'
    for stale in (official, analysis/'ase_state_space_candidate.npz'):
        if stale.is_file():
            stale.unlink()
    try:
        reference = ProjectConfig.from_json(paths['config'])
        flight = audit.check_flight(paths, reference, source)
        bases = audit.check_native_bases(paths, source)
        aero = audit.check_aero_control(paths, source, bases)
        with np.load(aero['matrix_path'], allow_pickle=False) as archive:
            ks = archive['reduced_frequencies'].copy()
            qhh, qdelta = archive['Qhh'].copy(), archive['Qhdelta'].copy()
        require(qhh.shape == (91, 50, 50) and qdelta.shape == (91, 50)
            and np.isfinite(qhh).all() and np.isfinite(qdelta).all(), 'Ma4广义气动力矩阵不完整。')
        with np.load(interface/'results_analysis/basis_transform.npz', allow_pickle=False) as archive:
            transform = archive['sol103_from_aero'].copy()
            gyro = archive['imu_pitch_angle_per_aero_coordinate'].copy()
            displacement = archive['imu_z_displacement_per_aero_coordinate'].copy()
        require(transform.shape == (50, 50) and gyro.shape == displacement.shape == (50,)
            and np.isfinite(transform).all() and np.isfinite(gyro).all() and np.isfinite(displacement).all()
            and np.linalg.norm(transform.T@transform-np.eye(50)) < 1e-3, '50阶基底或IMU映射不一致。')
        _, mass, stiffness = read_native_basis(paths['scan']/'native_basis.op4', 50)
        damping = np.zeros((50, 50))
        require(np.allclose(mass, np.eye(50), rtol=1e-5, atol=1e-5)
            and np.isfinite(stiffness).all(), '原生MASS模态矩阵无效。')
        tau = flight['reference_chord_m']/(2*flight['velocity_m_s'])
        pressure = flight['dynamic_pressure_pa']
        roots = load_roots(paths, bases['transform_from_matrix_to_30km'], mass)
        table_rows, table_info = pk_table_comparison(paths, ks, qhh, roots, mass, stiffness, pressure, tau)
        write_rows(analysis/'native_pk_table_comparison.csv', table_rows)
        result.update(interpolation_status=table_info['status'], interpolation=table_info)
        selected_indices, high = frequency_band(ks, source['modes'], roots, tau)
        waves = ks[selected_indices]
        samples = np.concatenate([qhh[selected_indices], qdelta[selected_indices, :, None]], axis=2)
        _, candidates, roles, fits, points = fit_candidates(waves, samples,
            config.ase_ma4_1g_trim['lag_count_candidates'])
        write_rows(analysis/'rfa_frequency_roles.csv', roles)
        write_rows(analysis/'rfa_optimization.csv', [row for c in candidates for row in c.get('optimizer_history', [])])
        params = dict(omega_rad_s=2*math.pi*20., damping_ratio=.7, dc_gain=1.)
        eligible = [candidate for candidate in candidates if candidate['coefficients'] is not None
                    and candidate.get('selection_pass')]
        if not eligible:
            eligible = [candidate for candidate in candidates if candidate['coefficients'] is not None]
        indices = [max(3, len(waves)//4), len(waves)//2, len(waves)-2]
        for candidate in eligible:
            try:
                ca, cb, ceffective, cinfo = realize(mass, damping, stiffness, candidate['coefficients'],
                    candidate['beta'], pressure, tau, params)
                cmass = cinfo['condition_number'] <= 1e8 and cinfo['linear_solve_relative_residual'] <= 1e-10
                _, cclosure = realization_closure(ca, cb, ceffective, mass, damping, stiffness,
                    candidate['coefficients'], candidate['beta'], waves[indices], pressure, tau, params)
                cclosure_ok = all(row['status'] == 'PASS' for row in cclosure)
                cnumerical, _, _, _ = system_eigensystem(ca, mass, stiffness, params)
                ccomparison, cadditional, cpoles = compare_with_near_zero_groups(roots, cnumerical, mass)
                normal_pass = sum(row['status'] == 'PASS' for row in ccomparison)
                candidate.update(mass_pass=cmass, closure_pass=cclosure_ok, poles_pass=cpoles,
                    matched_regular_roots=normal_pass,
                    realization=(ca, cb, ceffective, cinfo, cclosure, cnumerical, ccomparison, cadditional))
                print(f'Roger {candidate["count"]}: mass={cmass}, closure={cclosure_ok}, '
                      f'pole={cpoles}, matched={normal_pass}', flush=True)
            except (ValueError, np.linalg.LinAlgError) as exc:
                candidate.update(mass_pass=False, closure_pass=False, poles_pass=False,
                    matched_regular_roots=0, error=str(exc))
        viable = [candidate for candidate in eligible if 'realization' in candidate]
        complete = [candidate for candidate in viable if candidate.get('selection_pass')
                    and candidate['mass_pass'] and candidate['closure_pass'] and candidate['poles_pass']
                    and table_info['status'] == 'PASS']
        selected = (complete[0] if complete else max(viable, key=lambda candidate:
            (bool(candidate.get('selection_pass')), candidate['mass_pass'], candidate['closure_pass'],
             candidate['matched_regular_roots'], -candidate['count'])) if viable else None)
        if selected is not None:
            selected['blind_pass'], blind_fits, blind_points = blind_audit(waves, samples, selected,
                config.ase_ma4_1g_trim['lag_count_candidates'])
            selected['fit_pass'] = bool(selected.get('selection_pass') and selected['blind_pass'])
            fits += [dict(lag_count=selected['count'], **row) for row in blind_fits]
            points += [dict(lag_count=selected['count'], **row) for row in blind_points]
        write_rows(analysis/'rfa_fit_summary.csv', fits)
        write_rows(analysis/'rfa_frequency_residual.csv', points)
        write_rows(analysis/'rfa_candidates.csv', [dict(lag_count=c['count'],
            selection_pass=c.get('selection_pass', False), blind_pass=c.get('blind_pass', 'NOT_USED'),
            mass_pass=c.get('mass_pass', 'NOT_RUN'), closure_pass=c.get('closure_pass', 'NOT_RUN'),
            native_poles_pass=c.get('poles_pass', 'NOT_RUN'), matched_regular_roots=c.get('matched_regular_roots', ''),
            worst_selection_gate_ratio=c['worst_gate_ratio'], scaled_condition=c['info']['scaled_condition'],
            lag_parameters=';'.join(str(v) for v in c['beta']), error=c.get('error', '')) for c in candidates])
        require(selected is not None, '全部Roger候选均无法生成状态空间；详见rfa_candidates.csv。')
        result.update(rfa_fit_status='PASS' if selected['fit_pass'] else 'FAIL',
            selected_lag_count=selected['count'], worst_gate_ratio=selected['worst_gate_ratio'],
            blind_worst_gate_ratio=max(float(row['absolute_residual'])/max(float(row['absolute_limit']), 1e-30)
                                       for row in blind_points),
            maximum_normalized_rms_by_phase={phase: max((float(row['normalized_rms'])
                for row in fits if row['lag_count'] == selected['count'] and row['phase'] == phase
                and row['normalized_rms'] is not None), default=0.) for phase in ('TRAIN', 'HOLDOUT', 'BLIND')},
            band_k_min=float(waves[0]), band_k_max=float(waves[-1]), requested_band_k_max=float(high),
            sample_count=len(waves), point_roles={key: sum(r['role'] == key for r in roles)
                for key in ('TRAIN', 'HOLDOUT', 'BLIND')})
        a, b, effective, info, closure, numerical, comparison, additional = selected['realization']
        c, d = outputs(a, b, gyro, displacement)
        mass_ok, closure_ok, pole_ok = selected['mass_pass'], selected['closure_pass'], selected['poles_pass']
        result.update(effective_mass_status='PASS' if mass_ok else 'FAIL', effective_mass=info,
            state_count=len(a), state_space_status='CANDIDATE')
        candidate_path = analysis/'ase_state_space_candidate.npz'
        saved = dict(A=a, B=b, C=c, D=d, mass=mass, damping=damping, stiffness=stiffness,
            effective_mass=effective, beta=selected['beta'], coefficients=selected['coefficients'],
            k=waves, native_Q=samples, trim_alpha_rad=trim['values']['ANGLEA'],
            trim_elevator_rad=trim['values']['ELEV'], dynamic_pressure_pa=pressure, tau_s=tau)
        np.savez_compressed(candidate_path, **saved, validated=False)
        result['state_space_file'] = str(candidate_path)
        index = [dict(index=i+1, state='modal_displacement', mode=i+1, units='MASS_MODAL_COORDINATE') for i in range(50)]
        index += [dict(index=51+i, state='modal_velocity', mode=i+1, units='MASS_MODAL_COORDINATE/s') for i in range(50)]
        index += [dict(index=101+j*50+i, state='aerodynamic_force_lag', mode=i+1,
            lag=j+1, units='GENERALIZED_FORCE_PER_PA') for j in range(selected['count']) for i in range(50)]
        index += [dict(index=len(a)-1, state='elevator_angle_increment', units='rad'),
                  dict(index=len(a), state='elevator_rate', units='rad/s')]
        write_rows(analysis/'state_index.csv', index)
        write_rows(analysis/'input_output_index.csv', [
            dict(kind='INPUT', index=1, name='elevator_command_increment', units='rad'),
            dict(kind='OUTPUT', index=1, name='imu_pitch_rate', units='rad/s'),
            dict(kind='OUTPUT', index=2, name='imu_basic_z_acceleration_increment', units='m/s²'),
            dict(kind='OUTPUT', index=3, name='elevator_angle_increment', units='rad'),
            dict(kind='OUTPUT', index=4, name='elevator_rate', units='rad/s')])
        write_rows(analysis/'state_space_closure.csv', closure)
        result['realization_closure_status'] = 'PASS' if closure_ok else 'FAIL'
        write_rows(analysis/'state_space_native_comparison.csv', comparison)
        write_rows(analysis/'state_space_additional_poles.csv', additional)
        write_rows(analysis/'state_space_roots.csv', [dict(index=r['index'], eigenvalue_real=r['eigenvalue_real'],
            eigenvalue_imag=r['eigenvalue_imag'], frequency_hz=r['frequency_hz'], g=r['g'],
            root_type=r['root_type'], root_class=r['root_class']) for r in numerical])
        result['native_pole_status'] = 'PASS' if pole_ok else 'UNRESOLVED'
        result['native_pole_matching'] = dict(
            regular_pass_count=sum(row['status'] == 'PASS' and abs(row['lambda_native_imag']) > 1e-6
                                   for row in comparison),
            native_pole_count=sum(2 if row['root_type'] == 'oscillatory' else 1 for row in roots),
            supplemental_real_count=sum(row.get('summary_origin') == 'LESS_CRITICAL_REAL_ROOTS' for row in roots),
            unresolved_near_zero_count=sum(row['status'] != 'PASS' and row['lambda_native_imag'] == 0.
                and abs(row['lambda_native_real']) <= 1e-3 for row in comparison),
            near_zero_native_roots=[dict(branch=row['branch'], real_per_s=row['eigenvalue_real'],
                imag_per_s=row['eigenvalue_imag']) for row in roots
                if row['root_type'] == 'real' and abs(row['eigenvalue_real']) <= 1e-3],
            near_zero_state_roots=[dict(index=row['index'], real_per_s=row['eigenvalue_real'],
                imag_per_s=row['eigenvalue_imag']) for row in numerical
                if abs(complex(row['eigenvalue_real'], row['eigenvalue_imag'])) <= 1e-3],
            near_zero_group_scale_per_s=1e-3,
            note='近零分组是数值诊断尺度，不等于稳定或失稳的物理界限。')
        validated = bool(selected['fit_pass'] and mass_ok and closure_ok and pole_ok
                         and table_info['status'] == 'PASS')
        target = official if validated else candidate_path
        if validated:
            np.savez_compressed(official, **saved, validated=True)
        result.update(validated=validated, status='PASS' if validated else 'UNRESOLVED',
            state_space_status='VALIDATED' if validated else 'DIAGNOSTIC_CANDIDATE',
            state_space_file=str(target), actuator_status='VERIFICATION_ONLY', sensor_status='DESIGN_ASSUMPTION',
            input='delta_elevator_command_rad', outputs=['pitch_rate_rad_s', 'basic_z_acceleration_m_s2',
                'elevator_delta_rad', 'elevator_rate_rad_s'])
        if not validated:
            result['error'] = '未通过：'+', '.join(k for k in ('rfa_fit_status', 'effective_mass_status',
                'realization_closure_status', 'native_pole_status', 'interpolation_status') if result.get(k) != 'PASS')
        return result
    except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as exc:
        result.update(status='FAIL', validated=False, error=str(exc))
        return result
