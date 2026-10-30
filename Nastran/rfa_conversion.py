"""Frequency-domain Roger validation, independent of model generation/MSC."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.optimize import minimize, root

from Nastran.roger_rfa import evaluate, frequency_weights, low_frequency_constraints


def conversion_settings(data):
    result = dict(lag_counts=[4, 6, 8, 10, 12], block_weights=[1., 1.],
        mode_weights=[], frequency_weighting='log_interval', real_weight=1., imaginary_weight=1.,
        holdout_indices=[4, 8, 12, 16, 20], rms_tolerance=.01, point_tolerance=.05,
        near_zero_ratio=1e-3, near_zero_absolute_ratio=1e-5, zero_absolute_tolerance=1e-12,
        basis_condition_limit=1e8, optimizer_max_iterations=100, optimizer_max_evaluations=1500)
    unknown = set(data)-set(result)
    if unknown:
        raise ValueError(f'Unknown conversion settings: {sorted(unknown)}')
    result.update(data)
    if result['lag_counts'] != sorted(set(result['lag_counts'])) or any(
            int(r) != r or r not in (4, 6, 8, 10, 12) for r in result['lag_counts']):
        raise ValueError('Conversion lag counts must be a nonempty subset of 4,6,8,10,12.')
    if not result['lag_counts'] or result['frequency_weighting'] not in ('log_interval', 'uniform'):
        raise ValueError('Empty candidates or invalid frequency weighting.')
    for key in ('block_weights', 'mode_weights'):
        values = np.asarray(result[key], float)
        if values.ndim != 1 or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'{key} must contain positive finite weights.')
    if len(result['block_weights']) != 2:
        raise ValueError('Exactly two physical block weights are required.')
    for key in ('real_weight', 'imaginary_weight', 'rms_tolerance', 'point_tolerance',
                'near_zero_ratio', 'near_zero_absolute_ratio', 'zero_absolute_tolerance',
                'basis_condition_limit', 'optimizer_max_iterations', 'optimizer_max_evaluations'):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f'{key} must be positive and finite.')
    for key in ('optimizer_max_iterations', 'optimizer_max_evaluations'):
        if int(result[key]) != result[key]:
            raise ValueError(f'{key} must be an integer.')
    if result['optimizer_max_iterations'] > 100 or result['optimizer_max_evaluations'] > 1500:
        raise ValueError('The finite optimization budget cannot exceed 100 iterations/1500 evaluations.')
    for key, cap in [('rms_tolerance', .01), ('point_tolerance', .05),
                     ('near_zero_absolute_ratio', 1e-5), ('zero_absolute_tolerance', 1e-12),
                     ('basis_condition_limit', 1e8)]:
        if result[key] > cap:
            raise ValueError(f'{key} cannot relax the agreed acceptance limit {cap}.')
    return result


def roger_basis(k, beta):
    p = 1j*np.asarray(k)
    return np.column_stack([np.ones(len(p)), p, p*p, *[p/(p+b) for b in beta]])


class VariableProjection:
    """Each entry has its own coefficients; only beta shares a joint objective.

    The small frequency-space covariance makes beta optimization independent
    of the number of matrix entries. Held-out GAF values are never read here.
    """
    def __init__(self, k, samples, indices, settings):
        self.k = np.asarray(k)[indices]
        self.settings = settings
        self.n = samples.shape[1]
        self.weights = frequency_weights(k, settings['frequency_weighting'])[indices]
        self.weights /= self.weights.sum()
        modes = np.asarray(settings['mode_weights'] or [1.]*self.n)
        if modes.shape != (self.n,):
            raise ValueError('mode_weights must match the native modal coordinate order.')
        self.blocks = []
        training = np.asarray(samples)[indices]
        for bi, columns in enumerate((slice(0, self.n), slice(self.n, self.n+1))):
            q = training[:, :, columns]
            entry = np.sqrt(modes[:, None]*(modes[None, :] if bi == 0 else 1.))
            entry = np.broadcast_to(entry, q.shape[1:])
            norms = [np.linalg.norm(np.sqrt(self.weights)[:, None, None]*getattr(q, part)*entry)
                     for part in ('real', 'imag')]
            scale = np.maximum(norms, max(max(norms)*1e-12, np.finfo(float).tiny))
            factors = np.sqrt(self.weights)[:, None]*np.sqrt(
                [settings['real_weight'], settings['imaginary_weight']])[None, :]/scale
            values = np.vstack([(q.real*entry*factors[:, 0, None, None]).reshape(len(q), -1),
                                (q.imag*entry*factors[:, 1, None, None]).reshape(len(q), -1)])
            self.blocks.append(dict(columns=columns, shape=q.shape[1:], entry=entry,
                factors=factors, values=values, covariance=values@values.T, scale=scale,
                weight=settings['block_weights'][bi]))

    def design(self, beta, block):
        basis = roger_basis(self.k, beta)
        factors = block['factors']
        matrix = np.vstack([basis.real*factors[:, 0, None], basis.imag*factors[:, 1, None]])
        column_scale = np.maximum(np.linalg.norm(matrix, axis=0), np.finfo(float).tiny)
        u, singular, vh = linalg.svd(matrix/column_scale, full_matrices=False)
        rank = int(np.sum(singular > singular[0]*1e-12))
        condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf')
        return u, singular, vh, column_scale, rank, condition

    def objective(self, log_beta):
        beta = np.exp(log_beta)
        value = 0.
        for block in self.blocks:
            u, _, _, _, rank, condition = self.design(beta, block)
            if rank != 3+len(beta) or condition > self.settings['basis_condition_limit']:
                return 1e6+min(condition, 1e12)*1e-6
            cov = block['covariance']
            value += block['weight']*max(0., float(np.trace(cov)-np.trace(u.T@cov@u)))
        return value

    def fit(self, beta):
        coeff = np.zeros((3+len(beta), self.n, self.n+1))
        audits = []
        for bi, block in enumerate(self.blocks):
            u, singular, vh, scaling, rank, condition = self.design(beta, block)
            if rank != len(scaling) or condition > self.settings['basis_condition_limit']:
                raise ValueError('Rank-deficient/ill-conditioned Roger design.')
            solution = (vh.T@((u.T@block['values'])/singular[:, None]))/scaling[:, None]
            solution = solution.reshape(len(scaling), *block['shape'])/block['entry']
            coeff[:, :, block['columns']] = solution
            audits.append(dict(block='HH' if bi == 0 else 'CONTROL', rank=rank,
                scaled_condition=condition, real_normalization=block['scale'][0],
                imaginary_normalization=block['scale'][1], block_weight=block['weight']))
        return coeff, audits


def optimize_lags(projection, count, full_k, settings):
    low, high = .1*full_k[0], 10*full_k[-1]
    seeds = [np.geomspace(full_k[0], full_k[-1], count),
             np.geomspace(max(full_k[0], .002*full_k[-1]), 2*full_k[-1], count),
             np.geomspace(max(full_k[0], .007*full_k[-1]), 3.5*full_k[-1], count)]
    gap = np.log(1.05)
    histories, candidates = [], []
    for si, seed in enumerate(seeds):
        initial = projection.objective(np.log(seed))
        calls, best = 1, (initial, np.log(seed).copy())

        def objective(x):
            nonlocal calls, best
            if calls >= settings['optimizer_max_evaluations']:
                raise StopIteration('Finite objective evaluation budget reached.')
            calls += 1
            feasible = (np.all(x >= np.log(low)) and np.all(x <= np.log(high))
                        and np.all(np.diff(x) >= gap-1e-10))
            value = projection.objective(x)
            if feasible and value < best[0]:
                best = value, x.copy()
            # A monotone transform prevents absolute optimizer tolerances from
            # accepting tiny training objectives without resolving beta. It
            # changes neither block priorities nor the minimizing parameters.
            return np.log(max(value, 1e-14))

        message, iterations, success = '', 0, False
        try:
            result = minimize(objective, np.log(seed), method='SLSQP',
                bounds=[(np.log(low), np.log(high))]*count,
                constraints=[dict(type='ineq', fun=lambda x: np.diff(x)-gap)],
                options=dict(maxiter=settings['optimizer_max_iterations'], ftol=1e-12, eps=1e-5))
            message, iterations, success = str(result.message), int(result.nit), bool(result.success)
        except StopIteration as error:
            message = str(error)
        beta = np.exp(best[1])
        histories.append(dict(lag_count=count, start=si+1, initial_objective=initial,
            final_objective=best[0], evaluations=calls, iterations=iterations,
            optimizer_success=success, termination=message, beta=';'.join(map(str, beta)),
            optimizer_objective='log(J); original block-normalized J reported'))
        candidates.append((best[0], beta))
        print(f'Roger {count} lags start {si+1}: J={best[0]:.8g}, evaluations={calls}, {message}', flush=True)
    _, beta = min(candidates, key=lambda item: item[0])
    return beta, histories


def block_slices(n, rigid=6):
    r = min(rigid, n)
    return [('HH', slice(0, n), slice(0, n)), ('CONTROL', slice(0, n), slice(n, n+1)),
        ('RB_RB', slice(0, r), slice(0, r)), ('RB_EL', slice(0, r), slice(r, n)),
        ('EL_RB', slice(r, n), slice(0, r)), ('EL_EL', slice(r, n), slice(r, n)),
        ('RB_CONTROL', slice(0, r), slice(n, n+1)), ('EL_CONTROL', slice(r, n), slice(n, n+1))]


def residual_audit(k, native, fitted, settings, *, indices=None, label='all', rigid_count=6):
    indices = np.arange(len(k)) if indices is None else np.asarray(indices)
    weights = frequency_weights(k, settings['frequency_weighting'])[indices]
    weights /= weights.sum()
    summary, points = [], []
    for name, rows, columns in block_slices(native.shape[1], rigid_count):
        if not native[:, rows, columns].size:
            continue
        for part in ('real', 'imag'):
            target = getattr(native[:, rows, columns], part)
            residual = getattr(fitted[:, rows, columns]-native[:, rows, columns], part)
            norms = np.linalg.norm(target, axis=(1, 2))
            errors = np.linalg.norm(residual, axis=(1, 2))
            peak = float(norms.max())
            denominator = float(np.sum(weights*norms[indices]**2))
            rms = float(np.sqrt(np.sum(weights*errors[indices]**2)/denominator)) if denominator else None
            passes = []
            for i in indices:
                near = peak > 0 and norms[i] < settings['near_zero_ratio']*peak
                limit = (settings['zero_absolute_tolerance'] if peak == 0 else
                         settings['near_zero_absolute_ratio']*peak if near else
                         settings['point_tolerance']*norms[i])
                ok = bool(np.isfinite(errors[i]) and errors[i] <= limit)
                passes.append(ok)
                points.append(dict(phase=label, block=name, part=part, frequency_index=int(i+1),
                    k=float(k[i]), native_norm=float(norms[i]), absolute_residual=float(errors[i]),
                    relative_residual=float(errors[i]/max(norms[i], peak*1e-8, 1e-30)),
                    complex_frobenius_residual=float(np.linalg.norm(
                        fitted[i, rows, columns]-native[i, rows, columns])),
                    near_zero=near, absolute_limit=limit,
                    gate='ZERO_ABSOLUTE' if peak == 0 else 'NEAR_ZERO_ABSOLUTE' if near else 'RELATIVE',
                    status='PASS' if ok else 'FAIL', failure_source='' if ok else 'RFA_FIT_ERROR'))
            passed = all(passes) and (rms is None or rms <= settings['rms_tolerance'])
            summary.append(dict(phase=label, block=name, part=part, normalized_rms=rms,
                peak_norm=peak, maximum_absolute_residual=float(errors[indices].max()),
                status='PASS' if passed else 'FAIL', failure_source='' if passed else 'RFA_FIT_ERROR'))
    return summary, points


def weighted_mac(x, y, mass):
    den = abs(np.vdot(x, mass@x)*np.vdot(y, mass@y))
    return float(abs(np.vdot(x, mass@y))**2/den) if den > 1e-60 else 0.


def subspace_mac(x, y, mass):
    transform = linalg.cholesky(mass, lower=False)
    a, b = linalg.orth(transform@x), linalg.orth(transform@y)
    if a.shape[1] != x.shape[1] or b.shape[1] != y.shape[1] or a.shape[1] != b.shape[1]:
        return 0.
    return float(np.clip(min(linalg.svdvals(a.conj().T@b))**2, 0., 1.))


def near_repeated_groups(rows):
    remaining = {i for i, r in enumerate(rows) if r['root_type'] == 'oscillatory'
                 and r['root_class'] != 'ACTUATOR'}
    groups = []
    while remaining:
        group = {min(remaining)}
        growing = True
        while growing:
            growing = False
            for i in list(remaining-group):
                p = complex(rows[i]['eigenvalue_real'], rows[i]['eigenvalue_imag'])
                for j in group:
                    q = complex(rows[j]['eigenvalue_real'], rows[j]['eigenvalue_imag'])
                    if abs(p-q) <= 1e-5*max(abs(p), abs(q), 1.):
                        group.add(i)
                        growing = True
                        break
        remaining -= group
        if len(group) > 1:
            groups.append(sorted(group))
    return groups


def pk_operator(s, wave, aerodynamic, mass, damping, stiffness, pressure, tau):
    q = aerodynamic(wave)
    return s*s*mass+s*damping+stiffness-pressure*(q.real+s*tau*q.imag/wave)


def pk_root(seed, vector, aerodynamic, mass, damping, stiffness, pressure, tau, *, max_iterations=100):
    """Fixed-point PK frequency iteration, matched in native structural mass."""
    n, pole = len(mass), complex(seed)
    coordinates = np.asarray(vector, complex).copy()
    wave = abs(pole.imag)*tau
    if wave <= 0:
        raise ValueError('Oscillatory PK closure requires a positive reduced frequency.')
    converged = False
    for iteration in range(max_iterations):
        q = aerodynamic(wave)
        state = np.block([[np.zeros((n, n)), np.eye(n)],
            [-linalg.solve(mass, stiffness-pressure*q.real),
             -linalg.solve(mass, damping-pressure*tau*q.imag/wave)]])
        # Similarity scaling improves the quadratic eigensolve without changing M/C/K.
        scaling = np.r_[1/np.sqrt(np.maximum(abs(np.diag(stiffness)), np.diag(mass))),
                        1/np.sqrt(np.diag(mass))]
        poles, vectors = linalg.eig(state*scaling[None, :]/scaling[:, None])
        vectors = scaling[:, None]*vectors
        candidates = np.flatnonzero(poles.imag > 1e-6)
        if not len(candidates):
            raise ValueError('Missing oscillatory PK roots.')
        macs = np.array([weighted_mac(coordinates, vectors[:n, j], mass) for j in candidates])
        distances = abs(poles[candidates]-pole)/max(abs(pole), 1.)
        j = candidates[np.argmin(1-macs+distances)]
        next_pole, next_vector = poles[j], vectors[:n, j]
        new_wave = abs(next_pole.imag)*tau
        coordinates = next_vector/np.sqrt(abs(np.vdot(next_vector, mass@next_vector)))
        pole = complex(next_pole)
        if abs(new_wave-wave) <= 1e-10*max(new_wave, 1e-8):
            converged = True
            break
        wave = .5*(wave+new_wave)
    wave = abs(pole.imag)*tau
    operator = pk_operator(pole, wave, aerodynamic, mass, damping, stiffness, pressure, tau)
    aero = aerodynamic(wave)
    scale = (abs(pole)**2*np.linalg.norm(mass)+abs(pole)*np.linalg.norm(damping)
             +np.linalg.norm(stiffness)+pressure*np.linalg.norm(aero.real+pole*tau*aero.imag/wave))
    residual = np.linalg.norm(operator@coordinates)/max(scale*np.linalg.norm(coordinates), 1e-30)
    return dict(pole=pole, vector=coordinates, residual=float(residual),
                converged=converged and residual <= 1e-6, iterations=iteration+1, k=wave)


def pole_errors(old, new, mac):
    old, new = complex(old), complex(new)
    if abs(old.imag) <= 1e-6 or abs(new.imag) <= 1e-6:
        return dict(MAC=mac, frequency_relative_error=None, native_g=None, numerical_g=None,
                    g_difference=None, status='FAIL', reason='REAL_COMPLEX_CLASSIFICATION_MISMATCH')
    reasons = []
    old_g, new_g = 2*old.real/abs(old.imag), 2*new.real/abs(new.imag)
    frequency_error = abs(abs(new.imag)-abs(old.imag))/abs(old.imag)
    damping_error = abs(new_g-old_g)
    if mac < .95:
        reasons.append('MAC_BELOW_0.95')
    if frequency_error > .01:
        reasons.append('FREQUENCY_ERROR')
    if damping_error > max(1e-4, .05*max(abs(old_g), abs(new_g))):
        reasons.append('DAMPING_ERROR')
    if (old.real > 0) != (new.real > 0):
        reasons.append('GROWTH_SIGN_MISMATCH')
    uncertainty = max(1e-8, 1e-6*max(abs(old), abs(new)))
    if min(abs(old.real), abs(new.real)) <= uncertainty:
        reasons.append('GROWTH_SIGN_UNRESOLVED')
    return dict(MAC=mac, frequency_relative_error=float(frequency_error),
                native_g=float(old_g), numerical_g=float(new_g), g_difference=float(damping_error),
                status='UNVERIFIED' if 'GROWTH_SIGN_UNRESOLVED' in reasons else 'FAIL' if reasons else 'PASS',
                reason=';'.join(reasons))


def realization_closure(a, b, effective, mass, damping, stiffness, coefficients,
                        beta, ks, pressure, tau, parameters):
    """Recover Q from final A/B Schur blocks, then independently exercise the command port."""
    n, total = len(mass), len(a)
    eta, velocity, lag = slice(0, n), slice(n, 2*n), slice(2*n, total-2)
    position, rate = total-2, total-1
    recovered, audits = [], []
    for wave in ks:
        s = 1j*wave/tau
        lag_inverse_motion = linalg.solve(s*np.eye(total-2*n-2)-a[lag, lag],
                                        a[lag, eta]+s*a[lag, velocity])
        pencil = effective@(s*s*np.eye(n)-a[velocity, eta]-s*a[velocity, velocity]
                           -a[velocity, lag]@lag_inverse_motion)
        hh = (s*s*mass+s*damping+stiffness-pencil)/pressure
        command = (s*s-a[rate, position]-s*a[rate, rate])/b[rate, 0]
        lag_delta = linalg.solve(s*np.eye(total-2*n-2)-a[lag, lag],
                                a[lag, position]+s*a[lag, rate]+b[lag, 0]*command)
        control = effective@(a[velocity, position]+s*a[velocity, rate]
                  +a[velocity, lag]@lag_delta+b[velocity, 0]*command)/pressure
        q = evaluate(coefficients, beta, [1j*wave])[0]
        rec = np.column_stack([hh, control])
        recovered.append(rec)
        for name, cols in [('HH', slice(0, n)), ('CONTROL', slice(n, n+1))]:
            error = np.linalg.norm(rec[:, cols]-q[:, cols])/max(np.linalg.norm(q[:, cols]), 1e-30)
            audits.append(dict(k=float(wave), block=name, relative_error=float(error),
                test='FINAL_A_B_SCHUR_RECOVERY', tolerance=1e-8, status='PASS' if error <= 1e-8 else 'FAIL'))
        omega, zeta, gain = [parameters[k] for k in ('omega_rad_s', 'damping_ratio', 'dc_gain')]
        actuator = gain*omega**2/(s*s+2*zeta*omega*s+omega**2)
        expected_eta = linalg.solve(s*s*mass+s*damping+stiffness-pressure*q[:, :n],
                                   pressure*q[:, n]*actuator)
        expected = np.r_[expected_eta, actuator]
        response = linalg.solve(s*np.eye(total)-a, b)[:, 0]
        actual = np.r_[response[:n], response[position]]
        error = np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-30)
        audits.append(dict(k=float(wave), block='COMMAND', relative_error=float(error),
            test='INDEPENDENT_COMMAND_TRANSFER', tolerance=1e-8, status='PASS' if error <= 1e-8 else 'FAIL'))
    return np.asarray(recovered), audits


def method_continuation(seed, vector, coefficients, beta, mass, damping, stiffness, pressure, tau):
    """Diagnostic only: fixed flight state, PK extension -> causal Roger extension."""
    pole, vector = complex(seed), np.asarray(vector, complex)
    histories = []
    for t in np.linspace(0, 1, 5):
        reference = vector.copy()

        def operator(s):
            wave = abs(s.imag)*tau
            if wave <= 1e-12:
                if isinstance(coefficients, dict):
                    q0 = coefficients['polynomial'][0]
                    slope = coefficients['polynomial'][1].copy()
                    for group in coefficients['groups']:
                        slope += np.einsum('i,ijk->jk', 1/np.asarray(group['beta']), group['coeff'][3:])
                else:
                    q0 = coefficients[0]
                    slope = coefficients[1]+np.einsum('i,ijk->jk', 1/np.asarray(beta), coefficients[3:])
                pk_q = q0+s*tau*slope
            else:
                q = evaluate(coefficients, beta, [1j*wave])[0]
                pk_q = q.real+s*tau*q.imag/wave
            causal_q = evaluate(coefficients, beta, [s*tau])[0]
            return s*s*mass+s*damping+stiffness-pressure*((1-t)*pk_q[:, :len(mass)]+t*causal_q[:, :len(mass)])

        def scalar(x):
            values, vectors = linalg.eig(operator(complex(*x)))
            choices = np.argsort(abs(values))[:min(6, len(values))]
            match = np.array([weighted_mac(reference, vectors[:, j], mass) for j in choices])
            j = choices[np.argmax(match)]
            scale = max(np.linalg.norm(stiffness), 1.)
            return np.array([values[j].real, values[j].imag])/scale

        solution = root(scalar, [pole.real, pole.imag], tol=1e-10, options={'maxfev': 150})
        candidate = complex(*solution.x)
        op = operator(candidate)
        _, singular, vh = linalg.svd(op)
        next_vector = vh[-1].conj()
        residual = singular[-1]/max(np.linalg.norm(op), np.linalg.norm(stiffness), 1.)
        mac = weighted_mac(vector, next_vector, mass)
        passed = bool(residual <= 1e-6 and mac >= .95 and np.isfinite(candidate))
        histories.append(dict(extension=float(t), lambda_real=candidate.real, lambda_imag=candidate.imag,
            operator_residual=float(residual), adjacent_MAC=mac, status='PASS' if passed else 'UNVERIFIED'))
        if not passed:
            break
        pole, vector = candidate, next_vector
    return pole, vector, histories
