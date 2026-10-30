"""Real-coefficient Roger fits and a force-lag ASE realization."""

from __future__ import annotations

import numpy as np
from scipy.linalg import lstsq, solve


def settings_from_dict(data):
    settings = dict(polynomial_order=2, lag_count_candidates=[6, 8, 10, 12],
        lag_parameters=[], real_weight=1., imaginary_weight=1.,
        frequency_weighting='log_interval', holdout_indices=[4, 8, 12, 16, 20],
        rms_tolerance=.01, point_tolerance=.05, effective_mass_condition_limit=1e8,
        solve_residual_tolerance=1e-10)
    unknown = set(data)-set(settings)
    if unknown:
        raise ValueError(f'Unknown RFA settings: {sorted(unknown)}')
    settings.update(data)
    if settings['polynomial_order'] not in (1, 2):
        raise ValueError('Roger polynomial_order must be 1 or 2.')
    counts = settings['lag_count_candidates']
    if not counts or any(int(r) != r or not 1 <= r <= 12 for r in counts):
        raise ValueError('RFA lag counts must be integers between 1 and the finite cap 12.')
    if sorted(set(counts)) != counts:
        raise ValueError('RFA lag candidates must be unique and increasing.')
    beta = np.asarray(settings['lag_parameters'], float)
    if beta.size and (beta.ndim != 1 or len(beta) != counts[0] or len(counts) != 1
            or not np.isfinite(beta).all() or np.any(beta <= 0) or len(set(beta)) != len(beta)):
        raise ValueError('Explicit positive lag parameters require one matching lag-count candidate.')
    for name in ('real_weight', 'imaginary_weight', 'rms_tolerance', 'point_tolerance',
                 'effective_mass_condition_limit', 'solve_residual_tolerance'):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f'{name} must be finite and positive.')
    if settings['frequency_weighting'] not in ('log_interval', 'uniform'):
        raise ValueError('Unknown frequency weighting.')
    return settings


def low_frequency_constraints(k, q):
    """Derived k=0 limit and dQ/dp, not native zero-frequency matrices."""
    x = np.asarray(k[:3])**2
    weights = np.array([np.prod([-x[j]/(x[i]-x[j]) for j in range(3) if j != i])
                        for i in range(3)])
    return (np.einsum('i,ijk->jk', weights, q[:3].real),
            np.einsum('i,ijk->jk', weights, q[:3].imag/k[:3, None, None]))


def frequency_weights(k, method):
    if method == 'uniform':
        return np.ones(len(k))/len(k)
    x = np.log(k)
    edges = np.r_[x[0], (x[1:]+x[:-1])/2, x[-1]]
    return np.diff(edges)/(x[-1]-x[0])


def evaluate(coefficients, beta, p):
    p = np.atleast_1d(p).astype(complex)
    if isinstance(coefficients, dict):
        polynomial = coefficients['polynomial']
        result = np.einsum('ij,jab->iab', np.column_stack([np.ones(len(p)), p, p*p]), polynomial)
        for group in coefficients['groups']:
            lag_basis = np.column_stack([p/(p+b) for b in group['beta']])
            result += np.einsum('ij,jab->iab', lag_basis, group['coeff'][3:])
        return result
    basis = np.column_stack([np.ones(len(p)), p, p*p,
                             *[p/(p+b) for b in beta]])
    return np.einsum('ij,jab->iab', basis, coefficients)


def fit_roger(k, q, beta, settings, *, training=None):
    k, q, beta = np.asarray(k, float), np.asarray(q, complex), np.asarray(beta, float)
    if (k.ndim != 1 or len(k) < 4 or q.shape[0] != len(k) or q.ndim != 3
            or not np.isfinite(q).all() or np.any(k <= 0) or np.any(np.diff(k) <= 0)
            or np.any(beta <= 0) or not np.isfinite(beta).all()):
        raise ValueError('Invalid Roger frequencies, samples or lag parameters.')
    a0, slope = low_frequency_constraints(k, q)
    indices = np.arange(len(k)) if training is None else np.asarray(training, int)
    if not all(i in indices for i in (0, 1, 2)):
        raise ValueError('Training must retain the three derived-constraint source samples.')
    p = 1j*k[indices]
    quadratic = settings['polynomial_order'] == 2
    columns = ([p*p] if quadratic else []) + [p/(p+b)-p/b for b in beta]
    design = np.column_stack(columns)
    rhs = q[indices]-a0[None]-p[:, None, None]*slope[None]
    weights = frequency_weights(k, settings['frequency_weighting'])[indices]**.5
    real_w = weights*settings['real_weight']**.5
    imag_w = weights*settings['imaginary_weight']**.5
    matrix = np.vstack([design.real*real_w[:, None], design.imag*imag_w[:, None]])
    values = np.vstack([(rhs.real*real_w[:, None, None]).reshape(len(indices), -1),
                        (rhs.imag*imag_w[:, None, None]).reshape(len(indices), -1)])
    column_scale = np.maximum(np.linalg.norm(matrix, axis=0), np.finfo(float).tiny)
    # Block normalization keeps rigid, elastic and control RHS scales separate;
    # each matrix entry remains an independent fit, without output averaging.
    output_scale = np.ones(q.shape[1:])
    rigid = min(6, q.shape[1])
    for row_group in (slice(0, rigid), slice(rigid, q.shape[1])):
        for column_group in (slice(0, rigid), slice(rigid, q.shape[1]), slice(q.shape[1], q.shape[1]+1)):
            block = rhs[:, row_group, column_group]
            if block.size:
                output_scale[row_group, column_group] = max(np.linalg.norm(block), np.finfo(float).tiny)
    output_scale = output_scale.ravel()
    solution, _, rank, singular = lstsq(matrix/column_scale, values/output_scale,
                                      cond=1e-12, lapack_driver='gelsd')
    solution = (solution*output_scale)/column_scale[:, None]
    if rank != matrix.shape[1]:
        raise ValueError('Roger design matrix is rank deficient after column scaling.')
    solution = solution.reshape(len(columns), *q.shape[1:])
    a2 = solution[0] if quadratic else np.zeros_like(a0)
    residues = solution[int(quadratic):]
    a1 = slope-np.einsum('i,ijk->jk', 1/beta, residues)
    coefficients = np.concatenate([np.stack([a0, a1, a2]), residues])
    return coefficients, dict(rank=int(rank), scaled_condition=float(singular[0]/singular[-1]),
                              constraint_source='DERIVED_LOWEST_THREE_K')


def fit_errors(k, native, fitted, *, rigid_count, settings, indices=None, phase='all'):
    n = native.shape[1]
    blocks = [('RB_RB', slice(0, rigid_count), slice(0, rigid_count)),
              ('RB_EL', slice(0, rigid_count), slice(rigid_count, n)),
              ('EL_RB', slice(rigid_count, n), slice(0, rigid_count)),
              ('EL_EL', slice(rigid_count, n), slice(rigid_count, n)),
              ('RB_CONTROL', slice(0, rigid_count), slice(n, n+1)),
              ('EL_CONTROL', slice(rigid_count, n), slice(n, n+1))]
    indices = np.arange(len(k)) if indices is None else np.asarray(indices)
    weights = frequency_weights(k, settings['frequency_weighting'])[indices]
    weights /= weights.sum()
    summary, points = [], []
    for name, rows, columns in blocks:
        for part in ('real', 'imag'):
            target = getattr(native[:, rows, columns], part)
            residual = getattr(fitted[:, rows, columns], part)-target
            norms = np.linalg.norm(target, axis=(1, 2))
            errors = np.linalg.norm(residual, axis=(1, 2))
            scale = float(norms.max())
            if scale == 0:
                passed = bool(np.all(errors[indices] <= 1e-12))
                rms = maximum = 0. if passed else float('inf')
                kind = 'ZERO_BLOCK_ABSOLUTE_AUDIT'
            else:
                rms = float(np.sqrt(np.sum(weights*errors[indices]**2)
                                    /np.sum(weights*norms[indices]**2)))
                maximum = float(np.max(errors[indices]/np.maximum(norms[indices], scale*1e-8)))
                passed = maximum <= settings['point_tolerance'] and (
                    phase == 'holdout' or rms <= settings['rms_tolerance'])
                kind = 'NONZERO_BLOCK'
            summary.append(dict(phase=phase, block=name, part=part, normalized_rms=rms,
                maximum_relative_error=maximum, maximum_absolute_error=float(errors[indices].max()),
                denominator_floor=scale*1e-8, audit_type=kind, status='PASS' if passed else 'FAIL'))
            for i in indices:
                points.append(dict(phase=phase, block=name, part=part, frequency_index=int(i+1),
                    reduced_frequency=float(k[i]), native_norm=float(norms[i]),
                    absolute_error=float(errors[i]), relative_error=float(errors[i]/max(norms[i], scale*1e-8, 1e-30))))
    return summary, points


def realize(mass, damping, stiffness, coefficients, beta, pressure, tau, parameters):
    """States: eta, eta_dot, force-lags, delta, delta_dot. No input derivatives."""
    if isinstance(coefficients, dict):
        return realize_blocks(mass, damping, stiffness, coefficients, pressure, tau, parameters)
    n, r = len(mass), len(beta)
    if coefficients.shape != (3+r, n, n+1) or tau <= 0 or pressure <= 0:
        raise ValueError('Incompatible ASE realization dimensions or flight reference.')
    a0, a1, a2 = coefficients[:3]
    effective_mass = mass-pressure*tau*tau*a2[:, :n]
    total = 2*n+n*r+2
    a, b = np.zeros((total, total)), np.zeros((total, 1))
    eta, velocity = slice(0, n), slice(n, 2*n)
    position, rate = total-2, total-1
    omega, zeta, gain = (parameters[k] for k in ('omega_rad_s', 'damping_ratio', 'dc_gain'))
    rhs, input_rhs = np.zeros((n, total)), np.zeros((n, 1))
    a[eta, velocity] = np.eye(n)
    rhs[:, eta] = -stiffness+pressure*a0[:, :n]
    rhs[:, velocity] = -damping+pressure*tau*a1[:, :n]
    rhs[:, position] = pressure*(a0[:, n]-tau*tau*a2[:, n]*omega**2)
    rhs[:, rate] = pressure*(tau*a1[:, n]-tau*tau*a2[:, n]*2*zeta*omega)
    input_rhs[:, 0] = pressure*tau*tau*a2[:, n]*gain*omega**2
    for i, root in enumerate(beta):
        lag = slice(2*n+i*n, 2*n+(i+1)*n)
        rhs[:, lag] = pressure*np.eye(n)
        a[lag, lag] = -root/tau*np.eye(n)
        a[lag, velocity] = coefficients[3+i, :, :n]
        a[lag, rate] = coefficients[3+i, :, n]
    condition = float(np.linalg.cond(effective_mass))
    solved = solve(effective_mass, np.column_stack([rhs, input_rhs]), assume_a='gen')
    residual = float(np.linalg.norm(effective_mass@solved-np.column_stack([rhs, input_rhs]))
                     /max(np.linalg.norm(np.column_stack([rhs, input_rhs])), 1e-30))
    a[velocity], b[velocity] = solved[:, :total], solved[:, total:]
    a[position, rate] = 1.
    a[rate, position], a[rate, rate] = -omega**2, -2*zeta*omega
    b[rate, 0] = gain*omega**2
    return a, b, effective_mass, dict(condition_number=condition, linear_solve_relative_residual=residual)


def realize_blocks(mass, damping, stiffness, model, pressure, tau, parameters):
    """Disjoint force-lag groups; retain every active force row without compression."""
    from Nastran.weighted_roger import state_count

    n, total = len(mass), int(state_count(model))
    a0, a1, a2 = model['polynomial']
    effective = mass-pressure*tau*tau*a2[:, :n]
    a, b = np.zeros((total, total)), np.zeros((total, 1))
    rhs, input_rhs = np.zeros((n, total)), np.zeros((n, 1))
    position, rate = total-2, total-1
    omega, zeta, gain = (parameters[key] for key in ('omega_rad_s', 'damping_ratio', 'dc_gain'))
    a[:n, n:2*n] = np.eye(n)
    rhs[:, :n] = -stiffness+pressure*a0[:, :n]
    rhs[:, n:2*n] = -damping+pressure*tau*a1[:, :n]
    rhs[:, position] = pressure*(a0[:, n]-tau*tau*a2[:, n]*omega**2)
    rhs[:, rate] = pressure*(tau*a1[:, n]-tau*tau*a2[:, n]*2*zeta*omega)
    input_rhs[:, 0] = pressure*tau*tau*a2[:, n]*gain*omega**2
    cursor = 2*n
    for group in model['groups']:
        rows = np.flatnonzero(group['mask'].any(axis=1))
        for index, root in enumerate(group['beta']):
            lag = np.arange(cursor, cursor+len(rows))
            rhs[rows, lag] = pressure
            a[lag, lag] = -root/tau
            a[lag, n:2*n] = group['coeff'][3+index, rows, :n]
            a[lag, rate] = group['coeff'][3+index, rows, n]
            cursor += len(rows)
    if cursor != total-2 or tau <= 0 or pressure <= 0:
        raise ValueError('Invalid block Roger realization dimensions/flight reference.')
    combined = np.column_stack([rhs, input_rhs])
    solved = solve(effective, combined, assume_a='gen')
    a[n:2*n], b[n:2*n] = solved[:, :total], solved[:, total:]
    a[position, rate] = 1.
    a[rate, position], a[rate, rate] = -omega**2, -2*zeta*omega
    b[rate, 0] = gain*omega**2
    return a, b, effective, dict(condition_number=float(np.linalg.cond(effective)),
        linear_solve_relative_residual=float(np.linalg.norm(effective@solved-combined)/max(np.linalg.norm(combined), 1e-30)))
