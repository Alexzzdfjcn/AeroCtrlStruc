"""Training-only weighted variable projection and disjoint Roger blocks."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from Nastran.rfa_conversion import roger_basis, residual_audit


PROFILES = ('uniform', 'low_frequency', 'residual_adaptive')
LAYOUTS = ('A', 'B', 'C')


def weighted_settings(raw):
    result = dict(low_frequency_cutoff=.1, low_frequency_amplitude=4.,
        adaptive_log_width=.6, weight_cap=5., slope_weight=1.,
        physical_block_weights=[1., 1., 1.])
    if set(raw)-set(result):
        raise ValueError('Unknown weighted Roger settings.')
    result.update(raw)
    for key, value in result.items():
        values = np.asarray(value, float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'{key} must be positive and finite.')
    if len(result['physical_block_weights']) != 3 or result['weight_cap'] < 1:
        raise ValueError('Three physical block weights and weight_cap >= 1 required.')
    return result


def masks(n, rigid=6):
    r = min(rigid, n)
    atoms = {}
    for name, rows, columns in [('RR', slice(0, r), slice(0, r)),
            ('RE', slice(0, r), slice(r, n)), ('ER', slice(r, n), slice(0, r)),
            ('EE', slice(r, n), slice(r, n)), ('RC', slice(0, r), slice(n, n+1)),
            ('EC', slice(r, n), slice(n, n+1))]:
        mask = np.zeros((n, n+1), bool)
        mask[rows, columns] = True
        if mask.any():
            atoms[name] = mask
    return atoms


def layout_masks(n, layout):
    a = masks(n)
    combine = lambda names: np.logical_or.reduce([a[name] for name in names if name in a])
    if layout == 'A':
        return [('SHARED', combine(a))]
    if layout == 'B':
        return [('HH', combine(('RR', 'RE', 'ER', 'EE'))), ('CONTROL', combine(('RC', 'EC')))]
    if layout == 'C':
        return [('EL_EL', combine(('EE',))), ('REMAINING_HH', combine(('RR', 'RE', 'ER'))),
                ('CONTROL', combine(('RC', 'EC')))]
    raise ValueError('Unknown Roger layout.')


def slope_edges(k, roles, cutoff, phase):
    roles = np.asarray(roles)
    eligible = np.flatnonzero(np.asarray(k)[1:] <= cutoff)
    if phase == 'TRAINING':
        return np.array([i for i in eligible if roles[i] == roles[i+1] == 'TRAIN'], int)
    if phase == 'OLD_HOLDOUT':
        return np.array([i for i in eligible if 'OLD_HOLDOUT' in roles[i:i+2]], int)
    if phase == 'NEW_BLIND':
        return np.array([i for i in eligible if 'NEW_BLIND' in roles[i:i+2]], int)
    return eligible


def frequency_profile(k, profile, settings, residual=None):
    k = np.asarray(k, float)
    if profile == 'uniform':
        raw = np.ones(len(k))
    elif profile == 'low_frequency':
        raw = 1+settings['low_frequency_amplitude']/(1+(k/settings['low_frequency_cutoff'])**2)
    elif profile == 'residual_adaptive':
        residual = np.asarray(residual, float)
        if residual.shape != k.shape or not np.isfinite(residual).all() or np.any(residual < 0):
            raise ValueError('Adaptive weights require finite training residuals only.')
        distance = (np.log(k)[:, None]-np.log(k)[None, :])/settings['adaptive_log_width']
        kernel = np.exp(-.5*distance**2)
        smooth = kernel@residual/kernel.sum(axis=1)
        denominator = max(float(np.percentile(smooth, 95)), 1e-30)
        raw = 1+(settings['weight_cap']-1)*smooth/denominator
        raw = np.clip(raw, 1., settings['weight_cap'])
    else:
        raise ValueError('Unknown frequency profile.')
    return raw/raw.sum(), raw


def physical_masks(n):
    a = masks(n)
    hh = np.zeros((n, n+1), bool)
    hh[:, :n] = True
    control = ~hh
    return dict(HH=hh, CONTROL=control, CROSS=a.get('RE', hh & False) | a.get('ER', hh & False))


def fixed_scales(k, samples, indices, edges):
    """All normalizations are computed from TRAIN values/edges, never tests."""
    q = np.asarray(samples)[indices]
    slopes = (samples[edges+1]-samples[edges])/np.diff(k)[edges, None, None]
    scales = {}
    groups = physical_masks(samples.shape[1])
    atoms = masks(samples.shape[1])
    slope_groups = dict(HH=groups['HH'], EL_CONTROL=atoms.get('EC', groups['CONTROL']),
                        RE=atoms.get('RE', groups['HH'] & False), ER=atoms.get('ER', groups['HH'] & False))
    for kind, values, selections in [('VALUE', q, groups), ('SLOPE', slopes, slope_groups)]:
        for name, mask in selections.items():
            norms = [float(np.sqrt(np.mean(np.sum(getattr(values, part)[:, mask]**2, axis=1))))
                     for part in ('real', 'imag')]
            floor = max(max(norms)*1e-12, 1e-30)
            for part, value in zip(('real', 'imag'), norms):
                scales[(kind, name, part)] = max(value, floor)
    return scales


def training_residual(k, samples, prediction, indices, scales, settings):
    # Only selected TRAIN rows are inspected, even if a full native array is supplied.
    error = prediction[indices]-samples[indices]
    value = np.zeros(len(indices))
    for (name, mask), weight in zip(physical_masks(samples.shape[1]).items(), settings['physical_block_weights']):
        for part in ('real', 'imag'):
            value += weight*np.sum(getattr(error, part)[:, mask]**2, axis=1)/scales[('VALUE', name, part)]**2
    return np.sqrt(value)


class WeightedProjection:
    """Atomic masks give each entry the exact combined value/slope objective.

    CROSS deliberately overlaps HH in the objective, not in matrix assembly.
    A frequency-space covariance keeps nonlinear optimization inexpensive.
    """
    def __init__(self, k, samples, indices, edges, weights, scales, settings, conversion, mask):
        self.k = np.asarray(k)[indices]
        self.edge_k = np.asarray(k)[edges]
        self.edge_next = np.asarray(k)[edges+1]
        self.settings = conversion
        self.n = samples.shape[1]
        self.blocks = []
        groups = physical_masks(self.n)
        sw = settings['slope_weight']
        for name, atom in masks(self.n).items():
            selected = atom & mask
            if not selected.any():
                continue
            value_factor, slope_factor = [], []
            for part in ('real', 'imag'):
                priority = sum(weight/scales[('VALUE', label, part)]**2
                    for (label, selection), weight in zip(groups.items(), settings['physical_block_weights'])
                    if np.any(selected & selection))
                slope_names = (['HH'] if name in ('RR', 'RE', 'ER', 'EE') else [])
                slope_names += ['EL_CONTROL'] if name == 'EC' else [name] if name in ('RE', 'ER') else []
                slope_priority = sum(sw/scales[('SLOPE', label, part)]**2 for label in slope_names)
                value_factor.append(np.sqrt(weights*priority))
                slope_factor.append(np.full(len(edges), np.sqrt(slope_priority/max(len(edges), 1))))
            q = samples[indices][:, selected]
            dq = (samples[edges+1][:, selected]-samples[edges][:, selected])/(self.edge_next-self.edge_k)[:, None]
            values = np.vstack([q.real*value_factor[0][:, None], q.imag*value_factor[1][:, None],
                                dq.real*slope_factor[0][:, None], dq.imag*slope_factor[1][:, None]])
            self.blocks.append(dict(name=name, mask=selected, value_factors=value_factor,
                slope_factors=slope_factor, values=values, covariance=values@values.T))

    def design(self, beta, block):
        basis = roger_basis(self.k, beta)
        slope = (roger_basis(self.edge_next, beta)-roger_basis(self.edge_k, beta))/(self.edge_next-self.edge_k)[:, None]
        v, d = block['value_factors'], block['slope_factors']
        matrix = np.vstack([basis.real*v[0][:, None], basis.imag*v[1][:, None],
                            slope.real*d[0][:, None], slope.imag*d[1][:, None]])
        scaling = np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)
        u, singular, vh = linalg.svd(matrix/scaling, full_matrices=False)
        rank = int(np.sum(singular > singular[0]*1e-12))
        return u, singular, vh, scaling, rank, float(singular[0]/singular[-1])

    def objective(self, log_beta):
        value = 0.
        for block in self.blocks:
            u, _, _, _, rank, condition = self.design(np.exp(log_beta), block)
            if rank != 3+len(log_beta) or condition > self.settings['basis_condition_limit']:
                return 1e6+min(condition, 1e12)*1e-6
            cov = block['covariance']
            value += max(0., float(np.trace(cov)-np.trace(u.T@cov@u)))
        return value

    def fit(self, beta):
        coeff, info = np.zeros((3+len(beta), self.n, self.n+1)), []
        for block in self.blocks:
            u, singular, vh, scale, rank, condition = self.design(beta, block)
            if rank != 3+len(beta) or condition > self.settings['basis_condition_limit']:
                raise ValueError('Rank-deficient/ill-conditioned weighted Roger basis.')
            solution = (vh.T@((u.T@block['values'])/singular[:, None]))/scale[:, None]
            coeff[:, block['mask']] = solution
            info.append(dict(atom=block['name'], scaled_condition=condition, rank=rank))
        return coeff, info


def assemble(groups):
    n = groups[0]['coeff'].shape[1]
    polynomial = np.zeros((3, n, n+1))
    coverage = np.zeros((n, n+1), int)
    for group in groups:
        coverage += group['mask']
        polynomial += group['coeff'][:3]
        if np.any(group['coeff'][:, ~group['mask']]):
            raise ValueError('Coefficients outside the assigned disjoint mask.')
    if not np.all(coverage == 1):
        raise ValueError('Roger groups must cover the full matrix exactly once.')
    return dict(polynomial=polynomial, groups=groups)


def state_count(model):
    n = model['polynomial'].shape[1]
    return 2*n+2+sum(len(g['beta'])*np.any(g['mask'], axis=1).sum() for g in model['groups'])


def slope_audit(k, native, fitted, roles, cutoff, conversion, phase):
    edges = slope_edges(k, roles, cutoff, phase)
    if not len(edges):
        return [dict(phase=phase, block='LOW_FREQUENCY_SLOPES', status='NOT_APPLICABLE',
                     reason='No adjacent low-frequency intervals for this test role.')], []
    all_edges = slope_edges(k, roles, cutoff, 'ALL')
    slope = lambda q: (q[all_edges+1]-q[all_edges])/np.diff(k)[all_edges, None, None]
    selected = np.flatnonzero(np.isin(all_edges, edges))
    summary, rows = residual_audit(np.sqrt(k[all_edges]*k[all_edges+1]), slope(native), slope(fitted),
                                    conversion, indices=selected, label=phase)
    names = {'HH', 'EL_CONTROL', 'RB_EL', 'EL_RB'}
    summary = [r for r in summary if r['block'] in names]
    rows = [r for r in rows if r['block'] in names]
    for row in rows:
        edge = all_edges[row['frequency_index']-1]
        row.update(k_left=float(k[edge]), k_right=float(k[edge+1]), derivative='dQ/dk',
                   native_slope_norm=row['native_norm'])
    return summary, rows
