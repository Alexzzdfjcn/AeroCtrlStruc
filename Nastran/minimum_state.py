"""Karpel MS: A0+A1*p+A2*p**2+D*(pI+diag(beta))**-1*E*p.

One scalar aerodynamic state per denominator, not one full force vector.
The alternating two linear problems follow NASA TP-2776, section 4.3.3.
"""

import numpy as np
from scipy import linalg
from scipy.optimize import minimize

from Nastran.ase_state_space import require
from Nastran.roger_rfa import frequency_weights


def evaluate(model, p):
    p = np.atleast_1d(p).astype(complex)
    polynomial = model['polynomial']
    result = np.einsum('ij,jab->iab', np.column_stack([np.ones(len(p)), p, p*p]), polynomial)
    return result + np.einsum('al,kl,lb->kab', model['D'],
        p[:, None]/(p[:, None]+model['beta']), model['E'])


def scaled_solve(matrix, rhs):
    scale = np.maximum(np.linalg.norm(matrix, axis=0), np.finfo(float).tiny)
    u, singular, vh = linalg.svd(matrix/scale, full_matrices=False)
    rank = np.count_nonzero(singular > singular[0]*1e-12)
    condition = singular[0]/singular[-1] if singular[-1] > 0 else np.inf
    require(rank == matrix.shape[1], 'Minimum-state linear problem is rank deficient.')
    answer = (vh.T@((u.T@rhs)/singular[:, None]))/scale[:, None]
    return answer, float(condition)


class MinimumStateFit:
    def __init__(self, k, samples, indices, settings):
        self.k = np.asarray(k)[indices].copy()
        self.settings = settings
        self.n = samples.shape[1]
        require(not settings['mode_weights'], 'MS uses the frozen equal modal weighting, not new mode priorities.')
        q = np.asarray(samples)[indices].copy()
        require(q.shape[2] == self.n+1 and np.isfinite(q).all(), 'Joint EE/elevator data required.')
        weights = frequency_weights(k, settings['frequency_weighting'])[indices]
        weights /= weights.sum()
        p = 1j*self.k
        poly = np.column_stack([np.ones(len(p)), p, p*p])
        self.blocks = []
        for bi, columns in enumerate((slice(0, self.n), slice(self.n, self.n+1))):
            data = q[:, :, columns]
            norms = np.array([np.linalg.norm(np.sqrt(weights)[:, None, None]*getattr(data, part))
                              for part in ('real', 'imag')])
            norms = np.maximum(norms, max(norms.max()*1e-12, np.finfo(float).tiny))
            factors = (np.sqrt(weights)[:, None]*np.sqrt(settings['block_weights'][bi])
                       *np.sqrt([settings['real_weight'], settings['imaginary_weight']])[None, :]/norms)
            design = np.vstack([poly.real*factors[:, 0, None], poly.imag*factors[:, 1, None]])
            orthogonal = linalg.qr(design, mode='economic')[0]
            y = np.concatenate([data.real*factors[:, 0, None, None],
                                data.imag*factors[:, 1, None, None]], axis=0)
            projected = y-np.einsum('tl,lab->tab', orthogonal, np.einsum('tl,tab->lab', orthogonal, y))
            self.blocks.append(dict(columns=columns, q=data, factors=factors, design=design,
                orthogonal=orthogonal, y=y, projected=projected, normalization=norms))
        initial = np.column_stack([b['projected'].transpose(1, 0, 2).reshape(self.n, -1) for b in self.blocks])
        self.initial_D = linalg.svd(initial, full_matrices=False)[0]
        self.projected_singular = linalg.svdvals(initial)

    def capacity_audit(self, count):
        # After projecting out the free polynomial, every MS response has output
        # span contained in D. Eckart--Young gives a necessary training bound.
        lower = float(np.sum(self.projected_singular[count:]**2))
        limit = ((self.settings['real_weight']+self.settings['imaginary_weight'])*
                 sum(self.settings['block_weights'])*self.settings['rms_tolerance']**2)
        return dict(aerodynamic_state_count=count, training_objective_lower_bound=lower,
            necessary_objective_limit=limit, can_meet_all_training_rms=lower <= limit,
            necessary_output_rank=next(i for i in range(self.n+1)
                if np.sum(self.projected_singular[i:]**2) <= limit),
            scope='TRAIN_ONLY; SHARED_D_OUTPUT_SPAN; NECESSARY_NOT_SUFFICIENT')

    def lag_design(self, beta, block):
        p = 1j*self.k
        lag = p[:, None]/(p[:, None]+beta)
        f = block['factors']
        design = np.vstack([lag.real*f[:, 0, None], lag.imag*f[:, 1, None]])
        u = block['orthogonal']
        return design-u@(u.T@design)

    def solve_e(self, beta, d):
        e = np.zeros((len(beta), self.n+1))
        conditions = []
        for block in self.blocks:
            basis = self.lag_design(beta, block)
            design = np.einsum('tl,al->tal', basis, d).reshape(-1, len(beta))
            rhs = block['projected'].reshape(len(design), -1)
            e[:, block['columns']], condition = scaled_solve(design, rhs)
            conditions.append(condition)
        return e, conditions

    def objective(self, beta, d, e):
        value = 0.
        for block in self.blocks:
            residual = block['projected']-np.einsum('tl,al,lb->tab',
                self.lag_design(beta, block), d, e[:, block['columns']])
            value += np.linalg.norm(residual)**2
        return float(value)

    def alternate(self, beta, d, iterations):
        conditions = []
        previous = np.inf
        for _ in range(iterations):
            e, condition = self.solve_e(beta, d)
            conditions += condition
            designs, values = [], []
            for block in self.blocks:
                design = np.einsum('tl,lb->tbl', self.lag_design(beta, block), e[:, block['columns']])
                designs.append(design.reshape(-1, len(beta)))
                values.append(block['projected'].transpose(0, 2, 1).reshape(-1, self.n))
            solution, condition = scaled_solve(np.vstack(designs), np.vstack(values))
            conditions.append(condition)
            d = solution.T
            scale = np.linalg.norm(d, axis=0)
            require(np.all(scale > 1e-14), 'Vanishing MS residue factor.')
            d /= scale
            e *= scale[:, None]
            value = self.objective(beta, d, e)
            if abs(previous-value) <= 1e-10*max(value, 1e-12):
                break
            previous = value
        e, condition = self.solve_e(beta, d)
        conditions += condition
        polynomial = np.zeros((3, self.n, self.n+1))
        raw_lag = (1j*self.k[:, None])/(1j*self.k[:, None]+beta)
        for block in self.blocks:
            residual = block['q']-np.einsum('tl,al,lb->tab', raw_lag, d, e[:, block['columns']])
            factors = block['factors']
            rhs = np.concatenate([residual.real*factors[:, 0, None, None],
                                  residual.imag*factors[:, 1, None, None]], axis=0)
            answer, condition = scaled_solve(block['design'], rhs.reshape(len(rhs), -1))
            polynomial[:, :, block['columns']] = answer.reshape(3, *residual.shape[1:])
            conditions.append(condition)
        return dict(polynomial=polynomial, D=d, E=e, beta=beta.copy()), dict(
            objective=self.objective(beta, d, e), condition_number=max(conditions))

    def optimize(self, count):
        require(count <= self.n, 'MS aerodynamic order exceeds the output dimension.')
        low, high = .1*self.k[0], 10*self.k[-1]
        seeds = [np.geomspace(self.k[0], self.k[-1], count),
                 np.geomspace(.5*self.k[0], 2*self.k[-1], count),
                 np.geomspace(2*self.k[0], 4*self.k[-1], count)]
        candidates, history = [], []
        for si, beta in enumerate(seeds):
            d = self.initial_D[:, :count].copy()
            calls, iterations = 0, 0
            best = None
            try:
                model, audit = self.alternate(beta, d, 30)
                best = (audit['objective'], model, audit)
                for cycle in range(5):
                    d = model['D'].copy()
                    def objective(x):
                        nonlocal calls
                        if calls >= self.settings['optimizer_max_evaluations']:
                            raise StopIteration('MS root objective budget exhausted.')
                        calls += 1
                        values = np.exp(x)
                        try:
                            ee, conditions = self.solve_e(values, d)
                            if max(conditions) > self.settings['basis_condition_limit']:
                                return 1e6
                            return self.objective(values, d, ee)
                        except ValueError:
                            return 1e6
                    answer = minimize(objective, np.log(model['beta']), method='SLSQP',
                        bounds=[(np.log(low), np.log(high))]*count,
                        constraints=[dict(type='ineq', fun=lambda x: np.diff(x)-np.log(1.05))],
                        options=dict(maxiter=min(20, self.settings['optimizer_max_iterations']-iterations),
                                     ftol=1e-10))
                    iterations += answer.nit
                    beta = np.exp(answer.x)
                    require(np.all(np.diff(beta) >= .05*beta[:-1]*(1-1e-7)), 'Denominator spacing violated.')
                    model, audit = self.alternate(beta, d, 30)
                    if audit['objective'] < best[0] and audit['condition_number'] <= self.settings['basis_condition_limit']:
                        best = audit['objective'], model, audit
                    history.append(dict(root_count=count, start=si+1, cycle=cycle+1, evaluations=calls,
                        iterations=iterations, objective=audit['objective'], condition_number=audit['condition_number'],
                        optimizer_success=answer.success, message=str(answer.message)))
                    if iterations >= self.settings['optimizer_max_iterations'] or calls >= self.settings['optimizer_max_evaluations']:
                        break
                require(best[2]['condition_number'] <= self.settings['basis_condition_limit'], 'MS condition limit exceeded.')
                candidates.append(best)
            except (ValueError, StopIteration) as error:
                history.append(dict(root_count=count, start=si+1, message=str(error), status='STOPPED'))
                if best is not None and best[2]['condition_number'] <= self.settings['basis_condition_limit']:
                    candidates.append(best)
        require(bool(candidates), 'No feasible MS candidate within the finite optimization budget.')
        _, model, audit = min(candidates, key=lambda x: x[0])
        return model, audit, history


def realize(mass, damping, stiffness, model, pressure, tau, actuator):
    n, r = len(mass), len(model['beta'])
    require(model['D'].shape == (n, r) and model['E'].shape == (r, n+1), 'MS coordinate shape mismatch.')
    a0, a1, a2 = model['polynomial']
    effective = mass-pressure*tau*tau*a2[:, :n]
    total = 2*n+r+2
    a, b = np.zeros((total, total)), np.zeros((total, 1))
    omega, zeta, gain = (actuator[key] for key in ('omega_rad_s', 'damping_ratio', 'dc_gain'))
    rhs = np.zeros((n, total+1))
    rhs[:, :n] = -stiffness+pressure*a0[:, :n]
    rhs[:, n:2*n] = -damping+pressure*tau*a1[:, :n]
    rhs[:, 2*n:2*n+r] = pressure*model['D']
    rhs[:, -3] = pressure*(a0[:, n]-tau*tau*a2[:, n]*omega**2)
    rhs[:, -2] = pressure*(tau*a1[:, n]-tau*tau*a2[:, n]*2*zeta*omega)
    rhs[:, -1] = pressure*tau*tau*a2[:, n]*gain*omega**2
    condition = float(np.linalg.cond(effective))
    require(condition <= 1e8, 'Effective mass condition exceeds 1e8.')
    solved = linalg.solve(effective, rhs)
    a[n:2*n], b[n:2*n] = solved[:, :total], solved[:, total:]
    a[:n, n:2*n] = np.eye(n)
    a[2*n:2*n+r, 2*n:2*n+r] = -np.diag(model['beta'])/tau
    a[2*n:2*n+r, n:2*n] = model['E'][:, :n]
    a[2*n:2*n+r, -1] = model['E'][:, n]
    a[-2, -1] = 1.
    a[-1, -2], a[-1, -1], b[-1, 0] = -omega**2, -2*zeta*omega, gain*omega**2
    return a, b, effective, dict(condition_number=condition,
        linear_solve_relative_residual=float(np.linalg.norm(effective@solved-rhs)/max(np.linalg.norm(rhs), 1e-30)))


def realization_closure(a, b, effective, mass, damping, stiffness, model, waves, pressure, tau, actuator):
    n, r = len(mass), len(model['beta'])
    lag = slice(2*n, 2*n+r)
    omega, zeta, gain = (actuator[key] for key in ('omega_rad_s', 'damping_ratio', 'dc_gain'))
    control_a2 = effective@b[n:2*n, 0]/(pressure*tau*tau*gain*omega**2)
    rows = []
    for wave in waves:
        s = 1j*wave/tau
        h = linalg.solve(s*np.eye(r)-a[lag, lag], s*a[lag, n:2*n])
        operator = effective@(s*s*np.eye(n)-a[n:2*n, :n]-s*a[n:2*n, n:2*n]-a[n:2*n, lag]@h)
        qe = (s*s*mass+s*damping+stiffness-operator)/pressure
        hc = linalg.solve(s*np.eye(r)-a[lag, lag], s*a[lag, -1])
        qc = effective@(a[n:2*n, -2]+s*a[n:2*n, -1]+a[n:2*n, lag]@hc)/pressure
        qc += tau*tau*control_a2*(s*s+2*zeta*omega*s+omega**2)
        exact = evaluate(model, [1j*wave])[0]
        errors = [np.linalg.norm(qe-exact[:, :n])/max(np.linalg.norm(exact[:, :n]), 1e-30),
                  np.linalg.norm(qc-exact[:, n])/max(np.linalg.norm(exact[:, n]), 1e-30)]
        actual = linalg.solve(s*np.eye(len(a))-a, b)
        ga = gain*omega**2/(s*s+2*zeta*omega*s+omega**2)
        direct = linalg.solve(s*s*mass+s*damping+stiffness-pressure*exact[:, :n], pressure*exact[:, n:n+1]*ga)
        errors += [np.linalg.norm(actual[:n]-direct)/max(np.linalg.norm(direct), 1e-30),
                   abs(actual[-2, 0]-ga)/max(abs(ga), 1e-30)]
        rows.append(dict(k=float(wave), structure_recovery_error=float(errors[0]),
            control_recovery_error=float(errors[1]), command_modal_error=float(errors[2]),
            actuator_response_error=float(errors[3]), status='PASS' if max(errors) <= 1e-8 else 'FAIL'))
    return rows
