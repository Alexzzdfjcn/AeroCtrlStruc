"""Read-only comparison of time-unit-scaled SOL145 and the Ma4 ASE candidate."""

from __future__ import annotations

import json
import math
import shutil
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.optimize import linear_sum_assignment
from scipy.io import savemat

from Nastran import ase_ma4_1g_pole_repair as repair
from Nastran import ase_ma4_1g_state as state
from Nastran import ase_ma4_1g_trim as trim_task
from Nastran import ase_single_point_interface as audit
from Nastran import ase_time_scaled_validation as task
from Nastran import current_flutter as native
from Nastran.ase_actuator import read_matrices
from Nastran.ase_single_point_resolution import preserve_snapshot
from Nastran.ase_validation import printed_precision
from Nastran.ase_state_space import system_eigensystem
from Nastran.flutter_search import read_f06_roots, read_pk_modal_vectors_f06, root_classification
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.flutter_speed import align_basis, read_native_basis
from Nastran.rfa_conversion import conversion_settings, realization_closure, residual_audit
from Nastran.roger_rfa import evaluate, low_frequency_constraints, realize
from Nastran.structure_native import native_mass_properties_f06


def to_si(root, scale=task.SCALE):
    """Convert reported dimensional values; dimensionless damping/k remain untouched."""
    row = dict(root)
    for key in ('eigenvalue_real', 'eigenvalue_imag', 'frequency_hz', 'velocity_m_s'):
        if key in row and row[key] is not None:
            row[key] = float(row[key])/scale
    if 'dynamic_pressure_pa' in row:
        row['dynamic_pressure_pa'] = float(row['dynamic_pressure_pa'])/scale**2
    return row


def native_roots(directory, transform, mass):
    f06 = directory/'main_sol145.f06'
    point = {1: dict(mach=4., velocity_m_s=1207.2228*task.SCALE,
                     density_kg_m3=.01801, dynamic_pressure_pa=13123.768934*task.SCALE**2)}
    rows = read_f06_roots(f06, .01801, points=point)
    vectors = [v for v in read_pk_modal_vectors_f06(f06) if v['subcase'] == 1]
    repair.require(len(rows) == len(vectors) == 50, 'Time-scaled PK summary or modal-vector count is not 50.')
    costs = np.array([[abs(complex(row['eigenvalue_real'], abs(row['eigenvalue_imag']))-v['eigenvalue'])
                       for v in vectors] for row in rows])
    result = []
    for i, j in zip(*linear_sum_assignment(costs)):
        original = rows[i]
        root = to_si(original)
        pole = complex(original['eigenvalue_real'], abs(original['eigenvalue_imag']))
        repair.require(costs[i, j] <= max(.001, .001*abs(pole)), 'Native root/vector mismatch.')
        coordinate = transform@vectors[j]['coordinates']
        repair.require(coordinate.shape == (50,) and np.isfinite(coordinate).all(), 'Invalid modal vector.')
        weighted = np.sqrt(np.diag(mass))*coordinate
        repair.require(np.linalg.norm(weighted) > 0, 'Zero modal vector.')
        weighted /= np.linalg.norm(weighted)
        rb = float(np.sum(abs(weighted[:6])**2))
        root.update(coordinates=coordinate, matching_vector=weighted, P_RB=rb, P_EL=1-rb,
                    root_class=root_classification(1-rb, root['root_type'] == 'oscillatory'),
                    summary_origin='FLUTTER_SUMMARY', vector_origin='NATIVE_F06_ALIGNED_TO_ORIGINAL_BASIS',
                    print_uncertainty_real_per_s=(abs(pole.real-vectors[j]['eigenvalue'].real)
                        +printed_precision(vectors[j]['eigenvalue_tokens'][0]))/task.SCALE,
                    print_uncertainty_imag_per_s=(abs(pole.imag-vectors[j]['eigenvalue'].imag)
                        +printed_precision(vectors[j]['eigenvalue_tokens'][1]))/task.SCALE)
        result.append(root)
    for i, extra in enumerate(native.remaining_real_roots(f06, point, .01801), 1):
        result.append(dict(subcase=1, branch=f'LESS_{i}', root_type='real',
            root_class='UNCLASSIFIED_REAL', eigenvalue_real=extra['sigma']/task.SCALE,
            eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None,
            summary_origin='LESS_CRITICAL_REAL_ROOTS', vector_origin='NOT_REPORTED'))
    repair.require(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in result) == 100,
                   'Time-scaled native output does not account for 100 structural poles.')
    return result


def physical_vectors(directory, source_basis, roots, sol103_from_aero):
    """Compare native physical OP2 shapes with converted native modal coordinates."""
    projector = audit.modal_projector(source_basis)
    output = audit._op2(directory/'main_sol145.op2', ['eigenvectors'])
    tables = [x for x in output.eigenvectors.values() if np.iscomplexobj(x.data) and x.isubcase == 1]
    repair.require(len(tables) == 1, 'Native physical PK eigenvectors are missing.')
    table = tables[0]
    actual = [i for i, omega in enumerate(table.eigis) if abs(omega)/task.SCALE > 1e-6]
    oscillatory = [r for r in roots if r['root_type'] == 'oscillatory']
    repair.require(len(actual) == len(oscillatory) and len(actual) > 0, 'Physical and summary root counts differ.')
    costs = np.array([[abs(complex(table.eigrs[i], abs(table.eigis[i]))/task.SCALE
                           -complex(r['eigenvalue_real'], abs(r['eigenvalue_imag'])))
                       for r in oscillatory] for i in actual])
    node = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    repair.require(all(n in node for n, _ in projector.dofs), 'Native physical vector lacks required GRID.')
    rows = []
    for a, b in zip(*linear_sum_assignment(costs)):
        i, root = actual[a], oscillatory[b]
        pole = complex(root['eigenvalue_real'], abs(root['eigenvalue_imag']))
        repair.require(costs[a, b] <= max(1e-5, .001*abs(pole)), 'OP2 and F06 root values differ.')
        shape = np.array([table.data[i, node[n], c] for n, c in projector.dofs])
        if table.eigis[i] < 0:
            shape = shape.conjugate()
        residual, mac = audit.root_vector_comparison(projector, shape, sol103_from_aero@root['coordinates'])
        rows.append(dict(branch=root['branch'], eigenvalue_real_per_s=pole.real,
            eigenvalue_imag_per_s=pole.imag, modal_projection_residual=residual, modal_coordinate_mac=mac,
            status='PASS' if residual <= 1e-3 and mac >= .9999 else 'FAIL'))
    return rows


def compare(roots, data, params):
    numerical, _, _, _ = system_eigensystem(data['A'], data['mass'], data['stiffness'], params)
    for root in roots:
        root.pop('aligned_root_subspace', None)
        root.pop('reconstruction_verified', None)
    subspace = repair.native_real_subspace_diagnostic(roots, data, enable_reconstruction=True)
    matching, additional, passed = state.compare_with_near_zero_groups(roots, numerical, data['mass'])
    return matching, additional, subspace, passed, numerical


def low_frequency_force_residuals(roots, k, qhh, mass, stiffness, pressure, tau):
    """Resolve small-root force balance without normalizing by the elastic block norm."""
    k = np.asarray(k)
    real = CubicSpline(k, qhh.real, axis=0, bc_type='natural')
    damping = CubicSpline(k, qhh.imag/k[:, None, None], axis=0, bc_type='natural')
    rows = []
    for root in roots:
        if root['root_type'] != 'oscillatory' or 'coordinates' not in root:
            continue
        pole = complex(root['eigenvalue_real'], abs(root['eigenvalue_imag']))
        if abs(pole) > .01:
            continue
        wave = abs(pole.imag)*tau
        repair.require(k[0] <= wave <= k[-1], 'Low-frequency root lies outside the native k table.')
        vector = root['coordinates']/np.linalg.norm(root['coordinates'])
        aero = (real(wave)+pole*tau*damping(wave))@vector
        kv, mv = stiffness@vector, mass@vector
        denominator = np.linalg.norm(kv)+abs(pole)**2*np.linalg.norm(mv)+pressure*np.linalg.norm(aero)
        error = float(np.linalg.norm(kv+pole**2*mv-pressure*aero)/max(denominator, 1e-30))
        dreal = 2*pole*mv-pressure*tau*(damping(wave)@vector)
        dimag = (2j*pole*mv-pressure*tau*((real(wave, 1)+1j*damping(wave)
                  +pole*tau*damping(wave, 1))@vector))
        rounding = float((np.linalg.norm(dreal)*root.get('print_uncertainty_real_per_s', 0.)
                         +np.linalg.norm(dimag)*root.get('print_uncertainty_imag_per_s', 0.))
                         /max(denominator, 1e-30))
        rows.append(dict(branch=root['branch'], real_per_s=pole.real, imag_per_s=pole.imag,
                         force_scaled_residual=error, print_rounding_allowance=rounding,
                         status='PASS' if error <= 1e-6+rounding else 'UNRESOLVED'))
    return rows


def high_precision_real_force(k, qhh, mass, stiffness, pressure, tau, pole, vector):
    """Evaluate the real-root force using 50 decimal digits on exported doubles."""
    with localcontext() as context:
        context.prec = 50
        decimal = lambda x: Decimal.from_float(float(x))
        waves = [decimal(x) for x in k[:3]]
        squared = [x*x for x in waves]
        weights = []
        for i in range(3):
            weight = Decimal(1)
            for j in range(3):
                if i != j:
                    weight *= -squared[j]/(squared[i]-squared[j])
            weights.append(weight)
        load, time, rate = decimal(pressure), decimal(tau), decimal(pole)
        xr = [decimal(x.real) for x in vector]
        xi = [decimal(x.imag) for x in vector]
        force_r, force_i, k_r, k_i, m_r, m_i, q_r, q_i, diff_r, diff_i = ([] for _ in range(10))
        for i in range(len(mass)):
            kr = ki = mr = mi = qr = qi = dr = di = Decimal(0)
            for j in range(len(mass)):
                kij, mij = decimal(stiffness[i, j]), decimal(mass[i, j])
                zero = sum((weights[h]*decimal(qhh[h, i, j].real) for h in range(3)), Decimal(0))
                slope = sum((weights[h]*decimal(qhh[h, i, j].imag)/waves[h] for h in range(3)), Decimal(0))
                aerodynamic = zero+rate*time*slope
                minimum = decimal(qhh[0, i, j].real)+rate*time*decimal(qhh[0, i, j].imag)/waves[0]
                kr += kij*xr[j]; ki += kij*xi[j]
                mr += mij*xr[j]; mi += mij*xi[j]
                qr += aerodynamic*xr[j]; qi += aerodynamic*xi[j]
                dr += (minimum-aerodynamic)*xr[j]; di += (minimum-aerodynamic)*xi[j]
            k_r.append(kr); k_i.append(ki); m_r.append(mr); m_i.append(mi); q_r.append(qr); q_i.append(qi)
            diff_r.append(dr); diff_i.append(di)
            force_r.append(kr+rate*rate*mr-load*qr)
            force_i.append(ki+rate*rate*mi-load*qi)
        norm = lambda x, y: sum((a*a+b*b for a, b in zip(x, y)), Decimal(0)).sqrt()
        denominator = norm(k_r, k_i)+rate*rate*norm(m_r, m_i)+load*norm(q_r, q_i)
        if not denominator:
            return 0., 0.
        return float(norm(force_r, force_i)/denominator), float(load*norm(diff_r, diff_i)/denominator)


def near_zero_real_force_residuals(roots, k, qhh, mass, stiffness, pressure, tau):
    """Record the zero-limit sensitivity separately from the raw real-root residual."""
    q0, slope = low_frequency_constraints(k, qhh)
    eps = np.finfo(float).eps
    gamma = 2*len(mass)*eps/(1-2*len(mass)*eps)
    rows = []
    for root in roots:
        if root['root_type'] != 'real' or 'coordinates' not in root or abs(root['eigenvalue_real']) > 1e-3:
            continue
        pole = float(root['eigenvalue_real'])
        vector = root['coordinates']/np.linalg.norm(root['coordinates'])
        aero = (q0+pole*tau*slope)@vector
        kv, mv = stiffness@vector, mass@vector
        denominator = np.linalg.norm(kv)+pole**2*np.linalg.norm(mv)+pressure*np.linalg.norm(aero)
        denominator = max(denominator, 1e-30)
        binary64_residual = float(np.linalg.norm(kv+pole**2*mv-pressure*aero)/denominator)
        residual, finite_k_sensitivity = high_precision_real_force(
            k, qhh, mass, stiffness, pressure, tau, pole, vector)
        arithmetic = float(gamma*np.linalg.norm((abs(stiffness)+pole**2*abs(mass)
            +pressure*(abs(q0)+abs(pole*tau)*abs(slope)))@abs(vector))/denominator)
        printed = float(np.linalg.norm((2*pole*mass-pressure*tau*slope)@vector)
            *root.get('print_uncertainty_real_per_s', 0.)/denominator)
        # The finite-k difference is a sensitivity estimate, not a rigorous
        # physical error bound. Expose both the strict and sensitivity-aware result.
        strict = residual <= 1e-6+printed
        explained = residual <= 1e-6+printed+finite_k_sensitivity
        rows.append(dict(branch=root['branch'], real_per_s=pole, force_scaled_residual=residual,
            binary64_force_scaled_residual=binary64_residual,
            estimated_arithmetic_roundoff=arithmetic, printed_root_allowance=printed,
            finite_k_extrapolation_sensitivity=finite_k_sensitivity,
            strict_status='PASS' if strict else 'NOT_PASSED',
            status='PASS' if strict else 'PASS_WITH_FINITE_K_SENSITIVITY' if explained else 'UNRESOLVED'))
    return rows


def near_repeated_subspaces(roots, comparisons, numerical):
    """Require independent native and candidate spaces for near-coincident poles."""
    oscillatory = [r for r in roots if r['root_type'] == 'oscillatory' and 'matching_vector' in r]
    by_branch = {str(row['native_branch']): row for row in comparisons}
    by_index = {row['index']: row for row in numerical}
    pending, groups = set(range(len(oscillatory))), []
    while pending:
        seed = pending.pop()
        group, frontier = {seed}, [seed]
        while frontier:
            i = frontier.pop()
            x = complex(oscillatory[i]['eigenvalue_real'], oscillatory[i]['eigenvalue_imag'])
            found = []
            for j in pending:
                y = complex(oscillatory[j]['eigenvalue_real'], oscillatory[j]['eigenvalue_imag'])
                if abs(x-y) <= .01*max(abs(x), abs(y), 1e-30):
                    found.append(j)
            pending.difference_update(found)
            group.update(found)
            frontier.extend(found)
        if len(group) > 1:
            groups.append(sorted(group))
    result = []
    for group in groups:
        members = [oscillatory[i] for i in group]
        matches = [by_branch.get(str(r['branch'])) for r in members]
        complete = all(m is not None and m.get('status') == 'PASS'
                       and m.get('state_space_index') in by_index for m in matches)
        if complete:
            x = np.column_stack([r['matching_vector'] for r in members])
            y = np.column_stack([by_index[m['state_space_index']]['matching_vector'] for m in matches])
            u, v = linalg.orth(x, rcond=1e-9), linalg.orth(y, rcond=1e-9)
            mac = float(min(linalg.svdvals(u.conj().T@v))**2) if u.shape[1] == v.shape[1] == len(group) else 0.
            ranks = (u.shape[1], v.shape[1])
        else:
            mac, ranks = 0., (0, 0)
        result.append(dict(native_branches=';'.join(str(r['branch']) for r in members),
            multiplicity=len(group), native_rank=ranks[0], candidate_rank=ranks[1], subspace_mac=mac,
            status='PASS' if mac >= .95 else 'UNRESOLVED'))
    return result


def native_basis_roger(coefficients, beta, transform, k, native_q):
    """Transform a Roger fit and anchor only its low-frequency structural terms."""
    n = transform.shape[0]
    repair.require(transform.shape == (n, n) and coefficients.shape[1:] == (n, n+1)
        and native_q.shape == (len(k), n, n) and len(k) >= 3, 'Invalid native RFA correction dimensions.')
    coeff = np.empty_like(coefficients)
    for i, block in enumerate(coefficients):
        coeff[i, :, :n] = transform.T@block[:, :n]@transform
        coeff[i, :, n] = transform.T@block[:, n]
    zero, slope = low_frequency_constraints(k, native_q)
    old_slope = coeff[1, :, :n].copy()
    for i, root in enumerate(beta):
        old_slope += coeff[3+i, :, :n]/root
    coeff[0, :, :n] = zero
    coeff[1, :, :n] += slope-old_slope
    return coeff


def roots_in_native_basis(roots, transform, mass):
    inverse = np.linalg.inv(transform)
    converted = []
    for original in roots:
        root = dict(original)
        root.pop('aligned_root_subspace', None)
        root.pop('reconstruction_verified', None)
        if 'coordinates' in root:
            # Use the original high-precision OP4 column when available. A
            # T^{-1}(T x) round-trip injects tiny elastic components that can
            # dominate the force residual of a near-rigid root.
            coordinate = root.get('native_coordinates')
            if coordinate is None:
                coordinate = inverse@root['coordinates']
            else:
                coordinate = np.asarray(coordinate).copy()
            weighted = np.sqrt(np.diag(mass))*coordinate
            weighted /= np.linalg.norm(weighted)
            rigid = float(np.sum(abs(weighted[:6])**2))
            root.update(coordinates=coordinate, matching_vector=weighted, P_RB=rigid, P_EL=1-rigid,
                        root_class=root_classification(1-rigid, root['root_type'] == 'oscillatory'),
                        vector_origin='NATIVE_KXHH_IN_TIME_SCALED_MODAL_BASIS')
        converted.append(root)
    return converted


def build_direct_gaf_candidate(data, transform, mass, stiffness, direct_k, direct_q,
                               gyro, displacement, params):
    """Use actual low-k native GAF in the time-scaled case's own basis."""
    n = len(mass)
    beta = data['beta']
    repair.require(np.max(abs(data['damping'])) == 0., 'Only the documented zero structural damping is supported.')
    coefficients = native_basis_roger(data['coefficients'], beta, transform, direct_k, direct_q)
    old_q = data['native_Q']
    transformed_q = np.empty_like(old_q)
    for i, block in enumerate(old_q):
        transformed_q[i, :, :n] = transform.T@block[:, :n]@transform
        transformed_q[i, :, n] = transform.T@block[:, n]
    settings = conversion_settings(dict(lag_counts=[6, 8, 10, 12]))
    source_fitted = evaluate(coefficients, beta, 1j*data['k'])
    train, holdout, blind = state.frequency_split(len(data['k']))
    fit_rows, point_rows = [], []
    for name, indices in [('TRAIN', train), ('HOLDOUT', holdout), ('BLIND', blind)]:
        rows, points = residual_audit(data['k'], transformed_q, source_fitted, settings,
                                      indices=indices, label=name, rigid_count=6)
        fit_rows.extend(rows)
        point_rows.extend(points)
    inside = np.flatnonzero(direct_k <= data['k'][-1])
    require_independent = inside[inside >= 3]
    repair.require(len(require_independent) >= 3, 'Too few independent direct GAF frequency points.')
    direct_fitted = evaluate(coefficients, beta, 1j*direct_k)[:, :, :n]
    for name, indices in [('NATIVE_DIRECT_ALL_IN_BAND', inside),
                          ('NATIVE_DIRECT_NONANCHOR', require_independent)]:
        rows, points = residual_audit(direct_k, direct_q, direct_fitted, settings,
                                      indices=indices, label=name, rigid_count=6)
        fit_rows.extend(rows)
        point_rows.extend(points)
    # The zero-frequency constraints were derived from the three directly
    # exported samples, so subsequent low-frequency audits must use those same
    # samples rather than the approximate old-basis projection.
    effective_q = transformed_q.copy()
    repair.require(np.allclose(data['k'][:3], direct_k[:3], rtol=1e-12, atol=1e-15),
                   'Direct low-frequency anchors do not match the stored RFA sampling.')
    effective_q[:3, :, :n] = direct_q[:3]
    rebuilt = dict(data, mass=mass, stiffness=stiffness, coefficients=coefficients,
        native_Q=effective_q, source_projected_Q=transformed_q, native_basis_transform=transform,
        direct_native_k=direct_k, direct_native_Qhh=direct_q,
        native_Q_provenance=np.asarray('DIRECT_NATIVE_FIRST_3; TRANSFORMED_SOURCE_OTHER_74; DIRECT_NATIVE_9_STORED'))
    a, b, effective, info = realize(mass, data['damping'], stiffness, coefficients, beta,
        float(data['dynamic_pressure_pa']), float(data['tau_s']), params)
    c, d = state.outputs(a, b, gyro@transform, displacement@transform, n=n)
    rebuilt.update(A=a, B=b, C=c, D=d, effective_mass=effective)
    waves = data['k'][[max(3, len(data['k'])//4), len(data['k'])//2, len(data['k'])-2]]
    _, closure = realization_closure(a, b, effective, mass, data['damping'], stiffness,
        coefficients, beta, waves, float(data['dynamic_pressure_pa']), float(data['tau_s']), params)
    quality = dict(rfa_fit_status='PASS' if fit_rows and all(r['status'] == 'PASS' for r in fit_rows) else 'FAIL',
        effective_mass_status='PASS' if info['condition_number'] <= 1e8
            and info['linear_solve_relative_residual'] <= 1e-10 else 'FAIL',
        realization_closure_status='PASS' if closure and all(r['status'] == 'PASS' for r in closure) else 'FAIL',
        state_count=len(a), lag_count=len(beta), pressure_application='UNIT_PRESSURE_GAF_MULTIPLIED_BY_Q_ONCE',
        direct_native_k_count=len(direct_k), direct_native_nonanchor_in_band=len(require_independent),
        native_q_provenance='DIRECT_NATIVE_FIRST_3_PLUS_TRANSFORMED_SOURCE_74; 9_DIRECT_NATIVE_SAMPLES_CHECKED')
    return rebuilt, quality, fit_rows, point_rows, closure


def write_report(summary):
    """Write the current evidence without claiming unresolved outputs are validated."""
    from Nastran import ase_ma4_1g_rigid_root_diagnostic as diagnostic
    analysis = task.OUTPUT/'results_analysis'
    probe = task.OUTPUT/'two_mode_probe_full_export_clean'
    scaled = task.OUTPUT/'two_mode_probe_time_scale'
    toy_lines = []
    try:
        for directory in (probe, scaled):
            native.completed(directory, 'main_sol145', zona=False)
        low = read_modal_eigenvalues_f06(probe/'main_sol145.f06')[1]['eigenvalue']
        _, _, old_trace = diagnostic.iteration_evidence(probe/'main_sol145.f06')
        _, _, scaled_trace = diagnostic.iteration_evidence(scaled/'main_sol145.f06')
        low_native = math.sqrt(low)
        scaled_imag = min(abs(r['imag_per_s']) for r in scaled_trace if abs(r['imag_per_s']) > 0)/task.SCALE
        old_zeros = sum(r['real_per_s'] == 0 and r['imag_per_s'] == 0 for r in old_trace)
        model = task._read_model(probe/'probe_bulk.bdf')
        q = .5*model.aero.rho_ref*model.flfacts[1].factors[0]*model.aero.velocity**2
        gaf = read_matrices(probe/'gaf_001.op4')['QHH']
        ratio = float(q*np.linalg.norm(gaf)/low)
        toy_lines = [f'隔离双自由度模型的第一模态角频率为 {low_native:.9g}（该测试的自洽时间单位），'
            f'原生 PK 零频表记录 {old_zeros} 个零根。该模型的气动项范数与低模态刚度比约 {ratio:.6g}，'
            '因此不能把该现象解释为气动力恰好抵消了低频刚度。',
            f'对同一小模型作时间单位换算后，原生 PK 给出的低频角频率换回原单位为 {scaled_imag:.9g}；'
            '这说明数值尺度会影响该低频对的原生记录，尚不足以确定求解器内部的具体实现机制。']
        state.write_rows(analysis/'two_mode_probe_evidence.csv', [dict(
            natural_omega=low_native, native_original_zero_count=old_zeros,
            scaled_omega_returned_to_original_units=scaled_imag, aerodynamic_to_modal_stiffness_norm_ratio=ratio)])
    except Exception as exc:
        toy_lines = ['双自由度对照资料未能完整复核：'+str(exc)]
    validated = summary.get('ASE_STATE_SPACE_VALIDATED', False)
    result = ('状态空间在所列数值检查及近零根有限频点敏感性条件下通过。' if validated and
              summary.get('validation_qualification') == 'FINITE_K_SENSITIVITY' else
              '状态空间已经通过所列数值检查。' if validated else
              '状态空间仍为候选，完整原生极点对照未通过或尚未结束。')
    text = [
        '# Ma4／30 km ASE 低频根与状态空间复核', '',
        '## 工况与方法', '',
        '采用23,489.480352 kg带蒙皮整机、50阶MASS模态和7296个气动box，Ma=4，'
        'ρ=0.01801 kg/m³，V=1207.2228 m/s，q=13123.768934 Pa。1g配平数值已通过，'
        '配平攻角14.541606°、升降舵偏角−23.332217°；'
        '状态空间使用未变形线性结构和气动算子，不包含配平变形或预应力造成的切线变化。',
        '整机对照中一个数值时间单位为100 s；弹性模量及动压的数值放大10000倍，速度、'
        'SHFSCL及PK复特征值放大100倍，结构模态特征值放大10000倍；质量、几何、密度、Mach及约化频率保持不变。'
        '所列实际频率、增长率、速度与状态空间矩阵均换回SI单位。', '',
        '## 低频数值对照', '', *toy_lines, '',
        '## 整机结果', '', result,
        f'原生状态：{summary.get("native_status", "NOT_RUN")}；'
        f'极点对照：{summary.get("native_pole_status", "NOT_RUN")}；'
        f'已验证：{validated}。',
    ]
    if summary.get('native_root_count') is not None:
        text.append(f'原生结构极点 {summary["native_root_count"]} 个，代表根 '
            f'{summary["native_representative_roots"]} 条，其中 {summary["matched_count"]} 条对照通过；'
            f'物理复振型检查 {summary["physical_vector_count"]} 组，最小复MAC '
            f'{summary["minimum_physical_mac"]:.9g}。')
        text.append('一条另列实根没有原生输出的特征向量，采用低频算子重构的一维子空间与状态空间比较；'
                    '该重构子空间不称为原生向量。')
        text.append('状态空间包括50个模态位移、50个模态速度、6组各50个气动滞后状态和2个执行机构状态；'
                    '输入为升降舵指令增量，单位为rad。')
        text.append(f'共同模态基底残差 {summary["basis_alignment_residual"]:.6g}，'
            f'变换后的质量相对差 {summary["mass_relative_difference"]:.6g}，'
            f'刚度整体相对差 {summary["stiffness_relative_difference"]:.6g}；'
            f'刚体块最大绝对差 {summary["max_rigid_stiffness_difference"]:.6g} s⁻²。'
            '整体相对差不能代替对近零刚体根的单独检查。')
        text.append('选用的候选基底：'+summary.get('candidate_basis', '未选定')+'。')
        quality = summary.get('quality', {})
        text.append('拟合、有效质量与频域实现闭合状态分别为 '
            + '／'.join(str(quality.get(key, 'NOT_RUN')) for key in
                        ('rfa_fit_status', 'effective_mass_status', 'realization_closure_status'))+'。')
        text.append('来源目录保护检查：'+str(summary.get('source_preservation_status', 'NOT_RUN'))+'。')
        if summary.get('native_gaf_export_status'):
            text.append('同基底低频原生气动力导出状态：'+str(summary['native_gaf_export_status'])+'。')
            direct = summary.get('native_gaf_export', {})
            if direct:
                text.append(f'已复核 {direct["k_count"]} 个实际原生气动力频点，导出基底残差 '
                    f'{direct["basis_residual"]:.6g}；拟合频带内直接结果与原基底投影的最大整体相对差 '
                    f'{direct["maximum_in_band_projected_gaf_relative_difference"]:.6g}，全部对照频点的最大差 '
                    f'{direct["maximum_projected_gaf_relative_difference"]:.6g}。')
                text.append('其中前三个低频点用于确定零频极限和斜率，拟合频带内另有5个独立原生频点；'
                    '原91点气动力的77个频带内样本经基底变换用于拟合检查，升降舵列沿用已验收来源。')
            if summary.get('native_gaf_export_error'):
                text.append('气动力导出待解决原因：'+str(summary['native_gaf_export_error']))
        text.append('首次整机时间单位试算因SHFSCL尚未换算而主动停止；首次9频点任务在PK求根阶段'
                    '出现4581未收敛警告，两者均不参与正式验收。正式整机根求解与纯矩阵导出分别核验。')
        differences = summary.get('rigid_stiffness_sign_differences', [])
        if differences:
            text.append('本次原生模态表与KHH的刚体符号差异出现在原生模态 '
                + '、'.join(map(str, differences)) + '；未手动更改或截零KHH，内部产生机制未确认。')
        low = summary.get('low_frequency_force_audit', [])
        if low:
            text.append(f'低频振荡根逐根力尺度残差最大值 {max(x["force_scaled_residual"] for x in low):.6g}；'
                        f'通过 {sum(x["status"] == "PASS" for x in low)}/{len(low)}。')
        for item in summary.get('near_zero_real_force_audit', []):
            text.append(f'对已导出双精度数据进行50位十进制运算，极近零实根 {item["branch"]} 的力尺度残差为 '
                f'{item["force_scaled_residual"]:.6g}；'
                f'不计有限频点外推敏感性时状态 {item["strict_status"]}，'
                f'最小频点与零频外推算子的差异为 {item["finite_k_extrapolation_sensitivity"]:.6g}，'
                f'综合诊断状态 {item["status"]}。该差异是敏感性估计，不是严格物理误差界。')
            if item['status'] == 'PASS_WITH_FINITE_K_SENSITIVITY':
                text.append('该实根仅在纳入有限频点敏感性后通过本次数值检查，其极小增长率的正负不宜独立解释为真实飞行稳定性。')
        clusters = summary.get('near_repeated_subspaces', [])
        if clusters:
            text.append(f'近重振荡子空间检查通过 {sum(x["status"] == "PASS" for x in clusters)}/{len(clusters)} 组。')
        positive = summary.get('matched_positive_native_roots', [])
        if positive:
            strongest = max(positive, key=lambda x: x['real_per_s'])
            text.append(f'有 {len(positive)} 条已匹配的原生正增长代表根；其中最大实部 '
                f'{strongest["real_per_s"]:.9g} s⁻¹，对应虚部 {strongest["imag_per_s"]:.9g} rad/s。'
                '正增长本身不作为模型验收失败条件。')
    if summary.get('error'):
        text.append('未完成原因：'+summary['error'])
    text.append('极点比较沿用复MAC≥0.95、频率相对差≤1%及既有阻尼判据；'
                '气动力拟合沿用1% RMS和正常幅值点5%尺度；低频力尺度残差按1e-6检查，'
                '另计原生极点打印精度对应的可计算余量。')
    text += ['', '## 适用范围', '',
        '开环正增长根若与原生结果一致则保留；开环稳定并非验收条件。暂定IMU与20 Hz执行机构仅为验证假设；'
        '本模型不包含完整飞行动力学、推力或重力姿态耦合，数值验收不能替代闭环控制验证。'
        '网格、模态数量和完整容差收敛复核均未开展。', '']
    (analysis/'ase_nearzero_report.md').write_text('\n'.join(text), encoding='utf-8')
    (analysis/'文件说明.txt').write_text(
        'ase_nearzero_report.md：工况、隔离对照、整机复核和适用范围。\n'
        'analysis_summary.json：实际完成状态与验收结论。\n'
        'native_pole_comparison.csv：原生代表根与状态空间极点比较，频率与增长率均为SI单位。\n'
        'native_root_inventory.csv与state_space_poles.csv：原生和状态空间完整极点清单。\n'
        'near_repeated_subspaces.csv：近重根的向量子空间秩和MAC。\n'
        'physical_vector_audit.csv：原生物理振型与公共模态基底复核。\n'
        'low_frequency_force_residuals.csv：低频原生根的逐根力尺度残差。\n'
        'near_zero_real_force_residuals.csv：极近零实根的力尺度残差、舍入与有限频点敏感性。\n'
        'native_real_subspaces.csv：原生或重构实根子空间；其中native_force_scaled_residual为二进制双精度矩阵运算诊断。\n'
        'ase_state_space.npz／.mat仅在验证通过时为正式模型；candidate文件仅供诊断。\n'
        'state_index.csv与input_output_index.csv描述状态和输入输出，舵偏增量以rad表示。\n', encoding='utf-8')
    adoption = ('Ma4／30 km 1g ASE，results_analysis/ase_state_space.npz，状态 '
                + str(summary.get('status')) if validated else '无；仅保留候选及诊断证据')
    (task.OUTPUT/'任务说明.txt').write_text(
        '最终采用任务：'+adoption+'；结构23,489.480352 kg，气动网格7296，PK EPS=1e-7；'
        '报告results_analysis/ase_nearzero_report.md。\n'
        '任务引用与复用关系：内部板修订结构／SOL103 → 本任务 → 实际结构和50阶模态，只读继承；\n'
        'Ma4／30 km气动矩阵与升降舵导出 → 本任务 → 单位动压气动力及舵面输入，只读复核；\n'
        '1g SOL144与ASE候选 → 本任务 → 配平偏置、拟合和状态索引，只读复核；\n'
        '两个隔离的双自由度小模型 → 本任务 → 低频数值尺度诊断；\n'
        'aircraft_time_scale_100 → 本任务 → SHFSCL未换算的中止试算，未参与验收；\n'
        'aircraft_time_scale_100_shfscl_800 → 本任务 → 等价时间单位的整机SOL145对照，状态 '
        +str(summary.get('native_status', 'NOT_RUN'))+'；\n'
        'aircraft_low_frequency_gaf_export → 本任务 → 稀疏频率PK未收敛的历史失败，未参与验收；\n'
        'aircraft_low_frequency_gaf_export_only → 本任务 → 同一整机基底的9点原生气动力导出（无根求解），状态 '
        +str(summary.get('native_gaf_export_status', 'NOT_RUN'))+'。\n'
        '原带蒙皮结构、静气弹与历史原生结果保持；宽Mach任务不恢复。\n', encoding='utf-8')


def check_and_analyze():
    analysis = task.OUTPUT/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    summary = dict(status='ASE_UNRESOLVED', native_status='NOT_RUN',
        ASE_STATE_SPACE_VALIDATED=False, final_case=None, final_directory=None,
        time_unit_seconds=task.SCALE, mesh_status='NOT_RUN', modal_count_status='NOT_RUN',
        tolerance_convergence_status='NOT_RUN', solver_calls=0)
    try:
        task.prepare(read_only=True)
        marker = json.loads((task.CASE/'solver_attempt.json').read_text(encoding='utf-8'))
        if marker['status'] == 'STARTED':
            import psutil
            lock = task.CASE/'.main_sol145.run.lock'
            try:
                process = psutil.Process(int(lock.read_text(encoding='ascii')))
                active = any('ase_time_scaled_validation' in arg for arg in process.cmdline())
            except (OSError, ValueError, psutil.Error):
                active = False
            summary.update(status='RUNNING_NATIVE' if active else 'ASE_UNRESOLVED',
                native_status='RUNNING' if active else 'INTERRUPTED', solver_calls_total=1)
            if not active:
                summary['error'] = 'The registered solver process is no longer running.'
            (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
            write_report(summary)
            return summary
        if marker['status'] != 'COMPLETE':
            summary['native_status'] = 'FAIL'
            raise ValueError('Time-scaled native SOL145 did not complete: '+str(marker.get('error', marker['status'])))
        native.completed(task.CASE, 'main_sol145', zona=True)
        repair.require(native.fresh_native(task.CASE, [task.CASE/'main_sol145.bdf',
            task.CASE/'flutter_parameters.bdf', task.OUTPUT/'time_scaled_structure.bdf',
            task.OUTPUT/'time_scaled_aero_flutter.bdf']), 'Time-scaled native files are stale.')
        summary['native_status'] = 'PASS'
        paths = audit.paths_for(task.PROJECT)
        trim_dir = task.PROJECT/'output/MA37_internal_plate_Ma4_1g_trim_ase_state_space'
        interface = task.PROJECT/'output/MA37_ase_single_point_ma4_interface_resolution'
        preserved = preserve_snapshot(paths, (trim_dir, interface, task.SOURCE))
        _, source, physical_basis = audit.load_source(paths)
        trim_info = audit.read_json(trim_dir/'results_analysis/analysis_summary.json')
        repair.require(trim_info['trim_numerical_status'] == 'PASS'
            and trim_info['trim']['elevator_status'] == 'WITHIN_ELEVATOR_LIMIT'
            and trim_info['source_preservation_status'] == 'PASS', 'The 1g trim source did not pass.')
        trim_inputs = trim_task.prepare_inputs(trim_dir, trim_task.expected_inputs(paths), postprocess_only=True)
        repair.require(repair.fresh_native(trim_dir/'mesh_7296', 144, trim_inputs), 'The 1g native trim is stale.')
        native.completed(trim_dir/'mesh_7296', 'main_sol144', zona=True)
        interface_info = audit.read_json(interface/'results_analysis/analysis_summary.json')
        repair.require(interface_info['full_modal_basis_alignment_status'] == 'PASS_PHYSICAL_RECONSTRUCTION',
                       'The source 50-mode physical basis is unresolved.')
        flight = audit.check_flight(paths, audit.ProjectConfig.from_json(paths['config']), source)
        bases = audit.check_native_bases(paths, source)
        aero = audit.check_aero_control(paths, source, bases)
        phi0, mass0, stiff0 = read_native_basis(paths['scan']/'native_basis.op4', 50)
        data, quality, fits, points, closure, params = repair.check_candidate(
            trim_dir/'results_analysis/ase_state_space_candidate.npz', aero['matrix_path'], interface,
            mass0, stiff0, flight, trim_info['trim'])
        baseline_data = data
        repair.require(all(quality[key] == 'PASS' for key in
            ('rfa_fit_status', 'effective_mass_status', 'realization_closure_status')), 'Candidate quality failed.')
        properties = native_mass_properties_f06(task.CASE/'main_sol145.f06')
        for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
            repair.require(np.allclose(properties[key], source['native_mass'][key], rtol=2e-6, atol=2e-6),
                           'Time-scaled native mass properties differ: '+key)
        phi1, mass1, stiff1 = read_native_basis(task.CASE/'native_basis.op4', 50)
        modal_values = read_modal_eigenvalues_f06(task.CASE/'main_sol145.f06')
        repair.require(list(modal_values) == list(range(1, 51)), 'Native modal eigenvalue list is incomplete.')
        rigid_signs = []
        for i in range(6):
            from_table = float(modal_values[i+1]['eigenvalue'])/task.SCALE**2
            from_khh = float(stiff1[i, i])/task.SCALE**2
            rigid_signs.append(dict(native_mode=i+1, modal_eigenvalue_per_s2=from_table,
                native_khh_per_s2=from_khh, sign_differs=bool(np.sign(from_table) != np.sign(from_khh))))
        state.write_rows(analysis/'rigid_stiffness_signs.csv', rigid_signs)
        transform, residual = align_basis(phi0, phi1, 50)
        inverse = np.linalg.inv(transform)
        actual_mass = inverse.T@mass1@inverse
        actual_stiffness = inverse.T@stiff1@inverse/task.SCALE**2
        m_err = repair._relative(actual_mass, mass0)
        k_err = repair._relative(actual_stiffness, stiff0)
        rigid_mixing = float(np.linalg.norm(transform[6:, :6]))
        repair.require(m_err <= 1e-5 and k_err <= 1e-5 and rigid_mixing <= 1e-3,
                       'Time-scaled modal basis/mass/stiffness is inconsistent.')
        roots = native_roots(task.CASE, transform, mass0)
        with np.load(interface/'results_analysis/basis_transform.npz', allow_pickle=False) as z:
            sol103_from_aero = z['sol103_from_aero'].copy()
            gyro = z['imu_pitch_angle_per_aero_coordinate'].copy()
            disp = z['imu_z_displacement_per_aero_coordinate'].copy()
        physical = physical_vectors(task.CASE, physical_basis, roots, sol103_from_aero)
        repair.require(all(row['status'] == 'PASS' for row in physical), 'Native physical vector audit failed.')
        raw = read_matrices(task.CASE/'native_pk_vectors.op4').get('KXHH')
        repair.require(raw is not None and raw.ndim == 2 and raw.shape[0] == 50
                       and np.iscomplexobj(raw) and np.isfinite(raw).all(), 'KXHH is incomplete.')
        bxhh = repair.read_bxhh(task.CASE/'main_sol145.f06')
        repair.require(len(bxhh) == raw.shape[1], 'KXHH/BXHH native counts differ.')
        by_branch = {int(r['branch']): r for r in roots if isinstance(r['branch'], int)}
        for j, record in enumerate(bxhh):
            root = by_branch.get(record['point'])
            repair.require(root is not None, 'BXHH point missing in flutter summary.')
            native_value = complex(record['real'], abs(record['imag']))/task.SCALE
            root_value = complex(root['eigenvalue_real'], abs(root['eigenvalue_imag']))
            repair.require(abs(native_value-root_value) <= max(1e-8, 2e-5*abs(root_value)),
                           'BXHH and flutter summary disagree.')
            vec = np.sqrt(np.diag(mass0))*(transform@raw[:, j])
            vec /= np.linalg.norm(vec)
            mac = float(abs(np.vdot(root['matching_vector'], vec))**2)
            repair.require(root['root_type'] != 'oscillatory' or mac >= .9999, 'KXHH/F06 vector mismatch.')
            root.update(coordinates=transform@raw[:, j], matching_vector=vec,
                native_coordinates=raw[:, j].copy(),
                vector_origin='NATIVE_KXHH_ALIGNED_TO_ORIGINAL_BASIS', native_kxhh_column=j+1,
                f06_vector_mac=mac)
        # Audit the original candidate before considering a realization with the
        # transformed native stiffness; the latter is never a manual zeroing.
        comparisons, additional, subspace, passed, numerical = compare(roots, data, params)
        state.write_rows(analysis/'original_candidate_poles.csv', comparisons)
        chosen = 'ORIGINAL_CANDIDATE'
        if not passed:
            rebuilt = dict(data, mass=actual_mass, stiffness=actual_stiffness)
            rebuilt['A'], rebuilt['B'], rebuilt['effective_mass'], info = realize(
                actual_mass, data['damping'], actual_stiffness, data['coefficients'], data['beta'],
                float(data['dynamic_pressure_pa']), float(data['tau_s']), params)
            rebuilt['C'], rebuilt['D'] = state.outputs(rebuilt['A'], rebuilt['B'], gyro, disp)
            repair.require(info['condition_number'] <= 1e8 and info['linear_solve_relative_residual'] <= 1e-10,
                           'Rebuilt realization has an ill-conditioned effective mass.')
            waves = data['k'][[max(3, len(data['k'])//4), len(data['k'])//2, len(data['k'])-2]]
            _, closure = realization_closure(rebuilt['A'], rebuilt['B'], rebuilt['effective_mass'],
                actual_mass, data['damping'], actual_stiffness, data['coefficients'], data['beta'],
                waves, float(data['dynamic_pressure_pa']), float(data['tau_s']), params)
            repair.require(all(r['status'] == 'PASS' for r in closure), 'Rebuilt realization closure failed.')
            comparisons, additional, subspace, passed, numerical = compare(roots, rebuilt, params)
            data, chosen = rebuilt, 'TIME_SCALED_NATIVE_STIFFNESS_ALIGNED_TO_SOURCE_BASIS'
        with np.load(aero['matrix_path'], allow_pickle=False) as z:
            source_k, source_q = z['reduced_frequencies'].copy(), z['Qhh'].copy()
        operator_rows, operator_info = state.pk_table_comparison(dict(paths, case=task.CASE),
            source_k, source_q, roots, data['mass'], data['stiffness'],
            float(data['dynamic_pressure_pa']), float(data['tau_s']))
        repair.require(operator_info['status'] == 'PASS', 'Native PK operator audit failed.')
        original_k = sorted({float(k) for card in task._read_model(task.CASE/'flutter_parameters.bdf').mkaeros
                             for k in card.reduced_freqs})
        indices = [int(np.flatnonzero(np.isclose(source_k, k, rtol=1e-12, atol=1e-14))[0])
                   for k in original_k]
        low_forces = low_frequency_force_residuals(roots, source_k[indices], source_q[indices],
            data['mass'], data['stiffness'], float(data['dynamic_pressure_pa']), float(data['tau_s']))
        real_forces = near_zero_real_force_residuals(roots, source_k[indices], source_q[indices],
            data['mass'], data['stiffness'], float(data['dynamic_pressure_pa']), float(data['tau_s']))
        state.write_rows(analysis/'projected_source_low_frequency_force_residuals.csv', low_forces)
        export_status = 'NOT_RUN'
        export_error = None
        export_summary = {}
        from Nastran import ase_low_frequency_native_export as low_export
        marker_path = low_export.CASE/'solver_attempt.json'
        if marker_path.is_file():
            export_marker = json.loads(marker_path.read_text(encoding='utf8'))
            export_status = export_marker.get('status', 'UNRESOLVED')
            if export_status == 'COMPLETE':
                try:
                    direct_k, direct_q, export_transform, export_residual = low_export.read_export()
                    export_inverse = np.linalg.inv(export_transform)
                    direct_ref = np.asarray([export_inverse.T@q@export_inverse for q in direct_q])
                    direct_roots = roots_in_native_basis(roots, transform, mass1)
                    candidate, direct_quality, direct_fits, direct_points, direct_closure = build_direct_gaf_candidate(
                        baseline_data, transform, mass1, stiff1/task.SCALE**2, direct_k, direct_ref, gyro, disp, params)
                    direct_comparison, direct_additional, direct_subspace, direct_pass, direct_numerical = compare(
                        direct_roots, candidate, params)
                    direct_forces = low_frequency_force_residuals(direct_roots, direct_k, direct_ref,
                        candidate['mass'], candidate['stiffness'], float(candidate['dynamic_pressure_pa']),
                        float(candidate['tau_s']))
                    direct_real_forces = near_zero_real_force_residuals(direct_roots, direct_k, direct_ref,
                        candidate['mass'], candidate['stiffness'], float(candidate['dynamic_pressure_pa']),
                        float(candidate['tau_s']))
                    projected_source_q = np.asarray([transform.T@q@transform for q in source_q])
                    direct_operator_rows, direct_operator_info = state.pk_table_comparison(
                        dict(paths, case=task.CASE), source_k, projected_source_q, direct_roots,
                        candidate['mass'], candidate['stiffness'],
                        float(candidate['dynamic_pressure_pa']), float(candidate['tau_s']))
                    interp_real = CubicSpline(source_k, projected_source_q.real, axis=0, bc_type='natural')
                    interp_damping = CubicSpline(source_k, projected_source_q.imag/source_k[:, None, None],
                                                  axis=0, bc_type='natural')
                    projected_direct = (interp_real(direct_k)+1j*direct_k[:, None, None]*interp_damping(direct_k))
                    q_rows = [dict(k=float(k), inside_fit_band=bool(k <= data['k'][-1]),
                                   relative_frobenius_error=repair._relative(a, b))
                              for k, a, b in zip(direct_k, projected_direct, direct_ref)]
                    state.write_rows(analysis/'direct_native_vs_projected_gaf.csv', q_rows)
                    export_summary = dict(status='PASS', k_count=len(direct_k), basis_residual=export_residual,
                        maximum_projected_gaf_relative_difference=max(r['relative_frobenius_error'] for r in q_rows),
                        maximum_in_band_projected_gaf_relative_difference=max(r['relative_frobenius_error']
                            for r in q_rows if r['inside_fit_band']),
                        direct_nonanchor_in_band=direct_quality['direct_native_nonanchor_in_band'])
                    state.write_rows(analysis/'source_basis_candidate_poles.csv', comparisons)
                    data, quality, fits, points, closure = candidate, direct_quality, direct_fits, direct_points, direct_closure
                    roots, comparisons, additional, subspace, numerical = (direct_roots, direct_comparison,
                        direct_additional, direct_subspace, direct_numerical)
                    low_forces, real_forces, operator_rows, operator_info = (direct_forces, direct_real_forces,
                                                                             direct_operator_rows, direct_operator_info)
                    chosen, passed, export_status = 'DIRECT_NATIVE_GAF_TIME_SCALED_BASIS', direct_pass, 'PASS'
                except Exception as exc:
                    export_status, export_error = 'UNRESOLVED', str(exc)
        clusters = near_repeated_subspaces(roots, comparisons, numerical)
        state.write_rows(analysis/'low_frequency_force_residuals.csv', low_forces)
        state.write_rows(analysis/'near_zero_real_force_residuals.csv', real_forces)
        state.write_rows(analysis/'near_repeated_subspaces.csv', clusters)
        pole_pass = bool(passed and all(row['status'] == 'PASS' for row in low_forces)
                         and all(row['status'] in ('PASS', 'PASS_WITH_FINITE_K_SENSITIVITY') for row in real_forces)
                         and all(row['status'] == 'PASS' for row in clusters)
                         and operator_info['status'] == 'PASS')
        quality_pass = all(quality[key] == 'PASS' for key in
                           ('rfa_fit_status', 'effective_mass_status', 'realization_closure_status'))
        finite_k_qualified = any(row['status'] == 'PASS_WITH_FINITE_K_SENSITIVITY' for row in real_forces)
        source_preserved = preserved == preserve_snapshot(paths, (trim_dir, interface, task.SOURCE))
        passed = bool(pole_pass and quality_pass and source_preserved)
        state.write_rows(analysis/'native_pole_comparison.csv', comparisons)
        state.write_rows(analysis/'additional_state_poles.csv', additional)
        state.write_rows(analysis/'state_space_poles.csv', [{key: row[key] for key in
            ('index', 'eigenvalue_real', 'eigenvalue_imag', 'frequency_hz', 'g', 'zeta',
             'root_type', 'root_class', 'P_RB', 'P_EL')} for row in numerical])
        state.write_rows(analysis/'native_real_subspaces.csv', subspace)
        state.write_rows(analysis/'physical_vector_audit.csv', physical)
        state.write_rows(analysis/'native_root_inventory.csv', repair._root_rows(roots))
        state.write_rows(analysis/'native_operator_audit.csv', operator_rows)
        state.write_rows(analysis/'rfa_fit_summary.csv', fits)
        state.write_rows(analysis/'rfa_fit_points.csv', points)
        state.write_rows(analysis/'realization_closure.csv', closure)
        summary.update(basis_alignment_residual=residual, mass_relative_difference=m_err,
            stiffness_relative_difference=k_err, rigid_elastic_basis_leakage=rigid_mixing,
            max_rigid_stiffness_difference=float(np.max(abs(actual_stiffness[:6,:6]-stiff0[:6,:6]))),
            native_root_count=sum(2 if r['root_type'] == 'oscillatory' else 1 for r in roots),
            native_representative_roots=len(roots), matched_count=sum(r['status'] == 'PASS' for r in comparisons),
            native_pole_status=('PASS_WITH_FINITE_K_SENSITIVITY' if finite_k_qualified else 'PASS')
                if pole_pass else 'UNRESOLVED', candidate_basis=chosen,
            validation_qualification='FINITE_K_SENSITIVITY' if finite_k_qualified else 'NONE',
            source_preservation_status='PASS' if source_preserved else 'FAIL',
            trim_numerical_status='PASS', input_units='elevator command increment, rad',
            output_units=['IMU pitch rate, rad/s', 'BASIC Z acceleration increment, m/s^2',
                          'elevator angle increment, rad', 'elevator rate, rad/s'],
            rigid_stiffness_sign_differences=[r['native_mode'] for r in rigid_signs if r['sign_differs']],
            original_and_expanded_k_audit=operator_info,
            native_gaf_export_status=export_status, native_gaf_export=export_summary,
            native_gaf_export_error=export_error,
            low_frequency_force_audit=low_forces,
            near_zero_real_force_audit=real_forces,
            near_repeated_subspaces=clusters,
            matched_positive_native_roots=[dict(branch=r['native_branch'], real_per_s=r['lambda_native_real'],
                imag_per_s=r['lambda_native_imag']) for r in comparisons
                if r['status'] == 'PASS' and r['lambda_native_real'] > 0],
            physical_vector_count=len(physical), minimum_physical_mac=min(r['modal_coordinate_mac'] for r in physical),
            quality=quality, solver_calls_total=1+int(marker_path.is_file())+int(
                (task.OUTPUT/'aircraft_low_frequency_gaf_export/solver_attempt.json').is_file())+int(
                (task.OUTPUT/'aircraft_time_scale_100/solver_attempt.json').is_file()),
            aircraft_solver_attempts=dict(root_solve='PASS', interrupted_unit_setup='INTENTIONALLY_STOPPED',
                failed_sparse_pk='FAIL', matrix_export=export_status),
            small_model_solver_attempts=sum(1 for p in task.OUTPUT.glob('two_mode_probe*/solver_attempt.txt')))
        data['validated'] = np.array(bool(passed))
        data['validation_qualification'] = np.asarray('FINITE_K_SENSITIVITY' if finite_k_qualified else 'NONE')
        stem = 'ase_state_space' if passed else 'ase_state_space_candidate'
        np.savez_compressed(analysis/(stem+'.npz'), **data)
        savemat(analysis/(stem+'.mat'), {k: data[k] for k in ('A', 'B', 'C', 'D', 'validated',
            'validation_qualification', 'trim_alpha_rad', 'trim_elevator_rad', 'dynamic_pressure_pa', 'tau_s')})
        for name in ('state_index.csv', 'input_output_index.csv'):
            shutil.copyfile(trim_dir/'results_analysis'/name, analysis/name)
        summary['state_space_file'] = str(analysis/(stem+'.npz'))
        summary['native_reference_directory'] = str(task.CASE)
        if passed:
            summary.update(status='ASE_VALIDATED_WITH_FINITE_K_SENSITIVITY' if finite_k_qualified else 'ASE_VALIDATED',
                           ASE_STATE_SPACE_VALIDATED=True,
                           final_case='Ma4_30km_1g_ASE', final_directory=str(analysis))
    except Exception as exc:
        summary.update(status='ASE_UNRESOLVED', error=str(exc))
    if not summary['ASE_STATE_SPACE_VALIDATED']:
        for name in ('ase_state_space.npz', 'ase_state_space.mat'):
            stale = analysis/name
            if stale.exists():
                repair.require(stale.is_file() and not stale.is_symlink()
                    and stale.resolve().parent == analysis.resolve(), 'Unsafe validated-model output path.')
                stale.unlink()
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(summary)
    return summary


if __name__ == '__main__':
    print(json.dumps(check_and_analyze(), ensure_ascii=False, indent=2))
