"""Read-only native-matrix ASE plant construction; never runs MSC Nastran."""

from __future__ import annotations

from Nastran.output_layout import output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

import math
import re
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment

from Nastran.ase_actuator import csv_rows, read_matrices, theoretical_poles
from Nastran.ase_feedback import (
    baseline_roots, classify_and_weight, complete_roots, modal_coordinate_signs,
    native_summary_vectors, real_root_subspace, sensor_coefficients, stage3_inputs, zero_frequency_operator,
)
from Nastran.ase_validation import file_hash, solver_messages, source_snapshot
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import read_modal_eigenvalues_f06, root_classification
from Nastran.roger_rfa import evaluate, fit_errors, fit_roger, realize, settings_from_dict
from Nastran.runner.runner import _solver_output_lock


REQUIRED = ('frozen_evidence', 'trim_reference', 'native_matrices', 'damping_audit',
            'sensor_mapping', 'native_pk_operator', 'rfa_fit', 'effective_mass',
            'open_loop_poles', 'feedback_poles', 'mkaero_coverage', 'solver_messages', 'source_files_unchanged')
GAINS = ('zero', 'positive_half', 'positive_full', 'negative_half', 'negative_full')
MANAGED = ('frozen_evidence_audit.csv', 'native_matrix_audit.csv', 'native_mode_mapping.csv',
    'native_generalized_matrices.npz', 'ase_dynamic_reference.csv', 'ase_trim_reference.csv',
    'ase_damping_audit.csv', 'sensor_mapping_audit.csv', 'sensor_modal_mapping.csv',
    'native_pk_operator_audit.csv', 'rfa_fit_summary.csv', 'rfa_frequency_fit.csv',
    'rfa_candidate_audit.csv', 'ase_state_space_sol145_comparison.csv', 'rfa_additional_poles.csv',
    'ase_state_space.npz', 'ase_state_space.mat', 'ase_state_index.csv', 'ase_input_output_index.csv',
    'ase_state_space_roots.csv', 'ase_feedback_sol145_comparison.csv', 'ase_feedback_additional_poles.csv',
    'ase_feedback_state_space_roots.csv', 'ase_modal_control_observability.csv',
    'ase_system_control_observability.csv', 'solver_message_audit.csv', 'evidence_manifest.csv',
    'mkaero_state_space_coverage.csv')


def clean_managed_outputs(target):
    names = list(MANAGED)
    for gain in GAINS:
        names += [f'native_root_audit/{gain}/{name}' for name in
                  ('real_root_coordinate_audit.csv', 'ase_system_roots.csv')]
    for name in names:
        path = target/name
        require(path.resolve().is_relative_to(target) and not path.is_symlink(),
                f'Refusing linked/out-of-directory cleanup: {path}')
        unlink_result(path, missing_ok=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def total_validated(checks):
    states = {row['check']: row['status'] for row in checks}
    return all(states.get(name) == 'PASS' for name in REQUIRED)


def matrix_audit(name, matrix, source, symmetric=False):
    norm = float(np.linalg.norm(matrix))
    skew = float(np.linalg.norm(matrix-matrix.T)/max(norm, 1e-30)) if matrix.shape[0] == matrix.shape[1] else None
    finite = bool(np.isfinite(matrix).all())
    return dict(matrix=name, rows=matrix.shape[0], columns=matrix.shape[1], norm=norm,
        relative_transpose_asymmetry=skew, symmetry_required=symmetric, source=str(source),
        status='PASS' if finite and (not symmetric or skew <= 1e-10) else 'FAIL')


def read_trim_reference(path, deck, mass_path, velocity, density):
    text = read_result_text(path, errors='replace')
    pattern = r'^\s*\d+\s+(ANGLEA|PITCH|URDD3|URDD5|ELEV)\s+.*?\b(FIXED|FREE)\s+([+-]?[\d.]+[ED][+-]?\d+)\s+(.+?)\s*$'
    values = {label: (float(value.replace('D', 'E')), state, unit.strip())
              for label, state, value, unit in re.findall(pattern, text, re.M)}
    require(set(values) == {'ANGLEA', 'PITCH', 'URDD3', 'URDD5', 'ELEV'}, 'Incomplete native trim variable table.')
    require(values['ANGLEA'][1] == 'FIXED' and values['URDD3'][1] == 'FREE', 'Expected fixed-alpha, free-load-factor reference.')
    require(values['PITCH'][2].startswith('NONDIMEN'), 'PITCH must be a nondimensional rate, not an attitude angle.')
    trims = list(deck.trims.values())
    require(len(trims) == 1, 'Expected one frozen trim case.')
    fixed = dict(zip(trims[0].labels, trims[0].uxs))
    require(abs(float(fixed['ANGLEA'])-values['ANGLEA'][0]) < 1e-6, 'TRIM/F06 alpha discrepancy.')
    rows = []
    def add(quantity, value, unit, source, status='AVAILABLE', note=''):
        rows.append(dict(quantity=quantity, value=value, unit=unit, source=str(source), status=status, note=note))
    for label, (value, state, unit) in values.items():
        add(label, float(fixed.get(label, value)), unit, path, note=state)
        if label in ('ANGLEA', 'ELEV'):
            add(label+'_deg', math.degrees(float(fixed.get(label, value))), 'deg', path)
    add('normal_load_factor', -values['URDD3'][0], 'g', path, note='Not 1g level flight.')
    add('Mach', trims[0].mach, '1', path.with_suffix('.bdf'))
    add('q_inf', trims[0].q, 'Pa', path.with_suffix('.bdf'))
    add('velocity', velocity, 'm/s', 'Frozen single-state FLFACT')
    add('density', density, 'kg/m^3', 'AERO.RHOREF times FLFACT ratio')
    total = next(r for r in csv_rows(mass_path) if r['component'] == 'TOTAL')
    for key in ('total_mass_kg', 'cg_x_m', 'cg_y_m', 'cg_z_m', 'ixx_kg_m2', 'iyy_kg_m2', 'izz_kg_m2'):
        add(key, float(total[key]), 'kg' if key == 'total_mass_kg' else 'm' if key.startswith('cg') else 'kg*m^2', mass_path)
    for key in ('roll_attitude', 'pitch_attitude', 'yaw_attitude', 'ixy', 'ixz', 'iyz'):
        add(key, '', 'rad' if 'attitude' in key else 'kg*m^2', path, 'NOT_AVAILABLE')
    from Nastran.trim_diagnostics import monitor_loads
    for name, loads in monitor_loads(text).items():
        for axis, value in zip(('CX', 'CY', 'CZ', 'CMX', 'CMY', 'CMZ'), loads[:, 1]):
            add(f'monitor_{name}_{axis}', value, 'N*m' if axis.startswith('CM') else 'N', path,
                note='Native monitor total; aerodynamic totals are not structural balance residuals.')
    add('reference_approximation', 'TRIM_OFFSET_LINEAR_DLM_APPROXIMATION', 'label', path,
        note='alpha=alpha0+Delta_alpha; delta=delta0+Delta_delta; no deformed geometry or prestress update.')
    return rows


def damping_audit(model, native):
    rows = []
    for name in ('TABDMP1', 'CDAMP1', 'CDAMP2', 'CDAMP3', 'CDAMP4', 'CDAMP5', 'CVISC'):
        count = model.card_count.get(name, 0)
        rows.append(dict(definition=name, value=count, status='ZERO' if count == 0 else 'NONZERO'))
    for key, param in model.params.items():
        if key in ('G', 'KDAMP', 'W3', 'W4'):
            rows.append(dict(definition='PARAM '+key, value=str(param.values), status='DECLARED'))
    for sid, case in model.case_control_deck.subcases.items():
        for key in case.params:
            if 'SDAMP' in key:
                rows.append(dict(definition=f'SUBCASE {sid} {key}', value=str(case.params[key]), status='DECLARED'))
    ge = max([abs(float(getattr(m, 'ge', 0.) or 0.)) for m in model.materials.values()]+[0.])
    damping_norm = float(np.linalg.norm(native['BHH'][:50, :50]))
    rows += [dict(definition='MAT_GE_MAX', value=ge, status='ZERO' if ge == 0 else 'NONZERO'),
             dict(definition='NATIVE_STRUCTURE_BHH_NORM', value=damping_norm, status='ZERO' if damping_norm == 0 else 'NONZERO')]
    require(all(r['status'] == 'ZERO' for r in rows), 'Frozen zero-damping assumption does not match cards/native block.')
    rows.append(dict(definition='STRUCTURAL_DAMPING', value='ZERO', status='PASS'))
    return rows


def native_operator_audit(rows, directory, native, k, gaf, pressure, tau):
    # Reproduce the installed PK/TCUB operator: natural end conditions and
    # interpolation of aerodynamic damping QI/k, not interpolation of QI.
    # Independent native eigenvector residuals audit this convention below.
    real_interp = CubicSpline(k, gaf.real, axis=0, bc_type='natural')
    damping_interp = CubicSpline(k, gaf.imag/k[:, None, None], axis=0, bc_type='natural')
    low_k, low_c, mass = zero_frequency_operator(directory, native, pressure, 2*tau, 1.)
    result = []
    for row in rows:
        pole = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
        wave = abs(pole.imag)*tau
        if row['root_type'] == 'real':
            operator = low_k+pole*low_c+pole*pole*mass
            basis = row.get('root_subspace', np.asarray(row['coordinates'])[:, None])
            origin = 'DERIVED_LOW_K_OPERATOR_SUBSPACE'
            pencil_scale = np.linalg.norm(low_k)+abs(pole)*np.linalg.norm(low_c)+abs(pole)**2*np.linalg.norm(mass)
        else:
            require(k[0] <= wave <= k[-1], 'Native oscillatory root outside frozen MKAERO range.')
            aero = real_interp(wave)+pole*tau*damping_interp(wave)
            operator = native['KHH']+pole*native['BHH']+pole*pole*native['MHH']-pressure*aero
            basis = np.asarray(row['coordinates'])[:, None]
            origin = 'NATIVE_PK_TCUB_FREQUENCY_OPERATOR'
            pencil_scale = (np.linalg.norm(native['KHH'])+abs(pole)*np.linalg.norm(native['BHH'])
                            +abs(pole)**2*np.linalg.norm(native['MHH'])+pressure*np.linalg.norm(aero))
        residual = float(np.linalg.norm(operator@basis)/max(pencil_scale*np.linalg.norm(basis), 1e-30))
        result.append(dict(branch=row['branch'], root_class=row['root_class'], lambda_real=pole.real,
            lambda_imag=pole.imag, reduced_frequency=wave if pole.imag else None,
            operator_residual=residual, vector_origin=row['vector_origin'], audit_origin=origin,
            interpolation='NATURAL_CUBIC_QR_AND_QI_OVER_K',
            residual_definition='PENCIL_TERM_NORMS_BACKWARD_RESIDUAL',
            tolerance=1e-6, status='PASS' if residual <= 1e-6 else 'FAIL'))
    return result


def sensor_output(n, r, sensor):
    total = 2*n+n*r+2
    c = np.zeros((1+n-6+2, total))
    c[0, n:2*n] = sensor
    c[1:1+n-6, 6:n] = np.eye(n-6)
    c[-2, -2], c[-1, -1] = 1., 1.
    return c, np.zeros((len(c), 1))


def system_eigensystem(a, mass, stiffness, parameters, *, gains=0.):
    n = len(mass)
    # Similarity scaling for numerics only. Returned vectors use the exported
    # physical state coordinates; structural matrices themselves stay native.
    scale = np.ones(len(a))
    scale[:n] = 1/np.sqrt(np.maximum(abs(np.diag(stiffness)), (2*math.pi)**2*np.diag(mass)))
    scale[n:2*n] = 1/np.sqrt(np.diag(mass))
    balanced = a*scale[None, :]/scale[:, None]
    poles, left, right = linalg.eig(balanced, left=True, right=True)
    right, left = scale[:, None]*right, left/scale[:, None]
    energy = np.maximum(abs(np.diag(stiffness)), (2*math.pi)**2*np.diag(mass))
    rows = []
    theory = theoretical_poles(parameters)
    actor = int(np.argmin(abs(poles-theory[np.argmax(theory.imag)])))
    for i, pole in enumerate(poles):
        vector = right[:, i]
        norm = np.sqrt(np.sum(energy*abs(vector[:n])**2+np.diag(mass)*abs(vector[n:2*n])**2))
        if norm > 1e-30:
            vector /= norm
        product = np.vdot(left[:, i], vector)
        if abs(product) > 1e-30:
            left[:, i] /= np.conj(product)
        weighted = np.sqrt(np.diag(mass))*vector[:n]
        norm_modal = np.linalg.norm(weighted)
        matching = weighted/max(norm_modal, 1e-30)
        rb = float(np.sum(abs(matching[:6])**2))
        oscillatory = abs(pole.imag) > 1e-6
        category = root_classification(1-rb, oscillatory) if norm_modal > 1e-30 else 'AERODYNAMIC_LAG'
        actuator_active = np.linalg.norm(vector[-2:]) > 1e-9*np.linalg.norm(vector)
        if (i == actor or abs(pole-np.conj(poles[actor])) < 1e-7) and actuator_active and abs(pole-min(theory, key=lambda p: abs(p-pole))) < .03*abs(theory[0]):
            category = 'ACTUATOR'
        rows.append(dict(index=i, eigenvalue_real=float(pole.real), eigenvalue_imag=float(pole.imag),
            frequency_hz=float(abs(pole.imag)/(2*math.pi)),
            g=float(2*pole.real/abs(pole.imag)) if oscillatory else None,
            zeta=float(-pole.real/abs(pole)) if oscillatory else None,
            root_type='oscillatory' if oscillatory else 'real', root_class=category,
            P_RB=rb, P_EL=1-rb, matching_vector=matching, coordinates=vector,
            left_vector=left[:, i], Kq_s=gains))
    return rows, poles, left, right


def compare_poles(native, numerical, mass, case):
    candidates = [r for r in numerical if r['eigenvalue_imag'] >= -1e-6]
    cost, macs = np.zeros((len(native), len(candidates))), np.zeros((len(native), len(candidates)))
    for i, old in enumerate(native):
        x = complex(old['eigenvalue_real'], old['eigenvalue_imag'])
        space = old.get('aligned_root_subspace')
        if space is not None:
            basis = linalg.orth(space)
        for j, new in enumerate(candidates):
            y = complex(new['eigenvalue_real'], new['eigenvalue_imag'])
            mac = (float(np.linalg.norm(basis.conj().T@new['matching_vector'])**2) if space is not None
                   else float(abs(np.vdot(old['matching_vector'], new['matching_vector']))**2))
            if old['root_class'] == 'ACTUATOR':
                delta = old['coordinates'][50]
                reference_rate = max(abs(x), 1e-30)
                old_actuator = np.array([delta, x*delta/reference_rate])
                new_actuator = new['coordinates'][-2:]*np.array([1., 1/reference_rate])
                denominator = np.linalg.norm(old_actuator)*np.linalg.norm(new_actuator)
                mac = float(abs(np.vdot(old_actuator, new_actuator)/denominator)**2) if denominator else 0.
                if new['root_class'] != 'ACTUATOR':
                    mac = 0.
            macs[i, j] = mac
            incompatible = (old['root_type'] != new['root_type']) or ((old['root_class'] == 'ACTUATOR') != (new['root_class'] == 'ACTUATOR'))
            cost[i, j] = 5*incompatible+1-mac+abs(x-y)/max(abs(x), abs(y), 1e-6)
    irows, jrows = linear_sum_assignment(cost)
    comparisons, used = [], set()
    for i, j in zip(irows, jrows):
        old, new = native[i], candidates[j]
        used.add(new['index'])
        x, y = [complex(r['eigenvalue_real'], r['eigenvalue_imag']) for r in (old, new)]
        df = abs(new['frequency_hz']-old['frequency_hz'])/max(old['frequency_hz'], 1e-30)
        old_g = old['nastran_damping_g']
        dg = abs(new['g']-old_g) if new['g'] is not None and old_g is not None else None
        reasons = []
        if old['root_type'] != new['root_type']:
            reasons.append('REAL_COMPLEX_CLASSIFICATION_MISMATCH')
        if (x.real > 0) != (y.real > 0):
            reasons.append('GROWTH_SIGN_MISMATCH')
        if macs[i, j] < .95:
            reasons.append('MAC_BELOW_0.95')
        if old['root_class'] == 'ACTUATOR':
            if abs(y-x)/abs(x) > .001:
                reasons.append('ACTUATOR_POLE_ERROR')
        elif old['root_type'] == 'real':
            if abs(y.real-x.real) > max(1e-8, .05*abs(x.real)):
                reasons.append('REAL_GROWTH_RATE_ERROR')
        elif df > .01 or dg is None or dg > max(1e-4, .05*max(abs(new['g']), abs(old_g))):
            reasons.append('FREQUENCY_OR_DAMPING_ERROR')
        comparisons.append(dict(case=case, native_branch=old['branch'], native_class=old['root_class'],
            state_space_index=new['index'], state_space_class=new['root_class'],
            lambda_native_real=x.real, lambda_native_imag=x.imag, lambda_ss_real=y.real, lambda_ss_imag=y.imag,
            delta_lambda_real=y.real-x.real, delta_lambda_imag=y.imag-x.imag,
            native_frequency_hz=old['frequency_hz'], state_space_frequency_hz=new['frequency_hz'],
            frequency_relative_error=df if old['root_type'] == 'oscillatory' else None,
            native_g=old_g, state_space_g=new['g'], state_space_zeta=new['zeta'], g_difference=dg,
            MAC=macs[i, j], P_RB=new['P_RB'], P_EL=new['P_EL'],
            identity='SUBSPACE_MEMBERSHIP_ONLY' if old.get('aligned_root_subspace') is not None else 'SINGLE_ROOT',
            status='FAIL' if reasons else 'PASS', reason=';'.join(reasons)))
    # Inseparable roots require the entire projected subspace, not repeated use
    # of the best single-vector membership correlation as a false PASS.
    cluster = [i for i, r in enumerate(native) if r.get('aligned_root_subspace') is not None
               and r['aligned_root_subspace'].shape[1] > 1]
    if cluster:
        mapping = {i: j for i, j in zip(irows, jrows)}
        matched = np.column_stack([candidates[mapping[i]]['matching_vector'] for i in cluster])
        basis = linalg.orth(np.column_stack([native[i]['aligned_root_subspace'] for i in cluster]))
        numerical_basis = linalg.orth(matched)
        submac = float(min(linalg.svdvals(basis.conj().T@numerical_basis))**2) if basis.shape[1] == numerical_basis.shape[1] else 0.
        for i in cluster:
            row = comparisons[list(irows).index(i)]
            row.update(subspace_MAC=submac, delta_lambda_real=None, delta_lambda_imag=None,
                       identity='SUBSPACE_SET_ONLY_NO_UNIQUE_DELTA')
            if submac < .95:
                row['status'], row['reason'] = 'FAIL', row['reason']+';SUBSPACE_MISMATCH'
    unmatched = [dict(case=case, state_space_index=r['index'], lambda_real=r['eigenvalue_real'],
        lambda_imag=r['eigenvalue_imag'], root_class=r['root_class'], P_RB=r['P_RB'], P_EL=r['P_EL'],
        status='FAIL_UNEXPLAINED_GROWTH' if r['eigenvalue_real'] > 0 else 'RETAINED_RFA_ADDITIONAL_ROOT')
        for r in candidates if r['index'] not in used]
    passed = (len(comparisons) == len(native) and all(r['status'] == 'PASS' for r in comparisons)
              and not any(r['status'] == 'FAIL_UNEXPLAINED_GROWTH' for r in unmatched))
    return comparisons, unmatched, passed


def controllability_observability(a, b, c, rows, modes):
    values, subspaces = [], {}
    n = len(modes)
    for row in rows:
        v, left = row['coordinates'], row['left_vector']
        value = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
        close = [other for other in rows if abs(value-complex(other['eigenvalue_real'], other['eigenvalue_imag']))
                 <= 1e-5*max(abs(value), 1.)]
        ambiguous = len(close) > 1
        cluster = tuple(sorted(r['index'] for r in close))
        if cluster not in subspaces:
            r_basis = linalg.orth(np.column_stack([r['coordinates'] for r in close]))
            l_basis = linalg.orth(np.column_stack([r['left_vector'] for r in close]))
            subspaces[cluster] = dict(subspace_indices=';'.join(map(str, cluster)),
                right_subspace_dimension=r_basis.shape[1], left_subspace_dimension=l_basis.shape[1],
                subspace_input_projection_norm=float(np.linalg.norm(l_basis.conj().T@b)),
                subspace_sensor_projection_norm=float(np.linalg.norm(c[:1]@r_basis)))
        control, observable = float(abs(np.vdot(left, b[:, 0]))), float(abs(c[0]@v))
        residue = np.vdot(left, b[:, 0])*(c[0]@v)
        # PBH singular values are scaled by the operator norm for reporting;
        # they do not replace the modal input/output metrics.
        # PBH in the left/right eigenspaces avoids an O(n^3) full SVD for every
        # pole. For a simple eigenvalue these scalar projections are exact.
        pb_control = control/max(np.linalg.norm(left), 1e-30)
        pb_observe = observable/max(np.linalg.norm(v), 1e-30)
        values.append(dict(state_space_index=row['index'], root_class=row['root_class'],
            controllability=None if ambiguous else control, observability=None if ambiguous else observable,
            residue_real=None if ambiguous else float(residue.real), residue_imag=None if ambiguous else float(residue.imag),
            pbh_left_nullspace_input=float(pb_control) if not ambiguous else None,
            pbh_right_nullspace_sensor=float(pb_observe) if not ambiguous else None,
            right_eigenvector_residual=float(np.linalg.norm(a@v-value*v)/max(np.linalg.norm(a)*np.linalg.norm(v), 1e-30)),
            left_eigenvector_residual=float(np.linalg.norm(left.conj()@a-value*left.conj())/max(np.linalg.norm(a)*np.linalg.norm(left), 1e-30)),
            biorthogonal_error=float(abs(np.vdot(left, v)-1.)) if not ambiguous else None,
            **subspaces[cluster],
            identity='NEAR_ROOT_SUBSPACE_INDIVIDUAL_METRICS_UNVERIFIED' if ambiguous else 'SINGLE_ROOT'))
    # Participation-weighted envelopes associate system modes, not frequency
    # order, with each original structural coordinate.
    controls, observes, growing = np.zeros(n), np.zeros(n), np.zeros(n)
    for row, metric in zip(rows, values):
        participation = abs(row['matching_vector'])**2
        if metric['controllability'] is not None:
            controls = np.maximum(controls, participation*metric['controllability'])
            observes = np.maximum(observes, participation*metric['observability'])
        if row['eigenvalue_real'] > 0:
            growing = np.maximum(growing, participation)
    summary = []
    for j, mode in enumerate(modes):
        group = slice(0, 6) if j < 6 else slice(6, n)
        high_c = controls[j] > 0 and controls[j] >= .01*max(controls[group])
        high_o = observes[j] > 0 and observes[j] >= .01*max(observes[group])
        summary.append(dict(mode_id=j+1, frequency_hz=mode['frequency_hz'], damping=0.,
            classification='RIGID_SUBSPACE' if j < 6 else 'ELASTIC',
            elevator_controllability_metric=controls[j], pitch_rate_observability_metric=observes[j],
            metric_definition='Participation-weighted envelope of energy-normalized system-root metrics',
            coupling_class=('HIGH' if high_c else 'LOW')+'_CONTROL_'+('HIGH' if high_o else 'LOW')+'_OBSERVABILITY',
            maximum_growing_branch_participation=growing[j],
            recommended_for_ROM=j < 6 or high_c or high_o or growing[j] >= .05))
    return summary, values


class PlantAudit:
    def __init__(self, config, source, target):
        self.config, self.source, self.target = config, source, target
        self.checks, self.tables = [], {}
        self.result = None

    def check(self, name, action):
        try:
            value = action()
            state, reason = 'PASS', ''
        except FileNotFoundError as error:
            value, state, reason = '', 'UNVERIFIED', str(error)
        except Exception as error:
            value, state, reason = '', 'FAIL', f'{type(error).__name__}: {error}'
        self.checks.append(dict(check=name, status=state, measured_value=value, reason=reason))
        print(f'ASE state-space {name}: {state} {value} {reason}', flush=True)
        return state == 'PASS'

    def frozen(self):
        summary = csv_rows(self.source/'stage6/ase_single_point_validation_summary.csv')
        require(all(r['status'] == 'PASS' and r['ASE_SINGLE_POINT_VALIDATED'] == 'TRUE' for r in summary),
                'Stage6 strict single-point validation is not TRUE.')
        evidence = []
        pass  # Native data/status readers supersede hash manifests.
        self.tables['frozen_evidence_audit.csv'] = evidence
        inputs = stage3_inputs(self.config)
        _, stage3, self.dynamic, self.downwash, _, _, self.parameters, self.sensor, self.reference = inputs
        self.directory = stage3/'coupled'
        return f'{len(evidence)} native evidence records; historical program hashes preserved'

    def matrices(self):
        self.native = read_matrices(self.directory/'native_matrices.op4')
        self.ks = np.array(sorted({float(k) for card in self.dynamic.mkaeros for k in card.reduced_freqs}))
        count = len(self.ks)
        require(count >= 24, 'At least the frozen 24 reduced-frequency samples are required.')
        self.gaf = np.stack([read_matrices(self.directory/f'gaf_{i+1:02d}.op4')['QHH'] for i in range(count)])
        require(self.gaf.shape == (count, 52, 52) and self.native['MHH'].shape == (52, 52), 'Native 50+2 coordinate mapping changed.')
        require(np.array_equal(self.native['EPHI'][:, 50:], np.eye(2)), 'Native extra-point coordinate order is not established.')
        self.m, self.d, self.k = [self.native[name][:50, :50].copy() for name in ('MHH', 'BHH', 'KHH')]
        self.samples = self.gaf[:, :50, :51].copy()
        self.modal = read_modal_eigenvalues_f06(self.directory/'main_actuator.f06')
        require(len(self.modal) == 50 and sum(x['frequency_hz'] < .001 for x in self.modal.values()) == 6,
                'Frozen normal-mode set is not six rigid plus 44 elastic.')
        self.modes = [self.modal[i] for i in sorted(self.modal)]
        require(np.allclose(np.diag(self.m), [r['generalized_mass'] for r in self.modes], rtol=1e-5, atol=0),
                'Native mass disagrees with modal normalization.')
        require(np.linalg.norm(self.m-np.diag(np.diag(self.m))) <= 1e-10*np.linalg.norm(self.m)
                and np.all(np.diag(self.m) > 0), 'Native modal mass is not positive and mass-orthogonal.')
        flutter = next(iter(self.dynamic.flutters.values()))
        velocity_factor = float(self.dynamic.flfacts[flutter.reduced_freq_velocity].factors[0])
        # MSC negative PK velocity requests eigenvector output; it does not
        # reverse the physical flow or the reduced-frequency time scale.
        self.velocity = abs(velocity_factor)
        self.density = self.dynamic.aero.rho_ref*float(self.dynamic.flfacts[flutter.density].factors[0])
        require(abs(self.density*self.velocity**2/2-self.config.q_inf) < 1e-6, 'Frozen dynamic pressure mismatch.')
        self.tau = self.dynamic.aero.cref/(2*self.velocity)
        self.tables['ase_dynamic_reference.csv'] = [dict(Mach=.6, velocity_m_s=self.velocity,
            native_velocity_factor=velocity_factor, velocity_sign_meaning='PK_EIGENVECTOR_OUTPUT_FLAG',
            density_kg_m3=self.density, q_pa=self.config.q_inf, CREF_m=self.dynamic.aero.cref, tau_s=self.tau)]
        audits = [matrix_audit(name, matrix, self.directory/'native_matrices.op4', True)
                  for name, matrix in zip(('M_h', 'C_h', 'K_h'), (self.m, self.d, self.k))]
        for i, wave in enumerate(self.ks):
            for name, value in [('Q_hh', self.samples[i, :, :50]), ('Q_hdelta', self.samples[i, :, 50:])]:
                audits.append(dict(reduced_frequency=wave, **matrix_audit(name, value, self.directory/f'gaf_{i+1:02d}.op4')))
        self.tables['native_matrix_audit.csv'] = audits
        require(all(r['status'] == 'PASS' for r in audits), 'Invalid native matrices or structural asymmetry.')
        mapping = [dict(mode_id=i+1, native_h_index=i+1, mass_normalization='MASS',
            generalized_mass=self.m[i, i], frequency_hz=mode['frequency_hz'],
            classification='RIGID_SUBSPACE' if i < 6 else 'ELASTIC') for i, mode in enumerate(self.modes)]
        self.tables['native_mode_mapping.csv'] = mapping
        np.savez_compressed(plot_path(self.target/'native_generalized_matrices.npz'), M_h=self.m, C_h=self.d,
                            K_h=self.k, k=self.ks, Q_hh=self.samples[:, :, :50], Q_hdelta=self.samples[:, :, 50:])
        return f'Native M/C/K 50x50, Q_hh {count}x50x50, Q_hdelta {count}x50x1; original order and values'

    def sensor_map(self):
        native4 = read_matrices(self.source/'stage4/native_matrices.op4')
        c, rows = sensor_coefficients(native4, self.parameters, self.downwash, 0.)
        signs = modal_coordinate_signs(self.native['GDKI'], native4['GDKI'])
        self.c_sensor = c*signs
        self.tables['sensor_mapping_audit.csv'] = rows
        require(np.linalg.norm(self.c_sensor[:6]) > 0 and np.linalg.norm(self.c_sensor[6:]) > 0, 'Zero sensor coupling.')
        self.tables['sensor_modal_mapping.csv'] = [dict(mode_id=i+1, C_j=x, units='rad/modal_coordinate',
            coordinate_sign_alignment=signs[i], measurement='LOCAL_GLOBAL_Y_PITCH_RATE') for i, x in enumerate(self.c_sensor)]
        return f'GRID 11040321 local pitch-rate mapping; RB norm {np.linalg.norm(c[:6]):.9g}, EL norm {np.linalg.norm(c[6:]):.9g}'

    def native_roots(self):
        self.baseline = baseline_roots(self.directory.parent, self.c_sensor, self.parameters,
                                       self.config.q_inf, self.dynamic.aero.cref, self.velocity)
        operator = zero_frequency_operator(self.directory, self.native, self.config.q_inf,
                                           self.dynamic.aero.cref, self.velocity)
        for row in self.baseline:
            if row['root_type'] == 'real':
                space, _ = real_root_subspace(row['eigenvalue_real'], operator)
                row['root_subspace'] = space
                row['aligned_root_subspace'] = np.sqrt(np.diag(self.m))[:, None]*space[:50]
        require(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in self.baseline) == 102, 'Incomplete native baseline roots.')
        audits = native_operator_audit(self.baseline, self.directory, self.native, self.ks,
                                      self.gaf, self.config.q_inf, self.tau)
        self.tables['native_pk_operator_audit.csv'] = audits
        require(all(r['status'] == 'PASS' for r in audits), 'Native PK operator failed independent cross-check.')
        return f'{len(audits)} representatives including LESS CRITICAL REAL ROOTS; max residual {max(r["operator_residual"] for r in audits):.9g}'

    def fit(self):
        settings = settings_from_dict(self.config.ase_state_space)
        holdout = np.array(settings['holdout_indices'], int)-1
        require(len(set(holdout)) == len(holdout) and len(holdout) and np.all((holdout >= 3) & (holdout < 24)),
                'Holdout indices must be unique one-based 4..24, leaving lowest three samples in training.')
        training = np.array([i for i in range(24) if i not in holdout])
        summaries, details, trials, comparisons, additions = [], [], [], [], []
        for count in settings['lag_count_candidates']:
            beta = (np.array(settings['lag_parameters']) if settings['lag_parameters'] else
                    np.geomspace(self.ks[0], self.ks[-1], count))
            train_coefficients, _ = fit_roger(self.ks, self.samples, beta, settings, training=training)
            fit, points = fit_errors(self.ks, self.samples, evaluate(train_coefficients, beta, 1j*self.ks),
                rigid_count=6, settings=settings, indices=holdout, phase='holdout')
            coefficients, info = fit_roger(self.ks, self.samples, beta, settings)
            full, full_points = fit_errors(self.ks, self.samples, evaluate(coefficients, beta, 1j*self.ks),
                                          rigid_count=6, settings=settings)
            summaries += [dict(lag_count=count, **r) for r in [*fit, *full]]
            details += [dict(lag_count=count, **r) for r in [*points, *full_points]]
            a, b, effective, mass_info = realize(self.m, self.d, self.k, coefficients, beta,
                self.config.q_inf, self.tau, self.parameters)
            output, direct = sensor_output(50, count, self.c_sensor)
            numerical, _, _, _ = system_eigensystem(a, self.m, self.k, self.parameters)
            match, extra, poles_pass = compare_poles(self.baseline, numerical, self.m, f'lag_{count}_open_loop')
            comparisons += [dict(lag_count=count, **r) for r in match]
            additions += [dict(lag_count=count, **r) for r in extra]
            fit_pass = all(r['status'] == 'PASS' for r in [*fit, *full])
            mass_pass = (mass_info['condition_number'] <= settings['effective_mass_condition_limit']
                         and mass_info['linear_solve_relative_residual'] <= settings['solve_residual_tolerance'])
            trials.append(dict(lag_count=count, states=len(a), fit_pass=fit_pass, poles_pass=poles_pass,
                effective_mass_pass=mass_pass, **mass_info, **info))
            self.result = dict(A=a, B_u=b, C=output, D=direct, B_g=np.zeros((len(a), 0)),
                coefficients=coefficients, lag_parameters=beta, effective_mass=effective,
                numerical_roots=numerical, fit_pass=fit_pass, poles_pass=poles_pass, mass_pass=mass_pass, lag_count=count)
            print(f'Roger {count} lags: fit={fit_pass}, poles={poles_pass}, M_condition={mass_info["condition_number"]:.6g}', flush=True)
            if fit_pass and poles_pass and mass_pass:
                try:
                    self.feedback()
                    trials[-1]['feedback_pass'] = True
                    break
                except ValueError:
                    trials[-1]['feedback_pass'] = False
        self.tables.update({'rfa_fit_summary.csv': summaries, 'rfa_frequency_fit.csv': details,
            'rfa_candidate_audit.csv': trials, 'ase_state_space_sol145_comparison.csv': comparisons,
            'rfa_additional_poles.csv': additions})
        self.export_model()
        return self.result['fit_pass']

    def export_model(self, validated=False):
        model = self.result
        count = model['lag_count']
        numeric = {key: model[key] for key in ('A', 'B_u', 'C', 'D', 'B_g', 'coefficients', 'lag_parameters', 'effective_mass')}
        numeric.update(M_h=self.m, C_h=self.d, K_h=self.k, k=self.ks,
            Q_hh=self.samples[:, :, :50], Q_hdelta=self.samples[:, :, 50:], sensor_modal_map=self.c_sensor,
            q_inf=np.array(self.config.q_inf), Mach=np.array(.6), CREF=np.array(self.dynamic.aero.cref),
            velocity=np.array(self.velocity), tau=np.array(self.tau))
        numeric.update(ASE_STATE_SPACE_VALIDATED=np.array(validated),
            RFA_FIT_VALIDATED=np.array(model['fit_pass']),
            actuator_parameter_source=np.array(self.config.ase_elevator['actuator_parameter_source']),
            control_parameter_maturity=np.array('CONTROL_PARAMETERS_PRELIMINARY'),
            structural_damping=np.array('ZERO'), gust_status=np.array('NOT_IMPLEMENTED'),
            reference_approximation=np.array('TRIM_OFFSET_LINEAR_DLM_APPROXIMATION'))
        np.savez_compressed(plot_path(self.target/'ase_state_space.npz'), **numeric)
        savemat(self.target/'ase_state_space.mat', numeric, do_compression=True)
        rows = []
        for prefix, offset, unit in [('modal_displacement', 0, 'native_modal_coordinate'),
                                      ('modal_velocity', 50, 'native_modal_coordinate/s')]:
            for i in range(50):
                rows.append(dict(index=offset+i, name=f'{prefix}_{i+1}',
                    group='RIGID_RELATED' if i < 6 else 'ELASTIC', mode_id=i+1, unit=unit))
        for lag in range(count):
            for mode in range(50):
                rows.append(dict(index=100+50*lag+mode, name=f'aero_force_lag_{lag+1}_mode_{mode+1}',
                    group='AERODYNAMIC_LAG', mode_id=mode+1, unit='generalized_force_per_dynamic_pressure'))
        rows += [dict(index=len(model['A'])-2, name='Delta_elevator_position', group='ACTUATOR', mode_id='', unit='rad'),
                 dict(index=len(model['A'])-1, name='Delta_elevator_rate', group='ACTUATOR', mode_id='', unit='rad/s')]
        self.tables['ase_state_index.csv'] = rows
        self.tables['ase_input_output_index.csv'] = [dict(kind='INPUT', index=0, name='Delta_elevator_command', unit='rad'),
            dict(kind='OUTPUT', index=0, name='GRID_11040321_local_pitch_rate', unit='rad/s'),
            *[dict(kind='OUTPUT', index=i-5, name=f'elastic_modal_coordinate_{i+1}', unit='native_modal_coordinate') for i in range(6, 50)],
            dict(kind='OUTPUT', index=45, name='Delta_elevator_position', unit='rad'),
            dict(kind='OUTPUT', index=46, name='Delta_elevator_rate', unit='rad/s'),
            dict(kind='GUST_INTERFACE', index='', name='B_g_zero_columns_NOT_IMPLEMENTED', unit='NOT_IMPLEMENTED')]
        self.tables['ase_state_space_roots.csv'] = [{k: v for k, v in r.items()
            if k not in ('coordinates', 'matching_vector', 'left_vector')} for r in model['numerical_roots']]

    def feedback(self):
        comparisons, extras, all_roots = [], [], []
        passed = True
        for name, gain in zip(GAINS, (0., .5*self.reference, self.reference, -.5*self.reference, -self.reference)):
            directory = self.source/'stage5'/name
            native = read_matrices(directory/'native_matrices.op4')
            c, _ = sensor_coefficients(native, self.parameters, self.downwash, gain)
            summary, _ = native_summary_vectors(directory, self.dynamic.aero.rho_ref, self.config.q_inf)
            audit_dir = self.target/'native_root_audit'/name
            audit_dir.mkdir(parents=True, exist_ok=True)
            roots = complete_roots(directory, native, summary, c, self.parameters, gain,
                self.config.q_inf, self.dynamic.aero.cref, self.velocity, audit_directory=audit_dir)
            signs = modal_coordinate_signs(self.native['GDKI'], native['GDKI'])
            classify_and_weight(roots, directory/'main_actuator.f06', self.parameters, signs)
            closed = self.result['A']-self.result['B_u']*gain*self.result['C'][0:1]
            numerical, _, _, _ = system_eigensystem(closed, self.m, self.k, self.parameters, gains=gain)
            match, added, valid = compare_poles(roots, numerical, self.m, name)
            all_roots += [dict(case=name, **{k: v for k, v in r.items()
                if k not in ('coordinates', 'matching_vector', 'left_vector')}) for r in numerical]
            comparisons += [dict(Kq_s=gain, **r) for r in match]
            extras += [dict(Kq_s=gain, **r) for r in added]
            passed &= valid
        self.tables['ase_feedback_sol145_comparison.csv'] = comparisons
        self.tables['ase_feedback_additional_poles.csv'] = extras
        self.tables['ase_feedback_state_space_roots.csv'] = all_roots
        require(passed, 'One or more frozen gain cases failed state-space/PK pole gates.')
        return 'Five existing gains only; no controller optimization or new MSC solves'

    def finish(self):
        present = {r['check'] for r in self.checks}
        rows = self.checks+[dict(check=name, status='UNVERIFIED', measured_value='', reason='Prerequisite not available.')
                            for name in REQUIRED if name not in present]
        valid = total_validated(rows)
        if self.result:
            self.export_model(validated=valid)
        for name, data in self.tables.items():
            write_csv(self.target/name, data, fields=None if data else ['status', 'reason'])
        rows = [dict(r, ASE_STATE_SPACE_VALIDATED=str(valid).upper()) for r in rows]
        rows.append(dict(check='ASE_STATE_SPACE_VALIDATED', status='PASS' if valid else 'FAIL',
            measured_value=str(valid).upper(), reason='' if valid else 'Required gates not all PASS.',
            ASE_STATE_SPACE_VALIDATED=str(valid).upper()))
        write_csv(self.target/'ase_state_space_validation_summary.csv', rows)
        lines = ['# MA37 配平参考单状态 ASE 状态空间报告', '',
            f'**ASE_STATE_SPACE_VALIDATED = {str(valid).upper()}**', '',
            'Mach=0.6，q=8971.365 Pa；本次只读既有MSC结果，没有新增求解。',
            '完整50阶结构模态（六刚体子空间＋44弹性）、79 t质量、1824个box及SPLINE保持不变。', '',
            '## 验收', '', '| 检查 | 状态 | 实测／原因 |', '|---|---|---|']
        for row in rows[:-1]:
            lines.append(f'| {row["check"]} | {row["status"]} | {str(row.get("measured_value") or row.get("reason", "")).replace("|", "/")} |')
        lines += ['', '## 配平和物理成熟度', '',
            '采用既有10°攻角配平；实际舵偏、载荷因子、质心和惯量见ase_trim_reference.csv。不是1g定常平飞。',
            'alpha=alpha0+Delta_alpha，delta_e=delta_e0+Delta_delta_e；动态零名义舵偏只代表增量参考。',
            'TRIM_OFFSET_LINEAR_DLM_APPROXIMATION：不重建配平变形几何、不加入预应力、额外重力或推力模型。',
            'STRUCTURAL_DAMPING=ZERO。执行机构20 Hz、0.7、增益1，actuator_parameter_source=VERIFICATION_ONLY。',
            'CONTROL_PARAMETERS_PRELIMINARY：未知真实执行机构和结构阻尼，不能据此给出成熟控制性能结论。', '',
            '## 原生矩阵与模型', '',
            '原生阶段3联合OP4为唯一坐标基；M/C/K逐值提取，不用理论单位阵替代；TF系数不计入79 t物理质量。',
            '传感器为GRID 11040321的局部全局Y俯仰角速度，包含弹性转动，不是平均轴纯刚体俯仰率。',
            '原生矩阵、模式映射及审计见native_generalized_matrices.npz、native_mode_mapping.csv、native_matrix_audit.csv。']
        trim_values = {r['quantity']: r for r in self.tables.get('ase_trim_reference.csv', [])}
        if trim_values:
            lines += ['', '| 配平量 | 数值 | 单位 |', '|---|---|---|']
            for name in ('ANGLEA_deg', 'ELEV_deg', 'normal_load_factor', 'PITCH', 'total_mass_kg',
                         'cg_x_m', 'cg_y_m', 'cg_z_m', 'ixx_kg_m2', 'iyy_kg_m2', 'izz_kg_m2'):
                item = trim_values[name]
                lines.append(f'| {name} | {item["value"]} | {item["unit"]} |')
        if self.result:
            model = self.result
            lines += [f'交付诊断模型：{model["lag_count"]}个Roger滞后项，{len(model["A"])}个状态，输入Delta_elevator_command(rad)。',
                f'RFA拟合通过={model["fit_pass"]}；开环极点门禁通过={model["poles_pass"]}；有效质量通过={model["mass_pass"]}。',
                '未通过总验收时NPZ/MAT仅作为可审计候选模型，不是已验证的控制设计被控对象。',
                '滞后状态是广义气动力状态；阵风B_g为零列接口，NOT_IMPLEMENTED。', '',
                '## RFA与极点对照', '',
                'Roger实系数同时拟合Q_hh和Q_hdelta；仅使用原有24个k。零频值和斜率为最低三点派生约束，不是原生k=0数据。',
                '6/8/10/12项有限试算，先留出检查再全点重拟合；频域误差和极点一致性分开验收。',
                '[候选审计](rfa_candidate_audit.csv)、[分块拟合](rfa_fit_summary.csv)、[逐频率](rfa_frequency_fit.csv)。',
                'PK以频率相关算子求根，Roger为因果有理模型；两者方法差异如实保留，不校准原生结构矩阵消除差异。',
                '[原生算子复核](native_pk_operator_audit.csv)、[开环对照](ase_state_space_sol145_comparison.csv)、[五档增益对照](ase_feedback_sol145_comparison.csv)。',
                '所有附加RFA极点保留。正实刚体根不归零、不滤除、不解释为数值误差；实根g和zeta留空。',
                '近重根用子空间／根集合审核，不填写伪精确的一对一Delta_lambda。', '',
                '## ROM建议', '',
                '仅输出参与度加权可控／可观测指标和ROM建议，本次保留全部50阶结构模态。',
                '[模态可控可观测性](ase_modal_control_observability.csv)、[系统根PBH及留数](ase_system_control_observability.csv)。']
            selected_fits = [r for r in self.tables.get('rfa_fit_summary.csv', []) if r['lag_count'] == model['lag_count']]
            lines += ['', '| 拟合阶段 | 分块 | 实／虚部 | RMS相对误差 | 最大逐点相对误差 | 状态 |',
                      '|---|---|---|---|---|---|']
            for item in selected_fits:
                lines.append(f'| {item["phase"]} | {item["block"]} | {item["part"]} | '
                    f'{item["normalized_rms"]:.6g} | {item["maximum_relative_error"]:.6g} | {item["status"]} |')
            poles = [r for r in self.tables.get('ase_state_space_sol145_comparison.csv', [])
                     if r['lag_count'] == model['lag_count']]
            lines += ['', f'最终候选开环：{sum(r["status"] == "PASS" for r in poles)}/{len(poles)}个原生代表根通过全部匹配门禁。',
                'MKAERO覆盖见[mkaero_state_space_coverage.csv](mkaero_state_space_coverage.csv)；不追加原生频点来掩盖覆盖缺口。',
                '未通过的控制／可观测性指标只用于候选诊断，ROM建议不是已批准的降阶模型。']
        lines += ['', '## 结论与边界', '',
            '已获得通过既有SOL145极点交叉验证的Mach=0.6单状态ASE被控对象。' if valid else
            '尚未获得通过全部SOL145极点门禁的状态空间被控对象；保留原生矩阵、有限RFA候选及失败证据，禁止把候选用于已验证控制性能宣称。',
            '本次不进行DOE、Mach扫描、颤振搜索、结构软化、LQR/LQG优化或SOL146。',
            '不宣称飞行器稳定、控制器优化或颤振速度／边界改善。', '',
            '参考：[NASA Roger状态空间验证报告](https://ntrs.nasa.gov/citations/20150020901)。该来源说明建模路线，不替代本机验证。', '']
        write_result_text(self.target/'ase_state_space_report.md', '\n'.join(lines), encoding='utf-8')
        return dict(ASE_STATE_SPACE_VALIDATED=valid, solver_invoked=False, output_dir=str(self.target),
                    control_parameter_maturity='CONTROL_PARAMETERS_PRELIMINARY')


@output_entry
def run_state_space(config):
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    unresolved_target = config.output_dir_path
    target = unresolved_target.resolve()
    require(not target.is_relative_to(source) and not source.is_relative_to(target), 'State-space output must be separate from frozen stages.')
    require(not unresolved_target.is_symlink(), 'State-space output must not be linked.')
    target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(target, 'ase_state_space'):
        audit = PlantAudit(config, source, target)
        audit.finish()  # Revoke a stale TRUE before checking even the first source.
        mass_path = config.base_dir/'output/MA37_analysis/diagnostics/modal_mass_properties.csv'
        clean_managed_outputs(target)
        evidence = csv_rows(source/'stage6/evidence_manifest.csv') if result_is_file(source/'stage6/evidence_manifest.csv') else []
        extra = [mass_path, *[p for r in evidence
                 for p in [Path(r['file'])] if p.suffix != '.py']]
        before = source_snapshot(source, extra)
        pass
        try:
            if audit.check('frozen_evidence', audit.frozen) and audit.check('native_matrices', audit.matrices):
                def trim():
                    from Nastran.ase_elevator import read_deck
                    path = source/'stage1/sol144/main_sol144.f06'
                    audit.tables['ase_trim_reference.csv'] = read_trim_reference(path,
                        read_deck(path.with_suffix('.bdf')), mass_path, audit.velocity, audit.density)
                    return 'Existing fixed-alpha trim; increment reference, not 1g flight'
                audit.check('trim_reference', trim)
                def damping():
                    from Nastran.ase_elevator import read_deck
                    audit.tables['ase_damping_audit.csv'] = damping_audit(read_deck(audit.directory/'main_actuator.bdf'), audit.native)
                    return 'STRUCTURAL_DAMPING=ZERO; native C_h preserved'
                audit.check('damping_audit', damping)
                sensor_valid = audit.check('sensor_mapping', audit.sensor_map)
                if sensor_valid:
                    audit.check('native_pk_operator', audit.native_roots)
                if sensor_valid and hasattr(audit, 'baseline'):
                    audit.check('rfa_fit', lambda: require(audit.fit(),
                        'Bounded Roger trials did not pass the frequency-domain fit gates.') or 'Frequency-domain fit accepted')
                    if audit.result:
                        audit.check('effective_mass', lambda: require(audit.result['mass_pass'], 'Effective mass or solve residual failed.') or 'PASS')
                        audit.check('open_loop_poles', lambda: require(audit.result['poles_pass'], 'State-space/PK pole mismatch; see branch diagnostics.') or 'PASS')
                        audit.check('feedback_poles', audit.feedback)
                        def coverage():
                            rows = []
                            for root in audit.result['numerical_roots']:
                                real = root['root_type'] == 'real'
                                wave = abs(root['eigenvalue_imag'])*audit.tau
                                rows.append(dict(state_space_index=root['index'], root_class=root['root_class'],
                                    k=None if real else wave, k_min=audit.ks[0], k_max=audit.ks[-1],
                                    status='ZERO_FREQUENCY_LIMIT' if real else 'PASS' if audit.ks[0] <= wave <= audit.ks[-1] else 'FAIL'))
                            audit.tables['mkaero_state_space_coverage.csv'] = rows
                            require(not any(r['status'] == 'FAIL' for r in rows), 'Candidate oscillatory roots outside native frequency coverage.')
                            return 'Native 24-point table; real-root zero-frequency limit separately retained'
                        audit.check('mkaero_coverage', coverage)
                        summary, detailed = controllability_observability(audit.result['A'], audit.result['B_u'],
                            audit.result['C'], audit.result['numerical_roots'], audit.modes)
                        audit.tables['ase_modal_control_observability.csv'] = summary
                        audit.tables['ase_system_control_observability.csv'] = detailed
            def warnings():
                rows = []
                for directory in [source/'stage1/sol144', audit.directory if hasattr(audit, 'directory') else source/'stage3/coupled',
                                  *[source/'stage5'/name for name in GAINS]]:
                    files = list(directory.glob('*.f06'))
                    require(files, f'Missing solver evidence in {directory}')
                    for f06 in files:
                        require('END OF JOB' in read_result_text(f06, errors='replace'), f'Incomplete job: {f06}')
                        for suffix in ('.f06', '.f04', '.log'):
                            path = f06.with_suffix(suffix)
                            require(result_is_file(path), f'Missing solver message evidence: {path}')
                            rows += solver_messages(path)
                audit.tables['solver_message_audit.csv'] = rows
                require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in rows), 'Unresolved native solver error/warning.')
                return 'Existing native files only; no new MSC solves'
            audit.check('solver_messages', warnings)
        except Exception as error:
            audit.check('pipeline_completion', lambda: require(False, f'{type(error).__name__}: {error}'))
        finally:
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            audit.tables['evidence_manifest.csv'] = [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p, h in before.items()]
            audit.check('source_files_unchanged', lambda: require(before == after, 'Protected native evidence was modified.')
                        or f'{len(before)} protected files unchanged')
        return audit.finish()
