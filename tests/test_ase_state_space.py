
from Nastran.output_layout import read_result_text
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import linalg

from config import ProjectConfig
from Nastran.ase_actuator import actuator_parameters, theoretical_poles
from Nastran.ase_state_space import (
    PlantAudit, REQUIRED, compare_poles, matrix_audit, read_trim_reference,
    run_state_space, sensor_output, total_validated, clean_managed_outputs,
    damping_audit, native_operator_audit, controllability_observability,
)
from Nastran.roger_rfa import (
    evaluate, fit_errors, fit_roger, frequency_weights, low_frequency_constraints,
    realize, settings_from_dict,
)


def parameters():
    return actuator_parameters(dict(actuator_natural_frequency_hz=20.,
        actuator_damping_ratio=.7, actuator_dc_gain=1., actuator_parameter_status='VERIFICATION_ONLY'))


class RogerTests(unittest.TestCase):
    def test_real_coefficient_fit_includes_control_column(self):
        k, beta = np.geomspace(1e-5, 10, 24), np.array([.01, .1, 1., 4.])
        rng = np.random.default_rng(41)
        coefficients = rng.normal(size=(7, 2, 3))
        q = evaluate(coefficients, beta, 1j*k)
        fit, info = fit_roger(k, q, beta, settings_from_dict({}))
        np.testing.assert_allclose(evaluate(fit, beta, 1j*k), q, rtol=1e-6, atol=1e-8)
        self.assertFalse(np.iscomplexobj(fit))
        self.assertEqual(info['constraint_source'], 'DERIVED_LOWEST_THREE_K')
        self.assertGreater(np.linalg.norm(fit[:, :, -1]), 0)

    def test_low_frequency_values_are_derived_and_frequency_weights_integrate(self):
        k = np.geomspace(1e-5, 10, 24)
        q = (2+3j*k+4*(1j*k)**2)[:, None, None]
        constant, slope = low_frequency_constraints(k, q)
        self.assertAlmostEqual(constant.item(), 2.)
        self.assertAlmostEqual(slope.item(), 3.)
        self.assertAlmostEqual(frequency_weights(k, 'log_interval').sum(), 1.)

    def test_control_block_error_not_hidden_by_large_structure(self):
        k = np.geomspace(1e-5, 10, 24)
        q = np.ones((24, 8, 9), complex)*(1+1j)
        q[:, :, :8] *= 1e9
        fitted = q.copy()
        fitted[:, :, -1] *= 1.2
        summary, _ = fit_errors(k, q, fitted, rigid_count=6, settings=settings_from_dict({}))
        self.assertTrue(all(r['status'] == 'PASS' for r in summary if 'CONTROL' not in r['block']))
        self.assertTrue(all(r['status'] == 'FAIL' for r in summary if 'CONTROL' in r['block']))

    def test_finite_cap_positive_lags_and_holdout_sources(self):
        for data in [dict(lag_count_candidates=[13]), dict(lag_count_candidates=[6, 6]),
                     dict(lag_parameters=[-1.]), dict(real_weight=0.), dict(polynomial_order=3)]:
            with self.assertRaises(ValueError):
                settings_from_dict(data)
        k = np.geomspace(1e-5, 1, 24)
        with self.assertRaisesRegex(ValueError, 'retain'):
            fit_roger(k, np.ones((24, 2, 3)), [1.], settings_from_dict({}), training=list(range(2, 24)))

    def test_realization_frequency_response_and_control_acceleration(self):
        n, tau, pressure = 2, .2, 7.
        m, d, stiffness = np.diag([2., 3.]), np.diag([.1, .2]), np.diag([30., 60.])
        beta = np.array([.2, 1.])
        rng = np.random.default_rng(13)
        coeff = rng.normal(size=(5, n, n+1))*.002
        params = parameters()
        a, b, effective, audit = realize(m, d, stiffness, coeff, beta, pressure, tau, params)
        np.testing.assert_allclose(effective, m-pressure*tau*tau*coeff[2, :, :n])
        self.assertLess(audit['linear_solve_relative_residual'], 1e-12)
        self.assertGreater(np.linalg.norm(b[n:2*n]), 0)
        for omega in [1., 7., 50.]:
            s = 1j*omega
            q = evaluate(coeff, beta, [s*tau])[0]
            actuator = params['dc_gain']*params['omega_rad_s']**2/(s*s+2*params['damping_ratio']*params['omega_rad_s']*s+params['omega_rad_s']**2)
            expected = linalg.solve(s*s*m+s*d+stiffness-pressure*q[:, :n], pressure*q[:, n]*actuator)
            computed = linalg.solve(s*np.eye(len(a))-a, b)[:n, 0]
            np.testing.assert_allclose(computed, expected, rtol=1e-10, atol=1e-12)

    def test_zero_aero_keeps_actuator_poles_hz_to_rad_and_no_extra_mass(self):
        params = parameters()
        a, b, effective, _ = realize(np.eye(2), np.zeros((2, 2)), np.diag([2., 3.]),
            np.zeros((4, 2, 3)), [.3], 8971.365, .1, params)
        poles = linalg.eigvals(a)
        for theory in theoretical_poles(params):
            self.assertLess(min(abs(poles-theory)), 1e-10)
        np.testing.assert_array_equal(effective, np.eye(2))
        self.assertEqual(b[-1, 0], params['omega_rad_s']**2)


class PlantTests(unittest.TestCase):
    def test_near_repeated_control_metrics_are_subspace_not_unique_root(self):
        a, b, c = np.diag([-.2, -.2, -.3, -.4]), np.array([[1.], [0.], [0.], [0.]]), np.array([[0., 1., 0., 0.]])
        rows = []
        for i, value in enumerate(np.diag(a)):
            rows.append(dict(index=i, eigenvalue_real=value, eigenvalue_imag=0., root_class='RIGID_REAL',
                coordinates=np.eye(4)[:, i], left_vector=np.eye(4)[:, i], matching_vector=np.eye(4)[:, i]))
        _, audit = controllability_observability(a, b, c, rows, [dict(frequency_hz=0.)]*4)
        self.assertIsNone(audit[0]['controllability'])
        self.assertIsNone(audit[0]['residue_real'])
        self.assertEqual(audit[0]['right_subspace_dimension'], 2)
        self.assertEqual(audit[0]['subspace_input_projection_norm'], 1.)
        self.assertEqual(audit[0]['subspace_sensor_projection_norm'], 1.)

    def test_pk_operator_uses_half_chord_and_damping_over_k(self):
        k = np.array([.1, .3, .6, 1.])
        samples = (1j*k*(1+.3*k))[:, None, None]
        pole, pressure, tau = complex(-.3, .8), 2., 1.
        native = dict(MHH=np.eye(1), BHH=np.array([[.6+pressure*(1+.3*.8)]]),
                      KHH=np.array([[abs(pole)**2]]))
        roots = [dict(branch=1, eigenvalue_real=pole.real, eigenvalue_imag=pole.imag,
            root_type='oscillatory', root_class='ELASTIC_COMPLEX', coordinates=np.ones(1),
            vector_origin='NATIVE')]
        with patch('Nastran.ase_state_space.zero_frequency_operator',
                   return_value=(native['KHH'], native['BHH'], native['MHH'])):
            audit = native_operator_audit(roots, Path('.'), native, k, samples, pressure, tau)
        self.assertEqual(audit[0]['status'], 'PASS')
        self.assertLess(audit[0]['operator_residual'], 1e-12)

    def test_trim_rates_are_not_attitudes_and_load_factor_not_angle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trim.f06'
            path.write_text(' 5001 ANGLEA RIGID BODY FIXED 1.745329E-01 RADIANS\n'
                ' 5002 PITCH RIGID BODY FIXED 0.000000E+00 NONDIMEN. RATE\n'
                ' 5003 URDD3 RIGID BODY FREE -2.623278E-01 LOAD FACTOR\n'
                ' 5004 URDD5 RIGID BODY FIXED 0.000000E+00 RAD/S/S\n'
                ' 6001 ELEV CONTROL SURFACE FREE -1.127085E-01 RADIANS\n')
            mass = Path(directory)/'mass.csv'
            mass.write_text('component,total_mass_kg,cg_x_m,cg_y_m,cg_z_m,ixx_kg_m2,iyy_kg_m2,izz_kg_m2\n'
                            'TOTAL,79000,17,0,0,1,2,3\n')
            deck = SimpleNamespace(trims={1:SimpleNamespace(labels=['ANGLEA', 'PITCH', 'URDD5'],
                uxs=[math.pi/18, 0., 0.], mach=.6, q=8971.365)})
            rows = read_trim_reference(path, deck, mass, 184.8393, .52517)
            by_name = {r['quantity']:r for r in rows}
            self.assertEqual(by_name['pitch_attitude']['status'], 'NOT_AVAILABLE')
            self.assertAlmostEqual(by_name['normal_load_factor']['value'], .2623278)
            self.assertEqual(by_name['PITCH']['unit'], 'NONDIMEN. RATE')
            self.assertNotIn('URDD3_deg', by_name)

    def test_native_zero_damping_audit_rejects_silent_modal_damping(self):
        model = SimpleNamespace(card_count={}, params={}, materials={},
            case_control_deck=SimpleNamespace(subcases={}))
        native = dict(BHH=np.zeros((52, 52)))
        self.assertEqual(damping_audit(model, native)[-1]['value'], 'ZERO')
        model.case_control_deck.subcases[1] = SimpleNamespace(params={'SDAMPING': [1]})
        with self.assertRaisesRegex(ValueError, 'zero-damping'):
            damping_audit(model, native)

    def test_cleanup_only_known_new_outputs_and_missing_evidence_revokes_true(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'ase_state_space.npz').write_text('old candidate')
            (root/'user_note.txt').write_text('keep')
            clean_managed_outputs(root)
            self.assertTrue((root/'ase_state_space.npz').exists())
            self.assertFalse((root/'results_analysis'/'ase_state_space.npz').exists())
            self.assertTrue((root/'user_note.txt').exists())
            config = SimpleNamespace(base_dir=root, ase_elevator=dict(coupling_result_dir='missing'),
                                     output_dir_path=root/'candidate')
            with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('No MSC')):
                result = run_state_space(config)
            self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])
            self.assertFalse(result['solver_invoked'])

    def test_sensor_rate_and_output_indices(self):
        sensor = np.arange(50.)
        c, d = sensor_output(50, 6, sensor)
        self.assertEqual(c.shape, (47, 402))
        np.testing.assert_array_equal(c[0, 50:100], sensor)
        self.assertEqual(np.count_nonzero(c[0, :50]), 0)
        self.assertEqual(d.shape, (47, 1))
        self.assertEqual(c[-2, -2], 1.)
        self.assertEqual(c[-1, -1], 1.)

    def test_asymmetric_aero_is_not_forced_symmetric(self):
        a = np.array([[1., 2.], [3., 4.]])
        self.assertEqual(matrix_audit('Q_hh', a, 'native.op4')['status'], 'PASS')
        self.assertEqual(matrix_audit('M_h', a, 'native.op4', True)['status'], 'FAIL')

    def test_growth_sign_and_real_complex_change_block_gate(self):
        native = [dict(branch=1, eigenvalue_real=1e-7, eigenvalue_imag=0., frequency_hz=0.,
            root_type='real', root_class='RIGID_REAL', matching_vector=np.array([1., 0.]), nastran_damping_g=None)]
        numerical = [dict(index=0, eigenvalue_real=-1e-7, eigenvalue_imag=0., frequency_hz=0.,
            root_type='real', root_class='RIGID_REAL', matching_vector=np.array([1., 0.]),
            g=None, zeta=None, P_RB=1., P_EL=0.)]
        result, _, passed = compare_poles(native, numerical, np.eye(2), 'zero')
        self.assertFalse(passed)
        self.assertIn('GROWTH_SIGN_MISMATCH', result[0]['reason'])
        numerical[0].update(eigenvalue_real=1e-7, eigenvalue_imag=1e-5, root_type='oscillatory', g=.02, zeta=-.01)
        result, _, passed = compare_poles(native, numerical, np.eye(2), 'zero')
        self.assertFalse(passed)
        self.assertIn('REAL_COMPLEX', result[0]['reason'])

    def test_all_gates_required_and_stale_true_revoked(self):
        checks = [dict(check=name, status='PASS') for name in REQUIRED]
        self.assertTrue(total_validated(checks))
        self.assertFalse(total_validated(checks[:-1]))
        with tempfile.TemporaryDirectory() as directory:
            audit = PlantAudit(SimpleNamespace(), Path(directory)/'frozen', Path(directory))
            audit.checks = checks
            self.assertTrue(audit.finish()['ASE_STATE_SPACE_VALIDATED'])
            audit.checks = []
            self.assertFalse(audit.finish()['ASE_STATE_SPACE_VALIDATED'])
            self.assertNotIn(',TRUE', read_result_text(Path(directory)/'ase_state_space_validation_summary.csv'))

    def test_read_only_dispatch_never_runs_solver_or_structure_generation(self):
        from main import run_case_from_config
        config = ProjectConfig.from_json('project_config_ase_state_space.json')
        with patch('Nastran.ase_state_space.run_state_space', return_value={'test': True}) as read_only, \
                patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('solver must not run')), \
                patch('main._run_case_from_config', side_effect=AssertionError('model must not regenerate')):
            self.assertEqual(run_case_from_config.__wrapped__(config, run_sol144=True), {'test': True})
            read_only.assert_called_once_with(config)

    def test_frozen_output_overlap_rejected(self):
        config = SimpleNamespace(base_dir=Path.cwd(), ase_elevator=dict(coupling_result_dir='output/MA37_ase'),
                                 output_dir_path=Path('output/MA37_ase/stage7'))
        with self.assertRaisesRegex(ValueError, 'separate'):
            run_state_space(config)

    @unittest.skipUnless(Path('output/MA37_ase/stage6/ase_single_point_validation_summary.csv').is_file(),
                         'Frozen MSC stage1-6 evidence not installed.')
    def test_actual_native_read_only_integration_no_solver_and_matrix_identity(self):
        from Nastran.ase_actuator import csv_rows, read_matrices
        config = ProjectConfig.from_json('project_config_ase_state_space.json')
        with tempfile.TemporaryDirectory() as directory:
            config.output_dir = directory
            with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('No new MSC')) as solver:
                result = run_state_space(config)
            solver.assert_not_called()
            with np.load(Path(directory)/'results_analysis'/'ase_state_space.npz') as archive:
                self.assertEqual(bool(archive['ASE_STATE_SPACE_VALIDATED']), result['ASE_STATE_SPACE_VALIDATED'])
                self.assertEqual(archive['A'].shape[0], 102+50*len(archive['lag_parameters']))
                self.assertEqual(archive['B_g'].shape[1], 0)
                raw = read_matrices(Path('output/MA37_ase/stage3/coupled/native_matrices.op4'))
                for key, source in [('M_h', 'MHH'), ('C_h', 'BHH'), ('K_h', 'KHH')]:
                    np.testing.assert_array_equal(archive[key], raw[source][:50, :50])
            frozen = csv_rows(Path(directory)/'evidence_manifest.csv')
            self.assertTrue(all(r['sha256_before'] == r['sha256_after'] and r['status'] == 'PASS' for r in frozen))
            self.assertEqual(len(csv_rows(Path(directory)/'ase_feedback_sol145_comparison.csv')), 275)


if __name__ == '__main__':
    unittest.main()
