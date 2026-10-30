
from Nastran.output_layout import read_result_text
import tempfile
import unittest

from Nastran.output_layout import locate_result
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Nastran.ase_actuator import actuator_parameters
from Nastran.ase_rfa_validation import ConversionAudit, hard_gate, run_rfa_validation
from Nastran.rfa_conversion import (
    VariableProjection, conversion_settings, method_continuation, optimize_lags,
    near_repeated_groups, pk_operator, pk_root, pole_errors, realization_closure, residual_audit,
    subspace_mac,
)
from Nastran.roger_rfa import evaluate, realize


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.k = np.geomspace(1e-5, 15., 24)
        self.beta = np.array([.03, .2, 1.5, 8.])
        self.coeff = np.random.default_rng(38).normal(size=(7, 2, 3))*.001
        self.samples = evaluate(self.coeff, self.beta, 1j*self.k)
        self.settings = conversion_settings({})
        self.training = [i for i in range(24) if i+1 not in self.settings['holdout_indices']]

    def test_free_coefficients_and_control_column_reproduce_known_roger(self):
        p = VariableProjection(self.k, self.samples, self.training, self.settings)
        coeff, audit = p.fit(self.beta)
        np.testing.assert_allclose(coeff, self.coeff, rtol=1e-9, atol=1e-11)
        self.assertTrue(all(x['rank'] == 7 for x in audit))
        summary, _ = residual_audit(self.k, self.samples, evaluate(coeff, self.beta, 1j*self.k), self.settings)
        self.assertTrue(all(r['status'] == 'PASS' for r in summary))

    def test_holdout_gaf_is_not_read_by_shared_beta_optimization(self):
        altered = self.samples.copy()
        altered[np.array(self.settings['holdout_indices'])-1] *= 1e12
        a = VariableProjection(self.k, self.samples, self.training, self.settings)
        b = VariableProjection(self.k, altered, self.training, self.settings)
        self.assertEqual(a.objective(np.log(self.beta)), b.objective(np.log(self.beta)))
        np.testing.assert_array_equal(a.fit(self.beta)[0], b.fit(self.beta)[0])

    def test_physical_block_priority_does_not_depend_on_scale_or_element_count(self):
        altered = self.samples.copy()
        altered[:, :, :2] *= 1e10
        a = VariableProjection(self.k, self.samples, self.training, self.settings)
        b = VariableProjection(self.k, altered, self.training, self.settings)
        probe = np.log(self.beta*1.2)
        self.assertAlmostEqual(a.objective(probe), b.objective(probe), places=12)
        broken = self.samples.copy()
        broken[:, :, -1] *= 1.3
        summaries, _ = residual_audit(self.k, self.samples, broken, self.settings)
        self.assertTrue(all(r['status'] == 'FAIL' for r in summaries if 'CONTROL' in r['block']))
        self.assertTrue(all(r['status'] == 'PASS' for r in summaries if 'CONTROL' not in r['block']))

    def test_near_zero_dual_gate_keeps_raw_relative_error_and_absolute_limit(self):
        target = np.ones((24, 2, 3), complex)*(1+1j)
        target[0] = 1e-7*(1+1j)
        fitted = target.copy()
        fitted[0] += 5e-6j
        summary, points = residual_audit(self.k, target, fitted, self.settings)
        point = next(r for r in points if r['block'] == 'CONTROL' and r['part'] == 'imag' and r['frequency_index'] == 1)
        self.assertEqual(point['gate'], 'NEAR_ZERO_ABSOLUTE')
        self.assertGreater(point['relative_residual'], 40)
        self.assertEqual(point['status'], 'PASS')
        self.assertTrue(all(r['status'] == 'PASS' for r in summary))
        fitted[0] += .001j
        summary, _ = residual_audit(self.k, target, fitted, self.settings)
        self.assertTrue(any(r['status'] == 'FAIL' for r in summary))

    def test_finite_budgets_and_nonzero_mode_weights(self):
        for data in (dict(lag_counts=[]), dict(lag_counts=[14]), dict(mode_weights=[0.]),
                     dict(optimizer_max_iterations=101), dict(optimizer_max_evaluations=1501),
                     dict(rms_tolerance=.02), dict(point_tolerance=.1)):
            with self.assertRaises(ValueError):
                conversion_settings(data)
        settings = conversion_settings(dict(optimizer_max_iterations=1, optimizer_max_evaluations=15))
        projection = VariableProjection(self.k, self.samples, self.training, settings)
        beta, histories = optimize_lags(projection, 4, self.k, settings)
        self.assertEqual(len(histories), 3)
        self.assertTrue(all(r['evaluations'] <= 15 for r in histories))
        self.assertTrue(np.all(beta > 0))
        self.assertTrue(np.all(np.diff(np.log(beta)) >= np.log(1.05)-1e-9))

    def test_initial_and_optimized_diagnostics_reference_their_own_coefficients(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audit = ConversionAudit(SimpleNamespace(ase_rfa_validation=dict(lag_counts=[4])),
                                    root/'native', root/'old', root)
            audit.native.ks, audit.native.samples, audit.native.tau = self.k, self.samples, .2
            audit.training = np.asarray(self.training)
            audit.holdout = np.asarray(self.settings['holdout_indices'])-1
            with patch('Nastran.ase_rfa_validation.optimize_lags', return_value=(self.beta, [])):
                audit.fit()
            initial_beta = np.geomspace(self.k[0], self.k[-1], 4)
            initial_coeff, _ = VariableProjection(self.k, self.samples, self.training,
                                                  self.settings).fit(initial_beta)
            rows = audit.tables['rfa_lag_order_comparison.csv']
            for row in rows:
                initial = row['phase'].startswith('LOG_INITIAL')
                beta = initial_beta if initial else self.beta
                coeff = initial_coeff if initial else self.coeff
                np.testing.assert_allclose(np.fromstring(row['beta'], sep=';'), beta)
                np.testing.assert_allclose(np.fromstring(row['lag_poles_per_s'], sep=';'), -beta/.2)
                self.assertAlmostEqual(row['coefficient_norm'], np.linalg.norm(coeff), places=8)
            self.assertTrue(any(r['phase'] == 'LOG_INITIAL_HOLDOUT' for r in rows))

    def test_pk_frequency_operator_reproduces_known_damped_root(self):
        m, c, k = np.eye(1), np.array([[.4]]), np.array([[100.]])
        q, tau = 2., .2
        aero = lambda wave: np.array([[.1+1j*.01*wave]])
        damping, stiffness = .4-q*tau*.01, 100-q*.1
        expected = complex(-damping/2, np.sqrt(stiffness-damping**2/4))
        result = pk_root(expected, np.ones(1), aero, m, c, k, q, tau)
        self.assertTrue(result['converged'])
        self.assertLess(abs(result['pole']-expected), 1e-10)
        self.assertLess(np.linalg.norm(pk_operator(expected, expected.imag*tau, aero, m, c, k, q, tau)), 1e-10)
        error = pole_errors(expected, complex(-expected.real, expected.imag), 1.)
        self.assertEqual(error['status'], 'FAIL')
        self.assertIn('GROWTH_SIGN_MISMATCH', error['reason'])

    def test_final_matrix_recovery_includes_control_acceleration_and_command(self):
        params = actuator_parameters(dict(actuator_natural_frequency_hz=20., actuator_damping_ratio=.7,
            actuator_dc_gain=1., actuator_parameter_status='VERIFICATION_ONLY'))
        mass, damping, stiffness = np.diag([2., 3.]), np.diag([.1, .2]), np.diag([30., 60.])
        a, b, effective, _ = realize(mass, damping, stiffness, self.coeff, self.beta, 7., .2, params)
        recovered, rows = realization_closure(a, b, effective, mass, damping, stiffness,
            self.coeff, self.beta, self.k[[0, 8, 15, 23]], 7., .2, params)
        np.testing.assert_allclose(recovered, evaluate(self.coeff, self.beta, 1j*self.k[[0, 8, 15, 23]]),
                                   rtol=1e-7, atol=1e-9)
        self.assertTrue(all(r['status'] == 'PASS' for r in rows))
        broken = a.copy()
        broken[2:4, -2] *= 1.1
        _, rows = realization_closure(broken, b, effective, mass, damping, stiffness,
            self.coeff, self.beta, self.k[[8, 15]], 7., .2, params)
        self.assertTrue(any(r['status'] == 'FAIL' and r['block'] == 'CONTROL' for r in rows))

    def test_method_extension_matches_when_pk_and_roger_equations_are_identical(self):
        coeff = np.array([[[.1, .2]], [[.01, .03]], [[0., 0.]], [[0., 0.]]])
        seed = complex(-.198, np.sqrt(99.8-.198**2))
        pole, _, path = method_continuation(seed, np.ones(1), coeff, [.3],
            np.eye(1), np.array([[.4]]), np.array([[100.]]), 2., .2)
        self.assertLess(abs(pole-seed), 1e-8)
        self.assertEqual(len(path), 5)
        self.assertTrue(all(r['status'] == 'PASS' for r in path))

    def test_rigid_real_is_diagnostic_without_deleting_positive_growth(self):
        root = dict(root_class='RIGID_REAL', root_type='real', eigenvalue_real=.0005, eigenvalue_imag=0.)
        self.assertFalse(hard_gate(root))
        self.assertEqual(root['eigenvalue_real'], .0005)
        root.update(root_class='ELASTIC_COMPLEX', root_type='oscillatory', eigenvalue_imag=40.)
        self.assertTrue(hard_gate(root))

    def test_missing_evidence_revokes_old_true_preserves_original_and_never_runs_msc(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root/'candidate'
            target = original/'rfa_conversion_diagnostics'
            target.mkdir(parents=True)
            (original/'ase_state_space.npz').write_bytes(b'protected original candidate')
            (target/'rfa_conversion_validation_summary.csv').write_text('ASE_STATE_SPACE_VALIDATED,TRUE')
            config = SimpleNamespace(base_dir=root, output_dir_path=original, ase_rfa_validation={},
                                     ase_elevator=dict(coupling_result_dir='missing'))
            with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('No MSC')):
                result = run_rfa_validation(config)
            self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])
            self.assertFalse(result['solver_invoked'])
            self.assertEqual((original/'ase_state_space.npz').read_bytes(), b'protected original candidate')
            self.assertIn('FALSE', read_result_text(target/'rfa_conversion_validation_summary.csv'))
            self.assertIn('NOT_RUN', read_result_text(target/'rfa_pk_closure_comparison.csv'))

    def test_cli_dispatch_is_before_model_generation(self):
        from config import ProjectConfig
        from main import run_case_from_config
        config = ProjectConfig(analysis_solution='ase_rfa_validation')
        with patch('Nastran.ase_rfa_validation.run_rfa_validation', return_value={'solver_invoked': False}) as call:
            self.assertEqual(run_case_from_config.__wrapped__(config), {'solver_invoked': False})
            call.assert_called_once_with(config)

    def test_pk_failure_blocks_realization_and_pole_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = SimpleNamespace(ase_rfa_validation={})
            audit = ConversionAudit(config, root/'native', root/'old', root)
            audit.candidates = [dict(count=4, fit_pass=True, objective=1.)]
            with patch.object(audit, 'pk', return_value=False), \
                 patch.object(audit, 'realization', side_effect=AssertionError('F must not run')), \
                 patch.object(audit, 'poles', side_effect=AssertionError('G must not run')):
                audit.closures()
            self.assertEqual(audit.checks['E_rfa_pk']['status'], 'FAIL')
            self.assertEqual(audit.checks['F_realization']['status'], 'NOT_RUN')
            self.assertEqual(audit.checks['G_poles']['status'], 'NOT_RUN')
            self.assertFalse((root/'ase_state_space.npz').exists())

    def test_real_complex_mismatch_is_a_failure_not_a_division_by_zero(self):
        errors = pole_errors(complex(-.1, 10.), complex(.001, 0.), 1.)
        self.assertEqual(errors['status'], 'FAIL')
        self.assertIsNone(errors['numerical_g'])

    def test_near_repeated_modes_use_full_mass_weighted_subspace_not_single_mac(self):
        x = np.eye(3)[:, :2]
        y = x@np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
        mass = np.diag([1., 4., 9.])
        self.assertAlmostEqual(subspace_mac(x, y, mass), 1.)
        self.assertEqual(subspace_mac(x, np.column_stack([x[:, 0], x[:, 0]]), mass), 0.)
        rows = [dict(root_type='oscillatory', root_class='ELASTIC_COMPLEX',
                     eigenvalue_real=-.1, eigenvalue_imag=10.+i*1e-6) for i in range(2)]
        rows.append(dict(root_type='real', root_class='RIGID_REAL',
                         eigenvalue_real=.001, eigenvalue_imag=0.))
        self.assertEqual(near_repeated_groups(rows), [[0, 1]])


class NativeReadOnlyIntegration(unittest.TestCase):
    @unittest.skipUnless(Path('output/MA37_ase_state_space/rfa_conversion_diagnostics/evidence_manifest.csv').exists(),
                         'Native staged diagnostic evidence is unavailable.')
    def test_native_matrices_sources_and_failed_stage_are_not_replaced_or_promoted(self):
        from Nastran.ase_actuator import csv_rows, read_matrices
        from Nastran.ase_validation import file_hash
        directory = Path('output/MA37_ase_state_space/rfa_conversion_diagnostics')
        with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('No MSC')):
            manifest = csv_rows(directory/'evidence_manifest.csv')
            self.assertGreater(len(manifest), 500)
            for row in manifest:
                self.assertEqual(row['status'], 'PASS')
                self.assertEqual(row['sha256_before'], row['sha256_after'])
                if Path(row['file']).is_file():
                    self.assertEqual(file_hash(row['file']), row['sha256_after'])
            raw = read_matrices(Path('output/MA37_ase/stage3/coupled/native_matrices.op4'))
            with np.load(locate_result(directory/'native_generalized_matrices.npz')) as exported:
                for key, name in [('M_h', 'MHH'), ('C_h', 'BHH'), ('K_h', 'KHH')]:
                    np.testing.assert_array_equal(exported[key], raw[name][:50, :50])
            summary = {r['check']: r for r in csv_rows(directory/'rfa_conversion_validation_summary.csv')}
            self.assertEqual(summary['frozen_evidence']['status'], 'PASS')
            self.assertEqual(summary['H_evidence']['status'], 'PASS')
            if summary['C_candidate_fit']['status'] != 'PASS':
                self.assertEqual(summary['E_rfa_pk']['status'], 'NOT_RUN')
                self.assertEqual(summary['F_realization']['status'], 'NOT_RUN')
                self.assertFalse((directory/'ase_state_space.npz').exists())
            self.assertTrue(all(r['ASE_SINGLE_POINT_VALIDATED'] == 'TRUE' for r in
                csv_rows(Path('output/MA37_ase/stage6/ase_single_point_validation_summary.csv'))))


if __name__ == '__main__':
    unittest.main()
