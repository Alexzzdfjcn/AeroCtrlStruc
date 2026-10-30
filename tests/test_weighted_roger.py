import tempfile
import unittest
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_rfa_weighted import candidate_key, run_weighted_validation, native_low_frequency_audit
from Nastran.rfa_conversion import conversion_settings, realization_closure, residual_audit
from Nastran.roger_rfa import evaluate, realize
from Nastran.weighted_roger import (
    WeightedProjection, assemble, fixed_scales, frequency_profile, layout_masks,
    slope_audit, slope_edges, state_count, weighted_settings,
    training_residual,
)


class WeightedRogerTests(unittest.TestCase):
    def setUp(self):
        self.k = np.geomspace(1e-4, 10., 36)
        self.roles = np.array(['TRAIN']*36)
        self.roles[[3, 7, 11, 15, 19]] = 'OLD_HOLDOUT'
        self.roles[[24, 27, 30, 33]] = 'NEW_BLIND'
        self.training = np.flatnonzero(self.roles == 'TRAIN')
        self.edges = slope_edges(self.k, self.roles, .1, 'TRAINING')
        self.settings = weighted_settings({})
        self.conversion = conversion_settings({})
        self.beta = np.array([.02, 1.])
        rng = np.random.default_rng(8)
        self.coeff = rng.normal(size=(5, 8, 9))*.003
        self.q = evaluate(self.coeff, self.beta, 1j*self.k)

    def projection(self, q, layout='A', profile='uniform'):
        scales = fixed_scales(self.k, q, self.training, self.edges)
        weights, _ = frequency_profile(self.k[self.training], profile, self.settings)
        return WeightedProjection(self.k, q, self.training, self.edges, weights, scales,
                                  self.settings, self.conversion, layout_masks(8, layout)[0][1])

    def test_profiles_are_smooth_and_bounded(self):
        k = np.geomspace(1e-5, 10., 100)
        for method in ('uniform', 'low_frequency', 'residual_adaptive'):
            weights, raw = frequency_profile(k, method, self.settings, np.linspace(0, 10, 100))
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertTrue(np.isfinite(weights).all())
            self.assertTrue(np.all((raw >= 1) & (raw <= 5)))
            self.assertLess(np.max(abs(np.diff(raw))), 1.)
        _, low = frequency_profile(k, 'low_frequency', self.settings)
        self.assertTrue(np.all(np.diff(low) < 0))

    def test_roles_and_slopes_do_not_bridge_tests(self):
        self.assertEqual(len(self.training), 27)
        for i in self.edges:
            self.assertEqual(list(self.roles[i:i+2]), ['TRAIN', 'TRAIN'])
            self.assertLessEqual(self.k[i+1], .1)
        held = slope_edges(self.k, self.roles, .1, 'OLD_HOLDOUT')
        self.assertFalse(set(held) & set(self.edges))
        summary, points = slope_audit(self.k, self.q, self.q, self.roles, .1, self.conversion, 'NEW_BLIND')
        self.assertEqual(summary[0]['status'], 'NOT_APPLICABLE')
        self.assertFalse(points)

    def test_leakage_test_values_never_change_training(self):
        q = self.q.copy()
        q[self.roles != 'TRAIN'] *= 1e9
        first, second = self.projection(self.q), self.projection(q)
        c1, _ = first.fit(self.beta)
        c2, _ = second.fit(self.beta)
        np.testing.assert_array_equal(c1, c2)
        self.assertEqual(first.objective(np.log(self.beta)), second.objective(np.log(self.beta)))
        s1 = fixed_scales(self.k, self.q, self.training, self.edges)
        s2 = fixed_scales(self.k, q, self.training, self.edges)
        self.assertEqual(s1, s2)
        prediction = self.q*1.001
        r1 = training_residual(self.k, self.q, prediction, self.training, s1, self.settings)
        r2 = training_residual(self.k, q, prediction, self.training, s2, self.settings)
        w1, _ = frequency_profile(self.k[self.training], 'residual_adaptive', self.settings, r1)
        w2, _ = frequency_profile(self.k[self.training], 'residual_adaptive', self.settings, r2)
        np.testing.assert_array_equal(w1, w2)

    def test_recover_known_coefficients_with_slope_design(self):
        projection = self.projection(self.q)
        coeff, info = projection.fit(self.beta)
        np.testing.assert_allclose(coeff, self.coeff, rtol=1e-7, atol=1e-9)
        self.assertTrue(all(r['scaled_condition'] <= 1e8 for r in info))
        for block in projection.blocks:
            if block['name'] == 'EC':
                self.assertTrue(np.any(block['slope_factors'][1]))

    def test_objective_is_exact_final_coefficient_objective(self):
        projection = self.projection(self.q)
        beta = np.array([.03, .8])
        coeff, _ = projection.fit(beta)
        direct = 0.
        for block in projection.blocks:
            u, singular, vh, scale, _, _ = projection.design(beta, block)
            design = (u*singular)@vh*scale
            error = design@coeff[:, block['mask']]-block['values']
            direct += np.linalg.norm(error)**2
        self.assertAlmostEqual(projection.objective(np.log(beta)), direct, delta=max(1e-10, direct*1e-6))

    def make_model(self, n, layout, r=2):
        rng = np.random.default_rng(9)
        groups = []
        for index, (name, mask) in enumerate(layout_masks(n, layout)):
            beta = np.geomspace(.03, 2., r)*(1+.1*index)
            coeff = rng.normal(size=(3+r, n, n+1))*.001
            coeff[:, ~mask] = 0.
            groups.append(dict(name=name, mask=mask, beta=beta, coeff=coeff))
        return assemble(groups)

    def test_layout_masks_and_state_counts(self):
        for layout, multiplier in [('A', 50), ('B', 100), ('C', 144)]:
            model = self.make_model(50, layout, 6)
            self.assertEqual(state_count(model), 102+6*multiplier)
            coverage = sum(g['mask'].astype(int) for g in model['groups'])
            np.testing.assert_array_equal(coverage, 1)
        model = self.make_model(8, 'B')
        model['groups'][1]['mask'] |= model['groups'][0]['mask']
        with self.assertRaises(ValueError):
            assemble(model['groups'])

    def test_independent_lags_assemble_and_recover(self):
        for layout in ('A', 'B', 'C'):
            source = self.make_model(8, layout)
            q = evaluate(source, None, 1j*self.k)
            scales = fixed_scales(self.k, q, self.training, self.edges)
            weights, _ = frequency_profile(self.k[self.training], 'uniform', self.settings)
            groups = []
            for group in source['groups']:
                projection = WeightedProjection(self.k, q, self.training, self.edges, weights,
                    scales, self.settings, self.conversion, group['mask'])
                coeff, _ = projection.fit(group['beta'])
                groups.append({**group, 'coeff': coeff})
            np.testing.assert_allclose(evaluate(assemble(groups), None, 1j*self.k), q, atol=1e-8, rtol=1e-7)

    def test_final_A_B_schur_and_command_transfer_all_layouts(self):
        mass, damping, stiffness = np.eye(8), np.eye(8)*.02, np.diag(np.arange(1, 9)*10.)
        parameters = dict(omega_rad_s=20., damping_ratio=.7, dc_gain=1.)
        for layout in ('A', 'B', 'C'):
            model = self.make_model(8, layout)
            a, b, effective, info = realize(mass, damping, stiffness, model, None, 2., .05, parameters)
            self.assertEqual(len(a), state_count(model))
            recovered, rows = realization_closure(a, b, effective, mass, damping, stiffness, model,
                None, np.array([.01, .5, 2.]), 2., .05, parameters)
            self.assertTrue(all(r['status'] == 'PASS' for r in rows), rows)
            self.assertLess(info['linear_solve_relative_residual'], 1e-10)
            np.testing.assert_allclose(recovered, evaluate(model, None, 1j*np.array([.01, .5, 2.])), atol=1e-9)
            bad, _, _, _ = realize(mass, damping, stiffness, model, None, 2., .1, parameters)
            _, wrong = realization_closure(bad, b, effective, mass, damping, stiffness, model,
                None, np.array([.5]), 2., .05, parameters)
            self.assertTrue(any(r['status'] == 'FAIL' for r in wrong))

    def test_bad_control_and_cross_block_fail(self):
        for row, column in [(7, 8), (7, 0)]:
            bad = self.q.copy()
            bad[:, row, column] = 0
            summary, _ = residual_audit(self.k, self.q, bad, self.conversion)
            self.assertTrue(any(r['status'] == 'FAIL' for r in summary))

    def test_zero_slope_absolute_gate(self):
        q = np.ones_like(self.q)
        summary, _ = slope_audit(self.k, q, q, self.roles, .1, self.conversion, 'TRAINING')
        self.assertTrue(all(r['status'] == 'PASS' for r in summary))
        bad = q.copy()
        bad[:, 7, 8] += self.k*1e-3
        summary, _ = slope_audit(self.k, q, bad, self.roles, .1, self.conversion, 'TRAINING')
        self.assertTrue(any(r['status'] == 'FAIL' for r in summary))

    def test_native_plateau_is_reported_not_smoothed(self):
        q = self.q.copy()
        q[1] = q[0]
        before = q.copy()
        with tempfile.TemporaryDirectory() as temporary:
            rows = native_low_frequency_audit(Path(temporary), q, self.k, self.roles, .1)
        np.testing.assert_array_equal(q, before)
        first = [r for r in rows if r['k_left'] == self.k[0]]
        self.assertTrue(all(r['exact_equal'] and r['slope_norm'] == 0 for r in first))

    def test_precommitted_candidate_sort_and_config(self):
        candidates = [dict(state_count=200, objective=.1, id='a'), dict(state_count=100, objective=2., id='b')]
        self.assertEqual(sorted(candidates, key=candidate_key)[0]['id'], 'b')
        config = ProjectConfig.from_json('project_config_ase_rfa_weighted.json')
        config.validate()
        self.assertEqual(config.analysis_solution, 'ase_rfa_weighted_validation')

    def test_missing_evidence_revokes_old_true_without_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = ProjectConfig(analysis_solution='ase_rfa_weighted_validation', output_dir=str(root/'out'),
                q_inf=8971.365, ase_rfa_validation=dict(lag_counts=[6, 8, 10, 12]),
                ase_elevator=dict(coupling_result_dir=str(root/'source')))
            target = root/'out/weighted_roger_diagnostics'
            target.mkdir(parents=True)
            (target/'weighted_roger_validation_summary.csv').write_text('TRUE')
            with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('MSC forbidden')):
                result = run_weighted_validation(config)
            self.assertEqual(result['ASE_STATE_SPACE_VALIDATED'], 'FALSE')
            self.assertFalse(result['solver_invoked'])
            self.assertEqual(result['ROGER_MODEL_INADEQUATE_FOR_CURRENT_GAF'], 'FALSE')


if __name__ == '__main__':
    unittest.main()
