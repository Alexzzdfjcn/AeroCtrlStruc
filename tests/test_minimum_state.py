
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_minimum_state import MinimumStateAudit, ms_settings
from Nastran.minimum_state import MinimumStateFit, evaluate, realize, realization_closure
from Nastran.rfa_conversion import conversion_settings


def known_model(n=6, r=2):
    rng = np.random.default_rng(543)
    return dict(polynomial=rng.normal(size=(3, n, n+1))*.003,
        D=rng.normal(size=(n, r))*.1, E=rng.normal(size=(r, n+1))*.1,
        beta=np.geomspace(.8, 8., r))


class MinimumStateTests(unittest.TestCase):
    def test_factorized_lag_residues_are_rank_one(self):
        model = known_model()
        p = 1j*np.array([.3, 1., 3., 9.])
        explicit = np.stack([model['polynomial'][0]+z*model['polynomial'][1]+z*z*model['polynomial'][2]
            +sum(np.outer(model['D'][:, j], model['E'][j])*z/(z+b) for j,b in enumerate(model['beta'])) for z in p])
        np.testing.assert_allclose(evaluate(model, p), explicit, atol=1e-14)

    def test_alternating_fit_recovers_known_ms_and_control_column(self):
        model = known_model()
        k = np.geomspace(.2, 15., 24)
        q = evaluate(model, 1j*k)
        fitter = MinimumStateFit(k, q, np.arange(len(k)), conversion_settings({}))
        fit, audit = fitter.alternate(model['beta'], model['D'].copy(), 20)
        np.testing.assert_allclose(evaluate(fit, 1j*k), q, rtol=1e-8, atol=1e-10)
        self.assertLess(audit['objective'], 1e-15)
        self.assertEqual(fit['E'].shape, (2, 7))

    def test_holdout_changes_do_not_change_training(self):
        model = known_model()
        k = np.geomspace(.2, 15., 24)
        q = evaluate(model, 1j*k)
        train = np.arange(0, len(k), 2)
        a = MinimumStateFit(k, q, train, conversion_settings({}))
        q[1::2] *= 1e7
        b = MinimumStateFit(k, q, train, conversion_settings({}))
        aa, _ = a.alternate(model['beta'], model['D'].copy(), 10)
        bb, _ = b.alternate(model['beta'], model['D'].copy(), 10)
        for key in aa:
            np.testing.assert_array_equal(aa[key], bb[key])

    def test_rank_capacity_is_a_lower_bound_not_a_fit_claim(self):
        model = known_model()
        k = np.geomspace(.2, 15., 24)
        fitter = MinimumStateFit(k, evaluate(model, 1j*k), np.arange(len(k)), conversion_settings({}))
        fit, audit = fitter.alternate(model['beta'], model['D'].copy(), 10)
        capacity = fitter.capacity_audit(2)
        self.assertLessEqual(capacity['training_objective_lower_bound'], audit['objective']+1e-12)
        self.assertLess(capacity['training_objective_lower_bound'], 1e-20)
        self.assertIn('NECESSARY_NOT_SUFFICIENT', capacity['scope'])

    def test_rank_and_effective_mass_failures_are_not_regularized(self):
        from Nastran.minimum_state import scaled_solve
        with self.assertRaises(ValueError):
            scaled_solve(np.zeros((10,2)), np.ones((10,1)))
        model = known_model()
        model['polynomial'][2,:,:6] = np.eye(6)
        actor = dict(omega_rad_s=20., damping_ratio=.7, dc_gain=1.)
        with self.assertRaises(ValueError):
            realize(np.eye(6), np.zeros((6,6)), np.eye(6), model, 1., 1., actor)

    def test_reference_preparation_removes_stale_managed_op4_only(self):
        from Nastran.elastic_ms_reference import prepare_reference
        config = ProjectConfig.from_json('project_config_ase_minimum_state.json')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native,source,target = root/'native',root/'source',root/'target'
            (native/'coupled').mkdir(parents=True)
            source.mkdir();target.mkdir()
            for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf'):
                (native/'coupled'/name).write_text('$ frozen\n')
                (source/name).write_text('$ frozen\n')
            ks = np.geomspace(1e-5,14.33452,36)
            np.savez(native/'native_generalized_matrices.npz', k=ks)
            (target/'gaf_01.op4').write_text('stale matrix')
            (target/'unmanaged.op4').write_text('keep')
            plan = [dict(k_written=str(k), role='TRAIN') for k in ks]
            with patch('Nastran.elastic_ms_reference.csv_rows', return_value=plan):
                prepare_reference(config,native,source,target)
            self.assertFalse((target/'gaf_01.op4').exists())
            self.assertEqual(read_result_text(target/'unmanaged.op4'), 'keep')
            text = read_result_text(target/'main_sol145.bdf')
            self.assertIn('IKBAR=NINT(1.E8*KBAR)', text)
            self.assertNotIn('TFL', text)

    def test_realization_and_command_schur_closure(self):
        model = known_model()
        n = 6
        actor = dict(omega_rad_s=2*np.pi*20, damping_ratio=.7, dc_gain=1.)
        m, c, st = np.eye(n), np.zeros((n,n)), np.diag(np.linspace(20., 50., n)**2)
        a,b,eff,audit = realize(m,c,st,model,2.,.02,actor)
        self.assertEqual(a.shape, (2*n+2+2, 2*n+2+2))
        rows = realization_closure(a,b,eff,m,c,st,model,np.geomspace(.2,15.,24),2.,.02,actor)
        self.assertTrue(all(r['status'] == 'PASS' for r in rows))
        self.assertLess(audit['linear_solve_relative_residual'], 1e-10)
        poles = np.linalg.eigvals(a)
        expected = -actor['damping_ratio']*actor['omega_rad_s']+1j*actor['omega_rad_s']*np.sqrt(1-.7**2)
        self.assertLess(np.min(abs(poles-expected)), 1e-9)

    def test_wrong_control_port_does_not_pass_realization(self):
        model = known_model()
        m,c,st = np.eye(6),np.zeros((6,6)),np.eye(6)*100.
        actor = dict(omega_rad_s=20., damping_ratio=.7, dc_gain=1.)
        a,b,eff,_ = realize(m,c,st,model,2.,.02,actor)
        b[:12] *= 1.2
        rows = realization_closure(a,b,eff,m,c,st,model,[1.,3.],2.,.02,actor)
        self.assertTrue(any(r['status'] == 'FAIL' for r in rows))

    def test_orders_band_and_cli_config_are_frozen(self):
        with self.assertRaises(ValueError):
            ms_settings(dict(denominator_counts=[14]))
        with self.assertRaises(ValueError):
            ms_settings(dict(k_min=1e-5))
        config = ProjectConfig.from_json('project_config_ase_minimum_state.json')
        config.validate()
        self.assertEqual(config.analysis_solution, 'ase_elastic_minimum_state')

    def test_failed_gate_revokes_previous_true_and_does_not_export(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_ase_minimum_state.json')
            config.output_dir = directory
            audit = MinimumStateAudit(config)
            audit.checks = {k: dict(status='PASS', reason='synthetic') for k in
                ('frozen_evidence','reference_36','native_coordinate_alignment','independent_ms_fit',
                 'elastic_ms_pk','state_space_realization','state_space_poles','source_files_unchanged')}
            audit.checks['independent_ms_fit']['status'] = 'FAIL'
            result = audit.finish()
            self.assertFalse(result['MS_FREQUENCY_MODEL_VALIDATED'])
            self.assertFalse(result['ELASTIC_ASE_STATE_SPACE_VALIDATED'])
            self.assertFalse((Path(directory)/'elastic_ase_minimum_state.npz').exists())

    def test_generation_interface_does_not_call_solver(self):
        from main import run_case_from_config
        config = ProjectConfig.from_json('project_config_ase_minimum_state.json')
        with patch('Nastran.ase_minimum_state.run_minimum_state') as run:
            run_case_from_config.__wrapped__(config, run_sol144=False)
            run.assert_called_once_with(config, run_requested=False)


if __name__ == '__main__':
    unittest.main()
