import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_actuator import theoretical_poles
from Nastran.ase_elastic import (ElasticAudit, close_pk, elastic_residual, extract_elastic,
    native_elastic_roots, run_elastic_state_space, state_pole_audit, target_band)
from Nastran.rfa_conversion import conversion_settings
from Nastran.roger_rfa import evaluate, realize


class ElasticASETests(unittest.TestCase):
    def test_native_principal_slices_and_control_column(self):
        mass = np.diag(np.arange(1, 51.))
        gaf = np.arange(2*50*50).reshape(2, 50, 50).astype(complex)
        data = dict(M_h=mass, C_h=mass*0, K_h=mass*7, k=np.array([1., 2.]),
                    Q_hh=gaf, Q_hdelta=np.arange(100.).reshape(2, 50, 1))
        elastic = extract_elastic(data)
        np.testing.assert_array_equal(elastic['M_ee'], mass[6:, 6:])
        np.testing.assert_array_equal(elastic['Q_ee'], gaf[:, 6:, 6:])
        np.testing.assert_array_equal(elastic['Q_edelta'], data['Q_hdelta'][:, 6:])
        self.assertEqual(elastic['Q_ee'].shape, (2, 44, 44))
        elastic['M_ee'][0, 0] = 999
        self.assertEqual(mass[6, 6], 7)

    def test_band_guards_do_not_reassign_roles(self):
        k = np.array([1e-5, .4, .79, .9, 1., 1.1, 1.21, 2.])
        roles = ['TRAIN', 'TRAIN', 'TRAIN', 'OLD_HOLDOUT', 'TRAIN', 'NEW_BLIND', 'TRAIN', 'TRAIN']
        indices, rows, band = target_band(k, [1/(2*np.pi)], [1/(2*np.pi)], 1., roles, .2)
        np.testing.assert_array_equal(indices, np.arange(2, 7))
        self.assertFalse(rows[0]['fitting_included'])
        self.assertEqual(rows[2]['reason'], 'REAL_SAMPLE_ENDPOINT_GUARD')
        self.assertEqual(rows[3]['original_role'], 'OLD_HOLDOUT')
        self.assertEqual(band['fit_max'], 1.21)

    def test_band_requires_native_coverage(self):
        with self.assertRaises(ValueError):
            target_band(np.array([.1, .2]), [1.], [1.], 1., ['TRAIN']*2, .2)

    def test_elastic_residual_never_treats_first_six_as_rigid(self):
        k = np.array([1., 2., 3.])
        q = np.ones((3, 44, 45), complex)*(1+1j)
        y = q.copy()
        y[:, 0, 44] *= 2
        rows, _ = elastic_residual(k, q, y, conversion_settings({}), np.array([1]), 'OLD_HOLDOUT')
        self.assertEqual({r['block'] for r in rows}, {'EE', 'ELEVATOR'})
        self.assertTrue(all(r['status'] == 'FAIL' for r in rows if r['block'] == 'ELEVATOR'))

    def test_no_holdout_is_not_pass(self):
        with self.assertRaises(ValueError):
            elastic_residual(np.array([1., 2.]), np.ones((2, 2, 3)), np.ones((2, 2, 3)),
                conversion_settings({}), np.array([], dtype=int), 'NEW_BLIND')

    def test_msc_tcub_audit_uses_raw_field_not_pynastran_pk_default(self):
        deck = SimpleNamespace(sol=145, epoints={}, aero=SimpleNamespace(rho_ref=.52517),
            params={'LMODES': SimpleNamespace(values=[0]), 'LFREQ': SimpleNamespace(values=[.001])},
            flutters={1: SimpleNamespace(nvalue=44, method='PK', imethod='L')})
        roots = [dict(subcase=1, branch=i+1, dynamic_pressure_pa=8971.365,
            eigenvalue_real=-.1, eigenvalue_imag=10.+i, root_type='oscillatory',
            mach=.6, velocity_m_s=184.8393) for i in range(44)]
        vectors = [dict(subcase=1, eigenvalue=complex(-.1, 10.+i), coordinates=np.eye(44)[:, i]) for i in range(44)]
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory/'flutter_parameters.bdf').write_text('FLUTTER        1      PK       2       3       4    TCUB      44 .000001\n')
            with patch('Nastran.ase_elastic.read_deck', return_value=deck), \
                 patch('Nastran.ase_elastic.read_f06_roots', return_value=roots), \
                 patch('Nastran.ase_elastic.read_pk_modal_vectors_f06', return_value=vectors):
                _, found = native_elastic_roots(directory, 8971.365, 184.8393)
            self.assertEqual(len(found), 44)
            self.assertTrue(all(r['P_RB'] == 0 for r in found))

    def test_exact_elastic_pk_and_actuator_realization(self):
        m, c, st = np.eye(2), np.eye(2)*.1, np.diag([25., 36.])
        coeff = np.zeros((4, 2, 3))
        coeff[0, :, :2] = np.eye(2)*.1
        coeff[1, :, :2] = -np.eye(2)*.05
        coeff[0, :, 2] = [1., 2.]
        beta = np.array([1.])
        aero = lambda k: evaluate(coeff, beta, [1j*k])[0, :, :2]
        seeds = np.sqrt(np.diag(st)-.1-(.15/2)**2)
        roots = [dict(branch=i+1, eigenvalue_real=-.075, eigenvalue_imag=w,
            coordinates=np.eye(2)[:, i], root_type='oscillatory', root_class='ELASTIC_COMPLEX')
            for i, w in enumerate(seeds)]
        rows, _ = close_pk(roots, aero, aero, m, c, st, 1., 1.)
        self.assertTrue(all(r['status'] == 'PASS' for r in rows))
        params = dict(omega_rad_s=10., damping_ratio=.7, dc_gain=1.)
        a, _, _, _ = realize(m, c, st, coeff, beta, 1., 1., params)
        matches, extra = state_pole_audit(a, roots, m, st, params)
        self.assertTrue(all(r['status'] == 'PASS' for r in matches))
        self.assertTrue(all(r['lambda_real'] <= 0 for r in extra))
        self.assertEqual(len(matches), 4)
        self.assertEqual(len(theoretical_poles(params)), 2)

    def test_near_repeated_elastic_subspace(self):
        m, c, st = np.eye(2), np.eye(2)*.2, np.eye(2)*25
        roots = [dict(branch=i+1, eigenvalue_real=-.1, eigenvalue_imag=np.sqrt(25-.01),
            coordinates=np.eye(2)[:, i], root_type='oscillatory', root_class='ELASTIC_COMPLEX') for i in range(2)]
        rows, _ = close_pk(roots, lambda k: np.zeros((2, 2)), lambda k: np.zeros((2, 2)), m, c, st, 1., 1.)
        self.assertTrue(all(r['status'] == 'PASS' for r in rows))
        self.assertTrue(all(r['subspace_MAC'] >= .95 for r in rows))

    def test_failed_fit_blocks_model_and_revokes_old_true(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_ase_elastic_state_space.json')
            config.output_dir = directory
            audit = ElasticAudit(config)
            audit.checks = {name: dict(status='PASS', reason='fixture') for name in
                ('frozen_evidence', 'native_elastic_matrices', 'elastic_frequency_band', 'source_files_unchanged')}
            audit.checks['independent_roger_fit'] = dict(status='FAIL', reason='fixture')
            result = audit.finish()
            self.assertFalse(result['ELASTIC_RFA_PK_VALIDATED'])
            self.assertFalse(result['ELASTIC_ASE_STATE_SPACE_VALIDATED'])
            self.assertFalse((Path(directory)/'elastic_ase_state_space.npz').exists())

    def test_read_only_entry_never_calls_msc(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_ase_elastic_state_space.json')
            config.output_dir = directory
            with patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('must not solve')):
                with patch.object(ElasticAudit, 'frozen', side_effect=ValueError('missing fixture evidence')):
                    with patch('Nastran.ase_elastic.file_hash', return_value='fixture'):
                        result = run_elastic_state_space(config)
            self.assertFalse(result['solver_invoked'])
            self.assertFalse(result['ELASTIC_ASE_STATE_SPACE_VALIDATED'])


if __name__ == '__main__':
    unittest.main()
