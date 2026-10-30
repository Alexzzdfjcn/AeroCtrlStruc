
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_rfa_refinement import (
    RefinementAudit, control_residual_rows, native_index, physical_alignment, prepare_deck, refinement_plan, refinement_settings,
)
from Nastran.rfa_conversion import conversion_settings, residual_audit


OLD = np.array([1e-5, 1.8521e-5, 3.4303e-5, 6.3534e-5, .00011767, .00021794, .00040366,
    .00074762, .0013847, .0025646, .0047499, .0087975, .0162939, .0301783, .0558938, .103522,
    .191735, .3551159, .6577169, 1.21817, 2.256195, 4.178741, 7.739525, 14.33452])


def make_plan():
    samples = np.ones((24, 50, 51), complex)*OLD[:, None, None]
    return refinement_plan(OLD, [4, 8, 12, 16, 20], samples, [])


class RefinementTests(unittest.TestCase):
    def test_36_points_and_original_values_preserved(self):
        plan = make_plan()
        self.assertEqual(len(plan), 36)
        self.assertTrue(set(OLD) <= {r['k_requested'] for r in plan})
        self.assertEqual(sum(r['role'] == 'TRAIN' for r in plan), 27)
        self.assertEqual(sum(r['role'] == 'OLD_HOLDOUT' for r in plan), 5)
        self.assertEqual(sum(r['role'] == 'NEW_BLIND' for r in plan), 4)

    def test_midpoints_and_precommitted_blind_values(self):
        plan = make_plan()
        middle = np.sqrt(1.21817*2.256195)
        expected = np.sqrt(1.21817*middle)
        blind = [r for r in plan if r['role'] == 'NEW_BLIND']
        self.assertTrue(any(abs(r['k_requested']-expected) < 1e-12 for r in blind))
        self.assertTrue(any(abs(r['k_requested']-middle) < 1e-12 for r in plan if r['role'] == 'TRAIN'))

    def test_old_holdout_roles_by_value(self):
        plan = make_plan()
        self.assertEqual({r['k_requested'] for r in plan if r['role'] == 'OLD_HOLDOUT'}, set(OLD[[3, 7, 11, 15, 19]]))
        self.assertNotEqual([i+1 for i, r in enumerate(plan) if r['role'] == 'OLD_HOLDOUT'], [4, 8, 12, 16, 20])

    def test_one_round_budget(self):
        for raw in ({'added_frequency_count': 13}, {'second_round': True}):
            with self.assertRaises(ValueError):
                refinement_settings(raw)

    def test_serialized_frequencies_and_frozen_include(self):
        from pyNastran.bdf.bdf import read_bdf
        with tempfile.TemporaryDirectory() as temporary:
            source, dest = Path(temporary)/'old', Path(temporary)/'new'
            source.mkdir()
            (source/'main_actuator.bdf').write_text("SOL 145\nOUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $\n"
                "OUTPUT4 D1JE,D2JE,GDKI,,//0/90/0//17 $\nCEND\nBEGIN BULK\n"
                "INCLUDE 'flutter_parameters.bdf'\nINCLUDE 'actuator_model.bdf'\nENDDATA\n")
            (source/'flutter_parameters.bdf').write_text('PARAM,LMODES,50\nMKAERO1,.6\n,.00001,.1,1.,10.\n')
            (source/'actuator_model.bdf').write_text('$ frozen physical TF\nEPOINT,90001,90002\n')
            plan = make_plan()
            written, manifest = prepare_deck(source, dest, plan)
            deck = read_bdf(str(dest/'flutter_parameters.bdf'), punch=True, xref=False, debug=False)
            self.assertEqual(len(written), 36)
            self.assertEqual(len(deck.mkaeros), 5)
            self.assertTrue(all(len(c.reduced_freqs) <= 8 for c in deck.mkaeros))
            self.assertTrue(set(OLD) <= set(written))
            self.assertEqual((dest/'actuator_model.bdf').read_bytes(), (source/'actuator_model.bdf').read_bytes())
            self.assertTrue(any(not r['modified_for_refinement'] for r in manifest))

    def test_native_counter_mapping_and_missing_op4(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = make_plan()
            for row in plan:
                row['k_written'] = row['k_requested']
            f06 = root/'a.f06'
            f06.write_text('\n'.join(f" ^^^ASE GAF {i+1} 6.000000E-01 {r['k_written']:.6E}" for i, r in enumerate(plan)))
            with self.assertRaises(ValueError):
                native_index(f06, plan, root)
            for i in range(36):
                (root/f'gaf_{i+1:02d}.op4').write_text('native')
            rows = native_index(f06, plan, root)
            self.assertEqual(len(rows), 36)
            self.assertTrue(all(r['source'] == 'MSC_NATIVE_OUTPUT4' for r in rows))
            f06.write_text(read_result_text(f06).replace('GAF 2 ', 'GAF 1 '))
            with self.assertRaises(ValueError):
                native_index(f06, plan, root)

    def test_full_physical_rigid_subspace_alignment(self):
        rng = np.random.default_rng(4)
        reference = rng.normal(size=(120, 50))
        rotation = np.eye(50)
        rotation[:6, :6] = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        current = reference@rotation
        transform, audit = physical_alignment(reference, current)
        self.assertLess(np.linalg.norm(transform-rotation.T), 1e-12)
        self.assertEqual(audit['rank'], 50)
        current[:, 0] = current[:, 1]
        with self.assertRaises(ValueError):
            physical_alignment(reference, current)

    def test_original_holdout_normalization_not_diluted(self):
        settings = conversion_settings({})
        native = np.ones((24, 50, 51), complex)*(1+1j)
        fitted = native.copy()
        fitted[19] *= 1.04
        old, _ = residual_audit(OLD, native, fitted, settings, indices=np.array([3, 7, 11, 15, 19]))
        extended = np.concatenate([native, 1000*native[:4]])
        estimate = np.concatenate([fitted, 1000*native[:4]])
        combined, _ = residual_audit(np.r_[OLD, [20., 30., 40., 50.]], extended, estimate, settings,
                                    indices=np.array([3, 7, 11, 15, 19, 24, 25, 26, 27]))
        self.assertEqual(old[0]['status'], 'FAIL')
        self.assertLess(combined[0]['normalized_rms'], old[0]['normalized_rms'])

    def test_stale_true_revoked_without_solver(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            cfg = SimpleNamespace(ase_rfa_validation={'lag_counts': [6, 8, 10, 12]})
            audit = RefinementAudit(cfg, target, target, target)
            with patch('Nastran.ase_rfa_refinement.run_nastran') as solver:
                result = audit.finish()
                solver.assert_not_called()
            self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])
            self.assertFalse(result['RFA_FREQUENCY_MODEL_VALIDATED'])
            self.assertIn('NOT_RUN', read_result_text(target/'rfa_refinement_validation_summary.csv'))

    def test_config_and_early_entry(self):
        config = ProjectConfig.from_json('project_config_ase_rfa_refinement.json')
        from main import run_case_from_config
        with patch('Nastran.ase_rfa_refinement.run_refinement', return_value={'sentinel': True}) as runner:
            self.assertEqual(run_case_from_config.__wrapped__(config, run_sol144=False), {'sentinel': True})
            runner.assert_called_once_with(config, run_requested=False)

    def test_wrong_control_column_is_visible(self):
        k = np.array([.1, .3])
        candidate = dict(count=6, beta=np.arange(1., 7.), coeff=np.zeros((9, 50, 51)), coefficient_source='TRAINING')
        native = np.zeros((2, 50, 51), complex)
        native[:, :, 50] = 2j
        rows = control_residual_rows(k, native, candidate)
        self.assertEqual(len(rows), 100)
        self.assertTrue(all(r['imaginary_residual'] == -2 for r in rows))

    def test_failed_fit_cannot_validate_frequency_or_state_space(self):
        from Nastran.ase_rfa_validation import GATES
        from Nastran.ase_rfa_refinement import EXTRA_GATES
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            cfg = SimpleNamespace(ase_rfa_validation={'lag_counts': [6, 8, 10, 12]})
            audit = RefinementAudit(cfg, target, target, target)
            audit.checks = {k:dict(status='PASS', measured='', reason='') for k in (*GATES, *EXTRA_GATES)}
            audit.checks['C_candidate_fit']['status'] = 'FAIL'
            with patch.object(audit, 'closures') as closures:
                result = audit.finish()
                closures.assert_not_called()
            self.assertFalse(result['RFA_FREQUENCY_MODEL_VALIDATED'])
            self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])


class RealRefinementEvidenceTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]/'output/MA37_ase_state_space/rfa_frequency_refinement'

    def setUp(self):
        if not (self.root/'native_generalized_matrices.npz').is_file():
            self.skipTest('Real isolated 36-point native evidence not available.')

    def test_real_msc_counter_index_and_locked_roles(self):
        from Nastran.ase_actuator import csv_rows
        plan = csv_rows(self.root/'mkaero_refinement_plan.csv')
        for row in plan:
            row['k_written'] = float(row['k_written'])
        with patch('Nastran.ase_rfa_refinement.run_nastran') as solver:
            rows = native_index(self.root/'coupled/main_actuator.f06', plan, self.root/'coupled')
            solver.assert_not_called()
        self.assertEqual(len(rows), 36)
        with np.load(self.root/'refinement_roles.npz') as roles:
            self.assertEqual(sum(roles['roles'] == 'TRAIN'), 27)
            self.assertEqual(sum(roles['roles'] == 'NEW_BLIND'), 4)
            self.assertEqual(set(roles['old_holdout_k']), set(OLD[[3, 7, 11, 15, 19]]))

    def test_real_old_frequency_and_matrix_reproduction(self):
        from Nastran.ase_actuator import csv_rows
        with np.load(self.root/'native_generalized_matrices.npz') as data:
            self.assertEqual(data['Q_hh'].shape, (36, 50, 50))
            self.assertEqual(data['Q_hdelta'].shape, (36, 50, 1))
            self.assertTrue(set(OLD) <= set(data['k']))
            self.assertTrue(np.isfinite(data['Q_hh']).all())
        rows = csv_rows(self.root/'gaf_reproduction.csv')
        self.assertTrue(all(float(r['relative_error']) <= float(r['tolerance']) and r['status'] == 'PASS' for r in rows))

    def test_real_evidence_remains_frozen_and_positive_roots_retained(self):
        from Nastran.ase_actuator import csv_rows
        from Nastran.ase_validation import file_hash
        evidence = csv_rows(self.root/'evidence_manifest.csv')
        self.assertTrue(all(r['status'] == 'PASS' and file_hash(Path(r['file'])) == r['sha256_before'] for r in evidence if Path(r['file']).is_file()))
        roots = csv_rows(self.root/'positive_rigid_real_roots.csv')
        self.assertTrue(roots)
        self.assertTrue(all(float(r['eigenvalue_real']) > 0 and r['root_class'] == 'RIGID_REAL' for r in roots))


if __name__ == '__main__':
    unittest.main()
