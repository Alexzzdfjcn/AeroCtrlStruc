import tempfile
import unittest
import json
import numpy as np
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Nastran import ase_ma4_1g_trim as task
from Nastran import ase_ma4_1g_state as state
from config import ProjectConfig


def trim_text(alpha='1.000000E-01', elev='-2.000000E-01', factor='-1.000000E+00'):
    return (' 5001 ANGLEA RIGID BODY FREE '+alpha+' RADIANS\n'
        ' 5002 PITCH RIGID BODY FIXED 0.000000E+00 NONDIMEN. RATE\n'
        ' 5003 URDD3 RIGID BODY FIXED '+factor+' LOAD FACTOR\n'
        ' 5004 URDD5 RIGID BODY FIXED 0.000000E+00 RAD/S/S PER G\n'
        ' 6001 ELEV CONTROL SURFACE FREE '+elev+' RADIANS\n')


class TrimInputTests(unittest.TestCase):
    def test_fixed_1g_trim_and_actual_elevator_are_read(self):
        rows, values = task.read_trim_rows(trim_text())
        self.assertEqual(len(rows), 5)
        self.assertEqual(values['URDD3'], -1.)
        self.assertEqual(values['ELEV'], -.2)
        with self.assertRaisesRegex(ValueError, 'load factor'):
            task.read_trim_rows(trim_text(factor='-6.876819E-01'))
        with self.assertRaisesRegex(ValueError, 'free / fixed'):
            task.read_trim_rows(trim_text().replace('ANGLEA RIGID BODY FREE', 'ANGLEA RIGID BODY FIXED'))

    def test_control_card_uses_actual_1g_and_preserves_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'caero_trim.bdf'
            p.write_text('TRIM* OLD\n*\n$PARAMS\nPARAM,AUNITS,.101971621297793\n'
                         'AESTAT,5001,ANGLEA\nAESTAT,5002,PITCH\nAESTAT,5003,URDD3\n'
                         'AESTAT,5004,URDD5\n', encoding='utf-8')
            result = task.trim_control_bytes(p).decode('utf-8')
            self.assertIn('URDD3', result)
            self.assertIn('URDD5', result)
            self.assertIn('AESTAT,5001,ANGLEA', result)
            self.assertNotIn('TRIM* OLD', result)

    def test_new_config_is_accepted_and_scoped(self):
        config = ProjectConfig.from_json(Path(__file__).resolve().parents[1]/'project_config_ase_ma4_1g_trim.json')
        self.assertEqual(config.analysis_solution, 'ase_ma4_1g_trim')
        self.assertEqual(task.settings(config).name, task.OUTPUT)
        with patch.object(Path, 'is_symlink', return_value=True), self.assertRaisesRegex(ValueError, '独立'):
            task.settings(config)
        config.ase_ma4_1g_trim['normal_modes'] = 44
        with self.assertRaisesRegex(ValueError, '模型'):
            task.settings(config)

    def test_postprocess_missing_inputs_never_generates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, '纯后处理'):
                task.prepare_inputs(root, {'structure.bdf': b'structure'}, postprocess_only=True)
            self.assertFalse((root/'structure.bdf').exists())

    def test_postprocess_and_run_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, '互斥'):
            task.run_ase(SimpleNamespace(), run_requested=True, postprocess_only=True)


class PipelineGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        data = json.loads((Path(__file__).resolve().parents[1]/'project_config_ase_ma4_1g_trim.json').read_text())
        self.config = ProjectConfig.from_dict(data, config_path=root/'config.json')

    def exercise(self, *, run=False, post=False, fresh=False, trim=None):
        accepted = dict(status='PASS_WITH_ASSUMED_IMU', full_modal_basis_alignment_status='PASS_PHYSICAL_RECONSTRUCTION')
        trim = trim or dict(elevator_status='WITHIN_ELEVATOR_LIMIT')
        with (patch.object(task, 'preserve_snapshot', return_value={}),
              patch.object(task.source_audit, 'load_source', return_value=(None, {}, None)),
              patch.object(task.source_audit, 'read_json', return_value=accepted),
              patch.object(task, 'expected_inputs', return_value={}),
              patch.object(task, 'prepare_inputs', return_value=[]),
              patch.object(task, 'fresh_native', return_value=fresh),
              patch.object(task.native, 'completed'),
              patch.object(task, 'read_one_g', return_value=trim),
              patch.object(task, 'run_nastran') as solver,
              patch.object(state, 'run_state', return_value=dict(validated=False, status='NOT_RUN')) as build,
              patch.object(task, 'write_outputs')):
            result = task.run_ase(self.config, run_requested=run, postprocess_only=post)
        return result, solver.call_count, build.call_count

    def test_prepare_and_missing_postprocess_are_zero_solver(self):
        prepared, calls, builds = self.exercise()
        self.assertEqual((prepared['status'], calls, builds), ('PREPARED_NOT_RUN', 0, 0))
        missing, calls, builds = self.exercise(post=True)
        self.assertEqual((missing['status'], calls, builds), ('FAIL', 0, 0))
        self.assertIn('纯后处理', missing['error'])

    def test_outside_elevator_limit_blocks_state_space(self):
        folder = self.config.output_dir_path/'results_analysis'
        folder.mkdir(parents=True)
        (folder/'ase_state_space_candidate.npz').write_bytes(b'old')
        result, calls, builds = self.exercise(run=True, fresh=True,
            trim=dict(elevator_status='OUTSIDE_ELEVATOR_LIMIT'))
        self.assertEqual((result['status'], calls, builds), ('OUTSIDE_ELEVATOR_LIMIT', 0, 0))
        self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])
        self.assertFalse((folder/'ase_state_space_candidate.npz').exists())

    def test_accepted_reuse_does_not_solve_again(self):
        result, calls, builds = self.exercise(run=True, fresh=True)
        self.assertEqual((result['status'], calls, builds), ('ASE_UNRESOLVED', 0, 1))
        self.assertTrue(result['reused_native'])

    def test_report_keeps_large_angle_and_near_zero_growth_visible(self):
        summary = dict(status='ASE_UNRESOLVED', trim_numerical_status='PASS', ASE_STATE_SPACE_VALIDATED=False,
            trim=dict(alpha_deg=14.5, elevator_deg=-23.3, normal_load_factor=1.,
                elevator_status='WITHIN_ELEVATOR_LIMIT', elevator_delta_min_deg=-6.7,
                elevator_delta_max_deg=53.3, max_translation_m=.18, physical_warnings=[{'status': 'RISK'}]),
            ase=dict(status='UNRESOLVED', selected_lag_count=6, state_count=402,
                rfa_fit_status='PASS', effective_mass_status='PASS', realization_closure_status='PASS',
                native_pole_status='UNRESOLVED', band_k_min=1e-7, band_k_max=1.3,
                interpolation=dict(original_k_count=44, expanded_k_count=91),
                native_pole_matching=dict(regular_pass_count=46, unresolved_near_zero_count=4,
                    near_zero_state_roots=[dict(real_per_s=9e-5)])))
        task.write_outputs(self.config.output_dir_path, summary)
        report = (self.config.output_dir_path/'results_analysis/ase_1g_report.md').read_text(encoding='utf-8')
        self.assertIn('攻角超过原小扰动提示值', report)
        self.assertIn('近零正实部', report)
        self.assertIn('不能据此宣称整机稳定', report)


class StateSpaceTests(unittest.TestCase):
    def test_frequency_split_preserves_three_low_points_and_blind_is_disjoint(self):
        train, holdout, blind = state.frequency_split(77)
        self.assertEqual([len(train), len(holdout), len(blind)], [63, 7, 7])
        self.assertTrue({0, 1, 2, 76}.issubset(train))
        self.assertFalse(set(train) & set(holdout))
        self.assertFalse(set(train) & set(blind))
        self.assertFalse(set(holdout) & set(blind))

    def test_sensor_acceleration_has_correct_direct_feedthrough(self):
        rng = np.random.default_rng(44)
        a, b = rng.normal(size=(110, 110)), rng.normal(size=(110, 1))
        gyro, displacement = rng.normal(size=50), rng.normal(size=50)
        c, d = state.outputs(a, b, gyro, displacement)
        x, u = rng.normal(size=110), rng.normal(size=1)
        np.testing.assert_allclose(c[0]@x, gyro@x[50:100])
        np.testing.assert_allclose((c@x+d@u)[1], displacement@(a[50:100]@x+b[50:100]@u))
        self.assertEqual((c[2, -2], c[3, -1]), (1., 1.))

    def test_frequency_band_has_margin_and_rejects_missing_coverage(self):
        modes = {i: dict(frequency_hz=0 if i < 7 else 10.) for i in range(1, 51)}
        roots = [dict(root_type='oscillatory', eigenvalue_imag=50.)]
        k = np.geomspace(1e-7, 4., 91)
        indices, high = state.frequency_band(k, modes, roots, .01)
        self.assertGreaterEqual(k[indices[-1]], high)
        with self.assertRaisesRegex(ValueError, '未覆盖'):
            state.frequency_band(k/100, modes, roots, .01)

    def test_frequency_fitting_does_not_use_holdout_or_blind(self):
        from Nastran.roger_rfa import evaluate
        k = np.r_[1e-7, 1e-6, 1e-5, np.geomspace(1e-4, 1., 27)]
        beta = np.geomspace(.002*k[-1], 2*k[-1], 6)
        rng = np.random.default_rng(19)
        coef = rng.normal(size=(9, 3, 4))
        native = evaluate(coef, beta, 1j*k)
        with patch.object(state, 'optimize_lags', return_value=(beta, [])):
            selected, candidates, roles, summaries, points = state.fit_candidates(k, native, [6])
            blind_ok, _, _ = state.blind_audit(k, native, selected, [6])
            changed = native.copy()
            _, _, blind = state.frequency_split(len(k))
            changed[blind] *= 3.
            repeated, *_ = state.fit_candidates(k, changed, [6])
            changed_blind_ok, _, _ = state.blind_audit(k, changed, repeated, [6])
        self.assertEqual(selected['count'], 6)
        self.assertTrue(candidates[0]['fit_pass'])
        np.testing.assert_allclose(repeated['coefficients'], selected['coefficients'])
        self.assertTrue(blind_ok)
        self.assertFalse(changed_blind_ok)
        self.assertEqual(len(roles), len(k))
        self.assertTrue(all(row['status'] == 'PASS' for row in summaries))
        self.assertTrue(points)

    def test_repeated_near_zero_roots_are_not_given_false_individual_matches(self):
        roots = [dict(root_type='real', eigenvalue_real=1e-5, eigenvalue_imag=0., branch=1,
                      root_class='RIGID_REAL', frequency_hz=0., nastran_damping_g=None)]
        with patch.object(state, 'compare_poles', return_value=([], [], True)):
            rows, _, passed = state.compare_with_near_zero_groups(roots, [], np.eye(50))
        self.assertFalse(passed)
        self.assertEqual(rows[0]['status'], 'UNVERIFIED')
        self.assertNotIn('state_space_index', rows[0])


if __name__ == '__main__':
    unittest.main()
