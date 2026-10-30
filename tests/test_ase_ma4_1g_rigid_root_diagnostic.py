import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran import ase_ma4_1g_rigid_root_diagnostic as task


class RigidRootDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1]/'project_config_ase_ma4_1g_rigid_root_diagnostic.json'
        self.config = ProjectConfig.from_dict(json.loads(source.read_text()), config_path=self.root/'config.json')

    def baseline(self):
        root = self.root/'old'
        case = root/'native_pk_check'
        case.mkdir(parents=True)
        (root/'structure.bdf').write_text('STRUCTURE', encoding='ascii')
        (root/'aero_flutter.bdf').write_text('AERODYNAMIC', encoding='ascii')
        (case/'main_sol145.bdf').write_text('SOL 145\nDIAG 50\nCEND\n', encoding='ascii')
        text = 'FLUTTER    25001      PK   23003   23004   23005    TCUB      50  .00001\n'
        for start in range(0, 44, 8):
            text += 'MKAERO1       4.\n'
            text += '        '+''.join(f'{(i+1)/1000:8.6f}' for i in range(start, min(start+8, 44)))+'\n'
        (case/'flutter_parameters.bdf').write_text(text, encoding='ascii')
        return root

    def test_deck_changes_only_diagnostic_and_epsilon(self):
        baseline = self.baseline()
        target = self.config.output_dir_path
        directory = task.prepare_native(target, baseline)
        deck = (directory/'main_sol145.bdf').read_text()
        self.assertEqual(deck, (baseline/'native_pk_check/main_sol145.bdf').read_text().replace('DIAG 50', 'DIAG 39,50'))
        original = (baseline/'native_pk_check/flutter_parameters.bdf').read_text()
        self.assertEqual((directory/'flutter_parameters.bdf').read_text(), original.replace('  .00001', '.0000001', 1))
        self.assertEqual((target/'structure.bdf').read_text(), 'STRUCTURE')
        self.assertEqual(task.prepare_native(target, baseline), directory)
        before = (target/'structure.bdf').stat().st_mtime_ns
        self.assertEqual(task.prepare_native(target, baseline, read_only=True), directory)
        self.assertEqual((target/'structure.bdf').stat().st_mtime_ns, before)
        (target/'structure.bdf').write_text('DIFFERENT')
        with self.assertRaisesRegex(ValueError, '不一致'):
            task.prepare_native(target, baseline)
        with self.assertRaisesRegex(ValueError, '纯后处理输入'):
            task.prepare_native(target, baseline, read_only=True)

    def test_sign_difference_is_explicit_and_not_a_matrix_rewrite(self):
        modes = {i: {'eigenvalue': -1e-7 if i == 1 else float(i)} for i in range(1, 51)}
        diagonal = np.array([1e-7]+list(range(2, 51)), dtype=float)
        stiffness = np.diag(diagonal)
        rows = task.stiffness_audit(modes, modes, stiffness)
        self.assertEqual(rows[0]['status'], 'SIGN_DIFFERENCE_UNEXPLAINED')
        self.assertEqual(rows[0]['native_khh_per_s2'], 1e-7)
        self.assertEqual(stiffness[0, 0], 1e-7)
        self.assertTrue(all(r['status'] == 'SIGN_AGREES' for r in rows[1:]))

    def test_static_rigid_diagnostic_keeps_four_near_null_directions(self):
        diagonal = [4., 3., 1e-7, 2e-8, 3e-9, 4e-10]+[10.]*44
        data = dict(k=np.array([1e-7, 1e-6, 1e-5]), native_Q=np.zeros((3, 50, 50), dtype=complex),
                    stiffness=np.diag(diagonal), dynamic_pressure_pa=1.)
        values = task.rigid_static_singular_values(data)
        self.assertEqual(sum(x < 1e-6 for x in values), 4)
        self.assertAlmostEqual(values[0], 4.)

    def test_pk_trace_reads_all_zero_frequency_roots_without_fabricating_vectors(self):
        path = self.root/'trace.f06'
        path.write_text('New Convergence monitor\n1TRACE FOR PK METHOD LOOP 1\n'
            '0 ESTIMATED REDUCED FREQUENCY (K) 0.00000E+00\n'
            + ''.join(f'{(i+1)*1e-6:.5E} 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00\n'
                      for i in range(100))
            + '0 ESTIMATED REDUCED FREQUENCY (K) 2.00000E-03\n')
        info, lines, roots = task.iteration_evidence(path)
        self.assertEqual(info['status'], 'PRESENT')
        self.assertEqual(info['estimated_frequency_count'], 2)
        self.assertEqual(info['zero_trace_root_count'], 100)
        self.assertEqual(info['zero_trace_near_real_count'], 100)
        self.assertEqual(len(roots), 100)
        self.assertNotIn('matching_vector', roots[0])
        self.assertTrue(lines)

    def test_one_failed_solve_is_not_retried(self):
        directory = self.root/'case'
        directory.mkdir()
        with (patch.object(task.repair, 'capability_check', return_value={'status': 'PASS'}),
              patch.object(task.repair, 'scratch_check'),
              patch.object(task, 'run_nastran', side_effect=RuntimeError('native failure')) as solver):
            result = task.run_once(directory, self.config, run_requested=True)
            self.assertEqual(result['status'], 'FAIL')
            with self.assertRaisesRegex(ValueError, '不自动重试'):
                task.run_once(directory, self.config, run_requested=True)
        self.assertEqual(solver.call_count, 1)

    def test_postprocess_does_not_call_solver_and_missing_attempt_fails(self):
        directory = self.root/'case'
        directory.mkdir()
        with patch.object(task, 'run_nastran') as solver:
            with self.assertRaisesRegex(ValueError, '纯后处理'):
                task.run_once(directory, self.config, run_requested=False)
        solver.assert_not_called()

    def test_existing_unregistered_output_cannot_be_overwritten(self):
        directory = self.root/'case'
        directory.mkdir()
        f06 = directory/'main_sol145.f06'
        f06.write_text('PARTIAL')
        with patch.object(task, 'run_nastran') as solver:
            with self.assertRaisesRegex(ValueError, '未登记'):
                task.run_once(directory, self.config, run_requested=True)
        self.assertEqual(f06.read_text(), 'PARTIAL')
        solver.assert_not_called()

    def test_completed_attempt_is_reused_and_rechecked(self):
        directory = self.root/'case'
        directory.mkdir()
        (directory/'solver_attempt.json').write_text('{"status":"COMPLETE"}')
        with patch.object(task.native, 'completed') as complete, patch.object(task, 'run_nastran') as solver:
            result = task.run_once(directory, self.config, run_requested=True)
        self.assertEqual((result['status'], result['solver_calls'], result['solver_calls_total']), ('PASS', 0, 1))
        complete.assert_called_once()
        solver.assert_not_called()

    def test_running_attempt_is_not_restarted_or_read_as_completed(self):
        directory = self.root/'case'
        directory.mkdir()
        (directory/'solver_attempt.json').write_text('{"status":"STARTED"}')
        (directory/'.main_sol145.run.lock').write_text('lock')
        with patch.object(task.native, 'completed') as complete, patch.object(task, 'run_nastran') as solver:
            result = task.run_once(directory, self.config, run_requested=True)
        self.assertEqual((result['status'], result['solver_calls']), ('RUNNING', 0))
        complete.assert_not_called()
        solver.assert_not_called()

    def test_prepare_and_missing_postprocess_do_not_call_solver(self):
        accepted = {'status': 'PASS_WITH_ASSUMED_IMU', 'full_modal_basis_alignment_status': 'PASS_PHYSICAL_RECONSTRUCTION'}
        trimmed = {'trim_numerical_status': 'PASS', 'source_preservation_status': 'PASS'}
        baseline = {'native_export_status': 'PASS'}
        paths = {'case': self.root/'case'}
        with (patch.object(task, 'preserve_snapshot', return_value={}),
              patch.object(task.audit, 'paths_for', return_value=paths),
              patch.object(task.audit, 'load_source', return_value=(None, {}, None)),
              patch.object(task.audit, 'read_json', side_effect=[accepted, trimmed, baseline, accepted, trimmed, baseline]),
              patch.object(task.trim_task, 'expected_inputs', return_value={}),
              patch.object(task.trim_task, 'prepare_inputs', return_value=[]),
              patch.object(task, 'fresh_native', side_effect=[True, False]),
              patch.object(task.native, 'completed'), patch.object(task, 'prepare_native', return_value=self.root/'case'),
              patch.object(task, 'write_outputs'), patch.object(task, 'run_nastran') as solver):
            prepared = task.run_diagnostic(self.config)
            missing = task.run_diagnostic(self.config, postprocess_only=True)
        self.assertEqual(prepared['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(missing['status'], 'FAIL')
        solver.assert_not_called()
        with self.assertRaisesRegex(ValueError, '互斥'):
            task.run_diagnostic(self.config, run_requested=True, postprocess_only=True)

    def test_failed_recheck_removes_only_stale_published_model(self):
        analysis = self.config.output_dir_path/'results_analysis'
        analysis.mkdir(parents=True)
        official = analysis/'ase_state_space.npz'
        official.write_bytes(b'OLD')
        with (patch.object(task, 'preserve_snapshot', return_value={}),
              patch.object(task.audit, 'paths_for', return_value={'case': self.root/'case'}),
              patch.object(task.audit, 'load_source', side_effect=ValueError('missing source')),
              patch.object(task, 'write_outputs'), patch.object(task, 'run_nastran') as solver):
            result = task.run_diagnostic(self.config, postprocess_only=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertFalse(official.exists())
        solver.assert_not_called()

    def test_unresolved_description_never_claims_an_adopted_model(self):
        root = self.root/'diagnostic'
        summary = dict(status='ASE_UNRESOLVED', ASE_STATE_SPACE_VALIDATED=False,
                       error='near roots remain unresolved')
        task.write_outputs(root, summary)
        first = (root/'任务说明.txt').read_text(encoding='utf-8').splitlines()[0]
        self.assertIn('最终采用任务：无', first)
        self.assertIn('ASE_UNRESOLVED', first)


if __name__ == '__main__':
    unittest.main()
