import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Nastran import ase_ma4_1g_state as state
from Nastran import ase_ma4_1g_pole_repair as task
from config import ProjectConfig


class NativeRootTests(unittest.TestCase):
    def test_complete_count_keeps_repeated_supplemental_real_roots(self):
        rows, vectors = [], []
        for i in range(50):
            pole = complex(-.1-i, 0. if i < 4 else 10.+i)
            rows.append(dict(subcase=1, branch=i+1, root_type='real' if i < 4 else 'oscillatory',
                eigenvalue_real=pole.real, eigenvalue_imag=pole.imag, frequency_hz=pole.imag/(2*np.pi),
                nastran_damping_g=None))
            vectors.append(dict(subcase=1, eigenvalue=pole, coordinates=np.eye(50)[i]))
        extra = [dict(sigma=x, raw_sigma=str(x)) for x in (-.2, -.00009, -.00009, -.0000006)]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(state, 'read_f06_roots', return_value=rows), \
             patch.object(state, 'read_pk_modal_vectors_f06', return_value=vectors), \
             patch.object(state, 'remaining_real_roots', return_value=extra):
            result = state.load_roots({'case': Path(tmp)}, np.eye(50), np.eye(50))
        self.assertEqual(len(result), 54)
        self.assertEqual(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in result), 100)
        self.assertEqual([r['eigenvalue_real'] for r in result[-4:]], [-.2, -.00009, -.00009, -.0000006])
        self.assertTrue(all(r['vector_origin'] == 'NOT_REPORTED' for r in result[-4:]))

    def test_incomplete_extra_table_does_not_pass(self):
        roots = [dict(subcase=1, eigenvalue_real=-i-1., eigenvalue_imag=0. if i < 4 else 10.+i,
            root_type='real' if i < 4 else 'oscillatory') for i in range(50)]
        vectors = [dict(subcase=1, eigenvalue=complex(r['eigenvalue_real'], r['eigenvalue_imag']),
            coordinates=np.eye(50)[i]) for i, r in enumerate(roots)]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(state, 'read_f06_roots', return_value=roots), \
             patch.object(state, 'read_pk_modal_vectors_f06', return_value=vectors), \
             patch.object(state, 'remaining_real_roots', return_value=[]):
            with self.assertRaisesRegex(ValueError, '100'):
                state.load_roots({'case': Path(tmp)}, np.eye(50), np.eye(50))

    def test_root_coordinates_follow_basis_signs_and_reordering(self):
        rng = np.random.default_rng(11)
        signs = np.where(np.arange(50) % 2, -1., 1.)
        transform = np.diag(signs)
        rows, vectors = [], []
        for i in range(50):
            pole = complex(-.2-i, 0. if i < 4 else 20.+i)
            rows.append(dict(subcase=1, branch=i+1, root_type='real' if i < 4 else 'oscillatory',
                eigenvalue_real=pole.real, eigenvalue_imag=pole.imag, frequency_hz=pole.imag/(2*np.pi),
                nastran_damping_g=None))
            vectors.append(dict(subcase=1, eigenvalue=pole, coordinates=transform@np.eye(50)[i]))
        vectors = [vectors[i] for i in rng.permutation(50)]
        extra = [dict(sigma=x, raw_sigma=str(x)) for x in (-.2, -.1, -.01, -.001)]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(state, 'read_f06_roots', return_value=rows), \
             patch.object(state, 'read_pk_modal_vectors_f06', return_value=vectors), \
             patch.object(state, 'remaining_real_roots', return_value=extra):
            result = state.load_roots({'case': Path(tmp)}, transform, np.eye(50))
        for i in range(50):
            np.testing.assert_allclose(result[i]['matching_vector'], np.eye(50)[i])

    def test_repeated_real_modes_pass_only_with_independent_matching_subspace(self):
        basis = np.eye(2)
        roots = [dict(branch=i+1, root_type='real', root_class='RIGID_REAL',
            eigenvalue_real=-.0001, eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None,
            matching_vector=basis[:, i], vector_origin='NATIVE_F06') for i in range(2)]
        numerical = [dict(index=i, root_type='real', root_class='RIGID_REAL',
            eigenvalue_real=-.0001, eigenvalue_imag=0., matching_vector=basis[:, i]) for i in range(2)]
        rows, _, passed = state.compare_with_near_zero_groups(roots, numerical, np.eye(2))
        self.assertTrue(passed)
        self.assertTrue(all(r['subspace_MAC'] > .99 for r in rows))
        roots[1]['matching_vector'] = roots[0]['matching_vector']
        rows, _, passed = state.compare_with_near_zero_groups(roots, numerical, np.eye(2))
        self.assertFalse(passed)
        self.assertTrue(all(r['status'] == 'UNVERIFIED' for r in rows))

    def test_real_complex_disagreement_and_absent_native_vectors_remain_unverified(self):
        roots = [dict(branch=1, root_type='real', root_class='RIGID_REAL', eigenvalue_real=1e-4,
            eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None, matching_vector=np.ones(1)),
            dict(branch='LESS_1', root_type='real', root_class='UNCLASSIFIED_REAL',
            eigenvalue_real=-.2, eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None)]
        numerical = [dict(index=0, root_type='oscillatory', root_class='RIGID_COMPLEX',
            eigenvalue_real=1e-4, eigenvalue_imag=.0003, matching_vector=np.ones(1), P_RB=1., P_EL=0.),
            dict(index=1, root_type='real', root_class='RIGID_REAL', eigenvalue_real=-.2,
            eigenvalue_imag=0., matching_vector=np.ones(1), P_RB=1., P_EL=0.)]
        rows, extra, passed = state.compare_with_near_zero_groups(roots, numerical, np.eye(1))
        self.assertFalse(passed)
        self.assertTrue(all(row['status'] == 'UNVERIFIED' for row in rows))
        self.assertNotIn('state_space_index', rows[0])
        self.assertTrue(any(row['status'] == 'UNRESOLVED_NEAR_ZERO_CLUSTER' for row in extra))

    def test_unmatched_positive_near_zero_root_blocks_validation(self):
        roots = [dict(branch=1, root_type='real', root_class='RIGID_REAL',
            eigenvalue_real=-.0001, eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None,
            matching_vector=np.ones(1), vector_origin='NATIVE_F06')]
        numerical = [dict(index=0, root_type='real', root_class='RIGID_REAL', eigenvalue_real=-.0001,
            eigenvalue_imag=0., matching_vector=np.ones(1)),
            dict(index=1, root_type='oscillatory', root_class='RIGID_COMPLEX', eigenvalue_real=.0001,
            eigenvalue_imag=.0003, P_RB=1., P_EL=0., matching_vector=np.ones(1))]
        rows, extra, passed = state.compare_with_near_zero_groups(roots, numerical, np.eye(1))
        self.assertEqual(rows[0]['status'], 'PASS')
        self.assertFalse(passed)
        self.assertTrue(any(r['lambda_real'] > 0 for r in extra))

    def test_matching_near_zero_oscillation_with_positive_growth_is_retained(self):
        vector = np.ones(1, dtype=complex)
        root = dict(branch=1, root_type='oscillatory', root_class='RIGID_COMPLEX',
            eigenvalue_real=1e-5, eigenvalue_imag=2e-4, frequency_hz=2e-4/(2*np.pi),
            nastran_damping_g=.1, matching_vector=vector)
        numerical = dict(index=0, root_type='oscillatory', root_class='RIGID_COMPLEX',
            eigenvalue_real=1e-5, eigenvalue_imag=2e-4, frequency_hz=2e-4/(2*np.pi),
            g=.1, zeta=-.05, P_RB=1., P_EL=0., matching_vector=vector)
        rows, extra, passed = state.compare_with_near_zero_groups([root], [numerical], np.eye(1))
        self.assertTrue(passed)
        self.assertEqual(rows[0]['status'], 'PASS')
        self.assertEqual(rows[0]['state_space_index'], 0)
        self.assertFalse(any(r['state_space_index'] == 0 for r in extra))
        conjugate = dict(numerical, index=1, eigenvalue_imag=-2e-4)
        rows, extra, passed = state.compare_with_near_zero_groups([root], [numerical, conjugate], np.eye(1))
        self.assertTrue(passed)
        self.assertFalse(extra)

    def test_near_oscillation_and_real_root_use_distinct_state_indices(self):
        basis = np.eye(2, dtype=complex)
        roots = [dict(branch=1, root_type='oscillatory', root_class='RIGID_COMPLEX',
            eigenvalue_real=-1e-5, eigenvalue_imag=2e-4, frequency_hz=2e-4/(2*np.pi),
            nastran_damping_g=-.1, matching_vector=basis[:, 0]),
            dict(branch=2, root_type='real', root_class='RIGID_REAL',
            eigenvalue_real=-1e-4, eigenvalue_imag=0., frequency_hz=0.,
            nastran_damping_g=None, matching_vector=basis[:, 1])]
        numerical = [dict(index=0, root_type='oscillatory', root_class='RIGID_COMPLEX',
            eigenvalue_real=-1e-5, eigenvalue_imag=2e-4, frequency_hz=2e-4/(2*np.pi),
            g=-.1, zeta=.05, P_RB=1., P_EL=0., matching_vector=basis[:, 0]),
            dict(index=1, root_type='real', root_class='RIGID_REAL', eigenvalue_real=-1e-4,
            eigenvalue_imag=0., matching_vector=basis[:, 1])]
        rows, extra, passed = state.compare_with_near_zero_groups(roots, numerical, np.eye(2))
        self.assertTrue(passed)
        self.assertEqual({r['state_space_index'] for r in rows}, {0, 1})
        self.assertFalse(any(r['status'] == 'UNRESOLVED_NEAR_ZERO_CLUSTER' for r in extra))

    def test_reconstructed_subspace_never_claims_unreported_native_vectors(self):
        data = dict(mass=np.eye(50), stiffness=np.diag([-1.]+[2.]*49),
            dynamic_pressure_pa=np.array(1.), tau_s=np.array(1.),
            k=np.array([1e-7, 1e-6, 1e-5]), native_Q=np.zeros((3, 50, 51), dtype=complex))
        roots = [dict(branch=1, root_type='real', eigenvalue_real=-1.,
                      matching_vector=np.eye(50)[:, 0], vector_origin='NATIVE_F06'),
                 dict(branch='LESS_1', root_type='real', eigenvalue_real=-1., vector_origin='NOT_REPORTED')]
        rows = task.native_real_subspace_diagnostic(roots, data)
        self.assertGreater(rows[0]['native_vector_subspace_mac'], .99)
        self.assertLess(rows[0]['native_force_scaled_residual'], 1e-12)
        self.assertIsNone(rows[1]['native_vector_subspace_mac'])
        self.assertEqual(rows[1]['reconstructed_space_status'], 'DIAGNOSTIC_ONLY_NOT_NATIVE_EIGENVECTOR')
        missing = [dict(branch='LESS_1', root_type='real', root_class='UNCLASSIFIED_REAL',
                        eigenvalue_real=-1., eigenvalue_imag=0., frequency_hz=0.,
                        nastran_damping_g=None, vector_origin='NOT_REPORTED')]
        numerical = [dict(index=0, root_type='real', root_class='RIGID_REAL', eigenvalue_real=-1.,
            eigenvalue_imag=0., matching_vector=np.eye(50)[:, 0], P_RB=1., P_EL=0.)]
        _, _, passed = state.compare_with_near_zero_groups(missing, numerical, np.eye(50))
        self.assertFalse(passed)
        task.native_real_subspace_diagnostic(missing, data, enable_reconstruction=True)
        matched, _, passed = state.compare_with_near_zero_groups(missing, numerical, np.eye(50))
        self.assertTrue(passed)
        self.assertEqual(matched[0]['identity'], 'RECONSTRUCTED_LOW_FREQUENCY_SUBSPACE')
        self.assertEqual(matched[0]['vector_origin'], 'NOT_REPORTED')


class RepairWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = Path(__file__).resolve().parents[1]/'project_config_ase_ma4_1g_pole_repair.json'
        self.config = ProjectConfig.from_dict(json.loads(source.read_text()), config_path=self.root/'config.json')

    def test_config_and_deck_keep_physical_inputs(self):
        self.assertEqual(task.settings(self.config).name, task.OUTPUT)
        flutter = self.root/'source_flutter'
        case = flutter/'mach_4'
        case.mkdir(parents=True)
        (flutter/'structure.bdf').write_text('STRUCTURE', encoding='ascii')
        (flutter/'aero_flutter.bdf').write_text('AERODYNAMIC', encoding='ascii')
        (case/'flutter_parameters.bdf').write_text('FLUTTER PK TCUB', encoding='ascii')
        original = "SOL 145\nCOMPILE FLUTTER\nALTER 'sys108 = getsys'\nENDALTER\nCEND\n"
        (case/'main_sol145.bdf').write_text(original, encoding='ascii')
        target = self.config.output_dir_path
        result = task.prepare_native(target, {'case': case, 'flutter': flutter})
        deck = (result/'main_sol145.bdf').read_text(encoding='ascii')
        self.assertIn("ALTER 'EQUIVX.*KXHH'", deck)
        self.assertIn('OUTPUT4 KXHH', deck)
        self.assertEqual((target/'structure.bdf').read_text(), 'STRUCTURE')
        self.assertEqual((case/'main_sol145.bdf').read_text(), original)
        self.assertEqual(task.prepare_native(target, {'case': case, 'flutter': flutter}), result)
        (target/'structure.bdf').write_text('DIFFERENT')
        with self.assertRaisesRegex(ValueError, '不一致'):
            task.prepare_native(target, {'case': case, 'flutter': flutter})

    def test_required_solver_io_arguments_cannot_be_removed(self):
        self.config.nastran_command_args = ['memory=16gb', 'smp=8']
        with self.assertRaisesRegex(ValueError, '命令参数'):
            task.settings(self.config)

    def test_bxhh_word_records_keep_root_column_order_and_reject_gaps(self):
        words = [1, 1, -.2, 0, 0, -.01, 2, 2, -.1, 0, 0, -.001]
        def line(first, values):
            return f'{first:7d}) '+''.join(f'{v:12.5E}' for v in values)+'\n'
        path = self.root/'case.f06'
        path.write_text('0    TABLE   BXHH\n0RECORD NO.    2\n'
            +line(1, words[:10])+'PAGE HEADING\n'+line(11, words[10:])
            +' END OF      12 WORD RECORD.\n', encoding='ascii')
        rows = task.read_bxhh(path)
        self.assertEqual([row['point'] for row in rows], [1, 2])
        self.assertEqual([row['real'] for row in rows], [-.2, -.1])
        path.write_text(path.read_text().replace('     11)', '     12)'), encoding='ascii')
        with self.assertRaisesRegex(ValueError, '不连续'):
            task.read_bxhh(path)

    def test_bxhh_maps_native_duplicate_roots_to_independent_kxhh_columns(self):
        root = self.root/'case_root'
        directory = root/'native_pk_check'
        directory.mkdir(parents=True)
        for path in (root/'structure.bdf', root/'aero_flutter.bdf', directory/'main_sol145.bdf',
                     directory/'flutter_parameters.bdf', directory/'native_pk_vectors.op4'):
            path.write_text('native')
        identity = np.eye(50, dtype=complex)
        roots = [dict(branch=i+1, root_type='real' if i < 4 else 'oscillatory',
            eigenvalue_real=1e-4 if i < 4 else -1.-i,
            eigenvalue_imag=0. if i < 4 else 10.+i,
            matching_vector=identity[:, (i//2)*2] if i < 4 else identity[:, i]) for i in range(50)]
        records = [dict(point=r['branch'], real=r['eigenvalue_real'], imag=r['eigenvalue_imag']) for r in roots]
        values = dict(mass_kg=1., cg_m=[0., 0., 0.], inertia_cg_kg_m2=np.eye(3))
        bases = dict(transform_from_matrix_to_30km=np.eye(50), alignment_residual=0.)
        physical = dict(minimum_root_mac=1., maximum_physical_projection_residual=0.)
        with (patch.object(task.native, 'completed'), patch.object(task.native, 'fresh_native', return_value=True),
              patch.object(task, 'native_mass_properties_f06', return_value=values),
              patch.object(task.audit, 'check_native_bases', return_value=bases),
              patch.object(task.audit, 'check_physical_basis', return_value=(physical, [None]*46)),
              patch.object(task.state, 'load_roots', return_value=roots),
              patch.object(task, 'read_matrices', return_value={'KXHH': identity}),
              patch.object(task, 'read_bxhh', return_value=records)):
            result, info = task.native_export_roots(directory, {}, {'native_mass': values}, np.eye(50),
                                                    object(), {}, {})
        self.assertEqual(info['summary_real_vector_rank'], 4)
        self.assertEqual(result[1]['native_kxhh_column'], 2)
        self.assertEqual(result[1]['vector_origin'], 'NATIVE_KXHH_BXHH_CONVERTED_TO_AERODYNAMIC_BASIS')

    def test_diagnostic_allows_changed_native_oscillatory_root_count(self):
        root = self.root/'case_root'
        directory = root/'native_pk_check'
        directory.mkdir(parents=True)
        for path in (root/'structure.bdf', root/'aero_flutter.bdf', directory/'main_sol145.bdf',
                     directory/'flutter_parameters.bdf', directory/'native_pk_vectors.op4'):
            path.write_text('native')
        identity = np.eye(50, dtype=complex)
        roots = [dict(branch=i+1, root_type='real' if i < 3 else 'oscillatory',
            eigenvalue_real=-1.-i, eigenvalue_imag=0. if i < 3 else 10.+i,
            matching_vector=identity[:, i]) for i in range(50)]
        records = [dict(point=r['branch'], real=r['eigenvalue_real'], imag=r['eigenvalue_imag']) for r in roots]
        values = dict(mass_kg=1., cg_m=[0., 0., 0.], inertia_cg_kg_m2=np.eye(3))
        bases = dict(transform_from_matrix_to_30km=np.eye(50), alignment_residual=0.)
        physical = dict(minimum_root_mac=1., maximum_physical_projection_residual=0.)
        with (patch.object(task.native, 'completed'), patch.object(task.native, 'fresh_native', return_value=True),
              patch.object(task, 'native_mass_properties_f06', return_value=values),
              patch.object(task.audit, 'check_native_bases', return_value=bases),
              patch.object(task.audit, 'check_physical_basis', return_value=(physical, [None]*47)) as check,
              patch.object(task.state, 'load_roots', return_value=roots),
              patch.object(task, 'read_matrices', return_value={'KXHH': identity}),
              patch.object(task, 'read_bxhh', return_value=records)):
            _, info = task.native_export_roots(directory, {}, {'native_mass': values}, np.eye(50),
                                               object(), {}, {}, variable_root_count=True)
        self.assertEqual(info['physical_root_count'], 47)
        self.assertIsNone(check.call_args.kwargs['expected_count'])

    def test_default_and_missing_postprocess_never_call_solver(self):
        accepted = {'status': 'PASS_WITH_ASSUMED_IMU',
                    'full_modal_basis_alignment_status': 'PASS_PHYSICAL_RECONSTRUCTION'}
        trimmed = {'trim_numerical_status': 'PASS', 'source_preservation_status': 'PASS'}
        paths = {'case': self.root/'case'}
        with (patch.object(task, 'preserve_snapshot', return_value={}),
              patch.object(task.audit, 'paths_for', return_value=paths),
              patch.object(task.audit, 'load_source', return_value=(None, {}, None)),
              patch.object(task.audit, 'read_json', side_effect=[accepted, trimmed, accepted, trimmed]),
              patch.object(task.trim_task, 'expected_inputs', return_value={}),
              patch.object(task.trim_task, 'prepare_inputs', return_value=[]),
              patch.object(task, 'fresh_native', side_effect=[True, False]),
              patch.object(task.native, 'completed'),
              patch.object(task, 'prepare_native', return_value=self.root/'case'),
              patch.object(task, 'run_nastran') as solver,
              patch.object(task, '_write_outputs')):
            prepared = task.run_repair(self.config)
            missing = task.run_repair(self.config, postprocess_only=True)
        self.assertEqual(prepared['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(missing['status'], 'FAIL')
        self.assertIn('1g原生结果', missing['error'])
        solver.assert_not_called()
        with self.assertRaisesRegex(ValueError, '互斥'):
            task.run_repair(self.config, run_requested=True, postprocess_only=True)

    def test_failed_optional_solve_is_never_retried(self):
        directory = self.root/'native_pk_check'
        with (patch.object(task, 'capability_check', return_value={'status': 'PASS'}),
              patch.object(task, 'scratch_check'),
              patch.object(task, 'run_nastran', side_effect=RuntimeError('native failure')) as solver,
              patch.object(task, 'native_export_roots', side_effect=ValueError('missing result'))):
            no_roots, before = task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                run_requested=False, needed=True)
            self.assertIsNone(no_roots)
            self.assertEqual(before['solver_calls'], 0)
            _, failed = task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                run_requested=True, needed=True)
            _, repeated = task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                run_requested=True, needed=True)
        self.assertEqual((failed['native_export_status'], failed['solver_calls']), ('FAIL', 1))
        self.assertEqual((repeated['native_export_status'], repeated['solver_calls']), ('FAIL', 0))
        self.assertEqual(solver.call_count, 1)

    def test_accepted_optional_result_reused_without_solver(self):
        directory = self.root/'native_pk_check'
        directory.mkdir()
        (directory/'solver_attempt.json').write_text('{"status":"COMPLETE"}')
        expected = [{'branch': 1}]
        with (patch.object(task, 'native_export_roots', return_value=(expected, {'status': 'PASS'})),
              patch.object(task, 'run_nastran') as solver):
            roots, result = task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                run_requested=True, needed=True)
        self.assertEqual(roots, expected)
        self.assertEqual((result['native_export_status'], result['solver_calls']), ('PASS', 0))
        solver.assert_not_called()

    def test_unregistered_native_output_is_preserved_and_never_retried(self):
        directory = self.root/'native_pk_check'
        directory.mkdir()
        path = directory/'main_sol145.f06'
        path.write_text('partial native result')
        with patch.object(task, 'run_nastran') as solver, self.assertRaisesRegex(ValueError, '未登记'):
            task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                                        run_requested=True, needed=True)
        self.assertEqual(path.read_text(), 'partial native result')
        solver.assert_not_called()

    def test_running_attempt_is_not_interpreted_as_failed_or_restarted(self):
        directory = self.root/'native_pk_check'
        directory.mkdir()
        (directory/'solver_attempt.json').write_text('{"status":"STARTED"}')
        (directory/'.main_sol145.run.lock').write_text('lock')
        with (patch.object(task, 'native_export_roots') as reader,
              patch.object(task, 'run_nastran') as solver):
            _, result = task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                run_requested=True, needed=True)
        self.assertEqual(result['native_export_status'], 'RUNNING')
        self.assertEqual(result['solver_calls'], 0)
        reader.assert_not_called()
        solver.assert_not_called()

    def test_scratch_failure_prevents_solver_and_does_not_create_attempt(self):
        directory = self.root/'native_pk_check'
        with (patch.object(task, 'capability_check', return_value={'status': 'PASS'}),
              patch.object(task, 'scratch_check', side_effect=ValueError('scratch失败')),
              patch.object(task, 'run_nastran') as solver):
            with self.assertRaisesRegex(ValueError, 'scratch'):
                task.optional_native_export(directory, {}, {}, np.eye(1), self.config,
                                            run_requested=True, needed=True)
        self.assertFalse((directory/'solver_attempt.json').exists())
        solver.assert_not_called()

    def test_nonfinite_candidate_aerodynamics_is_rejected(self):
        candidate = self.root/'candidate.npz'
        matrices = self.root/'matrices.npz'
        k = np.geomspace(1e-7, 1., 91)
        qhh = np.zeros((91, 50, 50), dtype=complex)
        qdelta = np.zeros((91, 50), dtype=complex)
        native = np.zeros((3, 50, 51), dtype=complex)
        native[0, 0, 0] = np.nan
        np.savez(candidate, k=k[:3], native_Q=native)
        np.savez(matrices, reduced_frequencies=k, Qhh=qhh, Qhdelta=qdelta)
        with self.assertRaisesRegex(ValueError, '气动矩阵'):
            task.check_candidate(candidate, matrices, self.root, np.eye(50), np.eye(50), {}, {})

    def test_failed_fit_is_not_misreported_as_pole_failure(self):
        quality = dict(rfa_fit_status='FAIL', effective_mass_status='PASS', realization_closure_status='PASS')
        reasons = task.validation_reasons(quality, True, {'status': 'PASS'}, 'PASS')
        self.assertEqual(reasons, ['Roger频域拟合未通过'])


if __name__ == '__main__':
    unittest.main()
