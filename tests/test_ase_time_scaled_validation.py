import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Nastran import ase_time_scaled_analysis as analysis
from Nastran import ase_time_scaled_validation as task
from Nastran import ase_low_frequency_native_export as export
from Nastran.roger_rfa import evaluate, low_frequency_constraints, realize
from Nastran.structure_native import _read_model


class TimeScaledValidationTest(unittest.TestCase):
    def test_native_roger_anchor_preserves_control_and_matches_low_frequency(self):
        rng = np.random.default_rng(4)
        n, beta = 2, np.array([.2, .8])
        coeff = rng.normal(size=(5, n, n+1))*.01
        transform = np.array([[0., 1.], [-1., 0.]])
        k = np.array([1e-4, 1e-3, .01, .1])
        transformed = np.empty_like(coeff)
        for i, block in enumerate(coeff):
            transformed[i, :, :n] = transform.T@block[:, :n]@transform
            transformed[i, :, n] = transform.T@block[:, n]
        expected = transformed.copy()
        expected[0, :, :n] += .002
        expected[1, :, :n] -= .003
        native = evaluate(expected, beta, 1j*k)[:, :, :n]
        corrected = analysis.native_basis_roger(coeff, beta, transform, k, native)
        zero, slope = low_frequency_constraints(k, native)
        result_zero, result_slope = low_frequency_constraints(k, evaluate(corrected, beta, 1j*k)[:, :, :n])
        np.testing.assert_allclose(result_zero, zero, atol=1e-10)
        np.testing.assert_allclose(result_slope, slope, atol=1e-9)
        np.testing.assert_allclose(corrected[:, :, n], transformed[:, :, n])

    def test_rebuilt_candidate_checks_fit_and_closure(self):
        rng = np.random.default_rng(8)
        n, beta = 8, np.array([.2, .8])
        coeff = rng.normal(size=(5, n, n+1))*.001
        k = np.geomspace(1e-6, 1., 24)
        direct_k = np.r_[k[:3], .001, .01, .1, .5, 1.]
        data = dict(beta=beta, coefficients=coeff, native_Q=evaluate(coeff, beta, 1j*k), k=k,
                    damping=np.zeros((n,n)), dynamic_pressure_pa=np.array(2.), tau_s=np.array(.1))
        direct = evaluate(coeff, beta, 1j*direct_k)[:, :, :n]
        built, quality, _, _, _ = analysis.build_direct_gaf_candidate(data, np.eye(n), np.eye(n),
            10*np.eye(n), direct_k, direct, np.ones(n), np.ones(n),
            dict(omega_rad_s=10., damping_ratio=.7, dc_gain=1.))
        self.assertEqual(quality['rfa_fit_status'], 'PASS')
        self.assertEqual(quality['realization_closure_status'], 'PASS')
        self.assertEqual(built['A'].shape, (2*n+len(beta)*n+2,)*2)
        altered = direct.copy()
        altered[-2] *= 3.
        _, failed, _, _, _ = analysis.build_direct_gaf_candidate(data, np.eye(n), np.eye(n),
            10*np.eye(n), direct_k, altered, np.ones(n), np.ones(n),
            dict(omega_rad_s=10., damping_ratio=.7, dc_gain=1.))
        self.assertEqual(failed['rfa_fit_status'], 'FAIL')

    def test_time_unit_similarity_of_state_equations(self):
        n, lag_count = 2, 1
        coefficients = np.arange((3+lag_count)*n*(n+1), dtype=float).reshape(4, n, n+1)*1e-4
        mass, damping, stiffness = np.diag([1., 2.]), np.diag([.1, .2]), np.diag([10., 30.])
        params = dict(omega_rad_s=10., damping_ratio=.7, dc_gain=1.)
        a, b, _, _ = realize(mass, damping, stiffness, coefficients, np.array([.4]), 5., .2, params)
        c = task.SCALE
        scaled, scaled_b, _, _ = realize(mass, c*damping, c*c*stiffness, coefficients,
            np.array([.4]), c*c*5., .2/c, dict(params, omega_rad_s=c*params['omega_rad_s']))
        similarity = np.diag([1.]*n+[c]*n+[1.]*(n*lag_count)+[1., c])
        np.testing.assert_allclose(scaled, c*similarity@a@np.linalg.inv(similarity), rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(scaled_b, c*similarity@b, rtol=1e-12, atol=1e-8)

    def test_si_conversion_preserves_dimensionless_quantities(self):
        row = analysis.to_si(dict(eigenvalue_real=1., eigenvalue_imag=30., frequency_hz=4.,
            velocity_m_s=120722.28, dynamic_pressure_pa=131237689.34,
            nastran_damping_g=0.02, printed_reduced_frequency=0.1))
        self.assertAlmostEqual(row['eigenvalue_real'], 0.01)
        self.assertAlmostEqual(row['eigenvalue_imag'], 0.3)
        self.assertAlmostEqual(row['velocity_m_s'], 1207.2228)
        self.assertAlmostEqual(row['dynamic_pressure_pa'], 13123.768934)
        self.assertEqual(row['nastran_damping_g'], 0.02)
        self.assertEqual(row['printed_reduced_frequency'], 0.1)

    def test_native_root_count_and_basis_transform(self):
        rows, vectors = [], []
        for i in range(50):
            rows.append(dict(subcase=1, branch=i+1, eigenvalue_real=i*0.01, eigenvalue_imag=10+i,
                root_type='oscillatory', frequency_hz=(10+i)/(2*np.pi), nastran_damping_g=0.,
                velocity_m_s=120722.28, dynamic_pressure_pa=131237689.34))
            vec = np.eye(50, dtype=complex)[:, i]
            vectors.append(dict(subcase=1, eigenvalue=complex(i*0.01, 10+i), coordinates=vec,
                                eigenvalue_tokens=(f'{i*0.01:.5E}', f'{10+i:.5E}')))
        transform = np.eye(50)
        transform[0, 0] = -1
        with patch.object(analysis, 'read_f06_roots', return_value=rows), \
             patch.object(analysis, 'read_pk_modal_vectors_f06', return_value=vectors), \
             patch.object(analysis.native, 'remaining_real_roots', return_value=[]):
            result = analysis.native_roots(Path('unused'), transform, np.eye(50))
            self.assertEqual(len(result), 50)
            self.assertEqual(result[0]['coordinates'][0], -1)
            self.assertAlmostEqual(result[0]['eigenvalue_imag'], .1)
        with patch.object(analysis, 'read_f06_roots', return_value=rows), \
             patch.object(analysis, 'read_pk_modal_vectors_f06', return_value=vectors[:-1]):
            with self.assertRaises(ValueError):
                analysis.native_roots(Path('unused'), transform, np.eye(50))
        initial = dict(result[0])
        converted = analysis.roots_in_native_basis([initial], transform, np.eye(50))[0]
        self.assertEqual(converted['coordinates'][0], 1.)
        native_vector = np.ones(50, dtype=complex)
        exact = analysis.roots_in_native_basis([dict(initial, native_coordinates=native_vector)],
                                                transform, np.eye(50))[0]
        np.testing.assert_array_equal(exact['coordinates'], native_vector)

    def test_low_frequency_force_balance_detects_a_bad_root(self):
        k = np.array([.001, .003, .01])
        qhh = np.zeros((3, 1, 1), dtype=complex)
        qhh[:, 0, 0] = 0.000004
        root = dict(branch=1, root_type='oscillatory', eigenvalue_real=0.,
                    eigenvalue_imag=.002, coordinates=np.ones(1))
        good = analysis.low_frequency_force_residuals([root], k, qhh, np.eye(1),
            np.array([[.000008]]), 1., 1.)
        self.assertEqual(good[0]['status'], 'PASS')
        bad = analysis.low_frequency_force_residuals([dict(root, eigenvalue_imag=.003)], k, qhh,
            np.eye(1), np.array([[.000008]]), 1., 1.)
        self.assertEqual(bad[0]['status'], 'UNRESOLVED')

    def test_real_root_force_audit_reports_strict_and_sensitivity_states(self):
        k = np.array([.001, .003, .01])
        qhh = np.ones((3, 1, 1), dtype=complex)
        root = dict(branch=1, root_type='real', eigenvalue_real=0., coordinates=np.ones(1))
        good = analysis.near_zero_real_force_residuals([root], k, qhh, np.eye(1),
            np.eye(1), 1., 1.)
        self.assertEqual(good[0]['strict_status'], 'PASS')
        self.assertEqual(good[0]['status'], 'PASS')
        bad = analysis.near_zero_real_force_residuals([root], k, qhh, np.eye(1),
            2*np.eye(1), 1., 1.)
        self.assertEqual(bad[0]['strict_status'], 'NOT_PASSED')
        self.assertEqual(bad[0]['status'], 'UNRESOLVED')
        finite_k = (1.+k**2).astype(complex)[:, None, None]
        qualified = analysis.near_zero_real_force_residuals([root], k, finite_k, np.eye(1),
            np.array([[1.0000024]]), 1., 1.)
        self.assertEqual(qualified[0]['strict_status'], 'NOT_PASSED')
        self.assertEqual(qualified[0]['status'], 'PASS_WITH_FINITE_K_SENSITIVITY')

    def test_near_repeated_roots_need_independent_subspaces(self):
        e1, e2 = np.eye(2, dtype=complex)
        roots = [dict(branch=1, root_type='oscillatory', eigenvalue_real=0., eigenvalue_imag=1.,
                      matching_vector=e1),
                 dict(branch=2, root_type='oscillatory', eigenvalue_real=0., eigenvalue_imag=1.001,
                      matching_vector=e2)]
        matches = [dict(native_branch=1, state_space_index=10, status='PASS'),
                   dict(native_branch=2, state_space_index=11, status='PASS')]
        numerical = [dict(index=10, matching_vector=e2), dict(index=11, matching_vector=e1)]
        self.assertEqual(analysis.near_repeated_subspaces(roots, matches, numerical)[0]['status'], 'PASS')
        numerical[1]['matching_vector'] = e2
        self.assertEqual(analysis.near_repeated_subspaces(roots, matches, numerical)[0]['status'], 'UNRESOLVED')

    def test_low_frequency_export_preparation_is_read_only_until_prepared(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference = root/'reference'
            reference.mkdir()
            for name in ('main_sol145.bdf', 'flutter_parameters.bdf'):
                (reference/name).write_bytes((task.CASE/name).read_bytes())
            (reference/'solver_attempt.json').write_text('{"status":"COMPLETE"}', encoding='utf8')
            target = root/'export'
            with patch.object(export.scaled, 'prepare', return_value=reference), \
                 patch.object(export, 'CASE', target), patch.object(export.native, 'completed'), \
                 patch.object(export, 'run_nastran') as solver:
                with self.assertRaises(ValueError):
                    export.prepare(read_only=True)
                self.assertFalse(target.exists())
                export.prepare()
                export.prepare(read_only=True)
                written = _read_model(target/'flutter_parameters.bdf')
                self.assertEqual(sorted({float(k) for m in written.mkaeros for k in m.reduced_freqs}), list(export.K))
                deck = (target/'main_sol145.bdf').read_bytes()
                self.assertIn(b'QEXUNIT=100+CNTR', deck)
                self.assertIn(b'LOW GAF EXPORT COMPLETE - NO ROOT SCAN', deck)
                self.assertLess(deck.index(b'LOW GAF EXPORT COMPLETE - NO ROOT SCAN'),
                                deck.index(b"ALTER 'EQUIVX.*KXHH'"))
                solver.assert_not_called()

    def test_export_requires_identical_complete_native_basis(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, direct = root/'reference', root/'direct'
            reference.mkdir()
            direct.mkdir()
            (direct/'solver_attempt.json').write_text('{"status":"COMPLETE"}', encoding='utf8')
            for p in (root/'time_scaled_structure.bdf', root/'time_scaled_aero_flutter.bdf',
                      direct/'main_sol145.bdf', direct/'flutter_parameters.bdf'):
                p.write_text('input', encoding='ascii')
            trace = ''.join(f'^^^LOW GAF {i} 4.0 {k:.8E}\n' for i, k in enumerate(export.K, 1))
            (direct/'main_sol145.f06').write_text(trace+'^^^LOW GAF EXPORT COMPLETE - NO ROOT SCAN\n', encoding='ascii')
            (reference/'native_basis.op4').write_bytes(b'same whole basis')
            (direct/'native_basis.op4').write_bytes(b'same whole basis')
            for i in range(1, len(export.K)+1):
                (direct/f'gaf_{i:03d}.op4').write_bytes(b'matrix')
            with patch.object(export, 'prepare', return_value=direct), \
                 patch.object(export.scaled, 'CASE', reference), patch.object(export.scaled, 'OUTPUT', root), \
                 patch.object(export.native, 'completed'), patch.object(export.native, 'fresh_native', return_value=True), \
                 patch.object(export, 'read_native_basis', return_value=(np.eye(50), np.eye(50), np.eye(50))), \
                 patch.object(export, 'read_matrices', return_value={'QHH': np.eye(50, dtype=complex)}):
                k, q, transform, residual = export.read_export()
                self.assertEqual(len(k), len(export.K))
                self.assertEqual(q.shape, (len(export.K), 50, 50))
                self.assertEqual(residual, 0.)
                np.testing.assert_array_equal(transform, np.eye(50))
                (reference/'native_basis.op4').write_bytes(b'different full basis')
                with self.assertRaises(ValueError):
                    export.read_export()

    def test_material_scaling_preserves_nonmaterial_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'structure.bdf'
            path.write_text('GRID           1              0.      0.      0.\n'
                'MAT1*                  1    70000000000.26315789473.6842             .33\n'
                '*                  2700.\n', encoding='ascii')
            result = task.scaled_material(path)
            self.assertTrue(result.startswith(path.read_bytes().split(b'MAT1*')[0]))
            out = Path(folder)/'scaled.bdf'
            out.write_bytes(result)
            mat = _read_model(out).materials[1]
            self.assertAlmostEqual(mat.e/1e4, 70e9, delta=1.)
            self.assertAlmostEqual(mat.g/1e4, 26315789473.6842, delta=1.)
            self.assertEqual(mat.rho, 2700.)

    def test_velocity_scaling_retains_other_cards(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'flutter.bdf'
            path.write_bytes((task.SOURCE/'native_pk_check/flutter_parameters.bdf').read_bytes())
            data = task.scaled_flutter(path)
            out = Path(folder)/'scaled.bdf'
            out.write_bytes(data)
            old, new = _read_model(path), _read_model(out)
            self.assertAlmostEqual(new.flfacts[23005].factors[0], -120722.28)
            self.assertAlmostEqual(old.methods[1].shfscl, 8.)
            self.assertAlmostEqual(new.methods[1].shfscl, 800.)
            self.assertEqual(list(old.flfacts[23003].factors), list(new.flfacts[23003].factors))
            self.assertEqual(list(old.flfacts[23004].factors), list(new.flfacts[23004].factors))
            self.assertEqual([list(x.reduced_freqs) for x in old.mkaeros],
                             [list(x.reduced_freqs) for x in new.mkaeros])
            # k = omega*b/V and q/K are invariant under the chosen unit change.
            self.assertAlmostEqual((100*0.0003658672)/(100*1207.2228),
                                   0.0003658672/1207.2228)
            self.assertAlmostEqual((100*1207.2228)**2/(100**2), 1207.2228**2)

    def test_prepare_never_calls_solver_and_repeated_input_is_stable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'source'
            case = source/'native_pk_check'
            case.mkdir(parents=True)
            (source/'structure.bdf').write_text(
                'MAT1*                  1    70000000000.26315789473.6842             .33\n'
                '*                  2700.\n', encoding='ascii')
            (source/'aero_flutter.bdf').write_text('AERO           0        8.338239  .01801\n', encoding='ascii')
            (case/'flutter_parameters.bdf').write_bytes(
                (task.SOURCE/'native_pk_check/flutter_parameters.bdf').read_bytes())
            (case/'main_sol145.bdf').write_text(
                "INCLUDE '../structure.bdf'\nINCLUDE '../aero_flutter.bdf'\n", encoding='ascii')
            output = root/'output'
            target = output/'aircraft_time_scale_100'
            with patch.object(task, 'SOURCE', source), patch.object(task, 'OUTPUT', output), \
                    patch.object(task, 'CASE', target), patch.object(task.native, 'completed'), \
                    patch.object(task, 'run_nastran') as solver:
                with self.assertRaises(ValueError):
                    task.prepare(read_only=True)
                self.assertFalse(output.exists())
                self.assertEqual(task.prepare(), target)
                self.assertEqual(task.prepare(), target)
                self.assertEqual(task.prepare(read_only=True), target)
                solver.assert_not_called()
                (output/'time_scaled_aero_flutter.bdf').write_text('unexpected', encoding='ascii')
                with self.assertRaises(ValueError):
                    task.prepare()
                solver.assert_not_called()

    def test_failed_attempt_is_not_reused_and_completed_does_not_resolve(self):
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder)
            marker = case/'solver_attempt.json'
            with patch.object(task, 'prepare', return_value=case), \
                 patch.object(task.native, 'completed') as completed, \
                 patch.object(task, 'run_nastran') as solver:
                marker.write_text(json.dumps({'status': 'FAIL'}), encoding='utf8')
                with self.assertRaises(ValueError):
                    task.run()
                solver.assert_not_called()
                completed.assert_not_called()
                marker.write_text(json.dumps({'status': 'COMPLETE'}), encoding='utf8')
                task.run()
                solver.assert_not_called()
                completed.assert_called_once()

    def test_postprocessing_missing_results_does_not_call_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            case = output/'case'
            case.mkdir()
            (output/'results_analysis').mkdir()
            (output/'results_analysis/ase_state_space.npz').write_bytes(b'stale')
            with patch.object(task, 'OUTPUT', output), patch.object(task, 'CASE', case), \
                 patch.object(task, 'prepare'), patch.object(task, 'run_nastran') as solver, \
                 patch.object(analysis, 'write_report'):
                result = analysis.check_and_analyze()
                self.assertEqual(result['status'], 'ASE_UNRESOLVED')
                self.assertFalse(result['ASE_STATE_SPACE_VALIDATED'])
                self.assertIn('solver_attempt.json', result['error'])
                self.assertFalse((output/'results_analysis/ase_state_space.npz').exists())
                solver.assert_not_called()


if __name__ == '__main__':
    unittest.main()
