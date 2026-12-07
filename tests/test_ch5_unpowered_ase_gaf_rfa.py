"""Stage 2 自检；所有原生提交均 mock，不启动 Nastran。"""
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.linalg import eig

from Nastran import ch5_unpowered_ase_gaf_rfa as stage
from Nastran import ch5_unpowered_ase_structure as structure


class StageTwoTests(unittest.TestCase):
    def setUp(self):
        self.c = stage.load_config(stage.WORKSPACE/'project_config_ch5_unpowered_ase.json')
        self.guard = patch.object(stage, 'run_nastran', side_effect=AssertionError('Real solver forbidden in tests'))
        self.native = self.guard.start(); self.addCleanup(self.guard.stop)

    def test_cli_defaults_and_mutual_exclusion(self):
        args = stage.parser().parse_args([])
        self.assertFalse(args.run or args.postprocess_only)
        self.assertEqual(args.config.name, 'project_config_ch5_unpowered_ase.json')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            stage.parser().parse_args(['--run', '--postprocess-only'])
        self.assertEqual(exc.exception.code, 2)

    def test_stage1_config_and_parser_remain_compatible(self):
        c = structure.load_config(self.c['config_path'])
        self.assertEqual(c['mass_mount'], dict(mass_kg=4000., position_basic_m=[8.839, 0., 0.]))
        self.assertEqual(len(c['flight_conditions']), 5)
        self.assertEqual(c['shared_model']['inputs'], ['delta_e', 'delta_a'])
        self.assertEqual(c['stage2_gaf_rfa']['expected_caero_patches'], 23)
        self.assertEqual(c['stage2_gaf_rfa']['roger_lag_counts'], [12, 16, 20, 24])
        self.assertEqual(c['timeout_seconds'], 14400)
        self.assertEqual(c['stage2_gaf_rfa']['memory'], '8gb')
        self.assertEqual(c['stage2_gaf_rfa']['timeout_seconds'], 28800)
        self.assertNotEqual(c['scratch_root'].drive.lower(), 'c:')
        self.assertTrue(structure.parser().parse_args(['--postprocess-only']).postprocess_only)
        self.native.assert_not_called()

    def test_sampling_partition_static_anchors_and_no_blind_in_replay(self):
        for point in self.c['stage2_gaf_rfa']['conditions']:
            k, sets = stage.sampling(point)
            self.assertEqual(len(k), 60)
            self.assertEqual([len(sets[key]) for key in ('train', 'holdout', 'final_blind')], [46, 8, 6])
            self.assertFalse(set(stage.replay_indices(point)) & set(sets['final_blind']))
            self.assertTrue(np.all(k[stage.replay_indices(point)] >= .001))
            changed = copy.deepcopy(point); changed['final_blind'].append(changed['train'][-1])
            with self.assertRaises(ValueError): stage.sampling(changed)

    def test_22_to_16_projection_mass_stiffness_and_exact_e10(self):
        rng = np.random.default_rng(37)
        transform, _ = np.linalg.qr(rng.normal(size=(22, 22)))
        eigen = np.r_[np.zeros(6), np.arange(7, 23)**2.]
        signs = np.where(np.arange(10) % 2, -1., 1.)
        data, checks = stage.reduce_basis(np.eye(22), transform.T@np.diag(eigen)@transform,
            transform, stage.MODE_IDS, signs, eigen, 2*eigen, np.diag(np.arange(1, 7)))
        self.assertEqual(data['projection'].shape, (22, 16))
        np.testing.assert_allclose(data['native_mass'], np.eye(16), atol=2e-15)
        np.testing.assert_allclose(np.diag(data['K_E05'])[6:], eigen[stage.MODE_IDS-1])
        np.testing.assert_array_equal(data['K_E10'], 2*data['K_E05'])
        np.testing.assert_allclose(np.diag(data['mass'])[:6], np.arange(1, 7)**2.)
        self.assertLess(checks['elastic_stiffness_relative_error'], 1e-14)
        with self.assertRaisesRegex(ValueError, 'MASS'):
            stage.reduce_basis(2*np.eye(22), np.diag(eigen), np.eye(22), stage.MODE_IDS, signs,
                               eigen, 2*eigen, np.eye(6))
        with self.assertRaisesRegex(ValueError, 'E10'):
            stage.reduce_basis(np.eye(22), np.diag(eigen), np.eye(22), stage.MODE_IDS, signs,
                               eigen, 2.01*eigen, np.eye(6))

    def test_native_basis_alignment_and_shape_guard(self):
        rng = np.random.default_rng(3); source = rng.normal(size=(80, 22))
        t, _ = np.linalg.qr(rng.normal(size=(22, 22)))
        result, error = stage.align_basis(source, source@t)
        np.testing.assert_allclose(result, t, atol=2e-15)
        self.assertLess(error, 1e-14)
        with self.assertRaises(ValueError): stage.align_basis(source, source[:-1])

    def test_explicit_source_basis_filters_autospc_rotations_only(self):
        model = SimpleNamespace(spcs={}, mpcs={}, spoints={}, epoints={}, rigid_elements={},
                                nodes={10: SimpleNamespace(cp=0, cd=0), 20: SimpleNamespace(cp=0, cd=0)})
        data = np.ones((22, 2, 6))
        data[:, 1, 3] = 0.  # GRID 20 DOF 4 (Rx) drilling rotation eliminated by AUTOSPC
        table = SimpleNamespace(node_gridtype=np.array([[10, 1], [20, 1]]), data=data)
        phi, dofs, _, autospc = stage.explicit_source_basis(model, table, count=22)
        self.assertEqual(phi.shape, (11, 22))
        self.assertEqual(autospc, [(20, 4)])
        self.assertNotIn((20, 4), dofs)
        bad = data.copy(); bad[:, 0, 2] = 0.  # Translational DOF 3 must never be silently dropped
        with self.assertRaisesRegex(ValueError, 'translational'):
            stage.explicit_source_basis(model, SimpleNamespace(node_gridtype=table.node_gridtype, data=bad), count=22)

    def test_physical_mass_checks_independently_recover_cg_from_rigid_coupling(self):
        reference = dict(mass_kg=10., cg_m=[16., 0., 0.], inertia_cg_kg_m2=np.eye(3)*1e12)
        for dx, accepted in [(1e-6, True), (.001, False)]:
            offset = np.array([dx, 0., 0.])
            skew = np.array([[0., 0., 0.], [0., 0., -dx], [0., dx, 0.]])
            matrix = np.eye(16); matrix[:3, :3] = 10*np.eye(3)
            matrix[:3, 3:6] = -10*skew; matrix[3:6, :3] = 10*skew
            matrix[3:6, 3:6] = np.eye(3)*1e12+10*(dx*dx*np.eye(3)-np.outer(offset, offset))
            if accepted:
                checks = stage.physical_mass_checks(matrix, reference)
                np.testing.assert_allclose(checks['recovered_cg_basic_m'], [16-dx, 0., 0.])
                self.assertAlmostEqual(checks['physical_cg_relative_error'], dx/16)
            else:
                with self.assertRaisesRegex(ValueError, 'mass/CG'):
                    stage.physical_mass_checks(matrix, reference)

    def test_fit_never_reads_holdout_or_blind_values(self):
        point = self.c['stage2_gaf_rfa']['conditions'][0]; options = self.c['stage2_gaf_rfa']
        k, sets = stage.sampling(point); beta = np.geomspace(.005, 8.75, 12)
        rng = np.random.default_rng(5); coeff = rng.normal(size=(15, 16, 18))*1e-3
        samples = np.einsum('kl,lij->kij', stage.roger_basis(k, beta), coeff)
        b1, c1, _ = stage.fit_roger(point, samples, 12, options)
        samples[sets['final_blind']] = np.nan; samples[sets['holdout']] = 1e30+1e30j
        b2, c2, _ = stage.fit_roger(point, samples, 12, options)
        np.testing.assert_array_equal(b1, b2); np.testing.assert_array_equal(c1, c2)

    def test_roger_realization_recovers_actual_state_space_and_both_stiffnesses(self):
        rng = np.random.default_rng(12); beta = np.geomspace(.005, 5, 12)
        coeff = rng.normal(size=(15, 16, 18))*1e-6
        mass = np.eye(16); stiffness = np.diag(np.r_[np.zeros(6), np.arange(1, 11)*100.])
        point = dict(qbar=120., tau=.01)
        data = dict(native_mass=mass, K_E05=stiffness, K_E10=2*stiffness,
                    k=np.array([1e-6, .001, .02, .2, .7, 2.]))
        for variant in ('E05', 'E10'):
            a, b, check = stage.roger_realization(mass, data['K_'+variant], np.zeros((16, 16)),
                                                 coeff, beta, point['qbar'], point['tau'])
            self.assertLess(check['linear_solve_relative_residual'], 1e-10)
            self.assertLess(stage.frequency_recovery(a, b, data, variant, coeff, beta, point), 1e-6)
            ki = .23; s = 1j*ki/point['tau']
            direct = np.einsum('l,lij->ij', stage.roger_basis([ki], beta)[0], coeff)
            expected = np.linalg.solve(s*s*mass+data['K_'+variant]-point['qbar']*direct[:, :16], point['qbar']*direct[:, 16:])
            response = np.linalg.solve(s*np.eye(len(a))-a, b@np.vstack((np.eye(2), s*np.eye(2), s*s*np.eye(2))))[:16]
            np.testing.assert_allclose(response, expected, rtol=1e-9, atol=1e-13)

    def test_pk_matching_uses_actual_10_or_11_roots_and_rejects_missing_branch(self):
        for rigid_count in (0, 1):
            omega = np.r_[np.arange(1, rigid_count+1), np.zeros(6-rigid_count), np.arange(10, 110, 10)]
            a = np.block([[np.zeros((16, 16)), np.eye(16)], [-np.diag(omega**2), -.01*np.eye(16)]])
            values, vectors = eig(a); indices = np.flatnonzero(values.imag > .05)
            native = [dict(eigenvalue=values[j], coordinates=vectors[:16, j], native_vector_ordinal=i+1)
                      for i, j in enumerate(indices)]
            rows, _ = stage.match_pk(a, native, self.c['stage2_gaf_rfa'])
            self.assertEqual(len(rows), 10+rigid_count)
            self.assertTrue(all(r['passed'] for r in rows))
            with self.assertRaises(ValueError): stage.match_pk(a, native[:-1], self.c['stage2_gaf_rfa'])

    def test_pk_dual_audit_separates_ik_accuracy_from_p_vs_pk_continuation_shift(self):
        beta = np.geomspace(.005, 5., 12)
        mass = np.eye(16); stiffness = np.diag(np.r_[np.zeros(6), np.arange(1, 11)*100.])
        qbar, tau = 150., .01
        coeff = np.zeros((3+len(beta), 16, 18))
        # Pure linear damping on elastic modes + stronger lag term on mode 7 (index 6) to induce measurable p-vs-PK shift.
        for idx in range(6, 16):
            coeff[1, idx, idx] = -0.02 * np.sqrt(stiffness[idx, idx]) / (qbar * tau)
        coeff[3, 6, 6] = -0.35
        a, _, _ = stage.roger_realization(mass, stiffness, np.zeros((16, 16)), coeff, beta, qbar, tau)
        ctx = dict(mass=mass, stiffness=stiffness, coeff=coeff, beta=beta, qbar=qbar, tau=tau)
        # Construct exact imaginary-axis PK reference eigenvalues from the same Roger Q(ik) operator.
        vals_p, vecs_p = eig(a); idx_p = np.flatnonzero(vals_p.imag > .05)
        native = []
        for ord_i, j in enumerate(idx_p):
            lam_ik, _ = stage.pk_ik_branch(vals_p[j], vecs_p[:16, j], ctx)
            native.append(dict(eigenvalue=lam_ik, coordinates=vecs_p[:16, j], native_vector_ordinal=ord_i+1))
        rows, _ = stage.match_pk(a, native, self.c['stage2_gaf_rfa'], pk_context=ctx)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r['is_elastic_branch'] for r in rows))
        self.assertTrue(all(r['pk_ik_damping_ratio_error'] < 1e-10 for r in rows))
        self.assertTrue(all(r['passed'] for r in rows))
        self.assertGreater(max(r['p_vs_pk_continuation_shift'] for r in rows), 0.0)
        # Perturb an elastic reference damping by 3e-4 (> 1e-4): must fail Roger-PK(ik) even if within 5% relative!
        bad_native = copy.deepcopy(native)
        r0 = bad_native[0]['eigenvalue']
        bad_native[0]['eigenvalue'] = complex(r0.real - 3e-4 * abs(r0), r0.imag)
        bad_rows, _ = stage.match_pk(a, bad_native, self.c['stage2_gaf_rfa'], pk_context=ctx)
        self.assertFalse(all(r['passed'] for r in bad_rows))
        self.assertFalse(bad_rows[0]['pk_ik_passed'])

    def test_final_blind_cannot_change_already_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            (Path(tmp)/'results_analysis').mkdir()
            point = c['stage2_gaf_rfa']['conditions'][0]
            beta = np.arange(1., 13.); coeff = np.zeros((15, 16, 18))
            record = stage.commit_selection(c, point, beta, coeff, [])
            record['final_blind_evaluated'] = True
            stage.write_json(Path(tmp)/f'results_analysis/stage2_model_selection_{point["name"]}.json', record)
            stage.commit_selection(c, point, beta, coeff, [])
            with self.assertRaisesRegex(ValueError, 'leak'):
                stage.commit_selection(c, point, beta*1.01, coeff, [])

    def test_dry_run_only_prepares_and_preserves_stage1_documentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            (Path(tmp)/'任务说明.txt').write_text('Stage1 original\n', encoding='utf-8')
            stage.write_json(Path(tmp)/'results_analysis/stage2_gaf_rfa_summary.json',
                             {'execution_notes': ['既有启动失败不作为有效结果复用。']})
            with patch.object(stage, 'stage1_sources', return_value={}), \
                 patch.object(stage, 'reference_points', return_value=[]), \
                 patch.object(stage, 'prepare_aero', return_value=({'box_count': 6688, 'patches': 23}, {'status': 'PASS'})) as prepare, \
                 patch.object(stage, 'solve') as solve:
                result = stage.execute(c)
            self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
            self.assertEqual(result['solver_calls_this_invocation'], 0)
            self.assertEqual(result['execution_notes'], ['既有启动失败不作为有效结果复用。'])
            prepare.assert_called_once(); solve.assert_not_called(); self.native.assert_not_called()
            self.assertTrue((Path(tmp)/'任务说明.txt').read_text(encoding='utf-8').startswith('Stage1 original'))

    def test_postprocess_missing_outputs_never_prepares_or_submits(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            with patch.object(stage, 'prepare_aero') as prepare, patch.object(stage, 'prepare_replay') as replay:
                result = stage.execute(c, postprocess_only=True)
            self.assertEqual(result['status'], 'FAIL')
            self.assertEqual(result['solver_calls_this_invocation'], 0)
            prepare.assert_not_called(); replay.assert_not_called(); self.native.assert_not_called()

    def test_geometric_disagreement_stops_before_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            with patch.object(stage, 'stage1_sources', return_value={}), \
                 patch.object(stage, 'reference_points', return_value=[]), \
                 patch.object(stage, 'prepare_aero', return_value=({'box_count': 6688, 'patches': 21}, {'status': 'PASS'})), \
                 patch.object(stage, 'solve') as solve:
                result = stage.execute(c, run=True)
            self.assertEqual(result['status'], 'FAIL')
            self.assertIn('Expected 23 patches, actual 21', result['failure_reason'])
            solve.assert_not_called(); self.native.assert_not_called()

    def test_native_export_decks_have_22_modes_two_controls_and_exit_before_pk(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            point = dict(name='Ma1p4', mach=1.4, speed=413., Cref=8.17, rho=.265)
            case = Path(tmp)/'gaf_Ma1p4/control_export'
            stage.prepare_export(c, point, case, [.001, .1, .2, 1.], (np.ones((4, 2)), np.ones((4, 2))))
            model = stage.read_bdf_no_xref(case/'control_downwash.bdf', punch=True)
            self.assertEqual(set(model.epoints), set(stage.EPOINT_IDS))
            self.assertEqual((model.dmis['D1JE'].nrows, model.dmis['D1JE'].ncols), (4, 2))
            params = stage.read_bdf_no_xref(case/'flutter_parameters.bdf', punch=True)
            self.assertEqual(params.methods[1].nd, 22)
            self.assertEqual(params.params['COUPMASS'].values, [1])
            text = (case/'main_sol145.bdf').read_text()
            self.assertIn('OUTPUT4 EPHI', text); self.assertIn('EXIT $', text)
            self.assertIn('../../sol103_E05/structure.bdf', text)
            self.assertNotIn('NSM =', text)
            self.native.assert_not_called()

    def test_caero_box_count_resolves_aefact_without_cross_reference(self):
        aero = stage.new_bulk_model()
        aero.add_aefact(10, [0., .1, .4, 1.]); aero.add_aefact(11, [0., .25, .5, .75, 1.])
        aero.add_caero1(100, 1, 1, [0., 0., 0.], 1., [0., 1., 0.], 1., lspan=10, lchord=11)
        aero.add_caero1(200, 1, 1, [0., 2., 0.], 1., [0., 3., 0.], 1., nspan=2, nchord=3)
        self.assertEqual(stage.aero_box_count(aero), 18)

    def test_replay_op4_stream_starts_with_mass_then_stiffness_and_excludes_blind(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = copy.deepcopy(self.c); c['output_dir'] = Path(tmp)
            point = dict(c['stage2_gaf_rfa']['conditions'][0], speed=413., Cref=8.17, rho=.265)
            k, sets = stage.sampling(point)
            raw = np.zeros((len(k), 16, 18), complex)
            for i, ki in enumerate(k): raw[i, :, :16] = (1+1j*ki)*np.eye(16)
            raw[sets['final_blind']] = np.nan
            data = dict(k=k, raw_Q=raw, native_mass=np.eye(16), K_E05=np.diag(np.r_[np.zeros(6), np.arange(1., 11.)]))
            case, ks = stage.prepare_replay(c, point, 'E05', data)
            basis = stage.read_matrices(case/'modal_basis_replay.op4')
            recovered = stage.read_matrices(case/'modal_gaf_replay.op4')
            self.assertEqual(list(basis), ['MHH', 'KHH'])
            self.assertEqual(next(iter(recovered)), 'Q0001')
            self.assertEqual(len(recovered), len(ks))
            text = (case/'main_sol145.bdf').read_text()
            self.assertIn('INPUTT4 /MHH,KHH,,,/2/90/-1', text)
            self.assertIn('INPUTT4 /QHH,,,,/1/101/0', text)
            self.assertFalse(set(ks) & set(point['final_blind']))
            self.assertTrue(all(np.isfinite(value).all() for value in recovered.values()))
            self.native.assert_not_called()

    def test_native_completion_rejects_fatal_and_wrong_frequency_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp); dependency = case/'main_sol145.bdf'; dependency.write_text('input')
            for ext in ('.f04', '.op2'):
                (case/('main_sol145'+ext)).write_text('native')
            (case/'native_basis.op4').write_text('matrix'); (case/'gaf_001.op4').write_text('matrix')
            (case/'main_sol145.log').write_text('ZONA51\nAnalysis complete 0')
            f06 = case/'main_sol145.f06'
            f06.write_text('CH5 GAF 1 1.4 0.1\nEND OF JOB')
            self.assertEqual(stage.native_check(case, [dependency], dict(mach=1.4), [.1])['status'], 'PASS')
            (case/'modal_gaf_replay.op4').write_text('matrix')
            f06.write_text('CH5 REPLAY 0 1.4 0.1\nEND OF JOB')
            self.assertEqual(stage.native_check(case, [dependency], dict(mach=1.4), [.1], replay=True)['status'], 'PASS')
            f06.write_text('CH5 GAF 1 1.4 0.1\nEND OF JOB')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                stage.native_check(case, [dependency], dict(mach=4.), [.1])
            f06.write_text('CH5 GAF 1 1.4 0.1\nEND OF JOB\nUSER FATAL MESSAGE')
            with self.assertRaisesRegex(ValueError, 'completion'):
                stage.native_check(case, [dependency], dict(mach=1.4), [.1])

    def test_solver_arguments_isolated_scratch_and_zero_call_reuse(self):
        old_tempdir = tempfile.tempdir
        self.addCleanup(setattr, tempfile, 'tempdir', old_tempdir)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
            c = copy.deepcopy(self.c); c['scratch_root'] = Path(tmp)/'scratch'
            case = Path(tmp)/'gaf_Ma1p4/control_export'; case.mkdir(parents=True)
            point = dict(mach=1.4)
            with patch.object(stage, 'native_check', side_effect=[ValueError('missing'), {'status': 'PASS'}]), \
                 patch.object(stage, 'run_nastran', return_value=SimpleNamespace(returncode=0, timed_out=False,
                    has_fatal=False, elapsed_seconds=1.)) as native:
                result = stage.solve(c, point, case, [.1], [], run=True)
                args = native.call_args.args[1].nastran_command_args
                self.assertEqual(native.call_args.args[1].nastran_timeout_seconds, 28800)
            expected_tmp = str(c['scratch_root']/'tmp')
            for var in ('TEMP', 'TMP', 'TMPDIR'):
                self.assertEqual(os.environ[var], expected_tmp)
            self.assertEqual(tempfile.tempdir, expected_tmp)
            self.assertEqual(result['solver_calls'], 1)
            for arg in ('memory=8gb', 'smp=8', 'sysfield=mapio=no,report=yes,timing=yes',
                        'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'batch=no'):
                self.assertIn(arg, args)
            with patch.object(stage, 'native_check', return_value={'status': 'PASS'}):
                self.assertTrue(stage.solve(c, point, case, [.1], [], run=True)['reused'])
            self.native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
