"""Offline milestone regression: no test connects SSH or invokes a real solver."""
import contextlib
import copy
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

from Nastran.ch5_rt_ase import ch5_v2_d4_pipeline as pipeline
from Nastran.ch5_rt_ase import ch5_v2_d4_surrogate as surrogate
from Nastran.ch5_rt_ase.config import load_config, V2_CONFIG


class MilestonePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(V2_CONFIG)

    def test_real_plan_frozen_split_sources_and_hardware(self):
        rows = pipeline.plan(self.config, 'd4')
        self.assertEqual(len(rows), 30)
        self.assertEqual(sum(r['split'] == 'train_anchor' for r in rows), 6)
        self.assertEqual({r['morph_id'] for r in rows if r['split'] == 'blind'}, {3, 31, 36, 60})
        self.assertEqual(sum(r['split'] != 'blind' for r in rows), 26)
        self.assertEqual(len({r['case_id'] for r in rows}), 30)
        for row in rows:
            self.assertEqual(row['x_s'], pipeline.XS)
            self.assertEqual(row['x_w_m'], 7.5395)
            self.assertEqual(row['machs'], list(pipeline.MACHS))
            self.assertTrue(Path(row['source_loads']).is_file())
        anchors = [r for r in rows if r['shape'].startswith('PM_')]
        self.assertEqual(len(anchors), 5)
        self.assertTrue(all(r['generate_five_loads'] for r in anchors))

    def test_precheck_two_geometries_and_only_modal_reuse(self):
        rows = pipeline.plan(self.config, 'd302-precheck')
        self.assertEqual([r['shape'] for r in rows], ['M00_ref_S', 'PF_S_star'])
        self.assertEqual(rows[0]['reuse_modal_dir'], str(pipeline.BASELINE))
        self.assertFalse(rows[1]['reuse_modal_dir'])
        self.assertTrue(all(r['subdivision'] == 7 for r in rows))
        self.assertEqual(2 * 3 * 28, 168)

    def test_m00_full_reuse_is_unique(self):
        rows = pipeline.plan(self.config, 'd4')
        reuse = [r for r in rows if r.get('reuse_case_dir')]
        self.assertEqual(len(reuse), 1)
        self.assertEqual(reuse[0]['morph_id'], 0)
        self.assertEqual((len(rows) - len(reuse)) * 3, 87)

    def test_baseline_packet_from_a_different_hardware_basis_is_rejected(self):
        from scipy.io import loadmat
        def wrong_packet(path, *args, **kwargs):
            packet = loadmat(path, *args, **kwargs)
            if Path(path).name == 'validated_hybrid_packet.mat': packet['frequency_Hz'] *= 1.01
            return packet
        with patch('scipy.io.loadmat', side_effect=wrong_packet):
            with self.assertRaisesRegex(ValueError, 'exact D3_02 modal basis'):
                pipeline.verify_baseline(self.config, pipeline.BASELINE)

    def test_write_guard_rejects_existing_chapters_and_traversal(self):
        for path in (pipeline.V2_OUTPUT / 'results_analysis/a.json', pipeline.BASELINE / 'a.json',
                     pipeline.CH4 / 'a.json', pipeline.D4 / '../results_analysis/a.json'):
            with self.assertRaises(ValueError): pipeline.guard(path)
        self.assertEqual(pipeline.guard(pipeline.D4 / 'x.json'), (pipeline.D4 / 'x.json').resolve())

    def test_every_remote_entry_refuses_before_client_or_manifest(self):
        for enabled, run in ((False, False), (False, True), (True, False)):
            config = dict(self.config, solver_enabled=enabled)
            with patch('Nastran.rt_common.cluster.ClusterNodeClient') as client:
                for stage in ('d4', 'd302-precheck'):
                    for kwargs in ({}, {'status': True}, {'collect': True}):
                        with self.assertRaises(ValueError): pipeline.matlab_remote(config, stage, run=run, **kwargs)
                    with self.assertRaises(ValueError): pipeline.run_stage(config, stage, run=run)
                client.assert_not_called()

    def test_per_node_license_and_shm_caps(self):
        self.assertEqual(pipeline.worker_limits(['3389', '6002'], 'gaf'), {'3389': 32, '6002': 8})
        for value in (9, 32, 0, -1):
            with self.assertRaises(ValueError): pipeline.worker_limits(['6002'], 'gaf', {'6002': value})
        self.assertEqual(pipeline.worker_limits(['6002'], 'pk', {'6002': 16}), {'6002': 16})
        with self.assertRaises(ValueError): pipeline.worker_limits(['3389'], 'gaf', {'3389': 33})
        with self.assertRaises(ValueError): pipeline.worker_limits(['3389'], 'gaf', {'6002': 8})

    def test_partition_tasks_weighted_deterministic_and_complete(self):
        tasks = list(range(87)); nodes = ['3389', '6002']; caps = {'3389': 32, '6002': 8}
        parts = pipeline.partition_tasks(tasks, nodes, caps)
        self.assertEqual([len(parts[n]) for n in nodes], [70, 17])
        self.assertEqual(parts, pipeline.partition_tasks(tasks, nodes, caps))
        self.assertEqual(parts['3389'] + parts['6002'], tasks)
        self.assertEqual(tasks, list(range(87)))
        self.assertEqual(pipeline.partition_tasks(tasks, ['6002'], {'6002': 8}), {'6002': tasks})
        self.assertEqual(pipeline.partition_tasks([], nodes, caps), dict.fromkeys(nodes, []))
        self.assertEqual(pipeline.partition_tasks([0], nodes, {'3389': 8, '6002': 8}), {'3389': [0], '6002': []})
        with self.assertRaises(ValueError): pipeline.partition_tasks(tasks, nodes, {'3389': 32, '6002': 0})

    def test_submit_and_collect_share_weighted_partition_without_remote_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            v2 = Path(temp); root = v2 / 'm4_morph_coopt'
            tasks = [dict(relative_case=f'm4_morph_coopt/case_{i:03d}/gaf_sub4_Ma0p6',
                          deck='main_sol145.bdf', required=['native_basis.op4']) for i in range(87)]
            submitted, collected = {}, {}
            def submit(node, local, prefix, shard, *args, **kwargs):
                submitted[node] = shard
                self.assertEqual(kwargs['max_workers'], 32 if node == '3389' else 8)
                return {'status': 'SUBMITTED'}
            def collect(node, local, prefix, shard, **kwargs):
                collected[node] = shard
                return [{'status': 'PASS'} for _ in shard]
            with patch.object(pipeline, 'D4', root), patch.object(pipeline, 'V2_OUTPUT', v2), \
                 patch.object(pipeline.base, 'read_json', return_value={'tasks': tasks}), patch.object(pipeline, 'write_json'), \
                 patch('Nastran.ch5_rt_ase.dual_node_runner.submit_batch', side_effect=submit), \
                 patch('Nastran.ch5_rt_ase.dual_node_runner.collect_batch', side_effect=collect):
                args = dict(run=True, nodes=['3389', '6002'], limits={'3389': 32, '6002': 8})
                pipeline.run_stage(dict(self.config, solver_enabled=True), 'd4', **args)
                result = pipeline.run_stage(dict(self.config, solver_enabled=True), 'd4', collect=True, **args)
            self.assertEqual(submitted, collected)
            self.assertEqual([len(submitted[n]) for n in ('3389', '6002')], [70, 17])
            self.assertTrue(result['all_pass']); self.assertEqual(result['counts']['PASS'], 87)

    def test_precheck_pulse_thresholds_ignore_failed_step_appendix(self):
        for m00_pass, pf_pass, expected, appendix in (({.6, 1.4, 4.}, {.6, 1.4, 4., 8.}, 'PASS', True),
                ({.6, 1.4}, {.6, 1.4, 4., 8., 12.}, 'WARNING_REVIEW_REQUIRED', True),
                ({.6, 1.4, 4., 8., 12.}, {.6, 1.4, 4.}, 'WARNING_REVIEW_REQUIRED', True),
                ({.6, 1.4, 4.}, {.6, 1.4, 4., 8.}, 'PASS', False)):
            with self.subTest(m00=m00_pass, pf=pf_pass), tempfile.TemporaryDirectory() as temp:
                rows = []
                for shape, passed in (('M00_ref_S', m00_pass), ('PF_S_star', pf_pass)):
                    for mach, command in itertools.product(pipeline.MACHS, ('pulse', 'step') if appendix else ('pulse',)):
                        rows.append(dict(candidate_id='D3_02', shape=shape, mach=mach, controller='C5a',
                            thermal_profile='T177_2024T3', zeta_s=0, command_shape=command,
                            pass_gate=command == 'pulse' and mach in passed, stable=True))
                for row in rows: row['pass'] = row.pop('pass_gate')
                root = Path(temp); (root / 'results_analysis').mkdir()
                with patch.object(pipeline, 'PRECHECK', root), patch.object(pipeline.base, 'read_json', side_effect=[
                        {'complete': True, 'rows': rows}, {'complete': True, 'rows': []}]), \
                     patch.object(pipeline, 'write_json') as writer, patch.object(pipeline, 'description'):
                    result = pipeline.d302_report(self.config)
                self.assertEqual(result['status'], expected)
                self.assertEqual(result['m00_pulse_feasible'], len(m00_pass))
                self.assertEqual(result['pf_pulse_feasible'], len(pf_pass))
                self.assertEqual(result['dual_intersection_pulse_feasible'], len(m00_pass & pf_pass))
                self.assertEqual(result['appendix_C5a_feasible'], 0)
                self.assertEqual(writer.call_args.args[1]['status'], expected)

    def test_precheck_pulse_feasibility_requires_stability_and_ten_rows(self):
        rows = [dict(candidate_id='D3_02', shape=shape, mach=mach, controller='C5a',
            thermal_profile='T177_2024T3', zeta_s=0, command_shape='pulse', stable=shape != 'PF_S_star' or mach not in (8., 12.))
            for shape, mach in itertools.product(('M00_ref_S', 'PF_S_star'), pipeline.MACHS)]
        for row in rows: row['pass'] = True
        incomplete = [dict(row, stable=True) for row in rows[:-1]]
        for selection, expected_pf in ((rows, 3), (incomplete, 4)):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp); (root / 'results_analysis').mkdir()
                with patch.object(pipeline, 'PRECHECK', root), patch.object(pipeline.base, 'read_json', side_effect=[
                        {'complete': True, 'rows': selection}, {'complete': True, 'rows': []}]), \
                     patch.object(pipeline, 'write_json'), patch.object(pipeline, 'description'):
                    result = pipeline.d302_report(self.config)
                self.assertEqual(result['status'], 'WARNING_REVIEW_REQUIRED')
                self.assertEqual(result['pf_pulse_feasible'], expected_pf)

    def test_mass_scaled_five_sid_force_template(self):
        from Nastran.pynastran_adapter import new_bulk_model
        model = new_bulk_model()
        for sid in range(101, 106): model.add_force(sid, 1, 10., [0., 0., 1.])
        scaled = pipeline.scaled_loads(model, 400., 200.)
        self.assertTrue(all(c.mag == 20 for cards in scaled.loads.values() for c in cards))
        del model.loads[105]
        with self.assertRaises(ValueError): pipeline.scaled_loads(model, 400., 200.)

    def test_pm_five_mach_force_symmetry_uses_each_own_trim(self):
        from Nastran.pynastran_adapter import new_bulk_model
        model = new_bulk_model()
        model.add_grid(1, [1., -2., 0.]); model.add_grid(2, [1., 2., 0.])
        refs = [dict(mach=m, trim_alpha_deg=i, trim_deg=[i, 0., 0.], CL_alpha=1., CL_de=.1, sref_m2=80.) for i, m in enumerate(pipeline.MACHS)]
        with patch('Nastran.ch4_aero_static.build_maneuver_nodal_forces', return_value={1: np.array([2., 3., 20.])}) as forces:
            loads, audits = pipeline.five_mach_loads(model, {}, refs, {'total_mass_kg': 35000}, self.config)
        self.assertEqual(set(loads.loads), set(range(101, 106)))
        self.assertEqual([c.kwargs['mach'] for c in forces.call_args_list], list(pipeline.MACHS))
        self.assertEqual([c.kwargs['de_trim_rad'] for c in forces.call_args_list], list(np.deg2rad(range(5))))
        for audit in audits:
            self.assertLess(audit['Fy_over_Fz'], 1e-10)
            self.assertLess(audit['Mx_over_Fz_m'], 1e-10)
        self.assertEqual(loads.params['INREL'].values, [-2])
        for cards in loads.loads.values():
            left, right = [c.mag * c.xyz for c in cards]
            np.testing.assert_allclose(left * [1., -1., 1.], right)

    def test_remote_case_partition_and_linux_workspace_expression(self):
        parts = [list(range(i + 1, 151, 12)) for i in range(12)]
        self.assertEqual(sorted(itertools.chain.from_iterable(parts)), list(range(1, 151)))
        expression = pipeline.matlab_expression('d4', parts[0])
        self.assertIn('SingleThread=true', expression)
        self.assertIn('CaseIndices=[1 13 25', expression)
        self.assertNotIn('D:', expression)
        self.assertEqual(pipeline.WORKSPACE, '/home/panx/Documents/Nastran/workspace/AeroCtrlStruc_ch5_v2')

    def test_authorized_remote_matlab_is_mocked_and_sync_skips_identical_files(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.stat_size.return_value = 12
        client.remote_path.side_effect = lambda relative: pipeline.WORKSPACE + '/' + relative
        client.command.side_effect = lambda text, **_: 'a' * 64 + ' file' if text.startswith('sha256sum') else ''
        config = dict(self.config, solver_enabled=True)
        inventory = [dict(local=str(V2_CONFIG), relative='project_config_ch5_rt_ase_v2.json', bytes=12, sha256='a' * 64)]
        with patch('Nastran.rt_common.cluster.ClusterNodeClient', return_value=client) as factory, \
             patch.object(pipeline, 'sync_inventory', return_value=inventory), patch.object(pipeline, 'write_json'):
            result = pipeline.matlab_remote(config, 'd4', run=True)
        self.assertEqual(factory.call_args.kwargs['remote_root'], pipeline.WORKSPACE)
        client.upload.assert_not_called()
        self.assertEqual(sorted(itertools.chain.from_iterable(r['case_indices'] for r in result['workers'])), list(range(1, 151)))
        launches = [call.args[0] for call in client.command.call_args_list if 'nohup' in call.args[0]]
        self.assertEqual(len(launches), 12)
        self.assertEqual(sum('MATLAB_PREFDIR=' in cmd and 'SingleThread=true' in cmd for cmd in launches), 12)
        self.assertTrue(all('eval.json' not in cmd for cmd in launches))

    def test_relaxed_fit_thresholds_are_rejected(self):
        for key, value in (('rms_tolerance', .011), ('point_tolerance', .051), ('pk_minimum_mac', .98)):
            config = copy.deepcopy(self.config); config['rfa'][key] = value
            with self.assertRaises(ValueError): pipeline.validate_fit_contract(config)

    def test_sync_inventory_light_matrices_and_reject_op2(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); stage = root / 'output/MA37B_RT_Ch5_ASE_v2/m4_morph_coopt'
            (root / 'matlab').mkdir(); (root / 'matlab/test.m').write_text('% test')
            folder = stage / 'results_analysis'; folder.mkdir(parents=True)
            config = dict(self.config, _config_path=str(root / 'config.json'), m2_output_dir=str(root / 'm2'))
            files = [root / 'config.json', root / 'm2/results_analysis/eval.json']
            for name in ('packet.mat', 'modal.mat', 'stress.mat', 'static.json'): files.append(folder / name)
            for p in files: p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b'fixture')
            row = dict(zip(('packet_path', 'modal_path', 'stress_path', 'static_path'), map(str, files[-4:])))
            manifest = dict(status='READY_MATLAB', cases=[row] * 150)
            (folder / 'evaluator_input.json').write_text(json.dumps(manifest))
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline, 'D4', stage), patch.object(pipeline, 'TRUTHS', ()):
                inventory = pipeline.sync_inventory(config, 'd4')
                self.assertTrue(all(not i['relative'].endswith('.op2') for i in inventory))
                self.assertTrue(all(len(i['sha256']) == 64 for i in inventory))
                op2 = folder / 'bad.op2'; op2.write_bytes(b'forbidden'); row['packet_path'] = str(op2)
                (folder / 'evaluator_input.json').write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): pipeline.sync_inventory(config, 'd4')

    def test_cli_check_is_read_only_and_config_stays_off(self):
        before = V2_CONFIG.read_bytes()
        with patch.object(pipeline, 'write_json') as writer, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main(['check']), 0)
            writer.assert_not_called()
        self.assertEqual(before, V2_CONFIG.read_bytes())
        self.assertFalse(json.loads(before)['solver_enabled'])

    def test_wide_domain_allows_five_s_seven_a_but_rejects_mixed(self):
        self.assertTrue(pipeline.pure_parity_ok(dict(S=5, A=7, MIXED=0)))
        self.assertFalse(pipeline.pure_parity_ok(dict(S=5, A=6, MIXED=1)))
        with tempfile.TemporaryDirectory() as temp:
            case = Path(temp)
            config = dict(self.config)
            truth = dict(total_mass_kg=34000., cg_total_basic_m=[16., 0., .3], I_total_frd_kg_m2=np.eye(3).tolist())
            summary = dict(selected_counts=dict(S=5, A=7, MIXED=0), readiness='PASS')
            with patch('Nastran.ch5_rt_ase.modal_basis.run', return_value=summary), \
                 patch('scipy.io.loadmat', return_value={'frequency_Hz': np.arange(12)}), \
                 patch('scipy.io.savemat'), patch.object(pipeline, 'write_json'):
                self.assertEqual(pipeline.recover_modal_stage(config, 'd4', case, truth), summary)
                summary['selected_counts'] = dict(S=5, A=6, MIXED=1)
                with self.assertRaisesRegex(ValueError, '0 MIXED'):
                    pipeline.recover_modal_stage(config, 'd4', case, truth)

    def test_retrain_flag_is_explicit_and_surrogate_only(self):
        with patch.object(surrogate, 'run_surrogate', return_value={}) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main(['d4-surrogate']), 0)
            self.assertFalse(run.call_args.kwargs['allow_retrain'])
            self.assertEqual(pipeline.main(['d4-surrogate', '--retrain-after-protocol-update']), 0)
            self.assertTrue(run.call_args.kwargs['allow_retrain'])
            self.assertEqual(pipeline.main(['check', '--retrain-after-protocol-update']), 2)

    def test_prepare_m00_reuse_does_not_prepare_or_modify_native(self):
        row = next(r for r in pipeline.plan(self.config, 'd4') if r.get('reuse_case_dir'))
        with patch.object(pipeline, 'plan', return_value=[row]), patch.object(pipeline, 'verify_baseline'), \
             patch.object(pipeline, 'write_json'), patch.object(pipeline, 'description'), \
             patch.object(pipeline, 'prepare_structure') as structural, patch.object(pipeline, 'prepare_mesh') as aero:
            manifest = pipeline.prepare(self.config, 'd4')
        self.assertEqual(manifest['tasks'], [])
        structural.assert_not_called(); aero.assert_not_called()

    def test_d4_low_mach_prepare_uses_single_decks_not_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); case = root / 'D3_02_fixture'; case.mkdir()
            row = dict(case_id=case.name, case_dir=str(case), shape='fixture', subdivision=4, hardware={})
            with patch.object(pipeline, 'D4', root), patch.object(pipeline, 'V2_OUTPUT', root.parent), \
                 patch.object(pipeline, 'plan', return_value=[row]), patch.object(pipeline, 'prepare_structure', return_value=case), \
                 patch.object(pipeline, 'prepare_mesh'), patch.object(pipeline, 'description'), \
                 patch.object(pipeline.base, 'native_complete', return_value=True), \
                 patch.object(pipeline.base, 'recovery_cached', return_value=True), \
                 patch.object(pipeline.base, 'gaf_complete', return_value=False), \
                 patch('Nastran.ch5_rt_ase.d3_hardware.prepare_gaf') as gaf, \
                 patch('Nastran.ch5_rt_ase.sharded_gaf.prepare_shards') as shards:
                manifest = pipeline.prepare(self.config, 'd4')
            shards.assert_not_called(); self.assertEqual(gaf.call_count, 3)
            self.assertEqual(len(manifest['tasks']), 3)
            self.assertTrue(all(len(t['required']) == 29 for t in manifest['tasks']))

    def test_completed_pk_is_not_prepared_again(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); case = root / 'D3_02_fixture'; (case / 'results_analysis').mkdir(parents=True)
            (case / 'results_analysis/native_static_checks.json').write_text('{"status":"PASS"}')
            for mach in pipeline.MACHS[3:]:
                directory = case / ('piston_Ma' + pipeline.base.mach_tag(mach)); directory.mkdir()
                (directory / 'physical_gaf.npz').write_bytes(b'cached')
            row = dict(case_id=case.name, case_dir=str(case), shape='fixture', subdivision=4, hardware={}, machs=list(pipeline.MACHS))
            ra = root / 'results_analysis'; ra.mkdir()
            (ra / 'manifest.json').write_text(json.dumps(dict(cases=[row], tasks=[])))
            with patch.object(pipeline, 'D4', root), patch.object(pipeline, 'V2_OUTPUT', root.parent), \
                 patch.object(pipeline, 'local_reference'), patch.object(pipeline.base, 'native_complete', return_value=True), \
                 patch.object(pipeline.base, 'recovery_cached', return_value=True), \
                 patch.object(pipeline.base, 'stress_recovery_cached', return_value=True), \
                 patch.object(pipeline.base, 'gaf_complete', return_value=True), \
                 patch.object(pipeline.base, 'pk_complete', return_value=True), \
                 patch.object(pipeline.base, 'invalidate_geometry_fit'), \
                 patch('Nastran.ch5_rt_ase.postprocess.native_samples'), \
                 patch('Nastran.ch5_rt_ase.postprocess.validate_physical_gaf', return_value={'status': 'PASS'}), \
                 patch('Nastran.ch5_rt_ase.postprocess.prepare_pk_replay') as replay, \
                 patch('Nastran.ch5_rt_ase.m2_fit.fit_case', return_value={'status': 'HOLDOUT_PASS_PENDING_FINAL_BLIND'}), \
                 patch('Nastran.ch5_rt_ase.m2_fit.finalize_case', return_value={'status': 'PASS'}), \
                 patch('Nastran.ch5_rt_ase.native_checks.validate_replay', return_value={'status': 'PASS'}), \
                 patch('Nastran.ch5_rt_ase.native_checks.rfa_native_pk', return_value={'status': 'PASS'}), \
                 patch('Nastran.ch5_rt_ase.native_checks.piston_pk_check', return_value={'status': 'PASS'}):
                result = pipeline.postprocess(self.config, 'd4')
            replay.assert_not_called(); self.assertEqual(result['accepted'], 5)
            self.assertEqual(json.loads((ra / 'manifest.json').read_text())['tasks'], [])

    def test_precheck_coarse_fidelity_is_not_the_official_gate(self):
        row = dict(shape='M00_ref_S', case_dir=str(pipeline.PRECHECK / 'fixture'))
        with patch.object(pipeline.base, 'read_json', return_value={'status': 'PASS'}), \
             patch.object(pipeline.np, 'load', return_value={}), \
             patch.object(pipeline.base, 'mesh_errors', return_value={'status': 'FAIL'}), patch.object(pipeline, 'write_json'):
            result = pipeline.precheck_mesh(self.config, [row])
        self.assertEqual(result['status'], 'PASS')
        self.assertTrue(all(r['status'] == 'FAIL' for r in result['screening_fidelity_audit']['cases']))


class SurrogateTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array(list(itertools.product([0., 1.], repeat=3)) + [[.2, .4, .3], [.7, .6, .8]])
        self.y = np.c_[1. + self.x[:, 0] + .5 * self.x[:, 1], 2. - self.x[:, 2]]
        self.choices = (dict(kernel='cubic', epsilon=1., smoothing=1e-7), dict(kernel='gaussian', epsilon=1., smoothing=1e-4))

    def test_training_only_loocv_recovers_affine_map(self):
        model = surrogate.fit_locked(self.x, self.y, self.choices)
        np.testing.assert_allclose(surrogate.predict(model, [[.5, .5, .5]]), [[1.75, 1.5]], atol=1e-8)
        self.assertLess(model['loocv_normalized_mse'], 1e-12)

    def test_zero_extrapolation_even_when_objective_improves_outside(self):
        model = surrogate.fit_locked(self.x, self.y, self.choices)
        for point in ([1.01, .5, .5], [-.01, .5, .5]):
            with self.assertRaises(ValueError): surrogate.predict(model, [point])
        grid = surrogate.hull_grid(self.x, size=5)
        self.assertEqual(len(grid), 125)
        self.assertTrue(np.all(grid >= 0) and np.all(grid <= 1))

    def test_3d_hull_excludes_box_corners_not_in_training_hull(self):
        tetrahedron = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        grid = surrogate.hull_grid(tetrahedron, size=5)
        self.assertTrue(np.all(grid.sum(axis=1) <= 1 + 1e-12))
        self.assertLess(len(grid), 125)

    def test_official_grid_is_41_cubed_inside_box_training_hull(self):
        self.assertEqual(len(surrogate.hull_grid(self.x)), 41 ** 3)

    def test_missing_unstable_objectives_are_not_imputed(self):
        y = self.y.copy(); y[:2, 1] = np.nan
        model = surrogate.fit_locked(self.x, y, self.choices)
        self.assertEqual(model['finite_training_counts'].tolist(), [10, 8])
        np.testing.assert_allclose(surrogate.predict(model, [[.5, .5, .5]]), [[1.75, 1.5]], atol=1e-8)

    def test_blind_labels_cannot_change_locked_model(self):
        model = surrogate.fit_locked(self.x, self.y, self.choices)
        old_choice = copy.deepcopy(model['choice'])
        # Blind validation operates after selection and never calls fit_locked.
        expanded = dict(model, y=np.tile(model['y'][:, :1], (1, len(surrogate.PROFILES) * len(surrogate.METRICS))),
                        mean=np.tile(model['mean'][:1], len(surrogate.PROFILES) * len(surrogate.METRICS)),
                        scale=np.tile(model['scale'][:1], len(surrogate.PROFILES) * len(surrogate.METRICS)))
        with patch.object(surrogate, 'fit_locked', side_effect=AssertionError('blind refit')):
            a, _ = surrogate.validate_blind(expanded, np.array([[.5, .5, .5]]), np.ones((1, len(surrogate.PROFILES) * 13)))
            b, _ = surrogate.validate_blind(expanded, np.array([[.5, .5, .5]]), np.full((1, len(surrogate.PROFILES) * 13), 999.))
        self.assertEqual(model['choice'], old_choice)
        self.assertEqual(a['finite_comparisons'], b['finite_comparisons'])

    def test_pareto_and_knee_respect_physical_feasibility(self):
        points = self.x[:4]
        objectives = np.array([[10., 1., 1.], [2., 2., 2.], [3., 3., 3.], [1., 4., 4.]])
        selected = surrogate.select_candidate(points, objectives, [-.1, .2, .1, .3])
        self.assertNotEqual(selected['index'], 0)
        self.assertGreaterEqual(selected['margin_min_p1'], 0)
        fallback = surrogate.select_candidate(points, objectives, [-1., -.2, -.3, -.4])
        self.assertEqual(fallback['index'], 1)
        self.assertEqual(fallback['status'], 'LEAST_VIOLATION_D5_REQUIRED')

    def test_fast_pareto_equals_brute_force(self):
        values = np.random.default_rng(12).random((100, 3))
        brute = [i for i, value in enumerate(values) if not np.any(np.all(values <= value, axis=1) & np.any(values < value, axis=1))]
        self.assertEqual(set(surrogate.pareto_indices(values)), set(brute))

    def test_three_non_degradation_pools_precede_pareto_selection(self):
        baseline = [1., 1., 1.]
        metrics = np.array([[1.2, .8, 1.1], [1.1, .9, .9], [.9, .7, .8], [2., .1, .1]])
        strict = surrogate.select_candidate(self.x[:4], metrics, [.1, .1, .1, -.1], baseline)
        self.assertEqual(strict['index'], 1)
        self.assertEqual(strict['non_degradation_tier'], 'STRICT_3OBJ_VS_M00')
        self.assertEqual(strict['pareto_indices'], [1])
        metrics[1, 1] = 2.
        core = surrogate.select_candidate(self.x[:4], metrics, [.1, .1, .1, -.1], baseline)
        self.assertEqual(core['index'], 1)
        self.assertEqual(core['non_degradation_tier'], 'CORE_KA_JSD_VS_M00')
        metrics[1, 0] = .8
        fallback = surrogate.select_candidate(self.x[:4], metrics, [.1, .1, .1, -.1], baseline)
        self.assertEqual(fallback['non_degradation_tier'], 'FEASIBLE_UNCONSTRAINED_VS_M00')
        missing = surrogate.select_candidate(self.x[:4], metrics, [.1, .1, .1, -.1], [np.nan, 1., 1.])
        self.assertEqual(missing, surrogate.select_candidate(self.x[:4], metrics, [.1, .1, .1, -.1]))
        tolerance = surrogate.select_candidate(self.x[:1], [[1.-5e-13, 1.+5e-13, 1.+5e-13]], [0.], baseline)
        self.assertEqual(tolerance['non_degradation_tier'], 'STRICT_3OBJ_VS_M00')

    def test_duplicate_and_missing_controller_records_rejected(self):
        with self.assertRaises(ValueError): surrogate.assemble_matrix([], [{'shape': 'fixture'}])

    def test_no_stationary_objective_keeps_highest_margin_without_fabrication(self):
        result = surrogate.select_candidate(self.x[:2], np.full((2, 3), np.nan), [-.2, -.1])
        self.assertEqual(result['index'], 1)
        self.assertTrue(np.isnan(result['J_C']))
        self.assertIn('UNDEFINED_OBJECTIVES', result['status'])

    def test_surrogate_end_to_end_blind_once_and_publication_artifacts(self):
        rng = np.random.default_rng(51)
        x = np.vstack([[0., 0., 0.], list(itertools.product([-1., 1.], repeat=3)), rng.uniform(-.8, .8, (21, 3))])
        geometries = [dict(shape='M00_ref' if i == 0 else f'T{i:02d}', morph_id=i, split='train' if i < 20 else 'train_anchor', x_m=x[i].tolist()) for i in range(26)]
        geometries += [dict(shape=name, morph_id=i, split='blind', x_m=x[26 + k].tolist()) for k, (i, name) in enumerate(zip((3, 31, 36, 60), ('M03', 'M31', 'M36', 'M60')))]
        rows = []
        for geometry in geometries:
            for mach, controller, layer, damping in surrogate.PROFILES:
                coords = np.asarray(geometry['x_m'])
                row = dict(geometry, mach=mach, controller=controller, thermal_profile=layer, zeta_s=damping, command_shape='pulse')
                for j, name in enumerate(surrogate.METRICS): row[name] = float(1 + j * .1 + .02 * coords.sum())
                row['margin_min_p1'] = -.2 if controller == 'C3' else .2 + .01 * coords.sum()
                rows.append(row)
        original_fit, original_grid = surrogate.fit_locked, surrogate.hull_grid
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'm4'; ra = root / 'results_analysis'; ra.mkdir(parents=True)
            (ra / 'eval.json').write_text(json.dumps(dict(complete=True, stage='d4', rows=rows)))
            with patch.object(pipeline, 'D4', root), patch.object(surrogate, 'D4', root), \
                 patch.object(surrogate, 'plan', return_value=geometries), \
                 patch.object(surrogate, 'fit_locked', side_effect=lambda a, b: original_fit(a, b, choices=self.choices)) as fitting, \
                 patch.object(surrogate, 'hull_grid', side_effect=lambda a: original_grid(a, size=5)), \
                 patch.object(surrogate, 'select_candidate', wraps=surrogate.select_candidate) as selecting, \
                 patch.object(surrogate, 'render_report', return_value={}) as rendering:
                result = surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}})
                self.assertEqual(result['hull_grid_count'], 125)
                self.assertEqual(fitting.call_count, 1)
                self.assertEqual(selecting.call_count, 6)
                for call in selecting.call_args_list:
                    np.testing.assert_allclose(call.kwargs['baseline'], [1., 1.2, 1.1], atol=1e-14)
                self.assertEqual(len(json.loads((ra / 'd5_backsub_plan.json').read_text())['candidates']), 7)
                result_json = json.loads((ra / 'D4_usable_domain_and_coopt.json').read_text())
                backsub = json.loads((ra / 'd5_backsub_plan.json').read_text())['candidates']
                self.assertEqual(backsub[0]['non_degradation_tier'], result_json['fixed']['non_degradation_tier'])
                for candidate, chosen in zip(backsub[1:6], result_json['per_mach']):
                    self.assertEqual(candidate['non_degradation_tier'], chosen['non_degradation_tier'])
                surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}})
                self.assertEqual(fitting.call_count, 1)
                # Protocol reevaluation changes training truth; blind truth is still excluded from LOOCV.
                next(r for r in rows if r['split'] == 'train' and r['mach'] == 12)['J_C'] += .01
                (ra / 'eval.json').write_text(json.dumps(dict(complete=True, stage='d4', rows=rows)))
                locked = (ra / 'D4_surrogate_model.npz').read_bytes()
                validated = (ra / 'D4_surrogate_validation.json').read_bytes()
                with self.assertRaisesRegex(ValueError, 'Training/model changed'):
                    surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}})
                self.assertEqual((ra / 'D4_surrogate_model.npz').read_bytes(), locked)
                self.assertEqual((ra / 'D4_surrogate_validation.json').read_bytes(), validated)
                with patch.object(surrogate, 'validate_blind', wraps=surrogate.validate_blind) as blind_validation:
                    surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}}, allow_retrain=True)
                    self.assertEqual(fitting.call_count, 2)
                    self.assertEqual(blind_validation.call_count, 1)
                    surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}}, allow_retrain=True)
                    self.assertEqual(fitting.call_count, 2)
                    self.assertEqual(blind_validation.call_count, 1)
                # Real rendering uses the small synthetic grid and remains in this temporary root.
                rendering.side_effect = None
            with patch.object(pipeline, 'D4', root), patch.object(surrogate, 'D4', root):
                surrogate.render_report({})
                self.assertTrue((ra / 'D4_blind_accuracy.pdf').is_file())
                self.assertTrue((ra / 'D302_and_D4_Milestone1_report.md').is_file())
            rows[-1]['J_C'] = 999.
            (ra / 'eval.json').write_text(json.dumps(dict(complete=True, stage='d4', rows=rows)))
            with patch.object(pipeline, 'D4', root), patch.object(surrogate, 'D4', root), patch.object(surrogate, 'plan', return_value=geometries):
                with self.assertRaisesRegex(ValueError, 'Blind labels changed'): surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}})
                with self.assertRaisesRegex(ValueError, 'Blind labels changed'):
                    surrogate.run_surrogate({'objective': {'w_k': [.2] * 5}}, allow_retrain=True)


if __name__ == '__main__':
    unittest.main()
