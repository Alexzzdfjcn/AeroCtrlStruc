"""D5/D6 offline contract and integration tests; every write is inside tempdir.

Only synthetic native records are used. subprocess.run is blocked by default;
all external/SSH seams are mocked, including the Windows MATLAB orchestration.
"""
from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import numpy as np

from Nastran.ch5_rt_ase import ch5_v2_d5_pipeline as p
from Nastran.ch5_rt_ase import ch5_v2_d6_report as report


def put(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(p.clean(value)), encoding='utf-8'); return path


def payload(critical=8.):
    rows = [dict(id='PF_D_star', x_m=[-10., 2., 1000.])]
    rows += [dict(id='PM_D_star_Ma' + p.base.mach_tag(m), x_m=[-float(k), 1., 500.], mach=m) for k, m in enumerate(p.MACHS)]
    rows += [dict(id='BND_01', x_m=[-5., 3., 1200.], critical_mach=critical)]
    return dict(candidates=rows)


def hardware(candidate):
    structure, xs, station = p.HARDWARE[candidate]
    bare = 31665.307232326591 - (1081.03 if candidate == 'D3_02' else 0.)
    return dict(x_s=list(xs), x_w_m=station, bare_mass_kg=bare, total_mass_kg=bare + 4000.,
        cg_bare_basic_m=[16., 0., .2], cg_total_basic_m=[15., 0., .2], I_bare_basic_kg_m2=np.eye(3).tolist(),
        I_total_frd_kg_m2=(2 * np.eye(3)).tolist(), structure=structure, uses_nsm_19103=False)


class D5Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.v2 = self.root / 'output/MA37B_RT_Ch5_ASE_v2'
        for target in (patch.object(p, 'D5', self.v2 / 'm5_native_backsub'),
                       patch.object(p, 'V2_OUTPUT', self.v2), patch.object(report, 'D6', self.v2 / 'm6_synthesis')):
            target.start(); self.addCleanup(target.stop)
        env = patch.dict(os.environ, {'MPLCONFIGDIR': str(self.root / 'mpl'), 'XDG_CACHE_HOME': str(self.root / 'cache')})
        env.start(); self.addCleanup(env.stop)
        block = patch.object(p.subprocess, 'run', side_effect=AssertionError('external process in offline test'))
        self.process = block.start(); self.addCleanup(block.stop)
        self.config = dict(schema='ch5_rt_ase_v2', solver_enabled=False,
            conditions=[dict(mach=m, E_GPa=70. if m < 4 else 59.5, E_nominal_GPa=70. if m < 4 else 59.5,
                             E_robustness_GPa=70. if m < 4 else (56. if m == 4 else 35.), q_nom_Pa=1000.) for m in p.MACHS],
            objective=dict(w_k=[.2] * 5), controllers=dict(budget=64), command=dict(CommandShape='pulse'),
            flight_quality_overrides=dict(ma12=dict(roll_t90_max_s=5., roll_beta_peak_max_deg=1.5)),
            hardware=dict(mass_struct_max_kg=31665.307232326591),
            remote=dict(memory_per_job='12gb', timeout_seconds=10800),
            rfa=dict(rms_tolerance=.01, point_tolerance=.05, pk_minimum_mac=.99,
                     pk_growth_relative_tolerance=.05, pk_frequency_relative_tolerance=.01))
        self.config['handoff'] = str(put(self.root / 'handoff.json', dict(
            adopted_shared_hardware=dict(x_g_star_mm=dict(Lhead=0., Hbody=0., Wbody=0.)),
            strategies=dict(M00_ref_on_S=dict(per_mach=[dict(Mach=m, weights=[1.] * 8) for m in p.MACHS])))))
        self.config['m2_output_dir'] = str(self.v2 / 'm2_fixture')
        put(Path(self.config['m2_output_dir']) / 'results_analysis/eval.json', dict(complete=True,
            normalization=dict(w_ref_m=[.01] * 5, M_ref_Nm=[100.] * 5)))
        put(self.v2 / 'm4_morph_coopt/results_analysis/d5_backsub_plan.json', payload())

    def create_hardware(self):
        for row in p.plan(self.config):
            put(Path(row['case_dir']) / 'hardware_mass_properties.json', hardware(row['candidate_id']))

    def test_matrix_is_thirteen_structures_twenty_one_conditions_and_seven_shared_geometries(self):
        rows = p.plan(self.config)
        self.assertEqual(len(rows), 13); self.assertEqual(sum(len(r['machs']) for r in rows), 21)
        self.assertEqual(len({r['geometry_dir'] for r in rows}), 7)
        self.assertEqual(sum(r['candidate_id'] == 'D3_12' for r in rows), 6)
        self.assertEqual(sum(r['shape'] == 'BND_01' for r in rows), 1)
        for r in rows:
            self.assertEqual(r['subdivision'], 7)
            self.assertIn(p.D5.resolve(), Path(r['case_dir']).resolve().parents)
            self.assertEqual(r['x_s'], list(p.HARDWARE[r['candidate_id']][1]))
        self.assertEqual(p.check(self.config)['fluent_node_cases'], {'3389': 48, '6002': 12})
        self.assertFalse(p.check(self.config)['solver_enabled'])

    def test_plan_rejects_corrupt_candidates_before_writing(self):
        for modify in (lambda x: x['candidates'].pop(),
                       lambda x: x['candidates'][1].update(mach=12.),
                       lambda x: x['candidates'][0].update(x_m=[np.nan, 0., 0.]),
                       lambda x: x['candidates'][-1].update(critical_mach=9.)):
            data = payload(); modify(data)
            with self.assertRaises(ValueError): p.plan(self.config, data)
        self.assertFalse(p.D5.exists())

    def test_guards_reject_ch4_other_milestones_traversal_and_remote_ch4(self):
        for path in (self.v2 / 'm4_morph_coopt/x', p.D5 / '../m4_morph_coopt/x',
                     self.root / 'output/MA37B_RT_Ch4_Static_Aeroelastic_v2/x'):
            with self.assertRaises(ValueError): p.write_json(path, {})
        for remote in ('/home/panx/Documents/MA37B_RT_Ch4_v2_Backsub_Fluent_60cases', p.REMOTE_FLUENT + '/../old', '/'):
            with self.assertRaises(ValueError): p.remote_root(remote)
        with self.assertRaises(ValueError): report.write_text(p.D5 / 'bad.md', 'bad')
        self.assertFalse(p.D5.exists())
        with patch.object(p, 'D5', self.v2 / 'm4_morph_coopt'):
            with self.assertRaisesRegex(ValueError, 'redirected'): p.guard(p.D5 / 'bad')

    def test_all_external_actions_fail_closed_before_process_or_backend(self):
        with patch.object(p, 'fluent_backend') as backend:
            for enabled, run in ((False, False), (False, True), (True, False)):
                cfg = dict(self.config, solver_enabled=enabled)
                for action in ('fluent-stage-a', 'fluent-package', 'fluent-preflight', 'fluent-deploy', 'fluent-status', 'fluent-collect'):
                    with self.assertRaises(ValueError): p.fluent_action(cfg, action, run=run)
                for collect in (False, True):
                    with self.assertRaises(ValueError): p.nastran_run(cfg, run=run, collect=collect)
                with self.assertRaises(ValueError): p.matlab_local(cfg, run=run)
                with self.assertRaises(ValueError): p.run_matlab(cfg, 'bad', p.D5 / 'log', run=run)
            backend.assert_not_called()
        self.process.assert_not_called(); self.assertFalse(p.D5.exists())

    def test_blas_scope_is_single_thread_and_restores_state(self):
        before = {k: os.environ.get(k) for k in p.THREAD_VARS}
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with p.native_scope():
                self.assertTrue(all(os.environ[k] == '1' for k in p.THREAD_VARS))
                self.assertEqual(p.cfg_module.output_path(p.D5 / 'a'), (p.D5 / 'a').resolve())
                with self.assertRaises(ValueError): p.cfg_module.output_path(self.v2 / 'm4_morph_coopt/a')
                raise RuntimeError('fixture')
        self.assertEqual(before, {k: os.environ.get(k) for k in p.THREAD_VARS})

    def test_private_function_namespace_does_not_mutate_existing_module(self):
        module = types.ModuleType('fixture_d5_clone')
        exec('ROOT="old"\ndef value(): return ROOT\n', module.__dict__)
        private = p.bound_module(module, {'ROOT': 'new'})
        self.assertEqual(private.value(), 'new'); self.assertEqual(module.value(), 'old')

    def test_matlab_adapter_has_d5_contract_and_keeps_original_bytes(self):
        path = p.ROOT / 'matlab/ch5_rt_ase/run_ch5_rt_v2_d4_eval.m'; before = path.read_bytes()
        source = p.matlab_adapter()
        self.assertEqual(before, path.read_bytes())
        for token in ('run_ch5_rt_v2_d5_eval', 'root=string(config.d5_root)', 'expected=20', 'expected=11',
                      '["C1","C3","C4","C4p","C5a"]', 'native=data.cases; source="native_fluent"; name=string(item.shape)',
                      'rigid = label=="C1"', '[70 70 56 35 35]', 'reference.ma12_fq_opts', 'ch5_rt_case_evaluate', 'Full=true'):
            self.assertIn(token, source)
        self.assertNotIn("root=fullfile(repo,'output/MA37B_RT_Ch5_ASE_v2/m4_morph_coopt')", source)
        with self.assertRaisesRegex(ValueError, 'seam changed'): p.matlab_adapter('broken')
        current = p.runtime_config(self.config)
        self.assertEqual([c['E_robustness_GPa'] for c in current['conditions']], [70, 70, 56, 35, 35])
        self.assertEqual(current['flight_quality_overrides'], self.config['flight_quality_overrides'])
        self.assertEqual(self.config['conditions'][0]['E_GPa'], 70.)

    def test_nastran_prepare_runs_sculptor_once_per_shape_for_both_hardware(self):
        cfg = dict(self.config, solver_enabled=True)
        def prepare(c, row, geometry, **kwargs):
            row['hardware'] = hardware(row['candidate_id']); return row
        with patch('Nastran.ch4_structure.generate_continuous_morph_geometry_and_structure', return_value={}) as geometry, \
             patch.object(p, 'prepare_structure', side_effect=prepare), patch.object(p.base, 'native_complete', return_value=False):
            result = p.nastran_prepare(cfg, run=True)
        self.assertEqual(geometry.call_count, 7); self.assertEqual(len(result['tasks']), 26)
        self.assertEqual({call.args[0] for call in geometry.call_args_list}, {r['id'] for r in payload()['candidates']})
        self.assertTrue(all(call.kwargs['allow_run'] for call in geometry.call_args_list))
        for task in result['tasks']: self.assertIn('m5_native_backsub/nastran_sub7/', task['relative_case'])
        self.assertTrue((p.D5 / '任务说明.txt').is_file())
        self.process.assert_not_called()

    def test_shard_relative_prefix_is_rebased_under_current_case(self):
        def prepare(c, row, geometry, **kwargs): row['hardware'] = hardware(row['candidate_id'])
        def shards(cfg, name, mach, level):
            return [dict(relative_case=f'm2_pilot_and_inheritance/{name}/gaf_sub7_Ma{p.base.mach_tag(mach)}_shards/k01')]
        with patch('Nastran.ch4_structure.generate_continuous_morph_geometry_and_structure', return_value={}), \
             patch.object(p, 'prepare_structure', side_effect=prepare), patch.object(p, 'recover_modal'), \
             patch.object(p.base, 'native_complete', return_value=True), patch.object(p, 'accepted', return_value=False), \
             patch.object(p.base, 'gaf_complete', return_value=False), \
             patch('Nastran.ch5_rt_ase.d3_hardware.prepare_gaf'), \
             patch('Nastran.ch5_rt_ase.sharded_gaf.prepare_shards', side_effect=shards):
            result = p.nastran_prepare(self.config)
        self.assertEqual(len(result['tasks']), 12)
        self.assertTrue(all('m2_pilot_and_inheritance' not in t['relative_case'] for t in result['tasks']))

    def test_structure_preparation_always_generates_five_load_sids(self):
        row = next(r for r in p.plan(self.config) if r['shape'] == 'PM_D_star_Ma8p0')
        hw = hardware('D3_02'); case = Path(row['case_dir'])
        native = dict(mass_properties=hw, uses_nsm_19103=False, mount=dict(support_mirror_closed=True, support_frames_x_m=[7.5395]))
        references = dict(rows=[dict(mach=m) for m in p.MACHS])
        with patch('Nastran.ch4_structure.build_symmetric_ch4_structure', return_value=native), \
             patch('Nastran.ch4_aero_static.build_symmetric_aero_model_for_case'), patch.object(p.base, 'prepare_aero') as aero, \
             patch.object(p, 'reference', return_value=references), \
             patch('Nastran.pynastran_adapter.read_bdf_no_xref', return_value=object()), \
             patch('Nastran.pynastran_adapter.render_bulk_data_lines', return_value=['FORCE,101,1,0,1.,0.,0.,1.\n']), \
             patch.object(p.np, 'load', return_value={}), patch.object(p.d4, 'five_mach_loads', return_value=(object(), [])) as forces:
            with p.native_scope(): p.prepare_structure(self.config, row, dict(structure_bdf='raw.bdf', surface_msh='surface.msh'))
        self.assertEqual([r['mach'] for r in forces.call_args.args[2]], list(p.MACHS))
        text = (case / 'sol101/main_sol101.bdf').read_text()
        self.assertEqual(text.count('SUBCASE'), 5)
        for sid in range(101, 106): self.assertIn(f'LOAD = {sid}', text)
        self.assertEqual(aero.call_args.args[-1], 7)

    def test_pure_five_s_seven_a_modes_allowed_mixed_rejected(self):
        row = p.plan(self.config)[0]; row['hardware'] = hardware('D3_02')
        target = Path(row['case_dir']) / 'results_analysis/modal_baseline_summary.json'
        private = Mock(); private.modal_cached.return_value = True
        with patch.object(p, 'bound_module', return_value=private):
            put(target, dict(selected_counts=dict(S=5, A=7, MIXED=0), readiness='PASS', wrbm=dict(status='PASS')))
            p.recover_modal(self.config, row)
            for counts in (dict(S=5, A=6, MIXED=1), dict(S=5, A=6, MIXED=0)):
                put(target, dict(selected_counts=counts, readiness='PASS', wrbm=dict(status='PASS')))
                with self.assertRaises(ValueError): p.recover_modal(self.config, row)

    def test_weighted_nastran_submit_collect_and_isolated_task_guard(self):
        directory = p.D5 / 'nastran_sub7/case/gaf_sub7_Ma0p6_shards/k01'
        tasks = [dict(p.task(directory, 'main_sol145.bdf', ['gaf_001.op4']), relative_case=f'm5_native_backsub/nastran_sub7/case/gaf_sub7_Ma0p6_shards/k{i:02d}') for i in range(1, 29)]
        put(p.D5 / 'results_analysis/manifest.json', dict(tasks=tasks, wave='gaf'))
        cfg = dict(self.config, solver_enabled=True)
        with patch('Nastran.ch5_rt_ase.dual_node_runner.submit_batch', return_value={}) as submit, \
             patch('Nastran.ch5_rt_ase.dual_node_runner.collect_batch', return_value=[]) as collect:
            result = p.nastran_run(cfg, run=True, limits={'3389': 32, '6002': 8})
            self.assertEqual(result['partitions'], {'3389': 22, '6002': 6})
            self.assertTrue(all(c.kwargs['smp'] == 1 and c.kwargs['profile'] == 'ch5_v2' for c in submit.call_args_list))
            p.nastran_run(cfg, run=True, collect=True)
            self.assertEqual(collect.call_count, 2)
            tasks[0]['relative_case'] = 'm4_morph_coopt/forbidden'
            put(p.D5 / 'results_analysis/manifest.json', dict(tasks=tasks, wave='gaf'))
            with self.assertRaises(ValueError): p.nastran_run(cfg, run=True)

    def accepted_fixture(self, name='case', mach=.6, passed=True):
        directory = p.D5 / 'nastran_sub7' / name / ('gaf_sub7_Ma' + p.base.mach_tag(mach))
        directory.mkdir(parents=True, exist_ok=True)
        for n in ('physical_gaf.npz', 'validated_hybrid_packet.mat', 'keep.f06', 'keep.log'): (directory / n).write_bytes(b'fixture')
        for n in ('rfa_final_validation.json', 'RFA_native_PK_validation.json'): put(directory / n, dict(status='PASS' if passed else 'FAIL'))
        shards = directory.with_name(directory.name + '_shards')
        for i in range(1, 29):
            folder = shards / f'k{i:02d}'; folder.mkdir(parents=True)
            for n in ('native_basis.op4', 'gaf_001.op4', 'main_sol145.f06', 'main_sol145.log', 'solver_state.json', 'keep.npz', 'keep.mat'):
                (folder / n).write_bytes(b'fixture')
        return directory, shards

    def test_rolling_cleanup_only_passed_condition_op4_and_is_idempotent(self):
        directory, shards = self.accepted_fixture()
        other, other_shards = self.accepted_fixture('failed', passed=False)
        self.assertEqual(p.cleanup_op4(other), 0)
        self.assertEqual(p.cleanup_op4(directory), 56)
        self.assertEqual(p.cleanup_op4(directory), 0)
        self.assertEqual(len(list(other_shards.rglob('*.op4'))), 56)
        for ext in ('.f06', '.log', '.json', '.npz', '.mat'): self.assertEqual(len(list(shards.rglob('*' + ext))), 28)
        self.assertTrue((directory / 'physical_gaf.npz').is_file())
        self.assertTrue((directory / 'validated_hybrid_packet.mat').is_file())
        self.assertTrue(p.task_complete(p.task(shards / 'k01', 'main_sol145.bdf', ['gaf_001.op4'])))
        with self.assertRaises(ValueError): p.cleanup_op4(self.v2 / 'm4_morph_coopt/gaf_sub7_Ma0p6')

    def test_cleanup_requires_all_three_gates_and_nonempty_physical_data(self):
        directory, shards = self.accepted_fixture()
        for name in ('rfa_final_validation.json', 'RFA_native_PK_validation.json'):
            put(directory / name, dict(status='FAIL')); self.assertEqual(p.cleanup_op4(directory), 0)
            put(directory / name, dict(status='PASS'))
        (directory / 'physical_gaf.npz').write_bytes(b''); self.assertEqual(p.cleanup_op4(directory), 0)
        self.assertEqual(len(list(shards.rglob('*.op4'))), 56)

    def test_recover_condition_cleans_only_after_native_pk_acceptance(self):
        directory, shards = self.accepted_fixture()
        (directory / 'RFA_native_PK_validation.json').unlink()
        row = p.plan(self.config)[0]; row.update(case_dir=str(directory.parent), hardware=hardware('D3_02'))
        def pk(cfg, target, level): put(target / 'RFA_native_PK_validation.json', dict(status='PASS')); return dict(status='PASS')
        with patch.object(p.base, 'invalidate_geometry_fit'), patch.object(p.base, 'gaf_complete', return_value=True), \
             patch('Nastran.ch5_rt_ase.m2_fit.fit_case', return_value=dict(status='HOLDOUT_PASS_PENDING_FINAL_BLIND')), \
             patch('Nastran.ch5_rt_ase.m2_fit.finalize_case', return_value=dict(status='PASS')), \
             patch.object(p.base, 'pk_complete', return_value=False) as ready, \
             patch('Nastran.ch5_rt_ase.postprocess.prepare_pk_replay') as prepare, \
             patch('Nastran.ch5_rt_ase.native_checks.validate_replay', return_value=dict(status='PASS')), \
             patch('Nastran.ch5_rt_ase.native_checks.rfa_native_pk', side_effect=pk):
            value, task = p.recover_condition(self.config, row, .6)
            self.assertIsNone(value); self.assertIn('pk_sub7', task['relative_case']); self.assertEqual(len(list(shards.rglob('*.op4'))), 56)
            ready.return_value = True
            value, task = p.recover_condition(self.config, row, .6)
            self.assertEqual(value, directory); self.assertIsNone(task); self.assertEqual(len(list(shards.rglob('*.op4'))), 0)
            prepare.assert_called_once()

    def test_fluent_binding_paths_split_and_collector_have_no_ch4_write_tail(self):
        from Nastran import ch4_v2_step9_fluent as upstream
        original = (upstream.VAL_ROOT, upstream.FLUENT_ROOT, upstream.STEP9_RESULTS)
        cases = [dict(r, mesh=f'G{r["geometry_id"]}/' + ('Zero' if r['state'] in ('REF', 'ALPHA_p5', 'BETA_p5') else r['state']) + '.cas') for r in p.fluent_plan(self.config)]
        with patch.object(upstream, 'get_ch4_v2_fluent_node_spec', return_value=dict(fluent_bin='/opt/fluent', remote_root='CH4_FORBIDDEN')), \
             patch.object(upstream, 'resolve_ch4_v2_fluent_plan', side_effect=lambda n, **k: dict(workers=4 if n == '3389' else 1, nproc=56 if n == '3389' else 68, total_threads=224 if n == '3389' else 68)):
            with p.fluent_backend(self.config) as backend:
                self.assertEqual(backend.VAL_ROOT, p.D5 / 'sculptor_cbaero')
                self.assertEqual(backend.FLUENT_ROOT, p.D5 / 'fluent_60cases')
                split = backend.build_v2_split_manifest(cases)
                self.assertEqual({k: v['cases'] for k, v in split['nodes'].items()}, {'3389': 48, '6002': 12})
                self.assertTrue(all(v['remote_root'] == p.REMOTE_FLUENT for v in split['nodes'].values()))
                self.assertEqual(backend._node_remote_root('3389'), p.REMOTE_FLUENT)
                self.assertNotIn('_recalibrate_stage_b_operators', backend.run_stage_b.__code__.co_names)
                self.assertNotIn('_write_stage_b_report_and_sync', backend.run_stage_b.__code__.co_names)
                with self.assertRaises(ValueError): backend.ch4_v2_output_path(self.v2 / 'm4_morph_coopt/bad')
        self.assertEqual(original, (upstream.VAL_ROOT, upstream.FLUENT_ROOT, upstream.STEP9_RESULTS))
        self.process.assert_not_called()

    def test_fluent_helper_context_rebinds_and_restores_every_shared_helper(self):
        self.create_hardware()
        fake_base = types.SimpleNamespace(specialize=lambda fn, changes: fn)
        fn = lambda *args, **kwargs: []
        helper = types.SimpleNamespace(ROOT='old', DELTA='old', FAST='old', FLUENT='old', FIT=(), VALIDATION=(),
            config=lambda: {}, flight_cases=fn, plan_projects=fn, prepare_fastpanel=fn, shapes=fn, mass_state=fn)
        doe = types.SimpleNamespace(ROOT='old', FLUENT='old', shapes=fn)
        package = types.SimpleNamespace(build_plan=fn, split_manifest=fn, portable_runner=fn)
        old = dict(vars(helper)); old_package = dict(vars(package))
        with p.fluent_backend(self.config) as backend:
            backend._import_main_pipeline_modules = lambda: (fake_base, doe, helper, package)
            with backend.isolated_v2_pipeline():
                self.assertEqual(helper.ROOT, p.D5 / 'sculptor_cbaero')
                self.assertEqual(helper.FLUENT, p.D5 / 'fluent_60cases')
                self.assertEqual(doe.ROOT, helper.ROOT)
                self.assertEqual(helper.config()['root'], str(helper.ROOT))
                self.assertEqual(helper.mass_state(dict(id=1))['bare_mass_kg'], hardware('D3_02')['bare_mass_kg'])
        self.assertEqual(vars(helper), old); self.assertEqual(vars(package), old_package)

    def test_mature_fluent_collector_isolated_lightweight_roundtrip(self):
        import csv
        import hashlib
        models, cases, walls = self.fluent_fixture()
        selected = {'3389': [r for r in cases if r['node'] == '3389'], '6002': [r for r in cases if r['node'] == '6002']}
        split = dict(nodes={n: dict(workers=[dict(name='worker_' + n, worker=0, case_ids=[r['case_id'] for r in rows])]) for n, rows in selected.items()})
        ra = p.D5 / 'fluent_60cases/results_analysis'
        put(ra / 'node_split_manifest.json', split)
        put(p.D5 / 'fluent_60cases/cases_manifest.json', dict(cases=cases))
        blobs, file_lists = {}, {}
        for node, rows in selected.items():
            scope = 'Ma' + '_'.join(format(m, 'g').replace('.', 'p') for m in sorted({r['mach'] for r in rows}))
            prefix = 'fluent_60cases_' + scope
            ids = {r['case_id'] for r in rows}; keys = {(r['geometry_id'], r['mach']) for r in rows}
            for suffix, records in (('_coefficients.csv', rows), ('_model_coefficients.csv', [r for r in models if (r['geometry_id'], r['mach']) in keys])):
                stream = io.StringIO(); writer = csv.DictWriter(stream, list(records[0])); writer.writeheader(); writer.writerows(records)
                blobs[prefix + suffix] = stream.getvalue().encode('utf-8')
            blobs[prefix + '_wall_forces_zones.json'] = json.dumps(dict(cases={k: v for k, v in walls.items() if k in ids})).encode()
            file_lists[node] = [dict(name=name, size=len(content), sha256=hashlib.sha256(content).hexdigest())
                                for name, content in blobs.items() if name.startswith(prefix)]
        class Client:
            def __init__(self, node): self.node = node
            def close(self): pass
            def open_sftp(self): return self
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def get(self, remote, target): Path(target).write_bytes(blobs[Path(remote).name])
        before = Path(self.config['handoff']).read_bytes()
        with p.fluent_backend(self.config) as backend:
            backend._ssh_connect = Client
            backend._remote_python = lambda client, code: json.dumps(file_lists[client.node])
            result = backend.run_stage_b(run_sol101=False, skip_matlab=True)
        self.assertEqual(result, dict(status='COLLECTED', cases=60, models=10))
        self.assertTrue((ra / 'native_fluent_model_coefficients.csv').is_file())
        self.assertEqual(len(p.read_json(ra / 'native_fluent_wall_forces_12zones.json')['cases']), 60)
        self.assertEqual(before, Path(self.config['handoff']).read_bytes()); self.process.assert_not_called()

    def fluent_fixture(self):
        from Nastran.ch4_v2_step9_fluent import COEF_COLS, WALL_ZONES_12
        self.create_hardware(); rows = []; models = []; walls = {}
        for item in p.fluent_plan(self.config):
            row = dict(item, status='MONITOR_CONVERGED', alpha_ref_deg=2., alpha_deg=2., q_pa=1000., velocity_m_s=300.,
                sref_m2=78.9707, cref_m=15.05, bref_m=14.4,
                moment_ref_X_BASIC_m=16., moment_ref_Y_BASIC_m=0., moment_ref_Z_BASIC_m=.2)
            rows.append(row); walls[row['case_id']] = dict(zone_fz_basic_N=dict.fromkeys(WALL_ZONES_12, 1.))
            if item['state'] == 'REF':
                models.append(dict(geometry_id=item['geometry_id'], mach=item['mach'], alpha_ref_deg=2.,
                                   **{k + '_per_rad': .01 * (i + 1) for i, k in enumerate(COEF_COLS)}))
        for shape in p.candidates(self.config)[:6]:
            folder = p.D5 / 'nastran_sub7' / ('D3_02_' + shape['shape']) / 'aero_sub7'; folder.mkdir(parents=True)
            np.savez(folder / 'aero_geometry_cache.npz', fixture=np.ones(2))
        return models, rows, walls

    def test_sixty_converged_fluent_cases_export_twenty_one_coefficients_and_four_calibrations(self):
        models, rows, walls = self.fluent_fixture()
        with patch('Nastran.ch4_aero_static.compute_ch4_fluent_piston_calibration', return_value=dict(k_wing=1.1, k_vtail=.9)) as calibrate:
            result = p.export_fluent(self.config, models, rows, walls)
        self.assertEqual(result['native_pairs'], 10); self.assertEqual(calibrate.call_count, 4)
        data = p.read_json(p.D5 / 'results_analysis/d5_native_fluent_input.json')
        self.assertTrue(all(len(r['native_aero']) == 21 for r in data['cases']))
        self.assertEqual(data['cases'][0]['native_aero'], [.01 * (i + 1) for i in range(21)])
        calibration = p.read_json(p.D5 / 'results_analysis/d5_piston_calibration.json')['cases']
        self.assertEqual({(r['shape'], r['mach']) for r in calibration}, {('PF_D_star', 8.), ('PF_D_star', 12.), ('PM_D_star_Ma8p0', 8.), ('PM_D_star_Ma12p0', 12.)})
        rows[0]['status'] = 'ITERATION_LIMIT_SAVED'
        with self.assertRaisesRegex(ValueError, 'monitor-converged'): p.export_fluent(self.config, models, rows, walls)
        rows[0]['status'] = 'MONITOR_CONVERGED'; walls[rows[0]['case_id']]['zone_fz_basic_N'].popitem()
        with self.assertRaisesRegex(ValueError, '12-zone'): p.export_fluent(self.config, models, rows, walls)

    def evaluator_fixture(self):
        rows = []
        for row in p.plan(self.config):
            for mach in row['machs']:
                rows.append(dict(row, hardware=hardware(row['candidate_id']), mach=mach,
                    packet_path=str(p.D5 / 'packet.mat'), surrogate_packet_path=str(p.D5 / 'same_source_packet.mat')))
        put(p.D5 / 'results_analysis/evaluator_input.json', dict(complete=True, status='READY_MATLAB', cases=rows))
        aero = [dict(config_name=r['shape'], Mach=m, native_aero=[.1] * 21) for r in p.candidates(self.config)[:6] for m in r['machs']]
        put(p.D5 / 'results_analysis/d5_native_fluent_input.json', dict(complete=True, cases=aero))
        return rows

    def test_twenty_native_eleven_same_source_manifests_and_high_mach_packet_isolation(self):
        self.evaluator_fixture(); result = p.evaluation_manifests(self.config)
        self.assertEqual(len(result['native_fluent']['cases']), 20)
        self.assertEqual(len(result['surrogate_source']['cases']), 11)
        self.assertTrue(all('same_source_packet' in r['packet_path'] for r in result['surrogate_source']['cases']))
        self.assertTrue(all(r['candidate_id'] == 'D3_02' for r in result['surrogate_source']['cases']))
        self.assertFalse(any(r['shape'] == 'BND_01' for r in result['native_fluent']['cases']))

    def test_local_matlab_uses_disjoint_windows_processes_then_checkpoint_collection(self):
        self.evaluator_fixture(); cfg = dict(self.config, solver_enabled=True)
        calls = []
        def matlab(config, expression, log, **kwargs):
            calls.append((expression, log, kwargs))
            if 'CollectOnly=true' in expression:
                kind = 'native_fluent' if 'native_fluent' in str(log) else 'surrogate_source'
                put(log.parent / 'eval.json', dict(complete=True, normalization=p.frozen_normalization(self.config),
                    rows=[{}] * (800 if kind == 'native_fluent' else 132)))
        with patch.object(p, 'run_matlab', side_effect=matlab): result = p.matlab_local(cfg, run=True, workers=10)
        self.assertEqual(result['native_conditions'], 20); self.assertEqual(len(calls), 22)
        self.assertTrue(all(str(k['executable']).endswith('matlab.exe') for _, _, k in calls))
        self.assertTrue(all('6002' not in expression for expression, _, _ in calls))
        for kind in ('native_fluent', 'surrogate_source'):
            expressions = [e for e, log, _ in calls if kind in str(log) and 'CaseIndices=' in e]
            indices = [int(x) for e in expressions for x in e.split('CaseIndices=[')[1].split(']')[0].split()]
            self.assertEqual(sorted(indices), list(range(1, 21 if kind == 'native_fluent' else 12)))
            self.assertTrue(all('worker_' in e for e in expressions))
        self.process.assert_not_called()

    def test_cli_parameter_validation_and_check_are_read_only(self):
        with patch.object(p, 'load_config', return_value=self.config), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.main(['check']), 0)
            self.assertEqual(p.main(['check', '--collect']), 2)
            self.assertEqual(p.main(['check', '--workers', '10']), 2)
            self.assertEqual(p.main(['check', '--nodes', '3389']), 2)
            self.assertEqual(p.main(['check', '--matlab-bin', 'wrong.exe']), 2)
            self.assertEqual(p.main(['nastran-run', '--node-workers', '3389=1', '--node-workers', '3389=2']), 2)
        self.assertFalse(p.D5.exists())
        help_text = p.build_parser().format_help()
        for name in ('fluent-collect', 'nastran-postprocess', 'matlab-local', '--matlab-bin', '--max-workers-3389'):
            self.assertIn(name, help_text)

    def test_postprocess_parallel_jobs_keep_twenty_one_conditions_and_four_alternate_packets(self):
        rows = p.plan(self.config)
        for row in rows:
            row['hardware'] = hardware(row['candidate_id'])
            put(Path(row['case_dir']) / 'results_analysis/native_static_checks.json', dict(status='PASS'))
        put(p.D5 / 'results_analysis/manifest.json', dict(cases=rows, tasks=[], wave='none'))
        submitted = []
        class Pool:
            def __init__(self, max_workers): self.max_workers = max_workers
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def submit(self, fn, *args):
                self_test.assertTrue(all(os.environ[k] == '1' for k in p.THREAD_VARS))
                submitted.append(args); future = p.concurrent.futures.Future()
                try: future.set_result(fn(*args))
                except Exception as error: future.set_exception(error)
                return future
        self_test = self
        def condition(cfg, row, mach, **kwargs):
            directory = Path(row['case_dir']) / ('piston_Ma' + p.base.mach_tag(mach) + ('_surrogate' if kwargs.get('same_source') else ''))
            return directory, None
        with patch.object(p.concurrent.futures, 'ProcessPoolExecutor', Pool), \
             patch.object(p.base, 'native_complete', return_value=True), patch.object(p, 'recover_modal'), \
             patch.object(p.base, 'stress_recovery_cached', return_value=True), patch.object(p, 'reference', return_value={}), \
             patch.object(p, 'recover_condition', side_effect=condition) as recovery:
            result = p.nastran_postprocess(self.config, workers=4)
        self.assertEqual(len(submitted), 21); self.assertEqual(result['accepted'], 21)
        self.assertEqual(recovery.call_count, 25)
        manifest = p.read_json(p.D5 / 'results_analysis/evaluator_input.json')
        self.assertTrue(manifest['complete'])
        alternate = [r for r in manifest['cases'] if '_surrogate' in r['surrogate_packet_path']]
        self.assertEqual(len(alternate), 4)
        self.process.assert_not_called()
        def fail_one(cfg, row, mach, **kwargs):
            if row['case_id'] == rows[0]['case_id'] and mach == .6: raise ValueError('MS-RFA holdout failed')
            return condition(cfg, row, mach, **kwargs)
        with patch.object(p.concurrent.futures, 'ProcessPoolExecutor', Pool), \
             patch.object(p.base, 'native_complete', return_value=True), patch.object(p, 'recover_modal'), \
             patch.object(p.base, 'stress_recovery_cached', return_value=True), patch.object(p, 'reference', return_value={}), \
             patch.object(p, 'recover_condition', side_effect=fail_one):
            failed = p.nastran_postprocess(self.config, workers=4)
        self.assertEqual(failed['status'], 'FAILED_NATIVE'); self.assertEqual(failed['accepted'], 20)
        self.assertEqual(failed['failed'], 1)
        self.assertFalse(p.read_json(p.D5 / 'results_analysis/evaluator_input.json')['complete'])


class SynthesisTests(unittest.TestCase):
    setUp = D5Tests.setUp
    def make_report_data(self):
        def row(h, shape, mach, controller, layer, zeta, command, *, source='native_fluent', old=False):
            metrics = dict(zip(report.METRICS, [1.2 if source == 'native_fluent' else 1.18, .8, .2, 20., 4., 15., 4., .56, .01, .5, 15., .1, .05]))
            e = 35. if layer == 'r_E_robustness' and (not old or mach >= 8) else (70. if mach < 4 else 59.5)
            return dict(candidate_id=h, case_id=h + '_' + shape, shape=shape, mach=mach, controller=controller,
                thermal_profile=layer, zeta_s=zeta, command_shape=command, E_GPa=e, pass_flag=True,
                stable=True, bare_mass_kg=hardware(h)['bare_mass_kg'], **metrics)
        native, same, precheck, stageb = [], [], [], []
        for item in p.plan(self.config):
            h, shape = item['candidate_id'], item['shape']
            for mach in item['machs']:
                if shape != 'BND_01':
                    for controller, layer, zeta, command in itertools.product(('C1', 'C3', 'C4', 'C4p', 'C5a'), ('T177_2024T3', 'r_E_robustness'), (0., .01), ('pulse', 'step')):
                        native.append(row(h, shape, mach, controller, layer, zeta, command))
                if h == 'D3_02':
                    for controller, layer, zeta in itertools.product(('C1', 'C3', 'C5a'), ('T177_2024T3', 'r_E_robustness'), (0., .01)):
                        same.append(row(h, shape, mach, controller, layer, zeta, 'pulse', source='surrogate'))
        for h, dst in (('D3_02', precheck), ('D3_12', stageb)):
            for shape, mach, layer in itertools.product(('M00_ref_S', 'PF_S_star'), p.MACHS, ('T177_2024T3', 'r_E_robustness')):
                dst.append(row(h, shape, mach, 'C5a', layer, 0., 'pulse', old=True))
        for item in native + same + precheck + stageb: item['pass'] = item.pop('pass_flag')
        def evaluation(rows, source): return dict(complete=True, rows=rows, aero_source=source,
                                                 normalization=copy.deepcopy(p.frozen_normalization(self.config)))
        self.native, self.same = evaluation(native, 'native_fluent'), evaluation(same, 'surrogate')
        self.precheck, self.stageb = evaluation(precheck, 'surrogate'), evaluation(stageb, 'surrogate')
        vector = [1.15, .9, .22, 18., 4., 15., 4., .56, .01, .5, 15., .1, 0.]
        self.prediction = dict(metric_names=report.METRICS, fixed=dict(per_mach_metrics=[vector] * 5),
            per_mach=[dict(mach=m, metrics=dict(zip(report.METRICS, vector))) for m in p.MACHS],
            boundary=dict(critical_mach=8., metrics_by_mach=[vector] * 5))
        ra = p.D5 / 'results_analysis'
        put(ra / 'eval_native_fluent.json', self.native); put(ra / 'eval_surrogate_source.json', self.same)
        put(ra / 'analysis_summary.json', dict(status='READY_MATLAB', accepted=21, cases=[dict(status='PASS')] * 21))
        put(p.V2_OUTPUT / 'm4_morph_coopt/results_analysis/D4_usable_domain_and_coopt.json', self.prediction)
        put(p.V2_OUTPUT / 'm3_hardware_screening/stage_b_d302_precheck/results_analysis/eval.json', self.precheck)
        put(p.V2_OUTPUT / 'm3_hardware_screening/stage_b/results_analysis/eval.json', self.stageb)

    def test_eight_matrix_rows_actual_mass_and_thermal_coverage(self):
        self.make_report_data()
        rows = report.hardware_matrix(self.config, self.native, self.precheck, self.stageb)
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row['nominal_feasible_count'], 5)
            self.assertAlmostEqual(row['delta_bare_mass_kg'], -1081.03 if row['candidate_id'] == 'D3_02' else 0.)
            self.assertAlmostEqual(row['K_A_mach'], 1.2)
            self.assertEqual(row['robustness_covered_count'], 5)
        self.native['rows'][0]['J_S_D'] = None
        damaged = report.hardware_matrix(self.config, self.native, self.precheck, self.stageb)
        # C1 is outside the C5a primary matrix: missing unrelated diagnostics cannot fabricate a failure.
        self.assertAlmostEqual(damaged[2]['J_S_D'], .8)

    def test_closure_separates_mesh_interpolation_native_source_and_boundary(self):
        self.make_report_data(); closure = report.dual_source_closure(self.prediction, self.same, self.native)
        self.assertEqual(len(closure['rows']), 11 * 13); self.assertEqual(len(closure['boundary']), 1)
        row = next(r for r in closure['rows'] if r['metric'] == 'K_A_mach' and r['shape'] == 'PF_D_star')
        self.assertAlmostEqual(row['mesh_and_interpolation_delta'], .03)
        self.assertAlmostEqual(row['native_source_delta'], .02)
        self.assertAlmostEqual(row['total_delta'], .05)
        self.assertTrue(all(r['D5_native_fluent'] is None for r in closure['rows'] if r['shape'] == 'BND_01'))
        self.assertEqual(closure['boundary'][0]['calibration_source'], 'M00_ref_S')
        self.same['rows'].append(copy.deepcopy(self.same['rows'][8]))
        with self.assertRaises(ValueError): report.dual_source_closure(self.prediction, self.same, self.native)

    def test_missing_primary_objective_stays_undefined_and_duplicate_mach_rejected(self):
        self.make_report_data()
        row = next(r for r in self.native['rows'] if report.nominal(r) and r['shape'] == 'PF_D_star')
        row['J_S_D'] = None
        matrix = report.hardware_matrix(self.config, self.native, self.precheck, self.stageb)
        self.assertIsNone(next(r for r in matrix if r['candidate_id'] == row['candidate_id'] and r['strategy'] == 'PF_D_star')['J_S_D'])
        self.native['rows'].append(copy.deepcopy(row))
        with self.assertRaises(ValueError): report.hardware_matrix(self.config, self.native, self.precheck, self.stageb)

    def test_full_report_csv_json_and_eight_publication_artifacts_remain_in_temp(self):
        self.make_report_data()
        result = report.render_report(self.config)
        self.assertEqual(result['matrix_rows'], 8); self.assertEqual(result['figures'], 8)
        output = report.D6 / 'results_analysis'
        text = (output / 'Chapter5_v2_Final_Synthesis_report.md').read_text(encoding='utf-8')
        self.assertNotIn('\\(', text); self.assertNotIn('\\[', text)
        self.assertFalse(any(ord(c) < 32 and c not in '\n\r\t' for c in text))
        self.assertIn(r'$\bar{K}_A$', text)
        self.assertIn('$\\zeta_s=0$', text); self.assertIn('$r_E=0.50$', text)
        self.assertIn('5/5', text)
        for name in report.FIGURES:
            self.assertTrue((output / (name + '.png')).read_bytes().startswith(b'\x89PNG'))
            self.assertTrue((output / (name + '.pdf')).read_bytes().startswith(b'%PDF'))
        from PIL import Image
        with Image.open(output / (report.FIGURES[0] + '.png')) as image:
            self.assertAlmostEqual(image.info['dpi'][0], 300., delta=.1)
        self.assertTrue((p.D5 / '任务说明.txt').is_file()); self.assertTrue((report.D6 / '任务说明.txt').is_file())
        self.assertTrue((output / '文件说明.txt').is_file()); self.process.assert_not_called()
        summary = p.read_json(output / 'D6_hardware_morph_2x4_matrix.json')
        self.assertEqual(len(summary['rows']), 8)

    def test_report_refuses_partial_native_or_wrong_source_before_writing(self):
        self.make_report_data()
        put(p.D5 / 'results_analysis/analysis_summary.json', dict(status='PENDING_NATIVE', accepted=20, cases=[]))
        with self.assertRaises(ValueError): report.render_report(self.config)
        self.assertFalse(report.D6.exists())
        self.make_report_data(); self.native['aero_source'] = 'surrogate'
        put(p.D5 / 'results_analysis/eval_native_fluent.json', self.native)
        with self.assertRaisesRegex(ValueError, 'provenance'): report.render_report(self.config)
        self.make_report_data(); self.native['normalization']['w_ref_m'][0] *= 2
        put(p.D5 / 'results_analysis/eval_native_fluent.json', self.native)
        with self.assertRaisesRegex(ValueError, 'normalization'): report.render_report(self.config)
        self.assertFalse(report.D6.exists())

    def test_matlab_remote_worker_scripts_isolate_checkpoint_dirs_and_pgrep(self):
        cfg = dict(self.config, solver_enabled=True)
        manifests = {
            'native_fluent': dict(schema='ch5_v2_eval_input_v1', stage='d5-native', cases=[dict(case_id='c1', mach=0.6), dict(case_id='c2', mach=1.4)]),
            'surrogate_source': dict(schema='ch5_v2_eval_input_v1', stage='d5-surrogate', cases=[dict(case_id='c1', mach=0.6)]),
        }
        uploaded = {}
        cmds = []

        class FakeCli:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def command(self, cmd, **kw):
                cmds.append(cmd)
                return '0\n'
            def remote_path(self, rel): return '/ws/' + rel
            def stat_size(self, rel): return -1
            def upload(self, local, rel): pass
            def upload_text(self, text, rel): uploaded[rel] = text

        with patch.object(p, 'ROOT', self.root), \
             patch.object(p, 'prepare_adapter', return_value=p.D5 / 'results_analysis/matlab'), \
             patch.object(p, 'evaluation_manifests', return_value=manifests), \
             patch.object(p, 'matlab_remote_inventory', return_value=[]), \
             patch('Nastran.rt_common.cluster.ClusterNodeClient', return_value=FakeCli()), \
             patch('Nastran.rt_common.cluster.get_node_spec', return_value={}):
            res = p.matlab_remote(cfg, run=True, workers=2)
            st = p.matlab_remote(cfg, run=True, status=True)
        self.assertEqual(res['status'], 'SUBMITTED_REMOTE_6002')
        self.assertEqual(st['live'], 0)
        self.assertTrue(any("[d]5_remote_w" in c for c in cmds))
        self.assertTrue(all(k.endswith(('d5_remote_w01.m', 'd5_remote_w02.m')) for k in uploaded))
        joined = '\n'.join(uploaded.values())
        self.assertIn("native_fluent/worker_01_01.json", joined)
        self.assertIn("surrogate_source/worker_01_01.json", joined)

    def test_reconciled_schedule_substitutes_native_passing_pf_on_failed_pm_mach(self):
        self.make_report_data()
        for r in self.native['rows']:
            if r['candidate_id'] == 'D3_02' and r['shape'] == 'PM_D_star_Ma12p0' and float(r['mach']) == 12.0:
                r['pass'] = False; r['failed_gates'] = ['r1_quality']
        put(p.D5 / 'results_analysis/eval_native_fluent.json', self.native)
        result = report.render_report(self.config)
        self.assertEqual(result['matrix_rows'], 8)
        rec = p.read_json(report.D6 / 'results_analysis/D6_reconciled_final_schedule.json')
        self.assertEqual(rec['nominal_feasible_count'], 5)
        self.assertEqual(rec['robustness_feasible_count'], 5)
        self.assertTrue(rec['all_five_nominal_and_robust_pass'])
        self.assertEqual(len(rec['substitutions']), 1)
        self.assertEqual(rec['substitutions'][0]['mach'], 12.0)
        self.assertEqual(rec['substitutions'][0]['to_shape'], 'PF_D_star')
        text = (report.D6 / 'results_analysis/Chapter5_v2_Final_Synthesis_report.md').read_text(encoding='utf-8')
        self.assertIn('原生回代校核定型方案', text)
        self.assertIn('PM_D_star_Ma12p0', text)


if __name__ == '__main__':
    unittest.main()
