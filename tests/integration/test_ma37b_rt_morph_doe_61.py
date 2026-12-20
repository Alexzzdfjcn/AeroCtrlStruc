"""12区变构DOE离线自检；临时目录与mock，不运行外部程序或网络。"""
import ast
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

from DOE_Calcu_process import run_ma37b_rt_morph_doe_61 as m


def freeze_fixture():
    return dict(freeze_status='ACCEPTED', native_backsubstitution_status='STAGE_B_FLUENT_R1_PASSED',
        x_g_star_mm=dict(Lhead=-529.2413116911972, Hbody=11.28417323822065, Wbody=-299.6594620526876),
        x_s0_mm=[7, 7, 7, 5], x_w_R_star=dict(nonstructural_mass_kg=4000, basic_xyz_m=[8.55, 0, 0]),
        native_structure=dict(bare_mass_kg=31665.30723232659))


def case_fixture():
    fit, valid = m.select_fluent()
    return [dict(case_id='%d_%s_%s' % (sid, ma, state), geometry_id=sid, mach=ma,
                 state=state, mesh='%d/%s.cas' % (sid, state if state in ('DE_p15', 'DA_p10', 'DR_p15') else 'Zero'))
            for sid in fit+valid for ma, _, _ in m.reuse.FLIGHTS
            for state in ('REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15')]


class MorphDOE(unittest.TestCase):
    def test_lhs_strata_and_reference(self):
        rows = m.samples()
        self.assertEqual(len(rows), 61)
        self.assertEqual(rows, m.samples())
        self.assertTrue(rows[0]['reuse_only'])
        self.assertEqual([rows[0][k] for k in m.PARAMETERS], [0, 0, 0])
        for key, (lo, hi) in zip(m.PARAMETERS, m.BOUNDS):
            strata = sorted(int((r[key]-lo)/(hi-lo)*60) for r in rows[1:])
            self.assertEqual(strata, list(range(60)))
        self.assertEqual([[r[k] for k in m.PARAMETERS] for r in rows[1:]],
                         m.latin_hypercube(m.BOUNDS, 60, 42))

    def test_maximin_sequence_and_subsets(self):
        fit, valid = m.select_fluent()
        self.assertEqual((len(fit), len(valid), len(set(fit+valid))), (11, 4, 15))
        self.assertNotIn(0, fit+valid)
        self.assertEqual(m.select_fluent(list(reversed(m.samples()))), (fit, valid))
        self.assertEqual(set(m.selected_ids('fluent15')) | set(m.selected_ids('rest45')), set(range(1, 61)))
        self.assertFalse(set(m.selected_ids('fluent15')) & set(m.selected_ids('rest45')))
        rows = m.samples()
        chosen = [0]
        for sid in fit+valid:
            def score(i):
                return min(sum(((rows[i][k]-rows[j][k])/(hi-lo))**2
                               for k, (lo, hi) in zip(m.PARAMETERS, m.BOUNDS)) for j in chosen)
            self.assertEqual(sid, max((i for i in range(1, 61) if i not in chosen), key=lambda i: (score(i), -i)))
            chosen.append(sid)

    def test_frozen_input_rejects_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'freeze.json'
            m.save(file, freeze_fixture())
            with patch.object(m, 'FREEZE', file):
                self.assertEqual(m.frozen(), freeze_fixture())
                value = freeze_fixture(); value['freeze_status'] = 'REJECTED'; m.save(file, value)
                with self.assertRaisesRegex(ValueError, '尚未冻结'):
                    m.frozen()

    def test_control_signs_and_zero_readonly(self):
        m.local_modules()
        names = ['Lhead', 'Hbody', 'Wbody', 'Elev_deg', 'L_aileron_deg', 'R_aileron_deg',
                 'L_rudder_deg', 'R_rudder_deg', 'L_tail_deg', 'R_tail_deg']
        names += [side+k for k in m.PARAMETERS for side in ('L_', 'R_')]
        text = '\n'.join('\t'+n for n in names)
        with patch.object(m, 'frozen', return_value=freeze_fixture()), patch.object(m.p.base, 'read_text', return_value=text), \
             patch.object(m.p.base, 'only_file', return_value=Path('source.vol')):
            zero, delta = m.shapes(), m.shapes(True)
        self.assertEqual((len(zero), len(delta)), (61, 244))
        self.assertTrue(zero[0]['folder'].is_relative_to(m.REFERENCE))
        for s in zero+delta:
            v = s['values']
            for k in m.PARAMETERS:
                self.assertEqual(v['L_'+k], v['R_'+k])
            self.assertEqual(v['L_tail_deg'], 0)
            self.assertEqual(v['R_tail_deg'], 0)
            self.assertEqual(v['L_aileron_deg'], -v['R_aileron_deg'])
            self.assertEqual(v['L_rudder_deg'], v['R_rudder_deg'])
            self.assertEqual(v['Elev_deg'], s['delta_e'])

    def test_three_node_full_groups_and_core_targets(self):
        cases = case_fixture(); split = m.split_manifest(cases)['nodes']
        self.assertEqual(set(split), {'3389', '6001', '6002'})
        self.assertEqual([split[n]['cases'] for n in split], [270, 90, 90])
        self.assertEqual([len(split[n]['meshes']) for n in split], [36, 12, 12])
        self.assertEqual([len(split[n]['geometry_ids']) for n in split], [9, 3, 3])
        self.assertEqual([len(w['case_ids']) for w in split['3389']['workers']], [90]*3)
        self.assertEqual([split[n]['workers'][0]['nproc'] for n in split], [72, 56, 68])
        self.assertEqual([split[n]['reserve_cores'] for n in split], [16, 8, 4])
        self.assertEqual(m.validate_split(cases, dict(nodes=split)), dict(nodes=split))
        queues = [set(w['case_ids']) for s in split.values() for w in s['workers']]
        self.assertEqual(len(set.union(*queues)), 450)
        self.assertEqual(sum(map(len, queues)), 450)
        for sid in {c['geometry_id'] for c in cases}:
            self.assertEqual(sum(sid in s['geometry_ids'] for s in split.values()), 1)
            for ma, _, _ in m.reuse.FLIGHTS:
                ids = {c['case_id'] for c in cases if c['geometry_id'] == sid and c['mach'] == ma}
                self.assertEqual(sum(ids <= q for q in queues), 1)
        for invalid in (cases[:-1], cases[:-1]+cases[:1]):
            with self.assertRaises(ValueError):
                m.split_manifest(invalid)

    def test_dry_run_has_no_writes_network_or_solvers(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'ROOT', Path(temp)/'new'), \
             patch.object(m, 'frozen', return_value=freeze_fixture()), patch.object(m, 'local_modules') as local, \
             patch.object(m, 'connection') as connection, patch.object(m.subprocess, 'run') as run, \
             contextlib.redirect_stdout(io.StringIO()):
            for stage in m.STAGES:
                self.assertEqual(m.main([stage]), 0)
            self.assertFalse(m.ROOT.exists())
            local.assert_not_called(); connection.assert_not_called(); run.assert_not_called()

    def test_secret_not_serialized_or_in_child_environment(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'ROOT', Path(temp)/'new'), \
             patch.object(m, 'FLUENT', Path(temp)/'fluent'), patch.object(m, 'frozen', return_value=freeze_fixture()), \
             patch.dict(os.environ, {'MA37B_SSH_PASSWORD': 'transient_fixture_token'}), \
             contextlib.redirect_stdout(io.StringIO()):
            m.main(['plan', '--run'])
            self.assertNotIn('MA37B_SSH_PASSWORD', os.environ)
            for file in Path(temp).rglob('*'):
                if file.is_file():
                    self.assertNotIn(b'transient_fixture_token', file.read_bytes())

    def test_three_node_defaults_and_explicit_auth(self):
        with patch.dict('sys.modules', {'paramiko': Mock()}) as modules, \
             patch.object(m, 'user_env', side_effect=lambda k: {'MA37B_HOST_6001': 'fixture-host', 'MA37B_USER_6001': 'fixture-user', 'MA37B_PORT_6001': '6001'}.get(k)):
            client = m.connection('6001', 'memory-only-fixture')
            client.connect.assert_called_once_with('fixture-host', port=6001, username='fixture-user',
                password='memory-only-fixture', timeout=30, allow_agent=False, look_for_keys=False)
        self.assertEqual(m.parser().parse_args(['fluent-status']).nodes, ['3389', '6001', '6002'])
        self.assertEqual(m.parser().parse_args(['fluent-extract']).nodes, ['3389', '6001', '6002'])
        self.assertEqual(m.parser().parse_args(['fluent-deploy', '--nodes', '6002']).nodes, ['6002'])
        with patch.dict('sys.modules', {'paramiko': Mock()}), \
             patch.object(m, 'user_env', side_effect=lambda k: {'MA37B_NODE_HOST': 'fixture-host', 'MA37B_SSH_USER': 'fixture-user'}.get(k)):
            client = m.connection('6002', 'memory-only-fixture')
            client.connect.assert_called_once_with('fixture-host', port=6002, username='fixture-user',
                password='memory-only-fixture', timeout=30, allow_agent=False, look_for_keys=False)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            m.main(['plan', '--nodes', '3389', '3389'])
        self.assertEqual(caught.exception.code, 2)

    def test_credentials_ignore_process_environment(self):
        registry = MagicMock()
        registry.OpenKey.return_value.__enter__.return_value = 'user-key'
        registry.QueryValueEx.return_value = ('user-value', 1)
        with patch.dict('sys.modules', {'winreg': registry}), patch.object(m.sys, 'platform', 'win32'), \
             patch.dict(os.environ, {'MA37B_SSH_PASSWORD': 'process-value'}):
            self.assertEqual(m.user_env('MA37B_SSH_PASSWORD'), 'user-value')
            registry.OpenKey.assert_called_once_with(registry.HKEY_CURRENT_USER, 'Environment')
            registry.QueryValueEx.side_effect = FileNotFoundError
            self.assertIsNone(m.user_env('MA37B_SSH_PASSWORD'))

    def test_remote_extract_excludes_migrated_history_without_solver(self):
        batch = Mock(); batch.MANIFEST = 'cases_manifest.json'
        batch.REQUIRED_STATES = ('REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15')
        batch.export_results.side_effect = lambda *_args: print('[提取] 已写汇总')
        cases = case_fixture()[:12]; owned = cases[6:]
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'REMOTE', temp), \
             patch.dict('sys.modules', {'run_fluent_batch': batch, 'fcntl': Mock()}):
            root = Path(temp)
            m.save(root/'cases_manifest.json', dict(cases=cases))
            m.save(root/'node_split_manifest.json', dict(nodes={'6002': dict(cases=6,
                workers=[dict(case_ids=[c['case_id'] for c in owned])])}))
            def remote(_client, code):
                ast.parse(code, feature_version=(3, 8))
                output = io.StringIO(); previous = Path.cwd()
                try:
                    with contextlib.redirect_stdout(output):
                        exec(compile(code, '<remote extract>', 'exec'), {})
                finally:
                    os.chdir(previous)
                return output.getvalue()
            with patch.object(m, 'remote_python', side_effect=remote):
                self.assertEqual(m.remote_extract(Mock(), '6002')['cases'], 6)
            batch.export_results.assert_called_once_with(owned, {c['case_id'] for c in owned}, 0.)
            batch.main.assert_not_called()

    def test_live_split_keeps_six_state_groups_and_rejects_duplicates(self):
        cases = case_fixture(); split = m.split_manifest(cases)
        split['nodes']['6001']['workers'][0]['nproc'] = 56
        self.assertIs(m.validate_split(cases, split), split)
        for value in (0, 57, True):
            split['nodes']['6001']['workers'][0]['nproc'] = value
            with self.assertRaisesRegex(ValueError, '核数超出授权上限'):
                m.validate_split(cases, split)
        split['nodes']['6001']['workers'][0]['nproc'] = 56
        source, target = split['nodes']['3389'], split['nodes']['6002']
        moved = source['workers'][0]['case_ids'][-6:]
        source['workers'][0]['case_ids'] = source['workers'][0]['case_ids'][:-6]
        target['workers'][0]['case_ids'] += moved
        for spec in (source, target):
            ids = {cid for w in spec['workers'] for cid in w['case_ids']}
            selected = [c for c in cases if c['case_id'] in ids]
            spec.update(cases=len(ids), geometry_ids=sorted({c['geometry_id'] for c in selected}),
                        meshes=sorted({c['mesh'] for c in selected}))
        self.assertIs(m.validate_split(cases, split), split)
        target['workers'][0]['case_ids'][-1] = source['workers'][0]['case_ids'][0]
        with self.assertRaises(ValueError):
            m.validate_split(cases, split)

    def test_current_rebalance_split_and_resource_settings(self):
        path = m.FLUENT/'node_split_manifest.json'
        if not path.exists():
            self.skipTest('本机无实际Fluent运行包')
        cases = m.read(m.FLUENT/'cases_manifest.json')['cases']; split = m.read(path)
        m.validate_split(cases, split)
        self.assertEqual([split['nodes'][n]['cases'] for n in m.NODES], [264, 120, 66])
        for node, spec in split['nodes'].items():
            self.assertEqual(spec['reserve_cores'], m.NODES[node]['reserve_cores'])
            self.assertTrue(all(w['nproc'] == m.NODES[node]['nproc'] for w in spec['workers']))
        for gid, ma, worker in ((60, 8., 0), (60, 12., 1), (43, 8., 2)):
            ids = {c['case_id'] for c in cases if (c['geometry_id'], c['mach']) == (gid, ma)}
            self.assertEqual(len(ids), 6)
            self.assertTrue(ids <= set(split['nodes']['3389']['workers'][worker]['case_ids']))

    def test_queue_handoff_retains_locks_until_old_workers_exit(self):
        from DOE_Calcu_process import run_ma37b_rt_node_worker as worker
        batch = Mock(); batch.MANIFEST = 'cases_manifest.json'
        batch.read_json.return_value = dict(cases=[dict(case_id='moved')])
        with tempfile.TemporaryDirectory() as temp, patch.object(worker, 'ROOT', Path(temp)), \
             patch.dict('sys.modules', {'run_fluent_batch': batch}), \
             patch.object(worker, 'process_alive', side_effect=[True, False]), \
             patch.object(worker, 'native_running', side_effect=[True, False]), \
             patch.object(worker.time, 'sleep') as sleep, patch.object(worker, 'launch_one', return_value=dict(pid=123)) as launch:
            root = Path(temp); batch.case_directory.return_value = root/'not_started'
            m.save(root/'node_split_manifest.json', dict(nodes={'6001': dict(workers=[dict(worker=0, case_ids=['kept'])])}))
            m.save(root/'results_analysis/watchdog_6001.json', dict(status='LAUNCHED'))
            worker.queue_handoff('6001', ['moved'], [dict(pid=99, start_ticks='123')])
            self.assertEqual(sleep.call_count, 2)
            launch.assert_called_once()
            self.assertEqual(m.read(root/'results_analysis/handoff_6001.json')['status'], 'RELAUNCHED')
            batch.case_directory.return_value.mkdir()
            with self.assertRaisesRegex(ValueError, '已有运行目录'):
                worker.queue_handoff('6001', ['moved'], [])

    def test_handoff_checks_process_start_identity(self):
        from DOE_Calcu_process import run_ma37b_rt_node_worker as worker
        fields = ['S']+['0']*18+['123']
        with patch.object(worker, 'Path') as path:
            path.return_value.read_text.return_value = '99 (python3) '+' '.join(fields)
            self.assertTrue(worker.process_alive(dict(pid=99, start_ticks='123')))
            self.assertFalse(worker.process_alive(dict(pid=99, start_ticks='124')))
            path.return_value.read_text.side_effect = FileNotFoundError
            self.assertFalse(worker.process_alive(dict(pid=99, start_ticks='123')))

    def test_core_handoff_drains_without_signalling_solver(self):
        from DOE_Calcu_process import run_ma37b_rt_node_worker as worker
        with tempfile.TemporaryDirectory() as temp, patch.object(worker, 'ROOT', Path(temp)), \
             patch.dict('sys.modules', {'run_fluent_batch': Mock()}), \
             patch.object(worker, 'process_alive', side_effect=[True, False]), \
             patch.object(worker, 'native_running', return_value=False), \
             patch.object(worker.time, 'sleep') as sleep, patch.object(worker, 'cpu_ticks', side_effect=[(0, 0), (100, 0), (200, 0), (300, 100)]), \
             patch.object(worker.os, 'cpu_count', return_value=96), \
             patch.object(worker, 'launch_one', return_value=dict(pid=123)) as launch:
            root = Path(temp); (root/'results_analysis').mkdir()
            m.save(root/'node_split_manifest.json', dict(nodes={'6001': dict(workers=[dict(worker=0, nproc=90, case_ids=['next'])])}))
            m.save(root/'results_analysis/watchdog_6001.json', dict(status='LAUNCHED'))
            worker.core_handoff('6001', [dict(pid=99, start_ticks='123')])
            launch.assert_called_once()
            state = m.read(root/'results_analysis/core_resize_6001.json')
            self.assertEqual((state['status'], state['gated_cases']), ('RELAUNCHED', 1))
            self.assertEqual(state['other_busy_cores'], 0)
            self.assertIn(unittest.mock.call(10), sleep.call_args_list)

    def test_worker_reads_new_cores_per_case_without_retrying_saved_limit(self):
        from DOE_Calcu_process import run_ma37b_rt_node_worker as worker
        batch = Mock(); batch.MANIFEST = 'cases_manifest.json'; batch.SAVED = {'MONITOR_CONVERGED', 'ITERATION_LIMIT_SAVED'}
        cases = [dict(case_id='saved'), dict(case_id='new')]
        result = {'saved': dict(status='ITERATION_LIMIT_SAVED'), 'new': dict(status='NOT_RUN')}
        batch.read_json.return_value = dict(cases=cases); batch.collect.side_effect = lambda c: result[c['case_id']]
        with tempfile.TemporaryDirectory() as temp, patch.object(worker, 'ROOT', Path(temp)), \
             patch.dict('sys.modules', {'run_fluent_batch': batch}), patch.object(worker, 'wait_for_core_change'):
            split = dict(nodes={'6001': dict(workers=[dict(worker=0, nproc=46, case_ids=['saved', 'new'])])})
            path = Path(temp)/'node_split_manifest.json'; m.save(path, split)
            seen = []
            def run(flags):
                seen.append(int(flags[flags.index('-n')+1]))
                self.assertNotIn('--rerun', flags)
                if flags[-1] == 'saved':
                    split['nodes']['6001']['workers'][0]['nproc'] = 90; m.save(path, split)
                else:
                    result['new'] = dict(status='MONITOR_CONVERGED')
                return 0
            batch.main.side_effect = run
            self.assertEqual(worker.main(['--node', '6001', '--worker', '0']), 0)
            self.assertEqual(seen, [46, 90])
            self.assertEqual(m.read(Path(temp)/'results_analysis/worker_6001_0.json')['retry_cases'], [])

    def test_retained_failed_case_enters_fmg_off_retry_after_handoff(self):
        from DOE_Calcu_process import run_ma37b_rt_node_worker as worker
        batch = Mock(); batch.MANIFEST = 'cases_manifest.json'
        batch.SAVED = {'MONITOR_CONVERGED', 'ITERATION_LIMIT_SAVED'}
        case = dict(case_id='kept_failure')
        result = dict(status='FAILED', message='保存时的监控窗口复核未通过')
        batch.read_json.return_value = dict(cases=[case]); batch.collect.side_effect = lambda _c: result
        calls = []
        def run(flags):
            calls.append(flags)
            if '--rerun' in flags:
                self.assertEqual(flags[flags.index('--fmg')+1], 'off')
                result.update(status='MONITOR_CONVERGED', settings=dict(fmg='off'))
            else:
                self.assertIn('--retry-failed', flags)
            return 0
        batch.main.side_effect = run
        with tempfile.TemporaryDirectory() as temp, patch.object(worker, 'ROOT', Path(temp)), \
             patch.dict('sys.modules', {'run_fluent_batch': batch}), patch.object(worker, 'wait_for_core_change'):
            m.save(Path(temp)/'node_split_manifest.json', dict(nodes={'6002': dict(
                workers=[dict(worker=0, nproc=68, case_ids=['kept_failure'])])}))
            self.assertEqual(worker.main(['--node', '6002', '--worker', '0']), 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(m.read(Path(temp)/'results_analysis/worker_6002_0.json')['retry_cases'], ['kept_failure'])
            self.assertFalse(worker.retry_candidate(dict(status='FAILED', settings=dict(fmg='off'), message='迭代失败')))

    def test_nproc_does_not_change_settings_or_recompute_saved_cases(self):
        m.local_modules()
        with tempfile.TemporaryDirectory() as temp, m.isolated():
            path = Path(temp)/'run_fluent_batch.py'; source = m.package.portable_runner(); path.write_text(source, encoding='utf-8')
            spec = importlib.util.spec_from_file_location('core_reuse_fixture', path)
            runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
            expr = next(n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Assign) and
                any(isinstance(x, ast.Name) and x.id == 'settings' for x in n.targets) and isinstance(n.value, ast.DictComp))
            work = Path(temp)/'saved'; work.mkdir()
            for old, new in ((46, 90), (64, 68), (64, 72)):
                options = [runner.build_parser().parse_args(['-n', str(n)]) for n in (old, new)]
                settings = [eval(compile(ast.Expression(expr), 'settings', 'eval'), dict(args=a)) for a in options]
                self.assertEqual(settings[0], settings[1]); self.assertNotIn('nproc', settings[1])
                settings[1]['solver_profile'] = runner.SOLVER_PROFILE
                for status in runner.SAVED:
                    saved = dict(status=status, iteration=800, settings=settings[1])
                    with patch.object(runner, 'case_directory', return_value=work), patch.object(runner, 'collect', return_value=saved), \
                         patch.object(runner, 'run_solver') as solve, contextlib.redirect_stdout(io.StringIO()):
                        self.assertTrue(runner.run_case(dict(mach=1.4), settings[1], '', '/fixture/fluent', options[1], '', 0))
                        self.assertFalse(runner.run_case(dict(mach=1.4), dict(settings[1], tol=2e-5), '', '/fixture/fluent', options[1], '', 0))
                        solve.assert_not_called()

    def test_watchdog_passes_floating_license_without_password(self):
        from DOE_Calcu_process import watch_and_launch_fluent as watch
        with tempfile.TemporaryDirectory() as temp, patch.object(watch, 'ROOT', Path(temp)), \
             patch.object(watch.subprocess, 'Popen') as popen, \
             patch.dict(os.environ, {'MA37B_SSH_PASSWORD': 'transient_fixture_token'}):
            (Path(temp)/'results_analysis').mkdir()
            watch.launch_one('6002', dict(fluent_bin='/fixture/fluent', license_server='1055@fixture'), dict(worker=0, nproc=64))
            env = popen.call_args.kwargs['env']
            self.assertEqual(env['ANSYSLMD_LICENSE_FILE'], '1055@fixture')
            self.assertNotIn('MA37B_SSH_PASSWORD', env)

    def test_isolation_restored_and_linux_python38(self):
        m.local_modules()
        old = (m.p.ROOT, m.p.shapes, m.package.build_plan, m.package.portable_runner)
        with self.assertRaisesRegex(RuntimeError, 'fixture'), m.isolated():
            source = m.package.portable_runner()
            ast.parse(source, feature_version=(3, 8))
            self.assertIn(m.FLUENT.name, source)
            self.assertIn('"DR_p15"', source)
            self.assertIn('if (args.cluster_worker or args.extract_only) else fcntl.LOCK_EX', source)
            self.assertIn('fcntl.flock(lock.fileno(), fcntl.LOCK_EX)', source)
            raise RuntimeError('fixture')
        self.assertEqual(old, (m.p.ROOT, m.p.shapes, m.package.build_plan, m.package.portable_runner))

    def test_all_450_journals_and_60_mesh_paths_offline(self):
        m.local_modules()
        names = ['Lhead', 'Hbody', 'Wbody', 'Elev_deg', 'L_aileron_deg', 'R_aileron_deg',
                 'L_rudder_deg', 'R_rudder_deg', 'LElev']
        names += [s+k for k in m.PARAMETERS for s in ('L_', 'R_')]
        points = []
        for sid in m.selected_ids('fluent15'):
            for ma, h, nz in m.reuse.FLIGHTS:
                atm = m.p.atmosphere(h*1000)
                points.append(dict(shape_id=sid, mach=ma, height_km=h, load_factor=nz, alpha_ref_deg=3.,
                    q_pa=.5*atm['density_kg_m3']*(ma*atm['speed_of_sound_m_s'])**2,
                    sref=20., cref=4., bref=5., cg_basic_m=[17., 0., .2],
                    bare_mass_kg=31665.30723232659, total_mass_kg=35665.30723232659))
        with tempfile.TemporaryDirectory() as temp, m.isolated(), \
             patch.object(m, 'frozen', return_value=freeze_fixture()), \
             patch.object(m.p.base, 'only_file', return_value=Path('source.vol')), \
             patch.object(m.p.base, 'read_text', return_value='\n'.join('\t'+n for n in names)):
            root = Path(temp)
            cases, meshes = m.package.build_plan(points)
            self.assertEqual((len(cases), len(meshes)), (450, 60))
            self.assertEqual(sum(c['sample_use'] == '拟合' for c in cases), 330)
            self.assertNotIn(0, {c['geometry_id'] for c in cases})
            source = m.package.portable_runner()
            script = root/'run_fluent_batch.py'; script.write_text(source, encoding='utf-8')
            m.save(root/'cases_manifest.json', dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases))
            (root/'fluent_case.jou.in').write_bytes((m.HERE/'ma37b_fluent_multimach.jou.in').read_bytes())
            for mesh in meshes:
                file = root/mesh['mesh']; file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('offline fixture only', encoding='ascii')
            spec = importlib.util.spec_from_file_location('morph_offline_runner', script)
            runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
            with patch.object(runner.subprocess, 'Popen', side_effect=AssertionError('solver forbidden')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(['--all-mach', '--check']), 0)
            settings = dict(iterations=3000, min_iterations=800, window=200, tol=1e-4, check_every=50, tui_version='24.1')
            template = (root/'fluent_case.jou.in').read_text(encoding='utf-8')
            for case in cases:
                self.assertIn('MA37B', runner.make_journal(case, settings, template, gui='off'))
                self.assertEqual(case['mass_kg'], 35665.30723232659)
                self.assertEqual(case['moment_origin_basic_m'], [17., 0., .2])

    def test_nonempty_remote_rejected_before_any_write(self):
        client = MagicMock(); sftp = client.open_sftp.return_value.__enter__.return_value
        sftp.open.return_value.__enter__.return_value.read.return_value = b'unrelated task'
        env = dict(python=[3, 10, 12], cores=256, disk_free=10**13, fluent_executable=True, existing=['foreign'])
        m.local_modules()
        with patch.object(m, 'remote_python', return_value=json.dumps(env)), \
             patch.object(m.reuse.deploy, 'mkdirs') as mkdirs:
            with self.assertRaisesRegex(ValueError, '非空'):
                m.deploy_node(client, '3389', dict(files=[], manifest={}, spec={}))
            mkdirs.assert_not_called(); sftp.put.assert_not_called()

    def test_remote_probe_hash_launch_python38_and_nohup(self):
        m.local_modules()
        client = MagicMock(); codes = []
        replies = [dict(python=[3, 10, 12], cores=96, disk_free=10**13, fluent_executable=True, existing=[]),
                   dict(files=0, remote_files=1, sha256='PASS'), dict(pid=1234, nohup=True)]
        def remote(_client, code):
            ast.parse(code, feature_version=(3, 8)); codes.append(code)
            return json.dumps(replies[len(codes)-1])
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'FLUENT', Path(temp)), \
             patch.object(m, 'remote_python', side_effect=remote), \
             patch.object(m.reuse.deploy, 'mkdirs'), patch.object(m.reuse.deploy, 'execute', return_value='CHECKED'):
            (Path(temp)/'results_analysis').mkdir()
            result = m.deploy_node(client, '6001', dict(files=[], manifest={}, spec=dict(cases=90, workers=[dict(nproc=56)], reserve_cores=6)))
        self.assertEqual(result['nproc'], 56)
        self.assertEqual(result['reserve_cores'], 6)
        self.assertTrue(result['watchdog']['nohup'])
        self.assertIn('close_fds=True', codes[-1])
        self.assertIn('start_new_session=True', codes[-1])
        self.assertIn("env.pop('MA37B_SSH_PASSWORD',None)", codes[-1])

    def test_single_node_resume_preserves_other_launch_record(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'FLUENT', Path(temp)), \
             patch.object(m, 'connection', return_value=Mock()), \
             patch.object(m.reuse, 'specialize', return_value=lambda root: {'6001': {}}), \
             patch.object(m, 'deploy_node', return_value=dict(node='6001', nproc=46, status='WATCHDOG_ARMED')):
            path = Path(temp)/'results_analysis/server_launch_summary.json'
            m.save(path, dict(nodes=[dict(node='3389', expected_cases=360)]))
            m.remote_action('fluent-deploy', ['6001'], 'transient-fixture')
            nodes = {v['node']: v for v in m.read(path)['nodes']}
            self.assertEqual(nodes['3389']['expected_cases'], 360)
            self.assertEqual(nodes['6001']['nproc'], 46)

    def test_document_vnote_and_stage3_unchanged_contract(self):
        from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import lint_vnote
        self.assertEqual(lint_vnote((m.PROJECT/'docs/ma37b_rt_morph_doe_61.md').read_text(encoding='utf-8')), {'status': 'PASSED'})
        stage3 = (m.PROJECT/'matlab/rt_base_opt/rt_metrics.m').read_text(encoding='utf-8')
        self.assertIn('r.roll_t90_s/4-1', stage3)
        replay = (m.PROJECT/'matlab/rt_base_opt/rt_backsubstitution_eval.m').read_text(encoding='utf-8')
        self.assertIn("strcmp(stage,'stage_b') && s==2 && data.mach(k)==12", replay)
        self.assertIn('r.roll_t90_s/4.5-1', replay)

    def test_merge_readonly_reference_and_480_unique_indices(self):
        m.local_modules()
        fit, valid = m.select_fluent()
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'FLUENT', Path(temp)/'new'), \
             patch.object(m, 'NATIVE', Path(temp)/'native'):
            m.save(m.FLUENT/'cases_manifest.json', dict(cases=case_fixture()))
            m.save(m.FLUENT/'node_split_manifest.json', m.split_manifest(case_fixture()))
            def rows(ids, cases):
                result = []
                for sid in ids:
                    for ma, _, _ in m.reuse.FLIGHTS:
                        for state in (range(6) if cases else range(1)):
                            r = dict(geometry_id=sid, sample_use='拟合' if sid in fit or sid == 61 else '独立验证', mach=ma, value=.123, status='MONITOR_CONVERGED')
                            if cases:
                                r.update(index=len(result)+1, case_id='MA37B_Fluent_%d_%s_%d' % (sid, ma, state))
                            result.append(r)
                return result
            for suffix, cases in (('_coefficients.csv', True), ('_model_coefficients.csv', False)):
                m.p.write_csv(m.NATIVE/'results_analysis'/(m.NATIVE.name+'_'+m.reuse.SCOPE+suffix), rows([61], cases))
            original = {p: p.read_bytes() for p in m.NATIVE.rglob('*.csv')}
            def merge(root):
                for suffix, cases in (('_coefficients.csv', True), ('_model_coefficients.csv', False)):
                    m.p.write_csv(root/'results_analysis'/(root.name+'_'+m.reuse.SCOPE+suffix), rows(fit+valid, cases))
                return dict(status='ALL_CASES_SAVED')
            with patch.object(m.reuse, 'specialize', return_value=merge):
                summary = m.merge_fluent()
            self.assertEqual(summary['total_cases'], 480)
            self.assertEqual(summary['cases'], 480)
            self.assertEqual(summary['counts'], {'MONITOR_CONVERGED': 480})
            table = m.csv_rows(m.FLUENT/'results_analysis'/(m.FLUENT.name+'_'+m.reuse.SCOPE+'_coefficients.csv'))
            self.assertEqual([int(r['index']) for r in table], list(range(1, 481)))
            self.assertEqual(len({r['case_id'] for r in table}), 480)
            self.assertEqual(sum(r['geometry_id'] == '0' for r in table), 30)
            self.assertTrue(all(r[k] == '0.0' for r in table if r['geometry_id'] == '0' for k in m.PARAMETERS))
            self.assertEqual(original, {p: p.read_bytes() for p in m.NATIVE.rglob('*.csv')})

    def test_real_three_node_merge_and_reference_counts(self):
        m.local_modules(); fit, _ = m.select_fluent(); cases = case_fixture()
        heights = {ma: h for ma, h, _ in m.reuse.FLIGHTS}
        for i, c in enumerate(cases, 1):
            state = c['state']
            c.update(index=i, sample_use='拟合' if c['geometry_id'] in fit else '独立验证',
                height_km=heights[c['mach']], alpha_ref_deg=2., alpha_deg=7. if state == 'ALPHA_p5' else 2.,
                beta_deg=5. if state == 'BETA_p5' else 0., delta_e_deg=15. if state == 'DE_p15' else 0.,
                delta_a_deg=10. if state == 'DA_p10' else 0., delta_r_deg=15. if state == 'DR_p15' else 0.,
                q_pa=100., sref_m2=20., cref_m=4., bref_m=5., mass_kg=35665., load_factor=1.,
                lhead_mm=0., hbody_mm=0., wbody_mm=0., flow_type='fixture', solver_profile='fixture',
                status='MONITOR_CONVERGED', iteration=800, max_scaled_residual=1e-5, max_coefficient_range=1e-5)
            for load, comp, scale in zip(m.reuse.deploy.LOADS, m.reuse.deploy.COMPONENTS, (2000, 2000, 2000, 10000, 8000, 10000)):
                c[comp] = .1+i*1e-6; c[load] = c[comp]*scale
        cases[0].update(status='ITERATION_LIMIT_SAVED', iteration=3000)
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'FLUENT', Path(temp)/'new'), \
             patch.object(m, 'NATIVE', Path(temp)/'native'):
            split = m.split_manifest(cases)
            m.save(m.FLUENT/'cases_manifest.json', dict(cases=cases))
            m.save(m.FLUENT/'node_split_manifest.json', split)
            case_name = m.FLUENT.name+'_'+m.reuse.SCOPE+'_coefficients.csv'
            for node, spec in split['nodes'].items():
                ids = {cid for w in spec['workers'] for cid in w['case_ids']}
                m.p.write_csv(m.FLUENT/'results_analysis'/('node_'+node)/case_name, [c for c in cases if c['case_id'] in ids])
            base = [dict(c, geometry_id=61, case_id='MA37B_Fluent_61_'+c['case_id'], status='MONITOR_CONVERGED') for c in cases[:30]]
            prefix = m.NATIVE.name+'_'+m.reuse.SCOPE
            m.p.write_csv(m.NATIVE/'results_analysis'/(prefix+'_coefficients.csv'), base)
            models = []
            for ma, _, _ in m.reuse.FLIGHTS:
                row = {k: base[0][k] for k in ('geometry_id', 'sample_use', 'lhead_mm', 'hbody_mm', 'wbody_mm', 'height_km',
                    'alpha_ref_deg', 'flow_type', 'mass_kg', 'load_factor', 'solver_profile')}
                row.update(mach=ma, complete_six_states=True, strict_same_fmg_init=True, no_fmg_states='', CX0=.1, CZ0=.1, Cm0=.1)
                row.update({s+'_status': 'MONITOR_CONVERGED' for s in m.reuse.deploy.STATES_ORDER})
                row.update({comp+'_'+kind+'_per_rad': .1 for _, kind, comps in m.reuse.deploy.DERIVATIVES.values() for comp in comps})
                models.append(row)
            m.p.write_csv(m.NATIVE/'results_analysis'/(prefix+'_model_coefficients.csv'), models)
            original = {p: p.read_bytes() for p in m.NATIVE.rglob('*.csv')}
            summary = m.merge_fluent()
            self.assertEqual(summary['cases_by_node'], {'3389': 270, '6001': 90, '6002': 90})
            self.assertEqual(summary['counts'], {'MONITOR_CONVERGED': 479, 'ITERATION_LIMIT_SAVED': 1})
            self.assertEqual((summary['total_cases'], summary['model_groups'], summary['complete_six_state_sets']), (480, 80, 80))
            self.assertEqual(original, {p: p.read_bytes() for p in m.NATIVE.rglob('*.csv')})
            self.assertEqual(m.read(m.FLUENT/'results_analysis'/('fluent_'+m.reuse.SCOPE+'_summary.json')), summary)


if __name__ == '__main__':
    unittest.main()
