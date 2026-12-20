"""隔离回代入口离线校验；临时目录/mock，不调用求解器或网络。"""
import copy
import importlib.util
import contextlib
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE/'DOE_Calcu_process'))
import run_ma37b_rt_knee_backsubstitution as k
k.local_modules()


def fixture():
    cases, rows, models = [], [], []
    for ma, height, nz in k.p.FLIGHTS:
        group = {}
        for state, variant, alpha, beta, de, da, dr in k.package.STATES:
            case = dict(case_id='test_%g_%s' % (ma, state), index=len(cases)+1, state=state,
                geometry_id=61, mach=ma, height_km=height, load_factor=nz, alpha_deg=3.+alpha,
                alpha_ref_deg=3., beta_deg=beta, delta_e_deg=de, delta_a_deg=da, delta_r_deg=dr,
                mesh=variant+'/mesh.cas', q_pa=1000., sref_m2=20., cref_m=4., bref_m=5., mass_kg=32000.,
                moment_origin_basic_m=[8., 0., .2],
                lhead_mm=-529.2413116911972, hbody_mm=11.28417323822065, wbody_mm=-299.6594620526876)
            row = dict(case, status='ITERATION_LIMIT_SAVED' if state == 'DE_p15' else 'MONITOR_CONVERGED',
                       solver_profile='test_no_fmg' if state == 'DE_p15' else 'test')
            row.update(moment_ref_X_BASIC_m=8., moment_ref_Y_BASIC_m=0., moment_ref_Z_BASIC_m=.2)
            for i, (comp, load) in enumerate(zip(k.deploy.COMPONENTS, k.deploy.LOADS)):
                v = (i+1)*.01+math.radians(alpha+beta+de+da+dr)*.05
                row[comp] = v
                row[load] = v*20000*([1., 1., 1., 5., 4., 5.][i])
            cases.append(case)
            rows.append(row)
            group[state] = row
        ref = group['REF']
        model = dict(ref, complete_six_states='True')
        for state in k.deploy.REQUIRED_STATES:
            model[state+'_status'] = group[state]['status']
        for comp in ('CX', 'CZ', 'Cm'):
            model[comp+'0'] = ref[comp]
        for state, (angle, kind, comps) in k.deploy.DERIVATIVES.items():
            for comp in comps:
                model[comp+'_'+kind+'_per_rad'] = (group[state][comp]-ref[comp])/math.radians(group[state][angle]-ref[angle])
        models.append(model)
    return cases, rows, models


class KneeTests(unittest.TestCase):
    def test_dry_run_never_calls_external(self):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(k, 'candidate', return_value={}), patch.object(k, 'matlab') as matlab, \
             patch.object(k, 'server_connection') as ssh, patch.object(k, 'notes') as write:
            for stage in k.parser()._actions[1].choices:
                self.assertEqual(k.main([stage]), 0)
            matlab.assert_not_called()
            ssh.assert_not_called()
            write.assert_not_called()

    def test_invalid_resource_arguments(self):
        for flags in (['--workers', '0'], ['--workers', '9'], ['--timeout', 'nan'], ['--timeout', '-1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                k.main(['check', *flags])

    def test_geometry_groups_and_isolation(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(k, 'ROOT', Path(temp)):
            zero, delta = k.shapes(), k.shapes(True)
            self.assertEqual(zero[61]['id'], 61)
            self.assertEqual({s['variant'] for s in [*zero, *delta]}, {'Zero', 'De_m15', 'De_p15', 'Da_p10', 'Dr_p15'})
            for s in [*zero, *delta]:
                self.assertTrue(s['folder'].is_relative_to(Path(temp)))
                self.assertEqual(s['values']['L_rudder_deg'], s['delta_r'])
                self.assertEqual(s['values']['R_rudder_deg'], s['delta_r'])
                self.assertTrue(all(v == 0 for name, v in s['values'].items() if name not in
                    {'Lhead', 'Hbody', 'Wbody', 'Elev_deg', 'L_aileron_deg', 'R_aileron_deg', 'L_rudder_deg', 'R_rudder_deg'}))

    def test_scoped_reuse_restores_globals_on_failure(self):
        original = (k.p.ROOT, k.p.shapes, k.package.build_plan)
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with k.isolated():
                self.assertEqual(k.p.ROOT, k.ROOT)
                raise RuntimeError('test')
        self.assertEqual(original, (k.p.ROOT, k.p.shapes, k.package.build_plan))

    def test_30_cases_and_three_balanced_queues(self):
        cases, _, _ = fixture()
        split = k.split_manifest(cases)['nodes']['3389']
        self.assertEqual([w['nproc'] for w in split['workers']], [64]*3)
        self.assertEqual([len(w['case_ids']) for w in split['workers']], [10]*3)
        for worker in split['workers']:
            for ma, _, _ in k.p.FLIGHTS:
                self.assertEqual(sum(c['mach'] == ma and c['case_id'] in worker['case_ids'] for c in cases), 2)
        self.assertEqual(split['reserve_cores'], 16)
        self.assertEqual(split['remote_root'], k.REMOTE)

    def test_missing_and_duplicate_cases_rejected(self):
        cases, _, _ = fixture()
        for bad in (cases[:-1], cases[:-1]+[cases[0]]):
            with self.assertRaises(ValueError):
                k.split_manifest(bad)

    def test_stage_b_saved_limit_and_no_fmg_allowed(self):
        cases, rows, models = fixture()
        self.assertTrue(k.validate_models(models, rows, cases))

    def test_stage_b_invalid_inputs_rejected(self):
        cases, rows, models = fixture()
        for key, value in (('mass_kg', 1.), ('mach', 12.), ('delta_r_deg', -15.), ('status', 'RUNNING'),
                           ('CX', float('nan')), ('FX_FRD_N', 0.)):
            bad = copy.deepcopy(rows)
            bad[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                k.validate_models(models, bad, cases)

    def test_stage_b_model_validation(self):
        cases, rows, models = fixture()
        for key, value in (('CX_dr_per_rad', float('nan')), ('Cm0', 100.), ('complete_six_states', 'False'),
                           ('mass_kg', 1.), ('REF_status', 'FAILED')):
            bad = copy.deepcopy(models)
            bad[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                k.validate_models(bad, rows, cases)
        for bad in (models[:-1], models[:-1]+[models[0]]):
            with self.assertRaises(ValueError):
                k.validate_models(bad, rows, cases)

    def test_stage_b_profiles_must_match(self):
        cases, rows, models = fixture()
        rows[1]['solver_profile'] = 'different_physics'
        with self.assertRaises(ValueError):
            k.validate_models(models, rows, cases)

    def test_remote_nonempty_stops_before_writes(self):
        client = MagicMock()
        client.open_sftp.return_value.__enter__.return_value.listdir.return_value = ['existing']
        with patch.object(k, 'upload_plan', return_value=['test']), patch.object(k.deploy, 'execute') as execute:
            with self.assertRaisesRegex(ValueError, '非空'):
                k.server_upload(client)
            execute.assert_not_called()

    def test_secret_removed_from_environment(self):
        client = MagicMock()
        fake = MagicMock()
        fake.SSHClient.return_value = client
        with patch.dict(sys.modules, paramiko=fake), patch.dict(os.environ, MA37B_SSH_PASSWORD='ephemeral_fixture_secret'), \
             tempfile.TemporaryDirectory() as temp:
            self.assertIs(k.server_connection(), client)
            self.assertNotIn('MA37B_SSH_PASSWORD', os.environ)
            self.assertEqual(client.connect.call_args.kwargs['password'], 'ephemeral_fixture_secret')
            self.assertEqual(list(Path(temp).iterdir()), [])
            fake.RejectPolicy.assert_called_once()

    def test_remote_python_scripts_compile_without_network(self):
        client = MagicMock()
        def fake_remote(_client, code):
            compile(code, 'remote_script', 'exec')
            return '{"nohup_pid":123}' if 'Popen' in code else '{"states":{},"processes":"","tails":{}}'
        with tempfile.TemporaryDirectory() as temp, patch.object(k, 'OUTPUT', Path(temp)), \
             patch.object(k, 'notes'), patch.object(k, 'remote_python', side_effect=fake_remote):
            k.save(Path(temp)/'results_analysis/server_upload.json', dict(status='VERIFIED'))
            k.server_launch(client)
            result = k.server_status(client)
            self.assertEqual(result['status'], 'WATCHDOG_STATE_PENDING')
            self.assertEqual(result['launch']['nohup_pid'], 123)
            self.assertIn('--reserve-cores', k.remote_python.call_args_list[0].args[1])

    def test_portable_runner_and_cpu_guard_unchanged(self):
        import watch_and_launch_fluent as watchdog
        with k.isolated():
            source = k.package.portable_runner()
            self.assertIn(k.FLUENT.name, source)
            compile(source, 'run_fluent_batch.py', 'exec')
        self.assertFalse(watchdog.eligible(40, 40, 50, total_cores=128, worker_nproc=64, reserve_cores=16))
        self.assertTrue(watchdog.eligible(20, 20, 50, total_cores=256, worker_nproc=64, reserve_cores=16))

    def test_native_plan_and_all_30_journals_check_offline(self):
        points = []
        for ma, height, nz in k.p.FLIGHTS:
            atm = k.p.atmosphere(height*1000)
            points.append(dict(shape_id=61, mach=ma, height_km=height, load_factor=nz, alpha_ref_deg=3.,
                q_pa=.5*atm['density_kg_m3']*(ma*atm['speed_of_sound_m_s'])**2,
                sref=20., cref=4., bref=5., cg_basic_m=[8., 0., .2], bare_mass_kg=28000., total_mass_kg=32000.))
        with tempfile.TemporaryDirectory() as temp, k.isolated():
            root = Path(temp)
            cases, geometries = k.package.build_plan(points)
            self.assertEqual(len(cases), 30)
            self.assertEqual(len(geometries), 4)
            self.assertTrue(all(c['sample_use'] == '独立验证' for c in cases))
            script = root/'run_fluent_batch.py'
            script.write_text(k.package.portable_runner(), encoding='utf-8')
            k.save(root/'cases_manifest.json', dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases))
            (root/'fluent_case.jou.in').write_bytes((k.HERE/'ma37b_fluent_multimach.jou.in').read_bytes())
            for g in geometries:
                mesh = root/g['mesh']
                mesh.parent.mkdir(parents=True, exist_ok=True)
                mesh.write_text('mock mesh; offline path check only', encoding='ascii')
            spec = importlib.util.spec_from_file_location('knee_offline_runner', script)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with patch.object(module.subprocess, 'Popen', side_effect=AssertionError('solver forbidden')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(['--all-mach', '--check']), 0)
            for c in cases:
                self.assertEqual(module.mesh_path(c).parent.name, dict((s[0], s[1]) for s in k.package.STATES)[c['state']])

    def test_exact_csv_schema_reused(self):
        source = k.specialize(k.p.finish_coefficients, [('len(result)!=305', 'len(result)!=5'),
            ('应为305组模型系数', '应为5组模型系数')])
        self.assertEqual(source.__name__, 'finish_coefficients')
        with self.assertRaises(ValueError):
            k.specialize(k.p.finish_coefficients, [('missing token', 'replacement')])

    def test_notes_use_current_stage_and_actual_products(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(k, 'ROOT', Path(temp)/'native'), \
             patch.object(k, 'FLUENT', Path(temp)/'fluent'), patch.object(k, 'OUTPUT', Path(temp)/'output'):
            k.save(k.ROOT/'results_analysis/geometry_summary.json', dict(status='PASS', surfaces=5))
            k.save(k.OUTPUT/'results_analysis/stage_a_summary.json', dict(status='COMPLETED'))
            (k.ROOT/'results_analysis'/k.COEFFICIENT_CSV).write_text('fixture', encoding='utf-8')
            k.notes('LAUNCHED')
            self.assertIn('已验收表面5/5', (k.OUTPUT/'任务说明.txt').read_text(encoding='utf-8'))
            description = (k.OUTPUT/'results_analysis/文件说明.txt').read_text(encoding='utf-8')
            self.assertIn('stage_a_summary.json', description)
            self.assertNotIn('stage_a_closed_loop.csv', description)


if __name__ == '__main__':
    unittest.main()
