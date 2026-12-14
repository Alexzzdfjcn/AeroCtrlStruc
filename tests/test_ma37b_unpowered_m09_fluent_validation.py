import copy
from contextlib import contextmanager, nullcontext
import importlib.util
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from DOE_Calcu_process import prepare_ma37b_unpowered_m09_fluent_validation as prep


class UnpoweredValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.alpha, cls.atmosphere, cls.recommendation = prep.load_inputs()

    def plan(self):
        return prep.build_plan(self.alpha, self.atmosphere)

    @contextmanager
    def package(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            cases, geometries = self.plan()
            prep.write_server_package(output)
            prep.write_json(output/'cases_manifest.json', dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases))
            for item in geometries:
                path = output/item['mesh']
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('synthetic mesh, Python --check only', encoding='ascii')
            spec = importlib.util.spec_from_file_location('unpowered_fixture', output/'run_fluent_batch.py')
            batch = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(batch)
            yield output, cases, geometries, batch

    def test_exact_24_12_8_design_and_full_precision(self):
        cases, geometries = self.plan()
        self.assertEqual([sum(c['batch'] == b for c in cases) for b in (1, 2)], [12, 12])
        self.assertEqual([sum(c['geometry_id'] == sid for c in cases) for sid in (0, 9)], [8, 16])
        self.assertEqual(len({c['case_id'] for c in cases}), 24)
        self.assertEqual(len({c['mesh'] for c in cases}), 8)
        self.assertEqual([sum(g['surface_action'] == action for g in geometries)
                          for action in (prep.REUSE_EXTERNAL, prep.REUSE_SURFACE, prep.NEW_SURFACE)], [2, 4, 2])
        expected = [(9, 4., 'ALPHA_m2', 'Zero', -2., 0.),
                    (9, 4., 'ALPHA_m2_DE_m15', 'De_m15', -2., -15.),
                    (9, 1.4, 'ALPHA_p2', 'Zero', 2., 0.),
                    (9, 1.4, 'ALPHA_p2_DE_m15', 'De_m15', 2., -15.),
                    (0, 4., 'ALPHA_m2', 'Zero', -2., 0.),
                    (0, 4., 'ALPHA_m2_DE_m20', 'De_m20', -2., -20.),
                    (0, 4., 'DE_m10', 'De_m10', 0., -10.),
                    (0, 4., 'DE_m20', 'De_m20', 0., -20.),
                    (0, 4., 'ALPHA_p2', 'Zero', 2., 0.),
                    (0, 4., 'ALPHA_p2_DE_m20', 'De_m20', 2., -20.),
                    (0, 1.4, 'DE_m20', 'De_m20', 0., -20.),
                    (0, 1.4, 'ALPHA_p2_DE_m15', 'De_m15', 2., -15.)]
        self.assertEqual([(c['geometry_id'], c['mach'], c['state'], c['variant'],
                           c['delta_alpha_deg'], c['delta_e_deg']) for c in cases[12:]], expected)
        for c in cases:
            p = next(p for p in self.alpha[c['geometry_id']] if p['mach'] == c['mach'])
            self.assertEqual(c['alpha_ref_deg'], p['alpha_deg'])
            self.assertEqual(c['moment_origin_basic_m'], p['cg_m'])
            self.assertEqual([c[k] for k in ('sref_m2', 'cref_m', 'bref_m')], [p[k] for k in ('sref', 'cref', 'bref')])
            self.assertEqual(c['mass_kg'], prep.MASS)
            for key in prep.ATMOSPHERE:
                self.assertEqual(c[key], self.atmosphere[c['mach']][key])
        p = next(c for c in cases if c['geometry_id'] == 9 and c['mach'] == 4.)
        self.assertLess(p['alpha_ref_deg']-2., 10.5588738417758)
        self.assertGreater(p['alpha_ref_deg'], 11.3640106010135)
        self.assertLess(-15., -13.7686436436376)

    def test_changed_mass_atmosphere_or_reference_is_rejected(self):
        for key in ('mass_kg', 'rho', 'sound_speed', 'q_kpa', 'height_km', 'load_factor'):
            with self.subTest(key=key):
                alpha = copy.deepcopy(self.alpha)
                next(p for p in alpha[9] if p['mach'] == 1.4)[key] += 1.
                with self.assertRaises(ValueError):
                    prep.build_plan(alpha, self.atmosphere)

    def test_12_actual_read_only_records_and_no_fmg_replacement(self):
        with patch.object(prep.subprocess, 'run', side_effect=AssertionError('禁止外部程序')), \
             patch.object(prep.subprocess, 'Popen', side_effect=AssertionError('禁止外部程序')):
            rows = prep.verify_reused_baseline(self.alpha, self.atmosphere)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({(r['mach'], r['state']) for r in rows}), 12)
        self.assertTrue(all(r['status'] == 'MONITOR_CONVERGED' for r in rows))
        self.assertEqual(sum(r['evidence'] == 'NATIVE_MONITOR_METADATA_LOG_AND_CSV' for r in rows), 3)
        replacement = next(r for r in rows if r['mach'] == 1.4 and r['state'] == 'ALPHA_p5')
        self.assertIn('关闭FMG', replacement['replacement_note'])
        self.assertEqual(replacement['iteration'], 1506)
        self.assertTrue(replacement['solver_profile'].endswith('_no_fmg'))
        self.assertEqual(Path(replacement['source_package']), prep.MORPH_FLUENT)

    def test_baseline_wrong_angles_reference_status_or_coefficients_rejected(self):
        rows = prep.verify_reused_baseline(self.alpha, self.atmosphere)
        row = next(r for r in rows if r['mach'] == 4. and r['state'] == 'REF')
        manifest = prep.read_json(prep.BASE_FLUENT/'cases_manifest.json')['cases']
        case = next(c for c in manifest if c['case_id'] == row['source_case_id'])
        original = next(r for r in prep.read_csv(Path(row['source_csv'])) if r['case_id'] == case['case_id'])
        expected = prep.make_case(self.alpha, self.atmosphere, 0, 4., 'REF', 0, 1)
        for key, value in (('alpha_deg', '0'), ('delta_e_deg', '2'), ('sref_m2', '1'),
                           ('moment_ref_Z_BASIC_m', '100'), ('status', 'ITERATION_LIMIT_SAVED'),
                           ('Cm', '1e9'), ('max_coefficient_range', 'nan')):
            with self.subTest(key=key):
                bad = dict(original, **{key: value})
                with self.assertRaises(ValueError):
                    prep.verify_baseline_record(bad, case, expected, Path(row['source_run_directory']))

    def assert_journal(self, journal, case, batch):
        self.assertNotRegex(journal, r'@[A-Z_0-9]+@')
        self.assertIn(f'; {case["case_id"]} Ma={case["mach"]:g}.', journal)
        self.assertEqual(journal.count('/mesh/scale 0.001 0.001 0.001'), 1)
        self.assertIn('/file/read-case "input_mesh.cas"', journal)
        boundary = next(line for line in journal.splitlines() if line.startswith('/define/boundary-conditions/set/pressure-far-field'))
        for name, key in (('gauge-pressure', 'pressure_pa'), ('mach-number', 'mach'), ('temperature', 'temperature_k')):
            value = float(re.search(name+r' no (\S+)', boundary)[1])
            self.assertAlmostEqual(value, case[key], delta=abs(case[key])*1e-14)
        direction = [float(re.search(axis+r' no (\S+)', boundary)[1]) for axis in ('ni', 'nj', 'nk')]
        for value, actual in zip(direction, case['flow_direction_basic']):
            self.assertAlmostEqual(value, actual, places=14)
        self.assertAlmostEqual(math.degrees(math.atan2(direction[2], direction[0])), case['alpha_deg'], places=12)
        self.assertAlmostEqual(-math.degrees(math.asin(direction[1])), case['beta_deg'], places=12)
        for label, key in (('area', 'sref_m2'), ('length', 'cref_m'), ('density', 'density_kg_m3'),
                           ('velocity', 'velocity_m_s'), ('pressure', 'pressure_pa'), ('temperature', 'temperature_k')):
            self.assertAlmostEqual(float(re.search(r'/report/reference-values/'+label+r' (\S+)', journal)[1]),
                                   case[key], delta=abs(case[key])*1e-14)
        centers = re.findall(r'mom-center (\S+) (\S+) (\S+) scaled\? no', journal)
        self.assertEqual(len(centers), 3)
        for center in centers:
            for value, actual in zip(center, case['moment_origin_basic_m']):
                self.assertAlmostEqual(float(value), actual, places=13)
        for axis in ('force-vector -1 0 0', 'force-vector 0 1 0', 'force-vector 0 0 -1',
                     'mom-axis -1 0 0', 'mom-axis 0 1 0', 'mom-axis 0 0 -1'):
            self.assertIn(axis, journal)
        force = case['q_pa']*case['sref_m2']
        self.assertEqual(batch.coeff_scales(case), (force, force, force, force*case['bref_m'], force*case['cref_m'], force*case['bref_m']))
        self.assertIn('flow-type . "'+case['flow_type']+'"', journal)
        self.assertEqual('/solve/set/high-speed-numerics/enable? yes' in journal, case['mach'] == 4.)
        self.assertIn('/solve/iterate 3000', journal)
        self.assertIn('(fmg-init/enable? . #t)', journal)

    def test_packaged_runner_and_sequence_real_python_check_24_journals(self):
        with self.package() as (output, cases, _, batch):
            commands = [('run_fluent_batch.py', '--all-mach', '--check'), ('run_validation_sequence.py', '--check')]
            for command in commands:
                result = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(output/command[0]), *command[1:],
                                         '-n', '128', '--iterations', '3000', '--tol', '1e-4'],
                                        cwd=output, capture_output=True, text=True, encoding='utf-8', timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout+'\n'+result.stderr)
                self.assertIn('24 工况，8 份独立网格', result.stdout)
            self.assertEqual(len(list((output/'prepared_journals').rglob('run.jou'))), 24)
            self.assertEqual(len({batch.case_directory(c) for c in cases}), 24)
            for case in cases:
                relative = Path(case['morph_case'])/case['variant']/batch.flight_tag(case)/case['state']
                self.assertEqual(batch.case_directory(case), output/relative)
                self.assertFalse((output/relative).exists())
                self.assert_journal((output/'prepared_journals'/relative/'run.jou').read_text(encoding='utf-8'), case, batch)
            self.assertEqual(batch.PROJECT, prep.OUTPUT.name)
            self.assertEqual(tuple(batch.DERIVATIVES), ('ALPHA_p5', 'BETA_p5', 'DE_p15', 'DE_m15', 'DA_p10'))
            for bad in ('../elsewhere.cas', 'M00_ref/De_m20/wrong.cas', 'M09_p40_2500_p30/Zero/../../wrong.cas'):
                with self.assertRaises(ValueError):
                    batch.mesh_path(dict(cases[0], mesh=bad))
            with self.assertRaises(ValueError):
                prep.portable_runner((output/'run_fluent_batch.py').read_text(encoding='utf-8'))

    def test_extract_only_keeps_all_local_six_components_and_only_standard_secants(self):
        with self.package() as (output, cases, _, batch):
            for case in cases:
                work = batch.case_directory(case)
                work.mkdir(parents=True)
                for kind in ('cas', 'dat'):
                    (work/f'solution.{kind}').write_bytes(b'(0 "synthetic Fluent Legacy header")\n'+b' '*600)
                a, de = math.radians(case['delta_alpha_deg']), math.radians(case['delta_e_deg'])
                slope = .5 if de >= 0 else -.25
                values = [.1+.2*a, .01, -.3-.4*a, .02, .03+.6*a+slope*de, .04]
                if case['state'] not in prep.STANDARD:
                    values = [v+100. for v in values]
                loads = [v*s for v, s in zip(values, batch.coeff_scales(case))]
                header = '"Iteration" '+ ' '.join('"'+name+'"' for name in batch.REPORTS)+'\n'
                (work/batch.REPORT).write_text(header+''.join(str(i)+' '+' '.join(map(repr, loads))+'\n' for i in range(801, 1001)), encoding='utf-8')
                (work/'fluent.trn').write_text('MA37B_SAVE_DONE\n', encoding='ascii')
                prep.write_json(work/batch.RESULT, dict(case=case, status='MONITOR_CONVERGED', exit_code=0,
                    iteration=1000, max_coefficient_range=0., settings=dict(window=200, solver_profile='fixture')))
            with patch.object(batch.subprocess, 'Popen', side_effect=AssertionError('禁止Fluent')):
                self.assertEqual(batch.main(['--extract-only']), 0)
            raw = prep.read_csv(next((output/'results_analysis').glob('*_coefficients.csv')))
            models = prep.read_csv(next((output/'results_analysis').glob('*_model_coefficients.csv')))
            self.assertEqual(len(raw), 24)
            self.assertEqual(len(models), 2)
            for row in raw:
                self.assertEqual(row['status'], 'MONITOR_CONVERGED')
                self.assertTrue(all(math.isfinite(float(row[c])) for c in batch.COMPONENTS))
                if row['state'] not in prep.STANDARD:
                    self.assertGreater(float(row['Cm']), 90.)
            for row in models:
                self.assertEqual(row['geometry_id'], '9')
                self.assertEqual(row['complete_five_states'], 'True')
                self.assertAlmostEqual(float(row['Cm_alpha_per_rad']), .6)
                self.assertAlmostEqual(float(row['Cm_delta_e_per_rad']), .5)
                self.assertAlmostEqual(float(row['Cm_delta_e_negative_per_rad']), -.25)
            self.assertFalse(any('m20_per_rad' in key or 'm10_per_rad' in key for key in models[0]))

    def fake_screening(self, summary):
        def native(*args, **kwargs):
            summary['external_calls']['Sculptor'] += 1
            return object()
        hinges = {'5_8': dict(shared_edges=3, shared_boundary_nodes=4, shared_node_step_m=0.)}
        return SimpleNamespace(ZERO=Path('zero'), read_native_msh=Mock(return_value=object()),
            native_geometry=Mock(side_effect=native), load_fields=Mock(return_value=object()),
            surface_check=Mock(return_value=dict(status='PASS')),
            field_check=Mock(return_value=dict(status='PASS')),
            oriented_area_check=Mock(return_value=dict(status='PASS', nonpositive_oriented_triangles=0, minimum_oriented_area_m2=1e-5)),
            hinge_check=Mock(return_value=hinges))

    def test_run_surfaces_two_strict_checks_and_each_failure_blocks_pointwise(self):
        _, geometries = self.plan()
        for failed in (None, 'surface', 'field', 'area_status', 'negative_area', 'zero_area', 'hinge'):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as directory:
                summary = dict(external_calls=dict(Sculptor=0, Pointwise=0))
                screen = self.fake_screening(summary)
                if failed in ('surface', 'field'):
                    getattr(screen, 'surface_check' if failed == 'surface' else 'field_check').return_value = dict(status='FAIL')
                elif failed in ('area_status', 'negative_area', 'zero_area'):
                    screen.oriented_area_check.return_value = dict(status='FAIL' if failed == 'area_status' else 'PASS',
                        nonpositive_oriented_triangles=1 if failed == 'negative_area' else 0,
                        minimum_oriented_area_m2=0. if failed == 'zero_area' else -1. if failed == 'negative_area' else 1.)
                elif failed == 'hinge':
                    screen.hinge_check.return_value = {'5_8': dict(shared_edges=0, shared_boundary_nodes=0, shared_node_step_m=None)}
                with patch.object(prep, 'screening_workspace', return_value=nullcontext(screen)), \
                     patch.object(prep, 'prepare_external_meshes') as pointwise, patch.object(prep.subprocess, 'run') as check:
                    if failed:
                        with self.assertRaises(ValueError):
                            prep.run_local_pipeline(Path(directory), geometries, Path('mock-tclsh'), summary)
                        pointwise.assert_not_called()
                        check.assert_not_called()
                    else:
                        prep.run_local_pipeline(Path(directory), geometries, Path('mock-tclsh'), summary)
                        self.assertEqual(summary['external_calls']['Sculptor'], 2)
                        self.assertEqual([c.kwargs['delta_e'] for c in screen.native_geometry.call_args_list], [-10., -20.])
                        pointwise.assert_called_once()
                        self.assertIn('--check', check.call_args.args[0])
                        self.assertNotIn('--run', check.call_args.args[0])
                        self.assertEqual(summary['server_input_check'], 'PASSED')

    def test_run_pointwise_six_new_two_reused_and_failure_stops(self):
        for failure in (False, True):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                _, geometries = self.plan()
                for item in geometries:
                    surface = output/item['surface_mesh']
                    surface.parent.mkdir(parents=True, exist_ok=True)
                    surface.write_text('fixture')
                    (output/item['pointwise_log']).parent.mkdir(exist_ok=True)
                    if item['surface_action'] == prep.REUSE_EXTERNAL:
                        (output/item['mesh']).write_text('existing')
                        (output/item['pointwise_log']).write_text('existing log')
                def pointwise(command, **kwargs):
                    if failure:
                        raise subprocess.CalledProcessError(1, command)
                    Path(command[-1]).write_text('generated')
                summary = dict(external_calls=dict(Pointwise=0))
                with patch.object(prep.subprocess, 'run', side_effect=pointwise) as run, \
                     patch.object(prep.mesher, 'pointwise_env', return_value={}), \
                     patch.object(prep.mesher, 'validate_mesh', return_value=dict(cells=100, prisms=20)) as validate:
                    if failure:
                        with self.assertRaises(subprocess.CalledProcessError):
                            prep.prepare_external_meshes(output, geometries, Path('mock-tclsh'), summary)
                        self.assertEqual(run.call_count, 1)
                    else:
                        prep.prepare_external_meshes(output, geometries, Path('mock-tclsh'), summary)
                        self.assertEqual(run.call_count, 6)
                        self.assertEqual(validate.call_count, 8)
                        self.assertEqual(summary['external_calls']['Pointwise'], 6)
                        self.assertEqual(sum(r['status'] == 'READ_ONLY_REUSED' for r in summary['external_mesh_checks']), 2)
                    for item in geometries[:2]:
                        self.assertEqual((output/item['mesh']).read_text(), 'existing')
                        self.assertEqual((output/item['pointwise_log']).read_text(), 'existing log')

    def test_source_snapshot_detects_content_change_even_same_size_and_mtime(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root/'source.cas'
            file.write_bytes(b'abcd')
            with patch.object(prep, 'protected_roots', return_value=(root,)):
                before = prep.source_snapshot()
                stat = file.stat()
                file.write_bytes(b'efgh')
                os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                self.assertNotEqual(before, prep.source_snapshot())

    def test_locked_stat_only_snapshot_and_summary_detects_changes_or_deletion(self):
        import os
        original_open = Path.open
        for change in (None, 'size', 'mtime', 'deleted'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                history = Path(directory)/'history'
                history.mkdir()
                locked = history/'tsp4.0'
                locked.write_bytes(b'locked')
                stat = locked.stat()
                output = Path(directory)/prep.OUTPUT.name
                def locked_open(path, mode='r', *args, **kwargs):
                    if path == locked and mode == 'rb':
                        raise PermissionError(13, 'mock Windows exclusive lock', str(path))
                    return original_open(path, mode, *args, **kwargs)
                def change_source(*args):
                    if change == 'size':
                        locked.write_bytes(b'locked larger')
                    elif change == 'mtime':
                        os.utime(locked, ns=(stat.st_atime_ns, stat.st_mtime_ns+1000000))
                    elif change == 'deleted':
                        locked.unlink()
                with patch.object(Path, 'open', new=locked_open), \
                     patch.object(prep, 'protected_roots', return_value=(history,)), \
                     patch.object(prep, 'OUTPUT', output), patch.object(prep, 'stage_inputs', side_effect=change_source), \
                     patch.object(prep.subprocess, 'run', side_effect=AssertionError('禁止外部软件')), \
                     patch.object(prep.subprocess, 'Popen', side_effect=AssertionError('禁止外部软件')):
                    snapshot = prep.source_snapshot()
                    self.assertEqual(snapshot[str(locked)], (stat.st_size, stat.st_mtime_ns, 'LOCKED_STAT_ONLY'))
                    self.assertEqual(prep.main([]), int(change is not None))
                summary = prep.read_json(output/'results_analysis/analysis_summary.json')
                protection = summary['source_protection']
                self.assertEqual(protection['locked_stat_only_files'], 1)
                self.assertEqual(protection['locked_stat_only_paths'], [str(locked)])
                self.assertEqual(protection['changed_files'], int(change is not None))
                self.assertEqual(protection['status'], 'PASSED' if change is None else 'FAILED')
                self.assertEqual(summary['status'], 'INPUTS_PREPARED' if change is None else 'SOURCE_PROTECTION_FAILED')
                self.assertEqual(set(summary['external_calls'].values()), {0})

    def test_source_snapshot_other_open_errors_are_not_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'source.cas').write_bytes(b'source')
            with patch.object(prep, 'protected_roots', return_value=(root,)), \
                 patch.object(Path, 'open', side_effect=OSError(5, 'mock read failure')):
                with self.assertRaises(OSError):
                    prep.source_snapshot()

    def test_default_preparation_no_external_call_and_safe_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/prep.OUTPUT.name
            snapshot = {'source': (1, 2, b'fixture')}
            with patch.object(prep, 'OUTPUT', output), patch.object(prep, 'source_snapshot', return_value=snapshot), \
                 patch.object(prep.subprocess, 'run', side_effect=AssertionError('无参数不得调用外部程序')), \
                 patch.object(prep.subprocess, 'Popen', side_effect=AssertionError('无参数不得调用外部程序')):
                self.assertEqual(prep.main([]), 0)
                self.assertEqual(prep.main([]), 0)
            summary = prep.read_json(output/'results_analysis/analysis_summary.json')
            self.assertEqual(summary['status'], 'INPUTS_PREPARED')
            self.assertEqual(summary['new_cases'], 24)
            self.assertEqual(summary['reused_baseline_cases'], 12)
            self.assertEqual(summary['source_protection']['changed_files'], 0)
            self.assertEqual(set(summary['external_calls'].values()), {0})
            manifest = prep.read_json(output/'cases_manifest.json')
            self.assertEqual(len(manifest['cases']), 24)
            self.assertEqual(len(manifest['reused_baseline_cases']), 12)
            self.assertEqual(len(manifest['geometries']), 8)
            self.assertEqual(len(list((output/'prepared_journals').rglob('run.jou'))), 24)
            self.assertEqual((output/'运行说明.md').read_bytes(), prep.GUIDE.read_bytes())
            for item in manifest['geometries']:
                self.assertEqual((output/item['mesh']).is_file(), item['surface_action'] == prep.REUSE_EXTERNAL)
            (output/'M00_ref/De_m10/case_result.json').parent.mkdir(exist_ok=True)
            (output/'M00_ref/De_m10/case_result.json').write_text('{}')
            with patch.object(prep, 'OUTPUT', output), patch.object(prep, 'source_snapshot') as snapshot_mock:
                self.assertEqual(prep.main([]), 1)
                snapshot_mock.assert_not_called()

    def test_run_main_mocked_success_failure_and_protection_failure(self):
        for failure in (None, 'pipeline', 'native_runtime', 'source'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/prep.OUTPUT.name
                before = {'source': (1, 2, b'a')}
                after = {'source': (1, 2, b'b')} if failure == 'source' else before
                def local(output, geometries, tclsh, summary):
                    summary['external_calls'].update(Sculptor=2, Pointwise=6)
                    if failure == 'pipeline':
                        raise ValueError('mock failure')
                    if failure == 'native_runtime':
                        raise RuntimeError('mock native failure')
                    summary['server_input_check'] = 'PASSED'
                with patch.object(prep, 'OUTPUT', output), \
                     patch.object(prep, 'source_snapshot', side_effect=[before, after]), \
                     patch.object(prep, 'stage_inputs'), patch.object(prep, 'run_local_pipeline', side_effect=local), \
                     patch.object(prep.subprocess, 'run', side_effect=AssertionError('禁止真实外部软件')):
                    self.assertEqual(prep.main(['--run']), 0 if failure is None else 1)
                summary = prep.read_json(output/'results_analysis/analysis_summary.json')
                self.assertEqual(summary['status'], 'LOCAL_CHECK_PASSED' if failure is None else
                                 'SOURCE_PROTECTION_FAILED' if failure == 'source' else 'PREPARATION_FAILED')
                self.assertEqual(summary['source_protection']['changed_files'], int(failure == 'source'))

    def test_paths_source_overlap_and_copy_conflicts_rejected(self):
        with self.assertRaises(ValueError):
            prep.guard_output(prep.SCREEN/'forbidden')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                prep.package_path(root, '../outside.cas')
            source, target = root/'a.cas', root/'b.cas'
            source.write_text('source')
            target.write_text('keep')
            with self.assertRaises(FileExistsError):
                prep.copy_identical(source, target)
            self.assertEqual(target.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
