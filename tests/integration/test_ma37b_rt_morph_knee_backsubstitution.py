"""独立变构Knee回代：规模、节点归属、原生校验和隔离；不调用真实求解器。"""
import copy
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT/'DOE_Calcu_process'))
import run_ma37b_rt_morph_knee_backsubstitution as m


def plan():
    with m.isolated():
        points = []
        for r in m.adopted()[1]:
            ma, h, nz = next(f for f in m.FLIGHTS if f[0] == r['Mach'])
            atm = m.p.atmosphere(h*1000.)
            points.append(dict(shape_id=r['geometry_id'], mach=ma, height_km=h, load_factor=nz,
                alpha_ref_deg=8., q_pa=.5*atm['density_kg_m3']*(ma*atm['speed_of_sound_m_s'])**2,
                sref=100., cref=8., bref=14., total_mass_kg=35665.30723232659,
                bare_mass_kg=31665.30723232659, cg_basic_m=[17.4, 0., .3]))
        return m.package.build_plan(points)


def native_data(cases):
    rows, models = [], []
    for c in cases:
        row = dict(c, status='MONITOR_CONVERGED', solver_profile='test_profile', iteration=801,
                   max_scaled_residual=1e-4, max_coefficient_range=1e-5, min_courant=1., max_courant=100.)
        row.update(dict(zip(('moment_ref_X_BASIC_m', 'moment_ref_Y_BASIC_m', 'moment_ref_Z_BASIC_m'), c['moment_origin_basic_m'])))
        scale = c['q_pa']*c['sref_m2']
        scales = [scale]*3+[scale*c['bref_m'], scale*c['cref_m'], scale*c['bref_m']]
        for j, (comp, load, unit) in enumerate(zip(m.base.deploy.COMPONENTS, m.base.deploy.LOADS, scales)):
            value = .01*(j+1)+.001*math.radians(c['alpha_deg']+c['beta_deg']+c['delta_e_deg']+c['delta_a_deg']+c['delta_r_deg'])
            row[comp] = value
            row[load] = value*unit
        rows.append(row)
    for sid, ma in sorted({(c['geometry_id'], c['mach']) for c in cases}):
        group = {r['state']: r for r in rows if r['geometry_id'] == sid and r['mach'] == ma}
        ref = group['REF']
        model = dict(ref, complete_six_states=True)
        for state, moved in group.items():
            model[state+'_status'] = moved['status']
        for comp in ('CX', 'CZ', 'Cm'):
            model[comp+'0'] = ref[comp]
        for state, (angle, kind, comps) in m.base.deploy.DERIVATIVES.items():
            moved = group[state]
            for comp in comps:
                model[comp+'_'+kind+'_per_rad'] = (moved[comp]-ref[comp])/math.radians(moved[angle]-ref[angle])
        models.append(model)
    return rows, models


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.meshes = plan()
        cls.split = m.split_manifest(cls.cases)

    def test_exact_adopted_unrounded_inputs(self):
        value, rows = m.adopted()
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]['x_m']['m_wing_TW_deg'], 2.6403749428440797)
        self.assertEqual(rows[0]['weights'], value['strategies']['P_F_R_star_knee']['per_mach'][0]['weights'])
        with m.isolated():
            for s in m.shapes():
                row = next(r for r in rows if r['geometry_id'] == s['id'])
                for key in m.PARAMETERS:
                    self.assertEqual(s['values']['L_'+key], row['x_m'][key])
                    self.assertEqual(s['values']['R_'+key], row['x_m'][key])

    def test_60_cases_24_meshes_and_10_groups(self):
        self.assertEqual(len(self.cases), 60)
        self.assertEqual(len(self.meshes), 24)
        self.assertEqual(len({c['case_id'] for c in self.cases}), 60)
        self.assertEqual(len({(c['geometry_id'], c['mach']) for c in self.cases}), 10)

    def test_exact_complete_group_split(self):
        self.assertEqual([n['cases'] for n in self.split['nodes'].values()], [36, 12, 12])
        self.assertEqual([[w['nproc'] for w in n['workers']] for n in self.split['nodes'].values()], [[64, 64], [44], [36]])
        by_id = {c['case_id']: c for c in self.cases}
        owner = {}
        for node, spec in self.split['nodes'].items():
            self.assertEqual(len(spec['meshes']), 8)
            for w in spec['workers']:
                for cid in w['case_ids']:
                    c = by_id[cid]
                    group = (c['geometry_id'], c['mach'])
                    self.assertEqual(owner.setdefault(group, (node, w['worker'])), (node, w['worker']))

    def test_duplicate_or_broken_group_rejected(self):
        for bad in (self.cases[:-1], self.cases[:-1]+[self.cases[0]]):
            with self.assertRaises(ValueError):
                m.split_manifest(bad)

    def test_per_node_iteration_limit_cases(self):
        rows = [dict(c, status='ITERATION_LIMIT_SAVED', iteration=3000, max_scaled_residual=.01,
                     max_coefficient_range=.0002) for c in self.cases]
        result = m.iteration_limits(rows, self.split)
        self.assertEqual(len(result), 60)
        self.assertEqual(dict(m.Counter(r['node'] for r in result)), {'3389': 36, '6001': 12, '6002': 12})
        self.assertEqual(len({r['worker'] for r in result}), 4)
        for r in result:
            worker = next(w for w in self.split['nodes'][r['node']]['workers'] if w['name'] == r['worker'])
            self.assertIn(r['case_id'], worker['case_ids'])
            self.assertEqual(r['iteration'], 3000)
            self.assertEqual(r['max_scaled_residual'], .01)
            self.assertEqual(r['max_coefficient_range'], .0002)
            self.assertEqual(r['worker_process'], 'worker_%s_%d' % (r['node'], r['worker_id']))
        self.assertEqual(m.iteration_limits([dict(c, status='MONITOR_CONVERGED') for c in self.cases], self.split), [])

    def test_empty_iteration_export_still_has_header(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'iteration_limit_cases_by_node.csv'
            fields = ['node', 'worker', 'case_id', 'geometry_id', 'mach', 'state', 'status']
            m.write_csv(path, [], fields)
            self.assertEqual(path.read_text(encoding='utf-8-sig').strip(), ','.join(fields))

    def test_native_scaling_and_finite_derivatives(self):
        rows, models = native_data(self.cases)
        self.assertTrue(m.validate_models(models, rows, self.cases))
        rows[0]['status'] = 'ITERATION_LIMIT_SAVED'
        models[0]['REF_status'] = 'ITERATION_LIMIT_SAVED'
        self.assertTrue(m.validate_models(models, rows, self.cases))

    def test_incomplete_unverified_scaling_nonfinite_and_duplicate_fail(self):
        rows, models = native_data(self.cases)
        scenarios = []
        for field, bad in (('CX', float('nan')), ('FX_FRD_N', 0), ('status', 'RUNNING'), ('density_kg_m3', -1)):
            changed = copy.deepcopy(rows); changed[0][field] = bad
            scenarios.append((models, changed))
        changed = copy.deepcopy(models); changed[0]['Cn_dr_per_rad'] = float('nan')
        scenarios.extend([(changed, rows), (models[:-1], rows), (models, rows[:-1]+[rows[0]])])
        for mod, data in scenarios:
            with self.assertRaises(ValueError):
                m.validate_models(mod, data, self.cases)

    def test_launch_requires_exact_threads_and_active_clean_iterations(self):
        snapshot = dict(nodes=[dict(node=n, workers=[dict(worker=w['worker'], alive=True, nproc=w['nproc'],
            observed_thread_counts=[w['nproc']], iteration=50, fatal_logs=[]) for w in s['workers']])
            for n, s in self.split['nodes'].items()])
        self.assertTrue(m.validate_launch(snapshot, self.split))
        for key, value in (('alive', False), ('observed_thread_counts', [72]), ('iteration', 0), ('fatal_logs', ['fluent.log'])):
            changed = copy.deepcopy(snapshot); changed['nodes'][0]['workers'][0][key] = value
            with self.assertRaises(ValueError):
                m.validate_launch(changed, self.split)

    def test_portable_runner_and_12_zone_mesh_contract(self):
        with m.isolated():
            source = m.package.portable_runner()
            compile(source, '<portable_runner>', 'exec')
            with tempfile.TemporaryDirectory() as temp:
                file = Path(temp)/'run_fluent_batch.py'; file.write_text(source, encoding='utf-8')
                spec = importlib.util.spec_from_file_location('rtmb_test_runner', file)
                runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
                self.assertEqual(len(runner.REQUIRED_STATES), 6)
                for c in self.cases:
                    self.assertEqual(runner.mesh_path(c), Path(temp)/c['mesh'])
                self.assertIn('DR_p15', runner.DERIVATIVES)
                bad = dict(self.cases[0], mesh='../outside.cas')
                with self.assertRaises(ValueError):
                    runner.mesh_path(bad)
            self.assertEqual(len(m.p.WALLS), 12)

    def test_geometry_checkpoint_never_regenerates(self):
        with m.isolated(), patch.object(m.p.base, 'prepare_geometry', side_effect=AssertionError('Must reuse verified geometry')):
            m.geometry()

    def test_read_only_context_restored(self):
        m.doe.local_modules(); original = m.doe.p.ROOT
        with m.isolated():
            self.assertEqual(m.p.ROOT, m.ROOT)
        self.assertEqual(m.doe.p.ROOT, original)

    def test_delta_project_short_paths_preserve_verified_surface(self):
        m.doe.local_modules()
        with patch.object(m.doe.p, 'plan_projects', side_effect=lambda surfaces, cases, template: surfaces):
            with m.isolated():
                surface = m.shapes(True)[1]
                result = m.p.plan_projects([surface], {surface['name']: []}, None)[0]
                self.assertEqual(result['msh'], surface['msh'])
                self.assertEqual(result['cas'], surface['cas'])
                self.assertEqual(result['name'], 'G1_De_m15')
                self.assertEqual(result['folder'], m.ROOT/'Delta/G1_De_m15')
                longest = result['folder']/'CBAERO/H52km_Ma12/TaggedRegions/G1_De_m15_H52km_Ma12.Aero.taglistgroup'
                self.assertLess(len(str(longest)), 250)

    def test_csv_json_only_collection_with_hashes_and_node_limits(self):
        rows, models = native_data(self.cases)
        for node, spec in self.split['nodes'].items():
            cid = spec['workers'][0]['case_ids'][0]
            row = next(r for r in rows if r['case_id'] == cid)
            row['status'] = 'ITERATION_LIMIT_SAVED'
            row['iteration'] = 3000
            model = next(r for r in models if r['geometry_id'] == row['geometry_id'] and r['mach'] == row['mach'])
            model[row['state']+'_status'] = row['status']
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); output = root/'analysis'; output.mkdir()
            package = root/'Fluent'; package.mkdir()
            m.save(package/'cases_manifest.json', dict(cases=self.cases))
            m.save(output/'node_split_manifest.json', self.split)
            payloads, downloaded = {}, []
            def encode(data):
                stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader(); writer.writerows(data)
                return stream.getvalue().encode('utf-8-sig')
            for node, spec in self.split['nodes'].items():
                ids = {cid for w in spec['workers'] for cid in w['case_ids']}
                selected = [r for r in rows if r['case_id'] in ids]
                groups = {(r['geometry_id'], r['mach']) for r in selected}
                scope = 'Ma'+'_'.join(format(ma, 'g').replace('.', 'p') for ma in sorted({r['mach'] for r in selected}))
                prefix = package.name+'_'+scope
                payloads[node] = {prefix+'_coefficients.csv': encode(selected),
                    prefix+'_model_coefficients.csv': encode([r for r in models if (r['geometry_id'], r['mach']) in groups])}
            class SFTP:
                def __init__(self, node): self.node = node
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def get(self, remote, local):
                    name = remote.rsplit('/', 1)[-1]; downloaded.append(name)
                    Path(local).write_bytes(payloads[self.node][name])
            class Client:
                def __init__(self, node): self.node = node
                def open_sftp(self): return SFTP(self.node)
                def close(self): pass
            def remote(client, code):
                return json.dumps([dict(name=n, size=len(b), sha256=hashlib.sha256(b).hexdigest())
                    for n, b in payloads[client.node].items()])
            with patch.object(m, 'ANALYSIS', output), patch.object(m, 'FLUENT', package), \
                    patch.object(m, 'connection', Client), patch.object(m, 'remote_python', remote):
                m.collect()
                summary = m.read(output/'collection_summary.json')
                self.assertTrue(summary['validated']); self.assertEqual(summary['cases'], 60)
                self.assertEqual(summary['model_groups'], 10)
                self.assertEqual({r['node'] for r in summary['iteration_limit_cases']}, set(m.NODES))
                self.assertEqual(len(m.csv_rows(output/'iteration_limit_cases_by_node.csv')), 3)
                self.assertTrue(all(Path(n).suffix in ('.csv', '.json') for n in downloaded))
                self.assertEqual(summary['model_sha256'], hashlib.sha256((output/'native_model_coefficients.csv').read_bytes()).hexdigest())
                with patch.object(m, 'connection', side_effect=RuntimeError('offline')):
                    with self.assertRaises(RuntimeError): m.collect()
                self.assertFalse(m.read(output/'collection_summary.json')['validated'])

    def test_cli_modes_and_defaults(self):
        args = m.parser().parse_args(['--stage-a'])
        self.assertFalse(args.run); self.assertEqual(args.workers, 4)
        for flags in (['--status'], ['--collect', '--run'], ['--stage-b', '--run'], ['--verify', '--run']):
            m.parser().parse_args(flags)
        with self.assertRaises(SystemExit):
            m.parser().parse_args(['--stage-a', '--deploy'])

    def test_stage_a_artifact_contract(self):
        geometry = m.read(m.ANALYSIS/'geometry_validation.json')
        self.assertEqual((geometry['surfaces'], geometry['geometries'], len(geometry['wall_zones'])), (30, 6, 12))
        for path in (m.OUTPUT/'任务说明.txt', m.ANALYSIS/'文件说明.txt'):
            self.assertTrue(path.read_text(encoding='utf-8').strip())
        structure = m.csv_rows(m.ANALYSIS/'structure_validation_summary.csv')
        self.assertEqual(len(structure), 6)
        for r in structure:
            self.assertEqual(float(r['bare_mass_error_kg']), 0.)
            self.assertGreater(float(r['minimum_inertia_eigenvalue']), 0.)
            self.assertEqual(r['hardware_identity'], 'PASS')
            self.assertEqual(int(r['wing_tail_rudder_failed_samples']), 0)
            self.assertEqual(r['full_containment_status'], 'FAIL' if int(r['inherited_fuselage_failed_samples']) else 'PASS')
        mesh = m.read(m.ANALYSIS/'pointwise_validation.json')
        self.assertEqual((mesh['completed'], mesh['failed']), (24, 0))
        for r in mesh['meshes']:
            self.assertEqual(len(r['wall_zones']), 12)
            self.assertGreater(r['min_cell_volume_mm3'], 0)
        self.assertEqual(len(m.csv_rows(m.ANALYSIS/'cbaero_model_coefficients.csv')), 10)
        self.assertLess(m.read(m.ANALYSIS/'cbaero_validation.json')['maximum_lift_balance_residual_N'], 1e-5)

    def test_zero_plaintext_password_leak(self):
        secret = m.doe.user_env('MA37B_SSH_PASSWORD')
        self.assertTrue(secret, '需在Windows用户环境配置SSH密码供泄漏扫描')
        paths = [Path(m.__file__), PROJECT/'docs/ma37b_rt_morph_knee_backsubstitution.md', Path(__file__)]
        paths += [p for root in (m.OUTPUT, PROJECT/'matlab/rt_morph_backsub', m.ROOT, m.FLUENT)
                  for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.py', '.m', '.md', '.json', '.csv', '.log', '.txt', '.jou', '.in')]
        for path in paths:
            data = path.read_bytes()
            self.assertNotIn(secret.encode(), data, str(path))
            self.assertNotIn(secret.encode('utf-16-le'), data, str(path))

    def test_vnote_document_delimiters(self):
        paths = [PROJECT/'docs/ma37b_rt_morph_knee_backsubstitution.md']+list(m.ANALYSIS.glob('*report.md'))
        for path in paths:
            text = path.read_text(encoding='utf-8')
            for bad in ('\\(', '\\)', '\\[', '\\]', 'δ', 'α', 'β', '≤', '≥', '≡'):
                self.assertNotIn(bad, text, str(path))
        self.assertEqual(m.validate_vnote(paths)['status'], 'PASS')

    def test_vnote_rejects_bad_math_and_accepts_scientific_notation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'report.md'
            for content in ('bad \\(x\\)', '$ x $', '$x', '$|x|$', 'x=1e-4', 'α'):
                p.write_text(content, encoding='utf-8')
                with self.assertRaises(ValueError):
                    m.validate_vnote([p])
            p.write_text(r'$x=1\times10^{-4}$', encoding='utf-8')
            self.assertEqual(m.validate_vnote([p])['status'], 'PASS')

    def test_hold_segment_settling_is_continuous_and_not_t90(self):
        import numpy as np
        t = np.arange(0, 9, .5)
        y = np.ones_like(t); y[t<2] = .5; y[t==3] = .97
        self.assertEqual(m.settling_time(t, y, 8), 2.5)
        y[t==8] = .97
        self.assertTrue(math.isinf(m.settling_time(t, y, 8)))


if __name__ == '__main__':
    unittest.main()
