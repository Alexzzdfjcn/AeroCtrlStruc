import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from DOE_Calcu_process import run_ma37b_morph_doe_61 as doe


class MorphDoe61Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = doe.build_doe_plan()
        cls.atmosphere = doe.load_fluent_atmosphere()

    def test_plan_61_configs_effective_bounds_and_deterministic_fluent16(self):
        pts = self.plan['points']
        self.assertEqual(len(pts), 61)
        self.assertEqual(pts[0]['id'], 0)
        self.assertEqual(pts[0]['name'], 'M00_ref')
        self.assertEqual(pts[0]['parameters'], [0., 0., 0.])
        self.assertTrue(pts[0]['reuse_only'])
        for i, p in enumerate(pts[1:], 1):
            self.assertEqual(p['id'], i)
            self.assertEqual(p['name'], f'M{i:02d}')
            self.assertFalse(p['reuse_only'])
            for v, (lo, hi) in zip(p['parameters'], doe.EFFECTIVE_BOUNDS):
                self.assertGreaterEqual(v, lo)
                self.assertLessEqual(v, hi)
        # Reproducibility check
        self.assertEqual(doe.build_doe_plan()['points'], pts)
        sub = self.plan['fluent_subset']
        self.assertEqual(len(sub['fit_ids']), 12)
        self.assertEqual(sub['fit_ids'][0], 0)
        self.assertEqual(len(sub['validation_ids']), 4)
        self.assertEqual(len(sub['fluent15_ids']), 15)
        self.assertEqual(set(sub['fit_ids'][1:]) | set(sub['validation_ids']), set(sub['fluent15_ids']))
        self.assertFalse(set(sub['fit_ids']) & set(sub['validation_ids']))
        wcfg = sub['worker_configs']
        self.assertEqual([len(wcfg[k]) for k in ('worker_3389_a', 'worker_3389_b', 'worker_6002_a')], [5, 5, 5])
        merged = [x for v in wcfg.values() for x in v]
        self.assertEqual(len(merged), 15)
        self.assertEqual(set(merged), set(sub['fluent15_ids']))

    def test_cbaero_shards_disjoint_and_complete(self):
        for subset, expected_n in (('fluent15', 15), ('rest45', 45), ('all60', 60)):
            shards = [doe.select_points(self.plan, subset, shard=f'{k}/4') for k in range(1, 5)]
            ids = [p['id'] for s in shards for p in s]
            self.assertEqual(len(ids), expected_n)
            self.assertEqual(len(set(ids)), expected_n)
        f15 = {p['id'] for p in doe.select_points(self.plan, 'fluent15')}
        r45 = {p['id'] for p in doe.select_points(self.plan, 'rest45')}
        self.assertFalse(f15 & r45)
        self.assertEqual(f15 | r45, set(range(1, 61)))

    def test_28_actual_read_only_m00_records_strictly_converged(self):
        m00_alpha = doe.read_json(doe.KNEE / 'results_analysis/alpha_reference.json')
        reused = doe.verify_reused_m00_baseline(self.plan['points'][0], m00_alpha, self.atmosphere)
        self.assertEqual(len(reused), 28)
        self.assertTrue(all(r['status'] == 'MONITOR_CONVERGED' for r in reused))
        keys = {(r['mach'], r['state']) for r in reused}
        self.assertNotIn((0.6, 'ALPHA_p5'), keys)
        self.assertNotIn((0.6, 'DE_m15'), keys)
        ma14_a = next(r for r in reused if r['mach'] == 1.4 and r['state'] == 'ALPHA_p5')
        self.assertTrue(ma14_a['solver_profile'].endswith('_no_fmg'))

    def test_synthetic_fluent_452_package_worker_shards_and_py39_syntax(self):
        # Verify WORKER_SHARD_SCRIPT parses cleanly with Python 3.9 feature version
        ast.parse(doe.WORKER_SHARD_SCRIPT, feature_version=(3, 9))
        m00_alpha = doe.read_json(doe.KNEE / 'results_analysis/alpha_reference.json')
        alpha_by_id = {0: m00_alpha}
        for sid in self.plan['fluent_subset']['fluent15_ids']:
            alpha_by_id[sid] = m00_alpha
        cases, geoms = doe.build_fluent_plan(self.plan, alpha_by_id, self.atmosphere)
        self.assertEqual(len(cases), 452)
        self.assertEqual(len(geoms), 62)
        self.assertEqual(len({c['case_id'] for c in cases}), 452)
        self.assertEqual(len({c['mesh'] for c in cases}), 62)
        counts = {w: sum(c['worker'] == w for c in cases)
                  for w in ('worker_3389_a', 'worker_3389_b', 'worker_6002_a')}
        self.assertEqual(counts, dict(worker_3389_a=150, worker_3389_b=150, worker_6002_a=152))

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / doe.FLUENT_ROOT.name
            out.mkdir()
            (out / 'results_analysis').mkdir()
            names_map = {p['id']: p['name'] for p in self.plan['points']}
            src_dir = ROOT / 'DOE_Calcu_process'
            runner = doe.portable_runner((src_dir / 'ma37b_fluent_multimach.py').read_text(encoding='utf-8'), names_map)
            ast.parse(runner, feature_version=(3, 9))
            (out / 'run_fluent_batch.py').write_text(runner, encoding='utf-8', newline='\n')
            (out / 'fluent_case.jou.in').write_text(
                (src_dir / 'ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8'), encoding='utf-8', newline='\n'
            )
            (out / 'run_worker_shard.py').write_text(doe.WORKER_SHARD_SCRIPT, encoding='utf-8', newline='\n')
            doe.write_json(out / 'cases_manifest.json', dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases))
            for g in geoms:
                p = out / g['mesh']
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('synthetic mesh for check only', encoding='ascii')
            for w in ('worker_3389_a', 'worker_3389_b', 'worker_6002_a'):
                cids = [c['case_id'] for c in cases if c['worker'] == w]
                (out / f'{w}_cases.txt').write_text('\n'.join(cids) + '\n', encoding='utf-8')
                res = subprocess.run(
                    [sys.executable, '-B', '-X', 'utf8', str(out / 'run_worker_shard.py'),
                     '--worker', w, '--cases-file', f'{w}_cases.txt', '-n', '64',
                     '--iterations', '3000', '--tol', '1e-4', '--tui-version', '24.1', '--check'],
                    cwd=out, capture_output=True, text=True, encoding='utf-8', timeout=60,
                )
                self.assertEqual(res.returncode, 0, res.stdout + '\n' + res.stderr)
            jous = list((out / 'prepared_journals').rglob('run.jou'))
            self.assertEqual(len(jous), 452)

    def test_deploy_refuses_when_local_check_not_passed(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / 'results_analysis').mkdir()
            doe.write_json(out / 'worker_plan.json', {})
            doe.write_json(out / 'results_analysis/analysis_summary.json', dict(status='INPUTS_PREPARED'))
            with patch.object(doe, 'FLUENT_ROOT', out):
                with self.assertRaises(ValueError):
                    doe.stage_fluent_deploy(['3389'], False, 'MA37B_SSH_PW')

    def test_m00_frd_extraction_matches_baseline_csv_exactly(self):
        import csv
        precheck = doe.MORPH_ROOT / 'M00_ref/structure/results_analysis/precheck_structure.json'
        if not precheck.is_file():
            self.skipTest('M00_ref precheck_structure.json not yet prepared')
        rows = doe._extract_config_cbaero_rows(self.plan['points'][0], doe.read_json(precheck))
        self.assertEqual(len(rows), 5)
        ref_csv = doe.KNEE / 'results_analysis/NSGA2_Knee_native_aero_coefficients.csv'
        with ref_csv.open(encoding='utf-8-sig', newline='') as f:
            ref_by_ma = {float(r['Ma']): r for r in csv.DictReader(f)}
        keys = ('CX0', 'CX_alpha', 'CX_delta_e', 'CZ0', 'CZ_alpha', 'CZ_delta_e',
                'Cm0', 'Cm_alpha', 'Cm_delta_e', 'CY_beta', 'CY_delta_a',
                'Cl_beta', 'Cl_delta_a', 'Cn_beta', 'Cn_delta_a')
        max_diff = max(abs(r[k] - float(ref_by_ma[r['Ma']][k])) for r in rows for k in keys)
        self.assertLess(max_diff, 1e-12)


if __name__ == '__main__':
    unittest.main()
