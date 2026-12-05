"""Synthetic and read-only tests; every subprocess launch is prohibited."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from DOE_Calcu_process import run_base_piecewise_xns_xc_diagnosis as task


class TestPiecewiseDiagnosis(unittest.TestCase):
    def setUp(self):
        self.launch = patch.object(task.subprocess, 'run', side_effect=AssertionError('external launch forbidden')).start()
        self.addCleanup(patch.stopall)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def tearDown(self):
        self.launch.assert_not_called()

    def test_cli_defaults_and_all_examples(self):
        p = task.parser()
        args = p.parse_args([])
        self.assertFalse(args.run)
        self.assertFalse(args.postprocess_only)
        self.assertEqual(args.matlab_timeout_s, 14400)
        self.assertEqual(args.matlab, Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe'))
        for argv in (['--run'], ['--postprocess-only'], ['--run', '--matlab-timeout-s', '7200'],
                     ['--run', '--matlab', 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe']):
            p.parse_args(argv)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            p.parse_args(['--run', '--postprocess-only'])
        self.assertEqual(error.exception.code, 2)

    def test_document_covers_actual_flags(self):
        text = (task.PROJECT / 'docs/base_piecewise_xns_xc_diagnosis.md').read_text(encoding='utf-8')
        for action in task.parser()._actions:
            for flag in action.option_strings:
                self.assertIn(f'`{flag}`', text)

    def test_read_only_current_inputs(self):
        result = task.validate_inputs()
        self.assertEqual(result['model_conditions'], 8)
        self.assertEqual(result['bare_mass_kg'], 31535.26710577486)
        self.assertEqual(result['nonstructural_basic_yz_m'], [0, 0])

    def test_snapshot_detects_content_and_inventory_changes(self):
        source = self.out / 'source'; source.mkdir()
        item = source / 'small.csv'; item.write_text('one', encoding='utf-8')
        a = task.snapshot((source,), (item,))
        item.write_text('two', encoding='utf-8')
        b = task.snapshot((source,), (item,))
        self.assertNotEqual(a, b)
        extra = source / 'extra.txt'; extra.write_text('x')
        self.assertGreater(len(task.snapshot((source,), (item,))), len(b))

    def test_dry_run_prepares_without_matlab(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'validate_inputs', return_value={}), \
                patch.object(task, 'snapshot', return_value={'source': b'unchanged'}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(task.main([]), 0)
        value = json.loads((self.out / 'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(value['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(value['source_protection']['status'], 'PASSED')
        self.assertTrue(all(v == 0 for v in value['external_calls_this_invocation'].values()))
        self.assertFalse((self.out / 'results_analysis/diagnosis_request.json').exists())

    def test_postprocess_missing_files_does_not_compute(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'validate_inputs', return_value={}), \
                patch.object(task, 'snapshot', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                task.main(['--postprocess-only'])
        self.assertEqual(task.read_json(self.out / 'results_analysis/analysis_summary.json')['status'], 'FAILED')

    def test_protected_source_change_fails(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'validate_inputs', return_value={}), \
                patch.object(task, 'snapshot', side_effect=[{'a': 1}, {'a': 2}]), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '只读来源保护失败'):
                task.main([])
        self.assertEqual(task.read_json(self.out / 'results_analysis/analysis_summary.json')['source_protection']['changed_files'], 1)

    def test_timeout_rejected_before_preparation(self):
        for value in ('0', '-1', 'inf', 'nan'):
            with self.assertRaises(ValueError):
                task.main(['--matlab-timeout-s', value])

    def test_same_hardware_pairing(self):
        selected = []
        for case, ld in (('M00_ref', 2), ('M01_center', 2.2)):
            r = dict(case=case, hardware='baseline', x_ns_m='7.35', Mach='8', mode='optimized', LD=str(ld))
            r.update({key: '1' for key in ('load_elevator_deg', 'strict_1g_elevator_deg', 'SM', 'J_Ck', 'GM_min_db', 'PM_min_deg')})
            r.update({key: 'true' for key in ('no_saturation', 'R1_feasible', 'trim_elevator_in_sample_interval', 'response_elevator_in_sample_interval')})
            selected.append(r)
        comparison = task.build_comparison(selected)
        self.assertEqual(len(comparison), 1)
        self.assertAlmostEqual(comparison[0]['delta_LD'], .2)
        self.assertAlmostEqual(comparison[0]['delta_LD_percent'], 10)


if __name__ == '__main__':
    unittest.main()
