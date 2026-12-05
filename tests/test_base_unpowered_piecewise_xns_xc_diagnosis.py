"""Read-only and synthetic tests; no live subprocess is allowed."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from DOE_Calcu_process import run_base_unpowered_piecewise_xns_xc_diagnosis as task


class TestUnpoweredDiagnosis(unittest.TestCase):
    def setUp(self):
        self.launch = patch.object(task.subprocess, 'run', side_effect=AssertionError('external launch forbidden')).start()
        self.addCleanup(patch.stopall)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def tearDown(self):
        self.launch.assert_not_called()

    def test_cli_defaults_and_examples(self):
        p = task.parser(); args = p.parse_args([])
        self.assertFalse(args.run); self.assertFalse(args.postprocess_only)
        self.assertEqual(args.matlab_timeout_s, 14400)
        self.assertEqual(args.matlab, Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe'))
        for argv in (['--run'], ['--postprocess-only'], ['--run', '--matlab-timeout-s', '7200'],
                     ['--run', '--matlab', 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe']):
            p.parse_args(argv)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            p.parse_args(['--run', '--postprocess-only'])
        self.assertEqual(error.exception.code, 2)

    def test_document_covers_all_actual_flags(self):
        text = (task.PROJECT / 'docs/base_unpowered_piecewise_xns_xc_diagnosis.md').read_text(encoding='utf-8')
        for action in task.parser()._actions:
            for flag in action.option_strings:
                self.assertIn(f'`{flag}`', text)

    def test_actual_read_only_inputs_and_nz(self):
        result = task.validate_inputs()
        self.assertEqual(result['n_z'][12.], .75); self.assertEqual(result['n_z'][8.], .89)
        self.assertEqual(result['aerodynamic_channels'], 2); self.assertEqual(result['thrust_N'], 0)
        self.assertEqual(result['tracking'], ['delta_alpha', 'delta_phi'])

    def test_dry_run_no_matlab_no_request(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', return_value={'x': b'one'}), \
                patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(task.main([]), 0)
        value = task.read_json(self.out / 'results_analysis/analysis_summary.json')
        self.assertEqual(value['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(value['source_protection']['status'], 'PASSED')
        self.assertTrue(all(v == 0 for v in value['external_calls_this_invocation'].values()))
        self.assertFalse((self.out / 'results_analysis/diagnosis_request.json').exists())

    def test_timeout_rejected_before_work(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with self.assertRaises(ValueError):
                task.main(['--matlab-timeout-s', value])

    def test_missing_postprocess_data_never_fills(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', return_value={}), \
                patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                task.main(['--postprocess-only'])
        self.assertEqual(task.read_json(self.out / 'results_analysis/analysis_summary.json')['status'], 'FAILED')

    def test_source_change_fails_closed(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', side_effect=[{'a': 1}, {'a': 2}]), \
                patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '只读来源保护失败'):
                task.main([])
        value = task.read_json(self.out / 'results_analysis/analysis_summary.json')
        self.assertEqual(value['source_protection']['changed_files'], 1)

    def test_ram_snapshot_detects_content_and_new_file(self):
        source = self.out / 'source'; source.mkdir(); item = source / 'input.csv'; item.write_text('one')
        a = task.snapshot((source,), (item,)); item.write_text('two')
        b = task.snapshot((source,), (item,)); self.assertNotEqual(a, b)
        (source / 'new.txt').write_text('x'); c = task.snapshot((source,), (item,))
        self.assertGreater(len(c), len(b))

    @staticmethod
    def pair():
        old = dict(hardware='candidate', case='M00_ref', Mach='12', mode='optimized', x_ns_m='8.839',
                   strict_1g_elevator_deg='21', strict_1g_thrust_N='100', strict_1g_alpha_deg='10',
                   elevator_peak_deg='20', aileron_peak_deg='1', J_Ck='.5', GM_min_db='7', PM_min_deg='50',
                   GM_e_db='7', GM_a_db='8', PM_e_deg='50', PM_a_deg='60',
                   R1_feasible='false', all_feasible='false', no_saturation='false')
        new = dict(old, n_z='.75', mass_kg='35535.26710577486', trim_elevator_deg='14',
                   elevator_peak_deg='16', J_Ck='.2', R1_feasible='true', all_feasible='true', no_saturation='true')
        return new, old

    def test_exact_pairing_and_difference_direction(self):
        new, old = self.pair(); r = task.build_comparison([new], [old])[0]
        self.assertEqual(r['delta_trim_elevator_deg'], -7)
        self.assertEqual(r['delta_elevator_peak_deg'], -4)
        self.assertEqual(r['delta_R1_feasible'], 1)
        self.assertLess(r['normal_load_change_N'], 0)
        self.assertIn('MODEL_AND_CONTROL_ARCHITECTURE_CHANGE', r['comparison_scope'])

    def test_different_actual_hardware_pair_is_rejected(self):
        new, old = self.pair(); new['x_ns_m'] = '9.0'
        with self.assertRaisesRegex(ValueError, '站位不同'):
            task.build_comparison([new], [old])

    def test_duplicate_historical_key_is_rejected(self):
        new, old = self.pair()
        with self.assertRaisesRegex(ValueError, '配对键重复'):
            task.build_comparison([new], [old, old])

    def test_postprocess_requires_all_output_names(self):
        for name in task.REQUIRED_RESULTS:
            (self.out / name).write_text('{}' if name.endswith('.json') else '', encoding='utf-8')
        (self.out / 'piecewise_model_coefficients.csv').unlink()
        with self.assertRaisesRegex(FileNotFoundError, '缺项'):
            task.validate_results(self.out)


if __name__ == '__main__':
    unittest.main()
