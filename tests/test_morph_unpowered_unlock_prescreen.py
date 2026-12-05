"""Synthetic and read-only tests; a real process launch is forbidden."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from DOE_Calcu_process import run_morph_unpowered_unlock_prescreen as task


class TestMorphPrescreen(unittest.TestCase):
    def setUp(self):
        self.launch = patch.object(task.subprocess, 'run', side_effect=AssertionError('external launch forbidden')).start()
        self.addCleanup(patch.stopall)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def tearDown(self):
        self.launch.assert_not_called()

    def test_cli_and_document_coverage(self):
        parser = task.parser(); args = parser.parse_args([])
        self.assertFalse(args.run); self.assertFalse(args.postprocess_only)
        text = (task.PROJECT / 'docs/morph_unpowered_unlock_prescreen.md').read_text(encoding='utf-8')
        for action in parser._actions:
            for flag in action.option_strings:
                self.assertIn(f'`{flag}`', text)
        for argv in (['--run'], ['--postprocess-only']):
            parser.parse_args(argv)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser.parse_args(['--run', '--postprocess-only'])
        self.assertEqual(error.exception.code, 2)

    def test_actual_inputs_have_all_conditions(self):
        r = task.validate_inputs()
        self.assertEqual(r['native_conditions'], 50); self.assertEqual(r['static_regression_rows'], 180)
        self.assertEqual(r['thrust_N'], 0); self.assertEqual(r['geometries'], 10)
        self.assertEqual(r['model_conditions'], 9); self.assertEqual(r['independent_Fluent_conditions'],4)

    def test_synthetic_full_wrench_and_origin_roundtrip(self):
        source = dict(sref=42., cref=3., bref=9., cg=[2., -.2, .4], alpha0=.11)
        target = dict(sref=55., cref=4., bref=11., cg=[3., .3, -.2], alpha0=.17)
        matrix = np.arange(30).reshape(6, 5) / 100
        transformed, rt, force = task.transform_checked(matrix, source, target)
        self.assertLess(rt, 1e-12); self.assertLess(force, 1e-10)
        self.assertLess(float(np.max(np.abs(task.native.common_reference(transformed, target, source)-matrix))), 1e-14)
        self.assertNotEqual(transformed[3, 0], matrix[3, 0])

    def test_actual_anchor_and_both_sides(self):
        rows = task.read_csv(task.OUTPUT / 'results_analysis/anchored_piecewise_10pt_coefficients.csv')
        r = task.verify_anchors(rows)
        self.assertLess(r['M00_Fluent_anchor_max_abs_error'], 1e-10)
        self.assertLess(r['common_reference_zero_continuity_max_abs_error'], 1e-12)
        negative = [r for r in rows if float(r['Ma']) == .6 and r['side'] == 'negative']
        self.assertEqual(len(negative), 20)
        self.assertTrue(all(not task.truth(r['negative_available']) for r in negative))
        self.assertTrue(all(r['coverage_status'] == 'NO_NEGATIVE_SECANT_EXTRAPOLATED' for r in negative))

    def test_anchor_duplicate_rejected(self):
        rows = task.read_csv(task.OUTPUT / 'results_analysis/anchored_piecewise_10pt_coefficients.csv')
        with self.assertRaisesRegex(ValueError, '200行'):
            task.verify_anchors(rows + [rows[0]])

    @staticmethod
    def design():
        rows = []
        for a in (-40., 40.):
            for b in (0., 2500.):
                for c in (-30., -25.):
                    z = np.array([a/40, (b-1250)/1250, (c+27.5)/2.5])
                    y = 3 + 2*z[0] - 4*z[1] + z[2] + .5*z[0]*z[1] - .2*np.prod(z)
                    rows.append(dict(m_wing_SF_deg=a, m_wing_HL_mm=b, tail_deg=c, response=y))
        return rows

    def test_factorial_recovers_main_interaction_and_third_order(self):
        results = {r['effect']: r for r in task.factorial_effects(self.design())}
        self.assertAlmostEqual(results['m_wing_SF_deg']['high_minus_low_effect'], 4)
        self.assertAlmostEqual(results['m_wing_HL_mm']['high_minus_low_effect'], -8)
        self.assertAlmostEqual(results['SF:HL']['high_minus_low_effect'], 1)
        self.assertAlmostEqual(results['SF:HL:tail']['high_minus_low_effect'], -.4)
        self.assertLess(results['intercept']['reconstruction_max_abs_error'], 1e-12)

    def test_incomplete_or_duplicate_factorial_rejected(self):
        for rows in (self.design()[:-1], self.design()[:-1] + [self.design()[0]]):
            with self.assertRaises(ValueError):
                task.factorial_effects(rows)

    def test_dry_run_is_prepared_and_never_launches(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', return_value={'a': 1}), \
             patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(task.main([]), 0)
        r = task.read_json(self.out / 'results_analysis/analysis_summary.json')
        self.assertEqual(r['status'], 'PREPARED_NOT_RUN'); self.assertEqual(r['formal_matlab_calls'], 0)
        self.assertEqual(r['source_protection']['changed_files'], 0)

    def test_partial_postprocess_fails_without_filling(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', return_value={}), \
             patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                task.main(['--postprocess-only'])
        r = task.read_json(self.out / 'results_analysis/analysis_summary.json')
        self.assertEqual(r['status'], 'FAILED'); self.assertEqual(r['formal_matlab_calls'], 0)
        self.assertFalse((self.out / 'results_analysis/anchored_piecewise_10pt_coefficients.csv').exists())

    def test_changed_source_fails_closed(self):
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', side_effect=[{'a': 1}, {'a': 2}]), \
             patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '只读来源保护失败'):
                task.main([])
        r = task.read_json(self.out / 'results_analysis/analysis_summary.json')
        self.assertEqual(r['source_protection']['changed_files'], 1)

    def test_second_formal_call_is_rejected(self):
        out = self.out / 'results_analysis'; out.mkdir()
        task.write_json(out / 'analysis_summary.json', {'formal_matlab_calls': 1})
        with patch.object(task, 'OUTPUT', self.out), patch.object(task, 'snapshot', return_value={}), \
             patch.object(task, 'validate_inputs', return_value={}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, '一次MATLAB'):
                task.main(['--run'])

    def test_ram_inventory_detects_content_and_new_files(self):
        p = self.out / 'input.csv'; p.write_text('one')
        before = task.snapshot((self.out,), (p,)); p.write_text('two')
        self.assertNotEqual(before, task.snapshot((self.out,), (p,)))
        (self.out / 'new.csv').write_text('x')
        self.assertGreater(len(task.snapshot((self.out,), (p,))), len(before))

    def test_layout_qa_detects_overlapping_text(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(4, 3))
        fig.text(.4, .5, 'overlap'); fig.text(.4, .5, 'overlap')
        with self.assertRaisesRegex(ValueError, '布局QA失败'):
            task.layout_qa(fig, [])
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(5,4))
        fig.text(.5,.7,'Leader collision',ha='center',va='center')
        ax.annotate('',xy=(.5,.6),xytext=(.5,.8),xycoords=fig.transFigure,
                    arrowprops=dict(arrowstyle='->'))
        with self.assertRaisesRegex(ValueError,'引线/文字'):
            task.layout_qa(fig,[])
        plt.close(fig)

    def test_three_figures_have_zero_warnings_and_layout_pass(self):
        source=task.OUTPUT/'results_analysis'
        for name in (task.CORE[1],task.CORE[2],task.CORE[3],task.CORE[8],'matlab_prescreen_summary.json'):
            (self.out/name).write_bytes((source/name).read_bytes())
        checks = task.figures(self.out)
        self.assertEqual(len(checks['images']), 3)
        self.assertEqual(checks['other_warning_count'], 0)
        self.assertTrue(all(r['status'] == 'PASSED' for r in checks['images'].values()))
        first=checks['images']['fig_morph_xns_window_unlock.png']['semantic_checks']
        self.assertEqual(first['panels'],4)
        self.assertEqual(first['representative_station_labels_m'],[7.35,7.739,8.839])
        self.assertTrue(first['legend_and_axis_names_identical'])
        trade=checks['images']['fig_morph_10pt_ma4_ma1p4_tradeoff.png']['semantic_checks']
        self.assertEqual(trade['actual_Fluent_point_count'],6)
        self.assertEqual(trade['prediction_to_Fluent_arrows'],6)
        self.assertTrue(all(r['actual_Fluent']<0 for r in trade['actual_Fluent_points']))
        btt=checks['images']['fig_morph_btt_r1_verification.png']['semantic_checks']
        self.assertEqual([r['hardware'] for r in btt['hardware_groups_in_station_order']],['h1','h3','h2'])
        self.assertEqual(btt['failed_peak_cross_markers'],4)
        self.assertEqual(btt['failed_peak_filled_markers'],0)
        self.assertEqual(btt['failed_condition_bands_per_panel'],4)

    def test_recommendations_separate_core_and_failed_diagnostics(self):
        base = dict(mode='optimized', Mach='4', case='M00_ref', x_ns_m='7.35', all_feasible='0',
                    R1_feasible='0', R1_violation='1', J_Ck='1', trim_alpha_deg='5', trim_elevator_deg='-25',
                    alpha_min_deg='5', alpha_max_deg='7', elevator_min_deg='-20', elevator_max_deg='-15')
        morph = dict(base, case='M09', all_feasible='1', R1_feasible='1', R1_violation='0', J_Ck='.5')
        diagnostic = dict(base, case='M08')
        rows = task.recommend([base, morph, diagnostic], [])
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r['status'] == 'RECOMMENDATION_ONLY_NOT_RUN' for r in rows))
        self.assertEqual(next(r for r in rows if r['case']=='M08')['minimum_required_cases'], 0)
        self.assertEqual(next(r for r in rows if r['case']=='M09')['minimum_required_cases'], 8)
        calibrated=task.recommend([base,morph], [dict(case='M09',Mach='4',actual_static_feasible='0')])
        failed=next(r for r in calibrated if r['case']=='M09')
        self.assertEqual(failed['minimum_required_cases'],0)
        self.assertEqual(failed['recommendation_tier'],'EXISTING_FLUENT_MISMATCH_CONTROL')


if __name__ == '__main__':
    unittest.main()
