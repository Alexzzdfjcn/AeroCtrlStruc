import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1]/'DOE_Calcu_process/ma37b_fluent_multimach.py'
spec = importlib.util.spec_from_file_location('ma37b_monitor_under_test', SOURCE)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class FluentMonitorTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(window=3, tol=.5, min_iterations=5, iterations=10, check_every=2)
        self.scales = (2.,4.,5.,10.,20.,50.)
        spans = (.1,.7,.4,.9,.2,.6)
        self.rows = [(step,tuple(factor*span*scale for span,scale in zip(spans,self.scales)))
                     for step,factor in ((1,0.),(2,.5),(3,1.))]

    def test_top_three_use_coefficient_scales_and_descending_peak_ranges(self):
        message = runner.convergence_status(self.rows,3,self.settings,self.scales,'top3')
        self.assertIn('Cl=9.000e-01 CY=7.000e-01 Cn=6.000e-01',message)
        self.assertNotIn('CX=',message)
        self.assertIn('tol=5.000e-01',message)
        self.assertIn('最大/tol=1.8',message)
        self.assertIn('窗口超限 3/6',message)
        self.assertIn('未到最小迭代 5',message)

    def test_all_six_keep_component_order_and_report_minimum_iteration(self):
        settings=dict(self.settings,tol=1.,min_iterations=3)
        message=runner.convergence_status(self.rows,3,settings,self.scales,'all')
        positions=[message.index(name+'=') for name in runner.COMPONENTS]
        self.assertEqual(positions,sorted(positions))
        self.assertIn('窗口达标 6/6',message)
        self.assertIn('已到最小迭代 3',message)

    def test_incomplete_or_discontinuous_window_does_not_report_zero_ranges(self):
        for rows in (self.rows[:2],[(1,self.rows[0][1]),(3,self.rows[1][1]),(4,self.rows[2][1])]):
            message=runner.convergence_status(rows,rows[-1][0],self.settings,self.scales,'top3')
            self.assertIn('窗口不足/不连续',message)
            self.assertIn('tol=5.000e-01',message)
            self.assertNotIn('CX=',message)
            self.assertNotIn('窗口达标',message)

    def test_monitor_cadence_catches_up_and_leaves_save_request_unchanged(self):
        rows=[(step,(0.,)*6) for step in range(1,8)]
        for mode,every,expected in (('top3',1,list(range(1,8))),('all',3,[3,6,7]),('off',1,[])):
            with self.subTest(mode=mode,every=every),tempfile.TemporaryDirectory() as directory:
                work=Path(directory);proc=Mock();proc.returncode=0
                count=0
                def poll():
                    nonlocal count
                    count+=1
                    if count==4:
                        self.assertTrue((work/'exit-fluent').exists())
                        return 0
                    return None
                proc.poll.side_effect=poll
                proc.wait.side_effect=subprocess.TimeoutExpired('fixture',1)
                output=io.StringIO()
                label='[4/80][工况 4/400] MA37B_Fluent_0_Ma0p6_REF'
                original_settings=dict(self.settings)
                with patch.object(runner.subprocess,'Popen',return_value=proc) as launch, \
                     patch.object(runner,'monitor_rows',side_effect=[rows[:2],rows[:5],rows[:6],rows]), \
                     patch.object(runner,'text_file',return_value=''), \
                     patch.object(runner.time,'monotonic',return_value=100.), \
                     patch.object(runner,'stop_solver') as stop,contextlib.redirect_stdout(output):
                    code,_,request=runner.run_solver(work,'fixture',8,self.settings,(1.,)*6,900,
                        label,-3768.,'off',monitor_coefficients=mode,monitor_every=every)
                self.assertEqual((code,request),(0,6))
                self.assertEqual(self.settings,original_settings)
                self.assertEqual(launch.call_count,1)
                stop.assert_not_called()
                self.assertFalse((work/'exit-fluent').exists())
                messages=[line for line in output.getvalue().splitlines() if line.startswith(label+' ') and '/10 步 |' in line]
                actual=[int(line[len(label)+1:].split('/')[0]) for line in messages]
                self.assertTrue(all(line.startswith('[4/80][工况 4/400] ') for line in messages))
                self.assertTrue(all(' | 当前 00:00:00 | 累计 01:04:28 | ' in line for line in messages))
                self.assertEqual(actual,expected)
                if mode=='top3':self.assertIn('窗口不足/不连续',messages[0])
                if mode=='all':self.assertTrue(all(name+'=' in messages[-1] for name in runner.COMPONENTS))


class CollectWindowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work=Path(self.temp.name)
        self.case=dict(case_id='manual_fixture',q_pa=2.,sref_m2=3.,bref_m=7.,cref_m=5.)
        self.rows=[(step,tuple(step*scale for scale in runner.coeff_scales(self.case))) for step in range(1,7)]
        self.result=dict(status='ITERATION_LIMIT_SAVED',case=self.case,exit_code=0,iteration=6,
            settings=dict(window=3),max_coefficient_range=2.,max_scaled_residual=.01,min_courant=5.)
        (self.work/'fluent.log').write_text('MA37B_SAVE_DONE\n',encoding='utf-8')

    def collect(self,rows=None):
        (self.work/runner.RESULT).write_text(json.dumps(self.result),encoding='utf-8')
        names=('iteration',*runner.REPORTS)
        text=' '.join('"'+name+'"' for name in names)+'\n'
        for step,values in self.rows if rows is None else rows:
            text+=' '.join(map(str,(step,*values)))+'\n'
        (self.work/runner.REPORT).write_text(text,encoding='utf-8')
        with patch.object(runner,'case_directory',return_value=self.work), \
             patch.object(runner,'native_pair',return_value='LEGACY'):
            return runner.collect(self.case)

    def test_matching_monitor_window_keeps_saved_metadata(self):
        actual=self.collect()
        self.assertEqual(actual['status'],'ITERATION_LIMIT_SAVED')
        self.assertEqual(actual['max_coefficient_range'],2.)
        self.assertEqual(actual['max_scaled_residual'],.01)
        self.assertEqual(tuple(actual[key] for key in runner.LOADS),self.rows[-1][1])

    def test_same_iteration_manual_replacement_rejects_stale_window(self):
        self.assertEqual(self.collect()['status'],'ITERATION_LIMIT_SAVED')
        replaced=[(step,tuple(v*.01 for v in values)) for step,values in self.rows]
        actual=self.collect(replaced)
        self.assertEqual(actual['status'],'UNVERIFIED_EXISTING')
        self.assertIn('窗口峰峰值与 case_result.json 不一致',actual['message'])
        self.assertIn('疑似手动重算',actual['message'])
        self.assertFalse(any(key in actual for key in (*runner.LOADS,'max_scaled_residual','min_courant')))

    def test_incomplete_or_discontinuous_window_is_unverified(self):
        for rows in (self.rows[-2:],self.rows[:4]+self.rows[-1:]):
            with self.subTest(rows=rows):
                actual=self.collect(rows)
                self.assertEqual(actual['status'],'UNVERIFIED_EXISTING')
                self.assertIn('窗口不足/不连续',actual['message'])

    def test_legacy_records_without_window_or_range_remain_compatible(self):
        for missing in ('window','max_coefficient_range'):
            with self.subTest(missing=missing):
                original=json.loads(json.dumps(self.result))
                if missing=='window':self.result['settings'].pop(missing)
                else:self.result.pop(missing)
                self.assertEqual(self.collect()['status'],'ITERATION_LIMIT_SAVED')
                self.result=original
        for value in (None,''):
            self.result['max_coefficient_range']=value
            self.assertEqual(self.collect()['status'],'ITERATION_LIMIT_SAVED')


if __name__=='__main__':
    unittest.main()
