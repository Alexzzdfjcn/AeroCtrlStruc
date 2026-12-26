"""RT R4-R7离线单测及正式产物一致性检查。"""
from pathlib import Path
import sys
import unittest
import contextlib
import io

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process import run_ma37b_rt_morph_ch3_coopt as run
from DOE_Calcu_process import plot_ma37b_rt_morph_ch3_geometry_comparison as geom
import numpy as np
import pandas as pd


class ProductionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = run.load_results()
        cls.root = run.ROOT

    def test_complete_matrix_and_hardware(self):
        d = self.data
        self.assertEqual(len(d['strategies']), 10)
        self.assertEqual(len(d['details']), 50)
        self.assertTrue(np.all(np.abs(d['details'].mass_kg-35665.30723232659) < 1e-7))
        self.assertEqual(d['summary']['external_solver_calls'], 0)
        self.assertFalse(d['summary']['smoke_mode'])
        primary = d['strategies'][d['strategies'].strategy.isin([run.PF, run.PM])]
        self.assertTrue(primary.all_feasible.all(), primary.to_string())
        tuned = d['strategies'][d['strategies'].strategy == run.TUNED].iloc[0]
        self.assertFalse(bool(tuned.all_feasible))

    def test_holdout_and_statuses(self):
        d = self.data
        self.assertEqual(len(d['aero']), 420)
        self.assertEqual(len(d['closedloop']), 20)
        self.assertEqual(len(d['stage1']), 105)
        self.assertEqual(len(d['sensitivity']), 42)
        flags = d['statuses'].status.value_counts().to_dict()
        self.assertEqual(flags, {'MONITOR_CONVERGED': 600})
        self.assertEqual(set(d['summary']['fit_ids']) & set(d['summary']['validation_ids']), set())
        self.assertEqual(d['summary']['holdout_low_sites'], 61)
        self.assertTrue(np.isfinite(d['aero'].error).all())

    def test_gate_thresholds_and_decoupling(self):
        d = self.data['details']
        d = d[d.all_feasible]
        self.assertGreaterEqual(len(d), 15)
        self.assertTrue((d.sigma_max < 0).all())
        self.assertTrue((d[['GM_e_dB', 'GM_a_dB', 'GM_r_dB']] >= 6).all().all())
        self.assertTrue((d[['PM_e_deg', 'PM_a_deg', 'PM_r_deg']] >= 45).all().all())
        self.assertTrue((d[['pitch_dr_peak_deg', 'pitch_da_peak_deg', 'pitch_beta_peak_deg', 'pitch_phi_peak_deg']] < .1).all().all())
        for field, threshold in [('roll_t90_s', 4.5), ('roll_overshoot_pct', 2), ('roll_hold_error_pct', 1.5), ('roll_end_error_pct', 1.5), ('roll_beta_peak_deg', 1.2), ('roll_undershoot_deg', .0005)]:
            self.assertTrue((d[d.Mach == 12][field] <= threshold).all(), field)
        self.assertTrue((d[d.Mach == 8].roll_undershoot_deg <= .0005).all())
        self.assertTrue(d.no_saturation.all())
        self.assertTrue((d.LD_ratio >= .95).all())
        self.assertTrue((d.trim_elevator_deg.abs() <= 20).all())
        self.assertTrue((d.Cn_beta_dyn > 1e-10).all())
        self.assertTrue((d.detLN > 1e-10).all())
        self.assertTrue((d[d.Mach <= 1.4].LCDP > 1e-10).all())
        self.assertTrue((d[['elevator_rate_peak_deg_s', 'aileron_rate_peak_deg_s', 'rudder_rate_peak_deg_s']] <= 60).all().all())

    def test_matlab_parity_and_checkcode(self):
        value = run.read_json(self.root/'matlab_verification.json')
        self.assertEqual(value['status'], 'PASSED')
        self.assertEqual(value['checkcode_warnings'], 0)
        self.assertLess(np.max(value['parity_summary_and_history_max']), 1e-10)
        self.assertLess(np.max(value['pitch_decoupling_peak_deg']), .1)

    def test_decomposition(self):
        d = self.data
        self.assertEqual(len(d['decomposition']), 4)
        s = d['strategies'].set_index('strategy')
        for row in d['decomposition'].itertuples():
            self.assertAlmostEqual(row.delta_K_A, s.loc[row.to_strategy].K_A-s.loc[row.from_strategy].K_A, places=12)
            self.assertAlmostEqual(row.delta_J_C, s.loc[row.to_strategy].J_C-s.loc[row.from_strategy].J_C, places=12)

    def test_figures_report_and_geometry(self):
        from PIL import Image
        for name in run.FIGURES:
            with Image.open(self.root/('fig_ch3_rt_'+name+'.png')) as image:
                self.assertGreaterEqual(min(image.info['dpi']), 299.9)
                self.assertGreater(image.size[0], 2500)
        summary = run.read_json(self.root/'morph_geometry_comparison_summary.json')
        self.assertEqual(summary['source_meshes'], 61)
        self.assertLess(summary['kinematic_reconstruction']['loo_max_mm'], .001)
        self.assertEqual(len(summary['configurations']), 7)
        for file in [self.root/'MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt_report.md', PROJECT/'docs/ma37b_rt_morph_ch3_coopt.md']:
            self.assertEqual(run.vnote_issues(file.read_text(encoding='utf-8')), [], str(file))

    def test_no_build_artifacts(self):
        for root in [PROJECT/'matlab/rt_morph_coopt', self.root.parent]:
            found = [str(f) for f in root.rglob('*') if f.suffix.lower() in ['.c', '.obj', '.mexw64']]
            self.assertEqual(found, [])


if __name__ == '__main__':
    unittest.main()
