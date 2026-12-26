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


class UnitChecks(unittest.TestCase):
    def test_defaults_and_explicit_modes(self):
        p = run.build_parser()
        args = p.parse_args([])
        self.assertFalse(args.run_matlab)
        self.assertEqual(args.dpi, 300)
        args = p.parse_args(['--run-matlab', '--verify', '--dpi', '400'])
        self.assertTrue(args.run_matlab and args.verify)
        self.assertEqual(args.dpi, 400)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            p.parse_args(['--output-dir', 'unsafe'])

    def test_dominance(self):
        run.check_pareto(pd.DataFrame({'K_A': [1, 2], 'J_C': [.1, .2]}))
        with self.assertRaises(ValueError):
            run.check_pareto(pd.DataFrame({'K_A': [1, 2], 'J_C': [.3, .2]}))
        with self.assertRaises(ValueError):
            run.check_pareto(pd.DataFrame({'K_A': [], 'J_C': []}))

    def test_vnote(self):
        self.assertEqual(run.vnote_issues(r'$x_{\mathrm{ns}}=8.55\ \mathrm{m}$'+'\n$$\nT=0\n$$'), [])
        for bad in [r'\(x=1\)', '$ x $', 'δe', '$$x$$', '$x']:
            self.assertTrue(run.vnote_issues(bad), bad)

    def test_kinematic_zero_and_bad_inputs(self):
        self.assertTrue(np.array_equal(geom.kinematic_features([0, 0, 0]), np.zeros((1, 17))))
        for bad in [[1, 2], [1, float('nan'), 3]]:
            with self.assertRaises(ValueError): geom.kinematic_features(bad)

    def test_kinematic_full_rank_and_synthetic_recovery(self):
        rng = np.random.default_rng(24)
        x = np.vstack([[0, 0, 0], rng.uniform([-40, -15, 0], [40, 15, 2500], (60, 3))])
        f = geom.kinematic_features(x)
        self.assertEqual(np.linalg.matrix_rank(f), 17)
        weights = rng.normal(size=(17, 9))
        values = f@weights
        fitted = np.linalg.lstsq(f, values, rcond=None)[0]
        self.assertLess(np.max(np.abs(f@fitted-values)), 1e-12)

    def test_explicit_profile_and_mex_lock(self):
        folder = PROJECT/'matlab/rt_morph_coopt'
        c = (folder/'rtm_rk4_source.m').read_text(encoding='utf-8')
        self.assertIn('mexLock()', c)
        self.assertIn('p[17]', c)
        self.assertNotIn('t<=8)', c)
        source = (folder/'rtm_matlab_simulate.m').read_text(encoding='utf-8')
        self.assertIn('rtm_command(t,cfg.profile)', source)
        source = (folder/'rtm_profile.m').read_text(encoding='utf-8')
        self.assertIn('[20 1 1.5 10.5 11 20]', source)
        self.assertIn('[15 1 1.5 8 8.5 15]', source)

    def test_control_margin_release_table(self):
        from DOE_Calcu_process import analyze_ch3_control_margins as cm
        details = pd.DataFrame([dict(
            strategy='P_F^R* (Knee)', Mach=4.0, LD_ratio=1.1, J_Ck=0.2,
            all_feasible=True, no_saturation=True, trim_elevator_deg=-15.0,
            elevator_peak_deg=30.0, aileron_peak_deg=10.0, rudder_peak_deg=12.0,
            elevator_rate_peak_deg_s=45.0, aileron_rate_peak_deg_s=50.0, rudder_rate_peak_deg_s=40.0,
            detLN=2e-4, Cn_beta_dyn=0.05, LCDP=-0.05,
            GM_e_dB=10.0, GM_a_dB=8.0, GM_r_dB=12.0,
            PM_e_deg=55.0, PM_a_deg=48.0, PM_r_deg=62.0,
        )])
        tzero = pd.DataFrame([dict(
            strategy='P_F^R* (Knee)', Mach=4.0,
            tzero_2in_de_da_rhp_count=1, tzero_2in_de_da_max_real=0.5,
            tzero_3in_sq_rhp_count=0, tzero_3in_sq_max_real=0.0,
        )])
        out = cm.build_margin_table(details, tzero=tzero)
        self.assertAlmostEqual(out.loc[0, 'trim_de_margin_deg'], 5.0)
        self.assertAlmostEqual(out.loc[0, 'dyn_de_margin_deg'], 10.0)
        self.assertAlmostEqual(out.loc[0, 'dyn_da_rate_margin_deg_s'], 10.0)
        self.assertAlmostEqual(out.loc[0, 'GM_min_dB'], 8.0)
        self.assertAlmostEqual(out.loc[0, 'PM_min_deg'], 48.0)
        self.assertEqual(int(out.loc[0, 'tzero_2in_de_da_rhp_count']), 1)
        self.assertEqual(int(out.loc[0, 'tzero_3in_sq_rhp_count']), 0)


if __name__ == '__main__':
    unittest.main()
