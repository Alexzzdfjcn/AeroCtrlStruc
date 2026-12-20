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


if __name__ == '__main__':
    unittest.main()
