import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from DOE_Calcu_process import analyze_ma37b_morph_doe_61_unpowered as ana


class MorphDoe61UnpoweredAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom, cls.aero, cls.m00_f, cls.plan, cls.r1_cfg, cls.ref_ld = ana.load_inputs()
        cls.anchored, cls.native_single, cls.anc_checks = ana.build_anchored_and_native_models(
            cls.geom, cls.aero, cls.m00_f
        )

    def test_steiner_and_common_reference_conservation(self):
        err = ana.verify_steiner_against_csv(self.geom)
        self.assertLess(err, 1e-8)
        self.assertLess(self.anc_checks['max_reference_roundtrip_error'], 1e-12)
        self.assertLess(self.anc_checks['max_wrench_conservation_error'], 1e-10)
        self.assertLess(self.anc_checks['max_single_sided_central_diff'], 1e-12)
        self.assertLess(self.anc_checks['max_zero_elevator_continuity_error'], 1e-12)

    def test_m00_exact_regression_against_matlab_prescreen(self):
        reg = ana.verify_m00_against_matlab_prescreen(self.anchored, self.geom, self.ref_ld)
        self.assertEqual(reg['status'], 'PASSED')
        self.assertEqual(reg['checked_rows'], 440)
        self.assertLess(reg['max_abs_error'], 1e-10)

    def test_rsm_recovers_exact_synthetic_quadratic(self):
        rng = np.random.default_rng(7)
        rows = []
        for idx in range(1, 61):
            sf = float(rng.uniform(-40.0, 40.0))
            hl = float(rng.uniform(0.0, 2500.0))
            tl = float(rng.uniform(-25.0, 30.0))
            z1 = sf / 40.0
            z2 = (hl - 1250.0) / 1250.0
            z3 = (tl - 2.5) / 27.5
            y_val = 2.0 + 3.5 * z1 - 1.2 * z2 + 4.0 * z3 + 0.8 * z1**2 - 0.5 * z2 * z3
            for ma in ana.MACHS:
                rows.append(dict(
                    track='fluent_anchored_single_sided', x_ns_m=7.739, Mach=ma, case=f'M{idx:02d}',
                    m_wing_SF_deg=sf, m_wing_HL_mm=hl, tail_deg=tl,
                    trim_elevator_deg=y_val, trim_alpha_deg=5.0, LD=2.0, SM=0.05,
                    Cn_beta_dynamic=0.1, LCDP=0.05, Cm_delta_e_neg=-0.1, Cm_delta_e_pos=-0.1, Cl_delta_a=0.02,
                ))
        rsm = ana.fit_sensitivity_rsm(rows, 7.739)
        row = next(r for r in rsm if r['Mach'] == 4.0 and r['response'] == 'trim_elevator_deg')
        self.assertAlmostEqual(row['R2_quadratic'], 1.0, places=10)
        self.assertAlmostEqual(row['Q2_loocv_quadratic'], 1.0, places=10)
        self.assertAlmostEqual(row['b_SF2'], 0.8, places=10)
        self.assertAlmostEqual(row['b_HL_tail'], -0.5, places=10)
        self.assertGreater(row['delta_R2_nonlin'], 0.0)

    def test_cli_parser_defaults_and_flags(self):
        parser = ana.build_parser()
        a0 = parser.parse_args([])
        self.assertEqual(Path(a0.output_dir), ana.DEFAULT_OUTPUT)
        self.assertFalse(a0.skip_figures)
        a1 = parser.parse_args(['--output-dir', 'tmp_out', '--skip-figures'])
        self.assertEqual(a1.output_dir, 'tmp_out')
        self.assertTrue(a1.skip_figures)


if __name__ == '__main__':
    unittest.main()
