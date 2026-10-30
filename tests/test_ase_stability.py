
from Nastran.output_layout import open_result, read_result_text
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import ProjectConfig
from Nastran.ase_stability import (
    OUTPUTS, aggregate_status, compare_elastic, damping_interval, damping_ratio,
    f06_tokens, growth_status, load_evidence, root_metrics, run_stability_evaluation,
    stability_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def root(sigma, omega, *, gain=0., branch='7', baseline='7', identity='SINGLE_ROOT', root_class='ELASTIC_COMPLEX'):
    tokens = dict(sigma=f'{sigma:.7E}', omega=f'{omega:.7E}',
                  frequency=f'{abs(omega)/(2*math.pi):.7E}', g=f'{2*sigma/abs(omega):.7E}' if omega else '0.0000000E+00')
    row = dict(Kq_s=gain, branch=branch, baseline_branch=baseline,
               eigenvalue_real=float(tokens['sigma']), eigenvalue_imag=float(tokens['omega']),
               frequency_hz=float(tokens['frequency']) if omega else 0.,
               nastran_damping_g=float(tokens['g']) if omega else None,
               P_RB=0., P_EL=1., root_type='oscillatory' if omega else 'real', root_class=root_class,
               coordinate_identity=identity, matching_identity=identity, complex_mac=1., vector_origin='NATIVE_KXHH')
    return root_metrics(row, tokens)


class StabilityTests(unittest.TestCase):
    def test_damping_is_exact_and_real_roots_have_no_ratio(self):
        self.assertEqual(damping_ratio(-3., 4.), .6)
        self.assertEqual(damping_ratio(3., 4.), -.6)
        oscillatory = root(-3., 4.)
        self.assertEqual(oscillatory['nastran_damping_g'], -1.5)
        self.assertNotEqual(oscillatory['zeta'], -oscillatory['nastran_damping_g'] / 2)
        self.assertIsNone(damping_ratio(-3., 0.))
        real = root(.0005, 0., root_class='RIGID_REAL')
        self.assertIsNone(real['zeta'])
        self.assertIsNone(real['nastran_damping_g'])
        self.assertEqual(damping_interval(.0005, 0., 1e-9, 1e-9), (None, None))

    def test_printing_and_evaluation_scales_give_distinct_neutrality(self):
        r = root(-.00013834019, 349.65611)
        self.assertEqual(r['print_status'], 'STABLE')
        self.assertEqual(r['stability_status'], 'NEAR_NEUTRAL')
        self.assertGreater(r['zeta_print_lower'], 0)
        self.assertLess(r['zeta_tolerance_lower'], 0)
        self.assertGreater(r['zeta_tolerance_upper'], 0)
        for sigma in (-1e-9, 0., 1e-9):
            self.assertEqual(growth_status(sigma, 1e-9), 'NEAR_NEUTRAL')
        self.assertEqual(growth_status(1.01e-9, 1e-9), 'UNSTABLE')
        self.assertEqual(aggregate_status([]), 'NOT_PRESENT')

    def test_positive_near_neutral_root_blocks_asymptotic_stability(self):
        cases = {0.: [root(-1., 10.), root(.5e-9, 0., branch='1', baseline='1', root_class='RIGID_REAL')]}
        result = stability_metrics(cases, compare_elastic(cases))[0]
        self.assertEqual(result['FULL_PK_MODEL_STABILITY'], 'NEAR_NEUTRAL')
        self.assertFalse(result['FULL_MODEL_ASYMPTOTICALLY_STABLE'])
        self.assertEqual(result['positive_growth_representatives'], 1)
        self.assertEqual(result['MIXED_MODE_STABILITY'], 'NOT_PRESENT')

    def test_zero_gain_delta_and_permuted_native_branch_use_the_correct_reference(self):
        cases = {0.: [root(-1., 10.)], .001: [root(-1.01, 10., gain=.001, branch='99')]}
        old_comparison = {(0., '7'): dict(comparison_status='MATCHED', open_loop_branch='6',
                                         lambda_ol_real='-0.99', delta_lambda_real='-0.01'),
                          (.001, '99'): dict(comparison_status='MATCHED', open_loop_branch='6',
                                           lambda_ol_real='-0.99', delta_lambda_real='-0.02')}
        rows = compare_elastic(cases, old_comparison)
        self.assertEqual(rows[0]['delta_sigma_s_inverse'], 0.)
        self.assertEqual(rows[0]['delta_zeta'], 0.)
        self.assertAlmostEqual(rows[1]['delta_sigma_s_inverse'], -.01)
        self.assertEqual(rows[1]['zero_gain_branch'], '7')
        self.assertEqual(rows[1]['current_native_branch'], '99')

    def test_minimum_damping_and_maximum_growth_can_identify_different_modes(self):
        cases = {0.: [root(-.02, 1.), root(-.03, 100., branch='8', baseline='8')]}
        result = stability_metrics(cases, compare_elastic(cases))[0]
        self.assertEqual(result['min_zeta_zero_gain_branch'], '8')
        self.assertEqual(result['max_elastic_growth_zero_gain_branch'], '7')

    def test_subspace_matching_cannot_create_single_mode_deltas(self):
        base, current = root(-1., 10.), root(-1.01, 10., gain=.001)
        current['matching_identity'] = 'SUBSPACE'
        rows = compare_elastic({0.: [base], .001: [current]})
        self.assertIsNone(rows[1]['delta_sigma_s_inverse'])
        self.assertIsNone(rows[1]['delta_zeta'])
        self.assertFalse(rows[1]['migration_resolved'])

    def test_f06_precision_reader_stops_at_summary_end(self):
        text = ('POINT = 7 MACH NUMBER = 0.6000 DENSITY RATIO = 1.0000E+00 METHOD = PK\n'
                'KFREQ VELOCITY COMPLEX EIGENVALUE\n'
                '1.0 1.0 184.8393 -.2 1.5915494 -1.0000000E+00 1.0000000E+01\n\n'
                '1 2 3 4 5 6 7\n'
                'LESS CRITICAL REAL ROOTS\nKFREQ DAMPING COMPLEX EIGENVALUE\n'
                '0.0 0.0 5.7549780E-04 0.0\nEIGENVECTOR FROM THE\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'native.f06'
            path.write_text(text)
            tokens = f06_tokens(path)
        self.assertEqual(set(tokens), {'7', 'LESS_1'})
        self.assertEqual(tokens['LESS_1']['sigma'], '5.7549780E-04')

    def test_missing_evidence_clears_only_old_evaluation_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_stability_evaluation', q_inf=8971.365,
                output_dir='evaluation', ase_stability_evaluation={'source_dir': 'missing'}), config_path=base / 'config.json')
            config.output_dir_path.mkdir()
            for name in OUTPUTS:
                (config.output_dir_path / name).write_text('old PASS')
            keep = config.output_dir_path / 'keep.txt'
            keep.write_text('retained')
            with self.assertRaisesRegex(ValueError, '缺少评价依据'):
                run_stability_evaluation(config)
            self.assertEqual(read_result_text(keep), 'retained')
            self.assertIn('FAILED', read_result_text(config.output_dir_path / OUTPUTS[3], encoding='utf-8'))
            self.assertTrue(all((config.output_dir_path / name).read_text() == 'old PASS' for name in OUTPUTS))

    def test_config_rejects_source_output_overlap_and_other_physical_state(self):
        for output in ('output/MA37_ase', 'output/MA37_ase/stage6', 'output'):
            with self.assertRaisesRegex(ValueError, '分离'):
                ProjectConfig.from_dict(dict(analysis_solution='ase_stability_evaluation', q_inf=8971.365, output_dir=output))
        with self.assertRaisesRegex(ValueError, '8971.365'):
            ProjectConfig.from_dict(dict(analysis_solution='ase_stability_evaluation', q_inf=9000.))


class NativeStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = ROOT / 'output/MA37_ase'
        if not (cls.source / 'stage6/ase_system_roots.csv').exists():
            raise unittest.SkipTest('本机未提供冻结原生 ASE 数据。')
        cls.cases, cls.existing, cls.signs, cls.snapshot, cls.parameters = load_evidence(cls.source)
        cls.comparison = compare_elastic(cls.cases, cls.existing, cls.signs)
        cls.metrics = stability_metrics(cls.cases, cls.comparison)

    def test_native_metrics_and_original_growth_roots_are_preserved(self):
        zero = next(r for r in self.metrics if r['Kq_s'] == 0.)
        self.assertEqual(zero['min_zeta_zero_gain_branch'], '29')
        self.assertAlmostEqual(zero['zeta_e_min'], 3.956464252833711e-7, delta=1e-18)
        self.assertEqual(zero['sigma_e_max_s_inverse'], -.00013834019)
        self.assertEqual(zero['sigma_max_s_inverse'], .0005754978)
        self.assertEqual(len(self.comparison), 220)
        self.assertEqual(sum(r['positive_rigid_real_representatives'] for r in self.metrics), 16)
        for r in self.metrics:
            self.assertEqual(r['representative_roots'], 55)
            self.assertEqual(r['finite_root_count'], 102)
            self.assertEqual(r['ELASTIC_OSCILLATORY_STABILITY'], 'NEAR_NEUTRAL')
            self.assertEqual(r['FULL_PK_MODEL_STABILITY'], 'UNSTABLE')
            self.assertFalse(r['FULL_MODEL_ASYMPTOTICALLY_STABLE'])
        for r in self.comparison:
            self.assertFalse(r['migration_resolved'])
            if r['Kq_s'] == 0:
                self.assertEqual(r['delta_sigma_s_inverse'], 0.)
                self.assertEqual(r['delta_zeta'], 0.)
        positive = [r for r in self.comparison if r['Kq_s'] == .001]
        self.assertEqual(max(positive, key=lambda r: abs(r['delta_sigma_s_inverse']))['zero_gain_branch'], '21')
        self.assertEqual(max(positive, key=lambda r: abs(r['delta_zeta']))['zero_gain_branch'], '17')
        for roots in self.cases.values():
            for r in roots:
                if r['root_type'] == 'real':
                    self.assertIsNone(r['zeta'])
                    self.assertIsNone(r['nastran_damping_g'])

    def test_hash_metadata_is_optional_but_incomplete_matching_is_rejected(self):
        from Nastran.ase_stability import _table, file_hash
        def changed_hash(path):
            return 'changed' if Path(path).name == 'main_actuator.f06' else file_hash(path)
        with patch('Nastran.ase_stability.file_hash', side_effect=AssertionError('No hash ledger')):
            load_evidence(self.source)
        def incomplete_table(path):
            rows = _table(path)
            return rows[:-1] if path.name == 'ase_gain_branch_tracking.csv' else rows
        with patch('Nastran.ase_stability._table', side_effect=incomplete_table):
            with self.assertRaisesRegex(ValueError, '不完整'):
                load_evidence(self.source)
        def wrong_gain_table(path):
            rows = _table(path)
            if path.name == 'ase_system_roots.csv':
                rows[-1] = dict(rows[-1], Kq_s='.002')
            return rows
        with patch('Nastran.ase_stability._table', side_effect=wrong_gain_table):
            with self.assertRaisesRegex(ValueError, '固定五档增益'):
                load_evidence(self.source)

    def test_real_entrypoint_with_run_never_reaches_solver_or_cleanup(self):
        import main
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_stability_evaluation', q_inf=8971.365,
                output_dir=directory, ase_stability_evaluation={'source_dir': str(self.source)}))
            evidence = (self.cases, self.existing, self.signs, self.snapshot, self.parameters)
            with patch('Nastran.ase_stability.load_evidence', return_value=evidence), \
                 patch('Nastran.runner.runner.run_nastran', side_effect=AssertionError('solver')), \
                 patch('Nastran.runner.runner._solver_output_lock', side_effect=AssertionError('solver lock')), \
                 patch('Nastran.analysis_sequence.remove_obsolete_gui_files', side_effect=AssertionError('cleanup')), \
                 patch('main.prepare_surface_mesh', side_effect=AssertionError('model generation')):
                result = main.run_case_from_config(config, run_sol144=True)
            self.assertFalse(result['solver_invoked'])
            self.assertEqual(result['evaluation_status'], 'PASS')
            self.assertEqual({p.name for p in Path(directory).iterdir()}, {'results_analysis'})
            self.assertTrue(set(OUTPUTS).issubset({p.name for p in (Path(directory)/'results_analysis').iterdir()}))
            with Image.open(Path(directory)/'results_analysis'/OUTPUTS[2]) as picture:
                self.assertGreaterEqual(picture.width, 3000)
                self.assertGreaterEqual(picture.height, 1800)


if __name__ == '__main__':
    unittest.main()
