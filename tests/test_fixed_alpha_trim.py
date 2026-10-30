
from Nastran.output_layout import open_result, read_result_text
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from config import ProjectConfig
from Nastran.caero_model import write_caero_trim, write_trim_solution_summary
from Nastran.case_control import write_main_sol144_caero


class FixedAlphaTrimTests(unittest.TestCase):
    def config(self, directory, **overrides):
        payload = json.loads(read_result_text(Path('project_config.json'), encoding='utf-8'))
        payload.update(trim_case_type='fixed_alpha_pitch_trim', trim_angle_of_attack_deg=10.,
                       trim_variables=[{'label': 'PITCH', 'value': 0.},
                                       {'label': 'URDD5', 'value': 0.}],
                       sol144_aesmeth='ITER', sol144_aestol=1e-8, sol144_aesmaxit=100)
        payload.update(overrides)
        path = Path(directory)/'config.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        return ProjectConfig.from_json(path)

    def test_fixed_angle_card_leaves_elevator_and_load_factor_free(self):
        from pyNastran.bdf.bdf import BDF
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            path = Path(directory)/'trim.bdf'
            write_caero_trim(SimpleNamespace(controls=[]), config, path)
            model = BDF(debug=False)
            model.read_bdf(str(path), punch=True, xref=False)
            trim = model.trims[config.trim_id]
            values = dict(zip(trim.labels, trim.uxs))
            self.assertEqual({'ANGLEA', 'PITCH', 'URDD5'}, set(values))
            self.assertAlmostEqual(math.radians(10.), values['ANGLEA'])
            self.assertEqual(0., values['PITCH'])
            self.assertEqual(0., values['URDD5'])

    def test_conflicting_or_duplicate_trim_values_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            for extra in ({'label': 'URDD3', 'value': -1.},
                          {'label': 'ELEV', 'value': 0.},
                          {'label': 'ANGLEA', 'value': 0.},
                          {'label': 'PITCH', 'value': 0.}):
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    self.config(directory, trim_variables=[{'label': 'PITCH', 'value': 0.},
                                {'label': 'URDD5', 'value': 0.}, extra])
            with self.assertRaises(ValueError):
                self.config(directory, trim_angle_of_attack_deg=float('nan'))

    def test_solver_cards_do_not_bypass_singularities(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            path = Path(directory)/'main.bdf'
            write_main_sol144_caero(config, path, 'structure.bdf', 'coupling.bdf',
                                    'constraints.bdf', 'aero.bdf', 'trim.bdf')
            text = read_result_text(path)
            self.assertIn('PARAM,AESMETH,ITER', text)
            self.assertIn('PARAM,AESTOL,1e-08', text)
            self.assertIn('PARAM,AESMAXIT,100', text)
            self.assertNotIn('BAILOUT', text)
            self.assertIn('COMPILE AEFBS SOUIN=MSCSOU NOLIST', text)
            self.assertIn('AESMAXIT=100 $', text)
            self.assertIn('AESTOL=1.000000000000E-08 $', text)
            self.assertIn('DIAG 50', text)

    def test_fixed_angle_and_free_load_factor_units(self):
        text = ('5001 ANGLEA RIGID BODY FIXED 1.745329D-01 RADIANS\n'
                '5003 URDD3 RIGID BODY FREE -2.750000E-01 LOAD FACTOR\n'
                '6001 ELEV CONTROL SURFACE FREE -1.000000E-01 RADIANS\n')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trim.f06'
            path.write_text(text)
            output = write_trim_solution_summary(path, Path(directory)/'summary.csv')
            with open_result(output, newline='') as stream:
                rows = {r['label']: r for r in csv.DictReader(stream)}
            self.assertEqual({'ANGLEA', 'URDD3', 'ELEV'}, set(rows))
            self.assertEqual('FIXED', rows['ANGLEA']['state'])
            self.assertAlmostEqual(10., float(rows['ANGLEA']['value_deg']), places=5)
            self.assertEqual('', rows['URDD3']['value_deg'])
            self.assertAlmostEqual(.275, float(rows['URDD3']['normal_load_factor']))

    def test_matrix_filter_is_not_confused_with_structural_singularity(self):
        from Nastran.trim_diagnostics import numerical_stability
        filter_text = ('*** USER WARNING MESSAGE 6731 (SDCBOD)\n'
                       'STATISTICS FOR SYMMETRIC DECOMPOSITION OF DATA BLOCK KSQYY FOLLOW\n'
                       '*** USER WARNING MESSAGE 7839 (UDSFRS)\n'
                       '*** USER INFORMATION MESSAGE 9038 (AEFBS)\n'
                       'STATIC AEROELASTIC ANALYSIS HAS REQUIRED 3 ITERATIONS FOR LOAD AEP3.\n'
                       'THE MAXIMUM EPSILON FOR THE LAST ITERATION IS 2.000000E-09\n')
        config = SimpleNamespace(sol144_aesmeth=None, sol144_aesmaxit=None)
        warnings, checks, metrics = numerical_stability(filter_text, config)
        self.assertTrue(all(w['classification'] == 'RITZ_BASIS_FILTER' for w in warnings))
        self.assertFalse(any(c['status'] == 'FAIL' for c in checks))
        structural_text = filter_text.replace('KSQYY', 'KLL')
        warnings, checks, _ = numerical_stability(structural_text, config)
        self.assertTrue(any(c['status'] == 'FAIL' for c in checks))
        config.sol144_aesmeth = 'ITER'
        config.sol144_aesmaxit = 100
        bad = filter_text.split('*** USER INFORMATION MESSAGE 9038')[0]
        _, checks, _ = numerical_stability(bad, config)
        self.assertTrue(any(c['status'] == 'FAIL' for c in checks))

    def test_fixed_alpha_balance_uses_solved_load_factor_not_one_g(self):
        from Nastran.trim_diagnostics import write_trim_audit
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory)
            config.output_dir = directory
            config.diagnostics_dir_path.mkdir(parents=True, exist_ok=True)
            root = config.diagnostics_dir_path
            text = ('5001 ANGLEA RIGID BODY FIXED 1.745329E-01 RADIANS\n'
                    '5003 URDD3 RIGID BODY FREE -2.500000E-01 LOAD FACTOR\n'
                    '6001 ELEV CONTROL SURFACE FREE -1.000000E-01 RADIANS\n'
                    'FOR STATIC AERO ITERATIVE SOLUTION, 3 ITERATIONS USED FOR MATRIX AEP3 '
                    'MAXIMUM LOAD EPSILON IS 2.000000E-09\n'
                    'SUPPORTED BY THE SUPDOF PARAMETER: TZ, MY\n'
                    'MA37 ITER SETTINGS: MAXIT 100 TOL 1.000000E-08\n'
                    '*50* AT ITERATION 3 MAX. ERROR IS 5.000000E-09\n')
            force = .25 * 79000 * 9.80665
            for name in ('TOTAL', 'LOAD000'):
                text += f'MONITOR POINT NAME = {name}\n'
                for axis in ('CX', 'CY', 'CZ', 'CMX', 'CMY', 'CMZ'):
                    value = force if axis == 'CZ' else 0.
                    text += f'{axis} 0.000000E+00 {value:.6E}\n'
            f06 = root/'trim.f06'
            f06.write_text(text)
            write_trim_solution_summary(f06, root/'trim_solution_summary.csv')
            caero = SimpleNamespace(monitor_components={'LOAD000': 'elev'},
                aeros_reference_origin=(0., 0., 0.), aeros_reference_values=(8., 15., 80.))
            write_trim_audit(f06, caero, config)
            with open_result(root/'trim_acceptance.csv', newline='') as stream:
                checks = {r['check']: r for r in csv.DictReader(stream)}
            self.assertEqual('PASS', checks['fixed_alpha_force_and_pitch_balance']['status'])
            self.assertEqual('PASS', checks['fixed_alpha_trim_variables']['status'])
            self.assertEqual('PASS', checks['static_aeroelastic_equation_residual']['status'])
            self.assertEqual('PASS', checks['effective_iteration_controls']['status'])

    def test_bad_iteration_residual_prevents_successful_solver_stage(self):
        from unittest.mock import Mock, patch
        from Nastran.analysis_sequence import SolverStages
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = SimpleNamespace(output_dir_path=root, diagnostics_dir_path=root,
                aerodynamic_source='caero_dlm', sol144_aesmeth='ITER', sol144_aesmaxit=100)
            f06 = root/'main_sol144.f06'
            f06.write_text('FOR STATIC AERO ITERATIVE SOLUTION, 100 ITERATIONS USED FOR MATRIX AEP3 '
                           'MAXIMUM LOAD EPSILON IS 2.000000E-03\n')
            result = SimpleNamespace(output_files={'f06': f06}, returncode=0,
                                     has_fatal=False, timed_out=False, elapsed_seconds=1.)
            stages = SolverStages(config, Mock(return_value=result))
            with patch('Nastran.analysis_sequence.validate_solver_op2'):
                with self.assertRaisesRegex(ValueError, 'numerical validation'):
                    stages.run(144)
            self.assertEqual('FAIL', stages.rows[-1]['status'])

    def test_legacy_one_g_configuration_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config(directory, trim_case_type='symmetric_level_flight_1g',
                trim_variables=[{'label': 'PITCH', 'value': 0.},
                                {'label': 'URDD3', 'value': -1.},
                                {'label': 'URDD5', 'value': 0.}],
                sol144_aesmeth=None, sol144_aestol=None, sol144_aesmaxit=None,
                sol144_iter_parameter_override=False)
            self.assertEqual(['PITCH', 'URDD3', 'URDD5'],
                             [r['label'] for r in config.resolved_trim_variables])
            self.assertIsNone(config.sol144_aesmeth)
            path = Path(directory)/'legacy.bdf'
            write_main_sol144_caero(config, path, 'structure.bdf', 'coupling.bdf',
                                    'constraints.bdf', 'aero.bdf', 'trim.bdf')
            self.assertNotIn('COMPILE AEFBS', read_result_text(path))

    def test_solver_settings_and_acceleration_units_are_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            for values in ({'sol144_aesmeth': 'UNKNOWN'}, {'sol144_aestol': 0.},
                           {'sol144_aestol': float('nan')}, {'sol144_aesmaxit': 1.5},
                           {'trim_acceleration_units': 1.}):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    self.config(directory, **values)

    def test_mesh_convergence_compares_load_factors_as_g_not_degrees(self):
        from Nastran.caero_convergence import convergence_rows
        config = SimpleNamespace(trim_case_type='fixed_alpha_pitch_trim')
        rows = convergence_rows({'ANGLEA': 10., 'ELEV': -.01, 'URDD3': -.01},
                                {'ANGLEA': 10., 'ELEV': -.02, 'URDD3': -.0105}, config)
        self.assertEqual(['ELEV', 'URDD3'], [r['label'] for r in rows])
        self.assertEqual('g', rows[1]['units'])
        self.assertTrue(all(r['status']=='PASS' for r in rows))

    def test_tolerance_that_did_not_take_effect_is_not_accepted(self):
        from Nastran.trim_diagnostics import numerical_stability
        config = SimpleNamespace(sol144_aesmeth='ITER', sol144_aesmaxit=100,
                                 sol144_aestol=1e-9, sol144_iter_parameter_override=True)
        text = ('MA37 ITER SETTINGS: MAXIT 100 TOL 1.000000E-09\n'
                '*50* AT ITERATION 3 MAX. ERROR IS 8.854752E-07\n'
                '3 ITERATIONS USED FOR MATRIX AEP3 MAXIMUM LOAD EPSILON IS 4.274361E-07\n')
        _, checks, _ = numerical_stability(text, config)
        checks = {r['check']:r for r in checks}
        self.assertEqual('PASS', checks['effective_iteration_controls']['status'])
        self.assertEqual('FAIL', checks['requested_iteration_tolerance']['status'])
        actual_format = (text.replace('TOL 1.', 'TOL1.').replace('MAX. ERROR IS ', 'MAX. ERROR IS')
                        .replace('8.854752E-07', '1.908360E-12'))
        _, checks, _ = numerical_stability(actual_format, config)
        self.assertTrue(all(r['status'] == 'PASS' for r in checks))


if __name__ == '__main__':
    unittest.main()
