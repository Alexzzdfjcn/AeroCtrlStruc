import math
import tempfile
import unittest
from pathlib import Path

from Nastran.sol144_ma4 import FLIGHT, supplied_config
from Nastran.sol144_results import aerodynamic_coefficients, extract_aerodynamic_results, print_half_width


def coefficient_table():
    rows = []
    for system, axes in [('BODY', ['CX', 'CY', 'CZ', 'CMX', 'CMY', 'CMZ']),
                         ('WIND', ['CD', 'CY-WIND', 'CL', 'CM-ROLL', 'CM-PITCH', 'CM-YAW'])]:
        for axis in axes:
            rows.append(f'{system} {axis} 1.000000E-01 2.000000E-03 N/A N/A 0.000000E+00 1.020000E-01')
    return 'AERODYNAMIC MONITOR POINT TOTAL VEHICLE COEFFICIENTS:\n' + '\n'.join(rows)


class NativeAerodynamicResultsTests(unittest.TestCase):
    def test_rigid_plus_increment_is_elastic_total(self):
        rows = aerodynamic_coefficients(coefficient_table())
        self.assertEqual(12, len(rows))
        self.assertAlmostEqual(.002, rows[0]['elastic_increment'])
        self.assertAlmostEqual(.102, rows[0]['elastic_total'])
        self.assertNotAlmostEqual(rows[0]['elastic_increment'], rows[0]['elastic_total'])

    def test_inertial_coefficients_are_not_aerodynamic_coefficients(self):
        text = coefficient_table().replace('N/A N/A', '1.000000E-02 N/A', 1)
        with self.assertRaises(ValueError):
            aerodynamic_coefficients(text)

    def test_incomplete_or_multiple_states_fail(self):
        text = coefficient_table()
        for candidate in ('\n'.join(text.splitlines()[:-1]), text + '\n' + text):
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                aerodynamic_coefficients(candidate)

    def test_inconsistent_decomposition_fails(self):
        text = coefficient_table().replace('1.020000E-01', '1.030000E-01', 1)
        with self.assertRaises(ValueError):
            aerodynamic_coefficients(text)

    def test_printing_precision_is_propagated(self):
        self.assertAlmostEqual(5e-8, print_half_width('1.000000E-01'))
        self.assertAlmostEqual(5e-10, print_half_width('-2.000000D-03'))

    def test_supplied_flight_condition_is_not_replaced_by_altitude(self):
        config = supplied_config('project_config_sol144_ma4.json')
        self.assertEqual(4., config.aepress_mach)
        self.assertAlmostEqual(1207.2228, config.v_inf)
        self.assertAlmostEqual(13123.768934002761, config.q_inf)
        self.assertEqual(.01801, config.rho_inf)
        values = {r['label']: r['value'] for r in config.resolved_trim_variables}
        self.assertEqual({'ANGLEA', 'PITCH', 'URDD5'}, set(values))
        self.assertAlmostEqual(math.radians(10.), values['ANGLEA'])
        self.assertEqual(10000., FLIGHT['altitude_label_m'])

    def test_monitor_second_column_is_total_and_internal_monitor_is_excluded(self):
        from pyNastran.bdf.bdf import BDF

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = BDF(debug=False)
            model.add_cord2r(1, [0.,0.,0.], [0.,0.,-1.], [-1.,0.,0.])
            model.add_aeros(3., 4., 2., acsid=0, rcsid=1)
            for name in ('LOAD000', 'TOTAL'):
                model.add_monpnt1(name, name, '123456', 'ALLAERO', [0.,0.,0.], cp=1, cd=0)
            model.write_bdf(str(root/'aero.bdf'))
            trim = BDF(debug=False)
            trim.add_trim(1, 4., 10., ['ANGLEA','PITCH','URDD5'], [0.,0.,0.])
            trim.write_bdf(str(root/'caero_trim.bdf'))
            lines = ['AERODYNAMIC MONITOR POINT TOTAL VEHICLE COEFFICIENTS:']
            for system, axes in [('BODY', ['CX','CY','CZ','CMX','CMY','CMZ']),
                                 ('WIND', ['CD','CY-WIND','CL','CM-ROLL','CM-PITCH','CM-YAW'])]:
                for axis in axes:
                    rigid, increment = ((-1.,-.1) if axis == 'CZ' else
                                        (1.,.1) if axis == 'CL' else
                                        (.1,-.1) if axis in {'CMY','CM-PITCH'} else (0.,0.))
                    lines.append(f'{system} {axis} {rigid:.6E} {increment:.6E} N/A N/A 0.000000E+00 {rigid+increment:.6E}')
            for name in ('AEROSG2D','LOAD000','TOTAL'):
                lines.extend([f'MONITOR POINT NAME = {name}', 'AXIS RIGID AIR ELASTIC REST.'])
                for axis, rigid, elastic in [('CX',0.,0.), ('CY',0.,0.), ('CZ',20.,22.),
                                             ('CMX',0.,0.), ('CMY',6.,0.), ('CMZ',0.,0.)]:
                    lines.append(f'{axis} {rigid:.6E} {elastic:.6E}')
            lines.append('END OF JOB')
            (root/'result.f06').write_text('\n'.join(lines))
            coefficients, loads, checks = extract_aerodynamic_results(root/'result.f06', root/'aero.bdf',
                dict(dynamic_pressure_Pa=10., angle_of_attack_deg=0.), root/'results')
            total = next(r for r in loads if r['monitor']=='TOTAL' and r['quantity']=='FZ')
            self.assertEqual(22., total['elastic_total'])
            self.assertEqual(2., total['elastic_increment'])
            self.assertEqual(12, len(loads))
            self.assertEqual({'LOAD000','TOTAL'}, {r['monitor'] for r in loads})
            pitch = next(r for r in coefficients if r['coefficient']=='CMY')
            self.assertEqual(-.1, pitch['elastic_increment'])
            self.assertTrue(all(r['status']=='PASS' for r in checks))

            # A prescribed load factor leaves ANGLEA free in the TRIM card.
            trim = BDF(debug=False)
            trim.add_trim(1, 4., 10., ['PITCH', 'URDD3', 'URDD5'], [0., -1., 0.])
            trim.write_bdf(str(root/'caero_trim.bdf'))
            with self.assertRaisesRegex(ValueError, 'actual native ANGLEA'):
                extract_aerodynamic_results(root/'result.f06', root/'aero.bdf',
                    dict(dynamic_pressure_Pa=10.), root/'results')
            _, _, free_checks = extract_aerodynamic_results(root/'result.f06', root/'aero.bdf',
                dict(dynamic_pressure_Pa=10.), root/'results', native_alpha_rad=0.,
                native_alpha_half_width_rad=5e-8)
            self.assertTrue(all(r['status'] == 'PASS' for r in free_checks))
            self.assertGreater(next(r['angle_print_bound'] for r in free_checks
                if r['check'] == 'body_to_wind_CL_elastic_total'), 0.)


if __name__ == '__main__':
    unittest.main()
