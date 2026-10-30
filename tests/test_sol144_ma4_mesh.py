
from Nastran.output_layout import open_result, read_result_text
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Nastran import sol144_ma4 as ma4


def case(directory, value=100.):
    return dict(directory=str(Path(directory).resolve()), trim={
        'ELEV': {'value_deg': value}, 'URDD3': {'value': value}},
        coefficients=[dict(coordinate_system=system, coefficient=axis,
            rigid=value, elastic_total=value, elastic_increment=value)
            for system,axis in [('WIND','CL'),('WIND','CD'),('BODY','CMY')]])


class Ma4MeshAcceptanceTests(unittest.TestCase):
    def test_strict_five_percent_and_unchanged_solver_tolerance(self):
        before, after = case('before'), case('after', 104.)
        with patch('Nastran.caero_convergence.derivative_values', return_value={}):
            self.assertTrue(all(r['status'] == 'PASS' for r in ma4.comparison_rows(before, after, 1, 4)))
            self.assertTrue(any(r['status'] == 'FAIL' for r in
                ma4.comparison_rows(before, after, 4, 4, mesh=False)))
            at_limit = ma4.comparison_rows(before, case('after', 105.), 1, 4)
        self.assertTrue(all(r['status'] == 'FAIL' for r in at_limit))

    def test_near_zero_uses_existing_absolute_limits(self):
        for label, units, baseline, difference in [('ELEV','deg',.2,.1),
                ('URDD3','g',.01,.001), ('CZ_ANGLEA','per_rad',0.,1e-4),
                ('BODY_CMY_elastic_total','coefficient',0.,1e-8)]:
            row = dict(label=label, units=units, baseline_value=baseline,
                       absolute_difference=difference)
            self.assertEqual('PASS', ma4.mesh_criterion(row)['status'])
            self.assertEqual('ABSOLUTE', row['criterion'])
            row['absolute_difference'] = difference*1.001
            self.assertEqual('FAIL', ma4.mesh_criterion(row)['status'])

    def test_last_pair_can_pass_despite_failed_coarse_history(self):
        cases = [case('coarse'), case('middle'), case('fine')]
        history = [dict(refined_directory=cases[1]['directory'], status='FAIL'),
                   dict(refined_directory=cases[2]['directory'], status='PASS')]
        self.assertTrue(ma4.mesh_accepted(cases, history))
        self.assertTrue(ma4.mesh_accepted(cases[-2:], history[-1:]))
        self.assertFalse(ma4.mesh_accepted(cases[-1:], history[-1:]))
        self.assertFalse(ma4.mesh_accepted(cases, []))

    def test_existing_only_route_precedes_all_generation_and_solver_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [root/'mesh_456', root/'pilot_1824', root/'mesh_7296', root/'tolerance_1e-9']
            states = [case(paths[0], 100.), case(paths[1], 110.),
                      case(paths[2], 114.4), case(paths[3], 114.4)]
            summary = dict(flight_condition=ma4.FLIGHT, consecutive_passes=0,
                           case_directories=[str(p) for p in paths], final_directory=str(paths[-1]))
            (root/'sol144_analysis_summary.json').write_text(json.dumps(summary), encoding='utf-8')
            config = SimpleNamespace(output_dir_path=root)
            forbidden = AssertionError('Existing-data evaluation must not generate or solve a model.')
            with patch.object(ma4, 'supplied_config', return_value=config), \
                    patch.object(ma4, 'verify_existing_hashes'), \
                    patch.object(ma4, 'read_existing_case', side_effect=states), \
                    patch.object(ma4, 'publish_results') as publish, \
                    patch('Nastran.caero_convergence.derivative_values', return_value={}), \
                    patch.object(ma4, 'prepare_pilot', side_effect=forbidden), \
                    patch.object(ma4, 'run_mesh_verification', side_effect=forbidden), \
                    patch.object(ma4, 'solve_case', side_effect=forbidden), \
                    patch.object(ma4, 'evaluate_case', side_effect=forbidden), \
                    patch.object(ma4, 'run_nastran', side_effect=forbidden), \
                    patch('sys.argv', ['sol144_ma4', '--evaluate-existing', '--run']):
                ma4.main()
            result = json.loads(read_result_text(root/'sol144_analysis_summary.json'))
            self.assertEqual('PASS', result['status'])
            self.assertEqual(.05, result['mesh_relative_limit'])
            self.assertNotIn('consecutive_passes', result)
            self.assertEqual(3, result['completed_levels'])
            publish.assert_called_once()
            with open_result(root/'sol144_mesh_convergence.csv', encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(any(r['status']=='FAIL' for r in rows if r['refined_boxes']=='1824'))
            self.assertTrue(all(r['status']=='PASS' for r in rows if r['refined_boxes']=='7296'))

    def test_invalid_flight_condition_does_not_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'sol144_analysis_summary.json').write_text(json.dumps(dict(flight_condition={})))
            with patch.object(ma4, 'publish_results') as publish, self.assertRaises(ValueError):
                ma4.evaluate_existing(SimpleNamespace(output_dir_path=root))
            publish.assert_not_called()

    def test_changed_diagnostic_number_cannot_hide_behind_unchanged_raw_string(self):
        from tests.test_sol144_aerodynamic_results import coefficient_table
        from Nastran.sol144_results import aerodynamic_coefficients

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            diagnostics = root/'diagnostics'
            diagnostics.mkdir()
            text = coefficient_table() + '\nEND OF JOB\n' + '\n'.join([
                '1 ANGLEA FIXED 1.745329E-01 RADIANS',
                '2 ELEV FREE -7.000000E-02 RADIANS',
                '3 URDD3 FREE -2.000000E-01 LOAD FACTOR'])
            (root/'main_sol144.f06').write_text(text)
            (root/'main_sol144.f04').write_text('NORMAL END')
            (root/'main_sol144.log').write_text('Nastran Aero - ZONA51\nMSC Nastran finished')
            for name in ['trim_acceptance.csv','sol144_extraction_validation.csv']:
                ma4.write_csv(diagnostics/name, [dict(status='PASS')])
            ma4.write_csv(diagnostics/'trim_solution_summary.csv', [
                dict(label=label, state=state, value=value, units=units)
                for label,state,value,units in [('ANGLEA','FIXED',.1745329,'RADIANS'),
                    ('ELEV','FREE',-.07,'RADIANS'),('URDD3','FREE',-.2,'LOAD FACTOR')]])
            rows = aerodynamic_coefficients(text)
            rows[0]['rigid'] = 99.
            ma4.write_csv(diagnostics/'sol144_aerodynamic_coefficients.csv', rows)
            trim = SimpleNamespace(mach=ma4.FLIGHT['mach'], q=ma4.FLIGHT['dynamic_pressure_Pa'],
                labels=['ANGLEA'], uxs=[.1745329])
            deck = SimpleNamespace(read_bdf=lambda *a,**kw: None, trims={1:trim},
                aeros=SimpleNamespace(rcsid=0,sref=2.,cref=3.,bref=4.))
            with patch('pyNastran.bdf.bdf.BDF', return_value=deck), self.assertRaisesRegex(
                    ValueError, 'coefficient value differs'):
                ma4.read_existing_case(SimpleNamespace(trim_id=1), root)


if __name__ == '__main__':
    unittest.main()
