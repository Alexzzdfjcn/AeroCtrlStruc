
from Nastran.output_layout import open_result, read_result_text
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.structure_trim import (actual_mass, derivative_contributions, native_mass_check,
    run_rebuilt_trim, trim_config, with_reference_origin, write_actual_cg_constraints,
    _read_structure)
from Nastran.trim_diagnostics import write_trim_audit
from Nastran.caero_model import write_trim_solution_summary


class StructureTrimTests(unittest.TestCase):
    def test_gate_failure_never_prepares_or_invokes_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            for prepared in ({'status': 'SECTION_GEOMETRY_INFEASIBLE'},
                             {'status': 'PASS', 'gate_status': 'FAIL'},
                             {'status': 'PASS'},
                             {'status': 'PASS', 'gate_status': 'PASS',
                              'verification_gates': {'geometry': 'PASS', 'static': 'FAIL', 'modal': 'PASS'}}):
                with self.subTest(prepared=prepared), \
                     patch('Nastran.structure_trim.run_nastran', side_effect=AssertionError('solver')), \
                     patch('Nastran.structure_trim.prepare_job', side_effect=AssertionError('prepare')):
                    result = run_rebuilt_trim(SimpleNamespace(), prepared, Path(directory), True)
                    self.assertEqual('NOT_RUN', result['status'])
                    self.assertEqual([], result['summaries'])
                    for filename in result['artifacts'].values():
                        with open_result(Path(filename), encoding='utf-8-sig', newline='') as stream:
                            self.assertEqual([], list(csv.DictReader(stream)))

    def test_actual_mass_has_no_reference_79t_dependency(self):
        prepared = {'masses': {'rebuilt': {'mass_kg': 15000., 'cg_m': [16., 0., .2]}}}
        self.assertEqual((15000., (16., 0., .2)), actual_mass(prepared, 'rebuilt'))
        for mass in (0., -1., float('nan'), float('inf')):
            prepared['masses']['rebuilt']['mass_kg'] = mass
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                actual_mass(prepared, 'rebuilt')

    def test_self_weight_config_clears_mass_selection_and_uses_new_cg(self):
        original = ProjectConfig.from_json('project_config_sol144_ma4.json')
        original.extra_case_control_lines_sol144 = ['NSM = 42', 'LABEL = NEW']
        new = trim_config(original, Path('output/test'), (15., .2, .3))
        self.assertEqual('', new.active_mass_case)
        self.assertEqual({}, new.mass_cases)
        self.assertEqual((15., .2, .3), new.reference_point)
        self.assertEqual(['LABEL = NEW'], new.extra_case_control_lines_sol144)
        self.assertEqual(4., new.aepress_mach)
        self.assertAlmostEqual(13123.768934002761, new.q_inf)
        self.assertEqual({'PITCH', 'URDD5', 'ANGLEA'},
                         {r['label'] for r in new.resolved_trim_variables})
        self.assertEqual('reference_79t', original.active_mass_case)

    def test_aeros_and_monitor_frame_moves_to_actual_cg(self):
        model = SimpleNamespace(bodies=[], fuselage_aerodynamics_enabled=False,
            patches=[SimpleNamespace(component_name=str(i)) for i in range(9)],
            aeros_reference_origin=(17., 0., 0.), aeros_rcsid=800001,
            coordinate_cards=[['CORD2R', 800001, 0, 17., 0., 0., 17., 0., -1., 16., 0., 0.],
                              ['CORD2R', 5, 0, 0., 0., 0., 0., 0., 1., 1., 0., 0.]])
        actual = with_reference_origin(model, (15., .1, .2), SimpleNamespace(trim_reference_frame='naca'))
        self.assertEqual((15., .1, .2), actual.aeros_reference_origin)
        frame = next(c for c in actual.coordinate_cards if c[1] == 800001)
        self.assertEqual([15., .1, .2], frame[3:6])
        self.assertEqual([15., .1, -.8], frame[6:9])
        self.assertEqual(17., model.coordinate_cards[0][3])

    def test_real_cg_constraint_relations_release_heave_and_pitch(self):
        from pyNastran.bdf.bdf import BDF
        from Nastran.trim_support import trim_reference_equations
        structure = BDF(debug=False)
        for nid, point in ((1318, (1., 0., 0.)), (1066, (3., 0., 0.)), (2261, (2., 1., 0.))):
            structure.add_grid(nid, point)
        cg = (2., .2, .3)
        mesh = SimpleNamespace(nodes=[SimpleNamespace(structural_nid=nid, xyz=n.xyz)
                                      for nid, n in structure.nodes.items()])
        expected = trim_reference_equations(mesh, (1318, 1066, 2261), cg)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'constraints.bdf'
            actual = write_actual_cg_constraints(structure, cg, SimpleNamespace(spc_id=1), path)
            self.assertTrue(np.allclose(expected, actual))
            deck = BDF(debug=False)
            deck.read_bdf(str(path), punch=True, xref=False)
            self.assertEqual(['3', '3'], deck.suport[0].Cs)
            self.assertEqual(35, deck.params['SUPDOF'].values[0])
            self.assertNotIn('CONM', read_result_text(path))

    def test_self_weight_structure_rejects_added_mass(self):
        from pyNastran.bdf.bdf import BDF
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'struct.bdf'
            model = BDF(debug=False)
            model.add_grid(1, [0., 0., 0.])
            model.add_conm2(1, 1, 50.)
            model.write_bdf(str(path), size=16)
            with self.assertRaisesRegex(ValueError, 'concentrated'):
                _read_structure(path)

    def test_no_active_mass_case_weight_audit_uses_actual_mass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = SimpleNamespace(diagnostics_dir_path=root, active_mass_case='', mass_cases={},
                trim_case_type='fixed_alpha_pitch_trim', trim_control_surface='single_component',
                trim_angle_of_attack_deg=10., control_surface_trim_angle_limit_deg=30.,
                sol144_aesmeth=None, sol144_aesmaxit=None, sol144_iter_parameter_override=False)
            mass, factor = 500., .25
            text = ('5001 ANGLEA RIGID BODY FIXED 1.745329E-01 RADIANS\n'
                    '5003 URDD3 RIGID BODY FREE -2.500000E-01 LOAD FACTOR\n'
                    '6001 ELEV CONTROL SURFACE FREE -1.000000E-01 RADIANS\n')
            for name in ('TOTAL', 'LOAD000'):
                text += f'MONITOR POINT NAME = {name}\n'
                for axis in ('CX', 'CY', 'CZ', 'CMX', 'CMY', 'CMZ'):
                    value = mass*9.80665*factor if axis == 'CZ' else 0.
                    text += f'{axis} 0.000000E+00 {value:.6E}\n'
            f06 = root/'trim.f06'
            f06.write_text(text)
            write_trim_solution_summary(f06, root/'trim_solution_summary.csv')
            caero = SimpleNamespace(monitor_components={'LOAD000': 'elev'},
                aeros_reference_origin=(15., .1, .2), aeros_reference_values=(8., 15., 80.))
            result = write_trim_audit(f06, caero, config, actual_mass_kg=mass)
            with open_result(result['trim_moment_balance_csv'], newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual('PASS', row['status'])
            self.assertEqual(mass, float(row['mass_kg']))
            self.assertEqual('ACTUAL_STRUCTURAL_MASS', row['mass_source'])
            self.assertAlmostEqual(mass*9.80665*.25, float(row['required_upward_force_N']))
            self.assertEqual({}, config.mass_cases)
            for bad_mass in (0., float('nan')):
                with self.subTest(mass=bad_mass), self.assertRaises(ValueError):
                    write_trim_audit(f06, caero, config, actual_mass_kg=bad_mass)

    def test_native_mass_and_cg_print_precision_check(self):
        mass, cg = 500., (2., .1, .2)
        matrix = np.zeros((6, 6))
        matrix[:3, :3] = np.eye(3)*mass
        matrix[1, 5] = mass*cg[0]
        matrix[0, 5] = -mass*cg[1]
        matrix[0, 4] = mass*cg[2]
        text = 'G R I D   P O I N T   W E I G H T   G E N E R A T O R\nREFERENCE POINT = 0\n'
        text += '\n'.join('* '+' '.join(f'{v:.6E}' for v in row)+' *' for row in matrix)
        rows = native_mass_check(text, mass, cg)
        self.assertEqual(6, len(rows))
        self.assertTrue(all(row['status'] == 'PASS' for row in rows))
        self.assertTrue(any(row['status'] == 'FAIL' for row in native_mass_check(text, 79000., cg)))
        self.assertTrue(any(row['status'] == 'FAIL' for row in native_mass_check(text, mass, (3., .1, .2))))

    def test_no_run_prepares_without_solver_for_all_jobs(self):
        config = ProjectConfig.from_json('project_config_sol144_ma4.json')
        prepared = {'status': 'PASS', 'gate_status': 'PASS',
                    'masses': {key: {'mass_kg': 1000., 'cg_m': [15., 0., .1]}
                               for key in ('baseline', 'rebuilt')}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('baseline', 'rebuilt'):
                path = root/(name+'.bdf')
                path.write_text('$ prepared structural source\n')
                prepared[name+'_bdf'] = path
            with patch('Nastran.structure_trim.run_nastran', side_effect=AssertionError('solver')), \
                 patch('Nastran.structure_trim.prepare_job') as prepare:
                result = run_rebuilt_trim(config, prepared, root/'results', False)
            self.assertEqual('PREPARED', result['status'])
            self.assertEqual(6, prepare.call_count)
            self.assertEqual(2, len(result['summaries']))

    def test_native_derivative_reconstruction_preserves_small_increment(self):
        summary = json.loads(read_result_text(Path('output/MA37_Ma4_AoA10_sol144/sol144_analysis_summary.json')))
        rows = derivative_contributions({'directory': summary['final_directory']}, 'historical_79t')
        sums = {row['coefficient']: row for row in rows if row['variable'] == 'SUM'}
        self.assertEqual({'CZ', 'CMY'}, set(sums))
        self.assertTrue(all(row['status'] == 'PASS' for row in sums.values()))
        self.assertAlmostEqual(-1.7787008022e-5, sums['CZ']['increment_contribution'], places=13)
        self.assertTrue(all(row['scope'] == 'HISTORICAL_MASS_CASE' for row in rows))


if __name__ == '__main__':
    unittest.main()
