
from Nastran.output_layout import open_result, read_result_text
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import triangulate

from config import ProjectConfig
from Nastran.analysis_sequence import (SolverStages, solution_order, validate_solver_op2,
                                       prepare_latest_diagnostics, register_diagnostics)
from Nastran.caero_geometry import fitted_strips, planform_reference
from Nastran.caero_model import build_caero_model, _reference_coordinate, validate_caero_coupling
from Nastran.trim_support import select_trim_references


def triangles(polygon):
    return [tuple((x, y, 0.) for x, y in list(t.exterior.coords)[:3])
            for t in triangulate(polygon) if polygon.covers(t)]


class PlanformTests(unittest.TestCase):
    def test_full_elevator_crosses_centerline(self):
        strips, region, summary = fitted_strips(triangles(Polygon(
            [(28.3, -1.5), (30., -1.5), (30., 1.5), (28.3, 1.5)])))
        self.assertAlmostEqual(5.1, summary['caero_area_m2'])
        self.assertAlmostEqual(-1.5, min(s[0] for s in strips))
        self.assertAlmostEqual(1.5, max(s[1] for s in strips))

    def test_concave_region_and_narrow_corner_are_not_bridged(self):
        polygon = Polygon([(0, 0), (4, 0), (4, .48), (2, .50), (4, .52),
                           (4, 1), (0, 1)])
        strips, _, summary = fitted_strips(triangles(polygon))
        self.assertTrue(any(s[1] - s[0] < .03 for s in strips))
        self.assertLess(summary['missing_area_ratio'], 1e-5)
        for strip in strips:
            self.assertLess(strip[-1].difference(polygon.buffer(1e-7)).area, 1e-6)

    def test_disconnected_intervals_preserve_empty_space(self):
        pieces = [Polygon([(x, 0), (x+1, 0), (x+1, 1), (x, 1)]) for x in (0, 3)]
        strips, _, summary = fitted_strips(sum((triangles(p) for p in pieces), []))
        self.assertEqual(2, len(strips))
        self.assertAlmostEqual(2, summary['caero_area_m2'])

    def test_reference_chord_combines_wing_and_aileron(self):
        regions = [Polygon([(a, -2), (b, -2), (b, 2), (a, 2)]) for a,b in ((0,2),(2,3))]
        cref, bref, sref = planform_reference(regions)
        self.assertAlmostEqual(3, cref)
        self.assertAlmostEqual(4, bref)
        self.assertAlmostEqual(12, sref)

    def test_ma37_all_zones_and_single_real_control_surface(self):
        from project_io.surface_reader import read_surface_mesh
        from mesh.mesh_preprocess import prepare_surface_mesh
        config = ProjectConfig.from_json('project_config.json')
        config.reference_point = (17.1233711122, .0000766897, .1009336788)
        mesh = prepare_surface_mesh(read_surface_mesh(config.input_mesh_path, config.input_format),
                                    config, mesh_role='structural')
        model = build_caero_model(mesh, config)
        self.assertEqual(9, len(model.component_fit_rows))
        self.assertEqual(9, len(model.monitor_components))
        self.assertFalse(model.bodies)
        self.assertEqual(['elev'], [c.left_component for c in model.controls])
        self.assertIsNone(model.controls[0].right_aelist_id)
        for row in model.component_fit_rows:
            self.assertLess(row['area_error_ratio'], .03)
            self.assertLess(row['boundary_fit_error_ratio'], .01)
        elev = [p for p in model.patches if p.component_name == 'elev']
        self.assertAlmostEqual(5.1, sum(p.area for p in elev), places=5)
        boxes = [b for p in model.patches for b in p.box_ids]
        self.assertEqual(len(boxes), len(set(boxes)))
        self.assertAlmostEqual(81.60033817, model.aeros_reference_values[2], places=4)


class SequenceTests(unittest.TestCase):
    def test_naca_reference_keeps_1g_upward_in_global_coordinates(self):
        card = _reference_coordinate(10, (17.,0.,1.), 'naca')
        origin = np.asarray(card[3:6]); zaxis=np.asarray(card[6:9])-origin
        xaxis = np.asarray(card[9:12])-origin
        self.assertTrue(np.allclose(-zaxis, [0.,0.,1.]))
        self.assertTrue(np.allclose(np.cross(zaxis,xaxis), [0.,1.,0.]))

    def test_material_json_integer_is_written_as_real(self):
        from config import MaterialProperties
        self.assertIsInstance(MaterialProperties(youngs_modulus=70000000000).youngs_modulus, float)

    def test_standalone_override_is_retained(self):
        from main import _apply_solution_override
        config = ProjectConfig.from_json('project_config.json')
        _apply_solution_override(config, 'sol103')
        self.assertEqual([103], solution_order(config))
        self.assertFalse(config.sol144_enabled)
        _apply_solution_override(config, 'sol144')
        self.assertEqual([144], solution_order(config))
        self.assertFalse(config.sol103_enabled)

    def test_real_eigrl_and_shared_structural_includes(self):
        from Nastran.case_control import write_main_sol103, write_main_sol144_caero
        from Nastran.analysis_sequence import write_shared_structure_check
        config = ProjectConfig.from_json('project_config.json')
        with tempfile.TemporaryDirectory() as directory:
            config.output_dir = directory
            root = Path(directory)
            config.diagnostics_dir_path.mkdir(parents=True,exist_ok=True)
            for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf'):
                (root/name).write_text('$ shared\n')
            files = {'main_sol103':root/'main_sol103.bdf','main_sol144':root/'main_sol144.bdf'}
            write_main_sol103(config,files['main_sol103'],'structure_model_modal.bdf',
                              'surface_beam_modal_coupling.bdf','structure_constraints_modal.bdf')
            write_main_sol144_caero(config,files['main_sol144'],'structure_model_modal.bdf',
                                    'surface_beam_modal_coupling.bdf','structure_constraints_trim.bdf',
                                    'caero_aerodynamic_model.bdf','caero_trim.bdf')
            text = read_result_text(files['main_sol103'])
            self.assertNotIn('CAERO',text)
            self.assertNotIn('TRIM',text)
            self.assertIn('EIGRL,1,-1.0',read_result_text(files['main_sol144']))
            self.assertTrue(write_shared_structure_check(config,files).exists())

    def test_order_and_failure_prevent_trim(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(analysis_solution='sol103_then_sol144',
                                     output_dir_path=Path(directory), diagnostics_dir_path=Path(directory))
            runner = Mock(side_effect=ValueError('modal failure'))
            stages = SolverStages(config, runner)
            with self.assertRaisesRegex(ValueError, 'modal failure'):
                for sol in solution_order(config):
                    stages.run(sol)
            self.assertEqual(1, runner.call_count)
            self.assertEqual('main_sol103.bdf', runner.call_args.kwargs['bdf_filename'])
            self.assertEqual('FAIL', stages.rows[0]['status'])

    def test_unreadable_op2_and_wrong_rigid_count_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'main_sol103.op2'
            result = SimpleNamespace(output_files={'op2':path})
            config = SimpleNamespace(modal_min_first_elastic_hz=2., sol103_reference_first_elastic_hz=9.3347)
            with self.assertRaisesRegex(ValueError, 'current OP2'):
                validate_solver_op2(result, 103, config)
            path.touch()
            op2 = SimpleNamespace(eigenvectors={1:SimpleNamespace(mode_cycles=[0.]*7+[9.3347])})
            with patch('pyNastran.op2.op2.read_op2', return_value=op2):
                with self.assertRaisesRegex(ValueError, 'rigid-mode'):
                    validate_solver_op2(result, 103, config)
            op2.eigenvectors[1].mode_cycles = [0.]*6+[9.3347, 12.]
            with patch('pyNastran.op2.op2.read_op2', return_value=op2):
                validate_solver_op2(result, 103, config)

    def test_new_wing_box_uses_physical_rigid_modes_without_legacy_frequency_target(self):
        from pyNastran.bdf.bdf import BDF, CaseControlDeck
        from Nastran.beam_shell_connections import rigid_patch_matrix

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            points = np.array([(x, y, z) for x in range(4) for y in range(3) for z in (0., 1.)])
            model = BDF(debug=False)
            model.sol = 103
            model.case_control_deck = CaseControlDeck(['SUBCASE 1', 'METHOD=1', 'BEGIN BULK'])
            for nid, point in enumerate(points, 1):
                model.add_grid(nid, point)
            model.write_bdf(root/'main_sol103.bdf')
            op2_path = root/'main_sol103.op2'
            op2_path.touch()
            result = SimpleNamespace(output_files={'op2': op2_path})
            mapping, _ = rigid_patch_matrix(points, points.mean(axis=0))
            basis, _ = np.linalg.qr(mapping, mode='complete')
            data = np.zeros((50, len(points), 6))
            data[:, :, :3] = basis[:, :50].T.reshape(50, len(points), 3)
            table = SimpleNamespace(data=data, modes=np.arange(1, 51),
                node_gridtype=np.column_stack((np.arange(1, len(points)+1), np.ones(len(points)))))
            config = SimpleNamespace(shell_wingbox_generation_enabled=True, output_dir_path=root,
                modal_min_first_elastic_hz=2., sol103_reference_first_elastic_hz=9.3347)
            for last_rigid in (.0005, .0012):
                with self.subTest(last_rigid_frequency=last_rigid):
                    frequencies = np.r_[np.linspace(.00001, .0004, 5), last_rigid, np.linspace(5., 40., 44)]
                    table.mode_cycles = frequencies
                    records = {i+1: dict(mode=i+1, frequency_hz=f, eigenvalue=(2*np.pi*f)**2,
                                        generalized_mass=1.) for i, f in enumerate(frequencies)}
                    records[1]['eigenvalue'] *= -1
                    with patch('pyNastran.op2.op2.read_op2', return_value=SimpleNamespace(eigenvectors={1: table})), \
                         patch('Nastran.flutter_search.read_modal_eigenvalues_f06', return_value=records):
                        validate_solver_op2(result, 103, config)
                        saved = table.data[5].copy()
                        table.data[5] = table.data[0]
                        with self.assertRaisesRegex(ValueError, 'physical'):
                            validate_solver_op2(result, 103, config)
                        table.data[5] = saved

    def test_managed_diagnostics_leave_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'results_analysis'
            root.mkdir()
            config = SimpleNamespace(diagnostics_dir_path=root)
            managed = root / 'caero_zone_coverage.csv'
            managed.write_text('old')
            unrelated = root / 'user_notes.csv'
            unrelated.write_text('keep')
            register_diagnostics(config, {'geometry': managed})
            prepare_latest_diagnostics(config)
            self.assertFalse(managed.exists())
            self.assertTrue(unrelated.exists())

    def test_trim_references_are_independent_and_full_rank(self):
        nodes = [SimpleNamespace(structural_nid=i+1, zone_name='fuslage', xyz=(x,y,z))
                 for i,(x,y,z) in enumerate([(3,0,1),(7,0,1),(5,2,0),(9,-2,0),(0,0,1)])]
        mesh = SimpleNamespace(nodes=nodes, components=[SimpleNamespace(component_name='fuselage', zone_name='fuslage')])
        beam = SimpleNamespace(modal_rbe3_connections=[SimpleNamespace(refgrid=5)],
                               modal_rbe2_connections=[SimpleNamespace(dependent_nids=[4])])
        a,b,c,condition = select_trim_references(mesh, beam)
        self.assertEqual(3, len({a,b,c}))
        self.assertFalse({a,b,c} & {4,5})
        self.assertTrue(np.isfinite(condition))
        from Nastran.trim_support import trim_reference_equations
        from Nastran.beam_shell_connections import rigid_patch_matrix
        relations = trim_reference_equations(mesh,(a,b,c),(5.,0.,0.))
        matrix,_ = rigid_patch_matrix([nodes[n-1].xyz for n in (a,b,c)],(5.,0.,0.))
        selected = matrix[[0,1,2,4,5,8]]
        for column in (2,4):
            self.assertTrue(np.allclose(selected[[0,1,3,5],column],
                                         relations @ selected[[2,4],column]))

    def test_monitor_load_parser_keeps_dimensional_elastic_airloads(self):
        from Nastran.trim_diagnostics import monitor_loads
        text = 'MONITOR POINT NAME = TOTAL COMPONENT = ALLAERO\n'
        text += '\n'.join(f' {axis} 1.000000E+00 2.000000E+00'
                           for axis in ('CX','CY','CZ','CMX','CMY','CMZ'))
        result = monitor_loads(text)['TOTAL']
        self.assertTrue(np.allclose(result[:,1],2.))

    def test_trim_audit_reads_two_column_aerodynamic_monitors(self):
        from Nastran.trim_diagnostics import write_trim_audit
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'trim_solution_summary.csv').write_text(
                'label,value_deg\nANGLEA,5\nELEV,-10\n', encoding='utf-8')
            weight = 79000 * 9.80665
            text = ''
            for name, fz in (('LOAD000', weight/2), ('TOTAL', weight)):
                text += f'MONITOR POINT NAME = {name} COMPONENT = ALLAERO\n'
                for axis in ('CX','CY','CZ','CMX','CMY','CMZ'):
                    value = fz if axis == 'CZ' else 0.
                    text += f' {axis} 0.000000E+00 {value:.6E}\n'
            f06 = root/'main_sol144.f06'
            f06.write_text(text, encoding='utf-8')
            config = SimpleNamespace(diagnostics_dir_path=root,
                active_mass_case='reference',
                mass_cases={'reference':SimpleNamespace(target_total_mass_kg=79000)},
                control_surface_trim_angle_limit_deg=30.)
            caero = SimpleNamespace(monitor_components={'LOAD000':'l_wing'},
                aeros_reference_origin=(0.,0.,0.), aeros_reference_values=(8.,15.,80.))
            write_trim_audit(f06, caero, config)
            with open_result(root/'trim_acceptance.csv', newline='') as stream:
                checks = {row['check']:row for row in csv.DictReader(stream)}
            self.assertEqual('PASS', checks['1g_force_and_pitch_balance']['status'])
            self.assertEqual('PASS', checks['component_monitor_coverage']['status'])
            self.assertEqual('PASS', checks['solver_numerical_conditioning']['status'])
            f06.write_text(text + '\n*** USER WARNING MESSAGE 7839 (UDSFRS) tiny factor terms\n',
                           encoding='utf-8')
            write_trim_audit(f06, caero, config)
            with open_result(root/'trim_acceptance.csv', newline='') as stream:
                checks = {row['check']:row for row in csv.DictReader(stream)}
            self.assertEqual('FAIL', checks['solver_numerical_conditioning']['status'])

    def test_pointed_caero_chord_exceeds_numerical_zero(self):
        strips,region,summary = fitted_strips(triangles(Polygon([(0,0),(1,1),(0,1)])))
        minimum = min(min(s[3]-s[2],s[5]-s[4]) for s in strips)
        self.assertGreater(minimum,1e-5)
        self.assertLess(summary['area_error_ratio'],.03)
        self.assertLess(summary['boundary_fit_error_ratio'],.01)

    def test_thin_spline_strip_has_a_well_conditioned_patch(self):
        from Nastran.caero_model import _surface_spline_nodes, CaeroPatch
        points=[(0,0,0),(.2,.001,0),(.4,0,0),(0,.2,0),(.4,.2,0)]
        nodes=[SimpleNamespace(structural_nid=i+1,xyz=p) for i,p in enumerate(points)]
        patch=CaeroPatch('tail',1,1,(0,0,0),(0,.001,0),.4,.4,1,2,[1,2],1,1,1,.0004)
        ids=_surface_spline_nodes(nodes,patch)
        coordinates=np.asarray([nodes[n-1].xyz[:2] for n in ids])
        singular=np.linalg.svd(coordinates-coordinates.mean(axis=0),compute_uv=False)
        self.assertGreaterEqual(singular[1]/singular[0],.03)


if __name__ == '__main__':
    unittest.main()
