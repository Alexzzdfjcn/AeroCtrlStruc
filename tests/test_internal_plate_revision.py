import copy
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran import internal_plate_mesh as mesh
from Nastran import internal_plate_revision as revision
from Nastran.shell_thickness_revision import FLIGHT, read_bulk
from Nastran.structure_sections import _model_mass
from Nastran.trim_diagnostics import numerical_stability


def box_model():
    model = BDF(debug=False)
    model.punch = True
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    for pid in (2, 13000012, 13000022):
        model.add_pshell(pid, 1, .004, mid2=1, mid3=1, z1=-.002, z2=.002)
    roles = {}
    for pid, offset in ((13000012, 0.), (13000022, 2.)):
        ids = []
        for x, y, sign in ((0, 0, -1), (.2, 0, -1), (.2, .2, -1), (0, .2, -1),
                           (0, 0, 1), (.2, 0, 1), (.2, .2, 1), (0, .2, 1)):
            nid = len(model.nodes)+1
            model.add_grid(nid, [x+offset, y, .1*x+sign*.04+offset])
            ids.append(nid)
        for face in ((0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
                     (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
                     (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)):
            eid = len(model.elements)+1
            model.add_ctria3(eid, pid, [ids[i] for i in face])
            roles[eid] = ('central_plate', ('fuselage',))
    for p in ((-.1, -.1, .3), (.4, -.1, .3), (-.1, .4, .3)):
        model.add_grid(len(model.nodes)+1, p)
    eid = len(model.elements)+1
    model.add_ctria3(eid, 2, [17, 18, 19])
    roles[eid] = ('skin_shell', ('fuselage',))
    model.add_rbe3(100, 1, '123456', [1.], ['123'], [[17, 18, 19]])
    model.add_rbe3(101, 5, '123456', [1.], ['123'], [[17, 18, 19]])
    return model, roles


def config_at(root):
    return ProjectConfig.from_dict(dict(analysis_solution='internal_plate_revision', output_dir=str(root/'new'),
        sol144_load_epsilon_limit=1e-5, sol144_aestol=1e-8, caero_mesh_convergence_enabled=False,
        aepress_mach=4., rho_inf=.01801, v_inf=1207.2228, q_inf=13123.768934,
        trim_reference_frame='naca', trim_case_type='fixed_alpha_pitch_trim', trim_angle_of_attack_deg=10.,
        trim_variables=[dict(label='PITCH', value=0.), dict(label='URDD5', value=0.)],
        internal_plate_revision=dict(source_result_dir='old', repaired_roles='repair/roles.csv',
            caero_bundle='aero/bundle.pkl', normal_modes=50, flight_condition=FLIGHT)), config_path=root/'config.json')


class GeometryTests(unittest.TestCase):
    def test_new_plate_boundary_refines_without_moving_original_outline(self):
        from shapely.geometry import Polygon
        domain = Polygon([(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
        vertices, faces = mesh.mesh_polygon(domain, [[.5, .0001]], max_area=.05,
                                             max_steiner=5000, fixed_boundary=False)
        p = vertices[faces]
        sizes = np.abs(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]))
        edges = np.max(np.sum((p-np.roll(p, -1, axis=1))**2, axis=2), axis=1)
        self.assertLess(float((edges/sizes).max()), 20.)
        self.assertAlmostEqual(float(sizes.sum()/2), domain.area)
        self.assertTrue(np.any(np.linalg.norm(vertices-[.5, .0001], axis=1) < 1e-12))

    def test_collinear_boundary_ear_is_retriangulated_without_losing_attachment(self):
        points = np.array([[0., 0., 0.], [.5, 1e-15, 0.], [1., 0., 0.], [.5, 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        fixed, flips, worst = mesh.repair_slivers(points, faces)
        self.assertEqual(flips, 1)
        self.assertLess(worst, 10.)
        self.assertEqual(set(fixed.ravel()), set(faces.ravel()))
        p = points[fixed]
        self.assertAlmostEqual(np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1).sum(), 1.)

    def test_unfixable_degenerate_face_cannot_pass_geometry_gate(self):
        _, flips, worst = mesh.repair_slivers(np.array([[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]]), [[0, 1, 2]])
        self.assertEqual(flips, 0)
        self.assertGreater(worst, 1e6)

    def test_numerical_shadow_ear_is_removed_when_all_joints_have_real_faces(self):
        points = np.array([[0., 0., 0.], [.5, 1e-15, 0.], [1., 0., 0.], [.5, 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]])
        fixed, flips, worst = mesh.repair_slivers(points, faces)
        self.assertEqual(len(fixed), 2)
        self.assertEqual(set(fixed.ravel()), {0, 1, 2, 3})
        self.assertLess(worst, 10.)

    def test_upper_lower_pairing_retains_changing_midheight(self):
        model, _ = box_model()
        surface = mesh.MidSurface(model, 13000012)
        self.assertAlmostEqual(surface.height([.15, .1]), .015)
        self.assertAlmostEqual(surface.domain.area, .04)

    def test_outline_cleanup_tolerance_is_consistent_with_height_pairing(self):
        model, _ = box_model()
        surface = mesh.MidSurface(model, 13000012)
        self.assertAlmostEqual(surface.height([-1e-5, .1]), 0.)
        with self.assertRaisesRegex(ValueError, 'original projected boundary'):
            surface.height([-.001, .1])

    def test_missing_lower_surface_is_not_silently_projected(self):
        model, _ = box_model()
        for eid in (1, 2):
            del model.elements[eid]
        with self.assertRaisesRegex(ValueError, 'pairing ambiguous'):
            mesh.MidSurface(model, 13000012).height([.1, .1])

    def test_true_projected_hole_survives_midsurface_extraction(self):
        model = BDF(debug=False)
        xy = [(0., 0.), (1., 0.), (1., 1.), (0., 1.),
              (.4, .4), (.6, .4), (.6, .6), (.4, .6)]
        for layer, z in enumerate((-.04, .04)):
            for i, (x, y) in enumerate(xy, 1):
                model.add_grid(layer*8+i, [x, y, z+.01*x])
            for i in range(4):
                j = (i+1) % 4
                for face in ((i+1, j+1, j+5), (i+1, j+5, i+5)):
                    model.add_ctria3(len(model.elements)+1, 13000012, [n+layer*8 for n in face])
        surface = mesh.MidSurface(model, 13000012)
        self.assertEqual((surface.source_holes, surface.projected_holes), (1, 1))
        self.assertAlmostEqual(surface.domain.area, .96)
        cleaned, _ = mesh.midsurface_polygon(surface.domain, [])
        self.assertEqual(len(cleaned.interiors), 1)
        with self.assertRaisesRegex(ValueError, 'projected boundary or hole'):
            surface.height([.5, .5])

    def test_single_layer_preserves_skin_and_inherits_local_source_branches(self):
        before, roles = box_model()
        result, new_roles, rows, connections = mesh.revise_mesh(before, roles)
        self.assertEqual(set(new_roles), set(result.elements))
        for pid in mesh.PLATE_PIDS:
            for e in mesh.triangles(result, pid):
                p = mesh.xyz(result, e)
                offset = 0. if pid == 13000012 else 2.
                np.testing.assert_allclose(p[:, 2], .1*(p[:, 0]-offset)+offset, atol=1e-12)
        self.assertEqual(str(before.elements[25]), str(result.elements[25]))
        self.assertTrue(connections)
        assigned = [n for row in connections for n in row['source_joint_grids']]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertLess(_model_mass(result)['mass_kg'], _model_mass(before)['mass_kg'])
        for r in connections:
            self.assertLessEqual(r['condition_number'], 1e4)
            self.assertLessEqual(r['rigid_motion_relative_residual'], 1e-9)
        self.assertEqual(before.rigid_elements[100].refgrid, 1)
        self.assertNotIn(100, result.rigid_elements)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'structure.bdf'
            result.write_bdf(str(path), size=16)
            recovered = read_bulk(path)
            mesh.check_protected(before, recovered)
            for r in connections:
                card = recovered.rigid_elements[r['eid']]
                mesh.connection_motion(recovered, card.refgrid, sorted({n for group in card.Gijs for n in group}))

    def test_hole_and_required_attachment_survive_triangulation(self):
        from shapely.geometry import Polygon, Point
        domain = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)], holes=[[(.8, .8), (1.2, .8), (1.2, 1.2), (.8, 1.2)]])
        vertices, faces = mesh.mesh_polygon(domain, [[.3, .4]], max_area=.2)
        self.assertTrue(np.any(np.linalg.norm(vertices-[.3, .4], axis=1) < 1e-12))
        self.assertTrue(all(domain.covers(Point(vertices[f].mean(axis=0))) for f in faces))

    def test_rank_deficient_local_joint_stops(self):
        model = BDF(debug=False)
        for nid, p in enumerate(((0., 0., 0.), (1., 0., 0.), (2., 0., 0.), (.5, 0., 0.)), 1):
            model.add_grid(nid, p)
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            mesh.connection_motion(model, 4, [1, 2, 3])

    def test_duplicate_dependent_grid_and_cycle_are_rejected(self):
        model, _ = box_model()
        model.add_rbe3(102, 1, '123', [1.], ['123'], [[17, 18, 19]])
        with self.assertRaisesRegex(ValueError, 'Duplicate RBE3 reference'):
            mesh.validate_connections(model)
        del model.rigid_elements[102]
        model.rigid_elements[100].Gijs = [[5, 17, 18]]
        model.rigid_elements[101].Gijs = [[1, 17, 18]]
        with self.assertRaisesRegex(ValueError, 'cycle'):
            mesh.validate_connections(model)

    def test_protected_skin_node_and_properties_cannot_change(self):
        model, _ = box_model()
        changed = copy.deepcopy(model)
        changed.nodes[17].xyz[0] += .1
        with self.assertRaisesRegex(ValueError, 'Protected GRID'):
            mesh.check_protected(model, changed)

    def test_node_order_does_not_change_mid_surface(self):
        model, _ = box_model()
        other = copy.deepcopy(model)
        other.elements = dict(reversed(list(other.elements.items())))
        a, b = mesh.MidSurface(model, 13000012), mesh.MidSurface(other, 13000012)
        for p in ((.05, .05), (.15, .1), (.1, .15)):
            self.assertAlmostEqual(a.height(p), b.height(p))

    def test_coarsening_keeps_rbe_attachment_and_material_area(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_pshell(13000009, 1, .002, mid2=1)
        roles = {}
        for j in range(9):
            for i in range(9):
                model.add_grid(1+j*9+i, [i/8., j/8., 0.])
        for j in range(8):
            for i in range(8):
                a = 1+j*9+i
                for face in ([a, a+1, a+10], [a, a+10, a+9]):
                    eid = len(model.elements)+1
                    model.add_ctria3(eid, 13000009, face)
                    roles[eid] = ('internal_wing_spar_web', ('l_wing',))
        for n, p in zip((82, 83, 84), ((0, 0, 1), (1, 0, 1), (0, 1, 1))):
            model.add_grid(n, p)
        model.add_rbe3(1000, 41, '123', [1.], ['123'], [[82, 83, 84]])
        old_rbe = str(model.rigid_elements[1000])
        rows = mesh.coarsen(model, roles)
        self.assertLess(rows[0]['after_elements'], 128)
        self.assertAlmostEqual(rows[0]['after_area_m2'], 1.)
        self.assertIn(41, {n for e in model.elements.values() for n in e.node_ids})
        self.assertEqual(old_rbe, str(model.rigid_elements[1000]))

    def test_offset_joint_uses_original_material_branch(self):
        model, roles = box_model()
        model.add_pshell(13000024, 1, .006, mid2=1)
        eid = len(model.elements)+1
        model.add_ctria3(eid, 13000024, [1, 2, 5])
        roles[eid] = ('internal_fuselage_bulkhead', ('fuselage',))
        revised, _, _, connections = mesh.revise_mesh(model, roles)
        joints = [r for r in connections if r['kind'] == 'OFFSET_ORIGINAL_MATERIAL_INTERFACE']
        self.assertTrue(joints)
        for row in joints:
            card = revised.rigid_elements[row['eid']]
            self.assertTrue({n for group in card.Gijs for n in group}.issubset({1, 2, 5}))

    def test_translation_only_original_coupling_is_not_upgraded(self):
        model, roles = box_model()
        model.rigid_elements[100].refc = '123'
        model.rigid_elements[101].refc = '123'
        _, _, _, rows = mesh.revise_mesh(model, roles)
        inherited = [r for r in rows if r['kind'] == 'INHERITED_ORIGINAL_SKIN_BRANCHES']
        self.assertTrue(inherited)
        self.assertTrue(all(r['reference_components'] == '123' for r in inherited))

    def test_separate_original_joints_with_same_plane_projection_are_retained(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_pshell(13000009, 1, .002, mid2=1)
        points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 5e-7),
                  (0, 0, 1), (1, 0, 1), (0, 1, 1)]
        for n, p in enumerate(points, 1):
            model.add_grid(n, p)
        roles = {}
        for eid, nodes in enumerate(([1, 2, 3], [2, 4, 3], [5, 3, 4], [5, 4, 2]), 1):
            model.add_ctria3(eid, 13000009, nodes)
            roles[eid] = ('internal_wing_spar_web', ('l_wing',))
        for rid, ref in ((100, 1), (101, 5)):
            model.add_rbe3(rid, ref, '123', [1.], ['123'], [[6, 7, 8]])
        rows = mesh.coarsen(model, roles)
        self.assertEqual(rows[0]['after_elements'], 4)
        self.assertIn('COINCIDENT_REQUIRED_PROJECTED_JOINTS', rows[0]['retained_reasons'])
        self.assertEqual({r.refgrid for r in model.rigid_elements.values()}, {1, 5})


class WorkflowTests(unittest.TestCase):
    def test_source_trim_epsilon_failure_does_not_reject_accepted_structure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = config_at(root)
            options = revision.settings(config)
            model, roles = box_model()
            class CurrentSizeDict(dict):
                def __len__(self):
                    return 130798
            model.elements = CurrentSizeDict(model.elements)
            source = root/'old'
            (source/'results_analysis').mkdir(parents=True)
            state = dict(modal_status='PASS', modal={'status': 'PASS'}, status='FAIL', numerical_status='FAIL',
                final_case='mesh_7296', final_directory=str(source/'mesh_7296'),
                failed_checks=[dict(check='static_aeroelastic_equation_residual')],
                mass_properties=_model_mass(model), reference_constraints=dict(supported_dofs=[(1, 3), (2, 3)]),
                sources=dict(role_records=str(root/'roles.csv'), section_records=str(root/'sections.csv')))
            path = source/'results_analysis/analysis_summary.json'
            path.write_text(json.dumps(state), encoding='utf-8')
            with patch.object(revision, '_read_structure', return_value=model), \
                 patch.object(revision, 'merge_roles', return_value=(roles, 162)), \
                 patch.object(revision, 'read_native_modal', return_value=({}, [], None)) as reader:
                result = revision.current_source(config, options)
                reader.assert_called_once()
                self.assertEqual(result[4]['source_trim_result_use'], 'NOT_REUSED')
                state['failed_checks'] = [dict(check='native_mass_failure')]
                path.write_text(json.dumps(state), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'differs from'):
                    revision.current_source(config, options)
                state['modal_status'] = 'FAIL'
                path.write_text(json.dumps(state), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'no accepted native SOL103'):
                    revision.current_source(config, options)

    def test_new_epsilon_limit_is_scoped_and_missing_iterations_fail(self):
        text = '5 ITERATIONS USED FOR MATRIX AEP3 MAXIMUM LOAD EPSILON IS 1.009912E-6'
        old = SimpleNamespace(sol144_aesmeth='ITER', sol144_aesmaxit=100)
        new = SimpleNamespace(sol144_aesmeth='ITER', sol144_aesmaxit=100, sol144_load_epsilon_limit=1e-5)
        for config, expected, limit in ((old, 'FAIL', 1e-6), (new, 'PASS', 1e-5)):
            _, checks, metrics = numerical_stability(text, config)
            check = next(r for r in checks if r['check'] == 'static_aeroelastic_equation_residual')
            self.assertEqual((check['status'], check['limit']), (expected, limit))
            self.assertEqual(metrics[0]['limit'], limit)
        self.assertEqual(numerical_stability('', new)[1][0]['status'], 'FAIL')

    def test_flight_and_output_source_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = config_at(root)
            config.output_dir = str(root/'old/child')
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                revision.settings(config)
            config.output_dir = str(root/'new')
            config.internal_plate_revision['flight_condition'] = dict(FLIGHT, altitude_m=10000.)
            with self.assertRaisesRegex(ValueError, '30 km'):
                revision.settings(config)

    def workflow(self, root, *, run_requested, fail_modal=False):
        config = config_at(root)
        model, roles = box_model()
        records = dict(source_structure=str(root/'old/structure.bdf'), role_records=str(root/'roles.csv'))
        source = (model, roles, _model_mass(model), [(17, 3), (18, 3)], records)
        def write(path, *args, **kwargs):
            path.write_text('mock bulk input')
        def mean(model, cg, config, path, supports):
            write(path)
            return dict(supported_dofs=supports)
        from Nastran import internal_plate_results
        with ExitStack() as stack:
            stack.enter_context(patch.object(revision, 'current_source', return_value=source))
            stack.enter_context(patch.object(revision, 'revise_mesh', return_value=(model, roles, [], [])))
            stack.enter_context(patch.object(revision, '_connection_rows_accepted', return_value=True))
            stack.enter_context(patch.object(revision, 'prepare_aero', return_value=None))
            stack.enter_context(patch.object(revision, 'write_mean_constraints', side_effect=mean))
            stack.enter_context(patch.object(revision, 'write_main_sol144_caero', side_effect=lambda c, p, *a: write(p)))
            stack.enter_context(patch.object(internal_plate_results, 'publish_results'))
            stack.enter_context(patch.object(internal_plate_results, 'publish_geometry'))
            stack.enter_context(patch.object(internal_plate_results, 'write_report'))
            solver = stack.enter_context(patch.object(revision, 'solve_case', side_effect=ValueError('modal mechanism')))
            result = revision.run_revision(config, run_requested=run_requested)
            return config, result, solver

    def test_prepare_does_not_solve_and_preserves_final_case_and_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, result, solver = self.workflow(Path(temporary), run_requested=False)
            solver.assert_not_called()
            self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
            self.assertEqual(result['final_case'], 'mesh_7296')
            self.assertEqual(result['mesh_status'], 'NOT_RUN')
            self.assertEqual(result['load_epsilon_limit'], 1e-5)
            self.assertIn("INCLUDE '../structure.bdf'", (config.output_dir_path/'sol103/main_sol103.bdf').read_text())
            self.assertIn('EIGRL,1,,,50,,,8.0,MASS', (config.output_dir_path/'sol103/main_sol103.bdf').read_text())
            self.assertIn('内部板', (config.output_dir_path/'任务说明.txt').read_text(encoding='utf-8'))
            self.assertNotIn('主要参数：status=', (config.output_dir_path/'任务说明.txt').read_text(encoding='utf-8'))

    def test_modal_failure_stops_trim_and_disallows_adoption(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, result, solver = self.workflow(Path(temporary), run_requested=True)
            self.assertEqual(solver.call_count, 1)
            self.assertEqual(result['status'], 'FAIL')
            self.assertEqual(result['adoption_status'], 'NOT_ADOPTED')
            self.assertIn('mechanism', result['error'])

    def test_final_gui_tag_and_mass_table_follow_native_acceptance(self):
        from Nastran import internal_plate_results as results
        from Nastran.output_layout import read_rows
        model, roles = box_model()
        mass = _model_mass(model)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = dict(numerical_status='PASS', gui={'trim_usage': 'DIAGNOSTIC_ONLY'},
                mass_before=mass, mass_properties=mass, modal={'native_mass_properties': mass})
            with patch.object(results, 'write_report'):
                results.publish_results(root, summary, model, model, roles, [], None, None)
            self.assertEqual(summary['gui']['trim_usage'], 'ACCEPTED')
            rows = read_rows(root/'results_analysis/structure_mass_comparison.csv')
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[-1]['version'], 'REVISED_NATIVE_SOL103')




if __name__ == '__main__':
    unittest.main()
