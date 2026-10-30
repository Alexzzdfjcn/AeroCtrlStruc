import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.wingbox_stiffness import (dependent_dofs, extract_wing, fit_motion,
    localize_interface, prepare_clamp, relative_motion, section_forces, write_structure)
from Nastran.wingbox_section_theory import connect_reference_walls, integrate_section


class WingboxStiffnessTest(unittest.TestCase):
    def test_distributed_resultants_and_work_conjugate_fit(self):
        xyz = np.array([[-2., 3., -.2], [2., 3., -.2], [2., 3., .2], [-2., 3., .2]])
        q = np.array([.02, -.01, .003, .001, -.002, .004])
        u = q[:3]+np.cross(q[3:], xyz-xyz.mean(axis=0))
        motion, residual = fit_motion(xyz, u)
        np.testing.assert_allclose(motion, q, atol=1e-14)
        self.assertLess(residual, 1e-15)
        force, moment = np.array([0., 0., 1000.]), np.array([0., -200., 0.])
        f = section_forces(xyz, force, moment)
        np.testing.assert_allclose(f.sum(axis=0), force, atol=1e-9)
        np.testing.assert_allclose(np.cross(xyz-xyz.mean(axis=0), f).sum(axis=0), moment, atol=1e-9)
        self.assertAlmostEqual(float(np.sum(f*u)), float(np.r_[force, moment] @ motion))
        with self.assertRaises(ValueError):
            fit_motion([[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]], np.zeros((3, 3)))

    def test_root_motion_and_left_right_twist_sign(self):
        root, tip = np.array([0., 2., 0.]), np.array([4., 7., 0.])
        q = np.array([.01, -.02, .03, .003, -.001, .002])
        qt = np.r_[q[:3]+np.cross(q[3:], tip-root)+[0., 0., .004], q[3:]+[0., .005, 0.]]
        np.testing.assert_allclose(relative_motion(root, q, tip, qt), [0., 0., .004, 0., .005, 0.], atol=1e-14)
        for sign in (-1, 1):
            xyz = np.array([[-1., sign*7., -.2], [1., sign*7., -.2], [0., sign*7., .2]])
            u = np.cross([0., sign*.01, 0.], xyz-xyz.mean(axis=0))
            self.assertAlmostEqual(fit_motion(xyz, u)[0][4]*sign, .01)

    def patch_model(self):
        m = BDF(debug=False)
        for nid, xyz in enumerate([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]], 1):
            m.add_grid(nid, xyz)
        m.add_grid(10, [0., 0., 0.])
        m.add_rbe3(100, 10, '123456', [1.], ['123'], [[1, 2, 3, 4]])
        return m

    def test_um_changes_only_m_set_and_roundtrips_msc_continuations(self):
        m = self.patch_model()
        before = copy.deepcopy(m.rigid_elements[100])
        record = prepare_clamp(m, [10])
        e = m.rigid_elements[100]
        self.assertEqual(record['um_reassigned'], [100])
        self.assertEqual((e.refgrid, e.refc, e.weights, e.comps, e.Gijs),
                         (before.refgrid, before.refc, before.weights, before.comps, before.Gijs))
        self.assertEqual(len(dependent_dofs(e)), 6)
        self.assertFalse(dependent_dofs(e) & {(10, c) for c in range(1, 7)})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'structure.bdf'
            write_structure(m, p)
            current = BDF(debug=False); current.read_bdf(str(p), punch=True, xref=False)
            self.assertEqual(dependent_dofs(current.rigid_elements[100]), dependent_dofs(e))

    def test_localization_preserves_components_and_rejects_collinear_patch(self):
        m = self.patch_model()
        for n in m.nodes.values():
            n.xyz[1] += 1.
        measurements = {'right': {'sign': 1, 'material_nodes': {10}, 'stations': [
            {'name': 'root', 'center': [0., 0., 0.]},
            {'name': 'interface', 'center': [0., 1., 0.]},
            {'name': 'tip', 'center': [0., 2., 0.]}]}}
        changes = localize_interface(m, measurements)
        self.assertEqual(changes[0]['new_supports'], 3)
        self.assertEqual(m.rigid_elements[100].refc, '123456')
        self.assertTrue(set(m.rigid_elements[100].Gijs[0]) <= {1, 2, 3, 4})

    def test_algebraically_redundant_clamps_are_implied_not_added_twice(self):
        m = self.patch_model()
        m.add_grid(11, [0., 0., 0.])
        m.add_rbe3(101, 11, '123456', [1.], ['123'], [[1, 2, 3, 4]])
        record = prepare_clamp(m, [10, 11])
        self.assertEqual(record['implied_clamp_dofs'], 6)
        self.assertEqual(record['fixed_dofs'], 6)

    def test_um_with_four_grids_has_complete_msc_logical_rows(self):
        m = self.patch_model()
        m.rigid_elements[100].Gmi = [1, 2, 3, 4]
        m.rigid_elements[100].Cmi = ['1', '2', '3', '123']
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'structure.bdf'
            write_structure(m, p)
            current = BDF(debug=False); current.read_bdf(str(p), punch=True, xref=False)
            self.assertEqual(current.rigid_elements[100].Gmi, [1, 2, 3, 4])
            self.assertEqual(current.rigid_elements[100].Cmi, ['1', '2', '3', '123'])

    def test_shared_pid_does_not_import_carrythrough_as_wing(self):
        m = BDF(debug=False)
        for n in range(1, 10):
            m.add_grid(n, [float(n % 3), float(n//3), .1*(n % 2)])
        m.add_ctria3(1, 6, [1, 2, 3])
        m.add_ctria3(2, 130, [4, 5, 6])
        m.add_ctria3(3, 130, [4, 5, 6])
        m.add_ctria3(4, 2, [1, 2, 3])
        roles = {2: ('internal_wing_rib_panel', ('l_wing',)),
                 3: ('internal_wing_root_carrythrough_web', ('l_wing', 'fuselage'))}
        local, clamp = extract_wing(m, roles, 'left')
        self.assertEqual(set(local.elements), {1, 2})
        self.assertEqual(set(clamp), set(range(1, 7)))
        m.add_rbe3(20, 1, '123', [1.], ['123'], [[2, 3, 9]])
        with self.assertRaisesRegex(ValueError, 'cannot be silently dropped'):
            extract_wing(m, roles, 'left')

    def test_closed_two_cell_torsion_and_bending_integrals(self):
        e, g, t = 70e9, 26e9, .006
        contour = [[-1., -.5], [1., -.5], [1., .5], [-1., .5], [-1., -.5]]
        segments = [dict(a=np.array(a), b=np.array(b), E=e, G=g, t=t, skin=True)
                    for a, b in zip(contour[:-1], contour[1:])]
        single = integrate_section(segments)
        segments.append(dict(a=np.array([0., -.5]), b=np.array([0., .5]), E=e, G=g, t=t, skin=False))
        multi = integrate_section(segments)
        self.assertEqual(multi['cell_count'], 2)
        self.assertAlmostEqual(multi['GJ_Nm2']/((8/3)*g*t), 1.)
        self.assertAlmostEqual(single['EI_x_Nm2']/(e*t*(1+1/6)), 1.)
        self.assertGreater(multi['EI_x_Nm2'], single['EI_x_Nm2'])

    def test_kinematic_wall_links_add_no_material_area(self):
        e, g, t = 70e9, 26e9, .006
        contour = [[-1., -.5], [1., -.5], [1., .5], [-1., .5], [-1., -.5]]
        segments = [dict(a=np.array(a), b=np.array(b), E=e, G=g, t=t, skin=True)
                    for a, b in zip(contour[:-1], contour[1:])]
        segments.append(dict(a=np.array([0., -.475]), b=np.array([0., .475]), E=e, G=g,
            t=t, skin=False, support_a=True, support_b=True))
        reference, links, unresolved = connect_reference_walls(segments)
        self.assertEqual(len(links), 2)
        self.assertFalse(unresolved)
        values = integrate_section(reference)
        self.assertEqual(values['cell_count'], 2)
        self.assertAlmostEqual(values['EA_N']/(e*t*(6+.95)), 1.)
        self.assertAlmostEqual(values['GJ_Nm2']/((8/3)*g*t), 1.)

    def test_failed_entry_clears_only_its_owned_analysis_outputs(self):
        from Nastran.wingbox_stiffness import run_stiffness
        c = ProjectConfig.from_json('project_config_sol101_shell_wingbox_stiffness.json')
        with tempfile.TemporaryDirectory() as d:
            c.output_dir = d
            analysis = Path(d)/'results_analysis'
            analysis.mkdir()
            (analysis/'analysis_summary.json').write_text('{"status":"PASS"}')
            (analysis/'stiffness_summary.csv').write_text('stale result')
            (analysis/'user_note.txt').write_text('keep this')
            with patch('Nastran.wingbox_stiffness.source_data', side_effect=ValueError('source incomplete')):
                with self.assertRaisesRegex(ValueError, 'source incomplete'):
                    run_stiffness(c, run_requested=True)
            self.assertEqual(json.loads((analysis/'analysis_summary.json').read_text())['status'], 'FAIL')
            self.assertFalse((analysis/'stiffness_summary.csv').exists())
            self.assertTrue((analysis/'user_note.txt').exists())

    def test_near_coincident_shells_excludes_normal_adjacent_panels(self):
        from Nastran.wingbox_stiffness_results import near_coincident_shells
        m = BDF(debug=False)
        m.add_mat1(1, 70e9, None, .33)
        m.add_pshell(1, 1, .006)
        for nid, xyz in enumerate([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.],
                                  [.001,0.,.001],[1.001,0.,.001],[.001,1.,.001]],1):
            m.add_grid(nid, xyz)
        m.add_ctria3(1, 1, [1,2,3]); m.add_ctria3(2, 1, [2,4,3])
        self.assertEqual(near_coincident_shells(m)['near_coincident_shell_pair_count'], 0)
        m.add_ctria3(3, 1, [5,6,7])
        self.assertEqual(near_coincident_shells(m)['near_coincident_shell_pair_count'], 1)

    def test_config_and_early_dispatch_do_not_generate_aero_model(self):
        c = ProjectConfig.from_json('project_config_sol101_shell_wingbox_stiffness.json')
        self.assertFalse(c.sol144_enabled or c.sol103_enabled or c.sol145_enabled)
        import main
        with tempfile.TemporaryDirectory() as d:
            c.output_dir = d
            with patch('Nastran.wingbox_stiffness.run_stiffness', return_value={'status': 'PREPARED_NOT_RUN'}) as run:
                with patch.object(main, '_load_input_datasets', side_effect=AssertionError('generic generation called')):
                    main.run_case_from_config(c, run_sol144=True)
                run.assert_called_once_with(c, run_requested=True)


if __name__ == '__main__':
    unittest.main()
