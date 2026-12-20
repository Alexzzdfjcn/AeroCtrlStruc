"""Properties, axes, geometry rejection and shifted material self-weight."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.structure_sections import (Surface, _model_mass, beam_axes,
    nominal_area, rectangle_corners, rectangle_section, remove_added_mass,
    section_volumes_overlap, prepare_structures, _connection_audit,
    cap_shell_material_overlap, wall_offset, _shell_material_audit)


def cube_surface():
    model = BDF(debug=False)
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    model.add_pshell(1, mid1=1, t=.004)
    coordinates = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                   (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    for i, xyz in enumerate(coordinates, 1):
        model.add_grid(i, xyz)
    faces = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6),
             (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]
    for i, nodes in enumerate(faces, 1):
        model.add_ctria3(i, 1, nodes)
    return model, Surface(model, list(model.elements.values()))


class TestStructureSections(unittest.TestCase):
    def test_rectangle_200_by_40_mm_and_independent_torsion(self):
        section = rectangle_section(.008)
        self.assertAlmostEqual(section['b_m'], .2)
        self.assertAlmostEqual(section['t_m'], .04)
        self.assertAlmostEqual(section['i1_m4'], .04*.2**3/12)
        self.assertAlmostEqual(section['i2_m4'], .2*.04**3/12)
        self.assertLess(section['jt_m4'], .2*.04**3/3)
        self.assertNotAlmostEqual(section['jt_m4'], section['i1_m4']+section['i2_m4'], places=8)
        self.assertAlmostEqual(rectangle_section(1., 1.)['jt_m4'], .140577014955, places=11)

    def test_rectangle_rejects_invalid_area(self):
        for area in (0., -.1, float('nan')):
            with self.subTest(area=area), self.assertRaises(ValueError):
                rectangle_section(area)

    def test_role_areas_have_no_historical_enhancement(self):
        config = dict(internal_wing_spar_area=.008, wing_spar_cap_stiffness_factor=8,
            tail_skeleton_stiffness_factor=3, internal_box_layouts={
            'horizontal_tail': {'web_midheight_stringer_scale': .1},
            'control_surface': {'web_midheight_stringer_scale': .25}})
        self.assertEqual(nominal_area('internal_wing_spar_cap', config), .008)
        self.assertEqual(nominal_area('internal_control_surface_spar_cap', config), .008)
        self.assertEqual(nominal_area('internal_horizontal_tail_web_stringer', config), .0008)
        self.assertEqual(nominal_area('internal_control_surface_web_stringer', config), .002)

    def test_width_is_projected_and_axes_are_right_handed(self):
        a, b = np.array([0., 0., 0.]), np.array([2., 1., .5])
        x, y, z = beam_axes(a, b, np.array([.1, 1., .5]))
        matrix = np.column_stack((x, y, z))
        np.testing.assert_allclose(matrix.T@matrix, np.eye(3), atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(matrix), 1.)
        with self.assertRaises(ValueError):
            beam_axes(a, b, b-a)

    def test_actual_surface_intersections_reject_outside(self):
        _, surface = cube_surface()
        margins = surface.containment(np.array([[.2, .1, 0.], [.3, .1, 1.05], [1.05, .1, 0.]]))
        self.assertAlmostEqual(margins[0], 1.)
        self.assertAlmostEqual(margins[1], -.05)
        self.assertLess(margins[2], 0)

    def test_local_wall_excludes_tip_sidewall(self):
        _, surface = cube_surface()
        _, normal, _, _ = surface.wall(np.array([.2, .99, .95]), np.array([1., 0., 0.]))
        self.assertAlmostEqual(abs(normal[2]), 1.)
        self.assertLess(normal[2], 0)

    def test_complete_offset_rectangle_rejects_width_at_boundary(self):
        _, surface = cube_surface()
        a, b = np.array([.99, -.2, .9]), np.array([.99, .2, .9])
        _, y, z = beam_axes(a, b, np.array([1., 0., 0.]))
        corners = rectangle_corners(a, b, y, z, .2, .04, np.array([0., 0., -.08]), np.array([0., 0., -.08]))
        self.assertLess(np.min(surface.containment(corners)), 0)

    def test_prism_intersection_vs_shared_face(self):
        a, b = np.array([0., 0., 0.]), np.array([1., 0., 0.])
        first = rectangle_corners(a, b, np.array([0., 1., 0.]), np.array([0., 0., 1.]), .2, .04)
        second = rectangle_corners(a+[.5, -.5, 0], b+[.5, -.5, 0], np.array([0., 1., 0.]), np.array([0., 0., 1.]), .2, .04)
        self.assertFalse(section_volumes_overlap(first, second)[0])
        self.assertTrue(section_volumes_overlap(first, first+.01)[0])
        self.assertFalse(section_volumes_overlap(first, first+[0., .2, 0.])[0])

    def test_slanted_wall_offset_separates_full_rectangle_from_shell(self):
        angle = math.radians(20)
        normal = np.array([0., math.sin(angle), math.cos(angle)])
        tangent = np.array([0., math.cos(angle), -math.sin(angle)])
        x, y, z = np.eye(3)
        triangle = np.array([-2*x-2*tangent, 2*x-2*tangent, 4*tangent])
        a, b = .3*x, .7*x
        old_offset = z*(.004+.04)/2/np.dot(z, normal)
        old_corners = rectangle_corners(a, b, y, z, .2, .04, old_offset, old_offset)
        overlap, penetration = cap_shell_material_overlap(old_corners, triangle, .004)
        self.assertTrue(overlap)
        self.assertGreater(penetration, 0.)
        offsets = [wall_offset(point, (point, normal, .004, 1), y, z, .2, .04) for point in (a, b)]
        corrected = rectangle_corners(a, b, y, z, .2, .04, *offsets)
        self.assertFalse(cap_shell_material_overlap(corrected, triangle, .004)[0])
        self.assertAlmostEqual(float(np.min(corrected@normal)), .004/2+1e-6)

    def test_shell_material_audit_keeps_positive_intersection_witness(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_pshell(1, mid1=1, t=.004)
        for nid, xyz in enumerate(([-2., -2., 0.], [2., -2., 0.], [0., 4., 0.]), 1):
            model.add_grid(nid, xyz)
        model.add_ctria3(1, 1, [1, 2, 3])
        corners = rectangle_corners(np.array([.3, 0., 0.]), np.array([.7, 0., 0.]),
                                    np.array([0., 1., 0.]), np.array([0., 0., 1.]), .2, .04)
        sections = [dict(eid=10, component='test', role='internal_wing_spar_cap', b_m=.2, t_m=.04)]
        rows = _shell_material_audit(model, {10: corners}, sections)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['element_id'], 10)
        self.assertEqual(rows[0]['paired_shell_element_id'], 1)
        self.assertGreater(rows[0]['max_violation_m'], 0.)
        self.assertEqual(rows[0]['status'], 'MATERIAL_OVERLAP_UNRESOLVED')
        self.assertEqual(sections[0]['material_overlap_status'], 'MATERIAL_OVERLAP_UNRESOLVED')

    def test_invalid_shell_material_geometry_never_passes(self):
        with self.assertRaises(ValueError):
            cap_shell_material_overlap(np.zeros((12, 3)), np.zeros((3, 3)), .004)
        model, _ = cube_surface()
        model.elements[1].T1 = .003
        rows = _shell_material_audit(model, {}, [])
        self.assertEqual(rows[0]['status'], 'MATERIAL_OVERLAP_UNRESOLVED')
        self.assertEqual(rows[0]['reason'], 'SHELL_MATERIAL_PRISM_GEOMETRY_NOT_SUPPORTED')

    def test_beam_offset_mass_uses_material_centroid(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_grid(1, [0., 0., 0.]); model.add_grid(2, [2., 0., 0.])
        section = rectangle_section(.008)
        model.add_pbeam(1, 1, [0., 1.], ['YES', 'YES'], [.008, .008],
            [section['i1_m4']]*2, [section['i2_m4']]*2, [0., 0.], [section['jt_m4']]*2)
        model.add_cbeam(1, 1, [1, 2], [0., 1., 0.], None, offt='GGG', wa=[0., 0., .1], wb=[0., 0., .1])
        result = _model_mass(model)
        mass = 2700*.008*2
        self.assertAlmostEqual(result['mass_kg'], mass)
        np.testing.assert_allclose(result['cg_m'], [1., 0., .1], atol=1e-14)
        inertia = np.array(result['inertia_cg_kg_m2'])
        self.assertAlmostEqual(inertia[0, 0], mass*(.2**2+.04**2)/12)
        self.assertAlmostEqual(inertia[1, 1], mass*(2**2+.04**2)/12)
        self.assertAlmostEqual(inertia[2, 2], mass*(2**2+.2**2)/12)

    def test_self_weight_clears_added_mass_preserving_geometry(self):
        model, _ = cube_surface()
        model.add_nsm1(19001, 'ELEMENT', 1., list(model.elements))
        model.add_conm2(200, 1, 100.)
        before = {n: grid.raw_fields() for n, grid in model.nodes.items()}
        remove_added_mass(model)
        self.assertFalse(model.nsms or model.masses)
        self.assertEqual({n: grid.raw_fields() for n, grid in model.nodes.items()}, before)

    def test_shared_pid_is_cloned_only_for_target_member(self):
        model, surface = cube_surface()
        for nid, xyz in ((100, [-.5, -.5, .9]), (101, [.5, -.5, .9]),
                         (102, [-.5, .5, 0.]), (103, [.5, .5, 0.])):
            model.add_grid(nid, xyz)
        model.add_pbeam(100, 1, [0., 1.], ['YES', 'YES'], [.064]*2,
                         [.0016]*2, [.00064]*2, [0.]*2, [.00224]*2)
        target = model.add_cbeam(100, 100, [100, 101], [0., 0., 1.], None)
        other = model.add_cbeam(101, 100, [102, 103], [0., 0., 1.], None)
        original_other = other.raw_fields().copy()
        owners = {eid: ('internal_wing_spar_web', ['elev']) for eid in range(1, 13)}
        owners[100] = ('internal_control_surface_spar_cap', ['elev'])
        owners[101] = ('internal_fuselage_longeron', ['fuselage'])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source'; (source/'diagnostics').mkdir(parents=True)
            (source/'diagnostics/structural_property_roles.csv').write_text(
                'card,pid,role\nPBEAM,100,internal_control_surface_spar_cap\n', encoding='utf8')
            config = {'structure_stiffness_verification': {'source_dir': str(source)}}
            with patch('Nastran.structure_sections._read_model', return_value=model), \
                 patch('Nastran.structure_sections._owners', return_value=owners), \
                 patch('Nastran.structure_sections._surface_groups', return_value={'elev': surface}), \
                 patch('Nastran.structure_sections._measurements', return_value=[]):
                result = prepare_structures(config, Path(directory)/'new')
            from pyNastran.bdf.bdf import read_bdf
            rebuilt = read_bdf(str(result['rebuilt_bdf']), punch=True, xref=False, debug=False)
            self.assertNotEqual(rebuilt.elements[target.eid].pid, 100)
            self.assertEqual(rebuilt.elements[other.eid].raw_fields(), original_other)
            self.assertAlmostEqual(rebuilt.properties[100].A[0], .064)
            self.assertAlmostEqual(rebuilt.properties[rebuilt.elements[target.eid].pid].A[0], .008)
            self.assertEqual(model.elements[target.eid].pid, 100)  # Frozen source object unchanged.

    def test_massless_coupling_reference_with_anchor_is_legal(self):
        model, _ = cube_surface()
        model.add_grid(100, [0., 0., 0.])
        model.add_rbe3(200, 100, '123456', [1.], ['123'], [[1, 2, 3, 4]])
        rows = _connection_audit(model)
        self.assertNotEqual(rows[0]['status'], 'FAIL')
        self.assertEqual(rows[-1]['status'], 'PASS')


if __name__ == '__main__':
    unittest.main()
