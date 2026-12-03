import unittest
from types import SimpleNamespace

from config import ProjectConfig
from mesh.mesh_data import (BeamElement, BeamNode, BeamProperty, EquivalentBeamModel,
                            InternalShellElement, InternalShellProperty, Rbe3Connection)
from Nastran.shell_wingbox_generation import _nominal_sections, finish_shell_wingbox
from Nastran.structure_sections import rectangle_section


class ShellWingboxGenerationTests(unittest.TestCase):
    def test_cap_removal_preserves_a_retained_member_sharing_its_property(self):
        model = EquivalentBeamModel([], [], [
            BeamNode(1, (0., 0., 0.), 'fixture', 0),
            BeamNode(2, (1., 0., 0.), 'fixture', 0)], [], [], [])
        model.beam_properties = [
            BeamProperty(7, 1, .02, .1, .2, .3, 'shared_source'),
            BeamProperty(8, 1, .006, .01, .02, .03, 'body_frame')]
        model.internal_shell_properties = [InternalShellProperty(9, 1, .004, 'web')]
        model.beam_elements = [
            BeamElement(10, 7, 1, 2, (0., 0., 1.), 'internal_wing_spar_cap'),
            BeamElement(11, 7, 1, 2, (0., 0., 1.), 'internal_wing_rib_stiffener'),
            BeamElement(12, 8, 1, 2, (0., 0., 1.), 'internal_fuselage_frame')]
        model.internal_element_owner_components = {10: ['l_wing'], 11: ['l_wing'], 12: ['fuselage']}
        model.fuselage_support_element_ids_by_component = {'fuselage': [10, 12]}
        config = ProjectConfig(internal_wing_rib_area=.004)
        removed, sections = _nominal_sections(model, config)
        self.assertEqual((removed, sections), (1, 1))
        self.assertEqual([element.eid for element in model.beam_elements], [11, 12])
        self.assertEqual(model.fuselage_support_element_ids_by_component['fuselage'], [12])
        self.assertNotIn(10, model.internal_element_owner_components)
        properties = {prop.pid: prop for prop in model.beam_properties}
        rib = properties[model.beam_elements[0].pid]
        expected = rectangle_section(.004)
        self.assertEqual(rib.area, .004)
        self.assertAlmostEqual(rib.i1, expected['i1_m4'])
        self.assertAlmostEqual(rib.i2, expected['i2_m4'])
        self.assertAlmostEqual(rib.j, expected['jt_m4'])
        self.assertNotAlmostEqual(rib.j, rib.i1+rib.i2)
        self.assertEqual((properties[8].area, properties[8].i1, properties[8].j), (.006, .01, .03))

    def test_flange_projection_uses_one_own_side_triangle_and_removes_orphans(self):
        xyz = ((0., 0., -1.), (1., 0., -1.), (0., 1., -1.),
               (0., 0., 1.), (1., 0., 1.), (0., 1., 1.))
        nodes = [SimpleNamespace(structural_nid=i, xyz=p) for i, p in enumerate(xyz, 1)]
        mesh = SimpleNamespace(nodes=nodes, components=[SimpleNamespace(
            structural_pid=1, component_name='l_wing')], elements=[SimpleNamespace(
                structural_eid=i, structural_pid=1, element_type='CTRIA3', node_refs=ids)
                for i, ids in enumerate(([1, 2, 3], [4, 5, 6]), 1)],
            node_by_ref=lambda nid: nodes[nid-1])
        internal = [(101, (.25, .25, -.8)), (102, (.4, .25, -.8)),
                    (103, (.4, .25, .8)), (104, (.25, .25, .8)), (105, (.3, .25, 0.))]
        model = EquivalentBeamModel([], [], [BeamNode(n, p, 'web', 0) for n, p in internal], [], [], [])
        model.beam_properties = [BeamProperty(10, 1, .008, .1, .1, .1, 'cap')]
        model.internal_shell_properties = [InternalShellProperty(11, 1, .004, 'web')]
        model.beam_elements = [BeamElement(10, 10, 101, 105, (0., 0., 1.), 'internal_wing_spar_cap')]
        model.internal_shell_elements = [InternalShellElement(i, 11, ids, 'internal_wing_spar_web')
            for i, ids in ((11, [101, 102, 103]), (12, [101, 103, 104]))]
        model.internal_element_owner_components = {10: ['l_wing'], 11: ['l_wing'], 12: ['l_wing']}
        model.modal_rbe3_connections = [Rbe3Connection(20, 101, list(range(1, 7)),
            'old_skin', 101, False, '123', '123')]
        result = finish_shell_wingbox(mesh, model, ProjectConfig())
        self.assertEqual(result['removed_cap_elements'], 1)
        self.assertEqual(result['removed_unused_internal_grids'], 1)
        self.assertEqual({node.nid for node in model.beam_nodes}, {101, 102, 103, 104})
        self.assertEqual(len(model.modal_rbe3_connections), 4)
        for connection in model.modal_rbe3_connections:
            expected = {1, 2, 3} if connection.refgrid in (101, 102) else {4, 5, 6}
            self.assertEqual(set(connection.independent_nids), expected)
            self.assertEqual(connection.reference_components, '123456')
            self.assertEqual(connection.independent_components, '123')

    def test_all_spar_columns_are_shared_with_ribs_in_a_deformed_wing(self):
        import tempfile
        from collections import defaultdict
        from mesh.mesh_data import TecplotDataset
        from mesh.mesh_preprocess import prepare_surface_mesh
        from Nastran.internal_structure import augment_with_internal_structure
        from tests.test_bdf_writer import _config, _wing_surface_zone

        for slope in (0., .4):
            with self.subTest(dihedral_slope=slope), tempfile.TemporaryDirectory() as directory:
                config = _config(directory)
                config.mass_model = 'shell'
                config.modal_structural_strategy = 'shell_internal_skeleton'
                config.internal_structure_enabled = True
                config.beam_component_role_map = {'fixed': 'wing', 'morph': 'wing'}
                config.wing_skeleton_chains = [['fixed', 'morph']]
                config.wing_box_enabled = True
                config.wing_box_components = [['fixed', 'morph']]
                config.wing_box_spar_chord_fractions = [.2, .65, .85]
                config.structural_triangle_quad_merge_enabled = False
                config.shell_wingbox_generation_enabled = True
                config.validate()
                fixed = _wing_surface_zone(1, 'fixed', -1., -4., 0., 2., .5, 1.8)
                morph = _wing_surface_zone(2, 'morph', -4., -7., .5, 1.8, 1., 1.6)
                morph.nodes = [(x, y, z+slope*(-y-4.)) for x, y, z in morph.nodes]
                mesh = prepare_surface_mesh(TecplotDataset(
                    zones=[fixed, morph], variable_names=['X', 'Y', 'Z', 'Pressure'],
                    source_file='deformed_wing.dat'), config)
                model = augment_with_internal_structure(mesh, None, config)
                rib_nodes = {n for e in model.internal_shell_elements
                             if e.component_name == 'internal_wing_rib_panel' for n in e.node_ids}
                columns = defaultdict(list)
                for node in model.beam_nodes:
                    if node.component_name == 'internal_wing_chain_fixed_morph':
                        columns[node.station_index].append(node)
                skin_nodes = {n.structural_nid for n in mesh.nodes}
                skin_refs = {c.refgrid for c in model.modal_rbe3_connections
                             if set(c.independent_nids) <= skin_nodes}
                self.assertGreater(len(columns), 0)
                for station, nodes in columns.items():
                    self.assertTrue({n.nid for n in nodes} <= rib_nodes,
                                    f'spar/rib junction missing at station {station}')
                    for start in range(0, len(nodes), config.wing_box_rib_height_divisions+1):
                        column = nodes[start:start+config.wing_box_rib_height_divisions+1]
                        self.assertTrue({column[0].nid, column[-1].nid} <= skin_refs)
                        self.assertFalse({n.nid for n in column[1:-1]} & skin_refs)

    def test_known_flange_endpoints_survive_nonvertical_thickness_columns(self):
        xyz = ((0., 0., -1.), (1., 0., -1.), (0., 1., -1.),
               (0., 0., 1.), (1., 0., 1.), (0., 1., 1.))
        skin_nodes = [SimpleNamespace(structural_nid=i, xyz=p) for i, p in enumerate(xyz, 1)]
        mesh = SimpleNamespace(nodes=skin_nodes, components=[SimpleNamespace(
            structural_pid=1, component_name='l_m_wing')], elements=[SimpleNamespace(
                structural_eid=i, structural_pid=1, element_type='CTRIA3', node_refs=ids)
                for i, ids in enumerate(([1, 2, 3], [4, 5, 6]), 1)],
            node_by_ref=lambda nid: skin_nodes[nid-1])
        points = [(101, (.2, .2, -.8)), (102, (.4, .2, -.8)),
                  (103, (.43, .22, .8)), (104, (.23, .22, .8))]
        model = EquivalentBeamModel([], [], [BeamNode(n, p, 'web', 0) for n, p in points], [], [], [])
        model.internal_shell_properties = [InternalShellProperty(11, 1, .004, 'web')]
        model.internal_shell_elements = [InternalShellElement(eid, 11, ids, 'internal_wing_spar_web')
            for eid, ids in ((11, [101, 102, 103]), (12, [101, 103, 104]))]
        model.internal_element_owner_components = {11: ['l_m_wing'], 12: ['l_m_wing']}
        model.wing_box_flange_nodes = {n: ('lower' if n in (101, 102) else 'upper', 0.)
                                      for n, _ in points}
        finish_shell_wingbox(mesh, model, ProjectConfig())
        self.assertEqual({c.refgrid for c in model.modal_rbe3_connections}, {101, 102, 103, 104})
        for connection in model.modal_rbe3_connections:
            expected = {1, 2, 3} if connection.refgrid in (101, 102) else {4, 5, 6}
            self.assertEqual(set(connection.independent_nids), expected)


if __name__ == '__main__':
    unittest.main()
