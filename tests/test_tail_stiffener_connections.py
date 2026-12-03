import unittest
from dataclasses import replace

import numpy as np

from mesh.mesh_data import BeamElement, BeamNode, EquivalentBeamModel, InternalShellElement, Rbe3Connection
from Nastran.central_box import conform_tail_stiffeners


WEB = 'internal_horizontal_tail_root_carrythrough_web'
STIFFENER = 'internal_horizontal_tail_root_carrythrough_stringer'


def fixture(duplicate=False):
    points = {1: (0., 0., 0.), 2: (1., 0., 0.), 3: (.5, 0., 7.8e-6),
              4: (0., .5, 0.), 5: (1., .5, 0.), 6: (.5, 0., .1)}
    if duplicate:
        points[7] = (.5, 0., 1.2e-6)
    model = EquivalentBeamModel([], [], [BeamNode(n, p, WEB, 0) for n, p in points.items()], [], [], [])
    model.beam_elements = [BeamElement(10, 2, 1, 2, (0., 0., 1.), STIFFENER),
                           BeamElement(11, 3, 4, 5, (0., 0., 1.), 'unrelated_beam')]
    other = 7 if duplicate else 3
    model.internal_shell_elements = [InternalShellElement(20, 1, [1, 3, 4], WEB),
                                    InternalShellElement(21, 1, [3, 2, 5], WEB),
                                    InternalShellElement(22, 1, [1, other, 6], WEB),
                                    InternalShellElement(23, 1, [other, 2, 6], WEB)]
    model.internal_element_owner_components = {e.eid: ['fuselage'] for e in
        model.beam_elements + model.internal_shell_elements}
    model.internal_node_owner_components = {n: ['fuselage'] for n in points}
    return model


class TailStiffenerConnectionTests(unittest.TestCase):
    def test_fitted_shell_grid_is_shared_by_split_stiffener(self):
        model = fixture()
        before = {e.eid: replace(e) for e in model.beam_elements}
        result = conform_tail_stiffeners(model)
        beams = [e for e in model.beam_elements if e.component_name == STIFFENER]
        self.assertEqual([(e.ga, e.gb) for e in beams], [(1, 3), (3, 2)])
        self.assertEqual(result['embedded_shell_grids'], 1)
        self.assertTrue(all(e.pid == 2 and e.orientation == (0., 0., 1.) for e in beams))
        self.assertEqual(next(e for e in model.beam_elements if e.eid == 11), before[11])
        self.assertNotIn(6, {n for e in beams for n in (e.ga, e.gb)})
        self.assertFalse(model.modal_rbe3_connections)
        self.assertEqual(conform_tail_stiffeners(model)['embedded_shell_grids'], 0)

    def test_two_sides_of_one_junction_merge_without_collapsing_other_cover(self):
        model = fixture(duplicate=True)
        result = conform_tail_stiffeners(model)
        self.assertEqual(result['merged_junction_grids'], 1)
        self.assertEqual(len(model.beam_nodes), 6)
        self.assertIn(6, {n.nid for n in model.beam_nodes})
        shared = {e.ga for e in model.beam_elements if e.component_name == STIFFENER} & \
                 {e.gb for e in model.beam_elements if e.component_name == STIFFENER}
        self.assertEqual(len(shared), 1)
        n = shared.pop()
        self.assertTrue(all(n in e.node_ids for e in model.internal_shell_elements))
        self.assertEqual(len({e.eid for e in model.beam_elements+model.internal_shell_elements}), 7)

    def test_conflicting_dependent_grids_are_rejected_before_merging(self):
        model = fixture(duplicate=True)
        model.modal_rbe3_connections = [Rbe3Connection(30, 3, [1, 4, 5], 'a', 3, False),
                                       Rbe3Connection(31, 7, [2, 4, 5], 'b', 7, False)]
        with self.assertRaisesRegex(ValueError, 'dependent'):
            conform_tail_stiffeners(model)

    def test_opposite_plate_edge_is_split_at_the_shared_stiffener_grid(self):
        model = fixture()
        model.internal_shell_elements.append(InternalShellElement(24, 1, [2, 1, 5], WEB))
        result = conform_tail_stiffeners(model)
        self.assertEqual(result['split_shell_facets'], 1)
        self.assertEqual(len(model.internal_shell_elements), 6)
        self.assertFalse(any(1 in e.node_ids and 2 in e.node_ids for e in model.internal_shell_elements))
        self.assertTrue(all(3 in e.node_ids for e in model.internal_shell_elements if e.eid == 24))

    def test_no_tail_stiffener_keeps_model_unchanged(self):
        model = fixture()
        model.beam_elements[:] = [e for e in model.beam_elements if e.component_name != STIFFENER]
        self.assertEqual(conform_tail_stiffeners(model)['embedded_shell_grids'], 0)
        self.assertEqual(len(model.beam_nodes), 6)


if __name__ == '__main__':
    unittest.main()
