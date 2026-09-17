from __future__ import annotations

import unittest

from config import MaterialProperties, ProjectConfig
from mesh.mesh_data import TecplotDataset, TecplotZoneData
from mesh.mesh_preprocess import prepare_surface_mesh
from mesh.normals import compute_element_geometry


def _config() -> ProjectConfig:
    return ProjectConfig(
        input_dat="dummy.dat",
        output_dir="output/test_case",
        unit_system="SI",
        reference_point=(0.0, 0.0, 0.0),
        p_inf=0.0,
        rho_inf=0.0,
        v_inf=0.0,
        q_inf=100.0,
        use_cp=False,
        structural_grid_id_offset=10,
        aero_grid_id_offset=100,
        structural_element_id_offset=20,
        aero_element_id_offset=200,
        component_pid_map={"zoneA": 3},
        component_cmpid_map={"zoneA": 7},
        component_thickness_map={"zoneA": 0.02},
        material_properties=MaterialProperties(),
        component_name_map={"zoneA": "wing"},
        coordinate_scale=1.0,
    )


class MeshPreprocessTest(unittest.TestCase):
    def test_prepare_surface_mesh_orients_closed_zone_outward(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[
                        (0.0, 0.0, 0.0),
                        (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0),
                    ],
                    pressures=[1.0] * 4,
                    elements=[
                        (1, 3, 2),
                        (1, 2, 4),
                        (2, 3, 4),
                        (3, 1, 4),
                    ],
                    node_count=4,
                    element_count=4,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="inward_tetra.dat",
        )
        config = _config()
        mesh = prepare_surface_mesh(dataset, config)
        signed_volume = 0.0
        for element in mesh.elements:
            _, area_vector, centroid = compute_element_geometry(mesh, element.node_refs)
            signed_volume += sum(
                area_vector[index] * centroid[index]
                for index in range(3)
            ) / 3.0
        self.assertAlmostEqual(1.0 / 6.0, signed_volume)

    def test_prepare_surface_mesh_does_not_orient_open_zone(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="openZone",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[
                        (0.0, 0.0, 1.0),
                        (1.0, 0.0, 1.0),
                        (0.0, 1.0, 1.0),
                    ],
                    pressures=[1.0] * 3,
                    elements=[(1, 3, 2)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="open_surface.dat",
        )
        mesh = prepare_surface_mesh(dataset, _config())
        self.assertEqual((1, 3, 2), mesh.elements[0].node_refs)

    def test_prepare_surface_mesh_applies_offsets_and_maps(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                    pressures=[10.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
                TecplotZoneData(
                    zone_index=2,
                    zone_name="zoneB",
                    zone_type="FEQuadrilateral",
                    element_type="CQUAD4",
                    nodes=[(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)],
                    pressures=[1.0, 2.0, 3.0, 4.0],
                    elements=[(1, 2, 3, 4)],
                    node_count=4,
                    element_count=1,
                    pressure_location="node-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="dummy.dat",
        )

        mesh = prepare_surface_mesh(dataset, _config())

        self.assertEqual(7, len(mesh.nodes))
        self.assertEqual(2, len(mesh.elements))
        self.assertEqual(10, mesh.nodes[0].structural_nid)
        self.assertEqual(100, mesh.nodes[0].aerodynamic_nid)
        self.assertEqual(20, mesh.elements[0].structural_eid)
        self.assertEqual(200, mesh.elements[0].aerodynamic_eid)
        self.assertEqual(3, mesh.components[0].structural_pid)
        self.assertEqual(7, mesh.components[0].aerodynamic_cmpid)
        self.assertEqual(0.02, mesh.components[0].thickness)
        self.assertEqual("wing", mesh.components[0].component_name)
        self.assertEqual("CQUAD4", mesh.elements[1].element_type)

    def test_prepare_surface_mesh_applies_source_coordinate_transform(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[
                        (1.0, 2.0, 3.0),
                        (2.0, 2.0, 3.0),
                        (1.0, 4.0, 3.0),
                    ],
                    pressures=[1.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="source_axes.dat",
        )
        config = _config()
        config.coordinate_transform = {
            "output_x": "source_x",
            "output_y": "source_z",
            "output_z": "source_y",
        }

        mesh = prepare_surface_mesh(dataset, config)

        self.assertEqual((1.0, 3.0, 2.0), mesh.nodes[0].xyz)
        self.assertEqual((2.0, 3.0, 2.0), mesh.nodes[1].xyz)
        self.assertEqual((1.0, 3.0, 4.0), mesh.nodes[2].xyz)

    def test_prepare_surface_mesh_merges_exact_structural_nodes_across_zones(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                    pressures=[1.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
                TecplotZoneData(
                    zone_index=2,
                    zone_name="zoneB",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
                    pressures=[2.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="shared_edge.dat",
        )

        mesh = prepare_surface_mesh(dataset, _config())

        self.assertEqual(6, len(mesh.nodes))
        self.assertEqual(4, len({node.structural_nid for node in mesh.nodes}))
        self.assertEqual([10, 11, 12], mesh.components[0].structural_node_ids)
        self.assertEqual([11, 12, 13], mesh.components[1].structural_node_ids)
        self.assertEqual(mesh.nodes[1].structural_nid, mesh.nodes[3].structural_nid)
        self.assertEqual(mesh.nodes[2].structural_nid, mesh.nodes[4].structural_nid)

    def test_prepare_surface_mesh_does_not_merge_non_exact_structural_nodes(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                    pressures=[1.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
                TecplotZoneData(
                    zone_index=2,
                    zone_name="zoneB",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[(1.0, 0.0, 1.0e-9), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)],
                    pressures=[2.0],
                    elements=[(1, 2, 3)],
                    node_count=3,
                    element_count=1,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="near_shared_edge.dat",
        )

        mesh = prepare_surface_mesh(dataset, _config())

        self.assertEqual(5, len({node.structural_nid for node in mesh.nodes}))
        self.assertNotEqual(mesh.nodes[1].structural_nid, mesh.nodes[3].structural_nid)
        self.assertEqual(mesh.nodes[2].structural_nid, mesh.nodes[4].structural_nid)

    def test_structural_triangle_quad_merge_only_applies_to_structural_role(self) -> None:
        dataset = TecplotDataset(
            zones=[
                TecplotZoneData(
                    zone_index=1,
                    zone_name="zoneA",
                    zone_type="FETriangle",
                    element_type="CTRIA3",
                    nodes=[
                        (0.0, 0.0, 0.0),
                        (1.0, 0.0, 0.0),
                        (1.0, 1.0, 0.0),
                        (0.0, 1.0, 0.0),
                    ],
                    pressures=[1.0, 2.0],
                    elements=[(1, 2, 3), (1, 3, 4)],
                    node_count=4,
                    element_count=2,
                    pressure_location="cell-centered",
                ),
            ],
            variable_names=["X", "Y", "Z", "Pressure"],
            source_file="quad_merge.dat",
        )
        config = _config()
        config.structural_triangle_quad_merge_enabled = True
        config.structural_triangle_quad_merge_min_triangle_aspect = 1.0
        config.structural_triangle_quad_merge_max_quad_aspect = 2.0
        config.structural_triangle_quad_merge_min_improvement = 0.0

        structural_mesh = prepare_surface_mesh(dataset, config, mesh_role="structural")
        aero_mesh = prepare_surface_mesh(dataset, config, mesh_role="aero")

        self.assertEqual(1, len(structural_mesh.elements))
        self.assertEqual("CQUAD4", structural_mesh.elements[0].element_type)
        self.assertEqual(2, len(aero_mesh.elements))
        self.assertTrue(all(element.element_type == "CTRIA3" for element in aero_mesh.elements))


if __name__ == "__main__":
    unittest.main()
