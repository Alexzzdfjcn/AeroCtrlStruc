from __future__ import annotations

import unittest

from config import MaterialProperties, ProjectConfig
from mesh.mesh_data import TecplotDataset, TecplotZoneData
from mesh.mesh_preprocess import prepare_surface_mesh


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


if __name__ == "__main__":
    unittest.main()
