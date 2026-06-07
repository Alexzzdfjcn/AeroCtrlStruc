from __future__ import annotations

import unittest

from config import MaterialProperties, ProjectConfig
from mesh.mesh_data import TecplotDataset, TecplotZoneData
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.pressure_mapping import map_element_pressure_to_nodal


def _base_config(use_cp: bool) -> ProjectConfig:
    return ProjectConfig(
        input_dat="dummy.dat",
        output_dir="output/test_case",
        unit_system="SI",
        reference_point=(0.0, 0.0, 0.0),
        p_inf=0.0,
        rho_inf=1.0,
        v_inf=1.0,
        q_inf=100.0,
        use_cp=use_cp,
        structural_grid_id_offset=1,
        aero_grid_id_offset=1000,
        structural_element_id_offset=1,
        aero_element_id_offset=2000,
        component_pid_map={},
        component_cmpid_map={},
        component_thickness_map={},
        material_properties=MaterialProperties(),
        pressure_sign=1.0,
        coordinate_scale=1.0,
    )


def _triangle_dataset(pressure_value: float) -> TecplotDataset:
    return TecplotDataset(
        zones=[
            TecplotZoneData(
                zone_index=1,
                zone_name="zone",
                zone_type="FETriangle",
                element_type="CTRIA3",
                nodes=[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],
                pressures=[pressure_value],
                elements=[(1, 2, 3)],
                node_count=3,
                element_count=1,
                pressure_location="cell-centered",
            )
        ],
        variable_names=["X", "Y", "Z", "Pressure"],
        source_file="dummy.dat",
    )


class PressureMappingTest(unittest.TestCase):
    def test_raw_pressure_mapping(self) -> None:
        mesh = prepare_surface_mesh(_triangle_dataset(10.0), _base_config(use_cp=False))
        mapping = map_element_pressure_to_nodal(mesh, _base_config(use_cp=False))
        self.assertEqual(3, len(mapping.nodal_pressures))
        self.assertAlmostEqual(10.0, mapping.nodal_pressures[0].pressure)
        self.assertAlmostEqual(5.0, mapping.direct_result.force[2])

    def test_cp_mapping_uses_q_inf(self) -> None:
        mesh = prepare_surface_mesh(_triangle_dataset(2.0), _base_config(use_cp=True))
        mapping = map_element_pressure_to_nodal(mesh, _base_config(use_cp=True))
        self.assertAlmostEqual(200.0, mapping.nodal_pressures[0].pressure)
        self.assertAlmostEqual(100.0, mapping.direct_result.force[2])
        self.assertAlmostEqual(2.0, mapping.nodal_pressures[0].pressure_coefficient)

    def test_absolute_pressure_mapping_subtracts_p_inf(self) -> None:
        config = _base_config(use_cp=False)
        config.p_inf = 100.0
        config.pressure_reference_mode = "absolute_minus_pinf"
        config.validate()
        mesh = prepare_surface_mesh(_triangle_dataset(125.0), config)
        mapping = map_element_pressure_to_nodal(mesh, config)

        self.assertAlmostEqual(25.0, mapping.nodal_pressures[0].pressure)
        self.assertAlmostEqual(125.0, mapping.nodal_pressures[0].raw_pressure)
        self.assertAlmostEqual(25.0, mapping.nodal_pressures[0].resolved_pressure)
        self.assertAlmostEqual(0.25, mapping.nodal_pressures[0].pressure_coefficient)
        self.assertAlmostEqual(12.5, mapping.direct_result.force[2])


if __name__ == "__main__":
    unittest.main()
