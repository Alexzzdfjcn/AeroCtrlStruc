from __future__ import annotations

import unittest
from pathlib import Path

from project_io.fluent_case_reader import read_fluent_ascii_surface
from project_io.surface_reader import read_surface_mesh


class FluentCaseReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case_path = (
            Path(__file__).resolve().parents[1] / "data" / "MA37" / "MA37_5.0.cas"
        )
        if not cls.case_path.exists():
            raise unittest.SkipTest(f"MA37 Fluent case is unavailable: {cls.case_path}")
        cls.dataset = read_fluent_ascii_surface(cls.case_path)

    def test_reads_expected_wall_surface(self) -> None:
        expected_face_counts = {
            "elev": 440,
            "fuslage": 7278,
            "l_aileron": 244,
            "l_m_wing": 889,
            "l_tail": 509,
            "l_wing": 1784,
            "r_aileron": 244,
            "r_m_wing": 889,
            "r_tail": 501,
            "r_wing": 1784,
        }
        self.assertEqual(
            expected_face_counts,
            {zone.zone_name: zone.element_count for zone in self.dataset.zones},
        )
        self.assertEqual(14562, self.dataset.metadata["surface_face_count"])
        self.assertEqual(7283, self.dataset.metadata["unique_surface_node_count"])

    def test_ignores_volume_mesh_and_validates_closed_surface(self) -> None:
        metadata = self.dataset.metadata
        self.assertEqual(12722, metadata["file_node_count"])
        self.assertEqual(54783, metadata["file_cell_count"])
        self.assertEqual(21843, metadata["surface_edge_count"])
        self.assertEqual(0, metadata["free_edge_count"])
        self.assertEqual(0, metadata["nonmanifold_edge_count"])
        self.assertEqual(0, metadata["direction_conflict_count"])
        self.assertEqual(0, metadata["volume_cells_imported"])
        self.assertTrue(all(not zone.pressures for zone in self.dataset.zones))
        self.assertTrue(all(zone.pressure_location == "none" for zone in self.dataset.zones))

    def test_surface_reader_dispatches_cas(self) -> None:
        dataset = read_surface_mesh(self.case_path, "auto")
        self.assertEqual("fluent_ascii_case", dataset.metadata["source_format"])


if __name__ == "__main__":
    unittest.main()
