
from Nastran.output_layout import open_result
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from types import SimpleNamespace

from Nastran.caero_model import (
    CaeroPatch,
    _BodySection,
    _SurfaceSection,
    _apply_exposed_root_policy,
    _hinge_coordinate,
    _main_wing_reference_values,
    _projected_section_intervals,
    _refine_body_breakpoints,
    _simplify_surface_sections,
    write_trim_solution_summary,
)


def _control_patch(component_name: str, root_y: float, tip_y: float) -> CaeroPatch:
    return CaeroPatch(
        component_name=component_name,
        eid=1,
        pid=1,
        p1=(10.0, root_y, 0.0),
        p4=(11.0, tip_y, 0.1),
        x12=1.0,
        x43=0.8,
        nspan=2,
        nchord=2,
        box_ids=[1, 2, 3, 4],
        aelist_id=1,
        set_id=1,
        spline_id=1,
        area=1.0,
    )


class CaeroModelTest(unittest.TestCase):
    def test_projected_triangle_intersection_preserves_disconnected_intervals(self) -> None:
        triangles = [
            ((0.0, -1.0, 0.0), (1.0, -1.0, 0.0), (0.0, 1.0, 0.0)),
            ((3.0, -1.0, 0.0), (4.0, -1.0, 0.0), (3.0, 1.0, 0.0)),
        ]
        intervals = _projected_section_intervals(triangles, 0.0, 0.01)
        self.assertEqual(2, len(intervals))
        self.assertLess(intervals[0][1], intervals[1][0])

    def test_surface_simplification_removes_spline_singular_micro_strips(self) -> None:
        config = SimpleNamespace(
            caero1_boundary_corner_angle_deg=8.0,
            caero1_preserve_boundary_corners=True,
            caero1_boundary_fit_tolerance_ratio=0.01,
            caero1_target_span_length=0.75,
        )
        sections = [
            _SurfaceSection(0.0, 0.0, 0.0, 1.0, 0.0),
            _SurfaceSection(0.48, 2.0, 0.1, 1.1, 0.0),
            _SurfaceSection(0.50, 2.05, 0.1, 1.1, 0.0),
            _SurfaceSection(1.0, 4.0, 0.2, 0.21, 0.0),
        ]
        simplified, _ = _simplify_surface_sections(sections, config)
        self.assertGreaterEqual(min(abs(b.lateral - a.lateral) for a, b in zip(simplified, simplified[1:])), 0.15)
        self.assertGreaterEqual(simplified[-1].chord, 0.02)

    def test_exposed_planform_removes_degenerate_wing_root(self) -> None:
        config = SimpleNamespace(
            caero1_root_intersection_policy="exposed_planform",
            caero1_min_valid_chord_ratio=0.15,
            beam_component_role_map={"l_wing": "wing"},
        )
        sections = [
            _SurfaceSection(0.0, 0.0, 10.0, 10.4, 0.0),
            _SurfaceSection(0.1, -0.2, 2.0, 10.0, 0.0),
            _SurfaceSection(1.0, -4.0, 4.0, 9.0, 0.0),
        ]
        exposed = _apply_exposed_root_policy(sections, "l_wing", config)
        self.assertEqual(2, len(exposed))
        self.assertAlmostEqual(8.0, exposed[0].chord)

    def test_main_wing_reference_values_exclude_tail_and_virtual_elevator(self) -> None:
        config = SimpleNamespace(
            beam_component_role_map={
                "l_wing": "wing",
                "r_wing": "wing",
                "l_tail": "horizontal_tail",
            },
            aeros_cref=None,
            aeros_bref=None,
            aeros_sref=None,
        )
        patches = [
            CaeroPatch("l_wing", 1, 1, (0.0, -5.0, 0.0), (0.0, 0.0, 0.0), 2.0, 2.0, 1, 1, [1], 1, 1, 1, 10.0),
            CaeroPatch("r_wing", 2, 1, (0.0, 0.0, 0.0), (0.0, 5.0, 0.0), 2.0, 2.0, 1, 1, [2], 2, 2, 2, 10.0),
            CaeroPatch("l_tail", 3, 1, (8.0, -2.0, 0.0), (8.0, 0.0, 0.0), 1.0, 1.0, 1, 1, [3], 3, 3, 3, 2.0),
            CaeroPatch("aft_elevator", 4, 1, (10.0, -1.5, 0.0), (10.0, 1.5, 0.0), 1.7, 1.7, 1, 1, [4], 4, 4, 4, 5.1),
        ]
        cref, bref, sref = _main_wing_reference_values(patches, config)
        self.assertAlmostEqual(2.0, cref)
        self.assertAlmostEqual(10.0, bref)
        self.assertAlmostEqual(20.0, sref)

    def test_caero2_centerline_error_adds_an_adaptive_breakpoint(self) -> None:
        sections = [
            _BodySection(float(index), 0.0, 0.4 if index == 2 else 0.0, 1.0, 1.0, 0.5)
            for index in range(7)
        ]
        breakpoints = _refine_body_breakpoints(sections, [0, 6], 0.05)
        self.assertGreater(len(breakpoints), 2)

    def test_control_hinge_coordinate_uses_common_positive_lateral_axis(self) -> None:
        for patch in (
            _control_patch("l_ctsurf", -1.0, -3.0),
            _control_patch("r_ctsurf", 1.0, 3.0),
        ):
            card = _hinge_coordinate(patch, 100)
            origin = np.asarray(card[3:6], dtype=float)
            local_z = np.asarray(card[6:9], dtype=float) - origin
            local_x = np.asarray(card[9:12], dtype=float) - origin
            local_y = np.cross(local_z, local_x)
            local_y /= np.linalg.norm(local_y)
            expected = np.asarray(patch.p4, dtype=float) - np.asarray(patch.p1, dtype=float)
            if expected[1] < 0.0:
                expected *= -1.0
            expected /= np.linalg.norm(expected)
            self.assertGreater(float(np.dot(local_y, expected)), 0.999)
            self.assertGreater(local_y[1], 0.0)

    def test_trim_summary_flags_control_authority_limit(self) -> None:
        f06_text = """
  5001 ANGLEA                  FREE       -8.575500E-02 RADIANS
  6001 ELEV                    FREE       -1.938221E+00 RADIANS
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            f06_path = root / "trim.f06"
            csv_path = root / "trim_solution_summary.csv"
            f06_path.write_text(f06_text, encoding="utf-8")
            write_trim_solution_summary(f06_path, csv_path, control_limit_deg=30.0)
            with open_result(csv_path, encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(["ANGLEA", "ELEV"], [row["label"] for row in rows])
        self.assertEqual("PASS", rows[0]["status"])
        self.assertEqual("FAIL_CONTROL_AUTHORITY", rows[1]["status"])
        self.assertEqual("NO", rows[1]["within_default_limit"])

    def test_trim_summary_flags_large_angle_of_attack(self) -> None:
        f06_text = """
  5001 ANGLEA                  FREE        6.301000E-01 RADIANS
  6001 ELEV                    FREE       -4.312000E-01 RADIANS
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            f06_path = root / "trim.f06"
            csv_path = root / "trim_solution_summary.csv"
            f06_path.write_text(f06_text, encoding="utf-8")
            write_trim_solution_summary(f06_path, csv_path, control_limit_deg=30.0)
            with open_result(csv_path, encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual("RISK_SMALL_DISTURBANCE", rows[0]["status"])
        self.assertEqual("PASS", rows[1]["status"])


if __name__ == "__main__":
    unittest.main()
