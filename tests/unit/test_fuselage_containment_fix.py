"""Unit tests for fuselage secondary-frame and longeron containment inset logic."""
from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from mesh.mesh_data import TecplotDataset, TecplotZoneData
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.internal_structure import (
    _inset_point_to_margin,
    _inset_segment_to_margin,
    augment_with_internal_structure,
)
from Nastran.locked_morph_containment import ClosedSurfaceMargin

ROOT = Path(__file__).resolve().parents[2]


def _closed_concave_fuselage_mesh(
    *,
    length: float = 10.0,
    nx: int = 21,
    ntheta: int = 24,
    base_radius: float = 1.0,
    waist_x: float = 4.25,
    waist_sigma: float = 0.45,
    waist_depth: float = 0.35,
    pid: int = 2,
):
    """Create a closed triangulated fuselage shell with a sharp concave axial waist."""
    xs = np.linspace(0.0, length, nx)
    angles = np.linspace(0.0, 2.0 * math.pi, ntheta, endpoint=False)
    points: list[tuple[float, float, float]] = []
    ring_nids: list[list[int]] = []
    for x in xs:
        waist = waist_depth * math.exp(-0.5 * ((x - waist_x) / waist_sigma) ** 2)
        taper = 0.65 + 0.35 * math.sin(math.pi * x / length)
        radius = max(base_radius * taper - waist, 0.25)
        ring: list[int] = []
        for theta in angles:
            # Slightly flatten sides at waist to create both axial and circumferential concavity.
            flattening = 1.0 - 0.12 * waist / max(waist_depth, 1e-6) * math.cos(4.0 * theta)
            r = radius * flattening
            points.append((float(x), float(r * math.cos(theta)), float(r * math.sin(theta))))
            ring.append(len(points))
        ring_nids.append(ring)

    points.append((0.0, 0.0, 0.0))
    front_center = len(points)
    points.append((float(length), 0.0, 0.0))
    aft_center = len(points)

    triangles: list[tuple[int, int, int]] = []
    for i in range(nx - 1):
        r0 = ring_nids[i]
        r1 = ring_nids[i + 1]
        for j in range(ntheta):
            jn = (j + 1) % ntheta
            triangles.append((r0[j], r1[j], r1[jn]))
            triangles.append((r0[j], r1[jn], r0[jn]))
    for j in range(ntheta):
        jn = (j + 1) % ntheta
        triangles.append((front_center, ring_nids[0][jn], ring_nids[0][j]))
        triangles.append((aft_center, ring_nids[-1][j], ring_nids[-1][jn]))

    zone = TecplotZoneData(
        zone_index=1,
        zone_name="region_5",
        zone_type="FETRIANGLE",
        element_type="CTRIA3",
        nodes=points,
        pressures=[0.0] * len(triangles),
        elements=triangles,
        node_count=len(points),
        element_count=len(triangles),
        pressure_location="CELLCENTERED",
    )
    dataset = TecplotDataset(zones=[zone], variable_names=["X", "Y", "Z"])

    config = ProjectConfig.from_json(ROOT / "project_config_rudder_twist_7775.json")
    config = copy.deepcopy(config)
    config.component_pid_map = {"region_5": pid}
    config.component_cmpid_map = {"region_5": pid}
    config.component_thickness_map = {"region_5": 0.008}
    config.component_name_map = {"region_5": "fuselage"}
    config.beam_component_role_map = {"fuselage": "fuselage"}
    config.beam_component_parent_map = {}
    config.wing_skeleton_chains = []
    config.fuselage_longitudinal_box_enabled = False
    config.fuselage_aft_bulkhead_enabled = False
    config.fuselage_structure_refinement_enabled = True
    config.fuselage_frame_x_fractions = [0.1, 0.35, 0.5, 0.65, 0.9]
    config.fuselage_bulkhead_x_fractions = []
    config.fuselage_secondary_frame_midbay_enabled = True
    config.fuselage_longeron_skin_support_subdivisions = 2
    config.fuselage_frame_circumferential_divisions = 12
    config.fuselage_longeron_angles_deg = [0, 90, 180, 270]
    config.fuselage_secondary_longeron_count = 4
    config.internal_structure_clearance_ratio = 0.02
    config.internal_structure_min_clearance = 0.025
    config.internal_structure_containment_tolerance = 0.001
    config.internal_structure_containment_samples_per_beam = 5
    config.shell_wingbox_generation_enabled = False
    config.tail_root_carrythrough_enabled = False
    mesh = prepare_surface_mesh(dataset, config, mesh_role="structural")
    return mesh, config


class FuselageContainmentFixTests(unittest.TestCase):
    def test_inset_point_keeps_inside_unchanged_and_insets_outside(self) -> None:
        # Concave annular boundary: margin(r) = R(r) with a sharp dip near r=0.8.
        def margin_fn(xyz: tuple[float, float, float]) -> float:
            r = math.hypot(xyz[1], xyz[2])
            return 0.75 - r

        inside = (5.0, 0.5, 0.0)
        self.assertEqual(_inset_point_to_margin(inside, (5.0, 0.0, 0.0), margin_fn, 0.002), inside)

        outside = (5.0, 0.9, 0.0)
        repaired = _inset_point_to_margin(outside, (5.0, 0.0, 0.0), margin_fn, 0.002)
        self.assertAlmostEqual(repaired[0], 5.0, places=12)
        self.assertGreaterEqual(margin_fn(repaired), 0.002)
        self.assertLess(margin_fn(repaired), 0.003)

    def test_inset_point_handles_non_monotonic_concave_pocket(self) -> None:
        # Outside band for r in (0.60, 0.72), inside again for r in [0.72, 0.90] and r <= 0.60.
        def margin_fn(xyz: tuple[float, float, float]) -> float:
            r = math.hypot(xyz[1], xyz[2])
            if 0.60 < r < 0.72:
                return -0.02
            return 0.90 - r

        repaired = _inset_point_to_margin((2.0, 0.95, 0.0), (2.0, 0.0, 0.0), margin_fn, 0.002)
        self.assertGreaterEqual(margin_fn(repaired), 0.002)
        self.assertGreater(repaired[1], 0.85)

    def test_inset_segment_clears_concave_chord_sag(self) -> None:
        # Endpoints at y=0.8 are both inside, while the straight chord midpoint (x=1, y=0.8) dips outside.
        def margin_fn(xyz: tuple[float, float, float]) -> float:
            x, y, z = xyz
            r_skin = 0.9 - 0.2 * math.exp(-((x - 1.0) / 0.35) ** 2)
            return r_skin - math.hypot(y, z)

        pos_a = (0.0, 0.8, 0.0)
        pos_b = (2.0, 0.8, 0.0)
        self.assertGreaterEqual(margin_fn(pos_a), 0.002)
        self.assertGreaterEqual(margin_fn(pos_b), 0.002)
        self.assertLess(margin_fn((1.0, 0.8, 0.0)), 0.0)

        new_a, new_b = _inset_segment_to_margin(
            pos_a, (0.0, 0.0, 0.0), False,
            pos_b, (2.0, 0.0, 0.0), True,
            margin_fn, 0.002, 5,
        )
        self.assertEqual(new_a, pos_a)
        for t in np.linspace(0.0, 1.0, 5):
            pt = tuple(float(new_a[k] + t * (new_b[k] - new_a[k])) for k in range(3))
            self.assertGreaterEqual(margin_fn(pt), 0.002)

    def test_closed_concave_fuselage_secondary_frame_and_longeron_pass_1mm(self) -> None:
        mesh, config = _closed_concave_fuselage_mesh()
        beam_model = augment_with_internal_structure(mesh, None, config)
        self.assertIsNotNone(beam_model)

        bdf = BDF(debug=False)
        for node in mesh.nodes:
            bdf.add_grid(node.structural_nid, list(node.xyz))
        for node in beam_model.beam_nodes:
            bdf.add_grid(node.nid, list(node.xyz))
        for elem in mesh.elements:
            bdf.add_ctria3(elem.structural_eid, elem.structural_pid, [mesh.node_by_ref(r).structural_nid for r in elem.node_refs])
        surface = ClosedSurfaceMargin(bdf, config)

        target_roles = {
            "internal_fuselage_secondary_frame",
            "internal_fuselage_longeron",
            "internal_fuselage_secondary_longeron",
        }
        checked = 0
        for elem in beam_model.beam_elements:
            if elem.component_name not in target_roles:
                continue
            pa = np.asarray(bdf.nodes[elem.ga].xyz, dtype=float)
            pb = np.asarray(bdf.nodes[elem.gb].xyz, dtype=float)
            for t in np.linspace(0.0, 1.0, 5):
                margin = surface.margin(pa + t * (pb - pa))
                self.assertGreaterEqual(
                    margin,
                    config.internal_structure_containment_tolerance,
                    f"{elem.component_name} EID={elem.eid} t={t} margin={margin:.6f}",
                )
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
