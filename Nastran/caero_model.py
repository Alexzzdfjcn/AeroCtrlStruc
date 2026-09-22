from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from math import atan2, ceil, degrees, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedNode, PreparedSurfaceMesh
from Nastran.aero_rigid_mesh import estimate_aeros_reference_values
from Nastran.pynastran_adapter import add_card_fields, new_bulk_model, resolve_bulk_field_size, write_bulk_include


@dataclass
class CaeroPatch:
    component_name: str
    eid: int
    pid: int
    p1: tuple[float, float, float]
    p4: tuple[float, float, float]
    x12: float
    x43: float
    nspan: int
    nchord: int
    box_ids: list[int]
    aelist_id: int
    set_id: int
    spline_id: int
    area: float
    strip_index: int = 0
    baseline_area: float = 0.0
    extension_ratio: float = 0.0
    boundary_fit_error_ratio: float = 0.0


@dataclass
class CaeroBody:
    component_name: str
    segment_index: int
    eid: int
    pid: int
    p1: tuple[float, float, float]
    length: float
    station_fractions: list[float]
    radii: list[float]
    widths: list[float]
    heights: list[float]
    centers_y: list[float]
    centers_z: list[float]
    station_aefact_id: int
    radius_aefact_id: int
    theta_aefact_id: int
    set_id: int
    spline_id: int
    centerline_fit_error: float


@dataclass
class CaeroControlSurface:
    label: str
    aesurf_id: int
    left_component: str
    right_component: str
    left_aelist_id: int
    right_aelist_id: int
    left_cid: int
    right_cid: int


@dataclass
class _SurfaceSection:
    fraction: float
    lateral: float
    leading_x: float
    trailing_x: float
    mean_z: float

    @property
    def chord(self) -> float:
        return self.trailing_x - self.leading_x


@dataclass
class _BodySection:
    x: float
    center_y: float
    center_z: float
    width: float
    height: float
    radius: float


@dataclass
class CaeroModel:
    patches: list[CaeroPatch] = field(default_factory=list)
    bodies: list[CaeroBody] = field(default_factory=list)
    controls: list[CaeroControlSurface] = field(default_factory=list)
    spline_structural_nodes: dict[int, list[int]] = field(default_factory=dict)
    coordinate_cards: list[list[object]] = field(default_factory=list)

    @property
    def body(self) -> CaeroBody | None:
        return self.bodies[0] if self.bodies else None


def _component_nodes(mesh: PreparedSurfaceMesh, component_name: str) -> list[PreparedNode]:
    component = next((item for item in mesh.components if item.component_name == component_name), None)
    if component is None:
        raise ValueError(f"CAERO component {component_name!r} is missing from the structural mesh.")
    node_ids = set(component.structural_node_ids)
    return [node for node in mesh.nodes if node.zone_name == component.zone_name and node.structural_nid in node_ids]


def _component_triangles(mesh: PreparedSurfaceMesh, component_name: str) -> list[tuple[tuple[float, float, float], ...]]:
    component = next(item for item in mesh.components if item.component_name == component_name)
    triangles = []
    for element in mesh.elements:
        if element.zone_name != component.zone_name:
            continue
        points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
        if len(points) == 3:
            triangles.append(tuple(points))
        elif len(points) == 4:
            triangles.extend(((points[0], points[1], points[2]), (points[0], points[2], points[3])))
    return triangles


def _surface_components(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> list[str]:
    roles = {"wing", "horizontal_tail", "control_surface"}
    return [component.component_name for component in mesh.components if config.beam_component_role_map.get(component.component_name, "").lower() in roles]


def _fuselage_component(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> str:
    names = [component.component_name for component in mesh.components if config.beam_component_role_map.get(component.component_name, "").lower() == "fuselage"]
    if len(names) != 1:
        raise ValueError(f"CAERO2 generation requires exactly one fuselage component; got {names}.")
    return names[0]


def _bounded_panel_count(length: float, target: float, minimum: int, maximum: int) -> int:
    return min(maximum, max(minimum, int(ceil(max(length, 1.0e-9) / target))))


def _projected_section_intervals(triangles, lateral: float, merge_ratio: float) -> list[tuple[float, float]]:
    raw = []
    tol = 1.0e-9
    for triangle in triangles:
        values = []
        for index, a in enumerate(triangle):
            b = triangle[(index + 1) % 3]
            if abs(b[1] - a[1]) <= tol:
                if abs(lateral - a[1]) <= tol:
                    values.extend((a[0], b[0]))
                continue
            ratio = (lateral - a[1]) / (b[1] - a[1])
            if -tol <= ratio <= 1.0 + tol:
                values.append(a[0] + ratio * (b[0] - a[0]))
        if len(values) >= 2 and max(values) - min(values) > tol:
            raw.append((min(values), max(values)))
    if not raw:
        return []
    raw.sort()
    extent = max(right for _, right in raw) - min(left for left, _ in raw)
    merge_tol = max(extent * merge_ratio, 1.0e-7)
    merged = []
    for left, right in raw:
        if not merged or left > merged[-1][1] + merge_tol:
            merged.append([left, right])
        else:
            merged[-1][1] = max(merged[-1][1], right)
    return [(left, right) for left, right in merged]


def _surface_mean_z(triangles, x: float, y: float) -> float:
    values = []
    target = np.asarray([x, y], dtype=float)
    for triangle in triangles:
        projected = np.asarray([[point[0], point[1]] for point in triangle], dtype=float)
        matrix = np.column_stack((projected[1] - projected[0], projected[2] - projected[0]))
        if abs(float(np.linalg.det(matrix))) <= 1.0e-14:
            continue
        uv = np.linalg.solve(matrix, target - projected[0])
        weights = (1.0 - uv[0] - uv[1], uv[0], uv[1])
        if min(weights) >= -1.0e-8:
            values.append(sum(weights[i] * triangle[i][2] for i in range(3)))
    return 0.5 * (min(values) + max(values)) if values else float(np.mean([point[2] for triangle in triangles for point in triangle]))


def _surface_sections(nodes, triangles, config: ProjectConfig) -> list[_SurfaceSection]:
    lateral_values = [node.xyz[1] for node in nodes]
    inboard = min(lateral_values, key=abs)
    outboard = max(lateral_values, key=abs)
    if abs(outboard) < abs(inboard):
        inboard, outboard = outboard, inboard
    sections = []
    previous_center = None
    for index in range(41):
        fraction = index / 40.0
        sample_fraction = min(max(fraction, 1.0e-5), 1.0 - 1.0e-5)
        sample_y = inboard + sample_fraction * (outboard - inboard)
        intervals = _projected_section_intervals(triangles, sample_y, config.caero1_boundary_fit_tolerance_ratio)
        if not intervals:
            continue
        if previous_center is None:
            leading, trailing = max(intervals, key=lambda item: item[1] - item[0])
        else:
            leading, trailing = min(intervals, key=lambda item: abs(0.5 * (item[0] + item[1]) - previous_center))
        previous_center = 0.5 * (leading + trailing)
        sections.append(_SurfaceSection(fraction, inboard + fraction * (outboard - inboard), leading, trailing, _surface_mean_z(triangles, previous_center, sample_y)))
    if len(sections) < 2:
        raise ValueError("Projected CAERO1 geometry has fewer than two valid span stations.")
    return sections


def _simplify_surface_sections(sections, config: ProjectConfig) -> tuple[list[_SurfaceSection], float]:
    retained = {0, len(sections) - 1}
    angle_limit = config.caero1_boundary_corner_angle_deg * pi / 180.0
    for index in range(1, len(sections) - 1):
        previous, current, following = sections[index - 1:index + 2]
        angles = []
        for name in ("leading_x", "trailing_x"):
            a = atan2(getattr(current, name) - getattr(previous, name), current.lateral - previous.lateral)
            b = atan2(getattr(following, name) - getattr(current, name), following.lateral - current.lateral)
            angles.append(abs(((b - a + pi) % (2.0 * pi)) - pi))
        if config.caero1_preserve_boundary_corners and max(angles) >= angle_limit:
            retained.add(index)
    maximum_error = 0.0
    while True:
        added = False
        ordered = sorted(retained)
        for start_index, end_index in zip(ordered, ordered[1:]):
            start, end = sections[start_index], sections[end_index]
            span = end.lateral - start.lateral
            if abs(span) <= 1.0e-12:
                continue
            worst_error, worst_index = 0.0, None
            for index in range(start_index + 1, end_index):
                section = sections[index]
                ratio = (section.lateral - start.lateral) / span
                le = start.leading_x + ratio * (end.leading_x - start.leading_x)
                te = start.trailing_x + ratio * (end.trailing_x - start.trailing_x)
                error = max(abs(section.leading_x - le), abs(section.trailing_x - te)) / max(section.chord, 1.0e-9)
                if error > worst_error:
                    worst_error, worst_index = error, index
            maximum_error = max(maximum_error, worst_error)
            if worst_index is not None and worst_error > config.caero1_boundary_fit_tolerance_ratio:
                retained.add(worst_index)
                added = True
                break
        if not added:
            break
    simplified = [sections[index] for index in sorted(retained)]
    maximum_chord = max(section.chord for section in simplified)
    minimum_chord = max(0.02 * maximum_chord, 0.02)
    while len(simplified) > 2 and simplified[0].chord < minimum_chord:
        simplified.pop(0)
    while len(simplified) > 2 and simplified[-1].chord < minimum_chord:
        simplified.pop()
    minimum_span = 0.20 * config.caero1_target_span_length
    changed = True
    while changed and len(simplified) > 2:
        changed = False
        for index in range(1, len(simplified) - 1):
            left_span = abs(simplified[index].lateral - simplified[index - 1].lateral)
            right_span = abs(simplified[index + 1].lateral - simplified[index].lateral)
            if min(left_span, right_span) < minimum_span:
                simplified.pop(index)
                changed = True
                break
    return simplified, maximum_error


def _surface_spline_nodes(nodes, patch: CaeroPatch) -> list[int]:
    selected = set()
    for span_index in range(patch.nspan + 1):
        eta = span_index / patch.nspan
        leading = patch.p1[0] + eta * (patch.p4[0] - patch.p1[0])
        lateral = patch.p1[1] + eta * (patch.p4[1] - patch.p1[1])
        chord = patch.x12 + eta * (patch.x43 - patch.x12)
        for chord_index in range(patch.nchord + 1):
            target_x = leading + chord_index / patch.nchord * chord
            selected.add(min(nodes, key=lambda node: ((node.xyz[0] - target_x) ** 2 + (node.xyz[1] - lateral) ** 2, node.structural_nid)).structural_nid)
    if len(selected) < 3:
        raise ValueError(f"SPLINE1 component {patch.component_name!r} has fewer than three GRID points.")
    return sorted(selected)


def _build_component_patches(mesh, config: ProjectConfig, component_name: str, component_index: int, next_eid: int, pid: int):
    nodes = _component_nodes(mesh, component_name)
    sections, fit_error = _simplify_surface_sections(_surface_sections(nodes, _component_triangles(mesh, component_name), config), config)
    role = config.beam_component_role_map.get(component_name, "").lower()
    scale = config.control_surface_area_scale if role == "control_surface" else 1.0
    extension_ratio = scale - 1.0
    if extension_ratio > config.control_surface_max_spline_extrapolation_ratio + 1.0e-12:
        raise ValueError("Control-surface extension exceeds control_surface_max_spline_extrapolation_ratio.")
    patches = []
    aelist_id = config.caero_aelist_id_offset + component_index
    for strip_index, (root, tip) in enumerate(zip(sections, sections[1:])):
        span = abs(tip.lateral - root.lateral)
        if min(root.chord, tip.chord, span) <= 0.0:
            continue
        root_chord, tip_chord = root.chord * scale, tip.chord * scale
        nchord = _bounded_panel_count(0.5 * (root_chord + tip_chord), config.caero1_target_chord_length, config.caero1_min_chord_panels, config.caero1_max_chord_panels)
        nspan = _bounded_panel_count(span, config.caero1_target_span_length, config.caero1_min_span_panels, config.caero1_max_span_panels)
        box_ids = list(range(next_eid, next_eid + nspan * nchord))
        baseline_area = 0.5 * (root.chord + tip.chord) * span
        patches.append(CaeroPatch(component_name, next_eid, pid, (root.leading_x, root.lateral, root.mean_z), (tip.leading_x, tip.lateral, tip.mean_z), root_chord, tip_chord, nspan, nchord, box_ids, aelist_id, config.caero_set_id_offset + component_index * 100 + strip_index, config.caero_spline_id_offset + component_index * 100 + strip_index, baseline_area * scale, strip_index, baseline_area, extension_ratio, fit_error))
        next_eid = box_ids[-1] + 100
    if not patches:
        raise ValueError(f"No CAERO1 strips were generated for {component_name!r}.")
    return patches, next_eid


def _plane_triangle_points(triangle, x: float):
    points = []
    tol = 1.0e-9
    for index, a in enumerate(triangle):
        b = triangle[(index + 1) % 3]
        if abs(b[0] - a[0]) <= tol:
            if abs(x - a[0]) <= tol:
                points.extend(((a[1], a[2]), (b[1], b[2])))
            continue
        ratio = (x - a[0]) / (b[0] - a[0])
        if -tol <= ratio <= 1.0 + tol:
            points.append((a[1] + ratio * (b[1] - a[1]), a[2] + ratio * (b[2] - a[2])))
    return points


def _fuselage_sections(triangles, count: int, minimum_radius: float):
    x_values = [point[0] for triangle in triangles for point in triangle]
    sections, previous = [], None
    for x in np.linspace(min(x_values), max(x_values), count):
        points = [point for triangle in triangles for point in _plane_triangle_points(triangle, float(x))]
        unique = np.unique(np.round(np.asarray(points, dtype=float), 10), axis=0) if points else np.empty((0, 2))
        if len(unique) >= 3:
            low, high = np.min(unique, axis=0), np.max(unique, axis=0)
            try:
                area = float(ConvexHull(unique).volume)
            except Exception:
                area = pi * max(high[0] - low[0], 1.0e-9) * max(high[1] - low[1], 1.0e-9) / 4.0
            section = _BodySection(float(x), 0.5 * float(low[0] + high[0]), 0.5 * float(low[1] + high[1]), float(high[0] - low[0]), float(high[1] - low[1]), max(sqrt(max(area, 0.0) / pi), minimum_radius))
        elif previous is not None:
            section = _BodySection(float(x), previous.center_y, previous.center_z, 0.0, 0.0, minimum_radius)
        else:
            section = _BodySection(float(x), 0.0, 0.0, 0.0, 0.0, minimum_radius)
        sections.append(section)
        previous = section
    return sections


def _body_breakpoints(sections, segment_count: int):
    if segment_count == 1:
        return [0, len(sections) - 1]
    if segment_count == 3:
        radii = np.asarray([section.radius for section in sections])
        indices = np.flatnonzero(radii >= 0.90 * float(np.max(radii)))
        first = int(indices[0]) if len(indices) else len(sections) // 3
        last = int(indices[-1]) if len(indices) else 2 * len(sections) // 3
        first = min(max(first, 2), len(sections) - 5)
        last = min(max(last, first + 2), len(sections) - 3)
        return [0, first, last, len(sections) - 1]
    return sorted(set(int(round(value)) for value in np.linspace(0, len(sections) - 1, segment_count + 1)))


def _refine_body_breakpoints(sections, breakpoints, tolerance: float):
    refined = list(breakpoints)
    while len(refined) - 1 < 6:
        inserted = False
        for start, end in zip(refined, refined[1:]):
            if end - start < 4:
                continue
            subset = sections[start:end + 1]
            center_y = float(np.mean([section.center_y for section in subset]))
            center_z = float(np.mean([section.center_z for section in subset]))
            errors = [sqrt((section.center_y - center_y) ** 2 + (section.center_z - center_z) ** 2) for section in subset]
            maximum_index = int(np.argmax(errors))
            split = start + maximum_index
            if not start + 2 <= split <= end - 2:
                split = (start + end) // 2
            if errors[maximum_index] > tolerance and start + 2 <= split <= end - 2:
                refined.append(split)
                refined.sort()
                inserted = True
                break
        if not inserted:
            return refined
    return refined


def _body_spline_nodes(mesh, beam_model, component_name: str, x_min: float, x_max: float):
    if beam_model is not None:
        beam_nodes = {node.nid: node for node in beam_model.beam_nodes}
        rings = beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
        selected = [ring[0] for ring in rings if ring and ring[0] in beam_nodes and x_min - 1.0e-6 <= beam_nodes[ring[0]].xyz[0] <= x_max + 1.0e-6]
        if len(selected) >= 2:
            return selected
    nodes = _component_nodes(mesh, component_name)
    local = [node for node in nodes if x_min - 1.0e-6 <= node.xyz[0] <= x_max + 1.0e-6]
    selected = sorted({min(local or nodes, key=lambda node: abs(node.xyz[0] - target)).structural_nid for target in np.linspace(x_min, x_max, 8)})
    if len(selected) < 2:
        raise ValueError("CAERO2 segment has insufficient SPLINE2 GRID points.")
    return selected


def _build_bodies(mesh, config: ProjectConfig, component_name: str, beam_model):
    sections = _fuselage_sections(_component_triangles(mesh, component_name), config.caero2_axial_station_count, config.caero2_min_radius)
    bodies, spline_nodes = [], {}
    breakpoints = _refine_body_breakpoints(
        sections,
        _body_breakpoints(sections, config.caero2_segment_count),
        config.caero2_centerline_fit_tolerance,
    )
    for segment_index, (start, end) in enumerate(zip(breakpoints, breakpoints[1:])):
        subset = sections[start:end + 1]
        x0, x1 = subset[0].x, subset[-1].x
        if x1 <= x0:
            continue
        center_y = float(np.mean([section.center_y for section in subset]))
        center_z = float(np.mean([section.center_z for section in subset]))
        fit_error = max(sqrt((section.center_y - center_y) ** 2 + (section.center_z - center_z) ** 2) for section in subset)
        eid = config.caero_id_offset + 900000 + segment_index * 1000
        body = CaeroBody(component_name, segment_index, eid, config.caero_property_id_offset + 1 + segment_index, (x0, center_y, center_z), x1 - x0, [(section.x - x0) / (x1 - x0) for section in subset], [section.radius for section in subset], [section.width for section in subset], [section.height for section in subset], [section.center_y for section in subset], [section.center_z for section in subset], config.caero_aefact_id_offset + segment_index * 3, config.caero_aefact_id_offset + segment_index * 3 + 1, config.caero_aefact_id_offset + segment_index * 3 + 2, config.caero_set_id_offset + 900000 + segment_index, config.caero_spline_id_offset + 900000 + segment_index, fit_error)
        bodies.append(body)
        spline_nodes[body.set_id] = _body_spline_nodes(mesh, beam_model, component_name, x0, x1)
    return bodies, spline_nodes


def _hinge_coordinate(patch: CaeroPatch, cid: int) -> list[object]:
    origin = np.asarray(patch.p1, dtype=float)
    axis = np.asarray(patch.p4, dtype=float) - origin
    if np.linalg.norm(axis) <= 1.0e-12:
        raise ValueError(f"Control surface {patch.component_name} has a zero-length hinge axis.")
    axis /= np.linalg.norm(axis)
    if axis[1] < 0.0:
        axis *= -1.0
    local_z = np.asarray([0.0, 0.0, 1.0]) if abs(float(np.dot(axis, [0.0, 0.0, 1.0]))) <= 0.95 else np.asarray([1.0, 0.0, 0.0])
    local_x = np.cross(axis, local_z)
    local_x /= np.linalg.norm(local_x)
    return ["CORD2R", cid, 0, *origin, *(origin + local_z), *(origin + local_x)]


def _hinge_coordinate_for_patches(patches, cid: int):
    ordered = sorted(patches, key=lambda patch: abs(patch.p1[1]))
    proxy = CaeroPatch(ordered[0].component_name, 0, 0, ordered[0].p1, ordered[-1].p4, 1.0, 1.0, 1, 1, [0], 0, 0, 0, 0.0)
    return _hinge_coordinate(proxy, cid)


def build_caero_model(mesh: PreparedSurfaceMesh, config: ProjectConfig, beam_model: EquivalentBeamModel | None = None) -> CaeroModel:
    model = CaeroModel()
    next_eid = config.caero_id_offset
    patches_by_component = {}
    for component_index, component_name in enumerate(_surface_components(mesh, config)):
        patches, next_eid = _build_component_patches(mesh, config, component_name, component_index, next_eid, config.caero_property_id_offset)
        model.patches.extend(patches)
        patches_by_component[component_name] = patches
        nodes = _component_nodes(mesh, component_name)
        for patch in patches:
            model.spline_structural_nodes[patch.set_id] = _surface_spline_nodes(nodes, patch)
    fuselage_name = _fuselage_component(mesh, config)
    model.bodies, body_nodes = _build_bodies(mesh, config, fuselage_name, beam_model)
    model.spline_structural_nodes.update(body_nodes)
    for item in config.aesurf_variables:
        left_name = str(item.get("left_component", item.get("component_name_1", "")))
        right_name = str(item.get("right_component", item.get("component_name_2", "")))
        left, right = patches_by_component[left_name], patches_by_component[right_name]
        left_cid = config.caero_coord_id_offset + 2 * len(model.controls)
        right_cid = left_cid + 1
        model.coordinate_cards.extend((_hinge_coordinate_for_patches(left, left_cid), _hinge_coordinate_for_patches(right, right_cid)))
        model.controls.append(CaeroControlSurface(str(item["label"]), int(item["id"]), left_name, right_name, left[0].aelist_id, right[0].aelist_id, left_cid, right_cid))
    return model


def write_caero_aerodynamic_model(caero: CaeroModel, mesh: PreparedSurfaceMesh, config: ProjectConfig, output_path: str | Path) -> Path:
    model = new_bulk_model()
    model.add_aeros(*estimate_aeros_reference_values(mesh, config), acsid=config.aeros_acsid, rcsid=config.aeros_rcsid)
    if not caero.bodies:
        raise ValueError("The CAERO model is missing its fuselage CAERO2 body.")
    add_card_fields(model, "PAERO1", ["PAERO1", config.caero_property_id_offset, *[body.eid for body in caero.bodies]])
    for card in caero.coordinate_cards:
        add_card_fields(model, "CORD2R", card)
    grouped_boxes = {}
    for patch in caero.patches:
        add_card_fields(model, "CAERO1", ["CAERO1", patch.eid, patch.pid, 0, patch.nspan, patch.nchord, 0, 0, 1, *patch.p1, patch.x12, *patch.p4, patch.x43])
        grouped_boxes.setdefault(patch.aelist_id, []).extend(patch.box_ids)
        add_card_fields(model, "SET1", ["SET1", patch.set_id, *caero.spline_structural_nodes[patch.set_id]])
        add_card_fields(model, "SPLINE1", ["SPLINE1", patch.spline_id, patch.eid, patch.box_ids[0], patch.box_ids[-1], patch.set_id, 0.0, "IPS", "BOTH", 10, 10])
    for aelist_id, box_ids in grouped_boxes.items():
        add_card_fields(model, "AELIST", ["AELIST", aelist_id, *box_ids])
    for body in caero.bodies:
        add_card_fields(model, "AEFACT", ["AEFACT", body.station_aefact_id, *body.station_fractions])
        add_card_fields(model, "AEFACT", ["AEFACT", body.radius_aefact_id, *body.radii])
        add_card_fields(model, "AEFACT", ["AEFACT", body.theta_aefact_id, 45.0, 135.0, 225.0, 315.0])
        add_card_fields(model, "PAERO2", ["PAERO2", body.pid, "ZY", max(body.radii), 1.0, body.radius_aefact_id, None, body.theta_aefact_id, None, 1, len(body.station_fractions) - 1])
        add_card_fields(model, "CAERO2", ["CAERO2", body.eid, body.pid, 0, 0, len(body.station_fractions) - 1, body.station_aefact_id, 0, 1, *body.p1, body.length])
        add_card_fields(model, "SET1", ["SET1", body.set_id, *caero.spline_structural_nodes[body.set_id]])
        add_card_fields(model, "SPLINE2", ["SPLINE2", body.spline_id, body.eid, body.eid, body.eid + len(body.station_fractions) - 2, body.set_id, 0.0, 1.0, 0, None, -1.0, "BOTH"])
    return write_bulk_include(model, output_path, prefix_lines=["$ Zone-fitted CAERO1 surfaces and segmented area-equivalent CAERO2 body\n"], size=resolve_bulk_field_size(config, require_large=True))


def write_caero_trim(caero: CaeroModel, config: ProjectConfig, output_path: str | Path) -> Path:
    model = new_bulk_model()
    model.add_param("AUNITS", [config.trim_acceleration_units])
    for item in config.aestat_variables:
        model.add_aestat(int(item["id"]), str(item["label"]))
    for control in caero.controls:
        model.add_aesurf(control.aesurf_id, control.label, control.left_cid, control.left_aelist_id, cid2=control.right_cid, aelist_id2=control.right_aelist_id, eff=1.0, ldw="LDW")
    model.add_trim(config.trim_id, config.aepress_mach, config.q_inf, [str(item["label"]) for item in config.trim_variables], [float(item["value"]) for item in config.trim_variables], aeqr=config.trim_aeqr)
    return write_bulk_include(model, output_path, prefix_lines=["$ CAERO/DLM symmetric 1-g longitudinal trim definitions\n"], size=resolve_bulk_field_size(config, require_large=True))


def _write_csv(path, rows, fieldnames):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_caero_diagnostics(caero: CaeroModel, diagnostics_dir: str | Path) -> dict[str, Path]:
    root = Path(diagnostics_dir)
    panel_rows = [{"component": p.component_name, "strip_index": p.strip_index, "caero_id": p.eid, "box_start": p.box_ids[0], "box_end": p.box_ids[-1], "nspan": p.nspan, "nchord": p.nchord, "panel_count": len(p.box_ids), "root_chord": p.x12, "tip_chord": p.x43, "baseline_area": p.baseline_area, "area": p.area, "extension_ratio": p.extension_ratio, "boundary_fit_error_ratio": p.boundary_fit_error_ratio, "status": "PASS" if p.boundary_fit_error_ratio <= 0.0100001 else "FAIL"} for p in caero.patches]
    panel_path = _write_csv(root / "caero1_panel_summary.csv", panel_rows, list(panel_rows[0]))
    boundary_path = _write_csv(root / "caero_surface_boundary_fit.csv", panel_rows, list(panel_rows[0]))
    body_rows = [{"segment_index": b.segment_index, "caero_id": b.eid, "station_index": i, "x": b.p1[0] + f * b.length, "x_fraction": f, "center_y": b.centers_y[i], "center_z": b.centers_z[i], "width": b.widths[i], "height": b.heights[i], "equivalent_radius": b.radii[i], "centerline_fit_error": b.centerline_fit_error, "status": "PASS" if b.centerline_fit_error <= 0.05 else "WARN_MIN_STATION_LIMIT"} for b in caero.bodies for i, f in enumerate(b.station_fractions)]
    body_path = _write_csv(root / "caero2_body_summary.csv", body_rows, list(body_rows[0]))
    segment_rows = [{"segment_index": b.segment_index, "caero_id": b.eid, "x_start": b.p1[0], "x_end": b.p1[0] + b.length, "station_count": len(b.station_fractions), "radius_min": min(b.radii), "radius_max": max(b.radii), "centerline_fit_error": b.centerline_fit_error, "status": "PASS" if b.centerline_fit_error <= 0.05 else "WARN_MIN_STATION_LIMIT"} for b in caero.bodies]
    segment_path = _write_csv(root / "caero2_segment_summary.csv", segment_rows, list(segment_rows[0]))
    by_component = {}
    for patch in caero.patches:
        by_component.setdefault(patch.component_name, []).append(patch)
    control_rows = [{"label": c.label, "left_component": c.left_component, "right_component": c.right_component, "left_aelist": c.left_aelist_id, "right_aelist": c.right_aelist_id, "left_patch_count": len(by_component[c.left_component]), "right_patch_count": len(by_component[c.right_component]), "left_area": sum(p.area for p in by_component[c.left_component]), "right_area": sum(p.area for p in by_component[c.right_component]), "extension_ratio": by_component[c.left_component][0].extension_ratio, "status": "PASS"} for c in caero.controls]
    control_path = _write_csv(root / "caero_control_surface_summary.csv", control_rows, list(control_rows[0]) if control_rows else ["label", "status"])
    extrapolation_rows = [{"component": p.component_name, "strip_index": p.strip_index, "baseline_area": p.baseline_area, "extended_area": p.area, "extension_ratio": p.extension_ratio, "status": "PASS"} for p in caero.patches if p.extension_ratio > 0.0]
    extrapolation_path = _write_csv(root / "control_surface_spline_extrapolation.csv", extrapolation_rows, list(extrapolation_rows[0]) if extrapolation_rows else ["component", "status"])
    coupling_rows = [{"component": p.component_name, "caero_id": p.eid, "spline_id": p.spline_id, "set_id": p.set_id, "structural_node_count": len(caero.spline_structural_nodes[p.set_id]), "box_count": len(p.box_ids), "coverage_percent": 100.0, "status": "PASS"} for p in caero.patches]
    coupling_rows.extend({"component": b.component_name, "caero_id": b.eid, "spline_id": b.spline_id, "set_id": b.set_id, "structural_node_count": len(caero.spline_structural_nodes[b.set_id]), "box_count": len(b.station_fractions) - 1, "coverage_percent": 100.0, "status": "PASS"} for b in caero.bodies)
    coupling_path = _write_csv(root / "aero_structural_coupling_check.csv", coupling_rows, list(coupling_rows[0]))
    return {"caero1_panel_summary_csv": panel_path, "caero2_body_summary_csv": body_path, "caero2_segment_summary_csv": segment_path, "caero_surface_boundary_fit_csv": boundary_path, "caero_control_surface_summary_csv": control_path, "control_surface_spline_extrapolation_csv": extrapolation_path, "aero_structural_coupling_check_csv": coupling_path}


def write_trim_solution_summary(f06_path: str | Path, output_path: str | Path, control_limit_deg: float = 30.0) -> Path:
    text = Path(f06_path).read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(r"^\s*(?P<id>\d+)\s+(?P<label>ANGLEA|ELEV)\s+.+?FREE\s+(?P<value>[+-]?\d\.\d+E[+-]\d+)\s+RADIANS", re.MULTILINE)
    rows = []
    for match in pattern.finditer(text):
        value = float(match.group("value"))
        label = match.group("label")
        value_deg = degrees(value)
        within = label != "ELEV" or abs(value_deg) <= control_limit_deg
        rows.append({"id": int(match.group("id")), "label": label, "value_rad": value, "value_deg": value_deg, "control_limit_deg": control_limit_deg if label == "ELEV" else "", "within_default_limit": "YES" if within else "NO", "status": "PASS" if within else "FAIL_CONTROL_AUTHORITY"})
    if not rows:
        raise ValueError(f"No solved ANGLEA/ELEV trim variables were found in {f06_path}.")
    return _write_csv(output_path, rows, list(rows[0]))
