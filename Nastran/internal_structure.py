from __future__ import annotations

from Nastran.output_layout import result_path

from Nastran.output_layout import open_result

import csv
from collections import Counter
from math import atan2, ceil, cos, pi, sin
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from config import ProjectConfig
from mesh.mesh_data import (
    BeamElement,
    BeamNode,
    BeamProperty,
    EquivalentBeamModel,
    InternalShellElement,
    InternalShellProperty,
    PreparedNode,
    PreparedSurfaceMesh,
    Rbe2Connection,
    Rbe3Connection,
)


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _aircraft_axis_indices(config: ProjectConfig) -> tuple[int, int, int]:
    """Return longitudinal, lateral, and vertical Cartesian indices."""
    axis_map = config.aircraft_axis_map
    return (
        AXIS_INDEX[axis_map["longitudinal"]],
        AXIS_INDEX[axis_map["lateral"]],
        AXIS_INDEX[axis_map["vertical"]],
    )


def _axis_xyz(
    longitudinal: float,
    lateral: float,
    vertical: float,
    config: ProjectConfig,
) -> tuple[float, float, float]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    values = [0.0, 0.0, 0.0]
    values[longitudinal_index] = longitudinal
    values[lateral_index] = lateral
    values[vertical_index] = vertical
    return tuple(values)


def _distance_squared(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((left - right) ** 2 for left, right in zip(a, b))


def _triangle_aspect_ratio(nodes: list[BeamNode]) -> float:
    points = [np.asarray(node.xyz, dtype=float) for node in nodes]
    edges = [
        float(np.linalg.norm(points[1] - points[0])),
        float(np.linalg.norm(points[2] - points[1])),
        float(np.linalg.norm(points[0] - points[2])),
    ]
    area = 0.5 * float(np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])))
    return max(edges) ** 2 / max(2.0 * area, 1.0e-16)


def _best_quad_triangles(
    a: BeamNode,
    b: BeamNode,
    c: BeamNode,
    d: BeamNode,
) -> tuple[list[BeamNode], list[BeamNode]]:
    candidates = (([a, b, c], [a, c, d]), ([a, b, d], [b, c, d]))
    return min(
        candidates,
        key=lambda pair: max(_triangle_aspect_ratio(pair[0]), _triangle_aspect_ratio(pair[1])),
    )


def _orientation(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    direction = tuple(right - left for left, right in zip(a, b))
    candidates = [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)]
    return min(candidates, key=lambda vector: abs(sum(x * y for x, y in zip(direction, vector))))


def _component_nodes(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    role: str,
) -> list[tuple[str, list[PreparedNode]]]:
    result: list[tuple[str, list[PreparedNode]]] = []
    for component in mesh.components:
        component_role = config.beam_component_role_map.get(component.component_name, "").lower()
        if component_role != role:
            continue
        ids = set(component.structural_node_ids)
        nodes = [
            node
            for node in mesh.nodes
            if node.zone_name == component.zone_name and node.structural_nid in ids
        ]
        if nodes:
            result.append((component.component_name, nodes))
    return result


def _layout_for_role(config: ProjectConfig, role: str) -> dict[str, list[float]]:
    configured = config.internal_structure_layouts.get(role)
    if configured is not None:
        return configured
    return {
        "spar_chord_fractions": list(config.wing_spar_chord_fractions),
        "rib_span_fractions": list(config.wing_rib_span_fractions),
        "rib_chord_fractions": list(config.wing_rib_chord_fractions),
    }


def _section_nodes(
    nodes: list[PreparedNode],
    axis_index: int,
    target: float,
    fraction_band: float = 0.025,
) -> list[PreparedNode]:
    values = [node.xyz[axis_index] for node in nodes]
    band = max((max(values) - min(values)) * fraction_band, 1.0e-6)
    selected = [node for node in nodes if abs(node.xyz[axis_index] - target) <= band]
    if len(selected) >= 4:
        return selected
    return sorted(nodes, key=lambda node: abs(node.xyz[axis_index] - target))[:max(4, len(selected))]


def _component_surface_triangles(
    mesh: PreparedSurfaceMesh,
    component_name: str,
) -> list[tuple[tuple[float, float, float], ...]]:
    component = next(item for item in mesh.components if item.component_name == component_name)
    triangles: list[tuple[tuple[float, float, float], ...]] = []
    for element in mesh.elements:
        if element.zone_name != component.zone_name:
            continue
        points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
        if len(points) == 3:
            triangles.append(tuple(points))
        elif len(points) == 4:
            triangles.append((points[0], points[1], points[2]))
            triangles.append((points[0], points[2], points[3]))
    return triangles


def _projected_section_intervals(
    triangles: list[tuple[tuple[float, float, float], ...]],
    target_lateral: float,
    config: ProjectConfig,
) -> list[tuple[float, float]]:
    longitudinal_index, lateral_index, _ = _aircraft_axis_indices(config)
    raw_intervals: list[tuple[float, float]] = []
    tolerance = 1.0e-9
    for triangle in triangles:
        intersections: list[float] = []
        for index, point_a in enumerate(triangle):
            point_b = triangle[(index + 1) % 3]
            lateral_a = point_a[lateral_index]
            lateral_b = point_b[lateral_index]
            if abs(lateral_b - lateral_a) <= tolerance:
                if abs(target_lateral - lateral_a) <= tolerance:
                    intersections.extend(
                        [point_a[longitudinal_index], point_b[longitudinal_index]]
                    )
                continue
            ratio = (target_lateral - lateral_a) / (lateral_b - lateral_a)
            if -tolerance <= ratio <= 1.0 + tolerance:
                intersections.append(
                    point_a[longitudinal_index]
                    + ratio * (point_b[longitudinal_index] - point_a[longitudinal_index])
                )
        if len(intersections) >= 2:
            left = min(intersections)
            right = max(intersections)
            if right - left > tolerance:
                raw_intervals.append((left, right))
    if not raw_intervals:
        return []
    raw_intervals.sort()
    total_extent = max(right for _, right in raw_intervals) - min(left for left, _ in raw_intervals)
    merge_tolerance = max(
        total_extent * config.surface_box_boundary_fit_tolerance_ratio,
        1.0e-7,
    )
    merged: list[list[float]] = []
    for left, right in raw_intervals:
        if not merged or left > merged[-1][1] + merge_tolerance:
            merged.append([left, right])
        else:
            merged[-1][1] = max(merged[-1][1], right)
    return [(left, right) for left, right in merged]


def _select_surface_interval(
    intervals: list[tuple[float, float]],
    preferred_center: float | None = None,
) -> tuple[float, float]:
    if not intervals:
        raise ValueError("The projected surface section does not intersect the component Zone.")
    if preferred_center is None:
        return max(intervals, key=lambda interval: interval[1] - interval[0])
    containing = [
        interval for interval in intervals if interval[0] <= preferred_center <= interval[1]
    ]
    if containing:
        return max(containing, key=lambda interval: interval[1] - interval[0])
    return min(
        intervals,
        key=lambda interval: abs(0.5 * (interval[0] + interval[1]) - preferred_center),
    )


def _surface_vertical_bounds(
    triangles: list[tuple[tuple[float, float, float], ...]],
    longitudinal: float,
    lateral: float,
    config: ProjectConfig,
) -> tuple[float, float] | None:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    vertical_values: list[float] = []
    point = np.asarray([longitudinal, lateral], dtype=float)
    for triangle in triangles:
        projected = np.asarray(
            [[item[longitudinal_index], item[lateral_index]] for item in triangle],
            dtype=float,
        )
        matrix = np.column_stack((projected[1] - projected[0], projected[2] - projected[0]))
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) <= 1.0e-14:
            continue
        uv = np.linalg.solve(matrix, point - projected[0])
        weights = (1.0 - uv[0] - uv[1], uv[0], uv[1])
        if min(weights) < -1.0e-8:
            continue
        vertical_values.append(
            sum(weight * triangle[index][vertical_index] for index, weight in enumerate(weights))
        )
    if len(vertical_values) < 2:
        return None
    return min(vertical_values), max(vertical_values)


def _add_projected_boundary_corner_stations(
    nodes: list[PreparedNode],
    triangles: list[tuple[tuple[float, float, float], ...]],
    fractions: list[float],
    config: ProjectConfig,
    enabled: bool,
) -> list[float]:
    if not enabled or not triangles:
        return sorted(set(fractions))
    _, lateral_index, _ = _aircraft_axis_indices(config)
    span_values = [abs(node.xyz[lateral_index]) for node in nodes]
    span_min = min(span_values)
    span_extent = max(span_values) - span_min
    side_sign = 1.0 if sum(node.xyz[lateral_index] for node in nodes) >= 0.0 else -1.0
    samples: list[tuple[float, float, float]] = []
    for fraction in (index / 40.0 for index in range(1, 40)):
        lateral = side_sign * (span_min + fraction * span_extent)
        intervals = _projected_section_intervals(triangles, lateral, config)
        if not intervals:
            continue
        left, right = _select_surface_interval(intervals)
        samples.append((fraction, left, right))
    threshold = config.surface_box_boundary_corner_angle_deg * pi / 180.0
    corner_fractions: list[float] = []
    for previous, current, following in zip(samples, samples[1:], samples[2:]):
        angles = []
        for edge_index in (1, 2):
            angle_a = atan2(
                current[edge_index] - previous[edge_index],
                current[0] - previous[0],
            )
            angle_b = atan2(
                following[edge_index] - current[edge_index],
                following[0] - current[0],
            )
            angles.append(abs(((angle_b - angle_a + pi) % (2.0 * pi)) - pi))
        if max(angles) >= threshold:
            corner_fractions.append(current[0])
    combined = sorted(set([*fractions, *corner_fractions]))
    filtered: list[float] = []
    for fraction in combined:
        if filtered and fraction - filtered[-1] < 0.02:
            if fraction in fractions:
                filtered[-1] = fraction
            continue
        filtered.append(fraction)
    return filtered


def _wing_station_geometry(
    nodes: list[PreparedNode],
    span_fraction: float,
    config: ProjectConfig,
    triangles: list[tuple[tuple[float, float, float], ...]] | None = None,
    preferred_center: float | None = None,
    signed_span: bool = False,
) -> tuple[float, float, float, float]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    span_values = [
        node.xyz[lateral_index] if signed_span else abs(node.xyz[lateral_index])
        for node in nodes
    ]
    inset = min(max(config.wing_box_tip_inset_fraction, 0.0), 0.1)
    effective_fraction = min(max(span_fraction, inset), 1.0 - inset)
    target_span = min(span_values) + effective_fraction * (max(span_values) - min(span_values))
    if signed_span:
        target_lateral = target_span
    else:
        side_sign = 1.0 if sum(node.xyz[lateral_index] for node in nodes) >= 0.0 else -1.0
        target_lateral = side_sign * target_span
    if triangles and config.surface_box_geometry_method == "projected_triangle_intersection":
        intervals = _projected_section_intervals(triangles, target_lateral, config)
        if intervals:
            longitudinal_min, longitudinal_max = _select_surface_interval(
                intervals,
                preferred_center,
            )
            vertical_samples = [
                bounds
                for longitudinal in (
                    longitudinal_min,
                    0.5 * (longitudinal_min + longitudinal_max),
                    longitudinal_max,
                )
                if (
                    bounds := _surface_vertical_bounds(
                        triangles, longitudinal, target_lateral, config
                    )
                ) is not None
            ]
            if vertical_samples:
                return (
                    longitudinal_min,
                    longitudinal_max,
                    target_lateral,
                    0.5
                    * (
                        min(item[0] for item in vertical_samples)
                        + max(item[1] for item in vertical_samples)
                    ),
                )
    selected = _section_nodes(nodes, lateral_index, target_lateral)
    longitudinal_values = [node.xyz[longitudinal_index] for node in selected]
    vertical_values = [node.xyz[vertical_index] for node in selected]
    return (
        min(longitudinal_values),
        max(longitudinal_values),
        target_lateral,
        0.5 * (min(vertical_values) + max(vertical_values)),
    )


def _wing_box_surface_patch(
    nodes: list[PreparedNode],
    longitudinal: float,
    lateral: float,
    chord: float,
    surface: str,
    used_nids: set[int],
    config: ProjectConfig,
) -> list[PreparedNode]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    radius = max(chord * config.wing_box_skin_patch_radius_fraction, 1.0e-4)
    ordered = sorted(
        {node.structural_nid: node for node in nodes}.values(),
        key=lambda node: (
            (node.xyz[longitudinal_index] - longitudinal) ** 2
            + (node.xyz[lateral_index] - lateral) ** 2,
            node.structural_nid,
        ),
    )
    local = [
        node
        for node in ordered
        if (
            (node.xyz[longitudinal_index] - longitudinal) ** 2
            + (node.xyz[lateral_index] - lateral) ** 2
        ) <= radius**2
    ]
    sample = local if len(local) >= 2 * config.wing_box_skin_patch_node_count else ordered[:40]
    if not sample:
        raise ValueError("No shell GRID points are available for a wing-box skin connection.")
    vertical_mid = 0.5 * (
        min(node.xyz[vertical_index] for node in sample)
        + max(node.xyz[vertical_index] for node in sample)
    )
    if surface == "upper":
        candidates = [node for node in sample if node.xyz[vertical_index] >= vertical_mid]
        candidates.sort(
            key=lambda node: (
                (node.xyz[longitudinal_index] - longitudinal) ** 2
                + (node.xyz[lateral_index] - lateral) ** 2,
                -node.xyz[vertical_index],
                node.structural_nid,
            )
        )
    else:
        candidates = [node for node in sample if node.xyz[vertical_index] <= vertical_mid]
        candidates.sort(
            key=lambda node: (
                (node.xyz[longitudinal_index] - longitudinal) ** 2
                + (node.xyz[lateral_index] - lateral) ** 2,
                node.xyz[vertical_index],
                node.structural_nid,
            )
        )
    available = [node for node in candidates if node.structural_nid not in used_nids]
    if len(available) < config.wing_box_skin_patch_node_count:
        expanded = ordered[: min(240, len(ordered))]
        expanded_mid = 0.5 * (
            min(node.xyz[vertical_index] for node in expanded)
            + max(node.xyz[vertical_index] for node in expanded)
        )
        expanded_candidates = [
            node
            for node in expanded
            if (
                node.xyz[vertical_index] >= expanded_mid
                if surface == "upper"
                else node.xyz[vertical_index] <= expanded_mid
            )
            and node.structural_nid not in used_nids
        ]
        expanded_candidates.sort(
            key=lambda node: (
                (node.xyz[longitudinal_index] - longitudinal) ** 2
                + (node.xyz[lateral_index] - lateral) ** 2,
                node.structural_nid,
            )
        )
        available = expanded_candidates
    selected = available[: config.wing_box_skin_patch_node_count]
    if len(selected) != config.wing_box_skin_patch_node_count:
        raise ValueError(
            f"Wing-box {surface} patch at ({longitudinal:.6g}, {lateral:.6g}) could not find "
            f"{config.wing_box_skin_patch_node_count} unique shell GRID points."
        )
    return selected


def _control_box_section(nodes, triangles, span_fraction, spars, minimum_height, config,
                         signed_span=False):
    geometry = _wing_station_geometry(nodes, span_fraction, config, triangles, signed_span=signed_span)
    x_min, x_max, lateral, _ = geometry
    chord = x_max - x_min
    positions = [x_min + fraction * chord for fraction in spars]
    bounds = [_surface_vertical_bounds(triangles, x, lateral, config) for x in positions]
    if all(b is not None and b[1] - b[0] >= minimum_height for b in bounds):
        return geometry, list(zip(positions, bounds)), False
    # Canted skins can have disjoint XY footprints; retain one continuous ray-valid chord interval.
    search = [x_min + index / 100.0 * chord for index in range(1, 100)]
    longitudinal, transverse, vertical = _aircraft_axis_indices(config)
    points = np.asarray(triangles)
    xy = points[:, :, [longitudinal, transverse]]
    matrix = np.stack((xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]), axis=2)
    usable = abs(np.linalg.det(matrix)) > 1.0e-14
    probes = np.column_stack((search, np.full(len(search), lateral)))
    uv = np.einsum('tij,ptj->pti', np.linalg.inv(matrix[usable]), probes[:, None] - xy[usable, 0])
    weights = np.concatenate((1.0 - uv.sum(axis=2, keepdims=True), uv), axis=2)
    hits = weights.min(axis=2) >= -1.0e-8
    heights = np.sum(weights * points[usable, :, vertical][None], axis=2)
    lower = np.min(np.where(hits, heights, np.inf), axis=1, initial=np.inf)
    upper = np.max(np.where(hits, heights, -np.inf), axis=1, initial=-np.inf)
    valid = (hits.sum(axis=1) >= 2) & (upper - lower >= minimum_height)
    runs = []
    for index in np.flatnonzero(valid):
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    if not runs:
        return None
    run = max(runs, key=len)
    positions = [min(max(x, search[run[0]]), search[run[-1]]) for x in positions]
    minimum_width = max(2.0 * config.internal_structure_min_clearance, 0.02 * chord)
    if any(b - a < minimum_width for a, b in zip(positions, positions[1:])):
        return None
    bounds = [_surface_vertical_bounds(triangles, x, lateral, config) for x in positions]
    if any(b is None or b[1] - b[0] < minimum_height for b in bounds):
        return None
    return geometry, list(zip(positions, bounds)), True


def _fuselage_station_geometry(
    nodes: list[PreparedNode],
    x_fraction: float,
    config: ProjectConfig,
) -> tuple[float, float, float, float, float]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    longitudinal_values = [node.xyz[longitudinal_index] for node in nodes]
    target_longitudinal = min(longitudinal_values) + x_fraction * (
        max(longitudinal_values) - min(longitudinal_values)
    )
    selected = _section_nodes(nodes, longitudinal_index, target_longitudinal, fraction_band=0.02)
    lateral_values = [node.xyz[lateral_index] for node in selected]
    vertical_values = [node.xyz[vertical_index] for node in selected]
    center_lateral = 0.5 * (min(lateral_values) + max(lateral_values))
    center_vertical = 0.5 * (min(vertical_values) + max(vertical_values))
    radius_lateral = max(0.5 * (max(lateral_values) - min(lateral_values)), 1.0e-3)
    radius_vertical = max(0.5 * (max(vertical_values) - min(vertical_values)), 1.0e-3)
    return (
        target_longitudinal,
        center_lateral,
        center_vertical,
        radius_lateral,
        radius_vertical,
    )


def _inset_surface_bounds(
    lower: float,
    upper: float,
    skin_thickness: float,
    internal_thickness: float,
    config: ProjectConfig,
) -> tuple[float, float, float]:
    height = upper - lower
    clearance = max(
        config.internal_structure_clearance_ratio * height,
        config.internal_structure_min_clearance,
        0.5 * (skin_thickness + internal_thickness),
    )
    if 2.0 * clearance >= 0.9 * height:
        raise ValueError(
            f"Local section height {height:.6g} m is too small for the requested internal clearance "
            f"{clearance:.6g} m."
        )
    return lower + clearance, upper - clearance, clearance


def _fuselage_outline_point(
    nodes: list[PreparedNode],
    longitudinal: float,
    angle: float,
    config: ProjectConfig,
) -> tuple[float, float, float, float, float]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    selected = _section_nodes(nodes, longitudinal_index, longitudinal, fraction_band=0.02)
    lateral_values = [node.xyz[lateral_index] for node in selected]
    vertical_values = [node.xyz[vertical_index] for node in selected]
    center_lateral = 0.5 * (min(lateral_values) + max(lateral_values))
    center_vertical = 0.5 * (min(vertical_values) + max(vertical_values))
    direction = (cos(angle), sin(angle))
    candidates = []
    for node in selected:
        dl = node.xyz[lateral_index] - center_lateral
        dv = node.xyz[vertical_index] - center_vertical
        radius = (dl * dl + dv * dv) ** 0.5
        if radius <= 1.0e-12:
            continue
        angular_error = abs(((atan2(dv, dl) - angle + pi) % (2.0 * pi)) - pi)
        candidates.append((angular_error, -radius, node))
    if not candidates:
        raise ValueError("Cannot reconstruct the fuselage section outline from surface GRID points.")
    nearest = min(candidates, key=lambda item: (item[0], item[1]))[2]
    dl = nearest.xyz[lateral_index] - center_lateral
    dv = nearest.xyz[vertical_index] - center_vertical
    projected_radius = max(dl * direction[0] + dv * direction[1], 1.0e-6)
    return longitudinal, center_lateral, center_vertical, projected_radius, nearest.xyz[longitudinal_index]


def _build_outer_skin_margin_fn(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
):
    """Return signed outer-skin margin (positive inside), using exact 3D triangles when closed."""
    from types import SimpleNamespace
    from Nastran.fuselage_box import SurfaceSections
    from Nastran.locked_morph_containment import ClosedSurfaceMargin

    nodes = {
        node.structural_nid: SimpleNamespace(xyz=np.asarray(node.xyz, dtype=float))
        for node in mesh.nodes
    }
    elements = {
        int(element.structural_eid): SimpleNamespace(
            eid=int(element.structural_eid),
            type=element.element_type,
            pid=int(element.structural_pid),
            node_ids=[mesh.node_by_ref(ref).structural_nid for ref in element.node_refs],
        )
        for element in mesh.elements
    }
    proxy = SimpleNamespace(nodes=nodes, elements=elements)
    try:
        return ClosedSurfaceMargin(proxy, config).margin
    except ValueError as exc:
        if "not a closed manifold" not in str(exc):
            raise
        return SurfaceSections(mesh, config).margin


def _inset_scale_for_samples(
    sample_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    margin_fn,
    required_margin: float,
) -> float:
    """Find the largest radial scale in [0, 1] keeping every interpolated sample inside margin."""
    def all_inside(scale: float) -> bool:
        for fixed_part, movable_part, center_part, _ in sample_specs:
            candidate = fixed_part + center_part + scale * movable_part
            if margin_fn(tuple(float(v) for v in candidate)) < required_margin:
                return False
        return True

    if all_inside(1.0):
        return 1.0
    if not all_inside(0.0):
        return 0.0
    # Step down first so non-monotonic concave pockets yield the outermost feasible scale.
    low, high = 0.0, 1.0
    for step in range(1, 201):
        scale = 1.0 - 0.005 * step
        if all_inside(scale):
            low = scale
            high = min(1.0, scale + 0.005)
            break
    for _ in range(20):
        mid = 0.5 * (low + high)
        if all_inside(mid):
            low = mid
        else:
            high = mid
    return low


def _inset_point_to_margin(
    xyz: tuple[float, float, float],
    center_xyz: tuple[float, float, float],
    margin_fn,
    required_margin: float,
) -> tuple[float, float, float]:
    """Radially inset a single point toward center_xyz until margin >= required_margin."""
    point = np.asarray(xyz, dtype=float)
    center = np.asarray(center_xyz, dtype=float)
    if margin_fn(xyz) >= required_margin:
        return xyz
    if margin_fn(tuple(float(v) for v in center)) < required_margin:
        return xyz
    scale = _inset_scale_for_samples([(np.zeros(3), point - center, center, point)], margin_fn, required_margin)
    return tuple(float(v) for v in (center + scale * (point - center)))


def _inset_segment_to_margin(
    pos_a: tuple[float, float, float],
    center_a: tuple[float, float, float],
    move_a: bool,
    pos_b: tuple[float, float, float],
    center_b: tuple[float, float, float],
    move_b: bool,
    margin_fn,
    required_margin: float,
    samples_per_beam: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Radially inset movable segment endpoints so all sampled chord points satisfy required_margin."""
    if not (move_a or move_b):
        return pos_a, pos_b
    pa = np.asarray(pos_a, dtype=float)
    pb = np.asarray(pos_b, dtype=float)
    ca = np.asarray(center_a, dtype=float)
    cb = np.asarray(center_b, dtype=float)
    count = max(int(samples_per_beam), 2)
    sample_specs = []
    for ratio in np.linspace(0.0, 1.0, count):
        wa = 1.0 - float(ratio)
        wb = float(ratio)
        fixed_part = np.zeros(3) if move_a else wa * pa
        if not move_b:
            fixed_part = fixed_part + wb * pb
        center_part = (wa * ca if move_a else np.zeros(3)) + (wb * cb if move_b else np.zeros(3))
        movable_part = (wa * (pa - ca) if move_a else np.zeros(3)) + (wb * (pb - cb) if move_b else np.zeros(3))
        sample_specs.append((fixed_part, movable_part, center_part, wa * pa + wb * pb))
    scale = _inset_scale_for_samples(sample_specs, margin_fn, required_margin)
    if scale >= 1.0:
        return pos_a, pos_b
    new_a = tuple(float(v) for v in (ca + scale * (pa - ca))) if move_a else pos_a
    new_b = tuple(float(v) for v in (cb + scale * (pb - cb))) if move_b else pos_b
    return new_a, new_b



def augment_with_internal_structure(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
) -> EquivalentBeamModel | None:
    if not config.internal_structure_enabled:
        return beam_model
    if beam_model is None:
        beam_model = EquivalentBeamModel([], [], [], [], [], [])

    next_nid = config.internal_structure_grid_id_offset
    next_eid = config.internal_structure_element_id_offset
    next_pid = config.internal_structure_property_id_offset
    next_rbe3 = config.internal_structure_rbe3_id_offset
    next_rbe2 = config.internal_structure_rbe2_id_offset
    element_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    used_rbe2_dependent_nids: set[int] = set()
    structural_surface_roles = ("wing", "control_surface", "horizontal_tail", "vertical_tail")
    all_shell_nodes_by_component = {
        component_name: nodes
        for role in (*structural_surface_roles, "fuselage")
        for component_name, nodes in _component_nodes(mesh, config, role)
    }
    surface_triangles_by_component = {
        component_name: _component_surface_triangles(mesh, component_name)
        for component_name in all_shell_nodes_by_component
    }
    component_by_name = {component.component_name: component for component in mesh.components}
    component_envelopes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for component_name, nodes in all_shell_nodes_by_component.items():
        points = np.asarray([node.xyz for node in nodes], dtype=float)
        if len(points) >= 4:
            hull = ConvexHull(points, qhull_options="QJ")
            component_envelopes[component_name] = (hull.equations, points.mean(axis=0))
    created_nodes: list[BeamNode] = []
    station_rows_by_component: dict[str, list[dict[float, BeamNode]]] = {}

    def project_inside_envelope(
        xyz: tuple[float, float, float],
        component_names: list[str],
    ) -> tuple[float, float, float]:
        point = np.asarray(xyz, dtype=float)

        def margin(candidate: np.ndarray, component_name: str) -> float:
            equations, _ = component_envelopes[component_name]
            signed = (equations[:, 0]*candidate[0] + equations[:, 1]*candidate[1]
                      + equations[:, 2]*candidate[2] + equations[:, 3])
            return -float(np.max(signed))

        available = [name for name in component_names if name in component_envelopes]
        if not available:
            return xyz
        best_owner = max(available, key=lambda name: margin(point, name))
        target_clearance = config.internal_structure_min_clearance
        if margin(point, best_owner) >= target_clearance - config.internal_structure_containment_tolerance:
            return xyz
        _, centroid = component_envelopes[best_owner]
        if margin(centroid, best_owner) < target_clearance - config.internal_structure_containment_tolerance:
            if target_clearance <= 0.0:
                return xyz
            raise ValueError(f"Component {best_owner!r} is too thin for the requested internal clearance.")
        low = 0.0
        high = 1.0
        for _ in range(50):
            ratio = 0.5 * (low + high)
            candidate = point + ratio * (centroid - point)
            if margin(candidate, best_owner) >= target_clearance:
                high = ratio
            else:
                low = ratio
        projected = point + high * (centroid - point)
        return tuple(float(value) for value in projected)

    def add_property(name: str, area: float, i1: float, i2: float) -> int:
        nonlocal next_pid
        beam_model.beam_properties.append(
            BeamProperty(next_pid, config.material_id, area, i1, i2, i1 + i2, name)
        )
        next_pid += 1
        return next_pid - 1

    supported_refgrid_ids: set[int] = set()

    def add_skin_support(
        node: BeamNode,
        shell_components: str | list[str],
        name: str,
        patch_node_count: int | None = None,
    ) -> None:
        nonlocal next_rbe3
        if node.nid in supported_refgrid_ids:
            return
        component_names = [shell_components] if isinstance(shell_components, str) else shell_components
        candidates = sorted(
            {
                shell_node.structural_nid: shell_node
                for component_name in component_names
                for shell_node in all_shell_nodes_by_component[component_name]
            }.values(),
            key=lambda shell_node: _distance_squared(shell_node.xyz, node.xyz),
        )
        count = patch_node_count or config.internal_structure_skin_connection_count
        independent_nids = sorted({item.structural_nid for item in candidates[:count]})
        if len(independent_nids) < 3:
            raise ValueError(f"Skin support for GRID {node.nid} found fewer than three shell GRID points.")
        connection = Rbe3Connection(
            next_rbe3,
            node.nid,
            independent_nids,
            name,
            node.nid,
            use_for_spline=False,
        )
        beam_model.rbe3_connections.append(connection)
        beam_model.modal_rbe3_connections.append(connection)
        supported_refgrid_ids.add(node.nid)
        next_rbe3 += 1

    def add_internal_support(
        node: BeamNode,
        independent_nodes: list[BeamNode],
        name: str,
    ) -> None:
        nonlocal next_rbe3
        if node.nid in supported_refgrid_ids:
            return
        independent_nids = sorted({item.nid for item in independent_nodes})
        if len(independent_nids) < 3:
            raise ValueError(
                f"Internal support for GRID {node.nid} found fewer than three independent GRID points."
            )
        connection = Rbe3Connection(
            next_rbe3,
            node.nid,
            independent_nids,
            name,
            node.nid,
            use_for_spline=False,
        )
        beam_model.rbe3_connections.append(connection)
        beam_model.modal_rbe3_connections.append(connection)
        supported_refgrid_ids.add(node.nid)
        next_rbe3 += 1

    def add_node(
        xyz: tuple[float, float, float],
        name: str,
        station: int,
        shell_components: str | list[str],
    ) -> BeamNode:
        nonlocal next_nid, next_rbe3
        component_names = [shell_components] if isinstance(shell_components, str) else shell_components
        xyz = project_inside_envelope(xyz, component_names)
        node = BeamNode(next_nid, xyz, name, station)
        next_nid += 1
        beam_model.beam_nodes.append(node)
        created_nodes.append(node)
        node_counts[name] = node_counts.get(name, 0) + 1
        beam_model.internal_node_owner_components[node.nid] = sorted(set(component_names))
        add_skin_support(node, component_names, name)
        return node

    def add_uncoupled_node(
        xyz: tuple[float, float, float],
        name: str,
        station: int,
        owner_components: str | list[str] | None = None,
        project_to_envelope: bool = True,
    ) -> BeamNode:
        nonlocal next_nid
        owners = [] if owner_components is None else (
            [owner_components] if isinstance(owner_components, str) else list(owner_components)
        )
        if project_to_envelope:
            xyz = project_inside_envelope(xyz, owners)
        node = BeamNode(next_nid, xyz, name, station)
        next_nid += 1
        beam_model.beam_nodes.append(node)
        beam_model.internal_node_owner_components[node.nid] = sorted(set(owners))
        created_nodes.append(node)
        node_counts[name] = node_counts.get(name, 0) + 1
        return node

    def record_wing_flange(column: list[BeamNode]) -> None:
        mid_z = 0.5 * (column[0].xyz[2] + column[-1].xyz[2])
        beam_model.wing_box_flange_nodes[column[0].nid] = ('lower', mid_z)
        beam_model.wing_box_flange_nodes[column[-1].nid] = ('upper', mid_z)

    def add_rbe2_connection(
        independent_node: BeamNode,
        dependent_nodes: list[PreparedNode],
        component_name: str,
    ) -> None:
        nonlocal next_rbe2
        dependent_nids = [node.structural_nid for node in dependent_nodes]
        duplicate_nids = sorted(set(dependent_nids) & used_rbe2_dependent_nids)
        if duplicate_nids:
            raise ValueError(f"Wing-box RBE2 dependent GRID reuse detected: {duplicate_nids}")
        used_rbe2_dependent_nids.update(dependent_nids)
        beam_model.modal_rbe2_connections.append(
            Rbe2Connection(
                next_rbe2,
                independent_node.nid,
                dependent_nids,
                config.wing_box_skin_connection_components,
                component_name,
            )
        )
        next_rbe2 += 1

    def add_element(pid: int, node_a: BeamNode, node_b: BeamNode, name: str) -> int | None:
        nonlocal next_eid
        if node_a.nid == node_b.nid:
            return None
        if _distance_squared(node_a.xyz, node_b.xyz) <= config.beam_attach_tolerance ** 2:
            raise ValueError(f"Zero-length internal beam detected between GRID {node_a.nid} and {node_b.nid}.")
        beam_model.beam_elements.append(
            BeamElement(next_eid, pid, node_a.nid, node_b.nid, _orientation(node_a.xyz, node_b.xyz), name)
        )
        beam_model.internal_element_owner_components[next_eid] = sorted(
            set(beam_model.internal_node_owner_components.get(node_a.nid, []))
            | set(beam_model.internal_node_owner_components.get(node_b.nid, []))
        )
        element_counts[name] = element_counts.get(name, 0) + 1
        next_eid += 1
        return next_eid - 1

    def add_shell_property(name: str, thickness: float) -> int:
        nonlocal next_pid
        beam_model.internal_shell_properties.append(
            InternalShellProperty(next_pid, config.material_id, thickness, name)
        )
        next_pid += 1
        return next_pid - 1

    def add_shell_element(pid: int, nodes: list[BeamNode], name: str) -> int:
        nonlocal next_eid
        if len(nodes) not in {3, 4} or len({node.nid for node in nodes}) != len(nodes):
            raise ValueError(f"Degenerate internal shell node list for {name}: {[node.nid for node in nodes]}")
        points = [node.xyz for node in nodes]
        area_measure = 0.0
        triangles = ((points[0], points[1], points[2]),) if len(points) == 3 else (
            (points[0], points[1], points[2]),
            (points[0], points[2], points[3]),
        )
        for left, middle, right in triangles:
            ab = tuple(middle[index] - left[index] for index in range(3))
            ac = tuple(right[index] - left[index] for index in range(3))
            cross = (
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            )
            area_measure += sum(value * value for value in cross) ** 0.5
        if area_measure <= config.min_area:
            raise ValueError(
                f"Zero-area internal shell detected for {name}: "
                f"{[(node.nid, node.xyz) for node in nodes]}"
            )
        beam_model.internal_shell_elements.append(
            InternalShellElement(next_eid, pid, [node.nid for node in nodes], name)
        )
        beam_model.internal_element_owner_components[next_eid] = sorted(
            {
                owner
                for node in nodes
                for owner in beam_model.internal_node_owner_components.get(node.nid, [])
            }
        )
        element_counts[name] = element_counts.get(name, 0) + 1
        next_eid += 1
        return next_eid - 1

    spar_pid = add_property(
        "internal_wing_spar",
        config.internal_wing_spar_area,
        config.internal_wing_spar_i1,
        config.internal_wing_spar_i2,
    )
    rib_pid = add_property(
        "internal_wing_rib",
        config.internal_wing_rib_area,
        config.internal_wing_rib_i1,
        config.internal_wing_rib_i2,
    )
    tail_spar_pid = add_property(
        "internal_tail_spar",
        config.internal_wing_spar_area,
        config.internal_wing_spar_i1 * config.tail_skeleton_stiffness_factor,
        config.internal_wing_spar_i2 * config.tail_skeleton_stiffness_factor,
    )
    tail_rib_pid = add_property(
        "internal_tail_rib",
        config.internal_wing_rib_area,
        config.internal_wing_rib_i1 * config.tail_skeleton_stiffness_factor,
        config.internal_wing_rib_i2 * config.tail_skeleton_stiffness_factor,
    )
    frame_pid = add_property(
        "internal_fuselage_frame",
        config.internal_fuselage_frame_area,
        config.internal_fuselage_frame_i1,
        config.internal_fuselage_frame_i2,
    )
    longeron_pid = add_property(
        "internal_fuselage_longeron",
        config.internal_fuselage_longeron_area,
        config.internal_fuselage_longeron_i1,
        config.internal_fuselage_longeron_i2,
    )
    secondary_frame_pid = add_property(
        "internal_fuselage_secondary_frame",
        config.internal_fuselage_frame_area * config.fuselage_secondary_member_area_ratio,
        config.internal_fuselage_frame_i1 * config.fuselage_secondary_member_inertia_ratio,
        config.internal_fuselage_frame_i2 * config.fuselage_secondary_member_inertia_ratio,
    )
    secondary_longeron_pid = add_property(
        "internal_fuselage_secondary_longeron",
        config.internal_fuselage_longeron_area * config.fuselage_secondary_member_area_ratio,
        config.internal_fuselage_longeron_i1 * config.fuselage_secondary_member_inertia_ratio,
        config.internal_fuselage_longeron_i2 * config.fuselage_secondary_member_inertia_ratio,
    )
    wing_box_spar_web_pid = None
    wing_box_rib_pid = None
    wing_box_spar_cap_pid = None
    wing_box_middeck_pid = None
    wing_root_carrythrough_web_pid = None
    wing_root_carrythrough_cap_pid = None
    control_box_spar_web_pid = None
    control_box_rib_pid = None
    control_box_spar_cap_pid = None
    control_box_web_stringer_pid = None
    tail_box_spar_web_pid = None
    tail_box_rib_pid = None
    tail_box_spar_cap_pid = None
    tail_box_web_stringer_pid = None
    tail_root_carrythrough_web_pid = None
    tail_root_carrythrough_cap_pid = None
    fuselage_bulkhead_pid = None
    if config.wing_box_enabled:
        wing_box_spar_web_pid = add_shell_property(
            "internal_wing_spar_web", config.wing_box_spar_web_thickness
        )
        wing_box_rib_pid = add_shell_property(
            "internal_wing_rib_panel", config.wing_box_rib_thickness
        )
        wing_box_spar_cap_pid = add_property(
            "internal_wing_spar_cap",
            config.internal_wing_spar_area * config.wing_spar_cap_stiffness_factor,
            config.internal_wing_spar_i1 * config.wing_spar_cap_stiffness_factor,
            config.internal_wing_spar_i2 * config.wing_spar_cap_stiffness_factor,
        )
        if config.wing_box_middeck_enabled:
            wing_box_middeck_pid = add_shell_property(
                "internal_wing_middeck", config.wing_box_middeck_thickness
            )
        if config.wing_root_carrythrough_enabled:
            wing_root_carrythrough_web_pid = add_shell_property(
                "internal_wing_root_carrythrough_web",
                config.wing_root_carrythrough_web_thickness,
            )
            wing_root_carrythrough_cap_pid = add_property(
                "internal_wing_root_carrythrough_cap",
                config.wing_root_carrythrough_cap_area * config.wing_spar_cap_stiffness_factor,
                config.internal_wing_spar_i1 * config.wing_spar_cap_stiffness_factor,
                config.internal_wing_spar_i2 * config.wing_spar_cap_stiffness_factor,
            )
    control_box_layout = config.internal_box_layouts.get("control_surface")
    if control_box_layout and control_box_layout["enabled"]:
        control_box_spar_web_pid = add_shell_property(
            "internal_control_surface_spar_web", float(control_box_layout["web_thickness"])
        )
        control_box_rib_pid = add_shell_property(
            "internal_control_surface_rib_panel", float(control_box_layout["rib_thickness"])
        )
        control_box_spar_cap_pid = add_property(
            "internal_control_surface_spar_cap",
            config.internal_wing_spar_area * config.wing_spar_cap_stiffness_factor,
            config.internal_wing_spar_i1 * config.wing_spar_cap_stiffness_factor,
            config.internal_wing_spar_i2 * config.wing_spar_cap_stiffness_factor,
        )
        if control_box_layout.get("web_midheight_stringer_enabled", False):
            stringer_scale = float(control_box_layout.get("web_midheight_stringer_scale", 0.10))
            control_box_web_stringer_pid = add_property(
                "internal_control_surface_web_stringer",
                config.internal_wing_spar_area
                * config.wing_spar_cap_stiffness_factor
                * stringer_scale,
                config.internal_wing_spar_i1
                * config.wing_spar_cap_stiffness_factor
                * stringer_scale,
                config.internal_wing_spar_i2
                * config.wing_spar_cap_stiffness_factor
                * stringer_scale,
            )
    tail_box_layout = config.internal_box_layouts.get("horizontal_tail")
    if tail_box_layout and tail_box_layout["enabled"]:
        tail_box_spar_web_pid = add_shell_property(
            "internal_horizontal_tail_spar_web", float(tail_box_layout["web_thickness"])
        )
        tail_box_rib_pid = add_shell_property(
            "internal_horizontal_tail_rib_panel", float(tail_box_layout["rib_thickness"])
        )
        tail_box_spar_cap_pid = add_property(
            "internal_horizontal_tail_spar_cap",
            config.internal_wing_spar_area * config.tail_skeleton_stiffness_factor,
            config.internal_wing_spar_i1 * config.tail_skeleton_stiffness_factor,
            config.internal_wing_spar_i2 * config.tail_skeleton_stiffness_factor,
        )
        if tail_box_layout["web_midheight_stringer_enabled"]:
            stringer_scale = float(tail_box_layout["web_midheight_stringer_scale"])
            tail_box_web_stringer_pid = add_property(
                "internal_horizontal_tail_web_stringer",
                config.internal_wing_spar_area
                * config.tail_skeleton_stiffness_factor
                * stringer_scale,
                config.internal_wing_spar_i1
                * config.tail_skeleton_stiffness_factor
                * stringer_scale,
                config.internal_wing_spar_i2
                * config.tail_skeleton_stiffness_factor
                * stringer_scale,
            )
        if config.tail_root_carrythrough_enabled:
            tail_root_carrythrough_web_pid = add_shell_property(
                "internal_horizontal_tail_root_carrythrough_web",
                config.tail_root_carrythrough_web_thickness,
            )
            tail_root_carrythrough_cap_pid = add_property(
                "internal_horizontal_tail_root_carrythrough_cap",
                config.internal_wing_spar_area
                * config.tail_skeleton_stiffness_factor
                * config.tail_root_carrythrough_cap_scale,
                config.internal_wing_spar_i1
                * config.tail_skeleton_stiffness_factor
                * config.tail_root_carrythrough_cap_scale,
                config.internal_wing_spar_i2
                * config.tail_skeleton_stiffness_factor
                * config.tail_root_carrythrough_cap_scale,
            )
    if config.fuselage_structure_refinement_enabled:
        fuselage_bulkhead_pid = add_shell_property(
            "internal_fuselage_bulkhead", config.fuselage_bulkhead_thickness
        )

    station_rows_by_component: dict[str, list[dict[float, BeamNode]]] = {}
    spar_fractions_by_component: dict[str, list[float]] = {}
    chain_component_names = {
        component_name
        for chain in config.wing_skeleton_chains
        for component_name in chain
    }
    wing_box_chains = {tuple(chain) for chain in config.wing_box_components}
    wing_box_rows_by_chain: dict[str, list[dict[float, list[BeamNode]]]] = {}
    tail_root_rows_by_component: dict[str, dict[float, list[BeamNode]]] = {}

    for chain_index, (fixed_component, morph_component) in enumerate(config.wing_skeleton_chains):
        fixed_nodes = all_shell_nodes_by_component.get(fixed_component)
        morph_nodes = all_shell_nodes_by_component.get(morph_component)
        if not fixed_nodes or not morph_nodes:
            raise ValueError(
                f"wing_skeleton_chains[{chain_index}] references missing components: "
                f"{fixed_component!r}, {morph_component!r}."
            )

        use_surface_stations = (
            config.wing_box_chordwise_definition == "surface_edge_offset"
            and bool(config.wing_box_primary_station_fractions.get("fixed"))
        )
        if use_surface_stations:
            fixed_fractions = sorted(set(
                config.wing_box_primary_station_fractions["fixed"]
                + config.wing_box_secondary_station_fractions["fixed"]
            ))
            morph_fractions = sorted(set(
                [config.wing_box_tip_inset_fraction]
                + config.wing_box_primary_station_fractions["morph"]
                + config.wing_box_secondary_station_fractions["morph"]
            ))
            fixed_fractions = _add_projected_boundary_corner_stations(
                fixed_nodes,
                surface_triangles_by_component[fixed_component],
                fixed_fractions,
                config,
                config.surface_box_preserve_boundary_corners,
            )
            morph_fractions = _add_projected_boundary_corner_stations(
                morph_nodes,
                surface_triangles_by_component[morph_component],
                morph_fractions,
                config,
                config.surface_box_preserve_boundary_corners,
            )
            fixed_geometries = [
                _wing_station_geometry(
                    fixed_nodes, value, config,
                    surface_triangles_by_component[fixed_component],
                )
                for value in fixed_fractions
            ]
            morph_geometries = [
                _wing_station_geometry(
                    morph_nodes, value, config,
                    surface_triangles_by_component[morph_component],
                )
                for value in morph_fractions
            ]
            interface_front = max(fixed_geometries[-1][0], morph_geometries[0][0])
            interface_rear = min(fixed_geometries[-1][1], morph_geometries[0][1])
            if interface_rear <= interface_front:
                interface_front = 0.5 * (fixed_geometries[-1][0] + morph_geometries[0][0])
                interface_rear = 0.5 * (fixed_geometries[-1][1] + morph_geometries[0][1])
            interface_geometry = (
                interface_front,
                interface_rear,
                0.5 * (fixed_geometries[-1][2] + morph_geometries[0][2]),
                0.5 * (fixed_geometries[-1][3] + morph_geometries[0][3]),
            )
            geometries = [*fixed_geometries[:-1], interface_geometry, *morph_geometries[1:]]
            station_names = [
                *[f"fixed_{value:.2f}" for value in fixed_fractions[:-1]],
                "interface",
                *[f"morph_{value:.2f}" for value in morph_fractions[1:]],
            ]
            shell_components_by_station = [
                *([[fixed_component]] * (len(fixed_geometries) - 1)),
                [fixed_component, morph_component],
                *([[morph_component]] * (len(morph_geometries) - 1)),
            ]
        else:
            fixed_fractions = config.wing_chain_station_fractions["fixed"]
            morph_fractions = config.wing_chain_station_fractions["morph"]
            fixed_geometries = [
                _wing_station_geometry(
                    fixed_nodes, value, config,
                    surface_triangles_by_component[fixed_component],
                )
                for value in fixed_fractions
            ]
            morph_root_geometry = _wing_station_geometry(
                morph_nodes, 0.0, config,
                surface_triangles_by_component[morph_component],
            )
            interface_geometry = tuple(
                0.5 * (left + right)
                for left, right in zip(fixed_geometries[-1], morph_root_geometry)
            )
            geometries = [
                fixed_geometries[0], fixed_geometries[1], interface_geometry,
                *(
                    _wing_station_geometry(
                        morph_nodes, value, config,
                        surface_triangles_by_component[morph_component],
                    )
                    for value in morph_fractions
                ),
            ]
            station_names = ["fixed_root", "fixed_mid", "interface", "morph_mid", "morph_tip"]
            shell_components_by_station = [
                [fixed_component], [fixed_component], [fixed_component, morph_component],
                [morph_component], [morph_component],
            ]
        chain_name = f"{fixed_component}_{morph_component}"
        if config.wing_box_enabled and (fixed_component, morph_component) in wing_box_chains:
            assert wing_box_spar_web_pid is not None
            assert wing_box_rib_pid is not None
            assert wing_box_spar_cap_pid is not None
            geometries = list(geometries)
            if not use_surface_stations:
                geometries[-1] = _wing_station_geometry(
                    morph_nodes, 1.0 - config.wing_box_tip_inset_fraction, config,
                    surface_triangles_by_component[morph_component],
                )
            box_node_name = f"internal_wing_chain_{chain_name}"
            height_divisions = config.wing_box_rib_height_divisions
            chord_divisions = config.wing_box_rib_chord_divisions
            box_rows: list[dict[float, list[BeamNode]]] = []
            for station_index, (station_name, geometry, shell_components) in enumerate(
                zip(station_names, geometries, shell_components_by_station)
            ):
                x_min, x_max, lateral, _ = geometry
                chord = x_max - x_min
                station_shell_nodes = [
                    node
                    for component_name in shell_components
                    for node in all_shell_nodes_by_component[component_name]
                ]
                station_surface_triangles = [
                    triangle
                    for component_name in shell_components
                    for triangle in surface_triangles_by_component[component_name]
                ]
                row: dict[float, list[BeamNode]] = {}
                if config.wing_box_chordwise_definition == "surface_edge_offset":
                    front_fraction = config.wing_box_front_edge_inset_ratio
                    rear_fraction = 1.0 - config.wing_box_rear_edge_inset_ratio
                    middle_fraction = front_fraction + config.wing_box_middle_spar_fraction * (
                        rear_fraction - front_fraction
                    )
                    station_spar_fractions = [front_fraction, middle_fraction, rear_fraction]
                else:
                    station_spar_fractions = list(config.wing_box_spar_chord_fractions)
                actual_spar_fractions: dict[float, float] = {}
                for chord_fraction in station_spar_fractions:
                    actual_fraction = chord_fraction
                    while True:
                        longitudinal = x_min + actual_fraction * chord
                        lower_patch = _wing_box_surface_patch(
                            station_shell_nodes,
                            longitudinal,
                            lateral,
                            chord,
                            "lower",
                            used_rbe2_dependent_nids,
                            config,
                        )
                        upper_patch = _wing_box_surface_patch(
                            station_shell_nodes,
                            longitudinal,
                            lateral,
                            chord,
                            "upper",
                            used_rbe2_dependent_nids | {node.structural_nid for node in lower_patch},
                            config,
                        )
                        vertical_index = _aircraft_axis_indices(config)[2]
                        exact_bounds = _surface_vertical_bounds(
                            station_surface_triangles,
                            longitudinal,
                            lateral,
                            config,
                        )
                        if exact_bounds is None:
                            raw_lower = sum(node.xyz[vertical_index] for node in lower_patch) / len(lower_patch)
                            raw_upper = sum(node.xyz[vertical_index] for node in upper_patch) / len(upper_patch)
                        else:
                            raw_lower, raw_upper = exact_bounds
                        is_surface_rear_spar = (
                            config.wing_box_chordwise_definition == "surface_edge_offset"
                            and chord_fraction == max(station_spar_fractions)
                        )
                        if (
                            not is_surface_rear_spar
                            or raw_upper - raw_lower >= config.wing_box_min_internal_height
                            or actual_fraction <= station_spar_fractions[-2] + 0.02
                        ):
                            break
                        actual_fraction -= 0.01
                    actual_spar_fractions[chord_fraction] = actual_fraction
                    vertical_index = _aircraft_axis_indices(config)[2]
                    lower_vertical = raw_lower
                    upper_vertical = raw_upper
                    if upper_vertical <= lower_vertical:
                        raise ValueError(
                            f"Wing-box upper surface is not above lower surface for {chain_name} station {station_index}."
                        )
                    skin_thickness = max(component_by_name[name].thickness for name in shell_components)
                    lower_vertical, upper_vertical, _ = _inset_surface_bounds(
                        lower_vertical,
                        upper_vertical,
                        skin_thickness,
                        config.wing_box_spar_web_thickness,
                        config,
                    )
                    height_nodes = [
                        add_uncoupled_node(
                            _axis_xyz(
                                longitudinal,
                                lateral,
                                lower_vertical
                                + height_index / height_divisions * (upper_vertical - lower_vertical),
                                config,
                            ),
                            box_node_name,
                            station_index,
                            shell_components,
                        )
                        for height_index in range(height_divisions + 1)
                    ]
                    add_skin_support(
                        height_nodes[0], shell_components, box_node_name,
                        config.wing_box_skin_support_patch_node_count,
                    )
                    add_skin_support(
                        height_nodes[-1], shell_components, box_node_name,
                        config.wing_box_skin_support_patch_node_count,
                    )
                    record_wing_flange(height_nodes)
                    row[chord_fraction] = height_nodes
                box_rows.append(row)
                front_fraction = min(station_spar_fractions)
                rear_fraction = max(station_spar_fractions)
                front = row[front_fraction]
                rear = row[rear_fraction]
                average_height_step = max(
                    0.5 * (
                        abs(front[-1].xyz[_aircraft_axis_indices(config)[2]] - front[0].xyz[_aircraft_axis_indices(config)[2]])
                        + abs(rear[-1].xyz[_aircraft_axis_indices(config)[2]] - rear[0].xyz[_aircraft_axis_indices(config)[2]])
                    ) / height_divisions,
                    1.0e-6,
                )
                rib_width = _distance_squared(front[0].xyz, rear[0].xyz) ** 0.5
                chord_divisions = config.wing_box_rib_chord_divisions
                if config.wing_box_chordwise_definition == "surface_edge_offset":
                    chord_divisions = max(
                        chord_divisions,
                        int(ceil(rib_width / average_height_step)),
                    )
                # Each spar/rib intersection uses one shared thickness column.
                spar_keys = sorted(row)
                chord_divisions = max(chord_divisions, len(spar_keys) - 1)
                spar_breaks = [0]
                for index, fraction in enumerate(spar_keys[1:-1], 1):
                    target = round(chord_divisions * (fraction-front_fraction) / (rear_fraction-front_fraction))
                    remaining = len(spar_keys) - index - 1
                    spar_breaks.append(max(spar_breaks[-1]+1, min(target, chord_divisions-remaining)))
                spar_breaks.append(chord_divisions)
                spar_columns = {cut: row[fraction] for cut, fraction in zip(spar_breaks, spar_keys)}
                rib_grid: list[list[BeamNode]] = []
                for chord_index in range(chord_divisions + 1):
                    if chord_index in spar_columns:
                        rib_grid.append(spar_columns[chord_index])
                        continue
                    bay = next(index for index in range(len(spar_breaks)-1)
                               if spar_breaks[index] < chord_index < spar_breaks[index+1])
                    chord_ratio = (chord_index-spar_breaks[bay]) / (spar_breaks[bay+1]-spar_breaks[bay])
                    rib_front, rib_rear = row[spar_keys[bay]], row[spar_keys[bay+1]]
                    column: list[BeamNode] = []
                    for height_index in range(height_divisions + 1):
                        front_xyz = rib_front[height_index].xyz
                        rear_xyz = rib_rear[height_index].xyz
                        boundary_node_factory = (
                            add_node if height_index in {0, height_divisions} else add_uncoupled_node
                        )
                        column.append(
                            boundary_node_factory(
                                tuple(
                                    front_xyz[axis] + chord_ratio * (rear_xyz[axis] - front_xyz[axis])
                                    for axis in range(3)
                                ),
                                "internal_wing_rib_panel_grid",
                                station_index,
                                shell_components,
                            )
                        )
                    record_wing_flange(column)
                    rib_grid.append(column)
                for chord_index in range(chord_divisions):
                    for height_index in range(height_divisions):
                        a = rib_grid[chord_index][height_index]
                        b = rib_grid[chord_index + 1][height_index]
                        c = rib_grid[chord_index + 1][height_index + 1]
                        d = rib_grid[chord_index][height_index + 1]
                        triangles = _best_quad_triangles(a, b, c, d)
                        for triangle in triangles:
                            add_shell_element(
                                wing_box_rib_pid,
                                list(triangle),
                                "internal_wing_rib_panel",
                            )
                for chord_index in range(chord_divisions):
                    add_element(
                        rib_pid,
                        rib_grid[chord_index][0],
                        rib_grid[chord_index + 1][0],
                        "internal_wing_rib_cap",
                    )
                    add_element(
                        rib_pid,
                        rib_grid[chord_index][-1],
                        rib_grid[chord_index + 1][-1],
                        "internal_wing_rib_cap",
                    )
                middle_index = height_divisions // 2
                beam_model.internal_structure_station_rows.append(
                    {
                        "chain": chain_name,
                        "station_index": station_index,
                        "station_name": station_name,
                        "fixed_component": fixed_component,
                        "morph_component": morph_component,
                        "x_le": x_min,
                        "x_te": x_max,
                        "lateral": lateral,
                        "vertical": 0.5 * (lower_vertical + upper_vertical),
                        "front_grid": front[middle_index].nid,
                        "rear_grid": rear[middle_index].nid,
                        "front_lower_grid": front[0].nid,
                        "front_upper_grid": front[-1].nid,
                        "rear_lower_grid": rear[0].nid,
                        "rear_upper_grid": rear[-1].nid,
                        "front_spar_fraction": actual_spar_fractions[front_fraction],
                        "rear_spar_fraction": actual_spar_fractions[rear_fraction],
                        "interval_count": len(
                            _projected_section_intervals(
                                station_surface_triangles,
                                lateral,
                                config,
                            )
                        ),
                        "geometry_method": config.surface_box_geometry_method,
                        "boundary_fit_error": 0.0,
                        "structure_kind": "wing_box",
                    }
                )

            active_spar_fractions = sorted(box_rows[0])
            for spar_fraction in active_spar_fractions:
                for interval_index, (row_a, row_b) in enumerate(zip(box_rows, box_rows[1:])):
                    spar_a = row_a[spar_fraction]
                    spar_b = row_b[spar_fraction]
                    average_height_step = max(
                        0.5 * (
                            _distance_squared(spar_a[0].xyz, spar_a[-1].xyz) ** 0.5
                            + _distance_squared(spar_b[0].xyz, spar_b[-1].xyz) ** 0.5
                        ) / height_divisions,
                        1.0e-6,
                    )
                    span_length = _distance_squared(spar_a[0].xyz, spar_b[0].xyz) ** 0.5
                    span_divisions = config.wing_box_web_span_divisions
                    if config.wing_box_chordwise_definition == "surface_edge_offset":
                        span_divisions = max(
                            span_divisions,
                            int(ceil(span_length / average_height_step)),
                        )
                    span_rows = [spar_a]
                    for span_index in range(1, span_divisions):
                        span_ratio = span_index / span_divisions
                        intermediate_row: list[BeamNode] = []
                        owner_components = sorted(
                            set(
                                shell_components_by_station[interval_index]
                                + shell_components_by_station[interval_index + 1]
                            )
                        )
                        target_lateral = (
                            spar_a[0].xyz[_aircraft_axis_indices(config)[1]]
                            + span_ratio
                            * (
                                spar_b[0].xyz[_aircraft_axis_indices(config)[1]]
                                - spar_a[0].xyz[_aircraft_axis_indices(config)[1]]
                            )
                        )
                        interpolated_longitudinal = (
                            spar_a[0].xyz[_aircraft_axis_indices(config)[0]]
                            + span_ratio
                            * (
                                spar_b[0].xyz[_aircraft_axis_indices(config)[0]]
                                - spar_a[0].xyz[_aircraft_axis_indices(config)[0]]
                            )
                        )
                        local_triangles = [
                            triangle
                            for owner in owner_components
                            for triangle in surface_triangles_by_component[owner]
                        ]
                        intervals = _projected_section_intervals(
                            local_triangles,
                            target_lateral,
                            config,
                        )
                        if intervals:
                            local_min, local_max = _select_surface_interval(
                                intervals,
                                interpolated_longitudinal,
                            )
                            longitudinal = local_min + spar_fraction * (local_max - local_min)
                        else:
                            longitudinal = interpolated_longitudinal
                        exact_bounds = _surface_vertical_bounds(
                            local_triangles,
                            longitudinal,
                            target_lateral,
                            config,
                        )
                        if exact_bounds is not None:
                            lower_vertical, upper_vertical, _ = _inset_surface_bounds(
                                exact_bounds[0],
                                exact_bounds[1],
                                max(component_by_name[name].thickness for name in owner_components),
                                config.wing_box_spar_web_thickness,
                                config,
                            )
                        else:
                            lower_vertical = (
                                spar_a[0].xyz[_aircraft_axis_indices(config)[2]]
                                + span_ratio
                                * (
                                    spar_b[0].xyz[_aircraft_axis_indices(config)[2]]
                                    - spar_a[0].xyz[_aircraft_axis_indices(config)[2]]
                                )
                            )
                            upper_vertical = (
                                spar_a[-1].xyz[_aircraft_axis_indices(config)[2]]
                                + span_ratio
                                * (
                                    spar_b[-1].xyz[_aircraft_axis_indices(config)[2]]
                                    - spar_a[-1].xyz[_aircraft_axis_indices(config)[2]]
                                )
                            )
                        for height_index in range(height_divisions + 1):
                            node_factory = (
                                add_node if height_index in {0, height_divisions} else add_uncoupled_node
                            )
                            intermediate_row.append(
                                node_factory(
                                    _axis_xyz(
                                        longitudinal,
                                        target_lateral,
                                        lower_vertical
                                        + height_index / height_divisions
                                        * (upper_vertical - lower_vertical),
                                        config,
                                    ),
                                    "internal_wing_spar_web_grid",
                                    0,
                                    owner_components,
                                )
                            )
                        record_wing_flange(intermediate_row)
                        span_rows.append(intermediate_row)
                    span_rows.append(spar_b)
                    for left_row, right_row in zip(span_rows, span_rows[1:]):
                        for height_index in range(height_divisions):
                            a = left_row[height_index]
                            b = right_row[height_index]
                            c = right_row[height_index + 1]
                            d = left_row[height_index + 1]
                            add_shell_element(
                                wing_box_spar_web_pid,
                                [a, b, c],
                                "internal_wing_spar_web",
                            )
                            add_shell_element(
                                wing_box_spar_web_pid,
                                [a, c, d],
                                "internal_wing_spar_web",
                            )
                        add_element(wing_box_spar_cap_pid, left_row[0], right_row[0], "internal_wing_spar_cap")
                        add_element(wing_box_spar_cap_pid, left_row[-1], right_row[-1], "internal_wing_spar_cap")
            if wing_box_middeck_pid is not None:
                middle_index = height_divisions // 2
                spar_fractions = active_spar_fractions
                for row_a, row_b in zip(box_rows, box_rows[1:]):
                    for front_fraction, rear_fraction in zip(spar_fractions, spar_fractions[1:]):
                        a = row_a[front_fraction][middle_index]
                        b = row_b[front_fraction][middle_index]
                        c = row_b[rear_fraction][middle_index]
                        d = row_a[rear_fraction][middle_index]
                        add_shell_element(wing_box_middeck_pid, [a, b, c], "internal_wing_middeck")
                        add_shell_element(wing_box_middeck_pid, [a, c, d], "internal_wing_middeck")
            middle_rows = [
                {fraction: nodes[height_divisions // 2] for fraction, nodes in row.items()}
                for row in box_rows
            ]
            wing_box_rows_by_chain[chain_name] = box_rows
            station_rows_by_component[fixed_component] = middle_rows[:3]
            station_rows_by_component[morph_component] = middle_rows[2:]
            spar_fractions_by_component[fixed_component] = active_spar_fractions
            spar_fractions_by_component[morph_component] = active_spar_fractions
            continue

        chain_rows: list[dict[float, BeamNode]] = []
        for station_index, (station_name, geometry, shell_components) in enumerate(
            zip(station_names, geometries, shell_components_by_station)
        ):
            x_min, x_max, lateral, vertical = geometry
            row = {
                chord_fraction: add_node(
                    _axis_xyz(
                        x_min + chord_fraction * (x_max - x_min),
                        lateral,
                        vertical,
                        config,
                    ),
                    f"internal_wing_chain_{chain_name}",
                    station_index,
                    shell_components,
                )
                for chord_fraction in config.wing_spar_chord_fractions
            }
            chain_rows.append(row)
            front_fraction, rear_fraction = config.wing_spar_chord_fractions
            add_element(rib_pid, row[front_fraction], row[rear_fraction], "internal_wing_rib")
            beam_model.internal_structure_station_rows.append(
                {
                    "chain": chain_name,
                    "station_index": station_index,
                    "station_name": station_name,
                    "fixed_component": fixed_component,
                    "morph_component": morph_component,
                    "x_le": x_min,
                    "x_te": x_max,
                    "lateral": lateral,
                    "vertical": vertical,
                    "front_grid": row[front_fraction].nid,
                    "rear_grid": row[rear_fraction].nid,
                }
            )

        for spar_fraction in config.wing_spar_chord_fractions:
            for node_a, node_b in zip(
                [row[spar_fraction] for row in chain_rows],
                [row[spar_fraction] for row in chain_rows][1:],
            ):
                add_element(spar_pid, node_a, node_b, "internal_wing_spar")

        station_rows_by_component[fixed_component] = chain_rows[:3]
        station_rows_by_component[morph_component] = chain_rows[2:]
        spar_fractions_by_component[fixed_component] = list(config.wing_spar_chord_fractions)
        spar_fractions_by_component[morph_component] = list(config.wing_spar_chord_fractions)

    if config.wing_root_carrythrough_enabled and len(wing_box_rows_by_chain) == 2:
        assert wing_root_carrythrough_web_pid is not None
        assert wing_root_carrythrough_cap_pid is not None
        longitudinal_index, lateral_index, _ = _aircraft_axis_indices(config)
        ordered_chains = sorted(
            wing_box_rows_by_chain.items(),
            key=lambda item: next(iter(item[1][0].values()))[0].xyz[lateral_index],
        )
        left_rows = ordered_chains[0][1]
        right_rows = ordered_chains[1][1]
        left_root = left_rows[0]
        right_root = right_rows[0]
        spar_fractions = sorted(left_root)
        carry_panel_fractions = sorted(
            set(spar_fractions)
            | {
                0.5 * (front_fraction + rear_fraction)
                for front_fraction, rear_fraction in zip(spar_fractions, spar_fractions[1:])
            }
        )
        height_indices = (0, config.wing_box_rib_height_divisions)
        transverse_divisions = max(2, config.wing_box_web_span_divisions + 2)
        carry_rows: list[dict[tuple[float, int], BeamNode]] = []
        fuselage_components = [
            name
            for name in all_shell_nodes_by_component
            if config.beam_component_role_map.get(name, "").lower() == "fuselage"
        ]
        for transverse_index in range(transverse_divisions + 1):
            ratio = transverse_index / transverse_divisions
            carry_row: dict[tuple[float, int], BeamNode] = {}
            for spar_fraction in carry_panel_fractions:
                for height_index in height_indices:
                    if spar_fraction in left_root:
                        left_node = left_root[spar_fraction][height_index]
                        right_node = right_root[spar_fraction][height_index]
                    else:
                        lower_fraction = max(value for value in spar_fractions if value < spar_fraction)
                        upper_fraction = min(value for value in spar_fractions if value > spar_fraction)
                        chord_ratio = (spar_fraction - lower_fraction) / (upper_fraction - lower_fraction)
                        left_lower = left_root[lower_fraction][height_index]
                        left_upper = left_root[upper_fraction][height_index]
                        right_lower = right_root[lower_fraction][height_index]
                        right_upper = right_root[upper_fraction][height_index]
                        left_node = BeamNode(
                            -1,
                            tuple(
                                left_lower.xyz[axis]
                                + chord_ratio * (left_upper.xyz[axis] - left_lower.xyz[axis])
                                for axis in range(3)
                            ),
                            "carrythrough_interpolation",
                            0,
                        )
                        right_node = BeamNode(
                            -1,
                            tuple(
                                right_lower.xyz[axis]
                                + chord_ratio * (right_upper.xyz[axis] - right_lower.xyz[axis])
                                for axis in range(3)
                            ),
                            "carrythrough_interpolation",
                            0,
                        )
                    if transverse_index == 0 and spar_fraction in left_root:
                        node = left_node
                    elif transverse_index == transverse_divisions and spar_fraction in right_root:
                        node = right_node
                    else:
                        xyz = tuple(
                            left_node.xyz[axis] + ratio * (right_node.xyz[axis] - left_node.xyz[axis])
                            for axis in range(3)
                        )
                        node = (
                            add_node(
                                xyz,
                                "internal_wing_root_carrythrough",
                                transverse_index,
                                fuselage_components,
                            )
                            if fuselage_components
                            else add_uncoupled_node(
                                xyz,
                                "internal_wing_root_carrythrough",
                                transverse_index,
                                fuselage_components,
                            )
                        )
                    carry_row[(spar_fraction, height_index)] = node
            carry_rows.append(carry_row)

        lower_index, upper_index = height_indices
        for row_a, row_b in zip(carry_rows, carry_rows[1:]):
            for spar_fraction in spar_fractions:
                for height_index in height_indices:
                    add_element(
                        wing_root_carrythrough_cap_pid,
                        row_a[(spar_fraction, height_index)],
                        row_b[(spar_fraction, height_index)],
                        "internal_wing_root_carrythrough_cap",
                    )
            panel_edges = [
                ((spar_fraction, lower_index), (spar_fraction, upper_index))
                for spar_fraction in spar_fractions
            ]
            panel_edges.extend(
                edge
                for front_fraction, rear_fraction in zip(
                    carry_panel_fractions, carry_panel_fractions[1:]
                )
                for edge in (
                    ((front_fraction, lower_index), (rear_fraction, lower_index)),
                    ((front_fraction, upper_index), (rear_fraction, upper_index)),
                )
            )
            for edge_a, edge_b in panel_edges:
                a = row_a[edge_a]
                b = row_b[edge_a]
                c = row_b[edge_b]
                d = row_a[edge_b]
                add_shell_element(
                    wing_root_carrythrough_web_pid,
                    [a, b, c],
                    "internal_wing_root_carrythrough_web",
                )
                add_shell_element(
                    wing_root_carrythrough_web_pid,
                    [a, c, d],
                    "internal_wing_root_carrythrough_web",
                )

    control_box_components: set[str] = set()
    if control_box_layout and control_box_layout["enabled"]:
        assert control_box_spar_web_pid is not None
        assert control_box_rib_pid is not None
        assert control_box_spar_cap_pid is not None
        control_spars = list(control_box_layout["spar_chord_fractions"])
        configured_control_stations = list(control_box_layout["rib_span_fractions"])
        control_chord_divisions = int(control_box_layout["rib_chord_divisions"])
        control_height_divisions = int(control_box_layout["rib_height_divisions"])
        control_span_divisions = int(control_box_layout["web_span_divisions"])
        for component_name, control_nodes in _component_nodes(mesh, config, "control_surface"):
            control_box_components.add(component_name)
            lateral_index = _aircraft_axis_indices(config)[1]
            lateral_values = [node.xyz[lateral_index] for node in control_nodes]
            centered_control = min(lateral_values) < 0.0 < max(lateral_values)
            component_stations = list(configured_control_stations)
            if centered_control:
                center_fraction = -min(lateral_values) / (max(lateral_values) - min(lateral_values))
                if not any(abs(value - center_fraction) <= 1.0e-8 for value in component_stations):
                    component_stations.append(center_fraction)
            control_stations = _add_projected_boundary_corner_stations(
                control_nodes,
                surface_triangles_by_component[component_name],
                sorted(set(component_stations)),
                config,
                bool(control_box_layout["preserve_boundary_corners"]) and not centered_control,
            )
            control_triangles = surface_triangles_by_component[component_name]
            minimum_height = max(
                2.0 * config.internal_structure_min_clearance,
                component_by_name[component_name].thickness + float(control_box_layout["web_thickness"]),
            ) / 0.9 * (1.0 + 1.0e-8)
            section_cache = {}
            def control_section(fraction):
                if fraction not in section_cache:
                    section_cache[fraction] = _control_box_section(
                        control_nodes, control_triangles, fraction, control_spars,
                        minimum_height, config, signed_span=centered_control,
                    )
                return section_cache[fraction]
            adjusted_stations = set()
            for fraction in control_stations:
                section = control_section(fraction)
                if section is None:
                    direction = 1.0 if fraction < 0.5 else -1.0
                    for step in range(1, 51):
                        candidate = round(fraction + direction * step / 100.0, 12)
                        if not 0.0 < candidate < 1.0 or direction * (candidate - 0.5) > 0.0:
                            break
                        section = control_section(candidate)
                        if section is not None:
                            fraction = candidate
                            break
                    if section is None:
                        raise ValueError(f'Control surface {component_name} has no ray-valid internal box section.')
                adjusted_stations.add(fraction)
            control_stations = sorted(adjusted_stations)
            parent_component = config.beam_component_parent_map.get(component_name)
            parent_nodes = all_shell_nodes_by_component.get(parent_component, [])
            control_geometries = [
                control_section(span_fraction)[0]
                for span_fraction in control_stations
            ]
            if centered_control:
                root_station_index = min(
                    range(len(control_geometries)),
                    key=lambda index: abs(control_geometries[index][2]),
                )
            elif parent_nodes:
                root_station_index = min(
                    range(len(control_geometries)),
                    key=lambda index: min(
                        _distance_squared(
                            _axis_xyz(
                                0.5 * (control_geometries[index][0] + control_geometries[index][1]),
                                control_geometries[index][2],
                                control_geometries[index][3],
                                config,
                            ),
                            parent_node.xyz,
                        )
                        for parent_node in parent_nodes
                    ),
                )
            else:
                root_station_index = 0
            box_rows: list[dict[float, list[BeamNode]]] = []
            for station_index, (span_fraction, geometry) in enumerate(
                zip(control_stations, control_geometries)
            ):
                x_min, x_max, lateral, _ = geometry
                chord = x_max - x_min
                row: dict[float, list[BeamNode]] = {}
                _, columns, repaired_section = control_section(span_fraction)
                for spar_fraction, (longitudinal, exact_bounds) in zip(control_spars, columns):
                    lower_patch = _wing_box_surface_patch(
                        control_nodes,
                        longitudinal,
                        lateral,
                        chord,
                        "lower",
                        used_rbe2_dependent_nids,
                        config,
                    )
                    upper_patch = _wing_box_surface_patch(
                        control_nodes,
                        longitudinal,
                        lateral,
                        chord,
                        "upper",
                        used_rbe2_dependent_nids | {node.structural_nid for node in lower_patch},
                        config,
                    )
                    vertical_index = _aircraft_axis_indices(config)[2]
                    if exact_bounds is None:
                        lower_vertical = sum(node.xyz[vertical_index] for node in lower_patch) / len(lower_patch)
                        upper_vertical = sum(node.xyz[vertical_index] for node in upper_patch) / len(upper_patch)
                    else:
                        lower_vertical, upper_vertical = exact_bounds
                    lower_vertical, upper_vertical, _ = _inset_surface_bounds(
                        lower_vertical,
                        upper_vertical,
                        component_by_name[component_name].thickness,
                        float(control_box_layout["web_thickness"]),
                        config,
                    )
                    height_nodes: list[BeamNode] = []
                    for height_index in range(control_height_divisions + 1):
                        xyz = _axis_xyz(
                            longitudinal,
                            lateral,
                            lower_vertical
                            + height_index / control_height_divisions * (upper_vertical - lower_vertical),
                            config,
                        )
                        if (
                            station_index == root_station_index
                            and height_index == control_height_divisions // 2
                            and parent_nodes
                        ):
                            node = add_uncoupled_node(
                                xyz,
                                f"internal_control_surface_{component_name}",
                                station_index,
                                component_name,
                                project_to_envelope=False,
                            )
                            parent_candidates = sorted(
                                parent_nodes,
                                key=lambda shell_node: _distance_squared(shell_node.xyz, node.xyz),
                            )
                            connection = Rbe3Connection(
                                next_rbe3,
                                node.nid,
                                sorted(
                                    {
                                        shell_node.structural_nid
                                        for shell_node in parent_candidates[
                                            : config.internal_structure_skin_connection_count
                                        ]
                                    }
                                ),
                                f"internal_control_surface_hinge_{component_name}",
                                node.nid,
                                use_for_spline=False,
                            )
                            beam_model.rbe3_connections.append(connection)
                            beam_model.modal_rbe3_connections.append(connection)
                            supported_refgrid_ids.add(node.nid)
                            next_rbe3 += 1
                        else:
                            node = add_uncoupled_node(
                                xyz,
                                f"internal_control_surface_{component_name}",
                                station_index,
                                component_name,
                                project_to_envelope=False,
                            )
                        height_nodes.append(node)
                    add_skin_support(
                        height_nodes[0], component_name,
                        f"internal_control_surface_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                    add_skin_support(
                        height_nodes[-1], component_name,
                        f"internal_control_surface_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                    row[spar_fraction] = height_nodes
                box_rows.append(row)

                front = row[min(control_spars)]
                rear = row[max(control_spars)]
                average_height_step = max(
                    0.5 * (
                        _distance_squared(front[0].xyz, front[-1].xyz) ** 0.5
                        + _distance_squared(rear[0].xyz, rear[-1].xyz) ** 0.5
                    ) / control_height_divisions,
                    1.0e-6,
                )
                rib_width = _distance_squared(front[0].xyz, rear[0].xyz) ** 0.5
                station_chord_divisions = control_chord_divisions
                if control_box_layout.get("chordwise_definition") == "surface_edge_offset":
                    station_chord_divisions = max(
                        station_chord_divisions,
                        int(ceil(rib_width / average_height_step)),
                    )
                rib_grid: list[list[BeamNode]] = []
                for chord_index in range(station_chord_divisions + 1):
                    chord_ratio = chord_index / station_chord_divisions
                    if chord_index == 0:
                        rib_grid.append(front)
                    elif chord_index == station_chord_divisions:
                        rib_grid.append(rear)
                    else:
                        if repaired_section:
                            longitudinal = front[0].xyz[_aircraft_axis_indices(config)[0]] + chord_ratio * (
                                rear[0].xyz[_aircraft_axis_indices(config)[0]]
                                - front[0].xyz[_aircraft_axis_indices(config)[0]]
                            )
                            bounds = _surface_vertical_bounds(control_triangles, longitudinal, lateral, config)
                            if bounds is None:
                                raise ValueError(f'Control surface {component_name} rib crosses a ray-invalid chord gap.')
                            rib_lower, rib_upper, _ = _inset_surface_bounds(
                                bounds[0], bounds[1], component_by_name[component_name].thickness,
                                float(control_box_layout["web_thickness"]), config,
                            )
                        rib_grid.append(
                            [
                                add_uncoupled_node(
                                    _axis_xyz(longitudinal, lateral, rib_lower + height_index
                                              / control_height_divisions * (rib_upper - rib_lower), config)
                                    if repaired_section else tuple(
                                        front[height_index].xyz[axis]
                                        + chord_ratio
                                        * (rear[height_index].xyz[axis] - front[height_index].xyz[axis])
                                        for axis in range(3)
                                    ),
                                    "internal_control_surface_rib_grid",
                                    station_index,
                                    component_name,
                                    project_to_envelope=False,
                                )
                                for height_index in range(control_height_divisions + 1)
                            ]
                        )
                for chord_index in range(1, station_chord_divisions):
                    lower_node = rib_grid[chord_index][0]
                    upper_node = rib_grid[chord_index][-1]
                    longitudinal = lower_node.xyz[_aircraft_axis_indices(config)[0]]
                    lower_patch = _wing_box_surface_patch(
                        control_nodes,
                        longitudinal,
                        lateral,
                        chord,
                        "lower",
                        used_rbe2_dependent_nids,
                        config,
                    )
                    upper_patch = _wing_box_surface_patch(
                        control_nodes,
                        longitudinal,
                        lateral,
                        chord,
                        "upper",
                        used_rbe2_dependent_nids | {node.structural_nid for node in lower_patch},
                        config,
                    )
                    add_skin_support(
                        lower_node, component_name,
                        f"internal_control_surface_rib_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                    add_skin_support(
                        upper_node, component_name,
                        f"internal_control_surface_rib_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                for chord_index in range(station_chord_divisions):
                    for height_index in range(control_height_divisions):
                        a = rib_grid[chord_index][height_index]
                        b = rib_grid[chord_index + 1][height_index]
                        c = rib_grid[chord_index + 1][height_index + 1]
                        d = rib_grid[chord_index][height_index + 1]
                        triangles = _best_quad_triangles(a, b, c, d)
                        for triangle in triangles:
                            add_shell_element(
                                control_box_rib_pid,
                                list(triangle),
                                "internal_control_surface_rib_panel",
                            )
                beam_model.internal_structure_station_rows.append(
                    {
                        "chain": component_name,
                        "station_index": station_index,
                        "station_name": (
                            "root" if station_index == root_station_index
                            else "tip" if station_index == len(control_stations) - 1
                            else f"intermediate_{station_index}"
                        ),
                        "fixed_component": component_name,
                        "morph_component": "",
                        "x_le": x_min,
                        "x_te": x_max,
                        "lateral": lateral,
                        "vertical": 0.5 * (lower_vertical + upper_vertical),
                        "front_grid": front[control_height_divisions // 2].nid,
                        "rear_grid": rear[control_height_divisions // 2].nid,
                        "front_lower_grid": front[0].nid,
                        "front_upper_grid": front[-1].nid,
                        "rear_lower_grid": rear[0].nid,
                        "rear_upper_grid": rear[-1].nid,
                        "front_spar_fraction": min(control_spars),
                        "rear_spar_fraction": max(control_spars),
                        "interval_count": len(
                            _projected_section_intervals(
                                surface_triangles_by_component[component_name],
                                lateral,
                                config,
                            )
                        ),
                        "geometry_method": control_box_layout["geometry_method"],
                        "boundary_fit_error": 0.0,
                        "structure_kind": "control_surface_box",
                    }
                )

            for spar_fraction in control_spars:
                for interval_index, (row_a, row_b) in enumerate(zip(box_rows, box_rows[1:])):
                    spar_a = row_a[spar_fraction]
                    spar_b = row_b[spar_fraction]
                    average_height_step = max(
                        0.5 * (
                            _distance_squared(spar_a[0].xyz, spar_a[-1].xyz) ** 0.5
                            + _distance_squared(spar_b[0].xyz, spar_b[-1].xyz) ** 0.5
                        ) / control_height_divisions,
                        1.0e-6,
                    )
                    span_length = _distance_squared(spar_a[0].xyz, spar_b[0].xyz) ** 0.5
                    interval_span_divisions = control_span_divisions
                    if control_box_layout.get("chordwise_definition") == "surface_edge_offset":
                        interval_span_divisions = max(
                            interval_span_divisions,
                            int(ceil(span_length / average_height_step)),
                        )
                    span_rows = [spar_a]
                    for span_index in range(1, interval_span_divisions):
                        ratio = span_index / interval_span_divisions
                        local_span_fraction = (
                            (1.0 - ratio) * control_stations[interval_index]
                            + ratio * control_stations[interval_index + 1]
                        )
                        section = control_section(local_span_fraction)
                        if section is None:
                            raise ValueError(f'Control surface {component_name} spar crosses a ray-invalid span gap.')
                        (local_x_min, local_x_max, local_lateral, _), columns, _ = section
                        local_chord = local_x_max - local_x_min
                        longitudinal, exact_bounds = columns[control_spars.index(spar_fraction)]
                        if exact_bounds is None:
                            interpolated_lower = tuple(
                                spar_a[0].xyz[axis]
                                + ratio * (spar_b[0].xyz[axis] - spar_a[0].xyz[axis])
                                for axis in range(3)
                            )
                            interpolated_upper = tuple(
                                spar_a[-1].xyz[axis]
                                + ratio * (spar_b[-1].xyz[axis] - spar_a[-1].xyz[axis])
                                for axis in range(3)
                            )
                            lower_vertical = interpolated_lower[_aircraft_axis_indices(config)[2]]
                            upper_vertical = interpolated_upper[_aircraft_axis_indices(config)[2]]
                        else:
                            lower_vertical, upper_vertical = _inset_surface_bounds(
                                exact_bounds[0],
                                exact_bounds[1],
                                component_by_name[component_name].thickness,
                                float(control_box_layout["web_thickness"]),
                                config,
                            )[:2]
                        intermediate_row = [
                            add_uncoupled_node(
                                _axis_xyz(
                                    longitudinal,
                                    local_lateral,
                                    lower_vertical
                                    + height_index / control_height_divisions
                                    * (upper_vertical - lower_vertical),
                                    config,
                                ),
                                "internal_control_surface_spar_web_grid",
                                span_index,
                                component_name,
                                project_to_envelope=False,
                            )
                            for height_index in range(control_height_divisions + 1)
                        ]
                        span_rows.append(intermediate_row)
                        lower_patch = _wing_box_surface_patch(
                            control_nodes,
                            longitudinal,
                            local_lateral,
                            local_chord,
                            "lower",
                            used_rbe2_dependent_nids,
                            config,
                        )
                        upper_patch = _wing_box_surface_patch(
                            control_nodes,
                            longitudinal,
                            local_lateral,
                            local_chord,
                            "upper",
                            used_rbe2_dependent_nids
                            | {node.structural_nid for node in lower_patch},
                            config,
                        )
                        add_skin_support(
                            intermediate_row[0], component_name,
                            f"internal_control_surface_spar_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                        add_skin_support(
                            intermediate_row[-1], component_name,
                            f"internal_control_surface_spar_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                    span_rows.append(spar_b)
                    for left_row, right_row in zip(span_rows, span_rows[1:]):
                        for height_index in range(control_height_divisions):
                            a = left_row[height_index]
                            b = right_row[height_index]
                            c = right_row[height_index + 1]
                            d = left_row[height_index + 1]
                            add_shell_element(
                                control_box_spar_web_pid,
                                [a, b, c],
                                "internal_control_surface_spar_web",
                            )
                            add_shell_element(
                                control_box_spar_web_pid,
                                [a, c, d],
                                "internal_control_surface_spar_web",
                            )
                        add_element(
                            control_box_spar_cap_pid,
                            left_row[0],
                            right_row[0],
                            "internal_control_surface_spar_cap",
                        )
                        add_element(
                            control_box_spar_cap_pid,
                            left_row[-1],
                            right_row[-1],
                            "internal_control_surface_spar_cap",
                        )
                        if control_box_web_stringer_pid is not None:
                            for stringer_index in range(1, control_height_divisions):
                                add_element(
                                    control_box_web_stringer_pid,
                                    left_row[stringer_index],
                                    right_row[stringer_index],
                                    "internal_control_surface_web_stringer",
                                )
            middle_rows = [
                {fraction: nodes[control_height_divisions // 2] for fraction, nodes in row.items()}
                for row in box_rows
            ]
            station_rows_by_component[component_name] = middle_rows
            spar_fractions_by_component[component_name] = control_spars

    tail_box_components: set[str] = set()
    if tail_box_layout and tail_box_layout["enabled"]:
        assert tail_box_spar_web_pid is not None
        assert tail_box_rib_pid is not None
        assert tail_box_spar_cap_pid is not None
        tail_spars = list(tail_box_layout["spar_chord_fractions"])
        configured_tail_stations = list(tail_box_layout["rib_span_fractions"])
        tail_chord_divisions = int(tail_box_layout["rib_chord_divisions"])
        tail_height_divisions = int(tail_box_layout["rib_height_divisions"])
        tail_span_divisions = int(tail_box_layout["web_span_divisions"])
        tail_height_fractions = sorted({
            *(
                height_index / tail_height_divisions
                for height_index in range(tail_height_divisions + 1)
            ),
            *(
                tail_box_layout["web_midheight_stringer_height_fractions"]
                if tail_box_layout["web_midheight_stringer_enabled"]
                else []
            ),
        })
        tail_mid_index = min(
            range(len(tail_height_fractions)),
            key=lambda index: abs(tail_height_fractions[index] - 0.5),
        )
        stringer_height_indices = [
            min(
                range(len(tail_height_fractions)),
                key=lambda index: abs(tail_height_fractions[index] - value),
            )
            for value in tail_box_layout["web_midheight_stringer_height_fractions"]
        ]
        fuselage_component_names = [
            name for name in all_shell_nodes_by_component
            if config.beam_component_role_map.get(name, "").lower() == "fuselage"
        ]
        for component_name, tail_nodes in _component_nodes(mesh, config, "horizontal_tail"):
            tail_box_components.add(component_name)
            tail_triangles = surface_triangles_by_component[component_name]
            tail_stations = _add_projected_boundary_corner_stations(
                tail_nodes,
                tail_triangles,
                configured_tail_stations,
                config,
                bool(tail_box_layout["preserve_boundary_corners"]),
            )
            box_rows: list[dict[float, list[BeamNode]]] = []
            for station_index, span_fraction in enumerate(tail_stations):
                x_min, x_max, lateral, _ = _wing_station_geometry(
                    tail_nodes,
                    span_fraction,
                    config,
                    tail_triangles,
                )
                chord = x_max - x_min
                row: dict[float, list[BeamNode]] = {}
                for spar_fraction in tail_spars:
                    longitudinal = x_min + spar_fraction * chord
                    raw_bounds = _surface_vertical_bounds(
                        tail_triangles,
                        longitudinal,
                        lateral,
                        config,
                    )
                    if raw_bounds is None:
                        search_points = [
                            x_min + index / 100.0 * chord
                            for index in range(1, 100)
                        ]
                        for candidate in sorted(
                            search_points,
                            key=lambda value: abs(value - longitudinal),
                        ):
                            candidate_bounds = _surface_vertical_bounds(
                                tail_triangles,
                                candidate,
                                lateral,
                                config,
                            )
                            if candidate_bounds is None:
                                continue
                            minimum_height = max(
                                2.0 * config.internal_structure_min_clearance,
                                component_by_name[component_name].thickness
                                + float(tail_box_layout["web_thickness"]),
                            )
                            if candidate_bounds[1] - candidate_bounds[0] < minimum_height:
                                continue
                            longitudinal = candidate
                            raw_bounds = candidate_bounds
                            break
                    if raw_bounds is None:
                        lower_patch = _wing_box_surface_patch(
                            tail_nodes, longitudinal, lateral, chord, "lower", set(), config
                        )
                        upper_patch = _wing_box_surface_patch(
                            tail_nodes,
                            longitudinal,
                            lateral,
                            chord,
                            "upper",
                            {node.structural_nid for node in lower_patch},
                            config,
                        )
                        vertical_index = _aircraft_axis_indices(config)[2]
                        raw_bounds = (
                            sum(node.xyz[vertical_index] for node in lower_patch) / len(lower_patch),
                            sum(node.xyz[vertical_index] for node in upper_patch) / len(upper_patch),
                        )
                    lower_vertical, upper_vertical, _ = _inset_surface_bounds(
                        raw_bounds[0],
                        raw_bounds[1],
                        component_by_name[component_name].thickness,
                        float(tail_box_layout["web_thickness"]),
                        config,
                    )
                    height_nodes = [
                        add_uncoupled_node(
                            _axis_xyz(
                                longitudinal,
                                lateral,
                                lower_vertical
                                + height_fraction * (upper_vertical - lower_vertical),
                                config,
                            ),
                            f"internal_horizontal_tail_{component_name}",
                            station_index,
                            component_name,
                            project_to_envelope=False,
                        )
                        for height_fraction in tail_height_fractions
                    ]
                    support_components = (
                        [component_name, *fuselage_component_names]
                        if station_index == 0 and not config.tail_root_carrythrough_enabled
                        else [component_name]
                    )
                    add_skin_support(
                        height_nodes[0],
                        support_components,
                        f"internal_horizontal_tail_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                    add_skin_support(
                        height_nodes[-1],
                        support_components,
                        f"internal_horizontal_tail_{component_name}",
                        config.wing_box_skin_support_patch_node_count,
                    )
                    row[spar_fraction] = height_nodes
                box_rows.append(row)

                front = row[min(tail_spars)]
                rear = row[max(tail_spars)]
                average_height_step = max(
                    0.5
                    * (
                        _distance_squared(front[0].xyz, front[-1].xyz) ** 0.5
                        + _distance_squared(rear[0].xyz, rear[-1].xyz) ** 0.5
                    )
                    / max(len(tail_height_fractions) - 1, 1),
                    1.0e-6,
                )
                rib_width = _distance_squared(front[0].xyz, rear[0].xyz) ** 0.5
                station_chord_divisions = max(
                    tail_chord_divisions,
                    int(ceil(rib_width / average_height_step)),
                )
                rib_grid: list[list[BeamNode]] = []
                for chord_index in range(station_chord_divisions + 1):
                    ratio = chord_index / station_chord_divisions
                    if chord_index == 0:
                        column = front
                    elif chord_index == station_chord_divisions:
                        column = rear
                    else:
                        column = [
                            add_uncoupled_node(
                                tuple(
                                    front[height_index].xyz[axis]
                                    + ratio
                                    * (rear[height_index].xyz[axis] - front[height_index].xyz[axis])
                                    for axis in range(3)
                                ),
                                "internal_horizontal_tail_rib_grid",
                                station_index,
                                component_name,
                                project_to_envelope=False,
                            )
                            for height_index in range(len(tail_height_fractions))
                        ]
                        add_skin_support(
                            column[0], component_name,
                            f"internal_horizontal_tail_rib_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                        add_skin_support(
                            column[-1], component_name,
                            f"internal_horizontal_tail_rib_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                    rib_grid.append(column)
                for chord_index in range(station_chord_divisions):
                    for height_index in range(len(tail_height_fractions) - 1):
                        a = rib_grid[chord_index][height_index]
                        b = rib_grid[chord_index + 1][height_index]
                        c = rib_grid[chord_index + 1][height_index + 1]
                        d = rib_grid[chord_index][height_index + 1]
                        for triangle in _best_quad_triangles(a, b, c, d):
                            add_shell_element(
                                tail_box_rib_pid,
                                list(triangle),
                                "internal_horizontal_tail_rib_panel",
                            )
                intervals = _projected_section_intervals(tail_triangles, lateral, config)
                beam_model.internal_structure_station_rows.append(
                    {
                        "chain": component_name,
                        "station_index": station_index,
                        "station_name": (
                            "root" if station_index == 0
                            else "tip" if station_index == len(tail_stations) - 1
                            else f"intermediate_{station_index}"
                        ),
                        "fixed_component": component_name,
                        "morph_component": "",
                        "x_le": x_min,
                        "x_te": x_max,
                        "lateral": lateral,
                        "vertical": 0.5
                        * (
                            front[0].xyz[_aircraft_axis_indices(config)[2]]
                            + front[-1].xyz[_aircraft_axis_indices(config)[2]]
                        ),
                        "front_grid": front[tail_mid_index].nid,
                        "rear_grid": rear[tail_mid_index].nid,
                        "front_lower_grid": front[0].nid,
                        "front_upper_grid": front[-1].nid,
                        "rear_lower_grid": rear[0].nid,
                        "rear_upper_grid": rear[-1].nid,
                        "front_spar_fraction": min(tail_spars),
                        "rear_spar_fraction": max(tail_spars),
                        "interval_count": len(intervals),
                        "geometry_method": tail_box_layout["geometry_method"],
                        "boundary_fit_error": 0.0,
                        "structure_kind": "horizontal_tail_box",
                    }
                )

            for spar_fraction in tail_spars:
                for interval_index, (row_a, row_b) in enumerate(zip(box_rows, box_rows[1:])):
                    spar_a = row_a[spar_fraction]
                    spar_b = row_b[spar_fraction]
                    average_height_step = max(
                        0.5
                        * (
                            _distance_squared(spar_a[0].xyz, spar_a[-1].xyz) ** 0.5
                            + _distance_squared(spar_b[0].xyz, spar_b[-1].xyz) ** 0.5
                        )
                        / max(len(tail_height_fractions) - 1, 1),
                        1.0e-6,
                    )
                    span_length = _distance_squared(spar_a[0].xyz, spar_b[0].xyz) ** 0.5
                    interval_span_divisions = max(
                        tail_span_divisions,
                        int(ceil(span_length / (0.8 * average_height_step))),
                    )
                    span_rows = [spar_a]
                    for span_index in range(1, interval_span_divisions):
                        ratio = span_index / interval_span_divisions
                        local_span_fraction = (
                            (1.0 - ratio) * tail_stations[interval_index]
                            + ratio * tail_stations[interval_index + 1]
                        )
                        local_min, local_max, local_lateral, _ = _wing_station_geometry(
                            tail_nodes,
                            local_span_fraction,
                            config,
                            tail_triangles,
                        )
                        longitudinal = local_min + spar_fraction * (local_max - local_min)
                        bounds = _surface_vertical_bounds(
                            tail_triangles, longitudinal, local_lateral, config
                        )
                        if bounds is None:
                            local_chord = local_max - local_min
                            for candidate in sorted(
                                (
                                    local_min + index / 100.0 * local_chord
                                    for index in range(1, 100)
                                ),
                                key=lambda value: abs(value - longitudinal),
                            ):
                                candidate_bounds = _surface_vertical_bounds(
                                    tail_triangles, candidate, local_lateral, config
                                )
                                if candidate_bounds is None:
                                    continue
                                minimum_height = max(
                                    2.0 * config.internal_structure_min_clearance,
                                    component_by_name[component_name].thickness
                                    + float(tail_box_layout["web_thickness"]),
                                )
                                if candidate_bounds[1] - candidate_bounds[0] < minimum_height:
                                    continue
                                longitudinal = candidate
                                bounds = candidate_bounds
                                break
                        if bounds is None:
                            lower_vertical = (
                                spar_a[0].xyz[_aircraft_axis_indices(config)[2]]
                                + ratio
                                * (
                                    spar_b[0].xyz[_aircraft_axis_indices(config)[2]]
                                    - spar_a[0].xyz[_aircraft_axis_indices(config)[2]]
                                )
                            )
                            upper_vertical = (
                                spar_a[-1].xyz[_aircraft_axis_indices(config)[2]]
                                + ratio
                                * (
                                    spar_b[-1].xyz[_aircraft_axis_indices(config)[2]]
                                    - spar_a[-1].xyz[_aircraft_axis_indices(config)[2]]
                                )
                            )
                        else:
                            lower_vertical, upper_vertical, _ = _inset_surface_bounds(
                                bounds[0],
                                bounds[1],
                                component_by_name[component_name].thickness,
                                float(tail_box_layout["web_thickness"]),
                                config,
                            )
                        intermediate = [
                            add_uncoupled_node(
                                _axis_xyz(
                                    longitudinal,
                                    local_lateral,
                                    lower_vertical
                                    + height_fraction * (upper_vertical - lower_vertical),
                                    config,
                                ),
                                "internal_horizontal_tail_spar_web_grid",
                                span_index,
                                component_name,
                                project_to_envelope=False,
                            )
                            for height_fraction in tail_height_fractions
                        ]
                        add_skin_support(
                            intermediate[0], component_name,
                            f"internal_horizontal_tail_spar_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                        add_skin_support(
                            intermediate[-1], component_name,
                            f"internal_horizontal_tail_spar_{component_name}",
                            config.wing_box_skin_support_patch_node_count,
                        )
                        span_rows.append(intermediate)
                    span_rows.append(spar_b)
                    for left_row, right_row in zip(span_rows, span_rows[1:]):
                        for height_index in range(len(tail_height_fractions) - 1):
                            a = left_row[height_index]
                            b = right_row[height_index]
                            c = right_row[height_index + 1]
                            d = left_row[height_index + 1]
                            for triangle in _best_quad_triangles(a, b, c, d):
                                add_shell_element(
                                    tail_box_spar_web_pid,
                                    list(triangle),
                                    "internal_horizontal_tail_spar_web",
                                )
                        add_element(
                            tail_box_spar_cap_pid,
                            left_row[0], right_row[0],
                            "internal_horizontal_tail_spar_cap",
                        )
                        add_element(
                            tail_box_spar_cap_pid,
                            left_row[-1], right_row[-1],
                            "internal_horizontal_tail_spar_cap",
                        )
                        if tail_box_web_stringer_pid is not None:
                            for height_index in stringer_height_indices:
                                add_element(
                                    tail_box_web_stringer_pid,
                                    left_row[height_index],
                                    right_row[height_index],
                                    "internal_horizontal_tail_web_stringer",
                                )
            lateral_index = _aircraft_axis_indices(config)[1]
            root_row = min(
                box_rows,
                key=lambda candidate: abs(
                    sum(nodes[tail_mid_index].xyz[lateral_index] for nodes in candidate.values())
                    / len(candidate)
                ),
            )
            tail_root_rows_by_component[component_name] = root_row
            station_rows_by_component[component_name] = [
                {fraction: nodes[tail_mid_index] for fraction, nodes in row.items()}
                for row in box_rows
            ]
            spar_fractions_by_component[component_name] = tail_spars

    for role in structural_surface_roles:
        layout = _layout_for_role(config, role)
        spar_fractions = layout["spar_chord_fractions"]
        rib_span_fractions = layout["rib_span_fractions"]
        rib_chord_fractions = layout["rib_chord_fractions"]
        for component_name, wing_nodes in _component_nodes(mesh, config, role):
            if (
                component_name in chain_component_names
                or component_name in control_box_components
                or component_name in tail_box_components
            ):
                continue
            role = config.beam_component_role_map.get(component_name, "")
            component_spar_pid = tail_spar_pid if "tail" in role else spar_pid
            component_rib_pid = tail_rib_pid if "tail" in role else rib_pid
            chord_fractions = sorted(set(rib_chord_fractions + spar_fractions))
            station_rows: list[dict[float, BeamNode]] = []
            for station, span_fraction in enumerate(rib_span_fractions):
                x_min, x_max, lateral, vertical = _wing_station_geometry(
                    wing_nodes, span_fraction, config,
                    surface_triangles_by_component[component_name],
                )
                row = {
                    chord_fraction: add_node(
                        _axis_xyz(
                            x_min + chord_fraction * (x_max - x_min),
                            lateral,
                            vertical,
                            config,
                        ),
                        f"internal_wing_{component_name}",
                        station,
                        component_name,
                    )
                    for chord_fraction in chord_fractions
                }
                station_rows.append(row)
                ordered_nodes = [row[chord_fraction] for chord_fraction in chord_fractions]
                for node_a, node_b in zip(ordered_nodes, ordered_nodes[1:]):
                    add_element(component_rib_pid, node_a, node_b, "internal_wing_rib")

            for spar_fraction in spar_fractions:
                spar_nodes = [row[spar_fraction] for row in station_rows]
                for node_a, node_b in zip(spar_nodes, spar_nodes[1:]):
                    add_element(component_spar_pid, node_a, node_b, "internal_wing_spar")
            station_rows_by_component[component_name] = station_rows
            spar_fractions_by_component[component_name] = spar_fractions

    # Join fixed-wing and morphing-wing skeletons at the configured component
    # interface.  The terminal/root rows are already fitted to each component,
    # so one connector per spar is sufficient for a continuous load path.
    for child_component, parent_component in config.beam_component_parent_map.items():
        if child_component in control_box_components:
            continue
        parent_rows = station_rows_by_component.get(parent_component)
        child_rows = station_rows_by_component.get(child_component)
        if not parent_rows or not child_rows:
            continue
        parent_terminal = parent_rows[-1]
        child_root = child_rows[0]
        parent_fractions = spar_fractions_by_component.get(parent_component, [])
        child_fractions = spar_fractions_by_component.get(child_component, [])
        for child_fraction in child_fractions:
            if not parent_fractions:
                continue
            parent_fraction = min(parent_fractions, key=lambda value: abs(value - child_fraction))
            parent_node = parent_terminal.get(parent_fraction)
            child_node = child_root.get(child_fraction)
            if parent_node is not None and child_node is not None:
                add_element(spar_pid, parent_node, child_node, "internal_wing_interface_spar")

    for component_name, fuselage_nodes in _component_nodes(mesh, config, "fuselage"):
        longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
        frame_rows: list[list[BeamNode]] = []
        frame_divisions = (
            config.fuselage_frame_circumferential_divisions
            if config.fuselage_structure_refinement_enabled
            else max(4, len(config.fuselage_longeron_angles_deg))
        )
        angles = [2.0 * pi * index / frame_divisions for index in range(frame_divisions)]
        longeron_indices = [
            min(
                range(frame_divisions),
                key=lambda index: abs(
                    ((angles[index] - angle_deg * pi / 180.0 + pi) % (2.0 * pi)) - pi
                ),
            )
            for angle_deg in config.fuselage_longeron_angles_deg
        ]
        frame_metadata: list[dict[str, float]] = []
        support_element_ids: list[int] = []
        for station, x_fraction in enumerate(config.fuselage_frame_x_fractions):
            x, center_lateral, center_vertical, radius_lateral, radius_vertical = _fuselage_station_geometry(
                fuselage_nodes,
                x_fraction,
                config,
            )
            if abs(center_lateral) <= 1.0e-3:
                center_lateral = 0.0
            skin_thickness = component_by_name[component_name].thickness
            row: list[BeamNode] = []
            for angle in angles:
                _, _, _, surface_radius, _ = _fuselage_outline_point(
                    fuselage_nodes, x, angle, config
                )
                clearance = (
                    max(
                        2.0 * config.internal_structure_clearance_ratio * surface_radius,
                        config.internal_structure_min_clearance,
                        0.5 * skin_thickness,
                    )
                    if config.internal_structure_clearance_ratio > 0.0
                    or config.internal_structure_min_clearance > 0.0
                    else 0.0
                )
                internal_radius = surface_radius - clearance
                if internal_radius <= 0.0:
                    raise ValueError(
                        f"Fuselage frame clearance exceeds the local radius at station {station}."
                    )
                node_lateral = center_lateral + internal_radius * cos(angle)
                if abs(node_lateral) <= 1.0e-9:
                    node_lateral = 0.0
                row.append(
                    add_node(
                        _axis_xyz(
                            x,
                            node_lateral,
                            center_vertical + internal_radius * sin(angle),
                            config,
                        ),
                        "internal_fuselage_frame",
                        station,
                        component_name,
                    )
                )
            frame_rows.append(row)
            frame_metadata.append(
                {
                    "station_index": float(station),
                    "x_fraction": float(x_fraction),
                    "longitudinal": float(x),
                    "center_lateral": float(center_lateral),
                    "center_vertical": float(center_vertical),
                    "radius_lateral": float(max(abs(node.xyz[lateral_index] - center_lateral) for node in row)),
                    "radius_vertical": float(max(abs(node.xyz[vertical_index] - center_vertical) for node in row)),
                }
            )
            for index, node_a in enumerate(row):
                eid = add_element(
                    frame_pid,
                    node_a,
                    row[(index + 1) % len(row)],
                    "internal_fuselage_frame",
                )
                if eid is not None:
                    support_element_ids.append(eid)
        containment_tol = max(float(config.internal_structure_containment_tolerance), 0.0)
        # Target 2x tolerance so subsequent body-mapping shrinkage retains >= 1x tolerance inside.
        required_margin = 2.0 * containment_tol if containment_tol > 0.0 else 0.0
        samples_per_beam = max(int(config.internal_structure_containment_samples_per_beam), 2)
        fuselage_margin_fn = _build_outer_skin_margin_fn(mesh, config)
        all_longeron_rows: list[tuple[float, list[BeamNode]]] = [
            (metadata["longitudinal"], row)
            for metadata, row in zip(frame_metadata, frame_rows)
        ]
        node_center_by_nid: dict[int, tuple[float, float, float]] = {
            node.nid: _axis_xyz(
                metadata["longitudinal"],
                metadata["center_lateral"],
                metadata["center_vertical"],
                config,
            )
            for metadata, row in zip(frame_metadata, frame_rows)
            for node in row
        }
        movable_secondary_nids: set[int] = set()
        secondary_frame_rows_for_recheck: list[tuple[list[BeamNode], tuple[float, float, float]]] = []
        if config.fuselage_secondary_frame_midbay_enabled:
            for secondary_index, (left_fraction, right_fraction) in enumerate(
                zip(config.fuselage_frame_x_fractions, config.fuselage_frame_x_fractions[1:])
            ):
                x_fraction = 0.5 * (left_fraction + right_fraction)
                x, center_lateral, center_vertical, _, _ = _fuselage_station_geometry(
                    fuselage_nodes, x_fraction, config
                )
                if abs(center_lateral) <= 1.0e-3:
                    center_lateral = 0.0
                secondary_center = _axis_xyz(x, center_lateral, center_vertical, config)
                secondary_positions: list[tuple[float, float, float]] = []
                for angle in angles:
                    _, _, _, surface_radius, _ = _fuselage_outline_point(
                        fuselage_nodes, x, angle, config
                    )
                    clearance = max(
                        2.0 * config.internal_structure_clearance_ratio * surface_radius,
                        config.internal_structure_min_clearance,
                        0.5 * component_by_name[component_name].thickness,
                    )
                    raw_xyz = _axis_xyz(
                        x,
                        center_lateral + (surface_radius - clearance) * cos(angle),
                        center_vertical + (surface_radius - clearance) * sin(angle),
                        config,
                    )
                    # Run convex-hull projection before exact skin inset so add_node won't shift afterward.
                    projected_xyz = project_inside_envelope(raw_xyz, [component_name])
                    secondary_positions.append(
                        _inset_point_to_margin(projected_xyz, secondary_center, fuselage_margin_fn, required_margin)
                    )
                for _ in range(10):
                    changed = False
                    for index in range(frame_divisions):
                        next_index = (index + 1) % frame_divisions
                        new_a, new_b = _inset_segment_to_margin(
                            secondary_positions[index], secondary_center, True,
                            secondary_positions[next_index], secondary_center, True,
                            fuselage_margin_fn, required_margin, samples_per_beam,
                        )
                        if new_a != secondary_positions[index] or new_b != secondary_positions[next_index]:
                            secondary_positions[index] = new_a
                            secondary_positions[next_index] = new_b
                            changed = True
                    if not changed:
                        break
                secondary_row: list[BeamNode] = []
                for xyz in secondary_positions:
                    node = add_node(
                        xyz,
                        "internal_fuselage_secondary_frame",
                        secondary_index,
                        component_name,
                    )
                    if fuselage_margin_fn(node.xyz) < required_margin:
                        node.xyz = _inset_point_to_margin(node.xyz, secondary_center, fuselage_margin_fn, required_margin)
                    node_center_by_nid[node.nid] = secondary_center
                    movable_secondary_nids.add(node.nid)
                    secondary_row.append(node)
                for index, node_a in enumerate(secondary_row):
                    eid = add_element(
                        secondary_frame_pid,
                        node_a,
                        secondary_row[(index + 1) % frame_divisions],
                        "internal_fuselage_secondary_frame",
                    )
                    if eid is not None:
                        support_element_ids.append(eid)
                secondary_frame_rows_for_recheck.append((secondary_row, secondary_center))
                all_longeron_rows.append((x, secondary_row))

        all_longeron_rows.sort(key=lambda item: item[0])
        primary_index_set = set(longeron_indices)
        secondary_indices = [
            index for index in range(frame_divisions) if index not in primary_index_set
        ][: config.fuselage_secondary_longeron_count]
        touched_secondary_nids: set[int] = set()
        for angle_index, pid, element_name in (
            *[(index, longeron_pid, "internal_fuselage_longeron") for index in longeron_indices],
            *[(index, secondary_longeron_pid, "internal_fuselage_secondary_longeron") for index in secondary_indices],
        ):
            longeron_nodes = [row[angle_index] for _, row in all_longeron_rows]
            for interval_index, (node_a, node_b) in enumerate(zip(longeron_nodes, longeron_nodes[1:])):
                center_a = node_center_by_nid[node_a.nid]
                center_b = node_center_by_nid[node_b.nid]
                sub_items: list[tuple[tuple[float, float, float], tuple[float, float, float], bool]] = [
                    (node_a.xyz, center_a, node_a.nid in movable_secondary_nids)
                ]
                for subdivision in range(1, config.fuselage_longeron_skin_support_subdivisions):
                    ratio = subdivision / config.fuselage_longeron_skin_support_subdivisions
                    sub_center = tuple(
                        center_a[axis] + ratio * (center_b[axis] - center_a[axis])
                        for axis in range(3)
                    )
                    raw_sub = tuple(
                        node_a.xyz[axis] + ratio * (node_b.xyz[axis] - node_a.xyz[axis])
                        for axis in range(3)
                    )
                    projected_sub = project_inside_envelope(raw_sub, [component_name])
                    inset_sub = _inset_point_to_margin(
                        projected_sub, sub_center, fuselage_margin_fn, required_margin
                    )
                    sub_items.append((inset_sub, sub_center, True))
                sub_items.append((node_b.xyz, center_b, node_b.nid in movable_secondary_nids))
                for _ in range(10):
                    changed = False
                    for seg_idx in range(len(sub_items) - 1):
                        pos_a, ctr_a, mov_a = sub_items[seg_idx]
                        pos_b, ctr_b, mov_b = sub_items[seg_idx + 1]
                        is_sub_a = 0 < seg_idx < len(sub_items) - 1
                        is_sub_b = 0 < seg_idx + 1 < len(sub_items) - 1
                        # Prefer adjusting subdivision nodes first so frame endpoints only move when required.
                        new_a, new_b = _inset_segment_to_margin(
                            pos_a, ctr_a, is_sub_a,
                            pos_b, ctr_b, is_sub_b,
                            fuselage_margin_fn, required_margin, samples_per_beam,
                        )
                        if any(
                            fuselage_margin_fn(tuple(
                                new_a[k] + float(t) * (new_b[k] - new_a[k]) for k in range(3)
                            )) < required_margin
                            for t in np.linspace(0.0, 1.0, samples_per_beam)
                        ):
                            new_a, new_b = _inset_segment_to_margin(
                                pos_a, ctr_a, mov_a,
                                pos_b, ctr_b, mov_b,
                                fuselage_margin_fn, required_margin, samples_per_beam,
                            )
                        if new_a != pos_a or new_b != pos_b:
                            sub_items[seg_idx] = (new_a, ctr_a, mov_a)
                            sub_items[seg_idx + 1] = (new_b, ctr_b, mov_b)
                            changed = True
                    if not changed:
                        break
                if sub_items[0][0] != node_a.xyz and node_a.nid in movable_secondary_nids:
                    node_a.xyz = sub_items[0][0]
                    touched_secondary_nids.add(node_a.nid)
                if sub_items[-1][0] != node_b.xyz and node_b.nid in movable_secondary_nids:
                    node_b.xyz = sub_items[-1][0]
                    touched_secondary_nids.add(node_b.nid)
                segment_nodes = [node_a]
                for sub_xyz, sub_center, _ in sub_items[1:-1]:
                    sub_node = add_node(
                        sub_xyz,
                        f"{element_name}_support",
                        interval_index,
                        component_name,
                    )
                    if fuselage_margin_fn(sub_node.xyz) < required_margin:
                        sub_node.xyz = _inset_point_to_margin(sub_node.xyz, sub_center, fuselage_margin_fn, required_margin)
                    node_center_by_nid[sub_node.nid] = sub_center
                    segment_nodes.append(sub_node)
                segment_nodes.append(node_b)
                for segment_a, segment_b in zip(segment_nodes, segment_nodes[1:]):
                    eid = add_element(pid, segment_a, segment_b, element_name)
                    if eid is not None:
                        support_element_ids.append(eid)
        # Re-check any secondary frame ring whose vertex was pulled inward by a longeron chord.
        if touched_secondary_nids:
            for secondary_row, secondary_center in secondary_frame_rows_for_recheck:
                if not any(node.nid in touched_secondary_nids for node in secondary_row):
                    continue
                for _ in range(10):
                    changed = False
                    for index in range(frame_divisions):
                        next_index = (index + 1) % frame_divisions
                        node_a = secondary_row[index]
                        node_b = secondary_row[next_index]
                        new_a, new_b = _inset_segment_to_margin(
                            node_a.xyz, secondary_center, True,
                            node_b.xyz, secondary_center, True,
                            fuselage_margin_fn, required_margin, samples_per_beam,
                        )
                        if new_a != node_a.xyz or new_b != node_b.xyz:
                            node_a.xyz = new_a
                            node_b.xyz = new_b
                            changed = True
                    if not changed:
                        break

        if config.fuselage_structure_refinement_enabled:
            assert fuselage_bulkhead_pid is not None
            bulkhead_fractions = set(config.fuselage_bulkhead_x_fractions)
            for station, x_fraction in enumerate(config.fuselage_frame_x_fractions):
                if not any(abs(x_fraction - value) <= 1.0e-8 for value in bulkhead_fractions):
                    continue
                metadata = frame_metadata[station]
                center_node = add_uncoupled_node(
                    _axis_xyz(
                        metadata["longitudinal"],
                        metadata["center_lateral"],
                        metadata["center_vertical"],
                        config,
                    ),
                    "internal_fuselage_bulkhead_center",
                    station,
                    component_name,
                )
                if x_fraction >= max(config.fuselage_frame_x_fractions) - 1.0e-8:
                    add_skin_support(
                        center_node,
                        component_name,
                        "internal_fuselage_aft_bulkhead_center",
                        max(config.internal_structure_skin_connection_count, 16),
                    )
                outer_row = frame_rows[station]
                radial_rows: list[list[BeamNode]] = []
                for radial_index in range(1, config.fuselage_bulkhead_radial_divisions):
                    radial_fraction = radial_index / config.fuselage_bulkhead_radial_divisions
                    radial_rows.append(
                        [
                            add_uncoupled_node(
                                tuple(
                                    center_node.xyz[axis]
                                    + radial_fraction * (outer_node.xyz[axis] - center_node.xyz[axis])
                                    for axis in range(3)
                                ),
                                "internal_fuselage_bulkhead_grid",
                                station,
                                component_name,
                            )
                            for outer_node in frame_rows[station]
                        ]
                    )
                radial_rows.append(outer_row)
                first_row = radial_rows[0]
                for sector in range(frame_divisions):
                    eid = add_shell_element(
                        fuselage_bulkhead_pid,
                        [center_node, first_row[sector], first_row[(sector + 1) % frame_divisions]],
                        "internal_fuselage_bulkhead",
                    )
                    support_element_ids.append(eid)
                for inner_row, outer_ring in zip(radial_rows, radial_rows[1:]):
                    for sector in range(frame_divisions):
                        next_sector = (sector + 1) % frame_divisions
                        a = inner_row[sector]
                        b = outer_ring[sector]
                        c = outer_ring[next_sector]
                        d = inner_row[next_sector]
                        triangles = _best_quad_triangles(a, b, c, d)
                        for triangle in triangles:
                            eid = add_shell_element(
                                fuselage_bulkhead_pid,
                                list(triangle),
                                "internal_fuselage_bulkhead",
                            )
                            support_element_ids.append(eid)

                stiffener_count = config.fuselage_bulkhead_radial_stiffener_count
                if stiffener_count:
                    stiffener_sectors = [
                        round(index * frame_divisions / stiffener_count) % frame_divisions
                        for index in range(stiffener_count)
                    ]
                    for sector in stiffener_sectors:
                        nodes = [center_node, *[ring[sector] for ring in radial_rows]]
                        for node_a, node_b in zip(nodes, nodes[1:]):
                            eid = add_element(
                                frame_pid,
                                node_a,
                                node_b,
                                "internal_fuselage_bulkhead_radial_stiffener",
                            )
                            if eid is not None:
                                support_element_ids.append(eid)
                for ring_fraction in config.fuselage_bulkhead_stiffener_ring_fractions:
                    ring_index = min(
                        range(len(radial_rows)),
                        key=lambda index: abs(
                            (index + 1) / config.fuselage_bulkhead_radial_divisions - ring_fraction
                        ),
                    )
                    ring = radial_rows[ring_index]
                    for sector, node_a in enumerate(ring):
                        eid = add_element(
                            frame_pid,
                            node_a,
                            ring[(sector + 1) % frame_divisions],
                            "internal_fuselage_bulkhead_ring_stiffener",
                        )
                        if eid is not None:
                            support_element_ids.append(eid)

        if config.tail_root_carrythrough_enabled and len(tail_root_rows_by_component) >= 2:
            assert tail_root_carrythrough_web_pid is not None
            assert tail_root_carrythrough_cap_pid is not None
            root_items = sorted(
                tail_root_rows_by_component.items(),
                key=lambda item: sum(
                    nodes[len(nodes) // 2].xyz[lateral_index] for nodes in item[1].values()
                ) / len(item[1]),
            )
            left_name, left_root = root_items[0]
            right_name, right_root = root_items[-1]
            common_spars = sorted(set(left_root) & set(right_root))
            if len(common_spars) < 2:
                raise ValueError("Tail-root carrythrough requires two common horizontal-tail spars.")
            front_fraction = common_spars[0]
            rear_fraction = common_spars[-1]
            transverse_divisions = config.tail_root_carrythrough_transverse_divisions
            carry_rows: list[dict[str, BeamNode]] = []
            for transverse_index in range(transverse_divisions + 1):
                ratio = transverse_index / transverse_divisions
                endpoint_component = (
                    left_name if transverse_index == 0
                    else right_name if transverse_index == transverse_divisions
                    else None
                )
                row: dict[str, BeamNode] = {}
                for spar_name, spar_fraction in (
                    ("front", front_fraction),
                    ("rear", rear_fraction),
                ):
                    left_column = left_root[spar_fraction]
                    right_column = right_root[spar_fraction]
                    for surface_name, node_index in (("lower", 0), ("upper", -1)):
                        if endpoint_component == left_name:
                            node = left_column[node_index]
                        elif endpoint_component == right_name:
                            node = right_column[node_index]
                        else:
                            node = add_uncoupled_node(
                                tuple(
                                    left_column[node_index].xyz[axis]
                                    + ratio
                                    * (
                                        right_column[node_index].xyz[axis]
                                        - left_column[node_index].xyz[axis]
                                    )
                                    for axis in range(3)
                                ),
                                "internal_horizontal_tail_root_carrythrough_grid",
                                transverse_index,
                                component_name,
                                project_to_envelope=False,
                            )
                        row[f"{spar_name}_{surface_name}"] = node

                carry_rows.append(row)
                beam_model.internal_structure_station_rows.append(
                    {
                        "structure_kind": "horizontal_tail_root_carrythrough",
                        "chain": f"{left_name}:{right_name}",
                        "station_index": transverse_index,
                        "station_name": (
                            "left_root" if transverse_index == 0
                            else "right_root" if transverse_index == transverse_divisions
                            else f"transverse_{transverse_index}"
                        ),
                        "transverse_fraction": ratio,
                        "front_lower_grid": row["front_lower"].nid,
                        "front_upper_grid": row["front_upper"].nid,
                        "middle_lower_grid": "",
                        "middle_upper_grid": "",
                        "rear_lower_grid": row["rear_lower"].nid,
                        "rear_upper_grid": row["rear_upper"].nid,
                        "cap_scale": config.tail_root_carrythrough_cap_scale,
                        "web_thickness": config.tail_root_carrythrough_web_thickness,
                    }
                )

            if not any(
                abs(
                    0.5
                    * (
                        row["front_lower"].xyz[lateral_index]
                        + row["rear_lower"].xyz[lateral_index]
                    )
                ) <= config.beam_attach_tolerance
                for row in carry_rows
            ):
                center_row: dict[str, BeamNode] = {}
                for spar_name, spar_fraction in (
                    ("front", front_fraction),
                    ("rear", rear_fraction),
                ):
                    left_column = left_root[spar_fraction]
                    right_column = right_root[spar_fraction]
                    for surface_name, node_index in (("lower", 0), ("upper", -1)):
                        center_row[f"{spar_name}_{surface_name}"] = add_uncoupled_node(
                            tuple(
                                0.5
                                * (
                                    left_column[node_index].xyz[axis]
                                    + right_column[node_index].xyz[axis]
                                )
                                for axis in range(3)
                            ),
                            "internal_horizontal_tail_root_carrythrough_grid",
                            transverse_divisions + 1,
                            component_name,
                            project_to_envelope=False,
                        )
                carry_rows.append(center_row)
                beam_model.internal_structure_station_rows.append(
                    {
                        "structure_kind": "horizontal_tail_root_carrythrough",
                        "chain": f"{left_name}:{right_name}",
                        "station_index": transverse_divisions + 1,
                        "station_name": "center_frame",
                        "transverse_fraction": 0.5,
                        "front_lower_grid": center_row["front_lower"].nid,
                        "front_upper_grid": center_row["front_upper"].nid,
                        "middle_lower_grid": "",
                        "middle_upper_grid": "",
                        "rear_lower_grid": center_row["rear_lower"].nid,
                        "rear_upper_grid": center_row["rear_upper"].nid,
                        "cap_scale": config.tail_root_carrythrough_cap_scale,
                        "web_thickness": config.tail_root_carrythrough_web_thickness,
                    }
                )
            carry_rows.sort(
                key=lambda row: 0.5
                * (
                    row["front_lower"].xyz[lateral_index]
                    + row["rear_lower"].xyz[lateral_index]
                )
            )

            for left_row, right_row in zip(carry_rows, carry_rows[1:]):
                for spar_name in ("front", "rear"):
                    add_element(
                        tail_root_carrythrough_cap_pid,
                        left_row[f"{spar_name}_lower"],
                        right_row[f"{spar_name}_lower"],
                        "internal_horizontal_tail_root_carrythrough_cap",
                    )
                    add_element(
                        tail_root_carrythrough_cap_pid,
                        left_row[f"{spar_name}_upper"],
                        right_row[f"{spar_name}_upper"],
                        "internal_horizontal_tail_root_carrythrough_cap",
                    )
                    for triangle in _best_quad_triangles(
                        left_row[f"{spar_name}_lower"],
                        right_row[f"{spar_name}_lower"],
                        right_row[f"{spar_name}_upper"],
                        left_row[f"{spar_name}_upper"],
                    ):
                        add_shell_element(
                            tail_root_carrythrough_web_pid,
                            list(triangle),
                            "internal_horizontal_tail_root_carrythrough_web",
                        )
                for surface_name in ("lower", "upper"):
                    for triangle in _best_quad_triangles(
                        left_row[f"front_{surface_name}"],
                        right_row[f"front_{surface_name}"],
                        right_row[f"rear_{surface_name}"],
                        left_row[f"rear_{surface_name}"],
                    ):
                        add_shell_element(
                            tail_root_carrythrough_web_pid,
                            list(triangle),
                            "internal_horizontal_tail_root_carrythrough_web",
                        )

            center_row = min(
                carry_rows,
                key=lambda row: abs(
                    0.5
                    * (
                        row["front_lower"].xyz[lateral_index]
                        + row["rear_lower"].xyz[lateral_index]
                    )
                ),
            )
            for surface_name in ("lower", "upper"):
                front_node = center_row[f"front_{surface_name}"]
                rear_node = center_row[f"rear_{surface_name}"]
                middle_node = add_uncoupled_node(
                    tuple(
                        0.5 * (front_node.xyz[axis] + rear_node.xyz[axis])
                        for axis in range(3)
                    ),
                    "internal_horizontal_tail_root_carrythrough_frame_grid",
                    0,
                    component_name,
                    project_to_envelope=False,
                )
                center_row[f"middle_{surface_name}"] = middle_node
                add_element(
                    tail_root_carrythrough_cap_pid,
                    front_node,
                    middle_node,
                    "internal_horizontal_tail_root_carrythrough_frame_tie",
                )
                add_element(
                    tail_root_carrythrough_cap_pid,
                    middle_node,
                    rear_node,
                    "internal_horizontal_tail_root_carrythrough_frame_tie",
                )
            center_summary = next(
                row
                for row in reversed(beam_model.internal_structure_station_rows)
                if row.get("structure_kind") == "horizontal_tail_root_carrythrough"
                and row.get("front_lower_grid") == center_row["front_lower"].nid
            )
            center_summary["middle_lower_grid"] = center_row["middle_lower"].nid
            center_summary["middle_upper_grid"] = center_row["middle_upper"].nid
            connection_specs = (
                ("front", center_row["front_lower"], center_row["front_upper"]),
                ("middle", center_row["middle_lower"], center_row["middle_upper"]),
                ("rear", center_row["rear_lower"], center_row["rear_upper"]),
            )
            for connection_name, lower_node, upper_node in connection_specs:
                target_longitudinal = 0.5 * (
                    lower_node.xyz[longitudinal_index] + upper_node.xyz[longitudinal_index]
                )
                frame_index = min(
                    range(len(frame_metadata)),
                    key=lambda index: abs(
                        frame_metadata[index]["longitudinal"] - target_longitudinal
                    ),
                )
                frame_candidates = frame_rows[frame_index]
                for surface_name, carry_node in (("lower", lower_node), ("upper", upper_node)):
                    nearest_frame_nodes = sorted(
                        frame_candidates,
                        key=lambda node: _distance_squared(node.xyz, carry_node.xyz),
                    )[: config.tail_root_carrythrough_frame_connection_count]
                    add_internal_support(
                        carry_node,
                        nearest_frame_nodes,
                        f"internal_horizontal_tail_root_carrythrough_{connection_name}_{surface_name}",
                    )
                    beam_model.internal_structure_station_rows.append(
                        {
                            "structure_kind": "horizontal_tail_root_load_path",
                            "chain": f"{left_name}:{right_name}",
                            "connection": f"{connection_name}_{surface_name}",
                            "carrythrough_grid": carry_node.nid,
                            "frame_station_index": frame_index,
                            "frame_longitudinal": frame_metadata[frame_index]["longitudinal"],
                            "frame_grid_ids": " ".join(
                                str(node.nid) for node in nearest_frame_nodes
                            ),
                            "status": "PASS",
                        }
                    )
        beam_model.fuselage_frame_nodes_by_component[component_name] = [
            [node.nid for node in row] for row in frame_rows
        ]
        beam_model.fuselage_frame_metadata_by_component[component_name] = frame_metadata
        beam_model.fuselage_support_element_ids_by_component[component_name] = support_element_ids

    from Nastran.fuselage_box import extend_fuselage_box, remove_aft_bulkhead
    from Nastran.central_box import clean_central_junctions, refine_tail_carrythrough

    refine_tail_carrythrough(beam_model, config, mesh)
    extend_fuselage_box(mesh, beam_model, config)
    remove_aft_bulkhead(beam_model, config)
    if config.fuselage_longitudinal_box_enabled:
        clean_central_junctions(beam_model, config=config)
    from Nastran.beam_shell_connections import configure_moment_connections

    generation_checks = {}
    if getattr(config, 'shell_wingbox_generation_enabled', False):
        from Nastran.shell_wingbox_generation import finish_shell_wingbox
        generation_checks = finish_shell_wingbox(mesh, beam_model, config)
    else:
        configure_moment_connections(mesh, beam_model, config)
    element_counts = dict(Counter(e.component_name for e in (
        beam_model.beam_elements + beam_model.internal_shell_elements
    )))
    node_counts = dict(Counter(n.component_name for n in beam_model.beam_nodes))
    node_by_id = {n.nid: n for n in beam_model.beam_nodes}
    internal_rbe3_count = sum(c.refgrid >= config.internal_structure_grid_id_offset
                              for c in beam_model.modal_rbe3_connections)
    internal_rbe2_count = sum(c.independent_nid >= config.internal_structure_grid_id_offset
                              for c in beam_model.modal_rbe2_connections)
    beam_model.internal_structure_summary = {
        **generation_checks,
        "nodes": sum(n.nid >= config.internal_structure_grid_id_offset for n in beam_model.beam_nodes),
        "elements": sum(e.eid >= config.internal_structure_element_id_offset
                        for e in beam_model.beam_elements + beam_model.internal_shell_elements),
        "rbe3_connections": internal_rbe3_count,
        "rbe2_connections": internal_rbe2_count,
        "connections": internal_rbe3_count + internal_rbe2_count,
        "properties": len(beam_model.beam_properties) + len(beam_model.internal_shell_properties),
        "fuselage_frame_stations": len(config.fuselage_frame_x_fractions),
        "fuselage_longeron_count": len(config.fuselage_longeron_angles_deg),
        "fuselage_frame_nodes": sum(
            len(row)
            for rows in beam_model.fuselage_frame_nodes_by_component.values()
            for row in rows
        ),
        "fuselage_bulkhead_count": len({
            round(node_by_id[e.node_ids[0]].xyz[_aircraft_axis_indices(config)[0]], 7)
            for e in beam_model.internal_shell_elements if e.component_name == 'internal_fuselage_bulkhead'
        }),
        "elements_internal_wing_rib_stiffener": element_counts.get(
            "internal_wing_rib_stiffener", 0
        ),
        **{f"nodes_{name}": count for name, count in sorted(node_counts.items())},
        **{f"elements_{name}": count for name, count in sorted(element_counts.items())},
    }
    return beam_model


def write_internal_structure_summary_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "count"])
        for key, value in beam_model.internal_structure_summary.items():
            writer.writerow([key, value])
    return result_path(path)


def write_wing_skeleton_summary_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "chain",
        "station_index",
        "station_name",
        "fixed_component",
        "morph_component",
        "x_le",
        "x_te",
        "lateral",
        "vertical",
        "front_grid",
        "rear_grid",
        "front_lower_grid",
        "front_upper_grid",
        "rear_lower_grid",
        "rear_upper_grid",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in beam_model.internal_structure_station_rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return result_path(path)


def write_control_surface_box_summary_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    rows = [
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") == "control_surface_box"
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "component",
        "station_index",
        "station_name",
        "x_le",
        "x_te",
        "lateral",
        "vertical",
        "front_lower_grid",
        "front_upper_grid",
        "rear_lower_grid",
        "rear_upper_grid",
        "front_spar_fraction",
        "rear_spar_fraction",
        "interval_count",
        "geometry_method",
        "boundary_fit_error",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "component": row["chain"],
                    **{field: row.get(field, "") for field in fieldnames if field != "component"},
                }
            )
    return result_path(path)


def write_tail_box_summary_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    rows = [
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") == "horizontal_tail_box"
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "component",
        "station_index",
        "station_name",
        "x_le",
        "x_te",
        "lateral",
        "vertical",
        "front_lower_grid",
        "front_upper_grid",
        "rear_lower_grid",
        "rear_upper_grid",
        "front_spar_fraction",
        "rear_spar_fraction",
        "interval_count",
        "geometry_method",
        "boundary_fit_error",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "component": row["chain"],
                    **{field: row.get(field, "") for field in fieldnames if field != "component"},
                }
            )
    return result_path(path)


def write_tail_root_carrythrough_summary_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    rows = sorted([
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") == "horizontal_tail_root_carrythrough"
    ], key=lambda row: float(row.get("transverse_fraction", 0.0)))
    cap_count = sum(
        element.component_name == "internal_horizontal_tail_root_carrythrough_cap"
        for element in beam_model.beam_elements
    )
    web_count = sum(
        element.component_name == "internal_horizontal_tail_root_carrythrough_web"
        for element in beam_model.internal_shell_elements
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "station_index",
        "station_name",
        "transverse_fraction",
        "front_lower_grid",
        "front_upper_grid",
        "middle_lower_grid",
        "middle_upper_grid",
        "rear_lower_grid",
        "rear_upper_grid",
        "cap_scale",
        "web_thickness",
        "total_cap_elements",
        "total_web_elements",
        "status",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **{field: row.get(field, "") for field in fieldnames},
                "total_cap_elements": cap_count,
                "total_web_elements": web_count,
                "status": "PASS" if cap_count > 0 and web_count > 0 else "FAIL",
            })
    return result_path(path)


def write_tail_root_load_path_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    load_rows = [
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") == "horizontal_tail_root_load_path"
    ]
    adjacency: dict[int, set[int]] = {}

    def connect(node_ids: list[int]) -> None:
        for node_id in node_ids:
            adjacency.setdefault(node_id, set()).update(
                other for other in node_ids if other != node_id
            )

    for element in beam_model.beam_elements:
        connect([element.ga, element.gb])
    for element in beam_model.internal_shell_elements:
        connect(list(element.node_ids))
    for connection in beam_model.modal_rbe3_connections:
        connect([connection.refgrid, *connection.independent_nids])

    carry_rows = sorted([
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") == "horizontal_tail_root_carrythrough"
    ], key=lambda row: float(row.get("transverse_fraction", 0.0)))
    left_root = carry_rows[0]["front_lower_grid"] if carry_rows else None
    right_root = carry_rows[-1]["front_lower_grid"] if carry_rows else None

    def connected(start: int | None, targets: set[int]) -> bool:
        if start is None or not targets:
            return False
        visited = {start}
        pending = [start]
        while pending:
            current = pending.pop()
            if current in targets:
                return True
            for neighbor in adjacency.get(current, set()) - visited:
                visited.add(neighbor)
                pending.append(neighbor)
        return False

    rows: list[dict[str, object]] = []
    for row in load_rows:
        frame_ids = {
            int(value) for value in str(row.get("frame_grid_ids", "")).split() if value
        }
        path_ok = connected(int(row["carrythrough_grid"]), frame_ids)
        rows.append({
            **row,
            "left_to_right_connected": connected(left_root, {right_root}) if right_root else False,
            "carrythrough_to_frame_connected": path_ok,
            "status": "PASS" if path_ok and connected(left_root, {right_root}) else "FAIL",
        })
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["connection", "status"]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_surface_box_geometry_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    rows = [
        row
        for row in beam_model.internal_structure_station_rows
        if row.get("structure_kind") in {
            "wing_box",
            "control_surface_box",
            "horizontal_tail_box",
        }
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "structure_kind",
        "component",
        "station_index",
        "station_name",
        "lateral",
        "zone_le",
        "zone_te",
        "local_chord",
        "front_spar_fraction",
        "rear_spar_fraction",
        "front_edge_distance",
        "rear_edge_distance",
        "interval_count",
        "geometry_method",
        "boundary_fit_error",
        "status",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            chord = float(row["x_te"]) - float(row["x_le"])
            front_fraction = float(row.get("front_spar_fraction", 0.0))
            rear_fraction = float(row.get("rear_spar_fraction", 1.0))
            fit_error = float(row.get("boundary_fit_error", 0.0))
            writer.writerow(
                {
                    "structure_kind": row["structure_kind"],
                    "component": row["chain"],
                    "station_index": row["station_index"],
                    "station_name": row["station_name"],
                    "lateral": row["lateral"],
                    "zone_le": row["x_le"],
                    "zone_te": row["x_te"],
                    "local_chord": chord,
                    "front_spar_fraction": front_fraction,
                    "rear_spar_fraction": rear_fraction,
                    "front_edge_distance": front_fraction * chord,
                    "rear_edge_distance": (1.0 - rear_fraction) * chord,
                    "interval_count": row.get("interval_count", 1),
                    "geometry_method": row.get("geometry_method", "section_band"),
                    "boundary_fit_error": fit_error,
                    "status": "PASS" if fit_error <= 1.0e-12 else "WARN",
                }
            )
    return result_path(path)
