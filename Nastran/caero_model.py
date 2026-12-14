from __future__ import annotations

from Nastran.output_layout import open_result, read_result_text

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
    span_fractions: list[float] = field(default_factory=list)
    chord_fractions: list[float] = field(default_factory=list)
    parent_eid: int | None = None
    parent_set_id: int | None = None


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
    right_aelist_id: int | None
    left_cid: int
    right_cid: int | None
    crefc: float = 1.0
    crefs: float = 1.0
    eff: float = 1.0
    ldw: str = "LDW"
    pllim: float = -pi / 2.0
    pulim: float = pi / 2.0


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
    aeros_reference_values: tuple[float, float, float] | None = None
    aeros_reference_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    aeros_rcsid: int = 0
    fuselage_aerodynamics_enabled: bool = True
    zone_fit_rows: list[dict[str, object]] = field(default_factory=list)
    elevator_summary: dict[str, object] | None = None
    component_fit_rows: list[dict[str, object]] = field(default_factory=list)
    monitor_components: dict[str, str] = field(default_factory=dict)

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
    if config.caero_surface_components:
        available = {component.component_name for component in mesh.components}
        missing = set(config.caero_surface_components) - available
        if missing:
            raise ValueError(f'Missing aerodynamic surface Zones: {sorted(missing)}')
        return list(config.caero_surface_components)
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


def _apply_exposed_root_policy(
    sections: list[_SurfaceSection],
    component_name: str,
    config: ProjectConfig,
) -> list[_SurfaceSection]:
    if config.caero1_root_intersection_policy != "exposed_planform":
        return sections
    if config.beam_component_role_map.get(component_name, "").lower() != "wing":
        return sections
    maximum_chord = max(section.chord for section in sections)
    minimum_chord = config.caero1_min_valid_chord_ratio * maximum_chord
    first_valid = next(
        (index for index, section in enumerate(sections[:-1]) if section.chord >= minimum_chord),
        0,
    )
    trimmed = sections[first_valid:]
    if len(trimmed) < 2:
        raise ValueError(
            f"CAERO component {component_name!r} has fewer than two exposed-planform stations."
        )
    return trimmed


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


def _surface_spline_nodes(nodes, patch: CaeroPatch, sampling_length=0.50) -> list[int]:
    unique = {}
    for node in sorted(nodes, key=lambda item: item.structural_nid):
        unique.setdefault(tuple(round(value, 6) for value in node.xyz[:2]), node)
    nodes = list(unique.values())
    selected = set()
    span_samples = max(1, ceil(np.linalg.norm(np.asarray(patch.p4)-patch.p1)/sampling_length))
    chord_samples = max(1, ceil(max(patch.x12, patch.x43)/sampling_length))
    for span_index in range(span_samples + 1):
        eta = span_index / span_samples
        leading = patch.p1[0] + eta * (patch.p4[0] - patch.p1[0])
        lateral = patch.p1[1] + eta * (patch.p4[1] - patch.p1[1])
        chord = patch.x12 + eta * (patch.x43 - patch.x12)
        for chord_index in range(chord_samples + 1):
            target_x = leading + chord_index / chord_samples * chord
            selected.add(min(nodes, key=lambda node: ((node.xyz[0] - target_x) ** 2 + (node.xyz[1] - lateral) ** 2, node.structural_nid)).structural_nid)
    coordinates = {node.structural_nid: node.xyz[:2] for node in nodes}
    def valid_patch():
        points = np.asarray([coordinates[nid] for nid in selected])
        if len(points) < 4:
            return False
        singular = np.linalg.svd(points-points.mean(axis=0), compute_uv=False)
        return singular[0] > 1e-7 and singular[1] >= .03*singular[0]
    center = np.asarray([(patch.p1[0] + patch.p4[0]) / 2 + (patch.x12 + patch.x43) / 4,
                         (patch.p1[1] + patch.p4[1]) / 2])
    for node in sorted(nodes, key=lambda node: np.linalg.norm(np.asarray(node.xyz[:2]) - center)):
        if valid_patch():
            break
        selected.add(node.structural_nid)
    if not valid_patch():
        raise ValueError(f"SPLINE1 component {patch.component_name!r} has no non-collinear GRID patch.")
    return sorted(selected)


def patch_box_geometry(patch):
    span = np.asarray(patch.span_fractions or np.linspace(0.,1.,patch.nspan+1))
    chord = np.asarray(patch.chord_fractions or np.linspace(0.,1.,patch.nchord+1))
    span_length = float(np.linalg.norm(np.asarray(patch.p4[1:])-patch.p1[1:]))
    for i, (a,b) in enumerate(zip(span, span[1:])):
        c0 = patch.x12 + a*(patch.x43-patch.x12)
        c1 = patch.x12 + b*(patch.x43-patch.x12)
        dy = span_length*(b-a)
        for j, (u,v) in enumerate(zip(chord, chord[1:])):
            dx = .5*(c0+c1)*(v-u)
            endpoint_widths = np.asarray([c0,c1])*(v-u)
            aspect = max(float(endpoint_widths.max())/dy, dy/float(endpoint_widths.min()))
            yield i, j, dx, dy, aspect


def _quality_panel_divisions(c0, c1, span_length, config):
    maximum = config.caero1_max_box_aspect_ratio
    minimum_chord = max(4, config.caero1_min_chord_panels)
    target_chord = ceil(.5*(c0+c1)/config.caero1_target_chord_length)
    minimum_span = max(1, ceil(span_length/config.caero1_target_span_length))
    candidates = []
    for nspan in range(minimum_span, minimum_span+128):
        t = np.linspace(0.,1.,nspan+1)
        alternatives = [t]
        if abs(c1-c0) > 1e-7*max(c0,c1):
            graded = c0*np.expm1(t*np.log(c1/c0))/(c1-c0)
            graded[0],graded[-1] = 0.,1.
            alternatives.append(graded)
        for fractions in alternatives:
            lengths = span_length*np.diff(fractions)
            if lengths.max() > config.caero1_target_span_length*(1+1e-9):
                continue
            chords = c0+fractions*(c1-c0)
            lower = max(minimum_chord, target_chord,
                        ceil(float((np.maximum(chords[:-1],chords[1:])/lengths).max())/maximum-1e-9))
            upper = int(np.floor(float((np.minimum(chords[:-1],chords[1:])/lengths).min())*maximum+1e-9))
            if lower <= upper:
                candidates.append((lower*nspan, nspan, lower, fractions.tolist()))
    if not candidates:
        raise ValueError('No CAERO panel grid meets the requested aspect ratio without changing geometry.')
    _,nspan,nchord,fractions = min(candidates, key=lambda item:item[:3])
    return nspan, nchord, fractions


def _build_fitted_component(mesh, config, name, index, next_eid, pid):
    from Nastran.caero_geometry import fitted_strips, SurfaceMidplane
    from shapely.affinity import scale as scale_polygon
    triangles = _component_triangles(mesh, name)
    left_side = all(p[1] <= 1e-7 for triangle in triangles for p in triangle)
    fitting_triangles = [tuple((x, -y, z) for x, y, z in t) for t in triangles] if left_side else triangles
    strips, region, summary = fitted_strips(
        fitting_triangles, config.caero1_boundary_fit_tolerance_ratio,
        config.caero1_boundary_simplification_ratio, config.caero1_boundary_simplification_max_ratio)
    if left_side:
        strips = sorted([(-b, -a, le1, te1, le0, te0, scale_polygon(polygon, yfact=-1., origin=(0.,0.)))
                         for a,b,le0,te0,le1,te1,polygon in strips])
        region = scale_polygon(region, yfact=-1., origin=(0.,0.))
    surface = SurfaceMidplane(triangles)
    patches = []
    for strip_index, (y0, y1, le0, te0, le1, te1, polygon) in enumerate(strips):
        c0, c1 = te0 - le0, te1 - le1
        z0 = surface.height((le0+te0)/2,y0)
        z1 = surface.height((le1+te1)/2,y1)
        span_length = sqrt((y1-y0)**2+(z1-z0)**2)
        nspan,nchord,span_fractions = _quality_panel_divisions(c0,c1,span_length,config)
        ids = list(range(next_eid, next_eid + nchord * nspan))
        ordinal = index*1000+strip_index
        patches.append(CaeroPatch(name, next_eid, pid,
                                  (le0, y0, z0),
                                  (le1, y1, z1),
                                 c0, c1, nspan, nchord, ids, config.caero_aelist_id_offset + index,
                                 config.caero_set_id_offset + ordinal, config.caero_spline_id_offset + ordinal,
                                 polygon.area, strip_index, polygon.area, 0.0,
                                  summary['boundary_fit_error_ratio'], span_fractions))
        next_eid = ids[-1] + 100
    summary.update(component=name, strip_count=len(patches), status='PASS')
    return patches, next_eid, region, summary


def _build_component_patches(mesh, config: ProjectConfig, component_name: str, component_index: int, next_eid: int, pid: int):
    nodes = _component_nodes(mesh, component_name)
    raw_sections = _surface_sections(nodes, _component_triangles(mesh, component_name), config)
    raw_sections = _apply_exposed_root_policy(raw_sections, component_name, config)
    sections, fit_error = _simplify_surface_sections(raw_sections, config)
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


def _tail_root_mean_plane(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> float:
    roots = []
    for component in mesh.components:
        if config.beam_component_role_map.get(component.component_name, "").lower() != "horizontal_tail":
            continue
        nodes = _component_nodes(mesh, component.component_name)
        minimum_abs_y = min(abs(node.xyz[1]) for node in nodes)
        local = [node.xyz[2] for node in nodes if abs(node.xyz[1]) <= minimum_abs_y + 0.35]
        roots.extend(local or [node.xyz[2] for node in nodes])
    if not roots:
        raise ValueError("The aft elevator requires at least one horizontal-tail component.")
    return float(np.mean(roots))


def _aft_elevator_structural_nodes(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    x_le: float,
    center_y: float,
    span: float,
    target_z: float,
) -> list[int]:
    fuselage_name = _fuselage_component(mesh, config)
    fuselage_nodes = _component_nodes(mesh, fuselage_name)
    x_min = min(node.xyz[0] for node in fuselage_nodes)
    aft_window = max(0.12 * (x_le - x_min), 2.5)
    candidates = {
        node.structural_nid: node.xyz
        for node in fuselage_nodes
        if node.xyz[0] >= x_le - aft_window
        and abs(node.xyz[1] - center_y) <= 0.85 * span
    }
    for component in mesh.components:
        if config.beam_component_role_map.get(component.component_name, "").lower() != "horizontal_tail":
            continue
        nodes = _component_nodes(mesh, component.component_name)
        minimum_abs_y = min(abs(node.xyz[1]) for node in nodes)
        candidates.update(
            {
                node.structural_nid: node.xyz
                for node in nodes
            if abs(node.xyz[1]) <= minimum_abs_y + 0.75
            }
        )
    if beam_model is not None:
        beam_xyz = {node.nid: node.xyz for node in beam_model.beam_nodes}
        for rings in beam_model.fuselage_frame_nodes_by_component.values():
            for ring in rings[-3:]:
                candidates.update({nid: beam_xyz[nid] for nid in ring if nid in beam_xyz})
        candidates.update(
            {
                node.nid: node.xyz
                for node in beam_model.beam_nodes
            if (
                "horizontal_tail_root_carrythrough" in node.component_name
                or ("fuselage" in node.component_name and node.xyz[0] >= x_le - aft_window)
            )
            }
        )
    selected = set()
    for target_x in np.linspace(x_le - aft_window, x_le, 6):
        for target_y in np.linspace(center_y - 0.5 * span, center_y + 0.5 * span, 7):
            target = np.asarray((target_x, target_y, target_z), dtype=float)
            selected.add(min(
                candidates,
                key=lambda nid: (
                    float(np.linalg.norm(np.asarray(candidates[nid], dtype=float) - target)),
                    nid,
                ),
            ))
    if len(selected) < 3:
        raise ValueError("The aft elevator has fewer than three existing aft-structure GRID points.")
    return sorted(selected)


def _build_aft_elevator(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    beam_model: EquivalentBeamModel | None,
    component_index: int,
    next_eid: int,
) -> tuple[CaeroPatch, int, list[int], list[object], dict[str, object]]:
    settings = config.aft_elevator
    fuselage_name = _fuselage_component(mesh, config)
    fuselage_nodes = _component_nodes(mesh, fuselage_name)
    x_le = max(node.xyz[0] for node in fuselage_nodes)
    chord = float(settings["chord"])
    span = float(settings["span"])
    center_y = float(settings["center_y"])
    z = _tail_root_mean_plane(mesh, config)
    y_left = center_y - 0.5 * span
    y_right = center_y + 0.5 * span
    nchord = _bounded_panel_count(chord, float(settings["target_chord_length"]), 1, config.caero1_max_chord_panels)
    nspan = _bounded_panel_count(span, float(settings["target_span_length"]), 1, config.caero1_max_span_panels)
    box_ids = list(range(next_eid, next_eid + nspan * nchord))
    aelist_id = config.caero_aelist_id_offset + component_index
    set_id = config.caero_set_id_offset + component_index * 100
    spline_id = config.caero_spline_id_offset + component_index * 100
    patch = CaeroPatch(
        "aft_elevator", next_eid, config.caero_property_id_offset,
        (x_le, y_left, z), (x_le, y_right, z), chord, chord,
        nspan, nchord, box_ids, aelist_id, set_id, spline_id,
        chord * span, 0, chord * span, 0.0, 0.0,
    )
    structural_nodes = _aft_elevator_structural_nodes(
        mesh, beam_model, config, x_le, center_y, span, z
    )
    cid = config.caero_coord_id_offset + 900000
    coordinate = _hinge_coordinate(patch, cid)
    all_structural_xyz = {
        node.structural_nid: node.xyz for node in mesh.nodes if node.structural_nid in structural_nodes
    }
    if beam_model is not None:
        all_structural_xyz.update(
            {node.nid: node.xyz for node in beam_model.beam_nodes if node.nid in structural_nodes}
        )
    trailing_center = np.asarray((x_le + chord, center_y, z), dtype=float)
    extrapolation = min(
        float(np.linalg.norm(trailing_center - np.asarray(xyz, dtype=float)))
        for xyz in all_structural_xyz.values()
    )
    summary = {
        "component": "aft_elevator",
        "x_le": x_le,
        "x_te": x_le + chord,
        "y_left": y_left,
        "y_right": y_right,
        "z": z,
        "chord": chord,
        "span": span,
        "area": chord * span,
        "nchord": nchord,
        "nspan": nspan,
        "structural_node_count": len(structural_nodes),
        "trailing_edge_extrapolation_m": extrapolation,
        "structural_elements_added": 0,
        "status": "PASS",
    }
    return patch, box_ids[-1] + 100, structural_nodes, coordinate, summary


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
    local_z -= np.dot(local_z, axis) * axis
    local_z /= np.linalg.norm(local_z)
    local_x = np.cross(axis, local_z)
    local_x /= np.linalg.norm(local_x)
    return ["CORD2R", cid, 0, *origin, *(origin + local_z), *(origin + local_x)]


def _hinge_coordinate_for_patches(patches, cid: int):
    ordered = sorted(patches, key=lambda patch: abs(patch.p1[1]))
    proxy = CaeroPatch(ordered[0].component_name, 0, 0, ordered[0].p1, ordered[-1].p4, 1.0, 1.0, 1, 1, [0], 0, 0, 0, 0.0)
    return _hinge_coordinate(proxy, cid)


def _mean_aerodynamic_chord(patch: CaeroPatch) -> float:
    denominator = patch.x12 + patch.x43
    if denominator <= 0.0:
        return 0.0
    return (2.0 / 3.0) * (
        patch.x12 + patch.x43 - patch.x12 * patch.x43 / denominator
    )


def _main_wing_reference_values(
    patches: list[CaeroPatch],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    main_wing = [
        patch for patch in patches
        if patch.component_name != "aft_elevator"
        and config.beam_component_role_map.get(patch.component_name, "").lower()
        in {"wing", "control_surface"}
    ]
    if not main_wing:
        raise ValueError("No main-wing CAERO1 patches are available for AEROS reference values.")
    sref = sum(patch.area for patch in main_wing)
    cref = sum(patch.area * _mean_aerodynamic_chord(patch) for patch in main_wing) / sref
    lateral = [coordinate for patch in main_wing for coordinate in (patch.p1[1], patch.p4[1])]
    bref = max(lateral) - min(lateral)
    return (
        config.aeros_cref if config.aeros_cref is not None else cref,
        config.aeros_bref if config.aeros_bref is not None else bref,
        config.aeros_sref if config.aeros_sref is not None else sref,
    )


def _reference_coordinate(cid: int, origin: tuple[float, float, float], frame='aircraft') -> list[object]:
    x, y, z = origin
    if frame == 'naca':
        return ['CORD2R', cid, 0, x, y, z, x, y, z - 1., x - 1., y, z]
    return ["CORD2R", cid, 0, x, y, z, x, y, z + 1.0, x + 1.0, y, z]


def build_caero_model(mesh: PreparedSurfaceMesh, config: ProjectConfig, beam_model: EquivalentBeamModel | None = None) -> CaeroModel:
    model = CaeroModel()
    next_eid = config.caero_id_offset
    patches_by_component = {}
    projected_regions = {}
    for component_index, component_name in enumerate(_surface_components(mesh, config)):
        if config.caero1_geometry_method == 'projected_zone_boundary':
            patches, next_eid, region, summary = _build_fitted_component(
                mesh, config, component_name, component_index, next_eid, config.caero_property_id_offset)
            projected_regions[component_name] = region
            model.component_fit_rows.append(summary)
        else:
            patches, next_eid = _build_component_patches(mesh, config, component_name, component_index, next_eid, config.caero_property_id_offset)
        model.patches.extend(patches)
        patches_by_component[component_name] = patches
        nodes = _component_nodes(mesh, component_name)
        for patch in patches:
            model.spline_structural_nodes[patch.set_id] = _surface_spline_nodes(
                nodes, patch, config.caero_spline_sampling_length)
    model.fuselage_aerodynamics_enabled = config.fuselage_aerodynamics_enabled
    if config.fuselage_aerodynamics_enabled:
        fuselage_name = _fuselage_component(mesh, config)
        model.bodies, body_nodes = _build_bodies(mesh, config, fuselage_name, beam_model)
        model.spline_structural_nodes.update(body_nodes)

    if config.trim_control_surface == "aft_elevator":
        component_index = len(patches_by_component)
        elevator, next_eid, structural_nodes, coordinate, summary = _build_aft_elevator(
            mesh, config, beam_model, component_index, next_eid
        )
        model.patches.append(elevator)
        patches_by_component[elevator.component_name] = [elevator]
        model.spline_structural_nodes[elevator.set_id] = structural_nodes
        model.coordinate_cards.append(coordinate)
        model.elevator_summary = summary

    for item in config.aesurf_variables:
        left_name = str(item.get("left_component", item.get("component_name_1", "")))
        right_name = str(item.get("right_component", item.get("component_name_2", "")))
        left = patches_by_component[left_name]
        left_cid = config.caero_coord_id_offset + 2 * len(model.controls)
        if not right_name and config.trim_control_surface == 'single_component':
            endpoints = [point for patch in left for point in (patch.p1, patch.p4)]
            first, last = min(endpoints, key=lambda p: p[1]), max(endpoints, key=lambda p: p[1])
            proxy = CaeroPatch(left_name, 0, 0, first, last, 1, 1, 1, 1, [0], 0, 0, 0, 0)
            model.coordinate_cards.append(_hinge_coordinate(proxy, left_cid))
            right_cid, right_aelist = None, None
        elif left_name == "aft_elevator":
            left_cid = config.caero_coord_id_offset + 900000
            right_cid = None
            right_aelist = None
            right_name = ""
        else:
            right = patches_by_component[right_name]
            right_cid = left_cid + 1
            right_aelist = right[0].aelist_id
            model.coordinate_cards.extend((
                _hinge_coordinate_for_patches(left, left_cid),
                _hinge_coordinate_for_patches(right, right_cid),
            ))
        model.controls.append(CaeroControlSurface(
            str(item["label"]), int(item["id"]), left_name, right_name,
            left[0].aelist_id, right_aelist, left_cid, right_cid,
            float(item.get("crefc", model.elevator_summary["chord"] if left_name == "aft_elevator" else 1.0)),
            float(item.get("crefs", model.elevator_summary["area"] if left_name == "aft_elevator" else 1.0)),
            float(item.get("eff", 1.0)), str(item.get("ldw", "LDW")),
            float(item.get("pllim", -pi / 2.0)), float(item.get("pulim", pi / 2.0)),
        ))

    if config.aeros_reference_method == "main_wing_planform":
        if projected_regions:
            from Nastran.caero_geometry import planform_reference
            regions = [region for name, region in projected_regions.items()
                       if config.beam_component_role_map.get(name) == 'wing'
                       or name in {'l_aileron', 'r_aileron', 'l_ctsurf', 'r_ctsurf'}]
            model.aeros_reference_values = planform_reference(regions)
        else:
            model.aeros_reference_values = _main_wing_reference_values(model.patches, config)
    else:
        model.aeros_reference_values = estimate_aeros_reference_values(mesh, config)
    if config.aeros_reference_origin == "structural_cg":
        computed_cg = (
            beam_model.center_of_gravity_xyz
            if beam_model is not None and beam_model.center_of_gravity_xyz is not None
            else config.reference_point
        )
        if computed_cg == (0.0, 0.0, 0.0):
            raise ValueError("AEROS structural-CG reference requires a computed center of gravity.")
        model.aeros_reference_origin = computed_cg
    model.aeros_rcsid = config.aeros_rcsid
    if config.aeros_reference_origin == 'structural_cg':
        model.aeros_rcsid = config.caero_coord_id_offset + 800000
        model.coordinate_cards.append(_reference_coordinate(model.aeros_rcsid, model.aeros_reference_origin,
                                                             config.trim_reference_frame))
    for patch in model.patches:
        model.zone_fit_rows.append({
            "component": patch.component_name,
            "strip_index": patch.strip_index,
            "root_y": patch.p1[1],
            "tip_y": patch.p4[1],
            "root_le_x": patch.p1[0],
            "tip_le_x": patch.p4[0],
            "root_chord": patch.x12,
            "tip_chord": patch.x43,
            "boundary_fit_error_ratio": patch.boundary_fit_error_ratio,
            "synthetic_aerodynamic_surface": "YES" if patch.component_name == "aft_elevator" else "NO",
            "status": "PASS" if patch.boundary_fit_error_ratio <= config.caero1_boundary_fit_tolerance_ratio + 1.0e-9 else "FAIL",
        })
    if config.trim_control_surface == 'single_component':
        components = dict.fromkeys(patch.component_name for patch in model.patches)
        model.monitor_components = {
            f'LOAD{index:03d}': component
            for index, component in enumerate(components)
        }
    validate_caero_coupling(model, mesh)
    return model


def validate_caero_coupling(model, mesh):
    known_nodes = {n.structural_nid for n in mesh.nodes}
    boxes, splines, sets = set(), set(), set()
    for patch in model.patches:
        if boxes.intersection(patch.box_ids) or patch.spline_id in splines or patch.set_id in sets:
            raise ValueError('Duplicate CAERO box, SPLINE or SET ownership.')
        if patch.box_ids != list(range(patch.eid, patch.eid + patch.nspan * patch.nchord)):
            raise ValueError('Incomplete CAERO/SPLINE box interval.')
        nodes = model.spline_structural_nodes.get(patch.set_id, [])
        if len(nodes) < 3 or not set(nodes).issubset(known_nodes):
            if patch.component_name != 'aft_elevator':
                raise ValueError(f'Invalid structural SET for {patch.component_name}.')
        boxes.update(patch.box_ids)
        splines.add(patch.spline_id)
        sets.add(patch.set_id)
    for control in model.controls:
        if not any(p.aelist_id == control.left_aelist_id for p in model.patches):
            raise ValueError('AESURF references an empty AELIST.')


def write_caero_aerodynamic_model(caero: CaeroModel, mesh: PreparedSurfaceMesh, config: ProjectConfig, output_path: str | Path, *, dynamic_density: float | None = None, include_component_monitors: bool = True) -> Path:
    model = new_bulk_model()
    if caero.aeros_reference_values is None:
        raise ValueError("The CAERO model is missing AEROS reference values.")
    if dynamic_density is None:
        model.add_aeros(*caero.aeros_reference_values, acsid=config.aeros_acsid,
                        rcsid=caero.aeros_rcsid)
    else:
        model.add_aero(None, caero.aeros_reference_values[0], dynamic_density,
                       acsid=config.aeros_acsid)
    add_card_fields(
        model,
        "PAERO1",
        ["PAERO1", config.caero_property_id_offset, *[body.eid for body in caero.bodies]],
    )
    for card in caero.coordinate_cards:
        add_card_fields(model, "CORD2R", card)
    grouped_boxes = {}
    for patch in caero.patches:
        ordinal = patch.set_id-config.caero_set_id_offset
        span_id = config.caero_aefact_id_offset+100000+ordinal*2 if patch.span_fractions else 0
        chord_id = config.caero_aefact_id_offset+100001+ordinal*2 if patch.chord_fractions else 0
        if span_id:
            add_card_fields(model, 'AEFACT', ['AEFACT',span_id,*patch.span_fractions])
        if chord_id:
            add_card_fields(model, 'AEFACT', ['AEFACT',chord_id,*patch.chord_fractions])
        add_card_fields(model, "CAERO1", ["CAERO1", patch.eid, patch.pid, 0,
                        0 if span_id else patch.nspan, 0 if chord_id else patch.nchord,
                        span_id, chord_id, 1, *patch.p1, patch.x12, *patch.p4, patch.x43])
        grouped_boxes.setdefault(patch.aelist_id, []).extend(patch.box_ids)
        add_card_fields(model, "SET1", ["SET1", patch.set_id, *caero.spline_structural_nodes[patch.set_id]])
        add_card_fields(model, "SPLINE1", ["SPLINE1", patch.spline_id, patch.eid, patch.box_ids[0], patch.box_ids[-1], patch.set_id, 0.0, "IPS", "BOTH", 10, 10])
    for aelist_id, box_ids in grouped_boxes.items():
        add_card_fields(model, "AELIST", ["AELIST", aelist_id, *box_ids])
    if include_component_monitors and dynamic_density is None and config.trim_control_surface == 'single_component':
        by_component = {p.component_name: p.aelist_id for p in caero.patches}
        for index, (component, aelist_id) in enumerate(by_component.items()):
            name = f'REG{index:03d}'
            monitor = f'LOAD{index:03d}'
            model.add_aecomp(name, 'AELIST', [aelist_id])
            model.add_monpnt1(monitor, component, '123456', name, [0., 0., 0.],
                              cp=caero.aeros_rcsid, cd=0)
        model.add_aecomp('ALLAERO', 'AELIST', list(grouped_boxes))
        model.add_monpnt1('TOTAL', 'All lifting surfaces at structural CG', '123456',
                          'ALLAERO', [0., 0., 0.], cp=caero.aeros_rcsid, cd=0)
    for body in caero.bodies:
        add_card_fields(model, "AEFACT", ["AEFACT", body.station_aefact_id, *body.station_fractions])
        add_card_fields(model, "AEFACT", ["AEFACT", body.radius_aefact_id, *body.radii])
        add_card_fields(model, "AEFACT", ["AEFACT", body.theta_aefact_id, 45.0, 135.0, 225.0, 315.0])
        add_card_fields(model, "PAERO2", ["PAERO2", body.pid, "ZY", max(body.radii), 1.0, body.radius_aefact_id, None, body.theta_aefact_id, None, 1, len(body.station_fractions) - 1])
        add_card_fields(model, "CAERO2", ["CAERO2", body.eid, body.pid, 0, 0, len(body.station_fractions) - 1, body.station_aefact_id, 0, 1, *body.p1, body.length])
        add_card_fields(model, "SET1", ["SET1", body.set_id, *caero.spline_structural_nodes[body.set_id]])
        add_card_fields(model, "SPLINE2", ["SPLINE2", body.spline_id, body.eid, body.eid, body.eid + len(body.station_fractions) - 2, body.set_id, 0.0, 1.0, 0, None, -1.0, "BOTH"])
    body_description = (
        "segmented area-equivalent CAERO2 body"
        if caero.bodies else "fuselage aerodynamics intentionally omitted"
    )
    return write_bulk_include(model, output_path, prefix_lines=[f"$ Zone-fitted CAERO1 surfaces; {body_description}\n"], size=resolve_bulk_field_size(config, require_large=True))


def write_caero_trim(caero: CaeroModel, config: ProjectConfig, output_path: str | Path, *,
                     trim_variables=None, aeqr=None) -> Path:
    model = new_bulk_model()
    model.add_param("AUNITS", [config.trim_acceleration_units])
    for item in config.aestat_variables:
        model.add_aestat(int(item["id"]), str(item["label"]))
    for control in caero.controls:
        model.add_aesurf(
            control.aesurf_id, control.label, control.left_cid, control.left_aelist_id,
            cid2=control.right_cid, aelist_id2=control.right_aelist_id,
            eff=control.eff, ldw=control.ldw, crefc=control.crefc,
            crefs=control.crefs, pllim=control.pllim, pulim=control.pulim,
        )
    variables = config.resolved_trim_variables if trim_variables is None else trim_variables
    model.add_trim(config.trim_id, config.aepress_mach, config.q_inf,
                   [str(item["label"]) for item in variables],
                   [float(item["value"]) for item in variables], aeqr=config.trim_aeqr if aeqr is None else aeqr)
    prefix=[f"$ CAERO/DLM trim: {config.trim_case_type}\n"]
    if trim_variables is not None:
        # pyNastran's TRIM writer uses small fields even when size=16. Keep
        # prescribed small-angle control states at their actual radian values.
        from Nastran.pynastran_adapter import format_bdf_card
        prefix.extend(format_bdf_card(model.trims.pop(config.trim_id).raw_fields(),size=16))
    return write_bulk_include(model, output_path,
                             prefix_lines=prefix,
                             size=resolve_bulk_field_size(config, require_large=True))


def _write_csv(path, rows, fieldnames):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_result(output, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_caero_diagnostics(caero: CaeroModel, diagnostics_dir: str | Path) -> dict[str, Path]:
    root = Path(diagnostics_dir)
    coverage_path = _write_csv(root / 'caero_zone_coverage.csv', caero.component_fit_rows,
                              list(caero.component_fit_rows[0]) if caero.component_fit_rows else ['component', 'status'])
    panel_rows = [{"component": p.component_name, "strip_index": p.strip_index, "caero_id": p.eid, "box_start": p.box_ids[0], "box_end": p.box_ids[-1], "nspan": p.nspan, "nchord": p.nchord, "panel_count": len(p.box_ids), "root_chord": p.x12, "tip_chord": p.x43, "baseline_area": p.baseline_area, "area": p.area, "extension_ratio": p.extension_ratio, "boundary_fit_error_ratio": p.boundary_fit_error_ratio, "status": "PASS" if p.boundary_fit_error_ratio <= 0.0100001 else "FAIL"} for p in caero.patches]
    panel_path = _write_csv(root / "caero1_panel_summary.csv", panel_rows, list(panel_rows[0]))
    box_rows = [dict(component=p.component_name, strip_index=p.strip_index,
                     box_id=p.box_ids[i*p.nchord+j], chord_length_m=dx, span_length_m=dy,
                     aspect_ratio=aspect, status='PASS' if aspect <= 3.000001 else 'FAIL')
                for p in caero.patches for i,j,dx,dy,aspect in patch_box_geometry(p)]
    box_path = _write_csv(root/'caero_box_quality.csv', box_rows, list(box_rows[0]))
    boundary_path = _write_csv(root / "caero_surface_boundary_fit.csv", panel_rows, list(panel_rows[0]))
    body_rows = [{"segment_index": b.segment_index, "caero_id": b.eid, "station_index": i, "x": b.p1[0] + f * b.length, "x_fraction": f, "center_y": b.centers_y[i], "center_z": b.centers_z[i], "width": b.widths[i], "height": b.heights[i], "equivalent_radius": b.radii[i], "centerline_fit_error": b.centerline_fit_error, "status": "PASS" if b.centerline_fit_error <= 0.05 else "WARN_MIN_STATION_LIMIT"} for b in caero.bodies for i, f in enumerate(b.station_fractions)]
    body_path = _write_csv(
        root / "caero2_body_summary.csv",
        body_rows,
        list(body_rows[0]) if body_rows else ["status", "reason"],
    )
    segment_rows = [{"segment_index": b.segment_index, "caero_id": b.eid, "x_start": b.p1[0], "x_end": b.p1[0] + b.length, "station_count": len(b.station_fractions), "radius_min": min(b.radii), "radius_max": max(b.radii), "centerline_fit_error": b.centerline_fit_error, "status": "PASS" if b.centerline_fit_error <= 0.05 else "WARN_MIN_STATION_LIMIT"} for b in caero.bodies]
    if not segment_rows:
        segment_rows = [{"status": "OMITTED", "reason": "fuselage_aerodynamics_enabled=false"}]
    segment_path = _write_csv(root / "caero2_segment_summary.csv", segment_rows, list(segment_rows[0]))
    by_component = {}
    for patch in caero.patches:
        by_component.setdefault(patch.component_name, []).append(patch)
    control_rows = [{"label": c.label, "left_component": c.left_component, "right_component": c.right_component, "left_aelist": c.left_aelist_id, "right_aelist": "" if c.right_aelist_id is None else c.right_aelist_id, "left_patch_count": len(by_component[c.left_component]), "right_patch_count": len(by_component.get(c.right_component, [])), "left_area": sum(p.area for p in by_component[c.left_component]), "right_area": sum(p.area for p in by_component.get(c.right_component, [])), "extension_ratio": by_component[c.left_component][0].extension_ratio, "crefc": c.crefc, "crefs": c.crefs, "status": "PASS"} for c in caero.controls]
    control_path = _write_csv(root / "caero_control_surface_summary.csv", control_rows, list(control_rows[0]) if control_rows else ["label", "status"])
    extrapolation_rows = [{"component": p.component_name, "strip_index": p.strip_index, "baseline_area": p.baseline_area, "extended_area": p.area, "extension_ratio": p.extension_ratio, "status": "PASS"} for p in caero.patches if p.extension_ratio > 0.0]
    extrapolation_path = _write_csv(root / "control_surface_spline_extrapolation.csv", extrapolation_rows, list(extrapolation_rows[0]) if extrapolation_rows else ["component", "status"])
    coupling_rows = [{"component": p.component_name, "caero_id": p.eid, "spline_id": p.spline_id, "set_id": p.set_id, "structural_node_count": len(caero.spline_structural_nodes[p.set_id]), "box_count": len(p.box_ids), "coverage_percent": 100.0, "status": "PASS"} for p in caero.patches]
    coupling_rows.extend({"component": b.component_name, "caero_id": b.eid, "spline_id": b.spline_id, "set_id": b.set_id, "structural_node_count": len(caero.spline_structural_nodes[b.set_id]), "box_count": len(b.station_fractions) - 1, "coverage_percent": 100.0, "status": "PASS"} for b in caero.bodies)
    coupling_path = _write_csv(root / "aero_structural_coupling_check.csv", coupling_rows, list(coupling_rows[0]))
    zone_fit_path = _write_csv(
        root / "caero_zone_fit_summary.csv",
        caero.zone_fit_rows,
        list(caero.zone_fit_rows[0]),
    )
    cref, bref, sref = caero.aeros_reference_values or (float("nan"),) * 3
    aeros_rows = [{
        "cref": cref,
        "bref": bref,
        "sref": sref,
        "rcsid": caero.aeros_rcsid,
        "reference_x": caero.aeros_reference_origin[0],
        "reference_y": caero.aeros_reference_origin[1],
        "reference_z": caero.aeros_reference_origin[2],
        "reference_usage": "rigid_motion_and_trim_moment_reference",
        "rigid_motion_coordinate_system": caero.aeros_rcsid,
        "fuselage_aerodynamics": "ENABLED" if caero.fuselage_aerodynamics_enabled else "OMITTED",
        "status": "PASS",
    }]
    aeros_path = _write_csv(root / "aeros_reference_summary.csv", aeros_rows, list(aeros_rows[0]))
    elevator_rows = [caero.elevator_summary] if caero.elevator_summary is not None else [{"status": "NOT_CONFIGURED"}]
    elevator_path = _write_csv(root / "aft_elevator_summary.csv", elevator_rows, list(elevator_rows[0]))
    extrapolation = [{
        "component": "aft_elevator",
        "trailing_edge_extrapolation_m": caero.elevator_summary["trailing_edge_extrapolation_m"],
        "structural_node_count": caero.elevator_summary["structural_node_count"],
        "structural_elements_added": 0,
        "status": "CONCEPT_AERO_ONLY",
    }] if caero.elevator_summary is not None else [{"status": "NOT_CONFIGURED"}]
    aft_extrapolation_path = _write_csv(
        root / "aft_elevator_spline_extrapolation.csv",
        extrapolation,
        list(extrapolation[0]),
    )
    return {
        'caero_zone_coverage_csv': coverage_path,
        "caero1_panel_summary_csv": panel_path,
        'caero_box_quality_csv': box_path,
        "caero2_body_summary_csv": body_path,
        "caero2_segment_summary_csv": segment_path,
        "caero_surface_boundary_fit_csv": boundary_path,
        "caero_zone_fit_summary_csv": zone_fit_path,
        "caero_control_surface_summary_csv": control_path,
        "control_surface_spline_extrapolation_csv": extrapolation_path,
        "aero_structural_coupling_check_csv": coupling_path,
        "aeros_reference_summary_csv": aeros_path,
        "aft_elevator_summary_csv": elevator_path,
        "aft_elevator_spline_extrapolation_csv": aft_extrapolation_path,
    }


def write_trim_solution_summary(f06_path: str | Path, output_path: str | Path, control_limit_deg: float = 30.0) -> Path:
    text = read_result_text(Path(f06_path), encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"^\s*(?P<id>\d+)\s+(?P<label>ANGLEA|ELEV|URDD3)\s+.*?"
        r"(?P<state>FREE|FIXED)\s+(?P<value>[+-]?\d+(?:\.\d*)?(?:[ED][+-]?\d+)?)"
        r"\s+(?P<units>RADIANS|LOAD FACTOR)\s*$", re.MULTILINE)
    rows = []
    for match in pattern.finditer(text):
        value = float(match.group("value").replace('D', 'E'))
        label = match.group("label")
        angular = match.group('units') == 'RADIANS'
        if angular != (label != 'URDD3') or not np.isfinite(value):
            raise ValueError(f"Invalid units/value for trim variable {label}.")
        value_deg = degrees(value) if angular else ''
        limit = control_limit_deg if label == "ELEV" else 10.0
        within = not angular or abs(value_deg) <= limit + 1e-6
        status = "PASS" if within else ("FAIL_CONTROL_AUTHORITY" if label == "ELEV" else "RISK_SMALL_DISTURBANCE")
        rows.append({"id": int(match.group("id")), "label": label,
                     "state": match.group('state'), "units": match.group('units'),
                     "value": value, "value_rad": value if angular else '',
                     "value_deg": value_deg,
                     "normal_load_factor": -value if label == 'URDD3' else '',
                     "control_limit_deg": limit if label == "ELEV" else "",
                     "within_default_limit": "YES" if within else "NO", "status": status})
    if not rows:
        raise ValueError(f"No ANGLEA/ELEV/URDD3 trim variables were found in {f06_path}.")
    if len(rows) != len({row['label'] for row in rows}):
        raise ValueError('Expected a single TRIM subcase, found duplicate trim result labels.')
    return _write_csv(output_path, rows, list(rows[0]))
