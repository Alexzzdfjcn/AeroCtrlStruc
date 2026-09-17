from __future__ import annotations

from math import acos, degrees

from config import ProjectConfig

from .mesh_data import (
    ComponentInfo,
    PreparedNode,
    PreparedSurfaceElement,
    PreparedSurfaceMesh,
    TecplotDataset,
)
from .mesh_quality import aspect_ratio
from .normals import cross, norm, vector_add, vector_sub


def _scaled_xyz(xyz: tuple[float, float, float], scale: float) -> tuple[float, float, float]:
    return (xyz[0] * scale, xyz[1] * scale, xyz[2] * scale)


def _transformed_xyz(
    xyz: tuple[float, float, float],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    source_indices = {"source_x": 0, "source_y": 1, "source_z": 2}
    transform = config.coordinate_transform
    return tuple(
        xyz[source_indices[transform[output_axis]]]
        for output_axis in ("output_x", "output_y", "output_z")
    )


def _resolved_pressure(zone, connectivity: tuple[int, ...], element_index: int) -> float | None:
    if not zone.pressures:
        return None
    if zone.pressure_location == "cell-centered":
        return zone.pressures[element_index]
    node_pressures = [zone.pressures[node_id - 1] for node_id in connectivity]
    return sum(node_pressures) / len(node_pressures)


def _directed_edges(node_refs: tuple[int, ...]) -> list[tuple[int, int]]:
    return [
        (node_refs[index], node_refs[(index + 1) % len(node_refs)])
        for index in range(len(node_refs))
    ]


def _triangle_area_vector(mesh: PreparedSurfaceMesh, node_refs: tuple[int, int, int]) -> tuple[float, float, float]:
    a = mesh.node_by_ref(node_refs[0]).xyz
    b = mesh.node_by_ref(node_refs[1]).xyz
    c = mesh.node_by_ref(node_refs[2]).xyz
    area_twice = cross(vector_sub(b, a), vector_sub(c, a))
    return (0.5 * area_twice[0], 0.5 * area_twice[1], 0.5 * area_twice[2])


def _polygon_area_vector(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    total = (0.0, 0.0, 0.0)
    for index in range(1, len(points) - 1):
        total = vector_add(
            total,
            cross(vector_sub(points[index], points[0]), vector_sub(points[index + 1], points[0])),
        )
    return (0.5 * total[0], 0.5 * total[1], 0.5 * total[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _quad_internal_angles_deg(points: list[tuple[float, float, float]]) -> list[float]:
    angles: list[float] = []
    for index in range(4):
        previous_point = points[(index - 1) % 4]
        current_point = points[index]
        next_point = points[(index + 1) % 4]
        previous_vector = vector_sub(previous_point, current_point)
        next_vector = vector_sub(next_point, current_point)
        denominator = norm(previous_vector) * norm(next_vector)
        if denominator <= 0.0:
            return []
        cosine = max(-1.0, min(1.0, _dot(previous_vector, next_vector) / denominator))
        angles.append(degrees(acos(cosine)))
    return angles


def _is_convex_quad(points: list[tuple[float, float, float]]) -> bool:
    if len(points) != 4:
        return False
    area_vector = _polygon_area_vector(points)
    if norm(area_vector) <= 0.0:
        return False
    turn_values = []
    for index in range(4):
        previous_point = points[(index - 1) % 4]
        current_point = points[index]
        next_point = points[(index + 1) % 4]
        incoming = vector_sub(current_point, previous_point)
        outgoing = vector_sub(next_point, current_point)
        turn_values.append(_dot(cross(incoming, outgoing), area_vector))
    return all(value > 0.0 for value in turn_values)


def _ordered_quad_refs(first: tuple[int, int, int], second: tuple[int, int, int]) -> tuple[int, int, int, int] | None:
    unique_refs = sorted(set(first) | set(second))
    if len(unique_refs) != 4:
        return None

    edge_counts: dict[tuple[int, int], int] = {}
    for edge in [*_directed_edges(first), *_directed_edges(second)]:
        key = tuple(sorted(edge))
        edge_counts[key] = edge_counts.get(key, 0) + 1
    boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
    if len(boundary_edges) != 4:
        return None

    adjacency: dict[int, list[int]] = {node_ref: [] for node_ref in unique_refs}
    for a, b in boundary_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None

    start = min(unique_refs)
    ordered = [start]
    previous: int | None = None
    current = start
    while len(ordered) < 4:
        candidates = sorted(node_ref for node_ref in adjacency[current] if node_ref != previous)
        if not candidates:
            return None
        next_ref = candidates[0]
        if next_ref in ordered:
            return None
        ordered.append(next_ref)
        previous, current = current, next_ref
    if start not in adjacency[current]:
        return None
    return tuple(ordered)  # type: ignore[return-value]


def _merge_structural_triangles_to_quads(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> PreparedSurfaceMesh:
    if not config.structural_triangle_quad_merge_enabled:
        return mesh

    shared_edges: dict[tuple[int, int, int], list[PreparedSurfaceElement]] = {}
    for element in mesh.elements:
        if element.element_type != "CTRIA3" or len(element.node_refs) != 3:
            continue
        for edge in _directed_edges(element.node_refs):
            key = (
                element.structural_pid,
                *sorted(edge),
            )
            shared_edges.setdefault(key, []).append(element)

    candidates: list[tuple[float, float, int, int, tuple[int, int, int, int]]] = []
    for adjacent_elements in shared_edges.values():
        if len(adjacent_elements) != 2:
            continue
        first, second = adjacent_elements
        if first.zone_name != second.zone_name:
            continue
        first_refs = tuple(first.node_refs)
        second_refs = tuple(second.node_refs)
        quad_refs = _ordered_quad_refs(first_refs, second_refs)
        if quad_refs is None:
            continue

        first_points = [mesh.node_by_ref(node_ref).xyz for node_ref in first_refs]
        second_points = [mesh.node_by_ref(node_ref).xyz for node_ref in second_refs]
        quad_points = [mesh.node_by_ref(node_ref).xyz for node_ref in quad_refs]
        first_ratio = aspect_ratio(first_points)
        second_ratio = aspect_ratio(second_points)
        worst_triangle_ratio = max(first_ratio, second_ratio)
        if worst_triangle_ratio < config.structural_triangle_quad_merge_min_triangle_aspect:
            continue

        quad_area_vector = _polygon_area_vector(quad_points)
        source_area_vector = vector_add(
            _triangle_area_vector(mesh, first_refs),
            _triangle_area_vector(mesh, second_refs),
        )
        if norm(quad_area_vector) <= config.min_area:
            continue
        if _dot(quad_area_vector, source_area_vector) < 0.0:
            quad_refs = tuple(reversed(quad_refs))  # type: ignore[assignment]
            quad_points = [mesh.node_by_ref(node_ref).xyz for node_ref in quad_refs]
            quad_area_vector = _polygon_area_vector(quad_points)
        if not _is_convex_quad(quad_points):
            continue
        quad_angles = _quad_internal_angles_deg(quad_points)
        if len(quad_angles) != 4:
            continue
        if min(quad_angles) < config.structural_triangle_quad_merge_min_quad_angle_deg:
            continue
        if max(quad_angles) > config.structural_triangle_quad_merge_max_quad_angle_deg:
            continue
        source_area = norm(source_area_vector)
        if source_area <= config.min_area:
            continue
        area_ratio = norm(quad_area_vector) / source_area
        if area_ratio < 0.95 or area_ratio > 1.05:
            continue

        quad_ratio = aspect_ratio(quad_points)
        if quad_ratio > config.structural_triangle_quad_merge_max_quad_aspect:
            continue
        improvement = worst_triangle_ratio - quad_ratio
        if improvement < config.structural_triangle_quad_merge_min_improvement:
            continue
        first_eid, second_eid = sorted([first.structural_eid, second.structural_eid])
        candidates.append((improvement, worst_triangle_ratio, first_eid, second_eid, quad_refs))

    candidates.sort(reverse=True)
    merged_by_representative: dict[int, tuple[int, tuple[int, int, int, int]]] = {}
    consumed_eids: set[int] = set()
    for _, _, first_eid, second_eid, quad_refs in candidates:
        if first_eid in consumed_eids or second_eid in consumed_eids:
            continue
        merged_by_representative[first_eid] = (second_eid, quad_refs)
        consumed_eids.add(first_eid)
        consumed_eids.add(second_eid)

    if not merged_by_representative:
        return mesh

    merged_elements: list[PreparedSurfaceElement] = []
    skipped_eids = {second_eid for second_eid, _ in merged_by_representative.values()}
    for element in mesh.elements:
        if element.structural_eid in skipped_eids:
            continue
        merge_record = merged_by_representative.get(element.structural_eid)
        if merge_record is None:
            merged_elements.append(element)
            continue
        _, quad_refs = merge_record
        merged_elements.append(
            PreparedSurfaceElement(
                element_ref=element.element_ref,
                zone_index=element.zone_index,
                zone_name=element.zone_name,
                element_type="CQUAD4",
                node_refs=quad_refs,
                structural_eid=element.structural_eid,
                aerodynamic_eid=element.aerodynamic_eid,
                structural_pid=element.structural_pid,
                aerodynamic_cmpid=element.aerodynamic_cmpid,
                pressure_value=element.pressure_value,
            )
        )

    return PreparedSurfaceMesh(
        nodes=mesh.nodes,
        elements=merged_elements,
        components=mesh.components,
        source_file=mesh.source_file,
    )


def _orient_closed_surface_zones(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> PreparedSurfaceMesh:
    if not config.auto_orient_closed_surfaces:
        return mesh

    elements_by_zone: dict[str, list[PreparedSurfaceElement]] = {}
    for element in mesh.elements:
        elements_by_zone.setdefault(element.zone_name, []).append(element)

    zones_to_flip: set[str] = set()
    for zone_name, zone_elements in elements_by_zone.items():
        edge_directions: dict[tuple[int, int], list[tuple[int, int]]] = {}
        signed_volume = 0.0
        for element in zone_elements:
            for edge in _directed_edges(element.node_refs):
                key = tuple(sorted(edge))
                edge_directions.setdefault(key, []).append(edge)
            points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
            area_vector = _polygon_area_vector(points)
            centroid = tuple(
                sum(point[index] for point in points) / len(points)
                for index in range(3)
            )
            signed_volume += _dot(area_vector, centroid) / 3.0

        if not edge_directions or abs(signed_volume) <= config.min_area:
            continue
        open_edge_count = sum(
            len(directions) != 2
            for directions in edge_directions.values()
        )
        open_edge_fraction = open_edge_count / len(edge_directions)
        has_inconsistent_shared_edges = any(
            len(directions) == 2 and directions[0] == directions[1]
            for directions in edge_directions.values()
        )
        is_nearly_closed = (
            open_edge_fraction <= config.max_open_edge_fraction_for_orientation
            and not has_inconsistent_shared_edges
        )
        if not is_nearly_closed:
            continue
        expects_outward = config.expected_normal_direction.lower() == "outward"
        if (expects_outward and signed_volume < 0.0) or (not expects_outward and signed_volume > 0.0):
            zones_to_flip.add(zone_name)

    if not zones_to_flip:
        return mesh
    flipped_elements = [
        PreparedSurfaceElement(
            element_ref=element.element_ref,
            zone_index=element.zone_index,
            zone_name=element.zone_name,
            element_type=element.element_type,
            node_refs=tuple(reversed(element.node_refs)) if element.zone_name in zones_to_flip else element.node_refs,
            structural_eid=element.structural_eid,
            aerodynamic_eid=element.aerodynamic_eid,
            structural_pid=element.structural_pid,
            aerodynamic_cmpid=element.aerodynamic_cmpid,
            pressure_value=element.pressure_value,
        )
        for element in mesh.elements
    ]
    return PreparedSurfaceMesh(
        nodes=mesh.nodes,
        elements=flipped_elements,
        components=mesh.components,
        source_file=mesh.source_file,
    )


def prepare_surface_mesh(
    dataset: TecplotDataset,
    config: ProjectConfig,
    *,
    mesh_role: str = "aero",
) -> PreparedSurfaceMesh:
    nodes: list[PreparedNode] = []
    elements: list[PreparedSurfaceElement] = []
    components: list[ComponentInfo] = []

    next_struct_nid = config.structural_grid_id_offset
    next_aero_nid = config.aero_grid_id_offset
    next_struct_eid = config.structural_element_id_offset
    next_aero_eid = config.aero_element_id_offset
    next_pid = 1
    next_cmpid = 1
    next_aelist_id = config.spline_aelist_id_offset
    next_struct_set_id = config.spline_struct_set_id_offset
    next_spline_id = config.spline_id_offset

    next_node_ref = 1
    next_element_ref = 1
    structural_nid_by_xyz: dict[tuple[float, float, float], int] = {}

    for zone in dataset.zones:
        pid = config.component_pid_map.get(zone.zone_name, next_pid)
        if pid == next_pid:
            next_pid += 1

        cmpid = config.component_cmpid_map.get(zone.zone_name, next_cmpid)
        if cmpid == next_cmpid:
            next_cmpid += 1

        thickness = config.component_thickness_map.get(zone.zone_name, config.default_thickness)
        component_name = config.component_name_map.get(zone.zone_name, zone.zone_name)

        structural_node_ids: list[int] = []
        aero_node_start = next_aero_nid
        local_to_ref: list[int] = []

        for xyz in zone.nodes:
            scaled_xyz = _scaled_xyz(
                _transformed_xyz(xyz, config),
                config.coordinate_scale,
            )
            if config.merge_structural_coincident_nodes:
                structural_nid = structural_nid_by_xyz.get(scaled_xyz)
                if structural_nid is None:
                    structural_nid = next_struct_nid
                    structural_nid_by_xyz[scaled_xyz] = structural_nid
                    next_struct_nid += 1
            else:
                structural_nid = next_struct_nid
                next_struct_nid += 1
            nodes.append(
                PreparedNode(
                    node_ref=next_node_ref,
                    zone_index=zone.zone_index,
                    zone_name=zone.zone_name,
                    xyz=scaled_xyz,
                    structural_nid=structural_nid,
                    aerodynamic_nid=next_aero_nid,
                )
            )
            structural_node_ids.append(structural_nid)
            local_to_ref.append(next_node_ref)
            next_node_ref += 1
            next_aero_nid += 1

        unique_structural_node_ids = sorted(set(structural_node_ids))
        struct_node_start = unique_structural_node_ids[0]
        struct_node_end = unique_structural_node_ids[-1]

        struct_element_start = next_struct_eid
        aero_element_start = next_aero_eid
        for element_index, connectivity in enumerate(zone.elements):
            node_refs = tuple(local_to_ref[node_id - 1] for node_id in connectivity)
            elements.append(
                PreparedSurfaceElement(
                    element_ref=next_element_ref,
                    zone_index=zone.zone_index,
                    zone_name=zone.zone_name,
                    element_type=zone.element_type,
                    node_refs=node_refs,
                    structural_eid=next_struct_eid,
                    aerodynamic_eid=next_aero_eid,
                    structural_pid=pid,
                    aerodynamic_cmpid=cmpid,
                    pressure_value=_resolved_pressure(zone, connectivity, element_index),
                )
            )
            next_element_ref += 1
            next_struct_eid += 1
            next_aero_eid += 1

        components.append(
            ComponentInfo(
                zone_index=zone.zone_index,
                zone_name=zone.zone_name,
                component_name=component_name,
                structural_pid=pid,
                aerodynamic_cmpid=cmpid,
                thickness=thickness,
                structural_node_ids=unique_structural_node_ids,
                structural_node_start=struct_node_start,
                structural_node_end=struct_node_end,
                aerodynamic_node_start=aero_node_start,
                aerodynamic_node_end=next_aero_nid - 1,
                structural_element_start=struct_element_start,
                structural_element_end=next_struct_eid - 1,
                aerodynamic_element_start=aero_element_start,
                aerodynamic_element_end=next_aero_eid - 1,
                aelist_id=next_aelist_id,
                structural_set_id=next_struct_set_id,
                spline_id=next_spline_id,
            )
        )
        next_aelist_id += 1
        next_struct_set_id += 1
        next_spline_id += 1

    mesh = PreparedSurfaceMesh(
        nodes=nodes,
        elements=elements,
        components=components,
        source_file=dataset.source_file,
    )
    mesh = _orient_closed_surface_zones(mesh, config)
    if mesh_role.lower() == "structural":
        return _merge_structural_triangles_to_quads(mesh, config)
    return mesh
