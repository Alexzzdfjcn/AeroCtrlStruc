from __future__ import annotations

from .mesh_data import PreparedSurfaceMesh, ValidationRow
from .normals import compute_element_geometry, cross, norm, vector_sub


def edge_length(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return norm(vector_sub(a, b))


def aspect_ratio(points: list[tuple[float, float, float]]) -> float:
    lengths = [edge_length(points[index], points[(index + 1) % len(points)]) for index in range(len(points))]
    positive_lengths = [length for length in lengths if length > 0.0]
    if not positive_lengths:
        return float("inf")
    if len(points) < 3:
        return max(positive_lengths) / min(positive_lengths)
    area_twice_vector = (0.0, 0.0, 0.0)
    for index in range(1, len(points) - 1):
        triangle_area_twice = cross(vector_sub(points[index], points[0]), vector_sub(points[index + 1], points[0]))
        area_twice_vector = (
            area_twice_vector[0] + triangle_area_twice[0],
            area_twice_vector[1] + triangle_area_twice[1],
            area_twice_vector[2] + triangle_area_twice[2],
        )
    area_twice = norm(area_twice_vector)
    if area_twice <= 0.0:
        return float("inf")
    longest_edge = max(positive_lengths)
    return longest_edge * longest_edge / area_twice


def evaluate_mesh_quality(
    mesh: PreparedSurfaceMesh,
    reference_point: tuple[float, float, float],
    min_area: float,
    expected_normal_direction: str,
) -> tuple[list[ValidationRow], dict[str, float | int | tuple[float, float, float]]]:
    rows: list[ValidationRow] = []
    degenerate_count = 0
    wrong_normal_count = 0
    min_area_value = float("inf")
    max_aspect_ratio = 0.0

    for element in mesh.elements:
        points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
        area, area_vector, centroid = compute_element_geometry(mesh, element.node_refs)
        ratio = aspect_ratio(points)

        min_area_value = min(min_area_value, area)
        max_aspect_ratio = max(max_aspect_ratio, ratio)
        if area < min_area:
            degenerate_count += 1

        centroid_vector = vector_sub(centroid, reference_point)
        normal_dot = (
            area_vector[0] * centroid_vector[0]
            + area_vector[1] * centroid_vector[1]
            + area_vector[2] * centroid_vector[2]
        )
        if expected_normal_direction.lower() == "outward" and normal_dot < 0.0:
            wrong_normal_count += 1
        if expected_normal_direction.lower() == "inward" and normal_dot > 0.0:
            wrong_normal_count += 1

        rows.append(
            ValidationRow(
                element_ref=element.element_ref,
                zone_name=element.zone_name,
                element_type=element.element_type,
                area=area,
                aspect_ratio=ratio,
                normal_dot=normal_dot,
            )
        )

    summary = {
        "element_count": len(mesh.elements),
        "node_count": len(mesh.nodes),
        "degenerate_element_count": degenerate_count,
        "min_area": 0.0 if min_area_value == float("inf") else min_area_value,
        "max_aspect_ratio": max_aspect_ratio,
        "wrong_normal_count": wrong_normal_count,
    }
    return rows, summary
