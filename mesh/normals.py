from __future__ import annotations

from .mesh_data import PreparedSurfaceMesh


def vector_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vector_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vector_scale(a: tuple[float, float, float], scale: float) -> tuple[float, float, float]:
    return (a[0] * scale, a[1] * scale, a[2] * scale)


def cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a: tuple[float, float, float]) -> float:
    return (a[0] ** 2 + a[1] ** 2 + a[2] ** 2) ** 0.5


def compute_element_geometry(
    mesh: PreparedSurfaceMesh,
    node_refs: tuple[int, ...],
) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    points = [mesh.node_by_ref(node_ref).xyz for node_ref in node_refs]
    centroid = (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
        sum(point[2] for point in points) / len(points),
    )

    if len(points) == 3:
        area_vector = vector_scale(
            cross(vector_sub(points[1], points[0]), vector_sub(points[2], points[0])),
            0.5,
        )
        return norm(area_vector), area_vector, centroid

    triangle_1 = vector_scale(
        cross(vector_sub(points[1], points[0]), vector_sub(points[2], points[0])),
        0.5,
    )
    triangle_2 = vector_scale(
        cross(vector_sub(points[2], points[0]), vector_sub(points[3], points[0])),
        0.5,
    )
    area_vector = vector_add(triangle_1, triangle_2)
    return norm(area_vector), area_vector, centroid
