from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
import re

from mesh.mesh_data import TecplotDataset, TecplotZoneData


_NODE_SECTION = re.compile(
    r"\(10\s+\(1\s+1\s+([0-9a-f]+)\s+1\s+3\)\s*\(\s*(.*?)\s*\)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_FACE_SECTION = re.compile(
    r"\(13\s+\(([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+"
    r"([0-9a-f]+)\s+([0-9a-f]+)\)\s*\(\s*(.*?)\s*\)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_WALL_ZONE = re.compile(
    r"\(45\s+\((\d+)\s+wall\s+([^\s\)]+)\)\s*\(\s*\)\s*\)",
    re.IGNORECASE,
)
_TOTAL_CELLS = re.compile(r'Total Number of Cells\s*:\s*(\d+)', re.IGNORECASE)


def _cross(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _subtract(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> tuple[float, float, float]:
    return tuple(a - b for a, b in zip(left, right))


def _triangle_double_area(
    points: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
) -> float:
    cross = _cross(_subtract(points[1], points[0]), _subtract(points[2], points[0]))
    return sqrt(sum(value * value for value in cross))


def _signed_volume(
    faces: list[tuple[int, int, int]],
    nodes: dict[int, tuple[float, float, float]],
) -> float:
    total = 0.0
    for n1, n2, n3 in faces:
        a, b, c = nodes[n1], nodes[n2], nodes[n3]
        bx_c = _cross(b, c)
        total += sum(a[index] * bx_c[index] for index in range(3)) / 6.0
    return total


def _surface_topology(
    faces: list[tuple[int, int, int]],
) -> tuple[int, int, int]:
    edge_directions: dict[tuple[int, int], list[bool]] = defaultdict(list)
    for n1, n2, n3 in faces:
        for left, right in ((n1, n2), (n2, n3), (n3, n1)):
            edge_directions[tuple(sorted((left, right)))].append(left < right)
    free_edges = sum(len(directions) == 1 for directions in edge_directions.values())
    nonmanifold_edges = sum(len(directions) > 2 for directions in edge_directions.values())
    direction_conflicts = sum(
        len(directions) == 2 and directions[0] == directions[1]
        for directions in edge_directions.values()
    )
    return free_edges, nonmanifold_edges, direction_conflicts


def read_fluent_ascii_surface(path: str | Path) -> TecplotDataset:
    """Read wall triangles from a Pointwise Fluent legacy ASCII case file."""

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Fluent case file does not exist: {input_path}")
    text = input_path.read_text(encoding="ascii", errors="strict")
    if "Exported from Pointwise" not in text[:256]:
        raise ValueError(f"Unsupported Fluent case header in {input_path}")

    node_match = _NODE_SECTION.search(text)
    if node_match is None:
        raise ValueError(f"No three-dimensional Fluent node section was found in {input_path}")
    declared_node_count = int(node_match.group(1), 16)
    coordinate_tokens = node_match.group(2).split()
    if len(coordinate_tokens) != 3 * declared_node_count:
        raise ValueError(
            f"Fluent node section contains {len(coordinate_tokens)} values; "
            f"expected {3 * declared_node_count}."
        )
    coordinates = [float(token) for token in coordinate_tokens]
    global_nodes = {
        index + 1: tuple(coordinates[3 * index:3 * index + 3])
        for index in range(declared_node_count)
    }

    wall_names = {
        int(zone_id): zone_name.strip().lower()
        for zone_id, zone_name in _WALL_ZONE.findall(text)
    }
    if not wall_names:
        raise ValueError(f"No Fluent wall Zone definitions were found in {input_path}")

    faces_by_zone: dict[int, list[tuple[int, int, int]]] = {}
    ignored_face_count = 0
    for match in _FACE_SECTION.finditer(text):
        zone_id = int(match.group(1), 16)
        first_face = int(match.group(2), 16)
        last_face = int(match.group(3), 16)
        face_type = int(match.group(5), 16)
        declared_face_count = last_face - first_face + 1
        tokens = match.group(6).split()
        if face_type != 3:
            if zone_id in wall_names:
                raise ValueError(
                    f"Wall Zone {zone_id} uses unsupported Fluent face type {face_type}; "
                    "only triangular face type 3 is supported."
                )
            ignored_face_count += declared_face_count
            continue
        if len(tokens) != 5 * declared_face_count:
            raise ValueError(
                f"Fluent face Zone {zone_id} contains {len(tokens)} fields; "
                f"expected {5 * declared_face_count}."
            )
        if zone_id not in wall_names:
            ignored_face_count += declared_face_count
            continue
        zone_faces = []
        for offset in range(0, len(tokens), 5):
            face = tuple(int(tokens[offset + index], 16) for index in range(3))
            missing = [node_id for node_id in face if node_id not in global_nodes]
            if missing:
                raise ValueError(f"Fluent wall Zone {zone_id} references missing nodes {missing}")
            points = tuple(global_nodes[node_id] for node_id in face)
            if _triangle_double_area(points) <= 1.0e-12:
                raise ValueError(f"Fluent wall Zone {zone_id} contains a zero-area face: {face}")
            zone_faces.append(face)
        if len(set(tuple(sorted(face)) for face in zone_faces)) != len(zone_faces):
            raise ValueError(f"Fluent wall Zone {zone_id} contains duplicate triangular faces")
        faces_by_zone[zone_id] = zone_faces

    missing_zones = sorted(set(wall_names).difference(faces_by_zone))
    if missing_zones:
        raise ValueError(f"Fluent wall Zones have no face sections: {missing_zones}")

    all_faces = [face for zone_id in sorted(faces_by_zone) for face in faces_by_zone[zone_id]]
    free_edges, nonmanifold_edges, direction_conflicts = _surface_topology(all_faces)
    if direction_conflicts:
        raise ValueError(
            f"Fluent wall surface contains {direction_conflicts} inconsistent shared-edge directions."
        )
    orientation_flipped = False
    if not free_edges and not nonmanifold_edges and _signed_volume(all_faces, global_nodes) < 0.0:
        faces_by_zone = {
            zone_id: [(n1, n3, n2) for n1, n2, n3 in faces]
            for zone_id, faces in faces_by_zone.items()
        }
        all_faces = [face for zone_id in sorted(faces_by_zone) for face in faces_by_zone[zone_id]]
        orientation_flipped = True

    zones = []
    surface_node_ids: set[int] = set()
    for zone_index, zone_id in enumerate(sorted(faces_by_zone), start=1):
        global_faces = faces_by_zone[zone_id]
        used_node_ids = sorted({node_id for face in global_faces for node_id in face})
        surface_node_ids.update(used_node_ids)
        local_index = {node_id: index + 1 for index, node_id in enumerate(used_node_ids)}
        zones.append(
            TecplotZoneData(
                zone_index=zone_index,
                zone_name=wall_names[zone_id],
                zone_type="FETRIANGLE",
                element_type="CTRIA3",
                nodes=[global_nodes[node_id] for node_id in used_node_ids],
                pressures=[],
                elements=[tuple(local_index[node_id] for node_id in face) for face in global_faces],
                node_count=len(used_node_ids),
                element_count=len(global_faces),
                pressure_location="none",
                extra_variables={"global_node_id": used_node_ids},
            )
        )

    cell_match = _TOTAL_CELLS.search(text)
    return TecplotDataset(
        zones=zones,
        variable_names=["X", "Y", "Z"],
        source_file=str(input_path),
        metadata={
            "source_format": "fluent_ascii_case",
            "file_node_count": declared_node_count,
            "file_cell_count": int(cell_match.group(1)) if cell_match else 0,
            "wall_zone_count": len(zones),
            "surface_face_count": len(all_faces),
            "unique_surface_node_count": len(surface_node_ids),
            "ignored_nonwall_face_count": ignored_face_count,
            "surface_edge_count": len(Counter(
                tuple(sorted(edge))
                for face in all_faces
                for edge in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))
            )) if all_faces else 0,
            "free_edge_count": free_edges,
            "nonmanifold_edge_count": nonmanifold_edges,
            "direction_conflict_count": direction_conflicts,
            "orientation_flipped": orientation_flipped,
            "volume_cells_imported": 0,
        },
    )
