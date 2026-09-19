"""Diagnostics for the shell-and-internal-skeleton SOL 103 workflow."""

from __future__ import annotations

import csv
from collections import defaultdict, deque
from math import pi, sqrt
from pathlib import Path

import numpy as np

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedSurfaceMesh


def _triangle_area_centroid(points: list[tuple[float, float, float]]) -> tuple[float, tuple[float, float, float]]:
    a, b, c = (np.asarray(point, dtype=float) for point in points)
    area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
    centroid = tuple(((a + b + c) / 3.0).tolist())
    return area, centroid


def _element_area_centroid(points: list[tuple[float, float, float]]) -> tuple[float, tuple[float, float, float]]:
    if len(points) == 3:
        return _triangle_area_centroid(points)
    area_a, centroid_a = _triangle_area_centroid([points[0], points[1], points[2]])
    area_b, centroid_b = _triangle_area_centroid([points[0], points[2], points[3]])
    total = area_a + area_b
    centroid = tuple(
        (area_a * centroid_a[index] + area_b * centroid_b[index]) / total
        for index in range(3)
    )
    return total, centroid


def write_modal_mass_properties_csv(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    contributions: dict[str, list[tuple[float, tuple[float, float, float], str]]] = defaultdict(list)
    component_by_zone = {component.zone_name: component for component in mesh.components}
    for element in mesh.elements:
        component = component_by_zone[element.zone_name]
        points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
        area, centroid = _element_area_centroid(points)
        mass = area * component.thickness * config.material_properties.density
        contributions[component.component_name].append((mass, centroid, "shell"))

    if beam_model is not None:
        nodes = {node.nid: node for node in beam_model.beam_nodes}
        properties = {item.pid: item for item in beam_model.beam_properties}
        for element in beam_model.beam_elements:
            node_a = nodes[element.ga]
            node_b = nodes[element.gb]
            length = sqrt(sum((right - left) ** 2 for left, right in zip(node_a.xyz, node_b.xyz)))
            mass = length * properties[element.pid].area * config.material_properties.density
            centroid = tuple(0.5 * (left + right) for left, right in zip(node_a.xyz, node_b.xyz))
            contributions[element.component_name].append((mass, centroid, "beam"))

    all_items = [item for items in contributions.values() for item in items]
    total_mass = sum(item[0] for item in all_items)
    if total_mass <= 0.0:
        raise ValueError("SOL103 modal mass audit produced a non-positive total mass.")
    total_cg = tuple(
        sum(mass * centroid[index] for mass, centroid, _ in all_items) / total_mass
        for index in range(3)
    )
    inertia = [0.0, 0.0, 0.0]
    for mass, centroid, _ in all_items:
        dx, dy, dz = (centroid[index] - total_cg[index] for index in range(3))
        inertia[0] += mass * (dy * dy + dz * dz)
        inertia[1] += mass * (dx * dx + dz * dz)
        inertia[2] += mass * (dx * dx + dy * dy)

    rows: list[dict[str, object]] = []
    for component_name, items in sorted(contributions.items()):
        shell_mass = sum(mass for mass, _, source in items if source == "shell")
        beam_mass = sum(mass for mass, _, source in items if source == "beam")
        component_mass = shell_mass + beam_mass
        component_cg = tuple(
            sum(mass * centroid[index] for mass, centroid, _ in items) / component_mass
            for index in range(3)
        )
        rows.append(
            {
                "component": component_name,
                "shell_mass_kg": shell_mass,
                "beam_mass_kg": beam_mass,
                "total_mass_kg": component_mass,
                "cg_x_m": component_cg[0],
                "cg_y_m": component_cg[1],
                "cg_z_m": component_cg[2],
                "ixx_kg_m2": "",
                "iyy_kg_m2": "",
                "izz_kg_m2": "",
            }
        )
    rows.append(
        {
            "component": "TOTAL",
            "shell_mass_kg": sum(row["shell_mass_kg"] for row in rows),
            "beam_mass_kg": sum(row["beam_mass_kg"] for row in rows),
            "total_mass_kg": total_mass,
            "cg_x_m": total_cg[0],
            "cg_y_m": total_cg[1],
            "cg_z_m": total_cg[2],
            "ixx_kg_m2": inertia[0],
            "iyy_kg_m2": inertia[1],
            "izz_kg_m2": inertia[2],
        }
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_skeleton_connectivity_csv(
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    node_by_id = {node.nid: node for node in beam_model.beam_nodes}
    graph: dict[int, set[int]] = {node_id: set() for node_id in node_by_id}
    zero_length: list[int] = []
    for element in beam_model.beam_elements:
        graph[element.ga].add(element.gb)
        graph[element.gb].add(element.ga)
        if sum(
            (right - left) ** 2
            for left, right in zip(node_by_id[element.ga].xyz, node_by_id[element.gb].xyz)
        ) <= config.beam_attach_tolerance ** 2:
            zero_length.append(element.eid)

    rows: list[dict[str, object]] = [
        {
            "check": "zero_length_beams",
            "status": "PASS" if not zero_length else "FAIL",
            "value": len(zero_length),
            "details": " ".join(str(eid) for eid in zero_length),
        }
    ]
    for chain in config.wing_skeleton_chains:
        chain_name = f"internal_wing_chain_{chain[0]}_{chain[1]}"
        chain_nodes = {node.nid for node in beam_model.beam_nodes if node.component_name == chain_name}
        visited: set[int] = set()
        if chain_nodes:
            start = next(iter(chain_nodes))
            visited.add(start)
            queue = deque([start])
            while queue:
                node_id = queue.popleft()
                for neighbor in graph[node_id]:
                    if neighbor in chain_nodes and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        connected = bool(chain_nodes) and visited == chain_nodes
        rows.append(
            {
                "check": f"wing_chain_{chain[0]}_{chain[1]}",
                "status": "PASS" if connected else "FAIL",
                "value": len(chain_nodes),
                "details": "single connected component" if connected else "missing or disconnected chain",
            }
        )
    internal_nodes = {
        node.nid for node in beam_model.beam_nodes if node.nid >= config.internal_structure_grid_id_offset
    }
    coupled_nodes = {
        connection.refgrid
        for connection in beam_model.modal_rbe3_connections
        if connection.refgrid in internal_nodes
    }
    missing_couplings = sorted(internal_nodes - coupled_nodes)
    rows.append(
        {
            "check": "internal_nodes_with_modal_rbe3",
            "status": "PASS" if not missing_couplings else "FAIL",
            "value": len(missing_couplings),
            "details": " ".join(str(nid) for nid in missing_couplings),
        }
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["check", "status", "value", "details"])
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] == "FAIL" for row in rows):
        raise ValueError(f"Internal skeleton connectivity checks failed; see {path}.")
    return path


def write_modal_result_csvs(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    diagnostics_dir: str | Path,
) -> tuple[Path, Path]:
    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    modes = np.asarray(getattr(eigenvectors, "modes", np.arange(1, eigenvectors.data.shape[0] + 1)))
    eigenvalues = np.asarray(getattr(eigenvectors, "eigns", np.zeros(len(modes))), dtype=float)
    cycles = np.asarray(getattr(eigenvectors, "mode_cycles", np.zeros(len(modes))), dtype=float)
    generalized_mass = np.asarray(
        getattr(eigenvectors, "generalized_mass", np.ones(len(modes))),
        dtype=float,
    )
    node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)

    labels: dict[int, str] = {}
    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    for node in mesh.nodes:
        labels.setdefault(node.structural_nid, component_by_zone[node.zone_name])
    if beam_model is not None:
        labels.update({node.nid: node.component_name for node in beam_model.beam_nodes})

    summary_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    for index, mode in enumerate(modes):
        eigenvalue = float(eigenvalues[index]) if index < len(eigenvalues) else 0.0
        frequency = float(cycles[index]) if index < len(cycles) and cycles[index] > 0.0 else sqrt(abs(eigenvalue)) / (2.0 * pi)
        summary_rows.append(
            {
                "mode": int(mode),
                "eigenvalue": eigenvalue,
                "frequency_hz": frequency,
                "period_s": 1.0 / frequency if frequency > 0.0 else "",
                "generalized_mass": generalized_mass[index] if index < len(generalized_mass) else "",
                "classification": "rigid" if frequency <= 0.1 else "elastic",
            }
        )
        values = np.asarray(eigenvectors.data[index, :, :6])
        translations = np.linalg.norm(values[:, :3], axis=1)
        rotations = np.linalg.norm(values[:, 3:6], axis=1)
        by_component: dict[str, list[int]] = defaultdict(list)
        for node_index, node_id in enumerate(node_ids):
            by_component[labels.get(int(node_id), "unknown")].append(node_index)
        for component_name, indices in sorted(by_component.items()):
            component_rows.append(
                {
                    "mode": int(mode),
                    "component": component_name,
                    "node_count": len(indices),
                    "max_translation": float(np.max(translations[indices])),
                    "max_rotation": float(np.max(rotations[indices])),
                }
            )

    output_dir = Path(diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "modal_summary.csv"
    component_path = output_dir / "modal_component_displacement.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with component_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(component_rows[0]))
        writer.writeheader()
        writer.writerows(component_rows)
    return summary_path, component_path
