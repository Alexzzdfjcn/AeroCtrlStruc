"""Diagnostics for the shell-and-internal-skeleton SOL 103 workflow."""

from __future__ import annotations

from Nastran.output_layout import result_path

from Nastran.output_layout import open_result, result_exists

import csv
from collections import defaultdict, deque
from math import atan2, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedSurfaceMesh
from Nastran.mass_model import resolve_modal_mass_distribution


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def _internal_point_margin(
    point: tuple[float, float, float],
    component_name: str,
    component_envelopes: dict[str, np.ndarray],
    config: ProjectConfig,
) -> float:
    equations = component_envelopes.get(component_name)
    if equations is None:
        return float("-inf")
    xyz = np.asarray(point, dtype=float)
    signed_distances = (equations[:, 0] * xyz[0] + equations[:, 1] * xyz[1]
                        + equations[:, 2] * xyz[2] + equations[:, 3])
    return -float(np.max(signed_distances))


def write_internal_structure_containment_csv(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    node_by_id = {node.nid: node for node in beam_model.beam_nodes}
    component_envelopes: dict[str, np.ndarray] = {}
    mesh_node_by_id = {node.structural_nid: node for node in mesh.nodes}
    for component in mesh.components:
        points = np.asarray([
            mesh_node_by_id[nid].xyz
            for nid in component.structural_node_ids
            if nid in mesh_node_by_id
        ], dtype=float)
        if len(points) >= 4:
            component_envelopes[component.component_name] = ConvexHull(points, qhull_options="QJ").equations

    first_failure = None
    margin_cache: dict[tuple[object, ...], float] = {}

    def add_samples(
        element_type: str,
        eid: int,
        component: str,
        owners: list[str],
        samples: list[tuple[float, float, float]],
    ) -> None:
        nonlocal first_failure
        for sample_index, point in enumerate(samples):
            method = 'convex_hull'
            if config.fuselage_longitudinal_box_enabled and (
                component.startswith('internal_fuselage_longitudinal_box')
                or component.startswith('internal_wing_root_carrythrough')
                or component.startswith('internal_horizontal_tail_root_carrythrough')
                or (component == 'internal_horizontal_tail_rib_panel' and 'fuselage' in owners)
                or (component.startswith('internal_control_surface_') and 'elev' in owners)
            ):
                key = ('surface', *point)
                if key not in margin_cache:
                    margin_cache[key] = beam_model.longitudinal_box_surface.margin(point)
                margin = margin_cache[key]
                method = 'triangle_surface_cross_section'
            else:
                margins = []
                for owner in owners:
                    key = (owner, *point)
                    if key not in margin_cache:
                        margin_cache[key] = _internal_point_margin(point, owner, component_envelopes, config)
                    margins.append(margin_cache[key])
                margin = max(margins, default=float('-inf'))
            row = {
                "element_type": element_type,
                "element_id": eid,
                "component": component,
                "owner_components": " ".join(owners),
                "sample_index": sample_index,
                "x": point[0],
                "y": point[1],
                "z": point[2],
                "containment_margin_m": margin,
                "containment_method": method,
                "status": (
                    "PASS"
                    if margin >= -config.internal_structure_containment_tolerance
                    else "FAIL"
                ),
            }
            writer.writerow(row)
            if row["status"] == "FAIL" and first_failure is None:
                first_failure = row

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["element_type", "element_id", "component", "owner_components", "sample_index",
                  "x", "y", "z", "containment_margin_m", "containment_method", "status"]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        sample_count = config.internal_structure_containment_samples_per_beam
        for element in beam_model.beam_elements:
            if element.eid not in beam_model.internal_element_owner_components:
                continue
            a = node_by_id[element.ga].xyz
            b = node_by_id[element.gb].xyz
            samples = [
                tuple(a[axis] + index / (sample_count - 1) * (b[axis] - a[axis]) for axis in range(3))
                for index in range(sample_count)
            ]
            add_samples(
                "CBEAM",
                element.eid,
                element.component_name,
                beam_model.internal_element_owner_components[element.eid],
                samples,
            )
        for element in beam_model.internal_shell_elements:
            points = [node_by_id[nid].xyz for nid in element.node_ids]
            samples = list(points)
            samples.extend(
                tuple(0.5 * (a[axis] + b[axis]) for axis in range(3))
                for a, b in zip(points, points[1:] + points[:1])
            )
            samples.append(tuple(sum(point[axis] for point in points) / len(points) for axis in range(3)))
            add_samples(
                "CTRIA3" if len(points) == 3 else "CQUAD4",
                element.eid,
                element.component_name,
                beam_model.internal_element_owner_components.get(element.eid, []),
                samples,
            )

    if first_failure is not None:
        first = first_failure
        raise ValueError(
            "Internal structure containment failed for "
            f"{first['element_type']} {first['element_id']} ({first['component']}) at "
            f"({first['x']:.6g}, {first['y']:.6g}, {first['z']:.6g}); "
            f"margin={first['containment_margin_m']:.6g} m. See {path}."
        )
    return result_path(path)


def write_internal_panel_quality_csv(
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    node_by_id = {node.nid: node for node in beam_model.beam_nodes}
    rows: list[dict[str, object]] = []
    for element in beam_model.internal_shell_elements:
        points = [node_by_id[nid].xyz for nid in element.node_ids]
        area, _ = _element_area_centroid(points)
        edge_lengths = [
            sqrt(sum((a[axis] - b[axis]) ** 2 for axis in range(3)))
            for a, b in zip(points, points[1:] + points[:1])
        ]
        aspect_ratio = max(edge_lengths) ** 2 / max(2.0 * area, 1.0e-16)
        rows.append(
            {
                "element_id": element.eid,
                "component": element.component_name,
                "node_count": len(points),
                "area_m2": area,
                "aspect_ratio": aspect_ratio,
                "area_status": "PASS" if area > 0.0 else "FAIL",
                "aspect_status": "PASS" if aspect_ratio <= 5.0 else "WARN",
            }
        )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["element_id", "component"]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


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
    distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    contributions: dict[
        str,
        list[tuple[float, tuple[float, float, float], str, tuple[float, float, float]]],
    ] = defaultdict(list)
    for item in distribution.contributions:
        contributions[item.component_name].append(
            (item.mass_kg, item.centroid_xyz, item.source, item.inertia_diagonal_kg_m2)
        )

    all_items = [item for items in contributions.values() for item in items]
    total_mass = distribution.total_mass_kg
    if total_mass <= 0.0:
        raise ValueError("SOL103 modal mass audit produced a non-positive total mass.")
    total_cg = tuple(
        sum(mass * centroid[index] for mass, centroid, _, _ in all_items) / total_mass
        for index in range(3)
    )
    inertia = [0.0, 0.0, 0.0]
    for mass, centroid, _, intrinsic_inertia in all_items:
        dx, dy, dz = (centroid[index] - total_cg[index] for index in range(3))
        inertia[0] += intrinsic_inertia[0] + mass * (dy * dy + dz * dz)
        inertia[1] += intrinsic_inertia[1] + mass * (dx * dx + dz * dz)
        inertia[2] += intrinsic_inertia[2] + mass * (dx * dx + dy * dy)

    rows: list[dict[str, object]] = []
    for component_name, items in sorted(contributions.items()):
        shell_mass = sum(mass for mass, _, source, _ in items if source == "shell")
        beam_mass = sum(mass for mass, _, source, _ in items if source == "beam")
        spar_web_mass = sum(mass for mass, _, source, _ in items if source == "spar_web")
        rib_panel_mass = sum(mass for mass, _, source, _ in items if source == "rib_panel")
        middeck_mass = sum(mass for mass, _, source, _ in items if source == "middeck")
        spar_cap_mass = sum(mass for mass, _, source, _ in items if source == "wing_box_spar_cap")
        nsm_mass = sum(mass for mass, _, source, _ in items if source == "nsm")
        conm2_mass = sum(
            mass for mass, _, source, _ in items if source in {"conm2", "fuselage_frame_conm2"}
        )
        frame_conm2_mass = sum(
            mass for mass, _, source, _ in items if source == "fuselage_frame_conm2"
        )
        bulkhead_mass = sum(
            mass for mass, _, source, _ in items if source == "internal_fuselage_bulkhead"
        )
        categorized_sources = {
            "shell",
            "beam",
            "spar_web",
            "rib_panel",
            "middeck",
            "wing_box_spar_cap",
            "nsm",
            "conm2",
            "fuselage_frame_conm2",
            "internal_fuselage_bulkhead",
        }
        other_internal_mass = sum(
            mass for mass, _, source, _ in items if source not in categorized_sources
        )
        component_mass = sum(mass for mass, _, _, _ in items)
        component_cg = tuple(
            sum(mass * centroid[index] for mass, centroid, _, _ in items) / component_mass
            for index in range(3)
        )
        rows.append(
            {
                "component": component_name,
                "shell_mass_kg": shell_mass,
                "beam_mass_kg": beam_mass,
                "spar_web_mass_kg": spar_web_mass,
                "rib_panel_mass_kg": rib_panel_mass,
                "middeck_mass_kg": middeck_mass,
                "spar_cap_mass_kg": spar_cap_mass,
                "nsm_mass_kg": nsm_mass,
                "conm2_mass_kg": conm2_mass,
                "fuselage_frame_conm2_mass_kg": frame_conm2_mass,
                "bulkhead_mass_kg": bulkhead_mass,
                "other_internal_mass_kg": other_internal_mass,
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
            "spar_web_mass_kg": sum(row["spar_web_mass_kg"] for row in rows),
            "rib_panel_mass_kg": sum(row["rib_panel_mass_kg"] for row in rows),
            "middeck_mass_kg": sum(row["middeck_mass_kg"] for row in rows),
            "spar_cap_mass_kg": sum(row["spar_cap_mass_kg"] for row in rows),
            "nsm_mass_kg": sum(row["nsm_mass_kg"] for row in rows),
            "conm2_mass_kg": sum(row["conm2_mass_kg"] for row in rows),
            "fuselage_frame_conm2_mass_kg": sum(row["fuselage_frame_conm2_mass_kg"] for row in rows),
            "bulkhead_mass_kg": sum(row["bulkhead_mass_kg"] for row in rows),
            "other_internal_mass_kg": sum(row["other_internal_mass_kg"] for row in rows),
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
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_fuselage_structure_summary_csv(
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Write the parameterized fuselage frame/longeron/bulkhead inventory."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for component_name, metadata_rows in sorted(beam_model.fuselage_frame_metadata_by_component.items()):
        frame_rows = beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
        for metadata, node_ids in zip(metadata_rows, frame_rows):
            rows.append(
                {
                    "record_type": "frame_station",
                    "component": component_name,
                    "station_index": int(metadata["station_index"]),
                    "x_fraction": metadata["x_fraction"],
                    "longitudinal_m": metadata["longitudinal"],
                    "node_count": len(node_ids),
                    "node_ids": " ".join(str(node_id) for node_id in node_ids),
                    "value": "",
                }
            )
    rows.extend(
        [
            {
                "record_type": "summary",
                "component": "fuselage",
                "station_index": "",
                "x_fraction": "",
                "longitudinal_m": "",
                "node_count": beam_model.internal_structure_summary.get("fuselage_frame_nodes", 0),
                "node_ids": "",
                "value": "frame_nodes",
            },
            {
                "record_type": "summary",
                "component": "fuselage",
                "station_index": "",
                "x_fraction": "",
                "longitudinal_m": "",
                "node_count": beam_model.internal_structure_summary.get("fuselage_frame_stations", 0),
                "node_ids": "",
                "value": "frame_stations",
            },
            {
                "record_type": "summary",
                "component": "fuselage",
                "station_index": "",
                "x_fraction": "",
                "longitudinal_m": "",
                "node_count": beam_model.internal_structure_summary.get("fuselage_longeron_count", 0),
                "node_ids": "",
                "value": "longerons",
            },
            {
                "record_type": "summary",
                "component": "fuselage",
                "station_index": "",
                "x_fraction": "",
                "longitudinal_m": "",
                "node_count": beam_model.internal_structure_summary.get("fuselage_bulkhead_count", 0),
                "node_ids": "",
                "value": "bulkheads",
            },
        ]
    )
    fieldnames = [
        "record_type",
        "component",
        "station_index",
        "x_fraction",
        "longitudinal_m",
        "node_count",
        "node_ids",
        "value",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_fuselage_frame_mass_distribution_csv(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Audit the 16 x 12 equivalent frame-node mass stations and closure."""
    distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    if config.fuselage_frame_mass_distribution == "distributed_element_nsm":
        return write_distributed_nsm_summary_csv(mesh, beam_model, config, output_path)
    mass_by_nid = {
        int(record["attachment_nid"]): float(record["mass_kg"])
        for record in distribution.frame_mass_records
    }
    angle_by_nid: dict[int, float] = {}
    station_by_nid: dict[int, int] = {}
    x_fraction_by_nid: dict[int, float] = {}
    component_by_nid: dict[int, str] = {}
    for component_name, metadata_rows in beam_model.fuselage_frame_metadata_by_component.items():
        frame_rows = beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
        for metadata, node_ids in zip(metadata_rows, frame_rows):
            for sector_index, node_id in enumerate(node_ids):
                angle_by_nid[node_id] = float(config.fuselage_longeron_angles_deg[sector_index])
                station_by_nid[node_id] = int(metadata["station_index"])
                x_fraction_by_nid[node_id] = float(metadata["x_fraction"])
                component_by_nid[node_id] = component_name
    rows: list[dict[str, object]] = []
    for node_id in sorted(angle_by_nid):
        node = next(node for node in beam_model.beam_nodes if node.nid == node_id)
        rows.append(
            {
                "component": component_by_nid[node_id],
                "station_index": station_by_nid[node_id],
                "sector_index": int(config.fuselage_longeron_angles_deg.index(angle_by_nid[node_id])),
                "x_fraction": x_fraction_by_nid[node_id],
                "angle_deg": angle_by_nid[node_id],
                "attachment_nid": node_id,
                "mass_kg": mass_by_nid.get(node_id, 0.0),
                "x_m": node.xyz[0],
                "y_m": node.xyz[1],
                "z_m": node.xyz[2],
            }
        )
    total_frame_mass = sum(mass_by_nid.values())
    expected_frame_mass = sum(distribution.component_frame_mass_kg.values())
    rows.append(
        {
            "component": "TOTAL",
            "station_index": "",
            "sector_index": "",
            "x_fraction": "",
            "angle_deg": "",
            "attachment_nid": "",
            "mass_kg": total_frame_mass,
            "x_m": "",
            "y_m": "",
            "z_m": "",
        }
    )
    rows.append(
        {
            "component": "EXPECTED_FRAME_MASS",
            "station_index": "",
            "sector_index": "",
            "x_fraction": "",
            "angle_deg": "",
            "attachment_nid": "",
            "mass_kg": expected_frame_mass,
            "x_m": "",
            "y_m": "",
            "z_m": "",
        }
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "component",
        "station_index",
        "sector_index",
        "x_fraction",
        "angle_deg",
        "attachment_nid",
        "mass_kg",
        "x_m",
        "y_m",
        "z_m",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if abs(total_frame_mass - expected_frame_mass) > 1.0e-6 * max(expected_frame_mass, 1.0):
        raise ValueError("Fuselage frame-node mass distribution is not closed.")
    return result_path(path)


def write_distributed_nsm_summary_csv(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    records = list(distribution.distributed_nsm_records)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "component",
        "target_eid",
        "target_component",
        "measure_m_or_m2",
        "nsm_kg_per_m_or_m2",
        "mass_kg",
        "centroid_x_m",
        "centroid_y_m",
        "centroid_z_m",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        writer.writerow(
            {
                "component": "TOTAL",
                "mass_kg": sum(float(record["mass_kg"]) for record in records),
            }
        )
    expected = sum(distribution.component_frame_mass_kg.values())
    actual = sum(float(record["mass_kg"]) for record in records)
    if abs(actual - expected) > 1.0e-6 * max(expected, 1.0):
        raise ValueError("Distributed fuselage NSM is not closed.")
    return result_path(path)


def write_skeleton_connectivity_csv(
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
    mesh: PreparedSurfaceMesh | None = None,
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
    for element in beam_model.internal_shell_elements:
        for node_a, node_b in zip(element.node_ids, element.node_ids[1:] + element.node_ids[:1]):
            graph[node_a].add(node_b)
            graph[node_b].add(node_a)
    for connection in beam_model.modal_rbe3_connections:
        for nid in connection.independent_nids:
            graph.setdefault(connection.refgrid, set()).add(nid)
            graph.setdefault(nid, set()).add(connection.refgrid)
    for connection in beam_model.modal_rbe2_connections:
        for nid in connection.dependent_nids:
            graph.setdefault(connection.independent_nid, set()).add(nid)
            graph.setdefault(nid, set()).add(connection.independent_nid)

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
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)
        connected = bool(chain_nodes) and chain_nodes.issubset(visited)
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
    rbe3_coupled_nodes = {
        connection.refgrid
        for connection in beam_model.modal_rbe3_connections
        if connection.refgrid in internal_nodes
    }
    rbe2_coupled_nodes = {
        connection.independent_nid
        for connection in beam_model.modal_rbe2_connections
        if connection.independent_nid in internal_nodes
    }
    connected_internal_nodes = {node_id for node_id in internal_nodes if graph.get(node_id)}
    missing_couplings = sorted(
        internal_nodes - connected_internal_nodes - rbe3_coupled_nodes - rbe2_coupled_nodes
    )
    rows.append(
        {
            "check": "internal_nodes_connected_or_coupled",
            "status": "PASS" if not missing_couplings else "FAIL",
            "value": len(missing_couplings),
            "details": " ".join(str(nid) for nid in missing_couplings),
        }
    )
    dependent_nids = [
        nid
        for connection in beam_model.modal_rbe2_connections
        for nid in connection.dependent_nids
    ]
    duplicate_dependents = sorted(
        nid for nid in set(dependent_nids) if dependent_nids.count(nid) > 1
    )
    rows.append(
        {
            "check": "wing_box_rbe2_dependent_dof_unique",
            "status": "PASS" if not duplicate_dependents else "FAIL",
            "value": len(duplicate_dependents),
            "details": " ".join(str(nid) for nid in duplicate_dependents),
        }
    )

    frame_rows_by_component = beam_model.fuselage_frame_nodes_by_component
    if frame_rows_by_component:
        expected_station_count = len(config.fuselage_frame_x_fractions)
        expected_sector_count = (
            config.fuselage_frame_circumferential_divisions
            if config.fuselage_structure_refinement_enabled
            else max(4, len(config.fuselage_longeron_angles_deg))
        )
        actual_station_count = sum(len(rows_for_component) for rows_for_component in frame_rows_by_component.values())
        malformed_rows = [
            (component_name, station_index, len(node_ids))
            for component_name, rows_for_component in frame_rows_by_component.items()
            for station_index, node_ids in enumerate(rows_for_component)
            if len(node_ids) != expected_sector_count
        ]
        rows.append(
            {
                "check": "fuselage_frame_station_count",
                "status": "PASS" if actual_station_count == expected_station_count else "FAIL",
                "value": actual_station_count,
                "details": f"expected {expected_station_count}",
            }
        )
        rows.append(
            {
                "check": "fuselage_frame_row_shape",
                "status": "PASS" if not malformed_rows else "FAIL",
                "value": len(malformed_rows),
                "details": " ".join(
                    f"{component}:{station}={count}"
                    for component, station, count in malformed_rows
                ),
            }
        )
        frame_node_ids = {
            node_id
            for rows_for_component in frame_rows_by_component.values()
            for node_ids in rows_for_component
            for node_id in node_ids
        }
        expected_frame_node_count = expected_station_count * expected_sector_count
        rows.append(
            {
                "check": "fuselage_frame_node_uniqueness",
                "status": "PASS" if len(frame_node_ids) == expected_frame_node_count else "FAIL",
                "value": len(frame_node_ids),
                "details": f"expected {expected_frame_node_count}",
            }
        )
        fuselage_internal_nodes = {
            node.nid
            for node in beam_model.beam_nodes
            if node.component_name.startswith("internal_fuselage_")
        }
        visited_fuselage: set[int] = set()
        if fuselage_internal_nodes:
            start = next(iter(fuselage_internal_nodes))
            queue = deque([start])
            visited_fuselage.add(start)
            while queue:
                node_id = queue.popleft()
                for neighbor in graph.get(node_id, set()):
                    if neighbor not in visited_fuselage:
                        visited_fuselage.add(neighbor)
                        queue.append(neighbor)
        rows.append(
            {
                "check": "fuselage_internal_graph_connected",
                "status": "PASS" if fuselage_internal_nodes.issubset(visited_fuselage) else "FAIL",
                "value": len(fuselage_internal_nodes - visited_fuselage),
                "details": "single connected component" if fuselage_internal_nodes.issubset(visited_fuselage) else "isolated fuselage skeleton nodes",
            }
        )

    if mesh is not None:
        component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
        component_points: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for node in mesh.nodes:
            component_name = component_by_zone.get(node.zone_name)
            if component_name is not None:
                component_points[component_name].append(node.xyz)
        component_bounds = {
            component_name: tuple(
                (min(point[index] for point in points), max(point[index] for point in points))
                for index in range(3)
            )
            for component_name, points in component_points.items()
            if points
        }

        def candidate_components(node: BeamNode) -> list[str]:
            owners = beam_model.internal_node_owner_components.get(node.nid)
            if owners:
                return owners
            if node.component_name.startswith("internal_fuselage_"):
                return ["fuselage"]
            if node.component_name.startswith("internal_wing_chain_"):
                chain_name = node.component_name.removeprefix("internal_wing_chain_")
                for chain in config.wing_skeleton_chains:
                    if f"{chain[0]}_{chain[1]}" == chain_name:
                        return list(chain)
            if node.component_name.startswith("internal_wing_"):
                return [node.component_name.removeprefix("internal_wing_")]
            return [node.component_name]

        outside_nodes: list[int] = []
        tolerance = max(config.beam_attach_tolerance, 1.0e-8)
        for node in beam_model.beam_nodes:
            bounds = [component_bounds[name] for name in candidate_components(node) if name in component_bounds]
            if not bounds:
                continue
            combined_bounds = tuple(
                (
                    min(item[axis][0] for item in bounds),
                    max(item[axis][1] for item in bounds),
                )
                for axis in range(3)
            )
            if any(
                coordinate < lower - tolerance or coordinate > upper + tolerance
                for coordinate, (lower, upper) in zip(node.xyz, combined_bounds)
            ):
                outside_nodes.append(node.nid)
        rows.append(
            {
                "check": "internal_nodes_inside_component_bounds",
                "status": "PASS" if not outside_nodes else "FAIL",
                "value": len(outside_nodes),
                "details": " ".join(str(node_id) for node_id in outside_nodes),
            }
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["check", "status", "value", "details"])
        writer.writeheader()
        writer.writerows(rows)
    if any(row["status"] == "FAIL" for row in rows):
        raise ValueError(f"Internal skeleton connectivity checks failed; see {path}.")
    return result_path(path)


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
    localization_rows: list[dict[str, object]] = []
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
        maximum_index = int(np.argmax(translations))
        p95_translation = float(np.percentile(translations, 95.0))
        localization_rows.append(
            {
                "mode": int(mode),
                "frequency_hz": frequency,
                "max_node": int(node_ids[maximum_index]),
                "max_node_component": labels.get(int(node_ids[maximum_index]), "unknown"),
                "max_translation": float(translations[maximum_index]),
                "p95_translation": p95_translation,
                "max_to_p95_ratio": (
                    float(translations[maximum_index]) / p95_translation
                    if p95_translation > 0.0
                    else 0.0
                ),
            }
        )
        by_component: dict[str, list[int]] = defaultdict(list)
        for node_index, node_id in enumerate(node_ids):
            by_component[labels.get(int(node_id), "unknown")].append(node_index)
        for component_name, indices in sorted(by_component.items()):
            component_translations = translations[indices]
            component_p95 = float(np.percentile(component_translations, 95.0))
            component_max = float(np.max(component_translations))
            component_rows.append(
                {
                    "mode": int(mode),
                    "component": component_name,
                    "node_count": len(indices),
                    "max_translation": component_max,
                    "p95_translation": component_p95,
                    "max_to_p95_ratio": component_max / component_p95 if component_p95 > 0.0 else 0.0,
                    "max_rotation": float(np.max(rotations[indices])),
                }
            )

    output_dir = Path(diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "modal_summary.csv"
    component_path = output_dir / "modal_component_displacement.csv"
    localization_path = output_dir / "modal_localization_summary.csv"
    with open_result(summary_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with open_result(component_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(component_rows[0]))
        writer.writeheader()
        writer.writerows(component_rows)
    with open_result(localization_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(localization_rows[0]))
        writer.writeheader()
        writer.writerows(localization_rows)
    return summary_path, component_path


def write_tail_internal_mode_summary_csv(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Compare horizontal-tail internal motion with the surrounding tail skin."""
    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    modes = np.asarray(getattr(eigenvectors, "modes", np.arange(1, eigenvectors.data.shape[0] + 1)))
    frequencies = np.asarray(getattr(eigenvectors, "mode_cycles", np.zeros(len(modes))), dtype=float)
    result_node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)
    result_index = {int(nid): index for index, nid in enumerate(result_node_ids)}

    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    shell_nodes_by_component: dict[str, list[object]] = defaultdict(list)
    for node in mesh.nodes:
        component = component_by_zone.get(node.zone_name, node.zone_name)
        if component in {"l_tail", "r_tail"} and node.structural_nid in result_index:
            shell_nodes_by_component[component].append(node)
    internal_nodes_by_component: dict[str, list[object]] = defaultdict(list)
    for node in beam_model.beam_nodes:
        if not node.component_name.startswith("internal_horizontal_tail_"):
            continue
        for owner in beam_model.internal_node_owner_components.get(node.nid, []):
            if owner in {"l_tail", "r_tail"} and node.nid in result_index:
                internal_nodes_by_component[owner].append(node)

    energy_by_mode: dict[int, dict[str, float]] = defaultdict(dict)
    energy_path = config.diagnostics_dir_path / "wing_box_strain_energy_summary.csv"
    if result_exists(energy_path):
        with open_result(energy_path, "r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                group = row["element_group"]
                if group.startswith("tail_"):
                    energy_by_mode[int(row["mode"])][group] = float(row["strain_energy_fraction"])

    rows: list[dict[str, object]] = []
    for component in ("l_tail", "r_tail"):
        shell_nodes = shell_nodes_by_component.get(component, [])
        internal_nodes = internal_nodes_by_component.get(component, [])
        if not shell_nodes or not internal_nodes:
            continue
        shell_points = np.asarray([node.xyz for node in shell_nodes], dtype=float)
        tree = cKDTree(shell_points)
        neighbor_count = min(6, len(shell_nodes))
        interpolation: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for node in internal_nodes:
            distances, indices = tree.query(np.asarray(node.xyz), k=neighbor_count)
            distances = np.atleast_1d(np.asarray(distances, dtype=float))
            indices = np.atleast_1d(np.asarray(indices, dtype=int))
            weights = 1.0 / np.maximum(distances, 1.0e-9)
            weights /= np.sum(weights)
            interpolation[node.nid] = (
                np.asarray([result_index[shell_nodes[index].structural_nid] for index in indices]),
                weights,
            )
        shell_result_indices = np.asarray(
            [result_index[node.structural_nid] for node in shell_nodes], dtype=int
        )
        for mode_index, mode in enumerate(modes):
            vectors = np.asarray(eigenvectors.data[mode_index, :, :3], dtype=float)
            shell_magnitudes = np.linalg.norm(vectors[shell_result_indices], axis=1)
            shell_p95 = float(np.percentile(shell_magnitudes, 95.0))
            internal_magnitudes: list[float] = []
            relative_magnitudes: list[float] = []
            node_ids: list[int] = []
            for node in internal_nodes:
                internal_vector = vectors[result_index[node.nid]]
                neighbor_indices, weights = interpolation[node.nid]
                skin_vector = np.sum(vectors[neighbor_indices] * weights[:, None], axis=0)
                internal_magnitudes.append(float(np.linalg.norm(internal_vector)))
                relative_magnitudes.append(float(np.linalg.norm(internal_vector - skin_vector)))
                node_ids.append(node.nid)
            maximum_index = int(np.argmax(internal_magnitudes))
            internal_p95 = float(np.percentile(internal_magnitudes, 95.0))
            relative_p95 = float(np.percentile(relative_magnitudes, 95.0))
            localization_ratio = (
                internal_magnitudes[maximum_index] / internal_p95
                if internal_p95 > 0.0 else 0.0
            )
            energy_values = energy_by_mode.get(int(mode), {})
            dominant_group, dominant_fraction = max(
                energy_values.items(), default=("", 0.0), key=lambda item: item[1]
            )
            rows.append({
                "mode": int(mode),
                "frequency_hz": float(frequencies[mode_index]) if mode_index < len(frequencies) else 0.0,
                "component": component,
                "internal_node_count": len(internal_nodes),
                "max_internal_translation": internal_magnitudes[maximum_index],
                "p95_internal_translation": internal_p95,
                "internal_max_to_p95_ratio": localization_ratio,
                "max_relative_to_skin_translation": max(relative_magnitudes, default=0.0),
                "p95_relative_to_skin_translation": relative_p95,
                "max_relative_to_skin_over_skin_p95": (
                    max(relative_magnitudes, default=0.0) / shell_p95 if shell_p95 > 0.0 else 0.0
                ),
                "max_internal_node": node_ids[maximum_index],
                "dominant_tail_internal_energy_group": dominant_group,
                "dominant_tail_internal_energy_fraction": dominant_fraction,
                "status": (
                    "FAIL"
                    if 7 <= int(mode) <= 20
                    and (
                        localization_ratio > 5.0
                        or (
                            max(relative_magnitudes, default=0.0) / shell_p95
                            if shell_p95 > 0.0 else 0.0
                        ) > config.tail_internal_relative_motion_limit
                    )
                    else "PASS"
                ),
            })

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else ["mode", "component", "status"]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_pynastran_performance_summary_csv(
    bdf_path: str | Path,
    op2_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Record parser timings separately from pyNastran GUI/VTK construction time."""
    from time import perf_counter
    from pyNastran.bdf.bdf import read_bdf
    from pyNastran.op2.op2 import OP2

    bdf_path = Path(bdf_path)
    op2_path = Path(op2_path)
    started = perf_counter()
    model = read_bdf(str(bdf_path), xref=True, validate=False, debug=False)
    bdf_seconds = perf_counter() - started
    started = perf_counter()
    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    op2_seconds = perf_counter() - started
    deck_paths = {
        Path(filename).resolve()
        for filename in model.active_filenames
        if result_exists(Path(filename))
    }
    deck_paths.add(bdf_path.resolve())
    included_bdf_paths = [path for path in deck_paths if path != bdf_path.resolve()]
    row = {
        "main_bdf_bytes": bdf_path.stat().st_size,
        "included_bdf_bytes": sum(path.stat().st_size for path in included_bdf_paths),
        "complete_bdf_bytes": bdf_path.stat().st_size + sum(
            path.stat().st_size for path in included_bdf_paths
        ),
        "deck_file_count": len(deck_paths),
        "op2_bytes": op2_path.stat().st_size,
        "grid_count": len(model.nodes),
        "structural_element_count": len(model.elements),
        "rigid_element_count": len(model.rigid_elements),
        "bdf_parse_xref_seconds": bdf_seconds,
        "op2_read_seconds": op2_seconds,
        "gui_time_interpretation": "GUI time also includes VTK geometry and result mapping",
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return result_path(path)


def write_wing_skin_bulging_summary_csv(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    if beam_model is None:
        raise ValueError("Wing-skin bulging diagnostics require an internal structure model.")
    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    mode_numbers = np.asarray(getattr(eigenvectors, "modes", np.arange(1, eigenvectors.data.shape[0] + 1)))
    result_node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)
    result_index = {int(nid): index for index, nid in enumerate(result_node_ids)}
    longitudinal_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["longitudinal"]]
    lateral_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["lateral"]]
    vertical_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["vertical"]]
    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    unique_shell_nodes = {node.structural_nid: node for node in mesh.nodes}
    station_rows_by_chain: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in beam_model.internal_structure_station_rows:
        if (
            row.get("front_lower_grid", "") != ""
            and "fixed_component" in row
            and "morph_component" in row
            and "lateral" in row
        ):
            station_rows_by_chain[str(row["chain"])].append(row)

    rows: list[dict[str, object]] = []
    for chain_name, station_rows in sorted(station_rows_by_chain.items()):
        stations = sorted(station_rows, key=lambda row: int(row["station_index"]))
        component_names = {str(stations[0]["fixed_component"]), str(stations[0]["morph_component"])}
        shell_nodes = [
            node
            for node in unique_shell_nodes.values()
            if component_by_zone.get(node.zone_name) in component_names and node.structural_nid in result_index
        ]
        if not shell_nodes:
            continue
        station_lateral = [float(row["lateral"]) for row in stations]
        required_grid_fields = (
            "front_lower_grid",
            "front_upper_grid",
            "rear_lower_grid",
            "rear_upper_grid",
        )
        for mode_index, mode_number in enumerate(mode_numbers):
            vectors = np.asarray(eigenvectors.data[mode_index, :, :3], dtype=float)
            global_scale = float(np.max(np.linalg.norm(vectors, axis=1)))
            shell_magnitudes = [
                float(np.linalg.norm(vectors[result_index[node.structural_nid]]))
                for node in shell_nodes
            ]
            scale = max(shell_magnitudes, default=0.0)
            participation_ratio = scale / global_scale if global_scale > 0.0 else 0.0
            residual_records: list[tuple[float, int, int]] = []
            for node in shell_nodes:
                lateral = node.xyz[lateral_index]
                if lateral < min(station_lateral) or lateral > max(station_lateral):
                    continue
                interval = min(
                    range(len(stations) - 1),
                    key=lambda index: abs(
                        lateral
                        - 0.5 * (station_lateral[index] + station_lateral[index + 1])
                    ),
                )
                station_a = stations[interval]
                station_b = stations[interval + 1]
                lateral_a = float(station_a["lateral"])
                lateral_b = float(station_b["lateral"])
                span_fraction = (
                    (lateral - lateral_a) / (lateral_b - lateral_a)
                    if lateral_b != lateral_a
                    else 0.0
                )
                span_fraction = min(1.0, max(0.0, span_fraction))
                x_le = (1.0 - span_fraction) * float(station_a["x_le"]) + span_fraction * float(station_b["x_le"])
                x_te = (1.0 - span_fraction) * float(station_a["x_te"]) + span_fraction * float(station_b["x_te"])
                chord_fraction = (
                    (node.xyz[longitudinal_index] - x_le) / (x_te - x_le)
                    if x_te != x_le
                    else 0.5
                )
                chord_fraction = min(1.0, max(0.0, chord_fraction))
                front_spar_fraction = float(
                    station_a.get("front_spar_fraction", min(config.wing_box_spar_chord_fractions))
                )
                rear_spar_fraction = float(
                    station_a.get("rear_spar_fraction", max(config.wing_box_spar_chord_fractions))
                )
                if not front_spar_fraction <= chord_fraction <= rear_spar_fraction:
                    continue
                box_chord_fraction = (
                    (chord_fraction - front_spar_fraction)
                    / (rear_spar_fraction - front_spar_fraction)
                )
                vertical_mid = (1.0 - span_fraction) * float(station_a["vertical"]) + span_fraction * float(station_b["vertical"])
                suffix = "upper_grid" if node.xyz[vertical_index] >= vertical_mid else "lower_grid"
                front_field = f"front_{suffix}"
                rear_field = f"rear_{suffix}"
                if any(int(station[field]) not in result_index for station in (station_a, station_b) for field in required_grid_fields):
                    continue
                front_motion = (
                    (1.0 - span_fraction) * vectors[result_index[int(station_a[front_field])]]
                    + span_fraction * vectors[result_index[int(station_b[front_field])]]
                )
                rear_motion = (
                    (1.0 - span_fraction) * vectors[result_index[int(station_a[rear_field])]]
                    + span_fraction * vectors[result_index[int(station_b[rear_field])]]
                )
                predicted = (
                    (1.0 - box_chord_fraction) * front_motion
                    + box_chord_fraction * rear_motion
                )
                actual = vectors[result_index[node.structural_nid]]
                residual_records.append(
                    (float(np.linalg.norm(actual - predicted)), node.structural_nid, interval)
                )
            residual_values = np.asarray([record[0] for record in residual_records], dtype=float)
            maximum = max(residual_records, default=(0.0, 0, 0), key=lambda record: record[0])
            rows.append(
                {
                    "mode": int(mode_number),
                    "chain": chain_name,
                    "node_count": len(residual_records),
                    "max_translation": scale,
                    "global_max_translation": global_scale,
                    "wing_participation_ratio": participation_ratio,
                    "max_residual": maximum[0],
                    "p95_residual": float(np.percentile(residual_values, 95.0)) if len(residual_values) else 0.0,
                    "bulging_index": maximum[0] / scale if scale > 0.0 else 0.0,
                    "evaluated_for_acceptance": "YES",
                    "max_residual_node": maximum[1],
                    "nearest_station_interval": maximum[2],
                }
            )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "chain",
        "node_count",
        "max_translation",
        "global_max_translation",
        "wing_participation_ratio",
        "max_residual",
        "p95_residual",
        "bulging_index",
        "evaluated_for_acceptance",
        "max_residual_node",
        "nearest_station_interval",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_fuselage_skin_bulging_summary_csv(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Measure shell motion left after interpolation between fuselage frames."""
    if beam_model is None or not beam_model.fuselage_frame_nodes_by_component:
        raise ValueError("Fuselage-skin bulging diagnostics require refined fuselage frame data.")
    from bisect import bisect_right
    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    mode_numbers = np.asarray(
        getattr(eigenvectors, "modes", np.arange(1, eigenvectors.data.shape[0] + 1))
    )
    result_node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)
    result_index = {int(nid): index for index, nid in enumerate(result_node_ids)}
    longitudinal_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["longitudinal"]]
    lateral_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["lateral"]]
    vertical_index = {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map["vertical"]]
    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    fuselage_shell_nodes = {
        node.structural_nid: node
        for node in mesh.nodes
        if component_by_zone.get(node.zone_name) == "fuselage"
        and node.structural_nid in result_index
    }
    frame_node_ids = {
        node_id
        for rows_for_component in beam_model.fuselage_frame_nodes_by_component.values()
        for row in rows_for_component
        for node_id in row
    }
    frame_connections = {
        connection.refgrid: connection
        for connection in beam_model.modal_rbe3_connections
        if connection.refgrid in frame_node_ids
    }
    rows: list[dict[str, object]] = []
    for component_name, metadata_rows in sorted(beam_model.fuselage_frame_metadata_by_component.items()):
        frame_rows = beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
        if not metadata_rows or not frame_rows:
            continue
        station_x = [float(metadata["longitudinal"]) for metadata in metadata_rows]
        shell_nodes = list(fuselage_shell_nodes.values())
        for mode_index, mode_number in enumerate(mode_numbers):
            vectors = np.asarray(eigenvectors.data[mode_index, :, :3], dtype=float)
            # The generated frame GRID is a reference point of an RBE3, not a
            # point on the skin.  Use the attached shell motion as the frame
            # reference so this metric measures residual skin deformation
            # instead of the geometric offset between frame and skin.
            frame_support_vectors: dict[int, np.ndarray] = {}
            for frame_nid, connection in frame_connections.items():
                support_indices = [
                    result_index[nid]
                    for nid in connection.independent_nids
                    if nid in result_index
                ]
                if support_indices:
                    frame_support_vectors[frame_nid] = np.mean(
                        vectors[support_indices],
                        axis=0,
                    )
            global_scale = float(np.max(np.linalg.norm(vectors, axis=1)))
            shell_magnitudes = [
                float(np.linalg.norm(vectors[result_index[node.structural_nid]]))
                for node in shell_nodes
            ]
            scale = max(shell_magnitudes, default=0.0)
            participation_ratio = scale / global_scale if global_scale > 0.0 else 0.0
            residual_records: list[tuple[float, int, int]] = []
            for node in shell_nodes:
                x_value = node.xyz[longitudinal_index]
                if x_value < station_x[0] or x_value > station_x[-1]:
                    continue
                if len(station_x) == 1:
                    interval = 0
                    span_fraction = 0.0
                elif x_value <= station_x[0]:
                    interval = 0
                    span_fraction = 0.0
                elif x_value >= station_x[-1]:
                    interval = len(station_x) - 2
                    span_fraction = 1.0
                else:
                    interval = max(0, min(len(station_x) - 2, bisect_right(station_x, x_value) - 1))
                    denominator = station_x[interval + 1] - station_x[interval]
                    span_fraction = (x_value - station_x[interval]) / denominator if denominator else 0.0
                station_a = metadata_rows[interval]
                station_b = metadata_rows[min(interval + 1, len(metadata_rows) - 1)]
                row_a = frame_rows[interval]
                row_b = frame_rows[min(interval + 1, len(frame_rows) - 1)]

                def nearest_sector(metadata: dict[str, float]) -> int:
                    angle = atan2(
                        (node.xyz[vertical_index] - metadata["center_vertical"])
                        / max(metadata["radius_vertical"], 1.0e-9),
                        (node.xyz[lateral_index] - metadata["center_lateral"])
                        / max(metadata["radius_lateral"], 1.0e-9),
                    ) % (2.0 * pi)
                    return min(
                        range(len(row_a)),
                        key=lambda index: abs(
                            ((angle - 2.0 * pi * index / len(row_a) + pi) % (2.0 * pi))
                            - pi
                        ),
                    )

                sector_a = nearest_sector(station_a)
                sector_b = nearest_sector(station_b)
                beam_a = row_a[sector_a]
                beam_b = row_b[sector_b]
                if beam_a not in result_index or beam_b not in result_index:
                    continue
                motion_a = frame_support_vectors.get(beam_a, vectors[result_index[beam_a]])
                motion_b = frame_support_vectors.get(beam_b, vectors[result_index[beam_b]])
                predicted = (
                    (1.0 - span_fraction) * motion_a
                    + span_fraction * motion_b
                )
                actual = vectors[result_index[node.structural_nid]]
                residual_records.append(
                    (float(np.linalg.norm(actual - predicted)), node.structural_nid, interval)
                )
            residual_values = np.asarray([record[0] for record in residual_records], dtype=float)
            maximum = max(residual_records, default=(0.0, 0, 0), key=lambda record: record[0])
            rows.append(
                {
                    "mode": int(mode_number),
                    "component": component_name,
                    "node_count": len(residual_records),
                    "max_translation": scale,
                    "global_max_translation": global_scale,
                    "fuselage_participation_ratio": participation_ratio,
                    "reference_motion_model": "rbe3_shell_support",
                    "max_residual": maximum[0],
                    "p95_residual": float(np.percentile(residual_values, 95.0)) if len(residual_values) else 0.0,
                    "bulging_index": maximum[0] / scale if scale > 0.0 else 0.0,
                    "evaluated_for_acceptance": "YES",
                    "max_residual_node": maximum[1],
                    "nearest_station_interval": maximum[2],
                }
            )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "component",
        "node_count",
        "max_translation",
        "global_max_translation",
        "fuselage_participation_ratio",
        "reference_motion_model",
        "max_residual",
        "p95_residual",
        "bulging_index",
        "evaluated_for_acceptance",
        "max_residual_node",
        "nearest_station_interval",
    ]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_modal_effective_mass_csv(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Estimate X/Y/Z translational effective mass from the generated mass model."""
    from pyNastran.op2.op2 import OP2

    distribution = resolve_modal_mass_distribution(mesh, beam_model, config)
    total_mass = distribution.total_mass_kg
    if total_mass <= 0.0:
        raise ValueError("Effective-mass audit requires a positive modal mass.")
    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    mode_numbers = np.asarray(
        getattr(eigenvectors, "modes", np.arange(1, eigenvectors.data.shape[0] + 1))
    )
    frequencies = np.asarray(getattr(eigenvectors, "mode_cycles", np.zeros(len(mode_numbers))), dtype=float)
    result_node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)
    masses = np.asarray(
        [distribution.nodal_translational_mass_kg.get(int(node_id), 0.0) for node_id in result_node_ids],
        dtype=float,
    )
    effective_by_direction = [0.0, 0.0, 0.0]
    rows: list[dict[str, object]] = []
    for mode_index, mode_number in enumerate(mode_numbers):
        vectors = np.asarray(eigenvectors.data[mode_index, :, :3], dtype=float)
        effective_mass: list[float] = []
        for direction in range(3):
            phi = vectors[:, direction]
            denominator = float(np.sum(masses * phi * phi))
            numerator = float(np.sum(masses * phi))
            value = numerator * numerator / denominator if denominator > 0.0 else 0.0
            effective_mass.append(value)
            effective_by_direction[direction] += value
        rows.append(
            {
                "mode": int(mode_number),
                "frequency_hz": float(frequencies[mode_index]) if mode_index < len(frequencies) else "",
                "effective_mass_x_kg": effective_mass[0],
                "effective_mass_y_kg": effective_mass[1],
                "effective_mass_z_kg": effective_mass[2],
                "effective_mass_fraction_x": effective_mass[0] / total_mass,
                "effective_mass_fraction_y": effective_mass[1] / total_mass,
                "effective_mass_fraction_z": effective_mass[2] / total_mass,
                "cumulative_fraction_x": effective_by_direction[0] / total_mass,
                "cumulative_fraction_y": effective_by_direction[1] / total_mass,
                "cumulative_fraction_z": effective_by_direction[2] / total_mass,
            }
        )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    maximum_cumulative = max(
        (
            float(row[field])
            for row in rows
            for field in ("cumulative_fraction_x", "cumulative_fraction_y", "cumulative_fraction_z")
        ),
        default=0.0,
    )
    if maximum_cumulative > 1.0 + 1.0e-3:
        with open_result(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["status", "reason", "maximum_raw_cumulative_fraction"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "status": "UNAVAILABLE",
                    "reason": "consistent PSHELL/PBEAM/NSM/rotary mass participation is required",
                    "maximum_raw_cumulative_fraction": maximum_cumulative,
                }
            )
        return result_path(path)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def _modal_energy_records(result):
    """Yield matching (mode, element, energy) rows, excluding OP2 totals."""
    ids = np.asarray(getattr(result, "element", []), dtype=np.int64)
    data = np.asarray(getattr(result, "data", []))
    if data.ndim != 3 or not ids.size:
        return
    if ids.ndim == 1 and len(ids) == data.shape[1]:
        ids = np.broadcast_to(ids, data.shape[:2])
    elif ids.shape != data.shape[:2]:
        raise ValueError(f"Unexpected modal energy ID shape {ids.shape} for data {data.shape}.")
    modes = np.asarray(getattr(result, "modes", np.arange(1, data.shape[0] + 1)))
    for mode_index, mode in enumerate(modes):
        for eid, values in zip(ids[mode_index], data[mode_index]):
            if int(eid) <= 0 or int(eid) == 100000000:
                continue
            value = float(values[0])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite strain energy for mode {mode}, element {eid}.")
            yield int(mode), int(eid), value


def write_wing_box_strain_energy_summary_csv(
    op2_path: str | Path,
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    output_path: str | Path,
) -> Path:
    """Write modal strain-energy shares for skins and wing-box members."""
    if beam_model is None:
        raise ValueError("Wing-box strain-energy diagnostics require an internal structure model.")
    from pyNastran.op2.op2 import OP2

    skin_group_by_component = {
        "fuselage": "fuselage_skin",
        "l_wing": "fixed_wing_skin",
        "r_wing": "fixed_wing_skin",
        "l_m_wing": "morph_wing_skin",
        "r_m_wing": "morph_wing_skin",
        "l_ctsurf": "control_surface_skin",
        "r_ctsurf": "control_surface_skin",
        "l_aileron": "control_surface_skin",
        "r_aileron": "control_surface_skin",
        "elev": "elev_skin",
        "l_tail": "tail_skin",
        "r_tail": "tail_skin",
    }
    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    element_group = {
        element.structural_eid: skin_group_by_component.get(
            component_by_zone.get(element.zone_name, ""),
            f"{component_by_zone.get(element.zone_name, 'unknown')}_skin",
        )
        for element in mesh.elements
    }
    for element in beam_model.internal_shell_elements:
        group = {
            "internal_wing_spar_web": "spar_web",
            "internal_wing_rib_panel": "rib_panel",
            "internal_wing_middeck": "middeck",
            "internal_control_surface_spar_web": "control_surface_spar_web",
            "internal_control_surface_rib_panel": "control_surface_rib_panel",
            "internal_horizontal_tail_spar_web": "tail_spar_web",
            "internal_horizontal_tail_rib_panel": "tail_rib_panel",
            "internal_horizontal_tail_root_carrythrough_web": "tail_root_carrythrough_web",
            "internal_fuselage_bulkhead": "fuselage_bulkhead",
        }.get(element.component_name, "other_internal_shell")
        if "elev" in beam_model.internal_element_owner_components.get(element.eid, []) and (
            group.startswith("control_surface_")
        ):
            group = "elev_" + group.removeprefix("control_surface_")
        element_group[element.eid] = group
    for element in beam_model.beam_elements:
        group = {
            "internal_wing_spar_cap": "spar_cap",
            "internal_control_surface_spar_cap": "control_surface_spar_cap",
            "internal_horizontal_tail_spar_cap": "tail_spar_cap",
            "internal_horizontal_tail_web_stringer": "tail_web_stringer",
            "internal_horizontal_tail_root_carrythrough_cap": "tail_root_carrythrough_cap",
            "internal_horizontal_tail_root_carrythrough_frame_tie": "tail_root_carrythrough_cap",
            "internal_fuselage_frame": "fuselage_frame",
            "internal_fuselage_longeron": "fuselage_longeron",
            "internal_fuselage_secondary_frame": "fuselage_secondary_frame",
            "internal_fuselage_secondary_longeron": "fuselage_secondary_longeron",
            "internal_fuselage_longitudinal_box_stringer": "longitudinal_box_stringer",
            "internal_horizontal_tail_root_carrythrough_stringer": "tail_root_carrythrough_stringer",
        }.get(element.component_name, "other_beam")
        if "elev" in beam_model.internal_element_owner_components.get(element.eid, []) and (
            element.component_name.startswith("internal_control_surface_")
        ):
            group = "elev_" + element.component_name.removeprefix("internal_control_surface_")
        element_group[element.eid] = group

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    strain_energy = getattr(op2.op2_results, "strain_energy", None)
    if strain_energy is None:
        raise ValueError(f"No element strain-energy results were found in OP2: {op2_path}")

    energy_by_mode_group: dict[tuple[int, str], float] = defaultdict(float)
    unmapped_rows = []
    found_result = False
    for attribute_name in dir(strain_energy):
        if not attribute_name.endswith("_strain_energy"):
            continue
        result_by_subcase = getattr(strain_energy, attribute_name, None)
        if not isinstance(result_by_subcase, dict):
            continue
        for result in result_by_subcase.values():
            for mode, eid, value in _modal_energy_records(result):
                found_result = True
                group = element_group.get(eid, "unmapped_elements")
                energy_by_mode_group[(mode, group)] += value
                if group == "unmapped_elements":
                    unmapped_rows.append({'mode': mode, 'eid': eid, 'table': attribute_name, 'strain_energy': value})
    if not found_result:
        raise ValueError(
            "Element strain-energy output is absent; add ESE(PLOT)=ALL to the SOL103 case control."
        )

    rows: list[dict[str, object]] = []
    for mode in sorted({key[0] for key in energy_by_mode_group}):
        values = {
            group: value
            for (result_mode, group), value in energy_by_mode_group.items()
            if result_mode == mode
        }
        total = sum(values.values())
        for group, value in sorted(values.items()):
            rows.append(
                {
                    "mode": mode,
                    "element_group": group,
                    "strain_energy": value,
                    "strain_energy_fraction": value / total if total > 0.0 else 0.0,
                }
            )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["mode", "element_group", "strain_energy", "strain_energy_fraction"]
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with open_result(path.with_name('modal_unmapped_strain_energy.csv'), 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['mode', 'eid', 'table', 'strain_energy'])
        writer.writeheader()
        writer.writerows(unmapped_rows)
    return result_path(path)


def _read_modal_vectors(op2_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.eigenvectors:
        raise ValueError(f"No eigenvector result was found in OP2: {op2_path}")
    eigenvectors = next(iter(op2.eigenvectors.values()))
    frequencies = np.asarray(getattr(eigenvectors, "mode_cycles", []), dtype=float)
    node_ids = np.asarray(eigenvectors.node_gridtype[:, 0], dtype=np.int64)
    translations = np.asarray(eigenvectors.data[:, :, :3])
    return frequencies, node_ids, translations


def modal_assurance_criterion(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    flat_a = np.asarray(vector_a).reshape(-1)
    flat_b = np.asarray(vector_b).reshape(-1)
    denominator = float(np.vdot(flat_a, flat_a).real * np.vdot(flat_b, flat_b).real)
    if denominator <= 0.0:
        return 0.0
    return float(abs(np.vdot(flat_a, flat_b)) ** 2 / denominator)


def write_modal_comparison_csv(
    reference_op2_path: str | Path,
    candidate_op2_path: str | Path,
    output_path: str | Path,
    *,
    rigid_frequency_threshold_hz: float = 0.1,
    comparison_node_ids: set[int] | None = None,
) -> Path:
    ref_freq, ref_nodes, ref_vectors = _read_modal_vectors(reference_op2_path)
    cand_freq, cand_nodes, cand_vectors = _read_modal_vectors(candidate_op2_path)
    common_nodes = sorted(set(ref_nodes.tolist()) & set(cand_nodes.tolist()))
    if comparison_node_ids is not None:
        common_nodes = [nid for nid in common_nodes if nid in comparison_node_ids]
    if not common_nodes:
        raise ValueError("Modal comparison requires at least one common GRID between OP2 files.")
    ref_index = {int(nid): index for index, nid in enumerate(ref_nodes)}
    cand_index = {int(nid): index for index, nid in enumerate(cand_nodes)}
    ref_columns = [ref_index[nid] for nid in common_nodes]
    cand_columns = [cand_index[nid] for nid in common_nodes]
    ref_modes = [index for index, value in enumerate(ref_freq) if abs(value) > rigid_frequency_threshold_hz]
    cand_modes = [index for index, value in enumerate(cand_freq) if abs(value) > rigid_frequency_threshold_hz]

    rows: list[dict[str, object]] = []
    for candidate_index in cand_modes:
        candidate_vector = cand_vectors[candidate_index, cand_columns, :]
        matches = [
            (
                modal_assurance_criterion(ref_vectors[reference_index, ref_columns, :], candidate_vector),
                reference_index,
            )
            for reference_index in ref_modes
        ]
        mac, reference_index = max(matches, default=(0.0, -1))
        reference_frequency = abs(float(ref_freq[reference_index])) if reference_index >= 0 else 0.0
        candidate_frequency = abs(float(cand_freq[candidate_index]))
        rows.append(
            {
                "candidate_mode": candidate_index + 1,
                "candidate_frequency_hz": candidate_frequency,
                "reference_mode": reference_index + 1 if reference_index >= 0 else "",
                "reference_frequency_hz": reference_frequency if reference_index >= 0 else "",
                "mac": mac,
                "frequency_change_percent": (
                    100.0 * (candidate_frequency - reference_frequency) / reference_frequency
                    if reference_frequency > 0.0
                    else ""
                ),
                "common_node_count": len(common_nodes),
            }
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_surface_support_coverage_csv(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    output_path: str | Path,
) -> Path:
    """Report shell-area coverage by the local RBE support patches."""
    component_by_zone = {component.zone_name: component.component_name for component in mesh.components}
    supported_nids = {
        nid
        for connection in beam_model.modal_rbe3_connections
        for nid in connection.independent_nids
    } | {
        nid
        for connection in beam_model.modal_rbe2_connections
        for nid in connection.dependent_nids
    }
    adjacency: dict[int, set[int]] = defaultdict(set)
    for element in mesh.elements:
        nids = [mesh.node_by_ref(node_ref).structural_nid for node_ref in element.node_refs]
        for nid in nids:
            adjacency[nid].update(other for other in nids if other != nid)
    covered_nids = set(supported_nids)
    frontier = set(supported_nids)
    # A support patch carries the adjacent shell bay as well as the nodes that
    # appear explicitly on its RBE3.  Three element rings represent one local
    # frame/longeron bay on the MA4.1 surface mesh.
    for _ in range(3):
        frontier = {neighbor for nid in frontier for neighbor in adjacency.get(nid, set())} - covered_nids
        covered_nids.update(frontier)
    nodes = {node.node_ref: np.asarray(node.xyz, dtype=float) for node in mesh.nodes}
    totals: dict[str, float] = defaultdict(float)
    covered: dict[str, float] = defaultdict(float)
    for element in mesh.elements:
        component = component_by_zone.get(element.zone_name, element.zone_name)
        points = [nodes[node_ref] for node_ref in element.node_refs]
        area = 0.0
        for index in range(1, len(points) - 1):
            area += 0.5 * float(np.linalg.norm(np.cross(points[index] - points[0], points[index + 1] - points[0])))
        totals[component] += area
        structural_nids = [mesh.node_by_ref(node_ref).structural_nid for node_ref in element.node_refs]
        if any(nid in covered_nids for nid in structural_nids):
            covered[component] += area
    rows = [
        {
            "component": component,
            "surface_area_m2": totals[component],
            "supported_area_m2": covered[component],
            "coverage_ratio": covered[component] / totals[component] if totals[component] else 0.0,
            "status": (
                "PASS" if covered[component] / totals[component] >= 0.95
                else "WARN"
            ),
        }
        for component in sorted(totals)
    ]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_modal_mode_classification_csv(
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Classify low modes without suppressing low-participation local shell modes."""
    with open_result(config.diagnostics_dir_path / "modal_summary.csv", "r", encoding="utf-8", newline="") as file:
        modal_rows = list(csv.DictReader(file))
    with open_result(config.diagnostics_dir_path / "modal_component_displacement.csv", 
        "r", encoding="utf-8", newline=""
    ) as file:
        component_rows = list(csv.DictReader(file))
    component_by_mode: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in component_rows:
        component_by_mode[int(row["mode"])].append(row)
    energy_by_mode = defaultdict(dict)
    energy_path = config.diagnostics_dir_path / 'wing_box_strain_energy_summary.csv'
    if result_exists(energy_path):
        with open_result(energy_path, encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                energy_by_mode[int(row['mode'])][row['element_group']] = float(row['strain_energy_fraction'])
    elevator_by_mode = {}
    elevator_path = config.diagnostics_dir_path / 'elevator_internal_mode_summary.csv'
    if result_exists(elevator_path):
        with open_result(elevator_path, encoding='utf-8', newline='') as file:
            elevator_by_mode = {int(r['mode']): r for r in csv.DictReader(file)}
    localization_by_mode: dict[int, float] = {}
    localization_path = config.diagnostics_dir_path / "modal_localization_summary.csv"
    if result_exists(localization_path):
        with open_result(localization_path, "r", encoding="utf-8", newline="") as file:
            localization_by_mode = {
                int(row["mode"]): float(row["max_to_p95_ratio"])
                for row in csv.DictReader(file)
            }
    bulging_by_mode: dict[int, float] = defaultdict(float)
    for filename in ("wing_skin_bulging_summary.csv", "fuselage_skin_bulging_summary.csv"):
        path = config.diagnostics_dir_path / filename
        if not result_exists(path):
            continue
        with open_result(path, "r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                mode = int(row["mode"])
                bulging_by_mode[mode] = max(bulging_by_mode[mode], float(row["bulging_index"]))
    rows: list[dict[str, object]] = []
    for modal_row in modal_rows:
        mode = int(modal_row["mode"])
        component_candidates = component_by_mode.get(mode, [])
        dominant = max(component_candidates, key=lambda row: float(row["max_translation"]), default=None)
        dominant_component = dominant["component"] if dominant else "unknown"
        component_localization_ratio = (
            float(dominant.get("max_to_p95_ratio", 0.0)) if dominant else 0.0
        )
        localization_ratio = localization_by_mode.get(mode, component_localization_ratio)
        bulging = bulging_by_mode.get(mode, 0.0)
        energies = energy_by_mode.get(mode, {})
        elevator_energy = sum(v for g, v in energies.items() if g.startswith('elev_') and g != 'elev_skin')
        elevator_motion = elevator_by_mode.get(mode, {})
        elevator_relative = float(elevator_motion.get('max_relative_to_skin_over_skin_p95', 0.))
        elevator_rotation = float(elevator_motion.get('max_rotation_mismatch_times_height_over_skin_p95', 0.))
        if modal_row["classification"] == "rigid":
            classification = "rigid"
        elif elevator_energy > .50 and (elevator_relative > .50 or elevator_rotation > .50):
            classification = 'local_internal_structure'
            dominant_component = 'internal_control_surface_elev'
        elif dominant_component.startswith("internal_horizontal_tail_"):
            classification = (
                "local_internal_structure"
                if component_localization_ratio > 5.0 or localization_ratio > 5.0
                else "tail_mode"
            )
        elif dominant_component in {"l_tail", "r_tail"}:
            classification = (
                "local_shell"
                if component_localization_ratio > 5.0
                else "tail_mode"
            )
        elif dominant_component.startswith("internal_") and localization_ratio > 5.0:
            classification = "local_shell"
        elif dominant_component == "fuselage" and (
            localization_ratio > 5.0
            or component_localization_ratio > 5.0
        ):
            classification = "local_shell"
        elif component_localization_ratio > 5.0:
            classification = "local_shell"
        elif dominant_component.endswith("ctsurf") or (
            "wing" in dominant_component and bulging > 0.10
        ):
            classification = "global_torsion"
        else:
            classification = "global_bending"
        rows.append({
            "mode": mode,
            "frequency_hz": modal_row["frequency_hz"],
            "dominant_component": dominant_component,
            "component_max_to_p95_ratio": component_localization_ratio,
            "global_max_to_p95_ratio": localization_ratio,
            "maximum_bulging_index": bulging,
            'elevator_internal_energy_fraction': elevator_energy,
            'elevator_relative_motion': elevator_relative,
            'elevator_scaled_rotation_mismatch': elevator_rotation,
            'unmapped_energy_fraction': energies.get('unmapped_elements', 0.),
            "classification": classification,
            "status": (
                "FAIL"
                if 7 <= mode <= 20
                and classification in {"local_shell", "local_internal_structure"}
                else "PASS"
            ),
        })
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_modal_acceptance_csv(
    modal_summary_path: str | Path,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    with open_result(Path(modal_summary_path), "r", encoding="utf-8", newline="") as file:
        modal_rows = list(csv.DictReader(file))
    rigid_rows = [row for row in modal_rows if row["classification"] == "rigid"]
    elastic_rows = [row for row in modal_rows if row["classification"] == "elastic"]
    first_elastic = float(elastic_rows[0]["frequency_hz"]) if elastic_rows else 0.0
    mass_path = config.diagnostics_dir_path / "modal_mass_properties.csv"
    total_mass = 0.0
    cg_y = 0.0
    if result_exists(mass_path):
        with open_result(mass_path, "r", encoding="utf-8", newline="") as file:
            total_row = next(row for row in csv.DictReader(file) if row["component"] == "TOTAL")
        total_mass = float(total_row["total_mass_kg"])
        cg_y = float(total_row["cg_y_m"])
    target_mass = (
        config.mass_cases[config.active_mass_case].target_total_mass_kg
        if config.active_mass_case
        else total_mass
    )
    mass_error = abs(total_mass - target_mass) / target_mass if target_mass > 0.0 else 0.0
    classification_path = config.diagnostics_dir_path / "modal_mode_classification.csv"
    local_modes: list[int] = []
    if result_exists(classification_path):
        with open_result(classification_path, "r", encoding="utf-8", newline="") as file:
            local_modes = [
                int(row["mode"])
                for row in csv.DictReader(file)
                if 7 <= int(row["mode"]) <= 20
                and row["classification"] in {"local_shell", "local_internal_structure"}
            ]
    local_mode_set = set(local_modes)
    bulging_path = config.diagnostics_dir_path / "wing_skin_bulging_summary.csv"
    max_low_mode_bulging = 0.0
    if result_exists(bulging_path):
        with open_result(bulging_path, "r", encoding="utf-8", newline="") as file:
            bulging_rows = list(csv.DictReader(file))
        max_low_mode_bulging = max(
            (
                float(row["bulging_index"])
                for row in bulging_rows
                if 7 <= int(row["mode"]) <= 12
                and int(row["mode"]) in local_mode_set
            ),
            default=0.0,
        )
    fuselage_bulging_path = config.diagnostics_dir_path / "fuselage_skin_bulging_summary.csv"
    max_fuselage_bulging = 0.0
    if result_exists(fuselage_bulging_path):
        with open_result(fuselage_bulging_path, "r", encoding="utf-8", newline="") as file:
            fuselage_bulging_rows = list(csv.DictReader(file))
        max_fuselage_bulging = max(
            (
                float(row["bulging_index"])
                for row in fuselage_bulging_rows
                if 7 <= int(row["mode"]) <= 20
                and int(row["mode"]) in local_mode_set
            ),
            default=0.0,
        )
    fuselage_skin_low_frequency_energy = 0.0
    energy_path = config.diagnostics_dir_path / "wing_box_strain_energy_summary.csv"
    if result_exists(energy_path):
        with open_result(energy_path, "r", encoding="utf-8", newline="") as file:
            energy_rows = list(csv.DictReader(file))
        frequencies_by_mode = {
            int(row["mode"]): float(row["frequency_hz"])
            for row in modal_rows
            if row["classification"] == "elastic"
        }
        fuselage_skin_low_frequency_energy = max(
            (
                float(row["strain_energy_fraction"])
                for row in energy_rows
                if row["element_group"] == "fuselage_skin"
                and frequencies_by_mode.get(int(row["mode"]), 1.0e9) < 2.0
            ),
            default=0.0,
        )
    tail_internal_localization = 0.0
    tail_internal_relative_motion = 0.0
    tail_internal_path = config.diagnostics_dir_path / "tail_internal_mode_summary.csv"
    if result_exists(tail_internal_path):
        with open_result(tail_internal_path, "r", encoding="utf-8", newline="") as file:
            tail_rows = [
                row for row in csv.DictReader(file) if 7 <= int(row["mode"]) <= 20
            ]
        tail_internal_localization = max(
            (float(row["internal_max_to_p95_ratio"]) for row in tail_rows),
            default=0.0,
        )
        tail_internal_relative_motion = max(
            (float(row["max_relative_to_skin_over_skin_p95"]) for row in tail_rows),
            default=0.0,
        )
    rows = [
        {
            "check": "rigid_mode_count",
            "status": "PASS" if len(rigid_rows) == 6 else "FAIL",
            "value": len(rigid_rows),
            "limit": 6,
        },
        {
            "check": "first_elastic_frequency_hz",
            "status": "PASS" if first_elastic >= config.modal_min_first_elastic_hz else "FAIL",
            "value": first_elastic,
            "limit": config.modal_min_first_elastic_hz,
        },
        {
            "check": "total_mass_relative_error",
            "status": "PASS" if mass_error <= 0.005 else "FAIL",
            "value": mass_error,
            "limit": 0.005,
        },
        {
            "check": "absolute_cg_y_m",
            "status": "PASS" if abs(cg_y) < 0.001 else "FAIL",
            "value": abs(cg_y),
            "limit": 0.001,
        },
        {
            "check": "wing_skin_bulging_index_modes_7_12",
            "status": "PASS" if max_low_mode_bulging <= config.wing_box_bulging_limit else "FAIL",
            "value": max_low_mode_bulging,
            "limit": config.wing_box_bulging_limit,
        },
        {
            "check": "fuselage_skin_bulging_index_modes_7_20",
            "status": "PASS" if max_fuselage_bulging <= config.fuselage_skin_bulging_limit else "FAIL",
            "value": max_fuselage_bulging,
            "limit": config.fuselage_skin_bulging_limit,
        },
        {
            "check": "low_frequency_fuselage_skin_energy_fraction",
            "status": "PASS" if fuselage_skin_low_frequency_energy <= 0.50 else "FAIL",
            "value": fuselage_skin_low_frequency_energy,
            "limit": 0.50,
        },
        {
            "check": "local_modes_7_20",
            "status": "PASS" if not local_modes else "FAIL",
            "value": " ".join(str(mode) for mode in local_modes),
            "limit": "none",
        },
        {
            "check": "tail_internal_max_to_p95_modes_7_20",
            "status": "PASS" if tail_internal_localization <= 5.0 else "FAIL",
            "value": tail_internal_localization,
            "limit": 5.0,
        },
        {
            "check": "tail_internal_relative_to_skin_modes_7_20",
            "status": (
                "PASS"
                if tail_internal_relative_motion <= config.tail_internal_relative_motion_limit
                else "FAIL"
            ),
            "value": tail_internal_relative_motion,
            "limit": config.tail_internal_relative_motion_limit,
        },
    ]
    elevator_path = config.diagnostics_dir_path / 'elevator_internal_mode_summary.csv'
    if result_exists(elevator_path):
        with open_result(elevator_path, encoding='utf-8', newline='') as file:
            elevator_rows = [r for r in csv.DictReader(file) if 7 <= int(r['mode']) <= 20]
        if elevator_rows:
            relative = max(float(r['max_relative_to_skin_over_skin_p95']) for r in elevator_rows)
            localization = max(float(r['internal_max_to_p95_ratio']) for r in elevator_rows)
            rows.extend([
                {'check': 'elevator_internal_relative_to_skin_modes_7_20', 'value': relative,
                 'limit': .50, 'status': 'PASS' if relative <= .50 else 'FAIL'},
                {'check': 'elevator_internal_max_to_p95_modes_7_20', 'value': localization,
                 'limit': 5., 'status': 'PASS' if localization <= 5. else 'FAIL'},
            ])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)
