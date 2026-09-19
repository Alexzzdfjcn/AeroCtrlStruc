from __future__ import annotations

import csv
from math import cos, pi, sin
from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import (
    BeamElement,
    BeamNode,
    BeamProperty,
    EquivalentBeamModel,
    PreparedNode,
    PreparedSurfaceMesh,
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


def _wing_station_geometry(
    nodes: list[PreparedNode],
    span_fraction: float,
    config: ProjectConfig,
) -> tuple[float, float, float, float]:
    longitudinal_index, lateral_index, vertical_index = _aircraft_axis_indices(config)
    span_values = [abs(node.xyz[lateral_index]) for node in nodes]
    target_span = min(span_values) + span_fraction * (max(span_values) - min(span_values))
    side_sign = 1.0 if sum(node.xyz[lateral_index] for node in nodes) >= 0.0 else -1.0
    target_lateral = side_sign * target_span
    selected = _section_nodes(nodes, lateral_index, target_lateral)
    longitudinal_values = [node.xyz[longitudinal_index] for node in selected]
    vertical_values = [node.xyz[vertical_index] for node in selected]
    return (
        min(longitudinal_values),
        max(longitudinal_values),
        target_lateral,
        0.5 * (min(vertical_values) + max(vertical_values)),
    )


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
    element_counts: dict[str, int] = {}
    node_counts: dict[str, int] = {}
    structural_surface_roles = ("wing", "control_surface", "horizontal_tail", "vertical_tail")
    all_shell_nodes_by_component = {
        component_name: nodes
        for role in (*structural_surface_roles, "fuselage")
        for component_name, nodes in _component_nodes(mesh, config, role)
    }
    created_nodes: list[BeamNode] = []
    station_rows_by_component: dict[str, list[dict[float, BeamNode]]] = {}

    def add_property(name: str, area: float, i1: float, i2: float) -> int:
        nonlocal next_pid
        beam_model.beam_properties.append(
            BeamProperty(next_pid, config.material_id, area, i1, i2, i1 + i2, name)
        )
        next_pid += 1
        return next_pid - 1

    def add_node(
        xyz: tuple[float, float, float],
        name: str,
        station: int,
        shell_components: str | list[str],
    ) -> BeamNode:
        nonlocal next_nid, next_rbe3
        node = BeamNode(next_nid, xyz, name, station)
        next_nid += 1
        beam_model.beam_nodes.append(node)
        created_nodes.append(node)
        node_counts[name] = node_counts.get(name, 0) + 1
        component_names = [shell_components] if isinstance(shell_components, str) else shell_components
        candidates = sorted(
            {
                shell_node.structural_nid: shell_node
                for component_name in component_names
                for shell_node in all_shell_nodes_by_component[component_name]
            }.values(),
            key=lambda shell_node: _distance_squared(shell_node.xyz, xyz),
        )
        independent_nids = sorted(
            {node.structural_nid for node in candidates[:config.internal_structure_skin_connection_count]}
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
        next_rbe3 += 1
        return node

    def add_element(pid: int, node_a: BeamNode, node_b: BeamNode, name: str) -> None:
        nonlocal next_eid
        if node_a.nid == node_b.nid:
            return
        if _distance_squared(node_a.xyz, node_b.xyz) <= config.beam_attach_tolerance ** 2:
            raise ValueError(f"Zero-length internal beam detected between GRID {node_a.nid} and {node_b.nid}.")
        beam_model.beam_elements.append(
            BeamElement(next_eid, pid, node_a.nid, node_b.nid, _orientation(node_a.xyz, node_b.xyz), name)
        )
        element_counts[name] = element_counts.get(name, 0) + 1
        next_eid += 1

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

    station_rows_by_component: dict[str, list[dict[float, BeamNode]]] = {}
    spar_fractions_by_component: dict[str, list[float]] = {}
    chain_component_names = {
        component_name
        for chain in config.wing_skeleton_chains
        for component_name in chain
    }

    for chain_index, (fixed_component, morph_component) in enumerate(config.wing_skeleton_chains):
        fixed_nodes = all_shell_nodes_by_component.get(fixed_component)
        morph_nodes = all_shell_nodes_by_component.get(morph_component)
        if not fixed_nodes or not morph_nodes:
            raise ValueError(
                f"wing_skeleton_chains[{chain_index}] references missing components: "
                f"{fixed_component!r}, {morph_component!r}."
            )

        fixed_fractions = config.wing_chain_station_fractions["fixed"]
        morph_fractions = config.wing_chain_station_fractions["morph"]
        fixed_geometries = [
            _wing_station_geometry(fixed_nodes, span_fraction, config)
            for span_fraction in fixed_fractions
        ]
        morph_root_geometry = _wing_station_geometry(morph_nodes, 0.0, config)
        interface_geometry = tuple(
            0.5 * (left + right)
            for left, right in zip(fixed_geometries[-1], morph_root_geometry)
        )
        geometries = [
            fixed_geometries[0],
            fixed_geometries[1],
            interface_geometry,
            *(
                _wing_station_geometry(morph_nodes, span_fraction, config)
                for span_fraction in morph_fractions
            ),
        ]
        station_names = ["fixed_root", "fixed_mid", "interface", "morph_mid", "morph_tip"]
        shell_components_by_station: list[list[str]] = [
            [fixed_component],
            [fixed_component],
            [fixed_component, morph_component],
            [morph_component],
            [morph_component],
        ]
        chain_name = f"{fixed_component}_{morph_component}"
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

    for role in structural_surface_roles:
        layout = _layout_for_role(config, role)
        spar_fractions = layout["spar_chord_fractions"]
        rib_span_fractions = layout["rib_span_fractions"]
        rib_chord_fractions = layout["rib_chord_fractions"]
        for component_name, wing_nodes in _component_nodes(mesh, config, role):
            if component_name in chain_component_names:
                continue
            chord_fractions = sorted(set(rib_chord_fractions + spar_fractions))
            station_rows: list[dict[float, BeamNode]] = []
            for station, span_fraction in enumerate(rib_span_fractions):
                x_min, x_max, lateral, vertical = _wing_station_geometry(wing_nodes, span_fraction, config)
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
                    add_element(rib_pid, node_a, node_b, "internal_wing_rib")

            for spar_fraction in spar_fractions:
                spar_nodes = [row[spar_fraction] for row in station_rows]
                for node_a, node_b in zip(spar_nodes, spar_nodes[1:]):
                    add_element(spar_pid, node_a, node_b, "internal_wing_spar")
            station_rows_by_component[component_name] = station_rows
            spar_fractions_by_component[component_name] = spar_fractions

    # Join fixed-wing and morphing-wing skeletons at the configured component
    # interface.  The terminal/root rows are already fitted to each component,
    # so one connector per spar is sufficient for a continuous load path.
    for child_component, parent_component in config.beam_component_parent_map.items():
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
        frame_rows: list[list[BeamNode]] = []
        angles = [angle * pi / 180.0 for angle in config.fuselage_longeron_angles_deg]
        for station, x_fraction in enumerate(config.fuselage_frame_x_fractions):
            x, center_lateral, center_vertical, radius_lateral, radius_vertical = _fuselage_station_geometry(
                fuselage_nodes,
                x_fraction,
                config,
            )
            row = [
                add_node(
                    _axis_xyz(
                        x,
                        center_lateral + radius_lateral * cos(angle),
                        center_vertical + radius_vertical * sin(angle),
                        config,
                    ),
                    "internal_fuselage",
                    station,
                    component_name,
                )
                for angle in angles
            ]
            frame_rows.append(row)
            for index, node_a in enumerate(row):
                add_element(frame_pid, node_a, row[(index + 1) % len(row)], "internal_fuselage_frame")
        for angle_index in range(len(angles)):
            longeron_nodes = [row[angle_index] for row in frame_rows]
            for node_a, node_b in zip(longeron_nodes, longeron_nodes[1:]):
                add_element(longeron_pid, node_a, node_b, "internal_fuselage_longeron")

    beam_model.internal_structure_summary = {
        "nodes": len(created_nodes),
        "elements": next_eid - config.internal_structure_element_id_offset,
        "connections": next_rbe3 - config.internal_structure_rbe3_id_offset,
        "properties": 4,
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
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "count"])
        for key, value in beam_model.internal_structure_summary.items():
            writer.writerow([key, value])
    return path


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
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(beam_model.internal_structure_station_rows)
    return path
