from __future__ import annotations

from Nastran.output_layout import open_result

import csv
from collections import deque
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import (
    BeamElement,
    BeamNode,
    BeamProperty,
    ComponentInfo,
    ComponentMassEstimate,
    ConcentratedMass,
    EquivalentBeamModel,
    PreparedNode,
    PreparedSurfaceElement,
    PreparedSurfaceMesh,
    Rbe3Connection,
)
from mesh.normals import compute_element_geometry


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_BRANCH_ROLES = {"wing", "control_surface", "horizontal_tail", "vertical_tail"}


@dataclass
class _ComponentRecord:
    component: ComponentInfo
    nodes: list[PreparedNode]
    elements: list[PreparedSurfaceElement]
    role: str
    axis: str
    area: float
    mass: float


@dataclass
class _Distribution:
    masses: list[float]
    inertias: list[list[float]]


@dataclass
class _BranchSide:
    record: _ComponentRecord
    interface_xyz: tuple[float, float, float]
    parent_component: str | None = None
    station_xyzs: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class _BranchDefinition:
    sides: list[_BranchSide]
    attach_x: float
    axis: str
    paired: bool


def _distance_squared(point_a: tuple[float, float, float], point_b: tuple[float, float, float]) -> float:
    return sum((coord_a - coord_b) ** 2 for coord_a, coord_b in zip(point_a, point_b))


def _axis_for_component(component_name: str, zone_name: str, mesh_nodes: list[PreparedNode], config: ProjectConfig) -> str:
    configured_axis = config.beam_component_axis_map.get(component_name) or config.beam_component_axis_map.get(zone_name)
    if configured_axis:
        return configured_axis.lower()
    extents = []
    for axis_index in range(3):
        values = [node.xyz[axis_index] for node in mesh_nodes]
        extents.append(max(values) - min(values))
    return ("x", "y", "z")[extents.index(max(extents))]


def _role_for_component(component_name: str, zone_name: str, config: ProjectConfig) -> str:
    configured_role = (
        config.beam_component_role_map.get(component_name)
        or config.beam_component_role_map.get(zone_name)
    )
    if configured_role:
        return str(configured_role).lower()

    lowered = component_name.lower()
    if lowered == "body":
        return "fuselage"
    if "chuiwei" in lowered:
        return "vertical_tail"
    if "jiyi" in lowered:
        return "wing"
    if "shuiwei" in lowered:
        return "horizontal_tail"
    return "generic"


def _beam_orientation(axis: str) -> tuple[float, float, float]:
    if axis == "z":
        return (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0)


def _station_index(axis_value: float, axis_min: float, axis_max: float, station_count: int) -> int:
    if axis_max <= axis_min:
        return 0
    fraction = (axis_value - axis_min) / (axis_max - axis_min)
    return min(max(round(fraction * (station_count - 1)), 0), station_count - 1)


def _segment_count_for_record(record: _ComponentRecord, config: ProjectConfig) -> int:
    return max(
        1,
        int(config.beam_component_segments.get(record.component.component_name, config.beam_default_segments)),
    )


def _beam_node_xyz(
    component_nodes: list[PreparedNode],
    axis_index: int,
    axis_min: float,
    axis_max: float,
    station_index: int,
    station_count: int,
) -> tuple[float, float, float]:
    xyz = [
        sum(node.xyz[index] for node in component_nodes) / len(component_nodes)
        for index in range(3)
    ]
    if station_count == 1:
        xyz[axis_index] = 0.5 * (axis_min + axis_max)
    else:
        xyz[axis_index] = axis_min + (axis_max - axis_min) * station_index / (station_count - 1)
    return (xyz[0], xyz[1], xyz[2])


def _transverse_extents(nodes: list[PreparedNode], axis_index: int) -> tuple[float, float]:
    transverse_indices = [index for index in range(3) if index != axis_index]
    extents = []
    for index in transverse_indices:
        values = [node.xyz[index] for node in nodes]
        extents.append(max(values) - min(values))
    return max(extents[0], 1.0e-6), max(extents[1], 1.0e-6)


def _component_elements(mesh: PreparedSurfaceMesh, zone_name: str) -> list[PreparedSurfaceElement]:
    return [element for element in mesh.elements if element.zone_name == zone_name]


def _record_area_mass(mesh: PreparedSurfaceMesh, component: ComponentInfo, elements: list[PreparedSurfaceElement], config: ProjectConfig) -> tuple[float, float]:
    area = 0.0
    for element in elements:
        element_area, _, _ = compute_element_geometry(mesh, element.node_refs)
        area += element_area
    mass = area * component.thickness * config.material_properties.density
    return area, mass


def _records_center_of_gravity(
    mesh: PreparedSurfaceMesh,
    records: list[_ComponentRecord],
    config: ProjectConfig,
) -> tuple[float, float, float] | None:
    total_mass = 0.0
    weighted_xyz = [0.0, 0.0, 0.0]
    for record in records:
        for element in record.elements:
            area, _, centroid = compute_element_geometry(mesh, element.node_refs)
            element_mass = area * record.component.thickness * config.material_properties.density
            total_mass += element_mass
            weighted_xyz[0] += element_mass * centroid[0]
            weighted_xyz[1] += element_mass * centroid[1]
            weighted_xyz[2] += element_mass * centroid[2]
    if total_mass <= 0.0:
        return None
    return (
        weighted_xyz[0] / total_mass,
        weighted_xyz[1] / total_mass,
        weighted_xyz[2] / total_mass,
    )


def _mean_xyz(nodes: list[PreparedNode]) -> tuple[float, float, float]:
    return tuple(sum(node.xyz[index] for node in nodes) / len(nodes) for index in range(3))  # type: ignore[return-value]


def _boundary_midpoint_by_abs_axis(nodes: list[PreparedNode], axis_index: int, use_tip: bool) -> tuple[float, float, float]:
    abs_values = [abs(node.xyz[axis_index]) for node in nodes]
    target = max(abs_values) if use_tip else min(abs_values)
    span = max(abs_values) - min(abs_values)
    tolerance = max(span * 0.05, 1.0e-8)
    selected = [node for node in nodes if abs(abs(node.xyz[axis_index]) - target) <= tolerance]
    if not selected:
        selected = [min(nodes, key=lambda node: abs(abs(node.xyz[axis_index]) - target))]
    return _mean_xyz(selected)


def _boundary_midpoint_by_axis(nodes: list[PreparedNode], axis_index: int, use_max: bool) -> tuple[float, float, float]:
    values = [node.xyz[axis_index] for node in nodes]
    target = max(values) if use_max else min(values)
    span = max(values) - min(values)
    tolerance = max(span * 0.05, 1.0e-8)
    selected = [node for node in nodes if abs(node.xyz[axis_index] - target) <= tolerance]
    if not selected:
        selected = [min(nodes, key=lambda node: abs(node.xyz[axis_index] - target))]
    return _mean_xyz(selected)


def _axis_index(config: ProjectConfig, logical_axis: str) -> int:
    return AXIS_INDEX[config.aircraft_axis_map[logical_axis]]


def _positive_lateral_projection(
    xyz: tuple[float, float, float],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    projected = list(xyz)
    projected[_axis_index(config, "lateral")] = abs(projected[_axis_index(config, "lateral")])
    return (projected[0], projected[1], projected[2])


def _symmetric_average(
    xyz_a: tuple[float, float, float],
    xyz_b: tuple[float, float, float],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    pos_a = _positive_lateral_projection(xyz_a, config)
    pos_b = _positive_lateral_projection(xyz_b, config)
    return (
        0.5 * (pos_a[0] + pos_b[0]),
        0.5 * (pos_a[1] + pos_b[1]),
        0.5 * (pos_a[2] + pos_b[2]),
    )


def _component_root_tip(
    record: _ComponentRecord,
    config: ProjectConfig,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if record.role in {"wing", "control_surface", "horizontal_tail"}:
        return (
            _boundary_midpoint_by_abs_axis(record.nodes, _axis_index(config, "lateral"), use_tip=False),
            _boundary_midpoint_by_abs_axis(record.nodes, _axis_index(config, "lateral"), use_tip=True),
        )
    if record.role == "vertical_tail":
        return (
            _boundary_midpoint_by_axis(record.nodes, _axis_index(config, "vertical"), use_max=False),
            _boundary_midpoint_by_axis(record.nodes, _axis_index(config, "vertical"), use_max=True),
        )
    axis_index = AXIS_INDEX[record.axis]
    return (
        _boundary_midpoint_by_axis(record.nodes, axis_index, use_max=False),
        _boundary_midpoint_by_axis(record.nodes, axis_index, use_max=True),
    )


def _unique_sorted(values: list[float], tolerance: float) -> list[float]:
    if not values:
        return []
    sorted_values = sorted(values)
    unique = [sorted_values[0]]
    for value in sorted_values[1:]:
        if abs(value - unique[-1]) > tolerance:
            unique.append(value)
    return unique


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _axis_scalar(
    record: _ComponentRecord,
    xyz: tuple[float, float, float],
    config: ProjectConfig,
) -> float:
    axis_value = xyz[AXIS_INDEX[record.axis]]
    if record.axis == config.aircraft_axis_map["lateral"] and record.role in {
        "wing",
        "control_surface",
        "horizontal_tail",
    }:
        return abs(axis_value)
    return axis_value


def _weighted_xyz(
    weighted_points: list[tuple[float, float, tuple[float, float, float]]],
) -> tuple[float, float, float]:
    total_weight = sum(weight for _, weight, _ in weighted_points)
    if total_weight <= 0.0:
        return weighted_points[0][2]
    weighted_sums = [0.0, 0.0, 0.0]
    for _, weight, xyz in weighted_points:
        weighted_sums[0] += weight * xyz[0]
        weighted_sums[1] += weight * xyz[1]
        weighted_sums[2] += weight * xyz[2]
    return (
        weighted_sums[0] / total_weight,
        weighted_sums[1] / total_weight,
        weighted_sums[2] / total_weight,
    )


def _element_axis_samples(
    mesh: PreparedSurfaceMesh,
    record: _ComponentRecord,
    config: ProjectConfig,
) -> list[tuple[float, float, tuple[float, float, float]]]:
    samples: list[tuple[float, float, tuple[float, float, float]]] = []
    for element in record.elements:
        area, _, centroid = compute_element_geometry(mesh, element.node_refs)
        samples.append((_axis_scalar(record, centroid, config), area, centroid))
    samples.sort(key=lambda item: item[0])
    return samples


def _innermost_centroid_xyz(
    mesh: PreparedSurfaceMesh,
    record: _ComponentRecord,
    config: ProjectConfig,
) -> tuple[float, float, float]:
    samples = _element_axis_samples(mesh, record, config)
    if not samples:
        return _mean_xyz(record.nodes)
    min_scalar = samples[0][0]
    max_scalar = samples[-1][0]
    tolerance = max((max_scalar - min_scalar) * 0.05, 1.0e-8)
    selected = [sample for sample in samples if abs(sample[0] - min_scalar) <= tolerance]
    return _weighted_xyz(selected or [samples[0]])


def _branch_interface_xyz(
    mesh: PreparedSurfaceMesh,
    record: _ComponentRecord,
    fuselage_structural_node_ids: set[int],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    shared_nodes_by_nid: dict[int, PreparedNode] = {}
    for node in record.nodes:
        if node.structural_nid in fuselage_structural_node_ids:
            shared_nodes_by_nid.setdefault(node.structural_nid, node)
    if shared_nodes_by_nid:
        return _mean_xyz(list(shared_nodes_by_nid.values()))
    return _innermost_centroid_xyz(mesh, record, config)


def _branch_station_xyzs(
    mesh: PreparedSurfaceMesh,
    record: _ComponentRecord,
    station_count: int,
    interface_xyz: tuple[float, float, float],
    config: ProjectConfig,
) -> list[tuple[float, float, float]]:
    if station_count <= 1:
        return [interface_xyz]

    samples = _element_axis_samples(mesh, record, config)
    if not samples:
        return [interface_xyz for _ in range(station_count)]

    interface_scalar = _axis_scalar(record, interface_xyz, config)
    outboard_samples = [sample for sample in samples if sample[0] >= interface_scalar]
    if not outboard_samples:
        outboard_samples = samples

    max_scalar = max(sample[0] for sample in outboard_samples)
    if max_scalar <= interface_scalar:
        return [interface_xyz for _ in range(station_count)]

    station_xyzs = [interface_xyz]
    for station_index in range(1, station_count):
        lower = interface_scalar + (max_scalar - interface_scalar) * (station_index - 1) / (station_count - 1)
        upper = interface_scalar + (max_scalar - interface_scalar) * station_index / (station_count - 1)
        target_scalar = 0.5 * (lower + upper)
        selected = [
            sample
            for sample in outboard_samples
            if (
                lower <= sample[0] <= upper
                if station_index == station_count - 1
                else lower <= sample[0] < upper
            )
        ]
        if not selected:
            selected = [min(outboard_samples, key=lambda sample: abs(sample[0] - target_scalar))]
        station_xyzs.append(_weighted_xyz(selected))
    return station_xyzs


def _polyline_length(points: list[tuple[float, float, float]]) -> float:
    return sum(_distance_squared(first_point, second_point) ** 0.5 for first_point, second_point in zip(points, points[1:]))


def _nearest_beam_node(point: tuple[float, float, float], beam_nodes: list[BeamNode]) -> BeamNode:
    return min(beam_nodes, key=lambda beam_node: _distance_squared(point, beam_node.xyz))


def _distribute_elements_to_nodes(
    mesh: PreparedSurfaceMesh,
    record: _ComponentRecord,
    station_nodes: list[BeamNode],
) -> _Distribution:
    masses = [0.0 for _ in station_nodes]
    inertias = [[0.0, 0.0, 0.0] for _ in station_nodes]
    for element in record.elements:
        area, _, centroid = compute_element_geometry(mesh, element.node_refs)
        element_mass = area * record.component.thickness
        # Density is applied by callers through record.mass scaling when needed.
        station = station_nodes.index(_nearest_beam_node(centroid, station_nodes))
        beam_xyz = station_nodes[station].xyz
        dx = centroid[0] - beam_xyz[0]
        dy = centroid[1] - beam_xyz[1]
        dz = centroid[2] - beam_xyz[2]
        masses[station] += element_mass
        inertias[station][0] += element_mass * (dy * dy + dz * dz)
        inertias[station][1] += element_mass * (dx * dx + dz * dz)
        inertias[station][2] += element_mass * (dx * dx + dy * dy)
    return _Distribution(masses=masses, inertias=inertias)


def _scale_distribution(distribution: _Distribution, target_mass: float, density: float) -> _Distribution:
    raw_mass = sum(distribution.masses) * density
    if raw_mass <= 0.0:
        return _Distribution(
            masses=[0.0 for _ in distribution.masses],
            inertias=[[0.0, 0.0, 0.0] for _ in distribution.inertias],
        )
    scale = target_mass / raw_mass
    return _Distribution(
        masses=[mass * density * scale for mass in distribution.masses],
        inertias=[
            [inertia_component * density * scale for inertia_component in inertia]
            for inertia in distribution.inertias
        ],
    )


def _combine_symmetric_distributions(distribution_a: _Distribution, distribution_b: _Distribution) -> _Distribution:
    return _Distribution(
        masses=[
            0.5 * (mass_a + mass_b)
            for mass_a, mass_b in zip(distribution_a.masses, distribution_b.masses)
        ],
        inertias=[
            [
                0.5 * (inertia_a[index] + inertia_b[index])
                for index in range(3)
            ]
            for inertia_a, inertia_b in zip(distribution_a.inertias, distribution_b.inertias)
        ],
    )


def _beam_graph_is_connected(beam_nodes: list[BeamNode], beam_elements: list[BeamElement]) -> bool:
    if not beam_nodes:
        return True
    node_ids = {node.nid for node in beam_nodes}
    graph: dict[int, set[int]] = {node_id: set() for node_id in node_ids}
    for element in beam_elements:
        graph.setdefault(element.ga, set()).add(element.gb)
        graph.setdefault(element.gb, set()).add(element.ga)
    start = beam_nodes[0].nid
    visited = {start}
    queue: deque[int] = deque([start])
    while queue:
        node_id = queue.popleft()
        for neighbor in graph.get(node_id, set()):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return node_ids <= visited


def build_equivalent_beam_model(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> EquivalentBeamModel | None:
    if config.mass_model.lower() != "beam_conm2":
        return None

    mass_estimates: list[ComponentMassEstimate] = []
    beam_properties: list[BeamProperty] = []
    beam_nodes: list[BeamNode] = []
    beam_elements: list[BeamElement] = []
    concentrated_masses: list[ConcentratedMass] = []
    rbe3_connections: list[Rbe3Connection] = []
    modal_rbe3_connections: list[Rbe3Connection] = []
    rbe3_section_nodes_by_component: dict[str, list[BeamNode]] = {}
    rbe3_section_map: dict[int, list[int]] = {}
    section_shell_ring_map: dict[int, list[int]] = {}
    modal_section_shell_ring_map: dict[int, list[int]] = {}
    reference_section_shell_nids: list[int] = []
    body_section_shell_nids: list[int] = []
    modal_reference_section_shell_nids: list[int] = []
    modal_body_section_shell_nids: list[int] = []
    modal_reserved_shared_shell_node_count = 0

    next_beam_nid = config.beam_grid_id_offset
    next_beam_eid = config.beam_element_id_offset
    next_property_id = config.beam_property_id_offset
    next_conm2_id = config.conm2_id_offset
    next_rbe3_id = config.rbe3_id_offset
    fuselage: _ComponentRecord | None = None
    reference_node: BeamNode | None = None

    def add_beam_node(xyz: tuple[float, float, float], component_name: str, station_index: int) -> BeamNode:
        nonlocal next_beam_nid
        beam_node = BeamNode(
            nid=next_beam_nid,
            xyz=xyz,
            component_name=component_name,
            station_index=station_index,
        )
        beam_nodes.append(beam_node)
        next_beam_nid += 1
        return beam_node

    def add_property(record: _ComponentRecord, mass: float, length: float, axis: str) -> BeamProperty:
        nonlocal next_property_id
        transverse_1, transverse_2 = _transverse_extents(record.nodes, AXIS_INDEX[axis])
        beam_area = max(mass / max(config.material_properties.density * length, 1.0e-12), 1.0e-8)
        i1 = beam_area * transverse_1 * transverse_1 / 12.0
        i2 = beam_area * transverse_2 * transverse_2 / 12.0
        beam_property = BeamProperty(
            pid=next_property_id,
            mid=config.material_id,
            area=beam_area,
            i1=max(i1, 1.0e-12),
            i2=max(i2, 1.0e-12),
            j=max(i1 + i2, 1.0e-12),
            component_name=record.component.component_name,
        )
        beam_properties.append(beam_property)
        next_property_id += 1
        return beam_property

    def add_beam_element(pid: int, ga: int, gb: int, axis: str, component_name: str) -> None:
        nonlocal next_beam_eid
        beam_elements.append(
            BeamElement(
                eid=next_beam_eid,
                pid=pid,
                ga=ga,
                gb=gb,
                orientation=_beam_orientation(axis),
                component_name=component_name,
            )
        )
        next_beam_eid += 1

    def add_conm2(nid: int, mass: float, inertia: list[float], component_name: str) -> None:
        nonlocal next_conm2_id
        concentrated_masses.append(
            ConcentratedMass(
                eid=next_conm2_id,
                nid=nid,
                mass=mass,
                inertia=(inertia[0], 0.0, inertia[1], 0.0, 0.0, inertia[2]),
                component_name=component_name,
            )
        )
        next_conm2_id += 1

    def add_rbe3(section_beam_node: BeamNode, independent_nids: list[int], component_name: str) -> None:
        nonlocal next_rbe3_id
        if not independent_nids:
            return
        rbe3_connections.append(
            Rbe3Connection(
                eid=next_rbe3_id,
                refgrid=section_beam_node.nid,
                independent_nids=sorted(set(independent_nids)),
                component_name=component_name,
                section_beam_nid=section_beam_node.nid,
            )
        )
        next_rbe3_id += 1

    def add_modal_rbe3(section_beam_nid: int, shell_ring_nids: list[int], component_name: str) -> None:
        nonlocal next_rbe3_id
        modal_rbe3_connections.append(
            Rbe3Connection(
                eid=next_rbe3_id,
                refgrid=section_beam_nid,
                independent_nids=sorted(set(shell_ring_nids)),
                component_name=component_name,
                section_beam_nid=section_beam_nid,
            )
        )
        next_rbe3_id += 1

    def add_surface_to_beam_rbe3(record: _ComponentRecord, section_nodes: list[BeamNode]) -> None:
        if not section_nodes:
            return
        rbe3_section_nodes_by_component[record.component.component_name] = list(section_nodes)

    def _supplement_shell_nodes(
        record: _ComponentRecord,
        section_node: BeamNode,
        current_nids: list[int],
        minimum_count: int = 3,
    ) -> list[int]:
        unique_nids = list(dict.fromkeys(current_nids))
        if len(unique_nids) >= minimum_count:
            return unique_nids
        current_set = set(unique_nids)
        for shell_node in sorted(record.nodes, key=lambda node: _distance_squared(node.xyz, section_node.xyz)):
            if shell_node.structural_nid not in current_set:
                unique_nids.append(shell_node.structural_nid)
                current_set.add(shell_node.structural_nid)
            if len(unique_nids) >= minimum_count:
                break
        return unique_nids

    def generate_surface_to_section_rbe3(records_to_connect: list[_ComponentRecord]) -> None:
        nonlocal next_rbe3_id
        nonlocal reference_section_shell_nids
        nonlocal body_section_shell_nids
        nonlocal modal_reference_section_shell_nids
        nonlocal modal_body_section_shell_nids
        nonlocal modal_reserved_shared_shell_node_count
        modal_rbe3_connections.clear()
        rbe3_connections.clear()
        rbe3_section_map.clear()
        section_shell_ring_map.clear()
        modal_section_shell_ring_map.clear()
        modal_reference_section_shell_nids = []
        modal_body_section_shell_nids = []
        next_rbe3_id = config.rbe3_id_offset
        for record in records_to_connect:
            section_nodes = rbe3_section_nodes_by_component.get(record.component.component_name)
            if not section_nodes:
                raise ValueError(
                    f"Missing RBE3 section beam nodes for component {record.component.component_name!r}."
                )
            axis_index = AXIS_INDEX[record.axis]
            shell_nids_by_section = {section_node.nid: [] for section_node in section_nodes}
            for node in record.nodes:
                section_beam_node = min(
                    section_nodes,
                    key=lambda beam_node: abs(node.xyz[axis_index] - beam_node.xyz[axis_index]),
                )
                shell_nids_by_section[section_beam_node.nid].append(node.structural_nid)

            for section_node in section_nodes:
                independent_nids = _supplement_shell_nodes(
                    record,
                    section_node,
                    shell_nids_by_section[section_node.nid],
                )
                if len(independent_nids) < 3:
                    raise ValueError(
                        f"RBE3 section {section_node.nid} for component "
                        f"{record.component.component_name!r} has fewer than 3 shell nodes."
                    )
                section_ring_nids = sorted(set(independent_nids))
                section_shell_ring_map[section_node.nid] = section_ring_nids
                rbe3_section_map[section_node.nid] = section_ring_nids
                add_rbe3(section_node, independent_nids, record.component.component_name)

        fuselage_component_name = fuselage.component.component_name if fuselage is not None else None
        fuselage_structural_node_ids = (
            {node.structural_nid for node in fuselage.nodes}
            if fuselage is not None
            else set()
        )
        reserved_shared_shell_nids: set[int] = set()
        modal_used_shell_nids: set[int] = set()
        section_component_names: dict[int, str] = {}

        ordered_records = list(records_to_connect)
        if fuselage_component_name is not None:
            ordered_records.sort(key=lambda record: 0 if record.component.component_name == fuselage_component_name else 1)

        for record in ordered_records:
            component_name = record.component.component_name
            section_nodes = rbe3_section_nodes_by_component.get(component_name, [])
            if not section_nodes:
                continue
            for section_node in section_nodes:
                section_component_names[section_node.nid] = component_name

            axis_index = AXIS_INDEX[record.axis]
            section_candidates: dict[int, list[int]] = {section_node.nid: [] for section_node in section_nodes}
            component_node_xyz_by_nid: dict[int, tuple[float, float, float]] = {}
            component_available_nids: set[int] = set()
            excluded_nids: set[int] = set()
            if component_name != fuselage_component_name:
                excluded_nids = fuselage_structural_node_ids & {node.structural_nid for node in record.nodes}
                reserved_shared_shell_nids.update(excluded_nids)

            for node in record.nodes:
                structural_nid = node.structural_nid
                if structural_nid in excluded_nids:
                    continue
                component_node_xyz_by_nid.setdefault(structural_nid, node.xyz)
                component_available_nids.add(structural_nid)
                section_beam_node = min(
                    section_nodes,
                    key=lambda beam_node: abs(node.xyz[axis_index] - beam_node.xyz[axis_index]),
                )
                if structural_nid not in section_candidates[section_beam_node.nid]:
                    section_candidates[section_beam_node.nid].append(structural_nid)

            for section_node in section_nodes:
                assigned_nids = [
                    structural_nid
                    for structural_nid in section_candidates[section_node.nid]
                    if structural_nid not in modal_used_shell_nids
                ]
                assigned_set = set(assigned_nids)
                if len(assigned_nids) < 3:
                    supplemental_nids = sorted(
                        (
                            structural_nid
                            for structural_nid in component_available_nids
                            if structural_nid not in modal_used_shell_nids
                            and structural_nid not in assigned_set
                        ),
                        key=lambda structural_nid: _distance_squared(
                            component_node_xyz_by_nid[structural_nid],
                            section_node.xyz,
                        ),
                    )
                    for structural_nid in supplemental_nids:
                        assigned_nids.append(structural_nid)
                        assigned_set.add(structural_nid)
                        if len(assigned_nids) >= 3:
                            break

                if len(assigned_nids) < 3:
                    continue

                unique_assigned_nids = sorted(assigned_set)
                modal_section_shell_ring_map[section_node.nid] = unique_assigned_nids
                modal_used_shell_nids.update(unique_assigned_nids)

        modal_usage_counts: dict[int, int] = {}
        for shell_nids in modal_section_shell_ring_map.values():
            for structural_nid in shell_nids:
                modal_usage_counts[structural_nid] = modal_usage_counts.get(structural_nid, 0) + 1
        duplicate_modal_nids = [nid for nid, count in modal_usage_counts.items() if count > 1]
        if duplicate_modal_nids:
            raise ValueError(
                "Modal section shell nodes were assigned to multiple sections: "
                f"{duplicate_modal_nids[:10]}"
            )
        modal_reserved_shared_shell_node_count = len(reserved_shared_shell_nids)
        for section_beam_nid, shell_ring_nids in sorted(modal_section_shell_ring_map.items()):
            component_name = section_component_names.get(section_beam_nid, "")
            add_modal_rbe3(section_beam_nid, shell_ring_nids, component_name)

        expected_count = sum(
            len(rbe3_section_nodes_by_component.get(record.component.component_name, []))
            for record in records_to_connect
        )
        if len(rbe3_connections) != expected_count:
            raise ValueError(
                f"Generated {len(rbe3_connections)} RBE3 connections, expected {expected_count}."
            )

        modal_reference_section_beam_nid: int | None = None
        if reference_node is not None:
            reference_section_shell_nids = rbe3_section_map.get(reference_node.nid, [])
            modal_reference_section_beam_nid = reference_node.nid
            if modal_reference_section_beam_nid not in modal_section_shell_ring_map and fuselage is not None:
                fuselage_section_nodes = rbe3_section_nodes_by_component.get(fuselage.component.component_name, [])
                populated_modal_section_nodes = [
                    section_node
                    for section_node in fuselage_section_nodes
                    if section_node.nid in modal_section_shell_ring_map
                ]
                if populated_modal_section_nodes:
                    modal_reference_section_beam_nid = min(
                        populated_modal_section_nodes,
                        key=lambda section_node: abs(section_node.xyz[0] - reference_node.xyz[0]),
                    ).nid
            modal_reference_section_shell_nids = (
                modal_section_shell_ring_map.get(modal_reference_section_beam_nid, [])
                if modal_reference_section_beam_nid is not None
                else []
            )

        body_shell_nids: set[int] = set()
        modal_body_shell_nids: set[int] = set()
        if fuselage is not None:
            for section_node in rbe3_section_nodes_by_component.get(fuselage.component.component_name, []):
                if reference_node is not None and section_node.nid == reference_node.nid:
                    continue
                body_shell_nids.update(rbe3_section_map.get(section_node.nid, []))
                if modal_reference_section_beam_nid is not None and section_node.nid == modal_reference_section_beam_nid:
                    continue
                modal_body_shell_nids.update(modal_section_shell_ring_map.get(section_node.nid, []))
        body_section_shell_nids = sorted(body_shell_nids - set(reference_section_shell_nids))
        if not body_section_shell_nids and body_shell_nids:
            body_section_shell_nids = sorted(body_shell_nids)
        modal_body_section_shell_nids = sorted(modal_body_shell_nids - set(modal_reference_section_shell_nids))
        if not modal_body_section_shell_nids and modal_body_shell_nids:
            modal_body_section_shell_nids = sorted(modal_body_shell_nids)

    all_records: list[_ComponentRecord] = []
    for component in mesh.components:
        component_structural_node_ids = set(component.structural_node_ids)
        component_nodes = [
            node
            for node in mesh.nodes
            if node.structural_nid in component_structural_node_ids and node.zone_name == component.zone_name
        ]
        component_elements = _component_elements(mesh, component.zone_name)
        if not component_nodes or not component_elements:
            continue
        area, mass = _record_area_mass(mesh, component, component_elements, config)
        all_records.append(
            _ComponentRecord(
                component=component,
                nodes=component_nodes,
                elements=component_elements,
                role=_role_for_component(component.component_name, component.zone_name, config),
                axis=_axis_for_component(component.component_name, component.zone_name, component_nodes, config),
                area=area,
                mass=mass,
            )
        )

    center_of_gravity_xyz = _records_center_of_gravity(mesh, all_records, config)
    excluded_component_names = set(config.beam_excluded_components)
    excluded_records = [
        record
        for record in all_records
        if record.component.component_name in excluded_component_names
    ]
    records = [
        record
        for record in all_records
        if record.component.component_name not in excluded_component_names
    ]

    def add_mass_estimate(record: _ComponentRecord, area: float | None = None, mass: float | None = None) -> None:
        mass_estimates.append(
            ComponentMassEstimate(
                zone_name=record.component.zone_name,
                component_name=record.component.component_name,
                area=record.area if area is None else area,
                thickness=record.component.thickness,
                density=config.material_properties.density,
                mass=record.mass if mass is None else mass,
            )
        )

    def add_legacy_component(record: _ComponentRecord) -> None:
        axis_index = AXIS_INDEX[record.axis]
        axis_values = [node.xyz[axis_index] for node in record.nodes]
        axis_min = min(axis_values)
        axis_max = max(axis_values)
        length = max(axis_max - axis_min, 1.0e-6)
        segment_count = _segment_count_for_record(record, config)
        station_count = segment_count + 1

        station_nodes = [
            add_beam_node(
                _beam_node_xyz(record.nodes, axis_index, axis_min, axis_max, station, station_count),
                record.component.component_name,
                station,
            )
            for station in range(station_count)
        ]
        beam_property = add_property(record, record.mass, length, record.axis)
        distribution = _Distribution(
            masses=[0.0 for _ in station_nodes],
            inertias=[[0.0, 0.0, 0.0] for _ in station_nodes],
        )
        for element in record.elements:
            area, _, centroid = compute_element_geometry(mesh, element.node_refs)
            element_mass = area * record.component.thickness * config.material_properties.density
            station = _station_index(centroid[axis_index], axis_min, axis_max, station_count)
            beam_xyz = station_nodes[station].xyz
            dx = centroid[0] - beam_xyz[0]
            dy = centroid[1] - beam_xyz[1]
            dz = centroid[2] - beam_xyz[2]
            distribution.masses[station] += element_mass
            distribution.inertias[station][0] += element_mass * (dy * dy + dz * dz)
            distribution.inertias[station][1] += element_mass * (dx * dx + dz * dz)
            distribution.inertias[station][2] += element_mass * (dx * dx + dy * dy)
        for station in range(segment_count):
            add_beam_element(
                beam_property.pid,
                station_nodes[station].nid,
                station_nodes[station + 1].nid,
                record.axis,
                record.component.component_name,
            )
        for station, beam_node in enumerate(station_nodes):
            add_conm2(
                beam_node.nid,
                distribution.masses[station],
                distribution.inertias[station],
                record.component.component_name,
            )
        add_surface_to_beam_rbe3(record, station_nodes)
        add_mass_estimate(record)

    fuselage_records = [record for record in records if record.role == "fuselage"]
    use_branched_topology = (
        config.beam_topology.lower() in {"branched_two_segment", "branched_component_chain"}
        and bool(fuselage_records)
    )
    if not use_branched_topology:
        for record in records:
            add_legacy_component(record)
        generate_surface_to_section_rbe3(records)
        return EquivalentBeamModel(
            mass_estimates=mass_estimates,
            beam_properties=beam_properties,
            beam_nodes=beam_nodes,
            beam_elements=beam_elements,
            concentrated_masses=concentrated_masses,
            rbe3_connections=rbe3_connections,
            modal_rbe3_connections=modal_rbe3_connections,
            center_of_gravity_xyz=center_of_gravity_xyz,
            reference_section_shell_nids=reference_section_shell_nids,
            body_section_shell_nids=body_section_shell_nids,
            modal_reference_section_shell_nids=modal_reference_section_shell_nids,
            modal_body_section_shell_nids=modal_body_section_shell_nids,
            section_shell_ring_map=section_shell_ring_map,
            modal_section_shell_ring_map=modal_section_shell_ring_map,
            modal_reserved_shared_shell_node_count=modal_reserved_shared_shell_node_count,
            rbe3_section_map=rbe3_section_map,
        )

    fuselage = fuselage_records[0]
    fuselage_structural_node_ids = {node.structural_nid for node in fuselage.nodes}
    records_by_name = {record.component.component_name: record for record in records}
    processed_branch_names: set[str] = set()
    branch_definitions: list[_BranchDefinition] = []

    for pair in config.beam_symmetric_component_pairs:
        if len(pair) != 2:
            continue
        record_a = records_by_name.get(pair[0])
        record_b = records_by_name.get(pair[1])
        if record_a is None or record_b is None:
            continue
        if record_a.role not in _BRANCH_ROLES or record_b.role not in _BRANCH_ROLES:
            continue
        interface_a = _branch_interface_xyz(mesh, record_a, fuselage_structural_node_ids, config)
        interface_b = _branch_interface_xyz(mesh, record_b, fuselage_structural_node_ids, config)
        interface_standard = _symmetric_average(interface_a, interface_b, config)
        sides = []
        for record, interface_xyz in ((record_a, interface_a), (record_b, interface_b)):
            sides.append(
                _BranchSide(
                    record=record,
                    interface_xyz=interface_xyz,
                    parent_component=config.beam_component_parent_map.get(record.component.component_name),
                )
            )
        branch_definitions.append(
            _BranchDefinition(
                sides=sides,
                attach_x=interface_standard[_axis_index(config, "longitudinal")],
                axis=record_a.axis,
                paired=True,
            )
        )
        processed_branch_names.update({record_a.component.component_name, record_b.component.component_name})

    for record in records:
        if record is fuselage or record.component.component_name in processed_branch_names:
            continue
        if record.role in _BRANCH_ROLES:
            interface_xyz = _branch_interface_xyz(mesh, record, fuselage_structural_node_ids, config)
            branch_definitions.append(
                _BranchDefinition(
                    sides=[
                        _BranchSide(
                            record=record,
                            interface_xyz=interface_xyz,
                            parent_component=config.beam_component_parent_map.get(record.component.component_name),
                        )
                    ],
                    attach_x=interface_xyz[_axis_index(config, "longitudinal")],
                    axis=record.axis,
                    paired=False,
                )
            )
            processed_branch_names.add(record.component.component_name)

    longitudinal_index = _axis_index(config, "longitudinal")
    body_longitudinal_values = [node.xyz[longitudinal_index] for node in fuselage.nodes]
    body_longitudinal_min = min(body_longitudinal_values)
    body_longitudinal_max = max(body_longitudinal_values)
    fuselage_segment_count = _segment_count_for_record(fuselage, config)
    body_station_longitudinals = [
        body_longitudinal_min
        + (body_longitudinal_max - body_longitudinal_min) * station / fuselage_segment_count
        for station in range(fuselage_segment_count + 1)
    ]
    branch_definitions.sort(
        key=lambda branch: max(
            0 if side.parent_component is None else 1
            for side in branch.sides
        )
    )
    for branch in branch_definitions:
        body_station_longitudinals.append(
            _clamp(branch.attach_x, body_longitudinal_min, body_longitudinal_max)
        )
    if center_of_gravity_xyz is not None:
        body_station_longitudinals.append(
            _clamp(
                center_of_gravity_xyz[longitudinal_index],
                body_longitudinal_min,
                body_longitudinal_max,
            )
        )
    body_station_longitudinals = _unique_sorted(
        body_station_longitudinals,
        config.beam_attach_tolerance,
    )

    body_center = [
        sum(node.xyz[index] for node in fuselage.nodes) / len(fuselage.nodes)
        for index in range(3)
    ]
    body_station_nodes: list[BeamNode] = []
    for station_index, longitudinal_value in enumerate(body_station_longitudinals):
        xyz = list(body_center)
        xyz[longitudinal_index] = longitudinal_value
        body_station_nodes.append(
            add_beam_node(tuple(xyz), fuselage.component.component_name, station_index)
        )

    if center_of_gravity_xyz is not None:
        reference_longitudinal = _clamp(
            center_of_gravity_xyz[longitudinal_index],
            body_longitudinal_min,
            body_longitudinal_max,
        )
        reference_node = min(
            body_station_nodes,
            key=lambda beam_node: abs(beam_node.xyz[longitudinal_index] - reference_longitudinal),
        )

    body_property = add_property(
        fuselage,
        fuselage.mass,
        max(body_longitudinal_max - body_longitudinal_min, 1.0e-6),
        config.aircraft_axis_map["longitudinal"],
    )
    for first_node, second_node in zip(body_station_nodes, body_station_nodes[1:]):
        add_beam_element(
            body_property.pid,
            first_node.nid,
            second_node.nid,
            config.aircraft_axis_map["longitudinal"],
            fuselage.component.component_name,
        )

    body_distribution = _Distribution(
        masses=[0.0 for _ in body_station_nodes],
        inertias=[[0.0, 0.0, 0.0] for _ in body_station_nodes],
    )
    for element in fuselage.elements:
        area, _, centroid = compute_element_geometry(mesh, element.node_refs)
        element_mass = area * fuselage.component.thickness * config.material_properties.density
        station = body_station_nodes.index(_nearest_beam_node(centroid, body_station_nodes))
        beam_xyz = body_station_nodes[station].xyz
        dx = centroid[0] - beam_xyz[0]
        dy = centroid[1] - beam_xyz[1]
        dz = centroid[2] - beam_xyz[2]
        body_distribution.masses[station] += element_mass
        body_distribution.inertias[station][0] += element_mass * (dy * dy + dz * dz)
        body_distribution.inertias[station][1] += element_mass * (dx * dx + dz * dz)
        body_distribution.inertias[station][2] += element_mass * (dx * dx + dy * dy)

    for station, beam_node in enumerate(body_station_nodes):
        add_conm2(
            beam_node.nid,
            body_distribution.masses[station],
            body_distribution.inertias[station],
            fuselage.component.component_name,
        )
    add_surface_to_beam_rbe3(fuselage, body_station_nodes)
    add_mass_estimate(fuselage)

    def body_attach_node(attach_x: float) -> BeamNode:
        clamped_longitudinal = _clamp(
            attach_x,
            body_longitudinal_min,
            body_longitudinal_max,
        )
        return min(
            body_station_nodes,
            key=lambda beam_node: abs(beam_node.xyz[longitudinal_index] - clamped_longitudinal),
        )

    terminal_nodes_by_component: dict[str, BeamNode] = {}
    branch_nodes_by_component: dict[str, list[BeamNode]] = {}
    legacy_branch_station_count: int | None = None
    if not config.beam_component_segments:
        branch_component_count = sum(len(branch.sides) for branch in branch_definitions)
        if branch_component_count > 0:
            remaining_node_target = max(config.beam_min_total_nodes - len(body_station_nodes), 0)
            legacy_branch_station_count = max(
                2,
                ceil(remaining_node_target / branch_component_count),
            )
    lateral_index = _axis_index(config, "lateral")
    for branch in branch_definitions:
        if branch.paired and len(branch.sides) == 2:
            side_a, side_b = branch.sides
            branch_station_count = max(
                _segment_count_for_record(side.record, config) + 1
                for side in branch.sides
            )
            if legacy_branch_station_count is not None:
                branch_station_count = max(branch_station_count, legacy_branch_station_count)
            total_pair_mass = side_a.record.mass + side_b.record.mass
            total_pair_area = side_a.record.area + side_b.record.area
            side_mass = 0.5 * total_pair_mass
            side_area = 0.5 * total_pair_area

            raw_station_xyzs_by_component = {
                side.record.component.component_name: _branch_station_xyzs(
                    mesh,
                    side.record,
                    branch_station_count,
                    side.interface_xyz,
                    config,
                )
                for side in branch.sides
            }
            standard_station_xyzs = [
                _symmetric_average(
                    raw_station_xyzs_by_component[side_a.record.component.component_name][station_index],
                    raw_station_xyzs_by_component[side_b.record.component.component_name][station_index],
                    config,
                )
                for station_index in range(branch_station_count)
            ]

            side_nodes: dict[str, list[BeamNode]] = {}
            raw_distributions: list[_Distribution] = []
            for side in branch.sides:
                sign = 1.0 if _mean_xyz(side.record.nodes)[lateral_index] >= 0.0 else -1.0
                side.station_xyzs = []
                for xyz in standard_station_xyzs:
                    signed_xyz = list(xyz)
                    signed_xyz[lateral_index] = sign * abs(signed_xyz[lateral_index])
                    side.station_xyzs.append(tuple(signed_xyz))
                station_nodes = [
                    add_beam_node(xyz, side.record.component.component_name, station_index)
                    for station_index, xyz in enumerate(side.station_xyzs)
                ]
                side_nodes[side.record.component.component_name] = station_nodes
                attach_node = (
                    min(
                        branch_nodes_by_component[side.parent_component],
                        key=lambda node: _distance_squared(node.xyz, side.interface_xyz),
                    )
                    if side.parent_component is not None
                    and side.parent_component in branch_nodes_by_component
                    else body_attach_node(branch.attach_x)
                )
                raw_distributions.append(
                    _scale_distribution(
                        _distribute_elements_to_nodes(mesh, side.record, station_nodes),
                        side.record.mass,
                        config.material_properties.density,
                    )
                )
                length = _polyline_length([attach_node.xyz, *[node.xyz for node in station_nodes]])
                beam_property = add_property(side.record, side_mass, max(length, 1.0e-6), branch.axis)
                add_beam_element(
                    beam_property.pid,
                    attach_node.nid,
                    station_nodes[0].nid,
                    branch.axis,
                    side.record.component.component_name,
                )
                for first_node, second_node in zip(station_nodes, station_nodes[1:]):
                    add_beam_element(
                        beam_property.pid,
                        first_node.nid,
                        second_node.nid,
                        branch.axis,
                        side.record.component.component_name,
                    )

            symmetric_distribution = _combine_symmetric_distributions(raw_distributions[0], raw_distributions[1])
            for side in branch.sides:
                station_nodes = side_nodes[side.record.component.component_name]
                for station_index, beam_node in enumerate(station_nodes):
                    add_conm2(
                        beam_node.nid,
                        symmetric_distribution.masses[station_index],
                        symmetric_distribution.inertias[station_index],
                        side.record.component.component_name,
                    )
                add_surface_to_beam_rbe3(side.record, station_nodes)
                add_mass_estimate(side.record, area=side_area, mass=side_mass)
                terminal_nodes_by_component[side.record.component.component_name] = station_nodes[-1]
                branch_nodes_by_component[side.record.component.component_name] = station_nodes
        else:
            side = branch.sides[0]
            branch_station_count = _segment_count_for_record(side.record, config) + 1
            if legacy_branch_station_count is not None:
                branch_station_count = max(branch_station_count, legacy_branch_station_count)
            side.station_xyzs = _branch_station_xyzs(
                mesh,
                side.record,
                branch_station_count,
                side.interface_xyz,
                config,
            )
            station_nodes = [
                add_beam_node(xyz, side.record.component.component_name, station_index)
                for station_index, xyz in enumerate(side.station_xyzs)
            ]
            attach_node = (
                min(
                    branch_nodes_by_component[side.parent_component],
                    key=lambda node: _distance_squared(node.xyz, side.interface_xyz),
                )
                if side.parent_component is not None
                and side.parent_component in branch_nodes_by_component
                else body_attach_node(branch.attach_x)
            )
            length = _polyline_length([attach_node.xyz, *[node.xyz for node in station_nodes]])
            beam_property = add_property(side.record, side.record.mass, max(length, 1.0e-6), branch.axis)
            add_beam_element(
                beam_property.pid,
                attach_node.nid,
                station_nodes[0].nid,
                branch.axis,
                side.record.component.component_name,
            )
            for first_node, second_node in zip(station_nodes, station_nodes[1:]):
                add_beam_element(
                    beam_property.pid,
                    first_node.nid,
                    second_node.nid,
                    branch.axis,
                    side.record.component.component_name,
                )
            distribution = _scale_distribution(
                _distribute_elements_to_nodes(mesh, side.record, station_nodes),
                side.record.mass,
                config.material_properties.density,
            )
            for station_index, beam_node in enumerate(station_nodes):
                add_conm2(
                    beam_node.nid,
                    distribution.masses[station_index],
                    distribution.inertias[station_index],
                    side.record.component.component_name,
                )
            add_surface_to_beam_rbe3(side.record, station_nodes)
            add_mass_estimate(side.record)
            terminal_nodes_by_component[side.record.component.component_name] = station_nodes[-1]
            branch_nodes_by_component[side.record.component.component_name] = station_nodes

    for record in records:
        if record is fuselage or record.component.component_name in processed_branch_names:
            continue
        if record.role not in _BRANCH_ROLES:
            add_legacy_component(record)

    for record in excluded_records:
        parent_component = config.spline_component_parent_map.get(record.component.component_name)
        parent_nodes = rbe3_section_nodes_by_component.get(parent_component or "", [])
        if not parent_nodes:
            raise ValueError(
                f"Excluded beam component {record.component.component_name!r} requires "
                "spline_component_parent_map to an active beam component."
            )
        mass_by_node: dict[int, float] = {node.nid: 0.0 for node in parent_nodes}
        inertia_by_node: dict[int, list[float]] = {
            node.nid: [0.0, 0.0, 0.0] for node in parent_nodes
        }
        for element in record.elements:
            area, _, centroid = compute_element_geometry(mesh, element.node_refs)
            element_mass = area * record.component.thickness * config.material_properties.density
            beam_node = _nearest_beam_node(centroid, parent_nodes)
            dx = centroid[0] - beam_node.xyz[0]
            dy = centroid[1] - beam_node.xyz[1]
            dz = centroid[2] - beam_node.xyz[2]
            mass_by_node[beam_node.nid] += element_mass
            inertia_by_node[beam_node.nid][0] += element_mass * (dy * dy + dz * dz)
            inertia_by_node[beam_node.nid][1] += element_mass * (dx * dx + dz * dz)
            inertia_by_node[beam_node.nid][2] += element_mass * (dx * dx + dy * dy)
        for parent_node in parent_nodes:
            if mass_by_node[parent_node.nid] > 0.0:
                add_conm2(
                    parent_node.nid,
                    mass_by_node[parent_node.nid],
                    inertia_by_node[parent_node.nid],
                    record.component.component_name,
                )
        add_mass_estimate(record)

    if not _beam_graph_is_connected(beam_nodes, beam_elements):
        raise ValueError("Generated equivalent beam skeleton is disconnected.")

    generate_surface_to_section_rbe3(records)

    return EquivalentBeamModel(
        mass_estimates=mass_estimates,
        beam_properties=beam_properties,
        beam_nodes=beam_nodes,
        beam_elements=beam_elements,
        concentrated_masses=concentrated_masses,
        rbe3_connections=rbe3_connections,
        modal_rbe3_connections=modal_rbe3_connections,
        center_of_gravity_xyz=center_of_gravity_xyz,
        reference_grid_id=reference_node.nid if reference_node is not None else None,
        reference_point_xyz=reference_node.xyz if reference_node is not None else None,
        reference_section_shell_nids=reference_section_shell_nids,
        body_section_shell_nids=body_section_shell_nids,
        modal_reference_section_shell_nids=modal_reference_section_shell_nids,
        modal_body_section_shell_nids=modal_body_section_shell_nids,
        section_shell_ring_map=section_shell_ring_map,
        modal_section_shell_ring_map=modal_section_shell_ring_map,
        modal_reserved_shared_shell_node_count=modal_reserved_shared_shell_node_count,
        rbe3_section_map=rbe3_section_map,
    )


def write_mass_summary_csv(beam_model: EquivalentBeamModel, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open_result(target, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["zone_name", "component_name", "area_m2", "thickness_m", "density_kg_m3", "mass_kg"])
        for item in beam_model.mass_estimates:
            writer.writerow([item.zone_name, item.component_name, item.area, item.thickness, item.density, item.mass])
        writer.writerow(["TOTAL", "TOTAL", "", "", "", beam_model.total_mass])
        if beam_model.center_of_gravity_xyz is not None:
            writer.writerow(["CENTER_OF_GRAVITY", "", beam_model.center_of_gravity_xyz[0], beam_model.center_of_gravity_xyz[1], beam_model.center_of_gravity_xyz[2], ""])
        if beam_model.reference_grid_id is not None and beam_model.reference_point_xyz is not None:
            writer.writerow(["REFERENCE_GRID", beam_model.reference_grid_id, beam_model.reference_point_xyz[0], beam_model.reference_point_xyz[1], beam_model.reference_point_xyz[2], ""])
    return target


def format_mass_summary_lines(beam_model: EquivalentBeamModel) -> list[str]:
    lines = [
        "Mass estimate:",
        f"  total_shell_mass_kg: {beam_model.total_mass:.3f}",
    ]
    if beam_model.center_of_gravity_xyz is not None:
        x_value, y_value, z_value = beam_model.center_of_gravity_xyz
        lines.append(f"  center_of_gravity_xyz_m: ({x_value:.6g}, {y_value:.6g}, {z_value:.6g})")
    if beam_model.reference_grid_id is not None and beam_model.reference_point_xyz is not None:
        x_value, y_value, z_value = beam_model.reference_point_xyz
        lines.append(
            f"  reference_grid_id: {beam_model.reference_grid_id}, "
            f"reference_point_xyz_m: ({x_value:.6g}, {y_value:.6g}, {z_value:.6g})"
        )
    for item in beam_model.mass_estimates:
        lines.append(
            "  "
            f"{item.component_name}: area_m2={item.area:.3f}, "
            f"thickness_m={item.thickness:.4f}, mass_kg={item.mass:.3f}"
        )
    return lines
