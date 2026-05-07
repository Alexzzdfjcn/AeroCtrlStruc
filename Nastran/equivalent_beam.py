from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import (
    BeamElement,
    BeamNode,
    BeamProperty,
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


def _axis_for_component(component_name: str, zone_name: str, mesh_nodes: list[PreparedNode], config: ProjectConfig) -> str:
    configured_axis = config.beam_component_axis_map.get(component_name) or config.beam_component_axis_map.get(zone_name)
    if configured_axis:
        return configured_axis.lower()
    extents = []
    for axis_index in range(3):
        values = [node.xyz[axis_index] for node in mesh_nodes]
        extents.append(max(values) - min(values))
    return ("x", "y", "z")[extents.index(max(extents))]


def _beam_orientation(axis: str) -> tuple[float, float, float]:
    if axis == "z":
        return (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0)


def _station_index(axis_value: float, axis_min: float, axis_max: float, station_count: int) -> int:
    if axis_max <= axis_min:
        return 0
    fraction = (axis_value - axis_min) / (axis_max - axis_min)
    return min(max(round(fraction * (station_count - 1)), 0), station_count - 1)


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


def _element_centroid(mesh: PreparedSurfaceMesh, element: PreparedSurfaceElement) -> tuple[float, float, float]:
    _, _, centroid = compute_element_geometry(mesh, element.node_refs)
    return centroid


def _component_elements(mesh: PreparedSurfaceMesh, zone_name: str) -> list[PreparedSurfaceElement]:
    return [element for element in mesh.elements if element.zone_name == zone_name]


def build_equivalent_beam_model(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> EquivalentBeamModel | None:
    if config.mass_model.lower() != "beam_conm2":
        return None

    mass_estimates: list[ComponentMassEstimate] = []
    beam_properties: list[BeamProperty] = []
    beam_nodes: list[BeamNode] = []
    beam_elements: list[BeamElement] = []
    concentrated_masses: list[ConcentratedMass] = []
    rbe3_connections: list[Rbe3Connection] = []

    next_beam_nid = config.beam_grid_id_offset
    next_beam_eid = config.beam_element_id_offset
    next_property_id = config.beam_property_id_offset
    next_conm2_id = config.conm2_id_offset
    next_rbe3_id = config.rbe3_id_offset

    for component in mesh.components:
        component_nodes = [
            node
            for node in mesh.nodes
            if component.structural_node_start <= node.structural_nid <= component.structural_node_end
        ]
        component_elements = _component_elements(mesh, component.zone_name)
        if not component_nodes or not component_elements:
            continue

        axis = _axis_for_component(component.component_name, component.zone_name, component_nodes, config)
        axis_index = AXIS_INDEX[axis]
        axis_values = [node.xyz[axis_index] for node in component_nodes]
        axis_min = min(axis_values)
        axis_max = max(axis_values)
        length = max(axis_max - axis_min, 1.0e-6)
        segment_count = config.beam_default_segments
        station_count = segment_count + 1

        station_nodes: list[BeamNode] = []
        for station in range(station_count):
            beam_node = BeamNode(
                nid=next_beam_nid,
                xyz=_beam_node_xyz(component_nodes, axis_index, axis_min, axis_max, station, station_count),
                component_name=component.component_name,
                station_index=station,
            )
            station_nodes.append(beam_node)
            beam_nodes.append(beam_node)
            next_beam_nid += 1

        transverse_1, transverse_2 = _transverse_extents(component_nodes, axis_index)
        component_area = 0.0
        nodal_masses = [0.0 for _ in range(station_count)]
        nodal_inertia = [[0.0, 0.0, 0.0] for _ in range(station_count)]
        surface_nodes_by_station: dict[int, set[int]] = defaultdict(set)

        for element in component_elements:
            area, _, centroid = compute_element_geometry(mesh, element.node_refs)
            element_mass = area * component.thickness * config.material_properties.density
            component_area += area
            station = _station_index(centroid[axis_index], axis_min, axis_max, station_count)
            beam_xyz = station_nodes[station].xyz
            dx = centroid[0] - beam_xyz[0]
            dy = centroid[1] - beam_xyz[1]
            dz = centroid[2] - beam_xyz[2]
            nodal_masses[station] += element_mass
            nodal_inertia[station][0] += element_mass * (dy * dy + dz * dz)
            nodal_inertia[station][1] += element_mass * (dx * dx + dz * dz)
            nodal_inertia[station][2] += element_mass * (dx * dx + dy * dy)
            for node_ref in element.node_refs:
                surface_nodes_by_station[station].add(mesh.node_by_ref(node_ref).structural_nid)

        component_mass = sum(nodal_masses)
        beam_area = max(component_mass / max(config.material_properties.density * length, 1.0e-12), 1.0e-8)
        i1 = beam_area * transverse_1 * transverse_1 / 12.0
        i2 = beam_area * transverse_2 * transverse_2 / 12.0
        beam_property = BeamProperty(
            pid=next_property_id,
            mid=config.material_id,
            area=beam_area,
            i1=max(i1, 1.0e-12),
            i2=max(i2, 1.0e-12),
            j=max(i1 + i2, 1.0e-12),
            component_name=component.component_name,
        )
        beam_properties.append(beam_property)
        next_property_id += 1

        for station in range(segment_count):
            beam_elements.append(
                BeamElement(
                    eid=next_beam_eid,
                    pid=beam_property.pid,
                    ga=station_nodes[station].nid,
                    gb=station_nodes[station + 1].nid,
                    orientation=_beam_orientation(axis),
                    component_name=component.component_name,
                )
            )
            next_beam_eid += 1

        for station, beam_node in enumerate(station_nodes):
            ixx, iyy, izz = nodal_inertia[station]
            concentrated_masses.append(
                ConcentratedMass(
                    eid=next_conm2_id,
                    nid=beam_node.nid,
                    mass=nodal_masses[station],
                    inertia=(ixx, 0.0, iyy, 0.0, 0.0, izz),
                    component_name=component.component_name,
                )
            )
            next_conm2_id += 1
            independent_nids = sorted(surface_nodes_by_station.get(station, set()))
            if independent_nids:
                rbe3_connections.append(
                    Rbe3Connection(
                        eid=next_rbe3_id,
                        refgrid=beam_node.nid,
                        independent_nids=independent_nids,
                        component_name=component.component_name,
                    )
                )
                next_rbe3_id += 1

        mass_estimates.append(
            ComponentMassEstimate(
                zone_name=component.zone_name,
                component_name=component.component_name,
                area=component_area,
                thickness=component.thickness,
                density=config.material_properties.density,
                mass=component_mass,
            )
        )

    return EquivalentBeamModel(
        mass_estimates=mass_estimates,
        beam_properties=beam_properties,
        beam_nodes=beam_nodes,
        beam_elements=beam_elements,
        concentrated_masses=concentrated_masses,
        rbe3_connections=rbe3_connections,
    )


def write_mass_summary_csv(beam_model: EquivalentBeamModel, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["zone_name", "component_name", "area_m2", "thickness_m", "density_kg_m3", "mass_kg"])
        for item in beam_model.mass_estimates:
            writer.writerow([item.zone_name, item.component_name, item.area, item.thickness, item.density, item.mass])
        writer.writerow(["TOTAL", "TOTAL", "", "", "", beam_model.total_mass])
    return target


def format_mass_summary_lines(beam_model: EquivalentBeamModel) -> list[str]:
    lines = [
        "Mass estimate:",
        f"  total_shell_mass_kg: {beam_model.total_mass:.3f}",
    ]
    for item in beam_model.mass_estimates:
        lines.append(
            "  "
            f"{item.component_name}: area_m2={item.area:.3f}, "
            f"thickness_m={item.thickness:.4f}, mass_kg={item.mass:.3f}"
        )
    return lines
