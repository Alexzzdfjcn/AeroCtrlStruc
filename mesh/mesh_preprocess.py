from __future__ import annotations

from config import ProjectConfig

from .mesh_data import (
    ComponentInfo,
    PreparedNode,
    PreparedSurfaceElement,
    PreparedSurfaceMesh,
    TecplotDataset,
)


def _scaled_xyz(xyz: tuple[float, float, float], scale: float) -> tuple[float, float, float]:
    return (xyz[0] * scale, xyz[1] * scale, xyz[2] * scale)


def _resolved_pressure(zone, connectivity: tuple[int, ...], element_index: int) -> float | None:
    if not zone.pressures:
        return None
    if zone.pressure_location == "cell-centered":
        return zone.pressures[element_index]
    node_pressures = [zone.pressures[node_id - 1] for node_id in connectivity]
    return sum(node_pressures) / len(node_pressures)


def prepare_surface_mesh(dataset: TecplotDataset, config: ProjectConfig) -> PreparedSurfaceMesh:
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
            scaled_xyz = _scaled_xyz(xyz, config.coordinate_scale)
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

    return PreparedSurfaceMesh(
        nodes=nodes,
        elements=elements,
        components=components,
        source_file=dataset.source_file,
    )
