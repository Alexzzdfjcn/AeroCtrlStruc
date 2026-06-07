from __future__ import annotations

from collections import defaultdict

from config import ProjectConfig
from mesh.mesh_data import (
    ForceMomentResult,
    NodalPressureRecord,
    PreparedSurfaceMesh,
    PressureMappingResult,
)
from mesh.normals import compute_element_geometry, cross, norm, vector_add, vector_scale, vector_sub


def _resolved_pressure_value(raw_pressure: float, config: ProjectConfig) -> float:
    if config.use_cp:
        return raw_pressure * config.q_inf
    if config.pressure_reference_mode == "absolute_minus_pinf":
        return raw_pressure - config.p_inf
    return raw_pressure


def _pressure_coefficient(resolved_pressure: float, raw_pressure: float, config: ProjectConfig) -> float | None:
    if config.use_cp:
        return raw_pressure
    if config.q_inf == 0.0:
        return None
    return resolved_pressure / config.q_inf


def map_element_pressure_to_nodal(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
) -> PressureMappingResult:
    if config.mapping_method.lower() != "area_weighted":
        raise ValueError(f"Unsupported mapping_method: {config.mapping_method}")

    numerator_by_node_ref: dict[int, float] = defaultdict(float)
    raw_numerator_by_node_ref: dict[int, float] = defaultdict(float)
    denominator_by_node_ref: dict[int, float] = defaultdict(float)
    area_vector_by_node_ref: dict[int, tuple[float, float, float]] = defaultdict(
        lambda: (0.0, 0.0, 0.0)
    )

    direct_force = (0.0, 0.0, 0.0)
    direct_moment = (0.0, 0.0, 0.0)

    for element in mesh.elements:
        if element.pressure_value is None:
            continue

        area, area_vector, centroid = compute_element_geometry(mesh, element.node_refs)
        raw_pressure = element.pressure_value
        resolved_pressure = _resolved_pressure_value(raw_pressure, config)

        for node_ref in element.node_refs:
            numerator_by_node_ref[node_ref] += resolved_pressure * area
            raw_numerator_by_node_ref[node_ref] += raw_pressure * area
            denominator_by_node_ref[node_ref] += area
            area_vector_by_node_ref[node_ref] = vector_add(
                area_vector_by_node_ref[node_ref],
                vector_scale(area_vector, 1.0 / len(element.node_refs)),
            )

        element_force = vector_scale(area_vector, config.pressure_sign * resolved_pressure)
        lever_arm = vector_sub(centroid, config.reference_point)
        element_moment = cross(lever_arm, element_force)
        direct_force = vector_add(direct_force, element_force)
        direct_moment = vector_add(direct_moment, element_moment)

    nodal_records: list[NodalPressureRecord] = []
    mapped_force = (0.0, 0.0, 0.0)
    mapped_moment = (0.0, 0.0, 0.0)

    for node in mesh.nodes:
        denominator = denominator_by_node_ref[node.node_ref]
        if denominator <= 0.0:
            mapped_pressure = 0.0
            mapped_raw_pressure = 0.0
            area_vector = (0.0, 0.0, 0.0)
        else:
            mapped_pressure = numerator_by_node_ref[node.node_ref] / denominator
            mapped_raw_pressure = raw_numerator_by_node_ref[node.node_ref] / denominator
            area_vector = area_vector_by_node_ref[node.node_ref]

        tributary_area = norm(area_vector)
        mapped_cp = _pressure_coefficient(mapped_pressure, mapped_raw_pressure, config)
        force = vector_scale(area_vector, config.pressure_sign * mapped_pressure)
        lever_arm = vector_sub(node.xyz, config.reference_point)
        moment = cross(lever_arm, force)

        nodal_records.append(
            NodalPressureRecord(
                node_ref=node.node_ref,
                structural_nid=node.structural_nid,
                aerodynamic_nid=node.aerodynamic_nid,
                zone_name=node.zone_name,
                pressure=mapped_pressure,
                tributary_area=tributary_area,
                area_vector=area_vector,
                raw_pressure=mapped_raw_pressure,
                resolved_pressure=mapped_pressure,
                pressure_coefficient=mapped_cp,
            )
        )
        mapped_force = vector_add(mapped_force, force)
        mapped_moment = vector_add(mapped_moment, moment)

    if config.use_cp:
        pressure_source = "cp*q_inf_area_weighted_to_nodes"
    elif config.pressure_reference_mode == "absolute_minus_pinf":
        pressure_source = "absolute_pressure_minus_p_inf_area_weighted_to_nodes"
    else:
        pressure_source = "pressure_area_weighted_to_nodes"
    return PressureMappingResult(
        nodal_pressures=nodal_records,
        direct_result=ForceMomentResult(config.reference_point, direct_force, direct_moment),
        mapped_result=ForceMomentResult(config.reference_point, mapped_force, mapped_moment),
        pressure_source=pressure_source,
        diagnostics={
            "use_cp": config.use_cp,
            "pressure_reference_mode": config.pressure_reference_mode,
            "p_inf": config.p_inf,
            "q_inf": config.q_inf,
            "pressure_sign": config.pressure_sign,
            "mapped_node_count": len(nodal_records),
        },
    )
