from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import atan2, pi, sqrt

from scipy.spatial import cKDTree

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedSurfaceMesh


@dataclass(frozen=True)
class MassContribution:
    component_name: str
    source: str
    mass_kg: float
    centroid_xyz: tuple[float, float, float]
    inertia_diagonal_kg_m2: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ResolvedConcentratedMass:
    eid: int
    name: str
    attachment_nid: int
    mass_kg: float
    offset_xyz: tuple[float, float, float]
    centroid_xyz: tuple[float, float, float]
    inertia_kg_m2: tuple[float, float, float, float, float, float]


@dataclass
class ModalMassDistribution:
    component_area_m2: dict[str, float] = field(default_factory=dict)
    component_nsm_kg_m2: dict[str, float] = field(default_factory=dict)
    component_nsm_mass_kg: dict[str, float] = field(default_factory=dict)
    component_frame_mass_kg: dict[str, float] = field(default_factory=dict)
    concentrated_masses: list[ResolvedConcentratedMass] = field(default_factory=list)
    contributions: list[MassContribution] = field(default_factory=list)
    nodal_translational_mass_kg: dict[int, float] = field(default_factory=dict)
    frame_mass_records: list[dict[str, object]] = field(default_factory=list)
    element_nsm_kg_per_unit: dict[int, float] = field(default_factory=dict)
    distributed_nsm_records: list[dict[str, object]] = field(default_factory=list)
    structural_mass_kg: float = 0.0
    target_total_mass_kg: float | None = None

    @property
    def total_mass_kg(self) -> float:
        return sum(item.mass_kg for item in self.contributions)


def _triangle_area_centroid(points: list[tuple[float, float, float]]) -> tuple[float, tuple[float, float, float]]:
    ax, ay, az = points[0]
    bx, by, bz = points[1]
    cx, cy, cz = points[2]
    ab = (bx - ax, by - ay, bz - az)
    ac = (cx - ax, cy - ay, cz - az)
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    area = 0.5 * sqrt(sum(value * value for value in cross))
    return area, ((ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, (az + bz + cz) / 3.0)


def _element_area_centroid(points: list[tuple[float, float, float]]) -> tuple[float, tuple[float, float, float]]:
    if len(points) == 3:
        return _triangle_area_centroid(points)
    area_a, centroid_a = _triangle_area_centroid(points[:3])
    area_b, centroid_b = _triangle_area_centroid([points[0], points[2], points[3]])
    area = area_a + area_b
    centroid = tuple(
        (area_a * centroid_a[index] + area_b * centroid_b[index]) / area
        for index in range(3)
    )
    return area, centroid


def resolve_modal_mass_distribution(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
) -> ModalMassDistribution:
    result = ModalMassDistribution()
    component_by_zone = {component.zone_name: component for component in mesh.components}
    area_centroids: dict[str, list[tuple[float, tuple[float, float, float], list[int]]]] = defaultdict(list)

    def lump_mass(node_ids: list[int], mass_kg: float) -> None:
        if not node_ids or mass_kg == 0.0:
            return
        share = mass_kg / len(node_ids)
        for node_id in node_ids:
            result.nodal_translational_mass_kg[node_id] = (
                result.nodal_translational_mass_kg.get(node_id, 0.0) + share
            )

    for element in mesh.elements:
        component = component_by_zone[element.zone_name]
        points = [mesh.node_by_ref(node_ref).xyz for node_ref in element.node_refs]
        area, centroid = _element_area_centroid(points)
        structural_nids = [mesh.node_by_ref(node_ref).structural_nid for node_ref in element.node_refs]
        result.component_area_m2[component.component_name] = (
            result.component_area_m2.get(component.component_name, 0.0) + area
        )
        area_centroids[component.component_name].append((area, centroid, structural_nids))
        shell_mass = area * component.thickness * config.material_properties.density
        result.contributions.append(
            MassContribution(
                component.component_name,
                "shell",
                shell_mass,
                centroid,
            )
        )
        lump_mass(structural_nids, shell_mass)

    if beam_model is not None:
        nodes = {node.nid: node for node in beam_model.beam_nodes}
        properties = {item.pid: item for item in beam_model.beam_properties}
        for element in beam_model.beam_elements:
            node_a = nodes[element.ga]
            node_b = nodes[element.gb]
            length = sqrt(sum((right - left) ** 2 for left, right in zip(node_a.xyz, node_b.xyz)))
            centroid = tuple(0.5 * (left + right) for left, right in zip(node_a.xyz, node_b.xyz))
            result.contributions.append(
                MassContribution(
                    element.component_name,
                    "wing_box_spar_cap" if element.component_name == "internal_wing_spar_cap" else "beam",
                    length * properties[element.pid].area * config.material_properties.density,
                    centroid,
                )
            )
            lump_mass(
                [element.ga, element.gb],
                length * properties[element.pid].area * config.material_properties.density,
            )
        shell_properties = {item.pid: item for item in beam_model.internal_shell_properties}
        for element in beam_model.internal_shell_elements:
            points = [nodes[nid].xyz for nid in element.node_ids]
            area, centroid = _element_area_centroid(points)
            shell_property = shell_properties[element.pid]
            result.contributions.append(
                MassContribution(
                    element.component_name,
                    element.component_name.removeprefix("internal_wing_"),
                    area * shell_property.thickness * config.material_properties.density,
                    centroid,
                )
            )
            lump_mass(
                element.node_ids,
                area * shell_property.thickness * config.material_properties.density,
            )

    result.structural_mass_kg = sum(item.mass_kg for item in result.contributions)
    if not config.active_mass_case:
        return result

    mass_case = config.mass_cases[config.active_mass_case]
    result.target_total_mass_kg = mass_case.target_total_mass_kg
    point_mass_total = sum(item.mass_kg for item in mass_case.concentrated_mass_items)
    distributable_mass = mass_case.target_total_mass_kg - result.structural_mass_kg - point_mass_total
    if distributable_mass < -1.0e-6:
        raise ValueError(
            f"Mass case {config.active_mass_case!r} target {mass_case.target_total_mass_kg:.6g} kg is below "
            f"structural plus concentrated mass {result.structural_mass_kg + point_mass_total:.6g} kg."
        )

    frame_mass_by_nid: dict[int, float] = defaultdict(float)
    frame_mass_metadata: dict[int, tuple[str, int, int, float, float]] = {}
    distributed_mass_by_eid: dict[int, float] = defaultdict(float)
    support_geometry: dict[int, tuple[float, tuple[float, float, float], list[int], str]] = {}
    support_tree_by_component: dict[str, tuple[list[int], cKDTree]] = {}
    if beam_model is not None:
        internal_nodes = {node.nid: node for node in beam_model.beam_nodes}
        for element in beam_model.beam_elements:
            node_a = internal_nodes[element.ga]
            node_b = internal_nodes[element.gb]
            length = sqrt(sum((right - left) ** 2 for left, right in zip(node_a.xyz, node_b.xyz)))
            centroid = tuple(0.5 * (left + right) for left, right in zip(node_a.xyz, node_b.xyz))
            support_geometry[element.eid] = (
                length,
                centroid,
                [element.ga, element.gb],
                element.component_name,
            )
        for element in beam_model.internal_shell_elements:
            points = [internal_nodes[nid].xyz for nid in element.node_ids]
            element_area, centroid = _element_area_centroid(points)
            support_geometry[element.eid] = (
                element_area,
                centroid,
                list(element.node_ids),
                element.component_name,
            )
    for component_name, fraction in mass_case.component_nsm_fraction.items():
        area = result.component_area_m2.get(component_name, 0.0)
        if area <= 0.0:
            raise ValueError(f"Mass case component {component_name!r} has no shell area in the prepared mesh.")
        base_nsm_mass = max(distributable_mass, 0.0) * fraction
        is_refined_fuselage = (
            component_name == "fuselage"
            and config.fuselage_structure_refinement_enabled
            and bool(beam_model and beam_model.fuselage_frame_nodes_by_component.get(component_name))
        )
        retained_fraction = (
            config.fuselage_skin_nsm_retained_fraction if is_refined_fuselage else 1.0
        )
        nsm_mass = base_nsm_mass * retained_fraction
        result.component_nsm_mass_kg[component_name] = nsm_mass
        result.component_nsm_kg_m2[component_name] = nsm_mass / area
        frame_nodes_by_component = (
            beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
            if beam_model is not None
            else []
        )
        frame_metadata_by_component = (
            beam_model.fuselage_frame_metadata_by_component.get(component_name, [])
            if beam_model is not None
            else []
        )
        if (
            config.fuselage_frame_mass_distribution == "distributed_element_nsm"
            and is_refined_fuselage
        ):
            support_ids = beam_model.fuselage_support_element_ids_by_component.get(component_name, [])
            if not support_ids:
                raise ValueError("Distributed fuselage NSM requires frame/longeron/bulkhead support elements.")
            support_tree_by_component[component_name] = (
                support_ids,
                cKDTree([support_geometry[eid][1] for eid in support_ids]),
            )
        beam_nodes_by_id = (
            {node.nid: node for node in beam_model.beam_nodes}
            if beam_model is not None
            else {}
        )
        longitudinal_index, lateral_index, vertical_index = (
            {"x": 0, "y": 1, "z": 2}[config.aircraft_axis_map[key]]
            for key in ("longitudinal", "lateral", "vertical")
        )

        for element_area, centroid, structural_nids in area_centroids[component_name]:
            full_element_nsm = base_nsm_mass * element_area / area
            retained_element_nsm = full_element_nsm * retained_fraction
            result.contributions.append(
                MassContribution(component_name, "nsm", retained_element_nsm, centroid)
            )
            lump_mass(structural_nids, retained_element_nsm)
            if not is_refined_fuselage or not frame_metadata_by_component:
                continue
            transferred_mass = full_element_nsm * config.fuselage_frame_mass_fraction
            if config.fuselage_frame_mass_distribution == "distributed_element_nsm":
                support_ids, support_tree = support_tree_by_component[component_name]
                _distance, nearest_index = support_tree.query(centroid, k=1)
                nearest_eid = support_ids[int(nearest_index)]
                distributed_mass_by_eid[nearest_eid] += transferred_mass
                continue
            nearest_station = min(
                range(len(frame_metadata_by_component)),
                key=lambda index: abs(
                    centroid[longitudinal_index]
                    - frame_metadata_by_component[index]["longitudinal"]
                ),
            )
            metadata = frame_metadata_by_component[nearest_station]
            lateral_radius = max(metadata["radius_lateral"], 1.0e-9)
            vertical_radius = max(metadata["radius_vertical"], 1.0e-9)
            angle = atan2(
                (centroid[vertical_index] - metadata["center_vertical"]) / vertical_radius,
                (centroid[lateral_index] - metadata["center_lateral"]) / lateral_radius,
            ) % (2.0 * pi)
            nearest_sector = min(
                range(len(config.fuselage_longeron_angles_deg)),
                key=lambda index: abs(
                    ((angle - config.fuselage_longeron_angles_deg[index] * pi / 180.0 + pi) % (2.0 * pi)) - pi
                ),
            )
            attachment_nid = frame_nodes_by_component[nearest_station][nearest_sector]
            frame_mass_by_nid[attachment_nid] += transferred_mass
            frame_mass_metadata[attachment_nid] = (
                component_name,
                nearest_station,
                nearest_sector,
                float(metadata["x_fraction"]),
                float(config.fuselage_longeron_angles_deg[nearest_sector]),
            )

    for eid, mass_kg in sorted(distributed_mass_by_eid.items()):
        measure, centroid, node_ids, support_component = support_geometry[eid]
        if measure <= 0.0:
            raise ValueError(f"Distributed NSM target element {eid} has non-positive measure.")
        value = mass_kg / measure
        result.element_nsm_kg_per_unit[eid] = value
        result.component_frame_mass_kg["fuselage"] = (
            result.component_frame_mass_kg.get("fuselage", 0.0) + mass_kg
        )
        result.distributed_nsm_records.append(
            {
                "component": "fuselage",
                "target_eid": eid,
                "target_component": support_component,
                "measure_m_or_m2": measure,
                "nsm_kg_per_m_or_m2": value,
                "mass_kg": mass_kg,
                "centroid_x_m": centroid[0],
                "centroid_y_m": centroid[1],
                "centroid_z_m": centroid[2],
            }
        )
        result.contributions.append(
            MassContribution("fuselage", "distributed_element_nsm", mass_kg, centroid)
        )
        lump_mass(node_ids, mass_kg)

    for index, (attachment_nid, mass_kg) in enumerate(sorted(frame_mass_by_nid.items())):
        if mass_kg <= 0.0:
            continue
        if beam_model is None:
            raise ValueError("Fuselage frame mass transfer requires an internal structure model.")
        attachment_node = next(node for node in beam_model.beam_nodes if node.nid == attachment_nid)
        component_name, station, sector, x_fraction, angle_deg = frame_mass_metadata[attachment_nid]
        name = f"fuselage_frame_mass_{station + 1:02d}_{sector + 1:02d}"
        result.component_frame_mass_kg[component_name] = (
            result.component_frame_mass_kg.get(component_name, 0.0) + mass_kg
        )
        result.concentrated_masses.append(
            ResolvedConcentratedMass(
                config.fuselage_frame_conm2_id_offset + index,
                name,
                attachment_nid,
                mass_kg,
                (0.0, 0.0, 0.0),
                attachment_node.xyz,
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        )
        result.frame_mass_records.append(
            {
                "component": component_name,
                "station_index": station,
                "sector_index": sector,
                "x_fraction": x_fraction,
                "angle_deg": angle_deg,
                "attachment_nid": attachment_nid,
                "mass_kg": mass_kg,
                "centroid_x_m": attachment_node.xyz[0],
                "centroid_y_m": attachment_node.xyz[1],
                "centroid_z_m": attachment_node.xyz[2],
            }
        )
        result.contributions.append(
            MassContribution(component_name, "fuselage_frame_conm2", mass_kg, attachment_node.xyz)
        )
        result.nodal_translational_mass_kg[attachment_nid] = (
            result.nodal_translational_mass_kg.get(attachment_nid, 0.0) + mass_kg
        )

    unique_nodes = {}
    for node in mesh.nodes:
        unique_nodes.setdefault(node.structural_nid, node.xyz)
    if beam_model is not None:
        for node in beam_model.beam_nodes:
            unique_nodes.setdefault(node.nid, node.xyz)
    for index, item in enumerate(mass_case.concentrated_mass_items):
        attachment_nid, attachment_xyz = min(
            unique_nodes.items(),
            key=lambda entry: sum((entry[1][axis] - item.xyz[axis]) ** 2 for axis in range(3)),
        )
        centroid = tuple(item.xyz[axis] + item.offset_xyz[axis] for axis in range(3))
        offset = tuple(centroid[axis] - attachment_xyz[axis] for axis in range(3))
        resolved = ResolvedConcentratedMass(
            config.modal_conm2_id_offset + index,
            item.name,
            attachment_nid,
            item.mass_kg,
            offset,
            centroid,
            item.inertia_kg_m2,
        )
        result.concentrated_masses.append(resolved)
        result.contributions.append(
            MassContribution(
                item.name,
                "conm2",
                item.mass_kg,
                centroid,
                (item.inertia_kg_m2[0], item.inertia_kg_m2[2], item.inertia_kg_m2[5]),
            )
        )

    return result
