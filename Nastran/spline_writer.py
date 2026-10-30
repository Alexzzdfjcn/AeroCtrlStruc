from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import BeamNode, EquivalentBeamModel, PreparedNode, PreparedSurfaceMesh
from mesh.normals import compute_element_geometry
from Nastran.card_comments import select_card_comments
from Nastran.pynastran_adapter import (
    add_reject_card_fields,
    new_bulk_model,
    resolve_bulk_field_size,
    write_bulk_include,
)
from project_io.bdf_writer import compress_ids_to_thru_fields


AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


def component_vsurface_aelist_id(config: ProjectConfig, component_index: int) -> int:
    return config.spline_vsurface_aelist_id_offset + component_index


def _distance_squared(point_a: tuple[float, float, float], point_b: tuple[float, float, float]) -> float:
    return sum((coord_a - coord_b) ** 2 for coord_a, coord_b in zip(point_a, point_b))


def _component_lookup(mesh: PreparedSurfaceMesh) -> dict[str, str]:
    return {
        component.zone_name: component.component_name
        for component in mesh.components
    }


def _beam_section_nodes_by_component(beam_model: EquivalentBeamModel) -> dict[str, list[BeamNode]]:
    beam_nodes_by_id = {node.nid: node for node in beam_model.beam_nodes}
    section_nodes_by_component: dict[str, list[BeamNode]] = {}
    for connection in beam_model.rbe3_connections:
        if connection.section_beam_nid is None:
            continue
        section_node = beam_nodes_by_id.get(connection.section_beam_nid)
        if section_node is None:
            continue
        section_nodes_by_component.setdefault(connection.component_name, []).append(section_node)
    for component_name, section_nodes in section_nodes_by_component.items():
        section_nodes_by_component[component_name] = sorted(
            section_nodes,
            key=lambda node: (node.station_index, node.nid),
        )
    return section_nodes_by_component


def _axis_index_for_component(component_name: str, config: ProjectConfig) -> int:
    mapped_name = config.spline_component_parent_map.get(component_name, component_name)
    return AXIS_INDEX[config.beam_component_axis_map.get(mapped_name, "x").lower()]


def _coupling_component(component_name: str, config: ProjectConfig) -> str:
    return config.spline_component_parent_map.get(component_name, component_name)


def _nearest_section_node(
    xyz: tuple[float, float, float],
    section_nodes: list[BeamNode],
    axis_index: int,
) -> BeamNode:
    return min(
        section_nodes,
        key=lambda beam_node: (
            abs(xyz[axis_index] - beam_node.xyz[axis_index]),
            _distance_squared(xyz, beam_node.xyz),
            beam_node.station_index,
            beam_node.nid,
        ),
    )


def _unique_structural_representatives(
    structural_mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
) -> dict[int, tuple[tuple[float, float, float], set[str]]]:
    zone_to_component = _component_lookup(structural_mesh)
    representatives: dict[int, tuple[tuple[float, float, float], set[str]]] = {}
    for node in structural_mesh.nodes:
        component_name = _coupling_component(zone_to_component[node.zone_name], config)
        existing = representatives.get(node.structural_nid)
        if existing is None:
            representatives[node.structural_nid] = (node.xyz, {component_name})
            continue
        existing_xyz, component_names = existing
        if existing_xyz != node.xyz:
            raise ValueError(
                f"Structural GRID {node.structural_nid} maps to inconsistent coordinates: {existing_xyz} vs {node.xyz}."
            )
        component_names.add(component_name)
    return representatives


def _section_key(connection_index: int) -> int:
    return connection_index


def _build_structural_section_sets(
    structural_mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    section_connections: list,
) -> dict[int, list[int]]:
    representatives = _unique_structural_representatives(structural_mesh, config)
    section_nodes_by_component = _beam_section_nodes_by_component(beam_model)
    section_sets: dict[int, list[int]] = {_section_key(index): [] for index, _ in enumerate(section_connections)}

    component_candidates_by_section: dict[int, list[int]] = {}
    for section_index, connection in enumerate(section_connections):
        component_name = connection.component_name
        component_candidates_by_section[section_index] = sorted(
            [
                structural_nid
                for structural_nid, (_, component_names) in representatives.items()
                if component_name in component_names
            ],
            key=lambda structural_nid: _distance_squared(
                representatives[structural_nid][0],
                next(
                    node.xyz
                    for node in section_nodes_by_component[component_name]
                    if node.nid == connection.section_beam_nid
                ),
            ),
        )

    for structural_nid, (xyz, component_names) in representatives.items():
        best_section_index: int | None = None
        best_key: tuple[float, float, int, int] | None = None
        for section_index, connection in enumerate(section_connections):
            component_name = connection.component_name
            if component_name not in component_names:
                continue
            section_nodes = section_nodes_by_component.get(component_name, [])
            if not section_nodes:
                continue
            axis_index = _axis_index_for_component(component_name, config)
            section_node = next(node for node in section_nodes if node.nid == connection.section_beam_nid)
            candidate_key = (
                abs(xyz[axis_index] - section_node.xyz[axis_index]),
                _distance_squared(xyz, section_node.xyz),
                section_node.station_index,
                section_node.nid,
            )
            if best_key is None or candidate_key < best_key:
                best_key = candidate_key
                best_section_index = section_index
        if best_section_index is not None:
            section_sets[best_section_index].append(structural_nid)

    for section_index, connection in enumerate(section_connections):
        unique_structural_nids = sorted(set(section_sets[section_index]))
        if len(unique_structural_nids) >= 3:
            section_sets[section_index] = unique_structural_nids
            continue
        supplemental_nids = component_candidates_by_section[section_index]
        for structural_nid in supplemental_nids:
            if structural_nid not in unique_structural_nids:
                unique_structural_nids.append(structural_nid)
            if len(unique_structural_nids) >= 3:
                break
        if not unique_structural_nids:
            raise ValueError(
                f"SPLINE section refgrid {connection.section_beam_nid} for component {connection.component_name!r} has no structural GRID points."
            )
        section_sets[section_index] = sorted(set(unique_structural_nids))
    return section_sets


def _build_structural_section_element_sets(
    structural_mesh: PreparedSurfaceMesh,
    structural_sets: dict[int, list[int]],
) -> dict[int, list[int]]:
    section_elements: dict[int, set[int]] = {
        section_index: set()
        for section_index in structural_sets
    }
    structural_node_sets = {
        section_index: set(node_ids)
        for section_index, node_ids in structural_sets.items()
    }
    for element in structural_mesh.elements:
        element_structural_nodes = {
            structural_mesh.node_by_ref(node_ref).structural_nid
            for node_ref in element.node_refs
        }
        for section_index, structural_node_ids in structural_node_sets.items():
            if element_structural_nodes.issubset(structural_node_ids):
                section_elements[section_index].add(element.structural_eid)

    for section_index, element_ids in section_elements.items():
        if not element_ids:
            raise ValueError(
                f"SPLINE section {section_index} has no structural shell elements for STRUC virtual surface coupling."
            )
    return {
        section_index: sorted(element_ids)
        for section_index, element_ids in section_elements.items()
    }


def _build_aero_section_sets(
    aero_mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel,
    config: ProjectConfig,
    section_connections: list,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    zone_to_component = _component_lookup(aero_mesh)
    section_nodes_by_component = _beam_section_nodes_by_component(beam_model)
    aero_element_ids_by_section: dict[int, list[int]] = {_section_key(index): [] for index, _ in enumerate(section_connections)}
    aero_nodes_by_section: dict[int, set[int]] = {_section_key(index): set() for index, _ in enumerate(section_connections)}

    # With a structural virtual surface, VSLIST is independent of the aero
    # element partition.  Assign each AEGRID node to exactly one nearest beam
    # section so conforming surface edges do not duplicate nodes across
    # adjacent SPLINE6 AELISTs.
    if config.spline_vstype.upper() == "STRUC":
        zone_to_component = _component_lookup(aero_mesh)
        for aero_node in aero_mesh.nodes:
            component_name = _coupling_component(zone_to_component[aero_node.zone_name], config)
            candidates: list[tuple[tuple[float, float, int, int], int]] = []
            for section_index, connection in enumerate(section_connections):
                if connection.component_name != component_name:
                    continue
                section_node = next(
                    node
                    for node in section_nodes_by_component[component_name]
                    if node.nid == connection.section_beam_nid
                )
                axis_index = _axis_index_for_component(component_name, config)
                candidates.append(
                    (
                        (
                            abs(aero_node.xyz[axis_index] - section_node.xyz[axis_index]),
                            _distance_squared(aero_node.xyz, section_node.xyz),
                            section_node.station_index,
                            section_node.nid,
                        ),
                        section_index,
                    )
                )
            if not candidates:
                raise ValueError(
                    f"Aerodynamic GRID {aero_node.aerodynamic_nid} has no SPLINE6 section "
                    f"for coupled component {component_name!r}."
                )
            _, section_index = min(candidates, key=lambda item: item[0])
            aero_nodes_by_section[section_index].add(aero_node.aerodynamic_nid)
        for section_index, connection in enumerate(section_connections):
            if not aero_nodes_by_section[section_index]:
                raise ValueError(
                    f"SPLINE section refgrid {connection.section_beam_nid} for component "
                    f"{connection.component_name!r} has no aerodynamic AEGRID nodes."
                )
        return (
            {section_index: sorted(aero_nodes) for section_index, aero_nodes in aero_nodes_by_section.items()},
            {section_index: [] for section_index in aero_element_ids_by_section},
        )

    elements_by_component: dict[str, list] = {}
    for element in aero_mesh.elements:
        component_name = _coupling_component(zone_to_component[element.zone_name], config)
        elements_by_component.setdefault(component_name, []).append(element)

    for element in aero_mesh.elements:
        component_name = _coupling_component(zone_to_component[element.zone_name], config)
        section_nodes = section_nodes_by_component.get(component_name, [])
        if not section_nodes:
            continue
        _, _, centroid = compute_element_geometry(aero_mesh, element.node_refs)
        axis_index = _axis_index_for_component(component_name, config)
        section_node = _nearest_section_node(centroid, section_nodes, axis_index)
        section_index = next(
            index
            for index, connection in enumerate(section_connections)
            if connection.section_beam_nid == section_node.nid and connection.component_name == component_name
        )
        aero_element_ids_by_section[section_index].append(element.aerodynamic_eid)

    for section_index, connection in enumerate(section_connections):
        if aero_element_ids_by_section[section_index]:
            continue
        component_elements = elements_by_component.get(connection.component_name, [])
        if not component_elements:
            raise ValueError(
                f"SPLINE section refgrid {connection.section_beam_nid} for component {connection.component_name!r} has no aerodynamic elements."
            )
        section_node_xyz = next(node.xyz for node in section_nodes_by_component[connection.component_name] if node.nid == connection.section_beam_nid)
        nearest_element = min(
            component_elements,
            key=lambda element: _distance_squared(
                compute_element_geometry(aero_mesh, element.node_refs)[2],
                section_node_xyz,
            ),
        )
        aero_element_ids_by_section[section_index].append(nearest_element.aerodynamic_eid)

    elements_by_aero_eid = {
        element.aerodynamic_eid: element
        for element in aero_mesh.elements
    }
    for section_index, aerodynamic_eids in aero_element_ids_by_section.items():
        for aerodynamic_eid in aerodynamic_eids:
            element = elements_by_aero_eid[aerodynamic_eid]
            for node_ref in element.node_refs:
                aero_nodes_by_section[section_index].add(aero_mesh.node_by_ref(node_ref).aerodynamic_nid)
        for aerodynamic_eid in aerodynamic_eids:
            element = elements_by_aero_eid[aerodynamic_eid]
            element_node_ids = {
                aero_mesh.node_by_ref(node_ref).aerodynamic_nid
                for node_ref in element.node_refs
            }
            if not element_node_ids.issubset(aero_nodes_by_section[section_index]):
                raise ValueError(
                    f"SPLINE section {section_index} contains an aerodynamic element whose AEGRID nodes are missing from its AELIST."
                )
    return (
        {section_index: sorted(aero_nodes) for section_index, aero_nodes in aero_nodes_by_section.items()},
        {section_index: sorted(set(aerodynamic_eids)) for section_index, aerodynamic_eids in aero_element_ids_by_section.items()},
    )


def write_spline_coupling(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
    structural_mesh: PreparedSurfaceMesh | None = None,
) -> Path:
    if not config.spline_enabled:
        return write_bulk_include(
            new_bulk_model(),
            output_path,
            prefix_lines=["$ Spline generation disabled by configuration.\n"],
            size=resolve_bulk_field_size(config),
        )

    aero_mesh = mesh
    structural_mesh = structural_mesh or mesh
    model = new_bulk_model()
    prefix_lines = [
        "$ Section-wise SPLINE6 coupling definitions\n",
        "$ AERO_TO_STRUCTURE_SECTION_SPLINE6\n",
        "$ CAERO is blank because the aerodynamic mesh is defined by AEGRID/AETRIA3/AEQUAD4.\n",
        "$ Component AELIST/VSLIST entries are retained for compatibility; SPLINE6 uses section-level ids.\n",
    ]

    for component_index, component in enumerate(aero_mesh.components):
        vsurface_aelist_id = component_vsurface_aelist_id(config, component_index)
        prefix_lines.append(f"$ Component {component.component_name} from zone {component.zone_name}\n")
        add_reject_card_fields(
            model,
            [
                "AELIST",
                component.aelist_id,
                *compress_ids_to_thru_fields(
                    list(range(component.aerodynamic_node_start, component.aerodynamic_node_end + 1))
                ),
            ],
        )
        add_reject_card_fields(
            model,
            [
                "AELIST",
                vsurface_aelist_id,
                *compress_ids_to_thru_fields(
                    list(range(component.aerodynamic_element_start, component.aerodynamic_element_end + 1))
                ),
            ],
        )

    if beam_model is None or not beam_model.rbe3_connections:
        prefix_lines.append("$ No equivalent beam RBE3 connections were generated.\n")
        return write_bulk_include(
            model,
            output_path,
            prefix_lines=prefix_lines,
            size=resolve_bulk_field_size(config),
            card_comments=select_card_comments("AELIST"),
        )

    section_connections = [
        connection
        for connection in beam_model.rbe3_connections
        if connection.use_for_spline
    ]
    structural_sets = _build_structural_section_sets(structural_mesh, beam_model, config, section_connections)
    aero_nodes_by_section, aero_elements_by_section = _build_aero_section_sets(
        aero_mesh,
        beam_model,
        config,
        section_connections,
    )
    spline_vstype = config.spline_vstype.upper()
    structural_elements_by_section: dict[int, list[int]] | None = None
    if spline_vstype == "STRUC":
        structural_elements_by_section = _build_structural_section_element_sets(
            structural_mesh,
            structural_sets,
        )

    for section_index, connection in enumerate(section_connections):
        aelist_id = config.section_spline_aelist_id_offset + section_index
        vsurface_aelist_id = config.section_spline_vsurface_aelist_id_offset + section_index
        struct_set_id = config.section_spline_struct_set_id_offset + section_index
        spline_id = config.spline_id_offset + section_index
        aerodynamic_node_ids = aero_nodes_by_section[section_index]
        aerodynamic_element_ids = aero_elements_by_section[section_index]
        structural_node_ids = structural_sets[section_index]
        if spline_vstype == "STRUC":
            assert structural_elements_by_section is not None
            virtual_surface_element_ids = structural_elements_by_section[section_index]
            virtual_surface_label = "struct_elements"
        else:
            virtual_surface_element_ids = aerodynamic_element_ids
            virtual_surface_label = "aero_elements"
        prefix_lines.append(
            f"$ Section spline {spline_id}: component={connection.component_name}, refgrid={connection.refgrid}, "
            f"aero_nodes={len(aerodynamic_node_ids)}, aero_elements={len(aerodynamic_element_ids)}, "
            f"struct_nodes={len(structural_node_ids)}, {virtual_surface_label}={len(virtual_surface_element_ids)}\n"
        )
        add_reject_card_fields(
            model,
            [
                "AELIST",
                aelist_id,
                *compress_ids_to_thru_fields(aerodynamic_node_ids),
            ],
        )
        add_reject_card_fields(
            model,
            [
                "AELIST",
                vsurface_aelist_id,
                *compress_ids_to_thru_fields(virtual_surface_element_ids),
            ],
        )
        add_reject_card_fields(
            model,
            [
                "SET1",
                struct_set_id,
                *compress_ids_to_thru_fields(structural_node_ids),
            ],
        )

        spline_fields: list[object] = [
            "SPLINE6",
            spline_id,
            None,
            aelist_id,
            None,
            struct_set_id,
            config.spline_dz,
            config.spline_method.upper(),
            config.spline_usage.upper(),
            spline_vstype,
            vsurface_aelist_id,
            None,
            None,
            config.spline_methvs.upper(),
            config.spline_dzr,
            config.spline_methcon or None,
            config.spline_ngrid,
        ]
        if (
            config.spline_eltol is not None
            or config.spline_ncycle is not None
            or config.spline_augwei is not None
        ):
            spline_fields.extend(
                [
                    config.spline_eltol,
                    config.spline_ncycle,
                    config.spline_augwei,
                ]
            )
        add_reject_card_fields(model, spline_fields)

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("AELIST", "SET1", "SPLINE6"),
    )


def write_surface_beam_rbe3(
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None,
) -> Path:
    return _write_surface_beam_coupling(
        config,
        output_path,
        beam_model,
        header_lines=[
            "$ Surface shell to equivalent beam RBE3 coupling definitions\n",
            "$ STRUCTURE_INTERNAL_SURFACE_TO_BEAM_RBE3\n",
            "$ RBE3 REFGRID is the center beam GRID.\n",
            "$ Independent G fields are shell GRID nodes on the same section ring.\n",
        ],
        refgrid_components="123",
        independent_components="123",
    )


def write_surface_beam_trim_coupling(
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None,
) -> Path:
    return _write_surface_beam_coupling(
        config,
        output_path,
        beam_model,
        header_lines=[
            "$ Surface shell to equivalent beam trim coupling definitions\n",
            "$ SOL144_TRIM_INTERNAL_COUPLING\n",
            "$ RBE3 REFGRID is the center beam GRID.\n",
            "$ Independent G fields are shell GRID nodes on the same section ring.\n",
        ],
        refgrid_components=config.sol144_trim_refgrid_components,
        independent_components=config.sol144_trim_independent_components,
    )


def _write_surface_beam_coupling(
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None,
    *,
    header_lines: list[str],
    refgrid_components: str,
    independent_components: str,
) -> Path:
    model = new_bulk_model()
    prefix_lines = list(header_lines)
    if beam_model is None or not beam_model.rbe3_connections:
        prefix_lines.append("$ No equivalent beam RBE3 connections were generated.\n")
    else:
        excluded_refgrids = (
            getattr(config, "_caero_trim_excluded_rbe3_refgrids", set())
            if config.aerodynamic_source == "caero_dlm"
            else set()
        )
        for connection in beam_model.rbe3_connections:
            if connection.refgrid in excluded_refgrids:
                prefix_lines.append(
                    f"$ RBE3 {connection.eid} omitted: GRID {connection.refgrid} is a CAERO trim support reference.\n"
                )
                continue
            add_reject_card_fields(
                model,
                [
                    "RBE3",
                    connection.eid,
                    None,
                    connection.refgrid,
                    refgrid_components,
                    1.0,
                    independent_components,
                    *connection.independent_nids,
                ],
            )

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("RBE3"),
    )


def write_surface_beam_modal_coupling(
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None,
) -> Path:
    model = new_bulk_model()
    prefix_lines = [
        "$ Surface shell to internal structure modal coupling definitions\n",
        "$ SOL103_MODAL_INTERNAL_COUPLING\n",
        "$ RBE3 REFGRID is the center beam GRID.\n",
        "$ Independent G fields are shell GRID nodes on the modal section ring.\n",
    ]
    if beam_model is None or (
        not beam_model.modal_rbe3_connections and not beam_model.modal_rbe2_connections
    ):
        prefix_lines.append("$ No modal shell-to-skeleton coupling connections were generated.\n")
    else:
        if beam_model.modal_rbe2_connections:
            prefix_lines.append(
                "$ Wing-box RBE2 cards use internal corner GRID points as independent nodes.\n"
            )
        coupling_card = config.sol103_internal_coupling_card.upper()
        if coupling_card != "RBE3":
            raise ValueError(f"Unsupported sol103_internal_coupling_card: {config.sol103_internal_coupling_card}")
        prefix_lines.append(
            "$ shared shell nodes reserved by fuselage sections = "
            f"{beam_model.modal_reserved_shared_shell_node_count}\n"
        )
        for connection in beam_model.modal_rbe2_connections:
            add_reject_card_fields(
                model,
                [
                    "RBE2",
                    connection.eid,
                    connection.independent_nid,
                    connection.components,
                    *connection.dependent_nids,
                ],
            )
        for connection in beam_model.modal_rbe3_connections:
            coupling_components = (
                config.wing_shell_coupling_components
                if connection.component_name.startswith("internal_wing")
                else config.sol103_internal_coupling_components
            )
            add_reject_card_fields(
                model,
                [
                    "RBE3",
                    connection.eid,
                    None,
                    connection.refgrid,
                    connection.reference_components or coupling_components,
                    1.0,
                    connection.independent_components or coupling_components,
                    *connection.independent_nids,
                ],
            )

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("RBE2", "RBE3"),
    )
