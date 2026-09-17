from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import select_card_comments
from mesh.mesh_data import PreparedSurfaceMesh
from mesh.normals import compute_element_geometry
from Nastran.pynastran_adapter import (
    add_card_fields,
    new_bulk_model,
    resolve_bulk_field_size,
    write_bulk_include,
)


def estimate_aeros_reference_values(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
) -> tuple[float, float, float]:
    axis_index = {"x": 0, "y": 1, "z": 2}
    longitudinal_index = axis_index[config.aircraft_axis_map["longitudinal"]]
    lateral_index = axis_index[config.aircraft_axis_map["lateral"]]
    vertical_index = axis_index[config.aircraft_axis_map["vertical"]]
    longitudinal_values = [node.xyz[longitudinal_index] for node in mesh.nodes]
    lateral_values = [node.xyz[lateral_index] for node in mesh.nodes]
    cref = max(longitudinal_values) - min(longitudinal_values)
    bref = max(lateral_values) - min(lateral_values)
    sref = 0.0
    for element in mesh.elements:
        _, area_vector, _ = compute_element_geometry(mesh, element.node_refs)
        sref += abs(area_vector[vertical_index])

    resolved_cref = config.aeros_cref if config.aeros_cref is not None else cref
    resolved_bref = config.aeros_bref if config.aeros_bref is not None else bref
    resolved_sref = config.aeros_sref if config.aeros_sref is not None else sref
    return resolved_cref, resolved_bref, resolved_sref


def write_aero_rigid_mesh(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    cref, bref, sref = estimate_aeros_reference_values(mesh, config)
    model = new_bulk_model()
    model.add_aeros(
        cref,
        bref,
        sref,
        acsid=config.aeros_acsid,
        rcsid=config.aeros_rcsid,
    )

    for node in mesh.nodes:
        add_card_fields(
            model,
            "AEGRID",
            [
                "AEGRID",
                node.aerodynamic_nid,
                config.aerodynamic_cp,
                node.xyz[0],
                node.xyz[1],
                node.xyz[2],
            ],
        )

    aero_card_map = {
        "CTRIA3": "AETRIA3",
        "CQUAD4": "AEQUAD4",
    }
    for element in mesh.elements:
        aerodynamic_nodes = [mesh.node_by_ref(node_ref).aerodynamic_nid for node_ref in element.node_refs]
        card_name = aero_card_map[element.element_type]
        add_card_fields(
            model,
            card_name,
            [
                card_name,
                element.aerodynamic_eid,
                element.aerodynamic_cmpid,
                *aerodynamic_nodes,
            ],
        )

    prefix_lines = [
        "$ External rigid aerodynamic mesh generated from Tecplot surface data\n",
        f"$ Unit system: {config.unit_system}\n",
    ]
    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("AEROS", "AEGRID", "AETRIA3", "AEQUAD4"),
    )
