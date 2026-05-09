from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import select_card_comments
from project_io.bdf_writer import compress_ids_to_thru_fields
from mesh.mesh_data import EquivalentBeamModel, PreparedSurfaceMesh
from Nastran.pynastran_adapter import (
    add_reject_card_fields,
    new_bulk_model,
    resolve_bulk_field_size,
    write_bulk_include,
)


def _vsurface_aelist_id(config: ProjectConfig, component_index: int) -> int:
    return config.spline_vsurface_aelist_id_offset + component_index


def write_spline_coupling(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    beam_model: EquivalentBeamModel | None = None,
) -> Path:
    if not config.spline_enabled:
        return write_bulk_include(
            new_bulk_model(),
            output_path,
            prefix_lines=["$ Spline generation disabled by configuration.\n"],
            size=resolve_bulk_field_size(config),
        )

    model = new_bulk_model()
    prefix_lines = [
        "$ Component-wise SPLINE6 coupling definitions\n",
        "$ AERO_TO_SURFACE_SPLINE6\n",
        "$ CAERO is blank because the aerodynamic mesh is defined by AEGRID/AETRIA3/AEQUAD4.\n",
    ]
    for component_index, component in enumerate(mesh.components):
        vsurface_aelist_id = _vsurface_aelist_id(config, component_index)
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
        add_reject_card_fields(
            model,
            [
                "SET1",
                component.structural_set_id,
                *compress_ids_to_thru_fields(
                    list(range(component.structural_node_start, component.structural_node_end + 1))
                ),
            ],
        )

        spline_fields: list[object] = [
            "SPLINE6",
            component.spline_id,
            None,
            component.aelist_id,
            None,
            component.structural_set_id,
            config.spline_dz,
            config.spline_method.upper(),
            config.spline_usage.upper(),
            config.spline_vstype.upper(),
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

    if beam_model is not None and beam_model.rbe3_connections:
        prefix_lines.append("$ SURFACE_TO_BEAM_RBE3\n")
        prefix_lines.append("$ RBE3 REFGRID is the center beam GRID.\n")
        prefix_lines.append("$ Independent G fields are shell GRID nodes on the same section ring.\n")
        for connection in beam_model.rbe3_connections:
            add_reject_card_fields(
                model,
                [
                    "RBE3",
                    connection.eid,
                    None,
                    connection.refgrid,
                    "123",
                    1.0,
                    "123",
                    *connection.independent_nids,
                ],
            )

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("AELIST", "SET1", "SPLINE6", "RBE3"),
    )
