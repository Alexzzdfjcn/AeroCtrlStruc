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


def component_vsurface_aelist_id(config: ProjectConfig, component_index: int) -> int:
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
        add_reject_card_fields(
            model,
            [
                "SET1",
                component.structural_set_id,
                *compress_ids_to_thru_fields(component.structural_node_ids),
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
        for connection in beam_model.rbe3_connections:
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
        "$ Surface shell to equivalent beam modal coupling definitions\n",
        "$ SOL103_MODAL_INTERNAL_COUPLING\n",
        "$ RBE3 REFGRID is the center beam GRID.\n",
        "$ Independent G fields are shell GRID nodes on the modal section ring.\n",
    ]
    if beam_model is None or not beam_model.modal_section_shell_ring_map:
        prefix_lines.append("$ No equivalent beam modal coupling connections were generated.\n")
    else:
        coupling_card = config.sol103_internal_coupling_card.upper()
        if coupling_card != "RBE3":
            raise ValueError(f"Unsupported sol103_internal_coupling_card: {config.sol103_internal_coupling_card}")
        prefix_lines.append(
            "$ shared shell nodes reserved by fuselage sections = "
            f"{beam_model.modal_reserved_shared_shell_node_count}\n"
        )
        if not beam_model.modal_rbe3_connections:
            raise ValueError("No modal RBE3 connections were generated for SOL103.")
        for connection in beam_model.modal_rbe3_connections:
            add_reject_card_fields(
                model,
                [
                    "RBE3",
                    connection.eid,
                    None,
                    connection.refgrid,
                    config.sol103_internal_coupling_components,
                    1.0,
                    config.sol103_internal_coupling_components,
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
