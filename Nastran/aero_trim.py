from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import format_card_comment_lines
from Nastran.spline_writer import component_vsurface_aelist_id
from Nastran.pynastran_adapter import (
    add_card_fields,
    fields_need_large,
    format_bdf_card,
    require_pynastran,
    new_bulk_model,
    resolve_bulk_field_size,
)
from project_io.bdf_writer import write_lines
from mesh.mesh_data import PreparedSurfaceMesh


def _aeparm_fields(config: ProjectConfig) -> list[list[object]]:
    return [
        ["AEPARM", item["id"], item["label"], item["units"] or None]
        for item in config.aeparm_variables
    ]


def _aestat_fields(config: ProjectConfig) -> list[list[object]]:
    return [
        ["AESTAT", item["id"], item["label"]]
        for item in config.aestat_variables
    ]


def _aesurf_fields(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
) -> list[list[object]]:
    component_indices = {
        component.component_name: component_index
        for component_index, component in enumerate(mesh.components)
    }
    fields_group: list[list[object]] = []
    for item in config.aesurf_variables:
        try:
            component_index_1 = component_indices[item["component_name_1"]]
            component_index_2 = component_indices[item["component_name_2"]]
        except KeyError as exc:
            missing_component_name = exc.args[0]
            raise ValueError(
                f"AESURF label '{item['label']}' references unknown mesh component '{missing_component_name}'."
            ) from exc
        fields_group.append(
            [
                "AESURF",
                item["id"],
                item["label"],
                item["cid1"],
                component_vsurface_aelist_id(config, component_index_1),
                item["cid2"],
                component_vsurface_aelist_id(config, component_index_2),
                item["eff"],
                item["ldw"],
                item["crefc"],
                item["crefs"],
                item["pllim"],
                item["pulim"],
                item["hmllim"],
                item["hmulim"],
                item["tqllim"],
                item["tqulim"],
            ]
        )
    return fields_group


def _uxvec_fields(config: ProjectConfig) -> list[object]:
    fields: list[object] = ["UXVEC", config.uxvec_id]
    for label, value in zip(config.uxvec_labels, config.uxvec_values):
        fields.extend([label, value])
    return fields


def _aepress_fields(config: ProjectConfig) -> list[object]:
    return [
        "AEPRESS",
        config.aepress_mach,
        config.aepress_symxz.upper(),
        config.aepress_symxy.upper(),
        config.uxvec_id,
        config.aepress_dmij_name,
        config.aepress_dmiji_name or None,
    ]


def _trim_fields(config: ProjectConfig) -> list[object]:
    fields: list[object] = ["TRIM", config.trim_id, config.aepress_mach, config.q_inf]
    for index, (label, value) in enumerate(zip(config.trim_labels, config.trim_values)):
        fields.extend([label, value])
        if index == 1:
            fields.append(config.trim_aeqr)
    if len(config.trim_labels) == 1:
        fields.extend([None, None, config.trim_aeqr])
    return fields


def _render_card_group(
    card_name: str,
    card_fields_group: list[list[object]],
    size: int,
) -> list[str]:
    if not card_fields_group:
        return []
    lines: list[str] = []
    lines.extend(format_card_comment_lines(card_name, size=size))
    for card_fields in card_fields_group:
        lines.extend(format_bdf_card(card_fields, size=size))
    return lines


def _render_uxvec_group(config: ProjectConfig, size: int) -> list[str]:
    require_pynastran()
    if size == 16:
        from pyNastran.bdf.field_writer_16 import print_field_16

        field_writer = print_field_16
        first_line = f"{'UXVEC*':<8}{field_writer(config.uxvec_id)}\n"
        continuation_prefix = f"{'*':<8}"
        chunk_size = 4
    else:
        from pyNastran.bdf.field_writer_8 import print_field_8

        field_writer = print_field_8
        first_line = f"{'UXVEC':<8}{field_writer(config.uxvec_id)}\n"
        continuation_prefix = " " * 8
        chunk_size = 8

    payload_fields: list[object] = []
    for label, value in zip(config.uxvec_labels, config.uxvec_values):
        payload_fields.extend([label, value])

    lines: list[str] = []
    lines.extend(format_card_comment_lines("UXVEC", size=size))
    lines.append(first_line)
    for index in range(0, len(payload_fields), chunk_size):
        chunk = payload_fields[index:index + chunk_size]
        lines.append(
            continuation_prefix + "".join(field_writer(field) for field in chunk) + "\n"
        )
    return lines


def write_aero_trim(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    validation_model = new_bulk_model()
    aeparm_group = _aeparm_fields(config)
    aestat_group = _aestat_fields(config)
    aesurf_group = _aesurf_fields(mesh, config)
    uxvec_group = [_uxvec_fields(config)]
    aepress_group = [_aepress_fields(config)]
    trim_group = [_trim_fields(config)]

    for aeparm_fields in aeparm_group:
        validation_model.add_aeparm(aeparm_fields[1], aeparm_fields[2], units=aeparm_fields[3] or "")
    for aestat_fields in aestat_group:
        validation_model.add_aestat(aestat_fields[1], aestat_fields[2])
    for aesurf_fields in aesurf_group:
        validation_model.add_aesurf(
            aesurf_fields[1],
            aesurf_fields[2],
            aesurf_fields[3],
            aesurf_fields[4],
            cid2=aesurf_fields[5],
            aelist_id2=aesurf_fields[6],
            eff=aesurf_fields[7],
            ldw=aesurf_fields[8],
            crefc=aesurf_fields[9],
            crefs=aesurf_fields[10],
            pllim=aesurf_fields[11],
            pulim=aesurf_fields[12],
            hmllim=aesurf_fields[13],
            hmulim=aesurf_fields[14],
            tqllim=aesurf_fields[15],
            tqulim=aesurf_fields[16],
        )
    add_card_fields(validation_model, "UXVEC", _uxvec_fields(config))
    add_card_fields(validation_model, "AEPRESS", _aepress_fields(config))
    add_card_fields(validation_model, "TRIM", _trim_fields(config))

    size = resolve_bulk_field_size(
        config,
        require_large=fields_need_large(
            aeparm_group + aestat_group + aesurf_group + uxvec_group + aepress_group + trim_group
        ),
    )

    lines = [
        "$ External aerodynamic trim/control include\n",
        f"$ Case: {config.resolved_case_name}\n",
        "$ Trim/control definitions referenced by UXVEC/TRIM labels\n",
        "$AERO CONTROL SURFACES\n",
    ]
    lines.extend(_render_card_group("AEPARM", aeparm_group, size))
    lines.extend(_render_card_group("AESTAT", aestat_group, size))
    lines.extend(_render_card_group("AESURF", aesurf_group, size))
    lines.extend(_render_uxvec_group(config, size))
    lines.append("$STATIC AERO\n")
    lines.extend(_render_card_group("AEPRESS", aepress_group, size))
    lines.extend(_render_card_group("TRIM", trim_group, size))
    return write_lines(output_path, lines)
