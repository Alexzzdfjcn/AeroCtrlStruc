from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import select_card_comments
from Nastran.pynastran_adapter import (
    fields_need_large,
    format_bdf_card,
    require_pynastran,
    new_bulk_model,
    resolve_bulk_field_size,
)
from project_io.bdf_writer import write_lines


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
    lines: list[str] = []
    for comment_line in select_card_comments(card_name).get(card_name, []):
        lines.append(comment_line)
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
    for comment_line in select_card_comments("UXVEC").get("UXVEC", []):
        lines.append(comment_line)
    lines.append(first_line)
    for index in range(0, len(payload_fields), chunk_size):
        chunk = payload_fields[index:index + chunk_size]
        lines.append(
            continuation_prefix + "".join(field_writer(field) for field in chunk) + "\n"
        )
    return lines


def write_aero_trim(
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    validation_model = new_bulk_model()
    aeparm_group = _aeparm_fields(config)
    aestat_group = _aestat_fields(config)
    uxvec_group = [_uxvec_fields(config)]
    aepress_group = [_aepress_fields(config)]
    trim_group = [_trim_fields(config)]

    for aeparm_fields in aeparm_group:
        validation_model.add_aeparm(aeparm_fields[1], aeparm_fields[2], units=aeparm_fields[3] or "")
    for aestat_fields in aestat_group:
        validation_model.add_aestat(aestat_fields[1], aestat_fields[2])
    validation_model.add_uxvec(config.uxvec_id, config.uxvec_labels, config.uxvec_values)
    validation_model.add_aepress(
        config.aepress_mach,
        config.aepress_symxz.upper(),
        config.aepress_symxy.upper(),
        config.uxvec_id,
        config.aepress_dmij_name,
        config.aepress_dmiji_name or "",
    )
    validation_model.add_trim(
        sid=config.trim_id,
        mach=config.aepress_mach,
        q=config.q_inf,
        labels=config.trim_labels,
        uxs=config.trim_values,
        aeqr=config.trim_aeqr,
    )

    size = resolve_bulk_field_size(
        config,
        require_large=fields_need_large(aeparm_group + aestat_group + uxvec_group + aepress_group + trim_group),
    )

    lines = [
        "$ External aerodynamic trim/control include\n",
        f"$ Case: {config.resolved_case_name}\n",
        "$ AEPARM/AESTAT definitions referenced by UXVEC/TRIM labels\n",
        "$AERO CONTROL SURFACES\n",
    ]
    lines.extend(_render_card_group("AEPARM", aeparm_group, size))
    lines.extend(_render_card_group("AESTAT", aestat_group, size))
    lines.extend(_render_uxvec_group(config, size))
    lines.append("$STATIC AERO\n")
    lines.extend(_render_card_group("AEPRESS", aepress_group, size))
    lines.extend(_render_card_group("TRIM", trim_group, size))
    return write_lines(output_path, lines)
