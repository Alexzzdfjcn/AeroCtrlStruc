from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.card_comments import format_card_comment_lines
from Nastran.spline_writer import component_vsurface_aelist_id
from Nastran.pynastran_adapter import (
    add_card_fields,
    fields_need_large,
    format_bdf_card,
    new_bulk_model,
    resolve_bulk_field_size,
)
from project_io.bdf_writer import write_lines
from mesh.mesh_data import ExternalAeroPressureModel, PreparedSurfaceMesh


ANGLEA_AEPARM_LABEL = "AOA_EXT"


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
    fields: list[object] = ["UXVEC", config.uxvec_id, None, None, None, None, None, None, None]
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


def _aeforce_fields(
    config: ProjectConfig,
    uxvec_id: int,
    matrix_name: str,
) -> list[object]:
    return [
        "AEFORCE",
        config.aepress_mach,
        config.aepress_symxz.upper(),
        config.aepress_symxy.upper(),
        uxvec_id,
        "AERO",
        None,
        matrix_name,
        None,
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


def _render_uxvec_group(uxvec_group: list[list[object]], size: int) -> list[str]:
    if not uxvec_group:
        return []
    lines: list[str] = []
    lines.extend(format_card_comment_lines("UXVEC", size=size))
    for uxvec_fields in uxvec_group:
        lines.extend(format_bdf_card(uxvec_fields, size=size))
    return lines


def _next_aeparm_id(config: ProjectConfig) -> int:
    used_ids = {
        int(item["id"])
        for item in config.aeparm_variables + config.aestat_variables + config.aesurf_variables
    }
    candidate = 1
    while candidate in used_ids:
        candidate += 1
    return candidate


def _validate_anglea_external_state_mode(
    pressure_model: ExternalAeroPressureModel,
    config: ProjectConfig,
) -> None:
    if not pressure_model.states:
        return
    if pressure_model.columns:
        raise ValueError(
            "Dual-grid ANGLEA trim mode must use solver states, not the legacy INTERCPT/ANGLEA DMIJ column basis."
        )
    aestat_labels = {
        str(item["label"]).upper()
        for item in config.aestat_variables
    }
    if "ANGLEA" not in aestat_labels:
        raise ValueError("Dual-grid ANGLEA trim mode requires an AESTAT label named ANGLEA.")
    if [item["label"] for item in config.trim_variables] != ["ANGLEA"]:
        raise ValueError("Dual-grid ANGLEA trim mode requires trim_variables to contain only ANGLEA.")
    reserved_labels = {ANGLEA_AEPARM_LABEL}
    configured_labels = {
        str(item["label"]).upper()
        for item in config.aeparm_variables + config.aestat_variables + config.aesurf_variables
    }
    conflicts = reserved_labels.intersection(configured_labels)
    if conflicts:
        raise ValueError(
            f"Dual-grid ANGLEA trim mode reserves helper labels {sorted(reserved_labels)}. "
            f"Conflicting configured labels: {sorted(conflicts)}"
        )
    expected_angles = [0.0, config.anglea_derivative_reference_deg]
    actual_angles = sorted(state.angle_deg for state in pressure_model.states)
    if actual_angles != expected_angles:
        raise ValueError(
            f"Dual-grid ANGLEA trim mode requires solver states at {expected_angles}. Got: {actual_angles}"
        )


def _dual_grid_anglea_groups(
    pressure_model: ExternalAeroPressureModel,
    config: ProjectConfig,
) -> tuple[list[list[object]], list[list[object]], list[list[object]], list[list[object]]]:
    _validate_anglea_external_state_mode(pressure_model, config)
    base_aeparm_id = _next_aeparm_id(config)
    aeparm_group = _aeparm_fields(config) + [
        ["AEPARM", base_aeparm_id, ANGLEA_AEPARM_LABEL, "RAD"],
    ]
    aelink_group = [
        ["AELINK", config.trim_id, ANGLEA_AEPARM_LABEL, "ANGLEA", 1.0],
    ]
    uxvec_group = [
        [
            "UXVEC",
            state.uxvec_id,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            ANGLEA_AEPARM_LABEL,
            state.angle_rad,
        ]
        for state in pressure_model.states
    ]
    external_load_group = [
        (
            _aeforce_fields(config, state.uxvec_id, state.matrix_name)
            if config.external_aero_load_type == "equivalent_force"
            else [
                "AEPRESS",
                config.aepress_mach,
                config.aepress_symxz.upper(),
                config.aepress_symxy.upper(),
                state.uxvec_id,
                state.matrix_name,
                config.aepress_dmiji_name or None,
            ]
        )
        for state in pressure_model.states
    ]
    return aeparm_group, aelink_group, uxvec_group, external_load_group


def write_aero_trim(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
    external_pressure_model: ExternalAeroPressureModel | None = None,
) -> Path:
    validation_model = new_bulk_model()
    aeparm_group = _aeparm_fields(config)
    aestat_group = _aestat_fields(config)
    aesurf_group = _aesurf_fields(mesh, config)
    aelink_group: list[list[object]] = []
    if external_pressure_model is not None and external_pressure_model.states:
        aeparm_group, aelink_group, uxvec_group, external_load_group = _dual_grid_anglea_groups(
            external_pressure_model,
            config,
        )
    else:
        uxvec_group = [_uxvec_fields(config)]
        external_load_group = [
            (
                _aeforce_fields(config, config.uxvec_id, config.aepress_dmij_name)
                if config.external_aero_load_type == "equivalent_force"
                else _aepress_fields(config)
            )
        ]
    external_load_card_name = (
        "AEFORCE"
        if config.external_aero_load_type == "equivalent_force"
        else "AEPRESS"
    )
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
    for aelink_fields in aelink_group:
        validation_model.add_aelink(
            aelink_fields[1],
            aelink_fields[2],
            [aelink_fields[3]],
            [aelink_fields[4]],
        )
    for uxvec_fields in uxvec_group:
        add_card_fields(validation_model, "UXVEC", uxvec_fields)
    for external_load_fields in external_load_group:
        add_card_fields(validation_model, external_load_card_name, external_load_fields)
    add_card_fields(validation_model, "TRIM", trim_group[0])

    size = resolve_bulk_field_size(
        config,
        require_large=fields_need_large(
            aeparm_group + aestat_group + aesurf_group + aelink_group + uxvec_group + external_load_group + trim_group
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
    lines.extend(_render_card_group("AELINK", aelink_group, size))
    lines.extend(_render_uxvec_group(uxvec_group, size))
    lines.append("$STATIC AERO\n")
    lines.extend(_render_card_group(external_load_card_name, external_load_group, size))
    lines.extend(_render_card_group("TRIM", trim_group, size))
    return write_lines(output_path, lines)
