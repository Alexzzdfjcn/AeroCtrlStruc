from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import (
    ExternalAeroPressureColumn,
    ExternalAeroPressureModel,
    ExternalAeroPressureState,
    PressureMappingResult,
    ValidationReport,
)
from Nastran.card_comments import format_card_comment_lines
from Nastran.pynastran_adapter import format_bdf_card, resolve_bulk_field_size
from project_io.bdf_writer import write_lines


def _dmij_value(pressure_value: float, config: ProjectConfig) -> float:
    if config.dmij_value_mode.lower() == "cp_per_q":
        return pressure_value / config.q_inf
    return pressure_value


def _rounded_dmij_value(pressure_value: float, config: ProjectConfig) -> float:
    return round(_dmij_value(pressure_value, config), 5)


def _equivalent_force_per_q(
    pressure_value: float,
    area_vector: tuple[float, float, float],
    config: ProjectConfig,
) -> tuple[float, float, float]:
    scale = config.pressure_sign * pressure_value / config.q_inf
    return tuple(round(component * scale, 8) for component in area_vector)


def _coerce_pressure_model(
    pressure_mapping_or_model: PressureMappingResult | ExternalAeroPressureModel,
) -> ExternalAeroPressureModel:
    if isinstance(pressure_mapping_or_model, ExternalAeroPressureModel):
        return pressure_mapping_or_model
    return ExternalAeroPressureModel(
        reference_mapping=pressure_mapping_or_model,
        columns=[
            ExternalAeroPressureColumn(
                label="INTERCPT",
                gcj=(1, 1),
                values=[record.pressure for record in pressure_mapping_or_model.nodal_pressures],
                source_description="Legacy single-column baseline pressure field.",
            )
        ],
        )


def _validate_state_pressure_model(
    pressure_model: ExternalAeroPressureModel,
    config: ProjectConfig,
) -> None:
    if pressure_model.columns:
        raise ValueError(
            "Dual-grid ANGLEA external pressure models must not mix legacy DMIJ columns with solver states."
        )
    states = pressure_model.states
    if len(states) != 2:
        raise ValueError(f"Dual-grid ANGLEA external pressure models must define exactly 2 states. Got: {len(states)}")
    expected_angles = [0.0, config.anglea_derivative_reference_deg]
    actual_angles = sorted(state.angle_deg for state in states)
    if actual_angles != expected_angles:
        raise ValueError(
            f"Dual-grid ANGLEA external pressure states must be {expected_angles}. Got: {actual_angles}"
        )
    state_count = len(pressure_model.reference_mapping.nodal_pressures)
    matrix_names: set[str] = set()
    uxvec_ids: set[int] = set()
    for state in states:
        if state.uxvec_id in uxvec_ids:
            raise ValueError(f"Duplicate UXVEC id detected in external pressure states: {state.uxvec_id}")
        if state.matrix_name in matrix_names:
            raise ValueError(f"Duplicate DMIJ matrix name detected in external pressure states: {state.matrix_name}")
        if len(state.values) != state_count:
            raise ValueError(
                f"External pressure state '{state.matrix_name}' has {len(state.values)} values; expected {state_count}."
            )
        uxvec_ids.add(state.uxvec_id)
        matrix_names.add(state.matrix_name)


def _state_matrix_lines(
    state: ExternalAeroPressureState,
    reference_mapping: PressureMappingResult,
    config: ProjectConfig,
    size: int,
) -> list[str]:
    lines = [
        f"$ State UXVEC {state.uxvec_id}: angle_deg={state.angle_deg:g}, angle_rad={state.angle_rad}\n",
        f"$ {state.source_description}\n",
    ]
    lines.extend(format_card_comment_lines("DMIJ", size=size))
    lines.extend(
        format_bdf_card(
            ["DMIJ", state.matrix_name, 0, 9, 1, 0, 0, None, 1],
            size=size,
        )
    )
    card_fields: list[object] = ["DMIJ", state.matrix_name, 1, 1, None]
    for record, pressure_value in zip(reference_mapping.nodal_pressures, state.values):
        card_fields.extend(
            [
                record.aerodynamic_nid,
                config.dmij_row_component,
                _rounded_dmij_value(pressure_value, config),
                None,
            ]
        )
    lines.extend(format_bdf_card(card_fields, size=size))
    return lines


def _state_force_matrix_lines(
    state: ExternalAeroPressureState,
    reference_mapping: PressureMappingResult,
    config: ProjectConfig,
    size: int,
) -> list[str]:
    lines = [
        f"$ State UXVEC {state.uxvec_id}: angle_deg={state.angle_deg:g}, angle_rad={state.angle_rad}\n",
        f"$ {state.source_description}\n",
    ]
    lines.extend(format_card_comment_lines("DMIK", size=size))
    lines.extend(
        format_bdf_card(
            ["DMIK", state.matrix_name, 0, 9, 1, 0, 0, None, 1],
            size=size,
        )
    )
    row_fields: list[list[object]] = []
    for record, pressure_value in zip(reference_mapping.nodal_pressures, state.values):
        for component, force_per_q in enumerate(
            _equivalent_force_per_q(pressure_value, record.area_vector, config),
            start=1,
        ):
            if force_per_q == 0.0:
                continue
            row_fields.append(
                [
                    record.aerodynamic_nid,
                    component,
                    force_per_q,
                    None,
                ]
            )
    # MSC Nastran permits a DMIK column to be continued by repeating GJ/CJ.
    # Bounded logical cards avoid an input-reader access violation on large CFD meshes.
    rows_per_card = 5000
    for start in range(0, len(row_fields), rows_per_card):
        card_fields: list[object] = ["DMIK", state.matrix_name, 1, 1, None]
        for row in row_fields[start:start + rows_per_card]:
            card_fields.extend(row)
        lines.extend(format_bdf_card(card_fields, size=size))
    return lines


def _single_force_matrix_lines(
    reference_mapping: PressureMappingResult,
    config: ProjectConfig,
    size: int,
) -> list[str]:
    """Write one INTERCPT DMIK column for a legacy single pressure state."""
    lines = [
        "$ Single-state UXVEC INTERCPT equivalent-force matrix\n",
        "$ The three Cartesian components are retained for every AEGRID node.\n",
    ]
    lines.extend(format_card_comment_lines("DMIK", size=size))
    lines.extend(
        format_bdf_card(
            ["DMIK", config.aepress_dmij_name, 0, 9, 1, 0, 0, None, 1],
            size=size,
        )
    )
    row_fields: list[list[object]] = []
    for record in reference_mapping.nodal_pressures:
        for component, force_per_q in enumerate(
            _equivalent_force_per_q(record.pressure, record.area_vector, config),
            start=1,
        ):
            if force_per_q == 0.0:
                continue
            row_fields.append([record.aerodynamic_nid, component, force_per_q, None])
    rows_per_card = 5000
    for start in range(0, len(row_fields), rows_per_card):
        card_fields: list[object] = ["DMIK", config.aepress_dmij_name, 1, 1, None]
        for row in row_fields[start:start + rows_per_card]:
            card_fields.extend(row)
        lines.extend(format_bdf_card(card_fields, size=size))
    return lines


def write_pressure_dmij(
    pressure_mapping: PressureMappingResult | ExternalAeroPressureModel,
    validation: ValidationReport,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    pressure_model = _coerce_pressure_model(pressure_mapping)
    reference_mapping = pressure_model.reference_mapping
    size = resolve_bulk_field_size(config)
    use_equivalent_force = config.external_aero_load_type == "equivalent_force"
    matrix_card_name = "DMIK" if use_equivalent_force else "DMIJ"

    prefix_lines = [
        f"$ External aerodynamic {'equivalent force DMIK' if use_equivalent_force else 'pressure DMIJ'} include\n",
        f"$ Case: {config.resolved_case_name}\n",
        f"$ Unit system: {config.unit_system}\n",
        f"$ Pressure source: {reference_mapping.pressure_source}\n",
        f"$ use_cp: {config.use_cp}\n",
        f"$ p_inf: {config.p_inf}\n",
        f"$ rho_inf: {config.rho_inf}\n",
        f"$ v_inf: {config.v_inf}\n",
        f"$ q_inf: {config.q_inf}\n",
        f"$ External aerodynamic load type: {config.external_aero_load_type}\n",
        (
            "$ DMIK values: equivalent nodal force divided by q_inf\n"
            if use_equivalent_force
            else f"$ DMIJ value mode: {config.dmij_value_mode}\n"
        ),
    ]
    for comment in config.extra_pressure_comments:
        prefix_lines.append(f"$ {comment}\n")
    prefix_lines.extend(
        [
            f"$ Direct force: {reference_mapping.direct_result.force}\n",
            f"$ Direct moment: {reference_mapping.direct_result.moment}\n",
            f"$ Mapped force: {reference_mapping.mapped_result.force}\n",
            f"$ Mapped moment: {reference_mapping.mapped_result.moment}\n",
            f"$ Force delta: {validation.summary['force_delta']}\n",
            f"$ Moment delta: {validation.summary['moment_delta']}\n",
            (
                "$ DMIK three-direction equivalent nodal force-per-unit-dynamic-pressure matrix\n"
                if use_equivalent_force
                else "$ DMIJ pressure-per-unit-dynamic-pressure matrix\n"
            ),
        ]
    )
    for column in pressure_model.columns:
        prefix_lines.append(f"$ Column {column.gcj[0]} label={column.label}: {column.source_description}\n")
    for state in pressure_model.states:
        prefix_lines.append(
            f"$ State matrix {state.matrix_name} -> UXVEC {state.uxvec_id}: {state.source_description}\n"
        )
    if pressure_model.linearization_rows:
        prefix_lines.append("$ ANGLEA linearization diagnostics written to diagnostics/anglea_linearization_summary.csv\n")

    lines = list(prefix_lines)
    if pressure_model.states:
        _validate_state_pressure_model(pressure_model, config)
        for state in pressure_model.states:
            if use_equivalent_force:
                lines.extend(_state_force_matrix_lines(state, reference_mapping, config, size))
            else:
                lines.extend(_state_matrix_lines(state, reference_mapping, config, size))
    else:
        if use_equivalent_force:
            lines.extend(_single_force_matrix_lines(reference_mapping, config, size))
        else:
            lines.extend(format_card_comment_lines(matrix_card_name, size=size))
            lines.extend(
                format_bdf_card(
                    [matrix_card_name, config.aepress_dmij_name, 0, 9, 1, 0, 0, None, len(pressure_model.columns)],
                    size=size,
                )
            )

            rows_by_column = [
                [
                    row_entry
                    for row_entry in zip(
                        reference_mapping.nodal_pressures,
                        column.values,
                    )
                ]
                for column in pressure_model.columns
            ]
            for column, rows in zip(pressure_model.columns, rows_by_column):
                card_fields: list[object] = [matrix_card_name, config.aepress_dmij_name, column.gcj[0], column.gcj[1], None]
                for record, pressure_value in rows:
                    card_fields.extend(
                        [
                            record.aerodynamic_nid,
                            config.dmij_row_component,
                            _rounded_dmij_value(pressure_value, config),
                            None,
                        ]
                    )
                lines.extend(format_bdf_card(card_fields, size=size))

    return write_lines(output_path, lines)
