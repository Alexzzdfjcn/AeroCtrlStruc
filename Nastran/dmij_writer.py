from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import PressureMappingResult, ValidationReport
from Nastran.card_comments import select_card_comments
from Nastran.pynastran_adapter import new_bulk_model, resolve_bulk_field_size, write_bulk_include


def _dmij_value(pressure_value: float, config: ProjectConfig) -> float:
    if config.dmij_value_mode.lower() == "cp_per_q":
        return pressure_value / config.q_inf
    return pressure_value


def _rounded_dmij_value(pressure_value: float, config: ProjectConfig) -> float:
    return round(_dmij_value(pressure_value, config), 5)


def write_pressure_dmij(
    pressure_mapping: PressureMappingResult,
    validation: ValidationReport,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    prefix_lines = [
        "$ External aerodynamic pressure DMIJ include\n",
        f"$ Case: {config.resolved_case_name}\n",
        f"$ Unit system: {config.unit_system}\n",
        f"$ Pressure source: {pressure_mapping.pressure_source}\n",
        f"$ use_cp: {config.use_cp}\n",
        f"$ p_inf: {config.p_inf}\n",
        f"$ rho_inf: {config.rho_inf}\n",
        f"$ v_inf: {config.v_inf}\n",
        f"$ q_inf: {config.q_inf}\n",
        f"$ DMIJ value mode: {config.dmij_value_mode}\n",
    ]
    for comment in config.extra_pressure_comments:
        prefix_lines.append(f"$ {comment}\n")
    prefix_lines.extend(
        [
            f"$ Direct force: {pressure_mapping.direct_result.force}\n",
            f"$ Direct moment: {pressure_mapping.direct_result.moment}\n",
            f"$ Mapped force: {pressure_mapping.mapped_result.force}\n",
            f"$ Mapped moment: {pressure_mapping.mapped_result.moment}\n",
            f"$ Force delta: {validation.summary['force_delta']}\n",
            f"$ Moment delta: {validation.summary['moment_delta']}\n",
            "$ DMIJ pressure-per-unit-dynamic-pressure matrix\n",
        ]
    )

    model = new_bulk_model()
    gcj = [[1, 1]]
    gci = [
        [record.aerodynamic_nid, config.dmij_row_component]
        for record in pressure_mapping.nodal_pressures
    ]
    real_values = [
        _rounded_dmij_value(record.pressure, config)
        for record in pressure_mapping.nodal_pressures
    ]
    model.add_dmij(
        config.aepress_dmij_name,
        9,
        1,
        0,
        0,
        1,
        gcj,
        gci,
        real_values,
        None,
    )

    return write_bulk_include(
        model,
        output_path,
        prefix_lines=prefix_lines,
        size=resolve_bulk_field_size(config),
        card_comments=select_card_comments("DMIJ"),
    )
