from __future__ import annotations

from Nastran.output_layout import open_result

import csv
from math import sqrt
from pathlib import Path

from config import ProjectConfig
from mesh.mesh_data import ExternalAeroPressureModel, PreparedSurfaceMesh, PressureMappingResult, ValidationReport
from mesh.mesh_quality import evaluate_mesh_quality


def build_validation_report(
    mesh: PreparedSurfaceMesh,
    pressure_mapping: PressureMappingResult,
    config: ProjectConfig,
) -> ValidationReport:
    rows, summary = evaluate_mesh_quality(
        mesh,
        reference_point=config.reference_point,
        min_area=config.min_area,
        expected_normal_direction=config.expected_normal_direction,
    )

    force_delta = tuple(
        pressure_mapping.mapped_result.force[index] - pressure_mapping.direct_result.force[index]
        for index in range(3)
    )
    moment_delta = tuple(
        pressure_mapping.mapped_result.moment[index] - pressure_mapping.direct_result.moment[index]
        for index in range(3)
    )
    force_norm = sqrt(sum(value * value for value in pressure_mapping.direct_result.force))
    moment_norm = sqrt(sum(value * value for value in pressure_mapping.direct_result.moment))
    force_delta_norm = sqrt(sum(value * value for value in force_delta))
    moment_delta_norm = sqrt(sum(value * value for value in moment_delta))
    force_relative_error = force_delta_norm / max(force_norm, config.min_area)
    moment_relative_error = moment_delta_norm / max(moment_norm, config.min_area)
    summary.update(
        {
            "force_delta": force_delta,
            "moment_delta": moment_delta,
            "force_relative_l2_error": force_relative_error,
            "moment_relative_l2_error": moment_relative_error,
            "mapping_balance_tolerance": config.mapping_balance_tolerance,
            "mapping_balance_status": (
                "PASS"
                if max(force_relative_error, moment_relative_error) <= config.mapping_balance_tolerance
                else "CHECK"
            ),
            "unit_system": config.unit_system,
        }
    )
    return ValidationReport(
        mesh_rows=rows,
        summary=summary,
        direct_result=pressure_mapping.direct_result,
        mapped_result=pressure_mapping.mapped_result,
    )


def write_validation_csvs(
    report: ValidationReport,
    pressure_mapping: PressureMappingResult | ExternalAeroPressureModel,
    diagnostics_dir: str | Path,
) -> dict[str, Path]:
    pressure_model = pressure_mapping if isinstance(pressure_mapping, ExternalAeroPressureModel) else None
    baseline_mapping = pressure_model.reference_mapping if pressure_model is not None else pressure_mapping
    target_dir = Path(diagnostics_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    element_csv = target_dir / "element_quality.csv"
    with open_result(element_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["element_ref", "zone_name", "element_type", "area", "aspect_ratio", "normal_dot"])
        for row in report.mesh_rows:
            writer.writerow([row.element_ref, row.zone_name, row.element_type, row.area, row.aspect_ratio, row.normal_dot])
    files["element_quality_csv"] = element_csv

    nodal_csv = target_dir / "nodal_pressure.csv"
    with open_result(nodal_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "node_ref",
                "structural_nid",
                "aerodynamic_nid",
                "zone_name",
                "pressure",
                "raw_pressure",
                "resolved_pressure",
                "pressure_coefficient",
                "tributary_area",
                "ax",
                "ay",
                "az",
            ]
        )
        for record in baseline_mapping.nodal_pressures:
            writer.writerow(
                [
                    record.node_ref,
                    record.structural_nid,
                    record.aerodynamic_nid,
                    record.zone_name,
                    record.pressure,
                    record.raw_pressure if record.raw_pressure is not None else record.pressure,
                    record.resolved_pressure if record.resolved_pressure is not None else record.pressure,
                    record.pressure_coefficient,
                    record.tributary_area,
                    record.area_vector[0],
                    record.area_vector[1],
                    record.area_vector[2],
                ]
            )
    files["nodal_pressure_csv"] = nodal_csv

    summary_csv = target_dir / "load_summary.csv"
    with open_result(summary_csv, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "x", "y", "z"])
        writer.writerow(["direct_force", *report.direct_result.force])
        writer.writerow(["mapped_force", *report.mapped_result.force])
        writer.writerow(["force_delta", *report.summary["force_delta"]])
        writer.writerow(["direct_moment", *report.direct_result.moment])
        writer.writerow(["mapped_moment", *report.mapped_result.moment])
        writer.writerow(["moment_delta", *report.summary["moment_delta"]])
        writer.writerow(["force_relative_l2_error", report.summary["force_relative_l2_error"], "", ""])
        writer.writerow(["moment_relative_l2_error", report.summary["moment_relative_l2_error"], "", ""])
        writer.writerow(["mapping_balance_tolerance", report.summary["mapping_balance_tolerance"], "", ""])
        writer.writerow(["mapping_balance_status", report.summary["mapping_balance_status"], "", ""])
    files["load_summary_csv"] = summary_csv

    if pressure_model is not None and pressure_model.linearization_rows:
        anglea_csv = target_dir / "anglea_linearization_summary.csv"
        with open_result(anglea_csv, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "angle_deg",
                    "pressure_rms_error",
                    "pressure_max_error",
                    "actual_fx",
                    "actual_fy",
                    "actual_fz",
                    "predicted_fx",
                    "predicted_fy",
                    "predicted_fz",
                    "actual_mx",
                    "actual_my",
                    "actual_mz",
                    "predicted_mx",
                    "predicted_my",
                    "predicted_mz",
                ]
            )
            for row in pressure_model.linearization_rows:
                writer.writerow(
                    [
                        row.angle_deg,
                        row.pressure_rms_error,
                        row.pressure_max_error,
                        *row.actual_force,
                        *row.predicted_force,
                        *row.actual_moment,
                        *row.predicted_moment,
                    ]
                )
        files["anglea_linearization_summary_csv"] = anglea_csv

    return files


def write_mesh_quality_csv(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    rows, _ = evaluate_mesh_quality(
        mesh,
        reference_point=config.reference_point,
        min_area=config.min_area,
        expected_normal_direction=config.expected_normal_direction,
    )
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(target_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "element_ref",
                "structural_eid",
                "aerodynamic_eid",
                "zone_name",
                "element_type",
                "area",
                "aspect_ratio",
                "normal_dot",
            ]
        )
        for element, row in zip(mesh.elements, rows):
            writer.writerow(
                [
                    row.element_ref,
                    element.structural_eid,
                    element.aerodynamic_eid,
                    row.zone_name,
                    row.element_type,
                    row.area,
                    row.aspect_ratio,
                    row.normal_dot,
                ]
            )
    return target_path
