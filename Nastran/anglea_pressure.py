from __future__ import annotations

from math import pi, sqrt

from config import ProjectConfig
from mesh.mesh_data import (
    ExternalAeroPressureModel,
    ExternalAeroPressureState,
    ForceMomentResult,
    NodalPressureRecord,
    PressureLinearizationDiagnostic,
    PressureMappingResult,
    PreparedSurfaceMesh,
)
from Nastran.pressure_mapping import map_element_pressure_to_nodal


def _vector_add(
    vector_a: tuple[float, float, float],
    vector_b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        vector_a[0] + vector_b[0],
        vector_a[1] + vector_b[1],
        vector_a[2] + vector_b[2],
    )


def _vector_sub(
    vector_a: tuple[float, float, float],
    vector_b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        vector_a[0] - vector_b[0],
        vector_a[1] - vector_b[1],
        vector_a[2] - vector_b[2],
    )


def _vector_scale(
    vector: tuple[float, float, float],
    scale: float,
) -> tuple[float, float, float]:
    return (vector[0] * scale, vector[1] * scale, vector[2] * scale)


def _cross(
    vector_a: tuple[float, float, float],
    vector_b: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        vector_a[1] * vector_b[2] - vector_a[2] * vector_b[1],
        vector_a[2] * vector_b[0] - vector_a[0] * vector_b[2],
        vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0],
    )


def _force_moment_from_values(
    mesh: PreparedSurfaceMesh,
    template_records: list[NodalPressureRecord],
    pressure_values: list[float],
    config: ProjectConfig,
) -> ForceMomentResult:
    force = (0.0, 0.0, 0.0)
    moment = (0.0, 0.0, 0.0)
    aero_nodes_by_id = {node.aerodynamic_nid: node for node in mesh.nodes}
    for template_record, pressure_value in zip(template_records, pressure_values):
        nodal_force = _vector_scale(template_record.area_vector, config.pressure_sign * pressure_value)
        force = _vector_add(force, nodal_force)
        node_xyz = aero_nodes_by_id[template_record.aerodynamic_nid].xyz
        lever_arm = _vector_sub(node_xyz, config.reference_point)
        moment = _vector_add(moment, _cross(lever_arm, nodal_force))
    return ForceMomentResult(config.reference_point, force, moment)


def _mapping_from_template(
    mesh: PreparedSurfaceMesh,
    template_mapping: PressureMappingResult,
    pressure_values: list[float],
    config: ProjectConfig,
    *,
    pressure_source: str,
) -> PressureMappingResult:
    nodal_pressures = [
        NodalPressureRecord(
            node_ref=template_record.node_ref,
            structural_nid=template_record.structural_nid,
            aerodynamic_nid=template_record.aerodynamic_nid,
            zone_name=template_record.zone_name,
            pressure=pressure_value,
            tributary_area=template_record.tributary_area,
            area_vector=template_record.area_vector,
            raw_pressure=None,
            resolved_pressure=pressure_value,
            pressure_coefficient=pressure_value / config.q_inf if config.q_inf != 0.0 else None,
        )
        for template_record, pressure_value in zip(template_mapping.nodal_pressures, pressure_values)
    ]
    mapped_result = _force_moment_from_values(mesh, nodal_pressures, pressure_values, config)
    return PressureMappingResult(
        nodal_pressures=nodal_pressures,
        direct_result=mapped_result,
        mapped_result=mapped_result,
        pressure_source=pressure_source,
        diagnostics={"derived": True},
    )


def _rms(values: list[float]) -> float:
    if not values:
        return 0.0
    return sqrt(sum(value * value for value in values) / len(values))


def _state_matrix_name(angle_deg: float) -> str:
    rounded_angle = int(round(angle_deg))
    if rounded_angle < 0:
        raise ValueError(f"Only non-negative ANGLEA state names are currently supported. Got: {angle_deg}")
    return f"CFD{rounded_angle:04d}"


def build_anglea_pressure_model(
    aero_meshes_by_angle: dict[float, PreparedSurfaceMesh],
    config: ProjectConfig,
) -> ExternalAeroPressureModel:
    if 0.0 not in aero_meshes_by_angle:
        raise ValueError("ANGLEA pressure model requires a 0.0-degree aerodynamic mesh.")
    if config.anglea_derivative_reference_deg not in aero_meshes_by_angle:
        raise ValueError(
            "ANGLEA pressure model requires the configured anglea_derivative_reference_deg aerodynamic mesh."
        )

    mapping_by_angle = {
        angle_deg: map_element_pressure_to_nodal(mesh, config)
        for angle_deg, mesh in aero_meshes_by_angle.items()
    }
    baseline_mesh = aero_meshes_by_angle[0.0]
    baseline_mapping = mapping_by_angle[0.0]
    reference_mapping = mapping_by_angle[config.anglea_derivative_reference_deg]
    baseline_by_aero_nid = {
        record.aerodynamic_nid: record
        for record in baseline_mapping.nodal_pressures
    }
    reference_by_aero_nid = {
        record.aerodynamic_nid: record
        for record in reference_mapping.nodal_pressures
    }
    delta_alpha_rad = config.anglea_derivative_reference_deg * pi / 180.0
    derivative_values: list[float] = []
    baseline_values: list[float] = []
    for baseline_record in baseline_mapping.nodal_pressures:
        aerodynamic_nid = baseline_record.aerodynamic_nid
        reference_record = reference_by_aero_nid.get(aerodynamic_nid)
        if reference_record is None:
            raise ValueError(
                f"Missing aerodynamic GRID {aerodynamic_nid} in ANGLEA derivative reference mapping."
            )
        baseline_values.append(baseline_record.pressure)
        derivative_values.append((reference_record.pressure - baseline_record.pressure) / delta_alpha_rad)
    reference_values = [
        reference_by_aero_nid[baseline_record.aerodynamic_nid].pressure
        for baseline_record in baseline_mapping.nodal_pressures
    ]

    derivative_mapping = _mapping_from_template(
        baseline_mesh,
        baseline_mapping,
        derivative_values,
        config,
        pressure_source=f"anglea_derivative_from_{config.anglea_derivative_reference_deg:g}deg",
    )

    diagnostics: list[PressureLinearizationDiagnostic] = []
    for angle_deg in sorted(aero_meshes_by_angle):
        if angle_deg == 0.0:
            continue
        actual_mapping = mapping_by_angle[angle_deg]
        actual_by_aero_nid = {
            record.aerodynamic_nid: record
            for record in actual_mapping.nodal_pressures
        }
        angle_rad = angle_deg * pi / 180.0
        predicted_values: list[float] = []
        actual_values: list[float] = []
        pressure_errors: list[float] = []
        for baseline_record, derivative_value in zip(baseline_mapping.nodal_pressures, derivative_values):
            aerodynamic_nid = baseline_record.aerodynamic_nid
            actual_record = actual_by_aero_nid.get(aerodynamic_nid)
            if actual_record is None:
                raise ValueError(
                    f"Missing aerodynamic GRID {aerodynamic_nid} in ANGLEA case {angle_deg:g}deg."
                )
            predicted_pressure = baseline_record.pressure + angle_rad * derivative_value
            predicted_values.append(predicted_pressure)
            actual_values.append(actual_record.pressure)
            pressure_errors.append(actual_record.pressure - predicted_pressure)

        predicted_result = _force_moment_from_values(
            aero_meshes_by_angle[angle_deg],
            actual_mapping.nodal_pressures,
            predicted_values,
            config,
        )
        diagnostics.append(
            PressureLinearizationDiagnostic(
                angle_deg=angle_deg,
                pressure_rms_error=_rms(pressure_errors),
                pressure_max_error=max((abs(value) for value in pressure_errors), default=0.0),
                actual_force=actual_mapping.mapped_result.force,
                predicted_force=predicted_result.force,
                actual_moment=actual_mapping.mapped_result.moment,
                predicted_moment=predicted_result.moment,
            )
        )

    return ExternalAeroPressureModel(
        reference_mapping=baseline_mapping,
        states=[
            ExternalAeroPressureState(
                uxvec_id=config.uxvec_id,
                matrix_name=_state_matrix_name(0.0),
                angle_deg=0.0,
                angle_rad=0.0,
                values=baseline_values,
                source_description="Baseline pressure field from 0.0deg aerodynamic case.",
            ),
            ExternalAeroPressureState(
                uxvec_id=config.uxvec_id + 1,
                matrix_name=_state_matrix_name(config.anglea_derivative_reference_deg),
                angle_deg=config.anglea_derivative_reference_deg,
                angle_rad=delta_alpha_rad,
                values=reference_values,
                source_description=(
                    f"Pressure field from {config.anglea_derivative_reference_deg:g}deg aerodynamic case."
                ),
            ),
        ],
        diagnostics={
            "reference_angle_deg": 0.0,
            "derivative_reference_angle_deg": config.anglea_derivative_reference_deg,
            "derivative_force": derivative_mapping.mapped_result.force,
            "derivative_moment": derivative_mapping.mapped_result.moment,
            "solver_state_angles_deg": [0.0, config.anglea_derivative_reference_deg],
        },
        linearization_rows=diagnostics,
    )
