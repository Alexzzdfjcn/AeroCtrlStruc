from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from interpreter import ensure_project_interpreter

from config import ProjectConfig
from mesh.mesh_data import BuildResult
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.aero_rigid_mesh import write_aero_rigid_mesh
from Nastran.aero_trim import write_aero_trim
from Nastran.caero_model import (
    build_caero_model,
    write_caero_aerodynamic_model,
    write_caero_diagnostics,
    write_caero_trim,
    write_trim_solution_summary,
)
from Nastran.anglea_pressure import build_anglea_pressure_model
from Nastran.case_control import (
    write_main_gui,
    write_main_sol101,
    write_main_sol103,
    write_main_sol144,
    write_main_sol144_caero,
)
from Nastran.dmij_writer import write_pressure_dmij
from Nastran.displacement_diagnostics import write_displacement_summary
from Nastran.equivalent_beam import (
    build_equivalent_beam_model,
    format_mass_summary_lines,
    write_mass_summary_csv,
)
from Nastran.internal_structure import (
    augment_with_internal_structure,
    write_control_surface_box_summary_csv,
    write_internal_structure_summary_csv,
    write_surface_box_geometry_csv,
    write_tail_box_summary_csv,
    write_tail_root_carrythrough_summary_csv,
    write_tail_root_load_path_csv,
    write_wing_skeleton_summary_csv,
)
from Nastran.modal_diagnostics import (
    write_distributed_nsm_summary_csv,
    write_fuselage_frame_mass_distribution_csv,
    write_fuselage_skin_bulging_summary_csv,
    write_fuselage_structure_summary_csv,
    write_internal_panel_quality_csv,
    write_internal_structure_containment_csv,
    write_modal_effective_mass_csv,
    write_modal_acceptance_csv,
    write_modal_comparison_csv,
    write_modal_mass_properties_csv,
    write_modal_mode_classification_csv,
    write_modal_result_csvs,
    write_pynastran_performance_summary_csv,
    write_skeleton_connectivity_csv,
    write_surface_support_coverage_csv,
    write_tail_internal_mode_summary_csv,
    write_wing_box_strain_energy_summary_csv,
    write_wing_skin_bulging_summary_csv,
)
from Nastran.pressure_mapping import map_element_pressure_to_nodal
from Nastran.pynastran_adapter import require_pynastran
from Nastran.reference_check import write_bdf_reference_check_csv
from Nastran.spline_writer import (
    write_spline_coupling,
    write_surface_beam_modal_coupling,
    write_surface_beam_rbe3,
    write_surface_beam_trim_coupling,
)
from Nastran.structural_model import (
    write_structure_constraints_modal,
    write_structure_constraints_spc,
    write_structure_constraints_trim,
    write_structural_model,
    write_structural_model_gui,
    write_structural_model_modal,
    write_structural_model_trim,
)
from Nastran.validation import build_validation_report, write_mesh_quality_csv, write_validation_csvs
from project_io.tecplot_reader import (
    read_tecplot_surface,
    save_parsed_dataset,
    validate_surface_dataset_compatibility,
    validate_zone_name_alignment,
)


def _load_input_datasets(
    config: ProjectConfig,
) -> tuple[
    object,
    object,
    dict[float, object],
]:
    if config.uses_dual_grid_inputs:
        structural_dataset = read_tecplot_surface(config.structure_input_dat_path)
        aerodynamic_case_paths = dict(config.aero_aoa_case_paths)
        aerodynamic_datasets_by_angle = {
            angle_deg: read_tecplot_surface(path)
            for angle_deg, path in aerodynamic_case_paths.items()
        }
        aerodynamic_reference_dataset = aerodynamic_datasets_by_angle[0.0]
        validate_zone_name_alignment(
            structural_dataset,
            aerodynamic_reference_dataset,
            structural_label=str(config.structure_input_dat_path),
            aerodynamic_label=str(config.aero_reference_input_dat_path),
        )
        for angle_deg, candidate_dataset in aerodynamic_datasets_by_angle.items():
            validate_surface_dataset_compatibility(
                aerodynamic_reference_dataset,
                candidate_dataset,
                reference_label=str(config.aero_reference_input_dat_path),
                candidate_label=str(aerodynamic_case_paths[angle_deg]),
            )
        return structural_dataset, aerodynamic_reference_dataset, aerodynamic_datasets_by_angle

    dataset = read_tecplot_surface(config.input_dat_path)
    return dataset, dataset, {0.0: dataset}


def run_case_from_config(config: ProjectConfig, *, run_sol144: bool = False) -> BuildResult:
    """Run the Tecplot-to-Nastran preprocessing workflow for one case."""

    config.output_dir_path.mkdir(parents=True, exist_ok=True)
    require_pynastran()

    structural_dataset, aerodynamic_dataset, aerodynamic_datasets_by_angle = _load_input_datasets(config)

    structural_mesh = prepare_surface_mesh(structural_dataset, config, mesh_role="structural")
    aerodynamic_meshes_by_angle = {
        angle_deg: prepare_surface_mesh(dataset, config, mesh_role="aero")
        for angle_deg, dataset in aerodynamic_datasets_by_angle.items()
    }
    aerodynamic_mesh = aerodynamic_meshes_by_angle[0.0]
    internal_skeleton_only = (
        config.sol103_enabled
        and not config.sol101_enabled
        and not config.sol144_enabled
        and config.modal_structural_strategy == "shell_internal_skeleton"
    )
    equivalent_beam_model = None if internal_skeleton_only else build_equivalent_beam_model(structural_mesh, config)
    equivalent_beam_model = augment_with_internal_structure(structural_mesh, equivalent_beam_model, config)
    if equivalent_beam_model is not None and equivalent_beam_model.reference_point_xyz is not None:
        config.reference_point = equivalent_beam_model.reference_point_xyz

    if config.uses_dual_grid_inputs:
        external_aero_pressure_model = build_anglea_pressure_model(aerodynamic_meshes_by_angle, config)
        pressure_mapping = external_aero_pressure_model.reference_mapping
    else:
        external_aero_pressure_model = None
        pressure_mapping = map_element_pressure_to_nodal(aerodynamic_mesh, config)
    validation = build_validation_report(aerodynamic_mesh, pressure_mapping, config)

    needs_sol101 = config.sol101_enabled
    needs_sol103 = config.sol103_enabled
    needs_sol144 = config.sol144_enabled
    generated_files: dict[str, Path] = {}
    use_caero = needs_sol144 and config.aerodynamic_source == "caero_dlm"
    caero_model = None

    if config.uses_dual_grid_inputs:
        generated_files["parsed_structure_dataset"] = save_parsed_dataset(
            structural_dataset,
            config.output_dir_path / "parsed_structure_dataset.pkl",
        )
        generated_files["parsed_aero_reference_dataset"] = save_parsed_dataset(
            aerodynamic_dataset,
            config.output_dir_path / "parsed_aero_reference_dataset.pkl",
        )
    else:
        generated_files["parsed_dataset"] = save_parsed_dataset(
            aerodynamic_dataset,
            config.output_dir_path / "parsed_dataset.pkl",
        )

    if needs_sol101 or (needs_sol144 and not use_caero):
        generated_files["structure_model"] = write_structural_model(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model.bdf",
            equivalent_beam_model,
        )
    if use_caero:
        generated_files["structure_model_trim"] = write_structural_model_trim(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model_trim.bdf",
            equivalent_beam_model,
        )
    if needs_sol144:
        generated_files["structure_model_gui"] = write_structural_model_gui(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model_gui.bdf",
            equivalent_beam_model,
        )
    if needs_sol103:
        generated_files["structure_model_modal"] = write_structural_model_modal(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model_modal.bdf",
            equivalent_beam_model,
        )
    if needs_sol101:
        generated_files["structure_constraints_spc"] = write_structure_constraints_spc(
            config,
            config.output_dir_path / "structure_constraints_spc.bdf",
            structural_mesh,
            equivalent_beam_model,
        )
    if needs_sol144:
        generated_files["structure_constraints_trim"] = write_structure_constraints_trim(
            config,
            config.output_dir_path / "structure_constraints_trim.bdf",
            structural_mesh,
            equivalent_beam_model,
        )
    if needs_sol103 and config.sol103_boundary_mode != "free_free":
        generated_files["structure_constraints_modal"] = write_structure_constraints_modal(
            config,
            config.output_dir_path / "structure_constraints_modal.bdf",
            structural_mesh,
            equivalent_beam_model,
        )
    if needs_sol144:
        if use_caero:
            caero_model = build_caero_model(structural_mesh, config, equivalent_beam_model)
            generated_files["caero_aerodynamic_model"] = write_caero_aerodynamic_model(
                caero_model,
                structural_mesh,
                config,
                config.output_dir_path / "caero_aerodynamic_model.bdf",
            )
            generated_files["caero_trim"] = write_caero_trim(
                caero_model,
                config,
                config.output_dir_path / "caero_trim.bdf",
            )
        else:
            generated_files["aero_rigid_mesh"] = write_aero_rigid_mesh(
                aerodynamic_mesh,
                config,
                config.output_dir_path / "aero_rigid_mesh.bdf",
            )
            generated_files["aero_trim"] = write_aero_trim(
                aerodynamic_mesh,
                config,
                config.output_dir_path / "aero_trim.bdf",
                external_pressure_model=external_aero_pressure_model,
            )
            generated_files["spline_coupling"] = write_spline_coupling(
                aerodynamic_mesh,
                config,
                config.output_dir_path / "spline_coupling.bdf",
                equivalent_beam_model,
                structural_mesh=structural_mesh,
            )
        generated_files["surface_beam_trim_coupling"] = write_surface_beam_trim_coupling(
            config,
            config.output_dir_path / "surface_beam_trim_coupling.bdf",
            equivalent_beam_model,
        )
    if needs_sol101:
        generated_files["surface_beam_rbe3"] = write_surface_beam_rbe3(
            config,
            config.output_dir_path / "surface_beam_rbe3.bdf",
            equivalent_beam_model,
        )
    if needs_sol103:
        generated_files["surface_beam_modal_coupling"] = write_surface_beam_modal_coupling(
            config,
            config.output_dir_path / "surface_beam_modal_coupling.bdf",
            equivalent_beam_model,
        )
    if needs_sol101 or (needs_sol144 and not use_caero):
        generated_files["aero_pressure_dmij"] = write_pressure_dmij(
            external_aero_pressure_model or pressure_mapping,
            validation,
            config,
            config.output_dir_path / "aero_pressure_dmij.bdf",
        )

    if needs_sol101:
        generated_files["main_sol101"] = write_main_sol101(
            config,
            config.output_dir_path / "main_sol101.bdf",
            "structure_model.bdf",
            "surface_beam_rbe3.bdf",
            "structure_constraints_spc.bdf",
            "aero_pressure_dmij.bdf",
        )
    if needs_sol103:
        generated_files["main_sol103"] = write_main_sol103(
            config,
            config.output_dir_path / "main_sol103.bdf",
            "structure_model_modal.bdf",
            "surface_beam_modal_coupling.bdf",
            "structure_constraints_modal.bdf",
        )
    if needs_sol144:
        if use_caero:
            generated_files["main_sol144"] = write_main_sol144_caero(
                config,
                config.output_dir_path / "main_sol144.bdf",
                "structure_model_trim.bdf",
                "surface_beam_trim_coupling.bdf",
                "structure_constraints_trim.bdf",
                "caero_aerodynamic_model.bdf",
                "caero_trim.bdf",
            )
        else:
            generated_files["main_sol144"] = write_main_sol144(
                config,
                config.output_dir_path / "main_sol144.bdf",
                "structure_model.bdf",
                "surface_beam_trim_coupling.bdf",
                "structure_constraints_trim.bdf",
                "aero_rigid_mesh.bdf",
                "aero_trim.bdf",
                "aero_pressure_dmij.bdf",
                "spline_coupling.bdf",
            )
        generated_files["main_sol144_gui"] = write_main_gui(
            config,
            config.output_dir_path / "main_sol144_gui.bdf",
            "structure_model_gui.bdf",
        )

    if config.export_csv:
        generated_files.update(
            write_validation_csvs(
                validation,
                external_aero_pressure_model or pressure_mapping,
                config.diagnostics_dir_path,
            )
        )
        generated_files["structural_element_quality_csv"] = write_mesh_quality_csv(
            structural_mesh,
            config,
            config.diagnostics_dir_path / "structural_element_quality.csv",
        )
        if use_caero and caero_model is not None:
            generated_files.update(write_caero_diagnostics(caero_model, config.diagnostics_dir_path))
        if needs_sol144 and not use_caero:
            generated_files["bdf_reference_check_csv"] = write_bdf_reference_check_csv(
                structural_mesh=structural_mesh,
                aerodynamic_mesh=aerodynamic_mesh,
                pressure_mapping=external_aero_pressure_model or pressure_mapping,
                beam_model=equivalent_beam_model,
                config=config,
                diagnostics_dir=config.diagnostics_dir_path,
            )
        if equivalent_beam_model is not None:
            if equivalent_beam_model.mass_estimates:
                generated_files["mass_summary_csv"] = write_mass_summary_csv(
                    equivalent_beam_model,
                    config.diagnostics_dir_path / "mass_summary.csv",
                )
            if equivalent_beam_model.internal_structure_summary:
                generated_files["internal_structure_summary_csv"] = write_internal_structure_summary_csv(
                    equivalent_beam_model,
                    config.diagnostics_dir_path / "internal_structure_summary.csv",
                )
                generated_files["wing_skeleton_summary_csv"] = write_wing_skeleton_summary_csv(
                    equivalent_beam_model,
                    config.diagnostics_dir_path / "wing_skeleton_summary.csv",
                )
                generated_files["skeleton_connectivity_csv"] = write_skeleton_connectivity_csv(
                    equivalent_beam_model,
                    config,
                    config.diagnostics_dir_path / "skeleton_connectivity.csv",
                    structural_mesh,
                )
                generated_files["internal_structure_containment_csv"] = (
                    write_internal_structure_containment_csv(
                        structural_mesh,
                        equivalent_beam_model,
                        config,
                        config.diagnostics_dir_path / "internal_structure_containment.csv",
                    )
                )
                generated_files["internal_panel_quality_csv"] = write_internal_panel_quality_csv(
                    equivalent_beam_model,
                    config.diagnostics_dir_path / "internal_panel_quality.csv",
                )
                generated_files["surface_support_coverage_csv"] = write_surface_support_coverage_csv(
                    structural_mesh,
                    equivalent_beam_model,
                    config.diagnostics_dir_path / "surface_support_coverage.csv",
                )
                if any(
                    row.get("structure_kind") == "control_surface_box"
                    for row in equivalent_beam_model.internal_structure_station_rows
                ):
                    generated_files["control_surface_box_summary_csv"] = (
                        write_control_surface_box_summary_csv(
                            equivalent_beam_model,
                            config.diagnostics_dir_path / "control_surface_box_summary.csv",
                        )
                    )
                if any(
                    row.get("structure_kind") == "horizontal_tail_box"
                    for row in equivalent_beam_model.internal_structure_station_rows
                ):
                    generated_files["tail_box_summary_csv"] = write_tail_box_summary_csv(
                        equivalent_beam_model,
                        config.diagnostics_dir_path / "tail_box_summary.csv",
                    )
                if any(
                    row.get("structure_kind") == "horizontal_tail_root_carrythrough"
                    for row in equivalent_beam_model.internal_structure_station_rows
                ):
                    generated_files["tail_root_carrythrough_summary_csv"] = (
                        write_tail_root_carrythrough_summary_csv(
                            equivalent_beam_model,
                            config.diagnostics_dir_path / "tail_root_carrythrough_summary.csv",
                        )
                    )
                    generated_files["tail_root_load_path_csv"] = write_tail_root_load_path_csv(
                        equivalent_beam_model,
                        config.diagnostics_dir_path / "tail_root_load_path.csv",
                    )
                if any(row.get("structure_kind") for row in equivalent_beam_model.internal_structure_station_rows):
                    generated_files["surface_box_geometry_csv"] = write_surface_box_geometry_csv(
                        equivalent_beam_model,
                        config.diagnostics_dir_path / "surface_box_geometry.csv",
                    )
                if equivalent_beam_model.fuselage_frame_nodes_by_component:
                    generated_files["fuselage_structure_summary_csv"] = write_fuselage_structure_summary_csv(
                        equivalent_beam_model,
                        config,
                        config.diagnostics_dir_path / "fuselage_structure_summary.csv",
                    )
        if needs_sol103:
            generated_files["modal_mass_properties_csv"] = write_modal_mass_properties_csv(
                structural_mesh,
                equivalent_beam_model,
                config,
                config.diagnostics_dir_path / "modal_mass_properties.csv",
            )
            if equivalent_beam_model is not None and equivalent_beam_model.fuselage_frame_nodes_by_component:
                if config.fuselage_frame_mass_distribution == "distributed_element_nsm":
                    generated_files["distributed_nsm_summary_csv"] = write_distributed_nsm_summary_csv(
                        structural_mesh,
                        equivalent_beam_model,
                        config,
                        config.diagnostics_dir_path / "distributed_nsm_summary.csv",
                    )
                else:
                    generated_files["fuselage_frame_mass_distribution_csv"] = write_fuselage_frame_mass_distribution_csv(
                        structural_mesh,
                        equivalent_beam_model,
                        config,
                        config.diagnostics_dir_path / "fuselage_frame_mass_distribution.csv",
                    )

    result = BuildResult(
        dataset=aerodynamic_dataset,
        prepared_mesh=aerodynamic_mesh,
        equivalent_beam_model=equivalent_beam_model,
        pressure_mapping=pressure_mapping,
        validation=validation,
        output_dir=config.output_dir_path,
        generated_files=generated_files,
        structural_dataset=structural_dataset if config.uses_dual_grid_inputs else None,
        structural_mesh=structural_mesh if config.uses_dual_grid_inputs else None,
        aerodynamic_dataset=aerodynamic_dataset if config.uses_dual_grid_inputs else None,
        aerodynamic_mesh=aerodynamic_mesh if config.uses_dual_grid_inputs else None,
        external_aero_pressure_model=external_aero_pressure_model,
    )

    if run_sol144 and (needs_sol101 or needs_sol103 or needs_sol144):
        from Nastran.runner import run_nastran

        if needs_sol144:
            solution = 144
        elif needs_sol103:
            solution = 103
        else:
            solution = 101
        bdf_filename = f"main_sol{solution}.bdf"

        print(f"\n{'=' * 60}")
        print(f" Running Nastran SOL {solution}")
        print(f" BDF directory: {config.output_dir_path}")
        print(f"{'=' * 60}\n")
        run_result = run_nastran(config.output_dir_path, config, bdf_filename=bdf_filename)
        result.nastran_run = run_result
        op2_path = run_result.output_files.get("op2")
        if solution == 144 and config.aerodynamic_source == "caero_dlm":
            f06_path = run_result.output_files.get("f06")
            if f06_path is not None and f06_path.exists():
                generated_files["trim_solution_summary_csv"] = write_trim_solution_summary(
                    f06_path,
                    config.diagnostics_dir_path / "trim_solution_summary.csv",
                    control_limit_deg=config.control_surface_trim_angle_limit_deg,
                )
                if (
                    config.control_surface_aero_extension_enabled
                    and config.control_surface_extension_study_enabled
                    and abs(config.control_surface_area_scale - 1.0) <= 1.0e-12
                ):
                    generated_files["control_surface_extension_study_csv"] = (
                        _run_control_surface_extension_study(
                            config,
                            generated_files["trim_solution_summary_csv"],
                            f06_path,
                        )
                    )
        if solution == 144 and op2_path is not None and op2_path.exists():
            generated_files["displacement_summary_csv"] = write_displacement_summary(
                op2_path,
                structural_mesh,
                equivalent_beam_model,
                config,
                config.diagnostics_dir_path / "displacement_summary.csv",
            )
        elif solution == 103 and op2_path is not None and op2_path.exists():
            modal_summary, modal_components = write_modal_result_csvs(
                op2_path,
                structural_mesh,
                equivalent_beam_model,
                config,
                config.diagnostics_dir_path,
            )
            generated_files["modal_summary_csv"] = modal_summary
            generated_files["modal_component_displacement_csv"] = modal_components
            generated_files["modal_localization_summary_csv"] = (
                config.diagnostics_dir_path / "modal_localization_summary.csv"
            )
            if config.wing_box_enabled:
                generated_files["wing_skin_bulging_summary_csv"] = write_wing_skin_bulging_summary_csv(
                    op2_path,
                    structural_mesh,
                    equivalent_beam_model,
                    config,
                    config.diagnostics_dir_path / "wing_skin_bulging_summary.csv",
                )
                generated_files["wing_box_strain_energy_summary_csv"] = (
                    write_wing_box_strain_energy_summary_csv(
                        op2_path,
                        structural_mesh,
                        equivalent_beam_model,
                        config.diagnostics_dir_path / "wing_box_strain_energy_summary.csv",
                    )
                )
            if equivalent_beam_model is not None:
                generated_files["tail_internal_mode_summary_csv"] = (
                    write_tail_internal_mode_summary_csv(
                        op2_path,
                        structural_mesh,
                        equivalent_beam_model,
                        config,
                        config.diagnostics_dir_path / "tail_internal_mode_summary.csv",
                    )
                )
            if equivalent_beam_model is not None and equivalent_beam_model.fuselage_frame_nodes_by_component:
                generated_files["fuselage_skin_bulging_summary_csv"] = write_fuselage_skin_bulging_summary_csv(
                    op2_path,
                    structural_mesh,
                    equivalent_beam_model,
                    config,
                    config.diagnostics_dir_path / "fuselage_skin_bulging_summary.csv",
                )
            generated_files["modal_effective_mass_csv"] = write_modal_effective_mass_csv(
                op2_path,
                structural_mesh,
                equivalent_beam_model,
                config,
                config.diagnostics_dir_path / "modal_effective_mass.csv",
            )
            generated_files["modal_mode_classification_csv"] = write_modal_mode_classification_csv(
                config,
                config.diagnostics_dir_path / "modal_mode_classification.csv",
            )
            generated_files["modal_acceptance_csv"] = write_modal_acceptance_csv(
                modal_summary,
                config,
                config.diagnostics_dir_path / "modal_acceptance.csv",
            )
            generated_files["pynastran_performance_summary_csv"] = (
                write_pynastran_performance_summary_csv(
                    generated_files["main_sol103"],
                    op2_path,
                    config.diagnostics_dir_path / "pynastran_performance_summary.csv",
                )
            )
            if config.modal_comparison_reference_op2:
                reference_op2 = Path(config.modal_comparison_reference_op2)
                if not reference_op2.is_absolute():
                    reference_op2 = config.base_dir / reference_op2
                generated_files["modal_comparison_csv"] = write_modal_comparison_csv(
                    reference_op2,
                    op2_path,
                    config.diagnostics_dir_path / "modal_comparison.csv",
                    comparison_node_ids={node.structural_nid for node in structural_mesh.nodes},
                )
            if config.wing_box_enabled and config.wing_box_auto_compare_middeck and not config.wing_box_middeck_enabled:
                generated_files["wing_box_middeck_comparison_csv"] = _run_wing_box_middeck_comparison(
                    config,
                    op2_path,
                    modal_summary,
                    generated_files["wing_skin_bulging_summary_csv"],
                )
            if config.modal_sensitivity_enabled:
                generated_files["modal_sensitivity_summary_csv"] = _run_modal_sensitivity_cases(
                    config,
                    op2_path,
                    modal_summary,
                )
        elif op2_path is None or not op2_path.exists():
            print(f"Warning: SOL {solution} did not produce an OP2; result diagnostics were skipped.")
        print(f"\n{'=' * 60}")
        print(f" Nastran SOL {solution} finished")
        print(f" Output directory: {run_result.run_dir}")
        print(f" Elapsed: {run_result.elapsed_seconds:.1f}s")
        print(f" Return code: {run_result.returncode}")
        print(f"{'=' * 60}")
    elif run_sol144:
        print("Warning: --run was requested but no structural solution is enabled, skipping Nastran.")

    return result


def _first_elastic_frequency(modal_summary_path: str | Path) -> float:
    with Path(modal_summary_path).open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["classification"] == "elastic":
                return float(row["frequency_hz"])
    raise ValueError(f"No elastic mode was found in {modal_summary_path}.")


def _maximum_low_mode_bulging(path: str | Path) -> float:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        return max(
            (
                float(row["bulging_index"])
                for row in csv.DictReader(file)
                if 7 <= int(row["mode"]) <= 12
                and row.get("evaluated_for_acceptance", "YES") == "YES"
            ),
            default=0.0,
        )


def _run_wing_box_middeck_comparison(
    config: ProjectConfig,
    base_op2_path: str | Path,
    base_modal_summary_path: str | Path,
    base_bulging_path: str | Path,
) -> Path:
    variant = deepcopy(config)
    variant.output_dir = str((config.diagnostics_dir_path / "wing_box_middeck").resolve())
    variant.wing_box_middeck_enabled = True
    variant.wing_box_auto_compare_middeck = False
    variant.modal_sensitivity_enabled = False
    variant.modal_comparison_reference_op2 = str(Path(base_op2_path).resolve())
    variant_result = run_case_from_config(variant, run_sol144=True)
    if variant_result.nastran_run is None:
        raise RuntimeError("Wing-box middeck comparison did not run Nastran.")
    candidate_summary = variant_result.generated_files.get("modal_summary_csv")
    candidate_bulging = variant_result.generated_files.get("wing_skin_bulging_summary_csv")
    comparison_path = variant_result.generated_files.get("modal_comparison_csv")
    if candidate_summary is None or candidate_bulging is None or comparison_path is None:
        raise RuntimeError("Wing-box middeck comparison did not produce the required modal diagnostics.")

    base_frequency = _first_elastic_frequency(base_modal_summary_path)
    candidate_frequency = _first_elastic_frequency(candidate_summary)
    frequency_change = (
        100.0 * (candidate_frequency - base_frequency) / base_frequency
        if base_frequency > 0.0
        else 0.0
    )
    base_bulging = _maximum_low_mode_bulging(base_bulging_path)
    candidate_bulging_value = _maximum_low_mode_bulging(candidate_bulging)
    with Path(comparison_path).open("r", encoding="utf-8", newline="") as file:
        comparison_rows = list(csv.DictReader(file))[:4]
    minimum_mac = min((float(row["mac"]) for row in comparison_rows), default=0.0)
    use_middeck = (
        base_bulging > config.wing_box_bulging_limit
        and candidate_bulging_value <= config.wing_box_bulging_limit
        and abs(frequency_change) <= 20.0
        and minimum_mac >= 0.80
    )
    row = {
        "base_first_elastic_hz": base_frequency,
        "middeck_first_elastic_hz": candidate_frequency,
        "frequency_change_percent": frequency_change,
        "base_max_bulging_index_modes_7_12": base_bulging,
        "middeck_max_bulging_index_modes_7_12": candidate_bulging_value,
        "minimum_first_four_mode_mac": minimum_mac,
        "recommended_model": "wing_box_middeck" if use_middeck else "wing_box",
        "middeck_output_dir": variant.output_dir,
    }
    output_path = config.diagnostics_dir_path / "wing_box_middeck_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return output_path


def _run_modal_sensitivity_cases(
    config: ProjectConfig,
    base_op2_path: str | Path,
    base_modal_summary_path: str | Path,
) -> Path:
    groups = {
        "pshell_bending": ("pshell_bending_inertia_ratio",),
        "wing_spar": ("internal_wing_spar_i1", "internal_wing_spar_i2"),
        "wing_rib": ("internal_wing_rib_i1", "internal_wing_rib_i2"),
        "wing_box_spar_web": ("wing_box_spar_web_thickness",),
        "wing_box_rib_panel": ("wing_box_rib_thickness",),
        "fuselage_frame": ("internal_fuselage_frame_i1", "internal_fuselage_frame_i2"),
        "fuselage_longeron": ("internal_fuselage_longeron_i1", "internal_fuselage_longeron_i2"),
        "fuselage_bulkhead": ("fuselage_bulkhead_thickness",),
    }
    base_frequency = _first_elastic_frequency(base_modal_summary_path)
    sensitivity_root = config.diagnostics_dir_path / "modal_sensitivity"
    rows: list[dict[str, object]] = []
    for group_name, field_names in groups.items():
        for sign_name, factor in (
            ("minus", 1.0 - config.modal_sensitivity_fraction),
            ("plus", 1.0 + config.modal_sensitivity_fraction),
        ):
            variant_name = f"{group_name}_{sign_name}"
            variant = deepcopy(config)
            variant.output_dir = str((sensitivity_root / variant_name).resolve())
            variant.modal_sensitivity_enabled = False
            variant.wing_box_auto_compare_middeck = False
            variant.modal_comparison_reference_op2 = str(Path(base_op2_path).resolve())
            for field_name in field_names:
                setattr(variant, field_name, getattr(variant, field_name) * factor)
            variant_result = run_case_from_config(variant, run_sol144=True)
            if variant_result.nastran_run is None:
                raise RuntimeError(f"Sensitivity case {variant_name} did not run Nastran.")
            variant_op2 = variant_result.nastran_run.output_files.get("op2")
            variant_summary = variant_result.generated_files.get("modal_summary_csv")
            if variant_op2 is None or variant_summary is None:
                raise RuntimeError(f"Sensitivity case {variant_name} did not produce modal results.")
            candidate_frequency = _first_elastic_frequency(variant_summary)
            rows.append(
                {
                    "parameter_group": group_name,
                    "direction": sign_name,
                    "scale_factor": factor,
                    "base_first_elastic_hz": base_frequency,
                    "candidate_first_elastic_hz": candidate_frequency,
                    "frequency_change_percent": 100.0 * (candidate_frequency - base_frequency) / base_frequency,
                    "comparison_csv": variant_result.generated_files.get("modal_comparison_csv", ""),
                }
            )
    output_path = config.diagnostics_dir_path / "modal_sensitivity_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _read_trim_values(path: str | Path) -> dict[str, float]:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        return {row["label"]: float(row["value_deg"]) for row in csv.DictReader(file)}


def _trim_derivatives(f06_path: str | Path) -> tuple[float | None, float | None, int, int]:
    import re

    text = Path(f06_path).read_text(encoding="utf-8", errors="replace")
    elev_start = re.search(r"^\s*ELEV\s+CX\s+.+$", text, re.MULTILINE)
    block = text[elev_start.start():elev_start.start() + 1200] if elev_start else ""
    cz_match = re.search(r"^\s*CZ\s+(.+)$", block, re.MULTILINE)
    cmy_match = re.search(r"^\s*CMY\s+(.+)$", block, re.MULTILINE)
    def fourth(match):
        if match is None:
            return None
        values = [float(value) for value in re.findall(r"[+-]?\d\.\d+E[+-]\d+", match.group(1))]
        return values[3] if len(values) >= 4 else None
    return fourth(cz_match), fourth(cmy_match), text.count("FATAL"), text.count("WARNING")


def _control_area(path: str | Path) -> float:
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return sum(float(row["left_area"]) + float(row["right_area"]) for row in rows)


def _run_control_surface_extension_study(
    config: ProjectConfig,
    base_trim_summary: str | Path,
    base_f06_path: str | Path,
) -> Path:
    study_root = config.output_dir_path / "control_surface_extension_study"
    rows: list[dict[str, object]] = []

    def append_row(scale, trim_summary, f06_path, control_csv, output_dir):
        values = _read_trim_values(trim_summary)
        dcz, dcmy, fatal_count, warning_count = _trim_derivatives(f06_path)
        elev = values.get("ELEV", float("nan"))
        rows.append({
            "area_scale": scale,
            "total_control_area": _control_area(control_csv),
            "anglea_deg": values.get("ANGLEA", float("nan")),
            "elev_deg": elev,
            "dcz_delev": "" if dcz is None else dcz,
            "dcmy_delev": "" if dcmy is None else dcmy,
            "fatal_count": fatal_count,
            "warning_count": warning_count,
            "within_elev_limit": "YES" if abs(elev) <= config.control_surface_trim_angle_limit_deg else "NO",
            "selected": "NO",
            "output_dir": output_dir,
        })

    append_row(
        1.0,
        base_trim_summary,
        base_f06_path,
        config.diagnostics_dir_path / "caero_control_surface_summary.csv",
        config.output_dir_path,
    )
    for scale in config.control_surface_area_scale_candidates:
        if scale <= 1.0 + 1.0e-12:
            continue
        variant = deepcopy(config)
        variant.control_surface_aero_extension_enabled = False
        variant.control_surface_area_scale = scale
        variant.output_dir = str((study_root / f"scale_{scale:.2f}".replace(".", "_" )).resolve())
        try:
            result = run_case_from_config(variant, run_sol144=True)
            if result.nastran_run is None:
                raise RuntimeError("Nastran did not run.")
            f06_path = result.nastran_run.output_files.get("f06")
            trim_path = result.generated_files.get("trim_solution_summary_csv")
            control_path = result.generated_files.get("caero_control_surface_summary_csv")
            if f06_path is None or trim_path is None or control_path is None:
                raise RuntimeError("Candidate did not produce all trim diagnostics.")
            append_row(scale, trim_path, f06_path, control_path, variant.output_dir)
        except Exception as error:
            rows.append({
                "area_scale": scale,
                "total_control_area": "",
                "anglea_deg": "",
                "elev_deg": "",
                "dcz_delev": "",
                "dcmy_delev": "",
                "fatal_count": 1,
                "warning_count": "",
                "within_elev_limit": "NO",
                "selected": "NO",
                "output_dir": variant.output_dir,
                "error": str(error),
            })
        if rows[-1].get("within_elev_limit") == "YES" and int(rows[-1].get("fatal_count", 1)) == 0:
            rows[-1]["selected"] = "YES"
            break
    if not any(row["selected"] == "YES" for row in rows):
        rows[-1]["selected"] = "NO_SOLUTION_WITHIN_LIMIT"
    fieldnames = [
        "area_scale", "total_control_area", "anglea_deg", "elev_deg",
        "dcz_delev", "dcmy_delev", "fatal_count", "warning_count",
        "within_elev_limit", "selected", "output_dir", "error",
    ]
    output_path = config.diagnostics_dir_path / "control_surface_extension_study.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _apply_solution_override(config: ProjectConfig, solution: str | None) -> None:
    if solution is None:
        return
    normalized = solution.lower()
    config.analysis_solution = normalized
    config.sol101_enabled = normalized == "sol101"
    config.sol103_enabled = normalized == "sol103"
    config.sol144_enabled = normalized == "sol144"
    config.validate()


def run_case(
    config_path: str | Path,
    *,
    run_sol144: bool = False,
    solution: str | None = None,
) -> BuildResult:
    config = ProjectConfig.from_json(config_path)
    _apply_solution_override(config, solution)
    return run_case_from_config(config, run_sol144=run_sol144)


def print_case_summary(config_path: str | Path, result: BuildResult) -> None:
    config = ProjectConfig.from_json(config_path)
    print(f"Config: {Path(config_path).resolve()}")
    if config.uses_dual_grid_inputs:
        print(f"Structural input: {config.structure_input_dat_path}")
        print(f"Aerodynamic reference input: {config.aero_reference_input_dat_path}")
        print("Aerodynamic AOA cases:")
        for angle_deg, path in config.aero_aoa_case_paths:
            print(f"  {angle_deg:g} deg: {path}")
    else:
        print(f"Input: {config.input_dat_path}")
    print(f"Output directory: {result.output_dir}")
    if config.uses_dual_grid_inputs and result.structural_dataset is not None and result.aerodynamic_dataset is not None:
        assert result.structural_mesh is not None
        assert result.aerodynamic_mesh is not None
        print(f"Structural zone count: {len(result.structural_dataset.zones)}")
        print(f"Structural node count: {len(result.structural_mesh.nodes)}")
        print(f"Structural element count: {len(result.structural_mesh.elements)}")
        print(f"Aerodynamic zone count: {len(result.aerodynamic_dataset.zones)}")
        print(f"Aerodynamic node count: {len(result.aerodynamic_mesh.nodes)}")
        print(f"Aerodynamic element count: {len(result.aerodynamic_mesh.elements)}")
        if result.external_aero_pressure_model is not None:
            for row in result.external_aero_pressure_model.linearization_rows:
                print(
                    f"ANGLEA linearization {row.angle_deg:g} deg: "
                    f"pressure RMS={row.pressure_rms_error:.6g}, max={row.pressure_max_error:.6g}"
                )
    else:
        print(f"Zone count: {len(result.dataset.zones)}")
        print(f"Node count: {len(result.prepared_mesh.nodes)}")
        print(f"Element count: {len(result.prepared_mesh.elements)}")
    if config.print_mass_summary and result.equivalent_beam_model is not None:
        for line in format_mass_summary_lines(result.equivalent_beam_model):
            print(line)
    print("Generated files:")
    for name, path in result.generated_files.items():
        print(f"  {name}: {path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build structural and aerodynamic Nastran files from Tecplot surface meshes."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="project_config.json",
        help="Path to a project JSON configuration file.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        default=False,
        help="Generate BDF files and run the enabled Nastran structural solution.",
    )
    parser.add_argument(
        "--solution",
        choices=("sol101", "sol103", "sol144"),
        default=None,
        help="Override the structural solution enabled by the configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_case(args.config, run_sol144=args.run, solution=args.solution)
    print_case_summary(args.config, result)


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    main()
