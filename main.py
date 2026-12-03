from __future__ import annotations

from Nastran.output_layout import open_result, output_entry, read_result_text, result_exists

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
    write_structural_model_modal,
    write_structural_model_trim,
)
from Nastran.validation import build_validation_report, write_mesh_quality_csv, write_validation_csvs
from project_io.tecplot_reader import (
    save_parsed_dataset,
    validate_surface_dataset_compatibility,
    validate_zone_name_alignment,
)
from project_io.surface_reader import read_surface_mesh, write_surface_import_summary_csv


def _load_input_datasets(
    config: ProjectConfig,
) -> tuple[
    object,
    object,
    dict[float, object],
]:
    if config.uses_dual_grid_inputs:
        structural_dataset = read_surface_mesh(config.structure_input_dat_path, "auto")
        aerodynamic_case_paths = dict(config.aero_aoa_case_paths)
        aerodynamic_datasets_by_angle = {
            angle_deg: read_surface_mesh(path, "auto")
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

    dataset = read_surface_mesh(config.input_mesh_path, config.input_format)
    return dataset, dataset, {0.0: dataset}


@output_entry
def run_case_from_config(config: ProjectConfig, *, run_sol144: bool = False) -> BuildResult:
    if config.analysis_solution == 'current_structure_15km_ase':
        from Nastran.current_structure_flight import run_flight
        return run_flight(config, run_requested=run_sol144)
    if config.analysis_solution == 'skin_geometry_low_modes_sol103':
        from Nastran.skin_geometry_low_modes_sol103 import run_geometry_low_modes
        return run_geometry_low_modes(config, run_requested=run_sol144)
    if config.analysis_solution == 'skin_bending_regularization_sol103':
        from Nastran.skin_bending_regularization import run_regularization
        return run_regularization(config, run_requested=run_sol144)
    if config.analysis_solution == 'skin_flange_connection_revision':
        from Nastran.skin_flange_sol103 import run_revision
        return run_revision(config, run_requested=run_sol144)
    if config.analysis_solution == 'equivalent_plate_structure':
        from Nastran.equivalent_plate_structure import run_equivalent
        return run_equivalent(config, run_requested=run_sol144)
    if config.analysis_solution == 'beam_plate_concept_sol103':
        from Nastran.beam_plate_concept import run_concept
        return run_concept(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_ma4_1g_rigid_root_diagnostic':
        from Nastran.ase_ma4_1g_rigid_root_diagnostic import run_diagnostic
        return run_diagnostic(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_ma4_1g_pole_repair':
        from Nastran.ase_ma4_1g_pole_repair import run_repair
        return run_repair(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_ma4_1g_trim':
        from Nastran.ase_ma4_1g_trim import run_ase
        return run_ase(config, run_requested=run_sol144)
    if config.analysis_solution == 'skinless_mass_retained_sol103':
        from Nastran.skinless_sol103 import run_diagnostic
        return run_diagnostic(config, run_requested=run_sol144)
    if config.analysis_solution == 'stage1_wide_mach_pathfinding':
        from Nastran.stage1_wide_mach_pathfinding import run_pathfinding
        return run_pathfinding(config, run_requested=run_sol144)
    if config.analysis_solution == 'internal_plate_revision':
        from Nastran.internal_plate_revision import run_revision
        return run_revision(config, run_requested=run_sol144)
    if config.analysis_solution == 'shell_thickness_revision':
        from Nastran.shell_thickness_revision import run_revision
        return run_revision(config, run_requested=run_sol144)
    if config.analysis_solution == 'sol145_current_flutter':
        from Nastran.current_flutter import run_current_flutter
        return run_current_flutter(config, run_requested=run_sol144)
    if config.analysis_solution == 'sol144_cbaero_hybrid':
        from Nastran.cbaero_hybrid import run_hybrid
        return run_hybrid(config, run_requested=run_sol144)
    if config.analysis_solution == 'shell_wingbox_stiffness_sensitivity':
        from Nastran.shell_wingbox_sensitivity import run_sensitivity
        return run_sensitivity(config, run_requested=run_sol144)
    if config.analysis_solution == 'sol101_shell_wingbox_stiffness':
        from Nastran.wingbox_stiffness import run_stiffness
        return run_stiffness(config, run_requested=run_sol144)
    if config.analysis_solution == 'sol144_shell_wingbox':
        from Nastran.sol144_shell_wingbox import run_trim
        return run_trim(config, run_requested=run_sol144)
    if config.analysis_solution == 'sol103_shell_wingbox':
        from Nastran.sol103_shell_wingbox import run_screening
        return run_screening(config, run_requested=run_sol144)
    if config.analysis_solution == 'structural_stiffness_verification':
        from Nastran.structure_verification import run_verification
        return run_verification(config, run_requested=run_sol144)
    if config.analysis_solution in {'sol145_flutter_speed', 'sol145_flutter_sensitivity'}:
        from Nastran.flutter_speed import run_speed_search
        return run_speed_search(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_stability_evaluation':
        from Nastran.ase_stability import run_stability_evaluation
        return run_stability_evaluation(config)
    if config.analysis_solution == 'ase_elastic_minimum_state':
        from Nastran.ase_minimum_state import run_minimum_state
        return run_minimum_state(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_elastic_state_space':
        from Nastran.ase_elastic import run_elastic_state_space
        return run_elastic_state_space(config)
    if config.analysis_solution == 'ase_native_low_k_validation':
        from Nastran.native_low_k import run_low_k_validation
        return run_low_k_validation(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_rfa_weighted_validation':
        from Nastran.ase_rfa_weighted import run_weighted_validation
        return run_weighted_validation(config)
    if config.analysis_solution == 'ase_rfa_refinement':
        from Nastran.ase_rfa_refinement import run_refinement
        return run_refinement(config, run_requested=run_sol144)
    if config.analysis_solution == 'ase_rfa_validation':
        from Nastran.ase_rfa_validation import run_rfa_validation
        return run_rfa_validation(config)
    if config.analysis_solution == 'ase_state_space':
        from Nastran.ase_state_space import run_state_space
        return run_state_space(config)
    if config.analysis_solution == 'ase_single_point_validation':
        from Nastran.ase_validation import run_validation
        return run_validation(config)
    from Nastran.runner.runner import _solver_output_lock
    validation_directory = {'sol145_rigid_elastic_validation': 'rigid_elastic_validation',
                            'sol145_aero_mesh_convergence': 'aero_mesh_convergence'}.get(config.analysis_solution)
    if validation_directory and config.output_dir_path.name != validation_directory:
        variant = deepcopy(config)
        variant.output_dir = str(config.output_dir_path / validation_directory)
        return run_case_from_config(variant, run_sol144=run_sol144)
    config.output_dir_path.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(config.output_dir_path, 'model_build'):
        from Nastran.analysis_sequence import remove_obsolete_gui_files
        remove_obsolete_gui_files(config.output_dir_path)
        from Nastran.analysis_sequence import (prepare_latest_diagnostics, register_diagnostics,
                                               record_pipeline_failure)
        if config.aerodynamic_source == 'caero_dlm':
            prepare_latest_diagnostics(config)
        try:
            if config.analysis_solution == 'ase_longitudinal_feedback':
                from Nastran.ase_feedback import run_feedback
                return run_feedback(config, run_requested=run_sol144)
            if config.analysis_solution == 'ase_elevator_actuator':
                from Nastran.ase_actuator import run_actuator
                return run_actuator(config, run_requested=run_sol144)
            if config.analysis_solution == 'ase_elevator_coupling':
                from Nastran.ase_elevator import run_elevator_coupling
                return run_elevator_coupling(config, run_requested=run_sol144)
            if config.analysis_solution == 'sol145_benchmark':
                from Nastran.flutter_benchmark import run_benchmark
                return run_benchmark(config, run_requested=run_sol144)
            if config.analysis_solution == 'sol145_soft_verification':
                from Nastran.flutter_verification import run_soft_verification
                result = run_soft_verification(config, run_case_from_config, run_requested=run_sol144)
            elif config.sol145_enabled:
                from Nastran.flutter import run_flutter_analysis
                result = run_flutter_analysis(config, _run_case_from_config, run_requested=run_sol144)
            else:
                result = _run_case_from_config(config, run_sol144=run_sol144)
            if config.aerodynamic_source == 'caero_dlm':
                register_diagnostics(config, result.generated_files)
            return result
        except Exception as error:
            if config.aerodynamic_source == 'caero_dlm':
                record_pipeline_failure(config, error)
            raise


def _run_case_from_config(config: ProjectConfig, *, run_sol144: bool = False) -> BuildResult:
    """Run the surface-mesh-to-Nastran preprocessing workflow for one case."""

    if run_sol144 and config.fuselage_aft_bulkhead_comparison_enabled:
        from Nastran.fuselage_box_study import run_aft_bulkhead_comparison
        return run_aft_bulkhead_comparison(config, run_case_from_config)

    config.output_dir_path.mkdir(parents=True, exist_ok=True)
    if run_sol144 and config.nastran_run_mode == 'in_place':
        if config.sol103_enabled and config.fuselage_longitudinal_box_enabled and config.aerodynamic_source != 'caero_dlm':
            from Nastran.elevator_repair_study import preserve_repair_baseline

            preserve_repair_baseline(config)
        from Nastran.runner.runner import _clear_solver_outputs, _solver_output_lock
        for solution in ('sol101','sol103','sol144'):
            if getattr(config,solution+'_enabled'):
                with _solver_output_lock(config.output_dir_path,'main_'+solution):
                    _clear_solver_outputs(config.output_dir_path,'main_'+solution,
                                          include_previous=config.nastran_cleanup_previous_results
                                          and config.aerodynamic_source != 'caero_dlm')
    require_pynastran()

    structural_dataset, aerodynamic_dataset, aerodynamic_datasets_by_angle = _load_input_datasets(config)

    structural_mesh = prepare_surface_mesh(structural_dataset, config, mesh_role="structural")
    aerodynamic_meshes_by_angle = {
        angle_deg: prepare_surface_mesh(dataset, config, mesh_role="aero")
        for angle_deg, dataset in aerodynamic_datasets_by_angle.items()
    }
    aerodynamic_mesh = aerodynamic_meshes_by_angle[0.0]
    internal_skeleton_only = (
        (config.sol103_enabled or (config.sol144_enabled and config.aerodynamic_source == 'caero_dlm'))
        and not config.sol101_enabled
        and (not config.sol144_enabled or config.aerodynamic_source == 'caero_dlm')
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
    if equivalent_beam_model is not None and config.fuselage_longitudinal_box_enabled:
        from Nastran.fuselage_box_study import write_box_diagnostics
        generated_files.update(write_box_diagnostics(equivalent_beam_model, config))
        from Nastran.beam_shell_connections import write_moment_connection_summary

        generated_files['beam_shell_moment_connections_csv'] = write_moment_connection_summary(
            equivalent_beam_model, config.diagnostics_dir_path / 'beam_shell_moment_connections.csv')
    use_caero = needs_sol144 and config.aerodynamic_source == "caero_dlm"
    caero_model = None

    if aerodynamic_dataset.metadata:
        generated_files["surface_import_summary_csv"] = write_surface_import_summary_csv(
            aerodynamic_dataset, config.diagnostics_dir_path / "surface_import_summary.csv")
    
    if needs_sol101 or (needs_sol144 and not use_caero):
        generated_files["structure_model"] = write_structural_model(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model.bdf",
            equivalent_beam_model,
        )
    if needs_sol103 or use_caero:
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
        if not use_caero:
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
    if needs_sol103 or use_caero:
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
                "structure_model_modal.bdf",
                "surface_beam_modal_coupling.bdf",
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

    if config.shell_wingbox_generation_enabled and needs_sol103:
        from Nastran.generated_structure_validation import validate_generated_structure
        generated_files['generated_structure_check'] = validate_generated_structure(
            generated_files['main_sol103'], config.diagnostics_dir_path/'generated_structure_check.json')

    if config.export_csv:
        if not use_caero:
            generated_files.update(write_validation_csvs(
                validation,
                external_aero_pressure_model or pressure_mapping,
                config.diagnostics_dir_path,
            ))
        generated_files["structural_element_quality_csv"] = write_mesh_quality_csv(
            structural_mesh,
            config,
            config.diagnostics_dir_path / "structural_element_quality.csv",
        )
        if use_caero and caero_model is not None:
            generated_files.update(write_caero_diagnostics(caero_model, config.diagnostics_dir_path))
            from Nastran.caero_preview import write_caero_preview
            generated_files['caero_planform_png'] = write_caero_preview(
                structural_mesh, caero_model, config.diagnostics_dir_path/'caero_planform.png')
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

        from Nastran.analysis_sequence import SolverStages, solution_order
        stages = SolverStages(config, run_nastran)
        if use_caero:
            from Nastran.analysis_sequence import register_diagnostics
            register_diagnostics(config, generated_files)
            if needs_sol103:
                from Nastran.analysis_sequence import write_shared_structure_check
                generated_files['shared_structure_check_csv'] = write_shared_structure_check(config, generated_files)
        generated_files['analysis_pipeline_summary_csv'] = stages.path
        for solution in solution_order(config):
            bdf_filename = f"main_sol{solution}.bdf"

            print(f"\n{'=' * 60}")
            print(f" Running Nastran SOL {solution}")
            print(f" BDF directory: {config.output_dir_path}")
            print(f"{'=' * 60}\n")
            run_result = stages.run(solution)
            if solution == 144 and use_caero and config.caero_mesh_convergence_enabled:
                from Nastran.caero_convergence import refine_caero
                caero_model, run_result = refine_caero(
                    structural_mesh, equivalent_beam_model, config, stages, run_result, generated_files,
                    baseline_model=caero_model)
            if solution == 144 and use_caero and config.sol144_aesmeth == 'ITER' and config.sol144_aestol:
                from Nastran.caero_convergence import verify_solver_tolerance
                run_result = verify_solver_tolerance(config, stages, run_result, generated_files)
            result.nastran_run = run_result
            result.nastran_runs[f"sol{solution}"] = run_result
            op2_path = run_result.output_files.get("op2")
            if solution == 144 and config.aerodynamic_source == "caero_dlm":
                f06_path = run_result.output_files.get("f06")
                if f06_path is not None and result_exists(f06_path):
                    generated_files["trim_solution_summary_csv"] = write_trim_solution_summary(
                        f06_path,
                        config.diagnostics_dir_path / "trim_solution_summary.csv",
                        control_limit_deg=config.control_surface_trim_angle_limit_deg,
                    )
                    if config.trim_control_surface == 'single_component':
                        from Nastran.trim_diagnostics import write_trim_audit
                        generated_files.update(write_trim_audit(f06_path, caero_model, config))
                        stages.record_checks('trim_physical_acceptance', generated_files['trim_acceptance_csv'])
                        if 'caero_mesh_convergence_csv' in generated_files:
                            stages.record_checks('caero_mesh_convergence', generated_files['caero_mesh_convergence_csv'])
                        if 'trim_solver_tolerance_csv' in generated_files:
                            stages.record_checks('trim_solver_tolerance', generated_files['trim_solver_tolerance_csv'])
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
            if solution == 144 and op2_path is not None and result_exists(op2_path):
                generated_files["displacement_summary_csv"] = write_displacement_summary(
                    op2_path,
                    structural_mesh,
                    equivalent_beam_model,
                    config,
                    config.diagnostics_dir_path / "displacement_summary.csv",
                )
            elif solution == 103 and op2_path is not None and result_exists(op2_path):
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
                    from Nastran.elevator_diagnostics import write_elevator_internal_mode_summary

                    generated_files['elevator_internal_mode_summary_csv'] = write_elevator_internal_mode_summary(
                        op2_path, structural_mesh, equivalent_beam_model, config,
                        config.diagnostics_dir_path / 'elevator_internal_mode_summary.csv')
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
                if config.fuselage_longitudinal_box_enabled and config.aerodynamic_source != 'caero_dlm':
                    from Nastran.elevator_repair_study import write_repair_comparison

                    generated_files.update(write_repair_comparison(
                        structural_mesh, equivalent_beam_model, config, op2_path))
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
            elif op2_path is None or not result_exists(op2_path):
                print(f"Warning: SOL {solution} did not produce an OP2; result diagnostics were skipped.")
            print(f"\n{'=' * 60}")
            print(f" Nastran SOL {solution} finished")
            print(f" Output directory: {run_result.run_dir}")
            print(f" Elapsed: {run_result.elapsed_seconds:.1f}s")
            print(f" Return code: {run_result.returncode}")
            print(f"{'=' * 60}")
        stages.assert_accepted()
    elif run_sol144:
        print("Warning: --run was requested but no structural solution is enabled, skipping Nastran.")

    return result


def _first_elastic_frequency(modal_summary_path: str | Path) -> float:
    with open_result(Path(modal_summary_path), "r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["classification"] == "elastic":
                return float(row["frequency_hz"])
    raise ValueError(f"No elastic mode was found in {modal_summary_path}.")


def _maximum_low_mode_bulging(path: str | Path) -> float:
    with open_result(Path(path), "r", encoding="utf-8", newline="") as file:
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
    variant.output_dir = str((config.output_dir_path / "wing_box_middeck").resolve())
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
    with open_result(Path(comparison_path), "r", encoding="utf-8", newline="") as file:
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
    with open_result(output_path, "w", encoding="utf-8", newline="") as file:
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
    sensitivity_root = config.output_dir_path / "modal_sensitivity"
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
    with open_result(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _read_trim_values(path: str | Path) -> dict[str, float]:
    with open_result(Path(path), "r", encoding="utf-8", newline="") as file:
        return {row["label"]: float(row["value_deg"]) for row in csv.DictReader(file)}


def _trim_derivatives(f06_path: str | Path) -> tuple[float | None, float | None, int, int]:
    import re

    text = read_result_text(Path(f06_path), encoding="utf-8", errors="replace")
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
    with open_result(Path(path), "r", encoding="utf-8", newline="") as file:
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
    with open_result(output_path, "w", encoding="utf-8", newline="") as file:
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
    config.sol103_enabled = normalized in {"sol103", "sol103_then_sol144", "sol103_then_sol145", "sol145_soft_verification", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence"}
    config.sol144_enabled = normalized in {"sol144", "sol103_then_sol144"}
    config.sol145_enabled = normalized in {"sol145", "sol103_then_sol145", "sol145_soft_verification", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence"}
    config.validate()


def run_case(
    config_path: str | Path,
    *,
    run_sol144: bool = False,
    solution: str | None = None,
    postprocess_only: bool = False,
) -> BuildResult:
    config = ProjectConfig.from_json(config_path)
    _apply_solution_override(config, solution)
    if postprocess_only:
        if config.analysis_solution == 'ase_ma4_1g_rigid_root_diagnostic':
            if run_sol144:
                raise ValueError('--postprocess-only and --run are mutually exclusive.')
            from Nastran.ase_ma4_1g_rigid_root_diagnostic import run_diagnostic
            return run_diagnostic(config, postprocess_only=True)
        if config.analysis_solution == 'ase_ma4_1g_pole_repair':
            if run_sol144:
                raise ValueError('--postprocess-only and --run are mutually exclusive.')
            from Nastran.ase_ma4_1g_pole_repair import run_repair
            return run_repair(config, postprocess_only=True)
        if config.analysis_solution == 'ase_ma4_1g_trim':
            if run_sol144:
                raise ValueError('--postprocess-only and --run are mutually exclusive.')
            from Nastran.ase_ma4_1g_trim import run_ase
            return run_ase(config, postprocess_only=True)
        if (config.analysis_solution == 'sol145_current_flutter' and
                config.sol145_current_flutter.get('flight_path_mode') == 'fixed_mach_qscan'):
            if run_sol144:
                raise ValueError('--postprocess-only and --run are mutually exclusive.')
            from Nastran.pressure_flutter import run_pressure_scan
            return run_pressure_scan(config, postprocess_only=True)
        if config.analysis_solution == 'stage1_wide_mach_pathfinding':
            if run_sol144:
                raise ValueError('--postprocess-only and --run are mutually exclusive.')
            from Nastran.stage1_wide_mach_pathfinding import run_pathfinding
            return run_pathfinding(config, postprocess_only=True)
        if run_sol144 or config.analysis_solution != 'sol144_cbaero_hybrid':
            raise ValueError('--postprocess-only requires sol144_cbaero_hybrid without --run.')
        from Nastran.cbaero_hybrid_postprocess import load_previous, postprocess_hybrid
        previous = load_previous(config)
        return postprocess_hybrid(config, previous, run_requested=False)
    return run_case_from_config(config, run_sol144=run_sol144)


def print_case_summary(config_path: str | Path, result: BuildResult) -> None:
    config = ProjectConfig.from_json(config_path)
    print(f"Config: {Path(config_path).resolve()}")
    if isinstance(result, dict):
        if result.get('label') in ('ASE_MA4_1G_TRIM', 'ASE_MA4_1G_POLE_REPAIR', 'ASE_MA4_1G_RIGID_ROOT_DIAGNOSTIC'):
            for name in ('status', 'trim_numerical_status', 'ASE_STATE_SPACE_VALIDATED', 'solver_calls',
                         'reused_native', 'final_case', 'final_directory', 'error'):
                if name in result:
                    print(f'  {name}: {result[name]}')
            if result.get('ase'):
                print(f'  ase_status: {result["ase"].get("status")}')
                print(f'  rfa_fit_status: {result["ase"].get("rfa_fit_status")}')
            return
        if result.get('label') in ('STAGE1_WIDE_MACH_PATHFINDING', 'CURRENT_MA4_PRESSURE_SCAN', 'CURRENT_MA3_PRESSURE_SCAN'):
            for name in ('status', 'audit_status', 'source_numerical_status', 'solver_calls',
                         'reused_native_cases', 'reused_pressure_points', 'gate1_status', 'numerical_status',
                         'elastic_flutter_status', 'coupled_flutter_status', 'final_case', 'final_directory', 'error'):
                if name in result:
                    print(f'  {name}: {result[name]}')
            return
        if result.get('label') in ('SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION', 'SKINLESS_MASS_RETAINED_SOL103', 'BEAM_PLATE_CONCEPT_SOL103', 'EQUIVALENT_PLATE_STRUCTURE'):
            for name in ('status', 'numerical_status', 'elevator_status', 'final_case', 'final_directory', 'error'):
                if name in result:
                    print(f'  {name}: {result[name]}')
            return
        for name, value in result.items():
            print(f"  {name}: {value}")
        return
    if config.uses_dual_grid_inputs:
        print(f"Structural input: {config.structure_input_dat_path}")
        print(f"Aerodynamic reference input: {config.aero_reference_input_dat_path}")
        print("Aerodynamic AOA cases:")
        for angle_deg, path in config.aero_aoa_case_paths:
            print(f"  {angle_deg:g} deg: {path}")
    else:
        print(f"Input: {config.input_mesh_path}")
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
        description="Build structural and aerodynamic Nastran files from surface meshes."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="project_config.json",
        help="Path to a project JSON configuration file.",
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--run",
        action="store_true",
        default=False,
        help="Generate BDF files and run the enabled Nastran structural solution.",
    )
    execution.add_argument('--postprocess-only', action='store_true',
        help='Read existing hybrid, Stage-1 or fixed-Mach pressure-scan results without generating native inputs or running solvers.')
    parser.add_argument(
        "--solution",
        choices=("current_structure_15km_ase", "skin_geometry_low_modes_sol103", "skin_bending_regularization_sol103", "skin_flange_connection_revision", "equivalent_plate_structure", "beam_plate_concept_sol103", "ase_ma4_1g_rigid_root_diagnostic", "ase_ma4_1g_pole_repair", "ase_ma4_1g_trim", "skinless_mass_retained_sol103", "stage1_wide_mach_pathfinding", "internal_plate_revision", "shell_thickness_revision", "sol145_current_flutter", "sol145_flutter_speed", "sol145_flutter_sensitivity", "sol101", "sol103", "sol144", "sol145", "sol103_then_sol144", "sol103_then_sol145", "sol145_soft_verification", "sol145_benchmark", "sol145_rigid_elastic_validation", "sol145_aero_mesh_convergence", "ase_elevator_coupling", "ase_elevator_actuator", "ase_longitudinal_feedback", "ase_single_point_validation", "ase_state_space", "ase_rfa_validation", "ase_rfa_refinement", "ase_rfa_weighted_validation", "ase_native_low_k_validation", "ase_elastic_state_space", "ase_elastic_minimum_state", "ase_stability_evaluation", "structural_stiffness_verification", "sol103_shell_wingbox", "sol144_shell_wingbox", "sol101_shell_wingbox_stiffness", "shell_wingbox_stiffness_sensitivity", "sol144_cbaero_hybrid"),
        default=None,
        help="Override the structural solution enabled by the configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_case(args.config, run_sol144=args.run, solution=args.solution,
                      postprocess_only=args.postprocess_only)
    print_case_summary(args.config, result)
    if (isinstance(result, dict) and result.get('label') in {'BEAM_PLATE_CONCEPT_SOL103', 'EQUIVALENT_PLATE_STRUCTURE'}
            and result.get('status') not in {'PASS', 'PREPARED_NOT_RUN', 'PREPARED_REFERENCE_NOT_RUN'}):
        raise SystemExit(2)
    if (isinstance(result, dict) and result.get('label') in ('ASE_MA4_1G_TRIM', 'ASE_MA4_1G_POLE_REPAIR', 'ASE_MA4_1G_RIGID_ROOT_DIAGNOSTIC')
            and result.get('status') not in {'PASS', 'PREPARED_NOT_RUN'}):
        raise SystemExit(2)
    if isinstance(result, dict) and result.get('label') in ('CURRENT_MA4_PRESSURE_SCAN', 'CURRENT_MA3_PRESSURE_SCAN') and result.get('status') == 'FAIL':
        raise SystemExit(2)
    if (isinstance(result, dict) and result.get('label') in ('SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION')
            and result.get('numerical_status') == 'FAIL'):
        raise SystemExit(2)
    if (isinstance(result, dict)
            and result.get("label") in {"CURRENT_MA4_FLUTTER", "PRELIMINARY_STRUCTURE_VERIFICATION", "PRELIMINARY_MODAL_SCREENING", "CONCEPT_DESIGN_SHELL_WINGBOX_TRIM", "SHELL_WINGBOX_STIFFNESS_DIAGNOSIS", "SHELL_WINGBOX_STIFFNESS_SENSITIVITY", "CBAERO_HYBRID_TRIM"}
            and result.get("status") not in {"PASS", "PREPARED_NOT_RUN"}):
        raise SystemExit(2)


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    main()
