from __future__ import annotations

import argparse
from pathlib import Path

from interpreter import ensure_project_interpreter

from config import ProjectConfig
from mesh.mesh_data import BuildResult
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.aero_rigid_mesh import write_aero_rigid_mesh
from Nastran.aero_trim import write_aero_trim
from Nastran.anglea_pressure import build_anglea_pressure_model
from Nastran.case_control import write_main_gui, write_main_sol101, write_main_sol103, write_main_sol144
from Nastran.dmij_writer import write_pressure_dmij
from Nastran.displacement_diagnostics import write_displacement_summary
from Nastran.equivalent_beam import (
    build_equivalent_beam_model,
    format_mass_summary_lines,
    write_mass_summary_csv,
)
from Nastran.internal_structure import (
    augment_with_internal_structure,
    write_internal_structure_summary_csv,
    write_wing_skeleton_summary_csv,
)
from Nastran.modal_diagnostics import (
    write_modal_mass_properties_csv,
    write_modal_result_csvs,
    write_skeleton_connectivity_csv,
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

    if needs_sol101 or needs_sol144:
        generated_files["structure_model"] = write_structural_model(
            structural_mesh,
            config,
            config.output_dir_path / "structure_model.bdf",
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
    if needs_sol101 or needs_sol144:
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
        if needs_sol144:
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
                )
        if needs_sol103:
            generated_files["modal_mass_properties_csv"] = write_modal_mass_properties_csv(
                structural_mesh,
                equivalent_beam_model,
                config,
                config.diagnostics_dir_path / "modal_mass_properties.csv",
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


def run_case(config_path: str | Path, *, run_sol144: bool = False) -> BuildResult:
    return run_case_from_config(ProjectConfig.from_json(config_path), run_sol144=run_sol144)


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
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_case(args.config, run_sol144=args.run)
    print_case_summary(args.config, result)


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    main()
