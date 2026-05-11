from __future__ import annotations

import argparse
from pathlib import Path

from interpreter import ensure_project_interpreter

from config import ProjectConfig
from Nastran.aero_trim import write_aero_trim
from Nastran.pynastran_adapter import require_pynastran
from project_io.tecplot_reader import read_tecplot_surface, save_parsed_dataset
from mesh.mesh_data import BuildResult
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.aero_rigid_mesh import write_aero_rigid_mesh
from Nastran.case_control import write_main_sol101, write_main_sol103, write_main_sol144
from Nastran.dmij_writer import write_pressure_dmij
from Nastran.equivalent_beam import (
    build_equivalent_beam_model,
    format_mass_summary_lines,
    write_mass_summary_csv,
)
from Nastran.pressure_mapping import map_element_pressure_to_nodal
from Nastran.spline_writer import (
    write_spline_coupling,
    write_surface_beam_modal_coupling,
    write_surface_beam_rbe3,
)
from Nastran.structural_model import (
    write_structural_model,
    write_structure_constraints_modal,
    write_structure_constraints_spc,
    write_structure_constraints_trim,
)
from Nastran.validation import build_validation_report, write_validation_csvs


def run_case_from_config(config: ProjectConfig) -> BuildResult:
    """Run the full Tecplot-to-Nastran preprocessing workflow for one case."""

    config.output_dir_path.mkdir(parents=True, exist_ok=True)
    require_pynastran()

    dataset = read_tecplot_surface(config.input_dat_path)
    prepared_mesh = prepare_surface_mesh(dataset, config)
    equivalent_beam_model = build_equivalent_beam_model(prepared_mesh, config)
    if equivalent_beam_model is not None and equivalent_beam_model.reference_point_xyz is not None:
        config.reference_point = equivalent_beam_model.reference_point_xyz
    pressure_mapping = map_element_pressure_to_nodal(prepared_mesh, config)
    validation = build_validation_report(prepared_mesh, pressure_mapping, config)

    generated_files: dict[str, Path] = {}
    generated_files["parsed_dataset"] = save_parsed_dataset(
        dataset,
        config.output_dir_path / "parsed_dataset.pkl",
    )
    generated_files["structure_model"] = write_structural_model(
        prepared_mesh,
        config,
        config.output_dir_path / "structure_model.bdf",
        equivalent_beam_model,
    )
    generated_files["structure_constraints_spc"] = write_structure_constraints_spc(
        config,
        config.output_dir_path / "structure_constraints_spc.bdf",
        prepared_mesh,
        equivalent_beam_model,
    )
    generated_files["structure_constraints_trim"] = write_structure_constraints_trim(
        config,
        config.output_dir_path / "structure_constraints_trim.bdf",
        prepared_mesh,
        equivalent_beam_model,
    )
    generated_files["structure_constraints_modal"] = write_structure_constraints_modal(
        config,
        config.output_dir_path / "structure_constraints_modal.bdf",
        prepared_mesh,
        equivalent_beam_model,
    )
    generated_files["aero_rigid_mesh"] = write_aero_rigid_mesh(
        prepared_mesh,
        config,
        config.output_dir_path / "aero_rigid_mesh.bdf",
    )
    generated_files["aero_trim"] = write_aero_trim(
        config,
        config.output_dir_path / "aero_trim.bdf",
    )
    generated_files["aero_pressure_dmij"] = write_pressure_dmij(
        pressure_mapping,
        validation,
        config,
        config.output_dir_path / "aero_pressure_dmij.bdf",
    )
    generated_files["spline_coupling"] = write_spline_coupling(
        prepared_mesh,
        config,
        config.output_dir_path / "spline_coupling.bdf",
        equivalent_beam_model,
    )
    generated_files["surface_beam_rbe3"] = write_surface_beam_rbe3(
        config,
        config.output_dir_path / "surface_beam_rbe3.bdf",
        equivalent_beam_model,
    )
    generated_files["surface_beam_modal_coupling"] = write_surface_beam_modal_coupling(
        config,
        config.output_dir_path / "surface_beam_modal_coupling.bdf",
        equivalent_beam_model,
    )

    sol103_path = config.output_dir_path / "main_sol103.bdf"
    if config.sol103_enabled:
        generated_files["main_sol103"] = write_main_sol103(
            config,
            sol103_path,
            "structure_model.bdf",
            "surface_beam_modal_coupling.bdf",
            "structure_constraints_modal.bdf",
        )
    else:
        sol103_path.write_text("$ SOL103 generation disabled by configuration.\n", encoding="utf-8")
        generated_files["main_sol103"] = sol103_path

    sol101_path = config.output_dir_path / "main_sol101.bdf"
    if config.sol101_enabled:
        generated_files["main_sol101"] = write_main_sol101(
            config,
            sol101_path,
            "structure_model.bdf",
            "surface_beam_rbe3.bdf",
            "structure_constraints_spc.bdf",
            "aero_pressure_dmij.bdf",
        )
    else:
        sol101_path.write_text("$ SOL101 generation disabled by configuration.\n", encoding="utf-8")
        generated_files["main_sol101"] = sol101_path

    sol144_path = config.output_dir_path / "main_sol144.bdf"
    if config.sol144_enabled:
        generated_files["main_sol144"] = write_main_sol144(
            config,
            sol144_path,
            "structure_model.bdf",
            "surface_beam_rbe3.bdf",
            "structure_constraints_trim.bdf",
            "aero_rigid_mesh.bdf",
            "aero_trim.bdf",
            "aero_pressure_dmij.bdf",
            "spline_coupling.bdf",
        )
    else:
        sol144_path.write_text("$ SOL144 generation disabled by configuration.\n", encoding="utf-8")
        generated_files["main_sol144"] = sol144_path

    if config.export_csv:
        generated_files.update(
            write_validation_csvs(
                validation,
                pressure_mapping,
                config.diagnostics_dir_path,
            )
        )
        if equivalent_beam_model is not None:
            generated_files["mass_summary_csv"] = write_mass_summary_csv(
                equivalent_beam_model,
                config.diagnostics_dir_path / "mass_summary.csv",
            )

    return BuildResult(
        dataset=dataset,
        prepared_mesh=prepared_mesh,
        equivalent_beam_model=equivalent_beam_model,
        pressure_mapping=pressure_mapping,
        validation=validation,
        output_dir=config.output_dir_path,
        generated_files=generated_files,
    )


def run_case(config_path: str | Path) -> BuildResult:
    return run_case_from_config(ProjectConfig.from_json(config_path))


def print_case_summary(config_path: str | Path, result: BuildResult) -> None:
    config = ProjectConfig.from_json(config_path)
    print(f"Config: {Path(config_path).resolve()}")
    print(f"Input: {config.input_dat_path}")
    print(f"Output directory: {result.output_dir}")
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
        description="Build structural and aerodynamic Nastran files from a Tecplot surface mesh."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="project_config.json",                                                                      
        help="Path to a project JSON configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_case(args.config)
    print_case_summary(args.config, result)


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    main()
