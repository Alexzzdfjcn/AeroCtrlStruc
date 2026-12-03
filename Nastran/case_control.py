from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.pynastran_adapter import write_case_control_deck


def _param_post_line(config: ProjectConfig) -> str:
    return f"{'PARAM':<8}{'POST':<8}{config.param_post:>8}"


def _eigrl_line(config: ProjectConfig) -> str:
    return f"EIGRL,{config.eigrl_id},{float(config.eigrl_v1)},,{config.eigrl_nd}"


def _sol103_eigrl_line(config: ProjectConfig) -> str:
    if (
        config.modal_structural_strategy == "shell_internal_skeleton"
        and config.sol103_boundary_mode == "free_free"
        and not config.sol103_extract_elastic_only
    ):
        return f"EIGRL,{config.eigrl_id},,,{config.sol103_num_modes},,,,MASS"
    v1 = (
        config.sol103_eigrl_v1
        if config.sol103_boundary_mode == "free_free" and config.sol103_extract_elastic_only
        else config.eigrl_v1
    )
    return f"EIGRL,{config.eigrl_id},{float(v1)},,{config.eigrl_nd}"


def _filtered_sol144_extra_case_control_lines(config: ProjectConfig) -> list[str]:
    filtered_lines: list[str] = []
    for line in config.extra_case_control_lines_sol144:
        normalized = line.strip().upper().replace(" ", "")
        if normalized.startswith("ECHO="):
            continue
        if normalized.startswith("SUBCASE"):
            continue
        if normalized.startswith("PARAM,POST") or normalized.startswith("PARAMPOST"):
            continue
        if not config.sol144_include_aero_outputs and (
            normalized.startswith("AEROF=") or normalized.startswith("APRES=")
        ):
            continue
        filtered_lines.append(line)
    return filtered_lines


def write_main_sol103(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
    surface_beam_rbe3_filename: str,
    structure_constraints_filename: str,
) -> Path:
    use_spc = config.sol103_boundary_mode != "free_free"
    case_control_lines = [
        "ECHO = NONE",
        "SUBCASE 1",
        f"  METHOD = {config.eigrl_id}",
        (
            "  VECTOR(PLOT) = ALL"
            if config.modal_structural_strategy == "shell_internal_skeleton"
            else "  DISPLACEMENT(PLOT) = ALL"
        ),
        *((f"  SPC = {config.spc_id}",) if use_spc else ()),
        *((
            f"  NSM = {config.modal_nsm_set_id}",
        ) if (
            config.active_mass_case
            and config.fuselage_structure_refinement_enabled
            and config.fuselage_frame_mass_distribution == "distributed_element_nsm"
        ) else ()),
        *config.extra_case_control_lines_sol103,
    ]
    bulk_lines = [
        _param_post_line(config),
        *(("PARAM,GRDPNT,0",) if config.shell_wingbox_generation_enabled else ()),
        f"INCLUDE '{structure_filename}'",
        f"INCLUDE '{surface_beam_rbe3_filename}'",
        *((f"INCLUDE '{structure_constraints_filename}'",) if use_spc else ()),
        _sol103_eigrl_line(config),
    ]
    return write_case_control_deck(
        output_path,
        sol=103,
        title=f"{config.resolved_case_name} SOL103 structural modal analysis",
        executive_lines=config.executive_lines_sol103,
        case_control_lines=case_control_lines,
        bulk_lines=bulk_lines,
    )


def write_main_sol101(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
    surface_beam_rbe3_filename: str,
    structure_constraints_filename: str,
    pressure_filename: str,
) -> Path:
    support_case_lines = (
        [f"  SPC = {config.spc_id}"]
        if config.support_mode.lower() == "cg_spc_suport"
        else []
    )
    case_control_lines = [
        "ECHO = NONE",
        "SUBCASE 1",
        *support_case_lines,
        *config.extra_case_control_lines_sol101,
    ]
    bulk_lines = [
        _param_post_line(config),
        f"INCLUDE '{structure_filename}'",
        f"INCLUDE '{surface_beam_rbe3_filename}'",
        f"INCLUDE '{structure_constraints_filename}'",
        f"$ Pressure include retained for load-traceability: {pressure_filename}",
    ]
    return write_case_control_deck(
        output_path,
        sol=101,
        title=f"{config.resolved_case_name} SOL101 structural framework",
        executive_lines=config.executive_lines_sol101,
        case_control_lines=case_control_lines,
        bulk_lines=bulk_lines,
    )


def write_main_sol144(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
    surface_beam_trim_coupling_filename: str,
    structure_constraints_filename: str,
    aero_filename: str,
    trim_filename: str,
    pressure_filename: str,
    spline_filename: str,
) -> Path:
    sol144_support_mode = config.sol144_support_mode.lower()
    use_method_eigrl = sol144_support_mode in {"cg_spc_suport", "free_trim"}
    case_control_lines = [
        "ECHO = NONE",
        f"AECONFIG = {config.aeconfig_name}",
        f"AEUXREF = {config.aeuxref_mode}",
        "SUBCASE 1",
        f"  TRIM = {config.trim_id}",
        *((f"  SPC = {config.spc_id}",) if sol144_support_mode == "cg_spc_suport" else ()),
        *((f"  METHOD = {config.eigrl_id}",) if use_method_eigrl else ()),
        *((
            f"  SUPORT1 = {config.suport1_id}",
        ) if sol144_support_mode == "free_trim" else ()),
        *_filtered_sol144_extra_case_control_lines(config),
    ]
    bulk_lines = [
        _param_post_line(config),
        f"{'PARAM':<8}{'K6ROT':<8}{100.0:>8.1f}",
        f"{'PARAM':<8}{'BAILOUT':<8}{-1:>8}",
        "MDLPRM,MLTSPLIN,1",
        f"INCLUDE '{structure_filename}'",
        f"INCLUDE '{surface_beam_trim_coupling_filename}'",
        f"INCLUDE '{structure_constraints_filename}'",
        f"INCLUDE '{aero_filename}'",
        f"INCLUDE '{trim_filename}'",
        f"INCLUDE '{pressure_filename}'",
        f"INCLUDE '{spline_filename}'",
        *([_eigrl_line(config)] if use_method_eigrl else []),
    ]
    return write_case_control_deck(
        output_path,
        sol=144,
        title=f"{config.resolved_case_name} SOL144 aeroelastic framework",
        executive_lines=config.executive_lines_sol144,
        case_control_lines=case_control_lines,
        bulk_lines=bulk_lines,
    )


def write_main_sol144_caero(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
    surface_beam_trim_coupling_filename: str | None,
    structure_constraints_filename: str,
    caero_filename: str,
    trim_filename: str,
) -> Path:
    """Write the conventional CAERO1/CAERO2 free-flight SOL144 deck."""
    case_control_lines = [
        "ECHO = NONE",
        "SUBCASE 1",
        f"  TRIM = {config.trim_id}",
        f"  SPC = {config.spc_id}",
        f"  METHOD = {config.eigrl_id}",
        "  DISPLACEMENT(PLOT) = ALL",
        "  STRESS = ALL",
        "  FORCE = ALL",
        "  AEROF = ALL",
        "  APRES = ALL",
        "  MONITOR = ALL",
    ]
    if config.active_mass_case and config.fuselage_frame_mass_distribution == "distributed_element_nsm":
        case_control_lines.append(f"  NSM = {config.modal_nsm_set_id}")
    if config.sol144_cbaero_hybrid.get('trim_reference_method') == 'fuselage_area_mean':
        case_control_lines.remove(f"  SPC = {config.spc_id}")
    if (config.trim_control_surface == 'single_component' or
            config.sol144_cbaero_hybrid.get('trim_reference_method') == 'fuselage_area_mean'):
        case_control_lines.append(f"  MPC = {config.spc_id}")
    case_control_lines.extend(config.extra_case_control_lines_sol144)
    bulk_lines = [
        _param_post_line(config),
        _eigrl_line(config),
        f"{'PARAM':<8}{'K6ROT':<8}{100.0:>8.1f}",
        "MDLPRM,MLTSPLIN,1",
        f"INCLUDE '{structure_filename}'",
        *([f"INCLUDE '{surface_beam_trim_coupling_filename}'"] if surface_beam_trim_coupling_filename else []),
        f"INCLUDE '{structure_constraints_filename}'",
        f"INCLUDE '{caero_filename}'",
        f"INCLUDE '{trim_filename}'",
    ]
    for name in ('AESMETH', 'AESTOL', 'AESMAXIT'):
        value = getattr(config, 'sol144_' + name.lower())
        if value is not None:
            bulk_lines.insert(3, f'PARAM,{name},{value}')
    executive_lines = list(config.executive_lines_sol144)
    if config.sol144_iter_parameter_override:
        # MSC 2024.1 AEFBS declares these as local N parameters, ignoring PARAM.
        # Override only iteration controls in this job, never the solver installation.
        executive_lines.extend([
            'COMPILE AEFBS SOUIN=MSCSOU NOLIST',
            "ALTER 'PARAML.*NZWDSP'",
            f'AESMAXIT={config.sol144_aesmaxit} $',
            f'AESTOL={config.sol144_aestol:.12E} $',
            "MESSAGE //'MA37 ITER SETTINGS: MAXIT'/AESMAXIT/' TOL'/AESTOL $",
            'ENDALTER',
        ])
    if config.sol144_iter_parameter_override or (
            config.sol144_aesmeth == 'ITER' and config.sol144_aestol is not None and config.sol144_aestol <= 1e-9):
        if 'DIAG 50' not in executive_lines:
            executive_lines.append('DIAG 50')
    return write_case_control_deck(
        output_path,
        sol=144,
        title=f"{config.resolved_case_name} CAERO static aeroelastic trim",
        executive_lines=executive_lines,
        case_control_lines=case_control_lines,
        bulk_lines=bulk_lines,
    )


def write_main_gui(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
) -> Path:
    """Write geometry-only deck for loading SOL144 OP2 results in pyNastranGUI."""

    return write_case_control_deck(
        output_path,
        sol=101,
        title=f"{config.resolved_case_name} pyNastranGUI result-display geometry",
        executive_lines=[],
        case_control_lines=["ECHO = NONE"],
        bulk_lines=[f"INCLUDE '{structure_filename}'"],
    )
