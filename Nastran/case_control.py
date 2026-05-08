from __future__ import annotations

from pathlib import Path

from config import ProjectConfig
from Nastran.pynastran_adapter import write_case_control_deck


def write_main_sol101(
    config: ProjectConfig,
    output_path: str | Path,
    structure_filename: str,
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
        f"INCLUDE '{structure_filename}'",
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
    aero_filename: str,
    trim_filename: str,
    pressure_filename: str,
    spline_filename: str,
) -> Path:
    case_control_lines = [
        f"  AECONFIG = {config.aeconfig_name}",
        f"  TRIM = {config.trim_id}",
        f"  AEUXREF = {config.aeuxref_mode}",
        *((f"  SPC = {config.spc_id}",) if config.support_mode.lower() == "cg_spc_suport" else ()),
        *((
            f"  SUPORT1 = {config.suport1_id}",
            f"  METHOD = {config.eigrl_id}",
        ) if config.support_mode.lower() == "free_trim" else ()),
        *config.extra_case_control_lines_sol144,
    ]
    bulk_lines = [
        f"INCLUDE '{structure_filename}'",
        f"INCLUDE '{aero_filename}'",
        f"INCLUDE '{trim_filename}'",
        f"INCLUDE '{pressure_filename}'",
        f"INCLUDE '{spline_filename}'",
    ]
    return write_case_control_deck(
        output_path,
        sol=144,
        title=f"{config.resolved_case_name} SOL144 aeroelastic framework",
        executive_lines=config.executive_lines_sol144,
        case_control_lines=case_control_lines,
        bulk_lines=bulk_lines,
    )
