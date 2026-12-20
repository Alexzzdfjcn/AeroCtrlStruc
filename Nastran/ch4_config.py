"""Central configuration and physical conventions for Chapter 4 static aeroelasticity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from Nastran.rt_common.baseline import (
    BARE_MASS_BASE_KG,
    CONSTRAINTS,
    E0_PA,
    FLIGHT_CONDITIONS,
    GROUP_BASE_MASS_KG,
    MAIN_REPO_ROOT,
    MANEUVER_LOAD_FACTOR,
    MASS_NS_KG,
    MODEL_DESIGN_ROOT,
    MORPH_BOUNDS,
    MORPH_KEYS,
    NU_MAT,
    RAW_BDF_THICKNESS_MM,
    REPO_ROOT,
    RHO_MAT,
    SAFETY_FACTOR,
    SIGMA_YIELD_RT_PA,
    SIZING_GROUPS,
    X_G_STAR_MM,
    X_NS_BOUNDS_M,
    X_NS_REF_M,
    FlightCondition,
    SizingGroup,
)
from Nastran.rt_common.cluster import get_node_spec, get_ssh_password

WORKTREE_ROOT = REPO_ROOT

# Read-only upstream assets (Chapter 3 adopted baseline & 61-config morph DOE)
BASE_KNEE_DIR = MODEL_DESIGN_ROOT / "MA37B_RT_Base_Knee_Validation" / "Zero"
BASE_KNEE_MSH = BASE_KNEE_DIR / "MA37B_RT_Base_Knee.msh"
BASE_KNEE_BDF = BASE_KNEE_DIR / "structure" / "structure.bdf"
BASE_KNEE_ROLES_CSV = BASE_KNEE_DIR / "structure" / "results_analysis" / "structural_property_roles.csv"
BASE_STRUCTURE_CONFIG = WORKTREE_ROOT / "project_config_rudder_twist_7775.json"
MORPH_DOE_61_ROOT = MODEL_DESIGN_ROOT / "MA37B_RT_Morph_DOE_61"
MORPH_DOE_61_JSON = MORPH_DOE_61_ROOT / "design_metadata.json"
MORPH_DOE_61_REF_MASS_NPZ = MORPH_DOE_61_ROOT / "results_analysis" / "reference_element_masses.npz"
MORPH_DOE_61_MASS_CSV = MORPH_DOE_61_ROOT / "results_analysis" / "structure_mass_properties.csv"
MORPH_DOE_61_CBAERO_CSV = MORPH_DOE_61_ROOT / "results_analysis" / "rt_morph_61_cbaero_model_coefficients.csv"
FLUENT_16_CSV = (
    MODEL_DESIGN_ROOT
    / "MA37B_RT_Morph_DOE_Fluent_5Mach_6states"
    / "results_analysis"
    / "MA37B_RT_Morph_DOE_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv"
)
SCULPTOR_SOURCE_DIR = MORPH_DOE_61_ROOT / "Sculptor_source"
from Nastran.rt_common.baseline import SCULPTOR_EXE  # noqa: E402,F401

# Read-only Chapter 3 co-optimization outputs
CH3_COOPT_DIR = MAIN_REPO_ROOT / "output" / "MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt" / "results_analysis"
CH3_HANDOFF_JSON = CH3_COOPT_DIR / "chapter3_rt_adopted_morph_strategies.json"
CH3_STRATEGY_DETAILS_CSV = CH3_COOPT_DIR / "strategy_per_mach_details.csv"
CH3_SURROGATES_MAT = CH3_COOPT_DIR / "rtm_surrogates.mat"
CH3_RESULTS_MAT = CH3_COOPT_DIR / "chapter3_rt_coopt_results.mat"
CH3_MATLAB_COOPT_DIR = MAIN_REPO_ROOT / "matlab" / "rt_morph_coopt"
CH3_X_B_STAR_JSON = MAIN_REPO_ROOT / "output" / "MA37B_RT_Base_knee_backsubstitution" / "results_analysis" / "x_b_star_rt.json"
# Fixed Chapter 4 output root inside this isolated worktree
CH4_OUTPUT_ROOT = WORKTREE_ROOT / "output" / "MA37B_RT_Ch4_Static_Aeroelastic"
CH4_RESULTS_DIR = CH4_OUTPUT_ROOT / "results_analysis"

# Adopted fixed body geometry x_g* (mm) and Scheme A [7, 7, 7, 5] mm baseline mass aliases
BASELINE_THICKNESS_MM = RAW_BDF_THICKNESS_MM
BARE_MASS_RAW_BDF_KG = BARE_MASS_BASE_KG
X_NS_DOE_REF_M = X_NS_REF_M

# 4D lifting-surface PSHELL sizing aliases relative to Scheme A [7, 7, 7, 5] mm
SIZING_KEYS = tuple(g.key for g in SIZING_GROUPS)
SIZING_PID_TO_GROUP = {pid: g.key for g in SIZING_GROUPS for pid in g.pids}
SIZING_BOUNDS = tuple((g.lower, g.upper) for g in SIZING_GROUPS)
RAW_SCALE_FOR_BASELINE = {g.key: g.raw_scale_at_baseline for g in SIZING_GROUPS}
DOE_PHYS_THICKNESS_BOUNDS_MM = tuple((g.doe_phys_lo_mm, g.doe_phys_hi_mm) for g in SIZING_GROUPS)


def load_ch3_x_ns_ref(default: float = X_NS_REF_M) -> float:
    """Read RT hardware mount station; fall back to the accepted Knee, then default (m)."""
    import json
    for path, key, xyz_key in ((CH3_HANDOFF_JSON, "hardware", "x_ns_basic_m"),
                               (CH3_X_B_STAR_JSON, "x_w_R_star", "basic_xyz_m")):
        try:
            return float(json.loads(path.read_text(encoding="utf-8"))[key][xyz_key][0])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return float(default)


# Modal & CAERO solver settings
SOL103_NUM_MODES = 36  # 6 rigid + 30 elastic modes
ELASTIC_MODES_KEEP = 24  # 24 elastic modes for static completeness
CAERO_SUBDIVISION_DEFAULT = 3  # Grid-verified against subdivision=4 (max diff 1.30% < 5%)
EPOINT_IDS = (99000001, 99000002, 99000003)

_NODE_6002 = get_node_spec("6002", profile="ch4")
REMOTE_SERVER: dict[str, Any] = {
    "host": _NODE_6002["host"],
    "port": int(_NODE_6002["port"]),
    "username": _NODE_6002["username"],
    "remote_root": _NODE_6002["remote_root"],
    "remote_scratch_root": _NODE_6002["remote_scratch_root"],
    "nastran_bin": _NODE_6002["nastran_bin"],
    "python_bin": _NODE_6002["python_bin"],
    "max_total_threads": int(_NODE_6002["max_total_threads"]),
    "max_licenses": int(_NODE_6002["max_licenses"]),
    "smp_per_job": int(_NODE_6002["smp_per_job"]),
    "max_workers": int(_NODE_6002.get("ch4_max_workers", _NODE_6002["max_workers"])),
    "memory_per_job": _NODE_6002["memory_per_job"],
    "timeout_seconds": int(_NODE_6002["timeout_seconds"]),
    "local_paramiko_python": _NODE_6002["local_paramiko_python"],
}


def load_ch3_strategies_with_trim() -> dict[str, Any]:
    """Merge RT adopted JSON with exact per-strategy CSV trim states (deg).

    JSON defines adopted configurations/controllers; CSV supplies alpha and all
    three trim angles. Missing/duplicate or mismatched configurations fail closed.
    """
    import csv
    import json
    import math
    data = json.loads(CH3_HANDOFF_JSON.read_text(encoding="utf-8"))
    if abs(float(data["hardware"]["bare_mass_kg"])-BARE_MASS_BASE_KG) > 1e-6:
        raise ValueError("RT Chapter 3 bare mass mismatch")
    with CH3_STRATEGY_DETAILS_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for strategy in data["strategies"].values():
        for state in strategy["per_mach"]:
            matches = [r for r in rows if r["strategy"] == strategy["strategy"] and abs(float(r["Mach"])-float(state["Mach"])) < 1e-8]
            if len(matches) != 1:
                raise ValueError("RT adopted strategy must have exactly one CSV trim state")
            row = matches[0]
            if any(abs(float(row[k])-float(state["x_m"][k])) > 1e-9 for k in MORPH_KEYS):
                raise ValueError("RT handoff/CSV morph state mismatch")
            for key in ("trim_alpha_deg", "trim_elevator_deg", "trim_aileron_deg", "trim_rudder_deg"):
                value = float(row[key])
                if not math.isfinite(value):
                    raise ValueError("Nonfinite RT trim state")
                state[key] = value
    return data
