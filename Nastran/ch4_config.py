"""Central configuration and physical conventions for Chapter 4 static aeroelasticity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from Nastran.rt_common.baseline import (
    BARE_MASS_BASE_KG,
    CONSTRAINTS,
    E0_PA,
    FLIGHT_CONDITIONS,
    FLIGHT_CONDITIONS_ALL_MACH_T177,
    FLIGHT_CONDITIONS_LEGACY,
    FLIGHT_CONDITIONS_V2,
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
    SCULPTOR_EXE,
    SIGMA_YIELD_RT_PA,
    SIZING_GROUPS,
    THERMAL_PROFILES,
    THERMAL_PROFILE_DEFAULT_CH4_V2,
    THERMAL_PROFILE_LEGACY,
    X_G_STAR_MM,
    X_NS_BOUNDS_M,
    X_NS_REF_M,
    FlightCondition,
    SizingGroup,
    ThermalProfile,
    get_flight_conditions,
    get_thermal_profile,
)
from Nastran.rt_common.cluster import effective_max_threads, get_node_spec, get_ssh_password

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

# Read-only Chapter 3 co-optimization outputs
CH3_COOPT_DIR = MAIN_REPO_ROOT / "output" / "MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt" / "results_analysis"
CH3_HANDOFF_JSON = CH3_COOPT_DIR / "chapter3_rt_adopted_morph_strategies.json"
CH3_STRATEGY_DETAILS_CSV = CH3_COOPT_DIR / "strategy_per_mach_details.csv"
CH3_SURROGATES_MAT = CH3_COOPT_DIR / "rtm_surrogates.mat"
CH3_RESULTS_MAT = CH3_COOPT_DIR / "chapter3_rt_coopt_results.mat"
CH3_MATLAB_COOPT_DIR = MAIN_REPO_ROOT / "matlab" / "rt_morph_coopt"
CH3_X_B_STAR_JSON = MAIN_REPO_ROOT / "output" / "MA37B_RT_Base_knee_backsubstitution" / "results_analysis" / "x_b_star_rt.json"
# Fixed Chapter 4 output roots inside this worktree.
# Legacy CH4_OUTPUT_ROOT is strictly read-only for Ch4 v2 workflows; v2 writes only to CH4_V2_OUTPUT_ROOT.
CH4_OUTPUT_ROOT = WORKTREE_ROOT / "output" / "MA37B_RT_Ch4_Static_Aeroelastic"
CH4_RESULTS_DIR = CH4_OUTPUT_ROOT / "results_analysis"
CH4_LEGACY_OUTPUT_ROOT = CH4_OUTPUT_ROOT
CH4_V2_OUTPUT_ROOT = WORKTREE_ROOT / "output" / "MA37B_RT_Ch4_Static_Aeroelastic_v2"
CH4_V2_RESULTS_DIR = CH4_V2_OUTPUT_ROOT / "results_analysis"
CH4_V2_STEP8_DIR = CH4_V2_OUTPUT_ROOT / "step8_backsubstitution"
CH4_V2_STEP9_DIR = CH4_V2_OUTPUT_ROOT / "step9_aero_backsub"
CH4_V2_STEP9_RESULTS_DIR = CH4_V2_STEP9_DIR / "results_analysis"
CH4_V2_HANDOFF_V3_JSON = CH4_V2_RESULTS_DIR / "ch4_to_ch5_rt_handoff_v3.json"
CH4_V2_STEP9_VAL_ROOT = MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_v2_Backsub_Validation"
CH4_V2_STEP9_FLUENT_ROOT = MODEL_DESIGN_ROOT / "MA37B_RT_Ch4_v2_Backsub_Fluent_60cases"
CH4_V2_STEP9_FLUENT_NODES: tuple[str, ...] = ("3389", "6002")


def ch4_output_root(profile: str = "ch4_v2") -> Path:
    """Resolve the fixed Chapter 4 local output root for a profile ('ch4_v2' or legacy 'ch4')."""
    key = str(profile).strip()
    if key in ("ch4_v2", "v2", THERMAL_PROFILE_DEFAULT_CH4_V2, "ALL_MACH_T177"):
        return CH4_V2_OUTPUT_ROOT
    if key in ("ch4", "v1", "legacy", THERMAL_PROFILE_LEGACY):
        return CH4_OUTPUT_ROOT
    raise ValueError(f"Unknown Chapter 4 output profile: {profile!r}")


def ch4_v2_output_path(path: str | Path) -> Path:
    """Resolve path and enforce strict containment inside CH4_V2_OUTPUT_ROOT (blocks legacy writes)."""
    v2_root = CH4_V2_OUTPUT_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != v2_root and v2_root not in resolved.parents:
        raise ValueError(f"Ch4 v2 output path escaped {v2_root}: {resolved}")
    return resolved


def ch4_v2_step9_output_path(path: str | Path) -> Path:
    """Resolve path and enforce strict containment inside CH4_V2_STEP9_DIR."""
    step9_root = CH4_V2_STEP9_DIR.resolve()
    resolved = Path(path).resolve()
    if resolved != step9_root and step9_root not in resolved.parents:
        raise ValueError(f"Ch4 v2 Step 9 output path escaped {step9_root}: {resolved}")
    return resolved


def ch4_v2_step9_asset_path(path: str | Path, *, kind: str = "fluent") -> Path:
    """Resolve path and enforce strict containment inside the isolated Ch4 v2 Step 9 ModelDesign root."""
    if kind == "fluent":
        asset_root = CH4_V2_STEP9_FLUENT_ROOT.resolve()
    elif kind == "validation":
        asset_root = CH4_V2_STEP9_VAL_ROOT.resolve()
    else:
        raise ValueError(f"Unsupported Ch4 v2 Step 9 asset kind: {kind!r} (expected 'fluent' or 'validation').")
    resolved = Path(path).resolve()
    if resolved != asset_root and asset_root not in resolved.parents:
        raise ValueError(f"Ch4 v2 Step 9 {kind} asset path escaped {asset_root}: {resolved}")
    return resolved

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


def get_ch4_v2_node_spec(node: str, *, path: str | Path | None = None) -> dict[str, Any]:
    """Return cluster node specification projected for the ch4_v2 remote and scratch roots."""
    spec = get_node_spec(str(node), path=path, profile="ch4_v2")
    if "remote_root" not in spec or "remote_scratch_root" not in spec:
        raise ValueError(f"Node {node!r} does not define ch4_v2 remote_roots/scratch_roots.")
    return spec


CH4_V2_REMOTE_NODES: dict[str, dict[str, Any]] = {
    node: get_ch4_v2_node_spec(node) for node in ("3389", "6002")
}


def get_ch4_v2_fluent_node_spec(node: str, *, path: str | Path | None = None) -> dict[str, Any]:
    """Return cluster node specification projected for Ch4 v2 Step 9 dual-node Fluent (3389/6002 only)."""
    key = str(node)
    if key not in CH4_V2_STEP9_FLUENT_NODES:
        raise ValueError(
            f"Unsupported Ch4 v2 Step 9 Fluent node: {node!r} (expected one of {CH4_V2_STEP9_FLUENT_NODES})."
        )
    spec = get_node_spec(key, path=path, profile="fluent_ch4_v2_step9")
    if "remote_root" not in spec or not spec.get("fluent_bin"):
        raise ValueError(f"Node {key!r} is missing fluent_ch4_v2_step9 remote_root or fluent_bin.")
    return spec


def resolve_ch4_v2_fluent_plan(
    node: str,
    *,
    available_licenses: int | None = None,
    path: str | Path | None = None,
) -> dict[str, int]:
    """Resolve authorized Fluent (workers, nproc, total_threads) within node caps (3389<=224, 6002<=68).

    On 3389, selects 4x56=224 when >=4 concurrent Fluent workers are licensed (or when available_licenses
    is omitted), and automatically falls back to 3x72=216 when licensed concurrency is capped at 3.
    """
    spec = get_ch4_v2_fluent_node_spec(node, path=path)
    key = str(node)
    max_threads = min(effective_max_threads(spec), int(spec.get("fluent_max_threads", effective_max_threads(spec))))
    if available_licenses is not None:
        if isinstance(available_licenses, bool) or not isinstance(available_licenses, int) or available_licenses <= 0:
            raise ValueError(f"available_licenses must be a positive integer for node {key}, got {available_licenses!r}.")
    if key == "3389":
        primary_w = int(spec.get("fluent_max_workers_3389", 4))
        primary_n = int(spec.get("fluent_nproc_4w", 56))
        fallback_w = int(spec.get("fluent_fallback_workers", spec.get("fluent_workers", 3)))
        fallback_n = int(spec.get("fluent_fallback_nproc", spec.get("fluent_nproc", 72)))
        if available_licenses is None or available_licenses >= primary_w:
            workers, nproc = primary_w, min(primary_n, max_threads // primary_w)
        elif available_licenses >= fallback_w:
            workers, nproc = fallback_w, min(fallback_n, max_threads // fallback_w)
        else:
            workers = available_licenses
            nproc = min(fallback_n, max_threads // workers)
    else:
        max_w = int(spec.get("fluent_max_workers", spec.get("fluent_workers", 1)))
        workers = max_w if available_licenses is None else min(max_w, available_licenses)
        nproc = min(int(spec.get("fluent_nproc", max_threads)), max_threads // workers)
    total = workers * nproc
    if workers <= 0 or nproc <= 0 or total > max_threads:
        raise ValueError(
            f"Fluent plan {workers}*{nproc}={total} exceeds authorized cap {max_threads} on node {key}."
        )
    return {"workers": workers, "nproc": nproc, "total_threads": total}


CH4_V2_STEP9_FLUENT_SPECS: dict[str, dict[str, Any]] = {
    node: get_ch4_v2_fluent_node_spec(node) for node in CH4_V2_STEP9_FLUENT_NODES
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
