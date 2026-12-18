"""Central configuration and physical conventions for Chapter 4 static aeroelasticity."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("E:/Project/PanxDissertation/AeroCtrlStruc")
MODEL_DESIGN_ROOT = Path("E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation")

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
SCULPTOR_EXE = Path("D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe")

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

# Adopted fixed body geometry x_g* (mm) and Scheme A [7, 7, 7, 5] mm baseline mass constants
X_G_STAR_MM = (-529.24131169119721, 11.284173238220649, -299.65946205268762)
RAW_BDF_THICKNESS_MM = (7.0, 7.0, 7.0, 5.0)
BASELINE_THICKNESS_MM = RAW_BDF_THICKNESS_MM
BARE_MASS_BASE_KG = 31665.30723232659
BARE_MASS_RAW_BDF_KG = BARE_MASS_BASE_KG
MASS_NS_KG = 4000.0
X_NS_DOE_REF_M = 8.55
X_NS_REF_M = 8.55
X_NS_BOUNDS_M = (6.0, 11.5)
MORPH_KEYS = ("m_wing_SF_deg", "m_wing_TW_deg", "m_wing_HL")
MORPH_BOUNDS = ((-40.0, 40.0), (-15.0, 15.0), (0.0, 2500.0))

# Reference material (room-temp aluminum alloy) and thermal reduction
E0_PA = 70.0e9
NU_MAT = 0.33
RHO_MAT = 2700.0
SIGMA_YIELD_RT_PA = 350.0e6
SAFETY_FACTOR = 1.5
MANEUVER_LOAD_FACTOR = 2.5

# 4D lifting-surface PSHELL physical thickness scaling factors x_s = [wi, wo, tail, wr] relative to Scheme A [7, 7, 7, 5] mm
@dataclass(frozen=True)
class SizingGroup:
    key: str
    label_cn: str
    pids: tuple[int, ...]
    baseline_t_m: float
    raw_bdf_t_m: float
    lower: float
    upper: float
    doe_phys_lo_mm: float
    doe_phys_hi_mm: float

    @property
    def raw_scale_at_baseline(self) -> float:
        return self.baseline_t_m / self.raw_bdf_t_m


SIZING_GROUPS: tuple[SizingGroup, ...] = (
    SizingGroup("wi", "内翼固定段蒙皮", (6, 10), .007, .007, .5, 1.5, 3.5, 10.5),
    SizingGroup("wo", "外翼变构段蒙皮", (4, 8), .007, .007, .5, 1.5, 3.5, 10.5),
    SizingGroup("tail", "尾翼蒙皮", (5, 9), .007, .007, .5, 1.5, 3.5, 10.5),
    SizingGroup("wr", "主翼内部梁腹板与肋板", (13000009, 13000010), .005, .005, .5, 1.5, 2.5, 7.5),
)
SIZING_KEYS = tuple(g.key for g in SIZING_GROUPS)
SIZING_PID_TO_GROUP = {pid: g.key for g in SIZING_GROUPS for pid in g.pids}
SIZING_BOUNDS = tuple((g.lower, g.upper) for g in SIZING_GROUPS)
RAW_SCALE_FOR_BASELINE = {g.key: g.raw_scale_at_baseline for g in SIZING_GROUPS}
DOE_PHYS_THICKNESS_BOUNDS_MM = tuple((g.doe_phys_lo_mm, g.doe_phys_hi_mm) for g in SIZING_GROUPS)
GROUP_BASE_MASS_KG = {
    "wi": 1803.4951947425518,
    "wo": 977.7046815582487,
    "tail": 313.8892635673989,
    "wr": 518.0964609933792,
}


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


@dataclass(frozen=True)
class FlightCondition:
    index: int
    name: str
    mach: float
    height_km: float
    n_z: float
    e_ratio: float
    aero_method: str  # "dlm", "zona51", or "piston"
    sm_min: float
    alpha_ref_deg: float
    rho_kg_m3: float
    sound_speed_m_s: float

    @property
    def speed_m_s(self) -> float:
        return self.mach * self.sound_speed_m_s

    @property
    def q_pa(self) -> float:
        return 0.5 * self.rho_kg_m3 * self.speed_m_s ** 2

    @property
    def e_pa(self) -> float:
        return E0_PA * self.e_ratio

    @property
    def sigma_allow_pa(self) -> float:
        return (SIGMA_YIELD_RT_PA / SAFETY_FACTOR) * self.e_ratio


# Atmosphere matches the RT Fluent manifest; alpha is the shape-0 CBAERO reference.
FLIGHT_CONDITIONS: tuple[FlightCondition, ...] = (
    FlightCondition(0, "Ma0p6", 0.6, 5.0, 1.00, 1.0, "dlm", -0.15, 4.540418788791342, 0.7361155473991516, 320.5293944425378),
    FlightCondition(1, "Ma1p4", 1.4, 13.0, 1.00, 1.0, "zona51", 0.02, 3.3956515282882553, 0.2654829319102694, 295.0694935090715),
    FlightCondition(2, "Ma4p0", 4.0, 29.0, 1.00, 0.8, "zona51", 0.02, 11.994155847358527, 0.021041955420462832, 301.13596955810505),
    FlightCondition(3, "Ma8p0", 8.0, 44.0, 0.89, 0.5, "piston", 0.02, 21.299964945170572, 0.0021644194425935108, 324.640510750738),
    FlightCondition(4, "Ma12p0", 12.0, 52.0, 0.75, 0.5, "piston", 0.00, 21.911475324978525, 0.0007668626357377703, 328.0883352411359),
)

# Static aeroelastic & closed-loop constraints
CONSTRAINTS: dict[str, Any] = {
    "mass_struct_max_kg": BARE_MASS_BASE_KG,
    "eta_de_min": 0.60,
    "eta_da_min": 0.60,
    "eta_dr_min": 0.60,
    "tip_deflection_ratio_max": 0.05,
    "tip_twist_deg_max": 2.5,
    "q_div_ratio_min": 1.44,
    "elevator_trim_max_deg": 20.0,
    "ld_ratio_min": 0.95,
    "cn_beta_dyn_min": 1e-10,
    "lcdp_min_low_mach": 1e-10,
    "gm_min_db": 6.0,
    "pm_min_deg": 45.0,
    "elevator_peak_max_deg": 40.0,
    "aileron_peak_max_deg": 20.0,
    "rudder_peak_max_deg": 30.0,
    "rate_peak_max_deg_s": 60.0,
}

# Modal & CAERO solver settings
SOL103_NUM_MODES = 36  # 6 rigid + 30 elastic modes
ELASTIC_MODES_KEEP = 24  # 24 elastic modes for static completeness
CAERO_SUBDIVISION_DEFAULT = 3  # Grid-verified against subdivision=4 (max diff 1.30% < 5%)
EPOINT_IDS = (99000001, 99000002, 99000003)

REMOTE_SERVER: dict[str, Any] = {
    "host": os.environ.get("MA37B_HOST_6002", "10.181.116.53"),
    "port": int(os.environ.get("MA37B_PORT_6002", "6002")),
    "username": os.environ.get("MA37B_USER_6002") or os.environ.get("MA37B_SSH_USER") or "panx",
    "remote_root": "/home/panx/Documents/MA37B_RT_Ch4_Static_Aeroelastic",
    "remote_scratch_root": "/tmp/panx_ch4_rt_scratch",
    "nastran_bin": "/opt/MSC.Software/MSC_Nastran/2024.2/bin/nast20242",
    "python_bin": "/opt/anaconda3/bin/python",
    "max_total_threads": 72,
    "max_licenses": 32,
    "smp_per_job": 1,
    "max_workers": 24,
    "memory_per_job": "10gb",
    "timeout_seconds": 1800,
    "local_paramiko_python": "D:/anaconda3/python.exe",
}


def get_ssh_password() -> str:
    """MA37B_SSH_PASSWORD takes precedence over CH4_SSH_PASSWORD; never persist secrets."""
    password = os.environ.get("MA37B_SSH_PASSWORD") or os.environ.get("CH4_SSH_PASSWORD")
    if not password:
        raise RuntimeError("Set MA37B_SSH_PASSWORD (or CH4_SSH_PASSWORD) before remote execution.")
    return password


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
