"""Single source of truth for MA37B_RT frozen baseline constants and tool paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Current worktree root (for local outputs and in-repo code).
REPO_ROOT = Path(__file__).resolve().parents[2]
# Upstream frozen-data root: defaults to REPO_ROOT when frozen Ch3 handoffs exist locally,
# otherwise falls back to MA37B_MAIN_REPO_ROOT or the primary checkout path (for isolated worktrees).
_HAS_LOCAL_FROZEN_HANDOFFS = (
    (REPO_ROOT / "output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json").is_file()
    and (REPO_ROOT / "output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json").is_file()
)
_DEFAULT_MAIN_REPO = REPO_ROOT if _HAS_LOCAL_FROZEN_HANDOFFS else Path("E:/Project/PanxDissertation/AeroCtrlStruc")
MAIN_REPO_ROOT = Path(os.environ.get("MA37B_MAIN_REPO_ROOT") or _DEFAULT_MAIN_REPO)
MODEL_DESIGN_ROOT = Path(
    os.environ.get("MA37B_MODEL_DESIGN_ROOT")
    or "E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation"
)
SCULPTOR_EXE = Path(
    os.environ.get("MA37B_SCULPTOR_EXE")
    or "D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe"
)

# Adopted fixed body geometry x_g* (mm) and Scheme A [7, 7, 7, 5] mm baseline mass constants.
X_G_STAR_MM = (-529.24131169119721, 11.284173238220649, -299.65946205268762)
RAW_BDF_THICKNESS_MM = (7.0, 7.0, 7.0, 5.0)
BARE_MASS_BASE_KG = 31665.30723232659
MASS_NS_KG = 4000.0
X_NS_REF_M = 8.55
X_NS_BOUNDS_M = (6.0, 11.5)
MORPH_KEYS = ("m_wing_SF_deg", "m_wing_TW_deg", "m_wing_HL")
MORPH_BOUNDS = ((-40.0, 40.0), (-15.0, 15.0), (0.0, 2500.0))

# Reference material (room-temp aluminum alloy) and maneuver load constants.
E0_PA = 70.0e9
NU_MAT = 0.33
RHO_MAT = 2700.0
SIGMA_YIELD_RT_PA = 350.0e6
SAFETY_FACTOR = 1.5
MANEUVER_LOAD_FACTOR = 2.5

# Chapter 5 locked D3_04 hardware.
CH5_LOCKED_X_S = (1.0543, 0.5186, 1.0091, 1.5)
CH5_LOCKED_X_W_M = 8.457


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

GROUP_BASE_MASS_KG: dict[str, float] = {
    "wi": 1803.4951947425518,
    "wo": 977.7046815582487,
    "tail": 313.8892635673989,
    "wr": 518.0964609933792,
}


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
