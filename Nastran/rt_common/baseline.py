"""Single source of truth for MA37B_RT frozen baseline constants and tool paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
class ThermalProfile:
    name: str
    material: str
    description: str
    e_ratios: tuple[float, ...]
    sigma_ratios: tuple[float, ...]
    temperature_c: tuple[float, ...]


THERMAL_PROFILE_DEFAULT_CH4_V2 = "T177_2024T3"
THERMAL_PROFILE_LEGACY = "LEGACY_RE05"

THERMAL_PROFILES: dict[str, ThermalProfile] = {
    "T177_2024T3": ThermalProfile(
        name="T177_2024T3",
        material="2024-T3",
        description="2024-T3 @ 177C (350F) MMPDS short-term retention (Ma=0.6/1.4 RT; Ma=4/8/12 177C)",
        e_ratios=(1.00, 1.00, 0.85, 0.85, 0.85),
        sigma_ratios=(1.00, 1.00, 0.85, 0.85, 0.85),
        temperature_c=(20.0, 20.0, 177.0, 177.0, 177.0),
    ),
    "ALL_MACH_T177": ThermalProfile(
        name="ALL_MACH_T177",
        material="2024-T3",
        description="2024-T3 @ 177C (350F) all-Mach thermal-soak sensitivity",
        e_ratios=(0.85, 0.85, 0.85, 0.85, 0.85),
        sigma_ratios=(0.85, 0.85, 0.85, 0.85, 0.85),
        temperature_c=(177.0, 177.0, 177.0, 177.0, 177.0),
    ),
    "LEGACY_RE05": ThermalProfile(
        name="LEGACY_RE05",
        material="2024-T3_legacy_envelope",
        description="Legacy Ch4/Ch5 thermal envelope (r_E = r_sigma = [1.0, 1.0, 0.8, 0.5, 0.5])",
        e_ratios=(1.00, 1.00, 0.80, 0.50, 0.50),
        sigma_ratios=(1.00, 1.00, 0.80, 0.50, 0.50),
        temperature_c=(20.0, 20.0, 177.0, 260.0, 260.0),
    ),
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
    sigma_ratio: float | None = None

    def __post_init__(self) -> None:
        e_val = float(self.e_ratio)
        s_val = e_val if self.sigma_ratio is None else float(self.sigma_ratio)
        if e_val <= 0.0:
            raise ValueError(f"e_ratio must be positive, got {self.e_ratio!r}")
        if s_val <= 0.0:
            raise ValueError(f"sigma_ratio must be positive, got {self.sigma_ratio!r}")
        object.__setattr__(self, "e_ratio", e_val)
        object.__setattr__(self, "sigma_ratio", s_val)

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
    def e_gpa(self) -> float:
        return self.e_pa / 1.0e9

    @property
    def sigma_allow_pa(self) -> float:
        return (SIGMA_YIELD_RT_PA / SAFETY_FACTOR) * float(self.sigma_ratio)

    @property
    def sigma_allow_mpa(self) -> float:
        return self.sigma_allow_pa / 1.0e6


# Atmosphere matches the RT Fluent manifest; alpha is the shape-0 CBAERO reference.
_BASE_FLIGHT_POINTS: tuple[tuple[Any, ...], ...] = (
    (0, "Ma0p6", 0.6, 5.0, 1.00, "dlm", -0.15, 4.540418788791342, 0.7361155473991516, 320.5293944425378),
    (1, "Ma1p4", 1.4, 13.0, 1.00, "zona51", 0.02, 3.3956515282882553, 0.2654829319102694, 295.0694935090715),
    (2, "Ma4p0", 4.0, 29.0, 1.00, "zona51", 0.02, 11.994155847358527, 0.021041955420462832, 301.13596955810505),
    (3, "Ma8p0", 8.0, 44.0, 0.89, "piston", 0.02, 21.299964945170572, 0.0021644194425935108, 324.640510750738),
    (4, "Ma12p0", 12.0, 52.0, 0.75, "piston", 0.00, 21.911475324978525, 0.0007668626357377703, 328.0883352411359),
)


def get_thermal_profile(profile: str = THERMAL_PROFILE_DEFAULT_CH4_V2) -> ThermalProfile:
    """Look up a named thermal material retention profile."""
    key = str(profile).strip()
    if key not in THERMAL_PROFILES:
        valid = ", ".join(sorted(THERMAL_PROFILES))
        raise ValueError(f"Unknown thermal profile {profile!r}; expected one of: {valid}")
    return THERMAL_PROFILES[key]


def get_flight_conditions(
    profile: str = THERMAL_PROFILE_DEFAULT_CH4_V2,
    *,
    e_ratios: Sequence[float] | None = None,
    sigma_ratios: Sequence[float] | None = None,
) -> tuple[FlightCondition, ...]:
    """Build the 5-Mach FlightCondition tuple for a thermal profile with optional decoupled overrides."""
    spec = get_thermal_profile(profile)
    n = len(_BASE_FLIGHT_POINTS)
    er = tuple(float(v) for v in (spec.e_ratios if e_ratios is None else e_ratios))
    sr = tuple(float(v) for v in (spec.sigma_ratios if sigma_ratios is None else sigma_ratios))
    if len(er) != n or len(sr) != n:
        raise ValueError(f"e_ratios ({len(er)}) and sigma_ratios ({len(sr)}) must each have length {n}.")
    return tuple(
        FlightCondition(
            index=idx,
            name=name,
            mach=mach,
            height_km=height_km,
            n_z=n_z,
            e_ratio=er[i],
            aero_method=aero_method,
            sm_min=sm_min,
            alpha_ref_deg=alpha_ref_deg,
            rho_kg_m3=rho_kg_m3,
            sound_speed_m_s=sound_speed_m_s,
            sigma_ratio=sr[i],
        )
        for i, (idx, name, mach, height_km, n_z, aero_method, sm_min, alpha_ref_deg, rho_kg_m3, sound_speed_m_s) in enumerate(_BASE_FLIGHT_POINTS)
    )


# FLIGHT_CONDITIONS keeps LEGACY_RE05 for backward compatibility with frozen v1/Ch5 scripts;
# Ch4 v2 code uses FLIGHT_CONDITIONS_V2 or get_flight_conditions("T177_2024T3").
FLIGHT_CONDITIONS: tuple[FlightCondition, ...] = get_flight_conditions(THERMAL_PROFILE_LEGACY)
FLIGHT_CONDITIONS_LEGACY: tuple[FlightCondition, ...] = FLIGHT_CONDITIONS
FLIGHT_CONDITIONS_V2: tuple[FlightCondition, ...] = get_flight_conditions(THERMAL_PROFILE_DEFAULT_CH4_V2)
FLIGHT_CONDITIONS_ALL_MACH_T177: tuple[FlightCondition, ...] = get_flight_conditions("ALL_MACH_T177")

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
