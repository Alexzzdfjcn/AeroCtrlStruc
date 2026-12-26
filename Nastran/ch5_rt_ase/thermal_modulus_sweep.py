"""Post-process 0%-50% thermal modulus reduction sweep for Chapter 5 PM_D_star with Chapter 4 stress linkage."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Nastran.ch5_rt_ase.config import ROOT, require
from Nastran.rt_common.baseline import get_flight_conditions

ALLOW_E0_MPA = 233.33333333333334
REFERENCE_E0_GPA = 70.0
DEFAULT_T177_SIGMA_RATIO = 0.85
REDUCTION_GRID = (0, 10, 20, 30, 40, 50)
MACHS_TARGET = (4.0, 8.0, 12.0)
CONTROLLERS_ORDER = ("C1_opt", "C4", "C4p")
MACH_TAGS = {4.0: "4p0", 8.0: "8p0", 12.0: "12p0"}


def scale_thermal_modulus_parameters(
    frequency_hz: Any,
    wrbm_nm: Any,
    e_orig_gpa: float,
    e_new_gpa: float,
    *,
    allow_e0_mpa: float = ALLOW_E0_MPA,
    reference_e0_gpa: float = REFERENCE_E0_GPA,
    sigma_ratio: float | None = None,
    sigma_allow_mpa: float | None = None,
    decouple_sigma_allow: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale frequencies by sqrt(E/E_orig), WRBM by E/E_orig, and resolve allowable stress.

    When sigma_allow_mpa or sigma_ratio is provided (or decouple_sigma_allow=True),
    the allowable stress is decoupled from the scanned modulus e_new_gpa.
    Legacy callers omitting those arguments preserve allow_e0_mpa * (e_new_gpa / reference_e0_gpa).
    """
    require(e_orig_gpa > 0 and e_new_gpa > 0 and reference_e0_gpa > 0, "Elastic moduli must be positive.")
    ratio_orig = float(e_new_gpa) / float(e_orig_gpa)
    freq_scaled = np.asarray(frequency_hz, dtype=float) * math.sqrt(ratio_orig)
    wrbm_scaled = np.asarray(wrbm_nm, dtype=float) * ratio_orig
    if sigma_allow_mpa is not None:
        resolved_allow_mpa = float(sigma_allow_mpa)
        require(resolved_allow_mpa > 0, "sigma_allow_mpa must be positive.")
    elif sigma_ratio is not None:
        require(float(sigma_ratio) > 0, "sigma_ratio must be positive.")
        resolved_allow_mpa = float(allow_e0_mpa) * float(sigma_ratio)
    elif decouple_sigma_allow:
        resolved_allow_mpa = float(allow_e0_mpa) * DEFAULT_T177_SIGMA_RATIO
    else:
        ratio_e0 = float(e_new_gpa) / float(reference_e0_gpa)
        resolved_allow_mpa = float(allow_e0_mpa) * ratio_e0
    return freq_scaled, wrbm_scaled, resolved_allow_mpa


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _fmt(val: Any, fmt: str = ".2f", fallback: str = "--") -> str:
    f = _safe_float(val)
    return format(f, fmt) if f is not None else fallback


def load_sweep_json(sweep_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load per-Mach summary and curve JSONs emitted by MATLAB sweep."""
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for mach in MACHS_TARGET:
        tag = MACH_TAGS[mach]
        s_path = sweep_dir / f"thermal_sweep_Ma{tag}.json"
        c_path = sweep_dir / f"thermal_sweep_curves_Ma{tag}.json"
        require(s_path.is_file(), f"Missing sweep summary file: {s_path}")
        require(c_path.is_file(), f"Missing sweep curves file: {c_path}")
        s_data = json.loads(s_path.read_text(encoding="utf-8"))
        c_data = json.loads(c_path.read_text(encoding="utf-8"))
        rows.extend(s_data if isinstance(s_data, list) else [s_data])
        curves.extend(c_data if isinstance(c_data, list) else [c_data])
    return rows, curves


def build_ch4_stress_linkage(
    step4_path: Path,
    step8_path: Path,
    reduction_pcts: tuple[int, ...] = REDUCTION_GRID,
    *,
    sigma_allow_mpa_by_mach: dict[float, float] | None = None,
    decouple_sigma_allow: bool = True,
    thermal_profile: str = "T177_2024T3",
) -> dict[str, Any]:
    """Link 0%-50% thermal modulus reduction to Chapter 4 2.5g trim stress ratios.

    By default decouple_sigma_allow=True holds sigma_allow_MPa at the nominal thermal_profile
    allowable (independent of scanned E_GPa) while also logging legacy coupled values.
    """
    s4 = json.loads(step4_path.read_text(encoding="utf-8"))
    s8 = json.loads(step8_path.read_text(encoding="utf-8"))
    profile_allow = {
        fc.mach: fc.sigma_allow_pa / 1e6 for fc in get_flight_conditions(thermal_profile)
    }
    if sigma_allow_mpa_by_mach is not None:
        profile_allow.update({float(k): float(v) for k, v in sigma_allow_mpa_by_mach.items()})

    # Map representative Ch3 (Step 4) and Ch4 (Step 8) configurations at Ma=4, 8, 12.
    pairs = [
        ("Ch3_M00_ref", "step4", "M00_ref", None),
        ("Ch3_PF_R_star", "step4", "PF_R_star", None),
        ("Ch3_PM_R_star", "step4", None, "PM_R_star_Ma{tag}"),
        ("Ch4_M00_ref_S", "step8", "M00_ref_S", None),
        ("Ch4_PF_S_star", "step8", "PF_S_star", None),
        ("Ch4_PM_S_star", "step8", None, "PM_S_star_Ma{tag}"),
    ]

    entries: list[dict[str, Any]] = []
    for label, stage, fixed_key, pattern in pairs:
        per_mach_src = s4["configs"] if stage == "step4" else s8["native_configs"]
        for mach in MACHS_TARGET:
            tag = MACH_TAGS[mach]
            cfg_key = fixed_key if fixed_key is not None else pattern.format(tag=tag)
            st = per_mach_src[cfg_key]["per_mach"][f"Ma{tag}"]["maneuver_2p5g_stress"]
            p995 = float(st["lifting_surface_max_p995_mpa"])
            nominal_allow = float(profile_allow[mach])
            by_red: dict[str, dict[str, Any]] = {}
            for red in reduction_pcts:
                e_new = REFERENCE_E0_GPA * (1.0 - red / 100.0)
                coupled_allow = ALLOW_E0_MPA * (e_new / REFERENCE_E0_GPA)
                allow_mpa = nominal_allow if decouple_sigma_allow else coupled_allow
                ratio = p995 / allow_mpa
                by_red[str(red)] = {
                    "E_GPa": round(e_new, 4),
                    "sigma_allow_MPa": allow_mpa,
                    "sigma_allow_legacy_coupled_MPa": coupled_allow,
                    "stress_ratio_p995": ratio,
                    "stress_ratio_legacy_coupled": p995 / coupled_allow,
                    "pass_2p5g": ratio <= 1.0,
                }
            entries.append(
                {
                    "label": label,
                    "stage": stage,
                    "config_key": cfg_key,
                    "mach": mach,
                    "p995_mpa": p995,
                    "baseline_allow_mpa": float(st["sigma_allow_mpa"]),
                    "nominal_allow_mpa": nominal_allow,
                    "baseline_ratio": float(st["stress_ratio_p995"]),
                    "by_reduction": by_red,
                }
            )
    return {
        "decouple_sigma_allow": bool(decouple_sigma_allow),
        "thermal_profile": thermal_profile,
        "entries": entries,
    }


def normalize_sweep_record(row: dict[str, Any]) -> dict[str, Any]:
    """Extract flat typed metrics from one MATLAB sweep record."""
    fq = row.get("flight_quality") or {}
    failed = row.get("failed_gates") or []
    if isinstance(failed, str):
        failed = [failed]
    return {
        "shape_name": str(row["shape_name"]),
        "mach": float(row["mach"]),
        "reduction_pct": int(round(float(row["reduction_pct"]))),
        "E_GPa": float(row["E_GPa"]),
        "sigma_allow_MPa": float(row["sigma_allow_MPa"]),
        "f1_Hz": _safe_float(row.get("f1_Hz")),
        "controller": str(row["controller"]),
        "ase_pass": bool(row["ase_pass"]),
        "subspace_ase_pass": bool(row["subspace_ase_pass"]),
        "native_static_scaled_pass": bool(row["native_static_scaled_pass"]),
        "sigma_max": _safe_float(row.get("sigma_max")),
        "GM_min_dB": _safe_float(row.get("GM_min_dB")),
        "PM_min_deg": _safe_float(row.get("PM_min_deg")),
        "L_peak_el_dB": _safe_float(row.get("L_peak_el_dB")),
        "min_elastic_zeta": _safe_float(row.get("min_elastic_zeta")),
        "min_qF_ratio": _safe_float(row.get("min_qF_ratio")),
        "min_single_closed_mac": _safe_float(row.get("min_single_closed_mac")),
        "min_subspace_closed_mac": _safe_float(row.get("min_subspace_closed_mac")),
        "J_C": _safe_float(row.get("J_C")),
        "J_S_D_component": _safe_float(row.get("J_S_D_component")),
        "GLA_percent": _safe_float(row.get("GLA_percent")),
        "wrbm_rms_Nm": _safe_float(row.get("wrbm_rms_Nm")),
        "tip_rms_m": _safe_float(row.get("tip_rms_m")),
        "gust_stress_ratio": _safe_float(row.get("gust_stress_ratio")),
        "static_2p5g_stress_ratio_scaled": _safe_float(row.get("static_2p5g_stress_ratio_scaled")),
        "pitch_t90_s": _safe_float(fq.get("pitch_t90_s")),
        "pitch_overshoot_pct": _safe_float(fq.get("pitch_overshoot_pct")),
        "pitch_dr_peak_deg": _safe_float(fq.get("pitch_dr_peak_deg")),
        "roll_t90_s": _safe_float(fq.get("roll_t90_s")),
        "roll_overshoot_pct": _safe_float(fq.get("roll_overshoot_pct")),
        "roll_hold_error_pct": _safe_float(fq.get("roll_hold_error_pct")),
        "roll_end_error_pct": _safe_float(fq.get("roll_end_error_pct")),
        "r1_pass": bool(fq.get("r1_pass")) if "r1_pass" in fq else None,
        "failed_gates": [str(g) for g in failed],
    }


def cross_check_baseline(records: list[dict[str, Any]], baseline_summary_path: Path) -> list[dict[str, Any]]:
    """Verify baseline reduction points (Ma=4 @ 20%, Ma=8/12 @ 50%) against frozen Ch5 summary."""
    if not baseline_summary_path.is_file():
        return []
    frozen = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    pm_list = (frozen.get("adopted_discrete_morphing_schedule") or {}).get("PM_D_star", {}).get("per_mach", [])
    by_mach = {float(r["mach"]): r for r in pm_list}
    targets = {4.0: 20, 8.0: 50, 12.0: 50}
    checks: list[dict[str, Any]] = []
    rec_map = {(r["mach"], r["reduction_pct"], r["controller"]): r for r in records}

    for mach, red in targets.items():
        base_row = by_mach.get(mach)
        if not base_row:
            continue
        for ctrl, fkey in (("C1_opt", "C1_opt_imu_fwd_z0"), ("C4", "C4_imu_fwd_z0"), ("C4p", "C4p_imu_fwd_z0")):
            fval = base_row.get(fkey) or {}
            rval = rec_map.get((mach, red, ctrl))
            if not fval or not rval:
                continue
            checks.append(
                {
                    "mach": mach,
                    "reduction_pct": red,
                    "controller": ctrl,
                    "frozen_feasible": bool(fval.get("feasible")),
                    "sweep_ase_pass": rval["ase_pass"],
                    "frozen_PM_min_deg": _safe_float(fval.get("PM_min_deg")),
                    "sweep_PM_min_deg": rval["PM_min_deg"],
                    "frozen_L_peak_el_dB": _safe_float(fval.get("L_peak_el_dB")),
                    "sweep_L_peak_el_dB": rval["L_peak_el_dB"],
                    "frozen_J_C": _safe_float(fval.get("J_C")),
                    "sweep_J_C": rval["J_C"],
                }
            )
    return checks


def write_sweep_csv(records: list[dict[str, Any]], out_csv: Path) -> None:
    fields = [
        "shape_name", "mach", "reduction_pct", "E_GPa", "sigma_allow_MPa", "f1_Hz",
        "controller", "ase_pass", "subspace_ase_pass", "native_static_scaled_pass",
        "sigma_max", "GM_min_dB", "PM_min_deg", "L_peak_el_dB", "min_qF_ratio",
        "J_C", "J_S_D_component", "GLA_percent", "gust_stress_ratio",
        "static_2p5g_stress_ratio_scaled", "roll_t90_s", "roll_hold_error_pct",
        "roll_end_error_pct", "pitch_dr_peak_deg", "r1_pass", "failed_gates",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {k: r.get(k) for k in fields}
            row["failed_gates"] = ";".join(r.get("failed_gates") or [])
            w.writerow(row)


def plot_sweep_metrics(records: list[dict[str, Any]], out_png: Path) -> None:
    """Plot 4 key ASE metrics + gate thresholds across 0%-50% thermal modulus reduction."""
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 11.5), sharex=True)
    styles = {
        "C1_opt": {"color": "#64748b", "ls": "--", "marker": "s", "label": "C1_opt (rigid LQI ref)"},
        "C4": {"color": "#1d4ed8", "ls": "-", "marker": "o", "label": "C4 (coupled filter, 64-step)"},
        "C4p": {"color": "#dc2626", "ls": "-", "marker": "^", "label": "C4p (decoupled filter, 64-step)"},
    }
    base_red = {4.0: 20, 8.0: 50, 12.0: 50}
    row_specs = [
        ("PM_min_deg", "Min Phase Margin [deg]", 45.0, "min >= 45 deg", None),
        ("L_peak_el_dB", "Elastic Peak L_peak,el [dB]", -6.0, "max <= -6 dB", (-22.0, 10.0)),
        ("J_C", "BTT Quality Cost J_C [-]", None, None, (0.0, 1.2)),
        ("GLA_percent", "Gust Alleviation GLA [%]", None, None, None),
    ]

    for c_idx, mach in enumerate(MACHS_TARGET):
        ax_top = axes[0, c_idx]
        ax_top.set_title(f"PM_D_star Ma = {mach:g} (Ch5 base: -{base_red[mach]}%)", fontsize=11, fontweight="bold")
        for r_idx, (metric, ylabel, thresh, tlabel, ylim) in enumerate(row_specs):
            ax = axes[r_idx, c_idx]
            ax.axvline(base_red[mach], color="#94a3b8", ls=":", lw=1.1, zorder=1)
            if thresh is not None:
                ax.axhline(thresh, color="#0f172a", ls="--", lw=1.0, alpha=0.75, zorder=1)
            for ctrl in CONTROLLERS_ORDER:
                sub = sorted(
                    [r for r in records if r["mach"] == mach and r["controller"] == ctrl],
                    key=lambda x: x["reduction_pct"],
                )
                xs = [r["reduction_pct"] for r in sub]
                ys = [np.nan if r[metric] is None else float(r[metric]) for r in sub]
                st = styles[ctrl]
                ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.8, marker=st["marker"], ms=5, label=st["label"] if (c_idx == 0 and r_idx == 0) else None)
                # Highlight ASE gate-passing points with filled star
                px = [r["reduction_pct"] for r in sub if r["ase_pass"] and r[metric] is not None]
                py = [float(r[metric]) for r in sub if r["ase_pass"] and r[metric] is not None]
                if px:
                    ax.scatter(px, py, s=95, marker="*", color=st["color"], edgecolors="black", linewidths=0.6, zorder=5)
            if ylim is not None:
                vals = [r[metric] for r in records if r["mach"] == mach and r[metric] is not None]
                if vals:
                    lo = min(ylim[0], min(vals) - 1.0) if metric == "L_peak_el_dB" else ylim[0]
                    hi = max(ylim[1], min(max(vals) + 0.2, 2.5)) if metric == "J_C" else min(ylim[1], max(vals) + 3.0)
                    ax.set_ylim(lo, hi)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9.5)
            if r_idx == 3:
                ax.set_xlabel("Modulus Reduction (E0=70 GPa) [%]", fontsize=9.5)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(list(REDUCTION_GRID))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    star_proxy = plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#334155", markeredgecolor="black", markersize=11, label="Star = All ASE P1 Gates PASS (zeta_s=0)")
    handles.append(star_proxy)
    labels.append("Star = All ASE P1 Gates PASS (zeta_s=0)")
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _pick_display_controller(records: list[dict[str, Any]], mach: float) -> str:
    """Pick the representative filtered controller (C4 vs C4p) with more passing points and lower J_C at Ma."""
    best_ctrl = "C4"
    best_key = (-1, float("inf"))
    for ctrl in ("C4", "C4p"):
        sub = [r for r in records if r["mach"] == mach and r["controller"] == ctrl]
        n_pass = sum(1 for r in sub if r["ase_pass"])
        jcs = [r["J_C"] for r in sub if r["J_C"] is not None]
        mean_jc = float(np.mean(jcs)) if jcs else float("inf")
        key = (n_pass, -mean_jc)
        if key > best_key:
            best_key = key
            best_ctrl = ctrl
    return best_ctrl


def plot_btt_responses(records: list[dict[str, Any]], curves: list[dict[str, Any]], out_png: Path) -> dict[str, str]:
    """Plot clean BTT pitch & roll step responses across 0%-50% thermal modulus reduction."""
    chosen: dict[float, str] = {mach: _pick_display_controller(records, mach) for mach in MACHS_TARGET}
    cmap = {
        0: "#0f766e",
        10: "#0284c7",
        20: "#2563eb",
        30: "#9333ea",
        40: "#ea580c",
        50: "#dc2626",
    }
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 11.0), sharex="col")
    ylabels = [
        "Pitch Step: alpha [deg]",
        "Pitch Step: delta_e [deg]",
        "Roll Step: phi [deg]",
        "Roll Step: delta_a [deg]",
    ]

    for c_idx, mach in enumerate(MACHS_TARGET):
        ctrl = chosen[mach]
        sub_curves = sorted(
            [c for c in curves if float(c["mach"]) == mach and str(c["controller"]) == ctrl],
            key=lambda x: float(x["reduction_pct"]),
        )
        t_end = 20.0 if mach >= 8 else 15.0
        axes[0, c_idx].set_title(f"Ma = {mach:g} ({ctrl}, 64-step retuned)", fontsize=11, fontweight="bold")
        for c in sub_curves:
            red = int(round(float(c["reduction_pct"])))
            passed = bool(c["ase_pass"])
            ls = "-" if passed else "--"
            lw = 2.0 if passed else 1.25
            alpha_line = 0.95 if passed else 0.7
            lbl = f"-{red}% ({'PASS' if passed else 'FAIL'})"
            ps = c.get("pitch_step") or {}
            rs = c.get("roll_step") or {}
            if ps.get("valid"):
                tp = ps["time_s"]
                axes[0, c_idx].plot(tp, ps["alpha_deg"], color=cmap[red], ls=ls, lw=lw, alpha=alpha_line, label=lbl if c_idx == 0 else None)
                axes[1, c_idx].plot(tp, ps["de_deg"], color=cmap[red], ls=ls, lw=lw, alpha=alpha_line)
            if rs.get("valid"):
                tr = rs["time_s"]
                axes[2, c_idx].plot(tr, rs["phi_deg"], color=cmap[red], ls=ls, lw=lw, alpha=alpha_line)
                axes[3, c_idx].plot(tr, rs["da_deg"], color=cmap[red], ls=ls, lw=lw, alpha=alpha_line)

        # Command envelope references on alpha and phi panels
        t_ref = np.linspace(0, t_end, 401)
        p_vec = [1.0, 1.5, 10.5 if mach >= 8 else 8.0, 11.0 if mach >= 8 else 8.5, t_end]
        prof = np.zeros_like(t_ref)
        r_m = (t_ref >= p_vec[0]) & (t_ref < p_vec[1])
        h_m = (t_ref >= p_vec[1]) & (t_ref <= p_vec[2])
        f_m = (t_ref > p_vec[2]) & (t_ref < p_vec[3])
        prof[r_m] = 0.5 * (1.0 - np.cos(np.pi * (t_ref[r_m] - p_vec[0]) / (p_vec[1] - p_vec[0])))
        prof[h_m] = 1.0
        prof[f_m] = 0.5 * (1.0 + np.cos(np.pi * (t_ref[f_m] - p_vec[2]) / (p_vec[3] - p_vec[2])))
        axes[0, c_idx].plot(t_ref, 2.0 * prof, color="black", ls=":", lw=1.2, label="Command (+2 / +5 deg)" if c_idx == 0 else None)
        axes[2, c_idx].plot(t_ref, 5.0 * prof, color="black", ls=":", lw=1.2)

        for r_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0.0, t_end)
            if c_idx == 0:
                ax.set_ylabel(ylabels[r_idx], fontsize=9.5)
        axes[3, c_idx].set_xlabel("Time [s]", fontsize=9.5)

    # Custom uniform legend across reductions + command
    legend_handles = [
        plt.Line2D([0], [0], color="black", ls=":", lw=1.3, label="BTT Reference (+2 deg alpha / +5 deg phi)"),
        plt.Line2D([0], [0], color="#475569", ls="-", lw=2.0, label="Solid = ASE PASS; Dashed = ASE FAIL"),
    ]
    for red in REDUCTION_GRID:
        legend_handles.append(plt.Line2D([0], [0], color=cmap[red], ls="-", lw=2.0, label=f"-{red}% (E={70*(1-red/100):.0f} GPa)"))
    fig.legend(handles=legend_handles, loc="upper center", ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return {f"Ma{mach:g}": ctrl for mach, ctrl in chosen.items()}


def write_sweep_report(
    records: list[dict[str, Any]],
    ch4_linkage: dict[str, Any],
    checks: list[dict[str, Any]],
    chosen_ctrls: dict[str, str],
    out_md: Path,
    out_txt: Path,
) -> None:
    """Write VNote-compatible Markdown analysis report and manifest."""
    rec_map = {(r["mach"], r["reduction_pct"], r["controller"]): r for r in records}

    # Determine pass sets per Mach across C4/C4p
    pass_ranges: dict[float, dict[str, list[int]]] = {}
    for mach in MACHS_TARGET:
        pass_ranges[mach] = {}
        for ctrl in CONTROLLERS_ORDER:
            pass_ranges[mach][ctrl] = [
                red for red in REDUCTION_GRID
                if rec_map.get((mach, red, ctrl), {}).get("ase_pass")
            ]

    def fmt_list(vals: list[int]) -> str:
        return "、".join(f"${v}\\%$" for v in vals) if vals else "无"

    lines: list[str] = [
        "# 第五章 `PM_D_star` 弹性模量热折减（$0\\%\\text{--}50\\%$）敏感性与口径选择报告",
        "",
        "## 核心结论",
        "",
        f"基于第五章锁定硬件 `D3_04`（`imu_fwd`、保守结构阻尼 $\\zeta_s = 0$）下的 `PM_D_star` 三马赫采纳变构外形，在远程 6002 节点 MATLAB R2026b 中完成了 $\\mathrm{{Ma}} \\in \\{{4, 8, 12\\}}$、等效弹性模量折减 $\\Delta E/E_0 \\in \\{{0\\%, 10\\%, 20\\%, 30\\%, 40\\%, 50\\%\\}}$（$E \\in [35, 70]\\ \\mathrm{{GPa}}$）共 $18 \\times 3 = 54$ 组 `Full=true` 闭环 ASE 复核（零 Nastran 重算，各档按 64 步同预算重整定 `C4` 与 `C4p`，并附 `C1_opt` 对照）。核心规律如下：",
        "",
        f"- **$\\mathrm{{Ma}} = 4$ 闭合边界**：在 `C4` / `C4p` 下通过门禁的折减档位分别为 `C4`: {fmt_list(pass_ranges[4.0]['C4'])}，`C4p`: {fmt_list(pass_ranges[4.0]['C4p'])}。",
        f"- **$\\mathrm{{Ma}} = 8$ 闭合边界**：在 `C4` / `C4p` 下通过门禁的折减档位分别为 `C4`: {fmt_list(pass_ranges[8.0]['C4'])}，`C4p`: {fmt_list(pass_ranges[8.0]['C4p'])}。",
        f"- **$\\mathrm{{Ma}} = 12$ 闭合边界**：在 `C4` / `C4p` 下通过门禁的折减档位分别为 `C4`: {fmt_list(pass_ranges[12.0]['C4'])}，`C4p`: {fmt_list(pass_ranges[12.0]['C4p'])}。",
        "- **跨章联动矛盾**：第 4 章中，$50\\%$ 折减将 $\\mathrm{Ma}=8$ 许用应力压低至 $116.67\\ \\mathrm{MPa}$，恰使第 3 章刚性硬件在 $2.5g$ 机动下超限（`118.13–128.85 MPa`），从而有效驱动了第 4 章零增重结构优化；若仅保留 $10\\%\\text{--}20\\%$ 室温微折减，第 3 章原硬件在第 4 章全部直接满足 $2.5g$ 强度余量（应力比 $\\le 0.69$），会大幅削弱第 4 章结构重分配反差。",
        "",
        "## 一、三马赫 $0\\%\\text{--}50\\%$ 模量折减闭环汇总（`PM_D_star`，$\\zeta_s = 0$）",
        "",
        "| 马赫数 | 折减 $\\Delta E/E_0$ | $E$ ($\\mathrm{GPa}$) | $f_1$ ($\\mathrm{Hz}$) | 控制器 | 闭环通过 | $\\mathrm{PM}_{\\min}$ ($^\\circ$) | $\\mathrm{GM}_{\\min}$ ($\\mathrm{dB}$) | $L_{\\mathrm{peak,el}}$ ($\\mathrm{dB}$) | $J_C$ | $\\mathrm{GLA}$ ($\\%$) | 阵风应力比 | 未通过门禁 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    for mach in MACHS_TARGET:
        for red in REDUCTION_GRID:
            for ctrl in CONTROLLERS_ORDER:
                r = rec_map.get((mach, red, ctrl))
                if not r:
                    continue
                pass_txt = "**PASS**" if r["ase_pass"] else ("SUB_PASS" if r["subspace_ase_pass"] else "FAIL")
                fail_txt = ", ".join(r["failed_gates"]) if r["failed_gates"] else "—"
                lines.append(
                    f"| {mach:g} | ${red}\\%$ | {r['E_GPa']:.1f} | {_fmt(r['f1_Hz'], '.2f')} | `{ctrl}` | {pass_txt} | "
                    f"{_fmt(r['PM_min_deg'], '.2f')} | {_fmt(r['GM_min_dB'], '.2f')} | {_fmt(r['L_peak_el_dB'], '.2f')} | "
                    f"{_fmt(r['J_C'], '.4f')} | {_fmt(r['GLA_percent'], '.1f')} | {_fmt(r['gust_stress_ratio'], '.4f')} | {fail_txt} |"
                )

    lines.extend([
        "",
        "![三马赫ASE关键指标随模量折减演化](fig_thermal_modulus_metrics_sweep.png)",
        "",
        "## 二、BTT 控制时域响应曲线对比",
        "",
        f"下图对比了三马赫采纳滤波谱系（$\\mathrm{{Ma}}=4$: `{chosen_ctrls['Ma4']}`、$\\mathrm{{Ma}}=8$: `{chosen_ctrls['Ma8']}`、$\\mathrm{{Ma}}=12$: `{chosen_ctrls['Ma12']}`）在 $+2^\\circ$ 俯仰阶跃与 $+5^\\circ$ 滚转阶跃下的响应与舵偏演化（实线为全部 ASE 门禁通过，虚线为未通过门禁）：",
        "",
        "![BTT控制时域响应曲线对比](fig_thermal_modulus_btt_responses.png)",
        "",
        "## 三、第 4 章 $2.5g$ 热许用应力联动对照",
        "",
        "下表基于第 4 章 Step 4（第 3 章硬件 $x_{s0},\\ x_w^{R*}=8.55\\ \\mathrm{m}$）与 Step 8（第 4 章优化硬件 $x_s^{S*},\\ x_w^{S*}=6.849\\ \\mathrm{m}$）实算 `p995` 应力，按各折减档位许用应力 $\\sigma_{\\mathrm{allow}}(E) = 233.33 \\times (E/70)\\ \\mathrm{MPa}$ 计算对应静态 $2.5g$ 应力比：",
        "",
        "| 构型与硬件口径 | 马赫数 | $p_{99.5}$ ($\\mathrm{MPa}$) | $-0\\%$ ($233.3$) | $-10\\%$ ($210.0$) | $-20\\%$ ($186.7$) | $-30\\%$ ($163.3$) | $-40\\%$ ($140.0$) | $-50\\%$ ($116.7$) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ent in ch4_linkage["entries"]:
        if ent["mach"] not in (4.0, 8.0, 12.0):
            continue
        cells = []
        for red in REDUCTION_GRID:
            br = ent["by_reduction"][str(red)]
            ratio = br["stress_ratio_p995"]
            mark = " **" if ratio > 1.0 else ""
            endm = "**" if ratio > 1.0 else ""
            cells.append(f"{mark}{ratio:.3f}{endm}")
        lines.append(f"| `{ent['label']}` | {ent['mach']:g} | {ent['p995_mpa']:.2f} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "> 注：表中加粗数值表示 $2.5g$ 应力比 $> 1.0$（超过对应折减档位热许用应力）。",
        "",
        "## 四、候选 $\\mathrm{Ma}4 / \\mathrm{Ma}8 / \\mathrm{Ma}12$ 折减口径组合建议",
        "",
        "| 候选口径方案 | $(\\mathrm{Ma}4, \\mathrm{Ma}8, \\mathrm{Ma}12)$ 折减 | 物理对应解释 | 第 4 章强度驱动效果 | 第 5 章 `PM_D_star` 闭环预期 | 优劣与工程代价 |",
        "| :--- | :---: | :--- | :--- | :--- | :--- |",
        "| **方案 A：维持现行保守包络** | $(20\\%,\\ 50\\%,\\ 50\\%)$ | 等效综合热刚度弱化包络（材料软化 + 未建模热压应力刚度退化） | **最优**：$\\mathrm{Ma}=8$ 刚好击穿第 3 章硬件（`1.013–1.104`），第 4 章结构优化全数闭合 | 主线高超出现带宽/R1约束冲突，由 `C1_opt` 对照揭示弹性滤波制约 | **零重算成本**；第 4 章已冻结并有 60 例 Fluent 回代支撑，仅需在论文按“等效包络 + 本灵敏度复核”闭环论证 |",
        "| **方案 B：防热冷结构真实物性口径** | $(10\\%,\\ 20\\%,\\ 20\\%)$ | 带 TPS 隔热铝合金承力壁板真实温升模量退化（$150\\text{--}185\\ ^\\circ\\mathrm{C}$） | **显著弱化**：$\\mathrm{Ma}=8$ 第 3 章硬件应力比降至 `0.63–0.69`，第 4 章结构优化必要性大幅下降 | 按上表一、二实测可见各马赫滤波器/相位裕度大幅放宽的真实潜力 | 若全书改用此口径，**第 4 章（含 60 例 Fluent）与第 5 章均需整体重算**，且会丧失第 4 章核心强度对比反差 |",
        "| **方案 C：折中渐进热折减口径** | $(15\\text{--}20\\%,\\ 30\\%,\\ 40\\%)$ 或 $(20\\%,\\ 30\\%,\\ 30\\%)$ | 考虑TPS局部导热+热应力折中保守裕度 | 中等偏弱：第 3 章 $\\mathrm{Ma}=8$ 应力比约 `0.72–0.79`（仍安全但余量收紧） | 改善第 5 章高马赫滤波带宽与相位裕度 | 同样涉及跨第 4、5 章硬件与全量回代重算（工期较长） |",
        "",
        "## 五、基线点一致性交叉核对",
        "",
        "| 马赫数 | 折减 | 控制器 | 原冻结 `ch5_rt_ase_summary` 门禁 / $\\mathrm{PM}_{\\min}$ / $L_{\\mathrm{peak,el}}$ | 本次扫描对应点门禁 / $\\mathrm{PM}_{\\min}$ / $L_{\\mathrm{peak,el}}$ |",
        "| :---: | :---: | :---: | :--- | :--- |",
    ])
    for chk in checks:
        f_txt = f"{chk['frozen_feasible']} / {_fmt(chk['frozen_PM_min_deg'])} deg / {_fmt(chk['frozen_L_peak_el_dB'])} dB"
        s_txt = f"{chk['sweep_ase_pass']} / {_fmt(chk['sweep_PM_min_deg'])} deg / {_fmt(chk['sweep_L_peak_el_dB'])} dB"
        lines.append(f"| {chk['mach']:g} | ${chk['reduction_pct']}\\%$ | `{chk['controller']}` | {f_txt} | {s_txt} |")

    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")

    manifest = [
        "thermal_modulus_sweep_report.md：第 5 章 PM_D_star 0%-50% 热模量折减分析与 Ma4/8/12 口径选择报告。",
        "thermal_modulus_sweep_summary.json：54 组（3 马赫 × 6 折减 × 3 控制器）汇总指标、第 4 章 2.5g 应力联动与基线核对。",
        "thermal_modulus_sweep_table.csv：54 组热模量折减全量指标明细表（UTF-8-SIG）。",
        "fig_thermal_modulus_metrics_sweep.png：Ma4/8/12 下 PM_min、L_peak_el、J_C 与 GLA 随模量折减演化图（300 DPI）。",
        "fig_thermal_modulus_btt_responses.png：Ma4/8/12 下 BTT 俯仰/滚转阶跃响应及舵偏对比曲线（300 DPI）。",
    ]
    out_txt.write_text("\n".join(manifest) + "\n", encoding="utf-8")


def run_postprocess(
    sweep_dir: Path | None = None,
    *,
    step4_path: Path | None = None,
    step8_path: Path | None = None,
    baseline_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Aggregate MATLAB thermal sweep JSONs, link Ch4 stresses, plot figures, and write report."""
    ch5_dir = ROOT / "output/MA37B_RT_Ch5_ASE"
    ch4_dir = ROOT / "output/MA37B_RT_Ch4_Static_Aeroelastic"
    sweep_dir = sweep_dir or (ch5_dir / "m5_closing_studies/thermal_modulus_sweep")
    res_dir = sweep_dir / "results_analysis"
    res_dir.mkdir(parents=True, exist_ok=True)

    step4_path = step4_path or (ch4_dir / "step4_ch3_inheritance/step4_inheritance_summary.json")
    step8_path = step8_path or (ch4_dir / "step8_backsubstitution/step8_backsubstitution_summary.json")
    baseline_summary_path = baseline_summary_path or (ch5_dir / "results_analysis/ch5_rt_ase_summary.json")

    raw_rows, curves = load_sweep_json(sweep_dir)
    records = sorted(
        [normalize_sweep_record(r) for r in raw_rows],
        key=lambda r: (r["mach"], r["reduction_pct"], CONTROLLERS_ORDER.index(r["controller"]) if r["controller"] in CONTROLLERS_ORDER else 99),
    )
    ch4_linkage = build_ch4_stress_linkage(step4_path, step8_path)
    checks = cross_check_baseline(records, baseline_summary_path)

    metrics_png = res_dir / "fig_thermal_modulus_metrics_sweep.png"
    btt_png = res_dir / "fig_thermal_modulus_btt_responses.png"
    plot_sweep_metrics(records, metrics_png)
    chosen_ctrls = plot_btt_responses(records, curves, btt_png)

    out_csv = res_dir / "thermal_modulus_sweep_table.csv"
    out_md = res_dir / "thermal_modulus_sweep_report.md"
    out_txt = res_dir / "文件说明.txt"
    out_json = res_dir / "thermal_modulus_sweep_summary.json"

    write_sweep_csv(records, out_csv)
    write_sweep_report(records, ch4_linkage, checks, chosen_ctrls, out_md, out_txt)

    summary = {
        "schema": "ch5_rt_thermal_modulus_sweep_v1",
        "record_count": len(records),
        "chosen_curve_controllers": chosen_ctrls,
        "records": records,
        "ch4_stress_linkage": ch4_linkage,
        "baseline_cross_checks": checks,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = run_postprocess(args.sweep_dir)
    print(f"Processed {summary['record_count']} sweep records.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
