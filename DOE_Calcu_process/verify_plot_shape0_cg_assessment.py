#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Independent Python/SciPy verification and plotting for Shape 0 CG assessment.

Reads the raw aerodynamic workbook and structural mass_properties.json directly
without calling MATLAB, recomputes every sweep row (load-balanced trim, strict
1g 6DOF trim, complex-step Jacobian poles, static/dynamic departure criteria),
verifies numerical agreement against MATLAB outputs, and exports 4 publication
quality 300-DPI figures.
"""
import argparse
import json
import sys
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "project_config_shape0_cg_assessment.json"
G0 = 9.80665
T_BASIC_TO_FRD = np.diag([-1.0, 1.0, -1.0])


def load_structure_mass(json_path: Path) -> dict:
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    c = np.asarray(raw["inertia_cg_components_kg_m2"], dtype=float)
    # pyNastran exports positive integral products (+int xy dm); tensor off-diagonals are negated
    i_basic = np.array([
        [c[0], -c[3], -c[4]],
        [-c[3], c[1], -c[5]],
        [-c[4], -c[5], c[2]],
    ], dtype=float)
    i_body = T_BASIC_TO_FRD @ i_basic @ T_BASIC_TO_FRD.T
    i_body = 0.5 * (i_body + i_body.T)
    return {
        "mass_kg": float(raw["mass_kg"]),
        "cg_basic_m": np.asarray(raw["cg_m"], dtype=float),
        "inertia_basic_kg_m2": i_basic,
        "inertia_body_kg_m2": i_body,
    }


def apply_cg_shift(aero_row: dict, struct_mass: dict, m_ns: float, xyz_ns_basic, pure_dx: float = None):
    m_s = struct_mass["mass_kg"]
    cg_s = struct_mass["cg_basic_m"]
    i_body_s = struct_mass["inertia_body_kg_m2"]

    if pure_dx is not None:
        m_tot = m_s
        cg_tot = cg_s + np.array([pure_dx, 0.0, 0.0], dtype=float)
        i_body_tot = i_body_s.copy()
    else:
        xyz_ns = np.asarray(xyz_ns_basic, dtype=float)
        m_tot = m_s + m_ns
        cg_tot = (m_s * cg_s + m_ns * xyz_ns) / m_tot
        i_basic_s = T_BASIC_TO_FRD.T @ i_body_s @ T_BASIC_TO_FRD
        d_s = cg_s - cg_tot
        d_n = xyz_ns - cg_tot
        i_basic_tot = (
            i_basic_s
            + m_s * (np.dot(d_s, d_s) * np.eye(3) - np.outer(d_s, d_s))
            + m_ns * (np.dot(d_n, d_n) * np.eye(3) - np.outer(d_n, d_n))
        )
        i_body_tot = T_BASIC_TO_FRD @ i_basic_tot @ T_BASIC_TO_FRD.T
        i_body_tot = 0.5 * (i_body_tot + i_body_tot.T)

    dx, dy, dz = cg_tot - cg_s
    cref = float(aero_row["Cref (m)"])
    bref = float(aero_row["Bref (m)"])
    shifted = dict(aero_row)
    shifted["mass (kg)"] = m_tot
    shifted["Xref_A (m)"] = cg_tot[0]
    shifted["Yref_A (m)"] = cg_tot[1]
    shifted["Zref_A (m)"] = cg_tot[2]
    shifted["Cm0"] = aero_row["Cm0"] + (dz * aero_row["CX0"] - dx * aero_row["CZ0"]) / cref
    shifted["Cm_alpha"] = aero_row["Cm_alpha"] + (dz * aero_row["CX_alpha"] - dx * aero_row["CZ_alpha"]) / cref
    shifted["Cm_delta_e"] = aero_row["Cm_delta_e"] + (dz * aero_row["CX_delta_e"] - dx * aero_row["CZ_delta_e"]) / cref
    shifted["Cl_beta"] = aero_row["Cl_beta"] + (-dz * aero_row["CY_beta"]) / bref
    shifted["Cl_delta_a"] = aero_row["Cl_delta_a"] + (-dz * aero_row["CY_delta_a"]) / bref
    shifted["Cn_beta"] = aero_row["Cn_beta"] + (dx * aero_row["CY_beta"]) / bref
    shifted["Cn_delta_a"] = aero_row["Cn_delta_a"] + (dx * aero_row["CY_delta_a"]) / bref
    return shifted, m_tot, cg_tot, i_body_tot


def solve_load_trim_and_metrics(row: dict, i_body: np.ndarray):
    a0 = float(row["alpha0 (rad)"])
    qS = float(row["q (Pa)"]) * float(row["Sref (m2)"])
    target = float(row["n_z"]) * float(row["mass (kg)"]) * G0

    def de_fn(a):
        return -(row["Cm0"] + row["Cm_alpha"] * (a - a0)) / row["Cm_delta_e"]

    def cl_fn(a):
        de = de_fn(a)
        cx = row["CX0"] + row["CX_alpha"] * (a - a0) + row["CX_delta_e"] * de
        cz = row["CZ0"] + row["CZ_alpha"] * (a - a0) + row["CZ_delta_e"] * de
        return cx * np.sin(a) - cz * np.cos(a)

    grid = np.deg2rad(np.linspace(-89.0, 89.0, 721))
    vals = [qS * cl_fn(a) / target - 1.0 for a in grid]
    roots = []
    for j in range(len(grid) - 1):
        if vals[j] * vals[j + 1] < 0:
            roots.append(brentq(lambda a: qS * cl_fn(a) / target - 1.0, grid[j], grid[j + 1], xtol=1e-13))
    a = min(roots, key=lambda x: abs(x - a0))
    de = de_fn(a)
    cx = row["CX0"] + row["CX_alpha"] * (a - a0) + row["CX_delta_e"] * de
    cz = row["CZ0"] + row["CZ_alpha"] * (a - a0) + row["CZ_delta_e"] * de
    cl = cx * np.sin(a) - cz * np.cos(a)
    cd = -cx * np.cos(a) - cz * np.sin(a)
    cla = row["CX_alpha"] * np.sin(a) + cx * np.cos(a) - row["CZ_alpha"] * np.cos(a) + cz * np.sin(a)
    sm_pct = -row["Cm_alpha"] / cla * 100.0
    lcdp = row["Cn_beta"] - row["Cl_beta"] * (row["Cn_delta_a"] / row["Cl_delta_a"])
    ratio = i_body[2, 2] / i_body[0, 0]
    ixz = i_body[0, 2] / i_body[0, 0]
    cn_dyn = row["Cn_beta"] * np.cos(a) - ratio * row["Cl_beta"] * np.sin(a)
    cn_dyn_tensor = row["Cn_beta"] * (np.cos(a) + ixz * np.sin(a)) - row["Cl_beta"] * (ratio * np.sin(a) + ixz * np.cos(a))
    return {
        "alpha_deg": np.rad2deg(a),
        "elevator_deg": np.rad2deg(de),
        "LD": cl / cd,
        "sm_pct": sm_pct,
        "lcdp": lcdp,
        "cn_dyn": cn_dyn,
        "cn_dyn_tensor": cn_dyn_tensor,
    }


def solve_level_1g_and_sigma(row: dict, env_row: dict, i_body: np.ndarray):
    a0 = float(row["alpha0 (rad)"])
    m = float(row["mass (kg)"])
    w = m * G0
    sref = float(row["Sref (m2)"])
    cref = float(row["Cref (m)"])
    bref = float(row["Bref (m)"])
    qbar = float(row["q (Pa)"])
    rho = float(env_row["rho (kg/m3)"])
    v0 = float(env_row["V (m/s)"])
    qS = qbar * sref

    cm_de = row["Cm_delta_e"]
    angle_gain = np.array([
        [row["CX_alpha"], 0.0],
        [0.0, row["CY_beta"]],
        [row["CZ_alpha"], 0.0],
        [0.0, row["Cl_beta"]],
        [row["Cm_alpha"], 0.0],
        [0.0, row["Cn_beta"]],
    ], dtype=complex)
    ctrl_gain = np.array([
        [row["CX_delta_e"], 0.0],
        [0.0, row["CY_delta_a"]],
        [row["CZ_delta_e"], 0.0],
        [0.0, row["Cl_delta_a"]],
        [row["Cm_delta_e"], 0.0],
        [0.0, row["Cn_delta_a"]],
    ], dtype=complex)
    c0 = np.array([row["CX0"], 0.0, row["CZ0"], 0.0, row["Cm0"], 0.0], dtype=complex) - angle_gain[:, 0] * a0

    a_coef = float(np.real(angle_gain[2, 0] - ctrl_gain[2, 0] * angle_gain[4, 0] / cm_de))
    b_coef = float(np.real(c0[2] - ctrl_gain[2, 0] * c0[4] / cm_de))

    def res_fn(alpha):
        return qS * (a_coef * alpha + b_coef) / w + np.cos(alpha)

    lo, hi = np.deg2rad(-89.0), np.deg2rad(89.0)
    cuts = [lo, hi]
    ratio = qS * a_coef / w
    if abs(ratio) <= 1.0:
        tp = np.arcsin(ratio)
        if lo < tp < hi:
            cuts = sorted([lo, tp, hi])
    roots = []
    for j in range(len(cuts) - 1):
        if res_fn(cuts[j]) * res_fn(cuts[j + 1]) < 0:
            roots.append(brentq(res_fn, cuts[j], cuts[j + 1], xtol=1e-13))
    a = min(roots, key=lambda x: abs(x - a0))
    de = float(np.real(-(c0[4] + angle_gain[4, 0] * a) / cm_de))
    coeff = np.real(c0 + angle_gain[:, 0] * a + ctrl_gain[:, 0] * de)
    thrust = w * np.sin(a) - qS * coeff[0]

    # Complex-step Jacobian for 8 body states [u, v, w, phi, theta, p, q, r]
    x0 = np.array([0.0, 0.0, -1000.0 * row["H (km)"], v0 * np.cos(a), 0.0, v0 * np.sin(a), 0.0, a, 0.0, 0.0, 0.0, 0.0], dtype=complex)
    u0 = np.array([de, 0.0, thrust], dtype=complex)
    i_inv = np.linalg.inv(i_body)
    scale_m = sref * np.array([bref, cref, bref])

    def rhs(x):
        v = x[3:6]
        om = x[9:12]
        phi, theta, psi = x[6], x[7], x[8]
        cp, sp = np.cos(phi), np.sin(phi)
        ct, st = np.cos(theta), np.sin(theta)
        cy, sy = np.cos(psi), np.sin(psi)
        R = np.array([
            [ct * cy, sp * st * cy - cp * sy, cp * st * cy + sp * sy],
            [ct * sy, sp * st * sy + cp * cy, cp * st * sy - sp * cy],
            [-st, sp * ct, cp * ct],
        ], dtype=complex)
        V = np.sqrt(np.sum(v * v))
        al = np.arctan(v[2] / v[0])
        be = np.arcsin(v[1] / V)
        qb = 0.5 * rho * V * V
        c = c0 + angle_gain @ np.array([al, be]) + ctrl_gain @ u0[:2]
        f = qb * sref * c[:3] + np.array([u0[2], 0.0, 0.0], dtype=complex) + R.T @ np.array([0.0, 0.0, w], dtype=complex)
        mom = qb * scale_m * c[3:6]
        J = np.array([
            [1.0, sp * np.tan(theta), cp * np.tan(theta)],
            [0.0, cp, -sp],
            [0.0, sp / ct, cp / ct],
        ], dtype=complex)
        return np.concatenate([
            R @ v,
            f / m - np.cross(om, v),
            J @ om,
            i_inv @ (mom - np.cross(om, i_body @ om)),
        ])

    h = 1e-20
    body_idx = [3, 4, 5, 6, 7, 9, 10, 11]
    A_body = np.zeros((8, 8), dtype=float)
    for col, j in enumerate(body_idx):
        xp = x0.copy()
        xp[j] += 1j * h
        dx = rhs(xp)
        A_body[:, col] = np.imag(dx[body_idx]) / h
    poles = np.linalg.eigvals(A_body)
    sigma_max = float(np.max(np.real(poles)))
    return {
        "level_1g_alpha_deg": np.rad2deg(a),
        "level_1g_elevator_deg": np.rad2deg(de),
        "level_1g_thrust_N": thrust,
        "level_1g_body_sigma_max_per_s": sigma_max,
    }


def run_independent_verification(cfg: dict) -> dict:
    wb = Path(cfg["workbook"])
    if not wb.is_absolute():
        wb = PROJECT / wb
    sm_path = Path(cfg["structure_mass_json"])
    if not sm_path.is_absolute():
        sm_path = PROJECT / sm_path
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = PROJECT / out_dir
    res_dir = out_dir / "results_analysis"

    struct_mass = load_structure_mass(sm_path)
    coeff_df = pd.read_excel(wb, sheet_name="模型系数")
    env_df = pd.read_excel(wb, sheet_name="参考点系数")
    s0 = coeff_df[coeff_df["外形序号"] == cfg["shape_id"]].sort_values(["H (km)", "Ma"])
    e0 = env_df[env_df["外形序号"] == cfg["shape_id"]].sort_values(["H (km)", "Ma"])
    aero_by_ma = {float(r["Ma"]): r.to_dict() for _, r in s0.iterrows()}
    env_by_ma = {float(r["Ma"]): r.to_dict() for _, r in e0.iterrows()}

    cond_csv = pd.read_csv(res_dir / "shape0_cg_sweep_by_condition.csv")
    diffs = {
        "alpha_deg": 0.0,
        "elevator_deg": 0.0,
        "LD": 0.0,
        "sm_pct": 0.0,
        "lcdp": 0.0,
        "cn_dyn": 0.0,
        "cn_dyn_tensor": 0.0,
        "level_1g_alpha_deg": 0.0,
        "level_1g_elevator_deg": 0.0,
        "level_1g_thrust_N": 0.0,
        "level_1g_sigma_max_per_s": 0.0,
    }

    for _, row in cond_csv.iterrows():
        ma = float(row["Mach"])
        ar = aero_by_ma[ma]
        er = env_by_ma[ma]
        if row["sweep_group"] == "pure_cg_shift":
            sh, _, _, ib = apply_cg_shift(ar, struct_mass, 0.0, None, pure_dx=float(row["delta_x_cg_m"]))
        else:
            sh, _, _, ib = apply_cg_shift(ar, struct_mass, float(row["m_ns_kg"]), [float(row["x_ns_m"]), float(struct_mass["cg_basic_m"][1]), float(row["z_ns_m"])])
        lm = solve_load_trim_and_metrics(sh, ib)
        lg = solve_level_1g_and_sigma(sh, er, ib)

        diffs["alpha_deg"] = max(diffs["alpha_deg"], abs(lm["alpha_deg"] - row["load_alpha_deg"]))
        diffs["elevator_deg"] = max(diffs["elevator_deg"], abs(lm["elevator_deg"] - row["elevator_deg"]))
        diffs["LD"] = max(diffs["LD"], abs(lm["LD"] - row["load_LD"]))
        diffs["sm_pct"] = max(diffs["sm_pct"], abs(lm["sm_pct"] - row["static_margin_percent"]))
        diffs["lcdp"] = max(diffs["lcdp"], abs(lm["lcdp"] - row["lcdp"]))
        diffs["cn_dyn"] = max(diffs["cn_dyn"], abs(lm["cn_dyn"] - row["Cn_beta_dynamic"]))
        diffs["cn_dyn_tensor"] = max(diffs["cn_dyn_tensor"], abs(lm["cn_dyn_tensor"] - row["Cn_beta_dynamic_tensor"]))
        diffs["level_1g_alpha_deg"] = max(diffs["level_1g_alpha_deg"], abs(lg["level_1g_alpha_deg"] - row["level_1g_alpha_deg"]))
        diffs["level_1g_elevator_deg"] = max(diffs["level_1g_elevator_deg"], abs(lg["level_1g_elevator_deg"] - row["level_1g_elevator_deg"]))
        diffs["level_1g_thrust_N"] = max(diffs["level_1g_thrust_N"], abs(lg["level_1g_thrust_N"] - row["level_1g_thrust_N"]))
        diffs["level_1g_sigma_max_per_s"] = max(diffs["level_1g_sigma_max_per_s"], abs(lg["level_1g_body_sigma_max_per_s"] - row["level_1g_body_sigma_max_per_s"]))

    assert diffs["alpha_deg"] < 1e-9, f"alpha diff {diffs['alpha_deg']}"
    assert diffs["elevator_deg"] < 1e-9, f"elev diff {diffs['elevator_deg']}"
    assert diffs["LD"] < 1e-11, f"LD diff {diffs['LD']}"
    assert diffs["sm_pct"] < 1e-11, f"SM diff {diffs['sm_pct']}"
    assert diffs["lcdp"] < 1e-12, f"LCDP diff {diffs['lcdp']}"
    assert diffs["cn_dyn"] < 1e-12, f"CnDyn diff {diffs['cn_dyn']}"
    assert diffs["level_1g_sigma_max_per_s"] < 1e-8, f"sigma diff {diffs['level_1g_sigma_max_per_s']}"

    val_summary = {
        "status": "PASS",
        "method": "INDEPENDENT_SCIPY_TRIM_AND_COMPLEX_STEP_JACOBIAN",
        "rows_checked": int(len(cond_csv)),
        "maximum_differences": diffs,
    }

    summary_path = res_dir / "analysis_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_data["independent_validation"] = val_summary
    summary_path.write_text(json.dumps(summary_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return val_summary


def setup_cn_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_plots(cfg: dict):
    setup_cn_fonts()
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = PROJECT / out_dir
    res_dir = out_dir / "results_analysis"

    sum_df = pd.read_csv(res_dir / "shape0_cg_sweep_summary.csv")
    cond_df = pd.read_csv(res_dir / "shape0_cg_sweep_by_condition.csv")

    conm = sum_df[sum_df["sweep_group"] == "conm2_x_sweep"].copy()
    pure = sum_df[sum_df["sweep_group"] == "pure_cg_shift"].copy()
    conm_c = cond_df[cond_df["sweep_group"] == "conm2_x_sweep"].copy()
    pure_c = cond_df[cond_df["sweep_group"] == "pure_cg_shift"].copy()

    machs = [0.6, 1.4, 4.0, 8.0, 12.0]
    m_colors = {0.6: "#1f77b4", 1.4: "#2ca02c", 4.0: "#ff7f0e", 8.0: "#d62728", 12.0: "#9467bd"}
    mass_styles = {0: ("--", "0 t (纯质心平移)", "#333333"),
                   2000: ("-.", "2 t (总重 33.87 t)", "#1b9e77"),
                   4000: ("-", "4 t (总重 35.87 t)", "#d95f02"),
                   6000: ("-", "6 t (总重 37.87 t)", "#7570b3")}
    bhs = cfg["bulkheads"]

    # Figure 1: Trim elevator vs x_ns (left 3 panels or 2x2: left=6t vs x_ns all 5 Machs, right=Ma8 & Ma12 across 2/4/6t, bottom=all vs delta_x_cg)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    ax = axes[0, 0]
    sub6 = conm_c[conm_c["m_ns_kg"] == 6000]
    for ma in machs:
        g = sub6[sub6["Mach"] == ma].sort_values("x_ns_m")
        ax.plot(g["x_ns_m"], g["elevator_deg"], marker="o", ms=3, lw=2.0, color=m_colors[ma], label=f"Ma {ma:g}")
    for lim, ls, col in [(30, "--", "#b2182b"), (-30, "--", "#b2182b"), (25, ":", "#ef8a62"), (-25, ":", "#ef8a62"), (15, "-.", "#878787"), (-15, "-.", "#878787")]:
        ax.axhline(lim, ls=ls, lw=1.0, color=col, alpha=0.8)
    for b in bhs:
        ax.axvline(b["x_m"], ls=":", lw=1.0, color="#555555")
        ax.text(b["x_m"] + 0.12, 0.96, b["name"].split("_")[0],
                transform=ax.get_xaxis_transform(), va="top", fontsize=8.5,
                color="#333333", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    feasible6 = conm[(conm["m_ns_kg"] == 6000) & (conm["pass_30deg_count"] == 5)]
    if not feasible6.empty:
        ax.axvspan(feasible6["x_ns_m"].min(), feasible6["x_ns_m"].max(),
                   color="#d9f0d3", alpha=0.35, label="全5工况满足±30°采样区间")
    ax.set_title("m_ns = 6 t 时五工况配平升降舵角随 x_ns 变化")
    ax.set_xlabel("非结构质量纵向位置 x_ns (m)")
    ax.set_ylabel("配平升降舵角 δ_e (°)")
    ax.margins(y=0.12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.0)

    ax = axes[0, 1]
    for m_ns in [2000, 4000, 6000]:
        ls, lbl, col = mass_styles[m_ns]
        g = conm[conm["m_ns_kg"] == m_ns].sort_values("x_ns_m")
        ax.plot(g["x_ns_m"], g["max_abs_elev_deg"], ls=ls, lw=2.2, color=col, label=lbl)
    ax.axhline(30, ls="--", lw=1.2, color="#b2182b", label="±30° 控制限")
    ax.axhline(25, ls=":", lw=1.2, color="#ef8a62", label="±25° 留余量线")
    for b in bhs:
        ax.axvline(b["x_m"], ls=":", lw=1.0, color="#555555")
        ax.text(b["x_m"] + 0.12, 0.96, b["name"].split("_")[0],
                transform=ax.get_xaxis_transform(), va="top", fontsize=8.5,
                color="#333333", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ax.set_title("不同非结构质量档位下五工况最大 |δ_e| 包络")
    ax.set_xlabel("非结构质量纵向位置 x_ns (m)")
    ax.set_ylabel("五工况最大 |δ_e| (°)")
    ax.margins(y=0.12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.0)

    for idx_panel, ma in enumerate([1.4, 12.0]):
        ax = axes[1, idx_panel]
        g0 = pure_c[pure_c["Mach"] == ma].sort_values("delta_x_cg_m")
        ax.plot(g0["delta_x_cg_m"], g0["elevator_deg"], ls="--", lw=2.0, color="#333333", label="0 t (纯质心平移)")
        for m_ns in [2000, 4000, 6000]:
            ls, lbl, col = mass_styles[m_ns]
            g = conm_c[(conm_c["m_ns_kg"] == m_ns) & (conm_c["Mach"] == ma)].sort_values("delta_x_cg_m")
            ax.plot(g["delta_x_cg_m"], g["elevator_deg"], ls=ls, lw=2.0, color=col, label=lbl)
        for lim in [-30, 30]:
            ax.axhline(lim, ls="--", lw=1.1, color="#b2182b")
        for lim in [-15, 15]:
            ax.axhline(lim, ls="-.", lw=1.0, color="#878787")
        ax.axvline(0.0, ls="-", lw=0.8, color="#666666")
        ax.set_title(f"Ma {ma:g} 配平舵偏随质心位移 Δx_cg 变化（增重 vs 纯平移）")
        ax.set_xlabel("合成质心纵向位移 Δx_cg (m，负值表示前移)")
        ax.set_ylabel("配平升降舵角 δ_e (°)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.0)

    fig.tight_layout()
    fig.savefig(res_dir / "fig1_trim_elevator_vs_cg.png", dpi=300)
    plt.close(fig)

    # Figure 2: Stability & departure criteria vs delta_x_cg
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    panels = [
        ("static_margin_percent", "定舵纵向静稳定裕度 SM (%)", "SM (%)"),
        ("Cn_beta", "静航向导数 Cn_β (rad$^{-1}$)", "Cn_β (rad$^{-1}$)"),
        ("lcdp", "交叉操纵偏离参数 LCDP (rad$^{-1}$)", "LCDP (rad$^{-1}$)"),
        ("Cn_beta_dynamic", "经典动航向抗偏离参数 Cn_β,dyn (rad$^{-1}$)", "Cn_β,dyn (rad$^{-1}$)"),
    ]
    for ax, (col_name, title, ylabel) in zip(axes.flat, panels):
        for ma in machs:
            g0 = pure_c[pure_c["Mach"] == ma].sort_values("delta_x_cg_m")
            g6 = conm_c[(conm_c["m_ns_kg"] == 6000) & (conm_c["Mach"] == ma)].sort_values("delta_x_cg_m")
            ax.plot(g0["delta_x_cg_m"], g0[col_name], ls="--", lw=1.3, color=m_colors[ma], alpha=0.65)
            ax.plot(g6["delta_x_cg_m"], g6[col_name], ls="-", lw=2.1, color=m_colors[ma], label=f"Ma {ma:g} (6 t)")
        ax.axhline(0.0, ls="-", lw=1.0, color="#222222")
        ax.axvline(0.0, ls=":", lw=0.9, color="#666666")
        ax.set_title(title + "（实线 6 t，虚线 0 t 纯平移）")
        ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.0, ncol=2)
    fig.tight_layout()
    fig.savefig(res_dir / "fig2_stability_metrics_vs_cg.png", dpi=300)
    plt.close(fig)

    # Figure 3: L/D and alpha decomposition (mass effect vs CG-shift effect)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
    ax = axes[0, 0]
    g0 = pure.sort_values("delta_x_cg_m")
    ax.plot(g0["delta_x_cg_m"], g0["KA_vs_orig"], ls="--", lw=2.2, color="#333333", label="0 t (纯质心平移)")
    for m_ns in [2000, 4000, 6000]:
        ls, lbl, col = mass_styles[m_ns]
        g = conm[conm["m_ns_kg"] == m_ns].sort_values("delta_x_cg_m")
        ax.plot(g["delta_x_cg_m"], g["KA_vs_orig"], ls=ls, lw=2.2, color=col, label=lbl)
    ax.axhline(1.0, ls=":", lw=1.0, color="#666666")
    ax.set_title("五工况等权升阻比 K_A 随质心位移变化")
    ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
    ax.set_ylabel("五工况等权升阻比 K_A（相对原 0 号）")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)

    ax = axes[0, 1]
    for ma in machs:
        g0c = pure_c[pure_c["Mach"] == ma].sort_values("delta_x_cg_m")
        g6c = conm_c[(conm_c["m_ns_kg"] == 6000) & (conm_c["Mach"] == ma)].sort_values("delta_x_cg_m")
        orig_ld = float(g0c[g0c["delta_x_cg_m"] == 0.0]["load_LD"].iloc[0])
        ax.plot(g0c["delta_x_cg_m"], g0c["load_LD"] / orig_ld, ls="--", lw=1.4, color=m_colors[ma], alpha=0.7)
        ax.plot(g6c["delta_x_cg_m"], g6c["load_LD"] / orig_ld, ls="-", lw=2.1, color=m_colors[ma], label=f"Ma {ma:g} (6 t)")
    ax.axhline(1.0, ls=":", lw=1.0, color="#666666")
    ax.set_title("各工况相对升阻比 (L/D)/(L/D)_0（实线 6 t，虚线 0 t）")
    ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
    ax.set_ylabel("单工况 L/D 比值")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.0, ncol=2)

    for idx_panel, ma in enumerate([0.6, 12.0]):
        ax = axes[1, idx_panel]
        g0c = pure_c[pure_c["Mach"] == ma].sort_values("delta_x_cg_m")
        ax.plot(g0c["delta_x_cg_m"], g0c["load_alpha_deg"], ls="--", lw=2.0, color="#333333", label="0 t (纯平移)")
        for m_ns in [2000, 4000, 6000]:
            ls, lbl, col = mass_styles[m_ns]
            g = conm_c[(conm_c["m_ns_kg"] == m_ns) & (conm_c["Mach"] == ma)].sort_values("delta_x_cg_m")
            ax.plot(g["delta_x_cg_m"], g["load_alpha_deg"], ls=ls, lw=2.0, color=col, label=lbl)
        ax.set_title(f"Ma {ma:g} 配平攻角随质心位移变化")
        ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
        ax.set_ylabel("配平攻角 α (°)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(res_dir / "fig3_ld_alpha_decomposition.png", dpi=300)
    plt.close(fig)

    # Figure 4: Feasible windows & strict 1g open-loop poles + bulkhead Z sensitivity summary
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    ax = axes[0]
    g0 = pure.sort_values("delta_x_cg_m")
    ax.plot(g0["delta_x_cg_m"], g0["max_abs_elev_deg"], ls="--", lw=2.2, color="#333333", label="0 t (纯质心平移)")
    for m_ns in [2000, 4000, 6000]:
        ls, lbl, col = mass_styles[m_ns]
        g = conm[conm["m_ns_kg"] == m_ns].sort_values("delta_x_cg_m")
        ax.plot(g["delta_x_cg_m"], g["max_abs_elev_deg"], ls=ls, lw=2.2, color=col, label=lbl)
    ax.axhline(30.0, ls="--", lw=1.2, color="#b2182b", label="±30° 控制限")
    ax.axhline(25.0, ls=":", lw=1.2, color="#ef8a62", label="±25° 留余量线")
    ax.axhspan(0, 30, color="#d9f0d3", alpha=0.25)
    ax.set_title("五工况最大 |δ_e| 随 Δx_cg 变化及可行窗口")
    ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
    ax.set_ylabel("五工况最大 |δ_e| (°)")
    ax.margins(y=0.12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.0)

    ax = axes[1]
    for ma in machs:
        g0c = pure_c[pure_c["Mach"] == ma].sort_values("delta_x_cg_m")
        g6c = conm_c[(conm_c["m_ns_kg"] == 6000) & (conm_c["Mach"] == ma)].sort_values("delta_x_cg_m")
        ax.plot(g0c["delta_x_cg_m"], g0c["level_1g_body_sigma_max_per_s"], ls="--", lw=1.3, color=m_colors[ma], alpha=0.65)
        ax.plot(g6c["delta_x_cg_m"], g6c["level_1g_body_sigma_max_per_s"], ls="-", lw=2.1, color=m_colors[ma], label=f"Ma {ma:g} (6 t)")
    ax.axhline(0.0, ls="-", lw=1.0, color="#222222")
    ax.set_title("严格 1g 冻结静气动模型最大本体实部 σ_max（实线 6 t，虚线 0 t）")
    ax.set_xlabel("合成质心纵向位移 Δx_cg (m)")
    ax.set_ylabel("σ_max (s$^{-1}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.0, ncol=2)

    fig.tight_layout()
    fig.savefig(res_dir / "fig4_feasible_window_and_poles.png", dpi=300)
    plt.close(fig)


class TestShape0CgAssessment(unittest.TestCase):
    def test_inertia_sign_and_steiner(self):
        # 2 point masses at (0,0,0) and (2,0,2) -> CG=(1,0,1), raw Ixz_pyNastran=+2 => I_basic(0,2)=-2
        raw_s = {
            "mass_kg": 100.0,
            "cg_basic_m": np.array([10.0, 0.0, 1.0]),
            "inertia_body_kg_m2": T_BASIC_TO_FRD @ np.array([[50.0, 0.0, -5.0], [0.0, 120.0, 0.0], [-5.0, 0.0, 130.0]]) @ T_BASIC_TO_FRD.T,
        }
        aero = {
            "Cref (m)": 8.0, "Bref (m)": 15.0,
            "CX0": -0.1, "CX_alpha": -0.5, "CX_delta_e": -0.02,
            "CZ0": -0.3, "CZ_alpha": -4.0, "CZ_delta_e": -0.2,
            "Cm0": 0.05, "Cm_alpha": 0.4, "Cm_delta_e": -0.2,
            "CY_beta": -0.8, "CY_delta_a": 0.02,
            "Cl_beta": -0.05, "Cl_delta_a": 0.1,
            "Cn_beta": -0.05, "Cn_delta_a": 0.01,
        }
        sh, m_tot, cg_tot, i_body_tot = apply_cg_shift(aero, raw_s, 100.0, [8.0, 0.0, 3.0])
        self.assertAlmostEqual(m_tot, 200.0)
        np.testing.assert_allclose(cg_tot, [9.0, 0.0, 2.0])
        # d_s = [+1, 0, -1], d_n = [-1, 0, +1]; each adds 100*([1, -0, 1] with off-diag Ixz = -(-100) = +100 -> wait: dot*I - d*d^T has (0,2) = -(+1)(-1) = +100)
        i_basic_tot = T_BASIC_TO_FRD.T @ i_body_tot @ T_BASIC_TO_FRD
        self.assertAlmostEqual(i_basic_tot[0, 0], 50.0 + 200.0)
        self.assertAlmostEqual(i_basic_tot[1, 1], 120.0 + 400.0)
        self.assertAlmostEqual(i_basic_tot[2, 2], 130.0 + 200.0)
        self.assertAlmostEqual(i_basic_tot[0, 2], -5.0 + 200.0)

    def test_frd_moment_transfer_sign(self):
        raw_s = {
            "mass_kg": 1000.0,
            "cg_basic_m": np.array([15.0, 0.0, 0.0]),
            "inertia_body_kg_m2": np.diag([1000.0, 5000.0, 5500.0]),
        }
        aero = {
            "Cref (m)": 10.0, "Bref (m)": 10.0,
            "CX0": -0.2, "CX_alpha": 0.0, "CX_delta_e": 0.0,
            "CZ0": -1.0, "CZ_alpha": -4.0, "CZ_delta_e": -0.5,
            "Cm0": 0.1, "Cm_alpha": 0.4, "Cm_delta_e": -0.2,
            "CY_beta": -1.0, "CY_delta_a": 0.0,
            "Cl_beta": -0.05, "Cl_delta_a": 0.1,
            "Cn_beta": -0.05, "Cn_delta_a": 0.01,
        }
        # Shift forward by dx = -1.0 m (dz = 0): CZ = -1.0 (upward lift), moving CG forward produces nose-down (-Cm)
        sh, _, _, _ = apply_cg_shift(aero, raw_s, 0.0, None, pure_dx=-1.0)
        self.assertAlmostEqual(sh["Cm0"], 0.1 - 0.1)
        self.assertAlmostEqual(sh["Cm_alpha"], 0.4 - 0.4)
        self.assertAlmostEqual(sh["Cn_beta"], -0.05 + (-1.0) * (-1.0) / 10.0)


def main():
    parser = argparse.ArgumentParser(description="Verify and plot Shape 0 CG assessment results.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-tests", action="store_true", help="Run unittest self-checks before verification.")
    args = parser.parse_args()

    if args.run_tests:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestShape0CgAssessment)
        runner = unittest.TextTestRunner(verbosity=2)
        res = runner.run(suite)
        if not res.wasSuccessful():
            sys.exit(1)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    val = run_independent_verification(cfg)
    make_plots(cfg)
    print("PYTHON_VALIDATION_AND_PLOTS_OK:", json.dumps(val, ensure_ascii=False))


if __name__ == "__main__":
    main()
