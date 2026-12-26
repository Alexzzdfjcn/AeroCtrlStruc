#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 4 章（MA37B_RT 静气动弹性协同设计 v2）统一中文大论文风格图表只读重绘脚本。

默认从第 4 章 v2 验证输出目录（`output/MA37B_RT_Ch4_Static_Aeroelastic_v2/`，只读，
不修改 `output/` 下任何文件）重绘全部 9 张统一中文大论文图（宋体 + Times New Roman +
外翼前缘后掠角 $\\Lambda_o$ 口径），同步导出 300 DPI PNG 与矢量 PDF；传 `--legacy`
可回退只读重绘历史 v1 目录（`output/MA37B_RT_Ch4_Static_Aeroelastic/`）。

命令行参数（无交互菜单）：
  --out-dir PATH   输出目录，默认 `.../章节内容/vx_assets/ch4_cn`
  --dpi INT        PNG 分辨率，默认 300
  --only CODE ...  可选，仅重绘指定图号（如 `4-01 4-09`）
  --legacy         可选，切换为历史 v1 数据源（默认 False，使用 Ch4 v2）
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from DOE_Calcu_process.plot_ch3_thesis_cn import (
    C_BLUE, C_GRAY, C_NAVY, C_ORANGE, C_PURPLE, C_RED, C_TEAL,
    DEFAULT_OUT_ROOT, MACHS, MACH_LABELS, SWEEP0_DEG,
    configure_thesis_cn_style, export_figure, hl_mm_to_sweep_deg,
)
from Nastran.ch4_config import (
    BARE_MASS_BASE_KG,
    BASE_KNEE_MSH,
    CH4_OUTPUT_ROOT,
    CH4_RESULTS_DIR,
    CH4_V2_HANDOFF_V3_JSON,
    CH4_V2_OUTPUT_ROOT,
    CH4_V2_RESULTS_DIR,
    CH4_V2_STEP8_DIR,
    FLIGHT_CONDITIONS,
    FLIGHT_CONDITIONS_ALL_MACH_T177,
    FLIGHT_CONDITIONS_V2,
    GROUP_BASE_MASS_KG,
    SIZING_KEYS,
)
from Nastran.ch4_plot_geometry import (
    DEFAULT_BACKSUB_DIR,
    DEFAULT_HANDOFF_JSON,
    _outline_3d_polylines,
    _plot_silhouette_rings,
    _shaded_face_colors,
    _silhouette_2d,
    extract_ch4_configs_and_meshes,
)
from Nastran.ch4_step8_backsub_and_report import _collect_native_per_mach, _load_all_artifacts
from Nastran.ch4_v2_pipeline import _collect_v2_native_per_mach, _load_v2_artifacts


def _mach_lbl(fc_name: str) -> str:
    return f"Ma {float(fc_name[2:].replace('p', '.')):g}"


def _stress_mpa(rec: dict, legacy: bool) -> float:
    if legacy:
        return float(rec["lifting_surface_max_p995_mpa"])
    return float(rec.get("lifting_surface_max_p995_area_weighted_mpa", rec["lifting_surface_max_p995_mpa"]))


def _collect_per_mach(step8: dict, strategy: str, legacy: bool) -> list[dict]:
    return _collect_native_per_mach(step8, strategy) if legacy else _collect_v2_native_per_mach(step8, strategy)


# =====================================================================
# 图 4-1：对称化原生 SOL144 校验与 120 样本 7 维柔度代理双盲验证
# =====================================================================
def plot_fig_4_01(out_dir: Path, data: dict, dpi: int, legacy: bool = False) -> dict:
    step4 = data["step4"]
    step5_val = data["step5_val"]
    npz = data["step5_npz"]
    step8 = data["step8"]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.9))
    fig.subplots_adjust(left=0.072, right=0.975, top=0.905, bottom=0.082, wspace=0.26, hspace=0.39)

    # (a) 原生 SOL144 vs 24 阶模态算子翼尖挠度偏差
    ax = axes[0, 0]
    sol_lbls, sol_diffs, cols = [], [], []
    step3_sol144 = data["step3_sol144"] if legacy else data["step3"]["native_sol144_verification"]
    for fc_name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        sol_lbls.append("基准\n" + _mach_lbl(fc_name))
        sol_diffs.append(float(step3_sol144[fc_name]["alpha5_w_tip_rel_diff_pct"]))
        cols.append(C_BLUE)
    for phase, src, col_c in (("R", step4["configs"], C_ORANGE), ("S", step8["native_configs"], C_TEAL)):
        for cname, cfg in src.items():
            if not cname.startswith(("PF_", "PM_")):
                continue
            sym = "F" if cname.startswith("PF_") else "M"
            for fc_name, row in cfg["per_mach"].items():
                if row.get("sol144_a5_verify"):
                    sol_lbls.append(rf"$P_{sym}^{phase}$" + "\n" + _mach_lbl(fc_name))
                    sol_diffs.append(float(row["sol144_a5_verify"]["rel_diff_pct"]))
                    cols.append(col_c)
    xpos = np.arange(len(sol_lbls))
    ax.bar(xpos, sol_diffs, color=cols, alpha=0.88, width=0.64)
    th = ax.axhline(5.0, color=C_RED, ls="--", lw=1.3, label="5% 验收阈值")
    ax.set_xticks(xpos, sol_lbls, fontsize=6.9, rotation=30, ha="right")
    ax.set_ylabel("翼尖静变形相对偏差 (%)")
    ax.set_ylim(0, max(7.6, max(sol_diffs) * 1.62))
    ax.set_title("(a) 对称化原生 SOL144 与 24 阶模态算子独立核对" if not legacy else "(a) 原生 SOL144 与 24 阶模态静气弹算子独立核对", loc="left", pad=6)
    ax.legend(
        handles=[
            Patch(color=C_BLUE, label=r"基准 $\mathrm{M00}_{\mathrm{ref}}$"),
            Patch(color=C_ORANGE, label=r"第 3 章继承 $R^*$"),
            Patch(color=C_TEAL, label=r"第 4 章回代 $S^*$"),
            th,
        ],
        ncol=2, loc="upper center", fontsize=7.4,
    )
    if not legacy:
        grid_max = max(
            float(v[k])
            for v in data["step3"]["grid_independence_sub3_vs_sub4"].values()
            for k in ("eta_de_rel_diff_pct", "eta_da_rel_diff_pct", "eta_dr_rel_diff_pct", "w_tip_a5_rel_diff_pct")
        )
        ax.text(
            0.98, 0.72,
            f"sub3/sub4 网格偏差 $\\leq {grid_max:.2f}\\%$\n对称模态 6S/6A/0混叠",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color="#22303c",
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", alpha=0.92, pad=2.5),
        )

    # (b) 20 样本双盲校验：Ma 8/12 2.5g 面积加权应力
    ax = axes[0, 1]
    labels = [str(x) for x in npz["target_labels"]]
    Y_ho, Y_pr = npz["Y_ho"], npz["Y_ho_pred"]
    specs_b = [
        ("Ma8p0_sigma_wi_mpa", C_BLUE, "o", r"Ma 8 内翼蒙皮 $\sigma_{\mathrm{wi}}$"),
        ("Ma8p0_sigma_wr_mpa", C_RED, "^", r"Ma 8 腹板/肋 $\sigma_{\mathrm{wr}}$"),
        ("Ma12p0_sigma_wi_mpa", C_TEAL, "s", r"Ma 12 内翼蒙皮 $\sigma_{\mathrm{wi}}$"),
        ("Ma12p0_sigma_wr_mpa", C_ORANGE, "D", r"Ma 12 腹板/肋 $\sigma_{\mathrm{wr}}$"),
    ]
    all_s, rmses = [], []
    for key, col_c, mk, lbl in specs_b:
        idx = labels.index(key)
        ax.scatter(Y_ho[:, idx], Y_pr[:, idx], s=42, color=col_c, marker=mk, alpha=0.88, edgecolors="white", lw=0.4, label=lbl)
        all_s.extend([Y_ho[:, idx], Y_pr[:, idx]])
        rmses.append(float(np.sqrt(np.mean((Y_ho[:, idx] - Y_pr[:, idx]) ** 2))))
    all_s_arr = np.concatenate(all_s)
    lo_s, hi_s = float(all_s_arr.min()) * 0.90, float(all_s_arr.max()) * 1.07
    ax.plot([lo_s, hi_s], [lo_s, hi_s], "k--", lw=1.1, label="理想吻合线")
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylim(lo_s, hi_s)
    ax.set_xlabel("原生 SOL101 2.5g 面积加权 p99.5 应力 (MPa)" if not legacy else "原生 SOL101 2.5g 机动应力 p99.5 (MPa)")
    ax.set_ylabel("7 维柔度代理预测应力 (MPa)")
    ax.set_title("(b) 20 样本双盲校验：高马赫 2.5g 机动面积加权应力", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.5)
    if not legacy:
        ax.text(
            0.97, 0.06,
            f"Ma 8/12 双盲 RMSE:\n{min(rmses):.2f}–{max(rmses):.2f} MPa",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color="#1e293b",
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", alpha=0.92, pad=2.5),
        )

    # (c) 20 样本双盲校验：翼尖静挠度灵敏度
    ax = axes[1, 0]
    w_all = []
    for fc_n, col_c, mk in (("Ma1p4", C_BLUE, "o"), ("Ma4p0", C_TEAL, "s"), ("Ma8p0", C_ORANGE, "^"), ("Ma12p0", C_RED, "D")):
        idx_w = labels.index(f"{fc_n}_w_tip_per_alpha")
        ax.scatter(
            1000 * Y_ho[:, idx_w], 1000 * Y_pr[:, idx_w], s=40, color=col_c, marker=mk, alpha=0.88,
            edgecolors="white", lw=0.4, label=_mach_lbl(fc_n),
        )
        w_all.append(1000 * Y_ho[:, idx_w])
    hi_w = float(np.max(np.concatenate(w_all))) * 1.08
    ax.plot([0, hi_w], [0, hi_w], "k--", lw=1.1, label="理想吻合线")
    ax.set_xlim(0, hi_w)
    ax.set_ylim(0, hi_w)
    ax.set_xlabel(r"原生 Nastran 单位攻角翼尖挠度 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_ylabel(r"7 维柔度代理预测 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_title("(c) 20 样本双盲校验：跨速域翼尖静变形灵敏度", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.8)

    # (d) 10 项关键指标 Q^2_LOOCV vs 双盲 R^2
    ax = axes[1, 1]
    km = step5_val["key_metrics"]
    k_keys = [
        "dCn_dr", "eta_dr", "dCm_alpha", "dCl_da", "w_tip_per_alpha", "twist_per_alpha",
        "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa",
    ]
    k_disp = [
        r"$\Delta C_{n\delta_r}$", r"$\eta_{\delta_r}$", r"$\Delta C_{m\alpha}$", r"$\Delta C_{l\delta_a}$",
        r"$w_{\mathrm{tip}}/\alpha$", r"$\theta_{\mathrm{el}}/\alpha$",
        r"$\sigma_{\mathrm{wi}}$", r"$\sigma_{\mathrm{wo}}$", r"$\sigma_{\mathrm{tail}}$", r"$\sigma_{\mathrm{wr}}$",
    ]
    r2_loo = [float(km[k]["mean_loocv_R2"]) for k in k_keys]
    r2_ho = [float(km[k]["mean_holdout_R2"]) for k in k_keys]
    xk = np.arange(len(k_keys))
    n_tr = int(step5_val["train_count"])
    n_ho = int(step5_val["holdout_count"])
    ax.bar(xk - 0.19, r2_loo, width=0.36, color=C_BLUE, alpha=0.88, label=rf"{n_tr} 训练样本 $Q^2_{{\mathrm{{LOOCV}}}}$")
    ax.bar(xk + 0.19, r2_ho, width=0.36, color=C_TEAL, alpha=0.88, label=rf"{n_ho} 双盲留出样本 $R^2$")
    ax.axhline(0.95, color=C_GRAY, ls=":", lw=1.1, label="0.95 参考线")
    ax.set_xticks(xk, k_disp, fontsize=8.3)
    ymin = 0.74 if min(r2_ho) < 0.85 else max(0.0, min(min(r2_loo), min(r2_ho)) - 0.05)
    ax.set_ylim(ymin, 1.075)
    ax.set_yticks([0.75, 0.80, 0.85, 0.90, 0.95, 1.00] if ymin < 0.80 else [0.85, 0.90, 0.95, 1.00])
    ax.set_ylabel("决定系数")
    ax.set_title("(d) 7 维柔度坐标代理模型关键静气弹与热应力外推精度", loc="left", pad=6)
    ax.legend(ncol=3, loc="upper center", fontsize=7.2)

    n_tot = n_tr + n_ho
    fig.suptitle(f"第 4 章对称化原生静气弹算子（SOL144）校验与 {n_tot} 样本 7 维双盲代理验证", y=0.968, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch4_01_verify_and_surrogate", dpi)


# =====================================================================
# 图 4-2：无偏双目标轻量化硬件前沿、四组壳厚减薄与 2.5g 机动热强度校核
# =====================================================================
def plot_fig_4_02(out_dir: Path, data: dict, dpi: int, legacy: bool = False) -> dict:
    coopt = data["coopt"]
    step4 = data["step4"]
    step8 = data["step8"]
    fcs = FLIGHT_CONDITIONS if legacy else FLIGHT_CONDITIONS_V2

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    fig.subplots_adjust(left=0.055, right=0.982, top=0.855, bottom=0.148, wspace=0.31)

    # (a) 外层硬件前沿：v2 为无偏双目标 (Δm_struct, K_A)
    ax = axes[0]
    pj = coopt["hardware_joint"]["pareto"]
    po = coopt["hardware_only_xs"]["pareto"]
    pj = [pj] if isinstance(pj, dict) else pj
    po = [po] if isinstance(po, dict) else po
    kj = coopt["hardware_joint"]["knee"]
    ko = coopt["hardware_only_xs"]["knee"]
    if not legacy:
        sc = ax.scatter(
            [r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in pj],
            [r["K_A"] for r in pj],
            c=[100 * r["J_S"] for r in pj],
            cmap="viridis_r", s=48, edgecolors="k", linewidths=0.4,
            label=r"联合硬件 $(x_s, x_w)$ 前沿", zorder=4,
        )
        ax.scatter(
            [r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in po],
            [r["K_A"] for r in po],
            color="none", edgecolors=C_ORANGE, marker="s", s=46, linewidths=1.3,
            label=r"仅调结构 $(x_s, x_w=8.457\ \mathrm{m})$", zorder=3,
        )
        ax.scatter([kj["bare_mass_kg"] - BARE_MASS_BASE_KG], [kj["K_A"]], color=C_RED, marker="*", s=195, edgecolors="k", lw=0.7, label=r"采用拐点 $(x_s^{S*}, x_w^{S*})$", zorder=6)
        ax.scatter([ko["bare_mass_kg"] - BARE_MASS_BASE_KG], [ko["K_A"]], color=C_ORANGE, marker="D", s=66, edgecolors="k", lw=0.7, label="仅调结构拐点", zorder=5)
        cb = plt.colorbar(sc, ax=ax, pad=0.022)
        cb.set_label(r"$J_S^S$ (%)", fontsize=8.2)
        ax.set_xlabel(r"裸结构质量变化 $\Delta m_{\mathrm{struct}}$ (kg)")
        ax.set_ylabel(r"内层变构五马赫均值升阻比 $K_A$")
        ax.set_title(r"(a) 无偏双目标 $(\min m_{\mathrm{struct}},\,\max K_A)$ 前沿", loc="left", pad=7)
        ax.legend(loc="lower right", fontsize=7.1)
    else:
        sc = ax.scatter([r["K_A"] for r in pj], [100 * r["J_S"] for r in pj], c=[r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in pj], cmap="viridis", s=46, edgecolors="k", linewidths=0.4, label=r"联合硬件 $(x_s, x_w)$ 前沿", zorder=4)
        ax.scatter([r["K_A"] for r in po], [100 * r["J_S"] for r in po], color="none", edgecolors=C_ORANGE, marker="s", s=46, linewidths=1.3, label=r"仅调结构 $(x_s, x_w^{R*})$ 消融", zorder=3)
        ax.scatter([kj["K_A"]], [100 * kj["J_S"]], color=C_RED, marker="*", s=190, edgecolors="k", lw=0.7, label=r"采用共享硬件 $(x_s^{S*}, x_w^{S*})$", zorder=6)
        ax.scatter([ko["K_A"]], [100 * ko["J_S"]], color=C_ORANGE, marker="D", s=65, edgecolors="k", lw=0.7, label="仅调结构膝点", zorder=5)
        cb = plt.colorbar(sc, ax=ax, pad=0.025)
        cb.set_label(r"裸结构增重 $\Delta m_{\mathrm{struct}}$ (kg)", fontsize=8.2)
        ax.set_xlabel(r"内层变构五马赫均值升阻比 $K_A$")
        ax.set_ylabel(r"最大无量纲翼尖静挠度 $J_S^S$ (%)")
        ax.set_title("(a) 变构感知双层嵌套硬件前沿与消融", loc="left", pad=7)
        ax.legend(loc="upper right", fontsize=7.4)

    # (b) 四组壳厚减薄与质量分配
    ax = axes[1]
    xs_s, xs_o = kj["x_s"], ko["x_s"]
    g_base = [GROUP_BASE_MASS_KG[k] for k in SIZING_KEYS]
    dm_s = [(lv - 1.0) * m for lv, m in zip(xs_s, g_base)]
    dm_tot = float(kj["bare_mass_kg"] - BARE_MASS_BASE_KG)
    dm_only = float(ko["bare_mass_kg"] - BARE_MASS_BASE_KG)
    g_names = [
        "内翼蒙皮\n" + r"$\lambda_{\mathrm{wi}}$",
        "外翼蒙皮\n" + r"$\lambda_{\mathrm{wo}}$",
        "尾翼蒙皮\n" + r"$\lambda_{\mathrm{tail}}$",
        "翼盒腹/肋\n" + r"$\lambda_{\mathrm{wr}}$",
    ]
    xg = np.arange(4)
    ax.bar(xg - 0.19, xs_s, width=0.33, color=C_BLUE, alpha=0.88, label=rf"联合最优 $x_s^{{S*}}$（{dm_tot:+.1f} kg）")
    ax.bar(xg + 0.19, xs_o, width=0.33, color=C_ORANGE, alpha=0.82, label=rf"仅调结构 $x_s^{{S,\mathrm{{only}}*}}$（{dm_only:+.1f} kg）")
    ax.axhline(1.0, color="k", ls="--", lw=1.0, label="第 3 章基准壳厚 (1.0)")
    for xi, (lv, dm) in enumerate(zip(xs_s, dm_s)):
        y_top = max(lv, xs_o[xi], 1.0) + 0.08 if not legacy else max(lv, xs_o[xi]) + 0.08
        ax.annotate(
            f"{lv:.2f}\n({dm:+.0f} kg)",
            xy=(xi - 0.19, lv),
            xytext=(xi - 0.19, y_top),
            ha="center", va="bottom", fontsize=7.1, color=C_NAVY,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=C_NAVY, alpha=0.7),
        )
    ax.set_xticks(xg, g_names, fontsize=8.2)
    ax.set_ylabel("无量纲壳厚缩放因子")
    ax.set_ylim(0, 1.80 if not legacy else 2.30)
    ax.set_title(rf"(b) 壳厚减薄（真实框站位 $x_w^{{S*}}={kj['x_ns']:.4f}\ \mathrm{{m}}$）", loc="left", pad=7)
    ax.legend(loc="upper center", ncol=1, fontsize=7.1)

    # (c) 五马赫 2.5g 机动应力与热许用裕度（含 CBEAM 与全马赫 177°C 热浸透）
    ax = axes[2]
    allow = [fc.sigma_allow_pa / 1e6 for fc in fcs]
    pm_r_sig = [_stress_mpa(step4["configs"][f"PM_R_star_{fc.name}"]["per_mach"][fc.name]["maneuver_2p5g_stress"], legacy) for fc in fcs]
    pm_s_nat = _collect_per_mach(step8, "P_M_S_star_knee", legacy)
    pf_s_nat = _collect_per_mach(step8, "P_F_S_star_knee", legacy)
    pm_s_sig = [_stress_mpa(r["stress"], legacy) for r in pm_s_nat]
    pf_s_sig = [_stress_mpa(r["stress"], legacy) for r in pf_s_nat]
    xm = np.arange(5)
    if not legacy:
        pm_bm = [float(r["stress"]["cbeam_stress"]["max_mpa"]) for r in pm_s_nat]
        allow_soak = [fc.sigma_allow_pa / 1e6 for fc in FLIGHT_CONDITIONS_ALL_MACH_T177]
        ax.bar(xm - 0.27, pm_r_sig, width=0.18, color=C_GRAY, alpha=0.82, label=r"第 3 章继承 $P_M^{R*}$（$x_{s0}$）")
        ax.bar(xm - 0.09, pf_s_sig, width=0.18, color=C_BLUE, alpha=0.86, label=r"第 4 章固定 $P_F^{S*}$（面积加权）")
        ax.bar(xm + 0.09, pm_s_sig, width=0.18, color=C_TEAL, alpha=0.88, label=r"第 4 章变构 $P_M^{S*}$（面积加权）")
        ax.bar(xm + 0.27, pm_bm, width=0.18, color=C_ORANGE, alpha=0.85, label=r"$P_M^{S*}$ CBEAM 最大梁应力")
        ax.plot(xm, allow, "k--o", lw=1.4, ms=4.5, label=r"$\sigma_{\mathrm{allow}}$（T177）")
        ax.plot(xm, allow_soak, ":", color=C_RED, lw=1.4, label=r"全马赫 $177^\circ\mathrm{C}$ 热浸透许用")
        ax.set_ylim(0, 298)
        ax.set_ylabel("2.5g 机动应力 (MPa)")
        ax.set_title("(c) 五马赫 2.5g 机动应力与热浸透强度裕度", loc="left", pad=7)
        ax.legend(loc="upper right", ncol=2, fontsize=6.4)
    else:
        ax.bar(xm - 0.24, pm_r_sig, width=0.23, color=C_RED, alpha=0.82, label=r"第 3 章继承 $P_M^{R*}$（$x_{s0}$，Ma 8 超限）")
        ax.bar(xm, pf_s_sig, width=0.23, color=C_ORANGE, alpha=0.86, label=r"第 4 章固定 $P_F^{S*}$（原生闭合）")
        ax.bar(xm + 0.24, pm_s_sig, width=0.23, color=C_TEAL, alpha=0.88, label=r"第 4 章变构 $P_M^{S*}$（原生闭合）")
        ax.plot(xm, allow, "k--o", lw=1.5, ms=5.0, label=r"热折减许用应力 $\sigma_{\mathrm{allow}}(\mathrm{Ma})$")
        ax.set_ylim(0, 260)
        ax.set_ylabel("升力面 2.5g 机动 p99.5 应力 (MPa)")
        ax.set_title("(c) 五马赫 2.5g 热机动强度超限消除对比", loc="left", pad=7)
        ax.legend(loc="upper right", fontsize=7.2)
    ax.set_xticks(xm, MACH_LABELS)

    fig.suptitle(
        "第 4 章路线 A 无偏双目标轻量化硬件优化、四组壳厚减薄与 2.5g 机动强度裕度" if not legacy
        else "第 4 章路线 A 变构感知零增重共享硬件优化与热机动强度闭合机理",
        y=0.965, fontsize=12.4,
    )
    return export_figure(fig, out_dir, "fig_ch4_02_hardware_pareto_and_redistribution", dpi)


# =====================================================================
# 图 4-3：锁定硬件三目标协同帕累托前沿与独立重整定 2×2 因子机理分解
# =====================================================================
def plot_fig_4_03(out_dir: Path, data: dict, dpi: int, legacy: bool = False) -> dict:
    coopt = data["coopt"]
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]
    pf_p = coopt["coopt_joint"]["PF_pareto"]
    pm_p = coopt["coopt_joint"]["PM_pareto"]
    pf_p = [pf_p] if isinstance(pf_p, dict) else pf_p
    pm_p = [pm_p] if isinstance(pm_p, dict) else pm_p
    pf_k, pm_k = coopt["coopt_joint"]["PF_knee"], coopt["coopt_joint"]["PM_knee"]
    pm_o = coopt["coopt_only_xs"]["PM_knee"]
    inh_pm = coopt["inheritance"]["P_M_R_star_knee"]
    pm_s_nat = _collect_per_mach(step8, "P_M_S_star_knee", legacy)
    pf_s_nat = _collect_per_mach(step8, "P_F_S_star_knee", legacy)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.0))
    fig.subplots_adjust(left=0.055, right=0.945, top=0.855, bottom=0.162, wspace=0.32)

    # (a) K_A vs J_C
    ax = axes[0]
    sc = ax.scatter(
        [r["K_A"] for r in pm_p], [r["J_C"] for r in pm_p],
        c=[100 * r["J_S"] for r in pm_p], cmap="plasma_r", s=34, alpha=0.9,
        label=r"$P_M^S$ 凸包内前沿（色标 $J_S^S$%）",
    )
    ax.scatter([r["K_A"] for r in pf_p], [r["J_C"] for r in pf_p], color="none", edgecolors=C_BLUE, marker="s", s=38, lw=1.1, label=r"$P_F^S$ 固定前沿")
    ax.scatter([pm_k["K_A"]], [pm_k["J_C"]], color=C_RED, marker="*", s=185, edgecolors="k", lw=0.7, label=r"$P_M^{S*}$ 采用解", zorder=6)
    ax.scatter([pf_k["K_A"]], [pf_k["J_C"]], color=C_BLUE, marker="D", s=62, edgecolors="k", lw=0.7, label=r"$P_F^{S*}$ 拐点", zorder=5)
    ax.scatter([pm_o["K_A"]], [pm_o["J_C"]], color=C_ORANGE, marker="^", s=68, edgecolors="k", lw=0.7, label=r"仅调结构 $P_M^{S,\mathrm{only}*}$", zorder=5)
    ax.scatter([inh_pm["elastic"]["K_A"]], [inh_pm["elastic"]["J_C"]], color=C_GRAY, marker="x", s=72, lw=2.0, label=r"第 3 章继承 $P_M^{R*}$")
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$J_S^S$ (%)", fontsize=8.2)
    ax.set_xlabel(r"五马赫气动效率 $K_A$（越大越优）")
    ax.set_ylabel(r"五马赫闭环跟踪误差 $J_C$（越小越优）")
    ax.set_title("(a) 气动—控制帕累托前沿投影（61 凸包内）", loc="left", pad=7)
    ax.legend(loc="best", fontsize=6.9)

    # (b) K_A vs J_S^S 叠加原生回代
    ax = axes[1]
    ax.scatter([r["K_A"] for r in pm_p], [100 * r["J_S"] for r in pm_p], color=C_TEAL, alpha=0.68, s=30, label=r"$P_M^S$ 代理前沿")
    ax.scatter([r["K_A"] for r in pf_p], [100 * r["J_S"] for r in pf_p], color=C_BLUE, marker="s", alpha=0.68, s=30, label=r"$P_F^S$ 代理前沿")
    ax.scatter([pm_k["K_A"]], [100 * pm_k["J_S"]], color=C_RED, marker="*", s=170, edgecolors="k", label=r"$P_M^{S*}$ 代理采用解", zorder=6)
    ax.scatter([cl8["P_M_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pm_s_nat)], color="#f1c40f", marker="P", s=105, edgecolors="k", label=r"$P_M^{S*}$ 原生回代", zorder=7)
    ax.scatter([pf_k["K_A"]], [100 * pf_k["J_S"]], color=C_BLUE, marker="D", s=58, edgecolors="k", label=r"$P_F^{S*}$ 代理拐点", zorder=5)
    ax.scatter([cl8["P_F_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pf_s_nat)], color="#17becf", marker="P", s=95, edgecolors="k", label=r"$P_F^{S*}$ 原生回代", zorder=7)
    ax.set_xlabel(r"五马赫气动效率 $K_A$（越大越优）")
    ax.set_ylabel(r"最大无量纲翼尖静挠度 $J_S^S$ (%)（越小越优）")
    ax.set_title("(b) 气动—静刚度前沿与 Step 8 原生重合度", loc="left", pad=7)
    ax.legend(loc="best", fontsize=7.0)

    # (c) 独立重整定 x_c 下的 2×2 因子原生机理分解
    ax = axes[2]
    if not legacy and step8.get("factorial_native_closedloop"):
        fac_nat = step8["factorial_native_closedloop"]
        legs = [
            ("弹性基准\n$x_{s0},x_w^0$", fac_nat["factorial_elast_xs0_xns0"], C_GRAY),
            ("仅轻量化\n$x_s^{S*},x_w^0$", fac_nat["factorial_elast_xsstar_xns0"], C_BLUE),
            ("仅前移质心\n$x_{s0},x_w^{S*}$", fac_nat["factorial_elast_xs0_xnsstar"], C_PURPLE),
            ("联合采用\n$x_s^{S*},x_w^{S*}$", cl8["P_M_S_star_knee"], C_TEAL),
        ]
        ka_n = [float(x[1]["K_A"]) for x in legs]
        jc_n = [float(x[1]["J_C"]) for x in legs]
        cn4 = [float(next(r for r in x[1]["per_mach"] if abs(r["Mach"] - 4.0) < 0.1)["Cn_beta_dynamic"]) for x in legs]
        xd = np.arange(len(legs))
        ax.bar(xd - 0.17, ka_n, width=0.33, color=[x[2] for x in legs], alpha=0.88, label=r"原生 $K_A$（左轴，全 5/5 R1）")
        ax.set_ylim(1.095, 1.142)
        for xi, kv in enumerate(ka_n):
            ax.text(xi - 0.17, kv + 0.0008, f"{kv:.4f}", ha="center", va="bottom", fontsize=7.1, color="#1a222b", zorder=9)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(xd + 0.17, jc_n, "o-", color=C_RED, lw=1.7, ms=5.5, label=r"原生 $J_C$（右轴，越小越优）")
        for xi, jv in enumerate(jc_n):
            ax2.text(xi + 0.17, jv - 0.00055, f"{jv:.4f}", ha="center", va="top", fontsize=7.1, color=C_RED,
                     bbox=dict(facecolor="white", edgecolor="#f5c6cb", alpha=0.92, pad=0.8, lw=0.5), zorder=8)
        ax2.set_ylim(0.1665, 0.1818)
        ax.set_xticks(xd, [x[0] for x in legs], fontsize=7.8)
        ax.set_ylabel(r"原生综合气动效率 $K_A$")
        ax2.set_ylabel(r"原生闭环跟踪代价 $J_C$")
        d_xs_ka, d_xw_ka, d_jt_ka = ka_n[1] - ka_n[0], ka_n[2] - ka_n[0], ka_n[3] - ka_n[0]
        d_int_ka = d_jt_ka - d_xs_ka - d_xw_ka
        d_xs_jc, d_jt_jc = jc_n[1] - jc_n[0], jc_n[3] - jc_n[0]
        ax.text(
            0.03, 0.96,
            rf"$\Delta_{{x_s}}K_A={d_xs_ka:+.4f},\ \Delta_{{x_w}}K_A={d_xw_ka:+.4f}$"
            + "\n"
            + rf"$\Delta_{{\mathrm{{joint}}}}K_A={d_jt_ka:+.4f},\ \Delta_{{\mathrm{{int}}}}={d_int_ka:+.4f}$"
            + "\n"
            + rf"$\Delta_{{x_s}}J_C={d_xs_jc:+.4f},\ \Delta_{{\mathrm{{joint}}}}J_C={d_jt_jc:+.4f}$"
            + "\n"
            + rf"Ma 4 $C_{{n\beta,\mathrm{{dyn}}}}: {cn4[0]:+.3f}\rightarrow{cn4[3]:+.3f}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="#1e293b",
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", alpha=0.94, pad=2.2), zorder=9,
        )
        ax.set_title(r"(c) 独立重调 $x_c$ 的原生 $2\times2$ 因子分解", loc="left", pad=7)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.5)
    else:
        dec = coopt["decomposition"]
        d_keys = ["rigid_xs0_xns0", "elast_xs0_xns0", "elast_xsonly_xns0", "elast_xsstar_xns0", "elast_xs0_xnsstar", "elast_xsstar_xnsstar"]
        d_lbls = ["①刚性\n基准", "②弹性\n$x_{s0},x_w^R$", "③弹性\n$x_s^{\\mathrm{only}},x_w^R$", "④弹性\n$x_s^S,x_w^R$", "⑤弹性\n$x_{s0},x_w^S$", "⑥弹性\n$x_s^S,x_w^S$"]
        ka_d = [dec[k]["K_A"] for k in d_keys]
        sig_d = [100 * dec[k]["max_stress_ratio"] for k in d_keys]
        xd = np.arange(len(d_keys))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax.bar(xd - 0.16, sig_d, width=0.34, color=[C_GRAY, C_RED, C_ORANGE, C_BLUE, C_PURPLE, C_TEAL], alpha=0.86, label="最大 2.5g 应力比 (%)")
        ax.axhline(100.0, color=C_RED, ls="--", lw=1.15, label="100% 热强度红线")
        ax2.plot(xd + 0.16, ka_d, "ko-", lw=1.5, ms=5.0, label=r"综合升阻比 $K_A$（右轴）")
        ax.set_xticks(xd, d_lbls, fontsize=7.5)
        ax.set_ylim(0, 155.0)
        ax.set_ylabel("最大 2.5g 应力占许用值比例 (%)")
        ax2.set_ylabel(r"综合气动效率 $K_A$")
        ax.set_title("(c) 同构型同控制下六路耦合机理分解", loc="left", pad=7)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, fontsize=7.0)

    fig.suptitle("第 4 章锁定共享轻量化硬件三目标协同前沿与原生 2×2 因子物理机理分解", y=0.965, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch4_03_coopt_pareto_and_decomposition", dpi)


# =====================================================================
# 图 4-4：凸包内静气弹变构律迁移（前缘后掠角 Λ_o）、静变形、三舵效率与裕度
# =====================================================================
def plot_fig_4_04(out_dir: Path, data: dict, dpi: int, legacy: bool = False) -> dict:
    coopt = data["coopt"]
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]
    pf_k, pm_k = coopt["coopt_joint"]["PF_knee"], coopt["coopt_joint"]["PM_knee"]
    inh_pm = coopt["inheritance"]["P_M_R_star_knee"]
    pm_s_nat = _collect_per_mach(step8, "P_M_S_star_knee", legacy)
    pf_s_nat = _collect_per_mach(step8, "P_F_S_star_knee", legacy)

    ch3_pm = data["ch3"]["strategies"]["P_M_R_star_knee"]["per_mach"]
    xm_r = np.array([[r["x_m"]["m_wing_SF_deg"], r["x_m"]["m_wing_TW_deg"], hl_mm_to_sweep_deg(r["x_m"]["m_wing_HL"])] for r in ch3_pm])
    xm_s = np.array([[r["x_m"][0], r["x_m"][1], hl_mm_to_sweep_deg(r["x_m"][2])] for r in pm_k["per_mach"]])
    xm_pf = np.array([pf_k["per_mach"][0]["x_m"][0], pf_k["per_mach"][0]["x_m"][1], hl_mm_to_sweep_deg(pf_k["per_mach"][0]["x_m"][2])])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.9))
    fig.subplots_adjust(left=0.072, right=0.92, top=0.905, bottom=0.075, wspace=0.33, hspace=0.36)
    xm = np.arange(5)

    # (a) 变构律迁移（全部角度表述：Γ_o, θ_tw, Λ_o）
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for j, sym, col_c, mk in ((0, r"\Gamma_o", C_BLUE, "o"), (1, r"\theta_{\mathrm{tw}}", C_RED, "s"), (2, r"\Lambda_o", C_TEAL, "^")):
        tgt = ax2 if j == 2 else ax
        for arr, ls, tag in ((xm_r, "--", "R"), (xm_s, "-", "S")):
            tgt.plot(
                xm, arr[:, j], marker=mk, ls=ls, color=col_c, lw=1.6,
                mfc="white" if tag == "R" else col_c, mew=1.2,
                label=rf"${sym}$ ($P_M^{{{tag}*}}$)",
            )
        tgt.axhline(xm_pf[j], color=col_c, ls=":", lw=1.2, label=rf"${sym}$ ($P_F^{{S*}}$)")
    ax.set_xticks(xm, MACH_LABELS)
    ax.set_ylabel(r"外翼上反 $\Gamma_o$ / 翼尖扭转 $\theta_{\mathrm{tw}}\ (^\circ)$")
    ax2.set_ylabel(r"外翼前缘后掠角 $\Lambda_o\ (^\circ)$")
    if not legacy:
        ax.set_ylim(-24, 32)
        ax.set_yticks([-20, -10, 0, 10, 20])
        ax2.set_ylim(56.5, 74.5)
        ax2.set_yticks([57.17, 60, 64, 68.90])
    else:
        ax.set_ylim(-44, 34)
        ax.set_yticks([-40, -20, 0, 20])
        ax2.set_ylim(55.5, 74.5)
        ax2.set_yticks([57.17, 60, 64, 68.90])
    ax.set_title("(a) 61 凸包约束下变构律迁移（后掠以 $\\Lambda_o$ 表示）", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=3, loc="upper center", fontsize=6.7)

    # (b) 翼尖静挠度与纯弹性扭转
    ax = axes[0, 1]
    w_inh = [1000 * abs(r["w_tip_m"]) for r in inh_pm["elastic"]["per_mach"]]
    w_pf = [float(r["w_tip_mm"]) for r in pf_s_nat]
    w_pm = [float(r["w_tip_mm"]) for r in pm_s_nat]
    tw_pm = [abs(float(r["twist_deg"])) for r in pm_s_nat]
    ax.bar(xm - 0.24, w_inh, width=0.23, color=C_GRAY, alpha=0.78, label=r"第 3 章继承 $P_M^{R*}$（$x_{s0}$）")
    ax.bar(xm, w_pf, width=0.23, color=C_BLUE, alpha=0.84, label=r"第 4 章固定 $P_F^{S*}$（原生）")
    ax.bar(xm + 0.24, w_pm, width=0.23, color=C_TEAL, alpha=0.88, label=r"第 4 章变构 $P_M^{S*}$（原生）")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm, tw_pm, "k^--", lw=1.4, ms=5.5, label=r"$P_M^{S*}$ 纯弹性翼尖扭转 $|\Delta\theta_{\mathrm{tip,el}}|$")
    ax.set_xticks(xm, MACH_LABELS)
    ax.set_ylabel("翼尖静挠度 $w_{\\mathrm{tip}}$ (mm)")
    ax2.set_ylabel(r"纯弹性翼尖扭转角 $|\Delta\theta_{\mathrm{tip,el}}|\ (^\circ)$")
    ax.set_ylim(0, max(w_inh + w_pf + w_pm) * 1.32)
    ax2.set_ylim(0, 0.34 if not legacy else 0.60)
    ax.set_title("(b) 五马赫静气弹翼尖挠度与纯弹性扭转抑制", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3)

    # (c) 三舵静气弹效率与配平升降舵
    ax = axes[1, 0]
    pm_cl_nat = cl8["P_M_S_star_knee"]["per_mach"]
    pf_cl_nat = cl8["P_F_S_star_knee"]["per_mach"]
    ax.plot(xm, [r["eta_de"] for r in pm_cl_nat], "o-", color=C_BLUE, lw=1.7, label=r"$P_M^{S*}$ 升降舵 $\eta_{\delta_e}$")
    ax.plot(xm, [r["eta_da"] for r in pm_cl_nat], "s-", color=C_TEAL, lw=1.7, label=r"$P_M^{S*}$ 副翼 $\eta_{\delta_a}$")
    ax.plot(xm, [r["eta_da"] for r in pf_cl_nat], "s--", color=C_ORANGE, mfc="white", mew=1.2, label=r"$P_F^{S*}$ 副翼 $\eta_{\delta_a}$")
    ax.plot(xm, [r["eta_dr"] for r in pm_cl_nat], "^-", color=C_PURPLE, lw=1.7, label=r"$P_M^{S*}$ 方向舵 $\eta_{\delta_r}$")
    ax.axhline(0.60, color=C_RED, ls=":", lw=1.2, label="弹性舵效下限 0.60")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xm, [r["trim_elevator_deg"] for r in pm_cl_nat], width=0.34, color=C_GRAY, alpha=0.30, label=r"$P_M^{S*}$ 配平舵偏 $\delta_e\ (^\circ)$")
    ax2.axhline(20.0, color=C_GRAY, ls="--", lw=0.9, label=r"配平边界 $\pm20^\circ$")
    ax2.axhline(-20.0, color=C_GRAY, ls="--", lw=0.9)
    ax.set_xticks(xm, MACH_LABELS)
    ax.set_ylim(0.54, 1.34)
    ax.set_yticks([0.6, 0.8, 1.0])
    ax2.set_ylim(-25, 36)
    ax2.set_yticks([-20, -10, 0, 10, 20])
    ax.set_ylabel("静气弹舵效保持系数")
    ax2.set_ylabel(r"配平升降舵偏角 $\delta_{e,\mathrm{trim}}\ (^\circ)$")
    ax.set_title("(c) 原生三舵静气弹效率保持与配平升降舵", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=2, loc="upper center", fontsize=6.8)

    # (d) 闭环稳定裕度
    ax = axes[1, 1]
    ax.bar(xm - 0.17, [r["GM_min_db"] for r in pf_cl_nat], width=0.32, color=C_BLUE, alpha=0.80, label=r"$P_F^{S*}$ 最小 GM (dB)")
    ax.bar(xm + 0.17, [r["GM_min_db"] for r in pm_cl_nat], width=0.32, color=C_TEAL, alpha=0.88, label=r"$P_M^{S*}$ 最小 GM (dB)")
    ax.axhline(6.0, color=C_RED, ls="--", lw=1.2, label="GM 下限 6 dB")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm, [r["PM_min_deg"] for r in pf_cl_nat], "s--", color=C_NAVY, mfc="white", lw=1.3, label=r"$P_F^{S*}$ 最小 PM $(^\circ)$")
    ax2.plot(xm, [r["PM_min_deg"] for r in pm_cl_nat], "ko-", lw=1.6, label=r"$P_M^{S*}$ 最小 PM $(^\circ)$")
    ax2.axhline(45.0, color="#333333", ls=":", lw=1.1, label=r"PM 下限 $45^\circ$")
    ax.set_xticks(xm, MACH_LABELS)
    ax.set_ylim(0, 19.5)
    ax2.set_ylim(38, 69)
    ax.set_ylabel("三通道最小增益裕度 GM (dB)")
    ax2.set_ylabel(r"三通道最小相位裕度 PM $(^\circ)$")
    ax.set_title("(d) 原生静气弹闭环三通道 BTT 稳定裕度", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=2, loc="upper center", fontsize=6.8)

    fig.suptitle("第 4 章凸包内静气弹最优变构规律（后掠角 $\\Lambda_o$）、静变形控制、三舵效率与稳定裕度", y=0.968, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch4_04_morph_schedule_and_margins", dpi)


# =====================================================================
# 图 4-5：第 4 章 6 组采用连续构型原生三维外形画廊（角度表述）
# =====================================================================
def plot_fig_4_05(out_dir: Path, handoff: dict, configs: list, meshes_data: dict, base_mesh, dpi: int) -> dict:
    hw = handoff["adopted_shared_hardware"]
    scales = hw["x_s_S_star"]
    x_ns = float(hw["x_w_S_star_m"])
    m_tot = float(hw["total_mass_kg"])
    dm = float(hw["delta_bare_mass_kg"])

    fig = plt.figure(figsize=(17.0, 9.8), facecolor="white")
    fig.suptitle(
        "第 4 章静气弹协同优化 6 组采用连续变构外形原生三维对比（相对基准 $\\mathrm{M00}_{\\mathrm{ref}}$）",
        fontsize=13.2, y=0.978,
    )
    fig.text(
        0.47, 0.942,
        rf"共享硬件：$x_s^{{S*}}=[{scales['wi']:.3f},\,{scales['wo']:.3f},\,{scales['tail']:.3f},\,{scales['wr']:.3f}]$（净减重 ${dm:+.1f}\ \mathrm{{kg}}$），"
        rf"真实框站位 $x_w^{{S*}}={x_ns:.4f}\ \mathrm{{m}}$，总质量 {m_tot:,.1f} kg   |   三元组 $(\Gamma_o,\ \theta_{{\mathrm{{tw}}}},\ \Lambda_o)$ 均为角度表述",
        ha="center", fontsize=8.9, color="#303840",
    )
    handles = [
        Line2D([], [], color="#1f2933", ls=(0, (5, 3)), lw=1.5, label=r"基准 $\mathrm{M00}_{\mathrm{ref}}$ 外翼轮廓"),
        Patch(facecolor="#c6d0db", edgecolor="#7f8b98", lw=0.6, label=r"固定机身与内翼（位移 $< 20\ \mathrm{mm}$）"),
        Patch(facecolor="#b12a90", edgecolor="none", label=r"变构翼面（按节点位移 $\Vert\Delta\mathbf{r}\Vert$ 着色）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 0.916), ncol=3, frameon=False, fontsize=9.1)

    base_xyz = meshes_data["M00_ref"]["xyz"]
    conn = base_mesh.connectivity
    reg = base_mesh.region_ids
    all_pts = np.vstack([rec["xyz"] for rec in meshes_data.values()])
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    span = upper - lower

    elev, azim = 28.0, -132.0
    base_polylines = _outline_3d_polylines(base_xyz, conn, reg, (6, 7, 10, 11), elev, azim)
    vmax = max(2500.0, float(np.ceil(max(float(rec["norms_mm"].max()) for rec in meshes_data.values()) / 500.0) * 500.0))
    fixed_thresh = 20.0
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_under("#c6d0db")
    norm = Normalize(fixed_thresh, vmax)

    panel_cfgs = [c for c in configs if c["key"] != "M00_ref"]
    cn_titles = [
        r"(a) 固定最优 $P_F^{S*}$（全五马赫共用）",
        r"(b) 逐工况变构 $P_M^{S*}$ — Ma 0.6",
        r"(c) 逐工况变构 $P_M^{S*}$ — Ma 1.4",
        r"(d) 逐工况变构 $P_M^{S*}$ — Ma 4.0",
        r"(e) 逐工况变构 $P_M^{S*}$ — Ma 8.0",
        r"(f) 逐工况变构 $P_M^{S*}$ — Ma 12.0",
    ]
    col_x = (0.072, 0.354, 0.636)
    row_y = (0.448, 0.042)
    w, h = 0.252, 0.330

    for idx, (cfg, p_title) in enumerate(zip(panel_cfgs, cn_titles)):
        r, c = divmod(idx, 3)
        ax = fig.add_axes((col_x[c], row_y[r], w, h), projection="3d")
        rec = meshes_data[cfg["key"]]
        xyz, norms = rec["xyz"], rec["norms_mm"]
        fc = _shaded_face_colors(xyz, conn, norms, cmap, norm, fixed_thresh_mm=fixed_thresh)
        poly = Poly3DCollection(xyz[conn - 1], facecolors=fc, edgecolors="none", antialiased=False, zorder=2)
        ax.add_collection3d(poly)
        for pts in base_polylines:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#1f2933", lw=1.15, ls=(0, (5, 3)), alpha=0.9, zorder=5)
        for setter, lo, hi, ext in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper, span):
            setter(lo - 0.025 * ext, hi + 0.025 * ext)
        ax.set_box_aspect(span, zoom=1.15)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        for axis, lbl in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("X (m)", "Y (m)", "Z (m)")):
            axis.set_major_locator(MaxNLocator(3))
            axis.set_pane_color((0.985, 0.99, 0.995, 1.0))
            axis.label.set_text(lbl)
            axis.label.set_fontsize(8.0)
            axis.labelpad = -1.0 if lbl == "Z (m)" else 1.5
        ax.tick_params(labelsize=7.5, pad=0.5)
        ax.set_zlim(-2.8, 3.6)
        ax.set_zticks([-2, 0, 2])
        ax.grid(False)

        sf, tw, hl = cfg["params"]
        lam = hl_mm_to_sweep_deg(hl)
        dlam = lam - SWEEP0_DEG
        m = cfg["metrics"]
        if cfg["key"] == "PF_knee":
            perf_str = rf"$K_A={m['K_A']:.4f},\ J_S^S={100*m['J_S']:.2f}\%,\ J_C={m['J_C']:.4f}$"
        else:
            perf_str = rf"$L/D={m['LD']:.2f},\ \delta_e={m['trim_elevator_deg']:+.1f}^\circ,\ w_{{\mathrm{{tip}}}}={m['w_tip_mm']:.1f}\ \mathrm{{mm}}$"

        fig.text(col_x[c] + 0.5 * w, row_y[r] + h + 0.048, p_title, ha="center", va="bottom", fontsize=10.0, color="#1a222b")
        fig.text(
            col_x[c] + 0.5 * w, row_y[r] + h + 0.002,
            rf"$\Gamma_o={sf:+.2f}^\circ,\ \theta_{{\mathrm{{tw}}}}={tw:+.2f}^\circ,\ \Lambda_o={lam:.2f}^\circ\ ({dlam:+.2f}^\circ)$"
            + "\n" + perf_str,
            ha="center", va="bottom", fontsize=7.9, linespacing=1.24, color="#3a4450",
        )

    cax = fig.add_axes((0.922, 0.135, 0.014, 0.68))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, extend="min")
    ticks = [20] + list(range(500, int(vmax) + 1, 500))
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([str(t) for t in ticks])
    cbar.set_label(r"相对基准 $\mathrm{M00}_{\mathrm{ref}}$ 表面节点位移 $\Vert\Delta\mathbf{r}\Vert$ (mm)", fontsize=9.2, labelpad=7)
    fig.text(
        0.47, 0.010,
        "BASIC 坐标系 (m)，1:1 正交投影（无变形放大），基于严格对称化原生 Sculptor 3.8 表面网格（7,407 节点 / 14,810 三角面片）。",
        ha="center", fontsize=8.5, color="#4a5560",
    )
    return export_figure(fig, out_dir, "fig_ch4_05_morph_geometry_3d_gallery", dpi, tight=False)


# =====================================================================
# 图 4-6：第 4 章三视图叠加、前机身框质心前移与外翼局部轮廓放大
# =====================================================================
def plot_fig_4_06(out_dir: Path, handoff: dict, configs: list, meshes_data: dict, base_mesh, dpi: int) -> dict:
    fig, axes = plt.subplots(3, 2, figsize=(15.4, 11.4))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.085, top=0.845, wspace=0.20, hspace=0.45)

    hw = handoff["adopted_shared_hardware"]
    x_s = float(hw["x_w_S_star_m"])
    x_r = float(handoff["ablation_structure_only_hardware"]["x_w_R_star_m"])
    shift_m = x_r - x_s

    cn_labels = [
        r"基准 $\mathrm{M00}_{\mathrm{ref}}$",
        r"固定最优 $P_F^{S*}$",
        r"$P_M^{S*}$ Ma 0.6", r"$P_M^{S*}$ Ma 1.4", r"$P_M^{S*}$ Ma 4.0", r"$P_M^{S*}$ Ma 8.0", r"$P_M^{S*}$ Ma 12.0",
    ]
    handles = [Line2D([], [], color=c["color"], ls=c["linestyle"], lw=1.6, label=lbl) for c, lbl in zip(configs, cn_labels)]
    handles += [
        Line2D([], [], marker="^", ls="none", color="#222222", mfc="none", ms=7, label=rf"第 3 章质心站位 $x_w^{{R*}}={x_r:.3f}\ \mathrm{{m}}$"),
        Line2D([], [], marker="^", ls="none", color="#222222", mfc="#f2c14e", ms=7, label=rf"第 4 章前移框站位 $x_w^{{S*}}={x_s:.4f}\ \mathrm{{m}}$"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=False, fontsize=8.4)
    fig.text(
        0.5, 0.875,
        rf"4000 kg 非结构载荷前移 {shift_m:.3f} m（$x_w^{{R*}}={x_r:.3f}\ \mathrm{{m}} \rightarrow$ 真实机身框站位 $x_w^{{S*}}={x_s:.4f}\ \mathrm{{m}}$）；V 尾与开槽方向舵保持几何固定",
        ha="center", fontsize=9.1, color="#2d3748",
    )

    conn = base_mesh.connectivity
    wing = conn[base_mesh.region_ids == 11]
    base_xyz = meshes_data["M00_ref"]["xyz"]
    wing_nodes = np.unique(wing) - 1
    tip_y = np.max(base_xyz[wing_nodes, 1])
    tip = wing[np.max(base_xyz[wing - 1, 1], axis=1) >= tip_y - 0.35]

    panels = [
        ((0, 1), conn, "(a) 全机俯视图叠加（XY 平面）", "纵向坐标 $X$ (m)", "展向坐标 $Y$ (m)"),
        ((0, 2), conn, "(b) 全机侧视图叠加（XZ 平面）", "纵向坐标 $X$ (m)", "垂向坐标 $Z$ (m)"),
        ((1, 2), conn, "(c) 全机正视图叠加（YZ 平面）", "展向坐标 $Y$ (m)", "垂向坐标 $Z$ (m)"),
        ((0, 1), wing, "(d) 局部放大 I：右外翼前缘后掠角变化（XY 平面）", "纵向坐标 $X$ (m)", "展向坐标 $Y$ (m)"),
        ((0, 2), tip, "(e) 局部放大 II：右翼尖几何扭转轮廓（XZ 平面）", "纵向坐标 $X$ (m)", "垂向坐标 $Z$ (m)"),
        ((1, 2), wing, "(f) 局部放大 III：右外翼上反/下反折转（YZ 平面）", "展向坐标 $Y$ (m)", "垂向坐标 $Z$ (m)"),
    ]
    for ax, (dims, tris, title, xl, yl) in zip(axes.flat, panels):
        pts_all = []
        for c in configs:
            xyz = meshes_data[c["key"]]["xyz"]
            geom = _silhouette_2d(xyz, tris, dims)
            _plot_silhouette_rings(ax, geom, c["color"], c["linestyle"], 1.35, 3)
            pts_all.append(xyz[np.unique(tris) - 1][:, dims])
        all_p = np.vstack(pts_all)
        lo, hi = all_p.min(axis=0), all_p.max(axis=0)
        pad = np.maximum(0.08 * (hi - lo), 0.08)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left", pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if tris is conn and dims[0] == 0:
            for x_pos, fill in ((x_r, "none"), (x_s, "#f2c14e")):
                ax.plot(x_pos, 0, marker="^", color="#222222", mfc=fill, ms=7, zorder=8)

    params = np.asarray([c["params"] for c in configs if c["key"] != "M00_ref"])
    sweeps = hl_mm_to_sweep_deg(params[:, 2])
    fig.text(
        0.5, 0.025,
        rf"第 4 章采用变构角包络（全 61 凸包内）：外翼上反 $\Gamma_o \in [{params[:,0].min():.2f}^\circ,\,{params[:,0].max():.2f}^\circ]$；"
        rf"翼尖扭转 $\theta_{{\mathrm{{tw}}}} \in [{params[:,1].min():.2f}^\circ,\,{params[:,1].max():.2f}^\circ]$；"
        rf"前缘后掠角 $\Lambda_o \in [{sweeps.min():.2f}^\circ,\,{sweeps.max():.2f}^\circ]$（基准 $57.17^\circ$）。",
        ha="center", fontsize=8.9, color="#2d3748",
    )
    fig.suptitle("第 4 章采用连续构型等比例三视图叠加、前机身框质心前移与外翼局部变形放大", y=0.98, fontsize=12.6)
    return export_figure(fig, out_dir, "fig_ch4_06_morph_geometry_three_view_overlay", dpi)


# =====================================================================
# 图 4-7：Step 8 原生 Sculptor + 对称 Nastran 回代闭合精度
# =====================================================================
def plot_fig_4_07(out_dir: Path, data: dict, dpi: int, legacy: bool = False) -> dict:
    coopt = data["coopt"]
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]
    pf_k, pm_k = coopt["coopt_joint"]["PF_knee"], coopt["coopt_joint"]["PM_knee"]
    pm_s_nat = _collect_per_mach(step8, "P_M_S_star_knee", legacy)
    pf_s_nat = _collect_per_mach(step8, "P_F_S_star_knee", legacy)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.86, bottom=0.145, wspace=0.25)

    ax = axes[0]
    for tag, sl, nl, col_c, mk in (
        (r"$P_F^{S*}$ 固定最优", pf_k["per_mach"], pf_s_nat, C_BLUE, "s"),
        (r"$P_M^{S*}$ 变构最优", pm_k["per_mach"], pm_s_nat, C_TEAL, "o"),
    ):
        s_sig = [float(r["sigma_max_mpa"]) for r in sl]
        n_sig = [_stress_mpa(r["stress"], legacy) for r in nl]
        ax.scatter(n_sig, s_sig, s=58, color=col_c, marker=mk, edgecolors="k", lw=0.6, label=f"{tag}（5 马赫 2.5g 应力）")
    vals = [float(r["sigma_max_mpa"]) for k in (pf_k, pm_k) for r in k["per_mach"]] + [_stress_mpa(r["stress"], legacy) for r in pf_s_nat + pm_s_nat]
    lo_c, hi_c = min(vals) * 0.90, max(vals) * 1.08
    ax.plot([lo_c, hi_c], [lo_c, hi_c], "k--", lw=1.1, label="理想吻合线")
    ax.set_xlim(lo_c, hi_c)
    ax.set_ylim(lo_c, hi_c)
    ax.set_xlabel("原生对称 SOL101 面积加权 p99.5 应力 (MPa)" if not legacy else "原生 Sculptor + SOL101 回代应力 (MPa)")
    ax.set_ylabel("7 维柔度代理预测应力 (MPa)")
    ax.set_title("(a) 连续最优解 2.5g 机动应力代理—原生一致性", loc="left", pad=7)
    ax.legend(loc="upper left", fontsize=8.0)

    ax = axes[1]
    def _rel(a: float, b: float) -> float:
        return 100.0 * abs(a - b) / max(abs(b), 1e-9)

    err_pf = [
        _rel(pf_k["K_A"], cl8["P_F_S_star_knee"]["K_A"]),
        _rel(pf_k["J_S"], max(r["J_Sk"] for r in pf_s_nat)),
        _rel(pf_k["J_C"], cl8["P_F_S_star_knee"]["J_C"]),
        _rel(max(r["sigma_max_mpa"] for r in pf_k["per_mach"]), max(_stress_mpa(r["stress"], legacy) for r in pf_s_nat)),
    ]
    err_pm = [
        _rel(pm_k["K_A"], cl8["P_M_S_star_knee"]["K_A"]),
        _rel(pm_k["J_S"], max(r["J_Sk"] for r in pm_s_nat)),
        _rel(pm_k["J_C"], cl8["P_M_S_star_knee"]["J_C"]),
        _rel(max(r["sigma_max_mpa"] for r in pm_k["per_mach"]), max(_stress_mpa(r["stress"], legacy) for r in pm_s_nat)),
    ]
    xe = np.arange(4)
    ax.bar(xe - 0.18, err_pf, width=0.34, color=C_BLUE, alpha=0.88, label=r"$P_F^{S*}$ 固定方案回代偏差")
    ax.bar(xe + 0.18, err_pm, width=0.34, color=C_TEAL, alpha=0.88, label=r"$P_M^{S*}$ 变构方案回代偏差")
    for xi, (ep, em) in enumerate(zip(err_pf, err_pm)):
        ax.text(xi - 0.18, ep + 0.14, f"{ep:.2f}%", ha="center", va="bottom", fontsize=8.0, color=C_NAVY)
        ax.text(xi + 0.18, em + 0.14, f"{em:.2f}%", ha="center", va="bottom", fontsize=8.0, color=C_TEAL)
    ax.set_xticks(xe, [r"气动效率 $K_A$", r"翼尖挠度 $J_S^S$", r"控制代价 $J_C$", r"峰值应力 $\sigma_{\mathrm{aw,p99.5}}$"])
    ax.set_ylabel("代理相对原生回代绝对偏差 (%)")
    ax.set_ylim(0, max(7.8, max(err_pf + err_pm) * 1.38))
    ax.set_title("(b) Step 8 全目标原生 Nastran 回代闭合偏差", loc="left", pad=7)
    ax.legend(loc="upper left", fontsize=7.9)
    if not legacy:
        pm_ret = sum(1 for r in cl8["P_M_S_star_knee"]["per_mach"] if r.get("native_controller_retuned"))
        ax.text(
            0.03, 0.72,
            f"$P_M^{{S*}}$ 零重调闭合（{pm_ret}/5 重调）\n全马赫 $177^\\circ\\mathrm{{C}}$ 热浸透 0/5 重调通过",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color="#1e293b",
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", alpha=0.92, pad=2.5),
        )

    fig.suptitle("第 4 章 Step 8 连续最优解原生 Sculptor + 对称 Nastran 静气弹与强度回代闭合精度", y=0.965, fontsize=12.2)
    return export_figure(fig, out_dir, "fig_ch4_07_step8_native_backsub_closure", dpi)


# =====================================================================
# 图 4-8：第 4 章五马赫三通道 14 状态非线性 BTT 原生回代时域响应
# =====================================================================
def plot_fig_4_08(out_dir: Path, results_dir: Path, dpi: int) -> dict:
    grouped: dict[tuple[str, float, str], list[dict[str, str]]] = {}
    with (results_dir / "selected_trajectories_native.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            grouped.setdefault((row["strategy"], float(row["Mach"]), row["trial"]), []).append(row)

    fig, axes = plt.subplots(5, 5, figsize=(16.5, 12.2), sharex="col")
    fig.subplots_adjust(left=0.064, right=0.985, bottom=0.06, top=0.872, wspace=0.26, hspace=0.36)

    styles = [("M00_ref_on_S", C_GRAY, "-."), ("P_F_S_star_knee", C_BLUE, "-"), ("P_M_S_star_knee", C_TEAL, "-")]
    ylabels = [
        r"俯仰攻角 $\Delta\alpha\ (^\circ)$",
        r"升降舵偏角 $\delta_e\ (^\circ)$",
        r"滚转角 $\Delta\phi\ (^\circ)$",
        r"侧滑角 $\beta\ (^\circ)$",
        r"副翼 $\delta_a$ / 方向舵 $\delta_r\ (^\circ)$",
    ]
    for col, ma in enumerate(MACHS):
        ends = []
        for si, (name, col_c, ls) in enumerate(styles):
            for trial in ("pitch", "roll"):
                rows = sorted(grouped[(name, ma, trial)], key=lambda r: float(r["time_s"]))
                v = lambda k: np.asarray([float(r[k]) for r in rows])
                t = v("time_s")
                ends.append(float(t[-1]))
                if trial == "pitch":
                    axes[0, col].plot(t, np.degrees(v("alpha_rad") - v("trim_alpha_rad")), color=col_c, ls=ls, lw=1.5 if si else 1.2)
                    axes[1, col].plot(t, np.degrees(v("elevator_rad")), color=col_c, ls=ls, lw=1.5 if si else 1.2)
                    if si == 0:
                        axes[0, col].plot(t, 2.0 * v("command_fraction"), "k:", lw=1.2)
                else:
                    axes[2, col].plot(t, np.degrees(v("phi_rad") - v("trim_phi_rad")), color=col_c, ls=ls, lw=1.5 if si else 1.2)
                    axes[3, col].plot(t, np.degrees(v("beta_rad")), color=col_c, ls=ls, lw=1.5 if si else 1.2)
                    axes[4, col].plot(t, np.degrees(v("aileron_rad")), color=col_c, ls="-." if si == 0 else "-", lw=1.35)
                    axes[4, col].plot(t, np.degrees(v("rudder_rad")), color=col_c, ls="--", lw=1.35)
                    if si == 0:
                        axes[2, col].plot(t, 5.0 * v("command_fraction"), "k:", lw=1.2)
        dur = ends[0]
        for ri in range(5):
            ax = axes[ri, col]
            ax.set_xlim(0, dur)
            if ri == 0:
                ax.set_title(f"Ma {ma:g}（0–{dur:g} s）", fontsize=10.2, pad=6)
            if col == 0:
                ax.set_ylabel(ylabels[ri])
            if ri == 4:
                ax.set_xlabel("时间 $t$ (s)")
        for lim, col_l, ls in ((20, C_ORANGE, ":"), (40, C_RED, "--")):
            for sgn in (-1, 1):
                axes[1, col].axhline(sgn * lim, color=col_l, ls=ls, lw=0.75)
        axes[2, col].set_ylim(-0.35, 5.55)
        axes[2, col].set_yticks([0, 1, 2, 3, 4, 5])
        axes[3, col].set_ylim(-1.65, 1.65)
        axes[3, col].set_yticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
        axes[4, col].set_xticks([0, 5, 10, 15] if dur == 15 else [0, 5, 10, 15, 20])
        b_lims = [0.99] if ma == 0.6 else ([1.5, 1.2] if ma == 12 else [1.5])
        for lim in b_lims:
            for sgn in (-1, 1):
                axes[3, col].axhline(sgn * lim, color=C_ORANGE if lim == 1.2 else C_RED, ls=":" if lim == 1.2 else "--", lw=0.75)
        for lim, ls in ((20, ":"), (30, "--")):
            for sgn in (-1, 1):
                axes[4, col].axhline(sgn * lim, color=C_RED, ls=ls, lw=0.75)

    handles = [
        Line2D([], [], color=C_GRAY, ls="-.", lw=1.4, label=r"基准 $\mathrm{M00}_{\mathrm{ref}}$（S 硬件）"),
        Line2D([], [], color=C_BLUE, ls="-", lw=1.7, label=r"固定最优 $P_F^{S*}$"),
        Line2D([], [], color=C_TEAL, ls="-", lw=1.7, label=r"变构最优 $P_M^{S*}$"),
        Line2D([], [], color="black", ls=":", lw=1.3, label=r"参考指令（$+2^\circ / +5^\circ$）"),
        Line2D([], [], color="black", ls="-", lw=1.3, label=r"副翼 $\delta_a$（实线）"),
        Line2D([], [], color="black", ls="--", lw=1.3, label=r"方向舵 $\delta_r$（虚线）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.946), ncol=6, frameon=False, fontsize=8.6)
    fig.text(
        0.5, 0.908,
        r"门限标注：$\delta_e$ 配平 $\pm20^\circ$（橙点线）/ 物理 $\pm40^\circ$（红虚线）；$\delta_a \pm20^\circ$（红点线）；$\delta_r \pm30^\circ$（红虚线）；$\beta$ 限值 Ma 0.6 $\pm0.99^\circ$、其余 $\pm1.5^\circ$（Ma 12 严控 $\pm1.2^\circ$）",
        ha="center", fontsize=8.2, color="#303840",
    )
    fig.suptitle("第 4 章五马赫静气弹三输入 14 状态非线性 BTT 闭环原生回代时域响应", y=0.980, fontsize=12.6)
    return export_figure(fig, out_dir, "fig_ch4_08_closedloop_time_responses", dpi)


# =====================================================================
# 图 4-9：Step 9 60 例原生 Fluent + 重标定对称 Nastran 10/10 双源全量闭合总览
# =====================================================================
def plot_fig_4_09(out_dir: Path, data: dict, root_dir: Path, dpi: int, legacy: bool = False) -> dict:
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]
    s9_dir = root_dir / "step9_aero_backsub" / "results_analysis"
    s9a = json.loads((s9_dir / "step9_stage_a_matlab_output.json").read_text(encoding="utf-8-sig"))
    s9b = json.loads((s9_dir / "step9_stage_b_summary.json").read_text(encoding="utf-8-sig"))

    sb_pf = sorted([c for c in s9b["stage_b"]["cases"] if c["strategy_key"] == "P_F_S_star_knee"], key=lambda r: r["Mach"])
    sb_pm = sorted([c for c in s9b["stage_b"]["cases"] if c["strategy_key"] == "P_M_S_star_knee"], key=lambda r: r["Mach"])
    s8_pf = cl8["P_F_S_star_knee"]["per_mach"]
    s8_pm = cl8["P_M_S_star_knee"]["per_mach"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0))
    fig.subplots_adjust(left=0.070, right=0.922, top=0.900, bottom=0.078, wspace=0.33, hspace=0.40)
    xm = np.arange(5)

    # (a) 三级模型 + 全马赫 177°C 热浸透演进
    ax = axes[0, 0]
    sa_st = s9a["stage_a"]["strategies"] if "stage_a" in s9a else s9a["strategies"]
    sb_st = s9b["stage_b"]["strategies"]
    soak_st = s9b["stage_b"].get("thermal_soak_all_mach_177C", {}).get("strategies", {})
    stages = ["Step 8\n(代理+\nNastran)", "Stage A\n(CBAERO\n融合)", "Stage B\n(60例Fluent\nT177)"]
    ka_pf = [cl8["P_F_S_star_knee"]["K_A"], sa_st["P_F_S_star_knee"]["K_A"], sb_st["P_F_S_star_knee"]["K_A"]]
    ka_pm = [cl8["P_M_S_star_knee"]["K_A"], sa_st["P_M_S_star_knee"]["K_A"], sb_st["P_M_S_star_knee"]["K_A"]]
    jc_pf = [cl8["P_F_S_star_knee"]["J_C"], sa_st["P_F_S_star_knee"]["retuned_J_C"], sb_st["P_F_S_star_knee"]["retuned_J_C"]]
    jc_pm = [cl8["P_M_S_star_knee"]["J_C"], sa_st["P_M_S_star_knee"]["retuned_J_C"], sb_st["P_M_S_star_knee"]["retuned_J_C"]]
    if not legacy and soak_st:
        stages.append("Stage B\n(全马赫\n$177^\\circ\\mathrm{C}$浸透)")
        ka_pf.append(soak_st["P_F_S_star_knee"]["K_A"])
        ka_pm.append(soak_st["P_M_S_star_knee"]["K_A"])
        jc_pf.append(soak_st["P_F_S_star_knee"]["retuned_J_C"])
        jc_pm.append(soak_st["P_M_S_star_knee"]["retuned_J_C"])
    xt = np.arange(len(stages))
    ax.bar(xt - 0.17, ka_pf, width=0.32, color=C_BLUE, alpha=0.86, label=r"$P_F^{S*}$ 升阻比 $K_A$（左轴）")
    ax.bar(xt + 0.17, ka_pm, width=0.32, color=C_TEAL, alpha=0.88, label=r"$P_M^{S*}$ 升阻比 $K_A$（左轴）")
    ax.set_ylim(1.060, 1.158)
    for xi in range(len(stages)):
        ax.text(xi - 0.17, 1.064, f"{ka_pf[xi]:.4f}", ha="center", va="bottom", rotation=90, fontsize=7.0, color="white", fontweight="bold", zorder=5)
        ax.text(xi + 0.17, 1.064, f"{ka_pm[xi]:.4f}", ha="center", va="bottom", rotation=90, fontsize=7.0, color="white", fontweight="bold", zorder=5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xt, jc_pf, "s--", color=C_ORANGE, lw=1.7, ms=5.8, label=r"$P_F^{S*}$ 重整定 $J_C$（右轴，5/5过）")
    ax2.plot(xt, jc_pm, "o-", color=C_RED, lw=1.8, ms=6.0, label=r"$P_M^{S*}$ 重整定 $J_C$（右轴，5/5过）")
    for xi in range(len(stages)):
        ax2.text(xi, jc_pf[xi] + 0.0022, f"{jc_pf[xi]:.4f}", ha="center", va="bottom", fontsize=6.9, color="#9c4a1a",
                 bbox=dict(facecolor="white", edgecolor="#f0ccb0", alpha=0.92, pad=0.8, lw=0.5), zorder=8)
        ax2.text(xi, jc_pm[xi] - 0.0024, f"{jc_pm[xi]:.4f}", ha="center", va="top", fontsize=6.9, color=C_RED,
                 bbox=dict(facecolor="white", edgecolor="#e6b0aa", alpha=0.92, pad=0.8, lw=0.5), zorder=8)
    ax2.set_ylim(0.155, 0.206 if not legacy else 0.258)
    ax.set_xticks(xt, stages, fontsize=7.7)
    ax.set_ylabel(r"五马赫综合气动效率 $K_A$")
    ax2.set_ylabel(r"重整定闭环跟踪代价 $J_C$")
    ax.set_title("(a) 三级模型与全马赫热浸透演进：$K_A$ 与重整定 $J_C$", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.4)

    # (b) 逐马赫配平 L/D 与配平升降舵 δ_e（10/10 满足 |δ_e| <= 20°）
    ax = axes[0, 1]
    ax.plot(xm, [r["LD"] for r in s8_pf], "s--", color=C_BLUE, mfc="white", lw=1.2, ms=4.8, label=r"$P_F^{S*}$ Step 8 $L/D$")
    ax.plot(xm, [r["LD"] for r in sb_pf], "s-", color=C_BLUE, lw=1.7, ms=5.0, label=r"$P_F^{S*}$ 原生 Fluent $L/D$")
    ax.plot(xm, [r["LD"] for r in s8_pm], "o--", color=C_TEAL, mfc="white", lw=1.2, ms=4.8, label=r"$P_M^{S*}$ Step 8 $L/D$")
    ax.plot(xm, [r["LD"] for r in sb_pm], "o-", color=C_TEAL, lw=1.7, ms=5.0, label=r"$P_M^{S*}$ 原生 Fluent $L/D$")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xm - 0.16, [r["trim_elevator_deg"] for r in sb_pf], width=0.30, color=C_BLUE, alpha=0.22, label=r"$P_F^{S*}$ 原生 $\delta_e$（右轴）")
    ax2.bar(xm + 0.16, [r["trim_elevator_deg"] for r in sb_pm], width=0.30, color=C_TEAL, alpha=0.28, label=r"$P_M^{S*}$ 原生 $\delta_e$（右轴）")
    ax2.axhline(-20.0, color=C_RED, ls="--", lw=1.05, label=r"$-20^\circ$ 配平红线")
    if not legacy:
        de_pf4 = float(sb_pf[2]["trim_elevator_deg"])
        de_pm4 = float(sb_pm[2]["trim_elevator_deg"])
        cn_pm4 = float(sb_pm[2]["Cn_beta_dynamic"])
        ax2.annotate(
            f"10/10 严格闭合 $|\\delta_e|\\leq 20^\\circ$\nMa 4: {de_pf4:.2f}° / {de_pm4:.2f}°\n$P_M^{{S*}}$ $C_{{n\\beta,\\mathrm{{dyn}}}}={cn_pm4:+.4f}$",
            xy=(2.0, de_pm4), xytext=(2.42, -13.5),
            fontsize=7.0, color=C_NAVY, arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9),
            bbox=dict(facecolor="white", edgecolor="#cbd5e1", alpha=0.94, pad=2.4),
        )
    ax.set_xticks(xm, MACH_LABELS)
    ax.set_ylabel("配平升阻比 $L/D$")
    ax2.set_ylabel(r"原生 Fluent 配平升降舵 $\delta_e\ (^\circ)$")
    ax.set_ylim(1.0, 3.22)
    ax2.set_ylim(-23.5, 16)
    ax.set_title("(b) 逐马赫原生 Fluent 配平升阻比与升降舵（10/10 静态闭合）", loc="left", pad=6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=6.4)

    # (c) 12 分区壁面力升力面份额 + 三口径 2.5g 应力比（含全马赫 177°C 热浸透）
    ax = axes[1, 0]
    fes = s9b["fluent_trim_elastic_and_stress"]
    fc_keys = ["Ma0p6", "Ma1p4", "Ma4p0", "Ma8p0", "Ma12p0"]
    if not legacy:
        sr_pf_aw = [float(fes["PF_S_star"][k]["maneuver_2p5g_stress_T177"]["stress_ratio_area_weighted"]) for k in fc_keys]
        sr_pm_aw = [float(fes[f"PM_S_star_{k}"][k]["maneuver_2p5g_stress_T177"]["stress_ratio_area_weighted"]) for k in fc_keys]
        sr_pm_bm = [float(fes[f"PM_S_star_{k}"][k]["maneuver_2p5g_stress_T177"]["cbeam_stress_ratio"]) for k in fc_keys]
        sr_pm_sk = [float(fes[f"PM_S_star_{k}"][k]["maneuver_2p5g_stress_all_mach_177C"]["stress_ratio_area_weighted"]) for k in fc_keys]
        sh_pm = [100.0 * float(fes[f"PM_S_star_{k}"][k]["wall_forces_12zone"]["ref_lifting_surface_fz_fraction"]) for k in fc_keys]
        ax.bar(xm - 0.24, sr_pf_aw, width=0.22, color=C_BLUE, alpha=0.86, label=r"$P_F^{S*}$ 面积加权 $\mathrm{SR}_{\mathrm{aw}}$")
        ax.bar(xm, sr_pm_aw, width=0.22, color=C_TEAL, alpha=0.88, label=r"$P_M^{S*}$ 面积加权 $\mathrm{SR}_{\mathrm{aw}}$")
        ax.bar(xm + 0.24, sr_pm_bm, width=0.22, color=C_GRAY, alpha=0.82, label=r"$P_M^{S*}$ CBEAM $\mathrm{SR}_{\mathrm{beam}}$")
        ax.plot(xm, sr_pm_sk, "^:", color=C_RED, lw=1.3, ms=5.0, label=r"$P_M^{S*}$ 全马赫 $177^\circ\mathrm{C}$ $\mathrm{SR}_{\mathrm{aw}}$")
        ax.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="许用强度上限 1.00")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(xm, sh_pm, "s-", color=C_ORANGE, lw=1.6, ms=5.2, label=r"$P_M^{S*}$ 12区升力面 $F_z$ 份额（右轴）")
        ax.set_xticks(xm, MACH_LABELS)
        ax.set_ylim(0, 1.34)
        ax2.set_ylim(30, 108)
        ax.set_ylabel(r"2.5g 机动应力比 $\sigma/\sigma_{\mathrm{allow}}$")
        ax2.set_ylabel(r"12 区壁面力升力面 $F_z$ 份额 (%)")
        ax.set_title("(c) 12 区壁面力重标定与三口径 2.5g SOL101 强度（10/10 闭合）", loc="left", pad=6)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=6.2)
    else:
        sr_pf = [fes["PF_S_star"][k]["maneuver_2p5g_stress"]["stress_ratio_p995"] for k in fc_keys]
        sr_pm = [fes[f"PM_S_star_{k}"][k]["maneuver_2p5g_stress"]["stress_ratio_p995"] for k in fc_keys]
        w_pf = [fes["PF_S_star"][k]["w_tip_mm"] for k in fc_keys]
        w_pm = [fes[f"PM_S_star_{k}"][k]["w_tip_mm"] for k in fc_keys]
        ax.bar(xm - 0.17, sr_pf, width=0.32, color=C_BLUE, alpha=0.86, label=r"$P_F^{S*}$ 2.5g 热应力比")
        ax.bar(xm + 0.17, sr_pm, width=0.32, color=C_TEAL, alpha=0.88, label=r"$P_M^{S*}$ 2.5g 热应力比")
        ax.axhline(1.0, color=C_RED, ls="--", lw=1.25, label="热许用强度上限 1.00")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(xm, w_pf, "s--", color=C_ORANGE, lw=1.5, ms=5.2, label=r"$P_F^{S*}$ 翼尖挠度")
        ax2.plot(xm, w_pm, "o-", color=C_RED, lw=1.6, ms=5.5, label=r"$P_M^{S*}$ 翼尖挠度")
        ax.set_xticks(xm, MACH_LABELS)
        ax.set_ylim(0, 1.32)
        ax2.set_ylim(0, 160)
        ax.set_ylabel(r"2.5g 机动热应力比")
        ax2.set_ylabel("翼尖静挠度 (mm)")
        ax.set_title("(c) 原生 Fluent 载荷下 2.5g 热应力与翼尖变形", loc="left", pad=6)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.0)

    # (d) 高马赫背风屏蔽下变构对横侧向品质与翼尖挠度的双源机理增益
    ax = axes[1, 1]
    w8_pf = float(fes["PF_S_star"]["Ma8p0"]["w_tip_mm"])
    w8_pm = float(fes["PM_S_star_Ma8p0"]["Ma8p0"]["w_tip_mm"])
    w12_pf = float(fes["PF_S_star"]["Ma12p0"]["w_tip_mm"])
    w12_pm = float(fes["PM_S_star_Ma12p0"]["Ma12p0"]["w_tip_mm"])
    cats = [
        "Ma 12\n滚转上升\n$t_{90,\\phi}$ (s)",
        "Ma 12\n控制代价\n$10\\times J_{C,k}$",
        "Ma 12\n航向动稳\n$10\\times C_{n\\beta,\\mathrm{dyn}}$",
        "Ma 8\n翼尖挠度\n$w_{\\mathrm{tip}}$ (cm)",
        "Ma 12\n翼尖挠度\n$w_{\\mathrm{tip}}$ (cm)",
    ]
    pf_v = [
        float(sb_pf[4]["retuned"]["roll_t90_s"]),
        10.0 * float(sb_pf[4]["retuned"]["J_Ck"]),
        10.0 * float(sb_pf[4]["Cn_beta_dynamic"]),
        w8_pf / 10.0,
        w12_pf / 10.0,
    ]
    pm_v = [
        float(sb_pm[4]["retuned"]["roll_t90_s"]),
        10.0 * float(sb_pm[4]["retuned"]["J_Ck"]),
        10.0 * float(sb_pm[4]["Cn_beta_dynamic"]),
        w8_pm / 10.0,
        w12_pm / 10.0,
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, pf_v, width=0.34, color=C_BLUE, alpha=0.86, label=r"固定最优 $P_F^{S*}$（原生重整定）")
    ax.bar(xc + 0.18, pm_v, width=0.34, color=C_TEAL, alpha=0.88, label=r"变构最优 $P_M^{S*}$（原生重整定）")
    for xi, (vp, vm) in enumerate(zip(pf_v, pm_v)):
        ax.text(xi - 0.18, vp + 0.10, f"{vp:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_NAVY)
        ax.text(xi + 0.18, vm + 0.10, f"{vm:.2f}", ha="center", va="bottom", fontsize=7.2, color=C_TEAL)
    t90_gain = 100.0 * (1.0 - pm_v[0] / pf_v[0])
    w12_gain = 100.0 * (1.0 - w12_pm / w12_pf)
    ax.annotate(
        f"Ma 12 滚转提速 {t90_gain:.1f}%\n翼尖挠度降低 {w12_gain:.1f}%",
        xy=(0.18, pm_v[0] + 0.35), xytext=(0.45, 5.15),
        fontsize=7.4, color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
        bbox=dict(facecolor="white", edgecolor="#e6b0aa", alpha=0.95, pad=2.5),
    )
    ax.set_xticks(xc, cats, fontsize=7.5)
    ax.set_ylabel("指标数值（刻度系数见横轴标签）")
    ax.set_ylim(0, max(pf_v + pm_v) * 1.28)
    ax.set_title("(d) 高马赫背风屏蔽下变构对横侧向品质与翼尖挠度的双源增益", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.4)

    fig.suptitle(
        "第 4 章 Step 9 60 例原生 Fluent + 重标定对称 Nastran 10/10 双源全量闭环验证总览（含全马赫 $177^\\circ\\mathrm{C}$ 热浸透）" if not legacy
        else "第 4 章 Step 9 60 例原生 Fluent + 原生 Nastran 双源全量闭环验证总览",
        y=0.968, fontsize=11.9,
    )
    return export_figure(fig, out_dir, "fig_ch4_09_step9_dual_source_backsub", dpi)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT / "ch4_cn")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--only", nargs="*", default=None, help="仅重绘指定编号，如 4-04 4-09")
    parser.add_argument("--legacy", action="store_true", help="回退读取历史 v1 目录 output/MA37B_RT_Ch4_Static_Aeroelastic/")
    args = parser.parse_args(argv)

    legacy = bool(args.legacy)
    root_dir = CH4_OUTPUT_ROOT if legacy else CH4_V2_OUTPUT_ROOT
    results_dir = CH4_RESULTS_DIR if legacy else CH4_V2_RESULTS_DIR
    handoff_json = DEFAULT_HANDOFF_JSON if legacy else CH4_V2_HANDOFF_V3_JSON
    backsub_dir = DEFAULT_BACKSUB_DIR if legacy else CH4_V2_STEP8_DIR

    configure_thesis_cn_style()
    tag = "legacy v1" if legacy else "Ch4 v2"
    print(f"[Ch4 CN] Loading native {tag} data & Sculptor meshes (read-only)...", flush=True)
    data = _load_all_artifacts() if legacy else _load_v2_artifacts()
    need_geom = (not args.only) or any(k in args.only for k in ("4-05", "4-06"))
    handoff = configs = meshes_data = base_mesh = None
    if need_geom:
        handoff = json.loads(handoff_json.read_text(encoding="utf-8-sig"))
        configs, meshes_data, base_mesh = extract_ch4_configs_and_meshes(
            handoff, backsub_dir, BASE_KNEE_MSH
        )

    results = []
    for name, fn in [
        ("4-01", lambda: plot_fig_4_01(args.out_dir, data, args.dpi, legacy=legacy)),
        ("4-02", lambda: plot_fig_4_02(args.out_dir, data, args.dpi, legacy=legacy)),
        ("4-03", lambda: plot_fig_4_03(args.out_dir, data, args.dpi, legacy=legacy)),
        ("4-04", lambda: plot_fig_4_04(args.out_dir, data, args.dpi, legacy=legacy)),
        ("4-05", lambda: plot_fig_4_05(args.out_dir, handoff, configs, meshes_data, base_mesh, args.dpi)),
        ("4-06", lambda: plot_fig_4_06(args.out_dir, handoff, configs, meshes_data, base_mesh, args.dpi)),
        ("4-07", lambda: plot_fig_4_07(args.out_dir, data, args.dpi, legacy=legacy)),
        ("4-08", lambda: plot_fig_4_08(args.out_dir, results_dir, args.dpi)),
        ("4-09", lambda: plot_fig_4_09(args.out_dir, data, root_dir, args.dpi, legacy=legacy)),
    ]:
        if args.only and name not in args.only:
            continue
        info = fn()
        print(f"  [OK] Fig {name}: {info['stem']} (PNG {info['png_kb']} KB, PDF {info['pdf_kb']} KB)", flush=True)
        results.append(info)

    print(f"[Ch4 CN] Completed {len(results)} {tag} figures -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
