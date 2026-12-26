#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 3 章（MA37B_RT）统一中文大论文风格图表只读重绘脚本。

从既有原生输出（只读，不修改 output/ 下任何文件）重绘 11 张统一中文大论文图，
将外翼后掠位移统一映射为外翼前缘后掠角 Λ_o (°)，同步输出 300 DPI PNG 与矢量 PDF。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
import numpy as np
import pandas as pd

# 外翼前缘后掠角精确几何映射（源自 61 份原生网格实测，残差 < 1.5e-14 deg）
OUTER_WING_Y_ROOT_M = 4.8004266
OUTER_WING_Y_TIP_M = 7.2006399
OUTER_WING_SPAN_M = OUTER_WING_Y_TIP_M - OUTER_WING_Y_ROOT_M  # 2.4002133 m
OUTER_WING_EFF_SPAN_MM = 2401.6054
TAN_SWEEP0 = 1.550017431626717
SWEEP0_DEG = math.degrees(math.atan(TAN_SWEEP0))  # 57.1718 deg

MACHS = [0.6, 1.4, 4.0, 8.0, 12.0]
MACH_LABELS = ["Ma 0.6", "Ma 1.4", "Ma 4.0", "Ma 8.0", "Ma 12.0"]

# 顶刊低饱和度高辨识科研调色板（色盲友好）
C_NAVY = "#1b4965"
C_BLUE = "#2b6cb0"
C_TEAL = "#1f8a70"
C_ORANGE = "#d96b27"
C_RED = "#c0392b"
C_PURPLE = "#6c5ce7"
C_GRAY = "#5c6773"
C_LIGHTGRAY = "#b8c2cc"

DEFAULT_OUT_ROOT = Path(r"E:\Project\PanxDissertation\大论文\大论文笔记本\章节内容\vx_assets")


def hl_mm_to_sweep_deg(hl_mm):
    """将外翼后掠平移量 h_L (mm) 精确映射为外翼前缘后掠角 Λ_o (deg)。"""
    arr = np.asarray(hl_mm, dtype=float)
    res = np.degrees(np.arctan(TAN_SWEEP0 + arr / OUTER_WING_EFF_SPAN_MM))
    return float(res) if np.ndim(hl_mm) == 0 else res


def configure_thesis_cn_style() -> None:
    """配置中文宋体 + 英文/数字 Times New Roman + STIX 公式的大论文统一绘图风格。"""
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({
        "font.family": "SimSun",
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#d0d7de",
    })


def apply_times_ticks(fig) -> None:
    """将所有纯 ASCII 刻度标签（数字、Ma 等）设为 Times New Roman，保留中文宋体。"""
    fig.canvas.draw()
    for ax in fig.axes:
        getters = [ax.get_xticklabels, ax.get_yticklabels]
        if hasattr(ax, "get_zticklabels"):
            getters.append(ax.get_zticklabels)
        for getter in getters:
            for lbl in getter():
                txt = lbl.get_text()
                if txt and all(ord(ch) < 128 or ch in "−°±×·" for ch in txt) and "$" not in txt:
                    lbl.set_fontfamily("Times New Roman")


def export_figure(fig, out_dir: Path, stem: str, dpi: int = 300, tight: bool = True) -> dict:
    """统一导出 300 DPI PNG 与矢量 PDF，返回尺寸元数据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_times_ticks(fig)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    kw = dict(bbox_inches="tight", pad_inches=0.08) if tight else {}
    fig.savefig(png_path, dpi=dpi, facecolor="white", **kw)
    fig.savefig(pdf_path, facecolor="white", **kw)
    plt.close(fig)
    return {"stem": stem, "png_kb": round(png_path.stat().st_size / 1024, 1),
            "pdf_kb": round(pdf_path.stat().st_size / 1024, 1)}


def _shaded_colors_by_zone(xyz, conn, region_ids, zone_colors):
    tris = xyz[conn - 1]
    nvec = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nhat = nvec / np.maximum(np.linalg.norm(nvec, axis=1, keepdims=True), 1e-12)
    l1 = np.array([-0.52, -0.45, 0.725]); l1 /= np.linalg.norm(l1)
    l2 = np.array([0.45, 0.55, 0.70]); l2 /= np.linalg.norm(l2)
    shade = np.clip(0.48 + 0.40 * np.abs(nhat @ l1) + 0.14 * np.abs(nhat @ l2), 0.45, 1.02)
    rgba = np.zeros((len(conn), 4))
    for rid, hex_c in zone_colors.items():
        rgb = np.array(matplotlib.colors.to_rgb(hex_c))
        m = region_ids == rid
        rgba[m, :3] = np.clip(rgb[None, :] * shade[m, None], 0.0, 1.0)
        rgba[m, 3] = 0.98
    return rgba


# =====================================================================
# 图 3-1：12 分区三操纵面布局与外翼三维变构（含前缘后掠角定义）
# =====================================================================
def plot_fig_3_01(out_dir: Path, model: dict, dpi: int) -> dict:
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import _silhouette_2d, _plot_silhouette_rings
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import reconstruct_xyz, wingtip_section

    ref = model["base"]
    xyz0 = ref.xyz
    conn = ref.connectivity
    rids = ref.region_ids

    fig = plt.figure(figsize=(13.6, 8.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.10, 0.96], wspace=0.22, hspace=0.34,
                          left=0.06, right=0.97, top=0.92, bottom=0.07)

    # (a) 12 分区三操纵面布局三维示意
    ax = fig.add_subplot(gs[0, 0], projection="3d", proj_type="ortho")
    zone_colors = {
        5: "#b8c4d0",   # 机身
        9: "#2b6cb0", 13: "#2b6cb0",   # 内翼
        7: "#d96b27", 11: "#d96b27",   # 变构外翼
        4: "#9b2c5c",   # 升降舵（体襟翼）
        6: "#1f8a70", 10: "#1f8a70",   # 副翼
        8: "#6c5ce7", 12: "#6c5ce7",   # 固定 V 尾
        14: "#e09f24", 15: "#e09f24",  # 开槽方向舵
    }
    fc = _shaded_colors_by_zone(xyz0, conn, rids, zone_colors)
    poly = Poly3DCollection(xyz0[conn - 1], facecolors=fc, edgecolors="none", antialiased=False)
    ax.add_collection3d(poly)
    lo, hi = xyz0.min(axis=0), xyz0.max(axis=0)
    span = hi - lo
    ax.set(xlim=(lo[0] - 0.5, hi[0] + 0.5), ylim=(lo[1] - 0.5, hi[1] + 0.5), zlim=(lo[2] - 0.6, hi[2] + 0.6))
    ax.set_box_aspect(span, zoom=1.22)
    ax.view_init(elev=27, azim=-128)
    ax.set_axis_off()
    ax.set_title("(a) 12 分区三操纵面构型布局（基准外形）", loc="left", pad=6)
    handles_a = [
        Patch(facecolor="#b8c4d0", label="机身（1 区）"),
        Patch(facecolor="#2b6cb0", label="固定内翼（左/右）"),
        Patch(facecolor="#d96b27", label="变构外翼（左/右）"),
        Patch(facecolor="#9b2c5c", label="升降舵（尾部体襟翼）"),
        Patch(facecolor="#1f8a70", label="副翼（左/右）"),
        Patch(facecolor="#6c5ce7", label="固定 V 尾（左/右）"),
        Patch(facecolor="#e09f24", label="开槽方向舵（左/右）"),
    ]
    ax.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.04, -0.06),
              ncol=2, fontsize=7.6, handlelength=1.2, columnspacing=0.9)

    # (b) 外翼前缘后掠角 Λ_o 定义与变后掠平面对比 (XY)
    ax = fig.add_subplot(gs[0, 1])
    right_wing_conn = conn[np.isin(rids, [10, 11, 13])]
    sweep_cases = [
        (0.0, C_GRAY, "--", r"基准 $\Lambda_{o,0}=57.17^\circ$（$\Delta\Lambda_o=0^\circ$）"),
        (1000.0, C_BLUE, "-.", r"中后掠 $\Lambda_o=63.04^\circ$（$+5.87^\circ$）"),
        (2500.0, C_RED, "-", r"最大后掠 $\Lambda_o=68.90^\circ$（$+11.72^\circ$）"),
    ]
    for hl, col, ls, lbl in sweep_cases:
        xyz = reconstruct_xyz(model, [0.0, 0.0, hl])
        geom = _silhouette_2d(xyz, right_wing_conn, (0, 1))
        _plot_silhouette_rings(ax, geom, col, ls, 1.5, 3)
        ax.plot([], [], color=col, ls=ls, lw=1.6, label=lbl)
    # 标出折转站位线与前缘后掠角参考线
    ax.axhline(OUTER_WING_Y_ROOT_M, color="#444444", ls=":", lw=0.9)
    ax.plot([14.628, 14.628], [OUTER_WING_Y_ROOT_M, 7.25], color="#666666", ls=":", lw=0.9)
    ax.annotate("", xy=(18.35, 7.20), xytext=(14.63, 4.80),
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.2))
    ax.annotate("", xy=(20.85, 7.20), xytext=(14.63, 4.80),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3))
    ax.text(14.75, 6.45, r"$\Lambda_o$", color=C_RED, fontsize=11)
    ax.text(10.3, 4.92, r"外翼折转站位 $Y=4.80\ \mathrm{m}$", fontsize=8.0, color="#333333")
    ax.text(10.3, 6.85, r"外翼展长 $b_o=2.40\ \mathrm{m}$", fontsize=8.2, color="#333333")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(9.5, 25.0)
    ax.set_ylim(1.5, 7.7)
    ax.set_xlabel("机身纵向坐标 $X$ (m)")
    ax.set_ylabel("右侧展向坐标 $Y$ (m)")
    ax.set_title(r"(b) 外翼变后掠（俯视图）与前缘后掠角 $\Lambda_o$ 几何定义", loc="left", pad=6)
    ax.legend(loc="lower right", fontsize=7.8)

    # (c) 外翼变上反角 Γ_o 正视图对比 (YZ)
    ax = fig.add_subplot(gs[1, 0])
    for sf, col, ls, lbl in [
        (-40.0, C_BLUE, "-", r"下反 $\Gamma_o=-40^\circ$"),
        (0.0, C_GRAY, "--", r"零位 $\Gamma_o=0^\circ$"),
        (40.0, C_ORANGE, "-", r"上反 $\Gamma_o=+40^\circ$"),
    ]:
        xyz = reconstruct_xyz(model, [sf, 0.0, 0.0])
        geom = _silhouette_2d(xyz, right_wing_conn, (1, 2))
        _plot_silhouette_rings(ax, geom, col, ls, 1.5, 3)
        ax.plot([], [], color=col, ls=ls, lw=1.6, label=lbl)
    ax.axvline(OUTER_WING_Y_ROOT_M, color="#444444", ls=":", lw=0.9)
    ax.text(4.86, -2.05, r"折转铰链 $Y=4.80\ \mathrm{m}$", fontsize=8.0, color="#333333")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(1.6, 7.6)
    ax.set_ylim(-2.4, 1.5)
    ax.set_xlabel("右侧展向坐标 $Y$ (m)")
    ax.set_ylabel("垂向坐标 $Z$ (m)")
    ax.set_title(r"(c) 外翼变上反/下反角 $\Gamma_o \in [-40^\circ,+40^\circ]$（正视图）", loc="left", pad=6)
    ax.legend(loc="lower left", fontsize=8.0)

    # (d) 翼尖二次 B 样条扭转剖面对比 (XZ at Y=6.95 m)
    ax = fig.add_subplot(gs[1, 1])
    station = 6.95
    secs_d = []
    for tw, col, ls, lbl in [
        (-15.0, C_TEAL, "-", r"负扭转 $\theta_{\mathrm{tw}}=-15^\circ$（前缘下偏）"),
        (0.0, C_GRAY, "--", r"基准 $\theta_{\mathrm{tw}}=0^\circ$"),
        (15.0, C_RED, "-", r"正扭转 $\theta_{\mathrm{tw}}=+15^\circ$（前缘上仰）"),
    ]:
        xyz = reconstruct_xyz(model, [0.0, tw, 0.0])
        sec = wingtip_section(xyz, conn, station)
        secs_d.append(sec)
        ax.plot(sec[:, 0], sec[:, 1], color=col, ls=ls, lw=1.6, label=lbl)
    pts_d = np.vstack(secs_d)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(pts_d[:, 0].min() - 0.15, pts_d[:, 0].max() + 0.15)
    ax.set_ylim(pts_d[:, 1].min() - 0.18, pts_d[:, 1].max() + 0.85)
    ax.set_xlabel("机身纵向坐标 $X$ (m)")
    ax.set_ylabel("垂向坐标 $Z$ (m)")
    ax.set_title(r"(d) 翼尖二次 B 样条扭转 $\theta_{\mathrm{tw}} \in [-15^\circ,+15^\circ]$（$Y=6.95\ \mathrm{m}$ 剖面）", loc="left", pad=6)
    ax.legend(loc="upper center", fontsize=7.8, ncol=1)

    fig.suptitle("类 X-37B 无动力 12 分区构型布局与外翼三维变构参数几何定义", y=0.975, fontsize=12.5)
    return export_figure(fig, out_dir, "fig_ch3_01_12zone_layout_and_morph_dof", dpi)


# =====================================================================
# 图 3-2：阶段 I 固定机身外形多保真气动校正独立留出验证
# =====================================================================
def plot_fig_3_02(out_dir: Path, base_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import COEFFICIENTS, COEFFICIENT_SYMBOLS, MACHS as B_MACHS

    fig = plt.figure(figsize=(13.0, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28,
                          left=0.065, right=0.96, top=0.91, bottom=0.12)
    ax = fig.add_subplot(gs[0, :])
    c = base_data["holdout_comparison"].copy()
    c["reduction"] = 100.0 * (1.0 - c.RMSE_corrected / c.RMSE_CBAERO)
    matrix = c.pivot(index="Mach", columns="coefficient", values="reduction").reindex(index=B_MACHS, columns=COEFFICIENTS)
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=100))
    ax.set_xticks(range(21), [COEFFICIENT_SYMBOLS[n] for n in COEFFICIENTS], rotation=36, ha="right", fontsize=8.3)
    ax.set_yticks(range(5), [f"Ma {m:g}" for m in B_MACHS])
    ax.set_xticks(np.arange(21) - 0.5, minor=True)
    ax.set_yticks(np.arange(5) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for row in range(5):
        for col in range(21):
            val = matrix.iloc[row, col]
            ax.text(col, row, f"{val:.0f}%", ha="center", va="center", fontsize=6.8,
                    color="white" if val > 62 else ("#9d2028" if val < 0 else "#1a1a1a"),
                    fontweight="bold" if val < 0 else "normal")
            if val < 0:
                ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96, fill=False, edgecolor=C_RED, lw=1.6))
    ax.set_title("(a) 4 组独立留出构型 × 5 马赫 × 21 项气动系数 RMSE 降低率（红框标示未降低的 3 项）", loc="left", pad=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.015, ticks=[-25, 0, 25, 50, 75, 100])
    cb.set_label("相对 CBAERO 的 RMSE 降低率 (%)")

    residual = base_data["predictions_and_residuals"]
    titles_sub = {
        "Cm_alpha": r"(b) 俯仰静稳导数 $C_{m\alpha}$",
        "Cl_delta_a": r"(c) 副翼滚转操纵导数 $C_{l\delta_a}$",
        "Cn_dr": r"(d) 方向舵偏航操纵导数 $C_{n\delta_r}$",
    }
    for i, coeff in enumerate(("Cm_alpha", "Cl_delta_a", "Cn_dr")):
        ax = fig.add_subplot(gs[1, i])
        part = residual[residual.coefficient.eq(coeff) & residual.sample_use.eq("独立验证")]
        ax.scatter(part.truth, part.low, s=26, facecolors="none", edgecolors=C_BLUE, linewidths=1.0, zorder=3, label="低保真 CBAERO / FastPanel")
        ax.scatter(part.truth, part.prediction, s=26, color=C_ORANGE, edgecolors="white", linewidths=0.4, zorder=4, label="多保真校正预测")
        lo, hi = part.truth.min(), part.truth.max()
        span = max(hi - lo, 1e-8)
        ax.plot([lo, hi], [lo, hi], color="#666666", lw=1.0, ls="--", zorder=1, label="理想吻合线 ($y=x$)")
        ax.set_xlim(lo - 0.07 * span, hi + 0.07 * span)
        vals = np.r_[part.low, part.prediction, part.truth]
        lo_y, hi_y = vals.min(), vals.max()
        m_y = 0.09 * max(hi_y - lo_y, 1e-8)
        ax.set_ylim(lo_y - m_y, hi_y + m_y)
        red = 100.0 * (1.0 - np.sqrt(np.mean((part.prediction - part.truth) ** 2)) / np.sqrt(np.mean((part.low - part.truth) ** 2)))
        ax.text(0.04, 0.95, f"RMSE 降低：{red:.1f}%\n（4 留出外形 × 5 马赫）", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.8,
                bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3))
        ax.set_xlabel("Fluent 高保真参考值")
        ax.set_ylabel("模型预测值")
        ax.set_title(titles_sub[coeff], loc="left", pad=6)

    handles = [
        Line2D([], [], marker="o", ls="", mfc="none", color=C_BLUE, ms=6, label="低保真 CBAERO / FastPanel"),
        Line2D([], [], marker="o", ls="", color=C_ORANGE, ms=6, label="多保真差异校正预测"),
        Line2D([], [], color="#666666", ls="--", lw=1.2, label="理想吻合线（$y=x$）"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=9.0)
    fig.suptitle("阶段 I 固定机身构型多保真气动融合独立留出验证（12 拟合 / 4 留出）", y=0.97, fontsize=12.2)
    return export_figure(fig, out_dir, "fig_ch3_02_base_multifidelity_validation", dpi)


# =====================================================================
# 图 3-3：阶段 I 四维外形—质量联合优化前沿与共享质心站位扫描
# =====================================================================
def plot_fig_3_03(out_dir: Path, base_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import sampled_feasible_spans

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.12, wspace=0.25, hspace=0.38)

    # (a) 端到端留一验证
    loo = base_data["loo_end_to_end"]
    ax = axes[0, 0]
    ax.scatter(loo.KA_exact, loo.KA_LOO, s=22, color=C_BLUE, alpha=0.85, edgecolors="white", linewidths=0.3)
    lo = min(loo.KA_exact.min(), loo.KA_LOO.min())
    hi = max(loo.KA_exact.max(), loo.KA_LOO.max())
    ax.plot([lo, hi], [lo, hi], color="#555555", ls="--", lw=1.0)
    ax.set_xlabel(r"直接融合计算 $K_A$")
    ax.set_ylabel(r"留一交叉验证预测 $K_A$")
    ax.set_title("(a) 61 构型 117 项 UK 代理端到端留一验证", loc="left", pad=6)
    m_ka = float(loo.KA_error.abs().max())
    exp_ka = int(np.floor(np.log10(m_ka))) if m_ka > 0 else 0
    ax.text(0.05, 0.94,
            rf"最大 $|\Delta K_A| = {m_ka / 10**exp_ka:.2f}\times 10^{{{exp_ka}}}$" + "\n" +
            rf"最大配平舵偏误差 $= {loo.peak_error_deg.abs().max():.4f}^\circ$",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
            bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.5))

    # (b) 五种子 PSO / NSGA-II 帕累托前沿
    ax = axes[0, 1]
    search = base_data["all_search_evaluations"]
    for method, color, lbl in (("PSO", "#7ea1b7", "PSO 可行解"), ("NSGA2", "#deb395", "NSGA-II 可行解")):
        part = search[search.violation.eq(0) & search.method.eq(method)]
        ax.scatter(part.KA, part.peak_de_deg, s=4, alpha=0.28, color=color, zorder=1, label=lbl)
    front = base_data["pareto_front"].sort_values("KA")
    ax.plot(front.KA, front.peak_de_deg, color="#1f2933", lw=2.0, zorder=5, label="NSGA-II 帕累托前沿")
    adopted = base_data["summary"]["adopted"]
    station = adopted["x_ns_m"]
    ax.scatter(adopted["KA"], adopted["peak_de_deg"], marker="*", s=180, color=C_RED,
               edgecolors="white", linewidths=0.9, zorder=8, label=r"采用基准膝点 $P_{F,A}^{R*}$")
    pso_best = search[search.method.eq("PSO") & search.violation.eq(0)].sort_values("KA").iloc[-1]
    ax.scatter(pso_best.KA, pso_best.peak_de_deg, marker="D", s=45, color=C_NAVY,
               edgecolors="white", linewidths=0.8, zorder=7, label=r"PSO 最大 $K_A$ 解")
    ax.axhline(15.0, color=C_PURPLE, lw=1.1, ls=":", zorder=3, label=r"$15^\circ$ 配平采样边界")
    ax.set_xlabel(r"五马赫综合气动效率 $K_A$（越大越优）")
    ax.set_ylabel(r"五工况峰值配平升降舵 $|\delta_e|_{\mathrm{peak}}\ (^\circ)$（越小越优）")
    ax.set_title("(b) 五随机种子四维（机身外形+质心）帕累托前沿", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.4, ncol=2)

    # (c) & (d) 离散质量站位扫描
    scan = base_data["xns_scan"]
    scan = scan[scan.geometry_candidate.eq(adopted["geometry_candidate"])].sort_values("x_ns_m")
    spans = sampled_feasible_spans(scan)
    for ax, field, title, ylabel, val_str in [
        (axes[1, 0], "KA", "(c) 冻结外形 $x_g^*$ 下共享质心站位扫描：$K_A$",
         r"综合气动效率 $K_A$", f"采用站位\n$x_w^{{R*}}={station:.2f}\\ \\mathrm{{m}}$\n$K_A={adopted['KA']:.4f}$"),
        (axes[1, 1], "peak_de_deg", "(d) 共享质心站位扫描：峰值配平舵偏与 R1 可行域",
         r"峰值配平升降舵 $|\delta_e|_{\mathrm{peak}}\ (^\circ)$",
         f"采用站位\n$x_w^{{R*}}={station:.2f}\\ \\mathrm{{m}}$\n峰值 ${adopted['peak_de_deg']:.2f}^\\circ$"),
    ]:
        for left, right in spans:
            ax.axvspan(left, right, color=C_TEAL, alpha=0.12, zorder=0)
        ax.plot(scan.x_ns_m, scan[field], color="#9aa5b1", lw=1.0, zorder=1)
        p_fail = scan[~scan.all_r1_pass.astype(bool)]
        p_pass = scan[scan.all_r1_pass.astype(bool)]
        ax.scatter(p_fail.x_ns_m, p_fail[field], s=18, marker="x", color="#9aa5b1", zorder=2)
        ax.scatter(p_pass.x_ns_m, p_pass[field], s=20, marker="o", color=C_TEAL, zorder=3)
        ax.axvline(station, color=C_RED, lw=1.2, ls="--", zorder=4)
        val = adopted["KA"] if field == "KA" else adopted["peak_de_deg"]
        ax.scatter(station, val, s=70, color=C_RED, edgecolors="white", lw=0.9, zorder=5)
        ax.text(0.96, 0.93, val_str, transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
                color="#8d2431", bbox=dict(facecolor="white", edgecolor="#e2b4b9", alpha=0.94, pad=3.5))
        ax.set_xlabel(r"4000 kg 非结构质量安装站位 $x_{\mathrm{ns}}$ (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)
    axes[1, 1].axhline(15.0, color=C_PURPLE, ls=":", lw=1.1)

    bottom_handles = [
        Patch(facecolor=C_TEAL, alpha=0.18, label="全五工况 R1 闭环可行区间（7.55–9.65 m）"),
        Line2D([], [], marker="o", ls="", color=C_TEAL, ms=5.5, label="通过全部约束站位"),
        Line2D([], [], marker="x", ls="", color="#9aa5b1", ms=5.5, label="未全通过站位"),
        Line2D([], [], color=C_RED, ls="--", lw=1.3, label="采用共享站位（8.55 m）"),
        Line2D([], [], color=C_PURPLE, ls=":", lw=1.2, label=r"$15^\circ$ 舵偏采样边界"),
    ]
    fig.legend(handles=bottom_handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=8.4)
    fig.suptitle("阶段 I 固定机身外形与共享质心站位联合优化及闭环可行窗口分析", y=0.968, fontsize=12.2)
    return export_figure(fig, out_dir, "fig_ch3_03_base_4d_pareto_and_xns_scan", dpi)


# =====================================================================
# 图 3-4：阶段 I 固定机身外形优化前后对比
# =====================================================================
def plot_fig_3_04(out_dir: Path, base_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import reconstruct_geometry
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import _silhouette_2d, _plot_silhouette_rings

    adopted = base_data["summary"]["adopted"]
    params = [adopted[n] for n in ("Lhead_mm", "Hbody_mm", "Wbody_mm")]
    xyz, moved, conn = reconstruct_geometry(params)

    fig = plt.figure(figsize=(12.0, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 0.80], left=0.07, right=0.95,
                          bottom=0.15, top=0.90, wspace=0.28, hspace=0.35)

    ax = fig.add_subplot(gs[0, 0], projection="3d", proj_type="ortho")
    faces = moved[conn - 1]
    norms = np.linalg.norm(moved - xyz, axis=1) * 1000.0
    colors = norms[conn - 1].mean(axis=1)
    vmax = float(norms.max())
    coll = Poly3DCollection(faces, linewidths=0.02, edgecolors="#cccccc", cmap="cividis")
    coll.set_array(colors)
    coll.set_clim(0, max(vmax, 1.0))
    ax.add_collection3d(coll)
    lo, hi = moved.min(axis=0), moved.max(axis=0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo)
    ax.view_init(24, -125)
    ax.set_axis_off()
    cb = fig.colorbar(coll, ax=ax, shrink=0.76, pad=0.01, fraction=0.042, ticks=np.linspace(0, vmax, 5))
    cb.set_label("表面变形位移 (mm)", fontsize=8.5)
    cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.0f"))
    box = gs[0, 0].get_position(fig)
    fig.text(box.x0, box.y1 + 0.015, "(a) 机身外形优化表面变形位移云图", ha="left", va="bottom", fontsize=10.2)
    peak = int(np.argmax(norms))
    ax.scatter(*moved[peak], s=20, c="white", edgecolors=C_RED, lw=0.9, zorder=10)
    fig.canvas.draw()
    px, py, _ = proj3d.proj_transform(*moved[peak], ax.get_proj())
    tip = ax.transAxes.inverted().transform(ax.transData.transform((px, py)))
    ax.annotate(f"机头最大收缩：{vmax:.1f} mm", xy=tip, xytext=(0.03, 0.04),
                xycoords="axes fraction", textcoords="axes fraction", fontsize=8.0, ha="left",
                color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))

    view_titles = [
        ((0, 1), "(b) 俯视图等比例轮廓对比（XY 平面）", "纵向坐标 $X$ (m)", "展向坐标 $Y$ (m)"),
        ((0, 2), "(c) 侧视图等比例轮廓对比（XZ 平面）", "纵向坐标 $X$ (m)", "垂向坐标 $Z$ (m)"),
        ((1, 2), "(d) 正视图等比例轮廓对比（YZ 平面）", "展向坐标 $Y$ (m)", "垂向坐标 $Z$ (m)"),
    ]
    for i, (dims, title, xl, yl) in enumerate(view_titles):
        r, c = (i + 1) // 2, (i + 1) % 2
        v = fig.add_subplot(gs[r, c])
        for coords, col, ls in [(xyz, C_GRAY, "--"), (moved, C_NAVY, "-")]:
            geom = _silhouette_2d(coords, conn, dims)
            _plot_silhouette_rings(v, geom, col, ls, 1.35, 3)
        v.set_aspect("equal", adjustable="box")
        v.set_xlabel(xl)
        v.set_ylabel(yl)
        v.set_title(title, loc="left", pad=6)

    fig.legend([Line2D([], [], color=C_GRAY, ls="--", lw=1.4), Line2D([], [], color=C_NAVY, ls="-", lw=1.6)],
               ["初始零号构型（Shape 0）", r"阶段 I 冻结最优机身构型 $x_g^*$"],
               loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=2, frameon=False, fontsize=9.2)
    param_txt = (
        rf"冻结机身参数增量：头部长度 $\Delta L_{{\mathrm{{head}}}}={params[0]:+.1f}\ \mathrm{{mm}}$（缩短）   "
        rf"机身高度 $\Delta H_{{\mathrm{{body}}}}={params[1]:+.1f}\ \mathrm{{mm}}$（微增）   "
        rf"机身宽度 $\Delta W_{{\mathrm{{body}}}}={params[2]:+.1f}\ \mathrm{{mm}}$（收窄）"
    )
    fig.text(0.5, 0.018, param_txt, ha="center", va="center", fontsize=8.8, color="#2d3748")
    fig.suptitle("阶段 I 固定机身外形优化前后几何对比（$x_g^*$ 在第 3～5 章长期冻结沿用）", y=0.965, fontsize=12.0)
    return export_figure(fig, out_dir, "fig_ch3_04_base_geometry_comparison", dpi)


# =====================================================================
# 图 3-5：阶段 I 固定基准三通道 15 s 闭环俯仰与滚转响应对比（5×5）
# =====================================================================
def plot_fig_3_05(out_dir: Path, base_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import command_fraction

    traj = base_data["selected_trajectories"]
    fig, axes = plt.subplots(5, 5, figsize=(16.2, 11.8), sharex="col")
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.075, top=0.885, wspace=0.25, hspace=0.32)

    ylabels = [
        r"俯仰攻角 $\Delta\alpha\ (^\circ)$",
        r"升降舵偏角 $\delta_e\ (^\circ)$",
        r"滚转角 $\Delta\phi\ (^\circ)$",
        r"侧滑角 $\beta\ (^\circ)$",
        r"副翼 $\delta_a$ / 方向舵 $\delta_r\ (^\circ)$",
    ]
    for col, ma in enumerate(MACHS):
        for strat, col_c, ls, lw, zo in [
            ("Shape0_at_adopted_xns", C_GRAY, "-.", 1.25, 2),
            ("Adopted_RT_Knee", C_BLUE, "-", 1.65, 3),
        ]:
            pp = traj[(traj.Mach == ma) & (traj.strategy == strat) & (traj.trial == "pitch")].iloc[::4]
            pr = traj[(traj.Mach == ma) & (traj.strategy == strat) & (traj.trial == "roll")].iloc[::4]
            tp, tr = pp.time_s.to_numpy(), pr.time_s.to_numpy()
            axes[0, col].plot(tp, np.rad2deg(pp.alpha_rad.to_numpy() - pp.alpha_rad.iloc[0]), color=col_c, ls=ls, lw=lw, zorder=zo)
            axes[1, col].plot(tp, np.rad2deg(pp.elevator_rad.to_numpy()), color=col_c, ls=ls, lw=lw, zorder=zo)
            axes[2, col].plot(tr, np.rad2deg(pr.phi_rad.to_numpy() - pr.phi_rad.iloc[0]), color=col_c, ls=ls, lw=lw, zorder=zo)
            axes[3, col].plot(tr, np.rad2deg(pr.beta_rad.to_numpy()), color=col_c, ls=ls, lw=lw, zorder=zo)
            axes[4, col].plot(tr, np.rad2deg(pr.aileron_rad.to_numpy()), color=col_c, ls=ls, lw=lw, zorder=zo)
            axes[4, col].plot(tr, np.rad2deg(pr.rudder_rad.to_numpy()), color=C_ORANGE if strat == "Adopted_RT_Knee" else "#9aa5b1",
                              ls="--", lw=1.35 if strat == "Adopted_RT_Knee" else 1.0, zorder=zo)

        t = np.linspace(0, 15, 751)
        cmd = command_fraction(t)
        axes[0, col].plot(t, 2.0 * cmd, "k:", lw=1.2, zorder=1)
        axes[2, col].plot(t, 5.0 * cmd, "k:", lw=1.2, zorder=1)
        # 门限线
        for sgn in (-1, 1):
            axes[1, col].axhline(sgn * 15, color=C_PURPLE, ls=":", lw=0.75)
            axes[1, col].axhline(sgn * 40, color=C_RED, ls="--", lw=0.75)
            b_lim = 0.99 if ma == 0.6 else 1.5
            axes[3, col].axhline(sgn * b_lim, color=C_RED, ls="--", lw=0.75)
            if ma == 12.0:
                axes[3, col].axhline(sgn * 1.2, color=C_ORANGE, ls=":", lw=0.8)
            axes[4, col].axhline(sgn * 20, color=C_PURPLE, ls=":", lw=0.75)
            axes[4, col].axhline(sgn * 30, color=C_RED, ls="--", lw=0.75)
        axes[2, col].set_ylim(-0.35, 5.55)
        axes[3, col].set_ylim(-1.65, 1.65)
        axes[4, col].set_ylim(-33.5, 33.5)
        axes[0, col].set_title(f"Ma {ma:g}（15 s 统一窗口）", fontsize=10.2, pad=6)
        axes[4, col].set_xlabel("时间 $t$ (s)")
        for ri in range(5):
            axes[ri, col].set_xlim(0, 15)
            axes[ri, col].set_xticks([0, 5, 10, 15])
            if col == 0:
                axes[ri, col].set_ylabel(ylabels[ri])

    handles = [
        Line2D([], [], color=C_BLUE, ls="-", lw=1.8, label=r"采用基准构型 $P_{F,A}^{R*}$（$x_g^*, x_w^{R*}=8.55\ \mathrm{m}$）"),
        Line2D([], [], color=C_GRAY, ls="-.", lw=1.3, label=r"同站位初始零号构型（Shape 0）"),
        Line2D([], [], color="black", ls=":", lw=1.3, label=r"参考指令（$+2^\circ$ 俯仰 / $+5^\circ$ 滚转）"),
        Line2D([], [], color=C_BLUE, ls="-", lw=1.5, label=r"副翼 $\delta_a$（实线）"),
        Line2D([], [], color=C_ORANGE, ls="--", lw=1.5, label=r"方向舵 $\delta_r$（虚线）"),
        Line2D([], [], color=C_RED, ls="--", lw=0.9, label=r"硬限幅（$\delta_e\pm40^\circ$、$\delta_r\pm30^\circ$、$\beta$ 上限）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.948), ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("阶段 I 固定基准构型全五马赫三通道 14 状态 BTT 闭环时域响应对比", y=0.982, fontsize=12.6)
    return export_figure(fig, out_dir, "fig_ch3_05_base_3ch_closedloop_responses", dpi)


# =====================================================================
# 图 3-6：阶段 II 61 变构多保真代理与闭环独立留出验证
# =====================================================================
def plot_fig_3_06(out_dir: Path, morph_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import COEFFICIENTS, COEFFICIENT_SYMBOLS

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))
    fig.subplots_adjust(left=0.08, right=0.965, top=0.91, bottom=0.075, wspace=0.28, hspace=0.34)

    a = morph_data["aero"]
    stage1 = morph_data["stage1"]
    n_mass = morph_data["summary"]["source_counts"]["mass_rows"]
    n_low_ho = morph_data["summary"]["holdout_low_sites"]
    n_fit = len(morph_data["summary"]["fit_ids"])
    improved = int((stage1.holdout_stage2_RMSE < stage1.holdout_low_RMSE).sum())
    for j, (col, title) in enumerate([
        ("holdout_stage1_RMSE", f"(a) 阶段 1 代理（{n_mass} 低保真锚点）归一化留出 RMSE"),
        ("holdout_stage2_RMSE", f"(b) 严格阶段 2 代理（剔除 4 留出，{n_low_ho} 低保真 + {n_fit} Fluent）"),
    ]):
        matrix = stage1.pivot(index="coefficient", columns="Mach", values=col).reindex(index=COEFFICIENTS, columns=MACHS)
        scale = a.groupby("coefficient").truth.apply(lambda x: max(np.mean(np.abs(x)), 1e-6))
        norm_err = np.log10(np.maximum(matrix.to_numpy() / scale.reindex(matrix.index).to_numpy()[:, None], 1e-6))
        im = axes[0, j].imshow(norm_err, aspect="auto", cmap="viridis", vmin=-4, vmax=0)
        axes[0, j].set_xticks(range(5), [f"{m:g}" for m in MACHS])
        axes[0, j].set_yticks(range(21), [COEFFICIENT_SYMBOLS[c] for c in COEFFICIENTS], fontsize=7.6)
        axes[0, j].set_xlabel("马赫数 Ma")
        axes[0, j].set_title(title, loc="left", pad=6)
        axes[0, j].grid(False)
        cb = fig.colorbar(im, ax=axes[0, j], shrink=0.88, pad=0.02)
        cb.set_label(r"$\log_{10}$（归一化留出 RMSE）", fontsize=8.4)

    # (c) 闭环 J_Ck 独立留出吻合
    ax = axes[1, 0]
    c = morph_data["closedloop"]
    m_cols = [C_BLUE, C_TEAL, C_ORANGE, C_PURPLE, C_RED]
    for ma, col_c in zip(MACHS, m_cols):
        part = c[c.Mach == ma]
        ax.scatter(part.true_J_Ck, part.pred_J_Ck, s=44, color=col_c, edgecolors="white", linewidths=0.5, label=f"Ma {ma:g}", zorder=4)
    vals = c[["true_J_Ck", "pred_J_Ck"]].to_numpy()
    lims = [np.nanmin(vals) * 0.93, np.nanmax(vals) * 1.05]
    ax.plot(lims, lims, "--", color="#444444", lw=1.1, label="理想吻合线")
    rmse_jc = float(np.sqrt(np.nanmean((c.pred_J_Ck - c.true_J_Ck) ** 2)))
    ax.text(0.05, 0.94, f"4 独立留出外形 × 5 马赫\n（同八维权重闭环）\n预测 RMSE = {rmse_jc:.6f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.5))
    ax.set_xlabel(r"原生 Fluent 闭环跟踪代价 $J_{C,k}$")
    ax.set_ylabel(r"多保真代理预测代价 $J_{C,k}$")
    ax.set_title("(c) 独立留出构型同权重闭环控制代价预测一致性", loc="left", pad=6)
    ax.legend(loc="lower right", ncol=2, fontsize=7.8)

    # (d) 三通道逐回路裕度偏差箱线图
    ax = axes[1, 1]
    fields = ["GM_e_dB", "GM_a_dB", "GM_r_dB", "PM_e_deg", "PM_a_deg", "PM_r_deg"]
    labels_d = ["升降舵\nGM (dB)", "副翼\nGM (dB)", "方向舵\nGM (dB)", "升降舵\nPM (°)", "副翼\nPM (°)", "方向舵\nPM (°)"]
    errors = [c["error_" + f].replace([np.inf, -np.inf], np.nan).dropna().to_numpy() for f in fields]
    bp = ax.boxplot(errors, tick_labels=labels_d, showfliers=True, patch_artist=True,
                    boxprops=dict(facecolor="#dce8f2", edgecolor=C_NAVY, lw=1.0),
                    medianprops=dict(color=C_RED, lw=1.5),
                    whiskerprops=dict(color=C_NAVY, lw=0.9),
                    capprops=dict(color=C_NAVY, lw=0.9))
    ax.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax.set_ylabel("代理预测 - 原生 Fluent 偏差（dB 或 °）")
    ax.set_title("(d) 独立留出构型三通道逐回路增益/相位裕度预测偏差", loc="left", pad=6)

    fig.suptitle(f"阶段 II {n_mass} 变构多保真气动与闭环代理模型独立留出验证（{improved}/105 项降误差）", y=0.968, fontsize=12.2)
    return export_figure(fig, out_dir, "fig_ch3_06_morph_multifidelity_validation", dpi)


# =====================================================================
# 图 3-7：阶段 II 十策略帕累托前沿与四步贡献分解
# =====================================================================
def plot_fig_3_07(out_dir: Path, morph_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_morph_ch3_coopt import BASE, TUNED, PF, PM

    fig = plt.figure(figsize=(13.2, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.25, left=0.07, right=0.97, top=0.88, bottom=0.14)
    left = gs[0, 0].subgridspec(2, 1, height_ratios=[1.0, 3.6], hspace=0.06)
    ax_top = fig.add_subplot(left[0])
    ax_bot = fig.add_subplot(left[1], sharex=ax_top)
    ax_r = fig.add_subplot(gs[0, 1])

    # 联合前沿曲线
    pf_f = morph_data["PF"].sort_values("K_A")
    pm_f = morph_data["PM"].sort_values("K_A")
    ax_bot.plot(pf_f.K_A, pf_f.J_C, "o-", color=C_BLUE, lw=1.6, ms=4.2, label=r"$P_F^R$ 跨工况固定联合前沿")
    ax_bot.plot(pm_f.K_A, pm_f.J_C, ".-", color=C_RED, lw=1.6, ms=3.5, label=r"$P_M^R$ 逐工况变构联合前沿")

    st = morph_data["strategies"].set_index("strategy")
    # 基准点（上方断轴区）
    r_base, r_tuned = st.loc[BASE], st.loc[TUNED]
    ax_top.scatter(r_base.K_A, r_base.J_C, s=75, color=C_GRAY, marker="x", lw=2.0, zorder=5)
    ax_top.scatter(r_tuned.K_A, r_tuned.J_C, s=70, color=C_TEAL, edgecolors="white", lw=0.8, zorder=5)
    b_tag = "可行" if bool(r_base.all_feasible) else "不可行"
    t_tag = "可行" if bool(r_tuned.all_feasible) else "不可行"
    ax_top.annotate(rf"$P_{{F,A}}^{{R*}}$ 原权重（{b_tag}，$J_C={r_base.J_C:.4f}$）", (r_base.K_A, r_base.J_C),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.8, color="#444444")
    ax_top.annotate(rf"$P_{{F,A}}^{{R*}}$ 重整定（{t_tag}，$J_C={r_tuned.J_C:.4f}$）", (r_tuned.K_A, r_tuned.J_C),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=7.8, color=C_TEAL)
    j_vals = sorted([float(r_tuned.J_C), float(r_base.J_C)])
    j_pad = max(0.0025, 0.25 * (j_vals[1] - j_vals[0]))
    ax_top.set_ylim(j_vals[0] - j_pad, j_vals[1] + j_pad)
    ax_top.set_yticks(j_vals, [f"{v:.4f}" for v in j_vals])
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.set_title("(a) 共同冻结硬件下十策略 $(K_A, J_C)$ 帕累托权衡", loc="left", pad=8)

    # 下方前沿细览：标出膝点、顺序点、61 离散点
    r_pf, r_pm = st.loc[PF], st.loc[PM]
    r_pf_seq, r_pm_seq = st.loc["P_F,seq^R*"], st.loc["P_M,seq^R*"]
    r_pf_d61, r_pm_d61 = st.loc["P_F,disc61^R*"], st.loc["P_M,disc61^R*"]

    ax_bot.scatter(r_pf.K_A, r_pf.J_C, s=115, marker="D", color=C_BLUE, edgecolors="k", lw=0.8, zorder=7, label=r"$P_F^{R*}$ 固定膝点")
    ax_bot.scatter(r_pm.K_A, r_pm.J_C, s=180, marker="*", color=C_RED, edgecolors="k", lw=0.8, zorder=8, label=r"$P_M^{R*}$ 变构膝点")
    ax_bot.scatter(r_pf_seq.K_A, r_pf_seq.J_C, s=68, marker="^", color=C_ORANGE, edgecolors="k", lw=0.7, zorder=6, label=r"$P_{F,\mathrm{seq}}^{R*}$ / $P_{M,\mathrm{seq}}^{R*}$ 顺序最优")
    ax_bot.scatter(r_pm_seq.K_A, r_pm_seq.J_C, s=68, marker="^", color=C_ORANGE, edgecolors="k", lw=0.7, zorder=6)
    ax_bot.scatter([r_pf_d61.K_A, r_pm_d61.K_A], [r_pf_d61.J_C, r_pm_d61.J_C], s=55, marker="s",
                   facecolors="none", edgecolors=C_PURPLE, lw=1.3, zorder=6, label=r"61 离散基准（固定/变构）")

    ax_bot.annotate(rf"$P_M^{{R*}}$ 膝点", (r_pm.K_A, r_pm.J_C), xytext=(-58, -14), textcoords="offset points",
                    fontsize=8.0, color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    ax_bot.annotate(rf"$P_F^{{R*}}$ 膝点", (r_pf.K_A, r_pf.J_C), xytext=(-60, 8), textcoords="offset points",
                    fontsize=8.0, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax_bot.annotate(rf"$P_{{M,\mathrm{{seq}}}}^{{R*}}$", (r_pm_seq.K_A, r_pm_seq.J_C), xytext=(-38, 12), textcoords="offset points",
                    fontsize=7.6, color="#9c4a1a", arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))

    trade = np.concatenate([pf_f.J_C, pm_f.J_C])
    pad_y = 0.14 * np.ptp(trade)
    ax_bot.set_ylim(trade.min() - pad_y, trade.max() + pad_y)
    ax_bot.set_xlim(min(float(r_base.K_A), float(pf_f.K_A.min())) - 0.003,
                    max(float(pm_f.K_A.max()), float(r_pm_seq.K_A)) + 0.003)
    ax_bot.set_xlabel(r"五马赫综合气动效率 $K_A$（越大越优）")
    ax_bot.set_ylabel(r"综合闭环跟踪误差 $J_C$（越小越优）")
    ax_bot.legend(loc="lower left", fontsize=7.5, ncol=1)

    # 断轴斜杠
    for ax_s, y_pos in [(ax_top, 0), (ax_bot, 1)]:
        for x_pos in [0, 1]:
            ax_s.plot([x_pos - 0.012, x_pos + 0.012], [y_pos - 0.018, y_pos + 0.018],
                      transform=ax_s.transAxes, color="#333333", lw=1.0, clip_on=False)

    # (b) 四步贡献分解
    dep = morph_data["decomposition"]
    x = np.arange(4)
    w = 0.34
    b1 = ax_r.bar(x - w / 2, dep.delta_K_A, width=w, color=C_BLUE, alpha=0.88, label=r"气动收益 $\Delta K_A$（正为更优）")
    b2 = ax_r.bar(x + w / 2, -dep.delta_J_C, width=w, color=C_RED, alpha=0.86, label=r"控制改善 $-\Delta J_C$（正为误差下降）")
    ax_r.axhline(0, color="#333333", lw=1.0, zorder=3)
    for xi, (dka, djc) in enumerate(zip(dep.delta_K_A, -dep.delta_J_C)):
        ax_r.text(xi - w / 2, dka + (0.0008 if dka >= 0 else -0.0018), f"{dka:+.4f}",
                  ha="center", va="bottom" if dka >= 0 else "top", fontsize=7.6, color=C_NAVY)
        ax_r.text(xi + w / 2, djc + (0.0008 if djc >= 0 else -0.0018), f"{djc:+.4f}",
                  ha="center", va="bottom" if djc >= 0 else "top", fontsize=7.6, color=C_RED)
    ax_r.set_xticks(x, ["步骤①\n控制重整定", "步骤②\n固定顺序变构", "步骤③\n固定联合权衡", "步骤④\n逐工况变构调度"], fontsize=8.4)
    ax_r.set_ylabel(r"单步增量改善量（$\Delta K_A$ 或 $-\Delta J_C$）")
    vals_r = np.concatenate([dep.delta_K_A.to_numpy(float), (-dep.delta_J_C).to_numpy(float)])
    ax_r.set_ylim(min(-0.006, float(vals_r.min()) - 0.0045), max(0.0325, float(vals_r.max()) + 0.0055))
    ax_r.set_title("(b) 四步成对设计贡献定量分解", loc="left", pad=8)
    ax_r.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("阶段 II 变构—控制协同优化十策略帕累托权衡与四步贡献分解", y=0.96, fontsize=12.2)
    return export_figure(fig, out_dir, "fig_ch3_07_morph_pareto_and_decomposition", dpi)


# =====================================================================
# 图 3-8：第 3 章跨速域变构规律（前缘后掠角 Λ_o）、静态匹配与三通道裕度
# =====================================================================
def plot_fig_3_08(out_dir: Path, morph_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_morph_ch3_coopt import PF, PM

    det = morph_data["details"].copy()
    det["sweep_le_deg"] = hl_mm_to_sweep_deg(det["m_wing_HL"])

    fig, axes = plt.subplots(2, 4, figsize=(15.4, 8.1))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.820, bottom=0.085, wspace=0.28, hspace=0.39)

    fields = [
        ("m_wing_SF_deg", r"外翼上反角 $\Gamma_o\ (^\circ)$", "(a) 外翼上反角调度"),
        ("m_wing_TW_deg", r"翼尖扭转角 $\theta_{\mathrm{tw}}\ (^\circ)$", "(b) 翼尖扭转角调度"),
        ("sweep_le_deg", r"外翼前缘后掠角 $\Lambda_o\ (^\circ)$", "(c) 外翼前缘后掠角调度"),
        ("trim_elevator_deg", r"配平升降舵 $\delta_{e,\mathrm{trim}}\ (^\circ)$", "(d) 无动力配平升降舵"),
        ("SM", r"纵向静裕度 $\mathrm{SM}$", "(e) 跨速域静裕度匹配"),
        ("detLN", r"横航向耦合行列式 $\det(L,N)$", "(f) 横航向操纵耦合度量"),
        ("GM_min_db", "三通道增益裕度 GM (dB)", "(g) 逐回路增益裕度"),
        ("PM_min_deg", r"三通道相位裕度 PM $(^\circ)$", "(h) 逐回路相位裕度"),
    ]
    xm = np.arange(5)
    for ax, (field, ylabel, title) in zip(axes.flat, fields):
        for name, color, mk, lbl in [(PF, C_BLUE, "s", r"固定最优 $P_F^{R*}$"), (PM, C_RED, "o", r"逐工况变构 $P_M^{R*}$")]:
            part = det[det.strategy == name].sort_values("Mach")
            if field in ("GM_min_db", "PM_min_deg"):
                chs = ["GM_e_dB", "GM_a_dB", "GM_r_dB"] if field == "GM_min_db" else ["PM_e_deg", "PM_a_deg", "PM_r_deg"]
                for ch, ls in zip(chs, ["-", "--", ":"]):
                    ax.plot(xm, part[ch], marker=mk, ms=3.8, ls=ls, color=color, lw=1.3)
            else:
                ax.plot(xm, part[field], marker=mk, ms=5.0, ls="-", color=color, lw=1.6, label=lbl)
        ax.set_xticks(xm, [f"{m:g}" for m in MACHS])
        ax.set_xlabel("马赫数 Ma")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=6)

    # 参考线与物理边界
    axes[0, 2].axhline(SWEEP0_DEG, color=C_GRAY, ls=":", lw=1.0)
    axes[0, 2].axhline(hl_mm_to_sweep_deg(2500.0), color=C_GRAY, ls="--", lw=0.9)
    axes[0, 2].text(0.08, SWEEP0_DEG + 0.40, r"基准 $57.17^\circ$", fontsize=7.6, color=C_GRAY)
    axes[0, 2].text(2.25, 69.35, r"上限 $68.90^\circ$", fontsize=7.6, color=C_GRAY)
    axes[0, 2].set_ylim(55.8, 71.3)

    axes[0, 3].axhline(20, ls="--", color=C_RED, lw=0.9)
    axes[0, 3].axhline(-20, ls="--", color=C_RED, lw=0.9)
    axes[0, 3].text(2.6, -19.2, r"设计边界 $\pm20^\circ$", fontsize=7.6, color=C_RED)

    axes[1, 0].plot(xm, [-0.15, 0.02, 0.02, 0.02, 0.0], "-.", color="#555555", lw=1.2, label="静稳下限")
    axes[1, 0].legend(loc="lower right", fontsize=7.4)
    axes[1, 2].axhline(6.0, ls="--", color=C_RED, lw=1.0)
    axes[1, 3].axhline(45.0, ls="--", color=C_RED, lw=1.0)
    axes[1, 2].set_ylim(0, 30)
    axes[1, 3].set_ylim(40, 110)

    pf_lam = float(det[det.strategy == PF].sweep_le_deg.iloc[0])
    pm_lams = det[det.strategy == PM].sweep_le_deg
    top_handles = [
        Line2D([], [], color=C_BLUE, marker="s", lw=1.6, label=rf"跨工况固定最优 $P_F^{{R*}}$（$\Lambda_o={pf_lam:.2f}^\circ$）"),
        Line2D([], [], color=C_RED, marker="o", lw=1.6, label=rf"逐工况变构最优 $P_M^{{R*}}$（$\Lambda_o\in[{pm_lams.min():.2f}^\circ,{pm_lams.max():.2f}^\circ]$）"),
        Line2D([], [], color="#333333", ls="-", lw=1.3, label="升降舵回路（实线）"),
        Line2D([], [], color="#333333", ls="--", lw=1.3, label="副翼回路（虚线）"),
        Line2D([], [], color="#333333", ls=":", lw=1.3, label="方向舵回路（点线）"),
        Line2D([], [], color=C_RED, ls="--", lw=1.0, label=r"门限（$\mathrm{GM}\geq 6\ \mathrm{dB},\ \mathrm{PM}\geq 45^\circ$）"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=3, frameon=False, fontsize=8.6)
    fig.suptitle("第 3 章刚性模型跨速域变构调度规律、气动静稳匹配与三通道稳定裕度", y=0.985, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch3_08_morph_schedule_and_margins", dpi)


# =====================================================================
# 图 3-9：第 3 章 6 组采用连续变构外形三维对比画廊（全部角度表述）
# =====================================================================
def plot_fig_3_09(out_dir: Path, model: dict, dpi: int) -> dict:
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import PARAMETERS, reconstruct_xyz
    from Nastran.ch4_plot_geometry import _outline_3d_polylines, _shaded_face_colors

    handoff = json.loads(
        (PROJECT / "output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json").read_text(encoding="utf-8-sig")
    )
    s = handoff["strategies"]
    pf_xm = [s["P_F_R_star_knee"]["per_mach"][0]["x_m"][k] for k in PARAMETERS]
    panel_cfgs = [("(a) 固定最优 $P_F^{R*}$（全五马赫共用）", pf_xm,
                   f"$K_A={s['P_F_R_star_knee']['K_A']:.4f},\\ J_C={s['P_F_R_star_knee']['J_C']:.4f}$")]
    tags = ("(b)", "(c)", "(d)", "(e)", "(f)")
    for tag, row in zip(tags, s["P_M_R_star_knee"]["per_mach"]):
        ma = row["Mach"]
        xm = [row["x_m"][k] for k in PARAMETERS]
        panel_cfgs.append((f"{tag} 逐工况变构 $P_M^{{R*}}$ — Ma {ma:g}", xm,
                           f"$L/D={row['LD']:.2f},\\ \\delta_e={row['trim_elevator_deg']:+.2f}^\\circ$"))

    ref = model["base"]
    base_xyz = ref.xyz
    conn = ref.connectivity
    reg = ref.region_ids

    xyzs = [reconstruct_xyz(model, xm) for _, xm, _ in panel_cfgs]
    norms_list = [np.linalg.norm(xyz - base_xyz, axis=1) * 1000.0 for xyz in xyzs]
    all_pts = np.vstack([base_xyz] + xyzs)
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    span = upper - lower

    elev, azim = 28.0, -132.0
    base_polylines = _outline_3d_polylines(base_xyz, conn, reg, (6, 7, 10, 11), elev, azim)
    vmax = max(2500.0, float(np.ceil(max(n.max() for n in norms_list) / 500.0) * 500.0))
    fixed_thresh = 20.0
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_under("#c6d0db")
    norm = Normalize(fixed_thresh, vmax)

    fig = plt.figure(figsize=(16.8, 9.6), facecolor="white")
    fig.suptitle("第 3 章刚性协同优化 6 组采用连续变构外形三维对比（相对基准外形 $\\mathrm{M00}_{\\mathrm{ref}}$）",
                 fontsize=13.2, y=0.978)
    handles = [
        Line2D([], [], color="#1f2933", linestyle=(0, (5, 3)), linewidth=1.5, label=r"基准 $\mathrm{M00}_{\mathrm{ref}}$ 外翼轮廓"),
        Patch(facecolor="#c6d0db", edgecolor="#7f8b98", linewidth=0.6, label=r"固定机身与内翼（位移 $< 20\ \mathrm{mm}$）"),
        Patch(facecolor="#b12a90", edgecolor="none", label=r"变构翼面（按节点位移 $\Vert\Delta\mathbf{r}\Vert$ 着色）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 0.935), ncol=3, frameon=False, fontsize=9.2)

    col_x = (0.072, 0.354, 0.636)
    row_y = (0.455, 0.045)
    w, h = 0.252, 0.335
    for idx, ((title, xm, perf), xyz, norms) in enumerate(zip(panel_cfgs, xyzs, norms_list)):
        r, c = divmod(idx, 3)
        ax = fig.add_axes((col_x[c], row_y[r], w, h), projection="3d")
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
        ax.set_zlim(-2.6, 3.6)
        ax.set_zticks([-2, 0, 2])
        ax.grid(False)

        sf, tw, hl = xm
        lam = hl_mm_to_sweep_deg(hl)
        dlam = lam - SWEEP0_DEG
        fig.text(col_x[c] + 0.5 * w, row_y[r] + h + 0.048, title, ha="center", va="bottom", fontsize=10.0, color="#1a222b")
        fig.text(col_x[c] + 0.5 * w, row_y[r] + h + 0.002,
                 rf"$\Gamma_o={sf:+.1f}^\circ,\ \theta_{{\mathrm{{tw}}}}={tw:+.1f}^\circ,\ \Lambda_o={lam:.2f}^\circ\ ({dlam:+.2f}^\circ)$"
                 + "\n" + perf,
                 ha="center", va="bottom", fontsize=8.0, linespacing=1.25, color="#3a4450")

    cax = fig.add_axes((0.922, 0.14, 0.014, 0.68))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, extend="min")
    ticks = [20] + list(range(500, int(vmax) + 1, 500))
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([str(t) for t in ticks])
    cbar.set_label(r"相对基准 $\mathrm{M00}_{\mathrm{ref}}$ 表面节点位移 $\Vert\Delta\mathbf{r}\Vert$ (mm)", fontsize=9.2, labelpad=7)
    fig.text(0.47, 0.012,
             r"共享硬件：$x_g^*$、$x_{s0}=[7,7,7,5]\ \mathrm{mm}$、$x_w^{R*}=8.55\ \mathrm{m}$；1:1 正交投影（无变形放大）；61 网格运动学留一重建误差 $<10^{-11}\ \mathrm{mm}$。",
             ha="center", fontsize=8.5, color="#4a5560")
    return export_figure(fig, out_dir, "fig_ch3_09_morph_geometry_3d_gallery", dpi, tight=False)


# =====================================================================
# 图 3-10：第 3 章采用构型三视图叠加与翼尖扭转剖面细节
# =====================================================================
def plot_fig_3_10(out_dir: Path, model: dict, dpi: int) -> dict:
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import _silhouette_2d, _plot_silhouette_rings
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import PARAMETERS, reconstruct_xyz, wingtip_section

    handoff = json.loads(
        (PROJECT / "output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json").read_text(encoding="utf-8-sig")
    )
    s = handoff["strategies"]
    configs = [("基准 $\\mathrm{M00}_{\\mathrm{ref}}$", [0, 0, 0], C_GRAY, "--")]
    configs.append((r"固定最优 $P_F^{R*}$", [s["P_F_R_star_knee"]["per_mach"][0]["x_m"][k] for k in PARAMETERS], C_NAVY, "-."))
    m_cols = [C_BLUE, C_TEAL, C_ORANGE, C_PURPLE, C_RED]
    for row, col_c in zip(s["P_M_R_star_knee"]["per_mach"], m_cols):
        configs.append((rf"$P_M^{{R*}}$ Ma {row['Mach']:g}", [row["x_m"][k] for k in PARAMETERS], col_c, "-"))

    xyzs = [reconstruct_xyz(model, xm) for _, xm, _, _ in configs]
    conn = model["base"].connectivity
    station = np.floor(100 * (min(xyz[:, 1].max() for xyz in xyzs) - 0.05)) / 100
    sections = [wingtip_section(xyz, conn, station) for xyz in xyzs]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.885, bottom=0.11, wspace=0.22, hspace=0.30)

    specs = [
        ((0, 1), "(a) 俯视图轮廓叠加（XY 平面：展示前缘后掠角变化）", "纵向坐标 $X$ (m)", "展向坐标 $Y$ (m)"),
        ((0, 2), "(b) 侧视图轮廓叠加（XZ 平面）", "纵向坐标 $X$ (m)", "垂向坐标 $Z$ (m)"),
        ((1, 2), "(c) 正视图轮廓叠加（YZ 平面：展示外翼下反变化）", "展向坐标 $Y$ (m)", "垂向坐标 $Z$ (m)"),
        ((0, 2), rf"(d) 右翼尖剖面扭转放大（$Y={station:.2f}\ \mathrm{{m}}$，XZ 平面）", "纵向坐标 $X$ (m)", "垂向坐标 $Z$ (m)"),
    ]
    for idx, (ax, (dims, title, xl, yl)) in enumerate(zip(axes.flat, specs)):
        for j, ((lbl, _, col_c, ls), xyz) in enumerate(zip(configs, xyzs)):
            if idx == 3:
                sec = sections[j]
                ax.plot(sec[:, 0], sec[:, 1], color=col_c, ls=ls, lw=1.5)
            else:
                rings = _silhouette_2d(xyz, conn, dims)
                _plot_silhouette_rings(ax, rings, col_c, ls, 1.35, j + 2, alpha=0.9)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, loc="left", pad=6)

    sec_pts = np.vstack(sections)
    mn, mx = sec_pts.min(axis=0), sec_pts.max(axis=0)
    pad = 0.14 * (mx - mn)
    axes[1, 1].set_xlim(mn[0] - pad[0], mx[0] + pad[0])
    axes[1, 1].set_ylim(mn[1] - pad[1], mx[1] + pad[1])

    handles = [Line2D([], [], color=col_c, ls=ls, lw=1.6, label=lbl) for lbl, _, col_c, ls in configs]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=8.8)
    fig.suptitle("第 3 章采用连续构型等比例三视图叠加与右翼尖扭转细节", y=0.955, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch3_10_morph_geometry_three_view_overlay", dpi)


# =====================================================================
# 图 3-11：阶段 II 6 构型 60 例原生 Fluent 独立回代综合验证
# =====================================================================
def plot_fig_3_11(out_dir: Path, dpi: int) -> dict:
    bk_dir = PROJECT / "output/MA37B_RT_Morph_Knee_backsubstitution/results_analysis"
    rows = list(csv.DictReader((bk_dir / "native_replay_comparison.csv").open(encoding="utf-8-sig")))
    lookup = {(r["strategy"], float(r["Mach"]), r["model"]): r for r in rows}

    fig = plt.figure(figsize=(15.4, 11.1))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 1.0], wspace=0.28, hspace=0.40,
                          left=0.06, right=0.985, top=0.835, bottom=0.060)

    xm = np.arange(5)
    # 顶行 4 子图：静态与策略级回代对比
    # (a) 升阻比 L/D
    ax = fig.add_subplot(gs[0, 0])
    for key, col_c, mk, name in [("P_F_R_star_knee", C_BLUE, "s", r"$P_F^{R*}$"), ("P_M_R_star_knee", C_RED, "o", r"$P_M^{R*}$")]:
        y_sur = [float(lookup[key, ma, "Surrogate_inherited"]["LD"]) for ma in MACHS]
        y_nat = [float(lookup[key, ma, "Native_retuned"]["LD"]) for ma in MACHS]
        ax.plot(xm, y_sur, "--", marker=mk, mfc="white", color=col_c, lw=1.2, ms=4.5, label=f"{name} 代理")
        ax.plot(xm, y_nat, "-", marker=mk, color=col_c, lw=1.7, ms=4.8, label=f"{name} 原生 Fluent")
    ax.set_xticks(xm, [f"{m:g}" for m in MACHS])
    ax.set_xlabel("马赫数 Ma"); ax.set_ylabel("配平升阻比 $L/D$")
    ax.set_title("(a) 升阻比代理 vs 原生 Fluent", loc="left", pad=6)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")

    # (b) 闭环控制代价 J_Ck
    ax = fig.add_subplot(gs[0, 1])
    for key, col_c, mk, name in [("P_F_R_star_knee", C_BLUE, "s", r"$P_F^{R*}$"), ("P_M_R_star_knee", C_RED, "o", r"$P_M^{R*}$")]:
        y_sur = [float(lookup[key, ma, "Surrogate_inherited"]["J_Ck"]) for ma in MACHS]
        y_ret = [float(lookup[key, ma, "Native_retuned"]["J_Ck"]) for ma in MACHS]
        ax.plot(xm, y_sur, "--", marker=mk, mfc="white", color=col_c, lw=1.2, ms=4.5, label=f"{name} 代理")
        ax.plot(xm, y_ret, "-", marker=mk, color=col_c, lw=1.7, ms=4.8, label=f"{name} 原生重整定")
    ax.set_xticks(xm, [f"{m:g}" for m in MACHS])
    ax.set_xlabel("马赫数 Ma"); ax.set_ylabel(r"控制跟踪代价 $J_{C,k}$")
    ax.set_title("(b) 控制代价代理 vs 原生重整定", loc="left", pad=6)
    ax.legend(fontsize=7.2, loc="upper left")

    # (c) 配平升降舵 δ_e
    ax = fig.add_subplot(gs[0, 2])
    for key, col_c, mk, name in [("P_F_R_star_knee", C_BLUE, "s", r"$P_F^{R*}$"), ("P_M_R_star_knee", C_RED, "o", r"$P_M^{R*}$")]:
        y_sur = [float(lookup[key, ma, "Surrogate_inherited"]["trim_elevator_deg"]) for ma in MACHS]
        y_nat = [float(lookup[key, ma, "Native_retuned"]["trim_elevator_deg"]) for ma in MACHS]
        ax.plot(xm, y_sur, "--", marker=mk, mfc="white", color=col_c, lw=1.2, ms=4.5)
        ax.plot(xm, y_nat, "-", marker=mk, color=col_c, lw=1.7, ms=4.8)
    ax.axhline(-20, color=C_RED, ls=":", lw=0.9)
    ax.axhline(20, color=C_RED, ls=":", lw=0.9)
    ax.set_xticks(xm, [f"{m:g}" for m in MACHS])
    ax.set_xlabel("马赫数 Ma"); ax.set_ylabel(r"配平升降舵 $\delta_{e,\mathrm{trim}}\ (^\circ)$")
    ax.set_title("(c) 配平舵偏一致性检验", loc="left", pad=6)

    # (d) 综合策略级汇总（K_A 与 J_C 与通过数）
    ax = fig.add_subplot(gs[0, 3])
    modes = ["Surrogate_inherited", "Native_inherited", "Native_retuned"]
    mode_lbls = ["代理\n继承", "原生\n继承", "原生\n重整定"]
    x3 = np.arange(3)
    pf_jc = [np.mean([float(lookup["P_F_R_star_knee", ma, m]["J_Ck"]) for ma in MACHS]) for m in modes]
    pm_jc = [np.mean([float(lookup["P_M_R_star_knee", ma, m]["J_Ck"]) for ma in MACHS]) for m in modes]
    pf_ok = [sum(str(lookup["P_F_R_star_knee", ma, m]["all_feasible"]).lower() in ("1", "true") for ma in MACHS) for m in modes]
    pm_ok = [sum(str(lookup["P_M_R_star_knee", ma, m]["all_feasible"]).lower() in ("1", "true") for ma in MACHS) for m in modes]
    ax.bar(x3 - 0.20, pf_jc, width=0.35, color=C_BLUE, alpha=0.88, label=r"$P_F^{R*}$")
    ax.bar(x3 + 0.20, pm_jc, width=0.35, color=C_RED, alpha=0.86, label=r"$P_M^{R*}$")
    for xi in range(3):
        ax.text(xi - 0.20, pf_jc[xi] + 0.004, f"{pf_jc[xi]:.3f}\n({pf_ok[xi]}/5)", ha="center", va="bottom", fontsize=6.7, color=C_NAVY)
        ax.text(xi + 0.20, pm_jc[xi] + 0.004, f"{pm_jc[xi]:.3f}\n({pm_ok[xi]}/5)", ha="center", va="bottom", fontsize=6.7, color=C_RED)
    ax.set_xticks(x3, mode_lbls)
    ax.set_ylim(0, max(0.268, max(pf_jc + pm_jc) * 1.24))
    ax.set_ylabel(r"五马赫均值 $J_C$（括号为 R1 通过数）")
    ax.set_title("(d) 原生回代 R1 通过数与重整定代价", loc="left", pad=6)
    ax.legend(fontsize=7.6, loc="upper left")

    # 中下两行：4 代表马赫（Ma 0.6, 4, 8, 12）原生重整定滚转跟踪 Δφ（行 2）与侧滑角 β（行 3）
    rep_machs = [0.6, 4.0, 8.0, 12.0]
    for col, ma in enumerate(rep_machs):
        dur = 20.0 if ma >= 8 else 15.0
        hold, end = (10.5, 11.0) if ma >= 8 else (8.0, 8.5)
        ax_phi = fig.add_subplot(gs[1, col])
        ax_beta = fig.add_subplot(gs[2, col])

        for key, col_c, ls_sur, ls_ret in [
            ("P_F_R_star_knee", C_BLUE, "--", "-"),
            ("P_M_R_star_knee", C_RED, ":", "-"),
        ]:
            for mode, ls, lw, alpha in [("Surrogate_inherited", ls_sur, 1.15, 0.72), ("Native_retuned", ls_ret, 1.75, 0.95)]:
                gid = int(lookup[key, ma, mode]["geometry_id"])
                f_roll = bk_dir / f"G{gid}_Ma{ma:g}_{mode}_input2.csv"
                h = np.genfromtxt(f_roll, delimiter=",", names=True, encoding="utf-8-sig")[::4]
                t = h["time_s"]
                ax_phi.plot(t, np.rad2deg(h["phi_rad"] - h["phi_rad"][0]), color=col_c, ls=ls, lw=lw, alpha=alpha)
                ax_beta.plot(t, np.rad2deg(h["beta_rad"]), color=col_c, ls=ls, lw=lw, alpha=alpha)
        t_ref = np.linspace(0, dur, 401)
        cmd = np.minimum(np.clip((t_ref - 1.0) / 0.5, 0, 1), np.clip((end - t_ref) / (end - hold), 0, 1))
        ax_phi.plot(t_ref, 5.0 * cmd, "k:", lw=1.15)
        b_lim = 0.99 if ma == 0.6 else (1.2 if ma == 12 else 1.5)
        ax_beta.axhline(b_lim, color=C_GRAY, ls="--", lw=0.9)
        ax_beta.axhline(-b_lim, color=C_GRAY, ls="--", lw=0.9)
        ax_phi.set_xlim(0, dur); ax_phi.set_ylim(-0.35, 5.6)
        ax_beta.set_xlim(0, dur); ax_beta.set_ylim(-b_lim * 1.25, b_lim * 1.25)
        ax_phi.set_title(f"({'efgh'[col]}) Ma {ma:g} 滚转角跟踪（{dur:g} s）", loc="left", pad=6)
        ax_beta.set_title(f"({'ijkl'[col]}) Ma {ma:g} 滚转侧滑响应（限值 ±{b_lim:g}°）", loc="left", pad=6)
        ax_beta.set_xlabel("时间 $t$ (s)")
        if col == 0:
            ax_phi.set_ylabel(r"滚转角 $\Delta\phi\ (^\circ)$")
            ax_beta.set_ylabel(r"侧滑角 $\beta\ (^\circ)$")

    handles_top = [
        Line2D([], [], color=C_BLUE, ls="-", lw=1.8, label=rf"$P_F^{{R*}}$ 原生 Fluent 重整定（{pf_ok[-1]}/5 通过）"),
        Line2D([], [], color=C_BLUE, ls="--", lw=1.2, label=r"$P_F^{R*}$ 代理预测基准"),
        Line2D([], [], color=C_RED, ls="-", lw=1.8, label=rf"$P_M^{{R*}}$ 原生 Fluent 重整定（{pm_ok[-1]}/5 通过）"),
        Line2D([], [], color=C_RED, ls=":", lw=1.3, label=r"$P_M^{R*}$ 代理预测基准"),
        Line2D([], [], color="black", ls=":", lw=1.2, label=r"滚转指令（$+5^\circ$）"),
    ]
    fig.legend(handles=handles_top, loc="upper center", bbox_to_anchor=(0.5, 0.946), ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle(f"阶段 II 6 组采用外形 60 例原生 Fluent 独立闭环回代综合验证（60/60 监控收敛，{pf_ok[-1] + pm_ok[-1]}/10 重整定通过）",
                 y=0.982, fontsize=12.4)
    return export_figure(fig, out_dir, "fig_ch3_11_morph_native_fluent_backsub", dpi)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT / "ch3_cn")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--only", nargs="*", default=None, help="仅重绘指定编号，如 3-01 3-08")
    args = parser.parse_args(argv)

    configure_thesis_cn_style()
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import DEFAULT_RESULTS, load_results as load_base
    from DOE_Calcu_process.run_ma37b_rt_morph_ch3_coopt import load_results as load_morph
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import load_meshes, fit_kinematic_mesh_model

    print("[Ch3 CN] Loading native data (read-only)...", flush=True)
    need_base = (not args.only) or any(k in args.only for k in ("3-02", "3-03", "3-04", "3-05"))
    need_morph = (not args.only) or any(k in args.only for k in ("3-06", "3-07", "3-08"))
    need_mesh = (not args.only) or any(k in args.only for k in ("3-01", "3-09", "3-10"))
    base_data = load_base(DEFAULT_RESULTS) if need_base else None
    morph_data = load_morph() if need_morph else None
    kin_model = None
    if need_mesh:
        params, meshes = load_meshes()
        kin_model = fit_kinematic_mesh_model(params, meshes)

    results = []
    for name, fn in [
        ("3-01", lambda: plot_fig_3_01(args.out_dir, kin_model, args.dpi)),
        ("3-02", lambda: plot_fig_3_02(args.out_dir, base_data, args.dpi)),
        ("3-03", lambda: plot_fig_3_03(args.out_dir, base_data, args.dpi)),
        ("3-04", lambda: plot_fig_3_04(args.out_dir, base_data, args.dpi)),
        ("3-05", lambda: plot_fig_3_05(args.out_dir, base_data, args.dpi)),
        ("3-06", lambda: plot_fig_3_06(args.out_dir, morph_data, args.dpi)),
        ("3-07", lambda: plot_fig_3_07(args.out_dir, morph_data, args.dpi)),
        ("3-08", lambda: plot_fig_3_08(args.out_dir, morph_data, args.dpi)),
        ("3-09", lambda: plot_fig_3_09(args.out_dir, kin_model, args.dpi)),
        ("3-10", lambda: plot_fig_3_10(args.out_dir, kin_model, args.dpi)),
        ("3-11", lambda: plot_fig_3_11(args.out_dir, args.dpi)),
    ]:
        if args.only and name not in args.only:
            continue
        info = fn()
        print(f"  [OK] Fig {name}: {info['stem']} (PNG {info['png_kb']} KB, PDF {info['pdf_kb']} KB)", flush=True)
        results.append(info)

    print(f"[Ch3 CN] Completed {len(results)} figures -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
