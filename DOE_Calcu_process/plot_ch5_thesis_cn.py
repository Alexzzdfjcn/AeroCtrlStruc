#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 章（MA37B_RT 气动伺服弹性与阵风载荷减缓协同设计 v2）统一中文大论文图只读绘制脚本。

从第 5 章 v2 已验收原生档案（`output/MA37B_RT_Ch5_ASE_v2/`，只读，不启动任何求解器）
及第 3/4 章冻结交接档案绘制全部 8 套统一中文大论文图（宋体 + Times New Roman +
外翼前缘后掠角 $\\Lambda_o$ 口径），同步导出 300 DPI PNG 与矢量 PDF。

命令行参数（无交互菜单）：
  --out-dir PATH   输出目录，默认 `.../大论文笔记本/章节内容/vx_assets/ch5_cn`
  --dpi INT        PNG 分辨率，默认 300
  --only CODE ...  可选，仅重绘指定图号（如 `5-01 5-05 5-08`）
  --v2-root PATH   可选，第 5 章 v2 只读数据根目录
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
from matplotlib.colors import ListedColormap, Normalize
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
from Nastran.ch4_config import BASE_KNEE_MSH, CH4_V2_HANDOFF_V3_JSON
from Nastran.ch4_plot_geometry import _outline_3d_polylines, _shaded_face_colors
from project_io.cbaero_fem_reader import read_native_msh

CH5_V2_ROOT = PROJECT / "output" / "MA37B_RT_Ch5_ASE_v2"
CH3_ADOPTED_JSON = PROJECT / "output" / "MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt" / "results_analysis" / "chapter3_rt_adopted_morph_strategies.json"
DEFAULT_CH5_OUT = DEFAULT_OUT_ROOT / "ch5_cn"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_ch5_v2_data(v2_root: Path = CH5_V2_ROOT) -> dict:
    """只读加载第 5 章 v2（D1–D6）全部已验收原生数据及跨章参照。"""
    ra = v2_root / "results_analysis"
    d4_ra = v2_root / "m4_morph_coopt" / "results_analysis"
    d5_ra = v2_root / "m5_native_backsub" / "results_analysis"
    d6_ra = v2_root / "m6_synthesis" / "results_analysis"
    pre_ra = v2_root / "m3_hardware_screening" / "stage_b_d302_precheck" / "results_analysis"
    return {
        "v2_root": v2_root,
        "d1_rfa_pk": _read_csv(ra / "D1_RFA_PK_validation.csv"),
        "d2_summary": _read_csv(ra / "D2_strategy_controller_summary.csv"),
        "d3_stage_a": _read_csv(ra / "StageA_twelve_hardware_ranking.csv"),
        "d3_stage_b": _read_csv(ra / "StageB_geometry_controller_summary.csv"),
        "d302_cmp": _read_json(pre_ra / "D302_comparison.json"),
        "d4_val": _read_json(d4_ra / "D4_surrogate_validation.json"),
        "d4_dom": _read_json(d4_ra / "D4_usable_domain_and_coopt.json"),
        "d4_blind_csv": _read_csv(d4_ra / "D4_blind_metric_errors.csv"),
        "d4_grid": np.load(d4_ra / "D4_domain_grid.npz", allow_pickle=True),
        "d5_plan": _read_json(d4_ra / "d5_backsub_plan.json"),
        "d5_piston": _read_json(d5_ra / "d5_piston_calibration.json"),
        "d5_native": _read_json(d5_ra / "eval_native_fluent.json"),
        "d5_surrogate": _read_json(d5_ra / "eval_surrogate_source.json"),
        "d6_matrix": _read_json(d6_ra / "D6_hardware_morph_2x4_matrix.json"),
        "d6_reconciled": _read_json(d6_ra / "D6_reconciled_final_schedule.json"),
        "d6_closure": _read_json(d6_ra / "D5_dual_source_closure.json"),
        "d6_time_histories": _read_json(d6_ra / "d6_final_time_histories.json") if (d6_ra / "d6_final_time_histories.json").is_file() else None,
        "ch3_adopted": _read_json(CH3_ADOPTED_JSON),
        "ch4_handoff": _read_json(CH4_V2_HANDOFF_V3_JSON),
    }


# =====================================================================
# 图 5-1：D1 非定常降阶/PK 精度验证与 D2 继承构型六类控制器谱系对比
# =====================================================================
def plot_fig_5_01(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})
    fig.suptitle("第 5 章 D1 非定常降阶闭环校验与 D2 继承构型六类控制架构对比", fontsize=12.6)

    # (a) D1 MS-RFA 终盲验 RMS 误差与 PK MAC
    rows = data["d1_rfa_pk"]
    ax = axes[0]
    labels_x, rms_pct, mac_vals = [], [], []
    for r in rows:
        sh = "M00" if "M00" in r["shape"] else ("PF" if "PF" in r["shape"] else "PM")
        labels_x.append(f"{sh}\n{float(r['mach']):g}")
        rms_pct.append(100.0 * float(r["final_blind_rms_max_relative"]))
        mac_vals.append(float(r["pk_mac_min"]))
    idx = np.arange(len(rows))
    ax.bar(idx, rms_pct, width=0.58, color=C_BLUE, alpha=0.88, label="终盲验 RMS 误差 (%)")
    ax.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="RMS 门限 (1.0%)")
    ax.set_ylabel("MS-RFA 终盲验最大 RMS 误差 (%)")
    ax.set_ylim(0, 1.48)
    ax.set_xticks(idx, labels_x, fontsize=7.2)
    ax.set_xlabel("构型 / 马赫数", fontsize=8.8)
    ax.set_title("(a) D1 15 工况 MS-RFA 盲验精度与 PK MAC", fontsize=10.0)
    ax.grid(axis="y", alpha=0.22)
    ax2 = ax.twinx()
    ax2.plot(idx, mac_vals, "o-", color=C_ORANGE, ms=4.5, lw=1.45, label="PK 最小 MAC")
    ax2.axhline(0.99, color=C_ORANGE, ls=":", lw=1.2, label="MAC 门限 (0.990)")
    ax2.set_ylabel("原生/解析 PK 最小 MAC", color=C_ORANGE)
    ax2.set_ylim(0.984, 1.0065)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.3, frameon=True, framealpha=0.94)

    # (b) D2 六类控制器三策略名义可行工况数
    ax = axes[1]
    ctrls = ["C1", "C2", "C3", "C4", "C4p", "C5a"]
    strats = [("M00", r"$M_{00}$", C_GRAY), ("P_F", r"$P_F^{S*}$", C_BLUE), ("P_M", r"$P_M^{S*}$", C_TEAL)]
    d2 = [r for r in data["d2_summary"]
          if r["thermal_profile"] == "T177_2024T3" and float(r["zeta_s"]) == 0.0 and r["command_shape"] == "pulse"]
    x = np.arange(len(ctrls))
    for k, (sk, slbl, col) in enumerate(strats):
        vals = [int(next(r for r in d2 if r["strategy"] == sk and r["controller"] == c)["feasible_mach_count"]) for c in ctrls]
        bars = ax.bar(x + (k - 1) * 0.26, vals, width=0.25, color=col, label=slbl)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.09, str(v), ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x, ctrls)
    ax.set_xlabel("控制架构谱系", fontsize=8.8)
    ax.set_ylabel("名义五马赫可行通过数（满 5）")
    ax.set_ylim(0, 5.8)
    ax.set_title(r"(b) D2 继承构型六类控制器可行覆盖（$\zeta_s=0$）", fontsize=10.0)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=False)

    # (c) D2 弹性频带开环回差峰值 L_peak,el
    ax = axes[2]
    for k, (sk, slbl, col) in enumerate(strats):
        vals = [float(next(r for r in d2 if r["strategy"] == sk and r["controller"] == c)["L_peak_el_dB"]) for c in ctrls]
        ax.plot(x, vals, marker=("o", "s", "^")[k], color=col, lw=1.6, ms=5.5, label=slbl)
    ax.axhline(-6.0, color=C_RED, ls="--", lw=1.2, label=r"弹性抑制门限 ($-6\ \mathrm{dB}$)")
    ax.set_xticks(x, ctrls)
    ax.set_xlabel("控制架构谱系", fontsize=8.8)
    ax.set_ylabel(r"五马赫最劣弹性回差峰值 $L_{\mathrm{peak,el}}$ (dB)")
    ax.set_title("(c) 控制架构对弹性模态溢出抑制作用", fontsize=10.0)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    return export_figure(fig, out_dir, "fig_ch5_01_d1_d2_mesh_rfa_inheritance", dpi)


# =====================================================================
# 图 5-2：D3 12 组对称硬件双阶段筛选演化与轻量/刚度权衡
# =====================================================================
def plot_fig_5_02(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), constrained_layout=True)
    fig.suptitle("第 5 章 D3 12 组镜像对称硬件双阶段筛选与重量—刚度权衡特征", fontsize=12.6)

    # (a) Stage A 12 候选：裸质量 vs 基频 f1（带防重叠引线标注）
    ax = axes[0]
    rows = data["d3_stage_a"]
    masses = np.array([float(r["bare_mass_kg"]) / 1000.0 for r in rows])
    f1s = np.array([float(r["f1_Hz"]) for r in rows])
    jsds = np.array([float(r["J_S_D"]) for r in rows])
    feas = np.array([int(r["nominal_feasible_count"]) for r in rows])
    sc = ax.scatter(masses, f1s, c=jsds, cmap="viridis_r", s=np.where(feas >= 4, 105, 65),
                    edgecolors="#1a222b", linewidths=0.9, zorder=4)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"Stage A 动态结构目标 $\bar{J}_S^D$", fontsize=9.0)
    # Explicit collision-free annotation targets in data coordinates (m_t, f1_Hz)
    label_pos = {
        "D3_08": (30.20, 10.16),
        "D3_09": (30.22, 9.64),
        "D3_01": (30.16, 10.42),
        "D3_02": (30.40, 10.62),
        "D3_03": (30.60, 10.14),
        "D3_04": (30.24, 10.55),
        "D3_07": (30.88, 10.30),
        "D3_05": (31.14, 10.50),
        "D3_06": (31.14, 10.71),
        "D3_10": (30.88, 9.02),
        "D3_12": (31.26, 9.22),
        "D3_11": (31.26, 8.82),
    }
    for r, m, f1, fe in zip(rows, masses, f1s, feas):
        cid = r["candidate_id"]
        tx, ty = label_pos.get(cid, (m + 0.08, f1 + 0.05))
        bold = cid in ("D3_02", "D3_08", "D3_12")
        ax.annotate(
            f"{cid} ({fe}/5)",
            xy=(m, f1), xytext=(tx, ty),
            fontsize=7.9 if bold else 7.1,
            fontweight="bold" if bold else "normal",
            color=C_RED if cid == "D3_02" else ("#1a222b" if bold else "#475569"),
            arrowprops=dict(arrowstyle="-", color=C_RED if cid == "D3_02" else "#94a3b8", lw=0.8, shrinkA=1, shrinkB=4),
            zorder=6,
        )
    ax.set_xlim(29.95, 31.82)
    ax.set_ylim(8.72, 10.86)
    ax.set_xlabel("对称裸结构质量 (t)")
    ax.set_ylabel(r"一阶弹性基频 $f_1$ (Hz)")
    ax.set_title("(a) Stage A 12 组硬件质量—基频分布（M00_ref_S，sub4）", fontsize=9.9)
    ax.grid(alpha=0.22)

    # (b) Stage B + D3_02 预检（sub7 双几何：D3_02 vs D3_08 vs D3_12）
    ax = axes[1]
    hw_order = ["D3_02", "D3_08", "D3_12"]
    hw_labels = [
        "D3_02\n" + r"(减重 $-1.10\ \mathrm{t}$" + "\n" + r"$x_w=7.54\ \mathrm{m}$)",
        "D3_08\n" + r"(极限 $-1.55\ \mathrm{t}$" + "\n" + r"$x_w=6.61\ \mathrm{m}$)",
        "D3_12\n" + r"(基准刚度" + "\n" + r"$x_w=8.46\ \mathrm{m}$)",
    ]
    m00_pass, pf_pass, pf_rob = [], [], []
    stageb_csv = data["d3_stage_b"]
    d302_eval = _read_json(data["v2_root"] / "m3_hardware_screening/stage_b_d302_precheck/results_analysis/eval.json")["rows"]
    for hw in hw_order:
        if hw == "D3_02":
            m00_pass.append(sum(bool(r["pass"]) for r in d302_eval if r["candidate_id"] == "D3_02" and r["shape"] == "M00_ref_S"
                                and r["controller"] == "C5a" and r["thermal_profile"] == "T177_2024T3" and r["zeta_s"] == 0 and r["command_shape"] == "pulse"))
            pf_pass.append(sum(bool(r["pass"]) for r in d302_eval if r["candidate_id"] == "D3_02" and r["shape"] == "PF_S_star"
                               and r["controller"] == "C5a" and r["thermal_profile"] == "T177_2024T3" and r["zeta_s"] == 0 and r["command_shape"] == "pulse"))
            pf_rob.append(sum(bool(r["pass"]) for r in d302_eval if r["candidate_id"] == "D3_02" and r["shape"] == "PF_S_star"
                              and r["controller"] == "C5a" and r["thermal_profile"] == "r_E_robustness" and r["zeta_s"] == 0 and r["command_shape"] == "pulse"))
        else:
            def _pick(geom, prof):
                rec = next(r for r in stageb_csv if r["candidate_id"] == hw and r["shape"] == geom
                           and r["controller"] == "C5a" and r["thermal_profile"] == prof
                           and float(r["zeta_s"]) == 0.0 and r["command_shape"] == "pulse")
                return int(rec["feasible_mach_count"])
            m00_pass.append(_pick("M00_ref_S", "T177_2024T3"))
            pf_pass.append(_pick("PF_S_star", "T177_2024T3"))
            pf_rob.append(_pick("PF_S_star", "r_E_robustness"))
    x = np.arange(3)
    b1 = ax.bar(x - 0.25, m00_pass, width=0.24, color=C_GRAY, label=r"$M_{00}$ 名义")
    b2 = ax.bar(x, pf_pass, width=0.24, color=C_BLUE, label=r"$P_F^{S*}$ 名义")
    b3 = ax.bar(x + 0.25, pf_rob, width=0.24, color=C_ORANGE, label=r"$P_F^{S*}$ 极端热 $r_E=0.50$")
    for bars in (b1, b2, b3):
        for b in bars:
            v = int(b.get_height())
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v}/5", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x, hw_labels, fontsize=8.5)
    ax.set_ylim(0, 6.0)
    ax.set_ylabel("C5a 精网格 sub7 五马赫通过数")
    ax.set_title("(b) Stage B 双几何精核对照：确定 D3_02 为减重主线、D3_12 为重型对照", fontsize=9.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncol=3, fontsize=7.9, frameon=False)
    return export_figure(fig, out_dir, "fig_ch5_02_d3_hardware_screening_evolution", dpi)


# =====================================================================
# 图 5-3：D4 30 构型三维动态可用变构域、体积分数与 4 构型双盲验证精度
# =====================================================================
def plot_fig_5_03(out_dir: Path, data: dict, dpi: int) -> dict:
    # Explicit add_axes layout avoids matplotlib 3D + constrained_layout collapse warning and Z-label clipping
    fig = plt.figure(figsize=(16.2, 5.4), facecolor="white")
    fig.suptitle("第 5 章 D4 减重硬件 D3_02 三维动态可用变构域重构与独立双盲代理验证", fontsize=12.6, y=0.97)

    # (a) 三维凸包内 C5a 全五马赫共同可行域投影（统一 Λ_o 角度坐标）
    ax = fig.add_axes((0.035, 0.12, 0.31, 0.74), projection="3d")
    grid = data["d4_grid"]
    xm = grid["x_m"]
    metrics = grid["metrics"]  # (N, 60, 13), index 12 is margin_min_p1
    profiles = grid["profiles"]
    c5a_idx = [i for i, p in enumerate(profiles) if p[1] == "C5a" and p[2] == "T177_2024T3" and float(p[3]) == 0.0]
    min_m = metrics[:, c5a_idx, 12]
    all5 = np.all(np.isfinite(min_m) & (min_m >= 0.0), axis=1)
    n_pass = np.sum(np.isfinite(min_m) & (min_m >= 0.0), axis=1)
    lam_all = np.array([hl_mm_to_sweep_deg(h) for h in xm[:, 2]])
    sub4 = np.where((n_pass == 4) & (~all5))[0][::12]
    sub5 = np.where(all5)[0][::2]
    ax.scatter(xm[sub4, 0], xm[sub4, 1], lam_all[sub4], s=4, c="#cbd5e1", alpha=0.26, depthshade=False, label="4/5 工况可行区")
    ax.scatter(xm[sub5, 0], xm[sub5, 1], lam_all[sub5], s=11, c=C_TEAL, alpha=0.58, depthshade=False, label="全 5 马赫可行域")
    cands = data["d5_plan"]["candidates"]
    pf = next(c for c in cands if c["id"] == "PF_D_star")
    bnd = next(c for c in cands if c["id"] == "BND_01")
    pms = [c for c in cands if c["id"].startswith("PM_D_star_Ma")]
    ax.scatter([c["x_m"][0] for c in pms], [c["x_m"][1] for c in pms], [hl_mm_to_sweep_deg(c["x_m"][2]) for c in pms],
               s=55, c=C_ORANGE, marker="D", edgecolors="black", linewidths=0.7, depthshade=False, zorder=9, label=r"$P_M^{D*}$ 逐马赫点")
    ax.scatter([bnd["x_m"][0]], [bnd["x_m"][1]], [hl_mm_to_sweep_deg(bnd["x_m"][2])],
               s=76, c=C_PURPLE, marker="^", edgecolors="black", linewidths=0.7, depthshade=False, zorder=10, label="BND_01 边界点")
    ax.scatter([pf["x_m"][0]], [pf["x_m"][1]], [hl_mm_to_sweep_deg(pf["x_m"][2])],
               s=155, c=C_RED, marker="*", edgecolors="black", linewidths=0.85, depthshade=False, zorder=12, label=r"$P_F^{D*}$（兼 Ma12 定型）")
    ax.set_xlabel(r"$\Gamma_o\ (^\circ)$", fontsize=8.6, labelpad=4)
    ax.set_ylabel(r"$\theta_{\mathrm{tw}}\ (^\circ)$", fontsize=8.6, labelpad=4)
    ax.set_zlabel(r"$\Lambda_o\ (^\circ)$", fontsize=8.6, labelpad=4)
    ax.zaxis.set_rotate_label(False)
    ax.view_init(elev=22, azim=-126)
    ax.tick_params(labelsize=7.5, pad=1.5)
    ax.set_title("(a) C5a 凸包内三维动态可用域与采用点", fontsize=9.9, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)

    # (b) 各马赫可用域体积分数对比（C1 vs C3 vs C5a 名义 & C5a 极端热）
    ax = fig.add_axes((0.405, 0.14, 0.255, 0.72))
    doms = data["d4_dom"]["domains"]
    def _dom(ctrl, prof):
        return next(d for d in doms if d["controller"] == ctrl and d["thermal_profile"] == prof and float(d["zeta_s"]) == 0.0)
    x = np.arange(5)
    for key, lbl, col, ls, mk in (
        (("C1", "T177_2024T3"), "C1 刚性参照", C_GRAY, "--", "s"),
        (("C3", "T177_2024T3"), "C3 裸弹性无滤波", C_RED, ":", "x"),
        (("C5a", "T177_2024T3"), "C5a 定向滤波（名义）", C_BLUE, "-", "o"),
        (("C5a", "r_E_robustness"), r"C5a 极端热 $r_E=0.50$", C_ORANGE, "-.", "^"),
    ):
        d = _dom(*key)
        vals = [100.0 * v for v in d["per_mach_fraction"]]
        ax.plot(x, vals, color=col, ls=ls, marker=mk, lw=1.7, ms=5.5,
                label=f"{lbl}（全5={100*d['all_five_mach_fraction']:.2f}%）")
    ax.set_xticks(x, MACH_LABELS)
    ax.set_xlabel("代表马赫数", fontsize=8.8)
    ax.set_ylabel("凸包内可用变构域体积分数 (%)")
    ax.set_ylim(-5, 118)
    ax.set_title("(b) 控制器对各马赫可用变构域的恢复作用", fontsize=9.9)
    ax.grid(alpha=0.22)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.04), fontsize=7.3, frameon=True, framealpha=0.94)

    # (c) 独立双盲验证散点（4 盲测构型中凸包内 EVALUATED 有效点，30 组三主目标）
    ax = fig.add_axes((0.725, 0.14, 0.250, 0.72))
    blind = [r for r in data["d4_blind_csv"]
             if r["status"] == "EVALUATED" and r["controller"] == "C5a"
             and r["thermal_profile"] == "T177_2024T3" and float(r["zeta_s"]) == 0.0]
    mdefs = [("K_A_mach", r"$K_A$", C_BLUE, "o"), ("J_C", r"$J_C$", C_TEAL, "s"), ("J_S_D", r"$J_S^D$", C_ORANGE, "^")]
    z_max = 2.0
    for mk, mlbl, col, shp in mdefs:
        sub = [r for r in blind if r["metric"] == mk]
        act = np.array([float(r["actual"]) for r in sub])
        prd = np.array([float(r["predicted"]) for r in sub])
        mu, sd = float(np.mean(act)), max(float(np.std(act)), 1e-9)
        za, zp = (act - mu) / sd, (prd - mu) / sd
        z_max = max(z_max, float(np.max(np.abs(np.concatenate([za, zp])))))
        ss_tot = float(np.sum((act - mu) ** 2))
        r2 = 1.0 - float(np.sum((act - prd) ** 2)) / ss_tot if ss_tot > 1e-18 else 1.0
        med_rel = 100.0 * float(np.median(np.abs(prd - act) / np.maximum(np.abs(act), 1e-12)))
        ax.scatter(za, zp, s=54, color=col, marker=shp, alpha=0.88,
                   edgecolors="white", linewidths=0.6,
                   label=rf"{mlbl}（$R^2={r2:.3f}$, 中位误差 {med_rel:.1f}%）")
    lim = min(3.2, z_max + 0.35)
    ax.plot([-lim, lim], [-lim, lim], "--", color="#334155", lw=1.1, label="理想 1:1 吻合线")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("原生实测值（标准化 z-score）", fontsize=8.8)
    ax.set_ylabel("RBF 代理双盲预测值（标准化 z-score）")
    ax.set_title("(c) 独立双盲三主目标预测精度（C5a）", fontsize=9.9)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.94)
    return export_figure(fig, out_dir, "fig_ch5_03_d4_usable_domain_and_blind", dpi, tight=False)


# =====================================================================
# 图 5-4：D5 60 例原生 Fluent + sub7 双源闭合误差分解与边界/活塞标定核验
# =====================================================================
def plot_fig_5_04(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), constrained_layout=True)
    fig.set_constrained_layout_pads(h_pad=0.14, hspace=0.12)
    fig.suptitle("第 5 章 D5 60 例原生 Fluent 与 sub7 精网格双源闭合误差分解及高马赫标定", fontsize=12.6)

    cl_rows = data["d6_closure"]["rows"]
    panels = [
        (axes[0, 0], "K_A_mach", r"气动效率闭合差 $\Delta K_A$", "(a) 气动效率 $K_A$ 双源误差分解（中位总相对误差 0.42%）", (-0.006, 0.0122)),
        (axes[0, 1], "J_C", r"控制代价闭合差 $\Delta J_C$", "(b) 控制代价 $J_C$ 双源误差分解（中位总相对误差 0.75%）", None),
        (axes[1, 0], "J_S_D", r"动态结构闭合差 $\Delta J_S^D$", "(c) 动态结构指标 $J_S^D$ 双源误差分解（中位总相对误差 4.29%）", None),
    ]
    for ax, mname, ylabel, title, ylim in panels:
        grp = [r for r in cl_rows if r["metric"] == mname and not r["same_source_boundary"]]
        xx = np.arange(len(grp))
        d_mesh = [float(r["mesh_and_interpolation_delta"]) for r in grp]
        d_nat = [float(r["native_source_delta"]) for r in grp]
        ax.bar(xx - 0.19, d_mesh, width=0.36, color=C_BLUE, label="网格细化与代理插值差（D5 同源 - D4 预测）")
        ax.bar(xx + 0.19, d_nat, width=0.36, color=C_ORANGE, label="原生气动闭合差（D5 原生 Fluent - D5 同源）")
        ax.axhline(0, color="#475569", lw=0.8)
        xlbls = [f"{'PF' if r['shape']=='PF_D_star' else 'PM'}\nMa{float(r['mach']):g}" for r in grp]
        ax.set_xticks(xx, xlbls, fontsize=8.0)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.8)
        ax.grid(axis="y", alpha=0.22)
    axes[0, 0].legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94)

    # (d) 高马赫外形专属活塞标定 + BND_01 边界裕度标注
    ax = axes[1, 1]
    pist = data["d5_piston"]["cases"]
    plbls = [f"$P_F^{{D*}}$\nMa {float(c['mach']):g}" if c["shape"] == "PF_D_star" else f"$P_M^{{D*}}$\nMa {float(c['mach']):g}" for c in pist]
    xx = np.arange(len(pist))
    kw = [float(c["k_wing"]) for c in pist]
    kv = [float(c["k_vtail"]) for c in pist]
    b1 = ax.bar(xx - 0.18, kw, width=0.34, color=C_NAVY, label=r"机翼区标定系数 $k_{\mathrm{wing}}$")
    b2 = ax.bar(xx + 0.18, kv, width=0.34, color=C_TEAL, label=r"V 尾区标定系数 $k_{\mathrm{vtail}}$（背风遮蔽）")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
    bnd = data["d6_closure"]["boundary"][0]
    ax.text(
        0.98, 0.94,
        f"凸包边界验证点 BND_01 (Ma {bnd['critical_mach']:g})\n"
        f"D4 预测最小裕度: {bnd['D4_margin']:+.5f}\n"
        f"D5 sub7 实测裕度: {bnd['D5_margin']:+.5f}（通过）",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor=C_PURPLE, lw=1.0),
    )
    ax.set_xticks(xx, plbls)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("原生 Fluent 分区域活塞标定系数")
    ax.set_title("(d) 高马赫外形专属活塞标定与凸包边界 BND_01 核验", fontsize=9.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.8, frameon=False)
    return export_figure(fig, out_dir, "fig_ch5_04_d5_dual_source_closure_and_bnd", dpi)


# =====================================================================
# 图 5-5：D6 双硬件四策略 2×4 全原生对照 + D3_02 原生校核 5/5 定型方案
# =====================================================================
def plot_fig_5_05(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 5.1), constrained_layout=True)
    fig.suptitle("第 5 章 D6 双硬件四策略原生闭环对照与减重硬件 D3_02 5/5 原生校核定型收益", fontsize=12.4)

    rows = data["d6_matrix"]["rows"]
    rec = data["d6_reconciled"]
    x_labels = [r"$M_{00}$", r"$P_F^{S*}$", r"$P_F^{D*}$", r"$P_M^{D*}$" + "\n(直推)", r"$P_M^{D*,\mathrm{cal}}$" + "\n(校核5/5)"]
    strats = ["M00", "PF_S_star", "PF_D_star", "PM_D_star"]

    def _vals(hw, key):
        arr = [next(r for r in rows if r["candidate_id"] == hw and r["strategy"] == s)[key] for s in strats]
        arr.append(rec[key] if hw == "D3_02" else np.nan)
        return arr

    specs = [
        (axes[0], "K_A_mach", r"五马赫气动效率 $\bar{K}_A$（越大越优）", (1.075, 1.124), "{:.3f}"),
        (axes[1], "J_C", r"五马赫控制代价 $\bar{J}_C$（越小越优）", (0.255, 0.332), "{:.3f}"),
        (axes[2], "J_S_D", r"五马赫动态结构指标 $\bar{J}_S^D$（越小越优）", (1.8, 4.25), "{:.2f}"),
    ]
    x = np.arange(5)
    for ax, key, ylabel, ylim, fmt in specs:
        v02 = _vals("D3_02", key)
        v12 = _vals("D3_12", key)
        b1 = ax.bar(x[:4] - 0.19, v02[:4], width=0.33, color=C_BLUE, label="D3_02 减重 (-1103 kg)")
        b2 = ax.bar(x[:4] + 0.19, v12[:4], width=0.33, color=C_ORANGE, label="D3_12 重型对照 (-22 kg)")
        b3 = ax.bar([x[4]], [v02[4]], width=0.40, color=C_RED, edgecolor="#1a222b", lw=0.9, label="D3_02 原生校核 5/5 定型")
        dy = 0.015 * (ylim[1] - ylim[0])
        for b, v in list(zip(b1, v02[:4])) + list(zip(b2, v12[:4])) + [(b3[0], v02[4])]:
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + dy, fmt.format(v),
                        ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x, x_labels, fontsize=7.9)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_title("(a) 气动主目标对比", fontsize=9.8)
    axes[1].set_title("(b) 闭环控制代价对比", fontsize=9.8)
    axes[2].set_title("(c) 气动伺服弹性动态结构目标对比", fontsize=9.8)
    axes[0].legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94)

    # (d) 名义 & 极端热 r_E=0.50 五马赫通过数
    ax = axes[3]
    nom02 = _vals("D3_02", "nominal_feasible_count")
    rob02 = _vals("D3_02", "robustness_feasible_count")
    nom12 = _vals("D3_12", "nominal_feasible_count")
    ax.bar(x[:4] - 0.25, nom02[:4], width=0.23, color=C_BLUE, label="D3_02 名义")
    ax.bar(x[:4], rob02[:4], width=0.23, color=C_TEAL, label="D3_02 极端热")
    ax.bar(x[:4] + 0.25, nom12[:4], width=0.23, color=C_ORANGE, label="D3_12 名义/极端热")
    ax.bar([x[4] - 0.13], [nom02[4]], width=0.24, color=C_RED, edgecolor="#1a222b", lw=0.8, label="D3_02 定型名义")
    ax.bar([x[4] + 0.13], [rob02[4]], width=0.24, color="#991b1b", edgecolor="#1a222b", lw=0.8, label="D3_02 定型极端热")
    ax.axhline(5.0, color="#15803d", ls="--", lw=1.1)
    ax.text(x[4], 5.15, "5/5 双全过", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_RED)
    ax.set_xticks(x, x_labels, fontsize=7.9)
    ax.set_ylim(0, 7.15)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("五马赫硬门禁通过数（满 5）")
    ax.set_title(r"(d) 名义与极端热 $r_E=0.50$ 全包线可行覆盖", fontsize=9.8)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncol=2, fontsize=6.7, frameon=True, framealpha=0.94)
    return export_figure(fig, out_dir, "fig_ch5_05_d6_hardware_morph_2x4_reconciled", dpi)


# =====================================================================
# 图 5-6：跨章变构律迁移（统一 Λ_o 角度）与逐马赫气动/动态结构/GLA 收益
# =====================================================================
def plot_fig_5_06(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.6), constrained_layout=True)
    fig.set_constrained_layout_pads(h_pad=0.14, hspace=0.12)
    fig.suptitle(r"第 5 章跨章变构律迁移（$\Gamma_o,\ \theta_{\mathrm{tw}},\ \Lambda_o$）与逐马赫气动及阵风减载效益", fontsize=12.6)

    c3_pm = data["ch3_adopted"]["strategies"]["P_M_R_star_knee"]["per_mach"]
    c4_pm = data["ch4_handoff"]["strategies"]["P_M_S_star_knee"]["per_mach"]
    cand_map = {c["id"]: c["x_m"] for c in data["d5_plan"]["candidates"]}
    c5_shapes = [item["adopted_shape"] for item in data["d6_reconciled"]["per_mach"]]
    c5_xm = [cand_map[s] for s in c5_shapes]

    x = np.arange(5)
    # (a) 外翼前缘后掠角 Λ_o 跨章迁移
    ax = axes[0, 0]
    lam3 = [hl_mm_to_sweep_deg(r["x_m"]["m_wing_HL"]) for r in c3_pm]
    lam4 = [hl_mm_to_sweep_deg(r["x_m"]["m_wing_HL"]) for r in c4_pm]
    lam5 = [hl_mm_to_sweep_deg(v[2]) for v in c5_xm]
    ax.plot(x, lam3, "s--", color=C_GRAY, lw=1.5, ms=5.5, label=r"第 3 章刚性 $P_M^{R*}$")
    ax.plot(x, lam4, "^-.", color=C_BLUE, lw=1.6, ms=6.0, label=r"第 4 章静弹 $P_M^{S*}$")
    ax.plot(x, lam5, "o-", color=C_RED, lw=2.0, ms=6.5, label=r"第 5 章 ASE 定型 $P_M^{D*,\mathrm{cal}}$")
    ax.axhline(SWEEP0_DEG, color="#64748b", ls=":", lw=1.0, label=rf"基准 $\Lambda_{{o,0}}={SWEEP0_DEG:.2f}^\circ$")
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel(r"外翼前缘后掠角 $\Lambda_o\ (^\circ)$")
    ax.set_title("(a) 跨章外翼前缘后掠角调度迁移", fontsize=9.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)

    # (b) 外翼上反角 Γ_o 与翼尖扭转角 θ_tw 调度
    ax = axes[0, 1]
    sf3 = [r["x_m"]["m_wing_SF_deg"] for r in c3_pm]
    sf4 = [r["x_m"]["m_wing_SF_deg"] for r in c4_pm]
    sf5 = [v[0] for v in c5_xm]
    tw5 = [v[1] for v in c5_xm]
    ax.plot(x, sf3, "s--", color=C_GRAY, lw=1.4, ms=5.0, label=r"第 3 章 $\Gamma_o$ ($P_M^{R*}$)")
    ax.plot(x, sf4, "^-.", color=C_BLUE, lw=1.5, ms=5.5, label=r"第 4 章 $\Gamma_o$ ($P_M^{S*}$)")
    ax.plot(x, sf5, "o-", color=C_RED, lw=2.0, ms=6.5, label=r"第 5 章 $\Gamma_o$ ($P_M^{D*,\mathrm{cal}}$)")
    ax.plot(x, tw5, "D:", color=C_TEAL, lw=1.7, ms=5.5, label=r"第 5 章翼尖扭转 $\theta_{\mathrm{tw}}$")
    ax.axhline(0, color="#64748b", ls=":", lw=0.9)
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel(r"外翼上反角 $\Gamma_o$ / 扭转角 $\theta_{\mathrm{tw}}\ (^\circ)$")
    ax.set_title("(b) 跨章上反角与第 5 章翼尖扭转协同律", fontsize=9.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # (c) 逐马赫动态结构指标 J_S^D 降载曲线
    ax = axes[1, 0]
    mrows = data["d6_matrix"]["rows"]
    def _pm_arr(hw, strat, key):
        row = next(r for r in mrows if r["candidate_id"] == hw and r["strategy"] == strat)
        return [float(p[key]) for p in row["per_mach"]]
    ax.plot(x, _pm_arr("D3_02", "M00", "J_S_D"), "s--", color=C_GRAY, lw=1.5, label=r"D3_02 $M_{00}$")
    ax.plot(x, _pm_arr("D3_02", "PF_S_star", "J_S_D"), "^-.", color=C_PURPLE, lw=1.5, label=r"D3_02 $P_F^{S*}$")
    ax.plot(x, _pm_arr("D3_02", "PF_D_star", "J_S_D"), "v-", color=C_BLUE, lw=1.7, label=r"D3_02 $P_F^{D*}$")
    ax.plot(x, [float(p["J_S_D"]) for p in data["d6_reconciled"]["per_mach"]], "o-", color=C_RED, lw=2.1, ms=6.5,
            label=r"D3_02 $P_M^{D*,\mathrm{cal}}$（定型 5/5）")
    ax.plot(x, _pm_arr("D3_12", "PF_D_star", "J_S_D"), "D--", color=C_ORANGE, lw=1.7, label=r"D3_12 $P_F^{D*}$（重型 5/5）")
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel(r"逐马赫动态结构指标 $J_S^D$（越小越优）")
    ax.set_title("(c) 逐马赫动态结构降载效益对比", fontsize=9.8)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    # (d) 逐马赫气动效率 K_A 与闭环阵风载荷减缓 GLA%
    ax = axes[1, 1]
    ka_m00 = _pm_arr("D3_02", "M00", "K_A_mach")
    ka_cal = [float(p["K_A_mach"]) for p in data["d6_reconciled"]["per_mach"]]
    gla_cal = [float(p["GLA_percent"]) for p in data["d6_reconciled"]["per_mach"]]
    gla_12 = _pm_arr("D3_12", "PF_D_star", "GLA_percent")
    ax.bar(x - 0.17, gla_cal, width=0.33, color=C_TEAL, alpha=0.85, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ GLA (%)")
    ax.bar(x + 0.17, gla_12, width=0.33, color=C_ORANGE, alpha=0.82, label=r"D3_12 $P_F^{D*}$ GLA (%)")
    ax.axhline(0, color="#475569", lw=0.8)
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel("闭环阵风载荷减缓率 GLA (%)")
    ax.set_ylim(-3.8, 15.2)
    ax2 = ax.twinx()
    ax2.plot(x, ka_m00, "s--", color=C_GRAY, lw=1.4, label=r"D3_02 $M_{00}$ $K_A$")
    ax2.plot(x, ka_cal, "o-", color=C_RED, lw=1.9, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ $K_A$")
    ax2.set_ylabel(r"逐马赫气动效率 $K_A$", color=C_RED)
    ax2.tick_params(axis="y", colors=C_RED)
    ax2.set_ylim(1.035, 1.185)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, fontsize=7.2, frameon=True, framealpha=0.94)
    ax.set_title("(d) 逐马赫气动效率 $K_A$ 与阵风载荷减缓率 GLA%", fontsize=9.8)
    ax.grid(axis="y", alpha=0.22)
    return export_figure(fig, out_dir, "fig_ch5_06_d6_mach_morph_schedule_gust", dpi)


# =====================================================================
# 图 5-7：D5 原生 20 工况五类控制架构通过矩阵与定型方案全裕度护栏
# =====================================================================
def plot_fig_5_07(out_dir: Path, data: dict, dpi: int) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.32, 1.02, 1.02]})
    fig.set_constrained_layout_pads(w_pad=0.14, wspace=0.10)
    fig.suptitle("第 5 章 D5 原生 20 工况五类控制器架构通过矩阵与定型方案闭环裕度", fontsize=12.4)

    nat = data["d5_native"]["rows"]
    ctrls = ["C1", "C3", "C4", "C4p", "C5a"]
    nom_c5a = [r for r in nat if r["controller"] == "C5a" and r["thermal_profile"] == "T177_2024T3"
               and float(r["zeta_s"]) == 0.0 and r["command_shape"] == "pulse"]
    ordered = sorted(nom_c5a, key=lambda r: (0 if r["candidate_id"] == "D3_02" else 1,
                                             0 if r["shape"] == "PF_D_star" else 1, float(r["mach"])))
    mat = np.zeros((len(ordered), len(ctrls)), dtype=int)
    ylabels = []
    for i, base_r in enumerate(ordered):
        tag = "PF*" if base_r["shape"] == "PF_D_star" else "PM*"
        ylabels.append(f"{base_r['candidate_id']} {tag} Ma {float(base_r['mach']):g}")
        for j, c in enumerate(ctrls):
            row = next(r for r in nat if r["case_id"] == base_r["case_id"] and float(r["mach"]) == float(base_r["mach"])
                       and r["controller"] == c and r["thermal_profile"] == "T177_2024T3"
                       and float(r["zeta_s"]) == 0.0 and r["command_shape"] == "pulse")
            mat[i, j] = 1 if row["pass"] else 0

    ax = axes[0]
    cmap = ListedColormap(["#fecaca", "#86efac"])
    ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "过" if mat[i, j] else "×", ha="center", va="center",
                    fontsize=7.6, color="#14532d" if mat[i, j] else "#991b1b", fontweight="bold")
    totals = mat.sum(axis=0)
    ax.set_xticks(np.arange(len(ctrls)), [f"{c}\n({t}/20)" for c, t in zip(ctrls, totals)], fontsize=8.4)
    ax.set_yticks(np.arange(len(ylabels)), ylabels, fontsize=7.4)
    ax.axhline(9.5, color="#1e293b", lw=1.4)
    ax.set_title(r"(a) 原生 20 工况 × 5 控制器通过矩阵（名义 $\zeta_s=0$）", fontsize=9.6)

    # (b) 两套 5/5 定型方案三回路稳定裕度
    ax = axes[1]
    x = np.arange(5)
    rec_pm = data["d6_reconciled"]["per_mach"]
    gm_02 = [float(p["gm_min_dB"]) for p in rec_pm]
    pm_02 = [float(p["pm_min_deg"]) for p in rec_pm]
    d12_pf = sorted([r for r in nom_c5a if r["candidate_id"] == "D3_12" and r["shape"] == "PF_D_star"],
                    key=lambda r: float(r["mach"]))
    gm_12 = [float(r["gm_min_dB"]) for r in d12_pf]
    pm_12 = [float(r["pm_min_deg"]) for r in d12_pf]
    ax.plot(x, gm_02, "o-", color=C_RED, lw=1.9, ms=6.0, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ GM")
    ax.plot(x, gm_12, "s--", color=C_ORANGE, lw=1.6, ms=5.5, label=r"D3_12 $P_F^{D*}$ GM")
    ax.axhline(6.0, color=C_RED, ls=":", lw=1.1, label="GM 门限 (6 dB)")
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel("三回路最小增益裕度 GM (dB)")
    ax.set_ylim(4.5, 14.2)
    ax2 = ax.twinx()
    ax2.plot(x, pm_02, "^-", color=C_BLUE, lw=1.7, ms=5.5, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ PM")
    ax2.plot(x, pm_12, "v--", color=C_TEAL, lw=1.5, ms=5.0, label=r"D3_12 $P_F^{D*}$ PM")
    ax2.axhline(45.0, color=C_BLUE, ls=":", lw=1.1, label=r"PM 门限 ($45^\circ$)")
    ax2.set_ylabel(r"三回路最小相位裕度 PM ($^\circ$)", color=C_BLUE)
    ax2.set_ylim(42.0, 68.0)
    ax2.tick_params(axis="y", colors=C_BLUE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)
    ax.set_title("(b) 两套 5/5 定型方案三回路稳定裕度", fontsize=9.6)
    ax.grid(alpha=0.22)

    # (c) 弹性回差峰值 L_peak,el（名义 vs 极端热 r_E=0.50）
    ax = axes[2]
    lpk_02_nom = [float(p["L_peak_el_dB"]) for p in rec_pm]
    lpk_12_nom = [float(r["L_peak_el_dB"]) for r in d12_pf]
    lpk_02_rob = []
    for p in rec_pm:
        rr = next(r for r in nat if r["candidate_id"] == "D3_02" and r["shape"] == p["adopted_shape"]
                  and float(r["mach"]) == float(p["mach"]) and r["controller"] == "C5a"
                  and r["thermal_profile"] == "r_E_robustness" and float(r["zeta_s"]) == 0.0 and r["command_shape"] == "pulse")
        lpk_02_rob.append(float(rr["L_peak_el_dB"]))
    ax.plot(x, lpk_02_nom, "o-", color=C_RED, lw=1.9, ms=6.0, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ 名义")
    ax.plot(x, lpk_02_rob, "^--", color=C_PURPLE, lw=1.6, ms=5.5, label=r"D3_02 $P_M^{D*,\mathrm{cal}}$ 极端热 $r_E=0.50$")
    ax.plot(x, lpk_12_nom, "s-.", color=C_ORANGE, lw=1.6, ms=5.5, label=r"D3_12 $P_F^{D*}$ 名义")
    ax.axhline(-6.0, color=C_RED, ls="--", lw=1.2, label=r"弹性回差门限 ($-6\ \mathrm{dB}$)")
    ax.set_xticks(x, MACH_LABELS)
    ax.set_ylabel(r"弹性频带回差峰值 $L_{\mathrm{peak,el}}$ (dB)")
    ax.set_ylim(-18.5, -4.2)
    ax.set_title(r"(c) 定型方案名义与极端热 $r_E=0.50$ 弹性抑峰", fontsize=9.6)
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)
    return export_figure(fig, out_dir, "fig_ch5_07_d6_controller_spectrum_thermal", dpi)


# =====================================================================
# 图 5-8：第 5 章 D5 最终 6 组连续变构外形原生三维几何画廊（1:1 正交投影）
# =====================================================================
def plot_fig_5_08(out_dir: Path, data: dict, dpi: int) -> dict:
    base_mesh = read_native_msh(BASE_KNEE_MSH)
    base_xyz = np.asarray(base_mesh.xyz, dtype=float)
    conn = base_mesh.connectivity
    reg = base_mesh.region_ids
    struct_root = data["v2_root"] / "m5_native_backsub" / "sculptor_struct"
    cand_map = {c["id"]: c["x_m"] for c in data["d5_plan"]["candidates"]}
    rec_by_mach = {float(p["mach"]): p for p in data["d6_reconciled"]["per_mach"]}
    bnd_info = data["d6_closure"]["boundary"][0]

    panel_specs = [
        ("PF_D_star", r"(a) 固定最优 $P_F^{D*}$（兼 D3_02 Ma 12 定型）",
         rf"Ma 12: $K_A={rec_by_mach[12.0]['K_A_mach']:.4f},\ J_S^D={rec_by_mach[12.0]['J_S_D']:.2f},\ \mathrm{{GLA}}={rec_by_mach[12.0]['GLA_percent']:.1f}\%$"),
        ("PM_D_star_Ma0p6", r"(b) 定型变构 $P_M^{D*,\mathrm{cal}}$ — Ma 0.6",
         rf"$K_A={rec_by_mach[0.6]['K_A_mach']:.4f},\ J_S^D={rec_by_mach[0.6]['J_S_D']:.2f},\ \mathrm{{GLA}}={rec_by_mach[0.6]['GLA_percent']:.1f}\%$"),
        ("PM_D_star_Ma1p4", r"(c) 定型变构 $P_M^{D*,\mathrm{cal}}$ — Ma 1.4",
         rf"$K_A={rec_by_mach[1.4]['K_A_mach']:.4f},\ J_S^D={rec_by_mach[1.4]['J_S_D']:.2f},\ \mathrm{{GLA}}={rec_by_mach[1.4]['GLA_percent']:.1f}\%$"),
        ("PM_D_star_Ma4p0", r"(d) 定型变构 $P_M^{D*,\mathrm{cal}}$ — Ma 4.0",
         rf"$K_A={rec_by_mach[4.0]['K_A_mach']:.4f},\ J_S^D={rec_by_mach[4.0]['J_S_D']:.2f},\ \mathrm{{GLA}}={rec_by_mach[4.0]['GLA_percent']:.1f}\%$"),
        ("PM_D_star_Ma8p0", r"(e) 定型变构 $P_M^{D*,\mathrm{cal}}$ — Ma 8.0",
         rf"$K_A={rec_by_mach[8.0]['K_A_mach']:.4f},\ J_S^D={rec_by_mach[8.0]['J_S_D']:.2f},\ \mathrm{{GLA}}={rec_by_mach[8.0]['GLA_percent']:.1f}\%$"),
        ("BND_01", "(f) 凸包边界验证点 BND_01 — Ma 4.0",
         rf"预测裕度 $+{bnd_info['D4_margin']:.4f}\ \rightarrow$ 实测 $+{bnd_info['D5_margin']:.4f}$ (通过)"),
    ]

    meshes = {}
    for shape, _, _ in panel_specs:
        m = read_native_msh(struct_root / shape / f"{shape}.msh")
        xyz = np.asarray(m.xyz, dtype=float)
        norms_mm = 1000.0 * np.linalg.norm(xyz - base_xyz, axis=1)
        meshes[shape] = {"xyz": xyz, "norms_mm": norms_mm}

    all_pts = np.vstack([base_xyz, *[v["xyz"] for v in meshes.values()]])
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    span = upper - lower

    elev, azim = 28.0, -132.0
    base_polylines = _outline_3d_polylines(base_xyz, conn, reg, (6, 7, 10, 11), elev, azim)
    vmax = max(2500.0, float(np.ceil(max(float(v["norms_mm"].max()) for v in meshes.values()) / 500.0) * 500.0))
    fixed_thresh = 20.0
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_under("#c6d0db")
    norm = Normalize(fixed_thresh, vmax)

    fig = plt.figure(figsize=(17.0, 9.8), facecolor="white")
    fig.suptitle(
        "第 5 章气动伺服弹性协同定型与边界验证 6 组连续变构外形原生三维对比（相对基准 $\\mathrm{M00}_{\\mathrm{ref}}$）",
        fontsize=13.0, y=0.978,
    )
    fig.text(
        0.47, 0.942,
        r"减重主线硬件 D3_02：$x_s^{S*}=[0.789,\,0.514,\,0.631,\,0.788]$（裸重 $30562.5\ \mathrm{kg}$，净减重 $-1102.8\ \mathrm{kg}$），$x_w=7.5395\ \mathrm{m}$   |   名义与极端热 $r_E=0.50$ 均 5/5 全通",
        ha="center", fontsize=8.8, color="#303840",
    )
    handles = [
        Line2D([], [], color="#1f2933", ls=(0, (5, 3)), lw=1.5, label=r"基准 $\mathrm{M00}_{\mathrm{ref}}$ 外翼轮廓"),
        Patch(facecolor="#c6d0db", edgecolor="#7f8b98", lw=0.6, label=r"固定机身与内翼（位移 $< 20\ \mathrm{mm}$）"),
        Patch(facecolor="#b12a90", edgecolor="none", label=r"外翼连续变构面（按节点位移 $\Vert\Delta\mathbf{r}\Vert$ 着色）"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 0.916), ncol=3, frameon=False, fontsize=9.1)

    col_x = (0.058, 0.348, 0.638)
    row_y = (0.448, 0.042)
    w, h = 0.268, 0.340

    for idx, (shape, p_title, perf_str) in enumerate(panel_specs):
        r, c = divmod(idx, 3)
        ax = fig.add_axes((col_x[c], row_y[r], w, h), projection="3d")
        rec = meshes[shape]
        fc = _shaded_face_colors(rec["xyz"], conn, rec["norms_mm"], cmap, norm, fixed_thresh_mm=fixed_thresh)
        poly = Poly3DCollection(rec["xyz"][conn - 1], facecolors=fc, edgecolors="none", antialiased=False, zorder=2)
        ax.add_collection3d(poly)
        for pts in base_polylines:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#1f2933", lw=1.15, ls=(0, (5, 3)), alpha=0.9, zorder=5)
        for setter, lo, hi, ext in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper, span):
            setter(lo - 0.025 * ext, hi + 0.025 * ext)
        ax.set_box_aspect(span, zoom=1.18)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        for axis, lbl in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("X (m)", "Y (m)", "Z (m)")):
            axis.set_major_locator(MaxNLocator(3))
            axis.set_pane_color((0.985, 0.99, 0.995, 1.0))
            axis.label.set_text(lbl)
            axis.label.set_fontsize(8.8)
            axis.labelpad = -0.5 if lbl == "Z (m)" else 2.0
        ax.tick_params(labelsize=8.2, pad=1.0)
        ax.set_zlim(-2.8, 3.6)
        ax.set_zticks([-2, 0, 2])
        ax.grid(False)

        sf, tw, hl = cand_map[shape]
        lam = hl_mm_to_sweep_deg(hl)
        dlam = lam - SWEEP0_DEG
        fig.text(col_x[c] + 0.5 * w, row_y[r] + h + 0.046, p_title, ha="center", va="bottom", fontsize=9.8, color="#1a222b")
        fig.text(
            col_x[c] + 0.5 * w, row_y[r] + h + 0.002,
            rf"$\Gamma_o={sf:+.2f}^\circ,\ \theta_{{\mathrm{{tw}}}}={tw:+.2f}^\circ,\ \Lambda_o={lam:.2f}^\circ\ ({dlam:+.2f}^\circ)$"
            + "\n" + perf_str,
            ha="center", va="bottom", fontsize=8.0, linespacing=1.24, color="#3a4450",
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
        "BASIC 坐标系 (m)，1:1 正交投影（无变形放大），直接读取 D5 原生 Sculptor 3.8 表面网格（7,407 节点 / 14,810 三角面片）。",
        ha="center", fontsize=8.5, color="#4a5560",
    )
    return export_figure(fig, out_dir, "fig_ch5_08_d5_morph_geometry_3d_gallery", dpi, tight=False)


def _pulse_reference(t: np.ndarray, profile: list[float], amp_deg: float) -> np.ndarray:
    p0, p1, p2, p3 = float(profile[0]), float(profile[1]), float(profile[2]), float(profile[3])
    out = np.zeros_like(t, dtype=float)
    up = (t >= p0) & (t < p1)
    hold = (t >= p1) & (t <= p2)
    down = (t > p2) & (t < p3)
    out[up] = 0.5 * (1.0 - np.cos(np.pi * (t[up] - p0) / (p1 - p0)))
    out[hold] = 1.0
    out[down] = 0.5 * (1.0 + np.cos(np.pi * (t[down] - p2) / (p3 - p2)))
    return amp_deg * out


def _find_th(cases: list[dict], group: str, mach: float) -> dict:
    for c in cases:
        if c["group"] == group and abs(float(c["mach"]) - mach) < 1e-6:
            return c
    if group == "D3_02_PF_nom" and abs(mach - 12.0) < 1e-6:
        return _find_th(cases, "D3_02_reconciled_nom", 12.0)
    raise KeyError(f"Missing time-history case {group} Ma={mach}")


# =====================================================================
# 图 5-9：五马赫三通道 BTT 对称余弦脉冲闭环时域响应对照（C5a，零阻尼）
# =====================================================================
def plot_fig_5_09(out_dir: Path, data: dict, dpi: int) -> dict:
    th = data["d6_time_histories"]
    if th is None:
        raise FileNotFoundError("Missing m6_synthesis/results_analysis/d6_final_time_histories.json")
    cases = th["cases"]

    fig, axes = plt.subplots(5, 3, figsize=(16.8, 16.0), facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.945, top=0.885, bottom=0.040, wspace=0.28, hspace=0.36)
    fig.suptitle(
        r"第 5 章全五马赫三通道 BTT 脉冲闭环时域响应对照（C5a，名义热层，$\zeta_s=0$）",
        fontsize=13.2, y=0.980,
    )
    fig.text(
        0.50, 0.956,
        r"左列：俯仰攻角 $+2^\circ$ 脉冲跟踪   |   中列：滚转角 $+5^\circ$ 脉冲跟踪与耦合侧滑角 $\beta$   |   右列：D3_02 定型方案 $P_M^{D*,\mathrm{cal}}$ 三通道舵偏增量及总峰值",
        ha="center", fontsize=9.0, color="#334155",
    )
    top_handles = [
        Line2D([], [], color="#1e293b", ls="--", lw=1.2, label="对称余弦脉冲指令"),
        Line2D([], [], color=C_RED, ls="-", lw=2.0, label=r"D3_02 减重定型 $P_M^{D*,\mathrm{cal}}$（5/5）"),
        Line2D([], [], color=C_BLUE, ls="-.", lw=1.4, label=r"D3_02 减重固定 $P_F^{D*}$（4/5）"),
        Line2D([], [], color=C_ORANGE, ls="--", lw=1.45, label=r"D3_12 重型定型 $P_F^{D*}$（5/5）"),
        Line2D([], [], color=C_TEAL, ls=":", lw=1.5, label=r"D3_02 定型侧滑角 $\beta$（中列右轴）"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.50, 0.942), ncol=5, frameon=False, fontsize=8.6)

    for row_i, mach in enumerate(MACHS):
        c_rec = _find_th(cases, "D3_02_reconciled_nom", mach)
        c_pf02 = _find_th(cases, "D3_02_PF_nom", mach)
        c_pf12 = _find_th(cases, "D3_12_PF_nom", mach)
        t_end = float(c_rec["profile_s"][4])

        # Col 0: Pitch delta_alpha
        ax = axes[row_i, 0]
        tp = np.asarray(c_rec["pitch"]["t_s"], dtype=float)
        ref_p = _pulse_reference(tp, c_rec["profile_s"], 2.0)
        ax.plot(tp, ref_p, "--", color="#1e293b", lw=1.05, zorder=2)
        ax.plot(np.asarray(c_pf02["pitch"]["t_s"]), np.asarray(c_pf02["pitch"]["d_alpha_deg"]), "-.", color=C_BLUE, lw=1.35, alpha=0.88, zorder=3)
        ax.plot(np.asarray(c_pf12["pitch"]["t_s"]), np.asarray(c_pf12["pitch"]["d_alpha_deg"]), "--", color=C_ORANGE, lw=1.4, alpha=0.90, zorder=3)
        ax.plot(tp, np.asarray(c_rec["pitch"]["d_alpha_deg"]), "-", color=C_RED, lw=1.9, zorder=5)
        ax.set_xlim(0, t_end)
        ax.set_ylim(-0.35, 2.55)
        ax.set_ylabel(f"Ma {mach:g}\n" + r"$\Delta\alpha\ (^\circ)$", fontsize=8.8)
        if row_i == 0:
            ax.set_title(r"(a) 俯仰攻角 $+2^\circ$ 脉冲跟踪", fontsize=10.0)
        if row_i == 4:
            ax.set_xlabel("时间 $t$ (s)", fontsize=8.8)
        ax.text(
            0.98, 0.93,
            rf"定型 $t_{{90,\alpha}}={c_rec['pitch_t90_s']:.2f}\ \mathrm{{s}}$" + "\n" + rf"重型 $t_{{90,\alpha}}={c_pf12['pitch_t90_s']:.2f}\ \mathrm{{s}}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92),
        )
        ax.grid(alpha=0.22)

        # Col 1: Roll delta_phi + twin beta
        ax = axes[row_i, 1]
        tr = np.asarray(c_rec["roll"]["t_s"], dtype=float)
        ref_r = _pulse_reference(tr, c_rec["profile_s"], 5.0)
        ax.plot(tr, ref_r, "--", color="#1e293b", lw=1.05, zorder=2)
        ax.plot(np.asarray(c_pf02["roll"]["t_s"]), np.asarray(c_pf02["roll"]["d_phi_deg"]), "-.", color=C_BLUE, lw=1.35, alpha=0.88, zorder=3)
        ax.plot(np.asarray(c_pf12["roll"]["t_s"]), np.asarray(c_pf12["roll"]["d_phi_deg"]), "--", color=C_ORANGE, lw=1.4, alpha=0.90, zorder=3)
        ax.plot(tr, np.asarray(c_rec["roll"]["d_phi_deg"]), "-", color=C_RED, lw=1.9, zorder=5)
        ax.set_xlim(0, t_end)
        ax.set_ylim(-0.7, 6.2)
        ax.set_ylabel(r"$\Delta\phi\ (^\circ)$", fontsize=8.8)
        if row_i == 0:
            ax.set_title(r"(b) 滚转角 $+5^\circ$ 脉冲跟踪与侧滑 $\beta$", fontsize=10.0)
        if row_i == 4:
            ax.set_xlabel("时间 $t$ (s)", fontsize=8.8)
        ax.grid(alpha=0.22)
        axb = ax.twinx()
        beta_rec = np.asarray(c_rec["roll"]["beta_deg"], dtype=float)
        axb.plot(tr, beta_rec, ":", color=C_TEAL, lw=1.55, zorder=4)
        b_peak = float(np.max(np.abs(beta_rec)))
        b_lim = max(1.6, round(b_peak * 1.45, 1))
        axb.set_ylim(-b_lim, b_lim)
        axb.set_ylabel(r"$\beta\ (^\circ)$", fontsize=8.2, color=C_TEAL)
        axb.tick_params(axis="y", colors=C_TEAL, labelsize=7.5)
        ax.text(
            0.98, 0.93,
            rf"定型 $t_{{90,\phi}}={c_rec['roll_t90_s']:.2f}\ \mathrm{{s}}$" + "\n" + rf"$|\beta|_{{\max}}={b_peak:.2f}^\circ$",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.92),
        )

        # Col 2: Control surface deflections (delta_e from pitch; delta_a & delta_r from roll) for D3_02 reconciled
        ax = axes[row_i, 2]
        trim = np.asarray(c_rec["trim_deg"], dtype=float)
        p_del = np.asarray(c_rec["pitch"]["delta_deg"], dtype=float)
        r_del = np.asarray(c_rec["roll"]["delta_deg"], dtype=float)
        de_inc = p_del[0] - trim[0]
        da_inc = r_del[1] - trim[1]
        dr_inc = r_del[2] - trim[2]
        ax.plot(tp, de_inc, "-", color=C_NAVY, lw=1.55, label=r"$\Delta\delta_e$ (俯仰)")
        ax.plot(tr, da_inc, "-", color=C_TEAL, lw=1.45, label=r"$\Delta\delta_a$ (滚转)")
        ax.plot(tr, dr_inc, "--", color=C_ORANGE, lw=1.45, label=r"$\Delta\delta_r$ (滚转)")
        ax.axhline(0, color="#64748b", lw=0.7)
        ax.set_xlim(0, t_end)
        dmax = max(3.0, float(np.max(np.abs(np.concatenate([de_inc, da_inc, dr_inc])))))
        ax.set_ylim(-1.42 * dmax, 1.75 * dmax)
        ax.set_ylabel(r"$\Delta\delta\ (^\circ)$", fontsize=8.8)
        if row_i == 0:
            ax.set_title(r"(c) D3_02 定型三舵偏转增量（$\Delta\delta_e,\ \Delta\delta_a,\ \Delta\delta_r$）", fontsize=9.8)
            ax.legend(loc="upper left", ncol=3, fontsize=7.2, frameon=True, framealpha=0.92)
        if row_i == 4:
            ax.set_xlabel("时间 $t$ (s)", fontsize=8.8)
        tot_pk = np.maximum(np.asarray(c_rec["pitch"]["act_peak_deg"]), np.asarray(c_rec["roll"]["act_peak_deg"]))
        ax.text(
            0.98, 0.06,
            rf"$\delta_{{e0}}={trim[0]:+.1f}^\circ$ | 总峰值 $[{tot_pk[0]:.1f}^\circ,\ {tot_pk[1]:.1f}^\circ,\ {tot_pk[2]:.1f}^\circ]$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94),
        )
        ax.grid(alpha=0.22)

    return export_figure(fig, out_dir, "fig_ch5_09_btt_pulse_response_5mach", dpi, tight=False)


# =====================================================================
# 图 5-10：五马赫 1-cosine 阵风弯矩时域响应、零/1%阻尼衰减对比与三舵峰值占比
# =====================================================================
def plot_fig_5_10(out_dir: Path, data: dict, dpi: int) -> dict:
    th = data["d6_time_histories"]
    if th is None:
        raise FileNotFoundError("Missing m6_synthesis/results_analysis/d6_final_time_histories.json")
    cases = th["cases"]

    fig, axes = plt.subplots(2, 3, figsize=(16.6, 9.2), facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.835, bottom=0.072, wspace=0.25, hspace=0.36)
    fig.suptitle(
        r"第 5 章全五马赫 1-cosine 离散阵风弯矩时历（$\zeta_s=0$ vs $1\%$ 衰减对比与极端热）及三舵总峰值占比",
        fontsize=12.6, y=0.968,
    )
    top_handles = [
        Line2D([], [], color=C_RED, ls="-", lw=1.6, label=r"D3_02 减重定型 $P_M^{D*,\mathrm{cal}}$（$\zeta_s=0$ 零阻尼底线）"),
        Line2D([], [], color=C_TEAL, ls="-", lw=2.0, label=r"D3_02 减重定型 $P_M^{D*,\mathrm{cal}}$（$\zeta_s=1\%$ 现实结构阻尼）"),
        Line2D([], [], color=C_PURPLE, ls=":", lw=1.4, label=r"D3_02 减重定型（极端热 $r_E=0.50,\ \zeta_s=0$）"),
        Line2D([], [], color=C_ORANGE, ls="--", lw=1.35, label=r"D3_12 重型定型 $P_F^{D*}$（$\zeta_s=0$）"),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.50, 0.922), ncol=2, frameon=False, fontsize=8.6)

    flat = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    panel_tags = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    x_windows = {0.6: (0.5, 6.0), 1.4: (0.5, 6.0), 4.0: (0.5, 15.0), 8.0: (0.5, 20.0), 12.0: (0.5, 20.0)}
    for ax, mach, tag in zip(flat, MACHS, panel_tags):
        c_rec = _find_th(cases, "D3_02_reconciled_nom", mach)
        c_z01 = _find_th(cases, "D3_02_reconciled_z01", mach)
        c_rob = _find_th(cases, "D3_02_reconciled_rob", mach)
        c_pf12 = _find_th(cases, "D3_12_PF_nom", mach)
        xlo, xhi = x_windows[mach]

        w_max_abs = 0.0
        for c_obj, col, ls, lw, alp, zord in (
            (c_pf12, C_ORANGE, "--", 1.05, 0.65, 2),
            (c_rob, C_PURPLE, ":", 1.10, 0.62, 3),
            (c_rec, C_RED, "-", 1.25, 0.80, 4),
            (c_z01, C_TEAL, "-", 1.80, 0.96, 6),
        ):
            tg = np.asarray(c_obj["gust"]["t_s"], dtype=float)
            wg = np.asarray(c_obj["gust"]["wrbm_left_kNm"], dtype=float)
            ax.plot(tg, wg, ls=ls, color=col, lw=lw, alpha=alp, zorder=zord)
            mask = (tg >= xlo) & (tg <= xhi)
            if np.any(mask):
                w_max_abs = max(w_max_abs, float(np.max(np.abs(wg[mask]))))

        # Dynamic decay stats directly from simulated arrays
        t0 = np.asarray(c_rec["gust"]["t_s"], float); w0 = np.abs(np.asarray(c_rec["gust"]["wrbm_left_kNm"], float))
        t1 = np.asarray(c_z01["gust"]["t_s"], float); w1 = np.abs(np.asarray(c_z01["gust"]["wrbm_left_kNm"], float))
        pk0_i = float(np.max(w0[(t0 >= 1.0) & (t0 <= 2.0)]))
        pk0_e = float(np.max(w0[(t0 >= xhi - 1.5) & (t0 <= xhi)]))
        dec0 = 100.0 * (1.0 - pk0_e / max(pk0_i, 1e-12))
        pk1_i = float(np.max(w1[(t1 >= 1.0) & (t1 <= 2.0)]))
        pk1_5 = float(np.max(w1[(t1 >= 5.0) & (t1 <= 6.0)]))
        dec1 = 100.0 * (1.0 - pk1_5 / max(pk1_i, 1e-12))

        ax.set_xlim(xlo, xhi)
        if w_max_abs > 0:
            ax.set_ylim(-1.18 * w_max_abs, 1.62 * w_max_abs)
        g_info = c_rec["gust"]
        ax.set_title(rf"{tag} Ma {mach:g}（$U_{{\mathrm{{ref}}}}={g_info['Uref_m_s']:.1f}\ \mathrm{{m/s}},\ H_g={g_info['gradient_m']:.1f}\ \mathrm{{m}}$）", fontsize=9.5)
        ax.set_xlabel("时间 $t$ (s)", fontsize=8.6)
        ax.set_ylabel(r"左翼根弯矩增量 $\Delta M_{\mathrm{root}}$ (kN$\cdot$m)", fontsize=8.6)
        ax.axhline(0, color="#64748b", lw=0.7)
        ax.text(
            0.97, 0.95,
            rf"峰值 {g_info['wrbm_peak_kNm']:.1f} kN$\cdot$m | 翼尖 {g_info['tip_peak_mm']:.1f} mm" + "\n"
            + rf"$\zeta_s=0$ 至 {xhi:g} s 衰减 {dec0:.1f}% | $\zeta_s=1\%$ 5 s 衰减 {dec1:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.94),
        )
        ax.grid(alpha=0.22)

    # Panel (f): D3_02 reconciled max actuator deflection utilization (% of ±40° / ±20° / ±30°) across 5 Machs
    ax = axes[1, 2]
    limits = np.array([40.0, 20.0, 30.0])
    pct_e, pct_a, pct_r = [], [], []
    for mach in MACHS:
        c_rec = _find_th(cases, "D3_02_reconciled_nom", mach)
        pk = np.maximum.reduce([
            np.asarray(c_rec["pitch"]["act_peak_deg"], dtype=float),
            np.asarray(c_rec["roll"]["act_peak_deg"], dtype=float),
            np.asarray(c_rec["gust"]["act_peak_deg"], dtype=float),
        ])
        u = 100.0 * pk / limits
        pct_e.append(u[0]); pct_a.append(u[1]); pct_r.append(u[2])
    x = np.arange(5)
    b1 = ax.bar(x - 0.25, pct_e, width=0.24, color=C_NAVY, label=r"升降舵 $|\delta_e|/40^\circ$")
    b2 = ax.bar(x, pct_a, width=0.24, color=C_TEAL, label=r"副翼 $|\delta_a|/20^\circ$")
    b3 = ax.bar(x + 0.25, pct_r, width=0.24, color=C_ORANGE, label=r"方向舵 $|\delta_r|/30^\circ$")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(100.0, color=C_RED, ls="--", lw=1.2, label="物理饱和上限 (100%)")
    ax.set_xticks(x, MACH_LABELS, fontsize=8.4)
    ax.set_ylim(0, 118)
    ax.set_ylabel("机动+阵风总舵偏峰值占限幅比 (%)")
    ax.set_title(r"(f) D3_02 定型方案 $P_M^{D*,\mathrm{cal}}$ 三舵裕度校核", fontsize=9.6)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, framealpha=0.94)

    return export_figure(fig, out_dir, "fig_ch5_10_gust_response_and_thermal_timehistories", dpi, tight=False)


PLOTTERS = {
    "5-01": plot_fig_5_01,
    "5-02": plot_fig_5_02,
    "5-03": plot_fig_5_03,
    "5-04": plot_fig_5_04,
    "5-05": plot_fig_5_05,
    "5-06": plot_fig_5_06,
    "5-07": plot_fig_5_07,
    "5-08": plot_fig_5_08,
    "5-09": plot_fig_5_09,
    "5-10": plot_fig_5_10,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CH5_OUT, help="输出目录，默认大论文笔记 vx_assets/ch5_cn")
    parser.add_argument("--dpi", type=int, default=300, help="PNG 导出分辨率（DPI）")
    parser.add_argument("--only", nargs="+", choices=tuple(PLOTTERS), default=None, help="仅重绘指定图号，默认绘制全部 8 套")
    parser.add_argument("--v2-root", type=Path, default=CH5_V2_ROOT, help="第 5 章 v2 只读数据根目录")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi <= 0:
        raise ValueError("--dpi 必须为正整数。")
    configure_thesis_cn_style()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_ch5_v2_data(Path(args.v2_root).resolve())
    codes = args.only if args.only else list(PLOTTERS)
    manifest = []
    for code in codes:
        info = PLOTTERS[code](out_dir, data, args.dpi)
        png_path = out_dir / f"{info['stem']}.png"
        pdf_path = out_dir / f"{info['stem']}.pdf"
        manifest.append({"code": code, **info, "png": str(png_path), "pdf": str(pdf_path)})
        print(f"[OK] {code} -> {png_path} ({info['png_kb']} KB)", flush=True)
    (out_dir / "ch5_cn_figures_manifest.json").write_text(
        json.dumps({"dpi": args.dpi, "count": len(manifest), "figures": manifest}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
