#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 2 章（宽域变构飞行器多学科协同设计方法基础）统一中文大论文风格图表只读重绘与生成脚本。

从既有原生输出与几何/有限元文件（全程只读，不修改 output/ 下任何文件）生成第 2 章 6 张统一中文配图：
  1. fig1_12zone_rudder_and_cages.png       (2.1.1 节：十二分区外形、方向舵根部间隙、FFD 控制体与外翼变构几何定义)
  2. fig_ch2_aeroval_multifidelity.png      (2.2.3 节：跨速域多保真气动校正独立留出验证与双数据集误差降幅对比)
  3. fig3_nastran_12zone_and_caero.png      (2.3.1 节：参数化内部主承力结构骨架、开槽退避与十一升力面气动网格映射)
  4. fig2_extreme_corners_and_accuracy.png  (2.3.5 节：外翼二次展向衰减、剖面保形性、八角点映射精度与质量守恒自由模态)
  5. fig_ch2_aeroelastic_verification.png   (2.3.5 节：镜像对称模态、静气弹降阶核对、分区载荷锚定与非定常 MS-RFA 盲检)
  6. fig_ch2_surrogate_verification.png     (2.5.1 节：65 构型正定惯量代理与 120 样本 7 维物理柔度静气弹代理验证)

全图严格遵循：中文宋体（SimSun）+ 英文/数字 Times New Roman + STIX 数学字体；
外翼后掠统一采用前缘后掠角 Λ_o (°)；图面不出现具体商业/开源软件名称。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("USERNAME", "PC")

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from interpreter import ensure_project_interpreter
ensure_project_interpreter(__file__)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

from DOE_Calcu_process.plot_ch3_thesis_cn import (
    C_BLUE,
    C_GRAY,
    C_NAVY,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEAL,
    DEFAULT_OUT_ROOT,
    MACHS,
    OUTER_WING_EFF_SPAN_MM,
    OUTER_WING_Y_ROOT_M,
    _shaded_colors_by_zone,
    configure_thesis_cn_style,
    export_figure,
)
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.sculptor_material_map import SculptorMaterialMap, rotation_matrix
from project_io.cbaero_fem_reader import read_native_msh

THESIS_CH2_FIG_DIR = (
    PROJECT.parent
    / "大论文"
    / "跨域变构飞行器气动-结构-控制一体化设计"
    / "Figures"
    / "ch2"
)
FFD_BASE_DIR = (
    PROJECT.parent
    / "ModelDesign"
    / "Aerodynamic_calculation"
    / "sculptor"
    / "MA37B_Base_New_RudderTwist"
)
RT_VAL_DIR = PROJECT / "output" / "MA37B_RudderTwist_Baseline_Validation"
CH3_RESULTS_DIR = PROJECT / "output" / "MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt" / "results_analysis"
CH4_V2_DIR = PROJECT / "output" / "MA37B_RT_Ch4_Static_Aeroelastic_v2"


# =====================================================================
# 只读辅助解析器（内存构建 FFD 映射、控制笼边线及 CAERO1 升力面网格）
# =====================================================================
def parse_vol_cages_and_map(vol_path: Path, params: dict[str, float] | None = None):
    """只读解析 .vol 控制体节点（单位 m）并按给定参数字典在内存中构造材料坐标映射对象。"""
    text = vol_path.read_text(encoding="utf-8-sig")
    cages: dict[str, list[np.ndarray]] = {}
    dimensions: dict[str, list[int]] = {}
    degrees: dict[str, list[int]] = {}
    for block in re.findall(r"(?m)^NUB \d+\s*$(.*?)^ENDNUB", text, re.S | re.M):
        name = re.search(r"(?m)^NAME (.*)$", block).group(1).strip()
        dimensions[name] = list(map(int, re.search(r"NUBCPT (.*)", block).group(1).split()))
        deg_m = re.search(r"(?m)^DESIREDDEG (.*)$", block) or re.search(r"(?m)^NUBDEG (.*)$", block)
        desired = list(map(int, deg_m.group(1).split())) if deg_m else [n - 1 for n in dimensions[name]]
        degrees[name] = [min(d, n - 1) for d, n in zip(desired, dimensions[name])]
        rows = re.search(r"(?m)^CPT\s*$(.*?)^ENDCPT", block, re.S | re.M).group(1).strip().splitlines()
        original = np.array([list(map(float, ln.split()[1:4])) for ln in rows]) / 1000.0
        cages[name] = [original, original.copy()]

    if params:
        lines = text.splitlines()
        quad_disp: dict[tuple[str, int], list[tuple[str, float, np.ndarray]]] = {}
        for gname, val in params.items():
            if val == 0:
                continue
            idx = next(i for i, ln in enumerate(lines) if ln.strip() == gname)
            fields = np.array(list(map(float, lines[idx + 1].split())))
            for ln in lines[idx + 2 :]:
                if not ln.startswith("\t\t"):
                    break
                num_s, flags_s, cname = re.match(r"\s*(\d+)\(([^)]+)\) \(([^)]+)\)", ln).groups()
                cidx = int(num_s) - 1
                orig_pt = cages[cname][0][cidx]
                if int(fields[0]) == 20:
                    origin = fields[-6:-3] / 1000.0
                    delta = rotation_matrix(fields[-3:], val) @ (orig_pt - origin) + origin - orig_pt
                elif int(fields[0]) == 10:
                    delta = (val / 1000.0) * np.array(list(map(float, flags_s.split(",")[:3])))
                else:
                    raise ValueError(f"Unsupported FFD group type in {gname}")
                if dimensions[cname] == [2, 3, 2]:
                    quad_disp.setdefault((cname, cidx), []).append((gname, float(val), delta))
                else:
                    cages[cname][1][cidx] += delta
        for (cname, cidx), changes in quad_disp.items():
            for _, _, delta in sorted(changes, key=lambda item: item[:2]):
                cages[cname][1][cidx] += delta

    active = [(n, a, b) for n, (a, b) in cages.items() if np.max(np.abs(a - b)) > 1e-13]
    mat_map = SculptorMaterialMap(active) if active else None
    return cages, dimensions, mat_map


def cage_wireframe_segments(pts: np.ndarray, dims: list[int]) -> list[np.ndarray]:
    """根据 NUBCPT (nx, ny, nz) 提取结构化控制体晶格线段。"""
    nx, ny, nz = dims
    grid = pts.reshape((nz, ny, nx, 3))
    segs = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx - 1):
                segs.append(np.array([grid[k, j, i], grid[k, j, i + 1]]))
    for k in range(nz):
        for i in range(nx):
            for j in range(ny - 1):
                segs.append(np.array([grid[k, j, i], grid[k, j + 1, i]]))
    for j in range(ny):
        for i in range(nx):
            for k in range(nz - 1):
                segs.append(np.array([grid[k, j, i], grid[k + 1, j, i]]))
    return segs


def extract_caero_panels_by_component(aero_bdf_path: Path):
    """解析 aero_model.bdf 中 11 个升力面分区的三维气动格元四边形与部件归属。"""
    model = read_bdf_no_xref(aero_bdf_path, punch=True)
    text = aero_bdf_path.read_text(encoding="utf-8", errors="replace")
    mon_map = dict(re.findall(r"(?m)^MONPNT1\s+\S+\s+(\S+)\s*\r?\n\s+\S+\s+(REG\d+)", text))
    reg_to_comp = {reg: comp for comp, reg in mon_map.items()}
    aecomp_map = dict(re.findall(r"(?m)^AECOMP\s+(REG\d+)\s+AELIST\s*(\d+)", text))

    box_to_comp: dict[int, str] = {}
    for reg, aelist_id_s in aecomp_map.items():
        comp = reg_to_comp.get(reg, "other")
        aelist = model.aelists.get(int(aelist_id_s))
        if aelist is not None:
            for bid in aelist.elements:
                box_to_comp[int(bid)] = comp

    quads_by_comp: dict[str, list[np.ndarray]] = {}
    for eid, caero in sorted(model.caeros.items()):
        p1 = np.asarray(caero.p1, dtype=float)
        p4 = np.asarray(caero.p4, dtype=float)
        x12 = float(caero.x12)
        x43 = float(caero.x43)
        if getattr(caero, "lspan", None) and int(caero.lspan) in model.aefacts:
            etas = np.asarray(model.aefacts[int(caero.lspan)].fractions, dtype=float)
        else:
            etas = np.linspace(0.0, 1.0, int(caero.nspan) + 1)
        if getattr(caero, "lchord", None) and int(caero.lchord) in model.aefacts:
            xis = np.asarray(model.aefacts[int(caero.lchord)].fractions, dtype=float)
        else:
            xis = np.linspace(0.0, 1.0, int(caero.nchord) + 1)
        comp = box_to_comp.get(int(eid), "wing")
        ns = len(etas) - 1
        nc = len(xis) - 1
        for ispan in range(ns):
            e0, e1 = etas[ispan], etas[ispan + 1]
            le0 = (1.0 - e0) * p1 + e0 * p4
            le1 = (1.0 - e1) * p1 + e1 * p4
            c0 = (1.0 - e0) * x12 + e0 * x43
            c1 = (1.0 - e1) * x12 + e1 * x43
            for ichord in range(nc):
                x0, x1 = xis[ichord], xis[ichord + 1]
                q = np.array([
                    le0 + np.array([x0 * c0, 0.0, 0.0]),
                    le0 + np.array([x1 * c0, 0.0, 0.0]),
                    le1 + np.array([x1 * c1, 0.0, 0.0]),
                    le1 + np.array([x0 * c1, 0.0, 0.0]),
                ])
                quads_by_comp.setdefault(comp, []).append(q)
    return quads_by_comp


def extract_internal_structure_geometry(bdf_path: Path):
    """只读提取有限元模型中的外蒙皮面片（PID < 100）与内部翼盒/框梁腹板壳面片（PID >= 13000000）及一维梁。"""
    model = read_bdf_no_xref(bdf_path, punch=False)
    nid_to_xyz = {nid: np.asarray(node.xyz, dtype=float) for nid, node in model.nodes.items()}
    skin_tris = []
    fus_box_tris = []
    wing_box_tris = []
    tail_box_tris = []
    beam_segs = []

    for elem in model.elements.values():
        etype = elem.type
        pid = int(elem.pid)
        if etype == "CTRIA3":
            pts = np.array([nid_to_xyz[g] for g in elem.nodes])
            if pid < 100:
                skin_tris.append(pts)
            else:
                cy = float(np.abs(pts[:, 1]).mean())
                cz = float(pts[:, 2].mean())
                cx = float(pts[:, 0].mean())
                if cx > 24.8 and cz > 0.7 and cy > 1.8:
                    tail_box_tris.append(pts)
                elif cy > 1.95:
                    wing_box_tris.append(pts)
                else:
                    fus_box_tris.append(pts)
        elif etype == "CBEAM":
            n1, n2 = elem.nodes[:2]
            beam_segs.append(np.array([nid_to_xyz[n1], nid_to_xyz[n2]]))

    return {
        "skin": np.asarray(skin_tris) if skin_tris else np.zeros((0, 3, 3)),
        "fus_box": np.asarray(fus_box_tris) if fus_box_tris else np.zeros((0, 3, 3)),
        "wing_box": np.asarray(wing_box_tris) if wing_box_tris else np.zeros((0, 3, 3)),
        "tail_box": np.asarray(tail_box_tris) if tail_box_tris else np.zeros((0, 3, 3)),
        "beams": np.asarray(beam_segs) if beam_segs else np.zeros((0, 2, 3)),
    }


def _shade_triangles(tris: np.ndarray, hex_color: str, alpha: float = 0.92) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros((0, 4))
    nvec = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nhat = nvec / np.maximum(np.linalg.norm(nvec, axis=1, keepdims=True), 1e-12)
    l1 = np.array([-0.50, -0.45, 0.74]); l1 /= np.linalg.norm(l1)
    l2 = np.array([0.45, 0.55, 0.70]); l2 /= np.linalg.norm(l2)
    shade = np.clip(0.48 + 0.40 * np.abs(nhat @ l1) + 0.14 * np.abs(nhat @ l2), 0.44, 1.02)
    rgb = np.array(matplotlib.colors.to_rgb(hex_color))
    rgba = np.zeros((len(tris), 4))
    rgba[:, :3] = np.clip(rgb[None, :] * shade[:, None], 0.0, 1.0)
    rgba[:, 3] = alpha
    return rgba


# =====================================================================
# 图 2-1 (fig1_12zone_rudder_and_cages)：12 分区外形、方向舵间隙、控制体与变构几何定义
# =====================================================================
def plot_fig_2_01(out_dir: Path, kin_model: dict, dpi: int) -> dict:
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import (
        _plot_silhouette_rings,
        _silhouette_2d,
    )
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import (
        reconstruct_xyz,
        wingtip_section,
    )

    msh_path = FFD_BASE_DIR / "MA37B_Base_New_RudderTwist.msh"
    vol_path = FFD_BASE_DIR / "MA37B_Base_New_RudderTwist.vol"
    base_msh = read_native_msh(str(msh_path))
    xyz0 = base_msh.xyz
    conn = base_msh.connectivity
    rids = base_msh.region_ids
    cages, dims, rudder_map = parse_vol_cages_and_map(
        vol_path, {"L_rudder_deg": 15.0, "R_rudder_deg": 15.0}
    )
    xyz_rud15 = rudder_map.apply(xyz0)

    fig = plt.figure(figsize=(13.8, 9.0))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.08, 0.98], wspace=0.22, hspace=0.33,
        left=0.055, right=0.975, top=0.925, bottom=0.075,
    )

    # (a) 12 分区闭合表面与机身/外翼 FFD 控制体晶格
    ax = fig.add_subplot(gs[0, 0], projection="3d", proj_type="ortho")
    zone_colors = {
        5: "#c2ccd6",                  # 机身
        9: "#2b6cb0", 13: "#2b6cb0",   # 固定内翼
        7: "#d96b27", 11: "#d96b27",   # 变构外翼
        4: "#9b2c5c",                  # 升降舵
        6: "#1f8a70", 10: "#1f8a70",   # 副翼
        8: "#6c5ce7", 12: "#6c5ce7",   # 固定 V 尾
        14: "#e09f24", 15: "#e09f24",  # 方向舵
    }
    fc = _shaded_colors_by_zone(xyz0, conn, rids, zone_colors)
    poly = Poly3DCollection(xyz0[conn - 1], facecolors=fc, edgecolors="none", antialiased=False)
    ax.add_collection3d(poly)

    for cname, col_w, lw_w in [
        ("body", "#4a5568", 0.70),
        ("l_m_wing", C_RED, 1.15),
        ("r_m_wing", C_RED, 1.15),
        ("l_rudder", "#b7791f", 0.90),
        ("r_rudder", "#b7791f", 0.90),
    ]:
        segs = cage_wireframe_segments(cages[cname][0], dims[cname])
        ax.add_collection3d(Line3DCollection(segs, colors=col_w, linewidths=lw_w, alpha=0.88))
        pts = cages[cname][0]
        if "m_wing" in cname:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=10, color=C_RED, depthshade=False)

    lo, hi = xyz0.min(axis=0), xyz0.max(axis=0)
    span = hi - lo
    ax.set(xlim=(lo[0] - 0.5, hi[0] + 0.5), ylim=(lo[1] - 0.5, hi[1] + 0.5), zlim=(lo[2] - 0.6, hi[2] + 0.6))
    ax.set_box_aspect(span, zoom=1.22)
    ax.view_init(elev=26, azim=-128)
    ax.set_axis_off()
    ax.set_title("(a) 十二分区表面拓扑与贴体自由变形（FFD）控制体布局", loc="left", pad=6)
    handles_a = [
        Patch(facecolor="#c2ccd6", label="机身（6×2×2 控制体）"),
        Patch(facecolor="#2b6cb0", label="固定内翼（左/右）"),
        Patch(facecolor="#d96b27", label="变构外翼（2×3×2 控制体）"),
        Patch(facecolor="#9b2c5c", label="升降舵"),
        Patch(facecolor="#1f8a70", label="副翼（左/右）"),
        Patch(facecolor="#6c5ce7", label="固定 V 形尾翼"),
        Patch(facecolor="#e09f24", label="开槽方向舵（左/右）"),
    ]
    ax.legend(handles=handles_a, loc="lower left", bbox_to_anchor=(-0.03, -0.06),
              ncol=2, fontsize=7.5, handlelength=1.2, columnspacing=0.85)

    # (b) V 形尾翼方向舵根部 160 mm 间隙槽与 +15° 刚性偏转局部放大
    ax = fig.add_subplot(gs[0, 1], projection="3d", proj_type="ortho")
    mask_tail_area = (
        np.isin(rids, [12, 15])
        | ((rids == 5) & (xyz0[conn - 1][:, :, 0].mean(axis=1) > 25.4) & (xyz0[conn - 1][:, :, 1].mean(axis=1) > 0.6))
    )
    conn_sub = conn[mask_tail_area]
    rids_sub = rids[mask_tail_area]
    fix_mask = rids_sub != 15
    rud_mask = rids_sub == 15
    fc_fix = _shaded_colors_by_zone(xyz0, conn_sub[fix_mask], rids_sub[fix_mask], {5: "#cfd8e3", 12: "#6c5ce7"})
    ax.add_collection3d(Poly3DCollection(
        xyz0[conn_sub[fix_mask] - 1], facecolors=fc_fix,
        edgecolors=(0.15, 0.2, 0.28, 0.18), linewidths=0.22,
    ))
    ax.add_collection3d(Poly3DCollection(
        xyz0[conn_sub[rud_mask] - 1], facecolors=(0.55, 0.59, 0.65, 0.22),
        edgecolors=(0.35, 0.38, 0.42, 0.35), linewidths=0.25,
    ))
    fc_rud15 = _shade_triangles(xyz_rud15[conn_sub[rud_mask] - 1], "#d96b27", alpha=0.95)
    ax.add_collection3d(Poly3DCollection(
        xyz_rud15[conn_sub[rud_mask] - 1], facecolors=fc_rud15,
        edgecolors=(0.25, 0.12, 0.05, 0.28), linewidths=0.25,
    ))
    h_p0 = np.array([27.533144, 2.357742, 1.768210])
    h_dir = np.array([0.662529, 0.573795, 0.481471])
    h_seg = np.vstack([h_p0 - 0.18 * h_dir, h_p0 + 3.45 * h_dir])
    ax.plot(h_seg[:, 0], h_seg[:, 1], h_seg[:, 2], color=C_RED, ls="--", lw=1.6)

    pts_zoom = np.vstack([xyz0[conn_sub - 1].reshape(-1, 3), xyz_rud15[conn_sub[rud_mask] - 1].reshape(-1, 3)])
    zhi = pts_zoom.max(axis=0)
    ax.set(xlim=(25.5, zhi[0] + 0.15), ylim=(1.4, zhi[1] + 0.15), zlim=(0.9, zhi[2] + 0.15))
    ax.set_box_aspect(np.array([zhi[0] - 25.5, zhi[1] - 1.4, zhi[2] - 0.9]), zoom=1.22)
    ax.view_init(elev=22, azim=-56)
    ax.set_axis_off()
    ax.set_title(r"(b) 方向舵根部 160 mm 物理间隙槽与 $\delta_r=+15^\circ$ 无拉伸偏转", loc="left", pad=6)
    handles_b = [
        Patch(facecolor="#6c5ce7", label="固定 V 形尾翼（前 70% 弦）"),
        Patch(facecolor=(0.55, 0.59, 0.65, 0.35), edgecolor="#666666", label=r"方向舵零位（$\delta_r=0^\circ$）"),
        Patch(facecolor="#d96b27", label=r"方向舵刚性偏转（$\delta_r=+15^\circ$）"),
        Line2D([], [], color=C_RED, ls="--", lw=1.6, label="70% 弦长铰链转轴（零共享机身节点）"),
    ]
    ax.legend(handles=handles_b, loc="lower left", bbox_to_anchor=(0.0, -0.04), fontsize=7.5)

    # (c) 外翼前缘后掠角 Λ_o 几何换算与俯视轮廓对比
    ax = fig.add_subplot(gs[1, 0])
    conn_k = kin_model["base"].connectivity
    rids_k = kin_model["base"].region_ids
    right_wing_conn = conn_k[np.isin(rids_k, [10, 11, 13])]
    for hl, col, ls, lbl in [
        (0.0, C_GRAY, "--", r"参考零位 $\Lambda_{o,0}=57.17^\circ$（$s=0\ \mathrm{mm}$）"),
        (1000.0, C_BLUE, "-.", r"中度后掠 $\Lambda_o=63.04^\circ$（$s=1000\ \mathrm{mm}$）"),
        (2500.0, C_RED, "-", r"最大后掠 $\Lambda_o=68.90^\circ$（$s=2500\ \mathrm{mm}$）"),
    ]:
        xyz = reconstruct_xyz(kin_model, [0.0, 0.0, hl])
        geom = _silhouette_2d(xyz, right_wing_conn, (0, 1))
        _plot_silhouette_rings(ax, geom, col, ls, 1.5, 3)
        ax.plot([], [], color=col, ls=ls, lw=1.6, label=lbl)
    ax.axhline(OUTER_WING_Y_ROOT_M, color="#444444", ls=":", lw=0.9)
    ax.plot([14.628, 14.628], [OUTER_WING_Y_ROOT_M, 7.28], color="#666666", ls=":", lw=0.9)
    ax.annotate("", xy=(18.35, 7.20), xytext=(14.63, 4.80),
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.15))
    ax.annotate("", xy=(20.85, 7.20), xytext=(14.63, 4.80),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3))
    ax.text(14.80, 6.42, r"$\Lambda_o$", color=C_RED, fontsize=10.8)
    ax.text(10.1, 4.94, r"内外翼折角截面 $Y=4.80\ \mathrm{m}$", fontsize=7.9, color="#333333")
    ax.text(10.1, 6.82, rf"等效剪切展长 $b_{{o,\mathrm{{eff}}}}={OUTER_WING_EFF_SPAN_MM:.1f}\ \mathrm{{mm}}$",
            fontsize=7.9, color="#333333")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(9.5, 25.0)
    ax.set_ylim(1.5, 7.7)
    ax.set_xlabel("结构轴系纵向坐标 $X$ (m)")
    ax.set_ylabel("右侧展向坐标 $Y$ (m)")
    ax.set_title(r"(c) 外翼线性后掠平动与前缘后掠角 $\Lambda_o(s)$ 几何映射定义", loc="left", pad=6)
    ax.legend(loc="lower right", fontsize=7.5)

    # (d) 右下双联子图：外翼上反角 Γ (YZ) 与翼尖二次 B 样条扭转角 θ_t (XZ)
    sub_gs = gs[1, 1].subgridspec(1, 2, wspace=0.28)
    ax_d1 = fig.add_subplot(sub_gs[0, 0])
    for sf, col, ls, lbl in [
        (-40.0, C_BLUE, "-", r"$\Gamma=-40^\circ$"),
        (0.0, C_GRAY, "--", r"$\Gamma=0^\circ$"),
        (40.0, C_ORANGE, "-", r"$\Gamma=+40^\circ$"),
    ]:
        xyz = reconstruct_xyz(kin_model, [sf, 0.0, 0.0])
        geom = _silhouette_2d(xyz, right_wing_conn, (1, 2))
        _plot_silhouette_rings(ax_d1, geom, col, ls, 1.45, 3)
        ax_d1.plot([], [], color=col, ls=ls, lw=1.55, label=lbl)
    ax_d1.axvline(OUTER_WING_Y_ROOT_M, color="#444444", ls=":", lw=0.85)
    ax_d1.set_aspect("equal", adjustable="box")
    ax_d1.set_xlim(2.0, 7.6)
    ax_d1.set_ylim(-2.45, 1.55)
    ax_d1.set_xlabel("展向坐标 $Y$ (m)")
    ax_d1.set_ylabel("垂向坐标 $Z$ (m)")
    ax_d1.set_title(r"(d1) 外翼上反 $\Gamma\in[-40^\circ,40^\circ]$", loc="left", pad=6, fontsize=9.6)
    ax_d1.legend(loc="lower left", fontsize=7.3)

    ax_d2 = fig.add_subplot(sub_gs[0, 1])
    station = 6.95
    secs = []
    for tw, col, ls, lbl in [
        (-15.0, C_TEAL, "-", r"$\theta_t=-15^\circ$"),
        (0.0, C_GRAY, "--", r"$\theta_t=0^\circ$"),
        (15.0, C_RED, "-", r"$\theta_t=+15^\circ$"),
    ]:
        xyz = reconstruct_xyz(kin_model, [0.0, tw, 0.0])
        sec = wingtip_section(xyz, conn_k, station)
        secs.append(sec)
        ax_d2.plot(sec[:, 0], sec[:, 1], color=col, ls=ls, lw=1.55, label=lbl)
    pts_d = np.vstack(secs)
    ax_d2.set_aspect("equal", adjustable="box")
    ax_d2.set_xlim(pts_d[:, 0].min() - 0.16, pts_d[:, 0].max() + 0.16)
    ax_d2.set_ylim(pts_d[:, 1].min() - 0.30, pts_d[:, 1].max() + 1.15)
    ax_d2.set_xlabel("纵向坐标 $X$ (m)")
    ax_d2.set_ylabel("垂向坐标 $Z$ (m)")
    ax_d2.set_title(r"(d2) 翼尖扭转 $\theta_t\in[-15^\circ,15^\circ]$", loc="left", pad=6, fontsize=9.6)
    ax_d2.legend(loc="upper right", fontsize=7.3)

    return export_figure(fig, out_dir, "fig1_12zone_rudder_and_cages", dpi)


# =====================================================================
# 图 2-2 (fig_ch2_aeroval_multifidelity)：多保真气动方法独立留出验证（零软件名）
# =====================================================================
def plot_fig_2_02(out_dir: Path, base_data: dict, dpi: int) -> dict:
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import (
        COEFFICIENT_SYMBOLS,
        COEFFICIENTS,
        MACHS as B_MACHS,
    )

    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.15, 1.02], hspace=0.40, wspace=0.28,
        left=0.062, right=0.965, top=0.935, bottom=0.11,
    )

    ax = fig.add_subplot(gs[0, :])
    c = base_data["holdout_comparison"].copy()
    c["reduction"] = 100.0 * (1.0 - c.RMSE_corrected / c.RMSE_CBAERO)
    matrix = c.pivot(index="Mach", columns="coefficient", values="reduction").reindex(
        index=B_MACHS, columns=COEFFICIENTS
    )
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=100))
    ax.set_xticks(range(21), [COEFFICIENT_SYMBOLS[n] for n in COEFFICIENTS], rotation=34, ha="right", fontsize=8.3)
    ax.set_yticks(range(5), [f"Ma {m:g}" for m in B_MACHS])
    ax.set_xticks(np.arange(21) - 0.5, minor=True)
    ax.set_yticks(np.arange(5) - 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for row in range(5):
        for col in range(21):
            val = float(matrix.iloc[row, col])
            ax.text(
                col, row, f"{val:.0f}%", ha="center", va="center", fontsize=6.8,
                color="white" if val > 62 else ("#9d2028" if val < 0 else "#1a1a1a"),
                fontweight="bold" if val < 0 else "normal",
            )
            if val < 0:
                ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96, fill=False, edgecolor=C_RED, lw=1.6))
    ax.set_title("(a) 四个独立留出机身构型 × 五代表工况 × 21 项气动参数 RMSE 降低率（红框标示未降低的 3 项弱耦合导数）", loc="left", pad=7)
    cb = fig.colorbar(im, ax=ax, shrink=0.92, pad=0.015, ticks=[-25, 0, 25, 50, 75, 100])
    cb.set_label("相对低保真工程方法的 RMSE 降低率 (%)")

    residual = base_data["predictions_and_residuals"]
    for idx_sub, (coeff, title_s) in enumerate([
        ("Cm_alpha", r"(b) 留出构型俯仰静稳定导数 $C_{m\alpha}$ 吻合度"),
        ("Cl_delta_a", r"(c) 留出构型副翼滚转操纵导数 $C_{l\delta_a}$ 吻合度"),
    ]):
        ax = fig.add_subplot(gs[1, idx_sub])
        part = residual[residual.coefficient.eq(coeff) & residual.sample_use.eq("独立验证")]
        ax.scatter(part.truth, part.low, s=28, facecolors="none", edgecolors=C_BLUE, linewidths=1.05, zorder=3)
        ax.scatter(part.truth, part.prediction, s=28, color=C_ORANGE, edgecolors="white", linewidths=0.4, zorder=4)
        lo_v, hi_v = float(part.truth.min()), float(part.truth.max())
        sp = max(hi_v - lo_v, 1e-8)
        ax.plot([lo_v, hi_v], [lo_v, hi_v], color="#555555", lw=1.05, ls="--", zorder=1)
        ax.set_xlim(lo_v - 0.07 * sp, hi_v + 0.07 * sp)
        vals = np.r_[part.low, part.prediction, part.truth]
        lo_y, hi_y = float(vals.min()), float(vals.max())
        m_y = 0.09 * max(hi_y - lo_y, 1e-8)
        ax.set_ylim(lo_y - m_y, hi_y + m_y)
        red = 100.0 * (
            1.0
            - np.sqrt(np.mean((part.prediction - part.truth) ** 2))
            / np.sqrt(np.mean((part.low - part.truth) ** 2))
        )
        ax.text(
            0.04, 0.95, f"RMSE 降幅：{red:.1f}%\n（4 留出构型 × 5 工况）",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3),
        )
        ax.set_xlabel(r"高保真黏性 CFD 参考值 ($\mathrm{rad}^{-1}$)")
        ax.set_ylabel(r"气动模型预测值 ($\mathrm{rad}^{-1}$)")
        ax.set_title(title_s, loc="left", pad=6)

    ax = fig.add_subplot(gs[1, 2])
    base_med = [float(matrix.loc[m].median()) for m in B_MACHS]

    morph_csv = CH3_RESULTS_DIR / "holdout_4pt_aero_comparison.csv"
    morph_rows = list(csv.DictReader(morph_csv.open(encoding="utf-8-sig")))
    morph_med = []
    morph_imp = 0
    for m in B_MACHS:
        reds_m = []
        for coeff in COEFFICIENTS:
            sub = [r for r in morph_rows if abs(float(r["Mach"]) - m) < 1e-6 and r["coefficient"] == coeff]
            if not sub:
                continue
            rmse_l = math.sqrt(np.mean([(float(r["low_UK"]) - float(r["truth"])) ** 2 for r in sub]))
            rmse_h = math.sqrt(np.mean([(float(r["stage2_prediction"]) - float(r["truth"])) ** 2 for r in sub]))
            if rmse_h < rmse_l:
                morph_imp += 1
            reds_m.append(100.0 * (1.0 - rmse_h / max(rmse_l, 1e-15)))
        morph_med.append(float(np.median(reds_m)))

    xm = np.arange(len(B_MACHS))
    ax.bar(xm - 0.19, base_med, width=0.35, color=C_NAVY, alpha=0.88, label="机身外形库（102/105 项改善）")
    ax.bar(xm + 0.19, morph_med, width=0.35, color=C_TEAL, alpha=0.88, label=f"外翼 65 样本变构库（{morph_imp}/105 项改善）")
    for xi in range(len(B_MACHS)):
        ax.text(xm[xi] - 0.19, base_med[xi] + 0.8, f"{base_med[xi]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=C_NAVY)
        ax.text(xm[xi] + 0.19, morph_med[xi] + 0.8, f"{morph_med[xi]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=C_TEAL)
    ax.set_xticks(xm, [f"Ma {m:g}" for m in B_MACHS])
    ax.set_ylim(75, 104)
    ax.set_ylabel("21 项气动参数中位 RMSE 降幅 (%)")
    ax.set_title("(d) 两类几何空间严格留出验证中位误差降幅", loc="left", pad=6)
    ax.legend(loc="lower left", fontsize=7.4)

    handles = [
        Line2D([], [], marker="o", ls="", mfc="none", color=C_BLUE, ms=6, label="低保真工程气动方法"),
        Line2D([], [], marker="o", ls="", color=C_ORANGE, ms=6, label="多保真校正预测"),
        Line2D([], [], color="#555555", ls="--", lw=1.2, label="理想吻合线（$y=x$）"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.35, 0.015), ncol=3, frameon=False, fontsize=8.8)
    return export_figure(fig, out_dir, "fig_ch2_aeroval_multifidelity", dpi)


# =====================================================================
# 图 2-3 (fig3_nastran_12zone_and_caero)：参数化内部承力结构与十一升力面气动网格映射
# =====================================================================
def plot_fig_2_03(out_dir: Path, dpi: int) -> dict:
    base_bdf = RT_VAL_DIR / "baseline_structure" / "main_sol103.bdf"
    base_aero = RT_VAL_DIR / "baseline_structure" / "aero_model.bdf"
    c03_bdf = RT_VAL_DIR / "deformed_cases" / "C03_knee_tw_p20_sf_p40_hl_2500" / "main_sol103.bdf"
    c03_aero = RT_VAL_DIR / "deformed_cases" / "C03_knee_tw_p20_sf_p40_hl_2500" / "aero_model.bdf"

    geom_base = extract_internal_structure_geometry(base_bdf)
    aero_base = extract_caero_panels_by_component(base_aero)
    geom_c03 = extract_internal_structure_geometry(c03_bdf)
    aero_c03 = extract_caero_panels_by_component(c03_aero)

    fig = plt.figure(figsize=(13.6, 8.9))
    gs = fig.add_gridspec(
        2, 2, wspace=0.14, hspace=0.26,
        left=0.04, right=0.97, top=0.93, bottom=0.06,
    )

    ax = fig.add_subplot(gs[0, 0], projection="3d", proj_type="ortho")
    if len(geom_base["skin"]):
        ax.add_collection3d(Poly3DCollection(
            geom_base["skin"][::2], facecolors=(0.76, 0.81, 0.86, 0.10), edgecolors="none",
        ))
    for key, hex_c in [("fus_box", C_NAVY), ("wing_box", C_BLUE), ("tail_box", C_PURPLE)]:
        tris = geom_base[key]
        if len(tris):
            ax.add_collection3d(Poly3DCollection(
                tris, facecolors=_shade_triangles(tris, hex_c, alpha=0.88), edgecolors="none",
            ))
    lo = geom_base["skin"].reshape(-1, 3).min(axis=0)
    hi = geom_base["skin"].reshape(-1, 3).max(axis=0)
    ax.set(xlim=(lo[0] - 0.3, hi[0] + 0.3), ylim=(lo[1] - 0.3, hi[1] + 0.3), zlim=(lo[2] - 0.3, hi[2] + 0.3))
    ax.set_box_aspect(hi - lo, zoom=1.24)
    ax.view_init(elev=25, azim=-128)
    ax.set_axis_off()
    ax.set_title("(a) 全机内部主承力骨架（机身框盒、多梁多肋翼盒与尾翼骨架）", loc="left", pad=4)
    ax.legend(
        handles=[
            Patch(facecolor=C_NAVY, label="机身纵向盒段与横向主框"),
            Patch(facecolor=C_BLUE, label="内外翼多梁多肋承力翼盒"),
            Patch(facecolor=C_PURPLE, label="V 形尾翼与方向舵内部翼盒"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, -0.04), fontsize=7.6,
    )

    ax = fig.add_subplot(gs[0, 1], projection="3d", proj_type="ortho")
    skin_tail = geom_base["skin"][
        (geom_base["skin"][:, :, 0].mean(axis=1) > 25.0) & (geom_base["skin"][:, :, 1].mean(axis=1) > 1.2)
    ]
    tail_r = geom_base["tail_box"][geom_base["tail_box"][:, :, 1].mean(axis=1) > 0.0]
    beams_tail = geom_base["beams"][
        (geom_base["beams"][:, :, 0].mean(axis=1) > 25.2)
        & (geom_base["beams"][:, :, 1].mean(axis=1) > 1.6)
        & (geom_base["beams"][:, :, 2].mean(axis=1) > 0.6)
    ]
    ax.add_collection3d(Poly3DCollection(
        skin_tail, facecolors=(0.72, 0.78, 0.84, 0.16), edgecolors=(0.3, 0.35, 0.4, 0.12), linewidths=0.18,
    ))
    ax.add_collection3d(Poly3DCollection(
        tail_r, facecolors=_shade_triangles(tail_r, C_PURPLE, alpha=0.90),
        edgecolors=(0.15, 0.1, 0.25, 0.25), linewidths=0.2,
    ))
    if len(beams_tail):
        ax.add_collection3d(Line3DCollection(beams_tail, colors=C_ORANGE, linewidths=0.9, alpha=0.92))
    z_pts = skin_tail.reshape(-1, 3)
    zhi = z_pts.max(axis=0)
    ax.set(xlim=(25.4, zhi[0] + 0.1), ylim=(1.6, zhi[1] + 0.1), zlim=(0.8, zhi[2] + 0.1))
    ax.set_box_aspect(np.array([zhi[0] - 25.4, zhi[1] - 1.6, zhi[2] - 0.8]), zoom=1.22)
    ax.view_init(elev=23, azim=-58)
    ax.set_axis_off()
    ax.set_title("(b) 尾翼与方向舵内部梁肋及 160 mm 根部开槽退避结构细节", loc="left", pad=4)
    ax.legend(
        handles=[
            Patch(facecolor=C_PURPLE, label="尾翼与方向舵内部梁腹板/翼肋"),
            Line2D([], [], color=C_ORANGE, lw=1.4, label="长桁与加强缘条（一维梁单元）"),
            Patch(facecolor=(0.72, 0.78, 0.84, 0.35), edgecolor="#666666", label="闭合外蒙皮包络（零超限）"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, -0.04), fontsize=7.6,
    )

    comp_palette = {
        "l_wing": ("#93b5d9", "#2b6cb0"), "r_wing": ("#93b5d9", "#2b6cb0"),
        "l_m_wing": ("#f0b27a", "#d96b27"), "r_m_wing": ("#f0b27a", "#d96b27"),
        "l_tail": ("#b8b0e8", "#6c5ce7"), "r_tail": ("#b8b0e8", "#6c5ce7"),
        "elev": ("#d98cb3", "#9b2c5c"),
        "l_aileron": ("#7fd1bd", "#1f8a70"), "r_aileron": ("#7fd1bd", "#1f8a70"),
        "l_rudder": ("#f3cf7a", "#c07a10"), "r_rudder": ("#f3cf7a", "#c07a10"),
    }
    all_pts = np.vstack([
        geom_base["skin"].reshape(-1, 3),
        geom_c03["skin"].reshape(-1, 3),
    ])
    glo, ghi = all_pts.min(axis=0), all_pts.max(axis=0)

    for col_i, (g_i, a_i, title_i) in enumerate([
        (geom_base, aero_base, r"(c) 基准构型（$\Lambda_{o,0}=57.17^\circ$）十一升力面气动网格与翼盒耦合"),
        (geom_c03, aero_c03, r"(d) 极端复合变形 C03（$\Gamma=+40^\circ,\theta_t=+20^\circ,\Lambda_o=68.90^\circ$）随动映射"),
    ]):
        ax = fig.add_subplot(gs[1, col_i], projection="3d", proj_type="ortho")
        for key in ("wing_box", "tail_box"):
            if len(g_i[key]):
                ax.add_collection3d(Poly3DCollection(
                    g_i[key], facecolors=(0.20, 0.28, 0.36, 0.50), edgecolors="none",
                ))
        for comp, quads in a_i.items():
            fc_hex, ec_hex = comp_palette.get(comp, ("#cbd5e1", "#475569"))
            fc_rgba = (*matplotlib.colors.to_rgb(fc_hex), 0.44)
            ec_rgba = (*matplotlib.colors.to_rgb(ec_hex), 0.78)
            ax.add_collection3d(Poly3DCollection(quads, facecolors=fc_rgba, edgecolors=ec_rgba, linewidths=0.35))
        ax.set(xlim=(9.2, ghi[0] + 0.3), ylim=(glo[1] - 0.3, ghi[1] + 0.3), zlim=(glo[2] - 0.3, ghi[2] + 0.3))
        ax.set_box_aspect(np.array([ghi[0] - 9.2 + 0.3, ghi[1] - glo[1] + 0.6, ghi[2] - glo[2] + 0.6]), zoom=1.24)
        ax.view_init(elev=27, azim=-126)
        ax.set_axis_off()
        ax.set_title(title_i, loc="left", pad=4)
        if col_i == 0:
            ax.legend(
                handles=[
                    Patch(facecolor="#93b5d9", edgecolor="#2b6cb0", label="内翼升力面"),
                    Patch(facecolor="#f0b27a", edgecolor="#d96b27", label="变构外翼升力面"),
                    Patch(facecolor="#b8b0e8", edgecolor="#6c5ce7", label="固定 V 尾升力面"),
                    Patch(facecolor="#d98cb3", edgecolor="#9b2c5c", label="升降舵控制面"),
                    Patch(facecolor="#7fd1bd", edgecolor="#1f8a70", label="副翼控制面"),
                    Patch(facecolor="#f3cf7a", edgecolor="#c07a10", label="方向舵控制面"),
                ],
                loc="lower left", bbox_to_anchor=(-0.02, -0.06), ncol=3, fontsize=7.3,
            )

    return export_figure(fig, out_dir, "fig3_nastran_12zone_and_caero", dpi)


# =====================================================================
# 图 2-4 (fig2_extreme_corners_and_accuracy)：外翼展向分布、剖面保形、映射精度与模态验证
# =====================================================================
def plot_fig_2_04(out_dir: Path, dpi: int) -> dict:
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import wingtip_section

    msh_path = FFD_BASE_DIR / "MA37B_Base_New_RudderTwist.msh"
    vol_path = FFD_BASE_DIR / "MA37B_Base_New_RudderTwist.vol"
    base_msh = read_native_msh(str(msh_path))
    xyz0 = base_msh.xyz
    conn = base_msh.connectivity

    _, _, map_tw_p20 = parse_vol_cages_and_map(vol_path, {"L_m_wing_TW_deg": 20.0, "R_m_wing_TW_deg": 20.0})
    _, _, map_tw_m20 = parse_vol_cages_and_map(vol_path, {"L_m_wing_TW_deg": -20.0, "R_m_wing_TW_deg": -20.0})
    xyz_p20 = map_tw_p20.apply(xyz0)
    xyz_m20 = map_tw_m20.apply(xyz0)

    stations = np.linspace(5.05, 7.38, 14)
    etas_meas, twist_ratio_meas = [], []
    for y_st in stations:
        sec0 = wingtip_section(xyz0, conn, float(y_st))
        sec1 = wingtip_section(xyz_p20, conn, float(y_st))
        i_le0, i_te0 = int(np.argmin(sec0[:, 0])), int(np.argmax(sec0[:, 0]))
        i_le1, i_te1 = int(np.argmin(sec1[:, 0])), int(np.argmax(sec1[:, 0]))
        ang0 = math.degrees(math.atan2(sec0[i_te0, 1] - sec0[i_le0, 1], sec0[i_te0, 0] - sec0[i_le0, 0]))
        ang1 = math.degrees(math.atan2(sec1[i_te1, 1] - sec1[i_le1, 1], sec1[i_te1, 0] - sec1[i_le1, 0]))
        eta_val = (y_st - 4.9998) / (7.50125 - 4.9998)
        etas_meas.append(eta_val)
        twist_ratio_meas.append(abs(ang1 - ang0) / 20.0)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.subplots_adjust(left=0.072, right=0.955, top=0.925, bottom=0.095, wspace=0.26, hspace=0.38)

    ax = axes[0, 0]
    eta_grid = np.linspace(0.0, 1.0, 200)
    ax.plot(eta_grid, eta_grid ** 2, "-", color=C_RED, lw=2.0, label=r"二次 B 样条理论扭转衰减 $\eta^2$")
    ax.scatter(etas_meas, twist_ratio_meas, s=30, color=C_NAVY, zorder=5, label=r"纯扭转算例 C01 截面实测 $\theta(\eta)/\theta_{\mathrm{tip}}$")
    ax.plot(eta_grid, eta_grid, "--", color=C_BLUE, lw=1.6, label=r"线性后掠平动分布 $\Delta x(\eta)/s=\eta$（对应 $\Lambda_o$）")
    ax.axhline(0.25, color=C_GRAY, ls=":", lw=0.9)
    ax.axvline(0.50, color=C_GRAY, ls=":", lw=0.9)
    ax.text(0.52, 0.21, r"中展 $\eta=0.5$：扭转降至 $25\%$", fontsize=7.8, color=C_NAVY)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel(r"外翼归一化展向材料坐标 $\eta$")
    ax.set_ylabel("归一化变形响应幅值")
    ax.set_title("(a) 外翼二次扭转衰减与线性后掠展向分布律核验", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[0, 1]
    st_tip = 7.18
    for xyz_case, col_c, ls_c, lbl_c in [
        (xyz0, C_GRAY, "--", r"参考零位（$\theta_t=0^\circ$）"),
        (xyz_p20, C_RED, "-", r"正极限扭转 C01（$\theta_t=+20^\circ$）"),
        (xyz_m20, C_TEAL, "-.", r"负极限扭转 C02（$\theta_t=-20^\circ$）"),
    ]:
        sec = wingtip_section(xyz_case, conn, st_tip)
        ax.plot(sec[:, 0], sec[:, 1], color=col_c, ls=ls_c, lw=1.65, label=lbl_c)
    ax.text(
        0.04, 0.94,
        "翼尖弦长相对变化：$-0.009\\%$\n近折角区（$Y\\in[5.0,5.3]\\ \\mathrm{m}$）\n最大过渡竖向位移：$6.81\\ \\mathrm{mm}$（$1.2\\%$）",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
        bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.5),
    )
    ax.set_aspect("equal", adjustable="box")
    sec_all = np.vstack([wingtip_section(x, conn, st_tip) for x in (xyz0, xyz_p20, xyz_m20)])
    ax.set_xlim(sec_all[:, 0].min() - 0.15, sec_all[:, 0].max() + 0.15)
    ax.set_ylim(sec_all[:, 1].min() - 0.25, sec_all[:, 1].max() + 0.95)
    ax.set_xlabel("结构轴系纵向坐标 $X$ (m)")
    ax.set_ylabel("垂向坐标 $Z$ (m)")
    ax.set_title(rf"(b) 极限扭转下翼尖剖面保形性核验（$Y={st_tip:.2f}\ \mathrm{{m}}$）", loc="left", pad=6)
    ax.legend(loc="lower right", fontsize=7.6)

    ax = axes[1, 0]
    case_names = ["C01", "C02", "C03", "C04", "C05", "C06", "C07", "C08"]
    surf_err_m = [2.80e-8, 2.80e-8, 1.06e-7, 1.06e-7, 1.06e-7, 1.06e-7, 6.99e-9, 1.06e-7]
    det_j_min = [0.9698, 0.9698, 0.6498, 0.6498, 0.1373, 0.3567, 1.0000, 0.6498]
    xc = np.arange(len(case_names))
    b1 = ax.bar(xc - 0.18, np.array(surf_err_m) * 1e7, width=0.35, color=C_BLUE, alpha=0.88,
                label=r"表面最大节点误差（$\times 10^{-7}\ \mathrm{m}$）")
    ax.set_ylabel(r"表面节点复现误差 ($\times 10^{-7}\ \mathrm{m}$)", color=C_BLUE)
    ax.set_ylim(0.0, 1.45)
    ax.set_xticks(xc, case_names)
    ax.set_xlabel("八组离散极限变形与偏舵验证算例")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(xc + 0.08, det_j_min, "o-", color=C_ORANGE, lw=1.7, ms=5.5,
                  label=r"最小雅可比行列式 $\det\boldsymbol{F}_{m,\min}$")
    ax2.axhline(0.0, color=C_RED, ls=":", lw=1.0)
    ax2.set_ylabel(r"最小雅可比行列式 $\det\boldsymbol{F}_{m,\min}$", color=C_ORANGE)
    ax2.set_ylim(0.0, 1.18)
    ax.set_title("(c) 八组极限变形算例材料映射精度与双射正定性检验", loc="left", pad=6)
    ax.legend(handles=[b1, l2[0]], loc="upper right", fontsize=7.4)

    ax = axes[1, 1]
    modal_csv = RT_VAL_DIR / "results_analysis" / "native_modal_comparison.csv"
    modal_rows = list(csv.DictReader(modal_csv.open(encoding="utf-8-sig")))
    f_map = {}
    for r in modal_rows:
        idx = int(r["elastic_index"])
        if 1 <= idx <= 6:
            f_map.setdefault(r["case"], {})[idx] = float(r["frequency_hz"])
    m_idx = np.arange(1, 7)
    ax.bar(m_idx - 0.25, [f_map["baseline_structure"][i] for i in m_idx], width=0.24, color=C_NAVY, alpha=0.88,
           label=r"参考构型（$\Lambda_{o,0}=57.17^\circ$）")
    ax.bar(m_idx, [f_map["C01_pure_tw_p20"][i] for i in m_idx], width=0.24, color=C_BLUE, alpha=0.88,
           label=r"纯扭转 C01（$\theta_t=+20^\circ$）")
    ax.bar(m_idx + 0.25, [f_map["C03_knee_tw_p20_sf_p40_hl_2500"][i] for i in m_idx], width=0.24, color=C_ORANGE, alpha=0.88,
           label=r"复合极限 C03（$\Gamma=+40^\circ,\Lambda_o=68.90^\circ$）")
    ax.text(
        0.04, 0.94,
        "三构型总质量严格守恒：$31634.44\\ \\mathrm{kg}$\n单单元质量最大相对偏差：$5.11\\times 10^{-15}$\n6 阶刚体频率上限：$\\leq 2.87\\times 10^{-4}\\ \\mathrm{Hz}$",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.2),
    )
    ax.set_xticks(m_idx, [f"$f_{i}$" for i in m_idx])
    ax.set_ylim(0, 26.5)
    ax.set_xlabel("自由—自由弹性模态阶次")
    ax.set_ylabel("弹性固有频率 (Hz)")
    ax.set_title("(d) 锁定硬件质量守恒映射下前六阶自由弹性模态频率", loc="left", pad=6)
    ax.legend(loc="lower right", fontsize=7.3)

    return export_figure(fig, out_dir, "fig2_extreme_corners_and_accuracy", dpi)


# =====================================================================
# 图 2-5 (fig_ch2_aeroelastic_verification)：对称模态、静气弹 SOL 144、载荷锚定与 MS-RFA 验证
# =====================================================================
def plot_fig_2_05(out_dir: Path, dpi: int) -> dict:
    step3_path = CH4_V2_DIR / "step3_baseline_verify" / "step3_v2_verification_summary.json"
    step3 = json.loads(step3_path.read_text(encoding="utf-8-sig"))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.7))
    fig.subplots_adjust(left=0.070, right=0.972, top=0.925, bottom=0.090, wspace=0.25, hspace=0.38)

    ax = axes[0, 0]
    modes = step3["mode_symmetry_audit_ref"]["modes"]
    m_ids = np.array([int(m["elastic_mode"]) for m in modes])
    freqs = np.array([float(m["freq_hz"]) for m in modes])
    cls = [m["classification"] for m in modes]
    colors_m = [C_BLUE if c == "S" else C_ORANGE for c in cls]
    ax.bar(m_ids, freqs, color=colors_m, alpha=0.88, width=0.64)
    for mi, fi, ci in zip(m_ids, freqs, cls):
        ax.text(mi, fi + 0.55, f"{ci}\n{fi:.1f}", ha="center", va="bottom", fontsize=6.6,
                color=C_NAVY if ci == "S" else "#9c4221")
    ax.set_xticks(m_ids, [f"{i}" for i in m_ids])
    ax.set_ylim(0, 45.5)
    ax.set_xlabel("对称化基准结构弹性模态阶次")
    ax.set_ylabel("弹性固有频率 (Hz)")
    ax.set_title("(a) 镜像对称有限元模型前 12 阶弹性模态对称性核验（6S / 6A / 0 混叠）", loc="left", pad=6)
    ax.legend(
        handles=[
            Patch(facecolor=C_BLUE, label="对称弹性模态 S（镜像内积 $+1.000$）"),
            Patch(facecolor=C_ORANGE, label="反对称弹性模态 A（镜像内积 $-1.000$）"),
        ],
        loc="upper left", fontsize=7.6,
    )

    ax = axes[0, 1]
    fcs = ["Ma0p6", "Ma1p4", "Ma4p0"]
    mlbls = ["Ma 0.6", "Ma 1.4", "Ma 4"]
    sol_v = step3["native_sol144_verification"]
    grid_v = step3["grid_independence_sub3_vs_sub4"]
    w_sol = [float(sol_v[k]["alpha5_w_tip_sol144_mm"]) for k in fcs]
    w_mod = [float(sol_v[k]["alpha5_w_tip_modal_mm"]) for k in fcs]
    err_pct = [float(sol_v[k]["alpha5_w_tip_rel_diff_pct"]) for k in fcs]
    g_pct = [float(grid_v[k]["w_tip_a5_rel_diff_pct"]) for k in fcs]
    x3 = np.arange(3)
    ax.bar(x3 - 0.19, w_sol, width=0.34, color=C_NAVY, alpha=0.88, label="全阶静气弹解（SOL 144）")
    ax.bar(x3 + 0.19, w_mod, width=0.34, color=C_TEAL, alpha=0.88, label="24 阶模态静气弹降阶解")
    for i in range(3):
        ax.text(
            x3[i], max(w_sol[i], w_mod[i]) + 0.65,
            f"降阶偏差 {err_pct[i]:.2f}%\n网格加密差 {g_pct[i]:.2f}%",
            ha="center", va="bottom", fontsize=7.1, color="#1f2933",
        )
    ax.set_xticks(x3, mlbls)
    ax.set_ylim(0, 32.5)
    ax.set_xlabel("代表马赫数工况（$\\Delta\\alpha=5^\\circ$）")
    ax.set_ylabel(r"翼尖竖向静弹性挠度 $w_{\mathrm{tip}}$ (mm)")
    ax.set_title("(b) 24 阶模态静气弹算子与全阶 SOL 144 及网格加密（2058/3342 格）核对", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.6)

    ax = axes[1, 0]
    ls_chk = step3["fluent_1g_lift_share_cross_check"]
    fc5 = ["Ma0p6", "Ma1p4", "Ma4p0", "Ma8p0", "Ma12p0"]
    f1g = [100.0 * float(ls_chk[k]["fluent_1g_lifting_surface_fz_fraction"]) for k in fc5]
    f25g = [100.0 * float(ls_chk[k]["ch4_v2_2p5g_surface_fz_fraction"]) for k in fc5]
    x5 = np.arange(5)
    ax.plot(x5, f1g, "o-", color=C_BLUE, lw=1.85, ms=5.8, label=r"高保真黏性流场 $1g$ 十二分区壁面力积分份额")
    ax.plot(x5, f25g, "s--", color=C_RED, lw=1.85, ms=5.6, label=r"分区干扰/活塞标定后 $2.5n_z$ 机动载荷升力面份额")
    for xi in range(5):
        ax.text(xi, f1g[xi] + 1.8, f"{f1g[xi]:.1f}%", ha="center", va="bottom", fontsize=7.2, color=C_BLUE)
        ax.text(xi, f25g[xi] - 3.6, f"{f25g[xi]:.1f}%", ha="center", va="top", fontsize=7.2, color=C_RED)
    ax.set_xticks(x5, [f"Ma {m:g}" for m in MACHS])
    ax.set_ylim(38, 86)
    ax.set_xlabel("代表马赫数工况")
    ax.set_ylabel("十一个升力面法向力占全机法向合力比例 (%)")
    ax.set_title(r"(c) 跨速域升力面载荷份额高保真锚定与 $2.5n_z$ 物理化机动载荷一致性", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.5)

    ax = axes[1, 1]
    q_hh = [0.437, 0.367, 0.031, 1.5e-14, 1.6e-14]
    q_hd = [0.769, 0.538, 0.028, 1.5e-14, 1.1e-14]
    q_hg = [0.729, 0.996, 0.401, 3.2e-8, 1.4e-9]
    ax.bar(x5 - 0.24, q_hh, width=0.23, color=C_NAVY, alpha=0.88, label=r"结构运动块 $\boldsymbol{Q}_{hh}$ 盲检 RMS")
    ax.bar(x5, q_hd, width=0.23, color=C_BLUE, alpha=0.88, label=r"三舵输入块 $\boldsymbol{Q}_{h\delta}$ 盲检 RMS")
    ax.bar(x5 + 0.24, q_hg, width=0.23, color=C_ORANGE, alpha=0.88, label=r"因果阵风列 $\boldsymbol{Q}_{hg}$ 盲检 RMS")
    ax.axhline(1.0, color=C_RED, ls="--", lw=1.2, label="1.0% 最终盲检验收上限")
    ax.text(
        0.43, 0.78,
        "精细网格（8820 vs 12005 格）\n广义力最大差 $\\leq 3.561\\%$\n180 支特征根 $\\mathrm{MAC}_{\\min}=0.9979$",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.2),
    )
    ax.set_xticks(x5, [f"Ma {m:g}" for m in MACHS])
    ax.set_ylim(0, 1.22)
    ax.set_xlabel("代表马赫数工况（15 组完整非定常数据集）")
    ax.set_ylabel("4 盲检频点最大相对均方根误差 (%)")
    ax.set_title("(d) 解耦因果 MS-RFA 降阶模型独立盲检精度与特征根复核", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.2)

    return export_figure(fig, out_dir, "fig_ch2_aeroelastic_verification", dpi)


# =====================================================================
# 图 2-6 (fig_ch2_surrogate_verification)：65 构型正定惯量代理与 120 样本 7D 柔度静气弹代理验证
# =====================================================================
def plot_fig_2_06(out_dir: Path, dpi: int) -> dict:
    mass_csv = CH3_RESULTS_DIR / "mass_geometry_loocv.csv"
    mass_rows = {r["quantity"]: r for r in csv.DictReader(mass_csv.open(encoding="utf-8-sig"))}

    val_json = json.loads(
        (CH4_V2_DIR / "step5_doe_7d" / "ch4_surrogate_validation.json").read_text(encoding="utf-8-sig")
    )
    npz = np.load(CH4_V2_DIR / "step5_doe_7d" / "ch4_static_surrogate.npz", allow_pickle=False)
    labels = [str(x) for x in npz["target_labels"]]
    Y_ho, Y_pr = npz["Y_ho"], npz["Y_ho_pred"]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.subplots_adjust(left=0.074, right=0.972, top=0.925, bottom=0.090, wspace=0.26, hspace=0.38)

    ax = axes[0, 0]
    q_items = [
        ("cg_x_m", r"$x_s$"),
        ("cg_z_m", r"$z_s$"),
        ("Ixx", r"$I_{xx}$"),
        ("Iyy", r"$I_{yy}$"),
        ("Izz", r"$I_{zz}$"),
        ("Ixz", r"$I_{xz}$"),
        ("sref", r"$S$"),
        ("cref", r"$\bar{c}$"),
        ("bref", r"$b$"),
    ]
    q_vals = [max(float(mass_rows[k]["LOO_RMSE_normalized_by_max_abs"]), 1e-11) for k, _ in q_items]
    xq = np.arange(len(q_items))
    ax.bar(xq, q_vals, color=C_NAVY, alpha=0.88, width=0.58)
    ax.set_yscale("log")
    ax.axhline(1e-3, color=C_RED, ls="--", lw=1.1, label=r"$10^{-3}$ 相对误差参考线")
    ax.set_xticks(xq, [lbl for _, lbl in q_items], fontsize=9.0)
    ax.set_ylim(5e-11, 8e-3)
    log_exps = [-10, -8, -6, -4]
    ax.set_yticks([10.0 ** e for e in log_exps], [rf"$10^{{{e}}}$" for e in log_exps])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("最大值归一化留一均方根误差")
    ax.set_title("(a) 65 构型对数 Cholesky 正定惯量与参考尺度代理留一精度", loc="left", pad=6)
    ax.legend(loc="upper right", fontsize=7.8)

    ax = axes[0, 1]
    specs_b = [
        ("Ma1p4_sigma_wi_mpa", C_BLUE, "o", r"Ma 1.4 内翼蒙皮 $\sigma_{\mathrm{wi}}$"),
        ("Ma1p4_sigma_wr_mpa", C_RED, "^", r"Ma 1.4 翼盒腹/肋 $\sigma_{\mathrm{wr}}$"),
        ("Ma4p0_sigma_wi_mpa", C_TEAL, "s", r"Ma 4 内翼蒙皮 $\sigma_{\mathrm{wi}}$"),
        ("Ma8p0_sigma_wr_mpa", C_ORANGE, "D", r"Ma 8 翼盒腹/肋 $\sigma_{\mathrm{wr}}$"),
        ("Ma12p0_sigma_wo_mpa", C_PURPLE, "v", r"Ma 12 外翼蒙皮 $\sigma_{\mathrm{wo}}$"),
    ]
    all_s = []
    for key, col_c, mk, lbl in specs_b:
        idx = labels.index(key)
        ax.scatter(Y_ho[:, idx], Y_pr[:, idx], s=36, color=col_c, marker=mk, alpha=0.88,
                   edgecolors="white", lw=0.4, label=lbl)
        all_s.extend([Y_ho[:, idx], Y_pr[:, idx]])
    all_s_arr = np.concatenate(all_s)
    lo_s, hi_s = max(0.0, float(all_s_arr.min()) * 0.90), float(all_s_arr.max()) * 1.06
    ax.plot([lo_s, hi_s], [lo_s, hi_s], "k--", lw=1.1, label="理想吻合线")
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylim(lo_s, hi_s)
    ax.set_xlabel(r"有限元实算 $2.5n_z$ 面积加权应力 $\sigma_{p99.5}$ (MPa)")
    ax.set_ylabel(r"7 维物理柔度代理预测 $\sigma_{p99.5}$ (MPa)")
    ax.set_title("(b) 20 组未知外形双盲留出：跨速域机动应力预测吻合度", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.3)

    ax = axes[1, 0]
    w_all = []
    for fc_n, col_c, mk, ml in [
        ("Ma0p6", C_NAVY, "v", "Ma 0.6"),
        ("Ma1p4", C_BLUE, "o", "Ma 1.4"),
        ("Ma4p0", C_TEAL, "s", "Ma 4"),
        ("Ma8p0", C_ORANGE, "^", "Ma 8"),
        ("Ma12p0", C_RED, "D", "Ma 12"),
    ]:
        idx_w = labels.index(f"{fc_n}_w_tip_per_alpha")
        ax.scatter(1000.0 * Y_ho[:, idx_w], 1000.0 * Y_pr[:, idx_w], s=36, color=col_c, marker=mk,
                   alpha=0.88, edgecolors="white", lw=0.4, label=ml)
        w_all.append(1000.0 * Y_ho[:, idx_w])
    hi_w = float(np.max(np.concatenate(w_all))) * 1.08
    ax.plot([0, hi_w], [0, hi_w], "k--", lw=1.1, label="理想吻合线")
    ax.set_xlim(0, hi_w)
    ax.set_ylim(0, hi_w)
    ax.set_xlabel(r"降阶算子实算翼尖静挠度斜率 $\partial w_{\mathrm{tip}}/\partial\alpha$ (mm/rad)")
    ax.set_ylabel(r"7 维物理柔度代理预测 $\partial w_{\mathrm{tip}}/\partial\alpha$ (mm/rad)")
    ax.set_title("(c) 20 组未知外形双盲留出：跨速域翼尖静挠度灵敏度", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)

    ax = axes[1, 1]
    km = val_json["key_metrics"]
    k_keys = [
        "dCm_alpha", "dCm_de", "dCl_da", "eta_dr",
        "w_tip_per_alpha", "twist_per_alpha",
        "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa",
    ]
    k_disp = [
        r"$\Delta C_{m\alpha}$", r"$\Delta C_{m\delta_e}$", r"$\Delta C_{l\delta_a}$", r"$\chi_r$",
        r"$w_{\mathrm{tip}}/\alpha$", r"$\Delta\theta_{\mathrm{el}}/\alpha$",
        r"$\sigma_{\mathrm{wi}}$", r"$\sigma_{\mathrm{wo}}$", r"$\sigma_{\mathrm{tail}}$", r"$\sigma_{\mathrm{wr}}$",
    ]
    r2_loo = [float(km[k]["mean_loocv_R2"]) for k in k_keys]
    r2_ho = [float(km[k]["mean_holdout_R2"]) for k in k_keys]
    xk = np.arange(len(k_keys))
    ax.bar(xk - 0.19, r2_loo, width=0.36, color=C_BLUE, alpha=0.88, label=r"100 训练样本 $Q^2_{\mathrm{LOOCV}}$")
    ax.bar(xk + 0.19, r2_ho, width=0.36, color=C_TEAL, alpha=0.88, label=r"20 双盲留出样本 $R^2$")
    ax.axhline(0.95, color=C_GRAY, ls=":", lw=1.1, label="0.95 参考线")
    ax.text(
        0.03, 0.23,
        f"全量响应中位 $Q^2_{{\\mathrm{{LOOCV}}}} = {val_json['overall_median_loocv_R2']:.4f}$\n"
        f"20 双盲样本中位 $R^2 = {val_json['overall_median_holdout_R2']:.4f}$（NRMSE ${val_json['overall_median_holdout_NRMSE_pct']:.2f}\\%$）",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
        bbox=dict(facecolor="white", edgecolor="#d0d7de", alpha=0.92, pad=3.2),
    )
    ax.set_xticks(xk, k_disp, fontsize=8.3)
    ax.set_ylim(0.80, 1.05)
    ax.set_ylabel("决定系数")
    ax.set_title("(d) 120 样本 7 维柔度坐标 RBF 代理分类泛化决定系数", loc="left", pad=6)
    ax.legend(ncol=3, loc="upper center", fontsize=7.3)

    return export_figure(fig, out_dir, "fig_ch2_surrogate_verification", dpi)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT / "ch2_cn")
    parser.add_argument("--sync-thesis", action="store_true", default=True,
                        help="同步将 300 DPI PNG 写入大论文 Figures/ch2 目录")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--only", nargs="*", default=None, help="仅生成指定图号，如 2-01 2-05")
    args = parser.parse_args(argv)

    configure_thesis_cn_style()
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import (
        fit_kinematic_mesh_model,
        load_meshes,
    )
    from DOE_Calcu_process.run_ma37b_rt_base_fixed_opt import DEFAULT_RESULTS, load_results as load_base

    print("[Ch2 CN] Loading native data (read-only)...", flush=True)
    need_kin = (not args.only) or ("2-01" in args.only)
    need_base = (not args.only) or ("2-02" in args.only)
    kin_model = None
    if need_kin:
        params, meshes = load_meshes()
        kin_model = fit_kinematic_mesh_model(params, meshes)
    base_data = load_base(DEFAULT_RESULTS) if need_base else None

    tasks = [
        ("2-01", lambda: plot_fig_2_01(args.out_dir, kin_model, args.dpi)),
        ("2-02", lambda: plot_fig_2_02(args.out_dir, base_data, args.dpi)),
        ("2-03", lambda: plot_fig_2_03(args.out_dir, args.dpi)),
        ("2-04", lambda: plot_fig_2_04(args.out_dir, args.dpi)),
        ("2-05", lambda: plot_fig_2_05(args.out_dir, args.dpi)),
        ("2-06", lambda: plot_fig_2_06(args.out_dir, args.dpi)),
    ]

    results = []
    for name, fn in tasks:
        if args.only and name not in args.only:
            continue
        info = fn()
        if args.sync_thesis:
            THESIS_CH2_FIG_DIR.mkdir(parents=True, exist_ok=True)
            src_png = args.out_dir / f"{info['stem']}.png"
            dst_png = THESIS_CH2_FIG_DIR / f"{info['stem']}.png"
            shutil.copy2(src_png, dst_png)
        print(f"  [OK] Fig {name}: {info['stem']} (PNG {info['png_kb']} KB, PDF {info['pdf_kb']} KB)", flush=True)
        results.append(info)

    print(f"[Ch2 CN] Completed {len(results)} figures -> {args.out_dir} (synced to {THESIS_CH2_FIG_DIR})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
