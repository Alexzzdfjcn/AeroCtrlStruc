#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""MA37B_RT 原生几何绘图（12 区，节点与面片数从网格读取）。

无交互菜单。python -m Nastran.ch4_plot_geometry [参数]。
均为可选、单值参数，无别名，重复选项按 argparse 取最后一个值：
  --handoff-json PATH 默认 CH4_RESULTS_DIR/ch4_to_ch5_rt_handoff.json；
                      仅默认文件缺失时回退同目录 chapter4_adopted_static_strategies.json。
  --backsub-dir PATH  默认 CH4_OUTPUT_ROOT/step8_backsubstitution；读取 6 个
                      sculptor_geom/<构型>.msh，基准另由 --baseline-msh 提供。
  --baseline-msh PATH 默认 ch4_config.BASE_KNEE_MSH，RT 12 区基准。
  --output-dir PATH   默认 ch4_config.CH4_RESULTS_DIR；重写两张 PNG 和统计 JSON，
                      幂等补充既有文件说明，不移动或归档输入。
  --dpi INT           默认 300，正整数，不接受布尔值。
路径均可为绝对路径；自定义相对路径相对调用进程 cwd，无环境变量覆盖。
所有参数可组合。前置条件：交接 JSON 与同拓扑原生网格完整。
不调用外部求解器，不重建几何。退出码 0=完成，2=CLI 参数错误，
1=缺文件/拓扑不匹配/无效 DPI/严格布局 QA 失败。无重试、恢复或工况筛选参数。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from Nastran.ch4_config import BASE_KNEE_MSH, CH4_OUTPUT_ROOT, CH4_RESULTS_DIR
from project_io.cbaero_fem_reader import read_native_msh

DEFAULT_HANDOFF_JSON = CH4_RESULTS_DIR / "ch4_to_ch5_rt_handoff.json"
DEFAULT_BACKSUB_DIR = CH4_OUTPUT_ROOT / "step8_backsubstitution"
FIGURE_3D = "fig_ch4_morph_geometry_3d_gallery.png"
FIGURE_2D = "fig_ch4_morph_geometry_three_view_overlay.png"
SUMMARY_JSON = "ch4_morph_geometry_summary.json"

# 与第 3 章外形对比图严格统一的学术低饱和调色板
PALETTE = {
    "M00_ref": "#4a5560",
    "PF_knee": "#163a59",
    "Ma0.6": "#1f5c87",
    "Ma1.4": "#247a5e",
    "Ma4": "#c46a2d",
    "Ma8": "#744b96",
    "Ma12": "#b03a48",
}

MACH_TO_FOLDER = {
    0.6: "PM_S_star_Ma0p6",
    1.4: "PM_S_star_Ma1p4",
    4.0: "PM_S_star_Ma4p0",
    8.0: "PM_S_star_Ma8p0",
    12.0: "PM_S_star_Ma12p0",
}


def extract_ch4_configs_and_meshes(
    handoff: dict[str, Any],
    backsub_dir: Path,
    baseline_msh: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], Any]:
    """加载第 4 章采用构型元数据与对应原生 Sculptor 3.8 表面网格并核验拓扑严格一致。"""
    strats = handoff["strategies"]
    pf = strats["P_F_S_star_knee"]
    pm = strats["P_M_S_star_knee"]
    pf_xm = pf["per_mach"][0]["x_m"]

    configs: list[dict[str, Any]] = [
        {
            "key": "M00_ref",
            "short_label": r"Baseline $\mathrm{M00}_{\mathrm{ref}}$",
            "panel_title": r"Baseline $\mathrm{M00}_{\mathrm{ref}}$",
            "params": [0.0, 0.0, 0.0],
            "msh_path": baseline_msh,
            "color": PALETTE["M00_ref"],
            "linestyle": "--",
            "linewidth": 1.25,
            "metrics": {},
        },
        {
            "key": "PF_knee",
            "short_label": r"$P_F^{S*}$ (Fixed Knee)",
            "panel_title": r"(a) $P_F^{S*}$ (Fixed 5-Ma Knee)",
            "params": [float(pf_xm["m_wing_SF_deg"]), float(pf_xm["m_wing_TW_deg"]), float(pf_xm["m_wing_HL"])],
            "msh_path": backsub_dir / "PF_S_star" / "sculptor_geom" / "PF_S_star.msh",
            "color": PALETTE["PF_knee"],
            "linestyle": "-.",
            "linewidth": 1.35,
            "metrics": {
                "K_A": float(pf["native_K_A"]),
                "J_S": float(pf["native_J_S"]),
                "J_C": float(pf["native_J_C"]),
            },
        },
    ]

    for tag, row in zip(("(b)", "(c)", "(d)", "(e)", "(f)"), pm["per_mach"]):
        ma = float(row["Mach"])
        ma_str = f"{ma:g}"
        xm = row["x_m"]
        folder = MACH_TO_FOLDER[ma]
        configs.append(
            {
                "key": f"Ma{ma_str}",
                "short_label": rf"$P_M^{{S*}}$ Ma {ma_str}",
                "panel_title": rf"{tag} $P_M^{{S*}}$ — Ma {ma_str}",
                "params": [float(xm["m_wing_SF_deg"]), float(xm["m_wing_TW_deg"]), float(xm["m_wing_HL"])],
                "msh_path": backsub_dir / folder / "sculptor_geom" / f"{folder}.msh",
                "color": PALETTE[f"Ma{ma_str}"],
                "linestyle": "-",
                "linewidth": 1.45,
                "metrics": {
                    "Mach": ma,
                    "LD": float(row["native_LD"]),
                    "trim_elevator_deg": float(row["native_trim_elevator_deg"]),
                    "w_tip_mm": float(row["native_w_tip_mm"]),
                    "stress_mpa": float(row["native_2p5g_stress_p995_mpa"]),
                    "J_Ck": float(row["native_J_Ck"]),
                },
            }
        )

    base_mesh = None
    meshes_data: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        mpath = Path(cfg["msh_path"])
        if not mpath.is_file():
            raise FileNotFoundError(f"缺少原生表面网格文件：{mpath}")
        mesh = read_native_msh(str(mpath))
        if base_mesh is None:
            base_mesh = mesh
        else:
            for field in ("node_ids", "triangle_ids", "connectivity", "region_ids"):
                if not np.array_equal(getattr(mesh, field), getattr(base_mesh, field)):
                    raise ValueError(f"网格 {mpath} 与基准 M00_ref 拓扑不一致（字段 {field}）。")
        dv_mm = np.linalg.norm(mesh.xyz - base_mesh.xyz, axis=1) * 1000.0
        meshes_data[cfg["key"]] = {"xyz": mesh.xyz.copy(), "norms_mm": dv_mm}

    return configs, meshes_data, base_mesh


def _silhouette_2d(xyz: np.ndarray, connectivity: np.ndarray, dims: tuple[int, int]):
    import shapely

    tris = xyz[connectivity - 1][:, :, dims]
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    keep = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-14
    geom = shapely.union_all(shapely.polygons(tris[keep]))
    return geom.buffer(1e-4).buffer(-1e-4)


def _plot_silhouette_rings(ax, geom, color, linestyle, linewidth, zorder, fill_alpha=0.0, alpha=1.0):
    from matplotlib.colors import to_rgba
    from shapely.plotting import patch_from_polygon

    polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    polys = [p for p in polys if not p.is_empty and p.area > 0.02]
    for poly in polys:
        if fill_alpha > 0:
            ax.add_patch(patch_from_polygon(poly, facecolor=to_rgba(color, fill_alpha), edgecolor="none", zorder=zorder - 1))
        ax.plot(*poly.exterior.xy, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=zorder)


def _chain_edges_to_polylines(edges_idx: np.ndarray) -> list[list[int]]:
    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges_idx):
        adj[int(u)].append((int(v), idx))
        adj[int(v)].append((int(u), idx))
    used = [False] * len(edges_idx)
    polylines: list[list[int]] = []

    def walk(start_node: int, first_edge: int) -> list[int]:
        u0, v0 = int(edges_idx[first_edge][0]), int(edges_idx[first_edge][1])
        nxt = v0 if u0 == start_node else u0
        used[first_edge] = True
        chain = [start_node, nxt]
        cur = nxt
        while True:
            picked = None
            for nb, eidx in adj[cur]:
                if not used[eidx]:
                    picked = (nb, eidx)
                    break
            if picked is None:
                break
            nb, eidx = picked
            used[eidx] = True
            chain.append(nb)
            cur = nb
        return chain

    for node, nbrs in adj.items():
        if len(nbrs) % 2 == 1:
            for _, eidx in nbrs:
                if not used[eidx]:
                    polylines.append(walk(node, eidx))
    for idx, (u, _) in enumerate(edges_idx):
        if not used[idx]:
            polylines.append(walk(int(u), idx))
    return polylines


def _outline_3d_polylines(xyz, connectivity, region_ids, morph_zones, elev, azim):
    mask = np.isin(region_ids, list(morph_zones))
    sub_conn = connectivity[mask]
    tris = xyz[sub_conn - 1]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    el, az = np.deg2rad([elev, azim])
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    front = normals @ view >= 0
    edges = np.concatenate([sub_conn[:, pair] for pair in ([0, 1], [1, 2], [2, 0])]) - 1
    sides = np.tile(front, 3) == (edges[:, 0] < edges[:, 1])
    edges, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    facing = np.bincount(inverse, weights=sides)
    selected = (counts == 1) | (facing == 0) | (facing == counts)
    chains = _chain_edges_to_polylines(edges[selected])
    return [xyz[np.asarray(ch, dtype=int)] for ch in chains if len(ch) >= 2]


def _shaded_face_colors(xyz, connectivity, norms_mm, cmap, norm, fixed_thresh_mm=20.0):
    tris = xyz[connectivity - 1]
    nvec = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nhat = nvec / np.maximum(np.linalg.norm(nvec, axis=1, keepdims=True), 1e-12)
    l1 = np.array([-0.52, -0.45, 0.725])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.45, 0.55, 0.70])
    l2 /= np.linalg.norm(l2)
    shade = np.clip(0.46 + 0.44 * np.abs(nhat @ l1) + 0.14 * np.abs(nhat @ l2), 0.44, 1.04)

    face_disp = norms_mm[connectivity - 1].mean(axis=1)
    rgba = cmap(norm(face_disp))
    fixed_mask = face_disp < fixed_thresh_mm
    base_grey = np.array([0.82, 0.85, 0.89])
    rgba[fixed_mask, :3] = np.clip(base_grey[None, :] * shade[fixed_mask, None], 0.0, 1.0)
    morph_shade = 0.62 + 0.38 * shade[~fixed_mask]
    rgba[~fixed_mask, :3] = np.clip(rgba[~fixed_mask, :3] * morph_shade[:, None], 0.0, 1.0)
    rgba[:, 3] = 0.98
    return rgba


def layout_qa_figure(fig, check_axes_overlaps: bool = True) -> dict[str, Any]:
    """检测可见文字与图例的画布越界、文本重叠及图例压轴。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        axes_lims = [
            (ax.xaxis, ax.get_xlim3d() if hasattr(ax, "get_xlim3d") else ax.get_xlim()),
            (ax.yaxis, ax.get_ylim3d() if hasattr(ax, "get_ylim3d") else ax.get_ylim()),
        ]
        if hasattr(ax, "zaxis") and hasattr(ax, "get_zlim3d"):
            axes_lims.append((ax.zaxis, ax.get_zlim3d()))
        for axis_obj, lim in axes_lims:
            lo, hi = sorted(lim)
            for tick in axis_obj.get_major_ticks() + axis_obj.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    excluded.add(tick.label1)
                    excluded.add(tick.label2)
    texts = [t for t in fig.findobj(Text) if t not in excluded and t.get_visible() and t.get_text().strip()]

    def bounds(t):
        patch = t.get_bbox_patch()
        return patch.get_window_extent(renderer) if patch is not None else t.get_window_extent(renderer)

    outside = []
    for t in texts:
        b = bounds(t)
        if not (fig.bbox.x0 - 3 <= b.x0 and b.x1 <= fig.bbox.x1 + 3 and fig.bbox.y0 - 3 <= b.y0 and b.y1 <= fig.bbox.y1 + 3):
            outside.append(t.get_text())

    overlaps = []
    if check_axes_overlaps:
        for i, a in enumerate(texts):
            ba = bounds(a)
            if ba.width == 0 or ba.height == 0:
                continue
            for b in texts[i + 1 :]:
                bb = bounds(b)
                inter = Bbox.intersection(ba, bb)
                if inter is not None and inter.width > 1.5 and inter.height > 1.5:
                    overlaps.append((a.get_text(), b.get_text()))

    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_data = sum(leg.get_window_extent(renderer).overlaps(ax.bbox) for leg in legends for ax in fig.axes)
    if outside or overlaps or leg_data:
        raise ValueError(f"外形图布局 QA 未通过：画布外={outside}，文本重叠={overlaps}，图例压轴={leg_data}")
    return {"status": "PASSED", "visible_texts": len(texts), "outside": 0, "overlaps": 0, "legend_data": 0}


def build_3d_gallery_figure(base_mesh, configs, meshes_data, handoff):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(18.4, 10.2), facecolor="white")
    hw = handoff["adopted_shared_hardware"]
    scales = hw["x_s_S_star"]
    baseline_mm = hw["baseline_thickness_mm"]
    x_ns = float(hw["x_w_S_star_m"])
    m_tot = float(hw["total_mass_kg"])
    dm = float(hw["delta_bare_mass_kg"])

    fig.suptitle(
        r"Chapter 4 Static-Aeroelastic Co-Optimized Morphing Shapes: 3D Mesh Comparison vs. Baseline $\mathrm{M00}_{\mathrm{ref}}$",
        fontsize=13.8,
        fontweight="bold",
        y=0.976,
    )
    fig.text(
        0.475,
        0.938,
        f"Shared hardware: $x_s^{{S*}}=[{scales['wi']:.3f},\\,{scales['wo']:.3f},\\,{scales['tail']:.3f},\\,{scales['wr']:.3f}]$, "
        f"$\\Delta m_{{\\mathrm{{struct}}}}={dm:+.1f}$ kg vs. {baseline_mm} mm; $x_w^{{S*}}={x_ns:.3f}$ m, $m_{{\\mathrm{{tot}}}}$ = {m_tot:,.1f} kg   |   "
        f"RT meshes ({len(base_mesh.xyz):,} nodes / {len(base_mesh.connectivity):,} triangles); "
        r"tuples $(\Gamma_o,\theta_{\mathrm{tw}},H_L)$",
        ha="center",
        fontsize=9.2,
        color="#303840",
    )
    handles = [
        Line2D([], [], color="#1f2933", linestyle=(0, (5, 3)), linewidth=1.6,
               label=r"Baseline $\mathrm{M00}_{\mathrm{ref}}$ wing / aileron outline"),
        Patch(facecolor="#c6d0db", edgecolor="#7f8b98", linewidth=0.6,
              label=r"Fixed body / inner wing ($\Vert\Delta\mathbf{r}\Vert < 20$ mm)"),
        Patch(facecolor="#b12a90", edgecolor="none",
              label=r"Morphing surfaces colored by $\Vert\Delta\mathbf{r}\Vert$ (mm)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.475, 0.918), ncol=3, frameon=False, fontsize=9.3, columnspacing=1.8)

    base_xyz = meshes_data["M00_ref"]["xyz"]
    conn = base_mesh.connectivity
    reg = base_mesh.region_ids
    all_pts = np.vstack([rec["xyz"] for rec in meshes_data.values()])
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    span = upper - lower

    elev, azim = 28.0, -132.0
    base_polylines = _outline_3d_polylines(base_xyz, conn, reg, (6, 7, 10, 11), elev, azim)
    max_disp = max(float(rec["norms_mm"].max()) for rec in meshes_data.values())
    vmax = max(2500.0, float(np.ceil(max_disp / 500.0) * 500.0))
    fixed_thresh = 20.0
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_under("#c6d0db")
    norm = Normalize(fixed_thresh, vmax)

    panel_cfgs = [c for c in configs if c["key"] != "M00_ref"]
    col_x = (0.056, 0.344, 0.632)
    row_y = (0.450, 0.036)
    w, h = 0.256, 0.330

    for idx, cfg in enumerate(panel_cfgs):
        r, c = divmod(idx, 3)
        ax = fig.add_axes((col_x[c], row_y[r], w, h), projection="3d")
        rec = meshes_data[cfg["key"]]
        xyz = rec["xyz"]
        norms = rec["norms_mm"]
        facecolors = _shaded_face_colors(xyz, conn, norms, cmap, norm, fixed_thresh_mm=fixed_thresh)

        poly = Poly3DCollection(
            xyz[conn - 1],
            facecolors=facecolors,
            edgecolors="none",
            linewidths=0,
            antialiased=False,
            zorder=2,
        )
        ax.add_collection3d(poly)

        for pts in base_polylines:
            ax.plot(
                pts[:, 0], pts[:, 1], pts[:, 2],
                color="#1f2933", linewidth=1.2, linestyle=(0, (5, 3)), alpha=0.92, zorder=5,
            )

        for setter, lo, hi, ext in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper, span):
            setter(lo - 0.025 * ext, hi + 0.025 * ext)
        ax.set_box_aspect(span, zoom=1.15)
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        for axis, lbl in zip((ax.xaxis, ax.yaxis, ax.zaxis), ("X (m)", "Y (m)", "Z (m)")):
            axis.set_major_locator(MaxNLocator(3))
            axis.set_pane_color((0.985, 0.99, 0.995, 1.0))
            axis.label.set_text(lbl)
            axis.label.set_fontsize(8.3)
            axis.labelpad = 1.5 if lbl == "Z (m)" else 2.5
        ax.tick_params(labelsize=7.6, pad=0.5)
        ax.set_zlim(-2.8, 3.6)
        ax.set_zticks([-2, 0, 2])
        ax.grid(False)

        sf, tw, hl = cfg["params"]
        m = cfg["metrics"]
        if cfg["key"] == "PF_knee":
            perf_str = f"$K_A={m['K_A']:.4f},\\ J_S^S={100*m['J_S']:.2f}\\%,\\ J_C={m['J_C']:.4f}$"
        else:
            perf_str = f"$L/D={m['LD']:.2f},\\ \\delta_e={m['trim_elevator_deg']:+.1f}^\\circ,\\ w_{{\\mathrm{{tip}}}}={m['w_tip_mm']:.1f}$ mm"

        fig.text(
            col_x[c] + 0.5 * w, row_y[r] + h + 0.050,
            cfg["panel_title"], ha="center", va="bottom", fontsize=10.3, fontweight="bold", color="#1a222b",
        )
        fig.text(
            col_x[c] + 0.5 * w, row_y[r] + h + 0.002,
            f"$({sf:+.2f}^\\circ,\\ {tw:+.2f}^\\circ,\\ {hl:.1f}\\ \\mathrm{{mm}})$ | $\\max\\Vert\\Delta\\mathbf{{r}}\\Vert={norms.max():.0f}$ mm\n{perf_str}",
            ha="center", va="bottom", fontsize=7.8, linespacing=1.22, color="#3a4450",
        )

    cax = fig.add_axes((0.922, 0.135, 0.014, 0.695))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, extend="min")
    ticks = [20] + list(range(500, int(vmax) + 1, 500))
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([str(t) for t in ticks])
    cbar.set_label(r"Nodal displacement $\Vert\Delta\mathbf{r}\Vert$ vs. $\mathrm{M00}_{\mathrm{ref}}$ (mm)", fontsize=9.6, labelpad=8)
    cbar.ax.tick_params(labelsize=8.6)

    fig.text(
        0.475, 0.012,
        "BASIC coordinates (m), 1:1 orthographic projection (elev=28°, azim=-132°), Lambertian-shaded native Sculptor 3.8 surface triangles without exaggeration.",
        ha="center", fontsize=8.5, color="#4a5560",
    )
    return fig


def build_three_view_overlay_figure(base_mesh, configs, meshes_data, handoff):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(3, 2, figsize=(17.6, 12.6))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.835, wspace=0.20, hspace=0.55)
    fig.suptitle(r"MA37B-RT native geometry: $\mathrm{M00}_{\mathrm{ref}}$, $P_F^{S*}$ and $P_M^{S*}$", fontsize=14, y=0.98)
    handles = [Line2D([], [], color=c["color"], ls=c["linestyle"], label=c["short_label"]) for c in configs]
    hw = handoff["adopted_shared_hardware"]
    x_s = float(hw["x_w_S_star_m"])
    x_r = float(handoff["ablation_structure_only_hardware"]["x_w_R_star_m"])
    handles += [Line2D([], [], marker="^", ls="none", color="#222222", markerfacecolor="none",
                       label=rf"$x_w^{{R*}}={x_r:.3f}$ m"),
                Line2D([], [], marker="^", ls="none", color="#222222", markerfacecolor="#f2c14e",
                       label=rf"$x_w^{{S*}}={x_s:.3f}$ m")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.947), ncol=5, frameon=False, fontsize=8.5)
    fig.text(0.5, 0.865, rf"Mass stations: $x_w^{{R*}}={x_r:.3f}$ m $\rightarrow\ x_w^{{S*}}={x_s:.3f}$ m; V-tail and rudders fixed in RT", ha="center", fontsize=9)
    conn = base_mesh.connectivity
    wing = conn[base_mesh.region_ids == 11]
    base_xyz = meshes_data["M00_ref"]["xyz"]
    wing_nodes = np.unique(wing) - 1
    tip_y = np.max(base_xyz[wing_nodes, 1])
    tip = wing[np.max(base_xyz[wing - 1, 1], axis=1) >= tip_y - 0.35]
    panels = [
        ((0, 1), conn, "(a) Top view (XY)"),
        ((0, 2), conn, "(b) Side view (XZ)"),
        ((1, 2), conn, "(c) Front view (YZ)"),
        ((0, 1), wing, "(d) Zoom I: right outer wing aft sweep (XY)"),
        ((0, 2), tip, "(e) Zoom IIa: right outer wingtip twist & profile (XZ)"),
        ((1, 2), wing, "(f) Zoom IIb: right outer wing dihedral (YZ)"),
    ]
    for ax, (dims, triangles, title) in zip(axes.flat, panels):
        points = []
        for c in configs:
            xyz = meshes_data[c["key"]]["xyz"]
            geom = _silhouette_2d(xyz, triangles, dims)
            _plot_silhouette_rings(ax, geom, c["color"], c["linestyle"], 1.2, 3)
            points.append(xyz[np.unique(triangles) - 1][:, dims])
        all_points = np.vstack(points)
        lower, upper = all_points.min(axis=0), all_points.max(axis=0)
        pad = np.maximum(0.08 * (upper - lower), 0.08)
        ax.set_xlim(lower[0] - pad[0], upper[0] + pad[0])
        ax.set_ylim(lower[1] - pad[1], upper[1] + pad[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("XYZ"[dims[0]] + " (m)", fontsize=9)
        ax.set_ylabel("XYZ"[dims[1]] + " (m)", fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, pad=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8)
        ax.grid(True, ls="--", alpha=0.25)
        if triangles is conn and dims[0] == 0:
            for x, fill in ((x_r, "none"), (x_s, "#f2c14e")):
                ax.plot(x, 0, marker="^", color="#222222", markerfacecolor=fill, ms=6)
    params = np.asarray([c["params"] for c in configs])
    fig.text(0.5, 0.035,
             rf"Loaded schedule: $\Gamma_o$ [{params[:,0].min():.2f}, {params[:,0].max():.2f}] deg; "
             rf"$\theta_{{\mathrm{{tw}}}}$ [{params[:,1].min():.2f}, {params[:,1].max():.2f}] deg; "
             rf"$H_L$ [{params[:,2].min():.1f}, {params[:,2].max():.1f}] mm. "
             f"{len(conn):,} native triangles; 1:1 BASIC projections.", ha="center", fontsize=9)
    return fig


def generate_ch4_geometry_figures(
    handoff_json: Path = DEFAULT_HANDOFF_JSON,
    backsub_dir: Path = DEFAULT_BACKSUB_DIR,
    baseline_msh: Path = BASE_KNEE_MSH,
    output_dir: Path = CH4_RESULTS_DIR,
    dpi: int = 300,
) -> dict[str, Any]:
    """生成第 4 章三维优化外形对比矩阵图与三视图叠合图，并输出几何统计 JSON。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi 必须为正整数。")

    handoff_path = Path(handoff_json)
    if handoff_path == DEFAULT_HANDOFF_JSON and not handoff_path.is_file():
        handoff_path = handoff_path.with_name("chapter4_adopted_static_strategies.json")
    handoff = json.loads(handoff_path.read_text(encoding="utf-8-sig"))
    configs, meshes_data, base_mesh = extract_ch4_configs_and_meshes(
        handoff, Path(backsub_dir), Path(baseline_msh)
    )

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    base_xyz = meshes_data["M00_ref"]["xyz"]
    conn = base_mesh.connectivity
    r_wing_idx = np.unique(conn[base_mesh.region_ids == 11]) - 1
    r_tail_idx = np.unique(conn[base_mesh.region_ids == 12]) - 1
    wt_node = int(r_wing_idx[np.argmax(base_xyz[r_wing_idx, 1])]) if len(r_wing_idx) else 0
    tt_node = int(r_tail_idx[np.argmax(base_xyz[r_tail_idx, 2])]) if len(r_tail_idx) else 0

    shape_stats = {}
    for cfg in configs:
        xyz = meshes_data[cfg["key"]]["xyz"]
        norms = meshes_data[cfg["key"]]["norms_mm"]
        sz = xyz.max(axis=0) - xyz.min(axis=0)
        shape_stats[cfg["key"]] = {
            "label": cfg["short_label"],
            "params_sf_tw_hl": cfg["params"],
            "length_m": float(sz[0]),
            "wingspan_m": float(sz[1]),
            "height_m": float(sz[2]),
            "max_nodal_displacement_mm": float(norms.max()),
            "right_wingtip_delta_mm": ((xyz[wt_node] - base_xyz[wt_node]) * 1000.0).tolist(),
            "right_tailtip_delta_mm": ((xyz[tt_node] - base_xyz[tt_node]) * 1000.0).tolist(),
            "metrics": cfg["metrics"],
        }

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
    qa_results = {}
    with plt.rc_context(style):
        for fname, builder, check_ov in (
            (FIGURE_3D, build_3d_gallery_figure, True),
            (FIGURE_2D, build_three_view_overlay_figure, True),
        ):
            fig = builder(base_mesh, configs, meshes_data, handoff)
            try:
                fig.set_dpi(dpi)
                qa_results[fname] = layout_qa_figure(fig, check_axes_overlaps=check_ov)
                fig.savefig(out_dir / fname, dpi=dpi, facecolor="white")
            finally:
                plt.close(fig)

    summary = {
        "status": "PASS",
        "source_mode": "native_sculptor_step8_meshes",
        "figures": {
            "gallery_3d": str(out_dir / FIGURE_3D),
            "three_view_overlay": str(out_dir / FIGURE_2D),
        },
        "layout_qa": qa_results,
        "shapes": shape_stats,
    }
    (out_dir / SUMMARY_JSON).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 幂等更新 results_analysis/文件说明.txt
    readme_p = out_dir / "文件说明.txt"
    if readme_p.is_file():
        txt = readme_p.read_text(encoding="utf-8")
        additions = []
        if FIGURE_3D not in txt:
            additions.append(
                f"\n9. {FIGURE_3D} ({dpi} DPI)\n"
                "   - 用途：第 4 章优化后 P_F^S* 与 P_M^S* 五马赫原生 Sculptor 3.8 构型三维等轴测网格对比矩阵（叠加 M00_ref 轮廓与节点位移云图）。\n"
            )
        if FIGURE_2D not in txt:
            additions.append(
                f"\n10. {FIGURE_2D} ({dpi} DPI)\n"
                "   - 用途：M00_ref、P_F^S* 与 P_M^S* 五马赫构型 XY/XZ/YZ 等比例三视图轮廓叠合、右外翼后掠/翼尖扭转/上反局部放大及 x_w^R* -> x_w^S* 站位对比图。\n"
            )
        if SUMMARY_JSON not in txt:
            additions.append(
                f"\n11. {SUMMARY_JSON}\n"
                "   - 用途：优化后 7 组原生网格的包围盒尺寸、翼尖/尾尖位移与布局 QA 汇总 JSON。\n"
            )
        if additions:
            readme_p.write_text(txt.rstrip() + "\n" + "".join(additions), encoding="utf-8")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handoff-json", type=Path, default=DEFAULT_HANDOFF_JSON)
    ap.add_argument("--backsub-dir", type=Path, default=DEFAULT_BACKSUB_DIR)
    ap.add_argument("--baseline-msh", type=Path, default=BASE_KNEE_MSH)
    ap.add_argument("--output-dir", type=Path, default=CH4_RESULTS_DIR)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    res = generate_ch4_geometry_figures(
        handoff_json=args.handoff_json,
        backsub_dir=args.backsub_dir,
        baseline_msh=args.baseline_msh,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    print(json.dumps(res["layout_qa"], ensure_ascii=False, indent=2))
    for k, s in res["shapes"].items():
        print(
            f"  {k:8s}: L={s['length_m']:.2f}m, B={s['wingspan_m']:.2f}m, H={s['height_m']:.2f}m, "
            f"max_disp={s['max_nodal_displacement_mm']:.1f}mm"
        )


if __name__ == "__main__":
    main()
