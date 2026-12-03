#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""只读比较 MA37B 0 号与冻结 Knee 网格，不调用求解器、子进程或网络。

用法（在项目根目录，Python 环境需含 numpy/scipy/matplotlib/shapely/Pillow）：
  D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/plot_ma37b_knee_geometry_comparison.py
  .../python.exe -B -X utf8 DOE_Calcu_process/plot_ma37b_knee_geometry_comparison.py --dpi 300 --output-dir output/MA37B_Base_knee_backsubstitution/results_analysis

全部参数均为可选单值；重复给出时采用最后一次，没有多值、必填或互斥项：
  --baseline-msh PATH   0 号原生 CBAERO MSH，坐标单位 m；默认
    <ModelDesign>/Aerodynamic_calculation/MA37B_DOE_Base_New/
    MA37B_DOE_Base_New_0/MA37B_DOE_Base_New_0.msh。
  --optimized-msh PATH  冻结 Knee 原生 MSH，坐标单位 m；默认
    <ModelDesign>/Aerodynamic_calculation/MA37B_Base_Knee_Validation/Zero/MA37B_Base_Knee.msh。
  --output-dir PATH     默认 <项目>/output/MA37B_Base_knee_backsubstitution/results_analysis。
  --dpi INT             PNG 分辨率，正整数，默认 300，无额外上限。
  -h, --help            显示参数说明后退出，不读取网格或绘图。

省略参数直接绘制两张图并生成 JSON，无交互菜单、工况筛选或仅检查/提取模式。
默认路径相对本脚本的项目目录定位；用户传入的相对路径相对当前工作目录。
质量文件固定读取各 MSH 同目录下 structure/results_analysis/mass_properties.json；
冻结记录固定只读 <项目>/output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json。
冻结记录的几何参数/结构质量须与优化后质量文件相符，且 m_ns=4000 kg、x_ns=7.350 m。
沿用现有评价入口的非结构质量横/垂向位置 (y_ns,z_ns)=(y_s,z_s)；
0 号的 +4 t 合成质心仅为同布置对照。所有 zone 均绘制，JSON 另列 zone 4--13。
先核对节点/面片编号、1-based 连接与分区，再逐节点相减；不配准、不重排或缩放几何。
二维轮廓为全部真实投影三角形的并集；三维使用全部面片，色值为节点位移模的面均值。
环境变量无本脚本专用设置，不读取其他项目配置；几何参数、质量布置不开放为命令行参数。
仅更新三项固定命名产物，并向文件说明.txt追加缺少的条目；重复执行不重复追加，
不归档、不清理、不补算。失败时修正输入后用同一命令重绘，不采用已有图片作为成功依据。
正常返回 0；参数错误返回 2；输入/绘图异常返回非零，并显示异常原因。
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np
import shapely
from shapely.plotting import patch_from_polygon

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from project_io.cbaero_fem_reader import read_native_msh

DATA = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
BASELINE_MSH = DATA / 'MA37B_DOE_Base_New/MA37B_DOE_Base_New_0/MA37B_DOE_Base_New_0.msh'
OPTIMIZED_MSH = DATA / 'MA37B_Base_Knee_Validation/Zero/MA37B_Base_Knee.msh'
OUTPUT_DIR = PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis'
FREEZE_PATH = OUTPUT_DIR / 'x_b_star.json'
BLUE, RED, ORANGE = '#1f77b4', '#d62728', '#e64b35'
FIGURE_NAMES = ('fig_geometry_comparison_before_after.png', 'fig_geometry_comparison_3d_overlay.png')


def validate_topology(baseline, optimized):
    """要求节点和面片逐项同序，禁止将 1-based 连接直接当作数组下标。"""
    for mesh in (baseline, optimized):
        if (mesh.xyz.ndim != 2 or mesh.xyz.shape[1] != 3 or not np.isfinite(mesh.xyz).all()
                or len(mesh.xyz) < 4 or mesh.connectivity.ndim != 2 or mesh.connectivity.shape[1] != 3
                or not mesh.connectivity.size or mesh.connectivity.min() < 1
                or mesh.connectivity.max() > len(mesh.xyz)):
            raise ValueError('网格坐标或 1-based connectivity 无效。')
        triangles = mesh.xyz[mesh.connectivity - 1]
        if np.any(np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                         triangles[:, 2]-triangles[:, 0]), axis=1) <= 1e-14):
            raise ValueError('网格含退化三角形。')
        if np.any(np.ptp(mesh.xyz, axis=0) <= 0):
            raise ValueError('三维外形边界盒不能退化。')
    if (baseline.xyz.shape != optimized.xyz.shape
            or any(not np.array_equal(getattr(baseline, field), getattr(optimized, field))
                   for field in ('node_ids', 'triangle_ids', 'connectivity', 'region_ids'))):
        raise ValueError('两份网格拓扑不一致：节点、面片、connectivity 或 zone 不同。')


def displacement_statistics(baseline, optimized):
    validate_topology(baseline, optimized)
    delta = (optimized.xyz - baseline.xyz) * 1000.0
    norms = np.linalg.norm(delta, axis=1)

    def statistics(indices):
        values = norms[indices]
        return dict(min=float(values.min()), max=float(values.max()), mean=float(values.mean()),
                    component_min=delta[indices].min(axis=0).tolist(),
                    component_max=delta[indices].max(axis=0).tolist())

    zones = {}
    for zone in range(4, 14):
        selected = baseline.region_ids == zone
        indices = np.unique(baseline.connectivity[selected]) - 1
        zones[str(zone)] = dict(triangle_count=int(selected.sum()), node_count=len(indices),
                               displacement_mm=statistics(indices) if len(indices) else None)
    maximum = int(norms.argmax())
    return dict(node_displacement_mm=statistics(np.arange(len(norms))), zones=zones,
                maximum_node_id=int(baseline.node_ids[maximum]),
                maximum_node_before_m=baseline.xyz[maximum].tolist(),
                maximum_node_after_m=optimized.xyz[maximum].tolist()), norms


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _mass_info(mesh_path, nonstructural_mass, x_ns):
    path = mesh_path.parent / 'structure/results_analysis/mass_properties.json'
    raw = _read_json(path)
    mass, cg = float(raw['mass_kg']), np.asarray(raw['cg_m'], dtype=float)
    if not np.isfinite(mass) or mass <= 0 or cg.shape != (3,) or not np.isfinite(cg).all():
        raise ValueError(f'质量或质心无效：{path}')
    ns_cg = np.array([x_ns, cg[1], cg[2]])
    composite = (mass * cg + nonstructural_mass * ns_cg) / (mass + nonstructural_mass)
    return dict(mass_properties_path=str(path), structural_mass_kg=mass, structural_cg_m=cg.tolist(),
                nonstructural_cg_m=ns_cg.tolist(), composite_mass_kg=mass+nonstructural_mass,
                composite_cg_m=composite.tolist()), raw


def _bbox(mesh):
    lower, upper = mesh.xyz.min(axis=0), mesh.xyz.max(axis=0)
    return dict(min=lower.tolist(), max=upper.tolist(), size=(upper-lower).tolist())


def _silhouette(mesh, dimensions):
    triangles = mesh.xyz[mesh.connectivity - 1][:, :, dimensions]
    a, b = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
    keep = np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]) > 1e-14
    return shapely.union_all(shapely.polygons(triangles[keep]))


def _overlay_2d(ax, shapes, dimensions):
    for shape, color, style, order in zip(shapes, (BLUE, RED), ('--', '-'), (4, 3)):
        ax.add_patch(patch_from_polygon(shape, facecolor=to_rgba(color, .14), edgecolor='none', zorder=1))
        for polygon in (shape.geoms if shape.geom_type == 'MultiPolygon' else (shape,)):
            for ring in (polygon.exterior, *polygon.interiors):
                ax.plot(*ring.xy, color=color, linestyle=style, linewidth=1.35, zorder=order)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('XYZ'[dimensions[0]]+' / m', labelpad=3)
    ax.set_ylabel('XYZ'[dimensions[1]]+' / m', labelpad=3)
    ax.tick_params(labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(color='#e5e5e5', linewidth=.5, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.margins(.045)


def _zoom(fig, main, rect, shapes, dimensions, limits, title, tag):
    ax = fig.add_axes(rect)
    _overlay_2d(ax, shapes, dimensions)
    ax.set_xlim(limits[0]); ax.set_ylim(limits[1])
    ax.set_title(title, fontsize=10, loc='left', pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(labelsize=8)
    ax.set_xlabel(ax.get_xlabel(), fontsize=9); ax.set_ylabel(ax.get_ylabel(), fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color('#8c8c8c'); spine.set_linewidth(.7)
    (x0, x1), (y0, y1) = limits
    main.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                            edgecolor='#666666', linewidth=.8, linestyle=':', zorder=5))
    main.annotate(tag, (x1, y1), xytext=(4, 5), textcoords='offset points', fontsize=9, color='#555555')
    return ax


def _dimension(ax, before, after, component, level):
    points = np.array([before, after], dtype=float)
    projected = points.copy(); projected[:, 1-component] = level
    for point, end, color in zip(points, projected, (BLUE, RED)):
        ax.plot(*np.array([point, end]).T, color=color, linewidth=.7, linestyle=':')
    ax.annotate('', xy=projected[1], xytext=projected[0],
                arrowprops=dict(arrowstyle='<->', color='#303030', linewidth=1, shrinkA=0, shrinkB=0))


def _setup_3d(ax, baseline, optimized, elev, azim):
    points = np.vstack((baseline.xyz, optimized.xyz))
    lower, upper = points.min(axis=0), points.max(axis=0)
    span = upper-lower
    for setter, lo, hi, extent in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper, span):
        setter(lo-.025*extent, hi+.025*extent)
    ax.set_box_aspect(span)
    ax.set_proj_type('ortho')
    ax.view_init(elev=elev, azim=azim)
    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), ('X / m', 'Y / m', 'Z / m')):
        axis.set_major_locator(MaxNLocator(4))
        axis.set_pane_color((1, 1, 1, 1))
        axis.label.set_text(label)
        axis.label.set_fontsize(10)
        axis.labelpad = 12
    ax.tick_params(labelsize=9, pad=1)
    ax.grid(False)


def _outline_3d(ax, mesh, color, style, elev, azim):
    triangles = mesh.xyz[mesh.connectivity - 1]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    el, az = np.deg2rad([elev, azim])
    view = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    front = normals @ view >= 0
    edges = np.concatenate([mesh.connectivity[:, pair] for pair in ([0, 1], [1, 2], [2, 0])]) - 1
    # 以统一边方向判断两邻面投影的同侧性，避免 MSH 面片绕序不一致生成内部网格线。
    sides = np.tile(front, 3) == (edges[:, 0] < edges[:, 1])
    edges, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    facing = np.bincount(inverse, weights=sides)
    selected = (counts == 1) | (facing == 0) | (facing == counts)
    ax.add_collection3d(Line3DCollection(mesh.xyz[edges[selected]], colors=color,
                                       linewidths=.65, linestyles=style, alpha=.9))


def _cg_string(values):
    return '('+', '.join(f'{v:.6f}' for v in values)+')'


def _header(fig, summary, overlay=False):
    a, b, changes = summary['baseline'], summary['optimized'], summary['changes']
    p = b['parameters_mm']
    fig.suptitle('MA37B 优化前后'+('三维双色叠加' if overlay else '真实外形对比'),
                 fontsize=20, fontweight='bold', y=.986)
    fig.text(.5, .917 if overlay else .958, '0 号：(Lhead, Hbody, Wbody) = (0, 0, 0) mm    |    '
             f'NSGA2_Knee_v1：({p[0]:.4f}, {p[1]:+.4f}, {p[2]:.4f}) mm', ha='center', fontsize=11)
    fig.text(.5, .875 if overlay else .936, f'裸结构质量：{a["structural_mass_kg"]:,.3f} → {b["structural_mass_kg"]:,.3f} kg'
             f'（Δm = {changes["structural_mass_kg"]:+.3f} kg）；共同 +4 t 布置：x_ns = 7.350 m，'
             '(y_ns, z_ns) = (y_s, z_s)', ha='center', fontsize=11)
    if not overlay:
        fig.text(.5, .915, '裸结构质心 (X, Y, Z) / m：'+_cg_string(a['structural_cg_m'])+' → '
                 +_cg_string(b['structural_cg_m']), ha='center', fontsize=10.5)
        fig.text(.5, .894, '同布置 +4 t 合成质心 / m：'+_cg_string(a['composite_cg_m'])+' → '
                 +_cg_string(b['composite_cg_m'])+'（右值为冻结基准）', ha='center', fontsize=10.5)
    handles = [Line2D([], [], color=BLUE, linestyle='--', linewidth=2, label='优化前：0 号原始基准'),
               Line2D([], [], color=ORANGE if overlay else RED, linewidth=2, label='优化后：NSGA2_Knee_v1')]
    if not overlay:
        handles += [Line2D([], [], marker='o', markerfacecolor='white', color='#444444',
                           linestyle='none', label='裸结构质心'),
                    Line2D([], [], marker='D', markerfacecolor='white', color='#444444',
                           linestyle='none', label='共同 +4 t 合成质心')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .837 if overlay else .883),
               ncol=len(handles), frameon=False, fontsize=11, columnspacing=2.8)


def _comparison_figure(baseline, optimized, norms, summary):
    fig = plt.figure(figsize=(20, 16.8), facecolor='white')
    _header(fig, summary)
    dims = ((0, 1), (0, 2), (1, 2))
    projections = [tuple(_silhouette(mesh, d) for mesh in (baseline, optimized)) for d in dims]
    rectangles = ((.055, .600, .415, .240), (.550, .665, .415, .175), (.055, .215, .415, .175))
    titles = ('(a) 俯视图（XY）', '(b) 侧视图（XZ）', '(c) 正视图（YZ）')
    axes = []
    for dimensions, shapes, rect, title, title_y in zip(dims, projections, rectangles, titles, (.85, .85, .42)):
        ax = fig.add_axes(rect); axes.append(ax)
        _overlay_2d(ax, shapes, dimensions)
        fig.text(rect[0], title_y, title, fontsize=14, fontweight='bold')
    for data, color in zip((summary['baseline'], summary['optimized']), (BLUE, RED)):
        for field, marker in (('structural_cg_m', 'o'), ('composite_cg_m', 'D')):
            cg = data[field]
            axes[0].plot(cg[0], cg[1], marker=marker, markersize=6, markerfacecolor='white',
                         markeredgewidth=1.4, color=color, zorder=7)

    old, new = baseline.xyz, optimized.xyz
    nose, tip, top = (int(np.argmin(old[:, 0])), int(np.argmax(old[:, 1])), int(np.argmax(old[:, 2])))
    changes = summary['changes']
    nose_title = f'机头 I | ΔX_nose ≈ {round(changes["nose_dx_mm"]):+.1f} mm'
    tip_title = f'右侧外翼尖 II | ΔY_tip = {changes["right_tip_dy_mm"]:+.1f} mm'
    top_title = f'尾翼顶部 III | ΔZ_max = {changes["z_max_mm"]:+.1f} mm'
    length = np.ptp(old[:, 0]); span = np.ptp(old[:, 1]); height = np.ptp(old[:, 2])
    nose_x = (new[:, 0].min()-.008*length, old[:, 0].min()+.075*length)
    nose_y = (-.055*span, .055*span)
    zoom = _zoom(fig, axes[0], (.075, .465, .155, .105), projections[0], dims[0],
                 (nose_x, nose_y), nose_title, 'I')
    _dimension(zoom, old[nose, [0, 1]], new[nose, [0, 1]], 0, .68*nose_y[1])
    tip_nodes = old[:, 1] > old[:, 1].max()-.001*span
    tip_x = (old[tip_nodes, 0].min()-.015*length, old[tip_nodes, 0].max()+.020*length)
    tip_y = (new[:, 1].max()-.035*span, old[:, 1].max()+.018*span)
    zoom = _zoom(fig, axes[0], (.285, .465, .170, .105), projections[0], dims[0],
                 (tip_x, tip_y), tip_title, 'II')
    _dimension(zoom, old[tip, [0, 1]], new[tip, [0, 1]], 1, tip_x[1]-.005*length)
    zoom = _zoom(fig, axes[1], (.565, .475, .180, .150), projections[1], dims[1],
                 (nose_x, (old[nose, 2]-.15*height, old[nose, 2]+.22*height)), nose_title, 'I')
    _dimension(zoom, old[nose, [0, 2]], new[nose, [0, 2]], 0, old[nose, 2]+.15*height)
    top_x = (old[top, 0]-.0025*length, old[top, 0]+.0035*length)
    top_z = (old[top, 2]-.006*height, new[top, 2]+.006*height)
    zoom = _zoom(fig, axes[1], (.810, .490, .135, .125), projections[1], dims[1],
                 (top_x, top_z), top_title, 'III')
    _dimension(zoom, old[top, [0, 2]], new[top, [0, 2]], 1, old[top, 0]+.002*length)
    tip_z = (old[tip_nodes, 2].min()-.03*height, new[tip_nodes, 2].max()+.04*height)
    zoom = _zoom(fig, axes[2], (.095, .065, .155, .110), projections[2], dims[2],
                 (tip_y, tip_z), tip_title, 'II')
    _dimension(zoom, old[tip, [1, 2]], new[tip, [1, 2]], 0, tip_z[0]+.015*height)
    top_y = (new[top, 1]-.006*span, old[top, 1]+.007*span)
    zoom = _zoom(fig, axes[2], (.300, .065, .150, .110), projections[2], dims[2],
                 (top_y, top_z), top_title, 'III')
    _dimension(zoom, old[top, [1, 2]], new[top, [1, 2]], 1, old[top, 1]+.004*span)
    axes[2].text(.5, 1.10, f'总翼展：{summary["baseline"]["bounding_box_m"]["size"][1]:.3f} → '
                 f'{summary["optimized"]["bounding_box_m"]["size"][1]:.3f} m；单侧收窄 '
                 f'{changes["right_tip_dy_mm"]:.1f} mm', transform=axes[2].transAxes, ha='center', fontsize=11)

    fig.text(.550, .42, '(d) 三维几何位移幅值 ‖Δr‖（mm）', fontsize=14, fontweight='bold')
    ax = fig.add_axes((.535, .065, .390, .325), projection='3d')
    normalization = Normalize(0, max(float(norms.max()), 1e-12))
    surface = Poly3DCollection(new[optimized.connectivity-1], cmap='plasma', norm=normalization,
                               edgecolors='none', linewidths=0, antialiased=False)
    surface.set_array(norms[optimized.connectivity-1].mean(axis=1))
    ax.add_collection3d(surface)
    _setup_3d(ax, baseline, optimized, 32, -135)
    ax.text2D(.04, .93, f'节点最大位移：{norms.max():.3f} mm\n全部 {len(optimized.connectivity):,} 个真实三角形；几何比例 1:1',
              transform=ax.transAxes, fontsize=10, va='top')
    colorbar = fig.colorbar(surface, cax=fig.add_axes((.947, .105, .011, .225)))
    colorbar.set_label('‖Δr‖ / mm（节点位移模的面均值）', fontsize=10, labelpad=9)
    colorbar.ax.tick_params(labelsize=9)
    fig.text(.5, .018, f'BASIC 坐标；所有视图等比例。机头网格实测 ΔX_nose = {changes["nose_dx_mm"]:+.3f} mm；'
             f'局部图以约 {round(changes["nose_dx_mm"]):+.1f} mm 标识。三维云图为设计几何差，未作形变放大。',
             ha='center', fontsize=10)
    return fig


def _overlay_figure(baseline, optimized, summary):
    fig = plt.figure(figsize=(20, 9), facecolor='white')
    _header(fig, summary, overlay=True)
    triangles = np.concatenate([mesh.xyz[mesh.connectivity-1] for mesh in (baseline, optimized)])
    colors = [to_rgba(BLUE, .24)]*len(baseline.connectivity) + [to_rgba(ORANGE, .24)]*len(optimized.connectivity)
    for rect, elev, azim, title in (((.025, .17, .455, .60), 35.264, -135, '(a) 前上等轴测视角'),
                                    ((.520, .17, .455, .60), 58, -115, '(b) 俯前斜视角')):
        ax = fig.add_axes(rect, projection='3d')
        # 放入同一集合，使两构型面片共同按深度排序，避免整层颜色相互覆盖。
        ax.add_collection3d(Poly3DCollection(triangles, facecolors=colors, edgecolors='none',
                                            linewidths=0, antialiased=False))
        _setup_3d(ax, baseline, optimized, elev, azim)
        for mesh, color, style in ((baseline, BLUE, '--'), (optimized, ORANGE, '-')):
            _outline_3d(ax, mesh, color, style, elev, azim)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    a, b = (summary[key]['bounding_box_m'] for key in ('baseline', 'optimized'))
    changes = summary['changes']
    text = (f'外形长度：{a["size"][0]:.3f} → {b["size"][0]:.3f} m    |    '
            f'总翼展：{a["size"][1]:.3f} → {b["size"][1]:.3f} m    |    '
            f'总高度：{a["size"][2]:.3f} → {b["size"][2]:.3f} m\n'
            f'机头 ΔX = {changes["nose_dx_mm"]:+.3f} mm    |    单侧翼尖 ΔY = {changes["right_tip_dy_mm"]:+.3f} mm'
            f'    |    最高点 ΔZ = {changes["z_max_mm"]:+.3f} mm；真实网格、正交投影、各轴同尺度')
    fig.text(.5, .075, text, ha='center', va='center', fontsize=12, linespacing=1.8,
             bbox=dict(boxstyle='round,pad=.65', facecolor='#fafafa', edgecolor='#cccccc'))
    return fig


def generate_comparison(baseline_msh=BASELINE_MSH, optimized_msh=OPTIMIZED_MSH,
                        output_dir=OUTPUT_DIR, dpi=300):
    if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)) or dpi <= 0:
        raise ValueError('dpi 必须为正整数。')
    baseline_path, optimized_path, output = (Path(p).resolve() for p in (baseline_msh, optimized_msh, output_dir))
    if any(output.is_relative_to(root) for root in (DATA.resolve(), baseline_path.parent, optimized_path.parent)):
        raise ValueError('输出目录不能位于只读气动数据或输入网格目录内。')
    baseline, optimized = read_native_msh(baseline_path), read_native_msh(optimized_path)
    statistics, norms = displacement_statistics(baseline, optimized)
    frozen = _read_json(FREEZE_PATH)
    if (frozen['status'] != 'ADOPTED_DISCRETE_BASELINE' or frozen['mass_ns_kg'] != 4000
            or not np.isclose(frozen['x_ns_m'], 7.350, rtol=0, atol=1e-12)):
        raise ValueError('冻结记录须为已采用离散基准、4000 kg、x_ns = 7.350 m。')
    before, _ = _mass_info(baseline_path, frozen['mass_ns_kg'], frozen['x_ns_m'])
    after, raw = _mass_info(optimized_path, frozen['mass_ns_kg'], frozen['x_ns_m'])
    parameters = np.asarray(raw['design_parameters_mm'], dtype=float)
    if (parameters.shape != (3,) or not np.isfinite(parameters).all()
            or not np.allclose(parameters, frozen['parameters_mm'], rtol=0, atol=1e-9)
            or not np.isclose(after['structural_mass_kg'], frozen['mass_struct_kg'], rtol=1e-10, atol=1e-7)):
        raise ValueError('冻结记录与优化后质量文件的参数或质量不符。')
    for info, mesh, path, label, params in ((before, baseline, baseline_path, '0', [0., 0., 0.]),
                                            (after, optimized, optimized_path, 'NSGA2_Knee_v1', parameters.tolist())):
        info.update(mesh_path=str(path), label=label, parameters_mm=params, bounding_box_m=_bbox(mesh))
    changes = dict(nose_dx_mm=(min(optimized.xyz[:, 0])-min(baseline.xyz[:, 0]))*1000,
                   right_tip_dy_mm=(max(optimized.xyz[:, 1])-max(baseline.xyz[:, 1]))*1000,
                   z_max_mm=(max(optimized.xyz[:, 2])-max(baseline.xyz[:, 2]))*1000,
                   structural_mass_kg=after['structural_mass_kg']-before['structural_mass_kg'],
                   structural_cg_m=(np.array(after['structural_cg_m'])-before['structural_cg_m']).tolist(),
                   composite_cg_m=(np.array(after['composite_cg_m'])-before['composite_cg_m']).tolist())
    summary = dict(baseline=before, optimized=after, changes=changes, **statistics,
                   topology=dict(status='MATCHED', node_count=len(baseline.xyz),
                                 triangle_count=len(baseline.connectivity), connectivity_index_base=1),
                   nonstructural_mass=dict(source=str(FREEZE_PATH), mass_kg=frozen['mass_ns_kg'],
                                           x_ns_m=frozen['x_ns_m'], yz_rule='each structural CG; same layout comparison'),
                   coordinate_units='m', displacement_units='mm',
                   color_quantity='arithmetic mean of nodal displacement norms on each triangle',
                   dpi=int(dpi), figures={key: str(output/name) for key, name in zip(('before_after', 'overlay_3d'), FIGURE_NAMES)})
    output.mkdir(parents=True, exist_ok=True)
    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'],
             'axes.unicode_minus': False, 'font.size': 11, 'axes.linewidth': .8,
             'figure.facecolor': 'white', 'savefig.facecolor': 'white'}
    with plt.rc_context(style):
        for build, name in ((_comparison_figure, FIGURE_NAMES[0]), (_overlay_figure, FIGURE_NAMES[1])):
            fig = build(baseline, optimized, norms, summary) if build is _comparison_figure else build(baseline, optimized, summary)
            try:
                fig.savefig(output/name, dpi=dpi, facecolor='white')
            finally:
                plt.close(fig)
    (output/'geometry_comparison_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    descriptions = [f'{FIGURE_NAMES[0]}：0号与NSGA2_Knee_v1的XY/XZ/YZ等比例轮廓、局部放大、结构与共同4 t合成质心及真实三角网格位移云图；PNG，分辨率见geometry_comparison_summary.json。',
                    f'{FIGURE_NAMES[1]}：两种视角的蓝/橙红半透明三维网格叠加及外形尺寸对比；坐标m、位移mm，PNG，分辨率见geometry_comparison_summary.json。',
                    'geometry_comparison_summary.json：只读网格路径、1-based拓扑核对、边界盒m、节点及zone 4–13位移mm、结构质量kg/质心m、固定4 t与x_ns=7.350 m的同布置合成质心、图片路径/DPI；不涉及求解。']
    notes = output/'文件说明.txt'
    existing = notes.read_text(encoding='utf-8-sig') if notes.exists() else ''
    missing = [line for line in descriptions if line.split('：')[0]+'：' not in existing]
    if missing:
        with notes.open('ab') as stream:
            stream.write((('' if not existing or existing.endswith('\n') else '\n')+'\n'.join(missing)+'\n').encode('utf-8'))
    return summary


def _positive_dpi(value):
    dpi = int(value)
    if dpi <= 0:
        raise argparse.ArgumentTypeError('dpi 必须为正整数。')
    return dpi


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline-msh', type=Path, default=BASELINE_MSH, help=f'优化前 MSH（m）；默认 {BASELINE_MSH}')
    parser.add_argument('--optimized-msh', type=Path, default=OPTIMIZED_MSH, help=f'优化后 MSH（m）；默认 {OPTIMIZED_MSH}')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR, help=f'输出目录；默认 {OUTPUT_DIR}')
    parser.add_argument('--dpi', type=_positive_dpi, default=300, help='正整数 PNG DPI，默认 300')
    args = parser.parse_args(argv)
    summary = generate_comparison(args.baseline_msh, args.optimized_msh, args.output_dir, args.dpi)
    print(json.dumps(dict(status='COMPLETED', dpi=summary['dpi'], topology=summary['topology'],
                          maximum_displacement_mm=summary['node_displacement_mm']['max'],
                          figures=summary['figures']), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
