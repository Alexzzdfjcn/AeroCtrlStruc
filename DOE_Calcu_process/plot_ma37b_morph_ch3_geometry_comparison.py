#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 3 章优化前后变构外形对比图生成器（零外部求解器调用）。

基于 61 构型同拓扑表面网格（`M00_ref` + `M01..M60`，7283 节点 / 14562 三角面片）拟合 7 项
精确运动学基底（外翼后掠剪切 $HL$、外翼上/下反折转 $\cos\theta_{\mathrm{SF}}-1,\sin\theta_{\mathrm{SF}}$、
及其耦合项与 V 尾折转 $\cos\theta_{\mathrm{tail}}-1,\sin\theta_{\mathrm{tail}}$），以解析留一法
（LOOCV）核验全部 61 份原生 `.msh` 的重建精度（要求最大顶点误差 $< 10^{-3}\ \mathrm{mm}$），
随后无须调用 Sculptor 即可精确重建 `M00_ref`、联合固定最优 $P_F^{R*}$（Knee）与联合变构最优
$P_M^{R*}$（Knee）五马赫构型的三维表面网格并输出两张 300 DPI 互补对比图及几何汇总 JSON。

完整命令行参数（均可选、无别名、无交互菜单；重复传参以最后一次为准，相对路径相对仓库根目录解析）：
  --handoff-json PATH   第 3 章策略交接 JSON，默认
                        `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_adopted_morph_strategies.json`。
  --morph-root PATH     61 构型原生 `.msh` 根目录（含 `morph_doe_61.json`），默认
                        `<ModelDesign>/Aerodynamic_calculation/MA37B_Morph_DOE_61`。
  --baseline-msh PATH   基准 `M00_ref` 原生 `.msh`，默认
                        `<ModelDesign>/Aerodynamic_calculation/MA37B_Base_Knee_Validation/Zero/MA37B_Base_Knee.msh`。
  --output-dir PATH     固定输出目录，默认取 `--handoff-json` 所在目录（不可指向只读 `ModelDesign` 目录）。
  --dpi INT             PNG 分辨率，正整数，默认 300。
  -h, --help            打印参数说明并退出 0。

输出产物（原地更新，不归档、不清理无关文件，并向 `文件说明.txt` 幂等追加缺失条目）：
  - `fig_ch3_morph_geometry_3d_gallery.png`：6 构型三维正交等轴测网格对比矩阵（相对 `M00_ref` 轮廓叠加 + 节点位移幅值云图）。
  - `fig_ch3_morph_geometry_three_view_overlay.png`：XY 俯视 / XZ 侧视 / YZ 正视 + 右外翼与右尾翼局部放大等比例轮廓叠合图。
  - `morph_geometry_comparison_summary.json`：7 项基底 61 点 LOOCV 误差、各构型包围盒尺寸、部件典型位移与布局 QA 结果。
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from project_io.cbaero_fem_reader import read_native_msh

AERO_DATA = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
DEFAULT_MORPH_ROOT = AERO_DATA / 'MA37B_Morph_DOE_61'
DEFAULT_BASELINE_MSH = AERO_DATA / 'MA37B_Base_Knee_Validation/Zero/MA37B_Base_Knee.msh'
DEFAULT_HANDOFF_JSON = (
    PROJECT / 'output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_adopted_morph_strategies.json'
)
FIGURE_3D = 'fig_ch3_morph_geometry_3d_gallery.png'
FIGURE_2D = 'fig_ch3_morph_geometry_three_view_overlay.png'
SUMMARY_JSON = 'morph_geometry_comparison_summary.json'

# 与第 3 章 4 张现有插图严格统一的学术低饱和调色板
PALETTE = {
    'M00_ref': '#4a5560',
    'PF_knee': '#163a59',
    'Ma0.6': '#1f5c87',
    'Ma1.4': '#247a5e',
    'Ma4': '#c46a2d',
    'Ma8': '#744b96',
    'Ma12': '#b03a48',
}


def kinematic_features(params):
    """构造 7 项物理运动学基底：[hl, cos(sf)-1, sin(sf), hl*(cos(sf)-1), hl*sin(sf), cos(t)-1, sin(t)]。"""
    arr = np.asarray(params, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
        raise ValueError('变构参数须为有限的 N×3 数组 [m_wing_SF_deg, m_wing_HL_mm, tail_deg]。')
    sf = np.deg2rad(arr[:, 0])
    hl = arr[:, 1] / 1000.0
    td = np.deg2rad(arr[:, 2])
    c1, s1 = np.cos(sf) - 1.0, np.sin(sf)
    c2, s2 = np.cos(td) - 1.0, np.sin(td)
    return np.column_stack([hl, c1, s1, hl * c1, hl * s1, c2, s2])


def validate_mesh_topology(meshes):
    """核验多份网格节点数、1-based 连接与区域编号严格同序且无退化三角形。"""
    if len(meshes) < 8:
        raise ValueError(f'拟合 7 项运动学基底至少需要 8 份网格，实际 {len(meshes)} 份。')
    ref = meshes[0]
    for idx, mesh in enumerate(meshes):
        if (
            mesh.xyz.ndim != 2
            or mesh.xyz.shape[1] != 3
            or not np.isfinite(mesh.xyz).all()
            or mesh.connectivity.ndim != 2
            or mesh.connectivity.shape[1] != 3
            or mesh.connectivity.min() < 1
            or mesh.connectivity.max() > len(mesh.xyz)
        ):
            raise ValueError(f'第 {idx} 份网格坐标或 1-based 连接无效。')
        if idx > 0 and (
            mesh.xyz.shape != ref.xyz.shape
            or any(
                not np.array_equal(getattr(mesh, field), getattr(ref, field))
                for field in ('node_ids', 'triangle_ids', 'connectivity', 'region_ids')
            )
        ):
            raise ValueError(f'第 {idx} 份网格与基准拓扑不一致。')
    return ref


def fit_kinematic_mesh_model(params, meshes, max_loocv_tol_mm=1e-3):
    """在同拓扑网格集上拟合 7 项精确运动学映射并执行解析 LOOCV 精度核验。"""
    ref = validate_mesh_topology(meshes)
    x = np.asarray(params, dtype=float)
    if len(x) != len(meshes):
        raise ValueError('参数行数与网格数量不匹配。')
    if not np.allclose(x[0], [0.0, 0.0, 0.0], atol=1e-12):
        raise ValueError('首条网格必须为全零基准 M00_ref。')

    v_all = np.asarray([m.xyz for m in meshes], dtype=float)
    dv = v_all - v_all[0:1]
    feat = kinematic_features(x)
    y = dv.reshape(len(meshes), -1)
    weights, *_ = np.linalg.lstsq(feat, y, rcond=None)

    # 解析留一误差（仅在非全零样本上检验帽矩阵对角元 < 1）
    residual = y - feat @ weights
    gram_pinv = np.linalg.pinv(feat.T @ feat)
    hat_diag = np.sum((feat @ gram_pinv) * feat, axis=1)
    if np.any(hat_diag >= 1.0 - 1e-12):
        raise ValueError('设计矩阵秩亏，无法计算解析留一误差。')
    loo_res = residual / (1.0 - hat_diag[:, None])
    loo_err_mm = np.linalg.norm(loo_res.reshape(len(meshes), -1, 3), axis=2) * 1000.0
    max_loo_mm = float(loo_err_mm.max())
    mean_loo_mm = float(loo_err_mm.mean())
    if max_loo_mm >= max_loocv_tol_mm:
        raise ValueError(f'运动学重建 LOOCV 最大误差超限：{max_loo_mm:.6f} mm >= {max_loocv_tol_mm} mm')

    return dict(
        base_mesh=ref,
        base_xyz=ref.xyz.copy(),
        connectivity=ref.connectivity.copy(),
        region_ids=ref.region_ids.copy(),
        weights=weights,
        sample_count=len(meshes),
        loocv_max_error_mm=max_loo_mm,
        loocv_mean_error_mm=mean_loo_mm,
    )


def reconstruct_xyz(model, params_row):
    """根据拟合好的 7 项精确运动学模型重建目标变构参数的节点三维坐标（单位 m）。"""
    dv = (kinematic_features(params_row) @ model['weights']).reshape(-1, 3)
    xyz = model['base_xyz'] + dv
    tris = xyz[model['connectivity'] - 1]
    area2 = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    if np.any(area2 <= 1e-14):
        raise ValueError(f'重建构型 {params_row} 出现退化三角面片。')
    return xyz, np.linalg.norm(dv, axis=1) * 1000.0


def load_61_morph_meshes(morph_root, baseline_msh):
    """只读读取 61 构型变构规划与原生 `.msh` 文件。"""
    root = Path(morph_root)
    plan = json.loads((root / 'morph_doe_61.json').read_text(encoding='utf-8-sig'))
    pts = plan['points']
    params, meshes = [], []
    for p in pts:
        msh_path = Path(baseline_msh) if p.get('reuse_only') else root / p['name'] / f"{p['name']}.msh"
        if not msh_path.is_file():
            raise FileNotFoundError(f'缺少变构网格文件：{msh_path}')
        params.append(p['parameters'])
        meshes.append(read_native_msh(str(msh_path)))
    return np.asarray(params, dtype=float), meshes


def extract_target_configs(handoff):
    """从第 3 章策略交接 JSON 提取待对比构型：M00_ref、P_F^R* (Knee) 与 P_M^R* (Knee) 五马赫。"""
    strats = handoff['strategies']
    pf = strats['P_F_R_star_knee']
    pm = strats['P_M_R_star_knee']
    pf_xm = pf['per_mach'][0]['x_m']
    configs = [
        dict(
            key='M00_ref',
            short_label=r'Baseline $\mathrm{M00}_{\mathrm{ref}}$',
            panel_title=r'Baseline $\mathrm{M00}_{\mathrm{ref}}$',
            params=[0.0, 0.0, 0.0],
            color=PALETTE['M00_ref'],
            linestyle='--',
            linewidth=1.25,
            zorder=2,
            metrics=dict(
                K_A=strats['P_F_A_R_star_retuned']['K_A'],
                J_C=strats['P_F_A_R_star_retuned']['J_C'],
            ),
        ),
        dict(
            key='PF_knee',
            short_label=r'$P_F^{R*}$ (Fixed Knee)',
            panel_title=r'(a) $P_F^{R*}$ (Fixed 5-Ma Knee)',
            params=[float(pf_xm['m_wing_SF_deg']), float(pf_xm['m_wing_HL_mm']), float(pf_xm['tail_deg'])],
            color=PALETTE['PF_knee'],
            linestyle='-.',
            linewidth=1.35,
            zorder=3,
            metrics=dict(K_A=pf['K_A'], J_C=pf['J_C']),
        ),
    ]
    tags = ('(b)', '(c)', '(d)', '(e)', '(f)')
    for tag, row in zip(tags, pm['per_mach']):
        ma = float(row['Mach'])
        ma_str = f'{ma:g}'
        xm = row['x_m']
        configs.append(
            dict(
                key=f'Ma{ma_str}',
                short_label=rf'$P_M^{{R*}}$ Ma {ma_str}',
                panel_title=rf'{tag} $P_M^{{R*}}$ — Ma {ma_str}',
                params=[float(xm['m_wing_SF_deg']), float(xm['m_wing_HL_mm']), float(xm['tail_deg'])],
                color=PALETTE[f'Ma{ma_str}'],
                linestyle='-',
                linewidth=1.45,
                zorder=4,
                metrics=dict(
                    Mach=ma,
                    LD=float(row['LD']),
                    trim_elevator_deg=float(row['trim_elevator_deg']),
                    SM=float(row['SM']),
                    J_Ck=float(row['J_Ck']),
                    cg_basic_m=row['cg_basic_m'],
                ),
            )
        )
    return configs


def _silhouette_2d(xyz, connectivity, dims):
    import shapely

    tris = xyz[connectivity - 1][:, :, dims]
    a = tris[:, 1] - tris[:, 0]
    b = tris[:, 2] - tris[:, 0]
    keep = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-14
    geom = shapely.union_all(shapely.polygons(tris[keep]))
    # 0.1 mm 形态学闭运算消除共面三角投影浮点微缝，避免轮廓内出现杂点
    return geom.buffer(1e-4).buffer(-1e-4)


def _plot_silhouette_rings(ax, geom, color, linestyle, linewidth, zorder, fill_alpha=0.0, alpha=1.0):
    from matplotlib.colors import to_rgba
    from shapely.plotting import patch_from_polygon

    polys = list(geom.geoms) if geom.geom_type == 'MultiPolygon' else [geom]
    polys = [p for p in polys if not p.is_empty and p.area > 0.02]
    for poly in polys:
        if fill_alpha > 0:
            ax.add_patch(patch_from_polygon(poly, facecolor=to_rgba(color, fill_alpha), edgecolor='none', zorder=zorder - 1))
        ax.plot(*poly.exterior.xy, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=zorder)


def _chain_edges_to_polylines(edges_idx):
    """将相连轮廓边链合为连续折线，确保 3D 虚线样式连续可见而不按单条微边重置。"""
    from collections import defaultdict

    adj = defaultdict(list)
    for idx, (u, v) in enumerate(edges_idx):
        adj[int(u)].append((int(v), idx))
        adj[int(v)].append((int(u), idx))
    used = [False] * len(edges_idx)
    polylines = []

    def walk(start_node, first_edge):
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

    # 先从奇数度端点出发，再回收闭合环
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
    """计算双向 Lambertian 漫反射明暗调制的三角面片 RGBA：未变构机身浅银灰，变构区映射 plasma。"""
    tris = xyz[connectivity - 1]
    nvec = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nlen = np.linalg.norm(nvec, axis=1, keepdims=True)
    nhat = nvec / np.maximum(nlen, 1e-12)
    # 与视角对齐的双向光照，保证机头脊线、翼身融合与 V 尾折角立体清晰
    l1 = np.array([-0.52, -0.45, 0.725])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.45, 0.55, 0.70])
    l2 /= np.linalg.norm(l2)
    d1 = np.abs(nhat @ l1)
    d2 = np.abs(nhat @ l2)
    shade = np.clip(0.46 + 0.44 * d1 + 0.14 * d2, 0.44, 1.04)

    face_disp = norms_mm[connectivity - 1].mean(axis=1)
    rgba = cmap(norm(face_disp))
    fixed_mask = face_disp < fixed_thresh_mm
    # 固定机身与内翼采用中性浅银灰底色 + 立体光照，变构部件保留鲜明位移色带 + 柔和立体阴影
    base_grey = np.array([0.82, 0.85, 0.89])
    rgba[fixed_mask, :3] = np.clip(base_grey[None, :] * shade[fixed_mask, None], 0.0, 1.0)
    morph_shade = 0.62 + 0.38 * shade[~fixed_mask]
    rgba[~fixed_mask, :3] = np.clip(rgba[~fixed_mask, :3] * morph_shade[:, None], 0.0, 1.0)
    rgba[:, 3] = 0.98
    return rgba


def layout_qa_figure(fig, check_axes_overlaps=True):
    """检测可见文字/图例的画布越界、文字重叠与图例压轴。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        axes_lims = [
            (ax.xaxis, ax.get_xlim3d() if hasattr(ax, 'get_xlim3d') else ax.get_xlim()),
            (ax.yaxis, ax.get_ylim3d() if hasattr(ax, 'get_ylim3d') else ax.get_ylim()),
        ]
        if hasattr(ax, 'zaxis') and hasattr(ax, 'get_zlim3d'):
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
            for b in texts[i + 1:]:
                bb = bounds(b)
                inter = Bbox.intersection(ba, bb)
                if inter is not None and inter.width > 1.5 and inter.height > 1.5:
                    overlaps.append((a.get_text(), b.get_text()))

    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_data = sum(leg.get_window_extent(renderer).overlaps(ax.bbox) for leg in legends for ax in fig.axes)
    if outside or overlaps or leg_data:
        raise ValueError(f'外形图布局 QA 未通过：画布外={outside}，文本重叠={overlaps}，图例压轴={leg_data}')
    return dict(status='PASSED', visible_texts=len(texts), outside=0, overlaps=0, legend_data=0)


def build_3d_gallery_figure(model, configs, reconstructed, handoff):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    fig = plt.figure(figsize=(18.4, 10.2), facecolor='white')
    hw = handoff['shared_hardware']
    thick = hw.get('baseline_thickness_mm', [7, 7, 7, 5])
    x_ns = float(hw['x_w_R_star_m'])
    m_tot = float(hw['total_mass_kg'])
    loocv_err = model['loocv_max_error_mm']
    if loocv_err > 0:
        exp10 = int(np.floor(np.log10(loocv_err)))
        mant = loocv_err / (10.0 ** exp10)
        err_tex = f'{mant:.1f}\\times 10^{{{exp10}}}'
    else:
        err_tex = '0'

    fig.suptitle(
        r'Chapter 3 Optimized Morphing Shapes: 3D Mesh Comparison vs. Baseline $\mathrm{M00}_{\mathrm{ref}}$',
        fontsize=14.2,
        fontweight='bold',
        y=0.976,
    )
    fig.text(
        0.475,
        0.938,
        f'Locked hardware: $x_{{s0}}=[{thick[0]:g},{thick[1]:g},{thick[2]:g},{thick[3]:g}]$ mm, '
        f'$x_{{\\mathrm{{ns}}}}={x_ns:.3f}$ m, $m_{{\\mathrm{{tot}}}}=${m_tot:,.1f} kg   |   '
        f'7-term kinematic reconstruction (61-config LOOCV max error $= {err_tex}$ mm)',
        ha='center',
        fontsize=9.5,
        color='#303840',
    )
    handles = [
        Line2D([], [], color='#1f2933', linestyle=(0, (5, 3)), linewidth=1.6,
               label=r'Baseline $\mathrm{M00}_{\mathrm{ref}}$ wing & V-tail outline $(0^\circ,\,0\ \mathrm{mm},\,0^\circ)$'),
        Patch(facecolor='#c6d0db', edgecolor='#7f8b98', linewidth=0.6,
              label=r'Fixed body / inner wing ($\Vert\Delta\mathbf{r}\Vert < 20$ mm)'),
        Patch(facecolor='#b12a90', edgecolor='none',
              label=r'Morphing surfaces colored by $\Vert\Delta\mathbf{r}\Vert$ (mm)'),
    ]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.475, 0.918), ncol=3, frameon=False, fontsize=9.3, columnspacing=1.8)

    base_xyz = reconstructed['M00_ref']['xyz']
    conn = model['connectivity']
    reg = model['region_ids']
    all_pts = np.vstack([rec['xyz'] for rec in reconstructed.values()])
    lower, upper = all_pts.min(axis=0), all_pts.max(axis=0)
    span = upper - lower

    elev, azim = 28.0, -132.0
    # 仅对变构部件（左右外翼 zones 7, 11 与左右 V 尾 zones 8, 12）链合基线虚线轮廓，避免机身双线杂乱
    base_polylines = _outline_3d_polylines(base_xyz, conn, reg, (7, 8, 11, 12), elev, azim)
    vmax = max(3000.0, float(np.ceil(max(rec['norms_mm'].max() for rec in reconstructed.values()) / 500.0) * 500.0))
    fixed_thresh = 20.0
    cmap = plt.get_cmap('plasma').copy()
    cmap.set_under('#c6d0db')
    norm = Normalize(fixed_thresh, vmax)

    panel_cfgs = [c for c in configs if c['key'] != 'M00_ref']
    col_x = (0.058, 0.344, 0.630)
    row_y = (0.472, 0.045)
    w, h = 0.256, 0.376

    for idx, cfg in enumerate(panel_cfgs):
        r, c = divmod(idx, 3)
        ax = fig.add_axes((col_x[c], row_y[r], w, h), projection='3d')
        rec = reconstructed[cfg['key']]
        xyz = rec['xyz']
        norms = rec['norms_mm']
        facecolors = _shaded_face_colors(xyz, conn, norms, cmap, norm, fixed_thresh_mm=fixed_thresh)

        poly = Poly3DCollection(
            xyz[conn - 1],
            facecolors=facecolors,
            edgecolors='none',
            linewidths=0,
            antialiased=False,
            zorder=2,
        )
        ax.add_collection3d(poly)

        for pts in base_polylines:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                color='#1f2933',
                linewidth=1.2,
                linestyle=(0, (5, 3)),
                alpha=0.92,
                zorder=5,
            )

        for setter, lo, hi, ext in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lower, upper, span):
            setter(lo - 0.025 * ext, hi + 0.025 * ext)
        ax.set_box_aspect(span, zoom=1.15)
        ax.set_proj_type('ortho')
        ax.view_init(elev=elev, azim=azim)
        for axis, lbl in zip((ax.xaxis, ax.yaxis, ax.zaxis), ('X (m)', 'Y (m)', 'Z (m)')):
            axis.set_major_locator(MaxNLocator(3))
            axis.set_pane_color((0.985, 0.99, 0.995, 1.0))
            axis.label.set_text(lbl)
            axis.label.set_fontsize(8.3)
            axis.labelpad = 1.5 if lbl == 'Z (m)' else 2.5
        ax.tick_params(labelsize=7.6, pad=0.5)
        ax.grid(False)

        sf, hl, td = cfg['params']
        m = cfg['metrics']
        if cfg['key'] == 'PF_knee':
            perf_str = f'$K_A={m["K_A"]:.4f},\\ J_C={m["J_C"]:.4f}$'
        else:
            perf_str = f'$L/D={m["LD"]:.2f},\\ \\delta_e={m["trim_elevator_deg"]:+.1f}^\\circ$'

        fig.text(
            col_x[c] + 0.5 * w,
            row_y[r] + h + 0.017,
            cfg['panel_title'],
            ha='center',
            va='bottom',
            fontsize=10.5,
            fontweight='bold',
            color='#1a222b',
        )
        fig.text(
            col_x[c] + 0.5 * w,
            row_y[r] + h - 0.004,
            f'$({sf:+.2f}^\\circ,\\ {hl:.1f}\\ \\mathrm{{mm}},\\ {td:+.2f}^\\circ)$ | '
            f'$\\max\\Vert\\Delta\\mathbf{{r}}\\Vert={norms.max():.0f}$ mm | {perf_str}',
            ha='center',
            va='bottom',
            fontsize=8.1,
            color='#3a4450',
        )

    cax = fig.add_axes((0.922, 0.135, 0.014, 0.695))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, extend='min')
    cbar.set_ticks([20, 500, 1000, 1500, 2000, 2500, 3000])
    cbar.set_ticklabels(['20', '500', '1000', '1500', '2000', '2500', '3000'])
    cbar.set_label(r'Nodal displacement $\Vert\Delta\mathbf{r}\Vert$ vs. $\mathrm{M00}_{\mathrm{ref}}$ (mm)', fontsize=9.6, labelpad=8)
    cbar.ax.tick_params(labelsize=8.6)

    fig.text(
        0.475,
        0.012,
        'BASIC coordinates (m), 1:1 orthographic projection (elev=28°, azim=-132°), Lambertian-shaded 14,562 surface triangles without exaggeration.',
        ha='center',
        fontsize=8.5,
        color='#4a5560',
    )
    return fig


def build_three_view_overlay_figure(model, configs, reconstructed, handoff):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator

    fig = plt.figure(figsize=(17.6, 10.6), facecolor='white')
    hw = handoff['shared_hardware']
    x_ns = float(hw['x_w_R_star_m'])
    conn = model['connectivity']
    loocv_err = model['loocv_max_error_mm']
    if loocv_err > 0:
        exp10 = int(np.floor(np.log10(loocv_err)))
        mant = loocv_err / (10.0 ** exp10)
        err_tex = f'{mant:.1f}\\times 10^{{{exp10}}}'
    else:
        err_tex = '0'

    fig.suptitle(
        r'Multi-View Exact Silhouette Overlay: Baseline $\mathrm{M00}_{\mathrm{ref}}$, Fixed $P_F^{R*}$, and 5-Mach $P_M^{R*}$ Schedule',
        fontsize=13.8,
        fontweight='bold',
        y=0.974,
    )

    handles = [
        Line2D([], [], color=c['color'], linestyle=c['linestyle'], linewidth=c['linewidth'] + 0.5, label=c['short_label'])
        for c in configs
    ] + [
        Line2D([], [], marker='^', linestyle='none', markersize=6.5, color='#1a222b',
               markerfacecolor='#f2c14e', label=rf'Non-structural mass $x_{{\mathrm{{ns}}}}={x_ns:.2f}$ m'),
    ]
    fig.legend(
        handles=handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.942),
        ncol=4,
        frameon=False,
        fontsize=9.1,
        columnspacing=2.0,
        handlelength=2.3,
    )

    dims_map = {'XY': (0, 1), 'XZ': (0, 2), 'YZ': (1, 2)}
    silhouettes = {
        view: {c['key']: _silhouette_2d(reconstructed[c['key']]['xyz'], conn, dims) for c in configs}
        for view, dims in dims_map.items()
    }

    # 编织绘制层级：宽半透实线在下，虚线 M00_ref 与点划线 P_F^R* 在上，避免重合构型被红线完全盖住
    draw_style = {
        'Ma0.6': dict(lw=2.1, alpha=0.82, z=3),
        'Ma4': dict(lw=2.2, alpha=0.82, z=3),
        'Ma8': dict(lw=1.7, alpha=0.88, z=4),
        'Ma1.4': dict(lw=1.55, alpha=0.95, z=5),
        'Ma12': dict(lw=1.35, alpha=0.95, z=5),
        'PF_knee': dict(lw=1.45, alpha=0.98, z=6),
        'M00_ref': dict(lw=1.45, alpha=0.98, z=7),
    }
    ordered_cfgs = sorted(configs, key=lambda c: draw_style[c['key']]['z'])

    def draw_all(ax, view, fill_base=False, lw_boost=0.0):
        for c in ordered_cfgs:
            st = draw_style[c['key']]
            f_alpha = 0.08 if (fill_base and c['key'] == 'M00_ref') else 0.0
            _plot_silhouette_rings(
                ax,
                silhouettes[view][c['key']],
                c['color'],
                c['linestyle'],
                st['lw'] + lw_boost,
                st['z'],
                fill_alpha=f_alpha,
                alpha=st['alpha'],
            )

    def style_2d(ax, xl, yl, title, n_x=6, n_y=4):
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(xl, fontsize=9.0, labelpad=3)
        ax.set_ylabel(yl, fontsize=9.0, labelpad=3)
        ax.set_title(title, fontsize=10.0, fontweight='bold', loc='left', pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(n_x))
        ax.yaxis.set_major_locator(MaxNLocator(n_y))
        ax.tick_params(labelsize=8.3)
        ax.grid(True, color='#dfe5ec', linewidth=0.55, linestyle='--', zorder=0)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # (a) Top View XY
    ax_xy = fig.add_axes((0.052, 0.485, 0.445, 0.360))
    draw_all(ax_xy, 'XY', fill_base=True)
    ax_xy.plot(x_ns, 0.0, marker='^', markersize=6.8, color='#1a222b', markerfacecolor='#f2c14e', zorder=9)
    style_2d(ax_xy, 'X (m)', 'Y (m)', '(a) Top view (XY) — outer-wing aft-sweep shift')
    ax_xy.set_xlim(2.0, 31.6)
    ax_xy.set_ylim(-8.3, 8.3)
    box1 = ((14.0, 24.8), (4.1, 7.6))
    ax_xy.add_patch(Rectangle((box1[0][0], box1[1][0]), box1[0][1] - box1[0][0], box1[1][1] - box1[1][0],
                              fill=False, edgecolor='#505a64', linewidth=0.9, linestyle=':', zorder=8))
    ax_xy.text(box1[0][1] + 0.35, box1[1][1] - 0.1, 'Zoom I', fontsize=8.3, fontweight='bold', color='#404a54', va='top')

    # (b) Side View XZ (slim top-right panel matching natural 4:1 aspect)
    ax_xz = fig.add_axes((0.550, 0.625, 0.425, 0.220))
    draw_all(ax_xz, 'XZ', fill_base=True)
    ax_xz.plot(x_ns, 0.0, marker='^', markersize=6.8, color='#1a222b', markerfacecolor='#f2c14e', zorder=9)
    style_2d(ax_xz, 'X (m)', 'Z (m)', '(b) Side view (XZ) — vertical profile & V-tail height', n_x=6, n_y=4)
    ax_xz.set_xlim(2.0, 31.6)
    ax_xz.set_ylim(-2.0, 5.2)

    # (c) Front View YZ
    ax_yz = fig.add_axes((0.052, 0.080, 0.445, 0.325))
    draw_all(ax_yz, 'YZ', fill_base=True)
    style_2d(ax_yz, 'Y (m)', 'Z (m)', '(c) Front view (YZ) — outer-wing dihedral & V-tail cant', n_x=6, n_y=4)
    ax_yz.set_xlim(-8.3, 8.3)
    ax_yz.set_ylim(-2.0, 5.2)
    box2a = ((1.6, 4.5), (1.4, 4.6))
    box2b = ((4.4, 7.5), (-1.1, 1.4))
    ax_yz.add_patch(Rectangle((box2a[0][0], box2a[1][0]), box2a[0][1] - box2a[0][0], box2a[1][1] - box2a[1][0],
                              fill=False, edgecolor='#505a64', linewidth=0.9, linestyle=':', zorder=8))
    ax_yz.text(box2a[0][1] + 0.2, box2a[1][1] - 0.1, 'IIa', fontsize=8.2, fontweight='bold', color='#404a54', va='top')
    ax_yz.add_patch(Rectangle((box2b[0][0], box2b[1][0]), box2b[0][1] - box2b[0][0], box2b[1][1] - box2b[1][0],
                              fill=False, edgecolor='#505a64', linewidth=0.9, linestyle=':', zorder=8))
    ax_yz.text(box2b[0][1] + 0.15, box2b[1][1] + 0.1, 'IIb', fontsize=8.2, fontweight='bold', color='#404a54', va='bottom')

    # (d) Zoom I: Right outer wing sweep (XY)
    ax_z1 = fig.add_axes((0.550, 0.365, 0.425, 0.185))
    draw_all(ax_z1, 'XY', fill_base=False, lw_boost=0.2)
    style_2d(ax_z1, 'X (m)', 'Y (m)', '(d) Zoom I: right outer wing aft sweep (XY)', n_x=6, n_y=3)
    ax_z1.set_xlim(*box1[0])
    ax_z1.set_ylim(box1[1][0], 8.15)
    ax_z1.text(14.25, 7.95, r'Low sweep (0–44 mm): $\mathrm{M00}_{\mathrm{ref}}$, Ma 4/8/12',
               fontsize=7.8, color='#3a4450', va='top', ha='left',
               bbox=dict(boxstyle='round,pad=0.22', facecolor='#f8fafc', edgecolor='#cfd7e0', lw=0.6))
    ax_z1.text(24.55, 7.95, r'Aft-swept (+2.5 m): Ma 0.6, $P_F^{R*}$, Ma 1.4',
               fontsize=7.8, color='#163a59', va='top', ha='right',
               bbox=dict(boxstyle='round,pad=0.22', facecolor='#f8fafc', edgecolor='#cfd7e0', lw=0.6))
    for sp in ax_z1.spines.values():
        sp.set_visible(True)
        sp.set_color('#88929c')
        sp.set_linewidth(0.75)

    # (e) Zoom IIa: Right V-tail cant (YZ) — >2x magnification vs (c)
    ax_z2a = fig.add_axes((0.550, 0.072, 0.195, 0.220))
    draw_all(ax_z2a, 'YZ', fill_base=False, lw_boost=0.2)
    style_2d(ax_z2a, 'Y (m)', 'Z (m)', '(e) Zoom IIa: V-tail cant (YZ)', n_x=4, n_y=4)
    ax_z2a.set_xlim(*box2a[0])
    ax_z2a.set_ylim(*box2a[1])
    for sp in ax_z2a.spines.values():
        sp.set_visible(True)
        sp.set_color('#88929c')
        sp.set_linewidth(0.75)

    # (f) Zoom IIb: Right outer wing dihedral (YZ) — >2x magnification vs (c)
    ax_z2b = fig.add_axes((0.780, 0.072, 0.195, 0.220))
    draw_all(ax_z2b, 'YZ', fill_base=False, lw_boost=0.2)
    style_2d(ax_z2b, 'Y (m)', 'Z (m)', '(f) Zoom IIb: wing dihedral (YZ)', n_x=4, n_y=4)
    ax_z2b.set_xlim(*box2b[0])
    ax_z2b.set_ylim(*box2b[1])
    for sp in ax_z2b.spines.values():
        sp.set_visible(True)
        sp.set_color('#88929c')
        sp.set_linewidth(0.75)

    fig.text(
        0.5,
        0.014,
        f'BASIC coordinates (m), 1:1 true aspect ratio in all panels; silhouettes from exact union of 14,562 surface triangles '
        f'(7-term kinematic basis, 61-config LOOCV max error $= {err_tex}$ mm).',
        ha='center',
        fontsize=8.5,
        color='#4a5560',
    )
    return fig


def generate_morph_geometry_comparison(
    handoff_json=DEFAULT_HANDOFF_JSON,
    morph_root=DEFAULT_MORPH_ROOT,
    baseline_msh=DEFAULT_BASELINE_MSH,
    output_dir=None,
    dpi=300,
):
    """主生成入口：重建 7 个构型三维网格、绘制两张 300 DPI 外形对比图并写出汇总 JSON。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    if isinstance(dpi, bool) or not isinstance(dpi, (int, np.integer)) or dpi <= 0:
        raise ValueError('dpi 必须为正整数。')
    handoff_path = Path(handoff_json).resolve()
    morph_path = Path(morph_root).resolve()
    base_path = Path(baseline_msh).resolve()
    out_dir = (Path(output_dir) if output_dir is not None else handoff_path.parent).resolve()
    if any(out_dir.is_relative_to(p) for p in (AERO_DATA.resolve(), morph_path, base_path.parent)):
        raise ValueError('输出目录禁止位于只读 ModelDesign 网格目录内。')

    handoff = json.loads(handoff_path.read_text(encoding='utf-8-sig'))
    params_61, meshes_61 = load_61_morph_meshes(morph_path, base_path)
    model = fit_kinematic_mesh_model(params_61, meshes_61)
    configs = extract_target_configs(handoff)

    reconstructed = {}
    shape_stats = {}
    base_xyz = model['base_xyz']
    conn = model['connectivity']
    r_wing_idx = np.unique(conn[model['region_ids'] == 11]) - 1
    r_tail_idx = np.unique(conn[model['region_ids'] == 12]) - 1
    wt_node = int(r_wing_idx[np.argmax(base_xyz[r_wing_idx, 1])]) if len(r_wing_idx) else 0
    tt_node = int(r_tail_idx[np.argmax(base_xyz[r_tail_idx, 2])]) if len(r_tail_idx) else 0

    for cfg in configs:
        xyz, norms_mm = reconstruct_xyz(model, cfg['params'])
        reconstructed[cfg['key']] = dict(xyz=xyz, norms_mm=norms_mm)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        sz = hi - lo
        shape_stats[cfg['key']] = dict(
            label=cfg['short_label'],
            params_sf_hl_tail=cfg['params'],
            length_m=float(sz[0]),
            wingspan_m=float(sz[1]),
            height_m=float(sz[2]),
            max_nodal_displacement_mm=float(norms_mm.max()),
            mean_nodal_displacement_mm=float(norms_mm.mean()),
            right_wingtip_delta_mm=((xyz[wt_node] - base_xyz[wt_node]) * 1000.0).tolist(),
            right_tailtip_delta_mm=((xyz[tt_node] - base_xyz[tt_node]) * 1000.0).tolist(),
            metrics=cfg['metrics'],
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    style = {
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'mathtext.fontset': 'dejavusans',
        'axes.linewidth': 0.8,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
    }
    qa_results = {}
    with plt.rc_context(style):
        for fname, builder, check_ov in (
            (FIGURE_3D, build_3d_gallery_figure, False),
            (FIGURE_2D, build_three_view_overlay_figure, True),
        ):
            fig = builder(model, configs, reconstructed, handoff)
            try:
                qa = layout_qa_figure(fig, check_axes_overlaps=check_ov)
                out_png = out_dir / fname
                fig.savefig(out_png, dpi=dpi, facecolor='white')
            finally:
                plt.close(fig)
            with Image.open(out_png) as im:
                im_dpi = im.info.get('dpi', (0, 0))
                if any(abs(d - float(dpi)) > 0.2 for d in im_dpi):
                    raise ValueError(f'{fname} DPI 不符：{im_dpi}')
                qa.update(width_px=im.width, height_px=im.height, dpi=[round(im_dpi[0], 1), round(im_dpi[1], 1)])
            qa_results[fname] = qa

    summary = dict(
        status='COMPLETED',
        handoff_json=str(handoff_path),
        morph_root=str(morph_path),
        baseline_msh=str(base_path),
        topology=dict(
            sample_count=model['sample_count'],
            node_count=int(len(base_xyz)),
            triangle_count=int(len(conn)),
            connectivity_index_base=1,
        ),
        kinematic_reconstruction=dict(
            basis_terms=7,
            loocv_max_error_mm=model['loocv_max_error_mm'],
            loocv_mean_error_mm=model['loocv_mean_error_mm'],
            external_solver_calls=0,
        ),
        shapes=shape_stats,
        figure_layout_qa=qa_results,
        figures={
            'gallery_3d': str(out_dir / FIGURE_3D),
            'three_view_overlay': str(out_dir / FIGURE_2D),
        },
        dpi=int(dpi),
    )
    (out_dir / SUMMARY_JSON).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )

    notes_path = out_dir / '文件说明.txt'
    existing = notes_path.read_text(encoding='utf-8-sig') if notes_path.is_file() else ''
    additions = [
        f'{FIGURE_3D}：M00_ref 轮廓与 P_F^R*、P_M^R* 五马赫优选变构外形三维正交网格及节点位移幅值云图（mm，300 DPI）。',
        f'{FIGURE_2D}：M00_ref、P_F^R* 与 P_M^R* 五马赫构型 XY/XZ/YZ 等比例轮廓叠合及右外翼/右尾翼局部放大对比图（m，300 DPI）。',
        f'{SUMMARY_JSON}：7 项运动学基底 61 点 LOOCV 重建精度、各构型尺寸/位移明细与布局 QA 摘要（零外部求解）。',
    ]
    missing = [line for line in additions if line.split('：')[0] + '：' not in existing]
    if missing:
        prefix = '' if not existing or existing.endswith('\n') else '\n'
        notes_path.write_text(existing + prefix + '\n'.join(missing) + '\n', encoding='utf-8')

    return summary


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--handoff-json', type=Path, default=DEFAULT_HANDOFF_JSON, help='第 3 章策略交接 JSON 路径。')
    p.add_argument('--morph-root', type=Path, default=DEFAULT_MORPH_ROOT, help='61 构型原生 MSH 根目录。')
    p.add_argument('--baseline-msh', type=Path, default=DEFAULT_BASELINE_MSH, help='基准 M00_ref 原生 MSH 路径。')
    p.add_argument('--output-dir', type=Path, default=None, help='输出目录（默认同 handoff-json 所在目录）。')
    p.add_argument('--dpi', type=int, default=300, help='输出 PNG 分辨率（正整数，默认 300）。')
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error('--dpi 必须为正整数')
    resolve = lambda p: (p if p.is_absolute() else PROJECT / p).resolve()
    handoff = resolve(args.handoff_json)
    morph_root = resolve(args.morph_root)
    baseline_msh = resolve(args.baseline_msh)
    out_dir = resolve(args.output_dir) if args.output_dir is not None else None
    summary = generate_morph_geometry_comparison(handoff, morph_root, baseline_msh, out_dir, args.dpi)
    print(json.dumps(dict(status=summary['status'], loocv_max_error_mm=summary['kinematic_reconstruction']['loocv_max_error_mm'],
                          figures=summary['figures']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
