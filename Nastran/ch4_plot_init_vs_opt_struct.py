#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""第 4 章 Init-S vs. Opt-S（同 Λ_o 纯结构轻量化对照）同源三维与定量曲线复合绘图模块。

从第 4 章 v2 冻结真源的原生 `.bdf`、`SOL 101 2.5g` `.op2`（并保留 `SOL 103` 模态 `.op2` 解析接口）
及 `step8_backsubstitution_summary.json` 只读提取壳单元翼盒网格、壁厚变化量 $\Delta t$、Von Mises 应力、
三维弹性位移与同源静气弹舵效，经 PyVista/VTK 无头离屏渲染统一视角三维场图，再与 Matplotlib 展向/分区
定量曲线拼装为两张中文大论文风格复合图（300 DPI PNG + 矢量 PDF）：
  1. 图件 1（`fig_ch4_v2_init_vs_opt_stiffness_stress`）：$\Delta t$ 差分化减薄分布 + `Init-S`/`Opt-S`
     统一色标 Von Mises 应力云图（整机外蒙皮半透明透视内部主梁肋）+ 右侧分区利用率与展向应力剖面曲线。
  2. 图件 2（`fig_ch4_v2_init_vs_opt_aeroelastic_deflection`）：全机等轴测与右翼尖局部放大三维变形半透明
     叠合图（未变形灰线框 + `Init-S` 蓝 + `Opt-S` 橙红）+ 右侧共享外蒙皮展向弯曲挠度 $w(y)$ 与纯弹性扭转角
     $\Delta\theta_{\mathrm{ae}}(y)$（附同源高动压静舵效保持率插图）。

无交互菜单，仅支持命令行调用：`python -m Nastran.ch4_plot_init_vs_opt_struct [参数]`。
纯只读后处理，严禁调用任何外部求解器；退出码 0=成功，2=CLI 参数错误，1=输入缺失或校验失败。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from pyNastran.op2.op2 import read_op2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from DOE_Calcu_process.plot_ch3_thesis_cn import (
    C_BLUE,
    C_GRAY,
    C_NAVY,
    C_ORANGE,
    C_PURPLE,
    C_RED,
    C_TEAL,
    OUTER_WING_Y_ROOT_M,
    apply_times_ticks,
    configure_thesis_cn_style,
    hl_mm_to_sweep_deg,
)
from Nastran.ch4_config import (
    CH4_V2_RESULTS_DIR,
    CH4_V2_STEP8_DIR,
    FLIGHT_CONDITIONS_V2,
    SIZING_GROUPS,
)
from Nastran.ch4_v2_diagnostics import weighted_percentile
from Nastran.pynastran_adapter import read_bdf_no_xref

# ==================== 默认路径与结构分区常量 ====================
DEFAULT_INIT_DIR = CH4_V2_STEP8_DIR / "FAC_elast_xs0_xnsstar_Ma1p4"
DEFAULT_OPT_DIR = CH4_V2_STEP8_DIR / "PM_S_star_Ma1p4"
DEFAULT_STEP8_SUMMARY = CH4_V2_STEP8_DIR / "step8_backsubstitution_summary.json"
DEFAULT_OUTPUT_DIR = CH4_V2_RESULTS_DIR

FIG1_STEM = "fig_ch4_v2_init_vs_opt_stiffness_stress"
FIG2_STEM = "fig_ch4_v2_init_vs_opt_aeroelastic_deflection"
SUMMARY_JSON_NAME = "ch4_v2_init_vs_opt_struct_summary.json"

# 12 区外蒙皮 PID 与内部翼盒/承力骨架 PID 定义
FUSELAGE_SKIN_PIDS: frozenset[int] = frozenset({1, 2})
LIFTING_OUTER_SKIN_PIDS: frozenset[int] = frozenset({3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
TUNABLE_SKIN_PIDS: frozenset[int] = frozenset({4, 5, 6, 8, 9, 10})
CONTROL_SURFACE_SKIN_PIDS: frozenset[int] = frozenset({3, 7, 11, 12})
WING_INTERNAL_WR_PIDS: frozenset[int] = frozenset({13000009, 13000010})
WING_SPAR_WEB_PID: int = 13000009
WING_RIB_PID: int = 13000010
VTAIL_INTERNAL_PIDS: frozenset[int] = frozenset({13000018, 13000019, 13000022})
CONTROL_INTERNAL_PIDS: frozenset[int] = frozenset({13000014, 13000015})
FUSELAGE_INTERNAL_PIDS: frozenset[int] = frozenset({13000012, 13000024})
RIGHT_WING_SKIN_PIDS: frozenset[int] = frozenset({8, 10})
LEFT_WING_SKIN_PIDS: frozenset[int] = frozenset({4, 6})
RIGHT_AILERON_SPAN_M: tuple[float, float] = (2.00, 4.80)

# 右侧统计柱图展示的核心承力分区（含 4 组优化区细拆 + 2 组固定高载铰链/V 尾内梁区）
COMPONENT_SUMMARY_SPECS: tuple[dict[str, Any], ...] = (
    {"key": "wr_spar", "label": "主翼梁腹板\n(wr)", "pids": (13000009,), "tunable": True, "group": "wr"},
    {"key": "wi", "label": "内翼蒙皮\n(wi)", "pids": (6, 10), "tunable": True, "group": "wi"},
    {"key": "vtail_spar", "label": "V尾内梁\n(固定)", "pids": (13000018,), "tunable": False, "group": "fixed"},
    {"key": "rudder", "label": "V尾方向舵\n(铰链区)", "pids": (11, 12), "tunable": False, "group": "fixed"},
    {"key": "tail", "label": "V尾蒙皮\n(tail)", "pids": (5, 9), "tunable": True, "group": "tail"},
    {"key": "wr_rib", "label": "主翼肋板\n(wr)", "pids": (13000010,), "tunable": True, "group": "wr"},
    {"key": "wo", "label": "外翼蒙皮\n(wo)", "pids": (4, 8), "tunable": True, "group": "wo"},
)


@dataclass(frozen=True)
class ShellMeshData:
    """从原生对称 BDF 提取的壳单元（CTRIA3）网格与厚度数据。"""

    node_ids: np.ndarray
    node_id_to_idx: dict[int, int]
    xyz: np.ndarray
    tri_eids: np.ndarray
    tri_pids: np.ndarray
    tri_conn: np.ndarray
    tri_areas: np.ndarray
    tri_centroids: np.ndarray
    tri_thickness_mm: np.ndarray
    pid_thickness_mm: dict[int, float]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_structure_mesh_data(bdf_path: Path) -> ShellMeshData:
    """读取对称 `structure.bdf`（Bulk-only），提取全部 CTRIA3 壳单元拓扑、面积与 PSHELL 厚度。"""
    path = Path(bdf_path)
    _require(path.is_file(), f"缺少结构 BDF 文件：{path}")
    model = read_bdf_no_xref(path, punch=True)

    node_ids = np.array(sorted(int(n) for n in model.nodes.keys()), dtype=np.int64)
    _require(len(node_ids) > 0, f"BDF 未包含任何 GRID 节点：{path}")
    node_id_to_idx = {int(nid): idx for idx, nid in enumerate(node_ids)}
    xyz = np.array([model.nodes[int(nid)].xyz for nid in node_ids], dtype=np.float64)

    pid_thickness_mm: dict[int, float] = {}
    for pid, prop in model.properties.items():
        if prop.type == "PSHELL":
            pid_thickness_mm[int(pid)] = float(prop.t) * 1000.0

    tri_eids_list: list[int] = []
    tri_pids_list: list[int] = []
    tri_conn_list: list[tuple[int, int, int]] = []
    tri_thick_list: list[float] = []
    for eid in sorted(int(k) for k in model.elements.keys()):
        elem = model.elements[eid]
        if elem.type != "CTRIA3":
            continue
        pid = int(elem.pid)
        n0, n1, n2 = (int(n) for n in elem.node_ids)
        tri_eids_list.append(eid)
        tri_pids_list.append(pid)
        tri_conn_list.append((node_id_to_idx[n0], node_id_to_idx[n1], node_id_to_idx[n2]))
        tri_thick_list.append(pid_thickness_mm.get(pid, float("nan")))

    _require(len(tri_eids_list) > 0, f"BDF 未包含任何 CTRIA3 壳单元：{path}")
    tri_conn = np.asarray(tri_conn_list, dtype=np.int64)
    p0 = xyz[tri_conn[:, 0]]
    p1 = xyz[tri_conn[:, 1]]
    p2 = xyz[tri_conn[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_centroids = (p0 + p1 + p2) / 3.0

    return ShellMeshData(
        node_ids=node_ids,
        node_id_to_idx=node_id_to_idx,
        xyz=xyz,
        tri_eids=np.asarray(tri_eids_list, dtype=np.int64),
        tri_pids=np.asarray(tri_pids_list, dtype=np.int64),
        tri_conn=tri_conn,
        tri_areas=tri_areas,
        tri_centroids=tri_centroids,
        tri_thickness_mm=np.asarray(tri_thick_list, dtype=np.float64),
        pid_thickness_mm=pid_thickness_mm,
    )


def verify_same_topology(init_mesh: ShellMeshData, opt_mesh: ShellMeshData, coord_tol_m: float = 1e-6) -> float:
    """校验 Init-S 与 Opt-S 严格共享同一网格拓扑与外部几何（同 Λ_o），返回最大坐标偏差（m）。"""
    _require(np.array_equal(init_mesh.node_ids, opt_mesh.node_ids), "Init-S 与 Opt-S 节点编号集合不一致。")
    _require(np.array_equal(init_mesh.tri_eids, opt_mesh.tri_eids), "Init-S 与 Opt-S 壳单元编号不一致。")
    _require(np.array_equal(init_mesh.tri_pids, opt_mesh.tri_pids), "Init-S 与 Opt-S 壳单元 PID 映射不一致。")
    _require(np.array_equal(init_mesh.tri_conn, opt_mesh.tri_conn), "Init-S 与 Opt-S 壳单元连接关系不一致。")
    max_diff = float(np.max(np.linalg.norm(init_mesh.xyz - opt_mesh.xyz, axis=1)))
    _require(max_diff <= coord_tol_m, f"Init-S 与 Opt-S 几何坐标不一致（最大偏差 {max_diff:.3e} m > {coord_tol_m} m）。")
    return max_diff


def compute_thickness_delta(init_mesh: ShellMeshData, opt_mesh: ShellMeshData) -> tuple[np.ndarray, dict[str, Any]]:
    """逐单元与分设计组计算壁厚变化量 Δt = t_Opt - t_Init（mm）及相对保留率。"""
    delta_t_mm = opt_mesh.tri_thickness_mm - init_mesh.tri_thickness_mm
    group_stats: dict[str, Any] = {}
    for grp in SIZING_GROUPS:
        mask = np.isin(init_mesh.tri_pids, list(grp.pids))
        _require(bool(np.any(mask)), f"未在网格中找到设计组 {grp.key}（PID={grp.pids}）。")
        t_init = float(np.median(init_mesh.tri_thickness_mm[mask]))
        t_opt = float(np.median(opt_mesh.tri_thickness_mm[mask]))
        dt = t_opt - t_init
        group_stats[grp.key] = {
            "label_cn": grp.label_cn,
            "pids": list(grp.pids),
            "elem_count": int(np.sum(mask)),
            "t_init_mm": round(t_init, 4),
            "t_opt_mm": round(t_opt, 4),
            "delta_t_mm": round(dt, 4),
            "rel_change_pct": round(100.0 * dt / max(t_init, 1e-12), 2),
            "retention_ratio": round(t_opt / max(t_init, 1e-12), 4),
        }
    return delta_t_mm, group_stats


def load_sol101_fields(
    op2_path: Path,
    mesh: ShellMeshData,
    *,
    subcase_id: int | None = None,
    e_ratio: float = 1.0,
) -> dict[str, Any]:
    """从原生 SOL 101 `.op2` 提取节点位移（m）与逐 CTRIA3 壳单元 max(Z1,Z2) Von Mises 应力（MPa）。"""
    path = Path(op2_path)
    _require(path.is_file(), f"缺少 SOL 101 OP2 文件：{path}")
    _require(e_ratio > 0.0, f"热折减模量比 e_ratio 必须为正，实得 {e_ratio}")

    op2 = read_op2(
        str(path),
        include_results=["displacements", "stress.ctria3_stress"],
        build_dataframe=False,
        debug=False,
    )
    disp_subcases = sorted(int(k) for k in op2.displacements.keys())
    _require(bool(disp_subcases), f"OP2 未包含位移结果：{path}")
    sc = disp_subcases[0] if subcase_id is None else int(subcase_id)
    _require(sc in op2.displacements, f"OP2 中不存在子工况 {sc}（可用：{disp_subcases}）：{path}")
    _require(sc in op2.op2_results.stress.ctria3_stress, f"OP2 子工况 {sc} 缺少 CTRIA3 应力：{path}")

    disp_tab = op2.displacements[sc]
    disp_lookup = {int(nid): idx for idx, (nid, kind) in enumerate(disp_tab.node_gridtype) if int(kind) == 1}
    raw_disp = np.asarray(disp_tab.data[0], dtype=np.float64) / float(e_ratio)
    disp_m = np.zeros((len(mesh.node_ids), 3), dtype=np.float64)
    missing_nodes = 0
    for idx, nid in enumerate(mesh.node_ids):
        row = disp_lookup.get(int(nid))
        if row is None:
            missing_nodes += 1
        else:
            disp_m[idx] = raw_disp[row, :3]
    _require(missing_nodes == 0, f"OP2 位移表缺失 {missing_nodes} 个结构节点：{path}")

    st_tab = op2.op2_results.stress.ctria3_stress[sc]
    vm_mpa_raw = np.abs(np.asarray(st_tab.data[0, :, 7], dtype=np.float64)) / 1.0e6
    eids_raw = np.asarray(st_tab.element_node[:, 0], dtype=np.int64)
    elem_max: dict[int, float] = {}
    for eid_val, vm_val in zip(eids_raw, vm_mpa_raw):
        ei = int(eid_val)
        vf = float(vm_val)
        prev = elem_max.get(ei)
        if prev is None or vf > prev:
            elem_max[ei] = vf

    elem_vm_mpa = np.zeros(len(mesh.tri_eids), dtype=np.float64)
    missing_elems = 0
    for idx, eid_val in enumerate(mesh.tri_eids):
        val = elem_max.get(int(eid_val))
        if val is None:
            missing_elems += 1
        else:
            elem_vm_mpa[idx] = val
    _require(missing_elems == 0, f"OP2 壳单元应力表缺失 {missing_elems} 个 CTRIA3 单元：{path}")

    return {
        "subcase_id": sc,
        "e_ratio": float(e_ratio),
        "disp_m": disp_m,
        "elem_vm_mpa": elem_vm_mpa,
    }


def load_sol103_modal_hook(
    op2_path: Path,
    mesh: ShellMeshData,
    *,
    n_elastic: int = 6,
) -> dict[str, Any]:
    """保留的原生 SOL 103 模态振型解析接口（供 summary JSON 留档及后续扩展，不占据两张主图角标）。"""
    path = Path(op2_path)
    if not path.is_file():
        return {"available": False, "path": str(path)}
    op2 = read_op2(str(path), include_results=["eigenvectors"], build_dataframe=False, debug=False)
    if not op2.eigenvectors:
        return {"available": False, "path": str(path)}
    table = next(iter(op2.eigenvectors.values()))
    n_total = len(table.eigns)
    k_take = min(int(n_elastic), max(0, n_total - 6))
    eigns = np.asarray(table.eigns[6 : 6 + k_take], dtype=np.float64)
    freqs_hz = np.sqrt(np.maximum(eigns, 0.0)) / (2.0 * math.pi)
    lookup = {int(nid): idx for idx, (nid, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    row_indices = [lookup[int(nid)] for nid in mesh.node_ids]
    mode_shapes = np.asarray(table.data[6 : 6 + k_take, row_indices, :3], dtype=np.float64)
    return {
        "available": True,
        "path": str(path),
        "n_elastic_loaded": int(k_take),
        "freq_hz_E0": [round(float(f), 4) for f in freqs_hz],
        "mode_shapes_shape": list(mode_shapes.shape),
        "mode_shapes": mode_shapes,
    }


def compute_component_stress_stats(
    mesh: ShellMeshData,
    elem_vm_mpa: np.ndarray,
    sigma_allow_mpa: float,
) -> list[dict[str, Any]]:
    """按核心承力分区计算面积加权 p95、p99.5、最大值及相对许用应力比。"""
    rows: list[dict[str, Any]] = []
    for spec in COMPONENT_SUMMARY_SPECS:
        mask = np.isin(mesh.tri_pids, list(spec["pids"]))
        _require(bool(np.any(mask)), f"未找到构件分组 {spec['key']}（PID={spec['pids']}）。")
        vals = elem_vm_mpa[mask]
        areas = mesh.tri_areas[mask]
        p95_aw = weighted_percentile(vals, areas, 95.0)
        p995_aw = weighted_percentile(vals, areas, 99.5)
        vmax = float(np.max(vals))
        rows.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "pids": list(spec["pids"]),
                "tunable": bool(spec["tunable"]),
                "elem_count": int(np.sum(mask)),
                "p95_aw_mpa": float(p95_aw),
                "p995_aw_mpa": float(p995_aw),
                "max_mpa": vmax,
                "sr_p995_aw": float(p995_aw / sigma_allow_mpa),
            }
        )
    return rows


def extract_spanwise_stress_profile(
    mesh: ShellMeshData,
    elem_vm_mpa: np.ndarray,
    *,
    pids: Sequence[int],
    n_bins: int = 20,
    side: str = "right",
) -> dict[str, np.ndarray]:
    """沿半展向提取指定构件 PID 的面积加权 p95 与 p50 应力剖面曲线。"""
    mask = np.isin(mesh.tri_pids, list(pids))
    cy = mesh.tri_centroids[:, 1]
    side_mask = (cy >= 0.0) if side == "right" else (cy <= 0.0)
    sel = mask & side_mask
    _require(bool(np.any(sel)), f"未找到 {side} 半翼 PID={pids} 单元。")

    y_abs = np.abs(cy[sel])
    vm = elem_vm_mpa[sel]
    areas = mesh.tri_areas[sel]
    y_edges = np.linspace(float(np.min(y_abs)), float(np.max(y_abs)), int(n_bins) + 1)

    yc_list, p50_list, p95_list, max_list = [], [], [], []
    for idx in range(len(y_edges) - 1):
        b0, b1 = float(y_edges[idx]), float(y_edges[idx + 1])
        in_bin = (y_abs >= b0) & (y_abs <= b1 if idx == len(y_edges) - 2 else y_abs < b1)
        if int(np.sum(in_bin)) < 2:
            continue
        yc_list.append(float(np.average(y_abs[in_bin], weights=areas[in_bin])))
        p50_list.append(float(weighted_percentile(vm[in_bin], areas[in_bin], 50.0)))
        p95_list.append(float(weighted_percentile(vm[in_bin], areas[in_bin], 95.0)))
        max_list.append(float(np.max(vm[in_bin])))

    return {
        "y_m": np.asarray(yc_list, dtype=np.float64),
        "vm_p50_mpa": np.asarray(p50_list, dtype=np.float64),
        "vm_p95_mpa": np.asarray(p95_list, dtype=np.float64),
        "vm_max_mpa": np.asarray(max_list, dtype=np.float64),
    }


def extract_wing_root_reference_disp(mesh: ShellMeshData, disp_m: np.ndarray) -> np.ndarray:
    """提取左右内翼翼根近端参考平移位移（m），用于扣除整体刚体平动。"""
    inner_mask = np.isin(mesh.tri_pids, [6, 10])
    inner_nodes = np.unique(mesh.tri_conn[inner_mask])
    y_abs = np.abs(mesh.xyz[inner_nodes, 1])
    y_min = float(np.min(y_abs))
    root_nodes = inner_nodes[y_abs <= y_min + 0.08]
    _require(len(root_nodes) >= 4, "翼根参考节点数量不足。")
    return np.mean(disp_m[root_nodes], axis=0)


def _fit_strip_deflection_and_twist(
    strip_xyz: np.ndarray,
    strip_du: np.ndarray,
    y_eval: float,
) -> tuple[float, float]:
    """在窄展向条带上以二维最小二乘平面分离纯流向扭转 ∂w/∂x 与展向弯曲斜率 ∂w/∂y。

    在未变形翼面局部弦平面上拟合 Δw(x,y) = a0 + ax*(x-x_mid) + ay*(y-y_eval) 及
    Δu(x,y) 弦向分量；当后缘抬升大于前缘（ax > 0）时，翼型前缘下俯（洗流），
    纯弹性扭转角 Δθ_ae = -atan(ax) < 0（单位 deg），严格扣除几何预扭 θ_tw。
    """
    x = strip_xyz[:, 0]
    y = strip_xyz[:, 1]
    z = strip_xyz[:, 2]
    x_mid = 0.5 * (float(np.min(x)) + float(np.max(x)))
    dx = x - x_mid
    dy = y - y_eval
    design = np.column_stack([np.ones(len(x)), dx, dy])
    coef_w, *_ = np.linalg.lstsq(design, strip_du[:, 2], rcond=None)
    coef_u, *_ = np.linalg.lstsq(design, strip_du[:, 0], rcond=None)
    coef_z, *_ = np.linalg.lstsq(design, z, rcond=None)

    # 未加载弦线倾角 dz/dx 与纯弹性法向转角（与 elastic_tip_twist_deg 严格同号同量纲）
    dz_dx = float(coef_z[1])
    c_norm = math.hypot(1.0, dz_dx)
    # 沿弦向单位步长 dx=1 时，du_LE - du_TE = -(coef_u[1], coef_w[1])，投影至未加载弦线法向
    slope_normal = (-float(coef_w[1]) * 1.0 + float(coef_u[1]) * dz_dx) / (c_norm * c_norm)
    twist_deg = math.degrees(math.atan(slope_normal))
    w_mid_mm = float(coef_w[0]) * 1000.0
    return w_mid_mm, twist_deg


def extract_spanwise_deflection_and_twist(
    mesh: ShellMeshData,
    disp_m: np.ndarray,
    *,
    n_bins: int = 24,
    side: str = "right",
) -> dict[str, Any]:
    """从气动/结构共享翼面外蒙皮提取沿展向站位 y 的弯曲挠度 w(y)（mm）与纯弹性扭转角 Δθ_ae(y)（deg）。"""
    skin_pids = RIGHT_WING_SKIN_PIDS if side == "right" else LEFT_WING_SKIN_PIDS
    tri_mask = np.isin(mesh.tri_pids, list(skin_pids))
    skin_nodes = np.unique(mesh.tri_conn[tri_mask])
    _require(len(skin_nodes) >= 20, f"{side} 翼面外蒙皮节点数不足。")

    u_root = extract_wing_root_reference_disp(mesh, disp_m)
    du_all = disp_m - u_root[None, :]

    pts = mesh.xyz[skin_nodes]
    du = du_all[skin_nodes]
    y_abs = np.abs(pts[:, 1])
    y_min = float(np.min(y_abs))
    y_max = float(np.max(y_abs))

    # 计算翼根参考条带扭转角以严格扣除机身微弱俯仰弹性偏转（左右半翼符号严格对齐）
    root_sel = y_abs <= y_min + 0.14
    y_root_eval = (y_min + 0.04) if side == "right" else -(y_min + 0.04)
    w_root_mm, tw_root_deg = _fit_strip_deflection_and_twist(pts[root_sel], du[root_sel], y_root_eval)

    # 在内外翼折角 Y_root = 4.8004 m 处对齐分箱边界，保证折角前后不混叠拟合
    y_kink = float(OUTER_WING_Y_ROOT_M)
    n_inner = max(8, int(round(n_bins * (y_kink - y_min) / (y_max - y_min))))
    n_outer = max(6, int(n_bins) - n_inner)
    edges_in = np.linspace(y_min, y_kink, n_inner + 1)
    edges_out = np.linspace(y_kink, y_max, n_outer + 1)
    edges = np.concatenate([edges_in[:-1], edges_out])

    ys, ws_mm, tws_deg, chords_m = [], [], [], []
    for idx in range(len(edges) - 1):
        b0, b1 = float(edges[idx]), float(edges[idx + 1])
        in_bin = (y_abs >= b0) & (y_abs <= b1 if idx == len(edges) - 2 else y_abs < b1)
        if int(np.sum(in_bin)) < 6:
            # 略微拓宽邻域保证最小二乘良态，且不跨越内外翼折角线
            mid = 0.5 * (b0 + b1)
            half = max(0.18, 0.75 * (b1 - b0))
            lo = max(y_kink if mid >= y_kink else y_min, mid - half)
            hi = min(y_max if mid >= y_kink else y_kink, mid + half)
            in_bin = (y_abs >= lo) & (y_abs <= hi)
        if int(np.sum(in_bin)) < 6:
            continue
        sub_pts = pts[in_bin]
        sub_du = du[in_bin]
        y_center = float(np.mean(np.abs(sub_pts[:, 1])))
        w_val, tw_val = _fit_strip_deflection_and_twist(sub_pts, sub_du, y_center if side == "right" else -y_center)
        ys.append(y_center)
        ws_mm.append(w_val - w_root_mm)
        tws_deg.append(tw_val - tw_root_deg)
        chords_m.append(float(np.max(sub_pts[:, 0]) - np.min(sub_pts[:, 0])))

    return {
        "y_m": np.asarray(ys, dtype=np.float64),
        "w_mm": np.asarray(ws_mm, dtype=np.float64),
        "twist_deg": np.asarray(tws_deg, dtype=np.float64),
        "chord_m": np.asarray(chords_m, dtype=np.float64),
        "root_disp_mm": (u_root * 1000.0).tolist(),
        "root_twist_ref_deg": float(tw_root_deg),
        "y_min_m": y_min,
        "y_max_m": y_max,
    }


def _extract_pid_submesh(
    pv,
    xyz: np.ndarray,
    tri_conn: np.ndarray,
    tri_pids: np.ndarray,
    target_pids: Sequence[int] | frozenset[int],
    cell_scalars: np.ndarray | None = None,
    scalar_name: str = "val",
):
    """按 PID 过滤并构造 PyVista PolyData 壳网格（保持节点顺序与单元标量对齐）。"""
    mask = np.isin(tri_pids, list(target_pids))
    if not np.any(mask):
        return None
    sub_conn = tri_conn[mask]
    uniq_nodes, inv = np.unique(sub_conn, return_inverse=True)
    sub_pts = xyz[uniq_nodes]
    local_tris = inv.reshape(-1, 3)
    faces = np.column_stack([np.full(len(local_tris), 3, dtype=np.int64), local_tris]).ravel()
    poly = pv.PolyData(sub_pts, faces)
    if cell_scalars is not None:
        poly.cell_data[scalar_name] = np.asarray(cell_scalars[mask], dtype=np.float64)
    return poly


def _build_stress_cmap() -> LinearSegmentedColormap:
    """构造白底高辨识结构有限元 Von Mises 应力色带（淡蓝灰→青蓝→翠绿→亮黄→炽橙→深红）。"""
    return LinearSegmentedColormap.from_list(
        "fea_stress_clean",
        [
            (0.00, "#e3ecf4"),
            (0.18, "#6baed6"),
            (0.38, "#31a354"),
            (0.58, "#f4c430"),
            (0.80, "#e6550d"),
            (1.00, "#8c000f"),
        ],
        N=256,
    )


def _build_delta_t_cmap() -> LinearSegmentedColormap:
    """构造壁厚差分化减薄色带（Δt ∈ [-3.5, 0] mm：深海蓝 wo → 宝蓝 tail → 翠绿 wi → 暖琥珀 wr）。"""
    return LinearSegmentedColormap.from_list(
        "delta_t_lightweight",
        [
            (0.00, "#08306b"),
            (0.26, "#2b7bba"),
            (0.54, "#2ca25f"),
            (0.72, "#e69f00"),
            (1.00, "#f7e3a1"),
        ],
        N=256,
    )


def _project_world_to_pixel(pl, world_xyz: Sequence[float]) -> tuple[float, float]:
    """将 VTK 世界坐标精确投影为离屏渲染图像的像素坐标 (px_x, px_y_topdown)。"""
    import vtk

    coord = vtk.vtkCoordinate()
    coord.SetCoordinateSystemToWorld()
    coord.SetValue(float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]))
    disp_x, disp_y = coord.GetComputedDisplayValue(pl.renderer)
    _, win_h = pl.window_size
    return float(disp_x), float(win_h - 1 - disp_y)


def _crop_whitespace_with_bbox(img: np.ndarray, pad_px: int = 16, white_thresh: int = 250) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """裁剪 PyVista 离屏截图多余白边，返回裁剪图像与裁剪框 (x0, y0, x1, y1)。"""
    rgb = img[:, :, :3]
    non_white = np.any(rgb < white_thresh, axis=2)
    h, w = img.shape[:2]
    if not np.any(non_white):
        return img, (0, 0, w, h)
    ys, xs = np.where(non_white)
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(h, int(ys.max()) + pad_px + 1)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(w, int(xs.max()) + pad_px + 1)
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


def _crop_with_shared_bbox_info(
    imgs: list[np.ndarray],
    pad_px: int = 18,
    white_thresh: int = 250,
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """对同视角多张 PyVista 渲染图应用完全相同的裁剪框，返回图像列表与裁剪框 (x0, y0, x1, y1)。"""
    y0_all, x0_all = 10**9, 10**9
    y1_all, x1_all = 0, 0
    for img in imgs:
        non_white = np.any(img[:, :, :3] < white_thresh, axis=2)
        if np.any(non_white):
            ys, xs = np.where(non_white)
            y0_all = min(y0_all, int(ys.min()))
            y1_all = max(y1_all, int(ys.max()))
            x0_all = min(x0_all, int(xs.min()))
            x1_all = max(x1_all, int(xs.max()))
    h, w = imgs[0].shape[:2]
    if y1_all <= y0_all or x1_all <= x0_all:
        return imgs, (0, 0, w, h)
    y0 = max(0, y0_all - pad_px)
    y1 = min(h, y1_all + pad_px + 1)
    x0 = max(0, x0_all - pad_px)
    x1 = min(w, x1_all + pad_px + 1)
    return [im[y0:y1, x0:x1] for im in imgs], (x0, y0, x1, y1)


def _pixel_to_axes_frac(px: tuple[float, float], bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """将未裁剪图像像素坐标 (x, y_topdown) 转为 Matplotlib axes fraction (fx, fy_bottomup)。"""
    x0, y0, x1, y1 = bbox
    fx = (px[0] - x0) / max(float(x1 - x0), 1.0)
    fy = 1.0 - (px[1] - y0) / max(float(y1 - y0), 1.0)
    return float(np.clip(fx, 0.02, 0.98)), float(np.clip(fy, 0.02, 0.98))


def _setup_pyvista_plotter(pv, window_size: tuple[int, int]):
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=window_size)
    pl.set_background("white")
    try:
        pl.enable_depth_peeling(number_of_peels=16, occlusion_ratio=0.0)
    except Exception:
        pass
    try:
        pl.enable_anti_aliasing("fxaa")
    except Exception:
        pass
    return pl


def render_figure1_pyvista_panels(
    mesh: ShellMeshData,
    delta_t_mm: np.ndarray,
    vm_init_mpa: np.ndarray,
    vm_opt_mpa: np.ndarray,
    *,
    dt_clim: tuple[float, float] = (-3.5, 0.0),
    vm_clim: tuple[float, float] = (0.0, 120.0),
    window_size: tuple[int, int] = (1860, 1060),
) -> dict[str, Any]:
    """用 PyVista/VTK 无头渲染图件 1 三幅同视角场图（整机外蒙皮半透明透视内部主梁肋）并输出精确锚点投影。"""
    import pyvista as pv

    # 后上方斜等轴测视角：完整框选全机并放大翼盒折角（y=±4.80 m）与前景 V 尾 160 mm 根部铰链区
    camera_position = [
        (39.0, 20.4, 16.8),
        (18.8, 0.0, 0.45),
        (-0.22, -0.10, 0.97),
    ]

    cmap_dt = _build_delta_t_cmap()
    cmap_vm = _build_stress_cmap()

    outer_all = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, FUSELAGE_SKIN_PIDS | LIFTING_OUTER_SKIN_PIDS)
    outer_edges = outer_all.extract_feature_edges(feature_angle=28.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)

    # ---------- (a) Δt 壁厚变化量分布 ----------
    pl = _setup_pyvista_plotter(pv, window_size)
    fuse_mesh = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, FUSELAGE_SKIN_PIDS)
    fuse_int = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, FUSELAGE_INTERNAL_PIDS)
    fixed_ctrl_skin = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, CONTROL_SURFACE_SKIN_PIDS)
    fixed_vtail_ctrl_int = _extract_pid_submesh(
        pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, VTAIL_INTERNAL_PIDS | CONTROL_INTERNAL_PIDS
    )
    tun_skin = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, TUNABLE_SKIN_PIDS, delta_t_mm, "dt")
    tun_wr = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, WING_INTERNAL_WR_PIDS, delta_t_mm, "dt")

    if fuse_mesh is not None:
        pl.add_mesh(fuse_mesh, color="#dce2e8", opacity=0.11, smooth_shading=True)
    if fuse_int is not None:
        pl.add_mesh(fuse_int, color="#c2cbd4", opacity=0.07)
    if fixed_vtail_ctrl_int is not None:
        pl.add_mesh(fixed_vtail_ctrl_int, color="#6d7a88", opacity=0.92)
    if fixed_ctrl_skin is not None:
        pl.add_mesh(fixed_ctrl_skin, color="#93a0ad", opacity=0.40)
    if tun_wr is not None:
        pl.add_mesh(
            tun_wr,
            scalars="dt",
            cmap=cmap_dt,
            clim=dt_clim,
            opacity=0.98,
            show_scalar_bar=False,
            preference="cell",
            ambient=0.28,
            diffuse=0.72,
        )
    if tun_skin is not None:
        pl.add_mesh(
            tun_skin,
            scalars="dt",
            cmap=cmap_dt,
            clim=dt_clim,
            opacity=0.36,
            show_scalar_bar=False,
            preference="cell",
            ambient=0.28,
            diffuse=0.70,
        )
    pl.add_mesh(outer_edges, color="#3b4754", line_width=0.95, opacity=0.44)
    pl.camera_position = camera_position
    pl.camera.zoom(1.14)
    img_dt = pl.screenshot(return_img=True)
    # 投影精确三维结构特征锚点（右翼内外翼折角、右 V 尾 160 mm 根部间隙槽铰链区、右翼根主梁腹板高载区）
    raw_anchors = {
        "kink_right": _project_world_to_pixel(pl, (18.4, float(OUTER_WING_Y_ROOT_M), -0.45)),
        "vtail_slot_right": _project_world_to_pixel(pl, (28.0, 2.24, 1.78)),
        "spar_root_right": _project_world_to_pixel(pl, (16.4, 2.35, -0.52)),
    }
    pl.close()

    # ---------- (b) Init-S 与 (c) Opt-S 统一色标 Von Mises 应力云图 ----------
    vm_imgs: list[np.ndarray] = []
    for vm_arr in (vm_init_mpa, vm_opt_mpa):
        pl = _setup_pyvista_plotter(pv, window_size)
        if fuse_mesh is not None:
            pl.add_mesh(fuse_mesh, color="#dce2e8", opacity=0.09, smooth_shading=True)
        if fuse_int is not None:
            pl.add_mesh(fuse_int, color="#c8d0d8", opacity=0.05)

        int_load_mesh = _extract_pid_submesh(
            pv,
            mesh.xyz,
            mesh.tri_conn,
            mesh.tri_pids,
            WING_INTERNAL_WR_PIDS | VTAIL_INTERNAL_PIDS | CONTROL_INTERNAL_PIDS,
            vm_arr,
            "vm",
        )
        skin_load_mesh = _extract_pid_submesh(
            pv,
            mesh.xyz,
            mesh.tri_conn,
            mesh.tri_pids,
            LIFTING_OUTER_SKIN_PIDS,
            vm_arr,
            "vm",
        )
        if int_load_mesh is not None:
            pl.add_mesh(
                int_load_mesh,
                scalars="vm",
                cmap=cmap_vm,
                clim=vm_clim,
                above_color="#5c000b",
                opacity=1.0,
                show_scalar_bar=False,
                preference="cell",
                ambient=0.30,
                diffuse=0.70,
            )
        if skin_load_mesh is not None:
            pl.add_mesh(
                skin_load_mesh,
                scalars="vm",
                cmap=cmap_vm,
                clim=vm_clim,
                above_color="#5c000b",
                opacity=0.26,
                show_scalar_bar=False,
                preference="cell",
                ambient=0.28,
                diffuse=0.68,
            )
        pl.add_mesh(outer_edges, color="#3b4754", line_width=0.90, opacity=0.40)
        pl.camera_position = camera_position
        pl.camera.zoom(1.14)
        vm_imgs.append(pl.screenshot(return_img=True))
        pl.close()

    cropped, bbox = _crop_with_shared_bbox_info([img_dt, vm_imgs[0], vm_imgs[1]], pad_px=18)
    anchors_frac = {k: _pixel_to_axes_frac(px, bbox) for k, px in raw_anchors.items()}
    return {"delta_t": cropped[0], "vm_init": cropped[1], "vm_opt": cropped[2], "anchors": anchors_frac}


def render_figure2_pyvista_panels(
    mesh: ShellMeshData,
    disp_init_m: np.ndarray,
    disp_opt_m: np.ndarray,
    *,
    disp_scale: float = 20.0,
    window_size: tuple[int, int] = (1800, 1120),
) -> dict[str, Any]:
    """用 PyVista/VTK 无头渲染图件 2 的全机等轴测与右翼尖后视局部放大三维变形叠合图。"""
    import pyvista as pv

    u_root_init = extract_wing_root_reference_disp(mesh, disp_init_m)
    u_root_opt = extract_wing_root_reference_disp(mesh, disp_opt_m)
    xyz_init = mesh.xyz + float(disp_scale) * (disp_init_m - u_root_init[None, :])
    xyz_opt = mesh.xyz + float(disp_scale) * (disp_opt_m - u_root_opt[None, :])

    all_skin_pids = FUSELAGE_SKIN_PIDS | LIFTING_OUTER_SKIN_PIDS
    base_all = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, all_skin_pids)
    base_lift = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, LIFTING_OUTER_SKIN_PIDS)
    init_lift = _extract_pid_submesh(pv, xyz_init, mesh.tri_conn, mesh.tri_pids, LIFTING_OUTER_SKIN_PIDS)
    opt_lift = _extract_pid_submesh(pv, xyz_opt, mesh.tri_conn, mesh.tri_pids, LIFTING_OUTER_SKIN_PIDS)
    fuse_base = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, FUSELAGE_SKIN_PIDS)

    base_edges = base_all.extract_feature_edges(feature_angle=25.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
    init_edges = init_lift.extract_feature_edges(feature_angle=28.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
    opt_edges = opt_lift.extract_feature_edges(feature_angle=28.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)

    # ---------- (a) 全机等轴测 20× 变形叠合（略微拉远以确保机头至左 V 尾尖端全幅留白） ----------
    pl = _setup_pyvista_plotter(pv, window_size)
    pl.add_mesh(fuse_base, color="#cfd6de", opacity=0.26, smooth_shading=True)
    pl.add_mesh(base_lift, color="#9aa5b1", style="wireframe", line_width=0.55, opacity=0.30)
    pl.add_mesh(base_edges, color="#52606d", line_width=1.20, opacity=0.76)
    pl.add_mesh(init_lift, color=C_BLUE, opacity=0.40, smooth_shading=True)
    pl.add_mesh(init_edges, color="#1a4971", line_width=1.35, opacity=0.88)
    pl.add_mesh(opt_lift, color=C_ORANGE, opacity=0.44, smooth_shading=True)
    pl.add_mesh(opt_edges, color="#a83219", line_width=1.45, opacity=0.92)
    pl.camera_position = [
        (37.2, 22.8, 12.2),
        (17.8, 0.0, 0.55),
        (-0.14, -0.08, 0.99),
    ]
    pl.camera.zoom(1.03)
    img_full, _ = _crop_whitespace_with_bbox(pl.screenshot(return_img=True), pad_px=18)
    pl.close()

    # ---------- (b) 右外翼与翼尖后视局部放大（直观展现弯曲挠度差与前缘下俯洗流） ----------
    r_wing_pids = frozenset({8, 10, 7})
    rw_base = _extract_pid_submesh(pv, mesh.xyz, mesh.tri_conn, mesh.tri_pids, r_wing_pids)
    rw_init = _extract_pid_submesh(pv, xyz_init, mesh.tri_conn, mesh.tri_pids, r_wing_pids)
    rw_opt = _extract_pid_submesh(pv, xyz_opt, mesh.tri_conn, mesh.tri_pids, r_wing_pids)
    rw_base_edges = rw_base.extract_feature_edges(feature_angle=22.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
    rw_init_edges = rw_init.extract_feature_edges(feature_angle=22.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)
    rw_opt_edges = rw_opt.extract_feature_edges(feature_angle=22.0, boundary_edges=True, non_manifold_edges=False, manifold_edges=False)

    # 找到右翼尖节点在 Init-S 与 Opt-S 放大后的精确中点用于箭头精准指向
    rw_nodes = np.unique(mesh.tri_conn[np.isin(mesh.tri_pids, [8])])
    tip_idx = int(rw_nodes[np.argmax(mesh.xyz[rw_nodes, 1])])
    tip_mid_xyz = 0.5 * (xyz_init[tip_idx] + xyz_opt[tip_idx])

    pl = _setup_pyvista_plotter(pv, window_size)
    pl.add_mesh(rw_base, color="#9aa5b1", style="wireframe", line_width=0.72, opacity=0.40)
    pl.add_mesh(rw_base_edges, color="#52606d", line_width=1.55, opacity=0.86)
    pl.add_mesh(rw_init, color=C_BLUE, opacity=0.42, smooth_shading=True)
    pl.add_mesh(rw_init_edges, color="#1a4971", line_width=1.70, opacity=0.92)
    pl.add_mesh(rw_opt, color=C_ORANGE, opacity=0.48, smooth_shading=True)
    pl.add_mesh(rw_opt_edges, color="#a83219", line_width=1.80, opacity=0.96)
    pl.camera_position = [
        (27.2, 12.1, 2.55),
        (19.0, 5.85, 0.25),
        (-0.08, -0.05, 0.995),
    ]
    pl.camera.zoom(1.00)
    raw_tip_img = pl.screenshot(return_img=True)
    tip_px = _project_world_to_pixel(pl, tip_mid_xyz)
    pl.close()

    img_tip, tip_bbox = _crop_whitespace_with_bbox(raw_tip_img, pad_px=16)
    tip_anchor_frac = _pixel_to_axes_frac(tip_px, tip_bbox)
    return {"full_overlay": img_full, "tip_zoom": img_tip, "tip_anchor": tip_anchor_frac}


def build_figure1_composite(
    imgs: dict[str, Any],
    group_dt_stats: dict[str, Any],
    comp_init: list[dict[str, Any]],
    comp_opt: list[dict[str, Any]],
    span_spar_init: dict[str, np.ndarray],
    span_spar_opt: dict[str, np.ndarray],
    span_skin_init: dict[str, np.ndarray],
    span_skin_opt: dict[str, np.ndarray],
    *,
    sigma_allow_mpa: float,
    sweep_deg: float,
    dt_clim: tuple[float, float] = (-3.5, 0.0),
    vm_clim: tuple[float, float] = (0.0, 120.0),
) -> plt.Figure:
    """拼装第 4 章图件 1：左三联等大 3D 场图 + 右双定量子图（中文大论文风格）。"""
    fig = plt.figure(figsize=(15.4, 10.8), facecolor="white")
    gs_left = GridSpec(3, 1, figure=fig, left=0.020, right=0.458, top=0.928, bottom=0.048, hspace=0.20)
    gs_right = GridSpec(2, 1, figure=fig, left=0.562, right=0.980, top=0.928, bottom=0.068, hspace=0.34)

    ax_dt = fig.add_subplot(gs_left[0, 0])
    ax_v0 = fig.add_subplot(gs_left[1, 0])
    ax_v1 = fig.add_subplot(gs_left[2, 0])
    ax_bar = fig.add_subplot(gs_right[0, 0])
    ax_span = fig.add_subplot(gs_right[1, 0])

    cmap_dt = _build_delta_t_cmap()
    cmap_vm = _build_stress_cmap()
    anchors = imgs.get("anchors", {})
    pt_kink = anchors.get("kink_right", (0.68, 0.36))
    pt_slot = anchors.get("vtail_slot_right", (0.28, 0.25))
    pt_spar = anchors.get("spar_root_right", (0.59, 0.44))

    # ---------- 左列 3 幅等大 3D 场图 ----------
    panel_meta = [
        (ax_dt, imgs["delta_t"], r"(a) 壳厚变化量 $\Delta t = t_{\mathrm{Opt}} - t_{\mathrm{Init}}$（外蒙皮半透明透视主梁肋）"),
        (ax_v0, imgs["vm_init"], r"(b) Init-S（$x_{s0}$）原生 SOL 101 $2.5g$ Von Mises 应力场"),
        (ax_v1, imgs["vm_opt"], r"(c) Opt-S（$x_s^{S*}$）原生 SOL 101 $2.5g$ Von Mises 应力场"),
    ]
    for ax, im, title in panel_meta:
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d0d7de")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=9.9, pad=4, loc="left")

    # 使用 VTK 世界坐标精确投影的锚点，避免文字框遮挡几何且箭头精准落于结构关键区
    ax_dt.annotate(
        "V 尾 160 mm 间隙槽\n铰链区（固定 $\\Delta t=0$）",
        xy=pt_slot,
        xycoords="axes fraction",
        xytext=(0.02, 0.72),
        textcoords="axes fraction",
        fontsize=7.7,
        color="#1f2933",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#9aa5b1", alpha=0.94, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#3b4754", lw=1.0, connectionstyle="arc3,rad=0.14"),
    )
    ax_dt.annotate(
        "内外翼折角（$y = \\pm 4.80\\ \\mathrm{m}$）\n外翼 $-48.6\\%$ / 内翼 $-21.1\\%$",
        xy=pt_kink,
        xycoords="axes fraction",
        xytext=(0.56, 0.04),
        textcoords="axes fraction",
        fontsize=7.7,
        color="#1f2933",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#9aa5b1", alpha=0.94, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#3b4754", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax_v1.annotate(
        "V 尾内梁铰链支承区\n$88.9 \\to 119.2\\ \\mathrm{MPa}$",
        xy=pt_slot,
        xycoords="axes fraction",
        xytext=(0.02, 0.72),
        textcoords="axes fraction",
        fontsize=7.7,
        color="#7a1c1c",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d4a5a5", alpha=0.94, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#8c000f", lw=1.0, connectionstyle="arc3,rad=0.14"),
    )
    ax_v1.annotate(
        "主翼根部梁腹板主传载路径\n$99.5 \\to 135.1\\ \\mathrm{MPa}$",
        xy=pt_spar,
        xycoords="axes fraction",
        xytext=(0.55, 0.04),
        textcoords="axes fraction",
        fontsize=7.7,
        color="#7a1c1c",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d4a5a5", alpha=0.94, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#8c000f", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    # 独立右侧细色条：为 (a) 配 Δt 色条，为 (b)/(c) 配共享统一 VM 色条
    pos_dt = ax_dt.get_position()
    cax_dt = fig.add_axes([pos_dt.x1 + 0.010, pos_dt.y0 + 0.010, 0.011, pos_dt.height - 0.020])
    sm_dt = ScalarMappable(norm=Normalize(vmin=dt_clim[0], vmax=dt_clim[1]), cmap=cmap_dt)
    cb_dt = fig.colorbar(sm_dt, cax=cax_dt)
    cb_dt.set_label(r"$\Delta t\ (\mathrm{mm})$", fontsize=8.5, labelpad=4)
    cb_dt.set_ticks([-3.5, -2.5, -1.5, -0.5, 0.0])
    cb_dt.ax.tick_params(labelsize=7.8)

    pos_v0 = ax_v0.get_position()
    pos_v1 = ax_v1.get_position()
    cax_vm = fig.add_axes([pos_v1.x1 + 0.010, pos_v1.y0 + 0.015, 0.011, (pos_v0.y1 - pos_v1.y0) - 0.030])
    sm_vm = ScalarMappable(norm=Normalize(vmin=vm_clim[0], vmax=vm_clim[1]), cmap=cmap_vm)
    cb_vm = fig.colorbar(sm_vm, cax=cax_vm, extend="max")
    cb_vm.set_label(r"Von Mises 应力 $\sigma_{\mathrm{VM}}\ (\mathrm{MPa})$", fontsize=8.6, labelpad=4)
    cb_vm.set_ticks([0, 30, 60, 90, 120] if abs(vm_clim[1] - 120.0) < 1e-6 else np.linspace(vm_clim[0], vm_clim[1], 5))
    cb_vm.ax.tick_params(labelsize=7.8)

    # ---------- 右上 (d)：各核心承力构件 p99.5 应力利用率与壁厚变化对照 ----------
    x_idx = np.arange(len(comp_init))
    w_bar = 0.34
    p995_0 = [r["p995_aw_mpa"] for r in comp_init]
    p995_1 = [r["p995_aw_mpa"] for r in comp_opt]
    labels = [r["label"] for r in comp_init]

    ax_bar.bar(x_idx - w_bar / 2, p995_0, width=w_bar, color=C_BLUE, alpha=0.86, edgecolor="#1b4965", lw=0.6, label=r"Init-S 面积加权 $p_{99.5}$")
    ax_bar.bar(x_idx + w_bar / 2, p995_1, width=w_bar, color=C_ORANGE, alpha=0.88, edgecolor="#9c4221", lw=0.6, label=r"Opt-S 面积加权 $p_{99.5}$")
    ax_bar.axhline(sigma_allow_mpa, color=C_RED, ls="--", lw=1.25, label=rf"许用应力 $\sigma_{{\mathrm{{allow}}}} = {sigma_allow_mpa:.1f}\ \mathrm{{MPa}}$")

    # 在柱顶标注 Δt（mm）或固定标识，一眼对应壁厚迁移与应力释放
    dt_tag_map = {
        "wr_spar": f"{group_dt_stats['wr']['rel_change_pct']:+.0f}%",
        "wr_rib": f"{group_dt_stats['wr']['rel_change_pct']:+.0f}%",
        "wi": f"{group_dt_stats['wi']['rel_change_pct']:+.0f}%",
        "wo": f"{group_dt_stats['wo']['rel_change_pct']:+.0f}%",
        "tail": f"{group_dt_stats['tail']['rel_change_pct']:+.0f}%",
        "vtail_spar": "固定",
        "rudder": "固定",
    }
    for xi, (spec, v0, v1) in enumerate(zip(comp_init, p995_0, p995_1)):
        tag = dt_tag_map[spec["key"]]
        y_top = max(v0, v1) + 5.0
        ax_bar.text(xi, y_top, f"{v1:.0f}\n({tag})", ha="center", va="bottom", fontsize=7.3, color="#243b53")

    ax_bar.set_xticks(x_idx, labels, fontsize=8.0)
    ax_bar.set_ylabel(r"面积加权 $p_{99.5}$ 等效应力 ($\mathrm{MPa}$)")
    ax_bar.set_ylim(0.0, sigma_allow_mpa * 1.13)
    ax_bar.set_title(r"(d) 各核心承力分区壁厚缩放与 $2.5g$ 应力利用率对比", fontsize=10.0, loc="left", pad=6)
    ax_bar.legend(loc="upper right", fontsize=8.0, ncol=1, framealpha=0.94)

    # ---------- 右下 (e)：沿展向站位 y 的主翼梁腹板与外蒙皮 VM 应力剖面 ----------
    ax_span.axvspan(RIGHT_AILERON_SPAN_M[0], RIGHT_AILERON_SPAN_M[1], color="#e8eef5", alpha=0.45, zorder=0, label="副翼展向区段")
    ax_span.axvline(OUTER_WING_Y_ROOT_M, color=C_GRAY, ls=":", lw=1.25, zorder=1)
    ax_span.plot(span_spar_init["y_m"], span_spar_init["vm_p95_mpa"], "--s", color=C_BLUE, lw=1.55, ms=4.2, label=r"Init-S 主梁腹板 ($p_{95}$)")
    ax_span.plot(span_spar_opt["y_m"], span_spar_opt["vm_p95_mpa"], "-s", color=C_ORANGE, lw=1.85, ms=4.5, label=r"Opt-S 主梁腹板 ($p_{95}$)")
    ax_span.fill_between(
        span_spar_init["y_m"],
        span_spar_init["vm_p95_mpa"],
        span_spar_opt["vm_p95_mpa"],
        color=C_ORANGE,
        alpha=0.13,
    )
    ax_span.plot(span_skin_init["y_m"], span_skin_init["vm_p95_mpa"], "--o", color=C_NAVY, lw=1.35, ms=3.8, alpha=0.85, label=r"Init-S 翼面外蒙皮 ($p_{95}$)")
    ax_span.plot(span_skin_opt["y_m"], span_skin_opt["vm_p95_mpa"], "-o", color=C_TEAL, lw=1.65, ms=4.0, label=r"Opt-S 翼面外蒙皮 ($p_{95}$)")

    ax_span.annotate(
        "折角次级承载峰\n外翼 $-48.6\\%$ 减薄起点",
        xy=(4.95, float(np.interp(4.95, span_spar_opt["y_m"], span_spar_opt["vm_p95_mpa"]))),
        xytext=(5.12, 82.0),
        fontsize=7.8,
        color="#243b53",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#b8c2cc", alpha=0.92, lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#3b4754", lw=0.9),
    )
    ax_span.text(OUTER_WING_Y_ROOT_M - 0.08, 6.0, r"折角 $y=4.80\ \mathrm{m}$", ha="right", va="bottom", fontsize=7.8, color=C_GRAY)
    ax_span.set_xlabel(r"右翼展向站位 $y\ (\mathrm{m})$")
    ax_span.set_ylabel(r"展向分区 $p_{95}$ Von Mises 应力 ($\mathrm{MPa}$)")
    ax_span.set_xlim(1.80, 7.30)
    ax_span.set_ylim(0.0, 178.0)
    ax_span.set_title(r"(e) 翼盒主梁腹板与外蒙皮展向 Von Mises 应力分布剖面", fontsize=10.0, loc="left", pad=6)
    ax_span.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.94)

    fig.suptitle(
        rf"Init-S 与 Opt-S 结构壁厚重分配及 $2.5g$ 应力传载路径对照（$\mathrm{{Ma}}=1.4$，固定 $\Lambda_o = {sweep_deg:.2f}^\circ$，$x_w = 6.61\ \mathrm{{m}}$，$\Delta m_{{\mathrm{{struct}}}} = -1081.0\ \mathrm{{kg}}$）",
        fontsize=11.4,
        y=0.976,
    )
    return fig


def build_figure2_composite(
    imgs: dict[str, np.ndarray],
    prof_init: dict[str, Any],
    prof_opt: dict[str, Any],
    eta_init: dict[str, float],
    eta_opt: dict[str, float],
    *,
    disp_scale: float,
    sweep_deg: float,
) -> plt.Figure:
    """拼装第 4 章图件 2：左双视角 3D 变形半透明叠合 + 右展向挠度 w(y) 与纯弹性扭转 Δθ_ae(y) 曲线。"""
    fig = plt.figure(figsize=(14.8, 9.2), facecolor="white")
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.12, 1.0],
        height_ratios=[1.05, 1.0],
        left=0.025,
        right=0.975,
        top=0.915,
        bottom=0.072,
        wspace=0.19,
        hspace=0.28,
    )

    ax_full = fig.add_subplot(gs[0, 0])
    ax_tip = fig.add_subplot(gs[1, 0])
    ax_w = fig.add_subplot(gs[0, 1])
    ax_tw = fig.add_subplot(gs[1, 1], sharex=ax_w)

    # ---------- 左上 (a) & 左下 (b)：PyVista 3D 变形叠合场 ----------
    for ax, im, title in (
        (ax_full, imgs["full_overlay"], rf"(a) 全机三维静气弹变形叠合（位移放大 ${disp_scale:g}\times$，已扣除翼根刚体平动）"),
        (ax_tip, imgs["tip_zoom"], rf"(b) 右外翼与翼尖后视局部放大（${disp_scale:g}\times$，弯曲上翘与前缘下俯洗流间隙）"),
    ):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#d0d7de")
            sp.set_linewidth(0.8)
        ax.set_title(title, fontsize=9.8, loc="left", pad=5)

    # 在左侧图件底部统一图例条（清晰对应灰线框、蓝 Init-S、橙红 Opt-S）
    mesh_handles = [
        Line2D([], [], color="#52606d", lw=1.6, label="未变形基准线框"),
        Patch(facecolor=C_BLUE, edgecolor="#1a4971", alpha=0.55, label=r"Init-S（$x_{s0}$）变形网格"),
        Patch(facecolor=C_ORANGE, edgecolor="#a83219", alpha=0.60, label=r"Opt-S（$x_s^{S*}$）变形网格"),
    ]
    ax_full.legend(handles=mesh_handles, loc="lower left", fontsize=7.9, ncol=3, framealpha=0.94, bbox_to_anchor=(0.01, 0.01))

    w_tip_0 = float(prof_init["w_mm"][-1])
    w_tip_1 = float(prof_opt["w_mm"][-1])
    tw_tip_0 = float(prof_init["twist_deg"][-1])
    tw_tip_1 = float(prof_opt["twist_deg"][-1])
    tip_anchor = imgs.get("tip_anchor", (0.28, 0.56))
    ax_tip.annotate(
        f"翼尖垂向差 $\\Delta w = +{w_tip_1 - w_tip_0:.1f}\\ \\mathrm{{mm}}$\n纯弹性洗流 ${tw_tip_0:.3f}^\\circ \\to {tw_tip_1:.3f}^\\circ$",
        xy=tip_anchor,
        xycoords="axes fraction",
        xytext=(0.54, 0.05),
        textcoords="axes fraction",
        fontsize=8.0,
        color="#1f2933",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#b8c2cc", alpha=0.94, lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#3b4754", lw=1.0, connectionstyle="arc3,rad=0.14"),
    )

    # ---------- 右上 (c)：展向弯曲挠度 w(y) ----------
    y0, w0 = prof_init["y_m"], prof_init["w_mm"]
    y1, w1 = prof_opt["y_m"], prof_opt["w_mm"]
    ax_w.axvspan(RIGHT_AILERON_SPAN_M[0], RIGHT_AILERON_SPAN_M[1], color="#e8eef5", alpha=0.45, zorder=0, label="副翼展向区段")
    ax_w.axvline(OUTER_WING_Y_ROOT_M, color=C_GRAY, ls=":", lw=1.25, zorder=1)
    ax_w.plot(y0, w0, "--s", color=C_BLUE, lw=1.65, ms=4.2, label=r"Init-S（$x_{s0}$）")
    ax_w.plot(y1, w1, "-o", color=C_ORANGE, lw=1.95, ms=4.5, label=r"Opt-S（$x_s^{S*}$）")
    ax_w.fill_between(y0, w0, w1, color=C_ORANGE, alpha=0.16, label=r"轻量化增量 $\Delta w(y)$")

    ax_w.annotate(
        rf"翼尖：$+{w_tip_1 - w_tip_0:.1f}\ \mathrm{{mm}}$（仍 $\ll 360\ \mathrm{{mm}}$ 限值）",
        xy=(float(y1[-1]), w_tip_1),
        xytext=(4.90, w_tip_1 * 0.90),
        ha="right",
        fontsize=8.0,
        color="#8a2c12",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e2b4a3", alpha=0.93, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
    )
    ax_w.text(OUTER_WING_Y_ROOT_M + 0.07, 4.0, r"折角 $y=4.80\ \mathrm{m}$", ha="left", va="bottom", fontsize=7.9, color=C_GRAY)
    ax_w.set_ylabel(r"相对翼根弯曲挠度 $w(y)\ (\mathrm{mm})$")
    ax_w.set_ylim(-2.0, max(w_tip_1, w_tip_0) * 1.16)
    ax_w.set_title(r"(c) 共享外蒙皮展向弯曲挠度 $w(y)$ 分布（$2.5g$）", fontsize=9.8, loc="left", pad=5)
    ax_w.legend(loc="upper left", fontsize=8.0, framealpha=0.94)

    # ---------- 右下 (d)：展向纯弹性扭转角 Δθ_ae(y) + 同源静舵效保持率角标插图 ----------
    tw0, tw1 = prof_init["twist_deg"], prof_opt["twist_deg"]
    ax_tw.axvspan(RIGHT_AILERON_SPAN_M[0], RIGHT_AILERON_SPAN_M[1], color="#e8eef5", alpha=0.45, zorder=0)
    ax_tw.axhline(0.0, color="#8795a1", ls="-", lw=0.8, zorder=1)
    ax_tw.axvline(OUTER_WING_Y_ROOT_M, color=C_GRAY, ls=":", lw=1.25, zorder=1)
    ax_tw.plot(y0, tw0, "--s", color=C_BLUE, lw=1.65, ms=4.2, label=r"Init-S 纯弹性扭转")
    ax_tw.plot(y1, tw1, "-o", color=C_ORANGE, lw=1.95, ms=4.5, label=r"Opt-S 纯弹性扭转")
    ax_tw.fill_between(y0, tw0, tw1, color=C_ORANGE, alpha=0.16, label=r"洗流增量 $\delta(\Delta\theta_{\mathrm{ae}})$")

    ax_tw.set_xlabel(r"右翼展向站位 $y\ (\mathrm{m})$")
    ax_tw.set_ylabel(r"纯弹性扭转角 $\Delta\theta_{\mathrm{ae}}(y)\ (^\circ)$")
    ax_tw.set_xlim(1.80, 7.32)
    tw_min = min(float(np.min(tw0)), float(np.min(tw1)))
    ax_tw.set_ylim(tw_min * 1.24, 0.045)
    ax_tw.set_title(r"(d) 展向纯弹性负扭转（洗流）$\Delta\theta_{\mathrm{ae}}(y)$ 与高动压静舵效保持率", fontsize=9.8, loc="left", pad=5)
    ax_tw.legend(loc="upper right", fontsize=7.9, framealpha=0.94)

    # 在左下空旷区嵌入紧凑同源静舵效保持率柱状插图（显式 bbox 内移，彻底避开主纵轴刻度）
    ax_in = inset_axes(
        ax_tw,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.11, 0.12, 0.41, 0.43),
        bbox_transform=ax_tw.transAxes,
        borderpad=0.0,
    )
    ch_labels = [r"$\eta_{\delta_e}$", r"$\eta_{\delta_a}$", r"$\eta_{\delta_r}$"]
    vals_0 = [eta_init["eta_de"], eta_init["eta_da"], eta_init["eta_dr"]]
    vals_1 = [eta_opt["eta_de"], eta_opt["eta_da"], eta_opt["eta_dr"]]
    xi = np.arange(3)
    ax_in.bar(xi - 0.18, vals_0, width=0.34, color=C_BLUE, alpha=0.86)
    ax_in.bar(xi + 0.18, vals_1, width=0.34, color=C_ORANGE, alpha=0.88)
    for k, (v0, v1) in enumerate(zip(vals_0, vals_1)):
        ax_in.text(k + 0.18, v1 + 0.004, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.7, color="#8a2c12")
    ax_in.set_xticks(xi, ch_labels, fontsize=8.0)
    ax_in.set_ylim(0.90, 1.028)
    ax_in.set_yticks([0.92, 0.96, 1.00])
    ax_in.tick_params(axis="y", labelsize=6.9, pad=2)
    ax_in.set_title("同源高动压静舵效（门禁 $\\geq 0.60$）", fontsize=7.4, pad=3)
    ax_in.patch.set_facecolor("white")
    ax_in.patch.set_alpha(0.97)
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(False)

    fig.suptitle(
        rf"Init-S 与 Opt-S 静气弹三维变形叠合及展向弯曲—洗流分布（$\mathrm{{Ma}}=1.4$，固定 $\Lambda_o = {sweep_deg:.2f}^\circ$，$\bar{{q}} = 22.65\ \mathrm{{kPa}}$）",
        fontsize=11.4,
        y=0.968,
    )
    return fig


def layout_qa_composite_figure(fig: plt.Figure, *, check_text_overlaps: bool = True) -> dict[str, Any]:
    """检测复合图可见文本画布越界、文本重叠及图例压占其他坐标轴（允许子图内嵌图例位于自身空旷区）。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        for axis_obj, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(lim)
            for tick in axis_obj.get_major_ticks() + axis_obj.get_minor_ticks():
                if not (lo - 1e-9 <= tick.get_loc() <= hi + 1e-9):
                    excluded.add(tick.label1)
                    excluded.add(tick.label2)
    texts = [t for t in fig.findobj(Text) if t not in excluded and t.get_visible() and t.get_text().strip()]

    def _bounds(t):
        patch = t.get_bbox_patch()
        return patch.get_window_extent(renderer) if patch is not None else t.get_window_extent(renderer)

    outside: list[str] = []
    for t in texts:
        b = _bounds(t)
        if not (fig.bbox.x0 - 3 <= b.x0 and b.x1 <= fig.bbox.x1 + 3 and fig.bbox.y0 - 3 <= b.y0 and b.y1 <= fig.bbox.y1 + 3):
            outside.append(t.get_text())

    overlaps: list[tuple[str, str]] = []
    if check_text_overlaps:
        for i, a in enumerate(texts):
            ba = _bounds(a)
            if ba.width == 0 or ba.height == 0:
                continue
            for b in texts[i + 1 :]:
                bb = _bounds(b)
                inter = Bbox.intersection(ba, bb)
                if inter is not None and inter.width > 1.5 and inter.height > 1.5:
                    overlaps.append((a.get_text(), b.get_text()))

    leg_other_ax = 0
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(renderer)
        for other in fig.axes:
            if other is ax:
                continue
            if lb.overlaps(other.bbox):
                leg_other_ax += 1

    if outside or overlaps or leg_other_ax:
        raise ValueError(
            f"复合图布局 QA 未通过：画布外={outside}，文本重叠={overlaps}，图例跨轴重叠={leg_other_ax}"
        )
    return {
        "status": "PASSED",
        "visible_texts": len(texts),
        "outside": 0,
        "overlaps": 0,
        "legend_other_axes": 0,
    }


def _update_file_manifest(out_dir: Path, dpi: int) -> None:
    """幂等补充 `results_analysis/文件说明.txt`，不破坏既有历史说明。"""
    manifest = out_dir / "文件说明.txt"
    if not manifest.is_file():
        return
    txt = manifest.read_text(encoding="utf-8")
    additions: list[str] = []
    entries = [
        (
            f"{FIG1_STEM}.png",
            f"{FIG1_STEM}.png / .pdf — 已生成（{dpi} DPI；Init-S 与 Opt-S 同 Λ_o 纯结构轻量化壁厚变化 Δt 与原生 SOL 101 2.5g Von Mises 应力左场右曲线复合图）",
        ),
        (
            f"{FIG2_STEM}.png",
            f"{FIG2_STEM}.png / .pdf — 已生成（{dpi} DPI；Init-S 与 Opt-S 同 Λ_o 静气弹三维变形叠合、展向挠度 w(y)、纯弹性洗流 Δθ_ae(y) 与同源高动压静舵效复合图）",
        ),
        (
            SUMMARY_JSON_NAME,
            f"{SUMMARY_JSON_NAME}：Init-S vs. Opt-S 同源壁厚重分配、分构件 p99.5 应力、展向剖面、高动压舵效与 SOL 103 模态留口汇总 JSON。",
        ),
    ]
    for key, line in entries:
        if key not in txt:
            additions.append(line)
    if additions:
        manifest.write_text(txt.rstrip() + "\n" + "\n".join(additions) + "\n", encoding="utf-8")


def generate_init_vs_opt_figures(
    *,
    init_dir: Path = DEFAULT_INIT_DIR,
    opt_dir: Path = DEFAULT_OPT_DIR,
    step8_summary_json: Path = DEFAULT_STEP8_SUMMARY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    mach: float = 1.4,
    subcase_id: int | None = None,
    disp_scale: float = 20.0,
    vm_vmax_mpa: float = 120.0,
    n_span_bins: int = 24,
    dpi: int = 300,
    load_modal_hook: bool = True,
) -> dict[str, Any]:
    """执行端到端只读提取、PyVista 离屏渲染、Matplotlib 复合排布、布局 QA 与产物落盘。"""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("dpi 必须为正整数。")
    _require(disp_scale > 0.0, "disp_scale 必须为正数。")
    _require(vm_vmax_mpa > 0.0, "vm_vmax_mpa 必须为正数。")
    _require(n_span_bins >= 8, "n_span_bins 至少为 8。")

    fc = next((c for c in FLIGHT_CONDITIONS_V2 if abs(c.mach - float(mach)) < 1e-6), None)
    _require(fc is not None, f"不支持的马赫数 {mach}，可选值：{[c.mach for c in FLIGHT_CONDITIONS_V2]}")

    init_dir = Path(init_dir)
    opt_dir = Path(opt_dir)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 读取并校验同拓扑 BDF 与壁厚差
    mesh_init = load_structure_mesh_data(init_dir / "structure.bdf")
    mesh_opt = load_structure_mesh_data(opt_dir / "structure.bdf")
    max_geom_diff_m = verify_same_topology(mesh_init, mesh_opt)
    delta_t_mm, group_dt_stats = compute_thickness_delta(mesh_init, mesh_opt)

    # 2. 读取原生 SOL 101 2.5g 位移与应力
    f_init = load_sol101_fields(init_dir / "sol101_2p5g" / "main_sol101.op2", mesh_init, subcase_id=subcase_id, e_ratio=fc.e_ratio)
    f_opt = load_sol101_fields(opt_dir / "sol101_2p5g" / "main_sol101.op2", mesh_opt, subcase_id=subcase_id, e_ratio=fc.e_ratio)

    # 3. 读取 step8_backsubstitution_summary.json 中的同源几何参数与静气弹舵效
    step8_path = Path(step8_summary_json)
    _require(step8_path.is_file(), f"缺少 Step 8 汇总 JSON：{step8_path}")
    step8 = json.loads(step8_path.read_text(encoding="utf-8"))
    nc = step8["native_configs"]
    init_key, opt_key = init_dir.name, opt_dir.name
    _require(init_key in nc and opt_key in nc, f"step8 汇总缺少配置键：{init_key} 或 {opt_key}")
    rec_init = nc[init_key]["per_mach"][fc.name]
    rec_opt = nc[opt_key]["per_mach"][fc.name]
    x_m = [float(v) for v in nc[opt_key]["x_m"]]
    sweep_deg = float(hl_mm_to_sweep_deg(x_m[2]))

    eta_init = {
        "eta_de": float(rec_init["eta_de"]),
        "eta_da": float(rec_init["eta_da"]),
        "eta_dr": float(rec_init["eta_dr_caero"]),
    }
    eta_opt = {
        "eta_de": float(rec_opt["eta_de"]),
        "eta_da": float(rec_opt["eta_da"]),
        "eta_dr": float(rec_opt["eta_dr_caero"]),
    }

    # 4. 保留原生 SOL 103 模态解析接口（仅写 summary JSON，不在主图叠字）
    modal_summary: dict[str, Any] = {"enabled": bool(load_modal_hook)}
    if load_modal_hook:
        m0 = load_sol103_modal_hook(init_dir / "sol103" / "main_sol103.op2", mesh_init, n_elastic=6)
        m1 = load_sol103_modal_hook(opt_dir / "sol103" / "main_sol103.op2", mesh_opt, n_elastic=6)
        modal_summary["init_s"] = {k: v for k, v in m0.items() if k != "mode_shapes"}
        modal_summary["opt_s"] = {k: v for k, v in m1.items() if k != "mode_shapes"}

    # 5. 计算分构件应力与展向曲线（含左右镜像一致性自检）
    comp_init = compute_component_stress_stats(mesh_init, f_init["elem_vm_mpa"], fc.sigma_allow_mpa)
    comp_opt = compute_component_stress_stats(mesh_opt, f_opt["elem_vm_mpa"], fc.sigma_allow_mpa)
    span_spar_init = extract_spanwise_stress_profile(mesh_init, f_init["elem_vm_mpa"], pids=[WING_SPAR_WEB_PID], n_bins=20, side="right")
    span_spar_opt = extract_spanwise_stress_profile(mesh_opt, f_opt["elem_vm_mpa"], pids=[WING_SPAR_WEB_PID], n_bins=20, side="right")
    span_skin_init = extract_spanwise_stress_profile(mesh_init, f_init["elem_vm_mpa"], pids=sorted(RIGHT_WING_SKIN_PIDS), n_bins=20, side="right")
    span_skin_opt = extract_spanwise_stress_profile(mesh_opt, f_opt["elem_vm_mpa"], pids=sorted(RIGHT_WING_SKIN_PIDS), n_bins=20, side="right")

    prof_init = extract_spanwise_deflection_and_twist(mesh_init, f_init["disp_m"], n_bins=n_span_bins, side="right")
    prof_opt = extract_spanwise_deflection_and_twist(mesh_opt, f_opt["disp_m"], n_bins=n_span_bins, side="right")
    prof_opt_left = extract_spanwise_deflection_and_twist(mesh_opt, f_opt["disp_m"], n_bins=n_span_bins, side="left")
    lr_w_max_diff_mm = float(np.max(np.abs(prof_opt["w_mm"] - prof_opt_left["w_mm"])))
    lr_tw_max_diff_deg = float(np.max(np.abs(prof_opt["twist_deg"] - prof_opt_left["twist_deg"])))

    # 6. PyVista/VTK 离屏渲染三维场图
    fig1_imgs = render_figure1_pyvista_panels(
        mesh_opt,
        delta_t_mm,
        f_init["elem_vm_mpa"],
        f_opt["elem_vm_mpa"],
        dt_clim=(-3.5, 0.0),
        vm_clim=(0.0, float(vm_vmax_mpa)),
    )
    fig2_imgs = render_figure2_pyvista_panels(
        mesh_opt,
        f_init["disp_m"],
        f_opt["disp_m"],
        disp_scale=float(disp_scale),
    )

    # 7. Matplotlib 复合拼装 + 严格布局 QA + PNG/PDF 导出
    configure_thesis_cn_style()
    qa_results: dict[str, Any] = {}
    export_meta: dict[str, Any] = {}

    fig1 = build_figure1_composite(
        fig1_imgs,
        group_dt_stats,
        comp_init,
        comp_opt,
        span_spar_init,
        span_spar_opt,
        span_skin_init,
        span_skin_opt,
        sigma_allow_mpa=fc.sigma_allow_mpa,
        sweep_deg=sweep_deg,
        dt_clim=(-3.5, 0.0),
        vm_clim=(0.0, float(vm_vmax_mpa)),
    )
    try:
        fig1.set_dpi(dpi)
        apply_times_ticks(fig1)
        qa_results[FIG1_STEM] = layout_qa_composite_figure(fig1, check_text_overlaps=True)
        p1_png = out_dir / f"{FIG1_STEM}.png"
        p1_pdf = out_dir / f"{FIG1_STEM}.pdf"
        fig1.savefig(p1_png, dpi=dpi, facecolor="white")
        fig1.savefig(p1_pdf, facecolor="white")
        export_meta[FIG1_STEM] = {
            "png": str(p1_png),
            "pdf": str(p1_pdf),
            "png_kb": round(p1_png.stat().st_size / 1024.0, 1),
            "pdf_kb": round(p1_pdf.stat().st_size / 1024.0, 1),
        }
    finally:
        plt.close(fig1)

    fig2 = build_figure2_composite(
        fig2_imgs,
        prof_init,
        prof_opt,
        eta_init,
        eta_opt,
        disp_scale=float(disp_scale),
        sweep_deg=sweep_deg,
    )
    try:
        fig2.set_dpi(dpi)
        apply_times_ticks(fig2)
        qa_results[FIG2_STEM] = layout_qa_composite_figure(fig2, check_text_overlaps=True)
        p2_png = out_dir / f"{FIG2_STEM}.png"
        p2_pdf = out_dir / f"{FIG2_STEM}.pdf"
        fig2.savefig(p2_png, dpi=dpi, facecolor="white")
        fig2.savefig(p2_pdf, facecolor="white")
        export_meta[FIG2_STEM] = {
            "png": str(p2_png),
            "pdf": str(p2_pdf),
            "png_kb": round(p2_png.stat().st_size / 1024.0, 1),
            "pdf_kb": round(p2_pdf.stat().st_size / 1024.0, 1),
        }
    finally:
        plt.close(fig2)

    summary = {
        "schema": "ch4_v2_init_vs_opt_struct_figures_v1",
        "status": "PASS",
        "comparison_pair": {
            "init_s_dir": str(init_dir.resolve()),
            "opt_s_dir": str(opt_dir.resolve()),
            "init_s_key": init_key,
            "opt_s_key": opt_key,
            "mach": fc.mach,
            "height_km": fc.height_km,
            "q_pa": fc.q_pa,
            "e_ratio": fc.e_ratio,
            "sigma_allow_mpa": fc.sigma_allow_mpa,
            "x_m_sf_tw_hl": x_m,
            "Lambda_o_deg": round(sweep_deg, 4),
            "x_w_m": float(nc[opt_key]["x_ns_m"]),
            "max_geometry_mismatch_m": max_geom_diff_m,
            "bare_mass_init_kg": float(nc[init_key]["mass_properties"]["bare_mass_kg"]),
            "bare_mass_opt_kg": float(nc[opt_key]["mass_properties"]["bare_mass_kg"]),
            "delta_bare_mass_kg": float(
                nc[opt_key]["mass_properties"]["bare_mass_kg"] - nc[init_key]["mass_properties"]["bare_mass_kg"]
            ),
        },
        "thickness_redistribution": group_dt_stats,
        "component_stress_2p5g": {
            "init_s": comp_init,
            "opt_s": comp_opt,
        },
        "spanwise_aeroelastic_2p5g": {
            "disp_scale_3d": float(disp_scale),
            "y_kink_m": float(OUTER_WING_Y_ROOT_M),
            "lr_symmetry_check_opt": {
                "max_w_diff_mm": round(lr_w_max_diff_mm, 6),
                "max_twist_diff_deg": round(lr_tw_max_diff_deg, 6),
            },
            "init_s": {
                "y_m": [round(float(v), 4) for v in prof_init["y_m"]],
                "w_mm": [round(float(v), 4) for v in prof_init["w_mm"]],
                "twist_deg": [round(float(v), 5) for v in prof_init["twist_deg"]],
            },
            "opt_s": {
                "y_m": [round(float(v), 4) for v in prof_opt["y_m"]],
                "w_mm": [round(float(v), 4) for v in prof_opt["w_mm"]],
                "twist_deg": [round(float(v), 5) for v in prof_opt["twist_deg"]],
            },
        },
        "control_effectiveness_same_source": {
            "init_s": eta_init,
            "opt_s": eta_opt,
        },
        "sol103_modal_hook": modal_summary,
        "layout_qa": qa_results,
        "exports": export_meta,
    }
    (out_dir / SUMMARY_JSON_NAME).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _update_file_manifest(out_dir, dpi)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m Nastran.ch4_plot_init_vs_opt_struct",
        description="生成第 4 章 Init-S vs. Opt-S（固定 Λ_o）三维场图与定量曲线同源复合图（只读，不调用求解器）。",
    )
    ap.add_argument("--init-dir", type=Path, default=DEFAULT_INIT_DIR, help="Init-S 算例目录（含 structure.bdf 与 sol101_2p5g/main_sol101.op2）。")
    ap.add_argument("--opt-dir", type=Path, default=DEFAULT_OPT_DIR, help="Opt-S 算例目录（含 structure.bdf 与 sol101_2p5g/main_sol101.op2）。")
    ap.add_argument("--step8-summary", type=Path, default=DEFAULT_STEP8_SUMMARY, help="Step 8 回代汇总 JSON（提取同源几何参数与静气弹舵效）。")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="图件与汇总 JSON 输出目录。")
    ap.add_argument("--mach", type=float, default=1.4, choices=[0.6, 1.4, 4.0, 8.0, 12.0], help="目标代表马赫数（默认 1.4）。")
    ap.add_argument("--subcase", type=int, default=None, help="SOL 101 OP2 子工况编号（默认取首个子工况）。")
    ap.add_argument("--disp-scale", type=float, default=20.0, help="图件 2 三维变形放大比例尺（默认 20.0）。")
    ap.add_argument("--vm-vmax", type=float, default=120.0, help="图件 1 Von Mises 统一色标上限（MPa，默认 120.0）。")
    ap.add_argument("--n-span-bins", type=int, default=24, help="图件 2 右翼外蒙皮展向剖面分箱数（默认 24，最小 8）。")
    ap.add_argument("--dpi", type=int, default=300, help="PNG 导出分辨率（DPI，正整数，默认 300）。")
    ap.add_argument("--skip-modal-hook", action="store_true", help="跳过 SOL 103 模态 OP2 留口读取。")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    summary = generate_init_vs_opt_figures(
        init_dir=args.init_dir,
        opt_dir=args.opt_dir,
        step8_summary_json=args.step8_summary,
        output_dir=args.output_dir,
        mach=args.mach,
        subcase_id=args.subcase,
        disp_scale=args.disp_scale,
        vm_vmax_mpa=args.vm_vmax,
        n_span_bins=args.n_span_bins,
        dpi=args.dpi,
        load_modal_hook=not args.skip_modal_hook,
    )
    print(json.dumps(summary["exports"], ensure_ascii=False, indent=2))
    print("Layout QA:", json.dumps(summary["layout_qa"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
