"""Extract symmetry-plane (y=0) surface Cp curves and plot via OriginPro COM.

Intersects the vehicle fuselage surface mesh with plane y = y0, reconstructs
area-weighted nodal pressures, splits the closed contour at the nose leading
edge into Upper (leeward) and Lower (windward) branches while excluding the
vertical aft base wall, exports tidy/wide CSV tables, and drives OriginPro via
COM (Origin.ApplicationSI) to save an editable .opju project plus 600 DPI
publication-ready PNG figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from DOE_Calcu_process.plot_fluent_tecplot_flowfield import (
    DEFAULT_CONDITIONS_DIR,
    FlowReference,
    parse_flow_reference,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "output" / "MA37_Ma0p6_origin_y0_cp"

# Journal-grade colorblind-safe palette (RGB tuples): AoA 0° Blue, 5° Teal-Green, 15° Crimson
AOA_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 90, 181),
    (0, 150, 105),
    (213, 38, 38),
)


@dataclass(frozen=True)
class BranchProfile:
    branch: str  # "Upper" or "Lower"
    x_raw: np.ndarray
    z_raw: np.ndarray
    x_over_l: np.ndarray
    pressure_pa: np.ndarray
    cp: np.ndarray


@dataclass(frozen=True)
class CaseY0Profile:
    case_name: str
    flow_ref: FlowReference
    x_nose: float
    x_tail: float
    length_fus: float
    upper: BranchProfile
    lower: BranchProfile


def read_zone_tri_mesh(dat_path: Path, target_zone: str = "fuslage") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read (xs, ys, zs, cell_pressures, triangles) for a named FETriangle zone."""
    lines = dat_path.read_text(encoding="latin1").splitlines()
    i = 0
    pattern = re.compile(r'\s*ZONE\s+T="([^"]+)"', re.IGNORECASE)
    while i < len(lines):
        m = pattern.match(lines[i])
        if m and m.group(1).lower() == target_zone.lower():
            i += 1
            nodes = elems = 0
            while i < len(lines) and not lines[i].strip().startswith("DT="):
                m2 = re.search(r"Nodes=(\d+),\s*Elements=(\d+)", lines[i])
                if m2:
                    nodes, elems = int(m2.group(1)), int(m2.group(2))
                i += 1
            i += 1  # skip DT=
            vals: list[float] = []
            need = 3 * nodes + elems
            while i < len(lines) and len(vals) < need:
                vals.extend(float(tok) for tok in lines[i].split())
                i += 1
            conn: list[list[int]] = []
            while len(conn) < elems and i < len(lines):
                parts = lines[i].split()
                if len(parts) == 3 and all(tok.isdigit() for tok in parts):
                    conn.append([int(tok) - 1 for tok in parts])
                    i += 1
                else:
                    break
            if len(vals) < need or len(conn) != elems or nodes <= 0:
                raise ValueError(f"分区 {target_zone} 网格数据不完整：{dat_path}")
            arr = np.asarray(vals[:need], dtype=float)
            xs = arr[:nodes]
            ys = arr[nodes : 2 * nodes]
            zs = arr[2 * nodes : 3 * nodes]
            ps = arr[3 * nodes : 3 * nodes + elems]
            tris = np.asarray(conn, dtype=int)
            return xs, ys, zs, ps, tris
        i += 1
    raise ValueError(f"在 {dat_path} 中未找到目标物面分区 '{target_zone}'。")


def reconstruct_nodal_pressure(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, cell_p: np.ndarray, tris: np.ndarray
) -> np.ndarray:
    """Area-weighted finite-volume cell-to-node pressure reconstruction."""
    p0 = np.column_stack([xs[tris[:, 0]], ys[tris[:, 0]], zs[tris[:, 0]]])
    p1 = np.column_stack([xs[tris[:, 1]], ys[tris[:, 1]], zs[tris[:, 1]]])
    p2 = np.column_stack([xs[tris[:, 2]], ys[tris[:, 2]], zs[tris[:, 2]]])
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    num = np.zeros(xs.shape[0], dtype=float)
    den = np.zeros(xs.shape[0], dtype=float)
    for k in range(3):
        np.add.at(num, tris[:, k], areas * cell_p)
        np.add.at(den, tris[:, k], areas)
    return num / np.maximum(den, 1e-30)


def extract_y_plane_cp_profile(
    case_name: str,
    dat_path: Path,
    flow_ref: FlowReference,
    *,
    y_plane: float = 0.0,
    zone_name: str = "fuslage",
    exclude_base_wall: bool = True,
    base_tol_rel: float = 1e-4,
) -> CaseY0Profile:
    """Intersect triangulated surface zone with plane y = y_plane and split Upper/Lower."""
    xs, ys_raw, zs, cell_p, tris = read_zone_tri_mesh(dat_path, target_zone=zone_name)
    ys = ys_raw - y_plane
    node_p = reconstruct_nodal_pressure(xs, ys_raw, zs, cell_p, tris)

    L_raw = float(xs.max() - xs.min())
    if L_raw <= 0:
        raise ValueError(f"{case_name} 物面轴向跨度非正：{L_raw}")
    eps = 1e-9 * max(1.0, L_raw)

    segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    seen_edges: set[tuple[int, int]] = set()

    for a, b, c in tris:
        verts = (int(a), int(b), int(c))
        yv = (float(ys[a]), float(ys[b]), float(ys[c]))
        on_plane = [v for v, yval in zip(verts, yv) if abs(yval) <= eps]
        if len(on_plane) == 2:
            e = (min(on_plane[0], on_plane[1]), max(on_plane[0], on_plane[1]))
            if e not in seen_edges:
                seen_edges.add(e)
                u, v = e
                segments.append(
                    (
                        (float(xs[u]), float(zs[u]), float(node_p[u])),
                        (float(xs[v]), float(zs[v]), float(node_p[v])),
                    )
                )
        elif len(on_plane) == 1:
            v0 = on_plane[0]
            u, w = [v for v in verts if v != v0]
            if (ys[u] < -eps and ys[w] > eps) or (ys[u] > eps and ys[w] < -eps):
                t = float(-ys[u] / (ys[w] - ys[u]))
                xi = float(xs[u] + t * (xs[w] - xs[u]))
                zi = float(zs[u] + t * (zs[w] - zs[u]))
                pi = float(node_p[u] + t * (node_p[w] - node_p[u]))
                segments.append(((float(xs[v0]), float(zs[v0]), float(node_p[v0])), (xi, zi, pi)))
        elif len(on_plane) == 0:
            pts = []
            for u, w in ((a, b), (b, c), (c, a)):
                if (ys[u] < -eps and ys[w] > eps) or (ys[u] > eps and ys[w] < -eps):
                    t = float(-ys[u] / (ys[w] - ys[u]))
                    pts.append(
                        (
                            float(xs[u] + t * (xs[w] - xs[u])),
                            float(zs[u] + t * (zs[w] - zs[u])),
                            float(node_p[u] + t * (node_p[w] - node_p[u])),
                        )
                    )
            if len(pts) == 2:
                segments.append((pts[0], pts[1]))

    if not segments:
        raise ValueError(f"{case_name} 在平面 y={y_plane} 处无物面截交线段。")

    x_max = max(max(s1[0], s2[0]) for s1, s2 in segments)
    base_tol = base_tol_rel * L_raw
    weld_scale = 1e8 / max(L_raw, 1e-3)

    pts_accum: list[list[float]] = []
    pt_counts: list[int] = []
    pt_map: dict[tuple[int, int], int] = {}

    def get_pid(pt: tuple[float, float, float]) -> int:
        key = (int(round(pt[0] * weld_scale)), int(round(pt[1] * weld_scale)))
        if key not in pt_map:
            pid = len(pts_accum)
            pt_map[key] = pid
            pts_accum.append([pt[0], pt[1], pt[2]])
            pt_counts.append(1)
            return pid
        pid = pt_map[key]
        pts_accum[pid][0] += pt[0]
        pts_accum[pid][1] += pt[1]
        pts_accum[pid][2] += pt[2]
        pt_counts[pid] += 1
        return pid

    adj: dict[int, set[int]] = defaultdict(set)
    for s1, s2 in segments:
        if exclude_base_wall and abs(s1[0] - x_max) <= base_tol and abs(s2[0] - x_max) <= base_tol:
            continue
        id1 = get_pid(s1)
        id2 = get_pid(s2)
        if id1 != id2:
            adj[id1].add(id2)
            adj[id2].add(id1)

    all_pts = np.array(
        [[p[0] / c, p[1] / c, p[2] / c] for p, c in zip(pts_accum, pt_counts)],
        dtype=float,
    )

    endpoints = [u for u, nbrs in adj.items() if len(nbrs) == 1]
    if len(endpoints) == 2:
        start = endpoints[0]
    else:
        # Closed loop fallback (when include_base_wall=True): start at aft-most top corner
        start = int(np.argmax(all_pts[:, 0] + 0.01 * all_pts[:, 1]))

    chain = [start]
    visited = {start}
    cur = start
    while True:
        nxt = [w for w in adj[cur] if w not in visited]
        if not nxt:
            break
        # If multiple unvisited neighbors exist, pick nearest in (x, z)
        if len(nxt) > 1:
            cur_xy = all_pts[cur, :2]
            nxt.sort(key=lambda w: float(np.sum((all_pts[w, :2] - cur_xy) ** 2)))
        cur = nxt[0]
        visited.add(cur)
        chain.append(cur)

    pts_chain = all_pts[chain]
    if pts_chain.shape[0] < 3:
        raise ValueError(f"{case_name} 提取到的对称面截线点数过少 ({pts_chain.shape[0]})。")

    nose_idx = int(np.argmin(pts_chain[:, 0]))
    b1 = pts_chain[: nose_idx + 1][::-1]
    b2 = pts_chain[nose_idx:]
    if b1[:, 1].mean() >= b2[:, 1].mean():
        up_raw, lo_raw = b1, b2
    else:
        up_raw, lo_raw = b2, b1

    x_nose = float(pts_chain[nose_idx, 0])
    x_tail = float(max(up_raw[-1, 0], lo_raw[-1, 0]))
    length_fus = x_tail - x_nose
    if length_fus <= 0:
        raise ValueError(f"{case_name} 机身归一化参考长度非正：{length_fus}")

    q_inf = flow_ref.dynamic_pressure_pa

    def build_branch(name: str, arr: np.ndarray) -> BranchProfile:
        x_norm = np.clip((arr[:, 0] - x_nose) / length_fus, 0.0, 1.0)
        cp = (arr[:, 2] - flow_ref.pressure_pa) / q_inf
        return BranchProfile(
            branch=name,
            x_raw=arr[:, 0].copy(),
            z_raw=arr[:, 1].copy(),
            x_over_l=x_norm,
            pressure_pa=arr[:, 2].copy(),
            cp=cp,
        )

    return CaseY0Profile(
        case_name=case_name,
        flow_ref=flow_ref,
        x_nose=x_nose,
        x_tail=x_tail,
        length_fus=length_fus,
        upper=build_branch("Upper", up_raw),
        lower=build_branch("Lower", lo_raw),
    )


def discover_and_extract_profiles(
    conditions_dir: Path,
    selected_cases: Sequence[str] | None = None,
    *,
    y_plane: float = 0.0,
    zone_name: str = "fuslage",
    mach_override: float | None = None,
    pressure_override: float | None = None,
    temperature_override: float | None = None,
) -> list[CaseY0Profile]:
    if not conditions_dir.is_dir():
        raise FileNotFoundError(f"工况目录不存在：{conditions_dir}")
    all_dirs = sorted(p for p in conditions_dir.iterdir() if p.is_dir())
    if selected_cases:
        want = set(selected_cases)
        case_dirs = [p for p in all_dirs if p.name in want]
        missing = sorted(want - {p.name for p in case_dirs})
        if missing:
            raise FileNotFoundError(f"未找到指定工况目录：{', '.join(missing)}")
    else:
        case_dirs = [p for p in all_dirs if (p / f"{p.name}.dat").is_file()]
    if not case_dirs:
        raise FileNotFoundError(f"在 {conditions_dir} 下未找到包含表面 .dat 数据的工况目录。")

    profiles: list[CaseY0Profile] = []
    for cdir in case_dirs:
        dat_path = cdir / f"{cdir.name}.dat"
        if not dat_path.is_file():
            raise FileNotFoundError(f"缺少表面压力文件：{dat_path}")
        ref = parse_flow_reference(
            cdir,
            mach_override=mach_override,
            pressure_override=pressure_override,
            temperature_override=temperature_override,
        )
        prof = extract_y_plane_cp_profile(
            cdir.name, dat_path, ref, y_plane=y_plane, zone_name=zone_name
        )
        profiles.append(prof)
    return profiles


def write_profile_csvs(profiles: Sequence[CaseY0Profile], results_dir: Path) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    tidy_path = results_dir / "y0_cp_profiles_tidy.csv"
    wide_path = results_dir / "y0_cp_profiles_wide.csv"

    with tidy_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case_name",
                "mach",
                "aoa_deg",
                "branch",
                "point_index",
                "x_raw",
                "z_raw",
                "x_over_L",
                "pressure_pa",
                "Cp",
            ]
        )
        for prof in profiles:
            for br in (prof.upper, prof.lower):
                for idx in range(br.x_over_l.size):
                    writer.writerow(
                        [
                            prof.case_name,
                            f"{prof.flow_ref.mach:g}",
                            f"{prof.flow_ref.aoa_deg:g}",
                            br.branch,
                            idx,
                            f"{br.x_raw[idx]:.9e}",
                            f"{br.z_raw[idx]:.9e}",
                            f"{br.x_over_l[idx]:.8f}",
                            f"{br.pressure_pa[idx]:.6f}",
                            f"{br.cp[idx]:.8f}",
                        ]
                    )

    # Wide table aligned column-by-column with Origin worksheet
    headers: list[str] = []
    cols: list[np.ndarray] = []
    for prof in profiles:
        tag = f"AoA{prof.flow_ref.aoa_deg:g}".replace(".", "p").replace("-", "m")
        for br in (prof.upper, prof.lower):
            headers.extend([f"{tag}_{br.branch}_x_over_L", f"{tag}_{br.branch}_Cp"])
            cols.extend([br.x_over_l, br.cp])

    max_rows = max((c.size for c in cols), default=0)
    with wide_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in range(max_rows):
            row = []
            for c in cols:
                row.append(f"{c[r]:.8f}" if r < c.size else "")
            writer.writerow(row)

    return tidy_path, wide_path


def compute_common_y_axis(profiles: Sequence[CaseY0Profile], step: float = 0.2) -> tuple[float, float, float]:
    """Compute reversed aerodynamic Cp Y-axis (y_bottom_positive, y_top_negative, step)."""
    all_cp = np.concatenate(
        [np.concatenate([p.upper.cp, p.lower.cp]) for p in profiles]
    )
    cp_min = float(all_cp.min())
    cp_max = float(all_cp.max())
    # Give clean breathing room at top (negative suction peak) and bottom (stagnation peak ~ +1.08)
    y_top = round(math.floor((cp_min - 0.08) / step) * step, 4)
    y_bottom = round(math.ceil((cp_max + 0.08) / step) * step, 4)
    return y_bottom, y_top, step


def set_png_dpi(png_path: Path, dpi: int = 600) -> tuple[int, int]:
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        size = rgb.size
        rgb.save(png_path, format="PNG", dpi=(dpi, dpi))
    return size


def _style_origin_axes_and_export(
    app,
    graph_name: str,
    y_bottom: float,
    y_top: float,
    y_step: float,
    legend_lines: Sequence[str],
    export_dir: Path,
    export_stem: str,
    width_px: int,
    dpi: int,
) -> Path:
    legend_expr = "\r\n".join(legend_lines)
    # Origin legend.x / legend.y anchor near the center-left of the text block in axis data coordinates
    if len(legend_lines) <= 2:
        leg_x = 0.63
        leg_y = y_top + 0.08 * (y_bottom - y_top)
    else:
        leg_x = 0.61
        leg_y = y_top + 0.16 * (y_bottom - y_top)

    cmds = [
        f"win -a {graph_name};",
        "layer.x.from = -0.02; layer.x.to = 1.02; layer.x.inc = 0.2; layer.x.minor = 1;",
        f"layer.y.from = {y_bottom:.6g}; layer.y.to = {y_top:.6g}; layer.y.inc = {y_step:.6g}; layer.y.minor = 1;",
        # Closed 4-side academic frame; bottom & left show tick labels; ticks point inward (1=Major In, 4=Minor In => 5)
        "layer.x.showAxes = 3; layer.y.showAxes = 3;",
        "layer.x.showLabels = 1; layer.y.showLabels = 1;",
        "layer.x.ticks = 5; layer.y.ticks = 5; layer.x2.ticks = 5; layer.y2.ticks = 5;",
        "layer.x.thickness = 1.5; layer.y.thickness = 1.5; layer.x2.thickness = 1.5; layer.y2.thickness = 1.5;",
        'layer.x.label.font = font("Times New Roman"); layer.y.label.font = font("Times New Roman");',
        "layer.x.label.pt = 19; layer.y.label.pt = 19;",
        'xb.text$ = "\\f:Times New Roman(\\i(x) / \\i(L))";',
        'yl.text$ = "\\f:Times New Roman(\\i(C)\\-(p))";',
        "xb.fsize = 22; yl.fsize = 22;",
        f'legend.text$ = "{legend_expr}";',
        "legend.fsize = 16; legend.background = 0; legend.box = 0; legend.frame = 0;",
        f"legend.x = {leg_x:.4f}; legend.y = {leg_y:.4f};",
        (
            f'expGraph type:=png export:=page filename:="{export_stem}" '
            f'path:="{str(export_dir)}" overwrite:=replace tr1.unit:=2 tr1.width:={width_px};'
        ),
    ]
    for cmd in cmds:
        app.Execute(cmd)

    png_path = export_dir / f"{export_stem}.png"
    if not png_path.is_file() or png_path.stat().st_size == 0:
        raise RuntimeError(f"Origin 导出图像失败：{png_path}")
    set_png_dpi(png_path, dpi=dpi)
    return png_path


def render_with_origin(
    profiles: Sequence[CaseY0Profile],
    opju_path: Path,
    results_dir: Path,
    *,
    dpi: int = 600,
    width_px: int = 3600,
) -> dict:
    import win32com.client

    y_bottom, y_top, y_step = compute_common_y_axis(profiles, step=0.2)
    opju_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    if opju_path.is_file():
        opju_path.unlink()

    app = win32com.client.Dispatch("Origin.ApplicationSI")
    try:
        app.Visible = 0
        app.Execute("doc -mc 1;")

        # Create data workbook: Col 1-2 = Cp=0 reference line, then 4 cols per case
        total_cols = 2 + 4 * len(profiles)
        book_name = app.CreatePage(2, "CpData", "Origin")
        app.Execute(f"win -a {book_name};")
        app.Execute('wks.name$ = "Y0_Cp";')
        app.Execute(f"wks.ncols = {total_cols};")

        # Configure column designations (4 = X, 1 = Y) and headers
        app.Execute("wks.col1.type = 4; wks.col2.type = 1;")
        app.Execute('col(1)[L]$ = "x/L"; col(2)[L]$ = "Cp = 0"; col(2)[C]$ = "Zero Reference";')
        app.PutWorksheet(f"[{book_name}]Y0_Cp", [[0.0, 0.0], [1.0, 0.0]], 0, 0)

        case_col_map: list[tuple[int, int, int, int]] = []
        for idx, prof in enumerate(profiles):
            c_ux = 3 + 4 * idx
            c_uy = c_ux + 1
            c_lx = c_ux + 2
            c_ly = c_ux + 3
            case_col_map.append((c_ux, c_uy, c_lx, c_ly))

            aoa_str = f"{prof.flow_ref.aoa_deg:g}\u00b0"
            app.Execute(
                f"wks.col{c_ux}.type = 4; wks.col{c_uy}.type = 1; "
                f"wks.col{c_lx}.type = 4; wks.col{c_ly}.type = 1;"
            )
            app.Execute(
                f'col({c_ux})[L]$ = "x/L"; col({c_ux})[C]$ = "AoA = {aoa_str} Upper"; '
                f'col({c_uy})[L]$ = "Cp";  col({c_uy})[C]$ = "AoA = {aoa_str} Upper"; '
                f'col({c_lx})[L]$ = "x/L"; col({c_lx})[C]$ = "AoA = {aoa_str} Lower"; '
                f'col({c_ly})[L]$ = "Cp";  col({c_ly})[C]$ = "AoA = {aoa_str} Lower";'
            )

            up_rows = [[float(x), float(y)] for x, y in zip(prof.upper.x_over_l, prof.upper.cp)]
            lo_rows = [[float(x), float(y)] for x, y in zip(prof.lower.x_over_l, prof.lower.cp)]
            app.PutWorksheet(f"[{book_name}]Y0_Cp", up_rows, 0, c_ux - 1)
            app.PutWorksheet(f"[{book_name}]Y0_Cp", lo_rows, 0, c_lx - 1)

            # Verify row-major integrity via GetWorksheet readback on first & last rows
            rb_first = app.GetWorksheet(f"[{book_name}]Y0_Cp", 0, c_ux - 1, 0, c_uy - 1)
            rb_last = app.GetWorksheet(
                f"[{book_name}]Y0_Cp", len(up_rows) - 1, c_ux - 1, len(up_rows) - 1, c_uy - 1
            )
            if (
                abs(rb_first[0][0] - up_rows[0][0]) > 1e-9
                or abs(rb_first[0][1] - up_rows[0][1]) > 1e-9
                or abs(rb_last[0][0] - up_rows[-1][0]) > 1e-9
                or abs(rb_last[0][1] - up_rows[-1][1]) > 1e-9
            ):
                raise RuntimeError(f"{prof.case_name} Origin 工作表写入回读校验失败。")

        # 1. Combined comparison graph (all AoAs overlaid)
        comp_graph = app.CreatePage(3, "GraphAll", "Origin")
        app.Execute(f'win -a {comp_graph}; page.longname$ = "Ma=0.6 y=0 Cp All AoA";')
        app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!(1,2) plot:=200 ogl:=[{comp_graph}]1!;")
        app.Execute(
            f"win -a {comp_graph}; range rref = [{comp_graph}]1!1; "
            "set rref -l 1; set rref -d 2; set rref -w 600; set rref -c color(155,155,155);"
        )

        comp_legend_lines: list[str] = []
        plot_idx = 1
        for idx, (prof, (c_ux, c_uy, c_lx, c_ly)) in enumerate(zip(profiles, case_col_map)):
            r, g, b = AOA_PALETTE[idx % len(AOA_PALETTE)]
            aoa_str = f"{prof.flow_ref.aoa_deg:g}\u00b0"

            # Upper branch: solid line (-l 1 -d 0)
            plot_idx += 1
            app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!({c_ux},{c_uy}) plot:=200 ogl:=[{comp_graph}]1!;")
            app.Execute(
                f"win -a {comp_graph}; range rup = [{comp_graph}]1!{plot_idx}; "
                f"set rup -l 1; set rup -d 0; set rup -w 1250; set rup -c color({r},{g},{b});"
            )
            comp_legend_lines.append(
                f"\\f:Times New Roman(\\l({plot_idx}) AoA = {aoa_str} Upper)"
            )

            # Lower branch: dashed line (-l 1 -d 1)
            plot_idx += 1
            app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!({c_lx},{c_ly}) plot:=200 ogl:=[{comp_graph}]1!;")
            app.Execute(
                f"win -a {comp_graph}; range rlo = [{comp_graph}]1!{plot_idx}; "
                f"set rlo -l 1; set rlo -d 1; set rlo -w 1250; set rlo -c color({r},{g},{b});"
            )
            comp_legend_lines.append(
                f"\\f:Times New Roman(\\l({plot_idx}) AoA = {aoa_str} Lower)"
            )

        comp_png = _style_origin_axes_and_export(
            app,
            comp_graph,
            y_bottom,
            y_top,
            y_step,
            comp_legend_lines,
            results_dir,
            "fig_y0_cp_comparison_all_aoa",
            width_px,
            dpi,
        )

        # 2. Individual per-case graphs
        single_pngs: dict[str, str] = {}
        for idx, (prof, (c_ux, c_uy, c_lx, c_ly)) in enumerate(zip(profiles, case_col_map)):
            short_tag = f"GraphAoA{idx + 1}"
            gname = app.CreatePage(3, short_tag, "Origin")
            aoa_str = f"{prof.flow_ref.aoa_deg:g}\u00b0"
            app.Execute(f'win -a {gname}; page.longname$ = "{prof.case_name} y=0 Cp";')
            app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!(1,2) plot:=200 ogl:=[{gname}]1!;")
            app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!({c_ux},{c_uy}) plot:=200 ogl:=[{gname}]1!;")
            app.Execute(f"plotxy iy:=[{book_name}]Y0_Cp!({c_lx},{c_ly}) plot:=200 ogl:=[{gname}]1!;")
            app.Execute(
                f"win -a {gname}; "
                f"range r1 = [{gname}]1!1; set r1 -l 1; set r1 -d 2; set r1 -w 600; set r1 -c color(155,155,155); "
                f"range r2 = [{gname}]1!2; set r2 -l 1; set r2 -d 0; set r2 -w 1300; set r2 -c color(0,90,181); "
                f"range r3 = [{gname}]1!3; set r3 -l 1; set r3 -d 1; set r3 -w 1300; set r3 -c color(213,38,38);"
            )
            single_leg = [
                f"\\f:Times New Roman(\\l(2) AoA = {aoa_str} Upper)",
                f"\\f:Times New Roman(\\l(3) AoA = {aoa_str} Lower)",
            ]
            spng = _style_origin_axes_and_export(
                app,
                gname,
                y_bottom,
                y_top,
                y_step,
                single_leg,
                results_dir,
                f"{prof.case_name}_y0_cp",
                width_px,
                dpi,
            )
            single_pngs[prof.case_name] = spng.as_posix()

        # Activate comparison graph before saving .opju so opening the file shows the main comparison first
        app.Execute(f"win -a {comp_graph};")
        saved = bool(app.Save(str(opju_path)))
        if not saved or not opju_path.is_file():
            raise RuntimeError(f"Origin 工程保存失败：{opju_path}")
        return {
            "opju_path": opju_path.as_posix(),
            "comparison_png": comp_png.as_posix(),
            "single_pngs": single_pngs,
            "y_axis_reversed": {"bottom_from": y_bottom, "top_to": y_top, "step": y_step},
        }
    finally:
        try:
            app.Execute("doc -s;")
        except Exception:
            pass
        try:
            app.Exit()
        except Exception:
            pass


def write_documentation(
    output_dir: Path,
    results_dir: Path,
    conditions_dir: Path,
    profiles: Sequence[CaseY0Profile],
    origin_outputs: dict | None,
    *,
    extract_only: bool,
) -> None:
    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    status = "EXTRACT_ONLY" if extract_only else "COMPLETED"
    task_lines = [
        "MA37 早期 Ma=0.6 基准构型 y=0 对称面 Cp 曲线 Origin 绘图任务说明",
        f"更新时间：{now_str}",
        f"任务状态：{status}",
        "执行入口：DOE_Calcu_process/plot_fluent_origin_y0_cp.py",
        f"来源数据目录：{conditions_dir.as_posix()}（只读复用 3 个工况表面压力网格数据）",
        f"最终产物目录：{output_dir.as_posix()}",
        "",
        "提取与绘图口径：",
        "- 截线提取：对机身物面分区（fuslage）执行面积加权节点静压重构，与平面 y=0 精确几何求交；",
        "  剔除尾端 x=0.0283 垂直尾封板并在鼻尖几何最前缘点（x/L=0）拆分为上表面（Upper）与下表面（Lower）。",
        "- 坐标与格式：横轴为机身无量纲站位 x/L in [0, 1]，纵轴为气动惯例反向 Cp（负值在上、正值在下）；",
        "  采用全 Times New Roman 英文期刊格式、四周闭合框线、内向刻度与 Cp=0 参考线。",
        "",
        "主要产物：",
    ]
    if origin_outputs is not None:
        task_lines.append(
            "- ma0p6_y0_cp_curves.opju：OriginPro 2021 工程文件（含 Y0_Cp 工作表、GraphAll 三攻角叠加总图及 GraphAoA1~3 单工况图）。"
        )
    task_lines.append(
        "- results_analysis/：存放 600 DPI 白底 PNG（总图 + 3 张单工况图）、长/宽格式 CSV 数据表、analysis_summary.json 与文件说明.txt。"
    )
    (output_dir / "任务说明.txt").write_text("\n".join(task_lines) + "\n", encoding="utf-8")

    file_lines = [
        "results_analysis 产物清单说明",
        f"更新时间：{now_str}",
        "",
        "- y0_cp_profiles_tidy.csv：三工况上下表面 y=0 截线长表（case_name, mach, aoa_deg, branch, point_index, x_raw, z_raw, x_over_L, pressure_pa, Cp）。",
        "- y0_cp_profiles_wide.csv：与 Origin 工作表列对齐的 12 列宽表（每工况含 Upper/Lower 的 x_over_L 与 Cp）。",
    ]
    if origin_outputs is not None:
        file_lines.append(
            "- fig_y0_cp_comparison_all_aoa.png：三攻角（0°/5°/15°）同图叠加对比总图（600 DPI 白底 PNG，颜色区分攻角，实/虚线区分上/下表面）。"
        )
        for prof in profiles:
            file_lines.append(
                f"- {prof.case_name}_y0_cp.png：Ma={prof.flow_ref.mach:g}, AoA={prof.flow_ref.aoa_deg:g} deg 单工况上下表面 Cp 分布图（600 DPI 白底 PNG）。"
            )
    file_lines.append(
        "- analysis_summary.json：各工况来流参考量、鼻尖/尾端站位、上下表面点数与 Cp 极值及导出图像清单。"
    )
    (results_dir / "文件说明.txt").write_text("\n".join(file_lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="提取 Fluent 物面 y=0 对称面上下表面 Cp 分布并调用 OriginPro 生成 .opju 工程与 600 DPI 图像。"
    )
    parser.add_argument(
        "--conditions-dir",
        type=Path,
        default=DEFAULT_CONDITIONS_DIR,
        help="Fluent 工况父目录，默认为 ModelDesign/Aerodynamic_calculation/FLUENT/conditions。",
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        default=None,
        help="仅处理指定工况子目录名（可重复）；省略时处理全部工况。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="固定父级输出目录，默认为 output/MA37_Ma0p6_origin_y0_cp。",
    )
    parser.add_argument(
        "--zone",
        type=str,
        default="fuslage",
        help="被 y 平面截交的物面分区名，默认 fuslage。",
    )
    parser.add_argument(
        "--y-plane",
        type=float,
        default=0.0,
        help="展向截交平面 y 坐标，默认 0.0。",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="导出 PNG 的分辨率 DPI，默认 600。",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=3600,
        help="导出 PNG 的像素宽度，默认 3600。",
    )
    parser.add_argument(
        "--mach",
        type=float,
        default=None,
        help="显式覆盖来流马赫数。",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        default=None,
        help="显式覆盖来流绝对静压 Pa。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="显式覆盖来流静温 K。",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="仅提取 y=0 上下表面 Cp CSV 数据表与摘要，不启动 Origin COM 服务。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conditions_dir = args.conditions_dir.resolve()
    output_dir = args.output_dir.resolve()
    results_dir = output_dir / "results_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    profiles = discover_and_extract_profiles(
        conditions_dir,
        args.cases,
        y_plane=args.y_plane,
        zone_name=args.zone,
        mach_override=args.mach,
        pressure_override=args.pressure,
        temperature_override=args.temperature,
    )
    tidy_csv, wide_csv = write_profile_csvs(profiles, results_dir)

    origin_outputs: dict | None = None
    opju_path = output_dir / "ma0p6_y0_cp_curves.opju"
    if not args.extract_only:
        origin_outputs = render_with_origin(
            profiles,
            opju_path,
            results_dir,
            dpi=args.dpi,
            width_px=args.width,
        )

    case_records = []
    for prof in profiles:
        case_records.append(
            {
                "case_name": prof.case_name,
                "flow_reference": {
                    **asdict(prof.flow_ref),
                    "dynamic_pressure_pa": prof.flow_ref.dynamic_pressure_pa,
                },
                "x_nose": prof.x_nose,
                "x_tail": prof.x_tail,
                "length_fus": prof.length_fus,
                "upper_points": int(prof.upper.x_over_l.size),
                "lower_points": int(prof.lower.x_over_l.size),
                "upper_cp_min": float(prof.upper.cp.min()),
                "upper_cp_max": float(prof.upper.cp.max()),
                "upper_cp_min_x_over_L": float(prof.upper.x_over_l[int(np.argmin(prof.upper.cp))]),
                "lower_cp_min": float(prof.lower.cp.min()),
                "lower_cp_max": float(prof.lower.cp.max()),
                "lower_cp_max_x_over_L": float(prof.lower.x_over_l[int(np.argmax(prof.lower.cp))]),
                "single_png": origin_outputs["single_pngs"][prof.case_name] if origin_outputs else None,
            }
        )

    summary = {
        "status": "EXTRACT_ONLY" if args.extract_only else "COMPLETED",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "zone_name": args.zone,
        "y_plane": args.y_plane,
        "dpi": args.dpi,
        "image_width_px": args.width,
        "tidy_csv": tidy_csv.as_posix(),
        "wide_csv": wide_csv.as_posix(),
        "opju_project": origin_outputs["opju_path"] if origin_outputs else None,
        "comparison_png": origin_outputs["comparison_png"] if origin_outputs else None,
        "y_axis_reversed": origin_outputs["y_axis_reversed"] if origin_outputs else None,
        "cases": case_records,
    }
    (results_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_documentation(
        output_dir,
        results_dir,
        conditions_dir,
        profiles,
        origin_outputs,
        extract_only=args.extract_only,
    )
    print(
        f"已完成 {len(profiles)} 个工况 y={args.y_plane:g} Cp 提取"
        + (f" 与 Origin 工程/图像导出：{opju_path}" if origin_outputs else f"（仅提取模式）：{tidy_csv}")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
