"""Orchestrator for Chapter 5 m6_symmetric_c5_closing (Option 2 + Option 3).

Strict isolation: reads frozen m4_morph_coopt inputs read-only and writes only
under output/MA37B_RT_Ch5_ASE/m6_symmetric_c5_closing/.
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shlex
import shutil
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree

from Nastran.ch5_rt_ase import d3_hardware as d3
from Nastran.ch5_rt_ase import dual_node_runner as dnr
from Nastran.ch5_rt_ase.aero_gaf import aligned_rudder_downwash, build_aligned_geometry, collocation_points
from Nastran.ch5_rt_ase.config import CONFIG, ROOT, chapter4_module, load_config, output_path, require
from Nastran.ch5_rt_ase.symmetrize_structure import (
    _tail_rbe3_side_counts,
    _tail_root_rbe3_counts,
    audit_structure_symmetry,
    symmetrize_raw_bdf,
)
from Nastran.pynastran_adapter import new_bulk_model, read_bdf_no_xref, render_bulk_data_lines
from Nastran.rt_common.baseline import BARE_MASS_BASE_KG, CH5_LOCKED_X_S, CH5_LOCKED_X_W_M
from Nastran.rt_common.cluster import get_node_spec

ALL_SHAPES = (
    "PM_D_star_Ma0p6",
    "PM_D_star_Ma1p4",
    "PM_D_star_Ma4p0",
    "PM_D_star_Ma8p0",
    "PM_D_star_Ma12p0",
    "PF_D_star",
)
SHAPE_MACHS: dict[str, list[float]] = {
    "PM_D_star_Ma0p6": [0.6],
    "PM_D_star_Ma1p4": [1.4],
    "PM_D_star_Ma4p0": [4.0],
    "PM_D_star_Ma8p0": [8.0],
    "PM_D_star_Ma12p0": [12.0],
    "PF_D_star": [0.6, 1.4, 4.0, 8.0, 12.0],
}
_NODE_6002 = get_node_spec("6002", profile="ch5")
LOCKED_X_S = list(CH5_LOCKED_X_S)
LOCKED_X_W = float(CH5_LOCKED_X_W_M)
MASS_MAX_KG = float(BARE_MASS_BASE_KG)
REMOTE_PREFIX = "m6_symmetric_c5_closing"
REMOTE_MATLAB_BIN = _NODE_6002["matlab_bin"]
REMOTE_MATLAB_WS = _NODE_6002["remote_roots"]["matlab_ws"]
REMOTE_6002_M6 = _NODE_6002["remote_roots"]["ch5_sym"]

COMP_PID_MAP = {
    "elev": (1, 2),
    "l_aileron": (3, 6),
    "r_aileron": (7, 10),
    "l_m_wing": (4, 6),
    "r_m_wing": (8, 10),
    "l_wing": (3, 4, 6, 2),
    "r_wing": (7, 8, 10, 2),
    "l_tail": (5, 11, 2),
    "r_tail": (9, 12, 2),
    "l_rudder": (5, 11),
    "r_rudder": (9, 12),
}


def m6_root() -> Path:
    return output_path(ROOT / "output/MA37B_RT_Ch5_ASE/m6_symmetric_c5_closing")


def m4_root() -> Path:
    return ROOT / "output/MA37B_RT_Ch5_ASE/m4_morph_coopt"


def contained(path: Path) -> Path:
    resolved = output_path(path)
    root = m6_root()
    require(resolved == root or root in resolved.parents, f"Path escaped m6_symmetric_c5_closing: {resolved}")
    return resolved


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    d3.write_json(contained(path), value)


def local_cfg(config: dict, case: Path) -> dict:
    return dict(config, source_case=str(case), m2_output_dir=str(m6_root()), output_dir=str(case / "results_analysis"))


def _mach_tag(mach: float) -> str:
    return str(float(mach)).replace(".", "p")


def _mirror_node_lookup(model) -> dict[int, int]:
    """Return exact mirror bijection mapping nid -> partner_nid on a symmetric BDF."""
    nids = sorted(int(n) for n in model.nodes)
    xyz = np.asarray([model.nodes[n].xyz for n in nids], dtype=float)
    tree = cKDTree(xyz)
    dists, idxs = tree.query(xyz * np.array([1.0, -1.0, 1.0]), k=1)
    require(float(np.max(dists)) < 1e-8, f"Symmetric structure failed node mirror lookup: max={float(np.max(dists)):.3e}")
    return {nids[i]: nids[int(j)] for i, j in enumerate(idxs)}


def _caero_2d_coords(p1: np.ndarray, p4: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D coordinates onto the CAERO1 plane (u along +x chord, v along orthogonal span)."""
    p1 = np.asarray(p1, dtype=float)
    p4 = np.asarray(p4, dtype=float)
    pts = np.asarray(xyz, dtype=float)
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)
    v = p4 - p1
    v_orth = v - float(np.dot(v, e1)) * e1
    e2 = v_orth / float(np.linalg.norm(v_orth))
    en = np.cross(e1, e2)
    rel = pts - p1[None, :]
    uv = np.column_stack([rel @ e1, rel @ e2])
    plane_dist = rel @ en
    return uv, plane_dist


def _dedup_spline_nodes_2d(
    p1: np.ndarray,
    p4: np.ndarray,
    node_ids: list[int],
    struct_model,
    *,
    min_2d_dist: float = 5e-3,
) -> list[int]:
    """Remove 2D CAERO1-plane coincident (upper/lower skin) spline nodes deterministically."""
    unique_ids = sorted({int(n) for n in node_ids})
    if len(unique_ids) <= 1:
        return unique_ids
    xyz = np.asarray([struct_model.nodes[n].xyz for n in unique_ids], dtype=float)
    uv, pdist = _caero_2d_coords(p1, p4, xyz)
    order = sorted(range(len(unique_ids)), key=lambda i: (abs(float(pdist[i])), -float(xyz[i, 2]), unique_ids[i]))
    kept_uv: list[np.ndarray] = []
    kept_ids: list[int] = []
    for i in order:
        if all(float(np.linalg.norm(uv[i] - prev)) >= min_2d_dist for prev in kept_uv):
            kept_uv.append(uv[i])
            kept_ids.append(unique_ids[i])
    return sorted(kept_ids)


def _check_ips_matrix_rcond(caero, node_ids: list[int], struct_model) -> tuple[float, float]:
    """Return (min_2d_dist, IPS_matrix_rcond) for a SPLINE1 set on its CAERO1 plane."""
    from scipy.spatial.distance import pdist

    xyz = np.asarray([struct_model.nodes[int(n)].xyz for n in node_ids], dtype=float)
    uv, _ = _caero_2d_coords(caero.p1, caero.p4, xyz)
    n = len(uv)
    if n < 3:
        return 0.0, 0.0
    d2d = pdist(uv)
    min_d = float(np.min(d2d)) if len(d2d) else 0.0
    diff = uv[:, None, :] - uv[None, :, :]
    r2 = np.sum(diff ** 2, axis=-1)
    kmat = np.where(r2 > 1e-30, r2 * np.log(np.maximum(r2, 1e-30)), 0.0)
    pmat = np.column_stack([np.ones(n), uv])
    mat = np.zeros((n + 3, n + 3), dtype=float)
    mat[:3, 3:] = pmat.T
    mat[3:, :3] = pmat
    mat[3:, 3:] = kmat
    sv = np.linalg.svd(mat, compute_uv=False)
    rcond = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
    return min_d, rcond


def _build_symmetric_aero_sub3(config: dict, src_aero_dir: Path, struct_model, out_dir: Path, cg_m: list[float]) -> dict[str, Any]:
    """Rebuild strictly mirror-symmetric aero_sub3 with uniform nspan/nchord and rebound SET1s."""
    from Nastran.ase_elevator import box_geometry

    old_aero = read_bdf_no_xref(src_aero_dir / "aero.bdf", punch=True)
    old_cache = np.load(src_aero_dir / "aero_geometry_cache.npz")
    old_box_comp = {int(b): str(c) for b, c in zip(old_cache["box_ids"], old_cache["components"])}
    old_struct_path = src_aero_dir.parent / "structure.bdf"
    old_struct = read_bdf_no_xref(old_struct_path, punch=True)
    mirror_map = _mirror_node_lookup(struct_model)
    rbe_refs = {int(r.refgrid) for r in struct_model.rigid_elements.values()}

    # Build skin independent node trees on the new symmetric structure
    pid_nodes: dict[int, set[int]] = defaultdict(set)
    for elem in struct_model.elements.values():
        if elem.type == "CTRIA3" and int(elem.pid) <= 12:
            for n in elem.node_ids:
                if int(n) not in rbe_refs:
                    pid_nodes[int(elem.pid)].add(int(n))
    all_skin = sorted({n for s in pid_nodes.values() for n in s})
    all_skin_tree = cKDTree(np.asarray([struct_model.nodes[n].xyz for n in all_skin], dtype=float))

    def bind_node_set(comp: str, old_set_ids: list[int]) -> list[int]:
        allowed_pids = COMP_PID_MAP[comp]
        pool = sorted({n for p in allowed_pids for n in pid_nodes.get(p, set())})
        pool_tree = cKDTree(np.asarray([struct_model.nodes[n].xyz for n in pool], dtype=float))
        chosen: set[int] = set()
        for old_nid in old_set_ids:
            pt = np.asarray(old_struct.nodes[int(old_nid)].xyz, dtype=float)
            d, idx = pool_tree.query(pt, k=1)
            if float(d) > 0.25:
                _, gidx = all_skin_tree.query(pt, k=1)
                chosen.add(all_skin[int(gidx)])
            else:
                chosen.add(pool[int(idx)])
        return sorted(chosen)

    # Collect left-side patches + elev from old aero.bdf, ignoring lspan/lchord reversal bugs.
    left_patches: list[tuple[str, np.ndarray, np.ndarray, float, float, list[int]]] = []
    elev_patches: list[tuple[str, np.ndarray, np.ndarray, float, float, list[int]]] = []
    for sp in old_aero.splines.values():
        p = old_aero.caeros[sp.caero]
        comp = old_box_comp[sp.caero]
        p1 = np.asarray(p.p1, dtype=float)
        p4 = np.asarray(p.p4, dtype=float)
        x12 = float(p.x12)
        x43 = float(p.x43)
        old_ids = [int(n) for n in old_aero.sets[sp.setg].ids]
        if comp == "elev":
            elev_patches.append((comp, p1, p4, x12, x43, old_ids))
        elif comp.startswith("l_"):
            left_patches.append((comp, p1, p4, x12, x43, old_ids))

    model = new_bulk_model()
    model.add_paero1(1)
    model.add_aeros(float(old_aero.aeros.cref), float(old_aero.aeros.bref), float(old_aero.aeros.sref), acsid=0, rcsid=0)

    specs: list[tuple[str, np.ndarray, np.ndarray, float, float, int, int, list[int]]] = []
    sub = 3
    for comp, p1, p4, x12, x43, old_ids in left_patches:
        if p1[1] > p4[1]:
            p1, p4, x12, x43 = p4, p1, x43, x12
        span = float(abs(p4[1] - p1[1]))
        nspan = max(1, int(np.ceil(span / 0.72)) * sub)
        nchord = max(1, int(np.ceil(max(x12, x43) / 0.9)) * sub)
        l_nodes = bind_node_set(comp, old_ids)
        # Keep only y <= 0 nodes on left patches if available, else all matched
        l_filtered = [n for n in l_nodes if struct_model.nodes[n].xyz[1] <= 1e-6]
        if len(l_filtered) >= 3:
            l_nodes = sorted(set(l_filtered))
        l_nodes = _dedup_spline_nodes_2d(p1, p4, l_nodes, struct_model, min_2d_dist=5e-3)
        specs.append((comp, p1.copy(), p4.copy(), x12, x43, nspan, nchord, l_nodes))
        # Exact mirror partner (keep p1.y < p4.y -> mirror p4 first)
        r_comp = "r_" + comp[2:]
        mp1 = p4 * np.array([1.0, -1.0, 1.0])
        mp4 = p1 * np.array([1.0, -1.0, 1.0])
        r_nodes = sorted({mirror_map[n] for n in l_nodes})
        specs.append((r_comp, mp1, mp4, x43, x12, nspan, nchord, r_nodes))

    for comp, p1, p4, x12, x43, old_ids in elev_patches:
        xm = 0.5 * (p1[0] + p4[0])
        ym = 0.5 * (abs(p1[1]) + abs(p4[1]))
        zm = 0.5 * (p1[2] + p4[2])
        cm = 0.5 * (x12 + x43)
        ep1 = np.array([xm, -ym, zm], dtype=float)
        ep4 = np.array([xm, ym, zm], dtype=float)
        nspan = max(2, int(np.ceil((2.0 * ym) / 0.72)) * sub)
        if nspan % 2 == 1:
            nspan += 1
        nchord = max(1, int(np.ceil(cm / 0.9)) * sub)
        raw_nodes = bind_node_set(comp, old_ids)
        # Fold onto y <= 0, drop nodes too close to y=0 mirror (< 2.5 mm), deduplicate 2D (upper/lower skin), then mirror
        left_side = sorted({
            n if struct_model.nodes[n].xyz[1] <= 1e-6 else mirror_map[n]
            for n in raw_nodes
        })
        left_side = [
            n for n in left_side
            if abs(float(struct_model.nodes[n].xyz[1])) < 1e-9 or abs(float(struct_model.nodes[n].xyz[1])) >= 2.5e-3
        ]
        dedup_left = _dedup_spline_nodes_2d(ep1, ep4, left_side, struct_model, min_2d_dist=5e-3)
        sym_nodes = sorted(set(dedup_left) | {mirror_map[n] for n in dedup_left})
        specs.append((comp, ep1, ep4, cm, cm, nspan, nchord, sym_nodes))

    patches = []
    next_id = 21000001
    box_component: dict[int, str] = {}
    for idx, (comp, a, b, ca, cb, nspan, nchord, set_nodes) in enumerate(specs):
        eid = next_id
        count = nspan * nchord
        next_id += count
        model.add_caero1(eid, 1, 1, a, ca, b, cb, nspan=nspan, nchord=nchord)
        sid = 24000001 + idx
        model.add_set1(sid, set_nodes)
        model.add_spline1(25000001 + idx, eid, eid, eid + count - 1, sid, dz=0.0)
        patch = SimpleNamespace(eid=eid, p1=a, p4=b, x12=ca, x43=cb, component_name=comp, box_ids=list(range(eid, eid + count)))
        patches.append(patch)
        box_component.update({i: comp for i in patch.box_ids})

    out_dir = contained(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "aero.bdf").write_text("".join(render_bulk_data_lines(model, size=16, is_double=True)), encoding="ascii")
    reloaded = read_bdf_no_xref(out_dir / "aero.bdf", punch=True)
    aero_mod = chapter4_module(config, "ch4_aero_static")
    caero = SimpleNamespace(patches=patches)
    cref = float(old_aero.aeros.cref)
    d1_dlm, d2_dlm, ids, _ = aero_mod.compute_control_downwash(caero, reloaded, cref, 0.75)
    d1_z51, d2_z51, ids_z, _ = aero_mod.compute_control_downwash(caero, reloaded, cref, 0.95)
    require(ids == ids_z, "DLM/ZONA51 box ID mismatch.")
    geom = box_geometry(reloaded)
    centers = np.array([geom[i]["corners"].mean(axis=0) for i in ids], dtype=float)
    normals = np.array([-geom[i]["normal"] for i in ids], dtype=float)
    areas = np.array([geom[i]["area"] for i in ids], dtype=float)
    comps = np.array([box_component[i] for i in ids])

    # Hard L/R area symmetry assertion
    area_check = {}
    for base in ("wing", "m_wing", "aileron", "tail", "rudder"):
        la = float(areas[comps == f"l_{base}"].sum())
        ra = float(areas[comps == f"r_{base}"].sum())
        rel = abs(la - ra) / max(la, 1e-30)
        require(rel < 1e-10, f"aero_sub3 {base} area asymmetry: L={la}, R={ra}")
        area_check[base] = {"left_m2": la, "right_m2": ra, "rel_diff": rel}

    np.savez_compressed(
        out_dir / "aero_geometry_cache.npz",
        box_ids=np.asarray(ids, dtype=int),
        centers=centers,
        normals=normals,
        areas=areas,
        components=comps,
        D1JE_dlm=d1_dlm,
        D2JE_dlm=d2_dlm,
        D1JE_z51=d1_z51,
        D2JE_z51=d2_z51,
    )
    return {
        "box_count": len(ids),
        "area_m2": float(areas.sum()),
        "area_symmetry": area_check,
        "sref_m2": float(old_aero.aeros.sref),
        "cref_m": cref,
        "bref_m": float(old_aero.aeros.bref),
        "cg_m": cg_m,
    }


def _verify_aero_symmetry(aero_dir: Path, struct_model, *, area_tol: float = 1e-10) -> dict[str, Any]:
    cache = np.load(aero_dir / "aero_geometry_cache.npz")
    areas = cache["areas"]
    comps = cache["components"]
    area_errs = {}
    for base in ("wing", "m_wing", "aileron", "tail", "rudder"):
        la = float(areas[comps == f"l_{base}"].sum())
        ra = float(areas[comps == f"r_{base}"].sum())
        rel = abs(la - ra) / max(la, 1e-30)
        require(rel < area_tol, f"{aero_dir.name} {base} area asymmetry: {rel:.3e} (tol={area_tol:.1e})")
        area_errs[base] = rel
    aero = read_bdf_no_xref(aero_dir / "aero.bdf", punch=True)
    box_comp = {int(b): str(c) for b, c in zip(cache["box_ids"], comps)}
    set_counts: dict[str, set[int]] = defaultdict(set)
    min_ips_rcond = float("inf")
    min_spline_2d_dist = float("inf")
    for eid, sp in sorted(aero.splines.items()):
        sids = [int(n) for n in aero.sets[sp.setg].ids]
        set_counts[box_comp[sp.caero]].update(sids)
        md, rc = _check_ips_matrix_rcond(aero.caeros[sp.caero], sids, struct_model)
        require(md >= 4.9e-3, f"{aero_dir.name} SPLINE {eid} ({box_comp[sp.caero]}) 2D dist too small: {md:.3e}")
        require(rc >= 1e-9, f"{aero_dir.name} SPLINE {eid} ({box_comp[sp.caero]}) IPS singular: rcond={rc:.3e}")
        min_ips_rcond = min(min_ips_rcond, rc)
        min_spline_2d_dist = min(min_spline_2d_dist, md)
    mirror = _mirror_node_lookup(struct_model)
    for base in ("wing", "m_wing", "aileron", "tail", "rudder"):
        ls = set_counts[f"l_{base}"]
        rs = set_counts[f"r_{base}"]
        require({mirror[n] for n in ls} == rs, f"{aero_dir.name} SET1 mirror mismatch on {base}: {len(ls)} vs {len(rs)}")
    es = set_counts["elev"]
    require({mirror[n] for n in es} == es, f"{aero_dir.name} elev SET1 is not mirror-closed.")
    return {
        "box_count": int(len(areas)),
        "area_rel_errors": area_errs,
        "set1_mirror_ok": True,
        "min_spline_2d_dist_m": float(min_spline_2d_dist),
        "min_ips_rcond": float(min_ips_rcond),
    }


def _run_remote_6002_matlab(script_body: str, script_name: str, *, timeout: int = 1800) -> str:
    """Upload a MATLAB driver script to 6002 and execute it under R2026b."""
    cli = dnr.NodeClient("6002")
    try:
        rel_m = posixpath.join(REMOTE_PREFIX, "matlab_runs", script_name)
        cli.upload_text(script_body, rel_m)
        m_abs = cli.remote_path(rel_m)
        log_abs = m_abs + ".log"
        stem = Path(script_name).stem
        m_dir = posixpath.dirname(m_abs)
        cmd = (
            f"mkdir -p /tmp/panx_ch5_rt_scratch/tmp && "
            f"export HOME=/home/panx TMP=/tmp/panx_ch5_rt_scratch/tmp TEMP=/tmp/panx_ch5_rt_scratch/tmp "
            f"TMPDIR=/tmp/panx_ch5_rt_scratch/tmp MATLAB_PREFDIR=/tmp/panx_ch5_rt_scratch/matlab_pref && "
            f"cd {shlex.quote(m_dir)} && "
            f"{shlex.quote(REMOTE_MATLAB_BIN)} -batch {shlex.quote(stem)} > {shlex.quote(log_abs)} 2>&1"
        )
        try:
            cli.command(cmd, timeout=timeout)
        except Exception as exc:
            tail = cli.command(f"tail -n 60 {shlex.quote(log_abs)} || true", timeout=30)
            raise RuntimeError(f"6002 MATLAB {script_name} failed: {exc}\n{tail}") from exc
        return cli.command(f"tail -n 30 {shlex.quote(log_abs)} || true", timeout=30)
    finally:
        cli.close()


M6_REMOTE_MATLAB_SOURCES: tuple[str, ...] = (
    "matlab/ch5_rt_ase/ch5_rt_m6_reference.m",
    "matlab/ch5_rt_ase/ch5_rt_build_reference.m",
)


def _generate_rigid_references_6002(
    shapes: list[str],
    *,
    run: bool = False,
    solver_enabled: bool = True,
) -> None:
    """Upload minimal shape metadata + M6 reference MATLAB dependencies and compute on 6002 R2026b."""
    require(run and solver_enabled, "Remote 6002 MATLAB reference generation requires explicit --run and solver_enabled=true.")
    cli = dnr.NodeClient("6002")
    try:
        for rel_src in M6_REMOTE_MATLAB_SOURCES:
            src_path = ROOT / rel_src
            cli.upload(src_path, posixpath.join(REMOTE_PREFIX, "matlab_src", src_path.name))
        for shape in shapes:
            case = m6_root() / shape
            for name in ("shape_metadata.json", "hardware_mass_properties.json"):
                cli.upload(case / name, posixpath.join(REMOTE_PREFIX, shape, name))
    finally:
        cli.close()

    shape_cells = ", ".join(f"'{s}'" for s in shapes)
    m_code = (
        f"addpath('{REMOTE_6002_M6}/matlab_src', '{REMOTE_MATLAB_WS}/matlab/ch5_rt_ase');\n"
        f"assert(startsWith(string(which('ch5_rt_m6_reference')), '{REMOTE_6002_M6}/matlab_src'), "
        f"'Ch5RT:Deploy', 'ch5_rt_m6_reference did not resolve to uploaded matlab_src');\n"
        f"assert(startsWith(string(which('ch5_rt_build_reference')), '{REMOTE_6002_M6}/matlab_src'), "
        f"'Ch5RT:Deploy', 'ch5_rt_build_reference did not resolve to uploaded matlab_src');\n"
        f"shapes = {{{shape_cells}}};\n"
        f"for i = 1:numel(shapes)\n"
        f"  fprintf('REF %s\\n', shapes{{i}});\n"
        f"  ch5_rt_m6_reference('{REMOTE_MATLAB_WS}/project_config_ch5_rt_ase_linux.json', "
        f"'{REMOTE_6002_M6}', shapes{{i}}, RequireModal=false);\n"
        f"end\n"
        f"fprintf('ALL_M6_REFS_DONE\\n');\n"
    )
    _run_remote_6002_matlab(m_code, "run_m6_refs.m", timeout=600)
    cli = dnr.NodeClient("6002")
    try:
        for shape in shapes:
            cli.download(
                posixpath.join(REMOTE_PREFIX, shape, "results_analysis/hardware_rigid_reference.json"),
                m6_root() / shape / "results_analysis/hardware_rigid_reference.json",
            )
    finally:
        cli.close()


def _is_full_shapes(shapes: list[str]) -> bool:
    return set(shapes) == set(ALL_SHAPES)


def _rigid_reference_matches_hardware(
    ref_path: Path,
    hw_rec: dict[str, Any],
    shape_meta: dict[str, Any],
    shape: str,
    conditions: list[dict[str, Any]],
) -> bool:
    """Verify an existing hardware_rigid_reference.json matches current hardware, shape metadata, and all 5 Machs."""
    if not ref_path.is_file():
        return False
    if hw_rec.get("geom") != shape or shape_meta.get("shape_name") != shape:
        return False
    if not np.allclose(np.asarray(hw_rec.get("x_s", []), dtype=float), np.asarray(LOCKED_X_S, dtype=float), atol=1e-6):
        return False
    if abs(float(hw_rec.get("x_w_m", -1.0)) - float(LOCKED_X_W)) > 1e-6:
        return False
    xm = np.asarray(shape_meta.get("x_m", []), dtype=float)
    if xm.shape != (3,) or not np.all(np.isfinite(xm)):
        return False
    if not (np.all(xm >= np.array([-40.0, -15.0, 0.0])) and np.all(xm <= np.array([40.0, 15.0, 2500.0]))):
        return False
    try:
        refs = read_json(ref_path)
    except (OSError, ValueError):
        return False
    if not isinstance(refs, list) or len(refs) != len(conditions):
        return False
    expected_cg = np.asarray(hw_rec["cg_total_basic_m"], dtype=float)
    expected_mass = float(hw_rec["total_mass_kg"])
    expected_I = np.asarray(hw_rec["I_total_frd_kg_m2"], dtype=float)
    for c in conditions:
        matches = [r for r in refs if isinstance(r, dict) and abs(float(r.get("mach", -1.0)) - float(c["mach"])) < 1e-9]
        if len(matches) != 1:
            return False
        rec = matches[0]
        ref_cg = rec.get("cg_basic_m")
        if ref_cg is None or not np.allclose(np.asarray(ref_cg, dtype=float), expected_cg, atol=1e-6, rtol=0.0):
            return False
        for pos_key in ("sref_m2", "cref_m", "bref_m", "L_over_D", "K_A_mach"):
            val = rec.get(pos_key)
            if val is None or not np.isfinite(float(val)) or float(val) <= 0.0:
                return False
        if float(rec.get("trim_residual", 1.0)) >= 1e-8:
            return False
        rm = np.asarray(rec.get("rigid_moment_per_ctrl_Nm_rad", []), dtype=float)
        if rm.shape != (3, 3) or not np.all(np.isfinite(rm)):
            return False
        if "shape_name" in rec and rec["shape_name"] != shape:
            return False
        if "total_mass_kg" in rec and abs(float(rec["total_mass_kg"]) / expected_mass - 1.0) > 1e-6:
            return False
        if "I_total_frd_kg_m2" in rec:
            ref_I = np.asarray(rec["I_total_frd_kg_m2"], dtype=float)
            if ref_I.shape != (3, 3) or np.linalg.norm(ref_I - expected_I) / max(np.linalg.norm(expected_I), 1.0) > 1e-6:
                return False
        if "x_m" in rec and not np.allclose(np.asarray(rec["x_m"], dtype=float).ravel(), xm, atol=1e-6):
            return False
        if "x_s" in rec and not np.allclose(np.asarray(rec["x_s"], dtype=float).ravel(), LOCKED_X_S, atol=1e-6):
            return False
        if "x_w_m" in rec and abs(float(rec["x_w_m"]) - float(LOCKED_X_W)) > 1e-6:
            return False
    return True


def _symmetrize_nodal_forces(forces: dict[int, np.ndarray], model, mirror_map: dict[int, int]) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """Average each force vector with its mirror partner across y=0 for exact load symmetry."""
    sym: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
    refl = np.array([1.0, -1.0, 1.0])
    for nid, f in forces.items():
        fv = np.asarray(f, dtype=float)
        mn = mirror_map[int(nid)]
        sym[int(nid)] += 0.5 * fv
        sym[mn] += 0.5 * (fv * refl)
    # Audit global force/moment symmetry
    f_tot = np.zeros(3)
    m_tot = np.zeros(3)
    for nid, f in sym.items():
        f_tot += f
        m_tot += np.cross(np.asarray(model.nodes[nid].xyz, dtype=float), f)
    fz = max(abs(float(f_tot[2])), 1e-30)
    stats = {
        "Fz_N": float(f_tot[2]),
        "Fy_over_Fz": abs(float(f_tot[1])) / fz,
        "Mx_over_Fz_m": abs(float(m_tot[0])) / fz,
        "Mz_over_Fz_m": abs(float(m_tot[2])) / fz,
    }
    require(stats["Fy_over_Fz"] < 1e-10 and stats["Mx_over_Fz_m"] < 1e-10 and stats["Mz_over_Fz_m"] < 1e-10,
            f"Symmetrized SOL101 load residual too large: {stats}")
    return dict(sym), stats


def stage_prepare(config: dict, shapes: list[str], *, run: bool = False) -> dict[str, Any]:
    ch4_struct = chapter4_module(config, "ch4_structure")
    ch4_aero = chapter4_module(config, "ch4_aero_static")
    ch4_cfg = chapter4_module(config, "ch4_config")
    root = m6_root()
    root.mkdir(parents=True, exist_ok=True)
    summaries = {}

    for shape in shapes:
        src_case = m4_root() / shape
        case = contained(root / shape)
        case.mkdir(parents=True, exist_ok=True)
        (case / "results_analysis").mkdir(exist_ok=True)

        raw_in = src_case / "sculptor_geom/structure/structure.bdf"
        raw_sym = case / "sculptor_geom/structure/structure_sym_raw.bdf"
        audit_path = case / "results_analysis/symmetry_audit.json"
        if not raw_sym.is_file():
            sym_audit = symmetrize_raw_bdf(raw_in, raw_sym, keep_side="left", write_audit_json=audit_path)
        else:
            sym_audit = read_json(audit_path)

        # Size and mount D3_04 hardware onto symmetric raw BDF (reuse if already built & verified)
        hw_path = case / "hardware_mass_properties.json"
        if (case / "structure.bdf").is_file() and hw_path.is_file() and (case / "shape_metadata.json").is_file():
            hw_rec = read_json(hw_path)
            summaries[shape] = {"bare_mass_kg": hw_rec["bare_mass_kg"], "mount_mirror_closed": True, "reused_structure": True}
            continue
        base_sym = read_bdf_no_xref(raw_sym, punch=True)
        d3.check_raw_structure(base_sym, ch4_cfg.SIZING_GROUPS)
        result = ch4_struct.prepare_sized_mounted_structure(
            raw_sym,
            LOCKED_X_S,
            LOCKED_X_W,
            case / "structure.bdf",
            mass_ns_kg=config["hardware"]["nonstructural_mass_kg"],
            base_model=base_sym,
        )
        truth = result["mass_properties"]
        require(truth["bare_mass_kg"] <= MASS_MAX_KG,
                f"{shape} zero-mass-gain exceeded: {truth['bare_mass_kg']:.3f} > {MASS_MAX_KG:.3f}")
        struct_written = read_bdf_no_xref(case / "structure.bdf", punch=True)
        actual = ch4_struct.combine_mass_properties_from_groups(
            ch4_struct.compute_5group_mass_properties(struct_written),
            [1.0] * 4,
            0.0,
            mass_ns_kg=0.0,
            groups_are_raw_bdf=False,
        )
        errors = d3.mass_consistency(truth, actual)
        # Hard check mounted 4000 kg CG/inertia symmetry
        cg = truth["cg_total_basic_m"]
        imat = np.asarray(truth["I_total_basic_kg_m2"])
        require(abs(cg[1]) < 1e-10 and abs(imat[0, 1]) / imat[0, 0] < 1e-10 and abs(imat[1, 2]) / imat[0, 0] < 1e-10,
                f"{shape} mounted structure asymmetry: cg_y={cg[1]}, Ixy={imat[0,1]}, Iyz={imat[1,2]}")
        # Verify 4000 kg mount RBE3 support is mirror-closed
        mirror_map = _mirror_node_lookup(struct_written)
        mount_rbe = struct_written.rigid_elements[result["mount"]["rbe3_id"]]
        sup_nodes = {int(g) for grp in mount_rbe.Gijs for g in grp}
        mount_mirror_ok = {mirror_map[n] for n in sup_nodes} == sup_nodes
        if not mount_mirror_ok:
            # Close support set symmetrically if a frame ring node pair wasn't selected evenly
            sym_sup = sorted(sup_nodes | {mirror_map[n] for n in sup_nodes})
            mount_rbe.Gijs = [sym_sup]
            ch4_struct.write_clean_structure_include(
                struct_written,
                case / "structure.bdf",
                header_comment=f"Ch5 m6 symmetric x_s={LOCKED_X_S} x_w={LOCKED_X_W}m",
            )
            struct_written = read_bdf_no_xref(case / "structure.bdf", punch=True)
            result["mount"]["support_count"] = len(sym_sup)
            result["mount"]["support_mirror_closed"] = True
        else:
            result["mount"]["support_mirror_closed"] = True

        src_meta = read_json(src_case / "shape_metadata.json")
        hw_rec = dict(
            **truth,
            candidate_id="D3_04",
            geom=shape,
            x_s=LOCKED_X_S,
            x_w_m=LOCKED_X_W,
            mount_info=result["mount"],
            monitors=result["monitors"],
            uses_nsm=result["uses_nsm_19103"],
            analytical_closure_relative=errors,
            source_raw_bdf=str(raw_in),
            symmetric_raw_bdf=str(raw_sym),
            keep_side="left",
            tail_rbe3_counts=sym_audit["tail_rbe3_counts"],
            tail_root_rbe3_counts=sym_audit["tail_root_rbe3_counts"],
        )
        write_json(case / "hardware_mass_properties.json", hw_rec)
        write_json(case / "shape_metadata.json", src_meta)
        summaries[shape] = {"bare_mass_kg": truth["bare_mass_kg"], "mount_mirror_closed": True, "nodes": len(struct_written.nodes)}

    # Compute exact symmetric rigid aero transfer + trim on 6002 MATLAB R2026b when missing or physically stale
    missing_refs = []
    for s in shapes:
        case = contained(root / s)
        hw_rec = read_json(case / "hardware_mass_properties.json")
        shape_meta = read_json(case / "shape_metadata.json")
        ref_path = case / "results_analysis/hardware_rigid_reference.json"
        if not _rigid_reference_matches_hardware(ref_path, hw_rec, shape_meta, s, config["conditions"]):
            missing_refs.append(s)
    if missing_refs:
        _generate_rigid_references_6002(missing_refs, run=run, solver_enabled=bool(config["solver_enabled"]))

    # Build strictly mirror-symmetric aero_sub3, aero_sub7, sol101_loads, and SOL103/SOL101 decks
    for shape in shapes:
        src_case = m4_root() / shape
        case = contained(root / shape)
        hw_rec = read_json(case / "hardware_mass_properties.json")
        refs = read_json(case / "results_analysis/hardware_rigid_reference.json")
        struct_model = read_bdf_no_xref(case / "structure.bdf", punch=True)
        mirror_map = _mirror_node_lookup(struct_model)

        sub3_info = _build_symmetric_aero_sub3(config, src_case / "aero_sub3", struct_model, case / "aero_sub3", hw_rec["cg_total_basic_m"])
        sub3_ver = _verify_aero_symmetry(case / "aero_sub3", struct_model)
        build_aligned_geometry(local_cfg(config, case), shape, 7)
        sub7_ver = _verify_aero_symmetry(case / "aero_sub7", struct_model, area_tol=1e-5)

        cache3 = dict(np.load(case / "aero_sub3/aero_geometry_cache.npz"))
        loads = new_bulk_model()
        loads.add_param("INREL", [-2])
        loads.add_param("COUPMASS", [1])
        loads.add_param("POST", [-1])
        load_sym = {}
        for i, c in enumerate(config["conditions"], 1):
            ref = next(r for r in refs if abs(r["mach"] - c["mach"]) < 1e-9)
            forces = ch4_aero.build_maneuver_nodal_forces(
                struct_model,
                cache3,
                mach=c["mach"],
                q_pa=c["q_nom_Pa"],
                n_z_trim=c["n_z"],
                total_mass_kg=hw_rec["total_mass_kg"],
                alpha_trim_rad=np.deg2rad(ref["trim_alpha_deg"]),
                de_trim_rad=np.deg2rad(ref["trim_deg"][0]),
                cl_caero_flex_per_rad=ref["CL_alpha"],
                cl_de_caero_flex_per_rad=ref["CL_de"],
                sref=ref["sref_m2"],
            )
            sym_forces, fstats = _symmetrize_nodal_forces(forces, struct_model, mirror_map)
            load_sym[str(c["mach"])] = fstats
            for nid, fv in sorted(sym_forces.items()):
                loads.add_force(100 + i, nid, 1.0, fv.tolist())
        d3.structural_decks(case, hw_rec["uses_nsm"], "".join(render_bulk_data_lines(loads, size=16, is_double=True)))
        summaries[shape].update(aero_sub3=sub3_info, aero_sub3_verify=sub3_ver, aero_sub7_verify=sub7_ver, load_symmetry=load_sym)

    prep_name = "prepare_summary.json" if _is_full_shapes(shapes) else "prepare_summary_partial.json"
    write_json(root / "results_analysis" / prep_name, summaries)
    return summaries


def _struct_tasks_split(shapes: list[str]) -> tuple[list[dict], list[dict]]:
    tasks_3389 = []
    for shape in shapes:
        for kind in ("sol103", "sol101"):
            tasks_3389.append({"relative_case": f"{REMOTE_PREFIX}/{shape}/{kind}", "deck": f"main_{kind}.bdf", "required": [f"main_{kind}.op2"]})
    return tasks_3389, []


def stage_submit_struct(config: dict, shapes: list[str], *, run: bool = False) -> dict[str, Any]:
    require(run and bool(config["solver_enabled"]), "submit-struct requires explicit --run and solver_enabled=true.")
    t3389, t6002 = _struct_tasks_split(shapes)
    require(bool(t3389 or t6002), f"No structure tasks selected for shapes={shapes}.")
    receipts = {}
    if t3389:
        receipts["3389"] = dnr.submit_batch(
            "3389", m6_root(), REMOTE_PREFIX, t3389, "m6_struct_3389",
            smp=6, memory="12gb", max_workers=10, timeout_seconds=10800,
            run=run, solver_enabled=bool(config["solver_enabled"]),
        )
    if t6002:
        receipts["6002"] = dnr.submit_batch(
            "6002", m6_root(), REMOTE_PREFIX, t6002, "m6_struct_6002",
            smp=6, memory="12gb", max_workers=4, timeout_seconds=10800,
            run=run, solver_enabled=bool(config["solver_enabled"]),
        )
    rec_name = "struct_submit_receipts.json" if _is_full_shapes(shapes) else "struct_submit_receipts_partial.json"
    write_json(m6_root() / "results_analysis" / rec_name, receipts)
    return receipts


def stage_collect_struct(shapes: list[str]) -> dict[str, Any]:
    t3389, t6002 = _struct_tasks_split(shapes)
    out = {}
    if t3389:
        out["3389"] = dnr.collect_batch("3389", m6_root(), REMOTE_PREFIX, t3389)
    if t6002:
        out["6002"] = dnr.collect_batch("6002", m6_root(), REMOTE_PREFIX, t6002)
    col_name = "struct_collect_status.json" if _is_full_shapes(shapes) else "struct_collect_status_partial.json"
    write_json(m6_root() / "results_analysis" / col_name, out)
    return out


def stage_postprocess_struct(config: dict, shapes: list[str]) -> dict[str, Any]:
    from Nastran.ch5_rt_ase.modal_basis import run as run_modal

    gate_rows = {}
    all_pass = True
    for shape in shapes:
        case = contained(m6_root() / shape)
        out = case / "results_analysis"
        truth = read_json(case / "hardware_mass_properties.json")
        adapter = out / "modal_mass_reference.json"
        write_json(
            adapter,
            {
                "strategies": {
                    "M6": {
                        "per_mach": [
                            {
                                "native_mass_kg": truth["total_mass_kg"],
                                "native_cg_basic_m": truth["cg_total_basic_m"],
                                "native_I_frd_kg_m2": truth["I_total_frd_kg_m2"],
                            }
                        ]
                    }
                }
            },
        )
        summary = run_modal(dict(local_cfg(config, case), handoff=str(adapter), handoff_strategy="M6", handoff_condition_index=0))
        struct_model = read_bdf_no_xref(case / "structure.bdf", punch=True)
        real_root = _tail_root_rbe3_counts(struct_model)
        real_tail = _tail_rbe3_side_counts(struct_model)
        summary["tail_connection_audit"] = {
            "left_rbe_bridges": real_root["left"],
            "right_rbe_bridges": real_root["right"],
            "centerline_rbe_bridges": real_root["centerline"],
            "tail_zone_rbe3": real_tail,
            "source": "COMPUTED_FROM_SYMMETRIC_STRUCTURE_BDF",
            "frozen_structure_modified": False,
        }
        packet = {k: v for k, v in loadmat(out / "modal_basis.mat").items() if not k.startswith("__")}
        packet.update(total_mass_kg=truth["total_mass_kg"], I_frd_kg_m2=np.asarray(truth["I_total_frd_kg_m2"]),
                      native_I_frd_kg_m2=np.asarray(summary["mass"]["native_I_frd_kg_m2"]))
        savemat(out / "modal_basis.mat", packet, do_compression=True)
        summary["imu_fwd_slopes_frd"] = packet["imu_slopes_frd"][0].tolist()
        write_json(out / "modal_baseline_summary.json", summary)

        statics = d3.static_checks(config, case)
        # Hard symmetry & decoupling audit on selected 12 modes
        import csv
        with (out / "selected_modes_global12.csv").open(encoding="utf-8-sig") as f:
            sel_modes = list(csv.DictReader(f))
        slopes = np.asarray(packet["imu_slopes_frd"][0], dtype=float)  # (3, 12) FRD [psi_x, psi_y, psi_z]
        max_sym_psi_xz = 0.0
        max_asym_psi_y = 0.0
        min_abs_rho = 1.0
        for j, mrow in enumerate(sel_modes):
            rho = float(mrow["mirror_correlation"])
            min_abs_rho = min(min_abs_rho, abs(rho))
            fam = mrow["family"]
            if fam == "S":
                max_sym_psi_xz = max(max_sym_psi_xz, float(max(abs(slopes[0, j]), abs(slopes[2, j]))))
            elif fam == "A":
                max_asym_psi_y = max(max_asym_psi_y, float(abs(slopes[1, j])))

        nat_cg = summary["mass"]["native"]["cg_m"]
        nat_i = np.asarray(summary["mass"]["native_I_frd_kg_m2"], dtype=float)
        ixx = max(abs(float(nat_i[0, 0])), 1e-30)
        ixy_ratio = abs(float(nat_i[0, 1])) / ixx
        iyz_ratio = abs(float(nat_i[1, 2])) / ixx
        counts = summary["selected_counts"]
        passed = (
            summary["basis_status"] == "PASS"
            and summary["wrbm"]["status"] == "PASS"
            and statics["status"] == "PASS"
            and counts["MIXED"] == 0
            and real_root["left"] == real_root["right"]
            and min_abs_rho >= 0.99
            and max_sym_psi_xz < 1e-5
            and max_asym_psi_y < 1e-5
            and abs(nat_cg[1]) < 1e-8
            and ixy_ratio < 1e-6
            and iyz_ratio < 1e-6
        )
        all_pass = all_pass and passed
        gate_rows[shape] = {
            "status": "PASS" if passed else "FAIL",
            "basis_status": summary["basis_status"],
            "wrbm_status": summary["wrbm"]["status"],
            "static_status": statics["status"],
            "selected_counts": counts,
            "min_abs_mirror_corr": min_abs_rho,
            "frequencies_Hz": np.asarray(packet["frequency_Hz"]).ravel().tolist(),
            "left_rbe_bridges": real_root["left"],
            "right_rbe_bridges": real_root["right"],
            "max_S_mode_psi_xz_rad_per_eta": max_sym_psi_xz,
            "max_A_mode_psi_y_rad_per_eta": max_asym_psi_y,
            "native_y_cg_m": float(nat_cg[1]),
            "native_abs_Ixy_over_Ixx": ixy_ratio,
            "native_abs_Iyz_over_Ixx": iyz_ratio,
            "static_conditions": statics["conditions"],
        }

    is_full = _is_full_shapes(shapes)
    report = {
        "status": "PASS" if all_pass else "FAIL",
        "scope": "FULL" if is_full else "PARTIAL",
        "shapes": gate_rows,
    }
    sym_name = "symmetry_gate_summary.json" if is_full else "symmetry_gate_summary_partial.json"
    write_json(m6_root() / "results_analysis" / sym_name, report)
    return report


def _build_m6_piston_samples(config: dict, case: Path, mach: float, *, calibrate: bool = True) -> dict[str, Any]:
    """Generate hypersonic unsteady piston GAFs with optional Fluent wing/V-tail calibration."""
    from scipy.io import loadmat

    from Nastran.ch5_rt_ase.aero_gaf import frequency_plan
    from Nastran.ch5_rt_ase.piston_unsteady import (
        apply_fluent_piston_calibration,
        static_from_chapter4,
        unsteady_piston,
    )
    from Nastran.pynastran_adapter import read_bdf_no_xref

    model = read_bdf_no_xref(case / "structure.bdf", punch=True)
    packet = loadmat(case / "results_analysis/modal_basis.mat")
    lookup = {int(n): i for i, n in enumerate(packet["node_ids"].ravel())}
    ids = sorted({n for e in model.elements.values() if 1 <= e.pid <= 12 for n in e.node_ids})
    xyz = np.array([model.nodes[n].xyz for n in ids])
    phi = packet["eigenvectors"][[lookup[n] for n in ids], :3, :]
    geometry = dict(np.load(case / "aero_sub3/aero_geometry_cache.npz"))
    cref = float(read_bdf_no_xref(case / "aero_sub3/aero.bdf", punch=True).aeros.cref)
    ref_rows = read_json(case / "results_analysis/hardware_rigid_reference.json")
    row = next(r for r in ref_rows if abs(float(r["mach"]) - float(mach)) < 1e-8)
    alpha = float(np.deg2rad(row["trim_alpha_deg"]))
    condition = next(c for c in config["conditions"] if abs(float(c["mach"]) - float(mach)) < 1e-8)

    static = static_from_chapter4(
        config,
        geometry["centers"],
        geometry["normals"],
        geometry["areas"],
        geometry["components"],
        phi,
        xyz,
        packet["cg_basic_m"].ravel(),
        geometry["D1JE_z51"],
        mach=mach,
        alpha_ref_rad=alpha,
    )
    cal_info: dict[str, Any] = {"k_wing": 1.0, "k_vtail": 1.0, "calibrated": False}
    if calibrate:
        require("rigid_moment_per_ctrl_Nm_rad" in row, f"{case.name} Ma={mach} missing rigid_moment_per_ctrl_Nm_rad.")
        static, info = apply_fluent_piston_calibration(
            static,
            geometry["components"],
            geometry["areas"],
            float(condition["q_nom_Pa"]),
            row["rigid_moment_per_ctrl_Nm_rad"],
        )
        cal_info = dict(info, calibrated=True)

    frequencies = packet["frequency_Hz"].ravel() * np.sqrt(float(condition["E_GPa"]) / 70.0)
    k, roles = frequency_plan(
        max(0.001, 0.2 * np.pi * float(np.min(frequencies)) * cref / float(condition["speed_m_s"])),
        max(0.2, 1.5 * np.pi * float(np.max(frequencies)) * cref / float(condition["speed_m_s"])),
    )
    k[3:] = np.linspace(k[3], k[-1], 25)
    q = unsteady_piston(static, geometry["centers"], geometry["normals"], geometry["areas"], k, cref, 10.0)
    zero = unsteady_piston(static, geometry["centers"], geometry["normals"], geometry["areas"], [0.0], cref, 10.0)[0].real
    error = float(np.linalg.norm(zero[:, :21] - static["Q_phys"]) / max(np.linalg.norm(static["Q_phys"]), 1e-30))
    gust_error = float(np.linalg.norm(zero[:, -1] - zero[:, 4]) / max(np.linalg.norm(zero[:, 4]), 1e-30))
    require(max(error, gust_error) < 1e-10, f"{case.name} Ma={mach} static piston closure failed: {error}, {gust_error}")

    dissipation = -q[0, :, :18].imag / float(k[0])
    dissipation = 0.5 * (dissipation + dissipation.T)
    min_diss_eig = float(np.min(np.linalg.eigvalsh(dissipation)))
    require(min_diss_eig >= -1e-10, f"{case.name} Ma={mach} non-dissipative piston Qhh: min_eig={min_diss_eig}")

    mass = np.eye(18)
    mass[:6, :6] = packet["native_to_physical_rigid"].T @ packet["native_to_physical_rigid"]
    stiff = np.zeros((18, 18))
    stiff[6:, 6:] = np.diag((2 * np.pi * packet["frequency_Hz"].ravel()) ** 2)
    directory = case / ("piston_Ma" + _mach_tag(mach))
    directory.mkdir(exist_ok=True)
    np.savez_compressed(
        directory / "physical_gaf.npz",
        k=k,
        roles=roles,
        Q=q,
        Q0=zero,
        M_phys=mass,
        K_phys_E0=stiff,
        mach=mach,
        cref_m=cref,
        x_ref_basic_m=10.0,
        static_identity_error=error,
        gust_static_identity_error=gust_error,
        alpha_ref_rad=alpha,
        is_causal_gust_reference=bool(geometry["centers"][:, 0].min() >= 10.0),
        piston_calibrated=bool(calibrate),
        k_wing=float(cal_info["k_wing"]),
        k_vtail=float(cal_info["k_vtail"]),
    )
    return {
        "mach": mach,
        "status": "PASS",
        "static_error": error,
        "gust_static_error": gust_error,
        "min_dissipation_eig": min_diss_eig,
        "calibration": cal_info,
    }


def _piston_targets(shapes: list[str]) -> list[tuple[str, float]]:
    return [(s, m) for s in shapes for m in SHAPE_MACHS[s] if m >= 8.0]


def stage_piston_fit(config: dict, targets: list[tuple[str, float]]) -> dict[str, Any]:
    from Nastran.ch5_rt_ase.m2_fit import finalize_case, fit_case
    from Nastran.ch5_rt_ase.native_checks import piston_pk_check

    require(bool(targets), "piston-fit requires at least one hypersonic target (Ma >= 8.0).")
    rows = []
    for shape, mach in targets:
        case = contained(m6_root() / shape)
        cfg = local_cfg(config, case)
        ps = _build_m6_piston_samples(cfg, case, mach, calibrate=True)
        directory = case / ("piston_Ma" + _mach_tag(mach))
        for stale in (
            "rfa_holdout_validation.json",
            "rfa_final_validation.json",
            "ms_holdout_selected.npz",
            "piston_PK_validation.json",
            "validated_hybrid_packet.mat",
            "validated_state_zeta00.mat",
            "validated_state_zeta01.mat",
        ):
            (directory / stale).unlink(missing_ok=True)
        hold = fit_case(directory, True, cfg)
        require(
            hold.get("status") == "HOLDOUT_PASS_PENDING_FINAL_BLIND" and hold["holdout_score"] <= 1.0,
            f"{shape} Ma={mach} holdout failed: {hold}",
        )
        final = finalize_case(cfg, directory)
        require(final["status"] == "PASS", f"{shape} Ma={mach} final blind failed: {final}")
        pk = piston_pk_check(cfg, directory)
        require(pk["status"] == "PASS", f"{shape} Ma={mach} piston PK failed: {pk}")
        rows.append({"shape": shape, "mach": mach, "piston": ps, "holdout": hold["status"], "final": final["status"], "pk": pk["status"]})
    is_full = set(targets) == set(_piston_targets(list(ALL_SHAPES)))
    out = {
        "status": "PASS",
        "scope": "FULL" if is_full else "PARTIAL",
        "calibration_mode": "FLUENT_WING_VTAIL_SCALED",
        "conditions": rows,
    }
    summary_name = "piston_rfa_pk_summary.json" if is_full else "piston_rfa_pk_summary_partial.json"
    write_json(m6_root() / "results_analysis" / summary_name, out)
    return out


def _gaf_targets(shapes: list[str]) -> list[tuple[str, float]]:
    return [(s, m) for s in shapes for m in SHAPE_MACHS[s] if m <= 4.0]


def _expected_gaf_relative_cases(shapes: list[str], subdivision: int = 7) -> set[str]:
    return {
        f"{REMOTE_PREFIX}/{shape}/gaf_sub{subdivision}_Ma{_mach_tag(mach)}_shards/k{idx:02d}"
        for shape, mach in _gaf_targets(shapes)
        for idx in range(1, 29)
    }


def _expected_pk_relative_cases(shapes: list[str], subdivision: int = 7) -> set[str]:
    return {
        f"{REMOTE_PREFIX}/{shape}/pk_sweep_sub{subdivision}_Ma{_mach_tag(mach)}"
        for shape, mach in _gaf_targets(shapes)
    }


def _select_and_verify_expected_tasks(
    tasks: list[dict],
    expected_rel_cases: set[str],
    *,
    strict_exact_manifest: bool = False,
) -> list[dict]:
    """Select tasks matching expected_rel_cases and reject missing, duplicate, or unexpected entries."""
    require(bool(expected_rel_cases), "Expected task set must be non-empty.")
    all_rels = [str(t.get("relative_case", "")) for t in tasks]
    if strict_exact_manifest:
        unexpected = sorted(set(all_rels) - expected_rel_cases)
        require(not unexpected, f"Unexpected tasks in manifest: {unexpected[:5]}")
    selected = [t for t in tasks if t.get("relative_case") in expected_rel_cases]
    sel_rels = [t["relative_case"] for t in selected]
    require(len(sel_rels) == len(set(sel_rels)), f"Duplicate tasks in manifest for {sorted(expected_rel_cases)[:3]}")
    missing = sorted(expected_rel_cases - set(sel_rels))
    require(not missing, f"Incomplete task manifest (missing {len(missing)} expected tasks, e.g. {missing[:3]}).")
    return selected


def _load_scoped_task_manifest(full_name: str, partial_name: str, expected_rel_cases: set[str], *, is_full: bool) -> list[dict]:
    ra = m6_root() / "results_analysis"
    full_path = ra / full_name
    partial_path = ra / partial_name
    if not is_full and partial_path.is_file():
        cand = read_json(partial_path).get("tasks", [])
        if expected_rel_cases <= {t.get("relative_case") for t in cand}:
            return _select_and_verify_expected_tasks(cand, expected_rel_cases, strict_exact_manifest=False)
    require(full_path.is_file(), f"Missing task manifest: {full_path}")
    cand = read_json(full_path).get("tasks", [])
    return _select_and_verify_expected_tasks(cand, expected_rel_cases, strict_exact_manifest=is_full)


def stage_rebuild_aero(config: dict, shapes: list[str]) -> dict[str, Any]:
    """Rebuild aero_sub3 + aero_sub7 with 2D IPS dedup without touching structure/SOL103/SOL101/piston."""
    out = {}
    for shape in shapes:
        src_case = m4_root() / shape
        case = contained(m6_root() / shape)
        hw_rec = read_json(case / "hardware_mass_properties.json")
        struct_model = read_bdf_no_xref(case / "structure.bdf", punch=True)
        sub3_info = _build_symmetric_aero_sub3(config, src_case / "aero_sub3", struct_model, case / "aero_sub3", hw_rec["cg_total_basic_m"])
        sub3_ver = _verify_aero_symmetry(case / "aero_sub3", struct_model)
        build_aligned_geometry(local_cfg(config, case), shape, 7)
        sub7_ver = _verify_aero_symmetry(case / "aero_sub7", struct_model, area_tol=1e-5)
        out[shape] = {"sub3": sub3_ver, "sub7": sub7_ver, "sub3_boxes": sub3_info["box_count"]}
    verify_name = "rebuild_aero_verify.json" if _is_full_shapes(shapes) else "rebuild_aero_verify_partial.json"
    write_json(m6_root() / "results_analysis" / verify_name, out)
    return out


def stage_prepare_gaf(config: dict, shapes: list[str], subdivision: int = 7) -> dict[str, Any]:
    from Nastran.ch5_rt_ase.sharded_gaf import prepare_shards

    targets = _gaf_targets(shapes)
    require(bool(targets), f"prepare-gaf requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    expected = _expected_gaf_relative_cases(shapes, subdivision)
    all_tasks = []
    for shape, mach in targets:
        case = contained(m6_root() / shape)
        cfg = local_cfg(config, case)
        d3.prepare_gaf(config, case, mach, subdivision)
        tasks = prepare_shards(cfg, shape, mach, subdivision)
        for t in tasks:
            t["relative_case"] = re.sub(r"^m2_pilot_and_inheritance/", f"{REMOTE_PREFIX}/", t["relative_case"])
            all_tasks.append(t)
    _select_and_verify_expected_tasks(all_tasks, expected, strict_exact_manifest=True)
    is_full = set(targets) == set(_gaf_targets(list(ALL_SHAPES)))
    manifest_name = "gaf_all_tasks.json" if is_full else "gaf_partial_tasks.json"
    write_json(
        m6_root() / "results_analysis" / manifest_name,
        {"subdivision": subdivision, "scope": "FULL" if is_full else "PARTIAL", "task_count": len(all_tasks), "tasks": all_tasks},
    )
    return {"task_count": len(all_tasks), "scope": "FULL" if is_full else "PARTIAL"}


def _split_gaf_tasks(tasks: list[dict]) -> tuple[list[dict], list[dict]]:
    """Assign 140 shards (all PF + PM Ma1.4/4.0) to fast 3389 (63 threads), 28 PM Ma0.6 to 6002."""
    t6002 = [t for t in tasks if "/PM_D_star_Ma0p6/" in t["relative_case"]]
    t3389 = [t for t in tasks if "/PM_D_star_Ma0p6/" not in t["relative_case"]]
    return t3389, t6002


def _filter_tasks_by_shapes(tasks: list[dict], shapes: list[str], *, kind: str = "gaf", subdivision: int = 7) -> list[dict]:
    expected = (
        _expected_gaf_relative_cases(shapes, subdivision)
        if kind == "gaf"
        else _expected_pk_relative_cases(shapes, subdivision)
    )
    return _select_and_verify_expected_tasks(tasks, expected, strict_exact_manifest=False)


def stage_submit_gaf(config: dict, shapes: list[str], *, run: bool = False, subdivision: int = 7) -> dict[str, Any]:
    require(run and bool(config["solver_enabled"]), "submit-gaf requires explicit --run and solver_enabled=true.")
    targets = _gaf_targets(shapes)
    require(bool(targets), f"submit-gaf requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    is_full = set(targets) == set(_gaf_targets(list(ALL_SHAPES)))
    expected = _expected_gaf_relative_cases(shapes, subdivision)
    tasks = _load_scoped_task_manifest("gaf_all_tasks.json", "gaf_partial_tasks.json", expected, is_full=is_full)
    t3389, t6002 = _split_gaf_tasks(tasks)
    # Sort heavier Ma=4.0/1.4 first to reduce tail stragglers
    def prio(t: dict) -> tuple[int, str]:
        r = t["relative_case"]
        return (0 if "Ma4p0" in r else 1 if "Ma1p4" in r else 2, r)
    t3389.sort(key=prio)
    t6002.sort(key=prio)
    receipts = {}
    if t3389:
        receipts["3389"] = dnr.submit_batch(
            "3389", m6_root(), REMOTE_PREFIX, t3389, "m6_gaf_3389",
            smp=3, memory="10gb", max_workers=21, timeout_seconds=10800,
            run=run, solver_enabled=bool(config["solver_enabled"]),
        )
    if t6002:
        receipts["6002"] = dnr.submit_batch(
            "6002", m6_root(), REMOTE_PREFIX, t6002, "m6_gaf_6002",
            smp=3, memory="10gb", max_workers=10, timeout_seconds=10800,
            run=run, solver_enabled=bool(config["solver_enabled"]),
        )
    rec_name = "gaf_submit_receipts.json" if is_full else "gaf_submit_receipts_partial.json"
    write_json(m6_root() / "results_analysis" / rec_name, receipts)
    return receipts


def stage_collect_gaf(shapes: list[str], subdivision: int = 7) -> dict[str, Any]:
    targets = _gaf_targets(shapes)
    require(bool(targets), f"collect-gaf requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    is_full = set(targets) == set(_gaf_targets(list(ALL_SHAPES)))
    expected = _expected_gaf_relative_cases(shapes, subdivision)
    tasks = _load_scoped_task_manifest("gaf_all_tasks.json", "gaf_partial_tasks.json", expected, is_full=is_full)
    t3389, t6002 = _split_gaf_tasks(tasks)
    out = {}
    if t3389:
        out["3389"] = dnr.collect_batch("3389", m6_root(), REMOTE_PREFIX, t3389)
    if t6002:
        out["6002"] = dnr.collect_batch("6002", m6_root(), REMOTE_PREFIX, t6002)
    counts = {node: {st: sum(r["status"] == st for r in rows) for st in sorted({r["status"] for r in rows})} for node, rows in out.items()}
    col_name = "gaf_collect_status.json" if is_full else "gaf_collect_status_partial.json"
    write_json(m6_root() / "results_analysis" / col_name, {"scope": "FULL" if is_full else "PARTIAL", "counts": counts, "nodes": out})
    return counts


def _gaf_cache_matches_modal(directory: Path, case: Path, shape: str, mach: float, subdivision: int) -> bool:
    """Verify assembled physical_gaf.npz matches current modal basis mass/inertia/ordered frequencies and shards."""
    audit_path = directory / "sharded_assembly_audit.json"
    gaf_path = directory / "physical_gaf.npz"
    gust_path = directory / "gust_training_kernel.npz"
    modal_path = case / "results_analysis/modal_basis.mat"
    if not (gaf_path.is_file() and gust_path.is_file() and audit_path.is_file() and modal_path.is_file()):
        return False
    try:
        audit = read_json(audit_path)
    except (OSError, ValueError):
        return False
    if audit.get("status") != "PASS" or int(audit.get("shard_count", 0)) != 28:
        return False
    if float(audit.get("max_mass_projection_diff", 1.0)) >= 1e-6 or float(audit.get("max_stiffness_projection_diff", 1.0)) >= 1e-6:
        return False
    rel = str(audit.get("relative_case", ""))
    if f"/{shape}/" not in rel or f"sub{subdivision}_Ma{_mach_tag(mach)}" not in rel:
        return False
    modal = loadmat(modal_path)
    if not (bool(np.asarray(modal["native_basis_valid"]).item()) and bool(np.asarray(modal["wrbm_native_valid"]).item())):
        return False
    mode_ids = np.asarray(modal["mode_ids"]).ravel()
    if mode_ids.shape != (12,):
        return False
    total_mass = float(np.asarray(modal["total_mass_kg"]).item())
    native_I = np.asarray(modal["native_I_frd_kg_m2"], dtype=float)
    f_modal = np.asarray(modal["frequency_Hz"], dtype=float).ravel()
    with np.load(gaf_path) as gdata:
        if abs(float(gdata["mach"]) - float(mach)) > 1e-8:
            return False
        m_phys = np.asarray(gdata["M_phys"], dtype=float)
        k_phys = np.asarray(gdata["K_phys_E0"], dtype=float)
        if m_phys.shape != (18, 18) or k_phys.shape != (18, 18):
            return False
        if not np.allclose(m_phys[:3, :3], total_mass * np.eye(3), rtol=1e-5, atol=1e-4):
            return False
        if np.linalg.norm(m_phys[3:6, 3:6] - native_I) / max(np.linalg.norm(native_I), 1.0) > 1e-5:
            return False
        if not np.allclose(m_phys[6:, 6:], np.eye(12), rtol=0.0, atol=1e-5):
            return False
        if np.max(np.abs(m_phys[:6, 6:])) > 1e-4:
            return False
        if np.max(np.abs(k_phys[:6, :])) > 1e-4 or np.max(np.abs(k_phys[:, :6])) > 1e-4:
            return False
        k_el = k_phys[6:, 6:]
        k_diag = np.diag(k_el)
        k_off = k_el - np.diag(k_diag)
        if np.max(np.abs(k_off)) / max(float(np.max(np.abs(k_diag))), 1.0) > 1e-6:
            return False
        f_gaf = np.sqrt(np.maximum(k_diag, 0.0)) / (2.0 * np.pi)
        if f_modal.shape != f_gaf.shape or not np.allclose(f_modal, f_gaf, rtol=1e-5, atol=1e-6):
            return False
        plan_path = directory / "frequency_plan.json"
        if plan_path.is_file():
            plan = read_json(plan_path)
            if abs(float(plan.get("cref_m", 0.0)) / float(gdata["cref_m"]) - 1.0) > 1e-6:
                return False
        proj_k01 = directory.parent / f"{directory.name}_shards/k01/native_projection.npz"
        if proj_k01.is_file():
            with np.load(proj_k01) as p01:
                if "M_phys" in p01 and np.linalg.norm(p01["M_phys"] - m_phys) / max(np.linalg.norm(m_phys), 1.0) > 1e-6:
                    return False
                if "K_phys_E0" in p01 and np.linalg.norm(p01["K_phys_E0"] - k_phys) / max(np.linalg.norm(k_phys), 1.0) > 1e-6:
                    return False
    return True


def _assemble_fit_pk_one(config: dict, shape: str, mach: float, subdivision: int, *, refit: bool = False) -> tuple[dict, dict]:
    from Nastran.ch5_rt_ase.m2_fit import audit_rfa_cache_entry, finalize_case, fit_case
    from Nastran.ch5_rt_ase.postprocess import prepare_pk_replay
    from Nastran.ch5_rt_ase.sharded_gaf import assemble_shards

    case = contained(m6_root() / shape)
    cfg = local_cfg(config, case)
    directory = case / f"gaf_sub{subdivision}_Ma{_mach_tag(mach)}"
    audit_path = directory / "sharded_assembly_audit.json"
    rfa_artifacts = (
        "rfa_holdout_validation.json",
        "rfa_final_validation.json",
        "ms_holdout_selected.npz",
        "validated_hybrid_packet.mat",
        "validated_state_zeta00.mat",
        "validated_state_zeta01.mat",
    )
    has_existing_rfa = any((directory / name).is_file() for name in rfa_artifacts)
    rebuilt_gaf = False
    if not _gaf_cache_matches_modal(directory, case, shape, mach, subdivision):
        if has_existing_rfa and not refit:
            raise ValueError(
                f"{shape} Ma={mach}: GAF/modal consistency check failed while existing RFA artifacts are present. "
                "Historical files preserved untouched; pass --refit to authorize rebuilding GAF and replacing RFA models."
            )
        assembled = assemble_shards(cfg, shape, mach, subdivision)
        assembled["relative_case"] = assembled["relative_case"].replace("m2_pilot_and_inheritance/", f"{REMOTE_PREFIX}/", 1)
        write_json(directory / "solver_state.json", {k: v for k, v in assembled.items() if k != "validation"})
        write_json(audit_path, assembled)
        rebuilt_gaf = True

    cache = audit_rfa_cache_entry(directory, config=cfg, require_training_msp=True, verify_offline=True)
    if cache["reusable"] and not rebuilt_gaf and not refit:
        hold = cache["hold"]
        final = cache["final"]
    elif has_existing_rfa and not refit:
        raise ValueError(
            f"{shape} Ma={mach} [{cache['status']}]: {cache['reason']} "
            "Historical cache preserved untouched; pass --refit explicitly to replace existing RFA artifacts."
        )
    else:
        for stale in rfa_artifacts:
            (directory / stale).unlink(missing_ok=True)
        hold = fit_case(directory, True, cfg, ranks=(12, 16, 20, 24, 28, 32))
        require(
            hold.get("status") == "HOLDOUT_PASS_PENDING_FINAL_BLIND" and hold["holdout_score"] <= 1.0,
            f"{shape} Ma={mach} holdout failed: status={hold.get('status')!r}, score={hold['holdout_score']:.4f}",
        )
        final = finalize_case(cfg, directory)
        require(final["status"] == "PASS", f"{shape} Ma={mach} final blind failed.")

    task = prepare_pk_replay(cfg, shape, mach, subdivision, "PKS")
    task["relative_case"] = re.sub(r"^m2_pilot_and_inheritance/", f"{REMOTE_PREFIX}/", task["relative_case"])
    row = {
        "shape": shape,
        "mach": mach,
        "order": hold["order"],
        "gust_state_count": hold.get("gust_state_count"),
        "holdout_score": hold["holdout_score"],
        "holdout": hold["status"],
        "final": final["status"],
        "cache_audit_status": cache["status"] if (cache["reusable"] and not rebuilt_gaf and not refit) else "REFITTED",
        "training_msp_pass": cache["training_msp_pass"] if (cache["reusable"] and not rebuilt_gaf and not refit) else final.get("training_msp_pass"),
    }
    return task, row


def stage_assemble_fit_pk(config: dict, shapes: list[str], subdivision: int = 7, *, refit: bool = False) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    targets = _gaf_targets(shapes)
    require(bool(targets), f"assemble-fit-pk requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    expected = _expected_pk_relative_cases(shapes, subdivision)
    pk_tasks = []
    fit_rows = []
    with ProcessPoolExecutor(max_workers=min(len(targets), 5)) as pool:
        futures = [pool.submit(_assemble_fit_pk_one, config, shape, mach, subdivision, refit=refit) for shape, mach in targets]
        for fut in futures:
            task, row = fut.result()
            pk_tasks.append(task)
            fit_rows.append(row)
    _select_and_verify_expected_tasks(pk_tasks, expected, strict_exact_manifest=True)
    is_full = set(targets) == set(_gaf_targets(list(ALL_SHAPES)))
    manifest_name = "pk_all_tasks.json" if is_full else "pk_partial_tasks.json"
    write_json(
        m6_root() / "results_analysis" / manifest_name,
        {"scope": "FULL" if is_full else "PARTIAL", "tasks": pk_tasks, "fits": fit_rows},
    )
    return {"fits": fit_rows, "pk_task_count": len(pk_tasks), "scope": "FULL" if is_full else "PARTIAL"}


def stage_submit_pk(config: dict, shapes: list[str], *, run: bool = False, subdivision: int = 7) -> dict[str, Any]:
    require(run and bool(config["solver_enabled"]), "submit-pk requires explicit --run and solver_enabled=true.")
    targets = _gaf_targets(shapes)
    require(bool(targets), f"submit-pk requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    is_full = set(targets) == set(_gaf_targets(list(ALL_SHAPES)))
    expected = _expected_pk_relative_cases(shapes, subdivision)
    tasks = _load_scoped_task_manifest("pk_all_tasks.json", "pk_partial_tasks.json", expected, is_full=is_full)
    receipt = dnr.submit_batch(
        "3389", m6_root(), REMOTE_PREFIX, tasks, "m6_pk_3389",
        smp=4, memory="10gb", max_workers=6, timeout_seconds=3600,
        run=run, solver_enabled=bool(config["solver_enabled"]),
    )
    rec_name = "pk_submit_receipt.json" if is_full else "pk_submit_receipt_partial.json"
    write_json(m6_root() / "results_analysis" / rec_name, receipt)
    return receipt


def stage_collect_finish_pk(config: dict, shapes: list[str], subdivision: int = 7) -> dict[str, Any]:
    from Nastran.ch5_rt_ase.native_checks import rfa_native_pk, validate_replay

    targets = _gaf_targets(shapes)
    require(bool(targets), f"collect-finish-pk requires at least one low/mid-Mach target (Ma <= 4.0) for shapes={shapes}.")
    full_targets = set(_gaf_targets(list(ALL_SHAPES)))
    requested_full = set(targets) == full_targets
    expected = _expected_pk_relative_cases(shapes, subdivision)
    tasks = _load_scoped_task_manifest("pk_all_tasks.json", "pk_partial_tasks.json", expected, is_full=requested_full)
    states = dnr.collect_batch("3389", m6_root(), REMOTE_PREFIX, tasks)
    require(len(states) == len(expected) and all(s.get("status") == "PASS" for s in states), f"PK replay failed: {states}")
    collected_rels = {s.get("relative_case") for s in states if s.get("status") == "PASS"}
    require(collected_rels == expected, f"Collected PK task set mismatch: {collected_rels ^ expected}")
    rows = []
    for shape, mach in targets:
        case = contained(m6_root() / shape)
        cfg = local_cfg(config, case)
        directory = case / f"gaf_sub{subdivision}_Ma{_mach_tag(mach)}"
        replay = case / f"pk_sweep_sub{subdivision}_Ma{_mach_tag(mach)}"
        validate_replay(cfg, replay)
        pk = rfa_native_pk(cfg, directory, subdivision)
        rows.append({"shape": shape, "mach": mach, "pk_status": pk["status"]})
    verified_pairs = {(r["shape"], float(r["mach"])) for r in rows}
    is_full = (
        len(rows) == len(full_targets)
        and verified_pairs == full_targets
        and collected_rels == _expected_pk_relative_cases(list(ALL_SHAPES), subdivision)
    )
    report = {
        "status": "PASS" if rows and all(r["pk_status"] == "PASS" for r in rows) else "FAIL",
        "scope": "FULL" if is_full else "PARTIAL",
        "conditions": rows,
    }
    summary_name = "pk_validation_summary.json" if is_full else "pk_validation_summary_partial.json"
    write_json(m6_root() / "results_analysis" / summary_name, report)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Chapter 5 m6_symmetric_c5_closing pipeline. "
            "Remote solver submissions (submit-struct, submit-gaf, submit-pk) and remote 6002 MATLAB "
            "reference generation during prepare (when local refs are missing or CG-stale) require --run "
            "and config['solver_enabled']=true."
        )
    )
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "prepare",
            "submit-struct",
            "collect-struct",
            "postprocess-struct",
            "piston-fit",
            "rebuild-aero",
            "prepare-gaf",
            "submit-gaf",
            "collect-gaf",
            "assemble-fit-pk",
            "submit-pk",
            "collect-finish-pk",
        ],
    )
    parser.add_argument("--shape", action="append", dest="shapes")
    parser.add_argument(
        "--run",
        action="store_true",
        default=False,
        help="Explicitly authorize remote Nastran submission or remote 6002 MATLAB execution.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        default=False,
        help="Explicitly refit existing RFA caches (including legacy caches lacking training_msp_pass).",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    shapes = args.shapes or list(ALL_SHAPES)
    require(set(shapes) <= set(ALL_SHAPES), f"Unknown shape in {shapes}")
    if args.stage == "prepare":
        res = stage_prepare(config, shapes, run=args.run)
    elif args.stage == "submit-struct":
        res = stage_submit_struct(config, shapes, run=args.run)
    elif args.stage == "collect-struct":
        res = stage_collect_struct(shapes)
    elif args.stage == "postprocess-struct":
        res = stage_postprocess_struct(config, shapes)
    elif args.stage == "piston-fit":
        targets = _piston_targets(shapes)
        res = stage_piston_fit(config, targets)
    elif args.stage == "rebuild-aero":
        res = stage_rebuild_aero(config, shapes)
    elif args.stage == "prepare-gaf":
        res = stage_prepare_gaf(config, shapes)
    elif args.stage == "submit-gaf":
        res = stage_submit_gaf(config, shapes, run=args.run)
    elif args.stage == "collect-gaf":
        res = stage_collect_gaf(shapes)
    elif args.stage == "assemble-fit-pk":
        res = stage_assemble_fit_pk(config, shapes, refit=args.refit)
    elif args.stage == "submit-pk":
        res = stage_submit_pk(config, shapes, run=args.run)
    else:
        res = stage_collect_finish_pk(config, shapes)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
