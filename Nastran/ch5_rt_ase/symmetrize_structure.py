"""Exact y=0 Clip-and-Mirror symmetrization for raw MA37B_RT structural BDFs.

Operates on raw (unmounted, 7/7/7/5 mm, NSM=19103) structure.bdf files and
produces strictly mirror-symmetric shells, beams, RBE3 couplings, NSM=19103
cards, and zero-mass rotational-inertia CONM2 cards with zero topological cracks.
"""
from __future__ import annotations

import copy
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pyNastran.bdf.bdf import BDF
from scipy.spatial import cKDTree

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.ch4_config import BARE_MASS_BASE_KG, MASS_NS_KG
from Nastran.ch4_structure import (
    compute_5group_mass_properties,
    has_nsm_mass_freezing,
    _element_nsm_map,
    validate_dependencies,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

# Left <-> Right lifting-surface skin PID mirror pairs (all other PIDs are shared/symmetric).
LEFT_TO_RIGHT_PID = {3: 7, 4: 8, 5: 9, 6: 10, 11: 12}
RIGHT_TO_LEFT_PID = {v: k for k, v in LEFT_TO_RIGHT_PID.items()}
WING_TAIL_SIDE_PAIRS = ((3, 7), (4, 8), (5, 9), (6, 10), (11, 12))
TAIL_ROOT_X_MIN = 22.0
TAIL_ABS_Y_MAX = 3.5


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _triangle_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    return 0.5 * float(np.linalg.norm(np.cross(p2 - p1, p3 - p1)))


def _pid_family(pid: int) -> int:
    """Collapse left/right skin PID pairs so remapped span_y0 RBE3 nodes match part family."""
    return RIGHT_TO_LEFT_PID.get(int(pid), int(pid))


def _mirror_conm2_inertia(inertia: list[float] | np.ndarray, *, on_plane: bool = False) -> list[float]:
    """Reflect Nastran CONM2 [I11, I21, I22, I31, I32, I33] across y=0."""
    i11, i21, i22, i31, i32, i33 = [float(v) for v in inertia]
    if on_plane:
        return [i11, 0.0, i22, i31, 0.0, i33]
    return [i11, -i21, i22, i31, -i32, i33]


def _symmetrize_beam_orientation(x_vec: np.ndarray, *, on_plane: bool = False) -> list[float]:
    """Reflect CBEAM orientation vector across y=0."""
    vx, vy, vz = [float(v) for v in x_vec]
    if on_plane:
        if abs(vy) >= max(abs(vx), abs(vz)):
            return [0.0, 1.0, 0.0]
        return [vx, 0.0, vz]
    return [vx, -vy, vz]


def _classify_y(y: float, y_tol: float, keep_side: str) -> int:
    """Return -1 (kept half), 0 (on y=0 plane), +1 (discarded/mirrored half)."""
    if abs(y) <= y_tol:
        return 0
    if keep_side == "left":
        return -1 if y < -y_tol else 1
    return -1 if y > y_tol else 1


def _mirror_pid_map(keep_side: str) -> dict[int, int]:
    return dict(LEFT_TO_RIGHT_PID) if keep_side == "left" else dict(RIGHT_TO_LEFT_PID)


def _node_pid_families(model: BDF) -> dict[int, set[int]]:
    out: dict[int, set[int]] = defaultdict(set)
    for elem in model.elements.values():
        fam = _pid_family(int(elem.pid))
        for nid in elem.node_ids:
            out[int(nid)].add(fam)
    return out


def _tail_rbe3_side_counts(model: BDF, y_tol: float = 1e-4) -> dict[str, int]:
    """Count RBE3 cards attached to left/right V-tail skin/internal zones."""
    tail_nodes = {
        int(n)
        for e in model.elements.values()
        if int(e.pid) in (5, 9, 11, 12, 13000018, 13000019, 13000022, 13000024)
        for n in e.node_ids
    }
    left = right = mid = 0
    for rbe in model.rigid_elements.values():
        if rbe.type != "RBE3":
            continue
        rnodes = {int(rbe.refgrid)} | {int(g) for grp in rbe.Gijs for g in grp}
        if not (rnodes & tail_nodes):
            continue
        ry = float(model.nodes[int(rbe.refgrid)].xyz[1])
        if ry < -y_tol:
            left += 1
        elif ry > y_tol:
            right += 1
        else:
            mid += 1
    return {"left": left, "right": right, "centerline": mid}


def _tail_root_rbe3_counts(model: BDF, y_tol: float = 1e-4) -> dict[str, int]:
    """Count left/right RBE3 bridges touching V-tail root skin (PID 5/9) and fuselage/frame."""
    left_tail = {int(n) for e in model.elements.values() if int(e.pid) in (5, 11) for n in e.node_ids}
    right_tail = {int(n) for e in model.elements.values() if int(e.pid) in (9, 12) for n in e.node_ids}
    left = right = mid = 0
    for rbe in model.rigid_elements.values():
        if rbe.type != "RBE3":
            continue
        ry = float(model.nodes[int(rbe.refgrid)].xyz[1])
        gset = {int(g) for grp in rbe.Gijs for g in grp} | {int(rbe.refgrid)}
        if gset & left_tail and not (gset & right_tail):
            left += 1
        elif gset & right_tail and not (gset & left_tail):
            right += 1
        elif (gset & left_tail) and (gset & right_tail):
            mid += 1
        elif abs(ry) > y_tol:
            continue
    return {"left": left, "right": right, "centerline": mid}


def audit_structure_symmetry(model: BDF, *, y_tol: float = 1e-4, coord_tol: float = 1e-10) -> dict[str, Any]:
    """Audit node bijection, element PID counts, RBE3 counts, and 5-group mass symmetry."""
    nodes = {int(nid): np.asarray(n.xyz, dtype=float) for nid, n in model.nodes.items()}
    left_xyz = []
    right_xyz = []
    mid_count = 0
    for xyz in nodes.values():
        if xyz[1] < -coord_tol:
            left_xyz.append(xyz)
        elif xyz[1] > coord_tol:
            right_xyz.append(xyz)
        else:
            mid_count += 1
    max_node_mirror_err = 0.0
    node_bijection_ok = len(left_xyz) == len(right_xyz)
    if node_bijection_ok and left_xyz:
        l_arr = np.asarray(left_xyz)
        r_arr = np.asarray(right_xyz)
        tree = cKDTree(r_arr)
        dists, _ = tree.query(l_arr * np.array([1.0, -1.0, 1.0]), k=1)
        max_node_mirror_err = float(np.max(dists))
        node_bijection_ok = max_node_mirror_err < 1e-9

    elem_counts: dict[str, dict[int, list[int]]] = {"CTRIA3": {}, "CBEAM": {}}
    cross_count = 0
    for elem in model.elements.values():
        ys = [nodes[int(n)][1] for n in elem.node_ids]
        ym = float(np.mean(ys))
        if min(ys) < -y_tol and max(ys) > y_tol:
            cross_count += 1
        bucket = 0 if ym < -y_tol else (2 if ym > y_tol else 1)
        d = elem_counts.setdefault(elem.type, {})
        rec = d.setdefault(int(elem.pid), [0, 0, 0])
        rec[bucket] += 1

    pair_mismatches = []
    for lp, rp in WING_TAIL_SIDE_PAIRS:
        lc = sum(elem_counts["CTRIA3"].get(lp, [0, 0, 0]))
        rc = sum(elem_counts["CTRIA3"].get(rp, [0, 0, 0]))
        if lc != rc or lc == 0:
            pair_mismatches.append({"left_pid": lp, "right_pid": rp, "left": lc, "right": rc})
    shared_mismatches = []
    paired_pids = {p for pair in WING_TAIL_SIDE_PAIRS for p in pair}
    for etype, pdict in elem_counts.items():
        for pid, (ln, mn, rn) in sorted(pdict.items()):
            if pid in paired_pids:
                continue
            if ln != rn:
                shared_mismatches.append({"type": etype, "pid": pid, "left": ln, "mid": mn, "right": rn})

    rbe_left = rbe_mid = rbe_right = 0
    for rbe in model.rigid_elements.values():
        ry = nodes[int(rbe.refgrid)][1]
        if ry < -y_tol:
            rbe_left += 1
        elif ry > y_tol:
            rbe_right += 1
        else:
            rbe_mid += 1

    tail_rbe = _tail_rbe3_side_counts(model, y_tol=y_tol)
    tail_root_rbe = _tail_root_rbe3_counts(model, y_tol=y_tol)
    validate_dependencies(model)

    min_rbe3_rcond = 1.0
    ill_cond_rbe3 = 0
    for rbe in model.rigid_elements.values():
        if rbe.type != "RBE3":
            continue
        sup = [int(g) for grp in rbe.Gijs for g in grp]
        if len(sup) < 3:
            ill_cond_rbe3 += 1
            min_rbe3_rcond = 0.0
            continue
        xyz_sup = np.asarray([nodes[g] for g in sup], dtype=float)
        ref_xyz = nodes[int(rbe.refgrid)]
        design, _ = rigid_patch_matrix(xyz_sup, ref_xyz)
        sv = np.linalg.svd(design, compute_uv=False)
        rcond = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
        min_rbe3_rcond = min(min_rbe3_rcond, rcond)
        if rcond < 1e-6:
            ill_cond_rbe3 += 1

    groups = compute_5group_mass_properties(model)
    total_m = 0.0
    mr = np.zeros(3)
    io_mat = np.zeros((3, 3))
    for g in groups.values():
        m = float(g["mass_kg"])
        total_m += m
        mr += m * np.asarray(g["cg_basic_m"], dtype=float)
        io_mat += np.asarray(g["I_origin_basic_kg_m2"], dtype=float)
    cg = mr / total_m
    r2 = float(np.dot(cg, cg))
    inertia = io_mat - total_m * (r2 * np.eye(3) - np.outer(cg, cg))
    ixx = max(abs(float(inertia[0, 0])), 1e-30)
    i_xy_ratio = abs(float(inertia[0, 1])) / ixx
    i_yz_ratio = abs(float(inertia[1, 2])) / ixx

    ok = (
        node_bijection_ok
        and cross_count == 0
        and not pair_mismatches
        and not shared_mismatches
        and rbe_left == rbe_right
        and tail_rbe["left"] == tail_rbe["right"]
        and tail_root_rbe["left"] == tail_root_rbe["right"]
        and abs(float(cg[1])) < 1e-10
        and i_xy_ratio < 1e-10
        and i_yz_ratio < 1e-10
    )
    e_ids = set(int(k) for k in model.elements)
    r_ids = set(int(k) for k in model.rigid_elements)
    m_ids = set(int(k) for k in model.masses)
    eid_disjoint = (len(e_ids) + len(r_ids) + len(m_ids)) == len(e_ids | r_ids | m_ids)
    min_beam_cross = 1.0
    for elem in model.elements.values():
        if elem.type == "CBEAM":
            p1 = nodes[int(elem.node_ids[0])]
            p2 = nodes[int(elem.node_ids[1])]
            axis = p2 - p1
            an = float(np.linalg.norm(axis))
            xv = np.asarray(elem.x, dtype=float)
            xn = float(np.linalg.norm(xv))
            if an > 0 and xn > 0:
                min_beam_cross = min(min_beam_cross, float(np.linalg.norm(np.cross(axis / an, xv / xn))))
    beam_orient_ok = min_beam_cross > 1e-4
    ok = ok and eid_disjoint and beam_orient_ok and ill_cond_rbe3 == 0
    return {
        "symmetric_ok": bool(ok),
        "eid_disjoint_ok": bool(eid_disjoint),
        "beam_orientation_ok": bool(beam_orient_ok),
        "min_beam_axis_x_cross": float(min_beam_cross),
        "min_rbe3_rcond": float(min_rbe3_rcond),
        "ill_conditioned_rbe3_count": int(ill_cond_rbe3),
        "node_counts": {"left": len(left_xyz), "centerline": mid_count, "right": len(right_xyz), "total": len(nodes)},
        "max_node_mirror_error_m": max_node_mirror_err,
        "crossing_elements": int(cross_count),
        "pair_mismatches": pair_mismatches,
        "shared_mismatches": shared_mismatches,
        "rbe3_counts": {"left": rbe_left, "centerline": rbe_mid, "right": rbe_right},
        "tail_rbe3_counts": tail_rbe,
        "tail_root_rbe3_counts": tail_root_rbe,
        "bare_mass_kg": float(total_m),
        "cg_basic_m": [float(v) for v in cg],
        "inertia_cg_basic_kg_m2": inertia.tolist(),
        "abs_y_cg_m": abs(float(cg[1])),
        "abs_Ixy_over_Ixx": i_xy_ratio,
        "abs_Iyz_over_Ixx": i_yz_ratio,
    }


def symmetrize_raw_bdf(
    raw_bdf_path: str | Path,
    out_raw_bdf_path: str | Path,
    *,
    y_tol: float = 2.5e-3,
    keep_side: str = "left",
    min_tri_area_m2: float = 1e-10,
    min_beam_len_m: float = 1e-7,
    write_audit_json: str | Path | None = None,
) -> dict[str, Any]:
    """Build a strictly y=0 mirror-symmetric raw BDF from an asymmetric raw structure.bdf."""
    _require(keep_side in ("left", "right"), f"Invalid keep_side: {keep_side}")
    model = read_bdf_no_xref(raw_bdf_path)

    # Validate supported card set and invariants
    _require(all(n.cp == 0 and n.cd == 0 for n in model.nodes.values()), "All GRID cp/cd must be 0 (BASIC).")
    _require(all(e.type in ("CTRIA3", "CBEAM") for e in model.elements.values()), "Only CTRIA3/CBEAM supported.")
    _require(all(r.type == "RBE3" and not r.Gmi for r in model.rigid_elements.values()), "Only RBE3 without Gmi supported.")
    _require(all(float(m.mass) == 0.0 for m in model.masses.values()), "Raw input must have zero positive-mass CONM2.")
    for elem in model.elements.values():
        if elem.type == "CBEAM":
            _require(elem.g0 is None and elem.x is not None, f"CBEAM {elem.eid} must use orientation vector x.")
            _require(
                all(abs(float(v)) < 1e-12 for v in elem.wa) and all(abs(float(v)) < 1e-12 for v in elem.wb),
                f"CBEAM {elem.eid} has nonzero offset wa/wb.",
            )
    for pid, prop in model.properties.items():
        if prop.type == "PBEAM":
            _require(all(abs(float(v)) < 1e-16 for v in prop.i12), f"PBEAM {pid} has nonzero i12.")
    _require(has_nsm_mass_freezing(model), "Expected NSM=19103 mass-frozen raw BDF.")
    nsm_keys = list(model.nsms.keys())
    _require(nsm_keys == [19103], f"Expected sole NSM set 19103, got {nsm_keys}")
    orig_nsm = _element_nsm_map(model)
    orig_groups = compute_5group_mass_properties(model)
    orig_bare_mass = float(sum(g["mass_kg"] for g in orig_groups.values()))
    orig_node_pids = _node_pid_families(model)

    orig_xyz = {int(nid): np.asarray(n.xyz, dtype=float) for nid, n in model.nodes.items()}
    orig_side = {nid: _classify_y(float(xyz[1]), y_tol, keep_side) for nid, xyz in orig_xyz.items()}
    orig_conm2 = {int(c.nid): [float(v) for v in c.I] for c in model.masses.values() if c.type == "CONM2"}
    pid_mirror = _mirror_pid_map(keep_side)

    # New BDF sharing MAT1, PSHELL, PBEAM definitions cleanly
    out = BDF(debug=False)
    for mid, mat in model.materials.items():
        out.materials[mid] = copy.deepcopy(mat)
    for pid, prop in model.properties.items():
        out.properties[pid] = copy.deepcopy(prop)

    next_nid = 1
    next_eid = 1

    node_map_kept: dict[int, int] = {}
    node_mirror: dict[int, int] = {}
    new_xyz: dict[int, np.ndarray] = {}
    cut_cache: dict[tuple[int, int], int] = {}
    cut_parents: dict[int, tuple[int, int, float]] = {}

    def alloc_node(xyz: np.ndarray) -> int:
        nonlocal next_nid
        nid = next_nid
        next_nid += 1
        arr = np.asarray(xyz, dtype=float)
        out.add_grid(nid, arr.tolist(), cp=0, cd=0)
        new_xyz[nid] = arr
        return nid

    def get_kept_pair(orig_nid: int) -> int:
        if orig_nid in node_map_kept:
            return node_map_kept[orig_nid]
        s = orig_side[orig_nid]
        _require(s <= 0, f"Attempted to retain discarded-side node {orig_nid}")
        p = orig_xyz[orig_nid].copy()
        if s == 0:
            p[1] = 0.0
            nid = alloc_node(p)
            node_map_kept[orig_nid] = nid
            node_mirror[nid] = nid
            return nid
        n_kept = alloc_node(p)
        pm = p.copy()
        pm[1] = -pm[1]
        n_mir = alloc_node(pm)
        node_map_kept[orig_nid] = n_kept
        node_mirror[n_kept] = n_mir
        node_mirror[n_mir] = n_kept
        return n_kept

    def cut_edge(u: int, v: int) -> int:
        key = (u, v) if u < v else (v, u)
        if key in cut_cache:
            return cut_cache[key]
        pu, pv = orig_xyz[key[0]], orig_xyz[key[1]]
        dy = pv[1] - pu[1]
        _require(abs(dy) > 1e-15, f"Degenerate y=0 edge cut between {u} and {v}")
        t = float(-pu[1] / dy)
        t = min(1.0, max(0.0, t))
        if t < 1e-6 and abs(pu[1]) <= max(y_tol, 1e-5):
            nid = get_kept_pair(key[0])
            cut_cache[key] = nid
            return nid
        if (1.0 - t) < 1e-6 and abs(pv[1]) <= max(y_tol, 1e-5):
            nid = get_kept_pair(key[1])
            cut_cache[key] = nid
            return nid
        pc = pu + t * (pv - pu)
        pc[1] = 0.0
        nid = alloc_node(pc)
        node_mirror[nid] = nid
        cut_cache[key] = nid
        cut_parents[nid] = (key[0], key[1], t)
        return nid

    nsm_entries: list[tuple[int, float]] = []
    elem_node_pids: dict[int, set[int]] = defaultdict(set)
    kept_orig_conm2_map: dict[int, int] = {}

    def register_node_pid(nid: int, pid: int) -> None:
        elem_node_pids[nid].add(_pid_family(pid))

    def emit_tri(n1: int, n2: int, n3: int, pid: int, nsm_val: float, theta_mcid: float | int = 0, zoffset: float = 0.0, tflag: int = 0) -> None:
        nonlocal next_eid
        if len({n1, n2, n3}) < 3:
            return
        p1, p2, p3 = new_xyz[n1], new_xyz[n2], new_xyz[n3]
        area = _triangle_area(p1, p2, p3)
        lmax = max(float(np.linalg.norm(p2 - p1)), float(np.linalg.norm(p3 - p2)), float(np.linalg.norm(p1 - p3)))
        if area < min_tri_area_m2 or (lmax > 0.0 and area / (lmax * lmax) < 1e-5):
            return
        eid = next_eid
        next_eid += 1
        out.add_ctria3(eid, pid, [n1, n2, n3], theta_mcid=theta_mcid, zoffset=zoffset, tflag=tflag)
        if nsm_val != 0.0:
            nsm_entries.append((eid, nsm_val))
        for n in (n1, n2, n3):
            register_node_pid(n, pid)

    def emit_tri_pair(n1: int, n2: int, n3: int, pid: int, nsm_val: float, theta_mcid: float | int = 0, zoffset: float = 0.0, tflag: int = 0) -> None:
        emit_tri(n1, n2, n3, pid, nsm_val, theta_mcid=theta_mcid, zoffset=zoffset, tflag=tflag)
        m1, m2, m3 = node_mirror[n1], node_mirror[n2], node_mirror[n3]
        mpid = pid_mirror.get(pid, pid)
        m_theta = -float(theta_mcid) if isinstance(theta_mcid, (int, float)) and not isinstance(theta_mcid, bool) and theta_mcid != 0 else theta_mcid
        # Reverse winding (n1, n3, n2) preserves outward shell normal after y reflection.
        emit_tri(m1, m3, m2, mpid, nsm_val, theta_mcid=m_theta, zoffset=zoffset, tflag=tflag)

    def emit_beam(ga: int, gb: int, pid: int, x_vec: list[float], nsm_val: float) -> None:
        nonlocal next_eid
        if ga == gb:
            return
        if float(np.linalg.norm(new_xyz[gb] - new_xyz[ga])) < min_beam_len_m:
            return
        eid = next_eid
        next_eid += 1
        out.add_cbeam(eid, pid, [ga, gb], x_vec, g0=None)
        if nsm_val != 0.0:
            nsm_entries.append((eid, nsm_val))
        register_node_pid(ga, pid)
        register_node_pid(gb, pid)

    # 1. Clip and mirror CTRIA3 / CBEAM
    stats = Counter()
    for orig_eid in sorted(model.elements):
        elem = model.elements[orig_eid]
        pid = int(elem.pid)
        nsm_val = float(orig_nsm.get(int(orig_eid), 0.0))

        if elem.type == "CTRIA3":
            nids = [int(n) for n in elem.node_ids]
            sides = [orig_side[n] for n in nids]
            theta = getattr(elem, "theta_mcid", 0.0)
            zoff = float(getattr(elem, "zoffset", 0.0))
            tflag = int(getattr(elem, "tflag", 0))
            n_kept = sum(s < 0 for s in sides)
            n_mid = sum(s == 0 for s in sides)
            n_drop = sum(s > 0 for s in sides)

            if n_mid == 3:
                a, b, c = [get_kept_pair(n) for n in nids]
                emit_tri(a, b, c, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                stats["tri_on_plane_kept_once"] += 1
            elif n_drop == 0:
                a, b, c = [get_kept_pair(n) for n in nids]
                emit_tri_pair(a, b, c, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                stats["tri_kept_mirrored"] += 1
            elif n_kept == 0:
                stats["tri_discarded_right"] += 1
            else:
                stats["tri_clipped_mirrored"] += 1
                if n_kept == 1 and n_drop == 2:
                    idx_l = sides.index(-1)
                    l_orig = nids[idx_l]
                    r1_orig = nids[(idx_l + 1) % 3]
                    r2_orig = nids[(idx_l + 2) % 3]
                    l_new = get_kept_pair(l_orig)
                    i1 = cut_edge(l_orig, r1_orig)
                    i2 = cut_edge(l_orig, r2_orig)
                    emit_tri_pair(l_new, i1, i2, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                elif n_kept == 2 and n_drop == 1:
                    idx_r = sides.index(1)
                    r_orig = nids[idx_r]
                    l1_orig = nids[(idx_r + 1) % 3]
                    l2_orig = nids[(idx_r + 2) % 3]
                    l1_new = get_kept_pair(l1_orig)
                    l2_new = get_kept_pair(l2_orig)
                    i1 = cut_edge(l2_orig, r_orig)
                    i2 = cut_edge(l1_orig, r_orig)
                    if float(np.linalg.norm(new_xyz[l1_new] - new_xyz[i1])) <= float(np.linalg.norm(new_xyz[l2_new] - new_xyz[i2])):
                        emit_tri_pair(l1_new, l2_new, i1, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                        emit_tri_pair(l1_new, i1, i2, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                    else:
                        emit_tri_pair(l1_new, l2_new, i2, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                        emit_tri_pair(l2_new, i1, i2, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                else:
                    # 1 on-plane, 1 kept, 1 dropped -> single clipped triangle preserving cyclic winding
                    idx_m = sides.index(0)
                    m_orig = nids[idx_m]
                    nxt_orig = nids[(idx_m + 1) % 3]
                    prv_orig = nids[(idx_m + 2) % 3]
                    m_new = get_kept_pair(m_orig)
                    if orig_side[nxt_orig] < 0:
                        l_new = get_kept_pair(nxt_orig)
                        ic = cut_edge(nxt_orig, prv_orig)
                        emit_tri_pair(m_new, l_new, ic, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)
                    else:
                        l_new = get_kept_pair(prv_orig)
                        ic = cut_edge(prv_orig, nxt_orig)
                        emit_tri_pair(m_new, ic, l_new, pid, nsm_val, theta_mcid=theta, zoffset=zoff, tflag=tflag)

        elif elem.type == "CBEAM":
            ga_orig, gb_orig = int(elem.node_ids[0]), int(elem.node_ids[1])
            sa, sb = orig_side[ga_orig], orig_side[gb_orig]
            xv = np.asarray(elem.x, dtype=float)
            if sa == 0 and sb == 0:
                ga, gb = get_kept_pair(ga_orig), get_kept_pair(gb_orig)
                emit_beam(ga, gb, pid, _symmetrize_beam_orientation(xv, on_plane=True), nsm_val)
                stats["beam_on_plane_kept_once"] += 1
            elif sa <= 0 and sb <= 0:
                ga, gb = get_kept_pair(ga_orig), get_kept_pair(gb_orig)
                xv_kept = [float(xv[0]), float(xv[1]), float(xv[2])]
                emit_beam(ga, gb, pid, xv_kept, nsm_val)
                # Preserve direction ga->gb on mirror with flipped y-component of orientation vector
                emit_beam(node_mirror[ga], node_mirror[gb], pid, _symmetrize_beam_orientation(xv, on_plane=False), nsm_val)
                stats["beam_kept_mirrored"] += 1
            elif sa >= 0 and sb >= 0:
                stats["beam_discarded_right"] += 1
            else:
                if sa < 0:
                    l_orig, r_orig = ga_orig, gb_orig
                    l_first = True
                else:
                    l_orig, r_orig = gb_orig, ga_orig
                    l_first = False
                l_new = get_kept_pair(l_orig)
                ic = cut_edge(l_orig, r_orig)
                xv_kept = [float(xv[0]), float(xv[1]), float(xv[2])]
                xv_mir = _symmetrize_beam_orientation(xv, on_plane=False)
                if l_first:
                    emit_beam(l_new, ic, pid, xv_kept, nsm_val)
                    emit_beam(node_mirror[l_new], ic, pid, xv_mir, nsm_val)
                else:
                    emit_beam(ic, l_new, pid, xv_kept, nsm_val)
                    emit_beam(ic, node_mirror[l_new], pid, xv_mir, nsm_val)
                stats["beam_clipped_mirrored"] += 1

    # 2. Compute original RBE3 DAG topological depth so hierarchical chains are preserved acyclically.
    orig_rbe_children: dict[int, set[int]] = {}
    for rbe in model.rigid_elements.values():
        orig_rbe_children[int(rbe.refgrid)] = {int(g) for grp in rbe.Gijs for g in grp}
    orig_depth: dict[int, int] = {}
    visiting: set[int] = set()

    def _get_orig_depth(nid: int) -> int:
        if nid in orig_depth:
            return orig_depth[nid]
        if nid not in orig_rbe_children:
            orig_depth[nid] = 0
            return 0
        _require(nid not in visiting, f"Cycle detected in original RBE3 node graph at {nid}")
        visiting.add(nid)
        d = 1 + max((_get_orig_depth(c) for c in orig_rbe_children[nid]), default=0)
        visiting.remove(nid)
        orig_depth[nid] = d
        return d

    for orig_ref in orig_rbe_children:
        _get_orig_depth(orig_ref)

    kept_rbes = []
    seen_refgrids: set[int] = set()
    new_depth: dict[int, int] = {n: 0 for n in new_xyz}
    for orig_eid in sorted(model.rigid_elements):
        rbe = model.rigid_elements[orig_eid]
        ref_orig = int(rbe.refgrid)
        s_ref = orig_side[ref_orig]
        if s_ref > 0:
            stats["rbe3_discarded_right"] += 1
            continue
        ref_new = get_kept_pair(ref_orig)
        if ref_new in seen_refgrids:
            continue
        seen_refgrids.add(ref_new)
        seen_refgrids.add(node_mirror[ref_new])
        d_ref = orig_depth.get(ref_orig, 1)
        new_depth[ref_new] = d_ref
        new_depth[node_mirror[ref_new]] = d_ref
        kept_rbes.append((orig_eid, rbe, ref_orig, ref_new, s_ref == 0, d_ref))

    # Build lookup trees over ALL retained nodes (both kept and mirrored); depth filter keeps DAG acyclic.
    all_nodes = sorted(new_xyz)
    _require(bool(all_nodes), "No nodes available for RBE3 remapping.")
    global_tree = cKDTree(np.asarray([new_xyz[n] for n in all_nodes], dtype=float))
    fam_trees: dict[int, tuple[list[int], cKDTree]] = {}
    fam_buckets: dict[int, list[int]] = defaultdict(list)
    for n in all_nodes:
        for fam in elem_node_pids.get(n, ()):
            fam_buckets[fam].append(n)
    for fam, nlist in fam_buckets.items():
        if nlist:
            fam_trees[fam] = (nlist, cKDTree(np.asarray([new_xyz[n] for n in nlist], dtype=float)))

    def _nearest_allowed(nlist: list[int], tree: cKDTree, pt: np.ndarray, max_depth: int, forbid: set[int]) -> tuple[int | None, float]:
        k_q = min(64, len(nlist))
        dists, idxs = tree.query(pt, k=k_q)
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)
        for d, idx in zip(dists, idxs):
            cand = nlist[int(idx)]
            if new_depth.get(cand, 0) <= max_depth and cand not in forbid:
                return cand, float(d)
        # Rare fallback: exact scan restricted to allowed DAG depth
        cands = [n for n in nlist if new_depth.get(n, 0) <= max_depth and n not in forbid]
        if not cands:
            return None, float("inf")
        pts = np.asarray([new_xyz[n] for n in cands], dtype=float)
        dd = np.linalg.norm(pts - pt, axis=1)
        bi = int(np.argmin(dd))
        return cands[bi], float(dd[bi])

    def map_indep(orig_g: int, max_depth: int, forbid: set[int]) -> int:
        if orig_g in node_map_kept:
            cand = node_map_kept[orig_g]
            if new_depth.get(cand, 0) <= max_depth and cand not in forbid:
                return cand
        pt = orig_xyz[orig_g]
        fams = orig_node_pids.get(orig_g, set())
        best_n = None
        best_d = float("inf")
        for fam in fams:
            if fam in fam_trees:
                nlist, tree = fam_trees[fam]
                cand, d = _nearest_allowed(nlist, tree, pt, max_depth, forbid)
                if cand is not None and d < best_d:
                    best_d = d
                    best_n = cand
        gcand, gd = _nearest_allowed(all_nodes, global_tree, pt, max_depth, forbid)
        if best_n is None or (gcand is not None and gd * 1.5 < best_d):
            _require(gcand is not None, f"No valid DAG-safe node for RBE3 independent node {orig_g} (max_depth={max_depth})")
            best_n = gcand
            stats["rbe3_indep_global_fallback"] += 1
        else:
            stats["rbe3_indep_remapped"] += 1
        return best_n

    # 3. Emit strictly mirror-symmetric hierarchical RBE3 cards.
    for _, rbe, ref_orig, ref_new, is_mid, d_ref in kept_rbes:
        max_depth = d_ref - 1
        forbid = {ref_new, node_mirror[ref_new]}
        refc = str(rbe.refc)
        weights = [float(w) for w in rbe.weights]
        comps = [str(c) for c in rbe.comps]
        if is_mid:
            # Force exact symmetric closure on centerline RBE3s.
            sym_groups: list[tuple[float, str, list[int]]] = []
            used_all: set[int] = set()
            for w, c, grp in zip(weights, comps, rbe.Gijs):
                mapped_set: set[int] = set()
                for g in grp:
                    mn = map_indep(int(g), max_depth, forbid)
                    mapped_set.add(mn)
                    mapped_set.add(node_mirror[mn])
                ordered = sorted(mapped_set - used_all)
                if ordered:
                    used_all.update(ordered)
                    sym_groups.append((w, c, ordered))
            if sym_groups:
                out.add_rbe3(
                    next_eid,
                    ref_new,
                    refc,
                    [x[0] for x in sym_groups],
                    [x[1] for x in sym_groups],
                    [x[2] for x in sym_groups],
                )
                next_eid += 1
                stats["rbe3_on_plane_symmetrized"] += 1
        else:
            left_groups: list[tuple[float, str, list[int]]] = []
            right_groups: list[tuple[float, str, list[int]]] = []
            used_left: set[int] = set()
            for w, c, grp in zip(weights, comps, rbe.Gijs):
                mapped_l = []
                for g in grp:
                    mn = map_indep(int(g), max_depth, forbid)
                    if mn not in used_left:
                        used_left.add(mn)
                        mapped_l.append(mn)
                if mapped_l:
                    left_groups.append((w, c, mapped_l))
                    right_groups.append((w, c, [node_mirror[n] for n in mapped_l]))
            if left_groups:
                out.add_rbe3(
                    next_eid,
                    ref_new,
                    refc,
                    [x[0] for x in left_groups],
                    [x[1] for x in left_groups],
                    [x[2] for x in left_groups],
                )
                next_eid += 1
                out.add_rbe3(
                    next_eid,
                    node_mirror[ref_new],
                    refc,
                    [x[0] for x in right_groups],
                    [x[1] for x in right_groups],
                    [x[2] for x in right_groups],
                )
                next_eid += 1
                stats["rbe3_kept_mirrored"] += 1

    # 4. Keep only referenced nodes (also pull any mirror partner if its twin is referenced).
    used_nodes: set[int] = set()
    for elem in out.elements.values():
        used_nodes.update(int(n) for n in elem.node_ids)
    for rbe in out.rigid_elements.values():
        used_nodes.add(int(rbe.refgrid))
        for grp in rbe.Gijs:
            used_nodes.update(int(g) for g in grp)
    used_nodes.update(node_mirror[n] for n in list(used_nodes))
    for nid in list(out.nodes):
        if nid not in used_nodes:
            del out.nodes[nid]

    # 5. Symmetrize zero-mass rotational-inertia CONM2 cards on all retained nodes.
    emitted_conm_nids: set[int] = set()
    for orig_nid, kept_nid in node_map_kept.items():
        if kept_nid not in used_nodes or orig_nid not in orig_conm2:
            continue
        i_orig = orig_conm2[orig_nid]
        mir_nid = node_mirror[kept_nid]
        if kept_nid == mir_nid:
            if kept_nid not in emitted_conm_nids:
                out.add_conm2(next_eid, kept_nid, 0.0, cid=0, X=[0.0, 0.0, 0.0], I=_mirror_conm2_inertia(i_orig, on_plane=True))
                next_eid += 1
                emitted_conm_nids.add(kept_nid)
        else:
            if kept_nid not in emitted_conm_nids:
                out.add_conm2(next_eid, kept_nid, 0.0, cid=0, X=[0.0, 0.0, 0.0], I=i_orig)
                next_eid += 1
                emitted_conm_nids.add(kept_nid)
            if mir_nid not in emitted_conm_nids:
                out.add_conm2(next_eid, mir_nid, 0.0, cid=0, X=[0.0, 0.0, 0.0], I=_mirror_conm2_inertia(i_orig, on_plane=False))
                next_eid += 1
                emitted_conm_nids.add(mir_nid)

    # Do not clone large hub CONM2 rotational inertias onto synthetic y=0 edge-cut nodes.
    # Nastran COUPMASS=1 already computes consistent mass/inertia for clipped elements.

    # 6. Write NSM=19103 cards (one ELEMENT card per element, matching ch4_structure scaling rules).
    for eid, val in nsm_entries:
        out.add_nsm(19103, "ELEMENT", eid, float(val))

    # 7. Hard offline symmetry audit before persisting.
    audit = audit_structure_symmetry(out, y_tol=y_tol, coord_tol=1e-9)
    audit["keep_side"] = keep_side
    audit["orig_bare_mass_kg"] = orig_bare_mass
    audit["bare_mass_delta_kg"] = float(audit["bare_mass_kg"] - orig_bare_mass)
    audit["bare_mass_rel_delta"] = float((audit["bare_mass_kg"] - orig_bare_mass) / max(orig_bare_mass, 1e-30))
    audit["stats"] = dict(stats)
    audit["conm2_count"] = len(out.masses)
    audit["nsm_card_count"] = len(out.nsms.get(19103, []))
    _require(audit["symmetric_ok"], f"Symmetrization failed hard gate: {json.dumps(audit, ensure_ascii=False)}")

    # 8. Write clean bulk include (double precision, size=16).
    out_path = Path(out_raw_bdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    out.write_bdf(buf, size=16, is_double=True, write_header=False, enddata=False, close=False)
    out_path.write_text(
        f"$ MA37B_RT y=0 Clip-and-Mirror symmetric raw structure (keep_side={keep_side})\n" + buf.getvalue(),
        encoding="utf-8",
        newline="\n",
    )
    if write_audit_json is not None:
        ap = Path(write_audit_json)
        ap.parent.mkdir(parents=True, exist_ok=True)
        ap.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return audit
