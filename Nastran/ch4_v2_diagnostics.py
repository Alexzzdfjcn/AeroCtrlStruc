"""Chapter 4 v2 diagnostics: read-only legacy OP2/load audit, area-weighted stress, and CBEAM stress recovery."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pyNastran.op2.op2 import read_op2
from scipy.spatial import cKDTree

from Nastran.ch4_config import (
    CH4_OUTPUT_ROOT,
    CH4_V2_OUTPUT_ROOT,
    FLIGHT_CONDITIONS,
    FLIGHT_CONDITIONS_V2,
    MANEUVER_LOAD_FACTOR,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

GAMMA_AIR = 1.4
LIFTING_GROUP_PIDS: dict[str, set[int]] = {
    "wi": {6, 10},
    "wo": {4, 8},
    "tail": {5, 9},
    "wr": {13000009, 13000010},
}
ALL_LIFTING_PIDS: set[int] = set().union(*LIFTING_GROUP_PIDS.values())
DEFAULT_P13_OUT_DIR = CH4_V2_OUTPUT_ROOT / "p1_legacy_diagnostics"


def weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    """Compute exact midpoint-CDF linear-interpolated weighted percentile in [0, 100]."""
    vals = np.asarray(values, dtype=float).ravel()
    wts = np.asarray(weights, dtype=float).ravel()
    if vals.size == 0:
        return 0.0
    if vals.size != wts.size:
        raise ValueError(f"values/weights size mismatch: {vals.size} vs {wts.size}")
    if not (0.0 <= percentile <= 100.0):
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")
    mask = np.isfinite(vals) & np.isfinite(wts) & (wts > 0.0)
    vals = vals[mask]
    wts = wts[mask]
    if vals.size == 0:
        return 0.0
    if vals.size == 1:
        return float(vals[0])
    order = np.argsort(vals, kind="mergesort")
    v_sorted = vals[order]
    w_sorted = wts[order]
    cw = np.cumsum(w_sorted)
    total_w = float(cw[-1])
    cdf = (cw - 0.5 * w_sorted) / total_w
    q = float(percentile) / 100.0
    return float(np.interp(q, cdf, v_sorted))


def extract_model_element_geometry_and_rbe3(model: Any) -> dict[str, Any]:
    """Compute CTRIA3 areas/centroids, CBEAM lengths/centroids, PID maps, and RBE3 node sets/KDTrees."""
    ctria3_pid: dict[int, int] = {}
    ctria3_area: dict[int, float] = {}
    ctria3_centroid: dict[int, np.ndarray] = {}
    ctria3_nodes: dict[int, tuple[int, ...]] = {}

    cbeam_pid: dict[int, int] = {}
    cbeam_length: dict[int, float] = {}
    cbeam_centroid: dict[int, np.ndarray] = {}
    cbeam_nodes: dict[int, tuple[int, ...]] = {}

    for eid, elem in model.elements.items():
        eid_i = int(eid)
        pid_i = int(elem.pid)
        nids = tuple(int(n) for n in elem.node_ids)
        pts = np.array([model.nodes[n].xyz for n in nids], dtype=float)
        if elem.type == "CTRIA3":
            area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
            ctria3_pid[eid_i] = pid_i
            ctria3_area[eid_i] = area
            ctria3_centroid[eid_i] = pts.mean(axis=0)
            ctria3_nodes[eid_i] = nids
        elif elem.type in ("CBEAM", "CBAR"):
            length = float(np.linalg.norm(pts[1] - pts[0]))
            cbeam_pid[eid_i] = pid_i
            cbeam_length[eid_i] = length
            cbeam_centroid[eid_i] = 0.5 * (pts[0] + pts[1])
            cbeam_nodes[eid_i] = nids

    rbe3_refgrids: set[int] = set()
    rbe3_all_nodes: set[int] = set()
    for rbe in model.rigid_elements.values():
        if rbe.type == "RBE3":
            rg = int(rbe.refgrid)
            rbe3_refgrids.add(rg)
            rbe3_all_nodes.add(rg)
            for grp in rbe.Gijs:
                for g in grp:
                    rbe3_all_nodes.add(int(g))

    ref_xyz = np.array([model.nodes[n].xyz for n in sorted(rbe3_refgrids)], dtype=float) if rbe3_refgrids else np.zeros((0, 3))
    all_xyz = np.array([model.nodes[n].xyz for n in sorted(rbe3_all_nodes)], dtype=float) if rbe3_all_nodes else np.zeros((0, 3))

    return {
        "ctria3_pid": ctria3_pid,
        "ctria3_area": ctria3_area,
        "ctria3_centroid": ctria3_centroid,
        "ctria3_nodes": ctria3_nodes,
        "cbeam_pid": cbeam_pid,
        "cbeam_length": cbeam_length,
        "cbeam_centroid": cbeam_centroid,
        "cbeam_nodes": cbeam_nodes,
        "rbe3_refgrids": rbe3_refgrids,
        "rbe3_all_nodes": rbe3_all_nodes,
        "rbe3_ref_tree": cKDTree(ref_xyz) if len(ref_xyz) else None,
        "rbe3_all_tree": cKDTree(all_xyz) if len(all_xyz) else None,
    }


def replay_legacy_maneuver_load_diagnostics(
    aero_cache: dict[str, np.ndarray],
    *,
    mach: float,
    q_pa: float,
    n_z_trim: float,
    total_mass_kg: float,
    alpha_trim_rad: float,
    de_trim_rad: float,
    cl_caero_flex_per_rad: float,
    cl_de_caero_flex_per_rad: float,
    sref: float,
    maneuver_factor: float = MANEUVER_LOAD_FACTOR,
    gamma: float = GAMMA_AIR,
) -> dict[str, Any]:
    """Exact read-only diagnostic replay of legacy build_maneuver_nodal_forces."""
    normals = np.asarray(aero_cache["normals"], dtype=float)
    areas = np.asarray(aero_cache["areas"], dtype=float)
    d1 = np.asarray(aero_cache["D1JE_z51"] if mach > 1.0 else aero_cache["D1JE_dlm"], dtype=float)
    n_boxes = len(areas)

    target_total_lift = float(maneuver_factor) * float(n_z_trim) * float(total_mass_kg) * 9.80665
    alpha_man = float(maneuver_factor) * float(alpha_trim_rad)
    de_man = float(maneuver_factor) * float(de_trim_rad)

    clip_0p7_triggered = False
    clip_0p7_box_count = 0
    a_local_min_rad = float("nan")
    a_local_max_rad = float("nan")
    clamp_25_triggered = False
    clamp_95_triggered = False
    clamp_95_stage = "none"
    raw_surf_lift_target_n = float("nan")

    if mach >= 6.0:
        m_inf = float(mach)
        a_local_raw = alpha_man + d1[:, 0] * de_man
        a_local_min_rad = float(np.min(a_local_raw))
        a_local_max_rad = float(np.max(a_local_raw))
        clipped_mask = (a_local_raw < -0.7) | (a_local_raw > 0.7)
        clip_0p7_box_count = int(np.sum(clipped_mask))
        clip_0p7_triggered = clip_0p7_box_count > 0
        a_local = np.clip(a_local_raw, -0.7, 0.7)
        cp_low = (2.0 / m_inf) * (
            a_local
            + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2
            + ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3
        )
        cp_up_raw = (2.0 / m_inf) * (
            -a_local
            + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2
            - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3
        )
        cp_up = np.maximum(cp_up_raw, -2.0 / (gamma * m_inf ** 2))
        dcp = cp_low - cp_up
        box_forces = (float(q_pa) * dcp * areas)[:, None] * normals

        # Also compute what unclipped piston would have produced for audit comparison
        cp_low_uncl = (2.0 / m_inf) * (
            a_local_raw
            + 0.25 * (gamma + 1.0) * m_inf * a_local_raw ** 2
            + ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local_raw ** 3
        )
        cp_up_uncl = np.maximum(
            (2.0 / m_inf) * (
                -a_local_raw
                + 0.25 * (gamma + 1.0) * m_inf * a_local_raw ** 2
                - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local_raw ** 3
            ),
            -2.0 / (gamma * m_inf ** 2),
        )
        unclipped_surf_fz = float(np.sum((float(q_pa) * (cp_low_uncl - cp_up_uncl) * areas) * normals[:, 2]))
        raw_surf_fz = float(np.sum(box_forces[:, 2]))
    else:
        raw_surf_lift_target_n = float(q_pa) * float(sref) * (
            float(cl_caero_flex_per_rad) * alpha_man + float(cl_de_caero_flex_per_rad) * de_man
        )
        unclipped_surf_fz = raw_surf_lift_target_n
        raw_surf_fz = raw_surf_lift_target_n
        if raw_surf_lift_target_n < 0.25 * target_total_lift:
            clamp_25_triggered = True
        if raw_surf_lift_target_n > 0.95 * target_total_lift:
            clamp_95_triggered = True
            clamp_95_stage = "caero_target_clamp"
        surf_lift_target = max(0.25 * target_total_lift, min(0.95 * target_total_lift, raw_surf_lift_target_n))
        raw_w = areas * np.maximum(normals[:, 2], 0.05) * (alpha_man + 0.4 * d1[:, 0] * de_man)
        if np.sum(raw_w) <= 1e-9:
            raw_w = areas * np.maximum(normals[:, 2], 0.05)
        scale = surf_lift_target / float(np.sum(raw_w * normals[:, 2]))
        box_forces = (scale * raw_w)[:, None] * normals

    surf_fz_pre_cap = float(np.sum(box_forces[:, 2]))
    load_scale_from_95 = 1.0
    if surf_fz_pre_cap > 0.95 * target_total_lift and surf_fz_pre_cap > 1.0:
        clamp_95_triggered = True
        clamp_95_stage = "post_box_cap" if clamp_95_stage == "none" else clamp_95_stage
        load_scale_from_95 = (0.95 * target_total_lift) / surf_fz_pre_cap
        box_forces *= load_scale_from_95
        surf_fz = 0.95 * target_total_lift
    else:
        surf_fz = surf_fz_pre_cap

    rem_fz = target_total_lift - surf_fz
    return {
        "mach": float(mach),
        "q_pa": float(q_pa),
        "n_z_trim": float(n_z_trim),
        "maneuver_factor": float(maneuver_factor),
        "alpha_trim_deg": math.degrees(float(alpha_trim_rad)),
        "de_trim_deg": math.degrees(float(de_trim_rad)),
        "alpha_man_deg": math.degrees(alpha_man),
        "de_man_deg": math.degrees(de_man),
        "target_total_lift_N": target_total_lift,
        "unclipped_surf_fz_N": unclipped_surf_fz,
        "raw_surf_fz_N": raw_surf_fz,
        "final_surf_fz_N": surf_fz,
        "rem_fuselage_fz_N": rem_fz,
        "unclipped_surf_lift_share": unclipped_surf_fz / max(target_total_lift, 1e-12),
        "raw_surf_lift_share": raw_surf_fz / max(target_total_lift, 1e-12),
        "final_surf_lift_share": surf_fz / max(target_total_lift, 1e-12),
        "clip_0p7_triggered": clip_0p7_triggered,
        "clip_0p7_box_count": clip_0p7_box_count,
        "clip_0p7_box_fraction": clip_0p7_box_count / max(n_boxes, 1),
        "a_local_min_deg": math.degrees(a_local_min_rad) if math.isfinite(a_local_min_rad) else None,
        "a_local_max_deg": math.degrees(a_local_max_rad) if math.isfinite(a_local_max_rad) else None,
        "clamp_25_triggered": clamp_25_triggered,
        "clamp_95_triggered": clamp_95_triggered,
        "clamp_95_stage": clamp_95_stage,
        "load_scale_from_95_clamp": load_scale_from_95,
    }


def _nearest_rbe3_info(
    centroid: np.ndarray,
    elem_nodes: tuple[int, ...],
    geom_info: dict[str, Any],
) -> dict[str, Any]:
    d_all = float(geom_info["rbe3_all_tree"].query(centroid)[0]) if geom_info["rbe3_all_tree"] is not None else None
    d_ref = float(geom_info["rbe3_ref_tree"].query(centroid)[0]) if geom_info["rbe3_ref_tree"] is not None else None
    touching_any = any(n in geom_info["rbe3_all_nodes"] for n in elem_nodes)
    touching_ref = any(n in geom_info["rbe3_refgrids"] for n in elem_nodes)
    return {
        "dist_to_nearest_rbe3_node_m": d_all,
        "dist_to_nearest_rbe3_refgrid_m": d_ref,
        "touches_rbe3_node": touching_any,
        "touches_rbe3_refgrid": touching_ref,
    }


def summarize_ctria3_subset(
    vm_mpa_rows: np.ndarray,
    eids_rows: np.ndarray,
    row_mask: np.ndarray,
    geom_info: dict[str, Any],
) -> dict[str, Any]:
    """Summarize CTRIA3 fiber-row unweighted p99.5, per-element area-weighted p99.5, and peak location."""
    if not np.any(row_mask):
        return {
            "elem_count": 0,
            "total_area_m2": 0.0,
            "p995_unweighted_mpa": 0.0,
            "p995_elem_unweighted_mpa": 0.0,
            "p995_area_weighted_mpa": 0.0,
            "p995_fiber_area_weighted_mpa": 0.0,
            "max_mpa": 0.0,
            "max_eid": None,
            "max_pid": None,
        }

    sub_vm = vm_mpa_rows[row_mask]
    sub_eids = eids_rows[row_mask]
    ctria3_area = geom_info["ctria3_area"]
    ctria3_pid = geom_info["ctria3_pid"]

    # Fiber-row area weights (each fiber carries half of element area)
    row_areas = np.array([ctria3_area.get(int(e), 0.0) for e in sub_eids], dtype=float)
    p995_unw = float(np.percentile(sub_vm, 99.5))
    p995_fiber_aw = weighted_percentile(sub_vm, row_areas, 99.5)

    # Collapse top/bottom fibers to per-element envelope max(Z1, Z2)
    elem_max: dict[int, float] = {}
    for eid, val in zip(sub_eids, sub_vm):
        ei = int(eid)
        v = float(val)
        prev = elem_max.get(ei)
        if prev is None or v > prev:
            elem_max[ei] = v

    ueids = np.array(list(elem_max.keys()), dtype=int)
    uvals = np.array([elem_max[int(e)] for e in ueids], dtype=float)
    uareas = np.array([ctria3_area.get(int(e), 0.0) for e in ueids], dtype=float)

    peak_idx = int(np.argmax(uvals))
    peak_eid = int(ueids[peak_idx])
    peak_val = float(uvals[peak_idx])
    peak_pid = int(ctria3_pid.get(peak_eid, -1))
    peak_centroid = geom_info["ctria3_centroid"][peak_eid]
    rbe_info = _nearest_rbe3_info(peak_centroid, geom_info["ctria3_nodes"][peak_eid], geom_info)

    return {
        "elem_count": int(len(ueids)),
        "total_area_m2": float(np.sum(uareas)),
        "p995_unweighted_mpa": p995_unw,
        "p995_elem_unweighted_mpa": float(np.percentile(uvals, 99.5)),
        "p995_area_weighted_mpa": weighted_percentile(uvals, uareas, 99.5),
        "p995_fiber_area_weighted_mpa": p995_fiber_aw,
        "max_mpa": peak_val,
        "max_eid": peak_eid,
        "max_pid": peak_pid,
        "max_elem_area_m2": float(ctria3_area.get(peak_eid, 0.0)),
        "max_elem_centroid_m": [round(float(x), 4) for x in peak_centroid],
        **rbe_info,
    }


def summarize_cbeam_subcase(
    cbeam_table: Any,
    geom_info: dict[str, Any],
) -> dict[str, Any]:
    """Extract CBEAM axial+bending peak stresses (sxc/sxd/sxe/sxf/smax/smin), length-weighted p99.5, and PID breakdown."""
    data = np.asarray(cbeam_table.data[0], dtype=float)
    eids_rows = np.asarray(cbeam_table.element_node[:, 0], dtype=int)
    # Columns 0..5: sxc, sxd, sxe, sxf, smax, smin (Pa) -> MPa
    s_abs_mpa = np.max(np.abs(data[:, :6]), axis=1) / 1e6
    s_max_t_mpa = data[:, 4] / 1e6
    s_min_c_mpa = data[:, 5] / 1e6

    cbeam_pid = geom_info["cbeam_pid"]
    cbeam_len = geom_info["cbeam_length"]

    elem_max: dict[int, float] = {}
    for eid, val in zip(eids_rows, s_abs_mpa):
        ei = int(eid)
        v = float(val)
        prev = elem_max.get(ei)
        if prev is None or v > prev:
            elem_max[ei] = v

    if not elem_max:
        return {"elem_count": 0, "max_mpa": 0.0, "p995_unweighted_mpa": 0.0, "p995_length_weighted_mpa": 0.0, "by_pid": {}}

    ueids = np.array(list(elem_max.keys()), dtype=int)
    uvals = np.array([elem_max[int(e)] for e in ueids], dtype=float)
    ulens = np.array([cbeam_len.get(int(e), 0.0) for e in ueids], dtype=float)
    peak_idx = int(np.argmax(uvals))
    peak_eid = int(ueids[peak_idx])
    peak_pid = int(cbeam_pid.get(peak_eid, -1))
    peak_centroid = geom_info["cbeam_centroid"][peak_eid]
    rbe_info = _nearest_rbe3_info(peak_centroid, geom_info["cbeam_nodes"][peak_eid], geom_info)

    by_pid_eids: dict[int, list[int]] = defaultdict(list)
    for eid in ueids:
        by_pid_eids[int(cbeam_pid.get(int(eid), -1))].append(int(eid))

    by_pid: dict[str, dict[str, Any]] = {}
    for pid, elist in sorted(by_pid_eids.items()):
        pvals = np.array([elem_max[e] for e in elist], dtype=float)
        plens = np.array([cbeam_len.get(e, 0.0) for e in elist], dtype=float)
        pi = int(np.argmax(pvals))
        by_pid[str(pid)] = {
            "elem_count": len(elist),
            "max_mpa": float(pvals[pi]),
            "p995_length_weighted_mpa": weighted_percentile(pvals, plens, 99.5),
            "max_eid": int(elist[pi]),
        }

    return {
        "elem_count": int(len(ueids)),
        "max_mpa": float(uvals[peak_idx]),
        "max_tension_mpa": float(np.max(s_max_t_mpa)),
        "max_compression_mpa": float(np.min(s_min_c_mpa)),
        "p995_unweighted_mpa": float(np.percentile(s_abs_mpa, 99.5)),
        "p995_elem_unweighted_mpa": float(np.percentile(uvals, 99.5)),
        "p995_length_weighted_mpa": weighted_percentile(uvals, ulens, 99.5),
        "max_eid": peak_eid,
        "max_pid": peak_pid,
        "max_elem_length_m": float(cbeam_len.get(peak_eid, 0.0)),
        "max_elem_centroid_m": [round(float(x), 4) for x in peak_centroid],
        **rbe_info,
        "by_pid": by_pid,
    }


def audit_sol101_op2_detailed(
    op2_path: str | Path,
    struct_bdf_path: str | Path,
    subcase_fc_names: list[str],
    *,
    geom_info: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Audit CTRIA3 (unweighted + area-weighted p99.5 + peak/RBE3 distance) and CBEAM stresses per subcase."""
    if geom_info is None:
        model = read_bdf_no_xref(struct_bdf_path, punch=True)
        geom_info = extract_model_element_geometry_and_rbe3(model)

    op2 = read_op2(
        str(op2_path),
        include_results=["stress.ctria3_stress", "stress.cbeam_stress"],
        build_dataframe=False,
        debug=False,
    )
    ctria3_pid = geom_info["ctria3_pid"]
    out: dict[str, dict[str, Any]] = {}
    for sc_idx, fc_name in enumerate(subcase_fc_names, start=1):
        rec: dict[str, Any] = {"subcase_id": sc_idx}
        if sc_idx in op2.op2_results.stress.ctria3_stress:
            st = op2.op2_results.stress.ctria3_stress[sc_idx]
            vm_mpa = np.abs(np.asarray(st.data[0, :, 7], dtype=float)) / 1e6
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            pids_arr = np.array([ctria3_pid.get(int(e), -1) for e in eids], dtype=int)

            by_group: dict[str, Any] = {}
            for gkey, pids in LIFTING_GROUP_PIDS.items():
                mask = np.isin(pids_arr, list(pids))
                by_group[gkey] = summarize_ctria3_subset(vm_mpa, eids, mask, geom_info)

            lift_mask = np.isin(pids_arr, list(ALL_LIFTING_PIDS))
            fuse_mask = pids_arr == 2
            all_mask = np.ones(len(eids), dtype=bool)

            rec["ctria3"] = {
                "lifting_surface_max_group_p995_unweighted_mpa": max(v["p995_unweighted_mpa"] for v in by_group.values()),
                "lifting_surface_max_group_p995_area_weighted_mpa": max(v["p995_area_weighted_mpa"] for v in by_group.values()),
                "lifting_surface_controlling_group_unweighted": max(by_group, key=lambda k: by_group[k]["p995_unweighted_mpa"]),
                "lifting_surface_controlling_group_area_weighted": max(by_group, key=lambda k: by_group[k]["p995_area_weighted_mpa"]),
                "by_group": by_group,
                "all_lifting_groups": summarize_ctria3_subset(vm_mpa, eids, lift_mask, geom_info),
                "fuselage_skin": summarize_ctria3_subset(vm_mpa, eids, fuse_mask, geom_info),
                "all_ctria3": summarize_ctria3_subset(vm_mpa, eids, all_mask, geom_info),
            }
        if sc_idx in op2.op2_results.stress.cbeam_stress:
            rec["cbeam"] = summarize_cbeam_subcase(op2.op2_results.stress.cbeam_stress[sc_idx], geom_info)
        else:
            rec["cbeam"] = None
        out[fc_name] = rec
    return out


def _check_sol101_loads_bdf_fz(loads_bdf_path: Path) -> dict[int, float]:
    """Quick read-only sum of FORCE Fz per SID from sol101_loads.bdf to verify load replay."""
    if not loads_bdf_path.is_file():
        return {}
    bdf = read_bdf_no_xref(loads_bdf_path, punch=True)
    fz_by_sid: dict[int, float] = {}
    for sid, loads in bdf.loads.items():
        tot_fz = 0.0
        for ld in loads:
            if ld.type == "FORCE":
                tot_fz += float(ld.mag) * float(ld.xyz[2])
        fz_by_sid[int(sid)] = tot_fz
    return fz_by_sid


def run_p1_3_legacy_audit(
    legacy_root: str | Path = CH4_OUTPUT_ROOT,
    output_dir: str | Path = DEFAULT_P13_OUT_DIR,
) -> dict[str, Any]:
    """Execute P1.3 read-only audit on legacy Step 4, Step 8, and Step 9 OP2s and maneuver load mapping."""
    lroot = Path(legacy_root)
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    fc_by_mach = {float(fc.mach): fc for fc in FLIGHT_CONDITIONS}
    fc_by_name = {fc.name: fc for fc in FLIGHT_CONDITIONS}
    fc_v2_by_name = {fc.name: fc for fc in FLIGHT_CONDITIONS_V2}

    audit: dict[str, Any] = {
        "audit_id": "P1.3_legacy_ch4_op2_and_load_audit",
        "legacy_root_read_only": str(lroot.resolve()),
        "zero_solver_calls": True,
        "steps": {},
        "highlights": {},
    }

    # --- Step 4 (Ch3 inheritance) ---
    s4_dir = lroot / "step4_ch3_inheritance"
    m4 = json.loads((s4_dir / "step4_meta.json").read_text(encoding="utf-8"))
    s4_sum = json.loads((s4_dir / "step4_inheritance_summary.json").read_text(encoding="utf-8"))
    sref4 = float(m4["refs"]["sref"])
    s4_out: dict[str, Any] = {}
    for cfg_name, cinfo in m4["configs"].items():
        cdir = s4_dir / cfg_name
        aero_cache = dict(np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz"))
        subcases = s4_sum["configs"][cfg_name]["sol101_subcases"]
        op2_path = cdir / "sol101_2p5g" / "main_sol101.op2"
        loads_fz = _check_sol101_loads_bdf_fz(cdir / "sol101_2p5g" / "sol101_loads.bdf")
        op2_res = audit_sol101_op2_detailed(op2_path, cdir / "structure.bdf", subcases)

        per_mach = {}
        for sc_idx, fc_name in enumerate(subcases, start=1):
            fc = fc_by_name[fc_name]
            rig = cinfo["per_mach_ch3"][str(fc.mach)]
            el = s4_sum["configs"][cfg_name]["per_mach"][fc_name]
            cl_a = float(-(el["dC_rig_caero_alpha"][2] + el["dC_el_alpha"][2]))
            cl_de = float(-(el["dC_rig_caero_de"][2] + el["dC_el_de"][2]))
            ldiag = replay_legacy_maneuver_load_diagnostics(
                aero_cache,
                mach=fc.mach,
                q_pa=fc.q_pa,
                n_z_trim=fc.n_z,
                total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
                alpha_trim_rad=math.radians(float(rig["trim_alpha_deg"])),
                de_trim_rad=math.radians(float(rig["trim_elevator_deg"])),
                cl_caero_flex_per_rad=cl_a,
                cl_de_caero_flex_per_rad=cl_de,
                sref=sref4,
            )
            bdf_fz = loads_fz.get(100 + sc_idx)
            if bdf_fz is not None:
                ldiag["sol101_loads_bdf_fz_N"] = bdf_fz
                ldiag["bdf_vs_target_lift_rel_err"] = abs(bdf_fz - ldiag["target_total_lift_N"]) / max(ldiag["target_total_lift_N"], 1.0)
            per_mach[fc_name] = {
                "legacy_sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                "t177_sigma_allow_mpa": fc_v2_by_name[fc_name].sigma_allow_mpa,
                "load_replay": ldiag,
                "op2_stress": op2_res[fc_name],
            }
        s4_out[cfg_name] = {"strategy": cinfo["strategy"], "per_mach": per_mach}
    audit["steps"]["step4_ch3_inheritance"] = s4_out

    # --- Step 8 (Backsubstitution) ---
    s8_dir = lroot / "step8_backsubstitution"
    m8 = json.loads((s8_dir / "step8_meta.json").read_text(encoding="utf-8"))
    s8_sum = json.loads((s8_dir / "step8_backsubstitution_summary.json").read_text(encoding="utf-8"))
    sref8 = float(m8["refs"]["sref"])
    s8_out: dict[str, Any] = {}
    s8_geom_cache: dict[str, dict[str, Any]] = {}
    for cfg_name, cinfo in m8["configs"].items():
        cdir = s8_dir / cfg_name
        aero_cache = dict(np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz"))
        subcases = s8_sum["native_configs"][cfg_name]["sol101_subcases"]
        op2_path = cdir / "sol101_2p5g" / "main_sol101.op2"
        loads_fz = _check_sol101_loads_bdf_fz(cdir / "sol101_2p5g" / "sol101_loads.bdf")
        struct_model = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        ginfo = extract_model_element_geometry_and_rbe3(struct_model)
        s8_geom_cache[cfg_name] = ginfo
        op2_res = audit_sol101_op2_detailed(op2_path, cdir / "structure.bdf", subcases, geom_info=ginfo)

        per_mach = {}
        for sc_idx, fc_name in enumerate(subcases, start=1):
            fc = fc_by_name[fc_name]
            srow = cinfo["per_mach_surr"][str(fc.mach)]
            el = s8_sum["native_configs"][cfg_name]["per_mach"][fc_name]
            cl_a = float(-(el["dC_rig_caero_alpha"][2] + el["dC_el_alpha"][2]))
            cl_de = float(-(el["dC_rig_caero_de"][2] + el["dC_el_de"][2]))
            ldiag = replay_legacy_maneuver_load_diagnostics(
                aero_cache,
                mach=fc.mach,
                q_pa=fc.q_pa,
                n_z_trim=fc.n_z,
                total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
                alpha_trim_rad=math.radians(float(srow["trim_alpha_deg"])),
                de_trim_rad=math.radians(float(srow["trim_elevator_deg"])),
                cl_caero_flex_per_rad=cl_a,
                cl_de_caero_flex_per_rad=cl_de,
                sref=sref8,
            )
            bdf_fz = loads_fz.get(100 + sc_idx)
            if bdf_fz is not None:
                ldiag["sol101_loads_bdf_fz_N"] = bdf_fz
                ldiag["bdf_vs_target_lift_rel_err"] = abs(bdf_fz - ldiag["target_total_lift_N"]) / max(ldiag["target_total_lift_N"], 1.0)
            per_mach[fc_name] = {
                "legacy_sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                "t177_sigma_allow_mpa": fc_v2_by_name[fc_name].sigma_allow_mpa,
                "load_replay": ldiag,
                "op2_stress": op2_res[fc_name],
            }
        s8_out[cfg_name] = {"strategy": cinfo["strategy"], "per_mach": per_mach}
    audit["steps"]["step8_backsubstitution"] = s8_out

    # --- Step 9 (Fluent Stage B) ---
    s9_dir = lroot / "step9_aero_backsub"
    s9_sum = json.loads((s9_dir / "results_analysis" / "step9_stage_b_summary.json").read_text(encoding="utf-8"))
    s9_by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in s9_sum["stage_b"]["cases"]:
        s9_by_cfg[case["config_name"]].append(case)

    s9_out: dict[str, Any] = {}
    for cfg_name, recs in sorted(s9_by_cfg.items()):
        recs = sorted(recs, key=lambda r: float(r["Mach"]))
        cinfo8 = m8["configs"][cfg_name]
        cdir8 = s8_dir / cfg_name
        aero_cache = dict(np.load(cdir8 / "aero_sub3" / "aero_geometry_cache.npz"))
        subcases = [fc_by_mach[float(r["Mach"])].name for r in recs]
        op2_path = s9_dir / "sol101_fluent_trim" / cfg_name / "sol101_2p5g" / "main_sol101.op2"
        loads_fz = _check_sol101_loads_bdf_fz(s9_dir / "sol101_fluent_trim" / cfg_name / "sol101_2p5g" / "sol101_loads.bdf")
        op2_res = audit_sol101_op2_detailed(
            op2_path, cdir8 / "structure.bdf", subcases, geom_info=s8_geom_cache[cfg_name]
        )

        per_mach = {}
        for sc_idx, (rec, fc_name) in enumerate(zip(recs, subcases), start=1):
            fc = fc_by_name[fc_name]
            el8 = s8_sum["native_configs"][cfg_name]["per_mach"][fc_name]
            cl_a = float(-(el8["dC_rig_caero_alpha"][2] + el8["dC_el_alpha"][2]))
            cl_de = float(-(el8["dC_rig_caero_de"][2] + el8["dC_el_de"][2]))
            ldiag = replay_legacy_maneuver_load_diagnostics(
                aero_cache,
                mach=fc.mach,
                q_pa=fc.q_pa,
                n_z_trim=fc.n_z,
                total_mass_kg=float(cinfo8["mass_properties"]["total_mass_kg"]),
                alpha_trim_rad=math.radians(float(rec["trim_alpha_deg"])),
                de_trim_rad=math.radians(float(rec["trim_elevator_deg"])),
                cl_caero_flex_per_rad=cl_a,
                cl_de_caero_flex_per_rad=cl_de,
                sref=sref8,
            )
            bdf_fz = loads_fz.get(100 + sc_idx)
            if bdf_fz is not None:
                ldiag["sol101_loads_bdf_fz_N"] = bdf_fz
                ldiag["bdf_vs_target_lift_rel_err"] = abs(bdf_fz - ldiag["target_total_lift_N"]) / max(ldiag["target_total_lift_N"], 1.0)
            per_mach[fc_name] = {
                "legacy_sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                "t177_sigma_allow_mpa": fc_v2_by_name[fc_name].sigma_allow_mpa,
                "load_replay": ldiag,
                "op2_stress": op2_res[fc_name],
            }
        s9_out[cfg_name] = {"strategy": recs[0]["strategy_key"], "per_mach": per_mach}
    audit["steps"]["step9_aero_backsub"] = s9_out

    # Aggregate high-level highlights
    clip_cases = []
    clamp25_cases = []
    clamp95_cases = []
    max_ctria3_local = {"max_mpa": -1.0}
    max_cbeam_overall = {"max_mpa": -1.0}
    max_aw_vs_unw_diff = {"abs_diff_mpa": -1.0}

    for step_name, cfgs in audit["steps"].items():
        for cfg_name, cdata in cfgs.items():
            for fc_name, pdata in cdata["per_mach"].items():
                lr = pdata["load_replay"]
                tag = f"{step_name}/{cfg_name}/{fc_name}"
                if lr["clip_0p7_triggered"]:
                    clip_cases.append({
                        "case": tag,
                        "alpha_man_deg": round(lr["alpha_man_deg"], 3),
                        "a_local_max_deg": round(lr["a_local_max_deg"], 3),
                        "clipped_boxes": lr["clip_0p7_box_count"],
                        "raw_surf_lift_share": round(lr["raw_surf_lift_share"], 4),
                        "final_surf_lift_share": round(lr["final_surf_lift_share"], 4),
                    })
                if lr["clamp_25_triggered"]:
                    clamp25_cases.append({"case": tag, "raw_share": round(lr["raw_surf_lift_share"], 4)})
                if lr["clamp_95_triggered"]:
                    clamp95_cases.append({
                        "case": tag,
                        "stage": lr["clamp_95_stage"],
                        "raw_share": round(lr["raw_surf_lift_share"], 4),
                        "scale_factor": round(lr["load_scale_from_95_clamp"], 4),
                    })
                ct = pdata["op2_stress"].get("ctria3", {})
                if ct:
                    unw = ct["lifting_surface_max_group_p995_unweighted_mpa"]
                    aw = ct["lifting_surface_max_group_p995_area_weighted_mpa"]
                    if abs(aw - unw) > max_aw_vs_unw_diff["abs_diff_mpa"]:
                        max_aw_vs_unw_diff = {
                            "case": tag,
                            "unweighted_mpa": round(unw, 3),
                            "area_weighted_mpa": round(aw, 3),
                            "abs_diff_mpa": round(abs(aw - unw), 3),
                            "rel_diff_pct": round(100.0 * (aw - unw) / max(unw, 1e-9), 2),
                        }
                    all_lift = ct["all_lifting_groups"]
                    if all_lift["max_mpa"] > max_ctria3_local["max_mpa"]:
                        max_ctria3_local = {
                            "case": tag,
                            "max_mpa": round(all_lift["max_mpa"], 3),
                            "max_eid": all_lift["max_eid"],
                            "max_pid": all_lift["max_pid"],
                            "dist_to_nearest_rbe3_node_m": all_lift["dist_to_nearest_rbe3_node_m"],
                            "touches_rbe3_node": all_lift["touches_rbe3_node"],
                        }
                cb = pdata["op2_stress"].get("cbeam")
                if cb and cb["max_mpa"] > max_cbeam_overall["max_mpa"]:
                    max_cbeam_overall = {
                        "case": tag,
                        "max_mpa": round(cb["max_mpa"], 3),
                        "p995_length_weighted_mpa": round(cb["p995_length_weighted_mpa"], 3),
                        "max_eid": cb["max_eid"],
                        "max_pid": cb["max_pid"],
                        "dist_to_nearest_rbe3_node_m": cb["dist_to_nearest_rbe3_node_m"],
                        "touches_rbe3_node": cb["touches_rbe3_node"],
                    }

    audit["highlights"] = {
        "total_subcases_audited": sum(len(c["per_mach"]) for s in audit["steps"].values() for c in s.values()),
        "clip_0p7_triggered_count": len(clip_cases),
        "clamp_25_triggered_count": len(clamp25_cases),
        "clamp_95_triggered_count": len(clamp95_cases),
        "clip_0p7_cases": clip_cases,
        "clamp_25_cases": clamp25_cases,
        "clamp_95_cases": clamp95_cases,
        "max_area_weighted_vs_unweighted_diff": max_aw_vs_unw_diff,
        "peak_lifting_ctria3_local": max_ctria3_local,
        "peak_cbeam_overall": max_cbeam_overall,
    }

    json_path = odir / "p1_3_legacy_op2_audit.json"
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    _write_p13_markdown_summary(audit, odir / "p1_3_legacy_op2_audit.md")
    (odir / "文件说明.txt").write_text(
        "MA37B_RT 第四章 v2 P1.3 历史 OP2 与 2.5g 载荷映射只读审计产物（SI / MPa）\n"
        "- p1_3_legacy_op2_audit.json：Step 4（15 工况）、Step 8（15 工况）与 Step 9（10 工况）全量载荷映射回放（alpha_man、±0.7 rad 截断、25%/95% 升力占比钳位、升力面升力份额）及 OP2 应力审计（无权/面积加权 p99.5、局部峰值 EID/PID/距 RBE3 距离、CBEAM 轴弯应力）。\n"
        "- p1_3_legacy_op2_audit.md：VNote 兼容中文核心诊断汇总表与物理机理结论。\n",
        encoding="utf-8",
    )
    return audit


def _write_p13_markdown_summary(audit: dict[str, Any], md_path: Path) -> None:
    hl = audit["highlights"]
    lines = [
        "# MA37B_RT 第四章历史 `SOL 101` OP2 与 2.5g 机动载荷映射只读诊断（P1.3）",
        "",
        f"对历史 `output/MA37B_RT_Ch4_Static_Aeroelastic` 中 Step 4（7 构型 15 工况）、Step 8（7 构型 15 工况）及 Step 9（6 构型 10 工况）共计 {hl['total_subcases_audited']} 组原生 `main_sol101.op2` 与 `build_maneuver_nodal_forces` 载荷映射完成只读复核（零求解器调用），核心发现如下：",
        "",
        f"1. **高马赫 $\\pm 0.7\\ \\mathrm{{rad}}$ 截断与 95% 升力面钳位高频触发**：全量 {hl['total_subcases_audited']} 组工况中，共有 {hl['clip_0p7_triggered_count']} 组（全部 $\\mathrm{{Ma}}\\in\\{{8,12\\}}$ 工况）触发了 $\\lvert\\alpha_{{\\mathrm{{local}}}}\\rvert\\le 0.7\\ \\mathrm{{rad}}$（$40.107^\\circ$）截断；有 {hl['clamp_95_triggered_count']} 组触发了 95% 升力面升力占比硬钳位，{hl['clamp_25_triggered_count']} 组触发了 25% 下限钳位。高马赫按 $\\alpha_{{\\mathrm{{man}}}}=2.5\\alpha_{{\\mathrm{{trim}}}}$ 线性放大至 $49^\\circ\\sim 55^\\circ$ 并采用未标定活塞理论，导致截断前升力面升力已显著超出目标 2.5g 总升力，随后经截断与 95% 缩放强制压回，直接扭曲高马赫翼根与平尾载荷分配。",
        f"2. **面积加权与无权 $p_{{99.5}}$ 壳应力差异量化**：最大偏差出现在 `{hl['max_area_weighted_vs_unweighted_diff'].get('case')}`（无权 {hl['max_area_weighted_vs_unweighted_diff'].get('unweighted_mpa')} MPa 对比面积加权 {hl['max_area_weighted_vs_unweighted_diff'].get('area_weighted_mpa')} MPa，差异 {hl['max_area_weighted_vs_unweighted_diff'].get('rel_diff_pct')}%），表明细密小单元区域对无权分位数存在明显采样权重偏移。",
        f"3. **局部 `CTRIA3` 峰值与 `RBE3` 奇异高度耦合**：历史全量升力面最大局部单元峰值达 {hl['peak_lifting_ctria3_local'].get('max_mpa')} MPa（`{hl['peak_lifting_ctria3_local'].get('case')}`，`EID={hl['peak_lifting_ctria3_local'].get('max_eid')}`，`PID={hl['peak_lifting_ctria3_local'].get('max_pid')}`，距最近 `RBE3` 节点距离 {hl['peak_lifting_ctria3_local'].get('dist_to_nearest_rbe3_node_m'):.4f} m，直接接触 `RBE3`={hl['peak_lifting_ctria3_local'].get('touches_rbe3_node')}）。",
        f"4. **历史未读取的 `CBEAM` 梁应力定量核查**：全量历史 OP2 中最大 `CBEAM` 轴弯组合应力为 {hl['peak_cbeam_overall'].get('max_mpa')} MPa（长度加权 $p_{{99.5}}={hl['peak_cbeam_overall'].get('p995_length_weighted_mpa')}\\ \\mathrm{{MPa}}$，`{hl['peak_cbeam_overall'].get('case')}`，`EID={hl['peak_cbeam_overall'].get('max_eid')}`，`PID={hl['peak_cbeam_overall'].get('max_pid')}`，距最近 `RBE3` 节点 {hl['peak_cbeam_overall'].get('dist_to_nearest_rbe3_node_m'):.4f} m）。",
        "",
        "## 关键代表构型逐马赫诊断表",
        "",
        "|阶段/构型|$\\mathrm{Ma}$|$\\alpha_{\\mathrm{man}}$ (deg)|$\\pm 0.7\\ \\mathrm{rad}$ 截断|原始升力面份额|最终份额|钳位|无权 $p_{99.5}$ (MPa)|面积加权 $p_{99.5}$ (MPa)|局部峰值 (MPa)|峰值 `EID`/`PID`|距 `RBE3` (m)|`CBEAM` 峰值 (MPa)|",
        "|---|---:|---:|:---:|---:|---:|:---:|---:|---:|---:|---|---:|---:|",
    ]
    for step_name in ("step4_ch3_inheritance", "step8_backsubstitution", "step9_aero_backsub"):
        cfgs = audit["steps"].get(step_name, {})
        short_step = {"step4_ch3_inheritance": "S4", "step8_backsubstitution": "S8", "step9_aero_backsub": "S9"}[step_name]
        for cfg_name, cdata in cfgs.items():
            for fc_name, pdata in cdata["per_mach"].items():
                lr = pdata["load_replay"]
                ct = pdata["op2_stress"].get("ctria3", {})
                cb = pdata["op2_stress"].get("cbeam") or {}
                al = ct.get("all_lifting_groups", {})
                clamp_str = "95%" if lr["clamp_95_triggered"] else ("25%" if lr["clamp_25_triggered"] else "无")
                clip_str = f"是({lr['clip_0p7_box_count']})" if lr["clip_0p7_triggered"] else "否"
                dist_str = f"{al['dist_to_nearest_rbe3_node_m']:.4f}" if al.get("dist_to_nearest_rbe3_node_m") is not None else "—"
                lines.append(
                    f"|{short_step}/{cfg_name}|{lr['mach']:g}|{lr['alpha_man_deg']:.2f}|{clip_str}|"
                    f"{100.0 * lr['raw_surf_lift_share']:.1f}%|{100.0 * lr['final_surf_lift_share']:.1f}%|{clamp_str}|"
                    f"{ct.get('lifting_surface_max_group_p995_unweighted_mpa', 0.0):.2f}|"
                    f"{ct.get('lifting_surface_max_group_p995_area_weighted_mpa', 0.0):.2f}|"
                    f"{al.get('max_mpa', 0.0):.1f}|`{al.get('max_eid')}`/`{al.get('max_pid')}`|{dist_str}|"
                    f"{cb.get('max_mpa', 0.0):.2f}|"
                )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    summary = run_p1_3_legacy_audit()
    print(json.dumps(summary["highlights"], ensure_ascii=False, indent=2))
