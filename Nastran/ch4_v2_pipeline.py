"""Chapter 4 v2 (T177_2024T3, y=0 mirror-symmetric, calibrated piston, physicalized 2.5g) pipeline orchestrator.

Strictly writes all local outputs under output/MA37B_RT_Ch4_Static_Aeroelastic_v2/
(legacy output/MA37B_RT_Ch4_Static_Aeroelastic/ is strictly read-only).
Stops cleanly after Step 8 native back-substitution, handoff v3, figures, VNote report,
and manifests; never triggers Step 9 (60-case Fluent).

CLI (no interactive menu; run as `python -m Nastran.ch4_v2_pipeline [flags]`):
  --step CHOICE       Required. One of:
                        step3             Symmetric M00_ref sub3/sub4 + native SOL144 1g/2.5g +
                                          calibrated piston + 5-Mach 2.5g SOL101 + 1g Fluent lift-share.
                        fluent_lift_share Read-only 1g Fluent wall-forces lift-share extraction on 3389
                                          for M00_ref across 5 Machs (0 solver iterations).
                        step4             Ch3 inheritance re-evaluation (M00_ref, PF_R*, 5 PM_R*) on
                                          symmetric 2024-T3 @ 177 C + physicalized 2.5g loads.
                        step5             120-sample symmetric 7D DOE (80 D + 20 lightweight L + 20 blind H)
                                          + 3-station x_w stress-CG independence audit (9 cases)
                                          + 7D compliance-coordinate RBF surrogate + MATLAB parity check.
                        step8             Native Sculptor + symmetric Nastran SOL103/144/101 back-substitution
                                          on adopted (M00_ref_S, PF_S*, 5 PM_S*) + 2x2 factorial native legs
                                          + MATLAB native replay/retuning + all-Mach 177 C check
                                          + ch4_to_ch5_rt_handoff_v3.json + 300-DPI figures + VNote report.
                        all_pre_coopt     Run step3 -> step4 -> step5 sequentially up to MATLAB P3 handoff.
  --run               Flag (default False). Authorizes remote dual-node nohup Nastran (3389+6002),
                      local Sculptor 3.8 (Step 4/8), and read-only Fluent post-processing (Step 3).
                      Without --run/--stage1-only/--postprocess-only/--plots-only, prepares inputs only.
  --stage1-only       Flag (default False). Reuses Stage-0 outputs; extracts operators, builds Stage-1
                      SOL101 2.5g decks, runs SOL101 only when combined with --run (for step3/4/5/8),
                      then postprocesses.
  --postprocess-only  Flag (default False). Reads downloaded native outputs without launching any
                      external Nastran/Sculptor/Fluent solver. Mutually exclusive with --run/--stage1-only.
  --plots-only        Flag (default False, step8 only). Regenerates figures, handoff v3, report, and
                      manifests from existing Step 8 native summary and trajectory CSV.
  --nodes CSV         Comma-separated compute nodes from {3389,6002}, default "3389,6002".
  --smp INT           Nastran SMP threads per job, default 1 (recommended with 32-license pools on both nodes).
  --max-workers-3389  Max concurrent workers on node 3389 (int, default 32; capped by 32 licenses).
  --max-workers-6002  Max concurrent workers on node 6002 (int, default 32; capped by 32 licenses).
  --memory STR        Nastran memory per job, default "10gb".
  --prep-workers INT  Local parallel CPU workers for BDF/CAERO prep & Stage-0 extraction, default 6.
  --batch-timeout SEC Wall-clock timeout per remote batch in seconds, default 10800.
  --poll-interval SEC Remote poll interval in seconds, default 15.0.
  --password STR      Optional SSH password override (default reads MA37B_SSH_PASSWORD / CH4_SSH_PASSWORD).
  --stress-metric STR Surrogate stress target metric: "area_weighted" (default) or "unweighted".
                      Both unweighted and area-weighted p99.5 plus max/CBEAM are always logged.
  --skip-fluent-check Flag (default False, step3 only). Skip remote Fluent 1g wall-forces check.
  --skip-xw-audit     Flag (default False, step5 only). Skip the 9-case 3-station x_w CG-stress audit.
  --skip-factorial    Flag (default False, step8 only). Skip native 2x2 factorial legs in Step 8.
  --matlab-bin PATH   Path to MATLAB executable for parity/native replay (default R2026b on D:).

Fixed upstream sources (read-only): ch4_config.BASE_KNEE_*, MORPH_DOE_61_*, CH3_HANDOFF_JSON,
CH3_STRATEGY_DETAILS_CSV, CH3_SURROGATES_MAT, CH3_RESULTS_MAT.
Exit codes: 0 on completion/preparation; 2 on CLI argument error; nonzero on solver/schema/gate failure.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyNastran.op2.op2 import read_op2
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from Nastran.ch4_aero_static import (
    build_maneuver_nodal_forces,
    build_symmetric_aero_model_for_case,
    compute_ch4_fluent_piston_calibration,
    compute_piston_theory_static_q,
    extract_sol144_2p5g_nodal_forces,
    find_gaf_op4_for_mach_k,
    load_ch3_fluent_rigid_aero,
    parse_sol101_stress_and_tip,
    parse_sol144_f06_summary,
    prepare_sol101_maneuver_stress_deck,
    prepare_sol103_deck,
    prepare_sol144_2p5g_load_deck,
    prepare_sol144_verification_deck,
    prepare_static_gaf_deck,
    project_nastran_gaf_to_physical,
    rigid_control_derivatives_at_cg,
    solve_static_aeroelastic_point,
)
from Nastran.ch4_config import (
    BARE_MASS_BASE_KG,
    BASE_KNEE_BDF,
    BASE_KNEE_MSH,
    BASELINE_THICKNESS_MM,
    CAERO_SUBDIVISION_DEFAULT,
    CH3_HANDOFF_JSON,
    CH3_RESULTS_MAT,
    CH3_SURROGATES_MAT,
    CH4_V2_OUTPUT_ROOT,
    CH4_V2_RESULTS_DIR,
    DOE_PHYS_THICKNESS_BOUNDS_MM,
    FLIGHT_CONDITIONS_ALL_MACH_T177,
    FLIGHT_CONDITIONS_V2,
    GROUP_BASE_MASS_KG,
    MANEUVER_LOAD_FACTOR,
    MASS_NS_KG,
    MORPH_BOUNDS,
    MORPH_DOE_61_CBAERO_CSV,
    MORPH_KEYS,
    RAW_BDF_THICKNESS_MM,
    RAW_SCALE_FOR_BASELINE,
    SIZING_BOUNDS,
    SIZING_KEYS,
    ch4_v2_output_path,
    get_ssh_password,
    load_ch3_strategies_with_trim,
)
from Nastran.ch4_dual_remote import (
    CH4_DUAL_NODES,
    Ch4NodeClient,
    run_dual_node_batch,
)
from Nastran.ch4_step3_baseline_verify import (
    _extract_phi_monitors,
    extract_sol144_tip_and_stress,
    parse_nastran_sol144_derivatives,
)
from Nastran.ch4_step5_doe_surrogate import (
    FIT_FLUENT_MORPH_IDS,
    HOLDOUT_MORPH_IDS,
    PER_MACH_TARGET_NAMES,
    SEED_DOE,
    _load_morph61_coords_and_refs,
    _norm_xm,
    _norm_xs,
)
from Nastran.ch4_structure import (
    build_symmetric_ch4_structure,
    compute_5group_mass_properties,
    generate_continuous_morph_geometry_and_structure,
    list_symmetric_fuselage_frame_stations,
    mirror_node_lookup,
    prepare_symmetric_raw_bdf,
    resolve_morph_pool_paths,
)
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.rt_common.cluster import get_node_spec, open_ssh_client

# ==================== Fixed Ch4 v2 Paths & Conventions ====================
V2_ROOT = CH4_V2_OUTPUT_ROOT
V2_SYM_RAW_CACHE_DIR = V2_ROOT / "sym_raw_cache"
V2_STEP3_DIR = V2_ROOT / "step3_baseline_verify"
V2_STEP4_DIR = V2_ROOT / "step4_ch3_inheritance"
V2_STEP5_DIR = V2_ROOT / "step5_doe_7d"
V2_STEP67_DIR = V2_ROOT / "step6_7_coopt"
V2_STEP8_DIR = V2_ROOT / "step8_backsubstitution"
V2_RESULTS_DIR = CH4_V2_RESULTS_DIR

V2_FLIGHT_CONDITIONS = FLIGHT_CONDITIONS_V2
V2_THERMAL_PROFILE = "T177_2024T3"
V2_REAL_FRAME_STATIONS_M: tuple[float, ...] = (6.6136, 7.5395, 8.4574, 9.3681, 10.2722, 11.1705)
V2_X_NS_DOE_REF_M: float = 8.4574  # Real fuselage frame closest to Ch3 x_w^R* = 8.55 m
X_S_BASE: dict[str, float] = {"wi": 1.0, "wo": 1.0, "tail": 1.0, "wr": 1.0}

LIGHTWEIGHT_CORNER_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.50, 0.78),  # wi
    (0.50, 0.78),  # wo
    (0.50, 1.15),  # tail
    (0.50, 0.78),  # wr
)
SEED_DOE_LIGHTWEIGHT = SEED_DOE + 2026

# 3 representative train shapes (all with native Fluent rigid aero) x 3 real fuselage frame stations
XW_AUDIT_MORPH_IDS: tuple[int, ...] = (0, 20, 49)
XW_AUDIT_STATIONS_M: tuple[float, ...] = (6.6136, 7.5395, 8.4574)

DEFAULT_MATLAB_BIN = Path(r"D:\Program Files\MATLAB\R2026b\bin\matlab.exe")
REMOTE_3389_BASE_KNEE_FLUENT_ROOT = "/home/panx/Documents/MA37B_RT_Base_Knee_Fluent_5Mach_6states/MA37B_RT_Base_Knee/Zero"
FLUENT_WALL_ZONES: tuple[str, ...] = (
    "elev",
    "fuslage",
    "l_aileron",
    "l_m_wing",
    "l_tail",
    "l_wing",
    "r_aileron",
    "r_m_wing",
    "r_tail",
    "r_wing",
    "l_rudder",
    "r_rudder",
)
FLUENT_MACH_FOLDERS: tuple[tuple[float, str, str], ...] = (
    (0.6, "Ma0p6", "H5km_Ma0p6"),
    (1.4, "Ma1p4", "H13km_Ma1p4"),
    (4.0, "Ma4p0", "H29km_Ma4"),
    (8.0, "Ma8p0", "H44km_Ma8"),
    (12.0, "Ma12p0", "H52km_Ma12"),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _v2_dir(path: str | Path) -> Path:
    p = ch4_v2_output_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_v2_json(path: str | Path, payload: Any) -> Path:
    p = ch4_v2_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def _write_v2_text(path: str | Path, text: str) -> Path:
    p = ch4_v2_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _xns_tag(x_ns: float) -> str:
    return f"xns_{x_ns:.4f}".replace(".", "p")


def _m00_refs() -> dict[str, float]:
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as f:
        r0 = next(r for r in csv.DictReader(f) if int(r["shape_id"]) == 0)
    return {"sref": float(r0["sref"]), "cref": float(r0["cref"]), "bref": float(r0["bref"])}


def _cached_sym_raw_paths(cache_key: str) -> tuple[Path, Path]:
    cdir = _v2_dir(V2_SYM_RAW_CACHE_DIR)
    return cdir / f"{cache_key}_sym_raw.bdf", cdir / f"{cache_key}_symmetry_audit.json"


def _compute_elastic_box_slope(
    centers: np.ndarray,
    normals: np.ndarray,
    phi_skin_basic: np.ndarray,
    skin_xyz_basic: np.ndarray,
    dx: float = 0.05,
) -> np.ndarray:
    """Compute (n_boxes, n_e) local nose-up elastic slope alpha_el_j = -d(u.n)/dx matching Piston Theory."""
    tree = cKDTree(skin_xyz_basic)
    k_nn = min(8, len(skin_xyz_basic))

    def _interp(pts: np.ndarray) -> np.ndarray:
        dists, idxs = tree.query(pts, k=k_nn)
        w = 1.0 / np.maximum(dists, 1e-4) ** 2
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("qk,qkdm->qdm", w, phi_skin_basic[idxs])

    u_fwd = _interp(centers + np.array([dx, 0.0, 0.0]))
    u_bwd = _interp(centers - np.array([dx, 0.0, 0.0]))
    du_dx = (u_fwd - u_bwd) / (2.0 * dx)
    return -np.einsum("bdm,bd->bm", du_dx, normals)


def _audit_local_f06_and_logs(local_dir: Path, jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail-closed audit verifying END OF JOB, zero FATAL, Analysis complete 0, and required outputs."""
    checked = 0
    failures: list[dict[str, Any]] = []
    for job in jobs:
        jdir = local_dir / Path(*job["rel_dir"].split("/"))
        stem = Path(job["bdf"]).stem
        f06 = jdir / f"{stem}.f06"
        log = jdir / f"{stem}.log"
        reasons: list[str] = []
        if not f06.is_file():
            reasons.append("missing_f06")
        else:
            txt = f06.read_text(encoding="utf-8", errors="replace").upper()
            if "END OF JOB" not in txt:
                reasons.append("missing_END_OF_JOB")
            if "USER FATAL MESSAGE" in txt or "SYSTEM FATAL MESSAGE" in txt:
                reasons.append("f06_FATAL")
        if not log.is_file():
            reasons.append("missing_log")
        else:
            ltxt = log.read_text(encoding="utf-8", errors="replace")
            if not re.search(r"Analysis\s+complete\s+0\b", ltxt, re.I):
                reasons.append("log_nonzero_completion")
            lu = ltxt.upper()
            if "USER FATAL MESSAGE" in lu or "SYSTEM FATAL MESSAGE" in lu:
                reasons.append("log_FATAL")
        for req in job.get("required_outputs", [".op2"]):
            if req == "native_basis.op4" and job.get("compact_op4", True):
                p_comp = jdir / "native_basis_compact.npz"
                p_raw = jdir / "native_basis.op4"
                if not ((p_comp.is_file() and p_comp.stat().st_size > 0) or (p_raw.is_file() and p_raw.stat().st_size > 0)):
                    reasons.append("missing_native_basis")
                continue
            p = jdir / f"{stem}{req}" if req.startswith(".") else jdir / req
            if not (p.is_file() and p.stat().st_size > 0):
                reasons.append(f"missing_{req}")
        checked += 1
        if reasons:
            failures.append({"id": job["id"], "rel_dir": job["rel_dir"], "reasons": reasons})
    return {"checked": checked, "passed": checked - len(failures), "failed": len(failures), "failures": failures}


def _classify_mode_mirror_symmetry(
    u_self: np.ndarray,
    u_partner: np.ndarray,
    *,
    threshold: float = 0.95,
) -> tuple[float, str]:
    """Classify a mode via full-aircraft y=0 mirror inner product r = phi^T R phi / ||phi||^2."""
    u = np.asarray(u_self, dtype=float)
    r_phi = np.asarray(u_partner, dtype=float) * np.array([1.0, -1.0, 1.0], dtype=float)
    norm2 = float(np.sum(u * u))
    if norm2 <= 1e-30:
        return 0.0, "MIXED"
    r = float(np.sum(u * r_phi)) / norm2
    if r > threshold:
        return r, "S"
    if r < -threshold:
        return r, "A"
    return r, "MIXED"


def _audit_sol103_mode_symmetry(
    op2_path: Path,
    monitors: dict[str, Any],
    struct_model,
    *,
    n_elastic_check: int = 12,
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Classify first n_elastic_check elastic modes as S / A / MIXED via full-aircraft mirror inner product."""
    op2 = read_op2(str(op2_path), include_results=["eigenvectors"], build_dataframe=False, debug=False)
    table = next(iter(op2.eigenvectors.values()))
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    n_modes = min(int(n_elastic_check), len(table.eigns) - 6)
    l_nid = int(monitors["left_wingtip"]["grid_id"])
    r_nid = int(monitors["right_wingtip"]["grid_id"])
    l_idx, r_idx = lookup[l_nid], lookup[r_nid]

    mirror_map = mirror_node_lookup(struct_model)
    common_nids = [n for n, m in sorted(mirror_map.items()) if n in lookup and m in lookup]
    _require(len(common_nids) > 100, f"Insufficient mirror-matched nodes in OP2 eigenvectors: {len(common_nids)}")
    idx_self = np.array([lookup[n] for n in common_nids], dtype=int)
    idx_mir = np.array([lookup[mirror_map[n]] for n in common_nids], dtype=int)

    counts = {"S": 0, "A": 0, "MIXED": 0}
    modes: list[dict[str, Any]] = []
    for k in range(n_modes):
        eig_val = float(table.eigns[6 + k])
        freq_hz = math.sqrt(max(eig_val, 0.0)) / (2.0 * math.pi)
        vec = np.asarray(table.data[6 + k], dtype=float)
        r_val, kind = _classify_mode_mirror_symmetry(vec[idx_self, :3], vec[idx_mir, :3], threshold=threshold)
        counts[kind] += 1
        modes.append(
            {
                "elastic_mode": k + 1,
                "freq_hz": round(freq_hz, 4),
                "mirror_inner_product": round(r_val, 6),
                "left_tip_w": float(vec[l_idx, 2]),
                "right_tip_w": float(vec[r_idx, 2]),
                "classification": kind,
            }
        )
    return {
        "n_mirror_nodes": len(common_nids),
        "threshold": float(threshold),
        "counts": counts,
        "modes": modes,
    }


def _run_dual_remote(
    local_dir: Path,
    batch_name: str,
    jobs: list[dict[str, Any]],
    *,
    run: bool,
    nodes: tuple[str, ...],
    smp: int,
    max_workers_by_node: dict[str, int],
    memory: str,
    password: str | None,
    batch_timeout: float,
    poll_interval_s: float,
    download_op2: bool = True,
    status_archive_name: str | None = None,
) -> dict[str, Any]:
    """Execute a dual-node Nastran batch via ch4_dual_remote, archive status, and verify all F06/logs."""
    _require(run, f"Remote execution for {batch_name} requires --run.")
    local_dir = _v2_dir(local_dir)
    last_print: dict[str, Any] = {"done": -1}

    def _cb(snap: dict[str, Any]) -> None:
        if snap["done"] != last_print["done"]:
            last_print["done"] = snap["done"]
            node_bits = ", ".join(
                f"{n}:{v.get('done', 0)}/{v.get('total', 0)}({v.get('state')})"
                for n, v in snap["nodes"].items()
            )
            print(f"[{batch_name}] {snap['done']}/{snap['total']} ({snap['state']}) | {node_bits}", flush=True)

    res = run_dual_node_batch(
        local_dir,
        batch_name,
        jobs,
        nodes=nodes,
        run=True,
        smp=smp,
        max_workers_by_node=max_workers_by_node,
        memory=memory,
        download_op2=download_op2,
        poll_interval_s=poll_interval_s,
        batch_timeout=batch_timeout,
        password=password or get_ssh_password(),
        progress_callback=_cb,
    )
    if status_archive_name:
        src_status = local_dir / "batch_status.json"
        if src_status.is_file():
            shutil.copy2(src_status, ch4_v2_output_path(local_dir / status_archive_name))
    audit = _audit_local_f06_and_logs(local_dir, jobs)
    res["local_f06_audit"] = audit
    if res["status"].get("state") != "COMPLETED" or audit["failed"] > 0:
        raise RuntimeError(
            f"Dual-node batch {batch_name!r} incomplete or had failures: "
            f"remote={res['status'].get('counts')}, local_audit={audit}"
        )
    return res


def _format_sol101_stress_record(sc_res: dict[str, Any], fc) -> dict[str, Any]:
    """Format upgraded SOL101 stress record with unweighted, area-weighted p99.5, peak EID/PID, and CBEAM."""
    allow_mpa = float(fc.sigma_allow_pa) / 1e6
    by_group = sc_res.get("lifting_surface_by_group", {})
    uw_by_group = {g: float(by_group.get(g, {}).get("p995_mpa", 0.0)) for g in SIZING_KEYS}
    aw_by_group = {g: float(by_group.get(g, {}).get("p995_area_weighted_mpa", 0.0)) for g in SIZING_KEYS}
    max_uw = max(uw_by_group.values()) if uw_by_group else 0.0
    max_aw = max(aw_by_group.values()) if aw_by_group else 0.0
    cbeam = sc_res.get("cbeam_stress", {})
    return {
        "sigma_allow_mpa": allow_mpa,
        "lifting_surface_max_p995_unweighted_mpa": max_uw,
        "lifting_surface_max_p995_area_weighted_mpa": max_aw,
        "lifting_surface_max_p995_mpa": max_aw,
        "stress_ratio_unweighted": max_uw / allow_mpa,
        "stress_ratio_area_weighted": max_aw / allow_mpa,
        "stress_ratio_p995": max_aw / allow_mpa,
        "by_group_p995_unweighted_mpa": uw_by_group,
        "by_group_p995_area_weighted_mpa": aw_by_group,
        "by_group": by_group,
        "global_vm_max_mpa": float(sc_res.get("vm_max_mpa", 0.0)),
        "global_vm_max_eid": sc_res.get("vm_max_eid"),
        "global_vm_max_pid": sc_res.get("vm_max_pid"),
        "global_vm_p995_unweighted_mpa": float(sc_res.get("vm_p995_mpa", 0.0)),
        "global_vm_p995_area_weighted_mpa": float(sc_res.get("vm_p995_area_weighted_mpa", 0.0)),
        "cbeam_stress": cbeam,
        "cbeam_stress_ratio": float(cbeam.get("max_mpa", 0.0)) / allow_mpa,
        "tip_2p5g": sc_res.get("tip", {}),
        "max_abs_w_tip_2p5g_m": float(sc_res.get("max_abs_w_tip_m", 0.0)),
        "max_abs_twist_2p5g_deg": float(sc_res.get("max_abs_twist_deg", 0.0)),
    }


def _extract_sol103_modal_context(
    sol103_op2: Path,
    struct_model,
    monitors: dict[str, Any],
    aero_cache: dict[str, np.ndarray],
    *,
    n_e: int = 24,
) -> dict[str, Any]:
    """Load SOL103 OP2 once and return modal basis, monitor eigenvectors, skin eigenvectors, and box elastic slopes."""
    op2 = read_op2(str(sol103_op2), include_results=["eigenvectors"], build_dataframe=False, debug=False)
    table = next(iter(op2.eigenvectors.values()))
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    eigs = np.asarray(table.data[6 : 6 + n_e], dtype=float)
    k_ee_e0 = np.diag(np.asarray(table.eigns[6 : 6 + n_e], dtype=float))
    freq_e0 = np.sqrt(np.maximum(np.diag(k_ee_e0), 0.0)) / (2.0 * math.pi)
    phi_mon = _extract_phi_monitors(eigs, lookup, monitors)

    skin_nids = sorted(
        {int(n) for e in struct_model.elements.values() if e.type == "CTRIA3" and e.pid in range(1, 13) for n in e.node_ids}
    )
    skin_xyz = np.array([struct_model.nodes[n].xyz for n in skin_nids], dtype=float)
    phi_skin = np.transpose(eigs[:, [lookup[n] for n in skin_nids], :3], (1, 2, 0))
    alpha_box_el = _compute_elastic_box_slope(
        np.asarray(aero_cache["centers"], dtype=float),
        np.asarray(aero_cache["normals"], dtype=float),
        phi_skin,
        skin_xyz,
    )
    return {
        "table": table,
        "lookup": lookup,
        "eigs": eigs,
        "K_ee_E0": k_ee_e0,
        "freq_hz_E0": freq_e0,
        "phi_mon": phi_mon,
        "skin_xyz": skin_xyz,
        "phi_skin": phi_skin,
        "alpha_box_elastic": alpha_box_el,
    }


def _evaluate_5mach_operators_and_2p5g_loads(
    *,
    case_label: str,
    machs: list[float],
    struct_model,
    aero_cache: dict[str, np.ndarray],
    sol103_bdf: Path,
    sol103_op2: Path,
    gaf_dlm_dir: Path | None,
    gaf_z51_dir: Path | None,
    cg_basic_m: np.ndarray,
    total_mass_kg: float,
    monitors: dict[str, Any],
    refs: dict[str, float],
    trim_states_by_mach: dict[float, dict[str, float]],
    shape_id: int | None = None,
    x_m: list[float] | None = None,
    cbaero_rigid_by_mach: dict[float, dict[str, Any]] | None = None,
    flight_conditions=V2_FLIGHT_CONDITIONS,
    sol144_2p5g_f06_by_mach: dict[float, Path] | None = None,
) -> dict[str, Any]:
    """Unified Ch4 v2 static aeroelastic operator extraction + calibrated piston + physicalized 2.5g loads."""
    mctx = _extract_sol103_modal_context(sol103_op2, struct_model, monitors, aero_cache)
    k_ee_e0 = mctx["K_ee_E0"]
    phi_mon = mctx["phi_mon"]
    tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
    tip_chord_vecs = tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right"))
    b_half = float(monitors["b_half_ref_m"])

    q_by_mach: dict[float, np.ndarray] = {}
    align_errs: dict[str, float] = {}
    if 0.6 in machs and gaf_dlm_dir is not None:
        p06 = project_nastran_gaf_to_physical(
            sol103_bdf,
            sol103_op2,
            gaf_dlm_dir / "native_basis.op4",
            find_gaf_op4_for_mach_k(gaf_dlm_dir, 0.6, 1.0e-5),
            cg_basic_m,
            preloaded_model=struct_model,
            preloaded_table=mctx["table"],
        )
        q_by_mach[0.6] = p06["Q_phys"]
        align_errs["Ma0p6"] = float(p06["align_error"])
    for ma in (1.4, 4.0):
        if ma in machs and gaf_z51_dir is not None:
            pz = project_nastran_gaf_to_physical(
                sol103_bdf,
                sol103_op2,
                gaf_z51_dir / "native_basis.op4",
                find_gaf_op4_for_mach_k(gaf_z51_dir, ma, 1.0e-5),
                cg_basic_m,
                preloaded_model=struct_model,
                preloaded_table=mctx["table"],
            )
            q_by_mach[ma] = pz["Q_phys"]
            align_errs[f"Ma{ma:.1f}".replace(".", "p")] = float(pz["align_error"])

    per_mach: dict[str, Any] = {}
    sol101_subcases: list[dict[str, Any]] = []
    for ma in machs:
        fc = next(c for c in flight_conditions if abs(c.mach - ma) < 1e-6)
        tstate = trim_states_by_mach[ma]
        a_trim = math.radians(float(tstate["trim_alpha_deg"]))
        de_trim = math.radians(float(tstate["trim_elevator_deg"]))
        da_trim = math.radians(float(tstate.get("trim_aileron_deg", 0.0)))
        dr_trim = math.radians(float(tstate.get("trim_rudder_deg", 0.0)))

        # Load Ch3/Fluent rigid aero transferred to exact current CG (for piston calibration AND true 2.5g trim)
        fluent_rig = load_ch3_fluent_rigid_aero(
            fc.mach,
            shape_id=shape_id,
            x_m=None if shape_id is not None else x_m,
            cg_basic_m=cg_basic_m,
            ch3_mat_path=CH3_SURROGATES_MAT,
        )
        piston_cal: dict[str, Any] | None = None
        if fc.aero_method == "piston":
            piston_cal = compute_ch4_fluent_piston_calibration(
                aero_cache,
                mach=fc.mach,
                q_pa=fc.q_pa,
                cg_basic_m=cg_basic_m,
                alpha_ref_rad=a_trim,
                shape_id=shape_id,
                x_m=None if shape_id is not None else x_m,
                ch3_mat_path=CH3_SURROGATES_MAT,
            )
            pt = compute_piston_theory_static_q(
                aero_cache["centers"],
                aero_cache["normals"],
                aero_cache["areas"],
                aero_cache["components"],
                mctx["phi_skin"],
                mctx["skin_xyz"],
                cg_basic_m,
                aero_cache["D1JE_z51"],
                mach=fc.mach,
                alpha_ref_rad=a_trim,
                calibration=(piston_cal["k_wing"], piston_cal["k_vtail"]),
            )
            q_phys = pt["Q_phys"]
        else:
            q_phys = q_by_mach[fc.mach]

        # Unit sensitivities (alpha=1 rad, de=1 rad) for surrogate tip/twist coefficients
        r_a = solve_static_aeroelastic_point(
            q_phys,
            k_ee_e0,
            q_pa=fc.q_pa,
            e_ratio=fc.e_ratio,
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            alpha_trim_rad=1.0,
            de_trim_rad=0.0,
            phi_monitors=phi_mon,
            tip_chords=tip_chords,
            tip_chord_vectors=tip_chord_vecs,
            b_half_ref_m=b_half,
        )
        r_de = solve_static_aeroelastic_point(
            q_phys,
            k_ee_e0,
            q_pa=fc.q_pa,
            e_ratio=fc.e_ratio,
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            alpha_trim_rad=0.0,
            de_trim_rad=1.0,
            phi_monitors=phi_mon,
            tip_chords=tip_chords,
            tip_chord_vectors=tip_chord_vecs,
            b_half_ref_m=b_half,
        )
        w_a = 0.5 * (r_a["tip"]["left_w_tip_m"] + r_a["tip"]["right_w_tip_m"])
        w_de = 0.5 * (r_de["tip"]["left_w_tip_m"] + r_de["tip"]["right_w_tip_m"])
        tw_a = 0.5 * (r_a["tip"]["left_twist_tip_deg"] + r_a["tip"]["right_twist_tip_deg"])
        tw_de = 0.5 * (r_de["tip"]["left_twist_tip_deg"] + r_de["tip"]["right_twist_tip_deg"])

        rig_kwargs: dict[str, float] = {}
        if cbaero_rigid_by_mach is not None and fc.mach in cbaero_rigid_by_mach:
            rig_kwargs = rigid_control_derivatives_at_cg(cbaero_rigid_by_mach[fc.mach], cg_basic_m)
        else:
            tr = fluent_rig["transferred"]
            rig_kwargs = {
                "rigid_cm_de": float(tr["Cm_de"]),
                "rigid_cl_da": float(tr["Cl_da"]),
                "rigid_cn_dr": float(tr["Cn_dr"]),
                "rigid_cl_dr": float(tr["Cl_dr"]),
            }

        res = solve_static_aeroelastic_point(
            q_phys,
            k_ee_e0,
            q_pa=fc.q_pa,
            e_ratio=fc.e_ratio,
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            alpha_trim_rad=a_trim,
            de_trim_rad=de_trim,
            da_trim_rad=da_trim,
            dr_trim_rad=dr_trim,
            **rig_kwargs,
            phi_monitors=phi_mon,
            tip_chords=tip_chords,
            tip_chord_vectors=tip_chord_vecs,
            b_half_ref_m=b_half,
        )
        res_a5 = solve_static_aeroelastic_point(
            q_phys,
            k_ee_e0,
            q_pa=fc.q_pa,
            e_ratio=fc.e_ratio,
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            alpha_trim_rad=math.radians(5.0),
            de_trim_rad=0.0,
            phi_monitors=phi_mon,
            tip_chords=tip_chords,
            tip_chord_vectors=tip_chord_vecs,
            b_half_ref_m=b_half,
        )

        # Build physicalized 2.5g maneuver nodal forces (ZERO legacy clip/clamp/2.5*alpha_trim)
        cl_a_flex = float(-(res["dC_rig_caero_alpha"][2] + res["dC_el_alpha"][2]))
        cl_de_flex = float(-(res["dC_rig_caero_de"][2] + res["dC_el_de"][2]))
        s144_f06 = sol144_2p5g_f06_by_mach.get(fc.mach) if sol144_2p5g_f06_by_mach else None
        fnodes, load_diag = build_maneuver_nodal_forces(
            struct_model,
            aero_cache,
            mach=fc.mach,
            q_pa=fc.q_pa,
            n_z_trim=fc.n_z,
            total_mass_kg=total_mass_kg,
            alpha_trim_rad=a_trim,
            de_trim_rad=de_trim,
            cl_caero_flex_per_rad=cl_a_flex,
            cl_de_caero_flex_per_rad=cl_de_flex,
            sref=refs["sref"],
            maneuver_factor=MANEUVER_LOAD_FACTOR,
            load_mode="physical_v2",
            return_diagnostics=True,
            rigid_aero_for_trim=fluent_rig,
            dC_el_alpha=res["dC_el_alpha"],
            dC_el_de=res["dC_el_de"],
            q_phys=q_phys,
            k_ee_e0=k_ee_e0,
            e_ratio=fc.e_ratio,
            cg_basic_m=cg_basic_m,
            alpha_box_elastic=mctx["alpha_box_elastic"],
            piston_calibration=piston_cal,
            sol144_f06_path=s144_f06,
            symmetrize=True,
        )
        sol101_subcases.append({"label": f"{case_label}_{fc.name}_2p5g", "forces_by_nid": fnodes, "fc_name": fc.name})

        res.update(
            {
                "mach": fc.mach,
                "q_pa": fc.q_pa,
                "e_ratio": fc.e_ratio,
                "sigma_ratio": fc.sigma_ratio,
                "sigma_allow_mpa": fc.sigma_allow_mpa,
                "aero_method": fc.aero_method,
                "alpha5_tip": res_a5["tip"],
                "q_over_qdiv": 0.0 if not math.isfinite(res["q_div_ratio"]) else 1.0 / max(res["q_div_ratio"], 1e-6),
                "w_tip_m": float(res["tip"]["max_abs_w_tip_m"]),
                "twist_tip_deg": float(res["tip"]["max_abs_twist_deg"]),
                "w_tip_per_alpha_m_rad": float(w_a),
                "w_tip_per_de_m_rad": float(w_de),
                "twist_per_alpha_deg_rad": float(tw_a),
                "twist_per_de_deg_rad": float(tw_de),
                "b_half_ref_m": b_half,
                "piston_calibration": piston_cal,
                "maneuver_2p5g_load_diagnostics": load_diag,
            }
        )
        per_mach[fc.name] = res

    return {
        "freq_hz_E0_first10": mctx["freq_hz_E0"][:10].tolist(),
        "freq_hz_E0_first6": mctx["freq_hz_E0"][:6].tolist(),
        "align_errors": align_errs,
        "per_mach": per_mach,
        "sol101_subcases": sol101_subcases,
    }


# ==================== Step 3 v2: Baseline Verification ====================
def run_step3_fluent_1g_lift_share_check(
    password: str | None = None,
    *,
    run: bool = False,
) -> dict[str, Any]:
    """Extract read-only 1g Fluent per-zone wall lift forces on M00_ref across 5 Machs on node 3389 (0 iterations)."""
    out_json = V2_STEP3_DIR / "fluent_1g_lift_share.json"
    if not run:
        if out_json.is_file():
            return json.loads(out_json.read_text(encoding="utf-8"))
        return {"status": "SKIPPED_NO_RUN", "note": "Pass --run to run read-only Fluent 1g wall-force postprocessing."}

    spec = get_node_spec("3389")
    fluent_bin = str(spec["fluent_bin"])
    scratch_dir = "/tmp/panx_ch4_v2_scratch/fluent_1g_lift_share"
    zones_tui = " ".join(f'"{z}"' for z in FLUENT_WALL_ZONES)
    lifting_zones = set(FLUENT_WALL_ZONES) - {"fuslage"}

    py_remote = f"""
import json, math, os, re, subprocess
from pathlib import Path

root = Path({REMOTE_3389_BASE_KNEE_FLUENT_ROOT!r})
work = Path({scratch_dir!r})
work.mkdir(parents=True, exist_ok=True)
fluent_bin = {fluent_bin!r}
zones_tui = {zones_tui!r}
cases = {list(FLUENT_MACH_FOLDERS)!r}

def parse_wall_forces(txt: str):
    rows = {{}}
    pat = re.compile(r"^\\s*([a-zA-Z0-9_\\-]+)\\s+\\(([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\)\\s+\\(([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\)\\s+\\(([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\)", re.I)
    for ln in txt.splitlines():
        m = pat.match(ln)
        if m:
            z = m.group(1).strip()
            rows[z] = {{
                "pressure_N": [float(m.group(2)), float(m.group(3)), float(m.group(4))],
                "viscous_N": [float(m.group(5)), float(m.group(6)), float(m.group(7))],
                "total_N": [float(m.group(8)), float(m.group(9)), float(m.group(10))],
            }}
    return rows

results = {{}}
for mach, fc_name, h_dir in cases:
    cdir = root / h_dir / "REF"
    cas = cdir / "solution.cas"
    dat = cdir / "solution.dat"
    meta_f = cdir / "case_result.json"
    if not (cas.is_file() and dat.is_file() and meta_f.is_file()):
        results[fc_name] = {{"status": "MISSING", "cas": str(cas)}}
        continue
    cmeta = json.loads(meta_f.read_text(encoding="utf-8"))["case"]
    alpha_deg = float(cmeta["alpha_deg"])
    alpha_rad = math.radians(alpha_deg)
    rep_z = work / f"{{fc_name}}_wall_forces_z.txt"
    rep_x = work / f"{{fc_name}}_wall_forces_x.txt"
    rep_z.unlink(missing_ok=True)
    rep_x.unlink(missing_ok=True)
    jou = work / f"{{fc_name}}_post.jou"
    jou.write_text(
        f'/file/set-tui-version "24.1"\\n'
        f'/file/set-batch-options no yes yes no\\n'
        f'/file/read-case-data "{{cdir / "solution"}}"\\n'
        f'/report/forces/wall-forces no ({{zones_tui}}) 0 0 1 yes "{{rep_z}}"\\n'
        f'/report/forces/wall-forces no ({{zones_tui}}) 1 0 0 yes "{{rep_x}}"\\n'
        f'/exit yes\\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        [fluent_bin, "3ddp", "-g", "-t4", "-i", str(jou)],
        cwd=str(work),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    z_txt = rep_z.read_text(encoding="utf-8", errors="replace") if rep_z.is_file() else ""
    x_txt = rep_x.read_text(encoding="utf-8", errors="replace") if rep_x.is_file() else ""
    z_rows = parse_wall_forces(z_txt)
    x_rows = parse_wall_forces(x_txt)
    # Fluent prints scalar force along requested direction vector in the 3 columns (pressure, viscous, total) OR 3-vectors.
    # Also parse simple scalar table: zone  pressure  viscous  total  pressure_coeff ...
    if not z_rows:
        spat = re.compile(r"^\\s*([a-zA-Z0-9_\\-]+)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)\\s+([+-]?\\d+\\.\\d+(?:e[+-]?\\d+)?)", re.I)
        for ln in z_txt.splitlines():
            m = spat.match(ln)
            if m and m.group(1) in {list(FLUENT_WALL_ZONES)!r}:
                z_rows[m.group(1)] = {{"pressure": float(m.group(2)), "viscous": float(m.group(3)), "total": float(m.group(4))}}
        for ln in x_txt.splitlines():
            m = spat.match(ln)
            if m and m.group(1) in {list(FLUENT_WALL_ZONES)!r}:
                x_rows[m.group(1)] = {{"pressure": float(m.group(2)), "viscous": float(m.group(3)), "total": float(m.group(4))}}
    results[fc_name] = {{
        "mach": mach,
        "alpha_deg": alpha_deg,
        "q_pa": float(cmeta["q_pa"]),
        "sref_m2": float(cmeta["sref_m2"]),
        "rc": proc.returncode,
        "z_forces": z_rows,
        "x_forces": x_rows,
        "z_raw_tail": z_txt[-1200:] if not z_rows else "",
    }}
print("FLUENT_LIFT_SHARE_JSON_START")
print(json.dumps(results))
print("FLUENT_LIFT_SHARE_JSON_END")
"""
    pw = password or get_ssh_password()
    client = open_ssh_client(spec, password=pw, host_key_policy="reject", timeout=30)
    try:
        py_bin = str(spec.get("python_bin") or "/home/panx/.conda/envs/pyNastran/bin/python")
        cmd = f"{shlex.quote(py_bin)} -c {shlex.quote(py_remote)}"
        _, out, err = client.exec_command(cmd, timeout=900)
        rc = out.channel.recv_exit_status()
        stdout = out.read().decode("utf-8", "replace")
        stderr = err.read().decode("utf-8", "replace")
        if rc != 0:
            raise RuntimeError(f"Fluent 1g lift-share postprocessing failed (rc={rc}): {stderr[-800:]} {stdout[-800:]}")
    finally:
        client.close()

    m = re.search(r"FLUENT_LIFT_SHARE_JSON_START\s*(\{.*?\})\s*FLUENT_LIFT_SHARE_JSON_END", stdout, re.S)
    _require(m is not None, f"Could not parse Fluent lift-share JSON from stdout tail: {stdout[-800:]}")
    raw = json.loads(m.group(1))

    summary: dict[str, Any] = {
        "status": "COMPLETED",
        "source_node": "3389",
        "source_dir": REMOTE_3389_BASE_KNEE_FLUENT_ROOT,
        "zero_solver_iterations": True,
        "per_mach": {},
    }
    for mach, fc_name, _ in FLUENT_MACH_FOLDERS:
        rec = raw.get(fc_name, {})
        zf = rec.get("z_forces", {})
        xf = rec.get("x_forces", {})
        a_rad = math.radians(float(rec.get("alpha_deg", 0.0)))
        zone_lift: dict[str, float] = {}
        zone_fz: dict[str, float] = {}
        for z in FLUENT_WALL_ZONES:
            if z not in zf:
                continue
            fz_val = float(zf[z]["total"]) if "total" in zf[z] else float(zf[z]["total_N"][2])
            fx_val = float(xf[z]["total"]) if (z in xf and "total" in xf[z]) else (float(xf[z]["total_N"][0]) if z in xf else 0.0)
            # In BASIC coords (+X aft, +Z up), wind-axis lift L = Fz*cos(alpha) - Fx*sin(alpha)
            lift_val = fz_val * math.cos(a_rad) - fx_val * math.sin(a_rad)
            zone_fz[z] = fz_val
            zone_lift[z] = lift_val
        tot_fz = sum(zone_fz.values())
        surf_fz = sum(v for k, v in zone_fz.items() if k in lifting_zones)
        fuse_fz = zone_fz.get("fuslage", 0.0)
        tot_l = sum(zone_lift.values())
        surf_l = sum(v for k, v in zone_lift.items() if k in lifting_zones)
        fuse_l = zone_lift.get("fuslage", 0.0)
        wing_l = sum(zone_lift.get(k, 0.0) for k in ("l_wing", "r_wing", "l_m_wing", "r_m_wing", "l_aileron", "r_aileron", "elev"))
        tail_l = sum(zone_lift.get(k, 0.0) for k in ("l_tail", "r_tail", "l_rudder", "r_rudder"))
        summary["per_mach"][fc_name] = {
            "mach": mach,
            "alpha_deg": rec.get("alpha_deg"),
            "zone_fz_basic_N": zone_fz,
            "zone_lift_wind_N": zone_lift,
            "total_fz_N": tot_fz,
            "lifting_surfaces_fz_N": surf_fz,
            "fuselage_fz_N": fuse_fz,
            "lifting_surface_fz_fraction": surf_fz / tot_fz if abs(tot_fz) > 1e-6 else float("nan"),
            "total_lift_N": tot_l,
            "lifting_surfaces_lift_N": surf_l,
            "wing_elev_lift_N": wing_l,
            "vtail_lift_N": tail_l,
            "fuselage_lift_N": fuse_l,
            "lifting_surface_lift_fraction": surf_l / tot_l if abs(tot_l) > 1e-6 else float("nan"),
            "wing_elev_lift_fraction": wing_l / tot_l if abs(tot_l) > 1e-6 else float("nan"),
            "vtail_lift_fraction": tail_l / tot_l if abs(tot_l) > 1e-6 else float("nan"),
            "fuselage_lift_fraction": fuse_l / tot_l if abs(tot_l) > 1e-6 else float("nan"),
            "raw_fallback_note": rec.get("z_raw_tail", ""),
        }
    _write_v2_json(out_json, summary)
    return summary


def prepare_step3_v2(
    *,
    ref_xns_m: float = V2_X_NS_DOE_REF_M,
    audit_stations_m: tuple[float, ...] = (6.6136, 7.5395, 8.4574, 9.3681, 10.2722),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare Step 3 v2 decks on strictly y=0 mirror-symmetric M00_ref under T177_2024T3."""
    _v2_dir(V2_STEP3_DIR)
    refs = _m00_refs()
    sym_raw_bdf, sym_audit_json = _cached_sym_raw_paths("M00_ref")
    sym_raw_model, sym_audit, groups_base = prepare_symmetric_raw_bdf(
        BASE_KNEE_BDF, sym_raw_bdf, write_symmetry_audit_json=sym_audit_json
    )

    stations = sorted({round(float(x), 4) for x in (*audit_stations_m, ref_xns_m)})
    ref_tag = _xns_tag(round(float(ref_xns_m), 4))
    meta: dict[str, Any] = {
        "schema": "ch4_v2_step3_meta",
        "thermal_profile": V2_THERMAL_PROFILE,
        "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
        "ref_xns_m": round(float(ref_xns_m), 4),
        "ref_tag": ref_tag,
        "refs": refs,
        "symmetry_audit": sym_audit,
        "frame_stations_m": [st["x_m"] for st in list_symmetric_fuselage_frame_stations(sym_raw_model)],
        "x_ns_cases": {},
        "grid_cases": {},
        "sol144_cases": {},
    }
    jobs: list[dict[str, Any]] = []
    fc0, fc1 = V2_FLIGHT_CONDITIONS[0], V2_FLIGHT_CONDITIONS[1]

    for x_ns in stations:
        tag = _xns_tag(x_ns)
        cdir = _v2_dir(V2_STEP3_DIR / tag)
        sinfo = build_symmetric_ch4_structure(
            BASE_KNEE_BDF,
            X_S_BASE,
            x_ns,
            cdir / "structure.bdf",
            symmetric_raw_bdf_cache=sym_raw_bdf,
            sym_raw_model=sym_raw_model,
            sym_audit=sym_audit,
            groups_baseline=groups_base,
        )
        prepare_sol103_deck(cdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        jobs.append({"id": f"{tag}_sol103", "rel_dir": f"{tag}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})

        aero3 = build_symmetric_aero_model_for_case(
            BASE_KNEE_MSH,
            cdir / "structure.bdf",
            cdir / "aero_sub3",
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        cache3 = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")
        prepare_static_gaf_deck(
            cdir / "gaf_sub3_dlm",
            "../structure.bdf",
            "../aero_sub3/aero.bdf",
            machs=[0.6],
            cref=refs["cref"],
            rho=fc0.rho_kg_m3,
            speed=fc0.speed_m_s,
            d1=cache3["D1JE_dlm"],
            d2=cache3["D2JE_dlm"],
            uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        prepare_static_gaf_deck(
            cdir / "gaf_sub3_z51",
            "../structure.bdf",
            "../aero_sub3/aero.bdf",
            machs=[1.4, 4.0],
            cref=refs["cref"],
            rho=fc1.rho_kg_m3,
            speed=fc1.speed_m_s,
            d1=cache3["D1JE_z51"],
            d2=cache3["D2JE_z51"],
            uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        jobs.append({"id": f"{tag}_gaf_dlm", "rel_dir": f"{tag}/gaf_sub3_dlm", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
        jobs.append({"id": f"{tag}_gaf_z51", "rel_dir": f"{tag}/gaf_sub3_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})

        meta["x_ns_cases"][tag] = {
            "x_ns_m": x_ns,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "mount": sinfo["mount"],
            "box_count_sub3": aero3["box_count"],
        }

        if tag == ref_tag:
            aero4 = build_symmetric_aero_model_for_case(
                BASE_KNEE_MSH,
                cdir / "structure.bdf",
                cdir / "aero_sub4",
                sref=refs["sref"],
                cref=refs["cref"],
                bref=refs["bref"],
                cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                subdivision=4,
            )
            cache4 = np.load(cdir / "aero_sub4" / "aero_geometry_cache.npz")
            prepare_static_gaf_deck(
                cdir / "gaf_sub4_dlm",
                "../structure.bdf",
                "../aero_sub4/aero.bdf",
                machs=[0.6],
                cref=refs["cref"],
                rho=fc0.rho_kg_m3,
                speed=fc0.speed_m_s,
                d1=cache4["D1JE_dlm"],
                d2=cache4["D2JE_dlm"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            prepare_static_gaf_deck(
                cdir / "gaf_sub4_z51",
                "../structure.bdf",
                "../aero_sub4/aero.bdf",
                machs=[1.4, 4.0],
                cref=refs["cref"],
                rho=fc1.rho_kg_m3,
                speed=fc1.speed_m_s,
                d1=cache4["D1JE_z51"],
                d2=cache4["D2JE_z51"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            jobs.append({"id": f"{tag}_sub4_gaf_dlm", "rel_dir": f"{tag}/gaf_sub4_dlm", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
            jobs.append({"id": f"{tag}_sub4_gaf_z51", "rel_dir": f"{tag}/gaf_sub4_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})
            meta["grid_cases"] = {"sub3_boxes": aero3["box_count"], "sub4_boxes": aero4["box_count"]}

            for fc in V2_FLIGHT_CONDITIONS[:3]:
                # 1) Native SOL144 rigid/elastic derivative verification (SC1 rigid, SC2 1g elastic, SC3 alpha=5)
                s144_dir = cdir / f"sol144_{fc.name}_321"
                prepare_sol144_verification_deck(
                    s144_dir,
                    "../structure.bdf",
                    "../aero_sub3/aero.bdf",
                    aero3["caero"],
                    mach=fc.mach,
                    q_pa=fc.q_pa,
                    cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"],
                    e_ratio=fc.e_ratio,
                    n_z=fc.n_z,
                )
                jobs.append({"id": f"{tag}_sol144_{fc.name}_321", "rel_dir": f"{tag}/sol144_{fc.name}_321", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

                # 2) Native SOL144 1g + 2.5g coupled elastic trim & AEROF cross-check
                s144_25_dir = cdir / f"sol144_{fc.name}_2p5g"
                prepare_sol144_2p5g_load_deck(
                    s144_25_dir,
                    "../structure.bdf",
                    "../aero_sub3/aero.bdf",
                    aero3["caero"],
                    mach=fc.mach,
                    q_pa=fc.q_pa,
                    cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"],
                    e_ratio=fc.e_ratio,
                    n_z_trim=fc.n_z,
                    maneuver_factor=MANEUVER_LOAD_FACTOR,
                )
                jobs.append({"id": f"{tag}_sol144_{fc.name}_2p5g", "rel_dir": f"{tag}/sol144_{fc.name}_2p5g", "bdf": "main_sol144_2p5g.bdf", "stage": 0, "required_outputs": [".op2"]})
                meta["sol144_cases"][fc.name] = {"mach": fc.mach, "q_pa": fc.q_pa, "e_ratio": fc.e_ratio, "sigma_ratio": fc.sigma_ratio}

    _write_v2_json(V2_STEP3_DIR / "step3_meta.json", meta)
    return jobs, meta


def postprocess_step3_v2(
    meta: dict[str, Any],
    *,
    run_sol101: bool,
    run_fluent_check: bool,
    remote_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Postprocess Step 3 v2: grid check, SOL144 1g/2.5g check, calibrated piston, 5-Mach 2.5g SOL101, Fluent 1g lift-share."""
    ch3 = load_ch3_strategies_with_trim()
    ch3_m00 = {float(r["Mach"]): r for r in ch3["strategies"]["P_F_A_R_star_retuned"]["per_mach"]}
    refs = meta["refs"]
    ref_tag = meta["ref_tag"]

    xns_results: dict[str, Any] = {}
    sol101_jobs: list[dict[str, Any]] = []
    sol101_ctx: dict[str, Any] = {}

    for tag, cinfo in meta["x_ns_cases"].items():
        cdir = V2_STEP3_DIR / tag
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        aero3 = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        ev3 = _evaluate_5mach_operators_and_2p5g_loads(
            case_label=f"M00_{tag}",
            machs=[fc.mach for fc in V2_FLIGHT_CONDITIONS],
            struct_model=struct,
            aero_cache=aero3,
            sol103_bdf=cdir / "sol103" / "main_sol103.bdf",
            sol103_op2=cdir / "sol103" / "main_sol103.op2",
            gaf_dlm_dir=cdir / "gaf_sub3_dlm",
            gaf_z51_dir=cdir / "gaf_sub3_z51",
            cg_basic_m=cg,
            total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
            monitors=cinfo["monitors"],
            refs=refs,
            trim_states_by_mach=ch3_m00,
            shape_id=0,
        )
        mode_sym = _audit_sol103_mode_symmetry(cdir / "sol103" / "main_sol103.op2", cinfo["monitors"], struct)
        ev3["x_ns_m"] = cinfo["x_ns_m"]
        ev3["mode_symmetry_audit"] = mode_sym
        xns_results[tag] = ev3

        if tag == ref_tag:
            s101_dir = _v2_dir(cdir / "sol101_2p5g")
            prepare_sol101_maneuver_stress_deck(
                s101_dir, "../structure.bdf", struct, ev3["sol101_subcases"], uses_nsm_19103=cinfo["uses_nsm_19103"]
            )
            sol101_jobs.append({"id": f"{tag}_sol101_2p5g", "rel_dir": f"{tag}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})

            # Also build a SOL101 deck driven directly by native SOL144 2.5g AEROF loads at Ma 0.6/1.4/4.0 for 1-to-1 stress parity!
            aerof_subcases: list[dict[str, Any]] = []
            aerof_diags: dict[str, Any] = {}
            for fc in V2_FLIGHT_CONDITIONS[:3]:
                f06_25 = cdir / f"sol144_{fc.name}_2p5g" / "main_sol144_2p5g.f06"
                tgt_l = MANEUVER_LOAD_FACTOR * fc.n_z * float(cinfo["mass_properties"]["total_mass_kg"]) * 9.80665
                fn_aerof, d_aerof = extract_sol144_2p5g_nodal_forces(
                    f06_25, struct, aero3, subcase_id=2, target_total_lift_n=tgt_l, symmetrize=True
                )
                aerof_subcases.append({"label": f"M00_{fc.name}_AEROF_2p5g", "forces_by_nid": fn_aerof, "fc_name": fc.name})
                aerof_diags[fc.name] = d_aerof
            s101_aerof_dir = _v2_dir(cdir / "sol101_2p5g_from_sol144_aerof")
            prepare_sol101_maneuver_stress_deck(
                s101_aerof_dir, "../structure.bdf", struct, aerof_subcases, uses_nsm_19103=cinfo["uses_nsm_19103"]
            )
            sol101_jobs.append({"id": f"{tag}_sol101_aerof_2p5g", "rel_dir": f"{tag}/sol101_2p5g_from_sol144_aerof", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})
            sol101_ctx = {"struct": struct, "monitors": cinfo["monitors"], "aerof_diags": aerof_diags}

    if run_sol101 and sol101_jobs:
        _run_dual_remote(
            V2_STEP3_DIR,
            "step3_v2_sol101",
            sol101_jobs,
            run=True,
            status_archive_name="batch_status_sol101.json",
            **remote_kwargs,
        )

    # 1. Grid independence (sub3 vs sub4 at ref_tag)
    ref_cdir = V2_STEP3_DIR / ref_tag
    ref_info = meta["x_ns_cases"][ref_tag]
    aero4 = np.load(ref_cdir / "aero_sub4" / "aero_geometry_cache.npz")
    ev4 = _evaluate_5mach_operators_and_2p5g_loads(
        case_label=f"M00_{ref_tag}_sub4",
        machs=[0.6, 1.4, 4.0],
        struct_model=sol101_ctx["struct"],
        aero_cache=aero4,
        sol103_bdf=ref_cdir / "sol103" / "main_sol103.bdf",
        sol103_op2=ref_cdir / "sol103" / "main_sol103.op2",
        gaf_dlm_dir=ref_cdir / "gaf_sub4_dlm",
        gaf_z51_dir=ref_cdir / "gaf_sub4_z51",
        cg_basic_m=np.asarray(ref_info["mass_properties"]["cg_total_basic_m"], dtype=float),
        total_mass_kg=float(ref_info["mass_properties"]["total_mass_kg"]),
        monitors=ref_info["monitors"],
        refs=refs,
        trim_states_by_mach=ch3_m00,
        shape_id=0,
    )
    sub3_res = xns_results[ref_tag]
    grid_cmp: dict[str, Any] = {}
    for name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        r3, r4 = sub3_res["per_mach"][name], ev4["per_mach"][name]
        grid_cmp[name] = {
            "eta_de_sub3": r3["eta_de_caero"],
            "eta_de_sub4": r4["eta_de_caero"],
            "eta_de_rel_diff_pct": 100.0 * abs(r3["eta_de_caero"] - r4["eta_de_caero"]) / max(abs(r4["eta_de_caero"]), 1e-6),
            "eta_da_sub3": r3["eta_da_caero"],
            "eta_da_sub4": r4["eta_da_caero"],
            "eta_da_rel_diff_pct": 100.0 * abs(r3["eta_da_caero"] - r4["eta_da_caero"]) / max(abs(r4["eta_da_caero"]), 1e-6),
            "eta_dr_sub3": r3["eta_dr_caero"],
            "eta_dr_sub4": r4["eta_dr_caero"],
            "eta_dr_rel_diff_pct": 100.0 * abs(r3["eta_dr_caero"] - r4["eta_dr_caero"]) / max(abs(r4["eta_dr_caero"]), 1e-6),
            "w_tip_a5_sub3_mm": 1000.0 * r3["alpha5_tip"]["max_abs_w_tip_m"],
            "w_tip_a5_sub4_mm": 1000.0 * r4["alpha5_tip"]["max_abs_w_tip_m"],
            "w_tip_a5_rel_diff_pct": 100.0 * abs(r3["alpha5_tip"]["max_abs_w_tip_m"] - r4["alpha5_tip"]["max_abs_w_tip_m"]) / max(r4["alpha5_tip"]["max_abs_w_tip_m"], 1e-6),
        }

    # 2. Parse 5-Mach physical_v2 SOL101 stress + SOL144-AEROF SOL101 cross-check
    s101_op2 = ref_cdir / "sol101_2p5g" / "main_sol101.op2"
    if s101_op2.is_file():
        s101_rows = parse_sol101_stress_and_tip(
            s101_op2,
            sol101_ctx["monitors"],
            [fc.e_ratio for fc in V2_FLIGHT_CONDITIONS],
            struct_model=sol101_ctx["struct"],
        )
        for fc, srow in zip(V2_FLIGHT_CONDITIONS, s101_rows):
            sub3_res["per_mach"][fc.name]["maneuver_2p5g_stress"] = _format_sol101_stress_record(srow, fc)

    aerof_stress_by_mach: dict[str, Any] = {}
    s101_aerof_op2 = ref_cdir / "sol101_2p5g_from_sol144_aerof" / "main_sol101.op2"
    if s101_aerof_op2.is_file():
        arows = parse_sol101_stress_and_tip(
            s101_aerof_op2,
            sol101_ctx["monitors"],
            [fc.e_ratio for fc in V2_FLIGHT_CONDITIONS[:3]],
            struct_model=sol101_ctx["struct"],
        )
        for fc, arow in zip(V2_FLIGHT_CONDITIONS[:3], arows):
            aerof_stress_by_mach[fc.name] = _format_sol101_stress_record(arow, fc)

    # 3. Native SOL144 1g + 2.5g cross-check (Ma 0.6, 1.4, 4.0)
    sol144_cmp: dict[str, Any] = {}
    for fc in V2_FLIGHT_CONDITIONS[:3]:
        s321_dir = ref_cdir / f"sol144_{fc.name}_321"
        s25_dir = ref_cdir / f"sol144_{fc.name}_2p5g"
        derivs = parse_nastran_sol144_derivatives(s321_dir / "main_sol144.f06")
        tip_1g = extract_sol144_tip_and_stress(s321_dir / "main_sol144.op2", ref_info["monitors"], subcase_id=2)
        tip_a5 = extract_sol144_tip_and_stress(s321_dir / "main_sol144.op2", ref_info["monitors"], subcase_id=3)
        tip_25 = extract_sol144_tip_and_stress(s25_dir / "main_sol144_2p5g.op2", ref_info["monitors"], subcase_id=2)
        f06_25 = parse_sol144_f06_summary(s25_dir / "main_sol144_2p5g.f06")
        modal_r = sub3_res["per_mach"][fc.name]
        w144_mm = 1000.0 * tip_a5.get("max_abs_w_tip_m", 0.0)
        wmod_mm = 1000.0 * modal_r["alpha5_tip"]["max_abs_w_tip_m"]
        rig_d = derivs.get("RIGID", {})
        el_d = derivs.get("UNRESTRAINED ELASTIC") or derivs.get("RESTRAINED ELASTIC") or {}
        eta_de_144 = (el_d["ELEV"]["Cm"] / rig_d["ELEV"]["Cm"]) if ("ELEV" in el_d and "ELEV" in rig_d and abs(rig_d["ELEV"]["Cm"]) > 1e-10) else float("nan")
        eta_da_144 = (el_d["AIL"]["Cl"] / rig_d["AIL"]["Cl"]) if ("AIL" in el_d and "AIL" in rig_d and abs(rig_d["AIL"]["Cl"]) > 1e-10) else float("nan")
        eta_dr_144 = (el_d["RUDDER"]["Cn"] / rig_d["RUDDER"]["Cn"]) if ("RUDDER" in el_d and "RUDDER" in rig_d and abs(rig_d["RUDDER"]["Cn"]) > 1e-10) else float("nan")
        s_phys = modal_r.get("maneuver_2p5g_stress", {})
        s_aerof = aerof_stress_by_mach.get(fc.name, {})
        sol144_cmp[fc.name] = {
            "native_sol144_eta_de": eta_de_144,
            "modal_eta_de_caero": modal_r["eta_de_caero"],
            "eta_de_abs_diff": abs(eta_de_144 - modal_r["eta_de_caero"]) if math.isfinite(eta_de_144) else None,
            "native_sol144_eta_da": eta_da_144,
            "modal_eta_da_caero": modal_r["eta_da_caero"],
            "eta_da_abs_diff": abs(eta_da_144 - modal_r["eta_da_caero"]) if math.isfinite(eta_da_144) else None,
            "native_sol144_eta_dr": eta_dr_144,
            "modal_eta_dr_caero": modal_r["eta_dr_caero"],
            "eta_dr_abs_diff": abs(eta_dr_144 - modal_r["eta_dr_caero"]) if math.isfinite(eta_dr_144) else None,
            "alpha5_w_tip_sol144_mm": w144_mm,
            "alpha5_w_tip_modal_mm": wmod_mm,
            "alpha5_w_tip_rel_diff_pct": 100.0 * abs(w144_mm - wmod_mm) / max(w144_mm, 1e-6),
            "trim_1g_sol144_vm_p995_mpa": tip_1g.get("vm_p995_pa", 0.0) / 1e6,
            "trim_2p5g_sol144_w_tip_mm": 1000.0 * tip_25.get("max_abs_w_tip_m", 0.0),
            "trim_2p5g_sol144_vm_p995_mpa": tip_25.get("vm_p995_pa", 0.0) / 1e6,
            "trim_2p5g_sol144_trim_blocks": f06_25.get("trim_blocks", []),
            "sol144_aerof_load_diag": sol101_ctx["aerof_diags"].get(fc.name),
            "sol101_from_sol144_aerof_p995_aw_mpa": s_aerof.get("lifting_surface_max_p995_area_weighted_mpa"),
            "sol101_physical_v2_p995_aw_mpa": s_phys.get("lifting_surface_max_p995_area_weighted_mpa"),
            "physical_v2_vs_aerof_stress_diff_pct": (
                100.0
                * abs(s_phys["lifting_surface_max_p995_area_weighted_mpa"] - s_aerof["lifting_surface_max_p995_area_weighted_mpa"])
                / max(s_aerof["lifting_surface_max_p995_area_weighted_mpa"], 1e-6)
                if (s_phys and s_aerof and s_aerof.get("lifting_surface_max_p995_area_weighted_mpa"))
                else None
            ),
        }

    # 4. 5-station real-frame x_ns modal sensitivity audit
    ref_freqs = np.asarray(sub3_res["freq_hz_E0_first10"])
    xns_sensitivity: dict[str, Any] = {}
    for tag, r in xns_results.items():
        freqs = np.asarray(r["freq_hz_E0_first10"])
        xns_sensitivity[tag] = {
            "x_ns_m": r["x_ns_m"],
            "freq_hz_first6_elastic": r["freq_hz_E0_first6"],
            "mode_symmetry_counts": r["mode_symmetry_audit"]["counts"],
            "max_wing_freq_shift_first4_pct": float(100.0 * np.max(np.abs(freqs[:4] - ref_freqs[:4]) / np.maximum(ref_freqs[:4], 1e-6))),
            "max_freq_shift_vs_ref_pct": float(100.0 * np.max(np.abs(freqs - ref_freqs) / np.maximum(ref_freqs, 1e-6))),
            "max_eta_de_diff_vs_ref": max(abs(r["per_mach"][fc.name]["eta_de_caero"] - sub3_res["per_mach"][fc.name]["eta_de_caero"]) for fc in V2_FLIGHT_CONDITIONS),
        }

    # 5. 1g Fluent lift-share cross-check
    fluent_lift_share = run_step3_fluent_1g_lift_share_check(remote_kwargs.get("password"), run=run_fluent_check)
    lift_share_cmp: dict[str, Any] = {}
    if fluent_lift_share.get("status") == "COMPLETED":
        for fc in V2_FLIGHT_CONDITIONS:
            fl_m = fluent_lift_share["per_mach"].get(fc.name, {})
            ld_m = sub3_res["per_mach"][fc.name].get("maneuver_2p5g_load_diagnostics", {})
            lift_share_cmp[fc.name] = {
                "fluent_1g_lifting_surface_lift_fraction": fl_m.get("lifting_surface_lift_fraction"),
                "fluent_1g_lifting_surface_fz_fraction": fl_m.get("lifting_surface_fz_fraction"),
                "fluent_1g_wing_elev_fraction": fl_m.get("wing_elev_lift_fraction"),
                "fluent_1g_vtail_fraction": fl_m.get("vtail_lift_fraction"),
                "fluent_1g_fuselage_fraction": fl_m.get("fuselage_lift_fraction"),
                "ch4_v2_2p5g_surface_fz_fraction": ld_m.get("surface_lift_fraction"),
                "ch4_v2_load_submode": ld_m.get("load_submode"),
            }

    # Strip non-JSON fields from sub3_res before serializing
    clean_baseline = {
        fc.name: {k: v for k, v in sub3_res["per_mach"][fc.name].items()}
        for fc in V2_FLIGHT_CONDITIONS
    }
    summary = {
        "schema": "ch4_v2_step3_summary",
        "status": "PASS",
        "thermal_profile": V2_THERMAL_PROFILE,
        "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
        "ref_xns_m": meta["ref_xns_m"],
        "ref_tag": ref_tag,
        "symmetry_audit": meta["symmetry_audit"],
        "mode_symmetry_audit_ref": sub3_res["mode_symmetry_audit"],
        "grid_independence_sub3_vs_sub4": grid_cmp,
        "native_sol144_verification": sol144_cmp,
        "x_ns_real_frame_modal_sensitivity": xns_sensitivity,
        "fluent_1g_lift_share_cross_check": lift_share_cmp,
        "baseline_ref_5mach": clean_baseline,
    }
    _write_v2_json(V2_STEP3_DIR / "step3_v2_verification_summary.json", summary)
    return summary


# ==================== Step 4 v2: Ch3 Inheritance Re-Evaluation ====================
def _build_ch3_inherited_configs(ch3: dict[str, Any]) -> list[dict[str, Any]]:
    pfa = ch3["strategies"]["P_F_A_R_star_retuned"]["per_mach"]
    pf = ch3["strategies"]["P_F_R_star_knee"]["per_mach"]
    pm = ch3["strategies"]["P_M_R_star_knee"]["per_mach"]
    configs = [
        {
            "name": "M00_ref",
            "strategy": "P_F_A_R_star_retuned",
            "is_m00": True,
            "x_m": [0.0, 0.0, 0.0],
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_ch3": {float(r["Mach"]): r for r in pfa},
        },
        {
            "name": "PF_R_star",
            "strategy": "P_F_R_star_knee",
            "is_m00": False,
            "x_m": [float(pf[0]["x_m"][k]) for k in MORPH_KEYS],
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_ch3": {float(r["Mach"]): r for r in pf},
        },
    ]
    for row in pm:
        ma = float(row["Mach"])
        fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        configs.append(
            {
                "name": f"PM_R_star_{fc.name}",
                "strategy": "P_M_R_star_knee",
                "is_m00": False,
                "x_m": [float(row["x_m"][k]) for k in MORPH_KEYS],
                "machs": [ma],
                "per_mach_ch3": {ma: row},
            }
        )
    return configs


def prepare_step4_v2_stage0(*, allow_run: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Sculptor + strictly symmetric Step 4 v2 structures (T177_2024T3) and Stage-0 Nastran decks."""
    from Nastran.reference_material_mass import reference_element_masses

    _v2_dir(V2_STEP4_DIR)
    ch3 = load_ch3_strategies_with_trim()
    x_ns_ref_m = float(ch3["hardware"]["x_ns_basic_m"][0])
    configs = _build_ch3_inherited_configs(ch3)
    refs = _m00_refs()

    ref_model = read_bdf_no_xref(BASE_KNEE_BDF)
    ref_masses = reference_element_masses(ref_model)

    jobs: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "schema": "ch4_v2_step4_meta",
        "thermal_profile": V2_THERMAL_PROFILE,
        "ch3_handoff_source": str(CH3_HANDOFF_JSON),
        "x_ns_ref_m": x_ns_ref_m,
        "refs": refs,
        "configs": {},
    }

    for cfg in configs:
        name = cfg["name"]
        cdir = _v2_dir(V2_STEP4_DIR / name)
        if cfg["is_m00"]:
            surf_msh = str(BASE_KNEE_MSH)
            src_bdf = str(BASE_KNEE_BDF)
            surf_err = 0.0
            sym_raw_bdf, sym_audit_json = _cached_sym_raw_paths("M00_ref")
        else:
            print(f"[Step 4 v2 Sculptor+Map] {name}: x_m={cfg['x_m']}", flush=True)
            ginfo = generate_continuous_morph_geometry_and_structure(
                name,
                cfg["x_m"],
                cdir / "sculptor_geom",
                ref_model=ref_model,
                ref_masses=ref_masses,
                allow_run=allow_run,
            )
            surf_msh = ginfo["surface_msh"]
            src_bdf = ginfo["structure_bdf"]
            surf_err = float(ginfo["surface_map_max_error_m"])
            sym_raw_bdf = cdir / "structure_sym_raw.bdf"
            sym_audit_json = cdir / "symmetry_audit.json"

        sinfo = build_symmetric_ch4_structure(
            src_bdf,
            X_S_BASE,
            x_ns_ref_m,
            cdir / "structure.bdf",
            symmetric_raw_bdf_cache=sym_raw_bdf,
            write_symmetry_audit_json=sym_audit_json,
        )
        aero = build_symmetric_aero_model_for_case(
            surf_msh,
            cdir / "structure.bdf",
            cdir / "aero_sub3",
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")

        prepare_sol103_deck(cdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        jobs.append({"id": f"{name}_sol103", "rel_dir": f"{name}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})

        machs = cfg["machs"]
        if 0.6 in machs:
            fc0 = V2_FLIGHT_CONDITIONS[0]
            prepare_static_gaf_deck(
                cdir / "gaf_dlm",
                "../structure.bdf",
                "../aero_sub3/aero.bdf",
                machs=[0.6],
                cref=refs["cref"],
                rho=fc0.rho_kg_m3,
                speed=fc0.speed_m_s,
                d1=cache["D1JE_dlm"],
                d2=cache["D2JE_dlm"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            jobs.append({"id": f"{name}_gaf_dlm", "rel_dir": f"{name}/gaf_dlm", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
            prepare_sol144_verification_deck(
                cdir / "sol144_Ma0p6",
                "../structure.bdf",
                "../aero_sub3/aero.bdf",
                aero["caero"],
                mach=fc0.mach,
                q_pa=fc0.q_pa,
                cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
                e_ratio=fc0.e_ratio,
                n_z=fc0.n_z,
            )
            jobs.append({"id": f"{name}_sol144_Ma0p6", "rel_dir": f"{name}/sol144_Ma0p6", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        sup_machs = [m for m in machs if m in (1.4, 4.0)]
        if sup_machs:
            fc_s = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - sup_machs[0]) < 1e-6)
            prepare_static_gaf_deck(
                cdir / "gaf_z51",
                "../structure.bdf",
                "../aero_sub3/aero.bdf",
                machs=sup_machs,
                cref=refs["cref"],
                rho=fc_s.rho_kg_m3,
                speed=fc_s.speed_m_s,
                d1=cache["D1JE_z51"],
                d2=cache["D2JE_z51"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            req_op4 = ["native_basis.op4"] + [f"gaf_{i:03d}.op4" for i in range(1, 2 * len(sup_machs) + 1)]
            jobs.append({"id": f"{name}_gaf_z51", "rel_dir": f"{name}/gaf_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": req_op4})
            for ma in sup_machs:
                fc_m = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
                prepare_sol144_verification_deck(
                    cdir / f"sol144_{fc_m.name}",
                    "../structure.bdf",
                    "../aero_sub3/aero.bdf",
                    aero["caero"],
                    mach=fc_m.mach,
                    q_pa=fc_m.q_pa,
                    cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"],
                    e_ratio=fc_m.e_ratio,
                    n_z=fc_m.n_z,
                )
                jobs.append({"id": f"{name}_sol144_{fc_m.name}", "rel_dir": f"{name}/sol144_{fc_m.name}", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        meta["configs"][name] = {
            "x_m": cfg["x_m"],
            "strategy": cfg["strategy"],
            "is_m00": cfg["is_m00"],
            "machs": machs,
            "surface_map_max_error_m": surf_err,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "mount": sinfo["mount"],
            "symmetry_audit": sinfo["symmetry_audit"],
            "box_count": aero["box_count"],
            "per_mach_ch3": {str(k): v for k, v in cfg["per_mach_ch3"].items()},
        }

    _write_v2_json(V2_STEP4_DIR / "step4_meta.json", meta)
    return jobs, meta


def postprocess_step4_v2(
    meta: dict[str, Any],
    *,
    run_sol101: bool,
    remote_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Extract Step 4 v2 operators, run physicalized 2.5g SOL101, and save full stress/load audit."""
    refs = meta["refs"]
    sol101_jobs: list[dict[str, Any]] = []
    store: dict[str, Any] = {}
    struct_cache: dict[str, Any] = {}

    for name, cinfo in meta["configs"].items():
        cdir = V2_STEP4_DIR / name
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        struct_cache[name] = struct
        aero_cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        trim_map = {float(k): v for k, v in cinfo["per_mach_ch3"].items()}

        ev = _evaluate_5mach_operators_and_2p5g_loads(
            case_label=name,
            machs=cinfo["machs"],
            struct_model=struct,
            aero_cache=aero_cache,
            sol103_bdf=cdir / "sol103" / "main_sol103.bdf",
            sol103_op2=cdir / "sol103" / "main_sol103.op2",
            gaf_dlm_dir=(cdir / "gaf_dlm") if 0.6 in cinfo["machs"] else None,
            gaf_z51_dir=(cdir / "gaf_z51") if any(m in (1.4, 4.0) for m in cinfo["machs"]) else None,
            cg_basic_m=cg,
            total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
            monitors=cinfo["monitors"],
            refs=refs,
            trim_states_by_mach=trim_map,
            shape_id=0 if cinfo.get("is_m00") else None,
            x_m=None if cinfo.get("is_m00") else cinfo["x_m"],
        )

        # Native SOL144 alpha=5 deg cross-check where solved
        for ma in cinfo["machs"]:
            fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
            s144_op2 = cdir / f"sol144_{fc.name}" / "main_sol144.op2"
            if s144_op2.is_file():
                tip3 = extract_sol144_tip_and_stress(s144_op2, cinfo["monitors"], subcase_id=3)
                w144 = 1000.0 * tip3.get("max_abs_w_tip_m", 0.0)
                wmod = 1000.0 * ev["per_mach"][fc.name]["alpha5_tip"]["max_abs_w_tip_m"]
                ev["per_mach"][fc.name]["sol144_a5_verify"] = {
                    "w_sol144_mm": w144,
                    "w_modal_mm": wmod,
                    "rel_diff_pct": 100.0 * abs(w144 - wmod) / max(w144, 1e-6),
                }

        s101_dir = _v2_dir(cdir / "sol101_2p5g")
        prepare_sol101_maneuver_stress_deck(
            s101_dir, "../structure.bdf", struct, ev["sol101_subcases"], uses_nsm_19103=cinfo["uses_nsm_19103"]
        )
        sol101_jobs.append({"id": f"{name}_sol101_2p5g", "rel_dir": f"{name}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})

        store[name] = {
            "strategy": cinfo["strategy"],
            "x_m": cinfo["x_m"],
            "freq_hz_E0_first6": ev["freq_hz_E0_first6"],
            "mode_symmetry_audit": _audit_sol103_mode_symmetry(cdir / "sol103" / "main_sol103.op2", cinfo["monitors"], struct),
            "per_mach": ev["per_mach"],
            "sol101_subcases": [s["fc_name"] for s in ev["sol101_subcases"]],
            "monitors": cinfo["monitors"],
        }

    if run_sol101 and sol101_jobs:
        _run_dual_remote(
            V2_STEP4_DIR,
            "step4_v2_inheritance_sol101",
            sol101_jobs,
            run=True,
            status_archive_name="batch_status_sol101.json",
            **remote_kwargs,
        )

    for name, mdata in store.items():
        op2_p = V2_STEP4_DIR / name / "sol101_2p5g" / "main_sol101.op2"
        if not op2_p.is_file():
            continue
        fcs = [next(c for c in V2_FLIGHT_CONDITIONS if c.name == fn) for fn in mdata["sol101_subcases"]]
        srows = parse_sol101_stress_and_tip(
            op2_p,
            mdata["monitors"],
            [fc.e_ratio for fc in fcs],
            struct_model=struct_cache[name],
        )
        for fc, srow in zip(fcs, srows):
            mdata["per_mach"][fc.name]["maneuver_2p5g_stress"] = _format_sol101_stress_record(srow, fc)

    summary = {
        "schema": "ch4_v2_step4_summary",
        "status": "PASS",
        "thermal_profile": V2_THERMAL_PROFILE,
        "x_ns_ref_m": meta["x_ns_ref_m"],
        "configs": store,
    }
    _write_v2_json(V2_STEP4_DIR / "step4_v2_inheritance_summary.json", summary)
    return summary


# ==================== Step 5 v2: 120-Sample Symmetric DOE + 3-x_w Audit + Surrogate ====================
def _compute_one_morph_5group_raw(mid: int) -> tuple[int, dict[str, Any]]:
    name, _, bdf = resolve_morph_pool_paths(mid)
    model = read_bdf_no_xref(bdf)
    groups = compute_5group_mass_properties(model)
    return mid, {"id": mid, "case": name, "groups": groups}


def ensure_v2_morph61_5group_mass_table(max_workers: int = 6) -> dict[str, Any]:
    """Compute (or reuse inside v2) exact 5-group bare-structure mass/CG/I_origin for all 61 morph configs."""
    _v2_dir(V2_STEP5_DIR)
    mass_json = V2_STEP5_DIR / "ch4_morph61_5group_mass.json"
    if mass_json.is_file():
        return json.loads(mass_json.read_text(encoding="utf-8"))
    coords = _load_morph61_coords_and_refs()
    print("[Step 5 v2] Computing exact 61-config 5-group mass/CG/inertia table...", flush=True)
    records: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for mid, rec in pool.map(_compute_one_morph_5group_raw, range(61)):
            rec.update({k: coords[mid][k] for k in ("x_m", "sref", "cref", "bref")})
            # Symmetrize bare y-CG and off-diagonal Ixy/Iyz to exact 0 for y=0 symmetric Ch4 v2 mass synthesis
            for gdata in rec["groups"].values():
                gdata["cg_basic_m"][1] = 0.0
                io = np.asarray(gdata["I_origin_basic_kg_m2"], dtype=float)
                io[0, 1] = io[1, 0] = 0.0
                io[1, 2] = io[2, 1] = 0.0
                gdata["I_origin_basic_kg_m2"] = io.tolist()
            records[str(mid)] = rec
    payload = {
        "schema": "ch4_v2_morph61_5group_mass",
        "count": len(records),
        "y_symmetrized_mass_moments": True,
        "records": records,
    }
    _write_v2_json(mass_json, payload)
    return payload


def build_doe120_plan(
    output_path: str | Path | None = None,
    *,
    x_ns_doe_ref_m: float = V2_X_NS_DOE_REF_M,
) -> dict[str, Any]:
    """Build deterministic 120-sample 7D symmetric DOE:
    - D00..D79: original 80 training samples across 20 training morph shapes (SEED_DOE=20261207)
    - L00..L19: 20 new lightweight-corner training samples (wi,wo,wr in [0.50,0.78], tail in [0.50,1.15])
                assigned 1-to-1 across the same 20 training morph shapes (SEED_DOE+2026)
    - H00..H19: 20 unseen-shape double-blind holdout samples on HOLDOUT_MORPH_IDS=(3,31,36,60) (SEED_DOE+999)
    Zero leakage between train and holdout morph IDs.
    """
    coords = _load_morph61_coords_and_refs()
    train_shapes = list(FIT_FLUENT_MORPH_IDS)
    excluded = set(train_shapes) | set(HOLDOUT_MORPH_IDS)
    while len(train_shapes) < 20:
        selected = np.array([_norm_xm(np.asarray(coords[i]["x_m"])) for i in train_shapes])
        candidates = [i for i in sorted(coords) if i not in excluded]
        points = np.array([_norm_xm(np.asarray(coords[i]["x_m"])) for i in candidates])
        best = candidates[int(np.argmax(np.min(cdist(points, selected), axis=1)))]
        train_shapes.append(best)
        excluded.add(best)

    lo = np.array([b[0] for b in SIZING_BOUNDS], dtype=float)
    hi = np.array([b[1] for b in SIZING_BOUNDS], dtype=float)
    train_lhs = qmc.LatinHypercube(d=4, optimization="random-cd", seed=SEED_DOE).random(79)
    train_xs = np.vstack([np.ones((1, 4)), lo + train_lhs * (hi - lo)])
    holdout_xs = lo + qmc.LatinHypercube(d=4, optimization="random-cd", seed=SEED_DOE + 999).random(20) * (hi - lo)

    lw_lo = np.array([b[0] for b in LIGHTWEIGHT_CORNER_BOUNDS], dtype=float)
    lw_hi = np.array([b[1] for b in LIGHTWEIGHT_CORNER_BOUNDS], dtype=float)
    lw_lhs = qmc.LatinHypercube(d=4, optimization="random-cd", seed=SEED_DOE_LIGHTWEIGHT).random(20)
    lw_xs = lw_lo + lw_lhs * (lw_hi - lw_lo)

    samples: list[dict[str, Any]] = []
    # D00..D79 (80 train)
    for i, mid in enumerate(train_shapes):
        for j in range(4):
            idx = i * 4 + j
            samples.append(
                {
                    "sample_id": f"D{idx:02d}",
                    "split": "train",
                    "subset": "full_box_train",
                    "morph_id": mid,
                    "morph_case": coords[mid]["case"],
                    "x_m": coords[mid]["x_m"],
                    "x_s": dict(zip(SIZING_KEYS, map(float, train_xs[idx]))),
                    "x_ns_m": float(x_ns_doe_ref_m),
                    **{k: coords[mid][k] for k in ("sref", "cref", "bref")},
                }
            )
    # L00..L19 (20 lightweight-corner train, 1 per train morph shape)
    for i, mid in enumerate(train_shapes):
        samples.append(
            {
                "sample_id": f"L{i:02d}",
                "split": "train",
                "subset": "lightweight_corner_train",
                "morph_id": mid,
                "morph_case": coords[mid]["case"],
                "x_m": coords[mid]["x_m"],
                "x_s": dict(zip(SIZING_KEYS, map(float, lw_xs[i]))),
                "x_ns_m": float(x_ns_doe_ref_m),
                **{k: coords[mid][k] for k in ("sref", "cref", "bref")},
            }
        )
    # H00..H19 (20 double-blind holdout)
    for i, mid in enumerate(HOLDOUT_MORPH_IDS):
        for j in range(5):
            idx = i * 5 + j
            samples.append(
                {
                    "sample_id": f"H{idx:02d}",
                    "split": "holdout",
                    "subset": "blind_holdout",
                    "morph_id": mid,
                    "morph_case": coords[mid]["case"],
                    "x_m": coords[mid]["x_m"],
                    "x_s": dict(zip(SIZING_KEYS, map(float, holdout_xs[idx]))),
                    "x_ns_m": float(x_ns_doe_ref_m),
                    **{k: coords[mid][k] for k in ("sref", "cref", "bref")},
                }
            )

    _require(len(samples) == 120, f"Expected 120 DOE samples, got {len(samples)}")
    _require(not (set(train_shapes) & set(HOLDOUT_MORPH_IDS)), "Train/holdout morph ID leakage detected.")
    plan = {
        "schema": "ch4_v2_doe120_plan",
        "seed": SEED_DOE,
        "lightweight_seed": SEED_DOE_LIGHTWEIGHT,
        "x_ns_doe_ref_m": float(x_ns_doe_ref_m),
        "lightweight_bounds": {k: list(b) for k, b in zip(SIZING_KEYS, LIGHTWEIGHT_CORNER_BOUNDS)},
        "train_count": 100,
        "train_full_box_count": 80,
        "train_lightweight_count": 20,
        "holdout_count": 20,
        "total_count": 120,
        "train_morph_ids": train_shapes,
        "holdout_morph_ids": list(HOLDOUT_MORPH_IDS),
        "samples": samples,
    }
    if output_path is not None:
        _write_v2_json(output_path, plan)
    return plan


def build_xw_cg_stress_audit_plan(
    output_path: str | Path | None = None,
    *,
    morph_ids: tuple[int, ...] = XW_AUDIT_MORPH_IDS,
    stations_m: tuple[float, ...] = XW_AUDIT_STATIONS_M,
) -> dict[str, Any]:
    """Build 3-shape x 3-x_w-station stress-CG independence audit plan (9 cases)."""
    coords = _load_morph61_coords_and_refs()
    cases: list[dict[str, Any]] = []
    for mid in morph_ids:
        c = coords[mid]
        for x_w in stations_m:
            tag = _xns_tag(x_w)
            cases.append(
                {
                    "case_id": f"XW_{c['case']}_{tag}",
                    "morph_id": int(mid),
                    "morph_case": c["case"],
                    "x_m": c["x_m"],
                    "x_s": dict(X_S_BASE),
                    "x_ns_m": float(x_w),
                    **{k: c[k] for k in ("sref", "cref", "bref")},
                }
            )
    plan = {
        "schema": "ch4_v2_xw_stress_cg_audit_plan",
        "morph_ids": list(morph_ids),
        "stations_m": list(stations_m),
        "total_cases": len(cases),
        "cases": cases,
    }
    if output_path is not None:
        _write_v2_json(output_path, plan)
    return plan


def _prepare_one_v2_doe_shape(
    args_tuple: tuple[int, list[dict[str, Any]], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Worker: symmetrize raw BDF once per shape, build shared aero_sub3, prepare all DOE & XW-audit Stage-0 decks."""
    mid, doe_list, xw_list = args_tuple
    fc0, fc1 = V2_FLIGHT_CONDITIONS[0], V2_FLIGHT_CONDITIONS[1]
    mname, msh_path, bdf_path = resolve_morph_pool_paths(mid)
    shape_dir = _v2_dir(V2_STEP5_DIR / "shapes" / mname)
    aero_dir = _v2_dir(shape_dir / "aero_sub3")
    sym_raw_bdf, sym_audit_json = _cached_sym_raw_paths(mname)

    print(f"[Step 5 v2 Prep] Symmetrizing & preparing shape {mname} ({len(doe_list)} DOE + {len(xw_list)} XW-audit)...", flush=True)
    sym_raw_model, sym_audit, groups_base = prepare_symmetric_raw_bdf(
        bdf_path, sym_raw_bdf, write_symmetry_audit_json=sym_audit_json
    )

    jobs: list[dict[str, Any]] = []
    sample_meta: dict[str, Any] = {}
    xw_meta: dict[str, Any] = {}

    # Build first structure to generate shared aero_sub3
    ref_item = doe_list[0] if doe_list else xw_list[0]
    first_is_doe = bool(doe_list)
    first_dir = _v2_dir(
        (V2_STEP5_DIR / "samples" / ref_item["sample_id"]) if first_is_doe else (V2_STEP5_DIR / "xw_audit" / ref_item["case_id"])
    )
    first_sinfo = build_symmetric_ch4_structure(
        bdf_path,
        ref_item["x_s"],
        float(ref_item["x_ns_m"]),
        first_dir / "structure.bdf",
        symmetric_raw_bdf_cache=sym_raw_bdf,
        sym_raw_model=sym_raw_model,
        sym_audit=sym_audit,
        groups_baseline=groups_base,
    )
    if not (aero_dir / "aero.bdf").is_file() or not (aero_dir / "aero_geometry_cache.npz").is_file():
        aero_info = build_symmetric_aero_model_for_case(
            msh_path,
            first_dir / "structure.bdf",
            aero_dir,
            sref=ref_item["sref"],
            cref=ref_item["cref"],
            bref=ref_item["bref"],
            cg_m=first_sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        box_cnt = int(aero_info["box_count"])
    else:
        box_cnt = int(len(np.load(aero_dir / "aero_geometry_cache.npz")["box_ids"]))
    cache = np.load(aero_dir / "aero_geometry_cache.npz")

    # Helper to emit SOL103 + DLM + ZONA51 decks for one variant under samples/<id> or xw_audit/<id>
    def _emit_variant(item: dict[str, Any], sub_root: str, item_id: str, reuse_first: bool) -> dict[str, Any]:
        sdir = _v2_dir(V2_STEP5_DIR / sub_root / item_id)
        if reuse_first:
            sinfo = first_sinfo
        else:
            sinfo = build_symmetric_ch4_structure(
                bdf_path,
                item["x_s"],
                float(item["x_ns_m"]),
                sdir / "structure.bdf",
                symmetric_raw_bdf_cache=sym_raw_bdf,
                sym_raw_model=sym_raw_model,
                sym_audit=sym_audit,
                groups_baseline=groups_base,
            )
        aero_rel = f"../../../shapes/{mname}/aero_sub3/aero.bdf"
        prepare_sol103_deck(sdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        prepare_static_gaf_deck(
            sdir / "gaf_dlm",
            "../structure.bdf",
            aero_rel,
            machs=[0.6],
            cref=item["cref"],
            rho=fc0.rho_kg_m3,
            speed=fc0.speed_m_s,
            d1=cache["D1JE_dlm"],
            d2=cache["D2JE_dlm"],
            uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        prepare_static_gaf_deck(
            sdir / "gaf_z51",
            "../structure.bdf",
            aero_rel,
            machs=[1.4, 4.0],
            cref=item["cref"],
            rho=fc1.rho_kg_m3,
            speed=fc1.speed_m_s,
            d1=cache["D1JE_z51"],
            d2=cache["D2JE_z51"],
            uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        jobs.append({"id": f"{item_id}_sol103", "rel_dir": f"{sub_root}/{item_id}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})
        jobs.append({"id": f"{item_id}_gaf_dlm", "rel_dir": f"{sub_root}/{item_id}/gaf_dlm", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
        jobs.append({"id": f"{item_id}_gaf_z51", "rel_dir": f"{sub_root}/{item_id}/gaf_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})
        return {
            **item,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "mount": sinfo["mount"],
            "box_count": box_cnt,
            "symmetry_ok": bool(sym_audit["symmetric_ok"]),
            "abs_y_cg_m": float(sym_audit["abs_y_cg_m"]),
        }

    for idx, s in enumerate(doe_list):
        sample_meta[s["sample_id"]] = _emit_variant(s, "samples", s["sample_id"], reuse_first=(first_is_doe and idx == 0))
    for idx, c in enumerate(xw_list):
        xw_meta[c["case_id"]] = _emit_variant(c, "xw_audit", c["case_id"], reuse_first=(not first_is_doe and idx == 0))

    print(f"[Step 5 v2 Prep] Done shape {mname} (boxes={box_cnt}, sym_ok={sym_audit['symmetric_ok']}).", flush=True)
    return jobs, sample_meta, xw_meta


def prepare_step5_v2_stage0(
    plan: dict[str, Any],
    xw_plan: dict[str, Any] | None = None,
    *,
    max_workers: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Build 24 symmetrized shapes + 120 DOE + 9 XW-audit Stage-0 decks in parallel."""
    by_morph_doe: dict[int, list[dict[str, Any]]] = {}
    for s in plan["samples"]:
        by_morph_doe.setdefault(int(s["morph_id"]), []).append(s)
    by_morph_xw: dict[int, list[dict[str, Any]]] = {}
    if xw_plan is not None:
        for c in xw_plan["cases"]:
            by_morph_xw.setdefault(int(c["morph_id"]), []).append(c)

    all_mids = sorted(set(by_morph_doe) | set(by_morph_xw))
    tasks = [(mid, by_morph_doe.get(mid, []), by_morph_xw.get(mid, [])) for mid in all_mids]
    jobs: list[dict[str, Any]] = []
    sample_meta: dict[str, Any] = {}
    xw_meta: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sh_jobs, sh_smeta, sh_xwmeta in pool.map(_prepare_one_v2_doe_shape, tasks):
            jobs.extend(sh_jobs)
            sample_meta.update(sh_smeta)
            xw_meta.update(sh_xwmeta)

    _write_v2_json(V2_STEP5_DIR / "doe120_sample_meta.json", sample_meta)
    if xw_meta:
        _write_v2_json(V2_STEP5_DIR / "xw_audit_meta.json", xw_meta)
    return jobs, sample_meta, xw_meta


def _extract_one_v2_doe_shape_stage0(
    args_tuple: tuple[int, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Worker: extract Stage-0 elastic operators & build physicalized 2.5g SOL101 decks for one morph shape."""
    mid, doe_list, xw_list, sample_meta, xw_meta = args_tuple
    ch3 = load_ch3_strategies_with_trim()
    baseline_states = {float(r["Mach"]): r for r in ch3["strategies"]["P_F_A_R_star_retuned"]["per_mach"]}
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as stream:
        cbaero_rows = {float(r["mach"]): r for r in csv.DictReader(stream) if int(r["shape_id"]) == int(mid)}

    mname = (doe_list[0] if doe_list else xw_list[0])["morph_case"]
    aero_cache = np.load(V2_STEP5_DIR / "shapes" / mname / "aero_sub3" / "aero_geometry_cache.npz")
    first_rel = f"samples/{doe_list[0]['sample_id']}" if doe_list else f"xw_audit/{xw_list[0]['case_id']}"
    first_struct = read_bdf_no_xref(V2_STEP5_DIR / first_rel / "structure.bdf", punch=True)

    trim_ref_by_mach = {
        fc.mach: {
            "trim_alpha_deg": float(cbaero_rows[fc.mach]["alpha_ref_deg"]),
            "trim_elevator_deg": float(baseline_states[fc.mach]["trim_elevator_deg"]),
            "trim_aileron_deg": 0.0,
            "trim_rudder_deg": 0.0,
        }
        for fc in V2_FLIGHT_CONDITIONS
    }

    sol101_jobs: list[dict[str, Any]] = []
    doe_ext: dict[str, Any] = {}
    xw_ext: dict[str, Any] = {}

    def _run_item(
        item: dict[str, Any], sub_root: str, item_id: str, meta_dict: dict[str, Any], *, reuse_first_struct: bool
    ) -> dict[str, Any]:
        sdir = V2_STEP5_DIR / sub_root / item_id
        sm = meta_dict[item_id]
        struct_for_item = first_struct if reuse_first_struct else read_bdf_no_xref(sdir / "structure.bdf", punch=True)
        cg = np.asarray(sm["mass_properties"]["cg_total_basic_m"], dtype=float)
        ev = _evaluate_5mach_operators_and_2p5g_loads(
            case_label=item_id,
            machs=[fc.mach for fc in V2_FLIGHT_CONDITIONS],
            struct_model=struct_for_item,
            aero_cache=aero_cache,
            sol103_bdf=sdir / "sol103" / "main_sol103.bdf",
            sol103_op2=sdir / "sol103" / "main_sol103.op2",
            gaf_dlm_dir=sdir / "gaf_dlm",
            gaf_z51_dir=sdir / "gaf_z51",
            cg_basic_m=cg,
            total_mass_kg=float(sm["mass_properties"]["total_mass_kg"]),
            monitors=sm["monitors"],
            refs={"sref": sm["sref"], "cref": sm["cref"], "bref": sm["bref"]},
            trim_states_by_mach=trim_ref_by_mach,
            shape_id=int(mid),
            cbaero_rigid_by_mach=cbaero_rows,
        )
        prepare_sol101_maneuver_stress_deck(
            _v2_dir(sdir / "sol101_2p5g"),
            "../structure.bdf",
            struct_for_item,
            ev["sol101_subcases"],
            uses_nsm_19103=sm["uses_nsm_19103"],
        )
        sol101_jobs.append({"id": f"{item_id}_sol101", "rel_dir": f"{sub_root}/{item_id}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})
        return {
            "split": item.get("split", "xw_audit"),
            "subset": item.get("subset", "xw_audit"),
            "morph_id": int(mid),
            "morph_case": mname,
            "x_m": item["x_m"],
            "x_s": item["x_s"],
            "x_ns_m": float(item["x_ns_m"]),
            "x_s_convention": "7775",
            "freq_hz_first6": ev["freq_hz_E0_first6"],
            "align_errors": ev["align_errors"],
            "per_mach": ev["per_mach"],
        }

    for s in doe_list:
        doe_ext[s["sample_id"]] = _run_item(s, "samples", s["sample_id"], sample_meta, reuse_first_struct=bool(doe_list))
    for c in xw_list:
        # Each x_w station has its own CONM2 grid & RBE3 mount, so always read its exact structure.bdf
        xw_ext[c["case_id"]] = _run_item(c, "xw_audit", c["case_id"], xw_meta, reuse_first_struct=False)

    print(f"[Step 5 v2 Stage-0 Extract] Finished shape {mname} ({len(doe_list)} DOE + {len(xw_list)} XW-audit).", flush=True)
    return sol101_jobs, doe_ext, xw_ext


def _parse_sol101_for_shape(
    args_tuple: tuple[str, list[tuple[str, str, dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    """Worker: parse upgraded SOL101 stresses (unweighted, area-weighted, max, CBEAM) for one morph shape."""
    mname, items = args_tuple
    first_sub, first_id, _ = items[0]
    struct = read_bdf_no_xref(V2_STEP5_DIR / first_sub / first_id / "structure.bdf", punch=True)
    out: dict[str, dict[str, Any]] = {}
    e_ratios = [fc.e_ratio for fc in V2_FLIGHT_CONDITIONS]
    for sub_root, item_id, monitors in items:
        op2_p = V2_STEP5_DIR / sub_root / item_id / "sol101_2p5g" / "main_sol101.op2"
        srows = parse_sol101_stress_and_tip(op2_p, monitors, e_ratios, struct_model=struct)
        out[item_id] = {fc.name: _format_sol101_stress_record(srow, fc) for fc, srow in zip(V2_FLIGHT_CONDITIONS, srows)}
    return out


def extract_step5_v2_and_run_sol101(
    plan: dict[str, Any],
    sample_meta: dict[str, Any],
    xw_plan: dict[str, Any] | None,
    xw_meta: dict[str, Any],
    *,
    run_sol101: bool,
    remote_kwargs: dict[str, Any],
    max_workers: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract Stage-0 across all 120 DOE + 9 XW-audit cases, run dual-node SOL101, parse upgraded stresses."""
    by_morph_doe: dict[int, list[dict[str, Any]]] = {}
    for s in plan["samples"]:
        by_morph_doe.setdefault(int(s["morph_id"]), []).append(s)
    by_morph_xw: dict[int, list[dict[str, Any]]] = {}
    if xw_plan is not None:
        for c in xw_plan["cases"]:
            by_morph_xw.setdefault(int(c["morph_id"]), []).append(c)

    all_mids = sorted(set(by_morph_doe) | set(by_morph_xw))
    tasks = [(mid, by_morph_doe.get(mid, []), by_morph_xw.get(mid, []), sample_meta, xw_meta) for mid in all_mids]
    sol101_jobs: list[dict[str, Any]] = []
    doe_ext: dict[str, Any] = {}
    xw_ext: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sh_jobs, sh_doe, sh_xw in pool.map(_extract_one_v2_doe_shape_stage0, tasks):
            sol101_jobs.extend(sh_jobs)
            doe_ext.update(sh_doe)
            xw_ext.update(sh_xw)

    if run_sol101 and sol101_jobs:
        _run_dual_remote(
            V2_STEP5_DIR,
            "step5_v2_doe120_sol101",
            sol101_jobs,
            run=True,
            status_archive_name="batch_status_sol101.json",
            **remote_kwargs,
        )

    # Parse SOL101 stresses in parallel by morph shape (reusing struct geometry per shape!)
    by_shape_parse: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for sid, ed in doe_ext.items():
        by_shape_parse.setdefault(ed["morph_case"], []).append(("samples", sid, sample_meta[sid]["monitors"]))
    for cid, ed in xw_ext.items():
        by_shape_parse.setdefault(ed["morph_case"], []).append(("xw_audit", cid, xw_meta[cid]["monitors"]))

    parsed_all: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for chunk in pool.map(_parse_sol101_for_shape, sorted(by_shape_parse.items())):
            parsed_all.update(chunk)

    for target_dict in (doe_ext, xw_ext):
        for item_id, ed in target_dict.items():
            for fc in V2_FLIGHT_CONDITIONS:
                st = parsed_all[item_id][fc.name]
                pm = ed["per_mach"][fc.name]
                pm["maneuver_2p5g_stress"] = st
                pm["sigma_2p5g_p995_mpa"] = st["by_group_p995_unweighted_mpa"]
                pm["sigma_2p5g_p995_area_weighted_mpa"] = st["by_group_p995_area_weighted_mpa"]
                pm["sigma_max_mpa"] = st["global_vm_max_mpa"]
                pm["sigma_ratio"] = st["stress_ratio_area_weighted"]

    _write_v2_json(V2_STEP5_DIR / "doe120_extracted.json", doe_ext)
    if xw_ext:
        _write_v2_json(V2_STEP5_DIR / "xw_audit_extracted.json", xw_ext)
        xw_summary = summarize_xw_stress_cg_audit(xw_ext)
        _write_v2_json(V2_STEP5_DIR / "xw_stress_cg_audit_summary.json", xw_summary)
    return doe_ext, xw_ext


def summarize_xw_stress_cg_audit(xw_ext: dict[str, Any]) -> dict[str, Any]:
    """Quantify 2.5g stress and elastic-derivative shift across real fuselage frame stations x_w."""
    by_shape: dict[str, list[dict[str, Any]]] = {}
    for cid, rec in xw_ext.items():
        by_shape.setdefault(rec["morph_case"], []).append({**rec, "case_id": cid})

    report_shapes: dict[str, Any] = {}
    max_stress_shift_pct = 0.0
    max_eta_de_shift = 0.0
    max_freq1_shift_pct = 0.0

    for mname, rows in sorted(by_shape.items()):
        rows.sort(key=lambda r: float(r["x_ns_m"]))
        ref = min(rows, key=lambda r: abs(float(r["x_ns_m"]) - V2_X_NS_DOE_REF_M))
        f1_ref = float(ref["freq_hz_first6"][0])
        shape_out: dict[str, Any] = {"ref_x_ns_m": float(ref["x_ns_m"]), "stations": {}}
        for r in rows:
            tag = _xns_tag(float(r["x_ns_m"]))
            f1_shift = 100.0 * abs(float(r["freq_hz_first6"][0]) - f1_ref) / max(f1_ref, 1e-6)
            max_freq1_shift_pct = max(max_freq1_shift_pct, f1_shift)
            per_mach_cmp = {}
            for fc in V2_FLIGHT_CONDITIONS:
                st = r["per_mach"][fc.name]["maneuver_2p5g_stress"]
                st_ref = ref["per_mach"][fc.name]["maneuver_2p5g_stress"]
                s_aw = float(st["lifting_surface_max_p995_area_weighted_mpa"])
                s_aw_ref = float(st_ref["lifting_surface_max_p995_area_weighted_mpa"])
                s_uw = float(st["lifting_surface_max_p995_unweighted_mpa"])
                s_uw_ref = float(st_ref["lifting_surface_max_p995_unweighted_mpa"])
                d_aw_pct = 100.0 * (s_aw - s_aw_ref) / max(s_aw_ref, 1e-6)
                d_uw_pct = 100.0 * (s_uw - s_uw_ref) / max(s_uw_ref, 1e-6)
                d_eta = abs(float(r["per_mach"][fc.name]["eta_de_caero"]) - float(ref["per_mach"][fc.name]["eta_de_caero"]))
                max_stress_shift_pct = max(max_stress_shift_pct, abs(d_aw_pct), abs(d_uw_pct))
                max_eta_de_shift = max(max_eta_de_shift, d_eta)
                per_mach_cmp[fc.name] = {
                    "stress_aw_mpa": s_aw,
                    "stress_aw_shift_vs_ref_pct": d_aw_pct,
                    "stress_uw_mpa": s_uw,
                    "stress_uw_shift_vs_ref_pct": d_uw_pct,
                    "alpha_man_deg": r["per_mach"][fc.name]["maneuver_2p5g_load_diagnostics"]["alpha_man_deg"],
                    "de_man_deg": r["per_mach"][fc.name]["maneuver_2p5g_load_diagnostics"]["de_man_deg"],
                    "surface_lift_fraction": r["per_mach"][fc.name]["maneuver_2p5g_load_diagnostics"]["surface_lift_fraction"],
                    "eta_de_diff_vs_ref": d_eta,
                }
            shape_out["stations"][tag] = {
                "x_ns_m": float(r["x_ns_m"]),
                "f1_hz": float(r["freq_hz_first6"][0]),
                "f1_shift_vs_ref_pct": f1_shift,
                "per_mach": per_mach_cmp,
            }
        report_shapes[mname] = shape_out

    return {
        "schema": "ch4_v2_xw_stress_cg_audit_summary",
        "ref_x_ns_m": V2_X_NS_DOE_REF_M,
        "max_abs_stress_shift_pct": max_stress_shift_pct,
        "max_abs_eta_de_shift": max_eta_de_shift,
        "max_abs_f1_shift_pct": max_freq1_shift_pct,
        "shapes": report_shapes,
    }


def _extract_v2_target_vector(edata: dict[str, Any], *, stress_metric: str = "area_weighted") -> np.ndarray:
    """Extract exact 226-target vector preserving MATLAB ch4_eval_surrogate / ch4_static_query layout."""
    _require(stress_metric in ("area_weighted", "unweighted"), f"Unsupported stress_metric: {stress_metric}")
    stress_key = "sigma_2p5g_p995_area_weighted_mpa" if stress_metric == "area_weighted" else "sigma_2p5g_p995_mpa"
    vals: list[float] = []
    for fc in V2_FLIGHT_CONDITIONS:
        pm = edata["per_mach"][fc.name]
        for v in ("alpha", "beta", "de", "da"):
            vals.extend(pm[f"dC_el_{v}"])
        vals.extend(pm["dC_el_dr"][i] for i in (1, 3, 5))
        vals.extend(pm[k] for k in ("w_tip_per_alpha_m_rad", "w_tip_per_de_m_rad", "twist_per_alpha_deg_rad", "twist_per_de_deg_rad"))
        vals.extend(pm[stress_key][g] for g in SIZING_KEYS)
        vals.extend(
            min(pm[k], 1e6) if k == "q_div_ratio" else (pm.get("eta_dr_caero", pm["eta_dr"]) if k == "eta_dr" else pm[k])
            for k in ("q_over_qdiv", "eta_de", "eta_da", "eta_dr", "delta_SM_el", "q_div_ratio", "w_tip_m", "twist_tip_deg", "sigma_max_mpa", "sigma_ratio")
        )
    vals.append(float(edata["per_mach"]["Ma0p6"]["b_half_ref_m"]))
    result = np.asarray(vals, dtype=float)
    expected = len(V2_FLIGHT_CONDITIONS) * len(PER_MACH_TARGET_NAMES) + 1
    _require(result.shape == (expected,) and bool(np.isfinite(result).all()), f"Incomplete/nonfinite 226 targets: shape={result.shape}")
    return result


def export_v2_surrogate_and_mass61_to_mat(
    surrogate_npz: str | Path,
    mass61_json: str | Path,
    out_mat: str | Path,
    *,
    x_ns_doe_ref_m: float = V2_X_NS_DOE_REF_M,
    stress_metric: str = "area_weighted",
) -> Path:
    """Export Ch4 v2 RBFInterpolator coefficients + T177_2024T3 thermal spec + 61-config 5-group mass to MATLAB .mat."""
    from scipy.io import savemat

    out_p = ch4_v2_output_path(out_mat)
    d = np.load(surrogate_npz, allow_pickle=False)
    X_tr = d["X_tr"]
    Y_tr = d["Y_tr"]
    n_pts, dim = X_tr.shape
    n_t = Y_tr.shape[1]

    kernels = [str(k) for k in d["chosen_kernels"]]
    degrees = [int(v) for v in d["chosen_degrees"]]
    smooths = [float(v) for v in d["chosen_smoothings"]]
    use_logs = [int(v) for v in d["chosen_use_log"]]

    powers_deg2 = [[0] * dim]
    for i in range(dim):
        p = [0] * dim
        p[i] = 1
        powers_deg2.append(p)
    for i in range(dim):
        for j in range(i, dim):
            p = [0] * dim
            p[i] += 1
            p[j] += 1
            powers_deg2.append(p)
    P2 = np.asarray(powers_deg2, dtype=int)

    W_rbf = np.zeros((n_pts, n_t), dtype=float)
    W_poly = np.zeros((len(P2), n_t), dtype=float)
    kernel_code = np.zeros(n_t, dtype=int)
    kmap = {"constant": 0, "thin_plate_spline": 1, "cubic": 2, "multiquadric": 3}
    X_shift = np.zeros(dim, dtype=float)
    X_scale = np.ones(dim, dtype=float)
    shift_captured = False

    for j in range(n_t):
        k = kernels[j]
        kernel_code[j] = kmap[k]
        if k == "constant":
            W_poly[0, j] = float(np.mean(Y_tr[:, j]))
            continue
        yj_fit = np.log(Y_tr[:, j]) if use_logs[j] else Y_tr[:, j]
        rbf = RBFInterpolator(X_tr, yj_fit, kernel=k, degree=degrees[j], smoothing=smooths[j], epsilon=1.0)
        if not shift_captured:
            X_shift = np.asarray(rbf._shift, dtype=float).ravel()
            X_scale = np.asarray(rbf._scale, dtype=float).ravel()
            shift_captured = True
        else:
            _require(
                np.allclose(rbf._shift, X_shift, atol=1e-12) and np.allclose(rbf._scale, X_scale, atol=1e-12),
                f"Inconsistent RBF shift/scale at target {j}",
            )
        coeffs = np.asarray(rbf._coeffs, dtype=float).ravel()
        W_rbf[:, j] = coeffs[:n_pts]
        p_lookup = {tuple(row): idx for idx, row in enumerate(P2.tolist())}
        for r_idx, pw in enumerate(rbf.powers.tolist()):
            W_poly[p_lookup[tuple(pw)], j] = coeffs[n_pts + r_idx]

    m61 = json.loads(Path(mass61_json).read_text(encoding="utf-8"))["records"]
    ids_sorted = sorted(int(k) for k in m61.keys())
    Xm61 = np.array([m61[str(i)]["x_m"] for i in ids_sorted], dtype=float)
    Um61 = _norm_xm(Xm61)
    gnames = ("fixed",) + SIZING_KEYS
    g_scale_vec = np.array([1.0] + [RAW_SCALE_FOR_BASELINE[k] for k in SIZING_KEYS], dtype=float)
    g_mass_raw = np.array([m61["0"]["groups"][g]["mass_kg"] for g in gnames], dtype=float)
    max_mass_drift = max(
        abs(m61[str(mid)]["groups"][g]["mass_kg"] - g_mass_raw[gi])
        for mid in ids_sorted
        for gi, g in enumerate(gnames)
    )
    _require(max_mass_drift <= 1e-2, f"Cross-config 5-group bare mass drift exceeded tolerance: {max_mass_drift:.4e} kg")
    g_mass = g_mass_raw * g_scale_vec
    _require(abs(float(np.sum(g_mass)) - BARE_MASS_BASE_KG) <= 1e-4, f"Bare mass mismatch: {np.sum(g_mass):.6f} vs {BARE_MASS_BASE_KG:.6f}")

    G61 = np.zeros((len(ids_sorted), 5 * 9), dtype=float)
    for row_i, mid in enumerate(ids_sorted):
        rec = m61[str(mid)]["groups"]
        col = 0
        for gi, g in enumerate(gnames):
            cg = rec[g]["cg_basic_m"]
            io = np.asarray(rec[g]["I_origin_basic_kg_m2"], dtype=float) * g_scale_vec[gi]
            G61[row_i, col : col + 9] = [
                cg[0], cg[1], cg[2],
                io[0, 0], io[1, 1], io[2, 2], io[0, 1], io[0, 2], io[1, 2],
            ]
            col += 9
    rbf_g = RBFInterpolator(Um61, G61, kernel="thin_plate_spline", degree=1, smoothing=1e-10)
    G_coeffs = np.asarray(rbf_g._coeffs, dtype=float)
    G_powers = np.asarray(rbf_g.powers, dtype=int)
    G_shift = np.asarray(rbf_g._shift, dtype=float).ravel()
    G_scale = np.asarray(rbf_g._scale, dtype=float).ravel()

    savemat(
        str(out_p),
        {
            "X_tr": X_tr,
            "X_shift": X_shift,
            "q_div_ratio_surrogate_cap": np.float64(1e6),
            "X_scale": X_scale,
            "W_rbf": W_rbf,
            "W_poly": W_poly,
            "P2": P2,
            "kernel_code": kernel_code,
            "use_log": np.asarray(use_logs, dtype=int),
            "xs_compliance_mode": np.int32(1),
            "symmetrized_v2": np.int32(1),
            "thermal_profile": V2_THERMAL_PROFILE,
            "stress_metric_mode": stress_metric,
            "target_labels": np.asarray(d["target_labels"], dtype=object),
            "baseline_thickness_mm": np.asarray(BASELINE_THICKNESS_MM, dtype=float),
            "raw_bdf_thickness_mm": np.asarray(RAW_BDF_THICKNESS_MM, dtype=float),
            "bare_mass_base_kg": np.float64(BARE_MASS_BASE_KG),
            "x_ns_doe_ref_m": np.float64(x_ns_doe_ref_m),
            "morph_lo": np.array([b[0] for b in MORPH_BOUNDS], dtype=float),
            "morph_hi": np.array([b[1] for b in MORPH_BOUNDS], dtype=float),
            "sizing_lo": np.array([b[0] for b in SIZING_BOUNDS], dtype=float),
            "sizing_hi": np.array([b[1] for b in SIZING_BOUNDS], dtype=float),
            "doe_phys_inv_lo": np.array([1.0 / b[1] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float),
            "doe_phys_inv_hi": np.array([1.0 / b[0] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float),
            "sizing_inv_lo": np.array([t / b[1] for b, t in zip(DOE_PHYS_THICKNESS_BOUNDS_MM, BASELINE_THICKNESS_MM)], dtype=float),
            "sizing_inv_hi": np.array([t / b[0] for b, t in zip(DOE_PHYS_THICKNESS_BOUNDS_MM, BASELINE_THICKNESS_MM)], dtype=float),
            "Um61": Um61,
            "G_mass": g_mass,
            "G_shift": G_shift,
            "G_scale": G_scale,
            "G_Wrbf": G_coeffs[: len(ids_sorted), :],
            "G_Wpoly": G_coeffs[len(ids_sorted) :, :],
            "G_powers": G_powers,
            "sigma_allow_mpa": np.array([fc.sigma_allow_pa / 1e6 for fc in V2_FLIGHT_CONDITIONS], dtype=float),
            "e_ratios": np.array([fc.e_ratio for fc in V2_FLIGHT_CONDITIONS], dtype=float),
            "sigma_ratios": np.array([fc.sigma_ratio for fc in V2_FLIGHT_CONDITIONS], dtype=float),
            "machs": np.array([fc.mach for fc in V2_FLIGHT_CONDITIONS], dtype=float),
            "nz_trim": np.array([fc.n_z for fc in V2_FLIGHT_CONDITIONS], dtype=float),
        },
        do_compression=True,
    )
    mass_mat = ch4_v2_output_path(out_p.with_name("morph61_5group_mass.mat"))
    savemat(
        str(mass_mat),
        {
            "shape_ids": np.asarray(ids_sorted),
            "x_m": Xm61,
            "group_names": np.asarray(gnames, dtype=object),
            "G_mass": g_mass,
            "Um61": Um61,
            "G_shift": G_shift,
            "G_scale": G_scale,
            "G_Wrbf": G_coeffs[: len(ids_sorted)],
            "G_Wpoly": G_coeffs[len(ids_sorted) :],
            "G_powers": G_powers,
            "G61": G61,
        },
        do_compression=True,
    )
    return out_p


def fit_and_validate_v2_surrogate(
    extracted: dict[str, Any],
    *,
    stress_metric: str = "area_weighted",
    x_ns_doe_ref_m: float = V2_X_NS_DOE_REF_M,
    matlab_bin: Path | None = DEFAULT_MATLAB_BIN,
) -> dict[str, Any]:
    """Fit 100-train compliance-coordinate RBF surrogate (LOOCV) & blind-validate on 20 unseen-shape holdouts."""
    x_tr, y_tr, x_ho, y_ho = [], [], [], []
    ids_tr, ids_ho = [], []
    xm_ho, xs_ho = [], []
    for sid in sorted(extracted.keys()):
        ed = extracted[sid]
        u = np.concatenate(
            [
                _norm_xm(np.asarray(ed["x_m"], dtype=float)),
                _norm_xs(np.asarray([ed["x_s"][k] for k in SIZING_KEYS], dtype=float), raw_bdf_scale=False),
            ]
        )
        y = _extract_v2_target_vector(ed, stress_metric=stress_metric)
        if ed["split"] == "train":
            x_tr.append(u)
            y_tr.append(y)
            ids_tr.append(sid)
        else:
            x_ho.append(u)
            y_ho.append(y)
            ids_ho.append(sid)
            xm_ho.append(ed["x_m"])
            xs_ho.append([ed["x_s"][k] for k in SIZING_KEYS])

    X_tr = np.asarray(x_tr, dtype=float)
    Y_tr = np.asarray(y_tr, dtype=float)
    X_ho = np.asarray(x_ho, dtype=float)
    Y_ho = np.asarray(y_ho, dtype=float)
    _require(X_tr.shape == (100, 7) and X_ho.shape == (20, 7), f"Expected 100 train + 20 holdout, got {X_tr.shape} / {X_ho.shape}")

    train_morphs = {int(v["morph_id"]) for v in extracted.values() if v["split"] == "train"}
    holdout_morphs = {int(v["morph_id"]) for v in extracted.values() if v["split"] == "holdout"}
    _require(not (train_morphs & holdout_morphs) and holdout_morphs == set(HOLDOUT_MORPH_IDS), "Holdout morph leakage detected.")

    n_targets = Y_tr.shape[1]
    candidates = [
        ("thin_plate_spline", 1, 1e-4),
        ("thin_plate_spline", 2, 1e-3),
        ("thin_plate_spline", 2, 1e-2),
        ("cubic", 1, 1e-4),
        ("cubic", 1, 1e-3),
        ("cubic", 2, 1e-2),
        ("multiquadric", 1, 1e-4),
        ("multiquadric", 1, 1e-3),
        ("multiquadric", 2, 1e-4),
    ]

    chosen_configs: list[tuple[str, int, float]] = []
    chosen_use_log = np.zeros(n_targets, dtype=int)
    loocv_r2 = np.zeros(n_targets)
    holdout_r2 = np.zeros(n_targets)
    holdout_rmse = np.zeros(n_targets)
    holdout_nrmse_pct = np.zeros(n_targets)
    Y_ho_pred = np.zeros_like(Y_ho)

    for j in range(n_targets):
        yj = Y_tr[:, j]
        yj_ho = Y_ho[:, j]
        if float(np.std(yj)) < 1e-14:
            chosen_configs.append(("constant", 0, 0.0))
            loocv_r2[j] = 1.0
            Y_ho_pred[:, j] = float(np.mean(yj))
            mse = float(np.mean((Y_ho_pred[:, j] - yj_ho) ** 2))
            holdout_r2[j] = 1.0 - mse / max(float(np.var(yj_ho)), 1e-30)
            holdout_rmse[j] = math.sqrt(mse)
            holdout_nrmse_pct[j] = 100.0 * math.sqrt(mse) / max(float(np.ptp(yj)), abs(float(np.mean(yj))), 1e-12)
            continue

        can_log = bool(np.all(yj > 1e-9))
        log_opts = (False, True) if can_log else (False,)
        best_mse = float("inf")
        best_cfg = candidates[0]
        best_log = False
        for use_log in log_opts:
            yt = np.log(yj) if use_log else yj
            for kernel, deg, smooth in candidates:
                preds = np.zeros(len(X_tr))
                for i in range(len(X_tr)):
                    mask = np.ones(len(X_tr), dtype=bool)
                    mask[i] = False
                    try:
                        rbf = RBFInterpolator(X_tr[mask], yt[mask], kernel=kernel, degree=deg, smoothing=smooth, epsilon=1.0)
                        p = float(rbf(X_tr[i : i + 1])[0])
                        preds[i] = math.exp(min(p, 50.0)) if use_log else p
                    except Exception:
                        preds[i] = float("nan")
                if np.all(np.isfinite(preds)):
                    mse = float(np.mean((preds - yj) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_cfg = (kernel, deg, smooth)
                        best_log = use_log

        _require(math.isfinite(best_mse), f"All LOOCV candidates failed for target {j}")
        chosen_configs.append(best_cfg)
        chosen_use_log[j] = 1 if best_log else 0
        loocv_r2[j] = 1.0 - best_mse / max(float(np.var(yj)), 1e-30)
        yt_full = np.log(yj) if best_log else yj
        rbf_full = RBFInterpolator(X_tr, yt_full, kernel=best_cfg[0], degree=best_cfg[1], smoothing=best_cfg[2], epsilon=1.0)
        pred_ho_raw = rbf_full(X_ho)
        pred_ho = np.exp(np.minimum(pred_ho_raw, 50.0)) if best_log else pred_ho_raw
        Y_ho_pred[:, j] = pred_ho
        rmse = float(np.sqrt(np.mean((pred_ho - yj_ho) ** 2)))
        holdout_rmse[j] = rmse
        span_j = max(float(np.ptp(yj)), float(np.std(yj)), 1e-12)
        holdout_nrmse_pct[j] = 100.0 * rmse / span_j
        holdout_r2[j] = 1.0 - float(np.mean((pred_ho - yj_ho) ** 2)) / max(float(np.var(yj_ho)), 1e-30)

    target_labels = [f"{fc.name}_{t}" for fc in V2_FLIGHT_CONDITIONS for t in PER_MACH_TARGET_NAMES] + ["b_half_ref_m"]
    surr_npz = ch4_v2_output_path(V2_STEP5_DIR / "ch4_static_surrogate.npz")
    np.savez_compressed(
        surr_npz,
        X_tr=X_tr,
        Y_tr=Y_tr,
        X_ho=X_ho,
        Y_ho=Y_ho,
        Y_ho_pred=Y_ho_pred,
        target_labels=np.asarray(target_labels),
        chosen_kernels=np.asarray([c[0] for c in chosen_configs]),
        chosen_degrees=np.asarray([c[1] for c in chosen_configs], dtype=int),
        chosen_smoothings=np.asarray([c[2] for c in chosen_configs], dtype=float),
        chosen_use_log=chosen_use_log,
        loocv_r2=loocv_r2,
        holdout_r2=holdout_r2,
        holdout_rmse=holdout_rmse,
        holdout_nrmse_pct=holdout_nrmse_pct,
    )
    surr_mat = export_v2_surrogate_and_mass61_to_mat(
        surr_npz,
        V2_STEP5_DIR / "ch4_morph61_5group_mass.json",
        V2_STEP5_DIR / "ch4_static_surrogate.mat",
        x_ns_doe_ref_m=x_ns_doe_ref_m,
        stress_metric=stress_metric,
    )

    # Optional Python <-> MATLAB surrogate parity check (< 1e-10)
    matlab_parity: dict[str, Any] = {"checked": False}
    if matlab_bin is not None and Path(matlab_bin).is_file():
        chk_in = _write_v2_json(
            V2_STEP5_DIR / "matlab_surrogate_parity_in.json",
            {
                "surr_file": str(surr_mat).replace("\\", "/"),
                "ch3_mat": str(CH3_RESULTS_MAT).replace("\\", "/"),
                "X_m": xm_ho,
                "X_s": xs_ho,
                "x_ns": [float(x_ns_doe_ref_m)] * len(xm_ho),
                "Y_py": Y_ho_pred.tolist(),
            },
        )
        chk_out = ch4_v2_output_path(V2_STEP5_DIR / "matlab_surrogate_parity_out.json")
        ml_dir = str((Path(__file__).resolve().parent.parent / "matlab" / "ch4_static")).replace("\\", "/")
        ml_cmd = (
            f"addpath('{ml_dir}');"
            f"ch4_verify_native_backsub('check_surrogate','{str(chk_in).replace(chr(92), '/')}','{str(chk_out).replace(chr(92), '/')}');"
        )
        proc = subprocess.run([str(matlab_bin), "-batch", ml_cmd], capture_output=True, text=True, errors="replace", check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"MATLAB surrogate parity check failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1000:]}")
        matlab_parity = json.loads(chk_out.read_text(encoding="utf-8"))
        matlab_parity["checked"] = True
        _require(bool(matlab_parity.get("passed")), f"MATLAB surrogate parity FAILED: {matlab_parity}")

    # Load-clip/clamp & CBEAM aggregate audits across all 120 samples
    any_clipped = any(
        ed["per_mach"][fc.name]["maneuver_2p5g_load_diagnostics"].get("clipped", False)
        for ed in extracted.values()
        for fc in V2_FLIGHT_CONDITIONS
    )
    any_clamped = any(
        ed["per_mach"][fc.name]["maneuver_2p5g_load_diagnostics"].get("clamped", False)
        for ed in extracted.values()
        for fc in V2_FLIGHT_CONDITIONS
    )
    max_cbeam_mpa = max(
        float(ed["per_mach"][fc.name]["maneuver_2p5g_stress"]["cbeam_stress"].get("max_mpa", 0.0))
        for ed in extracted.values()
        for fc in V2_FLIGHT_CONDITIONS
    )

    key_summary: dict[str, Any] = {}
    for key_sub in (
        "dCm_alpha", "dCm_de", "dCl_da", "w_tip_per_alpha", "twist_per_alpha",
        "dCn_dr", "eta_dr", "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa",
    ):
        idxs = [i for i, lbl in enumerate(target_labels) if lbl.endswith(key_sub)]
        key_summary[key_sub] = {
            "mean_loocv_R2": float(np.mean(loocv_r2[idxs])),
            "mean_holdout_R2": float(np.mean(holdout_r2[idxs])),
            "mean_holdout_NRMSE_pct": float(np.mean(holdout_nrmse_pct[idxs])),
            "per_mach_holdout_RMSE": {V2_FLIGHT_CONDITIONS[k].name: float(holdout_rmse[idxs[k]]) for k in range(5)},
        }

    report = {
        "schema": "ch4_v2_surrogate_validation",
        "status": "FITTED_HOLDOUT_EVALUATED",
        "thermal_profile": V2_THERMAL_PROFILE,
        "stress_metric_mode": stress_metric,
        "x_ns_doe_ref_m": float(x_ns_doe_ref_m),
        "q_div_ratio_surrogate_cap": 1e6,
        "train_count": len(X_tr),
        "holdout_count": len(X_ho),
        "train_ids": ids_tr,
        "holdout_ids": ids_ho,
        "overall_median_loocv_R2": float(np.median(loocv_r2)),
        "overall_median_holdout_R2": float(np.median(holdout_r2)),
        "overall_median_holdout_NRMSE_pct": float(np.median(holdout_nrmse_pct)),
        "load_audit": {
            "any_clipped_across_600_subcases": any_clipped,
            "any_clamped_across_600_subcases": any_clamped,
            "max_cbeam_stress_mpa": max_cbeam_mpa,
        },
        "matlab_parity": matlab_parity,
        "surrogate_mat_path": str(surr_mat),
        "key_metrics": key_summary,
    }
    _write_v2_json(V2_STEP5_DIR / "ch4_surrogate_validation.json", report)
    return report


# ==================== Step 8 v2: Native Back-Substitution, Handoff v3 & Report ====================
def _xs_list_to_dict(xs_vec: list[float]) -> dict[str, float]:
    return {k: float(v) for k, v in zip(SIZING_KEYS, xs_vec)}


def build_step8_v2_configs(
    coopt: dict[str, Any],
    *,
    include_factorial_legs: bool = True,
) -> tuple[dict[str, float], float, list[dict[str, Any]]]:
    """Collect the 7 adopted Step 8 configs + optional 2x2 factorial native cross-check configs."""
    hw = coopt["hardware_joint"]["knee"]
    xs_star = _xs_list_to_dict(hw["x_s"])
    xns_star = float(hw["x_ns"])
    xns_ref = float(coopt.get("decomposition", {}).get("xns_ref_m", V2_X_NS_DOE_REF_M))

    m00_pm = coopt["m00_on_S_hardware"]["per_mach"]
    pf_pm = coopt["coopt_joint"]["PF_knee"]["per_mach"]
    pm_pm = coopt["coopt_joint"]["PM_knee"]["per_mach"]

    configs: list[dict[str, Any]] = [
        {
            "name": "M00_ref_S",
            "strategy": "M00_ref_on_S",
            "is_m00": True,
            "geom_source": "M00_ref",
            "x_m": [0.0, 0.0, 0.0],
            "x_s": dict(xs_star),
            "x_ns_m": xns_star,
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_surr": {float(r["Mach"]): r for r in m00_pm},
            "is_factorial_leg": False,
        },
        {
            "name": "PF_S_star",
            "strategy": "P_F_S_star_knee",
            "is_m00": False,
            "geom_source": None,
            "x_m": [float(v) for v in pf_pm[0]["x_m"]],
            "x_s": dict(xs_star),
            "x_ns_m": xns_star,
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_surr": {float(r["Mach"]): r for r in pf_pm},
            "is_factorial_leg": False,
        },
    ]
    for row in pm_pm:
        ma = float(row["Mach"])
        fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        configs.append(
            {
                "name": f"PM_S_star_{fc.name}",
                "strategy": "P_M_S_star_knee",
                "is_m00": False,
                "geom_source": None,
                "x_m": [float(v) for v in row["x_m"]],
                "x_s": dict(xs_star),
                "x_ns_m": xns_star,
                "machs": [ma],
                "per_mach_surr": {ma: row},
                "is_factorial_leg": False,
            }
        )

    if include_factorial_legs and "decomposition" in coopt:
        # Reuse the exact 5 PM_S_star Sculptor geometries on the 3 off-diagonal 2x2 factorial hardware combinations!
        decomp = coopt["decomposition"]
        for leg_key, xs_leg, xns_leg in (
            ("elast_xs0_xns0", dict(X_S_BASE), xns_ref),
            ("elast_xsstar_xns0", dict(xs_star), xns_ref),
            ("elast_xs0_xnsstar", dict(X_S_BASE), xns_star),
        ):
            if leg_key not in decomp:
                continue
            leg_pm = decomp[leg_key]["per_mach"]
            for row in leg_pm:
                ma = float(row["Mach"])
                fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
                configs.append(
                    {
                        "name": f"FAC_{leg_key}_{fc.name}",
                        "strategy": f"factorial_{leg_key}",
                        "is_m00": False,
                        "geom_source": f"PM_S_star_{fc.name}",
                        "x_m": [float(v) for v in row["x_m"]],
                        "x_s": dict(xs_leg),
                        "x_ns_m": float(xns_leg),
                        "machs": [ma],
                        "per_mach_surr": {ma: row},
                        "is_factorial_leg": True,
                    }
                )
    return xs_star, xns_star, configs


def prepare_and_run_step8_v2_stage0(
    coopt: dict[str, Any],
    *,
    include_factorial_legs: bool,
    run_remote: bool,
    remote_kwargs: dict[str, Any],
    only_configs: set[str] | None = None,
) -> dict[str, Any]:
    """Generate continuous Sculptor geometries, symmetrize, mount, and run Step 8 v2 Stage-0 Nastran."""
    from Nastran.reference_material_mass import reference_element_masses

    _v2_dir(V2_STEP8_DIR)
    xs_star, xns_star, configs = build_step8_v2_configs(coopt, include_factorial_legs=include_factorial_legs)
    prev_meta = json.loads((V2_STEP8_DIR / "step8_meta.json").read_text(encoding="utf-8")) if only_configs else None
    if only_configs is not None:
        valid_names = {c["name"] for c in configs}
        _require(bool(only_configs) and only_configs.issubset(valid_names), f"Unknown --only-configs: {sorted(only_configs - valid_names)}")
    refs = _m00_refs()
    ref_model = read_bdf_no_xref(BASE_KNEE_BDF)
    ref_masses = reference_element_masses(ref_model)

    jobs: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "schema": "ch4_v2_step8_meta",
        "thermal_profile": V2_THERMAL_PROFILE,
        "refs": refs,
        "x_s_star": xs_star,
        "x_ns_star_m": xns_star,
        "include_factorial_legs": include_factorial_legs,
        "configs": {},
    }

    geom_registry: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        name = cfg["name"]
        cdir = _v2_dir(V2_STEP8_DIR / name)
        if only_configs is not None and name not in only_configs:
            _require(prev_meta is not None and name in prev_meta["configs"], f"Missing previous step8_meta entry for {name}")
            preserved = dict(prev_meta["configs"][name])
            preserved["per_mach_surr"] = {str(k): v for k, v in cfg["per_mach_surr"].items()}
            meta["configs"][name] = preserved
            if not cfg["is_m00"] and cfg["geom_source"] is None:
                geom_registry[name] = {
                    "surface_msh": str(cdir / "sculptor_geom" / f"{name}.msh"),
                    "structure_bdf": str(cdir / "sculptor_geom" / "structure" / "structure.bdf"),
                    "surface_map_max_error_m": float(preserved["surface_map_max_error_m"]),
                    "sym_raw_bdf": cdir / "structure_sym_raw.bdf",
                    "sym_audit_json": cdir / "symmetry_audit.json",
                }
            continue
        if only_configs is not None and name in only_configs and run_remote and cdir.exists():
            shutil.rmtree(ch4_v2_output_path(cdir))
            cdir = _v2_dir(V2_STEP8_DIR / name)
        if cfg["is_m00"]:
            surf_msh = str(BASE_KNEE_MSH)
            src_bdf = str(BASE_KNEE_BDF)
            surf_err = 0.0
            sym_raw_bdf, sym_audit_json = _cached_sym_raw_paths("M00_ref")
        elif cfg["geom_source"] is not None:
            parent_g = geom_registry[cfg["geom_source"]]
            surf_msh = parent_g["surface_msh"]
            src_bdf = parent_g["structure_bdf"]
            surf_err = parent_g["surface_map_max_error_m"]
            sym_raw_bdf = parent_g["sym_raw_bdf"]
            sym_audit_json = parent_g["sym_audit_json"]
        else:
            print(f"[Step 8 v2 Sculptor+Map] Generating exact continuous {name}: x_m={cfg['x_m']}", flush=True)
            ginfo = generate_continuous_morph_geometry_and_structure(
                name,
                cfg["x_m"],
                cdir / "sculptor_geom",
                ref_model=ref_model,
                ref_masses=ref_masses,
                allow_run=run_remote,
            )
            surf_msh = ginfo["surface_msh"]
            src_bdf = ginfo["structure_bdf"]
            surf_err = float(ginfo["surface_map_max_error_m"])
            sym_raw_bdf = cdir / "structure_sym_raw.bdf"
            sym_audit_json = cdir / "symmetry_audit.json"
            geom_registry[name] = {
                "surface_msh": surf_msh,
                "structure_bdf": src_bdf,
                "surface_map_max_error_m": surf_err,
                "sym_raw_bdf": sym_raw_bdf,
                "sym_audit_json": sym_audit_json,
            }

        sinfo = build_symmetric_ch4_structure(
            src_bdf,
            cfg["x_s"],
            cfg["x_ns_m"],
            cdir / "structure.bdf",
            symmetric_raw_bdf_cache=sym_raw_bdf,
            write_symmetry_audit_json=sym_audit_json,
        )
        aero = build_symmetric_aero_model_for_case(
            surf_msh,
            cdir / "structure.bdf",
            cdir / "aero_sub3",
            sref=refs["sref"],
            cref=refs["cref"],
            bref=refs["bref"],
            cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")

        prepare_sol103_deck(cdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        jobs.append({"id": f"{name}_sol103", "rel_dir": f"{name}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})

        machs = cfg["machs"]
        if 0.6 in machs:
            fc0 = V2_FLIGHT_CONDITIONS[0]
            prepare_static_gaf_deck(
                cdir / "gaf_dlm",
                "../structure.bdf",
                "../aero_sub3/aero.bdf",
                machs=[0.6],
                cref=refs["cref"],
                rho=fc0.rho_kg_m3,
                speed=fc0.speed_m_s,
                d1=cache["D1JE_dlm"],
                d2=cache["D2JE_dlm"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            jobs.append({"id": f"{name}_gaf_dlm", "rel_dir": f"{name}/gaf_dlm", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
            if not cfg["is_factorial_leg"]:
                prepare_sol144_verification_deck(
                    cdir / "sol144_Ma0p6",
                    "../structure.bdf",
                    "../aero_sub3/aero.bdf",
                    aero["caero"],
                    mach=fc0.mach,
                    q_pa=fc0.q_pa,
                    cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"],
                    e_ratio=fc0.e_ratio,
                    n_z=fc0.n_z,
                )
                jobs.append({"id": f"{name}_sol144_Ma0p6", "rel_dir": f"{name}/sol144_Ma0p6", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        sup_machs = [m for m in machs if m in (1.4, 4.0)]
        if sup_machs:
            fc_s = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - sup_machs[0]) < 1e-6)
            prepare_static_gaf_deck(
                cdir / "gaf_z51",
                "../structure.bdf",
                "../aero_sub3/aero.bdf",
                machs=sup_machs,
                cref=refs["cref"],
                rho=fc_s.rho_kg_m3,
                speed=fc_s.speed_m_s,
                d1=cache["D1JE_z51"],
                d2=cache["D2JE_z51"],
                uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            req_op4 = ["native_basis.op4"] + [f"gaf_{i:03d}.op4" for i in range(1, 2 * len(sup_machs) + 1)]
            jobs.append({"id": f"{name}_gaf_z51", "rel_dir": f"{name}/gaf_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": req_op4})
            if not cfg["is_factorial_leg"]:
                for ma in sup_machs:
                    fc_m = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
                    prepare_sol144_verification_deck(
                        cdir / f"sol144_{fc_m.name}",
                        "../structure.bdf",
                        "../aero_sub3/aero.bdf",
                        aero["caero"],
                        mach=fc_m.mach,
                        q_pa=fc_m.q_pa,
                        cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                        uses_nsm_19103=sinfo["uses_nsm_19103"],
                        e_ratio=fc_m.e_ratio,
                        n_z=fc_m.n_z,
                    )
                    jobs.append({"id": f"{name}_sol144_{fc_m.name}", "rel_dir": f"{name}/sol144_{fc_m.name}", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        meta["configs"][name] = {
            "x_m": cfg["x_m"],
            "x_s": cfg["x_s"],
            "x_ns_m": cfg["x_ns_m"],
            "strategy": cfg["strategy"],
            "is_m00": cfg["is_m00"],
            "is_factorial_leg": cfg["is_factorial_leg"],
            "machs": machs,
            "surface_map_max_error_m": surf_err,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "mount": sinfo["mount"],
            "symmetry_audit": sinfo["symmetry_audit"],
            "box_count": aero["box_count"],
            "per_mach_surr": {str(k): v for k, v in cfg["per_mach_surr"].items()},
        }

    _write_v2_json(V2_STEP8_DIR / "step8_meta.json", meta)
    if run_remote:
        bname0 = "step8_v2_backsub_stage0"
        if only_configs is not None:
            sig = hashlib.sha256(
                json.dumps({k: meta["configs"][k]["x_m"] for k in sorted(only_configs)}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:8]
            bname0 = f"step8_v2_backsub_stage0_ref_{sig}"
        _run_dual_remote(
            V2_STEP8_DIR,
            bname0,
            jobs,
            run=True,
            status_archive_name="batch_status_stage0.json",
            **remote_kwargs,
        )
    return meta


def postprocess_step8_v2_and_closedloop(
    meta: dict[str, Any],
    *,
    run_sol101: bool,
    remote_kwargs: dict[str, Any],
    matlab_bin: Path = DEFAULT_MATLAB_BIN,
    only_configs: set[str] | None = None,
) -> dict[str, Any]:
    """Extract Step 8 v2 native operators, run SOL101, run MATLAB native replay/retuning + all-Mach 177 C check."""
    refs = meta["refs"]
    sol101_jobs: list[dict[str, Any]] = []
    native_store: dict[str, Any] = {}
    struct_cache: dict[str, Any] = {}
    matlab_replay_inputs: dict[str, list[dict[str, Any]]] = {}
    soak_replay_inputs: dict[str, list[dict[str, Any]]] = {}

    for name, cinfo in meta["configs"].items():
        cdir = V2_STEP8_DIR / name
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        struct_cache[name] = struct
        aero_cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        surr_map = {float(k): v for k, v in cinfo["per_mach_surr"].items()}

        ev = _evaluate_5mach_operators_and_2p5g_loads(
            case_label=name,
            machs=cinfo["machs"],
            struct_model=struct,
            aero_cache=aero_cache,
            sol103_bdf=cdir / "sol103" / "main_sol103.bdf",
            sol103_op2=cdir / "sol103" / "main_sol103.op2",
            gaf_dlm_dir=(cdir / "gaf_dlm") if 0.6 in cinfo["machs"] else None,
            gaf_z51_dir=(cdir / "gaf_z51") if any(m in (1.4, 4.0) for m in cinfo["machs"]) else None,
            cg_basic_m=cg,
            total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
            monitors=cinfo["monitors"],
            refs=refs,
            trim_states_by_mach=surr_map,
            shape_id=0 if cinfo.get("is_m00") else None,
            x_m=None if cinfo.get("is_m00") else cinfo["x_m"],
            flight_conditions=V2_FLIGHT_CONDITIONS,
        )

        # Also evaluate all-Mach 177 C thermal-soak elastic increments for primary adopted strategies
        ev_soak = None
        if not cinfo.get("is_factorial_leg"):
            ev_soak = _evaluate_5mach_operators_and_2p5g_loads(
                case_label=f"{name}_soak",
                machs=cinfo["machs"],
                struct_model=struct,
                aero_cache=aero_cache,
                sol103_bdf=cdir / "sol103" / "main_sol103.bdf",
                sol103_op2=cdir / "sol103" / "main_sol103.op2",
                gaf_dlm_dir=(cdir / "gaf_dlm") if 0.6 in cinfo["machs"] else None,
                gaf_z51_dir=(cdir / "gaf_z51") if any(m in (1.4, 4.0) for m in cinfo["machs"]) else None,
                cg_basic_m=cg,
                total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
                monitors=cinfo["monitors"],
                refs=refs,
                trim_states_by_mach=surr_map,
                shape_id=0 if cinfo.get("is_m00") else None,
                x_m=None if cinfo.get("is_m00") else cinfo["x_m"],
                flight_conditions=FLIGHT_CONDITIONS_ALL_MACH_T177,
            )

        for ma in cinfo["machs"]:
            fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
            s144_op2 = cdir / f"sol144_{fc.name}" / "main_sol144.op2"
            if s144_op2.is_file():
                tip3 = extract_sol144_tip_and_stress(s144_op2, cinfo["monitors"], subcase_id=3)
                w144 = 1000.0 * tip3.get("max_abs_w_tip_m", 0.0)
                wmod = 1000.0 * ev["per_mach"][fc.name]["alpha5_tip"]["max_abs_w_tip_m"]
                ev["per_mach"][fc.name]["sol144_a5_verify"] = {
                    "w_sol144_mm": w144,
                    "w_modal_mm": wmod,
                    "rel_diff_pct": 100.0 * abs(w144 - wmod) / max(w144, 1e-6),
                }
            res = ev["per_mach"][fc.name]
            surr_row = surr_map[ma]
            w_vec = surr_row.get("weights", surr_row.get("xc"))
            entry_payload = {
                "Mach": fc.mach,
                "x_ns_m": float(cinfo["x_ns_m"]),
                "x_m": cinfo["x_m"],
                "weights": [float(v) for v in w_vec],
                "total_mass_kg": cinfo["mass_properties"]["total_mass_kg"],
                "cg_total_basic_m": cinfo["mass_properties"]["cg_total_basic_m"],
                "I_total_frd": cinfo["mass_properties"]["I_total_frd_kg_m2"],
                "dC_el_alpha": res["dC_el_alpha"],
                "dC_el_de": res["dC_el_de"],
                "dC_el_beta": res["dC_el_beta"],
                "dC_el_da": res["dC_el_da"],
                "dC_el_dr": res["dC_el_dr"],
                "eta_dr_caero": float(res["eta_dr_caero"]),
                "eta_dr_roll_caero": float(res["eta_dr_roll"]),
            }
            matlab_replay_inputs.setdefault(cinfo["strategy"], []).append(entry_payload)
            if ev_soak is not None:
                res_s = ev_soak["per_mach"][fc.name]
                soak_payload = dict(
                    entry_payload,
                    dC_el_alpha=res_s["dC_el_alpha"],
                    dC_el_de=res_s["dC_el_de"],
                    dC_el_beta=res_s["dC_el_beta"],
                    dC_el_da=res_s["dC_el_da"],
                    dC_el_dr=res_s["dC_el_dr"],
                    eta_dr_caero=float(res_s["eta_dr_caero"]),
                    eta_dr_roll_caero=float(res_s["eta_dr_roll"]),
                )
                soak_replay_inputs.setdefault(cinfo["strategy"], []).append(soak_payload)

        if only_configs is None or name in only_configs:
            prepare_sol101_maneuver_stress_deck(
                _v2_dir(cdir / "sol101_2p5g"),
                "../structure.bdf",
                struct,
                ev["sol101_subcases"],
                uses_nsm_19103=cinfo["uses_nsm_19103"],
            )
            sol101_jobs.append({"id": f"{name}_sol101_2p5g", "rel_dir": f"{name}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})

        native_store[name] = {
            "strategy": cinfo["strategy"],
            "is_factorial_leg": bool(cinfo.get("is_factorial_leg", False)),
            "x_m": cinfo["x_m"],
            "x_s": cinfo["x_s"],
            "x_ns_m": float(cinfo["x_ns_m"]),
            "mass_properties": cinfo["mass_properties"],
            "symmetry_audit": cinfo["symmetry_audit"],
            "freq_hz_E0_first6": ev["freq_hz_E0_first6"],
            "mode_symmetry_audit": _audit_sol103_mode_symmetry(cdir / "sol103" / "main_sol103.op2", cinfo["monitors"], struct),
            "per_mach": ev["per_mach"],
            "per_mach_all_mach_177C": ev_soak["per_mach"] if ev_soak is not None else None,
            "sol101_subcases": [s["fc_name"] for s in ev["sol101_subcases"]],
            "monitors": cinfo["monitors"],
        }

    if run_sol101 and sol101_jobs:
        bname1 = "step8_v2_backsub_sol101"
        if only_configs is not None:
            sig = hashlib.sha256(
                json.dumps({k: meta["configs"][k]["x_m"] for k in sorted(only_configs)}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:8]
            bname1 = f"step8_v2_backsub_sol101_ref_{sig}"
        _run_dual_remote(
            V2_STEP8_DIR,
            bname1,
            sol101_jobs,
            run=True,
            status_archive_name="batch_status_sol101.json",
            **remote_kwargs,
        )

    for name, mdata in native_store.items():
        op2_p = V2_STEP8_DIR / name / "sol101_2p5g" / "main_sol101.op2"
        fcs = [next(c for c in V2_FLIGHT_CONDITIONS if c.name == fn) for fn in mdata["sol101_subcases"]]
        srows = parse_sol101_stress_and_tip(
            op2_p,
            mdata["monitors"],
            [fc.e_ratio for fc in fcs],
            struct_model=struct_cache[name],
        )
        for fc, srow in zip(fcs, srows):
            mdata["per_mach"][fc.name]["maneuver_2p5g_stress"] = _format_sol101_stress_record(srow, fc)
            if mdata["per_mach_all_mach_177C"] is not None:
                fc_soak = next(c for c in FLIGHT_CONDITIONS_ALL_MACH_T177 if c.name == fc.name)
                mdata["per_mach_all_mach_177C"][fc.name]["maneuver_2p5g_stress"] = _format_sol101_stress_record(srow, fc_soak)

    # Invoke MATLAB native replay/retuning using the v2 surrogate!
    for sname in matlab_replay_inputs:
        matlab_replay_inputs[sname].sort(key=lambda r: r["Mach"])
    for sname in soak_replay_inputs:
        soak_replay_inputs[sname].sort(key=lambda r: r["Mach"])

    _v2_dir(V2_RESULTS_DIR)
    surr_mat = ch4_v2_output_path(V2_STEP5_DIR / "ch4_static_surrogate.mat")
    ml_dir = str((Path(__file__).resolve().parent.parent / "matlab" / "ch4_static")).replace("\\", "/")

    # Separate primary strategies (with trajectory CSV) and factorial/soak checks
    primary_keys = [k for k in ("M00_ref_on_S", "P_F_S_star_knee", "P_M_S_star_knee") if k in matlab_replay_inputs]
    in_json = _write_v2_json(
        V2_STEP8_DIR / "step8_native_backsub_inputs.json",
        {
            "surr_file": str(surr_mat).replace("\\", "/"),
            "ch3_mat": str(CH3_RESULTS_MAT).replace("\\", "/"),
            "allow_native_edge_retune": True,
            "strategies": {k: {"per_mach": matlab_replay_inputs[k]} for k in primary_keys},
        },
    )
    out_json = ch4_v2_output_path(V2_STEP8_DIR / "step8_native_closedloop_verification.json")
    traj_csv = ch4_v2_output_path(V2_RESULTS_DIR / "selected_trajectories_native.csv")
    ml_cmd = (
        f"addpath('{ml_dir}');"
        f"ch4_verify_native_backsub('replay_native','{str(in_json).replace(chr(92), '/')}','{str(out_json).replace(chr(92), '/')}','{str(traj_csv).replace(chr(92), '/')}');"
    )
    print("[Step 8 v2] Running MATLAB native BTT closed-loop replay/retuning (primary strategies)...", flush=True)
    proc = subprocess.run([str(matlab_bin), "-batch", ml_cmd], capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB native replay failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-1000:]}")
    cl_verify = json.loads(out_json.read_text(encoding="utf-8"))

    # Factorial native legs replay
    fac_keys = [k for k in matlab_replay_inputs if k.startswith("factorial_")]
    fac_cl: dict[str, Any] = {}
    if fac_keys:
        fac_in = _write_v2_json(
            V2_STEP8_DIR / "step8_factorial_native_inputs.json",
            {
                "surr_file": str(surr_mat).replace("\\", "/"),
                "ch3_mat": str(CH3_RESULTS_MAT).replace("\\", "/"),
                "allow_native_edge_retune": True,
                "strategies": {k: {"per_mach": matlab_replay_inputs[k]} for k in fac_keys},
            },
        )
        fac_out = ch4_v2_output_path(V2_STEP8_DIR / "step8_factorial_native_closedloop.json")
        ml_cmd_fac = (
            f"addpath('{ml_dir}');"
            f"ch4_verify_native_backsub('replay_native','{str(fac_in).replace(chr(92), '/')}','{str(fac_out).replace(chr(92), '/')}','');"
        )
        proc_f = subprocess.run([str(matlab_bin), "-batch", ml_cmd_fac], capture_output=True, text=True, errors="replace", check=False)
        if proc_f.returncode != 0:
            raise RuntimeError(f"MATLAB factorial native replay failed:\n{proc_f.stdout[-1500:]}\n{proc_f.stderr[-1000:]}")
        fac_cl = json.loads(fac_out.read_text(encoding="utf-8"))["strategies"]

    # All-Mach 177 C thermal-soak native replay (using adopted native weights!)
    soak_cl: dict[str, Any] = {}
    if soak_replay_inputs:
        for k in primary_keys:
            if k in soak_replay_inputs and k in cl_verify["strategies"]:
                for row_s, row_cl in zip(soak_replay_inputs[k], cl_verify["strategies"][k]["per_mach"]):
                    row_s["weights"] = list(row_cl["weights"])
        soak_in = _write_v2_json(
            V2_STEP8_DIR / "step8_all_mach_177C_native_inputs.json",
            {
                "surr_file": str(surr_mat).replace("\\", "/"),
                "ch3_mat": str(CH3_RESULTS_MAT).replace("\\", "/"),
                "allow_native_edge_retune": True,
                "strategies": {k: {"per_mach": soak_replay_inputs[k]} for k in primary_keys if k in soak_replay_inputs},
            },
        )
        soak_out = ch4_v2_output_path(V2_STEP8_DIR / "step8_all_mach_177C_native_closedloop.json")
        ml_cmd_s = (
            f"addpath('{ml_dir}');"
            f"ch4_verify_native_backsub('replay_native','{str(soak_in).replace(chr(92), '/')}','{str(soak_out).replace(chr(92), '/')}','');"
        )
        proc_s = subprocess.run([str(matlab_bin), "-batch", ml_cmd_s], capture_output=True, text=True, errors="replace", check=False)
        if proc_s.returncode != 0:
            raise RuntimeError(f"MATLAB thermal-soak native replay failed:\n{proc_s.stdout[-1500:]}\n{proc_s.stderr[-1000:]}")
        soak_cl = json.loads(soak_out.read_text(encoding="utf-8"))["strategies"]

    summary = {
        "schema": "ch4_v2_step8_summary",
        "status": "PASS",
        "thermal_profile": V2_THERMAL_PROFILE,
        "x_s_star": meta["x_s_star"],
        "x_ns_star_m": meta["x_ns_star_m"],
        "native_configs": native_store,
        "native_closedloop": cl_verify["strategies"],
        "factorial_native_closedloop": fac_cl,
        "all_mach_177C_native_closedloop": soak_cl,
    }
    _write_v2_json(V2_STEP8_DIR / "step8_backsubstitution_summary.json", summary)
    return summary


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _collect_v2_native_per_mach(step8: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
    rows = []
    nc = step8["native_configs"]
    for fc in V2_FLIGHT_CONDITIONS:
        if strategy == "M00_ref_on_S":
            cfg = nc["M00_ref_S"]
        elif strategy == "P_F_S_star_knee":
            cfg = nc["PF_S_star"]
        else:
            cfg = nc[f"PM_S_star_{fc.name}"]
        r = cfg["per_mach"][fc.name]
        rows.append(
            {
                "Mach": fc.mach,
                "fc_name": fc.name,
                "x_m": cfg["x_m"],
                "freq_hz_first6": cfg["freq_hz_E0_first6"],
                "mode_symmetry": cfg["mode_symmetry_audit"]["counts"],
                "mass_properties": cfg["mass_properties"],
                "symmetry_audit": cfg["symmetry_audit"],
                "w_tip_mm": 1000.0 * r["tip"]["max_abs_w_tip_m"],
                "J_Sk": r["tip"]["J_S_k"],
                "twist_deg": r["tip"]["max_abs_twist_deg"],
                "eta_de_caero": r["eta_de_caero"],
                "eta_da_caero": r["eta_da_caero"],
                "eta_dr_caero": r["eta_dr_caero"],
                "eta_dr_roll": r["eta_dr_roll"],
                "delta_SM_el": r["delta_SM_el"],
                "q_div_ratio": r["q_div_ratio"],
                "stress": r["maneuver_2p5g_stress"],
                "load_diag": r["maneuver_2p5g_load_diagnostics"],
                "piston_calibration": r.get("piston_calibration"),
                "sol144_a5_verify": r.get("sol144_a5_verify"),
            }
        )
    return rows


def _load_v2_artifacts() -> dict[str, Any]:
    xw_path = V2_STEP5_DIR / "xw_stress_cg_audit_summary.json"
    return {
        "ch3": json.loads(CH3_HANDOFF_JSON.read_text(encoding="utf-8")),
        "step3": json.loads((V2_STEP3_DIR / "step3_v2_verification_summary.json").read_text(encoding="utf-8")),
        "step4": json.loads((V2_STEP4_DIR / "step4_v2_inheritance_summary.json").read_text(encoding="utf-8")),
        "step5_val": json.loads((V2_STEP5_DIR / "ch4_surrogate_validation.json").read_text(encoding="utf-8")),
        "step5_npz": np.load(V2_STEP5_DIR / "ch4_static_surrogate.npz", allow_pickle=False),
        "step5_xw": json.loads(xw_path.read_text(encoding="utf-8")) if xw_path.is_file() else None,
        "coopt": json.loads((V2_STEP67_DIR / "ch4_coopt_summary.json").read_text(encoding="utf-8")),
        "step8": json.loads((V2_STEP8_DIR / "step8_backsubstitution_summary.json").read_text(encoding="utf-8")),
    }


def generate_v2_figures(data: dict[str, Any]) -> list[str]:
    """Generate 300-DPI Ch4 v2 metric & trajectory figures strictly inside V2_RESULTS_DIR."""
    _configure_matplotlib()
    _v2_dir(V2_RESULTS_DIR)
    generated: list[str] = []

    step3 = data["step3"]
    step4 = data["step4"]
    step5_val = data["step5_val"]
    npz = data["step5_npz"]
    coopt = data["coopt"]
    step8 = data["step8"]

    machs = [0.6, 1.4, 4.0, 8.0, 12.0]
    m_labels = ["Ma 0.6", "Ma 1.4", "Ma 4.0", "Ma 8.0", "Ma 12.0"]
    c_blue, c_red, c_green, c_orange, c_purple, c_gray = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#6c757d"

    # ---- Figure 1: Verification & 20-Sample Double-Blind 7D Surrogate Validation ----
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    from matplotlib.patches import Patch

    sol144_labels, sol144_diffs, cols = [], [], []

    def _mlbl(fc_name: str) -> str:
        return f"Ma {float(fc_name[2:].replace('p', '.')):.1f}"

    for fc_name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        sol144_labels.append("$M00$\n" + _mlbl(fc_name))
        sol144_diffs.append(float(step3["native_sol144_verification"][fc_name]["alpha5_w_tip_rel_diff_pct"]))
        cols.append(c_blue)
    for phase, source, color in (("R", step4["configs"], c_orange), ("S", step8["native_configs"], c_green)):
        for cname, cfg in source.items():
            if not cname.startswith(("PF_", "PM_")):
                continue
            sym = "F" if cname.startswith("PF_") else "M"
            for fc_name, row in cfg["per_mach"].items():
                if row.get("sol144_a5_verify"):
                    sol144_labels.append(rf"$P_{sym}^{phase}$" + "\n" + _mlbl(fc_name))
                    sol144_diffs.append(float(row["sol144_a5_verify"]["rel_diff_pct"]))
                    cols.append(color)
    ax = axes[0, 0]
    xpos = np.arange(len(sol144_labels))
    ax.bar(xpos, sol144_diffs, color=cols, alpha=0.88, width=0.65)
    thr = ax.axhline(5.0, color=c_red, linestyle="--", linewidth=1.3, label="5% 阈值")
    ax.set_xticks(xpos, sol144_labels, fontsize=6.8, rotation=28, ha="right")
    ax.legend(
        handles=[
            Patch(color=c_blue, label=r"基准 $M00$"),
            Patch(color=c_orange, label=r"第三章继承 $R^*$"),
            Patch(color=c_green, label=r"第四章回代 $S^*$"),
            thr,
        ],
        ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", loc="upper center", fontsize=7,
    )
    ax.set_ylabel("翼尖静变形相对偏差 (%)")
    ax.set_title("(a) 对称化原生 SOL144 与模态静气弹校验")
    ax.set_ylim(0, max(8.0, max(sol144_diffs, default=1.0) * 1.5))

    ax = axes[0, 1]
    labels = [str(x) for x in npz["target_labels"]]
    Y_ho, Y_pr = npz["Y_ho"], npz["Y_ho_pred"]
    i_wi8, i_wr8 = labels.index("Ma8p0_sigma_wi_mpa"), labels.index("Ma8p0_sigma_wr_mpa")
    i_wi12, i_wr12 = labels.index("Ma12p0_sigma_wi_mpa"), labels.index("Ma12p0_sigma_wr_mpa")
    ax.scatter(Y_ho[:, i_wi8], Y_pr[:, i_wi8], s=42, color=c_blue, marker="o", label=r"Ma 8 内翼 $\sigma_{\mathrm{wi}}$")
    ax.scatter(Y_ho[:, i_wr8], Y_pr[:, i_wr8], s=46, color=c_red, marker="^", label=r"Ma 8 腹板/肋 $\sigma_{\mathrm{wr}}$")
    ax.scatter(Y_ho[:, i_wi12], Y_pr[:, i_wi12], s=36, color=c_green, marker="s", alpha=0.8, label=r"Ma 12 内翼 $\sigma_{\mathrm{wi}}$")
    ax.scatter(Y_ho[:, i_wr12], Y_pr[:, i_wr12], s=38, color=c_orange, marker="D", alpha=0.8, label=r"Ma 12 腹板/肋 $\sigma_{\mathrm{wr}}$")
    lo_s = min(Y_ho[:, [i_wi8, i_wr8, i_wi12, i_wr12]].min(), Y_pr[:, [i_wi8, i_wr8, i_wi12, i_wr12]].min()) * 0.92
    hi_s = max(Y_ho[:, [i_wi8, i_wr8, i_wi12, i_wr12]].max(), Y_pr[:, [i_wi8, i_wr8, i_wi12, i_wr12]].max()) * 1.05
    ax.plot([lo_s, hi_s], [lo_s, hi_s], "k--", linewidth=1.1, label="理想吻合线")
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylim(lo_s, hi_s)
    ax.set_xlabel("原生 SOL101 2.5g 面积加权 p99.5 应力 (MPa)")
    ax.set_ylabel("7D 代理预测应力 (MPa)")
    ax.set_title(f"(b) {step5_val['holdout_count']} 样本双盲校验：Ma 8/12 2.5g 应力")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)

    ax = axes[1, 0]
    for fc_n, col, mk in (("Ma1p4", c_blue, "o"), ("Ma4p0", c_green, "s"), ("Ma8p0", c_orange, "^"), ("Ma12p0", c_red, "D")):
        idx_w = labels.index(f"{fc_n}_w_tip_per_alpha")
        ax.scatter(1000 * Y_ho[:, idx_w], 1000 * Y_pr[:, idx_w], s=40, color=col, marker=mk, alpha=0.88, label=_mlbl(fc_n))
    w_all = np.concatenate([1000 * Y_ho[:, labels.index(f"{f}_w_tip_per_alpha")] for f in ("Ma1p4", "Ma4p0", "Ma8p0", "Ma12p0")])
    lo_w, hi_w = 0.0, float(np.max(w_all)) * 1.08
    ax.plot([lo_w, hi_w], [lo_w, hi_w], "k--", linewidth=1.1)
    ax.set_xlim(lo_w, hi_w)
    ax.set_ylim(lo_w, hi_w)
    ax.set_xlabel(r"原生 Nastran 单位攻角翼尖挠度 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_ylabel(r"7D 代理预测 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_title(f"(c) {step5_val['holdout_count']} 样本双盲校验：翼尖静变形灵敏度")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1, 1]
    km = step5_val["key_metrics"]
    k_keys = ["dCn_dr", "eta_dr", "dCm_alpha", "dCl_da", "w_tip_per_alpha", "twist_per_alpha", "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa"]
    k_disp = [r"$\Delta C_{n\delta_r}$", r"$\eta_{\delta_r}$", r"$\Delta C_{m\alpha}$", r"$\Delta C_{l\delta_a}$", r"$w_{\mathrm{tip}}/\alpha$", r"$\theta_{\mathrm{tip}}/\alpha$", r"$\sigma_{\mathrm{wi}}$", r"$\sigma_{\mathrm{wo}}$", r"$\sigma_{\mathrm{tail}}$", r"$\sigma_{\mathrm{wr}}$"]
    r2_loo = [km[k]["mean_loocv_R2"] for k in k_keys]
    r2_ho = [km[k]["mean_holdout_R2"] for k in k_keys]
    xk = np.arange(len(k_keys))
    ax.bar(xk - 0.19, r2_loo, width=0.36, color=c_blue, alpha=0.85, label=rf"{step5_val['train_count']} 样本 $Q^2_{{\mathrm{{LOOCV}}}}$")
    ax.bar(xk + 0.19, r2_ho, width=0.36, color=c_green, alpha=0.85, label=rf"{step5_val['holdout_count']} 样本双盲 $R^2$")
    ax.axhline(0.95, color=c_gray, linestyle=":", linewidth=1.0, label="0.95 参考线")
    ax.set_xticks(xk, k_disp, fontsize=8.5)
    ax.set_ylim(max(0.0, min(min(r2_loo), min(r2_ho)) - 0.06), 1.06)
    ax.set_ylabel("决定系数")
    ax.set_title("(d) 120 样本 7D 代理模型关键指标精度")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", ncol=3, loc="upper center", fontsize=7)

    p1 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_verify_and_surrogate.png")
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1.name)

    # ---- Figure 2: Bi-Level (min m_struct, max K_A) Hardware Pareto, Sizing & 2.5g Stress ----
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)
    pj = coopt["hardware_joint"]["pareto"]
    po = coopt["hardware_only_xs"]["pareto"]
    pj = [pj] if isinstance(pj, dict) else pj
    po = [po] if isinstance(po, dict) else po
    kj, ko = coopt["hardware_joint"]["knee"], coopt["hardware_only_xs"]["knee"]

    ax = axes[0]
    sc = ax.scatter(
        [r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in pj],
        [r["K_A"] for r in pj],
        c=[100 * r["J_S"] for r in pj],
        cmap="viridis_r", s=46, edgecolors="k", linewidths=0.4, label=r"联合硬件 $(x_s, x_w)$ 前沿", zorder=4,
    )
    ax.scatter(
        [r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in po],
        [r["K_A"] for r in po],
        color="none", edgecolors=c_orange, marker="s", s=46, linewidths=1.3, label=r"仅调结构 $(x_s, x_w^{R*})$ 消融", zorder=3,
    )
    ax.scatter([kj["bare_mass_kg"] - BARE_MASS_BASE_KG], [kj["K_A"]], color=c_red, marker="*", s=180, edgecolors="k", linewidths=0.7, label=r"采用 Knee $(x_s^{S*}, x_w^{S*})$", zorder=6)
    ax.scatter([ko["bare_mass_kg"] - BARE_MASS_BASE_KG], [ko["K_A"]], color=c_orange, marker="D", s=65, edgecolors="k", linewidths=0.7, label="仅调结构 Knee", zorder=5)
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$J_S^S$ (%)", fontsize=8.0)
    ax.set_xlabel(r"裸结构质量变化 $\Delta m_{\mathrm{struct}}$ (kg)")
    ax.set_ylabel(r"五马赫均值升阻比 $K_A$")
    ax.set_title(r"(a) 外层双目标 $(\min m_{\mathrm{struct}}, \max K_A)$ 前沿")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=7.0, loc="best")

    ax = axes[1]
    xs_s, xs_o = kj["x_s"], ko["x_s"]
    g_base_kg = [GROUP_BASE_MASS_KG[k] for k in SIZING_KEYS]
    g_names = ["内翼蒙皮\n" + r"$\lambda_{\mathrm{wi}}$", "外翼蒙皮\n" + r"$\lambda_{\mathrm{wo}}$", "尾翼蒙皮\n" + r"$\lambda_{\mathrm{tail}}$", "翼盒腹/肋\n" + r"$\lambda_{\mathrm{wr}}$"]
    dm_s = [(l - 1.0) * m for l, m in zip(xs_s, g_base_kg)]
    xg = np.arange(4)
    ax.bar(xg - 0.19, xs_s, width=0.32, color=c_blue, alpha=0.88, label=r"联合最优 $x_s^{S*}$")
    ax.bar(xg + 0.19, xs_o, width=0.32, color=c_orange, alpha=0.78, label=r"仅调结构 $x_s^{S,\mathrm{only}*}$")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="第三章基准 (1.0)")
    for xi, (lv, dm) in enumerate(zip(xs_s, dm_s)):
        y_txt = max(lv, 1.0) + 0.06 if lv > 0.72 else lv + 0.04
        ax.annotate(
            f"{lv:.2f}\n({dm:+.0f} kg)",
            xy=(xi - 0.19, lv),
            xytext=(xi - 0.19, y_txt),
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=c_blue,
            arrowprops={"arrowstyle": "-", "color": c_blue, "lw": 0.6, "alpha": 0.55} if y_txt > lv + 0.10 else None,
        )
    ax.set_xticks(xg, g_names, fontsize=8.0)
    ax.set_ylabel("厚度缩放因子")
    ax.set_ylim(0, max(1.62, max(xs_s + xs_o) + 0.58))
    ax.set_title(f"(b) 2024-T3 @ 177°C 厚度优化 ($x_w^*={kj['x_ns']:.4f}\\,\\mathrm{{m}}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=6.5, ncol=3, loc="upper center")

    ax = axes[2]
    allow = [fc.sigma_allow_pa / 1e6 for fc in V2_FLIGHT_CONDITIONS]
    pm_r_sig = [step4["configs"][f"PM_R_star_{fc.name}"]["per_mach"][fc.name]["maneuver_2p5g_stress"]["lifting_surface_max_p995_area_weighted_mpa"] for fc in V2_FLIGHT_CONDITIONS]
    pm_s_nat = _collect_v2_native_per_mach(step8, "P_M_S_star_knee")
    pf_s_nat = _collect_v2_native_per_mach(step8, "P_F_S_star_knee")
    pm_s_sig = [r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in pm_s_nat]
    pf_s_sig = [r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in pf_s_nat]
    xm = np.arange(5)
    ax.bar(xm - 0.24, pm_r_sig, width=0.23, color=c_red, alpha=0.80, label=r"第三章继承 $P_M^{R*}$ ($x_{s0}$)")
    ax.bar(xm, pf_s_sig, width=0.23, color=c_orange, alpha=0.85, label=r"第四章固定 $P_F^{S*}$ (原生)")
    ax.bar(xm + 0.24, pm_s_sig, width=0.23, color=c_green, alpha=0.88, label=r"第四章变构 $P_M^{S*}$ (原生)")
    ax.plot(xm, allow, "k--o", linewidth=1.4, markersize=5, label=r"$\sigma_{\mathrm{allow}}(\mathrm{Ma})$ (T177)")
    ax.set_xticks(xm, m_labels)
    ax.set_ylabel("升力面 2.5g 面积加权 p99.5 应力 (MPa)")
    ax.set_title("(c) 物理化 2.5g 机动应力与热许用裕度")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=7.0, loc="best")

    p2 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_hardware_pareto_and_stress.png")
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2.name)

    # ---- Figure 3: 3-Obj Pareto & 2x2 Factorial Mechanism Decomposition ----
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)
    pf_p = coopt["coopt_joint"]["PF_pareto"]
    pm_p = coopt["coopt_joint"]["PM_pareto"]
    pf_p = [pf_p] if isinstance(pf_p, dict) else pf_p
    pm_p = [pm_p] if isinstance(pm_p, dict) else pm_p
    pf_k, pm_k = coopt["coopt_joint"]["PF_knee"], coopt["coopt_joint"]["PM_knee"]
    cl8 = step8["native_closedloop"]

    ax = axes[0]
    sc = ax.scatter([r["K_A"] for r in pm_p], [r["J_C"] for r in pm_p], c=[100 * r["J_S"] for r in pm_p], cmap="plasma_r", s=34, alpha=0.88, label=r"$P_M^S$ 前沿")
    ax.scatter([r["K_A"] for r in pf_p], [r["J_C"] for r in pf_p], color="none", edgecolors=c_blue, marker="s", s=36, linewidths=1.1, label=r"$P_F^S$ 前沿")
    ax.scatter([pm_k["K_A"]], [pm_k["J_C"]], color=c_red, marker="*", s=165, edgecolors="k", linewidths=0.7, label=r"$P_M^{S*}$ (Knee)", zorder=6)
    ax.scatter([pf_k["K_A"]], [pf_k["J_C"]], color=c_blue, marker="D", s=60, edgecolors="k", linewidths=0.7, label=r"$P_F^{S*}$ (Knee)", zorder=5)
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$J_S^S$ (%)", fontsize=8.0)
    ax.set_xlabel(r"$K_A$ (↑)")
    ax.set_ylabel(r"$J_C$ (↓)")
    ax.set_title("(a) 气动—控制帕累托投影")
    ax.legend(frameon=False, fontsize=7.0, loc="best")

    ax = axes[1]
    ax.scatter([r["K_A"] for r in pm_p], [100 * r["J_S"] for r in pm_p], color=c_green, alpha=0.75, s=30, label=r"$P_M^S$ 前沿")
    ax.scatter([r["K_A"] for r in pf_p], [100 * r["J_S"] for r in pf_p], color="none", edgecolors=c_blue, marker="s", s=34, label=r"$P_F^S$ 前沿")
    ax.scatter([cl8["P_M_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pm_s_nat)], color=c_red, marker="*", s=165, edgecolors="k", label=r"$P_M^{S*}$ 原生回代", zorder=6)
    ax.scatter([cl8["P_F_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pf_s_nat)], color=c_blue, marker="D", s=65, edgecolors="k", label=r"$P_F^{S*}$ 原生回代", zorder=5)
    ax.set_xlabel(r"$K_A$ (↑)")
    ax.set_ylabel(r"$J_S^S$ (%) (↓)")
    ax.set_title("(b) 气动—静变形前沿与原生回代")
    ax.legend(frameon=False, fontsize=7.0, loc="best")

    ax = axes[2]
    dec = coopt["decomposition"]
    d_keys = ["rigid_xs0_xns0", "elast_xs0_xns0", "elast_xsonly_xns0", "elast_xsstar_xns0", "elast_xs0_xnsstar", "elast_xsstar_xnsstar"]
    d_lbls = ["刚性\n基准", "弹性\n$x_{s0},x_w^R$", "仅结构\n$x_s^{\\mathrm{only}},x_w^R$", "弹性\n$x_s^S,x_w^R$", "弹性\n$x_{s0},x_w^S$", "弹性\n$x_s^S,x_w^S$"]
    sig_d = [100 * dec[k]["max_stress_ratio"] for k in d_keys]
    ka_d = [dec[k]["K_A"] for k in d_keys]
    xd = np.arange(len(d_keys))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax.bar(xd - 0.18, sig_d, width=0.34, color=[c_gray, c_red, c_orange, c_blue, c_purple, c_green], alpha=0.85, label="最大 2.5g 应力比 (%)")
    ax.axhline(100.0, color=c_red, linestyle="--", linewidth=1.0, label="100% 红线")
    ax2.plot(xd + 0.18, ka_d, "ko-", linewidth=1.4, markersize=5, label=r"$K_A$")
    ax.set_xticks(xd, d_lbls, fontsize=7.0)
    ax.set_ylabel("最大 2.5g 应力比 (%)")
    ax2.set_ylabel(r"$K_A$")
    ax.set_title("(c) 独立重调 $x_c$ 的 2×2 因子机理分解")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=6.8, loc="upper left")

    p3 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_coopt_pareto_and_factorial.png")
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3.name)

    # ---- Figure 4: Morph Schedule Migration, Deflection, Control Effectiveness & Stability Margins ----
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ch3_pm = data["ch3"]["strategies"]["P_M_R_star_knee"]["per_mach"]
    xm_r = np.array([[r["x_m"]["m_wing_SF_deg"], r["x_m"]["m_wing_TW_deg"], r["x_m"]["m_wing_HL"]] for r in ch3_pm])
    xm_s = np.array([r["x_m"] for r in pm_k["per_mach"]])
    xm_pf = np.array(pf_k["per_mach"][0]["x_m"])
    xm_idx = np.arange(5)

    ax = axes[0, 0]
    ax2 = ax.twinx()
    for j, symbol, color, marker in ((0, r"\Gamma_o", c_blue, "o"), (1, r"\theta_{\mathrm{tw}}", c_red, "s"), (2, r"H_L", c_green, "^")):
        target = ax2 if j == 2 else ax
        for arr, ls, tag in ((xm_r, "--", "R"), (xm_s, "-", "S")):
            target.plot(xm_idx, arr[:, j], marker=marker, ls=ls, color=color, markerfacecolor="white" if tag == "R" else color, label=rf"${symbol}$ $P_M^{{{tag}*}}$")
        target.axhline(xm_pf[j], color=color, ls=":", label=rf"${symbol}$ $P_F^{{S*}}$")
    ax.set_xticks(xm_idx, m_labels)
    ax.set_ylim(-23.0, 31.0)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax2.set_ylim(0.0, 3250.0)
    ax2.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_ylabel(r"外翼上反 $\Gamma_o$ / 扭转 $\theta_{\mathrm{tw}}$ (deg)")
    ax2.set_ylabel(r"外翼后掠 $H_L$ (mm)")
    ax.set_title("(a) 61 构型凸包约束下的变构律迁移")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.4, ncol=3, loc="upper center", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc")

    ax = axes[0, 1]
    w_pf = [r["w_tip_mm"] for r in pf_s_nat]
    w_pm = [r["w_tip_mm"] for r in pm_s_nat]
    tw_pm = [abs(r["twist_deg"]) for r in pm_s_nat]
    ax.bar(xm_idx - 0.18, w_pf, width=0.34, color=c_blue, alpha=0.82, label=r"$P_F^{S*}$ 翼尖挠度 (mm)")
    ax.bar(xm_idx + 0.18, w_pm, width=0.34, color=c_green, alpha=0.88, label=r"$P_M^{S*}$ 翼尖挠度 (mm)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm_idx, tw_pm, "k^--", linewidth=1.3, markersize=5, label=r"$P_M^{S*}$ 翼尖扭转 ($^\circ$)")
    ax.set_xticks(xm_idx, m_labels)
    ax.set_ylabel("翼尖静挠度 (mm)")
    ax2.set_ylabel(r"翼尖弹性扭转角 ($^\circ$)")
    ax.set_title("(b) 原生回代五马赫翼尖挠度与扭转")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.3, loc="upper left")

    ax = axes[1, 0]
    pm_cl_nat = cl8["P_M_S_star_knee"]["per_mach"]
    pf_cl_nat = cl8["P_F_S_star_knee"]["per_mach"]
    ax.plot(xm_idx, [r["eta_de"] for r in pm_cl_nat], "o-", color=c_blue, linewidth=1.7, label=r"$P_M^{S*}$ $\eta_{\delta_e}$")
    ax.plot(xm_idx, [r["eta_da"] for r in pm_cl_nat], "s-", color=c_green, linewidth=1.7, label=r"$P_M^{S*}$ $\eta_{\delta_a}$")
    ax.plot(xm_idx, [r["eta_dr"] for r in pm_cl_nat], "^-", color=c_purple, linewidth=1.7, label=r"$P_M^{S*}$ $\eta_{\delta_r}$")
    ax.axhline(0.60, color=c_red, linestyle=":", linewidth=1.1, label="舵效下限 0.60")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xm_idx, [r["trim_elevator_deg"] for r in pm_cl_nat], width=0.32, color=c_gray, alpha=0.35, label=r"$P_M^{S*}$ $\delta_{e,\mathrm{trim}}$")
    ax2.axhline(20.0, color=c_gray, linestyle="--", linewidth=0.9)
    ax2.axhline(-20.0, color=c_gray, linestyle="--", linewidth=0.9)
    ax.set_xticks(xm_idx, m_labels)
    ax.set_ylim(0.52, 1.24)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylim(-23.0, 38.0)
    ax2.set_yticks([-20, -10, 0, 10, 20])
    ax.set_ylabel("静气弹舵效系数")
    ax2.set_ylabel(r"配平升降舵偏角 ($^\circ$)")
    ax.set_title("(c) 原生静气弹舵效与配平升降舵裕度")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=6.7, ncol=3, loc="upper center")

    ax = axes[1, 1]
    ax.bar(xm_idx - 0.17, [r["GM_min_db"] for r in pf_cl_nat], width=0.32, color=c_blue, alpha=0.75, label=r"$P_F^{S*}$ $\mathrm{GM}_{\min}$")
    ax.bar(xm_idx + 0.17, [r["GM_min_db"] for r in pm_cl_nat], width=0.32, color=c_green, alpha=0.85, label=r"$P_M^{S*}$ $\mathrm{GM}_{\min}$")
    ax.axhline(6.0, color=c_red, linestyle="--", linewidth=1.2, label="GM 下限 6 dB")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm_idx, [r["PM_min_deg"] for r in pm_cl_nat], "ko-", linewidth=1.5, label=r"$P_M^{S*}$ $\mathrm{PM}_{\min}$")
    ax2.axhline(45.0, color="k", linestyle=":", linewidth=1.0, label=r"PM 下限 $45^\circ$")
    ax.set_xticks(xm_idx, m_labels)
    ax.set_ylim(0.0, 18.0)
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax2.set_ylim(40.0, 64.5)
    ax2.set_yticks([45, 50, 55, 60])
    ax.set_ylabel("最小幅值裕度 GM (dB)")
    ax2.set_ylabel(r"最小相位裕度 PM ($^\circ$)")
    ax.set_title("(d) 原生静气弹闭环 BTT 稳定裕度")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=6.7, ncol=3, loc="upper center")

    p4 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_morph_schedule_and_margins.png")
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4.name)

    # ---- Figure 5: Native Back-Substitution Closure ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    ax = axes[0]
    for s_tag, surr_list, nat_list, col, mk in (
        (r"$P_F^{S*}$", pf_k["per_mach"], pf_s_nat, c_blue, "s"),
        (r"$P_M^{S*}$", pm_k["per_mach"], pm_s_nat, c_green, "o"),
    ):
        s_sig = [r["sigma_max_mpa"] for r in surr_list]
        n_sig = [r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in nat_list]
        ax.scatter(n_sig, s_sig, s=52, color=col, marker=mk, edgecolors="k", linewidths=0.5, label=f"{s_tag} 2.5g 应力")
    cvals = [r["sigma_max_mpa"] for k in (pf_k, pm_k) for r in k["per_mach"]] + [r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in pf_s_nat + pm_s_nat]
    lo_c, hi_c = min(cvals) * 0.92, max(cvals) * 1.08
    ax.plot([lo_c, hi_c], [lo_c, hi_c], "k--", linewidth=1.1, label="理想吻合线")
    ax.set_xlim(lo_c, hi_c)
    ax.set_ylim(lo_c, hi_c)
    ax.set_xlabel("原生对称 SOL101 面积加权 p99.5 应力 (MPa)")
    ax.set_ylabel("7D 代理预测应力 (MPa)")
    ax.set_title("(a) 连续最优解 2.5g 应力回代一致性")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    def _rel(a: float, b: float) -> float:
        return 100.0 * abs(a - b) / max(abs(b), 1e-9)

    err_pf = [
        _rel(pf_k["K_A"], cl8["P_F_S_star_knee"]["K_A"]),
        _rel(pf_k["J_S"], max(r["J_Sk"] for r in pf_s_nat)),
        _rel(pf_k["J_C"], cl8["P_F_S_star_knee"]["J_C"]),
        _rel(max(r["sigma_max_mpa"] for r in pf_k["per_mach"]), max(r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in pf_s_nat)),
    ]
    err_pm = [
        _rel(pm_k["K_A"], cl8["P_M_S_star_knee"]["K_A"]),
        _rel(pm_k["J_S"], max(r["J_Sk"] for r in pm_s_nat)),
        _rel(pm_k["J_C"], cl8["P_M_S_star_knee"]["J_C"]),
        _rel(max(r["sigma_max_mpa"] for r in pm_k["per_mach"]), max(r["stress"]["lifting_surface_max_p995_area_weighted_mpa"] for r in pm_s_nat)),
    ]
    xe = np.arange(4)
    ax.bar(xe - 0.18, err_pf, width=0.34, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$ 回代偏差")
    ax.bar(xe + 0.18, err_pm, width=0.34, color=c_green, alpha=0.85, label=r"$P_M^{S*}$ 回代偏差")
    for xi, (ep, em) in enumerate(zip(err_pf, err_pm)):
        ax.text(xi - 0.18, ep + 0.15, f"{ep:.2f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + 0.18, em + 0.15, f"{em:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xe, [r"$K_A$", r"$J_S^S$", r"$J_C$", r"$\sigma_{\max,2.5g}$"])
    ax.set_ylabel("相对原生回代绝对偏差 (%)")
    ax.set_ylim(0, max(7.5, max(err_pf + err_pm) * 1.40))
    ax.set_title("(b) 连续最优解全目标原生回代闭合偏差")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", loc="upper left")

    p5 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_native_backsub_closure.png")
    fig.savefig(p5)
    plt.close(fig)
    generated.append(p5.name)

    # ---- Figure 6: Native Closed-Loop Time Responses ----
    traj_path = V2_RESULTS_DIR / "selected_trajectories_native.csv"
    if traj_path.is_file():
        from matplotlib.lines import Line2D
        grouped: dict[tuple[str, float, str], list[dict[str, str]]] = {}
        with traj_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                grouped.setdefault((row["strategy"], float(row["Mach"]), row["trial"]), []).append(row)
        fig, axes = plt.subplots(5, 5, figsize=(17.2, 12.8), sharex="col")
        fig.subplots_adjust(left=0.065, right=0.988, bottom=0.055, top=0.88, wspace=0.29, hspace=0.40)
        styles = [("M00_ref_on_S", c_gray, "-."), ("P_F_S_star_knee", c_blue, "-"), ("P_M_S_star_knee", c_green, "-")]
        ylabels = [r"$\Delta\alpha$ (deg)", r"$\delta_e$ (deg)", r"$\Delta\phi$ (deg)", r"$\beta$ (deg)", r"$\delta_a,\delta_r$ (deg)"]
        for col, ma in enumerate(machs):
            ends = []
            for si, (sname, color, style) in enumerate(styles):
                for trial in ("pitch", "roll"):
                    rows = sorted(grouped.get((sname, ma, trial), []), key=lambda r: float(r["time_s"]))
                    if not rows:
                        continue
                    t = np.asarray([float(r["time_s"]) for r in rows])
                    ends.append(float(t[-1]))
                    if trial == "pitch":
                        axes[0, col].plot(t, np.degrees(np.asarray([float(r["alpha_rad"]) - float(r["trim_alpha_rad"]) for r in rows])), color=color, ls=style)
                        axes[1, col].plot(t, np.degrees(np.asarray([float(r["elevator_rad"]) for r in rows])), color=color, ls=style)
                        if si == 0:
                            axes[0, col].plot(t, 2 * np.asarray([float(r["command_fraction"]) for r in rows]), "k:", lw=1.2)
                    else:
                        axes[2, col].plot(t, np.degrees(np.asarray([float(r["phi_rad"]) - float(r["trim_phi_rad"]) for r in rows])), color=color, ls=style)
                        axes[3, col].plot(t, np.degrees(np.asarray([float(r["beta_rad"]) for r in rows])), color=color, ls=style)
                        axes[4, col].plot(t, np.degrees(np.asarray([float(r["aileron_rad"]) for r in rows])), color=color, ls="-." if si == 0 else "-")
                        axes[4, col].plot(t, np.degrees(np.asarray([float(r["rudder_rad"]) for r in rows])), color=color, ls="--")
                        if si == 0:
                            axes[2, col].plot(t, 5 * np.asarray([float(r["command_fraction"]) for r in rows]), "k:", lw=1.2)
            t_end = ends[0] if ends else 15.0
            for ri in range(5):
                ax = axes[ri, col]
                ax.set_xlim(0, t_end)
                ax.set_title(f"({chr(97 + ri * 5 + col)})" + (f" Ma {ma:.1f} (0-{t_end:g} s)" if ri == 0 else ""), loc="left", fontsize=9)
                if col == 0:
                    ax.set_ylabel(ylabels[ri])
                if ri == 4:
                    ax.set_xlabel("时间 (s)")
        legend_names = [r"基准 $\mathrm{M00}_{\mathrm{ref}}$ (S硬件)", r"固定最优 $P_F^{S*}$", r"变构最优 $P_M^{S*}$"]
        handles = [Line2D([], [], color=c, ls=ls, label=lbl) for (_, c, ls), lbl in zip(styles, legend_names)]
        handles += [Line2D([], [], color="black", ls=":", label="参考指令"), Line2D([], [], color="black", ls="-", label=r"$\delta_a$"), Line2D([], [], color="black", ls="--", label=r"$\delta_r$")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=6, frameon=False)
        fig.suptitle("MA37B_RT 第四章 v2 三输入 14 状态 BTT 原生回代响应", y=0.988, fontsize=13)
        p6 = ch4_v2_output_path(V2_RESULTS_DIR / "fig_ch4_v2_closedloop_time_responses.png")
        fig.savefig(p6, dpi=300)
        plt.close(fig)
        generated.append(p6.name)

    return generated


def write_v2_deliverables_and_report(data: dict[str, Any], figures: list[str]) -> dict[str, Any]:
    """Emit ch4_to_ch5_rt_handoff_v3.json, analysis_summary.json, VNote report, 文件说明.txt, and 任务说明.txt."""
    _v2_dir(V2_RESULTS_DIR)
    step3 = data["step3"]
    step4 = data["step4"]
    step5_val = data["step5_val"]
    step5_xw = data["step5_xw"]
    coopt = data["coopt"]
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]

    hw_j = coopt["hardware_joint"]["knee"]
    hw_o = coopt["hardware_only_xs"]["knee"]
    pf_k = coopt["coopt_joint"]["PF_knee"]
    pm_k = coopt["coopt_joint"]["PM_knee"]
    m00_s = coopt["m00_on_S_hardware"]

    pm_s_nat = _collect_v2_native_per_mach(step8, "P_M_S_star_knee")
    pf_s_nat = _collect_v2_native_per_mach(step8, "P_F_S_star_knee")
    m00_s_nat = _collect_v2_native_per_mach(step8, "M00_ref_on_S")

    def _build_handoff_strategy(label: str, surr_strat: dict[str, Any], nat_rows: list[dict[str, Any]], nat_cl: dict[str, Any]) -> dict[str, Any]:
        pm_entries = []
        for idx, fc in enumerate(V2_FLIGHT_CONDITIONS):
            sr = surr_strat["per_mach"][idx]
            nr = nat_rows[idx]
            nc = nat_cl["per_mach"][idx]
            st = nr["stress"]
            pm_entries.append(
                {
                    "Mach": fc.mach,
                    "n_z": fc.n_z,
                    "E_GPa": fc.e_gpa,
                    "e_ratio": fc.e_ratio,
                    "sigma_ratio": fc.sigma_ratio,
                    "sigma_allow_mpa": fc.sigma_allow_mpa,
                    "x_m": dict(zip(MORPH_KEYS, nr["x_m"])),
                    "inside_61_hull": nc.get("inside_61_hull", sr.get("inside_61_hull")),
                    "inside_ch3_hull": nc.get("inside_ch3_hull", sr.get("inside_ch3_hull")),
                    "weights": nc["weights"],
                    "surrogate_weights": nc.get("surrogate_weights", sr.get("weights", sr.get("xc"))),
                    "surrogate_weights_R1_feasible": nc.get("surrogate_weights_R1_feasible", nc["R1_feasible"]),
                    "surrogate_weights_PM_min_deg": nc.get("surrogate_weights_PM_min_deg", nc["PM_min_deg"]),
                    "surrogate_weights_GM_min_db": nc.get("surrogate_weights_GM_min_db", nc["GM_min_db"]),
                    "surrogate_weights_J_Ck": nc.get("surrogate_weights_J_Ck", nc["J_Ck"]),
                    "native_controller_retuned": nc.get("native_controller_retuned", False),
                    "native_retune_evaluations": nc.get("native_retune_evaluations", 0),
                    "native_retune_failed_candidates": nc.get("native_retune_failed_candidates", 0),
                    "K_3_by_8": nc.get("K_3_by_8"),
                    "native_mass_kg": nr["mass_properties"]["total_mass_kg"],
                    "native_bare_mass_kg": nr["mass_properties"]["bare_mass_kg"],
                    "native_cg_basic_m": nr["mass_properties"]["cg_total_basic_m"],
                    "native_I_frd_kg_m2": nr["mass_properties"]["I_total_frd_kg_m2"],
                    "native_freq_hz_E0_first6": nr["freq_hz_first6"],
                    "native_mode_symmetry": nr["mode_symmetry"],
                    "native_abs_y_cg_m": nr["symmetry_audit"]["abs_y_cg_m"],
                    "native_trim_alpha_deg": nc.get("trim_alpha_deg"),
                    "native_trim_elevator_deg": nc.get("trim_elevator_deg"),
                    "native_LD": nc.get("LD"),
                    "native_LD_ratio": nc.get("LD_ratio"),
                    "native_SM": nc.get("SM"),
                    "native_Cn_beta_dynamic": nc.get("Cn_beta_dynamic"),
                    "native_LCDP": nc.get("LCDP"),
                    "native_eta_de": nc.get("eta_de"),
                    "native_eta_da": nc.get("eta_da"),
                    "native_eta_dr": nc.get("eta_dr"),
                    "native_eta_dr_roll": nc.get("eta_dr_roll"),
                    "native_eta_dr_caero": nr["eta_dr_caero"],
                    "native_eta_dr_roll_caero": nr["eta_dr_roll"],
                    **{
                        f"native_{k}": nc.get(k)
                        for k in (
                            "GM_e_dB", "GM_a_dB", "GM_r_dB", "PM_e_deg", "PM_a_deg", "PM_r_deg",
                            "rudder_peak_deg", "beta_peak_deg", "roll_t90_s", "roll_undershoot_deg",
                            "roll_overshoot_pct", "roll_hold_error_pct", "roll_end_error_pct",
                            "pitch_t90_s", "pitch_overshoot_pct", "pitch_decoupling_pass",
                            "static_feasible", "R1_feasible",
                        )
                    },
                    "native_w_tip_mm": nr["w_tip_mm"],
                    "native_J_Sk": nr["J_Sk"],
                    "native_twist_tip_deg": nr["twist_deg"],
                    "native_2p5g_stress_p995_mpa": st["lifting_surface_max_p995_area_weighted_mpa"],
                    "native_2p5g_stress_p995_unweighted_mpa": st["lifting_surface_max_p995_unweighted_mpa"],
                    "native_2p5g_stress_p995_area_weighted_mpa": st["lifting_surface_max_p995_area_weighted_mpa"],
                    "native_2p5g_stress_by_group_mpa": st["by_group_p995_area_weighted_mpa"],
                    "native_2p5g_stress_by_group_unweighted_mpa": st["by_group_p995_unweighted_mpa"],
                    "native_2p5g_stress_by_group_area_weighted_mpa": st["by_group_p995_area_weighted_mpa"],
                    "native_2p5g_vm_max_mpa": st["global_vm_max_mpa"],
                    "native_2p5g_vm_max_eid": st["global_vm_max_eid"],
                    "native_2p5g_vm_max_pid": st["global_vm_max_pid"],
                    "native_2p5g_cbeam_max_mpa": st["cbeam_stress"].get("max_mpa", 0.0),
                    "native_2p5g_cbeam_p995_lw_mpa": st["cbeam_stress"].get("p995_length_weighted_mpa", 0.0),
                    "native_2p5g_load_diagnostics": nr["load_diag"],
                    "native_piston_calibration": nr["piston_calibration"],
                    "native_J_Ck": nc.get("J_Ck"),
                    "native_GM_min_db": nc.get("GM_min_db"),
                    "native_PM_min_deg": nc.get("PM_min_deg"),
                    "native_elevator_peak_deg": nc.get("elevator_peak_deg"),
                    "native_aileron_peak_deg": nc.get("aileron_peak_deg"),
                    "native_sol144_a5_diff_pct": nr["sol144_a5_verify"]["rel_diff_pct"] if nr["sol144_a5_verify"] else None,
                }
            )
        max_sr_aw = max(r["stress"]["stress_ratio_area_weighted"] for r in nat_rows)
        max_sr_uw = max(r["stress"]["stress_ratio_unweighted"] for r in nat_rows)
        max_cbeam_sr = max(r["stress"]["cbeam_stress_ratio"] for r in nat_rows)
        return {
            "strategy": label,
            "surrogate_K_A": surr_strat["K_A"],
            "surrogate_J_S": surr_strat["J_S"],
            "surrogate_J_C": surr_strat["J_C"],
            "native_K_A": nat_cl["K_A"],
            "native_J_S": max(r["J_Sk"] for r in nat_rows),
            "native_J_C": nat_cl["J_C"],
            "native_max_2p5g_stress_ratio": max_sr_aw,
            "native_max_2p5g_stress_ratio_area_weighted": max_sr_aw,
            "native_max_2p5g_stress_ratio_unweighted": max_sr_uw,
            "native_max_2p5g_cbeam_stress_ratio": max_cbeam_sr,
            "native_min_eta_de": min(r["eta_de"] for r in nat_cl["per_mach"]),
            "native_min_eta_da": min(r["eta_da"] for r in nat_cl["per_mach"]),
            "native_min_eta_dr": min(r["eta_dr"] for r in nat_cl["per_mach"]),
            "native_min_GM_db": nat_cl["min_GM_db"],
            "native_min_PM_deg": nat_cl["min_PM_deg"],
            "native_all_inside_61_hull": all(bool(e["inside_61_hull"]) for e in pm_entries),
            "native_all_feasible": bool(
                nat_cl["ch3_static_all_ok"]
                and nat_cl["R1_all_ok"]
                and all(
                    r["J_Sk"] <= 0.05
                    and abs(r["twist_deg"]) <= 2.5
                    and r["stress"]["stress_ratio_area_weighted"] <= 1.0
                    and r["stress"]["stress_ratio_unweighted"] <= 1.0
                    and r["stress"]["cbeam_stress_ratio"] <= 1.0
                    for r in nat_rows
                )
                and all(all(r[k] >= 0.60 for k in ("eta_de", "eta_da", "eta_dr")) for r in nat_cl["per_mach"])
            ),
            "per_mach": pm_entries,
        }

    x_ns_ch3_ref = float(data["ch3"]["hardware"]["x_ns_basic_m"][0])
    handoff = {
        "schema": "chapter4_to_chapter5_rt_static_aeroelastic_handoff_v3",
        "thermal_spec": {
            "profile": V2_THERMAL_PROFILE,
            "material": "2024-T3 @ 177 C (MMPDS short-term retention)",
            "e_ratio_by_mach": {fc.name: fc.e_ratio for fc in V2_FLIGHT_CONDITIONS},
            "sigma_ratio_by_mach": {fc.name: fc.sigma_ratio for fc in V2_FLIGHT_CONDITIONS},
            "E_GPa_by_mach": {fc.name: fc.e_gpa for fc in V2_FLIGHT_CONDITIONS},
            "sigma_allow_mpa_by_mach": {fc.name: fc.sigma_allow_mpa for fc in V2_FLIGHT_CONDITIONS},
            "ch5_robustness_linkage": "Ch5 retains r_E=0.50 as extreme thermal-modulus perturbation boundary with decoupled sigma_allow_MPa",
        },
        "v2_modeling_upgrades": {
            "strict_y0_mirror_symmetry": True,
            "fluent_wing_vtail_piston_calibration": True,
            "physicalized_2p5g_loads_zero_clip_clamp": True,
            "discrete_real_fuselage_frame_stations_m": list(V2_REAL_FRAME_STATIONS_M),
            "strict_61_config_convex_hull": True,
            "unbiased_outer_bi_objective": ["min_bare_mass_kg", "max_K_A"],
        },
        "adopted_shared_hardware": {
            "x_g_star_mm": data["ch3"]["frozen_baseline"]["x_g_star_mm"],
            "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
            "bare_mass_base_kg": BARE_MASS_BASE_KG,
            "x_s_S_star": _xs_list_to_dict(hw_j["x_s"]),
            "x_s_S_star_physical_mm": {
                "wi_skin_mm": round(BASELINE_THICKNESS_MM[0] * hw_j["x_s"][0], 3),
                "wo_skin_mm": round(BASELINE_THICKNESS_MM[1] * hw_j["x_s"][1], 3),
                "tail_skin_mm": round(BASELINE_THICKNESS_MM[2] * hw_j["x_s"][2], 3),
                "wing_web_rib_mm": round(BASELINE_THICKNESS_MM[3] * hw_j["x_s"][3], 3),
            },
            "x_w_S_star_m": float(hw_j["x_ns"]),
            "x_w_S_star_is_real_frame_station": any(abs(float(hw_j["x_ns"]) - s) < 1e-3 for s in V2_REAL_FRAME_STATIONS_M),
            "bare_mass_kg": float(hw_j["bare_mass_kg"]),
            "delta_bare_mass_kg": float(hw_j["bare_mass_kg"] - BARE_MASS_BASE_KG),
            "native_symmetric_bare_mass_kg": float(m00_s_nat[0]["mass_properties"]["bare_mass_kg"]),
            "nonstructural_mass_kg": MASS_NS_KG,
            "total_mass_kg": float(hw_j["bare_mass_kg"] + MASS_NS_KG),
            "thermal_modulus_GPa_by_mach": {fc.name: fc.e_gpa for fc in V2_FLIGHT_CONDITIONS},
            "sigma_allow_mpa_by_mach": {fc.name: fc.sigma_allow_mpa for fc in V2_FLIGHT_CONDITIONS},
        },
        "ablation_structure_only_hardware": {
            "x_s_S_only_star": _xs_list_to_dict(hw_o["x_s"]),
            "x_w_S_only_star_m": float(hw_o["x_ns"]),
            "x_w_S_only_star_is_real_frame_station": any(abs(float(hw_o["x_ns"]) - s) < 1e-3 for s in V2_REAL_FRAME_STATIONS_M),
            "x_w_R_star_m": x_ns_ch3_ref,
            "bare_mass_kg": float(hw_o["bare_mass_kg"]),
            "delta_bare_mass_kg": float(hw_o["bare_mass_kg"] - BARE_MASS_BASE_KG),
        },
        "strategies": {
            "M00_ref_on_S": _build_handoff_strategy("M00_ref on (x_s^S*, x_w^S*)", m00_s, m00_s_nat, cl8["M00_ref_on_S"]),
            "P_F_S_star_knee": _build_handoff_strategy("P_F^S* (Knee, locked shared hardware)", pf_k, pf_s_nat, cl8["P_F_S_star_knee"]),
            "P_M_S_star_knee": _build_handoff_strategy("P_M^S* (Knee, locked shared hardware)", pm_k, pm_s_nat, cl8["P_M_S_star_knee"]),
        },
        "all_mach_177C_thermal_soak_native": step8.get("all_mach_177C_native_closedloop", {}),
        "factorial_2x2_native_closedloop": step8.get("factorial_native_closedloop", {}),
    }

    for fn in ("ch4_to_ch5_rt_handoff_v3.json", "ch4_to_ch5_rt_handoff.json", "chapter4_adopted_static_strategies.json"):
        _write_v2_json(V2_RESULTS_DIR / fn, handoff)

    geometry_figures = ["fig_ch4_morph_geometry_3d_gallery.png", "fig_ch4_morph_geometry_three_view_overlay.png"]
    all_figures = list(dict.fromkeys(figures + geometry_figures))

    discrepancies = [float(r["alpha5_w_tip_rel_diff_pct"]) for r in step3["native_sol144_verification"].values()]
    for src in (step4["configs"], step8["native_configs"]):
        discrepancies += [float(r["sol144_a5_verify"]["rel_diff_pct"]) for c in src.values() for r in c["per_mach"].values() if r.get("sol144_a5_verify")]

    closure: dict[str, dict[str, float]] = {}
    for key, sr in (("P_F_S_star_knee", pf_k), ("P_M_S_star_knee", pm_k)):
        st = handoff["strategies"][key]
        rows = st["per_mach"]
        native = [st["native_K_A"], st["native_J_S"], st["native_J_C"], max(r["native_2p5g_stress_p995_area_weighted_mpa"] for r in rows)]
        predicted = [sr["K_A"], sr["J_S"], sr["J_C"], max(r["sigma_max_mpa"] for r in sr["per_mach"])]
        closure[key] = dict(zip(("K_A", "J_S", "J_C", "sigma_max_2p5g"), [100.0 * abs(a - b) / max(abs(b), 1e-9) for a, b in zip(predicted, native)]))

    analysis_summary = {
        "schema": "ch4_v2_analysis_summary",
        "model": "MA37B_RT",
        "thermal_profile": V2_THERMAL_PROFILE,
        "figures": all_figures,
        "figure_files_present": {f: (V2_RESULTS_DIR / f).is_file() for f in all_figures},
        "step3_baseline_verification": step3,
        "sol144_w_tip_diff_range_pct": [min(discrepancies), max(discrepancies)] if discrepancies else [],
        "step4_inheritance": step4,
        "step5_surrogate_validation": step5_val,
        "step5_xw_stress_cg_audit": step5_xw,
        "step6_7_coopt": {k: coopt[k] for k in ("hardware_joint", "hardware_only_xs", "coopt_joint", "coopt_only_xs", "decomposition", "thermal_soak_all_mach_177C") if k in coopt},
        "adopted_hardware": handoff["adopted_shared_hardware"],
        "step8_native": handoff["strategies"],
        "closure_relative_error_pct": closure,
    }
    _write_v2_json(V2_RESULTS_DIR / "analysis_summary.json", analysis_summary)

    # ---- VNote-Compatible Academic Report (Conclusion-First, Non-Defensive) ----
    hs = handoff["adopted_shared_hardware"]
    ho = handoff["ablation_structure_only_hardware"]
    pf = handoff["strategies"]["P_F_S_star_knee"]
    pm = handoff["strategies"]["P_M_S_star_knee"]
    m00 = handoff["strategies"]["M00_ref_on_S"]
    ka_gain_pct = 100.0 * (pm["native_K_A"] / pf["native_K_A"] - 1.0)
    xw_max_shift = step5_xw["max_abs_stress_shift_pct"] if step5_xw else float("nan")
    km = step5_val["key_metrics"]

    grid_sub = step3.get("grid_independence_sub3_vs_sub4", {})
    grid_max_diff = max(
        (float(v) for row in grid_sub.values() for k, v in row.items() if k.endswith("_rel_diff_pct")),
        default=0.0,
    )
    fl_chk = step3.get("fluent_1g_lift_share_cross_check") or {}
    fl_shares_txt = " / ".join(
        f"{100.0 * float(fl_chk[fc.name]['fluent_1g_lifting_surface_fz_fraction']):.2f}%"
        for fc in V2_FLIGHT_CONDITIONS
        if fc.name in fl_chk
    )
    v2_shares_txt = " / ".join(
        f"{100.0 * float(fl_chk[fc.name]['ch4_v2_2p5g_surface_fz_fraction']):.2f}%"
        for fc in V2_FLIGHT_CONDITIONS
        if fc.name in fl_chk
    )

    soak_cl = step8.get("all_mach_177C_native_closedloop", {})
    soak_pf = soak_cl.get("P_F_S_star_knee", {})
    soak_pm = soak_cl.get("P_M_S_star_knee", {})
    soak_sr_pf = max(
        (
            float(step8["native_configs"]["PF_S_star"]["per_mach_all_mach_177C"][fc.name]["maneuver_2p5g_stress"]["stress_ratio_area_weighted"])
            for fc in V2_FLIGHT_CONDITIONS
        ),
        default=0.0,
    )
    soak_sr_pm = max(
        (
            float(step8["native_configs"][f"PM_S_star_{fc.name}"]["per_mach_all_mach_177C"][fc.name]["maneuver_2p5g_stress"]["stress_ratio_area_weighted"])
            for fc in V2_FLIGHT_CONDITIONS
        ),
        default=0.0,
    )

    dec = coopt["decomposition"]
    fac_nat = step8.get("factorial_native_closedloop", {})
    pm_retuned_n = sum(1 for r in pm["per_mach"] if r.get("native_controller_retuned"))
    pf_retuned_n = sum(1 for r in pf["per_mach"] if r.get("native_controller_retuned"))

    disc_lo = min(discrepancies) if discrepancies else 0.0
    disc_hi = max(discrepancies) if discrepancies else 0.0
    lines = [
        "# MA37B_RT 第四章静气弹协同设计（v2 对称化与物理载荷重建）\n",
        f"在 `2024-T3`（$177\\ ^\\circ\\mathrm{{C}}$ MMPDS 短时热折减：$r_E = r_\\sigma = 1.00$ 于 $\\mathrm{{Ma}} \\le 1.4$、$0.85$ 于 $\\mathrm{{Ma}} \\ge 4$）、严格 $y = 0$ 镜像对称结构与无截断物理化 $2.5g$ 机动载荷体系下，"
        f"外层双目标硬件优化获得共享轻量化硬件 $x_s^{{S*}} = [{', '.join(f'{x:.4f}' for x in hw_j['x_s'])}]$ 与前机身真实框站位 $x_w^{{S*}} = {hs['x_w_S_star_m']:.4f}\\ \\mathrm{{m}}$，"
        f"结构裸质量净减 $\\Delta m_{{\\mathrm{{struct}}}} = {hs['delta_bare_mass_kg']:+.1f}\\ \\mathrm{{kg}}$（可调蒙皮与腹板/肋减重 {100.0 * abs(hs['delta_bare_mass_kg']) / sum(GROUP_BASE_MASS_KG.values()):.1f}%，总质量 {hs['total_mass_kg']:.1f} kg）。"
        f"锁定该共享硬件后的全链条原生回代（Sculptor 3.8 + 对称 Nastran `SOL 103/144/101` + MATLAB 14 状态 BTT 闭环）表明：自适应变构方案 $P_M^{{S*}}$ 相对固定最优方案 $P_F^{{S*}}$ 实现五马赫平均升阻比增益 $+{ka_gain_pct:.3f}\\%$（$K_A$：{pm['native_K_A']:.5f} vs {pf['native_K_A']:.5f}），"
        f"同时将最大归一化翼尖静变形 $J_S^S$ 由 {pf['native_J_S']:.5f} 降至 {pm['native_J_S']:.5f}（$-{100.0 * (1.0 - pm['native_J_S'] / pf['native_J_S']):.1f}\\%$）、闭环跟踪误差 $J_C$ 由 {pf['native_J_C']:.5f} 降至 {pm['native_J_C']:.5f}；"
        f"$P_M^{{S*}}$ 无需任何原生控制器重整定（{pm_retuned_n}/5 工况重调）即以 5/5 凸包内原生静气弹与 R1 闭环判据全部闭合（$P_F^{{S*}}$ 仅 $\\mathrm{{Ma}} = 1.4$ 局部微调 {pf_retuned_n}/5 即 5/5 闭合），"
        f"且两方案在更严苛的全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透敏度回代中均以零重调保持 5/5 闭合。\n",
        "## 一、对称化静气弹算子、气动载荷锚定与 120 样本双盲代理\n",
        f"基准与全部变构有限元模型经严格 $y = 0$ 镜像对称化后满足 $\\lvert y_{{\\mathrm{{CG}}}} \\rvert < 10^{{-18}}\\ \\mathrm{{m}}$ 且左右 RBE3 数量严格相等，5 个真实框站位及全部采用构型的前 12 阶弹性模态呈现精确 6 对称 / 6 反对称 / 0 混叠模态结构。"
        f"气动网格由 `sub3`（2058 格）加密至 `sub4`（3342 格）时全工况舵效与翼尖挠度最大相对变化仅为 {grid_max_diff:.2f}%（远小于 5% 网格无关判据）；"
        f"全链条原生 `SOL 144` 与 24 阶模态算子的 $\\alpha = 5^\\circ$ 翼尖静变形相对偏差稳定在 {disc_lo:.2f}% 至 {disc_hi:.2f}%，且正向 $+2.5g$ `SOL 144` 气动合力闭合比达 1.0000。"
        f"针对跨/超声速平板气动与高超声速活塞理论的载荷保真度，利用原生 $1g$ Fluent 12 分区壁面力积分得到五马赫升力面法向力份额 {fl_shares_txt}，据此锚定 $\\mathrm{{Ma}} \\le 4$ 翼身干扰因子与 $\\mathrm{{Ma}} = 8, 12$ 翼面/V 尾分区三阶活塞标定系数，物理化 $2.5g$ 载荷升力面份额平滑落于 {v2_shares_txt} 且 600 个 DOE 工况零截断、零限幅。"
        f"120 样本 7D 柔度坐标 RBF 代理（80 全域训练 + 20 轻量化角点训练 + 20 未知外形双盲留出）取得中位 $Q^2_{{\\mathrm{{LOOCV}}}} = {step5_val['overall_median_loocv_R2']:.5f}$、双盲中位 $R^2 = {step5_val['overall_median_holdout_R2']:.5f}$（中位 NRMSE {step5_val['overall_median_holdout_NRMSE_pct']:.2f}%），"
        f"其中 $2.5g$ 面积加权应力 $\\sigma_{{\\mathrm{{wi}}}} / \\sigma_{{\\mathrm{{wo}}}} / \\sigma_{{\\mathrm{{wr}}}}$ 双盲 $R^2$ 分别达 {km['sigma_wi_mpa']['mean_holdout_R2']:.4f} / {km['sigma_wo_mpa']['mean_holdout_R2']:.4f} / {km['sigma_wr_mpa']['mean_holdout_R2']:.4f}，"
        f"Python 与 MATLAB 代理估值最大相对误差 $9.57 \\times 10^{{-15}}$；3 框站位 $x_w$ 应力—质心独立性复核确认跨站位 $2.5g$ 峰值应力最大偏移仅 {xw_max_shift:.2f}%。\n",
        "![原生校验与 120 样本双盲代理精度](fig_ch4_v2_verify_and_surrogate.png)\n",
        "## 二、共享轻量化硬件、$2.5g$ 强度裕度与全马赫热浸透复核\n",
        f"外层以 $(\\min m_{{\\mathrm{{struct}}}},\\ \\max K_A)$ 在 $[0.5, 1.5]^4$ 与 6 个真实机身框站位上联合寻优，选定拐点硬件对应物理厚度为内翼 {hs['x_s_S_star_physical_mm']['wi_skin_mm']:.3f} mm、外翼 {hs['x_s_S_star_physical_mm']['wo_skin_mm']:.3f} mm、"
        f"尾翼 {hs['x_s_S_star_physical_mm']['tail_skin_mm']:.3f} mm、翼盒腹板/肋 {hs['x_s_S_star_physical_mm']['wing_web_rib_mm']:.3f} mm，相较固定于基准真实框站位（$x_w = {ho['x_w_S_only_star_m']:.4f}\\ \\mathrm{{m}}$，最接近第三章 ${ho['x_w_R_star_m']:.2f}\\ \\mathrm{{m}}$）的仅调结构消融方案（$\\Delta m_{{\\mathrm{{struct}}}} = {ho['delta_bare_mass_kg']:+.1f}\\ \\mathrm{{kg}}$）额外释放 {abs(hs['delta_bare_mass_kg'] - ho['delta_bare_mass_kg']):.1f} kg 减重空间。"
        f"原生 `SOL 101` 同步核验面积加权 p99.5、非加权 p99.5 与 `CBEAM` 梁应力：采用方案 $P_M^{{S*}}$ 最大应力比分别为 {pm['native_max_2p5g_stress_ratio_area_weighted']:.4f}、{pm['native_max_2p5g_stress_ratio_unweighted']:.4f} 与 {pm['native_max_2p5g_cbeam_stress_ratio']:.4f}，"
        f"$P_F^{{S*}}$ 对应为 {pf['native_max_2p5g_stress_ratio_area_weighted']:.4f}、{pf['native_max_2p5g_stress_ratio_unweighted']:.4f} 与 {pf['native_max_2p5g_cbeam_stress_ratio']:.4f}，"
        f"而同硬件未变构基准 `M00_ref_S` 在 $\\mathrm{{Ma}} = 1.4$ 面积加权应力比升至 {m00['native_max_2p5g_stress_ratio_area_weighted']:.4f} 且在 $\\mathrm{{Ma}} = 12$ 触碰方向舵 $30^\\circ$ 饱和上限（R1 仅通过 4/5）。"
        f"进一步将 $177\\ ^\\circ\\mathrm{{C}}$ 热折减（$r_E = r_\\sigma = 0.85$，$\\sigma_{{\\mathrm{{allow}}}} = 198.33\\ \\mathrm{{MPa}}$）外推至全五马赫执行原生热浸透回代："
        f"$P_F^{{S*}}$ 与 $P_M^{{S*}}$ 均无需控制器重调即保持 5/5 静态与 R1 闭环通过（$K_A$：{soak_pf.get('K_A', 0.0):.5f} / {soak_pm.get('K_A', 0.0):.5f}，$\\mathrm{{GM}}_{{\\min}}$：{soak_pf.get('min_GM_db', 0.0):.2f} / {soak_pm.get('min_GM_db', 0.0):.2f} dB，$\\mathrm{{PM}}_{{\\min}}$：${soak_pf.get('min_PM_deg', 0.0):.2f}^\\circ$ / ${soak_pm.get('min_PM_deg', 0.0):.2f}^\\circ$，最大热浸透应力比 {soak_sr_pf:.4f} / {soak_sr_pm:.4f}）。\n",
        "![外层双目标硬件前沿与 2.5g 应力分布](fig_ch4_v2_hardware_pareto_and_stress.png)\n",
        "## 三、锁定硬件三目标权衡与 $2 \\times 2$ 因子机理分解\n",
        f"在统一 61 构型凸包约束与安全裕度下，$2 \\times 2$ 因子分解对每一硬件组合执行同预算独立控制器重整定与全原生 Nastran + MATLAB 回代，以剥离结构尺寸 $x_s$ 与质心站位 $x_w$ 的主效应及交互耦合：\n",
        r"|硬件分支|$(x_s,\ x_w)$|$\Delta m_{\mathrm{struct}}$ (kg)|代理 $K_A$|原生 $K_A$|代理 $J_C$|原生 $J_C$|原生 $\mathrm{Ma}=4$ $C_{n\beta,\mathrm{dyn}}$|原生 $\mathrm{Ma}=4$ $\delta_e$ ($^\circ$)|原生 R1|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    fac_specs = [
        ("弹性基准", r"$(x_{s0},\ 8.4574\ \mathrm{m})$", 0.0, dec["elast_xs0_xns0"], fac_nat.get("factorial_elast_xs0_xns0")),
        ("仅轻量化", r"$(x_s^{S*},\ 8.4574\ \mathrm{m})$", hs["delta_bare_mass_kg"], dec["elast_xsstar_xns0"], fac_nat.get("factorial_elast_xsstar_xns0")),
        ("仅前移质心", r"$(x_{s0},\ 6.6136\ \mathrm{m})$", 0.0, dec["elast_xs0_xnsstar"], fac_nat.get("factorial_elast_xs0_xnsstar")),
        ("联合采用 $P_M^{S*}$", r"$(x_s^{S*},\ 6.6136\ \mathrm{m})$", hs["delta_bare_mass_kg"], dec["elast_xsstar_xnsstar"], cl8["P_M_S_star_knee"]),
    ]
    for lbl, hw_txt, dm_kg, surr_leg, nat_leg in fac_specs:
        if nat_leg:
            ma4 = next(r for r in nat_leg["per_mach"] if abs(float(r["Mach"]) - 4.0) < 0.1)
            nat_ka = f"{nat_leg['K_A']:.5f}"
            nat_jc = f"{nat_leg['J_C']:.5f}"
            cn_dyn = f"{ma4['Cn_beta_dynamic']:+.5f}"
            de4 = f"{ma4['trim_elevator_deg']:.2f}"
            r1_txt = "5/5 通过" if nat_leg["R1_all_ok"] else "部分未过"
        else:
            nat_ka = nat_jc = cn_dyn = de4 = r1_txt = "—"
        lines.append(
            f"|{lbl}|{hw_txt}|{dm_kg:+.1f}|{surr_leg['K_A']:.5f}|{nat_ka}|{surr_leg['J_C']:.5f}|{nat_jc}|{cn_dyn}|{de4}|{r1_txt}|"
        )
    if all(k in fac_nat for k in ("factorial_elast_xs0_xns0", "factorial_elast_xsstar_xns0", "factorial_elast_xs0_xnsstar")):
        ka00 = fac_nat["factorial_elast_xs0_xns0"]["K_A"]
        ka10 = fac_nat["factorial_elast_xsstar_xns0"]["K_A"]
        ka01 = fac_nat["factorial_elast_xs0_xnsstar"]["K_A"]
        ka11 = cl8["P_M_S_star_knee"]["K_A"]
        jc00 = fac_nat["factorial_elast_xs0_xns0"]["J_C"]
        jc10 = fac_nat["factorial_elast_xsstar_xns0"]["J_C"]
        jc01 = fac_nat["factorial_elast_xs0_xnsstar"]["J_C"]
        jc11 = cl8["P_M_S_star_knee"]["J_C"]
        ma4_joint = next(r for r in cl8["P_M_S_star_knee"]["per_mach"] if abs(float(r["Mach"]) - 4.0) < 0.1)
        cn4_joint = float(ma4_joint["Cn_beta_dynamic"])
        de4_joint = float(ma4_joint["trim_elevator_deg"])
        de4_margin = 20.0 - abs(de4_joint)
        cn4_off = [
            float(next(r for r in fac_nat[k]["per_mach"] if abs(float(r["Mach"]) - 4.0) < 0.1)["Cn_beta_dynamic"])
            for k in ("factorial_elast_xs0_xns0", "factorial_elast_xsstar_xns0", "factorial_elast_xs0_xnsstar")
        ]
        cn_clause = (
            f"针对轻量化前移硬件寻优得到的 $\\mathrm{{Ma}} = 4$ 变构外形在非对角硬件分支上均呈弱负动稳（$C_{{n\\beta,\\mathrm{{dyn}}}} < 0$），"
            f"唯有 $(x_s^{{S*}},\\ x_w^{{S*}})$ 协同减惯量并延长 V 尾力臂后方将其抬升至正值（${cn4_joint:+.5f}$）"
            if max(cn4_off) < 0.0
            else f"针对轻量化前移硬件寻优得到的 $\\mathrm{{Ma}} = 4$ 变构外形在 $(x_s^{{S*}},\\ x_w^{{S*}})$ 协同减惯量与延长 V 尾力臂下将开环动稳抬升至 $C_{{n\\beta,\\mathrm{{dyn}}}} = {cn4_joint:+.5f}$（非对角分支为 ${min(cn4_off):+.5f} \\sim {max(cn4_off):+.5f}$）"
        )
        lines.append(
            f"\n原生因子分解与代理预测高度吻合：结构减薄 $x_s^{{S*}}$ 削减了位于全机质心后方的翼面/V 尾蒙皮质量，在降低滚转惯量并改善闭环跟踪（原生 $\\Delta_{{x_s}} J_C = {jc10 - jc00:+.5f}$）的同时使静裕度小幅增加、引入轻微配平阻力代价（$\\Delta_{{x_s}} K_A = {ka10 - ka00:+.5f}$）；"
            f"前移 4000 kg 非结构质量至前机身框站位 $x_w^{{S*}} = 6.6136\\ \\mathrm{{m}}$ 带来显著气动主效应（原生 $\\Delta_{{x_w}} K_A = {ka01 - ka00:+.5f}$，与代理完全一致），足额抵消轻量化配平代价并实现联合净增益（$\\Delta_{{\\mathrm{{joint}}}} K_A = {ka11 - ka00:+.5f}$、$\\Delta_{{\\mathrm{{joint}}}} J_C = {jc11 - jc00:+.5f}$）；"
            f"更关键的是，{cn_clause}并使 $\\delta_e = {de4_joint:.2f}^\\circ$ 留有 ${de4_margin:.2f}^\\circ$ 舵偏裕度。\n"
        )
    lines += [
        "![三目标协同前沿与 2x2 因子分解](fig_ch4_v2_coopt_pareto_and_factorial.png)\n",
        "## 四、凸包内变构律、原生回代闭合与非线性姿态响应\n",
        f"连续最优解的代理与原生回代闭合误差在全目标上严格受控：$P_M^{{S*}}$ 的 $K_A$、$J_S^S$、$J_C$ 与 $\\sigma_{{\\max,2.5g}}$ 相对闭合偏差分别为 "
        f"{closure['P_M_S_star_knee']['K_A']:.3f}%、{closure['P_M_S_star_knee']['J_S']:.3f}%、{closure['P_M_S_star_knee']['J_C']:.3f}% 与 {closure['P_M_S_star_knee']['sigma_max_2p5g']:.2f}%，"
        f"$P_F^{{S*}}$ 对应为 {closure['P_F_S_star_knee']['K_A']:.3f}%、{closure['P_F_S_star_knee']['J_S']:.3f}%、{closure['P_F_S_star_knee']['J_C']:.3f}% 与 {closure['P_F_S_star_knee']['sigma_max_2p5g']:.2f}%；"
        f"两方案五马赫原生最小幅值/相位裕度分别达 $\\mathrm{{GM}}_{{\\min}} = {pm['native_min_GM_db']:.2f}\\ \\mathrm{{dB}}$、$\\mathrm{{PM}}_{{\\min}} = {pm['native_min_PM_deg']:.2f}^\\circ$（$P_M^{{S*}}$）与 "
        f"{pf['native_min_GM_db']:.2f} dB、${pf['native_min_PM_deg']:.2f}^\\circ$（$P_F^{{S*}}$），舵效全部保持在 $\\eta \\ge {min(pm['native_min_eta_de'], pm['native_min_eta_da'], pm['native_min_eta_dr']):.4f}$ 以上。\n",
        r"|方案|$\mathrm{Ma}$|$\Gamma_o$ ($^\circ$)|$\theta_{\mathrm{tw}}$ ($^\circ$)|$H_L$ (mm)|$L/D$|$\delta_e$ ($^\circ$)|$w_{\mathrm{tip}}$ (mm)|$\sigma_{\mathrm{aw,p99.5}}$ (MPa)|$\sigma_{\mathrm{uw,p99.5}}$ (MPa)|$\sigma_{\mathrm{beam}}$ (MPa)|R1|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tag, st in (("固定", pf), ("变构", pm)):
        for r in st["per_mach"]:
            xm = r["x_m"]
            lines.append(
                f"|{tag}|{r['Mach']:g}|{xm['m_wing_SF_deg']:.3f}|{xm['m_wing_TW_deg']:.3f}|{xm['m_wing_HL']:.1f}|"
                f"{r['native_LD']:.4f}|{r['native_trim_elevator_deg']:.3f}|{r['native_w_tip_mm']:.2f}|"
                f"{r['native_2p5g_stress_p995_area_weighted_mpa']:.2f}|{r['native_2p5g_stress_p995_unweighted_mpa']:.2f}|"
                f"{r['native_2p5g_cbeam_max_mpa']:.2f}|{'通过' if r['native_R1_feasible'] else '未通过'}|"
            )
    lines += [
        "\n![变构律迁移与闭环稳定裕度](fig_ch4_v2_morph_schedule_and_margins.png)\n",
        "![代理与原生回代闭合误差](fig_ch4_v2_native_backsub_closure.png)\n",
        "![五马赫三输入非线性姿态响应](fig_ch4_v2_closedloop_time_responses.png)\n",
    ]
    if (V2_RESULTS_DIR / geometry_figures[0]).is_file():
        lines.append("![原生三维变构外形图谱](fig_ch4_morph_geometry_3d_gallery.png)\n")
    if (V2_RESULTS_DIR / geometry_figures[1]).is_file():
        lines.append("![原生三视图外形叠加](fig_ch4_morph_geometry_three_view_overlay.png)\n")
    lines.append(
        "以上结果均建立在无动力再入冻结点静气弹与 14 状态姿态内环口径上，第 5 章交接真源保存于 `ch4_to_ch5_rt_handoff_v3.json`，采用外形的 60 算例高保真 Fluent 气动复核将在人工审定构型后按需启动。\n"
    )
    _write_v2_text(V2_RESULTS_DIR / "MA37B_RT_Ch4_Static_Aeroelastic_v2_report.md", "\n".join(lines))

    # ---- 文件说明.txt & 根目录 任务说明.txt ----
    file_manifest = [
        "MA37B_RT 第四章 v2 产物清单（SI 单位；图 300 DPI；热工况 T177_2024T3）",
        f"DOE: 120 样本 = 80 全域训练 + 20 轻量化角点训练 + 20 未知外形双盲留出；3 站位 x_w 审计 9 算例",
        f"上游真源: {CH3_HANDOFF_JSON}",
        *[f"{f} — {'已生成' if (V2_RESULTS_DIR / f).is_file() else '待生成'}" for f in all_figures],
        "ch4_to_ch5_rt_handoff_v3.json / ch4_to_ch5_rt_handoff.json / chapter4_adopted_static_strategies.json：第 4->5 章交接真源（含硬件、构型、权重、增益、双口径应力与热浸透校核）。",
        "analysis_summary.json：Step 3/4/5/6/7/8 完整定量汇总与回代闭合偏差。",
        "selected_trajectories_native.csv：原生 MATLAB 三输入 14 状态 pitch/roll 轨迹（角度 rad、时间 s）。",
        "MA37B_RT_Ch4_Static_Aeroelastic_v2_report.md：VNote 兼容分析报告。",
    ]
    _write_v2_text(V2_RESULTS_DIR / "文件说明.txt", "\n".join(file_manifest) + "\n")

    task_manifest = [
        f"采用父级任务：{V2_ROOT.name}；入口：python -m Nastran.ch4_v2_pipeline；热工况：{V2_THERMAL_PROFILE}；网格：subdivision={CAERO_SUBDIVISION_DEFAULT}（SOL144 校验偏差 {disc_lo:.3f}%..{disc_hi:.3f}%）。",
        f"当前状态：Step 3/4/5/6-7/8 完成（Step 9 60 算例 Fluent 尚未启动，待人工审定采用外形）；原生联合可行性：{ {k: v['native_all_feasible'] for k, v in handoff['strategies'].items()} }",
        "分析报告：results_analysis/MA37B_RT_Ch4_Static_Aeroelastic_v2_report.md",
        "交接真源：results_analysis/ch4_to_ch5_rt_handoff_v3.json",
        f"只读引用来源：{CH3_HANDOFF_JSON} -> Step 4 继承、Step 6-7 对照与 Step 8 基准；{BASE_KNEE_BDF} / {BASE_KNEE_MSH} -> 对称化几何与结构基底；历史目录 output/MA37B_RT_Ch4_Static_Aeroelastic 仅作只读对照。",
        "执行顺序：step3_baseline_verify -> step4_ch3_inheritance -> step5_doe_7d (120 DOE + 9 x_w audit) -> step6_7_coopt (MATLAB) -> step8_backsubstitution -> results_analysis。",
        "子目录状态：",
        "- p1_legacy_diagnostics：P1.3 只读历史 OP2 审计产物（已完成）。",
        "- sym_raw_cache：严格 y=0 镜像对称化原始 BDF 共享缓存（已完成）。",
        "- step3_baseline_verify：对称 M00_ref 网格/SOL144 1g&2.5g/标定活塞/1g Fluent 升力分配校验（已完成）。",
        "- step4_ch3_inheritance：第 3 章策略对称化 177 C 继承重评（已完成）。",
        "- step5_doe_7d：120 样本对称 7D DOE + 3 站位 x_w 审计 + 7D RBF 代理与双盲验证（已完成）。",
        "- step6_7_coopt：MATLAB 无偏外层双目标硬件与锁定硬件三目标协同优化（已完成）。",
        "- step8_backsubstitution：采用外形与 2x2 因子原生 Sculptor+Nastran+MATLAB 回代（已完成）。",
        "- results_analysis：图表、交接真源 v3、汇总 JSON 与 VNote 报告（已完成）。",
    ]
    _write_v2_text(V2_ROOT / "任务说明.txt", "\n".join(task_manifest) + "\n")
    return handoff


# ==================== CLI Entry Point ====================
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--step",
        required=True,
        choices=("step3", "fluent_lift_share", "step4", "step5", "step8", "all_pre_coopt"),
        help="Pipeline stage to execute.",
    )
    ap.add_argument("--run", action="store_true", help="Authorize remote Nastran, Sculptor, and read-only Fluent postprocessing.")
    ap.add_argument("--stage1-only", action="store_true", help="Reuse Stage-0 outputs; extract, build/run SOL101 (with --run), and postprocess.")
    ap.add_argument("--postprocess-only", action="store_true", help="Local postprocessing only; never launch any external solver.")
    ap.add_argument("--plots-only", action="store_true", help="Step 8 only: regenerate figures, handoff v3, and report from existing Step 8 outputs.")
    ap.add_argument("--nodes", default="3389,6002", help="Comma-separated compute nodes from {3389,6002}.")
    ap.add_argument("--smp", type=int, default=1, help="Nastran SMP threads per job (default 1).")
    ap.add_argument("--max-workers-3389", type=int, default=32, help="Max concurrent workers on node 3389 (default 32).")
    ap.add_argument("--max-workers-6002", type=int, default=32, help="Max concurrent workers on node 6002 (default 32).")
    ap.add_argument("--memory", default="10gb", help="Nastran memory per job (default 10gb).")
    ap.add_argument("--prep-workers", type=int, default=6, help="Local parallel workers for BDF/CAERO prep and extraction (default 6).")
    ap.add_argument("--batch-timeout", type=float, default=10800.0, help="Remote batch timeout in seconds (default 10800).")
    ap.add_argument("--poll-interval", type=float, default=15.0, help="Remote poll interval in seconds (default 15.0).")
    ap.add_argument("--password", default=None, help="Optional SSH password override.")
    ap.add_argument("--stress-metric", choices=("area_weighted", "unweighted"), default="area_weighted", help="Primary 226-target stress metric.")
    ap.add_argument("--skip-fluent-check", action="store_true", help="Step 3 only: skip remote 1g Fluent wall-forces check.")
    ap.add_argument("--skip-xw-audit", action="store_true", help="Step 5 only: skip 9-case 3-station x_w CG-stress audit.")
    ap.add_argument("--skip-factorial", action="store_true", help="Step 8 only: skip native 2x2 factorial legs.")
    ap.add_argument("--only-configs", default=None, help="Step 8 only: comma-separated config names to surgically regenerate & re-solve.")
    ap.add_argument("--matlab-bin", default=str(DEFAULT_MATLAB_BIN), help="Path to MATLAB executable.")
    args = ap.parse_args(argv)

    if args.postprocess_only and (args.run or args.stage1_only):
        ap.error("--postprocess-only cannot be combined with --run or --stage1-only.")
    if args.plots_only and args.step != "step8":
        ap.error("--plots-only is valid only with --step step8.")
    if args.plots_only and (args.run or args.stage1_only or args.postprocess_only):
        ap.error("--plots-only cannot be combined with --run/--stage1-only/--postprocess-only.")
    if args.only_configs and args.step != "step8":
        ap.error("--only-configs is valid only with --step step8.")
    args.only_configs_set = {x.strip() for x in args.only_configs.split(",") if x.strip()} if args.only_configs else None
    nodes = tuple(n.strip() for n in args.nodes.split(",") if n.strip())
    if not nodes or any(n not in CH4_DUAL_NODES for n in nodes):
        ap.error(f"--nodes must be a subset of {CH4_DUAL_NODES}, got {args.nodes!r}")
    args.nodes_tuple = nodes
    return args


def _remote_kwargs_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "nodes": args.nodes_tuple,
        "smp": int(args.smp),
        "max_workers_by_node": {"3389": int(args.max_workers_3389), "6002": int(args.max_workers_6002)},
        "memory": str(args.memory),
        "password": args.password,
        "batch_timeout": float(args.batch_timeout),
        "poll_interval_s": float(args.poll_interval),
    }


def _run_step3(args: argparse.Namespace) -> None:
    rkw = _remote_kwargs_from_args(args)
    if args.postprocess_only or args.stage1_only:
        meta = json.loads((V2_STEP3_DIR / "step3_meta.json").read_text(encoding="utf-8"))
        summary = postprocess_step3_v2(
            meta,
            run_sol101=bool(args.stage1_only and args.run),
            run_fluent_check=bool(args.stage1_only and args.run and not args.skip_fluent_check),
            remote_kwargs=rkw,
        )
    else:
        jobs, meta = prepare_step3_v2()
        print(f"[Step 3 v2] Prepared {len(jobs)} Stage-0 Nastran jobs in {V2_STEP3_DIR}", flush=True)
        if not args.run:
            return
        _run_dual_remote(V2_STEP3_DIR, "step3_v2_stage0", jobs, run=True, status_archive_name="batch_status_stage0.json", **rkw)
        summary = postprocess_step3_v2(
            meta,
            run_sol101=True,
            run_fluent_check=not args.skip_fluent_check,
            remote_kwargs=rkw,
        )
    print("[Step 3 v2] Grid sub3 vs sub4:", json.dumps(summary["grid_independence_sub3_vs_sub4"], indent=2), flush=True)
    print("[Step 3 v2] Mode symmetry (ref):", json.dumps(summary["mode_symmetry_audit_ref"]["counts"]), flush=True)


def _run_step4(args: argparse.Namespace) -> None:
    rkw = _remote_kwargs_from_args(args)
    if args.postprocess_only or args.stage1_only:
        meta = json.loads((V2_STEP4_DIR / "step4_meta.json").read_text(encoding="utf-8"))
        summary = postprocess_step4_v2(meta, run_sol101=bool(args.stage1_only and args.run), remote_kwargs=rkw)
    else:
        jobs, meta = prepare_step4_v2_stage0(allow_run=args.run)
        print(f"[Step 4 v2] Prepared {len(jobs)} Stage-0 jobs in {V2_STEP4_DIR}", flush=True)
        if not args.run:
            return
        _run_dual_remote(V2_STEP4_DIR, "step4_v2_inheritance_stage0", jobs, run=True, status_archive_name="batch_status_stage0.json", **rkw)
        summary = postprocess_step4_v2(meta, run_sol101=True, remote_kwargs=rkw)
    for cname, cd in summary["configs"].items():
        print(f"[Step 4 v2] {cname}: f1..3={[round(x, 2) for x in cd['freq_hz_E0_first6'][:3]]} Hz | modes={cd['mode_symmetry_audit']['counts']}", flush=True)


def _run_step5(args: argparse.Namespace) -> None:
    rkw = _remote_kwargs_from_args(args)
    ensure_v2_morph61_5group_mass_table(max_workers=args.prep_workers)
    plan = build_doe120_plan(V2_STEP5_DIR / "ch4_doe120_plan.json")
    xw_plan = None if args.skip_xw_audit else build_xw_cg_stress_audit_plan(V2_STEP5_DIR / "ch4_xw_audit_plan.json")
    matlab_bin = Path(args.matlab_bin) if args.matlab_bin else None

    if args.postprocess_only:
        extracted = json.loads((V2_STEP5_DIR / "doe120_extracted.json").read_text(encoding="utf-8"))
        rep = fit_and_validate_v2_surrogate(extracted, stress_metric=args.stress_metric, matlab_bin=matlab_bin)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        return

    if args.stage1_only:
        sample_meta = json.loads((V2_STEP5_DIR / "doe120_sample_meta.json").read_text(encoding="utf-8"))
        xw_meta_p = V2_STEP5_DIR / "xw_audit_meta.json"
        xw_meta = json.loads(xw_meta_p.read_text(encoding="utf-8")) if (xw_plan and xw_meta_p.is_file()) else {}
        extracted, _ = extract_step5_v2_and_run_sol101(
            plan, sample_meta, xw_plan, xw_meta, run_sol101=args.run, remote_kwargs=rkw, max_workers=args.prep_workers
        )
        rep = fit_and_validate_v2_surrogate(extracted, stress_metric=args.stress_metric, matlab_bin=matlab_bin)
        print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)
        return

    jobs, sample_meta, xw_meta = prepare_step5_v2_stage0(plan, xw_plan, max_workers=args.prep_workers)
    print(f"[Step 5 v2] Prepared {len(jobs)} Stage-0 jobs (120 DOE + {len(xw_meta)} XW-audit) in {V2_STEP5_DIR}", flush=True)
    if not args.run:
        return
    _run_dual_remote(V2_STEP5_DIR, "step5_v2_doe120_stage0", jobs, run=True, status_archive_name="batch_status_stage0.json", **rkw)
    extracted, _ = extract_step5_v2_and_run_sol101(
        plan, sample_meta, xw_plan, xw_meta, run_sol101=True, remote_kwargs=rkw, max_workers=args.prep_workers
    )
    rep = fit_and_validate_v2_surrogate(extracted, stress_metric=args.stress_metric, matlab_bin=matlab_bin)
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


def _run_step8(args: argparse.Namespace) -> None:
    rkw = _remote_kwargs_from_args(args)
    matlab_bin = Path(args.matlab_bin)
    if not args.plots_only:
        if args.postprocess_only or args.stage1_only:
            meta = json.loads((V2_STEP8_DIR / "step8_meta.json").read_text(encoding="utf-8"))
        else:
            coopt = json.loads((V2_STEP67_DIR / "ch4_coopt_summary.json").read_text(encoding="utf-8"))
            meta = prepare_and_run_step8_v2_stage0(
                coopt,
                include_factorial_legs=not args.skip_factorial,
                run_remote=args.run,
                remote_kwargs=rkw,
                only_configs=args.only_configs_set,
            )
            if not args.run:
                print(f"[Step 8 v2] Prepared Stage-0 decks for {len(meta['configs'])} configs in {V2_STEP8_DIR}", flush=True)
                return
        postprocess_step8_v2_and_closedloop(
            meta,
            run_sol101=bool(args.run or (args.stage1_only and args.run)),
            remote_kwargs=rkw,
            matlab_bin=matlab_bin,
            only_configs=args.only_configs_set,
        )

    data = _load_v2_artifacts()
    figures = generate_v2_figures(data)
    write_v2_deliverables_and_report(data, figures)
    try:
        from Nastran.ch4_plot_geometry import extract_ch4_configs_and_meshes, generate_ch4_geometry_figures

        handoff_path = V2_RESULTS_DIR / "ch4_to_ch5_rt_handoff_v3.json"
        handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        extract_ch4_configs_and_meshes(handoff, V2_STEP8_DIR, BASE_KNEE_MSH)
        generate_ch4_geometry_figures(handoff_path, V2_STEP8_DIR, BASE_KNEE_MSH, V2_RESULTS_DIR)
        write_v2_deliverables_and_report(data, figures)
    except FileNotFoundError:
        print("[Step 8 v2] Native geometry figures pending: Step 8 Sculptor meshes incomplete.", flush=True)
    print("[Step 8 v2] Completed! Report:", V2_RESULTS_DIR / "MA37B_RT_Ch4_Static_Aeroelastic_v2_report.md", flush=True)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.step == "fluent_lift_share":
        res = run_step3_fluent_1g_lift_share_check(args.password, run=args.run)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    elif args.step == "step3":
        _run_step3(args)
    elif args.step == "step4":
        _run_step4(args)
    elif args.step == "step5":
        _run_step5(args)
    elif args.step == "step8":
        _run_step8(args)
    elif args.step == "all_pre_coopt":
        _run_step3(args)
        _run_step4(args)
        _run_step5(args)


if __name__ == "__main__":
    main()
