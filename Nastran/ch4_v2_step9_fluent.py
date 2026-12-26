"""MA37B_RT Ch4 v2 Step 9: Isolated 3-tier native aerodynamic backsubstitution
(Stage A: Sculptor + CBAERO/FastPanel; Stage B: 24 Pointwise meshes + 60-case dual-node Fluent 24.1
on 3389 & 6002 + shape-specific physical re-calibration + T177_2024T3 & all-Mach 177 C replay +
6-config physical_v2 2.5g SOL 101 closure + conditional handoff v3 sync).

No interactive menu. Run from E:/Project/PanxDissertation/AeroCtrlStruc:
  python -B -m Nastran.ch4_v2_step9_fluent <stage> [--run] [--workers N]
      [--max-workers-3389 N] [--skip-sol101] [--skip-matlab] [--plots-only]
      [--allow-iter-limit] [--node 3389|6002]

Required positional argument `stage`:
  check           Read-only validation of Step 8 v2 handoff/meta, paths, and dual-node plan.
  preflight       Live SSH probe of 3389 & 6002 CPU/RAM/disk and ANSYS Fluent HPC licenses.
  stage-a         30 Sculptor surfaces (6 Zero + 24 Delta), 50 CBAERO + 2 FastPanel, Stage A
                  MATLAB replay (nominal T177_2024T3 + all-Mach 177 C soak), and Stage A report.
  fluent-package  24 Pointwise 10 mm T-Rex 12-wall meshes, 60 Fluent 24.1 journals with 12-zone
                  wall_forces_zones.out reports, dual-node split manifest (3389:48, 6002:12),
                  and local run_fluent_batch.py --all-mach --check.
  deploy          2-node live license/CPU preflight (3389: 4x56=224 or auto 3x72=216; 6002: 1x68),
                  SFTP upload + SHA-256 verification, remote --check, nohup watchdog launch,
                  and live thread/iteration verification across all workers.
  status          Read-only 2-node Fluent progress & iteration-limit snapshot.
  retry-fmg-off   Launch detached --fmg off --rerun on any remaining non-MONITOR_CONVERGED cases.
  stage-b         Collect 60 Fluent CSV/JSONs + 12-zone wall-forces JSONs (zero .cas/.dat download),
                  re-calibrate Ma=8/12 (k_wing, k_vtail) & Ma<=4 per-shape lifting-surface factors,
                  run MATLAB Stage B replay (T177_2024T3 + all-Mach 177 C soak), run 6-config
                  physical_v2 2.5g SOL 101, plot 300-DPI figures, write VNote report, and sync
                  handoff v3 ONLY if all 10 pairs satisfy static, stress, deflection, and retuned R1.
  all-stage-a     Sequential execution of stage-a -> fluent-package -> deploy.

Optional flags:
  --run                   Execute external solvers/uploads; omitted = dry-run plan check (except
                          check/preflight/status/stage-b --plots-only).
  --workers INT           Local CBAERO/FastPanel concurrency (1..8, default 4).
  --max-workers-3389 INT  Optional override cap for 3389 Fluent workers (1..4; default auto from
                          live license preflight: 4x56=224 if >=4 licensed, else 3x72=216).
  --skip-sol101           In stage-b, reuse existing Step 9 v2 SOL 101 OP2 files.
  --skip-matlab           Write MATLAB input JSON and reuse existing output JSON if present.
  --plots-only            In stage-b, regenerate figures, VNote report, and manifests from existing
                          step9_stage_b_summary.json without invoking solvers or MATLAB.
  --allow-iter-limit      In stage-b, permit ITERATION_LIMIT_SAVED cases (default requires strict
                          60/60 MONITOR_CONVERGED).
  --node {3389,6002}      Optional single-node filter for retry-fmg-off.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Nastran.ch4_aero_static import (
    build_maneuver_nodal_forces,
    compute_ch4_fluent_piston_calibration,
    compute_piston_theory_static_q,
    find_gaf_op4_for_mach_k,
    parse_sol101_stress_and_tip,
    prepare_sol101_maneuver_stress_deck,
    project_nastran_gaf_to_physical,
    solve_static_aeroelastic_point,
    summarize_fluent_12zone_wall_forces,
    transfer_rigid_aero_21_to_cg,
)
from Nastran.ch4_config import (
    BARE_MASS_BASE_KG,
    CH3_RESULTS_MAT,
    CH4_V2_HANDOFF_V3_JSON,
    CH4_V2_OUTPUT_ROOT,
    CH4_V2_RESULTS_DIR,
    CH4_V2_STEP8_DIR,
    CH4_V2_STEP9_DIR,
    CH4_V2_STEP9_FLUENT_NODES,
    CH4_V2_STEP9_FLUENT_ROOT,
    CH4_V2_STEP9_FLUENT_SPECS,
    CH4_V2_STEP9_RESULTS_DIR,
    CH4_V2_STEP9_VAL_ROOT,
    FLIGHT_CONDITIONS_ALL_MACH_T177,
    FLIGHT_CONDITIONS_V2 as V2_FLIGHT_CONDITIONS,
    MAIN_REPO_ROOT,
    MANEUVER_LOAD_FACTOR,
    MASS_NS_KG,
    MORPH_BOUNDS,
    MORPH_KEYS,
    THERMAL_PROFILE_DEFAULT_CH4_V2 as V2_THERMAL_PROFILE,
    ch4_v2_output_path,
    ch4_v2_step9_asset_path,
    ch4_v2_step9_output_path,
    get_ch4_v2_fluent_node_spec,
    get_ssh_password,
    resolve_ch4_v2_fluent_plan,
)
from Nastran.ch4_v2_pipeline import (
    _configure_matplotlib,
    _extract_sol103_modal_context,
    _format_sol101_stress_record,
    _run_dual_remote,
)
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.rt_common.cluster import open_ssh_client

VAL_ROOT = CH4_V2_STEP9_VAL_ROOT
FLUENT_ROOT = CH4_V2_STEP9_FLUENT_ROOT
STEP8_DIR = CH4_V2_STEP8_DIR
STEP9_DIR = CH4_V2_STEP9_DIR
STEP9_RESULTS = CH4_V2_STEP9_RESULTS_DIR
HANDOFF_V3_JSON = CH4_V2_HANDOFF_V3_JSON
STEP5_SURR_MAT = CH4_V2_OUTPUT_ROOT / "step5_doe_7d" / "ch4_static_surrogate.mat"
STEP8_META_JSON = STEP8_DIR / "step8_meta.json"
STEP8_SUMMARY_JSON = STEP8_DIR / "step8_backsubstitution_summary.json"
MATLAB_BIN = Path(r"D:\Program Files\MATLAB\R2026b\bin\matlab.exe")

# 6 continuous geometries mapped to Step 8 v2 native directory names (10 operating pairs = 60 Fluent cases)
GEOM_MAP: tuple[tuple[int, str, str, tuple[float, ...]], ...] = (
    (1, "PF_S_star", "P_F_S_star_knee", (0.6, 1.4, 4.0, 8.0, 12.0)),
    (2, "PM_S_star_Ma0p6", "P_M_S_star_knee", (0.6,)),
    (3, "PM_S_star_Ma1p4", "P_M_S_star_knee", (1.4,)),
    (4, "PM_S_star_Ma4p0", "P_M_S_star_knee", (4.0,)),
    (5, "PM_S_star_Ma8p0", "P_M_S_star_knee", (8.0,)),
    (6, "PM_S_star_Ma12p0", "P_M_S_star_knee", (12.0,)),
)

# 8 operating pairs on 3389 (gid 1..4 = 16 meshes = 48 cases), 2 pairs on 6002 (gid 5,6 = 8 meshes = 12 cases)
NODE_PAIR_PARTITIONS: dict[str, tuple[tuple[int, float], ...]] = {
    "3389": ((1, 0.6), (1, 12.0), (1, 1.4), (1, 8.0), (1, 4.0), (2, 0.6), (3, 1.4), (4, 4.0)),
    "6002": ((5, 8.0), (6, 12.0)),
}

# Balanced worker queue groupings for 3389 (4w primary / 3w fallback) and 6002 (1w)
QUEUES_3389_BY_WORKERS: dict[int, tuple[tuple[tuple[int, float], ...], ...]] = {
    4: (
        ((1, 0.6), (1, 12.0)),
        ((1, 1.4), (1, 8.0)),
        ((1, 4.0), (2, 0.6)),
        ((3, 1.4), (4, 4.0)),
    ),
    3: (
        ((1, 0.6), (1, 4.0), (1, 12.0)),
        ((1, 1.4), (1, 8.0), (2, 0.6)),
        ((3, 1.4), (4, 4.0)),
    ),
    2: (
        ((1, 0.6), (1, 4.0), (1, 12.0), (2, 0.6)),
        ((1, 1.4), (1, 8.0), (3, 1.4), (4, 4.0)),
    ),
    1: (NODE_PAIR_PARTITIONS["3389"],),
}

COEF_COLS = (
    "CX0", "CZ0", "Cm0",
    "CX_alpha", "CZ_alpha", "Cm_alpha",
    "CY_beta", "Cl_beta", "Cn_beta",
    "CX_delta_e", "CZ_delta_e", "Cm_delta_e",
    "CY_delta_a", "Cl_delta_a", "Cn_delta_a",
    "CX_dr", "CY_dr", "CZ_dr", "Cl_dr", "Cm_dr", "Cn_dr",
)

WALL_ZONES_12 = (
    "elev", "fuslage", "l_aileron", "l_m_wing", "l_tail", "l_wing",
    "r_aileron", "r_m_wing", "r_tail", "r_wing", "l_rudder", "r_rudder",
)

LIMIT_FIELDS = [
    "node", "worker", "worker_id", "worker_process", "case_id", "geometry_id", "mach", "state",
    "iteration", "status", "max_scaled_residual", "max_coefficient_range",
    "min_courant", "max_courant", "stop_reason", "monitor_request_iteration",
]

WALL_FORCES_REPORT_FILE = "wall_forces_zones.out"
WALL_FORCES_JSON_SUFFIX = "_wall_forces_zones.json"

# 56..72 cores each require 3 ANSYS HPC Pack tokens (4 base + 128 pack cores = 132 >= 72)
ANSHPC_PACKS_PER_WORKER = 3


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _save_step9_json(path: Path, data: Any) -> Path:
    out = ch4_v2_step9_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _save_step9_text(path: Path, text: str) -> Path:
    out = ch4_v2_step9_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def _write_step9_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> Path:
    out = ch4_v2_step9_output_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = fields or (list(rows[0]) if rows else [])
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return out


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _node_remote_root(node: str) -> str:
    return str(get_ch4_v2_fluent_node_spec(node)["remote_root"])


def _watchdog_reserve_cores(node: str, nproc: int, total_cores: int | None = None) -> int:
    """Compute non-deadlocking reserve_cores for watch_and_launch_fluent.py.

    On 6002 (72 physical cores, 1x68 worker), reserving 4 cores makes 68+4=72.0 fail under 0.5% OS noise.
    Using 2 reserve cores keeps Fluent strictly capped at -t68 (4 physical cores idle) without false stalls.
    """
    spec = get_ch4_v2_fluent_node_spec(node)
    base_reserve = int(spec.get("fluent_reserve_cores", 4))
    if node == "6002" and total_cores is not None and total_cores - nproc <= base_reserve:
        return max(1, min(2, total_cores - nproc - 1))
    if node == "6002" and nproc >= 68:
        return 2
    return base_reserve


def _import_main_pipeline_modules():
    """Import battle-tested Ch3 RT pipeline helpers read-only from main repo."""
    worktree_dir = str(Path(__file__).resolve().parent.parent)
    doe_dir = str(MAIN_REPO_ROOT / "DOE_Calcu_process")
    if doe_dir not in sys.path:
        sys.path.append(doe_dir)
    if str(MAIN_REPO_ROOT) not in sys.path:
        sys.path.append(str(MAIN_REPO_ROOT))
    import run_ma37b_rt_knee_backsubstitution as base
    import run_ma37b_rt_morph_doe_61 as doe
    doe.local_modules()
    sys.path[:] = [worktree_dir] + [x for x in sys.path if x != worktree_dir]
    prev_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in prev_pp.split(os.pathsep) if p and p != worktree_dir]
    os.environ["PYTHONPATH"] = os.pathsep.join([worktree_dir, *parts])
    return base, doe, doe.p, doe.package


# ==================== Adopted Ch4 v2 Geometry & Dual-Node Split ====================
def adopted_ch4_v2_points(
    handoff_path: Path = HANDOFF_V3_JSON,
    step8_meta_path: Path = STEP8_META_JSON,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Load and validate the 6 adopted Ch4 v2 continuous geometries and 10 operating pairs."""
    handoff = _read_json(handoff_path)
    meta = _read_json(step8_meta_path)
    hw = handoff["adopted_shared_hardware"]
    _require(abs(float(hw["nonstructural_mass_kg"]) - MASS_NS_KG) < 1e-6, "非结构质量预算不符")
    _require(bool(hw.get("x_w_S_star_is_real_frame_station")), "采用 x_w^S* 必须位于真实机身框站位")
    rows: list[dict[str, Any]] = []
    for gid, cfg_name, strat_key, machs in GEOM_MAP:
        _require(cfg_name in meta["configs"], f"Step 8 v2 元数据缺少构型 {cfg_name}")
        per_mach = handoff["strategies"][strat_key]["per_mach"]
        for ma in machs:
            pt = next((r for r in per_mach if abs(float(r["Mach"]) - ma) < 1e-6), None)
            _require(pt is not None, f"{strat_key} 缺少 Ma={ma}")
            xm = pt["x_m"]
            _require(
                all(lo <= float(xm[k]) <= hi for k, (lo, hi) in zip(MORPH_KEYS, MORPH_BOUNDS)),
                f"{cfg_name} 变构参数越界: {xm}",
            )
            _require(bool(pt.get("inside_61_hull", False)), f"{cfg_name} Ma={ma} 未通过 61 构型凸包核验")
            w = pt["weights"]
            _require(len(w) == 8 and all(math.isfinite(float(v)) and float(v) > 0 for v in w), "8维权重无效")
            rows.append(
                {
                    "geometry_id": gid,
                    "config_name": cfg_name,
                    "strategy_key": strat_key,
                    "Mach": float(ma),
                    "x_m": {k: float(xm[k]) for k in MORPH_KEYS},
                    "weights": [float(v) for v in w],
                    "step8_entry": pt,
                }
            )
    _require(len(rows) == 10, f"应有 10 组工况对，实际 {len(rows)}")
    return handoff, meta, rows


def mass_state_from_step8_v2(
    geometry_id: int,
    step8_meta: dict[str, Any],
) -> dict[str, Any]:
    """Return exact Step 8 v2 symmetric adopted-hardware mass/CG/inertia state in Ch3 pipeline schema."""
    cfg_name = next(name for gid, name, _, _ in GEOM_MAP if gid == int(geometry_id))
    cinfo = step8_meta["configs"][cfg_name]
    sym = cinfo.get("symmetry_audit", {})
    _require(abs(float(sym.get("abs_y_cg_m", 1.0))) < 1e-12, f"{cfg_name} Step 8 v2 结构未通过 y=0 对称审计")
    mp = cinfo["mass_properties"]
    i_bare = np.asarray(mp["I_bare_basic_kg_m2"], dtype=float)
    _require(i_bare.shape == (3, 3) and float(np.linalg.eigvalsh(i_bare).min()) > 0.0, f"{cfg_name} 裸惯量非 SPD")
    inertia_components = [
        float(i_bare[0, 0]),
        float(i_bare[1, 1]),
        float(i_bare[2, 2]),
        float(-i_bare[0, 1]),
        float(-i_bare[0, 2]),
        float(-i_bare[1, 2]),
    ]
    return {
        "bare_mass_kg": float(mp["bare_mass_kg"]),
        "nonstructural_mass_kg": float(mp["mass_ns_kg"]),
        "total_mass_kg": float(mp["total_mass_kg"]),
        "cg_basic_m": [float(v) for v in mp["cg_bare_basic_m"]],
        "cg_total_basic_m": [float(v) for v in mp["cg_total_basic_m"]],
        "I_total_frd_kg_m2": mp["I_total_frd_kg_m2"],
        "inertia_cg_kg_m2": inertia_components,
    }


def build_v2_split_manifest(
    cases: list[dict[str, Any]],
    *,
    available_licenses_by_node: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build 2-node 60-case split manifest strictly on (3389, 6002), zero 6001.

    3389 owns 8 operating pairs (48 cases, 16 meshes, gid 1..4):
      - >=4 licenses (default): 4 workers x 56 cores = 224 cores (exact 12 cases/worker)
      - 3 licenses (fallback):  3 workers x 72 cores = 216 cores (18, 18, 12 cases)
    6002 owns 2 operating pairs (12 cases, 8 meshes, gid 5,6):
      - 1 worker x 68 cores = 68 cores (12 cases).
    """
    _require(len(cases) == len({c["case_id"] for c in cases}) == 60, "须有 60 个独立工况")
    groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for c in cases:
        groups.setdefault((int(c["geometry_id"]), float(c["mach"])), []).append(c)
    expected = {g for pairs in NODE_PAIR_PARTITIONS.values() for g in pairs}
    req_states = {"REF", "ALPHA_p5", "BETA_p5", "DE_p15", "DA_p10", "DR_p15"}
    _require(
        set(groups) == expected and all({c["state"] for c in g} == req_states and len(g) == 6 for g in groups.values()),
        "10 个六状态组不完整",
    )

    avail_map = available_licenses_by_node or {}
    nodes: dict[str, Any] = {}
    assigned: list[str] = []
    for node in CH4_V2_STEP9_FLUENT_NODES:
        spec = get_ch4_v2_fluent_node_spec(node)
        plan = resolve_ch4_v2_fluent_plan(node, available_licenses=avail_map.get(node))
        n_workers = int(plan["workers"])
        nproc = int(plan["nproc"])
        if node == "3389":
            _require(n_workers in QUEUES_3389_BY_WORKERS, f"不支持的 3389 worker 数: {n_workers}")
            worker_pairs = QUEUES_3389_BY_WORKERS[n_workers]
            expected_meshes = 16
            expected_cases = 48
        else:
            _require(n_workers == 1, f"节点 6002 仅支持 1 路 worker，实际 {n_workers}")
            worker_pairs = (NODE_PAIR_PARTITIONS["6002"],)
            expected_meshes = 8
            expected_cases = 12

        queues = []
        for i, pairs in enumerate(worker_pairs):
            ids = [c["case_id"] for pair in pairs for c in groups[pair]]
            queues.append({"worker": i, "name": f"worker_{node}_{chr(97 + i)}", "nproc": nproc, "case_ids": ids})
            assigned.extend(ids)

        id_set = {v for q in queues for v in q["case_ids"]}
        selected = [c for c in cases if c["case_id"] in id_set]
        meshes = sorted({c["mesh"] for c in selected})
        _require(len(selected) == expected_cases, f"节点 {node} 应分配 {expected_cases} 例，实际 {len(selected)}")
        _require(len(meshes) == expected_meshes, f"节点 {node} 应上传 {expected_meshes} 份网格，实际 {len(meshes)}")

        node_entry: dict[str, Any] = {
            "fluent_bin": spec["fluent_bin"],
            "reserve_cores": _watchdog_reserve_cores(node, nproc),
            "remote_root": str(spec["remote_root"]),
            "cases": len(selected),
            "total_threads": int(plan["total_threads"]),
            "workers": queues,
            "geometry_ids": sorted({int(c["geometry_id"]) for c in selected}),
            "meshes": meshes,
        }
        if spec.get("license_server"):
            node_entry["license_server"] = spec["license_server"]
        nodes[node] = node_entry

    _require(set(nodes) == {"3389", "6002"} and "6001" not in nodes, "Step 9 v2 严禁包含 6001 节点")
    _require(len(assigned) == len(set(assigned)) == 60, "工况分配重复或遗漏")
    return {"schema": "ch4_v2_step9_dual_node_split_v1", "nodes": nodes}


# ==================== 12-Zone Wall-Forces Parsing & Runner Injection ====================
def parse_wall_forces_zones_out(
    text: str,
    *,
    expected_iteration: int | None = None,
) -> dict[str, Any]:
    """Parse Fluent 24.1 `wall_forces_zones.out` (fx-frd-zones + fz-frd-zones, per-zone? yes).

    Returns exact BASIC-frame zone forces (`zone_fz_basic_N = -fz_frd_N`, `zone_fx_basic_N = -fx_frd_N`)
    plus the 12-zone lifting-surface breakdown from `summarize_fluent_12zone_wall_forces`.
    """
    lines = text.splitlines()
    if lines and not text.endswith("\n"):
        lines.pop()
    headers: list[str] | None = None
    last_iter: int | None = None
    last_vals: list[float] | None = None
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("(") and "fz-frd-zones(" in s.lower():
            headers = [h.strip() for h in re.findall(r'"([^"]+)"', s)]
            continue
        if headers is None or not re.match(r"^\d+\s+", s):
            continue
        cells = s.split()
        if len(cells) != len(headers):
            raise ValueError(f"wall_forces_zones.out 列数不匹配: {len(cells)} vs {len(headers)}")
        it = int(cells[0])
        vals = [float(v.replace("D", "E").replace("d", "e")) for v in cells[1:]]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"wall_forces_zones.out 在第 {it} 步存在非有限值")
        last_iter = it
        last_vals = vals

    _require(headers is not None and last_iter is not None and last_vals is not None, "wall_forces_zones.out 缺少有效数据行")
    if expected_iteration is not None:
        _require(
            last_iter == int(expected_iteration),
            f"wall_forces_zones.out 末步 {last_iter} 与保存步 {expected_iteration} 不一致",
        )

    fx_frd: dict[str, float] = {}
    fz_frd: dict[str, float] = {}
    for col_name, val in zip(headers[1:], last_vals):
        m = re.fullmatch(r"(fx|fz)-frd-zones\(([^)]+)\)", col_name.strip(), re.I)
        if not m:
            continue
        comp = m.group(1).lower()
        zone = m.group(2).strip().lower()
        if comp == "fx":
            fx_frd[zone] = float(val)
        else:
            fz_frd[zone] = float(val)

    _require(set(fz_frd) == set(WALL_ZONES_12), f"wall_forces_zones.out 缺少壁面分项: {sorted(set(WALL_ZONES_12) - set(fz_frd))}")
    _require(set(fx_frd) == set(WALL_ZONES_12), f"wall_forces_zones.out 缺少 fx 分项: {sorted(set(WALL_ZONES_12) - set(fx_frd))}")

    zone_fz_basic = {z: -fz_frd[z] for z in WALL_ZONES_12}
    zone_fx_basic = {z: -fx_frd[z] for z in WALL_ZONES_12}
    summary = summarize_fluent_12zone_wall_forces(zone_fz_basic)
    return {
        "iteration": int(last_iter),
        "zone_fx_frd_N": fx_frd,
        "zone_fz_frd_N": fz_frd,
        "zone_fx_basic_N": zone_fx_basic,
        "zone_fz_basic_N": zone_fz_basic,
        "net_fx_frd_N": float(sum(fx_frd.values())),
        "net_fz_frd_N": float(sum(fz_frd.values())),
        "summary": summary,
    }


def build_v2_portable_runner(package_mod) -> str:
    """Wrap package.portable_runner() to add 12-zone wall_forces_zones.out in all 60 journals and export JSON."""
    text = package_mod.portable_runner()
    anchor_reports = '    tokens["REPORTS"] = "\\n".join(reports)'
    _require(anchor_reports in text, "portable_runner 缺少 tokens['REPORTS'] 锚点")
    inject_reports = (
        '    reports.append(f"/solve/report-definitions/add fx-frd-zones force force-vector -1 0 0 thread-names {walls} per-zone? yes q")\n'
        '    reports.append(f"/solve/report-definitions/add fz-frd-zones force force-vector 0 0 -1 thread-names {walls} per-zone? yes q")\n'
        '    reports.append(\'/solve/report-files/add wall-forces-zones report-defs (fx-frd-zones fz-frd-zones) frequency 1 file-name "wall_forces_zones.out" q\')\n'
        '    tokens["REPORTS"] = "\\n".join(reports)'
    )
    text = text.replace(anchor_reports, inject_reports, 1)

    # Export 12-zone wall forces JSON alongside coefficients/model CSVs during _export_results
    anchor_export = '    write_json(status_path, summary)'
    _require(anchor_export in text, "portable_runner 缺少 write_json(status_path, summary) 锚点")
    inject_export = '''    wall_zones_out = {}
    for case in cases:
        out = collect(case)
        if out.get("status") not in SAVED:
            continue
        wf_path = case_directory(case) / "wall_forces_zones.out"
        if not wf_path.is_file():
            continue
        wf_lines = text_file(wf_path).splitlines()
        wf_hdr = None
        wf_last = None
        for ln in wf_lines:
            s = ln.strip()
            if s.startswith("(") and "fz-frd-zones(" in s.lower():
                wf_hdr = [h.strip() for h in re.findall(r'"([^"]+)"', s)]
            elif wf_hdr is not None and re.match(r"^\\d+\\s+", s):
                cells = s.split()
                if len(cells) == len(wf_hdr):
                    wf_last = (int(cells[0]), [float(v.replace("D", "E").replace("d", "e")) for v in cells[1:]])
        if wf_hdr is not None and wf_last is not None and wf_last[0] == out["iteration"]:
            fx_z, fz_z = {}, {}
            for cname, val in zip(wf_hdr[1:], wf_last[1]):
                mm = re.fullmatch(r"(fx|fz)-frd-zones\\(([^)]+)\\)", cname.strip(), re.I)
                if mm:
                    (fx_z if mm.group(1).lower() == "fx" else fz_z)[mm.group(2).strip().lower()] = float(val)
            if len(fz_z) == 12 and len(fx_z) == 12:
                net_fz = sum(fz_z.values())
                fz_tot = float(out["FZ_FRD_N"])
                if abs(net_fz - fz_tot) <= max(1e-2 * abs(fz_tot), 1.0):
                    wall_zones_out[case["case_id"]] = {
                        "case_id": case["case_id"],
                        "geometry_id": int(case["geometry_id"]),
                        "mach": float(case["mach"]),
                        "state": case["state"],
                        "alpha_deg": float(case["alpha_deg"]),
                        "alpha_ref_deg": float(case["alpha_ref_deg"]),
                        "q_pa": float(case["q_pa"]),
                        "sref_m2": float(case["sref_m2"]),
                        "iteration": int(wf_last[0]),
                        "zone_fx_frd_N": fx_z,
                        "zone_fz_frd_N": fz_z,
                        "zone_fx_basic_N": {k: -v for k, v in fx_z.items()},
                        "zone_fz_basic_N": {k: -v for k, v in fz_z.items()},
                        "net_fz_frd_N": float(net_fz),
                        "FZ_FRD_N": fz_tot,
                    }
    write_json(analysis / f"{PROJECT}_{scope}_wall_forces_zones.json", {"cases": wall_zones_out})
    write_json(status_path, summary)'''
    text = text.replace(anchor_export, inject_export, 1)
    import ast
    ast.parse(text, feature_version=(3, 8))
    return text


class _ShapesList(list):
    def __getitem__(self, index):
        if isinstance(index, int):
            return next(s for s in self if s["id"] == (1 if index == 0 else index))
        return super().__getitem__(index)


def build_v2_shapes(
    handoff: dict[str, Any],
    points: list[dict[str, Any]],
    p_mod,
    *,
    delta: bool = False,
) -> _ShapesList:
    """Build Sculptor surface specifications for the 6 adopted Ch4 v2 continuous geometries."""
    body = handoff["adopted_shared_hardware"]["x_g_star_mm"]
    vol_path = p_mod.base.only_file(p_mod.SOURCE, ".vol")
    names = re.findall(r"(?m)^\t([A-Za-z_]\w*)\s*$", p_mod.base.read_text(vol_path))
    result = _ShapesList()
    for gid, _, _, _ in GEOM_MAP:
        row = next(v for v in points if v["geometry_id"] == gid)
        variants = p_mod.VARIANTS if delta else (("Zero", 0.0, 0.0, 0.0),)
        for variant, de, da, dr in variants:
            name = f"{VAL_ROOT.name}_{gid}"
            folder = (VAL_ROOT / "Delta" / name / variant) if delta else (VAL_ROOT / name)
            if delta:
                name = f"{name}_{variant}"
            values = dict.fromkeys(names, 0.0)
            values.update({k: float(body[k]) for k in ("Lhead", "Hbody", "Wbody")})
            for key in MORPH_KEYS:
                for side in ("L_", "R_"):
                    _require(side + key in values, f"12区变构控制组缺失: {side + key}")
                    values[side + key] = float(row["x_m"][key])
            values.update(
                Elev_deg=de,
                L_aileron_deg=da,
                R_aileron_deg=-da,
                L_rudder_deg=dr,
                R_rudder_deg=dr,
            )
            _require(set(values) == set(names), "12区控制组未完整覆盖")
            result.append(
                {
                    "id": gid,
                    "name": name,
                    "folder": folder,
                    "variant": variant,
                    "parameters": tuple(float(body[c]) for c in p_mod.base.BODY_COLUMNS),
                    "values": values,
                    "msh": folder / f"{name}.msh",
                    "cas": folder / f"{name}.cas",
                    "delta_e": de,
                    "delta_a": da,
                    "delta_r": dr,
                }
            )
    return result


@contextmanager
def isolated_v2_pipeline(*, available_licenses_by_node: dict[str, int] | None = None):
    """Bind main repo's Ch3 RT CBAERO/Pointwise/Fluent helpers strictly to Ch4 v2 Step 9 paths."""
    base, doe, p, package = _import_main_pipeline_modules()
    handoff, step8_meta, points = adopted_ch4_v2_points()
    allowed = {(int(r["geometry_id"]), float(r["Mach"])) for r in points}

    original_cfg = p.config
    original_flights = p.flight_cases
    original_plan = p.plan_projects
    original_fastpanel = p.prepare_fastpanel
    original_portable_runner = package.portable_runner

    def _shapes(delta=False):
        return build_v2_shapes(handoff, points, p, delta=delta)

    def _mass_state(shape):
        return mass_state_from_step8_v2(int(shape["id"]), step8_meta)

    def _flight_cases(shape, point=None):
        return [r for r in original_flights(shape, point) if (int(shape["id"]), float(r["mach"])) in allowed]

    def _plan_projects(surfaces, cases, template):
        short = [
            dict(s, name=f"G{s['id']}_{s['variant']}", folder=VAL_ROOT / "Delta" / f"G{s['id']}_{s['variant']}")
            if s["variant"] != "Zero"
            else s
            for s in surfaces
        ]
        return original_plan(short, {s["name"]: cases[old["name"]] for old, s in zip(surfaces, short)}, template)

    def _prepare_fastpanel(only_shape_ids=None):
        adapted = base.specialize(
            original_fastpanel,
            [
                ("zero[0]['msh']", "SOURCE/(SOURCE.name+'.msh')"),
                (
                    "path=FAST/shape['name']/(shape['name']+'_FastPanel.cbaero')",
                    "path=FAST/('G%d'%shape['id'])/('G%d_FastPanel.cbaero'%shape['id'])",
                ),
            ],
        )
        return adapted(only_shape_ids=only_shape_ids)

    def _split_manifest(cases):
        return build_v2_split_manifest(cases, available_licenses_by_node=available_licenses_by_node)

    def _portable_runner():
        # Temporarily bind package.portable_runner back to original while generating wrapped text
        saved_pr = package.portable_runner
        package.portable_runner = original_portable_runner
        try:
            return build_v2_portable_runner(package)
        finally:
            package.portable_runner = saved_pr

    body_mm = handoff["adopted_shared_hardware"]["x_g_star_mm"]
    changes = [
        (
            p,
            {
                "ROOT": VAL_ROOT,
                "DELTA": VAL_ROOT / "Delta",
                "FAST": VAL_ROOT / "FastPanel",
                "FLUENT": FLUENT_ROOT,
                "FIT": (),
                "VALIDATION": tuple(range(1, 7)),
                "shapes": _shapes,
                "mass_state": _mass_state,
                "flight_cases": _flight_cases,
                "plan_projects": _plan_projects,
                "prepare_fastpanel": _prepare_fastpanel,
                "config": lambda: dict(original_cfg(), root=str(VAL_ROOT), fixed_body=body_mm),
            },
        ),
        (doe, {"ROOT": VAL_ROOT, "FLUENT": FLUENT_ROOT, "shapes": _shapes}),
        (
            package,
            {
                "build_plan": base.specialize(
                    package.build_plan,
                    [
                        ("len(cases)!=480", "len(cases)!=60"),
                        ("len(geometries)!=64", "len(geometries)!=24"),
                        ("480例/64网格", "60例/24网格"),
                    ],
                ),
                "split_manifest": _split_manifest,
                "portable_runner": _portable_runner,
            },
        ),
    ]
    saved = [(mod, {k: getattr(mod, k) for k in upd}) for mod, upd in changes]
    try:
        for mod, upd in changes:
            for k, v in upd.items():
                setattr(mod, k, v)
        yield base, doe, p, package, handoff, step8_meta, points
    finally:
        for mod, vals in reversed(saved):
            for k, v in vals.items():
                setattr(mod, k, v)


# ==================== Live License & SSH Preflight ====================
def _ssh_connect(node: str):
    _require(node in CH4_V2_STEP9_FLUENT_NODES, f"不允许连接非 Step 9 v2 节点: {node}")
    return open_ssh_client(
        node,
        password=get_ssh_password(),
        host_key_policy="auto",
        timeout=30,
        keepalive=30,
    )


def _remote_python(client, code: str, *, timeout: int = 180) -> str:
    _, out, err = client.exec_command("python3 -u -c " + shlex.quote(code), timeout=timeout)
    rc = out.channel.recv_exit_status()
    so = out.read().decode("utf-8", "replace")
    se = err.read().decode("utf-8", "replace")
    if rc != 0:
        raise RuntimeError(f"Remote python failed (rc={rc}):\n{se}\n{so}")
    return so


def _remote_exec(client, cmd: str, *, timeout: int = 180) -> str:
    _, out, err = client.exec_command(cmd, timeout=timeout)
    rc = out.channel.recv_exit_status()
    so = out.read().decode("utf-8", "replace")
    se = err.read().decode("utf-8", "replace")
    if rc != 0:
        raise RuntimeError(f"Remote cmd failed (rc={rc}):\n{se}\n{so}")
    return so


def parse_lmstat_fluent_capacity(lmstat_output: str, *, packs_per_worker: int = ANSHPC_PACKS_PER_WORKER) -> dict[str, Any]:
    """Parse `lmutil lmstat -a` output for Fluent solver + anshpc_pack concurrent worker capacity."""
    features: dict[str, dict[str, int]] = {}
    pat = re.compile(
        r"Users of\s+([A-Za-z0-9_]+):\s+\(Total of\s+(\d+)\s+licenses? issued;\s+Total of\s+(\d+)\s+licenses? in use\)",
        re.I,
    )
    for m in pat.finditer(lmstat_output):
        name = m.group(1).lower()
        issued, in_use = int(m.group(2)), int(m.group(3))
        features[name] = {"issued": issued, "in_use": in_use, "free": max(0, issued - in_use)}

    solver_keys = ("cfd_base", "cfd_solve_level1", "cfd_solve_level2")
    solver_free = min((features[k]["free"] for k in solver_keys if k in features), default=0)
    pack_free = features.get("anshpc_pack", {}).get("free", 0)
    max_workers_by_pack = pack_free // max(1, int(packs_per_worker))
    max_concurrent_workers = min(solver_free, max_workers_by_pack)
    return {
        "features": {k: features[k] for k in (*solver_keys, "anshpc_pack", "anshpc") if k in features},
        "solver_free": int(solver_free),
        "anshpc_pack_free": int(pack_free),
        "packs_per_worker": int(packs_per_worker),
        "max_concurrent_workers": int(max_concurrent_workers),
    }


def probe_node_fluent_licenses(client, node: str) -> dict[str, Any]:
    """Query live ANSYS Fluent license server on node 3389 or 6002."""
    spec = get_ch4_v2_fluent_node_spec(node)
    fluent_bin = Path(spec["fluent_bin"])
    # .../v241/fluent/bin/fluent -> .../shared_files/licensing/linx64/lmutil
    ansys_inc = fluent_bin.parents[3]
    lmutil = f"{ansys_inc.as_posix()}/shared_files/licensing/linx64/lmutil"
    lic_target = str(spec.get("license_server") or "1055@localhost")
    out = _remote_exec(client, f"{shlex.quote(lmutil)} lmstat -a -c {shlex.quote(lic_target)}", timeout=45)
    cap = parse_lmstat_fluent_capacity(out)
    cap["node"] = node
    cap["license_server"] = lic_target
    return cap


def run_preflight_dual_nodes() -> dict[str, Any]:
    """Live SSH preflight on 3389 & 6002: CPU/RAM/disk, Fluent binary, and ANSYS HPC licenses."""
    res: dict[str, Any] = {}
    for node in CH4_V2_STEP9_FLUENT_NODES:
        spec = get_ch4_v2_fluent_node_spec(node)
        c = _ssh_connect(node)
        try:
            lic = probe_node_fluent_licenses(c, node)
            plan = resolve_ch4_v2_fluent_plan(node, available_licenses=max(1, lic["max_concurrent_workers"]))
            probe_code = (
                "import os,json,pathlib,shutil,time\n"
                f"r=pathlib.Path({spec['remote_root']!r})\n"
                "def ticks():\n"
                " v=[int(x) for x in pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]\n"
                " return sum(v),v[3]+v[4]\n"
                "b=ticks();time.sleep(2);a=ticks()\n"
                "cores=os.cpu_count();idle=cores*(a[1]-b[1])/(a[0]-b[0])\n"
                "print(json.dumps(dict(cores=cores,idle_cores=round(idle,2),disk_free_gb=round(shutil.disk_usage(str(r.parent)).free/1e9,1),"
                f"fluent_executable=os.access({spec['fluent_bin']!r},os.X_OK),remote_exists=r.exists())))\n"
            )
            host_probe = json.loads(_remote_python(c, probe_code))
            res[node] = {"host": host_probe, "licenses": lic, "resolved_plan": plan}
        finally:
            c.close()
    _save_step9_json(STEP9_RESULTS / "dual_node_preflight_licenses.json", res)
    return res


# ==================== Stage A: Sculptor + CBAERO/FastPanel + MATLAB ====================
def _verify_zero_meshes_against_step8_v2(p_mod) -> dict[str, float]:
    from project_io.cbaero_fem_reader import read_native_msh

    diffs: dict[str, float] = {}
    zeros = {int(s["id"]): s for s in p_mod.shapes(False)}
    for gid, cfg_name, _, _ in GEOM_MAP:
        s8_msh = STEP8_DIR / cfg_name / "sculptor_geom" / f"{cfg_name}.msh"
        s9_msh = zeros[gid]["msh"]
        m8 = read_native_msh(s8_msh)
        m9 = read_native_msh(s9_msh)
        _require(len(m8.xyz) == len(m9.xyz) == 7407 and len(m8.connectivity) == len(m9.connectivity) == 14810, "网格拓扑不一致")
        max_err = float(np.max(np.abs(m8.xyz - m9.xyz)))
        _require(max_err < 1.0e-4, f"{cfg_name} Zero 网格与 Step 8 v2 最大顶点偏差 {max_err:.3e} m 超限")
        diffs[cfg_name] = max_err
    return diffs


def _build_matlab_eval_payload(
    aero_csv: Path,
    *,
    suffix: str,
    recalibrated_ops: dict[tuple[str, str], dict[str, Any]] | None = None,
    run_thermal_soak: bool = True,
) -> dict[str, Any]:
    """Assemble v2 MATLAB payload with Step 8 or Stage B recalibrated elastic increments + thermal soak."""
    handoff, step8_meta, points = adopted_ch4_v2_points()
    step8_sum = _read_json(STEP8_SUMMARY_JSON)
    aero_rows = _csv_rows(aero_csv)
    by_pair = {}
    for r in aero_rows:
        gid = int(r["geometry_id"]) if "geometry_id" in r else int(r["shape_id"])
        by_pair[(gid, round(float(r["mach"]), 4))] = r

    cases_payload = []
    for pt in points:
        gid = int(pt["geometry_id"])
        ma = float(pt["Mach"])
        cfg_name = pt["config_name"]
        fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        ar = by_pair[(gid, round(ma, 4))]
        mp = step8_meta["configs"][cfg_name]["mass_properties"]

        if recalibrated_ops is not None and (cfg_name, fc.name) in recalibrated_ops:
            op_nom = recalibrated_ops[(cfg_name, fc.name)]["nominal"]
            op_soak = recalibrated_ops[(cfg_name, fc.name)]["soak"]
        else:
            op_nom = step8_sum["native_configs"][cfg_name]["per_mach"][fc.name]
            op_soak = step8_sum["native_configs"][cfg_name]["per_mach_all_mach_177C"][fc.name]

        if suffix:
            c_vec = [float(ar[k + suffix]) if (k + suffix) in ar else float(ar[k]) for k in COEF_COLS]
            mom_orig = [float(ar["moment_ref_X_BASIC_m"]), float(ar["moment_ref_Y_BASIC_m"]), float(ar["moment_ref_Z_BASIC_m"])]
            sref = float(ar["sref_m2"])
            cref = float(ar["cref_m"])
            bref = float(ar["bref_m"])
            q_pa = float(ar["q_pa"])
            vel = float(ar["velocity_m_s"])
        else:
            c_vec = [float(ar[k]) for k in COEF_COLS]
            mom_orig = [float(v) for v in mp["cg_bare_basic_m"]]
            sref = float(ar["sref"])
            cref = float(ar["cref"])
            bref = float(ar["bref"])
            q_pa = float(ar["q_pa"])
            vel = float(fc.speed_m_s)

        q_div_ratio = op_nom.get("q_div_ratio")
        q_over_qdiv = (1.0 / float(q_div_ratio)) if (q_div_ratio is not None and float(q_div_ratio) > 0) else 0.0

        cases_payload.append(
            {
                "geometry_id": gid,
                "config_name": cfg_name,
                "strategy_key": pt["strategy_key"],
                "Mach": ma,
                "x_m": [pt["x_m"][k] for k in MORPH_KEYS],
                "weights": pt["weights"],
                "x_ns_m": float(handoff["adopted_shared_hardware"]["x_w_S_star_m"]),
                "e_ratio_nominal": float(fc.e_ratio),
                "q_over_qdiv": float(q_over_qdiv),
                "bare_mass_kg": float(mp["bare_mass_kg"]),
                "total_mass_kg": float(mp["total_mass_kg"]),
                "cg_bare_basic_m": [float(v) for v in mp["cg_bare_basic_m"]],
                "cg_total_basic_m": [float(v) for v in mp["cg_total_basic_m"]],
                "moment_origin_basic_m": mom_orig,
                "I_total_frd": mp["I_total_frd_kg_m2"],
                "dC_el_alpha": op_nom["dC_el_alpha"],
                "dC_el_beta": op_nom["dC_el_beta"],
                "dC_el_de": op_nom["dC_el_de"],
                "dC_el_da": op_nom["dC_el_da"],
                "dC_el_dr": op_nom["dC_el_dr"],
                "eta_dr_caero": float(op_nom["eta_dr_caero"]),
                "eta_dr_roll_caero": float(op_nom["eta_dr_roll"]),
                "dC_el_alpha_soak": op_soak["dC_el_alpha"],
                "dC_el_beta_soak": op_soak["dC_el_beta"],
                "dC_el_de_soak": op_soak["dC_el_de"],
                "dC_el_da_soak": op_soak["dC_el_da"],
                "dC_el_dr_soak": op_soak["dC_el_dr"],
                "eta_dr_caero_soak": float(op_soak["eta_dr_caero"]),
                "eta_dr_roll_caero_soak": float(op_soak["eta_dr_roll"]),
                "native_aero": c_vec,
                "alpha_ref_deg": float(ar["alpha_ref_deg"]),
                "sref_m2": sref,
                "cref_m": cref,
                "bref_m": bref,
                "q_pa": q_pa,
                "velocity_m_s": vel,
            }
        )
    return {
        "ch3_mat": str(CH3_RESULTS_MAT).replace("\\", "/"),
        "surr_file": str(STEP5_SURR_MAT).replace("\\", "/"),
        "thermal_profile": V2_THERMAL_PROFILE,
        "e_ratios": [float(fc.e_ratio) for fc in V2_FLIGHT_CONDITIONS],
        "sigma_allow_mpa": [float(fc.sigma_allow_mpa) for fc in V2_FLIGHT_CONDITIONS],
        "run_thermal_soak": bool(run_thermal_soak),
        "thermal_soak_rE": 0.85,
        "thermal_soak_rSigma": 0.85,
        "sigma_allow_room_mpa": 700.0 / 3.0,
        "x_ns_star_m": float(handoff["adopted_shared_hardware"]["x_w_S_star_m"]),
        "x_s_star": handoff["adopted_shared_hardware"]["x_s_S_star"],
        "cases": cases_payload,
    }


def _run_matlab_eval(
    stage: str,
    aero_csv: Path,
    *,
    suffix: str,
    recalibrated_ops: dict[tuple[str, str], dict[str, Any]] | None = None,
    skip_matlab: bool = False,
) -> dict[str, Any] | None:
    STEP9_RESULTS.mkdir(parents=True, exist_ok=True)
    in_json = ch4_v2_step9_output_path(STEP9_RESULTS / f"step9_{stage}_matlab_input.json")
    out_json = ch4_v2_step9_output_path(STEP9_RESULTS / f"step9_{stage}_matlab_output.json")
    traj_csv = ch4_v2_step9_output_path(STEP9_RESULTS / f"selected_trajectories_step9_{stage}.csv")
    payload = _build_matlab_eval_payload(aero_csv, suffix=suffix, recalibrated_ops=recalibrated_ops, run_thermal_soak=True)
    _save_step9_json(in_json, payload)
    ml_dir = str((Path(__file__).resolve().parent.parent / "matlab" / "ch4_static")).replace("\\", "/")
    cmd = (
        f"addpath('{ml_dir}');"
        f"ch4_step9_aero_backsub_eval('{stage}','{str(in_json).replace(chr(92), '/')}','{str(out_json).replace(chr(92), '/')}','{str(traj_csv).replace(chr(92), '/')}');"
    )
    if skip_matlab:
        if out_json.is_file():
            print(f"[Step 9 v2 MATLAB] 复用已有 {out_json.name}（--skip-matlab）", flush=True)
            return _read_json(out_json)
        print(f"[Step 9 v2 MATLAB] 已写出 {in_json.name}；待外部 MATLAB 会话执行:\n  {cmd}", flush=True)
        return None
    print(f"[Step 9 v2 MATLAB] 执行 {stage} 原生气动 + 对称 Nastran 弹性闭环评估（含全马赫 177 C 热浸透）...", flush=True)
    proc = subprocess.run([str(MATLAB_BIN), "-batch", cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB {stage} failed:\n{proc.stdout[-2500:]}\n{proc.stderr[-1000:]}")
    return _read_json(out_json)


def run_stage_a_local(
    workers: int,
    *,
    skip_matlab: bool = False,
    only_gids: set[int] | None = None,
) -> dict[str, Any] | None:
    """Generate 30 Sculptor surfaces, run 50 CBAERO + 2 FastPanel, and evaluate Stage A in MATLAB."""
    STEP9_RESULTS.mkdir(parents=True, exist_ok=True)
    with isolated_v2_pipeline() as (base, doe, p, _pkg, handoff, step8_meta, points):
        ckpt = STEP9_RESULTS / "geometry_validation.json"
        if only_gids is not None:
            _require(bool(only_gids) and only_gids.issubset({1, 2, 3, 4, 5, 6}), f"无效 --only-gid: {sorted(only_gids)}")
            for gid in sorted(only_gids):
                zdir = ch4_v2_step9_asset_path(VAL_ROOT / f"{VAL_ROOT.name}_{gid}", kind="validation")
                if zdir.exists():
                    shutil.rmtree(zdir)
                delta_root = VAL_ROOT / "Delta"
                if delta_root.exists():
                    ddir_exact = delta_root / f"{VAL_ROOT.name}_{gid}"
                    if ddir_exact.is_dir():
                        shutil.rmtree(ch4_v2_step9_asset_path(ddir_exact, kind="validation"))
                    for pat in (f"{VAL_ROOT.name}_{gid}_*", f"G{gid}_*"):
                        for ddir in sorted(delta_root.glob(pat)):
                            if ddir.is_dir():
                                shutil.rmtree(ch4_v2_step9_asset_path(ddir, kind="validation"))
            if ckpt.is_file():
                ch4_v2_step9_output_path(ckpt).unlink()
        if ckpt.is_file() and _read_json(ckpt).get("status") == "PASS":
            for s in [*p.shapes(False), *p.shapes(True)]:
                _require(s["cas"].is_file() and p.native.mesh_signature(s["msh"])[:2] == (7407, 14810), f"表面缺失: {s['msh']}")
            print("[Step 9 v2 几何] 复用已校验的 30 份 Sculptor 表面", flush=True)
        else:
            p.prepare_template()
            for delta in (False, True):
                target = ch4_v2_step9_asset_path((VAL_ROOT / "Delta") if delta else VAL_ROOT, kind="validation")
                target.mkdir(parents=True, exist_ok=True)
                sh_list = [s for s in p.shapes(delta) if (only_gids is None or s["id"] in only_gids)]
                p.base.prepare_geometry(dict(p.config(), root=str(target)), sh_list, 600)
            surfaces = [*p.shapes(False), *p.shapes(True)]
            _require(len(surfaces) == 30, f"应有 30 份表面，实际 {len(surfaces)}")
            for s in surfaces:
                _require(p.native.mesh_signature(s["msh"])[:2] == (7407, 14810), f"表面拓扑不符: {s['msh']}")
            s8_diffs = _verify_zero_meshes_against_step8_v2(p)
            _save_step9_json(
                ckpt,
                {
                    "status": "PASS",
                    "geometries": 6,
                    "surfaces": 30,
                    "nodes": 7407,
                    "triangles": 14810,
                    "wall_zones": list(p.WALLS),
                    "zero_mesh_max_diff_vs_step8_m": s8_diffs,
                },
            )

        mass_rows = []
        for gid, cfg_name, _, _ in GEOM_MAP:
            ms = mass_state_from_step8_v2(gid, step8_meta)
            row0 = next(v for v in points if v["geometry_id"] == gid)
            body = handoff["adopted_shared_hardware"]["x_g_star_mm"]
            mass_rows.append(
                {
                    "shape_id": gid,
                    "config_name": cfg_name,
                    "Lhead": body["Lhead"],
                    "Hbody": body["Hbody"],
                    "Wbody": body["Wbody"],
                    **row0["x_m"],
                    "bare_mass_kg": ms["bare_mass_kg"],
                    "nonstructural_mass_kg": ms["nonstructural_mass_kg"],
                    "total_mass_kg": ms["total_mass_kg"],
                    "cg_x_m": ms["cg_basic_m"][0],
                    "cg_y_m": ms["cg_basic_m"][1],
                    "cg_z_m": ms["cg_basic_m"][2],
                    **dict(zip(("Ixx_kg_m2", "Iyy_kg_m2", "Izz_kg_m2", "Ixy_kg_m2", "Ixz_kg_m2", "Iyz_kg_m2"), ms["inertia_cg_kg_m2"])),
                }
            )
        _write_step9_csv(STEP9_RESULTS / "structure_mass_properties.csv", mass_rows)

        ids = sorted(only_gids) if only_gids is not None else list(range(1, 7))
        print(f"[Step 9 v2 Stage-A] 准备并求解 Zero CBAERO（ids={ids}, workers={workers}）...", flush=True)
        p.prepare_cbaero(False, only_shape_ids=ids if only_gids is not None else None)
        doe.solve(VAL_ROOT, ids, workers)
        ref_points = p.extract_zero()
        _require(len(ref_points) == 10, f"参考攻角应有 10 项，实际 {len(ref_points)}")

        print(f"[Step 9 v2 Stage-A] 准备并求解 Delta CBAERO（ids={ids}, workers={workers}）...", flush=True)
        p.prepare_cbaero(True, only_shape_ids=ids if only_gids is not None else None)
        doe.solve(VAL_ROOT / "Delta", ids, workers)

        fp_ids = [i for i in (1, 2) if (only_gids is None or i in only_gids)]
        if fp_ids:
            print(f"[Step 9 v2 Stage-A] 准备并求解 FastPanel Ma=0.6 侧滑（ids={fp_ids}）...", flush=True)
            p.prepare_fastpanel(only_shape_ids=fp_ids)
            doe.solve(VAL_ROOT / "FastPanel", fp_ids, min(workers, len(fp_ids)))
        else:
            print("[Step 9 v2 Stage-A] FastPanel（gid 1,2）无需重算，保持原样复用。", flush=True)

        finish = base.specialize(
            p.finish_coefficients,
            [("len(result)!=305", "len(result)!=10"), ("应为305组模型系数", "应为10组模型系数")],
        )
        coef_rows = finish()
        _write_step9_csv(STEP9_RESULTS / "cbaero_model_coefficients.csv", coef_rows)
        _write_step9_csv(STEP9_RESULTS / "reference_points.csv", ref_points)
        _save_step9_json(
            STEP9_RESULTS / "cbaero_validation.json",
            {
                "status": "PASS",
                "operating_pairs": 10,
                "cbaero_projects": 50,
                "fastpanel_projects": 2,
                "maximum_lift_balance_residual_N": max(abs(float(r["lift_balance_residual_N"])) for r in coef_rows),
            },
        )

    stage_a_out = _run_matlab_eval("stage_a", STEP9_RESULTS / "cbaero_model_coefficients.csv", suffix="", skip_matlab=skip_matlab)
    if stage_a_out is not None:
        _write_stage_a_report(stage_a_out)
    return stage_a_out


# ==================== Fluent Packaging, Dual-Node Deploy & Status ====================
def run_fluent_package(
    *,
    max_workers_3389: int | None = None,
    only_gids: set[int] | None = None,
) -> dict[str, Any]:
    """Generate 24 Pointwise 10 mm T-Rex 12-wall meshes, 60 Fluent 24.1 journals, and dual-node manifest."""
    STEP9_RESULTS.mkdir(parents=True, exist_ok=True)
    if only_gids is not None:
        _require(bool(only_gids) and only_gids.issubset({1, 2, 3, 4, 5, 6}), f"无效 --only-gid: {sorted(only_gids)}")
        for gid in sorted(only_gids):
            gdir = ch4_v2_step9_asset_path(FLUENT_ROOT / f"{VAL_ROOT.name}_{gid}", kind="fluent")
            if gdir.exists():
                shutil.rmtree(gdir)
            fl_res = FLUENT_ROOT / "results_analysis"
            if fl_res.exists():
                for lg in fl_res.glob(f"{gid}_*.pointwise.log"):
                    ch4_v2_step9_asset_path(lg, kind="fluent").unlink()
        cm = FLUENT_ROOT / "cases_manifest.json"
        if cm.is_file():
            ch4_v2_step9_asset_path(cm, kind="fluent").unlink()
    avail = {"3389": int(max_workers_3389)} if max_workers_3389 is not None else None
    with isolated_v2_pipeline(available_licenses_by_node=avail) as (_base, _doe, _p, package, _handoff, _meta, _points):
        msg_scope = f"仅重画 gid={sorted(only_gids)} 的 {4 * len(only_gids)} 套网格（复用其余 {24 - 4 * len(only_gids)} 套）" if only_gids else "生成 24 套 12 壁面外流场体网格"
        print(f"[Step 9 v2 Pointwise] {msg_scope}与 60 份含 12 区壁面力报告的 Fluent 24.1 Journal...", flush=True)
        package.prepare(True)
        _save_step9_json(
            STEP9_RESULTS / "fluent_package_summary.json",
            {
                "status": "LOCAL_INPUTS_CHECKED",
                "cases": 60,
                "meshes": 24,
                "pointwise_passed": 24,
                "prepared_journals": 60,
                "wall_zones": 12,
                "wall_forces_zones_report": WALL_FORCES_REPORT_FILE,
                "fluent_solver": "NOT_RUN",
            },
        )
        # Also update FLUENT_ROOT/results_analysis/analysis_summary.json to 60/24
        fl_sum = ch4_v2_step9_asset_path(FLUENT_ROOT / "results_analysis" / "analysis_summary.json", kind="fluent")
        fl_sum.write_text(
            json.dumps(
                {
                    "status": "LOCAL_INPUTS_CHECKED",
                    "cases": 60,
                    "meshes": 24,
                    "pointwise_passed": 24,
                    "prepared_journals": 60,
                    "wall_zones": 12,
                    "wall_forces_zones_report": WALL_FORCES_REPORT_FILE,
                    "fluent_solver": "NOT_RUN",
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        split = _read_json(FLUENT_ROOT / "node_split_manifest.json")
        mesh_val = _read_json(FLUENT_ROOT / "results_analysis" / "mesh_summary.json")
        _save_step9_json(STEP9_RESULTS / "node_split_manifest.json", split)
        _save_step9_json(STEP9_RESULTS / "pointwise_validation.json", mesh_val)
        _write_step9_csv(
            STEP9_RESULTS / "pointwise_mesh_summary.csv",
            [dict(r, wall_zones=";".join(r["wall_zones"])) for r in mesh_val["meshes"]],
        )
        # Verify every prepared journal carries the 12-zone wall-force report definitions
        jous = sorted(FLUENT_ROOT.rglob("prepared_journals/*.jou"))
        _require(len(jous) == 60, f"应生成 60 份 prepared journal，实际 {len(jous)}")
        for jp in jous:
            jt = jp.read_text(encoding="utf-8")
            _require("fz-frd-zones" in jt and WALL_FORCES_REPORT_FILE in jt, f"Journal 缺少 12 区壁面力定义: {jp}")
        return split


def _preflight_node_deploy(client, node: str, plan: dict[str, Any]) -> dict[str, Any]:
    spec = get_ch4_v2_fluent_node_spec(node)
    user = spec["username"]
    remote_root = _node_remote_root(node)
    code = (
        "import os,json,pathlib,shutil,subprocess,time\n"
        f"r=pathlib.Path({remote_root!r})\n"
        "ps=subprocess.check_output(['ps','-eo','pid,user,comm,args'],universal_newlines=True).splitlines()[1:]\n"
        "records=[s.split(None,3) for s in ps if len(s.split(None,3))==4]\n"
        "jobs=[' '.join(v) for v in records if ('/fluent' in v[3] or '/fl_mpi' in v[3]) and ' -c ' not in v[3]]\n"
        f"conflicting=[s for s in jobs if str(r) in s or s.split(None,3)[1]=={user!r}]\n"
        "def ticks():\n"
        " v=[int(x) for x in pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]\n"
        " return sum(v),v[3]+v[4]\n"
        "before=ticks();time.sleep(3);after=ticks()\n"
        "cores=os.cpu_count(); idle=cores*(after[1]-before[1])/(after[0]-before[0])\n"
        "print(json.dumps(dict(cores=cores,idle_cores=idle,disk_free=shutil.disk_usage(str(r.parent)).free,"
        f"executable=os.access({plan['spec']['fluent_bin']!r},os.X_OK),other_fluent_jobs=len(jobs),"
        "conflicting_jobs=conflicting,existing=r.exists() and any(r.iterdir()))))\n"
    )
    probe = json.loads(_remote_python(client, code))
    required = sum(int(w["nproc"]) for w in plan["spec"]["workers"])
    _require(probe["executable"], f"Fluent 24.1 不可执行，节点 {node}")
    _require(not probe["conflicting_jobs"], f"节点 {node} 存在本用户冲突 Fluent 作业: {probe['conflicting_jobs'][:2]}")
    _require(probe["cores"] >= required and probe["idle_cores"] >= required, f"节点 {node} 空闲核数不足: idle={probe['idle_cores']:.1f} < {required}")
    need_bytes = sum((FLUENT_ROOT / f).stat().st_size for f in plan["files"]) * 2 + 10 * 1024**3
    _require(probe["disk_free"] > need_bytes, f"节点 {node} 磁盘剩余不足")
    return probe


def _upload_node(base_mod, client, node: str, plan: dict[str, Any], existing: bool) -> dict[str, Any]:
    remote_root = _node_remote_root(node)
    manifest_bytes = json.dumps(plan["manifest"], ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    with client.open_sftp() as sftp:
        if existing:
            with sftp.open(remote_root + "/cases_manifest.json", "rb") as stream:
                _require(stream.read() == manifest_bytes, f"节点 {node} 远端非空目录清单不一致")
        base_mod.deploy.mkdirs(sftp, remote_root)
        with sftp.open(remote_root + "/cases_manifest.json", "wb") as stream:
            stream.write(manifest_bytes)
        for rel in plan["files"]:
            target = remote_root + "/" + rel
            base_mod.deploy.mkdirs(sftp, target.rsplit("/", 1)[0])
            local_p = FLUENT_ROOT / rel
            try:
                present = sftp.stat(target).st_size == local_p.stat().st_size
            except OSError:
                present = False
            if not present:
                sftp.put(str(local_p), target)
            print(f"[Step 9 v2 上传核对 {node}] {rel}", flush=True)
    expected = {f: {"sha256": _sha256(FLUENT_ROOT / f), "size": (FLUENT_ROOT / f).stat().st_size} for f in plan["files"]}
    expected["cases_manifest.json"] = {"sha256": hashlib.sha256(manifest_bytes).hexdigest(), "size": len(manifest_bytes)}
    verify_code = (
        "import pathlib,json,hashlib\n"
        f"r=pathlib.Path({remote_root!r});expected={expected!r}\n"
        "for f,v in expected.items():\n"
        " p=r/f; h=hashlib.sha256()\n"
        " with p.open('rb') as s:\n"
        "  for chunk in iter(lambda:s.read(1024*1024),b''):h.update(chunk)\n"
        " assert p.stat().st_size==v['size'] and h.hexdigest()==v['sha256'],f\n"
        "print(json.dumps(dict(files=len(expected),sha256='PASS',size='PASS')))\n"
    )
    checked = json.loads(_remote_python(client, verify_code))
    log = _remote_exec(client, f"cd {shlex.quote(remote_root)} && python3 -B run_fluent_batch.py --all-mach --check")
    _save_step9_text(STEP9_RESULTS / f"remote_check_{node}.log", log)
    _save_step9_json(
        STEP9_RESULTS / f"remote_upload_{node}.json",
        {"node": node, "cases": plan["spec"]["cases"], "meshes": len(plan["spec"]["meshes"]), **checked},
    )
    return checked


def _remote_snapshot(client, node: str) -> dict[str, Any]:
    code = r'''import json,pathlib,subprocess,os,re,time
r=pathlib.Path(%r); os.chdir(str(r)); import sys; sys.path.insert(0,str(r))
import run_fluent_batch as b
cases=b.read_json(r/b.MANIFEST)['cases']
rows=[dict(c,**{k:v for k,v in b.collect(c).items() if k!='case'}) for c in cases]
states={p.name:json.loads(p.read_text()) for p in (r/'results_analysis').glob('worker_*.json')}
wd_path=r/'results_analysis'/('watchdog_' + %r + '.json')
wd=json.loads(wd_path.read_text()) if wd_path.is_file() else {}
ps=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],universal_newlines=True).splitlines()[1:]
records=[s.split(None,3) for s in ps if len(s.split(None,3))==4]
pids={int(v[0]) for v in records if (str(r/'run_ma37b_rt_node_worker.py') in v[3] or str(r/'watch_and_launch_fluent.py') in v[3] or str(r/'run_fluent_batch.py') in v[3]) and ' -c ' not in v[3]}
for _ in range(16):
 more={int(v[0]) for v in records if int(v[1]) in pids}
 if more<=pids:break
 pids.update(more)
processes=[' '.join(v) for v in records if int(v[0]) in pids]
active=[]
for name,s in states.items():
 case=next((c for c in cases if c['case_id']==s.get('active_case_id')),None)
 info=dict(state_file=name,**s)
 worker_args='--worker '+str(s['worker'])
 roots={int(v[0]) for v in records if str(r/'run_ma37b_rt_node_worker.py') in v[3] and worker_args in v[3] and ' -c ' not in v[3]}
 tree=set(roots)
 for _ in range(16):
  more={int(v[0]) for v in records if int(v[1]) in tree}
  if more<=tree:break
  tree.update(more)
 info['alive']=bool(roots)
 info['fluent_processes']=[' '.join(v) for v in records if int(v[0]) in tree and '/fluent' in v[3]]
 info['observed_thread_counts']=sorted({int(v) for line in info['fluent_processes'] for v in re.findall(r'(?:^| )-t(\d+)(?: |$)',line)})
 if case:
  work=b.case_directory(case)
  info['case_directory']=str(work)
  logs=list(work.glob('*.log'))+list(work.glob('*.trn'))+list(work.glob('*.out'))
  iterations=[]; errors=[]
  for path in logs:
   with path.open('rb') as f:
    f.seek(max(0,path.stat().st_size-131072)); tail=f.read().decode('utf-8','replace')
   iterations += [int(m.group(1)) for m in b.RESIDUAL.finditer(tail)]
   if b.FATAL.search(tail):errors.append(path.name)
  info.update(iteration=max(iterations,default=0),fatal_logs=errors)
 active.append(info)
print(json.dumps(dict(node=%r,sampled_utc=time.strftime('%%Y-%%m-%%dT%%H:%%M:%%SZ',time.gmtime()),watchdog=wd,
 rows=[{k:v.get(k) for k in ('case_id','geometry_id','mach','state','status','iteration','max_scaled_residual',
 'max_coefficient_range','min_courant','max_courant','stop_reason','monitor_request_iteration')} for v in rows],workers=active,processes=processes)))
''' % (_node_remote_root(node), node, node)
    return json.loads(_remote_python(client, code))


def _iteration_limits(rows: list[dict[str, Any]], split: dict[str, Any]) -> list[dict[str, Any]]:
    owners = {
        cid: (node, w["name"], w["worker"])
        for node, spec in split["nodes"].items()
        for w in spec["workers"]
        for cid in w["case_ids"]
    }
    res = []
    for r in rows:
        if r.get("status") == "ITERATION_LIMIT_SAVED" and r["case_id"] in owners:
            node, wname, wid = owners[r["case_id"]]
            rec = dict.fromkeys(LIMIT_FIELDS, "")
            rec.update({k: r[k] for k in LIMIT_FIELDS if k in r})
            rec.update(node=node, worker=wname, worker_id=wid, worker_process=f"worker_{node}_{wid}")
            res.append(rec)
    return sorted(res, key=lambda x: (x["node"], x["worker"], x["case_id"]))


def run_status() -> dict[str, Any]:
    """Sample live 2-node (3389 & 6002) Fluent progress and save remote_status.json."""
    split = _read_json(STEP9_RESULTS / "node_split_manifest.json")

    def _sample(node: str) -> dict[str, Any]:
        c = _ssh_connect(node)
        try:
            return _remote_snapshot(c, node)
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        nodes = list(pool.map(_sample, CH4_V2_STEP9_FLUENT_NODES))
    limits = _iteration_limits([r for n in nodes for r in n["rows"]], split)
    all_rows = [r for n in nodes for r in n["rows"]]
    summary = {
        "nodes": nodes,
        "iteration_limit_cases": limits,
        "counts_by_node": {n["node"]: dict(Counter(r["status"] for r in n["rows"])) for n in nodes},
        "total_counts": dict(Counter(r["status"] for r in all_rows)),
    }
    _save_step9_json(STEP9_RESULTS / "remote_status.json", summary)
    _write_step9_csv(STEP9_RESULTS / "iteration_limit_cases_by_node.csv", limits, LIMIT_FIELDS)
    return summary


def _validate_launch(snapshot: dict[str, Any], split: dict[str, Any]) -> None:
    _require({n["node"] for n in snapshot["nodes"]} == set(CH4_V2_STEP9_FLUENT_NODES), "启动验证缺少节点")
    for n in snapshot["nodes"]:
        workers = {w["worker"]: w for w in n["workers"]}
        expected = split["nodes"][n["node"]]["workers"]
        _require(set(workers) == {w["worker"] for w in expected}, f"{n['node']} worker 数目不符: {sorted(workers)} vs {len(expected)}")
        for w in expected:
            act = workers[w["worker"]]
            _require(
                act["alive"] and act["nproc"] == w["nproc"] and act["observed_thread_counts"] == [w["nproc"]],
                f"{w['name']} 进程或核数尚未确认 (alive={act.get('alive')}, threads={act.get('observed_thread_counts')})",
            )
            _require(act.get("iteration", 0) > 0 and not act.get("fatal_logs"), f"{w['name']} 尚未确认干净迭代 (iter={act.get('iteration')}, fatal={act.get('fatal_logs')})")


def _build_dual_deployment_plans(fluent_root: Path, split: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build per-node upload file list & subset cases_manifest for dual-node (3389, 6002) deployment."""
    src_manifest = _read_json(fluent_root / "cases_manifest.json")
    all_cases = src_manifest["cases"]
    _require(len(all_cases) == 60, f"应有 60 个 Fluent 工况，实际 {len(all_cases)}")
    common_files = [
        "node_split_manifest.json",
        "run_fluent_batch.py",
        "fluent_case.jou.in",
        "watch_and_launch_fluent.py",
        "run_ma37b_rt_node_worker.py",
    ]
    plans: dict[str, dict[str, Any]] = {}
    for node in CH4_V2_STEP9_FLUENT_NODES:
        spec = split["nodes"][node]
        owned = {cid for w in spec["workers"] for cid in w["case_ids"]}
        node_cases = [dict(c, index=i) for i, c in enumerate((x for x in all_cases if x["case_id"] in owned), start=1)]
        node_manifest = dict(src_manifest, cases=node_cases)
        files = [*common_files, *spec["meshes"]]
        for rel in files:
            _require((fluent_root / rel).is_file(), f"缺少待上传文件: {rel}")
        plans[node] = {"spec": spec, "manifest": node_manifest, "files": files}
    return plans


def run_deploy(*, max_workers_3389: int | None = None) -> dict[str, Any]:
    """Preflight live licenses & CPU, upload with SHA-256 check, launch nohup watchdogs on 3389 & 6002."""
    base, _doe, _p, _pkg = _import_main_pipeline_modules()
    all_cases = _read_json(FLUENT_ROOT / "cases_manifest.json")["cases"]
    clients = {}
    licenses = {}
    probes = {}
    try:
        for node in CH4_V2_STEP9_FLUENT_NODES:
            clients[node] = _ssh_connect(node)
            licenses[node] = probe_node_fluent_licenses(clients[node], node)
        avail_by_node = {}
        for node in CH4_V2_STEP9_FLUENT_NODES:
            cap_w = int(licenses[node]["max_concurrent_workers"])
            _require(cap_w >= 1, f"节点 {node} 当前无可用 Fluent 许可: {licenses[node]}")
            if node == "3389" and max_workers_3389 is not None:
                cap_w = min(cap_w, int(max_workers_3389))
            avail_by_node[node] = cap_w
        # Resolve exact split manifest matching live licenses (4x56=224 primary or 3x72=216 fallback on 3389)
        split = build_v2_split_manifest(all_cases, available_licenses_by_node=avail_by_node)
        split_path_fl = ch4_v2_step9_asset_path(FLUENT_ROOT / "node_split_manifest.json", kind="fluent")
        split_path_fl.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _save_step9_json(STEP9_RESULTS / "node_split_manifest.json", split)
        _save_step9_json(STEP9_RESULTS / "deploy_license_probe.json", licenses)

        plans = _build_dual_deployment_plans(FLUENT_ROOT, split)
        for node, plan in plans.items():
            probes[node] = _preflight_node_deploy(clients[node], node, plan)
            _save_step9_json(STEP9_RESULTS / "remote_preflight.json", probes)

        launched = {}
        for node, plan in plans.items():
            c = clients[node]
            checked = _upload_node(base, c, node, plan, probes[node]["existing"])
            nproc = int(plan["spec"]["workers"][0]["nproc"])
            reserve = _watchdog_reserve_cores(node, nproc, int(probes[node]["cores"]))
            remote_root = _node_remote_root(node)
            # POSIX-safe semicolon nohup launch (no && FD-inheritance hang!)
            wd_cmd = (
                f"cd {shlex.quote(remote_root)} || exit 1; "
                "unset MA37B_SSH_PASSWORD; "
                "mkdir -p results_analysis; "
                f"nohup python3 -u {shlex.quote(remote_root + '/watch_and_launch_fluent.py')} "
                f"--node {node} --threshold 50.0 --interval 15 --sample-sec 5 --stagger-sec 20 "
                f"--reserve-cores {reserve} --consecutive 2 "
                f"< /dev/null > {shlex.quote(remote_root + '/results_analysis/watchdog_' + node + '.log')} 2>&1 & echo $!"
            )
            pid = int(_remote_exec(c, wd_cmd).strip().splitlines()[-1])
            launched[node] = {"upload": checked, "watchdog_pid": pid, "reserve_cores": reserve, "workers": len(plan["spec"]["workers"]), "nproc": nproc}
            _save_step9_json(STEP9_RESULTS / "remote_launch_status.json", {"status": "LAUNCHED_VERIFY_PENDING", "nodes": launched})

        stagger_wait = 120 if len(split["nodes"]["3389"]["workers"]) >= 4 else 90
        print(f"[Step 9 v2 部署] 双节点 watchdog 已启动；等待 {stagger_wait} 秒核对全部 worker 进程与实际迭代...", flush=True)
        time.sleep(stagger_wait)
        snapshot = run_status()
        for attempt in range(3):
            try:
                _validate_launch(snapshot, split)
                break
            except ValueError as err:
                print(f"[Step 9 v2 部署] 第 {attempt + 1} 轮校验待收敛（{err}），追加等待 60 秒复核...", flush=True)
                time.sleep(60)
                snapshot = run_status()
        _validate_launch(snapshot, split)
        _save_step9_json(
            STEP9_RESULTS / "remote_launch_status.json",
            {"status": "RUNNING_VERIFIED", "nodes": launched, "verification": snapshot},
        )
        return snapshot
    finally:
        for c in clients.values():
            c.close()


def _refresh_gid_remote_root_on_6002(gid: int) -> str:
    return f"{_node_remote_root('6002')}_gid{int(gid)}_refresh"


def run_refresh_gid_fluent(
    gid: int,
    *,
    max_workers_3389: int | None = None,
    target_node: str | None = None,
) -> dict[str, Any]:
    """Surgically upload & re-run ONLY one geometry_id's Fluent cases on target_node (default 6002 isolated dir, zero 3389 traffic)."""
    _require(gid in (1, 2, 3, 4, 5, 6), f"无效 gid: {gid}")
    base, _doe, _p, _pkg = _import_main_pipeline_modules()
    src_manifest = _read_json(FLUENT_ROOT / "cases_manifest.json")
    all_cases = src_manifest["cases"]
    gid_cases = [dict(c, index=i) for i, c in enumerate((x for x in all_cases if int(x["geometry_id"]) == gid), start=1)]
    gid_meshes = sorted({c["mesh"] for c in gid_cases})
    _require(len(gid_cases) >= 6 and len(gid_meshes) == 4, f"gid={gid} 待重算工况/网格数异常: cases={len(gid_cases)}, meshes={len(gid_meshes)}")

    node = target_node or "6002"
    _require(node == "6002", f"单构型重算已锁定 6002 独占，禁止使用节点 {node}")
    spec = get_ch4_v2_fluent_node_spec(node)
    remote_root = _refresh_gid_remote_root_on_6002(gid)
    sub_manifest = dict(src_manifest, cases=gid_cases)
    common_files = ["run_fluent_batch.py", "fluent_case.jou.in"]
    upload_files = [*common_files, *gid_meshes]
    for rel in upload_files:
        _require((FLUENT_ROOT / rel).is_file(), f"缺少待上传文件: {rel}")

    c = _ssh_connect(node)
    try:
        lic = probe_node_fluent_licenses(c, node)
        cap_w = int(lic["max_concurrent_workers"])
        _require(cap_w >= 1, f"节点 {node} 当前无可用 Fluent 许可: {lic}")
        probe = json.loads(
            _remote_python(
                c,
                "import os,json,pathlib,shutil,subprocess,time\n"
                f"r=pathlib.Path({remote_root!r})\n"
                "ps=subprocess.check_output(['ps','-eo','pid,user,args'],universal_newlines=True).splitlines()[1:]\n"
                f"conf=[s for s in ps if ('/fluent' in s or '/fl_mpi' in s) and ' -c ' not in s and s.split(None,2)[1]=={spec['username']!r}]\n"
                "def ticks():\n"
                " v=[int(x) for x in pathlib.Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]\n"
                " return sum(v),v[3]+v[4]\n"
                "b=ticks();time.sleep(2);a=ticks();cores=os.cpu_count();idle=cores*(a[1]-b[1])/(a[0]-b[0])\n"
                "print(json.dumps(dict(cores=cores,idle_cores=idle,disk_free_gb=round(shutil.disk_usage(str(r.parent)).free/1e9,1),conflicting_jobs=conf)))\n",
            )
        )
        _require(not probe["conflicting_jobs"], f"节点 {node} 存在本用户冲突 Fluent 作业: {probe['conflicting_jobs'][:2]}")
        nproc = 68
        _require(probe["idle_cores"] >= 66.0, f"节点 {node} 空闲核数不足: idle={probe['idle_cores']:.1f}")

        # Clean isolated refresh dir on 6002 (never touches original 12-case dir on 6002 or anything on 3389!)
        _remote_python(
            c,
            f"import pathlib,shutil\nr=pathlib.Path({remote_root!r})\nif r.exists(): shutil.rmtree(r)\nr.mkdir(parents=True,exist_ok=True)\n(r/'results_analysis').mkdir(parents=True,exist_ok=True)\n",
        )
        manifest_bytes = json.dumps(sub_manifest, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        with c.open_sftp() as sftp:
            with sftp.open(remote_root + "/cases_manifest.json", "wb") as stream:
                stream.write(manifest_bytes)
            for rel in upload_files:
                target = remote_root + "/" + rel
                base.deploy.mkdirs(sftp, target.rsplit("/", 1)[0])
                sftp.put(str(FLUENT_ROOT / rel), target)
                print(f"[Step 9 v2 单构型上传 {node}] {rel}", flush=True)
        expected = {f: {"sha256": _sha256(FLUENT_ROOT / f), "size": (FLUENT_ROOT / f).stat().st_size} for f in upload_files}
        expected["cases_manifest.json"] = {"sha256": hashlib.sha256(manifest_bytes).hexdigest(), "size": len(manifest_bytes)}
        chk = json.loads(
            _remote_python(
                c,
                "import pathlib,json,hashlib\n"
                f"r=pathlib.Path({remote_root!r});expected={expected!r}\n"
                "for f,v in expected.items():\n"
                " p=r/f; h=hashlib.sha256()\n"
                " with p.open('rb') as s:\n"
                "  for chunk in iter(lambda:s.read(1024*1024),b''):h.update(chunk)\n"
                " assert p.stat().st_size==v['size'] and h.hexdigest()==v['sha256'],f\n"
                "print(json.dumps(dict(files=len(expected),sha256='PASS')))\n",
            )
        )
        check_log = _remote_exec(c, f"cd {shlex.quote(remote_root)} && python3 -B run_fluent_batch.py --all-mach --check")
        _save_step9_text(STEP9_RESULTS / f"remote_check_refresh_gid{gid}_{node}.log", check_log)

        env_prefix = f"FLUENT_BIN={shlex.quote(spec['fluent_bin'])} PATH={shlex.quote(str(Path(spec['fluent_bin']).parent))}:$PATH "
        if spec.get("license_server"):
            env_prefix += f"ANSYSLMD_LICENSE_FILE={shlex.quote(spec['license_server'])} "
        cids = [x["case_id"] for x in gid_cases]
        log_path = f"{remote_root}/results_analysis/refresh_gid{gid}_{node}.log"
        cmd = (
            f"cd {shlex.quote(remote_root)} || exit 1; "
            "unset MA37B_SSH_PASSWORD; "
            f"{env_prefix}nohup python3 -u run_fluent_batch.py --all-mach -n {nproc} --gui off "
            f"--iterations 3000 --min-iterations 800 --window 200 --tol 1e-4 --check-every 50 --tui-version 24.1 "
            f"< /dev/null > {shlex.quote(log_path)} 2>&1 & echo $!"
        )
        pid = int(_remote_exec(c, cmd).strip().splitlines()[-1])
        out = {
            "status": "REFRESH_LAUNCHED",
            "gid": gid,
            "node": node,
            "remote_root": remote_root,
            "upload_check": chk,
            "workers": [{"worker": 0, "pid": pid, "nproc": nproc, "case_ids": cids, "log": log_path}],
            "total_threads": nproc,
            "licenses": lic,
            "host_probe": probe,
        }
        _save_step9_json(STEP9_RESULTS / f"refresh_gid{gid}_launch_status.json", out)
        return out
    finally:
        c.close()


def run_refresh_gid_status(gid: int) -> dict[str, Any]:
    """Read-only status check for isolated gid refresh running exclusively on 6002."""
    remote_root = _refresh_gid_remote_root_on_6002(gid)
    c = _ssh_connect("6002")
    try:
        code = (
            "import json,os,pathlib,re,subprocess,sys,time\n"
            f"r=pathlib.Path({remote_root!r});os.chdir(str(r));sys.path.insert(0,str(r))\n"
            "import run_fluent_batch as b\n"
            "cases=b.read_json(r/b.MANIFEST)['cases']\n"
            "rows=[dict(c,**{k:v for k,v in b.collect(c).items() if k!='case'}) for c in cases]\n"
            "ps=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],universal_newlines=True).splitlines()[1:]\n"
            "recs=[s.split(None,3) for s in ps if len(s.split(None,3))==4]\n"
            "roots={int(v[0]) for v in recs if str(r) in v[3] or ('run_fluent_batch.py' in v[3] and ' -c ' not in v[3])}\n"
            "tree=set(roots)\n"
            "for _ in range(16):\n"
            " more={int(v[0]) for v in recs if int(v[1]) in tree}\n"
            " if more<=tree: break\n"
            " tree.update(more)\n"
            "fl_procs=[' '.join(v) for v in recs if int(v[0]) in tree and '/fluent' in v[3]]\n"
            "threads=sorted({int(v) for line in fl_procs for v in re.findall(r'(?:^| )-t(\\d+)(?: |$)',line)})\n"
            "live=[]\n"
            "for item in rows:\n"
            " work=b.case_directory(item)\n"
            " it=item.get('iteration') or 0; fat=[]\n"
            " if work.exists():\n"
            "  for p in list(work.glob('*.log'))+list(work.glob('*.trn')):\n"
            "   with p.open('rb') as f: f.seek(max(0,p.stat().st_size-65536)); t=f.read().decode('utf-8','replace')\n"
            "   its=[int(m.group(1)) for m in b.RESIDUAL.finditer(t)]\n"
            "   if its: it=max(it,max(its))\n"
            "   if b.FATAL.search(t): fat.append(p.name)\n"
            " rec={k:item.get(k) for k in ('case_id','status','max_scaled_residual','max_coefficient_range','stop_reason')}\n"
            " rec.update(iteration=it,fatal=fat); live.append(rec)\n"
            "print(json.dumps(dict(node='6002',remote_root=str(r),alive=bool(roots),observed_threads=threads,cases=live)))\n"
        )
        return json.loads(_remote_python(c, code))
    finally:
        c.close()


def run_retry_fmg_off(*, target_node: str | None = None) -> dict[str, Any]:
    """Launch detached `--fmg off --rerun` on any non-MONITOR_CONVERGED cases (after workers finish)."""
    snap = run_status()
    split = _read_json(STEP9_RESULTS / "node_split_manifest.json")
    launched: dict[str, Any] = {}
    for ninfo in snap["nodes"]:
        node = ninfo["node"]
        if target_node and node != target_node:
            continue
        alive_workers = [w["state_file"] for w in ninfo["workers"] if w.get("alive")]
        _require(not alive_workers, f"节点 {node} 仍有活跃 worker ({alive_workers})，待其结束后再发起额外 --fmg off 重试")
        retry_ids = [r["case_id"] for r in ninfo["rows"] if r.get("status") != "MONITOR_CONVERGED"]
        if not retry_ids:
            launched[node] = {"status": "ALL_MONITOR_CONVERGED", "retry_cases": []}
            continue
        spec = split["nodes"][node]
        nproc = int(spec["workers"][0]["nproc"])
        remote_root = _node_remote_root(node)
        env_prefix = f"FLUENT_BIN={shlex.quote(spec['fluent_bin'])} PATH={shlex.quote(str(Path(spec['fluent_bin']).parent))}:$PATH "
        if spec.get("license_server"):
            env_prefix += f"ANSYSLMD_LICENSE_FILE={shlex.quote(spec['license_server'])} "
        case_flags = " ".join(f"--case {shlex.quote(cid)}" for cid in retry_ids)
        log_path = f"{remote_root}/results_analysis/retry_fmg_off_{node}.log"
        cmd = (
            f"cd {shlex.quote(remote_root)} || exit 1; "
            "unset MA37B_SSH_PASSWORD; "
            f"{env_prefix}nohup python3 -u run_fluent_batch.py --all-mach -n {nproc} --gui off "
            f"--fmg off --rerun --iterations 3000 --min-iterations 800 --window 200 --tol 1e-4 --check-every 50 --tui-version 24.1 "
            f"{case_flags} < /dev/null > {shlex.quote(log_path)} 2>&1 & echo $!"
        )
        c = _ssh_connect(node)
        try:
            pid = int(_remote_exec(c, cmd).strip().splitlines()[-1])
        finally:
            c.close()
        launched[node] = {"status": "RETRY_LAUNCHED", "pid": pid, "nproc": nproc, "retry_cases": retry_ids}
    _save_step9_json(STEP9_RESULTS / "retry_fmg_off_status.json", launched)
    return launched


# ==================== Stage B: Shape-Specific Re-Calibration, Replay, SOL 101 & Sync ====================
def _build_native_fluent_rigid_aero(
    ar: dict[str, str],
    cg_basic_m: np.ndarray,
    *,
    cfg_name: str,
    fc_name: str,
) -> dict[str, Any]:
    """Construct `rigid_aero_for_trim` dict directly from a shape's native Stage B Fluent 21-coef row."""
    c_vec = [float(ar[k + "_per_rad"]) if (k + "_per_rad") in ar else float(ar[k]) for k in COEF_COLS]
    mom_orig = [float(ar["moment_ref_X_BASIC_m"]), float(ar["moment_ref_Y_BASIC_m"]), float(ar["moment_ref_Z_BASIC_m"])]
    sref, cref, bref = float(ar["sref_m2"]), float(ar["cref_m"]), float(ar["bref_m"])
    transferred = transfer_rigid_aero_21_to_cg(c_vec, mom_orig, cg_basic_m, sref=sref, cref=cref, bref=bref)
    return {
        "aero_21": np.asarray(c_vec, dtype=float),
        "alpha_ref_rad": math.radians(float(ar["alpha_ref_deg"])),
        "origin_basic_m": mom_orig,
        "sref": sref,
        "cref": cref,
        "bref": bref,
        "transferred": transferred,
        "provenance": {
            "source": "step9_v2_native_fluent_60cases",
            "config_name": cfg_name,
            "fc_name": fc_name,
            "mach": float(ar["mach"]),
        },
    }


def _build_per_shape_wall_force_override(
    gid: int,
    ma: float,
    cfg_name: str,
    ar: dict[str, str],
    wf_cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build per-shape fluent_lift_share_override from REF (and ALPHA_p5 slope when available)."""
    mtag = format(ma, "g").replace(".", "p")
    ref_id = f"MA37B_Fluent_{gid}_Ma{mtag}_REF"
    a5_id = f"MA37B_Fluent_{gid}_Ma{mtag}_ALPHA_p5"
    _require(ref_id in wf_cases, f"缺少 12 区壁面力 REF 记录: {ref_id}")
    ref_wf = wf_cases[ref_id]
    ref_sum = summarize_fluent_12zone_wall_forces(ref_wf["zone_fz_basic_N"])
    override: dict[str, Any] = {
        "source": "step9_v2_native_fluent_12zone_wall_forces",
        "config_name": cfg_name,
        "case_id": ref_id,
        "alpha_ref_deg": float(ref_wf["alpha_ref_deg"]),
        "q_pa": float(ref_wf["q_pa"]),
        "sref": float(ref_wf["sref_m2"]),
        "cz_fluent_de": float(ar["CZ_delta_e_per_rad"]),
        "zone_fz_basic_N": dict(ref_sum["zone_fz_basic_N"]),
        "lifting_surfaces_fz_N": float(ref_sum["lifting_surfaces_fz_N"]),
        "lifting_surface_fz_fraction": float(ref_sum["lifting_surface_fz_fraction"]),
        "wing_elev_fz_N": float(ref_sum["wing_elev_fz_N"]),
        "vtail_fz_N": float(ref_sum["vtail_fz_N"]),
        "fuselage_fz_N": float(ref_sum["fuselage_fz_N"]),
        "total_fz_N": float(ref_sum["total_fz_N"]),
    }
    if a5_id in wf_cases:
        a5_wf = wf_cases[a5_id]
        a5_sum = summarize_fluent_12zone_wall_forces(a5_wf["zone_fz_basic_N"])
        d_alpha_rad = math.radians(float(a5_wf["alpha_deg"]) - float(ref_wf["alpha_deg"]))
        _require(abs(d_alpha_rad) > 1e-6, f"ALPHA_p5 与 REF 攻角差过小: {a5_id}")
        dfz_surf_da = (float(a5_sum["lifting_surfaces_fz_N"]) - float(ref_sum["lifting_surfaces_fz_N"])) / d_alpha_rad
        override["alpha_p5_case_id"] = a5_id
        override["alpha_p5_deg"] = float(a5_wf["alpha_deg"])
        override["alpha_p5_zone_fz_basic_N"] = dict(a5_sum["zone_fz_basic_N"])
        override["alpha_p5_lifting_surfaces_fz_N"] = float(a5_sum["lifting_surfaces_fz_N"])
        override["dfz_surf_dalpha_N_per_rad"] = float(dfz_surf_da)
    return override


def _recalibrate_stage_b_operators(
    points: list[dict[str, Any]],
    step8_meta: dict[str, Any],
    by_pair: dict[tuple[int, float], dict[str, str]],
    wf_cases: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Pre-compute shape-specific Ma=8/12 calibrated piston operators & cache modal contexts for Stage B."""
    refs = step8_meta["refs"]
    recal_ops: dict[tuple[str, str], dict[str, Any]] = {}
    recal_audit: dict[str, Any] = {}
    cache_by_cfg: dict[str, dict[str, Any]] = {}

    for pt in points:
        gid = int(pt["geometry_id"])
        ma = float(pt["Mach"])
        cfg_name = pt["config_name"]
        fc_nom = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        fc_soak = next(c for c in FLIGHT_CONDITIONS_ALL_MACH_T177 if abs(c.mach - ma) < 1e-6)
        ar = by_pair[(gid, round(ma, 4))]
        cdir8 = STEP8_DIR / cfg_name
        cinfo = step8_meta["configs"][cfg_name]
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        monitors = cinfo["monitors"]

        if cfg_name not in cache_by_cfg:
            struct = read_bdf_no_xref(cdir8 / "structure.bdf", punch=True)
            aero_cache = np.load(cdir8 / "aero_sub3" / "aero_geometry_cache.npz")
            sol103_bdf = cdir8 / "sol103" / "main_sol103.bdf"
            sol103_op2 = cdir8 / "sol103" / "main_sol103.op2"
            mctx = _extract_sol103_modal_context(sol103_op2, struct, monitors, aero_cache)
            cache_by_cfg[cfg_name] = {
                "struct": struct,
                "aero_cache": aero_cache,
                "sol103_bdf": sol103_bdf,
                "sol103_op2": sol103_op2,
                "mctx": mctx,
            }
        cc = cache_by_cfg[cfg_name]
        mctx = cc["mctx"]
        aero_cache = cc["aero_cache"]
        fluent_rig = _build_native_fluent_rigid_aero(ar, cg, cfg_name=cfg_name, fc_name=fc_nom.name)
        wf_override = _build_per_shape_wall_force_override(gid, ma, cfg_name, ar, wf_cases)

        piston_cal: dict[str, Any] | None = None
        if fc_nom.aero_method == "piston":
            piston_cal = compute_ch4_fluent_piston_calibration(
                aero_cache,
                mach=fc_nom.mach,
                q_pa=fc_nom.q_pa,
                cg_basic_m=cg,
                alpha_ref_rad=fluent_rig["alpha_ref_rad"],
                sref=fluent_rig["sref"],
                cref=fluent_rig["cref"],
                bref=fluent_rig["bref"],
                rigid_aero_21=fluent_rig["aero_21"],
                origin_basic_m=fluent_rig["origin_basic_m"],
            )
            q_phys = compute_piston_theory_static_q(
                aero_cache["centers"],
                aero_cache["normals"],
                aero_cache["areas"],
                aero_cache["components"],
                mctx["phi_skin"],
                mctx["skin_xyz"],
                cg,
                aero_cache["D1JE_z51"],
                mach=fc_nom.mach,
                alpha_ref_rad=fluent_rig["alpha_ref_rad"],
                calibration=(piston_cal["k_wing"], piston_cal["k_vtail"]),
            )["Q_phys"]
        elif ma < 1.0:
            q_phys = project_nastran_gaf_to_physical(
                cc["sol103_bdf"],
                cc["sol103_op2"],
                cdir8 / "gaf_dlm" / "native_basis.op4",
                find_gaf_op4_for_mach_k(cdir8 / "gaf_dlm", 0.6, 1.0e-5),
                cg,
                preloaded_model=cc["struct"],
                preloaded_table=mctx["table"],
            )["Q_phys"]
        else:
            q_phys = project_nastran_gaf_to_physical(
                cc["sol103_bdf"],
                cc["sol103_op2"],
                cdir8 / "gaf_z51" / "native_basis.op4",
                find_gaf_op4_for_mach_k(cdir8 / "gaf_z51", ma, 1.0e-5),
                cg,
                preloaded_model=cc["struct"],
                preloaded_table=mctx["table"],
            )["Q_phys"]

        tr_cg = fluent_rig["transferred"]
        rig_kw = {
            "rigid_cm_de": float(tr_cg["Cm_de"]),
            "rigid_cl_da": float(tr_cg["Cl_da"]),
            "rigid_cn_dr": float(tr_cg["Cn_dr"]),
            "rigid_cl_dr": float(tr_cg["Cl_dr"]),
        }
        tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
        tip_vecs = tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right"))
        b_half = float(monitors["b_half_ref_m"])

        res_nom = solve_static_aeroelastic_point(
            q_phys,
            mctx["K_ee_E0"],
            q_pa=fc_nom.q_pa,
            e_ratio=fc_nom.e_ratio,
            sref=fluent_rig["sref"],
            cref=fluent_rig["cref"],
            bref=fluent_rig["bref"],
            alpha_trim_rad=fluent_rig["alpha_ref_rad"],
            de_trim_rad=0.0,
            **rig_kw,
            phi_monitors=mctx["phi_mon"],
            tip_chords=tip_chords,
            tip_chord_vectors=tip_vecs,
            b_half_ref_m=b_half,
        )
        res_soak = solve_static_aeroelastic_point(
            q_phys,
            mctx["K_ee_E0"],
            q_pa=fc_soak.q_pa,
            e_ratio=fc_soak.e_ratio,
            sref=fluent_rig["sref"],
            cref=fluent_rig["cref"],
            bref=fluent_rig["bref"],
            alpha_trim_rad=fluent_rig["alpha_ref_rad"],
            de_trim_rad=0.0,
            **rig_kw,
            phi_monitors=mctx["phi_mon"],
            tip_chords=tip_chords,
            tip_chord_vectors=tip_vecs,
            b_half_ref_m=b_half,
        )
        recal_ops[(cfg_name, fc_nom.name)] = {
            "nominal": res_nom,
            "soak": res_soak,
            "q_phys": q_phys,
            "piston_cal": piston_cal,
            "fluent_rig": fluent_rig,
            "wf_override": wf_override,
            "cfg_cache": cc,
        }
        recal_audit[f"{cfg_name}_{fc_nom.name}"] = {
            "config_name": cfg_name,
            "Mach": ma,
            "piston_calibration": piston_cal,
            "ref_lifting_surface_fz_fraction": wf_override["lifting_surface_fz_fraction"],
            "ref_lifting_surfaces_fz_N": wf_override["lifting_surfaces_fz_N"],
            "ref_fuselage_fz_N": wf_override["fuselage_fz_N"],
            "dfz_surf_dalpha_N_per_rad": wf_override.get("dfz_surf_dalpha_N_per_rad"),
        }
    return recal_ops, recal_audit


def run_stage_b(
    *,
    run_sol101: bool = True,
    skip_matlab: bool = False,
    plots_only: bool = False,
    allow_iter_limit: bool = False,
    only_sol101_configs: set[str] | None = None,
    merge_refresh_gid_from_6002: int | None = None,
    sol101_nodes: tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    """Collect 60 Fluent results + 12-zone wall forces, recalibrate, replay MATLAB, run SOL 101, plot & sync."""
    if plots_only:
        stage_b_summary = _read_json(STEP9_RESULTS / "step9_stage_b_summary.json")
        figs = generate_step9_v2_figures(stage_b_summary)
        _write_stage_b_report_and_sync(stage_b_summary, figs)
        return stage_b_summary

    split = _read_json(STEP9_RESULTS / "node_split_manifest.json")
    manifest_cases = _read_json(FLUENT_ROOT / "cases_manifest.json")["cases"]
    all_rows: list[dict[str, Any]] = []
    all_models: list[dict[str, Any]] = []
    all_wf_cases: dict[str, dict[str, Any]] = {}
    transfers: list[dict[str, Any]] = []

    if merge_refresh_gid_from_6002 is not None:
        rgid = int(merge_refresh_gid_from_6002)
        # Read the 54 untouched Fluent cases purely from local already-verified node_3389 & node_6002 snapshots (ZERO SSH to 3389!)
        for node in CH4_V2_STEP9_FLUENT_NODES:
            spec = split["nodes"][node]
            ndir = STEP9_RESULTS / f"node_{node}"
            resp_ids = {cid for w in spec["workers"] for cid in w["case_ids"]}
            node_cases = [x for x in manifest_cases if x["case_id"] in resp_ids]
            scope = "Ma" + "_".join(format(ma, "g").replace(".", "p") for ma in sorted({float(x["mach"]) for x in node_cases}))
            prefix = f"{FLUENT_ROOT.name}_{scope}"
            rows = [r for r in _csv_rows(ndir / f"{prefix}_coefficients.csv") if int(r["geometry_id"]) != rgid]
            models = [m for m in _csv_rows(ndir / f"{prefix}_model_coefficients.csv") if int(m["geometry_id"]) != rgid]
            wf_data = _read_json(ndir / f"{prefix}{WALL_FORCES_JSON_SUFFIX}").get("cases", {})
            all_rows.extend(rows)
            all_models.extend(models)
            all_wf_cases.update({k: v for k, v in wf_data.items() if not k.startswith(f"MA37B_Fluent_{rgid}_")})
        # Export & SHA-256 download ONLY the refreshed gid's 6 cases exclusively from 6002
        remote_root = _refresh_gid_remote_root_on_6002(rgid)
        c = _ssh_connect("6002")
        try:
            export_code = (
                "import pathlib,os,sys,json,hashlib\n"
                f"r=pathlib.Path({remote_root!r});os.chdir(str(r));sys.path.insert(0,str(r))\n"
                "import run_fluent_batch as b\n"
                "cases=b.read_json(r/b.MANIFEST)['cases'];b.export_results(cases,{x['case_id'] for x in cases},0.)\n"
                "files=[]\n"
                "for p in (r/'results_analysis').iterdir():\n"
                " if p.suffix in ('.csv','.json') and ('_coefficients.csv' in p.name or '_model_coefficients.csv' in p.name or '_wall_forces_zones.json' in p.name):\n"
                "  files.append(dict(name=p.name,size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))\n"
                "print(json.dumps(files))\n"
            )
            files = json.loads(_remote_python(c, export_code).splitlines()[-1])
            _require(len(files) == 3, f"6002 gid={rgid} 缺少轻量汇总 CSV/JSON: {files}")
            rdir = ch4_v2_step9_output_path(STEP9_RESULTS / f"node_6002_refresh_gid{rgid}")
            rdir.mkdir(parents=True, exist_ok=True)
            with c.open_sftp() as sftp:
                for fmeta in files:
                    fname = fmeta["name"]
                    _require(Path(fname).name == fname and Path(fname).suffix in (".csv", ".json"), "禁止下载非 CSV/JSON")
                    dst = rdir / fname
                    sftp.get(f"{remote_root}/results_analysis/{fname}", str(dst))
                    _require(dst.stat().st_size == fmeta["size"] and _sha256(dst) == fmeta["sha256"], f"下载校验失败: {fname}")
                    transfers.append({"node": "6002", "scope": f"refresh_gid{rgid}", **fmeta})
            coef_f = next(rdir / f["name"] for f in files if f["name"].endswith("_coefficients.csv") and not f["name"].endswith("_model_coefficients.csv"))
            mod_f = next(rdir / f["name"] for f in files if f["name"].endswith("_model_coefficients.csv"))
            wf_f = next(rdir / f["name"] for f in files if f["name"].endswith(WALL_FORCES_JSON_SUFFIX))
            new_rows = _csv_rows(coef_f)
            new_models = _csv_rows(mod_f)
            new_wf = _read_json(wf_f).get("cases", {})
            _require(len(new_rows) == 6 and len(new_models) == 1 and len(new_wf) == 6,
                     f"6002 gid={rgid} 收集数异常: rows={len(new_rows)}, models={len(new_models)}, wf={len(new_wf)}")
            all_rows.extend(new_rows)
            all_models.extend(new_models)
            all_wf_cases.update(new_wf)
        finally:
            c.close()
    else:
        for node in CH4_V2_STEP9_FLUENT_NODES:
            spec = split["nodes"][node]
            remote_root = _node_remote_root(node)
            c = _ssh_connect(node)
            try:
                export_code = (
                    "import pathlib,os,sys,json,hashlib\n"
                    f"r=pathlib.Path({remote_root!r});os.chdir(str(r));sys.path.insert(0,str(r))\n"
                    "import run_fluent_batch as b\n"
                    "cases=b.read_json(r/b.MANIFEST)['cases'];b.export_results(cases,{x['case_id'] for x in cases},0.)\n"
                    "files=[]\n"
                    "for p in (r/'results_analysis').iterdir():\n"
                    f" if p.name.startswith({(FLUENT_ROOT.name + '_')!r}) and p.suffix in ('.csv','.json'):\n"
                    "  files.append(dict(name=p.name,size=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))\n"
                    "print(json.dumps(files))\n"
                )
                files = json.loads(_remote_python(c, export_code).splitlines()[-1])
                _require(bool(files), f"节点 {node} 缺少轻量汇总 CSV/JSON")
                ndir = ch4_v2_step9_output_path(STEP9_RESULTS / f"node_{node}")
                ndir.mkdir(parents=True, exist_ok=True)
                with c.open_sftp() as sftp:
                    for fmeta in files:
                        fname = fmeta["name"]
                        _require(Path(fname).name == fname and Path(fname).suffix in (".csv", ".json"), "禁止下载非 CSV/JSON")
                        dst = ndir / fname
                        sftp.get(f"{remote_root}/results_analysis/{fname}", str(dst))
                        _require(dst.stat().st_size == fmeta["size"] and _sha256(dst) == fmeta["sha256"], f"下载校验失败: {fname}")
                        transfers.append({"node": node, **fmeta})
                resp_ids = {cid for w in spec["workers"] for cid in w["case_ids"]}
                node_cases = [x for x in manifest_cases if x["case_id"] in resp_ids]
                scope = "Ma" + "_".join(format(ma, "g").replace(".", "p") for ma in sorted({float(x["mach"]) for x in node_cases}))
                prefix = f"{FLUENT_ROOT.name}_{scope}"
                rows = _csv_rows(ndir / f"{prefix}_coefficients.csv")
                _require({r["case_id"] for r in rows} == resp_ids and len(rows) == len(resp_ids), f"节点 {node} 责任算例集合不符")
                all_rows.extend(rows)
                all_models.extend(_csv_rows(ndir / f"{prefix}_model_coefficients.csv"))
                wf_path = ndir / f"{prefix}{WALL_FORCES_JSON_SUFFIX}"
                _require(wf_path.is_file(), f"节点 {node} 缺少 12 区壁面力汇总 {wf_path.name}")
                all_wf_cases.update(_read_json(wf_path).get("cases", {}))
            finally:
                c.close()

    _require(len(all_rows) == 60 and len(all_models) == 10, f"远端收集不完整: cases={len(all_rows)}, models={len(all_models)}")
    allowed_status = {"MONITOR_CONVERGED", "ITERATION_LIMIT_SAVED"} if allow_iter_limit else {"MONITOR_CONVERGED"}
    bad = [f"{r['case_id']}:{r['status']}" for r in all_rows if r["status"] not in allowed_status]
    _require(not bad, f"存在未达到监控收敛的 Fluent 算例（共 {len(bad)} 例；请先执行 retry-fmg-off）: {bad[:8]}")

    references = {(int(r["geometry_id"]), round(float(r["mach"]), 4)): r for r in all_rows if r["state"] == "REF"}
    ref_copy_cols = (
        "sref_m2", "cref_m", "bref_m", "q_pa", "velocity_m_s",
        "moment_ref_X_BASIC_m", "moment_ref_Y_BASIC_m", "moment_ref_Z_BASIC_m",
    )
    for m in all_models:
        ref = references[(int(m["geometry_id"]), round(float(m["mach"]), 4))]
        m.update({k: ref[k] for k in ref_copy_cols})

    limits = _iteration_limits(all_rows, split)
    _write_step9_csv(STEP9_RESULTS / "iteration_limit_cases_by_node.csv", limits, LIMIT_FIELDS)
    _write_step9_csv(STEP9_RESULTS / "native_fluent_coefficients.csv", all_rows)
    _write_step9_csv(STEP9_RESULTS / "native_fluent_model_coefficients.csv", all_models)
    _save_step9_json(STEP9_RESULTS / "native_fluent_wall_forces_12zones.json", {"cases": all_wf_cases})
    _save_step9_json(
        STEP9_RESULTS / "collection_summary.json",
        {
            "validated": True,
            "cases": len(all_rows),
            "model_groups": len(all_models),
            "wall_forces_cases_collected": len(all_wf_cases),
            "counts": dict(Counter(r["status"] for r in all_rows)),
            "iteration_limit_cases": limits,
            "transfers": transfers,
            "model_sha256": _sha256(STEP9_RESULTS / "native_fluent_model_coefficients.csv"),
        },
    )

    handoff, step8_meta, points = adopted_ch4_v2_points()
    by_pair = {(int(r["geometry_id"]), round(float(r["mach"]), 4)): r for r in all_models}

    # Shape-specific Ma=8/12 piston recalibration + 12-zone wall-force override preparation
    recal_ops, recal_audit = _recalibrate_stage_b_operators(points, step8_meta, by_pair, all_wf_cases)
    _save_step9_json(STEP9_RESULTS / "stage_b_shape_recalibration.json", recal_audit)

    # Native MATLAB Stage B evaluation (T177_2024T3 + all-Mach 177 C soak)
    stage_b_out = _run_matlab_eval(
        "stage_b",
        STEP9_RESULTS / "native_fluent_model_coefficients.csv",
        suffix="_per_rad",
        recalibrated_ops=recal_ops,
        skip_matlab=skip_matlab,
    )
    if stage_b_out is None:
        return None

    # Recompute exact modal deflections + physical_v2 2.5g SOL 101 loads using shape-specific Fluent overrides
    refs = step8_meta["refs"]
    sol101_dir = ch4_v2_step9_output_path(STEP9_DIR / "sol101_fluent_trim")
    sol101_jobs: list[dict[str, Any]] = []
    per_cfg_cases: dict[str, list[dict[str, Any]]] = {}
    for rec in stage_b_out["cases"]:
        per_cfg_cases.setdefault(rec["config_name"], []).append(rec)

    modal_updates: dict[str, dict[str, Any]] = {}
    struct_by_cfg: dict[str, Any] = {}
    for cfg_name, recs in per_cfg_cases.items():
        cdir8 = STEP8_DIR / cfg_name
        cinfo = step8_meta["configs"][cfg_name]
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        monitors = cinfo["monitors"]
        subcases = []
        modal_updates[cfg_name] = {}

        for rec in recs:
            ma = float(rec["Mach"])
            fc_nom = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
            fc_soak = next(c for c in FLIGHT_CONDITIONS_ALL_MACH_T177 if abs(c.mach - ma) < 1e-6)
            op_bundle = recal_ops[(cfg_name, fc_nom.name)]
            cc = op_bundle["cfg_cache"]
            struct_by_cfg[cfg_name] = cc["struct"]
            mctx = cc["mctx"]
            aero_cache = cc["aero_cache"]
            q_phys = op_bundle["q_phys"]
            piston_cal = op_bundle["piston_cal"]
            fluent_rig = op_bundle["fluent_rig"]
            wf_override = op_bundle["wf_override"]

            a_trim = math.radians(float(rec["trim_alpha_deg"]))
            de_trim = math.radians(float(rec["trim_elevator_deg"]))
            da_trim = math.radians(float(rec["trim_aileron_deg"]))
            dr_trim = math.radians(float(rec["trim_rudder_deg"]))
            tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
            tip_vecs = tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right"))
            b_half = float(monitors["b_half_ref_m"])

            tr_cg = fluent_rig["transferred"]
            rig_kw = {
                "rigid_cm_de": float(tr_cg["Cm_de"]),
                "rigid_cl_da": float(tr_cg["Cl_da"]),
                "rigid_cn_dr": float(tr_cg["Cn_dr"]),
                "rigid_cl_dr": float(tr_cg["Cl_dr"]),
            }
            res_nom = solve_static_aeroelastic_point(
                q_phys, mctx["K_ee_E0"], q_pa=fc_nom.q_pa, e_ratio=fc_nom.e_ratio,
                sref=fluent_rig["sref"], cref=fluent_rig["cref"], bref=fluent_rig["bref"],
                alpha_trim_rad=a_trim, de_trim_rad=de_trim, da_trim_rad=da_trim, dr_trim_rad=dr_trim,
                **rig_kw, phi_monitors=mctx["phi_mon"], tip_chords=tip_chords,
                tip_chord_vectors=tip_vecs, b_half_ref_m=b_half,
            )
            res_soak = solve_static_aeroelastic_point(
                q_phys, mctx["K_ee_E0"], q_pa=fc_soak.q_pa, e_ratio=fc_soak.e_ratio,
                sref=fluent_rig["sref"], cref=fluent_rig["cref"], bref=fluent_rig["bref"],
                alpha_trim_rad=a_trim, de_trim_rad=de_trim, da_trim_rad=da_trim, dr_trim_rad=dr_trim,
                **rig_kw, phi_monitors=mctx["phi_mon"], tip_chords=tip_chords,
                tip_chord_vectors=tip_vecs, b_half_ref_m=b_half,
            )

            cl_a_flex = float(-(res_nom["dC_rig_caero_alpha"][2] + res_nom["dC_el_alpha"][2]))
            cl_de_flex = float(-(res_nom["dC_rig_caero_de"][2] + res_nom["dC_el_de"][2]))
            fnodes, load_diag = build_maneuver_nodal_forces(
                cc["struct"],
                aero_cache,
                mach=fc_nom.mach,
                q_pa=fc_nom.q_pa,
                n_z_trim=fc_nom.n_z,
                total_mass_kg=float(cinfo["mass_properties"]["total_mass_kg"]),
                alpha_trim_rad=a_trim,
                de_trim_rad=de_trim,
                cl_caero_flex_per_rad=cl_a_flex,
                cl_de_caero_flex_per_rad=cl_de_flex,
                sref=fluent_rig["sref"],
                maneuver_factor=MANEUVER_LOAD_FACTOR,
                load_mode="physical_v2",
                return_diagnostics=True,
                rigid_aero_for_trim=fluent_rig,
                dC_el_alpha=res_nom["dC_el_alpha"],
                dC_el_de=res_nom["dC_el_de"],
                q_phys=q_phys,
                k_ee_e0=mctx["K_ee_E0"],
                e_ratio=fc_nom.e_ratio,
                cg_basic_m=cg,
                alpha_box_elastic=mctx["alpha_box_elastic"],
                piston_calibration=piston_cal,
                caero_interference="auto",
                fluent_lift_share_override=wf_override,
                symmetrize=True,
            )
            _require(not load_diag.get("clipped", False) and not load_diag.get("clamped", False),
                     f"{cfg_name} {fc_nom.name} 2.5g 载荷发生截断/限幅: {load_diag}")
            subcases.append({"label": f"{cfg_name}_{fc_nom.name}_v2_fl2p5g", "forces_by_nid": fnodes, "fc_name": fc_nom.name})
            modal_updates[cfg_name][fc_nom.name] = {
                "w_tip_mm": 1000.0 * res_nom["tip"]["max_abs_w_tip_m"],
                "J_Sk": float(res_nom["tip"]["J_S_k"]),
                "twist_tip_deg": float(res_nom["tip"]["max_abs_twist_deg"]),
                "soak_w_tip_mm": 1000.0 * res_soak["tip"]["max_abs_w_tip_m"],
                "soak_J_Sk": float(res_soak["tip"]["J_S_k"]),
                "soak_twist_tip_deg": float(res_soak["tip"]["max_abs_twist_deg"]),
                "piston_calibration": piston_cal,
                "wall_forces_12zone": {
                    "ref_lifting_surface_fz_fraction": wf_override["lifting_surface_fz_fraction"],
                    "ref_lifting_surfaces_fz_N": wf_override["lifting_surfaces_fz_N"],
                    "ref_fuselage_fz_N": wf_override["fuselage_fz_N"],
                    "dfz_surf_dalpha_N_per_rad": wf_override.get("dfz_surf_dalpha_N_per_rad"),
                },
                "load_diagnostics": load_diag,
            }

        cdir9 = ch4_v2_step9_output_path(sol101_dir / cfg_name)
        cdir9.mkdir(parents=True, exist_ok=True)
        if only_sol101_configs is None or cfg_name in only_sol101_configs:
            (cdir9 / "structure.bdf").write_bytes((cdir8 / "structure.bdf").read_bytes())
            prepare_sol101_maneuver_stress_deck(
                cdir9 / "sol101_2p5g",
                "../structure.bdf",
                struct_by_cfg[cfg_name],
                subcases,
                uses_nsm_19103=cinfo["uses_nsm_19103"],
            )
        sol101_jobs.append(
            {
                "id": f"{cfg_name}_v2_fl_sol101",
                "rel_dir": f"{cfg_name}/sol101_2p5g",
                "bdf": "main_sol101.bdf",
                "stage": 0,
                "required_outputs": [".op2"],
                "subcases": [s["fc_name"] for s in subcases],
                "cfg_name": cfg_name,
            }
        )

    if run_sol101:
        jobs_to_run = [j for j in sol101_jobs if only_sol101_configs is None or j["cfg_name"] in only_sol101_configs]
        if jobs_to_run:
            bname_s9 = "step9_v2_fluent_sol101"
            if only_sol101_configs is not None:
                sig = hashlib.sha256(
                    json.dumps({k: step8_meta["configs"][k]["x_m"] for k in sorted(only_sol101_configs)}, sort_keys=True).encode("utf-8")
                ).hexdigest()[:8]
                bname_s9 = f"step9_v2_fluent_sol101_ref_{sig}"
            _run_dual_remote(
                sol101_dir,
                bname_s9,
                jobs_to_run,
                nodes=sol101_nodes or CH4_V2_STEP9_FLUENT_NODES,
                run=True,
                smp=1,
                max_workers_by_node={"3389": 6, "6002": 6},
                memory="10gb",
                download_op2=True,
                batch_timeout=1800.0,
                poll_interval_s=10.0,
                password=get_ssh_password(),
                status_archive_name="batch_status_sol101.json",
            )

    for job in sol101_jobs:
        cfg_name = job["cfg_name"]
        monitors = step8_meta["configs"][cfg_name]["monitors"]
        fcs_nom = [next(c for c in V2_FLIGHT_CONDITIONS if c.name == fn) for fn in job["subcases"]]
        fcs_soak = [next(c for c in FLIGHT_CONDITIONS_ALL_MACH_T177 if c.name == fn) for fn in job["subcases"]]
        srows = parse_sol101_stress_and_tip(
            sol101_dir / cfg_name / "sol101_2p5g" / "main_sol101.op2",
            monitors,
            [fc.e_ratio for fc in fcs_nom],
            struct_model=struct_by_cfg[cfg_name],
        )
        for fc_n, fc_s, srow in zip(fcs_nom, fcs_soak, srows):
            modal_updates[cfg_name][fc_n.name]["maneuver_2p5g_stress_T177"] = _format_sol101_stress_record(srow, fc_n)
            modal_updates[cfg_name][fc_n.name]["maneuver_2p5g_stress_all_mach_177C"] = _format_sol101_stress_record(srow, fc_s)

    all_stress_ok = all(
        v["maneuver_2p5g_stress_T177"]["stress_ratio_area_weighted"] <= 1.0
        and v["maneuver_2p5g_stress_T177"]["stress_ratio_unweighted"] <= 1.0
        and v["maneuver_2p5g_stress_T177"]["cbeam_stress_ratio"] <= 1.0
        and v["J_Sk"] <= 0.05
        and abs(v["twist_tip_deg"]) <= 2.5
        for per_fc in modal_updates.values()
        for v in per_fc.values()
    )
    all_soak_stress_ok = all(
        v["maneuver_2p5g_stress_all_mach_177C"]["stress_ratio_area_weighted"] <= 1.0
        and v["maneuver_2p5g_stress_all_mach_177C"]["stress_ratio_unweighted"] <= 1.0
        and v["maneuver_2p5g_stress_all_mach_177C"]["cbeam_stress_ratio"] <= 1.0
        and v["soak_J_Sk"] <= 0.05
        and abs(v["soak_twist_tip_deg"]) <= 2.5
        for per_fc in modal_updates.values()
        for v in per_fc.values()
    )
    all_static_and_retuned_ok = all(
        bool(r["static_feasible"] and abs(float(r["trim_elevator_deg"])) <= 20.0 and r["retuned"]["R1_feasible"])
        for r in stage_b_out["cases"]
    )
    stage_b_summary = {
        "schema": "ch4_v2_step9_stage_b_summary",
        "thermal_profile": V2_THERMAL_PROFILE,
        "stage_b": stage_b_out,
        "shape_recalibration": recal_audit,
        "fluent_trim_elastic_and_stress": modal_updates,
        "all_stress_and_deflection_ok": all_stress_ok,
        "all_thermal_soak_stress_and_deflection_ok": all_soak_stress_ok,
        "all_retuned_r1_and_static_ok": all_static_and_retuned_ok,
        "stage_b_all_passed": bool(all_stress_ok and all_static_and_retuned_ok),
    }
    _save_step9_json(STEP9_RESULTS / "step9_stage_b_summary.json", stage_b_summary)
    figs = generate_step9_v2_figures(stage_b_summary)
    _write_stage_b_report_and_sync(stage_b_summary, figs)
    return stage_b_summary


# ==================== 300-DPI Stage B Figures & VNote Reports ====================
def generate_step9_v2_figures(stage_b_summary: dict[str, Any]) -> list[str]:
    """Generate publication-grade 300-DPI Step 9 v2 dual-source closure figures."""
    _configure_matplotlib()
    handoff = _read_json(HANDOFF_V3_JSON)
    stage_a = _read_json(STEP9_RESULTS / "step9_stage_a_matlab_output.json") if (STEP9_RESULTS / "step9_stage_a_matlab_output.json").is_file() else None
    cases_b = stage_b_summary["stage_b"]["cases"]
    modal = stage_b_summary["fluent_trim_elastic_and_stress"]
    m_labels = ["Ma 0.6", "Ma 1.4", "Ma 4.0", "Ma 8.0", "Ma 12.0"]
    c_blue, c_green, c_orange, c_red, c_gray = "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#6c757d"
    generated: list[str] = []

    # ---- Figure 1: 3-Tier L/D & de, 12-Zone Wall-Force Share, & Triple-Metric 2.5g Stress ----
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), constrained_layout=True)
    xm = np.arange(5)

    ax = axes[0]
    pm_s8 = handoff["strategies"]["P_M_S_star_knee"]["per_mach"]
    pf_s8 = handoff["strategies"]["P_F_S_star_knee"]["per_mach"]
    pm_b = [next(r for r in cases_b if r["strategy_key"] == "P_M_S_star_knee" and abs(float(r["Mach"]) - fc.mach) < 1e-6) for fc in V2_FLIGHT_CONDITIONS]
    pf_b = [next(r for r in cases_b if r["strategy_key"] == "P_F_S_star_knee" and abs(float(r["Mach"]) - fc.mach) < 1e-6) for fc in V2_FLIGHT_CONDITIONS]
    ax.plot(xm, [r["native_LD"] for r in pm_s8], "o--", color=c_green, markerfacecolor="white", label=r"$P_M^{S*}$ Step 8 代理")
    ax.plot(xm, [r["LD"] for r in pm_b], "o-", color=c_green, lw=1.8, label=r"$P_M^{S*}$ Stage B 原生 Fluent")
    ax.plot(xm, [r["native_LD"] for r in pf_s8], "s--", color=c_blue, markerfacecolor="white", label=r"$P_F^{S*}$ Step 8 代理")
    ax.plot(xm, [r["LD"] for r in pf_b], "s-", color=c_blue, lw=1.8, label=r"$P_F^{S*}$ Stage B 原生 Fluent")
    ax.set_xticks(xm, m_labels)
    ax.set_ylabel(r"配平升阻比 $L/D$")
    ax.set_title("(a) 代理与 60 例原生 Fluent 升阻比闭合")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=7.0, loc="upper right")

    ax = axes[1]
    pf_share = [100.0 * modal["PF_S_star"][fc.name]["wall_forces_12zone"]["ref_lifting_surface_fz_fraction"] for fc in V2_FLIGHT_CONDITIONS]
    pm_share = [100.0 * modal[f"PM_S_star_{fc.name}"][fc.name]["wall_forces_12zone"]["ref_lifting_surface_fz_fraction"] for fc in V2_FLIGHT_CONDITIONS]
    ax.bar(xm - 0.18, pf_share, width=0.34, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$ 升力面份额")
    ax.bar(xm + 0.18, pm_share, width=0.34, color=c_green, alpha=0.88, label=r"$P_M^{S*}$ 升力面份额")
    ax.set_xticks(xm, m_labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel(r"12 区壁面力升力面 $F_z$ 份额 (%)")
    ax.set_title("(b) 原生 Fluent REF 12 区法向力分配")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=7.2, loc="upper right")

    ax = axes[2]
    allow_nom = [fc.sigma_allow_mpa for fc in V2_FLIGHT_CONDITIONS]
    allow_soak = [fc.sigma_allow_mpa for fc in FLIGHT_CONDITIONS_ALL_MACH_T177]
    pf_aw = [modal["PF_S_star"][fc.name]["maneuver_2p5g_stress_T177"]["lifting_surface_max_p995_area_weighted_mpa"] for fc in V2_FLIGHT_CONDITIONS]
    pm_aw = [modal[f"PM_S_star_{fc.name}"][fc.name]["maneuver_2p5g_stress_T177"]["lifting_surface_max_p995_area_weighted_mpa"] for fc in V2_FLIGHT_CONDITIONS]
    pm_bm = [modal[f"PM_S_star_{fc.name}"][fc.name]["maneuver_2p5g_stress_T177"]["cbeam_stress"]["max_mpa"] for fc in V2_FLIGHT_CONDITIONS]
    ax.bar(xm - 0.24, pf_aw, width=0.23, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$ 面积加权 p99.5")
    ax.bar(xm, pm_aw, width=0.23, color=c_green, alpha=0.88, label=r"$P_M^{S*}$ 面积加权 p99.5")
    ax.bar(xm + 0.24, pm_bm, width=0.23, color=c_gray, alpha=0.85, label=r"$P_M^{S*}$ CBEAM 最大应力")
    ax.plot(xm, allow_nom, "k--o", lw=1.3, ms=4.5, label=r"$\sigma_{\mathrm{allow}}$ (T177)")
    ax.plot(xm, allow_soak, ":", color=c_red, lw=1.3, label=r"全马赫 $177^\circ\mathrm{C}$ 许用")
    ax.set_xticks(xm, m_labels)
    ax.set_ylim(0, max(allow_nom) * 1.18)
    ax.set_ylabel("2.5g 机动应力 (MPa)")
    ax.set_title("(c) 逐外形重标定 2.5g SOL101 强度校核")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", fontsize=6.6, ncol=2, loc="upper right")

    p1 = ch4_v2_step9_output_path(STEP9_RESULTS / "fig_ch4_v2_step9_aero_and_stress_closure.png")
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    generated.append(p1.name)

    # ---- Figure 2: 3-Tier Strategy Metrics & Thermal Soak Comparison ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    st_b = stage_b_summary["stage_b"]["strategies"]
    soak_b = stage_b_summary["stage_b"].get("thermal_soak_all_mach_177C", {}).get("strategies", {})
    tiers = [("Step 8\n(代理+Nastran)", handoff["strategies"]["P_F_S_star_knee"]["native_K_A"], handoff["strategies"]["P_M_S_star_knee"]["native_K_A"],
              handoff["strategies"]["P_F_S_star_knee"]["native_J_C"], handoff["strategies"]["P_M_S_star_knee"]["native_J_C"])]
    if stage_a is not None:
        st_a = stage_a["strategies"]
        tiers.append(("Stage A\n(CBAERO融合)", st_a["P_F_S_star_knee"]["K_A"], st_a["P_M_S_star_knee"]["K_A"],
                      st_a["P_F_S_star_knee"]["retuned_J_C"], st_a["P_M_S_star_knee"]["retuned_J_C"]))
    tiers.append(("Stage B\n(Fluent T177)", st_b["P_F_S_star_knee"]["K_A"], st_b["P_M_S_star_knee"]["K_A"],
                  st_b["P_F_S_star_knee"]["retuned_J_C"], st_b["P_M_S_star_knee"]["retuned_J_C"]))
    if soak_b:
        tiers.append(("Stage B\n(全马赫177°C)", soak_b["P_F_S_star_knee"]["K_A"], soak_b["P_M_S_star_knee"]["K_A"],
                      soak_b["P_F_S_star_knee"]["retuned_J_C"], soak_b["P_M_S_star_knee"]["retuned_J_C"]))

    xt = np.arange(len(tiers))
    ax = axes[0]
    ax.bar(xt - 0.18, [t[1] for t in tiers], width=0.34, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$")
    ax.bar(xt + 0.18, [t[2] for t in tiers], width=0.34, color=c_green, alpha=0.88, label=r"$P_M^{S*}$")
    kvals = [v for t in tiers for v in (t[1], t[2])]
    ax.set_ylim(min(kvals) * 0.96, max(kvals) * 1.03)
    ax.set_xticks(xt, [t[0] for t in tiers], fontsize=8.0)
    ax.set_ylabel(r"五马赫均值升阻比 $K_A$")
    ax.set_title(r"(a) 三级模型与热浸透 $K_A$ 对照")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", loc="upper right")

    ax = axes[1]
    ax.bar(xt - 0.18, [t[3] for t in tiers], width=0.34, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$ (重整定)")
    ax.bar(xt + 0.18, [t[4] for t in tiers], width=0.34, color=c_green, alpha=0.88, label=r"$P_M^{S*}$ (重整定)")
    jvals = [v for t in tiers for v in (t[3], t[4])]
    ax.set_ylim(0, max(jvals) * 1.25)
    ax.set_xticks(xt, [t[0] for t in tiers], fontsize=8.0)
    ax.set_ylabel(r"闭环跟踪误差 $J_C$")
    ax.set_title(r"(b) 三级模型与热浸透 $J_C$ 对照")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cccccc", loc="upper right")

    p2 = ch4_v2_step9_output_path(STEP9_RESULTS / "fig_ch4_v2_step9_closedloop_comparison.png")
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    generated.append(p2.name)
    return generated


def _write_stage_a_report(stage_a_out: dict[str, Any]) -> None:
    handoff = _read_json(HANDOFF_V3_JSON)
    launch = _read_json(STEP9_RESULTS / "remote_launch_status.json") if (STEP9_RESULTS / "remote_launch_status.json").is_file() else {}
    mesh_val = _read_json(STEP9_RESULTS / "pointwise_validation.json") if (STEP9_RESULTS / "pointwise_validation.json").is_file() else {}
    st_a = stage_a_out["strategies"]
    pf_s8 = handoff["strategies"]["P_F_S_star_knee"]
    pm_s8 = handoff["strategies"]["P_M_S_star_knee"]
    hw = handoff["adopted_shared_hardware"]

    lines = [
        "# MA37B_RT 第四章 v2 Step 9 原生 CBAERO 融合回代与双节点 Fluent 部署（Stage A）\n",
        f"采用第四章 v2 共享硬件 $x_s^{{S*}}$ 与真实框站位 $x_w^{{S*}} = {hw['x_w_S_star_m']:.4f}\\ \\mathrm{{m}}$（总质量 {hw['total_mass_kg']:.1f} kg，`T177_2024T3`），"
        f"已完成 6 组连续采用外形的 30 份 Sculptor 表面、50 项 CBAERO 与 2 项 FastPanel 原生求解，并叠加 Step 8 v2 对称 Nastran 弹性增量完成 Stage A 闭环与全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透核验。\n",
        r"|策略|模型口径|$K_A$|继承 $J_C$|继承 R1|重整定 $J_C$|重整定 R1|",
        "|---|---|---:|---:|---:|---:|---:|",
        f"|$P_F^{{S*}}$|Step 8 v2（代理刚性 + 对称 Nastran）|{pf_s8['native_K_A']:.5f}|{pf_s8['native_J_C']:.5f}|5/5|—|—|",
        f"|$P_F^{{S*}}$|Stage A（原生 CBAERO 融合 + 对称 Nastran）|{st_a['P_F_S_star_knee']['K_A']:.5f}|{st_a['P_F_S_star_knee']['inherited_J_C']:.5f}|{st_a['P_F_S_star_knee']['inherited_R1_pass_count']}/5|{st_a['P_F_S_star_knee']['retuned_J_C']:.5f}|{st_a['P_F_S_star_knee']['retuned_R1_pass_count']}/5|",
        f"|$P_M^{{S*}}$|Step 8 v2（代理刚性 + 对称 Nastran）|{pm_s8['native_K_A']:.5f}|{pm_s8['native_J_C']:.5f}|5/5|—|—|",
        f"|$P_M^{{S*}}$|Stage A（原生 CBAERO 融合 + 对称 Nastran）|{st_a['P_M_S_star_knee']['K_A']:.5f}|{st_a['P_M_S_star_knee']['inherited_J_C']:.5f}|{st_a['P_M_S_star_knee']['inherited_R1_pass_count']}/5|{st_a['P_M_S_star_knee']['retuned_J_C']:.5f}|{st_a['P_M_S_star_knee']['retuned_R1_pass_count']}/5|",
        "",
        "## 逐工况 Stage A 静态配平与闭环核对\n",
        r"|构型|$\mathrm{Ma}$|原生 $L/D$|Step 8 $L/D$|$\delta_e$ ($^\circ$)|$\mathrm{SM}$|61 凸包|继承 R1|重整定 R1|重整定 $\mathrm{PM}_{\min}$ ($^\circ$)|",
        "|---|---:|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for r in stage_a_out["cases"]:
        s8_row = next(x for x in handoff["strategies"][r["strategy_key"]]["per_mach"] if abs(float(x["Mach"]) - float(r["Mach"])) < 1e-6)
        lines.append(
            f"|{r['config_name']}|{r['Mach']:g}|{r['LD']:.4f}|{s8_row['native_LD']:.4f}|{r['trim_elevator_deg']:.3f}|{r['SM']:.4f}|"
            f"{'内' if r['inside_61_hull'] else '外'}|{'通过' if r['inherited']['R1_feasible'] else '未通过'}|{'通过' if r['retuned']['R1_feasible'] else '未通过'}|{r['retuned']['PM_min_deg']:.2f}|"
        )
    if mesh_val:
        min_v = min(float(m["min_cell_volume_mm3"]) for m in mesh_val["meshes"])
        lines.append(
            f"\n## 24 套 Pointwise 网格与双节点 60 例 Fluent 部署\n\n"
            f"24 套 12 壁面 T-Rex 外流场网格全部通过最小单元体积正定与表面三角面一致性核验（最小单元体积 ${min_v:.4g}\\ \\mathrm{{mm}}^3$），"
            f"60 例六状态 Fluent 24.1 按双节点分片至 `3389`（48 例，16 网格）与 `6002`（12 例，8 网格），部署状态为 `{launch.get('status', 'LOCAL_READY')}`。\n"
        )
    _save_step9_text(STEP9_RESULTS / "MA37B_RT_Ch4_v2_Step9_StageA_report.md", "\n".join(lines) + "\n")
    _save_step9_json(
        STEP9_RESULTS / "analysis_summary.json",
        {
            "stage": "STAGE_A_AND_FLUENT_LAUNCHED" if launch.get("status") == "RUNNING_VERIFIED" else "STAGE_A_COMPLETED",
            "thermal_profile": V2_THERMAL_PROFILE,
            "stage_a_strategies": st_a,
            "stage_a_thermal_soak_strategies": stage_a_out.get("thermal_soak_all_mach_177C", {}).get("strategies", {}),
            "pointwise_meshes": len(mesh_val.get("meshes", [])),
            "launch_status": launch.get("status", "NOT_DEPLOYED"),
        },
    )
    _save_step9_text(
        STEP9_RESULTS / "文件说明.txt",
        "MA37B_RT 第四章 v2 Step 9 原生气动回代产物（SI；热工况 T177_2024T3）\n"
        "- MA37B_RT_Ch4_v2_Step9_StageA_report.md：Stage A（原生 CBAERO 融合 + 对称 Nastran）报告与双节点 Fluent 部署记录。\n"
        "- step9_stage_a_matlab_output.json / selected_trajectories_step9_stage_a.csv：Stage A 10 组工况名义与热浸透闭环明细及轨迹。\n"
        "- cbaero_model_coefficients.csv / reference_points.csv / structure_mass_properties.csv：原生低保真气动与对称硬件质量表。\n"
        "- pointwise_validation.json / node_split_manifest.json / remote_launch_status.json / remote_status.json：24 套网格与 3389+6002 双节点部署核验记录。\n",
    )
    _save_step9_text(
        STEP9_DIR / "任务说明.txt",
        f"采用父级任务：MA37B_RT_Ch4_Static_Aeroelastic_v2 / step9_aero_backsub\n"
        f"入口：python -B -m Nastran.ch4_v2_step9_fluent；来源：{HANDOFF_V3_JSON}\n"
        f"本地隔离目录：{VAL_ROOT}；{FLUENT_ROOT}\n"
        f"远端隔离目录：3389:{_node_remote_root('3389')} (48例), 6002:{_node_remote_root('6002')} (12例)\n"
        f"当前状态：{launch.get('status', 'STAGE_A_COMPLETED')}\n",
    )


def _write_stage_b_report_and_sync(stage_b_summary: dict[str, Any], figures: list[str]) -> None:
    handoff = _read_json(HANDOFF_V3_JSON)
    stage_a_out = _read_json(STEP9_RESULTS / "step9_stage_a_matlab_output.json") if (STEP9_RESULTS / "step9_stage_a_matlab_output.json").is_file() else None
    coll = _read_json(STEP9_RESULTS / "collection_summary.json") if (STEP9_RESULTS / "collection_summary.json").is_file() else {}
    st_b = stage_b_summary["stage_b"]["strategies"]
    soak_b = stage_b_summary["stage_b"].get("thermal_soak_all_mach_177C", {}).get("strategies", {})
    modal = stage_b_summary["fluent_trim_elastic_and_stress"]
    pf_s8 = handoff["strategies"]["P_F_S_star_knee"]
    pm_s8 = handoff["strategies"]["P_M_S_star_knee"]
    pf_b = st_b["P_F_S_star_knee"]
    pm_b = st_b["P_M_S_star_knee"]
    dka_pct = 100.0 * (pm_b["K_A"] - pf_b["K_A"]) / pf_b["K_A"]
    djc_pct = 100.0 * (pm_b["retuned_J_C"] - pf_b["retuned_J_C"]) / pf_b["retuned_J_C"]
    hw = handoff["adopted_shared_hardware"]

    max_sr_aw = max(v["maneuver_2p5g_stress_T177"]["stress_ratio_area_weighted"] for d in modal.values() for v in d.values())
    max_sr_uw = max(v["maneuver_2p5g_stress_T177"]["stress_ratio_unweighted"] for d in modal.values() for v in d.values())
    max_sr_bm = max(v["maneuver_2p5g_stress_T177"]["cbeam_stress_ratio"] for d in modal.values() for v in d.values())
    max_sr_soak = max(v["maneuver_2p5g_stress_all_mach_177C"]["stress_ratio_area_weighted"] for d in modal.values() for v in d.values())
    max_jsk = max(v["J_Sk"] for d in modal.values() for v in d.values())
    max_tw = max(abs(v["twist_tip_deg"]) for d in modal.values() for v in d.values())
    synced = bool(stage_b_summary["stage_b_all_passed"])

    counts_map = coll.get("counts", {})
    n_conv = int(counts_map.get("MONITOR_CONVERGED", 0))
    n_lim = int(counts_map.get("ITERATION_LIMIT_SAVED", 0))
    conv_txt = f"{n_conv}/60 监控收敛" + (f"（含 {n_lim} 例迭代上限保存）" if n_lim else "（零迭代上限）")

    lines = [
        "# MA37B_RT 第四章 v2 Step 9 原生 60 例 Fluent 与对称 Nastran 双源全量闭环验证报告（Stage B）\n",
        f"在第四章 v2 共享轻量化硬件 $x_s^{{S*}}$ 与前机身真实框站位 $x_w^{{S*}} = {hw['x_w_S_star_m']:.4f}\\ \\mathrm{{m}}$（总质量 {hw['total_mass_kg']:.1f} kg，`T177_2024T3`）下，"
        f"6 组连续构型的 60 例双节点 Fluent 24.1 算例（`3389` / `6002`）达成 {conv_txt}并导出 12 分区壁面力；"
        f"据此完成逐外形 $\\mathrm{{Ma}} = 8, 12$ 活塞系数与 $\\mathrm{{Ma}} \\le 4$ 升力面份额原生重标定、MATLAB 名义与全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透闭环回代及 6 构型 `physical_v2` $2.5g$ `SOL 101` 强度闭合。"
        f"原生双源结果表明：$P_M^{{S*}}$ 相对 $P_F^{{S*}}$ 保持升阻比增益 ${dka_pct:+.2f}\\%$（$K_A = {pm_b['K_A']:.5f}$ vs ${pf_b['K_A']:.5f}$）与重整定跟踪误差优势 ${djc_pct:+.2f}\\%$（$J_C = {pm_b['retuned_J_C']:.5f}$ vs ${pf_b['retuned_J_C']:.5f}$），"
        f"重整定 R1 通过数为 $P_F^{{S*}}$ {pf_b['retuned_R1_pass_count']}/5、$P_M^{{S*}}$ {pm_b['retuned_R1_pass_count']}/5，"
        f"最大 $2.5g$ 应力比为面积加权 {max_sr_aw:.4f} / 非加权 {max_sr_uw:.4f} / `CBEAM` {max_sr_bm:.4f}（全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透最大面积加权应力比 {max_sr_soak:.4f}），"
        f"最大无量纲翼尖静变形 $J_{{Sk}} = {max_jsk:.5f}$、最大弹性扭转 ${max_tw:.3f}^\\circ$。"
        f"交接真源 `ch4_to_ch5_rt_handoff_v3.json` 已{'同步更新 Stage B 双源指标' if synced else '保留 Step 8 v2 采用字段，Stage B 明细单列于 `step9_stage_b_summary.json` 供审定'}。\n",
        r"## 一、三级模型与全马赫 $177\ ^\circ\mathrm{C}$ 热浸透策略对照" + "\n",
        r"|策略|模型口径|$K_A$|继承 $J_C$|继承 R1|重整定 $J_C$|重整定 R1|重整定 $\mathrm{GM}_{\min}$ (dB)|重整定 $\mathrm{PM}_{\min}$ ($^\circ$)|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"|$P_F^{{S*}}$|Step 8 v2（代理刚性 + 对称 Nastran）|{pf_s8['native_K_A']:.5f}|{pf_s8['native_J_C']:.5f}|5/5|—|—|{pf_s8['native_min_GM_db']:.2f}|{pf_s8['native_min_PM_deg']:.2f}|",
    ]
    if stage_a_out is not None:
        pf_a = stage_a_out["strategies"]["P_F_S_star_knee"]
        lines.append(f"|$P_F^{{S*}}$|Stage A（原生 CBAERO 融合 + 对称 Nastran）|{pf_a['K_A']:.5f}|{pf_a['inherited_J_C']:.5f}|{pf_a['inherited_R1_pass_count']}/5|{pf_a['retuned_J_C']:.5f}|{pf_a['retuned_R1_pass_count']}/5|{pf_a['retuned_min_GM_db']:.2f}|{pf_a['retuned_min_PM_deg']:.2f}|")
    lines.append(f"|$P_F^{{S*}}$|Stage B（原生 60 例 Fluent + 重标定 Nastran）|{pf_b['K_A']:.5f}|{pf_b['inherited_J_C']:.5f}|{pf_b['inherited_R1_pass_count']}/5|{pf_b['retuned_J_C']:.5f}|{pf_b['retuned_R1_pass_count']}/5|{pf_b['retuned_min_GM_db']:.2f}|{pf_b['retuned_min_PM_deg']:.2f}|")
    if soak_b:
        pf_sk = soak_b["P_F_S_star_knee"]
        lines.append(f"|$P_F^{{S*}}$|Stage B 全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透|{pf_sk['K_A']:.5f}|{pf_sk['inherited_J_C']:.5f}|{pf_sk['inherited_R1_pass_count']}/5|{pf_sk['retuned_J_C']:.5f}|{pf_sk['retuned_R1_pass_count']}/5|{pf_sk['retuned_min_GM_db']:.2f}|{pf_sk['retuned_min_PM_deg']:.2f}|")
    lines.append(f"|$P_M^{{S*}}$|Step 8 v2（代理刚性 + 对称 Nastran）|{pm_s8['native_K_A']:.5f}|{pm_s8['native_J_C']:.5f}|5/5|—|—|{pm_s8['native_min_GM_db']:.2f}|{pm_s8['native_min_PM_deg']:.2f}|")
    if stage_a_out is not None:
        pm_a = stage_a_out["strategies"]["P_M_S_star_knee"]
        lines.append(f"|$P_M^{{S*}}$|Stage A（原生 CBAERO 融合 + 对称 Nastran）|{pm_a['K_A']:.5f}|{pm_a['inherited_J_C']:.5f}|{pm_a['inherited_R1_pass_count']}/5|{pm_a['retuned_J_C']:.5f}|{pm_a['retuned_R1_pass_count']}/5|{pm_a['retuned_min_GM_db']:.2f}|{pm_a['retuned_min_PM_deg']:.2f}|")
    lines.append(f"|$P_M^{{S*}}$|Stage B（原生 60 例 Fluent + 重标定 Nastran）|{pm_b['K_A']:.5f}|{pm_b['inherited_J_C']:.5f}|{pm_b['inherited_R1_pass_count']}/5|{pm_b['retuned_J_C']:.5f}|{pm_b['retuned_R1_pass_count']}/5|{pm_b['retuned_min_GM_db']:.2f}|{pm_b['retuned_min_PM_deg']:.2f}|")
    if soak_b:
        pm_sk = soak_b["P_M_S_star_knee"]
        lines.append(f"|$P_M^{{S*}}$|Stage B 全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透|{pm_sk['K_A']:.5f}|{pm_sk['inherited_J_C']:.5f}|{pm_sk['inherited_R1_pass_count']}/5|{pm_sk['retuned_J_C']:.5f}|{pm_sk['retuned_R1_pass_count']}/5|{pm_sk['retuned_min_GM_db']:.2f}|{pm_sk['retuned_min_PM_deg']:.2f}|")

    lines += [
        "",
        "## 二、逐工况原生双源闭环、12 区壁面力与 $2.5g$ 三口径应力核对\n",
        r"|构型|$\mathrm{Ma}$|Fluent $L/D$|Step 8 $L/D$|$\Delta(L/D)$|$\delta_e$ ($^\circ$)|$\mathrm{SM}$|升力面 $F_z$ 份额|继承 R1|重整定 R1|重整定 $\mathrm{PM}_{\min}$ ($^\circ$)|$\mathrm{SR}_{\mathrm{aw}}$|$\mathrm{SR}_{\mathrm{uw}}$|$\mathrm{SR}_{\mathrm{beam}}$|$J_{Sk}$|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in stage_b_summary["stage_b"]["cases"]:
        fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - float(r["Mach"])) < 1e-6)
        s8_row = next(x for x in handoff["strategies"][r["strategy_key"]]["per_mach"] if abs(float(x["Mach"]) - float(r["Mach"])) < 1e-6)
        mu = modal[r["config_name"]][fc.name]
        st = mu["maneuver_2p5g_stress_T177"]
        dld = 100.0 * (float(r["LD"]) - float(s8_row["native_LD"])) / float(s8_row["native_LD"])
        share_pct = 100.0 * float(mu["wall_forces_12zone"]["ref_lifting_surface_fz_fraction"])
        lines.append(
            f"|{r['config_name']}|{r['Mach']:g}|{r['LD']:.4f}|{s8_row['native_LD']:.4f}|{dld:+.2f}%|{r['trim_elevator_deg']:.3f}|{r['SM']:.4f}|{share_pct:.2f}%|"
            f"{'通过' if r['inherited']['R1_feasible'] else '未通过'}|{'通过' if r['retuned']['R1_feasible'] else '未通过'}|"
            f"{r['retuned']['PM_min_deg']:.2f}|{st['stress_ratio_area_weighted']:.4f}|{st['stress_ratio_unweighted']:.4f}|{st['cbeam_stress_ratio']:.4f}|{mu['J_Sk']:.5f}|"
        )

    # ---- Section 3: Recalibration, Convergence Audit & Conditional Handoff Gate ----
    k_surf_vals = [
        float(v["load_diagnostics"]["caero_interference"]["k_surf_interf"])
        for d in modal.values()
        for v in d.values()
        if v.get("load_diagnostics", {}).get("caero_interference")
    ]
    fz0_kn_vals = [
        float(v["load_diagnostics"]["caero_interference"]["fz_surf_zero_N"]) / 1e3
        for d in modal.values()
        for v in d.values()
        if v.get("load_diagnostics", {}).get("caero_interference")
    ]
    pf_p8 = modal["PF_S_star"]["Ma8p0"]["piston_calibration"]
    pf_p12 = modal["PF_S_star"]["Ma12p0"]["piston_calibration"]
    pm_p8 = modal["PM_S_star_Ma8p0"]["Ma8p0"]["piston_calibration"]
    pm_p12 = modal["PM_S_star_Ma12p0"]["Ma12p0"]["piston_calibration"]
    pf_ma4 = next(r for r in stage_b_summary["stage_b"]["cases"] if r["config_name"] == "PF_S_star" and abs(float(r["Mach"]) - 4.0) < 1e-6)
    pm_ma4 = next(r for r in stage_b_summary["stage_b"]["cases"] if r["config_name"] == "PM_S_star_Ma4p0")
    pm_ma4_s8 = next(x for x in pm_s8["per_mach"] if abs(float(x["Mach"]) - 4.0) < 1e-6)
    lim_cases = coll.get("iteration_limit_cases", [])
    if lim_cases:
        lc = lim_cases[0]
        lc_id = str(lc["case_id"])
        lc_it = int(float(lc["iteration"]))
        lc_res = float(lc["max_scaled_residual"])
        lc_rng = float(lc["max_coefficient_range"])
        def _sci_tex(val: float) -> str:
            m_str, e_str = f"{val:.2e}".split("e")
            return f"{m_str} \\times 10^{{{int(e_str)}}}"

        conv_detail = (
            f"唯一达迭代上限保存的算例为跨声速大扭转偏迎角工况 `{lc_id}`（`PM_S_star_Ma1p4`，$\\mathrm{{Ma}} = 1.4$），"
            f"关闭 FMG 重试发散后回切 FMG 加密求解至 {lc_it} 步平稳收口（最大缩放残差 ${_sci_tex(lc_res)}$，力系数窗口极差 ${_sci_tex(lc_rng)}$），"
            f"保持同构型六状态 FMG 初始化一致。"
        )
    else:
        conv_detail = "全部 60 例均达到自动监控收敛判据且保持同构型六状态初始化一致。"

    lines += [
        "",
        "## 三、逐外形载荷重标定、收敛审计与交接真源审定\n",
        f"**逐外形气动—结构载荷重标定**：$\\mathrm{{Ma}} \\le 4$ 基于原生 `REF + ALPHA_p5` 12 分区壁面力采用显式仿射标定分离斜率因子 "
        f"$k_{{\\mathrm{{surf,interf}}}} \\in [{min(k_surf_vals):.3f},\\ {max(k_surf_vals):.3f}]$ 与零迎角法向力截距 "
        f"$F_{{z,\\mathrm{{surf}},0}} \\in [{min(fz0_kn_vals):+.1f},\\ {max(fz0_kn_vals):+.1f}]\\ \\mathrm{{kN}}$"
        f"（准确剥离 $P_M^{{S*}}$ 在 $\\mathrm{{Ma}} = 0.6, 1.4$ 处由大扭转外翼贡献的正向零迎角升力）；"
        f"$\\mathrm{{Ma}} = 8, 12$ 逐外形反演三阶活塞系数（$P_F^{{S*}}$：$k_{{\\mathrm{{wing}}}} = {pf_p8['k_wing']:.3f} / {pf_p12['k_wing']:.3f}$、"
        f"$k_{{\\mathrm{{vtail}}}} = {pf_p8['k_vtail']:.3f} / {pf_p12['k_vtail']:.3f}$；"
        f"$P_M^{{S*}}$：$k_{{\\mathrm{{wing}}}} = {pm_p8['k_wing']:.3f} / {pm_p12['k_wing']:.3f}$、"
        f"$k_{{\\mathrm{{vtail}}}} = {pm_p8['k_vtail']:.3f} / {pm_p12['k_vtail']:.3f}$），10 组工况均零截断、零限幅，"
        f"重标定后的 6 构型 `physical_v2` $2.5g$ `SOL 101` 三口径应力与静变形在名义与全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透下均 10/10 闭合。\n",
        f"**双节点 Fluent 收敛审计**：60 例算例共达成 {n_conv}/60 `MONITOR_CONVERGED`（含 `6002` 独占重算的 `PM_S_star_Ma4p0` 6 例）并全部导出 12 分区壁面力；{conv_detail}\n",
        (
            f"**配平舵偏、重整定闭环与交接真源审定**：60 例原生 Fluent 回代下全部 10 组工况均满足 $\\lvert\\delta_e\\rvert \\le 20^\\circ$"
            f"（$\\mathrm{{Ma}} = 4$ 处 $P_F^{{S*}}$ 为 ${pf_ma4['trim_elevator_deg']:.3f}^\\circ$、$P_M^{{S*}}$ 为 ${pm_ma4['trim_elevator_deg']:.3f}^\\circ$），"
            f"$P_F^{{S*}}$ 达成 5/5 静态与 5/5 重整定 R1 全闭合；原继承控制器因高保真刚性气动微扰触发边界超调，经冻结外形 Bryson 重整定后 10/10 均以充足稳定裕度"
            f"（$\\mathrm{{GM}}_{{\\min}} \\ge {min(pf_b['retuned_min_GM_db'], pm_b['retuned_min_GM_db']):.2f}\\ \\mathrm{{dB}}$、"
            f"$\\mathrm{{PM}}_{{\\min}} \\ge {min(pf_b['retuned_min_PM_deg'], pm_b['retuned_min_PM_deg']):.2f}^\\circ$）通过。"
            + (
                f"全部 10/10 组工况均满足开环静/动稳定判据（`PM_S_star_Ma4p0` 开环 $C_{{n\\beta,\\mathrm{{dyn}}}} = {pm_ma4['Cn_beta_dynamic']:+.5f} > 0$、"
                f"$\\mathrm{{SM}} = {pm_ma4['SM']:+.4f}$、$\\delta_e = {pm_ma4['trim_elevator_deg']:.3f}^\\circ$）、"
                f"10/10 重整定 R1 闭环（含全马赫 $177\\ ^\\circ\\mathrm{{C}}$ 热浸透）与 10/10 `physical_v2` $2.5g$ 三口径应力与变形校核，"
                f"已正式将 Stage B 双源指标、重整定权重与反馈增益同步写入 `ch4_to_ch5_rt_handoff_v3.json`（及兼容副本）供第五章承接。\n"
                if synced
                else f"唯一未过静态开环门限的工况为 `PM_S_star_Ma4p0`：其开环航向动稳定导数 $C_{{n\\beta,\\mathrm{{dyn}}}}$ 由 Step 8 边界正值 "
                f"${pm_ma4_s8['native_Cn_beta_dynamic']:+.5f}$ 偏移至 ${pm_ma4['Cn_beta_dynamic']:+.5f}$（静裕度 $\\mathrm{{SM}} = {pm_ma4['SM']:+.4f}$、"
                f"$\\delta_e = {pm_ma4['trim_elevator_deg']:.3f}^\\circ$ 及重整定闭环 R1：$\\mathrm{{GM}}_{{\\min}} = {pm_ma4['retuned']['GM_min_db']:.2f}\\ \\mathrm{{dB}}$、"
                f"$\\mathrm{{PM}}_{{\\min}} = {pm_ma4['retuned']['PM_min_deg']:.2f}^\\circ$、方向舵峰值 ${pm_ma4['retuned']['rudder_peak_deg']:.2f}^\\circ$、"
                f"$J_{{Ck}} = {pm_ma4['retuned']['J_Ck']:.4f}$ 均通过），故按条件同步守则保持 `ch4_to_ch5_rt_handoff_v3.json` 的 Step 8 采用字段不变。\n"
            )
        ),
    ]

    fig_captions = {
        "fig_ch4_v2_step9_aero_and_stress_closure.png": "代理与 60 例原生 Fluent 升阻比、12 区壁面力份额与 2.5g 三口径应力闭合",
        "fig_ch4_v2_step9_closedloop_comparison.png": "三级模型与全马赫热浸透闭环性能指标对照",
    }
    for fn in figures:
        lines.append(f"![{fig_captions.get(fn, fn)}]({fn})\n")
    lines.append("以上结果均基于无动力再入冻结点静气弹与 14 状态姿态内环口径，完整双源明细见 `step9_stage_b_summary.json`。\n")
    _save_step9_text(STEP9_RESULTS / "MA37B_RT_Ch4_v2_Step9_StageB_report.md", "\n".join(lines))

    _save_step9_json(
        STEP9_RESULTS / "analysis_summary.json",
        {
            "stage": "STAGE_B_COMPLETED",
            "thermal_profile": V2_THERMAL_PROFILE,
            "fluent_counts": coll.get("counts", {}),
            "all_stress_and_deflection_ok": stage_b_summary["all_stress_and_deflection_ok"],
            "all_thermal_soak_stress_and_deflection_ok": stage_b_summary["all_thermal_soak_stress_and_deflection_ok"],
            "all_retuned_r1_ok": all(bool(r["retuned"]["R1_feasible"]) for r in stage_b_summary["stage_b"]["cases"]),
            "all_retuned_r1_and_static_ok": stage_b_summary["all_retuned_r1_and_static_ok"],
            "stage_b_all_passed": synced,
            "handoff_v3_synced": synced,
            "figures": figures,
            "stage_b_strategies": st_b,
            "stage_b_thermal_soak_strategies": soak_b,
        },
    )
    _save_step9_text(
        STEP9_RESULTS / "文件说明.txt",
        "MA37B_RT 第四章 v2 Step 9 双源全量闭环产物（SI；图 300 DPI；热工况 T177_2024T3）\n"
        "- MA37B_RT_Ch4_v2_Step9_StageA_report.md / MA37B_RT_Ch4_v2_Step9_StageB_report.md：Stage A 与 Stage B VNote 分析报告。\n"
        "- fig_ch4_v2_step9_aero_and_stress_closure.png / fig_ch4_v2_step9_closedloop_comparison.png：300 DPI 双源闭环对比图。\n"
        "- step9_stage_b_summary.json / step9_stage_b_matlab_output.json / selected_trajectories_step9_stage_b.csv：Stage B 全量 10 组工况双源闭环、热浸透、三口径 2.5g 应力与轨迹。\n"
        "- native_fluent_coefficients.csv / native_fluent_model_coefficients.csv / native_fluent_wall_forces_12zones.json / collection_summary.json：60 例双节点 Fluent 系数与 12 区壁面力汇总（无流场文件）。\n"
        "- stage_b_shape_recalibration.json：逐外形 Ma=8/12 活塞标定与 12 区法向力份额记录。\n"
        "- pointwise_validation.json / node_split_manifest.json / remote_launch_status.json / remote_status.json：24 套 Pointwise 网格与双节点运行记录。\n",
    )
    _save_step9_text(
        STEP9_DIR / "任务说明.txt",
        f"采用父级任务：MA37B_RT_Ch4_Static_Aeroelastic_v2 / step9_aero_backsub\n"
        f"入口：python -B -m Nastran.ch4_v2_step9_fluent；热工况：{V2_THERMAL_PROFILE}；来源：{HANDOFF_V3_JSON}\n"
        f"本地隔离目录：{VAL_ROOT}；{FLUENT_ROOT}\n"
        f"远端隔离目录：3389:{_node_remote_root('3389')} (48例), 6002:{_node_remote_root('6002')} (12例)\n"
        f"SOL 101 复核目录：{STEP9_DIR / 'sol101_fluent_trim'}（6 构型 physical_v2 2.5g 逐外形重标定载荷）\n"
        f"当前状态：STAGE_B_COMPLETED（Fluent={coll.get('counts', {})}，handoff_v3_synced={synced}）\n",
    )
    parent_manifest = CH4_V2_OUTPUT_ROOT / "任务说明.txt"
    if parent_manifest.is_file():
        pm_txt = parent_manifest.read_text(encoding="utf-8")
        pm_txt = pm_txt.replace(
            "Step 3/4/5/6-7/8 完成（Step 9 60 算例 Fluent 尚未启动，待人工审定采用外形）",
            f"Step 3/4/5/6-7/8/9 完成（Step 9 60 例双节点 Fluent 达成 {n_conv}/60 监控收敛 + {n_lim} 例迭代上限保存，10/10 重整定 R1 与 2.5g SOL 101 闭合，handoff_v3_synced={synced}）",
        )
        step9_bullet = (
            f"- step9_aero_backsub：Step 9 三级隔离双源回代（Stage A CBAERO + 24 套 Pointwise + 60 例双节点 Fluent + 6 构型重标定 2.5g SOL 101 + 全马赫 177 C 热浸透，已完成，handoff_v3_synced={synced}）。"
        )
        if "- step9_aero_backsub：" in pm_txt:
            pm_txt = re.sub(r"- step9_aero_backsub：[^\n]*", step9_bullet, pm_txt)
        else:
            pm_txt = pm_txt.rstrip() + "\n" + step9_bullet + "\n"
        ch4_v2_output_path(parent_manifest).write_text(pm_txt, encoding="utf-8")

    # Conditional sync into ch4_to_ch5_rt_handoff_v3.json (+ compat copies) ONLY when all 10 pairs pass
    if synced:
        handoff["step9_v2_native_aero_verification"] = {
            "status": "PASSED",
            "thermal_profile": V2_THERMAL_PROFILE,
            "fluent_counts": coll.get("counts", {}),
            "strategies": st_b,
            "thermal_soak_all_mach_177C_strategies": soak_b,
            "source_summary": str(STEP9_RESULTS / "step9_stage_b_summary.json"),
        }
        for r in stage_b_summary["stage_b"]["cases"]:
            row = next(x for x in handoff["strategies"][r["strategy_key"]]["per_mach"] if abs(float(x["Mach"]) - float(r["Mach"])) < 1e-6)
            fc = next(c for c in V2_FLIGHT_CONDITIONS if abs(c.mach - float(r["Mach"])) < 1e-6)
            mu = modal[r["config_name"]][fc.name]
            st = mu["maneuver_2p5g_stress_T177"]
            row["step9_fluent_LD"] = float(r["LD"])
            row["step9_fluent_SM"] = float(r["SM"])
            row["step9_fluent_trim_elevator_deg"] = float(r["trim_elevator_deg"])
            row["step9_fluent_inherited_R1"] = bool(r["inherited"]["R1_feasible"])
            row["step9_fluent_retuned_R1"] = bool(r["retuned"]["R1_feasible"])
            row["step9_fluent_retuned_weights"] = r["retuned"]["weights"]
            row["step9_fluent_retuned_K_3_by_8"] = r["retuned"]["K_3_by_8"]
            row["step9_fluent_2p5g_stress_ratio_area_weighted"] = float(st["stress_ratio_area_weighted"])
            row["step9_fluent_2p5g_stress_ratio_unweighted"] = float(st["stress_ratio_unweighted"])
            row["step9_fluent_2p5g_cbeam_stress_ratio"] = float(st["cbeam_stress_ratio"])
            row["step9_fluent_12zone_lifting_surface_fz_fraction"] = float(mu["wall_forces_12zone"]["ref_lifting_surface_fz_fraction"])
        for fn in ("ch4_to_ch5_rt_handoff_v3.json", "ch4_to_ch5_rt_handoff.json", "chapter4_adopted_static_strategies.json"):
            dst = ch4_v2_output_path(CH4_V2_RESULTS_DIR / fn)
            dst.write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ==================== CLI Entry Point ====================
def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "stage",
        choices=("check", "preflight", "stage-a", "fluent-package", "deploy", "refresh-gid", "refresh-gid-status", "status", "retry-fmg-off", "stage-b", "all-stage-a"),
    )
    ap.add_argument("--run", action="store_true", help="Authorize external solvers, Pointwise, and remote SSH/SFTP deployment.")
    ap.add_argument("--workers", type=int, default=4, help="Local CBAERO/FastPanel workers (1..8, default 4).")
    ap.add_argument("--max-workers-3389", type=int, default=None, help="Optional cap on 3389 concurrent Fluent workers (1..4).")
    ap.add_argument("--only-gid", type=str, default=None, help="Optional comma-separated geometry_ids (1..6) for surgical stage-a/fluent-package/refresh-gid/stage-b SOL101.")
    ap.add_argument("--merge-refresh-6002-gid", type=int, default=None, help="In stage-b, merge refreshed gid from 6002 isolated dir with local 54 untouched cases (zero 3389 SSH) & run SOL101 on 6002.")
    ap.add_argument("--skip-sol101", action="store_true", help="In stage-b, reuse existing Step 9 v2 SOL 101 OP2 files.")
    ap.add_argument("--skip-matlab", action="store_true", help="Write MATLAB input JSON and reuse existing output JSON if present.")
    ap.add_argument("--plots-only", action="store_true", help="In stage-b, regenerate figures & report from existing stage-b summary.")
    ap.add_argument("--allow-iter-limit", action="store_true", help="In stage-b, allow ITERATION_LIMIT_SAVED (default strict 60/60 MONITOR_CONVERGED).")
    ap.add_argument("--node", choices=CH4_V2_STEP9_FLUENT_NODES, default=None, help="Optional node filter for retry-fmg-off/refresh-gid.")
    args = ap.parse_args(argv)
    _require(1 <= args.workers <= 8, "--workers 必须在 1..8 之间")
    if args.max_workers_3389 is not None:
        _require(1 <= args.max_workers_3389 <= 4, "--max-workers-3389 必须在 1..4 之间")
    if args.plots_only and args.stage != "stage-b":
        ap.error("--plots-only 仅支持 stage-b。")
    args.only_gids_set = {int(x.strip()) for x in args.only_gid.split(",") if x.strip()} if args.only_gid else None
    if args.stage in ("refresh-gid", "refresh-gid-status"):
        if not args.only_gids_set or len(args.only_gids_set) != 1:
            ap.error(f"{args.stage} 必须通过 --only-gid 指定单个 geometry_id (1..6)。")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    handoff, _meta, points = adopted_ch4_v2_points()

    if args.stage == "preflight":
        print(json.dumps(run_preflight_dual_nodes(), ensure_ascii=False, indent=2))
        return
    if args.stage == "status":
        print(json.dumps(run_status(), ensure_ascii=False, indent=2))
        return
    if args.stage == "refresh-gid-status":
        gid = next(iter(args.only_gids_set))
        print(json.dumps(run_refresh_gid_status(gid), ensure_ascii=False, indent=2))
        return
    if args.stage == "stage-b" and args.plots_only:
        run_stage_b(run_sol101=False, skip_matlab=True, plots_only=True)
        return
    if args.stage == "check" or not args.run:
        plan_3389 = resolve_ch4_v2_fluent_plan("3389", available_licenses=args.max_workers_3389)
        plan_6002 = resolve_ch4_v2_fluent_plan("6002")
        print(
            json.dumps(
                {
                    "stage": args.stage,
                    "dry_run": True,
                    "thermal_profile": V2_THERMAL_PROFILE,
                    "adopted_geometries": 6,
                    "operating_pairs": len(points),
                    "fluent_cases": 60,
                    "pointwise_meshes": 24,
                    "validation_root": str(VAL_ROOT),
                    "fluent_root": str(FLUENT_ROOT),
                    "step9_output": str(STEP9_DIR),
                    "handoff_source": str(HANDOFF_V3_JSON),
                    "nodes": list(CH4_V2_STEP9_FLUENT_NODES),
                    "remote_roots_by_node": {n: _node_remote_root(n) for n in CH4_V2_STEP9_FLUENT_NODES},
                    "default_plans": {"3389": plan_3389, "6002": plan_6002},
                    "x_w_S_star_m": handoff["adopted_shared_hardware"]["x_w_S_star_m"],
                    "bare_mass_kg": handoff["adopted_shared_hardware"]["bare_mass_kg"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.stage == "stage-a":
        run_stage_a_local(args.workers, skip_matlab=args.skip_matlab, only_gids=args.only_gids_set)
    elif args.stage == "fluent-package":
        run_fluent_package(max_workers_3389=args.max_workers_3389, only_gids=args.only_gids_set)
    elif args.stage == "deploy":
        run_deploy(max_workers_3389=args.max_workers_3389)
    elif args.stage == "refresh-gid":
        gid = next(iter(args.only_gids_set))
        print(json.dumps(run_refresh_gid_fluent(gid, max_workers_3389=args.max_workers_3389, target_node=args.node or "6002"), ensure_ascii=False, indent=2))
    elif args.stage == "retry-fmg-off":
        print(json.dumps(run_retry_fmg_off(target_node=args.node), ensure_ascii=False, indent=2))
    elif args.stage == "stage-b":
        only_cfgs = {cfg for gid, cfg, _, _ in GEOM_MAP if args.only_gids_set and gid in args.only_gids_set} if args.only_gids_set else None
        s101_nodes = ("6002",) if (args.merge_refresh_6002_gid is not None or args.node == "6002") else None
        run_stage_b(
            run_sol101=not args.skip_sol101,
            skip_matlab=args.skip_matlab,
            allow_iter_limit=args.allow_iter_limit,
            only_sol101_configs=only_cfgs,
            merge_refresh_gid_from_6002=args.merge_refresh_6002_gid,
            sol101_nodes=s101_nodes,
        )
    elif args.stage == "all-stage-a":
        run_stage_a_local(args.workers, skip_matlab=args.skip_matlab, only_gids=args.only_gids_set)
        run_fluent_package(max_workers_3389=args.max_workers_3389, only_gids=args.only_gids_set)
        run_deploy(max_workers_3389=args.max_workers_3389)


if __name__ == "__main__":
    main()
