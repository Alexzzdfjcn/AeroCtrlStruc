"""Local read-only element/component diagnostics for Chapter 5 stress hotspots."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from collections import Counter
from typing import Any

import numpy as np
import scipy.io as sio

from Nastran.ch5_rt_ase.config import CONFIG, ROOT, load_config

PID_ROLES: dict[int, str] = {
    1: "fuselage_nose_skin",
    2: "fuselage_body_skin",
    3: "control_surface_elevator_left",
    4: "outer_wing_skin_left",
    5: "vtail_skin_left",
    6: "inner_wing_skin_left",
    7: "control_surface_elevator_right",
    8: "outer_wing_skin_right",
    9: "vtail_skin_right",
    10: "inner_wing_skin_right",
    11: "control_surface_aileron_or_rudder_left",
    12: "control_surface_aileron_or_rudder_right",
    13000009: "internal_wing_spar_web",
    13000010: "internal_wing_rib_panel",
    13000012: "internal_fuselage_longitudinal_box;internal_wing_root_carrythrough_web",
    13000014: "internal_control_surface_spar_web",
    13000015: "internal_control_surface_rib_panel",
    13000018: "internal_horizontal_tail_spar_web",
    13000019: "internal_horizontal_tail_rib_panel",
    13000022: "internal_horizontal_tail_root_carrythrough_web",
    13000024: "internal_fuselage_bulkhead",
}


def _parse_nastran_float(text: str) -> float:
    s = text.strip().replace("D", "E").replace("d", "E")
    if not s:
        return 0.0
    match = re.match(r"^([+-]?\d*\.?\d*)([+-]\d+)$", s)
    if match and match.group(1):
        return float(f"{match.group(1)}E{match.group(2)}")
    return float(s)


def parse_bdf_shell_topology(bdf_path: pathlib.Path) -> tuple[dict[int, tuple[float, float, float]], dict[int, tuple[int, list[int]]], set[int], set[int]]:
    """Single-pass parser extracting GRID coordinates, CTRIA3/CQUAD4 PIDs/nodes, and RBE2/RBE3 attachment nodes."""
    grids: dict[int, tuple[float, float, float]] = {}
    shells: dict[int, tuple[int, list[int]]] = {}
    rbe_ref: set[int] = set()
    rbe_ind: set[int] = set()

    lines = bdf_path.read_text(encoding="latin1").splitlines()
    i = 0
    total = len(lines)
    while i < total:
        line = lines[i]
        if not line or line.startswith("$"):
            i += 1
            continue
        if line.startswith("GRID*"):
            nid = int(line[8:24])
            x = _parse_nastran_float(line[40:56])
            y = _parse_nastran_float(line[56:72])
            nxt = lines[i + 1] if i + 1 < total else ""
            z = _parse_nastran_float(nxt[8:24]) if len(nxt) >= 24 else 0.0
            grids[nid] = (x, y, z)
            i += 2
            continue
        if line.startswith(("GRID    ", "GRID,")):
            if "," in line:
                parts = line.split(",")
                nid = int(parts[1])
                grids[nid] = (_parse_nastran_float(parts[3]), _parse_nastran_float(parts[4]), _parse_nastran_float(parts[5]))
            else:
                nid = int(line[8:16])
                grids[nid] = (_parse_nastran_float(line[24:32]), _parse_nastran_float(line[32:40]), _parse_nastran_float(line[40:48]))
        elif line.startswith(("CTRIA3", "CQUAD4")):
            is_quad = line.startswith("CQUAD4")
            if "," in line:
                parts = [p.strip() for p in line.split(",")]
                eid, pid = int(parts[1]), int(parts[2])
                nids = [int(p) for p in parts[3 : 7 if is_quad else 6]]
            else:
                eid, pid = int(line[8:16]), int(line[16:24])
                cols = (24, 32, 40, 48) if is_quad else (24, 32, 40)
                nids = [int(line[c : c + 8]) for c in cols if line[c : c + 8].strip()]
            shells[eid] = (pid, nids)
        elif line.startswith(("RBE3*", "RBE3 ", "RBE3,", "RBE2*", "RBE2 ", "RBE2,")):
            is_large = line.startswith(("RBE3*", "RBE2*"))
            is_rbe3 = line.startswith("RBE3")
            card_lines = [line]
            j = i + 1
            while j < total and lines[j].startswith(("+", "*", " ")):
                card_lines.append(lines[j])
                j += 1
            if "," in line:
                toks = [p.strip() for cl in card_lines for p in cl.split(",")]
                if is_rbe3 and len(toks) > 3 and toks[3].isdigit():
                    rbe_ref.add(int(toks[3]))
                for tok in toks[4:]:
                    if tok.isdigit():
                        rbe_ind.add(int(tok))
            elif is_large:
                # RBE3* line 1: EID(8:24), blank(24:40), REFGRID(40:56), REFC(56:72)
                if len(line) >= 56 and line[40:56].strip().isdigit():
                    rbe_ref.add(int(line[40:56]))
                for idx_c, cl in enumerate(card_lines[1:]):
                    for pos in (8, 24, 40, 56):
                        tok = cl[pos : pos + 16].strip() if len(cl) >= pos + 1 else ""
                        if idx_c == 0 and pos == 24:
                            continue  # skip component field C (e.g. 123)
                        if tok.isdigit():
                            rbe_ind.add(int(tok))
            else:
                if is_rbe3 and len(line) >= 32 and line[24:32].strip().isdigit():
                    rbe_ref.add(int(line[24:32]))
                for idx_c, cl in enumerate(card_lines):
                    start_col = 40 if idx_c == 0 else 8
                    for pos in range(start_col, min(len(cl), 72), 8):
                        tok = cl[pos : pos + 8].strip()
                        if tok.isdigit():
                            rbe_ind.add(int(tok))
            i = j
            continue
        i += 1
    rbe_ref &= set(grids)
    rbe_ind &= set(grids)
    return grids, shells, rbe_ref, rbe_ind


def run_stress_hotspot_diagnostics(config_path: pathlib.Path = CONFIG, *, top_k: int = 20) -> dict[str, Any]:
    """Audit trim and trim+gust stress distributions and localize peak fibers across all D5 shapes."""
    cfg = load_config(config_path)
    ch5_out = ROOT / "output" / "MA37B_RT_Ch5_ASE"
    m4_root = ch5_out / "m4_morph_coopt"
    m5_res = ch5_out / "m5_closing_studies" / "results_analysis"
    m5_res.mkdir(parents=True, exist_ok=True)

    plan = json.loads((m4_root / "results_analysis" / "d5_backsub_plan.json").read_text(encoding="utf-8"))
    d5_rows = list(csv.DictReader((m4_root / "results_analysis" / "D5_native_metrics.csv").open(encoding="utf-8-sig")))
    c4_rows = {(r["shape_name"], float(r["mach"])): r for r in d5_rows if r["controller"] == "C4" and float(r["zeta_s"]) == 0.0}

    cond_by_mach = {float(c["mach"]): (idx, c) for idx, c in enumerate(cfg["conditions"])}

    case_summaries: list[dict[str, Any]] = []
    top_csv_rows: list[dict[str, Any]] = []

    for entry in plan["shapes"]:
        shape = str(entry["shape_name"])
        sdir = m4_root / shape
        grids, shells, rbe_ref, rbe_ind = parse_bdf_shell_topology(sdir / "structure.bdf")
        mat = sio.loadmat(sdir / "results_analysis" / "native_modal_stress.mat")
        en = mat["element_node"]
        trim_vm = np.asarray(mat["TrimVM_by_subcase_Pa"], dtype=float)
        zdist = np.asarray(mat["fiber_distance_m"], dtype=float).ravel()

        rbe_all_nodes = rbe_ref | rbe_ind
        rbe_pts = np.array([grids[n] for n in rbe_all_nodes if n in grids], dtype=float)

        for mach_val in entry["machs"]:
            mach = float(mach_val)
            k_idx, cond = cond_by_mach[mach]
            sigma_allow_pa = float(cond["sigma_allow_MPa"]) * 1e6
            trim_ratio = trim_vm[:, k_idx] / sigma_allow_pa
            n_fib = int(trim_ratio.size)

            exceed_trim_count = int(np.sum(trim_ratio > 1.0))
            csv_row = c4_rows.get((shape, mach), {})
            p995_gust = float(csv_row["stress_ratio_p995"]) if csv_row.get("stress_ratio_p995") else float("nan")
            max_gust = float(csv_row["stress_ratio_max"]) if csv_row.get("stress_ratio_max") else float("nan")

            top_indices = np.argsort(-trim_ratio)[:top_k]
            pid_counter: Counter[int] = Counter()
            for rank, fidx in enumerate(top_indices, start=1):
                eid = int(en[fidx, 0])
                nid = int(en[fidx, 1])
                pid, nids = shells.get(eid, (-1, []))
                pid_counter[pid] += 1
                pts = np.array([grids[n] for n in nids if n in grids], dtype=float)
                ctr = pts.mean(axis=0) if len(pts) else np.array([np.nan, np.nan, np.nan])
                in_rbe = any(n in rbe_all_nodes for n in nids)
                dist_rbe = float(np.min(np.linalg.norm(rbe_pts - ctr, axis=1))) if len(rbe_pts) and np.all(np.isfinite(ctr)) else float("nan")
                top_csv_rows.append(
                    dict(
                        shape_name=shape,
                        mach=mach,
                        rank=rank,
                        fiber_index=int(fidx),
                        element_id=eid,
                        node_id=nid,
                        pid=pid,
                        component_role=PID_ROLES.get(pid, f"pid_{pid}"),
                        fiber_distance_m=float(zdist[fidx]),
                        center_x_m=round(float(ctr[0]), 4),
                        center_y_m=round(float(ctr[1]), 4),
                        center_z_m=round(float(ctr[2]), 4),
                        trim_stress_MPa=round(float(trim_vm[fidx, k_idx] / 1e6), 4),
                        sigma_allow_MPa=round(float(cond["sigma_allow_MPa"]), 4),
                        trim_stress_ratio=round(float(trim_ratio[fidx]), 6),
                        attached_to_rbe3=in_rbe,
                        min_dist_to_rbe3_m=round(dist_rbe, 4) if np.isfinite(dist_rbe) else None,
                    )
                )

            summary = dict(
                shape_name=shape,
                mach=mach,
                fiber_count=n_fib,
                sigma_allow_MPa=round(float(cond["sigma_allow_MPa"]), 4),
                trim_ratio_percentiles=dict(
                    p90=round(float(np.percentile(trim_ratio, 90)), 6),
                    p95=round(float(np.percentile(trim_ratio, 95)), 6),
                    p99=round(float(np.percentile(trim_ratio, 99)), 6),
                    p99_5=round(float(np.percentile(trim_ratio, 99.5)), 6),
                    p99_9=round(float(np.percentile(trim_ratio, 99.9)), 6),
                    max=round(float(np.max(trim_ratio)), 6),
                ),
                trim_exceed_1_count=exceed_trim_count,
                trim_exceed_1_percent=round(100.0 * exceed_trim_count / n_fib, 4),
                c4_z00_trim_plus_gust_p99_5=p995_gust,
                c4_z00_trim_plus_gust_max=max_gust,
                gust_increment_at_p99_5=round(p995_gust - float(np.percentile(trim_ratio, 99.5)), 6)
                if np.isfinite(p995_gust)
                else None,
                gust_increment_at_max=round(max_gust - float(np.max(trim_ratio)), 6) if np.isfinite(max_gust) else None,
                top_k_pid_breakdown=[
                    dict(pid=pid, role=PID_ROLES.get(pid, f"pid_{pid}"), count_in_top20=cnt)
                    for pid, cnt in pid_counter.most_common()
                ],
                worst_element_id=int(en[top_indices[0], 0]),
                worst_element_pid=shells.get(int(en[top_indices[0], 0]), (-1, []))[0],
            )
            case_summaries.append(summary)

    # Identify global worst case across all 15 pairs
    worst_case = max(
        case_summaries,
        key=lambda s: s["c4_z00_trim_plus_gust_max"]
        if isinstance(s["c4_z00_trim_plus_gust_max"], float) and np.isfinite(s["c4_z00_trim_plus_gust_max"])
        else s["trim_ratio_percentiles"]["max"],
    )

    csv_path = m5_res / "stress_hotspot_top_elements.csv"
    if top_csv_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(top_csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(top_csv_rows)

    payload = dict(
        status="STRESS_HOTSPOT_DIAGNOSTICS_COMPLETE",
        gate_convention="p99.5 of 253762 shell fibers (consistent with Chapter 4 static strength gate)",
        global_worst_case=worst_case,
        cases=case_summaries,
        top_elements_csv=str(csv_path.relative_to(ROOT)).replace("\\", "/"),
    )
    out_json = m5_res / "stress_hotspot_diagnostics.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 5 D5 stress hotspot localization")
    parser.add_argument("--config", type=pathlib.Path, default=CONFIG)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    out = run_stress_hotspot_diagnostics(args.config, top_k=args.top_k)
    w = out["global_worst_case"]
    print(
        f"STRESS_DIAG_OK: {len(out['cases'])} pairs; worst={w['shape_name']} Ma={w['mach']} "
        f"p99.5={w['c4_z00_trim_plus_gust_p99_5']:.4f}, max={w['c4_z00_trim_plus_gust_max']:.4f} "
        f"(trim_max={w['trim_ratio_percentiles']['max']:.4f}, >1.0: {w['trim_exceed_1_count']}/{w['fiber_count']}={w['trim_exceed_1_percent']:.3f}%, "
        f"worst_eid={w['worst_element_id']} pid={w['worst_element_pid']})"
    )


if __name__ == "__main__":
    main()
