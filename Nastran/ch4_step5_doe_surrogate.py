"""Step 5: 61-config 5-group exact mass table + 100-sample 7D (x_m, x_s) joint Nastran DOE (80 fit + 20 double-blind holdout)
and continuous static-aeroelastic surrogate fitting & blind validation.

CLI (all optional, no aliases): --run (flag, False) authorizes remote Nastran;
--stage1-only (flag, False) extracts stage-0 results and prepares SOL101, running
it only with --run; --postprocess-only (flag, False) fits/validates already
extracted data without solving; --password (str, None) overrides
MA37B_SSH_PASSWORD then CH4_SSH_PASSWORD. --postprocess-only is mutually exclusive
with --run and --stage1-only. No arguments prepare the fixed 100-sample, five-Mach
DOE in DOE_DIR. No interactive menu, sample/Mach selector, retry or solver-tuning
flags exist. Seeds, bounds, training/holdout IDs and solver settings are module
constants/ch4_config; upstream paths are absolute. Repeated runs update fixed
case paths; native PASS reuse is checked remotely. Missing data/errors exit
nonzero. For a read-only plan check call build_doe100_plan(); to save it pass a
JSON output_path. Run as python -m Nastran.ch4_step5_doe_surrogate [flags].
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from pyNastran.op2.op2 import read_op2
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from Nastran.ch4_aero_static import (
    build_aero_model_for_case,
    rigid_control_derivatives_at_cg,
    build_maneuver_nodal_forces,
    compute_piston_theory_static_q,
    find_gaf_op4_for_mach_k,
    prepare_sol101_maneuver_stress_deck,
    prepare_sol103_deck,
    prepare_static_gaf_deck,
    project_nastran_gaf_to_physical,
    solve_static_aeroelastic_point,
)
from Nastran.ch4_config import (
    get_ssh_password, load_ch3_strategies_with_trim, MORPH_KEYS,
    BARE_MASS_BASE_KG,
    BASELINE_THICKNESS_MM,
    CAERO_SUBDIVISION_DEFAULT,
    CH4_OUTPUT_ROOT,
    DOE_PHYS_THICKNESS_BOUNDS_MM,
    FLIGHT_CONDITIONS,
    MANEUVER_LOAD_FACTOR,
    MORPH_BOUNDS,
    MORPH_DOE_61_CBAERO_CSV,
    MORPH_DOE_61_JSON,
    MORPH_DOE_61_MASS_CSV,
    RAW_BDF_THICKNESS_MM,
    RAW_SCALE_FOR_BASELINE,
    SIZING_BOUNDS,
    SIZING_GROUPS,
    SIZING_KEYS,
    X_NS_DOE_REF_M,
)
from Nastran.ch4_remote import submit_and_fetch_remote_batch
from Nastran.ch4_step3_baseline_verify import _extract_phi_monitors
from Nastran.ch4_structure import (
    compute_5group_mass_properties,
    prepare_sized_mounted_structure,
    resolve_morph_pool_paths,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

DOE_DIR = CH4_OUTPUT_ROOT / "step5_doe_7d"
MASS61_JSON = DOE_DIR / "ch4_morph61_5group_mass.json"
DOE_PLAN_JSON = DOE_DIR / "ch4_doe100_plan.json"
DOE_DATASET_NPZ = DOE_DIR / "ch4_doe100_dataset.npz"
SURROGATE_NPZ = DOE_DIR / "ch4_static_surrogate.npz"
SURROGATE_REPORT_JSON = DOE_DIR / "ch4_surrogate_validation.json"

HOLDOUT_MORPH_IDS = (3, 31, 36, 60)  # Exact 4 Ch3 Fluent blind holdout morphing configs
FIT_FLUENT_MORPH_IDS = (0, 7, 13, 19, 20, 27, 40, 41, 43, 49, 55, 58)  # 12 shapes
SEED_DOE = 20261207


def _load_morph61_coords_and_refs() -> dict[int, dict[str, Any]]:
    """Read x_m coordinates and Sref/Cref/Bref for all 61 pool configs (0..60)."""
    metadata = json.loads(MORPH_DOE_61_JSON.read_text(encoding="utf-8"))
    coordinates = {int(r["id"]): r for r in metadata["samples"]}
    out: dict[int, dict[str, Any]] = {}
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            mid = int(row["shape_id"])
            record = coordinates[mid]
            xm = [float(record[k]) for k in MORPH_KEYS]
            if any(abs(float(row[k])-v) > 1e-9 for k, v in zip(MORPH_KEYS, xm)):
                raise ValueError("RT metadata/CBAERO morph coordinates mismatch")
            if mid not in out:
                out[mid] = {"id": mid, "case": record["name"], "x_m": xm,
                            **{k: float(row[k]) for k in ("sref", "cref", "bref")}}
    if set(out) != set(range(61)):
        raise ValueError("RT pool must contain shape IDs 0..60")
    return out


def _compute_one_morph_5group(mid: int) -> tuple[int, dict[str, Any]]:
    name, _, bdf = resolve_morph_pool_paths(mid)
    model = read_bdf_no_xref(bdf)
    groups = compute_5group_mass_properties(model)
    return mid, {"id": mid, "case": name, "groups": groups}


def ensure_morph61_5group_mass_table(max_workers: int = 6) -> dict[str, Any]:
    """Precompute exact 5-group bare-structure mass/CG/I_origin for all 61 morphing configs (cached)."""
    DOE_DIR.mkdir(parents=True, exist_ok=True)
    if MASS61_JSON.is_file():
        return json.loads(MASS61_JSON.read_text(encoding="utf-8"))
    coords = _load_morph61_coords_and_refs()
    print("Precomputing exact 5-group mass/CG/inertia across all 61 morphing BDFs...", flush=True)
    records: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for mid, rec in pool.map(_compute_one_morph_5group, range(61)):
            rec.update({k: coords[mid][k] for k in ("x_m", "sref", "cref", "bref")})
            records[str(mid)] = rec
    payload = {"count": len(records), "records": records}
    MASS61_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 61-config 5-group mass table -> {MASS61_JSON}", flush=True)
    return payload


def _norm_xm(xm: np.ndarray) -> np.ndarray:
    lo = np.array([b[0] for b in MORPH_BOUNDS], dtype=float)
    hi = np.array([b[1] for b in MORPH_BOUNDS], dtype=float)
    return 2.0 * (xm - lo) / (hi - lo) - 1.0


def _norm_xs_phys(t_phys_mm: np.ndarray) -> np.ndarray:
    """Normalize physical thickness (mm) in compliance space 1/t_phys -> [-1, 1] (baseline-invariant!)."""
    lo_inv = np.array([1.0 / b[1] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float)
    hi_inv = np.array([1.0 / b[0] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float)
    return 2.0 * (1.0 / np.asarray(t_phys_mm, dtype=float) - lo_inv) / (hi_inv - lo_inv) - 1.0


def _norm_xs(xs: np.ndarray, *, raw_bdf_scale: bool = False) -> np.ndarray:
    """Normalize structural sizing x_s (Scheme A [7, 7, 7, 5] mm by default, or raw [7, 7, 7, 5] mm when raw_bdf_scale=True)."""
    base_mm = np.asarray(RAW_BDF_THICKNESS_MM if raw_bdf_scale else BASELINE_THICKNESS_MM, dtype=float)
    return _norm_xs_phys(np.asarray(xs, dtype=float) * base_mm)


def build_doe100_plan(output_path: str | Path | None = None) -> dict[str, Any]:
    """Deterministic 7D DOE: 20 shapes x 4 train and 4 unseen shapes x 5 holdout.

    output_path=None performs a read-only dry run. An explicit JSON path writes
    the plan there, creating its parent; repeated calls replace that same file.
    Fixed seed SEED_DOE; bounds follow MORPH_BOUNDS and SIZING_BOUNDS. D00 is
    M00_ref at [1,1,1,1]. Holdout coordinates and responses never select train
    shapes, kernels, smoothing, degree or log transforms.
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
    lo = np.array([b[0] for b in SIZING_BOUNDS])
    hi = np.array([b[1] for b in SIZING_BOUNDS])
    train_lhs = qmc.LatinHypercube(d=4, optimization="random-cd", seed=SEED_DOE).random(79)
    train_xs = np.vstack([np.ones((1,4)), lo + train_lhs*(hi-lo)])
    holdout_xs = lo + qmc.LatinHypercube(d=4, optimization="random-cd", seed=SEED_DOE+999).random(20)*(hi-lo)
    samples = []
    for split, shapes, variants, xs, prefix in (("train", train_shapes, 4, train_xs, "D"),
                                               ("holdout", HOLDOUT_MORPH_IDS, 5, holdout_xs, "H")):
        for i, mid in enumerate(shapes):
            for j in range(variants):
                index = i*variants+j
                samples.append({"sample_id": f"{prefix}{index:02d}", "split": split,
                    "morph_id": mid, "morph_case": coords[mid]["case"], "x_m": coords[mid]["x_m"],
                    "x_s": dict(zip(SIZING_KEYS, map(float, xs[index]))), "x_ns_m": X_NS_DOE_REF_M,
                    **{k: coords[mid][k] for k in ("sref", "cref", "bref")}})
    assert len(samples) == 100 and not set(train_shapes) & set(HOLDOUT_MORPH_IDS)
    plan = {"seed": SEED_DOE, "train_count": 80, "holdout_count": 20, "total_count": 100,
            "train_morph_ids": train_shapes, "holdout_morph_ids": list(HOLDOUT_MORPH_IDS), "samples": samples}
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return plan


def _prepare_one_morph_shape(args_tuple: tuple[int, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Worker to prepare shared CAERO aero_sub3 + all x_s Stage-0 decks for one morph_id."""
    mid, slist = args_tuple
    fc0, fc1 = FLIGHT_CONDITIONS[0], FLIGHT_CONDITIONS[1]
    mname, msh_path, bdf_path = resolve_morph_pool_paths(mid)
    shape_dir = DOE_DIR / "shapes" / mname
    shape_dir.mkdir(parents=True, exist_ok=True)
    meta_cache_path = shape_dir / "shape_stage0_meta.json"

    # Fast reuse if this shape's aero + all sample Stage-0 decks already exist cleanly
    aero_dir = shape_dir / "aero_sub3"
    all_ready = (
        meta_cache_path.is_file()
        and (aero_dir / "aero.bdf").is_file()
        and (aero_dir / "aero_geometry_cache.npz").is_file()
        and all(
            (DOE_DIR / "samples" / s["sample_id"] / "structure.bdf").is_file()
            and (DOE_DIR / "samples" / s["sample_id"] / "sol103" / "main_sol103.bdf").is_file()
            and (DOE_DIR / "samples" / s["sample_id"] / "gaf_dlm" / "main_sol145.bdf").is_file()
            and (DOE_DIR / "samples" / s["sample_id"] / "gaf_z51" / "main_sol145.bdf").is_file()
            for s in slist
        )
    )
    if all_ready:
        cached = json.loads(meta_cache_path.read_text(encoding="utf-8"))
        print(f"[DOE Prep] Reused cached shape {mname} ({len(slist)} variants).", flush=True)
        return cached["jobs"], cached["sample_meta"]

    print(f"[DOE Prep] Loading base BDF for shape {mname} ({len(slist)} x_s variants)...", flush=True)
    base_model = read_bdf_no_xref(bdf_path)
    groups_base = compute_5group_mass_properties(base_model)

    ref_s = slist[0]
    first_dir = DOE_DIR / "samples" / ref_s["sample_id"]
    first_sinfo = prepare_sized_mounted_structure(
        bdf_path, ref_s["x_s"], X_NS_DOE_REF_M, first_dir / "structure.bdf",
        base_model=base_model, groups_baseline=groups_base,
    )
    if not (aero_dir / "aero.bdf").is_file() or not (aero_dir / "aero_geometry_cache.npz").is_file():
        aero_info = build_aero_model_for_case(
            msh_path, first_dir / "structure.bdf", aero_dir,
            sref=ref_s["sref"], cref=ref_s["cref"], bref=ref_s["bref"],
            cg_m=first_sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        box_cnt = aero_info["box_count"]
    else:
        box_cnt = int(len(np.load(aero_dir / "aero_geometry_cache.npz")["box_ids"]))
    cache = np.load(aero_dir / "aero_geometry_cache.npz")

    jobs: list[dict[str, Any]] = []
    sample_meta: dict[str, Any] = {}
    for idx_in_m, s in enumerate(slist):
        sid = s["sample_id"]
        sdir = DOE_DIR / "samples" / sid
        if idx_in_m == 0:
            sinfo = first_sinfo
        else:
            sinfo = prepare_sized_mounted_structure(
                bdf_path, s["x_s"], X_NS_DOE_REF_M, sdir / "structure.bdf",
                base_model=base_model, groups_baseline=groups_base,
            )
        aero_rel = f"../../../shapes/{mname}/aero_sub3/aero.bdf"
        prepare_sol103_deck(sdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        prepare_static_gaf_deck(
            sdir / "gaf_dlm", "../structure.bdf", aero_rel,
            machs=[0.6], cref=s["cref"], rho=fc0.rho_kg_m3, speed=fc0.speed_m_s,
            d1=cache["D1JE_dlm"], d2=cache["D2JE_dlm"], uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        prepare_static_gaf_deck(
            sdir / "gaf_z51", "../structure.bdf", aero_rel,
            machs=[1.4, 4.0], cref=s["cref"], rho=fc1.rho_kg_m3, speed=fc1.speed_m_s,
            d1=cache["D1JE_z51"], d2=cache["D2JE_z51"], uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        jobs.append({"id": f"{sid}_sol103", "rel_dir": f"samples/{sid}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})
        jobs.append({"id": f"{sid}_gaf_dlm", "rel_dir": f"samples/{sid}/gaf_dlm", "bdf": "main_sol145.bdf", "stage": 0,
                     "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
        jobs.append({"id": f"{sid}_gaf_z51", "rel_dir": f"samples/{sid}/gaf_z51", "bdf": "main_sol145.bdf", "stage": 0,
                     "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})
        sample_meta[sid] = {
            **s,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "box_count": box_cnt,
        }

    meta_cache_path.write_text(json.dumps({"jobs": jobs, "sample_meta": sample_meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[DOE Prep] Finished shape {mname} (boxes={box_cnt}, {len(slist)} variants).", flush=True)
    return jobs, sample_meta


def prepare_stage0_doe_decks(plan: dict[str, Any], max_workers: int = 6) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build shared CAERO aero_sub3 per unique morph_id (24 total) and 100 x (SOL103 + DLM + ZONA51) decks in parallel."""
    by_morph: dict[int, list[dict[str, Any]]] = {}
    for s in plan["samples"]:
        by_morph.setdefault(s["morph_id"], []).append(s)

    jobs: list[dict[str, Any]] = []
    sample_meta: dict[str, Any] = {}
    tasks = sorted(by_morph.items())
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sh_jobs, sh_meta in pool.map(_prepare_one_morph_shape, tasks):
            jobs.extend(sh_jobs)
            sample_meta.update(sh_meta)

    (DOE_DIR / "doe_sample_meta.json").write_text(json.dumps(sample_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jobs, sample_meta


def _extract_one_morph_shape_stage0(args_tuple: tuple[int, list[dict[str, Any]], dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Worker: extract Stage-0 elastic operators + prepare 5-Mach 2.5g SOL101 decks for one morph_id."""
    mid, slist, sample_meta = args_tuple
    ch3 = load_ch3_strategies_with_trim()
    baseline_states = {float(r["Mach"]): r for r in ch3["strategies"]["P_F_A_R_star_retuned"]["per_mach"]}
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rigid_refs = {(int(r["shape_id"]), float(r["mach"])): r for r in csv.DictReader(stream)}

    mname = slist[0]["morph_case"]
    aero_cache = np.load(DOE_DIR / "shapes" / mname / "aero_sub3" / "aero_geometry_cache.npz")
    first_struct = read_bdf_no_xref(DOE_DIR / "samples" / slist[0]["sample_id"] / "structure.bdf", punch=True)
    skin_nids = sorted({int(n) for e in first_struct.elements.values() if e.type == "CTRIA3" and e.pid in range(1, 13) for n in e.node_ids})
    skin_xyz = np.array([first_struct.nodes[n].xyz for n in skin_nids], dtype=float)
    eid_to_pid = {int(eid): int(e.pid) for eid, e in first_struct.elements.items() if e.type == "CTRIA3"}

    sol101_jobs: list[dict[str, Any]] = []
    extracted: dict[str, Any] = {}
    for s in slist:
        sid = s["sample_id"]
        sdir = DOE_DIR / "samples" / sid
        sm = sample_meta[sid]
        cg = np.asarray(sm["mass_properties"]["cg_total_basic_m"], dtype=float)
        monitors = sm["monitors"]
        sol103_bdf = sdir / "sol103" / "main_sol103.bdf"
        sol103_op2 = sdir / "sol103" / "main_sol103.op2"

        # Load SOL103 OP2 and structure model ONCE per sample (3x faster!)
        op2_s103 = read_op2(str(sol103_op2), include_results=["eigenvectors"], build_dataframe=False, debug=False)
        eig_table = next(iter(op2_s103.eigenvectors.values()))

        p_dlm = project_nastran_gaf_to_physical(
            sol103_bdf, sol103_op2,
            sdir / "gaf_dlm" / "native_basis.op4",
            find_gaf_op4_for_mach_k(sdir / "gaf_dlm", 0.6, 1.0e-5), cg,
            preloaded_model=first_struct, preloaded_table=eig_table,
        )
        p_z14 = project_nastran_gaf_to_physical(
            sol103_bdf, sol103_op2,
            sdir / "gaf_z51" / "native_basis.op4",
            find_gaf_op4_for_mach_k(sdir / "gaf_z51", 1.4, 1.0e-5), cg,
            preloaded_model=first_struct, preloaded_table=eig_table,
        )
        p_z40 = project_nastran_gaf_to_physical(
            sol103_bdf, sol103_op2,
            sdir / "gaf_z51" / "native_basis.op4",
            find_gaf_op4_for_mach_k(sdir / "gaf_z51", 4.0, 1.0e-5), cg,
            preloaded_model=first_struct, preloaded_table=eig_table,
        )

        eigs = p_dlm["op2_eigenvectors"]
        lookup = p_dlm["op2_node_lookup"]
        k_ee_e0 = p_dlm["K_ee_E0"]
        phi_mon = _extract_phi_monitors(eigs, lookup, monitors)
        tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
        b_half = monitors["b_half_ref_m"]
        phi_skin = np.transpose(eigs[:, [lookup[n] for n in skin_nids], :3], (1, 2, 0))

        q_by_mach = {0.6: p_dlm["Q_phys"], 1.4: p_z14["Q_phys"], 4.0: p_z40["Q_phys"]}
        per_mach = {}
        sol101_subcases = []
        for fc in FLIGHT_CONDITIONS:
            a_ref = math.radians(float(rigid_refs[(mid, fc.mach)]["alpha_ref_deg"]))
            de_ref = math.radians(baseline_states[fc.mach]["trim_elevator_deg"])
            if fc.aero_method == "piston":
                pt = compute_piston_theory_static_q(
                    aero_cache["centers"], aero_cache["normals"], aero_cache["areas"],
                    aero_cache["components"], phi_skin, skin_xyz, cg,
                    aero_cache["D1JE_z51"], mach=fc.mach, alpha_ref_rad=a_ref,
                )
                q_phys = pt["Q_phys"]
            else:
                q_phys = q_by_mach[fc.mach]

            r_a = solve_static_aeroelastic_point(
                q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                sref=sm["sref"], cref=sm["cref"], bref=sm["bref"],
                alpha_trim_rad=1.0, de_trim_rad=0.0,
                phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
            )
            r_de = solve_static_aeroelastic_point(
                q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                sref=sm["sref"], cref=sm["cref"], bref=sm["bref"],
                alpha_trim_rad=0.0, de_trim_rad=1.0,
                phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
            )
            w_a = 0.5 * (r_a["tip"]["left_w_tip_m"] + r_a["tip"]["right_w_tip_m"])
            w_de = 0.5 * (r_de["tip"]["left_w_tip_m"] + r_de["tip"]["right_w_tip_m"])
            tw_a = 0.5 * (r_a["tip"]["left_twist_tip_deg"] + r_a["tip"]["right_twist_tip_deg"])
            tw_de = 0.5 * (r_de["tip"]["left_twist_tip_deg"] + r_de["tip"]["right_twist_tip_deg"])

            rigid = rigid_refs[(mid, fc.mach)]
            r_trim = solve_static_aeroelastic_point(
                q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                sref=sm["sref"], cref=sm["cref"], bref=sm["bref"],
                alpha_trim_rad=a_ref, de_trim_rad=de_ref,
                **rigid_control_derivatives_at_cg(rigid,cg),
                phi_monitors=phi_mon, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
            )
            per_mach[fc.name] = {
                "dC_el_dr": r_a["dC_el_dr"],
                "eta_de": r_trim["eta_de"], "eta_da": r_trim["eta_da"], "eta_dr": r_trim["eta_dr"],
                "eta_dr_caero": r_a["eta_dr_caero"],
                "delta_SM_el": r_trim["delta_SM_el"],
                "q_div_ratio": r_a["q_div_ratio"],
                "w_tip_m": r_trim["tip"]["max_abs_w_tip_m"],
                "twist_tip_deg": r_trim["tip"]["max_abs_twist_deg"],
                "dC_el_alpha": r_a["dC_el_alpha"],
                "dC_el_beta": r_a["dC_el_beta"],
                "dC_el_de": r_a["dC_el_de"],
                "dC_el_da": r_a["dC_el_da"],
                "eta_de_caero": r_a["eta_de_caero"],
                "eta_da_caero": r_a["eta_da_caero"],
                "q_over_qdiv": 0.0 if not math.isfinite(r_a["q_div_ratio"]) else 1.0 / max(r_a["q_div_ratio"], 1e-6),
                "w_tip_per_alpha_m_rad": float(w_a),
                "w_tip_per_de_m_rad": float(w_de),
                "twist_per_alpha_deg_rad": float(tw_a),
                "twist_per_de_deg_rad": float(tw_de),
                "b_half_ref_m": float(b_half),
            }

            cl_a_flex = float(-(r_a["dC_rig_caero_alpha"][2] + r_a["dC_el_alpha"][2]))
            cl_de_flex = float(-(r_a["dC_rig_caero_de"][2] + r_a["dC_el_de"][2]))
            fnodes = build_maneuver_nodal_forces(
                first_struct, aero_cache, mach=fc.mach, q_pa=fc.q_pa, n_z_trim=fc.n_z,
                total_mass_kg=sm["mass_properties"]["total_mass_kg"],
                alpha_trim_rad=a_ref, de_trim_rad=de_ref,
                cl_caero_flex_per_rad=cl_a_flex, cl_de_caero_flex_per_rad=cl_de_flex,
                sref=sm["sref"], maneuver_factor=MANEUVER_LOAD_FACTOR,
            )
            sol101_subcases.append({"label": f"{sid}_{fc.name}_2p5g", "forces_by_nid": fnodes, "fc_name": fc.name})

        prepare_sol101_maneuver_stress_deck(
            sdir / "sol101_2p5g", "../structure.bdf", first_struct, sol101_subcases,
            uses_nsm_19103=sm["uses_nsm_19103"],
        )
        sol101_jobs.append({"id": f"{sid}_sol101", "rel_dir": f"samples/{sid}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})
        extracted[sid] = {
            "split": s["split"],
            "morph_id": s["morph_id"],
            "x_m": s["x_m"],
            "x_s": s["x_s"],
            "x_s_convention": "7775",
            "freq_hz_first6": p_dlm["freq_hz_E0"][:6].tolist(),
            "per_mach": per_mach,
            "eid_to_pid_shape": mname,
        }

    (DOE_DIR / "shapes" / mname / "eid_to_pid.json").write_text(json.dumps(eid_to_pid), encoding="utf-8")
    print(f"[Stage-0 Extract] Finished shape {mname} ({len(slist)} samples).", flush=True)
    return sol101_jobs, extracted


def extract_stage0_and_run_sol101(
    plan: dict[str, Any],
    sample_meta: dict[str, Any],
    password: str,
    *,
    run_sol101: bool = True,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Extract all 100 samples' 5-Mach static elastic increments + unit tip sensitivities in parallel, then run 2.5g SOL101."""
    by_morph: dict[int, list[dict[str, Any]]] = {}
    for s in plan["samples"]:
        by_morph.setdefault(s["morph_id"], []).append(s)

    sol101_jobs: list[dict[str, Any]] = []
    extracted: dict[str, Any] = {}
    tasks = [(mid, slist, sample_meta) for mid, slist in sorted(by_morph.items())]
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for sh_jobs, sh_ext in pool.map(_extract_one_morph_shape_stage0, tasks):
            sol101_jobs.extend(sh_jobs)
            extracted.update(sh_ext)

    if run_sol101 and sol101_jobs:
        print(f"Submitting {len(sol101_jobs)} 5-Mach 2.5g SOL101 stress jobs (20 workers x smp=1)...", flush=True)
        b101 = submit_and_fetch_remote_batch(
            DOE_DIR, "step5_doe_7d_sol101", sol101_jobs,
            password=password, workers=24, smp=1, memory="10gb",
            download_op2=True, batch_timeout=3600,
        )
        print("DOE SOL101 status:", json.dumps(b101["status"].get("counts", {})), flush=True)
        if b101["status"].get("state") != "COMPLETED":
            raise RuntimeError(f"DOE SOL101 failed: {b101['run'].get('stdout', '')[-1200:]}")

    # Parse 2.5g p99.5 stress per lifting-surface group for all 100 samples
    pid_cache: dict[str, dict[int, int]] = {}
    for sid, edata in extracted.items():
        mname = edata["eid_to_pid_shape"]
        if mname not in pid_cache:
            raw_map = json.loads((DOE_DIR / "shapes" / mname / "eid_to_pid.json").read_text(encoding="utf-8"))
            pid_cache[mname] = {int(k): int(v) for k, v in raw_map.items()}
        eid_pid = pid_cache[mname]
        op2_p = DOE_DIR / "samples" / sid / "sol101_2p5g" / "main_sol101.op2"
        op2 = read_op2(str(op2_p), include_results=["stress.ctria3_stress"], build_dataframe=False, debug=False)
        for sc_idx, fc in enumerate(FLIGHT_CONDITIONS, start=1):
            st = op2.op2_results.stress.ctria3_stress[sc_idx]
            vm = np.abs(np.asarray(st.data[0, :, 7], dtype=float)) / 1e6
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            grp_p995 = {}
            for gkey, pids in (("wi", {6, 10}), ("wo", {4, 8}), ("tail", {5, 9}), ("wr", {13000009, 13000010})):
                mask = np.array([eid_pid.get(int(e), -1) in pids for e in eids], dtype=bool)
                grp_p995[gkey] = float(np.percentile(vm[mask], 99.5)) if np.any(mask) else 0.0
            edata["per_mach"][fc.name]["sigma_2p5g_p995_mpa"] = grp_p995
            edata["per_mach"][fc.name]["sigma_max_mpa"] = float(np.max(vm))
            edata["per_mach"][fc.name]["sigma_ratio"] = float(np.max(vm)) / (fc.sigma_allow_pa/1e6)

    (DOE_DIR / "doe100_extracted.json").write_text(json.dumps(extracted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return extracted


# Finite surrogate representation only: divergence-free q_div_ratio is capped at 1e6;
# q_over_qdiv=0 preserves their exact zero reciprocal-divergence value.
PER_MACH_TARGET_NAMES = tuple(
    f"d{c}_{v}" for v in ("alpha", "beta", "de", "da") for c in ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
) + ("dCY_dr", "dCl_dr", "dCn_dr", "w_tip_per_alpha", "w_tip_per_de",
     "twist_per_alpha", "twist_per_de", "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa",
     "q_over_qdiv", "eta_de", "eta_da", "eta_dr", "delta_SM_el", "q_div_ratio", "w_tip_m", "twist_tip_deg", "sigma_max_mpa", "sigma_ratio")


def _extract_target_vector(edata: dict[str, Any]) -> np.ndarray:
    vals = []
    for fc in FLIGHT_CONDITIONS:
        pm = edata["per_mach"][fc.name]
        for v in ("alpha", "beta", "de", "da"):
            vals.extend(pm[f"dC_el_{v}"])
        vals.extend(pm["dC_el_dr"][i] for i in (1,3,5))
        vals.extend(pm[k] for k in ("w_tip_per_alpha_m_rad", "w_tip_per_de_m_rad", "twist_per_alpha_deg_rad", "twist_per_de_deg_rad"))
        vals.extend(pm["sigma_2p5g_p995_mpa"][g] for g in SIZING_KEYS)
        vals.extend(min(pm[k],1e6) if k == "q_div_ratio" else (pm.get("eta_dr_caero", pm["eta_dr"]) if k == "eta_dr" else pm[k]) for k in ("q_over_qdiv", "eta_de", "eta_da", "eta_dr", "delta_SM_el", "q_div_ratio", "w_tip_m", "twist_tip_deg", "sigma_max_mpa", "sigma_ratio"))
    vals.append(edata["per_mach"]["Ma0p6"]["b_half_ref_m"])
    result = np.asarray(vals, dtype=float)
    if result.shape != (len(FLIGHT_CONDITIONS)*len(PER_MACH_TARGET_NAMES)+1,) or not np.isfinite(result).all():
        raise ValueError("Incomplete/nonfinite RT surrogate targets")
    return result


def fit_and_validate_7d_surrogate(extracted: dict[str, Any]) -> dict[str, Any]:
    """Fit LOOCV-selected RBF surrogate (thin_plate_spline / cubic / quintic + degree 1/2) on 80 train & blind-test on 20 holdout."""
    x_tr, y_tr, x_ho, y_ho = [], [], [], []
    ids_tr, ids_ho = [], []
    for sid, ed in extracted.items():
        is_raw = ed.get("x_s_convention", "7775") != "7775"
        u = np.concatenate([
            _norm_xm(np.asarray(ed["x_m"], dtype=float)),
            _norm_xs(np.asarray([ed["x_s"][k] for k in SIZING_KEYS], dtype=float), raw_bdf_scale=is_raw),
        ])
        y = _extract_target_vector(ed)
        if ed["split"] == "train":
            x_tr.append(u); y_tr.append(y); ids_tr.append(sid)
        else:
            x_ho.append(u); y_ho.append(y); ids_ho.append(sid)

    X_tr = np.asarray(x_tr, dtype=float)
    Y_tr = np.asarray(y_tr, dtype=float)
    X_ho = np.asarray(x_ho, dtype=float)
    Y_ho = np.asarray(y_ho, dtype=float)

    if X_tr.shape != (80,7) or X_ho.shape != (20,7):
        raise ValueError("RT fit requires 80 train and 20 independent holdout samples")
    train_morphs = {int(v["morph_id"]) for v in extracted.values() if v["split"] == "train"}
    holdout_morphs = {int(v["morph_id"]) for v in extracted.values() if v["split"] == "holdout"}
    if train_morphs & holdout_morphs or holdout_morphs != set(HOLDOUT_MORPH_IDS):
        raise ValueError("Holdout morph IDs leaked into training")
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

    chosen_configs = []
    chosen_use_log = np.zeros(n_targets, dtype=int)
    loocv_r2 = np.zeros(n_targets)
    holdout_r2 = np.zeros(n_targets)
    holdout_rmse = np.zeros(n_targets)
    holdout_nrmse_pct = np.zeros(n_targets)
    Y_ho_pred = np.zeros_like(Y_ho)

    # Also build exact RBF parameters per candidate group for fast export to MATLAB/Python
    for j in range(n_targets):
        yj = Y_tr[:, j]
        yj_ho = Y_ho[:, j]
        std_j = float(np.std(yj))
        if std_j < 1e-14:
            chosen_configs.append(("constant", 0, 0.0))
            loocv_r2[j] = 1.0
            Y_ho_pred[:, j] = float(np.mean(yj))
            mse = float(np.mean((Y_ho_pred[:,j]-yj_ho)**2))
            holdout_r2[j] = 1.0-mse/max(float(np.var(yj_ho)),1e-30)
            holdout_rmse[j] = math.sqrt(mse)
            holdout_nrmse_pct[j] = 100.*math.sqrt(mse)/max(float(np.ptp(yj)),abs(float(np.mean(yj))),1e-12)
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
                # 80-fold LOOCV (evaluated in original physical units)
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

        if not math.isfinite(best_mse):
            raise ValueError(f"All LOOCV candidates failed for target {j}")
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
        var_ho = float(np.var(yj_ho))
        holdout_r2[j] = 1.0 - float(np.mean((pred_ho - yj_ho) ** 2)) / max(var_ho, 1e-30)

    target_labels = [f"{fc.name}_{t}" for fc in FLIGHT_CONDITIONS for t in PER_MACH_TARGET_NAMES] + ["b_half_ref_m"]
    np.savez_compressed(
        SURROGATE_NPZ,
        X_tr=X_tr, Y_tr=Y_tr, X_ho=X_ho, Y_ho=Y_ho, Y_ho_pred=Y_ho_pred,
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

    # Summarize key physical groups on the 20 double-blind holdout samples
    key_summary = {}
    for key_sub in ("dCm_alpha", "dCm_de", "dCl_da", "w_tip_per_alpha", "twist_per_alpha", "dCn_dr", "eta_dr", "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa"):
        idxs = [i for i, lbl in enumerate(target_labels) if lbl.endswith(key_sub)]
        key_summary[key_sub] = {
            "mean_loocv_R2": float(np.mean(loocv_r2[idxs])),
            "mean_holdout_R2": float(np.mean(holdout_r2[idxs])),
            "mean_holdout_NRMSE_pct": float(np.mean(holdout_nrmse_pct[idxs])),
            "per_mach_holdout_RMSE": {FLIGHT_CONDITIONS[k].name: float(holdout_rmse[idxs[k]]) for k in range(5)},
        }

    report = {
        "status": "FITTED_HOLDOUT_EVALUATED",
        "q_div_ratio_surrogate_cap": 1e6,
        "train_count": len(X_tr),
        "holdout_count": len(X_ho),
        "train_ids": ids_tr,
        "holdout_ids": ids_ho,
        "overall_median_loocv_R2": float(np.median(loocv_r2)),
        "overall_median_holdout_R2": float(np.median(holdout_r2)),
        "overall_median_holdout_NRMSE_pct": float(np.median(holdout_nrmse_pct)),
        "key_metrics": key_summary,
    }
    SURROGATE_REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    export_surrogate_and_mass61_to_mat(SURROGATE_NPZ, MASS61_JSON, DOE_DIR / "ch4_static_surrogate.mat")
    return report


def export_surrogate_and_mass61_to_mat(
    surrogate_npz: str | Path,
    mass61_json: str | Path,
    out_mat: str | Path,
) -> Path:
    """Export exact RBFInterpolator coefficients + 61-config 5-group mass table to a single MATLAB .mat file."""
    from scipy.io import savemat

    d = np.load(surrogate_npz, allow_pickle=False)
    X_tr = d["X_tr"]
    Y_tr = d["Y_tr"]
    n_pts, dim = X_tr.shape
    n_t = Y_tr.shape[1]

    # Store per-target RBF coefficients and polynomial powers (max degree 2 in 7D -> 1 + 7 + 28 = 36 terms)
    kernels = [str(k) for k in d["chosen_kernels"]]
    degrees = [int(v) for v in d["chosen_degrees"]]
    smooths = [float(v) for v in d["chosen_smoothings"]]
    use_logs = [int(v) for v in d["chosen_use_log"]] if "chosen_use_log" in d else [0] * n_t

    # Build canonical degree-2 monomial exponent table in 7D (rows: 36 x 7)
    powers_deg2 = [[0] * dim]
    for i in range(dim):
        p = [0] * dim; p[i] = 1; powers_deg2.append(p)
    for i in range(dim):
        for j in range(i, dim):
            p = [0] * dim; p[i] += 1; p[j] += 1; powers_deg2.append(p)
    P2 = np.asarray(powers_deg2, dtype=int)  # (36, 7)

    W_rbf = np.zeros((n_pts, n_t), dtype=float)
    W_poly = np.zeros((len(P2), n_t), dtype=float)
    kernel_code = np.zeros(n_t, dtype=int)  # 0=const, 1=tps, 2=cubic, 3=multiquadric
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
            if not (np.allclose(rbf._shift, X_shift, atol=1e-12) and np.allclose(rbf._scale, X_scale, atol=1e-12)):
                raise RuntimeError(f"Inconsistent RBF shift/scale at target {j}")
        coeffs = np.asarray(rbf._coeffs, dtype=float).ravel()
        W_rbf[:, j] = coeffs[:n_pts]
        # Map rbf.powers into canonical P2 rows
        p_lookup = {tuple(row): idx for idx, row in enumerate(P2.tolist())}
        for r_idx, pw in enumerate(rbf.powers.tolist()):
            W_poly[p_lookup[tuple(pw)], j] = coeffs[n_pts + r_idx]

    # 61-config 5-group bare mass table remapped cleanly to Scheme A [7, 7, 7, 5] mm baseline (x_s=[1,1,1,1] -> 31665.307232 kg)
    m61 = json.loads(Path(mass61_json).read_text(encoding="utf-8"))["records"]
    ids_sorted = sorted(int(k) for k in m61.keys())
    Xm61 = np.array([m61[str(i)]["x_m"] for i in ids_sorted], dtype=float)
    Um61 = _norm_xm(Xm61)
    gnames = ("fixed",) + SIZING_KEYS
    g_scale_vec = np.array([1.0] + [RAW_SCALE_FOR_BASELINE[k] for k in SIZING_KEYS], dtype=float)
    g_mass_raw = np.array([m61["0"]["groups"][g]["mass_kg"] for g in gnames], dtype=float)  # strictly invariant across x_m
    max_mass_drift = max(
        abs(m61[str(mid)]["groups"][g]["mass_kg"] - g_mass_raw[gi])
        for mid in ids_sorted for gi, g in enumerate(gnames)
    )
    if max_mass_drift > 1e-2:
        raise RuntimeError(f"Cross-config 5-group bare mass drift exceeded tolerance: {max_mass_drift:.4e} kg")
    g_mass = g_mass_raw * g_scale_vec
    if abs(float(np.sum(g_mass)) - BARE_MASS_BASE_KG) > 1e-4:
        raise RuntimeError(f"Remapped Scheme A bare mass mismatch: {np.sum(g_mass):.6f} vs {BARE_MASS_BASE_KG:.6f}")
    # Pack 5 groups x (3 cg + 6 symmetric I_origin [xx,yy,zz,xy,xz,yz]) = 45 quantities across 61 configs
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
    # Fit exact smooth thin-plate-spline RBF (smoothing=1e-10) over 61 configs for 45 group geometry entries
    rbf_g = RBFInterpolator(Um61, G61, kernel="thin_plate_spline", degree=1, smoothing=1e-10)
    G_coeffs = np.asarray(rbf_g._coeffs, dtype=float)  # (61+4, 45)
    G_powers = np.asarray(rbf_g.powers, dtype=int)      # (4, 3)
    G_shift = np.asarray(rbf_g._shift, dtype=float).ravel()
    G_scale = np.asarray(rbf_g._scale, dtype=float).ravel()

    savemat(
        str(out_mat),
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
            "target_labels": np.asarray(d["target_labels"], dtype=object),
            "baseline_thickness_mm": np.asarray(BASELINE_THICKNESS_MM, dtype=float),
            "raw_bdf_thickness_mm": np.asarray(RAW_BDF_THICKNESS_MM, dtype=float),
            "bare_mass_base_kg": np.float64(BARE_MASS_BASE_KG),
            "x_ns_doe_ref_m": np.float64(X_NS_DOE_REF_M),
            "morph_lo": np.array([b[0] for b in MORPH_BOUNDS], dtype=float),
            "morph_hi": np.array([b[1] for b in MORPH_BOUNDS], dtype=float),
            "sizing_lo": np.array([b[0] for b in SIZING_BOUNDS], dtype=float),
            "sizing_hi": np.array([b[1] for b in SIZING_BOUNDS], dtype=float),
            "doe_phys_inv_lo": np.array([1.0 / b[1] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float),
            "doe_phys_inv_hi": np.array([1.0 / b[0] for b in DOE_PHYS_THICKNESS_BOUNDS_MM], dtype=float),
            "sizing_inv_lo": np.array(
                [t / b[1] for b, t in zip(DOE_PHYS_THICKNESS_BOUNDS_MM, BASELINE_THICKNESS_MM)], dtype=float
            ),
            "sizing_inv_hi": np.array(
                [t / b[0] for b, t in zip(DOE_PHYS_THICKNESS_BOUNDS_MM, BASELINE_THICKNESS_MM)], dtype=float
            ),
            "Um61": Um61,
            "G_mass": g_mass,
            "G_shift": G_shift,
            "G_scale": G_scale,
            "G_Wrbf": G_coeffs[: len(ids_sorted), :],
            "G_Wpoly": G_coeffs[len(ids_sorted) :, :],
            "G_powers": G_powers,
            "sigma_allow_mpa": np.array([fc.sigma_allow_pa / 1e6 for fc in FLIGHT_CONDITIONS], dtype=float),
            "e_ratios": np.array([fc.e_ratio for fc in FLIGHT_CONDITIONS], dtype=float),
            "machs": np.array([fc.mach for fc in FLIGHT_CONDITIONS], dtype=float),
            "nz_trim": np.array([fc.n_z for fc in FLIGHT_CONDITIONS], dtype=float),
        },
        do_compression=True,
    )
    mass_mat = Path(out_mat).with_name("morph61_5group_mass.mat")
    savemat(str(mass_mat), {"shape_ids": np.asarray(ids_sorted), "x_m": Xm61,
            "group_names": np.asarray(gnames, dtype=object), "G_mass": g_mass,
            "Um61": Um61, "G_shift": G_shift, "G_scale": G_scale,
            "G_Wrbf": G_coeffs[:len(ids_sorted)], "G_Wpoly": G_coeffs[len(ids_sorted):],
            "G_powers": G_powers, "G61": G61}, do_compression=True)
    return Path(out_mat)


class Ch4StaticSurrogate:
    """Fast vectorized evaluator for the fitted 7D (x_m, x_s) static aeroelastic surrogate."""

    def __init__(self, npz_path: str | Path = SURROGATE_NPZ):
        d = np.load(npz_path, allow_pickle=False)
        self.X_tr = d["X_tr"]
        self.Y_tr = d["Y_tr"]
        self.labels = [str(x) for x in d["target_labels"]]
        self.models = []
        use_logs = d["chosen_use_log"] if "chosen_use_log" in d else np.zeros(self.Y_tr.shape[1], dtype=int)
        for j in range(self.Y_tr.shape[1]):
            k = str(d["chosen_kernels"][j])
            deg = int(d["chosen_degrees"][j])
            sm = float(d["chosen_smoothings"][j])
            ul = bool(int(use_logs[j]))
            if k == "constant":
                self.models.append(("const", float(np.mean(self.Y_tr[:, j])), False))
            else:
                yj = np.log(self.Y_tr[:, j]) if ul else self.Y_tr[:, j]
                self.models.append(("rbf", RBFInterpolator(self.X_tr, yj, kernel=k, degree=deg, smoothing=sm, epsilon=1.0), ul))

    def predict_batch(self, X_m: np.ndarray, X_s: np.ndarray) -> np.ndarray:
        """Predict (N, 101) target array for arrays X_m (N, 3) and X_s (N, 4)."""
        U = np.hstack([_norm_xm(np.asarray(X_m, dtype=float)), _norm_xs(np.asarray(X_s, dtype=float))])
        Y = np.zeros((len(U), len(self.models)), dtype=float)
        for j, (kind, mdl, ul) in enumerate(self.models):
            if kind == "const":
                Y[:, j] = mdl
            else:
                v = mdl(U)
                Y[:, j] = np.exp(np.minimum(v, 50.0)) if ul else v
        return Y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--password", default=None)
    args = ap.parse_args()
    if args.postprocess_only and (args.run or getattr(args, "stage1_only", False)):
        ap.error("--postprocess-only cannot be combined with --run/--stage1-only")

    ensure_morph61_5group_mass_table()
    if args.postprocess_only:
        extracted = json.loads((DOE_DIR / "doe100_extracted.json").read_text(encoding="utf-8"))
        rep = fit_and_validate_7d_surrogate(extracted)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return
    plan = build_doe100_plan(DOE_PLAN_JSON)
    if args.stage1_only:
        sample_meta = json.loads((DOE_DIR / "doe_sample_meta.json").read_text(encoding="utf-8"))
        extracted = extract_stage0_and_run_sol101(plan, sample_meta, args.password, run_sol101=args.run)
        rep = fit_and_validate_7d_surrogate(extracted)
        print("=== 7D SURROGATE DOUBLE-BLIND 20-SAMPLE VALIDATION ===")
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return

    jobs, sample_meta = prepare_stage0_doe_decks(plan)
    print(f"Prepared {len(jobs)} DOE Stage-0 Nastran jobs for 100 samples (80 train + 20 double-blind holdout).", flush=True)
    if not args.run:
        return
    args.password = args.password or get_ssh_password()

    res = submit_and_fetch_remote_batch(
        DOE_DIR, "step5_doe_7d_stage0", jobs,
        password=args.password or get_ssh_password(), workers=24, smp=1, memory="10gb",
        download_op2=True, batch_timeout=10800,
    )
    print("DOE Stage-0 status:", json.dumps(res["status"].get("counts", {})), flush=True)
    if res["status"].get("state") != "COMPLETED":
        print(res["run"].get("stdout", "")[-1500:])
        raise SystemExit("DOE Stage-0 had failures.")

    extracted = extract_stage0_and_run_sol101(plan, sample_meta, args.password, run_sol101=True)
    rep = fit_and_validate_7d_surrogate(extracted)
    print("=== 7D SURROGATE DOUBLE-BLIND 20-SAMPLE VALIDATION ===")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
