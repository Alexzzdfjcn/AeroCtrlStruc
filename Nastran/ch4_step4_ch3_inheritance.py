"""Step 4: Static-aeroelastic unretuned inheritance re-evaluation of Chapter 3 strategies (P_F,A^R*, P_F^R*, P_M^R*)
using exact Sculptor 3.8 continuous morphing geometries + 72-thread server Nastran SOL103 / GAF / SOL144 / SOL101.

CLI (all optional, no aliases): --run (flag, default False) authorizes local
Sculptor and remote Nastran; --stage1-only (flag, False) reads stage-0 metadata,
extracts metrics and prepares SOL101, running it only with --run;
--postprocess-only (flag, False) reads existing native outputs without solving;
--password (str, None) overrides MA37B_SSH_PASSWORD then CH4_SSH_PASSWORD.
--postprocess-only is mutually exclusive with --run and --stage1-only.
No arguments prepare all seven inherited RT configs in INHERIT_DIR, requiring
existing native Sculptor geometry for the six continuous configs. No menu,
Mach filter, retry/force switch or additional solver settings are exposed.
RT handoff JSON and strategy CSV are read-only; hardware and trim states must
agree. Run as python -m Nastran.ch4_step4_ch3_inheritance [flags]. Existing
matching native jobs may be reused after checks; failed jobs retain their status.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from Nastran.ch4_aero_static import (
    build_aero_model_for_case,
    build_maneuver_nodal_forces,
    compute_piston_theory_static_q,
    find_gaf_op4_for_mach_k,
    parse_sol101_stress_and_tip,
    prepare_sol101_maneuver_stress_deck,
    prepare_sol103_deck,
    prepare_sol144_verification_deck,
    prepare_static_gaf_deck,
    project_nastran_gaf_to_physical,
    solve_static_aeroelastic_point,
)
from Nastran.ch4_config import (
    get_ssh_password, load_ch3_strategies_with_trim, MORPH_KEYS,
    BARE_MASS_BASE_KG,
    BASE_KNEE_BDF,
    BASE_KNEE_MSH,
    BASELINE_THICKNESS_MM,
    CAERO_SUBDIVISION_DEFAULT,
    CH3_HANDOFF_JSON,
    CH4_OUTPUT_ROOT,
    FLIGHT_CONDITIONS,
    MANEUVER_LOAD_FACTOR,
    MORPH_DOE_61_CBAERO_CSV,
)
from Nastran.ch4_remote import submit_and_fetch_remote_batch
from Nastran.ch4_step3_baseline_verify import (
    VERIFY_DIR,
    _extract_phi_monitors,
    extract_sol144_tip_and_stress,
)
from Nastran.ch4_structure import (
    generate_continuous_morph_geometry_and_structure,
    prepare_sized_mounted_structure,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

INHERIT_DIR = CH4_OUTPUT_ROOT / "step4_ch3_inheritance"
X_S0 = {"wi": 1.0, "wo": 1.0, "tail": 1.0, "wr": 1.0}


def load_ch3_strategies() -> dict[str, Any]:
    return load_ch3_strategies_with_trim()


def _m00_refs() -> dict[str, float]:
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as f:
        r0 = next(r for r in csv.DictReader(f) if int(r["shape_id"]) == 0)
    return {"sref": float(r0["sref"]), "cref": float(r0["cref"]), "bref": float(r0["bref"])}


def build_unique_inherited_configs(ch3: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect M00_ref + the 6 unique continuous morphing configurations from P_F^R* (Knee) and P_M^R* (Knee)."""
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
        }
    ]
    # 1. P_F^R* (Knee): shared across all 5 Machs
    xm_pf = pf[0]["x_m"]
    configs.append(
        {
            "name": "PF_R_star",
            "strategy": "P_F_R_star_knee",
            "is_m00": False,
            "x_m": [float(xm_pf[k]) for k in MORPH_KEYS],
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_ch3": {float(r["Mach"]): r for r in pf},
        }
    )
    # 2. P_M^R* (Knee): 5 per-Mach continuous morphing configs
    for row in pm:
        ma = float(row["Mach"])
        fc = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        xm = row["x_m"]
        configs.append(
            {
                "name": f"PM_R_star_{fc.name}",
                "strategy": "P_M_R_star_knee",
                "is_m00": False,
                "x_m": [float(xm[k]) for k in MORPH_KEYS],
                "machs": [ma],
                "per_mach_ch3": {ma: row},
            }
        )
    return configs


def prepare_stage0_geometries_and_nastran(
    configs: list[dict[str, Any]],
    x_ns_ref_m: float,
    *, allow_run: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run local Sculptor 3.8 + FromFrozenMap for M00_ref + 6 continuous configs at exact x_w^R*, then build SOL103/GAF/SOL144 decks."""
    INHERIT_DIR.mkdir(parents=True, exist_ok=True)
    refs = _m00_refs()
    jobs: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
        "x_ns_ref_m": float(x_ns_ref_m),
        "refs": refs,
        "configs": {},
    }

    for cfg in configs:
        name = cfg["name"]
        cdir = INHERIT_DIR / name
        cdir.mkdir(parents=True, exist_ok=True)
        if cfg.get("is_m00"):
            surf_msh = str(BASE_KNEE_MSH)
            src_bdf = str(BASE_KNEE_BDF)
            surf_err = 0.0
        else:
            geom_dir = cdir / "sculptor_geom"
            print(f"[Sculptor+Map] Generating exact continuous config {name}: x_m={cfg['x_m']}", flush=True)
            ginfo = generate_continuous_morph_geometry_and_structure(name, cfg["x_m"], geom_dir, allow_run=allow_run)
            surf_msh = ginfo["surface_msh"]
            src_bdf = ginfo["structure_bdf"]
            surf_err = ginfo["surface_map_max_error_m"]

        sinfo = prepare_sized_mounted_structure(
            src_bdf, X_S0, x_ns_ref_m, cdir / "structure.bdf"
        )
        aero = build_aero_model_for_case(
            surf_msh, cdir / "structure.bdf", cdir / "aero_sub3",
            sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
            cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
            subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")

        prepare_sol103_deck(cdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        jobs.append({"id": f"{name}_sol103", "rel_dir": f"{name}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})

        machs = cfg["machs"]
        if 0.6 in machs:
            fc0 = FLIGHT_CONDITIONS[0]
            prepare_static_gaf_deck(
                cdir / "gaf_dlm", "../structure.bdf", "../aero_sub3/aero.bdf",
                machs=[0.6], cref=refs["cref"], rho=fc0.rho_kg_m3, speed=fc0.speed_m_s,
                d1=cache["D1JE_dlm"], d2=cache["D2JE_dlm"], uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            jobs.append({"id": f"{name}_gaf_dlm", "rel_dir": f"{name}/gaf_dlm", "bdf": "main_sol145.bdf", "stage": 0,
                         "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
            prepare_sol144_verification_deck(
                cdir / "sol144_Ma0p6", "../structure.bdf", "../aero_sub3/aero.bdf", aero["caero"],
                mach=fc0.mach, q_pa=fc0.q_pa, cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                uses_nsm_19103=sinfo["uses_nsm_19103"], e_ratio=fc0.e_ratio, n_z=fc0.n_z,
            )
            jobs.append({"id": f"{name}_sol144_Ma0p6", "rel_dir": f"{name}/sol144_Ma0p6", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        sup_machs = [m for m in machs if m in (1.4, 4.0)]
        if sup_machs:
            fc_s = next(c for c in FLIGHT_CONDITIONS if c.mach == sup_machs[0])
            prepare_static_gaf_deck(
                cdir / "gaf_z51", "../structure.bdf", "../aero_sub3/aero.bdf",
                machs=sup_machs, cref=refs["cref"], rho=fc_s.rho_kg_m3, speed=fc_s.speed_m_s,
                d1=cache["D1JE_z51"], d2=cache["D2JE_z51"], uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            req_op4 = ["native_basis.op4"] + [f"gaf_{i:03d}.op4" for i in range(1, 2 * len(sup_machs) + 1)]
            jobs.append({"id": f"{name}_gaf_z51", "rel_dir": f"{name}/gaf_z51", "bdf": "main_sol145.bdf", "stage": 0, "required_outputs": req_op4})
            for ma in sup_machs:
                fc_m = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
                prepare_sol144_verification_deck(
                    cdir / f"sol144_{fc_m.name}", "../structure.bdf", "../aero_sub3/aero.bdf", aero["caero"],
                    mach=fc_m.mach, q_pa=fc_m.q_pa, cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"], e_ratio=fc_m.e_ratio, n_z=fc_m.n_z,
                )
                jobs.append({"id": f"{name}_sol144_{fc_m.name}", "rel_dir": f"{name}/sol144_{fc_m.name}", "bdf": "main_sol144.bdf", "stage": 0, "required_outputs": [".op2"]})

        meta["configs"][name] = {
            "x_m": cfg["x_m"],
            "strategy": cfg["strategy"],
            "machs": machs,
            "surface_map_max_error_m": surf_err,
            "uses_nsm_19103": sinfo["uses_nsm_19103"],
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "box_count": aero["box_count"],
            "per_mach_ch3": {str(k): v for k, v in cfg["per_mach_ch3"].items()},
        }

    (INHERIT_DIR / "step4_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jobs, meta


def evaluate_and_prepare_sol101(meta: dict[str, Any], password: str, *, run_sol101: bool = True) -> dict[str, Any]:
    """Compute modal static aeroelastic metrics + run 2.5g SOL101 maneuver stress across M00_ref, PF_R*, PM_R*."""
    refs = meta["refs"]
    sol101_jobs: list[dict[str, Any]] = []
    modal_store: dict[str, Any] = {}

    all_entries = []
    for name, cinfo in meta["configs"].items():
        all_entries.append(
            {
                "name": name,
                "cdir": INHERIT_DIR / name,
                "aero_sub": "aero_sub3",
                "gaf_dlm": "gaf_dlm",
                "gaf_z51": "gaf_z51",
                "sol144_tpl": "sol144_{fc}",
                "uses_nsm_19103": cinfo["uses_nsm_19103"],
                "machs": cinfo["machs"],
                "info": cinfo,
                "per_mach_ch3": {float(k): v for k, v in cinfo["per_mach_ch3"].items()},
            }
        )

    for entry in all_entries:
        name = entry["name"]
        cdir: Path = entry["cdir"]
        cinfo = entry["info"]
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        monitors = cinfo["monitors"]
        sol103_bdf = cdir / "sol103" / "main_sol103.bdf"
        sol103_op2 = cdir / "sol103" / "main_sol103.op2"
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        aero_cache = np.load(cdir / entry["aero_sub"] / "aero_geometry_cache.npz")

        # Extract SOL103 eigenvectors for monitors & skin (needed for Piston Theory & tip recovery)
        from pyNastran.op2.op2 import read_op2
        op2 = read_op2(str(sol103_op2), include_results=["eigenvectors"], build_dataframe=False, debug=False)
        table = next(iter(op2.eigenvectors.values()))
        lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
        n_e = 24
        eigs = np.asarray(table.data[6 : 6 + n_e], dtype=float)
        k_ee_e0 = np.diag(np.asarray(table.eigns[6 : 6 + n_e], dtype=float))
        freq_e0 = np.sqrt(np.maximum(np.diag(k_ee_e0), 0.0)) / (2.0 * math.pi)
        phi_mon = _extract_phi_monitors(eigs, lookup, monitors)
        tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
        b_half = monitors["b_half_ref_m"]

        skin_nids = sorted({int(n) for e in struct.elements.values() if e.type == "CTRIA3" and e.pid in range(1, 13) for n in e.node_ids})
        skin_xyz = np.array([struct.nodes[n].xyz for n in skin_nids], dtype=float)
        phi_skin = np.transpose(eigs[:, [lookup[n] for n in skin_nids], :3], (1, 2, 0))

        # Project available Nastran GAFs
        q_by_mach = {}
        if 0.6 in entry["machs"]:
            p_dlm = project_nastran_gaf_to_physical(
                sol103_bdf, sol103_op2,
                cdir / entry["gaf_dlm"] / "native_basis.op4",
                find_gaf_op4_for_mach_k(cdir / entry["gaf_dlm"], 0.6, 1.0e-5), cg,
            )
            q_by_mach[0.6] = p_dlm["Q_phys"]
        for ma in (1.4, 4.0):
            if ma in entry["machs"]:
                p_z = project_nastran_gaf_to_physical(
                    sol103_bdf, sol103_op2,
                    cdir / entry["gaf_z51"] / "native_basis.op4",
                    find_gaf_op4_for_mach_k(cdir / entry["gaf_z51"], ma, 1.0e-5), cg,
                )
                q_by_mach[ma] = p_z["Q_phys"]

        per_mach_out = {}
        sol101_subcases = []
        sol101_eratios = []
        for ma in entry["machs"]:
            fc = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
            rig = entry["per_mach_ch3"][ma]
            a_trim = math.radians(float(rig["trim_alpha_deg"]))
            de_trim = math.radians(float(rig["trim_elevator_deg"]))
            if fc.aero_method == "piston":
                pt = compute_piston_theory_static_q(
                    aero_cache["centers"], aero_cache["normals"], aero_cache["areas"],
                    aero_cache["components"], phi_skin, skin_xyz, cg,
                    aero_cache["D1JE_z51"], mach=fc.mach, alpha_ref_rad=a_trim,
                )
                q_phys = pt["Q_phys"]
            else:
                q_phys = q_by_mach[ma]

            res = solve_static_aeroelastic_point(
                q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
                alpha_trim_rad=a_trim, de_trim_rad=de_trim,
                da_trim_rad=math.radians(rig["trim_aileron_deg"]), dr_trim_rad=math.radians(rig["trim_rudder_deg"]),
                phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
            )
            # Check native SOL144 alpha=5 deg comparison if available
            s144_dir = cdir / entry["sol144_tpl"].format(fc=fc.name)
            if (s144_dir / "main_sol144.op2").is_file():
                tip3 = extract_sol144_tip_and_stress(s144_dir / "main_sol144.op2", monitors, subcase_id=3)
                res_a5 = solve_static_aeroelastic_point(
                    q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                    sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
                    alpha_trim_rad=math.radians(5.0), de_trim_rad=0.0,
                    phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
                )
                w144 = 1000.0 * tip3.get("max_abs_w_tip_m", 0.0)
                wmod = 1000.0 * res_a5["tip"]["max_abs_w_tip_m"]
                res["sol144_a5_verify"] = {
                    "w_sol144_mm": w144, "w_modal_mm": wmod,
                    "rel_diff_pct": 100.0 * abs(w144 - wmod) / max(w144, 1e-6),
                }

            # Prepare 2.5g maneuver nodal forces for SOL101
            cl_a_flex = float(-(res["dC_rig_caero_alpha"][2] + res["dC_el_alpha"][2]))
            cl_de_flex = float(-(res["dC_rig_caero_de"][2] + res["dC_el_de"][2]))
            fnodes = build_maneuver_nodal_forces(
                struct, aero_cache, mach=fc.mach, q_pa=fc.q_pa, n_z_trim=fc.n_z,
                total_mass_kg=cinfo["mass_properties"]["total_mass_kg"],
                alpha_trim_rad=a_trim, de_trim_rad=de_trim,
                cl_caero_flex_per_rad=cl_a_flex, cl_de_caero_flex_per_rad=cl_de_flex,
                sref=refs["sref"], maneuver_factor=MANEUVER_LOAD_FACTOR,
            )
            sol101_subcases.append({"label": f"{name}_{fc.name}_2p5g", "forces_by_nid": fnodes, "fc_name": fc.name})
            sol101_eratios.append(fc.e_ratio)
            per_mach_out[fc.name] = res

        # Write SOL101 stress deck into INHERIT_DIR/<name>/sol101_2p5g
        s101_dir = INHERIT_DIR / name / "sol101_2p5g"
        s101_dir.mkdir(parents=True, exist_ok=True)
        # Ensure structure.bdf exists locally in INHERIT_DIR/<name>/ (for M00_ref copy once)
        if name == "M00_ref" and not (INHERIT_DIR / "M00_ref" / "structure.bdf").is_file():
            import shutil
            (INHERIT_DIR / "M00_ref").mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdir / "structure.bdf", INHERIT_DIR / "M00_ref" / "structure.bdf")
        prepare_sol101_maneuver_stress_deck(
            s101_dir, "../structure.bdf", struct, sol101_subcases, uses_nsm_19103=entry["uses_nsm_19103"]
        )
        sol101_jobs.append({"id": f"{name}_sol101_2p5g", "rel_dir": f"{name}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})
        modal_store[name] = {
            "freq_hz_E0_first6": freq_e0[:6].tolist(),
            "per_mach": per_mach_out,
            "sol101_subcases": [s["fc_name"] for s in sol101_subcases],
            "sol101_eratios": sol101_eratios,
            "monitors": monitors,
            "eid_to_pid": {int(eid): int(e.pid) for eid, e in struct.elements.items() if e.type == "CTRIA3"},
        }

    if run_sol101 and sol101_jobs:
        print(f"Submitting {len(sol101_jobs)} 2.5g SOL101 stress jobs to server...", flush=True)
        b101 = submit_and_fetch_remote_batch(
            INHERIT_DIR, "step4_7775_inheritance_sol101", sol101_jobs,
            password=password, workers=min(16, len(sol101_jobs)), smp=1, memory="10gb",
            download_op2=True, batch_timeout=1800,
        )
        print("SOL101 batch status:", json.dumps(b101["status"].get("counts", {})), flush=True)
        if b101["status"].get("state") != "COMPLETED":
            raise RuntimeError(f"Step 4 SOL101 batch failed: {b101['run'].get('stdout', '')[-1200:]}")

    # Parse 2.5g SOL101 stresses by lifting-surface PID group (p99.5 avoids <0.5% RBE3 sliver singularities)
    for name, mdata in modal_store.items():
        op2_p = INHERIT_DIR / name / "sol101_2p5g" / "main_sol101.op2"
        if not op2_p.is_file():
            continue
        from pyNastran.op2.op2 import read_op2
        op2 = read_op2(str(op2_p), include_results=["displacements", "stress.ctria3_stress"], build_dataframe=False, debug=False)
        eid_pid = mdata["eid_to_pid"]
        for sc_idx, (fc_name, e_rat) in enumerate(zip(mdata["sol101_subcases"], mdata["sol101_eratios"]), start=1):
            st = op2.op2_results.stress.ctria3_stress[sc_idx]
            vm = np.abs(np.asarray(st.data[0, :, 7], dtype=float)) / 1e6
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            grp_stress = {}
            for gkey, pids in (("wi", {6, 10}), ("wo", {4, 8}), ("tail", {5, 9}), ("wr", {13000009, 13000010})):
                mask = np.array([eid_pid.get(int(e), -1) in pids for e in eids], dtype=bool)
                gvals = vm[mask]
                grp_stress[gkey] = {
                    "p995_mpa": float(np.percentile(gvals, 99.5)) if len(gvals) else 0.0,
                    "max_mpa": float(np.max(gvals)) if len(gvals) else 0.0,
                }
            fc = next(c for c in FLIGHT_CONDITIONS if c.name == fc_name)
            sigma_p995_max = max(v["p995_mpa"] for v in grp_stress.values())
            mdata["per_mach"][fc_name]["maneuver_2p5g_stress"] = {
                "sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                "lifting_surface_max_p995_mpa": sigma_p995_max,
                "stress_ratio_p995": sigma_p995_max / (fc.sigma_allow_pa / 1e6),
                "by_group": grp_stress,
            }
        del mdata["eid_to_pid"]

    summary = {"status": "PASS", "configs": modal_store}
    (INHERIT_DIR / "step4_inheritance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--postprocess-only", action="store_true")
    ap.add_argument("--password", default=None)
    args = ap.parse_args()
    if args.postprocess_only and (args.run or getattr(args, "stage1_only", False)):
        ap.error("--postprocess-only cannot be combined with --run/--stage1-only")

    ch3 = load_ch3_strategies()
    x_ns_ref_m = float(ch3["hardware"]["x_ns_basic_m"][0])
    configs = build_unique_inherited_configs(ch3)
    if args.postprocess_only or args.stage1_only:
        meta = json.loads((INHERIT_DIR / "step4_meta.json").read_text(encoding="utf-8"))
        summary = evaluate_and_prepare_sol101(meta, args.password, run_sol101=bool(args.stage1_only and args.run))
    else:
        jobs, meta = prepare_stage0_geometries_and_nastran(configs, x_ns_ref_m, allow_run=args.run)
        print(f"Prepared {len(jobs)} Step 4 Scheme-A [7,7,7,5] Stage-0 Nastran jobs (x_w^R*={x_ns_ref_m:.4f} m).", flush=True)
        if not args.run:
            return
        args.password = args.password or get_ssh_password()
        res = submit_and_fetch_remote_batch(
            INHERIT_DIR, "step4_7775_inheritance", jobs,
            password=args.password or get_ssh_password(), workers=24, smp=1, memory="10gb",
            download_op2=True, batch_timeout=3600,
        )
        print("Step 4 Stage-0 status:", json.dumps(res["status"].get("counts", {})), flush=True)
        if res["status"].get("state") != "COMPLETED":
            print(res["run"].get("stdout", "")[-1500:])
            raise SystemExit("Step 4 Stage-0 had failures.")
        summary = evaluate_and_prepare_sol101(meta, args.password, run_sol101=True)

    for name, d in summary["configs"].items():
        print(f"=== {name} (f1..3={[round(x,2) for x in d['freq_hz_E0_first6'][:3]]} Hz) ===")
        for fc_name, r in d["per_mach"].items():
            s = r.get("maneuver_2p5g_stress", {})
            v144 = r.get("sol144_a5_verify", {})
            vstr = f" | SOL144_diff={v144['rel_diff_pct']:.2f}%" if v144 else ""
            print(
                f"  {fc_name:6s}: eta_de={r['eta_de_caero']:.4f}, eta_da={r['eta_da_caero']:.4f}, "
                f"dSM={r['delta_SM_el']:+.5f}, w_tip={1000*r['tip']['max_abs_w_tip_m']:5.1f}mm "
                f"(J_S={r['tip']['J_S_k']:.4f}), tw={r['tip']['max_abs_twist_deg']:.3f}deg, "
                f"2.5g_p995={s.get('lifting_surface_max_p995_mpa',0):5.1f}/{s.get('sigma_allow_mpa',0):5.1f}MPa{vstr}"
            )


if __name__ == "__main__":
    main()
