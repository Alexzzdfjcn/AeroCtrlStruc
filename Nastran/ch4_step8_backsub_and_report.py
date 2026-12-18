"""MA37B_RT Step 8: native backsubstitution, 300-DPI figures and VNote report.

No interactive menu. Run as python -m Nastran.ch4_step8_backsub_and_report.
All flags are optional and scalar (no aliases except -h/--help). Repeated
boolean flags are idempotent; repeated --password uses the last value:
  --run               Generate geometry (allow_run=True), run remote Stage-0
                      SOL103/GAF/SOL144, Stage-1 SOL101, MATLAB replay and reports.
  --stage1-only       Reuse step8_meta.json and Stage-0 outputs; run Stage-1
                      SOL101, MATLAB replay, figures and reports.
  --postprocess-only  Reuse Stage-0 AND SOL101 outputs; local extraction, MATLAB
                      replay, figures and reports; no remote execution.
  --plots-only        Reuse Step 8 summary and trajectory CSV; figures/reports only.
These four flags are mutually exclusive; --postprocess-only --run is invalid.
Generated replay JSON explicitly enables allow_native_edge_retune: failed R1
controllers may change weights on the frozen native plant; both initial and
adopted diagnostics are retained. --plots-only only reads existing diagnostics.
No mode flag: prepare Stage-0 inputs, reuse existing geometry (allow_run=False),
then exit; missing mapped geometry raises instead of launching Sculptor.
  --password TEXT     SSH credential, default None. Remote calls resolve
                      password or get_ssh_password(): MA37B_SSH_PASSWORD before
                      CH4_SSH_PASSWORD. Never needed by local-only modes.
Fixed paths from ch4_config: CH4_OUTPUT_ROOT/step8_backsubstitution and
CH4_OUTPUT_ROOT/results_analysis; repeat runs update matching files, no archive
or automatic retry. Relative upstream paths follow ch4_config, not CLI options.
Exit codes: 0 completed/requested preparation, 2 argparse usage error,
1 uncaught I/O/schema/solver/MATLAB/geometry-layout failure. Numerical feasibility
is recorded separately in the handoff; successful generation is not acceptance.
See docs/ch4_static_aeroelastic.md for prerequisites and ready-to-run commands.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Nastran.ch4_aero_static import (
    build_aero_model_for_case,
    build_maneuver_nodal_forces,
    compute_piston_theory_static_q,
    find_gaf_op4_for_mach_k,
    prepare_sol101_maneuver_stress_deck,
    prepare_sol103_deck,
    prepare_sol144_verification_deck,
    prepare_static_gaf_deck,
    project_nastran_gaf_to_physical,
    solve_static_aeroelastic_point,
)
from Nastran.ch4_config import (
    BARE_MASS_BASE_KG,
    BASE_KNEE_BDF,
    BASE_KNEE_MSH,
    BASELINE_THICKNESS_MM,
    CAERO_SUBDIVISION_DEFAULT,
    CH3_HANDOFF_JSON,
    CH4_OUTPUT_ROOT,
    FLIGHT_CONDITIONS,
    GROUP_BASE_MASS_KG,
    MANEUVER_LOAD_FACTOR,
    MASS_NS_KG,
    MORPH_DOE_61_CBAERO_CSV,
    SIZING_KEYS,
    get_ssh_password,
)
from Nastran.ch4_remote import submit_and_fetch_remote_batch
from Nastran.ch4_step3_baseline_verify import _extract_phi_monitors, extract_sol144_tip_and_stress
from Nastran.ch4_structure import (
    generate_continuous_morph_geometry_and_structure,
    prepare_sized_mounted_structure,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

BACKSUB_DIR = CH4_OUTPUT_ROOT / "step8_backsubstitution"
RESULTS_DIR = CH4_OUTPUT_ROOT / "results_analysis"
STEP3_DIR = CH4_OUTPUT_ROOT / "step3_baseline_verify"
STEP4_DIR = CH4_OUTPUT_ROOT / "step4_ch3_inheritance"
STEP5_DIR = CH4_OUTPUT_ROOT / "step5_doe_7d"
STEP67_DIR = CH4_OUTPUT_ROOT / "step6_7_coopt"
MATLAB_BIN = Path(r"D:\Program Files\MATLAB\R2026b\bin\matlab.exe")


def _m00_refs() -> dict[str, float]:
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as f:
        r0 = next(r for r in csv.DictReader(f) if int(r["shape_id"]) == 0)
    return {"sref": float(r0["sref"]), "cref": float(r0["cref"]), "bref": float(r0["bref"])}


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


def _xs_list_to_dict(xs_vec: list[float]) -> dict[str, float]:
    return {k: float(v) for k, v in zip(SIZING_KEYS, xs_vec)}


def build_adopted_backsub_configs(coopt: dict[str, Any]) -> tuple[dict[str, float], float, list[dict[str, Any]]]:
    """Collect the 7 exact continuous configurations on adopted hardware (x_s^S*, x_w^S*):
    M00_ref_S, PF_S_star, and 5 per-Mach PM_S_star configs.
    """
    hw = coopt["hardware_joint"]["knee"]
    xs_star = _xs_list_to_dict(hw["x_s"])
    xns_star = float(hw["x_ns"])

    m00_pm = coopt["m00_on_S_hardware"]["per_mach"]
    pf_pm = coopt["coopt_joint"]["PF_knee"]["per_mach"]
    pm_pm = coopt["coopt_joint"]["PM_knee"]["per_mach"]

    configs = [
        {
            "name": "M00_ref_S",
            "strategy": "M00_ref_on_S",
            "is_m00": True,
            "x_m": [0.0, 0.0, 0.0],
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_surr": {float(r["Mach"]): r for r in m00_pm},
        },
        {
            "name": "PF_S_star",
            "strategy": "P_F_S_star_knee",
            "is_m00": False,
            "x_m": [float(v) for v in pf_pm[0]["x_m"]],
            "machs": [0.6, 1.4, 4.0, 8.0, 12.0],
            "per_mach_surr": {float(r["Mach"]): r for r in pf_pm},
        },
    ]
    for row in pm_pm:
        ma = float(row["Mach"])
        fc = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
        configs.append(
            {
                "name": f"PM_S_star_{fc.name}",
                "strategy": "P_M_S_star_knee",
                "is_m00": False,
                "x_m": [float(v) for v in row["x_m"]],
                "machs": [ma],
                "per_mach_surr": {ma: row},
            }
        )
    return xs_star, xns_star, configs


def prepare_and_run_stage0_backsub(
    xs_star: dict[str, float],
    xns_star: float,
    configs: list[dict[str, Any]],
    password: str,
    *,
    run_remote: bool = True,
) -> dict[str, Any]:
    """Build exact Sculptor geometries, mount (x_s^S*, x_w^S*), and run Stage-0 SOL103/GAF/SOL144 on server."""
    from Nastran.reference_material_mass import reference_element_masses

    BACKSUB_DIR.mkdir(parents=True, exist_ok=True)
    refs = _m00_refs()
    jobs: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"refs": refs, "x_s_star": xs_star, "x_ns_star_m": xns_star, "configs": {}}

    # Cache M00_ref baseline BDF and reference element masses ONCE for fast Sculptor mapping!
    ref_model = read_bdf_no_xref(BASE_KNEE_BDF)
    ref_masses = reference_element_masses(ref_model)

    for cfg in configs:
        name = cfg["name"]
        cdir = BACKSUB_DIR / name
        cdir.mkdir(parents=True, exist_ok=True)
        if cfg["is_m00"]:
            surf_msh = str(BASE_KNEE_MSH)
            src_bdf = str(BASE_KNEE_BDF)
            surf_err = 0.0
            sinfo = prepare_sized_mounted_structure(
                src_bdf, xs_star, xns_star, cdir / "structure.bdf", base_model=ref_model
            )
        else:
            print(f"[Step 8 Sculptor+Map] Generating exact continuous {name}: x_m={cfg['x_m']}", flush=True)
            ginfo = generate_continuous_morph_geometry_and_structure(
                name, cfg["x_m"], cdir / "sculptor_geom", ref_model=ref_model, ref_masses=ref_masses, allow_run=run_remote
            )
            surf_msh = ginfo["surface_msh"]
            src_bdf = ginfo["structure_bdf"]
            surf_err = ginfo["surface_map_max_error_m"]
            sinfo = prepare_sized_mounted_structure(src_bdf, xs_star, xns_star, cdir / "structure.bdf")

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
            "mount": sinfo["mount"],
            "box_count": aero["box_count"],
            "per_mach_surr": {str(k): v for k, v in cfg["per_mach_surr"].items()},
        }

    (BACKSUB_DIR / "step8_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if run_remote:
        print(f"[Step 8] Submitting {len(jobs)} Stage-0 native backsubstitution jobs (workers=24, smp=1)...", flush=True)
        res = submit_and_fetch_remote_batch(
            BACKSUB_DIR, "step8_rt_7775_backsub_stage0", jobs,
            password=password or get_ssh_password(), workers=24, smp=1, memory="10gb",
            download_op2=True, batch_timeout=3600,
        )
        print("[Step 8] Stage-0 status:", json.dumps(res["status"].get("counts", {})), flush=True)
        if res["status"].get("state") != "COMPLETED":
            raise RuntimeError(f"Step 8 Stage-0 failed: {res['run'].get('stdout', '')[-1200:]}")
    return meta


def postprocess_backsub_and_closedloop(
    meta: dict[str, Any],
    password: str,
    *,
    run_sol101: bool = True,
) -> dict[str, Any]:
    """Extract native Stage-0 elastic operators, run 2.5g SOL101 stresses, and run MATLAB native closed-loop replay."""
    from pyNastran.op2.op2 import read_op2

    refs = meta["refs"]
    sol101_jobs: list[dict[str, Any]] = []
    native_store: dict[str, Any] = {}
    matlab_replay_inputs: dict[str, list[dict[str, Any]]] = {
        "M00_ref_on_S": [],
        "P_F_S_star_knee": [],
        "P_M_S_star_knee": [],
    }

    for name, cinfo in meta["configs"].items():
        cdir = BACKSUB_DIR / name
        cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
        monitors = cinfo["monitors"]
        sol103_bdf = cdir / "sol103" / "main_sol103.bdf"
        sol103_op2 = cdir / "sol103" / "main_sol103.op2"
        struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
        aero_cache = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")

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

        q_by_mach = {}
        if 0.6 in cinfo["machs"]:
            p_dlm = project_nastran_gaf_to_physical(
                sol103_bdf, sol103_op2,
                cdir / "gaf_dlm" / "native_basis.op4",
                find_gaf_op4_for_mach_k(cdir / "gaf_dlm", 0.6, 1.0e-5), cg,
            )
            q_by_mach[0.6] = p_dlm["Q_phys"]
        for ma in (1.4, 4.0):
            if ma in cinfo["machs"]:
                p_z = project_nastran_gaf_to_physical(
                    sol103_bdf, sol103_op2,
                    cdir / "gaf_z51" / "native_basis.op4",
                    find_gaf_op4_for_mach_k(cdir / "gaf_z51", ma, 1.0e-5), cg,
                )
                q_by_mach[ma] = p_z["Q_phys"]

        per_mach_out = {}
        sol101_subcases = []
        for ma in cinfo["machs"]:
            fc = next(c for c in FLIGHT_CONDITIONS if abs(c.mach - ma) < 1e-6)
            surr_row = cinfo["per_mach_surr"][str(ma)]
            a_trim = math.radians(float(surr_row["trim_alpha_deg"]))
            de_trim = math.radians(float(surr_row["trim_elevator_deg"]))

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
                da_trim_rad=math.radians(float(surr_row.get("trim_aileron_deg", 0.0))),
                dr_trim_rad=math.radians(float(surr_row.get("trim_rudder_deg", 0.0))),
                phi_monitors=phi_mon, tip_chords=tip_chords,
                tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
            )

            s144_dir = cdir / f"sol144_{fc.name}"
            if (s144_dir / "main_sol144.op2").is_file():
                tip3 = extract_sol144_tip_and_stress(s144_dir / "main_sol144.op2", monitors, subcase_id=3)
                res_a5 = solve_static_aeroelastic_point(
                    q_phys, k_ee_e0, q_pa=fc.q_pa, e_ratio=fc.e_ratio,
                    sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
                    alpha_trim_rad=math.radians(5.0), de_trim_rad=0.0,
                    da_trim_rad=math.radians(float(surr_row.get("trim_aileron_deg", 0.0))),
                    dr_trim_rad=math.radians(float(surr_row.get("trim_rudder_deg", 0.0))),
                    phi_monitors=phi_mon, tip_chords=tip_chords,
                    tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
                )
                w144 = 1000.0 * tip3.get("max_abs_w_tip_m", 0.0)
                wmod = 1000.0 * res_a5["tip"]["max_abs_w_tip_m"]
                res["sol144_a5_verify"] = {
                    "w_sol144_mm": w144, "w_modal_mm": wmod,
                    "rel_diff_pct": 100.0 * abs(w144 - wmod) / max(w144, 1e-6),
                }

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
            per_mach_out[fc.name] = res

            matlab_replay_inputs[cinfo["strategy"]].append(
                {
                    "Mach": fc.mach,
                    "x_ns_m": float(meta["x_ns_star_m"]),
                    "x_m": cinfo["x_m"],
                    "weights": [float(v) for v in surr_row["weights"]],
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
            )

        prepare_sol101_maneuver_stress_deck(
            cdir / "sol101_2p5g", "../structure.bdf", struct, sol101_subcases,
            uses_nsm_19103=cinfo["uses_nsm_19103"],
        )
        sol101_jobs.append({"id": f"{name}_sol101_2p5g", "rel_dir": f"{name}/sol101_2p5g", "bdf": "main_sol101.bdf", "stage": 0, "required_outputs": [".op2"]})
        native_store[name] = {
            "strategy": cinfo["strategy"],
            "x_m": cinfo["x_m"],
            "mass_properties": cinfo["mass_properties"],
            "freq_hz_E0_first6": freq_e0[:6].tolist(),
            "per_mach": per_mach_out,
            "sol101_subcases": [s["fc_name"] for s in sol101_subcases],
            "eid_to_pid": {int(eid): int(e.pid) for eid, e in struct.elements.items() if e.type == "CTRIA3"},
        }

    if run_sol101 and sol101_jobs:
        print(f"[Step 8] Submitting {len(sol101_jobs)} 2.5g SOL101 stress backsubstitution jobs...", flush=True)
        b101 = submit_and_fetch_remote_batch(
            BACKSUB_DIR, "step8_rt_7775_backsub_sol101", sol101_jobs,
            password=password or get_ssh_password(), workers=24, smp=1, memory="10gb",
            download_op2=True, batch_timeout=1800,
        )
        print("[Step 8] SOL101 status:", json.dumps(b101["status"].get("counts", {})), flush=True)
        if b101["status"].get("state") != "COMPLETED":
            raise RuntimeError(f"Step 8 SOL101 failed: {b101['run'].get('stdout', '')[-1200:]}")

    for name, mdata in native_store.items():
        op2_p = BACKSUB_DIR / name / "sol101_2p5g" / "main_sol101.op2"
        op2 = read_op2(str(op2_p), include_results=["stress.ctria3_stress"], build_dataframe=False, debug=False)
        eid_pid = mdata["eid_to_pid"]
        for sc_idx, fc_name in enumerate(mdata["sol101_subcases"], start=1):
            st = op2.op2_results.stress.ctria3_stress[sc_idx]
            vm = np.abs(np.asarray(st.data[0, :, 7], dtype=float)) / 1e6
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            grp = {}
            for gkey, pids in (("wi", {6, 10}), ("wo", {4, 8}), ("tail", {5, 9}), ("wr", {13000009, 13000010})):
                mask = np.array([eid_pid.get(int(e), -1) in pids for e in eids], dtype=bool)
                grp[gkey] = float(np.percentile(vm[mask], 99.5)) if np.any(mask) else 0.0
            fc = next(c for c in FLIGHT_CONDITIONS if c.name == fc_name)
            smax = max(grp.values())
            mdata["per_mach"][fc_name]["maneuver_2p5g_stress"] = {
                "sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                "lifting_surface_max_p995_mpa": smax,
                "stress_ratio_p995": smax / (fc.sigma_allow_pa / 1e6),
                "by_group_p995_mpa": grp,
            }
        del mdata["eid_to_pid"]

    # Sort each strategy's per_mach entries by Mach and invoke MATLAB native closed-loop replay!
    for sname in matlab_replay_inputs:
        matlab_replay_inputs[sname].sort(key=lambda r: r["Mach"])
    in_json = BACKSUB_DIR / "step8_native_backsub_inputs.json"
    out_json = BACKSUB_DIR / "step8_native_closedloop_verification.json"
    traj_csv = RESULTS_DIR / "selected_trajectories_native.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    in_json.write_text(
        json.dumps({"allow_native_edge_retune": True, "strategies": {k: {"per_mach": v} for k, v in matlab_replay_inputs.items()}}, indent=2) + "\n",
        encoding="utf-8",
    )
    ml_cmd = (
        f"addpath('{str((Path(__file__).resolve().parent.parent / 'matlab' / 'ch4_static')).replace(chr(92), '/')}');"
        f"ch4_verify_native_backsub('replay_native','{str(in_json).replace(chr(92), '/')}','{str(out_json).replace(chr(92), '/')}','{str(traj_csv).replace(chr(92), '/')}');"
    )
    print("[Step 8] Running MATLAB native-matrix BTT closed-loop verification...", flush=True)
    proc = subprocess.run([str(MATLAB_BIN), "-batch", ml_cmd], capture_output=True, text=True, errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MATLAB native replay failed:\n{proc.stdout}\n{proc.stderr}")
    cl_verify = json.loads(out_json.read_text(encoding="utf-8"))

    summary = {
        "status": "PASS",
        "x_s_star": meta["x_s_star"],
        "x_ns_star_m": meta["x_ns_star_m"],
        "native_configs": native_store,
        "native_closedloop": cl_verify["strategies"],
    }
    (BACKSUB_DIR / "step8_backsubstitution_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _load_all_artifacts() -> dict[str, Any]:
    return {
        "ch3": json.loads(CH3_HANDOFF_JSON.read_text(encoding="utf-8")),
        "step3_sol144": json.loads((STEP3_DIR / "step3_sol144_321_comparison.json").read_text(encoding="utf-8")),
        "step3_summary": json.loads((STEP3_DIR / "step3_verification_summary.json").read_text(encoding="utf-8")),
        "step3_meta": json.loads((STEP3_DIR / "step3_meta.json").read_text(encoding="utf-8")),
        "step4": json.loads((STEP4_DIR / "step4_inheritance_summary.json").read_text(encoding="utf-8")),
        "step5_val": json.loads((STEP5_DIR / "ch4_surrogate_validation.json").read_text(encoding="utf-8")),
        "step5_npz": np.load(STEP5_DIR / "ch4_static_surrogate.npz", allow_pickle=False),
        "coopt": json.loads((STEP67_DIR / "ch4_coopt_summary.json").read_text(encoding="utf-8")),
        "step8": json.loads((BACKSUB_DIR / "step8_backsubstitution_summary.json").read_text(encoding="utf-8")),
    }


def _collect_native_per_mach(step8: dict[str, Any], strategy: str) -> list[dict[str, Any]]:
    """Collect 5-Mach native Nastran static+stress records ordered by Mach for PF_S_star, PM_S_star, or M00_ref_S."""
    rows = []
    nc = step8["native_configs"]
    for fc in FLIGHT_CONDITIONS:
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
                "mass_properties": cfg["mass_properties"],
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
                "sol144_a5_verify": r.get("sol144_a5_verify"),
            }
        )
    return rows


def generate_all_figures(data: dict[str, Any]) -> list[str]:
    """Generate six 300-DPI metric figures from RT artifacts and native trajectories."""
    _configure_matplotlib()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    coopt = data["coopt"]
    step4 = data["step4"]
    step5_val = data["step5_val"]
    npz = data["step5_npz"]
    step8 = data["step8"]
    machs = [0.6, 1.4, 4.0, 8.0, 12.0]
    m_labels = ["Ma 0.6", "Ma 1.4", "Ma 4.0", "Ma 8.0", "Ma 12.0"]
    c_blue, c_red, c_green, c_orange, c_purple, c_gray = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#6c757d"

    # ---- Figure 1: Verification & 20-Sample Double-Blind 7D Surrogate Validation ----
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)

    # (a) Native SOL144 vs 24-mode modal solver across Step 3, Step 4 & Step 8 continuous configs
    from matplotlib.patches import Patch
    sol144_labels, sol144_diffs, cols = [], [], []
    def mach_label(fc_name):
        return f"Ma {float(fc_name[2:].replace('p', '.')):.1f}"
    for fc_name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        sol144_labels.append("$M00$\n" + mach_label(fc_name))
        sol144_diffs.append(data["step3_sol144"][fc_name]["alpha5_w_tip_rel_diff_pct"])
        cols.append(c_blue)
    for phase, source, color in (("R", step4["configs"], c_orange), ("S", step8["native_configs"], c_green)):
        for cname, cfg in source.items():
            if not cname.startswith(("PF_", "PM_")):
                continue
            symbol = "F" if cname.startswith("PF_") else "M"
            for fc_name, row in cfg["per_mach"].items():
                if row.get("sol144_a5_verify"):
                    sol144_labels.append(rf"$P_{symbol}^{phase}$" + "\n" + mach_label(fc_name))
                    sol144_diffs.append(row["sol144_a5_verify"]["rel_diff_pct"])
                    cols.append(color)
    ax = axes[0, 0]
    xpos = np.arange(len(sol144_labels))
    ax.bar(xpos, sol144_diffs, color=cols, alpha=0.88, width=0.65)
    threshold = ax.axhline(5.0, color=c_red, linestyle="--", linewidth=1.3, label="5% 验收阈值")
    ax.set_xticks(xpos, sol144_labels, fontsize=6.8, rotation=28, ha="right")
    ax.legend(handles=[Patch(color=c_blue, label=r"基准 $M00$"),
                       Patch(color=c_orange, label=r"第三章继承 $R^*$"),
                       Patch(color=c_green, label=r"第四章回代 $S^*$"), threshold],
              ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", loc="upper center", fontsize=7)
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.09)
    ax.set_ylabel("翼尖静变形相对偏差 (%)")
    ax.set_title("(a) 原生 SOL144 与模态静气弹算子独立校验")
    ax.set_ylim(0, max(8.0, max(sol144_diffs) * 1.5))

    # (b) 20-sample double-blind holdout parity: Ma=8 2.5g peak stress (wi & wr)
    ax = axes[0, 1]
    labels = [str(x) for x in npz["target_labels"]]
    Y_ho = npz["Y_ho"]
    Y_pr = npz["Y_ho_pred"]
    i_wi8 = labels.index("Ma8p0_sigma_wi_mpa")
    i_wr8 = labels.index("Ma8p0_sigma_wr_mpa")
    i_wi12 = labels.index("Ma12p0_sigma_wi_mpa")
    i_wr12 = labels.index("Ma12p0_sigma_wr_mpa")
    ax.scatter(Y_ho[:, i_wi8], Y_pr[:, i_wi8], s=42, color=c_blue, marker="o", label=r"Ma 8 内翼 $\sigma_{\mathrm{wi}}$")
    ax.scatter(Y_ho[:, i_wr8], Y_pr[:, i_wr8], s=46, color=c_red, marker="^", label=r"Ma 8 腹板/肋 $\sigma_{\mathrm{wr}}$")
    ax.scatter(Y_ho[:, i_wi12], Y_pr[:, i_wi12], s=36, color=c_green, marker="s", alpha=0.8, label=r"Ma 12 内翼 $\sigma_{\mathrm{wi}}$")
    ax.scatter(Y_ho[:, i_wr12], Y_pr[:, i_wr12], s=38, color=c_orange, marker="D", alpha=0.8, label=r"Ma 12 腹板/肋 $\sigma_{\mathrm{wr}}$")
    lo_s = min(Y_ho[:, [i_wi8, i_wr8, i_wi12, i_wr12]].min(), Y_pr[:, [i_wi8, i_wr8, i_wi12, i_wr12]].min()) * 0.92
    hi_s = max(Y_ho[:, [i_wi8, i_wr8, i_wi12, i_wr12]].max(), Y_pr[:, [i_wi8, i_wr8, i_wi12, i_wr12]].max()) * 1.05
    ax.plot([lo_s, hi_s], [lo_s, hi_s], "k--", linewidth=1.1, label="理想吻合线")
    ax.set_xlim(lo_s, hi_s)
    ax.set_ylim(lo_s, hi_s)
    ax.set_xlabel("原生 SOL101 2.5g 应力 p99.5 (MPa)")
    ax.set_ylabel("7D 代理预测应力 p99.5 (MPa)")
    ax.set_title(f"(b) {step5_val['holdout_count']} 样本双盲校验：Ma 8/12 2.5g 应力")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)

    # (c) 20-sample double-blind holdout parity: wingtip deflection sensitivity w_tip / alpha
    ax = axes[1, 0]
    for fc_n, col, mk in (("Ma1p4", c_blue, "o"), ("Ma4p0", c_green, "s"), ("Ma8p0", c_orange, "^"), ("Ma12p0", c_red, "D")):
        idx_w = labels.index(f"{fc_n}_w_tip_per_alpha")
        ax.scatter(1000 * Y_ho[:, idx_w], 1000 * Y_pr[:, idx_w], s=40, color=col, marker=mk, alpha=0.88, label=mach_label(fc_n))
    w_all = np.concatenate([1000 * Y_ho[:, labels.index(f"{f}_w_tip_per_alpha")] for f in ("Ma1p4", "Ma4p0", "Ma8p0", "Ma12p0")])
    lo_w, hi_w = 0.0, float(np.max(w_all)) * 1.08
    ax.plot([lo_w, hi_w], [lo_w, hi_w], "k--", linewidth=1.1)
    ax.set_xlim(lo_w, hi_w)
    ax.set_ylim(lo_w, hi_w)
    ax.set_xlabel(r"原生 Nastran 单位攻角翼尖挠度 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_ylabel(r"7D 代理预测 $w_{\mathrm{tip}}/\alpha$ (mm/rad)")
    ax.set_title(f"(c) {step5_val['holdout_count']} 样本双盲校验：翼尖静变形灵敏度")
    ax.legend(frameon=False, loc="upper left")

    # (d) Key metric LOOCV R^2 vs 20-sample Double-Blind Holdout R^2
    ax = axes[1, 1]
    # Compute exact SOL144 independent verification range across Step 3, Step 4, and Step 8
    all_sol144_diffs = [float(v["alpha5_w_tip_rel_diff_pct"]) for v in data["step3_sol144"].values()]
    for cfg_d in step4["configs"].values():
        for r in cfg_d["per_mach"].values():
            if "sol144_a5_verify" in r:
                all_sol144_diffs.append(float(r["sol144_a5_verify"]["rel_diff_pct"]))
    for cfg_d in step8["native_configs"].values():
        for r in cfg_d["per_mach"].values():
            if "sol144_a5_verify" in r:
                all_sol144_diffs.append(float(r["sol144_a5_verify"]["rel_diff_pct"]))
    s144_lo, s144_hi = min(all_sol144_diffs), max(all_sol144_diffs)

    km = step5_val["key_metrics"]
    k_keys = ["dCn_dr", "eta_dr", "dCm_alpha", "dCl_da", "w_tip_per_alpha", "twist_per_alpha", "sigma_wi_mpa", "sigma_wo_mpa", "sigma_tail_mpa", "sigma_wr_mpa"]
    k_disp = [r"$\Delta C_{n\delta_r}$", r"$\eta_{\delta_r}$", r"$\Delta C_{m\alpha}$", r"$\Delta C_{l\delta_a}$", r"$w_{\mathrm{tip}}/\alpha$", r"$\theta_{\mathrm{tip}}/\alpha$",
              r"$\sigma_{\mathrm{wi}}$", r"$\sigma_{\mathrm{wo}}$", r"$\sigma_{\mathrm{tail}}$", r"$\sigma_{\mathrm{wr}}$"]
    r2_loo = [km[k]["mean_loocv_R2"] for k in k_keys]
    r2_ho = [km[k]["mean_holdout_R2"] for k in k_keys]
    xk = np.arange(len(k_keys))
    ax.bar(xk - 0.19, r2_loo, width=0.36, color=c_blue, alpha=0.85, label=rf"{step5_val['train_count']} 样本 $Q^2_{{\mathrm{{LOOCV}}}}$")
    ax.bar(xk + 0.19, r2_ho, width=0.36, color=c_green, alpha=0.85, label=rf"{step5_val['holdout_count']} 样本双盲 $R^2$")
    ax.axhline(0.95, color=c_gray, linestyle=":", linewidth=1.0, label="0.95 参考线")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_disp, fontsize=8.5)
    ax.set_ylim(max(0.0, min(min(r2_loo), min(r2_ho)) - 0.06), 1.06)
    ax.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax.set_ylabel("决定系数")
    ax.set_title("(d) 7D 代理模型关键静气弹与强度指标外推精度")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", ncol=3, loc="upper center", fontsize=7)

    p1 = RESULTS_DIR / "fig_ch4_verify_and_surrogate.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1.name)

    # ---- Figure 2: Bi-Level Hardware Pareto, Structural Redistribution & 2.5g Stress Cure ----
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)

    # (a) Hardware Pareto: Joint (x_s, x_w) vs Structure-only x_s
    ax = axes[0]
    pj = coopt["hardware_joint"]["pareto"]
    po = coopt["hardware_only_xs"]["pareto"]
    if isinstance(pj, dict):
        pj = [pj]
    if isinstance(po, dict):
        po = [po]
    sc = ax.scatter([r["K_A"] for r in pj], [100 * r["J_S"] for r in pj],
                    c=[r["bare_mass_kg"] - BARE_MASS_BASE_KG for r in pj],
                    cmap="viridis", s=46, edgecolors="k", linewidths=0.4, label=r"联合硬件 $(x_s, x_w)$ 前沿", zorder=4)
    ax.scatter([r["K_A"] for r in po], [100 * r["J_S"] for r in po],
               color="none", edgecolors=c_orange, marker="s", s=46, linewidths=1.3, label=r"仅调结构 $(x_s, x_w^{R*})$ 消融", zorder=3)
    kj = coopt["hardware_joint"]["knee"]
    ko = coopt["hardware_only_xs"]["knee"]
    ax.scatter([kj["K_A"]], [100 * kj["J_S"]], color=c_red, marker="*", s=180, edgecolors="k", linewidths=0.7, label=r"采用硬件 $(x_s^{S*}, x_w^{S*})$", zorder=6)
    ax.scatter([ko["K_A"]], [100 * ko["J_S"]], color=c_orange, marker="D", s=65, edgecolors="k", linewidths=0.7, label=r"仅调结构 Knee", zorder=5)
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"裸结构增重 $\Delta m_{\mathrm{struct}}$ (kg)", fontsize=8.0)
    ax.set_xlabel(r"嵌套内层五马赫均值升阻比 $K_A$")
    ax.set_ylabel(r"最大归一化翼尖变形 $J_S^S$ (%)")
    ax.set_title("(a) 双层嵌套硬件优化帕累托前沿与消融")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=7.2, loc="upper right")

    # (b) Structural thickness scaling & mass transfer waterfall
    ax = axes[1]
    xs_s = kj["x_s"]
    xs_o = ko["x_s"]
    g_base_kg = [GROUP_BASE_MASS_KG[k] for k in SIZING_KEYS]
    g_names = ["内翼蒙皮\n" + r"$\lambda_{\mathrm{wi}}$", "外翼蒙皮\n" + r"$\lambda_{\mathrm{wo}}$",
               "尾翼蒙皮\n" + r"$\lambda_{\mathrm{tail}}$", "翼盒腹/肋\n" + r"$\lambda_{\mathrm{wr}}$"]
    dm_s = [(l - 1.0) * m for l, m in zip(xs_s, g_base_kg)]
    xg = np.arange(4)
    bars = ax.bar(xg - 0.19, xs_s, width=0.32, color=c_blue, alpha=0.88, label=r"联合最优 $x_s^{S*}$")
    ax.bar(xg + 0.19, xs_o, width=0.32, color=c_orange, alpha=0.78, label=r"仅调结构 $x_s^{S,\mathrm{only}*}$")
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.0, label="第三章基准 (1.0)")
    for xi, (lv, dm) in enumerate(zip(xs_s, dm_s)):
        ax.annotate(f"{lv:.2f}\n({dm:+.0f} kg)", xy=(xi - 0.19, lv),
                    xytext=(xi - 0.22, max(lv, xs_o[xi]) + 0.06), ha="center", va="bottom",
                    fontsize=7.0, color=c_blue, arrowprops={"arrowstyle": "-", "lw": 0.6, "color": c_blue})
    ax.set_xticks(xg)
    ax.set_xticklabels(g_names, fontsize=8.0)
    ax.set_ylabel("厚度缩放因子")
    ax.set_ylim(0, 2.02)
    ax.set_title(f"(b) 零增重结构厚度重分布 ($x_{{\\mathrm{{ns}}}}^*={kj['x_ns']:.2f}\\,\\mathrm{{m}}$)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=6.8, ncol=1, loc="lower left")

    # (c) 2.5g Stress cure across 5 Machs (Ch3 P_M^R* baseline vs Ch4 native backsub P_M^S*)
    ax = axes[2]
    allow = [fc.sigma_allow_pa / 1e6 for fc in FLIGHT_CONDITIONS]
    pm_r_sig = [step4["configs"][f"PM_R_star_{fc.name}"]["per_mach"][fc.name]["maneuver_2p5g_stress"]["lifting_surface_max_p995_mpa"] for fc in FLIGHT_CONDITIONS]
    pm_s_nat = _collect_native_per_mach(step8, "P_M_S_star_knee")
    pf_s_nat = _collect_native_per_mach(step8, "P_F_S_star_knee")
    pm_s_sig = [r["stress"]["lifting_surface_max_p995_mpa"] for r in pm_s_nat]
    pf_s_sig = [r["stress"]["lifting_surface_max_p995_mpa"] for r in pf_s_nat]
    xm = np.arange(5)
    ax.bar(xm - 0.24, pm_r_sig, width=0.23, color=c_red, alpha=0.80, label=r"第三章继承 $P_M^{R*}$ ($x_{s0}$)")
    ax.bar(xm, pf_s_sig, width=0.23, color=c_orange, alpha=0.85, label=r"第四章固定 $P_F^{S*}$ (原生回代)")
    ax.bar(xm + 0.24, pm_s_sig, width=0.23, color=c_green, alpha=0.88, label=r"第四章变构 $P_M^{S*}$ (原生回代)")
    ax.plot(xm, allow, "k--o", linewidth=1.4, markersize=5, label=r"热折减许用应力 $\sigma_{\mathrm{allow}}(\mathrm{Ma})$")
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("升力面 2.5g p99.5 应力 (MPa)")
    ax.set_title("(c) 五马赫 2.5g 热机动强度超限消除效果")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=7.2, loc="upper right")

    p2 = RESULTS_DIR / "fig_ch4_hardware_pareto_and_redistribution.png"
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2.name)

    # ---- Figure 3: Locked-Hardware 3-Objective Pareto & 6-Way Mechanism Decomposition ----
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)

    pf_p = coopt["coopt_joint"]["PF_pareto"]
    pm_p = coopt["coopt_joint"]["PM_pareto"]
    if isinstance(pf_p, dict):
        pf_p = [pf_p]
    if isinstance(pm_p, dict):
        pm_p = [pm_p]
    pf_k = coopt["coopt_joint"]["PF_knee"]
    pm_k = coopt["coopt_joint"]["PM_knee"]
    pm_o = coopt["coopt_only_xs"]["PM_knee"]
    inh_pm = coopt["inheritance"]["P_M_R_star_knee"]
    cl8 = step8["native_closedloop"]

    # (a) K_A vs J_C
    ax = axes[0]
    sc = ax.scatter([r["K_A"] for r in pm_p], [r["J_C"] for r in pm_p],
                    c=[100 * r["J_S"] for r in pm_p], cmap="plasma_r", s=34, alpha=0.88, label=r"$P_M^S$ 前沿 (色标 $J_S^S$%)")
    ax.scatter([r["K_A"] for r in pf_p], [r["J_C"] for r in pf_p],
               color="none", edgecolors=c_blue, marker="s", s=36, linewidths=1.1, label=r"$P_F^S$ 前沿")
    ax.scatter([pm_k["K_A"]], [pm_k["J_C"]], color=c_red, marker="*", s=165, edgecolors="k", linewidths=0.7, label=r"$P_M^{S*}$ (Knee)", zorder=6)
    ax.scatter([pf_k["K_A"]], [pf_k["J_C"]], color=c_blue, marker="D", s=60, edgecolors="k", linewidths=0.7, label=r"$P_F^{S*}$ (Knee)", zorder=5)
    ax.scatter([pm_o["K_A"]], [pm_o["J_C"]], color=c_orange, marker="^", s=65, edgecolors="k", linewidths=0.7, label=r"$P_M^{S,\mathrm{only}*}$", zorder=5)
    ax.scatter([inh_pm["elastic"]["K_A"]], [inh_pm["elastic"]["J_C"]], color=c_gray, marker="x", s=70, linewidths=1.8, label=r"第三章继承 $P_M^{R*}$")
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label(r"$J_S^S$ (%)", fontsize=8.0)
    ax.set_xlabel(r"五马赫气动效率 $K_A$ (↑)")
    ax.set_ylabel(r"五马赫闭环跟踪误差 $J_C$ (↓)")
    ax.set_title("(a) 气动—控制帕累托投影")
    ax.legend(frameon=False, fontsize=7.0, loc="best")

    # (b) K_A vs J_S^S with Native Backsubstitution Overlays
    ax = axes[1]
    ax.scatter([r["K_A"] for r in pm_p], [100 * r["J_S"] for r in pm_p], color=c_green, alpha=0.65, s=30, label=r"$P_M^S$ 代理前沿")
    ax.scatter([r["K_A"] for r in pf_p], [100 * r["J_S"] for r in pf_p], color=c_blue, marker="s", alpha=0.65, s=30, label=r"$P_F^S$ 代理前沿")
    ax.scatter([pm_k["K_A"]], [100 * pm_k["J_S"]], color=c_red, marker="*", s=150, edgecolors="k", label=r"$P_M^{S*}$ 代理 Knee", zorder=6)
    ax.scatter([cl8["P_M_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pm_s_nat)],
               color="gold", marker="P", s=95, edgecolors="k", label=r"$P_M^{S*}$ 原生回代", zorder=7)
    ax.scatter([pf_k["K_A"]], [100 * pf_k["J_S"]], color=c_blue, marker="D", s=55, edgecolors="k", label=r"$P_F^{S*}$ 代理 Knee", zorder=5)
    ax.scatter([cl8["P_F_S_star_knee"]["K_A"]], [100 * max(r["J_Sk"] for r in pf_s_nat)],
               color="cyan", marker="P", s=85, edgecolors="k", label=r"$P_F^{S*}$ 原生回代", zorder=7)
    ax.set_xlabel(r"五马赫气动效率 $K_A$ (↑)")
    ax.set_ylabel(r"最大归一化翼尖静变形 $J_S^S$ (%) (↓)")
    ax.set_title("(b) 气动—静气弹刚度前沿与原生回代闭合")
    ax.legend(frameon=False, fontsize=7.1, loc="best")

    # (c) 6-Way Pairwise Mechanism Decomposition on identical (x_m, x_c) of P_M^S*
    ax = axes[2]
    dec = coopt["decomposition"]
    d_keys = ["rigid_xs0_xns0", "elast_xs0_xns0", "elast_xsonly_xns0", "elast_xsstar_xns0", "elast_xs0_xnsstar", "elast_xsstar_xnsstar"]
    d_lbls = ["刚性\n基准", "弹性\n$x_{s0},x_w^R$", "弹性\n$x_s^{\\mathrm{only}},x_w^R$", "弹性\n$x_s^S,x_w^R$", "弹性\n$x_{s0},x_w^S$", "弹性\n$x_s^S,x_w^S$"]
    ka_d = [dec[k]["K_A"] for k in d_keys]
    js_d = [100 * dec[k]["J_S"] for k in d_keys]
    sig_d = [100 * dec[k]["max_stress_ratio"] for k in d_keys]
    xd = np.arange(len(d_keys))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b1 = ax.bar(xd - 0.18, sig_d, width=0.34, color=[c_gray, c_red, c_orange, c_blue, c_purple, c_green], alpha=0.85, label="最大 2.5g 应力比 (%)")
    ax.axhline(100.0, color=c_red, linestyle="--", linewidth=1.1, label="100% 强度红线")
    l1 = ax2.plot(xd + 0.18, js_d, "ko-", linewidth=1.4, markersize=5, label=r"$J_S^S$ (%)")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=7.3)
    for xi, value in enumerate(sig_d):
        ax.text(xi - 0.18, 24.0, f"{value:.1f}%",
                ha="center", va="center", rotation=90, color="white", fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, max(sig_d) * 1.42)
    ax2.set_ylim(0, max(js_d) * 1.48)
    ax.set_ylabel("最大 2.5g 应力占许用值比例 (%)")
    ax2.set_ylabel(r"最大翼尖静变形 $J_S^S$ (%)")
    ax.set_title("(c) 同构型同控制下六路耦合机理分解")
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=6.8, ncol=2, loc="upper center")

    p3 = RESULTS_DIR / "fig_ch4_coopt_pareto_and_decomposition.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3.name)

    # ---- Figure 4: 5-Mach Morphing Schedule Migration, Elastic Deformation, Effectiveness & Margins ----
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ch3_pm = data["ch3"]["strategies"]["P_M_R_star_knee"]["per_mach"]
    xm_r = np.array([[r["x_m"]["m_wing_SF_deg"], r["x_m"]["m_wing_TW_deg"], r["x_m"]["m_wing_HL"]] for r in ch3_pm])
    xm_s = np.array([r["x_m"] for r in pm_k["per_mach"]])
    xm_pf = np.array(pf_k["per_mach"][0]["x_m"])
    xm_idx = np.arange(5)

    # RT ordering is SF (deg), TW (deg), HL (mm).
    ax = axes[0, 0]
    ax2 = ax.twinx()
    for j, symbol, color, marker in ((0, r"\Gamma_o", c_blue, "o"), (1, r"\theta_{\mathrm{tw}}", c_red, "s"), (2, r"H_L", c_green, "^")):
        target = ax2 if j == 2 else ax
        for arr, ls, tag in ((xm_r, "--", "R"), (xm_s, "-", "S")):
            target.plot(xm_idx, arr[:, j], marker=marker, ls=ls, color=color,
                        markerfacecolor="white" if tag == "R" else color, markeredgewidth=1.2, zorder=4 if tag == "R" else 3,
                        label=rf"${symbol}$ $P_M^{{{tag}*}}$")
        target.axhline(xm_pf[j], color=color, ls=":", label=rf"${symbol}$ $P_F^{{S*}}$")
    ax.set_xticks(xm_idx, m_labels)
    ax.set_ylabel(r"外翼上反 $\Gamma_o$ / 翼尖扭转 $\theta_{\mathrm{tw}}$ (deg)")
    ax2.set_ylabel(r"外翼后掠 $H_L$ (mm)")
    ax.set_title("(a) RT 变构律迁移")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.4, ncol=3, loc="upper center", frameon=True,
              facecolor="white", framealpha=0.92, edgecolor="#cccccc")
    ax.set_ylim(-42, 36)
    ax.set_yticks([-40, -20, 0, 20])
    ax2.set_ylim(0, 3400)
    ax2.set_yticks([0, 500, 1000, 1500, 2000, 2500])

    # (b) 5-Mach Wingtip deflection & twist
    ax = axes[0, 1]
    w_inh = [1000 * abs(r["w_tip_m"]) for r in inh_pm["elastic"]["per_mach"]]
    w_pf = [r["w_tip_mm"] for r in pf_s_nat]
    w_pm = [r["w_tip_mm"] for r in pm_s_nat]
    tw_pm = [abs(r["twist_deg"]) for r in pm_s_nat]
    ax.bar(xm_idx - 0.24, w_inh, width=0.23, color=c_red, alpha=0.75, label=r"第三章继承 $P_M^{R*}$")
    ax.bar(xm_idx, w_pf, width=0.23, color=c_blue, alpha=0.80, label=r"$P_F^{S*}$ (原生回代)")
    ax.bar(xm_idx + 0.24, w_pm, width=0.23, color=c_green, alpha=0.88, label=r"$P_M^{S*}$ (原生回代)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm_idx, tw_pm, "k^--", linewidth=1.3, markersize=5, label=r"$P_M^{S*}$ 翼尖扭转 ($^\circ$)")
    ax.set_xticks(xm_idx)
    ax.set_xticklabels(m_labels)
    ax.set_ylabel("翼尖静挠度 (mm)")
    ax2.set_ylabel(r"翼尖弹性扭转角 ($^\circ$)")
    ax.set_title("(b) 五马赫静气弹翼尖变形与扭转抑制效果")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.3, loc="upper left")

    # (c) Control effectiveness & trim elevator
    ax = axes[1, 0]
    pm_cl_nat = cl8["P_M_S_star_knee"]["per_mach"]
    pf_cl_nat = cl8["P_F_S_star_knee"]["per_mach"]
    ax.plot(xm_idx, [r["eta_de"] for r in pm_cl_nat], "o-", color=c_blue, linewidth=1.7, label=r"$P_M^{S*}$ 升降舵效率 $\eta_{\delta_e}$")
    ax.plot(xm_idx, [r["eta_da"] for r in pm_cl_nat], "s-", color=c_green, linewidth=1.7, label=r"$P_M^{S*}$ 副翼效率 $\eta_{\delta_a}$")
    ax.plot(xm_idx, [r["eta_da"] for r in pf_cl_nat], "s--", color=c_orange, markerfacecolor="white", markeredgewidth=1.2, alpha=0.9, label=r"$P_F^{S*}$ 副翼效率 $\eta_{\delta_a}$")
    ax.plot(xm_idx, [r["eta_dr"] for r in pm_cl_nat], "^-", color=c_purple, linewidth=1.7, label=r"$P_M^{S*}$ 方向舵 $\eta_{\delta_r}$")
    ax.axhline(0.60, color=c_red, linestyle=":", linewidth=1.1, label="舵效下限 0.60")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xm_idx, [r["trim_elevator_deg"] for r in pm_cl_nat], width=0.32, color=c_gray, alpha=0.35, label=r"$P_M^{S*}$ 配平舵偏 $\delta_e$ ($^\circ$)")
    ax2.axhline(20.0, color=c_gray, linestyle="--", linewidth=0.9, label=r"配平舵限 $\pm20^\circ$")
    ax2.axhline(-20.0, color=c_gray, linestyle="--", linewidth=0.9)
    ax.set_xticks(xm_idx)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.52, 1.36)
    ax.set_yticks([0.6, 0.8, 1.0])
    ax2.set_ylim(-25, 36)
    ax2.set_yticks([-20, -10, 0, 10, 20])
    ax.set_ylabel("静气弹舵效保持系数")
    ax2.set_ylabel(r"配平升降舵偏角 $\delta_{e,\mathrm{trim}}$ ($^\circ$)")
    ax.set_title("(c) 原生静气弹舵面效率与配平升降舵裕度")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=6.6, ncol=2, loc="upper center")

    # (d) Closed-loop stability margins (GM, PM) & J_Ck
    ax = axes[1, 1]
    ax.bar(xm_idx - 0.17, [r["GM_min_db"] for r in pf_cl_nat], width=0.32, color=c_blue, alpha=0.75, label=r"$P_F^{S*}$ $\mathrm{GM}_{\min}$ (dB)")
    ax.bar(xm_idx + 0.17, [r["GM_min_db"] for r in pm_cl_nat], width=0.32, color=c_green, alpha=0.85, label=r"$P_M^{S*}$ $\mathrm{GM}_{\min}$ (dB)")
    ax.axhline(6.0, color=c_red, linestyle="--", linewidth=1.2, label="GM 下限 6 dB")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xm_idx, [r["PM_min_deg"] for r in pm_cl_nat], "ko-", linewidth=1.5, label=r"$P_M^{S*}$ $\mathrm{PM}_{\min}$ ($^\circ$)")
    ax2.axhline(45.0, color="k", linestyle=":", linewidth=1.0, label=r"PM 下限 $45^\circ$")
    ax.set_xticks(xm_idx)
    ax.set_xticklabels(m_labels)
    ax.margins(y=0.30)
    ax2.margins(y=0.30)
    ax.set_ylabel("最小幅值裕度 GM (dB)")
    ax2.set_ylabel(r"最小相位裕度 PM ($^\circ$)")
    ax.set_title("(d) 原生静气弹闭环 BTT 稳定裕度")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", fontsize=6.8, ncol=2, loc="upper center")

    p4 = RESULTS_DIR / "fig_ch4_morph_schedule_and_margins.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4.name)

    # ---- Figure 5: Surrogate vs Native Sculptor+Nastran+MATLAB Backsubstitution Closure ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    # (a) Surrogate vs Native 2.5g Stress & Wingtip Deflection across PF_S* and PM_S*
    ax = axes[0]
    for s_tag, surr_list, nat_list, col, mk in (
        (r"$P_F^{S*}$", pf_k["per_mach"], pf_s_nat, c_blue, "s"),
        (r"$P_M^{S*}$", pm_k["per_mach"], pm_s_nat, c_green, "o"),
    ):
        s_sig = [r["sigma_max_mpa"] for r in surr_list]
        n_sig = [r["stress"]["lifting_surface_max_p995_mpa"] for r in nat_list]
        ax.scatter(n_sig, s_sig, s=52, color=col, marker=mk, edgecolors="k", linewidths=0.5, label=f"{s_tag} 2.5g 峰值应力")
    closure_values = [r["sigma_max_mpa"] for k in (pf_k, pm_k) for r in k["per_mach"]] + [r["stress"]["lifting_surface_max_p995_mpa"] for r in pf_s_nat + pm_s_nat]
    lo_c, hi_c = min(closure_values) * 0.92, max(closure_values) * 1.08
    ax.set_xlim(lo_c, hi_c)
    ax.set_ylim(lo_c, hi_c)
    ax.plot([lo_c, hi_c], [lo_c, hi_c], "k--", linewidth=1.1, label="理想吻合线")
    ax.set_xlabel("原生 Sculptor+SOL101 回代应力 (MPa)")
    ax.set_ylabel("7D 代理预测应力 (MPa)")
    ax.set_title("(a) 连续最优解 2.5g 应力代理—原生回代一致性")
    ax.legend(frameon=False, loc="upper left")

    # (b) Strategy-level relative discrepancy across K_A, J_S^S, J_C, max_stress
    ax = axes[1]
    metrics_lbl = [r"$K_A$", r"$J_S^S$", r"$J_C$", r"$\sigma_{\max,2.5g}$"]
    def _rel(a: float, b: float) -> float:
        return 100.0 * abs(a - b) / max(abs(b), 1e-9)

    pf_nat_js = max(r["J_Sk"] for r in pf_s_nat)
    pm_nat_js = max(r["J_Sk"] for r in pm_s_nat)
    pf_nat_sig = max(r["stress"]["lifting_surface_max_p995_mpa"] for r in pf_s_nat)
    pm_nat_sig = max(r["stress"]["lifting_surface_max_p995_mpa"] for r in pm_s_nat)
    pf_sur_sig = max(r["sigma_max_mpa"] for r in pf_k["per_mach"])
    pm_sur_sig = max(r["sigma_max_mpa"] for r in pm_k["per_mach"])

    err_pf = [
        _rel(pf_k["K_A"], cl8["P_F_S_star_knee"]["K_A"]),
        _rel(pf_k["J_S"], pf_nat_js),
        _rel(pf_k["J_C"], cl8["P_F_S_star_knee"]["J_C"]),
        _rel(pf_sur_sig, pf_nat_sig),
    ]
    err_pm = [
        _rel(pm_k["K_A"], cl8["P_M_S_star_knee"]["K_A"]),
        _rel(pm_k["J_S"], pm_nat_js),
        _rel(pm_k["J_C"], cl8["P_M_S_star_knee"]["J_C"]),
        _rel(pm_sur_sig, pm_nat_sig),
    ]
    xe = np.arange(4)
    ax.bar(xe - 0.18, err_pf, width=0.34, color=c_blue, alpha=0.85, label=r"$P_F^{S*}$ 回代偏差")
    ax.bar(xe + 0.18, err_pm, width=0.34, color=c_green, alpha=0.85, label=r"$P_M^{S*}$ 回代偏差")
    for xi, (ep, em) in enumerate(zip(err_pf, err_pm)):
        ax.text(xi - 0.18, ep + 0.15, f"{ep:.2f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(xi + 0.18, em + 0.15, f"{em:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xe)
    ax.set_xticklabels(metrics_lbl)
    ax.set_ylabel("代理相对原生回代绝对偏差 (%)")
    ax.set_ylim(0, max(7.5, max(err_pf + err_pm) * 1.40))
    ax.set_title("(b) 最终连续最优解全目标原生回代闭环偏差")
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc", loc="upper left")

    p5 = RESULTS_DIR / "fig_ch4_native_backsub_closure.png"
    fig.savefig(p5)
    plt.close(fig)
    generated.append(p5.name)

    # Every command sample and column duration comes from the native CSV.
    from matplotlib.lines import Line2D
    grouped = {}
    with (RESULTS_DIR / "selected_trajectories_native.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["strategy"], float(row["Mach"]), row["trial"])
            grouped.setdefault(key, []).append(row)
    fig, axes = plt.subplots(5, 5, figsize=(17.2, 12.8), sharex="col")
    fig.subplots_adjust(left=0.065, right=0.988, bottom=0.055, top=0.88, wspace=0.29, hspace=0.40)
    styles = [("M00_ref_on_S", c_gray, "-."), ("P_F_S_star_knee", c_blue, "-"), ("P_M_S_star_knee", c_green, "-")]
    ylabels = [r"$\Delta\alpha$ (deg)", r"$\delta_e$ (deg)", r"$\Delta\phi$ (deg)", r"$\beta$ (deg)", r"$\delta_a,\delta_r$ (deg)"]
    for col, ma in enumerate(machs):
        ends = []
        for si, (name, color, style) in enumerate(styles):
            for trial in ("pitch", "roll"):
                rows = sorted(grouped[(name, ma, trial)], key=lambda r: float(r["time_s"]))
                def v(key):
                    return np.asarray([float(r[key]) for r in rows])
                t = v("time_s")
                ends.append(float(t[-1]))
                if trial == "pitch":
                    axes[0, col].plot(t, np.degrees(v("alpha_rad") - v("trim_alpha_rad")), color=color, ls=style)
                    axes[1, col].plot(t, np.degrees(v("elevator_rad")), color=color, ls=style)
                    if si == 0:
                        axes[0, col].plot(t, 2 * v("command_fraction"), "k:", lw=1.2)
                else:
                    axes[2, col].plot(t, np.degrees(v("phi_rad") - v("trim_phi_rad")), color=color, ls=style)
                    axes[3, col].plot(t, np.degrees(v("beta_rad")), color=color, ls=style)
                    axes[4, col].plot(t, np.degrees(v("aileron_rad")), color=color, ls="-." if si == 0 else "-")
                    axes[4, col].plot(t, np.degrees(v("rudder_rad")), color=color, ls="--")
                    if si == 0:
                        axes[2, col].plot(t, 5 * v("command_fraction"), "k:", lw=1.2)
        if len(set(ends)) != 1:
            raise ValueError(f"Native trajectory durations disagree at Ma {ma}: {ends}")
        for ri in range(5):
            ax = axes[ri, col]
            ax.set_xlim(0, ends[0])
            ax.set_title(f"({chr(97 + ri * 5 + col)})" + (f" Ma {ma:.1f} (0-{ends[0]:g} s)" if ri == 0 else ""), loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabels[ri])
            if ri == 4:
                ax.set_xlabel("时间 (s)")
        for limit, color, ls in ((20, c_orange, ":"), (40, c_red, "--")):
            for sign in (-1, 1):
                axes[1, col].axhline(sign * limit, color=color, ls=ls, lw=0.7)
        axes[2, col].set_ylim(-0.35, 5.55)
        axes[2, col].set_yticks([0, 1, 2, 3, 4, 5])
        axes[3, col].set_ylim(-1.65, 1.65)
        axes[3, col].set_yticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
        axes[4, col].set_xticks([0, 5, 10, 15] if ends[0] == 15 else [0, 5, 10, 15, 20])
        beta_limits = [0.99] if ma == 0.6 else ([1.5, 1.2] if ma == 12 else [1.5])
        for limit in beta_limits:
            for sign in (-1, 1):
                axes[3, col].axhline(sign * limit, color=c_red if limit != 1.2 else c_orange, ls=":" if limit == 1.2 else "--", lw=0.7)
        for limit, ls in ((20, ":"), (30, "--")):
            for sign in (-1, 1):
                axes[4, col].axhline(sign * limit, color=c_red, ls=ls, lw=0.7)
    legend_names = [r"基准 $\mathrm{M00}_{\mathrm{ref}}$ (S硬件)", r"固定最优 $P_F^{S*}$", r"变构最优 $P_M^{S*}$"]
    handles = [Line2D([], [], color=c, ls=ls, label=label) for (_, c, ls), label in zip(styles, legend_names)]
    handles += [Line2D([], [], color="black", ls=":", label="参考指令"), Line2D([], [], color="black", ls="-", label=r"副翼 $\delta_a$ (实线/点划线)"), Line2D([], [], color="black", ls="--", label=r"方向舵 $\delta_r$ (虚线)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=6, frameon=False)
    fig.suptitle("RT 三输入 14 状态非线性 BTT 原生回代", y=0.988, fontsize=13)
    fig.text(0.5, 0.917,
             r"$\delta_e$：配平 $\pm20^\circ$（橙点线）、舵机 $\pm40^\circ$（红虚线）；$\delta_a$：$\pm20^\circ$（红点线）；$\delta_r$：$\pm30^\circ$（红虚线）；"
             r"$\beta$ 限值：Ma 0.6 $\pm0.99^\circ$，Ma 1.4-12 $\pm1.5^\circ$（Ma 12 严控 $\pm1.2^\circ$ 橙点线）",
             ha="center", fontsize=8)
    p6 = RESULTS_DIR / "fig_ch4_closedloop_time_responses.png"
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    generated.append(p6.name)

    return generated


def write_deliverables_and_report(data: dict[str, Any], figures: list[str]) -> None:
    """Export Ch5 handoff JSON, analysis_summary.json, VNote-LaTeX report, 文件说明.txt, and root 任务说明.txt."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    coopt = data["coopt"]
    step4 = data["step4"]
    step5_val = data["step5_val"]
    step8 = data["step8"]
    cl8 = step8["native_closedloop"]

    hw_j = coopt["hardware_joint"]["knee"]
    hw_o = coopt["hardware_only_xs"]["knee"]
    pf_k = coopt["coopt_joint"]["PF_knee"]
    pm_k = coopt["coopt_joint"]["PM_knee"]
    m00_s = coopt["m00_on_S_hardware"]

    pm_s_nat = _collect_native_per_mach(step8, "P_M_S_star_knee")
    pf_s_nat = _collect_native_per_mach(step8, "P_F_S_star_knee")
    m00_s_nat = _collect_native_per_mach(step8, "M00_ref_on_S")

    # 1. Chapter 4 -> Chapter 5 ASE Handoff JSON
    def _build_handoff_strategy(label: str, surr_strat: dict[str, Any], nat_rows: list[dict[str, Any]], nat_cl: dict[str, Any]) -> dict[str, Any]:
        pm_entries = []
        for idx, fc in enumerate(FLIGHT_CONDITIONS):
            sr = surr_strat["per_mach"][idx]
            nr = nat_rows[idx]
            nc = nat_cl["per_mach"][idx]
            pm_entries.append(
                {
                    "Mach": fc.mach,
                    "n_z": fc.n_z,
                    "E_GPa": fc.e_pa / 1e9,
                    "sigma_allow_mpa": fc.sigma_allow_pa / 1e6,
                    "x_m": dict(zip(("m_wing_SF_deg", "m_wing_TW_deg", "m_wing_HL"), nr["x_m"])),
                    "weights": nc["weights"],
                    "surrogate_weights": nc.get("surrogate_weights", sr["weights"]),
                    "surrogate_weights_R1_feasible": nc.get("surrogate_weights_R1_feasible", nc["R1_feasible"]),
                    "surrogate_weights_PM_min_deg": nc.get("surrogate_weights_PM_min_deg", nc["PM_min_deg"]),
                    "surrogate_weights_GM_min_db": nc.get("surrogate_weights_GM_min_db", nc["GM_min_db"]),
                    "surrogate_weights_J_Ck": nc.get("surrogate_weights_J_Ck", nc["J_Ck"]),
                    "native_controller_retuned": nc.get("native_controller_retuned", False),
                    "native_retune_evaluations": nc.get("native_retune_evaluations", 0),
                    "native_retune_failed_candidates": nc.get("native_retune_failed_candidates", 0),
                    "K_3_by_8": nc["K_3_by_8"],
                    "native_mass_kg": nr["mass_properties"]["total_mass_kg"],
                    "native_bare_mass_kg": nr["mass_properties"]["bare_mass_kg"],
                    "native_cg_basic_m": nr["mass_properties"]["cg_total_basic_m"],
                    "native_I_frd_kg_m2": nr["mass_properties"]["I_total_frd_kg_m2"],
                    "native_freq_hz_E0_first6": nr["freq_hz_first6"],
                    "native_trim_alpha_deg": nc["trim_alpha_deg"],
                    "native_trim_elevator_deg": nc["trim_elevator_deg"],
                    "native_LD": nc["LD"],
                    "native_LD_ratio": nc["LD_ratio"],
                    "native_SM": nc["SM"],
                    "native_Cn_beta_dynamic": nc["Cn_beta_dynamic"],
                    "native_LCDP": nc["LCDP"],
                    "native_eta_de": nc["eta_de"],
                    "native_eta_da": nc["eta_da"],
                    "native_eta_dr": nc["eta_dr"],
                    "native_eta_dr_roll": nc["eta_dr_roll"],
                    "native_eta_dr_caero": nr["eta_dr_caero"],
                    "native_eta_dr_roll_caero": nr["eta_dr_roll"],
                    **{f"native_{k}": nc[k] for k in ("GM_e_dB", "GM_a_dB", "GM_r_dB", "PM_e_deg", "PM_a_deg", "PM_r_deg", "rudder_peak_deg", "beta_peak_deg", "roll_t90_s", "roll_undershoot_deg", "roll_overshoot_pct", "roll_hold_error_pct", "roll_end_error_pct", "pitch_t90_s", "pitch_overshoot_pct", "pitch_decoupling_pass", "static_feasible", "R1_feasible")},
                    "native_w_tip_mm": nr["w_tip_mm"],
                    "native_J_Sk": nr["J_Sk"],
                    "native_twist_tip_deg": nr["twist_deg"],
                    "native_2p5g_stress_p995_mpa": nr["stress"]["lifting_surface_max_p995_mpa"],
                    "native_2p5g_stress_by_group_mpa": nr["stress"]["by_group_p995_mpa"],
                    "native_J_Ck": nc["J_Ck"],
                    "native_GM_min_db": nc["GM_min_db"],
                    "native_PM_min_deg": nc["PM_min_deg"],
                    "native_elevator_peak_deg": nc["elevator_peak_deg"],
                    "native_aileron_peak_deg": nc["aileron_peak_deg"],
                    "native_sol144_a5_diff_pct": nr["sol144_a5_verify"]["rel_diff_pct"] if nr["sol144_a5_verify"] else None,
                }
            )
        return {
            "strategy": label,
            "surrogate_K_A": surr_strat["K_A"],
            "surrogate_J_S": surr_strat["J_S"],
            "surrogate_J_C": surr_strat["J_C"],
            "native_K_A": nat_cl["K_A"],
            "native_J_S": max(r["J_Sk"] for r in nat_rows),
            "native_J_C": nat_cl["J_C"],
            "native_max_2p5g_stress_ratio": max(r["stress"]["stress_ratio_p995"] for r in nat_rows),
            "native_min_eta_de": min(r["eta_de"] for r in nat_cl["per_mach"]),
            "native_min_eta_da": min(r["eta_da"] for r in nat_cl["per_mach"]),
            "native_min_eta_dr": min(r["eta_dr"] for r in nat_cl["per_mach"]),
            "native_min_GM_db": nat_cl["min_GM_db"],
            "native_min_PM_deg": nat_cl["min_PM_deg"],
            "native_all_feasible": bool(
                nat_cl["ch3_static_all_ok"]
                and nat_cl["R1_all_ok"]
                and all(r["J_Sk"] <= 0.05 and abs(r["twist_deg"]) <= 2.5 and r["stress"]["stress_ratio_p995"] <= 1.0 for r in nat_rows)
                and all(all(r[k] >= 0.60 for k in ("eta_de", "eta_da", "eta_dr")) for r in nat_cl["per_mach"])
            ),
            "per_mach": pm_entries,
        }

    x_ns_ch3_ref = float(data["ch3"]["hardware"]["x_ns_basic_m"][0])
    handoff = {
        "schema": "chapter4_to_chapter5_rt_static_aeroelastic_handoff_v2",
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
            "x_w_S_star_m": hw_j["x_ns"],
            "bare_mass_kg": hw_j["bare_mass_kg"],
            "delta_bare_mass_kg": hw_j["bare_mass_kg"] - BARE_MASS_BASE_KG,
            "nonstructural_mass_kg": MASS_NS_KG,
            "total_mass_kg": hw_j["bare_mass_kg"] + MASS_NS_KG,
            "thermal_modulus_GPa_by_mach": {fc.name: fc.e_pa / 1e9 for fc in FLIGHT_CONDITIONS},
            "sigma_allow_mpa_by_mach": {fc.name: fc.sigma_allow_pa / 1e6 for fc in FLIGHT_CONDITIONS},
        },
        "ablation_structure_only_hardware": {
            "x_s_S_only_star": _xs_list_to_dict(hw_o["x_s"]),
            "x_w_R_star_m": x_ns_ch3_ref,
            "bare_mass_kg": hw_o["bare_mass_kg"],
            "delta_bare_mass_kg": hw_o["bare_mass_kg"] - BARE_MASS_BASE_KG,
        },
        "strategies": {
            "M00_ref_on_S": _build_handoff_strategy("M00_ref on (x_s^S*, x_w^S*)", m00_s, m00_s_nat, cl8["M00_ref_on_S"]),
            "P_F_S_star_knee": _build_handoff_strategy("P_F^S* (Knee, locked shared hardware)", pf_k, pf_s_nat, cl8["P_F_S_star_knee"]),
            "P_M_S_star_knee": _build_handoff_strategy("P_M^S* (Knee, locked shared hardware)", pm_k, pm_s_nat, cl8["P_M_S_star_knee"]),
        },
    }
    geometry_figures = ["fig_ch4_morph_geometry_3d_gallery.png", "fig_ch4_morph_geometry_three_view_overlay.png"]
    all_figures = list(dict.fromkeys(figures + geometry_figures))
    for filename in ("ch4_to_ch5_rt_handoff.json", "chapter4_adopted_static_strategies.json"):
        (RESULTS_DIR / filename).write_text(json.dumps(handoff, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    discrepancies = [float(r["alpha5_w_tip_rel_diff_pct"]) for r in data["step3_sol144"].values()]
    for source in (step4["configs"], step8["native_configs"]):
        discrepancies += [float(r["sol144_a5_verify"]["rel_diff_pct"]) for c in source.values() for r in c["per_mach"].values() if r.get("sol144_a5_verify")]
    closure = {}
    for key in ("P_F_S_star_knee", "P_M_S_star_knee"):
        st = handoff["strategies"][key]
        rows = st["per_mach"]
        native = [st["native_K_A"], st["native_J_S"], st["native_J_C"], max(r["native_2p5g_stress_p995_mpa"] for r in rows)]
        sr = pf_k if key.startswith("P_F") else pm_k
        predicted = [sr["K_A"], sr["J_S"], sr["J_C"], max(r["sigma_max_mpa"] for r in sr["per_mach"])]
        closure[key] = dict(zip(("K_A", "J_S", "J_C", "sigma_max_2p5g"), [100 * abs(a - b) / max(abs(b), 1e-9) for a, b in zip(predicted, native)]))
    from project_io.cbaero_fem_reader import read_native_msh
    mesh = read_native_msh(BASE_KNEE_MSH)
    durations = {}
    with (RESULTS_DIR / "selected_trajectories_native.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ma = str(float(row["Mach"]))
            durations[ma] = max(durations.get(ma, 0), float(row["time_s"]))
    summary = {
        "model": "MA37B_RT", "figures": all_figures,
        "figure_files_present": {f: (RESULTS_DIR / f).is_file() for f in all_figures},
        "mesh": {"node_count": len(mesh.xyz), "triangle_count": len(mesh.connectivity), "region_ids": sorted(set(map(int, mesh.region_ids)))},
        "baseline_verification": data["step3_summary"], "step3_sol144_three_control_comparison": data["step3_sol144"],
        "sol144_w_tip_diff_range_pct": [min(discrepancies), max(discrepancies)],
        "surrogate_7d_double_blind": step5_val, "inheritance_step4": step4,
        "hardware_step6": {k: coopt[k] for k in ("hardware_joint", "hardware_only_xs")},
        "coopt_step7": {k: coopt[k] for k in ("coopt_joint", "coopt_only_xs", "inheritance", "decomposition")},
        "adopted_hardware": handoff["adopted_shared_hardware"], "native_step8": handoff["strategies"],
        "closure_relative_error_pct": closure, "native_duration_s_by_mach": durations,
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hs = handoff["adopted_shared_hardware"]
    pf = handoff["strategies"]["P_F_S_star_knee"]
    pm = handoff["strategies"]["P_M_S_star_knee"]
    comparison = 100 * (pm["native_K_A"] / pf["native_K_A"] - 1)
    inheritance_lines = ["## 继承失效诊断：高超声速热机动应力\n"]
    inherited_stress = []
    fc8 = next(fc for fc in FLIGHT_CONDITIONS if fc.mach == 8.0)
    inheritance_lines += [
        f"在 $\\mathrm{{Ma}}={fc8.mach:.1f}$ 的 2.5g 载荷下，热折减许用应力为 $\\sigma_{{\\mathrm{{allow}}}}={fc8.sigma_allow_pa / 1e6:.2f}\\ \\mathrm{{MPa}}$。下表均取原生 SOL101 分组 p99.5，应力单位为 MPa。\n",
        r"|继承方案|$\sigma_{\mathrm{wi}}$|$\sigma_{\mathrm{wo}}$|$\sigma_{\mathrm{tail}}$|$\sigma_{\mathrm{wr}}$|$\sigma_{\mathrm{allow}}$|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("M00_ref", "$M00$"), ("PF_R_star", "$P_F^{R*}$"), ("PM_R_star_Ma8p0", "$P_M^{R*}$")):
        stress = step4["configs"][key]["per_mach"][fc8.name]["maneuver_2p5g_stress"]
        group = {k: v["p995_mpa"] for k, v in stress["by_group"].items()}
        inherited_stress.append((group, stress["sigma_allow_mpa"]))
        inheritance_lines.append(f"|{label}|" + "|".join(f"{group[k]:.3f}" for k in ("wi", "wo", "tail", "wr")) + f"|{stress['sigma_allow_mpa']:.3f}|")
    wr = [g["wr"] / allow for g, allow in inherited_stress]
    wo = [g["wo"] / allow for g, allow in inherited_stress]
    inheritance_lines.append(f"\n腹板／肋板应力比为 {min(wr):.4f} 至 {max(wr):.4f}，外翼蒙皮为 {min(wo):.4f} 至 {max(wo):.4f}。该组原生结果将腹板／肋板的强度需求与外翼蒙皮的材料余量对应起来，为共享硬件的厚度重分配提供依据。\n")
    hardware_lines = ["### 硬件协同设计与仅结构消融\n",
        "基准行采用第三章变构策略的弹性继承评价；两种硬件优化行分别采用各自的内层变构搜索结果。厚度按内翼、外翼、尾翼、腹板／肋板顺序列出。\n",
        r"|硬件|厚度 (mm)|$\Delta m_{\mathrm{struct}}$ (kg)|$x_w$ (m)|$K_A$|$J_S^S$ (%)|峰值应力比|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    baseline_hardware = coopt["inheritance"]["P_M_R_star_knee"]["elastic"]
    for label, item in ((r"基准 $(x_{s0},x_w^{R*})$", baseline_hardware),
                        (r"仅结构 $(x_s^{S,\mathrm{only}*},x_w^{R*})$", hw_o),
                        (r"联合 $(x_s^{S*},x_w^{S*})$", hw_j)):
        thickness = ", ".join(f"{base * scale:.3f}" for base, scale in zip(BASELINE_THICKNESS_MM, item["x_s"]))
        hardware_lines.append(f"|{label}|{thickness}|{item['bare_mass_kg'] - BARE_MASS_BASE_KG:+.3f}|{item['x_ns']:.5f}|{item['K_A']:.5f}|{100*item['J_S']:.4f}|{item['max_stress_ratio']:.5f}|")
    hardware_lines.append("")
    decomposition_lines = ["### 同构型同控制的六路机理分解\n",
        r"以下六路代理评价均固定 $P_M^{S*}$ 的 $(x_m,x_c)$，保持模型升级、结构重分配和质量迁移的作用可分别辨认。" + "\n",
        r"|模型与硬件|$K_A$|$J_S^S$ (%)|$J_C$|峰值应力比|R1|强度|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    dec = coopt["decomposition"]
    for key, label in (
        ("rigid_xs0_xns0", r"刚性 $(x_{s0},x_w^{R*})$"),
        ("elast_xs0_xns0", r"弹性 $(x_{s0},x_w^{R*})$"),
        ("elast_xsonly_xns0", r"弹性 $(x_s^{S,\mathrm{only}*},x_w^{R*})$"),
        ("elast_xsstar_xns0", r"弹性 $(x_s^{S*},x_w^{R*})$"),
        ("elast_xs0_xnsstar", r"弹性 $(x_{s0},x_w^{S*})$"),
        ("elast_xsstar_xnsstar", r"弹性 $(x_s^{S*},x_w^{S*})$"),
    ):
        r = dec[key]
        decomposition_lines.append(f"|{label}|{r['K_A']:.5f}|{100*r['J_S']:.4f}|{r['J_C']:.5f}|{r['max_stress_ratio']:.5f}|{'通过' if r['R1_feasible'] else '未通过'}|{'通过' if r['max_stress_ratio'] <= 1 else '超限'}|")
    ref, structure, relocation = (dec[k] for k in ("elast_xs0_xns0", "elast_xsstar_xns0", "elast_xs0_xnsstar"))
    decomposition_lines.append(f"\n单独采用联合最优结构时，峰值应力比由 {ref['max_stress_ratio']:.5f} 变为 {structure['max_stress_ratio']:.5f}；单独迁移质量站位时，$K_A$ 由 {ref['K_A']:.5f} 变为 {relocation['K_A']:.5f}。联合行给出两种调整在相同策略下的耦合响应。\n")
    controller_lines = ["### 原生闭合与冻结几何边界控制器整定\n"]
    retuned = [(label, row) for label, st in handoff["strategies"].items() for row in st["per_mach"] if row["native_controller_retuned"]]
    if retuned:
        controller_lines += [
            r"原生矩阵下先复演代理选定权重，再在固定 $x_g^*$、$(x_s^{S*},x_w^{S*})$、$x_m$ 和 Nastran 矩阵的条件下局部调整 LQI 权重。下表保留整定前后的相位裕度和控制目标；最终轨迹与增益均来自采用权重的 MATLAB 复演。" + "\n",
            r"|策略|$\mathrm{Ma}$|原权重 R1|原权重 $\mathrm{PM}_{\min}$ (deg)|采用 $\mathrm{PM}_{\min}$ (deg)|原权重 $J_{Ck}$|采用 $J_{Ck}$|",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for name, row in retuned:
            label = {"M00_ref_on_S": "$M00$", "P_F_S_star_knee": "$P_F^{S*}$", "P_M_S_star_knee": "$P_M^{S*}$"}[name]
            controller_lines.append(f"|{label}|{row['Mach']:.1f}|{'通过' if row['surrogate_weights_R1_feasible'] else '未通过'}|{row['surrogate_weights_PM_min_deg']:.6f}|{row['native_PM_min_deg']:.6f}|{row['surrogate_weights_J_Ck']:.7f}|{row['native_J_Ck']:.7f}|")
        controller_lines.append("")
    else:
        passed = all(st["native_R1_feasible"] for strat in handoff["strategies"].values() for st in strat["per_mach"])
        controller_lines.append("全部工况直接复演通过 R1，无需控制器整定。\n" if passed else "本轮未采用控制器整定；直接复演尚有 R1 未通过工况，逐工况结果如下。\n")
    controller_lines += [
        r"|策略|$\mathrm{Ma}$|$\mathrm{GM}_{\min}$ (dB)|$\mathrm{PM}_{\min}$ (deg)|$t_{90,\phi}$ (s)|$\beta_{\max}$ (deg)|$\delta_{r,\max}$ (deg)|R1|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, label in (("M00_ref_on_S", "$M00$"), ("P_F_S_star_knee", "$P_F^{S*}$"), ("P_M_S_star_knee", "$P_M^{S*}$")):
        for r in handoff["strategies"][name]["per_mach"]:
            controller_lines.append(f"|{label}|{r['Mach']:.1f}|{r['native_GM_min_db']:.4f}|{r['native_PM_min_deg']:.6f}|{r['native_roll_t90_s']:.4f}|{r['native_beta_peak_deg']:.4f}|{r['native_rudder_peak_deg']:.4f}|{'通过' if r['native_R1_feasible'] else '未通过'}|")
    controller_lines.append("")
    lines = ["# MA37B_RT 第四章静气弹协同设计\n",
        f"在相同共享硬件下，变构方案相对固定方案的原生回代平均升阻比变化为 {comparison:+.3f}%，"
        f"两者的 $K_A$ 分别为 {pm['native_K_A']:.5f} 与 {pf['native_K_A']:.5f}，"
        f"$J_S^S$ 分别为 {pm['native_J_S']:.5f} 与 {pf['native_J_S']:.5f}，"
        f"$J_C$ 分别为 {pm['native_J_C']:.5f} 与 {pf['native_J_C']:.5f}。"
        f"逐工况联合判据满足情况为固定方案{'全部满足' if pf['native_all_feasible'] else '存在未满足项'}、"
        f"变构方案{'全部满足' if pm['native_all_feasible'] else '存在未满足项'}。\n",
        "## 原生算子与独立预测精度\n",
        f"基准表面网格含 {len(mesh.xyz):,} 个节点和 {len(mesh.connectivity):,} 个三角形，覆盖 {len(set(mesh.region_ids))} 个区域。"
        r"气动力模型包含 11 个升力面和 ELEV、AIL、RUDDER 三个控制面。纯弹性翼尖扭转由前后缘相对平移在未加载变构弦线法向上的分量求得，剔除几何预扭。"
        r"V 形尾翼方向舵以背风屏蔽后的刚性舵效为基底，使用 $\eta_{\delta_r}^{\mathrm{CAERO}}$ 及对应滚转比值作比例一致融合；模型采用 XZ 平面对称投影，并在当前质心接口组合五组弹性导数与质量惯量。" + "\n",
        f"跨基准、继承与回代构型的原生 SOL 144 与 24 阶模态翼尖挠度相对偏差为 {min(discrepancies):.4f}% 至 {max(discrepancies):.4f}%。"
        f"七维 DOE 共 {step5_val['train_count'] + step5_val['holdout_count']} 个样本，其中 {step5_val['train_count']} 个训练样本、"
        f"{step5_val['holdout_count']} 个双盲留出样本；中位 $Q^2_{{\\mathrm{{LOOCV}}}}$ 为 {step5_val['overall_median_loocv_R2']:.5f}，"
        f"双盲中位 $R^2$ 为 {step5_val['overall_median_holdout_R2']:.5f}。\n",
        "![原生校验与双盲代理精度](fig_ch4_verify_and_surrogate.png)\n",
        *inheritance_lines,
        "## 共享硬件与协同权衡\n",
        f"路线 A 先联合选择结构厚度与非结构质量站位，再锁定硬件优化变构与控制。采用的厚度缩放为 $x_s^{{S*}}=[{', '.join(f'{x:.5f}' for x in hw_j['x_s'])}]$，"
        f"$x_w^{{S*}}={hs['x_w_S_star_m']:.5f}\\ \\mathrm{{m}}$，总质量 {hs['total_mass_kg']:.3f} kg，结构质量变化 {hs['delta_bare_mass_kg']:+.3f} kg。\n",
        *hardware_lines,
        "![硬件前沿、厚度重分配与热应力](fig_ch4_hardware_pareto_and_redistribution.png)\n",
        r"三目标前沿同时保留 $K_A$、$J_S^S$ 与 $J_C$；六路机理分解固定变构与控制参数，分别辨认模型、结构和质量布置的作用。" + "\n",
        *decomposition_lines,
        "![协同前沿与机理分解](fig_ch4_coopt_pareto_and_decomposition.png)\n",
        "## 变构规律与三舵协同\n",
        r"RT 变构变量依次为外翼上反 $\Gamma_o$、翼尖扭转 $\theta_{\mathrm{tw}}$ 与外翼后掠 $H_L$；V 形尾翼与方向舵几何保持固定。" + "\n",
        r"|方案|$\mathrm{Ma}$|$\Gamma_o$ (deg)|$\theta_{\mathrm{tw}}$ (deg)|$H_L$ (mm)|$L/D$|$\delta_e$ (deg)|$\eta_{\delta_r}$|$w_{\mathrm{tip}}$ (mm)|$\lvert\Delta\theta_{\mathrm{tip,el}}\rvert$ (deg)|应力 (MPa)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, st in (("固定", pf), ("变构", pm)):
        for r in st["per_mach"]:
            xm = r["x_m"]
            lines.append(f"|{tag}|{r['Mach']:g}|{xm['m_wing_SF_deg']:.4f}|{xm['m_wing_TW_deg']:.4f}|{xm['m_wing_HL']:.2f}|{r['native_LD']:.4f}|{r['native_trim_elevator_deg']:.3f}|{r['native_eta_dr']:.5f}|{r['native_w_tip_mm']:.3f}|{abs(r['native_twist_tip_deg']):.4f}|{r['native_2p5g_stress_p995_mpa']:.3f}|")
    lines += ["\n![变构与闭环裕度](fig_ch4_morph_schedule_and_margins.png)\n",
        "![原生三维构型](fig_ch4_morph_geometry_3d_gallery.png)\n", "![三视图与外翼局部轮廓](fig_ch4_morph_geometry_three_view_overlay.png)\n",
        "## 回代闭合与非线性姿态响应\n"]
    for tag, key in (("固定", "P_F_S_star_knee"), ("变构", "P_M_S_star_knee")):
        err = closure[key]
        lines.append(f"{tag}方案的 $K_A$、$J_S^S$、$J_C$ 与峰值机动应力相对原生回代误差依次为 " + "、".join(f"{v:.4f}%" for v in err.values()) + "。\n")
    lines += [*controller_lines, "![代理与原生闭合误差](fig_ch4_native_backsub_closure.png)\n",
        "三输入 14 状态 BTT-LQI 以八维权重整定，先按 rank 筛选约束，再按 $J_C$ 排序。俯仰与滚转指令分别为 $+2^\\circ$ 与 $+5^\\circ$，图中指令逐点读取原生轨迹文件。"
        + "各工况时长为 " + "、".join(f"$\\mathrm{{Ma}}={ma}$：{t:g} s" for ma, t in sorted(durations.items(), key=lambda item: float(item[0]))) + "。\n",
        "![五马赫三输入非线性响应](fig_ch4_closedloop_time_responses.png)\n",
        r"第 5 章交接同时保存质量惯量、八维权重、三输入八状态增益矩阵与三舵裕度；原生可行判据联合检查静态配平、R1、应力比、$J_S^S\le0.05$、$\lvert\Delta\theta_{\mathrm{tip,el}}\rvert\le2.5^\circ$ 及三舵效率不低于 0.60。上述结果对应离散冻结轨迹点的静气弹与姿态内环评价。" + "\n"]
    (RESULTS_DIR / "MA37B_RT_Ch4_Static_Aeroelastic_report.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = ["MA37B_RT 第四章产物（SI；图 300 DPI）", f"DOE: {step5_val['train_count'] + step5_val['holdout_count']} = {step5_val['train_count']} train + {step5_val['holdout_count']} double-blind holdout", "来源：" + str(CH3_HANDOFF_JSON)]
    manifest += [f"{f} — {'已生成' if (RESULTS_DIR/f).is_file() else '待原生网格生成'}" for f in all_figures]
    manifest += ["ch4_to_ch5_rt_handoff.json / chapter4_adopted_static_strategies.json：同一 RT 交接内容，逐工况 SI 质量惯量、构型、权重、增益与原生指标。", "analysis_summary.json：Step 3/4/5/6/7/8 指标、三舵效核对、闭合误差和图文件状态。", "selected_trajectories_native.csv：原生 MATLAB pitch/roll 21 列轨迹，角度 rad、时间 s。", "MA37B_RT_Ch4_Static_Aeroelastic_report.md：VNote 分析报告。", "ch4_morph_geometry_summary.json：原生网格位移、尺寸和布局 QA（网格可用时生成）。"]
    (RESULTS_DIR / "文件说明.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    task = [f"采用父级任务：{CH4_OUTPUT_ROOT.name}；Step 8 原生回代；subdivision={CAERO_SUBDIVISION_DEFAULT}，SOL144 核对偏差 {min(discrepancies):.4f}%..{max(discrepancies):.4f}%。",
        "状态：后处理产物已生成；原生联合可行性：" + str({k: v["native_all_feasible"] for k, v in handoff["strategies"].items()}),
        "报告：results_analysis/MA37B_RT_Ch4_Static_Aeroelastic_report.md", "入口：Nastran.ch4_step8_backsub_and_report；SOL103/GAF/SOL144 -> SOL101 -> MATLAB -> 图与报告；固定配置求解容差沿用上游原生输入。",
        f"来源 {CH3_HANDOFF_JSON} -> step4 继承策略、step6_7 对照及 Step 8 构型/权重；仅引用相应 RT 字段。",
        f"来源 {BASE_KNEE_BDF} / {BASE_KNEE_MSH} -> Step 8 结构与几何基底；{MORPH_DOE_61_CBAERO_CSV} -> M00 参考量。",
        "step3_baseline_verify：本次读取汇总，独立基准验证；step4_ch3_inheritance：本次读取汇总，继承重评与应力对照；step5_doe_7d：本次读取代理与双盲指标。",
        f"DOE {step5_val['train_count'] + step5_val['holdout_count']} = {step5_val['train_count']} train + {step5_val['holdout_count']} holdout。",
        "step6_7_coopt：本次读取硬件和策略候选；step8_backsubstitution：本次读取原生回代汇总；results_analysis：本次生成图表、交接和报告。"]
    task += [f"step8_backsubstitution/{c['name']}：{c['strategy']}，x_m={c['x_m']}，Mach={c['machs']}；structure/aero/sol103/gaf/sol144/sol101 依赖按 step8_meta.json。" for c in build_adopted_backsub_configs(coopt)[2]]
    known = {"step3_baseline_verify", "step4_ch3_inheritance", "step5_doe_7d", "step6_7_coopt", "step8_backsubstitution", "results_analysis"}
    task += [f"{p.name}：本次未参与。" for p in sorted(CH4_OUTPUT_ROOT.iterdir()) if p.is_dir() and p.name not in known]
    task += ["图表："] + manifest[3:3+len(all_figures)]
    (CH4_OUTPUT_ROOT / "任务说明.txt").write_text("\n".join(task) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="Full geometry, remote Stage-0/1 and local replay/report.")
    modes.add_argument("--stage1-only", action="store_true", help="Reuse Stage-0; run remote SOL101 and local replay/report.")
    modes.add_argument("--postprocess-only", action="store_true", help="Local extraction/replay/report from existing Stage-0/1.")
    modes.add_argument("--plots-only", action="store_true", help="Figures/report from existing summary and trajectory CSV.")
    ap.add_argument("--password", default=None, help="SSH password; defaults to get_ssh_password() only on remote execution.")
    args = ap.parse_args()
    if not args.plots_only:
        if args.postprocess_only or args.stage1_only:
            meta = json.loads((BACKSUB_DIR / "step8_meta.json").read_text(encoding="utf-8"))
        else:
            coopt = json.loads((STEP67_DIR / "ch4_coopt_summary.json").read_text(encoding="utf-8"))
            xs_star, xns_star, configs = build_adopted_backsub_configs(coopt)
            meta = prepare_and_run_stage0_backsub(xs_star, xns_star, configs, args.password, run_remote=args.run)
            if not args.run:
                print(f"Prepared Step 8 Stage-0 decks for {len(configs)} configs.")
                return
        postprocess_backsub_and_closedloop(meta, args.password, run_sol101=args.run or args.stage1_only)
    data = _load_all_artifacts()
    figures = generate_all_figures(data)
    write_deliverables_and_report(data, figures)
    from Nastran.ch4_plot_geometry import extract_ch4_configs_and_meshes, generate_ch4_geometry_figures
    handoff_path = RESULTS_DIR / "ch4_to_ch5_rt_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    # Missing native meshes leave explicit pending figure entries; malformed meshes fail QA.
    try:
        extract_ch4_configs_and_meshes(handoff, BACKSUB_DIR, BASE_KNEE_MSH)
    except FileNotFoundError:
        print("Native geometry figures pending: Step 8 meshes are incomplete.")
    else:
        generate_ch4_geometry_figures(handoff_path, BACKSUB_DIR, BASE_KNEE_MSH, RESULTS_DIR)
        write_deliverables_and_report(data, figures)
    print("Report:", RESULTS_DIR / "MA37B_RT_Ch4_Static_Aeroelastic_report.md")


if __name__ == "__main__":
    main()
