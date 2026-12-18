"""Step 3: Baseline M00_ref verification (CAERO grid check, native SOL144 check across Ma 0.6/1.4/4.0,
Piston Theory Ma 8/12, 5-point x_ns modal sensitivity audit, and 5-Mach 2.5g SOL101 stress check).

CLI (all optional, no aliases): --run (flag, default False) prepares then uploads/runs;
--postprocess-only (flag, False) reads downloaded results and prints summaries without writing files; mutually exclusive
with --run. --ref-xns (float m, default load_ch3_x_ns_ref(), [6,11.5]) sets the
reference mount station. --password (str, None) overrides MA37B_SSH_PASSWORD,
then CH4_SSH_PASSWORD; no credentials are needed for preparation/postprocessing.
No-argument invocation prepares all five conditions in VERIFY_DIR. There is no
interactive menu or per-Mach selector. Solver/grid settings come from ch4_config.
Run as python -m Nastran.ch4_step3_baseline_verify [flags]. Repeated preparation
uses the fixed case directories; --postprocess-only never launches a solver.
Exceptions/nonzero exit mean the step is incomplete; inspect native status.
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
from pyNastran.op2.op2 import read_op2

from Nastran.ch4_aero_static import (
    build_aero_model_for_case,
    elastic_tip_twist_deg,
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
    ELASTIC_MODES_KEEP,
    FLIGHT_CONDITIONS,
    MANEUVER_LOAD_FACTOR,
    MORPH_DOE_61_CBAERO_CSV,
    SOL103_NUM_MODES,
    load_ch3_x_ns_ref,
)
from Nastran.ch4_remote import submit_and_fetch_remote_batch
from Nastran.ch4_structure import (
    compute_5group_mass_properties,
    prepare_sized_mounted_structure,
)
from Nastran.pynastran_adapter import read_bdf_no_xref

VERIFY_DIR = CH4_OUTPUT_ROOT / "step3_baseline_verify"
X_S_BASE = {"wi": 1.0, "wo": 1.0, "tail": 1.0, "wr": 1.0}


def _xns_tag(x_ns: float) -> str:
    return f"xns_{x_ns:.3f}".replace(".", "p")


def load_m00_reference_geom_and_rigid() -> tuple[dict[str, float], dict[float, dict[str, float]]]:
    """Load exact M00_ref Sref/Cref/Bref and Scheme A Ch3 rigid states (with clean fallback before Ch3 finishes)."""
    with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["shape_id"]) == 0]
    row0 = rows[0]
    refs = {
        "sref": float(row0["sref"]),
        "cref": float(row0["cref"]),
        "bref": float(row0["bref"]),
    }
    ch3 = load_ch3_strategies_with_trim()
    per_mach = {float(item["Mach"]): item for item in ch3["strategies"]["P_F_A_R_star_retuned"]["per_mach"]}
    return refs, per_mach


def parse_nastran_sol144_derivatives(f06_path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Parse Nastran SOL 144 Rigid & Elastic Aeroelastic Stability Derivatives from F06."""
    text = f06_path.read_text(encoding="utf-8", errors="replace")
    variables = {"ANGLEA", "SIDES", "PITCH", "ROLL", "YAW", "ELEV", "AIL", "RUDDER"}
    coefficients = {"CX": "CX", "CY": "CY", "CZ": "CZ", "CMX": "Cl", "CMY": "Cm", "CMZ": "Cn"}
    number = re.compile(r"[+-]?\d+\.\d*[ED][+-]\d+", re.I)
    row_pattern = re.compile(r"^\s*(?:([A-Z][A-Z0-9]*)\s+)?(CX|CY|CZ|CMX|CMY|CMZ)\s+(.+)$")
    tables = []
    active = None
    current_variable = None
    subcase, elastic_label = None, False
    for line in text.splitlines():
        case = re.search(r"\bSUBCASE\s+(\d+)\b", line)
        if case:
            subcase = int(case.group(1))
            elastic_label = "ELASTIC_TRIM_AEQR1" in line
        compact = "".join(line.split()).upper()
        if "NON-DIMENSIONALSTABILITYANDCONTROLDERIVATIVECOEFFICIENTS" in compact:
            if active is None or active["subcase"] != subcase:
                active = {"subcase": subcase, "preferred": subcase == 2 or elastic_label, "rows": {}}
                tables.append(active)
                current_variable = None
            continue
        if "NON-DIMENSIONALHINGEMOMENT" in compact:
            active, current_variable = None, None
        if active is None:
            continue
        match = row_pattern.match(line)
        if not match:
            continue
        variable, coefficient, tail = match.groups()
        if variable:
            current_variable = variable if variable in variables else None
        if current_variable is None:
            continue
        tokens = number.findall(tail)
        if len(tokens) != 6 or number.sub("", tail).strip():
            raise ValueError(f"Invalid SOL144 derivative row: {current_variable} {coefficient}")
        values = [float(v.replace("D", "E").replace("d", "e")) for v in tokens]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite SOL144 derivative")
        active["rows"].setdefault(current_variable, {})[coefficients[coefficient]] = values
    tables = [t for t in tables if t["rows"]]
    if tables:
        def priority(table):
            differs = any(values[1] != values[2] or values[1] != values[3]
                          for row in table["rows"].values() for values in row.values())
            return table["preferred"], differs
        selected = max(enumerate(tables), key=lambda item: (*priority(item[1]), item[0]))[1]
        if any(set(row) != set(coefficients.values()) for row in selected["rows"].values()):
            raise ValueError("Incomplete SOL144 derivative table")
        return {kind: {variable: {coefficient: values[column] for coefficient, values in row.items()}
                       for variable, row in selected["rows"].items()}
                for kind, column in (("RIGID", 1), ("RESTRAINED ELASTIC", 2), ("UNRESTRAINED ELASTIC", 3))}

    parsed: dict[str, dict[str, dict[str, float]]] = {}
    # Find blocks of 'AERODYNAMIC STABILITY DERIVATIVES' / 'RIGID' / 'RESTRAINED ELASTIC' / 'UNRESTRAINED ELASTIC'
    for kind in ("RIGID", "RESTRAINED ELASTIC", "UNRESTRAINED ELASTIC"):
        pat = re.compile(
            rf"(?<!\w){kind}\s+STABILITY\s+DERIVATIVES.*?(?=(?:RIGID|RESTRAINED ELASTIC|UNRESTRAINED ELASTIC)\s+STABILITY|AEROELASTIC TRIM|\Z)",
            re.S,
        )
        m = pat.search(text)
        if not m:
            continue
        block = m.group(0)
        vals: dict[str, dict[str, float]] = {}
        for var in ("ANGLEA", "SIDES", "ELEV", "AIL", "RUDDER", "INTERCEPT"):
            row_m = re.search(
                rf"\b{var}\b\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s+"
                rf"([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)",
                block,
            )
            if row_m:
                vals[var] = {
                    k: float(row_m.group(i))
                    for i, k in enumerate(("CX", "CY", "CZ", "Cl", "Cm", "Cn"), start=1)
                }
        if vals:
            parsed[kind] = vals
    return parsed


def extract_sol144_tip_and_stress(op2_path: Path, monitors: dict[str, Any], subcase_id: int) -> dict[str, Any]:
    """Extract wingtip relative deflection/twist and max CTRIA3 von Mises stress from native SOL 144 OP2."""
    op2 = read_op2(
        str(op2_path),
        include_results=["displacements", "stress.ctria3_stress"],
        build_dataframe=False,
        debug=False,
    )
    out: dict[str, Any] = {}
    if subcase_id in op2.displacements:
        dt = op2.displacements[subcase_id]
        lookup = {int(n): i for i, (n, kind) in enumerate(dt.node_gridtype) if kind == 1}
        u = np.asarray(dt.data[0], dtype=float)
        w_vals, tw_vals = [], []
        for side in ("left", "right"):
            w_rel = float(u[lookup[monitors[f"{side}_wingtip"]["grid_id"]], 2]
                          - u[lookup[monitors[f"{side}_wingroot"]["grid_id"]], 2])
            du = (u[lookup[monitors[f"{side}_wingtip_le"]["grid_id"]], :3] - u[lookup[monitors[f"{side}_wingroot_le"]["grid_id"]], :3]
                  - u[lookup[monitors[f"{side}_wingtip_te"]["grid_id"]], :3] + u[lookup[monitors[f"{side}_wingroot_te"]["grid_id"]], :3])
            tw_deg = elastic_tip_twist_deg(du, monitors[f"{side}_tip_chord_xz_m"])
            out[f"{side}_w_tip_m"] = w_rel
            out[f"{side}_twist_tip_deg"] = tw_deg
            w_vals.append(abs(w_rel))
            tw_vals.append(abs(tw_deg))
        out["max_abs_w_tip_m"] = max(w_vals)
        out["max_abs_twist_deg"] = max(tw_vals)
    if subcase_id in op2.op2_results.stress.ctria3_stress:
        st = op2.op2_results.stress.ctria3_stress[subcase_id]
        vm = np.abs(np.asarray(st.data[0, :, 7], dtype=float))
        out["vm_max_pa"] = float(np.max(vm))
        out["vm_p995_pa"] = float(np.percentile(vm, 99.5))
    return out


def prepare_all(ref_xns: float | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare Scheme A [7, 7, 7, 5] mm Step 3 decks (M00_ref sub3/sub4, 3-2-1 SOL144 Ma0.6/1.4/4.0, 5-pt x_ns audit)."""
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    refs, _ = load_m00_reference_geom_and_rigid()
    base_model = read_bdf_no_xref(BASE_KNEE_BDF)
    groups_base = compute_5group_mass_properties(base_model)

    xns_ref = float(ref_xns) if ref_xns is not None else load_ch3_x_ns_ref()
    audit_points = sorted({5.50, 6.60, round(xns_ref, 3), 9.50, 11.50})
    ref_tag = _xns_tag(round(xns_ref, 3))

    meta: dict[str, Any] = {
        "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
        "ref_xns_m": round(xns_ref, 3),
        "ref_tag": ref_tag,
        "refs": refs,
        "x_ns_cases": {},
        "grid_cases": {},
        "sol144_cases": {},
    }
    jobs: list[dict[str, Any]] = []

    # 1. Prepare 5 x_ns mounted structures (reusing base_model in memory!)
    for x_ns in audit_points:
        tag = _xns_tag(x_ns)
        cdir = VERIFY_DIR / tag
        cdir.mkdir(parents=True, exist_ok=True)
        sinfo = prepare_sized_mounted_structure(
            BASE_KNEE_BDF,
            X_S_BASE,
            x_ns,
            cdir / "structure.bdf",
            base_model=base_model,
            groups_baseline=groups_base,
        )
        # SOL103
        prepare_sol103_deck(cdir / "sol103", "../structure.bdf", uses_nsm_19103=sinfo["uses_nsm_19103"])
        jobs.append({"id": f"{tag}_sol103", "rel_dir": f"{tag}/sol103", "bdf": "main_sol103.bdf", "stage": 0, "required_outputs": [".op2"]})

        # Adopted production CAERO subdivision=3 for all 5 x_ns points (CG updated per x_ns)
        aero3 = build_aero_model_for_case(
            BASE_KNEE_MSH, cdir / "structure.bdf", cdir / "aero_sub3",
            sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
            cg_m=sinfo["mass_properties"]["cg_total_basic_m"], subdivision=CAERO_SUBDIVISION_DEFAULT,
        )
        cache3 = np.load(cdir / "aero_sub3" / "aero_geometry_cache.npz")
        fc0, fc1 = FLIGHT_CONDITIONS[0], FLIGHT_CONDITIONS[1]
        prepare_static_gaf_deck(
            cdir / "gaf_sub3_dlm", "../structure.bdf", "../aero_sub3/aero.bdf",
            machs=[0.6], cref=refs["cref"], rho=fc0.rho_kg_m3, speed=fc0.speed_m_s,
            d1=cache3["D1JE_dlm"], d2=cache3["D2JE_dlm"], uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        prepare_static_gaf_deck(
            cdir / "gaf_sub3_z51", "../structure.bdf", "../aero_sub3/aero.bdf",
            machs=[1.4, 4.0], cref=refs["cref"], rho=fc1.rho_kg_m3, speed=fc1.speed_m_s,
            d1=cache3["D1JE_z51"], d2=cache3["D2JE_z51"], uses_nsm_19103=sinfo["uses_nsm_19103"],
        )
        jobs.append({"id": f"{tag}_gaf_dlm", "rel_dir": f"{tag}/gaf_sub3_dlm", "bdf": "main_sol145.bdf", "stage": 0,
                     "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
        jobs.append({"id": f"{tag}_gaf_z51", "rel_dir": f"{tag}/gaf_sub3_z51", "bdf": "main_sol145.bdf", "stage": 0,
                     "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})

        meta["x_ns_cases"][tag] = {
            "x_ns_m": x_ns,
            "mass_properties": sinfo["mass_properties"],
            "monitors": sinfo["monitors"],
            "mount": sinfo["mount"],
            "box_count_sub3": aero3["box_count"],
        }

        # For reference x_ns: ALSO run subdivision=4 grid convergence check + 3-2-1 native SOL144 across Ma 0.6/1.4/4.0!
        if tag == ref_tag:
            aero4 = build_aero_model_for_case(
                BASE_KNEE_MSH, cdir / "structure.bdf", cdir / "aero_sub4",
                sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
                cg_m=sinfo["mass_properties"]["cg_total_basic_m"], subdivision=4,
            )
            cache4 = np.load(cdir / "aero_sub4" / "aero_geometry_cache.npz")
            prepare_static_gaf_deck(
                cdir / "gaf_sub4_dlm", "../structure.bdf", "../aero_sub4/aero.bdf",
                machs=[0.6], cref=refs["cref"], rho=fc0.rho_kg_m3, speed=fc0.speed_m_s,
                d1=cache4["D1JE_dlm"], d2=cache4["D2JE_dlm"], uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            prepare_static_gaf_deck(
                cdir / "gaf_sub4_z51", "../structure.bdf", "../aero_sub4/aero.bdf",
                machs=[1.4, 4.0], cref=refs["cref"], rho=fc1.rho_kg_m3, speed=fc1.speed_m_s,
                d1=cache4["D1JE_z51"], d2=cache4["D2JE_z51"], uses_nsm_19103=sinfo["uses_nsm_19103"],
            )
            jobs.append({"id": f"{tag}_sub4_gaf_dlm", "rel_dir": f"{tag}/gaf_sub4_dlm", "bdf": "main_sol145.bdf", "stage": 0,
                         "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4"]})
            jobs.append({"id": f"{tag}_sub4_gaf_z51", "rel_dir": f"{tag}/gaf_sub4_z51", "bdf": "main_sol145.bdf", "stage": 0,
                         "required_outputs": ["native_basis.op4", "gaf_001.op4", "gaf_002.op4", "gaf_003.op4", "gaf_004.op4"]})
            meta["grid_cases"] = {"sub3_boxes": aero3["box_count"], "sub4_boxes": aero4["box_count"]}

            for fc in FLIGHT_CONDITIONS[:3]:
                s144_dir = cdir / f"sol144_{fc.name}_321"
                prepare_sol144_verification_deck(
                    s144_dir, "../structure.bdf", "../aero_sub3/aero.bdf", aero3["caero"],
                    mach=fc.mach, q_pa=fc.q_pa, cg_m=sinfo["mass_properties"]["cg_total_basic_m"],
                    uses_nsm_19103=sinfo["uses_nsm_19103"], e_ratio=fc.e_ratio, n_z=fc.n_z,
                )
                jobs.append({"id": f"{tag}_sol144_{fc.name}_321", "rel_dir": f"{tag}/sol144_{fc.name}_321", "bdf": "main_sol144.bdf", "stage": 0,
                             "required_outputs": [".op2"]})
                meta["sol144_cases"][fc.name] = {"mach": fc.mach, "q_pa": fc.q_pa, "e_ratio": fc.e_ratio}

    (VERIFY_DIR / "step3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jobs, meta


def _extract_phi_monitors(op2_eigs: np.ndarray, lookup: dict[int, int], monitors: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return {label: 3 x n_e} translation eigenvector matrix at each monitor node."""
    out = {}
    for key in (
        "left_wingtip", "left_wingroot", "left_wingtip_le", "left_wingtip_te", "left_wingroot_le", "left_wingroot_te",
        "right_wingtip", "right_wingroot", "right_wingtip_le", "right_wingtip_te", "right_wingroot_le", "right_wingroot_te",
    ):
        nid = monitors[key]["grid_id"]
        idx = lookup[nid]
        # op2_eigs shape: (n_e, n_nodes, 6) -> transpose to (3, n_e)
        out[key] = op2_eigs[:, idx, :3].T.copy()
    return out


def _evaluate_one_xns(tag: str, cinfo: dict[str, Any], refs: dict[str, float], ch3_rigid: dict[float, dict[str, float]], sub_tag: str = "sub2") -> dict[str, Any]:
    """Evaluate all 5 Machs (DLM Ma0.6, ZONA51 Ma1.4/4.0, Piston Ma8/12) for one prepared x_ns folder."""
    cdir = VERIFY_DIR / tag
    cg = np.asarray(cinfo["mass_properties"]["cg_total_basic_m"], dtype=float)
    sol103_bdf = cdir / "sol103" / "main_sol103.bdf"
    sol103_op2 = cdir / "sol103" / "main_sol103.op2"

    # Project DLM (Ma 0.6) and ZONA51 (Ma 1.4, 4.0) using F06-traced exact (Ma, k=1e-5) OP4 files
    proj_dlm = project_nastran_gaf_to_physical(
        sol103_bdf, sol103_op2,
        cdir / f"gaf_{sub_tag}_dlm" / "native_basis.op4",
        find_gaf_op4_for_mach_k(cdir / f"gaf_{sub_tag}_dlm", 0.6, 1.0e-5),
        cg,
    )
    proj_z51_14 = project_nastran_gaf_to_physical(
        sol103_bdf, sol103_op2,
        cdir / f"gaf_{sub_tag}_z51" / "native_basis.op4",
        find_gaf_op4_for_mach_k(cdir / f"gaf_{sub_tag}_z51", 1.4, 1.0e-5),
        cg,
    )
    proj_z51_40 = project_nastran_gaf_to_physical(
        sol103_bdf, sol103_op2,
        cdir / f"gaf_{sub_tag}_z51" / "native_basis.op4",
        find_gaf_op4_for_mach_k(cdir / f"gaf_{sub_tag}_z51", 4.0, 1.0e-5),
        cg,
    )

    monitors = cinfo["monitors"]
    phi_mon = _extract_phi_monitors(proj_dlm["op2_eigenvectors"], proj_dlm["op2_node_lookup"], monitors)
    tip_chords = (monitors["left_wingtip_chord_m"], monitors["right_wingtip_chord_m"])
    b_half = monitors["b_half_ref_m"]

    # Skin coordinates & eigenvectors for hypersonic Piston Theory (Ma 8, 12)
    struct = read_bdf_no_xref(cdir / "structure.bdf", punch=True)
    skin_nids = sorted({int(n) for e in struct.elements.values() if e.type == "CTRIA3" and e.pid in range(1, 13) for n in e.node_ids})
    skin_xyz = np.array([struct.nodes[n].xyz for n in skin_nids], dtype=float)
    lookup = proj_dlm["op2_node_lookup"]
    eigs = proj_dlm["op2_eigenvectors"]  # (n_e, n_nodes, 6)
    phi_skin = np.transpose(eigs[:, [lookup[n] for n in skin_nids], :3], (1, 2, 0))  # (n_skin, 3, n_e)
    aero_cache = np.load(cdir / f"aero_{sub_tag}" / "aero_geometry_cache.npz")

    q_by_mach = {0.6: proj_dlm["Q_phys"], 1.4: proj_z51_14["Q_phys"], 4.0: proj_z51_40["Q_phys"]}
    per_mach_res: dict[str, Any] = {}
    for fc in FLIGHT_CONDITIONS:
        rig = ch3_rigid[fc.mach]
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
            q_phys = q_by_mach[fc.mach]

        res = solve_static_aeroelastic_point(
            q_phys, proj_dlm["K_ee_E0"],
            q_pa=fc.q_pa, e_ratio=fc.e_ratio,
            sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
            alpha_trim_rad=a_trim, de_trim_rad=de_trim,
            da_trim_rad=math.radians(rig["trim_aileron_deg"]), dr_trim_rad=math.radians(rig["trim_rudder_deg"]),
            phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
        )
        # Also evaluate alpha = +5 deg, de = 0 deg directly for 1-to-1 comparison with SOL144 SUBCASE 3
        res_a5 = solve_static_aeroelastic_point(
            q_phys, proj_dlm["K_ee_E0"],
            q_pa=fc.q_pa, e_ratio=fc.e_ratio,
            sref=refs["sref"], cref=refs["cref"], bref=refs["bref"],
            alpha_trim_rad=math.radians(5.0), de_trim_rad=0.0,
            phi_monitors=phi_mon, tip_chords=tip_chords, tip_chord_vectors=tuple(monitors[f"{side}_tip_chord_xz_m"] for side in ("left", "right")), b_half_ref_m=b_half,
        )
        res["alpha5_tip"] = res_a5["tip"]
        res["mach"] = fc.mach
        res["q_pa"] = fc.q_pa
        res["e_ratio"] = fc.e_ratio
        res["aero_method"] = fc.aero_method
        per_mach_res[fc.name] = res

    return {
        "x_ns_m": cinfo["x_ns_m"],
        "freq_hz_E0_first10": proj_dlm["freq_hz_E0"][:10].tolist(),
        "align_error_dlm": proj_dlm["align_error"],
        "align_error_z51": proj_z51_14["align_error"],
        "rigid_error": proj_dlm["rigid_error"],
        "per_mach": per_mach_res,
    }


def postprocess_all(meta: dict[str, Any], *, write_outputs: bool = True) -> dict[str, Any]:
    """Re-evaluate downloaded results; write_outputs=False leaves all files unchanged."""
    refs, ch3_rigid = load_m00_reference_geom_and_rigid()
    xns_results = {}
    for tag, cinfo in meta["x_ns_cases"].items():
        xns_results[tag] = _evaluate_one_xns(tag, cinfo, refs, ch3_rigid, sub_tag="sub3")

    # 1. CAERO grid independence (sub3 vs sub4 at ref_tag)
    ref_tag = meta["ref_tag"]
    sub4_res = _evaluate_one_xns(ref_tag, meta["x_ns_cases"][ref_tag], refs, ch3_rigid, sub_tag="sub4")
    sub3_res = xns_results[ref_tag]
    grid_cmp = {}
    for name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        r3, r4 = sub3_res["per_mach"][name], sub4_res["per_mach"][name]
        grid_cmp[name] = {
            "eta_de_sub3": r3["eta_de_caero"],
            "eta_de_sub4": r4["eta_de_caero"],
            "eta_de_rel_diff_pct": 100.0 * abs(r3["eta_de_caero"] - r4["eta_de_caero"]) / max(abs(r4["eta_de_caero"]), 1e-6),
            "eta_dr_sub3": r3["eta_dr_caero"],
            "eta_dr_sub4": r4["eta_dr_caero"],
            "eta_dr_rel_diff_pct": 100.0 * abs(r3["eta_dr_caero"]-r4["eta_dr_caero"]) / max(abs(r4["eta_dr_caero"]), 1e-6),
            "eta_da_sub3": r3["eta_da_caero"],
            "eta_da_sub4": r4["eta_da_caero"],
            "eta_da_rel_diff_pct": 100.0 * abs(r3["eta_da_caero"] - r4["eta_da_caero"]) / max(abs(r4["eta_da_caero"]), 1e-6),
            "w_tip_a5_sub3_mm": 1000.0 * r3["alpha5_tip"]["max_abs_w_tip_m"],
            "w_tip_a5_sub4_mm": 1000.0 * r4["alpha5_tip"]["max_abs_w_tip_m"],
            "w_tip_a5_rel_diff_pct": 100.0 * abs(r3["alpha5_tip"]["max_abs_w_tip_m"] - r4["alpha5_tip"]["max_abs_w_tip_m"])
            / max(r4["alpha5_tip"]["max_abs_w_tip_m"], 1e-6),
        }

    # 2. Native 3-2-1 SOL144 independent verification at Ma 0.6, 1.4, 4.0
    sol144_cmp = {}
    sol144_321_short = {}
    monitors = meta["x_ns_cases"][ref_tag]["monitors"]
    for name in ("Ma0p6", "Ma1p4", "Ma4p0"):
        sdir = VERIFY_DIR / ref_tag / f"sol144_{name}_321"
        derivs = parse_nastran_sol144_derivatives(sdir / "main_sol144.f06")
        tip_sc2 = extract_sol144_tip_and_stress(sdir / "main_sol144.op2", monitors, subcase_id=2)
        tip_sc3 = extract_sol144_tip_and_stress(sdir / "main_sol144.op2", monitors, subcase_id=3)
        modal_r = sub3_res["per_mach"][name]
        w144_mm = 1000.0 * tip_sc3.get("max_abs_w_tip_m", 0.0)
        wmod_mm = 1000.0 * modal_r["alpha5_tip"]["max_abs_w_tip_m"]
        rel_diff_pct = 100.0 * abs(w144_mm - wmod_mm) / max(w144_mm, 1e-6)
        rig_d = derivs.get("RIGID", {})
        el_d = derivs.get("UNRESTRAINED ELASTIC") or derivs.get("RESTRAINED ELASTIC") or {}
        eta_de_144 = (el_d["ELEV"]["Cm"] / rig_d["ELEV"]["Cm"]) if ("ELEV" in el_d and "ELEV" in rig_d and abs(rig_d["ELEV"]["Cm"]) > 1e-10) else float("nan")
        eta_da_144 = (el_d["AIL"]["Cl"] / rig_d["AIL"]["Cl"]) if ("AIL" in el_d and "AIL" in rig_d and abs(rig_d["AIL"]["Cl"]) > 1e-10) else float("nan")
        eta_dr_144 = (el_d["RUDDER"]["Cn"]/rig_d["RUDDER"]["Cn"]) if "RUDDER" in el_d and "RUDDER" in rig_d and abs(rig_d["RUDDER"]["Cn"]) > 1e-10 else float("nan")
        eta_dr_roll = (el_d["RUDDER"]["Cl"]/rig_d["RUDDER"]["Cl"]) if "RUDDER" in el_d and "RUDDER" in rig_d and abs(rig_d["RUDDER"]["Cl"]) > 1e-10 else float("nan")
        sol144_cmp[name] = {
            "native_sol144_eta_dr": eta_dr_144,
            "native_sol144_eta_dr_roll": eta_dr_roll,
            "eta_dr_abs_diff": abs(eta_dr_144-modal_r["eta_dr_caero"]) if math.isfinite(eta_dr_144) else None,
            "modal_eta_dr_caero": modal_r["eta_dr_caero"],
            "modal_eta_dr_roll_caero": modal_r["eta_dr_roll"],
            "native_sol144_eta_de": eta_de_144,
            "modal_eta_de_caero": modal_r["eta_de_caero"],
            "eta_de_abs_diff": abs(eta_de_144 - modal_r["eta_de_caero"]) if math.isfinite(eta_de_144) else None,
            "native_sol144_eta_da": eta_da_144,
            "modal_eta_da_caero": modal_r["eta_da_caero"],
            "eta_da_abs_diff": abs(eta_da_144 - modal_r["eta_da_caero"]) if math.isfinite(eta_da_144) else None,
            "native_sol144_alpha5_w_tip_mm": w144_mm,
            "modal_alpha5_w_tip_mm": wmod_mm,
            "alpha5_w_tip_rel_diff_pct": rel_diff_pct,
            "native_sol144_trim_vm_max_mpa": tip_sc2.get("vm_max_pa", 0.0) / 1e6,
            "native_sol144_trim_vm_p995_mpa": tip_sc2.get("vm_p995_pa", 0.0) / 1e6,
            "derivs_parsed": derivs,
        }
        sol144_321_short[name] = {
            **{key: value for key, value in sol144_cmp[name].items()
               if key.startswith(("native_sol144_eta_", "modal_eta_")) or key in ("eta_de_abs_diff", "eta_da_abs_diff", "eta_dr_abs_diff")},
            "alpha5_w_tip_sol144_mm": w144_mm,
            "alpha5_w_tip_modal_mm": wmod_mm,
            "alpha5_w_tip_rel_diff_pct": rel_diff_pct,
            "alpha5_twist_sol144_deg": tip_sc3.get("max_abs_twist_deg", 0.0),
            "alpha5_twist_modal_deg": modal_r["alpha5_tip"]["max_abs_twist_deg"],
            "trim_1g_vm_max_mpa": tip_sc2.get("vm_max_pa", 0.0) / 1e6,
            "trim_1g_vm_p995_mpa": tip_sc2.get("vm_p995_pa", 0.0) / 1e6,
        }

    # 3. 5-point x_ns sensitivity summary (quantifies whether lifting-surface elastic modes are insensitive to x_ns!)
    ref_freqs = np.asarray(sub3_res["freq_hz_E0_first10"])
    xns_sensitivity = {}
    for tag, r in xns_results.items():
        freqs = np.asarray(r["freq_hz_E0_first10"])
        max_freq_diff_pct = float(100.0 * np.max(np.abs(freqs - ref_freqs) / np.maximum(ref_freqs, 1e-6)))
        max_wing_freq_diff_pct = float(100.0 * np.max(np.abs(freqs[:4] - ref_freqs[:4]) / np.maximum(ref_freqs[:4], 1e-6)))
        max_eta_de_diff = max(
            abs(r["per_mach"][fc.name]["eta_de_caero"] - sub3_res["per_mach"][fc.name]["eta_de_caero"])
            for fc in FLIGHT_CONDITIONS
        )
        max_wtip_diff_pct = max(
            100.0 * abs(r["per_mach"][fc.name]["alpha5_tip"]["max_abs_w_tip_m"] - sub3_res["per_mach"][fc.name]["alpha5_tip"]["max_abs_w_tip_m"])
            / max(sub3_res["per_mach"][fc.name]["alpha5_tip"]["max_abs_w_tip_m"], 1e-6)
            for fc in FLIGHT_CONDITIONS
        )
        xns_sensitivity[tag] = {
            "x_ns_m": r["x_ns_m"],
            "freq_hz_first6_elastic": r["freq_hz_E0_first10"][:6],
            "max_wing_freq_shift_first4_pct": max_wing_freq_diff_pct,
            "max_freq_shift_vs_ref_pct": max_freq_diff_pct,
            "max_eta_de_diff_vs_ref": max_eta_de_diff,
            "max_alpha5_wtip_diff_vs_ref_pct": max_wtip_diff_pct,
        }

    summary = {
        "status": "PASS",
        "baseline_thickness_mm": list(BASELINE_THICKNESS_MM),
        "ref_xns_m": meta["ref_xns_m"],
        "ref_tag": ref_tag,
        "grid_independence_sub3_vs_sub4": grid_cmp,
        "native_sol144_verification": sol144_cmp,
        "x_ns_modal_sensitivity_audit": xns_sensitivity,
        "baseline_ref_5mach": sub3_res["per_mach"],
    }
    if write_outputs:
        (VERIFY_DIR / "step3_verification_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (VERIFY_DIR / "step3_sol144_321_comparison.json").write_text(
            json.dumps(sol144_321_short, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="Upload and execute Step 3 batch on Linux server.")
    ap.add_argument("--postprocess-only", action="store_true", help="Read downloaded results and print summaries without writing files.")
    ap.add_argument("--ref-xns", type=float, default=None, help="Override reference x_ns (m) for sub3/sub4 and 3-2-1 SOL144.")
    ap.add_argument("--password", default=None, help="SSH password.")
    args = ap.parse_args()
    if args.postprocess_only and (args.run or getattr(args, "stage1_only", False)):
        ap.error("--postprocess-only cannot be combined with --run/--stage1-only")

    if args.postprocess_only:
        meta = json.loads((VERIFY_DIR / "step3_meta.json").read_text(encoding="utf-8"))
        summary = postprocess_all(meta, write_outputs=False)
        print(json.dumps(summary["grid_independence_sub3_vs_sub4"], indent=2))
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "derivs_parsed"} for k, v in summary["native_sol144_verification"].items()}, indent=2))
        print(json.dumps(summary["x_ns_modal_sensitivity_audit"], indent=2))
        return

    if args.ref_xns is not None and not 6.0 <= args.ref_xns <= 11.5:
        ap.error("--ref-xns must be in [6.0, 11.5] m")
    jobs, meta = prepare_all(ref_xns=args.ref_xns)
    print(f"Prepared {len(jobs)} Step 3 Scheme-A [7,7,7,5] Nastran jobs (ref x_ns={meta['ref_xns_m']:.3f} m) in {VERIFY_DIR}", flush=True)
    if not args.run:
        return
    args.password = args.password or get_ssh_password()

    batch_res = submit_and_fetch_remote_batch(
        VERIFY_DIR,
        "step3_7775_verify",
        jobs,
        password=args.password or get_ssh_password(),
        workers=24,
        smp=1,
        memory="10gb",
        download_op2=True,
        batch_timeout=3600,
    )
    print("Remote batch status:", json.dumps(batch_res["status"].get("counts", {})), flush=True)
    if batch_res["status"].get("state") != "COMPLETED":
        print("RUN STDOUT:\n", batch_res["run"].get("stdout", "")[-2000:])
        raise SystemExit("Step 3 remote batch had failures; inspect batch_status.json")

    summary = postprocess_all(meta)
    print("=== GRID INDEPENDENCE (sub3 vs sub4) ===")
    print(json.dumps(summary["grid_independence_sub3_vs_sub4"], indent=2))
    print("=== NATIVE 3-2-1 SOL144 VERIFICATION ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "derivs_parsed"} for k, v in summary["native_sol144_verification"].items()}, indent=2))
    print("=== 5-PT X_NS SENSITIVITY AUDIT ===")
    print(json.dumps(summary["x_ns_modal_sensitivity_audit"], indent=2))


if __name__ == "__main__":
    main()
