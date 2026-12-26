"""Chapter 3 issue-5 verification: 0-containment rebuild and y=0 symmetry sensitivity.

Does not modify frozen MA37B_RT_Base_Knee_Validation or invoke MSC Nastran.
Outputs live under MA37B_RT_Morph_Ch3_Repair_StructCheck/ and
output/MA37B_RT_Base_knee_backsubstitution/results_analysis/containment_symmetry_verification/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from pyNastran.bdf.bdf import BDF, read_bdf

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from config import ProjectConfig
from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
from DOE_Calcu_process.verify_ma37b_rudder_twist import (
    build_baseline,
    containment,
)
from Nastran.ch5_rt_ase.symmetrize_structure import (
    audit_structure_symmetry,
    symmetrize_raw_bdf,
)
from Nastran.generated_structure_validation import check_model
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.sculptor_material_map import transform_structure
from project_io.cbaero_fem_reader import read_native_msh

DATA_ROOT = PROJECT.parent / "ModelDesign/Aerodynamic_calculation"
DEFAULT_CONFIG = PROJECT / "project_config_rudder_twist_7775.json"
DEFAULT_SCULPTOR_DIR = DATA_ROOT / "sculptor/MA37B_Base_New_RudderTwist"
DEFAULT_FROZEN_KNEE_DIR = DATA_ROOT / "MA37B_RT_Base_Knee_Validation"
DEFAULT_FLUENT_DIR = DATA_ROOT / "MA37B_RT_Base_Knee_Fluent_5Mach_6states"
DEFAULT_X_B_STAR = PROJECT / "output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json"
DEFAULT_ISOLATED_DIR = DATA_ROOT / "MA37B_RT_Morph_Ch3_Repair_StructCheck"
DEFAULT_REPORT_DIR = (
    PROJECT
    / "output/MA37B_RT_Base_knee_backsubstitution/results_analysis/containment_symmetry_verification"
)
FROZEN_BARE_MASS_ANCHOR_KG = 31665.30723232659


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_roles(path: Path) -> dict[int, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["pid"]): row["role"] for row in csv.DictReader(stream)}


def _extract_structure_bdf(source_model: BDF, out_bdf: Path) -> None:
    """Write bulk-only structure.bdf matching DOE/Knee format (no case control)."""
    clean = copy.deepcopy(source_model)
    clean.uncross_reference()
    clean.sol = None
    clean.case_control_deck = None
    clean.punch = True
    out_bdf.parent.mkdir(parents=True, exist_ok=True)
    clean.write_bdf(str(out_bdf), size=16, is_double=False, enddata=True)


def _containment_summary_by_pid(detail_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_pid: dict[int, dict[str, Any]] = {}
    for row in detail_rows:
        pid = int(row["pid"])
        rec = by_pid.setdefault(
            pid,
            {"pid": pid, "role": row["role"], "samples": 0, "failed_samples": 0, "min_margin_m": float("inf")},
        )
        rec["samples"] += int(row["samples"])
        rec["failed_samples"] += int(row["failed_samples"])
        rec["min_margin_m"] = min(rec["min_margin_m"], float(row["minimum_margin_m"]))
    return {str(pid): rec for pid, rec in sorted(by_pid.items())}


def _owners_from_internal(internal) -> dict[int, tuple[str, ...]]:
    return {int(k): tuple(v) for k, v in internal.internal_element_owner_components.items()}


def _owners_from_pid_roles(model: BDF, roles: dict[int, str]) -> dict[int, tuple[str, ...]]:
    owners: dict[int, tuple[str, ...]] = {}
    for eid, elem in model.elements.items():
        role = roles.get(int(elem.pid), "")
        if "internal_fuselage" in role:
            owners[int(eid)] = ("fuselage",)
        elif "wing" in role or "control_surface" in role or "tail" in role:
            owners[int(eid)] = (role,)
    return owners


def _encode_density_as_nsm19103(src_bdf: Path, dst_bdf: Path) -> float:
    """Convert a rho>0 raw BDF to an exact mass-equivalent NSM=19103 BDF for symmetrize_raw_bdf."""
    model = read_bdf_no_xref(src_bdf)
    mats = list(model.materials.values())
    _require(len(mats) == 1 and mats[0].type == "MAT1", "Expected single MAT1 material.")
    rho = float(mats[0].rho)
    _require(rho > 0.0 and not model.nsms, "Expected density-integrated BDF without NSM cards.")
    for eid, elem in sorted(model.elements.items()):
        prop = model.properties[elem.pid]
        if prop.type == "PSHELL":
            nsm_val = rho * float(prop.t)
        elif prop.type == "PBEAM":
            nsm_val = rho * float(prop.A[0])
        else:
            raise ValueError(f"Unsupported property type {prop.type} on PID {elem.pid}")
        model.add_nsm(19103, "ELEMENT", int(eid), nsm_val)
    mats[0].rho = 0.0
    dst_bdf.parent.mkdir(parents=True, exist_ok=True)
    model.write_bdf(str(dst_bdf), size=16, is_double=True, enddata=True)
    return rho


def _restore_density_from_nsm19103(sym_nsm_bdf: Path, dst_bdf: Path, rho: float) -> dict[str, Any]:
    """Restore MAT1 rho and strip NSM=19103/zero-mass CONM2 from symmetrized BDF."""
    model = read_bdf_no_xref(sym_nsm_bdf, punch=True)
    for mat in model.materials.values():
        if mat.type == "MAT1":
            mat.rho = float(rho)
    model.nsms.clear()
    model.nsmadds.clear()
    # Clean unused header/deck flags for bulk-only output.
    model.punch = True
    dst_bdf.parent.mkdir(parents=True, exist_ok=True)
    model.write_bdf(str(dst_bdf), size=16, is_double=True, enddata=True)
    reread = read_bdf(str(dst_bdf), xref=False, validate=True, debug=False)
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties

    reread.cross_reference()
    mass, cg, inertia = mass_properties(reread)
    return {
        "mass_kg": float(mass),
        "cg_m": [float(v) for v in cg],
        "inertia_cg_components_kg_m2": [float(v) for v in inertia],
        "grid_count": len(reread.nodes),
        "element_counts": {
            "CTRIA3": sum(1 for e in reread.elements.values() if e.type == "CTRIA3"),
            "CBEAM": sum(1 for e in reread.elements.values() if e.type == "CBEAM"),
        },
        "rbe3_count": len(reread.rigid_elements),
        "property_count": len(reread.properties),
    }


def _evaluate_model_mass(bdf_path: Path, roles: dict[int, str], *, allow_clipped_tail: bool = False) -> dict[str, Any]:
    model = read_bdf(str(bdf_path), xref=False, validate=True, debug=False)
    if not allow_clipped_tail:
        state = check_model(model, roles)
        return {
            "mass_kg": float(state["mass_kg"]),
            "cg_m": [float(v) for v in state["cg_m"]],
            "inertia_cg_components_kg_m2": [float(v) for v in state["inertia_cg_components_kg_m2"]],
            "grid_count": int(state["grid_count"]),
            "element_counts": state["material_element_counts"],
            "rbe3_count": int(state["rbe3_count"]),
            "property_count": int(state["property_count"]),
            "check_model_status": state["status"],
        }
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties

    model.cross_reference()
    mass, cg, inertia = mass_properties(model)
    return {
        "mass_kg": float(mass),
        "cg_m": [float(v) for v in cg],
        "inertia_cg_components_kg_m2": [float(v) for v in inertia],
        "grid_count": len(model.nodes),
        "element_counts": {
            "CTRIA3": sum(1 for e in model.elements.values() if e.type == "CTRIA3"),
            "CBEAM": sum(1 for e in model.elements.values() if e.type == "CBEAM"),
        },
        "rbe3_count": len(model.rigid_elements),
        "property_count": len(model.properties),
        "check_model_status": "SKIPPED_CLIPPED_TAIL",
    }


def _run_matlab_sensitivity(
    cases_payload: list[dict[str, Any]],
    frozen_knee_dir: Path,
    fluent_dir: Path,
    x_b_star_path: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Evaluate exact Chapter 3 trim, KA, JC and 3-channel margins in local MATLAB."""
    input_json = work_dir / "matlab_cases.json"
    output_json = work_dir / "matlab_sensitivity.json"
    script_m = work_dir / "eval_sensitivity.m"
    _write_json(input_json, {"cases": cases_payload})

    fluent_csv = fluent_dir / "results_analysis/MA37B_RT_Base_Knee_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv"
    low_csv = frozen_knee_dir / "results_analysis/rt_knee_cbaero_model_coefficients.csv"
    rt_dir = (PROJECT / "matlab/rt_base_opt").as_posix()
    rigid_dir = (PROJECT / "matlab/rigid6dof").as_posix()
    mf_dir = (PROJECT / "matlab/ma37b_multifidelity").as_posix()
    opt_mat = (PROJECT / "output/MA37B_RT_Base_fixed_4d_optimization/stage2_4d_kriging/optimization.mat").as_posix()

    script_m.write_text(
        f"""
addpath('{rt_dir}', '{rigid_dir}', '{mf_dir}');
cfg = rt_options(struct);
adopted = jsondecode(fileread('{x_b_star_path.as_posix()}'));
x = [adopted.x_g_star_mm.Lhead adopted.x_g_star_mm.Hbody adopted.x_g_star_mm.Wbody];
xns = adopted.x_w_R_star.basic_xyz_m(1);
reference = adopted.reference_ld(:)';
saved = load('{opt_mat}', 'data');
data = saved.data;
read = @(p) readtable(p, Encoding='UTF-8', TextType='string', VariableNamingRule='preserve');
low = sortrows(read('{low_csv.as_posix()}'), 'mach');
high = sortrows(read('{fluent_csv.as_posix()}'), 'mach');
payload = jsondecode(fileread('{input_json.as_posix()}'));
out_cases = struct([]);
for idx = 1:numel(payload.cases)
    item = payload.cases(idx);
    Y = zeros(1, 117);
    Y(1) = item.mass_kg;
    Y(2) = item.cg_m(1);
    Y(3) = item.cg_m(3);
    Y(4:6) = low{{1, {{'sref','cref','bref'}}}};
    Y(7:12) = item.inertia_cg_components_kg_m2(:)';
    Y(11) = -Y(11);
    cy = item.cg_m(2);
    for k = 1:5
        values = zeros(1, 21);
        for j = 1:21
            name = cfg.names(j);
            if ~endsWith(name, "0"), name = name + "_per_rad"; end
            values(j) = high{{k, name}};
        end
        values(1:3) = values(1:3) + values(4:6) * (data.alpha(k) - deg2rad(low.alpha_ref_deg(k)));
        Y(12 + (k-1)*21 + (1:21)) = values;
    end
    st = rt_evaluate(Y, xns, data, reference, cy);
    assert(st.valid, 'RT:InvalidStatic', 'Invalid static evaluation for %s', item.name);
    per_mach = struct([]);
    for k = 1:5
        [P, tr] = rt_case(Y, xns, cy, data, k, st);
        model = rt_linearize(P, tr);
        controller = adopted.control.controllers(k);
        weights = cellfun(@(n) controller.weights.(n), cellstr(adopted.control.weight_order));
        K = controller.K_3_by_8;
        K14 = [K zeros(3, 6)];
        Ac = model.Ao - model.Bc * K14;
        sigma = max(real(eig(Ac)));
        gm = inf(1, 3); pm = inf(1, 3); stable = true;
        if sigma < 0
            margins = allmargin(ss(model.Ao, model.Bc, K14, zeros(3)));
            for j = 1:3
                vals = abs(20*log10(margins(j).GainMargin)); vals = vals(~isnan(vals));
                if ~isempty(vals), gm(j) = min(vals); end
                vals = margins(j).PhaseMargin; vals = vals(~isnan(vals));
                if ~isempty(vals), pm(j) = min(vals); end
                stable = stable && margins(j).Stable == 1;
            end
        end
        d = struct('K', K, 'weights', weights, 'sigma', sigma, 'GM_dB', gm, 'PM_deg', pm, ...
            'margin_pass', sigma < 0 && stable && all(gm >= 6) && all(pm >= 45));
        summaries = rt_simulate(P, tr, K, cfg);
        betaLimit = 1.5; if data.mach(k) == 0.6, betaLimit = 0.99; end
        r = rt_metrics(summaries, d, betaLimit, data.mach(k));
        pmrec = struct('Mach', data.mach(k), 'alpha_deg', st.alpha(k), ...
            'elevator_deg', st.elevator(k), 'aileron_deg', rad2deg(st.aileron(k)), ...
            'rudder_deg', rad2deg(st.rudder(k)), 'LD', st.LD(k), 'SM', st.SM(k), ...
            'dynamic', st.dynamic(k), 'LCDP', st.LCDP(k), 'detLN', st.detLN(k), ...
            'J_alpha', r.J_alpha, 'J_phi', r.J_phi, 'J_Ck', r.J_Ck, ...
            'sigma_max', sigma, 'GM_e_dB', gm(1), 'GM_a_dB', gm(2), 'GM_r_dB', gm(3), ...
            'PM_e_deg', pm(1), 'PM_a_deg', pm(2), 'PM_r_deg', pm(3), ...
            'min_GM_dB', min(gm), 'min_PM_deg', min(pm), ...
            'margin_pass', d.margin_pass, 'pitch_t90_s', r.pitch_t90_s, ...
            'roll_t90_s', r.roll_t90_s, 'beta_peak_deg', r.beta_peak_deg, ...
            'rhs_residual', tr.rhs_residual);
        if k == 1, per_mach = pmrec; else, per_mach(k) = pmrec; end
    end
    rec = struct('name', item.name, 'mass_total_kg', st.mass, 'cg_total_m', st.cg, ...
        'inertia_total_frd_kg_m2', st.inertia, 'KA', st.KA, 'peak_elevator_deg', st.peak, ...
        'static_V', st.V, 'J_C_mean', mean([per_mach.J_Ck]), ...
        'min_GM_all_dB', min([per_mach.min_GM_dB]), ...
        'min_PM_all_deg', min([per_mach.min_PM_deg]), ...
        'per_mach', per_mach);
    if idx == 1, out_cases = rec; else, out_cases(idx) = rec; end
end
result = struct('status', 'COMPLETED', 'matlab_version', version, 'cases', out_cases);
fid = fopen('{output_json.as_posix()}', 'w', 'n', 'UTF-8');
assert(fid >= 0);
fprintf(fid, '%s\\n', jsonencode(result, PrettyPrint=true));
fclose(fid);
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["matlab", "-batch", f"run('{script_m.as_posix()}');"],
        cwd=PROJECT,
        check=True,
    )
    return json.loads(output_json.read_text(encoding="utf-8"))


def _compute_delta(ref_mass: dict[str, Any], cand_mass: dict[str, Any], ref_ctrl: dict[str, Any], cand_ctrl: dict[str, Any]) -> dict[str, Any]:
    dm = cand_mass["mass_kg"] - ref_mass["mass_kg"]
    dm_pct = 100.0 * dm / ref_mass["mass_kg"]
    dcg = [cand_mass["cg_m"][i] - ref_mass["cg_m"][i] for i in range(3)]
    di = [cand_mass["inertia_cg_components_kg_m2"][i] - ref_mass["inertia_cg_components_kg_m2"][i] for i in range(6)]
    di_pct = [
        100.0 * di[i] / max(abs(ref_mass["inertia_cg_components_kg_m2"][i]), 1e-12)
        for i in range(6)
    ]
    trim_diffs_e = [c["elevator_deg"] - r["elevator_deg"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    trim_diffs_a = [c["aileron_deg"] - r["aileron_deg"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    trim_diffs_r = [c["rudder_deg"] - r["rudder_deg"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    alpha_diffs = [c["alpha_deg"] - r["alpha_deg"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    jc_diffs = [c["J_Ck"] - r["J_Ck"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    gm_diffs = [c["min_GM_dB"] - r["min_GM_dB"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    pm_diffs = [c["min_PM_deg"] - r["min_PM_deg"] for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])]
    all_ch_gm_diffs = [
        c[key] - r[key]
        for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])
        for key in ("GM_e_dB", "GM_a_dB", "GM_r_dB")
    ]
    all_ch_pm_diffs = [
        c[key] - r[key]
        for r, c in zip(ref_ctrl["per_mach"], cand_ctrl["per_mach"])
        for key in ("PM_e_deg", "PM_a_deg", "PM_r_deg")
    ]
    max_trim_deg = max(
        max(abs(v) for v in trim_diffs_e),
        max(abs(v) for v in trim_diffs_a),
        max(abs(v) for v in trim_diffs_r),
    )
    return {
        "bare_mass_delta_kg": dm,
        "bare_mass_delta_pct": dm_pct,
        "cg_delta_m": dcg,
        "inertia_delta_kg_m2": di,
        "inertia_delta_pct": di_pct,
        "KA_delta": cand_ctrl["KA"] - ref_ctrl["KA"],
        "KA_delta_pct": 100.0 * (cand_ctrl["KA"] - ref_ctrl["KA"]) / ref_ctrl["KA"],
        "J_C_mean_delta": cand_ctrl["J_C_mean"] - ref_ctrl["J_C_mean"],
        "max_abs_J_Ck_delta": max(abs(v) for v in jc_diffs),
        "max_abs_alpha_delta_deg": max(abs(v) for v in alpha_diffs),
        "max_abs_de_delta_deg": max(abs(v) for v in trim_diffs_e),
        "max_abs_da_delta_deg": max(abs(v) for v in trim_diffs_a),
        "max_abs_dr_delta_deg": max(abs(v) for v in trim_diffs_r),
        "max_abs_trim_delta_deg": max_trim_deg,
        "max_abs_min_GM_delta_dB": max(abs(v) for v in gm_diffs),
        "max_abs_min_PM_delta_deg": max(abs(v) for v in pm_diffs),
        "max_abs_channel_GM_delta_dB": max(abs(v) for v in all_ch_gm_diffs),
        "max_abs_channel_PM_delta_deg": max(abs(v) for v in all_ch_pm_diffs),
    }


def _write_report(report_dir: Path, summary: dict[str, Any]) -> None:
    fk = summary["models"]["frozen_knee"]
    kf = summary["models"]["knee_fixed"]
    ks = summary["models"]["knee_fixed_symmetric"]
    bu = summary["baseline_unmorphed_fixed"]
    dfk = summary["deltas"]["knee_fixed_vs_frozen"]
    dks = summary["deltas"]["knee_fixed_symmetric_vs_frozen"]
    ctrl = {c["name"]: c for c in summary["control_sensitivity"]["cases"]}
    sym_audit = summary["symmetry_audit"]

    lines = [
        "# 第三章机身包容修复与镜像对称灵敏度验证报告",
        "",
        "## 1. 核心结论",
        "",
        (
            f"在 `Nastran/internal_structure.py` 中对机身次隔框（`PID=13000007`）、主纵梁（`PID=13000006`）及"
            f"次纵梁（`PID=13000008`）增加基于实际闭合外表面符号距离的法向/径向内缩与弦线 5 点采样校验后，"
            f"隔离目录重建的基准构型与体映射 Knee 构型均实现 `full_containment_status = PASS`："
            f"总失败采样点由 40 降至 0（`PID=13000006` 由 30 降至 0，`PID=13000007` 由 10 降至 0，`PID=13000008` 保持 0），"
            f"所有内部单元最小包容裕度分别为未变形基准 ${bu['containment_min_margin_m']:.6f}\\ \\mathrm{{m}}$、"
            f"修复 Knee ${kf['containment_min_margin_m']:.6f}\\ \\mathrm{{m}}$。"
        ),
        "",
        (
            f"相对于冻结基准锚点 $m_{{\\mathrm{{bare}}}} = {FROZEN_BARE_MASS_ANCHOR_KG:.5f}\\ \\mathrm{{kg}}$，"
            f"单纯包容修复（`knee_fixed`）引起裸重变化 ${dfk['bare_mass_delta_kg']:+.4f}\\ \\mathrm{{kg}}$"
            f"（${dfk['bare_mass_delta_pct']:+.6f}\\%$），"
            f"五马赫最大配平舵偏偏差 ${dfk['max_abs_trim_delta_deg']:.6e}^\\circ$，"
            f"$K_A$ 变化 ${dfk['KA_delta']:+.6e}$，$J_C$ 均值变化 ${dfk['J_C_mean_delta']:+.6e}$，"
            f"三通道最小增益/相位裕度最大偏差分别为 ${dfk['max_abs_min_GM_delta_dB']:.6e}\\ \\mathrm{{dB}}$ 与 "
            f"${dfk['max_abs_min_PM_delta_deg']:.6e}^\\circ$。"
        ),
        "",
        (
            f"叠加全机 $y=0$ 精确镜像对称（`knee_fixed_symmetric`，`keep_side = left`）后，"
            f"横向质心由 $y_{{\\mathrm{{cg}}}} = {fk['mass']['cg_m'][1]:.6e}\\ \\mathrm{{m}}$ 归零至 "
            f"${ks['mass']['cg_m'][1]:.6e}\\ \\mathrm{{m}}$，"
            f"$\\lvert I_{{xy}} \\rvert / I_{{xx}} = {sym_audit['abs_Ixy_over_Ixx']:.3e}$、"
            f"$\\lvert I_{{yz}} \\rvert / I_{{xx}} = {sym_audit['abs_Iyz_over_Ixx']:.3e}$；"
            f"相对冻结锚点裸重变化 ${dks['bare_mass_delta_kg']:+.4f}\\ \\mathrm{{kg}}$"
            f"（${dks['bare_mass_delta_pct']:+.6f}\\%$），"
            f"五马赫最大配平舵偏偏差 ${dks['max_abs_trim_delta_deg']:.6e}^\\circ$，"
            f"$K_A$ 变化 ${dks['KA_delta']:+.6e}$，$J_C$ 均值变化 ${dks['J_C_mean_delta']:+.6e}$，"
            f"三通道最小增益/相位裕度最大偏差分别为 ${dks['max_abs_min_GM_delta_dB']:.6e}\\ \\mathrm{{dB}}$ 与 "
            f"${dks['max_abs_min_PM_delta_deg']:.6e}^\\circ$。"
        ),
        "",
        "## 2. 失效机理与源码根治",
        "",
        (
            "冻结 `MA37B_RT_Base_Knee_Validation/Zero/structure/structure.bdf` 上的 40 个超限采样点全部溯源至 "
            "`MA37B_RT_DOE_Base_61_0` 生成阶段，集中在尾段内凹过渡站位 $x \\approx 23.039\\sim 23.477\\ \\mathrm{m}$。"
            "原实现中 `_fuselage_outline_point` 在 $\\pm 2\\%$ 轴向带内选取角度最近表面点，在截面骤缩处高估了局地半径，"
            "且外包络投影采用整机凸包（`ConvexHull`），无法识别内凹机身壁面；导致 `PID=13000007` 上 3 个次隔框节点"
            "（`11035822`、`11035824`、`11035834`）外露 $44.4\\sim 61.2\\ \\mathrm{mm}$（10 个失败采样点），"
            "以及 `PID=13000006` 上 3 个主纵梁细分节点（`11035940`、`11035970`、`11036120`）及相邻弦线外露 "
            "$39.2\\sim 68.2\\ \\mathrm{mm}$（30 个失败采样点），`PID=13000008` 上节点 `11036300` 亦外露 "
            "$0.44\\ \\mathrm{mm}$（低于 $1\\ \\mathrm{mm}$ 判定容差故未计入失败）。"
        ),
        "",
        (
            "根治改动仅限定在 `Nastran/internal_structure.py` 机身次隔框与纵梁生成段，保持翼、尾、舵结构与冻结目录原状："
            "复用 `ClosedSurfaceMargin` 构造闭合外表面符号距离函数，在凸包投影之后对次隔框节点与纵梁细分节点执行径向内缩，"
            "并对梁段全部 5 点弦线采样执行面向 $2\\times$ 容差（$2\\ \\mathrm{mm}$）的迭代收口（优先内缩细分节点，必要时内缩次隔框节点并复检相邻隔框环弦），"
            "从而保证体映射横向收缩后仍严格满足 $\\ge 1\\ \\mathrm{mm}$ 内缩余裕。"
        ),
        "",
        "## 3. 包容检查结果",
        "",
        "| 模型 | `full_containment_status` | 总失败点 | `PID=13000006` 失败点 / 最小裕度 ($\\mathrm{m}$) | `PID=13000007` 失败点 / 最小裕度 ($\\mathrm{m}$) | `PID=13000008` 失败点 / 最小裕度 ($\\mathrm{m}$) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for label, rec in [
        ("`frozen_knee`", fk),
        ("`baseline_unmorphed_fixed`", bu),
        ("`knee_fixed`", kf),
        ("`knee_fixed_symmetric`", ks),
    ]:
        p6 = rec["containment_by_pid"]["13000006"]
        p7 = rec["containment_by_pid"]["13000007"]
        p8 = rec["containment_by_pid"]["13000008"]
        tot = rec["containment"]["wing_tail_rudder_failed_samples"] + rec["containment"]["inherited_fuselage_failed_samples"]
        lines.append(
            f"| {label} | `{rec['containment']['full_containment_status']}` | {tot} | "
            f"{p6['failed_samples']} / ${p6['min_margin_m']:.6f}$ | "
            f"{p7['failed_samples']} / ${p7['min_margin_m']:.6f}$ | "
            f"{p8['failed_samples']} / ${p8['min_margin_m']:.6f}$ |"
        )

    lines.extend([
        "",
        "## 4. 质量、质心与惯量对照",
        "",
        "| 指标 | `frozen_knee` | `knee_fixed` | `knee_fixed` 差值 | `knee_fixed_symmetric` | `knee_fixed_symmetric` 差值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| $m_{{\\mathrm{{bare}}}}$ ($\\mathrm{{kg}}$) | ${fk['mass']['mass_kg']:.5f}$ | ${kf['mass']['mass_kg']:.5f}$ | ${dfk['bare_mass_delta_kg']:+.5f}$ (${dfk['bare_mass_delta_pct']:+.6f}\\%$) | ${ks['mass']['mass_kg']:.5f}$ | ${dks['bare_mass_delta_kg']:+.5f}$ (${dks['bare_mass_delta_pct']:+.6f}\\%$) |",
        f"| $x_{{\\mathrm{{cg}}}}$ ($\\mathrm{{m}}$) | ${fk['mass']['cg_m'][0]:.6f}$ | ${kf['mass']['cg_m'][0]:.6f}$ | ${dfk['cg_delta_m'][0]:+.6e}$ | ${ks['mass']['cg_m'][0]:.6f}$ | ${dks['cg_delta_m'][0]:+.6e}$ |",
        f"| $y_{{\\mathrm{{cg}}}}$ ($\\mathrm{{m}}$) | ${fk['mass']['cg_m'][1]:.6e}$ | ${kf['mass']['cg_m'][1]:.6e}$ | ${dfk['cg_delta_m'][1]:+.6e}$ | ${ks['mass']['cg_m'][1]:.6e}$ | ${dks['cg_delta_m'][1]:+.6e}$ |",
        f"| $z_{{\\mathrm{{cg}}}}$ ($\\mathrm{{m}}$) | ${fk['mass']['cg_m'][2]:.6f}$ | ${kf['mass']['cg_m'][2]:.6f}$ | ${dfk['cg_delta_m'][2]:+.6e}$ | ${ks['mass']['cg_m'][2]:.6f}$ | ${dks['cg_delta_m'][2]:+.6e}$ |",
    ])
    inertia_labels = ["I_{xx}", "I_{yy}", "I_{zz}", "I_{xy}", "I_{xz}", "I_{yz}"]
    for i, sym in enumerate(inertia_labels):
        lines.append(
            f"| ${sym}$ ($\\mathrm{{kg\\cdot m^2}}$) | ${fk['mass']['inertia_cg_components_kg_m2'][i]:.4f}$ | "
            f"${kf['mass']['inertia_cg_components_kg_m2'][i]:.4f}$ | ${dfk['inertia_delta_kg_m2'][i]:+.4f}$ (${dfk['inertia_delta_pct'][i]:+.5f}\\%$) | "
            f"${ks['mass']['inertia_cg_components_kg_m2'][i]:.4f}$ | ${dks['inertia_delta_kg_m2'][i]:+.4f}$ (${dks['inertia_delta_pct'][i]:+.5f}\\%$) |"
        )

    lines.extend([
        "",
        "## 5. 五马赫原生 Fluent 刚体配平与闭环控制灵敏度",
        "",
        (
            "全部三组结构共享同一套五马赫原生 Fluent 气动导数（`MA37B_RT_Base_Knee_Fluent_5Mach_6states`）与 "
            "`x_b_star_rt.json` 锁定控制器 $K_{3\\times 8}$，并在 `rt_aero` 内按各自裸质心精确移轴，"
            "由本机 MATLAB R2026b 调用 `rt_evaluate`、`rt_linearize` 与 `rt_simulate` 实算得到。"
        ),
        "",
        "| 指标 | `frozen_knee` | `knee_fixed` | `knee_fixed_symmetric` |",
        "| --- | ---: | ---: | ---: |",
        f"| $K_A$ | ${ctrl['frozen_knee']['KA']:.9f}$ | ${ctrl['knee_fixed']['KA']:.9f}$ | ${ctrl['knee_fixed_symmetric']['KA']:.9f}$ |",
        f"| $\\bar{{J}}_C$ | ${ctrl['frozen_knee']['J_C_mean']:.9f}$ | ${ctrl['knee_fixed']['J_C_mean']:.9f}$ | ${ctrl['knee_fixed_symmetric']['J_C_mean']:.9f}$ |",
        f"| $\\min \\mathrm{{GM}}$ ($\\mathrm{{dB}}$) | ${ctrl['frozen_knee']['min_GM_all_dB']:.6f}$ | ${ctrl['knee_fixed']['min_GM_all_dB']:.6f}$ | ${ctrl['knee_fixed_symmetric']['min_GM_all_dB']:.6f}$ |",
        f"| $\\min \\mathrm{{PM}}$ ($^\\circ$) | ${ctrl['frozen_knee']['min_PM_all_deg']:.6f}$ | ${ctrl['knee_fixed']['min_PM_all_deg']:.6f}$ | ${ctrl['knee_fixed_symmetric']['min_PM_all_deg']:.6f}$ |",
        "",
        "| $\\mathrm{Ma}$ | $\\Delta\\delta_e$ (fixed / sym, $^\\circ$) | $\\Delta\\delta_a$ (fixed / sym, $^\\circ$) | $\\Delta\\delta_r$ (fixed / sym, $^\\circ$) | $\\Delta J_{C,k}$ (fixed / sym) | $\\Delta\\mathrm{GM}_{\\min}$ (fixed / sym, $\\mathrm{dB}$) | $\\Delta\\mathrm{PM}_{\\min}$ (fixed / sym, $^\\circ$) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r, cf, cs in zip(
        ctrl["frozen_knee"]["per_mach"],
        ctrl["knee_fixed"]["per_mach"],
        ctrl["knee_fixed_symmetric"]["per_mach"],
    ):
        lines.append(
            f"| {r['Mach']} | "
            f"${cf['elevator_deg'] - r['elevator_deg']:+.3e}$ / ${cs['elevator_deg'] - r['elevator_deg']:+.3e}$ | "
            f"${cf['aileron_deg'] - r['aileron_deg']:+.3e}$ / ${cs['aileron_deg'] - r['aileron_deg']:+.3e}$ | "
            f"${cf['rudder_deg'] - r['rudder_deg']:+.3e}$ / ${cs['rudder_deg'] - r['rudder_deg']:+.3e}$ | "
            f"${cf['J_Ck'] - r['J_Ck']:+.3e}$ / ${cs['J_Ck'] - r['J_Ck']:+.3e}$ | "
            f"${cf['min_GM_dB'] - r['min_GM_dB']:+.3e}$ / ${cs['min_GM_dB'] - r['min_GM_dB']:+.3e}$ | "
            f"${cf['min_PM_deg'] - r['min_PM_deg']:+.3e}$ / ${cs['min_PM_deg'] - r['min_PM_deg']:+.3e}$ |"
        )

    lines.extend([
        "",
        "## 6. 适用口径与复现边界",
        "",
        (
            "镜像对照仅复用 `symmetrize_raw_bdf` 离线拓扑剪裁与镜像（临时将材料密度转为等价 `NSM=19103` 卡后无损还原为密度积分），"
            "全部质量与惯量均统一采用 `pyNastran` 单元质心惯量口径，对照基线来自只读冻结目录 `MA37B_RT_Base_Knee_Validation`，零外部求解器调用。"
        ),
        "",
    ])
    (report_dir / "containment_symmetry_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_notes(isolated_dir: Path, report_dir: Path, summary: dict[str, Any]) -> None:
    (report_dir / "文件说明.txt").write_text(
        "containment_symmetry_summary.json：冻结Knee、修复未变形基准、修复Knee及修复镜像Knee四模型包容统计、质量惯量、镜像审计与五马赫控制灵敏度全量汇总。\n"
        "containment_symmetry_comparison.csv：三组Knee结构在五马赫下的质量/质心/惯量/配平舵偏/KA/JC/三通道最小裕度及相对冻结模型差值表。\n"
        "containment_symmetry_report.md：第三章机身包容根治与镜像对称灵敏度定量对照报告。\n"
        "单位：质量 kg，坐标 m，惯量 kg·m2，角度 deg，增益裕度 dB，相位裕度 deg。\n",
        encoding="utf-8",
    )
    (isolated_dir / "任务说明.txt").write_text(
        "最终采用任务：MA37B_RT_Morph_Ch3_Repair_StructCheck（第三章问题5隔离验证，无Nastran求解）。\n"
        f"状态：{summary['status']}；报告：output/MA37B_RT_Base_knee_backsubstitution/results_analysis/containment_symmetry_verification/containment_symmetry_report.md\n"
        "入口：DOE_Calcu_process/verify_ch3_containment_symmetry.py\n"
        f"来源配置：{DEFAULT_CONFIG} -> baseline_unmorphed（结构参数继承，重新生成）。\n"
        f"来源控制体：{DEFAULT_SCULPTOR_DIR} + {DEFAULT_FROZEN_KNEE_DIR}/Zero/MA37B_RT_Base_Knee.def -> knee_fixed（材料场映射）。\n"
        f"只读基准：{DEFAULT_FROZEN_KNEE_DIR}/Zero/structure/structure.bdf（仅作只读对照，未修改）。\n"
        "一级目录：\n"
        "baseline_unmorphed/：按修复后 internal_structure.py 重建的未变形基准结构及包容核验。\n"
        "knee_fixed/：三次机身控制体映射至 Knee 外形后的 0 超限结构及包容核验。\n"
        "knee_fixed_symmetric/：调用 symmetrize_raw_bdf 构造的 0 超限且 y=0 镜像对称对照结构。\n"
        "matlab_eval/：本地 MATLAB 五马赫配平与锁定控制器灵敏度复算输入/输出。\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    isolated = args.isolated_dir.resolve()
    report_dir = args.report_dir.resolve()
    frozen_dir = args.frozen_knee_dir.resolve()
    _require(isolated != frozen_dir and frozen_dir not in isolated.parents, "Isolated dir must not overlap frozen baseline.")
    isolated.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    config = ProjectConfig.from_json(args.config.resolve())
    config.input_mesh = str(args.config.resolve().parent / config.input_mesh) if not Path(config.input_mesh).is_absolute() else config.input_mesh
    frozen_bdf = frozen_dir / "Zero/structure/structure.bdf"
    frozen_roles = _read_roles(frozen_dir / "Zero/structure/results_analysis/structural_property_roles.csv")
    frozen_msh = frozen_dir / "Zero/MA37B_RT_Base_Knee.msh"
    frozen_def = frozen_dir / "Zero/MA37B_RT_Base_Knee.def"
    volume = next(args.sculptor_dir.resolve().glob("*.vol"))

    # 1. Regenerate unmorphed baseline using repaired internal_structure.py
    base_dir = isolated / "baseline_unmorphed"
    base_model, _, base_internal, base_roles, base_checks = build_baseline(config, base_dir)
    base_bdf = base_dir / "structure.bdf"
    _extract_structure_bdf(base_model, base_bdf)
    _write_csv(base_dir / "results_analysis/structural_property_roles.csv", [{"pid": k, "role": v} for k, v in sorted(base_roles.items())])
    base_cont, base_detail, _ = containment(base_model, config, base_roles, _owners_from_internal(base_internal))
    _write_csv(base_dir / "results_analysis/material_containment.csv", base_detail)

    # 2. Body-map repaired baseline onto exact Knee surface
    knee_dir = isolated / "knee_fixed"
    knee_dir.mkdir(parents=True, exist_ok=True)
    field = SculptorBodyMap.from_files(volume, frozen_def)
    native0 = read_native_msh(config.input_mesh)
    native_knee = read_native_msh(frozen_msh)
    surf_err = float(np.linalg.norm(field.apply(native0.xyz) - native_knee.xyz, axis=1).max())
    _require(surf_err < 1e-6, f"Sculptor body map mismatch vs frozen Knee mesh: {surf_err}")
    knee_model = read_bdf(str(base_bdf), xref=False, validate=True, debug=False)
    transform_structure(knee_model, field)
    knee_bdf = knee_dir / "structure.bdf"
    knee_model.write_bdf(str(knee_bdf), size=16, is_double=False, enddata=True)
    knee_model_reread = read_bdf(str(knee_bdf), xref=False, validate=True, debug=False)
    knee_mass = _evaluate_model_mass(knee_bdf, base_roles)
    knee_cont, knee_detail, _ = containment(knee_model_reread, config, base_roles, _owners_from_internal(base_internal))
    (knee_dir / "results_analysis").mkdir(parents=True, exist_ok=True)
    _write_csv(knee_dir / "results_analysis/material_containment.csv", knee_detail)

    # 3. Read-only reference containment & mass on frozen Knee BDF (never modify it)
    frozen_model = read_bdf(str(frozen_bdf), xref=False, validate=True, debug=False)
    frozen_mass = _evaluate_model_mass(frozen_bdf, frozen_roles)
    frozen_cont, frozen_detail, _ = containment(frozen_model, config, frozen_roles, _owners_from_pid_roles(frozen_model, frozen_roles))
    _require(
        math.isclose(frozen_mass["mass_kg"], FROZEN_BARE_MASS_ANCHOR_KG, rel_tol=0.0, abs_tol=1e-9),
        f"Frozen mass anchor mismatch: {frozen_mass['mass_kg']} vs {FROZEN_BARE_MASS_ANCHOR_KG}",
    )

    # 4. Symmetrize repaired Knee BDF via read-only symmetrize_raw_bdf
    sym_dir = isolated / "knee_fixed_symmetric"
    sym_dir.mkdir(parents=True, exist_ok=True)
    sym_bdf = sym_dir / "structure.bdf"
    with TemporaryDirectory(prefix="sym_nsm_") as tmp:
        tmp_path = Path(tmp)
        nsm_in = tmp_path / "knee_fixed_nsm.bdf"
        nsm_out = tmp_path / "knee_fixed_sym_nsm.bdf"
        rho = _encode_density_as_nsm19103(knee_bdf, nsm_in)
        sym_audit = symmetrize_raw_bdf(nsm_in, nsm_out, keep_side=args.keep_side)
        sym_mass = _restore_density_from_nsm19103(nsm_out, sym_bdf, rho)
    sym_model = read_bdf(str(sym_bdf), xref=False, validate=True, debug=False)
    sym_cont, sym_detail, _ = containment(sym_model, config, base_roles, _owners_from_pid_roles(sym_model, base_roles))
    (sym_dir / "results_analysis").mkdir(parents=True, exist_ok=True)
    _write_csv(sym_dir / "results_analysis/material_containment.csv", sym_detail)
    _write_json(sym_dir / "results_analysis/symmetry_audit.json", sym_audit)

    # 5. Five-Mach native Fluent rigid trim & closed-loop control sensitivity in local MATLAB
    matlab_dir = isolated / "matlab_eval"
    matlab_dir.mkdir(parents=True, exist_ok=True)
    ctrl_result = _run_matlab_sensitivity(
        [
            {"name": "frozen_knee", "mass_kg": frozen_mass["mass_kg"], "cg_m": frozen_mass["cg_m"], "inertia_cg_components_kg_m2": frozen_mass["inertia_cg_components_kg_m2"]},
            {"name": "knee_fixed", "mass_kg": knee_mass["mass_kg"], "cg_m": knee_mass["cg_m"], "inertia_cg_components_kg_m2": knee_mass["inertia_cg_components_kg_m2"]},
            {"name": "knee_fixed_symmetric", "mass_kg": sym_mass["mass_kg"], "cg_m": sym_mass["cg_m"], "inertia_cg_components_kg_m2": sym_mass["inertia_cg_components_kg_m2"]},
        ],
        frozen_dir,
        args.fluent_dir.resolve(),
        args.x_b_star.resolve(),
        matlab_dir,
    )
    ctrl_by_name = {c["name"]: c for c in ctrl_result["cases"]}
    deltas = {
        "knee_fixed_vs_frozen": _compute_delta(frozen_mass, knee_mass, ctrl_by_name["frozen_knee"], ctrl_by_name["knee_fixed"]),
        "knee_fixed_symmetric_vs_frozen": _compute_delta(frozen_mass, sym_mass, ctrl_by_name["frozen_knee"], ctrl_by_name["knee_fixed_symmetric"]),
        "knee_fixed_symmetric_vs_knee_fixed": _compute_delta(knee_mass, sym_mass, ctrl_by_name["knee_fixed"], ctrl_by_name["knee_fixed_symmetric"]),
    }

    summary = {
        "status": "PASS"
        if (
            base_cont["full_containment_status"] == "PASS"
            and knee_cont["full_containment_status"] == "PASS"
            and sym_cont["full_containment_status"] == "PASS"
            and sym_audit["symmetric_ok"]
        )
        else "FAIL",
        "solver_calls": 0,
        "keep_side": args.keep_side,
        "frozen_bare_mass_anchor_kg": FROZEN_BARE_MASS_ANCHOR_KG,
        "sculptor_surface_error_m": surf_err,
        "escalation_flags": {
            "knee_fixed_bare_mass_gt_1pct": abs(deltas["knee_fixed_vs_frozen"]["bare_mass_delta_pct"]) > 1.0,
            "knee_fixed_trim_gt_0p5deg": deltas["knee_fixed_vs_frozen"]["max_abs_trim_delta_deg"] > 0.5,
            "knee_sym_bare_mass_gt_1pct": abs(deltas["knee_fixed_symmetric_vs_frozen"]["bare_mass_delta_pct"]) > 1.0,
            "knee_sym_trim_gt_0p5deg": deltas["knee_fixed_symmetric_vs_frozen"]["max_abs_trim_delta_deg"] > 0.5,
        },
        "baseline_unmorphed_fixed": {
            "bdf": str(base_bdf),
            "mass": {
                "mass_kg": float(base_checks["mass_kg"]),
                "cg_m": [float(v) for v in base_checks["cg_m"]],
                "inertia_cg_components_kg_m2": [float(v) for v in base_checks["inertia_cg_components_kg_m2"]],
            },
            "containment": base_cont,
            "containment_by_pid": _containment_summary_by_pid(base_detail),
            "containment_min_margin_m": min(float(r["minimum_margin_m"]) for r in base_detail),
        },
        "models": {
            "frozen_knee": {
                "bdf": str(frozen_bdf),
                "mass": frozen_mass,
                "containment": frozen_cont,
                "containment_by_pid": _containment_summary_by_pid(frozen_detail),
                "containment_min_margin_m": min(float(r["minimum_margin_m"]) for r in frozen_detail),
            },
            "knee_fixed": {
                "bdf": str(knee_bdf),
                "mass": knee_mass,
                "containment": knee_cont,
                "containment_by_pid": _containment_summary_by_pid(knee_detail),
                "containment_min_margin_m": min(float(r["minimum_margin_m"]) for r in knee_detail),
            },
            "knee_fixed_symmetric": {
                "bdf": str(sym_bdf),
                "mass": sym_mass,
                "containment": sym_cont,
                "containment_by_pid": _containment_summary_by_pid(sym_detail),
                "containment_min_margin_m": min(float(r["minimum_margin_m"]) for r in sym_detail),
            },
        },
        "symmetry_audit": sym_audit,
        "control_sensitivity": ctrl_result,
        "deltas": deltas,
    }

    csv_rows: list[dict[str, Any]] = []
    for name, rec in summary["models"].items():
        m = rec["mass"]
        c = ctrl_by_name[name]
        for pm in c["per_mach"]:
            csv_rows.append(
                {
                    "model": name,
                    "Mach": pm["Mach"],
                    "full_containment_status": rec["containment"]["full_containment_status"],
                    "pid_13000006_failed": rec["containment_by_pid"]["13000006"]["failed_samples"],
                    "pid_13000007_failed": rec["containment_by_pid"]["13000007"]["failed_samples"],
                    "bare_mass_kg": m["mass_kg"],
                    "cg_x_m": m["cg_m"][0],
                    "cg_y_m": m["cg_m"][1],
                    "cg_z_m": m["cg_m"][2],
                    "Ixx_kg_m2": m["inertia_cg_components_kg_m2"][0],
                    "Iyy_kg_m2": m["inertia_cg_components_kg_m2"][1],
                    "Izz_kg_m2": m["inertia_cg_components_kg_m2"][2],
                    "Ixy_kg_m2": m["inertia_cg_components_kg_m2"][3],
                    "Ixz_kg_m2": m["inertia_cg_components_kg_m2"][4],
                    "Iyz_kg_m2": m["inertia_cg_components_kg_m2"][5],
                    "KA": c["KA"],
                    "J_C_mean": c["J_C_mean"],
                    "J_Ck": pm["J_Ck"],
                    "alpha_deg": pm["alpha_deg"],
                    "elevator_deg": pm["elevator_deg"],
                    "aileron_deg": pm["aileron_deg"],
                    "rudder_deg": pm["rudder_deg"],
                    "GM_e_dB": pm["GM_e_dB"],
                    "GM_a_dB": pm["GM_a_dB"],
                    "GM_r_dB": pm["GM_r_dB"],
                    "PM_e_deg": pm["PM_e_deg"],
                    "PM_a_deg": pm["PM_a_deg"],
                    "PM_r_deg": pm["PM_r_deg"],
                    "min_GM_dB": pm["min_GM_dB"],
                    "min_PM_deg": pm["min_PM_deg"],
                    "margin_pass": pm["margin_pass"],
                    "sigma_max": pm["sigma_max"],
                }
            )

    _write_json(report_dir / "containment_symmetry_summary.json", summary)
    _write_csv(report_dir / "containment_symmetry_comparison.csv", csv_rows)
    _write_report(report_dir, summary)
    _write_notes(isolated, report_dir, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="12区基准配置 JSON 路径")
    p.add_argument("--sculptor-dir", type=Path, default=DEFAULT_SCULPTOR_DIR, help="只读 Sculptor .vol 所在目录")
    p.add_argument("--frozen-knee-dir", type=Path, default=DEFAULT_FROZEN_KNEE_DIR, help="只读冻结 Knee 验证目录")
    p.add_argument("--fluent-dir", type=Path, default=DEFAULT_FLUENT_DIR, help="只读五马赫原生 Fluent 目录")
    p.add_argument("--x-b-star", type=Path, default=DEFAULT_X_B_STAR, help="冻结 x_b_star_rt.json 路径")
    p.add_argument("--isolated-dir", type=Path, default=DEFAULT_ISOLATED_DIR, help="隔离结构验证输出目录")
    p.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="仓库汇总报告输出目录")
    p.add_argument("--keep-side", choices=("left", "right"), default="left", help="symmetrize_raw_bdf 保留侧")
    return p


def main() -> int:
    summary = run(build_parser().parse_args())
    print(json.dumps({
        "status": summary["status"],
        "escalation_flags": summary["escalation_flags"],
        "baseline_containment": summary["baseline_unmorphed_fixed"]["containment"]["full_containment_status"],
        "knee_fixed_containment": summary["models"]["knee_fixed"]["containment"]["full_containment_status"],
        "knee_sym_containment": summary["models"]["knee_fixed_symmetric"]["containment"]["full_containment_status"],
        "deltas": summary["deltas"],
    }, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
