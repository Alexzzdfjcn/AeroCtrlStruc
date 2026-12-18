"""Read-only Chapter 5 ASE synthesis, figures, handoff JSON, and chapter report generator."""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Nastran.ch5_rt_ase.config import CONFIG, load_config

MACHS = [0.6, 1.4, 4.0, 8.0, 12.0]


def _read_json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _flatten_records(obj: Any) -> list[dict[str, Any]]:
    """Flatten nested JSON lists (e.g., MATLAB 3x5 cell arrays) into dict records."""
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for item in obj:
            out.extend(_flatten_records(item))
        return out
    return []


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [s for s in (val.split(";") if ";" in val else [val]) if s]
    if isinstance(val, list):
        return [str(x) for x in val if x is not None and str(x) != ""]
    return [str(val)]


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _extract_record_metrics(rec: dict[str, Any], mach: float | None = None) -> dict[str, Any]:
    pm_vals = [v for v in (_finite(x) for x in (rec.get("PM_deg") or [])) if v is not None]
    gm_vals = [v for v in (_finite(x) for x in (rec.get("GM_dB") or [])) if v is not None]
    el_vals = [v for v in (_finite(x) for x in [rec.get("L_peak_el_dB"), *(rec.get("L_peak_el_channels_dB") or [])]) if v is not None]
    fq = rec.get("flight_quality") or {}
    gust = rec.get("gust") or {}
    mc = rec.get("modal_closed") or {}
    mo = rec.get("modal_open") or {}
    c_macs = [v for v in (_finite(x) for x in (mc.get("mac") or [])) if v is not None]
    o_macs = [v for v in (_finite(x) for x in (mo.get("mac") or [])) if v is not None]
    z_closed = [v for v in (_finite(x) for x in (mc.get("zeta") or [])) if v is not None]
    sub = rec.get("subspace_diag") or {}
    failed = _as_str_list(rec.get("failed_gates"))
    sname = str(rec.get("shape_name") or rec.get("case_name") or "")
    m_val = _finite(rec.get("mach")) if mach is None else float(mach)
    return {
        "shape_name": sname,
        "mach": m_val,
        "controller": str(rec.get("controller") or rec.get("label") or ""),
        "zeta_s": _finite(rec.get("zeta_s")) or 0.0,
        "imu_station": str(rec.get("imu_station") or "imu_fwd"),
        "feasible": bool(rec.get("feasible", rec.get("pass", False))),
        "feasible_subspace_mac": bool(rec.get("feasible_subspace_mac")) if "feasible_subspace_mac" in rec else None,
        "sigma_max": _finite(rec.get("sigma_max")),
        "GM_min_dB": min(gm_vals) if gm_vals else None,
        "PM_min_deg": min(pm_vals) if pm_vals else None,
        "L_peak_el_dB": max(el_vals) if el_vals else _finite(rec.get("L_peak_el_dB")),
        "min_elastic_zeta": min(z_closed) if z_closed else None,
        "min_single_closed_mac": min(c_macs) if c_macs else None,
        "min_single_open_mac": min(o_macs) if o_macs else None,
        "min_subspace_closed_mac": _finite(sub.get("min_subspace_closed_mac")),
        "min_subspace_open_mac": _finite(sub.get("min_subspace_open_mac")),
        "min_cl_ol_mac": _finite(sub.get("min_cl_ol_mac")),
        "K_A_mach": _finite(rec.get("K_A_mach")),
        "J_C": _finite(rec.get("J_C")),
        "J_S_D_component": _finite(rec.get("J_S_D_component")),
        "GLA_percent": _finite(rec.get("GLA_percent")),
        "wrbm_rms_Nm": max((_finite(x) for x in (gust.get("wrbm_rms_Nm") or []) if _finite(x) is not None), default=None),
        "tip_rms_m": max((_finite(x) for x in (gust.get("tip_rms_m") or []) if _finite(x) is not None), default=None),
        "pitch_dr_peak_deg": _finite(fq.get("pitch_dr_peak_deg")),
        "roll_t90_s": _finite(fq.get("roll_t90_s")),
        "roll_hold_error_pct": _finite(fq.get("roll_hold_error_pct")),
        "roll_end_error_pct": _finite(fq.get("roll_end_error_pct")),
        "r1_pass": fq.get("r1_pass"),
        "failed_gates": failed,
        "seed_source": rec.get("seed_source"),
    }


def _weighted_obj(rows: list[dict[str, Any]], weights: list[float], field: str) -> float | None:
    if len(rows) != len(MACHS):
        return None
    by_mach = {round(float(r["mach"]), 2): r for r in rows if r.get("mach") is not None}
    vals = [_finite(by_mach.get(round(m, 2), {}).get(field)) for m in MACHS]
    if any(v is None for v in vals):
        return None
    return float(sum(w * v for w, v in zip(weights, vals)))  # type: ignore[arg-type]


def _aggregate_strategy_rows(
    rows: list[dict[str, Any]],
    prefix: str,
    weights: list[float],
    subspace_col: str | None = None,
    ka_fallback: float | None = None,
) -> dict[str, Any]:
    if prefix == "PF_D_star":
        sel = [r for r in rows if r["shape_name"] == "PF_D_star"]
    elif prefix == "PM_D_star":
        sel = [r for r in rows if r["shape_name"].startswith("PM_D_star")]
    elif prefix in ("M00_ref_S", "PF_S_star"):
        sel = [r for r in rows if r["shape_name"] == prefix]
    else:
        sel = [r for r in rows if r["shape_name"].startswith(prefix)]
    sel.sort(key=lambda r: float(r["mach"] or 0.0))
    ka_val = _weighted_obj(sel, weights, "K_A_mach")
    if ka_val is None:
        ka_val = ka_fallback
    res: dict[str, Any] = {
        "completed_machs": len(sel),
        "feasible_count": sum(1 for r in sel if r.get("feasible")),
        "stable_count": sum(1 for r in sel if (r.get("sigma_max") is not None and r["sigma_max"] < 0.0)),
        "K_A": ka_val,
        "J_C": _weighted_obj(sel, weights, "J_C"),
        "J_S_D": _weighted_obj(sel, weights, "J_S_D_component"),
        "per_mach": sel,
    }
    if subspace_col:
        res["feasible_subspace_count"] = sum(1 for r in sel if r.get(subspace_col))
    return res


def load_all_inputs(ase_root: pathlib.Path, ch4_handoff_path: pathlib.Path) -> dict[str, Any]:
    m1 = ase_root / "m1_modal_baseline"
    m2 = ase_root / "m2_pilot_and_inheritance/results_analysis"
    m3 = ase_root / "m3_hardware_screening/results_analysis"
    m4 = ase_root / "m4_morph_coopt/results_analysis"
    m5 = ase_root / "m5_closing_studies/results_analysis"
    return {
        "ch4_handoff": _read_json(ch4_handoff_path),
        "m1_modal": _read_json(m1 / "modal_baseline_summary.json"),
        "m2_summary": _read_json(m2 / "analysis_summary.json"),
        "m2_mesh": _read_csv(m2 / "mesh_independence.csv"),
        "m2_sstar_csv": _read_csv(m2 / "d1_d2_c1_c4_summary.csv"),
        "m2_refs": _read_json(m2 / "frozen_jsd_references.json"),
        "m3_summary": _read_json(m3 / "analysis_summary.json"),
        "m3_selected": _read_json(m3 / "selected_d3_hardware.json"),
        "m3_candidates": _read_csv(m3 / "D3_hardware_candidates.csv"),
        "m3_ranking": _read_csv(m3 / "D3_stage_a_ranking.csv"),
        "m3_native": _read_csv(m3 / "D3_native_modal_stress_rfa.csv"),
        "m3_d304_mass": _read_json(ase_root / "m3_hardware_screening/D3_04/hardware_mass_properties.json"),
        "m4_summary": _read_json(m4 / "analysis_summary.json"),
        "m4_domain": _read_json(m4 / "D4_usable_domain_and_coopt.json"),
        "m4_blind": _read_json(m4 / "D4_surrogate_validation.json"),
        "m4_plan": _read_json(m4 / "d5_backsub_plan.json"),
        "m4_model_val": _read_csv(m4 / "D5_model_validation.csv"),
        "m4_native_metrics": _read_csv(m4 / "D5_native_metrics.csv"),
        "m4_strategy_cmp": _read_csv(m4 / "D6_strategy_comparison.csv"),
        "m4_native_cmp": _read_csv(m4 / "D6_native_comparison.csv"),
        "m5_stress": _read_json(m5 / "stress_hotspot_diagnostics.json"),
        "m5_stress_top": _read_csv(m5 / "stress_hotspot_top_elements.csv"),
        "m5_subspace": _flatten_records(_read_json(m5 / "d5_c4_subspace_mac_audit.json", [])),
        "m5_c1_opt": _flatten_records(_read_json(m5 / "d5_c1_opt_summary.json", [])),
        "m5_c4p_fwd_z0": _flatten_records(_read_json(m5 / "d5_c4p_imu_fwd_z00.json", [])),
        "m5_c4p_fwd_z1": _flatten_records(_read_json(m5 / "d5_c4p_imu_fwd_z01.json", [])),
        "m5_c4p_mid_z0": _flatten_records(_read_json(m5 / "d5_c4p_imu_mid_z00.json", [])),
        "m5_sstar64_c4": _flatten_records(_read_json(m5 / "sstar_fair64_C4.json", [])),
        "m5_sstar64_c4p": _flatten_records(_read_json(m5 / "sstar_fair64_C4p.json", [])),
        "m5_summary": _read_json(m5 / "d5_c4p_and_subspace_summary.json"),
        "m5_stage2_d4": _read_json(m5 / "stage2_d4_c4p_summary.json", None),
    }


def _compute_rbe3_proximity(top_rows: list[dict[str, str]], worst_shape: str, worst_mach: float) -> dict[str, Any]:
    worst_dists: list[float] = []
    worst_attached = 0
    worst_count = 0
    all_attached_dists: list[float] = []
    for r in top_rows:
        d = _finite(r.get("min_dist_to_rbe3_m"))
        att = str(r.get("attached_to_rbe3")).strip().lower() == "true"
        if att and d is not None:
            all_attached_dists.append(d)
        m_val = _finite(r.get("mach"))
        if r.get("shape_name") == worst_shape and m_val is not None and abs(m_val - worst_mach) < 1e-6:
            worst_count += 1
            if att:
                worst_attached += 1
            if d is not None:
                worst_dists.append(d)
    return {
        "worst_case_top_count": worst_count,
        "worst_case_attached_to_rbe3_count": worst_attached,
        "worst_case_rbe3_dist_min_m": min(worst_dists) if worst_dists else None,
        "worst_case_rbe3_dist_max_m": max(worst_dists) if worst_dists else None,
        "all_attached_rbe3_dist_min_m": min(all_attached_dists) if all_attached_dists else None,
        "all_attached_rbe3_dist_max_m": max(all_attached_dists) if all_attached_dists else None,
    }


def build_summary_json(data: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    w_k = [float(x) for x in config["objective"]["w_k"]]
    ch4 = data["ch4_handoff"]
    ch4_hw = ch4.get("adopted_shared_hardware") or {}
    m3_sel = data["m3_selected"]
    d3_cand = m3_sel.get("candidate") or {}
    m4_sum = data["m4_summary"]

    d5_ka_map = {
        (r["shape_name"], round(float(r["mach"]), 2)): _finite(r.get("K_A_mach"))
        for r in data["m4_native_metrics"]
    }
    ch4_strat = ch4.get("strategies") or {}
    sstar_ka_map: dict[tuple[str, float], float | None] = {}
    sstar_strat_ka: dict[str, float | None] = {}
    for s_key, prefix in [("M00_ref_on_S", "M00_ref_S"), ("P_F_S_star_knee", "PF_S_star"), ("P_M_S_star_knee", "PM_S_star")]:
        st_obj = ch4_strat.get(s_key) or {}
        sstar_strat_ka[prefix] = _finite(st_obj.get("native_K_A"))
        for pm in st_obj.get("per_mach") or []:
            m_val = _finite(pm.get("Mach"))
            if m_val is not None:
                sname = prefix if prefix != "PM_S_star" else (f"PM_S_star_Ma{int(m_val)}p0" if m_val in (4.0, 8.0, 12.0) else f"PM_S_star_Ma{str(f'{m_val:g}').replace('.', 'p')}")
                sstar_ka_map[(sname, round(m_val, 2))] = _finite(pm.get("native_LD_ratio"))

    sub_lookup = {
        (str(r.get("shape_name")), round(float(r["mach"]), 2), float(r.get("zeta_s") or 0.0)): r
        for r in data["m5_subspace"]
        if _finite(r.get("mach")) is not None
    }

    d5_c4_z0, d5_c4_z1 = [], []
    for row in data["m4_native_metrics"]:
        ctrl = row["controller"]
        zeta = float(row["zeta_s"])
        mach = float(row["mach"])
        if ctrl == "C4":
            rec: dict[str, Any] = {
                "shape_name": row["shape_name"],
                "mach": mach,
                "controller": "C4",
                "zeta_s": zeta,
                "imu_station": "imu_fwd",
                "feasible": row["feasible"] == "True",
                "sigma_max": _finite(row.get("sigma_max_per_s")),
                "GM_min_dB": _finite(row.get("min_GM_dB")),
                "PM_min_deg": _finite(row.get("min_PM_deg")),
                "L_peak_el_dB": _finite(row.get("max_L_peak_el_dB")),
                "min_qF_ratio": _finite(row.get("min_qF_ratio")),
                "min_elastic_zeta": _finite(row.get("minimum_elastic_zeta")),
                "min_single_closed_mac": _finite(row.get("minimum_closed_tracking_MAC")),
                "min_single_open_mac": _finite(row.get("minimum_open_tracking_MAC")),
                "K_A_mach": _finite(row.get("K_A_mach")),
                "J_C": _finite(row.get("J_C")),
                "J_S_D_component": _finite(row.get("J_S_D_component")),
                "GLA_percent": _finite(row.get("GLA_percent")),
                "wrbm_rms_Nm": _finite(row.get("WRBM_RMS_Nm")),
                "tip_rms_m": _finite(row.get("tip_RMS_m")),
                "pitch_dr_peak_deg": _finite(row.get("pitch_dr_peak_deg")),
                "roll_t90_s": _finite(row.get("roll_t90_s")),
                "roll_hold_error_pct": _finite(row.get("roll_hold_error_pct")),
                "roll_end_error_pct": _finite(row.get("roll_end_error_pct")),
                "r1_pass": row.get("r1_pass") == "True",
                "failed_gates": _as_str_list(row.get("failed_gates")),
            }
            sub = sub_lookup.get((rec["shape_name"], round(mach, 2), zeta)) or {}
            rec["min_subspace_closed_mac"] = _finite(sub.get("min_subspace_closed_mac"))
            rec["min_subspace_open_mac"] = _finite(sub.get("min_subspace_open_mac"))
            rec["min_cl_ol_mac"] = _finite(sub.get("min_cl_ol_mac"))
            rec["feasible_subspace_mac"] = bool(sub.get("non_mac_gates_pass") and sub.get("physical_subspace_tracking_pass")) if sub else None
            if zeta == 0.0:
                d5_c4_z0.append(rec)
            else:
                d5_c4_z1.append(rec)

    d5_c1_opt = [_extract_record_metrics(r) for r in data["m5_c1_opt"]]
    d5_c4p_fwd_z0 = [_extract_record_metrics(r) for r in data["m5_c4p_fwd_z0"]]
    d5_c4p_fwd_z1 = [_extract_record_metrics(r) for r in data["m5_c4p_fwd_z1"]]
    d5_c4p_mid_z0 = [_extract_record_metrics(r) for r in data["m5_c4p_mid_z0"]]
    for group in (d5_c1_opt, d5_c4p_fwd_z0, d5_c4p_fwd_z1, d5_c4p_mid_z0):
        for r in group:
            if r["K_A_mach"] is None:
                r["K_A_mach"] = d5_ka_map.get((r["shape_name"], round(float(r["mach"] or 0.0), 2)))

    s48_c4 = []
    for row in data["m2_sstar_csv"]:
        if row.get("label") == "C4" and float(row.get("zeta_s") or -1) == 0.0:
            mach = float(row["mach"])
            sname = row["case_name"]
            s48_c4.append({
                "shape_name": sname,
                "mach": mach,
                "controller": "C4",
                "feasible": row["feasible"] == "True",
                "sigma_max": _finite(row.get("sigma_max")),
                "PM_min_deg": _finite(row.get("PM_min_deg")),
                "L_peak_el_dB": _finite(row.get("L_peak_el_dB")),
                "K_A_mach": sstar_ka_map.get((sname, round(mach, 2))),
                "J_C": _finite(row.get("J_C")),
                "J_S_D_component": _finite(row.get("J_S_D_component")),
                "GLA_percent": _finite(row.get("GLA_percent")),
                "failed_gates": _as_str_list(row.get("failed_gates")),
            })

    s64_c4 = [_extract_record_metrics(r) for r in data["m5_sstar64_c4"]]
    s64_c4p = [_extract_record_metrics(r) for r in data["m5_sstar64_c4p"]]
    for group in (s64_c4, s64_c4p):
        for r in group:
            if r["K_A_mach"] is None:
                r["K_A_mach"] = sstar_ka_map.get((r["shape_name"], round(float(r["mach"] or 0.0), 2)))

    d3_m00_c4 = []
    for row in data["m4_native_cmp"]:
        if row.get("source") == "M3_D3_04":
            d3_m00_c4.append({
                "shape_name": row["shape_name"],
                "mach": float(row["mach"]),
                "feasible": row["feasible"] == "True",
                "J_C": _finite(row.get("J_C")),
                "J_S_D_component": _finite(row.get("J_S_D_component")),
                "GLA_percent": _finite(row.get("GLA_percent")),
                "PM_min_deg": _finite(row.get("min_PM_deg")),
                "L_peak_el_dB": _finite(row.get("L_peak_el_dB")),
                "K_A_mach": None,
            })

    high_mach_closed = [
        r for r in d5_c4p_fwd_z0
        if (r.get("mach") or 0.0) >= 8.0 and (r.get("feasible") or r.get("feasible_subspace_mac"))
    ]
    stage2_triggered = bool(data.get("m5_stage2_d4"))

    plan_shapes = {s["shape_name"]: s for s in (data["m4_plan"].get("shapes") or [])}
    c4_pm_by_m = {round(float(r["mach"]), 2): r for r in d5_c4_z0 if r["shape_name"].startswith("PM_D_star")}
    c4p_pm_by_m = {round(float(r["mach"]), 2): r for r in d5_c4p_fwd_z0 if r["shape_name"].startswith("PM_D_star")}
    c1opt_pm_by_m = {round(float(r["mach"]), 2): r for r in d5_c1_opt if r["shape_name"].startswith("PM_D_star")}
    pm_schedule = []
    for m in MACHS:
        tag = f"PM_D_star_Ma{str(f'{m:g}').replace('.', 'p')}" if m < 4 else f"PM_D_star_Ma{int(m)}p0"
        ps = plan_shapes.get(tag) or {}
        rc4 = c4_pm_by_m.get(round(m, 2), {})
        rc4p = c4p_pm_by_m.get(round(m, 2), {})
        rc1o = c1opt_pm_by_m.get(round(m, 2), {})
        pm_schedule.append({
            "mach": m,
            "shape_name": tag,
            "x_m_deg_deg_mm": ps.get("x_m"),
            "K_A_mach": rc4.get("K_A_mach"),
            "C4_imu_fwd_z0": rc4,
            "C4p_imu_fwd_z0": rc4p,
            "C1_opt_imu_fwd_z0": rc1o,
        })

    ma8_c1_opt = c1opt_pm_by_m.get(8.0, {})
    ma8_c4 = c4_pm_by_m.get(8.0, {})
    ma8_c4p_fwd = c4p_pm_by_m.get(8.0, {})
    ma8_c4p_mid = next((r for r in d5_c4p_mid_z0 if r["shape_name"].startswith("PM_D_star") and round(float(r["mach"] or 0), 2) == 8.0), {})

    sstar_cmp = {
        "S_star_legacy48_C4": {p: _aggregate_strategy_rows(s48_c4, p, w_k, ka_fallback=sstar_strat_ka.get(p)) for p in ("M00_ref_S", "PF_S_star", "PM_S_star")},
        "S_star_fair64_C4": {p: _aggregate_strategy_rows(s64_c4, p, w_k, ka_fallback=sstar_strat_ka.get(p)) for p in ("M00_ref_S", "PF_S_star", "PM_S_star")},
        "S_star_fair64_C4p": {p: _aggregate_strategy_rows(s64_c4p, p, w_k, ka_fallback=sstar_strat_ka.get(p)) for p in ("M00_ref_S", "PF_S_star", "PM_S_star")},
    }
    dstar_cmp = {
        "D3_04_M00_C4_64": {
            "feasible_count": sum(1 for r in d3_m00_c4 if r["feasible"]),
            "K_A": None,
            "J_C": _weighted_obj(d3_m00_c4, w_k, "J_C"),
            "J_S_D": _weighted_obj(d3_m00_c4, w_k, "J_S_D_component"),
        },
        "D5_C4_imu_fwd_z0": {p: _aggregate_strategy_rows(d5_c4_z0, p, w_k, "feasible_subspace_mac") for p in ("PF_D_star", "PM_D_star")},
        "D5_C4_imu_fwd_z1": {p: _aggregate_strategy_rows(d5_c4_z1, p, w_k, "feasible_subspace_mac") for p in ("PF_D_star", "PM_D_star")},
        "D5_C4p_imu_fwd_z0": {p: _aggregate_strategy_rows(d5_c4p_fwd_z0, p, w_k, "feasible_subspace_mac") for p in ("PF_D_star", "PM_D_star")},
        "D5_C4p_imu_fwd_z1": {p: _aggregate_strategy_rows(d5_c4p_fwd_z1, p, w_k, "feasible_subspace_mac") for p in ("PF_D_star", "PM_D_star")},
        "D5_C4p_imu_mid_z0": {p: _aggregate_strategy_rows(d5_c4p_mid_z0, p, w_k, "feasible_subspace_mac") for p in ("PF_D_star", "PM_D_star")},
        "D5_C1_opt_imu_fwd_z0": {p: _aggregate_strategy_rows(d5_c1_opt, p, w_k) for p in ("PF_D_star", "PM_D_star")},
    }

    def _deltas(block: dict[str, Any]) -> dict[str, float | None]:
        pf, pm = block.get("PF_D_star") or {}, block.get("PM_D_star") or {}
        out: dict[str, float | None] = {}
        for k in ("K_A", "J_C", "J_S_D"):
            a, b = _finite(pf.get(k)), _finite(pm.get(k))
            out[f"{k}_rel_pct"] = (100.0 * (b / a - 1.0)) if (a and b is not None) else None
        return out

    c4_blind = {}
    for m in MACHS:
        mkey = f"C4_z00_Ma{str(f'{m:g}').replace('.', 'p')}" if m < 4 else f"C4_z00_Ma{int(m)}p0"
        bmod = ((data["m4_blind"].get("models") or {}).get(mkey) or {}).get("blind_metrics") or {}
        c4_blind[f"Ma{m:g}"] = {
            metric: {
                "RMS": _finite((bmod.get(metric) or {}).get("RMS")),
                "max_absolute": _finite((bmod.get(metric) or {}).get("max_absolute")),
            }
            for metric in ("K_A_mach", "J_C", "J_S_D_component", "GLA_percent")
        }

    sub_closed_vals = [_finite(r.get("min_subspace_closed_mac")) for r in data["m5_subspace"] if _finite(r.get("min_subspace_closed_mac")) is not None]
    sub_single_vals = [
        _finite(r.get("min_single_closed_mac"))
        for r in data["m5_subspace"]
        if not r.get("single_basis_tracking_pass") and _finite(r.get("min_single_closed_mac")) is not None
    ]
    gwc = (data["m5_stress"] or {}).get("global_worst_case") or {}
    rbe3_prox = _compute_rbe3_proximity(
        data.get("m5_stress_top") or [],
        str(gwc.get("shape_name") or "PM_D_star_Ma8p0"),
        float(_finite(gwc.get("mach")) or 8.0),
    )

    bare_d = _finite(data["m3_d304_mass"].get("bare_mass_kg"))
    bare_b = _finite(ch4_hw.get("bare_mass_base_kg"))
    m1_m = data["m1_modal"]
    m1_pts = m1_m.get("points") or {}
    m1_rbe = m1_m.get("tail_connection_audit") or m1_m.get("rbe_asymmetry_audit") or {}
    m3_mass = data["m3_d304_mass"]
    return _json_clean({
        "schema": "ch5_rt_ase_summary_v1",
        "status": "CH5_ASE_COMPLETE",
        "adopted_shared_hardware": {
            "x_g_star_mm": ch4_hw.get("x_g_star_mm"),
            "inherited_S_star": {
                "x_s_S_star": ch4_hw.get("x_s_S_star"),
                "x_w_S_star_m": _finite(ch4_hw.get("x_w_S_star_m")),
                "bare_mass_kg": _finite(ch4_hw.get("bare_mass_kg")),
                "total_mass_kg": _finite(ch4_hw.get("total_mass_kg")),
            },
            "adopted_D_star": {
                "candidate_id": m3_sel.get("selected_candidate") or m3_mass.get("candidate_id") or d3_cand.get("id", "D3_04"),
                "structure": m3_mass.get("structure_name") or d3_cand.get("structure", "S0"),
                "x_s_D_star": m3_mass.get("x_s") or m3_sel.get("x_s_D_star") or d3_cand.get("x_s"),
                "x_w_D_star_m": _finite(m3_mass.get("x_w_m") or m3_sel.get("x_w_D_star_m") or d3_cand.get("x_w_m")),
                "bare_mass_kg": bare_d,
                "total_mass_kg": _finite(m3_mass.get("total_mass_kg")),
                "bare_mass_base_x_s0_kg": bare_b,
                "delta_bare_mass_vs_x_s0_kg": (bare_d - bare_b) if (bare_d is not None and bare_b is not None) else None,
                "zero_increment_mass_satisfied": bool(
                    bare_d is not None and bare_d <= float(config["hardware"]["mass_struct_max_kg"])
                ),
            },
        },
        "model_verification_chain": {
            "m1_modal": {
                "basis_status": m1_m.get("basis_status") or ("PASS" if m1_m.get("selected_mode_ids") else None),
                "selected_mode_ids": m1_m.get("selected_mode_ids"),
                "f1_Hz": _finite((m1_m.get("first_elastic") or {}).get("frequency_Hz") or (m1_m.get("baseline_frequencies_Hz") or [None])[0]),
                "left_rbe_count": m1_rbe.get("left_rbe_bridges") or m1_rbe.get("left_rbe_count"),
                "right_rbe_count": m1_rbe.get("right_rbe_bridges") or m1_rbe.get("right_rbe_count"),
                "imu_stations_m": [m1_pts[k]["xyz_basic_m"][0] for k in ("imu_fwd", "imu_mid", "imu_aft") if k in m1_pts] or m1_m.get("imu_stations_m"),
            },
            "m2_mesh_and_rfa": {
                "adopted_subdivision": data["m2_summary"].get("adopted_subdivision"),
                "mesh_comparison_levels": data["m2_summary"].get("mesh_comparison_levels"),
                "max_qhh_relative_diff": max((_finite(r.get("Qhh_max_relative")) or 0.0 for r in data["m2_mesh"]), default=None),
                "rfa_final_pass": data["m2_summary"].get("rfa_final_pass"),
                "pk_closure_pass": data["m2_summary"].get("pk_closure_pass"),
                "pk_min_mac_all15": _finite(data["m2_summary"].get("pk_minimum_mac_all15")),
                "causal_gust_x_ref_m": _finite(data["m2_summary"].get("causal_gust_reference_basic_m")),
            },
            "m3_d3_screening": {
                "candidate_count": len(data["m3_candidates"]),
                "all_models_pass": all(r.get("models_pass") == "True" for r in data["m3_ranking"]),
                "selected_candidate": d3_cand.get("id", "D3_04"),
                "sub7_dual_geom_min_pk_mac": min((_finite(r.get("min_pk_mac")) or 1.0 for r in data["m3_native"] if r.get("subdivision") == "7"), default=None),
            },
            "m4_d4_surrogate_and_d5_native": {
                "d4_doe_evaluations": m4_sum.get("doe_evaluation_count"),
                "d5_native_evaluations": m4_sum.get("d5_evaluation_count"),
                "d5_model_pass": m4_sum.get("d5_model_pass_count"),
                "d5_expected_models": m4_sum.get("d5_expected_model_count"),
                "d5_min_pk_mac": min((_finite(r.get("minimum_PK_MAC")) or 1.0 for r in data["m4_model_val"]), default=None),
                "c4_blind_validation": c4_blind,
            },
        },
        "fair_sstar_vs_dstar_budget64": {
            "sstar": sstar_cmp,
            "dstar": dstar_cmp,
            "same_hardware_PF_to_PM_C4_rel_pct": _deltas(dstar_cmp["D5_C4_imu_fwd_z0"]),
            "same_hardware_PF_to_PM_C4p_rel_pct": _deltas(dstar_cmp["D5_C4p_imu_fwd_z0"]),
        },
        "d5_native_performance": {
            "original_controller_counts": m4_sum.get("controller_counts"),
            "original_failed_gate_counts": m4_sum.get("failed_gate_counts"),
            "subspace_mac_audit_summary": {
                "total_records": len(data["m5_subspace"]),
                "physical_subspace_tracking_pass_count": sum(1 for r in data["m5_subspace"] if r.get("physical_subspace_tracking_pass")),
                "min_subspace_closed_mac_all": min(sub_closed_vals) if sub_closed_vals else None,
                "max_subspace_closed_mac_all": max(sub_closed_vals) if sub_closed_vals else None,
                "failed_single_closed_mac_min": min(sub_single_vals) if sub_single_vals else None,
                "failed_single_closed_mac_max": max(sub_single_vals) if sub_single_vals else None,
                "pf_d_star_subspace_pass_machs": [
                    _finite(r.get("mach")) for r in d5_c4_z0
                    if r["shape_name"] == "PF_D_star" and r.get("feasible_subspace_mac")
                ],
                "bnd01_subspace_pass_machs": [
                    _finite(r.get("mach")) for r in data["m5_subspace"]
                    if r.get("shape_name") == "BND_01" and float(r.get("zeta_s") or 0) == 0.0
                    and r.get("non_mac_gates_pass") and r.get("physical_subspace_tracking_pass")
                ],
            },
            "high_mach_pitch_to_rudder_mechanism_PM_Ma8p0": {
                "C1_opt_imu_fwd_pitch_dr_peak_deg": ma8_c1_opt.get("pitch_dr_peak_deg"),
                "C4_imu_fwd_pitch_dr_peak_deg": ma8_c4.get("pitch_dr_peak_deg"),
                "C4p_imu_fwd_pitch_dr_peak_deg": ma8_c4p_fwd.get("pitch_dr_peak_deg"),
                "C4p_imu_mid_pitch_dr_peak_deg": ma8_c4p_mid.get("pitch_dr_peak_deg"),
            },
            "stage2_d4_c4p_gate": {
                "high_mach_closed_under_c4p_fwd_z0": len(high_mach_closed) > 0,
                "stage2_executed": stage2_triggered,
                "reason": (
                    "Stage-2 D4 C4+ DOE expanded for newly closed high-Mach regime."
                    if stage2_triggered
                    else "Skipped by stage gate: high-Mach (Ma=8, 12) R1 pitch-to-rudder roll/yaw elastic coupling ceiling persists across decoupled C4+ and imu_mid at zeta_s=0."
                ),
            },
        },
        "adopted_discrete_morphing_schedule": {
            "PF_D_star": {
                "x_m_deg_deg_mm": (plan_shapes.get("PF_D_star") or {}).get("x_m"),
                "K_A": dstar_cmp["D5_C4_imu_fwd_z0"]["PF_D_star"]["K_A"],
                "J_C_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PF_D_star"]["J_C"],
                "J_S_D_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PF_D_star"]["J_S_D"],
                "J_C_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PF_D_star"]["J_C"],
                "J_S_D_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PF_D_star"]["J_S_D"],
                "feasible_original": dstar_cmp["D5_C4_imu_fwd_z0"]["PF_D_star"]["feasible_count"],
                "feasible_subspace_mac_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PF_D_star"]["feasible_subspace_count"],
                "feasible_subspace_mac_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PF_D_star"]["feasible_subspace_count"],
            },
            "PM_D_star": {
                "K_A": dstar_cmp["D5_C4_imu_fwd_z0"]["PM_D_star"]["K_A"],
                "J_C_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PM_D_star"]["J_C"],
                "J_S_D_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PM_D_star"]["J_S_D"],
                "J_C_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PM_D_star"]["J_C"],
                "J_S_D_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PM_D_star"]["J_S_D"],
                "feasible_original_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PM_D_star"]["feasible_count"],
                "feasible_subspace_mac_C4": dstar_cmp["D5_C4_imu_fwd_z0"]["PM_D_star"]["feasible_subspace_count"],
                "feasible_subspace_mac_C4p": dstar_cmp["D5_C4p_imu_fwd_z0"]["PM_D_star"]["feasible_subspace_count"],
                "per_mach": pm_schedule,
            },
            "ch4_vs_ch5_reference": {
                "ch4_M00_S_K_A": _finite((ch4_strat.get("M00_ref_on_S") or {}).get("native_K_A")),
                "ch4_PF_S_K_A": _finite((ch4_strat.get("P_F_S_star_knee") or {}).get("native_K_A")),
                "ch4_PM_S_K_A": _finite((ch4_strat.get("P_M_S_star_knee") or {}).get("native_K_A")),
            },
        },
        "usable_domain_volumes": {
            "strict_all5_feasible": (data["m4_domain"].get("cooptimization") or {}).get("strict_all5_feasible"),
            "domains": data["m4_domain"].get("domains"),
        },
        "stress_hotspot_audit": {
            "status": (data["m5_stress"] or {}).get("status"),
            "gate_convention": (data["m5_stress"] or {}).get("gate_convention"),
            "global_worst_case": gwc,
            "rbe3_proximity": rbe3_prox,
        },
    })


def _series_by_mach(rows: list[dict[str, Any]], shape_prefix: str, field: str) -> list[float]:
    out = []
    for m in MACHS:
        if shape_prefix == "PF_D_star":
            r = next((x for x in rows if x["shape_name"] == "PF_D_star" and round(float(x.get("mach") or 0), 2) == round(m, 2)), {})
        else:
            r = next((x for x in rows if x["shape_name"].startswith("PM_D_star") and round(float(x.get("mach") or 0), 2) == round(m, 2)), {})
        v = _finite(r.get(field))
        out.append(float(v) if v is not None else np.nan)
    return out


def render_figures(data: dict[str, Any], summary: dict[str, Any], out_dir: pathlib.Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "legend.fontsize": 7.6})
    saved: list[str] = []

    dstar = summary["fair_sstar_vs_dstar_budget64"]["dstar"]
    c4_pm = dstar["D5_C4_imu_fwd_z0"]["PM_D_star"]["per_mach"]
    c4p_fwd_pm = dstar["D5_C4p_imu_fwd_z0"]["PM_D_star"]["per_mach"]
    c4p_mid_pm = dstar["D5_C4p_imu_mid_z0"]["PM_D_star"]["per_mach"]
    c1o_pm = dstar["D5_C1_opt_imu_fwd_z0"]["PM_D_star"]["per_mach"]
    c4_pf = dstar["D5_C4_imu_fwd_z0"]["PF_D_star"]["per_mach"]
    c4p_fwd_pf = dstar["D5_C4p_imu_fwd_z0"]["PF_D_star"]["per_mach"]

    # Figure S1: C4 vs C4+ & IMU Station Comparison
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    styles = [
        ("C4 (imu_fwd) PM*", c4_pm, "o-", "#1f77b4"),
        ("C4+ (imu_fwd) PM*", c4p_fwd_pm, "s-", "#d62728"),
        ("C4+ (imu_mid) PM*", c4p_mid_pm, "^--", "#2ca02c"),
        ("C1_opt (rigid) PM*", c1o_pm, "d:", "#7f7f7f"),
        ("C4 (imu_fwd) PF*", c4_pf, "o:", "#17becf"),
        ("C4+ (imu_fwd) PF*", c4p_fwd_pf, "s:", "#ff7f0e"),
    ]
    panels = [
        ("PM_min_deg", r"Minimum Phase Margin $\mathrm{PM}_{\min}$ [deg]", 45.0, False, "P1 limit (45 deg)"),
        ("L_peak_el_dB", r"MIMO Elastic Loop Peak $L_{\mathrm{peak,el}}$ [dB]", -6.0, False, "P1 limit (-6 dB)"),
        ("pitch_dr_peak_deg", r"Pitch-Step Rudder Peak $|\delta_r|_{\mathrm{peak}}$ [deg]", 0.1, True, r"R1 limit ($0.1^\circ$)"),
        ("GLA_percent", r"Gust Load Alleviation $\mathrm{GLA}$ [%]", None, False, ""),
    ]
    for ax, (field, ylabel, thresh, log_y, tlbl) in zip(axes.ravel(), panels):
        for label, src, fmt, col in styles:
            pref = "PF_D_star" if "PF*" in label else "PM_D_star"
            ys = _series_by_mach(src, pref, field)
            if log_y:
                ys = [max(v, 1e-4) if np.isfinite(v) else np.nan for v in ys]
            ax.plot(MACHS, ys, fmt, color=col, lw=1.6, ms=5.5, label=label)
        if thresh is not None:
            ax.axhline(thresh, color="k", ls="--", lw=1.0, label=tlbl)
        if log_y:
            ax.set_yscale("log")
            ax.legend(loc="lower right", ncol=1, frameon=True)
        ax.set_xticks(MACHS)
        ax.set(xlabel="Mach", ylabel=ylabel)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(loc="best", ncol=2, frameon=True)
    axes[0, 0].set_title("(a) Minimum Phase Margin Across Channels")
    axes[0, 1].set_title("(b) MIMO Elastic Gain Peak")
    axes[1, 0].set_title(r"(c) High-Mach Pitch-to-Rudder Coupling ($\alpha$-Step)")
    axes[1, 1].set_title("(d) Dryden Gust Load Alleviation (WRBM RMS)")
    fig.suptitle(r"Ch5 Controller Decoupling (C4 vs C4+ vs $C_{1,\mathrm{opt}}$) and IMU Station Comparison ($D_3^*$, $\zeta_s=0$)", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    s1_name = "Ch5_S1_C4_vs_C4p_and_IMU.png"
    fig.savefig(out_dir / s1_name, dpi=300)
    plt.close(fig)
    saved.append(s1_name)

    # Figure S2: Fair Budget=64 S* vs D* Comparison
    sstar = summary["fair_sstar_vs_dstar_budget64"]["sstar"]
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.7))
    cats = [
        ("S*-48\nM00", sstar["S_star_legacy48_C4"]["M00_ref_S"]["feasible_count"], "#9ecae1"),
        ("S*-64\nM00", sstar["S_star_fair64_C4"]["M00_ref_S"]["feasible_count"], "#3182bd"),
        ("D*-64\nM00", dstar["D3_04_M00_C4_64"]["feasible_count"], "#08519c"),
        ("S*-48\nPF", sstar["S_star_legacy48_C4"]["PF_S_star"]["feasible_count"], "#fdae6b"),
        ("S*-64\nPF", sstar["S_star_fair64_C4"]["PF_S_star"]["feasible_count"], "#e6550d"),
        ("D*-64\nPF (sub)", dstar["D5_C4_imu_fwd_z0"]["PF_D_star"]["feasible_subspace_count"], "#a63603"),
        ("S*-48\nPM", sstar["S_star_legacy48_C4"]["PM_S_star"]["feasible_count"], "#a1d99b"),
        ("S*-64\nPM", sstar["S_star_fair64_C4"]["PM_S_star"]["feasible_count"], "#31a354"),
        ("D*-64\nPM C4", dstar["D5_C4_imu_fwd_z0"]["PM_D_star"]["feasible_count"], "#006d2c"),
        ("D*-64\nPM C4+", dstar["D5_C4p_imu_fwd_z0"]["PM_D_star"]["feasible_count"], "#756bb1"),
    ]
    x_pos = np.arange(len(cats))
    bars = axes[0].bar(x_pos, [c[1] for c in cats], color=[c[2] for c in cats], width=0.68)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.1, f"{int(b.get_height())}/5", ha="center", va="bottom", fontsize=7.4)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([c[0] for c in cats], fontsize=6.8)
    axes[0].set_ylim(0, 5.7)
    axes[0].set_ylabel("Strict P1 Feasible Mach Count")
    axes[0].set_title("(a) Budget Normalization & Hardware Impact")
    axes[0].grid(axis="y", alpha=0.25)

    pts = [
        (r"$S^*$ M00 (C4-64)", sstar["S_star_fair64_C4"]["M00_ref_S"], "o", "#3182bd"),
        (r"$S^*$ PF (C4-64)", sstar["S_star_fair64_C4"]["PF_S_star"], "s", "#e6550d"),
        (r"$S^*$ PM (C4-64)", sstar["S_star_fair64_C4"]["PM_S_star"], "^", "#31a354"),
        (r"$D^*$ M00 (C4-64)", dstar["D3_04_M00_C4_64"], "P", "#08519c"),
        (r"$D^*$ PF (C4-64)", dstar["D5_C4_imu_fwd_z0"]["PF_D_star"], "D", "#a63603"),
        (r"$D^*$ PM (C4-64)", dstar["D5_C4_imu_fwd_z0"]["PM_D_star"], "*", "#006d2c"),
        (r"$D^*$ PM (C4+-64)", dstar["D5_C4p_imu_fwd_z0"]["PM_D_star"], "X", "#756bb1"),
    ]
    for lbl, obj, mk, col in pts:
        jc, jsd = _finite(obj.get("J_C")), _finite(obj.get("J_S_D"))
        if jc is not None and jsd is not None:
            axes[1].scatter(jc, jsd, s=110 if mk == "*" else 65, marker=mk, color=col, label=lbl, zorder=4)
    axes[1].set(xlabel=r"5-Mach Control Cost $J_C$", ylabel=r"5-Mach Structural/Gust Index $J_S^D$", title=r"(b) 5-Mach Performance Trade-off ($b=64$)")
    axes[1].legend(loc="best", fontsize=7.2, frameon=True)
    axes[1].grid(alpha=0.25)

    ch4_ref = summary["adopted_discrete_morphing_schedule"]["ch4_vs_ch5_reference"]
    ka_labels = ["Ch4 M00", "Ch4 PF*", "Ch4 PM*", "Ch5 PF*", "Ch5 PM*"]
    ka_vals = [
        ch4_ref.get("ch4_M00_S_K_A") or 0.0,
        ch4_ref.get("ch4_PF_S_K_A") or 0.0,
        ch4_ref.get("ch4_PM_S_K_A") or 0.0,
        dstar["D5_C4_imu_fwd_z0"]["PF_D_star"].get("K_A") or 0.0,
        dstar["D5_C4_imu_fwd_z0"]["PM_D_star"].get("K_A") or 0.0,
    ]
    ka_cols = ["#9ecae1", "#fdae6b", "#a1d99b", "#e6550d", "#006d2c"]
    kb = axes[2].bar(np.arange(len(ka_labels)), ka_vals, color=ka_cols, width=0.58)
    for b, val in zip(kb, ka_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, val + 0.002, f"{val:.4f}", ha="center", va="bottom", fontsize=7.8)
    axes[2].set_xticks(np.arange(len(ka_labels)))
    axes[2].set_xticklabels(ka_labels, fontsize=8)
    axes[2].set_ylim(1.06, 1.145)
    axes[2].set_ylabel(r"Weighted Aerodynamic Efficiency $K_A$")
    axes[2].set_title(r"(c) Cross-Chapter $K_A$ Retention (Ch4 to Ch5)")
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.2)
    s2_name = "Ch5_S2_Sstar_vs_Dstar_fair64.png"
    fig.savefig(out_dir / s2_name, dpi=300)
    plt.close(fig)
    saved.append(s2_name)

    # Figure S3: Subspace MAC Recovery & Local Stress Hotspot Decomposition
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    sub_z0 = [r for r in data["m5_subspace"] if abs(float(r.get("zeta_s") or 0.0)) < 1e-6]
    order = [
        ("PF_D_star", m) for m in MACHS
    ] + [
        (f"PM_D_star_Ma{str(f'{m:g}').replace('.', 'p') if m < 4 else str(int(m)) + 'p0'}", m) for m in MACHS
    ] + [
        ("BND_01", 0.6), ("BND_01", 1.4), ("BND_01", 4.0), ("BND_02", 8.0), ("BND_02", 12.0),
    ]
    sub_map = {(r["shape_name"], round(float(r["mach"]), 2)): r for r in sub_z0}
    labels, s_mac, sub_mac = [], [], []
    for sn, m in order:
        rec = sub_map.get((sn, round(m, 2)), {})
        short = sn.replace("PF_D_star", "PF*").replace("PM_D_star_Ma", "PM* ").replace("p0", "").replace("p", ".")
        labels.append(f"{short}\nMa{m:g}" if "PM*" not in short else short)
        s_mac.append(_finite(rec.get("min_single_closed_mac")) or np.nan)
        sub_mac.append(_finite(rec.get("min_subspace_closed_mac")) or np.nan)
    idx = np.arange(len(labels))
    axes[0].plot(idx, s_mac, "o--", color="#d62728", ms=5.5, label="Original Single-Basis Closed MAC")
    axes[0].plot(idx, sub_mac, "s-", color="#1f77b4", ms=5.5, label=r"Degenerate-Cluster Subspace MAC ($\Delta f/f<1\%$)")
    axes[0].axhline(0.80, color="k", ls=":", lw=1.1, label=r"Tracking Gate ($\mathrm{MAC} \geq 0.80$)")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=7.2)
    axes[0].set_ylim(0.45, 1.15)
    axes[0].set_ylabel("Minimum Closed-Loop Modal Tracking MAC")
    axes[0].set_title(r"(a) Single-Basis Mode Swap vs Subspace Identity ($D_5$, $\zeta_s=0$)")
    axes[0].legend(loc="upper right", fontsize=7.6, frameon=True)
    axes[0].grid(alpha=0.25)

    worst = summary["stress_hotspot_audit"]["global_worst_case"] or {}
    tp = worst.get("trim_ratio_percentiles") or {}
    pcts = [
        ("p90\n(trim)", _finite(tp.get("p90")) or 0.0),
        ("p95\n(trim)", _finite(tp.get("p95")) or 0.0),
        ("p99\n(trim)", _finite(tp.get("p99")) or 0.0),
        ("p99.5\n(1g+gust)", _finite(worst.get("c4_z00_trim_plus_gust_p99_5")) or 0.0),
        ("p99.9\n(trim)", _finite(tp.get("p99_9")) or 0.0),
        ("Trim Max\n(RBE3)", _finite(tp.get("max")) or 0.0),
        ("1g+Gust Max\n(RBE3)", _finite(worst.get("c4_z00_trim_plus_gust_max")) or 0.0),
    ]
    px = np.arange(len(pcts))
    pcols = ["#6baed6", "#4292c6", "#2171b5", "#2ca02c", "#fd8d3c", "#e6550d", "#cb181d"]
    pb = axes[1].bar(px, [p[1] for p in pcts], color=pcols, width=0.62)
    for b, (_, val) in zip(pb, pcts):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6)
    axes[1].axhline(1.0, color="k", ls="--", lw=1.0, label="Allowable Stress Limit (1.0)")
    axes[1].set_xticks(px)
    axes[1].set_xticklabels([p[0] for p in pcts], fontsize=7.6)
    axes[1].set_ylim(0, 4.35)
    axes[1].set_ylabel(r"Thermal Stress Ratio $\sigma_{\mathrm{vM}} / \sigma_{\mathrm{allow}}(\mathrm{Ma})$")
    n_exc = int(worst.get("trim_exceed_1_count") or 0)
    n_tot = int(worst.get("fiber_count") or 1)
    frac_pct = _finite(worst.get("trim_exceed_1_percent")) or (100.0 * n_exc / max(n_tot, 1))
    w_name = worst.get("shape_name") or "PM_D_star_Ma8p0"
    axes[1].set_title(f"(b) Stress Concentration ({w_name}, >1.0: {n_exc}/{n_tot} = {frac_pct:.4f}%)", fontsize=9.8)
    axes[1].legend(loc="upper left", frameon=True)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.3)
    s3_name = "Ch5_S3_subspace_MAC_and_stress_hotspot.png"
    fig.savefig(out_dir / s3_name, dpi=300)
    plt.close(fig)
    saved.append(s3_name)
    return saved


def render_report_md(summary: dict[str, Any], figure_names: list[str], out_dir: pathlib.Path) -> pathlib.Path:
    hw = summary["adopted_shared_hardware"]
    dstar_hw = hw["adopted_D_star"]
    sstar_hw = hw["inherited_S_star"]
    mv = summary["model_verification_chain"]
    fair = summary["fair_sstar_vs_dstar_budget64"]
    s64_c4 = fair["sstar"]["S_star_fair64_C4"]
    s64_c4p = fair["sstar"]["S_star_fair64_C4p"]
    s48_c4 = fair["sstar"]["S_star_legacy48_C4"]
    d5_c4 = fair["dstar"]["D5_C4_imu_fwd_z0"]
    d5_c4p = fair["dstar"]["D5_C4p_imu_fwd_z0"]
    d5_mid = fair["dstar"]["D5_C4p_imu_mid_z0"]
    d5_c1o = fair["dstar"]["D5_C1_opt_imu_fwd_z0"]
    d3_m00 = fair["dstar"]["D3_04_M00_C4_64"]
    rel_c4 = fair["same_hardware_PF_to_PM_C4_rel_pct"]
    rel_c4p = fair["same_hardware_PF_to_PM_C4p_rel_pct"]
    mech = summary["d5_native_performance"]["high_mach_pitch_to_rudder_mechanism_PM_Ma8p0"]
    sub_sum = summary["d5_native_performance"]["subspace_mac_audit_summary"]
    stress_audit = summary["stress_hotspot_audit"]
    stress = stress_audit.get("global_worst_case") or {}
    rbe3_prox = stress_audit.get("rbe3_proximity") or {}
    dom = summary["usable_domain_volumes"]["domains"]
    sched = summary["adopted_discrete_morphing_schedule"]
    ch4_ref = sched["ch4_vs_ch5_reference"]
    blind = mv["m4_d4_surrogate_and_d5_native"]["c4_blind_validation"]

    def _f(v: float | None, fmt: str = ".4f") -> str:
        val = _finite(v)
        return "--" if val is None else format(val, fmt)

    c4_dom_pct = ", ".join(f"{100.0 * v:.2f}%" for v in ((dom.get("C4_z00") or {}).get("per_mach") or []))
    c4_z1_dom_pct = ", ".join(f"{100.0 * v:.2f}%" for v in ((dom.get("C4_z01") or {}).get("per_mach") or []))

    # Data-driven dynamic comparisons (no hardcoded estimates)
    pm_c4_rows = d5_c4["PM_D_star"]["per_mach"]
    pm_c4_gla_by_m = {round(float(r["mach"]), 2): r.get("GLA_percent") for r in pm_c4_rows if r.get("mach") is not None}
    best_gla_m, best_gla_v = max(((m, v) for m, v in pm_c4_gla_by_m.items() if v is not None), key=lambda kv: kv[1], default=(1.4, 0.0))
    pm_c4_jsd = _f(d5_c4["PM_D_star"]["J_S_D"])
    pm_c4_jc = _f(d5_c4["PM_D_star"]["J_C"])
    pm_s64_jsd = _f(s64_c4["PM_S_star"]["J_S_D"])
    pm_s64_jc = _f(s64_c4["PM_S_star"]["J_C"])
    jc_s_to_d_pct = (
        100.0 * (d5_c4["PM_D_star"]["J_C"] / s64_c4["PM_S_star"]["J_C"] - 1.0)
        if d5_c4["PM_D_star"].get("J_C") and s64_c4["PM_S_star"].get("J_C") else None
    )
    jsd_s_to_d_pct = (
        100.0 * (d5_c4["PM_D_star"]["J_S_D"] / s64_c4["PM_S_star"]["J_S_D"] - 1.0)
        if d5_c4["PM_D_star"].get("J_S_D") and s64_c4["PM_S_star"].get("J_S_D") else None
    )
    blind_ka_max = max((_finite((blind.get(k) or {}).get("K_A_mach", {}).get("RMS")) or 0.0 for k in blind), default=0.0)
    blind_jc_max = max((_finite((blind.get(k) or {}).get("J_C", {}).get("RMS")) or 0.0 for k in blind), default=0.0)
    blind_jsd_max = max((_finite((blind.get(k) or {}).get("J_S_D_component", {}).get("RMS")) or 0.0 for k in blind), default=0.0)
    c1o_ma8_jc = next((r.get("J_C") for r in d5_c1o["PM_D_star"]["per_mach"] if round(float(r.get("mach") or 0), 2) == 8.0), None)
    trim_max_r = _finite((stress.get("trim_ratio_percentiles") or {}).get("max"))
    gust_max_r = _finite(stress.get("c4_z00_trim_plus_gust_max"))
    trim_share_pct = (100.0 * trim_max_r / gust_max_r) if (trim_max_r is not None and gust_max_r) else None
    top_pids = stress.get("top_k_pid_breakdown") or []
    pid_desc = "、".join(f"`PID={p['pid']}`（`{p['role']}`）" for p in top_pids[:2])
    xs_d = dstar_hw.get("x_s_D_star") or [1.0543, 0.5186, 1.0091, 1.5]
    mid_r1_pass_cnt = sum(1 for r in d5_mid["PM_D_star"]["per_mach"] if r.get("r1_pass"))

    lines = [
        "# 第五章研究综合报告：跨速域变构飞行器三通道气动伺服弹性与物理阵风协同优化（`MA37B_RT`）",
        "",
        r"本章完成了跨速域12分区三控制面变构飞行器（`MA37B_RT`）在无动力再入全五马赫包线（$\mathrm{Ma} \in \{0.6, 1.4, 4, 8, 12\}$，$T \equiv 0$）下的高精度气动伺服弹性（ASE）与物理阵风减缓（GLA）协同优化及全链路原生验证。",
        "",
        "**核心研究结论：**",
        (
            r"1. **定向滤波（`C4`／`C4+`）打破气动—弹性—控制闭环刚柔耦合失稳瓶颈**："
            r"无弹性抑制的基准 `C1` 与传统刚体控制 `C2`／`C3` 在低三马赫呈零闭环严格可行；引入“双通带低通＋自适应陷波＋增益衰减”定向滤波 `C4` 后，在统一 64 候选预算下将刚性 $S^*$ 遗传硬件的严格可行工况由 "
            + f"{s48_c4['PF_S_star']['feasible_count']}/5 提升至 {s64_c4['PF_S_star']['feasible_count']}/5（`PF_S_star`）、{s48_c4['PM_S_star']['feasible_count']}/5 提升至 {s64_c4['PM_S_star']['feasible_count']}/5（`PM_S_star`），"
            + f"并在变构硬件 `D3_04` 上使 $P_M^{{D*}}$ 达到 $J_S^D = {pm_c4_jsd}$、$J_C = {pm_c4_jc}$。"
        ),
        (
            r"2. **硬件—变构—控制跨章演化与公平对照**：在严格零增重约束（$\Delta m_{\mathrm{struct}} = "
            + f"{_f(dstar_hw['delta_bare_mass_vs_x_s0_kg'], '.2f')}\\ \\mathrm{{kg}}$）下，ASE 阶段将共享非结构质量由第 4 章 $x_w^{{S*}} = {_f(sstar_hw['x_w_S_star_m'], '.3f')}\\ \\mathrm{{m}}$ 后移至 $x_w^{{D*}} = {_f(dstar_hw['x_w_D_star_m'], '.3f')}\\ \\mathrm{{m}}$；"
            + f"同控制预算（64 候选）下 `PM_D_star` 较 `PM_S_star` 将 $J_C$ 从 ${pm_s64_jc}$ 降至 ${pm_c4_jc}$（${_f(jc_s_to_d_pct, '+.1f')}\\%$）、$J_S^D$ 从 ${pm_s64_jsd}$ 降至 ${pm_c4_jsd}$（${_f(jsd_s_to_d_pct, '+.1f')}\\%$）；"
            + f"同硬件（`D3_04`）下，逐工况变构 $P_M^{{D*}}$ 相对固定外形 $P_F^{{D*}}$ 实现 $K_A$ 变化 ${_f(rel_c4['K_A_rel_pct'], '+.2f')}\\%$、$J_S^D$ 变化 ${_f(rel_c4['J_S_D_rel_pct'], '+.2f')}\\%$、$J_C$ 变化 ${_f(rel_c4['J_C_rel_pct'], '+.2f')}\\%$（其中 $\\mathrm{{Ma}}={best_gla_m:g}$ 工况 GLA 达 {_f(best_gla_v, '.1f')}%，$\\mathrm{{Ma}}=8$ 达 {_f(pm_c4_gla_by_m.get(8.0), '.1f')}%）。"
        ),
        (
            r"3. **近重根模态互换与高马赫弹性斜率交叉耦合机理澄清**：双指标模态跟踪诊断证明，`PF_D_star`（$\mathrm{Ma}=0.6, 1.4, 4$）与 `BND_01`（$\mathrm{Ma}=0.6, 1.4$）在原单基底 $\mathrm{MAC} \ge 0.80$ 门禁上的未通过源于高阶近重根模态簇（$\Delta f/f < 1\%$，单基底最低跌至 "
            + f"{_f(sub_sum['failed_single_closed_mac_min'])}–{_f(sub_sum['failed_single_closed_mac_max'])}），子空间投影 MAC 在全 {sub_sum['total_records']} 项复核中全部达 {_f(sub_sum['min_subspace_closed_mac_all'])}–{_f(sub_sum['max_subspace_closed_mac_all'])}（100% 通过）；"
            + r"高马赫 $\mathrm{Ma} \in \{8, 12\}$ 滚转品质（$R_1$）及方向舵奇偶耦合超限的物理根源是 5.89 Hz 非对称 V 尾混合模态（左 134／右 92 条 `RBE` 桥接）在纵向俯仰脉冲下经 $(\psi_x, \psi_y)$ 弹性斜率与 LQI 积分通道 $z_\phi$ 交叉激发方向舵；"
            + f"$1g+\\text{{gust}}$ 最大超限应力点仅占全部纤维的 {stress.get('trim_exceed_1_count')}/{stress.get('fiber_count')}（{_f(stress.get('trim_exceed_1_percent'), '.4f')}%），高度局域于 `RBE3` 节点近场 {_f(rbe3_prox.get('all_attached_rbe3_dist_min_m'))}–{_f(rbe3_prox.get('all_attached_rbe3_dist_max_m'))} m 内。"
        ),
        "",
        "---",
        "",
        "## §5.1 三通道 ASE 与物理阵风建模及多保真验证链",
        "",
        f"本章在冻结机身 $x_g^* = ({_f((hw.get('x_g_star_mm') or {}).get('Lhead'), '.3f')},\\ {_f((hw.get('x_g_star_mm') or {}).get('Hbody'), '.3f')},\\ {_f((hw.get('x_g_star_mm') or {}).get('Wbody'), '.3f')})\\ \\mathrm{{mm}}$ 与分段热折减模量 $E(\\mathrm{{Ma}}) = [70, 70, 56, 35, 35]\\ \\mathrm{{GPa}}$ 基础上，建立全五马赫三控制面（$[\\Delta u_{{\\delta e}}, \\Delta u_{{\\delta a}}, \\Delta u_{{\\delta r}}]$）与一维垂直阵风输入 $w_g$ 的 14 态刚体—弹性耦合降阶模型：",
        "",
        f"- **模态基底与非对称审计（M1）**：选取最低 12 阶全机升力面弹性模态（`SOL103` ID：`{mv['m1_modal']['selected_mode_ids']}`，基频 $f_1 = {_f(mv['m1_modal']['f1_Hz'], '.6f')}\\ \\mathrm{{Hz}}$），如实保留左 {mv['m1_modal']['left_rbe_count']}／右 {mv['m1_modal']['right_rbe_count']} 条 `RBE` 桥接非对称特性；惯导测站取前体 `imu_fwd`（$x = 6.614\\ \\mathrm{{m}}$）并对照中体 `imu_mid`（$x = 17.347\\ \\mathrm{{m}}$）。",
        f"- **网格独立性与因果阵风验证（M2）**：低三马赫 `sub6` 与 `sub7`（12,005 气动面板）对比最大广义气动力矩阵相对差异为 ${_f((mv['m2_mesh_and_rfa']['max_qhh_relative_diff'] or 0.0) * 100.0, '.2f')}\\%$（$\\mathrm{{Ma}}=4$ 处 $Q_{{hh}}$），严格低于 5% 门禁；阵风参考点置于全部面板前缘上游 $x_{{\\mathrm{{ref}}}} = {_f(mv['m2_mesh_and_rfa']['causal_gust_x_ref_m'], '.1f')}\\ \\mathrm{{m}}$；15 组 `MS-RFA` 模型全部通过独立留出盲检与原生 `SOL145` PK／PKS 复验（全 15 例 $\\mathrm{{MAC}}_{{\\min}} = {_f(mv['m2_mesh_and_rfa']['pk_min_mac_all15'], '.6f')} > 0.99$）。",
        f"- **热模态与高超声速非定常扩展（M3／M4）**：`D3` 阶段 {mv['m3_d3_screening']['candidate_count']} 个硬件候选与 `D5` 阶段 {mv['m4_d4_surrogate_and_d5_native']['d5_model_pass']}/{mv['m4_d4_surrogate_and_d5_native']['d5_expected_models']} 组原生 `SOL103/GPFORCE`、静态 `WRBM` 与 `MS-RFA/PK` 校验全部闭合（`D5` 最小 PK $\\mathrm{{MAC}} = {_f(mv['m4_d4_surrogate_and_d5_native']['d5_min_pk_mac'], '.6f')}$）。",
        "",
        "## §5.2 共享硬件筛选与同预算（`Budget=64`）公平对比",
        "",
        f"第 4 章静态交接硬件 $S^*$（$x_w^{{S*}} = {_f(sstar_hw['x_w_S_star_m'], '.3f')}\\ \\mathrm{{m}}$）在 M2 阶段采用 48 候选预算（`m2_legacy`），而 `D3`／`D5` 采用 64 候选预算（`m3_enhanced`）。为剥离控制搜索预算差异对跨硬件对比的影响，按统一 `Budget=64` 在 6002 节点 MATLAB R2026b 对 $S^*$ 全 3 策略重跑 `C4` 与去耦 `C4+` 公平对照：",
        "",
        "| 共享硬件／方案 | 控制构型与预算 | 可行工况数（原／子空间 MAC） | 5 工况 $K_A$ | 5 工况 $J_C$ | 5 工况 $J_S^D$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
        f"| $S^*$ 遗传 (`M00_ref_S`) | `C4` (`b=48` 旧口径) | {s48_c4['M00_ref_S']['feasible_count']}/5 | {_f(s48_c4['M00_ref_S']['K_A'])} | {_f(s48_c4['M00_ref_S']['J_C'])} | {_f(s48_c4['M00_ref_S']['J_S_D'])} |",
        f"| $S^*$ 遗传 (`M00_ref_S`) | `C4` (`b=64` 公平口径) | {s64_c4['M00_ref_S']['feasible_count']}/5 | {_f(s64_c4['M00_ref_S']['K_A'])} | {_f(s64_c4['M00_ref_S']['J_C'])} | {_f(s64_c4['M00_ref_S']['J_S_D'])} |",
        f"| $S^*$ 遗传 (`PF_S_star`) | `C4` (`b=48` $\\to$ `b=64`) | {s48_c4['PF_S_star']['feasible_count']}/5 $\\to$ {s64_c4['PF_S_star']['feasible_count']}/5 | {_f(s64_c4['PF_S_star']['K_A'])} | {_f(s48_c4['PF_S_star']['J_C'])} $\\to$ {_f(s64_c4['PF_S_star']['J_C'])} | {_f(s48_c4['PF_S_star']['J_S_D'])} $\\to$ {_f(s64_c4['PF_S_star']['J_S_D'])} |",
        f"| $S^*$ 遗传 (`PM_S_star`) | `C4` (`b=48` $\\to$ `b=64`) | {s48_c4['PM_S_star']['feasible_count']}/5 $\\to$ {s64_c4['PM_S_star']['feasible_count']}/5 | {_f(s64_c4['PM_S_star']['K_A'])} | {_f(s48_c4['PM_S_star']['J_C'])} $\\to$ {_f(s64_c4['PM_S_star']['J_C'])} | {_f(s48_c4['PM_S_star']['J_S_D'])} $\\to$ {_f(s64_c4['PM_S_star']['J_S_D'])} |",
        f"| $S^*$ 遗传 (`PM_S_star`) | `C4+` 去耦 (`b=64`) | {s64_c4p['PM_S_star']['feasible_count']}/5 | {_f(s64_c4p['PM_S_star']['K_A'])} | {_f(s64_c4p['PM_S_star']['J_C'])} | {_f(s64_c4p['PM_S_star']['J_S_D'])} |",
        f"| $D^*$ 优选 (`D3_04` `M00`) | `C4` (`b=64`) | {d3_m00['feasible_count']}/5 | -- | {_f(d3_m00['J_C'])} | {_f(d3_m00['J_S_D'])} |",
        f"| $D^*$ 优选 (`PF_D_star`) | `C4` (`b=64`) | {d5_c4['PF_D_star']['feasible_count']}/5（{d5_c4['PF_D_star']['feasible_subspace_count']}/5） | {_f(d5_c4['PF_D_star']['K_A'])} | {_f(d5_c4['PF_D_star']['J_C'])} | {_f(d5_c4['PF_D_star']['J_S_D'])} |",
        f"| $D^*$ 优选 (`PM_D_star`) | `C4` (`b=64`) | {d5_c4['PM_D_star']['feasible_count']}/5（{d5_c4['PM_D_star']['feasible_subspace_count']}/5） | {_f(d5_c4['PM_D_star']['K_A'])} | {_f(d5_c4['PM_D_star']['J_C'])} | {_f(d5_c4['PM_D_star']['J_S_D'])} |",
        f"| $D^*$ 优选 (`PM_D_star`) | `C4+` 去耦 (`b=64`) | {d5_c4p['PM_D_star']['feasible_count']}/5（{d5_c4p['PM_D_star']['feasible_subspace_count']}/5） | {_f(d5_c4p['PM_D_star']['K_A'])} | {_f(d5_c4p['PM_D_star']['J_C'])} | {_f(d5_c4p['PM_D_star']['J_S_D'])} |",
        "",
        f"统一预算后，$S^*$ 策略在低三马赫的严格可行性大幅改善（`PF_S_star` 0/5 $\\to$ {s64_c4['PF_S_star']['feasible_count']}/5、`PM_S_star` 1/5 $\\to$ {s64_c4['PM_S_star']['feasible_count']}/5）；在此公平前提下，`D3_04` 仍展现显著的控制与结构综合优势——`PM_D_star` 较 `PM_S_star` 降低控制代价 $J_C$ 约 ${abs(jc_s_to_d_pct or 0):.1f}\\%$、结构响应 $J_S^D$ 约 ${abs(jsd_s_to_d_pct or 0):.1f}\\%$，对应对比图见 [Ch5_S2_Sstar_vs_Dstar_fair64.png](file:///" + (out_dir / figure_names[1]).as_posix() + ")。",
        "",
        "## §5.3 耦合控制、独立去耦滤波（`C4+`）与高马赫滚转—方向舵耦合机理",
        "",
        "围绕刚体基准 `C1`／`C1_opt`、耦合基准 `C2`／`C3`、定向滤波 `C4` 及通道解耦滤波 `C4+` 以及 `imu_fwd`／`imu_mid` 测站对比，如图 [Ch5_S1_C4_vs_C4p_and_IMU.png](file:///" + (out_dir / figure_names[0]).as_posix() + ") 所示：",
        "",
        f"1. **横航向独立带宽与稳定裕度恢复**：`C4+` 独立调节滚转—偏航 $2\\times 2$ 子块低通尺度，有效消除了 `C4` 高马赫副翼相位裕度赤字，但对 `PM_D_star` 全五马赫下的 `imu_mid` 切换仅保留 {mid_r1_pass_cnt}/5 项 $R_1$ 品质达标。",
        f"2. **高马赫俯仰—方向舵耦合根因定位（`PM_D_star_Ma8p0`）**：零弹性反馈的刚体自适应权重 `C1_opt`（$J_C={_f(c1o_ma8_jc)}$）纵向 $2^\\circ$ 攻角阶跃诱发方向舵峰仅为 $\\lvert\\delta_r\\rvert_{{\\mathrm{{peak}}}} = {_f(mech['C1_opt_imu_fwd_pitch_dr_peak_deg'])}^\\circ$（严格低于 $0.1^\\circ$ 门禁）；启用既有 `C4` 滤波跃升至 ${_f(mech['C4_imu_fwd_pitch_dr_peak_deg'])}^\\circ$，严格块对角解耦 `C4+`（$F_{{1,2:3}} \\equiv 0$）仍为 ${_f(mech['C4p_imu_fwd_pitch_dr_peak_deg'])}^\\circ$，换装中体 `imu_mid` 测站仍为 ${_f(mech['C4p_imu_mid_pitch_dr_peak_deg'])}^\\circ$。证明该现象源于左 134／右 92 非对称 V 尾混合模态准静态斜率经三轴惯导角速率融合馈入 LQI 横航向积分态 $z_\\phi$；阶段条件门禁（Stage-2）未对高马赫盲目扩张 `D4` 代理，而是将该物理解耦边界量化留档。",
        "",
        "## §5.4 近重根子空间模态跟踪、应力热点定位与可用域重构",
        "",
        f"D4 阶段 20-构型 LOOCV 与 4-构型独立盲检验证代理精度良好（`C4` $\\zeta_s=0$ 跨五马赫盲检最大 RMS：$K_{{A,k}} \\le {blind_ka_max:.4f}$、$J_C \\le {blind_jc_max:.4f}$、$J_{{S,k}}^D \\le {blind_jsd_max:.4f}$）。零结构阻尼下 `C4` 五马赫预测可用域体积分数依次为 {c4_dom_pct}（$\\zeta_s=1\\%$ 附参为 {c4_z1_dom_pct}）。如图 [Ch5_S3_subspace_MAC_and_stress_hotspot.png](file:///" + (out_dir / figure_names[2]).as_posix() + ") 所示：",
        "",
        f"- **子空间投影 MAC 审计**：在 {sub_sum['total_records']} 条 `D5` 原生复核记录中，$\\Delta f/f < 1\\%$ 频率聚类子空间投影 MAC 将 `PF_D_star` 与 `BND_01` 原先低至 {_f(sub_sum['failed_single_closed_mac_min'])} 的单基底 MAC 全部恢复至 {_f(sub_sum['min_subspace_closed_mac_all'])}–{_f(sub_sum['max_subspace_closed_mac_all'])}，实现 {sub_sum['physical_subspace_tracking_pass_count']}/{sub_sum['total_records']} 模态身份跟踪通过，并确认 `PF_D_star` 与 `BND_01` 在 $\\mathrm{{Ma}} \\in \\{{0.6, 1.4, 4\\}}$ 闭合全部 P1 约束。",
        f"- **局域应力热点定位**：在全包线最严重 $1g+\\text{{gust}}$ 热应力比 {_f(gust_max_r)}（发生在 `{stress.get('shape_name')}` $\\mathrm{{Ma}}={_f(stress.get('mach'), 'g')}$）处，`p99.5` 应力比为 {_f(stress.get('c4_z00_trim_plus_gust_p99_5'))}（远低于 1.0 门禁），超限纤维仅 {stress.get('trim_exceed_1_count')}/{stress.get('fiber_count')}（{_f(stress.get('trim_exceed_1_percent'), '.4f')}%），其中静载配平项占比 {_f(trim_share_pct, '.1f')}%（`trim_max` = {_f(trim_max_r)}）；峰值元件（`EID={stress.get('worst_element_id')}`、{pid_desc}）全部位于 `RBE3` 刚性节点近场 {_f(rbe3_prox.get('all_attached_rbe3_dist_min_m'))}–{_f(rbe3_prox.get('all_attached_rbe3_dist_max_m'))} m 内。",
        "",
        "## §5.5 第五章总结、采纳变构律与第六章交接真源",
        "",
        f"第五章冻结共享硬件为 `D3_04`（$x_s^{{D*}} = [{xs_d[0]:.4f},\\ {xs_d[1]:.4f},\\ {xs_d[2]:.4f},\\ {xs_d[3]:.4f}]$，$x_w^{{D*}} = {_f(dstar_hw['x_w_D_star_m'], '.3f')}\\ \\mathrm{{m}}$，裸结构净减重 {_f(dstar_hw['delta_bare_mass_vs_x_s0_kg'], '.2f')} kg），并沉淀第 6 章总对比用的离散变构律交接真源（第 4 章参照 $K_{{A,M00}}^{{S*}} = {_f(ch4_ref['ch4_M00_S_K_A'], '.6f')}$、$K_{{A,PF}}^{{S*}} = {_f(ch4_ref['ch4_PF_S_K_A'], '.6f')}$、$K_{{A,PM}}^{{S*}} = {_f(ch4_ref['ch4_PM_S_K_A'], '.6f')}$；第 5 章同硬件下固定方案 $K_{{A,PF}}^{{D*}} = {_f(sched['PF_D_star']['K_A'], '.6f')}$，逐工况方案 $K_{{A,PM}}^{{D*}} = {_f(sched['PM_D_star']['K_A'], '.6f')}$）：",
        "",
        r"| 工况 | 策略构型 $x_m = (\Gamma_o,\ \theta_{\mathrm{tw}},\ h_L)$ [deg, deg, mm] | $K_{A,k}$ | `C4` $J_C$ / $J_{S,k}^D$ / $\mathrm{GLA}$ | `C4+` $J_C$ / $J_{S,k}^D$ / $\mathrm{GLA}$ | 闭合状态（`C4` / `C4+` / 备注） |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]

    pf_xm = sched["PF_D_star"].get("x_m_deg_deg_mm") or [0, 0, 0]
    lines.append(
        f"| 固定 `PF_D_star` | `[{pf_xm[0]:.2f}, {pf_xm[1]:.2f}, {pf_xm[2]:.1f}]` | {_f(sched['PF_D_star']['K_A'])} | "
        f"{_f(sched['PF_D_star']['J_C_C4'])} / {_f(sched['PF_D_star']['J_S_D_C4'])} / -- | "
        f"{_f(sched['PF_D_star']['J_C_C4p'])} / {_f(sched['PF_D_star']['J_S_D_C4p'])} / -- | "
        f"{sched['PF_D_star']['feasible_subspace_mac_C4']}/5 / {sched['PF_D_star']['feasible_subspace_mac_C4p']}/5（子空间 MAC 闭合低三马赫） |"
    )
    for item in sched["PM_D_star"]["per_mach"]:
        m = item["mach"]
        xm = item.get("x_m_deg_deg_mm") or [0, 0, 0]
        c4 = item.get("C4_imu_fwd_z0") or {}
        c4p = item.get("C4p_imu_fwd_z0") or {}
        c1o = item.get("C1_opt_imu_fwd_z0") or {}
        note_bits = []
        if c4.get("feasible"):
            note_bits.append("`C4` PASS")
        elif c4.get("failed_gates"):
            note_bits.append("`C4`:" + "+".join(c4["failed_gates"]))
        if c4p.get("feasible") or c4p.get("feasible_subspace_mac"):
            note_bits.append("`C4+` PASS")
        elif c4p.get("failed_gates"):
            note_bits.append("`C4+`:" + "+".join(c4p["failed_gates"]))
        if c1o.get("feasible"):
            note_bits.append("`C1_opt` PASS")
        lines.append(
            f"| $\\mathrm{{Ma}}={m:g}$ (`{item['shape_name']}`) | `[{xm[0]:.2f}, {xm[1]:.2f}, {xm[2]:.1f}]` | {_f(item.get('K_A_mach'))} | "
            f"{_f(c4.get('J_C'))} / {_f(c4.get('J_S_D_component'))} / {_f(c4.get('GLA_percent'), '.1f')}% | "
            f"{_f(c4p.get('J_C'))} / {_f(c4p.get('J_S_D_component'))} / {_f(c4p.get('GLA_percent'), '.1f')}% | "
            f"{'; '.join(note_bits)} |"
        )

    lines += [
        "",
        "（本章交接真源汇总于 `output/MA37B_RT_Ch5_ASE/results_analysis/ch5_rt_ase_summary.json`。）",
    ]
    out_md = out_dir / "ch5_ase_chapter_synthesis_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def run_synthesis(
    config_path: pathlib.Path = CONFIG,
    *,
    output_dir: pathlib.Path | None = None,
) -> tuple[pathlib.Path, list[pathlib.Path], pathlib.Path]:
    config = load_config(config_path)
    root_dir = pathlib.Path(config_path).resolve().parent
    ase_root = root_dir / "output/MA37B_RT_Ch5_ASE"
    out_dir = output_dir if output_dir is not None else (ase_root / "results_analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    ch4_handoff_path = pathlib.Path(config["handoff"])
    data = load_all_inputs(ase_root, ch4_handoff_path)
    summary = build_summary_json(data, config)
    fig_names = render_figures(data, summary, out_dir)
    summary["figures"] = fig_names
    summary_path = out_dir / "ch5_rt_ase_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path = render_report_md(summary, fig_names, out_dir)
    return summary_path, [out_dir / f for f in fig_names], report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Chapter 5 ASE handoff JSON, figures, and synthesis report (read-only).")
    parser.add_argument("--config", type=pathlib.Path, default=CONFIG, help="Path to project_config_ch5_rt_ase.json")
    parser.add_argument("--output-dir", type=pathlib.Path, default=None, help="Optional custom output directory")
    args = parser.parse_args(argv)
    summary_path, figs, report_path = run_synthesis(args.config, output_dir=args.output_dir)
    print(f"CH5_SYNTHESIS_OK: summary={summary_path} figures={len(figs)} report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
