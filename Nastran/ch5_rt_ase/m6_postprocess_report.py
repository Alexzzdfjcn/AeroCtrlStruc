"""Postprocess and plot m6_symmetric_c5_closing 10-case × 4-controller × 2-damping results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.io import loadmat

ROOT = Path(r"E:\Project\PanxDissertation\AeroCtrlStruc")
M6_DIR = ROOT / "output/MA37B_RT_Ch5_ASE/m6_symmetric_c5_closing"
RA = M6_DIR / "results_analysis"
TH_DIR = RA / "time_histories"

CASE_ORDER = [
    ("PF_D_star", 0.6),
    ("PF_D_star", 1.4),
    ("PF_D_star", 4.0),
    ("PF_D_star", 8.0),
    ("PF_D_star", 12.0),
    ("PM_D_star_Ma0p6", 0.6),
    ("PM_D_star_Ma1p4", 1.4),
    ("PM_D_star_Ma4p0", 4.0),
    ("PM_D_star_Ma8p0", 8.0),
    ("PM_D_star_Ma12p0", 12.0),
]
CONTROLLERS = ["C4", "C4p", "C5a", "C5b"]
ZETAS = [0.0, 0.01]


def _setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.size"] = 9.5


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_case(shape: str, mach: float) -> str:
    prefix = "PF" if shape == "PF_D_star" else "PM"
    mstr = f"{mach:g}"
    return f"{prefix}-Ma{mstr}"


def _sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    ci = CASE_ORDER.index((row["shape"], float(row["mach"]))) if (row["shape"], float(row["mach"])) in CASE_ORDER else 99
    zi = 0 if abs(float(row["zeta_s"])) < 1e-9 else 1
    li = CONTROLLERS.index(row["label"]) if row["label"] in CONTROLLERS else 99
    return (ci, zi, li)


def collect_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p1 = _load_json(RA / "phase1_hypersonic_calibrated_eval.json")
    rows.extend(p1["rows"])
    for p2_file in sorted(RA.glob("phase2_*.json")):
        rows.extend(_load_json(p2_file)["rows"])
    rows.sort(key=_sort_key)
    return rows


def write_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    fields = [
        "shape", "mach", "command_shape", "E_GPa", "zeta_s", "label", "pass", "r1_pass",
        "sigma_max", "L_peak_el_dB", "min_GM_dB", "min_PM_deg",
        "min_closed_zeta", "min_open_mac", "min_closed_mac",
        "qF_over_qnom", "qF_open_over_qnom", "J_C",
        "pitch_t90_s", "roll_t90_s", "pitch_os_pct", "roll_os_pct",
        "pitch_beta_peak_deg", "roll_beta_peak_deg",
        "pitch_dr_peak_deg", "roll_dr_peak_deg", "roll_undershoot_deg",
        "roll_hold_error_pct", "roll_end_error_pct", "stress_ratio",
        "btt_tip_peak_m", "btt_wrbm_peak_Nm",
        "gust_tip_rms_m", "gust_wrbm_rms_Nm", "gust_tip_peak_m", "gust_wrbm_peak_Nm",
        "quality_violation", "failed_gates", "elapsed_s",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            out = {k: r.get(k) for k in fields}
            out["failed_gates"] = ";".join(r.get("failed_gates") or [])
            writer.writerow(out)


def plot_symmetry_and_coupling(sym_gate: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    shapes = ["PM_D_star_Ma0p6", "PM_D_star_Ma1p4", "PM_D_star_Ma4p0", "PM_D_star_Ma8p0", "PM_D_star_Ma12p0", "PF_D_star"]
    labels = ["PM-0.6", "PM-1.4", "PM-4", "PM-8", "PM-12", "PF"]
    # Historical asymmetric reference from m4_morph_coopt/*/results_analysis/modal_basis.mat
    asym_f1 = [5.8914, 5.8943, 5.8940, 5.8927, 5.8924, 5.8925]
    sym_f1 = [sym_gate["shapes"][s]["frequencies_Hz"][0] for s in shapes]
    sym_rho = [sym_gate["shapes"][s]["min_abs_mirror_corr"] for s in shapes]

    # Pitch-step rudder peak (deg) after symmetrization (best passing or C5a/C4p at z=0)
    dr_sym = []
    for s in shapes:
        m = 0.6 if s == "PF_D_star" else float(s.split("Ma")[1].replace("p", "."))
        sub = [r for r in rows if r["shape"] == s and abs(float(r["mach"]) - (12.0 if s == "PF_D_star" else m)) < 1e-6 and abs(float(r["zeta_s"])) < 1e-9 and r["label"] == "C5a"]
        if not sub:
            sub = [r for r in rows if r["shape"] == s and abs(float(r["zeta_s"])) < 1e-9]
        dr_sym.append(float(sub[0]["pitch_dr_peak_deg"]) if sub and sub[0].get("pitch_dr_peak_deg") is not None else np.nan)

    x = np.arange(len(shapes))
    w = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))

    axes[0].bar(x - w / 2, asym_f1, w, color="#9e9e9e", label="非对称原网格（参考）")
    axes[0].bar(x + w / 2, sym_f1, w, color="#1f77b4", label="对称化网格（m6）")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("一阶弹性频率 $f_1$ (Hz)")
    axes[0].set_title("(a) 一阶模态频率抬升")
    axes[0].set_ylim(0, 14.0)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8.5)
    for i, v in enumerate(sym_f1):
        axes[0].text(i + w / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    axes[1].bar(x, sym_rho, 0.52, color="#2ca02c")
    axes[1].axhline(0.95, color="#d62728", linestyle="--", linewidth=1.2, label="对称门限 0.95")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(r"最小镜像相关性 $\min|\rho|$")
    axes[1].set_title("(b) 模态纯度（全部 6S/6A/0MIXED）")
    axes[1].set_ylim(0.94, 1.005)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(frameon=False, fontsize=8.5)
    for i, v in enumerate(sym_rho):
        axes[1].text(i, v + 0.001, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=0)

    axes[2].bar(x, dr_sym, 0.52, color="#ff7f0e", label="对称化 m6（C5a, $\\zeta_s=0$）")
    axes[2].axhspan(0.28, 0.81, color="#9e9e9e", alpha=0.22, label="非对称高马赫串扰带 (0.28°–0.81°)")
    axes[2].axhline(0.10, color="#d62728", linestyle="--", linewidth=1.2, label="解耦门限 0.10°")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel(r"俯仰阶跃方向舵峰值 $|\delta_r|_{\mathrm{pitch}}$ (deg)")
    axes[2].set_title("(c) 俯仰-航向虚假串扰抑制")
    axes[2].set_yscale("log")
    axes[2].set_ylim(5e-4, 2.0)
    axes[2].grid(axis="y", alpha=0.3, which="both")
    axes[2].legend(frameon=False, fontsize=7.8, loc="lower right")
    for i, v in enumerate(dr_sym):
        if np.isfinite(v) and v > 0:
            axes[2].text(i, v * 1.25, f"{v:.3f}°", ha="center", va="bottom", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(RA / "fig_m6_symmetry_modal_and_coupling.png", bbox_inches="tight")
    plt.close(fig)


def plot_controller_comparison(rows: list[dict[str, Any]]) -> None:
    row_map = {(r["shape"], float(r["mach"]), float(r["zeta_s"]), r["label"]): r for r in rows}
    y_labels = [_fmt_case(s, m) for s, m in CASE_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel (a): Pass matrix across (C4, C4p, C5a, C5b) × (zeta=0, 0.01)
    cols = [(lbl, z) for z in ZETAS for lbl in CONTROLLERS]
    mat = np.zeros((len(CASE_ORDER), len(cols)))
    for i, (s, m) in enumerate(CASE_ORDER):
        for j, (lbl, z) in enumerate(cols):
            r = row_map.get((s, m, z, lbl))
            if r is None:
                mat[i, j] = -1
            elif r["pass"]:
                mat[i, j] = 1
            else:
                mat[i, j] = 0
    cmap = matplotlib.colors.ListedColormap(["#e0e0e0", "#f4a6a6", "#7fd18b"])
    norm = matplotlib.colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)
    axes[0].imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    for i, (s, m) in enumerate(CASE_ORDER):
        for j, (lbl, z) in enumerate(cols):
            r = row_map.get((s, m, z, lbl))
            txt = "—" if r is None else ("PASS" if r["pass"] else "FAIL")
            axes[0].text(j, i, txt, ha="center", va="center", fontsize=7.0,
                         color="#1b5e20" if mat[i, j] == 1 else "#8b0000")
    axes[0].axvline(3.5, color="#333333", linewidth=1.6)
    axes[0].set_xticks(range(len(cols)))
    axes[0].set_xticklabels([f"{lbl}\n$\\zeta_s$={int(z*100)}%" for lbl, z in cols], fontsize=7.6)
    axes[0].set_yticks(range(len(CASE_ORDER)))
    axes[0].set_yticklabels(y_labels, fontsize=8.5)
    axes[0].set_title("(a) 10算例 × 4控制器 × 双阻尼通过矩阵")
    p_ok = mpatches.Patch(color="#7fd18b", label="全门禁通过")
    p_no = mpatches.Patch(color="#f4a6a6", label="未通过")
    axes[0].legend(handles=[p_ok, p_no], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8.0)

    # Panel (b): L_peak_el_dB at zeta_s = 0
    y = np.arange(len(CASE_ORDER))
    colors = {"C4": "#7f7f7f", "C4p": "#1f77b4", "C5a": "#2ca02c", "C5b": "#ff7f0e"}
    markers = {"C4": "o", "C4p": "s", "C5a": "D", "C5b": "^"}
    for lbl in CONTROLLERS:
        vals = []
        for s, m in CASE_ORDER:
            r = row_map.get((s, m, 0.0, lbl))
            v = r.get("L_peak_el_dB") if r else None
            vals.append(np.clip(float(v), -30.0, 15.0) if v is not None else np.nan)
        axes[1].scatter(vals, y, color=colors[lbl], marker=markers[lbl], s=36, label=lbl, zorder=3)
    axes[1].axvline(-6.0, color="#d62728", linestyle="--", linewidth=1.2, label="门限 -6 dB")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(y_labels, fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlabel(r"$L_{\mathrm{peak,el}}$ (dB, $\zeta_s=0$)")
    axes[1].set_title("(b) 零阻尼弹性回路峰值")
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False, fontsize=7.6, loc="lower left")

    # Panel (c): J_C of C5a vs C4p (zeta_s = 0 and 1%)
    for lbl, z, mk, col in [("C4p", 0.01, "s", "#1f77b4"), ("C5a", 0.0, "D", "#2ca02c"), ("C5a", 0.01, "o", "#00695c")]:
        vals = []
        for s, m in CASE_ORDER:
            r = row_map.get((s, m, z, lbl))
            jc = r.get("J_C") if r else None
            vals.append(float(jc) if (jc is not None and r.get("pass")) else np.nan)
        axes[2].scatter(vals, y, color=col, marker=mk, s=42, label=f"{lbl} ($\\zeta_s$={int(z*100)}%)", zorder=3)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(y_labels, fontsize=8.2)
    axes[2].invert_yaxis()
    axes[2].set_xlabel(r"控制品质指标 $J_C$（仅通过点）")
    axes[2].set_title("(c) 通过构型品质指标对比")
    axes[2].grid(alpha=0.3)
    axes[2].legend(frameon=False, fontsize=7.6, loc="lower right")

    fig.tight_layout()
    fig.savefig(RA / "fig_m6_controller_comparison_10cases.png", bbox_inches="tight")
    plt.close(fig)


def _cmd_profile(t: np.ndarray, amp: float, is_step: bool) -> np.ndarray:
    if is_step:
        return amp * (t >= 1.0 - 1e-12).astype(float)
    p = np.array([1.0, 1.5, 10.5 if t[-1] >= 18.0 else 8.0, 11.0 if t[-1] >= 18.0 else 8.5, t[-1]])
    c = np.zeros_like(t)
    rise = (t >= p[0]) & (t < p[1])
    hold = (t >= p[1]) & (t <= p[2])
    fall = (t > p[2]) & (t < p[3])
    c[rise] = 0.5 * (1.0 - np.cos(np.pi * (t[rise] - p[0]) / (p[1] - p[0])))
    c[hold] = 1.0
    c[fall] = 0.5 * (1.0 + np.cos(np.pi * (t[fall] - p[2]) / (p[3] - p[2])))
    return amp * c


def _pick_case_row(rows: list[dict[str, Any]], shape: str, mach: float, zeta_target: float) -> dict[str, Any] | None:
    sub = [
        r for r in rows
        if r["shape"] == shape and abs(float(r["mach"]) - mach) < 1e-6 and abs(float(r["zeta_s"]) - zeta_target) < 1e-9
    ]
    if not sub:
        return None
    c5a_pass = [r for r in sub if r["label"] == "C5a" and r.get("pass")]
    if c5a_pass:
        return c5a_pass[0]
    any_pass = [r for r in sub if r.get("pass") and r.get("J_C") is not None]
    if any_pass:
        return min(any_pass, key=lambda r: float(r["J_C"]))
    c5a_any = [r for r in sub if r["label"] == "C5a"]
    return c5a_any[0] if c5a_any else sub[0]


def _th_path(shape: str, mach: float, zeta_target: float, label: str) -> Path | None:
    mtag = f"{mach:.1f}".replace(".", "p")
    ztag = f"{int(round(zeta_target * 100)):02d}"
    matches = sorted(TH_DIR.glob(f"th_{shape}_Ma{mtag}_red*_z{ztag}_{label}.mat"))
    return matches[0] if matches else None


def plot_5mach_step_responses(rows: list[dict[str, Any]], zeta_target: float, out_png: Path) -> None:
    machs = [0.6, 1.4, 4.0, 8.0, 12.0]
    pm_shapes = {
        0.6: "PM_D_star_Ma0p6",
        1.4: "PM_D_star_Ma1p4",
        4.0: "PM_D_star_Ma4p0",
        8.0: "PM_D_star_Ma8p0",
        12.0: "PM_D_star_Ma12p0",
    }
    z_pct = int(round(zeta_target * 100))
    fig, axes = plt.subplots(5, 3, figsize=(15.4, 17.2), sharex="row")
    for ri, mach in enumerate(machs):
        pair = [("PM", pm_shapes[mach], "-", "#1f77b4", "#2ca02c"), ("PF", "PF_D_star", "-.", "#d62728", "#ff7f0e")]
        cmd_drawn_p = False
        cmd_drawn_r = False
        notes_p: list[str] = []
        notes_r: list[str] = []
        notes_d: list[str] = []
        p_vals: list[float] = [0.0, 2.0]
        r_vals: list[float] = [0.0, 5.0]
        d_vals: list[float] = [0.0]
        for tag, sh, ls_base, col_p, col_r in pair:
            rec = _pick_case_row(rows, sh, mach, zeta_target)
            if rec is None:
                continue
            mat_path = _th_path(sh, mach, zeta_target, rec["label"])
            if mat_path is None:
                continue
            d = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
            cshape = str(np.asarray(d["command_shape"]).item()) if "command_shape" in d else str(rec.get("command_shape", "step"))
            is_step = (cshape == "step")
            tp = np.asarray(d["btt_pitch_t"], dtype=float)
            xp = np.rad2deg(np.asarray(d["btt_pitch_x"], dtype=float))
            tr = np.asarray(d["btt_roll_t"], dtype=float)
            xr = np.rad2deg(np.asarray(d["btt_roll_x"], dtype=float))
            passed = bool(rec.get("pass"))
            ls = ls_base if passed else ":"
            suf = "" if passed else "(未过)"
            lbl = f"{tag}-{rec['label']}{suf}"

            if not cmd_drawn_p:
                axes[ri, 0].plot(tp, _cmd_profile(tp, 2.0, is_step), "k--", linewidth=1.1, label="指令 $+2^\\circ$")
                cmd_drawn_p = True
            axes[ri, 0].plot(tp, xp[0], linestyle=ls, color=col_p if tag == "PM" else "#ff7f0e", linewidth=1.6, label=lbl)
            p_vals.extend([float(np.min(xp[0])), float(np.max(xp[0]))])
            t90p = rec.get("pitch_t90_s")
            if t90p is not None and np.isfinite(float(t90p)):
                notes_p.append(f"{tag}: $t_{{90}}$={float(t90p):.2f}s")

            if not cmd_drawn_r:
                axes[ri, 1].plot(tr, _cmd_profile(tr, 5.0, is_step), "k--", linewidth=1.1, label="指令 $+5^\\circ$")
                cmd_drawn_r = True
            axes[ri, 1].plot(tr, xr[5], linestyle=ls, color=col_r if tag == "PM" else "#9467bd", linewidth=1.6, label=f"{lbl} $\\Delta\\phi$")
            axes[ri, 1].plot(tr, xr[1], linestyle=ls, color="#7f7f7f" if tag == "PM" else "#8c564b", linewidth=1.0, alpha=0.85, label=f"{tag} $\\beta$")
            r_vals.extend([float(np.min(xr[5])), float(np.max(xr[5])), float(np.min(xr[1])), float(np.max(xr[1]))])
            t90r = rec.get("roll_t90_s")
            bpk = float(np.max(np.abs(xr[1])))
            if t90r is not None and np.isfinite(float(t90r)):
                notes_r.append(f"{tag}: $t_{{90}}$={float(t90r):.2f}s, $|\\beta|_{{\\max}}$={bpk:.2f}°")

            if "btt_pitch_delta_deg" in d and "btt_roll_delta_deg" in d and "trim_deg" in d:
                trim_deg = np.asarray(d["trim_deg"], dtype=float).ravel()
                dp = np.asarray(d["btt_pitch_delta_deg"], dtype=float)
                dr = np.asarray(d["btt_roll_delta_deg"], dtype=float)
                dde = dp[0] - trim_deg[0]
                dda = dr[1] - trim_deg[1]
                ddr = dr[2] - trim_deg[2]
                ls_d = "-" if (tag == "PM" and passed) else ("--" if tag == "PF" else ":")
                axes[ri, 2].plot(tp, dde, linestyle=ls_d, color="#1f77b4", linewidth=1.35, label=f"{tag} $\\Delta\\delta_e$")
                axes[ri, 2].plot(tr, dda, linestyle=ls_d, color="#ff7f0e", linewidth=1.25, label=f"{tag} $\\Delta\\delta_a$")
                axes[ri, 2].plot(tr, ddr, linestyle=ls_d, color="#2ca02c", linewidth=1.25, label=f"{tag} $\\Delta\\delta_r$")
                for arr in (dde, dda, ddr):
                    d_vals.extend([float(np.min(arr)), float(np.max(arr))])
                notes_d.append(
                    f"{tag}: $\\delta_{{e0}}$={trim_deg[0]:+.1f}°, peak=[{np.max(np.abs(dp[0])):.1f},{np.max(np.abs(dr[1])):.1f},{np.max(np.abs(dr[2])):.1f}]°"
                )
            else:
                notes_d.append(f"{tag}: 缺舵偏时域")

        p_lo, p_hi = min(p_vals), max(p_vals)
        p_span = max(p_hi - p_lo, 2.0)
        axes[ri, 0].set_ylim(p_lo - 0.12 * p_span, p_hi + 0.42 * p_span)
        axes[ri, 0].set_ylabel(f"Ma={mach:g}\n攻角响应 (deg)")
        axes[ri, 0].grid(alpha=0.28)
        axes[ri, 0].legend(frameon=False, fontsize=7.0, loc="lower right", ncol=2)
        if notes_p:
            axes[ri, 0].text(0.02, 0.96, "\n".join(notes_p), transform=axes[ri, 0].transAxes, va="top", fontsize=6.9,
                             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))

        r_lo, r_hi = min(r_vals), max(r_vals)
        r_span = max(r_hi - r_lo, 5.0)
        axes[ri, 1].set_ylim(r_lo - 0.14 * r_span, r_hi + 0.42 * r_span)
        axes[ri, 1].set_ylabel("滚转/侧滑 (deg)")
        axes[ri, 1].grid(alpha=0.28)
        axes[ri, 1].legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(0.99, 0.36), ncol=2)
        if notes_r:
            axes[ri, 1].text(0.02, 0.96, "\n".join(notes_r), transform=axes[ri, 1].transAxes, va="top", fontsize=6.7,
                             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82))

        d_lo, d_hi = min(d_vals), max(d_vals)
        d_span = max(d_hi - d_lo, 4.0)
        axes[ri, 2].set_ylim(d_lo - 0.12 * d_span, d_hi + 0.50 * d_span)
        axes[ri, 2].set_ylabel("舵偏增量 (deg)")
        axes[ri, 2].grid(alpha=0.28)
        if notes_d:
            axes[ri, 2].text(0.02, 0.96, "\n".join(notes_d) + "\n限幅: ±40/±20/±30°",
                             transform=axes[ri, 2].transAxes, va="top", fontsize=6.4,
                             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

        if ri == 0:
            axes[ri, 0].set_title(f"(a) 俯仰单阶跃 $\\Delta\\alpha$ ($\\zeta_s={z_pct}\\%$)")
            axes[ri, 1].set_title(f"(b) 滚转单阶跃 $\\Delta\\phi$ 与侧滑 $\\beta$ ($\\zeta_s={z_pct}\\%$)")
            axes[ri, 2].set_title(f"(c) 三通道舵偏增量 ($\\zeta_s={z_pct}\\%$)")
        if ri == len(machs) - 1:
            for ci in range(3):
                axes[ri, ci].set_xlabel("时间 (s)")

    # Shared figure-level legend for column (c) avoids any overlap with deflection curves.
    col2_handles = [
        plt.Line2D([0], [0], color="#1f77b4", linestyle="-", linewidth=1.5, label=r"PM $\Delta\delta_e$"),
        plt.Line2D([0], [0], color="#ff7f0e", linestyle="-", linewidth=1.5, label=r"PM $\Delta\delta_a$"),
        plt.Line2D([0], [0], color="#2ca02c", linestyle="-", linewidth=1.5, label=r"PM $\Delta\delta_r$"),
        plt.Line2D([0], [0], color="#1f77b4", linestyle="--", linewidth=1.4, label=r"PF $\Delta\delta_e$"),
        plt.Line2D([0], [0], color="#ff7f0e", linestyle="--", linewidth=1.4, label=r"PF $\Delta\delta_a$"),
        plt.Line2D([0], [0], color="#2ca02c", linestyle="--", linewidth=1.4, label=r"PF $\Delta\delta_r$"),
        plt.Line2D([0], [0], color="#555555", linestyle=":", linewidth=1.4, label="未过门限（虚点线）"),
    ]
    fig.legend(handles=col2_handles, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=7, frameon=False, fontsize=8.4)
    fig.suptitle(f"第 5 章 MA37B_RT 理想单阶跃 5 马赫响应对比（PM_D_star vs PF_D_star，ζs={z_pct}%）", fontsize=12.5, y=0.996)
    fig.tight_layout(rect=[0, 0.028, 1, 0.99])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_hypersonic_timehistories() -> None:
    targets = [
        ("PM_D_star_Ma8p0", "8p0", "PM-Ma8 (C5a, $\\zeta_s=0$)"),
        ("PM_D_star_Ma12p0", "12p0", "PM-Ma12 (C5a, $\\zeta_s=0$)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.8))
    for row_i, (sh, mtag, title) in enumerate(targets):
        mat_path = TH_DIR / f"th_{sh}_Ma{mtag}_red50_z00_C5a.mat"
        if not mat_path.is_file():
            continue
        d = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        cshape = str(np.asarray(d["command_shape"]).item()) if "command_shape" in d else "step"
        is_step = (cshape == "step")
        tp = np.asarray(d["btt_pitch_t"], dtype=float)
        xp = np.rad2deg(np.asarray(d["btt_pitch_x"], dtype=float))
        tr = np.asarray(d["btt_roll_t"], dtype=float)
        xr = np.rad2deg(np.asarray(d["btt_roll_x"], dtype=float))
        passed_tag = "PASS" if bool(d["meta"].__dict__.get("pass", True)) else "FAIL"

        axes[row_i, 0].plot(tp, _cmd_profile(tp, 2.0, is_step), "k--", linewidth=1.2, label="指令 $\\Delta\\alpha$")
        axes[row_i, 0].plot(tp, xp[0], color="#1f77b4", linewidth=1.6, label="响应 $\\Delta\\alpha$")
        axes[row_i, 0].set_ylabel("攻角响应 (deg)")
        axes[row_i, 0].set_xlabel("时间 (s)")
        axes[row_i, 0].set_title(f"{title}, {passed_tag} — 俯仰跟踪")
        axes[row_i, 0].grid(alpha=0.3)
        axes[row_i, 0].legend(frameon=False, fontsize=8.0)

        axes[row_i, 1].plot(tr, _cmd_profile(tr, 5.0, is_step), "k--", linewidth=1.2, label="指令 $\\Delta\\phi$")
        axes[row_i, 1].plot(tr, xr[5], color="#2ca02c", linewidth=1.6, label="响应 $\\Delta\\phi$")
        axes[row_i, 1].plot(tr, xr[1], color="#d62728", linewidth=1.2, linestyle="-.", label="侧滑 $\\beta$")
        axes[row_i, 1].set_ylabel("滚转/侧滑 (deg)")
        axes[row_i, 1].set_xlabel("时间 (s)")
        axes[row_i, 1].set_title(f"{title}, {passed_tag} — 滚转跟踪与侧滑抑制")
        axes[row_i, 1].grid(alpha=0.3)
        axes[row_i, 1].legend(frameon=False, fontsize=8.0)

        pact = np.asarray(d["btt_pitch_act_deg"], dtype=float)
        ract = np.asarray(d["btt_roll_act_deg"], dtype=float)
        bars_x = np.arange(3)
        axes[row_i, 2].bar(bars_x - 0.18, pact, 0.34, color="#1f77b4", label="俯仰阶跃")
        axes[row_i, 2].bar(bars_x + 0.18, ract, 0.34, color="#ff7f0e", label="滚转阶跃")
        lims = [40.0, 20.0, 30.0]
        for k, lim in enumerate(lims):
            axes[row_i, 2].plot([k - 0.4, k + 0.4], [lim, lim], "r--", linewidth=1.3)
        axes[row_i, 2].set_xticks(bars_x)
        axes[row_i, 2].set_xticklabels([r"$|\delta_e|$", r"$|\delta_a|$", r"$|\delta_r|$"])
        axes[row_i, 2].set_ylabel("舵面峰值 (deg)")
        axes[row_i, 2].set_title(
            f"舵面峰值与阵风 ($H_g={float(d['gust_gradient_m']):.1f}\\,\\mathrm{{m}}$, "
            f"$w_{{\\mathrm{{tip}}}}={float(d['gust_tip_peak_m'])*1000:.2f}\\,\\mathrm{{mm}}$)"
        )
        axes[row_i, 2].set_ylim(0, 46)
        axes[row_i, 2].grid(axis="y", alpha=0.3)
        axes[row_i, 2].legend(frameon=False, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(RA / "fig_m6_hypersonic_btt_gust_timehistories.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    _setup_font()
    rows = collect_rows()
    cmd_shape = rows[0].get("command_shape", "step") if rows else "step"
    sym_gate = _load_json(RA / "symmetry_gate_summary.json")
    pis_cal = _load_json(RA / "piston_rfa_pk_summary.json")
    uncal = _load_json(RA / "phase1_hypersonic_uncalibrated_eval.json")
    pk_sum = _load_json(RA / "pk_validation_summary.json") if (RA / "pk_validation_summary.json").is_file() else {}

    write_csv(rows, RA / "m6_symmetric_c5_table.csv")
    plot_symmetry_and_coupling(sym_gate, rows)
    plot_controller_comparison(rows)
    plot_hypersonic_timehistories()
    plot_5mach_step_responses(rows, 0.0, RA / "fig_m6_step_response_5mach_z00.png")
    plot_5mach_step_responses(rows, 0.01, RA / "fig_m6_step_response_5mach_z01.png")

    pass_by_ctl = {
        lbl: {
            f"zeta_{int(z*100):02d}": sum(1 for r in rows if r["label"] == lbl and abs(float(r["zeta_s"]) - z) < 1e-9 and r["pass"])
            for z in ZETAS
        }
        for lbl in CONTROLLERS
    }
    any_pass_by_zeta = {
        f"zeta_{int(z*100):02d}": sum(
            1 for s, m in CASE_ORDER
            if any(r["pass"] for r in rows if r["shape"] == s and abs(float(r["mach"]) - m) < 1e-6 and abs(float(r["zeta_s"]) - z) < 1e-9)
        )
        for z in ZETAS
    }
    summary = {
        "schema": "m6_symmetric_c5_summary_v1",
        "command_shape": cmd_shape,
        "total_rows": len(rows),
        "case_count": len(CASE_ORDER),
        "pass_by_controller": pass_by_ctl,
        "any_controller_pass_out_of_10": any_pass_by_zeta,
        "symmetry_gate_status": sym_gate["status"],
        "piston_calibration_summary": pis_cal,
        "low_mid_pk_summary": pk_sum,
        "uncalibrated_hypersonic_pass_count": sum(1 for r in uncal["rows"] if r["pass"]),
        "calibrated_hypersonic_pass_count": sum(1 for r in rows if float(r["mach"]) >= 8.0 and r["pass"]),
        "rows": rows,
    }
    (RA / "m6_symmetric_c5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "command_shape": cmd_shape,
        "total_rows": len(rows),
        "pass_by_controller": pass_by_ctl,
        "any_controller_pass_out_of_10": any_pass_by_zeta,
        "uncal_hyp_pass": summary["uncalibrated_hypersonic_pass_count"],
        "cal_hyp_pass": summary["calibrated_hypersonic_pass_count"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
