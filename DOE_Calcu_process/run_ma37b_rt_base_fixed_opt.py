"""新版12区三通道固定构型优化：只读核验、论文图与交接材料。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
SOURCE = PROJECT.parent / "ModelDesign/Aerodynamic_calculation"
DEFAULT_RESULTS = PROJECT / "output/MA37B_RT_Base_fixed_4d_optimization"
MACHS = (.6, 1.4, 4., 8., 12.)
HEIGHTS = (5., 13., 29., 44., 52.)
LOADS = (1., 1., 1., .89, .75)
COEFFICIENTS = ("CX0 CZ0 Cm0 CX_alpha CZ_alpha Cm_alpha CY_beta Cl_beta Cn_beta "
                "CX_delta_e CZ_delta_e Cm_delta_e CY_delta_a Cl_delta_a Cn_delta_a "
                "CX_dr CY_dr CZ_dr Cl_dr Cm_dr Cn_dr").split()
TRAIN = {0, 26, 40, 19, 23, 27, 41, 52, 55, 56, 58, 60}
HOLDOUT = {32, 44, 22, 36}
FIGURES = ["fig_rt_base_multifidelity_validation.png", "fig_rt_base_4d_pareto_and_xns.png",
           "fig_rt_base_geometry_comparison.png", "fig_rt_base_pitch_responses.png",
           "fig_rt_base_roll_3ch_responses.png"]
PALETTE = ("#2c6685", "#c97948", "#777777")
# Previous delivered 15 s controllers, read before this control-only revision.
PREVIOUS_HIGH_MACH = {
    8.: dict(t90=3.662, J_phi=.467372648153317, overshoot=7.85785917769419, hold=102.409279759492, end_deg=-.114204290589156),
    12.: dict(t90=4.300, J_phi=.507684001669730, overshoot=6.26052789577773, hold=105.481226450212, end_deg=-.272846788213628),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def audit_inputs(source=SOURCE):
    """核对全部480状态、80系数行及其逐构型参考口径，不写入来源。"""
    from Nastran.wide_mach_atmosphere import atmosphere

    source = Path(source)
    root = source / "MA37B_RT_DOE_Base_61/results_analysis"
    low = pd.read_csv(root / "rt_base_61_cbaero_model_coefficients.csv", encoding="utf-8-sig", float_precision="round_trip")
    mass = pd.read_csv(root / "structure_mass_properties.csv", encoding="utf-8-sig", float_precision="round_trip")
    high_root = source / "MA37B_RT_Base_Fluent_5Mach_6states"
    high = pd.read_csv(high_root / "results_analysis/MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv", encoding="utf-8-sig", float_precision="round_trip")
    manifest = read_json(high_root / "cases_manifest.json")
    cases = manifest["cases"]
    require((len(low), len(mass), len(high), len(cases)) == (305, 61, 80, 480), "输入计数不符合305/61/80/480")
    require(manifest["coefficient_frame"] == "FRD" and manifest["mesh_unit"] == "mm", "manifest单位/轴系不符")
    require(not low.duplicated(["shape_id", "mach"]).any() and not high.duplicated(["geometry_id", "mach"]).any(), "重复构型/工况键")
    require(set(mass.shape_id) == set(range(61)), "结构构型编号不完整")
    require(high.complete_six_states.astype(str).str.lower().eq("true").all(), "存在不完整六状态")
    states = {"REF", "ALPHA_p5", "BETA_p5", "DE_p15", "DA_p10", "DR_p15"}
    require(all(high[s + "_status"].eq("MONITOR_CONVERGED").all() for s in states), "状态未全部收敛")
    require(np.isfinite(low[COEFFICIENTS].to_numpy()).all(), "低保真系数非有限")
    high_names = [n if n.endswith("0") else n + "_per_rad" for n in COEFFICIENTS]
    require(np.isfinite(high[high_names].to_numpy()).all(), "高保真系数非有限")
    low_lookup = low.set_index(["shape_id", "mach"])
    mass_lookup = mass.set_index("shape_id")
    max_atmosphere_error = 0.
    for mach, height, nz in zip(MACHS, HEIGHTS, LOADS):
        h = high[high.mach.eq(mach)]
        require(set(h.loc[h.sample_use.eq("拟合"), "geometry_id"]) == TRAIN, "训练划分变化")
        require(set(h.loc[h.sample_use.eq("独立验证"), "geometry_id"]) == HOLDOUT, "留出划分变化")
        l = low[low.mach.eq(mach)]
        require(set(l.shape_id) == set(range(61)), "低保真工况不完整")
        require(l.height_km.eq(height).all() and l.load_factor.eq(nz).all(), "高度或载荷因子不符")
        atm = atmosphere(height * 1000)
        q = .5 * atm["density_kg_m3"] * (mach * atm["speed_of_sound_m_s"])**2
        max_atmosphere_error = max(max_atmosphere_error, float(np.max(abs(l.q_pa / q - 1))))
    require(max_atmosphere_error < 1e-12, "US1976动压不一致")
    require(len({(c['geometry_id'], c['mach'], c['state']) for c in cases}) == 480, "manifest重复状态")
    for c in cases:
        l = low_lookup.loc[c["geometry_id"], c["mach"]]
        h = high[(high.geometry_id == c["geometry_id"]) & (high.mach == c["mach"])].iloc[0]
        s = mass_lookup.loc[c["geometry_id"]]
        for a, b in [("lhead_mm", "Lhead"), ("hbody_mm", "Hbody"), ("wbody_mm", "Wbody"),
                     ("alpha_ref_deg", "alpha_ref_deg"), ("mass_kg", "total_mass_kg"), ("load_factor", "load_factor")]:
            require(float(c[a]) == float(l[b]) == float(h[a]), f"{c['case_id']} {a}不一致")
        for a, b in [("sref_m2", "sref"), ("cref_m", "cref"), ("bref_m", "bref"), ("q_pa", "q_pa")]:
            require(float(c[a]) == float(l[b]), f"{c['case_id']} {a}不一致")
        for field in ("bare_mass_kg", "total_mass_kg", "nonstructural_mass_kg"):
            require(float(c[field]) == float(l[field]) == float(s[field]), f"质量字段{field}不一致")
        origin = [float(s[n]) for n in ("cg_x_m", "cg_y_m", "cg_z_m")]
        require(c["moment_origin_basic_m"] == origin, "矩心不一致")
        state_values = {"REF": (0, 0, 0, 0, 0), "ALPHA_p5": (5, 0, 0, 0, 0), "BETA_p5": (0, 5, 0, 0, 0),
                        "DE_p15": (0, 0, 15, 0, 0), "DA_p10": (0, 0, 0, 10, 0), "DR_p15": (0, 0, 0, 0, 15)}
        actual = tuple(c[n] for n in ("delta_alpha_deg", "beta_deg", "delta_e_deg", "delta_a_deg", "delta_r_deg"))
        require(actual == state_values[c["state"]], "六状态偏量不一致")
        require(c["alpha_deg"] == c["alpha_ref_deg"] + c["delta_alpha_deg"], "状态攻角不一致")
    return dict(low_rows=305, mass_rows=61, fluent_rows=80, converged_states=480,
                training_ids=sorted(TRAIN), holdout_ids=sorted(HOLDOUT),
                max_abs_cg_y_m=float(mass.cg_y_m.abs().max()), max_atmosphere_relative_error=max_atmosphere_error)


def lint_vnote(text):
    """检查代码块以外的公式定界符、Unicode数学符号及表格竖线。"""
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    require(not re.search(r"\\[()\[\]]", prose), "发现VNote不支持的公式定界符")
    require(not re.search(r"[α-ωΑ-Ω≤≥≡∈²³δΔ×]", prose), "发现裸Unicode数学符号")
    blocks = re.sub(r"\$\$.*?\$\$", "", prose, flags=re.S)
    require(blocks.count("$") % 2 == 0, "行内公式定界符未配对")
    for expression in re.findall(r"(?<!\$)\$(?!\$)(.*?)\$(?!\$)", blocks):
        require(expression == expression.strip() and bool(expression), "公式首尾存在空白")
        require("|" not in expression, "公式使用裸竖线")
    for line in prose.splitlines():
        if "$$" in line:
            require(line.strip() == "$$", "独立公式定界符须独占一行")
    return dict(status="PASSED")


def layout_qa(fig):
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import layout_qa_figure

    result = layout_qa_figure(fig, check_axes_overlaps=True)
    labels = []
    for ax in fig.axes:
        require(not ax.get_title(loc="center") and not ax.get_title(loc="right"), "子图标题必须统一左对齐")
        title = ax.get_title(loc="left")
        if title:
            match = re.match(r"\$\\mathbf\{\(([a-z])\)\}\$", title)
            require(match is not None, "子图标题必须采用加粗括号编号")
            labels.append(match.group(1))
    for item in fig.texts:
        match = re.match(r"\$\\mathbf\{\(([a-z])\)\}\$", item.get_text())
        if match:
            labels.append(match.group(1))
    require(sorted(labels) == list("abcdefghijklmnopqrstuvwxyz"[:len(labels)]), "子图编号重复或不连续")
    result["panel_labels"] = sorted(labels)
    return result


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    from PIL import Image

    fig.set_dpi(300)
    qa = layout_qa(fig)
    fig.savefig(path, dpi=300, facecolor="white")
    with Image.open(path) as im:
        dpi = im.info["dpi"]
        # PNG pHYs stores integer pixels/metre; 11811 px/m is nearest to 300 DPI.
        require(all(abs(d - 300) < .001 for d in dpi), f"DPI不是300: {dpi}")
        qa.update(dpi_target=300, dpi_metadata=list(dpi), pixels=list(im.size))
    plt.close(fig)
    return qa


def load_results(root):
    root = Path(root)
    summary = read_json(root / "results_analysis/matlab_summary.json")
    require(summary["status"] == "COMPLETED", "尚无全条件可行的推荐站位，不能生成采用交接文件")
    require(not summary.get("smoke_mode", False), "冒烟结果不能作为正式采用结果")
    require(summary["solver_calls"] == 0, "外部求解调用计数不为零")
    folders = ("stage1_multifidelity", "stage2_4d_kriging", "stage3_r1_3ch_selection")
    files = (("holdout_comparison", "predictions_and_residuals", "corrected_all_geometries", "condition_summary"),
             ("kriging_accuracy", "loo_end_to_end", "all_search_evaluations", "pareto_front", "static_representatives"),
             ("representative_closed_loop", "all_closed_loop", "xns_scan", "selected_closed_loop", "selected_trajectories"))
    data = {name: pd.read_csv(root / folder / (name + ".csv")) for folder, names in zip(folders, files) for name in names}
    require(len(data["corrected_all_geometries"]) == 305 and len(data["holdout_comparison"]) == 105, "融合输出计数不符")
    require(np.isfinite(data["corrected_all_geometries"][COEFFICIENTS]).all().all(), "融合系数非有限")
    require(len(data["kriging_accuracy"]) == 117, "UK模型数不是117")
    counts = data["all_search_evaluations"].groupby(["method", "seed"]).size()
    require(len(counts) == 10 and counts.eq(4000).all(), "搜索预算不是10组各4000评次")
    selected = data["selected_closed_loop"]
    adopted = selected[selected.strategy.eq("Adopted_RT_Knee")]
    require(len(adopted) == 5 and adopted.r1_pass.all(), "推荐方案未全部通过三通道R1")
    for _, r in adopted.iterrows():
        require(r.pitch_t90_s <= 3 and r.pitch_overshoot_pct <= 15 and r.pitch_hold_error_pct <= 5
                and r.roll_hold_error_pct <= 3 and r.roll_end_error_pct <= 3 and r.roll_overshoot_pct <= 10,
                "飞行品质硬约束失败：滚转8s保持与15s归零均须收敛")
        if r.Mach == 12:
            require(r.roll_t90_s <= 4 and r.roll_overshoot_pct <= 2 and r.roll_hold_error_pct <= 1.5
                    and abs(r.roll_end_value_deg) <= .08 and r.roll_beta_peak_deg <= 1.2
                    and r.roll_undershoot_deg < .0005, "Ma12滚转专项验收失败")
        require(r.no_saturation and r.sigma_max < 0 and r.static_feasible and r.trim_sample_covered, "推荐硬约束失败")
        require(r.roll_beta_peak_deg <= (.99 if r.Mach == .6 else 1.5), "BTT滚转侧滑峰值超限")
        require(max(r.pitch_dr_peak_deg, r.pitch_da_peak_deg, r.pitch_beta_peak_deg, r.pitch_phi_peak_deg) < .1,
                "纯俯仰试验存在过大横航向响应")
        weights = np.log10([r[f"weight_{i}"] for i in range(1, 9)])
        require(np.all(weights >= [-2, -2, -2, 0, -2, -2, -3, -2]) and np.all(weights <= [3, 4, 2, 4, 4, 2, 3, 3]),
                "控制权重越过固定搜索边界")
        require(min(r.GM_e_dB, r.GM_a_dB, r.GM_r_dB) >= 6 and min(r.PM_e_deg, r.PM_a_deg, r.PM_r_deg) >= 45, "稳定裕度失败")
        k = MACHS.index(r.Mach)
        require(abs(r.trim_elevator_deg) <= 15 and r.SM >= (-.15, .02, .02, .02, 0)[k]
                and r.LD_ratio >= .95 and r.Cn_beta_dynamic > 1e-10 and r.detLN > 1e-10
                and (r.Mach > 1.4 or r.LCDP > 1e-10), "静态指标独立核验失败")
        require(r.elevator_peak_deg <= 40 and r.aileron_peak_deg <= 20 and r.rudder_peak_deg <= 30
                and max(r.elevator_rate_peak_deg_s, r.aileron_rate_peak_deg_s, r.rudder_rate_peak_deg_s) <= 60, "舵偏或舵速硬约束失败")
    residual = data["predictions_and_residuals"]
    for _, r in data["holdout_comparison"].iterrows():
        hold = residual[(residual.Mach == r.Mach) & (residual.coefficient == r.coefficient) & residual.sample_use.eq("独立验证")]
        require(set(hold.geometry_id) == HOLDOUT, "残差留出构型不一致")
        require(abs(np.sqrt(np.mean(hold.residual**2)) - r.RMSE_corrected) < 1e-12, "留出RMSE复算失败")
    data["summary"] = summary
    zeros_path = root / "stage3_r1_3ch_selection/transmission_zeros.json"
    if zeros_path.is_file():
        data["transmission_zeros"] = read_json(zeros_path)
    data["trajectory_audit"] = audit_trajectories(data)
    return data


def audit_trajectories(data):
    """从导出轨迹独立重算RMS、到达时间、8s保持和15s归零。"""
    trajectories = data["selected_trajectories"]
    selected = data["selected_closed_loop"].set_index(["strategy", "Mach"])
    max_rms_error = 0.; max_quality_error = 0.; groups = 0; pitch_peaks = []; roll_peaks = []
    for (strategy, mach, trial), part in trajectories.groupby(["strategy", "Mach", "trial"]):
        part = part.sort_values("time_s"); t = part.time_s.to_numpy()
        require(len(t) == 7501 and np.max(abs(t - np.arange(7501)*.002)) < 1e-10, "轨迹时间网格不完整")
        require(np.isfinite(part.select_dtypes(include="number").to_numpy()).all(), "轨迹含非有限值")
        field, amplitude = ("alpha_rad", 2.) if trial == "pitch" else ("phi_rad", 5.)
        active = np.rad2deg(part[field].to_numpy() - part[field].iloc[0]); normalized = active/amplitude
        rms = np.sqrt(np.trapz((command_fraction(t)-normalized)**2, t)/15)
        row = selected.loc[strategy, mach]; expected = row.J_alpha if trial == "pitch" else row.J_phi
        max_rms_error = max(max_rms_error, abs(float(rms - expected)))
        window = (t >= 1) & (t <= 8); reached = t[window & (normalized >= .9)]
        rise = reached[0]-1 if len(reached) else np.inf
        expected_rise = row.pitch_t90_s if trial == "pitch" else row.roll_t90_s
        require(abs(rise-expected_rise) < 1e-10, "轨迹到达时间与指标不一致")
        hold = normalized[np.argmin(abs(t-8))]
        quality = abs(hold-1)*100 if trial == "pitch" else hold*100
        expected_quality = row.pitch_hold_error_pct if trial == "pitch" else row.roll_hold_reach_pct
        max_quality_error = max(max_quality_error, abs(float(quality-expected_quality))); groups += 1
        if trial == "pitch":
            peaks = {name: float(np.rad2deg(part[field].abs().max())) for name, field in
                     (("rudder_deg", "rudder_rad"), ("aileron_deg", "aileron_rad"), ("beta_deg", "beta_rad"), ("phi_deg", "phi_rad"))}
            require(max(peaks.values()) < .1, "纯俯仰轨迹横航向响应超限")
            pitch_peaks.append(dict(strategy=strategy, Mach=float(mach), **peaks))
        else:
            peak = float(np.rad2deg(part.beta_rad.abs().max()))
            require(peak <= (.99 if mach == .6 else 1.5), "滚转轨迹侧滑角超限")
            hold_error = abs(hold-1)*100; end_error = abs(normalized[-1])*100
            max_quality_error = max(max_quality_error, abs(hold_error-row.roll_hold_error_pct),
                                    abs(end_error-row.roll_end_error_pct), abs(active[-1]-row.roll_end_value_deg))
            require(hold_error <= 3 and end_error <= 3, "滚转轨迹8s保持或15s归零超限")
            roll_peaks.append(dict(strategy=strategy, Mach=float(mach), beta_peak_deg=peak,
                                   hold_error_pct=float(hold_error), end_error_pct=float(end_error), end_value_deg=float(active[-1])))
    require(groups == 20 and max_rms_error < 1e-10 and max_quality_error < 1e-8, "轨迹独立指标复算失败")
    return dict(status="PASSED", trajectories=groups, max_rms_error=max_rms_error, max_hold_error=max_quality_error,
                pure_pitch_peaks=pitch_peaks, roll_beta_peaks=roll_peaks)


COEFFICIENT_SYMBOLS = dict(zip(COEFFICIENTS, (
    r"$C_{X0}$", r"$C_{Z0}$", r"$C_{m0}$", r"$C_{X\alpha}$", r"$C_{Z\alpha}$", r"$C_{m\alpha}$",
    r"$C_{Y\beta}$", r"$C_{l\beta}$", r"$C_{n\beta}$", r"$C_{X\delta_e}$", r"$C_{Z\delta_e}$", r"$C_{m\delta_e}$",
    r"$C_{Y\delta_a}$", r"$C_{l\delta_a}$", r"$C_{n\delta_a}$", r"$C_{X\delta_r}$", r"$C_{Y\delta_r}$",
    r"$C_{Z\delta_r}$", r"$C_{l\delta_r}$", r"$C_{m\delta_r}$", r"$C_{n\delta_r}$")))


def panel_title(ax, letter, title):
    ax.set_title(rf"$\mathbf{{({letter})}}$  {title}", loc="left", fontweight="normal", pad=9)


def plot_validation(data):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(12.8, 7.1), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, :])
    c = data["holdout_comparison"].copy()
    c["reduction"] = 100 * (1 - c.RMSE_corrected / c.RMSE_CBAERO)
    matrix = c.pivot(index="Mach", columns="coefficient", values="reduction").reindex(index=MACHS, columns=COEFFICIENTS)
    image = ax.imshow(matrix, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(vmin=-25, vcenter=0, vmax=100))
    ax.set_xticks(range(21), [COEFFICIENT_SYMBOLS[n] for n in COEFFICIENTS], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(5), [f"Ma {m:g}" for m in MACHS])
    ax.set_xticks(np.arange(21)-.5, minor=True); ax.set_yticks(np.arange(5)-.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=.5); ax.tick_params(which="minor", length=0)
    for row in range(5):
        for col in range(21):
            value = matrix.iloc[row, col]
            ax.text(col, row, f"{value:.0f}%", ha="center", va="center", fontsize=6.4,
                    color="white" if value > 65 else "#9d2028" if value < 0 else "#202020",
                    fontweight="bold" if value < 0 else "normal")
            if value < 0:
                ax.add_patch(Rectangle((col-.48, row-.48), .96, .96, fill=False, edgecolor="#c52632", lw=1.6))
    panel_title(ax, "a", "Independent holdout RMSE reduction (4 geometries per Mach)")
    cb = fig.colorbar(image, ax=ax, shrink=.9, pad=.015, ticks=[-25, 0, 25, 50, 75, 100]); cb.set_label("RMSE reduction (%)")
    residual = data["predictions_and_residuals"]
    for i, coefficient in enumerate(("Cm_alpha", "Cl_delta_a", "Cn_dr")):
        ax = fig.add_subplot(gs[1, i])
        part = residual[residual.coefficient.eq(coefficient) & residual.sample_use.eq("独立验证")]
        for name, color in zip(("low", "prediction"), PALETTE):
            ax.scatter(part.truth, part[name], s=18, facecolors="none" if name == "low" else color, edgecolors=color, linewidths=.8, zorder=3)
        lo, hi = part.truth.min(), part.truth.max(); span = max(hi-lo, 1e-8)
        ax.plot([lo, hi], [lo, hi], color="#777777", lw=1, ls="--", zorder=1)
        ax.set_xlim(lo-.06*span, hi+.06*span)
        values = np.r_[part.low, part.prediction, part.truth]; lo_y, hi_y = values.min(), values.max()
        margin = .07*max(hi_y-lo_y, 1e-8); ax.set_ylim(lo_y-margin, hi_y+margin)
        reduction = 100*(1-np.sqrt(np.mean((part.prediction-part.truth)**2))/np.sqrt(np.mean((part.low-part.truth)**2)))
        ax.text(.04, .96, f"RMSE reduction: {reduction:.1f}%\n4 holdout geometries / 5 Mach", transform=ax.transAxes,
                ha="left", va="top", fontsize=7, bbox=dict(facecolor="white", edgecolor="#dddddd", alpha=.92, pad=3))
        ax.set(xlabel="Fluent coefficient", ylabel="Predicted coefficient")
        panel_title(ax, "bcd"[i], COEFFICIENT_SYMBOLS[coefficient])
    fig.legend([Line2D([], [], marker="o", ls="", mfc="none", color=PALETTE[0]),
                Line2D([], [], marker="o", ls="", color=PALETTE[1]), Line2D([], [], color="#777777", ls="--")],
               ["CBAERO / FastPanel", "Multifidelity", "$y=x$"], loc="outside lower center", ncol=3)
    return fig


def sampled_feasible_spans(scan):
    spans = []; start = None; previous = None
    for row in scan.sort_values("x_ns_m").itertuples():
        if row.all_r1_pass:
            if start is None:
                start = row.x_ns_m
            previous = row.x_ns_m
        elif start is not None:
            spans.append((start, previous)); start = None
    if start is not None:
        spans.append((start, previous))
    return spans


def plot_optimization(data):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7))
    fig.subplots_adjust(left=.075, right=.985, top=.935, bottom=.17, wspace=.27, hspace=.65)
    loo = data["loo_end_to_end"]
    ax = axes[0, 0]; ax.scatter(loo.KA_exact, loo.KA_LOO, s=17, color=PALETTE[0])
    lo = min(loo.KA_exact.min(), loo.KA_LOO.min()); hi = max(loo.KA_exact.max(), loo.KA_LOO.max())
    ax.plot([lo, hi], [lo, hi], color=".6", ls="--", lw=.8)
    ax.set(xlabel="Direct fused $K_A$", ylabel="LOO $K_A$")
    panel_title(ax, "a", "End-to-end geometry LOO")
    maximum = float(loo.KA_error.abs().max()); exponent = int(np.floor(np.log10(maximum))) if maximum > 0 else 0
    ax.text(.04, .96, rf"$\max\,|\Delta K_A|={maximum/10**exponent:.2f}\times10^{{{exponent}}}$"+"\n"+
            rf"$\max\,|\Delta\delta_e|={loo.peak_error_deg.abs().max():.4f}^\circ$", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, bbox=dict(facecolor="white", edgecolor="#dddddd", pad=3))
    ax = axes[0, 1]; search = data["all_search_evaluations"]
    for method, color in (("PSO", "#89a5b6"), ("NSGA2", "#d8af94")):
        part = search[search.violation.eq(0) & search.method.eq(method)]
        ax.scatter(part.KA, part.peak_de_deg, s=3, alpha=.23, color=color, zorder=1)
    front = data["pareto_front"].sort_values("KA")
    ax.plot(front.KA, front.peak_de_deg, color="#28282b", lw=2, zorder=5)
    adopted = data["summary"]["adopted"]; station = adopted["x_ns_m"]
    ax.scatter(adopted["KA"], adopted["peak_de_deg"], marker="*", s=155, color="#b52d3c", edgecolors="white", linewidths=1, zorder=8)
    pso = search[search.method.eq("PSO") & search.violation.eq(0)].sort_values("KA").iloc[-1]
    ax.scatter(pso.KA, pso.peak_de_deg, marker="D", s=38, facecolors="#2c6685", edgecolors="white", linewidths=.8, zorder=7)
    ax.axhline(15, color="#8c7192", lw=1, ls=":", zorder=3)
    ax.set(xlabel="$K_A$", ylabel=r"Peak $|\delta_e|$ (deg)")
    panel_title(ax, "b", "Five-seed PSO / NSGA-II")
    b_handles = [Line2D([], [], marker=".", ls="", color="#89a5b6"), Line2D([], [], marker=".", ls="", color="#d8af94"),
                 Line2D([], [], color="#28282b", lw=2), Line2D([], [], marker="*", ls="", color="#b52d3c", ms=9),
                 Line2D([], [], marker="D", ls="", color="#2c6685", ms=5)]
    fig.legend(b_handles, ["PSO feasible", "NSGA-II feasible", "NSGA-II Pareto", "Adopted RT Knee", "PSO max $K_A$"],
               bbox_to_anchor=(.56, .555), loc="upper left", ncol=3, fontsize=7, columnspacing=1.0)
    scan = data["xns_scan"]; scan = scan[scan.geometry_candidate.eq(adopted["geometry_candidate"])].sort_values("x_ns_m")
    feasible_color = "#377d6c"
    for ax, field, letter, title, ylabel in [(axes[1, 0], "KA", "c", "Knee-geometry station scan", "$K_A$"),
                                            (axes[1, 1], "peak_de_deg", "d", "Trim demand and feasibility", r"Peak $|\delta_e|$ (deg)")]:
        for left, right in sampled_feasible_spans(scan):
            ax.axvspan(left, right, color=feasible_color, alpha=.11, zorder=0)
        ax.plot(scan.x_ns_m, scan[field], color=".65", lw=.8, zorder=1)
        for flag, color, marker in [(False, "#b5b5b5", "x"), (True, feasible_color, "o")]:
            p = scan[scan.all_r1_pass.eq(flag)]; ax.scatter(p.x_ns_m, p[field], s=14, marker=marker, color=color, zorder=2)
        ax.axvline(station, color="#b52d3c", lw=1, ls="--", zorder=3)
        value = adopted["KA"] if field == "KA" else adopted["peak_de_deg"]
        ax.scatter(station, value, s=42, facecolor="#b52d3c", edgecolor="white", lw=.8, zorder=4)
        ax.text(.97, .94, f"Adopted station\n{station:.5f} m", transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color="#8d2431", bbox=dict(facecolor="white", edgecolor="none", alpha=.9, pad=2))
        ax.set(xlabel=r"$x_{\mathrm{ns}}$ (m)", ylabel=ylabel); panel_title(ax, letter, title)
    axes[1, 1].axhline(15, color="#8c7192", ls=":", lw=1.0)
    handles = [Patch(facecolor=feasible_color, alpha=.15), Line2D([], [], marker="o", ls="", color=feasible_color),
               Line2D([], [], marker="x", ls="", color="#b5b5b5"), Line2D([], [], color="#b52d3c", ls="--"),
               Line2D([], [], color="#8c7192", ls=":")]
    fig.legend(handles, ["Sampled feasible span", "All constraints passed", "Other scanned stations", "Adopted station", r"$15^\circ$ trim sample boundary"],
               loc="lower center", bbox_to_anchor=(.5, .01), ncol=3, fontsize=7.5)
    return fig


def reconstruct_geometry(parameters, source=SOURCE):
    from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
    from project_io.cbaero_fem_reader import read_native_msh

    folder = Path(source) / "sculptor/MA37B_Base_New_RudderTwist"
    stem = folder / folder.name
    mesh = read_native_msh(stem.with_suffix(".msh"))
    # This native CBAERO MSH is SI; the Sculptor volume internally stores mm.
    xyz = mesh.xyz
    require(len(set(mesh.region_ids)) == 12, "表面网格不是12区")
    definition = stem.with_suffix(".def").read_text(encoding="utf-8-sig")
    for name in ("Lhead", "Hbody", "Wbody"):
        if not re.search(r"(?m)^\s*deform_by_group\s+"+name+r"\s+", definition):
            definition += f"\ndeform_by_group {name} 0\n"
    with TemporaryDirectory(prefix="rt_geometry_") as temporary:
        definition_path = Path(temporary) / "zero.def"
        definition_path.write_text(definition, encoding="utf-8")
        mapping = SculptorBodyMap.from_files(stem.with_suffix(".vol"), definition_path)
    mapping.parameters = np.asarray(parameters, dtype=float) / 1000
    moved = mapping.apply(xyz)
    require(np.allclose(SculptorBodyMap(mapping_parameters_zero(mapping), [0, 0, 0]).apply(xyz), xyz), "零构型映射不恒等")
    return xyz, moved, mesh.connectivity


def mapping_parameters_zero(mapping):
    """从实际控制体恢复有序控制点，供零位移断言。"""
    x = mapping.longitudinal.c
    return np.asarray([[xx, yy, zz] for zz in (mapping.lo[2], mapping.hi[2])
                       for yy in (mapping.lo[1], mapping.hi[1]) for xx in x])


def audit_geometry_reference(source):
    from project_io.cbaero_fem_reader import read_native_msh

    source = Path(source); root = source / "MA37B_RT_DOE_Base_61"
    rows = pd.read_csv(root / "results_analysis/structure_mass_properties.csv", float_precision="round_trip").set_index("shape_id")
    errors = []
    for shape in (0, 26, 32):
        path = root / f"MA37B_RT_DOE_Base_61_{shape}" / f"MA37B_RT_DOE_Base_61_{shape}.msh"
        if path.is_file():
            r = rows.loc[shape]; _, reconstructed, conn = reconstruct_geometry([r.Lhead, r.Hbody, r.Wbody], source)
            native = read_native_msh(path)
            require(np.array_equal(conn, native.connectivity), "外形重建参考网格拓扑不一致")
            error = float(np.max(np.linalg.norm(reconstructed-native.xyz, axis=1)))
            require(error < 1e-8, "外形重建与已有DOE网格不一致")
            errors.append(dict(shape_id=shape, maximum_node_error_m=error))
    return dict(status="PASSED", available_native_checks=errors)


def plot_geometry(data, source=SOURCE):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from mpl_toolkits.mplot3d import proj3d
    from matplotlib.lines import Line2D
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import _silhouette_2d, _plot_silhouette_rings

    adopted = data["summary"]["adopted"]
    parameters = [adopted[n] for n in ("Lhead_mm", "Hbody_mm", "Wbody_mm")]
    xyz, moved, conn = reconstruct_geometry(parameters, source)
    fig = plt.figure(figsize=(11.5, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, .72], left=.07, right=.96, bottom=.19, top=.91, wspace=.32, hspace=.36)
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    faces = moved[conn - 1]; norms = np.linalg.norm(moved - xyz, axis=1) * 1000
    colors = norms[conn - 1].mean(axis=1); maximum = float(norms.max())
    collection = Poly3DCollection(faces, linewidths=.025, edgecolors="#bbbbbb", cmap="cividis")
    collection.set_array(colors); collection.set_clim(0, max(maximum, .01)); ax.add_collection3d(collection)
    lo = moved.min(axis=0); hi = moved.max(axis=0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2])); ax.set_box_aspect(hi-lo)
    ax.view_init(23, -125); ax.set_axis_off(); ax.set_anchor("N")
    cb = fig.colorbar(collection, ax=ax, shrink=.75, pad=.005, fraction=.04, ticks=np.linspace(0, max(maximum, .01), 5))
    cb.set_label("Displacement (mm)"); cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.0f"))
    # Fix title positions to the GridSpec row edges, independently of equal-aspect boxes.
    box = gs[0, 0].get_position(fig)
    fig.text(box.x0, box.y1+.025, r"$\mathbf{(a)}$  Surface displacement", ha="left", va="bottom", fontsize=9)
    peak = int(np.argmax(norms)); ax.scatter(*moved[peak], s=15, c="white", edgecolors="#444444", lw=.6, zorder=10)
    fig.canvas.draw()
    px, py, _ = proj3d.proj_transform(*moved[peak], ax.get_proj())
    tip = ax.transAxes.inverted().transform(ax.transData.transform((px, py)))
    ax.annotate(f"Nose max: {maximum:.1f} mm", xy=tip, xytext=(.02, .04), xycoords="axes fraction",
                textcoords="axes fraction", fontsize=7, ha="left", arrowprops=dict(arrowstyle="->", color="#555555", lw=.7))
    origin = np.array([.80, .13]); middle = (lo+hi)/2
    projected = np.array(proj3d.proj_transform(*middle, ax.get_proj())[:2])
    for j, name in enumerate("XYZ"):
        end = np.array(proj3d.proj_transform(*(middle+np.eye(3)[j]), ax.get_proj())[:2])
        direction = end-projected; direction = .095*direction/np.linalg.norm(direction)
        endpoint = origin+direction
        ax.annotate("", xy=endpoint, xytext=origin, xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=.8, color="#333333"))
        ax.text2D(*(origin+1.25*direction), name, transform=ax.transAxes, fontsize=6.5, ha="center", va="center")
    for i, dims in enumerate(((0, 1), (0, 2), (1, 2))):
        row, col = (i+1)//2, (i+1)%2
        view = fig.add_subplot(gs[row, col]); view.set_anchor("N")
        for coordinates, color, style in [(xyz, PALETTE[2], "--"), (moved, PALETTE[0], "-")]:
            geom = _silhouette_2d(coordinates, conn, dims)
            _plot_silhouette_rings(view, geom, color, style, 1, 2)
        view.set_aspect("equal", adjustable="box"); view.set_xlabel("XYZ"[dims[0]]+" (m)"); view.set_ylabel("XYZ"[dims[1]]+" (m)")
        box = gs[row, col].get_position(fig)
        fig.text(box.x0, box.y1+.025, rf"$\mathbf{{({'bcd'[i]})}}$  {'XYZ'[dims[0]]}{'XYZ'[dims[1]]} equal-scale outline", ha="left", va="bottom", fontsize=9)
    fig.legend([Line2D([], [], color=PALETTE[2], ls="--"), Line2D([], [], color=PALETTE[0])],
               ["Shape 0", "Adopted RT Knee"], loc="lower center", bbox_to_anchor=(.5, .06), ncol=2, frameon=False)
    label = (rf"$\Delta L_{{\mathrm{{head}}}}={parameters[0]:+.1f}\ \mathrm{{mm}}$   "
             rf"$\Delta H_{{\mathrm{{body}}}}={parameters[1]:+.1f}\ \mathrm{{mm}}$   "
             rf"$\Delta W_{{\mathrm{{body}}}}={parameters[2]:+.1f}\ \mathrm{{mm}}$")
    fig.text(.5, .025, label, ha="center", va="center", fontsize=8)
    return fig


def plot_responses(data, trial):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fields = ["alpha_rad", "elevator_rad"] if trial == "pitch" else ["phi_rad", "beta_rad", "aileron_rad", "rudder_rad"]
    labels = ([r"$\Delta\alpha$ (deg)", r"$\delta_e$ (deg)"] if trial == "pitch" else
              [r"$\Delta\phi$ (deg)", r"$\beta$ (deg)", r"$\delta_a$ (deg)", r"$\delta_r$ (deg)"])
    titles = ["Pitch", "Elevator"] if trial == "pitch" else ["Roll angle", "Sideslip", "Aileron", "Rudder"]
    fig, axes = plt.subplots(len(fields), 4, figsize=(12.2, 2.5*len(fields)+.6), layout="constrained", sharex=True)
    trajectories = data["selected_trajectories"]; sample_color = "#8c7192"; limit_color = "#a9474d"
    for col, mach in enumerate((.6, 1.4, 4., 12.)):
        part = trajectories[trajectories.Mach.eq(mach) & trajectories.trial.eq(trial)]
        for strategy in ("Adopted_RT_Knee", "Shape0_at_adopted_xns"):
            p = part[part.strategy.eq(strategy)]
            require(len(p) == 7501, "Trajectory must contain 7501 time samples")
            adopted = strategy == "Adopted_RT_Knee"
            for row, (field, label) in enumerate(zip(fields, labels)):
                values = np.rad2deg(p[field].to_numpy())
                if field in ("alpha_rad", "phi_rad"):
                    values -= values[0]
                if adopted:
                    axes[row, col].plot(p.time_s, values, color=PALETTE[1], lw=2.2, alpha=.85, zorder=2)
                else:
                    axes[row, col].plot(p.time_s, values, color=PALETTE[0], lw=1.35, dashes=(4.5, 2.2), zorder=3)
                axes[row, col].set_ylabel(label if col == 0 else "")
        t = np.linspace(0, 15, 7501)
        axes[0, col].plot(t, command_fraction(t)*(2 if trial == "pitch" else 5), color=".45", ls=":", lw=.9, zorder=1)
        for row, ax in enumerate(axes[:, col]):
            ax.axhline(0, color="#bbbbbb", lw=.5, zorder=.2)
            panel_title(ax, "abcdefghijklmnop"[row*4+col], f"{titles[row]}, Ma {mach:g}")
            ax.set_xlim(0, 15); ax.set_xticks((0, 5, 10, 15)); ax.grid(alpha=.12)
            if fields[row] in ("elevator_rad", "aileron_rad", "rudder_rad"):
                sample = 10 if fields[row] == "aileron_rad" else 15
                for boundary in (-sample, sample):
                    ax.axhline(boundary, color=sample_color, lw=.85, ls=":", zorder=.4)
            if fields[row] == "rudder_rad":
                for boundary in (-30, 30):
                    ax.axhline(boundary, color=limit_color, lw=.85, ls="--", zorder=.5)
                ax.set_ylim(-34, 34)
        axes[-1, col].set_xlabel("Time (s)")
    handles = [Line2D([], [], color=PALETTE[1], lw=2.2, alpha=.85), Line2D([], [], color=PALETTE[0], lw=1.35, dashes=(4.5, 2.2)),
               Line2D([], [], color=".45", ls=":", lw=.9), Line2D([], [], color=sample_color, ls=":", lw=.85)]
    legends = ["Adopted RT Knee", "Shape 0 at adopted station", "Command", r"$\pm15^\circ$ elevator sample" if trial == "pitch" else r"$\pm10^\circ$ aileron sample"]
    if trial == "pitch":
        handles.append(Line2D([], [], color=limit_color, lw=0)); legends.append(r"Elevator saturation: $\pm40^\circ$")
    else:
        handles += [Line2D([], [], color=sample_color, ls=":", lw=.85), Line2D([], [], color=limit_color, ls="--", lw=.85),
                    Line2D([], [], color=limit_color, lw=0)]
        legends += [r"$\pm15^\circ$ rudder sample", r"$\pm30^\circ$ rudder saturation", r"Aileron saturation: $\pm20^\circ$"]
    fig.legend(handles, legends, loc="outside lower center", ncol=3 if trial == "pitch" else 4, fontsize=7.4)
    return fig


def command_fraction(t):
    t = np.asarray(t); result = np.zeros_like(t, dtype=float)
    rise = (t >= 1) & (t < 1.5); hold = (t >= 1.5) & (t < 8); fall = (t >= 8) & (t < 8.5)
    result[rise] = (1-np.cos(np.pi*(t[rise]-1)/.5))/2; result[hold] = 1
    result[fall] = (1+np.cos(np.pi*(t[fall]-8)/.5))/2
    return result


def make_handoff(data):
    a = data["summary"]["adopted"]
    names = ["q_att_lon", "q_int_lon", "r_de", "q_beta", "q_int_lat", "r_da", "r_dr", "q_phi"]
    selected = data["selected_closed_loop"].query("strategy == 'Adopted_RT_Knee'")
    controllers = []
    for _, r in selected.iterrows():
        controllers.append(dict(Mach=r.Mach, weights={n: r[f"weight_{i}"] for i, n in enumerate(names, 1)},
                                K_3_by_8=json.loads(r.K_json)))
    return dict(model="MA37B_Base_New_RudderTwist", strategy="Adopted_RT_Knee",
                x_g_star_mm={k: a[n] for k, n in zip(("Lhead", "Hbody", "Wbody"), ("Lhead_mm", "Hbody_mm", "Wbody_mm"))},
                x_w_R_star=dict(nonstructural_mass_kg=4000, basic_xyz_m=[a["x_ns_m"], 0, 0]),
                x_s0_mm=[7, 7, 7, 5], reference_ld=data["summary"]["reference_ld"],
                morphing_domain=dict(wing_dihedral_deg=[-40, 40], wing_tip_twist_deg=[-15, 15], wing_sweep_mm=[0, 2500]),
                control=dict(inputs=["delta_e", "delta_a", "delta_r"], augmented_states=8, closed_loop_states=14,
                             actuator_frequency_hz=20, actuator_damping=.70, thrust_N=0, speed_pressure_frozen=True,
                             controllers=controllers, weight_order=names,
                             state_order=["alpha", "beta", "p", "q", "r", "phi", "z_alpha", "z_phi"]),
                performance=dict(KA=a["KA"], peak_trim_elevator_deg=a["peak_de_deg"],
                                 roll_tracking=selected[["Mach", "roll_t90_s", "roll_overshoot_pct", "roll_hold_reach_pct",
                                                         "roll_hold_error_pct", "roll_end_error_pct", "roll_end_value_deg",
                                                         "roll_beta_peak_deg", "roll_undershoot_deg", "J_phi"]].to_dict("records")),
                assessment_status="SURROGATE_PREDICTION_LOCAL_RIGID_R1_PASSED", native_backsubstitution_status="PENDING",
                elevator_model="Fluent positive secant calibrated single-linear derivative; negative side unmeasured",
                rudder_model=dict(odd_source_rows=[2, 4, 6], even_source_rows=[1, 3, 5],
                                  even_term="c_lon_dr * delta_r^2 / delta_r_ref", reference_deflection_deg=15,
                                  parity_split_before_exact_3d_moment_transfer=True),
                btt_quality=dict(roll_beta_limit_deg={"Ma0.6": .99, "other_Mach": 1.5},
                                 pure_pitch_lateral_limit_deg=.1, rank_beta_penalty_per_deg=.02,
                                 roll_hold_error_limit_pct=3, roll_end_error_limit_pct=3, roll_overshoot_limit_pct=10,
                                 rank_hold_penalty=.25, rank_end_penalty=.25, duration_s=15,
                                 Ma12_acceptance=dict(t90_limit_s=4, overshoot_limit_pct=2, hold_error_limit_pct=1.5,
                                                      end_error_limit_deg=.08, beta_limit_deg=1.2, undershoot_limit_deg=.0005),
                                 log10_weight_lower=[-2, -2, -2, 0, -2, -2, -3, -2],
                                 log10_weight_upper=[3, 4, 2, 4, 4, 2, 3, 3]),
                reference_station_definition="Shape0 bare cg_x, point mass at BASIC [cg_x,0,0]", solver_calls=0)


def make_report(data, handoff):
    a = data["summary"]["adopted"]; c = data["condition_summary"]
    adopted = data["selected_closed_loop"].query("strategy == 'Adopted_RT_Knee'")
    high8 = adopted[adopted.Mach.eq(8)].iloc[0]; high12 = adopted[adopted.Mach.eq(12)].iloc[0]
    lines = ["# 新版12区固定构型与三通道闭环基准优选", "",
             rf"统一15 s窗口内，$\mathrm{{Ma}}=8,12$ 的滚转到达时间分别降至 ${high8.roll_t90_s:.3f}\ \mathrm{{s}}$、${high12.roll_t90_s:.3f}\ \mathrm{{s}}$，超调为 {high8.roll_overshoot_pct:.3f}% 和 {high12.roll_overshoot_pct:.3f}%。$\mathrm{{Ma}}=12$ 的8 s到达率为 {high12.roll_hold_reach_pct:.3f}%，15 s有符号回零残差为 ${high12.roll_end_value_deg:+.6f}^\circ$，小侧滑、逐回路裕度和零饱和约束全部满足。", "",
             rf"在五个冻结轨迹点的无动力刚体模型下，推荐固定外形为 $x_g^*=({a['Lhead_mm']:.6f},\,{a['Hbody_mm']:.6f},\,{a['Wbody_mm']:.6f})\ \mathrm{{mm}}$，共同非结构质量4000 kg布置于 BASIC $[{a['x_ns_m']:.6f},0,0]\ \mathrm{{m}}$。该站位的 $K_A={a['KA']:.8f}$，五工况最大配平升降舵偏角为 ${a['peak_de_deg']:.6f}^\circ$，全部工况通过三输入稳定裕度、零饱和及严格俯仰与滚转飞行品质约束。", "",
             "三通道控制在统一15 s窗口内兼顾滚转速度与双向稳态收敛：8 s保持误差和15 s回零误差共同进入硬约束与排序目标。降低侧滑软惩罚并加入滚转阻尼种子，使高马赫控制器在小侧滑可行范围内改善跟踪速度与衰减。固定外形与质量站位仍由全约束通过的离散站位双目标膝点确定。", "",
             "## 融合与优化依据", "",
             "多保真校正使用12个拟合构型的留一误差选择校正模型，4个完整留出构型提供独立误差评估。21项系数保留方向舵全部六分量，升降舵采用正侧 Fluent 割线与 CBAERO 中心差分融合。", "",
             r"| $\mathrm{Ma}$ | 独立验证误差降低项数 / 21 |", "|---:|---:|"]
    lines += [f"| {r.Mach:g} | {int(r.improved_coefficients)} |" for _, r in c.iterrows()]
    lines += ["", f"![多保真留出验证]({FIGURES[0]})", "",
              "117个线性趋势、Matérn核代理在三维几何空间拟合，质量站位通过精确三维 Steiner 合成与力矩转移进入四维评价。留一预测继续完成配平和目标计算，搜索采用5个随机种子的 PSO 与 NSGA-II，各种子各方法4000次评价。", ""]
    lines += ["方向舵的侧力、滚转与偏航增量在原力矩参考点按奇函数建模，纵向力、升力与俯仰力矩增量按偶函数建模，再分别完成精确三维力矩转移。单侧采样割线值保留为原有融合和代理系数，动力学采用", "",
              "$$", r"\Delta\boldsymbol C_r=\boldsymbol c_{r,\mathrm{odd}}\delta_r+\boldsymbol c_{r,\mathrm{even}}\frac{\delta_r^2}{\delta_{r,\mathrm{ref}}},\qquad\delta_{r,\mathrm{ref}}=15^\circ", "$$", "",
              r"计算中的角度统一为rad。偶二次项在正负 $15^\circ$ 处复现单侧采样增量，在零位的线性导数为零；配平、雅可比和两种积分内核采用相同表达式。", ""]
    errors = data["loo_end_to_end"]
    lines += [rf"61构型端到端留一回放的最大 $K_A$ 绝对误差为 ${errors.KA_error.abs().max():.6f}$，峰值配平舵偏误差为 ${errors.peak_error_deg.abs().max():.6f}^\circ$。", ""]
    worsening = data["holdout_comparison"].query("RMSE_corrected >= RMSE_CBAERO")
    if len(worsening):
        symbols = {"CY_dr": r"C_{Y\delta_r}", "Cl_dr": r"C_{l\delta_r}", "Cn_dr": r"C_{n\delta_r}"}
        labels = "、".join(rf"$\mathrm{{Ma}}={r.Mach:g}$ 的 ${symbols[r.coefficient]}$" if r.coefficient in symbols else
                           rf"$\mathrm{{Ma}}={r.Mach:g}$ 的系数字段 `{r.coefficient}`" for _, r in worsening.iterrows())
        lines += [f"留出误差未降低的项为 {labels}，逐项数值保留在融合表中；留出误差不参与模型反向选择。", ""]
    lines += [
              f"![代理、Pareto前沿与站位扫描]({FIGURES[1]})", "",
              "机身外形采用实际三次 Sculptor 控制体的解析映射重建；三视图保持等比例，以分辨头部长度与机身高宽变化。", "",
              f"![优化前后外形]({FIGURES[2]})", "", "## 三通道闭环品质", "",
              r"三输入控制器使用8维刚体积分增广状态，接入三路20 Hz二阶舵机后构成14状态模型。全部候选对数权重在评价前钳位，侧滑权重满足 $q_\beta\ge1$；滚转侧滑峰值上限在 $\mathrm{Ma}=0.6$ 为 $0.99^\circ$，其余工况为 $1.5^\circ$。定义 $e_{\phi,8}=\lvert\Delta\phi(8)/5^\circ-1\rvert$、$e_{\phi,15}=\lvert\Delta\phi(15)/5^\circ\rvert$，两者均不超过0.03，滚转超调不超过10%。排序目标为 $J_{\mathrm{rank}}=J_{Ck}+0.5\lvert\Delta\phi_{\mathrm{under}}\rvert/5^\circ+0.02\lvert\beta\rvert_{\max,\mathrm{roll}}+0.25e_{\phi,8}+0.25e_{\phi,15}$，侧滑数值取deg。下表到达时间相对1 s命令开始时刻计算。", "",
              r"| $\mathrm{Ma}$ | $L/D$ | $\delta_{e,\mathrm{trim}}$ / deg | $\mathrm{SM}$ | $t_{90,\alpha}$ / s | $t_{90,\phi}$ / s | 反向初调 / deg | 最小 $\mathrm{GM}$ / dB | 最小 $\mathrm{PM}$ / deg |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in adopted.iterrows():
        lines.append(f"| {r.Mach:g} | {r.LD:.5f} | {r.trim_elevator_deg:.5f} | {r.SM:.5f} | {r.pitch_t90_s:.3f} | {r.roll_t90_s:.3f} | {r.roll_undershoot_deg:.5f} | {min(r.GM_e_dB,r.GM_a_dB,r.GM_r_dB):.3f} | {min(r.PM_e_deg,r.PM_a_deg,r.PM_r_deg):.3f} |")
    lines += ["", r"高马赫搜索将阻尼种子与独立优选的纵向权重重组，再按相同约束做坐标细化。$\mathrm{Ma}=12$ 另要求 $t_{90,\phi}\le4\ \mathrm{s}$、超调不超过2%、8 s误差不超过1.5%、15 s回零误差不超过 $0.08^\circ$、侧滑峰值不超过 $1.2^\circ$，反向初调按三位小数为零验收。", "",
              r"| $\mathrm{Ma}$ | 8 s到达率 / % | 8 s误差 / % | $\Delta\phi(15)$ / deg | 15 s误差 / % | 滚转超调 / % |", "|---:|---:|---:|---:|---:|---:|"]
    for _, r in adopted.iterrows():
        lines.append(f"| {r.Mach:g} | {r.roll_hold_reach_pct:.4f} | {r.roll_hold_error_pct:.4f} | {r.roll_end_value_deg:+.6f} | {r.roll_end_error_pct:.4f} | {r.roll_overshoot_pct:.4f} |")
    lines += ["", "与本轮修订前已交付的同一15 s窗口控制器相比，高马赫改善如下；历史列取自修订前的正式轨迹和指标文件。", "",
              r"| $\mathrm{Ma}$ | 原 $t_{90,\phi}$ / s | 本轮 / s | 原 $J_\phi$ | 本轮 $J_\phi$ | RMS降低 / % | 原15 s残差 / deg | 本轮 / deg |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mach, previous in PREVIOUS_HIGH_MACH.items():
        r = adopted[adopted.Mach.eq(mach)].iloc[0]
        lines.append(f"| {mach:g} | {previous['t90']:.3f} | {r.roll_t90_s:.3f} | {previous['J_phi']:.6f} | {r.J_phi:.6f} | {(1-r.J_phi/previous['J_phi'])*100:.2f} | {previous['end_deg']:+.6f} | {r.roll_end_value_deg:+.6f} |")
    lines += ["", r"纯俯仰试验另以方向舵、副翼、侧滑与滚转角的总响应峰值均小于 $0.1^\circ$ 验收，结果如下。", "",
              r"| $\mathrm{Ma}$ | 俯仰试验 $\lvert\delta_r\rvert_{\max}$ / deg | $\lvert\delta_a\rvert_{\max}$ / deg | $\lvert\beta\rvert_{\max}$ / deg | $\lvert\phi\rvert_{\max}$ / deg | 滚转试验 $\lvert\beta\rvert_{\max}$ / deg |", "|---:|---:|---:|---:|---:|---:|"]
    for _, r in adopted.iterrows():
        lines.append(f"| {r.Mach:g} | {r.pitch_dr_peak_deg:.6f} | {r.pitch_da_peak_deg:.6f} | {r.pitch_beta_peak_deg:.6f} | {r.pitch_phi_peak_deg:.6f} | {r.roll_beta_peak_deg:.6f} |")
    subsonic = adopted[adopted.Mach.eq(.6)].iloc[0]
    lines += ["", rf"相较上轮审计记录，$\mathrm{{Ma}}=0.6$ 纯俯仰中的方向舵峰值由 $9.117^\circ$ 降至 ${subsonic.pitch_dr_peak_deg:.6f}^\circ$，侧滑峰值由 $4.551^\circ$ 降至 ${subsonic.pitch_beta_peak_deg:.8f}^\circ$；滚转试验侧滑由约 $3.80^\circ$ 降至 ${subsonic.roll_beta_peak_deg:.6f}^\circ$。这些变化对应方向舵奇偶建模与控制权重约束的共同修正。", ""]
    comparison = data["selected_closed_loop"].query("strategy == 'Shape0_at_adopted_xns'").set_index("Mach")
    lines += ["", "与相同质量站位的零号构型比较，滚转反向初调差值如下；正值表示推荐外形的反向初调更小。", "",
              r"| $\mathrm{Ma}$ | 零号构型反向初调 / deg | 推荐构型反向初调 / deg | 改善量 / deg |", "|---:|---:|---:|---:|"]
    for _, r in adopted.iterrows():
        b = comparison.loc[r.Mach]
        difference = b.roll_undershoot_deg-r.roll_undershoot_deg
        if abs(difference) < 1e-12:
            difference = 0.
        lines.append(f"| {r.Mach:g} | {b.roll_undershoot_deg:.6f} | {r.roll_undershoot_deg:.6f} | {difference:.6f} |")
    if max(adopted.roll_undershoot_deg.max(), comparison.roll_undershoot_deg.max()) < 1e-6:
        lines += ["", "两种外形的三通道滚转反向初调均已达到数值零，几何变化未产生可辨识的进一步改善。", ""]
    lines += [r"| $\mathrm{Ma}$ | $J_\alpha$ | $J_\phi$ | $J_{Ck}$ | $\lvert\beta\rvert_{\max}$ / deg | $\lvert\delta_a\rvert_{\max}$ / deg | $\lvert\delta_r\rvert_{\max}$ / deg |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in adopted.iterrows():
        lines.append(f"| {r.Mach:g} | {r.J_alpha:.6f} | {r.J_phi:.6f} | {r.J_Ck:.6f} | {r.beta_peak_deg:.5f} | {r.aileron_peak_deg:.5f} | {r.rudder_peak_deg:.5f} |")
    lines += ["", rf"相同质量站位的零号构型为 $K_A={comparison.KA.iloc[0]:.8f}$，推荐几何使 $K_A$ 增加 ${a['KA']-comparison.KA.iloc[0]:.8f}$；该对照采用相同控制权重起点、搜索规则与预算。", ""]
    zeros = data.get("transmission_zeros", [])
    selected_zeros = [r for r in zeros if r["strategy"] == "Adopted_RT_Knee"]
    positive = [(r["Mach"], v) for r in selected_zeros for v in np.atleast_1d(r["two_input_real"]) if v > 1e-8]
    if positive:
        values = "、".join(rf"$\mathrm{{Ma}}={m:g}$ 时 ${v:.6f}\ \mathrm{{s}}^{{-1}}$" for m, v in positive)
        lines += [f"双输入开环模型的右半平面传输零点为{values}。三输入矩形传递矩阵在相同输出下未检出有限传输零点，与方向舵增加独立偏航操纵方向相符。", ""]
    lines += ["", f"![俯仰跟踪与升降舵]({FIGURES[3]})", "", f"![三通道滚转、侧滑与舵面响应]({FIGURES[4]})", "",
              "控制器排序同时考虑纯 RMS、反向初调、小侧滑与保持及回零残差，逐回路稳定裕度在其余两回路闭合时计算。计算依据见[MathWorks逐回路裕度定义](https://www.mathworks.com/help/control/ref/dynamicsystem.allmargin.html)。", "",
              "交接对象为代理预测下通过刚体闭环验证的固定基准，后续原生气动回代状态保存在交接 JSON；升降舵负侧沿用单线性模型，部分动态舵偏超过既有采样幅度，逐工况覆盖标志用于后续回代选点。", "",
              r"后续第3章变构域登记为外翼上反 $[-40^\circ,40^\circ]$、翼尖扭转 $[-15^\circ,15^\circ]$、外翼后掠 $[0,2500]\ \mathrm{mm}$；尾翼方向舵作为第三气动输入。", ""]
    report = "\n".join(lines); lint_vnote(report)
    return report


def postprocess(root, no_figures=False, source=SOURCE):
    audit = audit_inputs(source); data = load_results(root); analysis = Path(root) / "results_analysis"
    qa = {}
    if not no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                             "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                             "axes.formatter.useoffset": False})
        builders = [plot_validation, plot_optimization, lambda d: plot_geometry(d, source),
                    lambda d: plot_responses(d, "pitch"), lambda d: plot_responses(d, "roll")]
        for name, builder in zip(FIGURES, builders):
            qa[name] = save_figure(builder(data), analysis / name)
    handoff = make_handoff(data)
    report = make_report(data, handoff)
    write_json(analysis / "x_b_star_rt_candidate.json", handoff)
    (analysis / "ma37b_rt_base_fixed_opt_report.md").write_text(report, encoding="utf-8")
    verification_path = analysis / "matlab_verification.json"
    verification = read_json(verification_path) if verification_path.is_file() else None
    summary = dict(status="COMPLETED", input_audit=audit, layout_qa=qa, solver_calls=0,
                   adopted=handoff, matlab=data["summary"], vnote_lint=lint_vnote(report), figures_generated=not no_figures)
    summary.update(trajectory_audit=data["trajectory_audit"], geometry_audit=audit_geometry_reference(source), matlab_verification=verification)
    checkcode_path = analysis / "matlab_checkcode.json"
    if checkcode_path.is_file():
        checkcode = read_json(checkcode_path)
        require(checkcode["warnings"] == 0, "MATLAB静态检查存在告警")
        checkcode["status"] = "PASSED"
        write_json(checkcode_path, checkcode)
        summary["matlab_checkcode"] = checkcode
    write_json(analysis / "analysis_summary.json", summary)
    (analysis / "文件说明.txt").write_text("ma37b_rt_base_fixed_opt_report.md：研究报告，嵌入五张300 DPI论文图。\nx_b_star_rt_candidate.json：固定几何、4000kg质量站位、结构厚度[7,7,7,5]mm、控制与变构域交接。\nanalysis_summary.json：本轮输入核验、采用结果、图版QA与状态。\n五张fig_rt_base_*.png：融合验证、优化站位、精确外形、俯仰与三通道滚转响应。\nmatlab_summary.json：正式MATLAB阶段状态与逐Ma指标。\n", encoding="utf-8")
    task_notes = [
        "最终采用任务：MA37B_RT_Base_fixed_4d_optimization；状态：15s滚转收敛优化后的正式本地计算与后处理完成。",
        "采用算例：Adopted_RT_Knee；网格：新版12区7407节点/14810三角面；本轮解析映射复用。",
        "数值设置：117 UK、既有五种子各方法4000评价、RK4步长0.002s、统一15s响应；回放误差阈值1e-10。",
        "方向舵：源参考点横航向奇线性、纵向偶二次，15deg正侧割线幅度保持；分别做三维力矩转移。",
        "控制搜索：全部对数权重候选钳位；q_beta下界1；加入12组高马赫阻尼种子与5轮坐标精搜。",
        "品质：纯俯仰横航向峰值均小于0.1deg；滚转8s保持与15s归零误差均不超过3%，超调不超过10%。",
        "Ma12专项：t90不超过4s、超调不超过2%、8s误差不超过1.5%、15s残差不超过0.08deg、侧滑不超过1.2deg，零饱和。",
        "报告：results_analysis/ma37b_rt_base_fixed_opt_report.md",
        "入口：复用optimization.mat调用rt_selection -> run_ma37b_rt_base_fixed_opt.py；全流程入口仍为run_rt_base_fixed_opt.m。",
        "来源RT_DOE_Base_61：305行CBAERO/FastPanel系数与61行结构数据，读取核对。",
        "来源RT_Base_Fluent_5Mach_6states：80行系数与480状态manifest，读取核对。",
        "来源sculptor/MA37B_Base_New_RudderTwist：控制体和表面网格，读取用于外形解析重建。",
        "stage1_multifidelity：本轮完整复用21项融合模型、独立验证与305行预测。",
        "stage2_4d_kriging：本轮完整复用117 UK、40000评次、参考升阻比、端到端LOO及静态代表点。",
        "stage3_r1_3ch_selection：本轮重新完成全部代表点、Knee站位扫描、三通道优选与15s轨迹。",
        "results_analysis：更新五张300 DPI图、研究报告、交接与核验摘要。来源历史输出本轮只读。",
        "外部求解器调用0；未新建原生求解输入。",
    ]
    (Path(root) / "任务说明.txt").write_text("\n".join(task_notes) + "\n", encoding="utf-8")
    for folder, description in [("stage1_multifidelity", "融合模型MAT、105项留出误差、305行校正系数与逐构型残差；导数每rad。"),
                                ("stage2_4d_kriging", "117 UK精度、端到端LOO、40000行评次、Pareto前沿与静态代表点；几何mm、站位m。"),
                                ("stage3_r1_3ch_selection", "三通道指标、站位扫描、控制器MAT、传输零点及15s轨迹；轨迹rad与rad/s。")]:
        notes = Path(root) / folder / "文件说明.txt"
        if folder == "stage3_r1_3ch_selection" or not notes.is_file():
            notes.write_text(description + "\n", encoding="utf-8")
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS, help="固定父级结果目录；默认本任务专属output目录")
    parser.add_argument("--run-matlab", action="store_true", help="先正式运行本地MATLAB计算")
    parser.add_argument("--matlab", default="matlab", help="MATLAB可执行文件或PATH命令；默认matlab")
    parser.add_argument("--smoke-mode", action="store_true", help="仅与--run-matlab合用：小预算冒烟，不生成采用交接")
    parser.add_argument("--no-figures", action="store_true", help="跳过图版绘制，仍核验并输出报告与JSON")
    return parser


def main(argv=None):
    parser = build_parser(); args = parser.parse_args(argv)
    if args.smoke_mode and not args.run_matlab:
        parser.error("--smoke-mode仅可与--run-matlab合用")
    try:
        if args.run_matlab:
            audit_inputs()
            executable = shutil.which(args.matlab)
            require(executable is not None, f"MATLAB不可执行：{args.matlab}")
            quote = lambda value: str(value).replace("'", "''")
            code = f"addpath('{quote(PROJECT / 'matlab/rt_base_opt')}'); "
            if args.smoke_mode:
                code += "verify_rt_base_fixed_opt;"
            else:
                code += f"run_rt_base_fixed_opt(struct('output_dir','{quote(args.results_dir.resolve())}'));"
            subprocess.run([executable, "-batch", code], check=True, cwd=PROJECT)
            if args.smoke_mode:
                return 0
        result = postprocess(args.results_dir, args.no_figures)
        print(json.dumps(dict(status=result["status"], results_dir=str(args.results_dir), figures=len(result["layout_qa"])), ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"RT_BASE_FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
