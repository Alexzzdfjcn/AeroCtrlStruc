"""Independent SciPy CARE, return-ratio margins and vectorized 18-state RK4 audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov, eigvals
from scipy.optimize import brentq, linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "output/MA37B_Base_rigid_r1_closed_loop/results_analysis"
BODY = np.array([3, 4, 5, 6, 7, 9, 10, 11])


def design(c, cfg, key="design"):
    """Solve in physical Bryson coordinates, then return SI gains and 14-state loop."""
    r, d = c["record"], c[key]
    a = np.asarray(r["metrics"]["A"])[np.ix_(BODY, BODY)]
    b = np.asarray(r["metrics"]["B"])[BODY]
    track = np.zeros((2, 8)); track[0, 4] = track[1, 3] = 1
    a10 = np.block([[a, np.zeros((8, 2))], [-track, np.zeros((2, 2))]])
    b10 = np.vstack((b, np.zeros((2, 3))))
    angles = np.deg2rad(cfg["attitude_scales_deg"])
    sx = np.r_[np.full(3, cfg["velocity_scale_fraction"] * r["P"]["speed0"]), angles,
               np.deg2rad(cfg["angular_rate_scales_deg_s"]), angles[::-1] * cfg["integral_time_scale_s"]]
    su = np.r_[np.deg2rad(cfg["control_scales_deg"]), cfg["thrust_scale_fraction"] * r["trim"]["thrust"]]
    an, bn = a10 * sx[None, :] / sx[:, None], b10 * su[None, :] / sx[:, None]
    xc = d["xc"]
    q = np.diag([1, 1, 1, xc["attitude"], xc["attitude"], 1, 1, 1, xc["integral"], xc["integral"]])
    rr = np.eye(3) * xc["input"]
    s = solve_continuous_are(an, bn, q, rr)
    for _ in range(2):
        kn = np.linalg.solve(rr, bn.T @ s)
        residual = an.T @ s + s @ an - s @ bn @ kn + q
        s += solve_continuous_lyapunov((an-bn@kn).T, -residual)
        s = (s+s.T)/2
    kn = np.linalg.solve(rr, bn.T @ s)
    k = kn * su[:, None] / sx[None, :]
    residual = an.T @ s + s @ an - s @ bn @ kn + q
    care = np.linalg.norm(residual) / max(1, np.linalg.norm(an.T @ s) + np.linalg.norm(s @ an) + np.linalg.norm(q))
    wn = 2 * np.pi * cfg["actuator_frequency_hz"]
    ao, bc = np.zeros((14, 14)), np.zeros((14, 3))
    ao[:10, :10] = a10; ao[:8, 10] = b[:, 0]; ao[:8, 12] = b[:, 1]
    ao[10:12, 10:12] = [[0, 1], [-wn**2, -2 * cfg["actuator_damping"] * wn]]
    ao[12:14, 12:14] = ao[10:12, 10:12]
    bc[:8, 2] = b[:, 2]; bc[11, 0] = bc[13, 1] = wn**2
    k14 = np.column_stack((k, np.zeros((3, 4))))
    return k, ao - bc @ k14, ao, bc, k14, care


def margins(ao, bc, k14):
    """Break one input loop with the other two closed; find every transverse crossing."""
    grid = np.geomspace(1e-7, 1e6, 6000)
    gm, pm, details = [], [], []
    acl = ao - bc @ k14
    for j in range(3):
        ab = acl + np.outer(bc[:, j], k14[j])
        # Batched direct resolvent, independent of MATLAB allmargin's algorithm.
        response = np.linalg.solve(1j * grid[:, None, None] * np.eye(14) - ab, np.broadcast_to(bc[:, j], (len(grid), 14))) @ k14[j]
        def value(w):
            return k14[j] @ np.linalg.solve(1j * w * np.eye(14) - ab, bc[:, j])
        gains, phases, wg, wp = [], [], [], []
        for ix in np.flatnonzero(response[:-1].imag * response[1:].imag < 0):
            w = brentq(lambda z: value(z).imag, grid[ix], grid[ix + 1], xtol=1e-12)
            v = value(w)
            if v.real < 0:
                gains.append(1 / abs(v)); wg.append(w)
        mod = np.abs(response) - 1
        for ix in np.flatnonzero(mod[:-1] * mod[1:] < 0):
            w = brentq(lambda z: abs(value(z)) - 1, grid[ix], grid[ix + 1], xtol=1e-12)
            phases.append((180 + np.angle(value(w), deg=True) + 180) % 360 - 180); wp.append(w)
        gm.append(min(np.abs(20 * np.log10(gains)), default=np.inf))
        pm.append(min(np.abs(phases), default=np.inf))
        details.append({"gain_margins": gains, "phase_margins_deg": phases, "gm_frequency_rad_s": wg, "pm_frequency_rad_s": wp})
    return np.array(gm), np.array(pm), details


def command(t, trial, cfg):
    a, b, c, d = cfg["command_times_s"]
    fraction = 0.0
    if a <= t < b: fraction = (1 - np.cos(np.pi * (t-a)/(b-a))) / 2
    elif b <= t < c: fraction = 1.0
    elif c <= t < d: fraction = (1 + np.cos(np.pi * (t-c)/(d-c))) / 2
    result = np.zeros((len(trial), 2))
    result[trial == 0, 0] = np.deg2rad(cfg["pitch_command_deg"]) * fraction
    result[trial == 1, 1] = np.deg2rad(cfg["roll_command_deg"]) * fraction
    return result


def project(y, cfg):
    y = y.copy(); lim = np.deg2rad([cfg["elevator_position_limit_deg"], cfg["aileron_position_limit_deg"]])
    y[:, [12, 14]] = np.clip(y[:, [12, 14]], -lim, lim)
    rate = np.deg2rad(cfg["actuator_rate_limit_deg_s"])
    y[:, [13, 15]] = np.clip(y[:, [13, 15]], -rate, rate)
    stop = (np.abs(y[:, [12, 14]]) >= lim) & (y[:, [12, 14]] * y[:, [13, 15]] > 0)
    y[:, [13, 15]] = np.where(stop, 0, y[:, [13, 15]])
    return y


def pack(cases, cfg):
    ps = [c["record"]["P"] for c in cases]; ts = [c["record"]["trim"] for c in cases]
    p = {f: np.asarray([v[f] for v in ps], dtype=float) for f in
         ["mass", "rho", "soundSpeed", "g", "C0", "angleGain", "controlGain", "Ibody", "forceScale", "momentScale", "armBody", "speed0"]}
    p["invI"] = np.linalg.inv(p["Ibody"])
    p["xtrim"] = np.asarray([v["x"] for v in ts]); p["utrim"] = np.asarray([v["u"] for v in ts])
    p["K"] = np.asarray([design(c, cfg)[0] for c in cases])
    return p


def rhs(t, y, p, cfg, trial):
    pos = y[:, [12, 14]]; rate = y[:, [13, 15]]
    delta = y[:, BODY] - p["xtrim"][:, BODY]
    err = command(t, trial, cfg) - delta[:, [4, 3]]
    raw = p["utrim"] - np.einsum("nij,nj->ni", p["K"], np.column_stack((delta, y[:, 16:18])))
    lim = np.deg2rad([cfg["elevator_position_limit_deg"], cfg["aileron_position_limit_deg"]])
    cmd = raw.copy(); cmd[:, :2] = np.clip(raw[:, :2], -lim, lim)
    cmd[:, 2] = np.clip(raw[:, 2], 0, 2*p["utrim"][:, 2])
    wn = 2*np.pi*cfg["actuator_frequency_hz"]
    acc = wn**2*(cmd[:, :2]-pos)-2*cfg["actuator_damping"]*wn*rate
    hitpos = (np.abs(pos) >= lim-1e-12) & (pos*rate > 0)
    hitrate = (np.abs(rate) >= np.deg2rad(cfg["actuator_rate_limit_deg_s"])-1e-12) & (rate*acc > 0)
    vel = np.where(hitpos, 0, rate)
    acc = np.where(hitrate | (hitpos & (pos*acc > 0)), 0, acc)
    blocked = raw-cmd
    blocked[:, :2] += (hitrate & ((raw[:, :2]-pos)*rate > 0))*(raw[:, :2]-pos)
    freeze = np.any((-p["K"][:, :, 8:10]*err[:, None, :])*blocked[:, :, None] > 1e-12, axis=1)
    integral = np.where(freeze, 0, err)
    v, omega = y[:, 3:6], y[:, 9:12]
    phi, theta, psi = y[:, 6], y[:, 7], y[:, 8]
    cp, sp, ct, st, cy, sy = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    speed = np.linalg.norm(v, axis=1)
    alpha = np.arctan2(v[:, 2], v[:, 0]); beta = np.arcsin(v[:, 1]/speed)
    coeff = p["C0"] + np.einsum("nij,nj->ni", p["angleGain"], np.column_stack((alpha, beta))) + np.einsum("nij,nj->ni", p["controlGain"], pos)
    qbar = .5*p["rho"]*speed**2
    force = qbar[:, None]*np.einsum("nij,nj->ni", p["forceScale"], coeff)
    moment = qbar[:, None]*np.einsum("nij,nj->ni", p["momentScale"], coeff) + np.cross(p["armBody"], force)
    acceleration = force/p["mass"][:, None] + p["g"][:, None]*np.column_stack((-st, sp*ct, cp*ct)) - np.cross(omega, v)
    acceleration[:, 0] += cmd[:, 2]/p["mass"]
    rpos = np.column_stack((ct*cy*v[:, 0]+(sp*st*cy-cp*sy)*v[:, 1]+(cp*st*cy+sp*sy)*v[:, 2],
                           ct*sy*v[:, 0]+(sp*st*sy+cp*cy)*v[:, 1]+(cp*st*sy-sp*cy)*v[:, 2],
                           -st*v[:, 0]+sp*ct*v[:, 1]+cp*ct*v[:, 2]))
    euler = np.column_stack((omega[:, 0]+sp*np.tan(theta)*omega[:, 1]+cp*np.tan(theta)*omega[:, 2],
                            cp*omega[:, 1]-sp*omega[:, 2], (sp*omega[:, 1]+cp*omega[:, 2])/ct))
    angular = np.einsum("nij,nj->ni", p["invI"], moment-np.cross(omega, np.einsum("nij,nj->ni", p["Ibody"], omega)))
    dy = np.column_stack((rpos, acceleration, euler, angular, vel[:, 0], acc[:, 0], vel[:, 1], acc[:, 1], integral))
    flags = np.column_stack((np.abs(raw[:, :2]) >= lim, hitrate, (raw[:, 2] <= 0) | (raw[:, 2] >= 2*p["utrim"][:, 2]), freeze))
    return dy, cmd[:, 2], flags


def simulate(cases, cfg):
    """Two trials per core case, vectorized across trials without sharing dynamics."""
    duplicated = [c for c in cases for _ in range(2)]; p = pack(duplicated, cfg)
    trial = np.tile([0, 1], len(cases)); dt = cfg["dt_s"]
    time = np.arange(round(cfg["duration_s"]/dt)+1)*dt
    y = np.column_stack((p["xtrim"], p["utrim"][:, 0], np.zeros(len(trial)), p["utrim"][:, 1], np.zeros((len(trial), 3))))
    states = np.empty((len(time), len(trial), 18)); states[0] = project(y, cfg)
    for j, t in enumerate(time[:-1]):
        y = states[j]; k1 = rhs(t, y, p, cfg, trial)[0]
        k2 = rhs(t+dt/2, project(y+dt*k1/2, cfg), p, cfg, trial)[0]
        k3 = rhs(t+dt/2, project(y+dt*k2/2, cfg), p, cfg, trial)[0]
        k4 = rhs(t+dt, project(y+dt*k3, cfg), p, cfg, trial)[0]
        states[j+1] = project(y+dt*(k1+2*k2+2*k3+k4)/6, cfg)
    commands = np.asarray([command(t, trial, cfg) for t in time])
    thrust = np.empty(states.shape[:2]); flags = np.empty((*states.shape[:2], 7), dtype=bool)
    for j, t in enumerate(time):
        _, thrust[j], flags[j] = rhs(t, states[j], p, cfg, trial)
    return time, states, commands, thrust, flags, p


def metrics(time, states, cmd, thrust, flags, p, cfg):
    attitudes = states[:, :, [7, 6]]-p["xtrim"][:, [7, 6]]
    amplitude = np.deg2rad([cfg["pitch_command_deg"], cfg["roll_command_deg"]])
    j = np.sqrt(np.trapz((cmd-attitudes)**2, time, axis=0)/time[-1])/amplitude
    peaks = np.rad2deg(np.max(np.abs(states[:, :, 12:16]), axis=0))
    beta = np.arcsin(states[:, :, 4]/np.linalg.norm(states[:, :, 3:6], axis=2))
    values = np.column_stack((j[np.arange(len(j)), np.tile([0, 1], len(j)//2)], peaks, np.rad2deg(np.max(np.abs(beta), axis=0))))
    names = ["J_active", "elevator_peak_deg", "elevator_rate_peak_deg_s", "aileron_peak_deg", "aileron_rate_peak_deg_s", "beta_peak_deg"]
    return [dict(zip(names, row)) for row in values]


def scalar_values(x):
    return np.array([np.inf if v is None else v for v in x], dtype=float)


def verify(data):
    cfg, cases = data["cfg"], data["cases"]
    linear_rows, all_margins = [], []
    for i, c in enumerate(cases):
        k, acl, ao, bc, k14, care = design(c, cfg)
        gm, pm, raw = margins(ao, bc, k14)
        target = np.asarray(c["design"]["polePairs"]); target = target[:, 0]+1j*target[:, 1]
        poles = eigvals(acl); ix, iy = linear_sum_assignment(np.abs(poles[:, None]-target[None, :]))
        kd = float(np.max(np.abs(k-np.asarray(c["design"]["K"]))))
        pd = float(np.max(np.abs(poles[ix]-target[iy])))
        gref, pref = scalar_values(c["design"]["GM_dB"]), scalar_values(c["design"]["PM_deg"])
        ge = float(np.max(np.abs(gm[np.isfinite(gref)]-gref[np.isfinite(gref)]), initial=0))
        pe = float(np.max(np.abs(pm[np.isfinite(pref)]-pref[np.isfinite(pref)]), initial=0))
        assert np.array_equal(np.isinf(gm), np.isinf(gref)) and np.array_equal(np.isinf(pm), np.isinf(pref))
        assert pd < 1e-8 and kd < 1e-8, (i, kd, pd)
        # R2026b allmargin uses 1e-3 relative crossing tolerance (installed source).
        assert ge < .02 and pe < .01, (i, ge, pe)
        ae = float(np.max(np.abs(acl-np.asarray(c["design"]["A_cl_14"]))))
        linear_rows.append({"case_id": c["record"]["case_id"], "Mach": c["record"]["Mach"], "K_abs_error": kd,
                            "pole_abs_error": pd, "Acl_abs_error": ae, "GM_abs_error_db": ge, "PM_abs_error_deg": pe, "CARE_relative_residual": care})
        all_margins.append(raw)
        print(f"SciPy linear {i+1:02}/{len(cases)} K={kd:.3g} pole={pd:.3g} GM={ge:.3g} PM={pe:.3g}", flush=True)
    import pandas as pd
    pd.DataFrame(linear_rows).to_csv(OUT/"r1_python_linear_comparison.csv", index=False, encoding="utf-8-sig")
    time, states, cmd, thrust, flags, p = simulate(cases[:20], cfg)
    m = metrics(time, states, cmd, thrust, flags, p, cfg)
    rows = []
    for i, c in enumerate(cases[:20]):
        for j, trial in enumerate(["pitch", "roll"]):
            row = {"case_id": c["record"]["case_id"], "Mach": c["record"]["Mach"], "trial": trial}
            for key, value in m[2*i+j].items():
                error = abs(value-c[trial][key]); row[key] = value; row[key+"_abs_error"] = error
                assert error < (2e-5 if "rate" in key else 2e-7), (row, key)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"r1_python_nonlinear_comparison.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(OUT/"r1_python_core_trajectories.npz", time=time, states=states, commands=cmd, thrust=thrust, flags=flags)
    group_errors = []
    for g in range(4):
        pyjc = sum(cfg["condition_weights"][k]*.5*(m[10*g+2*k]["J_active"]+m[10*g+2*k+1]["J_active"]) for k in range(5))
        matjc = sum(cfg["condition_weights"][k]*cases[5*g+k]["case_summary"]["J_Ck"] for k in range(5))
        group_errors.append(abs(pyjc-matjc))
    result = {"status": "PASS", "linear_cases": len(cases), "nonlinear_cases": 20, "nonlinear_trials": 40,
              "max_gain_abs_error": max(r["K_abs_error"] for r in linear_rows),
              "max_pole_abs_error": max(r["pole_abs_error"] for r in linear_rows),
              "max_GM_abs_error_db": max(r["GM_abs_error_db"] for r in linear_rows),
              "max_PM_abs_error_deg": max(r["PM_abs_error_deg"] for r in linear_rows),
              "max_group_JC_abs_error": max(group_errors),
              "max_nonlinear_errors": {key: max(row[key+"_abs_error"] for row in rows) for key in m[0]},
              "margin_search_rad_s": [1e-7, 1e6], "margin_grid_points": 6000,
              "all_margins": all_margins}
    write_json(OUT/"r1_python_validation.json", result)
    return result


def plots(data):
    os.environ["MPLCONFIGDIR"] = str(OUT/".matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10,
                         "axes.titlesize": 11, "figure.dpi": 120, "savefig.dpi": 300, "lines.linewidth": 1.6})
    cases, cfg = data["cases"], data["cfg"]
    xpos = cases[15]["record"]["x_ns_m"]
    labels = ["0号·BH1·Fluent", "55号·BH1·Fluent", f"55号·{xpos:.4f} m·Fluent", f"新版Knee·{xpos:.4f} m·代理"]
    colors = ["#2864ae", "#dd8634", "#258b73", "#b14f87"]
    mach = [.6, 1.4, 4, 8, 12]; xx = np.arange(5)
    def finish(fig, name):
        fig.savefig(OUT/name, dpi=300, facecolor="white"); plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for g in range(4):
        cs = cases[g*5:g*5+5]
        fields = [[c["design"]["sigmaMax"] for c in cs], [min(scalar_values(c["design"]["GM_dB"])) for c in cs],
                  [min(scalar_values(c["design"]["PM_deg"])) for c in cs], [c["case_summary"]["static_margin"] for c in cs]]
        for a, values in zip(ax.flat, fields): a.plot(xx, values, "o-", color=colors[g], label=labels[g])
    titles = ["14状态闭环最大极点实部", "三输入最近幅值裕度", "三输入最近相角裕度", "严格1g配平静裕度"]
    for a, title, ylabel in zip(ax.flat, titles, ["实部 / (1/s)", "GM / dB", "PM / °", "静裕度 / 1"]):
        a.set(title=title, ylabel=ylabel, xlabel="Ma", xticks=xx, xticklabels=mach); a.grid(alpha=.25)
    ax[0, 0].axhline(0, color="black", ls="--", lw=1)
    ax[0, 1].axhline(6, color="black", ls="--", lw=1)
    ax[1, 0].axhline(45, color="black", ls="--", lw=1)
    fig.legend(labels, loc="outside upper center", ncol=2, frameon=False)
    finish(fig, "fig1_r1_stability_and_margins.png")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    keys = ["J_Ck", "elevator_peak_deg", "aileron_peak_deg", "elevator_rate_peak_deg_s", "aileron_rate_peak_deg_s", "beta_peak_deg"]
    titles = ["归一化跟踪目标 JＣ,k", "升降舵峰值 / °（限值20°）", "副翼峰值 / °（限值10°）", "升降舵舵速 / (°/s)（限值60）", "副翼舵速 / (°/s)（限值60）", "侧滑绝对峰值 / °"]
    for g in range(4):
        for a, key in zip(ax.flat, keys): a.plot(xx, [c["case_summary"][key] for c in cases[5*g:5*g+5]], "o-", color=colors[g], label=labels[g])
    for a, title in zip(ax.flat, titles):
        a.set(title=title, xlabel="Ma", xticks=xx, xticklabels=mach); a.grid(alpha=.25)
    fig.legend(labels, loc="outside upper center", ncol=2, frameon=False)
    finish(fig, "fig2_r1_tracking_and_actuator_summary.png")
    z = np.load(OUT/"r1_python_core_trajectories.npz"); time, states, cmd = z["time"], z["states"], z["commands"]
    fig, ax = plt.subplots(3, 4, figsize=(17, 10), layout="constrained")
    for col, (condition, trial) in enumerate([(1, 0), (1, 1), (4, 0), (4, 1)]):
        for g in range(4):
            index = 2*(5*g+condition)+trial; r = cases[5*g+condition]["record"]
            response = np.rad2deg(states[:, index, 7 if trial==0 else 6]-r["trim"]["x"][7 if trial==0 else 6])
            beta = np.rad2deg(np.arcsin(states[:, index, 4]/np.linalg.norm(states[:, index, 3:6], axis=1)))
            ax[0, col].plot(time, response, color=colors[g], label=labels[g])
            ax[1, col].plot(time, np.rad2deg(states[:, index, 12 if trial==0 else 14]), color=colors[g])
            ax[2, col].plot(time, beta, color=colors[g])
        ax[0, col].plot(time, np.rad2deg(cmd[:, index, trial]), "k--", lw=1, label="姿态指令")
        ax[0, col].set_title(f"Ma {mach[condition]} · {'俯仰' if trial==0 else '滚转'}试验")
        for row, ylabel in enumerate(["Δθ / °" if trial==0 else "Δφ / °", "δe / °" if trial==0 else "δa / °", "β / °"]):
            ax[row, col].set(xlabel="时间 / s", ylabel=ylabel, xlim=(0, 15)); ax[row, col].grid(alpha=.25)
    handles, labs = ax[0, 0].get_legend_handles_labels(); fig.legend(handles, labs, loc="outside upper center", ncol=5, frameon=False)
    finish(fig, "fig3_r1_time_responses_critical_machs.png")
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    groups = sorted(range(3, len(cases)//5), key=lambda g: cases[5*g]["record"]["x_ns_m"])
    xs = [cases[5*g]["record"]["x_ns_m"] for g in groups]
    for condition in range(5):
        cs = [cases[5*g+condition] for g in groups]
        values = [[c["case_summary"]["J_Ck"] for c in cs], [min(scalar_values(c["design"]["GM_dB"])) for c in cs],
                  [min(scalar_values(c["design"]["PM_deg"])) for c in cs], [c["case_summary"]["static_margin"] for c in cs],
                  [c["case_summary"]["beta_peak_deg"] for c in cs], [c["case_summary"]["elevator_peak_deg"] for c in cs]]
        for a, v in zip(ax.flat, values): a.plot(xs, v, "o-", label=f"Ma {mach[condition]}")
    for a, title in zip(ax.flat, ["跟踪目标 JＣ,k", "最近幅值裕度 / dB", "最近相角裕度 / °", "严格1g静裕度 / 1", "侧滑峰值 / °", "升降舵绝对峰值 / °"]):
        a.set(title=title, xlabel="非结构质量位置 x_ns / m", xticks=xs)
        a.set_xticklabels([f"{v:.4f}" for v in xs], rotation=35, ha="right")
        a.grid(alpha=.25)
    ax[0, 1].axhline(6, color="black", ls="--", lw=1); ax[0, 2].axhline(45, color="black", ls="--", lw=1)
    ax[1, 2].axhline(20, color="black", ls="--", lw=1)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
    finish(fig, "fig4_r1_knee_xns_sensitivity.png")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_report(data, validation):
    import pandas as pd
    cfg, cases = data["cfg"], data["cases"]
    table_cases = pd.read_csv(OUT/"r1_case_summary.csv")
    trials = pd.read_csv(OUT/"r1_trial_metrics.csv")
    objectives = pd.read_csv(OUT/"r1_group_objectives.csv")
    half = pd.read_csv(OUT/"r1_step_halving.csv")
    def table(headers, values):
        def cell(value):
            if isinstance(value, (float, np.floating)):
                return f"{value:.8g}" if np.isfinite(value) else ("∞" if np.isinf(value) else "未达到")
            return str(value).replace("|", "/")
        values = list(values)
        assert values and all(len(row) == len(headers) for row in values)
        return "\n".join(["| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)] +
                         ["| "+" | ".join(cell(v) for v in row)+" |" for row in values])
    stable = sum(c["design"]["sigmaMax"] < -cfg["pole_tolerance_per_s"] for c in cases)
    margins_ok = sum(bool(c["design"]["marginPass"]) for c in cases)
    finite = int(trials.finite.sum()); bounded = int(trials.bounded.sum()); unsaturated = int(trials.no_saturation.sum())
    settled = int((trials.settling_hold_s.notna() & trials.settling_return_s.notna()).sum())
    tuned = sum(c["tuning_attempted"] for c in cases)
    x = data["source_checks"]["knee_x"]
    lines = ["# R1 五工况刚性闭环预检（2026-12-02刷新）", "",
        f"共{len(cases)//5}组、{len(cases)}个严格1g工况、{len(trials)}次非线性姿态试验；闭环负增长{stable}/{len(cases)}，GM/PM目标通过{margins_ok}/{len(cases)}，有限/有界/无饱和分别为{finite}/{bounded}/{unsaturated}。",
        f"保持平台和回零窗口均达到并持续保持±2%调节带的试验数为{settled}/{len(trials)}。本次稳定性与裕度检查不能代替跟踪品质验收；触发有限网格整定的工况数为{tuned}。", "",
        "## 输入与共同方法", "",
        "五组(H km, Ma, n_z)为(5,0.6,1)、(13,1.4,1)、(29,4,1)、(44,8,0.89)、(52,12,0.75)。载荷参考保持源n_z，控制平衡统一严格1g、理想过质心机体X向推力。15项定常气动、全部零角速度导数、理想测量及固定大气的模型定义保持不变。",
        "0号/55号气动直接取本轮predictions_and_residuals.csv的原生Fluent列，Ma12已采用80/80监控收敛来源；质量及完整惯量取各自结构JSON。Knee采用本轮87模型预测的气动、质量、质心及惯量。所有方案增加4000 kg非结构质量，用相同三维Steiner合成和气动力矩迁移。",
        f"新版Knee为({x[0]:.15g}, {x[1]:.15g}, {x[2]:.15g}) mm，最优x_ns={x[3]:.15g} m。敏感性档位完整保留原五档并纳入此新位置。R1中Knee始终指新版代理几何；已有原生Fluent的旧Knee物理几何在阶段2B另行同点回代。",
        "10态Bryson LQI含8本体状态及2个姿态积分；接入20 Hz、阻尼比0.70二阶作动器形成14态线性闭环。非线性RK4为18态，dt=0.002 s、15 s，俯仰/滚转指令分别2°/5°，沿用1/1.5/8/8.5 s平滑指令。升降舵20°、副翼10°、舵速60°/s；GM/PM工程参考目标6 dB/45°。相同规则逐点设计，有限整定预算按原配置执行。", "",
        "## 表1 核心方案与质量位置", ""]
    lines += [table(["方案", "x_ns/m", "总质量/kg", "总CG X/m", "气动/结构来源"],
        ([cases[5*g]["record"]["case_id"], cases[5*g]["record"]["x_ns_m"], cases[5*g]["record"]["P"]["mass"],
          cases[5*g]["record"]["P"]["cgBasic"][0], cases[5*g]["record"]["source"]] for g in range(4))), "",
        "## 表2 核心方案五工况的两种配平", "",
        table(["方案", "Ma", "源n_z", "载荷α/deg", "载荷δe/deg", "严格1g α/deg", "严格1g δe/deg"],
              table_cases.iloc[:20][["case_id","Mach","source_n_z","load_alpha_deg","load_elevator_deg","strict_1g_alpha_deg","strict_1g_elevator_deg"]].values), "",
        "## 表3 核心方案的闭环与执行器结果", "",
        table(["方案", "Ma", "σmax/(1/s)", "最小GM/dB", "最小PM/deg", "J_C,k", "δe峰值/deg", "δa峰值/deg", "β峰值/deg"],
              ([r.case_id,r.Mach,r.sigma_max_per_s,min(r.GM_e_db,r.GM_a_db,r.GM_T_db),min(r.PM_e_deg,r.PM_a_deg,r.PM_T_deg),
                r.J_Ck,r.elevator_peak_deg,r.aileron_peak_deg,r.beta_peak_deg] for r in table_cases.iloc[:20].itertuples())), "",
        "## 表4 五工况等权跟踪目标与整定对照", "",
        table(["方案", "组号", "默认J_C", "整定后J_C"], objectives[["case_id","group","J_C","tuned_J_C"]].values), "",
        "未触发整定的行保留默认值，不能把相同数值解释为整定收益。J_C为两种姿态试验归一化RMS目标的逐工况均值，再按五工况等权求和。", "",
        "## 表5 新版Knee全部质量位置的同几何敏感性", "",
        table(["x_ns/m", "Ma", "静裕度", "J_C,k", "β峰值/deg", "δe峰值/deg", "σmax/(1/s)"],
              table_cases.iloc[15:].sort_values(["x_ns_m","Mach"])[["x_ns_m","Mach","static_margin","J_Ck","beta_peak_deg","elevator_peak_deg","sigma_max_per_s"]].values), "",
        "上述位置差异属于同一新版代理几何的质量布置效应；旧实算几何的Native Fluent在阶段2B使用相同三档另报。最终位置在验收后由用户确定，本轮不冻结x_b*。", "",
        "## 表6 独立复核与步长检查", ""]
    checks = [["独立线性模型数", validation["linear_cases"]], ["独立非线性工况/试验数", f"{validation['nonlinear_cases']}/{validation['nonlinear_trials']}"],
              ["增益最大绝对差", validation["max_gain_abs_error"]], ["极点最大绝对差/(1/s)", validation["max_pole_abs_error"]],
              ["GM最大绝对差/dB", validation["max_GM_abs_error_db"]], ["PM最大绝对差/deg", validation["max_PM_abs_error_deg"]],
              ["五工况J_C最大绝对差", validation["max_group_JC_abs_error"]], ["半步J最大绝对差", float(half.J_abs_difference.max())],
              ["半步升降舵峰值最大差/deg", float(half.elevator_peak_difference_deg.max())]]
    lines += [table(["检查量", "本次结果"], checks), "",
        "独立SciPy使用物理Bryson坐标求CARE，并匹配全部14个闭环根；GM/PM由1e−7至1e6 rad/s网格和Brent交越求根核对，允许差0.02 dB/0.01°。20个核心工况的40次非线性试验独立重积分，J/舵角/β允许绝对差2e−7，舵速2e−5°/s。MATLAB另对4核心组Ma1.4/Ma12共16次试验作0.001 s半步抽检。", "",
        "## 图件与适用范围", "",
        "![稳定性和裕度](fig1_r1_stability_and_margins.png)", "![跟踪及执行器](fig2_r1_tracking_and_actuator_summary.png)",
        "![关键Mach时域](fig3_r1_time_responses_critical_machs.png)", "![质量位置敏感性](fig4_r1_knee_xns_sensitivity.png)", "",
        "四图均为300 DPI。当前负增长、经典裕度与有限输入无饱和只支持本次刚性静气动模型的预检结论；未辨识真实动阻尼，未进行非定常气动、ASE或连续飞行域验证。上游Ma12仍有3项留出R²为负，代理LOO不能替代独立高保真误差检查。Nastran/CBAERO/Sculptor/Pointwise/Fluent/SSH本轮调用均0。"]
    assert sum(line.startswith("## 表") for line in lines) == 6
    (OUT/"r1_closed_loop_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    summary = json.loads((OUT/"analysis_summary.json").read_text(encoding="utf-8"))
    summary.update(independent_validation=validation, report_status="WRITTEN_PENDING_VISUAL_AND_SCOPE_CHECK",
                   case_count=len(cases), trial_count=len(trials), stable_count=stable, margin_pass_count=margins_ok,
                   finite_trial_count=finite, bounded_trial_count=bounded, unsaturated_trial_count=unsaturated,
                   settled_both_windows_trial_count=settled)
    write_json(OUT/"analysis_summary.json", summary)
    (OUT/"文件说明.txt").write_text(
        f"r1_case_summary/r1_tuned_summary.csv：{len(cases)}个严格1g默认/整定工况，角度deg、裕度dB/deg、极点1/s。\n"
        f"r1_trial_metrics.csv：{len(trials)}次非线性试验；r1_group_objectives.csv：五工况等权J_C；r1_step_halving.csv：16次半步抽检。\n"
        "r1_closed_loop_results.mat/validation_data.json：参数、设计与轨迹/指标；r1_python_*：独立CARE/裕度/时域复核及核心轨迹。\n"
        "fig1～fig4：300 DPI PNG；r1_closed_loop_report.md：六张完整数据表、图和结论边界；analysis_summary.json：本次验证状态。\n", encoding="utf-8")


class IndependentTests(unittest.TestCase):
    def test_actuator_hard_limits(self):
        cfg = {"elevator_position_limit_deg": 20, "aileron_position_limit_deg": 10, "actuator_rate_limit_deg_s": 60}
        y = np.zeros((2, 18)); y[:, 12:16] = np.deg2rad([[30, 90, 20, 80], [-30, -90, -20, -80]])
        z = project(y, cfg)
        np.testing.assert_allclose(np.rad2deg(z[:, [12, 14]]), [[20, 10], [-20, -10]])
        np.testing.assert_allclose(z[:, [13, 15]], 0)
        y[:, [12, 14]] = 0; z = project(y, cfg)
        np.testing.assert_allclose(np.abs(np.rad2deg(z[:, [13, 15]])), 60)

    def test_care_and_actuator_closure(self):
        a = np.array([[0., 1.], [0., -1.] ]); b = np.array([[0.], [1.]])
        s = solve_continuous_are(a, b, np.eye(2), np.eye(1)); k = b.T@s
        self.assertLess(np.linalg.norm(a.T@s+s@a-s@b@b.T@s+np.eye(2)), 1e-12)
        ao = np.zeros((14, 14)); ao[:10, :10] = -np.diag(np.arange(1, 11))
        ao[10:12, 10:12] = [[0, 1], [-4, -2]]; ao[12:14, 12:14] = ao[10:12, 10:12]
        bc = np.zeros((14, 3)); bc[11, 0] = bc[13, 1] = 4; bc[0, 2] = 1
        kk = np.zeros((3, 14)); kk[0, :2] = k
        def f(x): return ao@x+bc@(-kk@x)
        h = 1e-5; j = np.column_stack([(f(np.eye(14)[i]*h)-f(-np.eye(14)[i]*h))/(2*h) for i in range(14)])
        np.testing.assert_allclose(j, ao-bc@kk, atol=1e-12)

    def test_rk4_fourth_order_accuracy(self):
        def integrate(dt):
            y=1.
            for _ in range(round(1/dt)):
                k1=-y; k2=-(y+dt*k1/2); k3=-(y+dt*k2/2); k4=-(y+dt*k3)
                y+=dt*(k1+2*k2+2*k3+k4)/6
            return abs(y-np.exp(-1))
        self.assertGreater(integrate(.1)/integrate(.05), 15)
        self.assertLess(integrate(.05), 3e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-tests", action="store_true", help="Run 3 independent unit tests before the complete audit and plotting.")
    group.add_argument("--plot-only", action="store_true", help="Regenerate four figures from existing validation JSON and Python trajectories.")
    args = parser.parse_args()
    if args.run_tests:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(IndependentTests)
        tests=unittest.TextTestRunner(verbosity=2).run(suite)
        if not tests.wasSuccessful(): raise SystemExit(1)
    data=json.loads((OUT/"r1_validation_data.json").read_text(encoding="utf-8"))
    if not args.plot_only:
        validation=verify(data)
        validation["unittest"]={"tests": 3 if args.run_tests else 0, "status": "PASS" if args.run_tests else "NOT_RUN"}
        write_json(OUT/"r1_python_validation.json",validation)
    plots(data)
    if not args.plot_only:
        write_report(data, validation)
    print("R1_SCIPY_DONE: figures generated; visual and scientific report checks remain separate.", flush=True)


if __name__ == "__main__":
    main()
