"""Independent SciPy verification, 300-DPI plots and technical report.

Run from any directory; all paths resolve relative to this repository.
This module never invokes MATLAB or external aerodynamic/structural solvers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.optimize import brentq, linear_sum_assignment
from scipy.spatial import Delaunay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis"
COEF = ["CX0", "CX_alpha", "CX_delta_e", "CZ0", "CZ_alpha", "CZ_delta_e",
        "Cm0", "Cm_alpha", "Cm_delta_e", "CY_beta", "CY_delta_a",
        "Cl_beta", "Cl_delta_a", "Cn_beta", "Cn_delta_a"]


def kernel(a, b, theta):
    d = np.sum(((a[:, None, :] - b[None, :, :]) / np.exp(theta[:3]))**2, axis=2)
    r = np.sqrt(np.maximum(d, 0))
    return (1 + np.sqrt(5)*r + 5*d/3)*np.exp(-np.sqrt(5)*r)


def independent_uk(model, query):
    """Rebuild standardization, GLS, variance and Dubrule inverse from raw X/y."""
    x, y = np.asarray(model["X"]), np.asarray(model["y"])
    mx, sx, my, sy = x.mean(0), x.std(0, ddof=1), y.mean(), y.std(ddof=1)
    if model["constant"]:
        return np.full(len(query), my), np.zeros(len(query)), np.full(len(y), my)
    z = (x-mx)/sx
    f = np.column_stack((np.ones(len(x)), z))
    theta = np.asarray(model["log_theta"])
    r = kernel(z, z, theta) + np.eye(len(x))*np.exp(theta[3])
    cf = cho_factor(r, lower=True)
    rif = cho_solve(cf, f)
    g = f.T @ rif
    ys = (y-my)/sy
    beta = solve(g, rif.T @ ys, assume_a="pos")
    residual = ys-f @ beta
    gamma = cho_solve(cf, residual)
    sigma2 = residual @ gamma/(len(x)-4)
    zq = (np.atleast_2d(query)-mx)/sx
    fq = np.column_stack((np.ones(len(zq)), zq))
    k = kernel(zq, z, theta)
    mean = my+sy*(fq @ beta + k @ gamma)
    u = fq-k @ rif
    variance = 1-np.sum(k*cho_solve(cf, k.T).T, axis=1)+np.sum(u*solve(g, u.T, assume_a="pos").T, axis=1)
    sd = sy*np.sqrt(max(0, sigma2)*np.maximum(0, variance))
    kkt = np.block([[r, f], [f.T, np.zeros((4, 4))]])
    inverse = solve(kkt, np.eye(len(x)+4), assume_a="sym")
    loo = my+sy*(ys-gamma/np.diag(inverse)[:len(x)])
    return mean, sd, loo


def rebuild_inputs(cfg):
    source = pd.read_excel(cfg["workbook"], sheet_name="模型系数").sort_values(["Ma", "外形序号"])
    env = pd.read_excel(cfg["workbook"], sheet_name="参考点系数").sort_values(["Ma", "外形序号"])
    bounds = pd.read_excel(cfg["workbook"], sheet_name="静态导数")
    bounds = bounds[bounds["系数"] == "Cm"].sort_values(["Ma", "外形序号"])
    x = source.iloc[:61][["Lhead", "Hbody", "Wbody"]].to_numpy()
    y = np.zeros((61, 87))
    mass_err, cg_err = 0., 0.
    for i in range(61):
        p = Path(cfg["structure_root"]) / f"MA37B_DOE_Base_New_{i}/structure/results_analysis/mass_properties.json"
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        rows = source[source["外形序号"] == i]
        cg = np.asarray(raw["cg_m"])
        mass_err = max(mass_err, np.max(np.abs(rows["mass (kg)"]-raw["mass_kg"])))
        cg_err = max(cg_err, np.max(np.linalg.norm(rows[["Xref_A (m)", "Yref_A (m)", "Zref_A (m)"]].to_numpy()-cg, axis=1)))
        c = raw["inertia_cg_components_kg_m2"]
        basic = np.array([[c[0], -c[3], -c[4]], [-c[3], c[1], -c[5]], [-c[4], -c[5], c[2]]])
        transform = np.diag([-1, 1, -1])
        body = transform @ basic @ transform
        assert np.linalg.eigvalsh(body).min() > 0
        y[i, :12] = [raw["mass_kg"], cg[0], cg[2], *rows.iloc[0][["Sref (m2)", "Cref (m)", "Bref (m)"]],
                     body[0, 0], body[1, 1], body[2, 2], body[0, 1], body[0, 2], body[1, 2]]
    assert mass_err < 1e-4 and cg_err < 1e-5
    alpha = []
    for k in range(5):
        rows = source.iloc[k*61:(k+1)*61]
        assert np.array_equal(rows[["Lhead", "Hbody", "Wbody"]].to_numpy(), x)
        a = rows["alpha0 (rad)"].median()
        c = rows[COEF].to_numpy().copy()
        c[:, [0, 3, 6]] += c[:, [1, 4, 7]]*(a-rows["alpha0 (rad)"].to_numpy())[:, None]
        y[:, 12+15*k:27+15*k] = c
        alpha.append(a)
    return x, y, np.array(alpha), env, bounds, {"max_mass_error_kg": mass_err, "max_cg_error_m": cg_err}


def shifted_parameters(y, xns, k, data, mns=4000):
    mass0, cgx, cgz, s, cbar, span = y[:6]
    i = y[6:12]
    inertia = np.array([[i[0], i[3], i[4]], [i[3], i[1], i[5]], [i[4], i[5], i[2]]])
    cg0 = np.array([cgx, 0, cgz])
    total = mass0+mns
    cg = (mass0*cg0+mns*np.array([xns, 0, cgz]))/total
    transform = np.diag([-1, 1, -1])
    for m, pos in ((mass0, cg0), (mns, np.array([xns, 0, cgz]))):
        d = transform @ (pos-cg)
        inertia += m*((d @ d)*np.eye(3)-np.outer(d, d))
    coefficients = np.array(y[12+k*15:27+k*15], copy=True)
    dx = cg[0]-cgx
    coefficients[6:9] -= dx/cbar*coefficients[3:6]
    coefficients[13:15] += dx/span*coefficients[9:11]
    cx, cxa, cxde, cz, cza, czde, cm, cma, cmde, cyb, cyda, clb, clda, cnb, cnda = coefficients
    angle = np.array([[cxa, 0], [0, cyb], [cza, 0], [0, clb], [cma, 0], [0, cnb]])
    control = np.array([[cxde, 0], [0, cyda], [czde, 0], [0, clda], [cmde, 0], [0, cnda]])
    a0 = data["alpha"][k]
    c0 = np.array([cx, 0, cz, 0, cm, 0])-angle[:, 0]*a0
    environment = data["env"][k]
    return dict(mass=total, Ibody=inertia, cgBasic=cg, Sref=s, Cref=cbar, Bref=span,
                alphaRef=a0, qReference=data["q"][k], rho=environment[3], speed0=environment[5],
                altitude0=environment[0]*1000, nz=environment[2], angleGain=angle, controlGain=control, C0=c0)


def solve_trim(p, strict=False):
    def elevator(a):
        return -(p["C0"][4]+p["angleGain"][4, 0]*a)/p["controlGain"][4, 0]

    def coeff(a):
        return p["C0"]+p["angleGain"][:, 0]*a+p["controlGain"][:, 0]*elevator(a)

    weight = p["mass"]*9.80665
    qs = p["qReference"]*p["Sref"]

    def residual(a):
        c = coeff(a)
        if strict:
            return qs*c[2]/weight+np.cos(a)
        return qs*(c[0]*np.sin(a)-c[2]*np.cos(a))/(p["nz"]*weight)-1

    grid = np.linspace(np.deg2rad(-89), np.deg2rad(89), 1441)
    de_grid = -(p["C0"][4]+p["angleGain"][4, 0]*grid)/p["controlGain"][4, 0]
    cx_grid = p["C0"][0]+p["angleGain"][0, 0]*grid+p["controlGain"][0, 0]*de_grid
    cz_grid = p["C0"][2]+p["angleGain"][2, 0]*grid+p["controlGain"][2, 0]*de_grid
    values = (qs*cz_grid/weight+np.cos(grid) if strict else
              qs*(cx_grid*np.sin(grid)-cz_grid*np.cos(grid))/(p["nz"]*weight)-1)
    roots = list(grid[np.abs(values) < 1e-13])
    for j in np.flatnonzero(values[:-1]*values[1:] < 0):
        roots.append(brentq(residual, grid[j], grid[j+1], xtol=1e-14))
    if strict:
        ratio = qs/weight*(p["angleGain"][2, 0]-p["controlGain"][2, 0]*p["angleGain"][4, 0]/p["controlGain"][4, 0])
        if abs(ratio) <= 1:
            turning = np.arcsin(ratio)
            if grid[0] < turning < grid[-1] and abs(residual(turning)) < 1e-12:
                roots.append(turning)
    assert roots, "No physical trim root"
    a = min(roots, key=lambda v: abs(v-p["alphaRef"]))
    de = elevator(a)
    c = coeff(a)
    cl = c[0]*np.sin(a)-c[2]*np.cos(a)
    cd = -c[0]*np.cos(a)-c[2]*np.sin(a)
    thrust = weight*np.sin(a)-qs*c[0] if strict else qs*cd/np.cos(a)
    cla = p["angleGain"][0, 0]*np.sin(a)+c[0]*np.cos(a)-p["angleGain"][2, 0]*np.cos(a)+c[2]*np.sin(a)
    clb, cnb = p["angleGain"][[3, 5], 1]
    clda, cnda = p["controlGain"][[3, 5], 1]
    ratio = p["Ibody"][2, 2]/p["Ibody"][0, 0]
    ixz = p["Ibody"][0, 2]/p["Ibody"][0, 0]
    x = np.r_[0, 0, -p["altitude0"], p["speed0"]*np.cos(a), 0, p["speed0"]*np.sin(a), 0, a, 0, 0, 0, 0]
    return dict(alpha=a, elevator=de, thrust=thrust, CL=cl, CD=cd, LD=cl/cd,
                SM=-p["angleGain"][4, 0]/cla, LCDP=cnb-clb*cnda/clda,
                dynamic=cnb*np.cos(a)-ratio*clb*np.sin(a),
                dynamic_tensor=cnb*(np.cos(a)+ixz*np.sin(a))-clb*(ratio*np.sin(a)+ixz*np.cos(a)),
                x=x, u=np.array([de, 0, thrust]), residual=residual(a))


def rigid_rhs(x, u, p):
    """Holomorphic FRD/NED equations near physical positive-u trim."""
    v, omega = x[3:6], x[9:12]
    phi, theta, psi = x[6:9]
    cp, sp, ct, st, cy, sy = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    rotation = np.array([[ct*cy, sp*st*cy-cp*sy, cp*st*cy+sp*sy],
                         [ct*sy, sp*st*sy+cp*cy, cp*st*sy-sp*cy], [-st, sp*ct, cp*ct]])
    speed = np.sqrt(v @ v)
    alpha, beta = np.arctan(v[2]/v[0]), np.arcsin(v[1]/speed)
    coeff = p["C0"]+p["angleGain"] @ np.array([alpha, beta])+p["controlGain"] @ u[:2]
    qs = .5*p["rho"]*speed**2*p["Sref"]
    force = qs*coeff[:3]+np.array([u[2], 0, 0])+rotation.T @ np.array([0, 0, p["mass"]*9.80665])
    moment = qs*np.array([p["Bref"], p["Cref"], p["Bref"]])*coeff[3:]
    j = np.array([[1, sp*np.tan(theta), cp*np.tan(theta)], [0, cp, -sp], [0, sp/ct, cp/ct]])
    return np.r_[rotation @ v, force/p["mass"]-np.cross(omega, v), j @ omega,
                 solve(p["Ibody"], moment-np.cross(omega, p["Ibody"] @ omega))]


def complex_jacobian(p, trim):
    x, u = trim["x"].astype(complex), trim["u"].astype(complex)
    a, b = np.zeros((12, 12)), np.zeros((12, 3))
    h = 1e-25
    for j in range(12):
        perturbed = x.copy()
        perturbed[j] += 1j*h
        a[:, j] = rigid_rhs(perturbed, u, p).imag/h
    for j in range(3):
        perturbed = u.copy()
        perturbed[j] += 1j*h
        b[:, j] = rigid_rhs(x, perturbed, p).imag/h
    body = [3, 4, 5, 6, 7, 9, 10, 11]
    poles = np.linalg.eigvals(a[np.ix_(body, body)])
    return a, b, poles


class IndependentTests(unittest.TestCase):
    def test_kernel_symmetry_and_diagonal(self):
        x = np.random.default_rng(42).normal(size=(12, 3))
        k = kernel(x, x, np.array([0., 1., -1., -10.]))
        np.testing.assert_allclose(k, k.T, atol=1e-14)
        np.testing.assert_allclose(np.diag(k), 1, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(k).min(), 0)

    def test_constant_target(self):
        x = np.random.default_rng(43).normal(size=(8, 3))
        m = dict(X=x, y=np.full(8, 7.), constant=True)
        y, sd, loo = independent_uk(m, x[:2])
        np.testing.assert_equal(y, [7., 7.])
        np.testing.assert_equal(sd, 0)
        np.testing.assert_equal(loo, 7.)

    def test_two_mass_steiner(self):
        y = np.zeros(87)
        y[:12] = [100, 10, 1, 1, 1, 1, 10, 20, 30, 0, -2, 0]
        d = dict(alpha=[0], q=[1], env=[[1, 1, 1, 1, 1, 1]])
        p = shifted_parameters(y, 0, 0, d, mns=100)
        np.testing.assert_allclose(p["Ibody"], [[10, 0, -2], [0, 5020, 0], [-2, 0, 5030]])
        np.testing.assert_allclose(p["cgBasic"], [5, 0, 1])

    def test_dubrule_deleted_prediction(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(12, 3))
        y = x[:, 0]**2+x[:, 1]
        m = dict(X=x, y=y, constant=False, log_theta=[0., 0., 0., -8.])
        _, _, loo = independent_uk(m, x)
        z = (x-x.mean(0))/x.std(0, ddof=1)
        f = np.c_[np.ones(12), z]
        r = kernel(z, z, np.array(m["log_theta"]))+np.eye(12)*np.exp(-8)
        for i in range(12):
            idx = np.arange(12) != i
            fit = solve(np.block([[r[np.ix_(idx, idx)], f[idx]], [f[idx].T, np.zeros((4, 4))]]), np.r_[y[idx], np.zeros(4)])
            expected = np.r_[r[i, idx], f[i]] @ fit
            self.assertAlmostEqual(loo[i], expected, places=10)


def validate(data):
    cfg = data["cfg"]
    x, y, alpha, _, _, alignment = rebuild_inputs(cfg)
    np.testing.assert_allclose(x, data["X"], atol=0, rtol=0)
    np.testing.assert_allclose(y, data["Y"], atol=1e-10, rtol=1e-14)
    np.testing.assert_allclose(alpha, data["alpha"], atol=1e-14)
    reps = data["representatives"]
    query = np.array([r["x"][:3] for r in reps])
    independent_y = np.zeros((len(reps), 87))
    independent_loo = np.zeros((61, 87))
    max_loo, max_prediction, max_sd = 0., 0., 0.
    for j, model in enumerate(data["models"]):
        prediction, sd, loo = independent_uk(model, query)
        independent_y[:, j] = prediction
        independent_loo[:, j] = loo
        scale = max(float(model["y_std"]), 1e-12)
        if not model["constant"]:
            max_loo = max(max_loo, float(np.max(np.abs(loo-np.array(model["loo_pred"]))))/scale)
        for i, rep in enumerate(reps):
            if "kriging_std" in rep and not model["constant"]:
                max_sd = max(max_sd, abs(sd[i]-rep["kriging_std"][j])/max(scale, 1.))
            if rep["source"] == "surrogate":
                max_prediction = max(max_prediction, abs(prediction[i]-rep["Y"][j])/max(scale, 1.))
    assert max_loo < 1e-8, f"Standardized LOO error {max_loo}"
    assert max_prediction < 1e-8, f"Standardized prediction error {max_prediction}"
    assert max_sd < 1e-8, f"Scaled predictive SD error {max_sd}"
    endpoint_error = 0.
    for values, reference in [(y, data["truth"]), (independent_loo, data["prediction"])]:
        for i in range(61):
            for k in range(5):
                trim = solve_trim(shifted_parameters(values[i], cfg["lower_bounds"][3], k, data))
                for field in ["LD", "SM", "LCDP", "dynamic", "elevator"]:
                    v = np.rad2deg(trim[field]) if field == "elevator" else trim[field]
                    endpoint_error = max(endpoint_error, abs(v-reference[field][i][k]))
    assert endpoint_error < 1e-8, f"End-to-end LOO error {endpoint_error}"
    max_trim, max_jacobian, max_poles, max_objective, max_parameters = 0., 0., 0., 0., 0.
    validated_rows = []
    hull = Delaunay(x)
    for index, rep in enumerate(reps):
        # Use independently reconstructed UK outputs for optimization points.
        if rep["source"] == "surrogate":
            yr = independent_y[index]
        else:
            nearest = np.argmin(np.linalg.norm(x-np.array(rep["x"][:3]), axis=1))
            yr = y[nearest]
        ld = []
        for k, original in enumerate(rep["records"]):
            p = shifted_parameters(yr, rep["x"][3], k, data)
            np.testing.assert_array_less(0, np.linalg.eigvalsh(p["Ibody"]))
            for key in ["mass", "Ibody", "cgBasic", "C0", "angleGain", "controlGain"]:
                difference = np.max(np.abs(np.asarray(p[key])-np.asarray(original["P"][key])))
                scale = max(1, np.max(np.abs(original["P"][key])))
                max_parameters = max(max_parameters, difference/scale)
            load = solve_trim(p)
            strict = solve_trim(p, True)
            ld.append(load["LD"])
            for trim, ref, metrics in [(load, original["load"], original["metrics"]),
                                       (strict, original["level"], original["level_metrics"])]:
                differences = [abs(trim["alpha"]-ref["alpha"]), abs(trim["elevator"]-ref["elevator"]),
                               abs(trim["thrust"]-ref["thrust"])/max(1, abs(ref["thrust"]))]
                max_trim = max(max_trim, *differences)
                for key, matlab_key in [("SM", "staticMargin"), ("LCDP", "lcdp"), ("dynamic", "CnBetaDynamic"),
                                        ("dynamic_tensor", "CnBetaDynamicTensor")]:
                    max_trim = max(max_trim, abs(trim[key]-metrics[matlab_key]))
                a, b, poles = complex_jacobian(p, trim)
                sx = np.array([1000]*3+[p["speed0"]]*3+[1]*6)
                su = np.array([1, 1, p["mass"]*9.80665])
                for mat, saved, scale in [(a, np.array(metrics["A"]), sx[None, :]/sx[:, None]),
                                          (b, np.array(metrics["B"]), su[None, :]/sx[:, None])]:
                    error = np.linalg.norm((mat-saved)*scale)/max(1, np.linalg.norm(saved*scale))
                    max_jacobian = max(max_jacobian, error)
                ref_poles = np.array(metrics["bodyPoles"])
                ref_poles = ref_poles[:, 0]+1j*ref_poles[:, 1]
                ia, ib = linear_sum_assignment(np.abs(poles[:, None]-ref_poles[None, :]))
                max_poles = max(max_poles, np.max(np.abs(poles[ia]-ref_poles[ib])))
            if rep["is_optimized"]:
                assert hull.find_simplex(rep["x"][:3], tol=1e-10) >= 0
                assert np.all(np.array(rep["x"]) >= np.array(cfg["lower_bounds"])-1e-10)
                assert np.all(np.array(rep["x"]) <= np.array(cfg["upper_bounds"])+1e-10)
                assert load["CL"] > 0 and load["CD"] > 0 and load["thrust"] >= 0
                assert abs(np.rad2deg(load["elevator"])) <= 20+1e-8
                assert load["SM"] >= cfg["static_margin_min"][k]-1e-8
                assert load["dynamic"] > 0
                if k < 2:
                    assert load["LCDP"] > 0
                assert load["LD"]/data["reference"][k] >= .95-1e-8
            validated_rows.append(dict(case_id=rep["name"], Mach=data["env"][k][1],
                                       LD=load["LD"], elevator_deg=np.rad2deg(load["elevator"]),
                                       SM=load["SM"], LCDP=load["LCDP"], Cn_beta_dynamic=load["dynamic"],
                                       strict_sigma_max=float(np.max(poles.real))))
        ka = np.dot(cfg["weights"], np.array(ld)/data["reference"])
        max_objective = max(max_objective, abs(ka-rep["result"]["KA"]))
    assert max_parameters < 1e-8 and max_trim < 1e-8
    assert max_jacobian < 1e-8 and max_poles < 1e-8
    assert max_objective < 1e-8
    for a, b in zip(data["runs"][::2], data["runs"][1::2]):
        np.testing.assert_array_equal(a["initial"], b["initial"])
        assert a["evaluations"] == b["evaluations"] == 4000
        for run in (a, b):
            assert len(run["score"]) == len(run["X"]) == 4000
    pd.DataFrame(validated_rows).to_csv(OUT/"independent_representative_checks.csv", index=False, encoding="utf-8-sig")
    return dict(status="PASS", input_alignment=alignment, scalar_models=87, representative_conditions=len(validated_rows),
                max_standardized_loo_error=max_loo, max_scaled_prediction_error=max_prediction,
                max_scaled_predictive_std_error=max_sd,
                max_end_to_end_loo_error=endpoint_error,
                max_scaled_parameter_error=max_parameters, max_trim_and_criterion_error=max_trim,
                max_scaled_jacobian_error=max_jacobian, max_absolute_pole_error=max_poles,
                max_absolute_KA_error=max_objective, paired_initial_populations="IDENTICAL", budgets="10 x 4000 PASS")


def make_figures(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": .2})
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6A51A3", "#4D4D4D"]
    paths = []

    def save(fig, name):
        path = OUT/name
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)
        with Image.open(path) as im:
            assert min(im.size) >= 2400 and all(abs(v-300) < .1 for v in im.info["dpi"])
        paths.append(path)

    metrics = pd.read_csv(OUT/"surrogate_loo_metrics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
    scalar = metrics[metrics.level == "scalar"]
    axes[0, 0].scatter(np.arange(1, 88), scalar.r2, s=24, color=colors[0])
    axes[0, 0].axvline(12.5, color="gray", linestyle="--")
    axes[0, 0].set(xlabel="代理编号：1–12 几何/质量，13–87 气动", ylabel="LOO R²", title="(a) 87 个标量代理")
    axes[0, 0].set_ylim(0, 1.04)
    for ax, field, label, panel in zip(axes.flat[1:], ["LD", "elevator", "SM", "LCDP", "dynamic"],
                                      ["L/D", "升降舵 / °", "静裕度", "LCDP", "经典动航向判据"], "bcdef"):
        all_values = []
        for k, mach in enumerate([.6, 1.4, 4, 8, 12]):
            true = np.array(data["truth"][field])[:, k]
            pred = np.array(data["prediction"][field])[:, k]
            ax.scatter(true, pred, s=15, alpha=.65, color=colors[k], label=f"Ma {mach:g}")
            all_values.extend([*true, *pred])
        low, high = min(all_values), max(all_values)
        ax.plot([low, high], [low, high], "k--", lw=1)
        ax.set(xlabel=f"原输入回代：{label}", ylabel=f"LOO 预测回代：{label}", title=f"({panel}) 61 × 5 端到端验证")
    axes[0, 1].legend(fontsize=9, loc="upper left", framealpha=.85)
    fig.suptitle("代理层验证｜固定超参数 Dubrule 留一；不等同独立高保真验证", fontsize=16)
    save(fig, "fig1_surrogate_loo_validation.png")

    best = pd.read_csv(OUT/"best_designs.csv")
    pareto = pd.read_csv(OUT/"nsga2_pareto.csv")
    runs = pd.read_csv(OUT/"algorithm_runs.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    ax = axes[0, 0]
    ax.plot(pareto.KA, pareto.peak_deg, ".-", lw=.7, markersize=3, color=colors[0], label="五种子合并非支配集")
    for idx, marker, label, color in [(4, "*", "PSO 最大 KA", colors[1]), (5, "s", "NSGA-II 最大 KA", colors[2]),
                                     (6, "v", "NSGA-II 最小舵偏", colors[3]), (7, "D", "NSGA-II Knee", colors[4])]:
        row = best.iloc[idx]
        ax.scatter(row.KA, row.max_abs_elevator_deg, s=95, marker=marker, color=color, label=label, zorder=5)
    ax.set(xlabel="KA（越大越好）", ylabel="五工况峰值 |δe| / °", title="(a) 气动效率与操纵余量")
    ax.legend(fontsize=9)
    for method, color in [("PSO", colors[1]), ("NSGA2", colors[0])]:
        histories = [np.array(r["history"]) for r in data["runs"] if r["method"] == method]
        count = histories[0][:, 0]
        ka = np.array([h[:, 1] for h in histories], dtype=float)
        peak = np.array([h[:, 2] for h in histories], dtype=float)
        axes[0, 1].plot(count, np.nanmedian(ka, axis=0), color=color, label=method)
        axes[0, 1].fill_between(count, np.nanmin(ka, axis=0), np.nanmax(ka, axis=0), color=color, alpha=.14)
        axes[1, 0].plot(count, np.nanmedian(peak, axis=0), color=color, label=method)
        axes[1, 0].fill_between(count, np.nanmin(peak, axis=0), np.nanmax(peak, axis=0), color=color, alpha=.14)
        subset = runs[runs.algorithm == method]
        axes[1, 1].plot(subset.seed.astype(str), subset.best_KA, "o-", color=color, label=method)
    axes[0, 1].set(xlabel="累计候选评价次数", ylabel="历史最佳可行 KA", title="(b) 收敛：中位数与五种子范围")
    axes[1, 0].set(xlabel="累计候选评价次数", ylabel="历史最小可行峰值舵偏 / °", title="(c) 操纵余量演化（PSO 仅作监测）")
    axes[1, 1].set(xlabel="随机种子", ylabel="最佳可行 KA", title="(d) 每种子相同初始种群，4000 次评价")
    for ax in [axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.legend()
    fig.suptitle("4D 固定构型布局优化｜PSO 单目标与 NSGA-II 双目标", fontsize=16)
    save(fig, "fig2_pareto_and_convergence.png")

    trims = pd.read_csv(OUT/"trim_by_condition.csv")
    selected = [0, 1, 3, 4, 6, 7]
    labels = ["0号 4t零前移（不可行）", "0号 4t@BH1", "最优DOE", "PSO 最大KA", "NSGA-II 最小舵偏", "NSGA-II Knee"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    fields = ["LD_ratio", "elevator_deg", "SM", "Cn_beta_dynamic", "LCDP", "strict_1g_sigma_max_per_s"]
    ylabs = ["L/D / LD_ref", "主载荷升降舵 / °", "定舵静裕度 / %", "经典 Cnβ,dyn", "LCDP", "严格1g σmax / (1/s)"]
    ticks = ["0.6", "1.4", "4", "8", "12"]
    for ax, field, ylabel, panel in zip(axes.flat, fields, ylabs, "abcdef"):
        for j, (idx, label) in enumerate(zip(selected, labels)):
            group = trims[trims.case_id == best.iloc[idx].case_id].sort_values("Mach")
            scale = 100 if field == "SM" else 1
            ax.plot(np.arange(5), group[field]*scale, "o-", ms=4, lw=1.5, color=colors[j], label=label)
        ax.set(xticks=np.arange(5), xticklabels=ticks, xlabel="配对工况 Ma", ylabel=ylabel, title=f"({panel}) {ylabel}")
    axes[0, 0].axhline(.95, color="k", ls="--", lw=1)
    for v in [-20, 20]:
        axes[0, 1].axhline(v, color="k", ls="--", lw=1)
    axes[0, 2].plot(np.arange(5), [-15, 2, 2, 2, 0], "k--", lw=1, label="分工况约束")
    for ax in axes[1]:
        ax.axhline(0, color="k", ls="--", lw=1)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=11, bbox_to_anchor=(.5, .015))
    fig.suptitle("代表方案五工况重评｜严格1g开环极点为监测项，不作优化约束", fontsize=16, y=.98)
    fig.subplots_adjust(left=.065, right=.98, top=.90, bottom=.16, hspace=.35, wspace=.28)
    save(fig, "fig3_representative_5mach_comparison.png")

    fig = plt.figure(figsize=(16, 10), layout="constrained")
    ax = fig.add_subplot(221, projection="3d")
    x = np.array(data["X"])
    ax.scatter(*x.T, s=12, color="gray", alpha=.45, label="61个DOE")
    for idx, color, label in [(4, colors[1], "PSO"), (6, colors[3], "最小舵偏"), (7, colors[4], "Knee")]:
        r = best.iloc[idx]
        ax.scatter(r.Lhead_mm, r.Hbody_mm, r.Wbody_mm, s=70, color=color, marker="D", label=label)
    ax.set(xlabel="Lhead / mm", ylabel="Hbody / mm", zlabel="Wbody / mm", title="(a) DOE几何空间与代表点")
    ax.legend(fontsize=9, loc="upper left")
    axes = [fig.add_subplot(222), fig.add_subplot(223), fig.add_subplot(224)]
    grid = np.linspace(6.839, 13.339, 101)
    for idx, color, label in [(1, colors[0], "0号"), (4, colors[1], "PSO外形"), (7, colors[4], "Knee外形")]:
        y = np.array(data["representatives"][idx]["Y"])
        ka, peak, valid = [], [], []
        for xn in grid:
            solved = [solve_trim(shifted_parameters(y, xn, k, data)) for k in range(5)]
            ratios = np.array([t["LD"] for t in solved])/data["reference"]
            ka.append(np.mean(ratios))
            peak.append(max(abs(np.rad2deg(t["elevator"])) for t in solved))
            valid.append(peak[-1] <= 20 and min(ratios) >= .95 and
                         all(t["SM"] >= data["cfg"]["static_margin_min"][k] and t["dynamic"] > 0 and
                             (k >= 2 or t["LCDP"] > 0) for k, t in enumerate(solved)))
        axes[0].plot(grid, ka, "--", color=color, alpha=.4)
        axes[0].plot(grid, np.where(valid, ka, np.nan), color=color, label=label)
        axes[1].plot(grid, peak, "--", color=color, alpha=.4)
        axes[1].plot(grid, np.where(valid, peak, np.nan), color=color, label=label)
    axes[0].set(xlabel="非结构质量位置 x_ns / m", ylabel="KA", title="(b) 固定外形的位置敏感性；实线为可行")
    axes[1].set(xlabel="非结构质量位置 x_ns / m", ylabel="峰值 |δe| / °", title="(c) 舵偏敏感性；虚线为约束未全满足")
    axes[1].axhline(20, color="k", ls=":")
    for ax in axes[:2]:
        ax.legend()
    positions = np.arange(4)
    axes[2].bar(positions-.17, best.iloc[4:8].nearest_DOE_distance, width=.34, color=colors[0], label="距最近DOE / 变量范围")
    axes[2].bar(positions+.17, best.iloc[4:8].max_relative_kriging_std, width=.34, color=colors[1], label="最大预测SD / 训练SD")
    axes[2].set(xticks=positions, xticklabels=["PSO", "NSGA最大KA", "NSGA最小舵偏", "Knee"], ylabel="无量纲监测值", title="(d) 数据邻近性与代理不确定性")
    axes[2].legend(fontsize=9)
    fig.suptitle("几何与布局耦合｜所有优化几何限制在61点凸包内", fontsize=16)
    save(fig, "fig4_design_space_and_xns_sensitivity.png")
    return [{"name": p.name, "dpi": 300, "pixels": list(Image.open(p).size)} for p in paths]


def markdown_table(frame):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.7g}"
        return str(value)
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|"*len(frame.columns)]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def write_report(data, summary):
    best = pd.read_csv(OUT/"best_designs.csv")
    trims = pd.read_csv(OUT/"trim_by_condition.csv")
    metrics = pd.read_csv(OUT/"surrogate_loo_metrics.csv")
    algorithms = pd.read_csv(OUT/"algorithm_runs.csv")
    pso, knee, minimum, doe = best.iloc[4], best.iloc[7], best.iloc[6], best.iloc[3]
    scalar = metrics[metrics.level == "scalar"]
    valid = scalar.r2.dropna()
    e2e = metrics[metrics.level == "end_to_end"]
    fusion = pd.read_csv(ROOT/"output/MA37B_Base_5Mach_multifidelity/results_analysis/holdout_comparison.csv")
    ma12 = fusion[fusion.mach == 12]
    improved = int((ma12.RMSE_corrected < ma12.RMSE_CBAERO).sum())
    negative = ma12[ma12.R2_corrected < 0]
    negative_text = "、".join(f"{r.coefficient} (R²={r.R2_corrected:.6g})" for r in negative.itertuples())
    e2e_table = []
    for mach in [.6, 1.4, 4, 8, 12]:
        group = e2e[e2e.Mach == mach].set_index("model")
        e2e_table.append({"Ma": mach, "L/D相对RMSE(%)": 100*group.loc["LD", "relative_rmse"],
                          "L/D R²": group.loc["LD", "r2"], "舵偏RMSE(°)": group.loc["elevator", "rmse"],
                          "SM RMSE": group.loc["SM", "rmse"], "LCDP RMSE": group.loc["LCDP", "rmse"],
                          "Cnβ,dyn RMSE": group.loc["dynamic", "rmse"]})
    run_summary = algorithms.groupby("algorithm").agg(KA_mean=("best_KA", "mean"), KA_std=("best_KA", "std"),
                                                       KA_min=("best_KA", "min"), KA_max=("best_KA", "max"),
                                                       feasible_mean=("feasible_evaluations", "mean")).reset_index()
    text = f"""# MA37B 固定构型4D物理嵌入 Universal Kriging 布局优化

## 研究范围与主要结果

本任务使用新版五马赫融合气动数据和61个构型的实算结构质量/惯量，在固定非结构质量4000 kg条件下联合优化 Lhead、Hbody、Wbody 和非结构质量纵向位置 x_ns。五个配对工况为(5 km, Ma0.6, n_z=1)、(13 km, Ma1.4, 1)、(29 km, Ma4, 1)、(44 km, Ma8, 0.89)与(52 km, Ma12, 0.75)。所有工况共用一个外形和一套质量布局。

PSO五次运行中的最佳 KA={pso.KA:.9f}，相对同质量零前移参考提高{100*(pso.KA-1):.4f}%，峰值配平舵偏{pso.max_abs_elevator_deg:.6f}°。NSGA-II最小峰值舵偏方案为{minimum.max_abs_elevator_deg:.6f}°、KA={minimum.KA:.9f}；归一化帕累托弦距选出的Knee为KA={knee.KA:.9f}、峰值舵偏{knee.max_abs_elevator_deg:.6f}°。这些数值是给定代理与静态刚性气动模型下的搜索结果，不是连续域全局最优证明。

**全部代理优化代表点仍处于“待高保真气动/结构独立回代验证”状态。** 本机MATLAB、原6DOF函数回代和独立SciPy复核验证了数值实现的一致性，未新增气动、结构或试验数据。Nastran、CBAERO和Fluent调用数均为0。

## 输入、轴系与物理嵌入

气动来源为配置指定的MA37B_Base_AeroCoefficients_fusion.xlsx，读取“模型系数”“参考点系数”“静态导数”三张表。质量与惯量逐一读取MA37B_DOE_Base_New_0至60下的structure/results_analysis/mass_properties.json。61构型在五工况的质量及BASIC质心与JSON逐项比较，实际最大质量差{summary['alignment']['max_mass_error_kg']:.3g} kg、质心范数差{summary['alignment']['max_cg_error_m']:.3g} m，分别严格小于1e-4 kg与1e-5 m。

pyNastran正惯性积先转为BASIC张量的负非对角项，再用T=diag(-1,1,-1)转为FRD。六个张量分量全部保留；重构后的结构及合成惯量分别检查对称正定。按本任务指定对称假设取cg_y=0，非结构点质量位于[x_ns,0,cg_z]，因此dy=dz=0。原始三维CG的对齐检查在对称化之前进行。此对称化不会被表述为原始JSON的y质心恰为零。

布局变量只进入精确质心、Steiner惯量与力矩平移，不进入Kriging输入。总质量m=m_s+4000，x_cg=(m_s x_s+4000 x_ns)/m。结构惯量和集中质量惯量均迁移至新质心；本中心面、同高度布局使Iyy、Izz增加m_s·4000/(m_s+4000)·(x_ns−x_s)²，Ixx与惯性积保持。俯仰力矩系数按−Δx·CZ/Cref迁移，航向系数按+Δx·CY/Bref迁移。代表方案实际调用base_cg_shift_parameters完成同一三维迁移。

## 87个Universal Kriging模型

跨工况共用12个几何/质量模型：mass、cg_x、cg_z、Sref、Cref、Bref和FRD惯量Ixx/Iyy/Izz/Ixy/Ixz/Iyz。每工况另有15个气动模型，共75个。先用各工况61个参考攻角的中位数统一参考角，再按C0_rc=C0+C_alpha(αbar−α0)平移CX0、CZ0、Cm0，保留每rad角导数。未拟合额外alpha0模型。

X与y分别按样本均值和样本标准差标准化，趋势F=[1,Z1,Z2,Z3]。核为各向异性Matérn 5/2：R_ij=(1+√5 r+5r²/3)exp(−√5 r)+ηδ_ij，r²=Σ[(Zi−Zj)/ell]²。常数目标直接输出常量与零预测标准差。对非恒定目标，β=(FᵀR⁻¹F)⁻¹FᵀR⁻¹y，σ²=(y−Fβ)ᵀR⁻¹(y−Fβ)/(61−4)，优化浓缩REML目标0.5[(61−4)logσ²+log|R|+log|FᵀR⁻¹F|]。

纯MATLAB fminsearch采用4个确定性初值及logistic边界映射，log ell在[−3,5]、log η在[−16,−1]内；每初值最多300次迭代、650次函数评价。Cholesky失败的超参数目标取Inf，Nugget为显式模型正则项，未另行增加未记录的对角正则项。预测标准差采用含趋势估计修正的潜在函数方差，不包括新观测的Nugget项；它不是上游融合模型误差或高保真误差界。

令B为增广KKT矩阵[[R,F],[Fᵀ,0]]的逆，γ=R⁻¹(y−Fβ)，则标准化LOO预测为y_i−γ_i/B_ii。该解析LOO固定由全部61点估计的超参数，未在每一折重新选择超参数，亦未重训上游融合模型，因而不能称为嵌套交叉验证。公式与[Schöbi等的Universal Kriging推导，第11页式41–44](https://ethz.ch/content/dam/ethz/special-interest/baug/ibk/risk-safety-and-uncertainty-dam/publications/reports/RSUQ-2014-001.pdf)相符；单元测试另用逐点删除KKT解验证。

## 标量与端到端LOO

87个标量模型中{len(valid)}项有定义的R²，范围为{valid.min():.6f}至{valid.max():.6f}；常数输出的R²保留为空，不记为1。最低的若干模型如下；完整87项RMSE、相对RMSE与R²见surrogate_loo_metrics.csv。量纲不同的标量RMSE不作横向优劣排名。

{markdown_table(scalar.sort_values('r2').head(10)[['model','rmse','relative_rmse','r2']])}

将各点87个LOO预测值同时接入4000 kg@BH1=6.839 m的精确Steiner迁移与主载荷配平，得到下表。所有工况均61/61点成功。相对RMSE定义为sqrt(mean[((预测−原输入回代)/原输入回代)²])；SM以无量纲比例计，舵偏以度计。原输入回代仍使用融合系数，并非独立Fluent真值。

{markdown_table(pd.DataFrame(e2e_table))}

L/D和舵偏在当前61点上具有较小的条件LOO误差，但横航向指标的可靠性不能由此替代。Ma1.4的LCDP R²={e2e[(e2e.Mach==1.4)&(e2e.model=='LCDP')].r2.iloc[0]:.6f}、经典动航向判据R²={e2e[(e2e.Mach==1.4)&(e2e.model=='dynamic')].r2.iloc[0]:.6f}；后者部分真值接近零，相对RMSE不宜独立用于评价。Ma12的SM RMSE约{e2e[(e2e.Mach==12)&(e2e.model=='SM')].rmse.iloc[0]:.6f}，即{100*e2e[(e2e.Mach==12)&(e2e.model=='SM')].rmse.iloc[0]:.4f}个百分点，接近边界的可行性需要补点确认。

![代理LOO验证](fig1_surrogate_loo_validation.png)

## 4D目标、约束与公平预算

设计域为Lhead∈[−1000,1000] mm、Hbody∈[0,500] mm、Wbody∈[−500,500] mm和x_ns∈[6.839,13.339] m。前三维必须位于61点DOE凸包内。主目标KA=Σ0.2·(L/D)_k/LD_ref,k，其中LD_ref来自实际0号结构加4000 kg并置于自身结构质心的五工况配平。该参考总质量{best.iloc[0].mass_kg:.6f} kg，x_ns={best.iloc[0].x_ns_m:.9f} m，仅定义归一化尺度，位于布局优化域外且需要{best.iloc[0].max_abs_elevator_deg:.6f}°峰值舵偏，因此明确为不可行参考，不能对它断言优化约束成立。

主配平求解qSCL=n_z mg、Cm=0；同时要求CL>0、CD>0、D/cosα≥0、双侧|δe|≤20°、SM≥[−0.15,0.02,0.02,0.02,0]、五工况经典Cnβ,dyn>0、前两工况LCDP>0和逐工况L/D比≥0.95。严格正值筛选在实现中使用1e-10正边界。按舵限、0.1静裕度/横航向尺度及升阻比归一化累加违背度；凸包外或非物理点记大违背度，绝不标为可行。

PSO仅最大化KA，采用Deb可行性优先；惯性权重0.9线性降至0.4，个体/群体系数均1.7，速度限为各变量范围的25%。NSGA-II优化(−KA, max|δe|)，使用约束支配、非支配排序、拥挤度、二元锦标赛、SBX指数15和变异指数20，每维变异概率1/4。五种子[11,23,37,53,71]分别配对完全相同的80点初始种群，含实际0号@BH1；其余点在4D边界盒内均匀拒绝采样至3D凸包内，故对凸包体积均匀。每次80个初始评价加49×80个候选，严格4000次，包含凸包外失败候选，总计40000次。DOE位置扫描、LOO与代表回代单独核验，不混入算法搜索预算。

每次运行按已实际评估的历史候选提取最佳可行值，NSGA-II五次历史非支配集再合并去重。Knee定义为归一化收益减归一化舵偏代价最大，即相对两端点连线的最大弦距；它依赖本次搜索覆盖，不宣称存在唯一物理拐点。最优DOE来自61个实际输入，每个外形先作131点位置扫描，再以可行侧边界二分与fminbnd局部细化；此结果不证明任意未采样的极窄可行区间不存在。

{markdown_table(run_summary)}

![帕累托与收敛](fig2_pareto_and_convergence.png)

## 代表布局、收益分解与约束

{markdown_table(best[['case_id','Lhead_mm','Hbody_mm','Wbody_mm','x_ns_m','KA','KA_0t','max_abs_elevator_deg','feasible']])}

0号4t零前移的KA_0t={best.iloc[0].KA_0t:.9f}，表明在当前配平模型中增重本身改变了五工况归一化效率；这不是外形或前移收益。保持0号和4t预算，将质量移至BH1后KA={best.iloc[1].KA:.9f}，相对同质量零前移参考提高{100*(best.iloc[1].KA-1):.4f}%。再在相同4t与BH1布局下比较PSO外形和0号，KA比值改善{100*(pso.KA/best.iloc[1].KA-1):.4f}%；这里结构自重随外形实算/预测变化，属于外形—结构质量耦合收益，不是单纯气动系数收益。

PSO相对最优实际DOE的KA增幅仅{100*(pso.KA/doe.KA-1):.6f}%，并且PSO几何距最近DOE的范围归一化距离为{pso.nearest_DOE_distance:.6g}。该差异与代理误差相比很小，不能据此断言连续设计在高保真层面优于该DOE。最小舵偏方案以较低KA换取更大的操纵余量；Knee保留{100*(knee.KA-1):.4f}%的归一化收益并降低峰值舵偏。

主载荷配平与严格1g平飞分开求解。主载荷点采用D/cosα作为参考推力并构建完整12状态刚性模型；在n_z≠1时它是载荷参考状态，不是平飞平衡。冻结线性化指标保留此含义。严格1g通过base_fusion_trim求解，再由base_fusion_metrics比较步长减半Jacobian并输出8个本体极点；不施加附加角速度气动阻尼。开环正实部、局部采样覆盖、Ma4/8/12的LCDP、含Ixz的动航向判据及代理标准差均只监测，不作为本轮硬约束。

局部覆盖监测采用距候选最近DOE的攻角区间和±15°舵偏窗口。新外形没有实测采样区间，该标志仅为邻近样本覆盖提示；±20°执行器可行性不能证明±15°之外的气动模型可信。最大预测SD/训练SD在87个标量模型中取最大，可能由弱变化横航向系数主导，不能直接解释为L/D相对误差。

本次`NSGA2_最大KA`与`NSGA2_折中拐点(Knee)`的主载荷配平在五工况均满足上述邻近样本域提示（各5/5项`within_sample_domain=1`）。两者最近DOE均为55号，按Ma递增对应的攻角区间为[0,5]°、[0,5]°、[10,15]°、[15,20]°和[20,30]°，五工况舵偏绝对值均不超过15°。NSGA-II最大KA方案在Ma8的攻角为19.987020°，距邻近区间上界仅0.012980°；Knee对应为19.910772°，距上界0.089228°。这些结果只说明当前主载荷解落在所选邻近窗口内，不证明新外形的气动精度，也不将该标志扩展到严格1g配平。PSO最大KA方案在Ma8的20.006820°攻角略超该窗口，故其覆盖提示为4/5。

八个代表方案的40个严格1g工况均存在正的冻结开环最大实部，不能表述为开环渐近稳定。主载荷硬约束可行与该动态监测结论并不等价；本轮未将开环极点作为硬约束。

![五工况比较](fig3_representative_5mach_comparison.png)

"""
    for name in best.case_id:
        group = trims[trims.case_id == name]
        text += f"\n### {name}\n\n"
        text += markdown_table(group[["Mach", "alpha_deg", "elevator_deg", "LD", "LD_ratio", "SM", "LCDP", "Cn_beta_dynamic", "within_sample_domain"]])+"\n\n"
        text += markdown_table(group[["Mach", "strict_1g_alpha_deg", "strict_1g_elevator_deg", "strict_1g_sigma_max_per_s", "load_sigma_max_per_s"]])+"\n"
    iv = summary["independent_validation"]
    text += f"""

## 独立数值复核

本机MATLAB版本为{summary['matlab_version']}。本任务没有调用fitrgp、fmincon或全局优化工具箱函数。原保护函数回代与批量搜索最大差{summary['max_search_replay_error']:.3g}，端到端LOO与原保护函数最大差{summary['max_loo_core_error']:.3g}，均小于1e-10。独立Python/SciPy从原工作簿和JSON重建训练目标，仅使用MATLAB拟合的超参数重新建立核矩阵、GLS、预测方差和KKT留一；未直接使用MATLAB保存的权重计算预测。

独立端最大标准化LOO差{iv['max_standardized_loo_error']:.3g}、缩放预测差{iv['max_scaled_prediction_error']:.3g}、端到端LOO差{iv['max_end_to_end_loo_error']:.3g}。各代表点独立完成主载荷和严格1g配平，并用复步法求Jacobian，再匹配8个本体极点；最大缩放Jacobian差{iv['max_scaled_jacobian_error']:.3g}、极点绝对差{iv['max_absolute_pole_error']:.3g} s⁻¹、KA绝对差{iv['max_absolute_KA_error']:.3g}。全部小于1e-8。质量/惯量等有量纲输出用训练标准差或max(1,量值)缩放，避免把kg·m²误差与无量纲系数误差混为同一尺度；具体口径记录在独立脚本和摘要中。

![设计空间与质量位置敏感性](fig4_design_space_and_xns_sensitivity.png)

## 上游融合边界与结论适用范围

上游[五马赫融合验证报告](../../MA37B_Base_5Mach_multifidelity/results_analysis/fusion_validation_report.md)采用相同构型级12训练/4验证划分，五工况重复验证不构成20个独立构型。各工况18/61个预测处于上游训练凸包外，其中包括2/4个留出验证构型。本轮限制在61点几何凸包内，不能消除上游融合阶段的这部分外推。

上游已使用2026-12-02同步的Ma12全16构型、80/80监控收敛数据。Ma12有{improved}/15项验证RMSE优于CBAERO，{len(negative)}项R²为负：{negative_text}。逐项值以当前holdout_comparison.csv为准。相对CBAERO改善不能替代Fluent-only对照或工程误差门槛。五个配对Mach/高度仅支持这些离散工况，不支持独立的Mach、高度或雷诺数连续外推。

因此，本次得到的是可复现的代理布局候选和效率—操纵余量权衡。已检查的静裕度、动航向和交叉操纵判据不是完整动态稳定性充分条件，严格1g冻结静态气动的开环极点亦不构成闭环、动态导数、非线性六自由度包线或ASE验证。优先后续验证对象应包括PSO最优邻近DOE、最小舵偏和Knee，以及Ma1.4动航向与Ma12静裕度边界。此建议不构成外部求解授权。
"""
    (OUT/"optimization_report.md").write_text(text, encoding="utf-8")
    (OUT.parent/"任务说明.txt").write_text(
        "最终采用父级任务：MA37B_Base_fixed_4d_kriging_optimization。\n"
        "采用模型：新版五马赫融合气动、61构型实算质量/惯量、87个线性趋势Matérn5/2 ARD+Nugget代理。\n"
        "网格：本任务不生成或调用网格；原structure.bdf只读保护，不作新的网格收敛声明。\n"
        "求解容差：主配平残差1e-8；原函数回代差<1e-10；独立复核<1e-8（量纲归一化口径见报告）。\n"
        "状态：MATLAB优化与独立SciPy数值复核完成；代理最优点待高保真气动/结构独立回代验证。\n"
        "报告：results_analysis/optimization_report.md。\n"
        "入口：run_base_fixed_4d_optimization；配置project_config_base_fixed_4d_kriging_optimization.json。\n"
        "顺序：读取对齐→87模型REML与LOO→4000kg@BH1端到端LOO→10次4000评价搜索→代表6DOF回代→独立Python复核/绘图。\n"
        "来源关系：融合xlsx作为305行局部气动/环境/参考尺寸输入；61份mass_properties.json作为质量/CG/真实惯量输入。\n"
        "原base_cg_shift_parameters、base_load_trim、base_fusion_trim、base_fusion_metrics等核心函数直接复用，文件未修改。\n"
        "上游MA37B_Base_5Mach_multifidelity报告仅用于解释融合覆盖与留出误差；不复用其模型训练过程，不重算差分。\n"
        "历史固定布局、载荷评估、0号CG评估与ASE目录本次未参与写入，不继承旧优化结果、旧冻结惯量或旧ASE动态矩阵。\n"
        "实际一级子目录仅results_analysis，保存正式CSV/MAT/JSON、4张300-DPI PNG、报告及运行验证日志；无嵌套独立求解算例。\n"
        "Nastran/CBAERO/Fluent调用均0；无时间戳子目录、哈希台账、输入模型副本。重复执行更新同名本任务结果。\n", encoding="utf-8")
    (OUT/"文件说明.txt").write_text(
        "best_designs.csv：8个代表方案，几何mm、x_ns/CG为m、质量kg，KA与KA_0t为无量纲；零前移参考明确不可行。\n"
        "trim_by_condition.csv：40条五工况主载荷/严格1g配平、静裕度、横航向判据、冻结极点最大实部和覆盖提示；角度deg、推力N。\n"
        "algorithm_runs.csv：PSO/NSGA-II各5种子，候选次数、最佳可行目标、可行候选数、非支配点数和运行耗时。\n"
        "nsga2_pareto.csv：五种子合并后的可行非支配点，目标KA与峰值舵偏deg。\n"
        "surrogate_loo_metrics.csv：87标量及25端到端指标，RMSE与各输出同单位、R²及相对RMSE无量纲；常数R²留空。\n"
        "design_sensitivity.csv：61个实际DOE的131点x_ns扫描，局部细化另体现在代表方案中。\n"
        "kriging_4d_opt_results.mat：输入、87个UK、全部候选历史、LOO与代表完整6DOF状态/矩阵/8极点；MATLAB v7。\n"
        "validation_data.json：面向独立复核的精确双精度输入、超参数与结果交换数据，复极点用[实部,虚部]。\n"
        "independent_representative_checks.csv：SciPy独立重算40条代表工况的关键结果。\n"
        "analysis_summary.json：本轮最终状态、数值误差、测试、输入保护与报告状态。\n"
        "fig1～fig4：代理LOO、帕累托/收敛、五工况代表比较、几何/质量位置敏感性，均300 DPI中文PNG。\n"
        "optimization_report.md：中文技术报告，保留上游融合误差与待高保真验证边界。\n"
        "matlab_optimization.log、matlab_tests.log：本机运行/单元测试与checkcode检查记录；不属于外部求解器日志。\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tests", action="store_true", help="Run independent unittest fixtures before validation and plots.")
    args = parser.parse_args()
    test_count = 0
    if args.run_tests:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(IndependentTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
        test_count = result.testsRun
    data = json.loads((OUT/"validation_data.json").read_text(encoding="utf-8"))
    checked = validate(data)
    checked["unit_tests_passed"] = test_count
    summary_path = OUT/"analysis_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["independent_validation"] = checked
    summary["figures"] = make_figures(data)
    write_report(data, summary)
    summary["report_status"] = "WRITTEN_PENDING_FINAL_SCIENTIFIC_SCOPE_CHECK"
    summary["status"] = "NUMERICAL_VALIDATION_COMPLETE_PENDING_REPORT_AND_FIGURE_REVIEW"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checked, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
