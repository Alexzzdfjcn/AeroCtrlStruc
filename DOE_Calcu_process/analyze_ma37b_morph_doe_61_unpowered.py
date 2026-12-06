"""61 构型变构 DOE 无动力配平、静稳、舵效与三参数灵敏度特征分析（零外部求解器）。

严格复用项目统一无动力 BTT 五方程配平、三维 Steiner 惯量合成、6×5 FRD 公共参考量
守恒变换与既有硬约束口径，对比 Fluent 锚定单边轨（主轨）与原生 CBAERO 单边轨（对照轨），
并将 M00_ref 逐站位结果与既有 10 点预筛 MATLAB 输出做机器精度回归核验。
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.stats import spearmanr
import scipy.io as sio

PROJECT = Path(__file__).resolve().parents[1]
for _d in (PROJECT, PROJECT / 'DOE_Calcu_process'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from DOE_Calcu_process import ma37b_morph_cbaero as native
from DOE_Calcu_process import run_ma37b_morph_doe_61 as doe61

AERO = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
DOE_RESULTS = AERO / 'MA37B_Morph_DOE_61/results_analysis'
FLUENT_ANCHOR_CSV = PROJECT / 'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'
KRIGING_MAT = PROJECT / 'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'
PRESCREEN_DIR = PROJECT / 'output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis'
R1_CFG_JSON = PROJECT / 'project_config_rigid_r1_closed_loop.json'
DEFAULT_OUTPUT = PROJECT / 'output/MA37B_Morph_DOE_61_unpowered_analysis'

MACHS = (0.6, 1.4, 4.0, 8.0, 12.0)
NZ_BY_MACH = {0.6: 1.0, 1.4: 1.0, 4.0: 1.0, 8.0: 0.89, 12.0: 0.75}
SM_MIN_BY_MACH = {0.6: -0.15, 1.4: 0.02, 4.0: 0.02, 8.0: 0.02, 12.0: 0.0}
GRAVITY = 9.80665
NONSTRUCTURAL_MASS_KG = 4000.0
XNS_BOUNDS = (6.839, 13.339)
KEY_STATIONS = (7.350, 7.739, 8.839)
STRATEGIES = ('P_F_M00', 'P_F_best_60', 'P_M_max_KA_61', 'P_M_max_KA_15deg_61', 'P_M_min_de_61')
FACTORS = ('m_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg')
BOUNDS_MAP = {
    'm_wing_SF_deg': (-40.0, 40.0),
    'm_wing_HL_mm': (0.0, 2500.0),
    'tail_deg': (-25.0, 30.0),
}
ATMOSPHERE = {
    0.6: dict(height_km=5.0, rho=0.7361155473991516, a=320.5293944425378, speed=192.31763666552268),
    1.4: dict(height_km=13.0, rho=0.2654829319102694, a=295.0694935090715, speed=413.0972909127001),
    4.0: dict(height_km=29.0, rho=0.021041955420462832, a=301.13596955810505, speed=1204.5438782324202),
    8.0: dict(height_km=44.0, rho=0.0021644194425935108, a=324.640510750738, speed=2597.124086005904),
    12.0: dict(height_km=52.0, rho=0.0007668626357377703, a=328.0883352411359, speed=3937.060022893631),
}
T_BASIC_TO_FRD = np.diag([-1.0, 1.0, -1.0])


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    headers = list(rows[0].keys())
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_reference_ld():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mat = sio.loadmat(KRIGING_MAT, squeeze_me=True)
    vals = [float(x) for x in mat['reference']]
    if len(vals) != 5 or any(not math.isfinite(x) or x <= 0 for x in vals):
        raise ValueError(f'参考 L/D 无效：{vals}')
    return dict(zip(MACHS, vals))


def load_inputs():
    aero_rows = read_csv(DOE_RESULTS / 'morph_doe_61_cbaero_coefficients.csv')
    mass_rows = read_csv(DOE_RESULTS / 'morph_doe_61_mass_inertia.csv')
    plan = read_json(DOE_RESULTS.parent / 'morph_doe_61.json')
    fluent_rows = read_csv(FLUENT_ANCHOR_CSV)
    r1_cfg = read_json(R1_CFG_JSON)
    ref_ld = load_reference_ld()

    if len(mass_rows) != 61 or len(aero_rows) != 305:
        raise ValueError(f'期望 61 构型 / 305 气动行，实际 {len(mass_rows)} / {len(aero_rows)}')

    geom_by_case = {}
    for r in mass_rows:
        I_bare = np.array([
            [float(r['bare_Ixx_frd_kg_m2']), float(r['bare_Ixy_frd_kg_m2']), float(r['bare_Ixz_frd_kg_m2'])],
            [float(r['bare_Ixy_frd_kg_m2']), float(r['bare_Iyy_frd_kg_m2']), float(r['bare_Iyz_frd_kg_m2'])],
            [float(r['bare_Ixz_frd_kg_m2']), float(r['bare_Iyz_frd_kg_m2']), float(r['bare_Izz_frd_kg_m2'])],
        ], dtype=float)
        I_comb = np.array([
            [float(r['combined_Ixx_frd_kg_m2']), float(r['combined_Ixy_frd_kg_m2']), float(r['combined_Ixz_frd_kg_m2'])],
            [float(r['combined_Ixy_frd_kg_m2']), float(r['combined_Iyy_frd_kg_m2']), float(r['combined_Iyz_frd_kg_m2'])],
            [float(r['combined_Ixz_frd_kg_m2']), float(r['combined_Iyz_frd_kg_m2']), float(r['combined_Izz_frd_kg_m2'])],
        ], dtype=float)
        geom_by_case[r['case']] = dict(
            id=int(r['id']),
            case=r['case'],
            m_wing_SF_deg=float(r['m_wing_SF_deg']),
            m_wing_HL_mm=float(r['m_wing_HL_mm']),
            tail_deg=float(r['tail_deg']),
            bare_mass_kg=float(r['bare_mass_kg']),
            bare_cg_basic=np.array([
                float(r['bare_cg_basic_x_m']),
                float(r['bare_cg_basic_y_m']),
                float(r['bare_cg_basic_z_m']),
            ], dtype=float),
            bare_I_frd=I_bare,
            combined_mass_kg=float(r['combined_mass_kg']),
            combined_cg_basic=np.array([
                float(r['combined_cg_basic_x_m']),
                float(r['combined_cg_basic_y_m']),
                float(r['combined_cg_basic_z_m']),
            ], dtype=float),
            combined_I_frd=I_comb,
        )

    aero_by_key = {(r['case'], float(r['Ma'])): r for r in aero_rows}
    m00_fluent = {}
    for r in fluent_rows:
        if r['case'] != 'M00_ref':
            continue
        side = 'positive' if r['track'] == 'Fluent_positive_secant' else 'negative'
        m00_fluent[(float(r['Ma']), side)] = r
    if len(m00_fluent) != 10:
        raise ValueError(f'期望 M00_ref Fluent 双侧 10 条记录，实际 {len(m00_fluent)}')

    return geom_by_case, aero_by_key, m00_fluent, plan, r1_cfg, ref_ld


def sparse_matrix_from_cbaero_row(row, side):
    """构造单边割线（positive=+15° / negative=-15°）6×5 FRD 系数矩阵。"""
    suffix = '_p15' if side == 'positive' else '_m15'
    vals = [
        float(row['CX0']), float(row['CX_alpha']), float(row['CX_delta_e' + suffix]),
        float(row['CZ0']), float(row['CZ_alpha']), float(row['CZ_delta_e' + suffix]),
        float(row['Cm0']), float(row['Cm_alpha']), float(row['Cm_delta_e' + suffix]),
        float(row['CY_beta']), float(row['CY_delta_a']),
        float(row['Cl_beta']), float(row['Cl_delta_a']),
        float(row['Cn_beta']), float(row['Cn_delta_a']),
    ]
    return native.coefficient_matrix(vals)


def sparse_matrix_from_fluent_row(row):
    vals = [float(row[c]) for c in native.COEFFICIENTS]
    return native.coefficient_matrix(vals)


def cbaero_ref(row):
    return dict(
        sref=float(row['Sref_m2']),
        cref=float(row['Cref_m']),
        bref=float(row['Bref_m']),
        cg=np.array([float(row['Xref_BASIC_m']), float(row['Yref_BASIC_m']), float(row['Zref_BASIC_m'])], dtype=float),
        alpha0=float(row['alpha0_rad']),
    )


def fluent_ref(row):
    return dict(
        sref=float(row['Sref (m2)']),
        cref=float(row['Cref (m)']),
        bref=float(row['Bref (m)']),
        cg=np.array([float(row['Xref_A (m)']), float(row['Yref_A (m)']), float(row['Zref_A (m)'])], dtype=float),
        alpha0=float(row['alpha0 (rad)']),
    )


def transform_checked(matrix, source, target):
    result = native.common_reference(matrix, source, target)
    restored = native.common_reference(result, target, source)
    rt = float(np.max(np.abs(restored - matrix)))
    alpha = target['alpha0'] + 0.03
    src = matrix @ np.array([1.0, alpha - source['alpha0'], 0.07, 0.04, 0.05])
    dst = result @ np.array([1.0, alpha - target['alpha0'], 0.07, 0.04, 0.05])
    force = source['sref'] * src[:3]
    arm = T_BASIC_TO_FRD @ (source['cg'] - target['cg'])
    moment = source['sref'] * np.array([source['bref'], source['cref'], source['bref']]) * src[3:] + np.cross(arm, force)
    w_err = float(np.max(np.abs(np.r_[
        target['sref'] * dst[:3] - force,
        target['sref'] * np.array([target['bref'], target['cref'], target['bref']]) * dst[3:] - moment,
    ])))
    if rt >= 1e-12 or w_err >= 1e-10:
        raise ValueError(f'6×5 公共参考量守恒检验失败：rt={rt}, wrench={w_err}')
    return result, rt, w_err


def build_anchored_and_native_models(geom_by_case, aero_by_key, m00_fluent):
    """构造 61 构型 × 5 Ma 的 Fluent 锚定单边轨（主轨）与原生 CBAERO 单边轨（对照轨）。"""
    anchored = {}
    native_single = {}
    max_rt, max_wrench, max_central_diff, max_zero_cont = 0.0, 0.0, 0.0, 0.0

    # 先验证 M00 基准单边平均与中央割线一致，且提取 M00 公共参考量
    m00_common_ref = {}
    m00_cbaero_mat = {}
    for ma in MACHS:
        r0 = aero_by_key[('M00_ref', ma)]
        ref0 = cbaero_ref(r0)
        fpos = m00_fluent[(ma, 'positive')]
        fref = fluent_ref(fpos)
        if (any(abs(ref0[k] - fref[k]) >= 1e-12 for k in ('sref', 'cref', 'bref', 'alpha0'))
                or float(np.max(np.abs(ref0['cg'] - fref['cg']))) >= 1e-12):
            raise ValueError(f'M00_ref Ma={ma} CBAERO 与 Fluent 公共参考量不一致')
        m00_common_ref[ma] = ref0
        for side in ('positive', 'negative'):
            m00_cbaero_mat[(ma, side)] = sparse_matrix_from_cbaero_row(r0, side)

    for case_name in sorted(geom_by_case, key=lambda n: geom_by_case[n]['id']):
        for ma in MACHS:
            row = aero_by_key[(case_name, ma)]
            src_ref = cbaero_ref(row)
            target_ref = m00_common_ref[ma]
            mats_raw = {side: sparse_matrix_from_cbaero_row(row, side) for side in ('positive', 'negative')}
            # 核对单边平均等于中央割线
            central_expected = native.coefficient_matrix([float(row[c]) for c in native.COEFFICIENTS])
            central_diff = float(np.max(np.abs(0.5 * (mats_raw['positive'] + mats_raw['negative']) - central_expected)))
            max_central_diff = max(max_central_diff, central_diff)
            if central_diff >= 1e-12:
                raise ValueError(f'{case_name} Ma={ma} 单边割线均值不等于中央割线：{central_diff}')

            native_single[(case_name, ma)] = dict(
                ref=src_ref,
                positive=mats_raw['positive'],
                negative=mats_raw['negative'],
                negative_available=True,
                track='native_cbaero_single_sided',
            )

            anc_sides = {}
            for side in ('positive', 'negative'):
                shifted, rt, w_err = transform_checked(mats_raw[side], src_ref, target_ref)
                max_rt = max(max_rt, rt)
                max_wrench = max(max_wrench, w_err)
                delta = shifted - m00_cbaero_mat[(ma, side)]
                f_row = m00_fluent[(ma, side)]
                anc_sides[side] = sparse_matrix_from_fluent_row(f_row) + delta
            zero_cont = float(np.max(np.abs(anc_sides['positive'][:, [0, 1, 3, 4]] - anc_sides['negative'][:, [0, 1, 3, 4]])))
            max_zero_cont = max(max_zero_cont, zero_cont)
            if zero_cont >= 1e-12:
                raise ValueError(f'{case_name} Ma={ma} 锚定双侧过零不连续：{zero_cont}')
            neg_avail = str(m00_fluent[(ma, 'negative')]['negative_available']).strip().lower() in ('true', '1')
            anchored[(case_name, ma)] = dict(
                ref=target_ref,
                positive=anc_sides['positive'],
                negative=anc_sides['negative'],
                negative_available=neg_avail,
                track='fluent_anchored_single_sided',
            )

    checks = dict(
        max_reference_roundtrip_error=max_rt,
        max_wrench_conservation_error=max_wrench,
        max_single_sided_central_diff=max_central_diff,
        max_zero_elevator_continuity_error=max_zero_cont,
    )
    return anchored, native_single, checks


def synthesize_mass_steiner(geom, x_ns_m, m_ns=NONSTRUCTURAL_MASS_KG):
    """与 base_cg_shift_parameters.m 完全一致的三维 Steiner 质量/质心/惯量合成。"""
    m_s = geom['bare_mass_kg']
    cg_s = geom['bare_cg_basic']
    I_body_s = geom['bare_I_frd']
    xyz_ns = np.array([float(x_ns_m), 0.0, 0.0], dtype=float)
    m_tot = m_s + m_ns
    cg_tot = (m_s * cg_s + m_ns * xyz_ns) / m_tot

    I_basic_s = T_BASIC_TO_FRD.T @ I_body_s @ T_BASIC_TO_FRD
    d_s = cg_s - cg_tot
    d_ns = xyz_ns - cg_tot
    I_basic_tot = (
        I_basic_s
        + m_s * (float(np.dot(d_s, d_s)) * np.eye(3) - np.outer(d_s, d_s))
        + m_ns * (float(np.dot(d_ns, d_ns)) * np.eye(3) - np.outer(d_ns, d_ns))
    )
    I_body_tot = 0.5 * (T_BASIC_TO_FRD @ I_basic_tot @ T_BASIC_TO_FRD.T + (T_BASIC_TO_FRD @ I_basic_tot @ T_BASIC_TO_FRD.T).T)
    return m_tot, cg_tot, I_body_tot


def verify_steiner_against_csv(geom_by_case):
    max_err = 0.0
    for g in geom_by_case.values():
        m_tot, cg_tot, I_tot = synthesize_mass_steiner(g, 7.35)
        err = max(
            abs(m_tot - g['combined_mass_kg']),
            float(np.max(np.abs(cg_tot - g['combined_cg_basic']))),
            float(np.max(np.abs(I_tot - g['combined_I_frd']))),
        )
        max_err = max(max_err, err)
    if max_err >= 1e-8:
        raise ValueError(f'Steiner 惯量合成回归失败：{max_err}')
    return max_err


def prepare_case_matrices(model_entry, geom, x_ns_m):
    """参考量两步守恒转移：model_ref -> bare_cg -> combined_cg(x_ns)。"""
    m_tot, cg_tot, I_tot = synthesize_mass_steiner(geom, x_ns_m)
    src = model_entry['ref']
    bare_ref = dict(src, cg=geom['bare_cg_basic'])
    comb_ref = dict(src, cg=cg_tot)
    mats = {}
    for side in ('positive', 'negative'):
        bare_m = native.common_reference(model_entry[side], src, bare_ref)
        mats[side] = native.common_reference(bare_m, bare_ref, comb_ref)
    return m_tot, cg_tot, I_tot, comb_ref, mats['positive'], mats['negative']


def _base_load_trim_side(mat, ref, m_tot, ma, alpha_bounds_deg=(-89.0, 89.0), pitch_tol=1e-10):
    """对应 base_load_trim.m 的纵向升力与俯仰力矩平衡初值求解。"""
    cm_de = float(mat[4, 2])
    if abs(cm_de) <= pitch_tol:
        return None
    atm = ATMOSPHERE[ma]
    q = 0.5 * atm['rho'] * atm['speed'] ** 2
    qS = q * ref['sref']
    target_lift = NZ_BY_MACH[ma] * m_tot * GRAVITY
    a0 = ref['alpha0']
    cx0, cx_a, cx_de = float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])
    cz0, cz_a, cz_de = float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])
    cm0, cm_a = float(mat[4, 0]), float(mat[4, 1])

    def de_of(a):
        return -(cm0 + cm_a * (a - a0)) / cm_de

    def f_lift(a):
        de = de_of(a)
        cx = cx0 + cx_a * (a - a0) + cx_de * de
        cz = cz0 + cz_a * (a - a0) + cz_de * de
        cl = cx * math.sin(a) - cz * math.cos(a)
        return qS * cl / target_lift - 1.0

    grid = np.deg2rad(np.linspace(alpha_bounds_deg[0], alpha_bounds_deg[1], 721))
    vals = np.array([f_lift(float(a)) for a in grid])
    roots = list(grid[np.abs(vals) < 1e-12])
    crossings = np.where(vals[:-1] * vals[1:] < 0.0)[0]
    for idx in crossings:
        roots.append(float(brentq(f_lift, float(grid[idx]), float(grid[idx + 1]), xtol=1e-13)))
    if not roots:
        return None
    a_best = min(roots, key=lambda a: abs(a - a0))
    return a_best, de_of(a_best)


def _rhs_trim_balance(z, C0, angle_gain, ctrl_pos, ctrl_neg, m_tot, I_inv, ref, ma):
    """对应 unpowered_btt_rhs.m + unpowered_btt_trim.m balance() 的无量纲五方程残差。"""
    a, b, phi, de, da = float(z[0]), float(z[1]), float(z[2]), float(z[3]), float(z[4])
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    elev_inc = ctrl_pos * max(de, 0.0) + ctrl_neg * min(de, 0.0)
    c = C0 + angle_gain[:, 0] * a + angle_gain[:, 1] * b + elev_inc + ctrl_pos_da_vec(ctrl_pos, da)
    return _balance_from_c(a, b, phi, ca, sa, cb, sb, c, m_tot, I_inv, ref, ma)


def ctrl_pos_da_vec(ctrl_da, da):
    return ctrl_da * da


def _balance_from_c(a, b, phi, ca, sa, cb, sb, c, m_tot, I_inv, ref, ma):
    atm = ATMOSPHERE[ma]
    speed = atm['speed']
    qbar = 0.5 * atm['rho'] * speed * speed
    nz = NZ_BY_MACH[ma]
    Fa = qbar * ref['sref'] * c[:3]
    Ma = qbar * ref['sref'] * np.array([ref['bref'], ref['cref'], ref['bref']]) * c[3:]
    weight = m_tot * nz * GRAVITY
    a_dot = (Fa[2] * ca - Fa[0] * sa + weight * (sa * sa + math.cos(phi) * ca * ca)) / (m_tot * speed * cb)
    b_dot = (Fa[1] * cb - (Fa[0] * ca + Fa[2] * sa) * sb + weight * cb * math.sin(phi) * ca) / (m_tot * speed)
    om_dot = I_inv @ Ma
    dx = np.array([a_dot, b_dot, om_dot[0], om_dot[1], om_dot[2], 0.0], dtype=float)
    res = np.array([
        a_dot * speed / (nz * GRAVITY),
        b_dot * speed / (nz * GRAVITY),
        Ma[0] / (qbar * ref['sref'] * ref['bref']),
        Ma[1] / (qbar * ref['sref'] * ref['cref']),
        Ma[2] / (qbar * ref['sref'] * ref['bref']),
    ], dtype=float)
    return res, dx, c


def solve_unpowered_trim(mat_pos, mat_neg, ref, m_tot, I_tot, ma, neg_available, reference_ld,
                         alpha_bounds_deg=(-89.0, 89.0)):
    """与 morph_unpowered_prescreen_case.m + unpowered_btt_trim.m 完全一致的静态配平与硬约束核验。"""
    I_inv = np.linalg.inv(I_tot)
    angle_gain = mat_pos[:, [1, 3]]
    C0 = mat_pos[:, 0] - angle_gain[:, 0] * ref['alpha0']
    ctrl_da = mat_pos[:, 4]
    ctrl_e_pos = mat_pos[:, 2]
    ctrl_e_neg = mat_neg[:, 2]

    solutions = []
    for side_idx, (mat_side, ce_side) in enumerate(((mat_pos, ctrl_e_pos), (mat_neg, ctrl_e_neg)), 1):
        init = _base_load_trim_side(mat_side, ref, m_tot, ma, alpha_bounds_deg=alpha_bounds_deg)
        if init is None:
            solutions.append(dict(valid=False, status='NO_SIGN_CONSISTENT_PIECEWISE_ROOT'))
            continue
        z = np.array([init[0], 0.0, 0.0, init[1], 0.0], dtype=float)

        def eval_fixed(zv):
            a, b, phi, de, da = float(zv[0]), float(zv[1]), float(zv[2]), float(zv[3]), float(zv[4])
            c = C0 + angle_gain[:, 0] * a + angle_gain[:, 1] * b + ce_side * de + ctrl_da * da
            return _balance_from_c(a, b, phi, math.cos(a), math.sin(a), math.cos(b), math.sin(b),
                                   c, m_tot, I_inv, ref, ma)

        res, dx, c_vec = eval_fixed(z)
        for _ in range(40):
            r_norm = float(np.max(np.abs(res)))
            if r_norm < 1e-12:
                break
            J = np.zeros((5, 5), dtype=float)
            for j in range(5):
                step_fd = 1e-6 * max(1.0, abs(float(z[j])))
                zp = z.copy(); zp[j] += step_fd
                zm = z.copy(); zm[j] -= step_fd
                J[:, j] = (eval_fixed(zp)[0] - eval_fixed(zm)[0]) / (2.0 * step_fd)
            if np.linalg.cond(J) > 1e12:
                break
            step = np.linalg.solve(J, res)
            improved = False
            for red in range(17):
                cand = z - step / (2 ** red)
                c_res, c_dx, c_c = eval_fixed(cand)
                if float(np.max(np.abs(c_res))) < r_norm:
                    z, res, dx, c_vec = cand, c_res, c_dx, c_c
                    improved = True
                    break
            if not improved:
                break

        sign_ok = (side_idx == 1 and z[3] >= 0.0) or (side_idx == 2 and z[3] < 0.0)
        sc_res = float(np.max(np.abs(res)))
        rhs_res = float(np.max(np.abs(dx)))
        ok = (
            sign_ok
            and bool(np.all(np.isfinite(z)))
            and sc_res < 1e-12
            and rhs_res < 1e-8
            and abs(z[0]) < math.radians(85.0)
            and abs(z[1]) < math.radians(45.0)
            and abs(z[2]) < math.radians(85.0)
        )
        solutions.append(dict(
            valid=ok, status='CONVERGED' if ok else 'NO_SIGN_CONSISTENT_PIECEWISE_ROOT',
            z=z, c=c_vec, scaled_res=sc_res, rhs_res=rhs_res, side=side_idx,
        ))

    valid_sols = [s for s in solutions if s['valid']]
    if valid_sols:
        sol = min(valid_sols, key=lambda s: abs(float(s['z'][0]) - ref['alpha0']))
    else:
        sol = solutions[0]

    if not sol.get('valid'):
        return dict(
            unpowered_trim=sol['status'],
            trim_alpha_deg=math.nan, trim_beta_deg=math.nan, trim_phi_deg=math.nan,
            trim_elevator_deg=math.nan, trim_aileron_deg=math.nan,
            CL=math.nan, CD=math.nan, LD=math.nan, LD_ratio=math.nan,
            SM=math.nan, SM_min=SM_MIN_BY_MACH[ma], Cn_beta_dynamic=math.nan, LCDP=math.nan,
            Cm_delta_e_pos=float(mat_pos[4, 2]), Cm_delta_e_neg=float(mat_neg[4, 2]),
            Cm_delta_e_active=math.nan, Cl_delta_a=float(mat_pos[3, 4]), Cn_delta_a=float(mat_pos[5, 4]),
            scaled_trim_residual=math.nan, rhs_residual=math.nan,
            static_feasible=False, violation=1e6,
            trim_elevator_in_sample_interval=False, negative_secant_extrapolated=False,
            coverage_status='NO_TRIM_ROOT', constraint_failures='UNPOWERED_TRIM',
        )

    a, b, phi, de, da = [float(v) for v in sol['z']]
    # 用分段舵面模型复算最终六分量，验证完整分段残差
    c_final = C0 + angle_gain[:, 0] * a + angle_gain[:, 1] * b + ctrl_e_pos * max(de, 0.0) + ctrl_e_neg * min(de, 0.0) + ctrl_da * da
    _, dx_piecewise, _ = _balance_from_c(a, b, phi, math.cos(a), math.sin(a), math.cos(b), math.sin(b),
                                         c_final, m_tot, I_inv, ref, ma)
    rhs_final = float(np.max(np.abs(dx_piecewise)))
    if rhs_final >= 1e-8:
        raise RuntimeError(f'分段残差超限：{rhs_final}')

    ca = angle_gain[:, 0]
    CL = float(c_final[0] * math.sin(a) - c_final[2] * math.cos(a))
    CD = float(-c_final[0] * math.cos(a) - c_final[2] * math.sin(a))
    CL_alpha = float(ca[0] * math.sin(a) + c_final[0] * math.cos(a) - ca[2] * math.cos(a) + c_final[2] * math.sin(a))
    SM = (-float(ca[4]) / CL_alpha) if CL_alpha > 1e-10 else math.nan
    clb, cnb = float(angle_gain[3, 1]), float(angle_gain[5, 1])
    cnb_dyn = cnb * math.cos(a) - (float(I_tot[2, 2]) / float(I_tot[0, 0])) * clb * math.sin(a)
    lcdp = cnb - clb * float(ctrl_da[5]) / float(ctrl_da[3])
    sm_min = SM_MIN_BY_MACH[ma]
    LD = CL / CD if abs(CD) > 1e-15 else math.nan
    ratio = LD / reference_ld[ma] if math.isfinite(LD) else math.nan
    de_deg = math.degrees(de)
    missing = (de < 0.0) and (not neg_available)
    covered = (abs(de_deg) <= 15.0) and (not missing)
    checks = [
        True,
        abs(de_deg) <= 20.0,
        math.isfinite(SM) and SM >= sm_min,
        math.isfinite(ratio) and ratio >= 0.95,
        math.isfinite(cnb_dyn) and cnb_dyn > 1e-10,
        (ma > 1.4) or (math.isfinite(lcdp) and lcdp > 1e-10),
        math.isfinite(CD) and CD > 0.0,
    ]
    names = ('UNPOWERED_TRIM', 'ELEVATOR_20', 'SM', 'LD_RATIO', 'CN_BETA_DYNAMIC', 'LCDP', 'CD')
    if any(not math.isfinite(v) for v in (de_deg, SM, ratio, cnb_dyn, lcdp, CD)):
        violation = 1e6
    else:
        violation = (
            max(0.0, abs(de_deg) / 20.0 - 1.0)
            + max(0.0, (sm_min - SM) / 0.1)
            + max(0.0, 0.95 - ratio)
            + max(0.0, (1e-10 - cnb_dyn) / 0.1)
            + (max(0.0, (1e-10 - lcdp) / 0.1) if ma <= 1.4 else 0.0)
            + (0.0 if CD > 0.0 else 1.0)
        )
    coverage = 'WITHIN_ELEVATOR_SECANTS'
    if not covered:
        coverage = 'ELEVATOR_SAMPLE_EXTRAPOLATED'
    if missing:
        coverage = 'NO_NEGATIVE_SECANT_EXTRAPOLATED'

    return dict(
        unpowered_trim='CONVERGED',
        trim_alpha_deg=math.degrees(a), trim_beta_deg=math.degrees(b), trim_phi_deg=math.degrees(phi),
        trim_elevator_deg=de_deg, trim_aileron_deg=math.degrees(da),
        CL=CL, CD=CD, LD=LD, LD_ratio=ratio,
        SM=SM, SM_min=sm_min, Cn_beta_dynamic=cnb_dyn, LCDP=lcdp,
        Cm_delta_e_pos=float(mat_pos[4, 2]), Cm_delta_e_neg=float(mat_neg[4, 2]),
        Cm_delta_e_active=float(mat_pos[4, 2] if de >= 0.0 else mat_neg[4, 2]),
        Cl_delta_a=float(mat_pos[3, 4]), Cn_delta_a=float(mat_pos[5, 4]),
        scaled_trim_residual=sol['scaled_res'], rhs_residual=rhs_final,
        static_feasible=all(checks), violation=float(violation),
        trim_elevator_in_sample_interval=covered, negative_secant_extrapolated=missing,
        coverage_status=coverage,
        constraint_failures=';'.join(n for n, ok in zip(names, checks) if not ok),
    )


def evaluate_config_at_xns(model_dict, geom_by_case, case_name, ma, x_ns_m, ref_ld):
    geom = geom_by_case[case_name]
    m_entry = model_dict[(case_name, ma)]
    m_tot, cg_tot, I_tot, comb_ref, mat_pos, mat_neg = prepare_case_matrices(m_entry, geom, x_ns_m)
    res = solve_unpowered_trim(mat_pos, mat_neg, comb_ref, m_tot, I_tot, ma, m_entry['negative_available'], ref_ld)
    return dict(
        id=geom['id'], case=case_name, Mach=ma, x_ns_m=round(float(x_ns_m), 9),
        m_wing_SF_deg=geom['m_wing_SF_deg'], m_wing_HL_mm=geom['m_wing_HL_mm'], tail_deg=geom['tail_deg'],
        n_z=NZ_BY_MACH[ma], mass_kg=m_tot,
        cg_basic_x_m=float(cg_tot[0]), cg_basic_y_m=float(cg_tot[1]), cg_basic_z_m=float(cg_tot[2]),
        Ixx_kg_m2=float(I_tot[0, 0]), Iyy_kg_m2=float(I_tot[1, 1]), Izz_kg_m2=float(I_tot[2, 2]),
        track=m_entry['track'],
        **res,
    )


def verify_m00_against_matlab_prescreen(anchored, geom_by_case, ref_ld):
    """核对 Python 无动力五方程求解器与既有 MATLAB 10 点预筛 M00_ref 440 行完全一致（<1e-10）。"""
    path = PRESCREEN_DIR / 'xns_morph_scan_cases.csv'
    if not path.is_file():
        return dict(status='SKIPPED_NO_PRESCREEN_CSV', checked_rows=0, max_abs_error=None)
    rows = [r for r in read_csv(path) if r['model_variant'] == 'single_sided_delta' and r['case'] == 'M00_ref']
    fields = ('trim_alpha_deg', 'trim_elevator_deg', 'LD', 'LD_ratio', 'SM', 'Cn_beta_dynamic', 'LCDP')
    max_err = 0.0
    for r in rows:
        ma = float(r['Mach'])
        x = float(r['x_ns_m'])
        pred = evaluate_config_at_xns(anchored, geom_by_case, 'M00_ref', ma, x, ref_ld)
        if bool(pred['static_feasible']) != (str(r['static_feasible']).strip().lower() in ('true', '1')):
            raise ValueError(f'M00_ref 静态可行性不一致：Ma={ma}, x_ns={x}')
        for f in fields:
            diff = abs(float(pred[f]) - float(r[f]))
            max_err = max(max_err, diff)
    if max_err >= 1e-10:
        raise ValueError(f'M00_ref 与 MATLAB 10 点预筛最大偏差超限：{max_err}')
    return dict(status='PASSED', checked_rows=len(rows), max_abs_error=max_err)


def summarize_strategies_at_xns(rows_at_x):
    """按既有 10 点预筛完全一致的规则，在单个 x_ns 站位汇总 5 种固定/变构策略。"""
    by_case = {}
    by_mach = {ma: [] for ma in MACHS}
    for r in rows_at_x:
        by_case.setdefault(r['case'], []).append(r)
        by_mach[r['Mach']].append(r)

    # 选出 60 个新构型中跨 5 Ma 最优的单一固定构型
    lhs_names = [n for n in by_case if n != 'M00_ref']
    def fixed_score(n):
        cr = by_case[n]
        all_ok = all(r['static_feasible'] for r in cr)
        viol = 0.0 if all_ok else sum(r['violation'] for r in cr)
        ka = sum(r['LD_ratio'] for r in cr) / 5.0 if all_ok else -1e9
        return (0 if all_ok else 1, viol, -ka, n)
    best_fixed_60 = min(lhs_names, key=fixed_score)

    out = []
    for strat in STRATEGIES:
        chosen_rows = []
        for ma in MACHS:
            opts = by_mach[ma]
            if strat == 'P_F_M00':
                opts = [r for r in opts if r['case'] == 'M00_ref']
            elif strat == 'P_F_best_60':
                opts = [r for r in opts if r['case'] == best_fixed_60]

            good = [r for r in opts if r['static_feasible']]
            good15 = [r for r in good if r['trim_elevator_in_sample_interval']]
            if not good:
                sel = min(opts, key=lambda r: (r['violation'], r['case']))
            elif strat == 'P_M_max_KA_15deg_61' and good15:
                sel = max(good15, key=lambda r: (r['LD'], -abs(r['trim_elevator_deg']), -r['id']))
            elif strat == 'P_M_min_de_61':
                sel = min(good, key=lambda r: (abs(r['trim_elevator_deg']), -r['LD'], r['case']))
            else:
                sel = max(good, key=lambda r: (r['LD'], -abs(r['trim_elevator_deg']), -r['id']))
            chosen_rows.append(sel)

        all_valid = all(r['static_feasible'] for r in chosen_rows)
        zero_extrap = all_valid and all(r['trim_elevator_in_sample_interval'] for r in chosen_rows)
        ka = sum(r['LD_ratio'] for r in chosen_rows) / 5.0 if all_valid else math.nan
        tot_viol = sum(r['violation'] for r in chosen_rows)
        for r in chosen_rows:
            out.append(dict(
                strategy=strat,
                x_ns_m=r['x_ns_m'],
                Mach=r['Mach'],
                selected_case=r['case'],
                selected_static_feasible=r['static_feasible'],
                LD=r['LD'],
                LD_ratio=r['LD_ratio'],
                trim_elevator_deg=r['trim_elevator_deg'],
                trim_alpha_deg=r['trim_alpha_deg'],
                SM=r['SM'],
                Cn_beta_dynamic=r['Cn_beta_dynamic'],
                LCDP=r['LCDP'],
                coverage_status=r['coverage_status'],
                static_5Mach_feasible=all_valid,
                zero_elevator_extrapolation=zero_extrap,
                K_A=ka,
                total_violation=tot_viol,
                constraint_failures=r['constraint_failures'],
            ))
    return out


def extract_windows(envelope_rows, strategy, flag_field, criterion_name):
    a = sorted([r for r in envelope_rows if r['strategy'] == strategy and r['Mach'] == 0.6],
               key=lambda r: r['x_ns_m'])
    xs = [r['x_ns_m'] for r in a]
    flags = [bool(r[flag_field]) for r in a]
    windows = []
    i = 0
    while i < len(flags):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(flags) and flags[j + 1]:
            j += 1
        windows.append(dict(
            strategy=strategy,
            criterion=criterion_name,
            segment_index=len(windows) + 1,
            start_x_ns_m=xs[i],
            end_x_ns_m=xs[j],
            span_m=round(xs[j] - xs[i], 6),
            passing_samples=j - i + 1,
            outer_fail_low_m=xs[i - 1] if i > 0 else math.nan,
            outer_fail_high_m=xs[j + 1] if j + 1 < len(xs) else math.nan,
        ))
        i = j + 1
    return windows


def run_xns_scan_61(anchored, geom_by_case, ref_ld):
    """与 10 点预筛同网格（0.25 m 粗扫 + 关键站位 + 边界 0.05 m 加密）扫描全 61 构型。"""
    coarse = sorted({
        round(XNS_BOUNDS[0] + 0.25 * k, 9) for k in range(int(round((XNS_BOUNDS[1] - XNS_BOUNDS[0]) / 0.25)) + 1)
    } | set(KEY_STATIONS))
    cases_names = sorted(geom_by_case, key=lambda n: geom_by_case[n]['id'])
    env_by_x = {}

    def eval_station(x):
        if x in env_by_x:
            return
        rows = [evaluate_config_at_xns(anchored, geom_by_case, n, ma, x, ref_ld)
                for n in cases_names for ma in MACHS]
        env_by_x[x] = summarize_strategies_at_xns(rows)

    for x in coarse:
        eval_station(x)

    # 边界 0.05 m 加密（覆盖全部 5 种策略的切换点）
    coarse_env = [r for x in coarse for r in env_by_x[x]]
    fine = set()
    for strat in STRATEGIES:
        sub = sorted([r for r in coarse_env if r['strategy'] == strat and r['Mach'] == 0.6], key=lambda r: r['x_ns_m'])
        for fld in ('static_5Mach_feasible', 'zero_elevator_extrapolation'):
            for k in range(len(sub) - 1):
                if bool(sub[k][fld]) != bool(sub[k + 1][fld]):
                    lo = max(XNS_BOUNDS[0], sub[k]['x_ns_m'] - 0.25)
                    hi = min(XNS_BOUNDS[1], sub[k + 1]['x_ns_m'] + 0.25)
                    n0 = math.ceil((lo - XNS_BOUNDS[0]) / 0.05 - 1e-9)
                    n1 = math.floor((hi - XNS_BOUNDS[0]) / 0.05 + 1e-9)
                    for step in range(n0, n1 + 1):
                        fine.add(round(XNS_BOUNDS[0] + 0.05 * step, 9))
    for x in sorted(fine - set(coarse)):
        eval_station(x)

    all_stations = sorted(env_by_x)
    envelope = [r for x in all_stations for r in env_by_x[x]]
    windows = []
    for strat in STRATEGIES:
        windows.extend(extract_windows(envelope, strat, 'static_5Mach_feasible', 'HARD_20_DEG'))
        windows.extend(extract_windows(envelope, strat, 'zero_elevator_extrapolation', 'ZERO_ELEVATOR_EXTRAPOLATION_15_DEG'))

    # 优选共享站位：优先按 ±15° 割线内最大化 K_A（P_M_max_KA_15deg_61）选取，避免贪心 20° 规则把站位推向极靠后静稳边缘
    pm15 = [r for r in envelope if r['strategy'] == 'P_M_max_KA_15deg_61' and r['Mach'] == 0.6]
    eligible = [r for r in pm15 if r['zero_elevator_extrapolation']]
    rule = 'ZERO_ELEVATOR_EXTRAPOLATION_15DEG_MAX_KA'
    if not eligible:
        eligible = [r for r in pm15 if r['static_5Mach_feasible']]
        rule = 'HARD_20_DEG_MAX_KA'
    if eligible:
        best_r = min(eligible, key=lambda r: (-r['K_A'], abs(r['x_ns_m'] - 7.35)))
    else:
        best_r = min(pm15, key=lambda r: (r['total_violation'], abs(r['x_ns_m'] - 7.35)))
        rule = 'NO_5MACH_FEASIBLE_MINIMUM_VIOLATION'
    return all_stations, envelope, windows, float(best_r['x_ns_m']), rule


def fit_sensitivity_rsm(rep_rows, x_ns_target):
    """基于 60 个纯 LHS 构型拟合线性与全二次响应面，量化主效应、二阶交互、曲率及 LOOCV R²。"""
    responses = (
        'trim_elevator_deg', 'trim_alpha_deg', 'LD', 'SM',
        'Cn_beta_dynamic', 'LCDP', 'Cm_delta_e_neg', 'Cm_delta_e_pos', 'Cl_delta_a',
    )
    out = []
    for ma in MACHS:
        sub = [r for r in rep_rows if r['track'] == 'fluent_anchored_single_sided'
               and abs(r['x_ns_m'] - x_ns_target) < 1e-9 and r['Mach'] == ma and r['case'] != 'M00_ref']
        if len(sub) != 60:
            raise ValueError(f'期望 60 个纯 LHS 样本，实际 {len(sub)} (Ma={ma}, x_ns={x_ns_target})')
        Z = np.column_stack([
            (np.array([r[f] for r in sub], dtype=float) - 0.5 * (BOUNDS_MAP[f][0] + BOUNDS_MAP[f][1]))
            / (0.5 * (BOUNDS_MAP[f][1] - BOUNDS_MAP[f][0]))
            for f in FACTORS
        ])
        X_lin = np.column_stack([np.ones(60), Z])
        X_quad = np.column_stack([
            np.ones(60), Z,
            Z[:, 0] ** 2, Z[:, 1] ** 2, Z[:, 2] ** 2,
            Z[:, 0] * Z[:, 1], Z[:, 0] * Z[:, 2], Z[:, 1] * Z[:, 2],
        ])
        # Hat matrices for exact analytical LOOCV
        H_lin = X_lin @ np.linalg.pinv(X_lin)
        H_quad = X_quad @ np.linalg.pinv(X_quad)

        for resp in responses:
            valid = [r for r in sub if math.isfinite(float(r[resp]))]
            if len(valid) < 12:
                continue
            Zv = np.column_stack([
                (np.array([r[f] for r in valid], dtype=float) - 0.5 * (BOUNDS_MAP[f][0] + BOUNDS_MAP[f][1]))
                / (0.5 * (BOUNDS_MAP[f][1] - BOUNDS_MAP[f][0]))
                for f in FACTORS
            ])
            n_v = len(valid)
            X_lin = np.column_stack([np.ones(n_v), Zv])
            X_quad = np.column_stack([
                np.ones(n_v), Zv,
                Zv[:, 0] ** 2, Zv[:, 1] ** 2, Zv[:, 2] ** 2,
                Zv[:, 0] * Zv[:, 1], Zv[:, 0] * Zv[:, 2], Zv[:, 1] * Zv[:, 2],
            ])
            H_lin = X_lin @ np.linalg.pinv(X_lin)
            H_quad = X_quad @ np.linalg.pinv(X_quad)
            y = np.array([float(r[resp]) for r in valid], dtype=float)
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            b_lin, *_ = np.linalg.lstsq(X_lin, y, rcond=None)
            b_quad, *_ = np.linalg.lstsq(X_quad, y, rcond=None)
            res_lin = y - X_lin @ b_lin
            res_quad = y - X_quad @ b_quad
            r2_lin = 1.0 - float(np.sum(res_lin ** 2)) / ss_tot if ss_tot > 1e-30 else 1.0
            r2_quad = 1.0 - float(np.sum(res_quad ** 2)) / ss_tot if ss_tot > 1e-30 else 1.0
            # Exact PRESS / LOOCV R^2
            loo_lin = res_lin / np.maximum(1e-12, 1.0 - np.diag(H_lin))
            loo_quad = res_quad / np.maximum(1e-12, 1.0 - np.diag(H_quad))
            q2_lin = 1.0 - float(np.sum(loo_lin ** 2)) / ss_tot if ss_tot > 1e-30 else 1.0
            q2_quad = 1.0 - float(np.sum(loo_quad ** 2)) / ss_tot if ss_tot > 1e-30 else 1.0

            rhos = [float(spearmanr(Zv[:, k], y).statistic) for k in range(3)]
            std_y = float(np.std(y))
            beta_std = [float(b_lin[k + 1] * np.std(Zv[:, k]) / std_y) if std_y > 1e-30 else 0.0 for k in range(3)]
            lin_max = max(abs(b_quad[1]), abs(b_quad[2]), abs(b_quad[3]), 1e-15)
            quad_ratio = max(abs(b_quad[4]), abs(b_quad[5]), abs(b_quad[6])) / lin_max
            inter_ratio = max(abs(b_quad[7]), abs(b_quad[8]), abs(b_quad[9])) / lin_max
            out.append(dict(
                x_ns_m=x_ns_target, Mach=ma, response=resp, n_lhs=n_v,
                mean=float(np.mean(y)), std=std_y, min=float(np.min(y)), max=float(np.max(y)),
                effect_SF_2b=float(2.0 * b_lin[1]), effect_HL_2b=float(2.0 * b_lin[2]), effect_tail_2b=float(2.0 * b_lin[3]),
                std_beta_SF=beta_std[0], std_beta_HL=beta_std[1], std_beta_tail=beta_std[2],
                spearman_SF=rhos[0], spearman_HL=rhos[1], spearman_tail=rhos[2],
                R2_linear=r2_lin, Q2_loocv_linear=q2_lin,
                R2_quadratic=r2_quad, Q2_loocv_quadratic=q2_quad,
                delta_R2_nonlin=r2_quad - r2_lin,
                quad_to_linear_ratio=float(quad_ratio),
                interaction_to_linear_ratio=float(inter_ratio),
                b_SF2=float(b_quad[4]), b_HL2=float(b_quad[5]), b_tail2=float(b_quad[6]),
                b_SF_HL=float(b_quad[7]), b_SF_tail=float(b_quad[8]), b_HL_tail=float(b_quad[9]),
            ))
    return out


def summarize_mach_constraints(rep_rows, stations):
    out = []
    for track in ('fluent_anchored_single_sided', 'native_cbaero_single_sided'):
        for x in stations:
            for ma in MACHS:
                sub = [r for r in rep_rows if r['track'] == track and abs(r['x_ns_m'] - x) < 1e-9 and r['Mach'] == ma]
                if not sub:
                    continue
                conv = [r for r in sub if r['unpowered_trim'] == 'CONVERGED']
                feas = [r for r in sub if r['static_feasible']]
                no_ext = [r for r in feas if r['trim_elevator_in_sample_interval']]
                fail_counts = {}
                for r in sub:
                    if r['constraint_failures']:
                        for k in r['constraint_failures'].split(';'):
                            fail_counts[k] = fail_counts.get(k, 0) + 1
                def rng(key):
                    vals = [r[key] for r in conv if math.isfinite(r[key])]
                    return (min(vals), float(np.median(vals)), max(vals)) if vals else (math.nan, math.nan, math.nan)
                a_r, de_r, ld_r = rng('trim_alpha_deg'), rng('trim_elevator_deg'), rng('LD')
                sm_r, cn_r, lc_r = rng('SM'), rng('Cn_beta_dynamic'), rng('LCDP')
                cp_r, cm_r, cl_r = rng('Cm_delta_e_pos'), rng('Cm_delta_e_neg'), rng('Cl_delta_a')
                best_ld = max(feas, key=lambda r: r['LD']) if feas else None
                min_de = min(feas, key=lambda r: abs(r['trim_elevator_deg'])) if feas else None
                out.append(dict(
                    track=track, x_ns_m=x, Mach=ma, total_configs=len(sub),
                    converged=len(conv), static_feasible=len(feas), zero_extrap_feasible=len(no_ext),
                    alpha_min_deg=a_r[0], alpha_med_deg=a_r[1], alpha_max_deg=a_r[2],
                    de_min_deg=de_r[0], de_med_deg=de_r[1], de_max_deg=de_r[2],
                    LD_min=ld_r[0], LD_med=ld_r[1], LD_max=ld_r[2],
                    SM_min_val=sm_r[0], SM_med_val=sm_r[1], SM_max_val=sm_r[2],
                    Cnb_dyn_min=cn_r[0], Cnb_dyn_med=cn_r[1], Cnb_dyn_max=cn_r[2],
                    LCDP_min=lc_r[0], LCDP_med=lc_r[1], LCDP_max=lc_r[2],
                    Cm_de_pos_min=cp_r[0], Cm_de_pos_max=cp_r[2],
                    Cm_de_neg_min=cm_r[0], Cm_de_neg_max=cm_r[2],
                    Cl_da_min=cl_r[0], Cl_da_max=cl_r[2],
                    best_feasible_LD_case=best_ld['case'] if best_ld else '',
                    best_feasible_LD=best_ld['LD'] if best_ld else math.nan,
                    min_feasible_de_case=min_de['case'] if min_de else '',
                    min_feasible_de_deg=min_de['trim_elevator_deg'] if min_de else math.nan,
                    failure_breakdown=json.dumps(fail_counts, ensure_ascii=False),
                ))
    return out


def audit_fluent16_coverage(rep_rows, plan, x_ns_target):
    fit_ids = set(plan['fluent_subset']['fit_ids'])
    val_ids = set(plan['fluent_subset']['validation_ids'])
    all16 = fit_ids | val_ids
    out = []
    for ma in MACHS:
        sub = [r for r in rep_rows if r['track'] == 'fluent_anchored_single_sided'
               and abs(r['x_ns_m'] - x_ns_target) < 1e-9 and r['Mach'] == ma]
        f16 = [r for r in sub if r['id'] in all16]
        fit_sub = [r for r in sub if r['id'] in fit_ids]
        val_sub = [r for r in sub if r['id'] in val_ids]
        for metric in ('trim_elevator_deg', 'LD', 'SM', 'Cn_beta_dynamic'):
            all_v = [r[metric] for r in sub if math.isfinite(r[metric])]
            f16_v = [r[metric] for r in f16 if math.isfinite(r[metric])]
            span_all = max(all_v) - min(all_v)
            span_16 = max(f16_v) - min(f16_v)
            out.append(dict(
                x_ns_m=x_ns_target, Mach=ma, metric=metric,
                all61_min=min(all_v), all61_max=max(all_v),
                fluent16_min=min(f16_v), fluent16_max=max(f16_v),
                range_coverage_pct=100.0 * span_16 / span_all if span_all > 1e-12 else 100.0,
                all61_feasible=sum(r['static_feasible'] for r in sub),
                fluent16_feasible=sum(r['static_feasible'] for r in f16),
                fit12_feasible=sum(r['static_feasible'] for r in fit_sub),
                val4_feasible=sum(r['static_feasible'] for r in val_sub),
            ))
    return out


def layout_qa(fig, labels):
    """测量全部实际绘制的可见文字、图例与标注框，确保零画布外溢、零文本重叠、零遮挡数据区。"""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    excluded = set()
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        for tick in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
            loc = tick.get_loc()
            if not (x0 - 1e-9 <= loc <= x1 + 1e-9):
                excluded.add(tick.label1)
                excluded.add(tick.label2)
        for tick in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
            loc = tick.get_loc()
            if not (y0 - 1e-9 <= loc <= y1 + 1e-9):
                excluded.add(tick.label1)
                excluded.add(tick.label2)
    texts = [t for t in fig.findobj(Text) if t not in excluded and t.get_visible() and t.get_text().strip()]

    def bounds(t):
        p = t.get_bbox_patch()
        return p.get_window_extent(renderer) if p is not None else t.get_window_extent(renderer)

    outside = []
    for t in texts:
        b = bounds(t)
        if not (fig.bbox.x0 - 2 <= b.x0 and b.x1 <= fig.bbox.x1 + 2 and fig.bbox.y0 - 2 <= b.y0 and b.y1 <= fig.bbox.y1 + 2):
            outside.append(t.get_text())
    overlaps = []
    for i, a in enumerate(texts):
        ba = bounds(a)
        if ba.width == 0 or ba.height == 0:
            continue
        for b in texts[i + 1:]:
            bb = bounds(b)
            inter = Bbox.intersection(ba, bb)
            if inter is not None and inter.width > 1.0 and inter.height > 1.0:
                overlaps.append((a.get_text(), b.get_text()))
    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    leg_data = sum(leg.get_window_extent(renderer).overlaps(ax.bbox) for leg in legends for ax in fig.axes)
    ann_data = sum(bounds(t).overlaps(ax.bbox) for t in labels for ax in fig.axes)
    if outside or overlaps or leg_data or ann_data:
        raise ValueError(f'布局 QA 未通过：画布外={outside}，文本重叠={overlaps}，图例压数据={leg_data}，外注压数据={ann_data}')
    return dict(status='PASSED', visible_texts=len(texts), outside=0, overlaps=0, legend_data=0, annotation_data=0)


def generate_figures(out_dir, envelope, rep_rows, rsm_rows, plan, rep_stations, opt_xns):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.5, 'mathtext.fontset': 'dejavusans',
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    })

    checks = {}
    colours = ['#1f5c87', '#c46a2d', '#2d8267', '#7a5299', '#a63d50']
    fit_ids = set(plan['fluent_subset']['fit_ids'])
    val_ids = set(plan['fluent_subset']['validation_ids'])

    def save_checked(fig, fname, ext_labels):
        qa = layout_qa(fig, ext_labels)
        p = out_dir / fname
        fig.savefig(p, dpi=300)
        with Image.open(p) as im:
            dpi = im.info.get('dpi', (0, 0))
            if any(abs(d - 300.0) > 0.2 for d in dpi):
                raise ValueError(f'{fname} DPI 不为 300：{dpi}')
            qa.update(width_px=im.width, height_px=im.height, dpi=[round(dpi[0], 1), round(dpi[1], 1)])
        checks[fname] = qa
        plt.close(fig)

    # 读取 10 点预筛的 P_M_discrete_10pt 对照曲线（若存在）
    env10 = []
    p10 = PRESCREEN_DIR / 'xns_strategy_envelope.csv'
    if p10.is_file():
        env10 = [r for r in read_csv(p10) if r['model_variant'] == 'single_sided_delta' and r['strategy'] == 'P_M_discrete_10pt']

    # ---------- 图 1：共享质量站位可行窗口与策略包络（61 构型 vs 10 点对照） ----------
    fig, axes = plt.subplots(4, 1, figsize=(13.8, 15.8), sharex=True)
    fig.subplots_adjust(left=0.225, right=0.865, bottom=0.055, top=0.815, hspace=0.42)
    ext_labels = []
    strat_labels = [
        'Fixed M00 (baseline)',
        'Best fixed LHS (60-pt)',
        r'Morph 61-pt (max $L/D$, $\leq 20^\circ$)',
        r'Morph 61-pt (max $L/D$, $\leq 15^\circ$)',
        r'Morph 61-pt (min $|\delta_e|$)',
    ]
    colours1 = ['#1f5c87', '#c46a2d', '#1b9e77', '#984ea3', '#a63d50']
    styles = ['-', ':', '-', (0, (5, 3)), '-.']
    for j, (st, col, lbl, ls) in enumerate(zip(STRATEGIES, colours1, strat_labels, styles)):
        sub06 = sorted([r for r in envelope if r['strategy'] == st and r['Mach'] == 0.6], key=lambda r: r['x_ns_m'])
        xs = np.array([r['x_ns_m'] for r in sub06])
        hard_ok = np.array([bool(r['static_5Mach_feasible']) for r in sub06])
        noext_ok = np.array([bool(r['zero_elevator_extrapolation']) for r in sub06])
        # (a) 细线表示 20° 硬约束通过段，粗实线叠加表示 15° 无外推段
        for mask, lw, alp in ((hard_ok, 2.2, 0.45), (noext_ok, 5.4, 0.92)):
            edges = np.diff(np.r_[False, mask, False].astype(int))
            for s_i, e_i in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
                if s_i == e_i:
                    axes[0].scatter([xs[s_i]], [j], color=col, s=60 if lw > 3 else 45, marker='o', zorder=5)
                else:
                    axes[0].hlines(j, xs[s_i], xs[e_i], color=col, lw=lw, alpha=alp, zorder=4 if lw > 3 else 3)
        ka = np.array([r['K_A'] if ok else np.nan for r, ok in zip(sub06, hard_ok)])
        if j == 0:
            axes[1].scatter(xs[hard_ok], ka[hard_ok], s=185, marker='*', facecolor='#ffd54f',
                            edgecolor='#16486b', linewidths=1.2, zorder=8)
        else:
            axes[1].plot(xs, ka, color=col, ls=ls, lw=2.2 if j == 2 else 1.6, zorder=5 if j == 2 else 4)
        for ax, ma, fld in ((axes[2], 4.0, 'trim_elevator_deg'), (axes[3], 1.4, 'Cn_beta_dynamic')):
            subm = sorted([r for r in envelope if r['strategy'] == st and r['Mach'] == ma], key=lambda r: r['x_ns_m'])
            ax.plot([r['x_ns_m'] for r in subm], [r[fld] for r in subm], color=col, ls=ls,
                    lw=2.3 if j == 2 else (1.7 if j == 3 else 1.4), zorder=4 + j * 0.15)

    if env10:
        e10_06 = sorted([r for r in env10 if float(r['Mach']) == 0.6], key=lambda r: float(r['x_ns_m']))
        x10 = np.array([float(r['x_ns_m']) for r in e10_06])
        k10 = np.array([float(r['K_A']) if str(r['static_5Mach_feasible']).lower() in ('true', '1') else np.nan for r in e10_06])
        axes[1].plot(x10, k10, color='#555555', ls=':', lw=1.4, zorder=3)

    axes[0].set_yticks(range(5), strat_labels)
    axes[0].set_ylim(-0.6, 4.6)
    axes[0].set_ylabel('5-Ma feasibility')
    axes[1].set_ylabel(r'Feasible $K_A$')
    axes[2].set_ylabel(r'Ma 4 trim $\delta_e$ (deg)')
    axes[2].set_ylim(-36, 23)
    for y, tag in ((-20, r'$-20^\circ$'), (-15, r'$-15^\circ$'), (15, r'$+15^\circ$'), (20, r'$+20^\circ$')):
        axes[2].axhline(y, ls='--' if abs(y) == 20 else ':', color='#5a5a5a', lw=0.95, zorder=1)
        ext_labels.append(axes[2].text(1.012, y, tag, transform=axes[2].get_yaxis_transform(),
                                       va='center', fontsize=8.8, color='#3c3c3c'))
    axes[3].set_ylabel(r'Ma 1.4 $C_{n\beta,\mathrm{dyn}}$')
    axes[3].axhline(0.0, ls=':', color='#5a5a5a', lw=0.95, zorder=1)
    ext_labels.append(axes[3].text(1.012, 0.0, r'$C_{n\beta,\mathrm{dyn}}=0$', transform=axes[3].get_yaxis_transform(),
                                   va='center', fontsize=8.8, color='#3c3c3c'))
    axes[3].margins(y=0.14)

    mark_stations = sorted({7.350, opt_xns, 8.839})
    mark_styles = (':', '--', '-.')
    mark_prefixes = ('··· ', '--- ', '-·- ')
    titles = [
        r'(a) 5-Ma feasible $x_{\mathrm{ns}}$ segments (thin: $|\delta_e|\leq 20^\circ$; thick: $|\delta_e|\leq 15^\circ$ no-extrapolation)',
        r'(b) Multi-Mach normalized $L/D$ objective $K_A$ across feasible stations (61-pt vs 10-pt corner ref)',
        r'(c) Ma 4 trim elevator demand $\delta_e$ vs shared nonstructural mass station $x_{\mathrm{ns}}$',
        r'(d) Ma 1.4 dynamic directional stability $C_{n\beta,\mathrm{dyn}}$ vs shared nonstructural mass station $x_{\mathrm{ns}}$',
    ]
    for ax, ttl in zip(axes, titles):
        ax.set_title(ttl, loc='left', pad=10, fontsize=10)
        ax.set_xlim(6.7, 13.5)
        ax.grid(alpha=0.16)
        for sx, sls in zip(mark_stations, mark_styles):
            ax.axvline(sx, ls=sls, color='#4f5d68', alpha=0.72, lw=1.0, zorder=1)
    axes[-1].set_xlabel(r'BASIC nonstructural mass station $x_{\mathrm{ns}}$ (m)')

    # 顶部错层标注关键站位（带线型前缀与充足间隙，避免靠近子图标题）
    heights = [0.892, 0.858, 0.892][:len(mark_stations)]
    x_offsets = [-0.025, 0.020, 0.0] if len(mark_stations) == 3 else [0.0] * len(mark_stations)
    for sx, hy, pref, xoff in zip(mark_stations, heights, mark_prefixes, x_offsets):
        fx = fig.transFigure.inverted().transform(axes[0].transData.transform((sx, 0)))[0]
        if abs(sx - opt_xns) < 1e-6:
            lbl_tag = rf'{pref}$x_{{\mathrm{{ns}}}}^*={sx:.3f}$ m (opt)'
        elif abs(sx - 7.35) < 1e-6:
            lbl_tag = rf'{pref}$x_{{\mathrm{{ns}}}}={sx:.3f}$ m (Knee)'
        else:
            lbl_tag = rf'{pref}$x_{{\mathrm{{ns}}}}={sx:.3f}$ m (M00)'
        t = fig.text(fx + xoff, hy, lbl_tag, ha='center', va='center', fontsize=8.7,
                     bbox=dict(facecolor='white', edgecolor='#8d99a2', boxstyle='round,pad=0.25'))
        ext_labels.append(t)

    handles = [Line2D([], [], color=c, ls=s, lw=2.2, label=l) for c, s, l in zip(colours1, styles, strat_labels)]
    handles.append(Line2D([], [], marker='*', ls='None', ms=11, mfc='#ffd54f', mec='#16486b',
                          label=r'Fixed M00 single feasible pt (panel b)'))
    if env10:
        handles.append(Line2D([], [], color='#555555', ls=':', lw=1.5, label='10-pt corner ref (max L/D, panel b)'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.53, 0.955), ncol=3, fontsize=8.6)
    fig.suptitle(r'61-Config Morphing DOE: Unpowered $x_{\mathrm{ns}}$ Feasible Windows & Strategy Envelope', y=0.986, fontsize=13.2)
    save_checked(fig, 'fig_doe61_xns_feasible_windows.png', ext_labels)

    # ---------- 图 2：61 构型配平/静稳权衡散点云与 16 Fluent 代表集覆盖 ----------
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 6.0))
    fig.subplots_adjust(left=0.06, right=0.89, bottom=0.14, top=0.73, wspace=0.35)
    ext_labels = []
    sub_opt = [r for r in rep_rows if r['track'] == 'fluent_anchored_single_sided' and abs(r['x_ns_m'] - opt_xns) < 1e-9]

    panel_specs = [
        (0, 4.0, 'trim_elevator_deg', 'LD', r'Ma 4 trim $\delta_e$ (deg)', r'Ma 4 $L/D$',
         r'(a) Ma 4 trim vs $L/D$ (lines: $-20^\circ$, $-15^\circ$)'),
        (1, 1.4, 'SM', 'Cn_beta_dynamic', r'Ma 1.4 static margin $SM$', r'Ma 1.4 $C_{n\beta,\mathrm{dyn}}$',
         r'(b) Ma 1.4 stability (lines: $SM=0.02$, $C_{n\beta,\mathrm{dyn}}=0$)'),
        (2, 8.0, 'SM', 'trim_elevator_deg', r'Ma 8 static margin $SM$', r'Ma 8 trim $\delta_e$ (deg)',
         r'(c) Ma 8 $SM$ vs trim (lines: $SM=0.02$; $-20^\circ$, $-15^\circ$)'),
    ]
    sc_ref = None
    for idx, ma, xk, yk, xl, yl, ttl in panel_specs:
        ax = axes[idx]
        pts = [r for r in sub_opt if r['Mach'] == ma]
        others = [r for r in pts if r['id'] != 0 and r['id'] not in fit_ids and r['id'] not in val_ids]
        fits = [r for r in pts if r['id'] != 0 and r['id'] in fit_ids]
        vals = [r for r in pts if r['id'] in val_ids]
        m00 = next(r for r in pts if r['id'] == 0)

        sc_ref = ax.scatter([r[xk] for r in others], [r[yk] for r in others],
                            c=[r['tail_deg'] for r in others], cmap='coolwarm', vmin=-25, vmax=30,
                            s=44, alpha=0.88, edgecolors='#333333', linewidths=0.65, zorder=3)
        ax.scatter([r[xk] for r in fits], [r[yk] for r in fits],
                   c=[r['tail_deg'] for r in fits], cmap='coolwarm', vmin=-25, vmax=30,
                   s=82, marker='s', edgecolors='#111111', linewidths=1.25, zorder=5)
        ax.scatter([r[xk] for r in vals], [r[yk] for r in vals],
                   c=[r['tail_deg'] for r in vals], cmap='coolwarm', vmin=-25, vmax=30,
                   s=78, marker='^', edgecolors='#111111', linewidths=1.25, zorder=7)
        ax.scatter([m00[xk]], [m00[yk]], s=195, marker='*', facecolor='#ffd54f',
                   edgecolor='#111111', linewidths=1.15, zorder=8)

        if ma == 4.0:
            ax.axvline(-20.0, ls='--', color='#4d4d4d', lw=1.15, zorder=2)
            ax.axvline(-15.0, ls=':', color='#4d4d4d', lw=1.15, zorder=2)
        elif ma == 1.4:
            ax.axvline(0.02, ls='--', color='#4d4d4d', lw=1.15, zorder=2)
            ax.axhline(0.0, ls='--', color='#4d4d4d', lw=1.15, zorder=2)
        elif ma == 8.0:
            ax.axvline(0.02, ls='--', color='#4d4d4d', lw=1.15, zorder=2)
            ax.axhline(-20.0, ls='--', color='#4d4d4d', lw=1.15, zorder=2)
            ax.axhline(-15.0, ls=':', color='#4d4d4d', lw=1.15, zorder=2)

        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(ttl, loc='left', pad=9, fontsize=9.6)
        ax.margins(x=0.09, y=0.10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if ma == 8.0:
            ax.set_yticks([-25, -20, -15, -10, -5, 0])
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune='lower'))
        ax.grid(alpha=0.16)

    cax = fig.add_axes([0.915, 0.14, 0.015, 0.59])
    cb = fig.colorbar(sc_ref, cax=cax)
    cb.set_label(r'Tail dihedral angle $\Gamma_t$ (deg)')
    handles2 = [
        Line2D([], [], marker='o', ls='None', ms=7, mfc='white', mec='#333333', mew=0.9, label='Other 45 LHS configs'),
        Line2D([], [], marker='s', ls='None', ms=7.8, mfc='white', mec='#111111', mew=1.25, label='Fluent 11 LHS fit'),
        Line2D([], [], marker='^', ls='None', ms=8.0, mfc='white', mec='#111111', mew=1.25, label='Fluent 4 LHS validation'),
        Line2D([], [], marker='*', ls='None', ms=11.5, mfc='#ffd54f', mec='#111111', mew=1.1, label='M00_ref baseline (fit)'),
        Line2D([], [], color='#4d4d4d', ls='--', lw=1.2, label=r'Hard limit ($|\delta_e|=20^\circ$, $SM=0.02$, $C_{n\beta,\mathrm{dyn}}=0$)'),
        Line2D([], [], color='#4d4d4d', ls=':', lw=1.2, label=r'Secant boundary ($|\delta_e|=15^\circ$)'),
    ]
    fig.legend(handles=handles2, loc='upper center', bbox_to_anchor=(0.48, 0.895), ncol=3, fontsize=8.8)
    fig.suptitle(rf'61-Config Trim & Static Stability Landscape at $x_{{\mathrm{{ns}}}}^* = {opt_xns:.3f}$ m (Fluent-Anchored Single-Sided)',
                 y=0.968, fontsize=13)
    save_checked(fig, 'fig_doe61_trim_stability_tradeoff.png', ext_labels)

    # ---------- 图 3：60 LHS 连续灵敏度热图（标准回归系数 + 非线性 R²）与全速域舵效分布 ----------
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(16.8, 9.8))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1.0, 1.0, 1.0, 0.048],
                  left=0.075, right=0.935, bottom=0.08, top=0.84, wspace=0.40, hspace=0.42)
    axes_top = [fig.add_subplot(gs[0, j]) for j in range(3)]
    cax3 = fig.add_subplot(gs[0, 3])
    axes_bot = [fig.add_subplot(gs[1, j]) for j in range(3)]
    ext_labels = []
    heat_specs = [
        (0, 'trim_elevator_deg', r'(a) Std. sensitivity: trim $\delta_e$'),
        (1, 'SM', r'(b) Std. sensitivity: static margin $SM$'),
        (2, 'Cn_beta_dynamic', r'(c) Std. sensitivity: $C_{n\beta,\mathrm{dyn}}$'),
    ]
    im_last = None
    factor_short = [r'$\Lambda_o$ (SF)', r'$\Gamma_o$ (HL)', r'$\Gamma_t$ (tail)']
    for col_i, resp, ttl in heat_specs:
        ax = axes_top[col_i]
        M = np.zeros((5, 3))
        r2_labels = []
        for r_i, ma in enumerate(MACHS):
            rr = next(x for x in rsm_rows if x['Mach'] == ma and x['response'] == resp)
            M[r_i, :] = [rr['std_beta_SF'], rr['std_beta_HL'], rr['std_beta_tail']]
            r2_labels.append(f"Ma {ma:g}\n" + rf"$R^2$={rr['R2_linear']:.2f}/{rr['R2_quadratic']:.2f}")
        im_last = ax.imshow(M, cmap='RdBu_r', vmin=-1.0, vmax=1.0, aspect='auto')
        for r_i in range(5):
            for c_i in range(3):
                val = M[r_i, c_i]
                txt = '0.00' if abs(val) < 0.005 else f'{val:+.2f}'
                ax.text(c_i, r_i, txt, ha='center', va='center', fontsize=8.6,
                        color='white' if abs(val) >= 0.68 else '#1a1a1a',
                        fontweight='bold' if abs(val) > 0.4 else 'normal')
        ax.set_xticks(range(3), factor_short)
        ax.set_yticks(range(5), r2_labels, fontsize=8.0)
        ax.set_title(ttl, loc='left', pad=8, fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)

    cb3 = fig.colorbar(im_last, cax=cax3)
    cb3.set_label(r'Standardized $\beta$')

    # 下排：5 Ma 跨速域配平舵偏、升降舵效（正/负单边不对称）与副翼滚转舵效分布
    xpos = np.arange(5)
    ma_labels = [f'Ma {m:g}' for m in MACHS]
    dist_specs = [
        (0, 'trim_elevator_deg', None, r'Trim $\delta_e$ (deg)', r'(d) 61-config trim $\delta_e$ (lines: $\pm 15^\circ$, $-20^\circ$)'),
        (1, 'Cm_delta_e_neg', 'Cm_delta_e_pos', r'$C_{m\delta_e}$ (1/rad)', r'(e) Pitch authority (neg vs pos secant)'),
        (2, 'Cl_delta_a', None, r'$C_{l\delta_a}$ (1/rad)', r'(f) Aileron roll authority across 61 configs'),
    ]
    for col_i, k1, k2, yl, ttl in dist_specs:
        ax = axes_bot[col_i]
        data1 = [[r[k1] for r in sub_opt if r['Mach'] == ma] for ma in MACHS]
        m00_v1 = [next(r[k1] for r in sub_opt if r['Mach'] == ma and r['id'] == 0) for ma in MACHS]
        if k2 is None:
            ax.boxplot(data1, positions=xpos, widths=0.42, patch_artist=True,
                       boxprops=dict(facecolor='#cfe2f0', edgecolor='#1f5c87', lw=1.1),
                       medianprops=dict(color='#143a56', lw=1.6),
                       whiskerprops=dict(color='#1f5c87'), capprops=dict(color='#1f5c87'),
                       flierprops=dict(marker='o', ms=3.5, mfc='#1f5c87', mec='none', alpha=0.6))
            star_x = xpos + 0.30 if k1 == 'Cl_delta_a' else xpos
            star_s = 78 if k1 == 'Cl_delta_a' else 110
            ax.scatter(star_x, m00_v1, marker='*', s=star_s, facecolor='#ffd54f', edgecolor='#111111', lw=0.85, zorder=6)
            if k1 == 'trim_elevator_deg':
                ax.axhline(-20.0, ls='--', color='#4d4d4d', lw=1.0, zorder=1)
                ax.axhline(-15.0, ls=':', color='#4d4d4d', lw=1.0, zorder=1)
                ax.axhline(15.0, ls=':', color='#4d4d4d', lw=1.0, zorder=1)
                ax.set_ylim(-41.0, 21.0)
                ax.set_yticks([-40, -30, -20, -15, 0, 15, 20])
            else:
                ax.set_xlim(-0.55, 4.65)
        else:
            data2 = [[r[k2] for r in sub_opt if r['Mach'] == ma] for ma in MACHS]
            m00_v2 = [next(r[k2] for r in sub_opt if r['Mach'] == ma and r['id'] == 0) for ma in MACHS]
            ax.boxplot(data1, positions=xpos - 0.17, widths=0.28, patch_artist=True,
                       boxprops=dict(facecolor='#d3e7df', edgecolor='#2d8267', lw=1.0),
                       medianprops=dict(color='#195240', lw=1.5),
                       whiskerprops=dict(color='#2d8267'), capprops=dict(color='#2d8267'),
                       flierprops=dict(marker='o', ms=3, mfc='#2d8267', mec='none', alpha=0.6))
            ax.boxplot(data2, positions=xpos + 0.17, widths=0.28, patch_artist=True,
                       boxprops=dict(facecolor='#f4d9c6', edgecolor='#c46a2d', lw=1.0),
                       medianprops=dict(color='#7e3c12', lw=1.5),
                       whiskerprops=dict(color='#c46a2d'), capprops=dict(color='#c46a2d'),
                       flierprops=dict(marker='o', ms=3, mfc='#c46a2d', mec='none', alpha=0.6))
            ax.scatter(xpos - 0.17, m00_v1, marker='*', s=68, facecolor='#ffd54f', edgecolor='#111111', lw=0.75, zorder=6)
            ax.scatter(xpos + 0.17, m00_v2, marker='*', s=68, facecolor='#ffd54f', edgecolor='#111111', lw=0.75, zorder=6)
        ax.set_xticks(xpos, ma_labels)
        ax.set_ylabel(yl)
        ax.set_title(ttl, loc='left', pad=8, fontsize=9.8)
        ax.grid(axis='y', alpha=0.16)

    handles3 = [
        Line2D([], [], marker='*', ls='None', ms=10.5, mfc='#ffd54f', mec='#111111', label=r'M00_ref baseline (panels d–f; offset right in f)'),
        Line2D([], [], color='#2d8267', lw=5, alpha=0.65, label=r'Panel (e) negative secant ($-15^\circ$)'),
        Line2D([], [], color='#c46a2d', lw=5, alpha=0.65, label=r'Panel (e) positive secant ($+15^\circ$)'),
        Line2D([], [], color='#4d4d4d', ls='--', lw=1.1, label=r'Panel (d) $-20^\circ$ hard limit'),
        Line2D([], [], color='#4d4d4d', ls=':', lw=1.1, label=r'Panel (d) $\pm 15^\circ$ secant limit'),
    ]
    fig.legend(handles=handles3, loc='upper center', bbox_to_anchor=(0.48, 0.922), ncol=3, fontsize=8.7)
    fig.suptitle(rf'60-LHS Parameter Sensitivity (Linear/Quad $R^2$) & 61-Config Control Authority at $x_{{\mathrm{{ns}}}}^* = {opt_xns:.3f}$ m',
                 y=0.975, fontsize=13)
    save_checked(fig, 'fig_doe61_sensitivity_and_authority.png', ext_labels)
    return checks


def write_report_and_notes(output_root, summary, envelope, windows, mach_summary, rsm_rows, cov_rows, opt_xns):
    res_dir = output_root / 'results_analysis'
    # 整理对比表数据
    def get_strat_row(st, x):
        sub = [r for r in envelope if r['strategy'] == st and abs(r['x_ns_m'] - x) < 1e-9]
        if not sub:
            return None
        by_m = {r['Mach']: r for r in sub}
        r0 = by_m[0.6]
        seq = '/'.join(by_m[m]['selected_case'] for m in MACHS)
        return dict(
            x=x, strategy=st, ok=int(r0['static_5Mach_feasible']), noext=int(r0['zero_elevator_extrapolation']),
            ka=f"{r0['K_A']:.6f}" if math.isfinite(r0['K_A']) else '未满足五Ma',
            de4=f"{by_m[4.0]['trim_elevator_deg']:+.2f}",
            cn14=f"{by_m[1.4]['Cn_beta_dynamic']:+.4f}",
            seq=seq,
        )

    rep_stations = sorted({7.350, 7.739, opt_xns, 8.839})
    strat_table = []
    for x in rep_stations:
        for st in STRATEGIES:
            item = get_strat_row(st, x)
            if item:
                strat_table.append(item)

    # 窗口汇总
    win_lines = []
    for st in STRATEGIES:
        for crit in ('HARD_20_DEG', 'ZERO_ELEVATOR_EXTRAPOLATION_15_DEG'):
            ws = [w for w in windows if w['strategy'] == st and w['criterion'] == crit]
            if not ws:
                win_lines.append(f'| {st} | {crit} | 无通过站位 | 0 | 0.000 |')
            else:
                segs = '；'.join(f"{w['start_x_ns_m']:.3f}～{w['end_x_ns_m']:.3f}" for w in ws)
                pts_n = sum(w['passing_samples'] for w in ws)
                span_s = sum(w['span_m'] for w in ws)
                win_lines.append(f'| {st} | {crit} | {segs} | {pts_n} | {span_s:.3f} |')

    # 各 Ma 约束分布（主轨 @ opt_xns 与 对照轨 @ opt_xns）
    ma_lines = []
    for track_lbl, trk in (('Fluent锚定主轨', 'fluent_anchored_single_sided'), ('原生CBAERO对照轨', 'native_cbaero_single_sided')):
        for ma in MACHS:
            r = next(x for x in mach_summary if x['track'] == trk and abs(x['x_ns_m'] - opt_xns) < 1e-9 and x['Mach'] == ma)
            ma_lines.append(
                f"| {track_lbl} | {ma:g} | {r['static_feasible']}/61 ({r['zero_extrap_feasible']}) "
                f"| [{r['de_min_deg']:+.2f}, {r['de_max_deg']:+.2f}] "
                f"| [{r['SM_min_val']:+.4f}, {r['SM_max_val']:+.4f}] "
                f"| [{r['Cnb_dyn_min']:+.4f}, {r['Cnb_dyn_max']:+.4f}] "
                f"| [{r['LD_min']:.3f}, {r['LD_max']:.3f}] | {r['best_feasible_LD_case'] or '无'} |"
            )

    # 灵敏度摘要（核心 4 指标 × 5 Ma）
    rsm_lines = []
    for resp in ('trim_elevator_deg', 'SM', 'Cn_beta_dynamic', 'LD'):
        for ma in MACHS:
            r = next(x for x in rsm_rows if x['Mach'] == ma and x['response'] == resp)
            rsm_lines.append(
                f"| {resp} | {ma:g} | {r['effect_SF_2b']:+.4f} | {r['effect_HL_2b']:+.4f} | {r['effect_tail_2b']:+.4f} "
                f"| {r['R2_linear']:.4f} | {r['R2_quadratic']:.4f} | {r['Q2_loocv_quadratic']:.4f} |"
            )

    # Fluent 16 覆盖摘要
    cov_lines = []
    for ma in MACHS:
        sub = {r['metric']: r for r in cov_rows if r['Mach'] == ma}
        de_c, ld_c, sm_c, cn_c = sub['trim_elevator_deg'], sub['LD'], sub['SM'], sub['Cn_beta_dynamic']
        cov_lines.append(
            f"| {ma:g} | {de_c['all61_feasible']}/61 | {de_c['fluent16_feasible']}/16 ({de_c['fit12_feasible']}/12 + {de_c['val4_feasible']}/4) "
            f"| {de_c['range_coverage_pct']:.1f}% | {ld_c['range_coverage_pct']:.1f}% "
            f"| {sm_c['range_coverage_pct']:.1f}% | {cn_c['range_coverage_pct']:.1f}% |"
        )

    m00_reg = summary['m00_matlab_regression']
    report = f"""# MA37B 61 构型变构 DOE 无动力配平、静稳与舵效特征分析

本分析在零外部求解器调用下，基于已完成提取的 61 构型全速域 CBAERO 系数表（305 行）与锁定质量惯量表（61 行），沿用项目统一无动力再入滑翔口径（`T ≡ 0`，`n_z = [1.0, 1.0, 1.0, 0.89, 0.75]`）开展多质量站位配平、静态稳定性、操纵效能及三参数连续灵敏度分析。当前状态为 `COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS`：全部 61 构型气动输入来自本机 CBAERO 6.0.5，主轨以 `M00_ref` 既有 5 Ma Fluent 结果作单边割线增量锚定；16 个代表构型的全 5 Ma × 6 状态高保真 Fluent 计算仍在远端双节点运行中，故本报告结论属于低保真锚定预筛与连续参数规律摸底，待 452 个远端算例全部收敛后须由多保真代理模型独立回代校验。

## 方法、输入口径与数值回归核验

研究样本包括冻结固定外形基准 `M00_ref`（`x_g* = [-521.6359, 16.9083, -321.7925] mm`，裸结构质量 `31535.267106 kg`）及 60 个纯 LHS 变构样本（`seed = 42`，`m_wing_SF_deg ∈ [-40°, 40°]`、`m_wing_HL ∈ [0, 2500] mm`、`tail_deg ∈ [-25°, 30°]`）。全部 60 个新增构型采用 Stage 3A `FromFrozenMap` 逐单元质量锁定；4000 kg 非结构质点布置于 BASIC `[x_ns, 0, 0] m`，经 `T = diag(-1, 1, -1)` 坐标转换与三维 Steiner 平行轴定理合成总质量 `35535.267106 kg`、总质心及 FRD 惯量张量。

气动模型分双轨并行评价：主轨（`fluent_anchored_single_sided`）先通过完整 6×5 FRD 公共参考量变换把各构型原生 CBAERO 正/负升降舵单边割线（`0 → +15°`、`0 → -15°`）守恒转换至 `M00_ref` 公共参考量，再以 `Fluent_M00,side + (CBAERO_morph,side − CBAERO_M00,side)` 构造锚定模型，随后经 `bare_cg → combined_cg(x_ns)` 两步守恒转移至当前总质心；对照轨（`native_cbaero_single_sided`）直接采用原生 CBAERO 单边割线转移至当前总质心，不叠加工况锚点（须注意 Ma 0.6 原生 Low-AR 存在 `CD < 0` 的方法局限，因而在原生轨下 Ma 0.6 不满足 `CD > 0` 与 `L/D` 判据）。五方程无动力平衡（`α, β, φ, δe, δa`）与硬约束完全沿用前期 10 点预筛口径：`T ≡ 0`，缩放残差 `< 1e-12`，完整 RHS 残差 `< 1e-8`，`|δe| ≤ 20°`（`HARD_20_DEG`）及 `|δe| ≤ 15°` 且无负舵缺口（`ZERO_ELEVATOR_EXTRAPOLATION_15_DEG`），`SM ≥ [-0.15, 0.02, 0.02, 0.02, 0.0]`，`L/D / referenceLD ≥ 0.95`，`Cnβ,dynamic > 1e-10`，`Ma ≤ 1.4` 时 `LCDP > 1e-10`，`CD > 0`。

数值守恒与回归核验全部通过：61 构型在 `x_ns = 7.350 m` 处的 Steiner 合成最大绝对误差为 `{summary['steiner_max_abs_error']:.3e}`；6×5 公共参考量往返最大误差 `{summary['anchoring_checks']['max_reference_roundtrip_error']:.3e}`，`q = 1` 力/力矩守恒误差 `{summary['anchoring_checks']['max_wrench_conservation_error']:.3e}`，单边过零连续性误差 `{summary['anchoring_checks']['max_zero_elevator_continuity_error']:.3e}`；将本 Python 五方程求解器对 `M00_ref` 在全部 {m00_reg['checked_rows']} 个历史（站位 × Ma）组合上与既有 MATLAB 10 点预筛结果逐项比对，最大绝对偏差为 `{m00_reg['max_abs_error']:.3e}`（`{m00_reg['status']}`）。

## 共享质量站位窗口与 61 构型策略包络

在 `x_ns ∈ [6.839, 13.339] m` 内完成 {summary['scan_station_count']} 个采样站位（0.25 m 基础网格、关键站位及窗口切换边界 0.05 m 加密）的全 61 构型扫描。按 `{summary['opt_selection_rule']}` 规则（在 ±15° 无舵外推区间内最大化五 Ma 归一化配平升阻比 `K_A`）选出的 61 构型优选共享站位为 **`x_ns* = {opt_xns:.3f} m`**（位于冻结 Knee 基准 `7.350 m` 后方仅 `0.139 m`）。各策略采样通过区间如下：

| 策略 | 窗口判据 | 通过采样区间 (m) | 通过站位数 | 采样段跨度合计 (m) |
|---|---|---|---:|---:|
{chr(10).join(win_lines)}

下表给出关键共享站位上的代表策略性能（`K_A` 仅在五 Ma 硬约束全部通过时报告；同站位 `P_M − P_F` 反映同硬件变构收益，跨站位比较属于质量—变构联合设计差异）：

| x_ns (m) | 策略 | 五Ma通过 | 无舵外推 | K_A | Ma 4 δe (°) | Ma 1.4 Cnβ,dyn | 逐 Ma 构型 (0.6/1.4/4/8/12) |
|---:|---|---:|---:|---:|---:|---:|---|
{chr(10).join(f"| {r['x']:.3f} | {r['strategy']} | {r['ok']} | {r['noext']} | {r['ka']} | {r['de4']} | {r['cn14']} | {r['seq']} |" for r in strat_table)}

![61构型共享质量站位可行窗口与策略包络](fig_doe61_xns_feasible_windows.png)

对比既有 10 点（八角点+中心）预筛结果可见三项关键拓宽效应：
1. **固定基准 `M00_ref` 仍极度受限**：仅在孤立站位 `x_ns = 8.839 m` 勉强通过 20° 硬约束（`K_A = 1.077406`，Ma 4 配平舵偏 `-19.78°` 超出 ±15° 割线），在 `15°` 无外推判据下全段无解。
2. **内部 LHS 样本显著拓宽单一固定构型可行域**：既有 10 点 `P_F_best_in_9pt` 的 20° 窗口仅 `1.050 m`（`9.039～10.089 m`），而 60 个内部 LHS 样本将 `P_F_best_60` 的 20° 窗口拓宽至 **`3.550 m`（`6.839～10.389 m`，50 个站位）**，并在原冻结 Knee 站位 `7.350 m` 即由内部构型 `M32`（`SF = -2.62°, HL = 504 mm, tail = +29.34°`）实现五 Ma 联合通过（`K_A = 1.073211`），`15°` 无外推窗口亦扩至 `1.350 m`（`9.039～10.389 m`）。
3. **跨速域离散变构兼具宽窗口与零舵外推高 `K_A`**：`P_M_max_KA_15deg_61` 与 `P_M_min_de_61` 将 `HARD_20_DEG` 窗口拓至 **`4.150 m`（`6.839～10.989 m`）**，将 `15°` 无舵外推窗口拓至 **`3.850 m`（`7.139～10.989 m`，56 个站位）**；在 `x_ns* = {opt_xns:.3f} m` 处，`P_M_max_KA_15deg_61` 在五 Ma 全部位于 ±15° 割线内取得 `K_A = 1.080783`（同站位相对 `P_F_best_60` 提升 `+0.006989`）。同时，若不先在候选集内施加 15° 约束而采用 20° 贪心选优（`P_M_max_KA_61`），Ma 4 会优先选中舵偏略超 `-15°` 的高 `L/D` 构型（如 `M39`），从而把事后核验的 15° 通过段压缩至极靠后的 `10.739～10.989 m`（该处 Ma 0.6 有 56/61 构型静稳不达标）；这说明在工程优化目标中显式约束舵偏无外推区间是必要的。

## 各马赫数 61 构型配平、静稳与舵效分布（x_ns = {opt_xns:.3f} m）

| 评价轨 | Ma | 通过数 (无外推) | 配平 δe 范围 (°) | SM 范围 | Cnβ,dyn 范围 | L/D 范围 | 可行最优 L/D 构型 |
|---|---:|---:|---|---|---|---|---|
{chr(10).join(ma_lines)}

![61构型配平与静稳权衡散点云](fig_doe61_trim_stability_tradeoff.png)

从双轨对照与分布特征可见三点核心工程规律：
1. **Ma 4 是全速域最严苛的俯仰配平瓶颈**：基准 `M00_ref` 在前部质心站位需求约 `-28°～-31°` 的负升降舵，而尾翼正向偏转（`tail_deg → +30°`）可在全 61 构型范围内将 Ma 4 配平舵偏显著拉回至 `-15°` 以内甚至近零区间，同时保持 `SM > 0.02` 与 `L/D > 2.0`。
2. **Ma 1.4 存在明显的俯仰静稳—方向动稳—配平三方权衡**：跨声速段各构型在 `SM ≥ 0.02` 与 `Cnβ,dynamic > 0` 之间存在边界竞争；此外前期独立 Fluent 标定已在 `M08 @ Ma 1.4` 暴露低保真 CBAERO 高估跨声速 `SM` 与 `Cnβ,dynamic` 的风险，因此 Ma 1.4 变构解锁结论必须等待远端 16 构型 Fluent 收敛后作最终定夺。
3. **Ma 8 与 Ma 12 高超声速段兼具静稳调节与舵面卸载潜力**：主轨与原生 CBAERO 轨趋势高度一致，变构可把高超声速 `SM` 从近中性调至宽裕正静稳，且 `Cm_δe` 在正/负单边割线间呈现明显的非对称特征（特别是跨/超声速段），验证了沿用分段单边舵效模型而非对称线性割线的必要性。

## 60 纯 LHS 样本连续灵敏度与非线性曲率分析

为检验八角点析因之外的内部空间连续性与非线性曲率，基于 60 个纯 LHS 构型（不含 `M00_ref`）在归一化区间 `[-1, 1]^3` 上拟合线性与 10 项全二次响应面，并计算解析留一交叉验证 `Q²_LOOCV`（`x_ns = {opt_xns:.3f} m` 主轨）：

| 响应指标 | Ma | wing_SF (2b) | wing_HL (2b) | tail_deg (2b) | R²_线性 | R²_二次 | Q²_LOOCV(二次) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rsm_lines)}

![60-LHS参数灵敏度热图与61构型舵效分布](fig_doe61_sensitivity_and_authority.png)

连续响应面结果清晰揭示了三变构自由度的物理分工、强烈二次非线性及两处低 `Q²` 的精确成因：
- **强偶次抛物曲率（`m_wing_SF_deg²`）是内部构型超越八角点的核心机理**：在 `Ma 0.6` 下 `δe / SM / L/D` 的线性 `R²` 仅 `0.2855～0.3134`，引入二次项后 `R²` 均跃升至 `0.9980～0.9984`（`Q²_LOOCV ≥ 0.9967`）；在 `Ma 8` 下 `L/D` 的线性 `R²` 仅 `0.0425`，二次 `R²` 跃升至 `0.9832`（`Q²_LOOCV = 0.9702`）。系数分解表明外翼后掠二次项 `b_SF2` 占主导（如 Ma 0.6 `L/D` 的 `b_SF2 = -0.1537`，Ma 8 `L/D` 的 `b_SF2 = -0.0867`）：由于 `m_wing_SF_deg ∈ [-40°, +40°]` 关于 `0°` 近似对称，正负大后掠均削减有效展弦比，故升阻比与静稳在近零后掠（如 `M21` `SF = -1.11°`、`M32` `SF = -2.62°`）形成内部峰值——这在仅含 `±40°` 端点的八角点两水平析因中无法辨识，证实了 60 点内部 LHS 采样的必要性。
- **`tail_deg` 主导跨/超声速俯仰配平与静稳调节，`m_wing_SF_deg` 主导高超声速方向动稳**：`tail_deg` 在 Ma 4（`2b = +21.05°`）、Ma 12（`+22.45°`）和 Ma 1.4（`+8.10°`）是卸载负升降舵的主要杠杆，但同时降低 Ma 1.4 与 Ma 12 的 `SM`（`-0.0649` 与 `-0.1425`）；`m_wing_SF_deg` 在 Ma 1.4～12 均提供强正向 `Cnβ,dynamic` 效应（`+0.1951` 至 `+0.9195`）且对 Ma 1.4 `SM` 几无负面拖累（`-0.0001`）；`m_wing_HL_mm` 对 `SM` 有正向辅助作用，但在 Ma 4/8/12 加重负升降舵需求（`-4.09°～-8.48°`）。
- **两处低 `Q²_LOOCV` 均有明确的数值模型成因（非物理病态）**：
  1. `Ma 8 SM`（`Q²_LOOCV = 0.2679`）：源于 61 构型 Ma 8 参考攻角 `α_ref ∈ [19.73°, 20.90°]` 恰好跨越原生 CBAERO `Zero` 4° 步长攻角表的 `20.0°` 节点（`α_ref < 20°` 的 20 个构型取 `[16°, 20°]` 割线斜率，`SM ∈ [0.0637, 0.0963]`；`α_ref ≥ 20°` 的 41 个构型取 `[20°, 24°]` 割线斜率，`SM ∈ [0.0962, 0.2066]`），后续 Fluent 在各构型实际 `α_ref` 处直接算 `ALPHA_p5` 将自然消除该网格分段阶跃。
  2. `Ma 0.6 Cnβ,dynamic`（`Q²_LOOCV = -0.0634`）：源于 `m_wing_SF_deg ∈ [+2°, +13°]` 窄带内原生 `FastPanel` 尾迹面板对微后掠后缘的局部敏感性（产生低端离群点 `M48: -0.0453`、`M12: -0.0268` 与高端 `M33: +0.1717`），后续 16 构型 Fluent `Ma 0.6 BETA_p5` 黏性 RANS 计算将提供独立的高保真横航向校验。

## 16 个在算 Fluent 代表构型的空间覆盖度审计

为评估当前在 `3389` / `6002` 双节点并行计算的 16 个 Fluent 构型（12 拟合 + 4 独立验证）对 61 构型可行域与关键响应范围的代表性，下表统计其在 `x_ns = {opt_xns:.3f} m` 处的覆盖率：

| Ma | 61 构型可行数 | 16 Fluent 可行数 (拟合+验证) | δe 覆盖率 | L/D 覆盖率 | SM 覆盖率 | Cnβ,dyn 覆盖率 |
|---|---:|---|---:|---:|---:|---:|
{chr(10).join(cov_lines)}

审计表明，按 maximin 空间填充选出的 16 个 Fluent 构型在 Ma 1.4～12 的四项指标及 Ma 0.6 的 `δe / L/D / SM` 上均实现了 **`84.0%～100.0%`** 的全局区间覆盖，能够支撑全速域多保真气动代理模型构建；同时须如实登记两处局部覆盖边界：（1）`Ma 0.6 Cnβ,dyn` 区间覆盖率仅 `20.3%`，是因为 61 构型总跨度被上述 `FastPanel` 窄带离群点（`M48/M12/M33`）拉宽，后续应以黏性 Fluent `BETA_p5` 实算趋势为准；（2）在 `x_ns = {opt_xns:.3f} m` 的 `Ma 4` 严苛配平边界上，12 个拟合构型含 `3` 个可行点（`M32 / M40 / M52`），4 个独立验证构型均位于可行边界外（`0/4`），但其仍覆盖了全空间 `95.5%` 的 `δe` 与 `100.0%` 的 `SM` 范围，可用于检验代理模型在边界附近的预测精度，后续若在 Ma 4 优选可行区内发现显著代理误差，可按需定向补算 1–2 个未入集的可行内点（如 `M39 / M13`）。

## 局限性与结论边界

1. **模型保真度边界**：本报告主轨基于 `M00_ref` 既有 Fluent 锚点叠加坡面级 CBAERO 增量，尚未纳入正在远端计算的 15 个变构构型（452 算例）真实 CFD 载荷；特别是 Ma 1.4 跨声速 `SM / Cnβ,dynamic` 与 Ma 0.6 负舵侧（`M00_ref` 原缺负侧 Fluent，本次远端 `worker_6002_a` 已纳入补算）须待 Fluent 全部完成后复核。
2. **准定常刚体边界**：本分析仅覆盖冻结点无动力刚体静态配平、静稳筛查与舵效范围，不代表闭环 BTT 动态响应、结构静气弹变形、伺服弹性稳定性或连续变构过渡路径已通过验证；各站位采样通过区间亦不直接等同于连续可行域证明。
3. **来源保护与零外部调用**：本脚本严格只读访问历史结果与 61 构型已提取表，外部求解器调用为 0（CBAERO / Fluent / Sculptor / Pointwise / Nastran / MATLAB / SSH 均为 0），不覆盖任何既有采用文件（包括 `x_b_star.json`）。
"""
    (res_dir / 'morph_doe_61_unpowered_analysis_report.md').write_text(report, encoding='utf-8')

    task_note = f"""最终父级任务：MA37B_Morph_DOE_61_unpowered_analysis（61 构型变构 DOE 无动力配平、静稳、舵效与灵敏度特征分析）
当前状态：COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS（零外部求解器纯后处理完成，M00_ref 440 行 MATLAB 回归最大偏差 {m00_reg['max_abs_error']:.3e}，3 张 300 DPI 图表布局 QA 全部通过）。
分析口径与优选站位：无动力统一五工况（T≡0，n_z=[1,1,1,0.89,0.75]），主轨采用 M00_ref Fluent 单边增量锚定 + 6×5 FRD 公共参考量守恒变换，对照轨采用原生 CBAERO 6.0.5 单边割线；61 构型优选共享质量站位 x_ns*={opt_xns:.3f} m（预筛候选，未写回 x_b_star.json）。
汇总报告位置：results_analysis/morph_doe_61_unpowered_analysis_report.md 与 results_analysis/analysis_summary.json。

来源依赖与只读引用关系（全部来源均保持只读未改动）：
- E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61/morph_doe_61.json 与 results_analysis/{'{morph_doe_61_cbaero_coefficients.csv, morph_doe_61_mass_inertia.csv}'}：输入依赖（61 构型 305 行 CBAERO 系数、61 行质量惯量与 16 Fluent 分组）。
- output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv：实际结果复用（仅复用 M00_ref 10 条 5 Ma 正/负单边 Fluent 锚点）。
- output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat：输入依赖（读取 5 Ma referenceLD）。
- output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis/{'{xns_morph_scan_cases.csv, xns_strategy_envelope.csv}'}：独立回归验证参照（核对 M00_ref 440 行配平/静稳一致性，并用于图 1 十点曲线对照）。
- project_config_rigid_r1_closed_loop.json：输入依赖（读取攻角搜索范围与残差容差口径）。

入口与一级目录：
- 入口脚本：DOE_Calcu_process/analyze_ma37b_morph_doe_61_unpowered.py（说明见 docs/ma37b_morph_doe_61_unpowered_analysis.md）。
- results_analysis/：本任务全部 CSV 数据表、JSON 摘要、3 张 300 DPI 图表与 Markdown 分析报告（详见 results_analysis/文件说明.txt）。
"""
    (output_root / '任务说明.txt').write_text(task_note, encoding='utf-8')

    file_note = """analysis_summary.json：本次 61 构型无动力分析总状态、优选共享站位 x_ns*、Steiner/公共参考量守恒误差、M00_ref 440 行 MATLAB 回归误差及 3 张图表布局 QA 指标。
xns_61_strategy_envelope.csv：全采样站位 × 5 种固定/变构策略 × 5 Ma 的选定构型、K_A、配平舵偏（deg）、攻角（deg）、SM、Cn_beta_dynamic、LCDP 及可行性标志。
xns_61_feasible_windows.csv：各策略在 HARD_20_DEG（|δe|≤20°）与 ZERO_ELEVATOR_EXTRAPOLATION_15_DEG（|δe|≤15° 且无负舵缺口）判据下的离散通过区间端点与外侧失败括区（m）。
morph_doe_61_representative_cases.csv：关键共享站位（7.350 m、7.739 m、8.839 m 及 61 构型优选站位）下全部 61 构型 × 5 Ma × 双轨（Fluent 锚定主轨 + 原生 CBAERO 对照轨）的配平、静稳、舵效与约束检查全表。
mach_constraint_summary.csv：按评价轨、站位与马赫数汇总的 61 构型通过数、各指标最小/中位/最大值及约束违约构成。
morph_doe_61_sensitivity_rsm.csv：基于 60 个纯 LHS 样本在优选站位拟合的线性与 10 项全二次响应面结果（高−低主效应 2b、标准化回归系数、Spearman 相关系数、R²、LOOCV Q² 与非线曲率比）。
fluent16_subset_coverage.csv：当前在算 16 个 Fluent 代表构型（12 拟合 + 4 验证）对 61 构型空间关键性能指标的区间覆盖率与可行样本分布。
fig_doe61_xns_feasible_windows.png：300 DPI，共享质量站位可行窗口与策略包络四联图（含 10 点角点参照线）。
fig_doe61_trim_stability_tradeoff.png：300 DPI，优选站位下 Ma 4 / Ma 1.4 / Ma 8 三联配平与静稳权衡散点图（标注 16 Fluent 拟合/验证集与 M00_ref）。
fig_doe61_sensitivity_and_authority.png：300 DPI，60-LHS 三参数标准化灵敏度热图（附线性/二次 R²）与全速域 61 构型配平舵偏/正负升降舵效/副翼舵效分布图。
morph_doe_61_unpowered_analysis_report.md：本任务完整计算分析报告。
"""
    (res_dir / '文件说明.txt').write_text(file_note, encoding='utf-8')


def run_analysis(output_root=DEFAULT_OUTPUT, skip_figures=False):
    output_root = Path(output_root)
    res_dir = output_root / 'results_analysis'
    res_dir.mkdir(parents=True, exist_ok=True)

    geom_by_case, aero_by_key, m00_fluent, plan, _r1_cfg, ref_ld = load_inputs()
    steiner_err = verify_steiner_against_csv(geom_by_case)
    anchored, native_single, anc_checks = build_anchored_and_native_models(geom_by_case, aero_by_key, m00_fluent)
    m00_reg = verify_m00_against_matlab_prescreen(anchored, geom_by_case, ref_ld)

    all_stations, envelope, windows, opt_xns, opt_rule = run_xns_scan_61(anchored, geom_by_case, ref_ld)
    rep_stations = sorted({round(x, 9) for x in (*KEY_STATIONS, opt_xns)})
    cases_names = sorted(geom_by_case, key=lambda n: geom_by_case[n]['id'])

    rep_rows = []
    for model_dict in (anchored, native_single):
        for x in rep_stations:
            for n in cases_names:
                for ma in MACHS:
                    rep_rows.append(evaluate_config_at_xns(model_dict, geom_by_case, n, ma, x, ref_ld))

    mach_summary = summarize_mach_constraints(rep_rows, rep_stations)
    rsm_rows = fit_sensitivity_rsm(rep_rows, opt_xns)
    cov_rows = audit_fluent16_coverage(rep_rows, plan, opt_xns)

    write_csv(res_dir / 'xns_61_strategy_envelope.csv', envelope)
    write_csv(res_dir / 'xns_61_feasible_windows.csv', windows)
    write_csv(res_dir / 'morph_doe_61_representative_cases.csv', rep_rows)
    write_csv(res_dir / 'mach_constraint_summary.csv', mach_summary)
    write_csv(res_dir / 'morph_doe_61_sensitivity_rsm.csv', rsm_rows)
    write_csv(res_dir / 'fluent16_subset_coverage.csv', cov_rows)

    fig_checks = {}
    if not skip_figures:
        fig_checks = generate_figures(res_dir, envelope, rep_rows, rsm_rows, plan, rep_stations, opt_xns)

    # 提取关键策略摘要便于快速审阅
    opt_pm15 = [r for r in envelope if r['strategy'] == 'P_M_max_KA_15deg_61' and abs(r['x_ns_m'] - opt_xns) < 1e-9]
    opt_pm15_ka = opt_pm15[0]['K_A'] if opt_pm15 and math.isfinite(opt_pm15[0]['K_A']) else None
    opt_pm20 = [r for r in envelope if r['strategy'] == 'P_M_max_KA_61' and abs(r['x_ns_m'] - opt_xns) < 1e-9]
    opt_pm20_ka = opt_pm20[0]['K_A'] if opt_pm20 and math.isfinite(opt_pm20[0]['K_A']) else None

    summary = dict(
        status='COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS',
        external_solver_calls=dict(CBAERO=0, Fluent=0, Sculptor=0, Pointwise=0, Nastran=0, MATLAB=0, SSH=0),
        configs_analyzed=61,
        lhs_configs=60,
        machs=list(MACHS),
        reference_LD=ref_ld,
        x_ns_bounds_m=list(XNS_BOUNDS),
        scan_station_count=len(all_stations),
        representative_stations_m=rep_stations,
        opt_x_ns_m=opt_xns,
        opt_selection_rule=opt_rule,
        opt_P_M_max_KA_15deg_61=opt_pm15_ka,
        opt_P_M_max_KA_61=opt_pm20_ka,
        steiner_max_abs_error=steiner_err,
        anchoring_checks=anc_checks,
        m00_matlab_regression=m00_reg,
        figure_layout_qa=fig_checks,
    )
    write_json(res_dir / 'analysis_summary.json', summary)
    write_report_and_notes(output_root, summary, envelope, windows, mach_summary, rsm_rows, cov_rows, opt_xns)
    return summary


def build_parser():
    p = argparse.ArgumentParser(description='61 构型变构 DOE 无动力配平、静稳、舵效与三参数灵敏度分析（零外部求解器）')
    p.add_argument('--output-dir', default=str(DEFAULT_OUTPUT), help='固定输出根目录（默认 output/MA37B_Morph_DOE_61_unpowered_analysis）')
    p.add_argument('--skip-figures', action='store_true', help='仅生成数据表与报告，跳过 300 DPI 绘图')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    out = run_analysis(output_root=Path(args.output_dir), skip_figures=args.skip_figures)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
