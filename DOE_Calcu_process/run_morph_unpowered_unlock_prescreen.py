"""方案B：十构型、五马赫无动力BTT变构解锁预筛；仅一次本机MATLAB正式调用。"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import warnings

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT, PROJECT / 'DOE_Calcu_process'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
import numpy as np
from DOE_Calcu_process import ma37b_morph_cbaero as native
from DOE_Calcu_process import run_base_unpowered_piecewise_xns_xc_diagnosis as step1b

OUTPUT = PROJECT / 'output/MA37B_Morph_unpowered_unlock_prescreen'
SCREEN = PROJECT / 'output/MA37B_Morph_9pt_Screening/results_analysis'
FLUENT = PROJECT / 'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'
STEP1B = PROJECT / 'output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/results_analysis'
GEOMETRY = SCREEN / 'geometry_9pt_mass_inertia.csv'
MATLAB = Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe')
MACHS = (.6, 1.4, 4., 8., 12.)
VARIANTS = ('single_sided_delta', 'central_delta')
STRATEGIES = ('P_F_M00', 'P_F_best_in_9pt', 'P_M_discrete_10pt', 'P_M_discrete_9pt', 'P_M_min_de_10pt')
NEW_FILES = ('DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py',
             'matlab/rigid6dof/morph_unpowered_prescreen_parameters.m',
             'matlab/rigid6dof/morph_unpowered_prescreen_case.m',
             'matlab/rigid6dof/run_morph_unpowered_unlock_prescreen.m',
             'docs/morph_unpowered_unlock_prescreen.md', 'tests/test_morph_unpowered_unlock_prescreen.py',
             'tests/matlab/test_morph_unpowered_unlock_prescreen.m')
CORE = ('anchored_piecewise_10pt_coefficients.csv', 'fluent_anchored_calibration.csv',
        'xns_morph_scan_cases.csv', 'xns_strategy_envelope.csv', 'xns_feasible_windows.csv',
        'model_sensitivity_comparison.csv', 'morph_main_effects.csv',
        'btt_r1_search_evaluations.csv', 'btt_r1_selected_comparison.csv', 'recommended_next_fluent_matrix.csv')
INPUTS = (FLUENT, GEOMETRY, SCREEN / 'cbaero_9pt_model_coefficients.csv',
          SCREEN / 'cbaero_9pt_common_ref_delta.csv', SCREEN / 'geometry_9pt_summary.json',
          STEP1B / 'xns_scan_cases.csv', STEP1B / 'xc_selected_comparison.csv') + tuple(step1b.prior.INPUTS[2:])
read_csv, write_csv = step1b.read_csv, step1b.write_csv
read_json, write_json, truth = step1b.read_json, step1b.write_json, step1b.truth


def snapshot(roots=None, inputs=None):
    """All historical inventories and existing source content stay in RAM only."""
    if roots is None:
        roots = tuple(p for p in (PROJECT / 'output').iterdir() if p.is_dir() and p.resolve() != OUTPUT.resolve())
        roots += (PROJECT.parent / 'ModelDesign',)
    if inputs is None:
        inputs = list(INPUTS)
        for directory, children, files in os.walk(PROJECT):
            children[:] = [d for d in children if d not in ('output', '.git', '__pycache__', '.pytest_cache')]
            for name in files:
                p = Path(directory) / name
                if p.relative_to(PROJECT).as_posix() not in NEW_FILES and p.suffix.lower() in ('.py', '.m', '.json', '.md', '.txt', '.toml', '.yaml', '.yml'):
                    inputs.append(p)
        inputs.extend((PROJECT.parent / '大论文/大论文笔记本').rglob('*.md'))
    return step1b.prior.snapshot(roots, tuple(dict.fromkeys(inputs)))


def validate_inputs():
    result = step1b.validate_inputs()
    for p in INPUTS:
        if not p.is_file():
            raise FileNotFoundError(p)
    geometry, coefficients, delta = read_csv(GEOMETRY), read_csv(INPUTS[2]), read_csv(INPUTS[3])
    names = {r['case'] for r in geometry}
    keys = {(n, m) for n in names for m in MACHS}
    for rows in (coefficients, delta):
        if len(rows) != 50 or {(r['case'], float(r['Ma'])) for r in rows} != keys:
            raise ValueError('3B十构型×五Ma身份不完整或重复')
    if len(names) != 10 or 'M08_p40_2500_m25' not in names:
        raise ValueError('3A构型身份不一致')
    fluent = read_csv(FLUENT)
    fluent_keys = {('M00_ref', m, side) for m in MACHS for side in ('Fluent_positive_secant', 'Fluent_negative_secant_diagnostic')}
    fluent_keys |= {(n,m,side) for n,m in (('M01_center',.6),('M01_center',8.),('M01_center',12.),('M08_p40_2500_m25',1.4))
                    for side in ('Fluent_positive_secant','Fluent_negative_secant_diagnostic')}
    if len(fluent)!=18 or {(r['case'],float(r['Ma']),r['track']) for r in fluent}!=fluent_keys:
        raise ValueError('M00锚点与四个独立Fluent工况的正负侧不完整')
    old = read_csv(INPUTS[5])
    if len(old) != 180 or len({float(r['x_ns_m']) for r in old}) != 36:
        raise ValueError('Step1B必须为36站位×5Ma回归基准')
    result.update(geometries=10, native_conditions=50, model_conditions=9, baseline_anchor_conditions=5,
                  independent_Fluent_conditions=4, model_variants=list(VARIANTS), static_regression_rows=180,
                  x_ns_bounds_m=[6.839, 13.339], coarse_step_m=.25, boundary_step_m=.05)
    return result


def row_reference(row):
    return native.reference({k: float(row[k]) for k in
        ('Sref (m2)', 'Cref (m)', 'Bref (m)', 'Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)', 'alpha0 (rad)')})


def sparse_matrix(row):
    return native.coefficient_matrix([float(row[c]) for c in native.COEFFICIENTS])


def full_matrix(row):
    return np.array([[float(row[f'C{i}_term{j}']) for j in range(1, 6)] for i in range(1, 7)])


def model_row(template, matrix, reference, variant, side, negative_available):
    r = dict(template)
    r.update(model_variant=variant, track='Fluent_positive_secant' if side == 'positive' else 'Fluent_negative_secant_diagnostic',
             side=side, negative_available=negative_available, negative_used=side == 'negative' and negative_available,
             coverage_status='AVAILABLE_SECANT' if side == 'positive' or negative_available else 'NO_NEGATIVE_SECANT_EXTRAPOLATED')
    r.update({c: float(matrix[index]) for c, index in zip(native.COEFFICIENTS, native.POSITIONS)})
    r.update({f'C{i+1}_term{j+1}': float(matrix[i, j]) for i in range(6) for j in range(5)})
    r.update({'Sref (m2)': reference['sref'], 'Cref (m)': reference['cref'], 'Bref (m)': reference['bref'],
              'alpha0 (rad)': reference['alpha0'], 'alpha_trim (deg)': math.degrees(reference['alpha0'])})
    r.update({k: v for k, v in zip(('Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)'), reference['cg'])})
    return r


def extract_single_sided(point, geometry, templates):
    """Read native 0/±15 loads; use the same 3B local-model component convention."""
    import build_max37b_aero_coefficients as build
    points, zero = native.alpha_reference(point, geometry)
    trims = {p['mach']: p['alpha_deg'] for p in points}
    cases = native.cases_for(point, geometry, trims)
    controls = {side: native.extract_variant(point, variant, cases)
                for side, variant in (('positive', 'De_p15'), ('negative', 'De_m15'))}
    result = {}
    for template in templates:
        mach = float(template['Ma']); alpha = trims[mach]
        if abs(alpha - float(template['alpha_trim (deg)'])) >= 1e-10:
            raise ValueError('原生参考攻角与3B不一致')
        curve = [dict(r, **{'Alpha (deg)': r['alpha_deg']}) for r in zero if r['mach'] == mach and r['beta_deg'] == 0]
        c0 = np.asarray(build.curve_at(curve, alpha, 0)[0][3:])
        for side, sign in (('positive', 1), ('negative', -1)):
            group = [r for r in controls[side] if r['mach'] == mach]
            if len(group) != 1 or abs(group[0]['alpha_deg'] - alpha) >= 1e-10:
                raise ValueError('原生单边舵偏工况不唯一')
            r = group[0]
            cp = np.asarray(build.control_at(dict(r, **{'Alpha (deg)': r['alpha_deg'], 'Beta (deg)': r['beta_deg']}))[3:])
            slope = (cp - c0) / math.radians(sign * 15)
            matrix = sparse_matrix(template)
            matrix[[0, 2, 4], 2] = slope[[0, 2, 4]]
            result[mach, side] = matrix
        central = (result[mach, 'positive'] + result[mach, 'negative']) / 2
        if np.max(np.abs(central - sparse_matrix(template))) >= 1e-12:
            raise ValueError('单边平均不能复现3B中央割线')
    return result


def transform_checked(matrix, source, target):
    result = native.common_reference(matrix, source, target)
    restored = native.common_reference(result, target, source)
    roundtrip = float(np.max(np.abs(restored - matrix)))
    alpha = target['alpha0'] + .03
    src = matrix @ np.array([1, alpha - source['alpha0'], .07, .04, .05])
    dst = result @ np.array([1, alpha - target['alpha0'], .07, .04, .05])
    force = source['sref'] * src[:3]
    arm = np.diag([-1., 1., -1.]) @ (np.array(source['cg']) - target['cg'])
    moment = source['sref'] * np.array([source['bref'], source['cref'], source['bref']]) * src[3:] + np.cross(arm, force)
    error = float(np.max(np.abs(np.r_[target['sref'] * dst[:3] - force,
        target['sref'] * np.array([target['bref'], target['cref'], target['bref']]) * dst[3:] - moment])))
    if roundtrip >= 1e-12 or error >= 1e-10:
        raise ValueError('完整6×5公共参考量守恒失败')
    return result, roundtrip, error


def build_anchors(out):
    geometry = native.geometry_state()
    templates, common, fluent = read_csv(INPUTS[2]), read_csv(INPUTS[3]), read_csv(FLUENT)
    raw = {}
    for p in native.s.points_table():
        raw[p['name']] = extract_single_sided(p, geometry, [r for r in templates if r['case'] == p['name']])
        print('READ_ONLY_NATIVE_SECANTS', p['name'], '5Ma', flush=True)
    rows, max_rt, max_force = [], 0., 0.
    for t in templates:
        name, mach = t['case'], float(t['Ma'])
        baseline = next(r for r in templates if r['case'] == 'M00_ref' and float(r['Ma']) == mach)
        target = row_reference(baseline)
        central = next(r for r in common if r['case'] == name and float(r['Ma']) == mach)
        central_delta = np.array([float(central['delta_' + k]) for k in native.FULL_NAMES]).reshape(6, 5)
        for variant in VARIANTS:
            for side in ('positive', 'negative'):
                track = 'Fluent_positive_secant' if side == 'positive' else 'Fluent_negative_secant_diagnostic'
                anchor = next(r for r in fluent if r['case'] == 'M00_ref' and float(r['Ma']) == mach and r['track'] == track)
                target_anchor = row_reference(anchor)
                if any(abs(target[k] - target_anchor[k]) >= 1e-12 for k in ('sref', 'cref', 'bref', 'alpha0')) or np.max(np.abs(np.array(target['cg']) - target_anchor['cg'])) >= 1e-12:
                    raise ValueError('M00 Fluent与3B公共参考量不一致')
                transformed, rt, force = transform_checked(raw[name][mach, side], row_reference(t), target)
                max_rt, max_force = max(max_rt, rt), max(max_force, force)
                delta = transformed - raw['M00_ref'][mach, side] if variant == 'single_sided_delta' else central_delta
                anchored = sparse_matrix(anchor) + delta
                rows.append(model_row(t, anchored, target, variant, side, truth(anchor['negative_available'])))
    checks = verify_anchors(rows, fluent)
    checks.update(maximum_reference_roundtrip_abs_error=max_rt, maximum_wrench_conservation_abs_error_q_equals_one=max_force,
                  native_secant_conditions=50, native_secant_sides=100, transform='FULL_6_BY_5_FRD_WRENCH_AND_ALPHA_ORIGIN')
    write_csv(out / CORE[0], rows)
    actual = [model_row(r, sparse_matrix(r), row_reference(r), 'actual_Fluent',
              'positive' if r['track'] == 'Fluent_positive_secant' else 'negative', truth(r['negative_available'])) for r in fluent]
    write_csv(out / 'calibration_model_inputs.csv', actual)
    write_json(out / 'anchoring_checks.json', checks)
    return checks


def verify_anchors(rows, fluent=None):
    if fluent is None:
        fluent = read_csv(FLUENT)
    expected = {(n, m, v, s) for n in {r['case'] for r in read_csv(GEOMETRY)} for m in MACHS for v in VARIANTS for s in ('positive', 'negative')}
    if len(rows) != 200 or {(r['case'], float(r['Ma']), r['model_variant'], r['side']) for r in rows} != expected:
        raise ValueError('锚定表必须为200行且键唯一')
    error, continuity = 0., 0.
    for row in rows:
        matrix = full_matrix(row)
        if not np.isfinite(matrix).all():
            raise ValueError('锚定表含非有限系数')
        if row['case'] == 'M00_ref':
            original = next(r for r in fluent if r['case'] == 'M00_ref' and float(r['Ma']) == float(row['Ma']) and r['track'] == row['track'])
            error = max(error, float(np.max(np.abs(matrix - sparse_matrix(original)))))
        if row['side'] == 'positive':
            other = next(r for r in rows if r['case'] == row['case'] and r['Ma'] == row['Ma'] and r['model_variant'] == row['model_variant'] and r['side'] == 'negative')
            continuity = max(continuity, float(np.max(np.abs(matrix[:, [0, 1, 3, 4]] - full_matrix(other)[:, [0, 1, 3, 4]]))))
    if error >= 1e-10 or continuity >= 1e-12:
        raise ValueError('M00精确锚定或过零连续性回归失败')
    return dict(M00_Fluent_anchor_max_abs_error=error, common_reference_zero_continuity_max_abs_error=continuity)


def factorial_effects(rows):
    """Orthogonal full 2^3 decomposition; effect is high-minus-low = 2*b."""
    if len(rows) != 8:
        raise ValueError('析因分解必须包含全部八角点')
    factors = ('m_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg')
    levels = [(min(float(r[f]) for r in rows), max(float(r[f]) for r in rows)) for f in factors]
    if any(lo == hi for lo, hi in levels):
        raise ValueError('析因因子缺少高低水平')
    codes = np.array([[(2 * float(r[f]) - lo - hi) / (hi - lo) for f, (lo, hi) in zip(factors, levels)] for r in rows])
    if len({tuple(c) for c in codes}) != 8 or not np.all(np.isin(codes, [-1., 1.])):
        raise ValueError('析因设计不完整或不是八角点')
    design = np.column_stack([np.ones(8), codes, codes[:, 0] * codes[:, 1], codes[:, 0] * codes[:, 2],
                              codes[:, 1] * codes[:, 2], np.prod(codes, axis=1)])
    y = np.array([float(r['response']) for r in rows])
    beta = design.T @ y / 8
    error = float(np.max(np.abs(design @ beta - y)))
    names = ('intercept', *factors, 'SF:HL', 'SF:tail', 'HL:tail', 'SF:HL:tail')
    return [dict(effect=name, coefficient=float(b), high_minus_low_effect=float(2 * b) if j else '',
                 reconstruction_max_abs_error=error) for j, (name, b) in enumerate(zip(names, beta))]


def derive_results(out):
    scans, envelope = read_csv(out / CORE[2]), read_csv(out / CORE[3])
    geometry = {r['case']: r for r in read_csv(GEOMETRY)}
    effects = []
    for variant in VARIANTS:
        for x in sorted({float(r['x_ns_m']) for r in scans}):
            for mach, field in ((4., 'trim_elevator_deg'), (1.4, 'Cn_beta_dynamic'), (1.4, 'SM')):
                group = [dict(geometry[r['case']], response=r[field]) for r in scans if r['model_variant'] == variant and
                         float(r['x_ns_m']) == x and float(r['Mach']) == mach and int(r['case'][1:3]) >= 2]
                effects.extend(dict(model_variant=variant, x_ns_m=x, Mach=mach, response=field, **r) for r in factorial_effects(group))
    write_csv(out / CORE[6], effects)
    other = {(r['strategy'], r['x_ns_m'], r['Mach']): r for r in envelope if r['model_variant'] == 'central_delta'}
    contrasts = []
    for r in envelope:
        if r['model_variant'] != 'single_sided_delta':
            continue
        c = other[r['strategy'], r['x_ns_m'], r['Mach']]
        contrast = dict(strategy=r['strategy'], x_ns_m=r['x_ns_m'], Mach=r['Mach'], single_sided_case=r['selected_case'],
                        central_case=c['selected_case'], single_sided_static=truth(r['selected_static_feasible']),
                        central_static=truth(c['selected_static_feasible']), case_changed=r['selected_case'] != c['selected_case'])
        for field in ('LD', 'trim_elevator_deg', 'SM', 'Cn_beta_dynamic'):
            contrast['single_minus_central_' + field] = float(r[field]) - float(c[field])
        contrasts.append(contrast)
    write_csv(out / CORE[5], contrasts)
    coefficient_rows = read_csv(out / CORE[0]); actual = read_csv(out / 'calibration_model_inputs.csv')
    calibration = read_csv(out / CORE[1])
    for r in calibration:
        for side in ('positive', 'negative'):
            p = next(v for v in coefficient_rows if v['case'] == r['case'] and float(v['Ma']) == float(r['Mach']) and v['side'] == side and v['model_variant'] == r['model_variant'])
            a = next(v for v in actual if v['case'] == r['case'] and float(v['Ma']) == float(r['Mach']) and v['side'] == side)
            converted = native.common_reference(full_matrix(a), row_reference(a), row_reference(p))
            r[side + '_coefficient_max_abs_error'] = float(np.max(np.abs(full_matrix(p) - converted)))
            r[side + '_calibration_status'] = 'NO_NEGATIVE_SECANT_EXTRAPOLATED' if side=='negative' and not truth(a['negative_available']) else 'AVAILABLE_SECANT_COMPARISON'
    write_csv(out / CORE[1], calibration)
    selected = read_csv(out / CORE[8])
    for r in selected:
        anchor = next(v for v in coefficient_rows if v['case']==r['case'] and float(v['Ma'])==float(r['Mach']) and
                      v['model_variant']=='single_sided_delta' and v['side']=='positive')
        alpha_ref = math.degrees(float(anchor['alpha0 (rad)']))
        r['response_alpha_extrapolation_deg'] = max(alpha_ref-float(r['alpha_min_deg']), float(r['alpha_max_deg'])-alpha_ref-5, 0.)
        baseline = next(v for v in selected if v['case'] == 'M00_ref' and v['mode'] == r['mode'] and
                        v['Mach'] == r['Mach'] and abs(float(v['x_ns_m'])-7.35)<1e-9)
        same = next((v for v in selected if v['case'] == 'M00_ref' and v['mode'] == r['mode'] and
                     v['Mach'] == r['Mach'] and v['x_ns_m'] == r['x_ns_m']), None)
        r['comparison_scope'] = 'SAME_HARDWARE_MORPH_EQUAL_CONTROL_BUDGET' if r['case'] != 'M00_ref' else 'FIXED_BASELINE'
        r['cross_hardware_scope'] = 'MASS_MORPH_JOINT_DESIGN' if r['case'] != 'M00_ref' and abs(float(r['x_ns_m'])-7.35)>1e-9 else 'NO_JOINT_HARDWARE_CHANGE'
        for field in ('LD', 'trim_elevator_deg', 'J_Ck'):
            r['same_hardware_delta_' + field] = float(r[field])-float(same[field]) if same is not None else ''
            r['original_hardware_delta_' + field] = float(r[field])-float(baseline[field])
    write_csv(out / CORE[8], selected)
    recommendations = recommend(selected, calibration)
    write_csv(out / CORE[9], recommendations)


def recommend(selected, calibration):
    optimized = [r for r in selected if r['mode'] == 'optimized' and float(r['Mach']) in (4., 1.4)]
    result = []
    for mach in (4., 1.4):
        group = [r for r in optimized if float(r['Mach']) == mach]
        # Retain each specialist and PM target actually selected, paired to M00 at the same station.
        names = sorted({r['case'] for r in group if r['case'] != 'M00_ref'} | {'M00_ref'})
        for name in names:
            rows = [r for r in group if r['case'] == name]
            if not rows:
                continue
            alpha = [float(r[k]) for r in rows for k in ('alpha_min_deg', 'alpha_max_deg')]
            de = [float(r[k]) for r in rows for k in ('elevator_min_deg', 'elevator_max_deg')]
            alpha_lo, alpha_hi, de_lo, de_hi = min(alpha), max(alpha), min(de), max(de)
            best = min(rows, key=lambda r: (not truth(r['all_feasible']), float(r['R1_violation']), float(r['J_Ck'])))
            span = max(.25, alpha_hi - alpha_lo)
            alpha_lo = min(alpha_lo, float(best['trim_alpha_deg']))
            alpha_hi = max(alpha_hi, alpha_lo + span)
            de_nodes = sorted(set([round(de_lo, 6), 0., round(de_hi, 6)]))
            # A 2-alpha by >=3-elevator rectangle measures curvature and alpha/elevator coupling.
            if len(de_nodes) < 3:
                de_nodes = sorted(set(de_nodes + [-15., 15.]))
            extension = de_lo < -15 or de_hi > 15
            known_failure = any(r['case']==name and float(r['Mach'])==mach and not truth(r['actual_static_feasible']) for r in calibration)
            core = name == 'M00_ref' or (any(truth(r['all_feasible']) for r in rows) and not known_failure)
            result.append(dict(status='RECOMMENDATION_ONLY_NOT_RUN', Mach=mach, case=name,
                recommendation_tier='EXISTING_FLUENT_MISMATCH_CONTROL' if known_failure else 'CORE_PAIRED_VALIDATION' if core else 'OPTIONAL_MODEL_DIAGNOSTIC',
                independent_Fluent_static_failure=known_failure,
                representative_x_ns_m=best['x_ns_m'], paired_same_hardware_M00=True,
                hardware_stations_covered_m=json.dumps(sorted({float(r['x_ns_m']) for r in rows})),
                moment_reference_policy='M00_COMMON_REFERENCE_FULL_FRD_TRANSFER',
                alpha_min_deg=min(alpha), alpha_max_deg=max(alpha), delta_e_min_deg=de_lo, delta_e_max_deg=de_hi,
                proposed_alpha_nodes_deg=json.dumps([round(alpha_lo, 6), round(alpha_hi, 6)]),
                proposed_delta_e_nodes_deg=json.dumps(de_nodes), local_rectangle_cases=2 * len(de_nodes),
                beta_check_deg=5., aileron_check_deg=10., lateral_check_cases=2,
                lateral_alpha_deg=float(best['trim_alpha_deg']), lateral_delta_e_deg=float(best['trim_elevator_deg']),
                minimum_new_cases=2 * len(de_nodes) + 2,
                minimum_required_cases=2 * len(de_nodes) + 2 if core else 0,
                purpose='TRANSONIC_SM_CN_BETA_DYNAMIC_AND_LOCAL_CONTROL' if mach == 1.4 else 'UNPOWERED_TRIM_AND_BTT_WORKING_ENVELOPE',
                elevator_secant_extrapolation=extension, optimized_R1_pass=truth(best['R1_feasible']),
                all_constraints_pass=truth(best['all_feasible']),
                reason='Existing independent Fluent fails static constraints; retain as mismatch control, not an unlocked target' if known_failure else
                'Model-selected morph target requires independent CFD; no transformed-shape CFD acceptance'
                if name != 'M00_ref' else 'Same-hardware fixed baseline required for a paired morph comparison',
                transition_validation='NOT_VALIDATED', continuous_domain='NOT_VALIDATED'))
    return result


def window_statistics(out):
    envelope, windows = read_csv(out / CORE[3]), read_csv(out / CORE[4])
    result = []
    for variant in VARIANTS:
        for strategy in STRATEGIES:
            rows = [r for r in envelope if r['model_variant']==variant and r['strategy']==strategy and float(r['Mach'])==.6]
            spans = [r for r in windows if r['model_variant']==variant and r['strategy']==strategy and r['window_type']=='HARD_20_DEG']
            item = dict(model_variant=variant, strategy=strategy,
                static_feasible_stations=sum(truth(r['static_5Mach_feasible']) for r in rows),
                zero_extrapolation_stations=sum(truth(r['zero_elevator_extrapolation']) for r in rows),
                sampled_window_count=len(spans),
                sampled_span_sum_m=sum(float(r['sampled_end_x_ns_m'])-float(r['sampled_start_x_ns_m']) for r in spans))
            assert item['zero_extrapolation_stations']<=item['static_feasible_stations'] and item['sampled_span_sum_m']>=0
            result.append(item)
    return result


def validate_results(out):
    for name in (*CORE, 'matlab_prescreen_summary.json', 'anchoring_checks.json', 'calibration_model_inputs.csv'):
        if not (out / name).is_file():
            raise FileNotFoundError(f'后处理缺项，不补算：{out / name}')
    anchoring = verify_anchors(read_csv(out / CORE[0]))
    saved_anchor = read_json(out / 'anchoring_checks.json')
    for key, limit in (('maximum_reference_roundtrip_abs_error', 1e-12),
                       ('maximum_wrench_conservation_abs_error_q_equals_one', 1e-10)):
        if not math.isfinite(saved_anchor[key]) or saved_anchor[key] >= limit:
            raise ValueError('存量守恒检查未通过：' + key)
    summary = read_json(out / 'matlab_prescreen_summary.json')
    limits = {'max_Steiner_absolute_error': 1e-8, 'max_reference_roundtrip_error': 1e-12,
              'max_zero_continuity_error': 1e-12, 'M00_Step1B_static_max_abs_error': 1e-10,
              'M00_Step1B_R1_max_abs_error': 1e-10, 'max_trim_scaled_residual': 1e-12,
              'max_trim_rhs_residual': 1e-8, 'max_care_relative_residual': 1e-7,
              'max_jacobian_relative_difference': 1e-6}
    for key, limit in limits.items():
        if not math.isfinite(summary[key]) or summary[key] >= limit:
            raise ValueError(f'验收失败：{key}={summary[key]} / {limit}')
    if summary['minimum_controllability_rank'] != 8 or summary['thrust_N'] != 0:
        raise ValueError('无动力BTT维数/可控性不一致')
    scans = read_csv(out / CORE[2]); stations = {float(r['x_ns_m']) for r in scans}
    expected = {(v, x, n, m) for v in VARIANTS for x in stations for n in {r['case'] for r in read_csv(GEOMETRY)} for m in MACHS}
    keys = {(r['model_variant'], float(r['x_ns_m']), r['case'], float(r['Mach'])) for r in scans}
    if len(scans) != len(expected) or keys != expected:
        raise ValueError('双轨全10×5扫描缺项或重复')
    by_key = {(r['model_variant'], float(r['x_ns_m']), r['case'], float(r['Mach'])): r for r in scans}
    static_error = 0.
    for old in read_csv(STEP1B / 'xns_scan_cases.csv'):
        r = by_key['single_sided_delta', float(old['x_ns_m']), 'M00_ref', float(old['Mach'])]
        static_error = max(static_error, *(abs(float(r[f])-float(old[f])) for f in
            ('trim_elevator_deg', 'trim_alpha_deg', 'SM', 'Cn_beta_dynamic', 'LD')))
    if static_error >= 1e-10:
        raise ValueError('存量M00静态回归失败')
    envelope = read_csv(out / CORE[3])
    envelope_keys = {(r['model_variant'], r['strategy'], float(r['x_ns_m']), float(r['Mach'])) for r in envelope}
    expected_envelope = {(v, s, x, m) for v in VARIANTS for s in STRATEGIES for x in stations for m in MACHS}
    if len(envelope) != len(expected_envelope) or envelope_keys != expected_envelope:
        raise ValueError('五策略逐Ma包络不完整')
    for r in scans:
        if r['unpowered_trim'] == 'CONVERGED' and (float(r['scaled_trim_residual']) >= 1e-12 or float(r['rhs_residual']) >= 1e-8):
            raise ValueError('收敛配平残差超限')
    selected, evaluations = read_csv(out / CORE[8]), read_csv(out / CORE[7])
    groups = {(r['hardware'], r['case'], float(r['Mach'])) for r in selected}
    if len(selected) != len(groups) * 2 or len(evaluations) != len(groups) * 65 or len(groups) != summary['controller_conditions']:
        raise ValueError('控制工况或搜索预算不完整')
    r1_error = 0.
    for old in read_csv(STEP1B / 'xc_selected_comparison.csv'):
        if old['case'] != 'M00_ref':
            continue
        matches = [r for r in selected if r['case']=='M00_ref' and float(r['Mach'])==float(old['Mach']) and
                   r['mode']==old['mode'] and abs(float(r['x_ns_m'])-float(old['x_ns_m']))<1e-9]
        if len(matches) != 1 or truth(matches[0]['R1_feasible']) != truth(old['R1_feasible']):
            raise ValueError('M00两站位R1回归身份或状态不一致')
        for field in ('xc_attitude', 'xc_integral', 'xc_input', 'J_Ck', 'elevator_peak_deg', 'GM_min_db', 'PM_min_deg'):
            a, b = float(matches[0][field]), float(old[field])
            difference = 0. if a == b else abs(a-b)
            if not math.isfinite(difference):
                raise ValueError('M00裕度或指标出现非有限差异')
            r1_error = max(r1_error, difference)
    if r1_error >= 1e-10:
        raise ValueError('存量M00选定R1回归失败')
    for r in evaluations:
        if 'GM_T_db' in r or 'PM_T_deg' in r or int(r['controllability_rank']) != 8 or float(r['care_relative_residual']) >= 1e-7 or float(r['jacobian_relative_difference']) >= 1e-6:
            raise ValueError('LQI数值/通道验收失败')
    for h, name, mach in groups:
        e = [r for r in evaluations if r['hardware'] == h and r['case'] == name and float(r['Mach']) == mach]
        grid = {tuple(float(r[k]) for k in ('xc_attitude', 'xc_integral', 'xc_input')) for r in e if r['mode'] == 'grid'}
        if len(grid) != 45 or sum(r['mode'] == 'local' for r in e) != 20:
            raise ValueError('要求45粗搜＋20局部精搜')
        counts = {(mode, trial): 0 for mode in ('default', 'optimized') for trial in ('alpha', 'roll')}
        trajectory = out / f'trajectory_{h}_{name}_Ma{mach:g}.csv'
        with trajectory.open(encoding='utf-8-sig', newline='') as stream:
            for r in csv.DictReader(stream):
                key = r['mode'], r['trial']
                if key not in counts or abs(float(r['time_s']) - counts[key] * .002) >= 1e-10:
                    raise ValueError('12状态轨迹时间网格不完整')
                if not all(math.isfinite(float(r[k])) for k in ('alpha_rad', 'beta_rad', 'p_rad_s', 'q_rad_s', 'r_rad_s',
                    'phi_rad', 'elevator_rad', 'elevator_rate_rad_s', 'aileron_rad', 'aileron_rate_rad_s', 'integral_alpha_rad_s', 'integral_phi_rad_s')):
                    raise ValueError('12状态轨迹存在非有限值')
                counts[key] += 1
        if set(counts.values()) != {7501}:
            raise ValueError('要求每条15秒轨迹7501行')
    calibration = read_csv(out / CORE[1])
    wanted = {('M01_center', .6), ('M01_center', 8.), ('M01_center', 12.), ('M08_p40_2500_m25', 1.4)}
    if {(r['case'], float(r['Mach'])) for r in calibration} != wanted:
        raise ValueError('独立Fluent四工况标定不完整')
    calibration_stations = {7.35, 8.839, summary['morph_opt_xns_m']}
    expected_calibration = {(n, m, v, x) for n, m in wanted for v in VARIANTS for x in calibration_stations}
    if len(calibration) != len(expected_calibration) or {(r['case'], float(r['Mach']), r['model_variant'], float(r['x_ns_m'])) for r in calibration} != expected_calibration:
        raise ValueError('独立标定的双轨/站位不完整')
    if any(r['status'] != 'RECOMMENDATION_ONLY_NOT_RUN' for r in read_csv(out / CORE[9])):
        raise ValueError('Fluent建议状态错误')
    effects = read_csv(out / CORE[6])
    if len(effects) != len(stations) * 2 * 3 * 8 or max(float(r['reconstruction_max_abs_error']) for r in effects) >= 1e-10:
        raise ValueError('完整2^3析因重构失败')
    summary.update(anchoring_checks=anchoring)
    return summary


def layout_qa(fig, labels):
    """Measure rendered text, callout boxes and separation from every data panel."""
    from matplotlib.text import Annotation, Text
    fig.canvas.draw(); renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    def bounds(text):
        patch = text.get_bbox_patch()
        return patch.get_window_extent(renderer) if patch is not None else text.get_window_extent(renderer)

    outside = []
    for t in texts:
        b = bounds(t)
        if not (fig.bbox.x0 - 1 <= b.x0 and b.x1 <= fig.bbox.x1 + 1 and fig.bbox.y0 - 1 <= b.y0 and b.y1 <= fig.bbox.y1 + 1):
            outside.append(t.get_text())
    overlaps = []
    for j, a in enumerate(texts):
        ba = bounds(a)
        if ba.width == 0 or ba.height == 0:
            continue
        for b in texts[j+1:]:
            bb = bounds(b)
            intersection = __import__('matplotlib').transforms.Bbox.intersection(ba, bb)
            if intersection is not None and intersection.width > 1 and intersection.height > 1:
                overlaps.append((a.get_text(), b.get_text()))
    legends = fig.legends + [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    legend_data = sum(leg.get_window_extent(renderer).overlaps(ax.bbox) for leg in legends for ax in fig.axes)
    annotation_data = sum(bounds(t).overlaps(ax.bbox) for t in labels for ax in fig.axes)
    arrow_text = 0
    for annotation in fig.findobj(Annotation):
        if annotation.arrow_patch is not None:
            path = annotation.arrow_patch.get_path().transformed(annotation.arrow_patch.get_transform())
            arrow_box = path.get_extents()
            arrow_text += sum(arrow_box.overlaps(bounds(t)) and path.intersects_bbox(bounds(t), filled=False)
                              for t in texts if t is not annotation)
    if outside or overlaps or legend_data or annotation_data or arrow_text:
        raise ValueError(f'布局QA失败：画布外={outside},文本重叠={overlaps},图例/数据={legend_data},注释/数据={annotation_data},引线/文字={arrow_text}')
    return dict(status='PASSED', visible_text_count=len(texts), text_outside_canvas=0, text_overlap_pairs=0,
                legend_data_overlap_pairs=0, annotation_data_overlap_pairs=0,
                leader_text_overlap_pairs=0,
                data_label_overlap_pairs=0, data_label_policy='Rendered callout boxes and station labels occupy separate annotation bands')


def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
    scans, envelope, selected = read_csv(out / CORE[2]), read_csv(out / CORE[3]), read_csv(out / CORE[8])
    calibration = read_csv(out / CORE[1])
    summary = read_json(out / 'matlab_prescreen_summary.json')
    checks = {}; colours = ['#28658b', '#b26438', '#39836c', '#8458a0', '#9e4559']
    stations = sorted(summary['representative_x_ns_m'])
    strategy_labels = ['Fixed M00', 'Best fixed 9-pt', 'Morph 10-pt (max L/D)',
                       'Morph 9-pt (max L/D)', r'Morph 10-pt (min $|\delta_e|$)']
    styles = ['-', ':', '-', '--', '-.']
    warning_colour = '#e52b32'
    direction_symbol = r'$C_{n\beta,\mathrm{dyn}}$'

    def limit(ax, y, label, annotations):
        ax.axhline(y, ls='--' if abs(y)==20 else ':', color='#9a4640', lw=.9, zorder=1)
        annotations.append(ax.text(1.016, y, label, transform=ax.get_yaxis_transform(), va='center', fontsize=8, color='#873d37'))

    def rail_text(fig, ax, text, annotations, colour='#334552'):
        box = ax.get_position()
        label = fig.text(box.x1+.025, box.y1-.012, text, ha='left', va='top', fontsize=9,
                         color=colour, linespacing=1.5,
                         bbox=dict(boxstyle='round,pad=0.45', facecolor='white', edgecolor=colour, linewidth=.8))
        annotations.append(label)
        return label

    def finish(fig, name, annotations, semantics):
        checks[name] = layout_qa(fig, annotations)
        checks[name]['semantic_checks'] = semantics
        fig.savefig(out / name, dpi=300)
        with Image.open(out / name) as im:
            dpi = im.info.get('dpi', (0, 0))
            if any(abs(x-300) > .1 for x in dpi):
                raise ValueError('PNG必须为300DPI')
            checks[name].update(width_px=im.width, height_px=im.height, dpi=list(dpi))
        plt.close(fig)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, axes = plt.subplots(4, 1, figsize=(16.8, 18.4), sharex=True)
        fig.subplots_adjust(left=.255, right=.82, bottom=.065, top=.82, hspace=.5)
        annotations = []
        main = [r for r in envelope if r['model_variant'] == 'single_sided_delta']
        for j, (strategy, colour, label, style) in enumerate(zip(STRATEGIES, colours, strategy_labels, styles)):
            a = [r for r in main if r['strategy'] == strategy and float(r['Mach']) == .6]
            x = np.array([float(r['x_ns_m']) for r in a])
            good = np.array([truth(r['static_5Mach_feasible']) for r in a])
            edges = np.diff(np.r_[False, good, False].astype(int))
            for start, end in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)-1):
                axes[0].hlines(j, x[start], x[end], color=colour, lw=3, alpha=.75)
                axes[0].scatter([x[start], x[end]], [j, j], marker='|', s=65, color=colour, linewidths=1.4)
            ka = np.array([float(r['K_A']) if valid else np.nan for r, valid in zip(a, good)])
            if j==0:
                axes[1].scatter(x[good], ka[good], s=210, marker='*', facecolor='#ffd65a',
                                edgecolor='#184f78', linewidths=1.3, zorder=7)
                fixed_x, fixed_y = x[good], ka[good]
            else:
                axes[1].plot(x, ka, color=colour, ls=style, lw=2 if j==2 else 1.4, zorder=4 if j==2 else 5)
                tail = good & (x>=10.1)
                if j in (2, 3):
                    axes[1].scatter(x[tail], ka[tail], s=60 if j==2 else 10, marker='o',
                                    facecolor='white' if j==2 else colour, edgecolor=colour,
                                    linewidths=1.3 if j==2 else .5, zorder=6 if j==2 else 7)
            for ax, mach, field in ((axes[2], 4., 'trim_elevator_deg'), (axes[3], 1.4, 'Cn_beta_dynamic')):
                b = [r for r in main if r['strategy']==strategy and float(r['Mach'])==mach]
                ax.plot(x, [float(r[field]) for r in b], color=colour, ls=style,
                        lw=2.1 if j==2 else 1.3, zorder=3+j/10)
        axes[0].set_yticks(range(5), strategy_labels)
        axes[0].set_ylim(-.6, 4.6); axes[0].set_ylabel('Five-condition feasibility')
        axes[1].set_ylabel(r'$K_A$ (feasible samples)')
        axes[2].set_ylabel(r'Ma 4 trim $\delta_e$ (deg)'); axes[2].set_ylim(-36, 24)
        for y in (-20, -15, 15, 20):
            limit(axes[2], y, f'{y:+g} deg', annotations)
        axes[3].set_ylabel(r'Ma 1.4 '+direction_symbol)
        limit(axes[3], 0, direction_symbol+r'$=0$', annotations)
        axes[3].margins(y=.15)
        titles = ['(a) Feasible sampled runs (segments guide the eye)',
                  '(b) Same-hardware performance and the isolated fixed-M00 point',
                  '(c) Ma 4 elevator demand', '(d) Ma 1.4 directional constraint']
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc='left', pad=12, fontsize=10); ax.set_xlim(6.7, 13.5); ax.grid(alpha=.14)
            for x, style in zip(stations, (':', '--', '-.')):
                ax.axvline(x, ls=style, color='#697884', alpha=.65, lw=.9, zorder=1)
        axes[-1].set_xlabel(r'BASIC nonstructural mass station $x_{ns}$ (m)')
        station_labels = []
        for x, height in zip(stations, (.885, .86, .885)):
            fx = fig.transFigure.inverted().transform(axes[0].transData.transform((x, 0)))[0]
            label = fig.text(fx, height, rf'$x_{{ns}}={x:.3f}$ m', ha='center', va='center', fontsize=10,
                             bbox=dict(facecolor='white', edgecolor='#b4bdc4', boxstyle='round,pad=.25'))
            station_labels.append(label); annotations.append(label)
        rail_text(fig, axes[1], 'Fixed M00 only\n'+r'$x_{ns}=8.839$ m'+'\nHighlighted star', annotations)
        handles = [Line2D([], [], color=c, ls=s, lw=2, label=l) for c,s,l in zip(colours,styles,strategy_labels)]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51, .944), ncol=3, fontsize=9)
        fig.suptitle('Unpowered morphing: relaxation of the Ma 4 and Ma 1.4 constraints', y=.988, fontsize=14)
        fig.text(.51, .965, r'All five conditions share the hard constraints, including $SM\geq SM_{\min}$',
                 ha='center', fontsize=10)
        assert [t.get_text() for t in axes[0].get_yticklabels()]==strategy_labels
        finish(fig, 'fig_morph_xns_window_unlock.png', annotations,
               dict(panels=4, representative_station_labels_m=stations, staggered_station_labels=True,
                    legend_and_axis_names_identical=True, Ma1p4_directional_panel=True,
                    isolated_fixed_M00_star_points=len(fixed_x), overlapping_tail_series_open_and_filled=True))

        fig, axes = plt.subplots(3, 1, figsize=(16, 15.8))
        fig.subplots_adjust(left=.10, right=.77, bottom=.065, top=.81, hspace=.48)
        annotations = []; names = sorted({r['case'] for r in scans})
        offsets = [-.14, 0., .14]; markers = ['o', 's', '^']; station_colours = [colours[0], colours[2], colours[1]]
        for h, x in enumerate(stations):
            for variant, ls in zip(VARIANTS, ('-', '--')):
                for ax, mach, field in zip(axes, (4., 1.4, 1.4), ('trim_elevator_deg', 'Cn_beta_dynamic', 'SM')):
                    rows = [next(r for r in scans if r['case'] == name and float(r['Mach']) == mach and
                            abs(float(r['x_ns_m'])-x) < 1e-9 and r['model_variant'] == variant) for name in names]
                    label = rf'$x_{{ns}}={x:.3f}$ m, '+('single-sided' if variant==VARIANTS[0] else 'central')
                    ax.plot(np.arange(10)+offsets[h], [float(r[field]) for r in rows], color=station_colours[h], ls=ls,
                            marker=markers[h] if ls=='-' else None, ms=7 if h==0 else 4.5,
                            markerfacecolor='white' if h==0 else station_colours[h],
                            markeredgewidth=1.2, lw=1.5 if ls=='-' else 1., label=label, zorder=3 if ls=='-' else 4)
        for ax in axes:
            ax.set_xticks(range(10), [n[:3] for n in names]); ax.set_xlabel('Discrete configuration'); ax.grid(alpha=.14)
        axes[0].set_ylim(-36, 23); axes[0].set_ylabel(r'Ma 4 trim $\delta_e$ (deg)')
        for y in (-20, -15, 15, 20):
            limit(axes[0], y, f'{y:+g} deg', annotations)
        axes[1].set_ylabel('Ma 1.4 '+direction_symbol); limit(axes[1], 0, direction_symbol+r'$=0$', annotations)
        axes[2].set_ylabel('Ma 1.4 static margin SM'); limit(axes[2], .02, r'$SM_{min}=0.02$', annotations)
        actual_points = []; arrow_count=0; m08=names.index('M08_p40_2500_m25')
        for ax, field in zip(axes[1:], ('Cn_beta_dynamic', 'SM')):
            values=[]
            for h, x in enumerate(stations):
                row = next(r for r in calibration if r['case']=='M08_p40_2500_m25' and float(r['Mach'])==1.4
                           and abs(float(r['x_ns_m'])-x)<1e-9 and r['model_variant']=='single_sided_delta')
                predicted, actual = float(row['predicted_'+field]), float(row['actual_'+field])
                xpos=m08+offsets[h]
                artist=ax.scatter([xpos], [actual], marker='*', s=105, color=warning_colour,
                                  edgecolor='white', linewidths=.6, zorder=9)
                assert abs(float(artist.get_offsets()[0,1])-actual)<1e-14
                ax.annotate('', xy=(xpos,actual), xytext=(xpos,predicted),
                            arrowprops=dict(arrowstyle='-|>',color=warning_colour,lw=1.2), zorder=8)
                values.append(actual); arrow_count+=1
                actual_points.append(dict(x_ns_m=x, field=field, actual_Fluent=actual, anchored_prediction=predicted))
            ax.margins(y=.18)
            lo,hi=ax.get_ylim(); span=hi-min(lo,min(values))
            ax.set_ylim(min(lo,min(values)-.08*span),hi)
            message='M08 actual Fluent:\n'+r'$SM<0,\ C_{n\beta,\mathrm{dyn}}<0$'+'\nMismatch warning\n'
            message+='\n'.join(f'{x:.3f} m: {v:+.4f}' for x,v in zip(stations,values))
            rail_text(fig, ax, message, annotations, warning_colour)
        axes[2].axhline(0,color='#a4adb3',lw=.7,zorder=1)
        for ax, title in zip(axes, ('(a) Ma 4 elevator demand', '(b) Ma 1.4 directional dynamic criterion', '(c) Ma 1.4 static margin')):
            ax.set_title(title, loc='left', pad=12, fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.46,.939),ncol=3,fontsize=9)
        fig.suptitle('Ten-configuration tradeoffs and the independent Fluent mismatch',y=.988,fontsize=14)
        fig.text(.46,.87,'(b, c): single-sided and central nearly coincide; station series are horizontally offset.',
                 ha='center',fontsize=10)
        fig.text(.46,.848,'Red stars and arrows: M08 actual Fluent and prediction-to-Fluent deviations.',ha='center',fontsize=10)
        assert len(actual_points)==6 and arrow_count==6
        finish(fig,'fig_morph_10pt_ma4_ma1p4_tradeoff.png',annotations,
               dict(station_order_m=stations, station_series_offsets=offsets, actual_Fluent_points=actual_points,
                    actual_Fluent_point_count=6, prediction_to_Fluent_arrows=6, mismatch_callout_boxes=2,
                    nearly_coincident_model_note=True, direction_symbol=direction_symbol))

        hardware_station={r['hardware']:float(r['x_ns_m']) for r in selected}
        groups=sorted({(r['hardware'],r['case'],float(r['Mach'])) for r in selected},
                      key=lambda key:(hardware_station[key[0]],key[1],key[2]))
        optimized=[next(r for r in selected if (r['hardware'],r['case'],float(r['Mach']))==key and r['mode']=='optimized') for key in groups]
        defaults=[next(r for r in selected if (r['hardware'],r['case'],float(r['Mach']))==key and r['mode']=='default') for key in groups]
        fail=np.array([not truth(r['all_feasible']) for r in optimized])
        fig, axes = plt.subplots(4, 1, figsize=(18.5, 17), sharex=True)
        fig.subplots_adjust(left=.075,right=.84,bottom=.16,top=.83,hspace=.38)
        annotations=[]; xpos=np.arange(len(groups)); good_peak=None; failed_peak=None
        for j,field in enumerate(('elevator_peak_deg','GM_min_db','PM_min_deg','J_Ck')):
            ax=axes[j]
            for x in xpos[fail]:
                ax.axvspan(x-.44,x+.44,color='#fce2e2',zorder=0)
            default_values=np.array([float(r[field]) for r in defaults]); default_values[~np.isfinite(default_values)]=np.nan
            values=np.array([float(r[field]) for r in optimized]); values[~np.isfinite(values)]=np.nan
            ax.scatter(xpos-.13,default_values,s=20,color='#949ba0',zorder=3)
            good=ax.scatter(xpos[~fail]+.13,values[~fail],s=24,color=colours[0],zorder=4)
            if j==0:
                good_peak=good
                failed_peak=ax.scatter(xpos[fail]+.13,values[fail],s=115,marker='x',color=warning_colour,linewidths=2.2,zorder=6)
            else:
                ax.scatter(xpos[fail]+.13,values[fail],s=49,facecolor='white',edgecolor=warning_colour,linewidths=1.4,zorder=5)
        axes[0].set_ylim(0, 24); limit(axes[0], 15, '15 deg sample', annotations); limit(axes[0], 20, '20 deg limit', annotations)
        limit(axes[1], 6, '6 dB', annotations); limit(axes[2], 45, '45 deg', annotations)
        for ax, title, ylabel in zip(axes, ('(a) Elevator response peak', '(b) Minimum dual-channel gain margin', '(c) Minimum dual-channel phase margin', '(d) Tracking cost'),
            (r'Peak $|\delta_e|$ (deg)', 'GM (dB)', 'PM (deg)', r'$J_{Ck}$')):
            ax.set_title(title, loc='left', pad=12); ax.set_ylabel(ylabel); ax.grid(alpha=.16); ax.margins(y=.18)
        labels = [f'{name[:3]} / Ma {mach:g}' for h, name, mach in groups]
        axes[-1].set_xticks(xpos, labels, rotation=90, fontsize=7)
        axes[-1].set_xlabel('Configuration and Mach within each mass station')
        axes[-1].set_xlim(-.6,len(groups)-.4)
        ordered_hardware=sorted(hardware_station,key=hardware_station.get)
        headings=[]
        for h in ordered_hardware:
            indices=[j for j,key in enumerate(groups) if key[0]==h]; start,end=min(indices),max(indices)
            if start:
                for ax in axes:
                    ax.axvline(start-.5,color='#75818a',lw=1.1,zorder=2)
            fx=fig.transFigure.inverted().transform(axes[0].transData.transform(((start+end)/2,0)))[0]
            label=fig.text(fx,.874,rf'$x_{{ns}}={hardware_station[h]:.3f}$ m ({h})',ha='center',va='center',fontsize=11,
                           bbox=dict(facecolor='white',edgecolor='#aeb9c2',boxstyle='round,pad=.3'))
            annotations.append(label); headings.append(dict(hardware=h,x_ns_m=hardware_station[h],first_index=start,last_index=end))
        handles=[Line2D([],[],marker='o',ls='none',color='#949ba0',label='Default weights'),
                 Line2D([],[],marker='o',ls='none',color=colours[0],label='Optimized, feasible'),
                 Line2D([],[],marker='x',ls='none',color=warning_colour,ms=9,mew=2,label='Failed optimized: cross in (a)'),
                 Line2D([],[],marker='o',ls='none',color=warning_colour,mfc='white',label='Failed optimized: open circle in (b-d)'),
                 Patch(facecolor='#fce2e2',edgecolor='none',label='Failed condition in every panel')]
        fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.47,.944),fontsize=9)
        fig.suptitle('Unpowered BTT verification across three nonstructural mass stations',y=.988,fontsize=14)
        fig.text(.47,.965,'12 states, 45 coarse and 20 local weights, 0.002 s time step, 15 s response',ha='center',fontsize=10)
        good_positions=np.asarray(good_peak.get_offsets())[:,0]
        assert not any(np.any(np.isclose(good_positions,x+.13,atol=1e-10)) for x in xpos[fail])
        assert len(failed_peak.get_offsets())==int(fail.sum())
        finish(fig,'fig_morph_btt_r1_verification.png',annotations,
               dict(hardware_groups_in_station_order=headings, failed_conditions=[f'{h}:{n[:3]}:Ma{m:g}' for (h,n,m),bad in zip(groups,fail) if bad],
                    failed_peak_cross_markers=int(fail.sum()), failed_peak_filled_markers=0,
                    failed_condition_bands_per_panel=int(fail.sum()), failure_open_circles_in_panels_b_c_d=True,
                    hardware_group_separators_per_panel=len(headings)-1))
    if caught:
        raise RuntimeError('绘图告警：' + '; '.join(str(w.message) for w in caught))
    return dict(status='PASSED', dpi=300, missing_glyph_warnings=0, other_warning_count=0, labels='English mathtext', images=checks)


def report(out, summary):
    matlab = read_json(out / 'matlab_prescreen_summary.json')
    envelope, selected, calibration = read_csv(out / CORE[3]), read_csv(out / CORE[8]), read_csv(out / CORE[1])
    windows, effects, recommendations = read_csv(out / CORE[4]), read_csv(out / CORE[6]), read_csv(out / CORE[9])
    opt = matlab['morph_opt_xns_m']
    lines = ['# 类 X-37B 无动力 Ma 4／Ma 1.4 变构解锁零 CFD 预筛', '',
        f'本次状态为 `{summary["status"]}`。主轨采用单边 CBAERO 增量锚定，扫描 {matlab["scan_points"]} 个共享质量站位、'
        f'10 个离散构型和 5 个 Ma；两轨共 {matlab["scan_rows"]} 行静态评价。'
        f'优选共享站位为 x_ns={opt:.3f} m，选择规则为 `{matlab["morph_opt_selection"]}`。'
        '该站位为预筛候选，未写回既有采用文件。', '',
        '## 研究问题、输入与方法', '',
        '研究对象为无动力再入滑翔飞行器，T≡0。五个冻结点为 Ma=0.6、1.4、4、8、12，'
        '法向载荷因子依次为 1、1、1、0.89、0.75。沿用 Knee 的实际大气和速度，'
        '外形参数 x_g 保持既有采用值；变构样本为 M00_ref、中心点及八角点 M01～M09。'
        '4000 kg 非结构质量位于 BASIC [x_ns,0,0] m，裸结构使用 Stage 3A 分布质量与截面内禀惯量。'
        '先转换 BASIC／FRD 轴系，再由三维 Steiner 定理合成总质心惯量。', '',
        '原生 CBAERO 的 0→+15°、0→−15°割线只读提取，局部模型分量约定与 3B 一致：'
        '纵向保留 CX、CZ、Cm 的升降舵导数，零点及攻角／侧滑／副翼项复用已核查的 3B 模型。'
        '6×5 矩阵列为 [C0,Cα,Cδe,Cβ,Cδa]，行是 [CX,CY,CZ,Cl,Cm,Cn]，导数单位 rad⁻¹。'
        '所有参考面积、弦长、展长、三维力矩参考点和攻角展开点先守恒转换至 M00 公共量；'
        '转换产生的全部交叉项保留。单边主轨为 Fluent_M00,side + (CBAERO_morph,side−CBAERO_M00,side)。'
        '中央对照轨在两侧分别叠加原 cbaero_9pt_common_ref_delta.csv 中的中央增量。'
        'Ma 0.6 缺少 M00 负侧 Fluent，显式沿用正侧并记录 NO_NEGATIVE_SECANT_EXTRAPOLATED；'
        '主轨的负侧变构增量仍来自原生 CBAERO 负侧。', '',
        '统一五未知量为 α、β、φ、δe、δa；平衡法向／侧向投影和三个力矩，要求内部无量纲残差<10⁻¹²、'
        '完整六状态 RHS 残差<10⁻⁸。硬约束沿用 Step 1B：|δe|≤20°，归一化 L/D≥0.95，'
        'SM_min=[−0.15,0.02,0.02,0.02,0]，Cnβ,dynamic>10⁻¹⁰，Ma≤1.4 另要求 LCDP>10⁻¹⁰，CD>0。'
        'Cnβ,dynamic=Cnβ cosα−(Izz/Ixx)Clβ sinα。攻角和舵偏覆盖另列，不把局部割线当作已验证曲面。', '',
        'x_ns 在 [6.839,13.339] m 按 0.25 m 基础步长采样，并入 7.350、8.839 m 和 Step 1B 全部 36 站位；'
        '在 M00 与十点变构策略的五 Ma 硬约束及无舵偏外推可行性切换附近按 0.05 m 加密。'
        '窗口端点是通过采样点，外侧失败点仅提供离散括区，不证明两点间连续可行。', '',
        'K_A 为五 Ma 等权平均的 L/D／既有 referenceLD。每站位分别比较 M00 固定构型、'
        '新增九点中跨 Ma 共用一个构型的最优固定方案、十点／九点逐 Ma 最大可行 L/D、'
        '以及十点逐 Ma 最小可行 |δe|。未满足五 Ma 约束的 K_A 留空；其最小违约选择仅用于诊断。', '',
        '## 锚定、守恒与独立 Fluent 标定', '',
        f'Python q=1 力／力矩守恒最大绝对误差为 {summary["anchoring_checks"]["maximum_wrench_conservation_abs_error_q_equals_one"]:.4g}；'
        f'往返误差 {summary["anchoring_checks"]["maximum_reference_roundtrip_abs_error"]:.4g}。'
        f'M00 正负侧五 Ma 精确锚定误差 {summary["anchoring_checks"]["M00_Fluent_anchor_max_abs_error"]:.4g}。'
        f'MATLAB 裸／总质心两支过零误差 {matlab["max_zero_continuity_error"]:.4g}，'
        f'全十构型 Steiner 回归误差 {matlab["max_Steiner_absolute_error"]:.4g}。', '',
        '独立标定不参与模型修正或策略拟合。下表在原锁定站位比较已实算的四个 Fluent 变构工况；'
        '误差均为预测−Fluent，完整两轨、多站位结果见 fluent_anchored_calibration.csv。', '',
        '| 构型 | Ma | 模型 | 预测/实算 δe (°) | ΔSM | ΔCnβ,dynamic | ΔL/D |',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in calibration:
        if abs(float(r['x_ns_m'])-7.35) < 1e-9:
            lines.append(f'| {r["case"]} | {float(r["Mach"]):g} | {r["model_variant"]} | '
                f'{float(r["predicted_trim_elevator_deg"]):.6f}/{float(r["actual_trim_elevator_deg"]):.6f} | '
                f'{float(r["error_SM"]):+.6g} | {float(r["error_Cn_beta_dynamic"]):+.6g} | {float(r["error_LD"]):+.6g} |')
    risk = [r for r in calibration if float(r['Mach']) == 1.4 and r['model_variant'] == 'single_sided_delta']
    lines += ['', 'M08 @ Ma 1.4 明确标记 TRANSONIC_SM_CN_BETA_DYNAMIC_MISMATCH_WARNING。'
        + '；'.join(f'x_ns={float(r["x_ns_m"]):.3f} m：预测/Fluent SM={float(r["predicted_SM"]):.6g}/{float(r["actual_SM"]):.6g}，'
          f'Cnβ,dynamic={float(r["predicted_Cn_beta_dynamic"]):.6g}/{float(r["actual_Cn_beta_dynamic"]):.6g}' for r in risk)
        + '。此处误差来自已实算对照，不能仅凭低保真筛查满足阈值就确认跨声速解锁；'
        '其他构型没有独立 Fluent 标定，不能将 M08 的误差直接当作它们的确定误差界。', '',
        '## 共享站位窗口与策略性能', '',
        '| x_ns (m) | 主轨策略 | 五 Ma 静态通过 | 舵偏无外推 | K_A | 逐 Ma 构型 (0.6/1.4/4/8/12) |',
        '|---:|---|---:|---:|---:|---|']
    for x in matlab['representative_x_ns_m']:
        for strategy in STRATEGIES:
            group = [r for r in envelope if r['model_variant'] == 'single_sided_delta' and r['strategy'] == strategy and abs(float(r['x_ns_m'])-x)<1e-9]
            r = group[0]; ka = float(r['K_A']); ka_text = f'{ka:.7f}' if math.isfinite(ka) else '未满足五Ma'
            lines.append(f'| {x:.3f} | {strategy} | {int(truth(r["static_5Mach_feasible"]))} | '
                f'{int(truth(r["zero_elevator_extrapolation"]))} | {ka_text} | ' + '/'.join(v['selected_case'][:3] for v in group) + ' |')
    lines += ['', '| 模型 | 策略 | 窗口判据 | 通过采样端点 (m) | 外侧失败括区 (m) |', '|---|---|---|---|---|']
    for r in windows:
        lines.append(f'| {r["model_variant"]} | {r["strategy"]} | {r["window_type"]} | '
            f'{r["sampled_start_x_ns_m"]}～{r["sampled_end_x_ns_m"]} | {r["lower_outside_x_ns_m"]}／{r["upper_outside_x_ns_m"]} |')
    lines += ['', '![共享质量站位和变构可行窗口](fig_morph_xns_window_unlock.png)', '',
        '上述策略在同一 x_ns 处使用相同非结构质量预算与硬件参数，逐构型惯量随真实几何更新。'
        '同站位 PM−M00 或 PM−最佳固定九点的差异属于同硬件离散变构及按同规则整定控制器的收益；'
        '将 morph_opt_xns 的 PM 与原 7.350 m 的 M00 比较时，同时改变质量布置，须称为质量—变构联合设计差异。', '',
        '窗口拓宽按同一站位集合比较；下表的总跨度是各采样通过段的端点差之和，单独一个通过点的跨度为0，'
        '不把离散括区解释为连续可行域。', '',
        '| 模型 | 策略 | 五Ma通过站位 | 舵偏无外推站位 | 通过段数 | 采样段跨度合计 (m) |',
        '|---|---|---:|---:|---:|---:|']
    for r in window_statistics(out):
        lines.append(f'| {r["model_variant"]} | {r["strategy"]} | {r["static_feasible_stations"]} | '
                     f'{r["zero_extrapolation_stations"]} | {r["sampled_window_count"]} | {r["sampled_span_sum_m"]:.3f} |')
    lines += ['',
        '## 八角点主效应与交互作用', '',
        '八角点按各因子低／高水平编码 −1／+1，使用全部 2³ 项正交分解，'
        'y=b0+Σbi zi+Σbij zi zj+b123 z1z2z3。主效应及交互效应均报告 2b，'
        '保留三阶项以核对完整重构；中心点和 M00 不进入析因系数。'
        '对于当前负舵偏需求，正的δe效应使需求向零靠近；Cnβ,dynamic和SM的正效应提高相应筛查指标。'
        '这是固定站位、两级区间上的响应差异，不能当作连续几何导数或高保真因果规律。', '',
        '| x_ns (m) | 响应 | 项 | 高−低效应 |', '|---:|---|---|---:|']
    for r in effects:
        if r['model_variant'] == 'single_sided_delta' and abs(float(r['x_ns_m'])-opt)<1e-9 and r['effect'] != 'intercept':
            lines.append(f'| {opt:.3f} | {r["response"]} | {r["effect"]} | {float(r["high_minus_low_effect"]):+.7g} |')
    main = {(r['response'],r['effect']):float(r['high_minus_low_effect']) for r in effects if r['model_variant']=='single_sided_delta'
            and abs(float(r['x_ns_m'])-opt)<1e-9 and r['effect'] in ('m_wing_SF_deg','m_wing_HL_mm','tail_deg')}
    assert len(main)==9
    lines += ['', f'在该站位的两级锚定模型中，尾翼因子对Ma4配平δe的高−低主效应为 '
        f'{main["trim_elevator_deg","tail_deg"]:+.5f}°，翼SF与HL分别为 '
        f'{main["trim_elevator_deg","m_wing_SF_deg"]:+.5f}°和{main["trim_elevator_deg","m_wing_HL_mm"]:+.5f}°。'
        '尾翼因子是本八角点区间减轻负舵偏需求的主要项；'
        f'同时其Ma1.4 SM效应为{main["SM","tail_deg"]:+.6f}，Cnβ,dynamic效应为'
        f'{main["Cn_beta_dynamic","tail_deg"]:+.6f}，体现俯仰静稳与方向指标之间的权衡。'
        f'翼SF对Cnβ,dynamic的效应为{main["Cn_beta_dynamic","m_wing_SF_deg"]:+.6f}；'
        f'HL对SM的效应为{main["SM","m_wing_HL_mm"]:+.6f}，但增加了Ma4负舵偏需求。'
        '这些响应包含模型内的配平和惯量耦合，不外推为已验证的真实气动物理规律。']
    lines += ['', '![Ma 4 与 Ma 1.4 十构型权衡](fig_morph_10pt_ma4_ma1p4_tradeoff.png)', '',
        '## 无动力 BTT 闭环 R1 复核', '',
        f'实际复核 {matlab["controller_conditions"]} 个去重的硬件／构型／Ma 组合，'
        f'共 {matlab["controller_evaluations"]} 次权重评价。每组合固定 45 组粗搜及 20 组局部精搜，'
        '报告默认 [1,1,1] 与预算内优选。八状态 LQI 跟踪 [Δα,Δφ] 并抑制 β，'
        '接两套 20 Hz、阻尼 0.70 二阶舵机后为十二状态；投影 RK4 步长 0.002 s，时长 15 s。'
        '两试验指令为攻角 +2° 与滚转 +5°，时序沿用 Step 1B。'
        '只考核升降舵和副翼，舵位 20°／10°、速率 60°/s，GM≥6 dB、PM≥45°。'
        'R1 通过要求裕度、无饱和、有界和有限同时满足；all_feasible 再与静态硬约束相交。', '',
        f'优选结果 R1 通过 {matlab["optimized_R1_pass"]}/{matlab["controller_conditions"]}，'
        f'静态＋R1 同时通过 {matlab["optimized_all_pass"]}/{matlab["controller_conditions"]}。'
        f'最大 CARE 相对残差 {matlab["max_care_relative_residual"]:.4g}，'
        f'Jacobian 步长对照 {matlab["max_jacobian_relative_difference"]:.4g}，全部可控秩为 8。', '',
        '| x_ns (m) | 构型 | Ma | δe配平 (°) | 响应α范围 (°) | 响应δe范围 (°) | GM/PM | J_Ck | 静态/R1 |',
        '|---:|---|---:|---:|---|---|---|---:|---|']
    optimized = [r for r in selected if r['mode'] == 'optimized']
    pm = [r for r in optimized if abs(float(r['x_ns_m'])-opt)<1e-9 and 'five_Mach_PM' in r['selection_role']]
    for r in optimized:
        lines.append(f'| {float(r["x_ns_m"]):.3f} | {r["case"]} | {float(r["Mach"]):g} | {float(r["trim_elevator_deg"]):.5f} | '
            f'[{float(r["alpha_min_deg"]):.5f},{float(r["alpha_max_deg"]):.5f}] | '
            f'[{float(r["elevator_min_deg"]):.5f},{float(r["elevator_max_deg"]):.5f}] | '
            f'{float(r["GM_min_db"]):.4f}/{float(r["PM_min_deg"]):.4f} | {float(r["J_Ck"]):.6g} | '
            f'{int(truth(r["static_feasible"]))}/{int(truth(r["R1_feasible"]))} |')
    lines += ['', f'优选站位PM组合的五Ma静态＋R1通过数为{sum(truth(r["all_feasible"]) for r in pm)}/{len(pm)}。'
        '动态舵偏覆盖须另外判断：' + '；'.join(f'Ma{float(r["Mach"]):g}响应δe为'
        f'[{float(r["elevator_min_deg"]):.5f},{float(r["elevator_max_deg"]):.5f}]°，超出±15°割线' for r in pm
        if not truth(r['response_elevator_in_sample_interval'])) + '。预算内闭环通过不消除该气动覆盖限制。'
        '侧滑抑制以beta_peak_deg记录，本轮沿用既有R1，未新增β的独立性能阈值。', '']
    lines += ['', '![BTT闭环核验](fig_morph_btt_r1_verification.png)', '',
        '同硬件成对比较（Δ=变构−M00；两者均按同一预算整定）：', '',
        '| x_ns (m) | Ma | 变构 | ΔL/D | Δabs(δe配平) (°) | ΔJ_Ck | M00/变构 all_feasible |',
        '|---:|---:|---|---:|---:|---:|---|']
    for r in optimized:
        if r['case'] == 'M00_ref':
            continue
        b = next((v for v in optimized if v['case'] == 'M00_ref' and v['x_ns_m'] == r['x_ns_m'] and v['Mach'] == r['Mach']), None)
        if b:
            lines.append(f'| {float(r["x_ns_m"]):.3f} | {float(r["Mach"]):g} | {r["case"]} | '
                f'{float(r["LD"])-float(b["LD"]):+.6g} | {abs(float(r["trim_elevator_deg"]))-abs(float(b["trim_elevator_deg"])):+.6g} | '
                f'{float(r["J_Ck"])-float(b["J_Ck"]):+.6g} | {int(truth(b["all_feasible"]))}/{int(truth(r["all_feasible"]))} |')
    lines += ['', '跨硬件对照（Δ=morph_opt_xns的PM−7.350 m的M00，属于质量—变构联合设计差异）：', '',
        '| Ma | PM构型 | ΔL/D | Δδe (°) | ΔJ_Ck |', '|---:|---|---:|---:|---:|']
    for r in optimized:
        if abs(float(r['x_ns_m'])-opt)>1e-9 or 'five_Mach_PM' not in r['selection_role']:
            continue
        b=next(v for v in optimized if v['case']=='M00_ref' and v['Mach']==r['Mach'] and abs(float(v['x_ns_m'])-7.35)<1e-9)
        lines.append(f'| {float(r["Mach"]):g} | {r["case"]} | {float(r["LD"])-float(b["LD"]):+.6g} | '
                     f'{float(r["trim_elevator_deg"])-float(b["trim_elevator_deg"]):+.6g} | {float(r["J_Ck"])-float(b["J_Ck"]):+.6g} |')
    lines += ['', '## 后续 Ma 4／Ma 1.4 Fluent 决策矩阵', '',
        '建议表所有行均为 RECOMMENDATION_ONLY_NOT_RUN。取实际优选闭环工作包络，'
        '已有独立Fluent回代否决静态约束的构型仅作为失配对照，不计入核心解锁验证规模。'
        '每个被选中的 Ma／构型建议至少两攻角×三升降舵的局部矩形，再增加同参考状态 β=+5° 与 δa=+10° 两点；'
        '矩形用于核对单边曲率与攻角—舵偏耦合，横侧向点用于复核稳定导数。'
        '质量站位不改变同一刚性外形的气动载荷，表中对同构型不同站位取工作包络并集，'
        '载荷统一按M00公共参考量保存后再转移至各实际质心；hardware_stations_covered_m列明覆盖站位。'
        '若既有原生样本与拟用状态、参考量完全重合，可在后续制定算例时只读复用；表中规模是未扣除这类复用的最小设计规模。', '',
        '| Ma | 构型 | 优先级 | α工作包络 (°) | δe工作包络 (°) | 设计点数 | 全约束通过 |',
        '|---:|---|---|---|---|---:|---:|']
    for r in recommendations:
        lines.append(f'| {r["Mach"]} | {r["case"]} | {r.get("recommendation_tier", "CORE_PAIRED_VALIDATION")} | [{float(r["alpha_min_deg"]):.5f},{float(r["alpha_max_deg"]):.5f}] | '
            f'[{float(r["delta_e_min_deg"]):.5f},{float(r["delta_e_max_deg"]):.5f}] | {r["minimum_new_cases"]} | {r["all_constraints_pass"]} |')
    for mach in (4., 1.4):
        rows = [r for r in recommendations if float(r['Mach']) == mach]
        targets = [r['case'] for r in rows if r['case'] != 'M00_ref' and int(r.get('minimum_required_cases', r['minimum_new_cases']))>0]
        lines += ['', f'Ma {mach:g}：' + ('除 M00_ref 外，应覆盖预筛选出的目标变构构型 '+ '、'.join(targets) if targets else '当前选择未出现独立变构目标，先验证 M00_ref')
            + f'；核心最小设计规模为 {sum(int(r.get("minimum_required_cases", r["minimum_new_cases"])) for r in rows)} 点，'
            f'包括可选诊断目标时为 {sum(int(r["minimum_new_cases"]) for r in rows)} 点。'
            + ('Ma 1.4 应同步核实跨声速 SM／Cnβ,dynamic，避免仅凭 Ma 4 舵偏改善确定共享质量站位。' if mach == 1.4 else
               '仅补 M00_ref 将无法检验 CBAERO 变构增量的准确性，故有目标变构点时应纳入同硬件对照。')]
    lines += ['', '## 验收、来源保护与结论边界', '',
        f'M00 对 Step 1B 的 180 行静态回归最大差为 {matlab["M00_Step1B_static_max_abs_error"]:.4g}，'
        f'两个历史站位全五 Ma R1 选定结果最大差为 {matlab["M00_Step1B_R1_max_abs_error"]:.4g}。'
        f'来源保护 `{summary["source_protection"]["status"]}`，changed_files={summary["source_protection"]["changed_files"]}；'
        '覆盖全部历史 output 子目录、ModelDesign、既有源码和外部论文文档；内存清单不落盘。', '',
        f'新增 MATLAB 文件 checkcode 告警为 {summary["verification_checks"].get("checkcode_warnings", "待登记")}；'
        f'MATLAB 单测 {summary["verification_checks"].get("matlab_passed", 0)}/{summary["verification_checks"].get("matlab_tests", 0)} 通过，'
        f'Python 单测 {summary["verification_checks"].get("python_passed", 0)}/{summary["verification_checks"].get("python_tests", 0)} 通过。'
        'verification_checks.json 记录自测及三个执行模式；'
        'analysis_summary.json 记录每次及累计外部调用、所有回归误差和图表布局 QA。'
        '静态可行、闭环 R1、局部气动覆盖及独立 CFD 验证是分别登记的状态。'
        '本轮新增 Fluent／CBAERO／Sculptor／Pointwise／Nastran／SSH 调用均为零。', '',
        '结论仅适用于这十个离散构型、给定站位采样、冻结点气动、实际惯量及给定控制预算。'
        '未建模全弹道减速与能量管理、结构弹性／ASE、机构连续运动、模态映射和控制切换；'
        '离散点通过不证明连续域或构型过渡可行。Ma 4 负舵偏外推和 Ma 1.4 已标定失配均须在采用前独立验证。', '']
    (out / 'morph_unpowered_unlock_prescreen_report.md').write_text('\n'.join(lines), encoding='utf-8')


def descriptions(summary):
    (OUTPUT / '任务说明.txt').write_text(
        '最终父级任务：MA37B_Morph_unpowered_unlock_prescreen；只在本目录新增产物。\n'
        f'当前模式：{summary["mode"]}；状态：{summary["status"]}；候选站位：{summary.get("morph_opt_xns_m", "待计算")} m。\n'
        '采用输入：3B十构型×五Ma原生CBAERO及M00 Fluent正负割线；非新建网格，无外部求解。\n'
        '入口：DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py；--run正式MATLAB一次；后处理零MATLAB。\n'
        '配平容差：无量纲<1e-12、完整RHS<1e-8；Steiner<1e-8；守恒q=1<1e-10、往返<1e-12；CARE<1e-7。\n'
        '来源关系：Morph_9pt_Screening的原生模型与ModelDesign原生载荷→单边增量；geometry_9pt_mass_inertia.csv→3A硬件；'
        'Morph_Fluent_Validation模型→M00锚点和四个独立变构标定；Knee MAT→大气；4D MAT→归一化L/D；'
        'Base_unpowered_piecewise_xns_xc_diagnosis→180行静态及M00选定R1只读回归；R1 JSON→舵机、约束、指令。\n'
        '历史来源仅作上述输入依赖及回归，不将旧有推力或全部来源成果视为已复用。其余已有目录本次未参与，保持原状。\n'
        '顺序：内存来源快照→输入核查→只读原生单边提取→MATLAB双轨扫描/标定/控制→Python析因/建议/图表→来源比对。\n'
        '唯一一级子目录results_analysis保存CSV、JSON、完整轨迹、必要运行日志、三图与报告；根部prescreen_request.json保存固定请求。\n'
        '报告：results_analysis/morph_unpowered_unlock_prescreen_report.md；候选不写回x_b_star.json。\n', encoding='utf-8')
    (OUTPUT / 'results_analysis/文件说明.txt').write_text(
        'analysis_summary.json：完成状态、三模式调用、内存来源保护、回归与300DPI图表QA。\n'
        'matlab_prescreen_summary.json：MATLAB版本、扫描/控制规模及数值验收；verification_checks.json：checkcode/单测/三模式验收。\n'
        'anchored_piecewise_10pt_coefficients.csv：两轨×十构型×五Ma×两侧，200行；C1～6_term1～5为完整FRD6×5矩阵；导数每rad。\n'
        'anchoring_checks.json：只读原生单边提取、M00锚定、往返及q=1守恒汇总，无来源哈希台账。\n'
        'calibration_model_inputs.csv：既有Fluent模型的完整矩阵；fluent_anchored_calibration.csv：四变构工况独立标定，误差预测−实算。\n'
        'xns_morph_scan_cases.csv：两轨全部构型/站位/Ma配平、质量、惯量、硬约束及覆盖；m、kg、kg·m²、deg。\n'
        'xns_strategy_envelope.csv：五策略逐Ma选择和五Ma K_A/可行性；xns_feasible_windows.csv：采样窗口和邻近失败括区。\n'
        'model_sensitivity_comparison.csv：单边主轨−中央对照轨及构型选择变化；morph_main_effects.csv：完整2^3八项分解，effect=2b，保留重构误差。\n'
        'btt_r1_search_evaluations.csv：每组合45+20组权重；btt_r1_selected_comparison.csv：默认/优选双通道结果，无推力裕度。\n'
        'trajectory_*.csv：默认/优选×alpha/roll每条7501行，12状态顺序alpha,beta,p,q,r,phi,de,de_dot,da,da_dot,z_alpha,z_phi；rad、rad/s、rad·s。\n'
        'recommended_next_fluent_matrix.csv：未执行建议、实际工作包络、建议节点及最小设计点数，不生成外部任务。\n'
        'fig_morph_xns_window_unlock.png、fig_morph_10pt_ma4_ma1p4_tradeoff.png、fig_morph_btt_r1_verification.png：300DPI英文mathtext图。\n'
        'morph_unpowered_unlock_prescreen_report.md：方法、标定、静态窗口、析因、R1及后续CFD决策和边界。\n'
        'matlab_prescreen.log、matlab_verification.log、python_verification.log、postprocess_execution.log：正式MATLAB、分别计数的自测和只读后处理证据；无外部求解。\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true', help='只读提取并调用一次本地MATLAB正式预筛，生成图表报告')
    modes.add_argument('--postprocess-only', action='store_true', help='只读核验完整计算产物并重建图表报告，缺项报错')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    print('MORPH_PRESCREEN_RAM_SNAPSHOT_START', flush=True)
    before = snapshot(); inputs = validate_inputs()
    out = OUTPUT / 'results_analysis'; out.mkdir(parents=True, exist_ok=True)
    previous = read_json(out / 'analysis_summary.json') if (out / 'analysis_summary.json').is_file() else {}
    mode = 'run' if args.run else 'postprocess-only' if args.postprocess_only else 'dry-run'
    calls = {name: 0 for name in ('MATLAB', 'Sculptor', 'Pointwise', 'Fluent', 'CBAERO', 'MSC_Nastran', 'SSH')}
    summary = dict(status='PREPARED_NOT_RUN', mode=mode, inputs=inputs, output_dir=str(OUTPUT),
                   existing_output_state=dict(core_files_present=sum((out / name).is_file() for name in CORE),
                       core_files_expected=len(CORE), matlab_summary_present=(out / 'matlab_prescreen_summary.json').is_file(),
                       prior_status=previous.get('status', 'NONE')),
                   source_protection={'status': 'PENDING'}, external_calls_this_invocation=calls)
    error = None
    request = dict(project_dir=str(PROJECT), results_dir=str(out), model_csv=str(out / CORE[0]),
                   calibration_model_csv=str(out / 'calibration_model_inputs.csv'), geometry_csv=str(GEOMETRY),
                   step1b_scan_csv=str(STEP1B / 'xns_scan_cases.csv'), step1b_selected_csv=str(STEP1B / 'xc_selected_comparison.csv'))
    try:
        if args.run:
            if previous.get('formal_matlab_calls', 0) >= 1:
                raise RuntimeError('本任务已经正式调用过一次MATLAB；使用--postprocess-only复验现有结果')
            if not MATLAB.is_file():
                raise FileNotFoundError(MATLAB)
            summary['anchoring_checks'] = build_anchors(out)
            write_json(OUTPUT / 'prescreen_request.json', request)
            quote = lambda p: str(p).replace("'", "''")
            command = f"addpath('{quote(PROJECT / 'matlab/rigid6dof')}');run_morph_unpowered_unlock_prescreen('{quote(OUTPUT / 'prescreen_request.json')}');"
            calls['MATLAB'] = 1
            summary.update(status='RUNNING', formal_matlab_calls=previous.get('formal_matlab_calls', 0)+1,
                           execution_checks=previous.get('execution_checks', {}))
            write_json(out / 'analysis_summary.json', summary)
            print('MATLAB_MORPH_PRESCREEN_STARTED', flush=True)
            with (out / 'matlab_prescreen.log').open('wb') as log:
                subprocess.run([str(MATLAB), '-batch', command], cwd=OUTPUT, stdout=log,
                               stderr=subprocess.STDOUT, timeout=14400, check=True)
            derive_results(out)
        elif not args.postprocess_only:
            write_json(OUTPUT / 'prescreen_request.json', request)
        if args.run or args.postprocess_only:
            summary.update(validate_results(out))
            summary['anchoring_checks'] = read_json(out / 'anchoring_checks.json')
            summary['strategy_window_statistics'] = window_statistics(out)
            optimized = [r for r in read_csv(out / CORE[8]) if r['mode']=='optimized']
            pm = [r for r in optimized if abs(float(r['x_ns_m'])-summary['morph_opt_xns_m'])<1e-9 and 'five_Mach_PM' in r['selection_role']]
            summary['morph_opt_PM'] = dict(conditions=len(pm), R1_pass=sum(truth(r['R1_feasible']) for r in pm),
                all_constraints_pass=sum(truth(r['all_feasible']) for r in pm),
                response_elevator_within_secants=sum(truth(r['response_elevator_in_sample_interval']) and not truth(r['negative_secant_extrapolated']) for r in pm),
                cases_by_Mach={r['Mach']:r['case'] for r in pm})
            summary['figure_checks'] = figures(out)
    except Exception as exc:
        summary.update(status='FAILED', failure_reason=f'{type(exc).__name__}: {exc}'); error = exc
    print('MORPH_PRESCREEN_RAM_SNAPSHOT_VERIFY', flush=True)
    after = snapshot(); changed = sum(before.get(p) != after.get(p) for p in before.keys() | after.keys())
    summary['source_protection'] = dict(status='PASSED' if changed == 0 else 'FAILED', changed_files=changed,
        files_before=len(before), files_after=len(after), snapshot_storage='MEMORY_ONLY')
    if changed:
        summary.update(status='FAILED', failure_reason='只读来源保护失败'); error = RuntimeError('只读来源保护失败')
    checks = previous.get('execution_checks', {})
    checks[mode] = {key: summary[key] for key in ('status', 'source_protection', 'external_calls_this_invocation')}
    summary['execution_checks'] = checks
    summary['formal_matlab_calls'] = previous.get('formal_matlab_calls', 0) + calls['MATLAB']
    summary['external_calls_completed_modes'] = {key: sum(v['external_calls_this_invocation'][key] for v in checks.values()) for key in calls}
    verification_file = out / 'verification_checks.json'
    verification = read_json(verification_file) if verification_file.is_file() else {}
    verification.update(execution_checks=checks, formal_matlab_calls=summary['formal_matlab_calls'])
    write_json(verification_file, verification); summary['verification_checks'] = verification
    write_json(out / 'analysis_summary.json', summary); descriptions(summary)
    if error is None and (args.run or args.postprocess_only):
        report(out, summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if error:
        raise error
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as failure:
        print(f'FAILED: {failure}', file=sys.stderr)
        raise SystemExit(1) from failure
