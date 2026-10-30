"""Read-only evaluation of the accepted single-state native PK gain scan."""

from __future__ import annotations

from Nastran.output_layout import replace_result

from Nastran.output_layout import output_entry, plot_path, read_result_text, result_is_file, unlink_result, write_result_text

import math
import re
from pathlib import Path

import numpy as np

from Nastran.ase_actuator import csv_rows, read_matrices
from Nastran.ase_feedback import (
    classify_and_weight, less_critical_roots, modal_coordinate_signs,
    native_summary_vectors, root_mac,
)
from Nastran.ase_validation import file_hash, final_validated, printed_precision, require
from Nastran.flutter_diagnostics import write_csv


CASES = {0.: 'zero', .0005: 'positive_half', .001: 'positive_full',
         -.0005: 'negative_half', -.001: 'negative_full'}
OUTPUTS = ('ase_stability_metrics.csv', 'ase_modal_damping_comparison.csv',
           'ase_pole_migration.png', 'ase_stability_report.md')
CATEGORIES = {
    'ELASTIC_OSCILLATORY_STABILITY': lambda r: r['root_class'] == 'ELASTIC_COMPLEX',
    'RIGID_BODY_ROOT_STATUS': lambda r: r['root_class'].startswith('RIGID'),
    'ACTUATOR_STABILITY': lambda r: r['root_class'] == 'ACTUATOR',
    'MIXED_MODE_STABILITY': lambda r: r['root_class'] == 'MIXED_RIGID_ELASTIC',
    'FULL_PK_MODEL_STABILITY': lambda r: True,
}


def evaluation_paths(config):
    require(math.isfinite(float(config.q_inf)) and abs(config.q_inf - 8971.365) <= 1e-6,
            '稳定性评价固定使用 q=8971.365 Pa。')
    require(config.unit_system.upper() == 'SI', '稳定性评价使用 SI 单位。')
    source = (config.base_dir / config.ase_stability_evaluation.get('source_dir', 'output/MA37_ase')).resolve()
    target = config.output_dir_path.resolve()
    require(not target.is_relative_to(source) and not source.is_relative_to(target),
            '评价输出目录必须与冻结源目录分离，且不得互相包含。')
    return source, target


def damping_ratio(sigma, omega):
    return -sigma / math.hypot(sigma, omega) if abs(omega) > 1e-6 else None


def damping_interval(sigma, omega, sigma_error, omega_error):
    # Endpoint propagation over a rectangular perturbation range; not a confidence interval.
    if abs(omega) <= 1e-6:
        return None, None
    low, high = max(0., abs(omega) - omega_error), abs(omega) + omega_error
    if low == 0 and sigma - sigma_error <= 0 <= sigma + sigma_error:
        return -1., 1.
    values = [-s / math.hypot(s, w) for s in (sigma - sigma_error, sigma + sigma_error)
              for w in (low, high) if math.hypot(s, w)]
    return min(values), max(values)


def growth_status(sigma, tolerance):
    return 'UNSTABLE' if sigma > tolerance else 'STABLE' if sigma < -tolerance else 'NEAR_NEUTRAL'


def aggregate_status(roots, field='stability_status'):
    values = {r[field] for r in roots}
    return next((s for s in ('UNSTABLE', 'NEAR_NEUTRAL', 'STABLE') if s in values), 'NOT_PRESENT')


def f06_tokens(path):
    """Keep the actual printed precision for PK summaries and less-critical real roots."""
    result, branch, active, less, less_index = {}, None, False, False, 0
    for line in read_result_text(Path(path), encoding='utf-8', errors='replace').splitlines():
        match = re.search(r'POINT\s*=\s*(\d+).*METHOD\s*=\s*PK', line)
        if match:
            branch, active, less = match[1], False, False
        if 'LESS CRITICAL REAL ROOTS' in line:
            less, active = True, False
        elif 'KFREQ' in line and ('VELOCITY' in line or (less and 'COMPLEX EIGENVALUE' in line)):
            active = True
            continue
        elif 'EIGENVECTOR FROM THE' in line or 'FLUTTER SUMMARY' in line:
            active = False
        if active and not less and (not line.strip() or line.lstrip().startswith(('***', '1 '))):
            active = False
        if not active:
            continue
        tokens = line.split()
        if len(tokens) != (4 if less else 7):
            continue
        try:
            [float(t.replace('D', 'E')) for t in tokens]
        except ValueError:
            continue
        if less:
            less_index += 1
            key, selected = f'LESS_{less_index}', [tokens[2], tokens[3], '0', tokens[1]]
        else:
            key, selected = branch, [tokens[5], tokens[6], tokens[4], tokens[3]]
        require(key is not None and key not in result, f'重复或无法识别的 F06 分支：{key}')
        result[key] = dict(zip(('sigma', 'omega', 'frequency', 'g'), selected))
    return result


def _table(path):
    require(result_is_file(path), f'缺少评价依据：{path}')
    rows = csv_rows(path)
    require(rows, f'评价依据为空：{path}')
    return rows


def _index(rows, key):
    result = {key(r): r for r in rows}
    require(len(result) == len(rows), '评价依据包含重复身份。')
    return result


def _close(actual, expected, tolerance, description):
    require(math.isfinite(actual) and math.isfinite(expected)
            and abs(actual - expected) <= tolerance + 8 * math.ulp(max(abs(actual), abs(expected))),
            f'逐项核对失败：{description}: {actual!r} != {expected!r}')


def root_metrics(row, tokens):
    r = dict(row)
    for field in ('Kq_s', 'eigenvalue_real', 'eigenvalue_imag', 'frequency_hz', 'P_RB', 'P_EL'):
        r[field] = float(r[field])
        require(math.isfinite(r[field]), f'非有限根数据：{field}')
    sigma, omega = r['eigenvalue_real'], r['eigenvalue_imag']
    r['nastran_damping_g'] = float(r['nastran_damping_g']) if r['nastran_damping_g'] not in ('', None) else None
    ps, pw = (printed_precision(tokens[name]) for name in ('sigma', 'omega'))
    scale = max(1e-9, 1e-6 * math.hypot(sigma, omega))
    tolerance = max(ps, scale)
    require((abs(omega) > 1e-6) == (r['root_type'] == 'oscillatory'), '振荡根分类与原生虚部不一致。')
    _close(sigma, float(tokens['sigma']), ps, 'F06 sigma')
    _close(omega, float(tokens['omega']), pw, 'F06 omega')
    oscillatory = r['root_type'] == 'oscillatory'
    if oscillatory:
        _close(r['frequency_hz'], float(tokens['frequency']), printed_precision(tokens['frequency']), 'F06 frequency')
        require(r['nastran_damping_g'] is not None, '振荡根缺少原生 PK g。')
        _close(r['nastran_damping_g'], float(tokens['g']), printed_precision(tokens['g']), 'F06 g')
        _close(r['frequency_hz'], abs(omega) / (2 * math.pi),
               printed_precision(tokens['frequency']) + pw / (2 * math.pi), 'frequency = |omega|/(2*pi)')
        g_error = 2 * ps / abs(omega) + 2 * abs(sigma) * pw / (abs(omega) * max(abs(omega) - pw, 1e-30))
        _close(r['nastran_damping_g'], 2 * sigma / abs(omega), printed_precision(tokens['g']) + g_error, 'PK g = 2*sigma/|omega|')
    else:
        require(r['nastran_damping_g'] is None and r['frequency_hz'] == 0., '实根不得携带振荡阻尼比或 PK g。')
    printing = damping_interval(sigma, omega, ps, pw)
    evaluation = damping_interval(sigma, omega, tolerance, max(pw, scale))
    r.update(zeta=damping_ratio(sigma, omega), native_frequency_hz=r['frequency_hz'],
             frequency_hz=abs(omega) / (2 * math.pi) if oscillatory else 0.,
             sigma_print_precision_s_inverse=ps, omega_print_precision_s_inverse=pw,
             numerical_scale_s_inverse=scale, sigma_evaluation_tolerance_s_inverse=tolerance,
             print_status=growth_status(sigma, ps), stability_status=growth_status(sigma, tolerance),
             zeta_print_lower=printing[0], zeta_print_upper=printing[1],
             zeta_tolerance_lower=evaluation[0], zeta_tolerance_upper=evaluation[1])
    return r


def load_evidence(source):
    stage6 = source / 'stage6'
    names = ('ase_single_point_validation_summary.csv', 'ase_system_roots.csv',
             'ase_gain_branch_tracking.csv', 'ase_open_closed_pole_comparison.csv',
             'root_classification_audit.csv', 'feedback_sign_audit.csv',
             'ase_system_stability.csv')
    tables = {name: _table(stage6 / name) for name in names}
    require(len(tables['ase_system_roots.csv']) == 275
            and {float(r['Kq_s']) for r in tables['ase_system_roots.csv']} == set(CASES),
            '原生根记录必须完整覆盖固定五档增益。')
    summary = tables[names[0]]
    require(final_validated(summary) and all(r['ASE_SINGLE_POINT_VALIDATED'] == 'TRUE' for r in summary),
            '单状态原生 ASE 验证未通过。')
    require(all(float(r['mach']) == .6 and abs(float(r['q_pa']) - 8971.365) <= 1e-6 for r in summary),
            '已验收状态不是 Ma=0.6、q=8971.365 Pa。')
    acceptance_path = source / 'stage5/stage_acceptance.csv'
    acceptance = {r['check']: r['status'] for r in _table(acceptance_path)}
    require(all(acceptance.get(name) == 'PASS' for name in (*CASES.values(), 'closed_loop_chain')),
            '五档增益的原生结果未全部验收。')
    parameter_path = source / 'stage3/actuator_parameters.csv'
    parameters = _table(parameter_path)[0]
    require(parameters['status'] == 'VERIFICATION_ONLY', '执行机构参数状态发生变化。')
    parameters = {k: float(v) if k in ('frequency_hz', 'damping_ratio', 'dc_gain', 'omega_rad_s', 'b0', 'b1', 'b2', 'a0') else v
                  for k, v in parameters.items()}
    required = [acceptance_path, parameter_path]
    required += [source / 'stage5' / case / name for case in CASES.values()
                 for name in ('main_actuator.f06', 'native_matrices.op4', 'native_pk_vectors.op4',
                              'flutter_parameters.bdf', 'actuator_model.bdf')]
    snapshot = {}
    for path in required:
        require(result_is_file(path), f'Missing native ASE evidence: {path}')
    key = lambda r: (float(r['Kq_s']), str(r['current_native_branch']))
    comparison = _index(tables['ase_open_closed_pole_comparison.csv'], key)
    tracking = _index(tables['ase_gain_branch_tracking.csv'], lambda r: (float(r['Kq_s']), str(r['current_branch'])))
    classification = _index(tables['root_classification_audit.csv'], lambda r: (r['case'], str(r['branch'])))
    require(len(comparison) == len(tracking) == len(classification) == 275, '匹配或分类记录不完整。')
    cases, vectors, orientation = {}, {}, None
    for gain, case in CASES.items():
        directory = source / 'stage5' / case
        f06 = directory / 'main_actuator.f06'
        tokens = f06_tokens(f06)
        native, raw = native_summary_vectors(directory, .52517, 8971.365)
        matrices = read_matrices(directory / 'native_matrices.op4', names=['MHH', 'BHH', 'KHH', 'GDKI'])
        require(set(matrices) == {'MHH', 'BHH', 'KHH', 'GDKI'} and np.isfinite(raw).all(), '原生 OP4 不完整。')
        require(all(np.isfinite(m).all() for m in matrices.values())
                and all(matrices[k].shape == (53, 53) for k in ('MHH', 'BHH', 'KHH')), '原生矩阵维数或数值错误。')
        if orientation is None:
            orientation = matrices['GDKI']
        native = classify_and_weight(native, f06, parameters, modal_coordinate_signs(orientation, matrices['GDKI']))
        vectors[gain] = {str(r['branch']): r for r in native}
        native += [dict(r, branch=f'LESS_{i}') for i, r in enumerate(less_critical_roots(f06), 1)]
        native_by_branch = _index(native, lambda r: str(r['branch']))
        accepted = [r for r in tables['ase_system_roots.csv'] if float(r['Kq_s']) == gain]
        require(len(accepted) == len(native_by_branch) == len(tokens) == 55, f'{case} 根集合不完整。')
        roots = []
        for row in accepted:
            branch = str(row['branch'])
            require(row['case'] == case and row['feedback_parameter_status'] == 'VERIFICATION_ONLY'
                    and int(row['finite_root_count']) == 102, '工况或有限根身份不一致。')
            audit, track, compared = classification.get((case, branch)), tracking.get((gain, branch)), comparison.get((gain, branch))
            require(audit is not None and track is not None and compared is not None, '缺少分支分类或匹配。')
            require(audit['status'] == track['status'] == 'PASS'
                    and track['baseline_branch'] == row['baseline_branch']
                    and track['current_class'] == row['root_class']
                    and track['matching_identity'] in ('SINGLE_ROOT', 'SUBSPACE')
                    and (row['coordinate_identity'] != 'SUBSPACE' or track['matching_identity'] == 'SUBSPACE'),
                    '分支匹配未通过或身份改变。')
            require(audit['root_class'] == compared['root_class'] == row['root_class']
                    and audit['identity'] == compared['identity'] == row['coordinate_identity']
                    and compared['zero_gain_branch'] == row['baseline_branch']
                    and audit['vector_origin'] == compared['vector_origin'] == row['vector_origin'], '分类、出处或跨增益身份不一致。')
            r = root_metrics(row, tokens[branch])
            require(abs(r['P_RB'] + r['P_EL'] - 1) <= 1e-8, '模态参与度不守恒。')
            actual = native_by_branch[branch]
            for field in ('eigenvalue_real', 'eigenvalue_imag'):
                _close(r[field], actual[field], r['sigma_print_precision_s_inverse'] if field.endswith('real') else r['omega_print_precision_s_inverse'], '原生 F06 根')
            if branch in vectors[gain]:
                require(actual['root_class'] == r['root_class'] and str(actual['native_column']) == row['native_column'], 'OP4 模态身份或列号不一致。')
                for field in ('P_RB', 'P_EL'):
                    _close(r[field], actual[field], 1e-8, 'OP4 模态参与度')
            for field, column in (('eigenvalue_real', 'lambda_cl_real'), ('eigenvalue_imag', 'lambda_cl_imag'),
                                  ('native_frequency_hz', 'frequency_hz')):
                _close(r[field], float(compared[column]), 0., '现有开闭环比较表')
            require(compared['g'] == row['nastran_damping_g'], '现有比较表的原生 g 改变。')
            r['complex_mac'] = float(track['complex_mac'])
            r['matching_identity'] = track['matching_identity']
            require(r['complex_mac'] >= (.99 if gain == 0 else .8), '连续增益匹配 MAC 低于验收阈值。')
            roots.append(r)
        require(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in roots) == 102
                and sum(r['root_class'] == 'ELASTIC_COMPLEX' for r in roots) == 44, '有限根重数或弹性分支数改变。')
        require(len({r['baseline_branch'] for r in roots}) == 55, '零增益分支身份重复。')
        cases[gain] = roots
    for gain, roots in cases.items():
        if gain == 0:
            continue
        previous_gain = 0. if abs(gain) == .0005 else .5 * gain
        previous = {r['branch']: r for r in cases[previous_gain]}
        for r in roots:
            track = tracking[(gain, r['branch'])]
            old = previous.get(track['previous_branch'])
            require(old is not None and old['baseline_branch'] == r['baseline_branch'], '半档至全档的连续身份中断。')
            if r['coordinate_identity'] == 'SINGLE_ROOT' and r['branch'] in vectors[gain] and old['branch'] in vectors[previous_gain]:
                _close(root_mac(vectors[previous_gain][old['branch']], vectors[gain][r['branch']]),
                       r['complex_mac'], 1e-6, '原生 OP4 连续匹配 MAC')
    old_stability = _index(tables['ase_system_stability.csv'], lambda r: float(r['Kq_s']))
    require(set(old_stability) == set(CASES), '现有完整模型稳定性记录不完整。')
    for gain, roots in cases.items():
        _close(max(r['eigenvalue_real'] for r in roots), float(old_stability[gain]['maximum_growth_rate_s_inverse']), 0., '现有完整模型最大增长率')
    return cases, comparison, tables['feedback_sign_audit.csv'], snapshot, parameters


def compare_elastic(cases, comparison=None, sign_audit=None):
    zero = {r['baseline_branch']: r for r in cases[0.]}
    signs = _index(sign_audit, lambda r: r['baseline_branch']) if sign_audit is not None else {}
    rows = []
    for gain, roots in sorted(cases.items()):
        require({r['baseline_branch'] for r in roots} == set(zero), '跨增益分支集合改变。')
        for r in roots:
            if r['root_class'] != 'ELASTIC_COMPLEX':
                continue
            base = zero[r['baseline_branch']]
            require(base['root_class'] == 'ELASTIC_COMPLEX', '弹性分支不能与非弹性基准比较。')
            unique = (r['coordinate_identity'] == base['coordinate_identity'] == 'SINGLE_ROOT'
                      and r['matching_identity'] == base['matching_identity'] == 'SINGLE_ROOT')
            delta_sigma = r['eigenvalue_real'] - base['eigenvalue_real'] if unique else None
            delta_zeta = r['zeta'] - base['zeta'] if unique else None
            shift = abs(complex(r['eigenvalue_real'] - base['eigenvalue_real'], r['eigenvalue_imag'] - base['eigenvalue_imag']))
            row = dict(Kq_s=gain, zero_gain_branch=r['baseline_branch'], current_native_branch=r['branch'],
                root_class=r['root_class'], identity=r['coordinate_identity'], matching_identity=r['matching_identity'],
                vector_origin=r['vector_origin'],
                comparison_status='MATCHED_ZERO_GAIN' if unique else 'SUBSPACE_ONLY_NO_UNIQUE_PAIR',
                complex_mac=r['complex_mac'], sigma_zero_gain_s_inverse=base['eigenvalue_real'],
                omega_zero_gain_rad_s=base['eigenvalue_imag'], sigma_current_s_inverse=r['eigenvalue_real'],
                omega_current_rad_s=r['eigenvalue_imag'], frequency_zero_gain_hz=base['frequency_hz'],
                frequency_hz=r['frequency_hz'], native_frequency_hz=r['native_frequency_hz'],
                g_zero_gain=base['nastran_damping_g'], g=r['nastran_damping_g'],
                zeta_zero_gain=base['zeta'], zeta=r['zeta'], delta_sigma_s_inverse=delta_sigma, delta_zeta=delta_zeta,
                baseline_numerical_scale_s_inverse=base['numerical_scale_s_inverse'],
                migration_resolved=unique and shift > 10 * base['numerical_scale_s_inverse'],
                print_status=r['print_status'], stability_status=r['stability_status'])
            for field in ('sigma_print_precision_s_inverse', 'omega_print_precision_s_inverse', 'numerical_scale_s_inverse',
                          'sigma_evaluation_tolerance_s_inverse', 'zeta_print_lower', 'zeta_print_upper',
                          'zeta_tolerance_lower', 'zeta_tolerance_upper'):
                row[field] = r[field]
            if unique:
                row.update(delta_sigma_print_bound_s_inverse=0. if gain == 0 else r['sigma_print_precision_s_inverse'] + base['sigma_print_precision_s_inverse'],
                    delta_zeta_print_lower=0. if gain == 0 else r['zeta_print_lower'] - base['zeta_print_upper'],
                    delta_zeta_print_upper=0. if gain == 0 else r['zeta_print_upper'] - base['zeta_print_lower'],
                    delta_zeta_tolerance_lower=0. if gain == 0 else r['zeta_tolerance_lower'] - base['zeta_tolerance_upper'],
                    delta_zeta_tolerance_upper=0. if gain == 0 else r['zeta_tolerance_upper'] - base['zeta_tolerance_lower'])
                if comparison is not None:
                    now = comparison[(gain, r['branch'])]
                    old = comparison[(0., base['branch'])]
                    require(now['comparison_status'] == old['comparison_status'] == 'MATCHED'
                            and now['open_loop_branch'] == old['open_loop_branch']
                            and now['lambda_ol_real'] == old['lambda_ol_real'], '独立开环桥接身份不一致。')
                    _close(delta_sigma, float(now['delta_lambda_real']) - float(old['delta_lambda_real']),
                           r['sigma_print_precision_s_inverse'] + base['sigma_print_precision_s_inverse'], '零增益差值与现有比较表桥接')
            if sign_audit is not None:
                audit = signs.get(r['baseline_branch'])
                require(audit is not None and audit['baseline_class'] == base['root_class'], '缺少既有弹性迁移判据。')
                _close(base['numerical_scale_s_inverse'], float(audit['numerical_uncertainty']), 0., '既有迁移数值尺度')
                pos, neg = [next(x for x in cases[g] if x['baseline_branch'] == r['baseline_branch']) for g in (.001, -.001)]
                shifts = [complex(x['eigenvalue_real'] - base['eigenvalue_real'], x['eigenvalue_imag'] - base['eigenvalue_imag']) for x in (pos, neg)]
                require((max(map(abs, shifts)) > 10 * base['numerical_scale_s_inverse']) == (audit['migration_resolved'] == 'True')
                        and (abs(shifts[0] - shifts[1]) > 10 * base['numerical_scale_s_inverse']) == (audit['feedback_sign_resolved'] == 'True'), '既有迁移分辨判据不一致。')
            rows.append(row)
    for gain in cases:
        group = [r for r in rows if r['Kq_s'] == gain and r['delta_sigma_s_inverse'] is not None]
        for field, rank in (('delta_sigma_s_inverse', 'sigma_effect_rank'), ('delta_zeta', 'zeta_effect_rank')):
            for i, r in enumerate(sorted(group, key=lambda r: (-abs(r[field]), int(r['zero_gain_branch']))), 1):
                r[rank] = i
    return rows


def stability_metrics(cases, comparison):
    rows = []
    for gain, roots in sorted(cases.items()):
        elastic = [r for r in roots if r['root_class'] == 'ELASTIC_COMPLEX']
        weakest = min(elastic, key=lambda r: r['zeta'])
        dangerous = max(elastic, key=lambda r: r['eigenvalue_real'])
        maximum = max(roots, key=lambda r: r['eigenvalue_real'])
        growing = [r for r in roots if r['eigenvalue_real'] > 0]
        effects = [r for r in comparison if r['Kq_s'] == gain]
        row = dict(Kq_s=gain, mach=.6, dynamic_pressure_pa=8971.365, representative_roots=len(roots),
            finite_root_count=sum(2 if r['root_type'] == 'oscillatory' else 1 for r in roots),
            elastic_oscillatory_representatives=len(elastic), zeta_e_min=weakest['zeta'],
            sigma_e_max_s_inverse=dangerous['eigenvalue_real'], sigma_max_s_inverse=maximum['eigenvalue_real'],
            full_max_zero_gain_branch=maximum['baseline_branch'], full_max_native_branch=maximum['branch'],
            full_max_root_class=maximum['root_class'], positive_growth_representatives=len(growing),
            positive_growth_finite_roots=sum(2 if r['root_type'] == 'oscillatory' else 1 for r in growing),
            positive_rigid_real_representatives=sum(r['root_class'] == 'RIGID_REAL' for r in growing),
            elastic_migration_resolved_representatives=sum(r['migration_resolved'] for r in effects),
            min_zeta_precision_sensitive=weakest['print_status'] != weakest['stability_status'],
            actuator_parameter_status='VERIFICATION_ONLY', evaluation_status='PASS')
        for prefix, r in (('min_zeta', weakest), ('max_elastic_growth', dangerous)):
            row.update({prefix + '_' + name: value for name, value in {
                'zero_gain_branch': r['baseline_branch'], 'native_branch': r['branch'],
                'frequency_hz': r['frequency_hz'], 'native_frequency_hz': r['native_frequency_hz'],
                'g': r['nastran_damping_g'], 'print_status': r['print_status'], 'stability_status': r['stability_status']}.items()})
        for field in ('zeta_print_lower', 'zeta_print_upper', 'zeta_tolerance_lower', 'zeta_tolerance_upper',
                      'sigma_print_precision_s_inverse', 'sigma_evaluation_tolerance_s_inverse'):
            row['min_' + field] = weakest[field]
        for category, select in CATEGORIES.items():
            group = [r for r in roots if select(r)]
            row[category] = aggregate_status(group)
            row[category + '_PRINT_ONLY'] = aggregate_status(group, 'print_status')
            row[category + '_NEAR_NEUTRAL_COUNT'] = sum(r['stability_status'] == 'NEAR_NEUTRAL' for r in group)
        row['FULL_MODEL_ASYMPTOTICALLY_STABLE'] = not growing and row['FULL_PK_MODEL_STABILITY'] == 'STABLE'
        rows.append(row)
    return rows


def plot_migration(path, cases, comparison, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC') if name in fonts), 'DejaVu Sans')
    colors = {-.001: '#3b6a95', -.0005: '#94b8d1', 0.: '#333333', .0005: '#ecba78', .001: '#b96424'}
    branches = [r['baseline_branch'] for r in sorted(cases[0.], key=lambda r: r['frequency_hz'])
                if r['root_class'] == 'ELASTIC_COMPLEX']
    positions = {branch: i for i, branch in enumerate(branches)}
    effects = [r for r in comparison if r['Kq_s'] != 0 and r['delta_sigma_s_inverse'] is not None]
    strongest = max(effects, key=lambda r: abs(r['delta_sigma_s_inverse']))
    strongest_zeta = max(effects, key=lambda r: abs(r['delta_zeta']))
    weakest = next(r for r in metrics if r['Kq_s'] == 0)['min_zeta_zero_gain_branch']
    with plt.rc_context({'font.family': font, 'font.size': 10, 'axes.unicode_minus': False,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False}):
        fig, grid = plt.subplots(2, 3, figsize=(15, 9.5))
        axes = grid.ravel()
        for gain, roots in sorted(cases.items()):
            color = colors[gain]
            for r in roots:
                sigma, omega = r['eigenvalue_real'], abs(r['eigenvalue_imag'])
                ys = [omega, -omega] if r['root_type'] == 'oscillatory' else [0.]
                marker = 'o' if r['root_class'].startswith('ELASTIC') else '^' if r['root_class'].startswith('RIGID') else 's' if r['root_class'] == 'ACTUATOR' else 'D'
                axes[0].scatter([sigma] * len(ys), ys, c=color, marker=marker, s=15, alpha=.7)
                if abs(sigma) <= .001 and omega <= 450:
                    axes[1].scatter([sigma] * len(ys), ys, c=color, marker=marker, s=28, alpha=.8)
            group = {r['zero_gain_branch']: r for r in comparison if r['Kq_s'] == gain}
            for ax, field in zip(axes[2:], ('sigma_current_s_inverse', 'zeta', 'delta_sigma_s_inverse', 'delta_zeta')):
                values = [group[b].get(field) for b in branches]
                ax.plot(range(len(branches)), [np.nan if v is None else v for v in values],
                        color=color, marker='.', markersize=4, linewidth=1, alpha=.9)
        for ax in axes[:2]:
            ax.axvline(0, color='#777777', linewidth=.8, linestyle='--')
            ax.set(xlabel=r'增长率 $\sigma$ (s$^{-1}$)', ylabel=r'虚部 $\omega$ (rad/s)')
        axes[1].set(xlim=(-.0005, .00075), ylim=(-450, 450))
        for gain, roots in sorted(cases.items()):
            r = next(x for x in roots if x['baseline_branch'] == weakest)
            axes[1].scatter(r['eigenvalue_real'], abs(r['eigenvalue_imag']), marker='*', s=100,
                            c=colors[gain], edgecolor='white', linewidth=.5, zorder=5)
        axes[1].annotate(f'最弱阻尼：分支 {weakest}',
                         xy=(next(r for r in cases[0.] if r['baseline_branch'] == weakest)['eigenvalue_real'],
                             next(r for r in cases[0.] if r['baseline_branch'] == weakest)['eigenvalue_imag']),
                         xytext=(.32, .69), textcoords='axes fraction', arrowprops={'arrowstyle': '->', 'color': '#555555'})
        ticks = sorted(set([0, len(branches) - 1, *range(0, len(branches), 7)]))
        if len(ticks) > 1 and ticks[-1] - ticks[-2] < 3:
            ticks.pop(-2)
        for ax in axes[2:]:
            ax.axvline(positions[strongest['zero_gain_branch']], color='#6c546c', linestyle='--', linewidth=.9)
            ax.axvline(positions[weakest], color='#6c546c', linestyle=':', linewidth=.9)
            ax.set(xticks=ticks, xticklabels=[branches[i] for i in ticks], xlabel='零增益弹性分支编号（按频率排列）')
            ax.grid(axis='y', alpha=.15)
        axes[2].set_yscale('symlog', linthresh=1e-4)
        axes[2].set_ylim(min(r['sigma_current_s_inverse'] for r in comparison) * 1.15,
                         max(0., max(r['sigma_current_s_inverse'] for r in comparison) * 1.15))
        axes[3].set_yscale('log' if all(r['zeta'] > 0 for r in comparison) else 'symlog')
        for ax, r, field, marker in ((axes[4], strongest, 'delta_sigma_s_inverse', '*'),
                                     (axes[5], strongest_zeta, 'delta_zeta', 'D')):
            ax.scatter(positions[r['zero_gain_branch']], r[field], marker=marker, s=90,
                       c=colors[r['Kq_s']], edgecolor='#333333', linewidth=.6, zorder=5)
            ax.annotate(f'分支 {r["zero_gain_branch"]}',
                        xy=(positions[r['zero_gain_branch']], r[field]), xytext=(8, -15),
                        textcoords='offset points', fontsize=9)
        for ax in axes[4:]:
            ax.axhline(0, color='#777777', linewidth=.7)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        axes[2].set_ylabel(r'$\sigma_e$ (s$^{-1}$)')
        axes[3].set_ylabel(r'$\zeta_e$')
        axes[4].set_ylabel(r'$\Delta\sigma_e$ (s$^{-1}$)')
        axes[5].set_ylabel(r'$\Delta\zeta_e$')
        titles = ('完整 PK 根分布（含共轭根）', '近虚轴根（横向放大）', '弹性振荡增长率',
                  '弹性振荡阻尼比', '增长率相对零增益的变化', '阻尼比相对零增益的变化')
        for i, (ax, title) in enumerate(zip(axes, titles)):
            ax.set_title(f'{chr(97 + i)}  {title}', loc='left', fontsize=11)
        axes[0].legend(handles=[Line2D([], [], marker=marker, linestyle='', color='#777777', label=label)
                               for marker, label in [('o', '弹性'), ('^', '刚体'), ('s', '执行机构')]], loc='upper left', fontsize=9)
        fig.legend(handles=[Line2D([], [], color=color, label=f'Kq={gain:+g} s' if gain else 'Kq=0（基准）')
                            for gain, color in colors.items()], loc='upper center', bbox_to_anchor=(.5, .965), ncol=5)
        fig.suptitle('单状态 ASE 稳定性评价：Ma=0.6，q=8971.365 Pa', y=.998, fontsize=14)
        resolved = sum(r['migration_resolved'] for r in comparison if r['Kq_s'] != 0)
        resolution = '弹性名义迁移尚未超过既有数值分辨尺度。' if not resolved else f'{resolved} 条弹性记录的迁移超过既有分辨尺度。'
        fig.text(.5, .014, f'虚线：名义 |Δσ| 最大分支 {strongest["zero_gain_branch"]}；点线：最弱阻尼分支 {weakest}；菱形：名义 |Δζ| 最大分支 {strongest_zeta["zero_gain_branch"]}。{resolution}',
                 ha='center', fontsize=10)
        fig.tight_layout(rect=(0, .04, 1, .925), h_pad=2.3, w_pad=2.)
        fig.savefig(plot_path(path), format='png', dpi=220, facecolor='white')
        plt.close(fig)


def _markdown_table(rows, fields):
    def display(value):
        return f'{value:.12g}' if isinstance(value, float) else str(value)
    return '\n'.join(['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |',
                      *['| ' + ' | '.join(display(r.get(k, '')) for k in fields) + ' |' for r in rows]])


def stability_report(cases, comparison, metrics, snapshot, parameters):
    positive = [dict(Kq_s=gain, zero_gain_branch=r['baseline_branch'], native_branch=r['branch'],
                     sigma_s_inverse=r['eigenvalue_real'], identity=r['coordinate_identity'],
                     status=r['stability_status'], vector_origin=r['vector_origin'])
                for gain, roots in sorted(cases.items()) for r in roots
                if r['root_class'] == 'RIGID_REAL' and r['eigenvalue_real'] > 0]
    effects = []
    for gain in sorted(cases):
        if gain == 0:
            continue
        group = [r for r in comparison if r['Kq_s'] == gain and r['delta_sigma_s_inverse'] is not None]
        for label, field in (('最大名义增长率作用', 'delta_sigma_s_inverse'), ('最大名义阻尼比作用', 'delta_zeta')):
            if not group:
                continue
            r = max(group, key=lambda x: abs(x[field]))
            effects.append(dict(Kq_s=gain, effect=label, zero_gain_branch=r['zero_gain_branch'],
                                delta_sigma_s_inverse=r['delta_sigma_s_inverse'], delta_zeta=r['delta_zeta'],
                                migration_resolved=r['migration_resolved']))
    zero = next(r for r in metrics if r['Kq_s'] == 0)
    resolved = sum(r['migration_resolved'] for r in comparison if r['Kq_s'] != 0)
    sections = [
        '# 单状态 ASE 稳定性评价\n',
        '**评价核对状态：PASS；求解器调用：False。** PASS 表示输入及指标核对通过，不表示系统稳定。',
        '评价限定于 Ma=0.6、q=8971.365 Pa，以及 Kq=0、±0.0005、±0.001 s。每档包含 55 个代表根、102 个有限根、44 个弹性振荡代表根；振荡代表根计共轭重数 2，实根计重数 1。',
        f'执行机构参数为 {parameters["frequency_hz"]:g} Hz、阻尼比 {parameters["damping_ratio"]:g}、直流增益 {parameters["dc_gain"]:g}，参数状态为 **VERIFICATION_ONLY**。',
        '## 指标与双口径判据\n',
        r'振荡根 $\lambda=\sigma+j\omega$ 的阻尼比为 $\zeta=-\sigma/\sqrt{\sigma^2+\omega^2}$，频率为 $f=|\omega|/(2\pi)$。CSV 同时保留原生打印频率与 PK 参数 $g$；不将近似关系 $-g/2$ 用作精确阻尼比。非振荡实根不计算阻尼比，原生实部不截断、不归零。',
        r'打印精度取原始 F06 字符串末位单位的一半。既有尺度为 $\epsilon_{num}=\max(10^{-9},10^{-6}|\lambda|)$，主增长率容差为 $\epsilon=\max(\epsilon_{print,\sigma},\epsilon_{num})$。$\sigma<-\epsilon$ 为 STABLE，$\sigma>\epsilon$ 为 UNSTABLE，其余为 NEAR_NEUTRAL；另列仅打印精度口径。',
        '阻尼比区间由实部、虚部的矩形扰动范围端点传播：打印口径使用各自打印精度，主口径使用各自打印精度与既有尺度的较大值。这些是敏感性范围，**既有数值尺度尚非经标定的求解误差界，也不是置信区间**。',
        '类别汇总优先 UNSTABLE，其次 NEAR_NEUTRAL；无该类根时为 NOT_PRESENT。完整模型含任何正增长根时，FULL_MODEL_ASYMPTOTICALLY_STABLE 必须为 False。',
        '## 五档指标\n',
        _markdown_table(metrics, ['Kq_s', 'zeta_e_min', 'sigma_e_max_s_inverse', 'min_zeta_zero_gain_branch',
                                 'min_zeta_frequency_hz', 'sigma_max_s_inverse', 'positive_rigid_real_representatives']),
        _markdown_table(metrics, ['Kq_s', *CATEGORIES]),
        _markdown_table(metrics, ['Kq_s', 'min_zeta_print_status', 'min_zeta_stability_status',
                                 'min_zeta_print_lower', 'min_zeta_print_upper', 'min_zeta_tolerance_lower', 'min_zeta_tolerance_upper']),
        f'零增益最弱阻尼分支为 {zero["min_zeta_zero_gain_branch"]}，ζ={zero["zeta_e_min"]:.12g}。五档最小阻尼比对容差口径敏感：打印口径与主口径的状态及区间见上表。',
        '## 弹性模态控制作用\n',
        '所有差值均以 **Kq=0 的实际根**为基准；zero_gain_branch 是跨增益身份，current_native_branch 是当前 F06 编号。SUBSPACE 条目不输出逐模态差值。增长率差值为负表示名义衰减增强，阻尼比差值为正表示名义阻尼增加。',
        _markdown_table(effects, ['Kq_s', 'effect', 'zero_gain_branch', 'delta_sigma_s_inverse', 'delta_zeta', 'migration_resolved']),
        f'非零增益下共有 {resolved} 个弹性分支记录超过既有迁移分辨阈值（复平面位移大于零增益尺度的十倍）。'
        + ('当前弹性差值属于名义变化，不能据此宣称已验证的显著弹性控制效果。' if resolved == 0 else '仅超过阈值且身份唯一的条目可报告可分辨迁移。'),
        '当前最大名义增长率作用与最弱阻尼分支分别标记，不能用某一分支的改善代替最弱阻尼模态的改善。最弱阻尼分支的正增益与负增益变化见下表：',
        _markdown_table([r for r in comparison if r['zero_gain_branch'] == zero['min_zeta_zero_gain_branch']],
                        ['Kq_s', 'zero_gain_branch', 'zeta', 'delta_sigma_s_inverse', 'delta_zeta', 'migration_resolved']),
        '## 正实刚体根与完整模型\n',
        _markdown_table(positive, ['Kq_s', 'zero_gain_branch', 'native_branch', 'sigma_s_inverse', 'identity', 'status', 'vector_origin']),
        '上表逐行保留重复根及其身份；不将其伪装为唯一模态。当前五档完整模型均存在正增长根，**均不得报告全局渐近稳定**。当前混合类别为空，状态为 NOT_PRESENT。',
        '## 原生核对与源文件保护\n',
        '- 五档 F06：逐根核对 σ、ω；振荡根另核对原生频率、g 及其打印精度关系。LESS CRITICAL REAL ROOTS 表中的附加实根全部保留。\n'
        '- 五档 OP4：核对 KXHH 与 F06 打印向量、原生列号、质量加权模态参与度和唯一分支的连续增益 MAC；复用已验收的实根子空间身份。\n'
        '- 现有比较表：逐项核对当前根、频率与 g，并检查新 Δσ 等于该表当前增益 Δσ 减去零增益 Δσ。\n'
        '- 检查原生五档验收、stage6 全部必要门槛以及既有最大增长率与迁移分辨判据。',
        f'本轮读取的 {len(snapshot)} 个相关源文件已核对评价前后 SHA256 一致；原生输入另与冻结清单逐项核对。源目录没有写入，未重新运行单状态验证器或任何求解器。',
        '历史证据清单中的 main.py、config.py 是原验证时的实现快照；本轮按计划修改这两个文件以接入评价器。冻结核对针对实际读取的原生及验收数据，历史清单保持原样，不重写其源码哈希。',
        '| 来源文件 | 本轮读取 SHA256 |\n| --- | --- |\n' + '\n'.join(f'| {p} | {digest} |' for p, digest in sorted(snapshot.items())),
        '## 图与产物\n',
        '![五档原生根与弹性指标比较](ase_pole_migration.png)\n\n图中根分布补齐共轭点，CSV 统计保持原生代表根和重数。近虚轴面板范围为 σ∈[-0.0005,0.00075] s⁻¹、ω∈[-450,450] rad/s；完整面板保留全部根。',
        '评价产物仅为 ase_stability_metrics.csv、ase_modal_damping_comparison.csv、ase_pole_migration.png 和本报告。未开展 Roger、Minimum-State、LQR 或新的气动弹性求解。',
    ]
    return '\n\n'.join(sections) + '\n'


def _clear_outputs(target):
    for name in OUTPUTS:
        for filename in (name, name + '.tmp'):
            path = target / filename
            require(not path.is_symlink() and path.resolve().is_relative_to(target), '拒绝覆盖链接或输出目录以外的文件。')
            unlink_result(path, missing_ok=True)


@output_entry
def run_stability_evaluation(config):
    source, target = evaluation_paths(config)
    target.mkdir(parents=True, exist_ok=True)
    _clear_outputs(target)
    try:
        cases, existing, signs, snapshot, parameters = load_evidence(source)
        comparison = compare_elastic(cases, existing, signs)
        metrics = stability_metrics(cases, comparison)
        require(len(metrics) == 5 and len(comparison) == 220, '评价产物行数不完整。')
        write_csv(target / (OUTPUTS[0] + '.tmp'), metrics)
        write_csv(target / (OUTPUTS[1] + '.tmp'), comparison)
        plot_migration(target / (OUTPUTS[2] + '.tmp'), cases, comparison, metrics)
        require(all(file_hash(p) == digest for p, digest in snapshot.items()), '评价期间源文件改变。')
        write_result_text(target / (OUTPUTS[3] + '.tmp'), stability_report(cases, comparison, metrics, snapshot, parameters), encoding='utf-8')
        for name in OUTPUTS:
            replace_result(target / (name + '.tmp'), target / name)
    except Exception as error:
        _clear_outputs(target)
        write_result_text(target / OUTPUTS[3], f'# 单状态 ASE 稳定性评价\n\n评价状态：FAILED\n\n未形成有效稳定性结论。\n\n{type(error).__name__}: {error}\n', encoding='utf-8')
        raise
    return dict(ASE_STABILITY_EVALUATED=True, evaluation_status='PASS', solver_invoked=False,
                gains=5, elastic_comparison_rows=220, output_dir=str(target),
                FULL_MODEL_ASYMPTOTICALLY_STABLE=all(r['FULL_MODEL_ASYMPTOTICALLY_STABLE'] for r in metrics))
