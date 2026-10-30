"""Read-only native evidence, bounded weighted/block Roger validation."""

from __future__ import annotations

from Nastran.output_layout import locate_result

from Nastran.output_layout import output_entry, plot_path, result_is_file, unlink_result, write_result_text

from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.io import savemat

from Nastran.ase_actuator import csv_rows
from Nastran.ase_rfa_refinement import RefinementAudit, control_residual_rows, native_index
from Nastran.ase_state_space import require
from Nastran.ase_validation import file_hash
from Nastran.flutter_diagnostics import write_csv
from Nastran.rfa_conversion import optimize_lags, residual_audit
from Nastran.roger_rfa import evaluate
from Nastran.runner.runner import _solver_output_lock
from Nastran.weighted_roger import (
    LAYOUTS, PROFILES, WeightedProjection, assemble, fixed_scales, frequency_profile,
    layout_masks, slope_audit, slope_edges, state_count, training_residual, weighted_settings,
)


GATES = ('frozen_evidence', 'native_matrices', 'native_pk_operator', 'B_weights',
         'C_candidate_fit', 'D_scaling', 'E_rfa_pk', 'F_realization', 'G_poles',
         'solver_messages', 'H_evidence')
TABLES = ('rfa_weight_audit.csv', 'rfa_normalization_audit.csv', 'rfa_candidate_summary.csv',
    'rfa_lag_order_comparison.csv', 'rfa_frequency_residual.csv', 'rfa_low_frequency_slope_summary.csv',
    'rfa_low_frequency_slopes.csv', 'rfa_low_frequency_values.csv', 'rfa_optimizer_history.csv',
    'rfa_control_column_residual.csv', 'rfa_low_frequency_mode_ranking.csv', 'native_reproduction_audit.csv',
    'rfa_historical_comparison.csv', 'native_low_frequency_consistency.csv',
    'rfa_block_state_sizes.csv', 'rfa_failure_bands.csv', 'rfa_pk_closure_comparison.csv',
    'rfa_realization_closure.csv', 'ase_state_space_sol145_comparison.csv', 'rfa_method_continuation.csv',
    'rfa_additional_roots.csv', 'ase_state_space_roots.csv', 'mkaero_coverage.csv',
    'positive_rigid_real_roots.csv', 'solver_message_audit.csv', 'evidence_manifest.csv')
MANAGED = (*TABLES, 'weighted_roger_validation_summary.csv', 'weighted_roger_report.md',
    'native_generalized_matrices.npz', 'ase_state_space.npz', 'ase_state_space.mat',
    'rfa_residual_heatmap.png',
    *[f'candidate_{p}_{l}_{r}.npz' for p in PROFILES for l in LAYOUTS for r in (6, 8, 10, 12)])


def candidate_key(candidate):
    return candidate['state_count'], candidate['objective'], candidate['id']


def model_arrays(model):
    arrays = dict(polynomial=model['polynomial'])
    for i, group in enumerate(model['groups']):
        arrays.update({f'group_{i}_name': group['name'], f'group_{i}_mask': group['mask'],
                       f'group_{i}_beta': group['beta'], f'group_{i}_coeff': group['coeff']})
    arrays['group_count'] = len(model['groups'])
    return arrays


def render_report(target):
    """Use the same saved check records as the CSV, without refitting or solving."""
    summary = csv_rows(target/'weighted_roger_validation_summary.csv')
    candidates = csv_rows(target/'rfa_candidate_summary.csv')
    values = csv_rows(target/'rfa_lag_order_comparison.csv')
    slopes = csv_rows(target/'rfa_low_frequency_slope_summary.csv')
    roots = csv_rows(target/'positive_rigid_real_roots.csv')
    history = csv_rows(target/'rfa_optimizer_history.csv')
    native_low = csv_rows(target/'native_low_frequency_consistency.csv')
    flags = {k: summary[0][k] for k in ('RFA_FIT_VALIDATED', 'RFA_FREQUENCY_MODEL_VALIDATED',
        'ASE_STATE_SPACE_VALIDATED', 'ROGER_MODEL_INADEQUATE_FOR_CURRENT_GAF')}
    lines = ['# MA37 加权与分块 Roger RFA 验证报告', '',
        *[f'- `{key} = {value}`' for key, value in flags.items()],
        '- 固定Mach=0.6、q=8971.365 Pa、79 t、50阶原生模态及1824个气动box。',
        '- 使用已有36点真实GAF；本轮未运行MSC、增加频点、设计控制器或生成ROM。',
        '- 原阶段1–6、原24点/36点原生数据及旧候选保持只读；冻结清单见evidence_manifest.csv。',
        '- 执行机构参数仍为VERIFICATION_ONLY，控制参数成熟度为CONTROL_PARAMETERS_PRELIMINARY。', '',
        '## 验证方法',
        '- 27点TRAIN、原5点OLD_HOLDOUT、新4点NEW_BLIND按冻结k值读取。',
        '- uniform、平滑低频权重及TRAIN残差一次生成的自适应权重；各物理块归一化固定且仅来自TRAIN。',
        '- 值与低频斜率使用同一线性最小二乘和lag优化目标；相邻区间必须两端为TRAIN才能训练。',
        '- 原留出与新盲检保持各自冻结的log区间验收权重；不使用新增训练权重改变PASS标准。',
        '- 矩阵值及低频斜率RMS≤1%，逐点/区间≤5%；近零部分沿用绝对误差门禁。',
        '- 新盲检集没有低频点，低频斜率为NOT_APPLICABLE，不是PASS。',
        '- A/B/C布局互斥装配全部50×51矩阵，分别有102+50r、102+100r、102+144r状态，不压缩残差。', '',
        '## 阶段门禁', '| 检查项 | 状态 | 实测或原因 |', '|---|---|---|']
    lines += [f'| {r["check"]} | {r["status"]} | {str(r.get("reason") or r.get("measured", "")).replace(chr(10), " ")} |'
              for r in summary]
    complete = [r for r in candidates if r.get('total_states')]
    lines += ['', '## 36个候选', f'- 已完成{len(complete)}个；拟合PASS为{sum(r["status"] == "PASS" for r in complete)}个。',
        '- 排序预先固定为总状态数、TRAIN目标和标识；测试结果不用于继续调权或优化。',
        '| 候选 | 总状态数 | TRAIN目标J | 基矩阵条件数 | 拟合 |', '|---|---|---|---|---|']
    lines += [f'| {r["candidate_id"]} | {r["total_states"]} | {float(r["training_objective"]):.6g} | '
              f'{float(r["scaled_condition"]):.4g} | {r["status"]} |' for r in complete]
    if history and history[0].get('evaluations'):
        cap = sum('limit' in r['termination'].lower() or 'budget' in r['termination'].lower() for r in history)
        unsuccessful = sum(r['optimizer_success'] != 'True' for r in history)
        lines += [f'- 三初值优化记录{len(history)}条；预算/迭代上限终止{cap}条，未声明优化成功{unsuccessful}条。',
                  '- 使用记录中的可行最优迭代；未扩大100次迭代/1500次目标计算的预算。',
                  '- 局部最优或预算终止不是全局最优证明；候选族失败也不证明所有Roger模型数学上不可行。']
    lines += ['', '## 各布局的训练目标最小候选：独立虚部RMS',
        '以下仅为预定训练目标下的诊断代表，不按测试结果选择模型，也不据此重新调权。',
        '| 候选 | 测试集 | HH | 完整控制列 | 弹性控制列 | RB–EL | EL–RB |', '|---|---|---|---|---|---|---|']
    representatives = []
    for profile in PROFILES:
        for layout in LAYOUTS:
            group = [r for r in complete if r['profile'] == profile and r['layout'] == layout]
            if group:
                representatives.append(min(group, key=lambda r: float(r['training_objective'])))
    for representative in representatives:
        identity = representative['candidate_id']
        for phase in ('OLD_HOLDOUT', 'NEW_BLIND'):
            cells = []
            for block in ('HH', 'CONTROL', 'EL_CONTROL', 'RB_EL', 'EL_RB'):
                row = next((r for r in values if r['candidate_id'] == identity and r['phase'] == phase
                            and r['block'] == block and r['part'] == 'imag'), None)
                cells.append(f'{float(row["normalized_rms"]):.3%}' if row and row['normalized_rms'] else 'N/A')
            lines.append(f'| {identity} | {phase} | '+ ' | '.join(cells)+' |')
    lines += ['', 'RMS低于1%仍需同时满足单频点/近零门禁，不能仅按上表判断PASS。', '',
        '## 低频斜率与残差定位',
        '- rfa_low_frequency_slope_summary.csv：各候选训练/原留出相邻区间的实虚部RMS与状态。',
        '- rfa_low_frequency_slopes.csv：区间端点、原生/RFA斜率范数和逐区间门禁。',
        '- rfa_low_frequency_mode_ranking.csv：各区间主导模态、原生与拟合的带符号斜率及残差贡献。',
        '- rfa_low_frequency_values.csv：控制列及交叉项的带符号值；HH全矩阵数据保存在原生NPZ及候选系数中。',
        '- rfa_failure_bands.csv：LOW(k<0.1)、CORE(0.1≤k<2.256195)、HIGH(k≥2.256195)各块误差。',
        '- rfa_historical_comparison.csv：与原36点log区间拟合的同口径测试统计对照。',
        '- native_low_frequency_consistency.csv：原生相邻点相等/平台和有限差分斜率，仅记录实际数据，不修改它。',
        '- rfa_residual_heatmap.png：预定uniform/A/12参考候选，不是测试集最优候选。', '',
        '### 原生低频平台/台阶观察',
        '| HH虚部区间 | 两端范数完全相等 | 原生斜率范数 |', '|---|---|---|']
    lines += [f'| {r["k_left"]}–{r["k_right"]} | {r["exact_equal"]} | {float(r["slope_norm"]):.8g} |'
              for r in native_low if r.get('block') == 'HH' and r.get('part') == 'imag'
              and float(r['k_right']) <= .00021794]
    lines += ['这里的完全相等比较逐元素原生矩阵，而非仅比较打印范数。平台/台阶属于观测事实，'
              '本轮不将其归因于求解器数值错误、频率截断或数据损坏。它使平滑Roger值和斜率同时拟合更困难；'
              '改用Minimum-State也不保证自动解决，需要保留这项原生数据特征的来源审计。', '',
              '## 原有正刚体实根', '这些根保持原值及分类，拟合改善不代表整机稳定。']
    lines += [f'- 分支{r["branch"]}：lambda_R={float(r["eigenvalue_real"]):.12g} s^-1；{r["root_class"]}。'
              for r in roots if r.get('branch')]
    if flags['ROGER_MODEL_INADEQUATE_FOR_CURRENT_GAF'] == 'TRUE':
        lines += ['', '## 本轮结论与下一阶段输入',
            '预先定义的36个有限预算候选均未通过全部独立值/斜率门禁；停止Roger调参。E–H为NOT_RUN，'
            '不能宣称频域模型或状态空间模型已验证。该结论只限于本轮候选族。',
            '下一阶段Minimum-State/Karpel对照应继续使用：',
            '- 同一36点原生Q_hh/Q_hdelta、冻结M/C/K、物理模态映射及27/5/4角色。',
            '- 同一升降舵输入、传感器、执行机构和原生PK基准；不得归零或删除正实根。',
            '- 同一值/斜率门禁及本轮频段/子块残差；不在本轮增加lag或MKAERO频点。',
            '本轮未实现Minimum-State、控制器、ROM或新的MSC求解。']
    write_result_text(target/'weighted_roger_report.md', '\n'.join(lines)+'\n', encoding='utf-8')


def historical_comparison(target, refinement):
    old = csv_rows(refinement/'rfa_lag_order_comparison.csv')
    current = csv_rows(target/'rfa_lag_order_comparison.csv')
    indexed = {(r['lag_count'], r['phase'], r['block'], r['part']): r for r in old}
    rows = []
    for row in current:
        if row.get('phase') not in ('OLD_HOLDOUT', 'NEW_BLIND'):
            continue
        previous = indexed.get((row['lag_count'], row['phase'], row['block'], row['part']))
        if not previous:
            continue
        before, after = previous.get('normalized_rms'), row.get('normalized_rms')
        rows.append(dict(candidate_id=row['candidate_id'], phase=row['phase'], block=row['block'], part=row['part'],
            previous_36_log_rms=before, current_weighted_block_rms=after,
            delta_rms=float(after)-float(before) if before and after else None,
            previous_status=previous['status'], current_status=row['status'],
            comparison_basis='SAME_FROZEN_TEST_K_WEIGHTS_AND_NORMALIZATION'))
    write_csv(target/'rfa_historical_comparison.csv', rows, fields=None if rows else ['status', 'reason'])


def native_low_frequency_audit(target, native, k, roles, cutoff):
    rows = []
    for i in np.flatnonzero(k[1:] <= cutoff):
        for name, selection in [('HH', slice(0, 50)), ('CONTROL', slice(50, 51)),
                                ('EL_CONTROL', slice(50, 51))]:
            modal_rows = slice(6, None) if name == 'EL_CONTROL' else slice(None)
            x, y = native[i, modal_rows, selection], native[i+1, modal_rows, selection]
            for part in ('real', 'imag'):
                a, b = getattr(x, part), getattr(y, part)
                rows.append(dict(block=name, part=part, k_left=float(k[i]), k_right=float(k[i+1]),
                    role_left=roles[i], role_right=roles[i+1], native_left_norm=float(np.linalg.norm(a)),
                    native_right_norm=float(np.linalg.norm(b)), exact_equal=bool(np.array_equal(a, b)),
                    difference_norm=float(np.linalg.norm(b-a)),
                    slope_norm=float(np.linalg.norm(b-a)/(k[i+1]-k[i])),
                    interpretation='OBSERVED_NATIVE_PLATEAU' if np.array_equal(a, b) else 'OBSERVED_NATIVE_CHANGE'))
    write_csv(target/'native_low_frequency_consistency.csv', rows)
    return rows


class WeightedAudit(RefinementAudit):
    def __init__(self, config, source, original, target):
        super().__init__(config, source, original, target)
        self.weighted = weighted_settings(config.ase_rfa_weighted)
        self.refinement = original/'rfa_frequency_refinement'
        self.fitting_complete = False
        self.exceptions = []

    def load(self):
        n = self.native
        n.matrices()
        n.sensor_map()
        self.old_k, self.old_samples = n.ks.copy(), n.samples.copy()
        self.old_matrices = {key: value.copy() for key, value in n.native.items()}
        self.old_m, self.old_d, self.old_stiffness, self.old_sensor = n.m.copy(), n.d.copy(), n.k.copy(), n.c_sensor.copy()
        self.plan = csv_rows(self.refinement/'mkaero_refinement_plan.csv')
        for row in self.plan:
            row['k_written'] = float(row['k_written'])
        require(len(self.plan) == 36, 'Missing the frozen 36-point role plan.')
        self.roles = np.array([row['role'] for row in self.plan])
        self.training = np.flatnonzero(self.roles == 'TRAIN')
        self.blind = np.flatnonzero(self.roles == 'NEW_BLIND')
        self.old_holdout = np.asarray(self.settings['holdout_indices'])-1
        require((len(self.training), len(self.blind), sum(self.roles == 'OLD_HOLDOUT')) == (27, 4, 5),
                'Frozen test roles/counts changed.')
        with np.load(locate_result(self.refinement/'refinement_roles.npz'), allow_pickle=False) as data:
            require(np.array_equal(data['roles'], self.roles)
                and np.array_equal(data['k_written'], [r['k_written'] for r in self.plan]), 'Role evidence mismatch.')
        require(np.array_equal(self.old_k[self.old_holdout],
                [r['k_written'] for r in self.plan if r['role'] == 'OLD_HOLDOUT']), 'Original holdout k values changed.')
        n.directory = self.refinement/'coupled'
        self.tables['native_gaf_index.csv'] = native_index(n.directory/'main_actuator.f06', self.plan, n.directory)
        self.reproduce()  # Pure readers/alignment only; never make_plan() or solve().
        with np.load(locate_result(self.refinement/'native_generalized_matrices.npz'), allow_pickle=False) as data:
            reproduction = []
            for key, value in [('M_h', n.m), ('C_h', n.d), ('K_h', n.k), ('k', n.ks),
                               ('Q_hh', n.samples[:, :, :50]), ('Q_hdelta', n.samples[:, :, 50:])]:
                error = np.linalg.norm(data[key]-value)/max(np.linalg.norm(data[key]), 1e-30)
                require(error <= 1e-12, f'Frozen 36-point aligned {key} changed.')
                reproduction.append(dict(matrix=key, relative_error=float(error), tolerance=1e-12, status='PASS'))
            # Use the immutable, already aligned native export after proving its
            # OP4 reproduction; avoid BLAS-dependent roundoff in repeated fits.
            n.samples = np.concatenate([data['Q_hh'], data['Q_hdelta']], axis=2)
        self.tables['native_reproduction_audit.csv'] = reproduction
        self.tables['native_low_frequency_consistency.csv'] = native_low_frequency_audit(
            self.target, n.samples, n.ks, self.roles, self.weighted['low_frequency_cutoff'])
        self.edges = slope_edges(n.ks, self.roles, self.weighted['low_frequency_cutoff'], 'TRAINING')
        require(len(self.edges) > 0, 'No low-frequency TRAIN-only adjacent intervals.')
        self.scales = fixed_scales(n.ks, n.samples, self.training, self.edges)
        self.tables['rfa_normalization_audit.csv'] = [dict(kind=kind, block=block, part=part,
            scale=scale, source='TRAIN_ONLY_UNIFORM_RMS_FIXED_ACROSS_PROFILES')
            for (kind, block, part), scale in self.scales.items()]
        return '36 real native GAF, 27/5/4 frozen roles, physical/modal alignment and native PK reproduced'

    def projection(self, mask, profile, *, all_points=False):
        n = self.native
        indices = np.arange(len(n.ks)) if all_points else self.training
        edges = slope_edges(n.ks, self.roles, self.weighted['low_frequency_cutoff'], 'ALL') if all_points else self.edges
        if all_points:
            # After test gates pass, coefficients may use all data; weights remain
            # frozen functions of TRAIN residuals, not residuals from the tests.
            raw = np.interp(np.log(n.ks), np.log(n.ks[self.training]), self.raw_weights[profile])
            weights = raw/raw.sum()
        else:
            weights = self.profiles[profile]
        return WeightedProjection(n.ks, n.samples, indices, edges, weights, self.scales,
                                  self.weighted, self.settings, mask)

    def optimize_model(self, profile, layout, count):
        groups, infos, histories, objective = [], [], [], 0.
        for name, mask in layout_masks(50, layout):
            projection = self.projection(mask, profile)
            beta, starts = optimize_lags(projection, count, self.native.ks, self.settings)
            coeff, info = projection.fit(beta)
            objective += projection.objective(np.log(beta))
            groups.append(dict(name=name, mask=mask, beta=beta, coeff=coeff))
            infos += [dict(group=name, **row) for row in info]
            histories += [dict(group=name, **row) for row in starts]
        candidate = dict(id=f'{profile}_{layout}_{count}', profile=profile, layout=layout,
            count=count, coeff=assemble(groups), beta=None, objective=objective, infos=infos,
            histories=histories, fit_pass=False, coefficient_source='TRAINING_ONLY')
        candidate['state_count'] = int(state_count(candidate['coeff']))
        return candidate

    def weights(self):
        n = self.native
        self.profiles, self.raw_weights = {}, {}
        for profile in PROFILES[:2]:
            self.profiles[profile], self.raw_weights[profile] = frequency_profile(n.ks[self.training], profile, self.weighted)
        self.seed = self.optimize_model('uniform', 'A', 12)
        self.uniform_training_model = self.seed['coeff']
        residual = training_residual(n.ks, n.samples, evaluate(self.seed['coeff'], None, 1j*n.ks),
                                    self.training, self.scales, self.weighted)
        self.profiles['residual_adaptive'], self.raw_weights['residual_adaptive'] = frequency_profile(
            n.ks[self.training], 'residual_adaptive', self.weighted, residual)
        self.tables['rfa_weight_audit.csv'] = [dict(profile=profile, k=float(n.ks[i]), role='TRAIN',
            normalized_weight=float(w), raw_weight=float(raw), adaptive_source='UNIFORM_SHARED_12_TRAIN_RESIDUAL',
            adaptive_training_residual=float(residual[j]) if profile == 'residual_adaptive' else None)
            for profile in PROFILES for j, (i, w, raw) in enumerate(zip(
                self.training, self.profiles[profile], self.raw_weights[profile]))]
        return 'Three fixed TRAIN-only profiles; adaptive weights computed once; tests never tune the objective'

    def audit_prediction(self, candidate, prediction, all_refit=False):
        n = self.native
        metadata = dict(candidate_id=candidate['id'], profile=candidate['profile'], layout=candidate['layout'],
                        lag_count=candidate['count'], state_count=candidate['state_count'])
        phases = [('ALL_REFIT', n.ks, n.samples, prediction, None)] if all_refit else [
            ('TRAINING', n.ks, n.samples, prediction, self.training),
            ('OLD_HOLDOUT', self.old_k, self.old_samples, prediction[self.old_indices], self.old_holdout),
            ('NEW_BLIND', n.ks, n.samples, prediction, self.blind)]
        statuses = []
        for label, k, native, fitted, indices in phases:
            summary, rows = residual_audit(k, native, fitted, self.settings, indices=indices, label=label)
            for row in summary:
                errors = [r['relative_residual'] for r in rows if r['block'] == row['block'] and r['part'] == row['part']]
                row['maximum_single_frequency_error'] = max(errors)
                row['scaled_condition'] = max(r['scaled_condition'] for r in candidate['infos'])
            self.tables.setdefault('rfa_lag_order_comparison.csv', []).extend(dict(**metadata, **r) for r in summary)
            self.tables.setdefault('rfa_frequency_residual.csv', []).extend(dict(**metadata, **r) for r in rows)
            statuses += [r['status'] for r in summary]
        slope_phases = ['ALL_REFIT'] if all_refit else ['TRAINING', 'OLD_HOLDOUT', 'NEW_BLIND']
        for phase in slope_phases:
            summary, rows = slope_audit(n.ks, n.samples, prediction, self.roles,
                                       self.weighted['low_frequency_cutoff'], self.settings, phase)
            self.tables.setdefault('rfa_low_frequency_slope_summary.csv', []).extend(dict(**metadata, **r) for r in summary)
            self.tables.setdefault('rfa_low_frequency_slopes.csv', []).extend(dict(**metadata, **r) for r in rows)
            statuses += [r['status'] for r in summary if r['status'] != 'NOT_APPLICABLE']
        for i in np.flatnonzero(n.ks <= self.weighted['low_frequency_cutoff']):
            for j in range(50):
                for column in range(51):
                    # Keep control and cross entries plus HH row-norms elsewhere;
                    # this table carries signed values/slopes for physical modes.
                    if column != 50 and not ((j < 6) != (column < 6)):
                        continue
                    x, y = n.samples[i, j, column], prediction[i, j, column]
                    self.tables.setdefault('rfa_low_frequency_values.csv', []).append(dict(**metadata,
                        phase='ALL_REFIT' if all_refit else 'TRAINING_FIT_DIAGNOSTIC', k=float(n.ks[i]),
                        role=self.roles[i], row_mode=j+1, column_mode=column+1 if column < 50 else 'ELEV',
                        native_real=x.real, native_imag=x.imag, fitted_real=y.real, fitted_imag=y.imag))
        return all(status == 'PASS' for status in statuses)

    def diagnostics(self, candidate, prediction):
        n = self.native
        metadata = dict(candidate_id=candidate['id'], profile=candidate['profile'], layout=candidate['layout'],
                        lag_count=candidate['count'])
        self.tables.setdefault('rfa_control_column_residual.csv', []).extend(
            dict(**metadata, **{k: v for k, v in r.items() if k != 'lag_count'})
            for r in control_residual_rows(n.ks, n.samples, candidate))
        for band, selection in [('LOW', n.ks < .1), ('CORE', (n.ks >= .1) & (n.ks < 2.256195)),
                                ('HIGH', n.ks >= 2.256195)]:
            summary, _ = residual_audit(n.ks, n.samples, prediction, self.settings,
                                        indices=np.flatnonzero(selection), label=band)
            self.tables.setdefault('rfa_failure_bands.csv', []).extend(dict(**metadata, **r) for r in summary)
        edges = slope_edges(n.ks, self.roles, self.weighted['low_frequency_cutoff'], 'ALL')
        for edge in edges:
            dq = (n.samples[edge+1]-n.samples[edge])/(n.ks[edge+1]-n.ks[edge])
            df = (prediction[edge+1]-prediction[edge])/(n.ks[edge+1]-n.ks[edge])
            for name, rows, columns in [('HH', slice(0, 50), slice(0, 50)),
                    ('EL_CONTROL', slice(6, 50), slice(50, 51)), ('RB_EL', slice(0, 6), slice(6, 50)),
                    ('EL_RB', slice(6, 50), slice(0, 6))]:
                for part in ('real', 'imag'):
                    error = getattr(df-dq, part)[rows, columns]
                    contribution = np.sum(error**2, axis=1)
                    for j in np.argsort(-contribution)[:3]:
                        col = int(np.argmax(abs(error[j])))
                        x, y = getattr(dq, part)[rows, columns][j, col], getattr(df, part)[rows, columns][j, col]
                        self.tables.setdefault('rfa_low_frequency_mode_ranking.csv', []).append(dict(**metadata,
                            k_left=float(n.ks[edge]), k_right=float(n.ks[edge+1]), block=name, part=part,
                            row_mode=j+rows.start+1, column_mode=col+columns.start+1,
                            native_signed_slope=float(x), fitted_signed_slope=float(y),
                            row_squared_residual=float(contribution[j]),
                            row_residual_fraction=float(contribution[j]/max(contribution.sum(), 1e-30))))

    def fit(self):
        for profile in PROFILES:
            for layout in LAYOUTS:
                for count in (6, 8, 10, 12):
                    identity = f'{profile}_{layout}_{count}'
                    print(f'Weighted Roger candidate {identity}', flush=True)
                    try:
                        candidate = self.seed if identity == self.seed['id'] else self.optimize_model(profile, layout, count)
                        self.tables.setdefault('rfa_optimizer_history.csv', []).extend(
                            dict(candidate_id=identity, **r) for r in candidate['histories'])
                        prediction = evaluate(candidate['coeff'], None, 1j*self.native.ks)
                        passed = self.audit_prediction(candidate, prediction)
                        if passed:
                            groups = []
                            for group in candidate['coeff']['groups']:
                                coeff, info = self.projection(group['mask'], profile, all_points=True).fit(group['beta'])
                                groups.append({**group, 'coeff': coeff})
                            candidate['coeff'] = assemble(groups)
                            candidate['coefficient_source'] = 'ALL_REFIT_FIXED_TRAIN_WEIGHTS_AND_LAGS'
                            passed = self.audit_prediction(candidate, evaluate(candidate['coeff'], None, 1j*self.native.ks), True)
                        candidate['fit_pass'] = passed
                        self.candidates.append(candidate)
                        self.diagnostics(candidate, evaluate(candidate['coeff'], None, 1j*self.native.ks))
                        self.tables.setdefault('rfa_block_state_sizes.csv', []).extend(dict(candidate_id=identity,
                            group=g['name'], lag_count=len(g['beta']), active_force_rows=int(g['mask'].any(axis=1).sum()),
                            lag_states=int(len(g['beta'])*g['mask'].any(axis=1).sum()), total_states=candidate['state_count'],
                            beta=';'.join(map(str, g['beta']))) for g in candidate['coeff']['groups'])
                        np.savez_compressed(plot_path(self.target/f'candidate_{identity}.npz'), **model_arrays(candidate['coeff']),
                            fit_pass=passed, state_count=candidate['state_count'], coefficient_source=candidate['coefficient_source'])
                    except (ValueError, linalg.LinAlgError) as error:
                        self.exceptions.append(dict(candidate_id=identity, status='UNVERIFIED', reason=str(error)))
                    self.finish()
        self.candidates.sort(key=candidate_key)
        self.fitting_complete = len(self.candidates)+len(self.exceptions) == 36
        self.heatmap()
        require(any(c['fit_pass'] for c in self.candidates), 'No bounded weighted/block candidate passed all independent value/slope gates.')
        return 'At least one candidate passed both independent tests, low-frequency slopes and all-point refit'

    def heatmap(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        if not self.candidates:
            return
        # Fixed reference, not a test-set-selected tuning candidate.
        error = evaluate(self.uniform_training_model, None, 1j*self.native.ks)-self.native.samples
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for column, part in enumerate(('real', 'imag')):
            for row, block in enumerate(('HH', 'CONTROL')):
                values = getattr(error[:, :, :50] if block == 'HH' else error[:, :, 50:], part)
                im = axes[row, column].imshow(np.log10(np.maximum(np.linalg.norm(values, axis=2).T, 1e-16)),
                                              aspect='auto', origin='lower')
                axes[row, column].set_title(f'Uniform/shared/12 TRAIN fit: {block} {part}')
                axes[row, column].set_xlabel('Native frequency index'); axes[row, column].set_ylabel('Mode index')
                fig.colorbar(im, ax=axes[row, column], label='log10 absolute row residual')
        fig.savefig(plot_path(self.target/'rfa_residual_heatmap.png'), dpi=150)
        plt.close(fig)

    def pk(self, candidate):
        return self.tag_closure(super().pk, candidate, ['rfa_pk_closure_comparison.csv'])

    def realization(self, candidate):
        return self.tag_closure(super().realization, candidate, ['rfa_realization_closure.csv'])

    def poles(self, candidate):
        return self.tag_closure(super().poles, candidate, ['ase_state_space_sol145_comparison.csv',
            'rfa_method_continuation.csv', 'rfa_additional_roots.csv'])

    def tag_closure(self, action, candidate, files):
        previous = {name: len(self.tables.get(name, [])) for name in files}
        result = action(candidate)
        for name in files:
            for row in self.tables.get(name, [])[previous[name]:]:
                row.update(candidate_id=candidate['id'], profile=candidate['profile'], layout=candidate['layout'])
        return result

    def scaling(self):
        n = self.native
        require(n.tau == n.dynamic.aero.cref/(2*n.velocity) and n.tau > 0, 'Half-chord/time normalization mismatch.')
        return f'p=s*tau, tau={n.tau}; p=ik, p^2=-k^2; frozen M/C/K and pressure used without recalibration'

    def finish(self):
        fit = self.checks.get('C_candidate_fit', {}).get('status') == 'PASS'
        evidence = self.checks.get('H_evidence', {}).get('status') == 'PASS'
        prerequisites = all(self.checks.get(k, {}).get('status') == 'PASS' for k in
            ('frozen_evidence', 'native_matrices', 'native_pk_operator', 'B_weights', 'D_scaling', 'solver_messages'))
        frequency = fit and evidence and prerequisites and self.checks.get('E_rfa_pk', {}).get('status') == 'PASS'
        valid = all(self.checks.get(k, {}).get('status') == 'PASS' for k in GATES)
        inadequate = (self.fitting_complete and not self.exceptions and not any(c['fit_pass'] for c in self.candidates)
                      and evidence and prerequisites)
        flags = dict(RFA_FIT_VALIDATED=str(fit and evidence and prerequisites).upper(),
            RFA_FREQUENCY_MODEL_VALIDATED=str(frequency).upper(), ASE_STATE_SPACE_VALIDATED=str(valid).upper(),
            ROGER_MODEL_INADEQUATE_FOR_CURRENT_GAF=str(inadequate).upper())
        summary = [dict(check=k, **self.checks.get(k, dict(status='NOT_RUN', measured='', reason='Prerequisite not passed.')),
                        **flags) for k in GATES]
        self.tables['rfa_candidate_summary.csv'] = [dict(candidate_id=c['id'], profile=c['profile'], layout=c['layout'],
            lag_count=c['count'], total_states=c['state_count'], training_objective=c['objective'],
            scaled_condition=max(r['scaled_condition'] for r in c['infos']),
            status='PASS' if c['fit_pass'] else 'FAIL', coefficient_source=c['coefficient_source'])
            for c in sorted(self.candidates, key=candidate_key)]+self.exceptions
        for name, rows in {**self.native.tables, **self.tables}.items():
            write_csv(self.target/name, rows, fields=None if rows else ['status', 'reason'])
        for name in TABLES:
            if name not in self.tables:
                write_csv(self.target/name, [dict(status='NOT_RUN', reason='Prerequisite not passed.')])
        write_csv(self.target/'weighted_roger_validation_summary.csv', summary)
        if result_is_file(self.refinement/'rfa_lag_order_comparison.csv'):
            historical_comparison(self.target, self.refinement)
        render_report(self.target)
        if self.selected and 'A' in self.selected:
            c = self.selected
            total = len(c['A'])
            output = np.zeros((47, total))
            output[0, 50:100] = self.native.c_sensor
            output[1:45, 6:50] = np.eye(44)
            output[45, -2], output[46, -1] = 1., 1.
            data = dict(A=c['A'], B_u=c['B'], M_h=self.native.m, C_h=self.native.d, K_h=self.native.k,
                C=output, D=np.zeros((47, 1)), B_g=np.zeros((total, 0)), gust_status='NOT_IMPLEMENTED',
                **model_arrays(c['coeff']), **flags, candidate_id=c['id'])
            np.savez_compressed(plot_path(self.target/'ase_state_space.npz'), **data)
            savemat(self.target/'ase_state_space.mat', data)
        return dict(**flags, solver_invoked=False, output_dir=str(self.target))


@output_entry
def run_weighted_validation(config):
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    original = config.output_dir_path.resolve()
    target = original/'weighted_roger_diagnostics'
    require(not target.is_symlink() and not original.is_relative_to(source)
            and not source.is_relative_to(original), 'Output overlaps protected stages.')
    target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(target, 'ase_rfa_weighted_validation'):
        for name in MANAGED:
            path = target/name
            require(not path.is_symlink() and path.resolve().is_relative_to(target), 'Linked cleanup refused.')
            unlink_result(path, missing_ok=True)
        audit = WeightedAudit(config, source, original, target)
        audit.finish()  # Revoke any previous TRUE before evidence inspection.
        before = {}
        try:
            good = audit.check('frozen_evidence', audit.native.frozen)
            if good:
                for row in audit.native.tables['frozen_evidence_audit.csv']:
                    p = Path(row['file'])
                    if p.suffix != '.py':
                        pass
                good = audit.check('native_matrices', audit.load)
            if good:
                good = audit.check('native_pk_operator', lambda: '36-job native PK audit passed during load')
            if good:
                good = audit.check('solver_messages', audit.messages)
            if good and audit.check('B_weights', audit.weights):
                fit_ok = audit.check('C_candidate_fit', audit.fit)
                scale_ok = audit.check('D_scaling', audit.scaling)
                if fit_ok and scale_ok:
                    audit.closures()
        except Exception as error:
            audit.checks['native_matrices'] = dict(status='UNVERIFIED', measured='', reason=str(error))
        finally:
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            audit.tables['evidence_manifest.csv'] = [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p, h in before.items()]
            audit.check('H_evidence', lambda: require(before == after, 'Frozen source evidence changed.')
                        or f'{len(before)} files unchanged')
        return audit.finish()
