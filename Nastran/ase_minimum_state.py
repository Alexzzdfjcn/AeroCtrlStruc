"""Elastic-only Minimum-State study, gated by a new real 36-point SOL145."""
from Nastran.output_layout import locate_result

from Nastran.output_layout import output_entry, plot_path, result_is_file, unlink_result, write_result_text

import copy
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline

from Nastran.ase_actuator import actuator_parameters, csv_rows, read_matrices
from Nastran.ase_elastic import (ElasticAudit, elastic_residual, extract_elastic, native_elastic_roots,
    close_pk, state_pole_audit)
from Nastran.ase_state_space import matrix_audit, require
from Nastran.ase_validation import file_hash
from Nastran.elastic_ms_reference import INCLUDES, prepare_reference, solve_reference
from Nastran.flutter_diagnostics import write_csv
from Nastran.minimum_state import MinimumStateFit, evaluate, realize, realization_closure
from Nastran.rfa_conversion import conversion_settings, pk_root, pole_errors, weighted_mac
from Nastran.runner.runner import _solver_output_lock


STAGES = ('frozen_evidence', 'reference_36', 'native_coordinate_alignment', 'independent_ms_fit',
          'elastic_ms_pk', 'state_space_realization', 'state_space_poles', 'source_files_unchanged')
TABLES = ('minimum_state_validation_summary.csv', 'evidence_manifest.csv', 'frozen_evidence_audit.csv',
    'solver_message_audit.csv', 'rigid_diagnostic_only.csv', 'elastic_frequency_band.csv',
    'elastic_mode_mapping.csv', 'native_coordinate_alignment.csv', 'native_matrix_audit.csv',
    'native_gaf_index.csv', 'native_pk_operator_comparison.csv', 'minimum_state_candidate_summary.csv',
    'minimum_state_fit_summary.csv', 'minimum_state_frequency_residual.csv', 'minimum_state_optimizer_history.csv',
    'minimum_state_normalization.csv', 'minimum_state_pk_comparison.csv', 'minimum_state_realization_closure.csv',
    'minimum_state_rank_capacity.csv',
    'minimum_state_pole_comparison.csv', 'minimum_state_additional_poles.csv', 'minimum_state_state_index.csv')
MANAGED = (*TABLES, 'minimum_state_report.md', 'elastic_native_matrices.npz',
    'elastic_ase_minimum_state.npz', 'elastic_ase_minimum_state.mat',
    *[f'minimum_state_candidate_{r}.npz' for r in (4, 6, 8, 10, 12)])


def ms_settings(raw):
    settings = dict(native_data_dir='output/MA37_ase_state_space/native_low_k_diagnostics/corrected_36',
        elastic_deck_dir='output/MA37_flutter/rigid_elastic_validation/mach_0_60/elastic_only',
        denominator_counts=[4, 6, 8, 10, 12], k_min=1.044217, k_max=14.334520)
    require(not set(raw)-set(settings), 'Unknown Minimum-State settings.')
    settings.update(raw)
    require(settings['denominator_counts'] == [4, 6, 8, 10, 12], 'Exactly 4,6,8,10,12 MS orders are required.')
    require(settings['k_min'] == 1.044217 and settings['k_max'] == 14.334520, 'Frozen elastic fit band changed.')
    return settings


class MinimumStateAudit:
    def __init__(self, config):
        self.config = config
        self.settings = ms_settings(config.ase_minimum_state)
        self.fit_settings = conversion_settings(config.ase_rfa_validation)
        self.source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
        self.data_dir = (config.base_dir/self.settings['native_data_dir']).resolve()
        self.old_deck = (config.base_dir/self.settings['elastic_deck_dir']).resolve()
        self.target = config.output_dir_path.resolve()
        self.reference = self.target/'elastic_sol145_reference_36'
        self.parameters = actuator_parameters(config.ase_elevator)
        self.tables, self.checks, self.candidates = {}, {}, []

    def check(self, name, action):
        try:
            result = action()
            self.checks[name] = dict(status='PASS', reason=str(result or ''))
        except Exception as error:
            self.checks[name] = dict(status='FAIL', reason=f'{type(error).__name__}: {error}')
        self.finish()
        return self.checks[name]['status'] == 'PASS'

    def frozen(self):
        # Use the established evidence auditor without its old 24-point root comparison.
        variant = copy.copy(self.config)
        variant.ase_elastic_state_space = dict(native_data_dir=str(self.data_dir),
            elastic_sol145_dir=str(self.old_deck), frequency_band_margin=.2)
        variant.ase_rfa_validation = dict(self.config.ase_rfa_validation, lag_counts=[6, 8, 10, 12])
        auditor = ElasticAudit(variant)
        result = auditor.frozen()
        self.tables.update(auditor.tables)
        require(self.config.nastran_run_mode == 'in_place', 'Only fixed-name reference outputs are permitted.')
        return result

    def reference_run(self, precomputed):
        if not precomputed:
            prepare_reference(self.config, self.data_dir, self.old_deck, self.reference)
            solve_reference(self.config, self.reference)
        else:
            require(csv_rows(self.reference/'reference_status.csv')[0]['status'] == 'PASS',
                    'The just-completed real reference is not accepted.')
        self.deck, self.baseline = native_elastic_roots(self.reference, self.config.q_inf, .6*308.0655)
        require(len({r['subcase'] for r in self.baseline}) == 1, 'Reference must contain only this pressure state.')
        for name in INCLUDES:
            require(file_hash(self.reference/name) == file_hash(self.old_deck/name), 'Frozen include changed.')
        return 'Real MSC 36-point PK/TCUB, 44 elastic coordinates, one physical state'

    def load(self):
        from Nastran.ase_rfa_refinement import native_index
        with np.load(locate_result(self.data_dir/'native_generalized_matrices.npz')) as data:
            self.data = extract_elastic(data)
        d = self.data
        self.m, self.c, self.st = [d[key] for key in ('M_ee', 'C_ee', 'K_ee')]
        self.ks = d['k']
        self.velocity = .6*308.0655
        self.tau = self.deck.aero.cref/(2*self.velocity)
        require(not np.any(self.c), 'Native structural damping is no longer zero.')
        plan = csv_rows(self.data_dir/'mkaero_refinement_plan.csv')
        index = native_index(self.reference/'main_sol145.f06',
            [dict(k_written=float(r['k_written']), role=r['role']) for r in plan], self.reference)
        require(np.array_equal(self.ks, [r['k_written'] for r in index]), '36-point reference k mapping differs.')
        self.tables['native_gaf_index.csv'] = index
        old = read_matrices(self.data_dir/'coupled/native_matrices.op4')
        new = read_matrices(self.reference/'elastic_native.op4')
        require(old['EPHI'].shape == (2,52) and np.array_equal(old['EPHI'][:,50:], np.eye(2))
                and not np.any(old['EPHI'][:,:50]), 'Frozen elevator/command coordinate mapping changed.')
        require(np.linalg.norm(d['Q_edelta']) > 1e-12, 'The frozen elastic elevator coupling is zero.')
        for key,value in zip(('MHH','BHH','KHH'), (self.m,self.c,self.st)):
            require(np.allclose(old[key][6:50,6:50], value, rtol=1e-10, atol=1e-12),
                    'Extracted structure matrix differs from the raw native OP4.')
        phi = old['PHDH'][:-2, 6:50]
        require(new['PHDH'].shape == phi.shape, 'Physical basis DOF mapping differs.')
        transform, _, rank, _ = linalg.lstsq(phi, new['PHDH'], lapack_driver='gelsd')
        alignment = np.linalg.norm(phi@transform-new['PHDH'])/np.linalg.norm(new['PHDH'])
        require(rank == 44 and alignment <= 1e-8, 'Full elastic physical subspace alignment failed.')
        inverse = linalg.solve(transform, np.eye(44))
        rows = [dict(block='PHYSICAL_SUBSPACE', relative_error=float(alignment), rank=int(rank),
                     condition_number=float(np.linalg.cond(transform)), status='PASS')]
        for key, value in zip(('MHH', 'BHH', 'KHH'), (self.m, self.c, self.st)):
            if key == 'BHH' and key not in new:
                require(not np.any(value), 'Purged native damping conflicts with the frozen damping matrix.')
                require(not self.deck.tables_sdamping and all('SDAMPING' not in s.params
                        for s in self.deck.subcases.values()),
                        'Unexpected modal damping in the new reference.')
                rows.append(dict(block=key, relative_error=0., status='PASS',
                    source='MSC_PURGED_ZERO_BLOCK; FROZEN_NATIVE_C_EE_RETAINED'))
                continue
            require(new[key].shape == (44, 44), 'Actual selected modal matrix is not 44 by 44.')
            mapped = inverse.T@new[key]@inverse
            error = np.linalg.norm(mapped-value)/max(np.linalg.norm(value), 1.)
            rows.append(dict(block=key, relative_error=float(error), status='PASS' if error <= 1e-8 else 'FAIL'))
        self.tables['native_coordinate_alignment.csv'] = rows
        for root in self.baseline:
            root['coordinates'] = transform@root['coordinates']
        maximum = 0.
        for i, wave in enumerate(self.ks):
            source = read_matrices(self.data_dir/f'coupled/gaf_{i+1:02d}.op4')['QHH']
            require(source.shape == (52,52) and np.isfinite(source).all() and not np.any(source[:,51]),
                    'Frozen raw GAF shape, finiteness or command column changed.')
            require(np.allclose(source[6:50,6:50], d['Q_ee'][i], rtol=1e-8, atol=1e-12) and
                    np.allclose(source[6:50,50:51], d['Q_edelta'][i], rtol=1e-8, atol=1e-12),
                    'Extracted EE/elevator GAF differs from the original raw OP4.')
            q = read_matrices(self.reference/f'gaf_{i+1:02d}.op4')['QHH']
            require(q.shape == (44, 44), 'New reference GAF is not the original 44-mode subset.')
            error = np.linalg.norm(inverse.T@q@inverse-d['Q_ee'][i])/max(np.linalg.norm(d['Q_ee'][i]), 1e-30)
            maximum = max(maximum, error)
            rows.append(dict(block='QEE', k=float(wave), relative_error=float(error),
                status='PASS' if error <= 1e-6 else 'FAIL'))
        self.tables['native_coordinate_alignment.csv'] = rows
        require(all(r['status'] == 'PASS' for r in rows), 'New reference modal/GAF consistency failed.')
        self.tables['native_matrix_audit.csv'] = [matrix_audit(k, d[k], self.data_dir/'native_generalized_matrices.npz',
            symmetric=True) for k in ('M_ee', 'C_ee', 'K_ee')]
        self.tables['elastic_mode_mapping.csv'] = [dict(original_mode=i+7, elastic_index=i,
            frequency_hz=float(np.sqrt(self.st[i, i]/self.m[i, i])/(2*np.pi)), generalized_mass=self.m[i, i])
            for i in range(44)]
        self.original = lambda k: (self.qr(k)+1j*k*self.qi(k))
        self.qr = CubicSpline(self.ks, d['Q_ee'].real, axis=0, bc_type='natural')
        self.qi = CubicSpline(self.ks, d['Q_ee'].imag/self.ks[:, None, None], axis=0, bc_type='natural')
        audit = []
        for row in self.baseline:
            seed = complex(row['eigenvalue_real'], row['eigenvalue_imag'])
            result = pk_root(seed, row['coordinates'], self.original, self.m, self.c, self.st, self.config.q_inf, self.tau)
            errors = pole_errors(seed, result['pole'], weighted_mac(row['coordinates'], result['vector'], self.m))
            near = errors['reason'] == 'GROWTH_SIGN_UNRESOLVED'
            audit.append(dict(native_branch=row['branch'], operator_residual=result['residual'],
                growth_status='UNRESOLVED_NEAR_ZERO' if near else 'RESOLVED_ORIGINAL_SIGN',
                native_lambda_real=seed.real, numerical_lambda_real=result['pole'].real, **errors))
        self.tables['native_pk_operator_comparison.csv'] = audit
        require(all(r['status'] == 'PASS' or (r['reason'] == 'GROWTH_SIGN_UNRESOLVED' and
            r['operator_residual'] <= 1e-6) for r in audit), 'New reference TCUB operator does not reproduce native roots.')
        selected = np.flatnonzero((self.ks >= self.settings['k_min']-1e-10) & (self.ks <= self.settings['k_max']+1e-10))
        self.waves = self.ks[selected]
        self.samples = np.concatenate([d['Q_ee'][selected], d['Q_edelta'][selected]], axis=2)
        self.groups = {role: np.array([j for j,i in enumerate(selected) if plan[i]['role'] == role], int)
                       for role in ('TRAIN', 'OLD_HOLDOUT', 'NEW_BLIND')}
        require([len(self.groups[r]) for r in self.groups] == [10, 1, 3], 'The frozen band split changed.')
        self.tables['elastic_frequency_band.csv'] = [dict(k=float(k), role=plan[i]['role'], included=i in selected,
            reason='TARGET_ELASTIC_BAND' if i in selected else 'DIAGNOSTIC_ONLY_OUTSIDE_ELASTIC_BAND')
            for i,k in enumerate(self.ks)]
        np.savez_compressed(plot_path(self.target/'elastic_native_matrices.npz'), **d, original_modes=np.arange(7, 51))
        return f'44-coordinate physical alignment {alignment:.3g}; maximum native GAF difference {maximum:.3g}'

    def fit(self):
        projection = MinimumStateFit(self.waves, self.samples, self.groups['TRAIN'], self.fit_settings)
        self.tables['minimum_state_normalization.csv'] = [dict(block='EE' if i == 0 else 'ELEVATOR',
            real_scale=b['normalization'][0], imaginary_scale=b['normalization'][1],
            frequency_weighting=self.fit_settings['frequency_weighting'], data_source='TRAIN_ONLY')
            for i,b in enumerate(projection.blocks)]
        for count in self.settings['denominator_counts']:
            self.tables.setdefault('minimum_state_rank_capacity.csv', []).append(projection.capacity_audit(count))
            print(f'Minimum-State {count}: joint EE/elevator training, independent tests untouched', flush=True)
            model, info, history = projection.optimize(count)
            prediction = evaluate(model, 1j*self.waves)
            summaries = []
            for role, indices in self.groups.items():
                summary, points = elastic_residual(self.waves, self.samples, prediction, self.fit_settings, indices, role)
                summaries += summary
                self.tables.setdefault('minimum_state_fit_summary.csv', []).extend(dict(root_count=count, **r) for r in summary)
                self.tables.setdefault('minimum_state_frequency_residual.csv', []).extend(dict(root_count=count, **r) for r in points)
            passed = all(r['status'] == 'PASS' for r in summaries)
            if passed:
                full = MinimumStateFit(self.waves, self.samples, np.arange(len(self.waves)), self.fit_settings)
                model, info = full.alternate(model['beta'], model['D'].copy(), 100)
                summary, points = elastic_residual(self.waves, self.samples, evaluate(model, 1j*self.waves),
                    self.fit_settings, np.arange(len(self.waves)), 'ALL_REFIT')
                passed &= all(r['status'] == 'PASS' for r in summary)
                self.tables['minimum_state_fit_summary.csv'] += [dict(root_count=count, **r) for r in summary]
                self.tables['minimum_state_frequency_residual.csv'] += [dict(root_count=count, **r) for r in points]
            self.candidates.append(dict(count=count, model=model, fit_pass=passed))
            item = dict(denominator_root_count=count, aerodynamic_state_count=count, full_state_count=90+count,
                condition_number=info['condition_number'], objective=info['objective'],
                independent_fit_status='PASS' if passed else 'FAIL',
                maximum_point_error=max(r['maximum_point_relative_residual'] for r in summaries))
            for row in summaries:
                item[f'{row["phase"]}_{row["block"]}_{row["part"]}_rms'] = row['normalized_rms']
            self.tables.setdefault('minimum_state_candidate_summary.csv', []).append(item)
            self.tables.setdefault('minimum_state_optimizer_history.csv', []).extend(history)
            np.savez_compressed(plot_path(self.target/f'minimum_state_candidate_{count}.npz'), **model,
                fit_pass=passed, ELASTIC_ASE_STATE_SPACE_VALIDATED=False, original_modes=np.arange(7, 51))
            self.finish()
        require(any(r['fit_pass'] for r in self.candidates), 'All finite MS orders failed independent frequency gates; stop, do not increase roots.')
        return 'Independent EE and elevator real/imaginary gates passed'

    def closures(self):
        for candidate in self.candidates:
            if not candidate['fit_pass']:
                continue
            model = candidate['model']
            fitted = lambda k: evaluate(model, [1j*k])[0, :, :44]
            comparisons, _ = close_pk(self.baseline, self.original, fitted, self.m, self.c, self.st, self.config.q_inf, self.tau)
            self.tables.setdefault('minimum_state_pk_comparison.csv', []).extend(dict(root_count=candidate['count'], **r) for r in comparisons)
            if not all(r['status'] == 'PASS' and self.waves[0] <= r['k'] <= self.waves[-1] for r in comparisons):
                continue
            self.checks['elastic_ms_pk'] = dict(status='PASS', reason=f'44 branches; {candidate["count"]} MS states')
            a, b, effective, info = realize(self.m, self.c, self.st, model, self.config.q_inf, self.tau, self.parameters)
            closure = realization_closure(a, b, effective, self.m, self.c, self.st, model,
                self.ks, self.config.q_inf, self.tau, self.parameters)
            self.tables.setdefault('minimum_state_realization_closure.csv', []).extend(dict(root_count=candidate['count'], **r) for r in closure)
            if info['linear_solve_relative_residual'] > 1e-10 or not all(r['status'] == 'PASS' for r in closure):
                continue
            self.checks['state_space_realization'] = dict(status='PASS', reason=str(info))
            matches, extra = state_pole_audit(a, self.baseline, self.m, self.st, self.parameters)
            self.tables.setdefault('minimum_state_pole_comparison.csv', []).extend(dict(root_count=candidate['count'], **r) for r in matches)
            self.tables.setdefault('minimum_state_additional_poles.csv', []).extend(dict(root_count=candidate['count'], **r) for r in extra)
            if all(r['status'] == 'PASS' for r in matches) and not any(r['status'].startswith('FAIL') for r in extra):
                self.checks['state_space_poles'] = dict(status='PASS', reason=f'{len(a)} states; all required poles')
                self.result = dict(A=a, B=b, M_ee=self.m, C_ee=self.c, K_ee=self.st, **model,
                    original_modes=np.arange(7, 51), q_pa=self.config.q_inf, tau_s=self.tau,
                    actuator_parameter_source='VERIFICATION_ONLY', CONTROL_PARAMETERS_PRELIMINARY=True)
                return
        name = ('elastic_ms_pk' if 'elastic_ms_pk' not in self.checks else
                'state_space_realization' if 'state_space_realization' not in self.checks else 'state_space_poles')
        self.checks[name] = dict(status='FAIL', reason='No independently passed candidate satisfies this closure gate')

    def finish(self):
        frozen = self.checks.get('source_files_unchanged', {}).get('status') == 'PASS'
        fit = frozen and all(self.checks.get(k, {}).get('status') == 'PASS' for k in STAGES[:4])
        pk = fit and self.checks.get('elastic_ms_pk', {}).get('status') == 'PASS'
        valid = all(self.checks.get(k, {}).get('status') == 'PASS' for k in STAGES)
        flags = dict(MS_FREQUENCY_MODEL_VALIDATED=str(fit).upper(), ELASTIC_MS_PK_VALIDATED=str(pk).upper(),
                     ELASTIC_ASE_STATE_SPACE_VALIDATED=str(valid).upper())
        rows = [dict(check=k, **self.checks.get(k, dict(status='NOT_RUN', reason='Prerequisite not passed')), **flags) for k in STAGES]
        self.tables['minimum_state_validation_summary.csv'] = rows
        for name, data in self.tables.items():
            write_csv(self.target/name, data)
        for name in TABLES:
            if name not in self.tables:
                write_csv(self.target/name, [dict(status='NOT_RUN', reason='Prerequisite not passed')])
        lines = ['# MA37 44阶弹性 Minimum-State 验证', '',
            'Mach=0.6，q=8971.365 Pa。新的36点真实MSC参考为本轮唯一主参考。',
            '保持原第7～50阶归一化和顺序；刚体根只作诊断，不代替纵向飞行动力学。',
            '采用 Karpel 因子化 D(pI+diag(beta))^-1 E p，每个根对应一个标量气动状态。',
            '依据：NASA TP-2776，第3.3/4.3.3节：https://ntrs.nasa.gov/citations/19880015239', '',
            *[f'- {k}={v}' for k,v in flags.items()], '', '|阶段|状态|证据或原因|', '|---|---|---|']
        lines += [f'|{r["check"]}|{r["status"]}|{r["reason"]}|' for r in rows]
        if self.candidates:
            lines += ['', '## 候选比较',
                'RMS门槛1%，正常幅值点门槛5%；训练权重和根优化不读取留出或盲检GAF。',
                '频带1.044217～14.334520，共10训练、1原留出、3盲检点。',
                '|分母根/气动状态|总状态|训练EE实/虚|训练控制实/虚|留出EE实/虚|留出控制实/虚|盲检EE实/虚|盲检控制实/虚|',
                '|---|---|---|---|---|---|---|---|']
            for row in self.tables['minimum_state_candidate_summary.csv']:
                values = [f'{row[f"{phase}_{block}_real_rms"]:.3%}/{row[f"{phase}_{block}_imag_rms"]:.3%}'
                    for phase in ('TRAIN', 'OLD_HOLDOUT', 'NEW_BLIND') for block in ('EE', 'ELEVATOR')]
                lines.append(f'|{row["denominator_root_count"]}|{row["full_state_count"]}|'+'|'.join(values)+'|')
            if not fit:
                lines += ['', '预先规定的4～12气动状态候选未通过独立门禁。停止增加分母根，后续仅评估其他频域辨识方法。',
                          '这不是证明所有Minimum-State数学形式均不适用；本轮不进入控制器设计。']
        if 'minimum_state_rank_capacity.csv' in self.tables:
            last = self.tables['minimum_state_rank_capacity.csv'][-1]
            lines += ['', '## 训练集输出秩容量',
                '将自由二阶多项式投影消去后，对块归一化训练残差作奇异值分解。所有气动滞后项的输出属于D的列空间。',
                f'{last["aerodynamic_state_count"]}气动状态下，训练目标的理想秩逼近下界为'
                f'{last["training_objective_lower_bound"]:.8g}，四组RMS同时≤1%的必要上限为'
                f'{last["necessary_objective_limit"]:.8g}。',
                f'同一共享D形式达到该必要条件至少需要输出秩{last["necessary_output_rank"]}；'
                '这不是保证通过留出验收的充分条件，也不是授权继续增加根数。',
                '因此本轮失败不只来自可能的局部优化停滞；仍保持12根上限并停止建模推进。']
        lines += ['', '## 边界',
            '近零增长率保留原符号并标记UNRESOLVED_NEAR_ZERO，不能据此声称稳定或不稳定。',
            '执行机构20 Hz、阻尼比0.7、增益1为VERIFICATION_ONLY。',
            '未新增结构阻尼、控制器、ROM、SOL146、DOE或Mach扫描。',
            '只有全部门禁通过才导出命名为elastic_ase_minimum_state的已验证模型。', '']
        write_result_text(self.target/'minimum_state_report.md', '\n'.join(lines), encoding='utf-8')
        if valid and hasattr(self, 'result'):
            from scipy.io import savemat
            data = dict(self.result, ELASTIC_ASE_STATE_SPACE_VALIDATED=True)
            np.savez_compressed(plot_path(self.target/'elastic_ase_minimum_state.npz'), **data)
            savemat(self.target/'elastic_ase_minimum_state.mat', data)
            r = len(self.result['beta'])
            write_csv(self.target/'minimum_state_state_index.csv', [dict(index=i,
                state=('ELASTIC_DISPLACEMENT' if i < 44 else 'ELASTIC_VELOCITY' if i < 88 else
                    'MS_AERODYNAMIC_STATE' if i < 88+r else 'ELEVATOR_POSITION' if i == 88+r else 'ELEVATOR_RATE'),
                original_mode=7+i%44 if i < 88 else None) for i in range(90+r)])
        return dict(output_dir=str(self.target), **{k:v == 'TRUE' for k,v in flags.items()})


@output_entry
def run_minimum_state(config, *, run_requested=False, reference_precomputed=False):
    audit = MinimumStateAudit(config)
    protected = (audit.source, audit.data_dir, audit.old_deck,
        config.base_dir/'output/MA37_ase_state_space/elastic_only',
        config.base_dir/'output/MA37_ase_state_space/rfa_conversion_diagnostics',
        config.base_dir/'output/MA37_ase_state_space/rfa_frequency_refinement',
        config.base_dir/'output/MA37_ase_state_space/weighted_roger_diagnostics')
    require(not audit.target.is_symlink() and all(not audit.target.is_relative_to(p.resolve())
        and not p.resolve().is_relative_to(audit.target) for p in protected), 'Output overlaps protected evidence.')
    audit.target.mkdir(parents=True, exist_ok=True)
    with _solver_output_lock(audit.target, 'ase_elastic_minimum_state'):
        for name in MANAGED:
            p = audit.target/name
            require(not p.is_symlink() and p.resolve().is_relative_to(audit.target), 'Unsafe managed output.')
            unlink_result(p, missing_ok=True)
        audit.finish()
        before = {}
        for name in ('ase_state_space.npz', 'ase_state_space.mat'):
            p = config.base_dir/'output/MA37_ase_state_space'/name
            if result_is_file(p):
                pass
        try:
            good = audit.check('frozen_evidence', audit.frozen)
            if good and not run_requested:
                prepare_reference(config, audit.data_dir, audit.old_deck, audit.reference)
            elif good:
                good = audit.check('reference_36', lambda: audit.reference_run(reference_precomputed))
                if good:
                    good = audit.check('native_coordinate_alignment', audit.load)
                if good and audit.check('independent_ms_fit', audit.fit):
                    try:
                        audit.closures()
                    except Exception as error:
                        audit.checks['elastic_ms_pk'] = dict(status='FAIL', reason=str(error))
        finally:
            after = {p: file_hash(p) if result_is_file(p) else None for p in before}
            audit.tables['evidence_manifest.csv'] = [dict(file=str(p), sha256_before=h, sha256_after=after[p],
                status='PASS' if h == after[p] else 'FAIL') for p,h in before.items()]
            audit.check('source_files_unchanged', lambda: require(before == after, 'Protected source changed')
                        or f'{len(before)} protected files unchanged')
        return audit.finish()
