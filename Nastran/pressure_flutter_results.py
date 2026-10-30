"""Evidence and curves for the single-Mach pressure scan."""

import json
from pathlib import Path

import numpy as np

from Nastran.wide_mach_execution import checkpoint
from Nastran.wide_mach_execution_results import root_table
from Nastran.wide_mach_results import write_table
from Nastran.wide_mach_native import name_for_mach


def plot_curves(analysis, rows, ranked, reference, *, mach=4., path_label='US1976', fixed_velocity=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for pressure, frequency, name in ((False, False, 'V_g'), (True, False, 'q_g'),
            (False, True, 'V_f'), (True, True, 'q_f')):
        if fixed_velocity and not pressure:
            continue
        fig, axes = plt.subplots(5, 2, figsize=(13, 16), constrained_layout=True)
        for ax, rank in zip(axes.flat, ranked):
            group = sorted([r for r in rows if r.get('matched_branch_id') == rank['matched_branch_id']
                ], key=lambda r: r['dynamic_pressure_pa'])
            x = np.array([r['dynamic_pressure_pa']/1000 if pressure else r['velocity_m_s'] for r in group])
            y = np.array([(r['frequency_hz'] if frequency else r['nastran_damping_g'])
                if r['root_type'] == 'oscillatory' else np.nan for r in group])
            uncertain = np.array([not r.get('match_unique', True) for r in group]) if fixed_velocity else np.zeros(len(group), dtype=bool)
            ax.plot(x, np.where(uncertain, np.nan, y), '.-', lw=1.1, ms=4, color='#2166ac')
            if uncertain.any():
                ax.scatter(x[uncertain], y[uncertain], marker='x', color='#2166ac', s=24, zorder=5)
            positive = [i for i, r in enumerate(group) if r['root_type'] == 'oscillatory' and r['eigenvalue_real'] > r['sigma_tolerance']
                and r['nastran_damping_g'] > r['g_tolerance']]
            if positive:
                ax.scatter(x[positive], y[positive], color='#c53929', s=22, zorder=4, label='Resolved growth')
            if len(x) > 1:
                i = len(x)//2
                if not uncertain[i-1:i+1].any():
                    ax.annotate('', xy=(x[i], y[i]), xytext=(x[i-1], y[i-1]),
                        arrowprops=dict(arrowstyle='->', color='#111111', lw=1.1))
            if not frequency:
                ax.axhline(0., color='.5', lw=.8)
                ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 3))
            if reference:
                r = reference[0]
                ax.axvline(r['dynamic_pressure_pa']/1000 if pressure else r['velocity_m_s'],
                    color='#999999', ls='--', lw=.7, label='30 km reference coordinate')
            ax.set_title(f'#{rank["activity_rank"]}: branch {rank["matched_branch_id"]} / seed SOL103 mode {rank["source_mode_id"]}', fontsize=10)
            ax.set_xlabel('q [kPa]' if pressure else 'V [m/s]; connected in increasing q order')
            ax.set_ylabel('f [Hz]' if frequency else 'Native g (positive = growth)')
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(ranked):]:
            ax.axis('off')
        if fixed_velocity:
            fig.get_layout_engine().set(rect=(0., 0., 1., .95))
        fig.suptitle(f'MA37 / Mach {mach:g} / {path_label} / current 44 elastic modes\n'
            'Top 10 damping-active elastic lineages; arrows indicate increasing dynamic pressure',
            fontsize=13, **({'y': .99} if fixed_velocity else {}))
        fig.savefig(analysis/('top10_'+name+'.png'), dpi=150)
        plt.close(fig)


def plot_qg_overlays(analysis, rows, modes, ranked, *, mach=4., path_label='US1976', highlight=(12, 20), show_unresolved=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    branches = sorted(modes, key=lambda r: r['matched_branch_id'])
    palette = [plt.get_cmap(name)(i) for name in ('tab20', 'tab20b', 'tab20c') for i in range(20)]
    colors = {r['matched_branch_id']: palette[i] for i, r in enumerate(branches)}
    colors.update({12: '#762a83', 20: '#d55e00'})
    styles = {r['matched_branch_id']: ('-', '--', '-.', ':')[i//12 % 4] for i, r in enumerate(branches)}
    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9, 'svg.fonttype': 'none', 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False}
    with plt.rc_context(style):
        for selection, name, title in ((ranked, 'top10_q_g_overlay',
                'Top 10 damping-active elastic branches'), (branches, 'all44_q_g_overlay',
                f'All {len(branches)} elastic-related branches')):
            dense = len(selection) > 10
            fig, ax = plt.subplots(figsize=(8.2, 6.9 if dense else 5.4))
            fig.subplots_adjust(left=.12, right=.98, top=.87, bottom=.36 if dense else .26)
            handles = []
            for item in selection:
                branch = item['matched_branch_id']
                group = sorted([r for r in rows if r.get('matched_branch_id') == branch],
                    key=lambda r: r['dynamic_pressure_pa'])
                x = [r['dynamic_pressure_pa']/1000 for r in group]
                y = [r['nastran_damping_g'] if r['root_type'] == 'oscillatory' else np.nan for r in group]
                uncertain = np.array([not r.get('match_unique', True) for r in group]) if show_unresolved else np.zeros(len(group), dtype=bool)
                # B11 is connected for visual guidance; crosses retain its unresolved identity.
                line_y = y if show_unresolved and branch == 11 else np.where(uncertain, np.nan, y)
                line, = ax.plot(x, line_y, color=colors[branch],
                    lw=1.8 if branch in highlight else 1.,
                    ls=styles[branch],
                    alpha=1. if branch in highlight else .85,
                    zorder=4 if branch in highlight else 2,
                    label=f'B{branch} (M{item["source_mode_id"]})')
                handles.append(line)
                if uncertain.any():
                    ax.scatter(np.asarray(x)[uncertain], np.asarray(y)[uncertain], marker='x',
                        color=colors[branch], s=18, zorder=5)
            ax.axhline(0., color='#333333', lw=.8, zorder=1)
            ax.set_xlabel('Dynamic pressure, q [kPa]')
            ax.set_ylabel('Native g (positive = growth)')
            ax.set_xlim(left=0.)
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
            ax.grid(alpha=.18)
            fig.suptitle(title+f'\nMach {mach:g} / {path_label} / 6 rigid + 44 elastic MASS modes', fontsize=11)
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, .055),
                ncol=6 if dense else 5, fontsize=7.5 if dense else 8.,
                handlelength=2.4, columnspacing=1.1,
                title='B: tracked branch; M: initial SOL103 mode', title_fontsize=8.)
            emphasis = ', '.join(f'B{b}' for b in highlight) or 'none'
            note = 'Each colour identifies one branch; thicker lines: '+emphasis+'.'
            if show_unresolved:
                note += '\nCrosses: unresolved identity; B11 is connected for visual guidance only.'
            fig.text(.53, .015 if show_unresolved else .025, note,
                ha='center', fontsize=8.)
            fig.savefig(analysis/(name+'.png'), dpi=300)
            fig.savefig(analysis/(name+'.svg'))
            plt.close(fig)


def publish(root, config, result, rows, modes, ranked, approaches, boundaries, reference):
    root = Path(root)
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    coarse = result.get('scan_strategy') == 'coarse'
    mach = result.get('mach', 4.)
    mach_dir = name_for_mach(mach)
    path_label = 'fixed V / variable density' if coarse else 'US1976'
    highlight = tuple(r['matched_branch_id'] for r in ranked if r['resolved_positive_records'])[:2] if coarse else (12, 20)
    result['accepted_pressure_points_pa'] = sorted({r['dynamic_pressure_pa'] for r in rows})
    result.setdefault('base_scan_status', 'INCOMPLETE_NOT_EVALUATED')
    result['tracking_status'] = result.get('scan_conclusion', 'NOT_RUN_BASE_SCAN_INCOMPLETE')
    if result.get('status') == 'FAIL' and result.get('scratch_directory'):
        from Nastran.pressure_flutter_io import check_allocations, failure_details
        directory = root/mach_dir/result['pilot_case_name']
        details = failure_details(directory)
        if details:
            result['native_io_failure'] = details
            state = result['jobs'].get(mach_dir+'/'+result['pilot_case_name'], {})
            try:
                state['scratch_allocation'] = check_allocations(directory, Path(result['scratch_directory']))
            except (ValueError, OSError) as error:
                state['scratch_allocation'] = dict(status='FAIL', error=str(error))
    scalar_roots = root_table(rows)
    for scalar, original in zip(scalar_roots, rows):
        scalar.update(source_mode_id=original.get('source_mode_id'), elastic_lineage=original.get('elastic_lineage'),
            geopotential_altitude_m=original.get('geopotential_altitude_m'),
            temperature_k=original.get('temperature_k'), pressure_pa=original.get('pressure_pa'),
            raw_g=original.get('raw_g'), resolved_growth=original['root_type'] == 'oscillatory' and
                original['eigenvalue_real'] > original['sigma_tolerance'] and
                original['nastran_damping_g'] > original['g_tolerance'])
    participation = []
    for rank in ranked:
        group = [r for r in rows if r.get('matched_branch_id') == rank['matched_branch_id']
            and r['root_type'] == 'oscillatory' and r.get('coefficients') is not None]
        if group:
            worst = max(group, key=lambda r: r['nastran_damping_g'])
            weights = abs(worst['coefficients'])**2
            for mode in np.argsort(weights)[::-1][:6]:
                participation.append(dict(activity_rank=rank['activity_rank'], branch_id=rank['matched_branch_id'],
                    q_pa=worst['dynamic_pressure_pa'], sol103_mode_id=int(mode)+1, mass_coordinate_fraction=weights[mode]))
    critical_participation = []
    for boundary in boundaries:
        if boundary['status'] not in ('BRACKETED', 'COARSE_CROSSING'):
            continue
        native_q = boundary['display_q_pa'] if boundary['status'] == 'COARSE_CROSSING' else boundary['q_estimate_pa']
        selected = [r for r in rows if r.get('matched_branch_id') == boundary['matched_branch_id']
            and r['subcase'] == boundary.get('final_subcase') and r.get('coefficients') is not None
            and np.isclose(r['dynamic_pressure_pa'], native_q, rtol=1e-10)
            and Path(r['native_op2']).resolve() == Path(boundary['native_op2']).resolve()]
        if len(selected) != 1:
            raise ValueError('Confirmed critical point lacks a unique common-MASS vector for publication.')
        weights = abs(selected[0]['coefficients'])**2
        weights /= weights.sum()
        for mode in np.argsort(weights)[::-1]:
            critical_participation.append(dict(branch_id=boundary['matched_branch_id'],
                q_pa=native_q, frequency_hz=boundary['frequency_hz'],
                subcase=boundary['final_subcase'], sol103_mode_id=int(mode)+1,
                mass_coordinate_fraction=weights[mode]))
    tables = dict(native_flutter_roots=scalar_roots, elastic_44_branch_checks=modes,
        top10_active_elastic_branches=ranked, frequency_approaches=approaches,
        candidate_brackets=[{k: v for k, v in b.items() if k not in ('history', 'physical_check')} for b in boundaries],
        candidate_refinement_history=[dict(candidate=i, **h) for i, b in enumerate(boundaries) for h in b.get('history', [])],
        modal_participation=participation, critical_modal_participation=critical_participation,
        native_task_status=[dict(case=k, **v) for k, v in result['jobs'].items()],
        flight_points=result.get('planned_flight_points', []), reference_30km_roots=root_table(reference))
    if coarse:
        tables['display_modal_participation'] = tables.pop('critical_modal_participation')
        tables.pop('candidate_refinement_history')
        tables.pop('reference_30km_roots')
    for name, values in tables.items():
        write_table(analysis/(name+'.csv'), values)
    have = np.array([r.get('coefficients') is not None for r in rows], bool)
    coords = np.array([r['coefficients'] if r.get('coefficients') is not None else np.zeros(50, complex)
        for r in rows], complex).reshape((-1, 50))
    np.savez_compressed(analysis/'native_root_coordinates.npz', coefficients=coords,
        vector_available=have, mode_ids=np.arange(1, 51))
    if ranked:
        plot_curves(analysis, rows, ranked, reference, mach=mach, path_label=path_label, fixed_velocity=coarse)
        plot_qg_overlays(analysis, rows, modes, ranked, mach=mach, path_label=path_label,
            highlight=highlight, show_unresolved=coarse)
    result.update(config_path=str(config.config_path), native_root_records=len(rows),
        top10_active_elastic_branches=ranked, candidate_boundaries=boundaries,
        significant_frequency_approach_pairs=sum(a['approach_flag'] == 'APPROACH_REQUIRES_INSPECTION' for a in approaches))
    result['gui'] = (dict(bdf=str(Path(result['final_directory'])/'main_sol145.bdf'),
        op2=str(Path(result['final_directory'])/'main_sol145.op2'), subcase=result.get('final_subcase'),
        matched_branch_id=result.get('selected_branch_id')) if result.get('final_directory') else None)
    if result['gui']:
        selected = [r for r in rows if r.get('matched_branch_id') == result.get('selected_branch_id')
            and r['root_type'] == 'oscillatory' and r['subcase'] == result.get('final_subcase')
            and Path(r['native_op2']).resolve() == Path(result['gui']['op2']).resolve()]
        if len(selected) == 1:
            chosen = selected[0]
            result['gui'].update(native_point=chosen['branch'],
                native_vector_ordinal=chosen.get('native_vector_ordinal'), frequency_hz=chosen['frequency_hz'],
                nastran_damping_g=chosen['nastran_damping_g'], growth_rate_1_s=chosen['eigenvalue_real'])
    if result.get('numerical_status') == 'PASS':
        result['overall_stability_status'] = ('GROWING_ROOTS_PRESENT' if result.get('positive_real_root_records', 0)
            or result.get('positive_elastic_lineage_records', 0) or result.get('positive_rigid_oscillatory_records', 0)
            else 'NO_RESOLVED_GROWTH_AT_SAMPLED_POINTS')
    title = f'# 最新23.489 t整机：Ma{mach:g}固定速度变密度稀疏动压扫描' if coarse else '# 最新23.489 t整机：Ma4标准大气匹配动压探底'
    lines = [title, '',
        f'任务状态：{result["status"]}；数值验收：{result["numerical_status"]}。',
        f'经典弹性颤振：{result["elastic_flutter_status"]}；刚弹耦合：{result["coupled_flutter_status"]}。',
        f'本次入口模式：{"纯后处理" if result.get("postprocess_only") else "原生运行" if result.get("run_requested") else "准备"}。',
        f'当前实际求解器调用{result["solver_calls"]}次；只读复用动压点{result["reused_pressure_points"]}个。',
        f'最终算例：{result.get("final_case")}；子工况：{result.get("final_subcase")}。',
        f'I/O恢复：{result.get("io_recovery_status", "NOT_RUN")}；先导：{result.get("pilot_case_name")}。',
        f'专用scratch：{result.get("scratch_directory")}；预检：'+
            str(result.get('scratch_preflight', {}).get('status', 'NOT_RUN') if coarse else result.get('scratch_preflight', {}))+'。',
        (f'此前中断算例保留于{result.get("previous_failed_case", {}).get("case", "无")}，未用于本次结果。'
            if coarse else f'历史失败：{result.get("previous_failed_case", {})}。'),
        ('原生I/O失败：'+str(result.get('native_io_failure', '未检出'))+'。'
            if coarse else f'本次原生I/O失败详情：{result.get("native_io_failure", {})}。'), '',
        '## 分析口径', '',
        '采用最新带蒙皮内部板修订结构，材料积分质量23,489.480352 kg；自由—自由、未变形、无预应力。',
        (f'Ma={mach:g}，V={result.get("fixed_velocity_m_s")} m/s固定，rho=2q/V²；不匹配真实大气，高度、温度和大气静压不适用。'
            if coarse else 'Ma=4，US1976标准大气匹配，计划q=1～400 kPa；50阶MASS含6刚体和44弹性，SHFSCL=8.0。'),
        '7296个ZONA51气动box仅覆盖翼面；机身无非定常气动网格。零结构阻尼，PK TCUB／EPS=1e-5。',
        ('15个基础工况覆盖q=1～400 kPa；50阶MASS含6刚体和44弹性，SHFSCL=8.0。同速不同密度保留为独立工况。'
            if coarse else '按q递增连接曲线；V随标准大气层变化不单调，等温层同V不同q不是重复工况。'),
        ('仅复用Ma4的k采样位置，Ma3气动力及根均重新计算；未复用Ma4动态结果。'
            if coarse else '旧33.871 t固定密度任务仅为历史参考，不能用其与本次差值单独归因于结构修改。'),
        ('只开展有限身份/增长支持补点，目标4个实际增长采样点、总预算8点；不开展1%括区细化或临界估计点原生求解。'
            if coarse else '旧30 km参考点保留原精确值，只作参考标记；未混入标准大气补点或细化。'), '',
        '## 完成范围与结论', '']
    if result.get('base_scan_status') != 'PASS':
        lines.append(f'{result.get("base_pressure_count", 25)}个基础工况尚未全部验收；当前不发布1～400 kPa完整颤振结论。')
        lines.append('本次已验收采样动压（Pa）：'+str(result['accepted_pressure_points_pa'])+'；不等同于已验证连续边界。')
        lines.append('连续跟踪状态：'+result['tracking_status']+'。')
    else:
        lines += [f'44条弹性源分支覆盖：{result.get("elastic_lineage_coverage_status")}；'
            f'已评价动压点：{result.get("pressure_state_count")}。',
            ('本次为固定Mach和固定速度下的等效密度参数扫描，结论不对应一条实际大气飞行轨迹。'
                if coarse else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE仅表示当前44阶弹性截断和本线性模型的检查范围内未检出可信过零，'
                    '不代表真实飞行器不存在颤振，也不代表全部根稳定。'),
            f'弹性源分支明确正增长记录：{result.get("positive_elastic_lineage_records", 0)}；'
            f'刚体振荡正增长记录：{result.get("positive_rigid_oscillatory_records", 0)}；'
            f'正实根记录：{result.get("positive_real_root_records", 0)}。',
            '存在正增长根时不宣称整机渐近稳定。原始g>0与超过既有数值分辨尺度的可信正增长分别记录。']
    if coarse and result.get('base_scan_status') == 'PASS':
        confirmed = [b for b in boundaries if b['status'] == 'COARSE_CROSSING']
        if confirmed:
            labels = '、'.join(str(b['matched_branch_id']) for b in confirmed)
            lines += ['', f'已在弹性相关分支{labels}上检出身份连续、原生g与增长率同时由负转正的振荡失稳，形成可信粗过零括区。']
        elif result.get('elastic_flutter_status') == 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE':
            lines += ['', '在已完成的1～400 kPa采样范围内未检出可信经典弹性颤振过零。']
        if result.get('unresolved_elastic_intervals'):
            lines += ['仍有弹性区间的个体分支身份未确认；已确认的独立分支过零不作为整机首个颤振边界。']
        lines += ['以下频率和模态份额均取粗括区上端的实际原生工况；动压估计值仅作线性插值。', '']
    for boundary in boundaries:
        lines.append(f'- 分支{boundary["matched_branch_id"]}：{boundary["status"]}；'
            f'{boundary.get("physical_classification")}；q估计={boundary.get("q_estimate_pa")} Pa；'
            f'括区={boundary.get("q_lower_pa")}～{boundary.get("q_upper_pa")} Pa；'
            f'首个边界身份={boundary.get("first_boundary_status")}。')
        if boundary['status'] == 'BRACKETED':
            lines += [f'  临界估计工况：几何高度{boundary.get("altitude_m")} m，'
                f'密度{boundary["density_kg_m3"]} kg/m³，速度{boundary["velocity_m_s"]} m/s，'
                f'频率{boundary["frequency_hz"]} Hz；括区相对宽度{100*boundary["bracket_relative_width"]:.6g}%。',
                f'  两端原生g：{boundary["lower_g"]}／{boundary["upper_g"]}；'
                f'两端增长率：{boundary["lower_growth_s_inverse"]}／{boundary["upper_growth_s_inverse"]} s^-1。',
                f'  临界估计点实际原生g={boundary["native_damping_g"]}，'
                f'增长率={boundary["native_growth_s_inverse"]} s^-1；不将估计点强制写成g=0。']
            parts = [p for p in critical_participation if p['branch_id'] == boundary['matched_branch_id']
                and p['mass_coordinate_fraction'] > 1e-12][:6]
            lines.append('  临界复振型主要MASS坐标份额：'+', '.join(
                f'模态{p["sol103_mode_id"]}={100*p["mass_coordinate_fraction"]:.6g}%' for p in parts)+'。')
        elif coarse and boundary['status'] in ('COARSE_CROSSING', 'UNRESOLVED_CROSSING'):
            lines += [f'  粗括区两端原生g：{boundary["lower_g"]}／{boundary["upper_g"]}；'
                f'增长率：{boundary["lower_growth_s_inverse"]}／{boundary["upper_growth_s_inverse"]} s^-1。',
                f'  括区相对宽度{100*boundary["bracket_relative_width"]:.6g}%；q估计仅为插值，未在估计点求解，不代表1%边界。',
                f'  展示上端实际q={boundary["display_q_pa"]} Pa，f={boundary["frequency_hz"]} Hz，'
                f'g={boundary["native_damping_g"]}，密度{boundary["density_kg_m3"]} kg/m³。']
            parts = [p for p in critical_participation if p['branch_id'] == boundary['matched_branch_id']][:6]
            if parts:
                lines.append('  过零上端原生复振型MASS坐标份额：'+', '.join(
                    f'模态{p["sol103_mode_id"]}={100*p["mass_coordinate_fraction"]:.6g}%' for p in parts)+'。')
    if coarse:
        lines += [f'有限补点：{result.get("coarse_extra_points", 0)}/8；精细边界复核：NOT_RUN。',
            '红点数量是采样支持目标，不作为通过条件；全部实际增长点均保留。']
    lines += ['', '## 最活跃弹性分支与模态', '',
        '可信正增长优先，其余按max(g)−min(g)降序；这些分支是响应诊断，并非ASE核心模态SET1。',
        '源模态ID由最低动压共同MASS坐标的一对一分配确定；近重子空间不冒称唯一个体。',
        '参与权重为MASS模态坐标平方份额，不等于应变能或局部物理位移份额。', '']
    for rank in ranked:
        lines.append(f'- 第{rank["activity_rank"]}：分支{rank["matched_branch_id"]}，源SOL103模态'
            f'{rank["source_mode_id"]}，Δg={rank["damping_change"]:.8g}，max(g)={rank["max_g"]}，'
            f'最不利点主要模态={rank["dominant_mode_at_max_g"]}/{rank["second_mode_at_max_g"]}。')
    lines += ['', '## 频率靠拢及未解决项', '',
        f'满足靠拢提示的分支对：{result["significant_frequency_approach_pairs"]}；'
        '相对频差≤5%、较低动压基准至少减半、连续至少三次下降，只作提示，不是颤振判据或误差界。']
    if coarse:
        gaps = result.get('unresolved_elastic_intervals', [])
        for branch in sorted({g['matched_branch_id'] for g in gaps}):
            affected = [g for g in gaps if g['matched_branch_id'] == branch]
            lines.append(f'分支{branch}在{min(g["q_lower_pa"] for g in affected)/1000:g}～'
                f'{max(g["q_upper_pa"] for g in affected)/1000:g} kPa存在个体身份未确认区间；'
                '详细端点及原因见analysis_summary.json。')
        if gaps:
            lines.append('有限补点预算已用完，不放宽复MAC≥0.8及相对次优差≥0.02的身份判据；'
                '该项属于连续跟踪未解决，不是原生求解失败。')
        else:
            lines.append('未发现未解决的弹性分支身份区间。')
        lines.append('原生或数值失败原因：'+str(result.get('error', '无'))+'。')
        lines += ['', '## GUI与引用', '']
        gui = result.get('gui')
        if gui:
            lines += [f'[原生BDF]({Path(gui["bdf"]).as_posix()})；[原生OP2]({Path(gui["op2"]).as_posix()})。',
                f'SUBCASE {gui["subcase"]}，原生POINT {gui.get("native_point")}，'
                f'频率{gui.get("frequency_hz")} Hz，对应跟踪分支{gui["matched_branch_id"]}。']
        else:
            lines.append('当前无可采用的GUI结果。')
    else:
        lines += [f'未解决弹性区间：{result.get("unresolved_elastic_intervals", [])}。',
            f'失败原因：{result.get("error", "无")}。', '', '## GUI与引用', '', f'GUI：{result["gui"]}。']
    lines += [
        'GUI按实际SUBCASE及原生POINT／频率选择复振型，跟踪分支ID不等于原生POINT；模态幅值任意，不作为实际飞行位移。',
        ('结构、SOL103和气动几何从最新内部板修订任务继承；Ma4仅提供k表输入依赖，不复用其根或气动力。'
            if coarse else '结构、SOL103和气动几何从最新内部板修订任务继承；旧Ma4根扫描与30 km参考仅只读复用。'),
        '取消的宽Mach任务保持取消；未调用其他Mach、控制导出、RFA或其他求解序列。',
        '网格／模态数量／容差复核均NOT_RUN；静气弹最终采用任务保持。']
    if ranked:
        lines += ['', '## 曲线图', '',
            '叠图中每种颜色代表一条连续跟踪分支；B为分支ID，括号内M为最低动压处匹配的SOL103源模态ID。',
            ('前10条沿用阻尼响应排序；全部44条对应44阶弹性源模态的跟踪分支。最活跃的增长分支加粗显示；颜色本身不表示稳定或失稳。'
                if coarse else '前10条沿用阻尼响应排序；全部44条对应44阶弹性源模态的跟踪分支。分支12与20加粗显示，颜色本身不表示稳定或失稳。'), '',
            '![前10条活跃弹性分支q-g叠图](top10_q_g_overlay.png)', '',
            '![全部44条弹性相关分支q-g叠图](all44_q_g_overlay.png)', '',
            '以下分面图中的红点表示增长率和原生g同时超过各自正增长分辨阈值的振荡根。', '',
            '![前10条活跃分支q-g](top10_q_g.png)', '',
            '![前10条活跃分支q-f](top10_q_f.png)', '']
        if coarse:
            lines += ['叉号标记个体身份未确认的实际采样点；叠图中的绿色B11按动压顺序连接，仅用于展示趋势，身份状态不变。'
                '其他未确认点及分面图仍不跨叉号连接。'
                '红点只说明该根有明确增长，不说明其跨动压分支身份已经确认。', '']
        if not coarse:
            lines.append('[V-g曲线](top10_V_g.png)；[V-f曲线](top10_V_f.png)。V坐标曲线仍按q递增顺序连接。')
    (analysis/'flutter_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    description = ['全部表为UTF-8；动态/静压Pa，V为m/s，高度m，温度K，密度kg/m³，频率Hz；g无量纲，正值增长，复特征值s^-1。',
        'native_flutter_roots.csv／native_root_coordinates.npz：全部原生根及对应50维公共MASS坐标；无向量实根用vector_available=false。',
        'elastic_44_branch_checks.csv：44条弹性源分支覆盖、原始/可信正增长、近中性、实根转换和阻尼变化。',
        'top10_active_elastic_branches.csv／top10_V_g.png／top10_q_g.png／top10_V_f.png／top10_q_f.png：按阻尼响应选取的10条分支；按q顺序连线，箭头为q增加。',
        'top10_q_g_overlay.png／all44_q_g_overlay.png及同名SVG：前10条活跃／全部44条弹性相关分支q-g叠图；分支配色在两图间一致，B为分支ID，M为最低动压匹配的SOL103源模态ID；分支12和20加粗。',
        'frequency_approaches.csv：所有弹性分支对最小相对频差及靠拢提示，不是物理通过标准。',
        'candidate_brackets.csv／candidate_refinement_history.csv：候选原生括区与细化历史，q用Pa。',
        'modal_participation.csv：活跃分支最不利g点的主要SOL103模态及MASS坐标平方份额。',
        'critical_modal_participation.csv：各已确认临界估计工况的全部50阶SOL103坐标份额，含实际子工况和频率；与最不利g点分开。',
        'native_task_status.csv／flight_points.csv：任务完成/失败/复用及25个计划工况；AERO参考密度与实际密度分别解释。',
        'reference_30km_roots.csv：既有30 km/Ma4精确工况参考，不参与本次标准大气细化。',
        'analysis_summary.json／flutter_report.md：当前状态、最终算例、结论边界及失败原因。']
    if coarse:
        description = [s for s in description if not s.startswith(('reference_30km_roots', 'critical_modal_participation',
            'candidate_brackets', 'native_task_status', 'top10_active_elastic', 'top10_q_g_overlay'))]
        description += ['top10_active_elastic_branches.csv／top10_q_g.png／top10_q_f.png：阻尼响应最活跃的10条分支，红点为实际明确增长点。',
            'top10_q_g_overlay.png／all44_q_g_overlay.png及同名SVG：前10条／全部44条q-g叠图，跨图配色一致，B为分支ID，M为源SOL103模态；绿色B11按q连接展示趋势，叉号仍表示身份未确认，其他分支不跨叉号连线。',
            'candidate_brackets.csv：实际粗过零括区、两端g/增长率、插值估计及上端原生展示工况；未求解临界估计点。',
            'display_modal_participation.csv：各已确认粗过零上端原生复振型的全部50维MASS坐标份额。',
            'native_task_status.csv／flight_points.csv：任务状态及15个计划工况；V固定，密度由2q/V²确定，高度/温度/大气静压不适用。']
    if (analysis/'io_recovery_diagnostic_readback.json').is_file():
        description.append('io_recovery_diagnostic_readback.json／io_recovery_report.md：失败恢复先导的零求解只读诊断及结论；不计入已验收根表，不替代原生FATAL。')
    if (analysis/'io_fix_and_completion_report.md').is_file():
        description.append('io_fix_and_completion_report.md：本轮I/O恢复证据、实际完成范围、临界结果及纯后处理复现记录；历史故障报告保留。')
    (analysis/'文件说明.txt').write_text('\n'.join(description)+'\n', encoding='utf-8')
    guide = ['最终采用任务', f'父级：{root}', f'算例：{result["final_case"]}；目录：{result["final_directory"]}；'
        f'子工况：{result.get("final_subcase")}。', f'状态：{result["status"]}／数值{result["numerical_status"]}；'
        f'{result["adoption_status"]}。', '网格7296，50阶MASS，SHFSCL=8.0，PK TCUB/EPS=1e-5；'+
        ('Ma3固定速度变密度稀疏扫描，不要求1%括区。' if coarse else '动压括区目标≤1%。'),
        '报告：results_analysis/flutter_report.md', '', '任务引用与复用关系']
    for key, path in result.get('sources', {}).items():
        use = {'source_result_dir': '结构继承、50阶SOL103质量/刚体空间与7296气动输入依赖',
            'reuse_root_scan_dir': '仅已通过Ma4根、公共基底及物理复振型只读复用；不复用控制结果',
            'reference_result_dir': '仅30 km/Ma4精确参考工况结果只读复用，不读取其他Mach',
            'k_reference_dir': '仅k采样位置输入依赖；不复用Ma4气动力、特征根或复振型'}[key]
        guide.append(f'{path} → 本任务 → {use} → 本次状态见摘要。')
    for old in result.get('previous_failed_cases', [result['previous_failed_case']] if result.get('previous_failed_case') else []):
        guide += ['', f'历史失败：{old["case"]}；本次不运行，原生文件和失败诊断保留；{old["reason"]}。']
    if result.get('native_io_failure'):
        guide.append('本次原生I/O失败详情：'+str(result['native_io_failure'])+'。')
    guide += ['', f'本次scratch：{result.get("scratch_directory")}；I/O恢复状态：{result.get("io_recovery_status")}。',
        '本次原生算例与依赖']
    by_file, by_directory = {}, {}
    for row in rows:
        by_file.setdefault(row['native_f06'], set()).add(row['dynamic_pressure_pa'])
    for filename, pressures in by_file.items():
        by_directory.setdefault(Path(filename).parent.resolve(), set()).update(pressures)
    for name, state in result['jobs'].items():
        guide.append(f'{name}：{state["status"]}；{state.get("physical_subcases", 0)}工况；'
            f'{state.get("directory")}；{state.get("error", "")}。')
        if state.get('directory'):
            pressures = sorted(by_directory.get(Path(state['directory']).resolve(), []))
            if pressures:
                guide.append('  已读取q（Pa）：'+str(pressures)+'；各SUBCASE的rho／V／高度见native_flutter_roots.csv。')
    guide += [f'共享structure.bdf／aero_flutter.bdf为必要输入；{mach_dir}中的先导、扫描及实际补点目录直接保存原生文件。',
        ('无--run只准备；--run先400kPa再其余14点，身份/增长支持补点共用8点预算；--postprocess-only零求解，缺项失败。'
            if coarse else '无--run只准备；--run先400kPa后补齐基础点，再进行补点/细化；--postprocess-only零求解且不生成输入，缺项失败。'),
        '未列出的目录本次未参与；被取消宽Mach任务保持取消；原静气弹与历史采用关系保持。']
    (root/'任务说明.txt').write_text('\n'.join(guide)+'\n', encoding='utf-8')
    checkpoint(root, result)
