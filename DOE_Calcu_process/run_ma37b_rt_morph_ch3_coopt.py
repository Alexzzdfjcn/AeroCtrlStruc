"""十二分区第三章协同优化；无MATLAB运行参数时仅核验并更新七张PNG。"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT/'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis'
MATLAB = Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe')
BASE = 'P_F,A^R* (default xc)'
TUNED = 'P_F,A^R* (optimized xc)'
PF = 'P_F^R* (Knee)'
PM = 'P_M^R* (Knee)'
MACHS = [.6, 1.4, 4, 8, 12]
FIGURES = ['multifidelity_validation', 'pareto_and_decomposition', 'morph_schedule_and_margins',
           'pitch_tracking_response', 'roll_tracking_response', 'morph_geometry_3d_gallery',
           'morph_geometry_three_view_overlay']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def check_pareto(frame):
    import numpy as np
    a = frame[['K_A', 'J_C']].to_numpy(float)
    if not len(a) or not np.isfinite(a).all():
        raise ValueError('Pareto前沿为空或目标非有限')
    for x in a:
        if np.any((a[:, 0] >= x[0]) & (a[:, 1] <= x[1]) & ((a[:, 0] > x[0]) | (a[:, 1] < x[1]))):
            raise ValueError('Pareto前沿存在被支配点')


def vnote_issues(text):
    issues = []
    if re.search(r'\\[\(\)\[\]]', text):
        issues.append('存在非VNote公式定界符')
    if re.search(r'[αβγδφθΛΓηζ≡≤≥∈Δ²³⁻×]', text):
        issues.append('存在Unicode数学符号')
    for line in text.splitlines():
        if '$$' in line and line.strip() != '$$':
            issues.append('块公式定界符未独占一行')
        if line.strip() != '$$':
            for formula in re.findall(r'(?<!\$)\$([^$\n]*)\$(?!\$)', line):
                if formula != formula.strip():
                    issues.append('行内公式首尾空格')
        if len(re.findall(r'(?<!\\)\$', line)) % 2 and line.strip() != '$$':
            issues.append('行内公式定界不成对')
    return sorted(set(issues))


def load_results(allow_limit_cases=False):
    import pandas as pd
    data = {}
    files = {'strategies': 'strategy_comparison_summary', 'details': 'strategy_per_mach_details',
             'PF': 'pareto_PF_joint', 'PM': 'pareto_PM_joint', 'decomposition': 'contribution_decomposition',
             'aero': 'holdout_4pt_aero_comparison', 'closedloop': 'holdout_4pt_closedloop_comparison',
             'stage1': 'multifidelity_stage1_metrics', 'sensitivity': 'iteration_limit_sensitivity',
             'parity': 'M00_native_surrogate_parity', 'statuses': 'source_status_flags'}
    for key, name in files.items():
        data[key] = pd.read_csv(ROOT/(name+'.csv'), encoding='utf-8-sig')
        for field in ['all_feasible', 'static_feasible', 'r1_pass', 'R1_feasible',
                      'no_saturation', 'predicted_feasible', 'native_feasible', 'both_feasible']:
            if field in data[key]:
                data[key][field] = data[key][field].astype(str).str.lower().isin(['true', '1'])
    for opt_key, opt_name in [('paired_slices', 'pareto_paired_slices'), ('tzero', 'ch3_openloop_tzero')]:
        opt_path = ROOT/(opt_name+'.csv')
        if opt_path.exists():
            data[opt_key] = pd.read_csv(opt_path, encoding='utf-8-sig')
    data['summary'] = read_json(ROOT/'analysis_summary.json')
    if data['summary']['smoke_mode']:
        raise ValueError('冒烟结果不可作为正式产物后处理')
    if len(data['strategies']) != 10 or len(data['details']) != 50:
        raise ValueError('十策略五马赫比较矩阵不完整')
    check_pareto(data['PF']); check_pareto(data['PM'])
    val_ids = sorted(data['summary'].get('validation_ids', [3, 31, 36, 60]))
    if len(data['aero']) != 5 * 21 * len(val_ids) or len(data['closedloop']) != 5 * len(val_ids):
        raise ValueError('独立留出表行数不符')
    if sorted(data['aero'].geometry_id.unique()) != [3, 31, 36, 60]:
        raise ValueError('独立留出ID错误')
    limit_count = int((data['statuses'].status == 'ITERATION_LIMIT_SAVED').sum())
    if not allow_limit_cases and limit_count != 0:
        raise ValueError(f'存在未收敛限步算例：{limit_count}')
    return data


def export_window_check(data):
    """Compare P_F,A^R* (default xc) Ma>=8 between 15 s frozen baseline and 20 s CoOpt trace."""
    import pandas as pd
    baseline = read_json(PROJECT/'output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json')
    det = data['details']
    base_rows = det[det.strategy == BASE].sort_values('Mach')
    trace = pd.read_csv(ROOT/'selected_trajectories.csv', encoding='utf-8-sig')
    rows = []
    for k, ma in enumerate(MACHS):
        if ma < 8:
            continue
        b_ctrl = baseline['performance']['roll_tracking'][k]
        d_row = base_rows[base_rows.Mach == ma].iloc[0]
        # Stage I baseline used 15 s window (hold=8 s); Stage II uses 20 s window (hold=10.5 s).
        tr_roll = trace[(trace.strategy == BASE) & (trace.Mach == ma) & (trace.trial == 'roll')]
        end_15s_deg = float('nan')
        if len(tr_roll):
            sub = tr_roll[tr_roll.time_s <= 15.0 + 1e-9]
            if len(sub):
                end_15s_deg = float((sub.iloc[-1].phi_rad - sub.iloc[-1].trim_phi_rad) * 180.0 / math.pi)
        rows.append(dict(
            Mach=ma,
            baseline_15s_roll_t90_s=b_ctrl['roll_t90_s'],
            coopt_20s_roll_t90_s=float(d_row.roll_t90_s),
            baseline_15s_roll_end_deg=float(b_ctrl.get('roll_end_value_deg', float('nan'))),
            coopt_20s_trace_at_15s_deg=end_15s_deg,
            coopt_20s_roll_end_deg=float(d_row.roll_end_value_deg),
            baseline_15s_r1_pass=bool(baseline['backsubstitution']['retuned_r1_pass']),
            coopt_20s_r1_pass=bool(d_row.R1_feasible),
            ma12_t90_limit_s=float(baseline['btt_quality']['Ma12_acceptance']['t90_limit_s']),
            note='15s frozen baseline vs 20s CoOpt window (same weights, hold=8s vs 10.5s)',
        ))
    out_path = ROOT/'baseline_15s_vs_20s_window_check.csv'
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def generate_figures(data, dpi=300):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .15, 'legend.frameon': False})
    colors = ['#7d858e', '#267b80', '#355c89', '#bd5546']
    legend_labels = {BASE: r'$P_{F,A}^{R*}$ (default $x_c$)', TUNED: r'$P_{F,A}^{R*}$ (retuned $x_c$)', PF: r'$P_F^{R*}$ (Knee)', PM: r'$P_M^{R*}$ (Knee)'}
    def save(fig, name):
        fig.savefig(ROOT/('fig_ch3_rt_'+name+'.png'), dpi=dpi, facecolor='white'); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    a = data['aero']; stage1 = data['stage1']
    for j, (col, label) in enumerate([('holdout_stage1_RMSE', f'Stage 1: {data["summary"]["source_counts"]["mass_rows"]} low sites'), ('holdout_stage2_RMSE', f'Stage 2: strict {data["summary"]["holdout_low_sites"]} low sites')]):
        matrix = stage1.pivot(index='coefficient', columns='Mach', values=col)
        scale = a.groupby('coefficient').truth.apply(lambda x: max(np.mean(np.abs(x)), 1e-6))
        im = axes[0, j].imshow(np.log10(np.maximum(matrix.to_numpy()/scale.reindex(matrix.index).to_numpy()[:, None], 1e-6)), aspect='auto', cmap='viridis', vmin=-4, vmax=0)
        axes[0, j].set(xticks=range(5), xticklabels=MACHS, yticks=range(21), yticklabels=matrix.index, xlabel='Mach', title=label)
        fig.colorbar(im, ax=axes[0, j], label=r'$\log_{10}$ normalized holdout RMSE', shrink=.8)
    c = data['closedloop']
    for ma, color in zip(MACHS, ['#277da8', '#25906c', '#bf7d37', '#80609e', '#b7505e']):
        part = c[c.Mach == ma]
        axes[1, 0].scatter(part.true_J_Ck, part.pred_J_Ck, label=f'Ma {ma:g}', c=color)
    values = c[['true_J_Ck', 'pred_J_Ck']].to_numpy(); limits = [np.nanmin(values)*.95, np.nanmax(values)*1.05]
    axes[1, 0].plot(limits, limits, '--', c='#444'); axes[1, 0].set(xlabel='Native Fluent closed-loop $J_{C,k}$', ylabel='Holdout prediction $J_{C,k}$', title='4 independent shapes; identical LQI weights'); axes[1, 0].legend(ncols=3, fontsize=8)
    fields = ['GM_e_dB', 'GM_a_dB', 'GM_r_dB', 'PM_e_deg', 'PM_a_deg', 'PM_r_deg']
    errors = [c['error_'+f].replace([np.inf, -np.inf], np.nan).dropna().to_numpy() for f in fields]
    axes[1, 1].boxplot(errors, tick_labels=['GM e', 'GM a', 'GM r', 'PM e', 'PM a', 'PM r'], showfliers=True)
    axes[1, 1].axhline(0, c='#444', lw=.8); axes[1, 1].set(ylabel='Prediction minus native [dB / deg]', title='Three loop-at-a-time margins')
    save(fig, 'multifidelity_validation')
    fig = plt.figure(figsize=(13, 5.8), layout='constrained')
    grid = fig.add_gridspec(1, 2)
    left = grid[0, 0].subgridspec(2, 1, height_ratios=[1, 4], hspace=.04)
    overview = fig.add_subplot(left[0]); front = fig.add_subplot(left[1], sharex=overview)
    ax = [front, fig.add_subplot(grid[0, 1])]
    for key, color in [('PF', colors[2]), ('PM', colors[3])]:
        part = data[key].sort_values('K_A'); ax[0].plot(part.K_A, part.J_C, '.-', c=color, label=key+' joint')
    baseline_values = []
    for name, color in zip([BASE, TUNED, PF, PM], colors):
        row = data['strategies'][data['strategies'].strategy == name].iloc[0]
        target = overview if name in [BASE, TUNED] else ax[0]
        target.scatter(row.K_A, row.J_C, c=color, s=60, edgecolor='white', label=legend_labels.get(name, name))
        if name in [BASE, TUNED]:
            baseline_values.append(row.J_C)
            target.annotate(r'$P_{F,A}^{R*}$: default $x_c$' if name == BASE else r'$P_{F,A}^{R*}$: retuned $x_c$',
                            (row.K_A, row.J_C), xytext=(10, 0), textcoords='offset points', va='center', fontsize=8)
    tradeoff = np.concatenate([data['PF'].J_C, data['PM'].J_C]); padding = .10*np.ptp(tradeoff)
    ax[0].set_ylim(tradeoff.min()-padding, tradeoff.max()+padding)
    overview.set_ylim(min(baseline_values)-.002, max(baseline_values)+.002)
    overview.set_yticks(baseline_values, [f'{a:.4f}' for a in baseline_values])
    overview.set_title(r'Pareto fronts in $(K_A, J_C)$')
    overview.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    overview.spines['bottom'].set_visible(False)
    for axes, y in [(overview, 0), (ax[0], 1)]:
        for x in [0, 1]:
            axes.plot([x-.009, x+.009], [y-.014, y+.014], transform=axes.transAxes,
                      color='#333', lw=.9, clip_on=False)
    ax[0].set(xlabel='$K_A$ (maximize)', ylabel='$J_C$ (minimize)'); ax[0].legend(fontsize=8)
    dep = data['decomposition']; x = np.arange(4)
    ax[1].bar(x-.18, dep.delta_K_A, width=.36, label=r'$\Delta K_A$', color=colors[2])
    ax[1].bar(x+.18, -dep.delta_J_C, width=.36, label=r'$-\Delta J_C$', color=colors[3])
    ax[1].axhline(0, c='#333', lw=1, zorder=3)
    ax[1].set(xticks=x, xticklabels=['Control', 'Fixed sequential', 'Fixed joint', 'Per-Mach morph'],
              ylabel=r'Incremental improvement ($\Delta K_A$, $-\Delta J_C$)',
              title='Four-step contribution decomposition'); ax[1].legend()
    save(fig, 'pareto_and_decomposition')
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout='constrained')
    det = data['details']
    fields = [('m_wing_SF_deg', 'Outer-wing dihedral [deg]'), ('m_wing_TW_deg', 'Wingtip twist [deg]'),
              ('m_wing_HL', 'Outer-wing sweep [mm]'), ('trim_elevator_deg', 'Trim elevator [deg]'),
              ('SM', 'Static margin'), ('detLN', r'$\det(L,N)$'), ('GM_min_db', '3-channel GM [dB]'), ('PM_min_deg', '3-channel PM [deg]')]
    for ax, (field, label) in zip(axes.flat, fields):
        for name, color in [(PF, colors[2]), (PM, colors[3])]:
            part = det[det.strategy == name].sort_values('Mach')
            if field in ['GM_min_db', 'PM_min_deg']:
                channels = ['GM_e_dB', 'GM_a_dB', 'GM_r_dB'] if field == 'GM_min_db' else ['PM_e_deg', 'PM_a_deg', 'PM_r_deg']
                for channel, style in zip(channels, ['-', '--', ':']):
                    ax.plot(np.arange(len(part)), part[channel], marker='o', ms=3, ls=style, c=color)
            else:
                ax.plot(np.arange(len(part)), part[field], 'o-', c=color, label=legend_labels.get(name, name))
        ax.set(xlabel='Mach', ylabel=label, xticks=np.arange(5), xticklabels=[f'{ma:g}' for ma in MACHS])
    axes[0, 3].axhline(20, ls='--', c='#777'); axes[0, 3].axhline(-20, ls='--', c='#777')
    axes[1, 0].plot(np.arange(5), [-.15, .02, .02, .02, 0], ':', c='black')
    axes[1, 2].axhline(6, ls='--', c='#777'); axes[1, 3].axhline(45, ls='--', c='#777')
    axes[0, 0].legend(fontsize=8)
    channel_handles = [plt.Line2D([], [], c='#444', ls=style, label=label) for style, label in zip(['-', '--', ':'], ['Elevator', 'Aileron', 'Rudder'])]
    axes[1, 2].legend(handles=channel_handles, fontsize=8)
    save(fig, 'morph_schedule_and_margins')
    trace = pd.read_csv(ROOT/'selected_trajectories.csv', encoding='utf-8-sig')
    strategies = [BASE, TUNED, PF, PM]
    for trial in ['pitch', 'roll']:
        rows = 2 if trial == 'pitch' else 3
        fig, axes = plt.subplots(rows, 5, figsize=(17, 3*rows), layout='constrained', squeeze=False)
        for k, ma in enumerate(MACHS):
            for name, color in zip(strategies, colors):
                a = trace[(trace.Mach == ma) & (trace.strategy == name) & (trace.trial == trial)].iloc[::8]
                if not len(a): continue
                active = np.rad2deg(a.alpha_rad-a.trim_alpha_rad) if trial == 'pitch' else np.rad2deg(a.phi_rad-a.trim_phi_rad)
                axes[0, k].plot(a.time_s, active, c=color, label=legend_labels.get(name, name), lw=1.2)
                if trial == 'pitch': axes[1, k].plot(a.time_s, np.rad2deg(a.elevator_rad), c=color, lw=1)
                else:
                    axes[1, k].plot(a.time_s, np.rad2deg(a.beta_rad), c=color, lw=1)
                    axes[2, k].plot(a.time_s, np.rad2deg(a.aileron_rad), c=color, lw=1)
                    axes[2, k].plot(a.time_s, np.rad2deg(a.rudder_rad), c=color, ls='--', lw=1)
            t = np.linspace(0, 20 if ma >= 8 else 15, 1001); hold = 10.5 if ma >= 8 else 8
            fraction = np.where((t >= 1) & (t < 1.5), (1-np.cos(np.pi*(t-1)/.5))/2,
                        np.where((t >= 1.5) & (t < hold), 1,
                        np.where((t >= hold) & (t < hold+.5), (1+np.cos(np.pi*(t-hold)/.5))/2, 0)))
            axes[0, k].plot(t, fraction*(2 if trial == 'pitch' else 5), 'k:', lw=1.1, label='Command')
            axes[0, k].set_title(f'Ma {ma:g} | {20 if ma >= 8 else 15} s')
            for ax in axes[:, k]: ax.set_xlim(0, t[-1]); ax.set_xlabel('Time [s]')
        labels = [r'$\Delta\alpha$ [deg]', r'$\delta_e$ [deg]'] if trial == 'pitch' else [r'$\Delta\phi$ [deg]', r'$\beta$ [deg]', r'$\delta_a$ solid / $\delta_r$ dashed [deg]']
        for ax, label in zip(axes[:, 0], labels): ax.set_ylabel(label)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        assert 'Command' in labels
        fig.legend(handles, labels, loc='outside lower center', ncols=5, fontsize=9)
        save(fig, trial+'_tracking_response')


def generate_report(data):
    s = data['strategies'].set_index('strategy'); pf = s.loc[PF]; pm = s.loc[PM]
    chosen = data['details'][data['details'].strategy == PM]
    lines = ['# 第三章十二分区变构与控制协同设计', '',
        f'共同冻结硬件下，逐工况变构 Knee 取得 $K_A={pm.K_A:.6f}$、$J_C={pm.J_C:.6f}$；相对跨工况固定变构 Knee，气动目标变化 ${(pm.K_A/pf.K_A-1)*100:.3f}\\%$、控制目标变化 ${(pm.J_C/pf.J_C-1)*100:.3f}\\%$。两类策略均逐工况整定八维控制权重，比较量化了允许变构调度后的目标权衡。', '',
        '## 共同硬件下的性能权衡', '',
        r'气动目标为 $K_A=\frac{1}{5}\sum_k (L/D)_k/(L/D)_{\mathrm{ref},k}$，控制目标为 $J_C=\frac{1}{5}\sum_k(J_{\alpha,k}+J_{\phi,k})/2$。后者由整个指令及回零窗口的归一化误差RMS构成，数值越小表示跟踪越好。', '',
        r'| 策略 | $K_A$ | $J_C$ | 五工况全部可行 |', '| :--- | ---: | ---: | :--- |']
    labels = {BASE:r'$P_{F,A}^{R*}$ 原权重', TUNED:r'$P_{F,A}^{R*}$ 重整定', PF:r'$P_F^{R*}$ Knee', PM:r'$P_M^{R*}$ Knee',
              'P_F,seq^R*':r'$P_{F,\mathrm{seq}}^{R*}$', 'P_M,seq^R*':r'$P_{M,\mathrm{seq}}^{R*}$',
              'P_M^R (max_KA)':r'$P_M^R$ 最大气动目标', 'P_M^R (min_JC)':r'$P_M^R$ 最小控制目标',
              'P_F,disc61^R*':r'$P_{F,\mathrm{disc61}}^{R*}$', 'P_M,disc61^R*':r'$P_{M,\mathrm{disc61}}^{R*}$'}
    for row in data['strategies'].itertuples():
        lines.append(f'| {labels[row.strategy]} | {row.K_A:.6f} | {row.J_C:.6f} | {"是" if row.all_feasible else "否"} |')
    lines += ['', '![](fig_ch3_rt_pareto_and_decomposition.png)', '',
        r'四步贡献依次为原权重重整定、固定气动优先变构、固定联合选择、逐工况变构。差值统一取后项减前项，气动目标增加及控制目标下降为有利方向，逐项差值见 `contribution_decomposition.csv`。', '',
        '## 构型调度与闭环响应', '',
        r'外翼上反改变侧向力及滚转、偏航耦合，翼尖扭转改变载荷分布和配平力矩，后掠同时改变参考量、力臂与惯量。三维质心力矩转移使气动、质量和控制相互关联，因此气动优先点还需经过相同的三通道飞行品质检查。', '',
        r'| $\mathrm{Ma}$ | 上反角 / deg | 翼尖扭转 / deg | 后掠 / mm | $\delta_{e,\mathrm{trim}}$ / deg | $\mathrm{SM}$ | 滚转上升时间 / s |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in chosen.itertuples():
        lines.append(f'| {r.Mach:g} | {r.m_wing_SF_deg:.3f} | {r.m_wing_TW_deg:.3f} | {r.m_wing_HL:.2f} | {r.trim_elevator_deg:.3f} | {r.SM:.5f} | {r.roll_t90_s:.3f} |')
    lines += ['', '![](fig_ch3_rt_morph_schedule_and_margins.png)', '',
        r'升降舵、副翼及方向舵采用八增广状态 LQI，三个20 Hz二阶舵机组成14状态闭环。方向舵纵向偶对称项按 $c_{\mathrm{lon},\delta_r}\delta_r^2/\operatorname{deg2rad}(15)$ 计算后进行完整FRD力矩转移。统一配平满足 $L=n_zmg$、$C_l=C_m=C_n=0$、$T\equiv0$。', '',
        r'低、中马赫窗口为15 s，高马赫窗口为20 s；高马赫在1.5 s建立指令、10.5 s检查保持、11 s完成回零、20 s检查终点，保持平台与回零后各有9 s。原权重和重整定结果均使用此时序，负向峰值覆盖完整响应。', '',
        '![](fig_ch3_rt_pitch_tracking_response.png)', '', '![](fig_ch3_rt_roll_tracking_response.png)', '']
    n_mass = data['summary']['source_counts']['mass_rows']
    n_low_ho = data['summary']['holdout_low_sites']
    n_fit = len(data['summary']['fit_ids'])
    n_conv = data['summary']['source_counts']['converged']
    n_lim = data['summary']['source_counts']['iteration_limit_saved']
    n_tot = n_conv + n_lim
    n_dhf = int((data['stage1']['selected_branch'] == 'direct_hf').sum()) if 'selected_branch' in data['stage1'] else 0
    lines += ['', '## 多保真验证与敏感性', '',
        rf'105个气动目标分别拟合{n_mass}构型低保真UK，仅用{n_fit}个Fluent拟合构型的留一误差在多保真残差修正与直接高保真回归间择优（选中直接高保真 {n_dhf} 项）。严格第二阶段从低保真与几何训练中剔除4个独立留出构型，以{n_low_ho}低保真/{n_fit}高保真模型独立选模预测；闭环对照在预测和原生Fluent模型中使用相同的八维权重。', '',
        '![](fig_ch3_rt_multifidelity_validation.png)', '']
    improved = int((data['stage1'].holdout_stage2_RMSE < data['stage1'].holdout_low_RMSE).sum())
    rmse = math.sqrt((data['closedloop'].error_J_Ck**2).mean())
    lines += [f'四构型独立留出中，105项系数目标有 {improved} 项相对低保真UK降低RMSE；闭环目标预测RMSE为 {rmse:.6f}。逐系数误差、跟踪指标及三个逐回路裕度见留出CSV。', '',
        rf'{n_tot}个原始状态包含{n_conv}个监测收敛和{n_lim}个迭代上限保存标记。', '',
        '## 几何重建与回代候选', '',
        rf'{n_mass}份样本中基准61份原生同拓扑网格以17项运动学三角交叉项及1项参考常数重建，逐顶点留一检查包含零号参考构型。裸质量固定为31665.30723232659 kg，4000 kg非结构质量安装于BASIC [8.55, 0, 0] m；惯量经Cholesky参数插值后用Steiner定理合成。', '',
        '![](fig_ch3_rt_morph_geometry_3d_gallery.png)', '', '![](fig_ch3_rt_morph_geometry_three_view_overlay.png)', '',
        r'本次性能规律针对冻结轨迹点的离散刚体构型和已评估的有限优化候选；独立留出误差量化代理支持程度，连续选点由 `backsubstitution_candidates.csv` 登记为后续原生气动回代候选。', '']
    text = '\n'.join(lines)
    problems = vnote_issues(text)
    if problems: raise ValueError(problems)
    path = ROOT/'MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt_report.md'
    path.write_text(text, encoding='utf-8')
    return path


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-matlab', action='store_true', help='先执行MATLAB正式优化，再生成全部图表。')
    p.add_argument('--verify', action='store_true', help='执行MATLAB断言自检；单独使用时仅自检。')
    p.add_argument('--matlab-exe', type=Path, default=MATLAB, help='MATLAB可执行文件，默认R2026b。')
    p.add_argument('--allow-limit-cases', action='store_true', help='允许读取含 ITERATION_LIMIT_SAVED 的历史数据集。')
    p.add_argument('--dpi', type=int, default=300, help='PNG分辨率，至少300 DPI。')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.dpi < 300:
        raise ValueError('dpi至少300')
    if args.run_matlab or args.verify:
        code = "addpath('matlab/rt_morph_coopt');"
        if args.verify: code += 'verify_rt_morph_ch3_coopt;'
        if args.run_matlab: code += 'run_rt_morph_ch3_coopt(struct);'
        subprocess.run([str(args.matlab_exe), '-batch', code], cwd=PROJECT, check=True)
        if not args.run_matlab: return
    data = load_results(allow_limit_cases=args.allow_limit_cases)
    export_window_check(data)
    generate_figures(data, args.dpi)
    from DOE_Calcu_process.plot_ma37b_rt_morph_ch3_geometry_comparison import generate_geometry
    geometry = generate_geometry(ROOT, args.dpi, write_summary=args.run_matlab)
    if not args.run_matlab:
        print(json.dumps(dict(figure_count=7, dpi=args.dpi, mode='FIGURES_ONLY')))
        return
    report = generate_report(data)
    summary = data['summary']; summary['postprocessing'] = dict(figure_count=7, dpi=args.dpi,
        geometry_loocv_max_error_mm=geometry['kinematic_reconstruction']['loo_max_mm'],
        report=str(report), vnote_issues=vnote_issues(report.read_text(encoding='utf-8')))
    write_json(ROOT/'analysis_summary.json', summary)
    n_mass = data['summary']['source_counts']['mass_rows']
    n_low_rows = data['summary']['source_counts']['low_rows']
    n_high_rows = data['summary']['source_counts']['high_rows']
    n_conv = data['summary']['source_counts']['converged']
    n_lim = data['summary']['source_counts']['iteration_limit_saved']
    n_tot = n_conv + n_lim
    n_fit = len(data['summary']['fit_ids'])
    n_non_m00 = (n_fit + len(data['summary']['validation_ids']) - 1) * 5 * 6
    (ROOT/'文件说明.txt').write_text(
        '本目录为十二分区第三章R4-R7正式结果。CSV/JSON使用UTF-8。\n'
        'multifidelity_stage1_metrics：105目标模型选择（含 selected_branch/validation_branch）、UK留一和两阶段四构型留出误差；气动导数每弧度。\n'
        'holdout_4pt_*：420项气动和20个闭环案例，同权重比较预测与原生Fluent。\n'
        'mass_geometry_loocv：质量kg、质心m、惯量kg m2及参考量的物理留一误差。\n'
        f'source_status_flags / iteration_limit_sensitivity：原始{n_tot}状态（{n_conv}收敛/{n_lim}限步）和拟合组敏感性。\n'
        'M00_native_surrogate_parity：零号系数、配平、升阻比、闭环和三通道裕度对照。\n'
        'baseline_15s_vs_20s_window_check：默认基线 15 s 与 20 s 对称窗同口径对照核验。\n'
        'pareto_* / strategy_*：目标、候选身份、十策略五工况约束、八维权重、增益及等 KA/JC 切片 pareto_paired_slices。\n'
        'ch3_openloop_tzero / ch3_control_margin_release：2/3 输入开环传输零点 RHP 统计与操控裕度释放定量表。\n'
        'contribution_decomposition：四步后项减前项；backsubstitution_candidates：代表策略用点和原生回代需求。\n'
        'selected_trajectories：14状态三通道，角度rad、角速率rad/s、积分rad s，15/20s明确时窗。\n'
        'chapter3_rt_adopted_morph_strategies.json：冻结硬件及采用策略；analysis_summary.json：实际计数、预算和核验摘要。\n'
        'rtm_surrogates.mat：匹配输入和实现的代理；chapter3_rt_coopt_results.mat：完整候选、控制评次及结果。\n'
        'matlab_verification.json：checkcode和实际断言；morph_geometry_comparison_summary.json：基准61网格17项基底留一精度。\n'
        '七张fig_ch3_rt_*.png：300 DPI验证、Pareto/贡献、调度/裕度、俯仰、三通道滚转、三维几何和三视图。\n'
        'MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt_report.md：VNote研究报告。\n', encoding='utf-8')
    feasible = int(data['strategies'].all_feasible.sum())
    (ROOT.parent/'任务说明.txt').write_text(
        '采用父级任务：MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt；采用算例：固定/逐工况联合Knee，逐马赫状态见策略JSON。\n'
        f'本次正式优化和后处理完成；十策略中{feasible}项五工况全部可行，其余项保留实测失败指标。外部求解器调用0。\n'
        '网格：61份只读原生msh，17项三角交叉运动学重建；留一最大顶点误差门限0.001mm。\n'
        '数值设置：RK4步长0.002s，15/20s时窗；双实现差异小于1e-10，配平残差小于1e-8。\n'
        '报告：results_analysis/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt_report.md。\n'
        f'来源关系：冻结x_b_star_rt.json（Ma12 t90_limit_s=4.5）用于外形、结构厚度、质量安装、参考升阻比和原权重；{n_mass}点质量表用于CG/惯量插值。\n'
        f'{n_mass}构型{n_low_rows}行CBAERO/FastPanel及{n_high_rows//5}构型{n_high_rows}行Fluent表用于105目标多保真/直接高保真竞争模型（{n_conv}收敛/{n_lim}限步）。\n'
        f'{n_non_m00}例新增清单提供流速、动压、参考量和原点；零号30例由合并表复用。原生msh只用于几何重建。\n'
        '执行顺序：输入核对、代理竞争选模、四构型严格留出、凸包内静态筛查、八维控制搜索、双起点前沿末轮精搜、七图及报告。\n'
        '实际一级目录：results_analysis，全部CSV/JSON/MAT/PNG/报告及文件说明；其他既有任务本次未参与。\n', encoding='utf-8')
    print(json.dumps(summary['postprocessing'], ensure_ascii=False))


if __name__ == '__main__':
    main()
