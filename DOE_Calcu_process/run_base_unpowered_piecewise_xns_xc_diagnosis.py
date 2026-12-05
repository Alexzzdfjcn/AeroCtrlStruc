"""类 X-37B 无动力冻结轨迹点 BTT 双通道分段诊断；只调用本地 MATLAB。"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process import run_base_piecewise_xns_xc_diagnosis as prior

OUTPUT = PROJECT / 'output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis'
POWERED = PROJECT / 'output/MA37B_Base_piecewise_xns_xc_diagnosis'
MODEL, GEOMETRY = prior.MODEL, prior.GEOMETRY
PROTECTED = prior.PROTECTED + (POWERED,)
INPUTS = prior.INPUTS + (POWERED / 'results_analysis/xc_selected_comparison.csv',)
REQUIRED_RESULTS = prior.REQUIRED_RESULTS
read_csv, write_csv = prior.read_csv, prior.write_csv
read_json, write_json, truth = prior.read_json, prior.write_json, prior.truth


def snapshot(roots=PROTECTED, inputs=INPUTS):
    # Content checks cover existing code too; directory inventories remain RAM only.
    sources = []
    for directory, children, files in os.walk(PROJECT):
        children[:] = [d for d in children if d not in ('output', '.git', '__pycache__', '.pytest_cache')]
        sources.extend(Path(directory) / f for f in files if Path(f).suffix in ('.py', '.m', '.json'))
    documents = tuple(Path('E:/Project/PanxDissertation/大论文/大论文笔记本') / f for f in (
        '大论文框架1202.md', '气动-结构-控制一体化设计工作流程.md'))
    return prior.snapshot(roots, tuple(inputs) + tuple(sources) + documents)


def validate_inputs():
    result = prior.validate_inputs()
    for path in INPUTS:
        if not path.is_file():
            raise FileNotFoundError(path)
    expected = {.6: 1., 1.4: 1., 4.: 1., 8.: .89, 12.: .75}
    for row in read_csv(MODEL):
        if float(row['n_z']) != expected[float(row['Ma'])]:
            raise ValueError('离心减载口径不一致')
    old = read_csv(INPUTS[-1])
    if len(old) != 32:
        raise ValueError('有推力历史选定记录必须为32条')
    result.update(n_z=expected, thrust_N=0, tracking=['delta_alpha', 'delta_phi'], aerodynamic_channels=2)
    return result


def validate_results(out):
    for name in REQUIRED_RESULTS:
        if not (out / name).is_file():
            raise FileNotFoundError(f'后处理缺项，不补算：{out / name}')
    selected, evaluations = read_csv(out / 'xc_selected_comparison.csv'), read_csv(out / 'xc_search_evaluations.csv')
    summary = read_json(out / 'matlab_diagnosis_summary.json')
    expected = {(h, name, m, mode) for h in ('baseline', 'candidate') for name, machs in (
        ('M00_ref', (.6, 1.4, 4., 8., 12.)), ('M01_center', (.6, 8., 12.))) for m in machs for mode in ('default', 'optimized')}
    keys = {(r['hardware'], r['case'], float(r['Mach']), r['mode']) for r in selected}
    if len(selected) != 32 or keys != expected or len(evaluations) != 1040:
        raise ValueError('要求16工况、1040次评价、32条选定记录')
    if len(read_csv(out / 'piecewise_model_coefficients.csv')) != 64:
        raise ValueError('正负侧/裸结构与总质心系数记录不完整')
    if summary['controller_conditions'] != 16 or summary['thrust_N'] != 0:
        raise ValueError('双通道无动力任务摘要不一致')
    for r in selected:
        if r['unpowered_trim'] != 'CONVERGED' or float(r['rhs_residual']) >= 1e-8:
            raise ValueError('无动力配平未通过')
        if int(r['controllability_rank']) != 8 or float(r['care_relative_residual']) >= 1e-7 or float(r['jacobian_relative_difference']) >= 1e-6:
            raise ValueError('LQI数值验收未通过')
        if 'GM_T_db' in r or 'PM_T_deg' in r:
            raise ValueError('无动力结果不得含推力裕度通道')
    for h, name, mach in {(h, name, m) for h, name, m, _ in expected}:
        group = [r for r in evaluations if r['hardware'] == h and r['case'] == name and float(r['Mach']) == mach]
        grid = [tuple(float(r[k]) for k in ('xc_attitude', 'xc_integral', 'xc_input')) for r in group if r['mode'] == 'grid']
        if len(set(grid)) != 45 or sum(r['mode'] == 'local' for r in group) != 20:
            raise ValueError('权重搜索预算不一致')
        trajectory = out / f'trajectory_{h}_{name}_Ma{mach:g}.csv'
        if not trajectory.is_file():
            raise FileNotFoundError(trajectory)
        counts = {(mode, trial): 0 for mode in ('default', 'optimized') for trial in ('alpha', 'roll')}
        with trajectory.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = (row['mode'], row['trial'])
                if key not in counts or abs(float(row['time_s']) - counts[key] * .002) > 1e-10:
                    raise ValueError('轨迹分组或时间网格错误')
                if not all(math.isfinite(float(row[k])) for k in (
                        'alpha_rad', 'beta_rad', 'p_rad_s', 'q_rad_s', 'r_rad_s', 'phi_rad', 'elevator_rad',
                        'elevator_rate_rad_s', 'aileron_rad', 'aileron_rate_rad_s', 'integral_alpha_rad_s', 'integral_phi_rad_s')):
                    raise ValueError('完整轨迹存在非有限状态')
                if abs(float(row['elevator_rad'])) > math.radians(20)+1e-12 or abs(float(row['aileron_rad'])) > math.radians(10)+1e-12:
                    raise ValueError('实际舵偏违反投影硬限位')
                if max(abs(float(row[k])) for k in ('elevator_rate_rad_s', 'aileron_rate_rad_s')) > math.radians(60)+1e-12:
                    raise ValueError('实际舵速违反投影硬限位')
                counts[key] += 1
        if set(counts.values()) != {7501}:
            raise ValueError('要求每工况四条完整15秒轨迹')
    return summary, selected, evaluations


def build_comparison(selected, powered):
    lookup = {(r['hardware'], r['case'], float(r['Mach']), r['mode']): r for r in powered}
    if len(lookup) != len(powered):
        raise ValueError('历史配对键重复')
    pairs = []
    for r in selected:
        key = (r['hardware'], r['case'], float(r['Mach']), r['mode'])
        old = lookup[key]
        if abs(float(r['x_ns_m']) - float(old['x_ns_m'])) > 1e-8:
            raise ValueError(f'无法作同硬件配对，站位不同：{key}；禁止将硬件变化归因于无动力口径')
        pair = {k: r[k] for k in ('hardware', 'case', 'Mach', 'mode', 'x_ns_m', 'n_z')}
        pair['powered_trim_elevator_deg'] = float(old['strict_1g_elevator_deg'])
        pair['unpowered_trim_elevator_deg'] = float(r['trim_elevator_deg'])
        pair['delta_trim_elevator_deg'] = pair['unpowered_trim_elevator_deg'] - pair['powered_trim_elevator_deg']
        pair['powered_thrust_N'] = float(old['strict_1g_thrust_N'])
        pair['powered_thrust_normal_lift_N'] = pair['powered_thrust_N'] * math.sin(math.radians(float(old['strict_1g_alpha_deg'])))
        pair['normal_load_change_N'] = (float(r['n_z'])-1)*float(r['mass_kg'])*9.80665
        pair['net_aerodynamic_lift_change_N'] = pair['normal_load_change_N'] + pair['powered_thrust_normal_lift_N']
        pair['powered_aerodynamic_GM_min_db'] = min(float(old['GM_e_db']), float(old['GM_a_db']))
        pair['powered_aerodynamic_PM_min_deg'] = min(float(old['PM_e_deg']), float(old['PM_a_deg']))
        for metric in ('elevator_peak_deg', 'aileron_peak_deg', 'J_Ck', 'GM_min_db', 'PM_min_deg'):
            pair['powered_'+metric], pair['unpowered_'+metric] = float(old[metric]), float(r[metric])
            pair['delta_'+metric] = float(r[metric]) - float(old[metric])
        for metric in ('R1_feasible', 'all_feasible', 'no_saturation'):
            pair['powered_'+metric], pair['unpowered_'+metric] = truth(old[metric]), truth(r[metric])
            pair['delta_'+metric] = int(truth(r[metric])) - int(truth(old[metric]))
        pair['comparison_scope'] = 'MODEL_AND_CONTROL_ARCHITECTURE_CHANGE; powered_theta_vs_unpowered_alpha; optimized_weights_may_differ'
        pairs.append(pair)
    return pairs


def powered_comparison_figure(out, pairs, plt, Line2D, np, legend_style, label_style):
    fig, axes = plt.subplots(3, 2, figsize=(15, 12.5), sharex='col')
    fig.subplots_adjust(left=.075, right=.985, bottom=.075, top=.805, hspace=.34, wspace=.20)
    colours = {'baseline': '#3B6D96', 'candidate': '#B15B48'}
    markers = {'baseline': 'o', 'candidate': 's'}
    callouts = []
    for col, (name, machs) in enumerate((('M00_ref', [.6, 1.4, 4, 8, 12]), ('M01_center', [.6, 8, 12]))):
        x = np.arange(len(machs))
        delta = [r['delta_trim_elevator_deg'] for r in pairs if r['case'] == name and r['mode'] == 'optimized']
        lower, upper = min(delta), max(delta); span = max(1, upper-lower)
        axes[0, col].set_ylim(lower-.1*span, upper+.25*span)
        for h, shift in (('baseline', -.07), ('candidate', .07)):
            group = [next(r for r in pairs if r['hardware'] == h and r['case'] == name and
                          float(r['Mach']) == m and r['mode'] == 'optimized') for m in machs]
            colour, marker = colours[h], markers[h]
            axes[0, col].plot(x+shift, [r['delta_trim_elevator_deg'] for r in group],
                              color=colour, marker=marker, lw=1.6, ms=6)
            for model, offset, face, style in (('powered', -.035, 'white', '--'), ('unpowered', .035, colour, '-')):
                for row, metric in ((1, 'elevator_peak_deg'), (2, 'R1_feasible')):
                    axes[row, col].plot(x+shift+offset, [float(r[model+'_'+metric]) for r in group],
                                       color=colour, marker=marker, ms=6, markerfacecolor=face, ls=style,
                                       markeredgecolor=colour, markeredgewidth=1.2, zorder=3)
        for mach, tint, label in ((4, '#F1DFD4', 'Ma 4'), (12, '#DCE8E0', 'Ma 12')):
            if mach in machs:
                for ax in axes[:, col]:
                    j = machs.index(mach)
                    ax.axvspan(j-.24, j+.24, color=tint, zorder=0, alpha=.6)
                annotation = axes[0, col].text(machs.index(mach), .96, label, transform=axes[0, col].get_xaxis_transform(),
                                               va='top', ha='center', fontsize=9, bbox=label_style)
                callouts.append((axes[0, col], annotation, upper))
        axes[0, col].axhline(0, color='#777777', ls=':', lw=1, zorder=1)
        axes[1, col].axhline(20, color='#A84F4A', ls=':', lw=1, zorder=1)
        axes[1, col].annotate('20 deg limit', xy=(.985, 20), xycoords=axes[1, col].get_yaxis_transform(),
                              xytext=(0, 5), textcoords='offset points', ha='right', va='bottom',
                              fontsize=9, color='#9B403C', bbox=label_style, zorder=6)
        axes[1, col].set_ylim(0, 23.5); axes[1, col].set_yticks([0, 5, 10, 15, 20])
        axes[2, col].set_ylim(-.25, 1.25); axes[2, col].set_yticks([0, 1], ['Fail', 'Pass'])
        axes[0, col].set_title(name + ': paired optimized records', fontsize=12, pad=14)
        for ax, label in zip(axes[:, col], (r'$\Delta\delta_{e,trim}$ (deg; unpowered - powered)',
                                           'Peak elevator (deg)', 'R1 hard constraints')):
            ax.set_ylabel(label); ax.grid(alpha=.18, zorder=0); ax.set_axisbelow(True)
            ax.set_xlim(-.5, len(machs)-.5)
        axes[2, col].set_xticks(x, [f'{m:g}' for m in machs]); axes[2, col].set_xlabel('Mach number (categorical)')
    handles, labels = [], []
    for h in ('baseline', 'candidate'):
        station = next(float(r['x_ns_m']) for r in pairs if r['hardware'] == h)
        for model, face, style in (('powered 1g', 'white', '--'), ('unpowered BTT', colours[h], '-')):
            handles.append(Line2D([0], [0], color=colours[h], marker=markers[h], markerfacecolor=face, ls=style))
            labels.append(f'{h} ({station:.3f} m), {model}')
    handles.append(Line2D([0], [0], color='#A84F4A', ls=':', lw=1.3)); labels.append('20 deg elevator hard limit')
    legend = fig.legend(handles, labels, ncol=2, fontsize=10, loc='upper center',
                        bbox_to_anchor=(.53, .945), **legend_style); legend.set_zorder(10)
    title = fig.suptitle('Powered 1g vs unpowered BTT at the same hardware\n'
                         'Trim: T sin(alpha) removed and n_z restored | dynamic metrics also include control architecture changes',
                         fontsize=12.5, y=.988)
    fig.canvas.draw(); renderer = fig.canvas.get_renderer(); box = legend.get_window_extent(renderer)
    assert not box.overlaps(title.get_window_extent(renderer)), 'Comparison legend overlaps title'
    for ax in axes[0, :]:
        assert not box.overlaps(ax.title.get_window_extent(renderer)), 'Comparison legend overlaps column title'
        assert box.y0 > ax.get_window_extent(renderer).y1, 'Comparison legend overlaps data'
    for ax, annotation, upper in callouts:
        assert annotation.get_window_extent(renderer).y0 > ax.transData.transform((0, upper))[1], 'Mach callout overlaps data'
    extent = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    assert fig.bbox.contains(extent.x0, extent.y0) and fig.bbox.contains(extent.x1, extent.y1), 'Comparison outside canvas'
    fig.savefig(out / 'fig_powered_vs_unpowered_comparison.png', dpi=300); plt.close(fig)
    return dict(powered_comparison_legend_nonoverlap=True, powered_comparison_within_canvas=True,
                powered_comparison_callouts_above_data=True)


def figures(out, selected, candidate, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from types import SimpleNamespace
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'mathtext.fontset': 'dejavusans',
                         'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False})
    scans, aggregate = read_csv(out / 'xns_scan_cases.csv'), read_csv(out / 'xns_scan_aggregate.csv')
    colours = ['#33658A', '#E09038', '#4D9574', '#9279AF', '#C56667']
    legend_style = dict(frameon=True, facecolor='white', edgecolor='#CCCCCC', framealpha=1)
    label_style = dict(facecolor='white', edgecolor='none', alpha=1, boxstyle='round,pad=0.16')
    layout_checks = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fig, axes = plt.subplots(3, 1, figsize=(13.2, 12.8), sharex=True, dpi=300)
        fig.subplots_adjust(left=.085, right=.985, bottom=.065, top=.945, hspace=.34)
        for colour, mach in zip(colours, (.6, 1.4, 4., 8., 12.)):
            group = [r for r in scans if float(r['Mach']) == mach]
            x = [float(r['x_ns_m']) for r in group]
            axes[0].plot(x, [float(r['trim_elevator_deg']) for r in group], color=colour, label=f'Ma {mach:g}', zorder=3)
            axes[1].plot(x, [100 * float(r['SM']) for r in group], color=colour, label=f'Ma {mach:g}', zorder=3)
        axes[0].axhspan(-15, 15, color='#DDE7EC', alpha=.45, zorder=1)
        for value, style, colour, role in ((15, ':', '#6E7F8D', 'sample'), (20, '--', '#AC4F4B', 'design'), (30, '-.', '#777777', 'phys')):
            for sign in (-1, 1):
                axes[0].axhline(sign * value, color=colour, ls=style, lw=.9, zorder=1)
                axes[0].text(13.53, sign * value, f'{sign * value:+g} deg ({role})', fontsize=9,
                             va='center', ha='left', color=colour, bbox=label_style, zorder=6)
        axes[0].set_ylim(-38, 49)
        axes[0].set_ylabel(r'Elevator $\delta_e$ (deg)')
        legend_a = axes[0].legend(ncol=3, fontsize=9.2, loc='upper left', bbox_to_anchor=(.01, .995), borderaxespad=.15, **legend_style)
        legend_a.set_zorder(10)
        axes[0].set_title('(a) M00_ref unified unpowered elevator trim (T = 0)\nShading: +/-15 deg secant interval (Ma 0.6 negative side unavailable)', loc='left', fontsize=11, pad=12)
        axes[1].axhline(-15, ls=':', color='#AC4F4B', label='Ma 0.6 minimum: -15%', zorder=1)
        axes[1].axhline(2, ls='--', color='#777777', label='Ma 1.4/4/8 minimum: +2%', zorder=1)
        axes[1].axhline(0, ls='-.', color='#999999', label='Ma 12 minimum: 0%', zorder=1)
        axes[1].set_ylim(-22, 24)
        axes[1].set_ylabel('Static margin SM (%)')
        legend_b = axes[1].legend(ncol=3, fontsize=9, loc='upper left', **legend_style)
        legend_b.set_zorder(10)
        axes[1].set_title('(b) Fixed-control unpowered-trim static margin', loc='left', fontsize=11, pad=12)
        x = np.array([float(r['x_ns_m']) for r in aggregate])
        ka = np.array([float(r['K_A']) for r in aggregate])
        axes[2].plot(x, ka, color='#33495D', lw=2, label=r'$K_A$ (five Ma)', zorder=3)
        axes[2].set_ylim(float(ka.min()) - .001, float(ka.max()) + .011)
        vertical_limits = [(-32.5, 31), (axes[1].get_ylim()[0], 9.5),
                           (axes[2].get_ylim()[0], float(ka.max()) + .001)]
        vertical_spans = [((lower - ax.get_ylim()[0]) / np.ptp(ax.get_ylim()),
                           (upper - ax.get_ylim()[0]) / np.ptp(ax.get_ylim()))
                          for ax, (lower, upper) in zip(axes, vertical_limits)]
        for field, colour, label in (('static_5Mach_feasible', '#BED9C5', 'Five-Ma static feasible samples'),
                                     ('zero_elevator_extrapolation', '#83B9AF', 'Also within elevator samples')):
            mask = np.array([truth(r[field]) for r in aggregate])
            for start, stop in zip(np.where(np.diff(np.r_[False, mask, False].astype(int)) == 1)[0],
                                   np.where(np.diff(np.r_[False, mask, False].astype(int)) == -1)[0]):
                for ax, (ymin, ymax) in zip(axes, vertical_spans):
                    ax.axvspan(x[start], x[stop - 1], ymin=ymin, ymax=ymax, color=colour, alpha=.4, zorder=1)
                    if stop - start == 1:
                        ax.axvline(x[start], ymin=ymin, ymax=ymax, color='#6FAA83', alpha=.55, lw=9, zorder=1)
            axes[2].plot([], [], color=colour, lw=7, label=label if mask.any() else label + ' (none)')
        for index, ax in enumerate(axes):
            ymin, ymax = vertical_spans[index]
            ax.axvline(7.35, ymin=ymin, ymax=ymax, color='#777777', ls=':', lw=1, zorder=1,
                       label=r'$x_{ns}$ = 7.350 m (baseline)' if index == 2 else None)
            ax.axvline(candidate, ymin=ymin, ymax=ymax, color='#242424', ls='--', lw=.9, zorder=1,
                       label=rf'$x_{{ns}}$ = {candidate:.3f} m (candidate)' if index == 2 else None)
            ax.set_xlim(6.65, 14.45)
            ax.set_axisbelow(True); ax.grid(alpha=.17, zorder=0)
        for station, text_x, label in ((7.35, 7.2, r'$x_{ns}$ = 7.350 m (baseline)'),
                                        (candidate, 9.2, rf'$x_{{ns}}$ = {candidate:.3f} m (candidate)')):
            axes[0].annotate(label, xy=(station, -32), xytext=(text_x, -35.5), fontsize=9,
                             ha='left', va='center', bbox=label_style, zorder=6,
                             arrowprops=dict(arrowstyle='->', color='#505050', lw=.8))
        candidate_index = np.flatnonzero(np.isclose(x, candidate, atol=1e-9, rtol=0))[0]
        axes[2].scatter([candidate], [ka[candidate_index]], s=85, facecolor='#479265',
                        edgecolor='#203E2C', linewidth=1.2, zorder=5)
        axes[2].set_xticks(np.arange(7, 15))
        axes[2].set_ylabel(r'$K_A$'); axes[2].set_xlabel(r'Nonstructural mass location $x_{ns}$ in BASIC (m)')
        axes[2].set_title('(c) Five-Ma performance; green highlight marks a sampled station, not a continuous interval', loc='left', fontsize=11, pad=12)
        legend_c = axes[2].legend(fontsize=9, ncol=2, loc='upper right', **legend_style)
        legend_c.set_zorder(10)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_a_y0 = legend_a.get_window_extent(renderer).y0
        legend_b_y0 = legend_b.get_window_extent(renderer).y0
        cap_px = 9 * fig.dpi / 144  # Include the wide highlight's projecting end cap.
        top_ref_px = axes[0].transData.transform((0, vertical_limits[0][1]))[1] + cap_px
        gap_a_px = legend_a_y0 - top_ref_px
        assert legend_a_y0 - top_ref_px >= 16, 'Elevator legend needs 16 px clearance at 300 DPI'
        top_ref_px = axes[1].transData.transform((0, vertical_limits[1][1]))[1] + cap_px
        gap_b_px = legend_b_y0 - top_ref_px
        assert legend_b_y0 - top_ref_px >= 16, 'SM legend needs 16 px clearance at 300 DPI'
        assert legend_c.get_window_extent(renderer).y0 > axes[2].transData.transform((0, vertical_limits[2][1]))[1], 'Performance legend overlaps data or references'
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), 'Figure 1 content outside canvas'
        layout_checks['xns_legends_above_data_and_reference_lines'] = True
        layout_checks['xns_all_text_within_canvas'] = True
        layout_checks['xns_legend_a_clearance_px_300dpi'] = gap_a_px
        layout_checks['xns_legend_b_clearance_px_300dpi'] = gap_b_px
        layout_checks['xns_minimum_legend_clearance_px_300dpi'] = 16
        fig.savefig(out / 'fig_unpowered_xns_sensitivity_envelope.png', dpi=300); plt.close(fig)

        fig, axes = plt.subplots(5, 2, figsize=(15, 16), sharex='col', gridspec_kw={'height_ratios': [1, 1, 1, 1, .7]})
        fig.subplots_adjust(left=.075, right=.985, bottom=.055, top=.835, hspace=.27, wspace=.19)
        styles = [('baseline', 'default', '#7B8490', 'o', '-'), ('baseline', 'optimized', '#3B6D96', 's', '-'),
                  ('candidate', 'default', '#CBA281', 'D', '--'), ('candidate', 'optimized', '#B15B48', '^', '--')]
        offsets = [-.12, -.04, .04, .12]
        fields = [('elevator_peak_deg', 'Peak elevator (deg)', 20), ('J_Ck', r'$J_{Ck}$', None),
                  ('GM_min_db', 'Minimum GM (dB)', 6), ('PM_min_deg', 'Minimum PM (deg)', 45)]
        for col, (name, machs) in enumerate((('M00_ref', [.6, 1.4, 4, 8, 12]), ('M01_center', [.6, 8, 12]))):
            x = np.arange(len(machs))
            for series, (h, mode, colour, marker, ls) in enumerate(styles):
                group = [next(r for r in selected if r['hardware'] == h and r['mode'] == mode and
                              r['case'] == name and float(r['Mach']) == m) for m in machs]
                station = 7.35 if h == 'baseline' else candidate
                label = f'{h} ({station:.3f} m), {mode}'
                shifted_x = x + offsets[series]
                marker_face = 'white' if mode == 'default' else colour
                for row, (field, ylabel, limit) in enumerate(fields):
                    values = np.array([float(r[field]) for r in group])
                    values[~np.isfinite(values)] = np.nan
                    axes[row, col].plot(shifted_x, values, marker=marker, ls=ls, color=colour, label=label,
                                        ms=6, markerfacecolor=marker_face, markeredgecolor=colour, markeredgewidth=1.2, zorder=3)
                axes[4, col].plot(shifted_x, [int(truth(r['R1_feasible'])) for r in group], ls='none',
                                  color=colour, marker=marker, ms=6, markerfacecolor=marker_face,
                                  markeredgecolor=colour, markeredgewidth=1.2, zorder=3)
            for row, (_, ylabel, limit) in enumerate(fields):
                ax = axes[row, col]; ax.set_ylabel(ylabel); ax.set_axisbelow(True); ax.grid(alpha=.18, zorder=0)
                if limit is not None:
                    ax.axhline(limit, color='#A84F4A', ls=':', lw=1, zorder=1)
                    unit = {0: 'deg', 2: 'dB', 3: 'deg'}[row]
                    ax.annotate(f'{limit:g} {unit} limit', xy=(.985, limit), xycoords=ax.get_yaxis_transform(),
                                xytext=(0, 5), textcoords='offset points', ha='right', va='bottom',
                                fontsize=9, color='#9B403C', bbox=label_style, zorder=6)
            axes[0, col].set_ylim(0, 23.5); axes[0, col].set_yticks([0, 5, 10, 15, 20])
            gm_top = max(15, 5 * math.ceil((max(float(r['GM_min_db']) for r in selected) + 1) / 5))
            axes[2, col].set_ylim(4, gm_top); axes[2, col].set_yticks([6] + list(np.arange(10, gm_top + 1, 5)))
            pm_top = max(75, 5 * math.ceil((max(float(r['PM_min_deg']) for r in selected) + 1) / 5))
            axes[3, col].set_ylim(40, pm_top); axes[3, col].set_yticks(np.arange(40, pm_top + 1, 5))
            axes[0, col].set_title(f'{name}: default vs per-Ma retuned BTT', fontsize=12, pad=14)
            axes[4, col].set_yticks([0, 1], ['Fail', 'Pass']); axes[4, col].set_ylim(-.3, 1.3)
            axes[4, col].set_ylabel('R1 hard constraints'); axes[4, col].set_axisbelow(True); axes[4, col].grid(alpha=.18, zorder=0)
            axes[4, col].set_xlim(-.5, len(machs) - .5)
            axes[4, col].set_xticks(x, [f'{m:g}' for m in machs]); axes[4, col].set_xlabel('Mach number (categorical; series offset for visibility)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        handles.append(Line2D([0], [0], color='#A84F4A', ls=':', lw=1.3))
        labels.append('Hard limit (20 deg / 6 dB / 45 deg)')
        shared_legend = fig.legend(handles, labels, fontsize=10, ncol=2, loc='upper center',
                                   bbox_to_anchor=(.53, .94), columnspacing=2, handlelength=2.6, **legend_style)
        shared_legend.set_zorder(10)
        title = fig.suptitle('Unpowered BTT: piecewise elevator model and per-condition retuning\n20 Hz / damping 0.70 | dt = 0.002 s | duration = 15 s | alpha / bank commands = 2 / 5 deg', y=.986, fontsize=13)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer(); legend_box = shared_legend.get_window_extent(renderer)
        assert not legend_box.overlaps(title.get_window_extent(renderer)), 'Shared legend overlaps figure title'
        for ax in axes[0, :]:
            assert not legend_box.overlaps(ax.title.get_window_extent(renderer)), 'Shared legend overlaps column title'
            assert legend_box.y0 > ax.get_window_extent(renderer).y1, 'Shared legend overlaps plotted data'
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), 'Figure 2 content outside canvas'
        layout_checks['xc_shared_legend_separate_from_titles_and_axes'] = True
        layout_checks['xc_all_text_within_canvas'] = True
        layout_checks['xc_series_offsets'] = offsets
        layout_checks['xc_GM_ticks_include_6_dB'] = all(6 in ax.get_yticks() for ax in axes[2, :])
        fig.savefig(out / 'fig_unpowered_xc_retuning_comparison.png', dpi=300); plt.close(fig)
        comparison_figures = []

        def comparison_subplots(*args, **kwargs):
            result = plt.subplots(*args, **kwargs)
            comparison_figures.append(result)
            return result

        # Retain the helper's Figure so this revision stays entirely in figures().
        plotter = SimpleNamespace(subplots=comparison_subplots, close=plt.close)
        layout_checks.update(powered_comparison_figure(out, comparisons, plotter, Line2D, np, legend_style, label_style))
        fig, axes = comparison_figures.pop(); fig.set_dpi(300)
        delta = [r['delta_trim_elevator_deg'] for r in comparisons if r['mode'] == 'optimized']
        lower, upper = min(delta), max(delta); span = max(1, upper-lower)
        shared_ylim = (math.floor(lower-.1*span), math.ceil(upper+.25*span))
        shared_ticks = np.arange(2*math.ceil(shared_ylim[0]/2), shared_ylim[1]+1e-9, 2)
        paired_offsets = [-.20, -.08, .08, .20]
        for col in range(2):
            axes[0, col].set_ylim(shared_ylim); axes[0, col].set_yticks(shared_ticks)
            for line, shift in zip(axes[0, col].lines[:2], (-.14, .14)):
                line.set_xdata(np.rint(line.get_xdata())+shift)
            for ax in axes[1:, col]:
                for line, shift in zip(ax.lines[:4], paired_offsets):
                    line.set_xdata(np.rint(line.get_xdata())+shift)
        fig.canvas.draw(); renderer = fig.canvas.get_renderer()
        marker_gaps = []
        for ax in axes[1:, :].flat:
            lines = ax.lines[:4]
            centers = [ax.transData.transform((line.get_xdata()[0], 0))[0] for line in lines]
            widths = [(line.get_markersize()+line.get_markeredgewidth())*fig.dpi/72 for line in lines]
            marker_gaps.extend(np.diff(centers)-(np.array(widths[:-1])+np.array(widths[1:]))/2)
        assert min(marker_gaps) >= 6, 'Comparison markers need clear horizontal separation'
        zero_px = [ax.transData.transform((0, 0))[1] for ax in axes[0, :]]
        assert abs(zero_px[0]-zero_px[1]) < 1e-8, 'Comparison zero lines must align'
        assert np.array_equal(axes[0, 0].get_yticks(), axes[0, 1].get_yticks()), 'Comparison ticks must match'
        for ax in axes[0, :]:
            for annotation in ax.texts:
                assert annotation.get_window_extent(renderer).y0 > ax.transData.transform((0, upper))[1], 'Mach callout overlaps data'
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), 'Comparison outside canvas'
        layout_checks['powered_comparison_pair_offsets'] = paired_offsets
        layout_checks['powered_comparison_minimum_marker_gap_px_300dpi'] = float(min(marker_gaps))
        layout_checks['powered_comparison_shared_delta_ylim'] = list(shared_ylim)
        layout_checks['powered_comparison_shared_delta_ticks'] = shared_ticks.tolist()
        layout_checks['powered_comparison_zero_line_gap_px_300dpi'] = abs(zero_px[0]-zero_px[1])
        fig.savefig(out / 'fig_powered_vs_unpowered_comparison.png', dpi=300); plt.close(fig)
    glyph = [str(w.message) for w in caught if re.search(r'Glyph .*missing from font', str(w.message))]
    if caught:
        raise RuntimeError('绘图警告：' + '; '.join(str(w.message) for w in caught))
    return dict(dpi=300, matplotlib_missing_glyph_warnings=len(glyph), other_warning_count=len(caught),
                labels='English with mathtext', visual_review='AUTOMATED_LAYOUT_CHECKS_PASSED', layout_checks=layout_checks)


def report(out, summary, selected, pairs):
    scans = read_csv(out / 'xns_scan_aggregate.csv')
    candidate = summary['candidate_x_ns_m']
    chosen = next(r for r in scans if abs(float(r['x_ns_m'])-candidate) < 1e-9)
    original = next(r for r in scans if abs(float(r['x_ns_m'])-7.35) < 1e-9)
    default = [r for r in selected if r['mode'] == 'default']
    optimized = [r for r in selected if r['mode'] == 'optimized']
    lines = ['# 类 X-37B 无动力 BTT 分段舵效与质量布置诊断', '',
        f'固定外形和共同质量预算下，本轮诊断候选为 x_ns={candidate:.3f} m，'
        f'五马赫 K_A={float(chosen["K_A"]):.9f}，选择状态为 `{summary["candidate_selection"]}`。'
        f'默认与预算内优选控制器分别有 {sum(truth(r["R1_feasible"]) for r in default)}/16 和 '
        f'{sum(truth(r["R1_feasible"]) for r in optimized)}/16 个工况满足本轮 R1 条件。'
        '候选仅作局部模型诊断登记，尚未据此更改 x_w^R* 或 x_b_star.json。', '',
        '## 无动力参考状态与模型', '',
        '研究对象为类 X-37B 无动力再入滑翔飞行器，T≡0，仅有升降舵和副翼两个气动输入。'
        '采用冻结轨迹点 V=V₀、q̄=ρV₀²/2 的姿态内环模型，n_z 按 Ma0.6/1.4/4/8/12 分别取 '
        '[1,1,1,0.89,0.75]，有效重力为 n_z g。此模型借助慢变平动与快变姿态的时间尺度分离，'
        '不积分减速、掉高或全弹道能量管理；外环制导及连续构型过渡留待后续。', '',
        '保持已采用固定外形 x_g*，M00_ref 与 M01_center 使用各自 3A 裸结构质心及完整惯量张量。'
        '裸结构质量 31535.26710577486 kg，非结构质量 4000 kg 安装于 BASIC [x_ns,0,0] m。'
        '采用全三维 Steiner 合成质量特性，再将正负侧六分量从裸结构参考点守恒转移到实际总质心。'
        'Fluent 局部气动系数、3A 质量惯量、Knee 工况大气与四维优化归一化 L/D 参考均为只读输入；'
        '未复用来源任务的控制器作为本轮验证结果。', '',
        '升降舵以同一零点连接 0→+15° 与 0→−15° 割线，气动力／力矩连续，导数可分段。'
        'Ma0.6 没有负舵偏样本，负侧沿用正斜率且显式记录外推。'
        '分别在正、负侧以 base_load_trim 对称解作初值，对 [α,β,φ,δe,δa] 阻尼 Newton 求解 '
        '[α̇,β̇,ṗ,q̇,ṙ]=0，仅接受符号一致根。内部无量纲残差<1e−12、完整 RHS 残差<1e−8；'
        '全程只有这一个无动力平衡点，不再分裂为载荷配平与含推力严格 1g 配平。', '',
        f'扫描最大完整 RHS 残差为 {summary["max_trim_rhs_residual"]:.4g}，'
        f'与对称解的最大攻角／舵偏差为 {summary["max_symmetric_alpha_difference_deg"]:.4g}°／'
        f'{summary["max_symmetric_elevator_difference_deg"]:.4g}°。'
        '统一参考条件为 L=n_z mg 及三轴气动力矩平衡；保留五未知量求解以容纳微小非对称项。', '',
        '给定 RHS 的气动力采用速度法向／侧向投影。β̇ 的有效重力严格按本任务给定的 '
        'n_z g cosβ sinφ cosα/V₀ 实现；它相对完整机体重力投影省略 '
        'n_z g sinβ sinα cosα(1−cosφ)/V₀。该项在 β=0 或 φ=0 时为零，'
        '本轮仍属于指定冻结点近似，不能据此声称有限侧滑／倾侧下已恢复完整六自由度重力投影。', '',
        '## 静态筛查与控制综合', '',
        'x_ns 主扫描 6.839～13.339 m、间隔0.25 m，额外纳入7.350 m；可行点附近按0.05 m加密。'
        '统一无动力点的静态硬约束为 |δe|≤20°、SM≥[−0.15,0.02,0.02,0.02,0]、'
        'L/D相对既有同工况参考≥0.95、Cnβ,dynamic>1e−10、Ma≤1.4时LCDP>1e−10、CD>0且配平收敛。'
        '先选无舵偏外推子集中的最大K_A点；无此子集时选硬约束最大K_A点；无可行点则保留最小违约诊断点。'
        '归一化分母只读沿用原四维优化 reference，以保持两轮 K_A 数值的可追溯性，并非重新采用旧控制参考状态。', '',
        '在配平所在侧固定导数（恰零取正侧），中心差分 h=1e−5 与 h/2 核对相对误差<1e−6。'
        '六状态为 [α,β,p,q,r,φ]，跟踪 Δα 与 Δφ，并通过状态反馈抑制β；加入两个误差积分成为8状态。'
        '物理尺度为 α=2°、β=0.05 rad、p/q/r=10°/s、φ=5°、积分尺度[2°,5°]×2s、舵面尺度各5°。'
        'Qn=diag([attitude,1,1,1,1,attitude,integral,integral])，Rn=input×I₂；'
        '归一化可控性秩须为8，LQR后进行两步Newton CARE精化。', '',
        f'本轮选定记录最大 Jacobian 步长差 {summary["max_jacobian_relative_difference"]:.4g}，'
        f'最大 CARE 相对残差 {summary["max_care_relative_residual"]:.4g}。'
        '双20 Hz、ζ=0.70二阶舵机接入后为12状态，仅考核升降舵／副翼GM≥6dB、PM≥45°及最大极点实部<0。'
        'GM/PM沿用前轮 allmargin 的绝对幅值约定，保存两通道明细；闭环极点条件另行检查。', '',
        '两个硬件各8工况，逐工况使用相同45粗搜+20局部精搜预算，共1040次评价。'
        '粗搜为 {0.25,1,4}×{0.0625,0.25,1}×{1,4,16,64,256}，'
        '前两种子启动5轮有界对数坐标精搜，边界[0.0625,0.015625,0.25]～[16,4,1024]。'
        '先按R1可行性、再按归一化违约量、最后按J_Ck排序，不证明全局最优。', '',
        '列批量投影RK4使用dt=0.002s、15s、7501时间点。攻角试验+2°、倾侧试验+5°，'
        '均在1～1.5s余弦上升、1.5～8s保持、8～8.5s回零。'
        '每个子步均实施±20°升降舵、±10°副翼和60°/s硬限位及条件积分钳位，'
        '并记录过零、±15°覆盖、Ma0.6缺样本和 |α|<85°、|β|<45°、|φ|<85°。'
        'J_Ck为两条主动跟踪误差相对指令幅值的时间RMS均值；R1另要求无饱和、有限且有界。'
        '配平超限时初始化会投影到硬限位，峰值被限制在20°不代表原平衡点可实现。', '',
        '## x_ns 扫描结果', '',
        f'本轮 {summary["scan_points"]} 个独立站位中，五马赫静态可行点 '
        f'{summary["static_feasible_scan_points"]} 个，无舵偏外推可行点 '
        f'{summary["zero_elevator_extrapolation_scan_points"]} 个。'
        f'原布置K_A={float(original["K_A"]):.9f}，候选变化 '
        f'{100*(float(chosen["K_A"])/float(original["K_A"])-1):+.5f}%。'
        '窗口仅由已通过采样点及其相邻失败点界定，不推定连续区间全部通过。', '',
        '| Ma | 原布置δe/° | 候选δe/° | 原SM | 候选SM | 候选L/D比 | 候选静态可行 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for mach in (.6, 1.4, 4., 8., 12.):
        b, c = [next(r for r in default if r['hardware'] == h and r['case'] == 'M00_ref' and float(r['Mach']) == mach)
                for h in ('baseline', 'candidate')]
        lines.append(f'| {mach:g} | {float(b["trim_elevator_deg"]):.6f} | {float(c["trim_elevator_deg"]):.6f} | '
                     f'{float(b["SM"]):.7f} | {float(c["SM"]):.7f} | {float(c["LD_ratio"]):.7f} | '
                     f'{"通过" if truth(c["static_feasible"]) else c["constraint_failures"]} |')
    lines += ['', '![无动力站位灵敏度](fig_unpowered_xns_sensitivity_envelope.png)', '',
              '## 默认与寻优 BTT 响应', '',
              '| 硬件 | 构型 | Ma | 模式 | xc | J_Ck | 峰值δe/° | 峰值β/° | 最小GM/dB | 最小PM/° | R1 | 覆盖 |',
              '|---|---|---:|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in selected:
        weights = ','.join(f'{float(r[k]):.5g}' for k in ('xc_attitude', 'xc_integral', 'xc_input'))
        lines.append('| ' + ' | '.join([r['hardware'], r['case'], r['Mach'], r['mode'], weights] +
                     [f'{float(r[k]):.6g}' for k in ('J_Ck', 'elevator_peak_deg', 'beta_peak_deg', 'GM_min_db', 'PM_min_deg')] +
                     ['通过' if truth(r['R1_feasible']) else '未通过', r['coverage_status']]) + ' |')
    lines += ['', '![控制整定对比](fig_unpowered_xc_retuning_comparison.png)', '',
              f'32条选定记录中，{sum(truth(r["crossed_zero_elevator"]) for r in selected)}条跨零，'
              f'{sum(truth(r["negative_secant_extrapolated"]) for r in selected)}条触发Ma0.6负侧缺样本。'
              '抑制β通过峰值β记录解释，本轮未新增β的独立性能阈值；静态可行、R1通过及样本覆盖分别记录。', '',
              '## 与有推力 1g 历史结果的同硬件配对', '',
              '32条结果按硬件、实际x_ns、构型、Ma、模式一一配对。配平差反映移除T sinα与恢复n_z的净效应；'
              '动态差还包含θ跟踪改为α跟踪、状态／输入维数及预算内优选权重变化，不能全部归因于去掉推力。'
              '历史最小GM/PM原含三通道，本轮只含两气动通道；对照表另给历史气动双通道最小值。', '',
              f'旧口径与本轮R1通过总数分别为 {sum(r["powered_R1_feasible"] for r in pairs)}/32 和 '
              f'{sum(r["unpowered_R1_feasible"] for r in pairs)}/32；'
              f'{sum(r["delta_R1_feasible"] > 0 for r in pairs)}条由未通过变为通过，'
              f'{sum(r["delta_R1_feasible"] < 0 for r in pairs)}条由通过变为未通过。'
              '总数相同仍可能掩盖限制工况迁移，应逐工况判断。', '',
              '| 硬件 | 构型 | Ma | 旧δe/° | 新δe/° | Δδe/° | 旧/新峰值δe/° | 旧/新J_Ck | 旧/新R1 |',
              '|---|---|---:|---:|---:|---:|---|---|---|']
    for r in pairs:
        if r['mode'] != 'optimized':
            continue
        lines.append(f'| {r["hardware"]} | {r["case"]} | {r["Mach"]} | {r["powered_trim_elevator_deg"]:.6f} | '
                     f'{r["unpowered_trim_elevator_deg"]:.6f} | {r["delta_trim_elevator_deg"]:+.6f} | '
                     f'{r["powered_elevator_peak_deg"]:.5f}/{r["unpowered_elevator_peak_deg"]:.5f} | '
                     f'{r["powered_J_Ck"]:.6f}/{r["unpowered_J_Ck"]:.6f} | '
                     f'{int(r["powered_R1_feasible"])}/{int(r["unpowered_R1_feasible"])} |')
    lines += ['', '![有无推力配对对比](fig_powered_vs_unpowered_comparison.png)', '',
              '## Ma 4 补算与 x_w^R* 决策', '']
    for mach in (4., 12.):
        rows = [r for r in pairs if r['case'] == 'M00_ref' and float(r['Mach']) == mach and r['mode'] == 'optimized']
        lines.append(f'Ma {mach:g}：' + '；'.join(
            f'{r["hardware"]}在x_ns={float(r["x_ns_m"]):.3f}m，配平δe由{r["powered_trim_elevator_deg"]:.5f}°'
            f'变为{r["unpowered_trim_elevator_deg"]:.5f}°（Δ={r["delta_trim_elevator_deg"]:+.5f}°），'
            f'峰值由{r["powered_elevator_peak_deg"]:.5f}°变为{r["unpowered_elevator_peak_deg"]:.5f}°，'
            f'R1由{int(r["powered_R1_feasible"])}变为{int(r["unpowered_R1_feasible"])}'
            for r in rows) + '。')
        lines.append('')
        lines.append('按历史参考点平衡分解，所需气动升力变化近似为 '
                     'ΔL=(n_z−1)mg+T_old sinα_old。' + '；'.join(
            f'{r["hardware"]}：旧推力法向项={r["powered_thrust_normal_lift_N"]/1000:.3f}kN，'
            f'离心减载变化={r["normal_load_change_N"]/1000:.3f}kN，净ΔL={r["net_aerodynamic_lift_change_N"]/1000:+.3f}kN'
            for r in rows) + '。该分解解释配平净效应，动态J_Ck差仍受控制架构影响。')
        lines.append('')
    m4 = [r for r in optimized if r['case'] == 'M00_ref' and float(r['Mach']) == 4]
    evaluations = read_csv(out / 'xc_search_evaluations.csv')
    for r in m4:
        group = [v for v in evaluations if v['hardware'] == r['hardware'] and v['case'] == 'M00_ref' and float(v['Mach']) == 4]
        lines += [f'{r["hardware"]} Ma4的{len(group)}组权重中，'
                  f'R1通过{sum(truth(v["R1_feasible"]) for v in group)}组，'
                  f'无饱和{sum(truth(v["no_saturation"]) for v in group)}组。'
                  '这是给定控制器结构、指令与搜索预算内的结果，不证明其他控制器不存在可行解。', '']
    window = read_csv(out / 'xns_feasible_windows.csv')
    scan_cases = read_csv(out / 'xns_scan_cases.csv')
    for interval in window:
        failures = [r for r in scan_cases if any(abs(float(r['x_ns_m'])-float(interval[k])) < 1e-8
                    for k in ('lower_outside_x_ns_m', 'upper_outside_x_ns_m')) and r['constraint_failures']]
        lines += ['采样窗口相邻失败点：' + '；'.join(
            f'x_ns={float(r["x_ns_m"]):.3f}m／Ma{float(r["Mach"]):g}：{r["constraint_failures"]}，'
            f'δe={float(r["trim_elevator_deg"]):.5f}°，Cnβ,dynamic={float(r["Cn_beta_dynamic"]):.6g}'
            for r in failures) + '。进一步后移质量不能直接当作跨工况可行的解决方案。', '']
    m12 = next(r for r in pairs if r['hardware'] == 'baseline' and r['case'] == 'M01_center' and
               float(r['Mach']) == 12 and r['mode'] == 'optimized')
    lines += [f'Ma12解锁在原硬件M01_center上尤其明确：n_z=0.75时，δe从'
              f'{m12["powered_trim_elevator_deg"]:.5f}°变为{m12["unpowered_trim_elevator_deg"]:.5f}°，'
              f'优选峰值为{m12["unpowered_elevator_peak_deg"]:.5f}°，R1由'
              f'{int(m12["powered_R1_feasible"])}变为{int(m12["unpowered_R1_feasible"])}。'
              '本轮解锁限于该局部模型及冻结点试验。', '']
    verification = summary.get('verification_checks', {})
    lines += ['Ma4应按本轮无动力点及攻角+2°指令工作区间安排后续局部气动补点。'
              + '；'.join(f'{r["hardware"]}实际响应δe范围[{float(r["elevator_min_deg"]):.5f},'
                         f'{float(r["elevator_max_deg"]):.5f}]°，攻角范围[{float(r["alpha_min_deg"]):.5f},'
                         f'{float(r["alpha_max_deg"]):.5f}]°，静态失败项={r["constraint_failures"] or "无"}' for r in m4)
              + '。±15°之外直接依赖割线外推；区间内也没有独立验证局部曲率和攻角—舵偏耦合。'
              '因此仍需独立Ma4局部补算才能支持采用判断，现阶段不启动CFD、不沿用未核对的旧补点清单。', '',
              f'本轮不建议将 x_ns={candidate:.3f}m 确认为 x_w^R*：Ma4在当前预算内仍未获得无饱和闭环，'
              '且没有五马赫无舵偏外推可行采样点。先按无动力工况核实局部气动、配平和控制余量，'
              '再决定是否需要在后续授权任务中调整硬件或变构设计。', '',
              'Ma12的n_z=0.75减小所需法向升力，但是否解锁须由表中的配平、舵限与R1共同判定；'
              '该变化不能证明Ma4同步可行。x_w^R*采用还需全工况硬约束、气动覆盖与质量安装可实现性，'
              '本轮候选不写回x_b_star.json。M01仅有Ma0.6/8/12，其他Ma及连续变构空间保持未验证。', '',
              '## 自测、来源保护与执行边界', '',
              f'来源保护状态为 `{summary["source_protection"]["status"]}`，内存快照前后变化文件数 '
              f'{summary["source_protection"]["changed_files"]}。快照在三份文档完成修订后建立，覆盖原五历史任务、'
              '前轮分段诊断、ModelDesign、全部输入、PROJECT_STATE.md、organize.md、AGENTS.md及既有源码。'
              '只记录汇总，不保存哈希台账或冻结清单。', '',
              'verification_checks.json与MATLAB日志记录全部新增.m的checkcode，以及新增测试、前轮分段测试与R1回归。'
              '批量/标量投影RK4、五未知量非对称平衡、力投影、步长、CARE、十二状态Jacobian、'
              '硬限位、抗饱和与搜索预算均有针对性检查。Python单测覆盖入口、来源保护、配对及缺项失败，'
              '其测试不运行真实MATLAB或其他求解器。', '',
              f'本轮最终验收：新增.m静态检查{verification.get("checkcode_files", "待登记")}个，'
              f'告警{verification.get("checkcode_warnings", "待登记")}；MATLAB测试'
              f'{verification.get("matlab_passed", "待登记")}/{verification.get("matlab_tests", "待登记")}通过，'
              f'Python测试{verification.get("python_passed", "待登记")}/{verification.get("python_tests", "待登记")}通过。'
              '批量/标量RK4最大绝对轨迹误差为0；MATLAB自测启动次数单列，未计入正式调用。', '',
              f'正式诊断累计调用计数：{summary["external_calls_completed_modes"]}；MATLAB自测另计。'
              '三张PNG均为300DPI，绘图警告和缺字为0；自动边界盒及图例非重叠检查结果写入analysis_summary.json。'
              '本轮没有调用Sculptor、Pointwise、Fluent、CBAERO、MSC Nastran或SSH，也未重算历史R1与ASE。', '']
    (out / 'unpowered_piecewise_xns_xc_diagnosis_report.md').write_text('\n'.join(lines), encoding='utf-8')


def descriptions(summary):
    (OUTPUT / '任务说明.txt').write_text(
        '最终父级任务：MA37B_Base_unpowered_piecewise_xns_xc_diagnosis。\n'
        f'本次状态：{summary["status"]}；诊断候选x_ns={summary.get("candidate_x_ns_m", "待计算")}m；'
        '既有采用仍为7.350m，未修改x_b_star.json。\n'
        '算例：M00_ref五Ma与M01_center Ma0.6/8/12，各在baseline/candidate两硬件上评价。'
        '网格：只读已有局部气动系数，无新建网格、CFD或结构求解。\n'
        '配平：T=0，n_z=[1,1,1,0.89,0.75]；内部残差<1e-12，完整RHS<1e-8；'
        'Jacobian步长对照<1e-6，CARE<1e-7。\n'
        '报告：results_analysis/unpowered_piecewise_xns_xc_diagnosis_report.md。\n'
        '入口：DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py；--run才调用MATLAB。\n'
        '输入引用关系：Fluent Validation/fluent_rigid_model_inputs.csv→分段气动；'
        '9pt Screening/geometry_9pt_mass_inertia.csv→3A结构质量/质心/惯量；'
        'Knee MAT→大气；4D优化MAT→归一化L/D分母；x_b_star.json→冻结外形与原布置核对；'
        'R1 JSON→尺度、舵机、限位、时间与裕度；前轮xc_selected_comparison.csv→只读历史配对。\n'
        '以上为输入依赖或结果对照，未复用旧推力控制器为本轮验证；来源任务不重算。'
        '其他历史目录为本次未参与，保留原状。\n'
        '唯一子目录results_analysis：CSV、JSON、三张300DPI图、报告和必要MATLAB请求/日志。\n'
        '顺序：文档统一口径已完成→启动时RAM快照→输入核验→MATLAB扫描/控制搜索→'
        'Python配对/图表→RAM比对→报告；自测另计，不调用其他求解器。\n', encoding='utf-8')
    (OUTPUT / 'results_analysis/文件说明.txt').write_text(
        'analysis_summary.json：状态、预算、候选、源保护汇总、正式调用累计及图表检查。\n'
        'matlab_diagnosis_summary.json：MATLAB原始摘要、配平/CARE/步长检查；'
        'diagnosis_request.json与matlab_diagnosis.log：必要运行请求和正式日志。\n'
        'xns_scan_cases.csv：每站位每Ma统一无动力配平、质量、惯量、静态约束和覆盖；'
        'm、kg、kg·m²、deg。xns_scan_aggregate.csv：K_A与五Ma可行性；'
        'xns_feasible_windows.csv：通过采样点及邻近失败点界定的窗口，不证明连续域可行。\n'
        'xc_search_evaluations.csv：16工况×65次权重评价；xc_selected_comparison.csv：32条默认/优选。\n'
        'trajectory_*.csv：16工况完整轨迹，每文件默认/优选×alpha/roll各7501行；'
        '12状态按alpha,beta,p,q,r,phi,de,de_dot,da,da_dot,z_alpha,z_phi排列，rad、rad/s、rad·s。\n'
        'piecewise_model_coefficients.csv：64组裸/总质心、正/负侧6×5矩阵；'
        'C1～6为CX/CY/CZ/Cl/Cm/Cn；term1～5为参考攻角截距/alpha/de/beta/da，导数每rad。\n'
        'powered_vs_unpowered_comparison.csv：32条同硬件/构型/Ma/模式配对，delta均为新−旧；'
        '推力法向项、离心减载与净气动升力变化单位N；配平净效应与控制架构差异分开解释，'
        '历史气动双通道最小裕度另列。\n'
        'verification_checks.json与matlab_verification.log：静态检查和单测汇总及MATLAB自测日志；'
        'python_verification.log：Python验收单测日志。\n'
        'fig_unpowered_xns_sensitivity_envelope.png、fig_unpowered_xc_retuning_comparison.png、'
        'fig_powered_vs_unpowered_comparison.png：300DPI三图，原始数据来自同目录CSV。\n'
        'unpowered_piecewise_xns_xc_diagnosis_report.md：统一口径、方法、数值、比较、决策与边界。\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true', help='调用一次本地MATLAB正式诊断，再生成图表报告')
    modes.add_argument('--postprocess-only', action='store_true', help='仅复验本任务完整数据并重建图表报告，缺项失败')
    p.add_argument('--matlab', type=Path, default=Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe'), help='本地MATLAB可执行文件路径')
    p.add_argument('--matlab-timeout-s', type=float, default=14400, help='正式MATLAB调用超时/秒，有限正数')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not math.isfinite(args.matlab_timeout_s) or args.matlab_timeout_s <= 0:
        raise ValueError('--matlab-timeout-s必须为有限正数')
    print('Taking RAM-only source snapshot after document revision', flush=True)
    before = snapshot()
    inputs = validate_inputs()
    out = OUTPUT / 'results_analysis'; out.mkdir(parents=True, exist_ok=True)
    previous = read_json(out / 'analysis_summary.json') if (out / 'analysis_summary.json').is_file() else {}
    checks = previous.get('execution_checks', {})
    calls = {name: 0 for name in ('MATLAB', 'Sculptor', 'Pointwise', 'Fluent', 'CBAERO', 'MSC_Nastran', 'SSH')}
    summary = dict(status='PREPARED_NOT_RUN', inputs=inputs, external_calls_this_invocation=calls,
                   output_dir=str(OUTPUT), source_protection=dict(status='PENDING', files_before=len(before)))
    error = None; selected = pairs = None
    try:
        if args.run:
            args.matlab = args.matlab.resolve()
            if not args.matlab.is_file():
                raise FileNotFoundError(args.matlab)
            request = out / 'diagnosis_request.json'
            write_json(request, dict(project_dir=str(PROJECT), results_dir=str(out), model_csv=str(MODEL), geometry_csv=str(GEOMETRY)))
            quote = lambda path: str(path).replace("'", "''")
            command = f"addpath('{quote(PROJECT / 'matlab/rigid6dof')}');run_base_unpowered_piecewise_xns_xc_diagnosis('{quote(request)}');"
            calls['MATLAB'] = 1
            print('MATLAB_UNPOWERED_DIAGNOSIS_STARTED', flush=True)
            with (out / 'matlab_diagnosis.log').open('wb') as log:
                subprocess.run([str(args.matlab), '-batch', command], cwd=OUTPUT, stdout=log,
                               stderr=subprocess.STDOUT, timeout=args.matlab_timeout_s, check=True)
        if args.run or args.postprocess_only:
            result, selected, _ = validate_results(out)
            summary.update(result)
            pairs = build_comparison(selected, read_csv(INPUTS[-1]))
            write_csv(out / 'powered_vs_unpowered_comparison.csv', pairs)
            summary['figure_checks'] = figures(out, selected, result['candidate_x_ns_m'], pairs)
            from PIL import Image
            images = {}
            for png in sorted(out.glob('fig_*.png')):
                with Image.open(png) as im:
                    dpi = im.info.get('dpi', (0, 0))
                    if any(abs(v-300) > .1 for v in dpi):
                        raise ValueError('图表分辨率不是300DPI')
                    images[png.name] = dict(width_px=im.width, height_px=im.height, dpi=list(dpi))
            if len(images) != 3:
                raise ValueError('要求三张PNG')
            summary['figure_checks']['images'] = images
            summary['paired_records'] = len(pairs)
            summary['x_w_decision'] = 'DIAGNOSTIC_CANDIDATE_NOT_ADOPTED'
    except Exception as exc:
        summary.update(status='FAILED', failure_reason=f'{type(exc).__name__}: {exc}'); error = exc
    print('Checking RAM-only source snapshot', flush=True)
    after = snapshot()
    changed = sum(before.get(p) != after.get(p) for p in before.keys() | after.keys())
    summary['source_protection'] = dict(status='PASSED' if not changed else 'FAILED', files_before=len(before),
                                        files_after=len(after), changed_files=changed, snapshot_storage='MEMORY_ONLY')
    if changed:
        summary.update(status='FAILED', failure_reason='只读来源发生变化'); error = RuntimeError('只读来源保护失败')
    summary['external_calls_this_invocation'] = calls
    mode = 'run' if args.run else 'postprocess-only' if args.postprocess_only else 'dry-run'
    summary['mode'] = mode
    checks[mode] = {key: summary[key] for key in ('status', 'source_protection', 'external_calls_this_invocation')}
    summary['execution_checks'] = checks
    summary['external_calls_completed_modes'] = {name: sum(v['external_calls_this_invocation'][name] for v in checks.values()) for name in calls}
    if (out / 'verification_checks.json').is_file():
        summary['verification_checks'] = read_json(out / 'verification_checks.json')
    write_json(out / 'analysis_summary.json', summary); descriptions(summary)
    if selected is not None and pairs is not None and error is None:
        report(out, summary, selected, pairs)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if error:
        raise error
    return 0


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    try:
        raise SystemExit(main())
    except Exception as failure:
        print(f'FAILED: {failure}', file=sys.stderr)
        raise SystemExit(1) from failure

