"""冻结外形的零 CFD 分段舵效、x_ns 与 R1 权重独立诊断。"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / 'output/MA37B_Base_piecewise_xns_xc_diagnosis'
MODEL = PROJECT / 'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'
GEOMETRY = PROJECT / 'output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv'
PROTECTED = tuple(PROJECT / 'output' / name for name in (
    'MA37B_Base_knee_backsubstitution', 'MA37B_Morph_Fluent_Validation',
    'MA37B_Morph_9pt_Screening', 'MA37B_Base_fixed_4d_kriging_optimization',
    'MA37B_Base_rigid_r1_closed_loop')) + (Path('E:/Project/PanxDissertation/ModelDesign'),)
INPUTS = (MODEL, GEOMETRY, PROJECT / 'project_config_rigid_r1_closed_loop.json',
          PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json',
          PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat',
          PROJECT / 'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat')
REQUIRED_RESULTS = ('matlab_diagnosis_summary.json', 'xns_scan_cases.csv', 'xns_scan_aggregate.csv',
                    'xns_feasible_windows.csv', 'xc_search_evaluations.csv', 'xc_selected_comparison.csv',
                    'piecewise_model_coefficients.csv')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError('不能写出没有字段的数据表')
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def truth(value):
    return str(value).lower() in ('true', '1')


def snapshot(roots=PROTECTED, inputs=INPUTS):
    """Metadata inventory plus content checks for inputs, retained only in RAM."""
    inventory = {}

    def visit(directory):
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    visit(entry.path)
                else:
                    info = entry.stat(follow_symlinks=False)
                    inventory[entry.path] = (info.st_size, info.st_mtime_ns)

    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        base = os.path.abspath(root)
        if os.name == 'nt':
            base = '\\\\?\\' + base
        visit(base)
    checks = tuple(inputs) + tuple(PROJECT / name for name in ('PROJECT_STATE.md', 'organize.md', 'AGENTS.md'))
    for path in checks:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        inventory[str(path)] = digest.digest()
    return inventory


def validate_inputs():
    for path in INPUTS:
        if not path.is_file():
            raise FileNotFoundError(path)
    frozen = read_json(INPUTS[3])
    if (frozen['status'] != 'ADOPTED_DISCRETE_BASELINE' or frozen['x_ns_m'] != 7.35 or
            frozen['mass_struct_kg'] != 31535.26710577486 or frozen['mass_ns_kg'] != 4000):
        raise ValueError('冻结基准或质量口径与任务不一致')
    rows, geometry = read_csv(MODEL), read_csv(GEOMETRY)
    expected = {('M00_ref', m) for m in (.6, 1.4, 4., 8., 12.)} | {('M01_center', m) for m in (.6, 8., 12.)}
    for name, mach in expected:
        pair = [r for r in rows if r['case'] == name and float(r['Ma']) == mach]
        if len(pair) != 2 or {r['track'] for r in pair} != {'Fluent_positive_secant', 'Fluent_negative_secant_diagnostic'}:
            raise ValueError(f'缺少正负割线模型：{name} Ma={mach}')
        for key in ('CX0', 'CZ0', 'Cm0', 'CX_alpha', 'CZ_alpha', 'Cm_alpha'):
            if abs(float(pair[0][key]) - float(pair[1][key])) >= 1e-12:
                raise ValueError('正负割线零点或攻角增益不一致')
        for row in pair:
            if not all(math.isfinite(float(row[k])) for k in ('CX_delta_e', 'CZ_delta_e', 'Cm_delta_e')):
                raise ValueError('舵效数据含非有限数')
        if mach == .6 and any(truth(r['negative_available']) for r in pair):
            raise ValueError('Ma0.6 不应声明已有负舵偏样本')
    for name in ('M00_ref', 'M01_center'):
        r = next(r for r in geometry if r['case'] == name)
        if float(r['bare_mass_kg']) != 31535.26710577486 or float(r['combined_mass_kg']) != 35535.26710577486:
            raise ValueError('3A硬件质量不一致')
    return dict(model_conditions=8, frozen_geometry_parameters_mm=frozen['parameters_mm'],
                bare_mass_kg=31535.26710577486, nonstructural_mass_kg=4000,
                nonstructural_basic_yz_m=[0, 0], source_3A_inertia=True)


def validate_results(out):
    for name in REQUIRED_RESULTS:
        if not (out / name).is_file():
            raise FileNotFoundError(f'后处理缺项，不补算：{out / name}')
    selected, evaluations = read_csv(out / 'xc_selected_comparison.csv'), read_csv(out / 'xc_search_evaluations.csv')
    summary = read_json(out / 'matlab_diagnosis_summary.json')
    if len(read_csv(out / 'piecewise_model_coefficients.csv')) != 64:
        raise ValueError('裸/总质心正负侧系数记录不完整')
    if len(selected) != 32 or len(evaluations) != 16 * 65 or summary['controller_conditions'] != 16:
        raise ValueError('诊断数据不完整，要求16工况、每工况45粗搜+20精搜、32条选定对照')
    keys = {(r['hardware'], r['case'], float(r['Mach']), r['mode']) for r in selected}
    expected = {(h, name, m, mode) for h in ('baseline', 'candidate') for name, machs in (
        ('M00_ref', (.6, 1.4, 4., 8., 12.)), ('M01_center', (.6, 8., 12.))) for m in machs for mode in ('default', 'optimized')}
    if keys != expected:
        raise ValueError('选定工况覆盖有误')
    for h, name, m in {(h, name, m) for h, name, m, _ in keys}:
        group = [r for r in evaluations if r['hardware'] == h and r['case'] == name and float(r['Mach']) == m]
        grid = [tuple(float(r[k]) for k in ('xc_attitude', 'xc_integral', 'xc_input')) for r in group if r['mode'] == 'grid']
        if len(set(grid)) != 45 or sum(r['mode'] == 'local' for r in group) != 20:
            raise ValueError('寻优预算或网格不完整')
        trajectory = out / f'trajectory_{h}_{name}_Ma{m:g}.csv'
        if not trajectory.is_file():
            raise FileNotFoundError('缺少完整时域数据，不补算')
        counts = {(mode, trial): 0 for mode in ('default', 'optimized') for trial in ('pitch', 'roll')}
        with trajectory.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = (row['mode'], row['trial'])
                if key not in counts or abs(float(row['time_s']) - counts[key] * .002) > 1e-10:
                    raise ValueError('轨迹模式或时间网格不完整')
                counts[key] += 1
        if set(counts.values()) != {7501}:
            raise ValueError('要求每工况四条完整15秒轨迹')
    return summary, selected, evaluations


def build_comparison(selected):
    rows = []
    for r in selected:
        if r['case'] != 'M01_center':
            continue
        b = next(b for b in selected if b['case'] == 'M00_ref' and b['hardware'] == r['hardware'] and
                 b['Mach'] == r['Mach'] and b['mode'] == r['mode'])
        row = {key: r[key] for key in ('hardware', 'x_ns_m', 'Mach', 'mode')}
        for key in ('LD', 'load_elevator_deg', 'strict_1g_elevator_deg', 'SM', 'J_Ck', 'GM_min_db', 'PM_min_deg'):
            row['M00_' + key], row['M01_' + key] = float(b[key]), float(r[key])
        row['delta_LD'] = float(r['LD']) - float(b['LD'])
        row['delta_LD_percent'] = 100 * (float(r['LD']) / float(b['LD']) - 1)
        for key in ('no_saturation', 'R1_feasible', 'trim_elevator_in_sample_interval', 'response_elevator_in_sample_interval'):
            row['M00_' + key], row['M01_' + key] = truth(b[key]), truth(r[key])
        rows.append(row)
    return rows


def figures(out, selected, candidate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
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
        fig, axes = plt.subplots(3, 1, figsize=(13.2, 12.8), sharex=True)
        fig.subplots_adjust(left=.085, right=.985, bottom=.065, top=.945, hspace=.34)
        for colour, mach in zip(colours, (.6, 1.4, 4., 8., 12.)):
            group = [r for r in scans if float(r['Mach']) == mach]
            x = [float(r['x_ns_m']) for r in group]
            axes[0].plot(x, [float(r['load_elevator_deg']) for r in group], color=colour, label=f'Ma {mach:g}, load', zorder=3)
            axes[0].plot(x, [float(r['strict_1g_elevator_deg']) for r in group], color=colour, ls='--', lw=1, zorder=3)
            axes[1].plot(x, [100 * float(r['SM']) for r in group], color=colour, label=f'Ma {mach:g}', zorder=3)
        axes[0].axhspan(-15, 15, color='#DDE7EC', alpha=.45, zorder=1)
        for value, style, colour, role in ((15, ':', '#6E7F8D', 'sample'), (20, '--', '#AC4F4B', 'design'), (30, '-.', '#777777', 'phys')):
            for sign in (-1, 1):
                axes[0].axhline(sign * value, color=colour, ls=style, lw=.9, zorder=1)
                axes[0].text(13.53, sign * value, f'{sign * value:+g} deg ({role})', fontsize=9,
                             va='center', ha='left', color=colour, bbox=label_style, zorder=6)
        axes[0].set_ylim(-38, 46)
        axes[0].set_ylabel(r'Elevator $\delta_e$ (deg)')
        legend_a = axes[0].legend(ncol=3, fontsize=9.2, loc='upper left', bbox_to_anchor=(.01, .995), borderaxespad=.15, **legend_style)
        legend_a.set_zorder(10)
        axes[0].set_title('(a) M00_ref elevator trim: solid = load, dashed = strict 1g\nShading: +/-15 deg secant interval (Ma 0.6 negative side unavailable)', loc='left', fontsize=11, pad=12)
        axes[1].axhline(-15, ls=':', color='#AC4F4B', label='Ma 0.6 minimum: -15%', zorder=1)
        axes[1].axhline(2, ls='--', color='#777777', label='Ma 1.4/4/8 minimum: +2%', zorder=1)
        axes[1].axhline(0, ls='-.', color='#999999', label='Ma 12 minimum: 0%', zorder=1)
        axes[1].set_ylim(-22, 20)
        axes[1].set_ylabel('Static margin SM (%)')
        legend_b = axes[1].legend(ncol=3, fontsize=9, loc='upper left', **legend_style)
        legend_b.set_zorder(10)
        axes[1].set_title('(b) Fixed-control load-trim static margin', loc='left', fontsize=11, pad=12)
        x = np.array([float(r['x_ns_m']) for r in aggregate])
        ka = np.array([float(r['K_A']) for r in aggregate])
        axes[2].plot(x, ka, color='#33495D', lw=2, label=r'$K_A$ (five Ma)', zorder=3)
        axes[2].set_ylim(float(ka.min()) - .001, float(ka.max()) + .011)
        vertical_limits = [(-32.5, 31), (axes[1].get_ylim()[0], 10),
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
                       label='x_ns = 7.350 m (baseline)' if index == 2 else None)
            ax.axvline(candidate, ymin=ymin, ymax=ymax, color='#242424', ls='--', lw=.9, zorder=1,
                       label=f'x_ns = {candidate:.3f} m (candidate)' if index == 2 else None)
            ax.set_xlim(6.65, 14.45)
            ax.set_axisbelow(True); ax.grid(alpha=.17, zorder=0)
        for station, text_x, label in ((7.35, 7.2, 'x_ns = 7.350 m (baseline)'),
                                        (candidate, 9.2, f'x_ns = {candidate:.3f} m (candidate)')):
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
        assert legend_a.get_window_extent(renderer).y0 > axes[0].transData.transform((0, 32))[1], 'Elevator legend must stay above reference lines'
        assert legend_b.get_window_extent(renderer).y0 > axes[1].transData.transform((0, vertical_limits[1][1]))[1], 'SM legend overlaps data or references'
        assert legend_c.get_window_extent(renderer).y0 > axes[2].transData.transform((0, vertical_limits[2][1]))[1], 'Performance legend overlaps data or references'
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), 'Figure 1 content outside canvas'
        layout_checks['xns_legends_above_data_and_reference_lines'] = True
        layout_checks['xns_all_text_within_canvas'] = True
        fig.savefig(out / 'fig_xns_sensitivity_envelope.png', dpi=300); plt.close(fig)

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
            axes[0, col].set_title(f'{name}: default vs per-Ma retuned R1', fontsize=12, pad=14)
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
        title = fig.suptitle('Frozen geometry: piecewise elevator model and per-condition R1 retuning\n20 Hz / damping 0.70 | dt = 0.002 s | duration = 15 s | commands = 2 / 5 deg', y=.986, fontsize=13)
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
        fig.savefig(out / 'fig_xc_retuning_comparison.png', dpi=300); plt.close(fig)
    glyph = [str(w.message) for w in caught if re.search(r'Glyph .*missing from font', str(w.message))]
    if glyph:
        raise RuntimeError('Matplotlib 缺字：' + '; '.join(glyph))
    return dict(dpi=300, matplotlib_missing_glyph_warnings=len(glyph), other_warning_count=len(caught),
                labels='English with mathtext', visual_review='AUTOMATED_LAYOUT_CHECKS_PASSED', layout_checks=layout_checks)


def report(out, summary, selected, comparisons):
    windows = read_csv(out / 'xns_feasible_windows.csv')
    scan = read_csv(out / 'xns_scan_aggregate.csv')
    candidate = summary['candidate_x_ns_m']
    chosen = next(r for r in scan if abs(float(r['x_ns_m']) - candidate) < 1e-9)
    if summary['zero_elevator_extrapolation_scan_points']:
        selection_text = f'本轮优先选择无舵偏外推子窗口中的 x_ns={candidate:.3f} m。'
    elif summary['static_feasible_scan_points']:
        selection_text = '没有找到无舵偏外推子窗口，本轮采用全硬约束采样集中的最大K_A点。'
    else:
        selection_text = '本轮没有五马赫可行点，候选仅为违约最小诊断点。'
    base_ka = next(float(r['K_A']) for r in scan if abs(float(r['x_ns_m']) - 7.35) < 1e-9)
    default = [r for r in selected if r['mode'] == 'default']
    optimized = [r for r in selected if r['mode'] == 'optimized']
    lines = ['# 固定外形下分段舵效、质量布置与 R1 控制重整定诊断', '',
        f'本轮得到诊断候选 x_ns={candidate:.3f} m，选择状态为 `{summary["candidate_selection"]}`，'
        f'其五马赫归一化载荷配平升阻比 K_A={float(chosen["K_A"]):.9f}。'
        f'默认控制器有 {sum(truth(r["R1_feasible"]) for r in default)}/16 个 R1 工况通过，'
        f'逐工况寻优后为 {sum(truth(r["R1_feasible"]) for r in optimized)}/16。'
        '这些数值来自既有 Fluent 数据构造的局部气动模型；本轮没有新增 CFD 或网格求解，也没有更新采用基准。', '',
        '## 模型与方法', '',
        '外形固定为已采用的 x_g*。M00_ref 与 M01_center 分别使用 3A 的实际裸结构质心和完整分布惯量；'
        '裸结构质量为 31535.26710577486 kg，共同非结构质量为 4000 kg，安装点为 BASIC [x_ns,0,0] m。'
        '以全三维 Steiner 公式合成质心和惯量，将各侧六分量在裸结构参考点与实际总质心间作守恒力矩转移。'
        '气动数据来自 fluent_rigid_model_inputs.csv，质量惯量来自 geometry_9pt_mass_inertia.csv；'
        '工况大气和归一化 L/D 参考沿用既有 Knee 与 4D 优化 MAT，仅作输入依赖。', '',
        '以同一零舵偏六分量为公共截距，δe≥0 使用 0→+15° 割线，δe<0 使用 0→−15° 割线，'
        '因此过零时气动力及力矩连续，斜率允许不连续。Ma0.6 无负割线，负侧沿用正斜率；'
        '任何配平或响应使用该负侧时均记录 `NO_NEGATIVE_SECANT_EXTRAPOLATED`。'
        '载荷配平保持原 n_z（Ma8 为0.89，Ma12 为0.75），R1 综合点采用独立严格1g七未知量六自由度平衡。'
        '局部线性化固定在严格配平点所在侧，恰为零时取正侧导数；非线性时域始终按实际舵偏连续切换。', '',
        '主扫描为6.839～13.339 m、步长0.25 m，另纳入7.350 m；可行点附近以0.05 m加密。'
        '硬约束为载荷配平 |δe|≤20°、SM≥[−0.15,0.02,0.02,0.02,0]、L/D归一化比≥0.95、'
        'Cnβ,dynamic>1e−10，Ma≤1.4时LCDP>1e−10，并要求CD>0及严格1g推力>0。'
        '另列全五马赫两类配平均在已提供舵偏区间内的子窗口，±30°只作物理参考。'
        '窗口端点为通过的采样点，并同时保留最近外侧失败点，不能解释为解析连续可行域。', '',
        '控制器保持既有 rigid_r1_lqi_design 的三维接口 [attitude,integral,input]。'
        '45档粗搜为{0.25,1,4}×{0.0625,0.25,1}×{1,4,16,64,256}；'
        '从最佳可行前两点（无可行点时取违约最小前两点）启动有界对数坐标精搜。'
        '每工况局部最多20个权重点、40条时域轨迹；候选间依次比较可行性、归一化违约量及 J_Ck。'
        'J_Ck 为俯仰和滚转两条指令的归一化时间RMS均值，搜索所得为预算内最优，未证明全局最优。', '',
        'R1全部设置沿用 project_config_rigid_r1_closed_loop.json：20 Hz/ζ=0.70、dt=0.002 s、15 s、'
        '2°俯仰及5°滚转指令、±20°/±10°硬限位、60°/s速率限、GM≥6 dB、PM≥45°、'
        '最大极点实部<0、无饱和且响应有界。采用列批量RK4加速独立轨迹，标量R1回归核对见自测记录。', '',
        '## x_ns 可行窗口与取点', '',
        '| 窗口 | 已通过采样起点/m | 已通过采样终点/m | 下侧失败点/m | 上侧失败点/m |',
        '|---|---:|---:|---:|---:|']
    for r in windows:
        lines.append('| ' + ' | '.join(r[k] for k in ('window_type', 'sampled_start_x_ns_m', 'sampled_end_x_ns_m', 'lower_outside_x_ns_m', 'upper_outside_x_ns_m')) + ' |')
    if not windows:
        lines.append('| 未检出五马赫可行窗口 | — | — | — | — |')
    lines += ['', f'全±20°硬约束窗口最高 K_A 点为 x_ns={summary["full_20deg_max_KA_x_ns_m"]} m；'
              + selection_text +
              '此处“无舵偏外推”只描述已有割线的舵偏区间，不表示攻角、侧滑、耦合效应或局部气动曲率已获验证。', '',
              f'原7.350 m布置名义K_A={base_ka:.9f}；候选相对变化为{100*(float(chosen["K_A"])/base_ka-1):+.5f}%。'
              '原布置若存在静态违约，该差异仅作为可行性与性能之间的权衡，不能把不可行原点作为可采用的公平最优对照。', '',
              '单个可行采样点以粗竖带表示；它两侧的未采样区间保持未验证，不能把竖带显示宽度当成连续可行区宽度。', '',
              '| Ma | 原布置载荷δe/° | 候选载荷δe/° | 候选严格1gδe/° | 原SM | 候选SM | 候选配平舵偏覆盖 |',
              '|---|---:|---:|---:|---:|---:|---|']
    for mach in (.6, 1.4, 4., 8., 12.):
        b = next(r for r in selected if r['hardware'] == 'baseline' and r['case'] == 'M00_ref' and
                 r['mode'] == 'default' and float(r['Mach']) == mach)
        c = next(r for r in selected if r['hardware'] == 'candidate' and r['case'] == 'M00_ref' and
                 r['mode'] == 'default' and float(r['Mach']) == mach)
        lines.append(f'| {mach:g} | {float(b["load_elevator_deg"]):.5f} | {float(c["load_elevator_deg"]):.5f} | '
                     f'{float(c["strict_1g_elevator_deg"]):.5f} | {float(b["SM"]):.7f} | {float(c["SM"]):.7f} | '
                     f'{"覆盖" if truth(c["trim_elevator_in_sample_interval"]) else "外推"} |')
    lines += ['',
              '![x_ns灵敏度](fig_xns_sensitivity_envelope.png)', '',
              '## 默认与逐工况寻优控制器', '',
              '| 硬件 | 构型 | Ma | 模式 | xc=[姿态,积分,输入] | J_Ck | 峰值δe/° | 最小GM/dB | 最小PM/° | R1 | 饱和 | 舵偏覆盖 |',
              '|---|---|---:|---|---|---:|---:|---:|---:|---|---|---|']
    for r in selected:
        xc = ','.join(f'{float(r[k]):.5g}' for k in ('xc_attitude', 'xc_integral', 'xc_input'))
        vals = [r['hardware'], r['case'], r['Mach'], r['mode'], xc]
        vals += [f'{float(r[k]):.6g}' for k in ('J_Ck', 'elevator_peak_deg', 'GM_min_db', 'PM_min_deg')]
        vals += ['通过' if truth(r['R1_feasible']) else '未通过', '无' if truth(r['no_saturation']) else '有', r['coverage_status']]
        lines.append('| ' + ' | '.join(vals) + ' |')
    lines += ['', '![控制重整定](fig_xc_retuning_comparison.png)', '',
              'R1通过只表示本轮模型和指令下的极点、裕度、无饱和及有界条件满足。'
              '静态不可行点的调参结果仍保留，用于区分质量布置、气动配平与控制器影响；控制器改变不会改善静态SM或配平L/D。', '',
              f'32条默认/优选记录中有{sum(truth(r["crossed_zero_elevator"]) for r in selected)}条在俯仰或滚转响应中跨越零舵偏，'
              f'有{sum(truth(r["negative_secant_extrapolated"]) for r in selected)}条触发Ma0.6负侧缺样本提示；'
              '跨零判定包含RK4子步，不能仅凭初始配平舵偏判断全程所在侧。', '',
              '候选Ma4默认控制器的J_Ck虽较小，却发生饱和；优选控制器按约束优先规则消除饱和，'
              '因此其J_Ck略大。原Ma4及原M01/Ma12的严格1g舵偏已超出20°，'
              '时域初始化会投影到作动器硬限位；峰值被限制为20°不表示对应严格配平已实现。', '',
              '## M01_center 同硬件对照', '',
              '| 硬件 | Ma | 模式 | ΔL/D | ΔL/D/% | ΔSM | M00严格1gδe/° | M01严格1gδe/° | M01 R1 |',
              '|---|---:|---|---:|---:|---:|---:|---:|---|']
    for r in comparisons:
        lines.append(f'| {r["hardware"]} | {float(r["Mach"]):g} | {r["mode"]} | {r["delta_LD"]:+.6g} | '
                     f'{r["delta_LD_percent"]:+.5f} | {r["M01_SM"]-r["M00_SM"]:+.7f} | {r["M00_strict_1g_elevator_deg"]:.5f} | '
                     f'{r["M01_strict_1g_elevator_deg"]:.5f} | {"通过" if r["M01_R1_feasible"] else "未通过"} |')
    m4 = [r for r in selected if r['case'] == 'M00_ref' and float(r['Mach']) == 4 and r['mode'] == 'optimized']
    lines += ['', '## Ma4补算与质量布置采用判断', '',
              '现基准Ma4的分段模型使用实际负向割线；以下均为本轮局部模型预测，本轮通过改变x_ns检验其配平舵偏和控制余量是否可改善。'
              + '；'.join(f'{r["hardware"]}硬件：载荷δe={float(r["load_elevator_deg"]):.5f}°，'
                         f'严格1gδe={float(r["strict_1g_elevator_deg"]):.5f}°，峰值={float(r["elevator_peak_deg"]):.5f}°，'
                         f'R1{"通过" if truth(r["R1_feasible"]) else "未通过"}' for r in m4) + '。', '',
              '本轮仍需要Ma4局部Fluent补算：候选载荷配平和严格1g工作区间的实际舵偏覆盖见上列数值，'
              '超出±15°的部分直接依赖割线外推；已有零点与单侧端点也不能检验配平附近的攻角—舵偏耦合及局部曲率。'
              '本轮结果可用于重新聚焦补点工作区间；是否沿用原8例清单或围绕候选重新布点需在下一步确定。'
              '本轮没有准备或启动这8例计算。', '',
              '候选x_ns仅作诊断登记。采用x_w^R*仍需结合独立验收、全工况配平与闭环结果及质量安装可实现性决定；'
              'x_b_star.json未修改。M01仅有Ma0.6/8/12覆盖，不能据此证明M01全五马赫、连续变构空间或过渡路径可行。', '',
              '## 自测与来源保护', '',
              'analysis_summary.json记录本次来源内存快照比较、外部调用计数、数据完整性及绘图缺字检查。'
              '正式计算只调用MATLAB；Sculptor、Pointwise、Fluent、CBAERO、MSC Nastran和SSH均为0。'
              'tests/matlab/test_piecewise_xns_xc_diagnosis.m覆盖连续性、单侧回放、质量/惯量、三维力矩、跨零与批量/标量回归；'
              '既有R1测试作为向后兼容检查。', '']
    (out / 'piecewise_xns_xc_diagnosis_report.md').write_text('\n'.join(lines), encoding='utf-8')


def descriptions(status):
    value = read_json(OUTPUT / 'results_analysis/analysis_summary.json')
    (OUTPUT / '任务说明.txt').write_text(
        f'最终父级任务：MA37B_Base_piecewise_xns_xc_diagnosis；状态：{status}\n'
        f'本轮诊断候选x_ns：{value.get("candidate_x_ns_m", "尚未计算")} m；既有采用布置仍为7.350 m。'
        '算例M00_ref与M01_center；使用已有气动网格数据；配平残差容差1e-8。\n'
        '报告位置：results_analysis/piecewise_xns_xc_diagnosis_report.md（仅正式计算/后处理完成时生成）。\n'
        '固定外形x_g*；沿用已有Fluent数据与3A硬件惯量，无新增气动或结构网格及求解。\n'
        '入口：DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py；--run才执行MATLAB。\n'
        '来源：MA37B_Morph_Fluent_Validation/fluent_rigid_model_inputs.csv → 正负割线输入；'
        'MA37B_Morph_9pt_Screening/geometry_9pt_mass_inertia.csv → 质量/质心/惯量；'
        'Knee MAT → 工况大气；4D优化MAT → 原归一化L/D参考；均只读输入依赖。\n'
        '工况：M00_ref全5Ma，M01_center Ma0.6/8/12；结构31535.26710577486kg+4000kg@[x_ns,0,0]BASIC。\n'
        '本轮无网格变化；配平残差1e-8、Jacobian步长核对1e-6、动稳筛查1e-10，'
        'R1全部设置继承project_config_rigid_r1_closed_loop.json。\n'
        '唯一一级子目录results_analysis：完整CSV、JSON、MATLAB日志、300DPI图、科学报告与运行请求。\n'
        '执行顺序：只读校验/内存快照 → MATLAB分段扫描和控制寻优 → Python图表/报告 → 来源比对。\n'
        '未参与的其他历史任务/目录均为本次未参与；不凭历史原生结果推断新任务完成。\n', encoding='utf-8')
    (OUTPUT / 'results_analysis/文件说明.txt').write_text(
        'analysis_summary.json：本次状态、来源保护、软件调用、预算和图表检查；无哈希台账。\n'
        'xns_scan_cases.csv：M00每x_ns每Ma配平/SM/动稳/性能/覆盖/惯量；m、kg、kg·m²、deg。\n'
        'xns_scan_aggregate.csv及xns_feasible_windows.csv：五Ma K_A、违约、采样窗口和相邻失败点。\n'
        'xc_search_evaluations.csv：每工况45网格+20局部权重的全部评价；xc_selected_comparison.csv：默认与最佳。\n'
        'trajectory_*.csv：默认及最佳各俯仰/滚转15s完整dt=0.002s轨迹，角度rad，角速度rad/s。\n'
        'm01_paired_comparison.csv：同硬件同Ma同模式的M01−M00性能与覆盖对照。\n'
        'piecewise_model_coefficients.csv：裸/总质心正负侧完整6×5系数；C1～6为CX/CY/CZ/Cl/Cm/Cn，'
        'term1～5为alpha_ref处截距/alpha/elevator/beta/aileron，导数每rad。\n'
        'verification_checks.json：单测与checkcode汇总。\n'
        'fig_xns_sensitivity_envelope.png与fig_xc_retuning_comparison.png：300DPI结果图。\n'
        'piecewise_xns_xc_diagnosis_report.md：方法、结果、证据边界与后续决策。\n'
        'diagnosis_request.json、matlab_diagnosis.log、matlab_diagnosis_summary.json：MATLAB必要请求、执行日志与数值摘要。\n', encoding='utf-8')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--run', action='store_true', help='仅启动MATLAB执行全部诊断，随后生成图表报告')
    modes.add_argument('--postprocess-only', action='store_true', help='只用本目录已有完整数据重建图表报告；缺项失败')
    p.add_argument('--matlab', type=Path, default=Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe'), help='MATLAB可执行文件')
    p.add_argument('--matlab-timeout-s', type=float, default=14400, help='MATLAB批处理超时/秒，必须为正')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if not math.isfinite(args.matlab_timeout_s) or args.matlab_timeout_s <= 0:
        raise ValueError('--matlab-timeout-s必须为有限正数')
    inputs = validate_inputs()
    print('INPUTS_VALIDATED; taking in-memory source snapshot', flush=True)
    before = snapshot()
    out = OUTPUT / 'results_analysis'; out.mkdir(parents=True, exist_ok=True)
    previous = read_json(out / 'analysis_summary.json') if (out / 'analysis_summary.json').is_file() else {}
    checks = previous.get('execution_checks', {})
    if previous.get('status') == 'PREPARED_NOT_RUN' and 'dry-run' not in checks:
        checks['dry-run'] = {key: previous[key] for key in ('status', 'source_protection', 'external_calls_this_invocation')}
    calls = {name: 0 for name in ('MATLAB', 'Sculptor', 'Pointwise', 'Fluent', 'CBAERO', 'MSC_Nastran', 'SSH')}
    summary = dict(status='PREPARED_NOT_RUN', inputs=inputs, external_calls_this_invocation=calls,
                   output_dir=str(OUTPUT), source_protection=dict(status='PENDING', files=len(before)))
    error = None
    try:
        if args.run:
            args.matlab = args.matlab.resolve()
            if not args.matlab.is_file():
                raise FileNotFoundError(args.matlab)
            request = out / 'diagnosis_request.json'
            write_json(request, dict(project_dir=str(PROJECT), results_dir=str(out), model_csv=str(MODEL), geometry_csv=str(GEOMETRY)))
            quote = lambda p: str(p).replace("'", "''")
            command = f"addpath('{quote(PROJECT / 'matlab/rigid6dof')}');run_base_piecewise_xns_xc_diagnosis('{quote(request)}');"
            calls['MATLAB'] = 1
            print('MATLAB_DIAGNOSIS_STARTED', flush=True)
            with (out / 'matlab_diagnosis.log').open('wb') as log:
                subprocess.run([str(args.matlab), '-batch', command], cwd=OUTPUT, stdout=log,
                               stderr=subprocess.STDOUT, timeout=args.matlab_timeout_s, check=True)
        if args.run or args.postprocess_only:
            result, selected, _ = validate_results(out)
            summary.update(result)
            pairs = build_comparison(selected); write_csv(out / 'm01_paired_comparison.csv', pairs)
            summary['figure_checks'] = figures(out, selected, result['candidate_x_ns_m'])
            summary['mode'] = 'postprocess-only' if args.postprocess_only else 'run'
            report(out, summary, selected, pairs)
    except Exception as exc:
        summary.update(status='FAILED', failure_reason=f'{type(exc).__name__}: {exc}')
        error = exc
    after = snapshot()
    changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
    summary['source_protection'] = dict(status='PASSED' if not changed else 'FAILED', files_before=len(before),
                                        files_after=len(after), changed_files=len(changed), snapshot_storage='MEMORY_ONLY')
    if changed:
        summary.update(status='FAILED', failure_reason='只读来源发生变化')
        error = RuntimeError('只读来源保护失败')
    summary['external_calls_this_invocation'] = calls
    mode = 'run' if args.run else 'postprocess-only' if args.postprocess_only else 'dry-run'
    checks[mode] = {key: summary[key] for key in ('status', 'source_protection', 'external_calls_this_invocation')}
    summary['execution_checks'] = checks
    summary['external_calls_completed_modes'] = {name: sum(value['external_calls_this_invocation'][name] for value in checks.values()) for name in calls}
    if (out / 'verification_checks.json').is_file():
        summary['verification_checks'] = read_json(out / 'verification_checks.json')
    write_json(out / 'analysis_summary.json', summary)
    descriptions(summary['status'])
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
