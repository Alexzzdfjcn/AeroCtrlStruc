"""Compact engineering comparisons for the four native stiffness cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from Nastran.output_layout import plot_path, write_result_text
from Nastran.wingbox_stiffness import write_rows


ORDER = ('E_0p50', 'E_0p75', 'E_1p00', 'E_1p25')
COLORS = dict(zip(ORDER, ('#3469a8', '#48a59a', '#d88a2e', '#9c5596')))


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    plt.rcParams.update({'font.family': [FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(), 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10})
    return plt


def save(root, figure, name):
    figure.savefig(plot_path(root/name), dpi=300, bbox_inches='tight')
    plotting().close(figure)


def plot_repairs(root, original, repaired, pairs, patches):
    from matplotlib.collections import PolyCollection
    from Nastran.shell_overlap_repair import triangle_xyz
    plt = plotting()
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), constrained_layout=True)
    for number, ((a, b), ax) in enumerate(zip(pairs, axes.flat), 1):
        old = [triangle_xyz(original, original.elements[e]) for e in (a, b)]
        bounds = np.concatenate(old)[:, [0, 2]]
        lo, hi = bounds.min(axis=0)-.025, bounds.max(axis=0)+.025
        patch = next(p for p in patches if (a, b) in p['pairs'])
        xyz = [triangle_xyz(repaired, repaired.elements[e])[:, [0, 2]] for e in patch['changed_elements']]
        xyz = [p for p in xyz if np.all(p.max(axis=0) >= lo) and np.all(p.min(axis=0) <= hi)]
        ax.add_collection(PolyCollection(xyz, facecolors='#d4e7f0', edgecolors='#4e85a5', linewidths=.45))
        ax.plot(*np.vstack((old[0][:, [0, 2]], old[0][0, [0, 2]])).T, color='#333333', lw=1.2, label='原翼肋')
        ax.plot(*np.vstack((old[1][:, [0, 2]], old[1][0, [0, 2]])).T, color='#c23c39', lw=1.3, ls='--', label='原重叠壁面')
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel='X（m）', ylabel='Z（m）',
               title=f'{number}：{a} / {b}\nY≈{old[0][:, 1].mean():.4f} m；蓝色为修正网格')
        ax.set_aspect('equal', adjustable='box')
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('内部壳面局部修正：共享单层材料面与周围网格（局部放大）', fontsize=14)
    save(root, fig, 'shell_repair_comparison.png')


def plot_results(root, modes, states, pieces, twists):
    plt = plotting()
    final = {r['variant']: r for r in states if r['case'] == 'tolerance_1e-9' and r.get('status') == 'PASS'}
    if modes:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for variant in ORDER:
            rows = sorted((r for r in modes if r['variant'] == variant and r['classification'] == 'ELASTIC'),
                          key=lambda r: r['frequency_hz'])[:20]
            if not rows:
                continue
            x = np.arange(1, len(rows)+1)
            ratio = rows[0]['stiffness_ratio']
            f = np.array([r['frequency_hz'] for r in rows])
            axes[0].plot(x, f, '.-', color=COLORS[variant], label=f'{ratio:g}E₀')
            axes[1].plot(x, f/np.sqrt(ratio), '.-', color=COLORS[variant], label=f'{ratio:g}E₀')
        for ax in axes:
            ax.set(xlabel='按频率排序的弹性阶次', ylabel='频率（Hz）', xticks=[1, 5, 10, 15, 20]); ax.grid(alpha=.2)
        axes[0].set_title('前20阶弹性频率'); axes[0].legend()
        axes[1].set_title('频率除以√(E/E₀)：输入一致性检查')
        save(root, fig, 'modal_stiffness_scaling.png')
    if final:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
        items = [('elev_deg', 1., '配平舵偏（°）'), ('normal_load_factor', 1., '垂向载荷因子'),
                 ('max_native_translation_m', 1000., '全模型最大平移（mm）'),
                  ('right_max_relative_twist_deg', 1., '最大相对扭转（°）'),
                 ('elastic_total_CL', 1., '配平总升力系数 CL'),
                 ('elastic_increment_CL', 1., '同状态弹性升力增量 ΔCL')]
        rows = [final[k] for k in ORDER if k in final]
        for ax, (key, scale, label) in zip(axes.flat, items):
            ax.plot([r['stiffness_ratio'] for r in rows], [r[key]*scale for r in rows], 'o-', color='#3469a8',
                    label='右翼' if key == 'right_max_relative_twist_deg' else None)
            if key == 'right_max_relative_twist_deg':
                ax.plot([r['stiffness_ratio'] for r in rows], [r['left_max_relative_twist_deg'] for r in rows],
                        's--', color='#c23c39', label='左翼')
                ax.legend()
            ax.set(xlabel='E/E₀（G同步缩放）', ylabel=label, xticks=[.5, .75, 1., 1.25]); ax.grid(alpha=.2)
        save(root, fig, 'trim_stiffness_sensitivity.png')
    selected = [r for r in twists if r['case'] == 'tolerance_1e-9' and r['variant'] in final]
    if selected:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        for row, side in enumerate(('left', 'right')):
            for variant in ORDER:
                for kind, style in [('COMPLETE_WING_CHORD', '-'), ('LOAD_BEARING_SURFACE', '--')]:
                    values = sorted((r for r in selected if r['side'] == side and r['variant'] == variant
                                     and r['chord_definition'] == kind), key=lambda r: abs(r['y_m']))
                    for col, key in enumerate(('raw_twist_deg', 'relative_twist_deg')):
                        axes[row, col].plot([abs(r['y_m']) for r in values], [r[key] for r in values],
                            style, color=COLORS[variant], label=variant.replace('E_', '').replace('p', '.')+'E₀' if kind == 'COMPLETE_WING_CHORD' else None)
            for col in range(2):
                axes[row, col].set(xlabel='距对称面的展向位置 |Y|（m）', ylabel='弦线转角（°）',
                    title=('左翼' if side == 'left' else '右翼')+('：原始转角' if col == 0 else '：扣除翼根运动'))
                axes[row, col].grid(alpha=.2); axes[row, col].axhline(0, color='#999999', lw=.6)
        axes[0, 0].legend(ncol=2, fontsize=8)
        fig.suptitle('实际蒙皮弦线转角：实线为完整翼弦，虚线为承力翼面；正值增加局部攻角')
        save(root, fig, 'spanwise_aerodynamic_twist.png')
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
        for i, side in enumerate(('left', 'right')):
            for variant in ORDER:
                values = sorted((r for r in selected if r['side'] == side and r['variant'] == variant
                    and r['chord_definition'] == 'COMPLETE_WING_CHORD'), key=lambda r: abs(r['y_m']))
                span = [abs(r['y_m']) for r in values]
                label = variant.replace('E_', '').replace('p', '.')+'E₀'
                axes[i, 0].plot(span, [1000*r['front_uz_m'] for r in values], '--', color=COLORS[variant])
                axes[i, 0].plot(span, [1000*r['rear_uz_m'] for r in values], '-', color=COLORS[variant], label=label)
                axes[i, 1].plot(span, [1000*r['rear_minus_front_uz_m'] for r in values], '-', color=COLORS[variant], label=label)
                axes[i, 2].plot(span, [1000*r['relative_section_heave_m'] for r in values], '-', color=COLORS[variant], label=label)
            axes[i, 0].set_title(('左翼' if side == 'left' else '右翼')+'：虚线前缘／实线后缘')
            axes[i, 1].set_title(('左翼' if side == 'left' else '右翼')+'：后缘−前缘')
            axes[i, 2].set_title(('左翼' if side == 'left' else '右翼')+'：扣除翼根运动的截面挠度')
            for j in range(3):
                axes[i, j].set(xlabel='|Y|（m）', ylabel='竖向位移（mm）'); axes[i, j].grid(alpha=.2)
        axes[0, 0].legend(ncol=2, fontsize=8)
        save(root, fig, 'spanwise_front_rear_displacements.png')
    if pieces:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        names = ('ANGLEA', 'URDD3', 'ELEV', 'SUM')
        for ax, coefficient in zip(axes, ('CZ', 'CMY')):
            for i, variant in enumerate(ORDER):
                if variant not in final:
                    continue
                data = {r['variable']: r['increment_contribution'] for r in pieces
                        if r['variant'] == variant and r['coefficient'] == coefficient}
                if data:
                    ax.bar(np.arange(4)+(i-1.5)*.18, [data[n] for n in names], width=.18,
                           color=COLORS[variant], label=variant.replace('E_', '').replace('p', '.')+'E₀')
            ax.set(xticks=np.arange(4), xticklabels=['攻角', '惯性加速度', '舵偏', '净增量'],
                   ylabel=f'Δ{coefficient}（无量纲）', title=f'{coefficient} 弹性增量贡献')
            ax.axhline(0, color='#888888', lw=.7)
        axes[0].legend(ncol=2, fontsize=8)
        save(root, fig, 'elastic_increment_contributions.png')


def historical_reference(source, sections):
    from Nastran.aerodynamic_twist import extract_twist, twist_metrics
    from Nastran.sol144_results import aerodynamic_coefficients
    from Nastran.structure_native import _op2
    from Nastran.wingbox_stiffness import table_for
    text = (source.parent/'main_sol144.f06').read_text(errors='replace')
    if 'END OF JOB' not in text or 'FATAL' in text.upper():
        raise ValueError('Historical original SOL144 is incomplete.')
    coeff = {(r['coordinate_system'], r['coefficient']): r for r in aerodynamic_coefficients(text)}
    table = table_for(_op2(source.parent/'main_sol144.op2', ['displacements']).displacements, 1)
    twists = extract_twist(None, table, sections, variant='ORIGINAL_E_1p00', case='historical_tolerance_1e-9')
    previous = json.loads((source.parent.parent/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    state = previous['trim_state']
    return dict(variant='ORIGINAL_E_1p00', stiffness_ratio=1., case='historical_tolerance_1e-9',
        status='READ_ONLY_HISTORICAL', mass_kg=previous['mass_properties']['mass_kg'],
        elev_deg=state['elev_deg'], normal_load_factor=state['normal_load_factor'],
        rigid_CL=coeff['WIND', 'CL']['rigid'], elastic_increment_CL=coeff['WIND', 'CL']['elastic_increment'],
        elastic_total_CL=coeff['WIND', 'CL']['elastic_total'],
        max_native_translation_m=float(np.linalg.norm(table.data[0, :, :3], axis=1).max()),
        **twist_metrics(twists)), twists


def publish(root, summary, modes, states, contributions, twists, numerical, source, sections):
    if summary['run_requested']:
        original, old_twists = historical_reference(source, sections)
        states.append(original)
        twists.extend(old_twists)
        write_rows(root/'stiffness_sensitivity_summary.csv', states)
        write_rows(root/'spanwise_aerodynamic_twist.csv', twists)
    plot_results(root, modes, states, contributions, twists)
    repair = summary['repair_summary']
    lines = ['# MA37壳面修正、刚度敏感性与Ma=4实际扭转', '',
        f'本轮状态：**{summary["status"]}**。四档均以局部修正后的结构为共同几何基准，全结构E与G同步缩放。', '',
        '## 模型与局部修正', '',
        '保持当前无独立帽梁壳翼盒、材料密度2700 kg/m³、泊松比0.33、壳厚及梁截面。'
        '基准E₀=70 GPa、G₀=26.31578947 GPa，四档E/G均同步缩放。'
        '变形翼保持当前锁定传力状态，使用原RBE3补丁。',
        f'九组候选在{repair["local_groups"]}个局部区域重铺共享单层壳面；投影重复面积'
        f'{repair["removed_projected_duplicate_area_m2"]:.8g} m²，材料质量由{repair["original_mass_kg"]:.6f}'
        f'变为{repair["repaired_mass_kg"]:.6f} kg（变化{repair["mass_change_kg"]:+.6f} kg）。',
        '修正保留非重叠壁面与相邻单元的公共边，外部蒙皮坐标及三角形不变。材料面积变化包含共享面的微小几何贴合，不能只用九对交叠面积重复相加。', '',
        '![局部壳面修正](shell_repair_comparison.png)', '',
        '## 原生计算与数值状态', '',
        '工况：Ma=4、10 km、T=226.649 K、ρ=0.01801 kg/m³、P=1171.95 Pa、a=301.8057 m/s，'
        'V=1207.2228 m/s、q=13123.768934 Pa、攻角10°。九个升力面采用ZONA51，忽略机身气动力。',
        '各档使用实际结构自重和质心，固定攻角，自由求解舵偏及垂向载荷因子。每档独立SOL103及三份SOL144；没有增加1g条件。', '',
        '| E/E₀ | 模态 | 网格比较 | 容差复核 | 本档状态 |', '|---:|---|---|---|---|']
    for name in ORDER:
        v = summary['sensitivity_cases'][name]
        lines.append(f'| {v["stiffness_ratio"]:g} | {v.get("modal_status", "NOT_RUN")} | '
            f'{v.get("mesh_status", "NOT_RUN")} | {v.get("solver_tolerance_status", "NOT_RUN")} | {v["status"]} |')
        if v.get('error'):
            lines += ['', f'{name}：{v["error"]}']
    lines += ['', '网格比较沿用相关指标严格小于5%及既有近零绝对量规则；两次求解容差分别为10⁻⁸和10⁻⁹。'
        '新增扭转／挠度指标另列绝对变化，见[numerical_comparison.csv](numerical_comparison.csv)。', '']
    motion = [r for r in numerical if r.get('comparison')]
    if motion:
        lines += ['| E/E₀ | 网格Δ扭转最大值/° | 容差Δ扭转最大值/° | 网格Δ相对挠度最大值/mm | 容差Δ相对挠度最大值/mm |',
                  '|---:|---:|---:|---:|---:|']
        for name in ORDER:
            values = []
            for label, scale in [('relative_twist_deg', 1.), ('relative_section_heave_m', 1000.)]:
                for comparison in ('MESH', 'SOLVER_TOLERANCE'):
                    selected = [r['absolute_difference']*scale for r in motion
                                if r['variant'] == name and r['label'] == label and r['comparison'] == comparison]
                    values.append(f'{max(selected):.7g}' if selected else 'NOT_AVAILABLE')
            lines.append(f'| {summary["sensitivity_cases"][name]["stiffness_ratio"]:g} | '+
                         ' | '.join(values)+' |')
        lines += ['', '上表取左右翼、两种弦线定义、全部展向采样点的最大绝对变化；接近零的扭转未换算为百分比。', '']
    if any('max_load_epsilon' in r for r in states):
        lines += ['| E/E0 | 7296 box载荷ε | 29184 box载荷ε | 收紧容差载荷ε | 收紧容差最终相对残差 |',
                  '|---:|---:|---:|---:|---:|']
        for name in ORDER:
            current = {r['case']: r for r in states if r['variant'] == name}
            if all(n in current and 'max_load_epsilon' in current[n] for n in ('mesh_7296', 'mesh_29184', 'tolerance_1e-9')):
                values = [current[n]['max_load_epsilon'] for n in ('mesh_7296', 'mesh_29184', 'tolerance_1e-9')]
                lines.append(f'| {current["mesh_7296"]["stiffness_ratio"]:g} | '+
                    ' | '.join(f'{v:.5g}' for v in [*values, current['tolerance_1e-9']['aeroelastic_relative_residual']])+' |')
        lines += ['', '载荷ε采用既有10⁻⁶检查限值；气动弹性迭代相对残差另按所请求的AESTOL检查，两者分别报告。', '']
    if modes:
        lines += ['## 模态与刚度缩放', '',
                  '自由—自由SOL103区分六阶刚体和至少44阶弹性模态。前20阶独立描述，没有新旧结构MAC或频率差验收门槛。', '',
                  '| E/E₀ | 第一弹性频率/Hz | 相对√η预期的最大频率误差 |', '|---:|---:|---:|']
        for name in ORDER:
            rs = [r for r in modes if r['variant'] == name and r['classification'] == 'ELASTIC']
            if rs:
                error = max(abs(r.get('scaling_relative_error', 0.)) for r in rs)
                lines.append(f'| {rs[0]["stiffness_ratio"]:g} | {min(r["frequency_hz"] for r in rs):.8g} | {100*error:.5g}% |')
        lines += ['', '![模态缩放](modal_stiffness_scaling.png)', '',
                  '归一化振型显示幅值用于观察形态；E₀前20阶图的显示倍数写在各图中。']
        rigid = [r for r in modes if r['classification'] == 'RIGID_BODY']
        if rigid:
            lines += ['', f'六阶刚体由物理刚体拟合、六维运动秩及与弹性频谱的间隔共同确认。'
                f'本轮刚体等效频率最大为{max(abs(r["frequency_hz"]) for r in rigid):.7g} Hz；'
                '原始正／负特征值和打印频率全部保留。超过旧0.001 Hz绝对切分值的刚体条目在CSV中单独标记，'
                '没有将其改写为零或计入前20阶弹性模态。']
    final = [r for r in states if r['case'] in ('tolerance_1e-9', 'historical_tolerance_1e-9')]
    if final:
        lines += ['', '## 配平与实际扭转', '',
            '| 构型 | 舵偏/° | 载荷因子 | 最大平移/mm | 左／右翼尖相对挠度/mm | 左／右最大相对扭转/° | CL总量 | ΔCL |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in sorted(final, key=lambda r: r['stiffness_ratio'] if r['variant'] != 'ORIGINAL_E_1p00' else -1):
            lines.append(f'| {r["variant"]} | {r["elev_deg"]:.7g} | {r["normal_load_factor"]:.7g} | '
                f'{r["max_native_translation_m"]*1000:.7g} | '
                f'{r["left_tip_relative_heave_m"]*1000:.6g}／{r["right_tip_relative_heave_m"]*1000:.6g} | '
                f'{r["left_max_relative_twist_deg"]:.7g}／{r["right_max_relative_twist_deg"]:.7g} | '
                f'{r["elastic_total_CL"]:.8g} | {r["elastic_increment_CL"]:.8g} |')
        lines += ['', 'ORIGINAL为已有未修正模型的只读结果，未重新计算。其他各档的完整状态见上表，未通过数值检查的档位仅作诊断。', '',
            '![配平敏感性](trim_stiffness_sensitivity.png)', '',
            '### 扭转定义', '',
            '在真实结构蒙皮上切取BASIC等Y截面，沿单元边线性插值平移，采用变形前后弦线在原局部截面平面内的夹角。'
            '有有限厚度的前／后缘取上下蒙皮交点的中点，避免选取单侧蒙皮造成偏差。'
            '正值表示前缘相对抬高、局部攻角增加。完整翼弦包含该截面的操纵面后缘；承力翼面弦线单独报告。',
            '翼根截面使用所有切点拟合三维刚体姿态，再将各截面变形坐标转换回翼根参考姿态，得到相对扭转与挠度。'
            '同时保留拟合残差，用于辨认局部板件变形。攻角10°及配平舵偏没有重复加到弹性扭转中。', '',
            '几何翼尖端面略有非平面误差，最外测量截面统一取几何翼尖内侧0.1 mm处；CSV同时记录请求位置、实际位置和几何翼尖位置，并去除重复展向采样。', '',
            '![展向扭转](spanwise_aerodynamic_twist.png)', '',
            '![前后缘位移](spanwise_front_rear_displacements.png)', '',
            '### 弹性净增量为何较小', '',
            '刚性列取该档弹性配平的相同攻角与舵偏。跨档比较同时列出舵偏和载荷因子的变化；'
            '净俯仰力矩接近零反映配平平衡。最大平移包含共同弯曲运动，前后缘的位移差才直接决定弦线转角。', '',
            '下列贡献采用原生机体系CZ；它与风轴CL的符号不同，转换为'
            'ΔCL=sin(α)ΔCX−cos(α)ΔCZ。正的ΔCZ在本工况对应负的升力增量，不能直接把两者同号比较。']
        for name in ORDER:
            rs = [r for r in contributions if r['variant'] == name and r['coefficient'] == 'CZ' and r['variable'] != 'SUM']
            if len(rs) == 3:
                data = {r['variable']: r['increment_contribution'] for r in rs}
                total = sum(data.values()); cancellation = 1-abs(total)/sum(abs(v) for v in data.values())
                lines += ['', f'{name}：攻角项{data["ANGLEA"]:+.8g}、惯性加速度项{data["URDD3"]:+.8g}、'
                    f'舵偏项{data["ELEV"]:+.8g}，净ΔCZ={total:+.8g}；三项绝对量中约{100*cancellation:.3f}%相互抵消。']
        validated = {r['variant']: r for r in final if r['status'] == 'PASS'}
        baseline = validated.get('E_1p00')
        original = next((r for r in final if r['variant'] == 'ORIGINAL_E_1p00'), None)
        if baseline and original:
            lines += ['', f'与修正前只读结果比较，E₀最大平移变化'
                f'{100*(baseline["max_native_translation_m"]/original["max_native_translation_m"]-1):+.4f}%，'
                f'配平总CL变化{baseline["elastic_total_CL"]-original["elastic_total_CL"]:+.8g}。'
                '局部重铺同时统一共享壁面和相邻传力连接，此差异包含连接一致化的影响，不能仅按移除的材料质量解释。']
            points = [r for r in twists if r['variant'] == 'E_1p00' and r['case'] == 'tolerance_1e-9'
                      and r['side'] == 'right' and r['chord_definition'] == 'COMPLETE_WING_CHORD']
            if points:
                peak = max(points, key=lambda r: abs(r['relative_twist_deg']))
                lines += ['', f'E₀右翼最大相对扭转处位于Y={peak["y_m"]:.6g} m：弦长{peak["chord_m"]:.6g} m，'
                    f'原始后缘减前缘竖向位移差{1000*peak["rear_minus_front_uz_m"]:.6g} mm，'
                    f'原始弦线转角{peak["raw_twist_deg"]:+.6g}°，扣除翼根运动后为{peak["relative_twist_deg"]:+.6g}°。'
                    '共同弯曲位移与改变局部攻角的弦线转动应分别解释。']
        if all(n in validated for n in ('E_0p50', 'E_1p00')):
            a, b = validated['E_0p50'], validated['E_1p00']
            lines += ['', f'刚度减半时，最大平移变为E₀的{a["max_native_translation_m"]/b["max_native_translation_m"]:.4f}倍；'
                f'右翼最大相对扭转绝对值变为{abs(a["right_max_relative_twist_deg"]/b["right_max_relative_twist_deg"]):.4f}倍。'
                '这两项与气动力贡献分解共同用于区分扭转幅度和配平抵消的影响。']
        lines += ['', '![弹性增量贡献](elastic_increment_contributions.png)']
    lines += ['', '## 文件与复现', '',
        '入口：`python main.py --config project_config_shell_wingbox_stiffness_sensitivity.json --solution shell_wingbox_stiffness_sensitivity --run`。',
        '各档原生BDF/F06/F04/log/OP2在固定物理算例目录；本目录的CSV保留实际原生编号、来源和工况。', '',
        *[f'- [{name}]({name})' for name in ('shell_repair_summary.csv', 'modal_frequencies.csv',
            'repaired_element_roles.csv',
            'stiffness_sensitivity_summary.csv', 'sol144_aerodynamic_coefficients.csv',
            'sol144_aerodynamic_forces.csv', 'elastic_increment_contributions.csv', 'spanwise_aerodynamic_twist.csv')
          if (root/'results_analysis'/name).is_file()], '']
    write_result_text(root/'stiffness_sensitivity_report.md', '\n'.join(lines), encoding='utf-8')
