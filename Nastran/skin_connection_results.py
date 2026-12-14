"""Publish measured connection sensitivity without adopting diagnostic structures."""

import numpy as np

from Nastran.output_layout import plot_path, write_result_text
from Nastran.structure_sections import SKIN_PIDS
from Nastran.wingbox_stiffness import write_rows


LABELS = {'baseline': '当前原连接', 'wing_interface_localized': '翼部接口局部化',
          'skin_connections_localized': '全机蒙皮连接局部化'}
MANAGED = ('stiffness_summary.csv', 'spanwise_response.csv', 'strain_energy_groups.csv',
    'strain_energy_comparison.csv',
    'connection_load_path.csv', 'connection_patch_changes.csv', 'stiffness_comparison.csv',
    'connection_region_response.csv', 'connection_stiffness_report.md',
    'connection_patches.png', 'spanwise_response.png', 'stiffness_comparison.png')


def region_responses(model, baseline, current, variant):
    groups = {name: sorted({n for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == pid
                           for n in e.node_ids}) for name, pid in SKIN_PIDS.items()}
    result = []
    for (side, kind, factor), (ids, field) in current.items():
        if factor != 1:
            continue
        old_ids, reference = baseline[side, kind, factor]
        if not np.array_equal(ids, old_ids):
            raise ValueError('Native GRID order changed between mechanical variants.')
        positions = {int(n): i for i, n in enumerate(ids)}
        for name, nodes in groups.items():
            if not nodes:
                continue
            ix = [positions[n] for n in nodes]
            a, b = reference[ix].astype(float), field[ix].astype(float)
            difference = np.linalg.norm(b-a, axis=1)
            scale = float(np.sqrt(np.mean(np.sum(a*a, axis=1))))
            rms = float(np.sqrt(np.mean(difference*difference)))
            result.append(dict(variant=variant, side=side, load_type=kind, component=name,
                nodes=len(nodes), baseline_translation_rms_m=scale, difference_rms_m=rms,
                difference_peak_m=float(max(difference)), difference_rms_relative=rms/scale if scale > 1e-14 else ''))
    return result


def comparisons(rows, accepted):
    reference = {(r['side'], r['load_type']): r for r in rows
                 if r['variant'] == 'baseline' and r['load_factor'] == 1}
    result = []
    for row in rows:
        if row['variant'] == 'baseline' or row['load_factor'] != 1:
            continue
        base = reference[row['side'], row['load_type']]
        for quantity in ('raw_tip_z_m', 'relative_tip_z_m', 'raw_tip_twist_rad', 'relative_tip_twist_rad',
                'EI_app_Nm2', 'GJ_app_Nm2', 'native_strain_energy_J', 'external_half_work_J',
                'C_FF_m_per_N', 'C_FT_per_N', 'C_TF_per_N', 'C_TT_rad_per_Nm'):
            if quantity not in row or row[quantity] == '':
                continue
            a, b = base[quantity], row[quantity]
            result.append(dict(variant=row['variant'], side=row['side'], load_type=row['load_type'],
                quantity=quantity, baseline=a, localized=b, absolute_change=b-a,
                relative_change=(b-a)/a if abs(a) > 1e-14 else '',
                status='NUMERICALLY_ACCEPTED' if accepted else 'NOT_ACCEPTED'))
    return result


def energy_comparisons(rows, energies, accepted):
    cases = {(r['variant'], r['subcase']): r for r in rows if r['load_factor'] == 1}
    baseline = {}
    for row in energies:
        case = cases.get((row['variant'], row['subcase']))
        if case and row['variant'] == 'baseline':
            baseline[case['side'], case['load_type'], row['group']] = row
    result = []
    for row in energies:
        case = cases.get((row['variant'], row['subcase']))
        if not case or row['variant'] == 'baseline':
            continue
        base = baseline[case['side'], case['load_type'], row['group']]
        a, b = base['strain_energy_J'], row['strain_energy_J']
        result.append(dict(variant=row['variant'], side=case['side'], load_type=case['load_type'], group=row['group'],
            baseline_energy_J=a, localized_energy_J=b, energy_change_J=b-a,
            energy_relative_change=(b-a)/a if abs(a) > 1e-14 else '',
            baseline_fraction=base['fraction_of_native_total'], localized_fraction=row['fraction_of_native_total'],
            fraction_change=row['fraction_of_native_total']-base['fraction_of_native_total'],
            status='NUMERICALLY_ACCEPTED' if accepted else 'NOT_ACCEPTED'))
    return result


def figures(root, model, patch_rows, curves, comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei'], 'axes.unicode_minus': False, 'font.size': 10})
    colors = {'baseline': '#285b91', 'wing_interface_localized': '#d67d25', 'skin_connections_localized': '#288566'}
    skin = [np.array([model.nodes[n].xyz[[1, 0]] for n in e.node_ids])
            for e in model.elements.values() if e.type == 'CTRIA3' and e.pid <= 10]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), constrained_layout=True)
    for ax, variant in zip(axes, list(LABELS)[1:]):
        ax.add_collection(PolyCollection(skin, facecolors='#dde5eb', edgecolors='#c0cbd3', linewidths=.15))
        selected = [r for r in patch_rows if r['variant'] == variant and r['status'] == 'LOCALIZED']
        if selected:
            ax.scatter([r['y_m'] for r in selected], [r['x_m'] for r in selected], s=3,
                color=colors[variant], alpha=.6, label=f'调整 {len(selected)} 处')
            ax.legend(loc='lower right')
        ax.autoscale(); ax.set_aspect('equal'); ax.set_xlabel('Y / m'); ax.set_ylabel('X / m')
        ax.set_title(LABELS[variant]); ax.grid(alpha=.2)
    fig.suptitle('连接补丁调整位置（点为内部参考节点；机身夹持框及其直接连接保留）')
    fig.savefig(plot_path(root/'connection_patches.png'), dpi=180); plt.close(fig)
    if not curves:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for i, side in enumerate(('left', 'right')):
        for variant in LABELS:
            for j, kind in enumerate(('vertical', 'torsion')):
                values = sorted((r for r in curves if r['variant'] == variant and r['side'] == side
                    and r['load_type'] == kind and r['load_factor'] == 1), key=lambda r: r['eta_m'])
                field = 'relative_displacement_z_m' if j == 0 else 'relative_twist_rad'
                multiplier = 1000 if j == 0 else 180/np.pi
                axes[i,j].plot([r['eta_m'] for r in values], [multiplier*r[field] for r in values],
                    '.-', color=colors[variant], label=LABELS[variant])
        for j in (0, 1):
            axes[i,j].set_xlabel('距翼根投影展长 / m'); axes[i,j].grid(alpha=.25)
            axes[i,j].set_title(('左翼' if side == 'left' else '右翼')+('竖向力工况' if j == 0 else '扭矩工况'))
            axes[i,j].set_ylabel('相对翼根挠度 / mm' if j == 0 else '相对翼根扭转 / °')
    axes[0,0].legend()
    fig.savefig(plot_path(root/'spanwise_response.png'), dpi=180); plt.close(fig)
    if not comparison:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, quantity, title in zip(axes, ('EI_app_Nm2', 'GJ_app_Nm2'), ('表观弯曲刚度EI', '表观扭转刚度GJ')):
        for j, variant in enumerate(list(LABELS)[1:]):
            values = [next(r['relative_change']*100 for r in comparison
                if r['variant'] == variant and r['side'] == side and r['quantity'] == quantity)
                for side in ('left', 'right')]
            positions = np.arange(2)+(j-.5)*.32
            ax.bar(positions, values, .32, color=colors[variant], label=LABELS[variant])
            for x, y in zip(positions, values):
                ax.text(x, y, f'{y:+.2f}%', ha='center', va='bottom' if y >= 0 else 'top', fontsize=9)
        ax.set_xticks([0, 1], ['左翼', '右翼']); ax.set_ylabel('相对原连接变化 / %')
        ax.set_title(title); ax.axhline(0, color='#555555', linewidth=.7); ax.grid(axis='y', alpha=.25)
        ax.margins(y=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
    fig.suptitle('同载荷、同夹持连接敏感性；变化量不等于真实结构误差')
    fig.tight_layout(rect=(0, .09, 1, .93))
    fig.savefig(plot_path(root/'stiffness_comparison.png'), dpi=180); plt.close(fig)


def publish(root, model, measurements, summary, patches, rows, curves, energies, transfer, regions):
    accepted = summary['status'] == 'PASS'
    comparison = comparisons(rows, accepted)
    energy_comparison = energy_comparisons(rows, energies, accepted)
    destination = root/'results_analysis'
    destination.mkdir(parents=True, exist_ok=True)
    for name, values in (('stiffness_summary.csv', rows), ('spanwise_response.csv', curves),
            ('strain_energy_groups.csv', energies), ('connection_load_path.csv', transfer),
            ('connection_patch_changes.csv', patches), ('stiffness_comparison.csv', comparison),
            ('strain_energy_comparison.csv', energy_comparison),
            ('connection_region_response.csv', regions)):
        write_rows(destination/name, values)
    checks = summary['stiffness_checks']
    if rows:
        checks['max_numerical_residuals'] = {key: max(abs(r.get(key, 0.)) for r in rows) for key in
            ('force_balance_relative', 'moment_balance_relative', 'work_energy_relative',
             'reciprocity_relative', 'linearity_relative')}
    checks['response_changes'] = [r for r in comparison if r['quantity'] in ('EI_app_Nm2', 'GJ_app_Nm2')]
    text = ['# 当前结构蒙皮连接同载荷刚度对照', '',
        f'本次状态：{summary["status"]}；原生数值检查：{checks["numerical_status"]}。',
        '诊断副本不替换飞行模型。当前最终采用的1g任务继续为：'+summary['adopted_flight_directory'], '',
        '## 输入与试验边界', '',
        '实际结构：'+summary['source_structure'],
        f'当前结构质量{summary["mass_properties"]["mass_kg"]:.9f} kg；材料、厚度、梁截面、单元和节点坐标保持一致。',
        f'原构件角色与{summary["sources"]["repaired_role_count"]}条修正角色合并后完整覆盖材料单元。',
        f'夹持机身X={summary["fixture"]["frame_x_m"]:.5f} m闭合框的{summary["fixture"]["skin_patch_nodes"]}个原蒙皮支持节点；'
        '三个模型采用相同夹持，夹持框及其直接RBE3保留。该边界是机械试验定义，不是飞行固定边界。',
        '左右翼尖分别施加Fz=1000 N与向外展向扭矩1000 N·m；原连接增加两倍载荷检查。'
        '节点力与截面运动拟合功共轭，不增加刚性加载连接。',
        '本次不重算SOL103／144、CBTPS或CBAERO，不进行气动网格或容差验证。',
        '1g来源状态为'+str(summary['sources']['source_status'])+'；保留来源警告'+str(summary['sources'].get('source_warning'))+'。', '',
        '| 翼侧 | 加载截面Y / m | 投影试验长度L / m |', '|---|---:|---:|']
    for side, measurement in measurements.items():
        text.append(f'| {side} | {measurement["tip"]["center"][1]:.6f} | {measurement["length_m"]:.6f} |')
    text += ['',
        '## 连接调整范围', '',
        '只保留原支持节点子集，按原蒙皮属性和连通片分别选择最近的完整三角形，跨分支取并集。'
        '保留所选节点原权重、REFGRID、REFC和Ci；无完整三角形或不能安全缩小的分支不修改。'
        '不以节点数量减少代替几何依据，不将几何间隙增加为材料。', '',
        '| 算例 | 直接蒙皮连接数 | 实际调整数 |', '|---|---:|---:|']
    for variant, item in checks['patch_summary'].items():
        text.append(f'| {LABELS[variant]} | {item["direct_skin_connections"]} | {item["changed"]} |')
    text += ['', '夹持区域、非蒙皮内部连接及保留分支不属于已调整覆盖范围；'
        '逐项必要调整记录、几何范围和保留原因见connection_patch_changes.csv。', '',
        '![连接调整位置](connection_patches.png)', '', '## 同载荷响应', '',
        '| 模型 | 翼侧 | 载荷 | 原始翼尖Z / mm | 相对翼根Z / mm | 相对翼根扭转 / ° | EI或GJ / MN·m² | 应变能 / J |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['load_factor'] != 1:
            continue
        rigidity = r.get('EI_app_Nm2') or r.get('GJ_app_Nm2')
        text.append(f'| {LABELS[r["variant"]]} | {r["side"]} | {r["load_type"]} | '
            f'{r["raw_tip_z_m"]*1000:.6f} | {r["relative_tip_z_m"]*1000:.6f} | '
            f'{np.degrees(r["relative_tip_twist_rad"]):.6f} | {rigidity/1e6:.6f} | {r["native_strain_energy_J"]:.9g} |')
    text += ['', '表观EI=F L³/(3δ)，GJ=T L/Δθ；采用同一投影展长和翼根参考扣除，'
        '不将其当作沿展向恒定的局部截面属性。互等性使用原始功共轭柔度，另报根部相对响应。', '',
        '![展向响应](spanwise_response.png)', '', '## 影响量与判断', '']
    if accepted:
        text += ['| 对照模型 | 翼侧 | 指标 | 相对原连接变化 / % |', '|---|---|---|---:|']
        for r in checks['response_changes']:
            text.append(f'| {LABELS[r["variant"]]} | {r["side"]} | {r["quantity"]} | {r["relative_change"]*100:.6f} |')
        text += ['', '![表观刚度变化](stiffness_comparison.png)', '',
            '上述数值是连接表示改变产生的可复现敏感性，不是与真实接头比较得到的误差。'
            '正值表示该局部化诊断副本在对应指标下更硬，负值表示更柔；不能预设缩小RBE3补丁一定降低刚度。',
            '材料刚度和蒙皮自由度没有被改变；内部构件刚度通过连接传入蒙皮的路径及插值范围可以改变响应。'
            '结果用于定位敏感区域，不据此自动修改设计或宣布所有连接均准确。']
        for variant in list(LABELS)[1:]:
            values = [r for r in checks['response_changes'] if r['variant'] == variant]
            phrases = []
            for quantity, name in (('EI_app_Nm2', 'EI'), ('GJ_app_Nm2', 'GJ')):
                changes = [r['relative_change']*100 for r in values if r['quantity'] == quantity]
                phrases.append(f'{name}变化{min(changes):.6f}%～{max(changes):.6f}%')
            text.append(LABELS[variant]+'：左右翼'+ '，'.join(phrases)+'。')
            for quantity, name in (('raw_tip_z_m', '原始翼尖Z位移'), ('native_strain_energy_J', '总应变能')):
                changes = [r['relative_change']*100 for r in comparison if r['variant'] == variant
                           and r['load_type'] == 'vertical' and r['quantity'] == quantity]
                text.append(f'竖向力工况下，{name}变化{min(changes):.6f}%～{max(changes):.6f}%；该量不含翼根参考扣除。')
        if regions:
            text += ['', '各加载工况下，以下区域的蒙皮节点平移差RMS最大（同一夹持坐标系）：', '',
                '| 对照模型 | 加载侧 | 载荷 | 区域 | 平移差RMS / mm |', '|---|---|---|---|---:|']
            for variant in list(LABELS)[1:]:
                for side in ('left', 'right'):
                    for kind in ('vertical', 'torsion'):
                        r = max((v for v in regions if v['variant'] == variant and v['side'] == side
                            and v['load_type'] == kind), key=lambda v: v['difference_rms_m'])
                        text.append(f'| {LABELS[variant]} | {side} | {kind} | {r["component"]} | {r["difference_rms_m"]*1000:.6g} |')
    else:
        text += ['本次尚未通过全部原生数值检查，不发布连接刚度影响的通过结论。', summary.get('error', '当前仅准备输入，未请求求解。')]
    text += ['', '## 应变能与数值检查', '',
        'strain_energy_groups.csv按蒙皮、腹板、翼肋和机身梁等构件分组给出能量与占比；'
        '同一外载下的总能量与半外功一起检查。能量占比不是可直接相加的独立刚度份额。',
        '数值门槛：力／力矩平衡、能量一致性、能量分组完整性及互等性小于1e-4；'
        '两倍载荷线性缩放小于1e-5；接口自由体沿用已有1e-3尺度。'
        '插值运动基秩6、归一化条件数不超过1e4、刚体重现误差不超过1e-9。'
        '这些数值尺度不是物理刚度误差界，不另设统一5%门槛。']
    if accepted and energy_comparison:
        text += ['', '各对照工况中应变能绝对变化最大的两个构件组如下；完整分布变化见strain_energy_comparison.csv。', '',
            '| 对照模型 | 加载侧／载荷 | 构件组 | 原能量 / J | 对照能量 / J | 占比变化 / 百分点 |',
            '|---|---|---|---:|---:|---:|']
        for variant in list(LABELS)[1:]:
            for side in ('left', 'right'):
                for kind in ('vertical', 'torsion'):
                    selected = sorted((r for r in energy_comparison if r['variant'] == variant and r['side'] == side
                        and r['load_type'] == kind), key=lambda r: abs(r['energy_change_J']), reverse=True)[:2]
                    for r in selected:
                        text.append(f'| {LABELS[variant]} | {side}／{kind} | {r["group"]} | '
                            f'{r["baseline_energy_J"]:.7g} | {r["localized_energy_J"]:.7g} | {r["fraction_change"]*100:.6f} |')
    for key, value in checks.get('max_numerical_residuals', {}).items():
        text.append(f'- {key}：{value:.6e}')
    for name, job in summary['jobs'].items():
        for warning in job.get('reviewed_warnings', []):
            text.append(f'- {name}原生警告：{warning}')
    text += ['', '本次没有对实际1g配平角度、舵偏或气动反馈进行新的对照计算；'
        '不能将机械试验的变化百分比直接套用到配平结果。', '']
    figures(destination, model, patches, curves, comparison if accepted else [])
    text = [line for line in text if not (line.startswith('![') and not (destination/line.split('](')[1][:-1]).is_file())]
    write_result_text(destination/'connection_stiffness_report.md', '\n'.join(text), encoding='utf-8')
