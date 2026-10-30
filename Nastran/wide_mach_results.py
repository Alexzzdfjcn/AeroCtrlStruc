"""Gate-1 reports: explicit missing data and source-only stability evidence."""

import csv
import json
from pathlib import Path

import numpy as np


DESCRIPTIONS = {
    'modal_screening_ranking.csv': '44阶弹性模态预筛；频率Hz，平移为每原生MASS坐标的m，斜率rad，角速率rad/s，载荷因子无量纲；真实气动／控制字段空白表示不可用，不表示数值0。retained尚未定型。',
    'skin_region_modal_participation.csv': '各蒙皮构件的面积加权物理平移RMS，面积m²；不是SPLINE后的原生气动模态。',
    'virtual_imu_support_nodes.csv': '质心附近虚拟IMU的实际蒙皮支撑GRID、BASIC坐标m及分配面积m²；没有新增连接或约束。',
    'elevator_box_definition.csv': '最新静气弹AESURF／AELIST中的256个升降舵box及铰链坐标号；动态控制输入按rad，未继承配平舵偏。',
    'planned_flight_points.csv': '128个拟计算物理工况；Mach、密度kg/m³、速度m/s、动压／静压Pa、温度K；altitude_m为几何高度，geopotential_altitude_m为位势高度。NOT_RUN_GATE1。',
    'proposed_native_tasks.csv': '拟新增15个Mach根扫描＋15个矩阵导出任务；只列具体目录与参数，本次均未求解。',
    'proposed_reduced_frequencies.csv': '拟导出的约化频率，无量纲；覆盖既有低频根及新工况的最高保留频率。',
    'existing_30km_states.csv': '22个既有工况重新检查结果；仅30km单密度，频率Hz、动压Pa、增长率s⁻¹；不能代替高动压包线。',
    'existing_30km_roots.csv': '重新从原生F06读取的根及复模态坐标分类；g、参与率无量纲，实／虚部s⁻¹；包含无向量实根，非新求解。',
    'existing_native_matrix_inventory.csv': '实际OP4记录名及维数；PHDH为结构模态变换矩阵，不是Qhh广义气动力。',
    'existing_physical_mode_verification.csv': 'Ma4和既有最终候选的原生GRID复振型检查；重构残差和物理弹性平移比例无量纲。其余算例未冒称包含GRID复振型。',
    'wide_mach_stability_envelope.csv': '15个Mach的计划覆盖及已有单点；临界动压和最大考核动压阻尼留空，宽速域扫描未运行。',
    'reduced_ms_capacity_audit.csv': '历史79t／1824box秩22证据与当前任务待计算项分列；当前44阶及8/9/10阶容量未测，不沿用历史秩值。',
    'wide_mach_vg_vf_summary.png': '只绘已有30km根、未运行的计划动压范围及物理模态预筛；空白Mach区没有原生稳定性结论。',
    'stage1_pathfinding_report.md': '当前阶段状态及门禁1报告入口；尚未锁定四锚点或核心SET1。',
    'analysis_summary.json': '审计状态、数据可用性、来源引用、具体预算和门禁状态；solver_calls=0。',
}


def serial(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_gate1(path, tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    states = sorted(tables['existing_30km_states'], key=lambda r: r['mach'])
    roots = [r for r in tables['existing_30km_roots'] if r['root_type'] == 'oscillatory']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for category, color, label in (('ELASTIC_COMPLEX', '#4477aa', 'Elastic-dominated roots'),
                                   ('RIGID_COMPLEX', '#cc6677', 'Rigid-dominated oscillation')):
        group = [r for r in roots if r['root_class'] == category]
        axes[0, 0].scatter([r['mach'] for r in group], [r['nastran_damping_g'] for r in group],
            s=9, color=color, alpha=.6, label=label)
        axes[0, 1].scatter([r['mach'] for r in group], [r['frequency_hz'] for r in group],
            s=9, color=color, alpha=.6, label=label)
    axes[0, 0].axhline(0, color='black', linewidth=.7)
    axes[0, 0].set(ylabel='Native damping g (positive = growth)', title='Existing 30 km cases ONLY')
    axes[0, 1].set(ylabel='Frequency (Hz)', title='Native frequencies: no new wide-Mach roots')
    axes[0, 0].legend(fontsize=8)
    for ax in axes[0]:
        ax.set(xlabel='Mach', xlim=(.5, 12.2))
        ax.text(.03, .94, 'No native data below M2 or above M6', transform=ax.transAxes,
            va='top', fontsize=8)
    envelope = tables['wide_mach_stability_envelope']
    axes[1, 0].plot([r['mach'] for r in envelope], [r['planned_q_max_pa']/1000 for r in envelope],
        '--o', color='#228833', label='Planned upper q (NOT RUN)')
    axes[1, 0].scatter([s['mach'] for s in states], [s['dynamic_pressure_pa']/1000 for s in states],
        color='black', s=14, label='Existing 30 km state')
    axes[1, 0].axhline(150/1.32, color='#aa3377', linewidth=.8, label='Design q = 113.636 kPa')
    axes[1, 0].set(xlabel='Mach', ylabel='Dynamic pressure (kPa)', title='Reachable nonnegative standard heights')
    axes[1, 0].legend(fontsize=8)
    ranking = tables['modal_screening_ranking']
    scatter = axes[1, 1].scatter([max(r['aero_support_translation_area_rms'], 1e-18) for r in ranking],
        [r['fuselage_skin_displacement_fraction'] for r in ranking], c=[r['frequency_hz'] for r in ranking],
        cmap='viridis', s=22)
    for row in sorted(ranking, key=lambda r: r['preliminary_rank'])[:3]:
        axes[1, 1].annotate(str(row['mode_id']),
            (max(row['aero_support_translation_area_rms'], 1e-18), row['fuselage_skin_displacement_fraction']),
            fontsize=7, xytext=(3, 3), textcoords='offset points')
    axes[1, 1].set(xscale='log', xlabel='Support skin translation RMS / modal coordinate (m)',
        ylabel='Fuselage skin translation squared-norm fraction', title='Geometric screen; GAF/control NOT AVAILABLE')
    fig.colorbar(scatter, ax=axes[1, 1], label='Normal-mode frequency (Hz)')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle('MA37 Stage 1 / Gate 1: read-only evidence and proposed scan', fontsize=13)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def gate_report(result, tables):
    lines = ['# 阶段1第一步：既有资产只读审计与门禁1', '',
        f'审计状态：**{result["audit_status"]}**；新求解器调用：**0次**；门禁：**{result["gate1_status"]}**。', '',
        '最终采用任务为本独立目录的step1_readonly_audit分析汇总，不替换现有10°静气弹、1g或旧颤振任务。', '']
    if result['audit_status'] != 'PASS':
        return '\n'.join(lines+['具体问题：'+result.get('error', '未完成'), '',
            '本次不发布模态选择、宽速域稳定性或RFA通过结论。其他既有派生文件未被本次采用。'])+'\n'
    mass = result['mass_properties']
    execution = result['proposed_execution']
    geom, imu = result['geometry_screen'], result['virtual_imu']
    lines += ['## 来源与本次实际核查', '',
        f'- 材料积分质量{mass["mass_kg"]:.9f} kg；质心BASIC XYZ={mass["cg_m"]} m。',
        f'- 单元数量：{result["model_counts"]}；当前角色记录完整覆盖{result["material_element_count"]}个材料单元。',
        f'- SOL103保留6阶刚体＋44阶弹性；原生质量、六维刚体空间、频谱、完整性重新检查通过。',
        f'- {result["reused_native_cases"]}个既有SOL145重新读取F06/log/F04、模态基底及有限根清单，实际INCLUDE和质量口径一致；来源文件检查未变。',
        f'- Ma4和既有最终候选共{result["existing_result_findings"]["physical_shape_records"]}条振荡GRID复振型重新核对；其他算例只声明其实际可读取的广义复坐标和原生结果。',
        '- 既有22点仍只代表Ma2～6、30 km单密度；未因读取旧数据而宣称完成高动压扫描。', '',
        '## 模态、升降舵与虚拟IMU预筛', '',
        f'- 气动支撑节点{geom["aero_support_node_count"]}个，均在蒙皮；机身蒙皮节点{geom["fuselage_skin_node_count"]}个。九个翼面没有机身非定常气动网格。',
        '- 当前OP4实际只有MHH、KHH、PHDH。PHDH是结构模态变换矩阵；真实气动Phi、Qee/Qre/Qer和Qhδ均NOT_AVAILABLE。',
        '- 蒙皮面积加权平移和支撑节点响应属于几何预筛，不能证明某阶完全气动静默。机身局部模态仍可能通过结构连接和翼面运动参与耦合。',
        f'- 44阶中有{len(geom["fuselage_skin_dominated_mode_ids_gt90pct"])}阶的机身蒙皮平方范数占比超过90%，原生模态号为{geom["fuselage_skin_dominated_mode_ids_gt90pct"]}。90%仅描述局部化，不是截断或物理误差门槛。',
        f'- 气动支撑平移RMS范围{geom["support_rms_min"]:.6e}～{geom["support_rms_max"]:.6e} m/原生MASS坐标，说明支撑响应存在明显差异；最终仍需Qee和Qhδ定量判断。',
        f'- 最新升降舵从静气弹AESURF读取，256个box，铰链原点{result["elevator_definition"]["hinge_origin_basic_m"]} m，轴向{result["elevator_definition"]["hinge_axis_basic"]}。只继承定义，不继承10°配平舵偏。',
        '- 旧ASE使用64个升降舵box和已经不存在的GRID11040321，其控制矩阵与传感器数值没有迁移到新模型。',
        f'- 虚拟IMU：质心X±{imu["half_window_m"]} m机身蒙皮面积平均运动，{imu["node_count"]}个支撑节点，BASIC +Y俯仰、+Z法向；运动秩6，刚体重现残差{imu["rigid_reproduction_residual"]:.3e}。没有向模型加入约束。',
        '- 表中的俯仰角速率／法向过载观测量采用各阶自然频率；属于虚拟测量的可观度代理，不代表硬件IMU已定义。局部弹性残差单列。',
        '- 预排序只对支撑响应、角速率观测量和法向过载观测量作最大值归一并等权平均；缺少真实控制力，不能作为最终三通道筛选。所有retained=PENDING_STEP2；本次没有定型SET1。', '',
        '频率相邻相差≤0.1%的模态另列频率邻域与子空间范数，后续不因近重子空间内基底转动单独删去某阶；该邻域仅用于筛选，不是频率误差门槛。', '',
        '|预排序|原生模态|频率Hz|支撑平移RMS|机身蒙皮平方范数占比|',
        '|---:|---:|---:|---:|---:|']
    for row in sorted(tables['modal_screening_ranking'], key=lambda r: r['preliminary_rank'])[:12]:
        lines.append(f'|{row["preliminary_rank"]}|{row["mode_id"]}|{row["frequency_hz"]:.6f}|'
            f'{row["aero_support_translation_area_rms"]:.4e}|{100*row["fuselage_skin_displacement_fraction"]:.3f}%|')
    lines += ['', '完整44阶及十个蒙皮构件的逐阶数据见results_analysis中的预筛表和构件参与表。', '',
        '## 既有稳定性证据的边界', '',
        f'- 本次重新读取发现弹性主导正增长记录{result["existing_result_findings"]["positive_elastic_root_records"]}条；另有正实根记录{result["existing_result_findings"]["positive_real_root_records"]}条，不能宣称整机稳定。',
        '- 既有低频增长振荡仍按刚体主导、伴微弱弹性响应解释；不能把该边界当作经典结构颤振。',
        '- 模态表中既有增长刚体振荡的逐模态权重来自Ma4和既有候选的GRID复振型投影，未把所有22点的原生编号直接当作源SOL103逐模态身份。',
        '- 宽速域最大阻尼、弹性临界动压、刚体振荡临界动压和四锚点全部待第二步；空值表示未测，不是零或稳定。', '',
        '## 门禁1：拟新增计算清单', '',
        f'基础新增**{execution["base_solver_tasks"]}项SOL145任务**：15个Mach的根扫描＋15个升降舵／气动矩阵导出；根扫描共**{execution["base_physical_states"]}个物理子工况**。', '',
        '每个Mach独立，根扫描每个子工况只有一个(rho, Mach, V)匹配组合，避免FLFACT笛卡尔积。矩阵导出是新输入要求，不是重新提交或覆盖旧22个任务。', '',
        '基础动压：5、10、20、40、60、80、100、113.636364、125、150 kPa；按海平面上限截断并补端点。150 kPa=1.32q_D，q_D=113.636364 kPa。', '',
        '|Mach|方法|新物理工况数|可达上限kPa|q_D可达|', '|---:|---|---:|---:|---|']
    for row in tables['wide_mach_stability_envelope']:
        lines.append(f'|{row["mach"]:.2f}|{"DLM" if row["mach"] < 1 else "ZONA51"}|'
            f'{row["planned_state_count"]}|{row["planned_q_max_pa"]/1000:.6f}|{"是" if row["design_q_reachable"] else "否"}|')
    lines += ['', '- 先检查Ma4根扫描和矩阵导出，再推进其余Mach；既有22个原生算例仅只读复用。',
        f'- 50阶MASS、SHFSCL=8.0、PK TCUB／EPS=1e-5；拟k表{execution["k_count"]}点，范围{execution["k_min"]:.9g}～{execution["k_max"]:.9g}，含25%最高频率余量及既有低k。',
        '- 强制原生命令参数sysfield=mapio=no,report=yes,timing=yes。',
        '- 基础清单不包含自适应开销：匹配补点总计≤32，每候选二分≤16轮，动压括区相对宽度≤1%，频率越界最多补表两次。到限未解决时保留UNRESOLVED。',
        '- US1976采用0～84.852 km位势高度层模型；CSV同时给出几何高度。每点检查V=Ma、q=rho V²/2，旧30 km固定大气保留原精确值。',
        '- Ma0.90／0.95仅线性近声速探路，不宣称真实跨声速凹坑；Ma8／10／12为冷态薄升力面扩展，后续用同一离散的一阶活塞理论作离线趋势对照。', '',
        '## 后续降阶和RFA门槛', '',
        '- 从44阶弹性中比较8／9／10阶，保留六阶刚体。四组Mach锚点尚未锁定，SET1尚未生成。',
        '- 当前44阶与核心弹性子块需在同一最新数据、同一Mach和频带下比较；历史79 t／1824box的必要秩22不能替代当前容量。',
        '- MS尝试4／6／8／10／12个标量气动滞后状态；1% RMS和5%正常幅值点标准不变，训练／留出／盲检独立。必要秩小于弹性维数不是通过充分条件。',
        '- 完整开环Ap维数=2(6+n_e)+r，不含旧20Hz执行机构；原生根复现、截断、拟合和实现闭合误差分别验收。',
        '- 当前新GAF、控制力、MS／Roger拟合及状态空间均未运行。网格、模态数量及容差复核NOT_RUN。', '',
        '## 复现与批准边界', '',
        '配置：'+str(result['config_path']), '',
        '执行main.py --config <该配置>读取审计；加--postprocess-only同样只读原生资料并重建派生结果，缺失输入时报具体问题，绝不补算。', '',
        ('**门禁1已批准；本次未带--run，仅重新审计。执行第二步使用--run，纯后处理使用--postprocess-only，均无需再次审批。**'
         if result['gate1_status'] == 'APPROVED' else
         '**请审阅本报告、planned_flight_points.csv及proposed_native_tasks.csv，明确确认后才接续第二步。当前--run被门禁拒绝，不启动任何求解器。**'), '',
        '方法来源：[US Standard Atmosphere 1976](https://ntrs.nasa.gov/citations/19770009539)；'
        '[MSC气动弹性指南](https://help-be.hexagonmi.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)；'
        '[NASA TP-2776](https://ntrs.nasa.gov/citations/19880015239)。']
    return '\n'.join(lines)+'\n'


def task_guide(root, result):
    lines = ['最终采用任务', f'父级任务：{root}',
        f'本阶段最终采用成果：{result.get("final_case")}；目录：{result.get("final_directory")}',
        '采用范围：第一步离线审计与预筛，不替换现有静气弹或颤振任务。',
        '气动box数：7296；PK EPS：1e-5（拟新增任务）；AESTOL不用于SOL145。',
        f'当前状态：{result["status"]}；审计：{result["audit_status"]}；新求解器调用：0。',
        f'门禁报告：{root / "step1_readonly_audit_report.md"}', '',
        '任务引用与复用关系（来源 → 使用任务；用途；本次状态）']
    record = result.get('source_records', {})
    for key, purpose in (('source_structure', '最新结构输入与质量积分，仅只读'),
                         ('modal_source_dir', 'SOL103原生物理模态、六维刚体与质量口径'),
                         ('aero_geometry', '7296几何和SPLINE支撑节点定义')):
        if key in record:
            lines.append(f'{record[key]} → {root / "results_analysis"}；{purpose}；{result["audit_status"]}')
    for key, purpose in (('flutter_result_dir', '22个原生F06/OP4及Ma4／候选GRID复振型，实际读取范围见报告'),
                         ('ase_definition_dir', '旧升降舵和传感器定义对照，未继承其数值矩阵'),
                         ('historical_ms_dir', '旧秩容量及失败方法说明，不作为当前容量')):
        lines.append(f'{result["sources"][key]} → {root / "results_analysis"}；{purpose}；只读来源')
    lines += ['', '目录与文件', 'results_analysis：本次派生表、图、摘要和文件说明。',
        'project_config_stage1_wide_mach_pathfinding.json：本入口配置，所有来源路径相对于配置文件。',
        'step1_readonly_audit_report.md：门禁1审计、128工况及30任务具体清单。',
        '拟Mach/pressure_scan、Mach/control_matrix_export目录尚未生成，均NOT_RUN_GATE1；无模型或原生结果副本。',
        '第二步依赖：门禁1完成并获用户明确批准 → Ma4检查 → 其余Mach → 分支／锚点 → 核心模态／RFA。']
    known = {'results_analysis'}
    lines += [p.name+'：本次未参与。' for p in root.iterdir() if p.is_dir() and p.name not in known]
    return '\n'.join(lines)+'\n'


def publish(root, config, result, tables):
    root = Path(root)
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    result['config_path'] = str(config.config_path)
    outputs = []
    if result['audit_status'] == 'PASS':
        for name, rows in tables.items():
            path = analysis/(name+'.csv')
            write_table(path, rows)
            outputs.append(path.name)
        plot_gate1(analysis/'wide_mach_vg_vf_summary.png', tables)
        outputs.append('wide_mach_vg_vf_summary.png')
    report = gate_report(result, tables)
    (root/'step1_readonly_audit_report.md').write_text(report, encoding='utf-8')
    (analysis/'stage1_pathfinding_report.md').write_text(
        '# 宽速域离线探路：当前阶段\n\n'
        f'当前状态：{result["status"]}；本次新求解器调用0次。\n\n'
        '第一步具体结果、数据缺口、来源及新增任务清单见[门禁1只读审计报告](../step1_readonly_audit_report.md)。\n\n'
        '本目录的包线表和图明确区分既有30km单点与未运行的宽速域扫描；'
        '核心SET1、四个锚点、真实GAF和RFA／Ap验收均未完成。\n', encoding='utf-8')
    outputs.append('stage1_pathfinding_report.md')
    result['outputs'] = outputs
    (analysis/'analysis_summary.json').write_text(json.dumps(result, ensure_ascii=False,
        indent=2, default=serial, allow_nan=False)+'\n', encoding='utf-8')
    descriptions = ['本次最终采用：step1_readonly_audit（离线诊断，非新原生求解）。',
        f'审计状态：{result["audit_status"]}；新求解器调用0；门禁1：{result["gate1_status"]}。',
        '来源及任务依赖见父级任务说明.txt；完整门禁报告位于父级step1_readonly_audit_report.md。', '']
    descriptions += [name+'：'+DESCRIPTIONS[name] for name in outputs]
    descriptions.append('analysis_summary.json：'+DESCRIPTIONS['analysis_summary.json'])
    if result['audit_status'] != 'PASS':
        descriptions += ['本次失败，未列出的已有表／图未被重新验收或采用。', result.get('error', '')]
    (analysis/'文件说明.txt').write_text('\n'.join(descriptions)+'\n', encoding='utf-8')
    (root/'任务说明.txt').write_text(task_guide(root, result), encoding='utf-8')
