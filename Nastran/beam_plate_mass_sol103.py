"""Independent 90t concept mass SOL103; no static or aerodynamic workflow."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.beam_plate_concept import write_csv, read_modes, descriptions, draw, reuse_shape_review, plotting
from Nastran.beam_plate_geometry import require
from Nastran.beam_plate_lumped_mass import LumpedBuilder, settings, total_mass
from Nastran.beam_plate_mass_modes import frequency_estimates, body_observations, body_plots
from Nastran.beam_plate_physical import plain, modal_energy, validate_mode_table, correlate_estimates, section_motions
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native


def material_vectors(builder, table):
    nodes = builder.original_grids
    keep = [i for i, (n, _) in enumerate(table.node_gridtype) if int(n) in nodes]
    return SimpleNamespace(node_gridtype=table.node_gridtype[keep], modes=table.modes, data=table.data[:, keep])


def component_budget(builder):
    material = defaultdict(float)
    for eid, e in builder.source_model.elements.items():
        material[builder.roles[eid][1]] += e.Mass()
    added = defaultdict(float)
    for g in builder.mass_groups: added[g['component']] += g['added_mass_kg']
    return [dict(component=c, known_material_mass_kg=m, added_mass_kg=added[c], total_mass_kg=m+added[c],
                 available_volume_m3=builder.budget['available_volume_m3'].get(c, 0.)) for c, m in material.items()]


def mass_plot(builder, directory):
    plt = plotting(); fig, axes = plt.subplots(2, 1, figsize=(13, 9), layout='constrained')
    groups = builder.mass_groups
    for components, color, label in (({'body'}, '#272727', '机身集中质量'),
                                    ({'l_wing','r_wing','l_m_wing','r_m_wing'}, '#2774c4', '翼面附加质量'),
                                    ({'l_tail','r_tail','elev','l_aileron','r_aileron'}, '#b755a3', '尾翼及舵面附加质量')):
        rows = [g for g in groups if g['component'] in components]
        if rows:
            p = np.array([g['cg_m'] for g in rows]); m = np.array([g['mass_kg'] for g in rows])
            axes[0].scatter(p[:, 0], p[:, 1], s=np.clip(np.sqrt(m)*1.6, 3, 140), color=color, alpha=.5, label=label)
    for e in builder.model.elements.values():
        if e.type == 'CBEAM' and builder.roles[e.eid][1] == 'body':
            p = np.array([builder.model.nodes[n].xyz for n in e.node_ids]); axes[0].plot(p[:, 0], p[:, 1], color='black', lw=.8)
    axes[0].set(xlabel='X / m', ylabel='Y / m', aspect='equal', title='CONM2质量点位置；点大小随质量变化，仅用于显示')
    axes[0].legend()
    rows = sorted([g for g in groups if g['component'] == 'body'], key=lambda g:g['cg_m'][0])
    axes[1].bar([g['cg_m'][0] for g in rows], [g['mass_kg'] for g in rows], width=.45, color='#444444')
    axes[1].set(xlabel='机身X / m', ylabel='梁段集中质量 / kg', title='机身梁段：已知材料质量＋按可用容积分配的缺失质量')
    fig.suptitle('90 t概念全机质量；材料自重和附加集中质量分别计入')
    fig.savefig(directory/'mass_distribution.png', dpi=150); plt.close(fig)


def publish(root, summary, builder, modes=(), table=None, energy=(), observations=(), curves=()):
    analysis = root/'results_analysis'; analysis.mkdir(exist_ok=True)
    ready = builder is not None and summary.get('input_status') == 'PASS'
    if ready:
        write_csv(analysis/'component_mass_budget.csv', component_budget(builder))
        write_csv(analysis/'concentrated_mass_parameters.csv', builder.mass_groups)
        write_csv(analysis/'mass_interpolation_connections.csv', builder.mass_connections)
        write_csv(analysis/'beam_section_parameters.csv', builder.sections)
        write_csv(analysis/'element_roles.csv', [dict(element_id=eid, role=r, component=c) for eid, (r, c) in builder.roles.items()])
        mass_plot(builder, analysis)
        selected = summary.get('body_candidate_modes', [])
        shaped = modes if table is not None and all('elastic_order' in r for r in modes if r['classification']=='ELASTIC') else ()
        draw(builder, analysis, shaped, table if shaped else None, extra_modes=selected)
        write_csv(analysis/'modal_section_motion.csv', section_motions(builder, shaped, table if shaped else None))
    write_csv(analysis/'modal_frequencies.csv', modes)
    write_csv(analysis/'modal_strain_energy.csv', energy)
    write_csv(analysis/'body_bending_metrics.csv', observations)
    write_csv(analysis/'body_bending_curves.csv', curves)
    write_csv(analysis/'independent_frequency_estimates.csv', summary.get('frequency_estimates', []))
    write_csv(analysis/'frequency_scale_checks.csv', summary.get('frequency_scale_checks', []))
    if observations:
        body_plots(analysis, observations, curves, summary.get('body_candidate_modes', []))
    write_report(root, summary, builder, modes, observations)
    (analysis/'analysis_summary.json').write_text(json.dumps(plain(summary), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    (analysis/'文件说明.txt').write_text(
        '本目录：90 t概念质量、原承力刚度保持的独立SOL103；状态以analysis_summary.json为准。\n'
        'component_mass_budget.csv：已知材料、附加及总质量kg，可用容积m³；不是设备实测质量清单。\n'
        'concentrated_mass_parameters.csv：每个CONM2的来源单元、质量kg、质心m、完整质心惯量kg·m²。\n'
        'mass_interpolation_connections.csv：仅连接质量节点的局部RBE3、支持自由度、秩和六维运动重现。\n'
        'beam_section_parameters.csv／element_roles.csv：原承力截面与构件归属，截面不随90 t补质量增强。\n'
        'modal_frequencies.csv／modal_strain_energy.csv：50阶原生频率Hz及全部弹性阶构件能量分布。\n'
        'body_bending_metrics.csv／body_bending_curves.csv：全部弹性阶机身参与及扣除六维刚体运动后的沿机身曲线。\n'
        'modal_section_motion.csv：前20阶翼面截面平移和转角，MASS归一化特征向量幅值。\n'
        'independent_frequency_estimates.csv／frequency_scale_checks.csv：由本版实际质量分布及惯量更新的量级估算。\n'
        'mass_distribution.png／concept_model_*.png：质量点分布及承力结构。\n'
        'elastic_mode_*.png／modal_overview.png：前20阶及机身候选振型；标题标注显示倍数。\n'
        'body_bending_*.png：机身曲线总览和候选曲线；候选不自动等于已识别。\n'
        'mass_modal_report.md：中文方法、结果、解释和本次适用范围。\n'
        f'本次原生／数值／工程／机身状态：{summary["native_status"]}／{summary["numerical_status"]}／'
        f'{summary["engineering_status"]}／{summary["body_bending_status"]}。\n'
        f'GUI BDF：{root / "sol103/main_sol103.bdf"}\n'+
        (f'GUI OP2（本次数值检查通过）：{root / "sol103/main_sol103.op2"}\n' if summary['numerical_status']=='PASS' else
         '本次尚未发布通过数值检查的OP2，不能以文件存在判断成功。\n'), encoding='utf-8')
    (root/'任务说明.txt').write_text(
        f'最终父级任务：MA37_beam_plate_physical_mass_sol103；算例sol103；本次状态{summary["status"]}。\n'
        '报告results_analysis/mass_modal_report.md；原0.30 m承力网格，50阶MASS，MSC默认Lanczos容差；不扩阶。\n'
        '入口beam_plate_concept_sol103，分支physical_box_beam_lumped_mass；配置project_config_beam_plate_physical_mass_sol103.json。\n'
        f'结构继承：{summary["source_structure"]} → 本次几何、刚度、连接及已知材料质量；不复用其模态结果。\n'
        f'包络及闭合框几何依赖：{getattr(builder, "geometry_source", "本次尚未读取")} → 仅外形和截面轮廓，不继承该上游任务的质量或计算结果。\n'
        '来源的results_analysis/analysis_summary.json及构件数据 → 参数及部件归属；其上游外形和闭合框记录 → 仅质量包络几何。\n'
        '顺序：读取来源 → 90 t容积预算/机身质量转移 → 写卡回读/约束检查 → --run才执行SOL103 → 原生与机身形态检查。\n'
        '根目录structure.bdf为唯一结构；sol103为主输入、F06/F04/log/OP2；results_analysis为表、图、报告及摘要。\n'
        '自由—自由，无SPC、气动、外载或预应力；原生命令mapio=no/report/timing。\n'
        f'本次求解器调用{summary["solver_calls"]}，本目录原生复用{summary.get("reused_native", False)}。\n'
        '旧3.567t模型及其他历史目录本次未参与计算，保持原状；不切换静气弹或颤振采用关系。\n', encoding='utf-8')


def write_report(root, s, builder, modes, observations):
    lines = ['# 全机90 t集中质量模型与SOL103', '',
        f'本次状态：{s["status"]}；原生：{s["native_status"]}；数值：{s["numerical_status"]}；'
        f'工程形态：{s["engineering_status"]}；机身弯曲：{s["body_bending_status"]}。', '',
        '本版保持已通过3.567 t模型的薄板、前后箱梁、横向梁肋和分段机身梁刚度，采用90,000 kg全机概念总质量。'
        '原材料E=70 GPa、ν=0.33、ρ=2700 kg/m³，翼面薄板1.5 mm、贯通板4 mm；这些承力参数保持。'
        'X‑37B公开长度8.9 m、翼展4.5 m、高度2.9 m、发射总质量4990 kg；'
        '本机29.96395 m×15 m×4.715147 m的包络类比得到91.051 t，取90 t作为本轮初值。'
        '该值包含未分项的系统和使用质量，不能称为结构自重或实际飞行质量验证。'
        '[美国空军公开资料](https://www.dvidshub.net/news/232877/x-37b-orbital-test-vehicle-fact-sheet)。', '',
        '机身原有材料质量及完整惯量转为CONM2，梁以独立零密度材料保留刚度，并移除原机身截面转动惯量补充卡。'
        '翼面材料质量保留。缺失质量按机身分段容积及翼尾面板面积乘可用高度分配；'
        '固定翼、变形翼、尾翼、升降舵和副翼的可用高度分别为0.325、0.2333、0.1715、0.30和0.25 m。'
        '机身投影内范围优先归机身，贯通板不另计附加容积。统一等效体积密度仅定义质量，不产生实体板刚度。', '',
        '每个机身梁段、外露壳单元形成一个质量组，保留质心和完整惯量。质量节点通过局部RBE3连接，'
        '机身使用本梁段两端六自由度，翼面使用所属壳单元平移；只传递惯性，不改变原承力RBE2。'
        '参考图中的T形不作为T形截面或新增短弹性梁的依据。', '',
        '自由—自由SOL103提取50阶MASS模态，V1/V2空，SHFSCL=8 Hz，无SPC、气动、外载或预应力。'
        '刚体识别结合物理拟合、秩和频谱间隔；质量矩映射及写卡采用1e-8相对范数，原生核对采用1e-3。'
        '全部弹性阶ESE输出阈值为0并保留微小正负值，核对完整覆盖及总和λ/2。', '']
    if s.get('error'): lines += ['未解决问题：'+s['error'], '']
    if s.get('mass_properties'):
        m=s['mass_properties']; b=s['mass_budget']
        lines += [f'已知材料质量{b["source_material_mass_kg"]:.6f} kg；新增质量{b["added_mass_kg"]:.6f} kg；'
                  f'等效体积密度{b["equivalent_bulk_density_kg_m3"]:.6f} kg/m³。', '',
                  f'全机质量{m["mass_kg"]:.6f} kg；BASIC质心{m["cg_m"]} m；完整质心惯量矩阵{m["inertia_cg_kg_m2"]} kg·m²。', '',
                  '| 部位 | 已知材料/kg | 附加/kg | 总质量/kg |', '|---|---:|---:|---:|']
        lines += [f'|{r["component"]}|{r["known_material_mass_kg"]:.3f}|{r["added_mass_kg"]:.3f}|{r["total_mass_kg"]:.3f}|' for r in component_budget(builder)]
        lines += ['', '以上分解来自本机几何分配假设，不是X‑37B的实测部件比例，也不代表已知发动机、油箱或设备位置。', '',
                  '![集中质量分布](mass_distribution.png)', '', '![结构俯视](concept_model_planform.png)']
    if s.get('modal'):
        lines += ['', '| 原生质量矩核对 | 相对范数误差 | 状态 |', '|---|---:|---|']
        lines += [f'|{r["quantity"]}|{r["relative_difference"]:.6g}|{r["status"]}|' for r in s['modal']['mass_checks']]
        lines += ['', '刚体检查：'+str(s['modal']['modal_check'])+'。',
                  f'弹性应变能与λ/2最大相对误差：{s["modal_energy_max_relative_error"]:.6g}。']
        fits=[r['rigid_fit_residual'] for r in modes if r['classification']=='RIGID_BODY']
        lines += [f'六阶刚体最大物理拟合残差{max(fits):.6g}；原生近零特征值正负号均保留。']
        if s['modal']['native_warning_status'].startswith('4698_'):
            lines += ['本次USER WARNING 4698已结合六阶物理刚体、秩及频谱间隔复核；没有未解释的致命错误。']
    elastic=[r for r in modes if r['classification']=='ELASTIC']
    if elastic:
        lines += ['', f'读取{len(modes)}阶，弹性频带{elastic[0]["frequency_hz"]:.7g}～{elastic[-1]["frequency_hz"]:.7g} Hz。', '',
                  '| 弹性阶次 | 原生MODE | 频率/Hz | 形态解释 |', '|---|---:|---:|---|']
        lines += [f'|{r.get("elastic_order", i)}|{r["mode"]}|{r["frequency_hz"]:.7g}|{r.get("interpretation", "尚未形态复核")}|' for i,r in enumerate(elastic[:20],1)]
        lines += ['', '![前20阶](modal_overview.png)', '',
                  '机身曲线使用梁站平移和转角联合拟合六维刚体运动，再扣除该拟合运动；'
                  '候选按机身应变能排序用于检查，不自动等于机身主导弯曲。只有弯曲曲线、截面转角和能量共同支持时才确认。', '',
                  '![全部弹性阶机身观察](body_bending_overview.png)']
        reviewed=[r for r in elastic if r.get('body_bending_review') in ('BODY_DOMINATED_BENDING','COUPLED_BODY_BENDING')]
        for r in reviewed:
            lines += ['', f'MODE {r["mode"]}，{r["frequency_hz"]:.7g} Hz：{r.get("body_bending_description", r["interpretation"])}', '',
                      f'![机身曲线](body_bending_mode_{r["mode"]:02d}.png)']
        if s['body_bending_status']=='NOT_IDENTIFIED_WITHIN_50_MODES':
            peak=max(observations,key=lambda r:r['body_strain_energy_fraction'])
            lines += ['', f'本轮未确认机身主导弯曲或显著机身弯曲耦合模态。机身能量占比最大的是MODE {peak["mode"]}，'
                      f'为{peak["body_strain_energy_fraction"]:.3%}；该阶机身最大扣刚体侧向位移仅为全机峰值的'
                      f'{peak["lateral_bending_displacement_per_peak"]:.3%}。机身存在小幅伴随弯曲，但全机振型仍由翼尾和局部板运动主导。'
                      '机身候选图仅用于展示核查依据，不能作为已识别机身模态交付。']
    if s.get('frequency_estimates'):
        lines += ['', '| 独立估算类型 | 频率/Hz |', '|---|---:|']
        lines += [f'|{r["family"]}|{r["frequency_hz"]:.6g}|' for r in s['frequency_estimates']]
        lines += ['', '估算重新积分本版各质量点位置、固有转动惯量与试函数，并使用实际梁EI/GJ；'
                  '机身使用扣除刚体平移和转动的自由梁试函数，翼面使用悬臂弯曲及正弦扭转试函数。'
                  '板参考加入外露固定翼的附加面密度；这些是量级参考，不是按总质量平方根缩放旧频率或要求复现旧结果。']
    if s.get('frequency_scale_checks'):
        lines += ['', '| 类型 | MODE | 原生/独立估算 | 状态 |', '|---|---:|---:|---|']
        lines += [f'|{r["family"]}|{r["mode"]}|{r["native_to_estimate_ratio"]:.5g}|{r["status"]}|' for r in s['frequency_scale_checks']]
    if s['engineering_status']=='REVIEWED_90T_CONCEPT_MASS_ASSUMPTION':
        body_estimates=[r['frequency_hz'] for r in s['frequency_estimates'] if r['family'].startswith('body_')]
        lines += ['', '在本轮已确认的90 t质量分布假设下，未发现额外机构、断连或超过一个数量级而未解释的频率异常。'
                  '主翼弯曲及扭转、尾翼弯曲及扭转与独立估算处于同一数量级；该检查不是对实际飞行器质量分布的验证。', '',
                  'MODE 15、16等固定翼根部前缘局部模态由薄板应变能主导。当前1.5 mm薄板和按可用容积分配的附加质量组合，'
                  '使局部薄板模态在所提取低阶频带中占有较多阶次。这是后续设计需要处理的具体问题：当地非结构质量的实际安装支承尚未建立，'
                  '不能把当前均布质量假设视为设备安装设计，或仅凭求解正常判断薄板承载能力合理。', '',
                  f'本次50阶最高频率低于{min(body_estimates):.3f}～{max(body_estimates):.3f} Hz的机身独立估算，'
                  '因此提取范围不足以确认该类机身模态是合理解释之一。'
                  '该估算仍是简化参考；本轮没有扩大模态数量，也没有用未计算的机身模态替代专项未识别状态。']
    lines += ['', '所有振型和机身曲线为MASS归一化特征向量；三维振型最大显示平移0.45 m，显示倍数逐图标注，不是实际响应。'
              '50阶内未确认的机身弯曲按未识别报告，不扩阶、不调刚度或移动质量追逐频率。', '',
              '本轮仅评价已确认质量分布假设下的概念低阶动力学，没有开展SOL101、优化、飞行载荷、强度、屈曲或气动分析。', '',
              f'来源保护：{s.get("source_preservation_status", "NOT_RUN")}；本次原生复用：{s.get("reused_native", False)}。']
    (root/'results_analysis/mass_modal_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run_mass_concept(config, *, run_requested=False):
    opts=settings(config); root,source=opts['root'],opts['source']
    protected={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in source.rglob('*') if p.is_file()}
    directory=root/'sol103'; directory.mkdir(parents=True,exist_ok=True)
    analysis=root/'results_analysis'; analysis.mkdir(exist_ok=True)
    previous=[]
    if (analysis/'modal_frequencies.csv').is_file():
        with (analysis/'modal_frequencies.csv').open(encoding='utf-8-sig') as f: previous=list(csv.DictReader(f))
    s=dict(label='BEAM_PLATE_CONCEPT_SOL103',status='PREPARING', model_variant='physical_box_beam_lumped_mass', run_requested=run_requested,
        solver_calls=0,native_status='NOT_RUN',numerical_status='NOT_RUN',engineering_status='NOT_REVIEWED',
        body_bending_status='NOT_RUN',input_status='NOT_RUN',source_structure=str(source/'structure.bdf'),
        final_case='sol103',final_directory=str(directory),mass_case='90T_CONCEPT_AVAILABLE_VOLUME_BUDGET',
        normal_modes=50,normalization='MASS',mesh_convergence_status='NOT_RUN',modal_count_convergence_status='NOT_RUN',
        tolerance_convergence_status='NOT_RUN',mass_reference=opts['aircraft_mass'])
    builder=None; modes=[]; table=None; energy=[]; observations=[]; curves=[]
    try:
        print('Building 90t lumped mass budget on protected physical stiffness.',flush=True)
        builder=LumpedBuilder(source)
        if hasattr(builder,'geometry_source'):
            protected.update({p:(p.stat().st_size,p.stat().st_mtime_ns) for p in builder.geometry_source.rglob('*') if p.is_file()})
        builder.build_mass(opts['aircraft_mass']['total_mass_kg'])
        with preserve_identical_inputs([root/'structure.bdf',directory/'main_sol103.bdf']):
            builder.model.write_bdf(str(root/'structure.bdf'),size=16)
            write_case_control_deck(directory/'main_sol103.bdf',103,'MA37 90t concept mass free free',[],
                ['ECHO=NONE','RESVEC=NO','SUBCASE 1','METHOD=1','DISPLACEMENT(PLOT)=ALL','ESE(PLOT,THRESH=0.)=ALL'],
                ['PARAM,POST,-1','PARAM,GRDPNT,0','PARAM,COUPMASS,1','PARAM,XFLAG,16384',
                 'EIGRL,1,,,50,,,8.,MASS',"INCLUDE '../structure.bdf'"])
        reread=BDF(debug=False); reread.read_bdf(str(root/'structure.bdf'),punch=True,validate=False)
        builder.model=reread; s['precheck']=builder.precheck()
        s.update(input_status='PASS',mass_properties=total_mass(reread),mass_budget=builder.budget)
        s['frequency_estimates']=frequency_estimates(builder)
        if not run_requested:
            s['status']='PREPARED_NOT_RUN'
            return s
        inputs=[root/'structure.bdf',directory/'main_sol103.bdf']; reused=False
        if fresh_native(directory,103,inputs):
            try:
                modal,modes,table=read_modes(reread,directory,s['mass_properties']); validate_mode_table(modes,table)
                descriptions(builder,modes,material_vectors(builder,table)); energy=modal_energy(builder,directory,modes)
                reused=modal['status']=='PASS'
            except (ValueError,RuntimeError): pass
        s['reused_native']=reused
        if not reused:
            print('Running independent 90t SOL103, fixed 50 MASS modes.',flush=True); s['solver_calls']+=1
            result=run_nastran(directory,config,bdf_filename='main_sol103.bdf')
            require(result.returncode==0 and not result.has_fatal and not result.timed_out,'90t native SOL103 failed.')
            s['native_status']='NORMAL_END_PENDING_VALIDATION'
            require(fresh_native(directory,103,inputs),'90t outputs predate the current inputs.')
            modal,modes,table=read_modes(reread,directory,s['mass_properties']); validate_mode_table(modes,table)
            descriptions(builder,modes,material_vectors(builder,table)); energy=modal_energy(builder,directory,modes)
        s.update(native_status='PASS',numerical_status=modal['status'],modal=modal,
            modal_energy_max_relative_error=max(r['strain_energy_relative_error'] for r in modes if r['classification']=='ELASTIC'))
        reviewed=reuse_shape_review(modes,previous,reused)
        old={int(r['mode']):r for r in previous}
        if reused:
            for row in modes:
                prior=old.get(row['mode'],{})
                for key in ('reference_family','body_bending_review','body_bending_description'):
                    if prior.get(key) and float(prior['frequency_hz'])==row['frequency_hz']: row[key]=prior[key]
        observations,curves=body_observations(builder,modes,table)
        confirmed=[r['mode'] for r in modes if r.get('body_bending_review') in ('BODY_DOMINATED_BENDING','COUPLED_BODY_BENDING')]
        candidates=[r['mode'] for r in sorted(observations,key=lambda r:r['body_strain_energy_fraction'],reverse=True)[:4]]
        s['body_candidate_modes']=list(dict.fromkeys(confirmed+candidates))
        body_reviewed=all(r.get('body_bending_review') in ('BODY_DOMINATED_BENDING','COUPLED_BODY_BENDING','OTHER_MODE')
                          for r in modes if r['classification']=='ELASTIC')
        s['body_bending_status']=('IDENTIFIED_WITHIN_50_MODES' if confirmed and body_reviewed else
            'NOT_IDENTIFIED_WITHIN_50_MODES' if body_reviewed else 'SHAPE_REVIEW_PENDING')
        s['body_bending_check']=dict(reviewed_elastic_modes=len(observations) if body_reviewed else 0,
            confirmed_modes=confirmed, maximum_body_strain_energy_fraction=max(r['body_strain_energy_fraction'] for r in observations),
            highest_extracted_frequency_hz=max(r['frequency_hz'] for r in observations))
        s['frequency_scale_checks']=correlate_estimates(s['frequency_estimates'],modes)
        abnormal=any(r['status']!='PASS_ORDER_OF_MAGNITUDE' for r in s['frequency_scale_checks'])
        s['engineering_status']=('UNEXPLAINED_FREQUENCY_SCALE' if abnormal else
            'REVIEWED_90T_CONCEPT_MASS_ASSUMPTION' if reviewed and body_reviewed and s['frequency_scale_checks'] else 'SHAPE_REVIEW_PENDING')
        s['status']=('FAIL' if modal['status']!='PASS' or abnormal else 'PASS' if
            s['engineering_status']=='REVIEWED_90T_CONCEPT_MASS_ASSUMPTION' else 'NUMERICAL_PASS_ENGINEERING_REVIEW_PENDING')
    except Exception as exc:
        s.update(status='FAIL',error=str(exc)); print('90t concept: '+str(exc),flush=True)
        if s['native_status']=='NORMAL_END_PENDING_VALIDATION': s.update(native_status='NORMAL_END_WITH_FAILED_VALIDATION',numerical_status='FAIL')
        elif s['solver_calls'] and s['native_status']=='NOT_RUN': s['native_status']='FAIL'
    finally:
        s['source_preservation_status']='PASS' if all(p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==v for p,v in protected.items()) else 'FAIL'
        if s['source_preservation_status']!='PASS': s.update(status='FAIL',error='Protected physical source changed.')
        publish(root,s,builder,modes,table,energy,observations,curves)
    return s
