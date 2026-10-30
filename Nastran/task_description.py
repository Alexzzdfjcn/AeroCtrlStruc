"""Render the current run's folder guide without reading historical run states."""

from pathlib import Path


TASK_FILE = '任务说明.txt'
TASK_TITLES = {
    'shell_thickness_revision': '壳厚修订整机自由模态与30 km、Ma4、10°静气弹配平',
    'internal_plate_revision': '承力盒单层化及内部板减网格、整机模态与30 km、Ma4、10°配平',
    'sol101': '结构静力分析',
    'sol103': '结构模态分析',
    'sol144': '静气弹配平分析',
    'sol145': '颤振分析',
    'sol145_current_flutter': '当前原结构Ma=4固定密度线性颤振速度搜索',
    'sol103_then_sol144': '结构模态与静气弹配平分析',
    'sol103_then_sol145': '结构模态与颤振分析',
    'sol145_benchmark': '原生颤振基准核对',
    'sol145_soft_verification': '柔性结构颤振验证',
    'sol145_rigid_elastic_validation': '刚体与弹性颤振根诊断',
    'sol145_aero_mesh_convergence': '颤振气动网格比较',
    'sol145_flutter_speed': 'PK参数扫描与PKNL匹配路径颤振速度搜索',
    'sol145_flutter_sensitivity': '扭转刚度敏感性与颤振速度搜索',
    'structural_stiffness_verification': '截面重建与结构静力、模态及配平检查',
    'sol103_shell_wingbox': '无独立帽梁壳翼盒模态诊断',
    'sol144_shell_wingbox': '新壳翼盒模态读取与静气弹配平',
    'sol101_shell_wingbox_stiffness': '左右独立翼盒、全机装配与接口连接弯扭刚度诊断',
    'shell_wingbox_stiffness_sensitivity': '壳面局部修正、E/G刚度敏感性与气动扭转分析',
    'sol144_cbaero_hybrid': 'CBAERO基准压力与CAERO弹性反馈混合配平',
    'ase_elevator_coupling': '原生升降舵气动弹性耦合分析',
    'ase_elevator_actuator': '原生执行机构与气动弹性耦合分析',
    'ase_longitudinal_feedback': '原生纵向反馈与增益扫描',
    'ase_single_point_validation': '单状态ASE原生根分类与匹配检查',
    'ase_stability_evaluation': '单状态ASE稳定性指标读取评价',
    'ase_state_space': 'ASE状态空间建模与原生根核对',
    'ase_elastic_state_space': '弹性子系统状态空间建模',
    'ase_elastic_minimum_state': '弹性子系统Minimum-State分析',
    'ase_native_low_k_validation': '原生低约化频率气动力核对',
    'ase_rfa_validation': '气动力拟合与原生结果核对',
    'ase_rfa_refinement': '气动力频率加密分析',
    'ase_rfa_weighted_validation': '加权气动力拟合分析',
    'summarize_ma37_structure': '当前结构设置、材料与截面参数图册整理',
}
PARAMETERS = {
    'solution': '原生求解序列', 'box_count': '气动box数',
    'sol144_aestol': 'AESTOL', 'stiffness_ratio': 'E/E₀与G/G₀',
    'delta_deg': '舵偏/°', 'elevator_deg': '舵偏/°', 'gain': '控制增益',
    'scan_type': '扫描类型', 'speeds': '速度/(m/s)', 'epsilon': 'EPS',
    'normal_modes': '提取模态数', 'mach': 'Mach', 'alpha_deg': '攻角/°',
    'beta_deg': '侧滑角/°', 'q_pa': '动压/Pa', 'q_inf': '动压/Pa',
    'aepress_mach': 'Mach', 'trim_angle_of_attack_deg': '攻角/°',
    'rho_inf': '密度/(kg/m³)', 'v_inf': '速度/(m/s)',
    'density_kg_m3': '密度/(kg/m³)', 'dynamic_pressure_Pa': '动压/Pa',
    'angle_of_attack_deg': '攻角/°', 'sideslip_deg': '侧滑角/°',
    'speed_of_sound_m_s': '声速/(m/s)',
}


def _value(value):
    if isinstance(value, (list, tuple)):
        if len(value) > 6 and all(isinstance(v, (int, float)) for v in value):
            return f'{len(value)}项，范围{min(value):g}～{max(value):g}'
        return '、'.join(_value(v) for v in value)
    if isinstance(value, dict):
        return '；'.join(f'{k}={_value(v)}' for k, v in value.items())
    return str(value)


def _status(state, failed=False):
    code = str(state.get('status', 'NOT_RECORDED'))
    if state.get('reused_native') and code == 'PASS':
        return '复用已有原生结果，并完成本次读取检查（PASS）'
    labels = {'PASS': '本次计算／检查完成', 'SUMMARY_COMPLETE': '结果整理完成',
              'PREPARED_NOT_RUN': '输入准备完成，未求解', 'NOT_RUN': '未运行',
              'INPUT_PREPARED': '输入已准备，未单独确认计算完成状态',
              'RUNNING': '运行中', 'PREPARING': '准备中', 'GENERATING': '结果整理中',
              'EXPORTED': '原生数据导出完成', 'PREPARED': '输入已准备',
              'OUTSIDE_ELEVATOR_LIMIT': '所需升降舵超限',
              'NOT_RECORDED': '本次未单独记录完成状态'}
    if failed and code in ('RUNNING', 'PREPARING', 'INPUT_PREPARED'):
        return f'本次任务中止，未确认此算例完成（{code}）'
    if 'FAIL' in code:
        return f'失败或检查未通过（{code}）'
    return f'{labels.get(code, "本次记录状态")}（{code}）'


def _case_records(root, result, records):
    """Use only data returned by this invocation; never load old child summaries."""
    if isinstance(result, dict):
        if result.get('status')=='NOT_RUN' and result.get('historical_status'):
            return
        if result.get('directory'):
            path = Path(result['directory']).resolve()
            if path.is_relative_to(root):
                item = records.setdefault(path, {})
                item['state'] = result
                params = item.setdefault('parameters', {})
                params.update({PARAMETERS[k]: f'SOL {result[k]}' if k == 'solution' else result[k]
                               for k in PARAMETERS if k in result})
                params.update({PARAMETERS.get(k, k): v for k, v in result.get('spec', {}).items()
                               if k in PARAMETERS})
        for value in result.values():
            _case_records(root, value, records)
    elif isinstance(result, (list, tuple)):
        for value in result:
            _case_records(root, value, records)


def _references(root, options, summary, records):
    lines=[]
    def add(source, consumer, kind, purpose, status):
        lines.append(f'{source} → {consumer}；关系：{kind}；用途：{purpose}；本次状态：{status}')
    if summary.get('label') in ('SHELL_THICKNESS_REVISION', 'INTERNAL_PLATE_REVISION'):
        sources = summary.get('sources', {})
        plate = summary.get('label') == 'INTERNAL_PLATE_REVISION'
        for key, kind, purpose in (
                ('source_structure', '结构继承', '承力盒改中面板及六类内部板减网格；保护蒙皮、隔板和梁' if plate else '仅修订四类壳厚；保留材料、梁、连接和几何'),
                ('source_summary', '来源记录', '确认厚度修订结构及原生SOL103通过；来源配平诊断结果不复用' if plate else '确认修改前1g实际结构及数值完成状态；不复用其位移或压力'),
                ('role_records', '角色输入', '原构件角色'),
                ('section_records', '输入校核', '梁截面及偏置不变'),
                ('repaired_roles', '角色输入', '补充162条壳面修正记录'),
                ('aero_geometry', '气动输入', '实际7296气动box与SPLINE映射；本次重算气动力'),
                ('aero_controls', '操纵面输入', '仅继承AESURF及AESTAT定义，不继承原TRIM状态'),
                ('caero_bundle', '元数据输入', '仅提供与实际BDF核对后的部件命名和几何元数据')):
            if sources.get(key):
                add(sources[key], root, kind, purpose, '本次只读检查')
        for name, job in summary.get('jobs', {}).items():
            add(root/'structure.bdf', root/name, '本次结构输入',
                ('内部板修订自由模态' if name == 'sol103' else '内部板修订固定10°配平') if plate else
                ('新厚度自由模态' if name == 'sol103' else '新厚度固定10°配平'), _status(job))
            add(root/name/f'main_sol{job["solution"]}.op2', root/'results_analysis',
                '本次原生结果', '模态诊断' if name == 'sol103' else
                '最终采用的载荷与变形' if summary.get('adoption_status') == 'ADOPTED' else
                '候选配平诊断载荷与变形（未采用）', _status(job))
        add(root/'sol103', root/'mesh_7296', '前序门槛', '自由模态通过后才求解配平',
            _status(summary.get('jobs', {}).get('sol103', {})))
        if sources.get('historical_modal_directory'):
            add(sources['historical_modal_directory'], root, '历史来源说明',
                '厚度修订来源SOL103只读核查；内部板改动后重新计算' if plate else '修改前厚度的模态来源；新厚度SOL103重新计算', '本次未作为求解结果复用')
        return lines
    if summary.get('label') in ('CURRENT_MA4_FLUTTER', 'CURRENT_30KM_FLUTTER'):
        altitude = summary.get('label') == 'CURRENT_30KM_FLUTTER'
        sources = summary.get('sources', {})
        for key, kind, purpose in (
                ('source_structure', '结构继承', '原蒙皮、材料、质量及连接，不继承配平参考约束'),
                ('aero_geometry', '气动几何输入', '7296个CAERO1 box与SPLINE；重算非定常气动力'),
                ('modal_source_dir', '只读结果复用', '质量、自由模态与物理基底校核，不是OP2重启动'),
                ('source_summary', '来源记录', '确认当前采用任务及数值完成状态')):
            if key in sources:
                add(sources[key], root, kind, purpose, '本次已读取并检查')
        for name, job in summary.get('jobs', {}).items():
            add(root/'structure.bdf', root/name, '结构输入', '原结构自由飞行50阶模态', _status(job))
            add(root/'aero_flutter.bdf', root/name, '非定常气动输入',
                '30 km大气，成对Mach／速度的原生PK' if altitude else 'Ma=4、固定密度的原生PK', _status(job))
            add(root/name/'main_sol145.f06', root/'results_analysis',
                '最终结果' if name == summary.get('final_case') else '本次原生结果',
                'PK根及50维复模态坐标；不替换原1g任务', _status(job))
            add(root/name/'native_basis.op4', root/'results_analysis', '原生模态矩阵',
                '共同质量归一化基底与分支跟踪', _status(job))
            add(root/name/'main_sol145.op2', root/'results_analysis', '原生输出读取',
                'GRID物理复振型核对' if job.get('physical_vectors') else
                '输出完整性检查；本算例未请求GRID物理复振型', _status(job))
        return lines
    if summary.get('label') == 'CURRENT_SKIN_CONNECTION_STIFFNESS':
        sources = summary['sources']
        for case, job in summary.get('jobs', {}).items():
            add(sources['source_structure'], root/case, '结构继承',
                '当前1g实际材料结构；仅诊断副本调整指定RBE3支持子集', _status(job))
            add(root/case/'main_sol101.op2', root/'results_analysis', '本次原生结果',
                '同载荷挠度、扭转、应变能和传力对照', _status(job))
        for key in ('source_summary', 'role_records', 'section_records', 'repaired_roles'):
            add(sources[key], root, '只读输入依赖', key+'；不复用来源目录的其他计算结果', '本次已读取并核对')
        add(sources['adopted_flight_directory'], root/'results_analysis', '来源工况与采用关系',
            '原1g仍为最终采用任务；本次SOL101为诊断，不替换飞行模型', '原SOL144本次未重算')
        return lines
    if options.get('structure_source'):
        add(Path(options['structure_source']).resolve(),root/'structure.bdf','结构继承',
            '修正版E₀内部结构；0°FEM定义蒙皮',
            '读取既有结构，本次未重建' if summary.get('postprocess_only') else '配置的结构来源；实际完成状态见本次记录')
    if options.get('caero_bundle'):
        add(Path(options['caero_bundle']).resolve(),root,'气动几何输入','生成本次选择的CAERO网格','输入依赖，不代表复用原配平结果')
    if options.get('reference_baseline_dir'):
        baseline=Path(options['reference_baseline_dir']).resolve()
        add(baseline/'results_analysis/analysis_summary.json',root/'results_analysis','原参考基准对照',
            '原1g配平、载荷、质量及翼根相对变形；新参考下的导数与刚性数据库重算',
            summary.get('reference_status','本次尚未完成对照'))
        add(baseline/'mesh_7296/main_sol144.op2',root/'results_analysis','原参考位移对照',
            '只读原1g的7296原生位移；495组镜像机翼节点与同一机身参考比较',
            summary.get('reference_status','本次尚未完成对照'))
        add(root/'constraints.bdf',root/'mesh_7296','参考约束输入',
            '机身蒙皮面积加权平均参考；攻角、舵效、刚性数据库及柔性解共用',
            _status(summary.get('reference_constraints',{})))
    for record in summary.get('exports',[]):
        if record.get('source_directory'):
            add(record['source_directory'],record.get('fem',root/'cbaero_elev_0'),'压力来源',
                'CBTPS无裕量FEM／LOD及零攻角基准压力',
                '读取已有导出，本次未运行CBTPS' if summary.get('postprocess_only') or record.get('reused_native')
                else record.get('status','未记录'))
        if record.get('fem'):
            add(record['fem'],root/'structure.bdf','几何来源','0°FEM蒙皮与节点对应',
                '读取已有对应关系' if summary.get('postprocess_only') else '本次结构准备输入')
        if record.get('lod'):
            for count,case in summary.get('rigid_trim',{}).items():
                add(record['lod'],root/f'rigid_aero_{count}','基准压力输入',
                    '全表面零攻角基准净压力F₀，包含机身',_status(case))
    modal=summary.get('modal',{})
    if modal.get('source_directory'):
        add(modal['source_directory'],root/'sol103','模态结果复用',
            '自由模态及结构质量诊断；不把模态当作SOL144载荷',_status(modal))
    for key,prefix,purpose in (('alpha_effect','alpha','每rad攻角导数'),('control_effect','control','每rad舵效')):
        for count,info in summary.get(key,{}).items():
            consumer=root/f'{prefix}_{count}'
            for unit in info.get('units',[]):
                if unit.get('source_directory'):
                    add(unit['source_directory'],unit['directory'],'原生载荷复用',purpose,_status(unit))
            add(consumer,root/f'rigid_aero_{count}','算子输入',purpose,_status(info))
    cases=summary.get('cases',{})
    for name,case in (cases.items() if isinstance(cases,dict) else ()):
        count=case.get('box_count',case.get('control_box_count'))
        if count:
            database=root/f'rigid_aero_{count}/main_sol144.MASTER'
            add(database,root/name,'刚性数据库输入','全表面刚性算子及CAERO弹性反馈',_status(case))
        selected=name==summary.get('final_case')
        kind=('候选算例，本次未采用' if summary.get('adoption_status')=='NOT_ADOPTED' else '最终采用') if selected else '验证算例'
        add(root/name,root/'results_analysis',kind,
            '当前配平、载荷与变形汇总' if name==summary.get('final_case') else '仅用于显式请求的对照',_status(case))
    for consumer,item in records.items():
        for source in item.get('depends_on',()):
            add(source,consumer,'前序依赖',item.get('purpose','当前算例输入'),_status(item.get('state',{})))
        state=item.get('state',{})
        if state.get('source_directory') and not summary.get('label')=='CBAERO_HYBRID_TRIM':
            add(state['source_directory'],consumer,'结果复用',item.get('purpose','已有原生结果'),_status(state))
    return list(dict.fromkeys(lines))


def write_task_description(root, *, config=None, result=None, summary=None,
                           tasks=None, files=(), run_requested=None, entry=None):
    """Write one parent-level guide; callers decide when a new run is occurring."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    summary = summary or {}
    if run_requested is None:
        run_requested = summary.get('run_requested')
    records = {p: dict(item, parameters=dict(item.get('parameters', {})))
               for p, item in (tasks or {}).items()}
    _case_records(root, result, records)
    solution = entry or getattr(config, 'analysis_solution', '') or '模型准备与结果整理'
    title = TASK_TITLES.get(solution, solution)
    if summary.get('label') == 'CURRENT_SKIN_CONNECTION_STIFFNESS':
        title = '当前结构蒙皮连接同载荷SOL101刚度对照；不替换当前1g任务'
    options_name = 'structure_stiffness_verification' if solution == 'structural_stiffness_verification' else solution
    options = getattr(config, options_name, {})
    options = options if isinstance(options, dict) else {}
    if solution == 'sol145_current_flutter' and options.get('flight_path_mode') == 'constant_altitude':
        title = '最新结构30 km固定大气、成对Mach／速度的整机线性颤振搜索'
    lines = ['任务说明', f'运行目录：{root}', f'总体任务：{title}', f'使用入口：{solution}']
    config_path = getattr(config, 'config_path', None)
    if config_path:
        lines.append(f'配置文件：{config_path}')
        lines.append(f'运行命令：python main.py --config "{config_path}" --solution {solution}' +
                     (' --postprocess-only' if summary.get('postprocess_only') else ' --run' if run_requested else ''))
    elif solution == 'summarize_ma37_structure':
        lines.append('运行命令：python summarize_ma37_structure.py（只读整理，不调用求解器）')
    if run_requested is not None:
        lines.append('本次求解请求：' + ('带--run；实际完成情况见下列状态。' if run_requested else
                                      '未请求求解；仅准备输入或读取已有结果。'))
    lines.append('本次总体状态：' + _status(summary))
    reason = summary.get('error') or summary.get('failure_reason')
    if reason:
        lines.append('失败原因：' + str(reason))
    if summary.get('final_directory'):
        name=summary.get('final_case') or Path(summary['final_directory']).name
        case=summary.get('cases',{}).get(name,{})
        title='候选任务（本次未采用）' if summary.get('adoption_status')=='NOT_ADOPTED' else '最终采用任务'
        lines += ['', title, f'父级任务：{root}', f'最终算例：{name}',
                  f'结果目录：{summary["final_directory"]}',
                  '当前状态：'+_status(summary)+'；原生检查：'+_status(case)]
        for key,label in (('box_count','气动box数'),('sol144_aestol','AESTOL')):
            if key in case:lines.append(f'{label}：{case[key]}')
        lines.append(('状态摘要：' if solution == 'internal_plate_revision' else '综合报告：')+
            str(root/'results_analysis'/('cbaero_hybrid_trim_report.md' if solution=='sol144_cbaero_hybrid' else 'analysis_summary.json')))
        lines.append('本次网格验证：'+str(summary.get('mesh_status','未记录'))+'；容差复核：'+str(summary.get('tolerance_status','未记录')))
        if solution == 'shell_thickness_revision':
            lines += ['综合报告：'+str(root/'results_analysis/thickness_revision_report.md'),
                '气动box数：7296；AESTOL：1e-8；模态数量复核：NOT_RUN。',
                '新结构工况为30 km、Ma4、攻角10°；不增加1g条件。原1g及颤振属于修改前厚度版本。']
            for case_name, job in summary.get('jobs', {}).items():
                lines.append(f'{case_name}：原生结束状态={job.get("native_completion_status", "NOT_RUN")}；'
                    f'本次数值检查={job.get("status")}；仅重新读取={job.get("native_recheck_only", False)}。')
            lines.append('gui_geometry.bdf仅供GUI显示，不属于SOL101求解任务。')
        if solution == 'internal_plate_revision':
            lines += ['综合报告：'+str(root/'results_analysis/internal_plate_revision_report.md'),
                '气动box数：7296；AESTOL：1e-8；独立载荷ε验收上限：'+str(summary.get('load_epsilon_limit')),
                '30 km、Ma4、固定攻角10°，不增加1g；网格／容差／模态数量复核均NOT_RUN。',
                '13000012／13000022为4 mm单层中面板；六类内部腹板／翼肋减网格；蒙皮、13000024隔板及梁保持原状。',
                '原1g及既有颤振任务保持原采用关系；gui_geometry.bdf仅用于显示，不属于SOL101作业。']
            for case_name, job in summary.get('jobs', {}).items():
                lines.append(f'{case_name}：原生结束={job.get("native_completion_status", "NOT_RUN")}；数值检查={job.get("status")}。')
        if solution == 'sol145_current_flutter':
            altitude = summary.get('flight_path_mode') == 'constant_altitude'
            lines += [f'气动box数：7296；PK EPS：{summary.get("pk_epsilon")}；模态：6阶刚体＋44阶弹性。',
                '综合报告：'+str(root/'results_analysis/flutter_report.md'),
                ('固定30 km大气、密度0.01801 kg/m³、声速301.8057 m/s；Ma2～6，Mach=V/a。'
                 '模态数量复核：NOT_RUN。' if altitude else
                 '固定Ma=4、密度0.01801 kg/m³；速度为参数扫描速度。模态数量复核：NOT_RUN。'),
                ('边界搜索状态：' if altitude else '颤振判定：')+str(summary.get('flutter_status'))]
            if altitude:
                width = summary.get('scan_definition', {}).get('relative_velocity_bracket', .005)
                lines += [f'候选速度括区相对宽度目标：≤{100*width:g}%；PK EPS不随括区宽度调整。',
                    '经典弹性颤振：'+str(summary.get('elastic_flutter_status', 'NOT_RUN'))+
                    '；刚弹耦合颤振：'+str(summary.get('coupled_flutter_status', 'NOT_RUN'))]
                critical = summary.get('critical')
                if critical:
                    lines.append('物理分类：'+str(critical['physical_classification']))
                    if critical['physical_classification'] == 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE':
                        lines.append('本次选择为刚体主导振荡边界的估计工况，伴微弱弹性响应；不作为已确认的经典结构颤振速度。')
            if not summary.get('critical'):
                lines.append('本次final_case为Ma4参考算例，不代表临界速度或临界振型；不替换当前静气弹最终采用任务。'
                    if altitude else '本次final_case为搜索汇总末段，不代表临界速度或临界振型；不替换当前1g最终采用任务。')
        if summary.get('adoption_status')=='NOT_ADOPTED':
            lines.append('原有效基准仍保留：'+str(summary.get('reference_baseline_dir','见原任务说明')))
    references=_references(root,options,summary,records)
    if references:
        lines += ['', '任务引用与复用关系', *references,
                  '仅标明实际引用的数据；来源目录中的其他成果不因此视为本次复用。']
    if summary.get('historical_validation'):
        lines.append('历史验证资料：'+_value(summary['historical_validation']))
    condition = summary.get('flight_condition') or {}
    if not condition and isinstance(result, dict) and result.get('exports'):
        condition = result['exports'][0].get('condition', {})
    structural_only = solution in ('sol101', 'sol103', 'sol103_shell_wingbox', 'sol101_shell_wingbox_stiffness')
    if not condition and not structural_only:
        condition = {k: getattr(config, k) for k in ('aepress_mach', 'rho_inf', 'v_inf', 'q_inf',
            'trim_angle_of_attack_deg') if hasattr(config, k)}
    condition = {PARAMETERS.get(k, k): v for k, v in condition.items()
                 if k in PARAMETERS or k in ('altitude_m', 'temperature_k', 'p_inf_pa', 'velocity_m_s')}
    if condition:
        lines.append('必要工况：' + _value(condition))
    sources = {k: v for k, v in options.items() if
               k.endswith(('_source', '_dir', '_bundle')) or k == 'sources'}
    for k in ('source_structure', 'modal_source_dir', 'sources'):
        if summary.get(k):
            sources[k] = summary[k]
    if not sources:
        sources = {k: getattr(config, k) for k in ('input_mesh_path', 'input_format', 'aerodynamic_source')
                   if getattr(config, k, None)}
    if sources:
        lines.append('模型／载荷来源：' + _value(sources))
    if solution == 'sol144_cbaero_hybrid':
        control = options.get('control_effect_source', 'cbaero_secant')
        lines.append('舵效来源：' + ('CAERO/ZONA51线性舵效；CBAERO仅提供基准压力。' if control == 'caero'
                                   else '两组CBAERO载荷的差分舵效。'))
        if options.get('trim_mode')=='fixed_load_factor':
            lines.append(f'配平条件：固定BASIC向上载荷因子{options["target_upward_load_factor"]:g}，'
                         '自由求解攻角和升降舵；CAERO提供攻角导数，CBAERO基准攻角为0°。')
    if root in records:
        for key, label in (('parameters', '运行根目录算例参数'), ('inputs', '运行根目录输入'),
                           ('outputs', '运行根目录输出约定')):
            if records[root].get(key):
                lines.append(label + '：' + _value(records[root][key]))
    lines += ['', '运行流程', ('1. 读取既有输入、来源记录及原生结果，本次不生成输入。' if summary.get('postprocess_only')
                               else '1. 读取配置与模型／已有结果，准备本次需要的输入。'),
              '2. 按算例依赖顺序准备或运行；仅实际请求求解的任务调用相应求解器，纯读取评价不启动求解器。',
              '3. 提取原生数据并执行当前任务的必要检查，汇总表格、图和结论。', '', '子目录任务说明']
    active_files = [Path(p).resolve() for p in files]
    folders = {p.resolve() for p in root.iterdir() if p.is_dir() and not p.is_symlink()}
    folders.update(p for p in records if p != root and p.is_dir() and p.is_relative_to(root))
    failed = 'FAIL' in str(summary.get('status', ''))
    for folder in sorted(folders, key=lambda p: p.relative_to(root).as_posix()):
        relative = folder.relative_to(root).as_posix()
        item = records.get(folder, {})
        descendants = any(p != folder and p.is_relative_to(folder) for p in records)
        active = folder in records or descendants or any(p.is_relative_to(folder) for p in active_files)
        lines += ['', f'[{relative}/]']
        if folder == root/'results_analysis':
            lines += ['用途：本次综合结果表、图、报告和状态摘要。', '状态：' + _status(summary),
                      '阅读：先看综合报告及analysis_summary.json，逐文件内容见文件说明.txt。']
            continue
        if not active:
            lines += ['状态：本次未参与；保留的已有目录。', '用途：本次未登记其任务，不据旧文件推断用途或完成状态。']
            continue
        native = item.get('parameters', {}).get('原生求解序列')
        fallback = (f'{native}原生算例；具体任务见原生标题与输入。' if native else
                    '本次相关算例与结果集合；具体任务见其下已登记算例。')
        lines.append('用途：' + item.get('purpose', fallback))
        case_state = item.get('state', {})
        if run_requested is False and case_state.get('status') == 'INPUT_PREPARED':
            case_state = dict(case_state, status='PREPARED_NOT_RUN')
        lines.append('状态：' + _status(case_state, failed=failed))
        if item.get('parameters'):
            lines.append('主要参数：' + _value({PARAMETERS.get(k, k): v for k, v in item['parameters'].items()}))
        for key, label in (('inputs', '主要输入'), ('outputs', '输出约定'), ('depends_on', '前序依赖')):
            if item.get(key):
                lines.append(label + '：' + _value(item[key]))
        state = item.get('state', {})
        for key in ('source_directory', 'error', 'reason'):
            if state.get(key):
                lines.append({'source_directory': '复用来源', 'error': '原因', 'reason': '原因'}[key] + '：' + str(state[key]))
    lines += ['', '结果阅读指引', '父级results_analysis保存综合分析；各算例的原生输入输出留在对应目录。',
              '文件说明.txt解释具体结果文件及单位；本文件解释目录任务与运行关系。',
              '输出约定表示该任务的预期产物，不代表文件已生成或计算已通过。',
              '状态来自本次调用；已有目录和旧的F06/OP2文件不构成本次成功证据。']
    path = root/TASK_FILE
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path
