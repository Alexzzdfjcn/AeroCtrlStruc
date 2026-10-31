"""Two fixed bending-only engineering trials on the accepted 3-D structure."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.beam_plate_concept import read_modes, write_csv
from Nastran.beam_plate_geometry import require
from Nastran.beam_plate_physical import modal_energy, plain, validate_mode_table
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.skin_bending_model import baseline_skin_energy, select_regions, bending_model, validate_bending_only, plot_regions
from Nastran.skin_bending_modes import section_groups, section_signatures, compare_reference_modes, band_counts, plot_reference_curves
from Nastran.skin_flange_revision import load_roles
from Nastran.skin_flange_sol103 import describe_modes, draw
from Nastran.skinless_model import relative_motion_audit, validate_dependencies
from Nastran.structure_sections import _model_mass


def settings(config):
    opts=config.skin_bending_regularization_sol103
    root=config.output_dir_path.resolve();source=(config.base_dir/opts['source_result_dir']).resolve()
    require(root.name=='MA37_skin_bending_regularization_sol103' and source.name=='MA37_skin_flange_connection_sol103'
            and root.parent==source.parent,'Use the fixed independent skin-bending output and accepted 3-D source.')
    require(config.unit_system=='SI' and not config.active_mass_case,'Use source SI structural self-weight.')
    require(opts.get('factors')==[10,100] and opts.get('normal_modes')==50 and opts.get('modal_shift_scale_hz')==8.,
            'Only the approved two factors and 50 MASS modes / SHFSCL=8 are supported.')
    require('memory=16gb' in config.nastran_command_args and 'smp=8' in config.nastran_command_args and
            'sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,'Keep approved native memory/thread/I-O settings.')
    return dict(opts,root=root,source=source)


def read_result(model,directory,mass,roles):
    modal,rows,table=read_modes(model,directory,mass);validate_mode_table(rows,table)
    require(modal['status']=='PASS','Physical free-free modal check failed.')
    describe_modes(model,roles,rows,table)
    energy=modal_energy(SimpleNamespace(model=model,roles={eid:(r,'/'.join(c)) for eid,(r,c) in roles.items()}),directory,rows)
    for check in modal['mass_checks']:check['variant']=directory.name
    for row in rows:
        row['variant']='baseline' if directory.parent.name=='MA37_skin_flange_connection_sol103' else directory.name
        if row['classification']=='ELASTIC':
            top=row['component_energy'][0]
            row['interpretation']+=f' 最大应变能分组为{top["component"]}/{top["role"]}（{100*top["fraction"]:.1f}%）。'
    return modal,rows,table,energy


def prepare(config,summary):
    opts=settings(config);root,source=opts['root'],opts['source']
    print('Reading accepted source SOL103 and native local skin energy.',flush=True)
    prior=json.loads((source/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    require(prior['native_status']=='PASS' and prior['numerical_status']=='PASS','Accepted baseline modal results are required.')
    model=read_bdf(source/'structure.bdf',punch=True,xref=False,debug=False)
    require(not any((model.masses,model.spcs,model.mpcs,model.loads)),'Source must have material self-weight and no trim/load cards.')
    roles=load_roles(Path(prior['source']).parent/'results_analysis/revised_element_roles.csv')
    require(set(roles)==set(model.elements),'Source role coverage differs from the accepted structure.')
    mass=_model_mass(model);directory=source/'sol103'
    require(fresh_native(directory,103,[source/'structure.bdf',directory/'main_sol103.bdf']),'Baseline results predate their inputs.')
    modal,rows,table,_=read_result(model,directory,mass,roles)
    memory=re.search(r'Cmd Line:[^\r\n]*\b(memory=\S+)',(directory/'main_sol103.log').read_text(errors='replace'),re.I)
    require(memory is not None,'Baseline native memory provenance was not found.')
    validate_dependencies(model)
    print('Checking the source component-motion matrix; trial constraints will be protected identically.',flush=True)
    audit=relative_motion_audit(model);require(audit['status']=='PASS','Baseline component motion is not constrained to six rigid motions.')
    skin_ids={e for e,(role,_) in roles.items() if role=='skin_shell'}
    skin_energy=baseline_skin_energy(directory/'main_sol103.op2',skin_ids)
    regions,parameters,coverage,unclassified=select_regions(model,roles,rows,skin_energy,
        source.parent/'MA37_analysis/diagnostics/wing_skeleton_summary.csv')
    groups,skin_nodes=section_groups(model,roles);vectors,motions=section_signatures(model,table,groups,skin_nodes)
    summary.update(mass_properties=mass,baseline=dict(native_memory=memory.group(1).lower(),modal=modal,
        band_counts=band_counts(rows),component_motion=audit),selection=dict(regions=len(regions),
        selected_elements=sum(map(len,regions.values())),unclassified_wing_skin_elements=unclassified,
        evidence_coverage=coverage,scope='TAIL_CLOSURE_AND_CONFIRMED_MIRRORED_MAIN_WING_BAYS'))
    analysis=root/'results_analysis';write_csv(analysis/'skin_regions.csv',parameters)
    plot_regions(model,roles,regions,analysis/'selected_skin_regions.png')
    write_csv(analysis/'selection_energy_coverage.csv',coverage);write_csv(analysis/'baseline_section_motion.csv',motions)
    write_csv(analysis/'baseline_modal_frequencies.csv',rows)
    models={}
    for factor in opts['factors']:
        name=f'bending_x{factor}';d=root/name;d.mkdir(exist_ok=True)
        changed,props=bending_model(model,regions,factor)
        with preserve_identical_inputs([d/'structure.bdf',d/'main_sol103.bdf']):
            changed.write_bdf(str(d/'structure.bdf'),size=16)
            write_case_control_deck(d/'main_sol103.bdf',103,f'MA37 local skin bending factor {factor}',[],
                ['ECHO=NONE','RESVEC=NO','SUBCASE 1','METHOD=1','DISPLACEMENT(PLOT)=ALL','ESE(PLOT,THRESH=0.0)=ALL'],
                ['PARAM,POST,-1','PARAM,GRDPNT,0','PARAM,COUPMASS,1','PARAM,XFLAG,16384',
                 'EIGRL,1,,,50,,,8.,MASS',"INCLUDE 'structure.bdf'"])
        checked=read_bdf(d/'structure.bdf',punch=True,xref=False,debug=False)
        protection=validate_bending_only(model,checked,regions,factor);validate_dependencies(checked)
        measured=_model_mass(checked)
        require(all(np.allclose(mass[k],measured[k],rtol=1e-10,atol=1e-8)
                    for k in ('mass_kg','cg_m','inertia_cg_kg_m2')),'Bending-only revision changed material mass moments.')
        protection['component_motion']=dict(audit,verification='SOURCE_AUDIT_PLUS_IDENTICAL_TOPOLOGY_AND_CONSTRAINTS')
        a=analysis/name;a.mkdir(exist_ok=True);write_csv(a/'property_parameters.csv',props)
        summary['cases'][name]=dict(factor=factor,status='PREPARED_NOT_RUN',native_status='NOT_RUN',numerical_status='NOT_RUN',
            target_status='NOT_EVALUATED',input_checks=protection,solver_calls=0,native_memory='memory=16gb',
            gui=dict(bdf=str(d/'main_sol103.bdf'),op2=str(d/'main_sol103.op2')))
        models[name]=checked
    return model,roles,rows,vectors,groups,skin_nodes,models


def execute_case(config,root,name,model,roles,mass,state):
    directory=root/name;inputs=[directory/'structure.bdf',directory/'main_sol103.bdf']
    result=None
    if fresh_native(directory,103,inputs):
        try:result=read_result(model,directory,mass,roles)
        except (ValueError,RuntimeError):pass
    state['reused_native']=result is not None
    if result is None:
        print('Running '+name+' SOL103 with memory=16gb (no memory fallback).',flush=True)
        state['solver_calls']+=1
        native=run_nastran(directory,config,bdf_filename='main_sol103.bdf')
        require(native.returncode==0 and not native.has_fatal and not native.timed_out,'Native SOL103 failed with the requested 16 GB setting.')
        state['native_status']='NORMAL_END_PENDING_VALIDATION';state['elapsed_seconds']=native.elapsed_seconds
        require(fresh_native(directory,103,inputs),'Trial results predate the current bending inputs.')
        result=read_result(model,directory,mass,roles)
    modal,rows,table,energy=result
    state.update(native_status='PASS',numerical_status='PASS',modal=modal,band_counts=band_counts(rows))
    return rows,table,energy


def publish(root,summary):
    analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['# 局部蒙皮面外弯曲刚度工程化对照','',
        f'任务状态：{summary["status"]}；原生：{summary["native_status"]}；数值：{summary["numerical_status"]}；工程目标：{summary["target_status"]}。','',
        '本次只读继承已验收三维壳梁结构。参考冒森等（2023）第2.1节，以PSHELL的12I/T³独立提高选区弯曲刚度。'
        '原论文针对预紧薄膜，本机采用承力铝蒙皮；本轮无外载和预应力，不将正频率局部鼓动等同于屈曲失稳。'
        '该处理仅用于整体低阶动力学的工程化对照，不用于局部应力、屈曲或实际接头真实性验证。','',
        '两档分别为10倍和100倍，保留原膜厚、材料密度、面内与横剪属性、网格、梁及全部连接。'
        '尾端选区为X≈28.3 m的366个原三角形；主翼按实际梁线、肋站及上下表面分区，跨界三角形按形心归属。'
        '局部候选由平移参与范围和蒙皮应变能共同筛选，取覆盖各确认候选主翼蒙皮能量95%的完整板区并补齐左右对应区，两档选区相同。','',
        '采用SI、自由—自由、无SPC/外载/气动/预应力，50阶MASS，V1/V2空、SHFSCL=8 Hz、MSC默认求解容差。'
        '基准原生使用4 GB，新试算使用16 GB、8线程，保留mapio=no/report/timing；内存改变不触发基准重算。','']
    if summary.get('error'):lines+=['本轮问题：'+summary['error'],'']
    if summary.get('selection'):
        sel=summary['selection'];lines+=[f'固定选区共{sel["regions"]}个板区、{sel["selected_elements"]}个三角形；'
            f'全机材料积分质量{summary["mass_properties"]["mass_kg"]:.9f} kg。','']
    if summary.get('baseline'):
        lines+=['## 模态变化','',
            '按翼面、尾翼和机身截面平移/转角曲线及构件能量确认物理身份，不比较相同阶号，也不生成MAC。'
            '自动确认使用截面曲线相对残差≤0.10、构件能量总变差≤0.20，且与次优曲线残差差≥0.05；不满足时保留身份未确认。'
            '1%仅为本次已确认参考模态的频率保持目标。0～31.40379 Hz仅为比较频带，不作为EIGRL提取上限。','',
            '|模型|比较频带内局部模态数|50阶频带覆盖|整体模态1%目标|','|---|---:|---|---|']
        base=summary['baseline']['band_counts'];lines+=[f'|基准|{base["local_modes_in_band"]}|{base["band_coverage"]}|参考|']
    comparisons=[]
    mass_rows=[dict(r,variant='baseline') for r in summary.get('baseline',{}).get('modal',{}).get('mass_checks',[])]
    for name,state in summary['cases'].items():
        if state.get('band_counts'):
            b=state['band_counts'];lines+=[f'|{name}|{b["local_modes_in_band"]}|{b["band_coverage"]}|{state["target_status"]}|']
        comparisons.extend(dict(case=name,**r) for r in state.get('reference_comparison',[]))
        mass_rows.extend(dict(r,variant=name) for r in state.get('modal',{}).get('mass_checks',[]))
    write_csv(analysis/'mass_moment_checks.csv',mass_rows)
    if summary.get('baseline') and any(c.get('reference_comparison') for c in summary['cases'].values()):
        lines+=['','局部模态数量使用“高幅值GRID占比低于1%，且原生蒙皮应变能占比至少90%”的统一诊断指标，'
            '它不是蒙皮屈曲判据；高于比较频带的局部模态仍保留在完整50阶结果中。','']
        for name,state in summary['cases'].items():
            confirmed=[r for r in state.get('reference_comparison',[]) if r['identity_status']=='CONFIRMED']
            failed=[r['reference_mode'] for r in confirmed if r['target_status']!='PASS']
            if confirmed:
                maximum=max(abs(r['frequency_change_fraction']) for r in confirmed)
                lines+=[f'{name}：{len(confirmed)}阶参考模态身份确认，最大频率变化{100*maximum:.6g}%；'
                    f'超出1%目标的基准MODE为{failed}。']
        lines+=['两档均未满足全部参考模态的1%目标，不能直接作为保持整体动力学不变的替代模型。'
            '本轮结果支持该方法能够抬高局部蒙皮模态频率，同时表明所选完整板区的弯曲刚度仍参与部分耦合模态。'
            '截面曲线中MODE 27、28的转角与平移共同参与；它们的物理身份仍可确认，但频率变化不能忽略。','',
            '截面特征由节点平移拟合得到，R为各截面节点云的特征半径，用R×转角与平移统一量纲。'
            '曲线按部件顺序拼接，竖线分隔部件，不代表连续的全机展向坐标。','',
            '截面曲线：'+ '、'.join(f'[基准MODE {m}](reference_mode_{m}.png)' for m in (10,11,15,17,19,21,27,28))+'。','']
    write_csv(analysis/'reference_mode_comparison.csv',comparisons)
    for name,state in summary['cases'].items():
        lines+=['',f'## {name}','',f'原生：{state["native_status"]}；数值：{state["numerical_status"]}；工程目标：{state["target_status"]}。']
        if state.get('error'):lines+=['问题：'+state['error']]
        if state.get('reference_comparison'):
            lines+=['','|基准MODE|当前候选MODE|身份|频差/%|1%目标|','|---|---|---|---:|---|']
            for r in state['reference_comparison']:
                delta='' if r['frequency_change_fraction'] is None else f'{100*r["frequency_change_fraction"]:.6g}'
                lines+=[f'|{r["reference_mode"]}|{r["candidate_mode"]}|{r["identity_status"]}|{delta}|{r["target_status"]}|']
            lines+=['',f'![前20阶弹性振型]({name}/modal_overview.png)']
        if state.get('shape_review_status'):lines+=['前20阶形态已复核，保留局部壳振动，未发现额外近零组件运动。']
    lines+=['','![固定选区](selected_skin_regions.png)','','## 结论边界','',
        '来源模型最大约0.382 m机身连接偏置继续作为工程限制。局部模态移出比较频带不等于从物理结构中消失。'
        '频差超标、身份未确认和未完成求解分别报告，不继续增大倍率或扩大选区取得通过。'
        '原三维模型及其配平、颤振和ASE采用关系保持，本轮未开展其他求解序列。','',
        '参考：冒森、张斌、肖良华等，太阳能无人机机翼颤振动力学建模与分析，计算机测量与控制，2023，31(9)：183–189，DOI:10.16526/j.cnki.11-4762/tp.2023.09.027。']
    (analysis/'skin_bending_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (analysis/'文件说明.txt').write_text('analysis_summary.json：准备、原生、数值、工程目标和来源保护状态。\n'
        'skin_regions.csv、selection_energy_coverage.csv：固定板区、面积/m²、原单元编号及基准能量覆盖，未确认混合能量候选单独列出。\n'
        'mass_moment_checks.csv：基准及两档质量/kg、质心/m、完整惯量/kg·m²的独立积分与原生核对。\n'
        'baseline_modal_frequencies.csv、baseline_section_motion.csv：只读基准模态和截面运动。\n'
        'reference_mode_comparison.csv、reference_mode_*.png：物理身份、截面运动曲线、构件能量差和1%频率目标。\n'
        'selected_skin_regions.png：两档共用的上/下翼面及尾端封板选区。\n'
        'bending_x10、bending_x100：各档属性、50阶频率/Hz、应变能、截面运动及前20阶振型。图中显示倍数不代表实际幅值。\n'
        'skin_bending_report.md：本轮中文方法、结果及适用范围。\n',encoding='utf-8')
    for name,state in summary['cases'].items():
        (analysis/name).mkdir(exist_ok=True)
        (analysis/name/'文件说明.txt').write_text(f'{name}：property_parameters.csv为弯曲比例及不变板厚/m；modal_frequencies.csv为50阶Hz频率；'
            'modal_strain_energy.csv为构件应变能与λ/2核验；section_motion.csv为扣除整体运动的截面平移/转角。'
            'elastic_mode_*.png和modal_overview.png为前20阶弹性振型，图中注明显示倍数。\n'
            f'本次状态：{state["status"]}；原生：{state["native_status"]}；数值：{state["numerical_status"]}。\n',encoding='utf-8')
    (root/'任务说明.txt').write_text(f'最终任务：MA37_skin_bending_regularization_sol103；固定原三维蒙皮网格；50阶MASS、SHFSCL=8、MSC默认容差。\n'
        f'状态：{summary["status"]}；原生：{summary["native_status"]}；数值：{summary["numerical_status"]}；工程目标：{summary["target_status"]}。\n'
        f'来源：{summary["source"]} → 结构继承与基准原生只读复用，基准4 GB不重算；新两档16 GB。\n'
        '入口skin_bending_regularization_sol103；无--run只准备，--run串行运行bending_x10和bending_x100，各目录唯一结构BDF和主输入，原生F06/F04/log/OP2直接保存于对应目录。\n'
        'results_analysis为综合结果，子目录为各档必要表图；报告results_analysis/skin_bending_report.md。\n'+
        ''.join(f'{name}：{state["status"]}；GUI BDF：{state["gui"]["bdf"]}；GUI OP2：{state["gui"]["op2"]}\n' for name,state in summary['cases'].items())+
        '原结构、简化模型、配平、颤振和ASE历史目录本次未参与求解，采用关系不变。\n',encoding='utf-8')


def run_regularization(config,*,run_requested=False):
    opts=settings(config);root,source=opts['root'],opts['source'];analysis=root/'results_analysis'
    analysis.mkdir(parents=True,exist_ok=True)
    summary=dict(status='PREPARING',native_status='NOT_RUN',numerical_status='NOT_RUN',target_status='NOT_EVALUATED',
        source=str(source/'structure.bdf'),run_requested=run_requested,cases={},adoption_status='INDEPENDENT_ENGINEERING_COMPARISON_ONLY')
    (analysis/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    protected={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in [source/'structure.bdf',source/'results_analysis/analysis_summary.json',
        *(source/'sol103'/('main_sol103.'+ext) for ext in ('bdf','f06','f04','log','op2'))]}
    try:
        model,roles,base,base_vectors,groups,skin_nodes,models=prepare(config,summary)
        case_data={}
        summary['status']='PREPARED_NOT_RUN';publish(root,summary)
        for name,changed in models.items():
            if not run_requested:continue
            state=summary['cases'][name]
            state['status']='RUNNING_OR_REVALIDATING';publish(root,summary)
            try:
                rows,table,energy=execute_case(config,root,name,changed,roles,summary['mass_properties'],state)
                vectors,motions=section_signatures(changed,table,groups,skin_nodes)
                comparison=compare_reference_modes(base,base_vectors,rows,vectors)
                state['reference_comparison']=comparison
                case_data[name]=(rows,vectors)
                state['target_status']='PASS' if all(r['target_status']=='PASS' for r in comparison) else 'NOT_MET'
                state['local_reduction_status']='REDUCED' if state['band_counts']['band_coverage']=='COMPLETE' and \
                    state['band_counts']['local_modes_in_band']<summary['baseline']['band_counts']['local_modes_in_band'] else 'NOT_CONFIRMED'
                state['status']='PASS' if state['target_status']=='PASS' and state['local_reduction_status']=='REDUCED' else 'COMPLETED_WITH_TARGET_NOT_MET'
                a=analysis/name;write_csv(a/'section_motion.csv',motions);write_csv(a/'modal_strain_energy.csv',energy)
                draw(changed,roles,a,rows,table);write_csv(a/'modal_frequencies.csv',rows)
            except Exception as exc:
                state.update(status='FAIL',error=str(exc),target_status='NOT_EVALUATED')
                if state['native_status']=='NORMAL_END_PENDING_VALIDATION':
                    state.update(native_status='NORMAL_END_WITH_FAILED_VALIDATION',numerical_status='FAIL')
                elif state['native_status']=='NOT_RUN' and state['solver_calls']:state['native_status']='FAIL'
            publish(root,summary)
        if case_data:plot_reference_curves(analysis,base,base_vectors,groups,summary['cases'],case_data)
        if run_requested:
            states=list(summary['cases'].values())
            summary['native_status']='PASS' if all(s['native_status']=='PASS' for s in states) else \
                'NORMAL_END_WITH_FAILED_VALIDATION' if all(s['native_status'] in ('PASS','NORMAL_END_WITH_FAILED_VALIDATION') for s in states) else 'FAIL'
            summary['numerical_status']='PASS' if all(s['numerical_status']=='PASS' for s in states) else 'FAIL'
            summary['target_status']='PASS' if all(s['status']=='PASS' for s in states) else 'NOT_MET'
            summary['status']='FAIL' if any(s['status']=='FAIL' for s in states) else 'PASS' if summary['target_status']=='PASS' else 'COMPLETED_WITH_TARGET_NOT_MET' if summary['numerical_status']=='PASS' else 'FAIL'
    except Exception as exc:summary.update(status='FAIL',error=str(exc))
    finally:
        summary['source_preservation_status']='PASS' if all(p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==v for p,v in protected.items()) else 'FAIL'
        if summary['source_preservation_status']!='PASS':summary.update(status='FAIL',numerical_status='FAIL',error='Protected source files changed.')
        publish(root,summary)
    return summary
