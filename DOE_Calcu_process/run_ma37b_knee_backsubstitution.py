#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""NSGA2 Knee 独立回代：几何/质量、CBAERO、Fluent 包及 MATLAB 评价。"""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
VALIDATION = DATA / 'MA37B_Base_Knee_Validation'
FLUENT = DATA / 'MA37B_Base_Knee_Fluent_5Mach_5states'
OUTPUT = PROJECT / 'output/MA37B_Base_knee_backsubstitution'
SOURCE = DATA / 'MA37B_DOE_Base_New'
SCULPTOR = DATA / 'sculptor/MA37B_Base_New'
PARAMETERS = (-521.6359493701269, 16.90827800412832, -321.7924703273953)
XNS = (7.350, 7.8816379661041145)
NAME = 'MA37B_Base_Knee'
GEOMETRY_ID = 61
FLIGHTS = ((.6, 5., 1.), (1.4, 13., 1.), (4., 29., 1.), (8., 44., .89), (12., 52., .75))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def check_candidate():
    from scipy.io import loadmat
    import numpy as np
    path = PROJECT / 'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/best_designs.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if 'Knee' in r['case_id']]
    if len(rows) != 1:
        raise ValueError('CSV 中 Knee 候选不唯一')
    actual = [float(rows[0][k]) for k in ('Lhead_mm', 'Hbody_mm', 'Wbody_mm', 'x_ns_m')]
    mat_path=path.with_name('kriging_4d_opt_results.mat')
    mat=loadmat(mat_path,simplify_cells=True,variable_names=['models','representatives'])
    # MATLAB string objects are opaque to SciPy; match the unique numeric design.
    reps=[r for r in mat['representatives'] if np.asarray(r['x']).size==4 and
          np.allclose(np.asarray(r['x'],dtype=float).reshape(-1),actual,rtol=0,atol=1e-10)]
    if len(reps)!=1 or len(mat['models'])!=87:
        raise ValueError('MAT 中 Knee 候选不唯一或模型数不是87')
    expected=np.asarray(reps[0]['x'],dtype=float).reshape(-1).tolist()
    if len(expected)!=4 or not all(math.isfinite(v) for v in expected) or any(abs(a-b)>1e-10 for a,b in zip(actual,expected)):
        raise ValueError('CSV 参数或 MAT 模型数不匹配')
    positions=list(XNS)
    if all(abs(expected[3]-value)>1e-4 for value in positions):positions.append(expected[3])
    return dict(name='NSGA2_Knee_native_geometry',parameters_mm=list(PARAMETERS),x_ns_m=positions,
                optimized_x=expected,geometry_delta_mm=[expected[i]-PARAMETERS[i] for i in range(3)],
                models=87,csv=str(path),mat=str(mat_path))


def shape(variant='Zero'):
    de, da = {'Zero':(0.,0.), 'De_m15':(-15.,0.), 'De_p15':(15.,0.), 'Da_p10':(0.,10.)}[variant]
    import ma37b_base_workflow as base
    name = NAME if variant == 'Zero' else NAME+'_'+variant
    folder = VALIDATION / variant
    row = dict(zip(base.BODY_COLUMNS, PARAMETERS))
    return dict(id=GEOMETRY_ID, name=name, base_name=NAME, folder=folder, parameters=PARAMETERS,
                key=base.parameter_key(PARAMETERS), msh=folder/(name+'.msh'), cas=folder/(name+'.cas'),
                values=base.group_values({},row,base.source_groups(SCULPTOR),de,da), delta_e=de, delta_a=da)


def prepare_geometry(variants):
    import ma37b_base_workflow as base
    for variant in variants:
        s=shape(variant); log=s['cas'].with_suffix('.log')
        if log.exists() and not s['cas'].exists() and 'License Error:' in log.read_text(errors='replace'):
            failure=log.with_name(s['name']+'.license_failure.log')
            if not failure.exists():log.replace(failure)
            elif failure.read_bytes()==log.read_bytes():log.unlink()
            else:raise FileExistsError('许可证失败记录不同，保留现场：'+str(log))
    cfg=dict(root=str(VALIDATION),source=str(SCULPTOR),setup=source_config()['setup'])
    base.prepare_geometry(cfg,[shape(v) for v in variants],600)


def source_config():
    return read_json(SOURCE/'workflow_config.json')


def mass_properties():
    return read_json(VALIDATION/'Zero/structure/results_analysis/mass_properties.json')


def verify_structure_identity(source,target):
    import numpy as np
    from pyNastran.bdf.bdf import read_bdf
    a=read_bdf(str(source),xref=False,debug=False); b=read_bdf(str(target),xref=False,debug=False)
    counts={}
    for name in ('nodes','elements','properties','materials','rigid_elements','coords'):
        left=getattr(a,name);right=getattr(b,name)
        if set(left)!=set(right):raise ValueError('结构身份改变：'+name)
        counts[name]=len(left)
        for key,card in left.items():
            other=right[key]
            if card.type!=other.type:raise ValueError('卡片类型改变：'+name)
            if name=='nodes':continue
            if name=='elements':
                if card.node_ids!=other.node_ids or card.pid!=other.pid:raise ValueError('单元拓扑或属性改变')
                continue
            first=card.raw_fields();second=other.raw_fields()
            if len(first)!=len(second):raise ValueError('卡片字段数改变：'+name)
            for x,y in zip(first,second):
                if isinstance(x,(float,np.floating)) and isinstance(y,(float,np.floating)):
                    same=math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-15)
                else:same=x==y
                if not same:raise ValueError('材料/属性/连接/坐标字段改变：'+name)
    if set(a.mpcs)!=set(b.mpcs):raise ValueError('MPC身份改变')
    for sid,cards in a.mpcs.items():
        if [c.raw_fields() for c in cards]!=[c.raw_fields() for c in b.mpcs[sid]]:raise ValueError('MPC连接改变')
    return dict(status='PASS',counts=counts,material_property_connection_fields='UNCHANGED')


def make_cases(trimmed=False):
    from itertools import product
    from generate_max37b_conditions import read_flight_points, geometry_reference
    cfg = source_config()
    mass = mass_properties()
    refs = geometry_reference(shape()['msh'])
    trims = {p['mach']:p for p in read_json(VALIDATION/'results_analysis/alpha_reference.json')} if trimmed else {}
    points = read_flight_points(cfg['flight_points'])
    if [(p['mach'],p['height'],p.get('load_factor',1.)) for p in points] != list(FLIGHTS):
        raise ValueError('源飞行点与五组指定 Ma/H/n_z 不同')
    cases=[]
    for p in points:
        alphas = [trims[p['mach']]['alpha_deg']] if trimmed else p['alphas']
        betas = [0.] if trimmed else p['betas']
        for alpha,beta in product(alphas,betas):
            cases.append(dict(case_id=str(len(cases)),height_km=p['height'],mach=p['mach'],
                rho=p['rho'],sound_speed=p['sound'],q_kpa=p['q_kpa'],q_bar=p['q_kpa']/100.,
                mass_kg=mass['mass_kg'],cg_m=mass['cg_m'],load_factor=p.get('load_factor',1.),
                sref=refs[0],cref=refs[1],bref=refs[2],alpha_deg=alpha,beta_deg=beta))
    return cases


def prepare_projects(variants, trimmed=False):
    import batch_max37b_cbaero as batch
    from prepare_max37b_cbaero import plan_projects, write_project
    cfg=source_config()
    cases=make_cases(trimmed)
    for variant in variants:
        s=shape(variant)
        for ma,_,_ in FLIGHTS:
            group=[p for p in cases if p['mach']==ma]
            plans=plan_projects([s],{s['name']:group},cfg['templates_by_mach'][str(ma)])
            for plan in plans:
                write_project(plan)
                refs,axes=batch.read_control(plan['input'])
                batch.prepare_text(dict(input=plan['input'],mesh=plan['mesh'],references=refs,axes=axes),batch.load_template(cfg['setup']))


def run_cbaero(root, run):
    import batch_max37b_cbaero as batch
    args=['--root',str(root),'--solver-mode','auto','--resume', '--run' if run else '--prepare-only']
    if batch.main(args):
        raise RuntimeError('CBAERO 未通过：'+str(root))


def extract_variant(variant, cases):
    from extract_cbaero_coefficients import load_completion_records, extract_project, COEFFICIENTS
    from prepare_max37b_cbaero import project_tag
    s=shape(variant)
    records=load_completion_records(s['folder'])
    rows=[]
    for ma,height,_ in FLIGHTS:
        group=[p for p in cases if p['mach']==ma]
        tag=project_tag(height,ma)
        path=s['folder']/'CBAERO'/tag/(s['name']+'_'+tag+'.cbaero')
        values=extract_project(path,s,group,records.get(path.relative_to(s['folder']).as_posix()))
        for case in group:
            rows.append(dict(case,**dict(zip(COEFFICIENTS,values[int(case['case_id'])]))))
    return rows


def zero(run):
    check_candidate()
    import ma37b_base_workflow as base
    import batch_max37b_cbaero as batch
    from ma37b_body_structure import mapped_mass
    from extract_cbaero_coefficients import calculate_alpha_trim, COEFFICIENTS
    VALIDATION.mkdir(parents=True,exist_ok=True)
    prepare_geometry(['Zero'])
    summary_path=VALIDATION/'Zero/structure/results_analysis/mass_properties.json'
    if not summary_path.exists():
        mass=mapped_mass(shape(),source_config())
        mass.update(design_parameters_mm=list(PARAMETERS),nastran_calls=0)
        write_json(summary_path,mass)
    else:
        mass=mass_properties()
        if mass.get('design_parameters_mm')!=list(PARAMETERS) or mass['native_surface_mapping_max_error_m']>=1e-6:
            raise ValueError('已有质量摘要与 Knee 不一致')
    if mass['native_surface_mapping_max_error_m']>=1e-6:raise ValueError('表面映射误差未严格小于1e-6 m')
    identity=verify_structure_identity(SOURCE/'MA37B_DOE_Base_New_0/structure/structure.bdf',shape()['folder']/'structure/structure.bdf')
    mass['identity_readback']=identity
    write_json(summary_path,mass)
    if batch.mesh_signature(shape()['msh']) != batch.mesh_signature(SOURCE/'MA37B_DOE_Base_New_0/MA37B_DOE_Base_New_0.msh'):
        raise ValueError('Knee 与 0号拓扑不一致')
    prepare_projects(['Zero'])
    run_cbaero(shape()['folder'],run)
    if not run:
        return
    cases=make_cases()
    rows=extract_variant('Zero',cases)
    points=[]
    for ma,_,_ in FLIGHTS:
        group=[c for c in cases if c['mach']==ma]
        values={int(r['case_id']):tuple(r[c] for c in COEFFICIENTS) for r in rows if r['mach']==ma}
        alpha,note=calculate_alpha_trim(group,values,mass['mass_kg'],group[0]['load_factor'])
        if alpha is None:
            raise ValueError(note)
        points.append(dict(group[0],alpha_deg=alpha,note=note))
    write_json(VALIDATION/'results_analysis/alpha_reference.json',points)
    write_json(VALIDATION/'results_analysis/zero_native_rows.json',rows)
    print('[完成] 5个零舵偏项目/93工况及五组精确 alpha_ref',flush=True)


def delta_geometry():
    prepare_geometry(('De_m15','De_p15','Da_p10'))


def load_runner():
    spec=importlib.util.spec_from_file_location('knee_fluent_runner',FLUENT/'run_fluent_batch.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fluent_package(run):
    import ma37b_new_fluent as new
    from extract_max37b_delta_coefficients import write_book
    from Nastran.wide_mach_atmosphere import atmosphere
    delta_geometry()
    cases=[]; geometries=[]
    for variant in ('Zero','De_p15','Da_p10'):
        s=shape(variant)
        geometries.append(dict(geometry_id=GEOMETRY_ID,variant=variant,source_cas=str(s['cas']),
            source_def=str(s['folder']/(s['name']+'.def')),mesh=f'{NAME}/{variant}/{NAME}_{variant}_external.cas'))
    lookup={g['variant']:g for g in geometries}
    for p in read_json(VALIDATION/'results_analysis/alpha_reference.json'):
        state=atmosphere(p['height_km']*1000.)
        speed=p['mach']*state['speed_of_sound_m_s']
        for name,variant,daoa,beta,de,da in new.STATES:
            alpha=p['alpha_deg']+daoa; a=math.radians(alpha); b=math.radians(beta)
            cases.append(dict(index=len(cases)+1,case_id=f"MA37B_Fluent_{GEOMETRY_ID}_Ma{format(p['mach'],'g').replace('.','p')}_{name}",
                geometry_id=GEOMETRY_ID,state=name,sample_use='独立高保真回代',stage='NSGA2_Knee',
                flow_type=new.FLOW_TYPES[p['mach']],mesh=lookup[variant]['mesh'],source_cas=lookup[variant]['source_cas'],
                lhead_mm=PARAMETERS[0],hbody_mm=PARAMETERS[1],wbody_mm=PARAMETERS[2],height_km=p['height_km'],mach=p['mach'],
                alpha_ref_deg=p['alpha_deg'],alpha_deg=alpha,delta_alpha_deg=daoa,beta_deg=beta,delta_e_deg=de,delta_a_deg=da,
                left_aileron_deg=da,right_aileron_deg=-da,temperature_k=state['temperature_k'],pressure_pa=state['pressure_pa'],
                density_kg_m3=state['density_kg_m3'],sound_speed_m_s=state['speed_of_sound_m_s'],velocity_m_s=speed,
                q_pa=.5*state['density_kg_m3']*speed**2,sref_m2=p['sref'],cref_m=p['cref'],bref_m=p['bref'],
                flow_direction_basic=[math.cos(a)*math.cos(b),-math.sin(b),math.sin(a)*math.cos(b)],
                moment_origin_basic_m=p['cg_m'],mass_kg=p['mass_kg'],load_factor=p['load_factor']))
    FLUENT.mkdir(parents=True,exist_ok=True)
    write_json(FLUENT/'cases_manifest.json',dict(mesh_unit='mm',coefficient_frame='FRD',candidate='NSGA2_Knee',
        alpha_source='Knee_native_CBAERO_lift_balance',cases=cases))
    workbook=FLUENT/(FLUENT.name+'_conditions.xlsx')
    sheets=new.sheets_for(cases,geometries,VALIDATION)
    sheets[-1]['rows']=[['范围','NSGA2_Knee 独立回代，5 Ma × 5 状态=25工况；3份外流场网格。'],
        ['参考攻角','本构型原生CBAERO按精确裸结构质量求L=n_z mg；不是Cm=0配平。'],
        ['单位','源/外流场CAS为mm，Fluent只缩放0.001一次；质量kg、CG及参考长度m；FRD系数。'],
        ['来源','完整保留当前求解物理、HSN、FMG兼容块与六分量停止逻辑；原DOE结果未复用。']]
    write_book(workbook,sheets,())
    for src,dst in [('ma37b_fluent_multimach.py','run_fluent_batch.py'),('ma37b_fluent_multimach.sh','run_fluent_batch.sh'),
                    ('ma37b_fluent_cluster.py','run_fluent_cluster.py'),('ma37b_fluent_cluster.sh','run_fluent_cluster.sh'),
                    ('ma37b_fluent_multimach.jou.in','fluent_case.jou.in'),('ma37b_fluent_multimach_README.md','运行说明.md'),
                    ('ma37b_fluent_cluster_README.md','集群运行说明.md')]:
        content=(PROJECT/'DOE_Calcu_process'/src).read_text(encoding='utf-8')
        if dst=='run_fluent_batch.py':content=adapt_fluent_runner(content)
        (FLUENT/dst).write_text(content,encoding='utf-8',newline='\n')
    (FLUENT/'运行说明.md').write_text((PROJECT/'docs/ma37b_knee_backsubstitution.md').read_text(encoding='utf-8'),encoding='utf-8')
    (FLUENT/'集群运行说明.md').write_text('本包仅NSGA2_Knee构型61，共25工况/3网格。本轮采用单服务器88核串行，不需要集群入口。\n集群额外参数、环境与完整批处理参数见同目录运行说明.md的“独立Fluent包的全部参数”及集群参数表；节点间并行、节点内串行。\n',encoding='utf-8')
    command=[sys.executable,'-B','-X','utf8',str(PROJECT/'DOE_Calcu_process/prepare_ma37b_fluent_meshes.py'),
             '--workbook',str(workbook)]
    if run: command.append('--run')
    subprocess.run(command,check=True)
    if not run:return
    runner=load_runner(); template=(FLUENT/'fluent_case.jou.in').read_text(encoding='utf-8')
    settings=dict(iterations=2000,min_iterations=1000,window=200,tol=1e-4,check_every=50,tui_version='24.1')
    journals=FLUENT/'prepared_journals'; journals.mkdir(exist_ok=True)
    for case in cases:
        journal=runner.make_journal(case,settings,template,'off','off',20)
        journal=journal.replace('/file/read-case "input_mesh.cas"',f'/file/read-case "../{case["mesh"]}"')
        (journals/(case['case_id']+'.jou')).write_text(journal,encoding='utf-8',newline='\n')
    subprocess.run([sys.executable,'-B','-X','utf8',str(FLUENT/'run_fluent_batch.py'),'--all-mach','--check','-n','88','--tol','1e-4','--gui','off','--tui-version','24.1'],check=True)
    write_json(FLUENT/'results_analysis/fluent_preparation.json',dict(status='LOCAL_CHECK_PASSED',cases=25,meshes=3,
        prepared_journals=25,check_exit_code=0,nproc=88,tol=1e-4,gui='off',tui_version='24.1',fluent_solver='NOT_RUN_LOCALLY'))
    (FLUENT/'任务说明.txt').write_text(f'最终任务：{FLUENT.name}；构型NSGA2_Knee/61；状态LOCAL_CHECK_PASSED_FLUENT_NOT_RUN。\n'
        '五Ma×五状态=25工况，共用Zero/De_p15/Da_p10三网格；精确质量/CG、参考量与alpha_ref来自同构型Validation本轮原生结果。\n'
        'MA37B_Base_Knee下按三几何状态保存外流场CAS/mm；prepared_journals为25份检查journal；results_analysis为Pointwise原生日志与回读统计。\n'
        '入口run_fluent_batch.sh；远端指定88核、tol=1e-4、gui off、all-mach、TUI24.1；默认2000步上限、1000步最早停止、200步窗口。\n'
        '已通过本地25例检查；尚未在本包启动Fluent。源DOE/历史Fluent结果未复用。\n',encoding='utf-8')


def adapt_fluent_runner(content):
    replacements={'PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"':f'PROJECT = "{FLUENT.name}"',
        'Path(f"MA37B_DOE_Base_New_{case[\'geometry_id\']}")':f'Path("{NAME}")'}
    for source,target in replacements.items():
        if content.count(source)!=1:raise ValueError('Fluent源接口发生变化：'+source)
        content=content.replace(source,target)
    return content


def remaining(run):
    delta_geometry()
    prepare_projects(('De_m15','De_p15','Da_p10'),True)
    for variant in ('De_m15','De_p15','Da_p10'):
        run_cbaero(shape(variant)['folder'],run)
    import batch_max37b_cbaero as batch
    import ma37b_lowar_fastpanel_beta as fp
    from prepare_ma37b_base_cbaero import write_content
    p=read_json(VALIDATION/'results_analysis/alpha_reference.json')[0]
    tag='H5km_Ma0p6'; zero_path=shape()['folder']/'CBAERO'/tag/(NAME+'_'+tag+'.cbaero')
    folder=VALIDATION/'FastPanel'; folder.mkdir(exist_ok=True)
    path=folder/(NAME+'_FastPanel.cbaero')
    control=fp.replace_axis(zero_path.read_text(encoding='ascii'),'Angle of Attack',[p['alpha_deg']])
    control=fp.replace_axis(control,'Angle of SideSlip',[0.,5.])
    write_content(path,control.encode('ascii')); write_content(path.with_suffix('.msh'),shape()['msh'].read_bytes())
    template=batch.load_template(SOURCE/'FastPanel_reference/reference.stp')
    setup,movement=fp.mapped_wakes(template['data']['.stp'].decode('ascii'),fp.mesh_points(template['source'].with_suffix('.msh')),fp.mesh_points(path.with_suffix('.msh')))
    own=dict(template,data=dict(template['data'],**{'.stp':setup.encode('ascii')}))
    refs,axes=batch.read_control(path); project=dict(input=path,mesh=path.with_suffix('.msh'),references=refs,axes=axes)
    batch.prepare_text(project,own)
    run_cbaero(folder,run)
    if not run:return
    fp_values=fp.native_values(project)
    write_json(VALIDATION/'results_analysis/fastpanel_native.json',dict(values=fp_values,wake_anchor_max_movement_m=movement))
    extract_coefficients()


def extract_coefficients():
    import ma37b_base_workflow as base
    import build_max37b_aero_coefficients as build
    import ma37b_lowar_fastpanel_beta as fp
    from extract_cbaero_coefficients import COEFFICIENTS,EXTRA_HEADERS,SUCCESS
    from extract_max37b_delta_coefficients import write_book
    cfg=dict(columns=list(base.BODY_COLUMNS),structure_config=True)
    headers=base.condition_headers(cfg)
    trims=read_json(VALIDATION/'results_analysis/alpha_reference.json')
    trim={p['mach']:p['alpha_deg'] for p in trims}
    def rows_for(variant, cases):
        s=shape(variant); rows=[]
        for r in extract_variant(variant,cases):
            values=[int(r['case_id']),*PARAMETERS,r['sref'],r['cref'],r['bref'],base.cg_text(r['cg_m']),
                r['height_km'],r['rho'],r['sound_speed'],r['mach'],r['q_kpa'],r['alpha_deg'],r['beta_deg'],
                s['delta_e'],s['delta_a'],r['mass_kg'],r['load_factor'],trim[r['mach']],
                *(r[c] for c in COEFFICIENTS),GEOMETRY_ID,variant,SUCCESS,'']
            rows.append(dict(zip((*headers,*EXTRA_HEADERS),values)))
        return rows
    zr=rows_for('Zero',make_cases()); dr=[]
    for variant in ('De_m15','De_p15','Da_p10'):
        rows=rows_for(variant,make_cases(True))
        for i,row in enumerate(rows):row['序号']=len(dr)+i
        dr.extend(rows)
    sheets,summary=build.make_sheets(zr,dr,[shape()],{NAME:trims},VALIDATION/'Zero',VALIDATION/'De_p15',
        parameter_columns=base.BODY_COLUMNS,condition_headers=headers,identifier=build.BASE_IDENTIFIER)
    values=read_json(VALIDATION/'results_analysis/fastpanel_native.json')['values']
    c0,_,_=build.curve_at([r for r in zr if r['Ma']==.6 and r['Beta (deg)']==0],trim[.6],0)
    beta,_=fp.combined_beta(c0,values[0],values[1],trim[.6])
    model=next(s for s in sheets if s['name']=='模型系数')
    for row in model['rows']:
        if row[model['headers'].index('Ma')]==.6:
            for name,index in zip(('CY_beta','Cl_beta','Cn_beta'),(4,6,8)):
                row[model['headers'].index(name)]=beta[index]
            row[model['headers'].index('适用状态')]='Low AR纵向/舵效 + Fast Panel侧滑增量'
            row[model['headers'].index('质量提示')]='Low AR纵向/舵效；同alpha_ref的Fast Panel侧滑0/+5度增量；定常局部近似，工程精度待Fluent验收'
    references=next(s for s in sheets if s['name']=='参考点系数')
    for row in references['rows']:
        if row[references['headers'].index('Ma')]==.6:
            message='本页beta0保持Low AR；最终模型的三个beta导数取同alpha_ref Fast Panel增量'
            if row[references['headers'].index('CD')]<0:message+='；CD<0原值保留'
            row[references['headers'].index('质量提示')]=message
    static=next(s for s in sheets if s['name']=='静态导数')
    for row in static['rows']:
        if row[static['headers'].index('Ma')]==.6:
            row[static['headers'].index('dC_dbeta_right (1/rad)')]=beta[build.MODEL_COEFFICIENTS.index(row[static['headers'].index('系数')])]
            row[static['headers'].index('beta_step (deg)')]=5.
            row[static['headers'].index('方法说明')]='alpha项Low AR；beta项Fast Panel 0/+5度增量；每rad'
    notes=next(s for s in sheets if s['name']=='数据说明')
    changes={'侧滑斜率':'Ma0.6为同alpha_ref的Fast Panel beta0/+5度增量；其余Ma保持0→2度差分；全部每rad。',
        '侧滑无响应':'原Low AR的Ma0.6侧滑无响应保留在原始查表；最终模型的CY_beta/Cl_beta/Cn_beta均已由本轮Fast Panel原生结果补齐。',
        '数据状态':'STATIC_CONTROL_ONLY；21个本构型原生项目检查通过；Ma0.6采用Low AR纵向/舵效与Fast Panel侧滑增量，独立Fluent回代待完成。'}
    for row in notes['rows']:
        if row[0] in changes:row[1]=changes[row[0]]
    summary['raw_low_ar_no_beta_response_points']=summary.pop('lateral_no_beta_response_points')
    summary.update(blank_model_beta_derivatives=0,ma06_beta_source='native_FastPanel_at_same_alpha_ref',
        native_projects_checked=21,native_cases_checked=110)
    if len(model['rows'])!=5 or not all(math.isfinite(row[model['headers'].index(c)]) for row in model['rows'] for c in build.PARAMETERS):
        raise ValueError('最终五工况75项模型系数不完整或非有限')
    output=VALIDATION/'results_analysis/NSGA2_Knee_native_aero_coefficients.xlsx'
    if output.exists():
        from openpyxl import load_workbook
        book=load_workbook(output,read_only=True,data_only=True)
        try:
            existing=list(book['模型系数'].values);columns=existing[0]
            if len(existing)!=6 or any(row[columns.index('外形序号')]!=GEOMETRY_ID for row in existing[1:]):
                raise ValueError('已有系数工作簿不是本任务五工况，未覆盖')
        finally:book.close()
        with tempfile.TemporaryDirectory(dir=output.parent,prefix='.knee_coefficients_') as temporary:
            prepared=Path(temporary)/output.name
            if prepared.resolve().parent.parent!=output.parent.resolve():raise ValueError('系数暂存目录越界')
            write_book(prepared,sheets,())
            prepared.replace(output)
    else:write_book(output,sheets,())
    with (output.with_suffix('.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(model['headers']);writer.writerows(model['rows'])
    write_json(VALIDATION/'results_analysis/coefficient_summary.json',summary)


COEFFICIENTS = ('CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e',
                'Cm0','Cm_alpha','Cm_delta_e','CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a')
STATES = ('REF','ALPHA_p5','BETA_p5','DE_p15','DA_p10')


def validated_fluent_csv(source, manifest, validation=None, manual_monitor_evidence=None):
    source=Path(source)
    if source.is_dir():
        matches=list(source.rglob('*_model_coefficients.csv'))
        if len(matches)!=1:raise ValueError('目录必须唯一包含本批 *_model_coefficients.csv')
        source=matches[0]
    with source.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    expected={c['mach']:c for c in manifest['cases'] if c['state']=='REF'}
    if len(rows)!=5 or len({float(r['mach']) for r in rows})!=5:raise ValueError('Fluent必须为五Ma各一行')
    for row in rows:
        ma=float(row['mach'])
        if ma not in expected:raise ValueError('Fluent出现额外Mach')
        case=expected[ma]
        checks={'geometry_id':case['geometry_id'],'lhead_mm':PARAMETERS[0],'hbody_mm':PARAMETERS[1],
                'wbody_mm':PARAMETERS[2],'height_km':case['height_km'],'alpha_ref_deg':case['alpha_ref_deg'],
                'mass_kg':case['mass_kg'],'load_factor':case['load_factor']}
        for key,value in checks.items():
            if not math.isclose(float(row[key]),value,rel_tol=1e-10,abs_tol=1e-9):raise ValueError('Fluent输入身份不匹配：'+key)
        if row['complete_five_states'].lower() not in ('true','1'):raise ValueError('Fluent五状态不完整')
        if row['solver_profile']!='multimach_adaptive_cfl_single_smoothing':raise ValueError('Fluent物理配置不匹配')
        if row['flow_type']!=case['flow_type']:raise ValueError('Fluent Flow Type不匹配')
        if any(row[s+'_status'] not in ('MONITOR_CONVERGED','ITERATION_LIMIT_SAVED') for s in STATES):
            raise ValueError('Fluent存在失败或未运行状态')
        for name in COEFFICIENTS:
            key=name+'_per_rad' if '_' in name else name
            if not math.isfinite(float(row[key])):raise ValueError('Fluent系数非有限：'+key)
    detail_path=source.with_name(source.name.replace('_model_coefficients.csv','_coefficients.csv'))
    detail={}
    if detail_path!=source and detail_path.is_file():
        with detail_path.open(encoding='utf-8-sig',newline='') as stream:details=list(csv.DictReader(stream))
        for row in details:
            key=(float(row['mach']),row['state'])
            if key in detail:raise ValueError('Fluent伴随明细状态重复')
            detail[key]=row
        if len(details)!=25 or set(detail)!={(float(r['mach']),s) for r in rows for s in STATES}:
            raise ValueError('Fluent伴随明细必须完整覆盖25个Ma/状态')
    warnings=[]
    for row in rows:
        for state in STATES:
            status=row[state+'_status'];raw=detail.get((float(row['mach']),state))
            if raw:
                if raw['status']!=status:raise ValueError('Fluent模型与伴随明细状态不一致')
                for field in ('geometry_id','lhead_mm','hbody_mm','wbody_mm','height_km','alpha_ref_deg','mass_kg','load_factor'):
                    if field in raw and not math.isclose(float(raw[field]),float(row[field]),rel_tol=1e-10,abs_tol=1e-9):
                        raise ValueError('Fluent伴随明细身份不一致：'+field)
            metrics={}
            for field in ('max_coefficient_range','max_scaled_residual','min_courant','max_courant','iteration'):
                value=float(raw[field]) if raw and raw.get(field) else None
                if value is not None and not math.isfinite(value):raise ValueError('Fluent伴随明细诊断非有限：'+field)
                metrics[field]=value
            if status!='MONITOR_CONVERGED':
                warnings.append(dict(case_id=raw['case_id'] if raw else f"Ma{row['mach']}_{state}",
                    mach=float(row['mach']),state=state,status=status,**metrics))
    evidence=[];seen=set()
    if manual_monitor_evidence:
        spec=importlib.util.spec_from_file_location('knee_monitor',Path(__file__).with_name('ma37b_fluent_multimach.py'))
        monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)
    for item in manual_monitor_evidence or []:
        case_id,separator,path=item.partition('=')
        if not separator or not case_id or not path or case_id in seen:
            raise ValueError('手动监控证据须为不重复的 CASE_ID=PATH：'+item)
        seen.add(case_id)
        matches=[c for c in manifest['cases'] if c.get('case_id')==case_id]
        if len(matches)!=1:raise ValueError('手动监控证据工况不在清单中或不唯一：'+case_id)
        case=matches[0];raw=detail.get((case['mach'],case['state']))
        if not raw or raw['case_id']!=case_id:raise ValueError('手动监控证据需要匹配的25例伴随CSV：'+case_id)
        try:
            iteration=float(raw['iteration'])
            history=monitor.monitor_rows(Path(path))
            if not math.isfinite(iteration) or iteration!=int(iteration) or iteration<1000:
                raise ValueError('手动监控证据的伴随CSV迭代号须为至少1000的整数')
            iteration=int(iteration)
            if [n for n,_ in history]!=list(range(1,iteration+1)):
                raise ValueError('手动监控证据迭代号须连续1..iteration且末步等于伴随CSV')
            scales=monitor.coeff_scales(case)
            if not all(math.isfinite(v) and v>0 for v in scales):raise ValueError('手动监控证据FRD无量纲化尺度无效')
            loads=tuple(float(raw[key]) for key in monitor.LOADS)
            if not all(math.isfinite(v) for v in loads) or not all(
                    math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-9) for a,b in zip(history[-1][1],loads)):
                raise ValueError('手动监控证据末步六分量力/力矩与伴随CSV不一致：'+case_id)
            ranges200=monitor.window_ranges(history,iteration,200,scales)
            ranges1000=monitor.window_ranges(history,iteration,1000,scales)
            delta=tuple(last-math.fsum(col)/200 for last,col in
                        zip(history[-1][1],zip(*(v for _,v in history[-200:]))))
        except (OSError,KeyError,TypeError) as exc:
            raise ValueError('手动监控证据读取或字段无效：'+case_id+'；'+str(exc)) from exc
        evidence.append(dict(case_id=case_id,path=str(Path(path).resolve()),status='VERIFIED_MONITOR_EVIDENCE',
            provenance='用户提供：服务器手动关闭FMG重算，并经 --extract-only 提取；本轮仅本地只读核验监控文件',
            iteration=iteration,continuous_iterations_1_to_csv=True,last_step_matches_csv=True,
            last_step_loads=dict(zip(monitor.LOADS,history[-1][1])),
            coefficient_scales=dict(zip(monitor.COMPONENTS,scales)),
            max_coefficient_range_last_200=max(ranges200),max_coefficient_range_last_1000=max(ranges1000),
            coefficient_ranges_last_200=dict(zip(monitor.COMPONENTS,ranges200)),
            last_minus_mean_200_loads=dict(zip(monitor.LOADS,delta)),
            last_minus_mean_200_coefficients=dict(zip(monitor.COMPONENTS,(v/s for v,s in zip(delta,scales)))),
            window_200_tolerance=1e-4,window_200_pass=max(ranges200)<=1e-4,
            original_status=raw['status'],original_diagnostics={key:raw.get(key) for key in
                ('max_coefficient_range','max_scaled_residual','min_courant','max_courant')},
            legacy_diagnostics_note='用户说明：伴随CSV的窗口/残差/CFL诊断为旧FMG脚本case_result.json残留，不代表手动重算；原值如实留档',
            residual_log_status='NOT_GENERATED_BY_MANUAL_RUN',
            residual_note='手动运行未生成脚本残差日志，不做残差数值推断'))
    if validation is not None:
        validation.update(status='PASS_WITH_CONVERGENCE_WARNINGS' if warnings else 'PASS',source=str(source),cases=25,
            monitor_converged=sum(r[s+'_status']=='MONITOR_CONVERGED' for r in rows for s in STATES),
            iteration_limit_saved=len(warnings),companion_detail=str(detail_path) if detail else None,
            companion_detail_status='CHECKED_25_CASES' if detail else 'NOT_PRESENT',detail_case_count=len(detail),
            convergence_warnings=warnings,manual_monitor_evidence=evidence)
    return source,rows


def evaluate(run,fluent_source=None,freeze_xns=None,manual_monitor_evidence=None):
    candidate=check_candidate()
    native=VALIDATION/'results_analysis/NSGA2_Knee_native_aero_coefficients.xlsx'
    if not native.is_file():raise FileNotFoundError('缺少本构型21项目验收后的原生系数表：'+str(native))
    source=''
    if fluent_source:
        validation={}
        source,_=validated_fluent_csv(fluent_source,read_json(FLUENT/'cases_manifest.json'),validation,manual_monitor_evidence)
        write_json(OUTPUT/'results_analysis/fluent_import_validation.json',validation)
    write_json(OUTPUT/'results_analysis/candidate_from_mat.json',dict(x=candidate['optimized_x'],models=87,
        native_geometry_mm=list(PARAMETERS),geometry_delta_mm=candidate['geometry_delta_mm']))
    request=dict(native_workbook=str(native),mass_json=str(VALIDATION/'Zero/structure/results_analysis/mass_properties.json'),
                 fluent_coefficients=str(source),freeze_xns_m=[] if freeze_xns is None else freeze_xns,
                 physical_geometry_mm=list(PARAMETERS),x_ns_m=candidate['x_ns_m'])
    write_json(OUTPUT/'evaluation_request.json',request)
    write_json(OUTPUT/'results_analysis/matlab_evaluation_summary.json',dict(status='EVALUATION_REQUEST_READY_NOT_RUN'))
    if not run:
        print('[准备] '+str(OUTPUT/'evaluation_request.json'));return
    matlab=shutil.which('matlab') or r'D:\Program Files\MATLAB\R2026b\bin\matlab.exe'
    write_json(OUTPUT/'results_analysis/matlab_evaluation_summary.json',dict(status='MATLAB_RUNNING'))
    command="addpath('"+str(PROJECT/'matlab/rigid6dof').replace("'","''")+"');run_knee_backsubstitution_eval;"
    with (OUTPUT/'results_analysis/matlab_evaluation.log').open('wb') as stream:
        subprocess.run([matlab,'-batch',command],cwd=OUTPUT,stdout=stream,stderr=subprocess.STDOUT,check=True)


def ssh_command(client,command,timeout=60):
    channel=client.get_transport().open_session(timeout=20)
    channel.exec_command(command)
    started=time.monotonic();out=[];err=[]
    try:
        while time.monotonic()-started<timeout:
            if channel.recv_ready():out.append(channel.recv(131072))
            if channel.recv_stderr_ready():err.append(channel.recv_stderr(131072))
            if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                return dict(exit_code=channel.recv_exit_status(),stdout=b''.join(out).decode('utf-8','replace'),stderr=b''.join(err).decode('utf-8','replace'))
            time.sleep(.05)
        raise TimeoutError('远端命令超时：'+command[:100])
    finally:channel.close()


def server(password_stdin,run):
    import getpass
    import hashlib
    import posixpath
    import shlex
    import paramiko
    password=sys.stdin.readline().rstrip('\r\n') if password_stdin else getpass.getpass('SSH password: ')
    client=paramiko.SSHClient();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect('10.181.116.53',port=3389,username='panx',password=password,timeout=20,allow_agent=False,look_for_keys=False)
    del password
    remote='/home/panx/Documents/'+FLUENT.name
    try:
        env=ssh_command(client,"hostname; df -h /home/panx/Documents; /usr/bin/python3 --version; nproc; uptime; "
            "for p in /opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent /opt/ansys_inc/v211/fluent/bin/fluent; do [ ! -x \"$p\" ] || echo FLUENT_BIN=$p; done")
        write_json(OUTPUT/'results_analysis/server_environment.json',env)
        print(env['stdout'],flush=True)
        if not run:return
        meshes=read_json(FLUENT/'results_analysis/analysis_summary.json')
        if meshes['status']!='MESHES_CHECKED' or meshes['selected']!=3 or meshes['failed']!=0:
            raise ValueError('Pointwise三网格未全部通过')
        subprocess.run([sys.executable,'-B','-X','utf8',str(FLUENT/'run_fluent_batch.py'),'--all-mach','--check'],check=True)
        probe=ssh_command(client,"/usr/bin/python3 -c 'import sys; assert sys.version_info >= (3,10)' && test -x /opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent")
        if probe['exit_code']:raise ValueError('实测Python/Fluent路径不可用')
        sftp=client.open_sftp()
        try:
            try:sftp.stat(remote)
            except FileNotFoundError:sftp.mkdir(remote)
            else:
                if sftp.listdir(remote):raise FileExistsError('远端目标目录非空，未覆盖或重复启动')
            files=sorted(p for p in FLUENT.rglob('*') if p.is_file())
            for i,path in enumerate(files,1):
                if path.is_symlink():raise ValueError('上传包不得包含符号链接')
                relative=path.relative_to(FLUENT).as_posix();target=remote+'/'+relative
                parts=relative.split('/')[:-1];current=remote
                for part in parts:
                    current=posixpath.join(current,part)
                    try:sftp.stat(current)
                    except FileNotFoundError:sftp.mkdir(current)
                sftp.put(str(path),target,confirm=True)
                if sftp.stat(target).st_size!=path.stat().st_size:raise ValueError('上传长度不一致：'+relative)
                print(f'[上传 {i}/{len(files)}] {relative}',flush=True)
            sftp.chmod(remote+'/run_fluent_batch.sh',0o755)
            mesh_files=[p for p in files if p.name.endswith('_external.cas')]
            local_digests={p.relative_to(FLUENT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in mesh_files}
            code="import hashlib,json,pathlib; p=pathlib.Path('.'); print(json.dumps(dict(file_count=sum(x.is_file() for x in p.rglob('*')), meshes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in p.rglob('*_external.cas')})))"
            verify=ssh_command(client,'cd '+shlex.quote(remote)+' && /usr/bin/python3 -c '+shlex.quote(code))
            receipt=json.loads(verify['stdout']) if verify['exit_code']==0 else {}
            if receipt.get('meshes')!=local_digests or receipt.get('file_count')!=len(files):raise ValueError('远端文件数或三网格完整性校验未通过')
            check=ssh_command(client,'cd '+shlex.quote(remote)+' && bash -n ./run_fluent_batch.sh && PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --all-mach --check')
            (OUTPUT/'results_analysis/remote_check.log').write_text(check['stdout']+check['stderr'],encoding='utf-8')
            if check['exit_code']:raise ValueError('远端25例 --check 未通过')
            command='nohup env PYTHON_BIN=/usr/bin/python3 FLUENT_BIN=/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent TMPDIR='+remote+'/tmp bash ./run_fluent_batch.sh --all-mach -n 88 --tol 1e-4 --gui off --tui-version 24.1 < /dev/null > nohup_fluent_knee.log 2>&1 & echo $!'
            launch=ssh_command(client,'cd '+shlex.quote(remote)+' && mkdir -p tmp && { '+command+'; }')
            if launch['exit_code'] or not launch['stdout'].strip().isdigit():raise ValueError('nohup未返回有效PID')
            pid=int(launch['stdout'].strip())
            print(f'[已启动] 远端批处理PID={pid}；25秒后检查启动状态',flush=True)
            time.sleep(25)
            inspect=ssh_command(client,f'cd {shlex.quote(remote)} && ps -ww -p {pid} -o pid,ppid,etime,args && ps -ww --ppid {pid} -o pid,ppid,args; tail -n 40 {shlex.quote(remote)}/nohup_fluent_knee.log; find {shlex.quote(remote)}/{NAME} -name fluent.log -o -name fluent.trn | head -n 2 | xargs -r tail -n 40')
            alive=ssh_command(client,f'kill -0 {pid} && test "$(readlink -f /proc/{pid}/cwd)" = {shlex.quote(remote)}')
            confirmed=alive['exit_code']==0 and re.search(r'Welcome to ANSYS Fluent|Fluent 2024 R1|Reading.*input_mesh|FMG:|MA37B_STEERING_READY|MA37B_CFL',inspect['stdout'],re.I)
            state=dict(status='RUNNING_FLUENT_CONFIRMED' if confirmed else 'RUNNING_STARTUP_REVIEW_REQUIRED' if alive['exit_code']==0 else 'START_FAILED',pid=pid,
                remote_directory=remote,command=command,file_count=len(files),mesh_count=3,mesh_integrity='PASS',remote_check_exit_code=0,
                nproc=88,tol=1e-4,gui='off',tui_version='24.1',inspection=inspect,fluent_completion='PENDING_REMOTE_RESULTS')
            write_json(OUTPUT/'results_analysis/server_launch.json',state)
            task_text=f'最终任务：{FLUENT.name}；NSGA2_Knee/61；状态{state["status"]}；批处理PID={pid}。\n'
            task_text+='25工况/3网格；上传文件数与三网格传输完整性PASS；本地与远端all-mach --check通过。\n'
            task_text+='88核、tol=1e-4、gui off、TUI24.1；默认2000步上限、1000步最早停止、200步连续窗口；不表示25例求解完成。\n'
            task_text+='启动命令（无凭据）：'+command+'\nMA37B_Base_Knee为三几何状态与实际工况目录；results_analysis为网格及最终提取；prepared_journals仅准备检查；tmp为本任务临时文件。\n'
            (FLUENT/'任务说明.txt').write_text(task_text,encoding='utf-8')
            with sftp.open(remote+'/任务说明.txt','wb') as stream:stream.write(task_text.encode('utf-8'))
            print(inspect['stdout'],flush=True)
            if alive['exit_code']:raise RuntimeError('远端批处理未存活，见server_launch.json')
        finally:sftp.close()
    finally:client.close()


def stage2b_report(summary, imported):
    folder=OUTPUT/'results_analysis'
    def rows(name):
        with (folder/name).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
    def number(value):
        value=float(value)
        return f'{value:.10g}' if math.isfinite(value) else '近零参考量不报相对误差'
    evaluation=summary['matlab_evaluation']
    freeze_path=folder/'x_b_star.json'
    freeze=read_json(freeze_path) if freeze_path.is_file() else None
    frozen=evaluation['freeze_status'].startswith('FROZEN') and freeze is not None
    adoption=(f"已生成x_b_star.json；{freeze['status']}；x_ns = {number(freeze['x_ns_m'])} m" if frozen else
              '冻结状态已登记但x_b_star.json缺失，采用记录不完整' if evaluation['freeze_status'].startswith('FROZEN') else
              '本轮未生成x_b_star.json' if freeze is None else '现存x_b_star.json为已有记录，本轮未冻结')
    lines=['# 已实算 Knee 几何的阶段 2B 同口径回代', '',
        f"当前状态：`{summary['stage2b']}`；导入检查：`{imported['status']}`；采用状态：`{evaluation['freeze_status']}`。", '',
        '## 输入、模型与几何身份', '',
        f'已实算物理几何为 Lhead={PARAMETERS[0]:.16g} mm、Hbody={PARAMETERS[1]:.16g} mm、Wbody={PARAMETERS[2]:.16g} mm，Fluent构型编号61。',
        '本次在该精确几何查询刷新后的87模型Universal Kriging，并把该几何已有CBAERO系数代入本轮重新训练后固定的五工况融合模型。系数比较统一到实算几何的参考攻角、质心和Sref/Cref/Bref。新版优化代表点另列，其几何变化不改变已有原生数据的身份。',
        '五组Ma/H(km)/n_z为0.6/5/1、1.4/13/1、4/29/1、8/44/0.89、12/52/0.75。主载荷配平保持qSCL=n_z mg及Cm=0；严格1g平衡单独提供6DOF/R1参考。各位置共同增加4000 kg非结构质量，按相同Steiner方法更新质心和惯量，采用相同默认Bryson LQI规则且不追加整定。',
        '0号和55号的原生Fluent系数取自本轮融合导入记录，包含新版收敛Ma12；三种几何在相同x_ns、工况、归一化reference和R1规则下重新评价。reference继承新版4D优化MAT，仍只是共同归一化尺度，不能当作已满足设计约束的参考方案。', '',
        '## 已核实状态', '', '| 环节 | 状态 |','|---|---|',
        f"| 精确结构（既有结果只读） | {summary['structure_status']}；质量{summary['structure_mass_kg']:.9f} kg |",
        f"| CBAERO（既有结果只读） | {summary['cbaero_passed_projects']}/21项目原生输出检查通过 |",
        f"| Linux Fluent（本地回传状态） | {imported['monitor_converged']} MONITOR_CONVERGED / {imported['iteration_limit_saved']} ITERATION_LIMIT_SAVED |",
        f"| 伴随25例明细 | {imported['companion_detail_status']} |",
        f"| 本地6DOF/R1 | {evaluation['status']}；{evaluation['R1_trials']}次试验 |",
        '| 本轮外部调用 | Nastran=0，CBAERO=0，Sculptor=0，Pointwise=0，Fluent=0，SSH=0 |',
        f"| 最终采用 | {evaluation['freeze_status']}；{adoption} |", '',
        '## 新旧 4D Knee 偏移与预测性能', '',
        '旧设计就是已实算几何及其原x_ns；新版最优点来自本轮重优化。下表以mm报告几何增量，以m报告质量位置增量。', '',
        '| 量/单位 | 旧实算设计 | 新版NSGA2_Knee_new | 新减旧 |','|---|---:|---:|---:|']
    for row in rows('optimization_geometry_shift.csv'):
        lines.append('| '+' | '.join([row['quantity'],number(row['native_geometry_old_design']),number(row['NSGA2_Knee_new']),number(row['new_minus_old'])])+' |')
    predictions=rows('optimization_prediction_comparison.csv')
    lines += ['', '以下三行全部由新版87模型预测。前两行保持已实算几何，分别采用旧、新x_ns；第二、三行共用新版x_ns，给出单独更换几何的预测差异。新版代表点尚无独立原生Fluent回代。', '',
        '| 预测方案 | x_ns/m | K_A | max配平舵偏/deg | 约束违背量 | 数值有效 |','|---|---:|---:|---:|---:|---|']
    for row in predictions:
        lines.append(f"| {row['case_id']} | {number(row['x_ns_m'])} | {number(row['K_A'])} | {number(row['max_abs_load_elevator_deg'])} | {number(row['constraint_violation'])} | {row['valid']} |")
    a,b=predictions[0],predictions[2]
    lines += ['',f"新版代表点相对旧实算设计的预测ΔK_A={float(b['K_A'])-float(a['K_A']):+.10g}，峰值配平舵偏差={float(b['max_abs_load_elevator_deg'])-float(a['max_abs_load_elevator_deg']):+.10g}°；此差异同时包含几何和x_ns改变。", '',
        '## 75项原生 Fluent 与新版固定融合、新版87代理误差', '',
        '每个Mach完整列出15项；原生Fluent为比较参考。常数项无量纲，角导数每rad。Δ融合=融合−Fluent，Δ代理=统一参考点Kriging−Fluent；绝对误差分别为两列差值的绝对值。相对误差保留在aero_Fluent_validation.csv，近零参考只使用绝对误差。未指定逐系数工程验收阈值，故本表不把导入成功解释为气动精度通过。', '',
        '| Ma | 系数 | Native Fluent | 新版固定融合 | 新版87代理 | Δ融合 | Δ代理 |', '|---:|---|---:|---:|---:|---:|---:|']
    for row in rows('aero_Fluent_validation.csv'):
        lines.append('| '+' | '.join([number(row['Mach']),row['coefficient']]+[number(row[k]) for k in ('native_Fluent','multifidelity_corrected','kriging_common_reference','corrected_minus_Fluent','kriging_minus_Fluent')])+' |')
    lines += ['', '## 严格同口径五马赫原生 Fluent 对照', '',
        '本表中的Knee始终指已实算物理几何；各x_ns档位均完整包含0号、55号、Knee五工况。L/D与配平舵偏取主载荷n_z；J_C,k、闭环极点、GM/PM及饱和/有界判断取严格1g参考。', '',
        '| 来源 | x_ns/m | Ma | L/D | 配平舵偏/deg | J_C,k | σmax/(1/s) | 最小GM/dB | 最小PM/deg | 无饱和/有界 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows('sixdof_R1_by_condition.csv'):
        if not row['source'].startswith('Native_Fluent'):continue
        gm=min(float(row[k]) for k in ('GM_e_db','GM_a_db','GM_T_db'))
        pm=min(float(row[k]) for k in ('PM_e_deg','PM_a_deg','PM_T_deg'))
        lines.append('| '+' | '.join([row['source']]+[number(row[k]) for k in ('x_ns_m','Mach','LD','load_elevator_deg','J_Ck','sigma_max_per_s')]+[f'{gm:.8g}',f'{pm:.8g}',row['no_saturation']+'/'+row['bounded']])+' |')
    lines += ['', '## 五工况综合与既有设计判据', '',
        'K_A和J_C使用共同五工况等权重。判据列联合检查主载荷舵限、静裕度、动航向、低速LCDP、归一化L/D下限，以及R1裕度、无饱和和有界；数值有效、原生监控收敛及工程可采用是不同结论。', '',
        '| 来源 | x_ns/m | K_A | max配平舵偏/deg | J_C | σmax/(1/s) | 最小GM/dB | 最小PM/deg | 全部既有判据 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows('sixdof_R1_group_comparison.csv'):
        lines.append('| '+' | '.join([row['source']]+[number(row[k]) for k in ('x_ns_m','K_A','max_abs_load_elevator_deg','J_C','max_sigma_per_s','min_GM_db','min_PM_deg')]+[row['all_existing_criteria_pass']])+' |')
    if frozen:
        lines += ['', '## 固定构型离散基准采用', '',
            f"已采用上述实算物理几何，x_ns = {number(freeze['x_ns_m'])} m；其余翼/尾变构组为0。x_b_star.json关键采用信息如下。", '',
            '| 字段 | 采用值 |', '|---|---|',
            f"| status / candidate | {freeze['status']} / {freeze['candidate']} |",
            f"| parameters_mm（Lhead/Hbody/Wbody） | {freeze['parameters_mm']} |",
            f"| 裸结构质量 / 非结构质量（kg） | {number(freeze['mass_struct_kg'])} / {number(freeze['mass_ns_kg'])} |",
            f"| x_ns_m（m） | {number(freeze['x_ns_m'])} |",
            f"| conditions（height_km/mach/load_factor） | {freeze['conditions']} |",
            f"| structure（质量来源） | {freeze['structure']} |",
            f"| fluent_coefficients | {freeze['fluent_coefficients']} |",
            f"| criteria | {freeze['criteria']} |",
            f"| coefficient_error_acceptance | {freeze['coefficient_error_acceptance']} |", '',
            '采用范围为该固定构型、共享4000 kg非结构质量预算及离散五工况；不推定连续x_ns区间或连续飞行域全部可行。']
    lines += ['', '## 收敛核验与原始诊断留档', '',
        '伴随明细与模型表的25个Ma/状态一一对应，身份、状态和诊断有限性已核对。ITERATION_LIMIT_SAVED保持可导入，但不改记为MONITOR_CONVERGED，也不据此筛除、加权或重新计算差分。', '',
        '下表保留伴随CSV的原始status及诊断；有手动重算监控证据的工况，实际窗口以随后独立核验表为准。', '',
        '| 工况 | 状态 | 最大系数窗口范围 | 最大缩放残差 | 最小CFL | 最大CFL |', '|---|---|---:|---:|---:|---:|']
    for row in imported['convergence_warnings']:
        values=['明细未提供' if row.get(k) is None else number(row[k]) for k in ('max_coefficient_range','max_scaled_residual','min_courant','max_courant')]
        lines.append('| '+' | '.join([row['case_id'],row['status']]+values)+' |')
    for evidence in imported.get('manual_monitor_evidence',[]):
        lines += ['', f"### {evidence['case_id']} 手动重算监控核验", '',
            evidence['provenance']+'。',
            f"归档文件：`{evidence['path']}`。迭代号连续1..{evidence['iteration']}，所有值有限，末步等于伴随CSV的iteration；末步六分量与CSV完全一致（rel_tol=1e-12，abs_tol=1e-9）。", '',
            '| 实测量 | 核验值 |', '|---|---:|',
            f"| 最后200步最大系数峰峰值 | {number(evidence['max_coefficient_range_last_200'])} |",
            f"| 最后1000步最大系数峰峰值 | {number(evidence['max_coefficient_range_last_1000'])} |",
            f"| 最后200步最大峰峰值 ≤ 1e-4 | {evidence['window_200_pass']} |", '',
            '| FRD系数 | 最后200步峰峰值 | 末步−最后200步均值 |', '|---|---:|---:|']
        for component,value in evidence['coefficient_ranges_last_200'].items():
            lines.append(f"| {component} | {number(value)} | {number(evidence['last_minus_mean_200_coefficients'][component])} |")
        lines += ['', evidence['legacy_diagnostics_note']+'。'+evidence['residual_note']+'。']
    if not any(e['case_id']=='MA37B_Fluent_61_Ma0p6_ALPHA_p5' for e in imported.get('manual_monitor_evidence',[])):
        lines += ['', 'Ma0p6_ALPHA_p5的旧CSV窗口波动远高于1e-4监控目标，并伴随约1量级残差和很小CFL；未提供独立手动监控证据时，建议冻结前优先单独重算该点并检查时间历程；本轮未启动Fluent。']
    else:
        lines += ['', 'Ma0p6_ALPHA_p5以手动关闭FMG重算的实际监控窗口核验为准。CSV中约902.34的窗口范围、max_scaled_residual=1.0045及min_courant≈0.007487为旧FMG脚本case_result.json残留，不能用于评价本次手动重算的残差或CFL。']
    lines += ['', 'Ma1p4_ALPHA_p5的窗口范围约1.60e-4，接近但仍高于1e-4监控目标，轻微提示和ITERATION_LIMIT_SAVED标记保持；导入总状态仍为PASS_WITH_CONVERGENCE_WARNINGS。',
        (f"最终采用x_ns = {number(freeze['x_ns_m'])} m，freeze_status={evaluation['freeze_status']}；x_b_star.json登记ADOPTED_DISCRETE_BASELINE。" if frozen else
         '冻结状态已登记，但x_b_star.json缺失，采用记录不完整，不能确认本轮冻结成功。' if evaluation['freeze_status'].startswith('FROZEN') else
         '最终x_ns及是否接受现有Ma0p6_ALPHA_p5由用户验收后确定，本轮freeze_status=NOT_FROZEN。若重算该状态，应重新提取同一25例模型系数并重复本地阶段2B评价。'), '',
        '## 结论适用范围', '',
        '本次刷新建立了新融合、87代理与已实算几何Fluent之间可复核的同点误差，并在共同质量预算、输入和控制规则下比较离散五工况。源CBAERO与Fluent的攻角、升降舵及侧滑割线定义有既定差别，保留其原口径，不把差值全部归因于求解器误差。',
        '融合仍只有12个拟合和4个独立验证构型；Ma12独立验证的CX_alpha、Cm_alpha、CY_delta_a三项R²为负。刚性模型的速率导数按既有定义为零，R1结论仅适用于该模型、当前指令幅值与时间窗；不替代真实气动阻尼、连续包线、网格收敛、高焓模型或ASE验证。', '',
        f"完整数值见同目录CSV/MAT；fluent_import_validation.json保留原始状态、旧诊断与手动监控核验，analysis_summary.json记录本轮阶段与{evaluation['freeze_status']}状态；采用文件：{adoption}。"]
    return lines


def write_stage_report(stage,error=None):
    projects=[]
    for variant in ('Zero','De_m15','De_p15','Da_p10','FastPanel'):
        path=VALIDATION/variant/'results_analysis/analysis_summary.json'
        if path.is_file():
            for row in read_json(path).get('projects',[]):projects.append(dict(variant=variant,**row))
    passed=sum(p.get('state')=='OUTPUT_CHECKS_PASSED' for p in projects)
    mesh_path=FLUENT/'results_analysis/analysis_summary.json'
    meshes=read_json(mesh_path) if mesh_path.is_file() else dict(status='NOT_RUN',selected=0,failed=0,meshes=[])
    launch_path=OUTPUT/'results_analysis/server_launch.json'
    launch=read_json(launch_path) if launch_path.exists() else dict(status='NOT_STARTED')
    mass_path=VALIDATION/'Zero/structure/results_analysis/mass_properties.json'
    mass=read_json(mass_path) if mass_path.exists() else None
    eval_path=OUTPUT/'results_analysis/matlab_evaluation_summary.json'
    evaluation=read_json(eval_path) if eval_path.exists() else dict(status='NOT_RUN')
    status='IN_PROGRESS'
    if passed==21 and evaluation['status'].startswith('STAGE2A') and launch['status']=='RUNNING_FLUENT_CONFIRMED':
        status='STAGE2A_COMPLETE_FLUENT_PENDING'
    if evaluation['status'].startswith('STAGE2B'):status='STAGE2B_REPLAY_COMPLETE'
    if error:status='INCOMPLETE_WITH_BLOCKER'
    summary=dict(status=status,last_stage=stage,error=error,candidate='NSGA2_Knee',parameters_mm=list(PARAMETERS),
        x_ns_m=evaluation.get('x_ns_m',list(XNS)),nonstructural_mass_kg=4000,nastran_calls=0,solver_calls_nastran=0,
        freeze_status=evaluation.get('freeze_status','NOT_FROZEN'),
        structure_status=mass['status'] if mass else 'NOT_GENERATED',
        structure_mass_kg=mass['mass_kg'] if mass else None,
        native_surface_mapping_max_error_m=mass['native_surface_mapping_max_error_m'] if mass else None,
        cbaero_required_projects=21,cbaero_passed_projects=passed,cbaero_projects=projects,
        pointwise=meshes,fluent_server=launch,matlab_evaluation=evaluation,
        high_fidelity_scope='Read-only native mass/CBAERO workbook/returned Fluent; refreshed local fusion and UK; no new native solve',
        stage2b='STAGE2B_VALIDATED_WITH_KNEE_NATIVE_FLUENT' if status=='STAGE2B_REPLAY_COMPLETE' else 'ENTRY_IMPLEMENTED_NOT_YET_VALIDATED_WITH_KNEE_NATIVE_FLUENT')
    if stage=='evaluate':
        summary['current_refresh_external_calls']=dict(Nastran=0,CBAERO=0,Sculptor=0,Pointwise=0,Fluent=0,SSH=0)
        summary['fluent_server']['evidence_scope']='HISTORICAL_LAUNCH_NOT_CURRENT_PROCESS_STATUS'
    import_path=OUTPUT/'results_analysis/fluent_import_validation.json'
    if import_path.exists():summary['fluent_import_validation']=read_json(import_path)
    freeze_path=OUTPUT/'results_analysis/x_b_star.json'
    summary['x_b_star_file']=str(freeze_path) if freeze_path.is_file() else None
    summary['x_b_star']=read_json(freeze_path) if freeze_path.is_file() else None
    summary['manual_monitor_evidence_files']=[row['path'] for row in
        summary.get('fluent_import_validation',{}).get('manual_monitor_evidence',[])]
    summary['optimized_x']=evaluation.get('optimized_x')
    verification_path=OUTPUT/'results_analysis/verification.json'
    if verification_path.exists():summary['verification']=read_json(verification_path)
    prep_path=FLUENT/'results_analysis/fluent_preparation.json'
    summary['fluent_local_preparation']=read_json(prep_path) if prep_path.exists() else dict(status='NOT_RUN')
    if 'verification' in summary:
        native=summary['verification'].setdefault('native_acceptance',{})
        native.update(cbaero_passed=passed,pointwise_passed=sum(m['status'] in ('CREATED','REUSED') for m in meshes.get('meshes',[])),
            local_fluent_check='PASS' if summary['fluent_local_preparation']['status']=='LOCAL_CHECK_PASSED' else 'NOT_RUN',
            remote_fluent_check='PASS' if launch.get('remote_check_exit_code')==0 else 'NOT_RUN',
            remote_fluent_process=launch['status'])
        if stage=='evaluate':
            native.update(evidence_scope='INHERITED_NATIVE_METADATA_READ_ONLY_THIS_REFRESH',remote_fluent_process='NOT_QUERIED_LOCAL_ONLY')
        if mass and stage!='evaluate':native.update(sculptor_failure='INITIAL_LICENSE_FAILURE_RESOLVED',sculptor_completed_geometries=sum(shape(v)['cas'].exists() for v in ('Zero','De_m15','De_p15','Da_p10')))
        write_json(verification_path,summary['verification'])
    write_json(OUTPUT/'results_analysis/analysis_summary.json',summary)
    lines=['# NSGA2_Knee 阶段2A高保真回代', '',
        f'当前状态：`{status}`。原生结构与气动计算按实际文件记录；Fluent完整验收与x_b*采用等待25例回传。', '',
        '## 输入与方法', '',
        f'Knee的Lhead/Hbody/Wbody为{PARAMETERS[0]:.16g}、{PARAMETERS[1]:.16g}、{PARAMETERS[2]:.16g} mm；CSV与优化MAT已核对，模型数87。其余翼/尾变构组显式为0。',
        '几何从Sculptor 3.8原工程独立加载，CAS由mm转为m制MSH；结构由SculptorBodyMap映射0号BDF，保留材料、厚度、截面和连接身份，重新按密度积分。没有运行MSC Nastran。',
        '五组Ma/H(km)/n_z依次为0.6/5/1、1.4/13/1、4/29/1、8/44/0.89、12/52/0.75；使用US1976、精确裸结构质量和BASIC质心。alpha_ref按qSCL=n_z mg有界线性插值，不联立Cm=0。',
        'Ma0.6纵向与舵效采用Low AR；侧滑CY/Cl/Cn采用Fast Panel在相同alpha_ref下的0/+5度增量。其余Mach按原CBAERO口径，角导数均每rad。', '',
        '## 已核实状态', '',
        '| 环节 | 本次状态 |', '|---|---|',
        f'| 精确裸结构 | {summary["structure_status"]} |',
        f'| CBAERO原生项目 | {passed}/21通过；其余尚未通过或未运行 |',
        f'| Pointwise三份网格 | {meshes["status"]} |',
        f'| Linux Fluent | {launch["status"]} |',
        f'| 6DOF/R1回代 | {evaluation["status"]} |', '']
    if mass:
        lines += [f'本构型裸结构质量{mass["mass_kg"]:.9f} kg，BASIC质心{mass["cg_m"]} m；表面映射最大误差{mass["native_surface_mapping_max_error_m"]:.6g} m。', '']
    if error:lines += ['当前阻塞：'+error, '']
    lines += ['## 对比与结论边界', '',
        '评价入口比较精确结构、原生CBAERO、冻结多保真修正和87模型代理。代理气动对比统一到精确alpha_ref、质心与参考量；各自6DOF模型保留自身结构/参考量。两种x_ns均使用4000 kg非结构质量、原Steiner转移和相同R1默认Bryson LQI规则；主载荷n_z指标与严格1g闭环指标分别列出。原生Fluent 0号/55号作为同口径对照。',
        '冻结模型不重新训练，训练凸包覆盖见fusion_prediction_support.csv。没有给定逐系数工程误差门槛，输出绝对/相对误差；近零基准只报告绝对误差。阶段2B允许使用监控收敛或迭代上限保存的完整五状态，二者分开计数。最终采用须指定x_ns并通过继承的设计约束、R1稳定性、裕度及非线性无饱和/有界检查。',
        'CBAERO攻角导数是原分段风轴插值旋转后的局部斜率，升降舵用±15度中心割线；Fluent分别采用alpha+5度与De+15度单边割线。侧滑除Ma0.6外，CBAERO为0→2度、Fluent为0→5度。因此原生系数差异包含既定导数定义和气动方法差异。',
        '当前原生回代缺项时，不给出新的K_A、舵偏、J_C或高保真优劣结论，也不冻结x_b*。网格输出检查不代表网格收敛或高焓气体模型验证；15项定常系数、零动导数刚性模型和离散五工况不能替代连续飞行域或ASE验证。', '',
        '## 产物', '',
        'analysis_summary.json记录实际阶段状态；structure_exact_kriging.csv、aero_native_corrected_kriging.csv及sixdof_R1_*表在原生输入完整后生成。阶段2B增加aero_Fluent_validation.csv和经过验收的x_b_star.json。完整入口和参数见docs/ma37b_knee_backsubstitution.md。', '']
    report='knee_stage2a_report.md'
    if status=='STAGE2B_REPLAY_COMPLETE':
        report='knee_stage2b_freeze_report.md'
        lines[0]='# NSGA2_Knee 阶段2B回代与采用检查'
        lines[2]=f'当前状态：`{status}`；Fluent导入状态`{evaluation["Fluent_status"]}`；采用状态`{evaluation["freeze_status"]}`。'
    elif status=='STAGE2A_COMPLETE_FLUENT_PENDING':
        lines[2]='本地精确结构、21个CBAERO项目、冻结多保真修正与实际6DOF/R1中期回代已完成；Linux Fluent 25例已后台启动，完整高保真验收等待回传，x_b*尚未冻结。'
    if evaluation['status'].startswith(('STAGE2A','STAGE2B')) and status!='STAGE2B_REPLAY_COMPLETE':
        groups_path=OUTPUT/'results_analysis/sixdof_R1_group_comparison.csv'
        if groups_path.exists():
            with groups_path.open(encoding='utf-8-sig',newline='') as stream:group_rows=list(csv.DictReader(stream))
            lines += ['', '## 五工况综合比较', '', '| 来源 | x_ns/m | K_A | max舵偏/deg | J_C | 继承判据 |', '|---|---:|---:|---:|---:|---|']
            for row in group_rows:
                lines.append(f'| {row["source"]} | {float(row["x_ns_m"]):.12g} | {float(row["K_A"]):.8g} | {float(row["max_abs_load_elevator_deg"]):.8g} | {float(row["J_C"]):.8g} | {row["all_existing_criteria_pass"]} |')
            exact_rows=sorted((r for r in group_rows if r['source']=='Corrected_exact_structure'),key=lambda r:float(r['x_ns_m']))
            if len(exact_rows)==2:
                a,b=exact_rows
                lines += ['',f'在精确结构与冻结修正模型下，x_ns由7.350 m移至7.8816379661041145 m时，K_A由{float(a["K_A"]):.8f}变为{float(b["K_A"]):.8f}，峰值配平舵偏由{float(a["max_abs_load_elevator_deg"]):.6f}°降至{float(b["max_abs_load_elevator_deg"]):.6f}°，J_C由{float(a["J_C"]):.8f}变为{float(b["J_C"]):.8f}。后一个位置降低了舵偏需求，同时K_A稍降；这是当前刚性定常修正模型中的权衡，不能据此代替尚未完成的Knee原生Fluent回代或直接冻结最终方案。']
        lines += ['', '三份Pointwise网格均通过10壁面坐标、远场尺寸、正体积和T-Rex单元检查；每份日志保留4条原生警告，包括少量高长宽比三角形和边界恢复提示。输出完整性已通过，本轮未开展网格收敛研究。']
        structure_path=OUTPUT/'results_analysis/structure_exact_kriging.csv'
        if structure_path.exists():
            with structure_path.open(encoding='utf-8-sig',newline='') as stream:structure_rows=list(csv.DictReader(stream))
            lines += ['', '## 结构与参考量误差', '', '| 量及单位 | 精确值 | Kriging | 绝对误差 | 相对误差 |', '|---|---:|---:|---:|---:|']
            for row in structure_rows:
                lines.append(f'| {row["quantity"]} | {row["exact"]} | {row["kriging"]} | {row["absolute_error"]} | {row["relative_error"]} |')
        aero_path=OUTPUT/'results_analysis/aero_native_corrected_kriging.csv'
        if aero_path.exists():
            with aero_path.open(encoding='utf-8-sig',newline='') as stream:aero_rows=list(csv.DictReader(stream))
            lines += ['', '## 分Mach气动误差', '', '逐项75行见aero_native_corrected_kriging.csv；下表给出各Mach相对误差最大的有限项。相对误差分母为冻结修正值。', '',
                '| Ma | 系数 | 原生CBAERO | 冻结修正 | 统一参考点Kriging | 相对误差 |', '|---:|---|---:|---:|---:|---:|']
            for ma,_,_ in FLIGHTS:
                group=[r for r in aero_rows if float(r['Mach'])==ma and math.isfinite(float(r['relative_error']))]
                if group:
                    row=max(group,key=lambda r:float(r['relative_error']))
                    lines.append(f'| {ma:g} | {row["coefficient"]} | {row["native_CBAERO"]} | {row["multifidelity_corrected"]} | {row["kriging_common_reference"]} | {row["relative_error"]} |')
    if status=='STAGE2B_REPLAY_COMPLETE':lines=stage2b_report(summary,summary['fluent_import_validation'])
    (OUTPUT/'results_analysis'/report).write_text('\n'.join(lines),encoding='utf-8')
    (OUTPUT/'任务说明.txt').write_text(
        f'最终父级任务：{OUTPUT}\n旧实算物理几何{PARAMETERS} mm；新版优化代表点{summary["optimized_x"]}（前三项mm、末项m）。\n'
        f'状态{status}；采用{summary["freeze_status"]}；报告results_analysis/{report}。本次不改变气动网格或原生求解容差；本地R1沿用dt=0.002 s、15 s。\n'
        f'入口：{Path(__file__).resolve()}；MATLAB入口matlab/rigid6dof/run_knee_backsubstitution_eval.m。\n'
        f'历史结构来源：{SOURCE}/MA37B_DOE_Base_New_0/structure/structure.bdf及{SCULPTOR}工程；此前形成{VALIDATION}旧Knee几何，本次不重新生成或映射。\n'
        f'本次实际输入：{VALIDATION}/Zero/structure/results_analysis/mass_properties.json及results_analysis/NSGA2_Knee_native_aero_coefficients.xlsx→精确结构量与既有CBAERO系数。21项目状态只读核对；不将其全部原生文件称为本轮重新求解。\n'
        '新版优化MAT/CSV→当前代表点和87模型；新版fusion_models.mat→同点固定融合修正；新版predictions_and_residuals.csv的Fluent列及0/55质量JSON→同口径基准，Ma12已更新收敛来源。\n'
        f'本轮阶段{stage}；x_ns档位{summary["x_ns_m"]} m；冻结状态{summary["freeze_status"]}。evaluate只运行本机MATLAB。此前zero/fluent/server/remaining本次未参与；Fluent回传来源{FLUENT}。\n'
        f'采用文件：{summary["x_b_star_file"]}；采用记录：{summary["x_b_star"]}。\n'
        f'手动关闭FMG重算监控的只读归档：{summary["manual_monitor_evidence_files"]}；原始status及旧诊断留档，实际窗口与末步一致性见fluent_import_validation.json；未提供脚本残差日志，不作残差数值推断。\n'
        '本目录一级子目录results_analysis保存实际状态/对比/报告；evaluation_request.json指定本次输入。外部隔离Validation含Zero/De_m15/De_p15/Da_p10/FastPanel/Sculptor_source，Fluent包有MA37B_Base_Knee三几何状态及prepared_journals。\n'
        '本轮Nastran/CBAERO/Sculptor/Pointwise/Fluent/SSH均0次；不改变原生方法、网格或容差。伴随明细数值波动保留在fluent_import_validation.json。其它历史目录本次未参与。\n',encoding='utf-8')
    (OUTPUT/'results_analysis/文件说明.txt').write_text(
        f'本轮采用状态：{summary["freeze_status"]}；当前报告{report}。\n'
        'analysis_summary.json：本轮完整状态、采用记录、21项目计数、结构/网格/远端证据；knee_stage2a_report.md：历史中期报告，本轮未更新。\n'
        'candidate_from_mat.json：从优化MAT读取的精确Knee参数与模型数。server_environment.json/server_launch.json/remote_check.log：无凭据的环境、启动及检查证据。\n'
        '完成评价后：structure_exact_kriging.csv为质量kg/CG m/FRD惯量kg·m²；aero_*为无量纲系数和每rad导数，代理已统一参考点；sixdof_R1_by_condition/group_comparison为所有已评估x_ns的n_z主载荷与严格1g闭环对比。\n'
        'optimization_geometry_shift.csv：旧实算设计/新版优化代表点及差值，几何mm、x_ns为m；optimization_prediction_comparison.csv：新版87模型下旧几何/新几何的K_A及配平舵偏deg。fluent_import_validation.json：25例状态和非收敛窗口/残差/CFL诊断；knee_stage2b_freeze_report.md完整嵌入75项与五Mach同口径对比。\n'
        f'手动监控归档文件：{summary["manual_monitor_evidence_files"]}；只读复制用户提供的forces_moments.out，FRD力为N、力矩为N·m，核对连续迭代/CSV末步及200/1000步系数峰峰值。手动运行未生成脚本残差日志。\n'
        f'本轮x_b_star.json：{summary["x_b_star_file"]}；文件记录的x_ns_m：{str(summary["x_b_star"]["x_ns_m"])+" m" if summary["x_b_star"] else "无记录"}；记录固定实算几何、质量kg、离散工况与既有判据；采用状态{summary["freeze_status"]}。\n'
        'matlab_evaluation_summary.json与MAT记录评价状态和可复查模型/轨迹；x_b_star.json只在阶段2B明确指定x_ns并通过采用检查后生成。verification.json记录本轮实际测试与保护文件元数据核对；不得把脚本准备解释成原生计算完成。\n',encoding='utf-8')
    if stage=='evaluate':return summary
    (VALIDATION/'任务说明.txt').write_text(f'本任务只管理{VALIDATION}，构型NSGA2_Knee，状态{status}。\n'
        'Sculptor_source是只读原工程的本任务工作副本；Zero为零舵偏/结构与五个CBAERO项目；De_m15/De_p15/Da_p10各为独立舵偏几何与五项目；FastPanel仅Ma0.6 beta0/+5；results_analysis汇总本构型alpha_ref与15系数。\n'
        f'实际通过CBAERO {passed}/21；结构{summary["structure_status"]}；不调用Nastran。来源、顺序及总报告见{OUTPUT}/任务说明.txt。\n',encoding='utf-8')
    (VALIDATION/'results_analysis/文件说明.txt').write_text('alpha_reference.json：五组精确L=n_z mg攻角deg与质量kg/CG m/参考量；zero_native_rows.json为93原生工况；fastpanel_native.json为两侧滑点原生六分量及尾迹移动量m；NSGA2_Knee_native_aero_coefficients.xlsx/csv为FRD 15系数；coefficient_summary.json为汇总检查。文件仅在对应原生验收成功后生成。\n',encoding='utf-8')
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    stages=('zero','fluent','remaining','evaluate','server','check')
    parser.add_argument('stage',nargs='?',choices=stages)
    parser.add_argument('--stage',dest='stage_option',choices=stages,help='阶段选择，与位置参数stage二选一')
    parser.add_argument('--run',action='store_true',help='zero/remaining调用CBAERO；fluent调用Pointwise；server上传并启动Fluent；evaluate调用MATLAB')
    parser.add_argument('--fluent-coefficients',type=Path,help='阶段2B的本构型Fluent模型系数CSV或回传目录')
    parser.add_argument('--manual-monitor-evidence',action='append',default=[],metavar='CASE_ID=PATH',
                        help='仅evaluate：可重复指定手动关闭FMG重算的监控文件，核对伴随CSV末步及200/1000步窗口')
    parser.add_argument('--freeze',action='store_true',help='仅在完整Fluent输入和最终验收通过后生成x_b*采用文件')
    parser.add_argument('--freeze-xns',type=float,help='阶段2B最终采用的已评估非结构质量纵向位置m；与--freeze同时使用')
    parser.add_argument('--ssh-password-stdin',action='store_true',help='server从标准输入读取一行密码；默认终端隐藏输入')
    args=parser.parse_args(argv)
    if args.stage and args.stage_option:parser.error('位置参数stage与--stage不能同时使用')
    args.stage=args.stage_option or args.stage
    if args.stage is None:parser.error('必须指定stage或--stage')
    if args.freeze and not args.fluent_coefficients:parser.error('--freeze需要--fluent-coefficients')
    if args.freeze != (args.freeze_xns is not None):parser.error('--freeze与--freeze-xns必须同时使用')
    if args.freeze_xns is not None and (not math.isfinite(args.freeze_xns) or args.freeze_xns<=0):
        parser.error('--freeze-xns必须为有限正数，且最终须匹配本轮已评估档位')
    if args.stage!='evaluate' and (args.fluent_coefficients or args.freeze or args.manual_monitor_evidence):
        parser.error('Fluent结果、手动监控证据和冻结选项仅用于evaluate')
    if args.manual_monitor_evidence and not args.fluent_coefficients:parser.error('--manual-monitor-evidence需要--fluent-coefficients')
    if args.ssh_password_stdin and args.stage!='server':parser.error('--ssh-password-stdin仅用于server')
    if args.stage=='check' and args.run:parser.error('check不接受--run')
    if args.stage=='check':
        print(json.dumps(check_candidate(),ensure_ascii=False,indent=2));return 0
    folders=(OUTPUT/'results_analysis',) if args.stage=='evaluate' else (VALIDATION/'results_analysis',OUTPUT/'results_analysis')
    for p in folders:p.mkdir(parents=True,exist_ok=True)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if args.stage=='zero':zero(args.run)
    elif args.stage=='fluent':fluent_package(args.run)
    elif args.stage=='remaining':remaining(args.run)
    elif args.stage=='evaluate':evaluate(args.run,args.fluent_coefficients,args.freeze_xns,args.manual_monitor_evidence)
    elif args.stage=='server':server(args.ssh_password_stdin,args.run)
    return 0


if __name__=='__main__':
    failure=None
    try:
        result=main()
    except Exception as exc:
        failure=f'{type(exc).__name__}: {exc}'
        print('[失败] '+failure,file=sys.stderr)
        result=1
    stage=next((arg.split('=',1)[1] for arg in sys.argv[1:] if arg.startswith('--stage=')),
               sys.argv[sys.argv.index('--stage')+1] if '--stage' in sys.argv else sys.argv[1] if len(sys.argv)>1 else None)
    if stage and stage not in ('check','--help','-h'):
        write_stage_report(stage,failure)
    sys.exit(result)
