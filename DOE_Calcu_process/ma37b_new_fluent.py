#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从新基准实际 Low AR 参考攻角生成五个Ma的五状态 Fluent 文件；不运行 Fluent。"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import ma37b_base_workflow as base
from extract_max37b_delta_coefficients import write_book
from prepare_ma37b_base_cbaero import write_content
from Nastran.wide_mach_atmosphere import atmosphere

DEFAULT_ROOT = base.DATA_DIR/'MA37B_DOE_Base_New'
FLUENT_ROOT = base.DATA_DIR/'MA37B_Base_New_Fluent_5Mach_5states'
from prepare_ma37b_new_baseline import FLIGHTS
FLOW_TYPES = {.6:'subsonic',1.4:'supersonic',4.:'hypersonic',8.:'hypersonic',12.:'hypersonic'}
TEMPLATE_ROOT = base.DATA_DIR/'MA37B_Base_Fluent_Ma0p6_5states'
# 沿用原16个DOE序号及拟合/验证分组，几何、参考攻角、质量和工况全部重新读取。
FIT = (0,26,40,19,23,27,41,52,55,56,58,60)
VALIDATION = (32,44,22,36)
STATES = (('REF','Zero',0.,0.,0.,0.), ('ALPHA_p5','Zero',5.,0.,0.,0.),
          ('BETA_p5','Zero',0.,5.,0.,0.), ('DE_p15','De_p15',0.,0.,15.,0.),
          ('DA_p10','Da_p10',0.,0.,0.,10.))


def build_plan(shapes, trims, delta_shapes):
    zeros = {s['id']:s for s in shapes}
    controls = {(s['id'],s['delta_e'],s['delta_a']):s for s in delta_shapes}
    cases, geometries = [], []
    for sid in (*FIT,*VALIDATION):
        shape = zeros[sid]
        points = sorted(trims[sid],key=lambda p:p['mach'])
        actual = [(p['mach'],p['height_km'],p['load_factor']) for p in points]
        if actual != list(FLIGHTS):
            raise ValueError(f'外形{sid}必须完整使用本轮五个Ma/高度/n_z：{FLIGHTS}')
        use = '拟合' if sid in FIT else '独立验证'
        stage = '先导' if sid in FIT[:3] else use
        variants = {'Zero':shape,'De_p15':controls[sid,15.,0.],'Da_p10':controls[sid,0.,10.]}
        for variant, source in variants.items():
            if source['parameters'] != shape['parameters']:
                raise ValueError(f'外形{sid}/{variant}的舵偏几何参数与零舵偏不一致')
            geometries.append(dict(geometry_id=sid,variant=variant,source_cas=str(source['cas']),
                source_def=str(source['folder']/(source['name']+'.def')),
                mesh=f"{shape['name']}/{variant}/{shape['name']}_external.cas"))
        for p in points:
            state = atmosphere(p['height_km']*1000.)
            speed = p['mach']*state['speed_of_sound_m_s']
            q = .5*state['density_kg_m3']*speed**2
            if not math.isclose(q,p['q_bar']*1e5,rel_tol=1e-10):
                raise ValueError(f'外形{sid}/Ma{p["mach"]}的标准大气与CBAERO动压不一致')
            ma = format(p['mach'],'g').replace('.','p')
            for name,variant,daoa,beta,de,da in STATES:
                alpha = p['alpha_deg']+daoa
                a,b = math.radians(alpha),math.radians(beta)
                cases.append(dict(index=len(cases)+1,case_id=f'MA37B_Fluent_{sid}_Ma{ma}_{name}',geometry_id=sid,
                    state=name,sample_use=use,stage=stage,flow_type=FLOW_TYPES[p['mach']],
                    mesh=f"{shape['name']}/{variant}/{shape['name']}_external.cas",
                    source_cas=str(variants[variant]['cas']),
                    lhead_mm=shape['parameters'][0],hbody_mm=shape['parameters'][1],wbody_mm=shape['parameters'][2],
                    height_km=p['height_km'],mach=p['mach'],alpha_ref_deg=p['alpha_deg'],alpha_deg=alpha,
                    delta_alpha_deg=daoa,beta_deg=beta,delta_e_deg=de,delta_a_deg=da,
                    left_aileron_deg=da,right_aileron_deg=-da,
                    temperature_k=state['temperature_k'],pressure_pa=state['pressure_pa'],
                    density_kg_m3=state['density_kg_m3'],sound_speed_m_s=state['speed_of_sound_m_s'],
                    velocity_m_s=speed,q_pa=q,sref_m2=p['sref'],cref_m=p['cref'],bref_m=p['bref'],
                    flow_direction_basic=[math.cos(a)*math.cos(b),-math.sin(b),math.sin(a)*math.cos(b)],
                    moment_origin_basic_m=p['cg_m'],mass_kg=p['mass_kg'],load_factor=p['load_factor']))
    return cases,geometries


def sheets_for(cases, geometries, root):
    fields = ('index','case_id','geometry_id','sample_use','stage','state',
        'lhead_mm','hbody_mm','wbody_mm','height_km','mach','alpha_ref_deg','alpha_deg',
        'delta_alpha_deg','beta_deg','delta_e_deg','delta_a_deg','left_aileron_deg','right_aileron_deg',
        'temperature_k','pressure_pa','density_kg_m3','sound_speed_m_s','velocity_m_s','q_pa',
        'sref_m2','cref_m','bref_m','mass_kg','load_factor','flow_type')
    headers = ['序号','工况ID','外形序号','样本用途','执行阶段','状态类型',
        'Lhead (mm)','Hbody (mm)','Wbody (mm)','H (km)','Ma','alpha_ref (deg)','Alpha (deg)',
        'Delta_alpha (deg)','Beta (deg)','Delta_e (deg)','Delta_a (deg)','L_aileron (deg)','R_aileron (deg)',
        'T (K)','p_abs (Pa)','rho (kg/m3)','a (m/s)','V (m/s)','q (Pa)',
        'Sref (m2)','Cref (m)','Bref (m)','Mass (kg)','n_z','Flow Type',
        'ni_BASIC','nj_BASIC','nk_BASIC','Xref_BASIC (m)','Yref_BASIC (m)','Zref_BASIC (m)',
        '原CAS来源','外流场CAS相对路径 (mm)']
    rows = [[*(c[k] for k in fields),*c['flow_direction_basic'],*c['moment_origin_basic_m'],c['source_cas'],c['mesh']] for c in cases]
    notes = [
        ['范围','5个Ma/高度/n_z沿用新飞行状态；原16个DOE序号：12拟合+4独立验证；400工况/48份共用外流场网格。'],
        ['参考攻角',f'{root}/results_analysis/{root.name}_coefficients.xlsx；本轮CBAERO原生结果（Ma0.6为Low AR）按各构型结构材料质量求L=n_z*mg，不是Cm=0或Fluent配平。'],
        ['几何与质量','源CAS/DEF来自新基准与本轮舵偏目录；质量kg/CG为各构型实际结构材料自重，BASIC坐标m。'],
        ['五状态','REF；alpha_ref+5；beta+5；De+15；差动Da左+10右-10。均为单变量扰动，其它角度回到REF。'],
        ['流向','BASIC: [cos(alpha)cos(beta), -sin(beta), sin(alpha)cos(beta)]；Fluent报告变换至FRD。'],
        ['网格','源CAS为mm；Pointwise沿用PW/MA37B.glf外流场/T-Rex设置；Fluent导入缩放0.001一次。'],
        ['求解','generate只运行Pointwise与无求解的journal检查；Fluent需另在Linux运行run_fluent_batch.sh。'],
        ['状态','FLUENT_NOT_RUN；不复制旧基准网格、攻角、质量、计算结果或融合数据。']]
    return [dict(name='计算工况',headers=headers,rows=rows,
            widths=[12,40,14,16,16,18,*([17]*24),20,*([17]*6),90,85],
            numberFormats=['0','@','0','@','@','@',*(['0.000000']*24),'@',*(['0.000000']*6),'@','@']),
        dict(name='构型清单',headers=['外形序号','几何状态','原CAS来源','外流场CAS相对路径 (mm)','原DEF来源'],
            rows=[[g['geometry_id'],g['variant'],g['source_cas'],g['mesh'],g['source_def']] for g in geometries],
            widths=[15,18,100,85,100],numberFormats=['0','@','@','@','@']),
        dict(name='使用说明',headers=['项目','内容'],rows=notes,widths=[24,140])]


def prepare(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    if root.name!='MA37B_DOE_Base_New':
        raise ValueError('Fluent新基准入口只接受MA37B_DOE_Base_New，避免混用历史结果')
    base.extract(root,replace_managed=True)  # 重查当前原生完成证据和Low AR方法。
    config = base.load_config(root)
    shapes,trims = base.verified_shapes(config),base.trimmed_points(config)
    delta_root = root.with_name(root.name+'_Delta')
    if not (delta_root/'workflow_config.json').is_file():
        base.prepare_delta(root)
    dc = base.load_config(delta_root)
    if Path(dc['source_root']).resolve()!=root:
        raise ValueError('舵偏来源不是本轮新基准')
    cases,geometries = build_plan(shapes,trims,base.verified_shapes(dc))
    for g in geometries:
        for field in ('source_cas','source_def'):
            if not Path(g[field]).is_file():raise FileNotFoundError(g[field])
    (FLUENT_ROOT/'results_analysis').mkdir(parents=True,exist_ok=True)
    workbook = FLUENT_ROOT/(FLUENT_ROOT.name+'_conditions.xlsx')
    manifest = dict(source=workbook.name,base_root=str(root),delta_root=str(delta_root),
        mesh_unit='mm',coefficient_frame='FRD',alpha_source='current_CBAERO_lift_balance_by_mach',flow_types=FLOW_TYPES,
        gas_model='inherited_ideal_gas_constant_cp_Sutherland_SA',cases=cases)
    # 清单或源几何发生变化时不复用/覆盖旧网格及结果。
    write_content(FLUENT_ROOT/'cases_manifest.json',base.json_bytes(manifest))
    write_book(workbook,sheets_for(cases,geometries,root),(Path(config['doe']),Path(config['conditions'])))
    for source,target in (('ma37b_fluent_multimach.jou.in','fluent_case.jou.in'),
                          ('ma37b_fluent_multimach.py','run_fluent_batch.py'),
                          ('ma37b_fluent_multimach.sh','run_fluent_batch.sh'),
                          ('ma37b_fluent_cluster.py','run_fluent_cluster.py'),
                          ('ma37b_fluent_cluster.sh','run_fluent_cluster.sh'),
                          ('ma37b_fluent_cluster_README.md','集群运行说明.md')):
        write_content(FLUENT_ROOT/target,Path(__file__).with_name(source).read_bytes())
    write_content(FLUENT_ROOT/'运行说明.md',Path(__file__).with_name('ma37b_fluent_multimach_README.md').read_bytes())
    base.record_stage(FLUENT_ROOT,'新基准Fluent准备',[
        f'采用父级{FLUENT_ROOT}；状态CONDITIONS_READY_MESHES_PENDING；400工况/48网格；Fluent未运行。',
        f'来源{root}本轮各Ma参考攻角（Ma0.6为Low AR）及结构质量/CG；{delta_root}提供De+15/差动Da+10几何。',
        f'仅从{TEMPLATE_ROOT}继承journal模板、Linux启动器方法；旧网格、原生结果和融合数据未复用。',
        'generate后得到外流场CAS与prepared_journals中各工况.jou；预生成journal从父目录读取网格；实际求解目录由Linux启动器创建。',
        'Linux传输整个本目录，chmod +x run_fluent_batch.sh，再./run_fluent_batch.sh --check；实际启动另执行./run_fluent_batch.sh -n 8 --gui on。',
        '原启动器保留2000迭代上限、最少1000步/200步窗口/六分量绝对峰峰值2e-5停止设置；达到上限保存与监控收敛分别记录。'])
    (FLUENT_ROOT/'results_analysis/fluent_preparation.json').write_bytes(base.json_bytes(dict(
        status='CONDITIONS_READY_MESHES_PENDING',cases=len(cases),meshes=len(geometries),fluent_solver='NOT_RUN')))
    base.description(FLUENT_ROOT,'工况xlsx/manifest为本轮400状态与源CAS、实际质量/CG；Pointwise日志及analysis_summary.json检查网格；fluent_preparation.json为文件准备状态，不是Fluent求解状态。')
    return workbook,cases


def write_journals(cases):
    spec = importlib.util.spec_from_file_location('ma37b_new_fluent_runner',FLUENT_ROOT/'run_fluent_batch.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    template = (FLUENT_ROOT/'fluent_case.jou.in').read_text(encoding='utf-8')
    settings = dict(iterations=2000,min_iterations=1000,window=200,tol=2e-5,check_every=50,tui_version='24.1')
    for case in cases:
        mesh = runner.mesh_path(case)
        if not mesh.is_file():raise FileNotFoundError(mesh)
        work = mesh.parent/'prepared_journals'
        work.mkdir(exist_ok=True)
        journal = runner.make_journal(case,settings,template)
        journal = journal.replace('/file/read-case "input_mesh.cas"',f'/file/read-case "../{mesh.name}"')
        write_content(work/(runner.flight_tag(case)+'_'+case['state']+'.jou'),journal.encode('utf-8'))
    subprocess.run([sys.executable,'-B','-X','utf8',str(FLUENT_ROOT/'run_fluent_batch.py'),'--check'],check=True)
    state = dict(status='FLUENT_INPUTS_READY_NOT_RUN',cases=len(cases),meshes=len({c['mesh'] for c in cases}),
        fluent_solver='NOT_RUN',reference='CBAERO_lift_balance_by_mach',workbook=FLUENT_ROOT.name+'_conditions.xlsx')
    (FLUENT_ROOT/'results_analysis/fluent_preparation.json').write_bytes(base.json_bytes(state))
    base.record_stage(FLUENT_ROOT,'新基准Fluent准备',[
        '状态FLUENT_INPUTS_READY_NOT_RUN；Pointwise网格检查及400份prepared_journals/*.jou生成通过；Fluent未启动。',
        '来源：MA37B_DOE_Base_New本轮各Ma的L=n_z mg参考攻角、各构型质量/CG，以及新Delta舵偏几何；仅继承旧Fluent模板与启动方法。',
        '五组Ma/高度/n_z为0.6/5/1、1.4/13/1、4/29/1、8/44/0.89、12/52/0.75；16构型（12拟合+4独立验证）×五状态。参考攻角不是Cm=0或Fluent配平。',
        '输入：同目录工况xlsx与cases_manifest.json；网格为Pointwise外流场CAS/mm；journal导入时缩放0.001一次。',
        '下一步：整个目录传到Linux，chmod +x run_fluent_batch.sh；无参数启动可选Ma并运行/提取；命令行用--mach 0.6 4或--all-mach，--extract-only仅提取。',
        '继承启动器设置：迭代上限2000，最少1000步、200步窗口、六分量绝对峰峰值2e-5；达到上限保存与监控收敛分开记录。'])
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','generate'))
    parser.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    args=parser.parse_args(argv)
    try:
        workbook,cases=prepare(args.root)
        if args.action=='generate':
            mesher=Path(__file__).with_name('prepare_ma37b_fluent_meshes.py')
            subprocess.run([sys.executable,'-B','-X','utf8',str(mesher),'--workbook',str(workbook),'--run'],check=True)
            write_journals(cases)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        if (FLUENT_ROOT/'results_analysis').is_dir():
            (FLUENT_ROOT/'results_analysis/fluent_preparation.json').write_bytes(base.json_bytes(dict(
                status=('PREPARATION_FAILED' if (FLUENT_ROOT/'cases_manifest.json').exists() else 'WAITING_CBAERO_REFERENCE_ANGLES'),
                fluent_solver='NOT_RUN',intended_cases=400,intended_meshes=48,error=str(exc))))
        print(f'[错误] 新基准Fluent准备停止：{exc}',file=sys.stderr,flush=True)
        return 1


if __name__=='__main__':
    sys.exit(main())
