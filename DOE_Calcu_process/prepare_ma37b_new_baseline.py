#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare the new MA37B body-design DOE, structures, mass properties and CBAERO inputs.
All actions are preparation/postprocessing only. Aerodynamic solvers are launched by the user's BAT.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import ma37b_base_workflow as base
import batch_max37b_cbaero as batch
from extract_max37b_delta_coefficients import write_book
from prepare_ma37b_base_cbaero import write_content, check_content

ROOT = base.DATA_DIR/'MA37B_DOE_Base_New'
FLIGHTS = ((.6, 5., 1.), (1.4, 13., 1.), (4., 29., 1.), (8., 44., .89), (12., 52., .75))
OLD_HEIGHTS = {0.6: 10., 1.4: 15., 4.: 30., 8.: 40., 12.: 50.}
FP_ROOT = base.DATA_DIR/'MA37B_Base_New_FastPanel_Beta_Ma0p6'


def preserve_previous_inputs():
    old = base.DATA_DIR/'MA37B_DOE_Base'
    copied = {}
    for name in ('MA37B_DOE_Base.xlsx', 'MA37B_DOE_Base_conditions.xlsx'):
        source, target = base.DATA_DIR/name, old/name
        if source.is_file():
            check_content(target, source.read_bytes())
            if not target.exists():
                shutil.copy2(source, target)
            copied[str(source.resolve())] = str(target.resolve())
    for root in (old, base.DATA_DIR/'MA37B_DOE_Base_Delta'):
        path = root/'workflow_config.json'
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf-8'))
            for field in ('doe', 'conditions'):
                data[field] = copied.get(str(Path(data[field]).resolve()), data[field])
            batch.atomic_write(path, base.json_bytes(data))
    previous = base.DATA_DIR/'MA37B_Base_AeroCoefficients.xlsx'
    historical = old/'results_analysis'/previous.name
    if previous.is_file():
        check_content(historical, previous.read_bytes())
        if not historical.exists():
            shutil.copy2(previous, historical)
        previous.unlink()
    hp = base.DATA_DIR/'MA37B_Base_FastPanel_Beta_Ma0p6/workflow_config.json'
    if hp.is_file():
        data = json.loads(hp.read_text(encoding='utf-8'))
        data['output'] = str(historical)
        batch.atomic_write(hp, base.json_bytes(data))
    for source in copied:
        Path(source).unlink()
    base.record_stage(old, '历史基准来源位置', [
        '本目录保留旧基准全部原生结果；本次不参与新基准计算。',
        '旧DOE/工况表已移到本目录同名文件，旧汇总表位于results_analysis/MA37B_Base_AeroCoefficients.xlsx。',
        '旧流程配置仅更新已搬移输入/输出的路径；网格、方法、原生结果未改变。'])


def record_current_state(root, state, summary=None):
    root=Path(root).resolve()
    report=base.DATA_DIR/'results_analysis'
    report.mkdir(exist_ok=True)
    target=report/'ma37b_base_aero_summary.json'
    historical=base.DATA_DIR/'MA37B_DOE_Base/results_analysis/ma37b_base_aero_summary.json'
    if target.is_file() and not historical.exists():
        historical.parent.mkdir(exist_ok=True)
        shutil.copy2(target,historical)
    value=dict(stage='MA37B_NEW_BASELINE_PREPARATION',state=state,base_root=str(root),
        aerodynamic_solver_status='NOT_RUN',structural_solver_status='NOT_RUN',
        output=str(base.DATA_DIR/'MA37B_Base_AeroCoefficients.xlsx'),
        final_coefficients_status='WAITING_FOR_NEW_NATIVE_RESULTS',
        mass_definition='per_shape_structural_material_self_weight')
    if summary:value.update(summary)
    batch.atomic_write(target,base.json_bytes(value))
    base.record_stage(base.DATA_DIR,'当前新基准采用',[
        f'当前采用父级：{root}；状态：{state}；本次CBAERO与MSC Nastran未求解。',
        ('最终气动系数已由本轮零舵偏、舵偏和Fast Panel原生结果提取；输出检查通过，工程精度限制保留。' if state=='DATA_GENERATED_WITH_LIMITATIONS' else '原生求解由用户点击本轮目录run_cbaero_batch.bat；最终气动系数等待本轮零舵偏、舵偏和Fast Panel结果。'),
        '来源sculptor/MA37B_Base_New；DOE为MA37B_DOE_Base.xlsx；工况为MA37B_DOE_Base_conditions.xlsx；新飞行状态为MA37B_Base_flight_points.xlsx。',
        '每构型structure/structure.bdf与results_analysis/mass_properties.json提供本次结构材料质量、BASIC质心与惯量；不视为模态/刚度求解通过。',
        '旧MA37B_DOE_Base、旧Delta、FastPanel、Fluent/fusion及结构/ASE目录本次未参与。旧基准DOE/工况表位于旧根目录，旧汇总及摘要位于旧results_analysis。',
        '五组Ma-km/n_z为0.6-5/1、1.4-13/1、4-29/1、8-44/0.89、12-52/0.75；详细顺序见run_Base_DOE_Prepare_README.md。'])

    task_path=base.DATA_DIR/'任务说明.txt'
    task_text=task_path.read_text(encoding='utf-8')
    begin=task_text.index('【气动准备：当前新基准采用】')
    end=task_text.index('【气动准备：当前新基准采用结束】',begin)+len('【气动准备：当前新基准采用结束】')
    current=task_text[begin:end]
    task_path.write_text(current+'\n\n'+(task_text[:begin]+task_text[end:]).strip()+'\n',encoding='utf-8')


def new_config(root=ROOT):
    root = Path(root).resolve()
    config = base.base_config(root, base.DATA_DIR/'sculptor/MA37B_Base_New', 60, 42,
                              base.DEFAULT_MASS_KG, base.DEFAULT_CG_M)
    config.update(mass_kg=None,cg_basic_m=None,mass_scope='per_shape_structure_properties',
        doe=str(base.DATA_DIR/'MA37B_DOE_Base.xlsx'),
        conditions=str(base.DATA_DIR/'MA37B_DOE_Base_conditions.xlsx'),
        flight_points=str(base.DATA_DIR/'MA37B_Base_flight_points.xlsx'),
        structure_config=str(root/'structure_config.json'), structure_workers=8,
        structure_method='sculptor_cubic_body_map',
        mass_definition='per_shape_structural_material_self_weight',
        templates_by_mach={str(ma): str(base.DEFAULT_ROOT/(base.DEFAULT_ROOT.name+'_0')/'CBAERO'/base.project_tag(OLD_HEIGHTS[ma], ma)/(base.DEFAULT_ROOT.name+'_0_'+base.project_tag(OLD_HEIGHTS[ma], ma)+'.cbaero')) for ma, _, _ in FLIGHTS})
    return config


def prepare(root=ROOT):
    config = new_config(root)
    root = Path(config['root'])
    if not (root/'workflow_config.json').exists():
        preserve_previous_inputs()
    root.mkdir(parents=True, exist_ok=True)
    points = [[height, ma, '0,5,10,15,20' if ma < 4 else '0,5,10,15,20,30,40', '0,2,5', nz] for ma, height, nz in FLIGHTS]
    write_book(Path(config['flight_points']), [dict(name='Sheet1',headers=['H(Km)','Ma','alpha(deg)','beta(deg)','n_z'],rows=points,widths=[15,12,40,22,14],numberFormats=['0','0.0#','@','@','0.00'])], ())
    structure = json.loads((base.Path(__file__).resolve().parents[1]/'project_config_BG_test_internal_structure.json').read_text(encoding='utf-8'))
    first = root/(root.name+'_0')
    structure.update(input_mesh=str(first/(first.name+'.msh')),output_dir=str(first/'structure'),
        structure_input_dat='',aero_aoa_cases=[],caero_mesh_convergence_enabled=False,
        sol101_enabled=False,sol103_enabled=True,sol144_enabled=False,sol145_enabled=False,
        nastran_cleanup_previous_results=False,export_csv=False)
    structure_path = Path(config['structure_config'])
    if structure_path.exists():
        if json.loads(structure_path.read_text(encoding='utf-8')) != structure:
            raise ValueError('已有结构配置的实际字段与本次不同，未覆盖')
    else:
        write_content(structure_path, base.json_bytes(structure))
    prepare_fp_reference(root)
    record_current_state(root, "PREPARING")
    summary = base.prepare(config)
    base.pending_delta(root)
    from ma37b_new_pipeline import install
    install(root)
    write_content(root/'run_prepare_fastpanel_beta.bat', launcher('prepare-beta', root))
    base.record_stage(root, '新基准采用说明', [
        f'最终采用父级：{root}；状态PREPARED_NOT_RUN；CBAERO与MSC Nastran求解器均未调用。',
        '来源：sculptor/MA37B_Base_New原工程；旧MA37B_DOE_Base原生数据本次未参与。',
        '结构：新0号调用当前蒙皮/内部梁板生成器；其余采用本原生Sculptor三次机身场映射同一布局，GRID/EID/PID和连接身份保持，材料/板厚/截面不变，按实际新几何和密度重积分质量/CG，不冻结逐单元质量。',
        '工况表CG列为本构型实际BASIC质心m；新增Mass (kg)、n_z。BDF和质量摘要位于每个编号目录的structure及其results_analysis。',
        '高度为位势高度km，沿用US1976；Ma-km/n_z：0.6-5/1，1.4-13/1，4-29/1，8-44/0.89，12-52/0.75。',
        '参考攻角按q*Sref*CL=n_z*mass*g逐构型求唯一有界交点；不是Cm=0与升降舵联合配平。',
        'Ma0.6纵向沿用Low AR；其参考攻角须等待本批零舵偏结果，之后准备Fast Panel beta0/+5；不复用旧基准侧滑数值。',
        '顺序：run_cbaero_batch.bat -> run_extract_coef.bat -> run_prepare_delta.bat及run_prepare_fastpanel_beta.bat -> 各自求解/提取 -> 父级run_Base_AeroCoef.bat。',
        '旧Delta、旧FastPanel、旧Fluent/fusion及全部结构/ASE历史目录本次未参与；新结构只做输入/质量检查，未做模态或刚度验证。'])
    summary.update(mass_kg=None,cg_basic_m=None,mass_definition=config['mass_definition'],structure_method=config['structure_method'], load_factors_by_mach={str(ma):nz for ma,_,nz in FLIGHTS})
    masses = [base.shape_mass(config,s)[0] for s in base.verified_shapes(config)]
    summary['mass_range_kg'] = [min(masses),max(masses)]
    import csv
    with (root/'results_analysis/structure_mass_properties.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['shape_id',*base.BODY_COLUMNS,'mass_kg','cg_x_m','cg_y_m','cg_z_m','Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2','bdf'])
        for shape in base.verified_shapes(config):
            state=json.loads((shape['folder']/'structure/results_analysis/mass_properties.json').read_text(encoding='utf-8'))
            writer.writerow([shape['id'],*shape['parameters'],state['mass_kg'],*state['cg_m'],*state['inertia_cg_components_kg_m2'],str(Path(state['bdf']).relative_to(root))])
    base.description(root,'structure_mass_properties.csv按构型汇总本轮结构材料自重kg、BASIC质心m、质心惯量kg·m²和唯一BDF路径；不是飞行器燃油/设备总质量预算。')
    batch.atomic_write(root/'results_analysis/workflow_summary.json', base.json_bytes(summary))
    record_current_state(root, 'PREPARED_NOT_RUN', summary)
    return summary


def launcher(action, root):
    return ('\r\n'.join(['@echo off','chcp 65001 >nul','setlocal',
        f'"{sys.executable}" -B -X utf8 "{Path(__file__).resolve()}" {action} --root "{root}"',
        'set "exitCode=%errorlevel%"','if not "%exitCode%"=="0" echo 未完成，错误码：%exitCode%',
        'if /i not "%~1"=="--no-pause" pause','exit /b %exitCode%',''])).encode('utf-8')


def prepare_fp_reference(root):
    import ma37b_lowar_fastpanel_beta as fp
    reference = Path(root)/'FastPanel_reference/reference.stp'
    if reference.is_file():
        return batch.load_template(reference)
    template = batch.load_template(fp.REFERENCE)
    project = dict(input=reference.with_suffix('.cbaero'))
    reference.parent.mkdir(parents=True, exist_ok=True)
    write_content(reference.with_suffix('.msh'), fp.REFERENCE.with_suffix('.msh').read_bytes())
    batch.prepare_text(project, template)
    return batch.load_template(reference)


def prepare_beta(root):
    import ma37b_lowar_fastpanel_beta as fp
    root = Path(root).resolve()
    config = base.load_config(root)
    if not config.get('structure_config'):
        raise ValueError('新侧滑流程需要逐构型结构质量配置')
    base.extract(root, replace_managed=True)
    shapes = base.verified_shapes(config)
    trims = base.trimmed_points(config)
    template = prepare_fp_reference(root)
    source = fp.mesh_points(template['source'].with_suffix('.msh'))
    text = template['data']['.stp'].decode('ascii')
    if 'LowSpeedMethod: 1' not in text:
        raise ValueError('参考设置不是Fast Panel')
    points = []
    for shape in shapes:
        point = next(p for p in trims[shape['id']] if p['mach'] == .6)
        tag = base.project_tag(point['height_km'], point['mach'])
        original = shape['folder']/'CBAERO'/tag/(shape['name']+'_'+tag+'.cbaero')
        path = FP_ROOT/shape['name']/(shape['name']+'_'+tag+'_beta.cbaero')
        path.parent.mkdir(parents=True, exist_ok=True)
        control = fp.replace_axis(original.read_text(encoding='ascii'), 'Angle of Attack', [point['alpha_deg']])
        control = fp.replace_axis(control, 'Angle of SideSlip', [0.,5.])
        write_content(path, control.encode('ascii'))
        write_content(path.with_suffix('.msh'), shape['msh'].read_bytes())
        if batch.mesh_signature(path.with_suffix('.msh')) != template['signature']:
            raise ValueError('新网格与Fast Panel参考拓扑不同')
        setup, movement = fp.mapped_wakes(text, source, fp.mesh_points(path.with_suffix('.msh')))
        own = dict(template, data=dict(template['data'], **{'.stp': setup.encode('ascii')}))
        refs, axes = batch.read_control(path)
        project = dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes)
        batch.prepare_text(project, own)
        points.append(dict(id=shape['id'],project=path.relative_to(FP_ROOT).as_posix(),alpha_deg=point['alpha_deg'],
            beta_deg=[0.,5.],q_bar=point['q_bar'],mass_kg=point['mass_kg'],cg_basic_m=point['cg_m'],
            wake_anchor_max_movement_m=movement))
    workflow = dict(stage=fp.STAGE, root=str(FP_ROOT), base_root=str(root),
        source_book=str(root/'results_analysis'/(root.name+'_coefficients.xlsx')),
        output=str(base.DATA_DIR/'MA37B_Base_AeroCoefficients.xlsx'),reference_setup=str(template['source']),
        beta_step_deg=5.,points=points,mass_definition='per_shape_structural_material_self_weight')
    write_content(FP_ROOT/'workflow_config.json', base.json_bytes(workflow))
    write_content(FP_ROOT/'run_cbaero_batch.bat', launcher('run-beta', root))
    _, records = fp.projects_and_records(FP_ROOT)
    if not (FP_ROOT/'results_analysis/analysis_summary.json').is_file():
        fp.save_state(FP_ROOT, records, 'PREPARED_NOT_RUN')
    base.record_stage(FP_ROOT,'新基准Fast Panel侧滑准备',[
        f'状态PREPARED_NOT_RUN；{len(shapes)}构型/{len(points)*2}工况；采用{FP_ROOT}。',
        '本次只准备；参考攻角来自本轮Low AR按各构型质量/质心和Ma0.6 n_z=1的结果；旧基准数值未参与。',
        '尾迹按参考6边/360节点/348三角形与同拓扑网格映射锚点；各自beta0/+5作增量，负beta仅对称假设。',
        'run_cbaero_batch.bat由用户启动；所需24表/ADB/正常退出检查与工程精度验证分开。'])
    base.description(FP_ROOT,'analysis_summary.json记录原生任务状态；本次没有启动求解。')
    return workflow


def finish(root):
    import csv
    import math
    import re
    import ma37b_lowar_fastpanel_beta as fp
    import build_max37b_aero_coefficients as model
    root = Path(root).resolve()
    config = base.load_config(root)
    zero = base.extract(root, replace_managed=True)
    delta_root = root.with_name(root.name+'_Delta')
    if not (delta_root/'workflow_config.json').is_file():
        raise ValueError(f'请先点击{root}/run_prepare_delta.bat，完成新舵偏项目求解后再提取')
    delta = base.extract(delta_root, replace_managed=True)
    delta_config = base.load_config(delta_root)
    prepare_beta(root)
    projects, records = fp.projects_and_records(FP_ROOT)
    if len(projects) != config['samples']+1 or any(r['state'] != 'OUTPUT_CHECKS_PASSED' for r in records):
        raise ValueError(f'Fast Panel侧滑尚未完成；请点击{FP_ROOT}/run_cbaero_batch.bat，完成后重新运行本脚本')
    shapes, _, points = model.read_base_inputs(root, delta_root, Path(config['doe']),
        Path(config['conditions']), Path(delta_config['conditions']))
    headers = base.condition_headers(config)
    zero_rows, residual0 = model.checked_rows(zero,Path(config['conditions']),shapes,base.BODY_COLUMNS,headers)
    delta_rows, residual1 = model.checked_rows(delta,Path(delta_config['conditions']),shapes,base.BODY_COLUMNS,headers)
    sheets, summary = model.make_sheets(zero_rows,delta_rows,shapes,points,zero,delta,
        base.BODY_COLUMNS,headers,model.BASE_IDENTIFIER,'逐构型structure.bdf/质量摘要与飞行状态表')
    references = {int(r['外形序号']):r for r in fp.table(sheets,'参考点系数') if r['Ma']==.6}
    derivatives, samples, nonfinite = {}, [], 0
    for project, record in zip(projects,records):
        batch.verify_reusable_result(project,record)
        low = references[record['id']]
        for key,field in (('Sref','Sref (m2)'),('Cref','Cref (m)'),('Bref','Bref (m)'),
                          ('X_cg','Xref_A (m)'),('Y_cg','Yref_A (m)'),('Z_cg','Zref_A (m)')):
            if not math.isclose(project['references'][key],low[field],rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError(f'Fast Panel与本轮Low AR参考量不一致：{record["id"]}/{key}')
        if not base.same_value(record['alpha_deg'][0],low['alpha_trim (deg)']):
            raise ValueError('Fast Panel攻角不是本轮Low AR参考攻角')
        f0,f5 = fp.native_values(project)
        slopes,_ = fp.combined_beta([low[c] for c in model.MODEL_COEFFICIENTS],f0,f5,low['alpha_trim (deg)'])
        derivatives[record['id']] = slopes
        diagnostic = ' '.join(project['input'].with_suffix('.'+c+'.dat').read_text(encoding='ascii') for c in ('CLtrefftz','CDtrefftz'))
        nonfinite += int(bool(re.search(r'\b(?:nan|inf(?:inity)?)\b',diagnostic,re.I)))
        samples.append([record['id'],low['alpha_trim (deg)'],5.,*[v[c] for c in ('CFy','CMx','CMz') for v in (f0,f5)],
            *[slopes[model.MODEL_COEFFICIENTS.index(c)] for c in ('CY','Cl','Cn')],record['project']])
    fp.update_sheets(sheets,derivatives,dict(source_book=zero))
    notes = next(s for s in sheets if s['name']=='数据说明')
    for row in notes['rows']:
        if row[0]=='来源零舵偏': row[1]=str(zero)
        elif row[0]=='来源舵偏': row[1]=str(delta)
        elif row[0]=='侧滑斜率': row[1]=f'Ma0.6在自身Low AR参考攻角采用FP beta0/+5差分；其它Ma保持0→2deg；每rad。原值/差分见{FP_ROOT}/results_analysis/beta_derivatives.csv'
        elif row[0]=='质量提示': row[1]=f'负CD保持原值；Fast Panel有{nonfinite}/{len(projects)}个项目的Trefftz远场量非有限，未使用；所用表面积分系数和压力有限。未独立验证工程精度。'
    output = base.DATA_DIR/'MA37B_Base_AeroCoefficients.xlsx'
    model.save_workbook(output,sheets,(zero,delta,Path(config['doe']),Path(config['conditions']),Path(delta_config['conditions'])),replace_managed=True,identifier=model.BASE_IDENTIFIER)
    report = FP_ROOT/'results_analysis'
    report.mkdir(exist_ok=True)
    with (report/'beta_derivatives.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['shape_id','alpha_ref_deg','beta_step_deg','CFy_beta0','CFy_beta5','CMx_beta0','CMx_beta5','CMz_beta0','CMz_beta5','CY_beta_per_rad','Cl_beta_per_rad','Cn_beta_per_rad','native_project'])
        writer.writerows(samples)
    summary.update(output=str(output),zero_source=str(zero),delta_source=str(delta),base_root=str(root),
        fast_panel_root=str(FP_ROOT),blank_model_beta_derivatives=0,ma0p6_hybrid_points=len(projects),
        fast_panel_native_conditions=2*len(projects),trefftz_nonfinite_projects=nonfinite,
        max_native_wind_body_residual=max(residual0,residual1))
    record_current_state(root,'DATA_GENERATED_WITH_LIMITATIONS',dict(summary,
        aerodynamic_solver_status='OUTPUT_CHECKS_PASSED_SOURCE_RESULTS',final_coefficients_status='GENERATED_WITH_LIMITATIONS'))
    description=base.DATA_DIR/'results_analysis/文件说明.txt'
    previous=description.read_text(encoding='utf-8') if description.exists() else ''
    lines=[line for line in previous.splitlines() if not line.startswith('MA37B基准构型气动数据：')]
    lines.append('MA37B基准构型气动数据：'+str(output)+'；本轮逐构型结构材料质量/CG与工况n_z；Ma0.6 Low AR基准+FP beta0/+5增量；摘要ma37b_base_aero_summary.json。')
    description.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    base.description(FP_ROOT,'beta_derivatives.csv为本轮各构型侧滑原值与每rad差分；只由已检查的本轮原生结果生成。')
    print(f'[完成] 新基准{summary["reference_points"]}参考点；{output}',flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','prepare-beta','run-beta','finish','install-launchers'))
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.action == 'install-launchers':
            from ma37b_new_pipeline import install
            install(args.root)
        elif args.action == 'prepare':
            prepare(args.root)
        elif args.action == 'prepare-beta':
            prepare_beta(args.root)
        elif args.action == 'run-beta':
            import ma37b_lowar_fastpanel_beta as fp
            prepare_beta(args.root)
            fp.run_all(FP_ROOT)
        else:
            finish(args.root)
    except Exception as error:
        if args.action == 'prepare':
            record_current_state(args.root,'PREPARATION_FAILED',dict(error=str(error)))
        print(f'[错误] 新基准流程停止：{error}',file=sys.stderr,flush=True)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
