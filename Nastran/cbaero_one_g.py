"""Prescribed normal-load-factor trim with native CAERO alpha/control operators."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran.cbaero_hybrid_native import write_external_mesh,write_job,write_trim,preserve_identical_inputs
from Nastran.output_layout import describe_task_directory,write_result_text
from Nastran.sol144_results import print_half_width,write_csv


def validate_trim_mode(options):
    if options.get('trim_reference_method','point') not in ('point','fuselage_area_mean'):
        raise ValueError('Unknown trim_reference_method.')
    mode=options.get('trim_mode','fixed_alpha')
    if mode not in ('fixed_alpha','fixed_load_factor'):
        raise ValueError('Unknown hybrid trim_mode: '+mode)
    if mode=='fixed_load_factor':
        target=options.get('target_upward_load_factor')
        if options.get('control_effect_source')!='caero' or not isinstance(target,(int,float)) or not np.isfinite(target):
            raise ValueError('Fixed load factor requires CAERO operators and a finite prescribed load factor.')


def check_trim_state(values,rows,target):
    statuses={r['label']:r['state'] for r in rows}
    if any(statuses.get(k)!='FREE' for k in ('ANGLEA','ELEV')) or any(
            statuses.get(k)!='FIXED' for k in ('URDD3','PITCH','URDD5')):
        raise ValueError('Wrong free / fixed variables in prescribed-load-factor trim.')
    if abs(values['URDD3']+target)>1e-8 or abs(values['PITCH'])>1e-10 or abs(values['URDD5'])>1e-10:
        raise ValueError('Native prescribed load factor / pitch conditions are inconsistent.')


def decompose_loads(f0,fa,fd,actual,values,rows):
    if fa is None or not np.isfinite([f0,fa,fd,actual]).all():
        raise ValueError('Missing or non-finite alpha/control load operators.')
    alpha=fa*values['ANGLEA'];delta=fd*values['ELEV']
    remainder=actual-f0-alpha-delta
    scale=max(np.linalg.norm(actual),1.)
    precision={r['label']:print_half_width(r['raw_value']) for r in rows}
    allowed=3e-6+(np.linalg.norm(fa)*precision['ANGLEA']+np.linalg.norm(fd)*precision['ELEV'])/scale
    error=float(np.linalg.norm(remainder)/scale)
    if error>allowed:
        raise ValueError('Native rigid loads disagree with both printed angles and their load distributions.')
    return dict(cbaero_baseline=f0,caero_alpha_increment=alpha,caero_control_increment=delta,
                rigid_reconstruction_residual=remainder),dict(rigid_reconstruction_relative_error=error,
                rigid_reconstruction_allowed=allowed,alpha_print_half_width_rad=precision['ANGLEA'],
                elevator_print_half_width_rad=precision['ELEV'])


def coefficient_vector(forces,q,reference,alpha,frame):
    cref,bref,sref=reference
    value=np.asarray(forces,dtype=float)
    if frame=='BODY':
        return value/(q*sref*np.array([-1.,1.,-1.,-bref,cref,-bref]))
    c,s=np.cos(alpha),np.sin(alpha)
    wind=np.array([value[0]*c+value[2]*s,value[1],value[2]*c-value[0]*s,
                   value[3]*c+value[5]*s,value[4],value[5]*c-value[3]*s])
    return wind/(q*sref*np.array([1.,1.,1.,bref,cref,bref]))


def add_coefficients(rows,forces,q,reference,alpha):
    labels={'BODY':('CX','CY','CZ','CMX','CMY','CMZ'),
            'WIND':('CD','CY-WIND','CL','CM-ROLL','CM-PITCH','CM-YAW')}
    for row in rows:
        frame=row['coordinate_system'];index=labels[frame].index(row['coefficient'])
        for state,key in (('rigid','rigid'),('elastic_increment','elastic_increment'),('elastic_total','total')):
            expected=coefficient_vector(forces[key],q,reference,alpha,frame)[index]
            tolerance=2e-8+2*print_half_width(row[state+'_raw'])
            if abs(row[state]-expected)>tolerance:
                raise ValueError('Native coefficient frame / load reconstruction mismatch: '+str(row))
            row['native_'+state]=row[state]
            row[state]=expected
        for key in ('cbaero_baseline','caero_alpha_increment','caero_control_increment','rigid_reconstruction_residual'):
            row[key]=coefficient_vector(forces[key],q,reference,alpha,frame)[index]
        row['same_deflection_rigid']=row['rigid']
        row['wind_alpha_deg']=float(np.rad2deg(alpha)) if frame=='WIND' else ''
        if frame=='WIND':row['native_wind_reference']='TRIM_ALPHA'


def pilot(config,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    saved=root/'results_analysis/analysis_summary.json'
    write_result_text(saved,json.dumps(dict(status='RUNNING')),encoding='utf-8')
    try:
        return _pilot(config,root)
    except Exception as exc:
        write_result_text(saved,json.dumps(dict(status='FAIL',error=str(exc)),ensure_ascii=False),encoding='utf-8')
        raise


def _pilot(config,root):
    from Nastran.cbaero_hybrid_native import prepare_pilot
    from Nastran.cbaero_hybrid_run import native_loads,trim_values,six_resultant,solve_or_reuse,read_case
    from Nastran.cbaero_control import read_unit_case
    from Nastran.structure_trim import _read_structure
    from Nastran.structure_sections import _model_mass
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with preserve_identical_inputs([root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf']):
        local,_,surface,f0,_=prepare_pilot(config,root)
    local.sol144_aesmeth=None;local.sol144_iter_parameter_override=False
    model=_read_structure(root/'structure.bdf');mass=_model_mass(model)
    bases=[]
    for label,a,d in (('alpha',.03,0.),('elevator',0.,.03)):
        directory=root/f'internal_unit_{label}';directory.mkdir(exist_ok=True)
        write_trim(directory/'trim.bdf',config.q_inf,alpha=a,delta=d,aeqr=0.,free_pitch_acceleration=True)
        job=write_job(local,directory,root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',directory/'trim.bdf')
        solve_or_reuse(job,[root/'structure.bdf',root/'caero.bdf'])
        load=read_unit_case(directory,model,mass,float(np.rad2deg(.03)),
            variable='ANGLEA' if label=='alpha' else 'ELEV')/.03
        if np.max(abs(load[:,3:]))>1e-6:raise ValueError('Pilot has unexpected nodal moments.')
        bases.append(load[:,:3])
    xyz=np.array([model.nodes[n].xyz for n in sorted(model.nodes)])
    columns=[six_resultant(xyz,np.column_stack((base,np.zeros_like(base))),mass['cg_m']) for base in bases]
    matrix=np.array([[c[2],c[4]] for c in columns]).T
    if np.linalg.matrix_rank(matrix)!=2:raise ValueError('Pilot alpha/elevator trim is not unique.')
    expected=np.linalg.solve(matrix,[mass['mass_kg']*9.80665,0.])
    coords=[['CORD2R',1,0,.75,0.,0.,.75,0.,-1.,-.25,0.,0.],
            ['CORD2R',2,0,.75,0.,0.,.75,0.,1.,1.75,0.,0.]]
    rigid=root/'one_g_rigid';rigid.mkdir(exist_ok=True)
    write_external_mesh(rigid/'aero.bdf',surface,surface.node_ids,surface.region_ids,
        ['AEROS',0,1,1.5,4.,6.],coords,2,np.zeros_like(f0),bases[1],config.q_inf,falpha=bases[0])
    records=[];native={}
    for name,external,aeqr in (('one_g_rigid',True,0.),('one_g_aeqr0',False,0.),
                               ('one_g_internal',False,1.),('one_g_matched',False,1.)):
        directory=root/name;directory.mkdir(exist_ok=True)
        write_trim(directory/'trim.bdf',config.q_inf,alpha=None,upward_load_factor=1.,aeqr=aeqr)
        database=None if external or name=='one_g_internal' else rigid/'main_sol144.MASTER'
        job=write_job(local,directory,root/'structure.bdf',root/'constraints.bdf',
            rigid/'aero.bdf' if external else root/'caero.bdf',directory/'trim.bdf',rigid=external,rigid_database=database,
            export_panel_results=external or aeqr!=0.)
        reused=solve_or_reuse(job,[root/'structure.bdf',rigid/'aero.bdf']+([database] if database else []))
        read_case(job,directory,model,SimpleNamespace(aeros_reference_values=(1.5,4.,6.)),
            mass,surface.node_ids,np.zeros_like(f0),bases[1],falpha=bases[0])
        values,rows=trim_values((directory/'main_sol144.f06').read_text(errors='replace'))
        check_trim_state(values,rows,1.)
        loads=native_loads(directory,25)
        total=loads['PRG']+loads['PERG']
        nz=six_resultant(xyz,total,mass['cg_m'])[2]/(mass['mass_kg']*9.80665)
        if abs(nz-1.)>1e-5:raise ValueError('Pilot load factor sign / scaling failed.')
        native[name]=(values,loads)
        record=dict(status='PASS',directory=str(directory),reused_native=reused,upward_load_factor=nz,trim=values)
        describe_task_directory(directory,'1g符号、刚性退化与同攻角／舵效算子复现核对。',state=record)
        records.append(record)
    for name in ('one_g_rigid','one_g_aeqr0'):
        if not np.allclose([native[name][0][k] for k in ('ANGLEA','ELEV')],expected,rtol=2e-5,atol=1e-7):
            raise ValueError('Pilot does not reproduce the unique rigid 1g solution.')
    for key in ('ANGLEA','ELEV'):
        if not np.isclose(native['one_g_internal'][0][key],native['one_g_matched'][0][key],rtol=2e-5,atol=1e-7):
            raise ValueError('Pilot identical-operator 1g trim differs.')
    for key in ('PRG','PERG'):
        a,b=native['one_g_internal'][1][key],native['one_g_matched'][1][key]
        if np.linalg.norm(a-b)>2e-5*max(np.linalg.norm(a),1.):raise ValueError('Pilot 1g load operators counted incorrectly.')
    result=dict(status='PASS',cases=records,rigid_expected_alpha_elevator_rad=expected.tolist(),
        trim_matrix_condition=float(np.linalg.cond(matrix)),checks=['ONE_G_SIGN','UNIQUE_TRIM','AEQR_ZERO','IDENTICAL_OPERATORS'])
    if config.sol144_cbaero_hybrid.get('trim_reference_method')=='fuselage_area_mean':
        result['reference_checks']=pilot_reference_check(local,root,model,mass,surface,bases,coords)
        result['checks']+=['NATIVE_MIRROR_DISPLACEMENT','ASYMMETRIC_RESPONSE_RETAINED','MEAN_REFERENCE_MPC']
    write_result_text(root/'results_analysis/analysis_summary.json',json.dumps(result,indent=2),encoding='utf-8')
    return result


def pilot_reference_check(config,root,model,mass,surface,bases,coords):
    from scipy.spatial import cKDTree
    from Nastran.cbaero_hybrid_run import read_case,solve_or_reuse
    from Nastran.structure_native import _op2
    from Nastran.trim_mean_reference import displacement_reference
    xyz=np.array([model.nodes[n].xyz for n in sorted(model.nodes)])
    mirrored=xyz*np.array([1.,-1.,1.])
    distance,partners=cKDTree(xyz).query(mirrored)
    if max(distance)>1e-12:raise ValueError('Pilot structural nodes are not strictly mirrored.')
    def measure(directory):
        table=next(iter(_op2(directory/'main_sol144.op2',['displacements']).displacements.values()))
        ref=displacement_reference(model,mass['cg_m'],table,constraints=root/'constraints.bdf',skin_pid=1)
        positions={int(n):i for i,(n,kind) in enumerate(table.node_gridtype) if int(kind)==1}
        uz=np.array([table.data[0,positions[n],2] for n in sorted(model.nodes)])
        return uz,dict(ref,mirror_difference_rms_m=float(np.sqrt(np.mean((uz-uz[partners])**2))))
    symmetric,reference=measure(root/'one_g_matched')
    scale=max(float(np.max(abs(symmetric))),1e-9)
    if reference['mirror_difference_rms_m']>2e-5*scale:
        raise ValueError('Symmetric pilot has asymmetric native displacement: '+str(reference))
    # A small antisymmetric pressure pair has zero net heave and pitch loads.
    # Its nonzero elastic response must survive the average-reference MPCs.
    baseline=np.zeros_like(surface.xyz)
    selected=np.isclose(xyz[:,0],.375)
    baseline[selected,2]=np.sign(xyz[selected,1])*mass['mass_kg']*9.80665*.001/2.
    rigid=root/'one_g_asymmetric_rigid';rigid.mkdir(exist_ok=True)
    write_external_mesh(rigid/'aero.bdf',surface,surface.node_ids,surface.region_ids,
        ['AEROS',0,1,1.5,4.,6.],coords,2,baseline,bases[1],config.q_inf,falpha=bases[0])
    for directory,external in ((rigid,True),(root/'one_g_asymmetric',False)):
        directory.mkdir(exist_ok=True)
        write_trim(directory/'trim.bdf',config.q_inf,alpha=None,upward_load_factor=1.)
        job=write_job(config,directory,root/'structure.bdf',root/'constraints.bdf',
            rigid/'aero.bdf' if external else root/'caero.bdf',directory/'trim.bdf',rigid=external,
            rigid_database=None if external else rigid/'main_sol144.MASTER')
        solve_or_reuse(job,[root/'structure.bdf',root/'constraints.bdf',rigid/'aero.bdf'])
        read_case(job,directory,model,SimpleNamespace(aeros_reference_values=(1.5,4.,6.)),
            mass,surface.node_ids,baseline,bases[1],falpha=bases[0])
        describe_task_directory(directory,'严格镜像小算例施加微小非对称压力，核对真实弹性不对称响应仍保留。',state={'status':'PASS'})
    _,perturbed=measure(root/'one_g_asymmetric')
    if perturbed['mirror_difference_rms_m']<=max(20*reference['mirror_difference_rms_m'],scale*1e-6):
        raise ValueError('Pilot lost the intentionally asymmetric elastic response.')
    return dict(status='PASS',symmetric=reference,asymmetric=perturbed,
        perturbation_fraction=.001,symmetry_relative_tolerance=2e-5)


def run_cases(config,options,root,model,surface_ids,mass,surface,f0,meshes,summary,run_requested):
    from Nastran.cbaero_control import prepare_units,solve_derivative
    from Nastran.cbaero_hybrid_run import read_case,solve_or_reuse
    from Nastran.cbaero_loads import resultant
    from Nastran.cbaero_hybrid import selected_cases,AXES,_summary
    from Nastran.caero_model import write_caero_aerodynamic_model,write_caero_trim
    reference=options.get('reference_result_dir')
    units={key:{count:prepare_units(config,root,aero,count,variable=key) for count,aero in meshes.items()}
           for key in ('ANGLEA','ELEV')}
    summary.update(trim_mode='fixed_load_factor',target_upward_load_factor=options['target_upward_load_factor'])
    if not run_requested:
        summary['status']='PREPARED_NOT_RUN';return
    summary['pilot_1g']=pilot(config,root/'pilot_1g');_summary(root,summary)
    operators={};summary['alpha_effect']={};summary['control_effect']={}
    for count,aero in meshes.items():
        data={}
        for variable,key in (('ANGLEA','alpha_effect'),('ELEV','control_effect')):
            operator,info=solve_derivative(units[variable][count],config,root,model,surface_ids,mass,aero,count,
                variable=variable,reference_root=reference if variable=='ELEV' else None)
            data[variable]=operator;summary[key][str(count)]=info
            describe_task_directory(root/f'{"alpha" if variable=="ANGLEA" else "control"}_{count}',state=info)
            _summary(root,summary)
        fa,fd=data['ANGLEA'],data['ELEV'];operators[count]=(fa,fd)
        columns=[summary[k][str(count)]['resultant_per_rad'] for k in ('alpha_effect','control_effect')]
        matrix=np.array([[v[2],v[4]] for v in columns]).T
        normalized=matrix.copy();normalized[1]/=aero.aeros_reference_values[0]
        if np.linalg.matrix_rank(normalized)!=2:raise ValueError('Full-model alpha/elevator trim is not unique.')
        base=resultant(surface.xyz,f0,np.asarray(mass['cg_m']))
        expected=np.linalg.solve(matrix,[mass['mass_kg']*9.80665*options['target_upward_load_factor']-base[2],-base[4]])
        summary.setdefault('rigid_trim_prediction',{})[str(count)]=dict(
            alpha_elevator_rad=expected.tolist(),normalized_matrix_condition=float(np.linalg.cond(normalized)))
        directory=root/f'rigid_aero_{count}';directory.mkdir(exist_ok=True)
        write_external_mesh(directory/'external_aero.bdf',surface,surface_ids,surface.physical_regions,
            ['AEROS',0,aero.aeros_rcsid,*aero.aeros_reference_values],aero.coordinate_cards,
            aero.controls[0].left_cid,f0,fd,config.q_inf,falpha=fa)
        write_trim(directory/'trim.bdf',config.q_inf,alpha=None,upward_load_factor=options['target_upward_load_factor'])
        job=write_job(config,directory,root/'structure.bdf',root/'constraints.bdf',directory/'external_aero.bdf',directory/'trim.bdf',rigid=True)
        reused=solve_or_reuse(job,[root/'structure.bdf',root/'constraints.bdf'])
        case=read_case(job,directory,model,aero,mass,surface_ids,f0,fd,falpha=fa)
        case['reused_native']=reused
        summary.setdefault('rigid_trim',{})[str(count)]={k:v for k,v in case.items() if k!='displacements'}
        describe_task_directory(directory,'CBAERO基准及CAERO攻角／舵偏刚性算子的1g配平与数据库。',state=summary['rigid_trim'][str(count)])
        _summary(root,summary)
    for key,filename in (('alpha_effect','caero_alpha_effectiveness.csv'),('control_effect','caero_control_effectiveness.csv')):
        rows=[dict(box_count=int(count),variable=info['variable'],axis=axis,units='N/rad' if i<3 else 'N*m/rad',
            derivative=info['resultant_per_rad'][i],coefficient_per_rad=info['body_coefficients_per_rad'][i],
            half_step_relative_error=info['half_step_relative_error']) for count,info in summary[key].items() for i,axis in enumerate(AXES)]
        write_csv(root/'results_analysis'/filename,rows)
    results=[]
    for name,count,tol in selected_cases(config):
        directory=root/name;directory.mkdir(exist_ok=True)
        local=copy.deepcopy(config);local.sol144_aestol=tol
        with preserve_identical_inputs([directory/'caero.bdf',directory/'caero_trim.bdf']):
            write_caero_aerodynamic_model(meshes[count],None,local,directory/'caero.bdf',include_component_monitors=False)
            write_caero_trim(meshes[count],local,directory/'caero_trim.bdf',trim_variables=[
                dict(label='PITCH',value=0.),dict(label='URDD3',value=-options['target_upward_load_factor']),
                dict(label='URDD5',value=0.)],aeqr=1.)
        database=root/f'rigid_aero_{count}/main_sol144.MASTER'
        job=write_job(local,directory,root/'structure.bdf',root/'constraints.bdf',directory/'caero.bdf',directory/'caero_trim.bdf',rigid_database=database)
        describe_task_directory(directory,'自由攻角及升降舵、固定向上1g的柔性配平与网格／容差复核。',
            parameters={'气动box数':count,'AESTOL':tol,'目标向上载荷因子':options['target_upward_load_factor']},depends_on=[database])
        reused=solve_or_reuse(job,[root/'structure.bdf',root/'constraints.bdf',database])
        fa,fd=operators[count]
        case=read_case(job,directory,model,meshes[count],mass,surface_ids,f0,fd,falpha=fa)
        case.update(box_count=count,sol144_aestol=tol)
        case['reused_native']=reused;results.append((name,meshes[count],case))
        summary['cases'][name]={k:v for k,v in case.items() if k!='displacements'};_summary(root,summary)
    from Nastran.cbaero_hybrid_report import publish
    publish(config,root,model,mass,results,summary)


def report_one_g(root,mass,results,summary):
    from Nastran.cbaero_hybrid_report import contributions,selected_result
    final_name,final_aero,final=selected_result(results,summary)
    deformation=summary['cases'][final_name]['deformation']
    lines=['# MA37 Ma=4、1g混合静气弹配平','',
        f'1g配平状态：**{summary["one_g_trim_status"]}**；网格：{summary["mesh_status"]}；容差：{summary["tolerance_status"]}。','',
        f'数值检查状态：{summary["numerical_status"]}。'+(' 本轮得到无约束1g解，所需舵偏超出±30°，尚未得到满足舵限的1g配平。'
            if summary['one_g_trim_status']=='OUTSIDE_ELEVATOR_LIMIT' else ''),'',
        f'最终采用任务：`{root}`；算例 **{final_name}**，7296个气动box，AESTOL=1e-8。',
        'NOT_RUN表示本次未进行该项验证；历史对照不作为本次新验证。','',
        '## 工况与方法','',
        f'- Ma=4，动压 {summary["flight_condition"]["q_pa"]:.8f} Pa；CBAERO基准攻角0°、侧滑0°。',
        f'- 净压力扣除同工况CBAERO自由来流静压 {summary["flight_condition"]["p_inf_pa"]:.6f} Pa。',
        f'- 当前E₀结构自重 {mass["mass_kg"]:.6f} kg，1g向上载荷 {mass["mass_kg"]*9.80665:.6f} N，质心 {mass["cg_m"]} m。',
        '- 固定原生URDD3=-1、PITCH=0、URDD5=0，自由求解ANGLEA与ELEV；BASIC +Z向上。其余参考约束保持。',
        '- 全表面CBAERO基准压力 + 九个CAERO/ZONA51升力面的刚性攻角增量 + 舵偏增量 + 弹性反馈。攻角、舵偏输入均为rad。',
        '- 线性化基准为0°；机身载荷保留在CBAERO基准项，攻角与舵偏导数由九个升力面计算。',
        f'- SOL103状态 {summary["modal"]["status"]}；复用原生结果 {summary["modal"].get("reused_native",False)}。1g小算例 {summary["pilot_1g"]["status"]}'+
        ('（本次纯后处理未运行；原生先行检查 '+summary['pilot_1g']['historical_status']+'）' if summary['pilot_1g'].get('historical_status') else '')+'。','',
        '## 配平与变形','',
        '| 算例 | 攻角/° | 舵偏/° | 向上载荷因子 | 最大原始平移/mm | 舵限 |',
        '|---|---:|---:|---:|---:|---|']
    for name,_,case in results:
        d=summary['cases'][name]['deformation']
        lines.append(f'| {name} | {case["angle_of_attack_deg"]:.8f} | {case["elevator_deg"]:.8f} | '
                     f'{case["upward_load_factor"]:.9f} | {d["max_native_translation_m"]*1000:.6f} | {case["elevator_limit_status"]} |')
    lines += ['', '独立刚性1g配平参考（相同动压，单独求解攻角与舵偏）：','',
              '| box数 | 刚性1g攻角/° | 刚性1g舵偏/° | 向上载荷因子 | 舵限 |',
              '|---:|---:|---:|---:|---|']
    for count,case in summary.get('rigid_trim',{}).items():
        lines.append(f'| {count} | {case["angle_of_attack_deg"]:.8f} | {case["elevator_deg"]:.8f} | '
                     f'{case["upward_load_factor"]:.9f} | {case["elevator_limit_status"]} |')
    lines += ['', '1g总法向力由配平条件固定。弹性作用结合所需攻角、舵偏的变化、同状态弹性增量和结构变形判断；'
              '下节刚性和采用弹性解的同一攻角与舵偏。']
    lines += ['',f'最终相对方程残差 {final["final_relative_equation_residual"]}；垂向平衡误差 {final["force_balance_relative_error"]:.3e}；'
        f'俯仰平衡误差 {final["pitch_balance_weight_chord_error"]:.3e}。',
        f'气动耦合节点去除拟合刚体运动后的最大位移残差 {deformation["max_coupled_rigid_fit_residual_m"]*1000:.6f} mm；'
        f'左右翼最大相对扭转 {deformation["left_max_relative_twist_deg"]:.7f}°、{deformation["right_max_relative_twist_deg"]:.7f}°。',
        '舵限为±30°；保留实际无约束解，超限单列，不截断舵角。','',
        '## 同攻角、同舵偏下的载荷分解','',
        '| BASIC分量 | CBAERO基准 | CAERO攻角增量 | CAERO舵偏增量 | 刚性和 | 弹性增量 | 总量 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    keys=('cbaero_baseline','caero_alpha_increment','caero_control_increment','rigid','elastic_increment','total')
    for i,axis in enumerate(('Fx','Fy','Fz','Mx','My','Mz')):
        lines.append('| '+axis+(' / N' if i<3 else ' / N·m')+' | '+' | '.join(f'{final["forces"][k][i]:.6f}' for k in keys)+' |')
    ratio=100.*final['forces']['elastic_increment'][2]/final['forces']['rigid'][2]
    lines += ['',f'竖向弹性净增量为同状态刚性载荷的 {ratio:+.6f}%（负值表示向上法向力减小）。',
        f'刚性分项重构相对余量 {final["rigid_reconstruction_relative_error"]:.3e}，'
        f'本次允许范围 {final["rigid_reconstruction_allowed"]:.3e}；余量含原生角度打印和外部矩阵单精度舍入，载荷表单列，不并入弹性增量。',
        'BODY沿原机体系；WIND按实际配平攻角转换。系数表保留原生列native_*及其原始打印值，单列实际攻角下的WIND值。',
        '1g采用BASIC向上法向力定义；WIND升力及系数另列。','',
        '## 弹性增量贡献与数值比较','']
    terms={r['variable']:r['increment_N_or_Nm'] for r in contributions(final,final_aero,summary['flight_condition']['q_pa']) if r['axis']=='Fz'}
    lines.append('竖向弹性增量贡献（N）：'+'；'.join(f'{k}={v:+.6f}' for k,v in terms.items())+'。')
    lines += ['仅在明确启用网格验证时比较两档相关指标，采用严格小于5%及既有近零绝对量规则。',
        '攻角导数与舵效采用AEQR=0、±1°原生载荷中心差分，导数单位为每rad；29184网格启用时才增加半步长核对。',
        ('已有[numerical_comparison.csv](numerical_comparison.csv)为历史网格／容差验证，本次未重算或重新验证。'
         if summary.get('historical_validation') else ''),'',
        '## 来源与文件','',f'CBAERO来源状态：**{summary["source_warning"]}**。CBTPS无裕量导出及压力积分口径沿用已有结果，只计压力。',
        ('原始CBAERO求解正常结束尚未确认；本轮确认CBTPS导出与载荷对应，保留原来源状态。'
            if summary['source_warning']=='SOURCE_RUN_COMPLETION_UNCONFIRMED' else ''),
        '载荷以LOD净压力积分为准；与原生Pres的差异见[来源压力积分对照](cbaero_source_comparison.csv)。',
        '结构与历史固定攻角结果保留。当前表格比较的是同一配平攻角及舵偏下的刚性和弹性响应。','',
        '![展向扭转与位移](spanwise_twist_displacement.png)','',
        '![载荷分解](rigid_elastic_loads.png)','',
        '- [配平变量](trim_state.csv)、[气动力分解](aerodynamic_forces.csv)、[系数](aerodynamic_coefficients.csv)。',
        '- [攻角导数](caero_alpha_effectiveness.csv)、[舵效](caero_control_effectiveness.csv)。'+
        ('[网格及容差资料](numerical_comparison.csv)。' if summary.get('historical_validation') or
         any(summary[k]!='NOT_RUN' for k in ('mesh_status','tolerance_status')) else '本次未开展网格及容差检查。'),
        '- [展向扭转](spanwise_aerodynamic_twist.csv)、[变形](deformation_summary.csv)、[摘要](analysis_summary.json)。',
        '- [文件说明](文件说明.txt)、[父级任务说明](../任务说明.txt)。']
    from Nastran.reference_displacement import report_lines
    lines+=report_lines(summary)
    write_result_text(root/'results_analysis/cbaero_hybrid_trim_report.md','\n'.join(lines)+'\n',encoding='utf-8')
