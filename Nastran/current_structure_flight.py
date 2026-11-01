"""Current engineering structure at 15 km / Mach 4: 1g trim then ASE."""

import copy
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.ase_ma4_1g_trim import read_one_g
from Nastran.beam_plate_concept import read_modes
from Nastran.beam_plate_physical import plain
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.current_flutter import completed, require
from Nastran.runner import run_nastran
from Nastran.pynastran_adapter import format_bdf_card
from Nastran.shell_thickness_revision import fresh_native, same_fields
from Nastran.skin_flange_revision import load_roles
from Nastran.structure_sections import _model_mass
from Nastran.trim_mean_reference import write_mean_constraints
from Nastran.wide_mach_atmosphere import atmosphere, EARTH_RADIUS_M


OUTPUT='MA37_current_structure_Ma4_15km_1g_ase'


def flight_state():
    geometric=15000.;state=atmosphere(EARTH_RADIUS_M*geometric/(EARTH_RADIUS_M+geometric))
    state.update(mach=4.,velocity_m_s=4*state['speed_of_sound_m_s'])
    state['dynamic_pressure_pa']=.5*state['density_kg_m3']*state['velocity_m_s']**2
    return state


def settings(config):
    root=config.output_dir_path.resolve();opts=config.current_structure_15km_ase
    require(root==config.base_dir/'output'/OUTPUT and not root.is_symlink(),'Use the fixed independent 15 km task directory.')
    require(config.unit_system=='SI' and not config.active_mass_case,'Use current material self-weight in SI.')
    require(config.trim_case_type=='fixed_load_factor_trim' and config.aerodynamic_source=='caero_dlm'
            and config.sol144_aesmeth=='ITER','Use the stated longitudinal 1g CAERO/ZONA51 trim.')
    require(opts.get('source_result_dir')=='output/MA37_skin_geometry_low_modes_sol103' and
            opts.get('source_case')=='local_bending_refined' and opts.get('normal_modes')==50 and
            opts.get('target_upward_load_factor')==1.,'Use the accepted current structure and 50-mode 1g condition.')
    require(opts.get('analysis_stage') in ('trim','all'),'Select the trim stage or the complete trim/ASE chain.')
    require([opts.get(k) for k in ('geometric_altitude_m','time_unit_seconds','actuator_natural_frequency_hz',
            'actuator_damping_ratio','actuator_dc_gain','actuator_parameter_status','lag_count_candidates')]
            ==[15000.,100.,20.,.7,1.,'VERIFICATION_ONLY',[6,8,10,12]],'Keep the stated condition, units and provisional actuator/RFA parameters.')
    require(opts.get('native_root_time_unit_seconds')==10.,'Use the operator-verified 10 s native root reference.')
    state=flight_state()
    for field,key in [('aepress_mach','mach'),('rho_inf','density_kg_m3'),('v_inf','velocity_m_s'),('q_inf','dynamic_pressure_pa')]:
        require(math.isclose(float(getattr(config,field)),state[key],rel_tol=1e-12),'15 km atmosphere mismatch: '+field)
    require(config.sol144_aestol==1e-8 and config.sol144_load_epsilon_limit==1e-5 and
            config.sol144_aesmaxit==100 and config.control_surface_trim_angle_limit_deg==30.,'Keep the established trim checks and authority.')
    require('memory=16gb' in config.nastran_command_args and 'smp=8' in config.nastran_command_args and
            'sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,'Keep 16 GB / 8 threads / native I-O settings.')
    return root,state


def body_reference_view(model,roles):
    """Area-only view; changing these proxy PIDs cannot change solver input."""
    view=copy.copy(model);view.elements={}
    for eid,(role,owners) in roles.items():
        if role=='skin_shell' and owners==('fuselage',):
            element=copy.copy(model.elements[eid]);element.pid=2;view.elements[eid]=element
    require(view.elements,'Missing role-defined fuselage skin.')
    return view


def relocate_reference(aero,cg):
    require(aero.aeros is not None,'Missing AEROS reference.')
    cid=aero.aeros.rcsid;coord=aero.coords[cid]
    require(cid!=0 and coord.type=='CORD2R' and coord.rid==0,'Unexpected aero moment reference coordinates.')
    shift=np.asarray(cg)-np.asarray(coord.e1)
    e1,e2,e3=[np.asarray(getattr(coord,name))+shift for name in ('e1','e2','e3')]
    del aero.coords[cid];aero.add_cord2r(cid,e1,e2,e3,rid=0)
    require(all(c.cp==0 for c in aero.caeros.values()),'Moving reference would also move a CAERO geometry.')
    return dict(coordinate_id=cid,translation_m=shift.tolist(),origin_m=list(cg),orientation='SOURCE_ORIENTATION_PRESERVED')


def keep(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file() or path.read_bytes()!=data:path.write_bytes(data)


def invalidate_public_model(root):
    analysis=root/'results_analysis'
    require(analysis.resolve().parent==root.resolve(),'Public ASE output directory escapes this task.')
    for name in ('ase_state_space.npz','ase_state_space.mat'):
        path=analysis/name
        require(not path.is_symlink() and path.resolve().parent==analysis.resolve(),'Unsafe public ASE output path.')
        if path.is_file():path.unlink()


def prepare(config,root,summary):
    opts=config.current_structure_15km_ase;parent=config.base_dir
    source=parent/opts['source_result_dir'];case=source/opts['source_case']
    prior=json.loads((source/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    require(prior['native_status']=='PASS' and prior['numerical_status']=='PASS' and
            prior['target_status']=='PASS_FIRST_15_NO_DOMINANT_LOCAL_BULGING','Current modal source has not passed its checks.')
    structure=case/'structure.bdf';model=read_bdf(structure,punch=True,xref=False,debug=False)
    require(not any((model.spcs,model.mpcs,model.suport,model.suport1,model.loads,model.masses)),
            'The structural source acquired loads, trim constraints or added masses.')
    mass=_model_mass(model)
    require(all(np.allclose(mass[key],prior['mass_properties'][key],rtol=1e-10,atol=1e-10)
                for key in ('mass_kg','cg_m','inertia_cg_kg_m2')),'Source material mass moments changed.')
    require(fresh_native(case,103,[structure,case/'main_sol103.bdf']),'Current SOL103 predates its inputs.')
    modal,rows,basis=read_modes(model,case,mass);require(modal['status']=='PASS','Current free-free modal basis failed.')
    roles=load_roles(source/'results_analysis/revised_element_roles.csv')
    require(set(roles)==set(model.elements),'Current structural roles are incomplete.')
    reference=body_reference_view(model,roles)
    geometry=parent/'output/MA37_internal_plate_revised_Ma4_AoA10/mesh_7296'
    aero=read_bdf(geometry/'caero_aerodynamic_model.bdf',punch=True,xref=False,debug=False)
    before={name:{k:c.raw_fields() for k,c in getattr(aero,name).items()}
            for name in ('caeros','paeros','splines','sets','aefacts')}
    reference_info=relocate_reference(aero,mass['cg_m'])
    boxes=sum((c.nspan or len(aero.aefacts[c.lspan].fractions)-1)*(c.nchord or len(aero.aefacts[c.lchord].fractions)-1)
              for c in aero.caeros.values())
    require(boxes==7296 and all(set(s.ids)<=set(model.nodes) for s in aero.sets.values()),'Aerodynamic box/spline coverage differs.')
    for name in ('caeros','paeros','splines','sets','aefacts'):
        require(all(same_fields(fields,getattr(aero,name)[k].raw_fields()) for k,fields in before[name].items()),
                'Protected aerodynamic geometry or spline changed: '+name)
    controls=read_bdf(geometry/'caero_trim.bdf',punch=True,xref=False,debug=False)
    controls.trims.clear()
    directory=root/'sol144';directory.mkdir(parents=True,exist_ok=True)
    managed=[directory/n for n in ('main_sol144.bdf','constraints.bdf','caero_aerodynamic_model.bdf','caero_trim.bdf')]
    keep(root/'structure.bdf',structure.read_bytes())
    with preserve_identical_inputs(managed):
        aero.write_bdf(str(directory/'caero_aerodynamic_model.bdf'),size=16)
        controls.write_bdf(str(directory/'caero_trim.bdf'),size=16)
        with (directory/'caero_trim.bdf').open('a',encoding='ascii') as stream:
            stream.writelines(format_bdf_card(['TRIM',1,4.,config.q_inf,'PITCH',0.,'URDD3',-1.,1.,'URDD5',0.],size=16))
        reference_check=write_mean_constraints(reference,mass['cg_m'],config,directory/'constraints.bdf',[(1318,3),(1066,3)])
        deck=(geometry/'main_sol144.bdf').read_text(encoding='utf-8')
        deck=re.sub(r'(?m)^TITLE\s*=.*$', 'TITLE = Current structure Mach 4 at 15 km one-g trim',deck)
        require(deck.count("INCLUDE '../structure.bdf'")==1,'Unexpected source SOL144 structure INCLUDE.')
        deck=deck.replace('BEGIN BULK\n','BEGIN BULK\nPARAM,COUPMASS,1\n',1)
        keep(directory/'main_sol144.bdf',deck.encode('ascii'))
    trim_back=read_bdf(directory/'caero_trim.bdf',punch=True,xref=False,debug=False).trims[1]
    require(dict(zip(trim_back.labels,trim_back.uxs))=={'PITCH':0.,'URDD3':-1.,'URDD5':0.} and
            np.isclose(trim_back.q,config.q_inf,rtol=1e-12),'1g TRIM write/read mismatch.')
    summary.update(mass_properties=mass,modal=modal,input_status='PASS',aero_boxes=boxes,
        source_structure=str(structure),source_sol103=str(case),geometry_source=str(geometry),
        reference=reference_check,aerodynamic_reference=reference_info,
        gui_bdf=str(directory/'main_sol144.bdf'),gui_op2=str(directory/'main_sol144.op2'),
        structural_qualification='PSHELL_BENDING_ENGINEERING_REGULARIZATION_WITH_EXPLICIT_FRAME_AXIS_INSET')
    return dict(model=model,reference_model=reference,roles=roles,aero=aero,controls=controls,mass=mass,
                native_mass=modal['native_mass_properties'],basis=basis,modes=rows,case=case)


def publish(root,summary):
    a=root/'results_analysis';a.mkdir(parents=True,exist_ok=True)
    (a/'analysis_summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (root/'任务说明.txt').write_text(f'父级任务：{OUTPUT}；最终对象：{summary["final_case"]}；目录：{summary["final_directory"]}。\n'
        '当前结构；九升力面7296 box；SOL144 AESTOL=1e-8、100次；SOL145 PK TCUB EPS=1e-5。\n'
        f'本次状态：{summary["status"]}；SOL144：{summary["trim_native_status"]}/{summary["trim_numerical_status"]}；ASE：{summary["ase_status"]}。\n'
        '报告：results_analysis/current_15km_trim_ase_report.md；完整状态：results_analysis/analysis_summary.json；运行阶段：results_analysis/ase_progress.json。\n'
        '工况：几何高度15 km，US1976标准大气，Ma4，法向1g和俯仰平衡，ANGLEA/ELEV自由。\n'
        '来源MA37_skin_geometry_low_modes_sol103/local_bending_refined：结构及重新核验的50阶SOL103；不复用旧配平或ASE矩阵。\n'
        '来源MA37_internal_plate_revised_Ma4_AoA10/mesh_7296：只使用气动几何、SPLINE及控制定义。\n'
        'structure.bdf：唯一物理SI结构；sol144：本轮静气弹原生输入及输出；ase_native：非定常矩阵/极点原生阶段；results_analysis：表图报告和矩阵。\n'
        'ase_native/pk_reference、control_export：100 s单位的机体与舵面气动力导出；前者原集成根不采用。\n'
        'ase_native/pk_operator_replay_time10：同一导出M/K/Phi和Qhh的10 s原生重放；pk_independent_time10：同基底独立ZONA51根对照。\n'
        'ase_native/pk_operator_replay、pk_operator_replay_si：100 s和1 s数值单位诊断，未采用；不作为其他物理工况。\n'
        f'pyNastranGUI静配平：BDF={root/"sol144/main_sol144.bdf"}；OP2={root/"sol144/main_sol144.op2"}。\n'
        f'物理结构BDF={root/"structure.bdf"}；最终ASE矩阵路径及原生根参考见摘要ase字段。\n'
        '未变形线性动力学以新配平量作偏置；不加入预应力切线、完整飞行动力学、推力或闭环控制。\n'
        '无--run只准备；--run按静配平、原生气动力、状态空间阶段执行。其他历史任务本次未参与。\n',encoding='utf-8')
    (a/'文件说明.txt').write_text('analysis_summary.json：本次输入、原生、静配平数值及ASE状态，单位SI。\n'
        'current_15km_trim_ase_report.md：本次方法、结果、验收及工程限制。\n'
        'trim_*.csv/npz/png、sol144_aerodynamic_*.csv：配平变量/rad、气动力/N、力矩/N·m、位移/m、转角/rad。\n'
        'native_generalized_aerodynamics.npz：本工况原生k、Qhh、每rad Qhdelta及投影；basis_and_sensor_mapping.npz：当前物理基底和暂定IMU映射。\n'
        'native_*、rfa_*、realization_*及*_poles.csv：原生极点、拟合、实现及敏感性检查，增长率/s与频率/Hz。\n'
        'ase_state_space.npz/mat仅在数值验收通过后发布；未通过时采用ase_state_space_candidate.npz/mat，并保留具体未解决状态。\n'
        'state_index.csv、input_output_index.csv：状态、输入输出顺序与单位；ase_progress.json：各原生导出、重放与独立对照阶段状态。\n'
        'numerical_time_unit_check.csv：同一物理工况的时间单位及导出路径诊断；original_export_root_operator_comparison.csv：未采用的原集成根不一致证据。\n'
        '全部ASE交付矩阵已转回SI秒制；气动力导出使用100 s、最终根参考使用10 s数值时间单位，两个单位诊断不采用。\n'
        '采用条件和各阶段数值状态以analysis_summary.json及报告为准；文件存在不代表验证通过。\n',encoding='utf-8')


def run_flight(config,*,run_requested=False,postprocess_only=False):
    root,state=settings(config);root.mkdir(parents=True,exist_ok=True)
    source=config.base_dir/config.current_structure_15km_ase['source_result_dir']
    protected=[source/'local_bending_refined'/('main_sol103'+s) for s in ('.bdf','.f06','.op2')]
    protected+=[source/'local_bending_refined/structure.bdf']
    stamps={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in protected}
    summary=dict(status='PREPARING',flight=state,run_requested=run_requested,trim_native_status='NOT_RUN',
        trim_numerical_status='NOT_RUN',ase_status='NOT_RUN',ASE_STATE_SPACE_VALIDATED=False,solver_calls=0,
        final_case='sol144',final_directory=str(root/'sol144'))
    publish(root,summary);inputs=None
    try:
        if run_requested or postprocess_only:invalidate_public_model(root)
        inputs=prepare(config,root,summary);publish(root,summary)
        if not run_requested and not postprocess_only:
            if config.current_structure_15km_ase['analysis_stage']=='all':
                from Nastran.current_structure_ase import prepare_native
                prepare_native(root,inputs)
                from Nastran.current_structure_pk_replay import prepare as prepare_replay,prepare_independent
                prepare_replay(config,time_unit_seconds=config.current_structure_15km_ase['native_root_time_unit_seconds'])
                prepare_independent(config)
                summary['ase_status']='PREPARED_NOT_RUN'
            summary['status']='PREPARED_NOT_RUN';return summary
        directory=root/'sol144';paths=[root/'structure.bdf',*[directory/n for n in
              ('main_sol144.bdf','constraints.bdf','caero_aerodynamic_model.bdf','caero_trim.bdf')]]
        reused=fresh_native(directory,144,paths)
        if reused:completed(directory,'main_sol144',zona=True)
        else:
            require(not postprocess_only,'SOL144 inputs/results are missing or stale; postprocessing will not run the solver.')
            print('Running current-structure 15 km / Mach 4 one-g SOL144.',flush=True)
            summary['solver_calls']+=1;publish(root,summary)
            result=run_nastran(directory,config,bdf_filename='main_sol144.bdf')
            completed(directory,'main_sol144',result,zona=True)
            require(fresh_native(directory,144,paths),'New SOL144 outputs predate their inputs.')
        summary['trim_native_status']='PASS';analysis=root/'results_analysis';analysis.mkdir(exist_ok=True)
        flight=dict(mach=4.,altitude_m=15000.,density_kg_m3=state['density_kg_m3'],
                    velocity_m_s=state['velocity_m_s'],dynamic_pressure_Pa=state['dynamic_pressure_pa'])
        trim=read_one_g(config,inputs,directory,analysis,flight=flight,reference_model=inputs['reference_model'],
                        symmetry_diagnostic_only=True)
        with (analysis/'sol144_aerodynamic_forces.csv').open(encoding='utf-8-sig') as stream:
            totals={r['quantity']:float(r['elastic_total']) for r in csv.DictReader(stream)
                    if r['monitor']=='TOTAL' and r['coordinate_system']=='BASIC'}
        trim.update(total_basic_loads=totals,reference_equilibrium_scope='VERTICAL_FORCE_AND_PITCH_MOMENT_ONLY')
        summary.update(trim=trim,trim_numerical_status='PASS',trim_reused_native=reused,status='TRIM_COMPLETE_ASE_PENDING')
        summary['trim_engineering_status']=('LONGITUDINAL_1G_WITH_UNRESOLVED_LATERAL_ASYMMETRY'
            if trim['symmetry_status']!='PASS' else 'LONGITUDINAL_1G')
        publish(root,summary)
        if config.current_structure_15km_ase['analysis_stage']=='trim':return summary
        from Nastran.current_structure_ase import run_ase
        summary['ase']=run_ase(config,root,inputs,trim,run_requested=run_requested,postprocess_only=postprocess_only)
        summary.update(ase_status=summary['ase']['status'],ASE_STATE_SPACE_VALIDATED=summary['ase']['validated'],
                       status='COMPLETE' if summary['ase']['validated'] else 'ASE_UNRESOLVED')
        summary['solver_calls']+=summary['ase']['solver_calls']
        if summary['ase']['validated']:
            summary.update(final_case='Ma4_15km_1g_ASE',final_directory=str(root/'results_analysis'))
            if trim['symmetry_status']!='PASS':summary['status']='COMPLETE_NUMERICALLY_WITH_ENGINEERING_LIMITATIONS'
    except Exception as exc:
        summary.update(status='FAIL',error=str(exc))
        if summary['trim_native_status']=='PASS' and summary['trim_numerical_status']!='PASS':summary['trim_numerical_status']='FAIL'
        print('15 km trim/ASE task: '+str(exc),flush=True)
    finally:
        summary['source_preservation_status']='PASS' if all((p.stat().st_size,p.stat().st_mtime_ns)==value for p,value in stamps.items()) else 'FAIL'
        if summary['source_preservation_status']!='PASS':summary.update(status='FAIL',error='Protected current structure/modal source changed.')
        publish(root,summary)
        from Nastran.current_structure_flight_report import figures,write_report
        if run_requested or postprocess_only:figures(root,summary,inputs)
        write_report(root,summary,inputs)
    return summary
