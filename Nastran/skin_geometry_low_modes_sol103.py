"""Independent fuselage geometry repair and low-order skin-bulging study."""

import csv
import json
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.beam_plate_concept import write_csv
from Nastran.beam_plate_geometry import require
from Nastran.beam_plate_physical import plain
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.shell_thickness_revision import fresh_native
from Nastran.skin_bending_model import baseline_skin_energy, bending_model, validate_bending_only
from Nastran.skin_bending_regularization import read_result, execute_case
from Nastran.skin_flange_revision import load_roles
from Nastran.skin_flange_sol103 import draw
from Nastran.skin_geometry_repair import repair_fuselage
from Nastran.skin_low_modes import all_surface_bays, choose_bays, first_fifteen_window, local_motion_review, panel_bulge_review
from Nastran.skinless_model import relative_motion_audit, validate_dependencies
from Nastran.structure_sections import _model_mass


def settings(config):
    root=config.output_dir_path.resolve()
    require(root.name=='MA37_skin_geometry_low_modes_sol103','Use the independent fixed geometry/low-mode directory.')
    require(config.unit_system=='SI' and not config.active_mass_case,'Use SI material self-weight only.')
    require('memory=16gb' in config.nastran_command_args and 'smp=8' in config.nastran_command_args and
            'sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,'Keep the approved 16 GB native settings.')
    require(config.skin_geometry_low_modes_sol103==dict(source_result_dir='output/MA37_skin_flange_connection_sol103',
        normal_modes=50,modal_shift_scale_hz=8,first_elastic_modes_to_clear=15,skin_bending_factor=100,
        tail_closure_bending_factor=5000,frame_radial_inset_ratio=.04,minimum_frame_axis_inset_m=.025,
        additional_bulge_regions=['l_aileron:upper:4','l_aileron:lower:4','r_aileron:upper:4','r_aileron:lower:4',
            'fuselage:side:7:13','fuselage:side:7:22','fuselage:side:8:13','fuselage:side:8:22',
            'fuselage:side:22:13','fuselage:side:22:22','fuselage:side:29:13','fuselage:side:29:22']),
        'Use the explicit source, geometry inset and low-mode engineering parameters in the dedicated configuration.')
    return root


def write_input(directory,model,name):
    directory.mkdir(parents=True,exist_ok=True)
    with preserve_identical_inputs([directory/'structure.bdf',directory/'main_sol103.bdf']):
        model.write_bdf(str(directory/'structure.bdf'),size=16)
        write_case_control_deck(directory/'main_sol103.bdf',103,'MA37 '+name,[],
            ['ECHO=NONE','RESVEC=NO','SUBCASE 1','METHOD=1','DISPLACEMENT(PLOT)=ALL','ESE(PLOT,THRESH=0.0)=ALL'],
            ['PARAM,POST,-1','PARAM,GRDPNT,0','PARAM,COUPMASS,1','PARAM,XFLAG,16384',
             'EIGRL,1,,,50,,,8.,MASS',"INCLUDE 'structure.bdf'"])
    return read_bdf(directory/'structure.bdf',punch=True,xref=False,debug=False)


def draw_case(model,roles,directory,rows,table,state):
    old_path=directory/'modal_frequencies.csv'
    if state.get('reused_native') and old_path.is_file():
        with old_path.open(encoding='utf-8-sig') as stream:old={int(r['mode']):r for r in csv.DictReader(stream)}
        shown=[r for r in rows if r['classification']=='ELASTIC'][:20]
        if all(r['mode'] in old and float(old[r['mode']]['frequency_hz'])==r['frequency_hz'] and
               old[r['mode']].get('image') and (directory/old[r['mode']]['image']).is_file() for r in shown):
            from PIL import Image
            try:
                for row in shown:
                    with Image.open(directory/old[row['mode']]['image']) as picture:picture.verify()
                for row in shown:
                    row.update(image=old[row['mode']]['image'],display_factor=float(old[row['mode']]['display_factor']))
                    if old[row['mode']].get('shape_review_status')=='VISUAL_REVIEWED':
                        row.update(shape_review_status='VISUAL_REVIEWED',interpretation=old[row['mode']]['interpretation'])
                if all(r.get('shape_review_status')=='VISUAL_REVIEWED' for r in shown):state['shape_review_status']='VISUAL_REVIEWED'
                state['plot_status']='REUSED_AFTER_IDENTICAL_NATIVE_INPUT_AND_IMAGE_CHECK';return
            except (OSError,ValueError):pass
    draw(model,roles,directory,rows,table);state['plot_status']='GENERATED_FROM_CURRENT_OP2'


def save(root,summary):
    analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (root/'任务说明.txt').write_text('最终父级任务：MA37_skin_geometry_low_modes_sol103；原Tecplot蒙皮网格；MSC默认容差。\n'
        f'本次状态：{summary["status"]}；最终算例：{summary.get("final_case","未确认")}；报告：results_analysis/geometry_low_modes_report.md。\n'
        '入口skin_geometry_low_modes_sol103；无--run仅准备，--run才串行执行SOL103。16 GB、8线程、mapio=no/report/timing。\n'
        '来源MA37_skin_flange_connection_sol103/structure.bdf：继承三维材料结构，修正内部机身几何和相应局部连接。\n'
        '来源MA37_skin_bending_regularization_sol103/bending_x100：只读已完成的局部振型/能量以定位新增板区；不复用其模态作为新结构结果。\n'
        'geometry_repaired：内部机身几何修正、原PSHELL弯曲刚度的SOL103。\n'
        'local_bending：同一修正几何、初始完整板区D×100；local_bending_refined：依据前15阶目标窗口的局部运动补齐机身板区D×100，尾端封板D×5000的独立SOL103。\n'
        '各算例一份structure.bdf和main_sol103.bdf；原生文件直接位于算例目录。\n'
        'cap2500_diagnostic：本轮保留的较宽选区及2500倍封板诊断，未满足前15阶目标，不作为最终模型。\n'
        'before_aileron_bulge_fix：本轮前15阶集中响应筛选清零、但局部复核仍发现副翼鼓包的诊断，不作为最终模型。\n'
        'before_body_bulge_fix：副翼鼓包已抑制、但局部复核仍有机身混合鼓包的诊断，不作为最终模型。\n'
        'results_analysis：几何、连接、质量、选区、全部频率与前20阶振型。旧任务、配平、颤振及ASE本次未参与，采用关系不变。\n'
        f'GUI BDF：{root/summary.get("final_case","local_bending")/"main_sol103.bdf"}\n'
        f'GUI OP2：{root/summary.get("final_case","local_bending")/"main_sol103.op2"}\n',encoding='utf-8')
    (analysis/'文件说明.txt').write_text('analysis_summary.json：准备、原生、数值、几何和前15阶目标状态，单位SI。\n'
        'fuselage_grid_changes.csv：内部节点原/新坐标m及移动距离；fuselage_connections.csv：同截面蒙皮三角形、RBE3支持及轴线内缩m。\n'
        'skin_regions.csv、selection_evidence.csv：完整板区与定位证据；质量和属性参数均按实际输入。\n'
        '各算例子目录：50阶Hz频率、分部应变能、局部运动诊断和前20阶图。图中注明MASS显示倍数。\n'
        'panel_bulge_review.csv：确认板区扣除边界刚体运动及调和延拓后的内部法向鼓包/全机平移峰值。\n'
        'panel_bulge_comparison.png：三个独立模型各自前15阶的鼓包统计，不代表逐阶身份对应。\n'
        'first_15_elastic_modes.csv、mass_properties.csv、mass_moment_checks.csv：最终前15阶、材料质量矩及原生质量矩核对。\n'
        'geometry_low_modes_report.md：本轮中文说明、结果及限制。\n',encoding='utf-8')
    from Nastran.skin_geometry_report import report
    report(root)


def run_geometry_low_modes(config,*,run_requested=False):
    root=settings(config);analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
    source=root.parent/'MA37_skin_flange_connection_sol103'
    roles_path=root.parent/'MA37_internal_plate_revised_Ma4_AoA10/results_analysis/revised_element_roles.csv'
    evidence_root=root.parent/'MA37_skin_bending_regularization_sol103'
    protected={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in (source/'structure.bdf',evidence_root/'bending_x100/structure.bdf')}
    summary=dict(status='PREPARING',native_status='NOT_RUN',numerical_status='NOT_RUN',target_status='NOT_EVALUATED',
                 run_requested=run_requested,source=str(source/'structure.bdf'),cases={},final_case='local_bending',
                 mass_basis='RECALCULATED_3D_MATERIAL_SELF_WEIGHT',normal_modes=50,normalization='MASS',
                 modal_shift_scale_hz=8.,adoption_status='INDEPENDENT_STRUCTURE_DIAGNOSTIC')
    previous_path=analysis/'analysis_summary.json'
    previous=json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.is_file() else {}
    prepared_path=root/'geometry_repaired/structure.bdf'
    previous_geometry=read_bdf(prepared_path,punch=True,xref=False,debug=False) if prepared_path.is_file() else None
    save(root,summary)
    try:
        before=read_bdf(source/'structure.bdf',punch=True,xref=False,debug=False);roles=load_roles(roles_path)
        require(not any((before.spcs,before.mpcs,before.loads,before.masses)),'Unexpected loads, constraints or added masses in source.')
        print('Repairing fuselage frame/longeron axes on actual unchanged skin sections.',flush=True)
        repaired,changes,connections,geometry=repair_fuselage(before,roles)
        for item in geometry['remeshed_bulkheads']:
            for eid in item['old_element_ids']:roles.pop(eid)
            for eid in item['new_element_ids']:roles[eid]=('internal_fuselage_bulkhead',('fuselage',))
        geometry['remeshed_bulkheads']=[dict(x_m=r['x_m'],old_elements=len(r['old_element_ids']),new_elements=len(r['new_element_ids']))
                                         for r in geometry['remeshed_bulkheads']]
        rotations=geometry['internal_beam_rotation_support']
        write_csv(analysis/'internal_beam_rotation_support.csv',rotations)
        geometry['internal_beam_rotation_support']=dict(count=len(rotations),maximum_condition_number=max(r['condition_number'] for r in rotations),
            maximum_rigid_motion_error=max(r['rigid_motion_error'] for r in rotations))
        require(set(roles)==set(repaired.elements),'Repaired material roles are incomplete.')
        summary.update(geometry=geometry,source_mass_properties=_model_mass(before))
        write_csv(analysis/'fuselage_grid_changes.csv',changes);write_csv(analysis/'fuselage_connections.csv',connections)
        write_csv(analysis/'revised_element_roles.csv',[dict(element_id=eid,role=role,owner_components=' '.join(owners)) for eid,(role,owners) in sorted(roles.items())])
        model=write_input(root/'geometry_repaired',repaired,'repaired fuselage geometry')
        require(all(np.allclose(model.nodes[n].xyz,repaired.nodes[n].xyz,rtol=0,atol=1e-12) for n in model.nodes),'Geometry write/read error.')
        validate_dependencies(model)
        print('Checking the six-dimensional component-motion constraints.',flush=True)
        unchanged=previous_geometry is not None and all(
            getattr(previous_geometry,name).keys()==getattr(model,name).keys() and
            all(c.raw_fields()==getattr(model,name)[k].raw_fields() for k,c in getattr(previous_geometry,name).items())
            for name in ('nodes','elements','rigid_elements'))
        if unchanged and previous.get('component_motion',{}).get('status')=='PASS':
            audit=dict(previous['component_motion'],verification='REUSED_AFTER_EXACT_GRID_ELEMENT_AND_CONSTRAINT_CARD_COMPARISON')
        else:audit=relative_motion_audit(model)
        summary['component_motion']=audit
        if not unchanged or not (analysis/'fuselage_geometry_comparison.png').is_file():
            from Nastran.skin_geometry_report import geometry_figure
            geometry_figure(root)
        require(audit['status']=='PASS','Geometry repair left a relative component mechanism: '+str(audit))
        mass=_model_mass(model);summary.update(mass_properties=mass,component_motion=audit,input_status='PASS')
        layout=root.parent/'MA37_analysis/diagnostics/wing_skeleton_summary.csv'
        groups,metadata,unclassified=all_surface_bays(model,roles,layout)
        prior_model=read_bdf(evidence_root/'bending_x100/structure.bdf',punch=True,xref=False,debug=False)
        prior_roles=load_roles(roles_path)
        require(fresh_native(evidence_root/'bending_x100',103,[evidence_root/'bending_x100/structure.bdf',evidence_root/'bending_x100/main_sol103.bdf']),
                'Selection evidence has stale native files.')
        _,prior_rows,_,_=read_result(prior_model,evidence_root/'bending_x100',_model_mass(prior_model),prior_roles)
        skin_ids={eid for eid,(role,_) in roles.items() if role=='skin_shell'}
        energy=baseline_skin_energy(evidence_root/'bending_x100/main_sol103.op2',skin_ids)
        with (evidence_root/'results_analysis/skin_regions.csv').open(encoding='utf-8-sig') as stream:
            initial={eid for row in csv.DictReader(stream) for eid in json.loads(row['element_ids'])}
        selection_rows,upper,basis=first_fifteen_window(prior_rows)
        regions,selection=choose_bays(model,roles,groups,metadata,selection_rows,energy,initial)
        parameters=[dict(region=k,element_ids=ids,**metadata[k]) for k,ids in regions.items()]
        write_csv(analysis/'skin_regions.csv',parameters);write_csv(analysis/'selection_evidence.csv',selection)
        treated,props=bending_model(model,regions,100)
        treated=write_input(root/'local_bending',treated,'repaired geometry local skin D x100')
        validate_bending_only(model,treated,regions,100);validate_dependencies(treated)
        checkmass=_model_mass(treated)
        require(all(np.allclose(mass[k],checkmass[k],rtol=1e-10,atol=1e-8) for k in ('mass_kg','cg_m','inertia_cg_kg_m2')),'Bending treatment changed mass moments.')
        write_csv(analysis/'property_parameters.csv',props)
        summary['selection']=dict(regions=len(regions),elements=sum(map(len,regions.values())),factor=100,
                                  selection_window_hz=upper,selection_window_basis=basis,unclassified=unclassified)
        for name in ('geometry_repaired','local_bending'):
            summary['cases'][name]=dict(status='PREPARED_NOT_RUN',native_status='NOT_RUN',numerical_status='NOT_RUN',
                                       target_status='NOT_EVALUATED',solver_calls=0,native_memory='memory=16gb')
        save(root,summary)
        if not run_requested:
            summary['status']='PREPARED_NOT_RUN';return summary
        for name,current in (('geometry_repaired',model),('local_bending',treated)):
            state=summary['cases'][name]
            rows,table,ese=execute_case(config,root,name,current,roles,mass,state)
            a=analysis/name;a.mkdir(exist_ok=True)
            review=local_motion_review(current,roles,rows,table,groups)
            state['first_fifteen_local_modes']=[r['mode'] for r in review if r['first_fifteen'] and r['local_motion_status']!='DISTRIBUTED_MOTION']
            state['target_status']='NUMERICALLY_CLEAR_PENDING_VISUAL_REVIEW' if not state['first_fifteen_local_modes'] else 'LOCAL_MODES_REMAIN'
            write_csv(a/'local_motion_review.csv',review);draw_case(current,roles,a,rows,table,state)
            write_csv(a/'modal_frequencies.csv',rows);write_csv(a/'modal_strain_energy.csv',ese)
            state.update(status='PASS',elastic_frequencies_hz=[r['frequency_hz'] for r in rows if r['classification']=='ELASTIC'])
            save(root,summary)
        # One evidence-driven revision: the geometry repair removes fictitious
        # interior cap supports. Its remaining plate modes need a separate cap
        # ratio, while newly exposed body bays retain the x100 treatment.
        evidence=baseline_skin_energy(root/'local_bending/main_sol103.op2',skin_ids)
        selection_rows,upper,basis=first_fifteen_window(rows)
        refined_regions,refined_selection=choose_bays(model,roles,groups,metadata,selection_rows,evidence,
                                                     {eid for values in regions.values() for eid in values})
        extra=config.skin_geometry_low_modes_sol103['additional_bulge_regions']
        for key in extra:
            require(key in groups,'Confirmed aileron bulge region is missing: '+key)
            refined_regions[key]=groups[key]
        cap={'tail_closure':refined_regions.pop('tail_closure')}
        refined,props1=bending_model(model,refined_regions,100)
        validate_bending_only(model,refined,refined_regions,100)
        final,props2=bending_model(refined,cap,5000)
        final=write_input(root/'local_bending_refined',final,'repaired geometry body bays D x100 cap D x5000')
        validate_bending_only(refined,final,cap,5000);validate_dependencies(final)
        final_mass=_model_mass(final)
        require(all(np.allclose(mass[k],final_mass[k],rtol=1e-10,atol=1e-8) for k in ('mass_kg','cg_m','inertia_cg_kg_m2')),
                'Refined bending treatment changed mass moments.')
        refined_regions.update(cap)
        write_csv(analysis/'refined_skin_regions.csv',[dict(region=k,element_ids=ids,**metadata[k]) for k,ids in refined_regions.items()])
        write_csv(analysis/'refined_selection_evidence.csv',refined_selection)
        write_csv(analysis/'refined_property_parameters.csv',props1+props2)
        name='local_bending_refined';summary['final_case']=name
        state=dict(status='PREPARED_NOT_RUN',native_status='NOT_RUN',numerical_status='NOT_RUN',target_status='NOT_EVALUATED',solver_calls=0,native_memory='memory=16gb')
        summary['cases'][name]=state;summary['refined_selection']=dict(regions=len(refined_regions),elements=sum(map(len,refined_regions.values())),
            body_bay_factor=100,tail_closure_factor=5000,selection_window_hz=upper,selection_window_basis=basis)
        save(root,summary)
        rows,table,ese=execute_case(config,root,name,final,roles,mass,state)
        a=analysis/name;a.mkdir(exist_ok=True);review=local_motion_review(final,roles,rows,table,groups)
        state['first_fifteen_local_modes']=[r['mode'] for r in review if r['first_fifteen'] and r['local_motion_status']!='DISTRIBUTED_MOTION']
        state['target_status']='NUMERICALLY_CLEAR_PENDING_VISUAL_REVIEW' if not state['first_fifteen_local_modes'] else 'LOCAL_MODES_REMAIN'
        write_csv(a/'local_motion_review.csv',review);draw_case(final,roles,a,rows,table,state)
        bulges=panel_bulge_review(final,rows,table,groups,extra);write_csv(a/'panel_bulge_review.csv',bulges)
        state['confirmed_panel_bulge_maximum_first_fifteen']=max(r['interior_bulge_per_global_peak'] for r in bulges if r['first_fifteen'])
        if state['confirmed_panel_bulge_maximum_first_fifteen']>.1:state['target_status']='CONFIRMED_PANEL_INTERIOR_BULGE_REMAINS'
        elif not state['first_fifteen_local_modes'] and state.get('shape_review_status')=='VISUAL_REVIEWED':
            state['target_status']='PASS_FIRST_15_NO_DOMINANT_LOCAL_BULGING'
        write_csv(a/'modal_frequencies.csv',rows);write_csv(a/'modal_strain_energy.csv',ese)
        state.update(status='PASS',elastic_frequencies_hz=[r['frequency_hz'] for r in rows if r['classification']=='ELASTIC'])
        summary.update(status='COMPLETED_WITH_ENGINEERING_LIMITATIONS' if state['target_status']=='PASS_FIRST_15_NO_DOMINANT_LOCAL_BULGING'
                       else 'COMPLETED_PENDING_SHAPE_REVIEW',native_status='PASS',numerical_status='PASS',
                       target_status=state['target_status'])
        summary['mass_properties']['native_grdpnt_status']='PASS'
        summary.update(engineering_status='ENGINEERING_MODAL_REGULARIZATION_ONLY',geometry_status='CORRECTED_WITH_EXPLICIT_FRAME_AXIS_INSET',
            gui=dict(bdf=str(root/name/'main_sol103.bdf'),op2=str(root/name/'main_sol103.op2')))
        if state.get('reused_native') and 'bulge_comparison' in previous:
            summary['bulge_comparison']=previous['bulge_comparison']
    except Exception as exc:
        for state in summary['cases'].values():
            if state['native_status']=='NORMAL_END_PENDING_VALIDATION':
                state.update(status='FAIL',native_status='NORMAL_END_WITH_FAILED_VALIDATION',numerical_status='FAIL',error=str(exc))
            elif state['solver_calls'] and state['native_status']=='NOT_RUN':
                state.update(status='FAIL',native_status='FAIL',error=str(exc))
        summary.update(status='FAIL',error=str(exc),numerical_status='FAIL' if any(s['numerical_status']=='FAIL' for s in summary['cases'].values()) else 'NOT_RUN')
        statuses={s['native_status'] for s in summary['cases'].values()}
        summary['native_status']=('NORMAL_END_WITH_FAILED_VALIDATION' if 'NORMAL_END_WITH_FAILED_VALIDATION' in statuses else
                                  'FAIL' if 'FAIL' in statuses else 'PARTIAL_COMPLETION' if 'PASS' in statuses else 'NOT_RUN')
        print('Geometry/low-mode task failed: '+str(exc),flush=True)
    finally:
        summary['source_preservation_status']='PASS' if all(p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==v for p,v in protected.items()) else 'FAIL'
        if summary['source_preservation_status']!='PASS':summary.update(status='FAIL',error='Protected source changed.')
        save(root,summary)
    return summary
