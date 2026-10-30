"""Read existing hybrid native results without preparing inputs or invoking solvers."""

import copy
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran.output_layout import describe_task_directory, output_entry, plot_path


def require_native(directory, *, solution=144, database=False):
    directory=Path(directory)
    inputs=set()
    def include(path):
        path=path.resolve()
        if path in inputs:return
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('Missing existing native input: '+str(path))
        inputs.add(path)
        text=path.read_text(encoding='ascii')
        for name in re.findall(r"(?im)^\s*INCLUDE\s+['\"]([^'\"]+)['\"]",text):
            include(path.parent/name)
        for name in re.findall(r"(?im)^\s*ASSIGN\s+RAERO\s*=\s*['\"]([^'\"]+)['\"]",text):
            master=(path.parent/name).resolve()
            for p in (master,master.with_suffix('.DBALL')):
                if not p.is_file() or not p.stat().st_size:
                    raise ValueError('Missing existing rigid database: '+str(p))
                inputs.add(p)
    include(directory/f'main_sol{solution}.bdf')
    outputs=[directory/f'main_sol{solution}.{ext}' for ext in ('f06','f04','log','op2')]
    if solution==144:outputs.append(directory/'structural_airloads.op4')
    if database:outputs.extend(directory/f'main_sol{solution}.{ext}' for ext in ('MASTER','DBALL'))
    if any(not p.is_file() or not p.stat().st_size for p in outputs):
        raise ValueError('Incomplete existing native outputs: '+str(directory))
    if min(p.stat().st_mtime_ns for p in outputs)<max(p.stat().st_mtime_ns for p in inputs):
        raise ValueError('Existing native outputs predate their inputs: '+str(directory))
    text=outputs[0].read_text(errors='replace');log=outputs[2].read_text(errors='replace')
    if 'END OF JOB' not in text or 'FATAL' in text or not re.search(r'Analysis complete\s+0',log):
        raise ValueError('Existing native completion is unconfirmed: '+str(directory))


def load_previous(config):
    root=config.output_dir_path.resolve()
    state=json.loads((root/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    if (state.get('label')!='CBAERO_HYBRID_TRIM' or Path(state['output_dir']).resolve()!=root
            or state.get('control_effect_source')!='caero'):
        raise ValueError('Postprocessing requires existing CAERO hybrid results in the configured directory.')
    options=config.sol144_cbaero_hybrid
    if options.get('control_effect_source')!='caero':
        raise ValueError('Postprocessing requires the configured CAERO control source.')
    if state.get('trim_mode','fixed_alpha')!=options.get('trim_mode','fixed_alpha'):
        raise ValueError('Existing hybrid trim mode differs from the configuration.')
    if state.get('trim_reference_method','point')!=options.get('trim_reference_method','point'):
        raise ValueError('Existing trim reference differs from the configuration.')
    if options.get('reference_baseline_dir') and Path(state['reference_baseline_dir']).resolve()!=Path(options['reference_baseline_dir']).resolve():
        raise ValueError('Existing reference baseline differs from the configuration.')
    if state.get('trim_mode')=='fixed_load_factor' and state['target_upward_load_factor']!=options['target_upward_load_factor']:
        raise ValueError('Existing prescribed load factor differs from the configuration.')
    return state


def postprocess_hybrid(config, previous, *, run_requested=False):
    from project_io.cbaero_fem_reader import read_fem,read_native_msh,match_mesh
    from Nastran.cbaero_loads import mapped_pressure_loads
    from Nastran.cbaero_control import solve_derivative
    from Nastran.cbaero_hybrid import selected_cases
    from Nastran.cbaero_hybrid_run import read_case
    from Nastran.shell_wingbox_sensitivity import read_native_modal
    from Nastran.sol144_shell_wingbox import aerodynamic_meshes
    from Nastran.structure_sections import _model_mass
    from Nastran.structure_trim import _read_structure,with_reference_origin

    root=config.output_dir_path.resolve();local=copy.deepcopy(config)
    summary=copy.deepcopy(previous)
    summary.update(run_requested=False,postprocess_only=True,status='RUNNING',cases={},final_case='mesh_7296')
    for key in ('error','failure_reason','rigid_trim_prediction','twist_comparison','historical_validation'):
        summary.pop(key,None)
    model=_read_structure(root/'structure.bdf');mass=_model_mass(model)
    baseline_dir=config.sol144_cbaero_hybrid.get('reference_baseline_dir')
    if baseline_dir:
        baseline=Path(baseline_dir).resolve()
        if (baseline/'structure.bdf').read_bytes()!=(root/'structure.bdf').read_bytes():
            raise ValueError('Reference correction must preserve the baseline physical structure.')
        old=json.loads((baseline/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        require_native(old['final_directory'])
    if not np.isclose(mass['mass_kg'],previous['mass_properties']['mass_kg'],rtol=1e-10):
        raise ValueError('Existing structure mass differs from the saved hybrid model.')
    condition=previous['exports'][0]['condition']
    if any(abs(condition[k]-v)>1e-8 for k,v in (('mach',4.),('alpha_deg',0.),('beta_deg',0.))):
        raise ValueError('Existing baseline is not Ma=4, alpha=beta=0.')
    if abs(condition['q_pa']-config.q_inf)>.01:
        raise ValueError('Existing dynamic pressure differs from the configuration.')
    local.q_inf=condition['q_pa'];local.reference_point=tuple(mass['cg_m'])
    summary['mass_properties']=mass
    record=summary['exports'][0]
    if Path(record['source_directory']).resolve()!=Path(config.sol144_cbaero_hybrid['sources'][0]['directory']).resolve():
        raise ValueError('Existing pressure source differs from the configuration.')
    surface=read_fem(record['fem'],record['lod'])
    source=Path(record['source_directory']);native=read_native_msh(source/(source.name+'.msh'))
    _,faces=match_mesh(native,surface);surface.physical_regions=native.region_ids[faces]
    with (root/'results_analysis/surface_structure_identity.csv').open(encoding='utf-8-sig',newline='') as stream:
        identity=list(csv.DictReader(stream))
    nodes={int(r['fem_id']):int(r['structural_id']) for r in identity if r['record']=='NODE'}
    surface_ids=[nodes[int(n)] for n in surface.node_ids]
    xyz=np.array([model.nodes[n].xyz for n in surface_ids])
    if not np.allclose(xyz,surface.xyz,rtol=0.,atol=1e-10):
        raise ValueError('Existing FEM and structural coordinates differ.')
    f0,_,_,_,_=mapped_pressure_loads(surface,native,surface,native,summary['pressure_state'][0]['p_inf_pa'])
    modal=previous['modal'];modal_dir=Path(modal.get('source_directory',modal['directory']))
    structure=Path(modal.get('structure_path',root/'structure.bdf'))
    if structure.read_bytes()!=(root/'structure.bdf').read_bytes():
        raise ValueError('Existing modal structure is different from the hybrid structure.')
    require_native(modal_dir,solution=103)
    state,rows,_=read_native_modal(model,modal_dir,'FEM_E0',structure_path=structure)
    if state['status']!='PASS':raise ValueError('Existing free modal checks failed.')
    state.update(reused_native=True,source_directory=str(modal_dir),structure_path=str(structure))
    summary['modal']=state
    cases=selected_cases(local);counts=tuple(sorted({c[1] for c in cases}))
    meshes=aerodynamic_meshes(local.sol144_cbaero_hybrid['caero_bundle'],local,counts=counts)
    meshes={n:with_reference_origin(aero,mass['cg_m'],local) for n,aero in meshes.items()}
    operators={};summary['alpha_effect']={};summary['control_effect']={};summary['rigid_trim']={}
    for count,aero in meshes.items():
        operators[count]={}
        for variable,key in (('ELEV','control_effect'),('ANGLEA','alpha_effect')):
            if variable=='ANGLEA' and previous.get('trim_mode')!='fixed_load_factor':continue
            saved=previous[key][str(count)]
            units=[(r.get('alpha_deg') if variable=='ANGLEA' else r['delta_deg'],
                    SimpleNamespace(output_dir=r['directory'])) for r in saved['units']]
            operator,info=solve_derivative(units,local,root,model,surface_ids,mass,aero,count,
                variable=variable,reference_root=local.sol144_cbaero_hybrid.get('reference_result_dir') if variable=='ELEV' else None,
                read_only=True)
            summary[key][str(count)]=info;operators[count][variable]=operator
        directory=root/f'rigid_aero_{count}';require_native(directory,database=True)
        rigid=read_case(local,directory,model,aero,mass,surface_ids,f0,operators[count]['ELEV'],
            falpha=operators[count].get('ANGLEA'))
        rigid.update(reused_native=True,box_count=count,sol144_aestol=1e-8)
        summary['rigid_trim'][str(count)]={k:v for k,v in rigid.items() if k!='displacements'}
    results=[]
    for name,count,tol in cases:
        directory=root/name;require_native(directory)
        case_config=copy.deepcopy(local);case_config.sol144_aestol=tol
        case=read_case(case_config,directory,model,meshes[count],mass,surface_ids,f0,operators[count]['ELEV'],
            falpha=operators[count].get('ANGLEA'))
        case.update(reused_native=True,box_count=count,sol144_aestol=tol)
        results.append((name,meshes[count],case))
        summary['cases'][name]={k:v for k,v in case.items() if k!='displacements'}
    return _publish_existing(local,model,mass,results,summary,rows,run_requested=False)


@output_entry
def _publish_existing(config,model,mass,results,summary,rows,*,run_requested=False):
    """Start the output session only after all selected native checks have passed."""
    from Nastran.cbaero_hybrid_report import publish
    from Nastran.sol144_results import write_csv
    root=config.output_dir_path.resolve()
    if 'pilot_1g' in summary:
        pilot=summary['pilot_1g']
        summary['pilot_1g']=dict(pilot,status='NOT_RUN',historical_status=pilot.get('historical_status',pilot['status']))
    write_csv(root/'results_analysis/modal_frequencies.csv',rows)
    for key,filename in (('alpha_effect','caero_alpha_effectiveness.csv'),('control_effect','caero_control_effectiveness.csv')):
        if not summary[key]:continue
        write_csv(root/'results_analysis'/filename,[dict(box_count=int(n),variable=info['variable'],axis=axis,
            units='N/rad' if i<3 else 'N*m/rad',derivative=info['resultant_per_rad'][i],
            coefficient_per_rad=info['body_coefficients_per_rad'][i],half_step_relative_error=info['half_step_relative_error'])
            for n,info in summary[key].items() for i,axis in enumerate(('Fx','Fy','Fz','Mx','My','Mz'))])
    for name in ('cbaero_panel_pressure_loads.csv','cbaero_region_resultants.csv','cbaero_source_comparison.csv','surface_structure_identity.csv'):
        plot_path(root/'results_analysis'/name)
    for record in summary['exports']:
        describe_task_directory(Path(record['fem']).parents[1],'读取已有CBTPS无裕量FEM／LOD；本次未导出。',
            inputs=[record['fem'],record['lod']],state=dict(status='PASS',reused_native=True))
    for key,prefix,purpose in (('alpha_effect','alpha','读取已有攻角试算载荷并提取每rad导数。'),
                               ('control_effect','control','读取已有舵偏试算载荷并提取每rad舵效。')):
        for count,info in summary[key].items():
            describe_task_directory(root/f'{prefix}_{count}',purpose,parameters={'气动box数':int(count)},state=info)
            for unit in info['units']:
                describe_task_directory(unit['directory'],purpose,state=unit)
    for count,case in summary['rigid_trim'].items():
        describe_task_directory(root/f'rigid_aero_{count}','读取既有外部刚性配平和数据库；本次未求解。',
            parameters={'气动box数':int(count),'AESTOL':1e-8},state=case)
    describe_task_directory(root/'sol103','读取既有自由模态；本次不生成模型或求解。',state=summary['modal'])
    for name,_,case in results:
        count,tol=case['box_count'],case['sol144_aestol']
        describe_task_directory(root/name,'读取已有柔性配平；mesh_7296为最终采用，其他为显式请求的验证。',
            parameters={'气动box数':count,'AESTOL':tol},depends_on=[root/f'rigid_aero_{count}/main_sol144.MASTER'])
    publish(config,root,model,mass,results,summary)
    return summary
