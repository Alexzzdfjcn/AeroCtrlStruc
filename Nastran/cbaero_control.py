"""Native CAERO elevator derivatives for the CBAERO reference-pressure trim."""

import copy
import re
from pathlib import Path

import numpy as np

from Nastran.cbaero_hybrid_native import preserve_identical_inputs, write_external_mesh, write_job, write_trim
from Nastran.sol144_results import write_csv
from Nastran.output_layout import describe_task_directory


def surface_derivative(node_ids, surface_ids, minus, plus, delta_rad):
    """Keep the native GRID distribution; never discard an unsupported moment."""
    ids=list(map(int,node_ids)); surface=list(map(int,surface_ids))
    if (len(set(ids))!=len(ids) or len(set(surface))!=len(surface)
            or not set(surface).issubset(ids) or delta_rad<=0.):
        raise ValueError('Invalid common GRID identities or control increment.')
    minus=np.asarray(minus,dtype=float);plus=np.asarray(plus,dtype=float)
    if minus.shape!=(len(ids),6) or plus.shape!=minus.shape or not np.isfinite([minus,plus]).all():
        raise ValueError('Incomplete native CAERO control loads.')
    full=(plus-minus)/(2.*delta_rad)
    positions={n:i for i,n in enumerate(ids)}
    rows=[positions[n] for n in surface]
    selected=np.zeros_like(full);selected[rows,:3]=full[rows,:3]
    if np.linalg.norm(full-selected)>3e-6*max(np.linalg.norm(full),1.):
        raise ValueError('Native CAERO control loads contain unmapped GRID loads or nodal moments.')
    if not np.linalg.norm(full):
        raise ValueError('CAERO returned a zero elevator derivative.')
    return full[rows,:3],full


def control_increment(f0,fd,actual,printed_delta,print_half_width):
    """Decompose native loads without amplifying rounded trim angles in a cancellation."""
    f0=np.asarray(f0);fd=np.asarray(fd);actual=np.asarray(actual)
    if not np.linalg.norm(fd):
        raise ValueError('Cannot decompose a zero CAERO control operator.')
    increment=actual-f0
    scale=max(np.linalg.norm(actual),1.)
    error=float(np.linalg.norm(increment-fd*printed_delta)/scale)
    # DMIK's existing real-single input also rounds the supplied complete
    # states. Use the same 3e-6 forward-load check as the native workflow, plus
    # the printed angle interval; do not infer a higher-precision trim angle.
    allowed=3e-6+np.linalg.norm(fd)*print_half_width/scale
    if error>allowed:
        raise ValueError('Native loads disagree with the CAERO control distribution / printed angle.')
    return increment,dict(elevator_print_half_width_rad=print_half_width,
        control_load_reconstruction_relative_error=error)


def add_control_coefficients(rows,forces,scales):
    """BODY / WIND signs at the prescribed zero alpha and sideslip."""
    for row in rows:
        index={'CX':0,'CD':0,'CY':1,'CY-WIND':1,'CZ':2,'CL':2,
               'CMX':3,'CM-ROLL':3,'CMY':4,'CM-PITCH':4,'CMZ':5,'CM-YAW':5}[row['coefficient']]
        scale=scales[index]
        if row['coordinate_system']=='WIND' and index in (0,2,3,5):
            scale=-scale
        for key in ('cbaero_baseline','caero_control_increment'):
            row[key]=forces[key][index]/scale
        row['same_deflection_rigid']=row['rigid']


def read_unit_case(directory,model,mass,delta_deg,*,variable='ELEV'):
    from Nastran.cbaero_hybrid_run import native_loads,trim_values
    from Nastran.structure_native import solver_messages
    from Nastran.structure_trim import native_mass_check
    directory=Path(directory)
    for ext in ('f06','f04','log','op2','bdf'):
        if not (directory/f'main_sol144.{ext}').is_file():
            raise ValueError('Missing CAERO control unit output: '+str(directory))
    text=(directory/'main_sol144.f06').read_text(errors='replace')
    log=(directory/'main_sol144.log').read_text(errors='replace')
    if 'END OF JOB' not in text or not re.search(r'Analysis complete\s+0',log):
        raise ValueError('CAERO control unit did not finish normally: '+str(directory))
    for ext in ('f06','f04'):
        failures=[r for r in solver_messages(directory/f'main_sol144.{ext}') if r['status'] in ('FAIL','UNVERIFIED')]
        if failures:
            raise ValueError('CAERO control unit solver messages require resolution: '+str(failures[:2]))
    if any(r['status']!='PASS' for r in native_mass_check(text,mass['mass_kg'],mass['cg_m'])):
        raise ValueError('CAERO control unit mass/CG changed.')
    trim,_=trim_values(text)
    other='ANGLEA' if variable=='ELEV' else 'ELEV'
    if (abs(trim[other])>1e-10 or abs(trim['PITCH'])>1e-10
            or abs(trim[variable]-np.deg2rad(delta_deg))>1e-8):
        raise ValueError('Native CAERO control unit has the wrong prescribed state.')
    loads=native_loads(directory,len(model.nodes))
    if np.linalg.norm(loads['PERG'])>3e-6*max(np.linalg.norm(loads['PRG']),1.):
        raise ValueError('AEQR=0 control unit contains elastic feedback.')
    return loads['PRG']


def prepare_units(config,root,aero,count,*,variable='ELEV'):
    from Nastran.caero_model import write_caero_aerodynamic_model,write_caero_trim
    directory=root/f'{"control" if variable=="ELEV" else "alpha"}_{count}';directory.mkdir(exist_ok=True)
    describe_task_directory(directory, 'CAERO/ZONA51小角度升降舵试算；正负载荷差分得到每弧度舵效。',
        parameters={'气动box数': count}, inputs=[root/'structure.bdf'],
        outputs=['caero.bdf', '各小角度子算例的structural_airloads.op4'])
    with preserve_identical_inputs([directory/'caero.bdf']):
        write_caero_aerodynamic_model(aero,None,config,directory/'caero.bdf',include_component_monitors=False)
    units=[]
    for degrees in (-1.,1.,-.5,.5) if count==29184 else (-1.,1.):
        label=('minus_' if degrees<0 else 'plus_')+str(abs(degrees)).replace('.','p')
        d=directory/label;d.mkdir(exist_ok=True)
        with preserve_identical_inputs([d/'trim.bdf']):
            write_caero_trim(aero,config,d/'trim.bdf',trim_variables=[
                dict(label='ANGLEA',value=np.deg2rad(degrees) if variable=='ANGLEA' else 0.),dict(label='PITCH',value=0.),
                dict(label='ELEV',value=np.deg2rad(degrees) if variable=='ELEV' else 0.)],aeqr=0.)
        local=write_job(config,d,root/'structure.bdf',root/'constraints.bdf',directory/'caero.bdf',d/'trim.bdf')
        describe_task_directory(d, '固定零攻角、AEQR=0的CAERO舵偏载荷试算；用于舵效差分或半步长核对。',
            parameters={'气动box数': count, '舵偏/°': degrees, 'AEQR': 0}, depends_on=[directory/'caero.bdf'])
        if variable=='ANGLEA':
            describe_task_directory(directory, 'CAERO/ZONA51攻角正负试算与每弧度攻角导数提取。')
            describe_task_directory(d, '零舵偏、AEQR=0的攻角试算，提取刚性攻角导数并检查半步长。',
                parameters={'攻角/°': degrees, '舵偏/°': 0.})
        units.append((degrees,local))
    return units


def solve_derivative(units,config,root,model,surface_ids,mass,aero,count,*,variable='ELEV',reference_root=None,read_only=False):
    from Nastran.cbaero_hybrid_run import six_resultant,solve_or_reuse
    samples={};records=[]
    for degrees,local in units:
        print(f'CAERO {variable} unit: {count} boxes, {degrees:+g} deg',flush=True)
        directory=Path(local.output_dir);source=None
        if reference_root is not None:
            prior=Path(reference_root);candidate=prior/directory.relative_to(root)
            pairs=[(root/'structure.bdf',prior/'structure.bdf'),(root/'constraints.bdf',prior/'constraints.bdf'),
                   (directory.parent/'caero.bdf',candidate.parent/'caero.bdf')]
            pairs += [(p,candidate/p.name) for p in directory.glob('*.bdf')]
            outputs=[candidate/f'main_sol144.{ext}' for ext in ('f06','f04','log','op2')]+[candidate/'structural_airloads.op4']
            if (all(a.is_file() and b.is_file() and a.read_bytes()==b.read_bytes() for a,b in pairs)
                    and all(p.is_file() and p.stat().st_size for p in outputs)
                    and min(p.stat().st_mtime_ns for p in outputs)>=max(b.stat().st_mtime_ns for _,b in pairs)):
                source=candidate.resolve()
        if read_only:
            from Nastran.cbaero_hybrid_postprocess import require_native
            require_native(source or directory)
            reused=True
        else:
            reused=True if source else solve_or_reuse(local,[root/'structure.bdf',root/'constraints.bdf',directory.parent/'caero.bdf'])
        samples[degrees]=read_unit_case(source or directory,model,mass,degrees,variable=variable)
        record=dict(directory=str(directory),status='PASS',reused_native=reused)
        record.update(dict(alpha_deg=degrees,elevator_deg=0.) if variable=='ANGLEA' else dict(delta_deg=degrees))
        if source:record['source_directory']=str(source)
        records.append(record)
        describe_task_directory(directory,state=record)
    ids=sorted(model.nodes)
    mapped,full=surface_derivative(ids,surface_ids,samples[-1.],samples[1.],np.deg2rad(1.))
    error=None
    if .5 in samples:
        _,half=surface_derivative(ids,surface_ids,samples[-.5],samples[.5],np.deg2rad(.5))
        error=float(np.linalg.norm(full-half)/max(np.linalg.norm(full),1.))
        if error>3e-6:
            raise ValueError('CAERO elevator derivative changes with the small-angle step: '+str(error))
    xyz=np.array([model.nodes[n].xyz for n in ids])
    total=six_resultant(xyz,full,mass['cg_m'])
    cref,bref,sref=aero.aeros_reference_values
    scale=config.q_inf*sref*np.array([-1.,1.,-1.,-bref,cref,-bref])
    info=dict(status='PASS',box_count=count,source='NATIVE_CAERO_ZONA51_AEQR_ZERO',
        directory=str(root/f'{"control" if variable=="ELEV" else "alpha"}_{count}'),
        reused_native=all(r['reused_native'] for r in records),
        variable=variable,
        half_step_relative_error=error,resultant_per_rad=total.tolist(),
        body_coefficients_per_rad=(total/scale).tolist(),units=records,
        control_label=aero.controls[0].label,control_cid=aero.controls[0].left_cid,
        control_components=[aero.controls[0].left_component,aero.controls[0].right_component],
        control_ldw=aero.controls[0].ldw)
    return mapped,info


def run_control_cases(config,options,root,model,surface_ids,mass,surface,f0,meshes,summary,run_requested):
    from Nastran.cbaero_hybrid import AXES,selected_cases,_summary
    from Nastran.cbaero_hybrid_run import native_pilot,read_case,solve_or_reuse
    from Nastran.caero_model import write_caero_aerodynamic_model,write_caero_trim
    units={n:prepare_units(config,root,aero,n) for n,aero in meshes.items()}
    summary['control_effect']={str(n):dict(status='PREPARED_NOT_RUN') for n in meshes}
    if not run_requested:
        summary['status']='PREPARED_NOT_RUN';return
    summary['pilot']=native_pilot(config,root/'pilot');_summary(root,summary)
    prepared={};effect_rows=[]
    for count,aero in meshes.items():
        fd,info=solve_derivative(units[count],config,root,model,surface_ids,mass,aero,count)
        summary['control_effect'][str(count)]=info;_summary(root,summary)
        describe_task_directory(root/f'control_{count}', state=info)
        for i,axis in enumerate(AXES):
            effect_rows.append(dict(box_count=count,coordinate_system='BASIC',axis=axis,
                units='N/rad' if i<3 else 'N*m/rad',derivative=info['resultant_per_rad'][i],
                body_coefficient=('CX','CY','CZ','CMX','CMY','CMZ')[i],
                coefficient_per_rad=info['body_coefficients_per_rad'][i],
                half_step_relative_error=info['half_step_relative_error']))
        directory=root/f'rigid_aero_{count}';directory.mkdir(exist_ok=True)
        describe_task_directory(directory, '组合CBAERO基准压力与本档CAERO舵效，生成外部刚性配置数据库。',
            parameters={'气动box数': count}, depends_on=[root/f'control_{count}', root/'cbaero_elev_0'],
            outputs=['main_sol144.MASTER / .DBALL', 'structural_airloads.op4'])
        write_external_mesh(directory/'external_aero.bdf',surface,surface_ids,surface.physical_regions,
            ['AEROS',0,aero.aeros_rcsid,*aero.aeros_reference_values],aero.coordinate_cards,
            aero.controls[0].left_cid,f0,fd,config.q_inf)
        write_trim(directory/'trim.bdf',config.q_inf)
        rigid=write_job(config,directory,root/'structure.bdf',root/'constraints.bdf',directory/'external_aero.bdf',
            directory/'trim.bdf',rigid=True)
        reused=solve_or_reuse(rigid,[root/'structure.bdf',root/'constraints.bdf'])
        case=read_case(rigid,directory,model,aero,mass,surface_ids,f0,fd)
        case['reused_native']=reused
        summary.setdefault('rigid_trim',{})[str(count)]={k:v for k,v in case.items() if k!='displacements'}
        prepared[count]=(fd,directory);_summary(root,summary)
    write_csv(root/'results_analysis/caero_control_effectiveness.csv',effect_rows)
    results=[]
    for name,count,tol in selected_cases(config):
        fd,rigid_dir=prepared[count]
        d=root/name;d.mkdir(exist_ok=True);local=copy.deepcopy(config);local.sol144_aestol=tol
        with preserve_identical_inputs([d/'caero.bdf',d/'caero_trim.bdf']):
            write_caero_aerodynamic_model(meshes[count],None,local,d/'caero.bdf',include_component_monitors=False)
            write_caero_trim(meshes[count],local,d/'caero_trim.bdf')
        local=write_job(local,d,root/'structure.bdf',root/'constraints.bdf',d/'caero.bdf',d/'caero_trim.bdf',
            rigid_database=rigid_dir/'main_sol144.MASTER')
        describe_task_directory(d, '读取对应网格的外部刚性数据库，由CAERO提供弹性反馈并进行混合配平；用于网格或容差比较。',
            parameters={'气动box数': count, 'AESTOL': tol}, depends_on=[rigid_dir/'main_sol144.MASTER'])
        print('Checking CBAERO reference / CAERO control trim:',name,flush=True)
        reused=solve_or_reuse(local,[root/'structure.bdf',root/'constraints.bdf',rigid_dir/'main_sol144.MASTER'])
        case=read_case(local,d,model,meshes[count],mass,surface_ids,f0,fd)
        case['reused_native']=reused;case['control_box_count']=count
        case.update(box_count=count,sol144_aestol=tol)
        results.append((name,meshes[count],case))
        summary['cases'][name]={k:v for k,v in case.items() if k!='displacements'};_summary(root,summary)
    from Nastran.cbaero_hybrid_report import publish
    publish(config,root,model,mass,results,summary)
