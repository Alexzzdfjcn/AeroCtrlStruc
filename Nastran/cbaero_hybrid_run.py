"""Native solves and checks for the CBAERO rigid / CAERO flexible workflow."""

import copy
import json
import re
from pathlib import Path

import numpy as np

from Nastran.cbaero_hybrid_native import (prepare_pilot, run_job, write_external_mesh,
                                         preserve_identical_inputs, write_job, write_trim)
from Nastran.cbaero_loads import resultant
from Nastran.output_layout import describe_task_directory
from Nastran.sol144_results import aerodynamic_coefficients, print_half_width, write_csv
from Nastran.structure_trim import native_mass_check, with_reference_origin, write_actual_cg_constraints


def trim_values(text):
    title = 'AEROELASTIC TRIM VARIABLES'
    if text.count(title) != 1:
        raise ValueError('Expected one native trim state.')
    values, rows = {}, []
    for line in text.split(title, 1)[1].splitlines():
        match = re.match(r'\s*(\d+)\s+(ANGLEA|PITCH|URDD3|URDD5|ELEV)\s+.*?\b(FIXED|FREE)\s+([+\-\d.ED]+)', line)
        if match:
            value = float(match[4].replace('D','E'))
            if match[2] in values or not np.isfinite(value):
                raise ValueError('Duplicate or non-finite trim variable.')
            values[match[2]] = value
            rows.append(dict(label=match[2], state=match[3], native_value=value, raw_value=match[4],
                value_deg=float(np.rad2deg(value)) if match[2] in ('ANGLEA','ELEV') else ''))
            if len(values) == 5:
                break
    if set(values) != {'ANGLEA','PITCH','URDD3','URDD5','ELEV'}:
        raise ValueError('The fixed-alpha / free-elevator native trim variables are incomplete.')
    return values, rows


def native_loads(directory, count):
    from pyNastran.op4.op4 import read_op4
    matrices = read_op4(Path(directory)/'structural_airloads.op4')
    if 'PRG' not in matrices:
        raise ValueError('Native structural rigid aerodynamic loads are missing.')
    result = {}
    for name in ('PRG','PERG','PIRG'):
        data = np.asarray(matrices[name].data) if name in matrices else np.zeros((6*count, 1))
        if data.shape != (6*count, 1) or not np.isfinite(data).all():
            raise ValueError(f'Incomplete / non-finite native {name} G-set loads.')
        result[name] = data[:, 0].reshape(count, 6).astype(float)
    return result


def six_resultant(xyz, loads, cg):
    value = resultant(xyz, loads[:, :3], np.asarray(cg))
    value[3:] += loads[:, 3:].sum(axis=0)
    return value


def common_structure_modal(config,model,root,run_requested):
    """SOL103 and both SOL144 configurations share the one structural INCLUDE."""
    from Nastran.pynastran_adapter import write_case_control_deck
    from Nastran.structure_native import _native_job
    from Nastran.shell_wingbox_sensitivity import read_native_modal
    directory=root/'sol103';directory.mkdir(exist_ok=True)
    main=directory/'main_sol103.bdf'
    with preserve_identical_inputs([main]):
        write_case_control_deck(main,103,'FEM reference structure free modes',[],
            ['ECHO = NONE','RESVEC = NO','METHOD = 1','DISPLACEMENT(PLOT) = ALL'],
            ['PARAM,POST,-1','PARAM,GRDPNT,0','EIGRL,1,,,50,,,,MASS',"INCLUDE '../structure.bdf'"])
    if not run_requested:
        return dict(status='PREPARED_NOT_RUN',solution=103,directory=str(directory)),[],None
    reference=config.sol144_cbaero_hybrid.get('reference_result_dir')
    if reference:
        source=Path(reference).resolve()
        prior=source/'sol103'
        source_structure=source/'structure.bdf'
        saved=source/'results_analysis/analysis_summary.json'
        if not (prior/'main_sol103.op2').is_file() and saved.is_file():
            modal=json.loads(saved.read_text(encoding='utf-8')).get('modal',{})
            if modal.get('reused_native') and modal.get('source_directory') and modal.get('structure_path'):
                prior=Path(modal['source_directory']);source_structure=Path(modal['structure_path'])
        outputs=[prior/f'main_sol103.{ext}' for ext in ('f06','f04','log','op2')]
        if (source_structure.is_file() and source_structure.read_bytes()==(root/'structure.bdf').read_bytes()
                and all(p.is_file() and p.stat().st_size for p in outputs)):
            inputs=[source_structure,prior/'main_sol103.bdf']
            fresh=min(p.stat().st_mtime_ns for p in outputs)>=max(p.stat().st_mtime_ns for p in inputs)
            text=outputs[0].read_text(errors='replace');log=outputs[2].read_text(errors='replace')
            if fresh and 'END OF JOB' in text and 'FATAL' not in text and re.search(r'Analysis complete\s+0',log):
                state,rows,table=read_native_modal(model,prior,'FEM_E0',structure_path=source_structure)
                state.update(reused_native=True,structure_path=str(source_structure),source_directory=str(prior))
                return state,rows,table
    outputs=[directory/f'main_sol103.{ext}' for ext in ('f06','f04','log','op2')]
    fresh=all(p.is_file() and p.stat().st_size for p in outputs)
    fresh=fresh and min(p.stat().st_mtime_ns for p in outputs)>=max(main.stat().st_mtime_ns,(root/'structure.bdf').stat().st_mtime_ns)
    if fresh:
        text=outputs[0].read_text(errors='replace');log=outputs[2].read_text(errors='replace')
        fresh='END OF JOB' in text and 'FATAL' not in text and bool(re.search(r'Analysis complete\s+0',log))
    if not fresh:
        if config.sol144_cbaero_hybrid.get('trim_reference_method')=='fuselage_area_mean':
            raise ValueError('Reference correction requires a compatible existing SOL103; no modal solve is authorized.')
        _native_job(directory,config,103,True)
    state,rows,table=read_native_modal(model,directory,'FEM_E0',structure_path=root/'structure.bdf')
    state.update(reused_native=fresh,structure_path=str(root/'structure.bdf'))
    obsolete=directory/'structure.bdf'
    if obsolete.is_file():
        obsolete.unlink()
    return state,rows,table


def native_pilot(config, root):
    """Check rigid degeneration and reproduce an identical internal rigid operator."""
    root=Path(root)
    describe_task_directory(root, '小型原生刚性／柔性接口验证：零弹性反馈退化、同刚性算子复现及线性舵效组合。')
    purposes = {
        'rigid_aero': '小算例外部刚性载荷算子及数据库。',
        'flexible_aeqr0': '关闭弹性反馈，核对与刚性配平退化一致。',
        'flexible': '启用内部弹性反馈的小算例混合配平。',
        'flexible_aeqr0_zero_elevator': '零舵偏且关闭弹性反馈，核对恢复基准压力载荷。',
        'internal_unit_alpha': '内部CAERO单位攻角载荷，供同算子复现使用。',
        'internal_unit_elevator': '内部CAERO单位舵偏载荷，供同算子复现使用。',
        'matched_rigid': '用内部CAERO载荷建立相同的外部刚性算子。',
        'internal_flexible': '内部CAERO原生柔性配平对照。',
        'matched_flexible': '相同外部刚性算子与内部弹性反馈组合，与原生CAERO对照。',
    }
    for name, purpose in purposes.items():
        describe_task_directory(root/name, purpose)
    saved=root/'results_analysis/analysis_summary.json'
    if saved.is_file():
        prior=json.loads(saved.read_text(encoding='utf-8'))
        names=('rigid_aero','flexible_aeqr0','flexible','flexible_aeqr0_zero_elevator','internal_unit_alpha','internal_unit_elevator',
               'matched_rigid','internal_flexible','matched_flexible')
        fresh=prior.get('status')=='PASS'
        for name in names:
            d=root/name
            inputs=[root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',*d.glob('*.bdf')]
            outputs=[d/f'main_sol144.{ext}' for ext in ('f06','f04','log','op2')]+[d/'structural_airloads.op4']
            fresh=fresh and all(p.is_file() and p.stat().st_size for p in outputs)
            if fresh:
                fresh=min(p.stat().st_mtime_ns for p in outputs)>=max(p.stat().st_mtime_ns for p in inputs)
                text=outputs[0].read_text(errors='replace')
                fresh=fresh and 'END OF JOB' in text and 'FATAL' not in text
        if fresh:
            first,_=trim_values((root/'flexible_aeqr0/main_sol144.f06').read_text(errors='replace'))
            rigid_values,_=trim_values((root/'rigid_aero/main_sol144.f06').read_text(errors='replace'))
            a,_=trim_values((root/'internal_flexible/main_sol144.f06').read_text(errors='replace'))
            b,_=trim_values((root/'matched_flexible/main_sol144.f06').read_text(errors='replace'))
            la=native_loads(root/'internal_flexible',25);lb=native_loads(root/'matched_flexible',25)
            same_loads=all(np.linalg.norm(la[k]-lb[k])<=2e-5*max(np.linalg.norm(la[k]),1.) for k in ('PRG','PERG'))
            zero=native_loads(root/'flexible_aeqr0_zero_elevator',25)
            direct=np.zeros((25,6));direct[np.isclose(np.tile(np.linspace(0.,1.5,5),5),.375),2]=-20.
            same_loads=same_loads and np.allclose(zero['PRG'],direct,rtol=3e-6,atol=1e-6)
            if (abs(rigid_values['ELEV']+.2)<1e-7 and all(abs(first[k]-rigid_values[k])<1e-7 for k in first)
                    and same_loads and all(np.isclose(a[k],b[k],rtol=2e-5,atol=1e-7) for k in ('ELEV','URDD3'))):
                (saved.parent/'文件说明.txt').write_text('analysis_summary.json：原生小算例的双配置连接、刚性退化和同算子复现结果；角度为rad，URDD3为原生载荷因子。\n原生输入输出在同级各算例目录。\n',encoding='utf-8')
                state = dict(prior,reused_native=True)
                describe_task_directory(root, state=state)
                for name, purpose in purposes.items():
                    describe_task_directory(root/name, purpose, state={'status': 'PASS', 'reused_native': True})
                return state
    root = Path(root); local, rigid, mesh, f0, fd = prepare_pilot(config, root)
    local.sol144_iter_parameter_override = False; local.sol144_aesmeth = None
    run_job(rigid)
    rigid_trim, _ = trim_values((root/'rigid_aero/main_sol144.f06').read_text(errors='replace'))
    if abs(rigid_trim['ELEV']+.2) > 1e-7:
        raise ValueError('External UXVEC / per-radian rigid load interpolation is incorrect.')
    records = []
    for name, aeqr in (('flexible_aeqr0',0.), ('flexible',1.)):
        d = root/name; d.mkdir(exist_ok=True)
        write_trim(d/'trim.bdf', config.q_inf, aeqr=aeqr)
        case = write_job(local,d,root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',d/'trim.bdf',
                         rigid_database=root/'rigid_aero/main_sol144.MASTER')
        run_job(case)
        values,_ = trim_values((d/'main_sol144.f06').read_text(errors='replace'))
        if aeqr == 0. and any(abs(values[k]-rigid_trim[k]) > 1e-7 for k in values):
            raise ValueError('AEQR=0 did not recover the external rigid solution.')
        records.append(dict(case=name, status='PASS', **values))
    d=root/'flexible_aeqr0_zero_elevator';d.mkdir(exist_ok=True)
    write_trim(d/'trim.bdf',config.q_inf,delta=0.,aeqr=0.,free_pitch_acceleration=True)
    run_job(write_job(local,d,root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',d/'trim.bdf',
                     rigid_database=root/'rigid_aero/main_sol144.MASTER'))
    zero=native_loads(d,25)
    if not np.allclose(zero['PRG'][:,:3],f0,rtol=3e-6,atol=1e-6) or np.linalg.norm(zero['PERG'])>1e-6:
        raise ValueError('Zero elevator / AEQR=0 did not recover the prescribed baseline.')
    records.append(dict(case=d.name,status='PASS'))
    # Recover the internal rigid unit loads on the very same structural GRID set.
    bases = []
    for label, alpha, delta in (('alpha',.03,0.), ('elevator',0.,.03)):
        d=root/f'internal_unit_{label}'; d.mkdir(exist_ok=True)
        write_trim(d/'trim.bdf',config.q_inf,alpha=alpha,delta=delta,aeqr=0.,free_pitch_acceleration=True)
        run_job(write_job(local,d,root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',d/'trim.bdf'))
        loads=native_loads(d,25)['PRG']/.03
        if np.max(abs(loads[:,3:])) > 1e-6:
            raise ValueError('This pilot requires translational SPLINE1 rigid unit loads.')
        bases.append(loads[:,:3])
    d=root/'matched_rigid';d.mkdir(exist_ok=True)
    coords=[['CORD2R',1,0,.75,0.,0.,.75,0.,-1.,-.25,0.,0.],
            ['CORD2R',2,0,.75,0.,0.,.75,0.,1.,1.75,0.,0.]]
    write_external_mesh(d/'aero.bdf',mesh,mesh.node_ids,mesh.region_ids,['AEROS',0,1,1.5,4.,6.],
                        coords,2,np.zeros_like(f0),bases[1],config.q_inf,falpha=bases[0])
    write_trim(d/'trim.bdf',config.q_inf,alpha=.03)
    run_job(write_job(local,d,root/'structure.bdf',root/'constraints.bdf',d/'aero.bdf',d/'trim.bdf',rigid=True))
    compared=[]
    for name, database in (('internal_flexible',None),('matched_flexible',d/'main_sol144.MASTER')):
        target=root/name;target.mkdir(exist_ok=True)
        write_trim(target/'trim.bdf',config.q_inf,alpha=.03)
        run_job(write_job(local,target,root/'structure.bdf',root/'constraints.bdf',root/'caero.bdf',target/'trim.bdf',
                          rigid_database=database))
        text=(target/'main_sol144.f06').read_text(errors='replace')
        values,_=trim_values(text)
        compared.append((values,native_loads(target,25)))
        records.append(dict(case=name,status='PASS',**values))
    for key in ('ELEV','URDD3'):
        if not np.isclose(compared[0][0][key],compared[1][0][key],rtol=2e-5,atol=1e-7):
            raise ValueError('Identical internal / external rigid operators did not reproduce native CAERO trim.')
    for key in ('PRG','PERG'):
        a,b=compared[0][1][key],compared[1][1][key]
        if np.linalg.norm(a-b)>2e-5*max(np.linalg.norm(a),1.):
            raise ValueError('Identical rigid operators did not reproduce native structural loads.')
    result=dict(status='PASS', checks=['RIGID_LOAD_OPERATOR_PER_RADIAN','AEQR_ZERO_RIGID_DEGENERATION',
        'ZERO_ELEVATOR_RECOVERS_BASELINE','IDENTICAL_RIGID_OPERATOR_REPRODUCES_CAERO'], cases=records)
    saved.parent.mkdir(parents=True,exist_ok=True)
    saved.write_text(json.dumps(result,indent=2),encoding='utf-8')
    (saved.parent/'文件说明.txt').write_text('analysis_summary.json：原生小算例的双配置连接、刚性退化和同算子复现结果；角度为rad，URDD3为原生载荷因子。\n原生输入输出在同级各算例目录。\n',encoding='utf-8')
    describe_task_directory(root, state=result)
    for record in records:
        describe_task_directory(root/record['case'], purposes[record['case']], state=record)
    return result


def read_case(config, directory, model, caero, mass, surface_ids, f0, fd, *, falpha=None):
    from Nastran.cbaero_hybrid import trim_domain
    from Nastran.structure_native import _op2, solver_messages
    from Nastran.trim_diagnostics import numerical_stability
    directory=Path(directory)
    paths=[directory/f'main_sol144.{suffix}' for suffix in ('f06','f04','log','op2','bdf')]
    if any(not p.is_file() or not p.stat().st_size for p in paths):
        raise ValueError('Native SOL144 outputs are incomplete.')
    text=paths[0].read_text(errors='replace'); log=paths[2].read_text(errors='replace')
    if ('END OF JOB' not in text or not re.search(r'Analysis complete\s+0',log)
            or re.search(r'\b(?:USER|SYSTEM)\s+FATAL MESSAGE\s+\d+',log,re.I)):
        raise ValueError('Native SOL144 completion is unconfirmed.')
    reviewed=[];failures=[]
    # The log's literal heading "Warning/Fatal Message Summary" is not a fatal
    # message. Inspect detailed messages in F06/F04, and normal completion in log.
    for p in paths[:2]:
        for r in solver_messages(p):
            if r['status'] not in ('FAIL','UNVERIFIED'):
                continue
            if ('WARNING MESSAGE 2070 (MTRXIN)' in r['message'] and
                    re.search(r'REQUESTED DMIG MATRIX (WKK|WTFACT|W2GJ|FA2J) IS UNDEFINED',r['context'])):
                reviewed.append('OPTIONAL_AERODYNAMIC_CORRECTION_MATRIX_NOT_REQUESTED')
            else:
                failures.append(r)
    if failures:
        raise ValueError('Native solver messages require resolution: '+str(failures[:3]))
    _,checks,metrics=numerical_stability(text,config)
    rigid_input='AECONFIG = RAERO' in paths[4].read_text(encoding='ascii')
    if rigid_input:
        # Pure AEFORCE input has Qaa=0, hence no aeroelastic feedback iteration.
        checks=[r for r in checks if r['check'] not in ('static_aeroelastic_equation_residual',
                'effective_iteration_controls','requested_iteration_tolerance')]
    if any(r['status']=='FAIL' for r in checks):
        raise ValueError('Native static aeroelastic residual / conditioning failed: '+str(checks))
    residuals=[r for r in metrics if r['metric']=='final_load_epsilon']
    relative=[r['value'] for r in metrics if r['metric']=='final_relative_equation_residual' and isinstance(r['value'],(int,float))]
    if any(r['status'] != 'PASS' for r in native_mass_check(text,mass['mass_kg'],mass['cg_m'])):
        raise ValueError('Native SOL144 mass / CG differs from the actual FEM structure.')
    values,trim_rows=trim_values(text)
    one_g=config.sol144_cbaero_hybrid.get('trim_mode')=='fixed_load_factor'
    if one_g:
        from Nastran.cbaero_one_g import check_trim_state
        check_trim_state(values,trim_rows,config.sol144_cbaero_hybrid['target_upward_load_factor'])
    if (not one_g and abs(values['ANGLEA']) > 1e-10) or abs(values['URDD5']) > 1e-10 or abs(values['PITCH'])>1e-10:
        raise ValueError('Native SOL144 did not retain the requested fixed alpha / pitch conditions.')
    loads=native_loads(directory,len(model.nodes))
    ids=sorted(model.nodes); xyz=np.array([model.nodes[n].xyz for n in ids]);cg=np.array(mass['cg_m'])
    direct=f0+fd*values['ELEV']
    if falpha is not None:direct=direct+falpha*values['ANGLEA']
    positions={n:i for i,n in enumerate(ids)}
    actual=np.array([loads['PRG'][positions[int(n)],:3] for n in surface_ids])
    if np.linalg.norm(actual-direct) > 3e-6*max(np.linalg.norm(direct),1.):
        raise ValueError('Native rigid loads do not reproduce the supplied CBAERO operator.')
    totals={name:six_resultant(xyz,data,cg) for name,data in loads.items()}
    total=totals['PRG']+totals['PERG']
    force_error=abs(total[2]-totals['PIRG'][2])/max(abs(totals['PIRG'][2]),mass['mass_kg']*9.80665*1e-6)
    moment_error=abs(total[4]-totals['PIRG'][4])/(mass['mass_kg']*9.80665*caero.aeros_reference_values[0])
    if force_error>1e-5 or moment_error>1e-5:
        raise ValueError(f'Native free-heave / pitch balance failed: {force_error}, {moment_error}')
    coefficients=aerodynamic_coefficients(text)
    cref,bref,sref=caero.aeros_reference_values
    scales=config.q_inf*sref*np.array([-1.,1.,-1.,-bref,cref,-bref])
    for i,axis in enumerate(('CX','CY','CZ','CMX','CMY','CMZ')):
        row=next(r for r in coefficients if r['coordinate_system']=='BODY' and r['coefficient']==axis)
        for state,expected in (('rigid',totals['PRG'][i]),('elastic_increment',totals['PERG'][i]),('elastic_total',total[i])):
            if abs(row[state]-expected/scales[i])>2e-8+2*print_half_width(row[state+'_raw']):
                raise ValueError('Native full-vehicle coefficients disagree with structural '+state+' loads on '+axis)
    domain=trim_domain(values['ELEV'],config.sol144_cbaero_hybrid.get('allow_linear_extrapolation',True),
                        config.sol144_cbaero_hybrid['elevator_limit_deg'],
                        control_effect_source=config.sol144_cbaero_hybrid.get('control_effect_source','cbaero_secant'))
    if not domain.get('extrapolation_allowed',True):
        raise ValueError('Trim requires unapproved extrapolation.')
    forces=dict(rigid=totals['PRG'].tolist(),elastic_increment=totals['PERG'].tolist(),
                total=total.tolist(),inertial=totals['PIRG'].tolist())
    if one_g:
        from Nastran.cbaero_one_g import decompose_loads,add_coefficients
        points=xyz[[positions[int(n)] for n in surface_ids]]
        components,precision=decompose_loads(f0,falpha,fd,actual,values,trim_rows)
        domain.update(precision,trim_mode='fixed_load_factor',angle_of_attack_deg=float(np.rad2deg(values['ANGLEA'])))
        domain['diagnostic_status']='CAERO_LINEAR_ALPHA_AND_CONTROL'
        for key,data in components.items():forces[key]=resultant(points,data,cg).tolist()
        add_coefficients(coefficients,forces,config.q_inf,caero.aeros_reference_values,values['ANGLEA'])
        if abs(total[2]/(mass['mass_kg']*9.80665)-config.sol144_cbaero_hybrid['target_upward_load_factor'])>1e-5:
            raise ValueError('Native upward load factor does not reach the prescribed target.')
    elif domain.get('control_effect_source')=='caero':
        from Nastran.cbaero_control import add_control_coefficients,control_increment
        raw=next(r['raw_value'] for r in trim_rows if r['label']=='ELEV')
        increment,precision=control_increment(f0,fd,actual,values['ELEV'],print_half_width(raw))
        domain.update(precision)
        points=xyz[[positions[int(n)] for n in surface_ids]]
        forces['cbaero_baseline']=resultant(points,f0,cg).tolist()
        forces['caero_control_increment']=resultant(points,increment,cg).tolist()
        if not np.allclose(np.array(forces['cbaero_baseline'])+forces['caero_control_increment'],
                           totals['PRG'],rtol=3e-6,atol=1e-6):
            raise ValueError('CBAERO baseline plus CAERO control loads disagree with native PRG.')
        add_control_coefficients(coefficients,forces,scales)
    output=_op2(paths[3],['displacements'])
    if len(output.displacements)!=1 or not np.isfinite(next(iter(output.displacements.values())).data).all():
        raise ValueError('Native static displacements are incomplete or non-finite.')
    reference={}
    if config.sol144_cbaero_hybrid.get('trim_reference_method')=='fuselage_area_mean':
        from Nastran.trim_mean_reference import displacement_reference
        reference['mean_reference']=displacement_reference(model,mass['cg_m'],next(iter(output.displacements.values())),
            constraints=directory.parent/'constraints.bdf',skin_pid=1 if config.trim_control_surface=='pilot' else 2)
    return dict(status='PASS', directory=str(directory), **domain, trim=values, trim_rows=trim_rows,
        forces=forces,coefficients=coefficients,
        force_balance_relative_error=force_error,pitch_balance_weight_chord_error=moment_error,
        upward_load_factor=float(total[2]/(mass['mass_kg']*9.80665)),
        reviewed_native_messages=sorted(set(reviewed)),
        max_native_load_epsilon=max((abs(r['value']) for r in residuals),default=None),
        max_native_iterations=max((r['iterations'] for r in residuals),default=None),
        final_relative_equation_residual=relative[-1] if relative else None,
        effective_aestol=None if rigid_input else config.sol144_aestol,
        displacements=output.displacements,**reference)


def run_native_cases(config, options, root, model, surface_ids, mass, surface, f0, fd, summary, run_requested):
    from Nastran.cbaero_hybrid import selected_cases, _summary
    from Nastran.caero_model import write_caero_aerodynamic_model, write_caero_trim
    from Nastran.sol103_shell_wingbox import plot_modes
    from Nastran.output_layout import plot_path
    from Nastran.sol144_shell_wingbox import aerodynamic_meshes
    config=copy.deepcopy(config)
    config.reference_point=tuple(mass['cg_m']); config.active_mass_case='';config.mass_cases={}
    config.q_inf=summary['exports'][0]['condition']['q_pa'];config.aepress_mach=4.;config.trim_angle_of_attack_deg=0.
    cases=selected_cases(config)
    summary['final_case']='mesh_7296'
    meshes=aerodynamic_meshes(options['caero_bundle'],config,counts=tuple(sorted({c[1] for c in cases})))
    meshes={count:with_reference_origin(aero,mass['cg_m'],config) for count,aero in meshes.items()}
    with preserve_identical_inputs([root/'constraints.bdf']):
        reference=write_actual_cg_constraints(model,mass['cg_m'],config,root/'constraints.bdf')
    if isinstance(reference,dict):summary['reference_constraints']=reference
    state,rows,table=common_structure_modal(config,model,root,run_requested)
    summary['modal']=state
    describe_task_directory(root/'sol103', '共享FEM结构的自由模态准备与检查；输入相同时复用既有原生结果。',
        inputs=[root/'structure.bdf'], state=state)
    if rows:
        write_csv(root/'results_analysis/modal_frequencies.csv',rows)
    if table is not None and options.get('trim_mode')!='fixed_load_factor':
        images=[root/'results_analysis'/f'FEM_E0_mode_{row["mode"]}.png'
                for row in rows if row['classification']=='ELASTIC'][:20]
        native_time=(Path(state.get('source_directory',root/'sol103'))/'main_sol103.op2').stat().st_mtime_ns
        if not state.get('reused_native') or any(not p.is_file() or p.stat().st_mtime_ns<native_time for p in images):
            plot_modes(model,table,rows,root/'results_analysis','FEM_E0',mode_count=20)
        else:
            for p in images:
                plot_path(p)
    _summary(root,summary)
    if options.get('control_effect_source')=='caero':
        if options.get('trim_mode')=='fixed_load_factor':
            from Nastran.cbaero_one_g import run_cases
            return run_cases(config,options,root,model,surface_ids,mass,surface,f0,meshes,summary,run_requested)
        from Nastran.cbaero_control import run_control_cases
        return run_control_cases(config,options,root,model,surface_ids,mass,surface,f0,meshes,summary,run_requested)
    aero=meshes[7296]
    directory=root/'rigid_aero';directory.mkdir(exist_ok=True)
    describe_task_directory(directory, 'CBAERO两点差分舵效的外部刚性配置；保存供柔性配置读取的数据库。',
        outputs=['main_sol144.MASTER / .DBALL', 'structural_airloads.op4'])
    write_external_mesh(directory/'external_aero.bdf',surface,surface_ids,surface.physical_regions,
        ['AEROS',0,aero.aeros_rcsid,*aero.aeros_reference_values],aero.coordinate_cards,
        aero.controls[0].left_cid,f0,fd,config.q_inf)
    write_trim(directory/'trim.bdf',config.q_inf)
    rigid=write_job(config,directory,root/'structure.bdf',root/'constraints.bdf',directory/'external_aero.bdf',
                    directory/'trim.bdf',rigid=True)
    prepared=[]
    for name,count,tol in cases:
        d=root/name;d.mkdir(exist_ok=True);local=copy.deepcopy(config);local.sol144_aestol=tol
        with preserve_identical_inputs([d/'caero.bdf',d/'caero_trim.bdf']):
            # Named per-surface monitors add rows absent from the external rigid
            # database. Keep the same native whole-vehicle/hinge monitor set in
            # both configurations; obtain region loads from conservative panels.
            write_caero_aerodynamic_model(meshes[count],None,local,d/'caero.bdf',include_component_monitors=False)
            write_caero_trim(meshes[count],local,d/'caero_trim.bdf')
        local=write_job(local,d,root/'structure.bdf',root/'constraints.bdf',d/'caero.bdf',d/'caero_trim.bdf',
                        rigid_database=directory/'main_sol144.MASTER')
        prepared.append((name,local,meshes[count]))
        describe_task_directory(d, '外部CBAERO刚性载荷与CAERO弹性反馈组合配平，执行气动网格或容差比较。',
            parameters={'气动box数': count, 'AESTOL': tol}, depends_on=[directory/'main_sol144.MASTER'])
    if not run_requested:
        summary['status']='PREPARED_NOT_RUN';return
    summary['pilot']=native_pilot(config,root/'pilot');_summary(root,summary)
    rigid_reused=solve_or_reuse(rigid,[root/'structure.bdf',root/'constraints.bdf'])
    results=[]
    case=read_case(rigid,directory,model,aero,mass,surface_ids,f0,fd)
    case['reused_native']=rigid_reused
    summary['rigid_trim']={k:v for k,v in case.items() if k!='displacements'}
    _summary(root,summary)
    for name,local,aero in prepared:
        print('Checking CBAERO / CAERO hybrid:',name,flush=True)
        reused=solve_or_reuse(local,[root/'structure.bdf',root/'constraints.bdf',directory/'main_sol144.MASTER'])
        case=read_case(local,root/name,model,aero,mass,surface_ids,f0,fd)
        case['reused_native']=reused
        results.append((name,aero,case))
        summary['cases'][name]={k:v for k,v in case.items() if k!='displacements'}
        _summary(root,summary)
    from Nastran.cbaero_hybrid_report import publish
    publish(config,root,model,mass,results,summary)


def solve_or_reuse(config,dependencies):
    directory=Path(config.output_dir)
    inputs=[*directory.glob('*.bdf'),*dependencies]
    outputs=[directory/f'main_sol144.{suffix}' for suffix in ('f06','f04','log','op2')]
    outputs.append(directory/'structural_airloads.op4')
    if any(str(arg).lower()=='scr=no' for arg in config.nastran_command_args):
        outputs.extend([directory/'main_sol144.MASTER',directory/'main_sol144.DBALL'])
    fresh=all(p.is_file() and p.stat().st_size for p in (*inputs,*outputs))
    if fresh:
        fresh=min(p.stat().st_mtime_ns for p in outputs)>=max(p.stat().st_mtime_ns for p in inputs)
    if fresh:
        text=outputs[0].read_text(errors='replace');log=outputs[2].read_text(errors='replace')
        fresh='END OF JOB' in text and 'FATAL' not in text and bool(re.search(r'Analysis complete\s+0',log))
    if not fresh:
        print('Running native SOL144:',directory.name,flush=True)
        run_job(config)
    return fresh
