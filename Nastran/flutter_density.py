"""Fixed-Mach density-ratio searches, modal truncation and gated MA37 DOE."""

from __future__ import annotations

from Nastran.output_layout import copy_result, open_result, result_exists, result_is_file

import copy
import csv
import hashlib
import math
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.flutter_diagnostics import complex_mac, write_csv
from Nastran.flutter_search import (ModalProjector, adaptive_search, damping_audit, expanded_k,
                                   k_coverage, matched_crossings, numerical_audit, pressure_point,
                                   read_f06_roots, stability_summary, track_branches, write_branch_outputs)
from Nastran.flutter_search import subspace_mac
from Nastran.flutter_search import root_class
from Nastran.flutter_responses import (RESPONSE_FACTORS, critical_responses, design_summary,
    read_mesh_admission, require_aero_method, response_columns, training_rows)
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck


def write_pressure_deck(config, settings, root, mach, count, pressures, k_values, epsilon,
                        *, exclude_rigid=False, imethod=None, verification_epsilon=None):
    imethod = imethod or settings.pk_interpolation
    model = new_bulk_model()
    model.add_eigrl(config.eigrl_id, nd=count, norm='MASS')
    model.add_param('POST',[-1])
    model.add_param('LMODES',[0 if exclude_rigid else count])
    if exclude_rigid:
        model.add_param('LFREQ',[.001])
    model.add_param('VREF',[1.])
    for i in range(0,len(k_values),8):
        model.add_mkaero1([mach],k_values[i:i+8])
    cases=['ECHO = NONE','RESVEC = NO']
    if (config.active_mass_case and config.fuselage_structure_refinement_enabled
            and config.fuselage_frame_mass_distribution=='distributed_element_nsm'):
        cases.append(f'NSM = {config.modal_nsm_set_id}')
    points={}
    states=[(q,epsilon) for q in sorted(pressures)]
    if verification_epsilon is not None:
        states += [(q,verification_epsilon) for q in sorted(pressures)]
    for sid,(q,state_epsilon) in enumerate(states,1):
        point=pressure_point(q,mach,settings.density,sound_speed=settings.sound_speed_m_s)
        if verification_epsilon is not None:
            point['pk_epsilon']=state_epsilon
        points[sid]=point
        offset=23000+3*sid
        model.add_flfact(offset,[point['density_ratio']])
        model.add_flfact(offset+1,[mach])
        model.add_flfact(offset+2,[-point['velocity_m_s']])
        card=model.add_flutter(25000+sid,'PK',offset,offset+1,offset+2,imethod=imethod,
                               nvalue=count-6 if exclude_rigid else count,epsilon=state_epsilon)
        # pyNastran's PK constructor coerces IMETHOD to L; MSC also supports TCUB.
        card.imethod=imethod
        label=f'MACH {mach:g} Q {q:.8g}'
        if verification_epsilon is not None:
            label += f' EPS {state_epsilon:g}'
        cases += [f'SUBCASE {sid}',f'  LABEL = {label}',
                  f'  METHOD = {config.eigrl_id}',f'  FMETHOD = {25000+sid}',
                  '  DISPLACEMENT(PLOT) = ALL','  SVEC(PLOT) = ALL']
    write_bulk_include(model,root/'flutter_parameters.bdf',size=16)
    deck=write_case_control_deck(root/'main_sol145.bdf',145,'MA37 fixed Mach density-ratio flutter',[],cases,
          ["INCLUDE 'structure_model_modal.bdf'","INCLUDE 'surface_beam_modal_coupling.bdf'",
           "INCLUDE 'caero_flutter_model.bdf'","INCLUDE 'flutter_parameters.bdf'"])
    return deck,points


def compare_modal_roots(old,new,*,mac_min=.8,g_absolute=1e-6,check_sign=False):
    comparisons=[]
    for q in sorted({r['dynamic_pressure_pa'] for r in old}):
        a=[r for r in old if r['dynamic_pressure_pa']==q and root_class(r)=='ELASTIC_COMPLEX']
        b=[r for r in new if r['dynamic_pressure_pa']==q and root_class(r)=='ELASTIC_COMPLEX']
        if len(b)<len(a):
            comparisons.append(dict(q=q,status='FAIL',detail='Missing previously elastic roots'))
            continue
        if not a:
            comparisons.append(dict(q=q,status='FAIL',detail='No valid elastic oscillatory roots'))
            continue
        size=max(len(r['coefficients']) for r in a+b)
        def padded(row):
            return np.pad(row['coefficients'],(0,size-len(row['coefficients'])))
        mac=np.array([[complex_mac(padded(x),padded(y)) for y in b] for x in a])
        assignments=list(zip(*linear_sum_assignment(1-mac)))
        for i,j in assignments:
            x,y=a[i],b[j]
            confidence=float(mac[i,j])
            kind='individual'
            if confidence<mac_min:
                cluster=[ii for ii,z in enumerate(a) if abs(z['frequency_hz']-x['frequency_hz'])
                         <=.001*max(1.,x['frequency_hz'])]
                peers=[jj for ii,jj in assignments if ii in cluster]
                if len(cluster)>1 and np.ptp([b[jj]['frequency_hz'] for jj in peers])<=.001*max(1.,y['frequency_hz']):
                    confidence=subspace_mac([padded(a[ii]) for ii in cluster],[padded(b[jj]) for jj in peers])
                    kind='near_multiple_subspace'
            dg=abs(x['nastran_damping_g']-y['nastran_damping_g'])
            df=abs(x['frequency_hz']/y['frequency_hz']-1)
            tol=max(g_absolute,.03*max(abs(x['nastran_damping_g']),abs(y['nastran_damping_g'])))
            sign_ok = (not check_sign or (abs(x['nastran_damping_g'])>g_absolute and
                       abs(y['nastran_damping_g'])>g_absolute and
                       x['nastran_damping_g']*y['nastran_damping_g']>0 and
                       x['eigenvalue_real']*y['eigenvalue_real']>0))
            sign_status = ('NOT_CHECKED' if not check_sign else
                           'UNRESOLVED_NEAR_ZERO' if min(abs(x['nastran_damping_g']),
                                                         abs(y['nastran_damping_g']))<=g_absolute else
                           'CONSISTENT' if sign_ok else 'SIGN_MISMATCH')
            comparisons.append(dict(q=q,old_mode=x['dominant_mode'],new_mode=y['dominant_mode'],
                                    old_branch=x['branch'],new_branch=y['branch'],
                                    old_growth=x['eigenvalue_real'],new_growth=y['eigenvalue_real'],
                                    old_g=x['nastran_damping_g'],new_g=y['nastran_damping_g'],
                                    complex_mac=confidence,match_type=kind,g_difference=dg,g_tolerance=tol,
                                    frequency_relative_difference=df,
                                     growth_sign_consistent=sign_ok,
                                     stability_sign_status=sign_status,
                                     status='PASS' if confidence>=mac_min and df<=.01 and dg<=tol and sign_ok else 'FAIL'))
        matched={j for _,j in assignments}
        growth=any(y['eigenvalue_real']>1e-8 for j,y in enumerate(b) if j not in matched)
        comparisons.append(dict(q=q,status='FAIL' if growth else 'PASS',detail='New elastic-root stability'))
    return comparisons


def benchmark_gate(path):
    required={'native_k_flutter_reference','native_k_divergence_reference','two_elastic_modes',
              'pk_positive_path','dense_positive_path','adaptive_vs_dense_q',
              'adaptive_vs_dense_frequency','adaptive_vs_dense_branch','pk_tolerance_k_refinement',
              'reference_source_unchanged'}
    p=Path(path)
    if not result_is_file(p):
        return False,'Official benchmark acceptance file is missing'
    with open_result(p, encoding='utf-8',newline='') as file:
        rows=list(csv.DictReader(file))
    passed={r['check'] for r in rows if r['status']=='PASS'}
    return required.issubset(passed) and all(r['status']=='PASS' for r in rows),'; '.join(sorted(required-passed))


def verify_parameterization(config,settings,root,projector,mach,count,k_values):
    from Nastran.flutter import write_flutter_deck
    from Nastran.runner import run_nastran
    directory=root/'parameterization_check'
    directory.mkdir(exist_ok=True)
    for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf'):
        copy_result(root/name,directory/name)
    velocity=mach*settings.sound_speed_m_s
    q=.5*settings.density*velocity**2
    _,points=write_pressure_deck(config,settings,directory,mach,count,[q],k_values,settings.epsilon)
    def solve():
        run=run_nastran(directory,config,bdf_filename='main_sol145.bdf')
        rows=read_f06_roots(run.output_files['f06'],settings.density,points=points)
        checks=numerical_audit(run.output_files['f06'],rows,count)
        if any(r['status']=='FAIL' for r in checks):
            raise ValueError('Parameterization consistency run failed numerical validation.')
        return projector.subset(count).attach(run.output_files['op2'],rows)
    density=solve()
    write_flutter_deck(config,settings,directory,[mach],count,[velocity],k_values,
                       settings.epsilon,eigenvector_velocities=[velocity])
    fixed_density=solve()
    checks=compare_modal_roots(density,fixed_density)
    for check in checks:
        if 'frequency_relative_difference' in check:
            check['status']='PASS' if (check['complex_mac']>=.999 and
                check['frequency_relative_difference']<=1e-5 and check['g_difference']<=1e-8) else 'FAIL'
    write_csv(config.diagnostics_dir_path/'flutter_parameterization_consistency.csv',checks)
    if any(r['status']=='FAIL' for r in checks):
        raise ValueError('The two pressure parameterizations disagree at the same physical state.')
    return checks


def run_density_analysis(config,result,base,settings,mesh,caero,hashes,*,run_requested,sequential):
    from cpylog import SimpleLogger
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.analysis_sequence import SolverStages
    from Nastran.case_control import write_main_sol103
    from Nastran.modal_diagnostics import write_modal_result_csvs
    from Nastran.runner import run_nastran
    root,diag=config.output_dir_path,config.diagnostics_dir_path
    files=result.generated_files
    chord=caero.aeros_reference_values[0]
    speed=min(settings.machs)*settings.sound_speed_m_s
    k_values=np.geomspace(.001,max(1.,1.2*math.pi*200*chord/speed),settings.reduced_frequency_count).tolist()
    q_op=.5*settings.density*speed**2
    files['main_sol145'],_=write_pressure_deck(config,settings,root,settings.machs[0],settings.mode_counts[0],
                                   [.5*q_op,q_op,1.5*q_op],k_values,settings.epsilon)
    files['flutter_parameters']=root/'flutter_parameters.bdf'
    if not run_requested:
        return result
    stages=SolverStages(config,run_nastran)
    if result_exists(stages.path):
        with open_result(stages.path, encoding='utf-8',newline='') as file:
            stages.rows=list(csv.DictReader(file))
    # A single largest mass-normalized basis provides a common modal coordinate system.
    largest=settings.mode_counts[-1]
    variant=copy.deepcopy(base)
    variant.sol103_num_modes=largest
    write_main_sol103(variant,files['main_sol103'],'structure_model_modal.bdf',
                      'surface_beam_modal_coupling.bdf','structure_constraints.bdf')
    modal_run=stages.run(103,stage=f'sol103_common_basis_{largest}')
    result.nastran_runs['sol103']=modal_run
    summary,components=write_modal_result_csvs(modal_run.output_files['op2'],mesh,
                    result.equivalent_beam_model,variant,diag)
    files['modal_summary_csv'],files['modal_component_displacement_csv']=summary,components
    projector=ModalProjector(modal_run.output_files['op2'],node_ids={n.structural_nid for n in mesh.nodes})
    k_values=np.geomspace(.001,max(1.,1.2*math.pi*max(projector.frequencies)*chord/speed),
                         settings.reduced_frequency_count).tolist()
    structural=read_bdf(str(root/'structure_model_modal.bdf'),punch=True,xref=False,log=SimpleLogger(level='warning'))
    from pyNastran.bdf.case_control_deck import CaseControlDeck
    structural.case_control_deck = CaseControlDeck([])
    audit=damping_audit(structural)
    write_csv(diag/'flutter_damping_audit.csv',audit)
    if any(r['status']=='FAIL' for r in audit):
        raise ValueError('MA37 zero structural damping audit failed.')
    history,coverage_history,checks_history,modal_checks,gate_rows=[],[],[],[],[]
    summary_rows=[]
    response_rows=[]
    from Nastran.caero_convergence import coupling_signature
    geometry_signature = coupling_signature(caero)
    admission = read_mesh_admission(config,settings,hashes,geometry_signature,settings.machs[0],50)
    if admission['status']=='PASS':
        k_values = admission['k_values']
    current_count=None
    current_projector=None
    def solve_at(mach,count,pressures,directory,epsilon=None,table=None):
        nonlocal k_values,current_count,current_projector
        if count!=current_count:
            current_projector=projector.subset(count)
            current_count=count
        local=list(table or k_values)
        for attempt in range(3):
            _,points=write_pressure_deck(config,settings,directory,mach,count,pressures,local,
                                         epsilon or settings.epsilon)
            print(f'SOL145 density search: Mach={mach:g}, modes={count}, q points={len(points)}',flush=True)
            stage=dict(stage=f'sol145_ma_{mach:g}_modes_{count}_points_{len(points)}',status='RUNNING',
                       returncode='',elapsed_seconds='',error='')
            stages.rows.append(stage)
            stages.write()
            run=run_nastran(directory,config,bdf_filename='main_sol145.bdf')
            stage.update(returncode=run.returncode,elapsed_seconds=run.elapsed_seconds)
            rows=read_f06_roots(run.output_files['f06'],settings.density,points=points)
            checks=numerical_audit(run.output_files['f06'],rows,count)
            checks_history.extend(dict(mach=mach,mode_count=count,**r) for r in checks)
            write_csv(diag/'flutter_numerical_checks.csv',checks_history)
            if any(c['status']=='FAIL' for c in checks):
                raise ValueError('Density-route SOL145 numerical audit failed.')
            rows=current_projector.attach(run.output_files['op2'],rows)
            valid=[r for r in rows if r['root_type']=='oscillatory' and r['frequency_hz']>1e-3]
            coverage=k_coverage(valid,chord,[mach],local)
            coverage_history.extend(dict(mach=mach,mode_count=count,**r) for r in coverage)
            write_csv(diag/'flutter_reduced_frequency_coverage.csv',coverage_history)
            if any(c['formula_status']=='FAIL' for c in coverage):
                raise ValueError('Printed k differs from physical reduced frequency.')
            if all(c['coverage_status']=='PASS' for c in coverage):
                k_values=local
                for name,digest in hashes.items():
                    if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
                        raise ValueError('Accepted structural include changed.')
                result.nastran_run=run
                result.nastran_runs['sol145']=run
                stage['status']='PASS'
                stages.write()
                return rows
            stage.update(status='RETRY',error='Reduced-frequency table expansion required')
            stages.write()
            local=expanded_k(valid,chord,local)
        raise ValueError('Reduced-frequency coverage failed after two expansions.')
    def study(mach,directory,counts):
        nonlocal k_values
        method = require_aero_method(settings,mach)
        operating=.5*settings.density*(mach*settings.sound_speed_m_s)**2
        required=settings.required_dynamic_pressure_factor*operating
        previous=None
        critical=None
        converged=False
        for count in counts:
            def progress(rows,iterations):
                write_branch_outputs(directory/'diagnostics',rows)
                write_csv(directory/'diagnostics'/'flutter_points.csv',
                          [{k:v for k,v in r.items() if k not in {'coefficients','modal_weights'}} for r in rows])
                history.extend(dict(mach=mach,mode_count=count,**r) for r in iterations[-1:])
                write_csv(diag/'flutter_search_history.csv',history)
            rows,critical,_,status=adaptive_search(lambda qs:solve_at(mach,count,qs,directory),operating,
                         q_req=required,extensions=settings.pressure_extension_factors,
                         tolerance=settings.relative_q_bracket_tolerance,on_iteration=progress,
                         required_factors=RESPONSE_FACTORS)
            if previous is not None:
                common_q=sorted({r['dynamic_pressure_pa'] for r in previous[0]} |
                                {r['dynamic_pressure_pa'] for r in rows})
                old_rows,_=track_branches(solve_at(mach,previous[1],common_q,directory))
                rows,_=track_branches(solve_at(mach,count,common_q,directory))
                comparison=compare_modal_roots(old_rows,rows)
                modal_checks.extend(dict(mach=mach,old_count=previous[1],new_count=count,**r) for r in comparison)
                old_cross,new_cross=matched_crossings(old_rows),matched_crossings(rows)
                if old_cross or new_cross:
                    ok=(bool(old_cross) and bool(new_cross) and
                        abs(old_cross[0]['q_f']/new_cross[0]['q_f']-1)<=.03 and
                        abs(old_cross[0]['f_f']/new_cross[0]['f_f']-1)<=.03 and
                        old_cross[0]['mode_f']==new_cross[0]['mode_f'])
                    comparison.append(dict(status='PASS' if ok else 'FAIL'))
                    modal_checks.append(dict(mach=mach,old_count=previous[1],new_count=count,
                                             detail='Critical q/f/branch convergence',status='PASS' if ok else 'FAIL'))
                converged=all(r['status']=='PASS' for r in comparison)
                write_csv(diag/'flutter_modal_truncation.csv',modal_checks)
                if converged:
                    break
            previous=(rows,count)
        if len(counts)==1:
            converged=True
        crossings=matched_crossings(rows)
        critical=crossings[0] if crossings else None
        if critical:
            q_values=sorted({r['dynamic_pressure_pa'] for r in rows})
            denser=sorted(set(k_values+np.geomspace(min(k_values),max(k_values),2*len(k_values)).tolist()))
            verified,_=track_branches(solve_at(mach,count,q_values,directory,
                                                epsilon=settings.verification_epsilon,table=denser))
            crossings=matched_crossings(verified)
            ok=bool(crossings) and abs(crossings[0]['q_f']/critical['q_f']-1)<=.01
            gate_rows.append(dict(check='pk_tolerance_and_k_refinement',mach=mach,status='PASS' if ok else 'FAIL'))
            converged=converged and ok
            rows=verified
            critical=crossings[0] if crossings else None
        admission = read_mesh_admission(config,settings,hashes,geometry_signature,mach,count)
        if admission['status']=='PASS' and admission['k_values']!=k_values:
            admission = dict(status='UNVERIFIED',detail='MKAERO table differs from the common mesh verification table')
        admitted = admission['status']=='PASS' and converged
        points = critical_responses(rows,operating)
        response_rows.extend(dict(mach=mach,**r) for r in points)
        summary=dict(mach=mach,mode_count=count,modal_truncation='PASS' if converged else 'FAIL',
                     modal_truncation_reference_mach=settings.machs[0],
                     pressure_parameterization=settings.pressure_parameterization,
                     aero_method=method,aero_mesh_convergence=admission['status'],
                     elastic_response_verified=admitted,
                     mesh_admission_detail=admission['detail'],mesh_level='medium',
                     mach_regime='TRANSITIONAL' if mach>=.9 else 'SUBSONIC',
                     result_use='REFERENCE_ONLY' if mach>=.9 else 'TREND_ONLY',
                     high_mach_caveat='Linear DLM excludes shocks/transonic nonlinearities' if mach>=.9 else '',
                     **stability_summary(rows,operating,required,critical,valid=converged,
                                         elastic_validation=admitted),**response_columns(points))
        write_branch_outputs(directory/'diagnostics',rows)
        write_csv(directory/'diagnostics'/'flutter_points.csv',
                  [{k:v for k,v in r.items() if k not in {'coefficients','modal_weights'}} for r in rows])
        write_csv(directory/'diagnostics'/'flutter_summary.csv',[summary])
        summary_rows.append(summary)
        write_csv(diag/'flutter_doe_summary.csv',summary_rows)
        write_csv(diag/'flutter_critical_responses.csv',response_rows)
        write_csv(diag/'flutter_design_summary.csv',[design_summary(summary_rows)])
        training,excluded = training_rows(summary_rows,response_rows,hashes['structure_model_modal.bdf'][:16])
        fields=['design_id','mach','aero_method','q_factor','dynamic_pressure_pa','response','g_crit',
                'primary_response','q_f','qf_elastic_lower_bound','elastic_flutter_status','rigid_body_status',
                'mesh_level','mesh_quality','mesh_response_convergence','validity','status']
        write_csv(diag/'kriging_ase_training.csv',training,fields=fields)
        write_csv(diag/'kriging_ase_excluded.csv',excluded,fields=fields)
        gate_rows.append(dict(check='modal_truncation',mach=mach,status='PASS' if converged else 'FAIL'))
        write_csv(diag/'flutter_doe_admission.csv',gate_rows)
        return count,converged
    count,ok=study(settings.machs[0],root,settings.mode_counts)
    benchmark_path=Path(settings.benchmark_summary)
    if not benchmark_path.is_absolute():
        benchmark_path=config.base_dir/benchmark_path
    accepted,reason=benchmark_gate(benchmark_path)
    gate_rows.append(dict(check='official_benchmark',mach=settings.machs[0],status='PASS' if accepted else 'FAIL',detail=reason))
    write_csv(diag/'flutter_doe_admission.csv',gate_rows)
    if not ok:
        raise ValueError('Modal truncation failed at the finite 70-mode limit; DOE was not run.')
    if settings.doe_machs and not accepted:
        raise ValueError('Official benchmark has not passed; DOE was not run.')
    if settings.doe_machs and settings.mesh_convergence_manifest:
        production = [read_mesh_admission(config,settings,hashes,geometry_signature,m,count)
                      for m in (.6,.8)]
        for mach,admission in zip((.6,.8),production):
            consistent = admission['status']=='PASS' and admission['k_values']==k_values
            gate_rows.append(dict(check='production_aero_mesh',mach=mach,
                                  status='PASS' if consistent else 'FAIL',detail=admission['detail']))
        write_csv(diag/'flutter_doe_admission.csv',gate_rows)
        if any(r['status']=='FAIL' for r in gate_rows if r['check']=='production_aero_mesh'):
            raise ValueError('Medium/fine mesh verification is missing or inconsistent; batch DOE was not run.')
    verify_parameterization(config,settings,root,projector,settings.machs[0],count,k_values)
    gate_rows.append(dict(check='pressure_parameterization_consistency',mach=settings.machs[0],status='PASS'))
    write_csv(diag/'flutter_doe_admission.csv',gate_rows)
    for mach in settings.doe_machs:
        if mach==settings.machs[0]:
            continue
        directory=root/f'mach_{mach:.2f}'.replace('.','_')
        directory.mkdir(parents=True,exist_ok=True)
        (directory/'diagnostics').mkdir(exist_ok=True)
        from Nastran.analysis_sequence import prepare_latest_diagnostics
        variant=copy.deepcopy(config)
        variant.output_dir=str(directory)
        prepare_latest_diagnostics(variant)
        for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf'):
            copy_result(root/name,directory/name)
        study(mach,directory,[count])
    files['flutter_doe_summary_csv']=diag/'flutter_doe_summary.csv'
    files['flutter_modal_truncation_csv']=diag/'flutter_modal_truncation.csv'
    files['flutter_doe_admission_csv']=diag/'flutter_doe_admission.csv'
    files['flutter_branch_migration_csv']=diag/'flutter_branch_migration.csv'
    files['flutter_summary_csv']=diag/'flutter_summary.csv'
    files['flutter_critical_responses_csv']=diag/'flutter_critical_responses.csv'
    files['flutter_design_summary_csv']=diag/'flutter_design_summary.csv'
    files['kriging_ase_training_csv']=diag/'kriging_ase_training.csv'
    files['kriging_ase_excluded_csv']=diag/'kriging_ase_excluded.csv'
    return result
