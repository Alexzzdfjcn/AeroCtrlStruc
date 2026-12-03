"""Additional same-Mach GAF samples; static-constrained RFA and fresh blind check."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import savemat
from config import ProjectConfig
from Nastran.locked_reference_ase import BASE, dump, publish, write_native
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.runner import run_nastran
from Nastran.structure_native import native_mass_properties_f06
from Nastran.wide_mach_native import read_matrices
from Nastran.locked_reference_ase_analysis import fit_roger, fit_errors, rel
from Nastran.locked_reference_ase_realization import roger_realization, pk_comparison


def native_run(config_path,run_requested=False,final_blind=False):
    os.environ.setdefault('USERNAME','PC');os.environ.setdefault('COMSPEC','C:/Windows/System32/cmd.exe')
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir'];analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    if state.get('matrix_checks',{}).get('status')!='PASS':raise ValueError('Unchecked original GAF.')
    name='gaf_final_blind' if final_blind else 'gaf_refinement'
    case=output/name;case.mkdir(exist_ok=True)
    sampling=copy.copy(opts);sampling['k_values']=opts['final_blind_k_values' if final_blind else 'refinement_k_values']
    downwash=np.load(analysis/'control_geometry.npz')
    with preserve_identical_inputs([case/'flutter_parameters.bdf',case/'control_downwash.bdf']):
        write_native(case,sampling,state['point'],(downwash['D1JE'],downwash['D2JE']))
    state['pk_reference_root_status']='NOT_ADOPTED_FULL_NEAR_ZERO_INTERPOLATION_TABLE'
    state['final_native_pk_case']='pk_gaf_replay';state['final_native_pk_k_min']=.001
    state['rfa_initial_attempt']=dict(status='BLIND_FAIL',selected_lag_count=8,maximum_blind_rms=.010943499851209444)
    if final_blind:
        state['rfa_refined_attempt']=dict(status='BLIND_FAIL',selected_lag_count=12,maximum_blind_rms=.011149837291678169)
    state['cases'][name]=dict(status='PREPARED_NOT_RUN',k_values=sampling['k_values'])
    state['status']='GAF_REFINEMENT_PREPARED';publish(output,state)
    if not run_requested:return state
    cfg=copy.copy(ProjectConfig.from_json(BASE/opts['geometry_config']))
    scratch=Path('D:/SCRATCH/MA37_locked_reference_ASE')/name;scratch.mkdir(parents=True,exist_ok=True)
    cfg.nastran_command_args=['memory=16gb','smp=8','sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=SCR*(BUFFIO=YES,RAW=YES)','sdir='+scratch.as_posix()]
    dependencies=[case/'main_sol145.bdf',case/'flutter_parameters.bdf',case/'control_downwash.bdf',output/'structure.bdf',output/'aero.bdf']
    latest=max(p.stat().st_mtime_ns for p in dependencies)
    fresh=all((case/('main_sol145'+ext)).is_file() and (case/('main_sol145'+ext)).stat().st_mtime_ns>=latest
        for ext in ('.f06','.f04','.op2','.log'))
    try:
        if not fresh:
            state['solver_calls']+=1;state['status']='RUNNING_GAF_REFINEMENT';state['cases'][name]['status']='RUNNING';publish(output,state)
            result=run_nastran(case,cfg,bdf_filename='main_sol145.bdf')
            if result.returncode or result.timed_out or result.has_fatal:raise ValueError('Refinement native execution failed.')
        text=(case/'main_sol145.f06').read_text(errors='replace')
        log=(case/'main_sol145.log').read_text(errors='replace')
        if 'END OF JOB' not in text or 'FATAL MESSAGE' in text or 'Analysis complete' not in log or 'ZONA51' not in log:
            raise ValueError('Refinement native completion failed.')
        props=native_mass_properties_f06(case/'main_sol145.f06')
        for key in ('mass_kg','cg_m','inertia_cg_kg_m2'):
            if not np.allclose(props[key],state['mass_properties'][key],rtol=3e-6,atol=3e-6):raise ValueError('Refinement mass differs.')
    except Exception as exc:
        state['status']='GAF_REFINEMENT_FAILED';state['cases'][name]['status']='FAILED';state['failure_reason']=str(exc);publish(output,state);raise
    state['status']='GAF_REFINEMENT_COMPLETE_FIT_PENDING';state['cases'][name].update(status='NORMAL_END_PENDING_MATRIX_CHECKS',reused_native=fresh);publish(output,state)
    return state


def collect(config_path,final_blind=False):
    """Align additional prescribed-control coordinates to the checked base."""
    import re
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir'];analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    name='gaf_final_blind' if final_blind else 'gaf_refinement'
    if state['cases'].get(name,{}).get('status')!='NORMAL_END_PENDING_MATRIX_CHECKS':raise ValueError('Refinement is incomplete.')
    existing=dict(np.load(analysis/'native_generalized_aerodynamics.npz'))
    # Always recover the original samples by their actual k, so this operation
    # can be repeated without appending duplicates to the exported packet.
    source_k=opts['k_values']+opts['refinement_k_values'] if final_blind else opts['k_values']
    original=np.array([int(np.argmin(abs(existing['k']-k))) for k in source_k])
    base=read_matrices(output/'pk_reference/native_basis.op4');cb=read_matrices(output/name/'native_basis.op4')
    ephi=cb['EPHI'];erows=np.flatnonzero(np.any(abs(cb['PHDH'][:,16:])>1e-10,axis=1))
    if ephi.shape!=(2,18) or len(erows)!=2 or np.linalg.norm(ephi[:,:16])>1e-12:raise ValueError('Additional control mapping is ambiguous.')
    phi=np.delete(cb['PHDH'][:,:16],erows,axis=0)
    t=np.linalg.lstsq(base['PHDH'][::50],phi[::50],rcond=1e-12)[0]
    basis_error=rel(base['PHDH']@t,phi)
    if basis_error>1e-3:raise ValueError('Refinement basis alignment failed.')
    inverse=np.linalg.inv(t);extra=[]
    ks=np.asarray(opts['final_blind_k_values' if final_blind else 'refinement_k_values'])
    text=(output/name/'main_sol145.f06').read_text(errors='replace')
    trace=re.findall(r'LOCKED GAF\s*(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)',text)
    if len(trace)!=len(ks) or any(int(i)!=j+1 or abs(float(m)-4.)>1e-7 or abs(float(k)/ks[j]-1)>6e-7 for j,(i,m,k) in enumerate(trace)):
        raise ValueError('Additional Mach/k trace differs from inputs.')
    for i,k in enumerate(ks,1):
        qc=read_matrices(output/name/f'gaf_{i:03d}.op4')['QHH']
        if qc.shape!=(18,18) or not np.isfinite(qc).all():raise ValueError('Incomplete additional matrix.')
        extra.append(np.hstack((inverse.T@qc[:16,:16]@inverse,inverse.T@qc[:16,16:]@np.linalg.inv(ephi[:,16:]))))
    k=np.r_[existing['k'][original],ks];raw=np.concatenate((existing['raw_Q'][original],np.asarray(extra)),axis=0);order=np.argsort(k)
    existing['k']=k[order];existing['raw_Q']=raw[order]
    h=existing['native_from_physical'];existing['Qhh']=np.array([h.T@q[:,:16]@h for q in existing['raw_Q']])
    existing['Qhdelta']=np.array([h.T@q[:,16:] for q in existing['raw_Q']])
    existing['fresh_blind']=np.array([any(abs(k-b)<1e-10 for b in opts['final_blind_k_values' if final_blind else 'refinement_blind_k_values']) for k in existing['k']])
    np.savez_compressed(analysis/'native_generalized_aerodynamics.npz',**existing)
    savemat(analysis/'native_generalized_aerodynamics.mat',existing,do_compression=True)
    state['cases'][name]['matrix_status']='PASS';state['refinement_basis_relative_error']=basis_error
    state['native_gaf_frequency_count']=len(k);state['status']='REFINED_GAF_CHECKED_PK_REPLAY_PENDING';publish(output,state)
    return state


def refit(config_path,final_blind=False):
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir'];analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    if state.get('pk_replay_status')!='NORMAL_END_ANALYSIS_PENDING' or state.get('native_gaf_frequency_count')!=(61 if final_blind else 55):
        raise ValueError('Refined matrices and their PK replay must be complete.')
    data=np.load(analysis/'native_generalized_aerodynamics.npz');k=data['k'];samples=data['raw_Q']
    low=np.array([int(np.argmin(abs(k-value))) for value in opts['k_values'][:3]])
    low_design=np.column_stack((np.ones(3),(k[low]/max(k[low]))**2))
    static=np.linalg.lstsq(low_design,samples[low].real.reshape(3,-1),rcond=None)[0][0].reshape(16,18)
    derivative=np.linalg.lstsq(low_design,(samples[low].imag/k[low,None,None]).reshape(3,-1),rcond=None)[0][0].reshape(16,18)
    old_validation=[opts['k_values'][i] for i in opts['holdout_indices_zero_based']+opts['blind_indices_zero_based']]
    if final_blind:old_validation+=opts['refinement_blind_k_values']
    validation=np.array([int(np.argmin(abs(k-v))) for v in old_validation]);blind=np.flatnonzero(data['fresh_blind'])
    train=np.array([i for i in range(len(k)) if i not in set(validation)|set(blind)])
    q=state['point']['dynamic_pressure_pa'];tau=8.3382/(2*state['point']['velocity_m_s'])
    records=[];eligible=[]
    for count in opts['final_roger_lag_counts' if final_blind else 'refinement_lag_counts']:
        beta,c,details=fit_roger(k,samples,train,count,static,derivative,frequency_balance=True,optimize_roots=False)
        errors=fit_errors(k,samples,c,beta,validation)
        frequency_pass=all(r['rms']<=opts['frequency_rms_tolerance'] and r['maximum_point']<=opts['frequency_point_tolerance'] for r in errors)
        a,b,checks=roger_realization(data['native_mass'],data['native_stiffness'],np.zeros((16,16)),c,beta,q,tau)
        roots,_=pk_comparison(a,output/'pk_gaf_replay',opts);root_pass=all(r['passed'] for r in roots)
        records.append(dict(lag_count=count,validation_pass=frequency_pass,pk_selection_pass=root_pass,errors=errors,roots=roots,**details,**checks))
        if frequency_pass and root_pass:eligible.append((count,beta,c))
    prefix='rfa_final' if final_blind else 'rfa_refined'
    dump(analysis/(prefix+'_model_selection.json'),records)
    if not eligible:
        state.update(status='REFINED_RFA_SELECTION_FAILED',rfa_status='REFINED_SELECTION_FAIL',ase_validated=False);publish(output,state);return state
    count,beta,c=min(eligible,key=lambda row:row[0])
    errors=fit_errors(k,samples,c,beta,blind)
    passed=all(r['rms']<=opts['frequency_rms_tolerance'] and r['maximum_point']<=opts['frequency_point_tolerance'] for r in errors)
    dump(analysis/(prefix+'_blind_validation.json'),dict(k=k[blind].tolist(),errors=errors,passed=passed))
    np.savez_compressed(analysis/'roger_selected.npz',beta=beta,coefficients=c)
    state.update(status='REFINED_RFA_BLIND_PASS_REALIZATION_PENDING' if passed else 'REFINED_RFA_BLIND_FAILED',
        rfa_status='FREQUENCY_PASS' if passed else 'REFINED_BLIND_FAIL',selected_lag_count=count,ase_validated=False,
        static_limit_source='EXTRAPOLATED_EVEN_LOW_K_REAL_AND_IMAG_OVER_K_FROM_1e-6_1e-5_1e-4')
    publish(output,state);return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(BASE/'project_config_locked_reference_ase.json'))
    parser.add_argument('--final-blind',action='store_true')
    group=parser.add_mutually_exclusive_group();group.add_argument('--run',action='store_true');group.add_argument('--collect',action='store_true');group.add_argument('--refit',action='store_true');args=parser.parse_args()
    result=collect(args.config,args.final_blind) if args.collect else refit(args.config,args.final_blind) if args.refit else native_run(args.config,args.run,args.final_blind)
    print(json.dumps(result,ensure_ascii=False,indent=2))
