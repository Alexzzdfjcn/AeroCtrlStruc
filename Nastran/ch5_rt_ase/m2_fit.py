"""Training/holdout-only candidate selection; final blind remains sealed by default."""
import argparse
import json
from pathlib import Path

import numpy as np

from Nastran.ch5_rt_ase.config import CONFIG,load_config
from Nastran.ch5_rt_ase.ms_rfa import _fit_rank,audit_training_poles,evaluate,block_errors,fit_decoupled
from Nastran.ch5_rt_ase.pilot_runner import configure_scratch,CASES


class RFACacheError(ValueError):
    """Raised when an existing RFA cache cannot be reused safely."""

    def __init__(self, directory: Path, cache_status: str, reason: str):
        super().__init__(f"{directory} [{cache_status}]: {reason}")
        self.directory = Path(directory)
        self.cache_status = cache_status
        self.reason = reason


def audit_rfa_cache_entry(directory,*,config=None,require_training_msp=True,verify_offline=False):
    """Inspect existing RFA validation files (with optional read-only offline pole check) without mutating disk."""
    directory=Path(directory)
    final_path=directory/'rfa_final_validation.json'
    hold_path=directory/'rfa_holdout_validation.json'
    model_path=directory/'ms_holdout_selected.npz'
    if not final_path.is_file() and not hold_path.is_file():
        return dict(reusable=False,status='MISSING',training_msp_pass=None,reason='Missing RFA validation files.')
    if not final_path.is_file() or not hold_path.is_file() or not model_path.is_file():
        return dict(reusable=False,status='FAIL',training_msp_pass=None,
                    reason='Incomplete RFA cache: rfa_holdout_validation.json, rfa_final_validation.json, and ms_holdout_selected.npz must all exist.')
    try:
        final=json.loads(final_path.read_text(encoding='utf-8'))
        hold=json.loads(hold_path.read_text(encoding='utf-8'))
    except (OSError,ValueError) as exc:
        return dict(reusable=False,status='FAIL',training_msp_pass=None,reason=f'Corrupted RFA validation JSON: {exc}')
    if not isinstance(final,dict) or not isinstance(hold,dict):
        return dict(reusable=False,status='FAIL',training_msp_pass=None,reason='RFA validation JSON root must be an object.')
    h_score=hold.get('holdout_score')
    hold_ok=(
        hold.get('status')=='HOLDOUT_PASS_PENDING_FINAL_BLIND'
        and isinstance(h_score,(int,float))
        and not isinstance(h_score,bool)
        and np.isfinite(float(h_score))
        and float(h_score)<=1.0
    )
    if not hold_ok:
        return dict(reusable=False,status='FAIL',training_msp_pass=None,
                    reason=f"Holdout validation not accepted (status={hold.get('status')!r}, score={h_score!r}).")
    if final.get('status')!='PASS':
        return dict(reusable=False,status='FAIL',training_msp_pass=None,
                    reason=f"Final validation status is {final.get('status')!r}.")
    pole_pres=hold.get('pole_preservation') if isinstance(hold.get('pole_preservation'),dict) else {}
    pole_audit=hold.get('pole_audit') if isinstance(hold.get('pole_audit'),dict) else {}
    msp_present=False
    msp_val=None
    if 'training_msp_pass' in final and final.get('training_msp_pass') is not None:
        msp_present=True
        msp_val=final.get('training_msp_pass')
    elif 'training_msp_pass' in pole_pres and pole_pres.get('training_msp_pass') is not None:
        msp_present=True
        msp_val=pole_pres.get('training_msp_pass')
    elif 'training_msp_pass' in pole_audit and pole_audit.get('training_msp_pass') is not None:
        msp_present=True
        msp_val=pole_audit.get('training_msp_pass')
    if msp_present and not isinstance(msp_val,bool):
        return dict(reusable=False,status='FAIL',training_msp_pass=None,
                    reason=f'Invalid non-boolean training_msp_pass: {msp_val!r}.')
    if msp_present and msp_val is False:
        return dict(reusable=False,status='FAIL',training_msp_pass=False,
                    reason='Recorded training_msp_pass is False.')
    if require_training_msp and directory.name.startswith('gaf_'):
        if not msp_present:
            if verify_offline and config is not None and (directory/'physical_gaf.npz').is_file():
                try:
                    off=verify_rfa_training_msp_offline(config,directory)
                except Exception as exc:
                    return dict(reusable=False,status='FAIL',training_msp_pass=False,
                                reason=f'Offline training_msp_pass check raised error: {exc}')
                if off.get('training_msp_pass') is True and float(off.get('minimum_training_mac',0.0))>=0.99:
                    return dict(reusable=True,status='VERIFIED_OFFLINE_PASS',training_msp_pass=True,
                                reason='Verified offline against training splines.',hold=hold,final=final,offline_audit=off)
                return dict(reusable=False,status='FAIL',training_msp_pass=False,
                            reason='Offline training_msp_pass check failed.',offline_audit=off)
            return dict(reusable=False,status='NEEDS_REVERIFY',training_msp_pass=None,
                        reason='Legacy RFA cache lacks training_msp_pass record.',hold=hold,final=final)
    return dict(reusable=True,status='PASS',training_msp_pass=msp_val if msp_present else None,
                reason='OK',hold=hold,final=final)


def verify_rfa_training_msp_offline(config,directory):
    """Strictly read-only offline evaluation of training_msp_pass on an existing GAF RFA cache."""
    directory=Path(directory)
    data=np.load(directory/'physical_gaf.npz')
    model=dict(np.load(directory/'ms_holdout_selected.npz'))
    roles=data['roles']
    train=roles=='train'
    mach=float(data['mach'])
    condition=next(c for c in config['conditions'] if abs(float(c['mach'])-mach)<1e-9)
    mass=data['M_phys']
    stiffness=data['K_phys_E0']*float(condition['E_GPa'])/70.0
    tau=float(data['cref_m'])/(2.0*float(condition['speed_m_s']))
    hc_model=dict(polynomial=model['polynomial'][:,:,:21],D=model['D'],E=model['E'][:,:21],beta=model['beta'])
    audit=audit_training_poles(hc_model,data['k'][train],data['Q'][train],mass,stiffness,
                               float(condition['q_nom_Pa']),tau)
    audit.update(case=directory.parent.name,condition=directory.name,mach=mach)
    return audit


def export_hybrid_packet(config,directory):
    from scipy.io import loadmat,savemat
    from Nastran.ch5_rt_ase.config import T_FRD,require
    from Nastran.ch5_rt_ase.modal_basis import thermal_operators
    directory=Path(directory)
    req_msp=directory.name.startswith('gaf_')
    cache=audit_rfa_cache_entry(directory,config=config,require_training_msp=req_msp,verify_offline=bool(req_msp and config is not None))
    if not cache['reusable']:
        err_status='NEEDS_REVERIFY' if cache['status']=='NEEDS_REVERIFY' else 'CACHE_VALIDATION_FAIL'
        raise RFACacheError(directory,err_status,cache['reason'])
    final=cache['final']
    require(final['status']=='PASS','Only a blind-validated RFA can export a hybrid packet.')
    data=np.load(directory/'physical_gaf.npz'); model=dict(np.load(directory/'ms_holdout_selected.npz'))
    modal=loadmat(directory.parent/'results_analysis/modal_basis.mat')
    summary=json.loads((directory.parent/'results_analysis/modal_baseline_summary.json').read_text(encoding='utf-8'))
    condition=next(c for c in config['conditions'] if c['mach']==float(data['mach']))
    frequency,wrbm=thermal_operators(modal['frequency_Hz'],modal['wrbm_Nm'],condition['E_GPa'])
    arms=np.array([T_FRD@(np.asarray(summary['points'][name]['xyz_basic_m'])-modal['cg_basic_m'].ravel())
                   for name in ('imu_fwd','imu_mid','imu_aft')]).T
    packet=dict(**model,cref_m=float(data['cref_m']),qbar_Pa=condition['q_nom_Pa'],
        Qhg0=data['Q0'][:,-1:],x_ref_basic_m=float(data.get('x_ref_basic_m',0)),
        frequency_Hz=frequency,E_GPa=condition['E_GPa'],reference_E_GPa=70.,
        native_basis_valid=bool(modal['native_basis_valid'].item()),wrbm_native_valid=bool(modal['wrbm_native_valid'].item()),
        tip_up_m=-modal['tip_relative_frd'][:,2,:],wrbm_Nm=wrbm,
        imu_slopes_frd_all=modal['imu_slopes_frd'],imu_displacement_frd_all=modal['imu_displacement_frd'],
        imu_arm_frd_m_all=arms,cg_basic_m=modal['cg_basic_m'],mode_ids=modal['mode_ids'])
    savemat(directory/'validated_hybrid_packet.mat',packet,do_compression=True)
    return packet


def finalize_case(config,directory):
    """Consume the sealed blind split once, only after holdout acceptance."""
    from scipy.io import savemat
    from Nastran.ch5_rt_ase.ms_rfa import realize_joint,recovery_error,gust_out_of_band_audit
    directory=Path(directory)
    target=directory/'rfa_final_validation.json'
    if target.is_file():
        req_msp=directory.name.startswith('gaf_')
        cache=audit_rfa_cache_entry(directory,config=config,require_training_msp=req_msp,verify_offline=bool(req_msp and config is not None))
        if cache['reusable']:
            return dict(cache['final'],cache_audit_status=cache['status'],training_msp_pass=cache['training_msp_pass'])
        err_status='NEEDS_REVERIFY' if cache['status']=='NEEDS_REVERIFY' else 'CACHE_VALIDATION_FAIL'
        raise RFACacheError(directory,err_status,cache['reason'])
    audit=json.loads((directory/'rfa_holdout_validation.json').read_text())
    if audit['status']!='HOLDOUT_PASS_PENDING_FINAL_BLIND':
        return dict(status='BLOCKED_HOLDOUT_FAIL',final_blind_evaluations=0)
    data=np.load(directory/'physical_gaf.npz')
    model=dict(np.load(directory/'ms_holdout_selected.npz'))
    mask=data['roles']=='final_blind'
    error=block_errors(data['Q'][mask],evaluate(model,1j*data['k'][mask]),18)
    gust_oob=gust_out_of_band_audit(model,float(data['k'].max())) if 'Ag' in model else dict(bounded=True)
    passed=all(e['rms_relative']<=.01 and e['point_max_relative']<=.05 for e in error.values()) and gust_oob['bounded']
    target.write_text(json.dumps(dict(status='BLIND_EVALUATED_PENDING_REALIZATION',final_blind_evaluations=1,
                                     final_blind=error,order=audit['order']),indent=2)+'\n',encoding='utf-8')
    condition=next(c for c in config['conditions'] if c['mach']==float(data['mach']))
    mass,stiffness=data['M_phys'],data['K_phys_E0']*condition['E_GPa']/70
    tau=float(data['cref_m'])/(2*condition['speed_m_s'])
    packets={}; realized=[]
    for zeta in (0.,.01):
        packet=realize_joint(mass,stiffness,model,condition['q_nom_Pa'],tau,zeta)
        check=recovery_error(packet,mass,stiffness,model,condition['q_nom_Pa'],tau,data['k'][data['roles']=='holdout'])
        passed=passed and check<1e-6
        packets[str(zeta)]=dict(frequency_recovery_error=float(check),state_count=len(packet['A']))
        realized.append((zeta,packet))
    pole_pres=audit.get('pole_preservation') if isinstance(audit.get('pole_preservation'),dict) else {}
    pole_audit=audit.get('pole_audit') if isinstance(audit.get('pole_audit'),dict) else {}
    msp_recorded=None
    if 'training_msp_pass' in pole_pres and pole_pres.get('training_msp_pass') is not None:
        msp_recorded=pole_pres.get('training_msp_pass')
    elif 'training_msp_pass' in pole_audit and pole_audit.get('training_msp_pass') is not None:
        msp_recorded=pole_audit.get('training_msp_pass')
    if msp_recorded is not None and msp_recorded is not True:
        passed=False
    if passed:
        for zeta,packet in realized:
            savemat(directory/f'validated_state_zeta{int(zeta*100):02d}.mat',
                    dict(**model,A=packet['A'],B_delta=packet['B_delta'],B_g=packet['B_g']/condition['speed_m_s'],
                         M_phys=mass,K_phys=stiffness,tau=tau,mach=condition['mach'],
                         E_GPa=condition['E_GPa'],zeta_s=zeta,cref_m=float(data['cref_m']),
                         qbar=condition['q_nom_Pa'],gust_input_units='m/s'),do_compression=True)
    result=dict(status='PASS' if passed else 'FAIL',final_blind_evaluations=1,final_blind=error,
                order=audit['order'],realization=packets,gust_out_of_band=gust_oob,
                x_ref_basic_m=float(data.get('x_ref_basic_m',0.)),
                static_zero_error=float(np.linalg.norm(evaluate(model,[0])[0]-data['Q0'])))
    if isinstance(msp_recorded,bool):
        result['training_msp_pass']=msp_recorded
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if passed:
        export_hybrid_packet(config,directory)
    return result


def fit_case(directory,decoupled=False,config=None,*,ranks=None):
    directory = Path(directory)
    if (directory/'rfa_final_validation.json').is_file():
        req_msp = bool(decoupled and directory.name.startswith('gaf_'))
        cache = audit_rfa_cache_entry(
            directory,
            config=config,
            require_training_msp=req_msp,
            verify_offline=bool(req_msp and config is not None),
        )
        if cache['reusable']:
            return dict(cache['hold'], cache_audit_status=cache['status'], training_msp_pass=cache['training_msp_pass'])
        err_status = 'NEEDS_REVERIFY' if cache['status'] == 'NEEDS_REVERIFY' else 'CACHE_VALIDATION_FAIL'
        raise RFACacheError(directory, err_status, cache['reason'])
    data = np.load(directory/'physical_gaf.npz')
    k,q,roles = data['k'],data['Q'],data['roles']
    if decoupled:
        settings={}
        if directory.name.startswith('gaf_'):
            config=load_config() if config is None else config
            condition=next(c for c in config['conditions'] if c['mach']==float(data['mach']))
            settings['mechanical']=dict(mass=data['M_phys'],stiffness=data['K_phys_E0']*condition['E_GPa']/70,
                pressure=condition['q_nom_Pa'],tau=float(data['cref_m'])/(2*condition['speed_m_s']),cref=float(data['cref_m']))
            settings['gust_training']=dict(np.load(directory/'gust_training_kernel.npz'))
            settings['gust_blocks']=tuple(config['rfa']['gust_complex_blocks'])
        if ranks is not None:
            settings['ranks']=tuple(ranks)
        model,result=fit_decoupled(k,q,roles,data['Q0'],**settings)
        np.savez_compressed(directory/'ms_holdout_selected.npz',**model)
        result.update(case=directory.parent.name,condition=directory.name,
                      candidates=[dict(order=result['order'],holdout=result['holdout'])],x_ref_basic_m=float(data['x_ref_basic_m']))
        (directory/'rfa_holdout_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        return result
    train,holdout = roles=='train',roles=='holdout'
    candidates = []
    selected = None
    for rank in (12,16,20,24):
        model,history = _fit_rank(k[train],q[train],data['Q0'],rank)
        error = block_errors(q[holdout],evaluate(model,1j*k[holdout]),18)
        score = max(max(e['rms_relative']/.01,e['point_max_relative']/.05) for e in error.values())
        candidates.append(dict(order=rank,score=score,holdout=error,training_objective=history[-1]))
        if selected is None or (score<=1 and selected[0]>1) or (score<=1 and rank<selected[1]) or (selected[0]>1 and score<selected[0]):
            selected = score,rank,model
    score,rank,model = selected
    np.savez_compressed(directory/'ms_holdout_selected.npz',**model)
    result = dict(status='HOLDOUT_PASS_PENDING_FINAL_BLIND' if score<=1 else 'HOLDOUT_FAIL',
                  order=rank,holdout_score=score,candidates=candidates,final_blind_evaluations=0,
                  case=directory.parent.name,condition=directory.name)
    (directory/'rfa_holdout_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--case',choices=CASES,action='append',dest='cases')
    parser.add_argument('--finalize',action='store_true',help='Evaluate final blind once for holdout-passing locked models.')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    configure_scratch(config)
    root = Path(config['m2_output_dir'])
    results = []
    for path in sorted(root.glob('*/*/physical_gaf.npz')):
        if path.parent.name.startswith('gaf_') and not path.parent.name.startswith('gaf_sub'+str(config['aero']['subdivision'])+'_'):
            continue
        if args.cases and path.parent.parent.name not in args.cases:
            continue
        try:
            result = fit_case(path.parent,decoupled=config['rfa']['form'].startswith('DECOUPLED'),config=config)
            if args.finalize and result.get('status')=='HOLDOUT_PASS_PENDING_FINAL_BLIND' and result['holdout_score']<=1:
                result['final_validation']=finalize_case(config,path.parent)
        except RFACacheError as err:
            result = dict(case=path.parent.parent.name,condition=path.parent.name,status=err.cache_status,
                          order=None,holdout_score=float('inf'),reason=err.reason)
        results.append(result)
        print(json.dumps({k:result.get(k) for k in ('case','condition','status','order','holdout_score')}),flush=True)
    (root/'results_analysis/rfa_holdout_summary.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    return 0 if results and all(
        r.get('status')=='HOLDOUT_PASS_PENDING_FINAL_BLIND'
        and isinstance(r.get('holdout_score'),(int,float)) and r['holdout_score']<=1
        and (not args.finalize or r.get('final_validation',{}).get('status')=='PASS')
        for r in results
    ) else 2


if __name__=='__main__':
    raise SystemExit(main())
