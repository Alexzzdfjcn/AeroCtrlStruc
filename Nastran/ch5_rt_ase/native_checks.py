"""Measured native mesh, sectional-load and modal-tracking comparisons."""
import json
import argparse
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from Nastran.ch5_rt_ase.modal_basis import track_by_grid
from Nastran.ch5_rt_ase.config import require


def read_replay_vectors(path):
    """Single-subcase native PK/PKS vectors, with all 18 coordinates required."""
    rows=[]; current=None; reading=False
    number=r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[ED][-+]?\d+)?'
    pair=re.compile(r'^\s*('+number+r')\s+('+number+r')\s*$')
    value=re.compile(r'EIGENVALUE\s*=\s*('+number+r')\s+('+number+r')')
    def finish():
        if current is not None:
            require('eigenvalue' in current and len(current['coordinates'])==18,'Incomplete 18-coordinate native PK/PKS vector.')
            current['coordinates']=np.asarray(current['coordinates'],complex)
            rows.append(current)
    for line in Path(path).read_text(errors='replace').splitlines():
        if re.search(r'EIGENVECTOR FROM THE\s+PK(?:S|NL)? METHOD',line):
            finish(); current=dict(coordinates=[]); reading=False
        elif current is not None:
            match=value.search(line)
            if match:
                real,imag=[float(x.replace('D','E')) for x in match.groups()]
                current['eigenvalue']=complex(real,abs(imag))
            elif line.strip()=='EIGENVECTOR': reading=True
            elif line.strip()=='FLUTTER SUMMARY': finish();current=None;reading=False
            elif reading and (match:=pair.match(line)):
                current['coordinates'].append(complex(*[float(x.replace('D','E')) for x in match.groups()]))
    finish()
    require(bool(rows),'Missing native PK/PKS replay vectors.')
    return rows


def native_pk(directory,mass):
    vectors = read_replay_vectors(Path(directory)/'main_sol145.f06')
    poles = np.array([v['eigenvalue'] for v in vectors])
    shapes = np.array([v['coordinates'] for v in vectors]).T
    transform=Path(directory)/'pk_coordinate_transform.npz'
    if transform.is_file():
        shapes=np.load(transform)['physical_from_native']@shapes
    elastic = []
    for i in range(len(poles)):
        x = shapes[:,i]
        energy = np.real(x.conj()* (mass@x))
        if energy[6:].sum()/max(energy.sum(),1e-30) > .5 and poles[i].imag>1:
            elastic.append(i)
    return poles[elastic],shapes[:,elastic]


def validate_replay(config,directory):
    directory=Path(directory)
    match=re.fullmatch(r'pk(?:_sweep)?_sub(\d)_Ma(.+)',directory.name)
    require(match is not None,'Unknown physical PK replay directory.')
    data=np.load(directory.parent/f'gaf_sub{match[1]}_Ma{match[2]}'/'physical_gaf.npz')
    gaf_state=directory.parent/f'gaf_sub{match[1]}_Ma{match[2]}'/'solver_state.json'
    pk_state=directory/'solver_state.json'
    if gaf_state.is_file() and pk_state.is_file():
        latest=json.loads(pk_state.read_text());source=json.loads(gaf_state.read_text())
        require(latest['status']=='PASS' and latest['started_epoch']>=source['started_epoch'],
                'Native PK must complete after the current GAF attempt.')
    mass=data['M_phys']; poles,shapes=native_pk(directory,mass)
    messages=[line.strip() for line in (directory/'main_sol145.f06').read_text(errors='replace').splitlines()
              if 'FAILED TO CONVERGE' in line]
    result=dict(status='PASS' if len(poles)==12 and not messages else 'FAIL',elastic_root_count=len(poles),
        convergence_failures=messages,elastic_frequency_Hz=(poles.imag/(2*np.pi)).tolist(),
        damping_ratio=(-poles.real/abs(poles)).tolist(),method='PKS' if 'sweep' in directory.name else 'PK')
    (directory/'native_PK_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(directory/'native_PK_roots.npz',poles=poles,physical_vectors=shapes,M_phys=mass)
    return result


def rfa_native_pk(config,directory,subdivision=None):
    from Nastran.ch5_rt_ase.m2_fit import RFACacheError,audit_rfa_cache_entry
    from Nastran.ch5_rt_ase.ms_rfa import solve_pk
    directory=Path(directory);data=np.load(directory/'physical_gaf.npz')
    if subdivision is None:
        m_sub=re.match(r'gaf_sub(\d+)_',directory.name)
        subdivision=int(m_sub.group(1)) if m_sub else int(config['aero']['subdivision'])
    req_msp=directory.name.startswith('gaf_')
    if (directory/'rfa_final_validation.json').is_file():
        cache=audit_rfa_cache_entry(directory,config=config,require_training_msp=req_msp,verify_offline=bool(req_msp and config is not None))
        if not cache['reusable']:
            err_status='NEEDS_REVERIFY' if cache['status']=='NEEDS_REVERIFY' else 'CACHE_VALIDATION_FAIL'
            raise RFACacheError(directory,err_status,cache['reason'])
        final=cache['final'];hold=cache['hold']
    else:
        final={}
        hold=json.loads((directory/'rfa_holdout_validation.json').read_text(encoding='utf-8'))
        require(hold.get('status')=='HOLDOUT_PASS_PENDING_FINAL_BLIND','PK comparison needs holdout-accepted locked RFA.')
        if req_msp:
            pole_pres=hold.get('pole_preservation') if isinstance(hold.get('pole_preservation'),dict) else {}
            msp_val=pole_pres.get('training_msp_pass')
            if msp_val is not None:
                require(isinstance(msp_val,bool) and msp_val is True,'PK comparison rejected RFA failing training_msp_pass.')
    model=dict(np.load(directory/'ms_holdout_selected.npz'))
    mach=float(data['mach']);c=next(c for c in config['conditions'] if c['mach']==mach)
    suffix=f'_sub{subdivision}_Ma'+str(mach).replace('.','p')
    native=directory.parent/('pk'+suffix);sweep=directory.parent/('pk_sweep'+suffix)
    if (sweep/'native_PK_validation.json').is_file() and json.loads((sweep/'native_PK_validation.json').read_text())['status']=='PASS':native=sweep
    poles,vectors=native_pk(native,data['M_phys']);require(len(poles)==12,'Native PK must retain all twelve elastic roots.')
    mass=data['M_phys'];stiff=data['K_phys_E0']*c['E_GPa']/70;tau=float(data['cref_m'])/(2*c['speed_m_s']);rows=[]
    limits=config['rfa']
    for pole,vector in zip(poles,vectors.T):
        row=dict(native_pole=[float(pole.real),float(pole.imag)])
        for convention in ('MS-PK','MS-p'):
            root=solve_pk(pole,mass,np.zeros_like(mass),stiff,model,c['q_nom_Pa'],tau,convention)
            x=root['vector'];mac=float(abs(vector.conj()@mass@x)**2/np.real((vector.conj()@mass@vector)*(x.conj()@mass@x)))
            frequency_error=float(abs(root['pole'].imag/pole.imag-1));damping_error=float(abs(root['pole'].real/abs(root['pole'])-pole.real/abs(pole)))
            damping_limit=limits['pk_damping_ratio_absolute_tolerance']
            growth_error=float(abs(root['pole'].real-pole.real))
            growth_limit=max(limits['pk_growth_absolute_tolerance_per_s'],limits['pk_growth_relative_tolerance']*abs(pole.real))
            if convention=='MS-p':
                damping_limit=max(damping_limit,limits['pk_damping_ratio_relative_tolerance']*abs(pole.real/abs(pole)))
            growth_pass=convention=='MS-PK' or growth_error<=growth_limit
            row[convention]=dict(pole=[float(root['pole'].real),float(root['pole'].imag)],MAC=mac,
                frequency_relative_error=frequency_error,damping_absolute_error=damping_error,
                damping_absolute_limit=damping_limit,growth_absolute_error_per_s=growth_error,growth_limit_per_s=growth_limit,
                pass_gate=bool(mac>=limits['pk_minimum_mac'] and frequency_error<=limits['pk_frequency_relative_tolerance'] and
                    damping_error<=damping_limit and growth_pass and np.sign(root['pole'].real)==np.sign(pole.real)))
        rows.append(row)
    result=dict(status='PASS' if all(v['pass_gate'] for r in rows for k,v in r.items() if k!='native_pole') else 'FAIL',
                native_source=native.name,rows=rows,E_GPa=c['E_GPa'],final_blind_accepted=final.get('status')=='PASS',
                tolerance_source='ch5_unpowered_ase_gaf_rfa.py native_pk_check: strict imaginary-axis damping; 5% complex-p continuation and growth')
    (directory/'RFA_native_PK_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def mesh_comparison(config,mach,levels=(3,4)):
    case = Path(config['m2_output_dir'])/'M00_ref_S'
    suffix = '_Ma'+str(mach).replace('.','p')
    require(len(levels)==2 and levels[0]<levels[1],'Compare two strictly increasing mesh levels.')
    a,b = [np.load(case/(f'gaf_sub{s}'+suffix)/'physical_gaf.npz') for s in levels]
    errors = {}
    for key,columns in (('Qhh_elastic',slice(6,18)),('Qhdelta',slice(18,21)),('Qhg',slice(21,22))):
        reference = b['Q'][:,6:,columns]
        delta = a['Q'][:,6:,columns]-reference
        scale = np.maximum(np.linalg.norm(reference,axis=(1,2)),1e-12*np.linalg.norm(reference))
        errors[key] = dict(rms_relative=float(np.linalg.norm(delta)/np.linalg.norm(reference)),
                           maximum_relative=float((np.linalg.norm(delta,axis=(1,2))/scale).max()))
    sub3_path=case/(f'pk_sub{levels[0]}'+suffix)
    low_sweep=case/(f'pk_sweep_sub{levels[0]}'+suffix)
    if (low_sweep/'native_PK_validation.json').is_file() and json.loads((low_sweep/'native_PK_validation.json').read_text())['status']=='PASS':sub3_path=low_sweep
    pa,va = native_pk(sub3_path,a['M_phys'])
    sub4_path=case/(f'pk_sub{levels[1]}'+suffix)
    sweep=case/(f'pk_sweep_sub{levels[1]}'+suffix)
    if (sweep/'main_sol145.f06').is_file():
        sub4_path=sweep
    pb,vb = native_pk(sub4_path,b['M_phys'])
    mass=a['M_phys']
    mac = abs(va.conj().T@mass@vb)**2/(np.real(np.diag(va.conj().T@mass@va))[:,None]*
                                                  np.real(np.diag(vb.conj().T@mass@vb))[None,:])
    i,j = linear_sum_assignment(1-mac)
    za,zb = -pa[i].real/abs(pa[i]),-pb[j].real/abs(pb[j])
    f = abs(pa[i].imag/pb[j].imag-1)
    damping = abs((za-zb)/np.maximum(abs(zb),1e-12))
    pk = dict(frequency_max_relative=float(f.max()),damping_max_relative=float(damping.max()),
              minimum_MAC=float(mac[i,j].min()),sub3_poles=[[float(p.real),float(p.imag)] for p in pa[i]],
              sub4_poles=[[float(p.real),float(p.imag)] for p in pb[j]],
              sub3_damping_ratio=za.tolist(),sub4_damping_ratio=zb.tolist())
    complete=len(pa)==len(pb)==12
    passed = (complete and all(e['maximum_relative']<.05 for e in errors.values()) and f.max()<.05 and damping.max()<.05)
    messages=[line.strip() for folder in (sub3_path,sub4_path)
              for line in (folder/'main_sol145.f06').read_text(errors='replace').splitlines() if 'FAILED TO CONVERGE' in line]
    passed=passed and not messages
    result = dict(mach=mach,status='PASS' if passed else 'FAIL',levels=list(levels),gaf=errors,pk=pk,
                  native_pk_sub4_source=sub4_path.name,native_pk_convergence_failures=messages,
                  pk_elastic_root_count_sub3=len(pa),pk_elastic_root_count_sub4=len(pb),pk_roots_complete=complete,
                  criterion='All twelve elastic PK roots and every maximum relative difference strictly below 0.05')
    (case/'results_analysis'/('mesh'+suffix+'.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    from Nastran.ch5_rt_ase.config import CONFIG,load_config
    from Nastran.ch5_rt_ase.pilot_runner import CASES,configure_scratch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--stage',choices=['mesh','tracking','piston-pk','pk','rfa-pk'],required=True)
    parser.add_argument('--mesh-levels',type=int,nargs=2,default=[3,4])
    args=parser.parse_args(argv); config=load_config(args.config); configure_scratch(config)
    if args.stage=='mesh':
        result=[mesh_comparison(config,m,args.mesh_levels) for m in (.6,1.4,4.)]
    elif args.stage=='tracking':
        result=dict(retained=modal_tracking(config,CASES[1:]),expanded=expanded_modal_tracking(config,CASES[1:]))
    elif args.stage=='pk':
        result=[dict(case=p.parent.parent.name,condition=p.parent.name,**validate_replay(config,p.parent))
                for p in Path(config['m2_output_dir']).glob('*/pk_*/main_sol145.f06')]
    elif args.stage=='rfa-pk':
        sub=int(config['aero']['subdivision'])
        result=[]
        for p in sorted(Path(config['m2_output_dir']).glob(f'*/gaf_sub{sub}_Ma*/rfa_holdout_validation.json')):
            result.append(dict(case=p.parent.parent.name,condition=p.parent.name,**rfa_native_pk(config,p.parent,sub)))
    else:
        result=[]
        for p in Path(config['m2_output_dir']).glob('*/piston_Ma*/rfa_final_validation.json'):
            result.append(dict(case=p.parent.parent.name,condition=p.parent.name,**piston_pk_check(config,p.parent)))
    print(json.dumps(result,indent=2))
    return 2 if isinstance(result,list) and any(r['status']!='PASS' for r in result) else 0


def modal_tracking(config,names):
    root = Path(config['m2_output_dir'])
    reference = loadmat(root/'M00_ref_S/results_analysis/modal_basis.mat')
    rows=[]
    for name in names:
        packet=loadmat(root/name/'results_analysis/modal_basis.mat')
        if not bool(packet['native_basis_valid'].item()):
            rows.append(dict(case=name,status='INVALID_BASIS')); continue
        result=track_by_grid(reference['node_ids'].ravel(),reference['eigenvectors'][:,:3,:],
                             packet['node_ids'].ravel(),packet['eigenvectors'][:,:3,:],
                             reference['frequency_Hz'].ravel(),packet['frequency_Hz'].ravel())
        order=np.asarray(result['candidate_indices'])
        result['reference_mode_ids']=reference['mode_ids'].ravel().tolist()
        result['candidate_mode_ids']=packet['mode_ids'].ravel()[order].tolist()
        result['frequency_relative_drift']=(packet['frequency_Hz'].ravel()[order]/reference['frequency_Hz'].ravel()-1).tolist()
        result['tracking_status']='RETAINED_SUBSPACE_CHANGE' if result['minimum_mac']<.5 else 'CORRELATED_RETAINED_BASIS'
        result['tracking_status_note']='MAC below 0.5 flags a correspondence requiring review; it does not change modal selection.'
        rows.append(dict(case=name,**result))
    (root/'results_analysis/cross_configuration_MAC.json').write_text(json.dumps(rows,indent=2,default=lambda a:a.tolist())+'\n',encoding='utf-8')
    return rows


def expanded_modal_tracking(config,names):
    """Search every computed elastic mode to distinguish shape change from truncation."""
    from Nastran.structure_native import _op2
    from Nastran.ch5_rt_ase.modal_basis import write_csv
    root=Path(config['m2_output_dir'])
    reference=loadmat(root/'M00_ref_S/results_analysis/modal_basis.mat')
    rows=[]
    for name in names:
        packet=loadmat(root/name/'results_analysis/modal_basis.mat')
        output=_op2(root/name/'sol103/main_sol103.op2',['eigenvectors'])
        table=next(iter(output.eigenvectors.values()))
        candidates=np.flatnonzero(np.asarray(table.mode_cycles)>.1)
        tracking=track_by_grid(reference['node_ids'].ravel(),reference['eigenvectors'][:,:3,:],
            table.node_gridtype[:,0],table.data[candidates,:,:3].transpose(1,2,0),
            reference['frequency_Hz'].ravel(),np.asarray(table.mode_cycles)[candidates])
        for i,j,mac in zip(tracking['reference_indices'],tracking['candidate_indices'],tracking['mac']):
            at=candidates[j]; mode=int(table.modes[at]); f=float(table.mode_cycles[at])
            rows.append(dict(case=name,reference_mode=int(reference['mode_ids'].ravel()[i]),candidate_mode=mode,
                MAC=mac,reference_frequency_Hz=float(reference['frequency_Hz'].ravel()[i]),candidate_frequency_Hz=f,
                frequency_relative_drift=float(f/reference['frequency_Hz'].ravel()[i]-1),
                candidate_in_retained_basis=mode in packet['mode_ids'].ravel()))
        del output,table
    write_csv(root/'results_analysis/modal_mac_tracking.csv',rows)
    (root/'results_analysis/expanded_modal_MAC.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    return rows


def piston_pk_check(config,directory):
    from scipy.linalg import eig,solve
    from Nastran.ch5_rt_ase.ms_rfa import realize_joint,solve_pk
    directory=Path(directory)
    final=json.loads((directory/'rfa_final_validation.json').read_text())
    if final['status']!='PASS':
        return dict(status='BLOCKED_RFA')
    data=np.load(directory/'physical_gaf.npz'); model=dict(np.load(directory/'ms_holdout_selected.npz'))
    c=next(c for c in config['conditions'] if c['mach']==float(data['mach']))
    mass=data['M_phys']; stiff=data['K_phys_E0']*c['E_GPa']/70
    tau=float(data['cref_m'])/(2*c['speed_m_s']); pressure=c['q_nom_Pa']
    q0=data['Q0'][:,:18]
    # The same-source piston structural block is exactly affine in ik.
    q1=data['Q'][0,:,:18].imag/data['k'][0]
    from scipy.linalg import block_diag
    exact=np.block([[np.zeros((18,18)),np.eye(18)],[pressure*q0-stiff,pressure*tau*q1]])
    poles,vectors=eig(exact,block_diag(np.eye(18),mass))
    positive=np.flatnonzero(poles.imag>5)
    positive=positive[np.argsort(poles[positive].imag)][-12:]
    rows=[]
    for idx in positive:
        target=poles[idx]; target_vector=vectors[:18,idx]
        row=dict(analytic_pole=[float(target.real),float(target.imag)])
        for convention in ('MS-PK','MS-p'):
            result=solve_pk(target,mass,np.zeros_like(mass),stiff,model,pressure,tau,convention)
            x=result['vector']; mac=abs(target_vector.conj()@mass@x)**2/np.real((target_vector.conj()@mass@target_vector)*(x.conj()@mass@x))
            row[convention]=dict(pole=[float(result['pole'].real),float(result['pole'].imag)],
                frequency_relative_error=float(abs(result['pole'].imag/target.imag-1)),
                damping_absolute_error=float(abs(-result['pole'].real/abs(result['pole'])+target.real/abs(target))),
                MAC=float(mac),residual=float(result['residual']))
        rows.append(row)
    limits=config['rfa']
    passed=len(rows)==12 and all(v['MAC']>=limits['pk_minimum_mac'] and
                                  v['frequency_relative_error']<=limits['pk_frequency_relative_tolerance'] and
                                  v['damping_absolute_error']<=limits['pk_damping_ratio_absolute_tolerance']
                                  for r in rows for k,v in r.items() if k!='analytic_pole')
    result=dict(status='PASS' if passed else 'FAIL',reference='Exact same-source affine piston Qhh quadratic eigenproblem',
                E_GPa=c['E_GPa'],criteria={k:v for k,v in limits.items() if k.startswith('pk_')},
                tolerance_source='Existing ase_minimum_state PK acceptance: 1% frequency and 1e-4 absolute damping; user MAC >= 0.99',rows=rows)
    (directory/'piston_PK_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    raise SystemExit(main())
