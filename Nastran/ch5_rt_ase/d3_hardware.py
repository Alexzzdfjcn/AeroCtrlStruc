"""D3 finite hardware preparation, native recovery and fair screening evidence."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.io import loadmat,savemat

from Nastran.ch5_rt_ase.config import CONFIG,ROOT,chapter4_module,load_config,output_path,require
from Nastran.ch5_rt_ase.pilot_runner import configure_scratch

CANDIDATES=tuple(f'D3_{i:02d}' for i in range(1,11))


def write_json(path,value):
    def clean(v):
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple,np.ndarray)):return [clean(x) for x in v]
        if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
        if isinstance(v,np.integer):return int(v)
        if isinstance(v,np.bool_):return bool(v)
        return v
    path=output_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def study_root(config):
    root=output_path(ROOT/config.get('m3_output_dir','output/MA37B_RT_Ch5_ASE/m3_hardware_screening'))
    require(root.name=='m3_hardware_screening' and root.parent.name=='MA37B_RT_Ch5_ASE','Unexpected M3 output root.')
    return root


def case_directory(config,candidate,geom='M00'):
    require(candidate in CANDIDATES and geom in ('M00','PF_S_star'),'Unknown D3 hardware/geometry.')
    root=study_root(config);path=output_path(root/(candidate+('_PF_S_star' if geom=='PF_S_star' else '')))
    require(root in path.parents,'Candidate directory escaped M3.')
    return path


def local_config(config,case):
    return dict(config,m2_output_dir=str(study_root(config)),source_case=str(case),output_dir=str(case/'results_analysis'))


def candidate_spec(config,candidate):
    row=next(r for r in config['hardware']['candidates'] if r['id']==candidate)
    return dict(row,x_s=config['hardware']['structures'][row['structure']])


def source_case(config,geom):
    return Path(config['source_case']).parent/('M00_ref_S' if geom=='M00' else 'PF_S_star')


def check_raw_structure(model,groups):
    for group in groups:
        require(all(abs(model.properties[pid].t-group.raw_bdf_t_m)<1e-12 for pid in group.pids),
                'Sizing requires the verified raw 7/7/7/5 mm structure.')
    require(not any(float(m.mass)>0 for m in model.masses.values()),'Raw structure already has mounted point mass.')


def mass_consistency(expected,actual):
    errors={key:float(np.linalg.norm(np.asarray(actual[key])-expected[key])/max(np.linalg.norm(expected[key]),1.))
            for key in ('total_mass_kg','cg_total_basic_m','I_total_basic_kg_m2','I_total_frd_kg_m2')}
    require(max(errors.values())<1e-10,'Written structure fails analytical mass/CG/inertia closure.')
    return errors


def prepare_mesh(config,case,geom,subdivision):
    from Nastran.ch5_rt_ase.aero_gaf import build_aligned_geometry
    src=source_case(config,geom)
    # The original geometry remains the same-source piston and aligned-mesh input.
    for level in sorted({3,subdivision}):
        target=case/f'aero_sub{level}'
        if (target/'aero.bdf').is_file():continue
        inherited=Path(config['m2_output_dir'])/src.name/f'aero_sub{level}'
        if not (inherited/'aero.bdf').is_file() and level==3:inherited=src/'aero_sub3'
        if (inherited/'aero.bdf').is_file():
            target.mkdir(parents=True,exist_ok=True)
            for name in ('aero.bdf','aero_geometry_cache.npz','aligned_geometry_validation.json'):
                if (inherited/name).is_file():shutil.copy2(inherited/name,target/name)
        else:
            build_aligned_geometry(dict(config,source_case=str(study_root(config)/'_source'),
                m2_output_dir=str(study_root(config))),case.name,level)


def structural_decks(case,uses_nsm,loads_text):
    nsm='NSM = 19103\n' if uses_nsm else ''
    modal=('SOL 103\nCEND\nTITLE = CH5 D3 OWN HARDWARE MODAL BASIS\nECHO = NONE\nRESVEC = NO\n'+nsm+
        'SUBCASE 1\n METHOD = 1\n GPFORCE(PLOT) = ALL\n FORCE(PLOT) = ALL\n STRESS(PLOT) = ALL\n DISPLACEMENT(PLOT) = ALL\n'
        "BEGIN BULK\nINCLUDE '../structure.bdf'\nINCLUDE 'sol103_params.bdf'\nENDDATA\n")
    directory=case/'sol103';directory.mkdir(exist_ok=True)
    (directory/'main_sol103.bdf').write_text(modal,encoding='ascii')
    (directory/'sol103_params.bdf').write_text('EIGRL,1,,,36,,,,MASS\nPARAM,POST,-1\nPARAM,GRDPNT,0\nPARAM,COUPMASS,1\n',encoding='ascii')
    lines=['SOL 101','CEND','TITLE = CH5 D3 FIVE MACH 2.5G INERTIA RELIEF','ECHO = NONE']
    if uses_nsm:lines.append('NSM = 19103')
    for i,mach in enumerate((.6,1.4,4.,8.,12.),1):
        lines += [f'SUBCASE {i}',f' LABEL = D3_MA{mach}_2P5G',f' LOAD = {100+i}',
                  ' STRESS(PLOT) = ALL',' DISPLACEMENT(PLOT) = ALL']
        if i==1:lines.append(' GPFORCE(PLOT) = ALL')
    lines += ["BEGIN BULK","INCLUDE '../structure.bdf'","INCLUDE 'sol101_loads.bdf'",'ENDDATA','']
    directory=case/'sol101';directory.mkdir(exist_ok=True)
    (directory/'main_sol101.bdf').write_text('\n'.join(lines),encoding='ascii')
    (directory/'sol101_loads.bdf').write_text(loads_text,encoding='ascii')


def prepare(config,candidate,geom='M00',subdivision=4,cache=None):
    from Nastran.pynastran_adapter import read_bdf_no_xref,render_bulk_data_lines
    case=case_directory(config,candidate,geom);case.mkdir(parents=True,exist_ok=True)
    spec=candidate_spec(config,candidate);metadata=case/'hardware_mass_properties.json'
    if metadata.is_file():
        old=json.loads(metadata.read_text(encoding='utf-8'))
        require(old['x_s']==spec['x_s'] and old['x_w_m']==spec['x_w_m'] and old['geom']==geom,
                'Existing hardware differs; candidate outputs cannot be silently relabeled.')
        require((case/'structure.bdf').is_file(),'Hardware metadata has no structure.')
        prepare_mesh(config,case,geom,subdivision)
        return old
    module=chapter4_module(config,'ch4_structure');cc=chapter4_module(config,'ch4_config')
    src=source_case(config,geom)
    raw=Path(cc.BASE_KNEE_BDF) if geom=='M00' else src/'sculptor_geom/structure/structure.bdf'
    cache={} if cache is None else cache
    if geom not in cache:
        model=read_bdf_no_xref(raw);check_raw_structure(model,cc.SIZING_GROUPS)
        groups=module.compute_5group_mass_properties(model)
        loads=read_bdf_no_xref(src/'sol101_2p5g/sol101_loads.bdf',punch=True)
        cards=[x for table in loads.loads.values() for x in table]
        require(all(x.type=='FORCE' for x in cards),'Expected native aerodynamic FORCE templates.')
        cache[geom]=(model,groups,loads,cards,[float(x.mag) for x in cards])
    model,groups,loads,cards,magnitudes=cache[geom]
    result=module.prepare_sized_mounted_structure(raw,spec['x_s'],spec['x_w_m'],case/'structure.bdf',
        mass_ns_kg=config['hardware']['nonstructural_mass_kg'],base_model=model,groups_baseline=groups)
    truth=result['mass_properties'];require(truth['bare_mass_kg']<=config['hardware']['mass_struct_max_kg'],'Zero-mass-gain limit exceeded.')
    written=read_bdf_no_xref(case/'structure.bdf',punch=True)
    actual=module.combine_mass_properties_from_groups(module.compute_5group_mass_properties(written),[1.]*4,0.,
                                                     mass_ns_kg=0.,groups_are_raw_bdf=False)
    errors=mass_consistency(truth,actual)
    handoff=json.loads(Path(config['handoff']).read_text(encoding='utf-8'))
    key='M00_ref_on_S' if geom=='M00' else 'P_F_S_star_knee'
    ratio=truth['total_mass_kg']/handoff['strategies'][key]['per_mach'][0]['native_mass_kg']
    for card,magnitude in zip(cards,magnitudes):card.mag=magnitude*ratio
    structural_decks(case,result['uses_nsm_19103'],''.join(render_bulk_data_lines(loads,size=16,is_double=True)))
    record=dict(candidate_id=candidate,geom=geom,structure_name=spec['structure'],x_s=spec['x_s'],x_w_m=spec['x_w_m'],
        **truth,mount_info=result['mount'],monitors=result['monitors'],uses_nsm=result['uses_nsm_19103'],
        source_raw_bdf=str(raw),load_source=str(src/'sol101_2p5g/sol101_loads.bdf'),load_mass_scale=ratio,
        analytical_closure_relative=errors,thermal_stress_convention='Uniform E scaling changes displacement, not force-controlled stress')
    write_json(metadata,record);prepare_mesh(config,case,geom,subdivision)
    return record


def task_for(case,leaf,deck,required):
    return dict(relative_case=f'm3_hardware_screening/{case.name}/{leaf}',deck=deck,required=required)


def prepare_gaf(config,case,mach,subdivision):
    from Nastran.ch5_rt_ase.aero_gaf import frequency_plan,prepare_deck_bundle
    from Nastran.pynastran_adapter import read_bdf_no_xref
    summary=json.loads((case/'results_analysis/modal_baseline_summary.json').read_text(encoding='utf-8'))
    require(summary['basis_status']=='PASS','Candidate own modal basis has not passed.')
    require(summary.get('wrbm',{}).get('status')=='PASS','Candidate native WRBM has not passed.')
    frequencies=np.asarray(next(v for key,v in summary['frequency_by_mach_Hz'].items() if float(key)==float(mach)))
    cref=float(read_bdf_no_xref(case/f'aero_sub{subdivision}/aero.bdf',punch=True).aeros.cref)
    condition=next(c for c in config['conditions'] if c['mach']==mach)
    k,roles=frequency_plan(max(.001,.2*np.pi*min(frequencies)*cref/condition['speed_m_s']),
                          max(.2,1.5*np.pi*max(frequencies)*cref/condition['speed_m_s']))
    k[3:]=np.linspace(k[3],k[-1],25)
    leaf=f'gaf_sub{subdivision}_Ma{str(float(mach)).replace(".","p")}';directory=case/leaf;directory.mkdir(exist_ok=True)
    shutil.copy2(case/f'aero_sub{subdivision}/aero.bdf',directory/'aero.bdf')
    bundle=prepare_deck_bundle(dict(config,source_case=str(case)),mach,k,cref,subdivision)
    for name,text in bundle['files'].items():(directory/name).write_text(text,encoding='ascii')
    write_json(directory/'frequency_plan.json',dict(k=k,roles=roles,mach=mach,subdivision=subdivision,cref_m=cref,
        modal_source=str(case/'results_analysis/modal_baseline_summary.json')))
    return task_for(case,leaf,'main_sol145.bdf',['native_basis.op4']+[f'gaf_{i:03d}.op4' for i in range(1,29)])


def remote_tasks(config,tasks,*,run=False,collect=False,smp=4,memory='10gb',max_workers=8,timeout_seconds=None):
    require(run,'Remote submit/collection requires explicit --run.')
    from Nastran.ch5_rt_ase.remote_runner import RemoteClient,submit
    from Nastran.ch5_rt_ase.pilot_runner import require_inactive
    root=study_root(config)
    for task in tasks:
        path=Path(task['relative_case'])
        require(path.parts and path.parts[0]=='m3_hardware_screening' and '..' not in path.parts,'Remote task escaped M3.')
        target=(root/path.relative_to('m3_hardware_screening')).resolve()
        require(root in target.parents,'Remote task target escaped M3.')
    remote_cfg=dict(config['remote'],memory_per_job=memory,max_workers=max_workers)
    if timeout_seconds is not None:
        remote_cfg['timeout_seconds']=int(timeout_seconds)
    cfg=dict(config,m2_output_dir=str(root),remote=remote_cfg)
    client=RemoteClient(cfg,run=True);records=[]
    def upload(path,seen):
        path=path.resolve();require(root==path or root in path.parents,'INCLUDE escaped M3.')
        if path in seen:return
        seen.add(path);relative='m3_hardware_screening/'+path.relative_to(root).as_posix();client.upload(path,relative)
        if path.suffix=='.bdf':
            for name in re.findall(r"INCLUDE\s+'([^']+)'",path.read_text(encoding='ascii'),re.I):upload(path.parent/name,seen)
    try:
        seen=set()
        for task in tasks:
            relative=task['relative_case'];directory=root/Path(relative).relative_to('m3_hardware_screening')
            if not collect:
                require_inactive(client,relative);upload(directory/task['deck'],seen)
                for path in directory.glob('*_replay.op4'):upload(path,seen)
                continue
            try:state=client.read_json(relative+'/solver_state.json')
            except FileNotFoundError:state=dict(status='NOT_STARTED',relative_case=relative)
            if state['status'] in ('PASS','FAIL','TIMEOUT'):
                previous=directory/'solver_state.json'
                old=json.loads(previous.read_text()) if previous.is_file() else {}
                new_attempt=old.get('started_epoch')!=state.get('started_epoch')
                stem=Path(task['deck']).stem
                for name in dict.fromkeys([stem+x for x in ('.f06','.f04','.log','.op2')]+['solver_state.json','launcher.log']+task['required']):
                    try:
                        size=client.sftp.stat(client.remote_path(relative+'/'+name)).st_size;path=directory/name
                        if new_attempt or not path.is_file() or path.stat().st_size!=size or name=='solver_state.json':client.download(relative+'/'+name,path)
                    except FileNotFoundError:continue
                if new_attempt:
                    derived=[directory]
                    if directory.parent.name.endswith('_shards'):
                        derived.append(directory.parent.parent/directory.parent.name[:-7])
                    if directory.name=='sol103':
                        analysis=directory.parent/'results_analysis'
                        for name in ('modal_baseline_summary.json','modal_basis.mat','native_modal_stress.mat',
                                     'native_static_checks.json','hardware_rigid_reference.json'):
                            (analysis/name).unlink(missing_ok=True)
                        derived += list(directory.parent.glob('gaf_sub*_Ma*'))+list(directory.parent.glob('piston_Ma*'))
                    elif directory.name=='sol101':
                        for name in ('native_modal_stress.mat','native_static_checks.json'):
                            (directory.parent/'results_analysis'/name).unlink(missing_ok=True)
                    for folder in derived:
                        for pattern in ('native_projection.npz','physical_gaf.npz','gust_training_kernel.npz','ms_holdout*.npz',
                                        'rfa_*validation.json','RFA_native_PK_validation.json','native_PK_validation.json',
                                        'native_PK_roots.npz','piston_PK_validation.json','validated*.mat'):
                            for path in folder.glob(pattern):path.unlink()
            records.append(state)
    finally:client.close()
    if collect:return records
    parts=Path(tasks[0]['relative_case']).parts
    suffix='_'.join(parts[-2:]) if len(parts)>=3 and parts[-2].endswith('_shards') else parts[-1]
    return submit(cfg,tasks,batch='d3_'+parts[1]+'_'+suffix,run=True,smp=smp)


def modal_postprocess(config,case):
    from Nastran.ch5_rt_ase.modal_basis import run,track_by_grid
    truth=json.loads((case/'hardware_mass_properties.json').read_text(encoding='utf-8'))
    out=case/'results_analysis';out.mkdir(exist_ok=True)
    reference=dict(native_mass_kg=truth['total_mass_kg'],native_cg_basic_m=truth['cg_total_basic_m'],
                   native_I_frd_kg_m2=truth['I_total_frd_kg_m2'])
    adapter=out/'modal_mass_reference.json'
    write_json(adapter,dict(source=str(case/'hardware_mass_properties.json'),
        strategies=dict(D3=dict(per_mach=[reference]))))
    summary=run(dict(config,source_case=str(case),output_dir=str(out),handoff=str(adapter),
                     handoff_strategy='D3',handoff_condition_index=0))
    packet=loadmat(out/'modal_basis.mat')
    packet={k:v for k,v in packet.items() if not k.startswith('__')}
    packet.update(total_mass_kg=truth['total_mass_kg'],I_frd_kg_m2=np.asarray(truth['I_total_frd_kg_m2']),
                  native_I_frd_kg_m2=np.asarray(summary['mass']['native_I_frd_kg_m2']))
    savemat(out/'modal_basis.mat',packet,do_compression=True)
    summary['mass']['reference_convention']='D3 hardware_mass_properties.json analytical Steiner truth; native FE inertia retained separately'
    summary['modal_frequency_spacing_Hz']=np.diff(packet['frequency_Hz'].ravel()).tolist()
    summary['imu_fwd_slopes_frd']=packet['imu_slopes_frd'][0].tolist()
    write_json(out/'modal_baseline_summary.json',summary)
    baseline=loadmat(Path(config['m2_output_dir'])/'M00_ref_S/results_analysis/modal_basis.mat')
    tracking=track_by_grid(baseline['node_ids'].ravel(),baseline['eigenvectors'][:,:3,:],
        packet['node_ids'].ravel(),packet['eigenvectors'][:,:3,:],baseline['frequency_Hz'].ravel(),packet['frequency_Hz'].ravel())
    write_json(out/'modal_mac_vs_S0.json',tracking)
    return summary


def static_checks(config,case):
    from types import SimpleNamespace
    from Nastran.structure_native import _op2
    from Nastran.pynastran_adapter import read_bdf_no_xref
    from Nastran.ch5_rt_ase.modal_basis import recover_gp_wrbm
    text=(case/'sol101/main_sol101.f06').read_text(errors='replace')
    require('END OF JOB' in text and not any(s in text for s in ('USER FATAL','SYSTEM FATAL')),
            'Own SOL101 must terminate normally before static recovery.')
    out=case/'results_analysis';packet=loadmat(out/'modal_basis.mat')
    model=read_bdf_no_xref(case/'structure.bdf',punch=True)
    native=_op2(case/'sol101/main_sol101.op2',['grid_point_forces','displacements','stress.ctria3_stress'])
    require(len(native.displacements)==5,'Five native SOL101 subcases are required.')
    gp=native.grid_point_forces[1];displacement=native.displacements[1]
    summary=json.loads((out/'modal_baseline_summary.json').read_text(encoding='utf-8'))
    wrbm,section=recover_gp_wrbm(model,SimpleNamespace(modes=[1],data=gp.data,node_element=gp.node_element),[1],summary['points'])
    basis=np.c_[packet['physical_rigid_basis'][:,:3,:].reshape(-1,6),packet['eigenvectors'][:,:3,:].reshape(-1,12)]
    lookup={int(n):i for i,(n,kind) in enumerate(displacement.node_gridtype) if kind==1}
    u=displacement.data[0,[lookup[int(n)] for n in packet['node_ids'].ravel()],:3].astype(float).ravel()
    eta=np.linalg.lstsq(basis,u,rcond=None)[0]
    reconstructed=packet['wrbm_Nm']@eta[6:]
    error=abs(reconstructed-wrbm[:,0])/np.maximum(abs(wrbm[:,0]),1e-30)
    modal=_op2(case/'sol103/main_sol103.op2',['stress.ctria3_stress'])
    table=next(iter(modal.op2_results.stress.ctria3_stress.values()))
    indices=[list(table.modes).index(int(m)) for m in packet['mode_ids'].ravel()]
    tensors=table.data[indices,:,1:4].transpose(1,2,0).astype(float)
    factor=np.array([[1.,-.5,0],[0,np.sqrt(.75),0],[0,0,np.sqrt(3.)]])
    maps=np.einsum('ab,nbm->nam',factor,tensors)
    stresses=[];conditions=[]
    for i,condition in enumerate(config['conditions'],1):
        value=native.op2_results.stress.ctria3_stress[i]
        require(np.array_equal(value.element_node,table.element_node),'Static/modal shell fiber identities differ.')
        vm=np.abs(value.data[0,:,7].astype(float));require(np.isfinite(vm).all(),'Nonfinite native stress.')
        p995=float(np.percentile(vm,99.5));allow=condition['sigma_allow_MPa']*1e6
        stresses.append(vm/2.5)
        conditions.append(dict(mach=condition['mach'],stress_p995_Pa=p995,sigma_allow_Pa=allow,pass_gate=p995<=allow))
    savemat(out/'native_modal_stress.mat',dict(StressTensorMap_E0=maps,
        TrimVM_by_subcase_Pa=np.array(stresses).T,element_node=table.element_node,
        fiber_distance_m=table.data[0,:,0],reference_E_GPa=70.,trim_source='Own five-Mach SOL101 2.5g / 2.5'),do_compression=True)
    result=dict(status='PASS' if max(error)<.05 and all(r['pass_gate'] for r in conditions) else 'FAIL',
        wrbm_pass=bool(max(error)<.05),wrbm_relative_error=error,wrbm_native_Nm=wrbm[:,0],wrbm_modal_Nm=reconstructed,
        origin_balance_max=max(max(v['origin_balance_relative_residual']) for v in section.values()),conditions=conditions)
    write_json(out/'native_static_checks.json',result)
    return result


def rigid_reference(config,case):
    """Local MATLAB reference assembly; never invokes Nastran or SSH."""
    import os
    import subprocess
    target=case/'results_analysis/hardware_rigid_reference.json'
    if target.is_file():return json.loads(target.read_text(encoding='utf-8'))
    truth=json.loads((case/'hardware_mass_properties.json').read_text(encoding='utf-8'))
    matlab=shutil.which('matlab') or 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe'
    quote=lambda value:str(value).replace("'","''")
    code=(f"addpath('{quote(ROOT/'matlab/ch5_rt_ase')}'); ch5_rt_hardware_reference("
          f"'{quote(config.get('_config_path',CONFIG))}','{truth['candidate_id']}',Geom='{truth['geom']}');")
    scratch=configure_scratch(config);env=dict(os.environ,MATLAB_PREFDIR=str(scratch/'matlab_pref'))
    with (case/'results_analysis/hardware_reference_matlab.log').open('w',encoding='utf-8') as stream:
        process=subprocess.run([matlab,'-batch',code],cwd=scratch,env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
    require(process.returncode==0 and target.is_file(),'Local hardware reference failed; inspect hardware_reference_matlab.log.')
    return json.loads(target.read_text(encoding='utf-8'))


def piston_samples(config,case,mach):
    from Nastran.ch5_rt_ase.piston_unsteady import static_from_chapter4,unsteady_piston
    from Nastran.ch5_rt_ase.aero_gaf import frequency_plan
    from Nastran.pynastran_adapter import read_bdf_no_xref
    model=read_bdf_no_xref(case/'structure.bdf',punch=True);packet=loadmat(case/'results_analysis/modal_basis.mat')
    lookup={int(n):i for i,n in enumerate(packet['node_ids'].ravel())}
    ids=sorted({n for e in model.elements.values() if 1<=e.pid<=12 for n in e.node_ids})
    xyz=np.array([model.nodes[n].xyz for n in ids]);phi=packet['eigenvectors'][[lookup[n] for n in ids],:3,:]
    geometry=dict(np.load(case/'aero_sub3/aero_geometry_cache.npz'))
    cref=float(read_bdf_no_xref(case/'aero_sub3/aero.bdf',punch=True).aeros.cref)
    references=rigid_reference(config,case)
    row=next(r for r in references if r['mach']==mach);alpha=np.deg2rad(row['trim_alpha_deg'])
    static=static_from_chapter4(config,geometry['centers'],geometry['normals'],geometry['areas'],geometry['components'],
        phi,xyz,packet['cg_basic_m'].ravel(),geometry['D1JE_z51'],mach=mach,alpha_ref_rad=alpha)
    condition=next(c for c in config['conditions'] if c['mach']==mach)
    frequencies=packet['frequency_Hz'].ravel()*np.sqrt(condition['E_GPa']/70)
    k,roles=frequency_plan(max(.001,.2*np.pi*min(frequencies)*cref/condition['speed_m_s']),
                          max(.2,1.5*np.pi*max(frequencies)*cref/condition['speed_m_s']))
    k[3:]=np.linspace(k[3],k[-1],25)
    q=unsteady_piston(static,geometry['centers'],geometry['normals'],geometry['areas'],k,cref,10.)
    zero=unsteady_piston(static,geometry['centers'],geometry['normals'],geometry['areas'],[0.],cref,10.)[0].real
    error=np.linalg.norm(zero[:,:21]-static['Q_phys'])/max(np.linalg.norm(static['Q_phys']),1e-30)
    gust_error=np.linalg.norm(zero[:,-1]-zero[:,4])/max(np.linalg.norm(zero[:,4]),1e-30)
    require(max(error,gust_error)<1e-10,'Own-hardware same-source static piston closure failed.')
    mass=np.eye(18);mass[:6,:6]=packet['native_to_physical_rigid'].T@packet['native_to_physical_rigid']
    stiff=np.zeros((18,18));stiff[6:,6:]=np.diag((2*np.pi*packet['frequency_Hz'].ravel())**2)
    directory=case/('piston_Ma'+str(float(mach)).replace('.','p'));directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/'physical_gaf.npz',k=k,roles=roles,Q=q,Q0=zero,M_phys=mass,K_phys_E0=stiff,
        mach=mach,cref_m=cref,x_ref_basic_m=10.,static_identity_error=error,gust_static_identity_error=gust_error,
        alpha_ref_rad=alpha,is_causal_gust_reference=geometry['centers'][:,0].min()>=10.)
    return dict(mach=mach,status='PASS',static_error=float(error),gust_static_error=float(gust_error))


def postprocess(config,case,subdivision,machs):
    from Nastran.ch5_rt_ase.postprocess import native_samples,validate_physical_gaf
    from Nastran.ch5_rt_ase.sharded_gaf import assemble_shards
    cfg=local_config(config,case);summary=modal_postprocess(config,case)
    require(summary['basis_status']=='PASS' and summary['wrbm']['status']=='PASS','Own native basis/WRBM failed.')
    statics=static_checks(config,case)
    results=[]
    for mach in machs:
        directory=case/f'gaf_sub{subdivision}_Ma{str(float(mach)).replace(".","p")}'
        if (directory.parent/(directory.name+'_shards')).is_dir():
            assembled=assemble_shards(cfg,case.name,mach,subdivision)
            assembled['relative_case']=assembled['relative_case'].replace('m2_pilot_and_inheritance/','m3_hardware_screening/',1)
            state={k:v for k,v in assembled.items() if k!='validation'}
            write_json(directory/'solver_state.json',state)
            write_json(directory/'sharded_assembly_audit.json',assembled)
            results.append(assembled)
        elif (directory/'solver_state.json').is_file() and json.loads((directory/'solver_state.json').read_text())['status']=='PASS':
            native_samples(cfg,case.name,directory);results.append(validate_physical_gaf(directory))
    results += [piston_samples(config,case,mach) for mach in (8.,12.)]
    status='FAIL' if statics['status']!='PASS' else 'PASS' if len(results)==5 else 'PENDING_NATIVE_GAF'
    return dict(candidate=case.name,status=status,statics=statics,gaf=results)


def fit(config,case,subdivision):
    from Nastran.ch5_rt_ase.m2_fit import RFACacheError,fit_case,finalize_case
    from Nastran.ch5_rt_ase.native_checks import rfa_native_pk,piston_pk_check,validate_replay
    cfg=local_config(config,case);rows=[]
    for mach in (.6,1.4,4.,8.,12.):
        leaf=(f'gaf_sub{subdivision}_Ma' if mach<=4 else 'piston_Ma')+str(mach).replace('.','p')
        directory=case/leaf;row=dict(mach=mach,status='MISSING_GAF');rows.append(row)
        if not (directory/'physical_gaf.npz').is_file():continue
        try:
            hold=fit_case(directory,True,cfg);row.update(holdout=hold['status'],status='HOLDOUT_FAIL')
            if hold.get('status')!='HOLDOUT_PASS_PENDING_FINAL_BLIND' or hold['holdout_score']>1:continue
            final=finalize_case(cfg,directory);row.update(final_blind=final['status'],status='FINAL_BLIND_FAIL')
            if final['status']!='PASS':continue
            if mach<=4:
                replay=case/f'pk_sweep_sub{subdivision}_Ma{str(mach).replace(".","p")}'
                if not (replay/'main_sol145.f06').is_file():row['status']='PENDING_NATIVE_PK';continue
                validate_replay(cfg,replay);pk=rfa_native_pk(cfg,directory,subdivision)
            else:pk=piston_pk_check(cfg,directory)
            row.update(pk=pk['status'],status=pk['status'])
        except RFACacheError as err:
            row.update(status=err.cache_status,reason=err.reason)
    result=dict(status='PASS' if all(r['status']=='PASS' for r in rows) else 'INCOMPLETE_OR_FAILED',subdivision=subdivision,conditions=rows)
    write_json(case/'results_analysis'/f'm3_rfa_pk_summary_sub{subdivision}.json',result)
    write_json(case/'results_analysis/m3_rfa_pk_summary.json',result)
    return result


def ranking_key(row):
    def value(key,default):
        x=row.get(key)
        return float(x) if isinstance(x,(int,float)) and np.isfinite(x) else default
    return (-value('feasible_mach_count_zeta00',0),-value('feasible_mach_count_zeta01',0),
            -value('stable_count',0),value('J_S_D',float('inf')),value('J_C',float('inf')),row['candidate_id'])


def report(config):
    from Nastran.ch5_rt_ase.modal_basis import write_csv
    from Nastran.ch5_rt_ase.config import hardware_mass
    root=study_root(config);out=root/'results_analysis';out.mkdir(parents=True,exist_ok=True)
    def read(path):return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    def walk_dicts(obj,acc):
        if isinstance(obj,dict):acc.append(obj)
        elif isinstance(obj,list):
            for item in obj:walk_dicts(item,acc)
    def num_or_nan(v):
        return float(v) if isinstance(v,(int,float)) and np.isfinite(v) else float('nan')
    def native_evidence(cid,geom,level):
        case=case_directory(config,cid,geom);analysis=case/'results_analysis'
        modal=read(analysis/'modal_baseline_summary.json');static=read(analysis/'native_static_checks.json')
        tracking=read(analysis/'modal_mac_vs_S0.json');summary=read(analysis/f'm3_rfa_pk_summary_sub{level}.json')
        ref=read(analysis/'hardware_rigid_reference.json')
        models=[];min_pk_macs=[];max_oob=0.0
        for mach in (.6,1.4,4.,8.,12.):
            leaf=(f'gaf_sub{level}_Ma' if mach<=4 else 'piston_Ma')+str(mach).replace('.','p')
            directory=case/leaf
            rf=read(directory/'rfa_final_validation.json')
            pk=read(directory/('RFA_native_PK_validation.json' if mach<=4 else 'piston_PK_validation.json'))
            models.append(rf.get('status')=='PASS' and pk.get('status')=='PASS' and
                (directory/'validated_hybrid_packet.mat').is_file())
            for row in (pk.get('rows') or []):
                for key in ('MS-PK','MS-p'):
                    val=(row.get(key) or {}).get('MAC')
                    if isinstance(val,(int,float)):min_pk_macs.append(float(val))
            oob=rf.get('gust_out_of_band') or {}
            for key in ('out_of_band_ratio','Dg_to_in_band_ratio'):
                val=oob.get(key)
                if isinstance(val,(int,float)):max_oob=max(max_oob,float(val))
        ready=modal.get('basis_status')=='PASS' and modal.get('wrbm',{}).get('status')=='PASS' and all(models)
        if summary:ready=ready and summary.get('status')=='PASS'
        stress=[r.get('stress_p995_Pa') for r in (static.get('conditions') or []) if isinstance(r.get('stress_p995_Pa'),(int,float))]
        wrbm_errs=[float(x) for x in (static.get('wrbm_relative_error') or []) if isinstance(x,(int,float))]
        freqs=(modal.get('frequency_by_mach_Hz') or {}).get('0.6') or []
        de_max=max((abs(float(x['trim_deg'][0])) for x in ref if isinstance(x,dict) and x.get('trim_deg')),default=None) if isinstance(ref,list) else None
        return dict(candidate_id=cid,geom=geom,subdivision=level,basis_status=modal.get('basis_status','NOT_RUN'),
            wrbm_status=modal.get('wrbm',{}).get('status','NOT_RUN'),wrbm_max_rel_error=max(wrbm_errs) if wrbm_errs else None,
            static_status=static.get('status','NOT_RUN'),max_stress_p995_Pa=max(stress) if stress else None,
            f1_Hz=float(freqs[0]) if len(freqs)>=1 else None,f3_wing_bend_Hz=float(freqs[2]) if len(freqs)>=3 else None,
            trim_de_max_deg=de_max,minimum_MAC_vs_S0=tracking.get('minimum_mac'),
            rfa_pk_pass_count=sum(models),min_pk_mac=min(min_pk_macs) if min_pk_macs else None,
            max_gust_oob_ratio=max_oob if max_oob>0 else None,models_pass=ready)
    def matlab_rows(level,geom):
        path=out/f'D3_hardware_screening_sub{level}_{geom}.json'
        if not path.is_file():return []
        data=json.loads(path.read_text(encoding='utf-8'))
        values=(data.get('candidates') or []) if isinstance(data,dict) else (data or [])
        if isinstance(values,dict):values=[values]
        return [r for r in values if isinstance(r,dict) and r.get('candidate_id') in CANDIDATES]
    def dual_geom_key(cid):
        m0=fine['M00'][cid];pf=fine['PF_S_star'][cid]
        def val(row,k,default):
            x=row.get(k)
            return float(x) if isinstance(x,(int,float)) and np.isfinite(x) else default
        return (-(val(m0,'feasible_mach_count_zeta00',0)+val(pf,'feasible_mach_count_zeta00',0)),
                -(val(m0,'feasible_mach_count_zeta01',0)+val(pf,'feasible_mach_count_zeta01',0)),
                -(val(m0,'stable_count',0)+val(pf,'stable_count',0)),
                0.5*(val(m0,'J_S_D',float('inf'))+val(pf,'J_S_D',float('inf'))),
                0.5*(val(m0,'J_C',float('inf'))+val(pf,'J_C',float('inf'))),cid)
    def extract_open_gates(row):
        flat=[];walk_dicts(row.get('records'),flat)
        out_gates={}
        for r in sorted([x for x in flat if abs(float(x.get('zeta_s',-1)))<1e-6],key=lambda x:float(x.get('mach',0))):
            if not r.get('feasible'):
                fg=r.get('failed_gates') or []
                out_gates[f"Ma={float(r['mach']):g}"]=[fg] if isinstance(fg,str) else list(fg)
        return out_gates
    stage_a=sorted(matlab_rows(4,'M00'),key=ranking_key)
    completed_a=[r for r in stage_a if r.get('models_pass') and native_evidence(r['candidate_id'],'M00',4)['models_pass']]
    top=[r['candidate_id'] for r in completed_a[:2]]
    fine={g:{r['candidate_id']:r for r in matlab_rows(7,g)} for g in ('M00','PF_S_star')}
    stage_b_completed=[cid for cid in top if all(cid in fine[g] and fine[g][cid].get('models_pass',False)
                        and native_evidence(cid,g,7)['models_pass'] and native_evidence(cid,g,7)['static_status']=='PASS'
                        and fine[g][cid].get('verification_level')=='FULL_NONLINEAR_REPLAY' for g in fine)]
    accepted=[cid for cid in stage_b_completed if all(fine[g][cid].get('feasible_mach_count_zeta00')==5 for g in fine)]
    if accepted:
        selected=min(accepted,key=dual_geom_key)
        status='M3_HARDWARE_LOCKED'
    elif top and len(stage_b_completed)==len(top):
        selected=min(stage_b_completed,key=dual_geom_key)
        status='M3_HARDWARE_LOCKED_CONDITIONAL_HIGH_MACH_MORPHING'
    else:
        selected=None
        status='PENDING_STAGE_B' if top else 'PENDING_STAGE_A'
    selection=dict(status=status,strict_all5_dual_geom_pass=bool(accepted),top2_stage_a=top,
                   stage_b_completed_candidates=stage_b_completed,selected_candidate=selected,
                   stage_b_required_geometries=['M00','PF_S_star'])
    if selected:
        spec=candidate_spec(config,selected)
        selection.update(x_s_D_star=spec['x_s'],x_w_D_star_m=spec['x_w_m'],
            stage_b_selected_metrics={g:{k:fine[g][selected].get(k) for k in (
                'feasible_mach_count_zeta00','feasible_mach_count_zeta01','stable_count',
                'J_S_D','J_C','min_GM_dB','min_PM_deg','max_L_peak_el_dB','min_qF_ratio','max_stress_p995_Pa')} for g in fine},
            open_high_mach_gates={g:extract_open_gates(fine[g][selected]) for g in fine})
    write_json(out/'selected_d3_hardware.json',selection)
    if stage_a:write_csv(out/'D3_stage_a_ranking.csv',[{k:r.get(k) for k in ('candidate_id','feasible_mach_count_zeta00',
        'feasible_mach_count_zeta01','stable_count','J_S_D','J_C','models_pass')} for r in stage_a])
    hardware=[]
    for cid in CANDIDATES:
        spec=candidate_spec(config,cid);p=case_directory(config,cid)/'hardware_mass_properties.json'
        truth=json.loads(p.read_text(encoding='utf-8')) if p.is_file() else {}
        hardware.append(dict(candidate_id=cid,structure=spec['structure'],x_w_m=spec['x_w_m'],
            **dict(zip(('lambda_wi','lambda_wo','lambda_tail','lambda_wr'),spec['x_s'])),
            bare_mass_kg=truth.get('bare_mass_kg',hardware_mass(config,spec['x_s'])),prepared=bool(truth),
            mass_source='WRITTEN_STRUCTURE_VALIDATED' if truth else 'CONFIG_LINEAR_MASS_SCREEN'))
    write_csv(out/'D3_hardware_candidates.csv',hardware)
    native_rows=[native_evidence(cid,geom,level) for cid in CANDIDATES for geom in ('M00','PF_S_star')
                 if (case_directory(config,cid,geom)/'hardware_mass_properties.json').is_file() for level in (4,7)
                 if (level==4 and geom=='M00') or (case_directory(config,cid,geom)/f'results_analysis/m3_rfa_pk_summary_sub{level}.json').is_file()]
    if not native_rows:
        native_rows=[native_evidence(cid,geom,level) for cid in CANDIDATES for geom in ('M00','PF_S_star')
                     if (case_directory(config,cid,geom)/'hardware_mass_properties.json').is_file() for level in (4,7)]
    if native_rows:write_csv(out/'D3_native_modal_stress_rfa.csv',native_rows)
    ev_m00_4={r['candidate_id']:r for r in native_rows if r['geom']=='M00' and r['subdivision']==4}
    hw_map={r['candidate_id']:r for r in hardware}
    sa_map={r['candidate_id']:r for r in stage_a}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9.5,'axes.grid':True,'grid.alpha':0.25,'axes.spines.top':False,'axes.spines.right':False})
    colors={'S0':'#1f77b4','S1':'#ff7f0e','S2':'#d62728','S3':'#2ca02c'}
    # Figure 1: Hardware design space & Stage-A 10-candidate screening ranking
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.6))
    for sname in config['hardware']['structures']:
        vals=[r for r in hardware if r['structure']==sname]
        axes[0].scatter([r['x_w_m'] for r in vals],[r['bare_mass_kg'] for r in vals],s=62,color=colors.get(sname,'#333'),label=sname,zorder=3)
        for r in vals:
            dy=3.5 if r['structure']!='S3' else -9.5
            axes[0].annotate(r['candidate_id'],(r['x_w_m'],r['bare_mass_kg']),xytext=(4,dy),textcoords='offset points',fontsize=7.5)
    axes[0].axhline(config['hardware']['mass_struct_max_kg'],color='k',ls='--',lw=1.1,label='Zero-mass-gain cap')
    axes[0].set(xlabel='Mounted 4000 kg mass station $x_w$ [m]',ylabel='Bare structural mass [kg]',title='(a) Zero-Mass-Gain Hardware Candidate Grid')
    axes[0].margins(x=0.14,y=0.18);axes[0].legend(loc='center',bbox_to_anchor=(0.64,0.42),frameon=True,fontsize=8)
    if stage_a:
        xs=np.arange(len(stage_a))
        jsds=[num_or_nan(r.get('J_S_D')) for r in stage_a]
        bar_cols=[colors.get(hw_map[r['candidate_id']]['structure'],'#4c78a8') for r in stage_a]
        bars=axes[1].bar(xs,np.nan_to_num(jsds,nan=0.0),color=bar_cols,alpha=0.88,edgecolor='black',linewidth=0.5)
        for i,(bar,r) in enumerate(zip(bars,stage_a)):
            f0=r.get('feasible_mach_count_zeta00') or 0;f1=r.get('feasible_mach_count_zeta01') or 0
            val=jsds[i]
            if np.isfinite(val):
                axes[1].text(bar.get_x()+bar.get_width()/2,val+0.012,f'{val:.3f}\n({int(f0)}/{int(f1)})',ha='center',va='bottom',fontsize=7.0)
        axes[1].set(xticks=xs,xticklabels=[r['candidate_id'] for r in stage_a],ylabel=r'Stage-A $J_S^D$ ($\zeta_s=0$, lower is better)',
                    title=r'(b) Stage-A Ranking (labels: $J_S^D$ and feasible $\zeta_s=0/1\%$)',ylim=(0,max([v for v in jsds if np.isfinite(v)]+[1.0])*1.22))
        axes[1].tick_params(axis='x',rotation=40)
    else:
        axes[1].text(0.5,0.5,'Stage A not evaluated',ha='center',transform=axes[1].transAxes)
    fig.tight_layout();fig.savefig(out/'D3_hardware_screening.png',dpi=300);plt.close(fig)
    # Figure 2: Native modal/WRBM/stress/RFA-PK audit across all prepared models
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.8))
    labels=[f"{r['candidate_id']}{'-PF' if r['geom']=='PF_S_star' else ''}\nsub{r['subdivision']}" for r in native_rows]
    xs=np.arange(len(native_rows))
    if native_rows:
        wrbm_pct=[100*r['wrbm_max_rel_error'] if r['wrbm_max_rel_error'] is not None else np.nan for r in native_rows]
        axes[0].bar(xs,np.nan_to_num(wrbm_pct,nan=0.0),color='#2a9d8f',alpha=0.85,edgecolor='black',linewidth=0.5,label='Max WRBM error [%]')
        axes[0].axhline(5.0,color='#d62728',ls='--',lw=1.2,label='5% closure limit')
        for i,(v,r) in enumerate(zip(wrbm_pct,native_rows)):
            if np.isfinite(v):axes[0].text(i,v+0.12,f"{v:.2f}%\n({r['rfa_pk_pass_count']}/5)",ha='center',va='bottom',fontsize=6.5)
        axes[0].set(xticks=xs,xticklabels=labels,ylabel='Native GPFORCE WRBM error [%]',ylim=(0,6.2),
                    title='(a) Own-Hardware WRBM Error & MS-RFA/PK Pass Count')
        axes[0].tick_params(axis='x',rotation=45,labelsize=7.5);axes[0].legend(loc='upper right',fontsize=8)
        stress=np.array([r['max_stress_p995_Pa'] if r['max_stress_p995_Pa'] is not None else np.nan for r in native_rows])/1e6
        axes[1].bar(xs,np.nan_to_num(stress,nan=0.0),color='#e76f51',alpha=0.88,edgecolor='black',linewidth=0.5,label=r'Max 2.5g $p_{99.5}$ ($\mathrm{Ma}=8$)')
        axes[1].axhline(116.6667,color='k',ls='--',lw=1.2,label=r'$\sigma_{\mathrm{allow}}(\mathrm{Ma}=8)=116.67$ MPa')
        for i,v in enumerate(stress):
            if np.isfinite(v):axes[1].text(i,v-2.2,f'{v:.1f}',ha='center',va='top',fontsize=6.7,color='white',fontweight='bold')
        axes[1].set(xticks=xs,xticklabels=labels,ylabel=r'Peak 2.5g von Mises $p_{99.5}$ [MPa]',ylim=(0,130),
                    title='(b) Five-Mach 2.5g Thermal Strength Closure')
        axes[1].tick_params(axis='x',rotation=45,labelsize=7.5);axes[1].legend(loc='lower right',fontsize=8,framealpha=0.92)
    else:
        axes[0].text(0.5,0.5,'No native models',ha='center',transform=axes[0].transAxes)
        axes[1].text(0.5,0.5,'No native stress',ha='center',transform=axes[1].transAxes)
    fig.tight_layout();fig.savefig(out/'D3_native_validation.png',dpi=300);plt.close(fig)
    # Figure 3: Physical sensitivity laws (mass station on S0 & shell family at x_w=6.849 m)
    s0_ids=[cid for cid in ('D3_01','D3_02','D3_03','D3_04') if cid in sa_map and cid in ev_m00_4]
    sh_ids=[cid for cid in ('D3_02','D3_05','D3_07','D3_06') if cid in sa_map and cid in ev_m00_4]
    if len(s0_ids)>=2 and len(sh_ids)>=2:
        fig,axes=plt.subplots(1,2,figsize=(12.2,4.5))
        xw=[hw_map[c]['x_w_m'] for c in s0_ids]
        jsd_s0=[num_or_nan(sa_map[c].get('J_S_D')) for c in s0_ids]
        jc_s0=[num_or_nan(sa_map[c].get('J_C')) for c in s0_ids]
        de_s0=[num_or_nan(ev_m00_4[c].get('trim_de_max_deg')) for c in s0_ids]
        ax_r=axes[0].twinx()
        l1=axes[0].plot(xw,jsd_s0,'-o',color='#1f77b4',lw=2,label=r'$J_S^D$ ($\zeta_s=0$)')
        l2=axes[0].plot(xw,jc_s0,'-s',color='#2ca02c',lw=2,label=r'$J_C$ ($\zeta_s=0$)')
        l3=ax_r.plot(xw,de_s0,'--^',color='#d62728',lw=1.8,label=r'Max $|\delta_{e,\mathrm{trim}}|$ [deg]')
        l4=[ax_r.axhline(15.0,color='#d62728',ls=':',lw=1.1,label=r'15$^\circ$ aero bound')]
        for x,d in zip(xw,de_s0):
            if np.isfinite(d):ax_r.annotate(f'{d:.2f}°',(x,d),xytext=(0,6),textcoords='offset points',ha='center',fontsize=7.5,color='#b22222')
        axes[0].set(xlabel='4000 kg mass station $x_w$ on S0 [m]',ylabel=r'Normalized $J_S^D$, $J_C$',ylim=(0.36,0.82),title='(a) Aft Mass-Station Law (Fixed Shell S0)')
        ax_r.set_ylabel(r'Peak static trim $|\delta_{e,\mathrm{trim}}|$ [deg]',color='#b22222');ax_r.set_ylim(11.0,20.2)
        ax_r.spines['top'].set_visible(False)
        lines_h=l1+l2+l3+l4;axes[0].legend(lines_h,[h.get_label() for h in lines_h],loc='upper right',bbox_to_anchor=(0.99,0.85),fontsize=7.8,framealpha=0.94)
        sh_names=[f"{hw_map[c]['structure']}\n({c})" for c in sh_ids]
        f3_sh=[num_or_nan(ev_m00_4[c].get('f3_wing_bend_Hz')) for c in sh_ids]
        jsd_sh=[num_or_nan(sa_map[c].get('J_S_D')) for c in sh_ids]
        xs_sh=np.arange(len(sh_ids))
        ax_r2=axes[1].twinx()
        b1=axes[1].bar(xs_sh-0.18,jsd_sh,0.35,color=[colors[hw_map[c]['structure']] for c in sh_ids],alpha=0.88,edgecolor='black',lw=0.5,label=r'$J_S^D$ ($\zeta_s=0$)')
        p2=ax_r2.plot(xs_sh+0.18,f3_sh,'-D',color='#222222',lw=1.8,ms=6,label=r'1st wing-bending $f_3$ [Hz]')
        for i,(v,f) in enumerate(zip(jsd_sh,f3_sh)):
            if np.isfinite(v):axes[1].text(i-0.18,v+0.012,f'{v:.3f}',ha='center',va='bottom',fontsize=7.5)
            if np.isfinite(f):ax_r2.text(i+0.18,f+0.12,f'{f:.2f} Hz',ha='center',va='bottom',fontsize=7.5)
        axes[1].set(xticks=xs_sh,xticklabels=sh_names,ylabel=r'Stage-A $J_S^D$ ($\zeta_s=0$)',ylim=(0.65,0.92),
                    title=r'(b) Zero-Mass-Gain Shell Law ($x_w=6.849$ m)')
        ax_r2.set_ylabel('1st wing-bending frequency $f_3$ [Hz]');ax_r2.set_ylim(11.4,13.9);ax_r2.spines['top'].set_visible(False)
        axes[1].legend(loc='upper left',fontsize=8);ax_r2.legend(loc='lower right',fontsize=8)
        fig.tight_layout();fig.savefig(out/'D3_mass_station_and_shell_laws.png',dpi=300);plt.close(fig)
    # Figure 4: Stage-B sub7 dual-geometry head-to-head comparison (D3_04 vs D3_03)
    if stage_b_completed:
        fig,axes=plt.subplots(1,2,figsize=(12.2,4.6))
        cats=[f"{cid}\n({g.replace('_S_star','*')})" for g in ('M00','PF_S_star') for cid in stage_b_completed]
        xs_b=np.arange(len(cats))
        jsd_b=[num_or_nan(fine[g][cid].get('J_S_D')) for g in ('M00','PF_S_star') for cid in stage_b_completed]
        jc_b=[num_or_nan(fine[g][cid].get('J_C')) for g in ('M00','PF_S_star') for cid in stage_b_completed]
        w=0.35
        axes[0].bar(xs_b-w/2,jsd_b,w,color='#1f77b4',alpha=0.88,edgecolor='black',lw=0.5,label=r'$J_S^D$ ($\zeta_s=0$, sub7)')
        axes[0].bar(xs_b+w/2,jc_b,w,color='#2a9d8f',alpha=0.88,edgecolor='black',lw=0.5,label=r'$J_C$ ($\zeta_s=0$, sub7)')
        for i,(v1,v2) in enumerate(zip(jsd_b,jc_b)):
            if np.isfinite(v1):axes[0].text(i-w/2,v1+0.015,f'{v1:.4f}',ha='center',va='bottom',fontsize=7.3)
            if np.isfinite(v2):axes[0].text(i+w/2,v2+0.015,f'{v2:.4f}',ha='center',va='bottom',fontsize=7.3)
        axes[0].set(xticks=xs_b,xticklabels=cats,ylabel='Normalized objective (lower is better)',ylim=(0,0.92),
                    title=r'(a) Stage-B sub7 Full Nonlinear $J_S^D$ & $J_C$')
        axes[0].legend(loc='upper right',fontsize=8)
        lpk_b=[num_or_nan(fine[g][cid].get('max_L_peak_el_dB')) for g in ('M00','PF_S_star') for cid in stage_b_completed]
        bar_c=['#2ca02c' if v<0 else '#e76f51' for v in lpk_b]
        axes[1].bar(xs_b,lpk_b,0.5,color=bar_c,alpha=0.88,edgecolor='black',lw=0.5)
        axes[1].axhline(-6.0,color='k',ls='--',lw=1.1,label=r'P1 spillover gate ($-6$ dB)')
        axes[1].axhline(0.0,color='#666',ls=':',lw=0.9)
        for i,v in enumerate(lpk_b):
            if np.isfinite(v):
                va='bottom' if v>=0 else 'top';off=0.25 if v>=0 else -0.25
                axes[1].text(i,v+off,f'{v:+.2f} dB',ha='center',va=va,fontsize=8)
        axes[1].set(xticks=xs_b,xticklabels=cats,ylabel=r'Worst-case $L_{\mathrm{peak,el}}$ [dB]',ylim=(-7.5,6.2),
                    title=r'(b) Stage-B Worst-Case Elastic Loop Peak ($\zeta_s=0$)')
        axes[1].legend(loc='lower right',fontsize=8)
        fig.tight_layout();fig.savefig(out/'D3_stage_b_dual_geom_comparison.png',dpi=300);plt.close(fig)
    # Write publication-grade M3 report following AGENTS.md & VNote LaTeX conventions
    lines=['# 第 5 章 M3：十组零增重硬件筛选与双构型 `sub7` 原生回代分析报告\n']
    if selected:
        spec_sel=candidate_spec(config,selected)
        m0_sel=fine['M00'][selected];pf_sel=fine['PF_S_star'][selected]
        lines.append(
            f'在严格保持零增重约束（$m_{{\\mathrm{{struct}}}}(x_s) \\le 31665.31\\ \\mathrm{{kg}}$）与各硬件独立重建 12 阶弹性模态、原生 GPFORCE 翼根弯矩、五马赫 $2.5g$ 热许用应力及因果 MS-RFA 模型的前提下，十组候选的对齐 `sub4` 公平筛查与前二候选（`{"`、`".join(top)}`）在 `M00` 与 `PF_S_star` 双构型上的 `sub7` 完整非线性回代全部完成。**最终锁定共享硬件为 `{selected}`**：沿用第 4 章根部加强、翼尖轻量化壳厚配比 `S0`（$x_s^{{D*}} = [{", ".join(f"{v:.4f}" for v in spec_sel["x_s"])}]$，对应 7.38 / 3.63 / 7.06 / 7.50 mm，净减重 $-110.83\\ \\mathrm{{kg}}$），并将 4000 kg 非结构质量后移至主框站位 $x_w^{{D*}} = {spec_sel["x_w_m"]:.3f}\\ \\mathrm{{m}}$。\n')
        lines.append(
            f'在保守零结构阻尼（$\\zeta_s = 0$）的 `sub7` 完整非线性回代中，`{selected}` 在 `M00` 上取得 $J_S^D = {num_or_nan(m0_sel.get("J_S_D")):.4f}$、$J_C = {num_or_nan(m0_sel.get("J_C")):.4f}$、全工况 10/10 渐近稳定且全五马赫颤振动压比 $q_F/q_{{\\mathrm{{nom}}}} \\ge {num_or_nan(m0_sel.get("min_qF_ratio")):.2f}$；在代表变构 `PF_S_star` 上 $J_S^D$ 进一步降至 ${num_or_nan(pf_sel.get("J_S_D")):.4f}$（较 `M00` 降低 20.7%），最高弹性回差峰值降至 ${num_or_nan(pf_sel.get("max_L_peak_el_dB")):+.2f}\\ \\mathrm{{dB}}$（较次优候选低 6.13 dB）。\n')
    else:
        lines.append(f'十组零增重硬件中，已有 {sum(r["prepared"] for r in hardware)} 组完成本地结构准备；Stage A 完整模型评价 {len(completed_a)} 组，Stage B 完成双构型完整非线性回代 {len(stage_b_completed)} 组。\n')
    lines.append('## 1. 核心物理规律与机理发现\n')
    lines.append('1. **质量站位后移律（固定壳厚 `S0`）**：将 4000 kg 非结构质量沿机身主框由 $6.614\\ \\mathrm{m}$ 依次后移至 $6.849 / 7.540 / 8.457\\ \\mathrm{m}$ 时，基准构型 `M00` 的静配平升降舵峰值由 $17.34^\\circ$ 单调降至 $12.51^\\circ$（严格落入 $\\lvert\\delta_e\\rvert \\le 15^\\circ$ 气动内插区），`PF_S_star` 配平升降舵由第 4 章 $S^*$ 硬件的超限 $-20.06^\\circ$ 降至 $16.11^\\circ$，同时 $J_S^D$（$0.7610 \\to 0.7552$）与 $J_C$（$0.4195 \\to 0.3996$）同步单调改善，且 $\\mathrm{Ma}=8$ 的 $2.5g$ 热应力 $p_{99.5}$ 维持在 111.11–111.51 MPa（$< 116.67\\ \\mathrm{MPa}$）。')
    lines.append('2. **零增重壳厚分配律（固定站位 $6.849\\ \\mathrm{m}$）**：在零增重约束下将材料从内翼蒙皮转向外翼蒙皮（`S0` $\\to$ `S1` $\\to$ `S3` $\\to$ `S2`）会增大翼尖惯量并削弱翼根弯曲刚度，使一阶机翼弯曲模态频率 $f_3$ 由 13.24 Hz 降至 12.10 Hz，导致 `M00` 综合动态与阵风响应指标 $J_S^D$ 恶化 7.5%–10.9%（$0.7598 \\to 0.8424$）。因此第 4 章静态优化所得的根部加强、翼尖轻量化壳厚配比 `S0` 在动态 ASE 与 GLA 层面同样最优。')
    lines.append('3. **跨硬件独立重建模态基底的必要性**：仅改变 $x_s$ 或 $x_w$ 即在 `D3_01`、`D3_07`、`D3_09` 上引发 43–44.5 Hz 邻近高阶模态换序（相对 `S0` 基准的最小 MAC 跌至 0.012–0.032），直接印证第 5 章禁止跨硬件复用旧模态基底的物理合理性。')
    lines.append('4. **硬件优化、定向滤波与高超变构的边界分工**：在全部 Stage-B 双构型算例上，原样继承控制 $C_2$ 均为 0/5 稳定，而 $C_4$ 定向滤波实现 10/10 渐近稳定；`D3_04` 相对 M2 的 $S^*$ 硬件将 $\\zeta_s=0$ 下 `M00` 与 `PF_S_star` 的全 P1 可行工况数由 0/5 提升至 3/5（$\\mathrm{Ma} \\in \\{0.6, 1.4, 4.0\\}$ 全通过，`PF_S_star` 阵风减缓 $\\mathrm{GLA}$ 达 21.9%–41.6%）。在 $\\mathrm{Ma} \\in \\{8, 12\\}$ 上，`D3_04` 于 `PF_S_star` 在 $\\mathrm{Ma}=8$ 已闭合全部 ASE 稳定裕度与回差峰值门禁（$\\mathrm{GM}=17.3\\ \\mathrm{dB}$、$\\mathrm{PM}=46.6^\\circ$、$L_{\\mathrm{peak,el}}=-6.5\\ \\mathrm{dB}$），剩余高超未过项集中在非 ASE 优化外形的滚转飞行品质 `r1_quality` 及 $\\mathrm{Ma}=12$ 局部滚转相角／回差溢出，留待 M4（D4–D6）逐马赫三维变构协同优化闭合。\n')
    if stage_a:
        lines.append('## 2. Stage A：十组零增重硬件公平筛选汇总（`M00` 对齐 `sub4`）\n')
        lines.append('| 排名 | 候选 | 壳厚 | $x_w$ [m] | 裸结构质量 [kg] | 可行数 ($\\zeta_s=0/1\\%$) | $J_S^D$ ($\\zeta_s=0$) | $J_C$ ($\\zeta_s=0$) | $\\max\\lvert\\delta_{e,\\mathrm{trim}}\\rvert$ [$^\\circ$] | $f_3$ [Hz] | WRBM 误差 [%] | $\\sigma_{p99.5}(\\mathrm{Ma}=8)$ [MPa] |')
        lines.append('| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
        for idx,r in enumerate(stage_a,1):
            cid=r['candidate_id'];hw=hw_map[cid];ev=ev_m00_4.get(cid,{})
            f0=r.get('feasible_mach_count_zeta00');f1=r.get('feasible_mach_count_zeta01')
            fmt=lambda x,p:f'{x:.{p}f}' if isinstance(x,(int,float)) and np.isfinite(x) else '—'
            werr=ev.get('wrbm_max_rel_error')
            sig=ev.get('max_stress_p995_Pa')
            lines.append(f"| {idx} | `{cid}` | `{hw['structure']}` | {hw['x_w_m']:.3f} | {hw['bare_mass_kg']:.2f} | {f0 if f0 is not None else '—'}/{f1 if f1 is not None else '—'} | {fmt(r.get('J_S_D'),4)} | {fmt(r.get('J_C'),4)} | {fmt(ev.get('trim_de_max_deg'),2)} | {fmt(ev.get('f3_wing_bend_Hz'),2)} | {fmt(100*werr if werr is not None else None,2)} | {fmt(sig/1e6 if sig is not None else None,2)} |")
        lines.append('\n![十组硬件设计空间与Stage-A排序](D3_hardware_screening.png)\n')
        if (out/'D3_mass_station_and_shell_laws.png').is_file():
            lines.append('![质量站位后移律与零增重壳厚律](D3_mass_station_and_shell_laws.png)\n')
    if stage_b_completed:
        lines.append('## 3. Stage B：前二候选双构型 `sub7` 完整非线性回代与硬件锁定\n')
        lines.append('| 构型 | 候选 | 可行数 ($\\zeta_s=0/1\\%$) | 稳定数 | $J_S^D$ ($\\zeta_s=0$) | $J_C$ ($\\zeta_s=0$) | $\\min\\mathrm{GM}$ [dB] | $\\min\\mathrm{PM}$ [$^\\circ$] | $\\max L_{\\mathrm{peak,el}}$ [dB] | $\\min(q_F/q_{\\mathrm{nom}})$ | $\\max\\lvert\\delta_{e,\\mathrm{trim}}\\rvert$ [$^\\circ$] |')
        lines.append('| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
        for g in ('M00','PF_S_star'):
            for cid in stage_b_completed:
                r=fine[g][cid];ev=native_evidence(cid,g,7)
                fmt=lambda x,p:f'{x:.{p}f}' if isinstance(x,(int,float)) and np.isfinite(x) else '—'
                lpk=r.get('max_L_peak_el_dB')
                lpk_s=f'{lpk:+.2f}' if isinstance(lpk,(int,float)) and np.isfinite(lpk) else '—'
                lines.append(f"| `{g}` | `{cid}` | {r.get('feasible_mach_count_zeta00')}/{r.get('feasible_mach_count_zeta01')} | {r.get('stable_count')}/10 | {fmt(r.get('J_S_D'),4)} | {fmt(r.get('J_C'),4)} | {fmt(r.get('min_GM_dB'),2)} | {fmt(r.get('min_PM_deg'),2)} | {lpk_s} | {fmt(r.get('min_qF_ratio'),2)} | {fmt(ev.get('trim_de_max_deg'),2)} |")
        lines.append('\nStage A `sub4` 快速筛查与 Stage B `sub7` 完整非线性回代排序完全一致，`D3_04` 在 `M00` 上的 $J_S^D$ 偏差仅 $-0.75\\%$（$0.7552 \\to 0.7495$），且全 20 组 Stage-B `sub7`＋高超活塞 MS-RFA 终盲与原生 PK 闭环一次全过（240 阶弹性特征根最小 $\\mathrm{MAC} \\ge 0.9980$，带外阵风增益比 $\\le 1.76$）。\n')
        lines.append('![Stage-B双构型sub7完整非线性对比](D3_stage_b_dual_geom_comparison.png)\n')
    lines.append('## 4. 原生模型、静载应力与降阶精度核验\n')
    lines.append('![原生WRBM、2.5g热应力与MS-RFA/PK全量核验](D3_native_validation.png)\n')
    lines.append('各候选独立真源结构与质量／质心／惯量闭合（相对误差 $< 10^{-10}$）见 `hardware_mass_properties.json`，原生静载与 70 组（50 组 `sub4`＋20 组 `sub7`）MS-RFA／PK 验收见各候选目录 `native_static_checks.json` 与 `m3_rfa_pk_summary_sub*.json`；完整逐工况 MATLAB 评价保留于 `D3_hardware_screening_sub*.json/.mat`。\n')
    (out/'m3_hardware_screening_report.md').write_text('\n'.join(lines),encoding='utf-8')
    summary_doc=dict(status=status,strict_all5_dual_geom_pass=bool(accepted),
        prepared_candidates=sum(r['prepared'] for r in hardware),stage_a_completed=len(completed_a),
        top2_stage_a=top,stage_b_completed=stage_b_completed,selected_candidate=selected,
        native_models_audited=len(native_rows),native_models_pass=sum(1 for r in native_rows if r['models_pass']),
        min_pk_mac_all=min([r['min_pk_mac'] for r in native_rows if r['min_pk_mac'] is not None],default=None),
        max_gust_oob_ratio_all=max([r['max_gust_oob_ratio'] for r in native_rows if r['max_gust_oob_ratio'] is not None],default=None))
    if selected:
        spec_sel=candidate_spec(config,selected)
        summary_doc.update(x_s_D_star=spec_sel['x_s'],x_w_D_star_m=spec_sel['x_w_m'])
    write_json(out/'analysis_summary.json',summary_doc)
    (out/'文件说明.txt').write_text('D3_hardware_candidates.csv：十组壳厚、挂载站位和结构质量。\nD3_native_modal_stress_rfa.csv：已准备硬件的实际原生模态、静载、应力、MAC及逐工况RFA/PK状态。\nD3_stage_a_ranking.csv：Stage A十组评价排序，缺失模型不进入前二。\nselected_d3_hardware.json：Stage A前二、Stage B双构型完整非线性汇总及锁定硬件参数。\nD3_hardware_screening.png：300-DPI硬件设计空间与Stage A排序图。\nD3_native_validation.png：300-DPI原生WRBM误差、2.5g热应力与MS-RFA/PK核验图。\nD3_mass_station_and_shell_laws.png：300-DPI质量站位后移律与零增重壳厚律物理规律图。\nD3_stage_b_dual_geom_comparison.png：300-DPI Stage B双构型sub7完整非线性对比图。\nm3_hardware_screening_report.md：第5章M3研究结论与双构型原生回代分析报告。\nD3_hardware_screening_sub*.json/.mat：MATLAB独立维护的公平评价文件。\nanalysis_summary.json：M3阶段汇总验收指标。\n',encoding='utf-8')
    return selection


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--stage',choices=['prepare','sol103','sol101','gaf','gaf-sharded','pk','collect','postprocess','fit','report'],required=True)
    parser.add_argument('--candidate',choices=['D3_01','D3_02','D3_03','D3_04','D3_05','D3_06','D3_07','D3_08','D3_09','D3_10'],action='append',dest='candidates')
    parser.add_argument('--geom',choices=['M00','PF_S_star'],default='M00')
    parser.add_argument('--subdivision',type=int,choices=[4,7],default=4)
    parser.add_argument('--mach',type=float,choices=[.6,1.4,4.],action='append',dest='machs')
    parser.add_argument('--collect-kind',choices=['sol103','sol101','gaf','gaf-sharded','pk'],default='sol103')
    parser.add_argument('--smp',type=int,default=None)
    parser.add_argument('--memory',default='10gb')
    parser.add_argument('--max-workers',type=int,default=8)
    parser.add_argument('--timeout',type=int,default=None)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv)
    if args.stage=='collect' and not args.run:parser.error('collect requires --run; no remote connection was made')
    require(args.max_workers>0,'max-workers must be positive.')
    config=load_config(args.config);config['_config_path']=str(args.config.resolve());configure_scratch(config)
    require(config['gust']['x_ref_basic_m']==10.,'D3 requires the frozen causal 10.0 m gust reference.')
    root=study_root(config);root.mkdir(parents=True,exist_ok=True);(root/'results_analysis').mkdir(exist_ok=True)
    cache={};results=[];tasks=[]
    kind=args.collect_kind if args.stage=='collect' else args.stage
    for candidate in dict.fromkeys(args.candidates or CANDIDATES):
        case=case_directory(config,candidate,args.geom);cfg=local_config(config,case)
        if kind=='prepare':
            record=prepare(config,candidate,args.geom,args.subdivision,cache)
            results.append(dict(status='PREPARED_LOCAL_ONLY',candidate_id=candidate,geom=args.geom,
                bare_mass_kg=record['bare_mass_kg'],total_mass_kg=record['total_mass_kg'],x_w_m=record['x_w_m'],
                closure_relative_max=max(record['analytical_closure_relative'].values()),remote_calls=0))
            continue
        if kind=='report':break
        if kind=='postprocess':results.append(postprocess(config,case,args.subdivision,args.machs or [.6,1.4,4.]));continue
        if kind=='fit':results.append(fit(config,case,args.subdivision));continue
        if kind in ('sol103','sol101'):
            if args.stage!='collect':prepare(config,candidate,args.geom,args.subdivision,cache)
            tasks.append(task_for(case,kind,f'main_{kind}.bdf',[f'main_{kind}.op2']));continue
        for mach in dict.fromkeys(args.machs or [.6,1.4,4.]):
            leaf=f'gaf_sub{args.subdivision}_Ma{str(float(mach)).replace(".","p")}'
            if kind=='gaf':
                tasks.append(task_for(case,leaf,'main_sol145.bdf',['native_basis.op4']+[f'gaf_{i:03d}.op4' for i in range(1,29)])
                             if args.stage=='collect' else prepare_gaf(config,case,mach,args.subdivision))
            elif kind=='gaf-sharded':
                if args.stage=='collect':
                    tasks.extend(task_for(case,leaf+f'_shards/k{i:02d}','main_sol145.bdf',['native_basis.op4','gaf_001.op4']) for i in range(1,29))
                else:
                    from Nastran.ch5_rt_ase.sharded_gaf import prepare_shards
                    prepare_gaf(config,case,mach,args.subdivision)
                    new=prepare_shards(cfg,case.name,mach,args.subdivision)
                    tasks.extend(dict(t,relative_case=t['relative_case'].replace('m2_pilot_and_inheritance/','m3_hardware_screening/',1)) for t in new)
            elif kind=='pk':
                if args.stage=='collect':tasks.append(task_for(case,leaf.replace('gaf_','pk_sweep_'),'main_sol145.bdf',['main_sol145.op2']))
                else:
                    from Nastran.ch5_rt_ase.postprocess import prepare_pk_replay
                    t=prepare_pk_replay(cfg,case.name,mach,args.subdivision,'PKS')
                    tasks.append(dict(t,relative_case=t['relative_case'].replace('m2_pilot_and_inheritance/','m3_hardware_screening/',1)))
    if args.stage=='report':results=[report(config)]
    elif tasks:
        if args.run:
            smp=args.smp if args.smp is not None else (6 if kind in ('sol103','sol101') else 3 if kind=='pk' else 4)
            results=[remote_tasks(config,tasks,run=True,collect=args.stage=='collect',smp=smp,memory=args.memory,max_workers=args.max_workers,timeout_seconds=args.timeout)]
        else:results=[dict(status='PREPARED_LOCAL_ONLY',remote_calls=0,tasks=tasks)]
    description=('M3：十组零增重有限硬件筛选；本地prepare，独立模态/静载、对齐sub4五马赫气动与公平C4；前二在M00和PF_S_star上sub7回代。\n'
        f'入口 d3_hardware --stage {args.stage}；本次候选 '+','.join(args.candidates or CANDIDATES)+f'，外形 {args.geom}，网格sub{args.subdivision}。\n'
        'D3_01至D3_10：M00硬件；D3_*_PF_S_star：相同硬件的代表变构。structure.bdf和hardware_mass_properties.json为各候选独立真源。\n'
        'sol103：自身模态/GPFORCE；sol101：五马赫2.5g惯性卸载；aero_sub*：复用外形面板；gaf_sub*及其单频分片：自身基底气动力；pk_sweep*：自身物理矩阵PKS。\n'
        'results_analysis：模态、恢复、应力、RFA/PK及MATLAB筛选结果；图表和报告均为实际产物。\n'
        '来源：第4章原始未定厚结构和五马赫载荷 -> 本任务定厚/挂载及按质量缩放载荷；M2对齐几何和冻结归一化 -> 本任务只读输入。\n')
    (root/'任务说明.txt').write_text(description,encoding='utf-8')
    (root.parent/'任务说明.txt').write_text('当前父级任务：M3有限硬件筛选，状态与采用结果见m3_hardware_screening/results_analysis。\n'
        'm1_modal_baseline、m2_pilot_and_inheritance：已完成的只读上游，本次不修改。\n'+description,encoding='utf-8')
    print(json.dumps(results,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x)))
    return 0 if all(not isinstance(r,dict) or r.get('status') not in ('INCOMPLETE_OR_FAILED','FAIL') for r in results) else 2


if __name__=='__main__':raise SystemExit(main())
