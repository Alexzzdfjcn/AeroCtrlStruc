"""D4 sparse native ASE DOE and D5 continuous back-substitution on locked D3 hardware."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import os
import shlex
from pathlib import Path,PurePosixPath

import numpy as np
from scipy.io import loadmat, savemat

from .config import CONFIG, ROOT, chapter4_module, load_config, output_path, require
from .pilot_runner import configure_scratch
from . import d3_hardware as d3

TRAIN = (0,7,9,12,13,16,19,20,27,39,40,41,43,47,48,49,54,55,56,58)
HOLDOUT = (3,31,36,60)
MACHS = (.6,1.4,4.,8.,12.)
MASS_MAX = 31665.307232326591


def root_path():
    return output_path(ROOT/'output/MA37B_RT_Ch5_ASE/m4_morph_coopt')


def contained(path):
    path=output_path(path);root=root_path()
    require(path==root or root in path.parents,'D4/D5 writes must remain inside m4_morph_coopt.')
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,value):
    d3.write_json(contained(path),value)


def locked_hardware():
    lock=read_json(ROOT/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening/results_analysis/selected_d3_hardware.json')
    require(lock.get('selected_candidate')=='D3_04','M4 requires the adopted D3_04 hardware.')
    require(np.array_equal(lock.get('x_s_D_star'),[1.0543,.5186,1.0091,1.5]) and lock.get('x_w_D_star_m')==8.457,
            'Locked hardware differs from the adopted D3_04 contract.')
    return lock


def ch4_doe_root(config):
    return Path(config['ch4_root'])/'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d'


def plan(config,group='all'):
    rows=[]
    if group!='d5':
        source=read_json(ch4_doe_root(config)/'ch4_doe100_plan.json')
        require(set(source['train_morph_ids'])==set(TRAIN) and set(source['holdout_morph_ids'])==set(HOLDOUT),'Ch4 DOE split changed.')
        for mid in TRAIN+HOLDOUT:
            matches=[r for r in source['samples'] if r['morph_id']==mid]
            require(bool(matches) and all(r['x_m']==matches[0]['x_m'] for r in matches),'Inconsistent morph coordinates.')
            row=matches[0]
            rows.append(dict(shape_name=row['morph_case'],morph_id=mid,x_m=row['x_m'],
                split='train' if mid in TRAIN else 'holdout',machs=list(MACHS),source_sample=row['sample_id']))
    if group=='d5':
        rows=read_json(root_path()/'results_analysis/d5_backsub_plan.json')['shapes']
    for row in rows:
        name=row['shape_name']
        require(bool(re.fullmatch(r'M00_ref|M\d{2}|PF_D_star|PM_D_star_Ma(?:0p6|1p4|4p0|8p0|12p0)|BND_[A-Za-z0-9_]+',name)),'Invalid shape name.')
        x=np.asarray(row['x_m']);require(x.shape==(3,) and np.all(np.isfinite(x)) and np.all(x>=[-40,-15,0]) and np.all(x<=[40,15,2500]),'Invalid morph box coordinates.')
        require(bool(row.get('machs')) and set(row['machs'])<=set(MACHS),'Invalid shape Mach scope.')
    return [r for r in rows if group in ('all','d5') or r['split']==group]


def case_path(name):
    require(Path(name).name==name and name not in ('.','..'),'Invalid shape directory.')
    return contained(root_path()/name)


def shape_machs(row,requested=None):
    return [m for m in (requested if requested is not None else row['machs']) if m in row['machs']]


def own_config(config,case):
    return dict(config,source_case=str(case),m2_output_dir=str(root_path()),output_dir=str(case/'results_analysis'))


def mass_gate(mass):
    require(np.isfinite(mass) and mass<=MASS_MAX,'Zero-mass-gain hardware limit exceeded.')


def mount_structure(config,row,raw):
    from Nastran.pynastran_adapter import read_bdf_no_xref
    lock=locked_hardware();case=case_path(row['shape_name']);case.mkdir(parents=True,exist_ok=True)
    module=chapter4_module(config,'ch4_structure');cc=chapter4_module(config,'ch4_config')
    base=read_bdf_no_xref(raw);d3.check_raw_structure(base,cc.SIZING_GROUPS)
    result=module.prepare_sized_mounted_structure(raw,lock['x_s_D_star'],lock['x_w_D_star_m'],case/'structure.bdf',
        base_model=base,mass_ns_kg=config['hardware']['nonstructural_mass_kg'])
    truth=result['mass_properties'];mass_gate(truth['bare_mass_kg'])
    written=read_bdf_no_xref(case/'structure.bdf',punch=True)
    actual=module.combine_mass_properties_from_groups(module.compute_5group_mass_properties(written),[1.]*4,0.,mass_ns_kg=0.,groups_are_raw_bdf=False)
    record=dict(**truth,candidate_id=lock['selected_candidate'],geom=row['shape_name'],x_s=lock['x_s_D_star'],
        x_w_m=lock['x_w_D_star_m'],mount_info=result['mount'],monitors=result['monitors'],uses_nsm=result['uses_nsm_19103'],
        analytical_closure_relative=d3.mass_consistency(truth,actual),source_raw_bdf=str(raw))
    write_json(case/'hardware_mass_properties.json',record);write_json(case/'shape_metadata.json',row)
    return record


def aligned_mesh(config,case,subdivision):
    from .aero_gaf import build_aligned_geometry
    require((case/'aero_sub3/aero.bdf').is_file(),'Own sub3 geometry required.')
    build_aligned_geometry(own_config(config,case),case.name,subdivision)


def prepare(config,row,subdivision=4,reuse_m00=False):
    from Nastran.pynastran_adapter import read_bdf_no_xref,render_bulk_data_lines
    case=case_path(row['shape_name']);case.mkdir(parents=True,exist_ok=True)
    if (case/'shape_metadata.json').is_file():
        old=read_json(case/'shape_metadata.json');truth=read_json(case/'hardware_mass_properties.json');lock=locked_hardware()
        require(old['x_m']==row['x_m'] and truth['x_s']==lock['x_s_D_star'] and truth['x_w_m']==lock['x_w_D_star_m'],'Existing M4 shape/hardware identity differs.')
        require((case/'sol103/main_sol103.bdf').is_file() and (case/'sol101/main_sol101.bdf').is_file(),'Incomplete structural preparation.')
        if not (reuse_m00 and row['shape_name']=='M00_ref'):
            if not (case/f'aero_sub{subdivision}/aero.bdf').is_file():aligned_mesh(config,case,subdivision)
            return truth
    if row['shape_name']=='M00_ref' and reuse_m00:
        lock=locked_hardware();src=ROOT/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening'/lock['selected_candidate']
        truth=read_json(src/'hardware_mass_properties.json')
        require(truth['x_s']==lock['x_s_D_star'] and truth['x_w_m']==lock['x_w_D_star_m'],'M00 reuse hardware mismatch.')
        mass_gate(truth['bare_mass_kg'])
        for name in ('structure.bdf','sol103','sol101','aero_sub3',f'aero_sub{subdivision}','results_analysis'):
            source=src/name;target=case/name
            if not source.exists():continue
            if source.is_dir():shutil.copytree(source,contained(target),dirs_exist_ok=True,ignore=shutil.ignore_patterns('hardware_rigid_reference.json'))
            else:shutil.copy2(source,contained(target))
        reused=[]
        for pattern,validation in ((f'gaf_sub{subdivision}_Ma*','rfa_final_validation.json'),
                                   (f'pk_sweep_sub{subdivision}_Ma*','native_PK_validation.json'),
                                   ('piston_Ma*','piston_PK_validation.json')):
            for source in sorted(src.glob(pattern)):
                gate=source/validation
                if not gate.is_file() or read_json(gate).get('status')!='PASS':continue
                state=source/'solver_state.json'
                if state.is_file() and read_json(state).get('status')!='PASS':continue
                shutil.copytree(source,contained(case/source.name),dirs_exist_ok=True);reused.append(source.name)
        # Native model outputs may be reused; controller caches retain their source identity.
        truth=dict(truth,geom=case.name,reused_native_source=str(src),reused_native_folders=reused)
        write_json(case/'hardware_mass_properties.json',truth);write_json(case/'shape_metadata.json',row)
        if not (case/f'aero_sub{subdivision}/aero.bdf').is_file():aligned_mesh(config,case,subdivision)
        return truth
    module=chapter4_module(config,'ch4_structure');_,_,raw=module.resolve_morph_pool_paths(row['morph_id'])
    truth=mount_structure(config,row,raw)
    upstream=ch4_doe_root(config);src=upstream/'shapes'/row['shape_name']
    meta=read_json(src/'shape_stage0_meta.json')['sample_meta'][row['source_sample']]
    loads=read_bdf_no_xref(upstream/'samples'/row['source_sample']/'sol101_2p5g/sol101_loads.bdf',punch=True)
    ratio=truth['total_mass_kg']/meta['mass_properties']['total_mass_kg']
    for cards in loads.loads.values():
        for card in cards:
            require(card.type=='FORCE','Only source aerodynamic FORCE magnitudes may be scaled.');card.mag*=ratio
    d3.structural_decks(case,truth['uses_nsm'],''.join(render_bulk_data_lines(loads,size=16,is_double=True)))
    shutil.copytree(src/'aero_sub3',contained(case/'aero_sub3'),dirs_exist_ok=True)
    aligned_mesh(config,case,subdivision)
    truth.update(load_mass_scale=ratio,load_source=str(upstream/'samples'/row['source_sample']/'sol101_2p5g/sol101_loads.bdf'))
    write_json(case/'hardware_mass_properties.json',truth)
    return truth


def rigid_reference(config,case,require_modal=True):
    contained(case/'results_analysis').mkdir(parents=True,exist_ok=True)
    scratch=configure_scratch(config);quote=lambda p:str(p).replace("'","''")
    code=(f"addpath('{quote(ROOT/'matlab/ch5_rt_ase')}'); ch5_rt_d4_reference('{quote(config.get('_config_path',CONFIG))}',"
          f"'{case.name}',RequireModal={'true' if require_modal else 'false'});")
    env=dict(os.environ,MATLAB_PREFDIR=str(scratch/'matlab_m4_pref'))
    with (case/'results_analysis/hardware_reference_matlab.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([shutil.which('matlab') or 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe','-batch',code],
            cwd=scratch,env=env,stdout=log,stderr=subprocess.STDOUT,check=False)
    require(result.returncode==0,'Local D4 rigid trim failed; inspect hardware_reference_matlab.log.')
    return read_json(case/'results_analysis/hardware_rigid_reference.json')


def prepare_d5(config,row,subdivision=7,run=False):
    from Nastran.pynastran_adapter import read_bdf_no_xref,new_bulk_model,render_bulk_data_lines
    from Nastran.reference_material_mass import reference_element_masses
    case=case_path(row['shape_name']);case.mkdir(parents=True,exist_ok=True);(case/'results_analysis').mkdir(exist_ok=True)
    module=chapter4_module(config,'ch4_structure');aero=chapter4_module(config,'ch4_aero_static')
    cc=chapter4_module(config,'ch4_config');base=read_bdf_no_xref(cc.BASE_KNEE_BDF)
    geom=module.generate_continuous_morph_geometry_and_structure(case.name,row['x_m'],contained(case/'sculptor_geom'),
        ref_model=base,ref_masses=reference_element_masses(base),allow_run=run)
    truth=mount_structure(config,row,geom['structure_bdf'])
    # All five static load subcases are required even for a single-Mach PM verification.
    refs=rigid_reference(config,case,False)
    r=refs[0]
    aero.build_aero_model_for_case(geom['surface_msh'],case/'structure.bdf',contained(case/'aero_sub3'),
        sref=r['sref_m2'],cref=r['cref_m'],bref=r['bref_m'],cg_m=truth['cg_total_basic_m'],subdivision=3)
    model=read_bdf_no_xref(case/'structure.bdf',punch=True);cache=dict(np.load(case/'aero_sub3/aero_geometry_cache.npz'))
    loads=new_bulk_model();loads.add_param('INREL',[-2]);loads.add_param('COUPMASS',[1]);loads.add_param('POST',[-1])
    for i,c in enumerate(config['conditions'],1):
        ref=next(r for r in refs if r['mach']==c['mach'])
        forces=aero.build_maneuver_nodal_forces(model,cache,mach=c['mach'],q_pa=c['q_nom_Pa'],n_z_trim=c['n_z'],
            total_mass_kg=truth['total_mass_kg'],alpha_trim_rad=np.deg2rad(ref['trim_alpha_deg']),
            de_trim_rad=np.deg2rad(ref['trim_deg'][0]),cl_caero_flex_per_rad=ref['CL_alpha'],
            cl_de_caero_flex_per_rad=ref['CL_de'],sref=ref['sref_m2'])
        for nid,force in forces.items():loads.add_force(100+i,nid,1.,np.asarray(force).tolist())
    d3.structural_decks(case,truth['uses_nsm'],''.join(render_bulk_data_lines(loads,size=16,is_double=True)))
    aligned_mesh(config,case,subdivision)
    return truth


def modal_process(config,case):
    from .modal_basis import run,track_by_grid
    truth=read_json(case/'hardware_mass_properties.json');out=case/'results_analysis';out.mkdir(exist_ok=True)
    adapter=out/'modal_mass_reference.json'
    write_json(adapter,dict(strategies=dict(D4=dict(per_mach=[dict(native_mass_kg=truth['total_mass_kg'],
        native_cg_basic_m=truth['cg_total_basic_m'],native_I_frd_kg_m2=truth['I_total_frd_kg_m2'])]))))
    summary=run(dict(own_config(config,case),handoff=str(adapter),handoff_strategy='D4',handoff_condition_index=0))
    require(summary['basis_status']=='PASS' and summary['wrbm']['status']=='PASS','Own native modal/WRBM basis failed.')
    packet={k:v for k,v in loadmat(out/'modal_basis.mat').items() if not k.startswith('__')}
    packet.update(total_mass_kg=truth['total_mass_kg'],I_frd_kg_m2=np.asarray(truth['I_total_frd_kg_m2']))
    savemat(out/'modal_basis.mat',packet,do_compression=True)
    baseline=root_path()/'M00_ref/results_analysis/modal_basis.mat'
    if not baseline.is_file():baseline=ROOT/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening/D3_04/results_analysis/modal_basis.mat'
    base=loadmat(baseline)
    tracking=track_by_grid(base['node_ids'].ravel(),base['eigenvectors'][:,:3,:],packet['node_ids'].ravel(),
        packet['eigenvectors'][:,:3,:],base['frequency_Hz'].ravel(),packet['frequency_Hz'].ravel())
    write_json(out/'modal_mac_vs_D3_04.json',dict(reference=str(baseline),**tracking))
    return summary


def postprocess(config,row,subdivision,machs):
    from .postprocess import native_samples,validate_physical_gaf
    from .sharded_gaf import assemble_shards
    case=case_path(row['shape_name']);cfg=own_config(config,case)
    modal_process(config,case);statics=d3.static_checks(config,case);rigid_reference(config,case)
    rows=[]
    for mach in machs:
        if mach>4:rows.append(d3.piston_samples(cfg,case,mach));continue
        directory=case/f'gaf_sub{subdivision}_Ma{mach_tag(mach)}'
        if (case/(directory.name+'_shards')).is_dir():
            result=assemble_shards(cfg,case.name,mach,subdivision)
            result['relative_case']=result['relative_case'].replace('m2_pilot_and_inheritance/','m4_morph_coopt/',1)
            write_json(directory/'solver_state.json',{k:v for k,v in result.items() if k!='validation'})
            write_json(directory/'sharded_assembly_audit.json',result);rows.append(result)
        elif (directory/'solver_state.json').is_file() and read_json(directory/'solver_state.json')['status']=='PASS':
            native_samples(cfg,case.name,directory);rows.append(validate_physical_gaf(directory))
    result=dict(shape=case.name,static_status=statics['status'],processed_machs=machs,conditions=rows)
    write_json(case/'results_analysis/m4_postprocess.json',result);return result


def mach_tag(mach):
    return str(float(mach)).replace('.','p')


def fit(config,row,subdivision,machs):
    from .m2_fit import RFACacheError,fit_case,finalize_case
    from .native_checks import validate_replay,rfa_native_pk,piston_pk_check
    case=case_path(row['shape_name']);cfg=own_config(config,case);results=[]
    for mach in machs:
        directory=case/((f'gaf_sub{subdivision}_Ma' if mach<=4 else 'piston_Ma')+mach_tag(mach))
        item=dict(mach=mach,status='MISSING_GAF');results.append(item)
        if not (directory/'physical_gaf.npz').is_file():continue
        try:
            hold=fit_case(directory,True,cfg);item['status']='HOLDOUT_FAIL'
            if hold.get('status')!='HOLDOUT_PASS_PENDING_FINAL_BLIND' or hold['holdout_score']>1:continue
            final=finalize_case(cfg,directory);item.update(final_blind=final,status='FINAL_BLIND_FAIL')
            if final['status']!='PASS':continue
            if mach<=4:
                replay=case/f'pk_sweep_sub{subdivision}_Ma{mach_tag(mach)}'
                if not (replay/'main_sol145.f06').is_file():item['status']='PENDING_NATIVE_PK';continue
                validate_replay(cfg,replay);pk=rfa_native_pk(cfg,directory,subdivision)
            else:pk=piston_pk_check(cfg,directory)
            item.update(status=pk['status'],PK_validation=pk)
        except RFACacheError as err:
            item.update(status=err.cache_status,reason=err.reason)
    summary=dict(status='PASS' if results and all(r['status']=='PASS' for r in results) else 'INCOMPLETE_OR_FAILED',conditions=results)
    write_json(case/f'results_analysis/m4_rfa_pk_summary_sub{subdivision}.json',summary);return summary


def batch_name(task):
    parts=PurePosixPath(task['relative_case']).parts
    return 'm4_'+'_'.join(parts[1:])


def task_batches(tasks):
    ordinary=[t for t in tasks if '_shards/k' not in t['relative_case']]
    batches=[]
    if ordinary:
        first=PurePosixPath(ordinary[0]['relative_case']);leaf=first.name
        kind=leaf if leaf in ('sol103','sol101') else 'pk' if leaf.startswith('pk_sweep_') else 'gaf'
        batches.append((f'm4_{kind}_{first.parts[1]}_n{len(ordinary)}',ordinary))
    parents=sorted({PurePosixPath(t['relative_case']).parent for t in tasks if '_shards/k' in t['relative_case']})
    for parent in parents:
        batches.append((batch_name(dict(relative_case=parent.as_posix())),
            [t for t in tasks if '_shards/k' in t['relative_case'] and PurePosixPath(t['relative_case']).parent==parent]))
    return batches


def remote_tasks(config,tasks,run=False,collect=False,smp=4,memory='10gb',max_workers=8,timeout=None):
    require(run,'Remote access requires explicit --run.')
    from .remote_runner import RemoteClient,resource_plan
    from .pilot_runner import require_inactive
    root=root_path();cfg=dict(config,m2_output_dir=str(root),remote=dict(config['remote'],memory_per_job=memory,max_workers=max_workers))
    if timeout is not None:cfg['remote']['timeout_seconds']=timeout
    for task in tasks:
        rel=PurePosixPath(task['relative_case'])
        require(rel.parts[0]=='m4_morph_coopt' and '..' not in rel.parts and '\\' not in task['relative_case'],'Remote task escaped M4.')
        contained(root.parent.joinpath(*rel.parts))
    client=RemoteClient(cfg,run=True);results=[];seen=set()
    def upload(path):
        path=contained(path)
        if path in seen:return
        seen.add(path);client.upload(path,'m4_morph_coopt/'+path.relative_to(root).as_posix())
        if path.suffix=='.bdf':
            for name in re.findall(r"INCLUDE\s+'([^']+)'",path.read_text(encoding='ascii'),re.I):upload(path.parent/name)
    try:
        for task in tasks:
            rel=task['relative_case'];directory=contained(root.parent.joinpath(*PurePosixPath(rel).parts))
            if collect:
                try:state=client.read_json(rel+'/solver_state.json')
                except FileNotFoundError:state=dict(status='NOT_STARTED')
                if state['status'] in ('PASS','FAIL','TIMEOUT'):
                    previous=read_json(directory/'solver_state.json') if (directory/'solver_state.json').is_file() else {}
                    changed=previous.get('started_epoch')!=state.get('started_epoch')
                    stem=Path(task['deck']).stem
                    for name in [stem+s for s in ('.f06','.f04','.log','.op2')]+['solver_state.json','launcher.log']+task['required']:
                        try:client.download(rel+'/'+name,contained(directory/name))
                        except FileNotFoundError:continue
                    if changed:invalidate_derived(directory)
                results.append(state)
            else:
                require_inactive(client,rel);upload(directory/task['deck'])
                for path in directory.glob('*_replay.op4'):upload(path)
        if collect:return results
        if tasks:
            from . import remote_worker
            worker='m4_morph_coopt/remote_worker.py';client.upload(Path(remote_worker.__file__),worker)
        for name,group in task_batches(tasks):
            resources=resource_plan(cfg,len(group),smp)
            manifest=dict(tasks=group,settings=dict(workers=resources['workers'],smp=smp,memory=memory,
                nastran_bin=cfg['remote']['nastran_bin'],max_parallel_tokens=cfg['remote'].get('max_parallel_tokens',32),timeout_seconds=cfg['remote']['timeout_seconds']))
            local=root/'results_analysis'/(name+'_manifest.json');write_json(local,manifest)
            remote='m4_morph_coopt/batches/'+name+'.json';client.upload(local,remote)
            command=('nohup '+shlex.quote(cfg['remote'].get('python_bin','/opt/anaconda3/bin/python'))+' -B '+shlex.quote(client.remote_path(worker))+
                ' --manifest '+shlex.quote(client.remote_path(remote))+' > '+shlex.quote(client.remote_path(remote+'.log'))+' 2>&1 < /dev/null & echo $!')
            results.append(dict(status='SUBMITTED',pid=int(client.command(command).strip()),manifest=remote,resources=resources))
    finally:client.close()
    return results


def invalidate_derived(directory):
    """Invalidate only M4 derivatives when a new native attempt is collected."""
    directory=contained(directory);folders=[directory]
    if directory.parent.name.endswith('_shards'):folders.append(directory.parent.parent/directory.parent.name[:-7])
    if directory.name in ('sol103','sol101'):
        case=directory.parent;analysis=case/'results_analysis'
        names=['native_modal_stress.mat','native_static_checks.json']
        if directory.name=='sol103':
            names+=['modal_baseline_summary.json','modal_basis.mat','hardware_rigid_reference.json']
            folders+=list(case.glob('gaf_sub*_Ma*'))+list(case.glob('piston_Ma*'))
        for name in names:contained(analysis/name).unlink(missing_ok=True)
    for folder in folders:
        for pattern in ('native_projection.npz','physical_gaf.npz','gust_training_kernel.npz','ms_holdout*.npz','rfa_*validation.json',
                        'RFA_native_PK_validation.json','native_PK_validation.json','native_PK_roots.npz','piston_PK_validation.json','validated*.mat'):
            for path in folder.glob(pattern):contained(path).unlink()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--stage',required=True,choices=['prepare','prepare-d5','sol103','sol101','gaf','gaf-sharded','pk','collect','postprocess','fit'])
    parser.add_argument('--shape',action='append',dest='shapes')
    parser.add_argument('--group',choices=['all','train','holdout','d5'],default='all')
    parser.add_argument('--subdivision',type=int,choices=[4,7],default=4)
    parser.add_argument('--mach',type=float,choices=[.6,1.4,4.],action='append',dest='machs')
    parser.add_argument('--collect-kind',choices=['sol103','sol101','gaf','gaf-sharded','pk'],default='sol103')
    parser.add_argument('--smp',type=int,default=None)
    parser.add_argument('--memory',default='10gb')
    parser.add_argument('--max-workers',type=int,default=8)
    parser.add_argument('--timeout',type=int,default=None)
    parser.add_argument('--reuse-m00',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv)
    if args.stage=='collect' and not args.run:parser.error('collect requires --run')
    config=load_config(args.config);config['_config_path']=str(args.config.resolve());configure_scratch(config);locked_hardware()
    require(args.max_workers>0 and (args.timeout is None or args.timeout>0),'Invalid resource limits.')
    rows=plan(config,'d5' if args.stage=='prepare-d5' else args.group)
    if args.shapes:
        require(set(args.shapes)<={r['shape_name'] for r in rows},'Unknown shape in selected group.')
        rows=[r for r in rows if r['shape_name'] in args.shapes]
    root=root_path();root.mkdir(parents=True,exist_ok=True);tasks=[];results=[]
    for row in rows:
        case=case_path(row['shape_name']);cfg=own_config(config,case);machs=shape_machs(row,args.machs)
        kind=args.collect_kind if args.stage=='collect' else args.stage
        if kind=='prepare':results.append(prepare(config,row,args.subdivision,args.reuse_m00));continue
        if kind=='prepare-d5':results.append(prepare_d5(config,row,args.subdivision,args.run));continue
        if kind=='postprocess':results.append(postprocess(config,row,args.subdivision,machs));continue
        if kind=='fit':results.append(fit(config,row,args.subdivision,machs));continue
        if kind in ('sol103','sol101'):
            tasks.append(dict(relative_case=f'm4_morph_coopt/{case.name}/{kind}',deck=f'main_{kind}.bdf',required=[f'main_{kind}.op2']));continue
        for mach in [m for m in machs if m<=4]:
            leaf=f'gaf_sub{args.subdivision}_Ma{mach_tag(mach)}'
            if kind=='gaf':
                task=(dict(relative_case=f'm3_hardware_screening/{case.name}/{leaf}',deck='main_sol145.bdf',required=['native_basis.op4']+[f'gaf_{i:03d}.op4' for i in range(1,29)])
                      if args.stage=='collect' else d3.prepare_gaf(config,case,mach,args.subdivision))
                tasks.append(task)
            elif kind=='gaf-sharded':
                from .sharded_gaf import prepare_shards
                if args.stage=='collect':tasks.extend(dict(relative_case=f'm4_morph_coopt/{case.name}/{leaf}_shards/k{i:02d}',deck='main_sol145.bdf',required=['native_basis.op4','gaf_001.op4']) for i in range(1,29))
                else:
                    d3.prepare_gaf(config,case,mach,args.subdivision);tasks.extend(prepare_shards(cfg,case.name,mach,args.subdivision))
            elif kind=='pk':
                from .postprocess import prepare_pk_replay
                tasks.append(dict(relative_case=f'm4_morph_coopt/{case.name}/{leaf.replace("gaf_","pk_sweep_")}',deck='main_sol145.bdf',required=['main_sol145.op2'])
                    if args.stage=='collect' else prepare_pk_replay(cfg,case.name,mach,args.subdivision,'PKS'))
    for task in tasks:task['relative_case']=re.sub(r'^(?:m2_pilot_and_inheritance|m3_hardware_screening)/','m4_morph_coopt/',task['relative_case'])
    if tasks:
        results=remote_tasks(config,tasks,run=True,collect=args.stage=='collect',smp=args.smp or (6 if kind in ('sol103','sol101') else 3 if kind=='pk' else 4),memory=args.memory,max_workers=args.max_workers,timeout=args.timeout) if args.run else [dict(status='PREPARED_LOCAL_ONLY',tasks=tasks)]
    write_json(root/'results_analysis/m4_last_stage.json',dict(stage=args.stage,shapes=[r['shape_name'] for r in rows],results=results))
    (root/'任务说明.txt').write_text('M4 D4–D6：D3_04共享硬件；24构型20训练/4盲检，D5连续形状另按计划登记。\n来源Ch4原始结构、DOE载荷与面板；M3锁定文件只读。每个形状目录独立保存结构、SOL103/SOL101、气动、PK、模态恢复及评价。\nresults_analysis：D4代理、可用域、协同优化、D5计划及D6报告。\n本次入口 '+args.stage+'；本次形状 '+','.join(r['shape_name'] for r in rows)+'。\n',encoding='utf-8')
    print(json.dumps(dict(stage=args.stage,shape_count=len(rows),task_count=len(tasks),remote_requested=args.run),ensure_ascii=False))
    return 2 if any(isinstance(r,dict) and r.get('status') in ('FAIL','INCOMPLETE_OR_FAILED') for r in results) else 0


if __name__=='__main__':raise SystemExit(main())
