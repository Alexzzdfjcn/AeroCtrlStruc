"""Collect the prepared Round 3 fine meshes and close their native matrix PK."""
import argparse
import json
import time
from pathlib import Path

from Nastran.ch5_rt_ase.config import CONFIG,load_config,require
from Nastran.ch5_rt_ase.pilot_runner import configure_scratch,collect_cases,upload_gaf_cases
from Nastran.ch5_rt_ase.postprocess import native_samples,validate_physical_gaf,prepare_pk_replay
from Nastran.ch5_rt_ase.native_checks import validate_replay,mesh_comparison
from Nastran.ch5_rt_ase.remote_runner import RemoteClient,submit


def native_tasks():
    cases=[('M00_ref_S',s,m) for s in (6,7) for m in (.6,1.4,4.)]
    cases += [('PF_S_star',7,m) for m in (.6,1.4,4.)]
    cases += [('PM_S_star_Ma'+str(m).replace('.','p'),7,m) for m in (.6,1.4,4.)]
    return [dict(relative_case=f'm2_pilot_and_inheritance/{name}/gaf_sub{s}_Ma{str(m).replace(".","p")}',
                 deck='main_sol145.bdf',required=['native_basis.op4']+[f'gaf_{j:03d}.op4' for j in range(1,29)])
            for name,s,m in cases]


def advance(config):
    root=Path(config['m2_output_dir']);tasks=native_tasks();states=collect_cases(config,tasks)
    records=[];pk_tasks=[]
    for task,state in zip(tasks,states):
        relative=task['relative_case'];directory=root/Path(relative).relative_to('m2_pilot_and_inheritance')
        row=dict(case=directory.parent.name,condition=directory.name,gaf=state['status'],pk='PENDING_GAF')
        records.append(row)
        if state['status']!='PASS':continue
        if not (directory/'physical_gaf.npz').is_file():
            native_samples(config,directory.parent.name,directory)
            validate_physical_gaf(directory)
            print('PHYSICAL_READY',relative,flush=True)
        level=int(directory.name.split('_')[1][3:]);mach=float(directory.name.split('Ma')[-1].replace('p','.'))
        leaf=directory.name.replace('gaf_','pk_sweep_',1)
        pk_relative=str(Path(relative).parent/leaf).replace('\\','/')
        client=RemoteClient(config,run=True)
        try:
            try:previous=client.read_json(pk_relative+'/solver_state.json')
            except FileNotFoundError:previous={}
        finally:client.close()
        current=previous.get('started_epoch',0)>=state['started_epoch']
        if previous.get('status') in ('QUEUED','RUNNING'):
            row['pk']=previous['status']
        elif current:
            row['pk']=previous['status']
        else:
            pk=prepare_pk_replay(config,directory.parent.name,mach,level,'PKS')
            upload_gaf_cases(config,[pk]);client=RemoteClient(config,run=True)
            try:
                for path in (directory.parent/leaf).glob('*_replay.op4'):
                    client.upload(path,pk_relative+'/'+path.name)
            finally:client.close()
            submit(config,[pk],batch='round3_'+directory.parent.name+'_'+leaf,run=True,smp=1)
            row['pk']='SUBMITTED';print('PK_SUBMITTED',pk_relative,flush=True)
        pk_tasks.append(dict(relative_case=pk_relative,deck='main_sol145.bdf',required=['main_sol145.op2']))
    for task,state in zip(pk_tasks,collect_cases(config,pk_tasks)):
        if state['status']=='PASS':
            directory=root/Path(task['relative_case']).relative_to('m2_pilot_and_inheritance')
            result=validate_replay(config,directory)
            for row in records:
                if row['case']==directory.parent.name and row['condition']==directory.name.replace('pk_sweep_','gaf_',1):
                    row['pk']=result['status']
    reference=[r for r in records if r['case']=='M00_ref_S']
    mesh=None
    if all(r['gaf']==r['pk']=='PASS' for r in reference):
        values=[mesh_comparison(config,m,(6,7)) for m in (.6,1.4,4.)]
        mesh=dict(pass_gate=all(r['status']=='PASS' for r in values),levels=[6,7],conditions=values)
        mesh['pass']=mesh.pop('pass_gate')
        (root/'results_analysis/round3_mesh_validation.json').write_text(json.dumps(mesh,indent=2)+'\n',encoding='utf-8')
    complete=all(r['gaf']==r['pk']=='PASS' for r in records)
    result=dict(native_complete=complete,records=records,mesh=mesh)
    (root/'results_analysis/round3_native_progress.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--poll-seconds',type=int,default=180)
    args=parser.parse_args(argv)
    require(args.run,'Remote collection and PK submission require --run.')
    require(args.poll_seconds>=60,'Native polling interval must be at least 60 seconds.')
    config=load_config(args.config);configure_scratch(config)
    while True:
        result=advance(config)
        print(json.dumps(result),flush=True)
        if result['native_complete'] or args.once:return 0 if result['native_complete'] else 2
        if any(r['gaf'] in ('FAIL','TIMEOUT') or r['pk'] in ('FAIL','TIMEOUT') for r in result['records']):return 2
        time.sleep(args.poll_seconds)


if __name__=='__main__':
    raise SystemExit(main())
