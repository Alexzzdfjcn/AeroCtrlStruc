"""Explicitly staged remote native pilot and inherited-strategy evaluation."""
import argparse
import json
import shutil
import os
import tempfile
import re
from pathlib import Path

from Nastran.ch5_rt_ase.config import CONFIG, hardware_mass, load_config, output_path, require
from Nastran.ch5_rt_ase.remote_runner import resource_plan, RemoteClient, submit

CASES = ('M00_ref_S','PF_S_star','PM_S_star_Ma0p6','PM_S_star_Ma1p4','PM_S_star_Ma4p0',
         'PM_S_star_Ma8p0','PM_S_star_Ma12p0')


def mass_case_control(source):
    """Inherit the native NSM selection; frozen morph decks carry density via NSM."""
    text = (Path(source)/'sol103/main_sol103.bdf').read_text(encoding='ascii')
    matches = re.findall(r'^\s*NSM\s*=\s*(\d+)\s*$',text.split('BEGIN BULK')[0],re.M)
    require(len(matches)<=1,'Ambiguous native NSM selection.')
    return f'NSM = {matches[0]}\n' if matches else ''


def require_inactive(client,relative):
    try:
        state=client.read_json(relative+'/solver_state.json')
    except FileNotFoundError:
        state={}
    require(state.get('status') not in ('QUEUED','RUNNING'),'Cannot replace inputs of an active case: '+relative)


def configure_scratch(config):
    scratch = Path(config['local_scratch'])/'tmp'
    scratch.mkdir(parents=True,exist_ok=True)
    for key in ('TEMP','TMP','TMPDIR'):
        os.environ[key] = str(scratch)
    os.environ['MPLCONFIGDIR'] = str(scratch/'matplotlib')
    os.environ['XDG_CACHE_HOME'] = str(scratch/'cache')
    tempfile.tempdir = str(scratch)
    return scratch


def prepare_modal_cases(config, cases=CASES):
    source = Path(config['source_case']).parent
    root = output_path(config['m2_output_dir'])
    tasks = []
    for name in cases:
        require(name in CASES,'Unknown handoff case.')
        target = root/name
        directory = target/'sol103'
        directory.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/name/'structure.bdf',target/'structure.bdf')
        shutil.copy2(source/name/'sol103/sol103_params.bdf',directory/'sol103_params.bdf')
        deck = ('SOL 103\nCEND\nTITLE = CH5 RT NATIVE MODAL SECTION RECOVERY\n'
                'ECHO = NONE\nRESVEC = NO\n'+mass_case_control(source/name)+'SUBCASE 1\n METHOD = 1\n'
                ' DISPLACEMENT(PLOT) = ALL\n GPFORCE(PLOT) = ALL\n'
                ' FORCE(PLOT) = ALL\n STRESS(PLOT) = ALL\nBEGIN BULK\n'
                "INCLUDE '../structure.bdf'\nINCLUDE 'sol103_params.bdf'\nENDDATA\n")
        (directory/'main_sol103.bdf').write_text(deck,encoding='ascii')
        tasks.append(dict(relative_case=f'm2_pilot_and_inheritance/{name}/sol103',deck='main_sol103.bdf',
                          required=['main_sol103.op2']))
    return tasks


def upload_modal_cases(config, tasks):
    root = Path(config['m2_output_dir'])
    client = RemoteClient(config,run=True)
    try:
        for task in tasks:
            require_inactive(client,task['relative_case'])
            name = task['relative_case'].split('/')[-2]
            for relative in ('structure.bdf','sol103/main_sol103.bdf','sol103/sol103_params.bdf'):
                client.upload(root/name/relative,f'm2_pilot_and_inheritance/{name}/{relative}')
    finally:
        client.close()


def collect_cases(config, tasks):
    root = Path(config['m2_output_dir'])
    records = []
    client = RemoteClient(config,run=True)
    try:
        for task in tasks:
            relative = task['relative_case']
            local = root/Path(relative).relative_to('m2_pilot_and_inheritance')
            try:
                state = client.read_json(relative+'/solver_state.json')
            except FileNotFoundError:
                state = dict(status='NOT_STARTED',relative_case=relative)
            if state['status'] in ('PASS','FAIL','TIMEOUT'):
                stem = Path(task['deck']).stem
                previous = local/'solver_state.json'
                old = json.loads(previous.read_text()) if previous.is_file() else {}
                new_attempt = old.get('started_epoch') != state.get('started_epoch')
                for filename in (stem+'.f06',stem+'.log',stem+'.f04',stem+'.op2','launcher.log','solver_state.json'):
                    try:
                        remote_file = relative+'/'+filename
                        size = client.sftp.stat(client.remote_path(remote_file)).st_size
                        path = local/filename
                        if new_attempt or not path.is_file() or path.stat().st_size != size:
                            client.download(remote_file,path)
                    except FileNotFoundError:
                        continue
                standard = {stem+'.f06',stem+'.log',stem+'.f04',stem+'.op2','launcher.log','solver_state.json'}
                for name in (n for n in task.get('required',[]) if n not in standard):
                    path = local/name
                    remote_file = relative+'/'+name
                    try:
                        size = client.sftp.stat(client.remote_path(remote_file)).st_size
                        if new_attempt or not path.is_file() or path.stat().st_size != size:
                            client.download(remote_file,path)
                    except FileNotFoundError:
                        continue
                if new_attempt:
                    for pattern in ('native_projection.npz','physical_gaf.npz','ms_holdout*.npz',
                                    'rfa_*validation.json','RFA_native_PK_validation.json','validated*.mat',
                                    'gust_training_kernel.npz','native_PK_validation.json','native_PK_roots.npz'):
                        for derived in local.glob(pattern):
                            derived.unlink()
            records.append(state)
    finally:
        client.close()
    analysis = root/'results_analysis'
    analysis.mkdir(parents=True,exist_ok=True)
    (analysis/'native_collection_status.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    return records


def prepare_static_cases(config,cases=CASES):
    source = Path(config['source_case']).parent
    root = output_path(config['m2_output_dir'])
    tasks = []
    for name in cases:
        directory = root/name/'static_wrbm_check'
        directory.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source/name/'sol101_2p5g/sol101_loads.bdf',directory/'sol101_loads.bdf')
        text = ('SOL 101\nCEND\nTITLE = CH5 NATIVE STATIC WRBM SCALE CHECK\nECHO = NONE\n'
                +mass_case_control(source/name)+'SUBCASE 1\n LOAD = 101\n'
                ' DISPLACEMENT(PLOT) = ALL\n GPFORCE(PLOT) = ALL\nBEGIN BULK\n'
                "INCLUDE '../structure.bdf'\nINCLUDE 'sol101_loads.bdf'\nENDDATA\n")
        (directory/'main_sol101.bdf').write_text(text,encoding='ascii')
        tasks.append(dict(relative_case=f'm2_pilot_and_inheritance/{name}/static_wrbm_check',
                          deck='main_sol101.bdf',required=['main_sol101.op2']))
    return tasks


def prepare_gaf_case(config, name, mach, subdivision=3, *, smoke=False):
    import numpy as np
    from Nastran.pynastran_adapter import read_bdf_no_xref
    from Nastran.ch5_rt_ase.aero_gaf import prepare_deck_bundle,frequency_plan
    source = Path(config['source_case']).parent/name
    root = output_path(config['m2_output_dir'])
    geometry_source = root/name if (root/name/f'aero_sub{subdivision}/aero.bdf').is_file() else source
    local_config = dict(config,source_case=str(geometry_source))
    aero = geometry_source/f'aero_sub{subdivision}/aero.bdf'
    model = read_bdf_no_xref(aero,punch=True)
    cref = float(model.aeros.cref)
    baseline = json.loads((Path(config['output_dir'])/'modal_baseline_summary.json').read_text(encoding='utf-8'))
    max_frequency = max(baseline['frequency_by_mach_Hz'][str(float(mach))])
    condition = next(c for c in config['conditions'] if c['mach']==mach)
    kmax = 1.5*np.pi*max_frequency*cref/condition['speed_m_s']
    min_frequency = min(baseline['frequency_by_mach_Hz'][str(float(mach))])
    kmin = .2*np.pi*min_frequency*cref/condition['speed_m_s']
    k,roles = frequency_plan(max(.001,kmin),max(.2,kmax))
    k[3:] = np.linspace(k[3],k[-1],25)
    if smoke:
        k,roles = np.array([1e-6]),np.array(['smoke'])
    label = f'aligned_smoke_sub{subdivision}_Ma{str(mach).replace(".","p")}' if smoke else f'gaf_sub{subdivision}_Ma{str(mach).replace(".","p")}'
    directory = root/name/label
    directory.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source/'structure.bdf',directory.parent/'structure.bdf')
    shutil.copy2(aero,directory/'aero.bdf')
    bundle = prepare_deck_bundle(local_config,mach,k,cref,subdivision)
    for filename,text in bundle['files'].items():
        (directory/filename).write_text(text,encoding='ascii')
    (directory/'frequency_plan.json').write_text(json.dumps(dict(k=k.tolist(),roles=roles.tolist(),mach=mach,
         subdivision=subdivision,cref_m=cref),indent=2)+'\n',encoding='utf-8')
    task = dict(relative_case=f'm2_pilot_and_inheritance/{name}/{label}',deck='main_sol145.bdf',
                required=['native_basis.op4']+[f'gaf_{i+1:03d}.op4' for i in range(len(k))])
    return task


def upload_gaf_cases(config,tasks):
    root = Path(config['m2_output_dir'])
    client = RemoteClient(config,run=True)
    try:
        for task in tasks:
            relative = task['relative_case']
            require_inactive(client,relative)
            local = root/Path(relative).relative_to('m2_pilot_and_inheritance')
            if "INCLUDE '../structure.bdf'" in (local/task['deck']).read_text(encoding='ascii'):
                client.upload(local.parent/'structure.bdf',posix_parent(relative)+'/structure.bdf')
            for path in local.glob('*.bdf'):
                client.upload(path,relative+'/'+path.name)
    finally:
        client.close()


def posix_parent(path):
    return path.rsplit('/',1)[0]


def prepare_reference_geometry(config,subdivision=4,name='M00_ref_S'):
    from Nastran.ch5_rt_ase.aero_gaf import build_aligned_geometry
    return build_aligned_geometry(config,name,subdivision)


def readiness(config):
    source = Path(config['source_case'])
    needed = ['structure.bdf', 'sol103/main_sol103.op2', 'sol103/main_sol103.f06',
              'aero_sub3/aero.bdf', 'aero_sub3/aero_geometry_cache.npz']
    missing = [n for n in needed if not (source / n).is_file()]
    summary_path = Path(config['output_dir']) / 'modal_baseline_summary.json'
    m2_summary=Path(config['m2_output_dir'])/'M00_ref_S/results_analysis/modal_baseline_summary.json'
    if m2_summary.is_file():
        summary_path=m2_summary
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
    masses = {k: hardware_mass(config, v) for k, v in config['hardware']['structures'].items()}
    blockers = []
    if missing:
        blockers.append('MISSING_SOURCE_FILES')
    if summary.get('basis_status') != 'PASS':
        blockers.append('NATIVE_GLOBAL12_NOT_ACCEPTED')
    if summary.get('wrbm', {}).get('status') != 'PASS':
        blockers.append('NATIVE_WRBM_NOT_ACCEPTED')
    study=Path(config['m2_output_dir'])/'results_analysis/analysis_summary.json'
    if study.is_file():
        state=json.loads(study.read_text())
        if state.get('mesh_failed_mach'):
            blockers.append('NATIVE_MESH_INDEPENDENCE_NOT_ACCEPTED')
        if state.get('rfa_final_pass',0)!=15:
            blockers.append('FIVE_MACH_JOINT_RFA_NOT_ACCEPTED')
    return dict(ready=not blockers, blockers=blockers, missing_sources=missing,
                hardware_mass_kg=masses, resource_plan=resource_plan(config, 100), solver_calls=0,
                modal_summary=str(summary_path),m2_pending=blockers+['C1_C4_INHERITANCE_AND_GUST_REFERENCES'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--stage',choices=['check','geometry','sol103','collect','smoke','gaf','static','pk'],default='check')
    parser.add_argument('--case',choices=CASES,action='append',dest='cases')
    parser.add_argument('--mach',type=float,choices=[.6,1.4,4.],action='append',dest='machs')
    parser.add_argument('--subdivision',type=int,choices=[3,4,5,6,7,8],default=None)
    parser.add_argument('--pk-method',choices=['PK','PKS'],default='PK')
    parser.add_argument('--collect-kind',choices=['sol103','smoke','gaf','static','pk'],default='sol103')
    parser.add_argument('--run',action='store_true',help='Explicit remote solver authorization.')
    parser.add_argument('--smp',type=int,default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    args.subdivision=config['aero']['subdivision'] if args.subdivision is None else args.subdivision
    configure_scratch(config)
    if args.stage != 'check':
        audit = Path(config['output_dir'])/'analysis_summary.json'
        require(json.loads(audit.read_text(encoding='utf-8'))['stage1_gate_pass'],'M1 audit must pass before M2.')
        if args.stage=='geometry':
            result=[prepare_reference_geometry(config,args.subdivision,name) for name in (args.cases or ['M00_ref_S'])]
        elif args.stage == 'sol103':
            tasks = prepare_modal_cases(config,args.cases or CASES)
            if args.run:
                upload_modal_cases(config,tasks)
                result = submit(config,tasks,batch='modal_'+('_'.join(args.cases) if args.cases else 'all7'),run=True,smp=args.smp)
            else:
                result = dict(status='PREPARED',tasks=tasks,solver_calls=0)
        elif args.stage == 'smoke':
            tasks=[prepare_gaf_case(config,'M00_ref_S',mach,args.subdivision,smoke=True) for mach in (args.machs or [.6,1.4])]
            if args.run:
                upload_gaf_cases(config,tasks)
                result = submit(config,tasks,batch='aligned_qhj_smoke',run=True,smp=args.smp)
            else:
                result = dict(status='PREPARED',tasks=tasks,solver_calls=0)
        elif args.stage in ('gaf','static','pk') or (args.stage=='collect' and args.collect_kind!='sol103'):
            kind=args.collect_kind if args.stage=='collect' else args.stage
            names=args.cases or (CASES if kind=='static' else CASES[:5])
            if kind=='smoke':
                require(not args.cases or args.cases==['M00_ref_S'],'Smoke collection is M00_ref_S only.')
                tasks=[dict(relative_case=f'm2_pilot_and_inheritance/M00_ref_S/aligned_smoke_sub{args.subdivision}_Ma{str(m).replace(".","p")}',
                            deck='main_sol145.bdf',required=['native_basis.op4','gaf_001.op4']) for m in (args.machs or [.6,1.4])]
            elif kind=='static':
                tasks=([dict(relative_case=f'm2_pilot_and_inheritance/{name}/static_wrbm_check',
                             deck='main_sol101.bdf',required=['main_sol101.op2']) for name in names]
                       if args.stage=='collect' else prepare_static_cases(config,names))
            else:
                tasks=[]
                for name in names:
                    allowed=[float(name.rsplit('Ma',1)[-1].replace('p','.'))] if name.startswith('PM_') else [.6,1.4,4.]
                    for mach in (args.machs or allowed):
                        require(mach in allowed,'Mach does not belong to this inherited morph case.')
                        require(args.subdivision==config['aero']['subdivision'] or name=='M00_ref_S',
                                'Inherited configurations use the adopted, mesh-validated level.')
                        if args.stage=='collect':
                            label=f'{"gaf" if kind=="gaf" else "pk_sweep" if args.pk_method=="PKS" else "pk"}_sub{args.subdivision}_Ma{str(mach).replace(".","p")}'
                            required=(['native_basis.op4']+[f'gaf_{j:03d}.op4' for j in range(1,29)]
                                      if kind=='gaf' else ['main_sol145.op2'])
                            tasks.append(dict(relative_case=f'm2_pilot_and_inheritance/{name}/{label}',
                                              deck='main_sol145.bdf',required=required))
                        elif kind=='gaf':
                            tasks.append(prepare_gaf_case(config,name,mach,args.subdivision))
                        else:
                            from Nastran.ch5_rt_ase.postprocess import prepare_pk_replay
                            tasks.append(prepare_pk_replay(config,name,mach,args.subdivision,args.pk_method))
            if args.stage=='collect':
                require(args.run,'Remote collection requires --run.')
                result=collect_cases(config,tasks)
            elif args.run:
                if kind=='gaf':
                    for mach in sorted({float(t['relative_case'].split('Ma')[-1].replace('p','.')) for t in tasks}):
                        smoke=Path(config['m2_output_dir'])/f'M00_ref_S/aligned_smoke_sub{args.subdivision}_Ma{str(mach).replace(".","p")}/smoke_validation.json'
                        require(smoke.is_file() and json.loads(smoke.read_text())['status']=='PASS',
                                'Aligned native QHJ smoke validation must pass before a GAF batch.')
                upload_gaf_cases(config,tasks)
                if kind=='pk':
                    client=RemoteClient(config,run=True)
                    try:
                        for task in tasks:
                            directory=Path(config['m2_output_dir'])/Path(task['relative_case']).relative_to('m2_pilot_and_inheritance')
                            for path in directory.glob('*_replay.op4'):
                                client.upload(path,task['relative_case']+'/'+path.name)
                    finally:
                        client.close()
                result=submit(config,tasks,batch=kind+'_selected',run=True,smp=args.smp)
            else:
                result=dict(status='PREPARED',tasks=tasks,solver_calls=0)
        else:
            require(args.run,'Remote result collection requires --run for the SSH connection.')
            tasks = [dict(relative_case=f'm2_pilot_and_inheritance/{name}/sol103',deck='main_sol103.bdf',
                          required=['main_sol103.op2']) for name in (args.cases or CASES)]
            result = collect_cases(config,tasks)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    result = readiness(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
