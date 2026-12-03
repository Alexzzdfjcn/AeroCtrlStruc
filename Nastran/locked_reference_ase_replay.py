"""Replay the checked modal GAF in native SOL145 to isolate PK interpolation."""
import argparse
import copy
import json
import os
from io import StringIO
from pathlib import Path
import numpy as np
from pyNastran.op4.op4 import OP4
from pyNastran.op2.result_objects.matrix import Matrix

from config import ProjectConfig
from Nastran.locked_reference_ase import BASE, keep, publish
from Nastran.pynastran_adapter import new_bulk_model
from Nastran.runner import run_nastran
from Nastran.cbaero_hybrid_native import preserve_identical_inputs


def run(config_path, run_requested=False):
    os.environ.setdefault('USERNAME','PC');os.environ.setdefault('COMSPEC','C:/Windows/System32/cmd.exe')
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir']
    state=json.loads((output/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    if state.get('matrix_checks',{}).get('status')!='PASS':raise ValueError('Unchecked GAF source.')
    case=output/'pk_gaf_replay';case.mkdir(exist_ok=True)
    m=new_bulk_model()
    for n in range(1,17):
        m.add_grid(n,[float((n-1)%4),float((n-1)//4),0.])
        m.add_cmass2(1000+n,1.,[n,0],c1=3,c2=0)
        m.add_celas2(2000+n,float(n),[n,0],c1=3,c2=0)
    m.add_spc1(1,'12456',list(range(1,17)));m.add_eigrl(1,nd=16,norm='MASS')
    m.add_param('POST',[-1]);m.add_param('LMODES',[16]);m.add_param('VREF',[1.])
    point=state['point'];m.add_aero(point['velocity_m_s'],8.3382,point['density_kg_m3'],acsid=0)
    m.add_paero1(1);m.add_caero1(100,1,1,[0.,0.,0.],3.,[0.,3.,0.],3.,nspan=1,nchord=1)
    m.add_set1(300,list(range(1,17)));m.add_spline1(200,100,100,100,300,dz=0.)
    m.add_flfact(1,[1.]);m.add_flfact(2,[4.]);m.add_flfact(3,[-point['velocity_m_s']])
    for sid,method in [(12,'TCUB')]:
        flutter=m.add_flutter(sid,'PK',1,2,3,nvalue=16,epsilon=1e-5);flutter.imethod=method
    data=np.load(output/'results_analysis/native_generalized_aerodynamics.npz')
    # The independent frequency blind set must not enter the native reference
    # used for denominator/order selection, even indirectly via interpolation.
    source_indices=np.flatnonzero((data['k']>=.001)&~data.get('fresh_blind',np.zeros(len(data['k']),bool)))
    ks=[float(data['k'][i]) for i in source_indices]
    for start in range(0,len(ks),8):m.add_mkaero1([4.],ks[start:start+8])
    buffer=StringIO();m.write_bdf(buffer,size=16,is_double=True,close=False);bulk=buffer.getvalue()
    bulk=bulk.split('BEGIN BULK')[-1].replace('ENDDATA','').strip()
    assignments=["ASSIGN INPUTT4='../pk_reference/native_basis.op4',UNIT=90,FORM=FORMATTED"]
    matrices={f'Q{j+1:04d}':Matrix(f'Q{j+1:04d}',form=2,data=data['raw_Q'][i,:,:16]) for j,i in enumerate(source_indices)}
    with preserve_identical_inputs([case/'modal_gaf_replay.op4']):
        OP4(debug=False).write_op4(case/'modal_gaf_replay.op4',matrices,precision='double',is_binary=False)
    from Nastran.wide_mach_native import read_matrices
    recovered=read_matrices(case/'modal_gaf_replay.op4')
    for name,matrix in matrices.items():
        if not np.allclose(recovered[name],matrix.data,rtol=1e-14,atol=1e-16):raise ValueError('Replay OP4 roundtrip failed.')
    assignments += ["ASSIGN INPUTT4='modal_gaf_replay.op4',UNIT=101,FORM=FORMATTED"]
    text='\n'.join(assignments+['SOL 145','COMPILE FLUTTER SOUIN=MSCSOU NOLIST',
        "ALTER 'dbstatus qhhl'",'DELETE /MHH,KHH,,, $','INPUTT4 /MHH,KHH,PHOLD,,/3/90/-1 $',
        'dbstatus qhhl//S,N,NOQHHL $',"ALTER 'IKBAR=NINT'",'IKBAR=NINT(1.0E8*KBAR) $',
        'DELETE /QHH,QKH,,, $','INPUTT4 /QHH,,,,/1/101/0 $','EQUIVX QHH/QKH/ALWAYS $',
        "MESSAGE //'CHECKED GAF REPLAY'/CNTR/MACHNO/KBAR $",'ENDALTER','DIAG 50','CEND',
        'TITLE = Matrix replay only - not an aircraft structural model','ECHO = NONE','SPC = 1','METHOD = 1',
        'SUBCASE 1',' FMETHOD = 12','BEGIN BULK',bulk,'ENDDATA',''])
    keep(case/'main_sol145.bdf',text)
    state['pk_replay_status']='PREPARED_NOT_RUN';publish(output,state)
    if not run_requested:return state
    cfg=copy.copy(ProjectConfig.from_json(BASE/opts['geometry_config']))
    scratch=Path('D:/SCRATCH/MA37_locked_reference_ASE/pk_gaf_replay');scratch.mkdir(parents=True,exist_ok=True)
    cfg.nastran_command_args=['memory=16gb','smp=8','sysfield=mapio=no,report=yes,timing=yes',
        'sysfield=SCR*(BUFFIO=YES,RAW=YES)','sdir='+scratch.as_posix()]
    latest=max(p.stat().st_mtime_ns for p in (case/'main_sol145.bdf',case/'modal_gaf_replay.op4',output/'pk_reference/native_basis.op4'))
    fresh=all((case/('main_sol145'+ext)).is_file() and (case/('main_sol145'+ext)).stat().st_mtime_ns>=latest
        for ext in ('.f06','.f04','.op2','.log'))
    try:
        if not fresh:
            state['solver_calls']+=1;state['pk_replay_status']='RUNNING';publish(output,state)
            result=run_nastran(case,cfg,bdf_filename='main_sol145.bdf')
            if result.returncode or result.timed_out or result.has_fatal:raise ValueError('Replay native execution failed.')
    except Exception as exc:
        state['pk_replay_status']='FAILED';state['pk_replay_failure']=str(exc)[:600];publish(output,state)
        raise
    f06=(case/'main_sol145.f06').read_text(errors='replace');log=(case/'main_sol145.log').read_text(errors='replace')
    normal=('END OF JOB' in f06 and 'FATAL MESSAGE' not in f06 and 'Analysis complete' in log)
    state['pk_replay_status']='NORMAL_END_ANALYSIS_PENDING' if normal else 'FAILED'
    if normal:
        state.pop('pk_replay_failure',None)
        state['pk_replay_frequency_count']=len(ks)
    publish(output,state)
    if not normal:raise ValueError('Matrix replay failed; inspect native output.')
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(BASE/'project_config_locked_reference_ase.json'))
    parser.add_argument('--run',action='store_true');args=parser.parse_args()
    print(json.dumps(run(args.config,args.run),ensure_ascii=False,indent=2))
