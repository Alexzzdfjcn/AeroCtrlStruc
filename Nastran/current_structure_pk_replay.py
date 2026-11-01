"""Replay this task's exported Qhh through native FA1 without regenerating AICs."""

import argparse
import copy
import re
from pathlib import Path

from config import ProjectConfig
from Nastran.current_structure_flight import keep
from Nastran.current_flutter import require,completed
from Nastran.runner import run_nastran
from Nastran.pynastran_adapter import format_bdf_card,write_bulk_include
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.structure_native import _read_model
from Nastran.ase_time_scaled_validation import scaled_material


def prepare(config,*,time_unit_seconds=100.):
    root=config.output_dir_path/'ase_native';source=root/'pk_reference'
    require(time_unit_seconds in (1.,10.,100.),'Use only the three diagnosed equivalent time units.')
    ratio=time_unit_seconds/100.
    target=root/({1.:'pk_operator_replay_si',10.:'pk_operator_replay_time10',100.:'pk_operator_replay'}[time_unit_seconds])
    require(root.parent.name=='MA37_current_structure_Ma4_15km_1g_ase','Replay is restricted to this task.')
    deck=(source/'main_sol145.bdf').read_text(encoding='ascii')
    deck=re.sub(r"(?m)^ASSIGN OUTPUT4='gaf_.*\n",'',deck)
    start=deck.index("ALTER 'SDR1.*QHH'");end=deck.index("ALTER 'sys108 = getsys'",start)
    prefix=deck[:start]
    prefix=prefix.replace("ALTER 'IKBAR=NINT'\nIKBAR=NINT(1.0E+08*KBAR) $\n",'')
    imports=["ASSIGN INPUTT4='../pk_reference/native_basis.op4',UNIT=92"]
    block=["ALTER 'dbstatus qhhl'",'DELETE /MHH,KHH,PHDH,, $',
           'INPUTT4 /MHH,KHH,PHDH,,/3/92/-1 $']
    if ratio!=1:
        factor={1.:'1.E-4',10.:'1.E-2'}[time_unit_seconds]
        block +=[f'ADD KHH,/KSI/{factor} $','DELETE /KHH,,,, $','EQUIVX KSI/KHH/ALWAYS $']
    for i in range(1,92):
        imports.append(f"ASSIGN INPUTT4='../pk_reference/gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED")
        block += ['DELETE /QREPLAY,,,, $',f'INPUTT4 /QREPLAY,,,,/1/{100+i}/-1 $',
                  f"SDR1 ,,QREPLAY,,,,,,,,,,,/,QHHA,/{i}/'STATICS' $"]
    block += ['MATMOD MKLIST,QHHA,,,,/QHHL,/22 $',
              'DBSTATUS QHHL//S,N,NOQHHL $',"ALTER 'IKBAR=NINT'",'IKBAR=NINT(1.0E+08*KBAR) $']
    deck='\n'.join(imports)+'\n'+prefix+'\n'.join(block)+'\n'+deck[end:]
    if ratio!=1:
        if time_unit_seconds==1.:
            deck=deck.replace("INCLUDE '../structure.bdf'","INCLUDE '../../structure.bdf'")
        else:
            keep(target/'structure_replay.bdf',scaled_material(root.parent/'structure.bdf',scale=time_unit_seconds))
            deck=deck.replace("INCLUDE '../structure.bdf'","INCLUDE 'structure_replay.bdf'")
        deck=deck.replace("INCLUDE '../aero_flutter.bdf'","INCLUDE 'aero_replay.bdf'")
        deck=re.sub(r'(?m)^TITLE\s*=.*$',f'TITLE = Current 15 km Ma4 imported GAF PK reference time unit {time_unit_seconds:g} s',deck)
        deck=re.sub(r'(?m)^\s*LABEL\s*=.*$',f'    LABEL = M 4 geometric altitude 15000 m time unit {time_unit_seconds:g} s',deck)
    keep(target/'main_sol145.bdf',deck.encode('ascii'))
    if ratio!=1:
        paths=[target/'flutter_parameters.bdf',target/'aero_replay.bdf']
        with preserve_identical_inputs(paths):
            bulk=_read_model(source/'flutter_parameters.bdf')
            bulk.flfacts[23005].factors*=ratio;bulk.methods[1].shfscl*=ratio
            bulk.flutters[25001].imethod='TCUB';bulk.add_param('SKPAMP',[-1])
            write_bulk_include(bulk,paths[0],size=16,is_double=True)
            aero=_read_model(root/'aero_flutter.bdf');card=aero.aero;card.velocity*=ratio;aero.aero=None
            aero.write_bdf(str(paths[1]),size=16)
            with paths[1].open('a',encoding='ascii') as stream:stream.writelines(format_bdf_card(card.raw_fields(),size=16))
    else:keep(target/'flutter_parameters.bdf',(source/'flutter_parameters.bdf').read_bytes()+b'PARAM,SKPAMP,-1\n')
    return target


def solver_config(config):
    result=copy.copy(config)
    scratch=Path('D:/SCRATCH/MA37_current_15km_pk_replay');scratch.mkdir(parents=True,exist_ok=True)
    result.nastran_command_args=[*config.nastran_command_args,'sysfield=SCR*(BUFFIO=YES,RAW=YES)','sdir='+scratch.as_posix()]
    return result


def prepare_independent(config):
    """Fresh native AIC/root check, with the same frozen modal operator."""
    root=config.output_dir_path/'ase_native';source=root/'pk_reference';target=root/'pk_independent_time10'
    reference=prepare(config,time_unit_seconds=10.)
    deck=(source/'main_sol145.bdf').read_text(encoding='ascii')
    deck=re.sub(r"(?m)^ASSIGN OUTPUT4='gaf_.*\n",'',deck)
    begin=deck.index("ALTER 'SDR1.*QHH'");end=deck.index("ALTER 'sys108 = getsys'",begin)
    deck=deck[:begin]+deck[end:]
    begin=deck.index("ALTER 'IKBAR=NINT'")
    imported=("ALTER 'paraml  phdh'\nDELETE /MHH,KHH,PHDH,, $\n"
        "INPUTT4 /MHH,KHH,PHDH,,/3/92/-1 $\nADD KHH,/KSI/1.E-2 $\n"
        "DELETE /KHH,,,, $\nEQUIVX KSI/KHH/ALWAYS $\n"
        "PARAML PHDH//'TRAILER'/1/S,N,NUMHDOF $\n")
    deck=deck[:begin]+imported+deck[begin:]
    deck="ASSIGN INPUTT4='../pk_reference/native_basis.op4',UNIT=92\n"+deck
    deck=deck.replace("INCLUDE '../structure.bdf'","INCLUDE '../pk_operator_replay_time10/structure_replay.bdf'")
    deck=deck.replace("INCLUDE '../aero_flutter.bdf'","INCLUDE '../pk_operator_replay_time10/aero_replay.bdf'")
    deck=re.sub(r'(?m)^TITLE\s*=.*$','TITLE = Current 15 km Ma4 independent native roots time unit 10 s',deck)
    deck=re.sub(r'(?m)^\s*LABEL\s*=.*$','    LABEL = M 4 geometric altitude 15000 m independent native check',deck)
    keep(target/'main_sol145.bdf',deck.encode('ascii'))
    with preserve_identical_inputs([target/'flutter_parameters.bdf']):
        parameters=_read_model(reference/'flutter_parameters.bdf')
        parameters.params['SKPAMP'].values=[1]
        parameters.flutters[25001].imethod='TCUB'
        write_bulk_include(parameters,target/'flutter_parameters.bdf',size=16,is_double=True)
    require(_read_model(target/'flutter_parameters.bdf').params['SKPAMP'].values==[1],
            'Independent native check retained SKPAMP=-1.')
    return target


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--time-unit',type=float,choices=(1.,10.,100.),default=10.)
    parser.add_argument('--independent',action='store_true');args=parser.parse_args()
    project=Path(__file__).resolve().parents[1]
    config=ProjectConfig.from_json(project/'project_config_current_structure_15km_ase.json')
    directory=prepare_independent(config) if args.independent else prepare(config,time_unit_seconds=args.time_unit)
    if args.run:
        result=run_nastran(directory,solver_config(config),bdf_filename='main_sol145.bdf')
        completed(directory,'main_sol145',result)
    print(directory)


if __name__=='__main__':main()
