"""Single-condition native operators for the current 15 km / Ma4 structure."""

import copy
import json
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf
from pyNastran.bdf.cards.aero.dynamic_loads import AERO

from Nastran import wide_mach_native as export
from Nastran.ase_time_scaled_validation import scaled_material
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.current_flutter import completed, require
from Nastran.current_structure_flight import keep, flight_state, invalidate_public_model
from Nastran.pynastran_adapter import write_bulk_include, format_bdf_card
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native


SCALE=100.


def frequency_grid(fmax,chord,velocity):
    upper=max(2.,1.3*np.pi*fmax*chord/velocity)
    return np.r_[1e-7,3e-7,1e-6,np.geomspace(1e-5,upper,24,endpoint=False),np.linspace(.02,upper,64)]


def write_native_case(directory,point,ks,control=None):
    """Reuse the checked DMAP exporter, with explicit current-condition units."""
    paths=[directory/n for n in ('flutter_parameters.bdf','main_sol145.bdf','elevator_downwash.bdf')]
    with preserve_identical_inputs(paths):
        export.write_deck(directory,4.,[point],ks,control=control)
        p=directory/'flutter_parameters.bdf'
        bulk=read_bdf(p,punch=True,xref=False,debug=False)
        bulk.flfacts[23003].factors[:]=1.  # AERO rho_ref is the actual 15 km density.
        bulk.methods[1].shfscl=8*SCALE
        bulk.flutters[25001].imethod='TCUB'  # pyNastran reads PK TCUB back as L.
        bulk.add_param('COUPMASS',[1])
        write_bulk_include(bulk,p,size=16,is_double=True)
        deck=(directory/'main_sol145.bdf').read_text(encoding='ascii')
        deck=deck.replace("INCLUDE '../../structure.bdf'","INCLUDE '../structure.bdf'")
        deck=deck.replace("INCLUDE '../../aero_flutter.bdf'","INCLUDE '../aero_flutter.bdf'")
        deck=deck.replace('MA37 wide Mach 4','Current structure 15 km Ma4 time-unit 100 s')
        if control is None:
            assignment="ASSIGN OUTPUT4='native_pk_vectors.op4',UNIT=91,FORM=FORMATTED\n"
            offset=deck.index('ENDALTER',deck.index("ALTER 'sys108 = getsys'"))
            addition="ALTER 'EQUIVX.*KXHH'\nOUTPUT4 KXHH,,,,//0/91/0//17 $\nTABPT BXHH// $\n"
            deck=assignment+deck[:offset]+addition+deck[offset:]
        keep(directory/'main_sol145.bdf',deck.encode('ascii'))
    require(bulk.methods[1].norm=='MASS' and bulk.methods[1].v1 is None and bulk.methods[1].v2 is None,
            'Use all 50 free-free modes without a frequency cutoff.')
    require(np.isclose(bulk.flfacts[23005].factors[0],-point['velocity_m_s'],rtol=1e-12),
            'Time-scaled velocity write/read mismatch.')
    written=read_bdf(p,punch=True,xref=False,debug=False)
    return np.sort(np.array([k for card in written.mkaeros for k in card.reduced_freqs],dtype=float))


def prepare_native(root,inputs):
    native=root/'ase_native';state=flight_state()
    keep(native/'structure.bdf',scaled_material(root/'structure.bdf'))
    aero=copy.copy(inputs['aero'])
    reference=AERO(state['velocity_m_s']*SCALE,aero.aeros.cref,state['density_kg_m3'],acsid=0,sym_xz=0,sym_xy=0)
    aero.aero=None
    with preserve_identical_inputs([native/'aero_flutter.bdf']):
        aero.write_bdf(str(native/'aero_flutter.bdf'),size=16)
        # Write AERO explicitly in large fields; its pyNastran writer uses eight.
        with (native/'aero_flutter.bdf').open('a',encoding='ascii') as stream:
            stream.writelines(format_bdf_card(reference.raw_fields(),size=16))
    check=read_bdf(native/'aero_flutter.bdf',punch=True,xref=False,debug=False)
    require(check.aero is not None and np.isclose(check.aero.rho_ref,state['density_kg_m3'],rtol=1e-12),
            'Actual-condition AERO reference density write/read failed.')
    ctrl=next(c for c in inputs['controls'].aesurf.values() if c.label=='ELEV')
    hinge=inputs['aero'].coords[ctrl.cid1];hinge.setup()
    controls=dict(hinge_axis_basic=np.asarray(hinge.j),hinge_origin_basic_m=np.asarray(hinge.origin),effectiveness=ctrl.eff)
    selected=inputs['aero'].aelists[ctrl.aelist_id1].elements
    downwash=export.downwash(inputs,controls,[dict(box_id=i) for i in selected])
    ks=np.sort(frequency_grid(max(r['frequency_hz'] for r in inputs['modes']),aero.aeros.cref,state['velocity_m_s']))
    require(len(ks)==91 and len(np.unique(ks))==91,'Expected 91 distinct reduced-frequency samples.')
    point=dict(mach=4.,density_kg_m3=state['density_kg_m3'],velocity_m_s=state['velocity_m_s']*SCALE,
               dynamic_pressure_pa=state['dynamic_pressure_pa']*SCALE**2)
    for name,control in [('pk_reference',None),('control_export',downwash)]:
        actual=write_native_case(native/name,point,ks,control)
        require(np.allclose(actual,ks,rtol=1e-4,atol=1e-14),'MKAERO short-field precision exceeded.')
    dependencies=[root/'structure.bdf',native/'structure.bdf',native/'aero_flutter.bdf',
        *[native/case/name for case in ('pk_reference','control_export') for name in
          ('main_sol145.bdf','flutter_parameters.bdf')],native/'control_export/elevator_downwash.bdf']
    if 'case' in inputs:dependencies.append(inputs['case']/'main_sol103.op2')
    latest=max(p.stat().st_mtime_ns for p in dependencies if p.is_file())
    if any(p.is_file() and p.stat().st_mtime_ns<latest for p in
           [root/'results_analysis'/name for name in ('ase_state_space.npz','ase_state_space.mat')]):
        invalidate_public_model(root)
    # Use exactly the written samples for native indexing and fitting.
    return dict(directory=native,ks=actual,point=point,downwash=downwash,controls=controls)


def save_state(root,result):
    (root/'results_analysis/ase_progress.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    path=root/'results_analysis/analysis_summary.json'
    if path.is_file() and (any(c['status']=='RUNNING' for c in result['cases'].values())
                          or result['status']=='NATIVE_COMPLETE_ANALYSIS_PENDING'):
        parent=json.loads(path.read_text(encoding='utf-8'))
        parent.update(status='RUNNING_ASE',ase_status='RUNNING_NATIVE' if
            any(c['status']=='RUNNING' for c in result['cases'].values()) else 'ANALYSIS_RUNNING')
        path.write_text(json.dumps(parent,ensure_ascii=False,indent=2),encoding='utf-8')


def run_ase(config,root,inputs,trim,*,run_requested=False,postprocess_only=False):
    prepared=prepare_native(root,inputs);native=prepared['directory']
    reference_scale=config.current_structure_15km_ase['native_root_time_unit_seconds']
    result=dict(status='PREPARED_NOT_RUN',validated=False,gaf_time_unit_seconds=SCALE,native_root_time_unit_seconds=reference_scale,solver_calls=0,
                cases={},trim_symmetry_status=trim['symmetry_status'])
    save_state(root,result)
    if not run_requested and not postprocess_only:return result
    for name in ('pk_reference','control_export'):
        directory=native/name
        paths=[native/'structure.bdf',native/'aero_flutter.bdf',directory/'main_sol145.bdf',directory/'flutter_parameters.bdf']
        if name=='control_export':paths.append(directory/'elevator_downwash.bdf')
        reusable=fresh_native(directory,145,paths)
        if reusable:
            try:
                completed(directory,'main_sol145',zona=True)
                export.matrix_index(directory,4.,prepared['ks'])
            except ValueError:reusable=False
        result['cases'][name]=dict(status='RUNNING',reused_native=reusable)
        save_state(root,result)
        try:
            if not reusable:
                require(not postprocess_only,'Native ASE results missing/stale; postprocessing cannot submit jobs.')
                print('Running single-point 15 km Ma4 SOL145 '+name+' (16 GB, time unit 100 s).',flush=True)
                result['solver_calls']+=1;result['status']='RUNNING_NATIVE';save_state(root,result)
                run=run_nastran(directory,config,bdf_filename='main_sol145.bdf')
                completed(directory,'main_sol145',run,zona=True)
                require(fresh_native(directory,145,paths),'New native ASE outputs predate inputs.')
            export.matrix_index(directory,4.,prepared['ks'])
            require((directory/'native_basis.op4').is_file(),'Missing current native modal basis.')
            result['cases'][name]['status']='PASS';save_state(root,result)
        except Exception as exc:
            result['cases'][name].update(status='FAIL',error=str(exc))
            result.update(status='NATIVE_FAIL',error=str(exc));save_state(root,result);return result
    from Nastran.current_structure_pk_replay import prepare as prepare_replay,solver_config
    directory=prepare_replay(config,time_unit_seconds=reference_scale)
    paths=[native/'structure.bdf',native/'aero_flutter.bdf',directory/'main_sol145.bdf',directory/'flutter_parameters.bdf',
           native/'pk_reference/native_basis.op4',*[native/'pk_reference'/f'gaf_{i:03d}.op4' for i in range(1,92)]]
    paths +=[directory/n for n in ('structure_replay.bdf','aero_replay.bdf') if (directory/n).is_file()]
    reused=fresh_native(directory,145,paths)
    result['cases']['pk_operator_replay']=dict(status='RUNNING',reused_native=reused)
    result['status']='RUNNING_NATIVE';save_state(root,result)
    try:
        if not reused:
            require(not postprocess_only,'Native imported-matrix PK reference missing/stale.')
            print('Running native PK with imported current M/K/Phi and 91 Qhh matrices.',flush=True)
            result['solver_calls']+=1
            run=run_nastran(directory,solver_config(config),bdf_filename='main_sol145.bdf')
            completed(directory,'main_sol145',run)
        else:completed(directory,'main_sol145')
        require(fresh_native(directory,145,paths),'Imported-matrix PK reference predates inputs.')
        result['cases']['pk_operator_replay']['status']='PASS'
        prepared['root_reference_dir']=directory
        prepared['root_reference_scale']=reference_scale
        result['native_reference_case']=directory.name
        result['original_root_path_status']='NOT_ADOPTED_OPERATOR_INCONSISTENCY'
    except Exception as exc:
        result['cases']['pk_operator_replay'].update(status='FAIL',error=str(exc))
        result.update(status='NATIVE_REPLAY_FAIL',error=str(exc));save_state(root,result);return result
    from Nastran.current_structure_pk_replay import prepare_independent
    independent=prepare_independent(config)
    paths=[independent/'main_sol145.bdf',independent/'flutter_parameters.bdf',native/'pk_reference/native_basis.op4',
           directory/'structure_replay.bdf',directory/'aero_replay.bdf']
    reused=fresh_native(independent,145,paths)
    result['cases'][independent.name]=dict(status='RUNNING',reused_native=reused)
    save_state(root,result)
    try:
        if not reused:
            require(not postprocess_only,'Independent native root check missing/stale.')
            print('Running independent 15 km Ma4 native aero/root check with the frozen modal basis.',flush=True)
            result['solver_calls']+=1
            run=run_nastran(independent,solver_config(config),bdf_filename='main_sol145.bdf')
            completed(independent,'main_sol145',run,zona=True)
        else:completed(independent,'main_sol145',zona=True)
        require(fresh_native(independent,145,paths),'Independent native outputs predate inputs.')
        result['cases'][independent.name]['status']='PASS'
        prepared['root_reference_dir']=independent
        result.update(native_reference_case=independent.name,independent_native_completion_status='PASS',
                      reference_method='FRESH_NATIVE_AERODYNAMICS_WITH_FROZEN_MASS_BASIS')
    except Exception as exc:
        result['cases'][independent.name].update(status='FAIL',error=str(exc))
        result.update(status='INDEPENDENT_NATIVE_FAIL',error=str(exc));save_state(root,result);return result
    result.update(status='NATIVE_COMPLETE_ANALYSIS_PENDING')
    save_state(root,result)
    from Nastran.current_structure_ase_analysis import analyze
    result.update(analyze(config,root,inputs,trim,prepared))
    save_state(root,result)
    return result
