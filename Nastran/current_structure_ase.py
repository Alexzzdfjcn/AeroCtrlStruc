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
from Nastran.current_structure_flight import keep, flight_state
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
    # Use exactly the written samples for native indexing and fitting.
    return dict(directory=native,ks=actual,point=point,downwash=downwash,controls=controls)


def save_state(root,result):
    (root/'results_analysis/ase_progress.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def run_ase(config,root,inputs,trim,*,run_requested=False,postprocess_only=False):
    prepared=prepare_native(root,inputs);native=prepared['directory']
    result=dict(status='PREPARED_NOT_RUN',validated=False,time_unit_seconds=SCALE,solver_calls=0,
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
    result.update(status='NATIVE_COMPLETE_ANALYSIS_PENDING')
    save_state(root,result)
    from Nastran.current_structure_ase_analysis import analyze
    result.update(analyze(config,root,inputs,trim,prepared))
    save_state(root,result)
    return result
