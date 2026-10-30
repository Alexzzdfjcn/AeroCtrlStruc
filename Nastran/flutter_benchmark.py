"""Reproduce MSC V14501Q, then verify the shared physical-q PK search."""

from __future__ import annotations

from Nastran.output_layout import copy_result, output_entry, unlink_result

import copy
import hashlib
import math
import shutil
from pathlib import Path

import numpy as np

from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import (FT, SLUG_PER_FT3, ModalProjector, adaptive_search,
                                   damping_audit, matched_crossings, numerical_audit,
                                   pressure_point, read_f06_roots, track_branches,
                                   write_branch_outputs, k_coverage, expanded_k)
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck


def source_model(source):
    from cpylog import SimpleLogger
    from pyNastran.bdf.bdf import read_bdf
    return read_bdf(str(source), xref=False, log=SimpleLogger(level='warning'))


def write_benchmark_pk(model, root, pressures, rho_ref_si, k_values, epsilon):
    aero = copy.deepcopy(model)
    aero.case_control_deck = None
    aero.executive_control_lines = []
    aero.flutters.clear()
    aero.flfacts.clear()
    aero.cMethods.clear()
    aero.methods.clear()
    aero.add_eigrl(1, nd=2, norm='MASS')
    aero.add_param('POST', [-1])
    aero.add_param('LMODES', [2])
    aero.mkaeros.clear()
    for i in range(0, len(k_values), 8):
        aero.add_mkaero1([0.], k_values[i:i+8])
    points = {}
    cases = ['ECHO = NONE', 'RESVEC = NO']
    for sid, q in enumerate(sorted(pressures), 1):
        v = math.sqrt(2*q/rho_ref_si)
        points[sid] = pressure_point(q, 0., rho_ref_si, velocity=v)
        aero.add_flfact(10000+3*sid, [1.])
        aero.add_flfact(10001+3*sid, [0.])
        aero.add_flfact(10002+3*sid, [-v/FT])
        aero.add_flutter(20000+sid, 'PK', 10000+3*sid, 10001+3*sid, 10002+3*sid,
                         imethod='L', nvalue=2, epsilon=epsilon)
        cases += [f'SUBCASE {sid}', '  METHOD = 1', f'  FMETHOD = {20000+sid}',
                  '  DISPLACEMENT(PLOT) = ALL', '  SVEC(PLOT) = ALL']
    write_bulk_include(aero, root/'benchmark_pk_parameters.bdf', size=16)
    deck = write_case_control_deck(root/'main_sol145.bdf', 145,
                                   'MSC V14501Q PK adaptation; original ft-slug-s units', [], cases,
                                   ["INCLUDE 'benchmark_pk_parameters.bdf'"])
    return deck, points


def native_k_crossing(rows):
    candidates = []
    for branch in {r['branch'] for r in rows}:
        values = sorted([r for r in rows if r['branch']==branch],key=lambda r:r['velocity_m_s'])
        for a,b in zip(values,values[1:]):
            if a['nastran_damping_g'] is None or b['nastran_damping_g'] is None:
                continue
            if a['nastran_damping_g'] < 0 < b['nastran_damping_g']:
                fraction=-a['nastran_damping_g']/(b['nastran_damping_g']-a['nastran_damping_g'])
                candidates.append(a['velocity_m_s']+fraction*(b['velocity_m_s']-a['velocity_m_s']))
    if not candidates:
        raise ValueError('Official K deck has no interpolated g=0 crossing.')
    return min(candidates)


@output_entry
def run_benchmark(config, *, run_requested):
    from Nastran.runner import run_nastran
    source = Path(config.flutter_benchmark['reference_deck']).resolve()
    root, diagnostics = config.output_dir_path, config.diagnostics_dir_path
    diagnostics.mkdir(parents=True, exist_ok=True)
    unlink_result(diagnostics/'benchmark_acceptance.csv', missing_ok=True)
    original = source_model(source)
    audit = damping_audit(original, require_zero=True)
    write_csv(diagnostics/'benchmark_damping_audit.csv', audit)
    if any(r['status']=='FAIL' for r in audit):
        raise ValueError('Benchmark reference has unexpected damping; do not override it.')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    write_csv(diagnostics/'benchmark_source.csv', [dict(source=str(source),sha256=digest,
                native_method='K',adapted_method='PK',units='ft-slug-s',rigid_modes=0,elastic_modes=2)])
    copy_result(source,root/'reference_k.dat')
    rho_ref_si = original.aero.rho_ref * SLUG_PER_FT3
    q_op = .5*rho_ref_si*(166*FT)**2
    k_values = sorted({float(k) for card in original.mkaeros for k in card.reduced_freqs})
    structural = new_bulk_model()
    structural.nodes, structural.elements, structural.masses = original.nodes, original.elements, original.masses
    structural.add_eigrl(1,nd=2,norm='MASS')
    structural.add_param('POST',[-1])
    write_bulk_include(structural,root/'benchmark_structure.bdf',size=16)
    write_case_control_deck(root/'main_sol103.bdf',103,'MSC V14501Q structural basis',[],
                            ['METHOD = 1','DISPLACEMENT(PLOT) = ALL'],["INCLUDE 'benchmark_structure.bdf'"])
    _,points=write_benchmark_pk(original,root,[.5*q_op,q_op,1.5*q_op],rho_ref_si,k_values,1e-4)
    if not run_requested:
        return dict(output_dir=str(root),reference_sha256=digest,status='GENERATED_NOT_RUN')
    acceptance=[]
    def check(name, ok, **values):
        acceptance.append(dict(check=name,status='PASS' if ok else 'FAIL',**values))
        write_csv(diagnostics/'benchmark_acceptance.csv',acceptance)
        if not ok:
            raise ValueError(f'Benchmark check failed: {name}')
    native=run_nastran(root,config,bdf_filename='reference_k.dat')
    native_rows=read_f06_roots(native.output_files['f06'],rho_ref_si,units='english_ft',method='K')
    write_csv(diagnostics/'benchmark_k_roots.csv',native_rows)
    messages=numerical_audit(native.output_files['f06'],native_rows,2,method='K')[0]
    check('native_k_messages',messages['status']=='PASS',detail=messages['detail'])
    vf=native_k_crossing(native_rows)
    check('native_k_flutter_reference',abs(vf/(166*FT)-1)<=.02,velocity_ft_s=vf/FT)
    # Divergence is the zero-frequency extrapolation along the low-k branch.
    low_k=sorted([r for r in native_rows if r['frequency_hz']<1. and r['frequency_hz']>0],
                 key=lambda r:r['reduced_frequency'])[:4]
    if len(low_k)<2:
        raise ValueError('Missing low-k divergence reference roots.')
    vd=float(np.polyfit([r['frequency_hz']**2 for r in low_k],[r['velocity_m_s'] for r in low_k],1)[1])
    check('native_k_divergence_reference',abs(vd/(216*FT)-1)<=.02,velocity_ft_s=vd/FT)
    modal=run_nastran(root,config,bdf_filename='main_sol103.bdf')
    mass=original.masses[110].mass_matrix[np.ix_([2,4],[2,4])]
    mass=mass+mass.T-np.diag(np.diag(mass))
    projector=ModalProjector(modal.output_files['op2'],dofs=[(100,2),(100,4)],mass_matrix=mass).subset(2)
    check('two_elastic_modes',not projector.rigid.any() and len(projector.modes)==2,
          frequencies_hz=';'.join(str(f) for f in projector.frequencies))
    checks=[]
    def solve(q_values, epsilon=1e-4, k=None, stage='adaptive'):
        nonlocal k_values
        table=list(k or k_values)
        for attempt in range(3):
            _,point_map=write_benchmark_pk(original,root,q_values,rho_ref_si,table,epsilon)
            run=run_nastran(root,config,bdf_filename='main_sol145.bdf')
            rows=read_f06_roots(run.output_files['f06'],rho_ref_si,points=point_map,units='english_ft')
            numeric=numerical_audit(run.output_files['f06'],rows,2)
            checks.extend(dict(stage=stage,**c) for c in numeric)
            write_csv(diagnostics/'benchmark_numerical_checks.csv',checks)
            if any(c['status']=='FAIL' for c in numeric):
                raise ValueError('Benchmark PK numerical audit failed.')
            coverage=k_coverage(rows,original.aero.cref*FT,[0.],table)
            write_csv(diagnostics/'benchmark_k_coverage.csv',coverage)
            if any(c['formula_status']=='FAIL' for c in coverage):
                raise ValueError('Benchmark printed reduced frequency differs from physical k.')
            if all(c['coverage_status']=='PASS' for c in coverage):
                k_values=table
                return projector.attach(run.output_files['op2'],rows,units='english_ft')
            table=expanded_k(rows,original.aero.cref*FT,table)
        raise ValueError('Benchmark reduced-frequency coverage remains incomplete.')
    def progress(rows,history):
        write_branch_outputs(diagnostics,rows)
        write_csv(diagnostics/'benchmark_search_history.csv',history)
    rows,critical,history,status=adaptive_search(solve,q_op,on_iteration=progress)
    check('pk_positive_path',critical is not None,detail=status)
    automatic=dict(critical)
    speeds=np.arange(80.,240.25,.5)*FT
    dense_q=(.5*rho_ref_si*speeds**2).tolist()
    print('Benchmark dense PK sweep: 321 speed points',flush=True)
    dense,_=track_branches(solve(dense_q,stage='dense_sweep'))
    dense_crossings=matched_crossings(dense)
    check('dense_positive_path',bool(dense_crossings))
    dense_critical=dense_crossings[0]
    error=abs(automatic['q_f']/dense_critical['q_f']-1)
    f_error=abs(automatic['f_f']/dense_critical['f_f']-1)
    same=automatic['mode_f']==dense_critical['mode_f']
    check('adaptive_vs_dense_q',error<=.01,relative_error=error)
    check('adaptive_vs_dense_frequency',f_error<=.01,relative_error=f_error)
    check('adaptive_vs_dense_branch',same)
    write_csv(diagnostics/'benchmark_dense_roots.csv',
              [{k:v for k,v in r.items() if k not in {'coefficients','modal_weights'}} for r in dense])
    comparison=[dict(method='PK_ADAPTIVE',**automatic),dict(method='PK_DENSE',**dense_critical)]
    write_csv(diagnostics/'benchmark_comparison.csv',comparison)
    critical_q=sorted({r['dynamic_pressure_pa'] for r in rows})
    dense_k=sorted(set(k_values+np.geomspace(min(k_values),max(k_values),2*len(k_values)).tolist()))
    verified,_=track_branches(solve(critical_q,epsilon=1e-5,k=dense_k,stage='tolerance_k_verification'))
    verified_crossings=matched_crossings(verified)
    check('pk_tolerance_k_refinement',bool(verified_crossings) and
          abs(verified_crossings[0]['q_f']/automatic['q_f']-1)<=.01)
    write_branch_outputs(diagnostics,verified)
    check('reference_source_unchanged',hashlib.sha256(source.read_bytes()).hexdigest()==digest)
    return dict(status='VERIFIED_REAL_PK_CROSSING',q_f_pa=automatic['q_f'],f_f_hz=automatic['f_f'],
                mode_f=automatic['mode_f'],adaptive_dense_q_error=error,output_dir=str(root))
