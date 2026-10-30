"""Fixed-geometry, fixed-modal-basis SOL145 aerodynamic mesh comparisons."""

from __future__ import annotations

from Nastran.output_layout import copy_result, open_result, read_result_text, result_is_file, write_result_text

import copy
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

from Nastran.caero_convergence import coupling_signature
from Nastran.caero_flutter_mesh import coarse_mesh, fine_mesh, geometry_audit, quality_audit, wake_audit
from Nastran.caero_model import validate_caero_coupling, write_caero_aerodynamic_model, write_caero_diagnostics
from Nastran.flutter_density import benchmark_gate, compare_modal_roots, write_pressure_deck
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_responses import (RESPONSE_FACTORS, TRAINING_FIELDS, critical_responses, design_summary, input_signature,
    require_aero_method, response_columns, training_rows, verification_inputs)
from Nastran.flutter_search import (ModalProjector, damping_audit, expanded_k, k_coverage,
    numerical_audit, read_f06_roots, read_modal_eigenvalues_f06, root_class, stability_summary, track_branches,
    write_branch_outputs)


MACHS = (.6, .8)
STRUCTURAL_INCLUDES = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf')


def compare_responses(old, new, q_op):
    rows = []
    for label,roots in [('old',old),('new',new)]:
        blocked = any(r['eigenvalue_real']>0 and root_class(r,t) in
                      {'ELASTIC_REAL','MIXED_RIGID_ELASTIC'}
                      for r in roots for t in (.95,.99,.999))
        rows.append(dict(check='root_classification_eligibility',grid=label,
                         status='FAIL' if blocked else 'PASS'))
    for a,b in zip(critical_responses(old,q_op),critical_responses(new,q_op)):
        valid = a['status']==b['status']=='PASS'
        difference = abs(a['g_crit']-b['g_crit']) if valid else ''
        tolerance = max(1e-8,.03*max(abs(a['g_crit']),abs(b['g_crit']))) if valid else ''
        same_sign = valid and abs(a['g_crit'])>1e-8 and abs(b['g_crit'])>1e-8 and a['g_crit']*b['g_crit']>0
        sign_status = ('MISSING_ACTUAL_POINT' if not valid else
                       'UNRESOLVED_NEAR_ZERO' if min(abs(a['g_crit']),abs(b['g_crit']))<=1e-8 else
                       'CONSISTENT' if same_sign else 'SIGN_MISMATCH')
        rows.append(dict(check='critical_response',q_factor=a['q_factor'],medium_g=a['g_crit'],
            fine_g=b['g_crit'],g_difference=difference,g_tolerance=tolerance,
            growth_sign_consistent=same_sign,
            stability_sign_status=sign_status,
            status='PASS' if valid and same_sign and difference<=tolerance else 'FAIL'))
    return rows


def _baseline_frequency(root):
    for p in (root.parent/'rigid_elastic_validation'/'diagnostics'/'modal_summary.csv',
              root.parent/'diagnostics'/'modal_summary.csv'):
        if result_is_file(p):
            with open_result(p, encoding='utf-8',newline='') as file:
                values = [float(r['frequency_hz']) for r in csv.DictReader(file) if int(r['mode'])<=50]
            if len(values)==50:
                return max(values),str(p)
    raise ValueError('Generate fine with --run first: no audited 50-mode f_max is available.')


def _run_mesh_convergence(config,result,base,settings,mesh,medium,hashes,*,run_requested):
    from cpylog import SimpleLogger
    from pyNastran.bdf.bdf import read_bdf
    from pyNastran.op2.op2 import read_op2
    from Nastran.analysis_sequence import SolverStages, prepare_latest_diagnostics
    from Nastran.case_control import write_main_sol103
    from Nastran.flutter_rigid_elastic import rigid_basis_audit
    from Nastran.modal_diagnostics import write_modal_result_csvs
    from Nastran.runner import run_nastran

    root,diag,files = config.output_dir_path,config.diagnostics_dir_path,result.generated_files
    manifest_path = diag/'flutter_mesh_manifest.json'
    inputs = verification_inputs(settings,hashes,coupling_signature(medium))
    manifest = dict(status='NOT_VERIFIED',input_signature=input_signature(inputs),inputs=inputs,machs=[])
    write_result_text(manifest_path, json.dumps(manifest,indent=2),encoding='utf-8')
    files['flutter_mesh_manifest_json'] = manifest_path
    if (settings.pk_interpolation!='TCUB' or settings.pressure_parameterization!='fixed_mach_density_ratio'
            or settings.epsilon!=1e-5 or settings.verification_epsilon!=1e-6):
        raise ValueError('Mesh comparisons require fixed-Mach density ratios, TCUB and EPS=1e-5/1e-6.')
    if sum(len(p.box_ids) for p in medium.patches)!=1824:
        raise ValueError('This MA37 verification must preserve the accepted 1824-box medium.')
    benchmark = Path(settings.benchmark_summary)
    benchmark = benchmark if benchmark.is_absolute() else config.base_dir/benchmark
    if run_requested:
        accepted,detail = benchmark_gate(benchmark)
        if not accepted:
            raise ValueError('Official PK benchmark gate failed: '+detail)
    stages = SolverStages(config,run_nastran)
    variant = copy.deepcopy(base)
    variant.sol103_num_modes = 50
    projector = None
    if run_requested:
        write_main_sol103(variant,files['main_sol103'],'structure_model_modal.bdf',
                         'surface_beam_modal_coupling.bdf','structure_constraints.bdf')
        modal_run = stages.run(103,stage='sol103_mesh_common_50')
        result.nastran_runs['sol103'] = modal_run
        summary,components = write_modal_result_csvs(modal_run.output_files['op2'],mesh,
                               result.equivalent_beam_model,variant,diag)
        files['modal_summary_csv'],files['modal_component_displacement_csv'] = summary,components
        structural = read_bdf(str(root/'main_sol103.bdf'),xref=False,debug=False,log=SimpleLogger(level='error'))
        modal = read_op2(str(modal_run.output_files['op2']),debug=False,include_results=['eigenvectors'],
                        log=SimpleLogger(level='error'))
        basis = next(v for v in modal.eigenvectors.values() if not np.iscomplexobj(v.data))
        normal = read_modal_eigenvalues_f06(modal_run.output_files['f06'])
        purity,supports,excluded = rigid_basis_audit(structural,basis,normal)
        damping = damping_audit(structural)
        for name,rows in [('rigid_mode_purity',purity),('flutter_support_audit',supports),
                          ('rigid_inactive_rotations',excluded),('flutter_damping_audit',damping)]:
            write_csv(diag/(name+'.csv'),rows)
        if any(r['status']=='FAIL' for r in purity+damping):
            raise ValueError('SOL103 rigid purity/damping failed; no aerodynamic comparison was run.')
        f_max = max(v['frequency_hz'] for v in normal.values())
        projector = ModalProjector(modal_run.output_files['op2'])
        del structural,modal,basis
        frequency_source = 'Current common SOL103 50-mode basis'
    else:
        f_max,frequency_source = _baseline_frequency(root)
    levels = {'coarse':coarse_mesh(medium,config),'medium':medium}
    try:
        levels['fine'] = fine_mesh(medium,config,f_max,min(MACHS)*settings.sound_speed_m_s)
    except ValueError as error:
        manifest.update(status='FAIL',failure_stage='fine_mesh_generation',error=str(error))
        write_result_text(manifest_path, json.dumps(manifest,indent=2),encoding='utf-8')
        write_csv(diag/'flutter_mesh_acceptance.csv',[dict(check='fine_mesh_generation',status='FAIL',detail=str(error))])
        raise
    qualities,wakes,invariants,scales = [],[],[],[]
    for label,model in levels.items():
        validate_caero_coupling(model,mesh)
        invariant = geometry_audit(model,medium)
        wake = wake_audit(model,medium)
        invariants.extend(dict(level=label,**r) for r in invariant)
        wakes.extend(dict(level=label,**r) for r in wake)
        all_quality = []
        for mach in MACHS:
            quality = quality_audit(model,medium,f_max,mach*settings.sound_speed_m_s)
            all_quality.extend(quality)
            qualities.extend(dict(level=label,mach=mach,**r) for r in quality)
        scales.append(dict(level=label,box_count=sum(len(p.box_ids) for p in model.patches),
            caero_count=len(model.patches),f_max_hz=f_max,frequency_source=frequency_source,
            quality_failures=sum(r['status']=='FAIL' for r in all_quality),
            wake_failures=sum(r['status']=='FAIL' for r in wake),
            tip_warnings=sum(r['status']=='WARN_TIP_ALIGNMENT' for r in wake)))
        for mach in MACHS:
            directory = root/f'mach_{mach:.2f}'.replace('.','_')/label
            directory.mkdir(parents=True,exist_ok=True)
            local_config = copy.deepcopy(config)
            local_config.output_dir = str(directory)
            prepare_latest_diagnostics(local_config)
            for name in STRUCTURAL_INCLUDES:
                copy_result(root/name,directory/name)
            write_caero_aerodynamic_model(model,mesh,config,directory/'caero_flutter_model.bdf',dynamic_density=settings.density)
            write_caero_diagnostics(model,directory/'diagnostics')
    for name,rows in [('flutter_mesh_levels',scales),('flutter_caero_quality',qualities),
                      ('flutter_wake_alignment',wakes),('flutter_mesh_invariance',invariants)]:
        files[name+'_csv'] = write_csv(diag/(name+'.csv'),rows)
    fine_ok = not any(r['status']=='FAIL' for r in qualities+wakes+invariants if r['level']=='fine')
    if any(r['status']=='FAIL' for r in invariants) or not fine_ok:
        manifest.update(status='FAIL',failure_stage='mesh_quality_or_invariance')
        write_result_text(manifest_path, json.dumps(manifest,indent=2),encoding='utf-8')
        raise ValueError('Fine quality or shared-geometry audit failed; response comparison was not admitted.')
    chord = medium.aeros_reference_values[0]
    table = np.geomspace(1e-5,max(1.,1.2*math.pi*f_max*chord/(min(MACHS)*settings.sound_speed_m_s)),
                        settings.reduced_frequency_count).tolist()
    def pressures(mach):
        operating = .5*settings.density*(mach*settings.sound_speed_m_s)**2
        return [f*operating for f in RESPONSE_FACTORS]
    for mach in MACHS:
        require_aero_method(settings,mach)
        for label in levels:
            directory = root/f'mach_{mach:.2f}'.replace('.','_')/label
            write_pressure_deck(config,settings,directory,mach,50,pressures(mach),table,1e-5,
                                imethod='TCUB',verification_epsilon=1e-6)
    if not run_requested:
        manifest.update(status='GENERATED_NOT_VERIFIED',f_max_hz=f_max)
        write_result_text(manifest_path, json.dumps(manifest,indent=2),encoding='utf-8')
        return result
    accepted,detail = benchmark_gate(benchmark)
    if not accepted:
        raise ValueError('Official PK benchmark gate failed: '+detail)
    checks,coverage,comparisons,tolerances,summary_rows,responses = [],[],[],[],[],[]
    def solve(mach,label):
        directory = root/f'mach_{mach:.2f}'.replace('.','_')/label
        _,points = write_pressure_deck(config,settings,directory,mach,50,pressures(mach),table,1e-5,
                                      imethod='TCUB',verification_epsilon=1e-6)
        write_csv(directory/'diagnostics'/'flutter_pk_subcase_map.csv',
                  [dict(subcase=sid,**p) for sid,p in points.items()])
        print(f'Flutter mesh comparison: Ma={mach:g}, {label}, paired EPS=1e-5/1e-6',flush=True)
        run = stages.run(145,stage=f'sol145_mesh_{label}_ma_{mach:g}_pk_pair',output_dir=directory)
        rows = read_f06_roots(run.output_files['f06'],settings.density,points=points)
        audit = numerical_audit(run.output_files['f06'],rows,50)
        checks.extend(dict(mach=mach,level=label,**r) for r in audit)
        write_csv(diag/'flutter_numerical_checks.csv',checks)
        if any(r['status']=='FAIL' for r in audit):
            raise ValueError('SOL145 numerical/root completeness audit failed.')
        rows = projector.attach(run.output_files['op2'],rows)
        groups,inside = {},True
        for epsilon in (1e-5,1e-6):
            selected = [r for r in rows if points[r['subcase']]['pk_epsilon']==epsilon]
            for r in selected:
                r['pk_epsilon']=epsilon
            selected,_ = track_branches(selected)
            if any(r['branch_mac']<.8 for r in selected if r['root_class'].startswith('ELASTIC')):
                raise ValueError('Elastic branch trajectory matching is ambiguous.')
            k_rows = k_coverage(selected,chord,[mach],table)
            coverage.extend(dict(mach=mach,level=label,epsilon=epsilon,**r) for r in k_rows)
            write_csv(diag/'flutter_reduced_frequency_coverage.csv',coverage)
            if any(r['formula_status']=='FAIL' for r in k_rows):
                raise ValueError('Reduced-frequency formula mismatch.')
            target = directory/'diagnostics' if epsilon==1e-5 else directory/'pk_tolerance_check'/'diagnostics'
            write_branch_outputs(target,selected)
            groups[epsilon]=selected
            inside = inside and all(r['coverage_status']=='PASS' for r in k_rows)
        result.nastran_run,result.nastran_runs['sol145'] = run,run
        return groups,inside
    solved,tight_solved = {},{}
    for attempt in range(3):
        covered = True
        for mach in MACHS:
            for label in levels:
                groups,inside = solve(mach,label)
                solved[mach,label] = groups[1e-5]
                tight_solved[mach,label] = groups[1e-6]
                covered = covered and inside
        if covered:
            break
        if attempt==2:
            raise ValueError('MKAERO coverage failed after two common-table expansions.')
        table = expanded_k([r for rows in list(solved.values())+list(tight_solved.values()) for r in rows],chord,table)
    for mach in MACHS:
        operating = pressures(mach)[0]
        for old_label,new_label in [('coarse','medium'),('medium','fine')]:
            old,new = solved[mach,old_label],solved[mach,new_label]
            pair = compare_modal_roots(old,new,mac_min=.95,g_absolute=1e-8,check_sign=True)
            pair += compare_responses(old,new,operating)
            comparisons.extend(dict(mach=mach,comparison=old_label+'/'+new_label,**r) for r in pair)
        for label in ('medium','fine'):
            tight = tight_solved[mach,label]
            tolerance = compare_modal_roots(solved[mach,label],tight,mac_min=.95,g_absolute=1e-8,check_sign=True)
            tolerance += compare_responses(solved[mach,label],tight,operating)
            tolerances.extend(dict(mach=mach,level=label,**r) for r in tolerance)
        relevant = [r for r in comparisons if r['mach']==mach and r['comparison']=='medium/fine']
        relevant += [r for r in tolerances if r['mach']==mach]
        passed = all(r['status']=='PASS' for r in relevant)
        values = stability_summary(solved[mach,'medium'],operating,settings.required_dynamic_pressure_factor*operating,
                                   valid=passed,elastic_validation=passed)
        if (values['mixed_mode_growth'] or values['participation_threshold_sensitive']
                or values['elastic_flutter_status']=='ELASTIC_REAL_INSTABILITY'):
            passed = False
            values = stability_summary(solved[mach,'medium'],operating,settings.required_dynamic_pressure_factor*operating,
                                       valid=False,elastic_validation=False)
        manifest['machs'].append(dict(mach=mach,status='PASS' if passed else 'FAIL',
                                      response_comparison='medium/fine',production_grid='medium'))
        points = critical_responses(solved[mach,'medium'],operating)
        entry = dict(mach=mach,mode_count=50,aero_method='dlm',aero_mesh_convergence='PASS' if passed else 'FAIL',
                     elastic_response_verified=passed,mesh_level='medium',
                     medium_quality='WARN_CHORD_RESOLUTION_AND_WAKE_ALIGNMENT',
                     **values,**response_columns(points))
        summary_rows.append(entry)
        responses.extend(dict(mach=mach,**r) for r in points)
    for name,rows in [('flutter_mesh_branch_comparison',comparisons),('flutter_mesh_tolerance_comparison',tolerances),
                      ('flutter_mesh_response_summary',summary_rows),('flutter_critical_responses',responses)]:
        files[name+'_csv'] = write_csv(diag/(name+'.csv'),rows)
    overall = all(r['status']=='PASS' for r in manifest['machs'])
    manifest.update(status='PASS' if overall else 'FAIL',f_max_hz=f_max,k_values=table,
                    production_grid='medium',fine_quality='PASS_WITH_TIP_ALIGNMENT_WARNINGS',
                    medium_quality='WARN_CHORD_RESOLUTION_AND_WAKE_ALIGNMENT')
    write_result_text(manifest_path, json.dumps(manifest,indent=2),encoding='utf-8')
    write_csv(diag/'flutter_mesh_acceptance.csv',manifest['machs'])
    write_csv(diag/'flutter_design_summary.csv',[design_summary(summary_rows)])
    training,excluded = training_rows(summary_rows,responses,inputs['structure_sha256'][:16])
    write_csv(diag/'kriging_ase_training.csv',training,fields=TRAINING_FIELDS)
    write_csv(diag/'kriging_ase_excluded.csv',excluded,fields=TRAINING_FIELDS)
    for name,digest in hashes.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Accepted medium/structural includes changed during the study.')
    stages.rows.append(dict(stage='medium_fine_mesh_acceptance',status='PASS' if overall else 'FAIL',
                            returncode='',elapsed_seconds='',error='' if overall else 'See branch and critical-response comparisons'))
    stages.write()
    stages.assert_accepted()
    return result


def run_mesh_convergence(config,*args,**kwargs):
    try:
        return _run_mesh_convergence(config,*args,**kwargs)
    except Exception as error:
        diag = config.diagnostics_dir_path
        path = diag/'flutter_mesh_manifest.json'
        if result_is_file(path):
            manifest = json.loads(read_result_text(path, encoding='utf-8'))
            manifest.update(status='FAIL',error=str(error))
            write_result_text(path, json.dumps(manifest,indent=2),encoding='utf-8')
        for name in ('kriging_ase_training.csv','kriging_ase_excluded.csv'):
            if not result_is_file(diag/name):
                write_csv(diag/name,[],fields=TRAINING_FIELDS)
        if not result_is_file(diag/'flutter_design_summary.csv'):
            write_csv(diag/'flutter_design_summary.csv',[dict(design_summary([]),detail=str(error))])
        if not result_is_file(diag/'flutter_mesh_acceptance.csv'):
            write_csv(diag/'flutter_mesh_acceptance.csv',[dict(check='mesh_validation',status='FAIL',detail=str(error))])
        raise
