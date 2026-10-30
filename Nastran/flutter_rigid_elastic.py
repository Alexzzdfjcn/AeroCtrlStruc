"""Separate elastic flutter evidence from free-flight rigid-body roots."""

from __future__ import annotations

from Nastran.output_layout import copy_result, plot_path, result_is_file

import copy
import hashlib
import math
import shutil

import numpy as np

from Nastran.flutter_density import compare_modal_roots, write_pressure_deck
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import (ModalProjector, branch_diagnostics, damping_audit,
    expanded_k, k_coverage, matched_crossings, numerical_audit, read_f06_roots,
    read_modal_eigenvalues_f06, root_class, stability_summary, track_branches, write_branch_outputs)


PRESSURE_FRACTIONS = (.01, .02, .05, .10, .20, .35, .50, .75, 1., 1.25, 1.5, 2., 2.5)
INCLUDES = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf', 'caero_flutter_model.bdf')


def rigid_basis_audit(model, basis, normal_modes):
    ids = np.asarray(basis.node_gridtype[:, 0], dtype=int)
    xyz = np.array([model.nodes[int(n)].xyz for n in ids])
    if any(model.nodes[int(n)].cd != 0 for n in ids):
        raise ValueError('Rigid purity audit requires eigenvectors transformed to global coordinates.')
    physical = {n for e in model.elements.values() for n in e.node_ids if n is not None}
    mass_nodes = {n for e in model.masses.values() for n in e.node_ids if n is not None}
    translation_only = {e.refgrid for e in model.rigid_elements.values()
                        if e.type == 'RBE3' and str(e.refc) == '123'}
    ignored = translation_only - physical - mass_nodes
    active = np.array([n not in ignored for n in ids])
    center, size = xyz.mean(axis=0), float(np.ptp(xyz, axis=0).max())
    motion = np.zeros((len(ids), 3, 6))
    motion[:, :, :3] = np.eye(3)[None, :, :]
    for j in range(3):
        motion[:, :, 3+j] = np.cross(np.broadcast_to(np.eye(3)[j], xyz.shape), xyz-center)
    motion = motion.reshape(-1, 6)
    indices = [i for i, m in enumerate(basis.modes) if normal_modes[int(m)]['frequency_hz'] <= .001]
    rows = []
    translations = []
    for i in indices:
        u, theta = basis.data[i, :, :3].reshape(-1), basis.data[i, :, 3:]
        coefficients = np.linalg.lstsq(motion, u, rcond=None)[0]
        trans_residual = np.linalg.norm(u-motion@coefficients)/np.linalg.norm(u)
        rotation_scale = max(np.linalg.norm(theta[active]), np.linalg.norm(u)/size)
        rot_residual = np.linalg.norm(theta[active]-coefficients[3:])/rotation_scale
        number = int(basis.modes[i])
        rows.append(dict(**normal_modes[number],
                         translation_residual=float(trans_residual),
                         active_rotation_residual=float(rot_residual),
                         excluded_massless_reference_rotations=len(ignored)*3,
                         status='PASS' if trans_residual <= 1e-5 and rot_residual <= 1e-3 else 'FAIL'))
        translations.append(u)
    rank = np.linalg.matrix_rank(np.asarray(translations).T) if translations else 0
    rows.append(dict(mode='RIGID_SUBSPACE', count=len(indices), rank=rank,
                     status='PASS' if len(indices)==6 and indices==list(range(6)) and rank==6 else 'FAIL'))
    supports = [dict(item='SUPORT', count=len(model.suport)),
                dict(item='SUPORT1', count=len(model.suport1)),
                dict(item='SPC', count=sum(len(v) for v in model.spcs.values())),
                dict(item='MPC', count=sum(len(v) for v in model.mpcs.values())),
                dict(item='RBE', count=len(model.rigid_elements)),
                dict(item='GRID_PS', count=sum(bool(n.ps) for n in model.nodes.values()))]
    for row in supports:
        row['status'] = 'RECORDED'
    exclusions = [dict(node=int(n), components='456', reason='RBE3-123 reference; no material element or mass')
                  for n in sorted(ignored)]
    return rows, supports, exclusions


def compare_rigid_elastic_roots(full, reduced):
    checks = compare_modal_roots(full, reduced)
    for row in checks:
        if 'old_mode' in row:
            row['full_mode'], row['elastic_only_mode'] = row['old_mode'], row['new_mode']
            same_sign = (row['old_growth']*row['new_growth']>0 and
                         row['old_g']*row['new_g']>0)
            row['growth_sign_consistent'] = same_sign
            if not same_sign:
                row['status'] = 'FAIL'
    for q in sorted({r['dynamic_pressure_pa'] for r in full}):
        a = [r for r in full if r['dynamic_pressure_pa']==q]
        b = [r for r in reduced if r['dynamic_pressure_pa']==q]
        checks.append(dict(q=q, check='basis_root_counts', full_count=len(a), elastic_only_count=len(b),
                           status='PASS' if len(a)==50 and len(b)==44 else 'FAIL'))
        checks.append(dict(q=q, check='same_44_elastic_modes',
                           status='PASS' if all(r['modal_numbers']==';'.join(str(n) for n in range(7,51))
                                                for r in b) else 'FAIL'))
    return checks


def pressure_refinement(rows, budget=32):
    tracked, ambiguous = track_branches(rows)
    points = sorted({r['dynamic_pressure_pa'] for r in tracked})
    additions = sorted({(a+b)/2 for a,b in ambiguous} - set(points))
    if len(points)+len(additions)>budget:
        return tracked, [], False
    return tracked, additions, not bool(ambiguous)


def write_rigid_trajectory(path, rows, normal_modes):
    real = [r for r in branch_diagnostics(rows) if r['root_type']=='real']
    residual_scale = math.sqrt(max(abs(m['eigenvalue']) for m in normal_modes.values()
                                   if m['frequency_hz']<=.001))
    for row in real:
        row.update(rigid_eigenvalue_residual_scale_per_s=residual_scale,
                   growth_to_residual_scale=abs(row['eigenvalue_real'])/residual_scale,
                   physical_interpretation='Rigid participation is not proof of a numerical artifact')
    write_csv(path/'rigid_real_root_trajectory.csv', real)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name, column, ylabel in [('rigid_lambda_q.png','eigenvalue_real','Growth rate (1/s)'),
                                 ('rigid_participation_q.png','P_RB','Rigid modal participation')]:
        fig, ax = plt.subplots(figsize=(9,5))
        for branch in sorted({r['matched_branch_id'] for r in real}):
            values = [r for r in real if r['matched_branch_id']==branch]
            ax.plot([r['dynamic_pressure_pa']/1000 for r in values],
                    [r[column] for r in values],'.-',label=f'Branch {branch}')
        ax.set(xlabel='Dynamic pressure (kPa)',ylabel=ylabel)
        ax.grid(True,alpha=.3)
        if real:
            ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path(path/name),dpi=150)
        plt.close(fig)


def run_rigid_elastic_validation(config, result, base, settings, mesh, caero, hashes, *, run_requested):
    from cpylog import SimpleLogger
    from pyNastran.bdf.bdf import read_bdf
    from pyNastran.op2.op2 import read_op2
    from Nastran.analysis_sequence import SolverStages, prepare_latest_diagnostics
    from Nastran.case_control import write_main_sol103
    from Nastran.modal_diagnostics import write_modal_result_csvs
    from Nastran.runner import run_nastran

    root, diag, files = config.output_dir_path, config.diagnostics_dir_path, result.generated_files
    baseline = []
    for name, digest in hashes.items():
        official = root.parent/name
        same = result_is_file(official) and hashlib.sha256(official.read_bytes()).hexdigest()==digest
        baseline.append(dict(include=name,sha256=digest,formal_model_sha256=
                             hashlib.sha256(official.read_bytes()).hexdigest() if result_is_file(official) else '',
                             status='PASS' if same else 'FAIL' if result_is_file(official) else 'NOT_AVAILABLE'))
    write_csv(diag/'flutter_model_invariance.csv',baseline)
    if any(r['status']=='FAIL' for r in baseline):
        raise ValueError('Validation model differs from the accepted model includes; no solver was run.')
    machs = settings.doe_machs or [.6,.8,.9,.95]
    chord = caero.aeros_reference_values[0]
    pressures = lambda mach: [.5*settings.density*(mach*settings.sound_speed_m_s)**2*f
                             for f in PRESSURE_FRACTIONS]
    table = np.geomspace(1e-5,max(1.,1.2*math.pi*200*chord/(min(machs)*settings.sound_speed_m_s)),
                        settings.reduced_frequency_count).tolist()
    for mach in machs:
        for label, excluded in [('full_basis',False),('elastic_only',True)]:
            directory = root/f'mach_{mach:.2f}'.replace('.','_')/label
            directory.mkdir(parents=True,exist_ok=True)
            for name in INCLUDES:
                copy_result(root/name,directory/name)
            write_pressure_deck(config,settings,directory,mach,50,pressures(mach),table,1e-5,
                                exclude_rigid=excluded,imethod='TCUB')
    if not run_requested:
        return result
    stages = SolverStages(config,run_nastran)
    variant = copy.deepcopy(base)
    variant.sol103_num_modes = 50
    write_main_sol103(variant,files['main_sol103'],'structure_model_modal.bdf',
                     'surface_beam_modal_coupling.bdf','structure_constraints.bdf')
    modal_run = stages.run(103,stage='sol103_rigid_elastic_common_50')
    result.nastran_runs['sol103'] = modal_run
    summary, components = write_modal_result_csvs(modal_run.output_files['op2'],mesh,
                        result.equivalent_beam_model,variant,diag)
    files['modal_summary_csv'], files['modal_component_displacement_csv'] = summary, components
    model = read_bdf(str(root/'main_sol103.bdf'),xref=False,debug=False,log=SimpleLogger(level='error'))
    modal = read_op2(str(modal_run.output_files['op2']),debug=False,include_results=['eigenvectors'],
                    log=SimpleLogger(level='error'))
    basis = next(v for v in modal.eigenvectors.values() if not np.iscomplexobj(v.data))
    normal_modes = read_modal_eigenvalues_f06(modal_run.output_files['f06'])
    purity, supports, exclusions = rigid_basis_audit(model,basis,normal_modes)
    write_csv(diag/'rigid_mode_purity.csv',purity)
    stages.record_checks('six_rigid_mode_purity',diag/'rigid_mode_purity.csv')
    write_csv(diag/'flutter_support_audit.csv',supports)
    write_csv(diag/'rigid_inactive_rotations.csv',exclusions)
    damping = damping_audit(model)
    write_csv(diag/'flutter_damping_audit.csv',damping)
    if any(r['status']=='FAIL' for r in purity+damping):
        raise ValueError('Rigid-basis purity or zero-damping audit failed; SOL145 was not run.')
    del model, modal, basis
    projector = ModalProjector(modal_run.output_files['op2'])
    table = np.geomspace(1e-5,max(1.,1.2*math.pi*max(projector.frequencies)*chord/
                                 (min(machs)*settings.sound_speed_m_s)),
                        settings.reduced_frequency_count).tolist()
    summaries, comparison_rows, tolerance_rows, selection_rows = [], [], [], []
    coverage_rows, numerical_rows = [], []
    for mach in machs:
        operating = .5*settings.density*(mach*settings.sound_speed_m_s)**2
        required = settings.required_dynamic_pressure_factor*operating
        directories = {excluded:root/f'mach_{mach:.2f}'.replace('.','_')/label
                       for label,excluded in [('full_basis',False),('elastic_only',True)]}
        for directory in directories.values():
            diagnostic_config = copy.deepcopy(config)
            diagnostic_config.output_dir = str(directory)
            prepare_latest_diagnostics(diagnostic_config)
        def solve(excluded, qs, epsilon, *, tolerance_check=False):
            directory = directories[excluded]
            if tolerance_check:
                directory = directory/'pk_tolerance_check'
                directory.mkdir(exist_ok=True)
                for name in INCLUDES:
                    copy_result(root/name,directory/name)
                diagnostic_config = copy.deepcopy(config)
                diagnostic_config.output_dir = str(directory)
                prepare_latest_diagnostics(diagnostic_config)
            _, point_map = write_pressure_deck(config,settings,directory,mach,50,qs,table,epsilon,
                                               exclude_rigid=excluded,imethod='TCUB')
            label = 'elastic_only' if excluded else 'full_basis'
            print(f'Rigid/elastic validation: Ma={mach:g}, {label}, {len(qs)} q points, EPS={epsilon:g}',flush=True)
            run = stages.run(145,stage=f'sol145_ma_{mach:g}_{label}_{len(qs)}q_eps_{epsilon:g}',
                             output_dir=directory)
            rows = read_f06_roots(run.output_files['f06'],settings.density,points=point_map)
            checks = numerical_audit(run.output_files['f06'],rows,44 if excluded else 50)
            numerical_rows.extend(dict(mach=mach,basis=label,epsilon=epsilon,**r) for r in checks)
            write_csv(diag/'flutter_numerical_checks.csv',numerical_rows)
            if any(r['status']=='FAIL' for r in checks):
                raise ValueError('SOL145 rigid/elastic numerical validation failed.')
            rows = projector.subset(50,exclude_rigid=excluded).attach(run.output_files['op2'],rows)
            selection_rows.append(dict(mach=mach,basis=label,extracted=50,selected=44 if excluded else 50,
                selected_modes=rows[0]['modal_numbers'],native_coordinate_count=44 if excluded else 50,
                status='PASS'))
            write_csv(diag/'flutter_basis_selection.csv',selection_rows)
            coverage = k_coverage(rows,chord,[mach],table)
            coverage_rows.extend(dict(mach=mach,basis=label,epsilon=epsilon,**r) for r in coverage)
            write_csv(diag/'flutter_reduced_frequency_coverage.csv',coverage_rows)
            real_limits = [dict(subcase=r['subcase'],branch=r['branch'],q=r['dynamic_pressure_pa'],
                                eigenvalue_real=r['eigenvalue_real'],k_printed=r['printed_reduced_frequency'],
                                k_limit=0.,minimum_positive_table_k=min(table),
                                treatment='Zero-frequency real-root limit; no artificial positive k',
                                status='PASS' if abs(r['printed_reduced_frequency'])<=5.1e-5 else 'FAIL')
                           for r in rows if r['root_type']=='real']
            write_csv(directory/'diagnostics'/'flutter_real_root_limit.csv',real_limits)
            if any(r['status']=='FAIL' for r in real_limits):
                raise ValueError('A real root has a nonzero printed reduced-frequency limit.')
            if any(c['formula_status']=='FAIL' for c in coverage):
                raise ValueError('Printed k differs from the physical reduced frequency.')
            result.nastran_run, result.nastran_runs['sol145'] = run, run
            return rows, all(c['coverage_status']=='PASS' for c in coverage)
        try:
            qs, expansions = pressures(mach), 0
            matched = False
            while True:
                full, coverage_full = solve(False,qs,1e-5)
                reduced, coverage_reduced = solve(True,qs,1e-5)
                if not (coverage_full and coverage_reduced):
                    if expansions>=2:
                        raise ValueError('MKAERO coverage incomplete after two expansions.')
                    table = expanded_k(full+reduced,chord,table)
                    expansions += 1
                    continue
                full, extra_full, full_ok = pressure_refinement(full)
                reduced, extra_reduced, reduced_ok = pressure_refinement(reduced)
                matched = full_ok and reduced_ok
                if matched:
                    break
                additions = sorted(set(extra_full+extra_reduced)-set(qs))
                if not additions or len(qs)+len(additions)>32:
                    break
                qs = sorted(set(qs+additions))
            before_full, before_reduced = full, reduced
            critical_q = max((r for r in full if root_class(r)=='ELASTIC_COMPLEX'),
                             key=lambda r:r['nastran_damping_g'])['dynamic_pressure_pa']
            tight_qs = sorted({qs[0],operating,required,qs[-1],critical_q})
            tight_full, covered_full = solve(False,tight_qs,1e-6,tolerance_check=True)
            tight_reduced, covered_reduced = solve(True,tight_qs,1e-6,tolerance_check=True)
            comparison = compare_rigid_elastic_roots(full,reduced)
            comparison += compare_rigid_elastic_roots(tight_full,tight_reduced)
            tolerance = (compare_modal_roots([r for r in before_full if r['dynamic_pressure_pa'] in tight_qs],tight_full)
                         +compare_modal_roots([r for r in before_reduced if r['dynamic_pressure_pa'] in tight_qs],tight_reduced))
            for r in tolerance:
                if 'frequency_relative_difference' in r:
                    same_sign = r['old_growth']*r['new_growth']>0 and r['old_g']*r['new_g']>0
                    r['growth_sign_consistent'] = same_sign
                    if not same_sign:
                        r['status'] = 'FAIL'
            comparison_rows.extend(dict(mach=mach,**r) for r in comparison)
            tolerance_rows.extend(dict(mach=mach,**r) for r in tolerance)
            write_csv(diag/'flutter_rigid_elastic_comparison.csv',comparison_rows)
            write_csv(diag/'flutter_pk_tolerance_comparison.csv',tolerance_rows)
            passed = (matched and covered_full and covered_reduced and
                      all(r['status']=='PASS' for r in comparison+tolerance))
            critical = matched_crossings(full)
            values = stability_summary(full,operating,required,critical[0] if critical else None,
                                       valid=passed,elastic_validation=passed)
            for directory, rows in [(directories[False],full),(directories[True],reduced)]:
                write_branch_outputs(directory/'diagnostics',rows)
                write_csv(directory/'diagnostics'/'flutter_points.csv',branch_diagnostics(rows))
            write_rigid_trajectory(directories[False]/'diagnostics',full,normal_modes)
            write_csv(directories[False]/'diagnostics'/'flutter_summary.csv',[values])
            entry=dict(mach=mach,mode_count=50,elastic_mode_count=44,
                       acceptance_status='PASS' if passed and values['elastic_flutter_status']
                                         in {'RIGHT_CENSORED','FOUND'} else 'FAIL',
                       basis_comparison='PASS' if passed else 'FAIL',
                       root_tracking='PASS' if matched else 'FAIL',
                       pressure_parameterization='fixed_mach_density_ratio',
                       pk_interpolation='TCUB',
                       aero_mesh_convergence='NOT_EVALUATED',**values)
        except Exception as error:
            entry=dict(mach=mach,acceptance_status='FAIL',basis_comparison='FAIL',elastic_flutter_status='UNVERIFIED',
                       rigid_body_status='UNVERIFIED',mixed_mode_flag='',qf_elastic_lower_bound='',
                       q_f='',error=str(error))
            print(f'Mach {mach:g} validation failed: {error}',flush=True)
        for name,digest in hashes.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Accepted model include changed during validation.')
        summaries.append(entry)
        stages.rows.append(dict(stage=f'rigid_elastic_acceptance_ma_{mach:g}',
                                status=entry['acceptance_status'],returncode='',elapsed_seconds='',
                                error=entry.get('error','') or
                                      ('' if entry['acceptance_status']=='PASS' else
                                       'Elastic-bound validation failed; see per-Mach comparison diagnostics.')))
        stages.write()
        write_csv(diag/'flutter_rigid_elastic_summary.csv',summaries)
    files['flutter_rigid_elastic_summary_csv'] = diag/'flutter_rigid_elastic_summary.csv'
    files['rigid_mode_purity_csv'] = diag/'rigid_mode_purity.csv'
    files['flutter_rigid_elastic_comparison_csv'] = diag/'flutter_rigid_elastic_comparison.csv'
    stages.assert_accepted()
    return result
