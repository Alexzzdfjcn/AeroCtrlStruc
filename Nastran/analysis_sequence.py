"""Sequential solver stages and fail-closed result validation."""

from __future__ import annotations

from Nastran.output_layout import open_result, read_result_text, result_exists, result_is_file, unlink_result, write_result_text

import csv
import json
import numpy as np


def solution_order(config):
    if config.analysis_solution in {'sol103_then_sol145','sol145_aero_mesh_convergence'}:
        return [103, 145]
    if getattr(config, 'sol145_enabled', False):
        return [145]
    if config.analysis_solution == 'sol103_then_sol144':
        return [103, 144]
    return [144] if config.sol144_enabled else ([103] if config.sol103_enabled else [101])


RESULT_DIAGNOSTICS = {
    'analysis_pipeline_summary.csv', 'trim_solution_summary.csv', 'caero_mesh_convergence.csv',
    'displacement_summary.csv', 'modal_summary.csv', 'modal_component_displacement.csv',
    'modal_localization_summary.csv', 'wing_skin_bulging_summary.csv',
    'wing_box_strain_energy_summary.csv', 'elevator_internal_mode_summary.csv',
    'tail_internal_mode_summary.csv', 'fuselage_skin_bulging_summary.csv',
    'modal_effective_mass.csv', 'modal_mode_classification.csv', 'modal_acceptance.csv',
    'pynastran_performance_summary.csv', 'trim_moment_balance.csv',
    'trim_component_loads.csv', 'trim_derivatives.csv', 'trim_acceptance.csv',
    'solver_warning_summary.csv',
    'shared_structure_check.csv',
    'trim_rigid_nullspace.csv', 'trim_numerical_stability.csv',
    'trim_numerical_acceptance.csv', 'trim_solver_tolerance.csv',
    'caero_box_quality.csv', 'caero_mesh_levels.csv', 'trim_stability_derivatives.csv',
    'caero_convergence_source.csv',
    'flutter_points.csv', 'flutter_summary.csv', 'flutter_numerical_checks.csv',
    'flutter_mode_tracking.csv', 'flutter_verification.csv', 'flutter_model_summary.csv',
    'flutter_warning_summary.csv',
    'flutter_search_history.csv',
    'soft_flutter_verification.csv', 'soft_structure_invariants.csv',
    'critical_bracket_history.csv',
    'flutter_stable_vector_audit.csv',
    'flutter_v_g.png', 'flutter_v_f.png',
    'flutter_branch_migration.csv', 'flutter_g_q.png', 'flutter_f_q.png',
    'flutter_nonelastic_roots.csv',
    'flutter_damping_audit.csv', 'flutter_reduced_frequency_coverage.csv',
    'flutter_modal_truncation.csv', 'flutter_doe_admission.csv', 'flutter_doe_summary.csv',
    'flutter_parameterization_consistency.csv',
    'flutter_root_participation.csv', 'rigid_mode_purity.csv', 'flutter_support_audit.csv',
    'rigid_inactive_rotations.csv', 'flutter_basis_selection.csv',
    'flutter_rigid_elastic_comparison.csv', 'flutter_pk_tolerance_comparison.csv',
    'flutter_rigid_elastic_summary.csv', 'rigid_real_root_trajectory.csv',
    'flutter_model_invariance.csv', 'flutter_real_root_limit.csv',
    'rigid_lambda_q.png', 'rigid_participation_q.png',
    'flutter_mesh_manifest.json', 'flutter_mesh_levels.csv', 'flutter_caero_quality.csv',
    'flutter_wake_alignment.csv', 'flutter_mesh_invariance.csv', 'flutter_mesh_acceptance.csv',
    'flutter_mesh_branch_comparison.csv', 'flutter_mesh_tolerance_comparison.csv',
    'flutter_mesh_response_summary.csv', 'flutter_critical_responses.csv',
    'flutter_design_summary.csv', 'kriging_ase_training.csv', 'kriging_ase_excluded.csv',
    'flutter_pk_subcase_map.csv',
}


def remove_obsolete_gui_files(output_dir):
    root = output_dir.resolve()
    for name in ('main_sol144_gui.bdf', 'structure_model_gui.bdf'):
        path = root / name
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError(f'Unsafe obsolete GUI output path: {path}')
        unlink_result(path, missing_ok=True)


def prepare_latest_diagnostics(config):
    root = config.diagnostics_dir_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / 'managed_diagnostics.json'
    names = set(RESULT_DIAGNOSTICS)
    if result_exists(manifest):
        names.update(json.loads(read_result_text(manifest, encoding='utf-8')))
    for name in names:
        path = root / name
        if path.resolve().parent != root or path.is_symlink():
            raise ValueError(f'Unsafe managed diagnostic path: {path}')
        unlink_result(path, missing_ok=True)


def register_diagnostics(config, files):
    root = config.diagnostics_dir_path.resolve()
    names = RESULT_DIAGNOSTICS | {p.name for p in files.values()
                                 if p.resolve().parent == root and p.suffix == '.csv'}
    manifest = root / 'managed_diagnostics.json'
    if result_exists(manifest):
        names.update(json.loads(read_result_text(manifest, encoding='utf-8')))
    write_result_text(root / 'managed_diagnostics.json', json.dumps(sorted(names)), encoding='utf-8')


def record_pipeline_failure(config, error):
    path = config.diagnostics_dir_path / 'analysis_pipeline_summary.csv'
    stages = SolverStages(config, None)
    if result_exists(path):
        with open_result(path, encoding='utf-8', newline='') as f:
            stages.rows = list(csv.DictReader(f))
    if not any(row['status'] == 'FAIL' for row in stages.rows):
        stages.rows.append({'stage': 'generation_or_postprocessing', 'status': 'FAIL',
                            'returncode': '', 'elapsed_seconds': '', 'error': str(error)})
        stages.write()


def validate_solver_op2(run_result, solution, config):
    from pyNastran.op2.op2 import read_op2
    path = run_result.output_files.get('op2')
    if path is None or not result_is_file(path):
        raise ValueError(f'SOL{solution} did not produce its current OP2.')
    op2 = read_op2(str(path), debug=False, build_dataframe=False)
    if solution == 103:
        if not op2.eigenvectors:
            raise ValueError('SOL103 OP2 contains no eigenvectors.')
        if getattr(config, 'shell_wingbox_generation_enabled', False):
            from pyNastran.bdf.bdf import read_bdf
            from Nastran.flutter_search import read_modal_eigenvalues_f06
            from Nastran.sol103_shell_wingbox import classify_modes, rigid_residuals
            from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
            if len(op2.eigenvectors) != 1:
                raise ValueError('SOL103 physical eigenvectors are ambiguous.')
            table = next(iter(op2.eigenvectors.values()))
            model = read_bdf(config.output_dir_path/'main_sol103.bdf', xref=False, debug=False)
            rows, _ = classify_modes(read_modal_eigenvalues_f06(config.output_dir_path/'main_sol103.f06'),
                                     model, table, 'generated_shell_wingbox', config.output_dir_path/'main_sol103.f06')
            residuals, vectors = rigid_residuals(model, table)
            physical = identify_physical_rigid_modes(rows, residuals, vectors)
            if (physical['status'] != 'PASS' or len(rows) != 50
                    or any(abs(row['generalized_mass']-1.) > 1e-5 for row in rows)):
                raise ValueError(f'SOL103 physical free-free modal check failed: {physical}.')
            return
        frequencies = np.asarray(next(iter(op2.eigenvectors.values())).mode_cycles)
        rigid = np.abs(frequencies) <= 1e-3
        if int(rigid.sum()) != 6 or not np.all(rigid[:6]):
            raise ValueError(f'SOL103 rigid-mode count/order is invalid: {int(rigid.sum())}.')
        first = float(frequencies[6])
        if first < config.modal_min_first_elastic_hz:
            raise ValueError(f'SOL103 first elastic frequency is too low: {first:g} Hz.')
        reference = config.sol103_reference_first_elastic_hz
        if reference > 0 and abs(first / reference - 1) > .01:
            raise ValueError(f'SOL103 first elastic frequency changed by more than 1%: {first:g} Hz.')
    elif solution == 144 and not op2.displacements:
        raise ValueError('SOL144 OP2 contains no static displacements.')


class SolverStages:
    def __init__(self, config, runner):
        self.config = config
        self.runner = runner
        self.rows = []
        self.path = config.diagnostics_dir_path / 'analysis_pipeline_summary.csv'

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open_result(self.path, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['stage', 'status', 'returncode', 'elapsed_seconds', 'error'])
            writer.writeheader()
            writer.writerows(self.rows)

    def run(self, solution, *, stage=None, output_dir=None):
        row = {'stage': stage or f'sol{solution}', 'status': 'RUNNING',
               'returncode': '', 'elapsed_seconds': '', 'error': ''}
        self.rows.append(row)
        self.write()
        try:
            result = self.runner(output_dir or self.config.output_dir_path, self.config,
                                 bdf_filename=f'main_sol{solution}.bdf')
            row.update(returncode=result.returncode, elapsed_seconds=result.elapsed_seconds)
            if result.returncode != 0 or result.has_fatal or result.timed_out:
                raise ValueError(f'SOL{solution} did not complete successfully.')
            validate_solver_op2(result, solution, self.config)
            if solution == 144 and getattr(self.config, 'aerodynamic_source', '') == 'caero_dlm':
                from Nastran.trim_diagnostics import write_numerical_audit
                _, checks = write_numerical_audit(result.output_files['f06'], self.config)
                failed = [c['check'] for c in checks if c['status'] == 'FAIL']
                if failed:
                    raise ValueError('SOL144 numerical validation failed: ' + ', '.join(failed))
        except Exception as exc:
            row.update(status='FAIL', error=str(exc))
            self.write()
            raise
        row['status'] = 'PASS'
        self.write()
        return result

    def record_checks(self, stage, csv_path):
        with open_result(csv_path, encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        failed = [r for r in rows if r.get('status') not in {'PASS', 'RISK'}]
        self.rows.append({'stage':stage, 'status':'FAIL' if failed else 'PASS',
                          'returncode':'', 'elapsed_seconds':'',
                          'error':'; '.join(str(r.get('check',r.get('label',''))) for r in failed)})
        self.write()

    def assert_accepted(self):
        failed = [r['stage'] for r in self.rows if r['status'] != 'PASS']
        if failed:
            raise ValueError('Analysis acceptance failed: ' + ', '.join(failed)
                             + '. Latest solver results are retained for diagnosis.')


def write_shared_structure_check(config, generated_files):
    import hashlib
    files = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf')
    decks = [read_result_text(generated_files[key], encoding='utf-8')
             for key in ('main_sol103', 'main_sol144')]
    rows = []
    for name in files:
        if not all(f"INCLUDE '{name}'" in text for text in decks):
            raise ValueError('SOL103 and SOL144 do not share the same structural includes.')
        content = (config.output_dir_path/name).read_bytes()
        rows.append({'include':name, 'sha256':hashlib.sha256(content).hexdigest(),
                     'sol103_include':True,'sol144_include':True,'status':'PASS'})
    path = config.diagnostics_dir_path/'shared_structure_check.csv'
    with open_result(path, 'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return path
