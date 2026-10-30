"""Native, four-level material-stiffness sensitivity of the repaired MA37."""

from __future__ import annotations

import copy
import csv
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from Nastran.aerodynamic_twist import extract_twist, prepare_sections, twist_metrics
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.output_layout import describe_task_directory, output_entry, write_result_text
from Nastran.shell_overlap_repair import repair_overlaps
from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, plot_modes, rigid_residuals
from Nastran.sol144_ma4 import FLIGHT, comparison_rows
from Nastran.sol144_shell_wingbox import aerodynamic_meshes, describe_modes, displacement_summary
from Nastran.structure_native import (_connection_rows_accepted, _native_job, _op2,
                                      _write_modal, native_mass_properties_f06)
from Nastran.structure_sections import _connection_audit, _model_mass
from Nastran.structure_trim import _read_structure, _solve_job, derivative_contributions, prepare_job, read_native_trim
from Nastran.wingbox_stiffness import clean_model, source_data, table_for, write_rows


LABEL = 'SHELL_WINGBOX_STIFFNESS_SENSITIVITY'
VARIANTS = (('E_1p00', 1.), ('E_0p50', .5), ('E_0p75', .75), ('E_1p25', 1.25))
TRIM_CASES = (('mesh_7296', 7296, 1e-8), ('mesh_29184', 29184, 1e-8), ('tolerance_1e-9', 29184, 1e-9))
TABLES = ('shell_repair_summary.csv', 'modal_frequencies.csv', 'stiffness_sensitivity_summary.csv',
          'sol144_aerodynamic_coefficients.csv', 'sol144_aerodynamic_forces.csv',
          'elastic_increment_contributions.csv', 'spanwise_aerodynamic_twist.csv',
          'numerical_comparison.csv', 'repaired_element_roles.csv')
FIGURES = ('shell_repair_comparison.png', 'modal_stiffness_scaling.png',
           'trim_stiffness_sensitivity.png', 'spanwise_aerodynamic_twist.png',
           'spanwise_front_rear_displacements.png', 'elastic_increment_contributions.png')


def scale_moduli(model, ratio):
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('A positive finite material stiffness ratio is required.')
    current = clean_model(model)
    for mat in current.materials.values():
        if mat.type != 'MAT1':
            raise ValueError('This sensitivity requires the current isotropic MAT1 structure.')
        mat.e *= ratio
        mat.g *= ratio
    return current


def modal_scaling(rows):
    baseline = sorted((r for r in rows if r['variant'] == 'E_1p00' and r['classification'] == 'ELASTIC'),
                      key=lambda r: r['frequency_hz'])
    for variant, ratio in VARIANTS:
        current = sorted((r for r in rows if r['variant'] == variant and r['classification'] == 'ELASTIC'),
                         key=lambda r: r['frequency_hz'])
        for index, row in enumerate(current):
            row['stiffness_ratio'] = ratio
            row['elastic_order'] = index+1
            if index < len(baseline):
                expected = baseline[index]['frequency_hz']*np.sqrt(ratio)
                row.update(expected_scaled_frequency_hz=expected,
                           scaling_relative_error=row['frequency_hz']/expected-1.)


def identify_physical_rigid_modes(rows, residuals, vectors):
    """Keep printed offsets; require a complete, separated six-dimensional span."""
    indices = [i for i, value in enumerate(residuals) if value < 1e-4]
    elastic = [abs(r['frequency_hz']) for i, r in enumerate(rows) if i not in indices]
    ratio = max((abs(rows[i]['frequency_hz']) for i in indices), default=np.inf)/max(min(elastic, default=0.), 1e-30)
    rank = np.linalg.matrix_rank(vectors[indices], tol=1e-8*np.linalg.norm(vectors[indices])) if indices else 0
    if len(indices) == rank == 6 and ratio < .01:
        for i in indices:
            rows[i].update(classification='RIGID_BODY',
                rigid_identification='GEOMETRIC_FIT_RANK_AND_SPECTRAL_SEPARATION',
                rigid_frequency_exceeds_legacy_cutoff=abs(rows[i]['frequency_hz']) > 1e-3,
                rigid_to_elastic_frequency_ratio=ratio)
    counts = Counter(r['classification'] for r in rows)
    good = (len(indices) == rank == counts['RIGID_BODY'] == 6 and ratio < .01
            and counts['ELASTIC'] >= 44 and not counts['NEAR_ZERO_ELASTIC_OR_MECHANISM']
            and not counts['NEGATIVE_ELASTIC_EIGENVALUE'])
    return dict(status='PASS' if good else 'MODAL_ANOMALIES', mode_counts=dict(counts),
                rigid_motion_rank=int(rank), rigid_to_elastic_frequency_ratio=ratio)


def prepare_modal_input(directory, model, run_requested):
    """Reuse only unchanged, fresh, normally completed native modal evidence."""
    if not run_requested:
        _write_modal(directory, model)
        return False
    with tempfile.TemporaryDirectory(prefix='.input_compare_', dir=directory) as temporary:
        prepared = Path(temporary).resolve()
        if not prepared.is_relative_to(directory.resolve()):
            raise ValueError('Modal input comparison escaped its case directory.')
        _write_modal(prepared, model)
        names = ('structure.bdf', 'main_sol103.bdf')
        same = all((directory/n).is_file() and (directory/n).read_bytes() == (prepared/n).read_bytes() for n in names)
        native = [directory/f'main_sol103.{s}' for s in ('f06', 'f04', 'log', 'op2')]
        fresh = same and all(p.is_file() and p.stat().st_size and p.stat().st_mtime_ns >=
                    max((directory/n).stat().st_mtime_ns for n in names) for p in native)
        if fresh:
            texts = [p.read_text(errors='replace') for p in native[:3]]
            from Nastran.structure_native import solver_messages
            messages = [row for p in native[:3] for row in solver_messages(p)]
            if ('END OF JOB' in texts[0] and re.search(r'Analysis complete\s+0', texts[2])
                    and not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages)):
                return True
        for name in names:
            shutil.copyfile(prepared/name, directory/name)
    return False


def solve_modal(config, model, directory, variant, run_requested):
    directory.mkdir(parents=True, exist_ok=True)
    reused = prepare_modal_input(directory, model, run_requested)
    state = (dict(status='PASS', solution=103, directory=str(directory.resolve()), reused_native=True)
             if reused else _native_job(directory, config, 103, run_requested))
    if not run_requested:
        return state, [], None
    if state['status'] != 'PASS':
        raise ValueError(state.get('reason', 'Native SOL103 failed.'))
    checked, rows, table = read_native_modal(model, directory, variant)
    state.update(checked)
    return state, rows, table


def read_native_modal(model, directory, variant, *, structure_path=None):
    """Recheck a completed modal case; never generate inputs or start a solver."""
    from Nastran.structure_native import solver_messages
    paths = [directory/f'main_sol103.{suffix}' for suffix in ('f06', 'f04', 'log', 'op2')]
    inputs = [Path(structure_path) if structure_path is not None else directory/'structure.bdf', directory/'main_sol103.bdf']
    if any(not p.is_file() or not p.stat().st_size for p in (*inputs, *paths)):
        raise ValueError('Native SOL103 input / output coverage is incomplete.')
    if min(p.stat().st_mtime_ns for p in paths) < max(p.stat().st_mtime_ns for p in inputs):
        raise ValueError('Native SOL103 outputs predate the current inputs.')
    text, _, log = [p.read_text(errors='replace') for p in paths[:3]]
    messages = [r for p in paths[:3] for r in solver_messages(p)]
    if ('END OF JOB' not in text or not re.search(r'Analysis complete\s+0', log)
            or any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages)):
        raise ValueError('Native SOL103 completion / solver messages are unconfirmed.')
    mass = _model_mass(model)
    native = native_mass_properties_f06(directory/'main_sol103.f06')
    if any(r['status'] != 'PASS' for r in mass_checks(mass, native, variant)):
        raise ValueError('Native modal mass, CG or inertia differs from material integration.')
    output = _op2(directory/'main_sol103.op2', ['eigenvectors'])
    if len(output.eigenvectors) != 1:
        raise ValueError('SOL103 has missing or ambiguous native eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    if {int(n) for n, kind in table.node_gridtype if int(kind) == 1} != set(model.nodes):
        raise ValueError('Native modal GRID identities differ from the repaired structure.')
    rows, _ = classify_modes(read_modal_eigenvalues_f06(directory/'main_sol103.f06'),
                                model, table, variant, directory/'main_sol103.f06')
    residuals, vectors = rigid_residuals(model, table)
    check = identify_physical_rigid_modes(rows, residuals, vectors)
    if check['status'] != 'PASS':
        raise ValueError(f'Native modal anomalies: {check}')
    describe_modes(model, table, rows)
    return dict(status='PASS', solution=103, directory=str(directory.resolve()),
                modal_check=check, native_mass_properties=native), rows, table


def tagged(rows, variant, ratio, case):
    return [dict(row, variant=variant, stiffness_ratio=ratio, case=case) for row in rows]


def summarize_trim(case, model, mesh, twist, variant, ratio, name):
    displacement = displacement_summary(case, model, mesh)
    coeff = {(r['coordinate_system'], r['coefficient']): r for r in case['coefficients']}
    total = next(r for r in case['loads'] if r['monitor'] == 'TOTAL' and r['quantity'] == 'FZ')
    checks = {r['check']: r for r in case['checks']}
    return dict(variant=variant, stiffness_ratio=ratio, case=name, status='NATIVE_COMPLETE',
        mass_kg=case['balance']['mass_kg'], elev_deg=float(case['trim']['ELEV']['value_deg']),
        normal_load_factor=float(case['trim']['URDD3']['normal_load_factor']),
        max_load_epsilon=checks['static_aeroelastic_equation_residual']['value'],
        aeroelastic_relative_residual=checks['requested_iteration_tolerance']['value'],
        rigid_CL=coeff['WIND', 'CL']['rigid'], elastic_increment_CL=coeff['WIND', 'CL']['elastic_increment'],
        elastic_total_CL=coeff['WIND', 'CL']['elastic_total'],
        rigid_CMY=coeff['BODY', 'CMY']['rigid'], elastic_increment_CMY=coeff['BODY', 'CMY']['elastic_increment'],
        elastic_total_CMY=coeff['BODY', 'CMY']['elastic_total'],
        rigid_FZ_N=total['rigid'], elastic_increment_FZ_N=total['elastic_increment'], elastic_total_FZ_N=total['elastic_total'],
        **{k: v for k, v in displacement.items() if k not in ('case',)}, **twist_metrics(twist))


def compare_twist(before, after, variant, kind):
    rows = []
    left = {(r['side'], r['chord_definition'], round(r['y_m'], 7)): r for r in before}
    right = {(r['side'], r['chord_definition'], round(r['y_m'], 7)): r for r in after}
    if set(left) != set(right):
        raise ValueError('Twist comparison uses inconsistent physical sampling sections.')
    for key in left:
        for field in ('relative_twist_deg', 'rear_minus_front_uz_m', 'relative_section_heave_m'):
            a, b = left[key][field], right[key][field]
            rows.append(dict(variant=variant, comparison=kind, side=key[0], chord_definition=key[1],
                y_m=left[key]['y_m'], label=field, baseline_value=a, refined_value=b,
                absolute_difference=abs(b-a), units='deg' if field.endswith('_deg') else 'm',
                criterion='ABSOLUTE_CHANGE_REPORTED', status='REPORTED'))
    return rows


def _write_progress(root, summary):
    write_result_text(root/'analysis_summary.json', json.dumps(summary, ensure_ascii=False,
        indent=2, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)), encoding='utf-8')


@output_entry
def run_sensitivity(config, *, run_requested=False):
    from Nastran.shell_wingbox_sensitivity_results import plot_repairs, publish
    root = config.output_dir_path.resolve()
    settings = config.shell_wingbox_stiffness_sensitivity
    analysis = root/'results_analysis'
    for name in (*TABLES, *FIGURES, 'stiffness_sensitivity_report.md'):
        path = analysis/name
        if path.is_file():
            path.unlink()
    for path in analysis.glob('E_1p00_mode_*.png'):
        path.unlink()
    summary = dict(label=LABEL, status='RUNNING' if run_requested else 'PREPARING',
                   run_requested=run_requested, flight_condition=FLIGHT, jobs={}, sensitivity_cases={})
    for variant, _ in VARIANTS:
        for name, solution in [('sol103', 103), *[(n, 144) for n, _, _ in TRIM_CASES]]:
            target = root/variant/name
            job = dict(status='NOT_RUN', solution=solution, directory=str(target))
            describe_task_directory(target, '自由—自由模态检查。' if solution == 103 else 'Ma=4配平与展向扭转提取；参与网格／容差比较。',
                state=job)
            summary['jobs'][variant+'/'+name] = job
            write_result_text(target/'analysis_summary.json', json.dumps(job, indent=2), encoding='utf-8')
    all_modes, states, all_coeff, all_loads, contributions, all_twist, numerical = [], [], [], [], [], [], []
    original_config = copy.deepcopy(config)
    original_config.sol101_shell_wingbox_stiffness = settings
    source, original, roles, _, measurements = source_data(original_config)
    with (config.config_path.parent/settings['overlap_candidates']).open(encoding='utf-8-sig', newline='') as stream:
        pairs = [(int(r['first_eid']), int(r['second_eid'])) for r in csv.DictReader(stream)]
    if len(pairs) != 9:
        raise ValueError('Expected the nine diagnosed internal shell overlap candidates.')
    print('Remeshing the nine internal wall overlap candidates...', flush=True)
    model, new_roles, repair_rows, patches = repair_overlaps(original, roles, pairs)
    role_rows = [dict(element_id=eid, role=new_roles[eid][0], owner_components=' '.join(new_roles[eid][1]))
                 for eid in sorted(set(model.elements)-set(original.elements))]
    write_rows(root/'repaired_element_roles.csv', role_rows, ['element_id', 'role', 'owner_components'])
    outer = {n for e in original.elements.values() if e.pid in range(1, 11) for n in e.node_ids}
    if any(n not in model.nodes or not np.array_equal(original.nodes[n].xyz, model.nodes[n].xyz) for n in outer):
        raise ValueError('Local wall repair changed an external aerodynamic coupling surface.')
    if any(eid not in model.elements or original.elements[eid].node_ids != model.elements[eid].node_ids
           for eid, e in original.elements.items() if e.pid in range(1, 11)):
        raise ValueError('Local repair changed an external skin triangle.')
    if not _connection_rows_accepted(_connection_audit(model)):
        raise ValueError('Local shell repair left disconnected material or invalid interpolation supports.')
    from Nastran.wingbox_stiffness_results import near_coincident_shells
    residual = near_coincident_shells(model)
    if residual['near_coincident_shell_pair_count']:
        raise ValueError(f'Internal shell overlap remains after repair: {residual}')
    mass, before_mass = _model_mass(model), _model_mass(original)
    summary.update(source_structure=str(source), mass_properties=mass,
        repair_summary=dict(status='SINGLE_LAYER_REMESHED', candidate_pairs=9, local_groups=len(patches),
            role_mapping_csv='repaired_element_roles.csv',
            geometric_noding_tolerance_m=2e-5,
            coalesced_new_vertices=int(repair_rows[0].get('coalesced_new_vertices_total', 0)) if repair_rows else 0,
            remaining_near_coincident_pairs=residual['near_coincident_shell_pair_count'],
            original_mass_kg=before_mass['mass_kg'], repaired_mass_kg=mass['mass_kg'],
            mass_change_kg=mass['mass_kg']-before_mass['mass_kg'],
            removed_projected_duplicate_area_m2=sum(p['projected_duplicate_area_m2'] for p in patches),
            original_grids=len(original.nodes), repaired_grids=len(model.nodes),
            original_material_elements=len(original.elements), repaired_material_elements=len(model.elements)))
    write_rows(root/TABLES[0], repair_rows)
    plot_repairs(root, original, model, pairs, patches)
    sections = prepare_sections(model, measurements)
    meshes = aerodynamic_meshes(settings['caero_bundle'], config)
    print(f'Repaired mass {mass["mass_kg"]:.6f} kg; {len(sections)} skin-section measurements.', flush=True)
    for variant, ratio in VARIANTS:
        current = scale_moduli(model, ratio)
        directory = root/variant
        variant_state = dict(status='PREPARING', stiffness_ratio=ratio)
        summary['sensitivity_cases'][variant] = variant_state
        describe_task_directory(directory, '统一缩放全结构E/G的敏感性档位；几何、密度、厚度和连接保持一致。',
            parameters={'E/E₀与G/G₀': ratio}, state=variant_state)
        _write_progress(root, summary)
        try:
            modal_dir = directory/'sol103'
            modal_key = variant+'/sol103'
            summary['jobs'][modal_key] = dict(status='RUNNING' if run_requested else 'PREPARING',
                                              solution=103, directory=str(modal_dir))
            print(f'{variant}: preparing / solving free-free SOL103.', flush=True)
            modal, rows, table = solve_modal(config, current, modal_dir, variant, run_requested)
            summary['jobs'][modal_key] = modal
            variant_state.update(modal_status=modal['status'], modal_reused_native=bool(modal.get('reused_native')))
            if run_requested:
                if variant == 'E_1p00':
                    summary['mass_properties']['native_grdpnt_status'] = 'PASS'
                all_modes.extend(rows)
                modal_scaling(all_modes)
                write_rows(root/'modal_frequencies.csv', all_modes)
                if variant == 'E_1p00':
                    figures = plot_modes(current, table, rows, root, variant, mode_count=20)
                    for row, figure in zip([r for r in rows if r['classification'] == 'ELASTIC'][:20], figures):
                        row.update(image=Path(figure['image']).name, display_factor=figure['display_factor'])
            cases, twist_cases, state_rows = [], [], []
            for name, count, tolerance in TRIM_CASES:
                target = directory/name
                local = copy.deepcopy(config); local.sol144_aestol = tolerance
                key = variant+'/'+name
                job = dict(status='RUNNING' if run_requested else 'PREPARING', solution=144,
                    directory=str(target), box_count=count, sol144_aestol=tolerance)
                summary['jobs'][key] = job
                describe_task_directory(target, parameters={'气动box数': count, 'AESTOL': tolerance}, state=job,
                    depends_on=[modal_dir/'structure.bdf'])
                write_result_text(target/'analysis_summary.json', json.dumps(job, indent=2), encoding='utf-8')
                _write_progress(root, summary)
                if not run_requested:
                    prepare_job(local, modal_dir/'structure.bdf', meshes[count], mass['mass_kg'], mass['cg_m'], target, compact=True)
                    job['status'] = 'PREPARED_NOT_RUN'
                    continue
                case = _solve_job(local, modal_dir/'structure.bdf', meshes[count], mass['mass_kg'], mass['cg_m'], target, compact=True)
                twist = extract_twist(current, table_for(case['displacements'], 1), sections, variant=variant, case=name)
                row = summarize_trim(case, current, meshes[count], twist, variant, ratio, name)
                states.append(row); state_rows.append(row); cases.append(case); twist_cases.append(twist)
                all_coeff.extend(tagged(case['coefficients'], variant, ratio, name))
                all_loads.extend(tagged(case['loads'], variant, ratio, name))
                all_twist.extend(twist)
                job.update(status='PASS', elapsed_seconds=case['elapsed_seconds'], balance=case['balance'])
                # These temporary parser tables are already returned in memory
                # and aggregated below; retain one set of derived results.
                for filename in ('sol144_aerodynamic_coefficients.csv', 'sol144_aerodynamic_forces.csv',
                                 'trim_solution_summary.csv'):
                    temporary = target/'results_analysis'/filename
                    if temporary.is_file():
                        temporary.unlink()
                for filename, data in [('stiffness_sensitivity_summary.csv', states),
                    ('sol144_aerodynamic_coefficients.csv', all_coeff), ('sol144_aerodynamic_forces.csv', all_loads),
                    ('spanwise_aerodynamic_twist.csv', all_twist)]:
                    write_rows(root/filename, data)
                print(f'{variant}/{name}: native trim and twist extraction complete.', flush=True)
            if run_requested:
                mesh_rows = comparison_rows(cases[0], cases[1], 7296, 29184)
                tolerance_rows = comparison_rows(cases[1], cases[2], 29184, 29184, mesh=False)
                numerical.extend(tagged(mesh_rows, variant, ratio, 'MESH'))
                numerical.extend(tagged(tolerance_rows, variant, ratio, 'SOLVER_TOLERANCE'))
                numerical.extend(compare_twist(twist_cases[0], twist_cases[1], variant, 'MESH'))
                numerical.extend(compare_twist(twist_cases[1], twist_cases[2], variant, 'SOLVER_TOLERANCE'))
                pieces = derivative_contributions(cases[-1], variant)
                contributions.extend(tagged(pieces, variant, ratio, 'tolerance_1e-9'))
                mesh_status = 'PASS' if all(r['status'] == 'PASS' for r in mesh_rows) else 'MESH_NOT_CONVERGED'
                tolerance_status = 'PASS' if all(r['status'] == 'PASS' for r in tolerance_rows) else 'TOLERANCE_CHECK_FAILED'
                status = 'PASS' if mesh_status == tolerance_status == 'PASS' and all(r.get('status') != 'FAIL' for r in pieces) else 'NUMERICAL_VALIDATION_FAILED'
                variant_state.update(status=status, mesh_status=mesh_status, solver_tolerance_status=tolerance_status,
                                     final_directory=cases[-1]['directory'], modal_check=modal['modal_check'])
                for row in state_rows:
                    row.update(status=status, mesh_status=mesh_status, solver_tolerance_status=tolerance_status)
            else:
                variant_state['status'] = 'PREPARED_NOT_RUN'
        except Exception as exc:
            variant_state.update(status='FAIL', error=str(exc))
            for key, job in summary['jobs'].items():
                if key.startswith(variant+'/') and job['status'] in ('RUNNING', 'PREPARING'):
                    job.update(status='FAIL', error=str(exc))
            print(f'{variant} failed: {exc}', flush=True)
        _write_progress(root, summary)
    statuses = [v['status'] for v in summary['sensitivity_cases'].values()]
    summary['status'] = ('PASS' if statuses == ['PASS']*4 else 'PARTIAL_OR_FAILED') if run_requested else 'PREPARED_NOT_RUN'
    modal_scaling(all_modes)
    for filename, data in [('modal_frequencies.csv', all_modes), ('stiffness_sensitivity_summary.csv', states),
        ('elastic_increment_contributions.csv', contributions), ('numerical_comparison.csv', numerical)]:
        write_rows(root/filename, data)
    publish(root, summary, all_modes, states, contributions, all_twist, numerical, source, sections)
    return summary


def refresh_twist_analysis(config):
    """Rebuild summaries from complete native evidence, including interrupted runs."""
    from Nastran.output_layout import finish_results
    from Nastran.shell_wingbox_sensitivity_results import publish
    root = config.output_dir_path.resolve()
    analysis = root/'results_analysis'
    for variant, _ in VARIANTS:
        for name, solution in [('sol103', 103), *[(n, 144) for n, _, _ in TRIM_CASES]]:
            target = root/variant/name
            paths = [target/f'main_sol{solution}.{suffix}' for suffix in ('f06', 'f04', 'log', 'op2')]
            if any(not p.is_file() or not p.stat().st_size for p in paths):
                raise ValueError('Twist re-extraction requires all sixteen normally completed native cases.')

    def read_table(name):
        with (analysis/name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    local = copy.deepcopy(config)
    settings = config.shell_wingbox_stiffness_sensitivity
    local.sol101_shell_wingbox_stiffness = settings
    source, original, _, _, measurements = source_data(local)
    model = _read_structure(root/'E_1p00/sol103/structure.bdf')
    mass, before_mass = _model_mass(model), _model_mass(original)
    repair_rows = read_table('shell_repair_summary.csv')
    if len(repair_rows) != 9 or any(r['status'] != 'SINGLE_LAYER_REMESHED' for r in repair_rows):
        raise ValueError('The nine local shell repairs are incomplete.')
    groups = {r['group']: r for r in repair_rows}
    summary = dict(label=LABEL, status='RUNNING', run_requested=True, flight_condition=FLIGHT,
        source_structure=str(source), mass_properties=mass, jobs={}, sensitivity_cases={},
        repair_summary=dict(status='SINGLE_LAYER_REMESHED', candidate_pairs=9, local_groups=len(groups),
            role_mapping_csv='repaired_element_roles.csv', geometric_noding_tolerance_m=2e-5,
            coalesced_new_vertices=int(repair_rows[0]['coalesced_new_vertices_total']),
            original_mass_kg=before_mass['mass_kg'], repaired_mass_kg=mass['mass_kg'],
            mass_change_kg=mass['mass_kg']-before_mass['mass_kg'],
            removed_projected_duplicate_area_m2=sum(float(r['group_duplicate_area_m2']) for r in groups.values()),
            original_grids=len(original.nodes), repaired_grids=len(model.nodes),
            original_material_elements=len(original.elements), repaired_material_elements=len(model.elements)))
    all_modes, states, coefficients, loads, contributions, twists, numerical = [], [], [], [], [], [], []
    sections = prepare_sections(model, measurements)
    meshes = aerodynamic_meshes(settings['caero_bundle'], config)
    images = {int(r['mode']): r for r in read_table('modal_frequencies.csv') if r['variant'] == 'E_1p00'}
    _write_progress(root, summary)
    try:
        for variant, ratio in VARIANTS:
            current = _read_structure(root/variant/'sol103/structure.bdf')
            modal, rows, _ = read_native_modal(current, root/variant/'sol103', variant)
            summary['jobs'][variant+'/sol103'] = modal
            if variant == 'E_1p00':
                mass['native_grdpnt_status'] = 'PASS'
                for row in rows:
                    image = images.get(row['mode'], {})
                    if image.get('image') and (analysis/image['image']).is_file():
                        row.update(image=image['image'], display_factor=float(image['display_factor']))
            all_modes.extend(rows)
            cases, twist_cases, state_rows = [], [], []
            for name, count, tolerance in TRIM_CASES:
                target = root/variant/name
                local = copy.deepcopy(config); local.sol144_aestol = tolerance
                case = read_native_trim(local, meshes[count], mass['mass_kg'], mass['cg_m'], target)
                twist = extract_twist(current, table_for(case['displacements'], 1), sections, variant=variant, case=name)
                row = summarize_trim(case, current, meshes[count], twist, variant, ratio, name)
                states.append(row); state_rows.append(row); cases.append(case); twist_cases.append(twist)
                coefficients.extend(tagged(case['coefficients'], variant, ratio, name))
                loads.extend(tagged(case['loads'], variant, ratio, name)); twists.extend(twist)
                summary['jobs'][variant+'/'+name] = dict(status='PASS', solution=144,
                    directory=str(target), box_count=count, sol144_aestol=tolerance, balance=case['balance'])
                for filename in ('sol144_aerodynamic_coefficients.csv', 'sol144_aerodynamic_forces.csv', 'trim_solution_summary.csv'):
                    temporary = target/'results_analysis'/filename
                    if temporary.is_file():
                        temporary.unlink()
                print(f'{variant}/{name}: native read-only validation complete.', flush=True)
            mesh_rows = comparison_rows(cases[0], cases[1], 7296, 29184)
            tolerance_rows = comparison_rows(cases[1], cases[2], 29184, 29184, mesh=False)
            numerical.extend(tagged(mesh_rows, variant, ratio, 'MESH'))
            numerical.extend(tagged(tolerance_rows, variant, ratio, 'SOLVER_TOLERANCE'))
            numerical.extend(compare_twist(twist_cases[0], twist_cases[1], variant, 'MESH'))
            numerical.extend(compare_twist(twist_cases[1], twist_cases[2], variant, 'SOLVER_TOLERANCE'))
            pieces = derivative_contributions(cases[-1], variant)
            contributions.extend(tagged(pieces, variant, ratio, 'tolerance_1e-9'))
            mesh_status = 'PASS' if all(r['status'] == 'PASS' for r in mesh_rows) else 'MESH_NOT_CONVERGED'
            tolerance_status = 'PASS' if all(r['status'] == 'PASS' for r in tolerance_rows) else 'TOLERANCE_CHECK_FAILED'
            status = 'PASS' if mesh_status == tolerance_status == 'PASS' and all(r.get('status') != 'FAIL' for r in pieces) else 'NUMERICAL_VALIDATION_FAILED'
            summary['sensitivity_cases'][variant] = dict(status=status, stiffness_ratio=ratio,
                modal_status='PASS', modal_check=modal['modal_check'], mesh_status=mesh_status,
                solver_tolerance_status=tolerance_status, final_directory=cases[-1]['directory'])
            for row in state_rows:
                row.update(status=status, mesh_status=mesh_status, solver_tolerance_status=tolerance_status)
            _write_progress(root, summary)
        modal_scaling(all_modes)
        summary['status'] = 'PASS' if all(v['status'] == 'PASS' for v in summary['sensitivity_cases'].values()) else 'PARTIAL_OR_FAILED'
        for filename, data in [('modal_frequencies.csv', all_modes),
            ('sol144_aerodynamic_coefficients.csv', coefficients), ('sol144_aerodynamic_forces.csv', loads),
            ('elastic_increment_contributions.csv', contributions), ('numerical_comparison.csv', numerical)]:
            write_rows(root/filename, data)
        publish(root, summary, all_modes, states, contributions, twists, numerical, source, sections)
    except Exception as exc:
        state = finish_results(root, summary, error=exc, config=config)
        from Nastran.output_layout import write_task_description
        write_task_description(root, config=config, result=summary, summary=state, run_requested=False)
        raise
    for job in summary['jobs'].values():
        finish_results(Path(job['directory']), dict(status=job['status'], jobs={'case': job},
            modal_check=job.get('modal_check', {})), config=config)
    files = {p.resolve() for p in analysis.iterdir() if p.is_file()
             and p.name not in ('analysis_summary.json', '文件说明.txt')}
    state = finish_results(root, summary, files=files, config=config)
    from Nastran.output_layout import write_task_description
    write_task_description(root, config=config, result=summary, summary=state, files=files, run_requested=False)
    return dict(status=summary['status'], section_count=len(sections), twist_rows=len(twists))
