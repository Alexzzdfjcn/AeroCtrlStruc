"""Independent, mass-retaining skinless skeleton SOL103 diagnostic."""

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.shell_thickness_revision import require, solve_case
from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes, read_native_modal
from Nastran.skinless_model import (check_protected, mass_conservation, mass_properties, material_groups,
    patch_metrics, relative_motion_audit, revise)
from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, rigid_residuals
from Nastran.sol144_results import write_csv
from Nastran.structure_native import _op2, _read_model, native_mass_properties_f06


LABEL = 'SKINLESS_MASS_RETAINED_SOL103'


def settings(config):
    options = dict(config.skinless_mass_retained_sol103)
    require(config.unit_system == 'SI' and options.get('normal_modes') == 50
            and options.get('modal_shift_scale_hz') == 8., 'Skinless diagnostic requires SI / 50 MASS modes / SHFSCL=8.')
    upper = float(options.get('modal_search_upper_hz', .2))
    require(np.isfinite(upper) and upper > 0, 'Modal search upper frequency must be finite and positive.')
    root = config.output_dir_path.resolve()
    source = (config.base_dir/options['source_result_dir']).resolve()
    require(not root.is_relative_to(source) and not source.is_relative_to(root), 'Output overlaps the protected source.')
    require(root.name == 'MA37_skinless_mass_retained_sol103', 'Use the dedicated skinless output directory.')
    require(any(arg.lower() == 'sysfield=mapio=no,report=yes,timing=yes' for arg in config.nastran_command_args),
            'The native mapio=no / report / timing arguments are required.')
    return dict(options, root=root, source=source, modal_search_upper_hz=upper)


def load_source(options):
    source = options['source']
    summary_path = source/'results_analysis/analysis_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    require(summary.get('modal_status') == 'PASS' and summary.get('modal', {}).get('status') == 'PASS',
            'The structural source lacks accepted native SOL103 evidence.')
    require(summary.get('final_case') == 'mesh_7296' and Path(summary['final_directory']).resolve() == source/'mesh_7296',
            'Source final-case identity is inconsistent.')
    model = _read_model(source/'structure.bdf')
    require(dict(Counter(e.type for e in model.elements.values())) == dict(CTRIA3=62829, CBEAM=9911)
            and len(model.nodes) == 44303 and len(model.rigid_elements) == 20020, 'Unexpected latest structural baseline.')
    require(all(n.cp == n.cd == 0 and not n.ps and np.isfinite(n.xyz).all() for n in model.nodes.values()),
            'Source must have finite unconstrained BASIC GRID points.')
    require(not any((model.spcs, model.mpcs, model.suport, model.suport1, model.loads, model.load_combinations,
                     model.trims, model.caeros)), 'Source contains analysis constraints or loads.')
    with (source/'results_analysis/revised_element_roles.csv').open(encoding='utf-8-sig', newline='') as stream:
        roles = {int(r['element_id']): (r['role'], r['owner_components'].split()) for r in csv.DictReader(stream)}
    require(set(roles) == set(model.elements), 'Source role coverage is incomplete.')
    deck = (source/'sol103/main_sol103.bdf').read_text(encoding='ascii')
    require("INCLUDE '../structure.bdf'" in deck and 'MASS' in deck and '8.0,MASS' in deck,
            'Source SOL103 does not reference the actual structural input / normalization.')
    mass = mass_properties(model)
    require(np.isclose(mass['mass_kg'], 23489.480352496765, rtol=1e-10), 'Unexpected source mass.')
    mass_conservation(summary['mass_properties'], mass)
    read_native_modal(model, source/'sol103', 'source_internal_plate', structure_path=source/'structure.bdf')
    return model, roles, mass


def read_modes(model, directory, expected):
    native = native_mass_properties_f06(directory/'main_sol103.f06')
    checks = mass_checks(expected, native, 'skinless_mass_retained')
    require(all(r['status'] == 'PASS' for r in checks), 'Native mass / CG / inertia validation failed.')
    output = _op2(directory/'main_sol103.op2', ['eigenvectors'])
    require(len(output.eigenvectors) == 1, 'Missing or ambiguous native eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    require({int(n) for n, kind in table.node_gridtype if int(kind) == 1} == set(model.nodes),
            'Native and prepared GRID identities differ.')
    require(len(table.modes) >= 50, 'Native frequency window did not yield all 50 modes; no result is accepted.')
    records = read_modal_eigenvalues_f06(directory/'main_sol103.f06')
    rows, _ = classify_modes(records, model, table, 'skinless_mass_retained', directory/'main_sol103.f06')
    residuals, vectors = rigid_residuals(model, table)
    audit = identify_physical_rigid_modes(rows, residuals, vectors)
    require(len(rows) == 50 and all(abs(r['generalized_mass']-1.) <= 1e-5 for r in rows),
            'Expected 50 native MASS-normalized modes.')
    factor_rows = []
    text = (directory/'main_sol103.f06').read_text(errors='replace')
    if 'USER WARNING MESSAGE 4698' in text:
        for match in re.finditer(r'^\s*(\d+)\s+([TR][123])\s+([-+\d.E]+)\s+([-+\d.E]+)\s*$', text, re.M):
            nid = int(match[1])
            factor_rows.append(dict(grid=nid, dof=match[2], diagonal_ratio=float(match[3]),
                coordinates_m=model.nodes[nid].xyz.tolist()))
    return dict(status=audit['status'], modal_check=audit, mass_checks=checks,
                factor_warning_rows=factor_rows,
                lowest_six_mode_diagnostics=[{key: row[key] for key in
                    ('mode', 'eigenvalue', 'frequency_hz', 'rigid_fit_residual')} for row in rows[:6]],
                native_mass_properties=native), rows, table


def accepted_modes(model, directory, expected):
    result = read_modes(model, directory, expected)
    require(result[0]['status'] == 'PASS', 'Native six-dimensional rigid-space validation did not pass.')
    return result


def run_diagnostic(config, *, run_requested=False):
    options = settings(config)
    root, source = options['root'], options['source']
    analysis, directory = root/'results_analysis', root/'sol103'
    analysis.mkdir(parents=True, exist_ok=True)
    summary = dict(label=LABEL, status='PREPARING', numerical_status='NOT_RUN', precheck_status='NOT_RUN',
        adoption_status='DIAGNOSTIC_ONLY', run_requested=bool(run_requested), final_case='sol103',
        final_directory=str(directory), normal_modes=50, normalization='MASS', modal_shift_scale_hz=8.,
        mesh_status='NOT_RUN', tolerance_status='NOT_RUN', modal_count_status='NOT_RUN',
        lanczos_maxset=15, lanczos_diagnostic_level=1, modal_search_upper_hz=options['modal_search_upper_hz'],
        modal_search_lower_hz=None, modal_search_target='LOWEST_50_NO_POSITIVE_LOWER_CUTOFF', wide_mach_ase_status='PAUSED_AT_GATE1', jobs={}, solver_calls=0, source_preservation_status='NOT_CHECKED',
        sources=dict(source_structure=str(source/'structure.bdf'), source_summary=str(source/'results_analysis/analysis_summary.json'),
            role_records=str(source/'results_analysis/revised_element_roles.csv'),
            source_modal_op2=str(source/'sol103/main_sol103.op2'), modal_use='SOURCE_CHECK_ONLY_NOT_NEW_RESULT'),
        report=str(analysis/'skinless_sol103_report.md'))
    before, model, roles, mode_rows, table = None, None, {}, [], None
    protected = [p for p in (source/'structure.bdf', source/'results_analysis/analysis_summary.json',
        source/'results_analysis/revised_element_roles.csv', *(source/'sol103').glob('main_sol103.*')) if p.is_file()]
    signatures = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in protected}
    try:
        before, roles, source_mass = load_source(options)
        summary['mass_before'] = source_mass
        model, mapping, connections, changes, kept = revise(before, roles)
        summary.update(mass_interpolation='LOCAL_COMPONENT_LEAST_SQUARES_12_THEN_24_48_SUPPORTS',
            initial_native_failure='Initial three-point mass projection: MSC 7340; failed native logs retained; not reused.'
                if (directory/'initial_mass_projection_failure/main_sol103.f06').is_file() else None,
            stiffness_changes=changes, retained_original_connections=kept,
            added_structural_connections=len(connections), root_moment_rebuilds=[r for r in connections if r.get('kind') == 'ROOT_RELATIVE_ROTATION_MPC'],
            equivalent_mass_count=len(mapping))
        before_write = mass_properties(model)
        summary['mass_conservation_checks'] = mass_conservation(source_mass, before_write)
        with preserve_identical_inputs([root/'structure.bdf']):
            model.write_bdf(str(root/'structure.bdf'), size=16)
        model = _read_model(root/'structure.bdf')
        check_protected(before, model, roles)
        mass = mass_properties(model)
        summary['mass_conservation_checks'] = mass_conservation(source_mass, mass)
        conditions, residuals = [], []
        for row in [*mapping, *connections]:
            if row.get('kind') == 'ROOT_RELATIVE_ROTATION_MPC':
                require(len(model.mpcs.get(row['mpc_sid'], [])) == 3, 'Written root moment equations are incomplete.')
                require(relative_motion_audit(model)['status'] == 'PASS', 'Written MPC rigid space failed.')
                conditions.append(float(row['condition_number'])); residuals.append(float(row['rigid_motion_relative_residual']))
                continue
            r = model.rigid_elements[row.get('interpolation_element', row.get('eid'))]
            translation = [n for comp, ids in zip(r.comps, r.Gijs) if str(comp) == '123' for n in ids]
            rotations = [n for comp, ids in zip(r.comps, r.Gijs) if str(comp) == '456' for n in ids]
            condition, residual = patch_metrics(model, r.refgrid, translation, rotations)
            require(condition <= 1e4 and residual <= 1e-9, f'Written connection failed: {r.eid}.')
            conditions.append(condition); residuals.append(residual)
        summary.update(mass_properties=mass, precheck_status='PASS',
            relative_motion_check=relative_motion_audit(model),
            model_counts=dict(grids=len(model.nodes), internal_mpc_equations=sum(len(es) for es in model.mpcs.values()), shells=sum(e.type == 'CTRIA3' for e in model.elements.values()),
                beams=sum(e.type == 'CBEAM' for e in model.elements.values()), conm2=len(model.masses), rbe3=len(model.rigid_elements)),
            connection_checks=dict(material_groups=material_groups(model), maximum_condition_number=max(conditions),
                maximum_rigid_motion_residual=max(residuals), mass_attachments_count_as_stiffness_connections=False))
        write_csv(analysis/'removed_stiffness_and_retained_mass.csv', changes)
        write_csv(analysis/'equivalent_mass_mapping.csv', mapping)
        write_csv(analysis/'structural_interface_connections.csv', connections)
        write_csv(analysis/'mass_conservation.csv', summary['mass_conservation_checks'])
        write_csv(analysis/'retained_element_roles.csv', [dict(element_id=eid, role=roles[eid][0],
            owner_components=' '.join(roles[eid][1])) for eid in sorted(model.elements)])
        directory.mkdir(parents=True, exist_ok=True)
        with preserve_identical_inputs([directory/'main_sol103.bdf']):
            write_case_control_deck(directory/'main_sol103.bdf', sol=103, title='MA37 skinless mass-retained skeleton diagnostic',
                executive_lines=[], case_control_lines=['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1', 'METHOD=1', 'DISPLACEMENT(PLOT)=ALL']+(['MPC=1'] if model.mpcs else []),
                bulk_lines=['PARAM,POST,-1', 'PARAM,GRDPNT,0', f'EIGRL,1,,{options["modal_search_upper_hz"]:.9g},50,1,15,8.0,MASS', "INCLUDE '../structure.bdf'"])
        summary['jobs']['sol103'] = dict(status='PREPARED_NOT_RUN', solution=103, directory=str(directory))
        summary['gui'] = dict(bdf=str(directory/'main_sol103.bdf'), op2=str(directory/'main_sol103.op2'), usage='DIAGNOSTIC_ONLY')
        from Nastran.skinless_results import geometry_figures
        geometry_figures(root, before, model, connections)
        if run_requested:
            if os.name == 'nt':
                # The desktop tool environment can omit these standard launch variables.
                # Defaults affect this Python process only, never the Windows registry.
                os.environ.setdefault('PATHEXT', '.COM;.EXE;.BAT;.CMD')
                os.environ.setdefault('COMSPEC', str(Path(os.environ.get('SYSTEMROOT', 'C:/Windows'))/'System32/cmd.exe'))
            summary['status'] = 'RUNNING_SOL103'
            from Nastran.skinless_results import publish
            publish(root, summary, model, roles, [], None)
            # Count actual dispatches; solve_case owns unchanged-input reuse and strict native completion.
            from Nastran.shell_thickness_revision import fresh_native
            reused_candidate = fresh_native(directory, 103, [root/'structure.bdf', directory/'main_sol103.bdf'])
            modal, mode_rows, table = solve_case(config, directory, 103,
                [root/'structure.bdf', directory/'main_sol103.bdf'],
                lambda: accepted_modes(model, directory, mass), summary['jobs']['sol103'])
            summary['solver_calls'] = int(not summary['jobs']['sol103'].get('reused_native', reused_candidate))
            summary.update(modal=modal, numerical_status='PASS' if modal['status'] == 'PASS' else 'FAIL',
                status='PASS' if modal['status'] == 'PASS' else 'MODAL_ANOMALIES')
            if modal['status'] != 'PASS':
                summary['error'] = 'Native modal rigid-space / mechanism audit did not pass.'
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
    except Exception as exc:
        summary.update(status='FAIL', error=str(exc))
        if summary['jobs'].get('sol103', {}).get('status') == 'FAIL':
            summary['numerical_status'] = 'FAIL'
            summary['solver_calls'] = int(not summary['jobs']['sol103'].get('reused_native', False))
        if run_requested and model is not None and summary['precheck_status'] == 'PASS':
            try:
                from Nastran.shell_thickness_revision import fresh_native
                f06 = directory/'main_sol103.f06'
                log = directory/'main_sol103.log'
                if (fresh_native(directory,103,[root/'structure.bdf',directory/'main_sol103.bdf'])
                        and 'END OF JOB' in f06.read_text(errors='replace')
                        and 'FATAL' not in f06.read_text(errors='replace')
                        and re.search(r'Analysis complete\s+0',log.read_text(errors='replace'))):
                    diagnostic, mode_rows, table = read_modes(model,directory,summary['mass_properties'])
                    summary['jobs']['sol103']['native_completion_status'] = 'NORMAL_END_WITH_UNRESOLVED_CHECKS'
                    summary.update(modal=dict(diagnostic, status='DIAGNOSTIC_UNACCEPTED_NATIVE'),
                        modal_data_status='DIAGNOSTIC_FROM_UNACCEPTED_NATIVE', numerical_status='FAIL')
                    if diagnostic['status'] != 'PASS':
                        summary['error'] += '; Native six-dimensional rigid-space validation did not pass.'
            except Exception as diagnostic_error:
                summary['diagnostic_extraction_error'] = str(diagnostic_error)
        if summary['precheck_status'] != 'PASS':
            summary['precheck_status'] = 'FAIL'
        print('Skinless SOL103 diagnostic failed: '+str(exc), flush=True)
    finally:
        summary['source_preservation_status'] = 'PASS' if all(p.is_file() and
            (p.stat().st_size, p.stat().st_mtime_ns) == signature for p, signature in signatures.items()) else 'FAIL'
        if summary['source_preservation_status'] != 'PASS':
            summary.update(status='FAIL', numerical_status='FAIL', error='Protected source changed.')
        from Nastran.skinless_results import publish
        publish(root, summary, model, roles, mode_rows, table)
    return summary
