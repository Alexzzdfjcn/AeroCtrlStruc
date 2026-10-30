"""Current central-plate geometry revision, SOL103, then fixed-alpha SOL144."""

import json
from pathlib import Path

import numpy as np

from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.case_control import write_main_sol144_caero
from Nastran.internal_plate_mesh import check_protected, revise_mesh
from Nastran.output_layout import describe_task_directory, output_entry
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.shell_thickness_revision import (FLIGHT, TrimNumericalFailure, merge_roles,
    prepare_aero, read_trim, require, solve_case)
from Nastran.shell_wingbox_sensitivity import read_native_modal
from Nastran.sol144_results import write_csv
from Nastran.structure_native import _connection_rows_accepted
from Nastran.structure_sections import _connection_audit, _model_mass
from Nastran.structure_trim import _read_structure, trim_config
from Nastran.trim_mean_reference import write_mean_constraints


LABEL = 'INTERNAL_PLATE_REVISION'


def settings(config):
    options = dict(config.internal_plate_revision)
    require(config.unit_system == 'SI' and options.get('normal_modes') == 50
            and options.get('flight_condition') == FLIGHT, 'Internal plate revision requires the agreed SI / 30 km / 50-mode condition.')
    require(config.sol144_load_epsilon_limit == 1e-5 and config.sol144_aestol == 1e-8
            and not config.caero_mesh_convergence_enabled, 'Only load epsilon 1e-5 / AESTOL 1e-8 / 7296 boxes are authorized.')
    require(np.isfinite(options.get('modal_shift_scale_hz', 8.)) and options.get('modal_shift_scale_hz', 8.) > 0,
            'The Lanczos flexible-frequency estimate must be finite and positive.')
    require(all(np.isclose(getattr(config, k), v, rtol=1e-12, atol=0) for k, v in
                (('aepress_mach', 4.), ('rho_inf', .01801), ('v_inf', 1207.2228),
                 ('q_inf', 13123.768934), ('trim_angle_of_attack_deg', 10.))), 'Inconsistent fixed-alpha flight settings.')
    root = config.output_dir_path.resolve()
    paths = {key: (config.base_dir/options[key]).resolve() for key in
             ('source_result_dir', 'repaired_roles', 'caero_bundle')}
    for key, p in paths.items():
        protected = p if key == 'source_result_dir' else p.parent
        require(not root.is_relative_to(protected) and not protected.is_relative_to(root),
                'Internal plate output overlaps a protected input directory.')
    return dict(options, root=root, source=paths['source_result_dir'],
                repaired_roles=paths['repaired_roles'], caero_bundle=paths['caero_bundle'])


def current_source(config, options):
    root = options['source']
    path = root/'results_analysis/analysis_summary.json'
    summary = json.loads(path.read_text(encoding='utf-8'))
    require(summary.get('modal_status') == 'PASS' and summary.get('modal', {}).get('status') == 'PASS',
            'Thickness-revised structural source has no accepted native SOL103.')
    require(summary.get('final_case') == 'mesh_7296' and Path(summary['final_directory']).resolve() == root/'mesh_7296',
            'Thickness-revised source directory / final case is inconsistent.')
    require(all(c.get('check') == 'static_aeroelastic_equation_residual' for c in summary.get('failed_checks', [])),
            'Source failure differs from the documented independent load-epsilon diagnostic.')
    model = _read_structure(root/'structure.bdf')
    require(not any((model.spcs, model.mpcs, model.suport, model.suport1, model.loads, model.load_combinations)),
            'Source structure contains analysis constraints or loads.')
    require(all(n.cp == n.cd == 0 and not n.ps and np.isfinite(n.xyz).all() for n in model.nodes.values()),
            'Source requires finite unconstrained BASIC GRID points.')
    sources = summary['sources']
    roles, repaired = merge_roles(model, Path(sources['role_records']), Path(sources['section_records']), options['repaired_roles'])
    require(repaired == 162 and len(model.elements) == 130798, 'Unexpected current source / repaired-role coverage.')
    mass = _model_mass(model)
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        require(np.allclose(mass[key], summary['mass_properties'][key], rtol=1e-10, atol=1e-10), 'Source mass mismatch: '+key)
    # Re-read the actual source modes and native mass; the trim diagnostic is not a structural gate.
    read_native_modal(model, root/'sol103', 'source_thickness', structure_path=root/'structure.bdf')
    supports = [(int(n), int(c)) for n, c in summary['reference_constraints']['supported_dofs']]
    require(len(supports) == 2 and all(n in model.nodes and c == 3 for n, c in supports), 'Invalid inherited SUPORT identities.')
    records = dict(source_structure=str(root/'structure.bdf'), source_summary=str(path),
        source_status=summary['status'], source_modal_status='PASS', source_trim_result_use='NOT_REUSED',
        role_records=sources['role_records'], section_records=sources['section_records'],
        repaired_roles=str(options['repaired_roles']), repaired_role_count=repaired,
        aero_geometry=str(root/'mesh_7296/caero_aerodynamic_model.bdf'),
        aero_controls=str(root/'mesh_7296/caero_trim.bdf'), caero_bundle=str(options['caero_bundle']),
        historical_modal_directory=str(root/'sol103'), historical_modal_use='SOURCE_CHECK_ONLY_NOT_REUSED')
    return model, roles, mass, supports, records


@output_entry
def run_revision(config, *, run_requested=False):
    options = settings(config)
    root, analysis = options['root'], options['root']/'results_analysis'
    summary = dict(label=LABEL, status='PREPARING', numerical_status='NOT_RUN', adoption_status='NOT_ADOPTED',
        run_requested=bool(run_requested), final_case='mesh_7296', final_directory=str(root/'mesh_7296'),
        flight_condition=FLIGHT, mesh_status='NOT_RUN', tolerance_status='NOT_RUN', modal_count_status='NOT_RUN',
        modal_status='NOT_RUN', solver_tolerance_status='NOT_RUN',
        modal_shift_scale_hz=float(options.get('modal_shift_scale_hz', 8.)),
        load_epsilon_limit=config.sol144_load_epsilon_limit, sol144_aestol=config.sol144_aestol, jobs={})
    modal_rows, case, aero = [], None, None
    from Nastran.internal_plate_results import publish_geometry, publish_results, write_report
    try:
        before, source_roles, mass_before, supports, sources = current_source(config, options)
        summary.update(sources=sources, mass_before=mass_before, source_structure=sources['source_structure'])
        model, roles, changes, connections = revise_mesh(before, source_roles)
        require(_connection_rows_accepted(_connection_audit(model)), 'Revised structural material is disconnected.')
        with preserve_identical_inputs([root/'structure.bdf']):
            model.write_bdf(str(root/'structure.bdf'), size=16)
        model = _read_structure(root/'structure.bdf')
        check_protected(before, model)
        from Nastran.internal_plate_mesh import connection_motion
        for row in connections:
            r = model.rigid_elements[row['eid']]
            connection_motion(model, r.refgrid, sorted({n for group in r.Gijs for n in group}))
        mass = _model_mass(model)
        from Nastran.internal_plate_mesh import PLATE_PIDS
        for pid, old_mass in mass_before['property_mass_kg'].items():
            if pid not in PLATE_PIDS:
                require(np.isclose(mass['property_mass_kg'][pid], old_mass, rtol=1e-6, atol=1e-8),
                        f'Non-central property mass changed: {pid}.')
        for row in changes:
            row.update(before_mass_kg=mass_before['property_mass_kg'][row['pid']],
                       after_mass_kg=mass['property_mass_kg'][row['pid']])
            from Nastran.internal_plate_mesh import shape_metrics, triangles
            row.update(shape_metrics(model, triangles(model, row['pid'])))
        summary.update(mass_properties=mass, mesh_changes=changes,
            interpolation_connections=dict(count=len(connections), maximum_condition_number=max(
                (r['condition_number'] for r in connections), default=0.), maximum_rigid_motion_residual=max(
                (r['rigid_motion_relative_residual'] for r in connections), default=0.)),
            model_counts=dict(grids=len(model.nodes), shells=sum(e.type == 'CTRIA3' for e in model.elements.values()),
                              beams=sum(e.type == 'CBEAM' for e in model.elements.values()), rbe3=len(model.rigid_elements)))
        summary['interpolation_connections']['maximum_original_interface_projected_offset_m'] = max(
            (r['source_joint_maximum_projected_offset_m'] for r in connections), default=0.)
        write_csv(analysis/'internal_plate_mesh_changes.csv', changes)
        write_csv(analysis/'plate_interface_connections.csv', connections)
        write_csv(analysis/'revised_element_roles.csv', [dict(element_id=eid, role=role, owner_components=' '.join(owners))
                                                       for eid, (role, owners) in sorted(roles.items())])
        local = trim_config(config, root/'mesh_7296', tuple(mass['cg_m']))
        local.sol144_cbaero_hybrid = dict(trim_reference_method='fuselage_area_mean')
        for name, solution in (('sol103', 103), ('mesh_7296', 144)):
            directory = root/name
            directory.mkdir(parents=True, exist_ok=True)
            job = dict(status='PREPARED_NOT_RUN', solution=solution, directory=str(directory))
            if solution == 144:
                job.update(box_count=7296, sol144_aestol=1e-8, load_epsilon_limit=config.sol144_load_epsilon_limit)
            summary['jobs'][name] = job
            describe_task_directory(directory, '内部板修订整机自由模态' if solution == 103 else
                '内部板修订整机30 km、Ma4、10°配平',
                parameters={k: v for k, v in job.items() if k not in ('status', 'directory')}, inputs=[root/'structure.bdf'],
                depends_on=[sources['source_structure']] if solution == 103 else [root/'sol103'],
                outputs=[f'main_sol{solution}.{s}' for s in ('bdf', 'f06', 'f04', 'log', 'op2')], state=job)
        modal_dir, trim_dir = root/'sol103', root/'mesh_7296'
        with preserve_identical_inputs([modal_dir/'main_sol103.bdf']):
            write_case_control_deck(modal_dir/'main_sol103.bdf', sol=103, title='MA37 revised internal plates free-free 50 modes',
                executive_lines=[], case_control_lines=['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1', 'METHOD=1', 'DISPLACEMENT(PLOT)=ALL'],
                bulk_lines=['PARAM,POST,-1', 'PARAM,GRDPNT,0',
                    f'EIGRL,1,,,50,,,{summary["modal_shift_scale_hz"]},MASS', "INCLUDE '../structure.bdf'"])
        trim_inputs = [trim_dir/n for n in ('main_sol144.bdf', 'constraints.bdf', 'caero_aerodynamic_model.bdf', 'caero_trim.bdf')]
        with preserve_identical_inputs(trim_inputs):
            aero = prepare_aero(local, options, model, mass['cg_m'], sources, trim_dir)
            summary['reference_constraints'] = write_mean_constraints(model, mass['cg_m'], local, trim_dir/'constraints.bdf', supports)
            write_main_sol144_caero(local, trim_dir/'main_sol144.bdf', '../structure.bdf', None,
                                   'constraints.bdf', 'caero_aerodynamic_model.bdf', 'caero_trim.bdf')
        summary['input_status'] = 'PASS'
        publish_geometry(root, summary, before, model)
        if run_requested:
            modal, modal_rows, table = solve_case(config, modal_dir, 103, [root/'structure.bdf', modal_dir/'main_sol103.bdf'],
                lambda: read_native_modal(model, modal_dir, 'internal_plate_revised', structure_path=root/'structure.bdf'),
                summary['jobs']['sol103'])
            summary.update(modal=modal, modal_status='PASS')
            mass['native_grdpnt_status'] = 'PASS'
            from Nastran.shell_thickness_results import publish_modes
            publish_modes(root, model, table, modal_rows, roles, variant='internal_plate_revised')
            try:
                case = solve_case(local, trim_dir, 144, [root/'structure.bdf', *trim_inputs],
                    lambda: read_trim(local, model, aero, mass, trim_dir, analysis), summary['jobs']['mesh_7296'])
                passed = True
            except TrimNumericalFailure as exc:
                case, passed = exc.case, False
                summary['error'] = str(exc)
            summary.update(status='PASS' if passed else 'FAIL', numerical_status='PASS' if passed else 'FAIL',
                adoption_status='ADOPTED' if passed else 'NOT_ADOPTED',
                trim_state={k: {f: row.get(f) for f in ('state', 'value', 'value_rad', 'value_deg', 'normal_load_factor')}
                            for k, row in case['trim'].items()}, balance=case['balance'], native_reference=case['reference'])
            summary['failed_checks'] = [r for r in case['checks'] if r.get('status') == 'FAIL' and r.get('check') != 'control_authority']
            summary['iteration_checks'] = [r for r in case['checks'] if r.get('check') in
                ('static_aeroelastic_equation_residual', 'effective_iteration_controls', 'requested_iteration_tolerance')]
            outside = abs(float(case['trim']['ELEV']['value_deg'])) > 30.
            summary['elevator_status'] = 'OUTSIDE_ELEVATOR_LIMIT' if outside else 'WITHIN_ELEVATOR_LIMIT'
            if passed and outside:
                summary['status'] = 'OUTSIDE_ELEVATOR_LIMIT'
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
        publish_results(root, summary, before, model, roles, modal_rows, case, aero)
    except Exception as exc:
        summary.update(status='FAIL', numerical_status='FAIL', adoption_status='NOT_ADOPTED', error=str(exc))
        if summary.get('gui'):
            summary['gui']['trim_usage'] = 'DIAGNOSTIC_ONLY'
        if summary['jobs'].get('sol103', {}).get('status') == 'FAIL':
            summary['modal_status'] = 'FAIL'
        write_report(root, summary, modal_rows)
        print('Internal plate revision failed: '+str(exc), flush=True)
    return summary
