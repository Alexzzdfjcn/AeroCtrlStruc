"""Role-selected thickness revision, then free-free SOL103 and fixed-alpha SOL144."""

import copy
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.case_control import write_main_sol144_caero
from Nastran.caero_model import _reference_coordinate
from Nastran.current_flutter import completed
from Nastran.output_layout import describe_task_directory, output_entry
from Nastran.pynastran_adapter import format_bdf_card, write_bulk_include, write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_wingbox_sensitivity import read_native_modal
from Nastran.sol144_results import extract_aerodynamic_results, write_csv
from Nastran.sol144_shell_wingbox import aerodynamic_meshes
from Nastran.structure_native import _connection_rows_accepted, _op2
from Nastran.structure_sections import SKIN_PIDS, _connection_audit, _model_mass
from Nastran.structure_trim import _read_structure, native_mass_check, trim_config, with_reference_origin
from Nastran.trim_mean_reference import displacement_reference, write_mean_constraints


LABEL = 'SHELL_THICKNESS_REVISION'
TARGETS = dict(fuselage_skin=.002, lifting_surface_skin=.0015, spar_web=.002, rib_panel=.0012)
EXPECTED_COUNTS = dict(fuselage_skin=7278, lifting_surface_skin=7284, spar_web=16954, rib_panel=32940)
WEB_ROLES = {'internal_wing_spar_web', 'internal_control_surface_spar_web',
             'internal_horizontal_tail_spar_web'}
RIB_ROLES = {'internal_wing_rib_panel', 'internal_control_surface_rib_panel',
             'internal_horizontal_tail_rib_panel'}
FLIGHT = dict(mach=4., altitude_m=30000., density_kg_m3=.01801,
    speed_of_sound_m_s=301.8057, velocity_m_s=1207.2228,
    dynamic_pressure_Pa=13123.768934, angle_of_attack_deg=10., sideslip_deg=0.)


class TrimNumericalFailure(ValueError):
    """A complete native case can be reported for diagnosis without adoption."""
    def __init__(self, case, failures):
        super().__init__('Revised native trim checks failed: '+str(failures))
        self.case = case


def require(value, message):
    if not value:
        raise ValueError(message)


def same_fields(a, b):
    """Compare card data, excluding comments and writer default-field formatting."""
    if isinstance(a, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(same_fields(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
    return a == b


def settings(config):
    options = dict(config.shell_thickness_revision)
    require(config.unit_system == 'SI' and options.get('thickness_m') == TARGETS,
            'Thickness revision requires the four agreed SI thicknesses.')
    require(options.get('flight_condition') == FLIGHT and options.get('normal_modes') == 50,
            'Thickness revision requires the agreed Ma4 / 30 km / 10 degree state and 50 modes.')
    require(all(math.isclose(float(getattr(config, key)), value, rel_tol=1e-12) for key, value in
                (('aepress_mach', 4.), ('rho_inf', .01801), ('v_inf', 1207.2228),
                 ('q_inf', 13123.768934), ('trim_angle_of_attack_deg', 10.))),
            'Top-level flight settings differ from the agreed thickness-revision condition.')
    require(not config.caero_mesh_convergence_enabled and config.sol144_aestol == 1e-8,
            'This revision uses only 7296 boxes and AESTOL=1e-8.')
    source = (config.base_dir/options['source_result_dir']).resolve()
    root = config.output_dir_path.resolve()
    paths = {key: (config.base_dir/options[key]).resolve()
             for key in ('atlas_summary', 'repaired_roles', 'caero_bundle')}
    for protected in [source, *[p.parent.parent if p.parent.name == 'results_analysis' else p.parent
                               for p in paths.values()]]:
        require(not root.is_relative_to(protected) and not protected.is_relative_to(root),
                'Thickness revision output overlaps a protected input directory.')
    return dict(options, source=source, root=root, **paths)


def merge_roles(model, role_path, section_path, repaired_path):
    from summarize_ma37_structure import group_elements, load_labels
    roles, _ = load_labels(model, role_path, section_path)
    repaired = 0
    with repaired_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            eid = int(row['element_id'])
            if eid not in model.elements:
                continue
            value = (row['role'], tuple(sorted(row['owner_components'].split())))
            require(eid not in roles or roles[eid] == value, f'Conflicting repaired role: {eid}.')
            roles[eid] = value
            repaired += 1
    group_elements(model, roles)
    return roles, repaired


def current_source(config, options):
    root = options['source']
    summary_path = root/'results_analysis/analysis_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    require(summary.get('numerical_status') == 'PASS' and summary.get('adoption_status') == 'ADOPTED'
            and summary.get('final_case') == 'mesh_7296'
            and summary.get('cases', {}).get('mesh_7296', {}).get('status') == 'PASS',
            'Source is not the numerically accepted 7296 reference-fixed model.')
    final = Path(summary['final_directory']).resolve()
    require(final == root/'mesh_7296', 'Source adopted directory is inconsistent.')
    completed(final, 'main_sol144')
    structure = root/'structure.bdf'
    require((final/'main_sol144.op2').stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in
            (structure, final/'main_sol144.bdf', root/'constraints.bdf')),
            'Source native result predates its inputs.')
    model = _read_structure(structure)
    require(not any((model.spcs, model.spcadds, model.mpcs, model.mpcadds, model.suport,
                     model.suport1, model.loads, model.load_combinations)),
            'Source structure must be free-free, unloaded material structure.')
    require(all(n.cp == n.cd == 0 and not n.ps and np.isfinite(n.xyz).all() for n in model.nodes.values()),
            'Source requires finite unconstrained BASIC GRID points.')
    atlas = json.loads(options['atlas_summary'].read_text(encoding='utf-8'))['sources']
    role_path, section_path = Path(atlas['role_records']), Path(atlas['section_records'])
    roles, repaired = merge_roles(model, role_path, section_path, options['repaired_roles'])
    require(repaired == 162 and len(model.elements) == 130798,
            'Current material / repaired-role coverage differs from the agreed source.')
    mass = _model_mass(model)
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        require(np.allclose(mass[key], summary['mass_properties'][key], rtol=1e-10, atol=1e-10),
                'Source material mass mismatch: '+key)
    supports = [(int(n), int(c)) for n, c in summary['reference_constraints']['supported_dofs']]
    require(len(supports) == 2 and all(int(c) == 3 and int(n) in model.nodes for n, c in supports),
            'Source heave / pitch SUPORT identities are invalid.')
    records = dict(source_structure=str(structure), source_summary=str(summary_path),
        source_final_directory=str(final), source_status=summary['status'],
        role_records=str(role_path), section_records=str(section_path),
        repaired_roles=str(options['repaired_roles']), repaired_role_count=repaired,
        aero_geometry=str(final/'caero.bdf'), aero_controls=str(final/'caero_trim.bdf'),
        caero_bundle=str(options['caero_bundle']),
        historical_modal_directory=summary.get('modal', {}).get('directory'),
        historical_modal_use='PROVENANCE_ONLY_NOT_REUSED')
    return model, roles, mass, supports, records


def thickness_group(element, roles):
    if element.type not in ('CTRIA3', 'CQUAD4'):
        return None
    if element.pid == SKIN_PIDS['fuselage']:
        return 'fuselage_skin'
    if element.pid in SKIN_PIDS.values():
        return 'lifting_surface_skin'
    role = roles.get(element.eid, ('', ()))[0]
    return 'spar_web' if role in WEB_ROLES else 'rib_panel' if role in RIB_ROLES else None


def revise_thickness(source, roles, targets):
    """Split a shared property only when its users need distinct thicknesses."""
    model = copy.deepcopy(source)
    users = defaultdict(lambda: defaultdict(list))
    for eid, element in sorted(model.elements.items()):
        if element.type in ('CTRIA3', 'CQUAD4'):
            require(all(getattr(element, key, None) is None for key in ('T1', 'T2', 'T3', 'T4')),
                    f'Element thickness override requires explicit treatment: {eid}.')
        group = thickness_group(element, roles)
        users[element.pid][targets[group] if group else None].append(eid)
    rows, counts = [], Counter()
    next_pid = max(model.properties, default=0)+1
    for pid, branches in sorted(users.items()):
        old = source.properties[pid]
        for target, ids in sorted(branches.items(), key=lambda item: -1 if item[0] is None else item[0]):
            if target is None:
                continue
            require(old.type == 'PSHELL', f'Expected PSHELL for selected property {pid}.')
            output_pid = pid
            if len(branches) > 1:
                output_pid, next_pid = next_pid, next_pid+1
                model.properties[output_pid] = copy.deepcopy(old)
                model.properties[output_pid].pid = output_pid
            prop = model.properties[output_pid]
            prop.t, prop.z1, prop.z2 = target, -target/2., target/2.
            groups = Counter()
            for eid in ids:
                model.elements[eid].pid = output_pid
                group = thickness_group(source.elements[eid], roles)
                groups[group] += 1
                counts[group] += 1
            for group, count in sorted(groups.items()):
                rows.append(dict(group=group, source_pid=pid, revised_pid=output_pid,
                    element_count=count, old_thickness_m=old.t, thickness_m=target,
                    z1_m=-target/2., z2_m=target/2.))
    return model, rows, dict(counts)


def check_revision(source, revised, roles, targets):
    require(set(source.elements) == set(revised.elements) and set(source.nodes) == set(revised.nodes),
            'Thickness revision changed structural topology.')
    for name in ('nodes', 'materials', 'rigid_elements', 'coords'):
        a, b = getattr(source, name), getattr(revised, name)
        require(set(a) == set(b) and all(same_fields(a[k].raw_fields(), b[k].raw_fields()) for k in a),
                'Thickness revision changed '+name)
    checked_properties = set()
    for eid, before in source.elements.items():
        after = revised.elements[eid]
        group = thickness_group(before, roles)
        fields = list(after.raw_fields())
        fields[2] = before.pid
        require(same_fields(fields, before.raw_fields()), f'Non-thickness element change: {eid}.')
        if group:
            prop = revised.properties[after.pid]
            t = targets[group]
            require(prop.type == 'PSHELL' and prop.t == t and prop.z1 == -t/2. and prop.z2 == t/2.,
                    f'Written thickness / stress recovery mismatch: {eid}.')
            if (before.pid, after.pid) not in checked_properties:
                expected = copy.deepcopy(source.properties[before.pid])
                expected.pid, expected.t, expected.z1, expected.z2 = prop.pid, t, -t/2., t/2.
                require(same_fields(expected.raw_fields(), prop.raw_fields()), f'Non-thickness PSHELL change: {eid}.')
        else:
            require(before.pid == after.pid and ((before.pid, after.pid) in checked_properties or
                    same_fields(source.properties[before.pid].raw_fields(), revised.properties[after.pid].raw_fields())),
                    f'Unselected property changed: {eid}.')
        checked_properties.add((before.pid, after.pid))


def read_bulk(path):
    from pyNastran.bdf.bdf import BDF
    model = BDF(debug=False)
    model.read_bdf(str(path), punch=True, xref=False)
    return model


def prepare_aero(config, options, model, cg, records, directory):
    """Use actual CAERO cards; a checked bundle supplies component metadata only."""
    from Nastran.caero_model import write_caero_aerodynamic_model, write_caero_trim
    import tempfile
    metadata = aerodynamic_meshes(options['caero_bundle'], config, counts=(7296,))[7296]
    metadata = with_reference_origin(metadata, cg, config)
    actual = read_bulk(records['aero_geometry'])
    controls = read_bulk(records['aero_controls'])
    require(set(actual.card_count).issubset({'CAERO1', 'PAERO1', 'SPLINE1', 'SET1',
                'AEFACT', 'AELIST', 'AEROS', 'CORD2R', 'MONPNT1', 'AECOMP'})
            and set(controls.card_count).issubset({'TRIM', 'PARAM', 'AESURF', 'AESTAT'}),
            'Current aerodynamic includes contain cards outside the pure lifting-surface input.')
    with tempfile.TemporaryDirectory(prefix='.aero_check_', dir=directory) as temporary:
        path = Path(temporary)/'geometry.bdf'
        write_caero_aerodynamic_model(metadata, None, config, path)
        generated = read_bulk(path)
        for name in ('caeros', 'paeros', 'splines', 'sets', 'aefacts', 'aelists'):
            a, b = getattr(actual, name), getattr(generated, name)
            require(set(a) == set(b) and all(same_fields(a[k].raw_fields(), b[k].raw_fields()) for k in a),
                    'Metadata differs from actual current aerodynamic input: '+name)
        write_caero_trim(metadata, config, path)
        generated_trim = read_bulk(path)
        for name in ('aesurf', 'aestats'):
            a, b = getattr(controls, name), getattr(generated_trim, name)
            require(set(a) == set(b) and all(same_fields(a[k].raw_fields(), b[k].raw_fields()) for k in a),
                    'Current control definitions differ from checked metadata: '+name)
    require(all(set(s.ids).issubset(model.nodes) for s in actual.sets.values()),
            'A spline refers to a missing structural GRID.')
    # Preserve native geometry and hinge coordinates. Only AEROS moment reference moves.
    actual.monitor_points.clear()
    actual.aecomps.clear()
    reference_id = actual.aeros.rcsid
    require(reference_id == metadata.aeros_rcsid and reference_id != 0,
            'Current aerodynamic reference coordinate is inconsistent.')
    old_reference = actual.coords.pop(reference_id)
    actual.add_card(_reference_coordinate(reference_id, cg, config.trim_reference_frame), 'CORD2R')
    new_reference = actual.coords[reference_id]
    require(all(np.allclose(getattr(old_reference, end)-old_reference.e1,
                            getattr(new_reference, end)-new_reference.e1, rtol=1e-12, atol=1e-12)
                for end in ('e2', 'e3')), 'Aerodynamic reference orientation changed.')
    for name, component in metadata.monitor_components.items():
        patch = next(p for p in metadata.patches if p.component_name == component)
        region = 'REG'+name[-3:]
        actual.add_aecomp(region, 'AELIST', [patch.aelist_id])
        actual.add_monpnt1(name, component, '123456', region, [0., 0., 0.], cp=reference_id, cd=0)
    actual.add_aecomp('ALLAERO', 'AELIST', sorted(actual.aelists))
    actual.add_monpnt1('TOTAL', 'All lifting surfaces at structural CG', '123456', 'ALLAERO',
                       [0., 0., 0.], cp=reference_id, cd=0)
    write_bulk_include(actual, directory/'caero_aerodynamic_model.bdf', size=16)
    # The previous trim state and its derivative database are deliberately not copied.
    controls.trims.clear()
    controls.add_trim(config.trim_id, FLIGHT['mach'], FLIGHT['dynamic_pressure_Pa'],
        ['ANGLEA', 'PITCH', 'URDD5'], [math.radians(10.), 0., 0.], aeqr=1.)
    trim = controls.trims.pop(config.trim_id)
    write_bulk_include(controls, directory/'caero_trim.bdf', size=16,
        prefix_lines=format_bdf_card(trim.raw_fields(), size=16))
    return metadata


def fresh_native(directory, solution, inputs):
    outputs = [directory/f'main_sol{solution}.{s}' for s in ('f06', 'f04', 'log', 'op2')]
    return (all(p.is_file() and p.stat().st_size for p in outputs)
            and min(p.stat().st_mtime_ns for p in outputs) >= max(p.stat().st_mtime_ns for p in inputs))


def solve_case(config, directory, solution, inputs, reader, state):
    reused = fresh_native(directory, solution, inputs)
    if reused:
        try:
            completed(directory, f'main_sol{solution}', zona=solution == 144)
            result = reader()
            state['native_completion_status'] = 'PASS'
        except (ValueError, RuntimeError):
            reused = False
    state.update(status='RUNNING', reused_native=reused)
    print(f'{"Read native" if reused else "MSC SOL"+str(solution)}: {directory}', flush=True)
    try:
        if not reused:
            run = run_nastran(directory, config, bdf_filename=f'main_sol{solution}.bdf')
            completed(directory, f'main_sol{solution}', run, zona=solution == 144)
            require(fresh_native(directory, solution, inputs), 'Native outputs predate revised inputs.')
            state['elapsed_seconds'] = run.elapsed_seconds
            state['native_completion_status'] = 'PASS'
            result = reader()
        state['status'] = 'PASS'
        return result
    except Exception as exc:
        state.update(status='FAIL', error=str(exc))
        raise


def read_trim(config, model, aero, mass, directory, analysis):
    from Nastran.caero_model import write_trim_solution_summary
    from Nastran.trim_diagnostics import write_trim_audit
    text = (directory/'main_sol144.f06').read_text(errors='replace')
    checks = native_mass_check(text, mass['mass_kg'], mass['cg_m'])
    require(all(r['status'] == 'PASS' for r in checks), 'Revised SOL144 mass / CG mismatch.')
    local = copy.deepcopy(config)
    local.output_dir = str(analysis.parent)
    write_trim_solution_summary(directory/'main_sol144.f06', analysis/'trim_solution_summary.csv', 30.)
    audit = write_trim_audit(directory/'main_sol144.f06', aero, local,
                             actual_mass_kg=mass['mass_kg'], save_details=False)
    numerical = [r for r in audit['checks'] if r['check'] not in ('control_authority', 'small_disturbance_range')]
    require(numerical, 'Missing revised trim numerical checks.')
    coefficients, loads, extraction = extract_aerodynamic_results(directory/'main_sol144.f06',
        directory/'caero_aerodynamic_model.bdf', FLIGHT, analysis)
    output = _op2(directory/'main_sol144.op2', ['displacements'])
    require(len(output.displacements) == 1, 'Missing / ambiguous revised static displacement.')
    table = next(iter(output.displacements.values()))
    require(table.data.shape == (1, len(table.node_gridtype), 6) and np.isfinite(table.data).all()
            and {int(n) for n, kind in table.node_gridtype if int(kind) == 1} == set(model.nodes),
            'Revised native displacement coverage or finiteness failed.')
    reference = displacement_reference(model, mass['cg_m'], table,
                                        constraints=directory/'constraints.bdf')
    with (analysis/'trim_solution_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        trim = {r['label']: r for r in csv.DictReader(stream)}
    case = dict(directory=str(directory), displacements=output.displacements, coefficients=coefficients,
        loads=loads, trim=trim, checks=checks+audit['checks']+extraction,
        balance=audit['balance'], reference=reference)
    failures = [r for r in numerical if r['status'] != 'PASS']
    if failures:
        raise TrimNumericalFailure(case, failures)
    return case


@output_entry
def run_revision(config, *, run_requested=False):
    options = settings(config)
    root = options['root']
    analysis = root/'results_analysis'
    summary = dict(label=LABEL, status='PREPARING', numerical_status='NOT_RUN',
        run_requested=bool(run_requested), adoption_status='NOT_ADOPTED',
        final_case='mesh_7296', final_directory=str(root/'mesh_7296'),
        flight_condition=FLIGHT, mesh_status='NOT_RUN', tolerance_status='NOT_RUN',
        solver_tolerance_status='NOT_RUN', modal_count_status='NOT_RUN', jobs={})
    modal_rows, case = [], None
    try:
        print('Reading adopted material structure and merged component roles...', flush=True)
        model, roles, old_mass, supports, sources = current_source(config, options)
        summary.update(sources=sources, source_structure=sources['source_structure'])
        revised, changes, counts = revise_thickness(model, roles, options['thickness_m'])
        require(counts == EXPECTED_COUNTS, f'Thickness selection counts differ: {counts}.')
        print(f'Thickness selection: {counts}; checking unchanged structure...', flush=True)
        check_revision(model, revised, roles, options['thickness_m'])
        require(_connection_rows_accepted(_connection_audit(revised)), 'Disconnected structural material.')
        with preserve_identical_inputs([root/'structure.bdf']):
            revised.write_bdf(str(root/'structure.bdf'), size=16)
        revised = _read_structure(root/'structure.bdf')
        check_revision(model, revised, roles, options['thickness_m'])
        mass = _model_mass(revised)
        print(f'Material mass: {old_mass["mass_kg"]:.6f} -> {mass["mass_kg"]:.6f} kg; CG={mass["cg_m"]}', flush=True)
        require(np.linalg.eigvalsh(mass['inertia_cg_kg_m2']).min() > 0., 'Nonpositive revised inertia.')
        summary.update(thickness_counts=counts, modified_shell_count=sum(counts.values()),
            unchanged_shell_count=sum(e.type == 'CTRIA3' for e in model.elements.values())-sum(counts.values()),
            mass_before=old_mass, mass_properties=mass, thickness_changes=changes)
        write_csv(analysis/'shell_thickness_changes.csv', changes)
        write_csv(analysis/'structure_mass_comparison.csv', [dict(version=v, **m)
            for v, m in (('BEFORE', old_mass), ('THICKNESS_REVISED', mass))])
        local = trim_config(config, root/'mesh_7296', tuple(mass['cg_m']))
        # Existing conventional writer uses this reference-method switch only;
        # no hybrid pressure, derivative, database or execution path is entered.
        local.sol144_cbaero_hybrid = dict(trim_reference_method='fuselage_area_mean')
        for name, solution in (('sol103', 103), ('mesh_7296', 144)):
            directory = root/name
            directory.mkdir(parents=True, exist_ok=True)
            job = dict(status='PREPARED_NOT_RUN', solution=solution, directory=str(directory))
            if solution == 144:
                job.update(box_count=7296, sol144_aestol=1e-8)
            summary['jobs'][name] = job
            describe_task_directory(directory, '厚度修订整机自由—自由模态' if solution == 103 else
                '厚度修订整机、30 km、Ma4、固定10°攻角CAERO/ZONA51配平',
                parameters=dict(solution=solution, **({} if solution == 103 else dict(box_count=7296, sol144_aestol=1e-8))),
                inputs=[root/'structure.bdf'], depends_on=[sources['source_structure']] if solution == 103 else [root/'sol103'],
                outputs=[f'main_sol{solution}.{s}' for s in ('bdf', 'f06', 'f04', 'log', 'op2')], state=job)
        modal_dir, trim_dir = root/'sol103', root/'mesh_7296'
        with preserve_identical_inputs([modal_dir/'main_sol103.bdf']):
            write_case_control_deck(modal_dir/'main_sol103.bdf', sol=103, title='MA37 thickness revised free-free 50 modes',
                executive_lines=[], case_control_lines=['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1',
                    'METHOD=1', 'DISPLACEMENT(PLOT)=ALL'], bulk_lines=['PARAM,POST,-1', 'PARAM,GRDPNT,0',
                    'EIGRL,1,,,50,,,,MASS', "INCLUDE '../structure.bdf'"])
        trim_inputs = [trim_dir/n for n in ('main_sol144.bdf', 'constraints.bdf', 'caero_aerodynamic_model.bdf', 'caero_trim.bdf')]
        with preserve_identical_inputs(trim_inputs):
            aero = prepare_aero(local, options, revised, mass['cg_m'], sources, trim_dir)
            reference = write_mean_constraints(revised, mass['cg_m'], local, trim_dir/'constraints.bdf', supports)
            write_main_sol144_caero(local, trim_dir/'main_sol144.bdf', '../structure.bdf', None,
                'constraints.bdf', 'caero_aerodynamic_model.bdf', 'caero_trim.bdf')
        summary['reference_constraints'] = reference
        if run_requested:
            modal_inputs = [root/'structure.bdf', modal_dir/'main_sol103.bdf']
            modal, modal_rows, table = solve_case(config, modal_dir, 103, modal_inputs,
                lambda: read_native_modal(revised, modal_dir, 'thickness_revised', structure_path=root/'structure.bdf'),
                summary['jobs']['sol103'])
            summary['modal'] = modal
            summary['modal_status'] = 'PASS'
            mass['native_grdpnt_status'] = 'PASS'
            from Nastran.shell_thickness_results import publish_modes
            publish_modes(root, revised, table, modal_rows, roles)
            try:
                case = solve_case(local, trim_dir, 144, [root/'structure.bdf', *trim_inputs],
                    lambda: read_trim(local, revised, aero, mass, trim_dir, analysis), summary['jobs']['mesh_7296'])
                passed = True
            except TrimNumericalFailure as exc:
                case, passed = exc.case, False
                summary['error'] = str(exc)
            summary.update(status='PASS' if passed else 'FAIL', numerical_status='PASS' if passed else 'FAIL',
                adoption_status='ADOPTED' if passed else 'NOT_ADOPTED',
                trim_state={k: {f: row.get(f) for f in ('state', 'value', 'value_rad', 'value_deg', 'normal_load_factor')}
                            for k, row in case['trim'].items()}, balance=case['balance'],
                native_reference=case['reference'])
            summary['failed_checks'] = [r for r in case.get('checks', [])
                if r.get('status') == 'FAIL' and r.get('check') != 'control_authority']
            summary['iteration_checks'] = [r for r in case.get('checks', []) if r.get('check') in
                ('static_aeroelastic_equation_residual', 'effective_iteration_controls', 'requested_iteration_tolerance')]
            elevator = float(case['trim']['ELEV']['value_deg'])
            summary['elevator_status'] = 'OUTSIDE_ELEVATOR_LIMIT' if abs(elevator) > 30. else 'WITHIN_ELEVATOR_LIMIT'
            if passed and abs(elevator) > 30.:
                summary['status'] = 'OUTSIDE_ELEVATOR_LIMIT'
        else:
            summary['status'] = 'PREPARED_NOT_RUN'
        from Nastran.shell_thickness_results import publish_results
        publish_results(root, summary, model, revised, roles, modal_rows, case, aero)
    except Exception as exc:
        summary.update(status='FAIL', numerical_status='FAIL', adoption_status='NOT_ADOPTED', error=str(exc))
        from Nastran.shell_thickness_results import write_report
        write_report(root, summary, modal_rows)
    return summary
