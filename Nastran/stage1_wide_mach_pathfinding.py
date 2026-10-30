"""Read-only Gate-1 audit and explicitly approved incremental SOL145 dispatch."""

import csv
import json
import re
import struct
from pathlib import Path

import numpy as np

from Nastran import current_flutter as native
from Nastran.altitude_flutter import includes
from Nastran.flutter_search import ModalProjector
from Nastran.structure_native import _op2, _read_model, native_mass_properties_f06
from Nastran.wide_mach_atmosphere import MACHS, frequency_plan, scan_matrix
from Nastran.wide_mach_screening import element_roles, modal_screen


LABEL = 'STAGE1_WIDE_MACH_PATHFINDING'
TARGET_NAME = 'MA37_stage1_wide_mach_pathfinding'


def settings(config):
    raw = dict(config.stage1_wide_mach_pathfinding)
    keys = {'structure_result_dir', 'flutter_result_dir', 'ase_definition_dir', 'historical_ms_dir'}
    approved = raw.pop('gate1_approved', False)
    native.require(type(approved) is bool, 'gate1_approved must be a boolean.')
    native.require(set(raw) == keys, 'Stage-1 configuration requires the four explicit source directories.')
    paths = {k: (config.base_dir/v).resolve() for k, v in raw.items()}
    target = config.output_dir_path.resolve()
    native.require(config.unit_system == 'SI' and target.name == TARGET_NAME,
        'Stage-1 output must be the independent MA37_stage1_wide_mach_pathfinding SI directory.')
    native.require(all(not target.is_relative_to(p) and not p.is_relative_to(target) for p in paths.values()),
        'Stage-1 output overlaps a protected source directory.')
    return dict(paths, target=target)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def op4_inventory(path):
    """Inspect actual matrix records, including MSC 64-bit-word OP4 files."""
    path = Path(path)
    with path.open('rb') as stream:
        marker = stream.read(4)
        if marker == struct.pack('<i', 48):
            rows = []
            stream.seek(0)
            while (marker := stream.read(4)):
                native.require(len(marker) == 4, 'Truncated OP4 marker: '+str(path))
                size = struct.unpack('<i', marker)[0]
                native.require(size >= 0, 'Invalid OP4 record length.')
                if size == 48:
                    data = stream.read(size)
                    cols, count, form, kind, name = struct.unpack('<4q16s', data)
                    if re.fullmatch(rb'[A-Z0-9_ ]{16}', name) and cols > 0 and count and 0 < form < 20 and kind in (1, 2, 3, 4):
                        rows.append(dict(matrix=name.decode().strip(), rows=abs(count), columns=cols,
                            form=form, numeric_kind=kind, word_size=64))
                else:
                    stream.seek(size, 1)
                native.require(stream.read(4) == marker, 'Corrupt/truncated OP4 record: '+str(path))
            native.require(rows, 'No native OP4 matrix headers found.')
            return rows
    from pyNastran.op4.op4 import read_op4
    result = []
    for name, item in read_op4(str(path), precision='double').items():
        matrix = item.data if hasattr(item, 'data') else item[1]
        result.append(dict(matrix=name, rows=matrix.shape[0], columns=matrix.shape[1], word_size=32))
    return result


def read_controls(source):
    from pyNastran.bdf.bdf import BDF
    summary = read_json(source['records']['source_summary'])
    deck = Path(summary['final_directory'])/'main_sol144.bdf'
    paths = includes(deck)
    model = BDF(debug=False)
    model.read_bdf(str(deck), xref=False, validate=False)
    surfaces = [v for v in model.aesurf.values() if v.label.upper() == 'ELEV']
    native.require(len(surfaces) == 1, 'Latest static input has no unique ELEV AESURF.')
    surface = surfaces[0]
    native.require(surface.aelist_id1 in model.aelists and surface.cid1 in model.coords,
        'Latest ELEV has missing AELIST or hinge coordinates.')
    box_ids = model.aelists[surface.aelist_id1].elements
    hinge = model.coords[surface.cid1]
    native.require(len(box_ids) == 256, 'Current 7296 elevator must contain 256 boxes.')
    return (dict(aesurf_id=surface.aesurf_id, label=surface.label, aelist_id=surface.aelist_id1,
        hinge_cid=surface.cid1, hinge_origin_basic_m=hinge.origin.tolist(),
        hinge_axis_basic=hinge.j.tolist(), box_count=len(box_ids),
        positive_direction='RIGHT_HAND_ROTATION_ABOUT_LOCAL_HINGE_Y; AESURF_EFF_INCLUDED',
        effectiveness=surface.eff, native_generalized_force_status='NOT_AVAILABLE',
        definition_files=[str(p) for p in paths if re.search(r'(?m)^AESURF\s', p.read_text(errors='replace'))]),
        [dict(box_id=int(n), aesurf_id=surface.aesurf_id, hinge_cid=surface.cid1,
            input_units='rad', definition_source=str(deck)) for n in box_ids], paths)


def modal_projector(basis):
    """Use the already-read physical SOL103, avoiding an unnecessary OP2 reload."""
    ids = sorted(int(n) for n, kind in basis.node_gridtype if kind == 1)
    selected = [ids[i] for i in np.linspace(0, len(ids)-1, min(2000, len(ids)), dtype=int)]
    # Build an explicit GRID lookup; OP2 ordering is not a structural node index.
    positions = {int(n): i for i, (n, kind) in enumerate(basis.node_gridtype)}
    projector = object.__new__(ModalProjector)
    projector.dofs = [(n, c) for n in selected for c in range(6)]
    projector.matrix = np.array([basis.data[:, positions[n], c] for n, c in projector.dofs], dtype=float)
    native.require(np.linalg.matrix_rank(projector.matrix) == 50, 'Physical modal projection has insufficient rank.')
    projector.inverse = np.linalg.pinv(projector.matrix, rcond=1e-10)
    return projector


def physical_mode_weights(directory, row, projector, output):
    check = native.physical_check(directory, row, projector, output=output)
    pole = complex(row['eigenvalue_real'], abs(row['eigenvalue_imag']))
    choices = [(abs(complex(real, abs(imag))-pole), table, i)
        for table in output.eigenvectors.values() if np.iscomplexobj(table.data) and table.isubcase == row['subcase']
        for i, (real, imag) in enumerate(zip(table.eigrs, table.eigis))]
    _, table, i = min(choices, key=lambda item: item[0])
    # enumerate pairs explicitly (GRID IDs, rather than OP2 array offsets).
    ids = {int(n): j for j, (n, kind) in enumerate(table.node_gridtype)}
    shape = np.array([table.data[i, ids[n], c] for n, c in projector.dofs])
    coefficients = projector.inverse@shape
    weights = abs(coefficients)**2/np.sum(abs(coefficients)**2)
    return weights, check


def audit_existing(config, options, source, basis):
    root = options['flutter_result_dir']
    summary_path = root/'results_analysis/analysis_summary.json'
    summary = read_json(summary_path)
    native.require(summary.get('numerical_status') == 'PASS' and len(summary['cases']) == 22,
        'Expected 22 numerically accepted source SOL145 cases.')
    native.require(Path(summary['sources']['source_structure']).resolve() ==
        Path(source['records']['source_structure']).resolve(), 'Flutter reference uses another structural version.')
    native.require((root/'structure.bdf').read_bytes() == Path(source['records']['source_structure']).read_bytes(),
        'Flutter dynamic structure differs from the current adopted material structure.')
    dynamic = _read_model(root/'aero_flutter.bdf')
    for attribute in ('caeros', 'splines', 'sets', 'paeros', 'aefacts', 'coords'):
        native.require({k: v.raw_fields() for k, v in getattr(dynamic, attribute).items()} ==
            {k: v.raw_fields() for k, v in getattr(source['aero'], attribute).items()},
            'Source dynamic aerodynamic geometry/mapping differs: '+attribute)
    native.require(not any((dynamic.spcs, dynamic.mpcs, dynamic.suport, dynamic.suport1, dynamic.trims, dynamic.loads)),
        'Dynamic aerodynamic include contains trim constraints or loads.')
    names = ['mach_4']+[n for n in summary['cases'] if n != 'mach_4']
    files = [summary_path, root/'structure.bdf', root/'aero_flutter.bdf']
    for name in names:
        directory = Path(summary['cases'][name]['directory']).resolve()
        native.require(directory == root/name, 'Source case points outside its registered directory.')
        files += includes(directory/'main_sol145.bdf')
        files += [directory/('main_sol145'+s) for s in ('.f06', '.f04', '.log', '.op2')]
        files += list(directory.glob('*.op4'))
    files = list(dict.fromkeys(files))
    before = native.snapshot(files)
    common, roots, states, matrices, physical = None, [], [], [], []
    projector = modal_projector(basis)
    mode_growth_weight = np.zeros(50)
    for name in names:
        directory = root/name
        print('Read-only native audit:', name, flush=True)
        native.completed(directory, 'main_sol145', zona=True)
        paths = includes(directory/'main_sol145.bdf')
        native.require(root/'structure.bdf' in paths and root/'aero_flutter.bdf' in paths,
            'Actual flutter INCLUDE does not reference the expected shared structure/aerodynamics.')
        native.require(native.fresh_native(directory, paths), 'Source native result predates an actual input.')
        parameters = _read_model(directory/'flutter_parameters.bdf')
        method = parameters.methods[1]
        native.require(method.nd == 50 and method.norm == 'MASS' and method.shfscl == 8.,
            'Source SOL145 does not retain the approved 50 MASS / SHFSCL=8 basis.')
        native.require(not any((parameters.spcs, parameters.mpcs, parameters.suport, parameters.suport1,
                               parameters.trims, parameters.loads)), 'Source flutter parameters inherit trim data.')
        job = summary['jobs'][name]
        opts = dict(flight_path_mode='constant_altitude', mach=job['mach'], density_kg_m3=job['density_kg_m3'])
        points = {1: native.flight_point(opts, job['velocity_m_s'])}
        group = native.native_results(directory, opts, source, points, summary['reduced_frequency_table'])
        phi, mass, stiffness = native.read_native_basis(directory/'native_basis.op4', 50)
        native.require(mass.shape == stiffness.shape == (50, 50) and np.isfinite(stiffness).all()
            and np.max(abs(mass-np.eye(50))) < 1e-5, 'Invalid source generalized MASS matrices.')
        normal = native.read_modal_eigenvalues_f06(directory/'main_sol145.f06')
        native.require(np.allclose(np.diag(stiffness), [normal[i]['eigenvalue'] for i in range(1, 51)],
            rtol=2e-6, atol=1e-6) and np.linalg.matrix_rank(phi[:, :6]) == 6,
            'Source modal stiffness or six-dimensional rigid space is inconsistent.')
        common = phi if common is None else common
        transform, residual = native.align_basis(common, phi, 50)
        for row in group:
            row['source_case'] = name
            if row['coefficients'] is not None:
                row['coefficients'] = transform@row['coefficients']
                row['coefficients'] /= np.linalg.norm(row['coefficients'])
        native_mass = native_mass_properties_f06(directory/'main_sol145.f06')
        for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
            native.require(np.allclose(native_mass[key], source['native_mass'][key], rtol=2e-6, atol=2e-6),
                'Source SOL145 mass convention mismatch: '+key)
        for op4 in sorted(directory.glob('*.op4')):
            matrices += [dict(source_case=name, file=str(op4), **record) for record in op4_inventory(op4)]
        if name in ('mach_4', summary['final_case']):
            output = _op2(directory/'main_sol145.op2', ['eigenvectors'])
            for row in group:
                if row['root_type'] != 'oscillatory':
                    continue
                weights, check = physical_mode_weights(directory, row, projector, output)
                physical.append(dict(source_case=name, native_branch=row['branch'],
                    frequency_hz=row['frequency_hz'], **check))
                if row['P_RB'] > row['P_EL'] and native.resolved_sign(row) == 1:
                    mode_growth_weight = np.maximum(mode_growth_weight, weights)
        oscillatory = [r for r in group if r['root_type'] == 'oscillatory']
        elastic = [r for r in oscillatory if r['root_class'] == 'ELASTIC_COMPLEX']
        rigid = [r for r in oscillatory if r['root_class'] == 'RIGID_COMPLEX']
        worst = max(elastic, key=lambda r: r['nastran_damping_g'])
        body = max(rigid, key=lambda r: r['nastran_damping_g']) if rigid else None
        states.append(dict(source_case=name, **points[1], status='PASS', native_root_count=len(group),
            finite_pole_count=sum(2 if r['root_type'] == 'oscillatory' else 1 for r in group),
            elastic_branch_count=len(elastic), elastic_max_g=worst['nastran_damping_g'],
            elastic_frequency_hz=worst['frequency_hz'],
            positive_elastic_roots=sum(native.resolved_sign(r) == 1 for r in elastic),
            rigid_oscillation_g=body['nastran_damping_g'] if body else None,
            rigid_oscillation_growth_s_inverse=body['eigenvalue_real'] if body else None,
            rigid_oscillation_frequency_hz=body['frequency_hz'] if body else None,
            rigid_oscillation_elastic_fraction=body['P_EL'] if body else None,
            positive_real_roots=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance'] for r in group),
            basis_alignment_residual=residual, numerical_scope='EXISTING_30KM_SINGLE_DENSITY_ONLY'))
        roots += group
    native.require(native.snapshot(files) == before, 'A protected flutter source file changed.')
    native.require(all(m['matrix'] in ('MHH', 'KHH', 'PHDH') for m in matrices),
        'Unexpected additional native matrices: audit availability before changing the extraction plan.')
    return dict(roots=roots, states=states, matrices=matrices, physical=physical,
        mode_growth_weight=mode_growth_weight, files=files, source_summary=summary,
        source_preservation_status='PASS')


def proposed_jobs(options, points, k_values):
    jobs = []
    order = [4.]+[m for m in MACHS if m != 4.]
    for mach in order:
        name = 'mach_'+f'{mach:.2f}'.replace('.', 'p')
        states = [p for p in points if p['mach'] == mach]
        for kind in ('pressure_scan', 'control_matrix_export'):
            jobs.append(dict(case=name+'/'+kind, mach=mach, solution=145,
                directory=str(options['target']/name/kind), task_kind=kind,
                aerodynamic_method=states[0]['aerodynamic_method'], physical_states=len(states) if kind == 'pressure_scan' else 0,
                q_min_pa=states[0]['dynamic_pressure_pa'], q_max_pa=states[-1]['dynamic_pressure_pa'],
                k_count=len(k_values), k_min=k_values[0], k_max=k_values[-1],
                normal_modes=50, modal_shift_scale_hz=8., pk_method='PK', pk_interpolation='TCUB', epsilon=1e-5,
                status='NOT_RUN_GATE1', required_sysfield='mapio=no,report=yes,timing=yes',
                purpose='MATCHED_RHO_V_SUBCASES' if kind == 'pressure_scan' else
                    'NATIVE_QHH_QHDELTA_AND_SPLINE_PROJECTION; NOT_AN_ADDITIONAL_ROOT_SCAN'))
    return jobs


def root_rows(roots):
    fields = ('source_case', 'mach', 'velocity_m_s', 'dynamic_pressure_pa', 'density_kg_m3',
        'branch', 'root_type', 'root_class', 'frequency_hz', 'nastran_damping_g', 'eigenvalue_real',
        'eigenvalue_imag', 'P_RB', 'P_EL', 'stability_status', 'sigma_tolerance', 'g_tolerance',
        'dominant_mode', 'second_mode', 'native_f06', 'native_op2')
    return [{key: row.get(key) for key in fields} for row in roots]


def run_pathfinding(config, *, run_requested=False, postprocess_only=False):
    options = settings(config)
    approved = config.stage1_wide_mach_pathfinding.get('gate1_approved', False)
    if run_requested and postprocess_only:
        raise ValueError('--postprocess-only and --run are mutually exclusive.')
    if approved and (run_requested or postprocess_only):
        from Nastran.wide_mach_execution import run_incremental
        return run_incremental(config, options, run_requested=run_requested, postprocess_only=postprocess_only)
    if run_requested:
        raise ValueError('门禁1尚未批准：请先审阅step1_readonly_audit_report.md及30项新增任务清单；'
            '本轮仅实施第一步只读审计，不调用求解器。第二步在用户明确确认后接续。')
    from Nastran.wide_mach_results import publish
    result = dict(label=LABEL, solution='stage1_wide_mach_pathfinding',
        status='AUDITING', audit_status='RUNNING', numerical_status='NOT_RUN_NEW_SOL145',
        source_numerical_status='NOT_CHECKED', run_requested=False, postprocess_only=postprocess_only,
        phase='STEP1_READONLY_AUDIT', gate1_status='APPROVED' if approved else 'AWAITING_USER_CONFIRMATION', solver_calls=0,
        wide_mach_scan_status='NOT_RUN_GATE1', modal_selection_status='PRELIMINARY_ONLY',
        rfa_status='NOT_RUN_GAF_AND_CONTROL_MISSING', state_space_status='NOT_RUN',
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        normal_mode_count=50, elastic_mode_count=44, final_case='step1_readonly_audit',
        final_directory=str(options['target']/'results_analysis'), adoption_status='DIAGNOSTIC_ONLY',
        sources={k: str(v) for k, v in options.items() if k != 'target'},
        data_availability={'native_aero_phi': 'NOT_AVAILABLE', 'Qhh': 'NOT_AVAILABLE',
            'Qee': 'NOT_AVAILABLE', 'Qre': 'NOT_AVAILABLE', 'Qer': 'NOT_AVAILABLE',
            'Qhdelta': 'NOT_AVAILABLE', 'D1JE_D2JE': 'GEOMETRIC_INPUT_DEFINITION_ONLY'},
        search_definition=dict(machs=list(MACHS), pressure_max_pa=150000., design_q_pa=150000./1.32,
            margin_factor=1.32, relative_pressure_bracket=.01, matching_extra_limit=32,
            candidate_refinement_limit=16, frequency_extensions_limit=2,
            standard_atmosphere='US_STANDARD_ATMOSPHERE_1976', nonnegative_altitude_only=True),
        reduction_definition=dict(rigid_modes=6, elastic_candidates=[8, 9, 10],
            ms_lag_state_candidates=[4, 6, 8, 10, 12], rms_tolerance=.01, point_tolerance=.05,
            state_count='2*(6+n_elastic)+n_aerodynamic_lag; NO_ACTUATOR_STATES',
            selected_modes=None, anchors=None))
    tables, before = {}, None
    try:
        source = native.source_inputs(config, dict(source=options['structure_result_dir'],
            flight_path_mode='constant_altitude'))
        result.update(mass_properties=source['mass'], source_records=source['records'])
        role_path = options['structure_result_dir']/'results_analysis/revised_element_roles.csv'
        old_sensor = options['ase_definition_dir']/'sensor_definition.csv'
        old_elevator = options['ase_definition_dir']/'elevator_aero_definition.csv'
        old_rank = options['historical_ms_dir']/'minimum_state_rank_capacity.csv'
        old_report = options['historical_ms_dir']/'minimum_state_report.md'
        protected = list(dict.fromkeys(source['files']+[role_path, old_sensor, old_elevator, old_rank, old_report]))
        before = native.snapshot(protected)
        native.require(np.isclose(source['mass']['mass_kg'], 23489.480352, rtol=0, atol=1e-5),
            'Stage-1 does not reference the approved 23.489 t structure.')
        roles = element_roles(role_path, source['model'])
        modal_dir = Path(source['records']['modal_source_dir'])
        output = _op2(modal_dir/'main_sol103.op2', ['eigenvectors'])
        basis = next(iter(output.eigenvectors.values()))
        ranking, surfaces, imu, supports, geometry = modal_screen(source['model'], source['aero'],
            basis, source['modes'], roles, source['mass']['cg_m'])
        controls, elevator_boxes, control_paths = read_controls(source)
        extra = [p for p in control_paths if p not in protected]
        before.update(native.snapshot(extra))
        protected += extra
        existing = audit_existing(config, options, source, basis)
        points = scan_matrix()
        k_values = native.written_k_values(frequency_plan(existing['source_summary']['reduced_frequency_table'],
            max(m['frequency_hz'] for m in source['modes'].values()), source['aero'].aeros.cref, points))
        for row in ranking:
            row['existing_30km_max_source_mode_weight_in_growing_rigid_oscillation'] = float(
                existing['mode_growth_weight'][row['mode_id']-1])
        old_sensor_rows = read_csv(old_sensor)
        old_elevator_rows = read_csv(old_elevator)
        old_rank_rows = read_csv(old_rank)
        native.require(len(old_elevator_rows) == 64 and old_sensor_rows and old_rank_rows,
            'Historical control/sensor/MS comparison records are incomplete.')
        # Reading the explanatory report preserves the distinction between rank and fit success.
        report_text = old_report.read_text(encoding='utf-8')
        native.require('TRAIN' in str(old_rank_rows) and '22' in report_text, 'Historical MS rank scope is unclear.')
        capacity = [dict(dataset='HISTORICAL_79T_1824BOX_MA0P6', elastic_modes=44,
            aerodynamic_states=int(r['aerodynamic_state_count']), necessary_output_rank=int(r['necessary_output_rank']),
            training_objective_lower_bound=float(r['training_objective_lower_bound']),
            necessary_objective_limit=float(r['necessary_objective_limit']), status='HISTORICAL_FAIL',
            scope='OTHER_STRUCTURE_AND_AERO; NOT_REUSED_AS_CURRENT_CAPACITY') for r in old_rank_rows]
        capacity += [dict(dataset='CURRENT_23P489T_7296BOX', elastic_modes=n,
            aerodynamic_states=None, necessary_output_rank=None, training_objective_lower_bound=None,
            necessary_objective_limit=.0004, status='NOT_RUN_GAF_AND_CONTROL_MISSING',
            scope='ELASTIC_BLOCK' if n == 44 else 'CORE_ELASTIC_AND_SEPARATE_6RB_AUGMENTED_AUDIT')
            for n in (44, 8, 9, 10)]
        envelope = []
        for mach in MACHS:
            available = [s for s in existing['states'] if abs(s['mach']-mach) < 1e-10]
            planned = [p for p in points if p['mach'] == mach]
            state = available[0] if available else {}
            envelope.append(dict(mach=mach, planned_q_min_pa=planned[0]['dynamic_pressure_pa'],
                planned_q_max_pa=planned[-1]['dynamic_pressure_pa'], planned_state_count=len(planned),
                design_q_reachable=planned[0]['design_q_reachable'],
                existing_source_case=state.get('source_case'), existing_q_pa=state.get('dynamic_pressure_pa'),
                existing_elastic_max_g=state.get('elastic_max_g'),
                existing_rigid_oscillation_g=state.get('rigid_oscillation_g'),
                q_rigid_osc_pa=None, q_f_elastic_pa=None, max_tested_q_g=None,
                scan_status='NOT_RUN_GATE1', data_scope='EXISTING_30KM_ONLY' if state else 'NO_CURRENT_NATIVE_STATE',
                anchor_status='NOT_SELECTED'))
        tables = dict(modal_screening_ranking=ranking, skin_region_modal_participation=surfaces,
            virtual_imu_support_nodes=supports, elevator_box_definition=elevator_boxes,
            planned_flight_points=points, proposed_native_tasks=proposed_jobs(options, points, k_values),
            proposed_reduced_frequencies=[dict(index=i+1, reduced_frequency=k) for i, k in enumerate(k_values)],
            existing_30km_states=existing['states'], existing_30km_roots=root_rows(existing['roots']),
            existing_native_matrix_inventory=existing['matrices'],
            existing_physical_mode_verification=existing['physical'],
            wide_mach_stability_envelope=envelope, reduced_ms_capacity_audit=capacity)
        native.require(native.snapshot(protected) == before, 'A protected structure/history source file changed.')
        result.update(status='GATE1_APPROVED_STEP2_NOT_RUN' if approved else 'AWAITING_GATE1_APPROVAL', audit_status='PASS', source_numerical_status='PASS',
            source_preservation_status='PASS', modal_status='SOURCE_RECHECK_PASS',
            reused_native_cases=len(existing['states']), material_element_count=len(roles),
            geometry_screen=geometry, virtual_imu=imu, elevator_definition=controls,
            historical_definition=dict(sensor_grid=old_sensor_rows[0]['grid'], elevator_box_count=len(old_elevator_rows),
                ms_necessary_output_rank=22, scope='DEFINITION_AND_METHOD_COMPARISON_ONLY'),
            model_counts=dict(GRID=len(source['model'].nodes), CTRIA3=sum(e.type == 'CTRIA3' for e in source['model'].elements.values()),
                CBEAM=sum(e.type == 'CBEAM' for e in source['model'].elements.values()), RBE3=len(source['model'].rigid_elements)),
            proposed_execution=dict(base_solver_tasks=30, root_scan_tasks=15, matrix_export_tasks=15,
                base_physical_states=len(points), first_mach=4., pk_epsilon=1e-5, pk_interpolation='TCUB',
                required_sysfield='mapio=no,report=yes,timing=yes', k_count=len(k_values),
                k_min=k_values[0], k_max=k_values[-1], root_subcases_one_rho_mach_velocity_tuple_each=True,
                legacy_native_tasks_resubmitted=0, adaptive_counts='32 matching points total; 16 rounds/candidate; 2 k extensions'),
            existing_result_findings=dict(positive_elastic_root_records=sum(s['positive_elastic_roots'] for s in existing['states']),
                positive_real_root_records=sum(s['positive_real_roots'] for s in existing['states']),
                physical_shape_records=len(existing['physical']),
                scope='22_EXISTING_30KM_CASES_ONLY; NOT_WIDE_MACH_OR_HIGH_Q_VALIDATION'))
    except Exception as error:
        result.update(status='FAIL', audit_status='FAIL', error=f'{type(error).__name__}: {error}',
            source_preservation_status='NOT_COMPLETED', modal_selection_status='NOT_PUBLISHED',
            final_case=None, final_directory=None)
        if before is not None:
            result['source_preservation_status'] = 'PASS' if native.snapshot(protected) == before else 'FAIL'
    publish(options['target'], config, result, tables)
    return result
