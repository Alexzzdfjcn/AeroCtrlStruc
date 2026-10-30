"""Independent pressure continuation on the adopted material structure."""

import json
import os
import re
from pathlib import Path

import numpy as np

from Nastran import current_flutter as native
from Nastran import wide_mach_native as decks
from Nastran.wide_mach_atmosphere import pressure_state, Q_LEVELS_PA
from Nastran.wide_mach_execution import Jobs, checkpoint, validate_deck, NativeJobError
from Nastran.altitude_flutter import includes


LABEL = 'CURRENT_MA4_PRESSURE_SCAN'
TARGET = 'MA37_internal_plate_Ma4_qscan_sol145'
PRESSURES_PA = tuple(q*1000 for q in (1, 2, 5, 10, 15, 20, 30, 40, 50, 60,
    80, 100, 150/1.32, 125, 150, 175, 200, 225, 250, 275, 300, 325, 350, 375, 400))
COARSE_PRESSURES_PA = tuple(q*1000 for q in (1, 5, 10, 20, 40, 60, 80, 100,
    150, 200, 250, 300, 325, 350, 400))
COARSE_TARGET = 'MA37_internal_plate_Ma3_qscan_sol145'


def settings(config):
    raw = config.sol145_current_flutter
    path_mode = raw.get('pressure_path_mode', 'standard_atmosphere')
    native.require(path_mode in ('standard_atmosphere', 'fixed_velocity_density'), 'Unknown pressure path.')
    coarse = path_mode == 'fixed_velocity_density'
    expected = dict(mach=3. if coarse else 4., atmosphere_model=None if coarse else 'US1976', reference_density_kg_m3=.01801,
        normal_modes=50, modal_shift_scale_hz=8., epsilon=1e-5)
    native.require(config.unit_system == 'SI' and raw.get('flight_path_mode') == 'fixed_mach_qscan',
        'The pressure scan requires SI and fixed_mach_qscan.')
    native.require(all(raw.get(k, v) == v for k, v in expected.items()),
        'The pressure scan must retain its approved Mach/path, 50 MASS modes, SHFSCL=8 and EPS=1e-5.')
    native.require(raw.get('scan_strategy', 'coarse' if coarse else 'refined') == ('coarse' if coarse else 'refined'),
        'The pressure path and scan strategy do not match.')
    velocity = raw.get('fixed_velocity_m_s', 905.4171) if coarse else None
    native.require(not coarse or velocity == 905.4171, 'The Ma3 scan requires fixed V=905.4171 m/s.')
    agreed = COARSE_PRESSURES_PA if coarse else PRESSURES_PA
    levels = raw.get('pressure_levels_pa', list(agreed))
    native.require(len(levels) == len(agreed) and np.allclose(levels, agreed, rtol=1e-10, atol=1e-7),
        'The agreed pressure levels from 1 to 400 kPa are required.')
    paths = {k: (config.base_dir/raw[k]).resolve() for k in
        (('source_result_dir', 'k_reference_dir') if coarse else
         ('source_result_dir', 'reuse_root_scan_dir', 'reference_result_dir'))}
    target = config.output_dir_path.resolve()
    native.require(not config.output_dir_path.is_symlink() and target.name == (COARSE_TARGET if coarse else TARGET) and all(not target.is_relative_to(p) and
        not p.is_relative_to(target) for p in paths.values()), 'Pressure output overlaps a source or has the wrong name.')
    native.require(any(s.lower() == 'sysfield=mapio=no,report=yes,timing=yes'
        for s in config.nastran_command_args), 'The native command requires mapio=no, report=yes and timing=yes.')
    pilot = raw.get('pilot_case_name', 'pilot_q_400kpa')
    native.require(isinstance(pilot, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', pilot)
        and pilot.upper() not in {'CON', 'PRN', 'AUX', 'NUL',
            *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))},
        'pilot_case_name must be a safe single directory name.')
    from Nastran.pressure_flutter_io import scratch_directory
    scratch = scratch_directory(config)
    native.require(pilot == 'pilot_q_400kpa' or scratch is not None,
        'A recovery pilot requires an absolute dedicated scratch directory.')
    native.require(not coarse or (scratch is not None and any(
        a.lower() == 'sysfield=scr*(buffio=yes,raw=yes)' for a in config.nastran_command_args)),
        'The Ma3 scan requires dedicated scratch and buffered RAW I/O.')
    return dict(paths, target=target, pilot_case_name=pilot,
        scratch_directory=str(scratch) if scratch else None, coarse=coarse,
        pressure_path_mode=path_mode, scan_strategy='coarse' if coarse else 'refined',
        fixed_velocity_m_s=velocity, pressure_levels_pa=list(agreed), **expected)


def flight_state(options, q):
    if options.get('coarse'):
        velocity = options['fixed_velocity_m_s']
        return dict(mach=options['mach'], dynamic_pressure_pa=float(q), velocity_m_s=velocity,
            density_kg_m3=2*q/velocity**2, altitude_m=None, geopotential_altitude_m=None,
            temperature_k=None, pressure_pa=None, speed_of_sound_m_s=None)
    return pressure_state(4., q)


def flight_points(options=None):
    options = options or dict(pressure_levels_pa=PRESSURES_PA)
    points = [flight_state(options, q) for q in options['pressure_levels_pa']]
    return [dict(p, density_ratio=p['density_kg_m3']/decks.RHO_REF) for p in points]


def read_k(directory):
    model = native._read_model(directory/'flutter_parameters.bdf')
    ks = sorted({float(k) for card in model.mkaeros for k in card.reduced_freqs})
    native.require(len(ks) >= 91 and min(ks) > 0 and all(
        np.allclose(card.machs, [4.], rtol=0, atol=1e-12) for card in model.mkaeros),
        'The inherited Ma4 reduced-frequency table is incomplete.')
    return ks


def external_files(directory):
    if not (directory/'main_sol145.bdf').is_file():
        return []
    return list(dict.fromkeys([*includes(directory/'main_sol145.bdf'),
        *[directory/('main_sol145'+ext) for ext in ('.f06', '.f04', '.log', '.op2')],
        directory/'native_basis.op4']))


def read_external(directory, points, source, jobs, name, *, planned_scan=False):
    """Read individual native evidence; never invoke the cancelled orchestration."""
    paths = includes(directory/'main_sol145.bdf')
    shared = directory.parent.parent if planned_scan else directory.parent
    native.require((shared/'structure.bdf').read_bytes() == Path(source['records']['source_structure']).read_bytes(),
        'External result uses another structure.')
    actual = native._read_model(shared/'aero_flutter.bdf')
    for attribute in ('caeros', 'paeros', 'aefacts', 'splines', 'sets', 'coords'):
        native.require({k: c.raw_fields() for k, c in getattr(actual, attribute).items()} ==
            {k: c.raw_fields() for k, c in getattr(source['aero'], attribute).items()},
            'External aerodynamic mapping changed: '+attribute)
    native.require(actual.aero.rho_ref == decks.RHO_REF, 'External AERO reference density differs.')
    ks = read_k(directory) if planned_scan else sorted({float(k) for c in
        native._read_model(directory/'flutter_parameters.bdf').mkaeros for k in c.reduced_freqs})
    if planned_scan:
        saved = json.loads((shared/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        native.require(saved['jobs'].get('mach_4p00/pressure_scan', {}).get('status') == 'PASS',
            'The external root scan was not numerically accepted.')
        validate_deck(directory, points, ks, shared)
    native.completed(directory, 'main_sol145', zona=True)
    native.require(native.fresh_native(directory, paths), 'External result is stale or incomplete.')
    phi, transform, residual = decks.structural_basis(directory, source, jobs.common)
    rows = native.native_results(directory, dict(density_kg_m3=decks.RHO_REF,
        flight_path_mode='constant_altitude'), source, points, ks)
    decks.align_coordinates(rows, transform)
    output = native._op2(directory/'main_sol145.op2', ['eigenvectors'])
    checks = []
    for row in rows:
        row.update(source_case=name, result_origin='READ_ONLY_EXTERNAL_MA4')
        if row['root_type'] == 'oscillatory':
            row['physical_check'] = native.physical_check(directory, row, jobs.projector, output=output)
            checks.append(row['physical_check'])
    native.require(checks, 'The external physical complex modes are missing.')
    if jobs.common is None:
        jobs.common = phi
    return rows, dict(status='PASS', directory=str(directory), result_origin='READ_ONLY_EXTERNAL_MA4',
        root_records=len(rows), physical_vector_count=len(checks), basis_alignment_residual=residual,
        physical_projection_residual_max=max(c['projection_residual'] for c in checks),
        reused_native=True, physical_subcases=len(points), mach=4., task_kind='ROOT_SCAN')


def check_shared_aero(root, source):
    actual = native._read_model(root/'aero_flutter.bdf')
    for attribute in ('caeros', 'paeros', 'aefacts', 'splines', 'sets', 'coords'):
        native.require({k: c.raw_fields() for k, c in getattr(actual, attribute).items()} ==
            {k: c.raw_fields() for k, c in getattr(source['aero'], attribute).items()},
            'Shared aerodynamic mapping changed: '+attribute)
    native.require(actual.aero.rho_ref == decks.RHO_REF and actual.aero.sym_xz == 0
        and actual.aero.sym_xy == 0 and actual.aero.acsid == source['aero'].aeros.acsid
        and actual.aero.cref == source['aero'].aeros.cref, 'Shared dynamic AERO differs.')


class PressureJobs(Jobs):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.collected = []

    def _run_native(self, directory):
        from Nastran.pressure_flutter_io import preflight
        if self.options.get('scratch_directory'):
            try:
                self.result['scratch_preflight'] = preflight(Path(self.options['scratch_directory']))
            except Exception as error:
                self.result['scratch_preflight'] = dict(status='FAIL', error=str(error))
                raise
        return super()._run_native(directory)

    def _check_native_io(self, directory, state):
        if self.options.get('scratch_directory'):
            from Nastran.pressure_flutter_io import check_allocations
            try:
                state['scratch_allocation'] = check_allocations(directory, Path(self.options['scratch_directory']),
                    buffered_raw=any(a.lower() == 'sysfield=scr*(buffio=yes,raw=yes)' for a in self.config.nastran_command_args))
                if directory.name == self.options['pilot_case_name']:
                    self.result['io_recovery_status'] = 'PASS'
            except Exception as error:
                state['scratch_allocation'] = dict(status='FAIL', error=str(error))
                raise

    def solve(self, points, name):
        mach = self.options.get('mach', 4.)
        rows = self.scan(mach, points, kind=name, export_gaf=False)
        for row in rows:
            row['result_origin'] = f'CURRENT_MA{mach:g}_QSCAN_NATIVE'
        from Nastran.wide_mach_search import merge_pressure
        self.collected = merge_pressure(self.collected, rows)
        return rows

    def solve_many(self, pressures, name):
        return self.solve([flight_state(self.options, q) for q in pressures], name)


def run_pressure_scan(config, *, run_requested=False, postprocess_only=False):
    from Nastran import pressure_flutter_analysis as analysis
    from Nastran.pressure_flutter_results import publish
    options = settings(config)
    os.environ.setdefault('USERNAME', 'PC')
    os.environ.setdefault('PATHEXT', '.COM;.EXE;.BAT;.CMD')
    os.environ.setdefault('COMSPEC', str(Path(os.environ.get('SYSTEMROOT', 'C:/Windows'))/'System32/cmd.exe'))
    native.require(not (run_requested and postprocess_only), '--postprocess-only and --run are mutually exclusive.')
    root = options['target']
    pilot = options['pilot_case_name']
    coarse, mach = options['coarse'], options['mach']
    mach_dir = decks.name_for_mach(mach)
    result = dict(label='CURRENT_MA3_PRESSURE_SCAN' if coarse else LABEL, solution='sol145_current_flutter', flight_path_mode='fixed_mach_qscan',
        status='RUNNING' if run_requested or postprocess_only else 'PREPARING', numerical_status='NOT_RUN',
        run_requested=run_requested, postprocess_only=postprocess_only, solver_calls=0, jobs={}, matrix_index=[],
        frequency_extensions=0, matching_extra_points=0, frequency_approach_extra_points=0,
        final_case=None, final_directory=None, final_subcase=None, adoption_status='NOT_ADOPTED',
        elastic_flutter_status='NOT_EVALUATED', coupled_flutter_status='NOT_EVALUATED',
        mesh_status='NOT_RUN', modal_count_status='NOT_RUN', tolerance_status='NOT_RUN',
        normal_mode_count=50, elastic_mode_count=44, structural_damping=0., box_count=7296,
        mach=mach, atmosphere_model=options['atmosphere_model'], aero_reference_density_kg_m3=decks.RHO_REF,
        pressure_path_mode=options['pressure_path_mode'], scan_strategy=options['scan_strategy'],
        fixed_velocity_m_s=options['fixed_velocity_m_s'], base_pressure_count=len(options['pressure_levels_pa']),
        boundary_refinement_status='NOT_RUN' if coarse else 'NOT_EVALUATED',
        pk_epsilon=1e-5, pk_interpolation='TCUB', relative_pressure_bracket=None if coarse else .01,
        search_range_pa=[1000., 400000.], reused_pressure_points=0,
        pilot_case_name=pilot, pilot_status='NOT_RUN', io_recovery_status='NOT_RUN',
        scratch_directory=options['scratch_directory'],
        analysis_definition='FREE_FREE_UNDEFORMED_ZERO_PRESTRESS_LINEAR_LIFTING_SURFACES',
        cancelled_wide_mach_task_status='UNCHANGED_CANCELLED', sources={k: str(v) for k, v in options.items()
            if isinstance(v, Path) and k != 'target'})
    rows, reference, modes, ranked, approaches, boundaries = [], [], [], [], [], []
    protected, before, jobs = [], None, None
    try:
        source = native.source_inputs(config, dict(source=options['source_result_dir'], flight_path_mode='constant_altitude'))
        native.require(np.isclose(source['mass']['mass_kg'], 23489.480352, rtol=0, atol=1e-5), 'Wrong source mass.')
        from Nastran.flutter_search import damping_audit
        native.require(all(r['status'] == 'PASS' for r in damping_audit(source['model'])),
            'The pressure scan requires zero structural damping.')
        result.update(source_records=source['records'], mass_properties=source['mass'], source_numerical_status='PASS')
        protected = list(source['files'])
        if coarse:
            protected.append(options['k_reference_dir']/'flutter_parameters.bdf')
        else:
            protected += external_files(options['reuse_root_scan_dir'])+external_files(options['reference_result_dir'])
        historical = []
        for old_name in (('pilot_q_400kpa_interrupted',) if coarse else
                ('pilot_q_400kpa', 'pilot_q_400kpa_io_recovery', 'pilot_q_400kpa_io_trace', 'pilot_q_400kpa_close_trace')):
            old = root/mach_dir/old_name
            if pilot != old_name and old.is_dir():
                protected += [p for p in old.rglob('*') if p.is_file()]
                historical.append(dict(case=mach_dir+'/'+old_name, directory=str(old),
                    status='HISTORICAL_INTERRUPTED_NOT_RUN' if coarse else 'HISTORICAL_FAILURE_NOT_RUN',
                    reason=('PROCESS_ABSENT_NATIVE_INCOMPLETE_NO_ROOTS' if coarse else
                        'TRACE_ATTEMPT_INCOMPLETE' if old_name == 'pilot_q_400kpa_io_trace' else
                        'STOPPED_ON_SCR300_WRITE_STALL' if old_name == 'pilot_q_400kpa_close_trace' else
                        'BIOERS 1250 / STATUS=5 / SCRATCH access denied')))
        if historical:
            result['previous_failed_cases'] = historical
            result['previous_failed_case'] = historical[0]
            protected += [root/'results_analysis'/f for f in ('failure_diagnosis.md',
                'failure_diagnostic_readback.json', 'io_recovery_report.md', 'io_recovery_diagnostic_readback.json')]
        protected = [p for p in protected if p.is_file()]
        if not coarse:
            cancel_summary = options['reuse_root_scan_dir'].parent.parent/'results_analysis/analysis_summary.json'
            if cancel_summary.is_file():
                protected.append(cancel_summary)
        before = native.snapshot(protected)
        ks = read_k(options['k_reference_dir'] if coarse else options['reuse_root_scan_dir'])
        result['reduced_frequency_table'] = ks
        basis = next(iter(native._op2(Path(source['records']['modal_source_dir'])/'main_sol103.op2',
            ['eigenvectors']).eigenvectors.values()))
        jobs = PressureJobs(config, options, source, basis, ks, result, postprocess_only=postprocess_only)
        points = flight_points(options)
        if not coarse:
            expected = {i: dict(pressure_state(4., q), subcase=i) for i, q in enumerate(Q_LEVELS_PA, 1)}
            try:
                reused, state = read_external(options['reuse_root_scan_dir'], expected, source, jobs,
                    'reuse_ma4_pressure_scan', planned_scan=True)
                rows.extend(reused)
                result['jobs']['reuse_ma4_pressure_scan'] = state
                result['reused_pressure_points'] = len(expected)
            except (ValueError, OSError, KeyError) as error:
                result['jobs']['reuse_ma4_pressure_scan'] = dict(status='NOT_REUSED', error=str(error),
                    directory=str(options['reuse_root_scan_dir']), task_kind='ROOT_SCAN')
            old = dict(mach=4., density_kg_m3=.01801, density_ratio=1., velocity_m_s=1207.2228,
                dynamic_pressure_pa=.5*.01801*1207.2228**2, altitude_m=30000.)
            try:
                reference, state = read_external(options['reference_result_dir'], {1: old}, source, jobs,
                    'reference_30km_ma4')
                result['reference_state'] = dict(old, status='PASS', directory=str(options['reference_result_dir']))
            except (ValueError, OSError, KeyError) as error:
                result['reference_state'] = dict(old, status='NOT_AVAILABLE', error=str(error))
        result['planned_flight_points'] = points
        reused_q = {r['dynamic_pressure_pa'] for r in rows}
        missing = [p for p in points if not any(np.isclose(p['dynamic_pressure_pa'], q, rtol=1e-10) for q in reused_q)
            and p['dynamic_pressure_pa'] != 400000.]
        planned = [(pilot, [points[-1]]), ('pressure_scan', missing)]
        if not postprocess_only:
            native.require(not any((root/f).is_symlink() for f in ('structure.bdf', 'aero_flutter.bdf')),
                'Shared pressure inputs may not be symbolic links.')
            native.prepare_shared(dict(target=root, density_kg_m3=decks.RHO_REF), source)
        else:
            native.require((root/'structure.bdf').read_bytes() == Path(source['records']['source_structure']).read_bytes(),
                'Shared structure is missing or inconsistent.')
            check_shared_aero(root, source)
        for name, states in planned:
            if not states:
                continue
            result['jobs'][mach_dir+'/'+name] = dict(status='NOT_RUN', mach=mach, task_kind='ROOT_SCAN',
                physical_subcases=len(states), directory=str(root/mach_dir/name))
            if not postprocess_only:
                directory = root/mach_dir/name
                native.require(directory.resolve().is_relative_to(root.resolve()) and not directory.is_symlink()
                    and not any((directory/f).is_symlink() for f in ('main_sol145.bdf', 'flutter_parameters.bdf')),
                    'Native preparation leaves the managed output or uses symbolic inputs.')
                from Nastran.wide_mach_execution import accepted_k_values
                case_points = {i: dict(p, subcase=i) for i, p in enumerate(states, 1)}
                case_ks = accepted_k_values(directory, case_points, ks, root)
                actual = decks.write_deck(directory, mach, states, case_ks, export_gaf=False)
                validate_deck(directory, actual, case_ks, root)
        publish(root, config, result, rows, modes, ranked, approaches, boundaries, reference)
        if not run_requested and not postprocess_only:
            result['status'] = 'PREPARED_NOT_RUN'
        else:
            for name, states in planned:
                if states:
                    rows = analysis.merge(rows, jobs.solve(states, name))
                    checkpoint(root, result)
                if name == pilot:
                    result['pilot_status'] = 'PASS'
                    result['io_recovery_status'] = 'PASS' if options['scratch_directory'] else 'NOT_REQUIRED'
            native.require(all(any(np.isclose(r['dynamic_pressure_pa'], p['dynamic_pressure_pa'], rtol=1e-10)
                for r in rows) for p in points), 'The complete base pressure scan is missing states.')
            result['base_scan_status'] = 'PASS'
            checkpoint(root, result)
            evaluate = analysis.analyse_coarse if coarse else analysis.analyse
            rows, modes, ranked, approaches, boundaries, states = evaluate(rows, jobs, result)
            result.update(states, status='COMPLETE', numerical_status='PASS')
            accepted = [b for b in boundaries if b['status'] == ('COARSE_CROSSING' if coarse else 'BRACKETED') and
                b.get('identity_status' if coarse else 'first_boundary_status') == 'RESOLVED' and
                b.get('physical_classification') in ('ELASTIC', 'RIGID_ELASTIC_COUPLED')]
            if accepted:
                chosen = min(accepted, key=lambda b: b['q_estimate_pa'])
                result.update(final_case=chosen['final_case'], final_directory=str(Path(chosen['native_op2']).parent),
                    final_subcase=chosen['final_subcase'], selected_branch_id=chosen['matched_branch_id'])
            else:
                result.update(final_case=mach_dir+'/'+pilot,
                    final_directory=str(root/mach_dir/pilot), final_subcase=1,
                    selected_branch_id=ranked[0]['matched_branch_id'] if ranked else None)
            result['adoption_status'] = 'LINEAR_DIAGNOSTIC_RESULT'
    except Exception as error:
        if result['pilot_status'] != 'PASS' and result['jobs'].get(mach_dir+'/'+pilot, {}).get('status') == 'FAIL':
            result['pilot_status'] = 'FAIL'
            if options['scratch_directory'] and result['io_recovery_status'] != 'PASS':
                result['io_recovery_status'] = 'FAIL'
        result.update(status='FAIL', numerical_status='FAIL', adoption_status='NOT_ADOPTED',
            final_case=None, final_directory=None, final_subcase=None, error=f'{type(error).__name__}: {error}')
    finally:
        if result['status'] == 'FAIL' and jobs is not None and jobs.collected:
            from Nastran.wide_mach_search import merge_pressure
            rows = merge_pressure(rows, jobs.collected)
        if before is not None:
            result['source_preservation_status'] = 'PASS' if native.snapshot(protected) == before else 'FAIL'
            if result['source_preservation_status'] != 'PASS':
                result.update(status='FAIL', numerical_status='FAIL', final_case=None, final_directory=None,
                    adoption_status='NOT_ADOPTED', error='Protected source files changed.')
        publish(root, config, result, rows, modes, ranked, approaches, boundaries, reference)
    return result
