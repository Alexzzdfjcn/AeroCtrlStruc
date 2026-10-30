"""Native Ma=4 trim of independently verified, self-weight structural models."""

from Nastran.output_layout import result_path, open_result, read_result_text, result_exists, write_result_text

import copy
import csv
import json
import math
import pickle
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran.case_control import write_main_sol144_caero
from Nastran.caero_model import (_reference_coordinate, write_caero_aerodynamic_model,
                                write_caero_trim, write_trim_solution_summary)
from Nastran.runner import run_nastran
from Nastran.sol144_ma4 import FLIGHT, comparison_rows, read_csv, sha256
from Nastran.sol144_results import (aerodynamic_coefficients, extract_aerodynamic_results,
                                  print_half_width, write_csv)
from Nastran.trim_diagnostics import FLOAT, stability_derivatives, write_trim_audit


SCOPE = 'SELF_WEIGHT_ONLY'
SUMMARY_FIELDS = ['configuration', 'scope', 'status', 'mass_kg', 'cg_x_m', 'cg_y_m',
                  'cg_z_m', 'mesh_status', 'solver_tolerance_status', 'final_directory']
COMPARISON_FIELDS = ['configuration', 'scope', 'coordinate_system', 'coefficient',
                     'rigid', 'elastic_increment', 'elastic_total', 'q_Pa', 'mass_kg',
                     'reference_x_m', 'reference_y_m', 'reference_z_m', 'source_f06']
CONTRIBUTION_FIELDS = ['configuration', 'scope', 'coefficient', 'variable', 'input_value',
                       'rigid_derivative', 'elastic_derivative', 'increment_contribution',
                       'printing_bound', 'source_f06']


def _empty_csv(path, fields):
    with open_result(Path(path), 'w', encoding='utf-8-sig', newline='') as stream:
        csv.DictWriter(stream, fieldnames=fields).writeheader()


def _gates_pass(prepared):
    """The caller must supply evidence that geometry, static and modal gates passed."""
    gates = prepared.get('verification_gates')
    return (prepared.get('status') == prepared.get('gate_status') == 'PASS'
            and (gates is None or all(gates.get(name) == 'PASS'
                                     for name in ('geometry', 'static', 'modal'))))


def actual_mass(prepared, configuration):
    record = prepared['masses'][configuration]
    mass = float(record['mass_kg'])
    cg = tuple(float(value) for value in record['cg_m'])
    if mass <= 0 or not math.isfinite(mass) or len(cg) != 3 or not all(map(math.isfinite, cg)):
        raise ValueError('Actual structural mass and center of gravity must be finite.')
    return mass, cg


def trim_config(config, directory, cg):
    local = copy.deepcopy(config)
    local.output_dir = str(Path(directory).resolve())
    local.active_mass_case = ''
    local.mass_cases = {}
    local.reference_point = cg
    local.aeros_reference_origin = 'structural_cg'
    local.aepress_mach = FLIGHT['mach']
    local.q_inf = FLIGHT['dynamic_pressure_Pa']
    local.rho_inf = FLIGHT['density_kg_m3']
    local.v_inf = FLIGHT['velocity_m_s']
    local.trim_case_type = 'fixed_alpha_pitch_trim'
    local.trim_angle_of_attack_deg = FLIGHT['angle_of_attack_deg']
    local.trim_variables = [{'label': 'PITCH', 'value': 0.}, {'label': 'URDD5', 'value': 0.}]
    local.trim_aeqr = 1.
    local.caero2_enabled = False
    local.nastran_run_mode = 'in_place'
    local.nastran_cleanup_previous_results = False
    local.extra_case_control_lines_sol144 = [line for line in local.extra_case_control_lines_sol144
                                            if not re.match(r'\s*NSM\s*=', line, re.I)]
    return local


def with_reference_origin(caero, cg, config):
    model = copy.deepcopy(caero)
    if model.bodies or model.fuselage_aerodynamics_enabled:
        raise ValueError('The self-weight trim requires lifting surfaces only.')
    if len({patch.component_name for patch in model.patches}) != 9:
        raise ValueError('Expected the nine verified lifting surfaces.')
    model.aeros_reference_origin = cg
    model.coordinate_cards = [card for card in model.coordinate_cards
                              if int(card[1]) != model.aeros_rcsid]
    model.coordinate_cards.append(_reference_coordinate(model.aeros_rcsid, cg,
                                                        config.trim_reference_frame))
    return model


def _read_structure(path):
    from pyNastran.bdf.bdf import BDF
    model = BDF(debug=False)
    model.read_bdf(str(path), punch=True, xref=False)
    if model.masses or model.nsms or model.nsmadds:
        raise ValueError('Self-weight structure contains concentrated or nonstructural mass.')
    for prop in model.properties.values():
        if np.any(np.asarray(getattr(prop, 'nsm', 0.)) != 0.):
            raise ValueError('Self-weight structure contains a property NSM contribution.')
    if model.caeros or model.aeros or model.trims:
        raise ValueError('Prepared structural BDF must not contain aerodynamic cards.')
    return model


def write_actual_cg_constraints(structure, cg, config, output_path):
    """Retain the established reference GRIDs, recomputing relations at actual CG."""
    from pyNastran.bdf.bdf import BDF
    from Nastran.trim_support import trim_reference_equations

    source = BDF(debug=False)
    source.read_bdf('output/MA37_analysis/structure_constraints_trim.bdf', punch=True, xref=False)
    supports = [nid for card in source.suport for nid in card.nodes]
    if len(supports) != 2:
        raise ValueError('Expected the two verified heave/pitch reference GRIDs.')
    a, b = supports
    if getattr(config,'sol144_cbaero_hybrid',{}).get('trim_reference_method','point')=='fuselage_area_mean':
        from Nastran.trim_mean_reference import write_mean_constraints
        return write_mean_constraints(structure,cg,config,output_path,[(a,3),(b,3)])
    third = {card.nodes[0] for cards in source.mpcs.values() for card in cards} - {a, b}
    if len(third) != 1:
        raise ValueError('The verified third trim reference GRID is ambiguous.')
    c = third.pop()
    nodes = {nid: np.asarray(node.xyz, dtype=float) for nid, node in structure.nodes.items()}
    if any(structure.nodes[nid].cp != 0 for nid in (a, b, c)):
        raise ValueError('Trim reference GRID coordinates must be in BASIC.')
    mesh = SimpleNamespace(nodes=[SimpleNamespace(structural_nid=nid, xyz=point)
                                  for nid, point in nodes.items()])
    relations = trim_reference_equations(mesh, (a, b, c), cg)
    model = BDF(debug=False)
    model.add_suport([a, b], ['3', '3'])
    model.add_param('SUPDOF', [35])
    model.add_param('GRDPNT', [0])
    for (nid, component), values in zip(((a, '1'), (a, '2'), (b, '2'), (c, '3')), relations):
        if np.max(np.abs(values)) < 1e-12:
            model.add_spc1(config.spc_id, component, [nid])
        else:
            model.add_mpc(config.spc_id, [nid, a, b], [component, '3', '3'],
                          [1., -float(values[0]), -float(values[1])])
    model.write_bdf(str(output_path), size=16, is_double=False)
    return relations


def prepare_job(config, structural_path, caero, mass, cg, directory, *, compact=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    local = trim_config(config, directory, cg)
    aero = with_reference_origin(caero, cg, local)
    structure = _read_structure(structural_path)
    required = {nid for ids in aero.spline_structural_nodes.values() for nid in ids}
    if not required.issubset(structure.nodes):
        raise ValueError('Rebuilt structural model lost a verified aerodynamic coupling GRID.')
    # Structural prepared inputs already include shell/beam coupling. Reference
    # constraints belong to this trim job only, not to the free structural model.
    if structure.spcs or structure.mpcs or structure.suport or structure.suport1:
        raise ValueError('Prepared structure must be unconstrained for free-flight trim.')
    # Analysis controls from the source SOL103 must not duplicate the SOL144 deck.
    structure.methods.clear()
    structure.params.clear()
    structure.case_control_deck = None
    structure.write_bdf(str(directory/'structure_self_weight.bdf'), size=16)
    write_result_text(directory/'coupling_in_structure.bdf', 
        '$ Structural coupling is already present in structure_self_weight.bdf.\n', encoding='utf-8')
    write_actual_cg_constraints(structure, cg, local, directory/'structure_constraints_trim.bdf')
    write_caero_aerodynamic_model(aero, None, local, directory/'caero_aerodynamic_model.bdf')
    write_caero_trim(aero, local, directory/'caero_trim.bdf')
    write_main_sol144_caero(local, directory/'main_sol144.bdf', 'structure_self_weight.bdf',
        'coupling_in_structure.bdf', 'structure_constraints_trim.bdf',
        'caero_aerodynamic_model.bdf', 'caero_trim.bdf')
    if re.search(r'^\s*NSM\s*=', read_result_text(directory/'main_sol144.bdf'), re.M | re.I):
        raise ValueError('Self-weight case must not select an NSM set.')
    if not compact:
        write_result_text(directory/'flight_condition.json', json.dumps(dict(FLIGHT, scope=SCOPE,
            actual_mass_kg=mass, actual_cg_m=cg), indent=2), encoding='utf-8')
        write_result_text(directory/'input_manifest.json', json.dumps(dict(
            structural_source=str(Path(structural_path).resolve()), structural_source_sha256=sha256(structural_path),
            input_hashes={path.name: sha256(path) for path in directory.glob('*.bdf')}),
            indent=2), encoding='utf-8')
    return local, aero


def native_mass_check(text, mass, cg):
    title = 'G R I D   P O I N T   W E I G H T   G E N E R A T O R'
    if text.count(title) != 1:
        raise ValueError('Expected one native grid-point weight matrix.')
    block = text.split(title, 1)[1]
    if not re.search(r'REFERENCE POINT\s*=\s*0\b', block[:200]):
        raise ValueError('Native weight reference must be BASIC origin.')
    raw = [re.findall(FLOAT, line) for line in block.splitlines() if '*' in line]
    raw = [row for row in raw if len(row) == 6][:6]
    if len(raw) != 6:
        raise ValueError('Native mass matrix is incomplete.')
    matrix = np.asarray([[float(value.replace('D', 'E')) for value in row] for row in raw])
    native_mass = float(np.mean(np.diag(matrix)[:3]))
    if not np.all(np.isfinite(matrix)) or native_mass <= 0:
        raise ValueError('Native mass matrix is non-finite or has non-positive mass.')
    native_cg = (matrix[1, 5]/native_mass, -matrix[0, 5]/native_mass,
                 matrix[0, 4]/native_mass)
    rows = []
    mass_width = max(print_half_width(raw[i][i]) for i in range(3))
    for i in range(3):
        residual = matrix[i, i]-mass
        bound = print_half_width(raw[i][i])+1e-8*mass
        rows.append(dict(check=f'native_mass_axis_{i}', actual=matrix[i, i], expected=mass,
                         residual=residual, limit=bound, status='PASS' if abs(residual)<=bound else 'FAIL'))
    for i, (r, c) in enumerate(((1, 5), (0, 5), (0, 4))):
        bound = (print_half_width(raw[r][c])+abs(native_cg[i])*mass_width)/native_mass+1e-8
        residual = native_cg[i]-cg[i]
        rows.append(dict(check=f'native_cg_axis_{i}', actual=native_cg[i], expected=cg[i],
                         residual=residual, limit=bound, status='PASS' if abs(residual)<=bound else 'FAIL'))
    return rows


def _solve_job(config, structural_path, caero, mass, cg, directory, *, compact=False):
    local, aero = prepare_job(config, structural_path, caero, mass, cg, directory, compact=compact)
    inputs = {} if compact else {path.name: sha256(path) for path in directory.glob('*.bdf')}
    print(f'Running native self-weight SOL144: {directory}; mass={mass:.6f} kg', flush=True)
    record = dict(status='RUNNING', input_hashes=inputs)
    record_path = directory/'native_run.json'
    if not compact:
        write_result_text(record_path, json.dumps(record, indent=2), encoding='utf-8')
    try:
        result = run_nastran(directory, local)
    except Exception as exc:
        if not compact:
            record.update(status='FAILED', error=str(exc), output_hashes={path.suffix.lstrip('.'): sha256(path)
                for path in directory.glob('main_sol144.*') if path.suffix.lower() in {'.f06', '.f04', '.log', '.op2'}})
            write_result_text(record_path, json.dumps(record, indent=2), encoding='utf-8')
        raise
    outputs = {} if compact else {key: sha256(path) for key, path in result.output_files.items()}
    record = dict(status='NATIVE_COMPLETED', returncode=result.returncode, timed_out=result.timed_out,
        has_fatal=result.has_fatal, elapsed_seconds=result.elapsed_seconds,
        input_hashes=inputs, output_hashes=outputs)
    if not compact:
        write_result_text(directory/'native_run.json', json.dumps(record, indent=2), encoding='utf-8')
    if result.returncode != 0 or result.timed_out or result.has_fatal:
        raise RuntimeError(f'Native self-weight SOL144 failed: {directory}')
    if any(sha256(directory/name) != value for name, value in inputs.items()):
        raise ValueError('A native input changed during the solve.')
    if not {'f06', 'f04', 'log', 'op2'}.issubset(result.output_files):
        raise ValueError('Native output coverage is incomplete.')
    return read_native_trim(local, aero, mass, cg, directory, compact=compact,
                            elapsed_seconds=result.elapsed_seconds)


def read_native_trim(config, aero, mass, cg, directory, *, compact=True, elapsed_seconds=0.):
    """Validate and extract existing native results without preparing or solving."""
    directory = Path(directory)
    local = trim_config(config, directory, cg)
    aero = with_reference_origin(aero, cg, local)
    paths = {suffix: directory/f'main_sol144.{suffix}' for suffix in ('f06', 'f04', 'log', 'op2')}
    inputs = list(directory.glob('*.bdf'))
    if not inputs or any(not p.is_file() or not p.stat().st_size for p in paths.values()):
        raise ValueError('Native output coverage is incomplete.')
    if min(p.stat().st_mtime_ns for p in paths.values()) < max(p.stat().st_mtime_ns for p in inputs):
        raise ValueError('Native SOL144 outputs predate the current inputs.')
    text = read_result_text(paths['f06'], errors='replace')
    f04 = read_result_text(paths['f04'], errors='replace')
    log = read_result_text(paths['log'], errors='replace')
    if ('END OF JOB' not in text or 'FATAL' in (text+f04+log).upper()
            or 'Nastran Aero - ZONA51' not in log or 'MSC Nastran finished' not in log):
        raise ValueError('Native SOL144 completion / ZONA51 invocation is unconfirmed.')
    diagnostics = local.diagnostics_dir_path
    diagnostics.mkdir(parents=True, exist_ok=True)
    checks = native_mass_check(text, mass, cg)
    if not compact:
        write_csv(diagnostics/'native_structural_mass_validation.csv', checks)
    if any(row['status'] != 'PASS' for row in checks):
        raise ValueError('Native mass or CG differs from the verified structural inputs.')
    write_trim_solution_summary(paths['f06'], diagnostics/'trim_solution_summary.csv',
                                local.control_surface_trim_angle_limit_deg)
    audit = write_trim_audit(paths['f06'], aero, local, actual_mass_kg=mass,
                             save_details=not compact)
    acceptance = audit['checks'] if compact else read_csv(audit['trim_acceptance_csv'])
    if not acceptance or any(row['status'] != 'PASS' for row in acceptance):
        details = '; '.join(f'{row["check"]}={row.get("value")} '
                            f'({row["status"]}; limit={row.get("limit")})'
                            for row in acceptance if row['status'] != 'PASS')
        raise ValueError('Native self-weight trim acceptance failed: '+(details or 'missing checks'))
    coefficients, loads, _ = extract_aerodynamic_results(paths['f06'],
        directory/'caero_aerodynamic_model.bdf', FLIGHT, diagnostics)
    from pyNastran.op2.op2 import OP2
    op2 = OP2(debug=False)
    op2.set_results(['displacements'])
    op2.read_op2(str(paths['op2']))
    if not op2.displacements or any(not np.all(np.isfinite(case.data))
                                     for case in op2.displacements.values()):
        raise ValueError('Native static displacement OP2 is missing or non-finite.')
    trim = {row['label']: row for row in read_csv(diagnostics/'trim_solution_summary.csv')}
    return dict(directory=str(directory.resolve()), coefficients=coefficients, loads=loads,
                trim=trim, checks=acceptance, balance=audit.get('balance', {}),
                elapsed_seconds=elapsed_seconds, displacements=op2.displacements)


def derivative_contributions(case, configuration):
    """Decompose nominal increments; preserve print uncertainty of the native table."""
    f06 = Path(case['directory'])/'main_sol144.f06'
    text = read_result_text(f06, errors='replace')
    scope = 'HISTORICAL_MASS_CASE' if configuration == 'historical_79t' else SCOPE
    inputs = {}
    pattern = r'^\s*\d+\s+(ANGLEA|ELEV|URDD3)\s+.*?(?:FREE|FIXED)\s+('+FLOAT+r')\s+(?:RADIANS|LOAD FACTOR)\s*$'
    for match in re.finditer(pattern, text, re.M):
        if match[1] in inputs:
            raise ValueError('Multiple native trim states are not supported.')
        inputs[match[1]] = (float(match[2].replace('D', 'E')), print_half_width(match[2]))
    if set(inputs) != {'ANGLEA', 'ELEV', 'URDD3'}:
        raise ValueError('Native trim inputs are incomplete for increment audit.')
    rows = []
    active, label = False, None
    raw_derivatives = {}
    for line in text.splitlines():
        compact = ''.join(line.split())
        if 'TRIMVARIABLE' in compact and 'COEFFICIENT' in compact and 'RIGID' in compact:
            active = True
            continue
        if any(word in compact for word in ('HINGEMOMENT', 'INTERMEDIATEMATRIX', 'AEROSTATICDATARECOVERY')):
            active = False
        if not active:
            continue
        match = re.match(r'^\s*(?:(ANGLEA|ELEV|PITCH|URDD3|URDD5|REF\.\s*COEFF\.)\s+)?'
                         r'(CX|CY|CZ|CMX|CMY|CMZ)\s+(.*)$', line)
        if match:
            label = match[1] or label
            values = re.findall(FLOAT, match[3])
            if len(values) == 6:
                raw_derivatives[label, match[2]] = values
    coefficients = {(row['coordinate_system'], row['coefficient']): row
                    for row in aerodynamic_coefficients(text)}
    for coefficient in ('CZ', 'CMY'):
        total, width = 0., 0.
        for row in stability_derivatives(text):
            if row['coefficient'] != coefficient or row['variable'] not in inputs:
                continue
            value, value_width = inputs[row['variable']]
            raw = raw_derivatives[row['variable'], coefficient]
            change = row['elastic_restrained']-row['rigid_splined']
            contribution = change*value
            bound = (abs(value)*(print_half_width(raw[1])+print_half_width(raw[2]))
                     +abs(change)*value_width
                     +value_width*(print_half_width(raw[1])+print_half_width(raw[2])))
            total += contribution
            width += bound
            rows.append(dict(configuration=configuration, scope=scope, coefficient=coefficient,
                variable=row['variable'], input_value=value, rigid_derivative=row['rigid_splined'],
                elastic_derivative=row['elastic_restrained'], increment_contribution=contribution,
                printing_bound=bound, source_f06=str(f06.resolve())))
        native = coefficients['BODY', coefficient]
        bound = width+print_half_width(native['elastic_increment_raw'])
        rows.append(dict(configuration=configuration, scope=scope, coefficient=coefficient,
            variable='SUM', input_value='', rigid_derivative='', elastic_derivative='',
            increment_contribution=total, printing_bound=bound, source_f06=str(f06.resolve()),
            native_increment=native['elastic_increment'], residual=total-native['elastic_increment'],
            status='PASS' if abs(total-native['elastic_increment'])<=bound else 'FAIL'))
    return rows


def run_rebuilt_trim(config, prepared, destination, run_requested):
    """Preserve each new job and stop publication at any failed prerequisite."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = result_path(destination/'structure_trim_summary.csv')
    comparison_path = result_path(destination/'structure_aerodynamic_comparison.csv')
    contribution_path = result_path(destination/'structure_elastic_increment_contributions.csv')
    artifacts = {'summary_csv': str(summary_path), 'comparison_csv': str(comparison_path),
                 'contributions_csv': str(contribution_path)}
    for path, fields in ((summary_path, SUMMARY_FIELDS), (comparison_path, COMPARISON_FIELDS),
                         (contribution_path, CONTRIBUTION_FIELDS)):
        _empty_csv(path, fields)
    if not _gates_pass(prepared):
        return dict(status='NOT_RUN', reason='STRUCTURAL_VERIFICATION_GATE_NOT_PASS',
                    artifacts=artifacts, summaries=[])
    bundle = prepared.get('caero_bundle', 'output/MA37_Ma4_AoA10_sol144/preparation/caero_analysis_bundle.pkl')
    with open_result(Path(bundle), 'rb') as stream:
        caero = pickle.load(stream)['model']
    from Nastran.caero_convergence import nested_refinement
    models = {}
    while sum(len(p.box_ids) for p in caero.patches) < 29184:
        count = sum(len(p.box_ids) for p in caero.patches)
        if count == 7296:
            models[count] = caero
        caero = nested_refinement(caero, config)
    if sum(len(p.box_ids) for p in caero.patches) != 29184 or 7296 not in models:
        raise ValueError('Expected the verified nested 7296 / 29184 aerodynamic grids.')
    models[29184] = caero
    iteration = destination
    summaries, comparisons, contributions = [], [], []
    for configuration in ('baseline', 'rebuilt'):
        mass, cg = actual_mass(prepared, configuration)
        structural = Path(prepared[configuration+'_bdf'])
        source_hash = sha256(structural)
        directories = [iteration/configuration/'mesh_7296', iteration/configuration/'mesh_29184',
                       iteration/configuration/'tolerance_1e-9']
        if not run_requested:
            for count, directory in zip((7296, 29184, 29184), directories):
                local = copy.deepcopy(config)
                if directory.name == 'tolerance_1e-9':
                    local.sol144_aestol = min(config.sol144_aestol, 1e-9)
                prepare_job(local, structural, models[count], mass, cg, directory)
            status, mesh_status, tolerance_status, final = 'PREPARED', 'NOT_RUN', 'NOT_RUN', None
        else:
            cases = [_solve_job(config, structural, models[count], mass, cg, directory)
                     for count, directory in zip((7296, 29184), directories)]
            mesh_rows = comparison_rows(cases[0], cases[1], 7296, 29184)
            write_csv(iteration/configuration/'mesh_convergence.csv', mesh_rows)
            tightened = copy.deepcopy(config)
            tightened.sol144_aestol = min(config.sol144_aestol, 1e-9)
            final = _solve_job(tightened, structural, models[29184], mass, cg, directories[-1])
            tolerance_rows = comparison_rows(cases[-1], final, 29184, 29184, mesh=False)
            write_csv(iteration/configuration/'solver_tolerance.csv', tolerance_rows)
            mesh_status = 'PASS' if all(row['status']=='PASS' for row in mesh_rows) else 'MESH_NOT_CONVERGED'
            tolerance_status = 'PASS' if all(row['status']=='PASS' for row in tolerance_rows) else 'FAIL'
            status = 'PASS' if mesh_status == tolerance_status == 'PASS' else 'NUMERICAL_VALIDATION_FAILED'
            for row in final['coefficients']:
                comparisons.append(dict(row, configuration=configuration, scope=SCOPE, mass_kg=mass))
            audit = derivative_contributions(final, configuration)
            contributions.extend(audit)
            if any(row.get('status') == 'FAIL' for row in audit):
                status = 'ELASTIC_INCREMENT_RECONSTRUCTION_FAILED'
        if sha256(structural) != source_hash:
            raise RuntimeError('A verified structural source changed during trim analysis.')
        summaries.append(dict(configuration=configuration, scope=SCOPE, status=status,
            mass_kg=mass, cg_x_m=cg[0], cg_y_m=cg[1], cg_z_m=cg[2], mesh_status=mesh_status,
            solver_tolerance_status=tolerance_status, final_directory=final['directory'] if final else ''))
        write_csv(summary_path, summaries)
        if comparisons:
            write_csv(comparison_path, comparisons)
        if contributions:
            write_csv(contribution_path, contributions)
        if status not in {'PASS', 'PREPARED'}:
            return dict(status=status, artifacts=artifacts, summaries=summaries)
    if run_requested:
        # Historical 79 t results are read-only comparison evidence, with their own
        # mass and CG; moments at different reference points are not mixed.
        historical = Path('output/MA37_Ma4_AoA10_sol144/sol144_analysis_summary.json')
        if result_exists(historical):
            from Nastran.sol144_ma4 import read_existing_case
            old = json.loads(read_result_text(historical))
            case = read_existing_case(config, Path(old['final_directory']))
            for row in case['coefficients']:
                comparisons.append(dict(row, configuration='historical_79t',
                    scope='HISTORICAL_MASS_CASE', mass_kg=79000.))
            contributions.extend(derivative_contributions(case, 'historical_79t'))
            write_csv(comparison_path, comparisons)
            write_csv(contribution_path, contributions)
    return dict(status='PASS' if run_requested else 'PREPARED', artifacts=artifacts, summaries=summaries)
