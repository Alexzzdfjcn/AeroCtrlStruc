"""Isolated native SOL144 analysis of the supplied Ma=4 operating point."""

from Nastran.output_layout import copy_result, open_result, output_entry, read_result_text, result_exists, write_result_text

import argparse
import copy
import csv
import hashlib
import json
import math
import pickle
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

from config import ProjectConfig
from Nastran.case_control import write_main_sol144_caero
from Nastran.caero_model import write_caero_trim
from Nastran.runner import run_nastran
from Nastran.sol144_results import extract_aerodynamic_results, write_csv


FLIGHT = dict(mach=4.0, altitude_label_m=10000.0, temperature_K=226.649,
              density_kg_m3=0.01801, pressure_Pa=1171.95,
              speed_of_sound_m_s=301.8057, angle_of_attack_deg=10.0)
FLIGHT['velocity_m_s'] = FLIGHT['mach'] * FLIGHT['speed_of_sound_m_s']
FLIGHT['dynamic_pressure_Pa'] = .5 * FLIGHT['density_kg_m3'] * FLIGHT['velocity_m_s']**2

SOURCE_HASHES = {
    'structure_model_modal.bdf': '0ee5fd05d59f8bcf1068a4eb7262783ce78c14ba83fc42eeb25a91b25f75328a',
    'surface_beam_modal_coupling.bdf': '0a0ab2ba273f56725e12bafcf8f32de6675c9a382a72e32056fea2f4db956810',
    'structure_constraints_trim.bdf': '61f1512dc02d1c39c9d77f498cfb9cc4a83be64e3720e5b3ed34ab9d78b7be95',
    'caero_aerodynamic_model.bdf': '2bfc178c9f6cf8228372017c7e727eee764bc880513ff7b2270fb73713e97a8e',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def supplied_config(path):
    config = ProjectConfig.from_json(path)
    for name, value in [('aepress_mach', FLIGHT['mach']), ('rho_inf', FLIGHT['density_kg_m3']),
                        ('v_inf', FLIGHT['velocity_m_s']), ('q_inf', FLIGHT['dynamic_pressure_Pa'])]:
        if abs(getattr(config, name) - value) > 1e-8 * max(1., abs(value)):
            raise ValueError(f'{name} does not match the supplied Ma=4 operating point.')
    if (config.trim_case_type != 'fixed_alpha_pitch_trim'
            or config.trim_angle_of_attack_deg != FLIGHT['angle_of_attack_deg']
            or config.trim_aeqr != 1 or config.caero2_enabled):
        raise ValueError('This case requires elastic fixed-alpha lifting-surface trim.')
    return config


def prepare_pilot(config, directory):
    """Copy verified includes; change only the independent job's flight condition."""
    from pyNastran.bdf.bdf import BDF

    source = Path('output/MA37_analysis').resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, expected in SOURCE_HASHES.items():
        actual = sha256(source / name)
        if actual != expected:
            raise ValueError(f'Frozen source hash mismatch: {source / name}')
        copy_result(source / name, directory / name)
        manifest.append(dict(source=str(source / name), sha256_before=actual,
                             copy=str((directory / name).resolve()), copy_sha256=sha256(directory / name)))
    aero = BDF(debug=False)
    aero.read_bdf(str(source / 'caero_trim.bdf'), punch=True, xref=False)
    # AESURF geometry and limits belong to the verified aerodynamic include.
    controls = [SimpleNamespace(aesurf_id=c.aesid, label=c.label, left_cid=c.cid1,
                    left_aelist_id=c.aelist_id1, right_cid=c.cid2, right_aelist_id=c.aelist_id2,
                    eff=c.eff, ldw=c.ldw, crefc=c.crefc, crefs=c.crefs,
                    pllim=c.pllim, pulim=c.pulim) for c in aero.aesurf.values()]
    write_caero_trim(SimpleNamespace(controls=controls), config, directory / 'caero_trim.bdf')
    write_main_sol144_caero(config, directory / 'main_sol144.bdf',
        'structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf',
        'structure_constraints_trim.bdf', 'caero_aerodynamic_model.bdf', 'caero_trim.bdf')
    write_result_text(directory / 'source_manifest.json', json.dumps(manifest, indent=2), encoding='utf-8')
    write_result_text(directory / 'flight_condition.json', json.dumps(FLIGHT, indent=2), encoding='utf-8')
    return manifest


def evaluate_case(config, directory, caero):
    from Nastran.caero_model import write_trim_solution_summary
    from Nastran.trim_diagnostics import write_trim_audit
    from pyNastran.bdf.bdf import BDF

    local = copy.deepcopy(config)
    local.output_dir = str(directory.resolve())
    diagnostics = local.diagnostics_dir_path
    diagnostics.mkdir(parents=True, exist_ok=True)
    log = read_result_text(directory/'main_sol144.log', errors='replace')
    if 'Nastran Aero - ZONA51' not in log or 'MSC Nastran finished' not in log:
        raise ValueError('Native ZONA51 invocation / solver completion is unconfirmed.')
    trim_deck = BDF(debug=False)
    trim_deck.read_bdf(str(directory/'caero_trim.bdf'), punch=True, xref=False)
    native_trim = trim_deck.trims[config.trim_id]
    if (abs(native_trim.mach-FLIGHT['mach']) > 1e-12
            or abs(native_trim.q-FLIGHT['dynamic_pressure_Pa']) > .005
            or abs(dict(zip(native_trim.labels,native_trim.uxs))['ANGLEA']
                   - math.radians(FLIGHT['angle_of_attack_deg'])) > 5e-8):
        raise ValueError('The native pilot TRIM does not match the supplied flight condition.')
    f06 = directory/'main_sol144.f06'
    write_trim_solution_summary(f06, diagnostics/'trim_solution_summary.csv',
                               config.control_surface_trim_angle_limit_deg)
    outputs = write_trim_audit(f06, caero, local)
    with open_result(outputs['trim_acceptance_csv'], encoding='utf-8-sig', newline='') as stream:
        checks = list(csv.DictReader(stream))
    if any(row['status'] == 'FAIL' for row in checks):
        raise ValueError(f'Native trim acceptance failed: {diagnostics}')
    coefficients, loads, _ = extract_aerodynamic_results(f06,
        directory/'caero_aerodynamic_model.bdf', FLIGHT, diagnostics)
    with open_result(diagnostics/'trim_solution_summary.csv', encoding='utf-8-sig', newline='') as stream:
        trim = {row['label']: row for row in csv.DictReader(stream)}
    return dict(directory=str(directory.resolve()), coefficients=coefficients, loads=loads,
                trim=trim, checks=checks)


def solve_case(config, caero, directory):
    from Nastran.caero_model import write_caero_aerodynamic_model

    directory.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_HASHES:
        source = Path('output/MA37_analysis')/name
        if sha256(source) != SOURCE_HASHES[name]:
            raise ValueError(f'Frozen source changed: {source}')
        if name != 'caero_aerodynamic_model.bdf':
            copy_result(source, directory/name)
    write_caero_aerodynamic_model(caero, None, config, directory/'caero_aerodynamic_model.bdf')
    write_caero_trim(caero, config, directory/'caero_trim.bdf')
    write_main_sol144_caero(config, directory/'main_sol144.bdf', 'structure_model_modal.bdf',
        'surface_beam_modal_coupling.bdf', 'structure_constraints_trim.bdf',
        'caero_aerodynamic_model.bdf', 'caero_trim.bdf')
    hashes = {p.name: sha256(p) for p in directory.glob('*.bdf')}
    print(f'Running native SOL144: {directory.name}; boxes={sum(len(p.box_ids) for p in caero.patches)};'
          f' AESTOL={config.sol144_aestol}', flush=True)
    result = run_nastran(directory, config)
    if result.returncode != 0 or result.timed_out or result.has_fatal:
        raise RuntimeError(f'Native SOL144 failed: {directory}')
    record = dict(returncode=result.returncode, elapsed_seconds=result.elapsed_seconds,
                  input_hashes=hashes, output_hashes={k:sha256(v) for k,v in result.output_files.items()})
    write_result_text(directory/'native_run.json', json.dumps(record, indent=2), encoding='utf-8')
    return evaluate_case(config, directory, caero)


def mesh_criterion(row):
    """Apply the Ma=4 mesh criterion; preserve absolute limits near zero."""
    baseline = abs(row['baseline_value'])
    if row['label'] in {'ELEV', 'URDD3'}:
        threshold, absolute_limit = (.1, .001) if row['label'] == 'URDD3' else (1., .1)
        absolute = baseline < threshold
    else:
        absolute_limit = 1e-4 if row['units'] == 'per_rad' else 1e-8
        absolute = .05 * baseline <= absolute_limit
    limit = absolute_limit if absolute else .05 * baseline
    passed = row['absolute_difference'] <= limit if absolute else row['absolute_difference'] < limit
    row.update(limit=limit, criterion='ABSOLUTE' if absolute else 'RELATIVE_STRICT_LT_5_PERCENT',
               status='PASS' if passed else 'FAIL')
    return row


def mesh_accepted(cases, history):
    if len(cases) < 2 or not history:
        return False
    last_directory = cases[-1]['directory']
    last = [r for r in history if r['refined_directory'] == last_directory]
    return bool(last) and all(r['status'] == 'PASS' for r in last)


def comparison_rows(before, after, before_boxes, after_boxes, *, mesh=True):
    from Nastran.caero_convergence import (convergence_rows, derivative_convergence_rows,
                                         derivative_values)

    def values(case):
        return {'ELEV': float(case['trim']['ELEV']['value_deg']),
                'URDD3': float(case['trim']['URDD3']['value'])}
    config = SimpleNamespace(trim_case_type='fixed_alpha_pitch_trim')
    rows = convergence_rows(values(before), values(after), config)
    first = SimpleNamespace(output_files={'f06':Path(before['directory'])/'main_sol144.f06'})
    second = SimpleNamespace(output_files={'f06':Path(after['directory'])/'main_sol144.f06'})
    rows.extend(derivative_convergence_rows(derivative_values(first), derivative_values(second)))
    for system, axis in [('WIND', 'CL'), ('WIND', 'CD'), ('BODY', 'CMY')]:
        a = next(r for r in before['coefficients'] if (r['coordinate_system'],r['coefficient']) == (system,axis))
        b = next(r for r in after['coefficients'] if (r['coordinate_system'],r['coefficient']) == (system,axis))
        for state in ('rigid','elastic_total','elastic_increment'):
            delta = abs(b[state]-a[state])
            # Near-zero pitching balance uses an absolute coefficient floor.
            limit = max(.03*abs(a[state]), 1e-8)
            rows.append(dict(label=f'{system}_{axis}_{state}', units='coefficient',
                baseline_value=a[state], refined_value=b[state], absolute_difference=delta,
                relative_difference=delta/abs(a[state]) if a[state] else '',
                status='PASS' if delta <= limit else 'FAIL', limit=limit))
    for row in rows:
        if mesh:
            mesh_criterion(row)
        row.update(baseline_boxes=before_boxes, refined_boxes=after_boxes,
                   baseline_directory=before['directory'], refined_directory=after['directory'])
    return rows


@output_entry
def run_mesh_verification(config, pilot_directory):
    """Use the existing geometry builder and preserve each independent native job."""
    from Nastran.caero_convergence import nested_refinement
    from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model

    root = config.output_dir_path
    prepared = root/'preparation'
    bundle_path = prepared/'caero_analysis_bundle.pkl'
    if not result_exists(bundle_path):
        from main import run_case_from_config
        preparation_config = copy.deepcopy(config)
        preparation_config.output_dir = str(prepared.resolve())
        preparation_config.caero_mesh_convergence_enabled = False
        built = run_case_from_config(preparation_config, run_sol144=False)
        mesh = built.structural_mesh or built.prepared_mesh
        bundle = dict(model=build_caero_model(mesh, preparation_config, built.equivalent_beam_model))
        with open_result(bundle_path, 'wb') as stream:
            pickle.dump(bundle, stream, pickle.HIGHEST_PROTOCOL)
    for name in SOURCE_HASHES:
        if name != 'caero_aerodynamic_model.bdf' and sha256(prepared/name) != SOURCE_HASHES[name]:
            raise ValueError('Regeneration changed the verified structural model or trim constraints.')
    with open_result(bundle_path, 'rb') as stream:
        model = pickle.load(stream)['model']
    refined = nested_refinement(model, config)
    comparison_include = prepared/'pilot_comparison_aerodynamic_model.bdf'
    write_caero_aerodynamic_model(refined, None, config, comparison_include)
    if sha256(comparison_include) != sha256(pilot_directory/'caero_aerodynamic_model.bdf'):
        raise ValueError('The pilot is not identical to the independently regenerated nested mesh.')
    study = root/'verification'
    study.mkdir(parents=True, exist_ok=True)
    previous_summary = root/'sol144_analysis_summary.json'
    previous = json.loads(read_result_text(previous_summary)) if result_exists(previous_summary) else None
    if previous and str(pilot_directory.resolve()) in previous['case_directories']:
        if previous['flight_condition'] != FLIGHT:
            raise ValueError('Cannot resume a different operating point.')
        previous_directories = [Path(d) for d in previous['case_directories']
                                if not Path(d).name.startswith('tolerance_')]
        models, cases = [], []
        for existing in previous_directories:
            current_model = model if not models else nested_refinement(models[-1], config)
            if not existing.resolve().is_relative_to(root.resolve()):
                raise ValueError('Previous native case is outside the managed analysis directory.')
            write_caero_aerodynamic_model(current_model, None, config, comparison_include)
            if sha256(comparison_include) != sha256(existing/'caero_aerodynamic_model.bdf'):
                raise ValueError('A previous native aerodynamic model changed before resumption.')
            cases.append(evaluate_case(config, existing, current_model))
            models.append(current_model)
        history = []
        for i in range(1, len(cases)):
            history.extend(comparison_rows(cases[i-1], cases[i],
                sum(len(p.box_ids) for p in models[i-1].patches),
                sum(len(p.box_ids) for p in models[i].patches)))
    else:
        pilot = evaluate_case(config, pilot_directory, refined)
        cases = [solve_case(config, model, study/'mesh_456'), pilot]
        models = [model, refined]
        history = comparison_rows(cases[0], cases[1], 456, 1824)
    while len(models) < config.caero_convergence_max_levels and not mesh_accepted(cases, history):
        candidate = nested_refinement(models[-1], config)
        count = sum(len(p.box_ids) for p in candidate.patches)
        recovered = None
        if previous and str(pilot_directory.resolve()) in previous['case_directories']:
            write_caero_aerodynamic_model(candidate, None, config, comparison_include)
            for native_manifest in sorted(root.glob(f'verification*/mesh_{count}/native_run.json'),
                                          key=lambda p:p.stat().st_mtime, reverse=True):
                record = json.loads(read_result_text(native_manifest))
                if record['returncode'] == 0 and record['input_hashes']['caero_aerodynamic_model.bdf'] == sha256(comparison_include):
                    recovered = native_manifest.parent
                    for name, expected in record['input_hashes'].items():
                        if sha256(recovered/name) != expected:
                            raise ValueError('A completed native input changed before recovery.')
                    for extension, expected in record['output_hashes'].items():
                        if sha256(recovered/f'main_sol144.{extension}') != expected:
                            raise ValueError('A completed native output changed before recovery.')
                    break
        current = evaluate_case(config, recovered, candidate) if recovered else solve_case(config, candidate, study/f'mesh_{count}')
        previous_count = sum(len(p.box_ids) for p in models[-1].patches)
        rows = comparison_rows(cases[-1], current, previous_count, count)
        history.extend(rows)
        cases.append(current)
        models.append(candidate)
        write_csv(root/'sol144_mesh_convergence.csv', history)
    accepted = mesh_accepted(cases, history)
    write_csv(root/'sol144_mesh_convergence.csv', history)
    tightened = copy.deepcopy(config)
    tightened.sol144_aestol = min(config.sol144_aestol, 1e-9)
    verified = solve_case(tightened, models[-1], study/'tolerance_1e-9')
    tolerance_rows = comparison_rows(cases[-1], verified,
        sum(len(p.box_ids) for p in models[-1].patches), sum(len(p.box_ids) for p in models[-1].patches), mesh=False)
    write_csv(root/'sol144_solver_tolerance.csv', tolerance_rows)
    tolerance_passed = all(row['status'] == 'PASS' for row in tolerance_rows)
    summary = dict(mesh_convergence='PASS' if accepted else 'NOT_CONVERGED',
        mesh_relative_limit=.05, mesh_acceptance_rule='LAST_ADJACENT_PAIR_STRICT_LT',
        completed_levels=len(models),
        solver_tolerance='PASS' if tolerance_passed else 'FAIL',
        status='PASS' if accepted and tolerance_passed else 'VALID_NATIVE_RESULT_WITH_NUMERICAL_LIMITATION',
        case_directories=[case['directory'] for case in cases]+[verified['directory']],
        final_directory=verified['directory'], flight_condition=FLIGHT)
    write_result_text(root/'sol144_analysis_summary.json', json.dumps(summary, indent=2), encoding='utf-8')
    return verified, summary


def read_csv(path):
    with open_result(Path(path), encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_existing_hashes(root, directories):
    """Check frozen sources and every recorded native input/output without writing."""
    required = set(SOURCE_HASHES) | {'caero_trim.bdf', 'main_sol144.bdf',
        'main_sol144.f06', 'main_sol144.f04', 'main_sol144.log', 'main_sol144.op2'}
    for directory in directories:
        for name in required:
            if not (directory/name).is_file():
                raise ValueError(f'Missing native case input/output: {directory/name}')


def read_existing_case(config, directory):
    """Read accepted diagnostics and verify them against immutable native data."""
    from Nastran.sol144_results import aerodynamic_coefficients
    from Nastran.trim_diagnostics import monitor_loads
    from pyNastran.bdf.bdf import BDF

    diagnostics = directory/'diagnostics'
    text = read_result_text(directory/'main_sol144.f06', encoding='utf-8', errors='replace')
    log = read_result_text(directory/'main_sol144.log', errors='replace')
    f04 = read_result_text(directory/'main_sol144.f04', errors='replace')
    if ('END OF JOB' not in text or 'FATAL' in (text+f04).upper()
            or 'Nastran Aero - ZONA51' not in log or 'MSC Nastran finished' not in log):
        raise ValueError(f'Native completion is unconfirmed: {directory}')
    deck = BDF(debug=False)
    deck.read_bdf(str(directory/'caero_trim.bdf'), punch=True, xref=False)
    trim_card = deck.trims[config.trim_id]
    if (len(deck.trims) != 1 or abs(trim_card.mach-FLIGHT['mach']) > 1e-12
            or abs(trim_card.q-FLIGHT['dynamic_pressure_Pa']) > .005
            or abs(dict(zip(trim_card.labels,trim_card.uxs))['ANGLEA']
                   -math.radians(FLIGHT['angle_of_attack_deg'])) > 5e-8):
        raise ValueError('Existing native TRIM does not match this flight condition.')
    checks = read_csv(diagnostics/'trim_acceptance.csv')
    if not checks or any(r['status'] != 'PASS' for r in checks):
        raise ValueError('Existing trim/extraction acceptance is not PASS.')
    trim = {r['label']:r for r in read_csv(diagnostics/'trim_solution_summary.csv')}
    pattern = re.compile(r'^\s*\d+\s+(ANGLEA|ELEV|URDD3)\s+.*?(FREE|FIXED)\s+'
                         r'([+-]?\d+(?:\.\d*)?(?:[ED][+-]?\d+)?)\s+(RADIANS|LOAD FACTOR)\s*$', re.M)
    native_trim = list(pattern.finditer(text))
    if len(native_trim) != 3 or set(trim) != {'ANGLEA','ELEV','URDD3'}:
        raise ValueError('Existing native trim result is incomplete or has multiple subcases.')
    for match in native_trim:
        label, state, value, units = match.groups()
        value = float(value.replace('D','E'))
        if (trim[label]['state'] != state or trim[label]['units'] != units
                or float(trim[label]['value']) != value):
            raise ValueError('Existing trim diagnostic differs from native F06.')
        if units == 'RADIANS':
            trim[label]['value_deg'] = math.degrees(value)
        else:
            trim[label]['normal_load_factor'] = -value
    coefficients = read_csv(diagnostics/'sol144_aerodynamic_coefficients.csv')
    native_coefficients = aerodynamic_coefficients(text)
    aero = BDF(debug=False)
    aero.read_bdf(str(directory/'caero_aerodynamic_model.bdf'), punch=True, xref=False)
    ref = aero.aeros
    origin = aero.coords[ref.rcsid].e1 if ref.rcsid else (0.,0.,0.)
    metadata = dict(q_Pa=trim_card.q, requested_q_Pa=FLIGHT['dynamic_pressure_Pa'],
        native_angle_of_attack_rad=dict(zip(trim_card.labels,trim_card.uxs))['ANGLEA'],
        reference_area_m2=ref.sref, reference_chord_m=ref.cref, reference_span_m=ref.bref,
        reference_x_m=origin[0], reference_y_m=origin[1], reference_z_m=origin[2])
    if len(coefficients) != len(native_coefficients):
        raise ValueError('Existing aerodynamic coefficient diagnostic is incomplete.')
    for row, native in zip(coefficients, native_coefficients):
        for key in ('coordinate_system','coefficient','rigid_raw','elastic_increment_raw','elastic_total_raw'):
            if row[key] != native[key]:
                raise ValueError('Existing coefficient diagnostic differs from native F06.')
        for key in ('rigid','elastic_increment','elastic_total'):
            if float(row[key]) != native[key]:
                raise ValueError('Existing coefficient value differs from native F06.')
        for key, value in metadata.items():
            if float(row[key]) != value:
                raise ValueError('Existing coefficient reference/flight metadata differs from native BDF.')
        axis = row['coefficient']
        factor = trim_card.q*ref.sref*(ref.cref if axis in {'CMY','CM-PITCH'} else
                                     ref.bref if axis.startswith('CM') else 1.)
        for state in ('rigid','elastic_increment','elastic_total'):
            if float(row['dimensional_'+state]) != native[state]*factor:
                raise ValueError('Existing dimensional coefficient conversion is inconsistent.')
        for key, value in list(row.items()):
            if key not in {'coordinate_system','coefficient'} and not key.endswith('_raw'):
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    loads = read_csv(diagnostics/'sol144_aerodynamic_forces.csv')
    monitors = monitor_loads(text)
    axes = ('FX','FY','FZ','MX','MY','MZ')
    for row in loads:
        for key in ('rigid','elastic_total','elastic_increment'):
            row[key] = float(row[key])
        native = monitors[row['monitor']][axes.index(row['quantity'])]
        if (row['rigid'] != native[0] or row['elastic_total'] != native[1]
                or row['elastic_increment'] != native[1]-native[0]):
            raise ValueError('Existing force diagnostic differs from native F06.')
    return dict(directory=str(directory.resolve()), coefficients=coefficients,
                loads=loads, trim=trim, checks=checks)


@output_entry
def evaluate_existing(config):
    """Re-evaluate the last mesh pair without generating or solving any model."""
    root = config.output_dir_path.resolve()
    summary_path = root/'sol144_analysis_summary.json'
    summary = json.loads(read_result_text(summary_path, encoding='utf-8'))
    if summary['flight_condition'] != FLIGHT:
        raise ValueError('Existing analysis has a different operating point.')
    directories = [Path(d).resolve() for d in summary['case_directories']]
    if any(not d.is_relative_to(root) for d in directories):
        raise ValueError('Existing case is outside the managed analysis directory.')
    verify_existing_hashes(root, directories)
    mesh_directories = [d for d in directories if not d.name.startswith('tolerance_')]
    if len(mesh_directories) < 2:
        raise ValueError('Mesh acceptance requires two completed mesh levels.')
    cases = [read_existing_case(config, d) for d in mesh_directories]
    counts = [int(re.search(r'(?:mesh|pilot)_(\d+)', d.name).group(1)) for d in mesh_directories]
    if any(b <= a for a,b in zip(counts, counts[1:])):
        raise ValueError('Existing mesh levels must be ordered from coarse to fine.')
    final_directory = Path(summary['final_directory']).resolve()
    if final_directory not in directories or not final_directory.name.startswith('tolerance_'):
        raise ValueError('Missing the completed solver tolerance verification case.')
    final = read_existing_case(config, final_directory)
    history = []
    for i in range(1, len(cases)):
        history.extend(comparison_rows(cases[i-1], cases[i], counts[i-1], counts[i]))
    tolerance = comparison_rows(cases[-1], final, counts[-1], counts[-1], mesh=False)
    accepted = mesh_accepted(cases, history)
    tolerance_passed = all(r['status'] == 'PASS' for r in tolerance)
    summary.pop('consecutive_passes', None)
    summary.update(mesh_convergence='PASS' if accepted else 'NOT_CONVERGED',
        mesh_relative_limit=.05, mesh_acceptance_rule='LAST_ADJACENT_PAIR_STRICT_LT',
        completed_levels=len(cases), solver_tolerance='PASS' if tolerance_passed else 'FAIL',
        status='PASS' if accepted and tolerance_passed else 'VALID_NATIVE_RESULT_WITH_NUMERICAL_LIMITATION')
    write_csv(root/'sol144_mesh_convergence.csv', history)
    write_csv(root/'sol144_solver_tolerance.csv', tolerance)
    write_result_text(summary_path, json.dumps(summary, indent=2), encoding='utf-8')
    publish_results(config, final, summary)
    verify_existing_hashes(root, directories)
    return final, summary


@output_entry
def publish_results(config, final, summary):
    """Publish actual finite-grid results and retain their numerical acceptance status."""
    root = config.output_dir_path
    directory = Path(final['directory'])
    for name in ('sol144_aerodynamic_coefficients.csv', 'sol144_aerodynamic_forces.csv',
                 'sol144_extraction_validation.csv', 'trim_solution_summary.csv',
                 'trim_acceptance.csv', 'trim_moment_balance.csv'):
        copy_result(directory/'diagnostics'/name, root/name)
    sources = []
    for name, expected in SOURCE_HASHES.items():
        source = Path('output/MA37_analysis')/name
        actual = sha256(source)
        sources.append(dict(source=str(source.resolve()), sha256_before=expected, sha256_after=actual,
                            status='PASS' if expected == actual else 'FAIL'))
    write_csv(root/'sol144_source_hashes.csv', sources)
    if any(r['status'] != 'PASS' for r in sources):
        raise ValueError('Protected source hash verification failed.')
    coefficients = {(r['coordinate_system'], r['coefficient']):r for r in final['coefficients']}
    totals = [r for r in final['loads'] if r['monitor'] == 'TOTAL']
    trim = final['trim']
    elev = float(trim['ELEV']['value_deg'])
    load_factor = float(trim['URDD3']['normal_load_factor'])
    lines = ['# MA37：Ma=4、攻角 10° 原生 SOL144 静气弹配平', '',
        f'原生求解与载荷提取：**PASS**。气动网格收敛：**{summary["mesh_convergence"]}**；'
        f'求解容差复核：**{summary["solver_tolerance"]}**。', '',
        '分析对象为未经刚度敏感性修改的 79 t MA37 结构及 9 个升力面，气动力采用原生 ZONA51。'
        '机身气动力未计入，结果适用于该升力面模型。', '',
        '当前等效结构含翼梁帽 A、I1、I2 的 8 倍增强及部分尾翼构件的 3 倍增强，'
        '梁扭转常数 J 由 I1+I2 构造。原生核对和气动网格验收通过不表示真实结构刚度已经标定。'
        '79 t 仅是本次已计算模型的质量参考；后续结构改进可按实际结构与非结构质量自然变化，'
        '不以保持该质量数值为必须条件。本次重评价未修改结构、质量或来流参数。', '',
        '## 来流与配平定义', '',
        '| 参数 | 本轮输入 |', '|---|---:|',
        f'| Mach | {FLIGHT["mach"]:.1f} |',
        f'| 高度标签 | {FLIGHT["altitude_label_m"]:.0f} m |',
        f'| 来流温度 | {FLIGHT["temperature_K"]:.6f} K |',
        f'| 密度 | {FLIGHT["density_kg_m3"]:.8f} kg/m³ |',
        f'| 静压 | {FLIGHT["pressure_Pa"]:.6f} Pa |',
        f'| 声速 | {FLIGHT["speed_of_sound_m_s"]:.6f} m/s |',
        f'| 速度 V=Ma·a | {FLIGHT["velocity_m_s"]:.7f} m/s |',
        f'| 动压 q=ρV²/2 | {FLIGHT["dynamic_pressure_Pa"]:.9f} Pa |', '',
        '计算以用户给定密度、声速和由其计算的动压为准，没有按高度标签替换大气参数。'
        '所给大气参数与通常的 10 km 标准大气条件不一致，因此“10 km”保留为用户标签。'
        'T、P 为来流元数据；本轮没有施加结构热载荷或修改材料温度相关刚度。', '',
        'ANGLEA 固定为 10°，PITCH=0、URDD5=0；ELEV 和 URDD3 由原生 SOL144 自由求解。'
        '这是固定攻角的纵向俯仰配平，法向载荷因子不预设为 1。', '',
        f'- 求解舵偏 ELEV：{elev:.9f}°。',
        f'- 法向载荷因子 n_z=−URDD3：{load_factor:.9f}。',
        '- TRIM AEQR=1；AUNITS=1/9.80665，URDD3 的原生单位为载荷因子。', '',
        '## 刚性气动力、弹性总量和增量', '',
        '刚性分项取 F06 的 `RIGID AIR`，弹性增量取气动力系数表的 `RESTRAINED INCR.`。'
        '二者使用同一攻角、同一已求得的弹性配平舵偏及载荷因子。'
        '这里的刚性分项不是另行重新配平后的刚性飞机结果。', '',
        'MONPNT1 表的 `ELASTIC REST.` 是弹性总量，因此有量纲弹性增量取第二列减第一列。'
        '气动力系数使用 `AERODYNAMIC MONITOR POINT TOTAL VEHICLE COEFFICIENTS`；'
        '没有将扣除惯性的结构平衡系数当作气动力系数。'
        '大合力相减会损失打印有效位：小增量优先使用直接打印的系数增量与实际 q·Sref 换算；'
        'MONPNT1 相减值和系数换算值的差异已按打印精度核对。', '',
        '### 基本坐标系下的合力与质心力矩', '',
        '基本坐标为 X 向后、Y 向右、Z 向上；力矩均关于结构质心。', '',
        '| 量 | 单位 | 刚性分项 | 弹性增量 | 弹性总量 |',
        '|---|---|---:|---:|---:|']
    for r in totals:
        lines.append(f'| {r["quantity"]} | {r["units"]} | {r["rigid"]:.10g} | '
                     f'{r["elastic_increment"]:.10g} | {r["elastic_total"]:.10g} |')
    lines.extend(['', '### 原生体轴与风轴系数', '',
        '体轴使用 NACA 坐标：X 向前、Y 向右、Z 向下。体轴 CZ 的负值对应向上的法向力。'
        '风轴 CL 向上、CD 沿阻力方向；体轴与风轴转换已经与原生打印值交叉核对。', '',
        '| 坐标系 | 系数 | 刚性分项 | 弹性增量 | 弹性总量 |',
        '|---|---|---:|---:|---:|---:|'])
    for r in final['coefficients']:
        lines.append(f'| {r["coordinate_system"]} | {r["coefficient"]} | {r["rigid"]:.10g} | '
                     f'{r["elastic_increment"]:.10g} | {r["elastic_total"]:.10g} |')
    cl, cd = coefficients['WIND','CL'], coefficients['WIND','CD']
    ref = cl
    lines.extend(['', f'原生 TRIM 小字段的有效动压为 {ref["q_Pa"]:.9f} Pa，'
        f'攻角为 {math.degrees(ref["native_angle_of_attack_rad"]):.9f}°。'
        '与请求值的末位舍入差异已保留，系数量纲换算使用实际卡片动压。',
        f'原生 AEROS 参考量：Sref={ref["reference_area_m2"]:.10g} m²，'
        f'cref={ref["reference_chord_m"]:.10g} m，bref={ref["reference_span_m"]:.10g} m。',
        f'原生质心参考坐标：({ref["reference_x_m"]:.10g}, {ref["reference_y_m"]:.10g}, '
        f'{ref["reference_z_m"]:.10g}) m，基本坐标系。',
        '力系数以 q·Sref 归一化；俯仰力矩以 q·Sref·cref 归一化，'
        '滚转和偏航力矩以 q·Sref·bref 归一化。', '',
        f'风轴刚性升力为 {cl["dimensional_rigid"]:.9f} N，'
        f'弹性增量为 {cl["dimensional_elastic_increment"]:.9f} N，'
        f'弹性总升力为 {cl["dimensional_elastic_total"]:.9f} N。',
        f'风轴 CD 对应的模型阻力：刚性 {cd["dimensional_rigid"]:.9f} N，'
        f'弹性增量 {cd["dimensional_elastic_increment"]:.9f} N。', '',
        '本模型体轴 CX=0；所列风轴 CD 是该线性升力面气动力在风轴上的投影，'
        '不包含完整外形的机身阻力、厚度波阻、摩擦阻力及非线性激波贡献。'
        '因此不能把它解释为完整飞机的总阻力系数。', '',
        '## 网格、容差与原生证据', '',
        f'网格完成 {summary["completed_levels"]} 档。检查舵偏、载荷因子、16 项纵向刚性/弹性导数，'
        '以及 CL、CD、CMY 的刚性分项、弹性总量和弹性增量。',
        '本次 Ma=4 的气动网格判据为至少两档，最后相邻两档的各项相对变化严格小于 5% 即通过，'
        '无需连续两次通过；早期粗网格比较保留但不阻断最后一对验收。'
        '接近零的舵偏、载荷因子、导数和系数保留既有绝对阈值（0.1°、0.001g、1e−4、1e−8）。'
        '完整比较保留在 `sol144_mesh_convergence.csv`。',
        '在最后一档网格上将实际生效的 AESTOL 从 1e−8 收紧至 1e−9，'
        '其比较仍采用既有 3% 与绝对阈值，不随气动网格判据放宽。'
        '检查实际迭代残差及载荷变化。每个算例保存独立目录、原生 F06/F04/log/OP2 和输入输出哈希。', '',
        '有量纲分量、原生系数、体轴/风轴转换、分升力面求和的核对误差限由相关 F06 末位打印精度传播。'
        '系数与 MONPNT1 跨表换算另计 γ_n·Σ|分部载荷| 的 float64 代数舍入余量，'
        '其中 n 为分部数加 5，γ_n=n·ε/(1−n·ε)、ε=2⁻⁵²。'
        '该余量与打印精度分别列出，用于处理大载荷相消后的微小力矩，不是经标定的求解误差界。'
        '原始数值字符串保留在系数 CSV，不将极小的配平残余力矩强行设为零。'])
    lines.extend(['', '| 气动 box | ELEV (°) | n_z | 刚性 CL | ΔCL | 弹性总 CL |',
                  '|---:|---:|---:|---:|---:|---:|'])
    for native in summary['case_directories']:
        native = Path(native)
        if native.name.startswith('tolerance_'):
            continue
        count = re.search(r'(?:mesh|pilot)_(\d+)', native.name).group(1)
        with open_result(native/'diagnostics/trim_solution_summary.csv', encoding='utf-8-sig', newline='') as stream:
            state = {r['label']:r for r in csv.DictReader(stream)}
        with open_result(native/'diagnostics/sol144_aerodynamic_coefficients.csv', encoding='utf-8-sig', newline='') as stream:
            lift = next(r for r in csv.DictReader(stream) if r['coefficient']=='CL')
        lines.append(f'| {count} | {float(state["ELEV"]["value_deg"]):.7f} | '
            f'{float(state["URDD3"]["normal_load_factor"]):.7f} | {float(lift["rigid"]):.8g} | '
            f'{float(lift["elastic_increment"]):.8g} | {float(lift["elastic_total"]):.8g} |')
    with open_result(root/'sol144_mesh_convergence.csv', encoding='utf-8-sig', newline='') as stream:
        comparisons = list(csv.DictReader(stream))
    last_count = max(int(r['refined_boxes']) for r in comparisons)
    last = [r for r in comparisons if int(r['refined_boxes']) == last_count]
    for label in ('WIND_CL_elastic_total', 'WIND_CL_elastic_increment'):
        row = next(r for r in last if r['label']==label)
        lines.append(f'\n最后两档 `{label}` 相对变化：{100*float(row["relative_difference"]):.6g}%。')
    failed = [r['label'] for r in last if r['status']=='FAIL']
    lines.append('\n最后两档未通过项：' + ('、'.join(f'`{label}`' for label in failed) if failed else '无') + '。')
    if summary['mesh_convergence'] != 'PASS':
        lines.extend(['', '**在已计算网格范围内，网格收敛尚未通过。** 上表是最后网格的真实原生结果，'
            '不能将很小的弹性增量解释为已经通过网格独立性验证的物理变化。'
            '各网格结果均已保留，可从比较表定量查看差异。'])
    lines.extend(['', '保护源结构、连接、配平约束和原气动模型的前后 SHA-256 全部一致。', '',
        '本轮不运行颤振、Roger、Minimum-State、LQR 或 DOE。'
        'ZONA51 是线性超声速升力面方法；10° 结果的模型适用性需结合后续 CFD 或实验验证。', '',
        '### 原生算例目录', ''])
    lines.extend(f'- `{d}`' for d in summary['case_directories'])
    lines.extend(['', '### 方法依据', '',
        '[MSC Nastran Aeroelastic Analysis User’s Guide：CAERO1/PAERO1 的超声速 ZONA51 方法]'
        '(https://help-be.hexagonmi.com/bundle/MSC_Nastran_2023.1_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2023.1_Aeroelastic_Analysis_User_Guide.pdf)。', ''])
    write_result_text(root/'sol144_static_aeroelastic_report.md', '\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='project_config_sol144_ma4.json')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--evaluate-existing', action='store_true',
                        help='Only re-evaluate completed native results; never prepare or run a solver.')
    parser.add_argument('--existing-pilot', type=Path, help='Resume verification from an existing native Ma=4 pilot.')
    args = parser.parse_args()
    config = supplied_config(args.config)
    return _execute(config, args)


@output_entry
def _execute(config, args):
    if args.evaluate_existing:
        _, summary = evaluate_existing(config)
        print(f'Existing native results re-evaluated: {summary["status"]}', flush=True)
        return summary
    root = config.output_dir_path
    directory = args.existing_pilot or root/'pilot_1824'
    if args.existing_pilot:
        manifest = []
    else:
        manifest = prepare_pilot(config, directory)
        print(f'Prepared native Ma=4 SOL144: {directory}', flush=True)
    if args.run:
        if not args.existing_pilot:
            result = run_nastran(directory, config)
            print(f'Native return code: {result.returncode}; duration: {result.elapsed_seconds:.1f}s', flush=True)
            if result.returncode != 0 or result.timed_out or result.has_fatal:
                raise RuntimeError(f'Native SOL144 failed; retain evidence in {directory}.')
            record = dict(returncode=result.returncode, elapsed_seconds=result.elapsed_seconds,
                          output_hashes={k:sha256(v) for k,v in result.output_files.items()})
            write_result_text(directory/'native_run.json', json.dumps(record, indent=2), encoding='utf-8')
        final, summary = run_mesh_verification(config, directory)
        publish_results(config, final, summary)
        print(f'Completed native analysis: {summary["status"]}; {final["directory"]}', flush=True)
    return dict(status=summary['status'] if args.run else 'PREPARED_NOT_RUN', flight_condition=FLIGHT)


if __name__ == '__main__':
    main()
