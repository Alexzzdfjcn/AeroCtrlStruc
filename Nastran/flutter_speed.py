"""Native MSC SOL145 speed searches on the frozen 79 t elastic subsystem."""

from __future__ import annotations

from Nastran.output_layout import copy_result, describe_task_directory, open_result, output_entry, plot_path, read_result_text, result_exists, result_is_file, write_result_text

import csv
import hashlib
import json
import math
import re
import shutil
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.ase_elevator import read_deck
from Nastran.ase_validation import file_hash, printed_precision, solver_messages
from Nastran.flutter_diagnostics import complex_mac, write_csv
from Nastran.flutter_search import (ModalProjector, read_f06_roots,
    read_modal_eigenvalues_f06, read_pk_modal_vectors_f06, subspace_mac)
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner import run_nastran


RHO = .52517
SOUND_SPEED = 308.0655
INCLUDES = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf', 'caero_flutter_model.bdf')
SCAN_TYPES = ('FIXED_MACH_PK', 'MATCHED_PATH_PKNL')
INITIAL_MACHS = tuple(.4 + .05*i for i in range(9))
REFERENCE = 'output/MA37_ase_state_space/elastic_minimum_state/elastic_sol145_reference_36'
K_TABLE = 'output/MA37_ase_state_space/native_low_k_diagnostics/corrected_36/mkaero_refinement_plan.csv'
CRITICAL_FIELDS = ['variant', 'scan_type', 'velocity_m_s', 'dynamic_pressure_pa', 'mach',
    'frequency_hz', 'eigenvalue_real', 'eigenvalue_imag', 'nastran_damping_g',
    'native_vector_sigma', 'native_vector_omega', 'raw_vector_sigma', 'raw_vector_omega',
    'v_lower', 'v_upper', 'velocity_verification_change', 'frequency_verification_change',
    'pk_epsilon', 'native_basis_source', 'modal_basis_source',
    'matched_branch_id', 'current_native_branch', 'sol103_mode', 'coefficient_real',
    'coefficient_imag', 'participation_fraction', 'native_op2', 'native_f06']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with open_result(Path(path), encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def speed_paths(config):
    raw = config.flutter_speed
    base = config.base_dir
    paths = dict(source=(base/raw.get('source_dir', 'output/MA37_ase/stage1/sol145')).resolve(),
                 reference=(base/raw.get('reference_dir', REFERENCE)).resolve(),
                 k_table=(base/raw.get('k_table', K_TABLE)).resolve(),
                 output=config.output_dir_path.resolve(),
                 baseline=(base/'output/MA37_flutter_speed').resolve(),
                 sensitivity=(base/'output/MA37_flutter_sensitivity').resolve())
    for source in (paths['source'], paths['reference'], paths['k_table'].parent):
        for target in (paths['output'], paths['sensitivity'], paths['baseline']):
            require(not source.is_relative_to(target) and not target.is_relative_to(source),
                    'Flutter output overlaps protected native evidence.')
    require(config.unit_system == 'SI', 'The frozen speed search requires SI units.')
    require(config.nastran_run_mode == 'in_place', 'Independent native jobs require in_place output.')
    return paths


def flight_point(speed, scan_type):
    require(scan_type in SCAN_TYPES and math.isfinite(speed) and speed > 0, 'Invalid speed point.')
    return dict(velocity_m_s=float(speed), mach=.6 if scan_type == SCAN_TYPES[0] else speed/SOUND_SPEED,
                density_kg_m3=RHO, density_ratio=1., dynamic_pressure_pa=.5*RHO*speed**2)


def cache_key_scale(ks):
    ks = np.asarray(ks, dtype=float)
    require(len(ks) > 3 and np.all(np.isfinite(ks)) and np.all(ks > 0)
            and np.all(np.diff(ks) > 0), 'MKAERO k values must be positive, increasing and unique.')
    for power in range(8, 3, -1):
        scale = 10**power
        keys = np.floor(ks*scale + .5).astype(np.int64)
        if keys[-1] < 2**31-1 and len(set(keys)) == len(keys):
            return scale
    raise ValueError('No safe unique integer cache keys for the requested k table.')


def written_k_values(ks):
    # MKAERO1 uses native eight-character fields even in a large-field include.
    from pyNastran.bdf.field_writer_8 import print_float_8
    from pyNastran.bdf.bdf_interface.assign_type import interpret_value
    result = [float(interpret_value(print_float_8(float(k)))) for k in ks]
    cache_key_scale(result)
    return result


def extend_k(ks, maximum_frequency, chord, minimum_speed, rows=()):
    required = 1.25*math.pi*maximum_frequency*chord/minimum_speed
    actual = [abs(r['eigenvalue_imag'])*chord/(2*r['velocity_m_s'])
              for r in rows if r['root_type'] == 'oscillatory']
    high = max([required, *[1.25*k for k in actual]])
    result = list(ks)
    if high > result[-1]:
        count = max(2, math.ceil(math.log(high/result[-1])/math.log(1.4)))
        result += np.geomspace(result[-1], high, count+1)[1:].tolist()
    if actual and min(actual) < result[0]:
        result = np.geomspace(.8*min(actual), result[0], 5)[:-1].tolist()+result
    written = written_k_values(result)
    if written[-1] < high:
        result[-1] = high*(1+1e-6)  # Retain the requested margin after native-field rounding.
        written = written_k_values(result)
    return written


def source_audit(config, paths):
    source, reference = paths['source'], paths['reference']
    checked = []
    for name in INCLUDES:
        require(result_is_file(source/name), f'Missing baseline include: {source/name}')
        require(result_is_file(reference/name), f'Missing reference include: {reference/name}')
    acceptance = {r['check']: r['status'] for r in csv_rows(source.parent.parent/'stage_acceptance.csv')}
    require(acceptance.get('stage1_gate') == 'PASS', 'Baseline has no accepted stage1 gate.')
    require(csv_rows(reference/'reference_status.csv')[0]['status'] == 'PASS', 'Elastic native reference is unaccepted.')
    model = read_deck(source/'main_sol145.bdf')
    require(model.sol == 145 and model.aero and abs(model.aero.rho_ref-RHO) < 1e-12,
            'Frozen SOL145 reference density differs.')
    boxes = sum((c.nspan or len(model.aefacts[c.lspan].fractions)-1)*
                (c.nchord or len(model.aefacts[c.lchord].fractions)-1) for c in model.caeros.values())
    require(boxes == 1824 and not model.epoints and not model.card_count.get('TF', 0),
            'Frozen baseline box/state count differs.')
    from pyNastran.bdf.mesh_utils.mass_properties import mass_properties_nsm
    model.cross_reference()
    mass, cg, inertia = mass_properties_nsm(model, nsm_id=19001)
    require(abs(mass-79000.) < .001, f'Frozen selected mass is {mass}, expected 79000 kg.')
    modes = read_modal_eigenvalues_f06(source/'main_sol145.f06')
    selected = [m for m, r in modes.items() if r['frequency_hz'] > .001]
    require(len(modes) == 50 and len(selected) == 44 and selected == list(range(7, 51)),
            'Frozen baseline is not six rigid plus 44 elastic normal modes.')
    ks = [float(r['k_written']) for r in csv_rows(paths['k_table'])]
    require(len(ks) == 36, 'The accepted native reference k grid must contain 36 values.')
    return dict(inputs=checked, mass_kg=mass, cg=cg.tolist(), inertia=inertia.tolist(),
                boxes=boxes, chord=model.aero.cref, selected_modes=selected, k=ks,
                maximum_frequency=max(modes[m]['frequency_hz'] for m in selected))


def copy_inputs(source, directory, *, structure=None):
    directory.mkdir(parents=True, exist_ok=True)
    for name in INCLUDES:
        copy_result(structure if name == INCLUDES[0] and structure else source/name, directory/name)


def write_speed_deck(directory, scan_type, speeds, ks, epsilon, *, export_gaf=False, physical_vectors=False):
    method = 'PK' if scan_type == SCAN_TYPES[0] else 'PKNL'
    model = new_bulk_model()
    model.add_eigrl(1, nd=50, norm='MASS')
    for name, value in [('POST', -1), ('LMODES', 0), ('LFREQ', .001), ('VREF', 1.), ('GRDPNT', 0)]:
        model.add_param(name, [value])
    points = {i: flight_point(v, scan_type) for i, v in enumerate(sorted(set(speeds)), 1)}
    machs = sorted({p['mach'] for p in points.values()})
    for mach in machs:
        for i in range(0, len(ks), 8):
            model.add_mkaero1([mach], ks[i:i+8])
    cases = ['ECHO = NONE', 'NSM = 19001', 'RESVEC = NO']
    for sid, point in points.items():
        offset = 23000+3*sid
        model.add_flfact(offset, [point['density_ratio']])
        model.add_flfact(offset+1, [point['mach']])
        model.add_flfact(offset+2, [-point['velocity_m_s']])
        card = model.add_flutter(25000+sid, method, offset, offset+1, offset+2,
                                 nvalue=44, epsilon=epsilon)
        card.imethod = 'TCUB'  # pyNastran coerces this to L in both constructors.
        cases += [f'SUBCASE {sid}', f'  LABEL = {method} V {point["velocity_m_s"]:.10g}',
                  '  METHOD = 1', f'  FMETHOD = {25000+sid}', '  SVECTOR(PLOT) = ALL']
        if physical_vectors or export_gaf:
            cases.append('  DISPLACEMENT(PLOT) = ALL')
    write_bulk_include(model, directory/'flutter_parameters.bdf', size=16)
    scale = cache_key_scale(ks)
    dmap = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
            f'IKBAR=NINT({scale:.1E}*KBAR) $', "ALTER 'SDR1.*QHH'",
            "MESSAGE //'SPEED GAF'/CNTR/MACHNO/KBAR/IKBAR/NOQHH/DOAMP $"]
    assignments = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=UNFORMATTED"]
    if export_gaf:
        require(len(machs) == 1, 'Pilot GAF export requires one Mach.')
        assignments += [f"ASSIGN OUTPUT4='gaf_{i:02d}.op4',UNIT={100+i},FORM=FORMATTED"
                        for i in range(1, len(ks)+1)]
        dmap += ['TYPE PARM,,I,N,SPUNIT $', 'SPUNIT=100+CNTR $',
                 'OUTPUT4 QHH,,,,//0/SPUNIT/0//17 $']
    dmap += ["ALTER 'sys108 = getsys'", 'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $',
             'ENDALTER', 'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
             f'IKBAR=NINT({scale:.1E}*KBAR) $', "ALTER 'DOAMG=.*NOAJJ0'",
             "MESSAGE //'SPEED AIC'/MACHNO/KBAR/IKBAR/NOAJJ0/DOAMG $", 'ENDALTER', 'DIAG 50']
    deck = write_case_control_deck(directory/'main_sol145.bdf', 145,
        'MA37 native elastic speed search '+method, [], cases,
        [f"INCLUDE '{name}'" for name in INCLUDES]+["INCLUDE 'flutter_parameters.bdf'"])
    text = read_result_text(deck, encoding='ascii').replace('SOL 145',
        '\n'.join(assignments+['SOL 145']+dmap), 1)
    write_result_text(deck, text, encoding='ascii')
    write_csv(directory/'flight_points.csv', [dict(subcase=sid, **p) for sid, p in points.items()])
    return points, scale


def normal_mode_audit(f06):
    modes = read_modal_eigenvalues_f06(f06)
    selected = [m for m, r in modes.items() if r['frequency_hz'] > .001]
    require(len(modes) == 50 and len(selected) == 44 and len(modes)-len(selected) == 6,
            'SOL145/SOL103 modal selection is not six rigid plus 44 elastic modes.')
    require(all(abs(r['generalized_mass']-1) < 1e-5 for r in modes.values()), 'Normal modes are not MASS normalized.')
    return modes, selected


def root_tolerance(row):
    sigma, omega = row['eigenvalue_real'], row['eigenvalue_imag']
    scale = max(1e-9, 1e-6*abs(complex(sigma, omega)))
    sigma_error = max(scale, printed_precision(row['raw_sigma']), row.get('sigma_variation', 0.))
    g_error = (max(printed_precision(row['raw_g']), 2*sigma_error/abs(omega),
                   row.get('g_variation', 0.)) if row['root_type'] == 'oscillatory' else None)
    row.update(sigma_tolerance=sigma_error, g_tolerance=g_error,
               stability_status=('UNSTABLE' if sigma > sigma_error else 'STABLE'
                                 if sigma < -sigma_error else 'NEAR_NEUTRAL'))
    if row['root_type'] == 'oscillatory':
        row['zeta'] = -sigma/math.hypot(sigma, omega)
    else:
        row['zeta'] = None
    return row


def read_native_job(directory, scan_type, points, ks, chord, epsilon, *, write_audit=True):
    f06 = directory/'main_sol145.f06'
    method = 'PK' if scan_type == SCAN_TYPES[0] else 'PKNL'
    rows = read_f06_roots(f06, RHO, points=points, method=method)
    modes, selected = normal_mode_audit(f06)
    raw, case, branch, active = {}, 0, None, False
    for line in read_result_text(f06, errors='replace').splitlines():
        match = re.search(r'\bSUBCASE\s+(\d+)', line)
        if match:
            case = int(match[1])
        match = re.search(r'POINT\s*=\s*(\d+).*METHOD\s*=\s*(\w+)', line)
        if match:
            branch, active = int(match[1]), False
        if 'KFREQ' in line and 'VELOCITY' in line:
            active = True
            continue
        if active and not line.strip():
            active = False
        tokens = line.split()
        if active and branch and len(tokens) in (7, 9):
            try:
                [float(t.replace('D', 'E')) for t in tokens]
                raw[case, branch] = tokens
            except ValueError:
                pass
    vectors = read_pk_modal_vectors_f06(f06)
    coverage, inventory = [], []
    for sid in points:
        group = [r for r in rows if r['subcase'] == sid]
        native = [v for v in vectors if v['subcase'] == sid]
        require(len(group) == 44 and len(native) >= 44, f'Incomplete 44-branch native set in subcase {sid}.')
        require(all(len(v['coordinates']) == 44 for v in native), 'Native vector coordinate count differs from 44.')
        poles = np.array([complex(r['eigenvalue_real'], abs(r['eigenvalue_imag'])) for r in group])
        cost = abs(poles[:, None]-np.array([v['eigenvalue'] for v in native])[None, :])
        used = set()
        for i, j in zip(*linear_sum_assignment(cost)):
            r, v = group[i], native[j]
            require(cost[i, j] <= max(1e-10, 1e-5*abs(poles[i])), 'Native root/vector association failed.')
            used.add(j)
            coeff = v['coordinates'] / np.linalg.norm(v['coordinates'])
            order = np.argsort(abs(coeff)**2)[::-1]
            original_tokens = raw[sid, r['branch']]
            tokens = ([original_tokens[i] for i in (0, 1, 4, 5, 6, 7, 8)]
                      if len(original_tokens) == 9 else original_tokens)
            r['printed_velocity_m_s'] = r['velocity_m_s']
            r.update(points[sid])
            r.update(coefficients=coeff, modal_modes=selected, dominant_mode=selected[int(order[0])],
                     native_vector_sigma=v['eigenvalue'].real, native_vector_omega=v['eigenvalue'].imag,
                     raw_vector_sigma=v['eigenvalue_tokens'][0], raw_vector_omega=v['eigenvalue_tokens'][1],
                     native_source_line=v['native_source_line'], native_vector_ordinal=v['native_vector_ordinal'],
                     current_native_branch=r['branch'], raw_k=tokens[0], raw_velocity=tokens[2],
                     raw_mach=original_tokens[3] if len(original_tokens) == 9 else str(r['mach']),
                     raw_density_ratio=original_tokens[2] if len(original_tokens) == 9 else str(r['density_ratio']),
                     raw_g=tokens[3], raw_frequency=tokens[4], raw_sigma=tokens[5], raw_omega=tokens[6],
                     scan_type=scan_type, pk_epsilon=epsilon, native_f06=str(f06.resolve()),
                     native_op2=str((directory/'main_sol145.op2').resolve()), representative=True)
            root_tolerance(r)
            if r['root_type'] == 'oscillatory':
                actual = abs(r['eigenvalue_imag'])*chord/(2*points[sid]['velocity_m_s'])
                omega_precision = printed_precision(tokens[6])
                tol = printed_precision(tokens[0])+omega_precision*chord/(2*points[sid]['velocity_m_s'])
                ok = ks[0] <= actual <= ks[-1] and abs(actual-r['printed_reduced_frequency']) <= tol
                require(abs(r['frequency_hz']-abs(r['eigenvalue_imag'])/(2*math.pi)) <=
                        printed_precision(tokens[4])+printed_precision(tokens[6])/(2*math.pi), 'Native f/omega mismatch.')
                require(abs(r['nastran_damping_g']-2*r['eigenvalue_real']/abs(r['eigenvalue_imag'])) <=
                        printed_precision(tokens[3])+2*printed_precision(tokens[5])/(abs(r['eigenvalue_imag'])-omega_precision)+
                        2*abs(r['eigenvalue_real'])*omega_precision/(abs(r['eigenvalue_imag'])*
                            (abs(r['eigenvalue_imag'])-omega_precision)), 'Native g/sigma/omega mismatch.')
                coverage.append(dict(subcase=sid, branch=r['branch'], actual_k=actual,
                    printed_k=r['printed_reduced_frequency'], k_min=ks[0], k_max=ks[-1], status='PASS' if ok else 'FAIL'))
                require(ok, 'Native reduced frequency lies outside MKAERO coverage or printed precision.')
        for j, v in enumerate(native):
            if j in used:
                continue
            require(abs(v['eigenvalue'].imag) <= 1e-6, 'Unassociated oscillatory native vector.')
            sigma = v['eigenvalue'].real
            coeff = v['coordinates']/np.linalg.norm(v['coordinates'])
            p = points[sid]
            extra = dict(p, subcase=sid, branch=f'LESS_REAL_VECTOR_{j+1}', current_native_branch='',
                native_source_line=v['native_source_line'], native_vector_ordinal=v['native_vector_ordinal'],
                eigenvalue_real=sigma, eigenvalue_imag=0., frequency_hz=0., root_type='real',
                nastran_damping_g=None, reduced_frequency=None, coefficients=coeff, modal_modes=selected,
                raw_sigma=v['eigenvalue_tokens'][0], raw_omega=v['eigenvalue_tokens'][1], raw_g='',
                scan_type=scan_type, pk_epsilon=epsilon, native_f06=str(f06.resolve()),
                native_op2=str((directory/'main_sol145.op2').resolve()), representative=False,
                dominant_mode=selected[int(np.argmax(abs(coeff)))])
            rows.append(root_tolerance(extra))
        complete = [r for r in rows if r['subcase'] == sid]
        finite_count = sum(2 if r['root_type'] == 'oscillatory' else 1 for r in complete)
        require(finite_count == 88, 'Native 44-coordinate finite-root inventory is incomplete.')
        inventory.append(dict(subcase=sid, representative_roots=44, finite_roots=finite_count,
            elastic_oscillatory_branches=sum(r['root_type'] == 'oscillatory' for r in group), status='PASS'))
    if write_audit:
        write_csv(directory/'k_coverage.csv', coverage)
        write_csv(directory/'selected_modes.csv', [dict(modes[m], retained=m in selected) for m in modes])
        write_csv(directory/'root_inventory.csv', inventory)
    return rows


def native_mass(f06):
    text = read_result_text(Path(f06), errors='replace')
    block = text.split('MASS AXIS SYSTEM (S)', 1)
    require(len(block) == 2, 'Native F06 has no grid-point weight report.')
    values = re.findall(r'^\s+[XYZ]\s+([\d.E+-]+)\s+', block[1], re.MULTILINE)[:3]
    require(len(values) == 3, 'Native mass axes are incomplete.')
    mass = np.array([float(value) for value in values])
    tolerance = np.array([printed_precision(value) for value in values])+1e-6
    require(np.all(abs(mass-79000.) <= tolerance), 'Native model mass differs from 79 t.')
    return mass


def solver_audit(directory, stem, run=None):
    messages = []
    for suffix in ('.f06', '.f04', '.log'):
        p = directory/(stem+suffix)
        require(result_is_file(p) and p.stat().st_size > 0, f'Missing native solver evidence: {p}')
        messages += solver_messages(p)
    write_csv(directory/'solver_message_audit.csv', messages,
              ['file', 'line', 'category', 'status', 'message', 'context'])
    require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages), 'Native solver message audit failed.')
    log = read_result_text(directory/(stem+'.log'), errors='replace')
    require(re.search(r'Analysis complete\s+0', log), 'Native solver has no successful completion record.')
    require(run is None or run.returncode == 0 and not run.has_fatal and not run.timed_out, 'Native solver failed.')
    require(result_is_file(directory/(stem+'.op2')), 'Native OP2 is missing.')
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    read_op2(str(directory/(stem+'.op2')), include_results=[], debug=False,
             build_dataframe=False, log=SimpleLogger(level='error'))
    mass = native_mass(directory/(stem+'.f06'))
    write_csv(directory/'native_mass_audit.csv', [dict(axis=axis, mass_kg=value, status='PASS')
              for axis, value in zip('XYZ', mass)])


class NativeJobs:
    def __init__(self, config, source, variant_dir, chord, structure=None):
        self.config, self.source, self.root, self.chord = config, source, variant_dir, chord
        self.structure = structure or source/INCLUDES[0]
        self.history = []
        self.common_basis = None
        self.basis_transforms = {}
        self.native_records = []

    def directory(self, spec, label):
        self.case_counts = getattr(self, 'case_counts', {})
        ordinal = self.case_counts.get(label, 0) + 1
        self.case_counts[label] = ordinal
        name = label if ordinal == 1 else f'{label}_{ordinal}'
        directory = self.root/name
        state = dict(spec=spec, status='PREPARED')
        describe_task_directory(directory, '自由模态基底提取。' if spec['solution'] == 103 else '真实SOL145速度点、候选边界细化或收敛性复核；PK与PKNL分别保存。',
            parameters={k: v for k, v in spec.items() if k != 'k'},
            inputs=[self.structure], state=state)
        copy_inputs(self.source, directory, structure=self.structure)
        return directory, False, state

    def input_hashes(self, directory, state):
        # Compatibility hook: fresh native solves no longer use hash-based reuse.
        state['directory'] = str(directory)

    def finish(self, directory, state, run=None):
        state.update(status='PASS', elapsed_seconds=run.elapsed_seconds if run else None)

    def modal(self, run_requested=True):
        directory, reuse, state = self.directory(dict(solution=103, normal_modes=50), 'modal')
        if not reuse:
            bulk = new_bulk_model()
            bulk.add_eigrl(1, nd=50, norm='MASS')
            bulk.add_param('POST', [-1]); bulk.add_param('GRDPNT', [0])
            write_bulk_include(bulk, directory/'modal_parameters.bdf', size=16)
            write_case_control_deck(directory/'main_sol103.bdf', 103, 'MA37 frozen free normal modes', [],
                ['ECHO = NONE', 'NSM = 19001', 'RESVEC = NO', 'SUBCASE 1', '  METHOD = 1',
                 '  DISPLACEMENT(PLOT) = ALL'], [f"INCLUDE '{name}'" for name in INCLUDES[:2]]+
                ["INCLUDE 'modal_parameters.bdf'"])
            self.input_hashes(directory, state)
            if not run_requested:
                return directory, None
            print('MSC SOL103:', directory, flush=True)
            run = run_nastran(directory, self.config, bdf_filename='main_sol103.bdf')
            solver_audit(directory, 'main_sol103', run)
            normal_mode_audit(directory/'main_sol103.f06')
            self.finish(directory, state, run)
        elif state['status'] != 'PASS':
            solver_audit(directory, 'main_sol103')
            normal_mode_audit(directory/'main_sol103.f06')
            self.finish(directory, state)
        modes, selected = normal_mode_audit(directory/'main_sol103.f06')
        write_csv(directory/'selected_modes.csv', [dict(modes[m], retained=m in selected) for m in modes])
        return directory, modes

    def solve(self, scan_type, speeds, ks, epsilon=1e-5, label='scan', export_gaf=False, physical_vectors=False):
        ks = written_k_values(ks)
        spec = dict(solution=145, scan_type=scan_type, speeds=sorted(set(speeds)), k=list(ks),
                    epsilon=epsilon, export_gaf=export_gaf, physical_vectors=physical_vectors,
                    basis_export=True)
        directory, reuse, state = self.directory(spec, label)
        if reuse:
            points = {i: flight_point(v, scan_type) for i, v in enumerate(spec['speeds'], 1)}
            solver_audit(directory, 'main_sol145')
        else:
            points, scale = write_speed_deck(directory, scan_type, speeds, ks, epsilon,
                export_gaf=export_gaf, physical_vectors=physical_vectors)
            self.input_hashes(directory, state)
            print(f'MSC SOL145 {scan_type}, {len(points)} speed points, {len(ks)} k, EPS={epsilon:g}: {directory}', flush=True)
            run = run_nastran(directory, self.config, bdf_filename='main_sol145.bdf')
            solver_audit(directory, 'main_sol145', run)
        rows = read_native_job(directory, scan_type, points, ks, self.chord, epsilon)
        self.audit_cache(directory, points, ks)
        phi, mass, stiffness = read_native_basis(directory/'native_basis.op4')
        require(np.max(abs(mass-np.eye(44))) < 1e-5, 'Native normal basis is not MASS normalized.')
        normal, retained = normal_mode_audit(directory/'main_sol145.f06')
        expected = np.array([(2*math.pi*normal[m]['frequency_hz'])**2 for m in retained])
        require(np.max(abs(np.diag(stiffness)/expected-1)) < 1e-6,
                'Native OP4 stiffness does not match the selected F06 normal modes.')
        if self.common_basis is None:
            self.common_basis = phi, directory/'native_basis.op4'
        transform, residual = align_basis(self.common_basis[0], phi)
        self.basis_transforms[directory] = transform
        for r in rows:
            r['native_modal_coordinates'] = ';'.join(f'{c.real:.16g},{c.imag:.16g}' for c in r['coefficients'])
            r['coefficients'] = transform@r['coefficients']
            r['coefficients'] /= np.linalg.norm(r['coefficients'])
            r['modal_basis_source'] = str(self.common_basis[1].resolve())
            r['native_basis_source'] = str((directory/'native_basis.op4').resolve())
            r['solver_case_label'] = label
        write_csv(directory/'basis_alignment.csv', [dict(common_basis=str(self.common_basis[1].resolve()),
            residual=residual, mass_identity_error=float(np.max(abs(mass-np.eye(44)))), status='PASS')])
        if not reuse or state['status'] != 'PASS':
            self.finish(directory, state, run if not reuse else None)
        self.history.append(dict(scan_type=scan_type, directory=str(directory.resolve()), epsilon=epsilon,
            speed_points=len(points), k_count=len(ks), status='PASS', reused=reuse))
        write_csv(self.root/'solver_history.csv', self.history)
        known = {(r['native_f06'], r['subcase'], r['branch']) for r in self.native_records}
        self.native_records += [dict(r) for r in rows if
            (r['native_f06'], r['subcase'], r['branch']) not in known]
        return rows

    def audit_cache(self, directory, points, ks):
        text = read_result_text(directory/'main_sol145.f06', errors='replace')
        number = r'[\d.E+-]+'
        gaf = [dict(counter=int(c), mach=float(m), k=float(k), ikbar=int(key),
                    presence=int(p), recomputed=flag == 'TRUE', source='FLUTTER')
               for c, m, k, key, p, flag in re.findall(
                   rf'\^\^\^SPEED GAF\s+(\d+)\s+({number})\s+({number})\s+(\d+)\s*(-?\d+)\s+(TRUE|FALSE)', text)]
        aic = [dict(mach=float(m), k=float(k), ikbar=int(key), presence=int(p),
                    recomputed=flag == 'TRUE', source='PFAERO')
               for m, k, key, p, flag in re.findall(
                   rf'\^\^\^SPEED AIC\s+({number})\s+({number})\s+(\d+)\s*(-?\d+)\s+(TRUE|FALSE)', text)]
        write_csv(directory/'native_cache_trace.csv', gaf+aic)
        scale = cache_key_scale(ks)
        for mach in sorted({p['mach'] for p in points.values()}):
            for k in ks:
                for records in (gaf, aic):
                    matches = [r for r in records if abs(r['mach']-mach) < 5e-7 and abs(r['k']/k-1) < 5e-7]
                    require(matches and any(r['recomputed'] for r in matches), f'No independently computed native AIC/GAF at M={mach}, k={k}.')
                    require(all(r['ikbar'] == math.floor(k*scale+.5) for r in matches), 'Native cache key differs from requested k.')


def read_native_basis(path, coordinate_count=44):
    from pyNastran.op4.op4 import read_op4
    with open_result(Path(path), 'rb') as stream:
        binary_64 = stream.read(4) == struct.pack('<i', 48)
    matrices = (read_basis_binary_64(path, coordinate_count) if binary_64 else
                read_op4(str(path), matrix_names=['MHH', 'KHH', 'PHDH'], precision='double'))
    values = {}
    for name, item in matrices.items():
        value = item if isinstance(item, np.ndarray) else item.data if hasattr(item, 'data') else item[1]
        values[name] = value.toarray() if hasattr(value, 'toarray') else np.asarray(value)
    require(set(values) == {'MHH', 'KHH', 'PHDH'} and values['PHDH'].shape[1] == coordinate_count,
            f'Native basis OP4 lacks {coordinate_count} coordinates.')
    # A fixed sample of the same native d-set gives an overdetermined basis map.
    phi = (values['PHDH'] if binary_64 else
           values['PHDH'][np.linspace(0, len(values['PHDH'])-1, 6000, dtype=int)])
    return phi, values['MHH'], values['KHH']


def read_basis_binary_64(path, coordinate_count=44):
    """Read this MSC 2024.1 real dense OP4 format (64-bit words, 32-bit record markers)."""
    values = {}
    with open_result(Path(path), 'rb') as stream:
        def record():
            marker = stream.read(4)
            if not marker:
                return None
            require(len(marker) == 4, 'Truncated OP4 record marker.')
            size = struct.unpack('<i', marker)[0]
            require(size > 0, 'Invalid native OP4 record length.')
            payload = stream.read(size)
            require(len(payload) == size and stream.read(4) == marker, 'Truncated or corrupt native OP4 record.')
            return payload
        while (header := record()) is not None:
            require(len(header) == 48, 'Unsupported native basis OP4 header.')
            ncols, nrows, form, kind, name = struct.unpack('<4q16s', header)
            name = name.decode('ascii').strip()
            require(name in ('MHH', 'KHH', 'PHDH') and kind == 1 and ncols == coordinate_count,
                    'Unexpected native basis matrix or word format.')
            nrows = abs(nrows)
            indices = np.linspace(0, nrows-1, min(6000, nrows), dtype=int)
            matrix = np.zeros((len(indices), ncols))
            while True:
                data = record()
                require(data is not None and len(data) >= 24, 'Incomplete native basis matrix.')
                column, row, count = struct.unpack('<3q', data[:24])
                require(len(data) == 24+8*count, 'Native OP4 word count differs from record length.')
                if column == ncols+1:
                    break
                require(1 <= column <= ncols and row > 0 and row-1+count <= nrows,
                        'Invalid native OP4 dense block bounds.')
                selected = (indices >= row-1) & (indices < row-1+count)
                matrix[selected, column-1] = np.frombuffer(data[24:], dtype='<f8')[indices[selected]-row+1]
            require(np.isfinite(matrix).all(), 'Nonfinite native OP4 basis values.')
            if name in values:
                require(np.allclose(values[name], matrix, rtol=1e-8, atol=1e-12), 'Normal basis changed between subcases.')
            values[name] = matrix
    return values


def align_basis(common, current, coordinate_count=44):
    require(common.shape == current.shape and np.linalg.matrix_rank(common) == coordinate_count,
            'Native modal bases do not share a complete d-set.')
    transform = np.linalg.lstsq(common, current, rcond=1e-10)[0]
    residual = float(np.linalg.norm(common@transform-current)/np.linalg.norm(current))
    # Reuse the established native OP2 physical-vector reconstruction limit.
    require(residual <= 1e-3 and np.linalg.norm(transform.T@transform-np.eye(coordinate_count)) < 1e-3,
            'Normal basis changed beyond its sign/degenerate-subspace freedom.')
    return transform, residual


def op4_matrix(path):
    from pyNastran.op4.op4 import read_op4
    item = next(iter(read_op4(str(path), precision='double').values()))
    value = item.data if hasattr(item, 'data') else item[1]
    return value.toarray() if hasattr(value, 'toarray') else np.asarray(value)


def pilot(jobs, paths, audit):
    speed = .6*SOUND_SPEED
    pk = jobs.solve(SCAN_TYPES[0], [speed], audit['k'], 1e-6, 'pilot_pk', export_gaf=True)
    pknl = jobs.solve(SCAN_TYPES[1], [speed], audit['k'], 1e-6, 'pilot_pknl', export_gaf=True)
    checks = []
    reference = read_native_job(paths['reference'], SCAN_TYPES[0],
        {1: dict(flight_point(speed, SCAN_TYPES[0]), density_kg_m3=2*8971.365/speed**2,
                 dynamic_pressure_pa=8971.365)}, audit['k'], audit['chord'], 1e-6, write_audit=False)
    reference_phi, _, _ = read_native_basis(paths['reference']/'elastic_native.op4')
    reference_transform, reference_residual = align_basis(jobs.common_basis[0], reference_phi)
    checks.append(dict(check='frozen_native_basis_alignment', residual=reference_residual, status='PASS'))
    for r in reference:
        r['coefficients'] = reference_transform@r['coefficients']
    for label, old, new in [('frozen_elastic_reference', reference, pk), ('pk_pknl_same_state', pk, pknl)]:
        assignments, confidence = match_pair(old, new)
        for i, j in assignments:
            x, y = old[i], new[j]
            error = abs(complex(x['eigenvalue_real']-y['eigenvalue_real'], x['eigenvalue_imag']-y['eigenvalue_imag']))
            print_error = math.hypot(printed_precision(x['raw_sigma'])+printed_precision(y['raw_sigma']),
                printed_precision(x['raw_omega'])+printed_precision(y['raw_omega']))
            tolerance = max(x['sigma_tolerance'], y['sigma_tolerance'], print_error)
            ok = confidence[i, j] >= .999 and error <= tolerance
            checks.append(dict(check=label, old_branch=x['branch'], new_branch=y['branch'],
                complex_mac=float(confidence[i, j]), pole_error=error, tolerance=tolerance, status='PASS' if ok else 'FAIL'))
            require(ok, f'Native pilot root comparison failed: {label}, branch {x["branch"]}.')
            if label == 'pk_pknl_same_state':
                vector_error = math.hypot(x['native_vector_sigma']-y['native_vector_sigma'],
                                          x['native_vector_omega']-y['native_vector_omega'])
                vector_tolerance = math.hypot(printed_precision(x['raw_vector_sigma'])+printed_precision(y['raw_vector_sigma']),
                    printed_precision(x['raw_vector_omega'])+printed_precision(y['raw_vector_omega']))
                checks.append(dict(check='pk_pknl_vector_eigenvalues', old_branch=x['branch'], new_branch=y['branch'],
                    pole_error=vector_error, tolerance=vector_tolerance, status='PASS' if vector_error <= vector_tolerance else 'FAIL'))
                require(vector_error <= vector_tolerance, 'Native PK/PKNL vector eigenvalues disagree beyond printing precision.')
    extended_ks = extend_k(audit['k'], audit['maximum_frequency'], audit['chord'], .4*SOUND_SPEED)
    extended = jobs.solve(SCAN_TYPES[0], [speed], extended_ks, 1e-6, 'pilot_cache_scale', export_gaf=True)
    reference_inverse = np.linalg.inv(reference_transform)
    pk_directory = Path(pk[0]['native_f06']).parent
    pk_inverse = np.linalg.inv(jobs.basis_transforms[pk_directory])
    for index in range(1, len(audit['k'])+1):
        frozen = op4_matrix(paths['reference']/f'gaf_{index:02d}.op4')
        frozen = reference_inverse.T@frozen@reference_inverse
        pk_matrix = op4_matrix(pk_directory/f'gaf_{index:02d}.op4')
        pk_matrix = pk_inverse.T@pk_matrix@pk_inverse
        for label, rows in zip(('pilot_pk_gaf', 'pilot_pknl_gaf', 'pilot_alternate_cache_scale_gaf'), (pk, pknl, extended)):
            directory = Path(rows[0]['native_f06']).parent
            inverse = np.linalg.inv(jobs.basis_transforms[directory])
            matrix = op4_matrix(directory/f'gaf_{index:02d}.op4')
            matrix = inverse.T@matrix@inverse
            error = float(np.linalg.norm(matrix-frozen)/max(np.linalg.norm(frozen), 1e-30))
            tolerance = max(1e-8, 10*reference_residual)
            checks.append(dict(check=label+'_frozen_reference', k=audit['k'][index-1], relative_error=error,
                tolerance=tolerance, status='PASS' if matrix.shape == (44, 44) and error <= tolerance else 'FAIL'))
            if label != 'pilot_pk_gaf':
                direct_error = float(np.linalg.norm(matrix-pk_matrix)/max(np.linalg.norm(pk_matrix), 1e-30))
                checks.append(dict(check=label+'_same_current_basis', k=audit['k'][index-1],
                    relative_error=direct_error, tolerance=1e-8, status='PASS' if direct_error <= 1e-8 else 'FAIL'))
            write_csv(jobs.root/'pilot_validation.csv', checks)
            require(all(r['status'] == 'PASS' for r in checks), 'Native GAF pilot comparison failed.')
    modal_dir, _ = jobs.modal()
    for rows in (pk, pknl):
        directory = Path(rows[0]['native_f06']).parent
        projector = ModalProjector(modal_dir/'main_sol103.op2').subset(50, exclude_rigid=True)
        verified = projector.attach(directory/'main_sol145.op2', [dict(r) for r in rows], f06_path=directory/'main_sol145.f06')
        checks.append(dict(check=rows[0]['scan_type']+'_physical_vectors',
            maximum_residual=max(r['modal_projection_residual'] for r in verified), status='PASS'))
    write_csv(jobs.root/'pilot_validation.csv', checks)
    write_csv(jobs.root.parent/'pilot_validation.csv', checks)
    audit['pilot_validation_file'] = str((jobs.root.parent/'pilot_validation.csv').resolve())
    return checks


def match_pair(old, new):
    require(len(old) == len(new), 'Native branch count changed across speed points.')
    mac = np.array([[complex_mac(x['coefficients'], y['coefficients']) for y in new] for x in old])
    return list(zip(*linear_sum_assignment(1-mac))), mac


def track_speeds(rows):
    tracked, ambiguities, previous = [], [], None
    for speed in sorted({r['velocity_m_s'] for r in rows}):
        group = [dict(r) for r in rows if r['velocity_m_s'] == speed and r.get('representative', True)]
        if previous is None:
            for i, r in enumerate(group, 1):
                unique = r.get('numerical_verification_identity', 'INDIVIDUAL') == 'INDIVIDUAL'
                r.update(matched_branch_id=i, branch_mac=1., match_type='INITIAL' if unique else 'INITIAL_SUBSPACE',
                         match_unique=unique)
        else:
            assignments, mac = match_pair(previous, group)
            for i, j in assignments:
                old, r = previous[i], group[j]
                confidence = float(mac[i, j])
                alternative = max(np.delete(mac[i], j), default=0.)
                unique, kind = confidence >= .8 and confidence-alternative >= .02, 'INDIVIDUAL'
                if not unique:
                    cluster = [ii for ii, x in enumerate(previous) if abs(x['frequency_hz']-old['frequency_hz'])
                               <= .001*max(1., old['frequency_hz'])]
                    peers = [jj for ii, jj in assignments if ii in cluster]
                    if len(cluster) > 1 and np.ptp([group[jj]['frequency_hz'] for jj in peers]) <= .001*max(1., r['frequency_hz']):
                        confidence = subspace_mac([previous[ii]['coefficients'] for ii in cluster],
                                                 [group[jj]['coefficients'] for jj in peers])
                        kind = 'NEAR_MULTIPLE_SUBSPACE' if confidence >= .8 else 'UNMATCHED'
                    else:
                        kind = 'UNMATCHED'
                r.update(matched_branch_id=old['matched_branch_id'], branch_mac=confidence,
                         match_type=kind if old['match_unique'] else kind+'_UNRESOLVED_LINEAGE',
                         match_unique=unique and old['match_unique'] and
                         r.get('numerical_verification_identity', 'INDIVIDUAL') == 'INDIVIDUAL')
                if kind == 'UNMATCHED':
                    ambiguities.append((old['velocity_m_s'], speed))
        tracked.extend(group)
        previous = group
    for r in rows:
        if not r.get('representative', True):
            tracked.append(dict(r, matched_branch_id='', branch_mac='', match_type='REAL_ROOT_INVENTORY', match_unique=False))
    return tracked, sorted(set(ambiguities))


def add_variations(base, check):
    result = []
    for speed in sorted({r['velocity_m_s'] for r in base}):
        old = [r for r in base if r['velocity_m_s'] == speed and r.get('representative', True)]
        new = [r for r in check if r['velocity_m_s'] == speed and r.get('representative', True)]
        assignments, mac = match_pair(old, new)
        for i, j in assignments:
            r = dict(old[i])
            peers = [j]
            if mac[i, j] < .8 or mac[i, j]-max(np.delete(mac[i], j), default=0.) < .02:
                cluster = [ii for ii, x in enumerate(old) if abs(x['frequency_hz']-r['frequency_hz'])
                           <= .001*max(1., r['frequency_hz'])]
                peers = [jj for ii, jj in assignments if ii in cluster]
                require(len(cluster) > 1 and
                        np.ptp([new[jj]['frequency_hz'] for jj in peers]) <= .001*max(1., r['frequency_hz']) and
                        subspace_mac([old[ii]['coefficients'] for ii in cluster],
                                     [new[jj]['coefficients'] for jj in peers]) >= .8,
                        'Numerical-verification modal identity is unresolved.')
                r['numerical_verification_identity'] = 'SUBSPACE_ONLY'
            if any(new[jj].get('numerical_verification_identity') == 'SUBSPACE_ONLY' for jj in peers):
                r['numerical_verification_identity'] = 'SUBSPACE_ONLY'
            r.update(sigma_variation=max(r.get('sigma_variation', 0.),
                                        max(new[jj].get('sigma_variation', 0.) for jj in peers),
                                        2*max(abs(r['eigenvalue_real']-new[jj]['eigenvalue_real']) for jj in peers)),
                     g_variation=max(r.get('g_variation', 0.),
                        max(new[jj].get('g_variation', 0.) for jj in peers),
                        2*max(abs(r['nastran_damping_g']-new[jj]['nastran_damping_g']) for jj in peers)
                        if r['root_type'] == 'oscillatory' and
                        all(new[jj]['root_type'] == 'oscillatory' for jj in peers) else 0.))
            result.append(root_tolerance(r))
    result += [r for r in base if not r.get('representative', True)]
    return result


def verify_crossing_samples(solve, rows, ks, label):
    tracked, _ = track_speeds(rows)
    candidates = crossing_brackets(tracked)
    if not candidates:
        return rows
    points = sorted({v for c in candidates for v in (c['lower']['velocity_m_s'],
        c['upper']['velocity_m_s'], (c['lower']['velocity_m_s']+c['upper']['velocity_m_s'])/2)})
    missing = sorted(set(points)-{r['velocity_m_s'] for r in rows})
    if missing:
        rows += solve(missing, ks, 1e-5, label+'_crossing_points', False)
    dense = sorted(set(ks+[(a+b)/2 for a, b in zip(ks, ks[1:])]))
    selected = [r for r in rows if r['velocity_m_s'] in points]
    fine = solve(points, dense, 1e-6, label+'_candidate_k_verification', False)
    checked = add_variations(selected, fine)
    remaining = [r for r in rows if r['velocity_m_s'] not in points]
    tracked, _ = track_speeds(remaining+checked)
    if any(c['status'] == 'UNRESOLVED_CROSSING' for c in crossing_brackets(tracked)):
        tight = solve(points, dense, 1e-7, label+'_candidate_epsilon_verification', False)
        checked = add_variations(checked, tight)
    return remaining+checked


def resolved_sign(row):
    if row['root_type'] != 'oscillatory':
        return 0
    sigma, g = row['eigenvalue_real'], row['nastran_damping_g']
    if sigma < -row['sigma_tolerance'] and g < -row['g_tolerance']:
        return -1
    if sigma > row['sigma_tolerance'] and g > row['g_tolerance']:
        return 1
    return 0


def crossing_brackets(rows):
    candidates = []
    for branch in sorted({r['matched_branch_id'] for r in rows if r['matched_branch_id'] != ''}):
        group = sorted([r for r in rows if r['matched_branch_id'] == branch], key=lambda r: r['velocity_m_s'])
        stable_index = None
        resolved_ranges = []
        for index, high in enumerate(group):
            if high['root_type'] != 'oscillatory':
                stable_index = None
            elif resolved_sign(high) == -1:
                stable_index = index
            elif resolved_sign(high) == 1 and stable_index is not None:
                low = group[stable_index]
                unique = all(r['match_unique'] for r in group[stable_index:index+1])
                speed = low['velocity_m_s']+(high['velocity_m_s']-low['velocity_m_s'])*(
                    -low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
                candidates.append(dict(lower=low, upper=high, velocity_m_s=speed,
                    matched_branch_id=branch, status='RESOLVED_BRACKET' if unique else 'UNRESOLVED_CROSSING'))
                resolved_ranges.append((stable_index, index))
                stable_index = None
        nominal_stable = None
        for index, high in enumerate(group):
            if high['root_type'] != 'oscillatory':
                nominal_stable = None
            elif high['nastran_damping_g'] < 0 and high['eigenvalue_real'] < 0:
                nominal_stable = index
            elif high['nastran_damping_g'] > 0 and high['eigenvalue_real'] > 0 and nominal_stable is not None:
                low = group[nominal_stable]
                covered = any(a <= nominal_stable and index <= b for a, b in resolved_ranges)
                unique = all(r['match_unique'] for r in group[nominal_stable:index+1])
                nominal_stable = None
                if covered:
                    continue
                speed = low['velocity_m_s']+(high['velocity_m_s']-low['velocity_m_s'])*(
                    -low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
                resolved = unique and resolved_sign(low) == -1 and resolved_sign(high) == 1
                candidates.append(dict(lower=low, upper=high, velocity_m_s=speed,
                    matched_branch_id=branch, status='RESOLVED_BRACKET' if resolved else 'UNRESOLVED_CROSSING'))
    return sorted(candidates, key=lambda c: c['velocity_m_s'])


def associate_branch(rows, anchor):
    scores = sorted([(complex_mac(anchor['coefficients'], r['coefficients']), r) for r in rows
                     if r.get('representative', True)], key=lambda x: x[0], reverse=True)
    if not scores or scores[0][0] < .8 or len(scores) > 1 and scores[0][0]-scores[1][0] < .02:
        return None
    if not anchor.get('match_unique', True) or scores[0][1].get('numerical_verification_identity') == 'SUBSPACE_ONLY':
        return None
    r = dict(scores[0][1], matched_branch_id=anchor['matched_branch_id'],
             branch_mac=scores[0][0], match_type='INDIVIDUAL', match_unique=True)
    for field in ('sigma_variation', 'g_variation'):
        r[field] = max(r.get(field, 0.), anchor.get(field, 0.))
    return root_tolerance(r)


def refine_crossing(solve, candidate, ks, epsilon, history, stage):
    low, high = dict(candidate['lower']), dict(candidate['upper'])
    for field in ('sigma_variation', 'g_variation'):
        bound = max(low.get(field, 0.), high.get(field, 0.))
        low[field] = high[field] = bound
    low, high = root_tolerance(low), root_tolerance(high)
    if resolved_sign(low) != -1 or resolved_sign(high) != 1:
        return None
    for iteration in range(21):
        vl, vh = low['velocity_m_s'], high['velocity_m_s']
        vf = vl+(vh-vl)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        history.append(dict(stage=stage, iteration=iteration, v_lower=vl, v_upper=vh,
            v_estimate=vf, width=vh-vl, lower_sigma=low['eigenvalue_real'], upper_sigma=high['eigenvalue_real'],
            lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'], epsilon=epsilon))
        if vh-vl <= .001*vf:
            final = associate_branch(solve([vf], ks, epsilon, stage+'_critical', True), low)
            if final is None or final['root_type'] != 'oscillatory':
                return None
            slope = (high['nastran_damping_g']-low['nastran_damping_g'])/(vh-vl)
            if abs(final['nastran_damping_g']) > final['g_tolerance']+abs(slope)*(vh-vl)/2:
                return None
            return dict(candidate, lower=low, upper=high, root=final, velocity_m_s=vf,
                        frequency_hz=final['frequency_hz'], status='REFINED_ELASTIC_CROSSING')
        if iteration == 20:
            break
        speeds = [(vl+vh)/2]
        mid = associate_branch(solve(speeds, ks, epsilon, stage+f'_{iteration:02d}', False), low)
        if mid is None:
            return None
        if resolved_sign(mid) == -1:
            low = mid
        elif resolved_sign(mid) == 1:
            high = mid
        else:
            quarter = [(3*vl+vh)/4, (vl+3*vh)/4]
            tested = solve(quarter, ks, epsilon, stage+f'_{iteration:02d}_neutral', False)
            changed = False
            for v in quarter:
                r = associate_branch([r for r in tested if r['velocity_m_s'] == v], low)
                if r is None:
                    return None
                if resolved_sign(r) == -1:
                    low, changed = r, True
                elif resolved_sign(r) == 1:
                    high, changed = r, True
            if not changed:
                return None
    return None


def scan_variant(jobs, audit, variant, gj_ratio=1.):
    modal_dir, modes = jobs.modal()
    maximum = max(r['frequency_hz'] for r in modes.values())
    ks = extend_k(audit['k'], maximum, jobs.chord, min(INITIAL_MACHS)*SOUND_SPEED)
    all_rows, summaries, criticals = [], [], []
    native_start = 0
    for scan_type in SCAN_TYPES:
        rows = jobs.solve(scan_type, [m*SOUND_SPEED for m in INITIAL_MACHS], ks, label=scan_type+'_initial')
        rows += jobs.solve(scan_type, [m*SOUND_SPEED for m in (.85, .9)], ks, label=scan_type+'_extension')
        for lower in (.3, .2, .1):
            minimum = min(r['velocity_m_s'] for r in rows)
            if not any(resolved_sign(r) == 1 for r in rows if r['velocity_m_s'] == minimum):
                break
            low_ks = extend_k(ks, maximum, jobs.chord, lower*SOUND_SPEED)
            # All points use the same aerodynamic table after a coverage extension.
            ks = low_ks
            rows = jobs.solve(scan_type, sorted({r['velocity_m_s'] for r in rows}|{lower*SOUND_SPEED}), ks,
                              label=scan_type+'_lower')
        tracked, ambiguities = track_speeds(rows)
        neutral_intervals = []
        speeds = sorted({r['velocity_m_s'] for r in rows})
        for a, b in zip(speeds, speeds[1:]):
            if any(r['stability_status'] == 'NEAR_NEUTRAL' for r in rows if r['velocity_m_s'] in (a, b)):
                neutral_intervals.append((a+b)/2)
        extras = sorted(set(neutral_intervals+[(a+b)/2 for a, b in ambiguities]))
        extras = sorted(set(extras+[(a+b)/2 for a, b in zip(speeds, speeds[1:])
            if any(not r['match_unique'] for r in tracked if r['velocity_m_s'] == b)]))
        if extras:
            rows += jobs.solve(scan_type, extras, ks, label=scan_type+'_guard_points')
        for iteration in range(6):
            tracked, ambiguities = track_speeds(rows)
            if not ambiguities:
                break
            rows += jobs.solve(scan_type, [(a+b)/2 for a, b in ambiguities], ks,
                               label=scan_type+f'_matching_{iteration}')
        require(not ambiguities, 'Physical branches remain unmatched after speed-point refinement.')
        tightened = jobs.solve(scan_type, sorted({r['velocity_m_s'] for r in rows}), ks, 1e-6,
                               label=scan_type+'_epsilon_verification')
        rows = add_variations(rows, tightened)
        def solve(speeds, table, epsilon, label, physical):
            new = jobs.solve(scan_type, speeds, table, epsilon, label, physical_vectors=physical)
            return new
        rows = verify_crossing_samples(solve, rows, ks, scan_type)
        tracked, ambiguities = track_speeds(rows)
        candidates = crossing_brackets(tracked)
        history, verified = [], []
        for candidate in candidates:
            if candidate['status'] != 'RESOLVED_BRACKET':
                continue
            first = refine_crossing(solve, candidate, ks, 1e-5, history, scan_type+'_refine')
            if first is None:
                continue
            dense = sorted(set(ks+[(a+b)/2 for a, b in zip(ks, ks[1:])]))
            ends = [candidate['lower']['velocity_m_s'], candidate['upper']['velocity_m_s']]
            endpoint_rows = [r for r in rows if r['velocity_m_s'] in ends]
            second = None
            for epsilon, stage in ((1e-6, '_dense'), (1e-7, '_tight')):
                fine = solve(ends, dense, epsilon, scan_type+stage+'_k_check', False)
                fine = add_variations(fine, endpoint_rows)
                fine_low = associate_branch([r for r in fine if r['velocity_m_s'] == ends[0]], candidate['lower'])
                fine_high = associate_branch([r for r in fine if r['velocity_m_s'] == ends[1]], candidate['upper'])
                if fine_low is None or fine_high is None:
                    continue
                fine_candidate = dict(candidate, lower=fine_low, upper=fine_high)
                second = refine_crossing(solve, fine_candidate, dense, epsilon, history, scan_type+stage+'_refine')
                if second is not None:
                    dv = abs(second['velocity_m_s']/first['velocity_m_s']-1)
                    df = abs(second['frequency_hz']/first['frequency_hz']-1)
                    if dv <= .005 and df <= .01:
                        break
                    second = None
            if second is None:
                continue
            if dv <= .005 and df <= .01:
                directory = Path(second['root']['native_f06']).parent
                native_rows = read_native_job(directory, scan_type,
                    {1: flight_point(second['velocity_m_s'], scan_type)}, written_k_values(dense), jobs.chord,
                    second['root']['pk_epsilon'], write_audit=False)
                projector = ModalProjector(modal_dir/'main_sol103.op2').subset(50, exclude_rigid=True)
                physical = projector.attach(directory/'main_sol145.op2', native_rows,
                                             f06_path=directory/'main_sol145.f06')
                write_csv(directory/'critical_physical_vector_validation.csv', [dict(
                    native_branch=r['branch'], projection_residual=r['modal_projection_residual'], status='PASS') for r in physical])
                root = dict(second['root'], variant=variant, gj_ratio=gj_ratio,
                    v_lower=second['lower']['velocity_m_s'], v_upper=second['upper']['velocity_m_s'],
                    velocity_verification_change=dv, frequency_verification_change=df,
                    status='VERIFIED_ELASTIC_FLUTTER')
                verified.append(root)
                criticals.append(root)
        write_csv(jobs.root/(scan_type+'_refinement_history.csv'), history,
            ['stage', 'iteration', 'v_lower', 'v_upper', 'v_estimate', 'width',
             'lower_sigma', 'upper_sigma', 'lower_g', 'upper_g', 'epsilon'])
        status = ('VERIFIED_ELASTIC_FLUTTER' if verified else 'UNRESOLVED_CROSSING'
                  if candidates else 'NO_FLUTTER_CROSSING_DETECTED')
        minimum, maximum_speed = min(speeds), max(speeds)
        at_lower = any(resolved_sign(r) == 1 for r in rows if r['velocity_m_s'] == minimum)
        best = min(verified, key=lambda r: r['velocity_m_s']) if verified else {}
        summaries.append(dict(variant=variant, purpose='BASELINE' if variant == 'baseline' else 'SENSITIVITY_VERIFICATION',
            scan_type=scan_type, gj_ratio=gj_ratio, status=status, validation_status='PASS' if status != 'UNRESOLVED_CROSSING' else 'UNRESOLVED',
            BASELINE_FLUTTER_FOUND=bool(verified) if variant == 'baseline' else '',
            SENSITIVITY_FLUTTER_FOUND=bool(verified) if variant != 'baseline' else '',
            minimum_velocity_m_s=minimum, maximum_velocity_m_s=maximum_speed,
            minimum_path_mach=minimum/SOUND_SPEED, maximum_path_mach=maximum_speed/SOUND_SPEED,
            lower_bound_status='UNSTABLE_AT_SEARCH_LOWER_BOUND' if at_lower else 'NO_RESOLVED_OSCILLATORY_GROWTH',
            velocity_m_s=best.get('velocity_m_s', ''), dynamic_pressure_pa=best.get('dynamic_pressure_pa', ''),
            frequency_hz=best.get('frequency_hz', ''), matched_branch_id=best.get('matched_branch_id', ''),
            current_native_branch=best.get('current_native_branch', ''), dominant_mode=best.get('dominant_mode', ''),
            v_lower=best.get('v_lower', ''), v_upper=best.get('v_upper', ''), normal_mode_count=50,
            elastic_mode_count=44, modal_op2=str((modal_dir/'main_sol103.op2').resolve()),
            neutral_root_records=sum(r['stability_status'] == 'NEAR_NEUTRAL' for r in tracked)))
        summaries[-1].update(candidate_crossing_count=len(candidates),
            unresolved_crossing_count=len(candidates)-len(verified),
            maximum_elastic_growth_rate=max(r['eigenvalue_real'] for r in tracked),
            positive_real_root_records=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > 0 for r in tracked))
        native = getattr(jobs, 'native_records', [])
        all_rows += [dict(r, variant=variant, gj_ratio=gj_ratio, record_role='NATIVE_SOLVER_RESULT')
                     for r in native[native_start:]]
        native_start = len(native)
        all_rows += [dict(r, variant=variant, gj_ratio=gj_ratio, record_role='TRACKED_CURVE') for r in tracked]
        write_outputs(jobs.root.parent, all_rows, summaries, criticals, audit)
    return all_rows, summaries, criticals


def plain_rows(rows):
    return [dict({k: v for k, v in r.items() if k not in ('coefficients', 'modal_modes')},
                 root_class='ELASTIC_OSCILLATORY' if r['root_type'] == 'oscillatory' else 'ELASTIC_REAL_ROOT') for r in rows]


def plot_curves(target, rows, criticals):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
    curve = [r for r in rows if r.get('record_role') == 'TRACKED_CURVE' and r.get('representative', True)]
    colors = ['#436986', '#8b728e', '#6e8b77', '#b69766', '#9b6a67']
    for value, name, ylabel in [('nastran_damping_g', 'flutter_vg', 'Native PK damping g'),
                              ('frequency_hz', 'flutter_vf', 'Frequency (Hz)')]:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), constrained_layout=True)
        for ax, scan in zip(axes, SCAN_TYPES):
            variants = sorted({r['variant'] for r in curve if r['scan_type'] == scan}, key=lambda v: (v != 'baseline', v))
            if 'baseline' in variants and 'gj_1.0' in variants:
                variants.remove('gj_1.0')
            for vi, variant in enumerate(variants):
                selected = [r for r in curve if r['scan_type'] == scan and r['variant'] == variant]
                branches = sorted({r['matched_branch_id'] for r in selected})
                oscillatory = [r for r in selected if r['root_type'] == 'oscillatory']
                weak = min(oscillatory, key=lambda r: abs(r['nastran_damping_g']))['matched_branch_id'] if oscillatory else None
                for branch in branches:
                    points = sorted([r for r in selected if r['matched_branch_id'] == branch], key=lambda r: r['velocity_m_s'])
                    ax.plot([r['velocity_m_s'] for r in points],
                        [r[value] if r['root_type'] == 'oscillatory' else np.nan for r in points],
                        color=colors[vi % len(colors)], alpha=.9 if branch == weak else .25,
                        lw=1.4 if branch == weak else .65,
                        label=(('Baseline' if variant == 'baseline' else
                                'GJ 1.0 (baseline)' if variant == 'gj_1.0' else variant)+
                               f': weak branch {weak}') if branch == weak else None)
                if selected and value == 'nastran_damping_g':
                    neutral = [r for r in oscillatory if r['matched_branch_id'] == weak and r['stability_status'] == 'NEAR_NEUTRAL']
                    ax.scatter([r['velocity_m_s'] for r in neutral], [r[value] for r in neutral], s=15,
                               facecolors='none', edgecolors=colors[vi % len(colors)], linewidths=.6)
                for candidate in crossing_brackets(selected):
                    if not any(r['variant'] == variant and r['scan_type'] == scan and
                        r['matched_branch_id'] == candidate['matched_branch_id'] and
                        candidate['lower']['velocity_m_s'] <= r['velocity_m_s'] <= candidate['upper']['velocity_m_s']
                        for r in criticals):
                        ax.axvspan(candidate['lower']['velocity_m_s'], candidate['upper']['velocity_m_s'],
                                   color='#c89a56', alpha=.10, zorder=0)
            for r in criticals:
                if r['scan_type'] == scan:
                    ax.scatter([r['velocity_m_s']], [r[value]], c='#a94646', marker='*', s=90, zorder=5)
                    ax.annotate(f'Vf={r["velocity_m_s"]:.3f}\nbranch {r["matched_branch_id"]}',
                        (r['velocity_m_s'], r[value]), xytext=(8, 12), textcoords='offset points', fontsize=8)
            if value == 'nastran_damping_g':
                ax.axhline(0, color='#404040', lw=.7)
                ax.set_yscale('symlog', linthresh=1e-5)
            ax.set_title('Fixed aerodynamic Mach 0.6 / PK' if scan == SCAN_TYPES[0] else 'Matched atmosphere / PKNL')
            ax.set_xlabel('Velocity (m/s)'); ax.set_ylabel(ylabel)
            ax.grid(True, color='#dddddd', lw=.4, alpha=.6)
            if variants:
                ax.legend(fontsize=8, loc='best')
            else:
                ax.text(.5, .5, 'No accepted native results', transform=ax.transAxes, ha='center')
        damping = [r['nastran_damping_g'] for r in curve if r['root_type'] == 'oscillatory']
        if value == 'nastran_damping_g' and damping:
            for ax in axes:
                ax.set_ylim(min(-5e-6, 1.2*min(damping)), max(5e-6, 1.2*max(damping)))
        fig.suptitle('44 elastic coordinates; native SOL145'+
            (' | open circles: near neutral; shading: unresolved' if value == 'nastran_damping_g' else ' | shading: unresolved'), fontsize=11)
        fig.savefig(plot_path(target/(name+'.png')), dpi=300)
        plt.close(fig)


def write_outputs(target, rows, summaries, criticals, audit, failure=''):
    target.mkdir(parents=True, exist_ok=True)
    plain = plain_rows(rows)
    fields = list(dict.fromkeys(k for r in plain for k in r)) or ['variant', 'scan_type', 'velocity_m_s', 'status']
    write_csv(target/'flutter_root_trajectory.csv', plain, fields)
    curve = [r for r in plain if r.get('record_role') == 'TRACKED_CURVE' and r['root_type'] == 'oscillatory']
    common = ['variant', 'scan_type', 'gj_ratio', 'velocity_m_s', 'mach', 'dynamic_pressure_pa',
              'matched_branch_id', 'current_native_branch', 'dominant_mode', 'match_type', 'match_unique',
              'branch_mac', 'stability_status', 'sigma_tolerance', 'g_tolerance', 'native_f06']
    for name, values in [('flutter_vg_curve', ['nastran_damping_g', 'raw_g', 'eigenvalue_real', 'eigenvalue_imag', 'zeta']),
                         ('flutter_vf_curve', ['frequency_hz', 'raw_frequency', 'reduced_frequency', 'raw_k'])]:
        columns = common+values
        write_csv(target/(name+'.csv'), [{k: r.get(k) for k in columns} for r in curve], columns)
    flags = ('BASELINE_FLUTTER_FOUND', 'SENSITIVITY_FLUTTER_FOUND')
    rendered_summary = [{k: str(v).upper() if k in flags and isinstance(v, bool) else v
                         for k, v in r.items()} for r in summaries]
    write_csv(target/'flutter_speed_summary.csv', rendered_summary,
              list(dict.fromkeys(k for r in summaries for k in r)) or ['variant', 'scan_type', 'status', 'validation_status'])
    records = []
    for r in criticals:
        for mode, coeff in zip(r['modal_modes'], r['coefficients']):
            item = {k: r.get(k) for k in CRITICAL_FIELDS}
            item.update(sol103_mode=mode, coefficient_real=coeff.real, coefficient_imag=coeff.imag,
                        participation_fraction=abs(coeff)**2)
            records.append(item)
    write_csv(target/'flutter_critical_mode.csv', records, CRITICAL_FIELDS)
    plot_curves(target, rows, criticals)
    def serialize(items):
        result = [dict(r, coefficients_real=r['coefficients'].real.tolist(), coefficients_imag=r['coefficients'].imag.tolist())
                  for r in items]
        for r in result:
            del r['coefficients']
        return result
    write_result_text(target/'search_results.json', json.dumps(dict(rows=serialize(rows), summaries=summaries,
        criticals=serialize(criticals)), indent=2), encoding='utf-8')
    lines = ['# SOL145 颤振速度搜索与验证', '',
        '本报告依据实际 MSC Nastran 原生输出。基准为 79 t、1824 个气动 box，求解仅保留 44 阶弹性坐标；'
        '六阶刚体模态在正常模态提取中识别后排除。结论属于弹性子系统，不等同于完整自由飞行模型的渐近稳定性。', '',
        '旧的动压扫描固定 Ma=0.6、V=184.8393 m/s，通过密度比改变动压。本轮固定参考密度 '
        '0.52517 kg/m³、声速 308.0655 m/s，独立执行固定气动 Ma=0.6 的 PK 参数扫描与 Ma=V/a 的 PKNL 匹配扫描。'
        '首页飞行路径判断采用 PKNL；两种扫描的临界结果不混用。Ma 接近 0.9 的结果仍受线性 DLM 的适用性限制。', '',
        '## 判据与验证', '',
        '- 原生 g<0 为衰减，g>0 为增长；同时核对 g=2σ/|ω|、f=|ω|/(2π) 和 k=|ω|c/(2V)。'
        '非振荡实根不计算阻尼比，也不计为弹性颤振。',
        '- 跨速度以共同 MASS 归一化基底的复模态系数匹配。个体 MAC≥0.8；近重子空间身份不能替代唯一个体身份。',
        '- 基底对齐沿用现有原生振型重构残差限 10⁻³，同时核对 MHH 与单位阵偏差<10⁻⁵、'
        '基底转换正交误差<10⁻³，以及 KHH 与 F06 正常模态频率的相对差<10⁻⁶。',
        '- 主判定容差至少为 max(末位打印半单位, 10⁻⁹, 10⁻⁶|λ|)，并纳入两倍 EPS/k 验证变化。'
        '它属于评价容差，尚非已标定的求解误差界；NEAR_NEUTRAL 不构成可信过零。',
        '- 可信过零必须有可靠稳定与不稳定端点，速度括区≤0.1%Vf；加密 k 和收紧 EPS 后 Vf 变化≤0.5%、频率变化≤1%。'
        '临界点阻尼及复特征值保留原生实际值，qf=0.5ρVf²。',
        '- 原生低 k 缓存键经过唯一性及整数范围核对；逐点核对实际 AIC/GAF 重算记录，禁止气动力表范围外发布临界结论。', '',
        '## 分构型及扫描结果', '',
        '| 构型 | 扫描 | 实际 GJ 比 | 状态 | 已查 V 范围 (m/s) | Vf (m/s) | qf (Pa) | ff (Hz) |',
        '|---|---|---:|---|---|---:|---:|---:|']
    primary = next((r for r in summaries if r['variant'] in ('baseline', 'gj_1.0') and
                    r['scan_type'] == SCAN_TYPES[1]), None)
    if primary:
        primary_flag = 'BASELINE_FLUTTER_FOUND' if primary['variant'] == 'baseline' else 'SENSITIVITY_FLUTTER_FOUND'
        decision = (str(primary.get(primary_flag, 'NOT_RUN')).upper()
                    if primary.get('validation_status') == 'PASS' else 'NOT_ACCEPTED')
        lines[2:2] = [f'**匹配飞行路径（PKNL）：BASELINE_FLUTTER_FOUND = {decision}；'
                      f'验收状态 {primary.get("validation_status", "NOT_RUN")}。**', '']
    def report_number(value):
        return f'{value:.9g}' if isinstance(value, (int, float)) else str(value)
    for r in summaries:
        lines.append('| '+' | '.join(report_number(r.get(k, '')) for k in ['variant', 'scan_type', 'gj_ratio', 'status'])+
            f' | {report_number(r.get("minimum_velocity_m_s", ""))}–{report_number(r.get("maximum_velocity_m_s", ""))} | '+
            ' | '.join(report_number(r.get(k, '')) for k in ['velocity_m_s', 'dynamic_pressure_pa', 'frequency_hz'])+' |')
    lines += ['', '无可信过零时临界字段留空，flutter_critical_mode.csv 仅保留表头。'
              'NO_FLUTTER_CROSSING_DETECTED 表示已查轨迹内没有有效过零，不证明速度连续区间或其它模态截断下稳定。', '']
    for r in rendered_summary:
        relevant_flags = '; '.join(f'{flag} = {r[flag]}' for flag in flags if r.get(flag, '') != '')
        lines.append(f'- {r["variant"]} / {r["scan_type"]}: {relevant_flags}; '
                     f'validation={r.get("validation_status", "")}; lower_bound={r.get("lower_bound_status", "NOT_RUN")}.')
    tracked_rows = [r for r in rows if r.get('record_role') == 'TRACKED_CURVE' and r.get('representative', True)]
    if tracked_rows:
        lines += ['', '### 原生轨迹与近中性根', '',
            '| 构型 / 扫描 | 速度点数 | 最低个体 MAC | 弱阻尼根 V (m/s) | 分支 / 原生编号 | f (Hz) | g | σ (s⁻¹) | 主状态 |',
            '|---|---:|---:|---:|---|---:|---:|---:|---|']
        for variant, scan in sorted({(r['variant'], r['scan_type']) for r in tracked_rows}):
            group = [r for r in tracked_rows if r['variant'] == variant and r['scan_type'] == scan]
            oscillatory = [r for r in group if r['root_type'] == 'oscillatory']
            if not oscillatory:
                continue
            weak = min(oscillatory, key=lambda r: abs(r['nastran_damping_g']))
            confidence = [r['branch_mac'] for r in group if r.get('match_unique')]
            lines.append(f'| {variant} / {scan} | {len({r["velocity_m_s"] for r in group})} | '
                f'{min(confidence, default=float("nan")):.6g} | {weak["velocity_m_s"]:.6f} | '
                f'{weak["matched_branch_id"]} / {weak["current_native_branch"]} | {weak["frequency_hz"]:.7g} | '
                f'{weak["nastran_damping_g"]:.9g} | {weak["eigenvalue_real"]:.9g} | {weak["stability_status"]} |')
        lines += ['', '空心标记表示弱阻尼分支的 NEAR_NEUTRAL 样本；橙色区间表示未通过临界验证的候选。'
            '完整数值、原始打印字符串、EPS/k 变化范围、模态基底出处和原生文件路径保存在根轨迹 CSV。']
        lines += ['', '### 数值复核与约化频率覆盖', '',
            '| 构型 / 扫描 | 代表根记录数 | 主判据 STABLE / NEAR_NEUTRAL / UNSTABLE | 最大 σ 扰动范围 (s⁻¹) | 最大 g 扰动范围 | 原生根 k 范围 |',
            '|---|---:|---|---:|---:|---|']
        for variant, scan in sorted({(r['variant'], r['scan_type']) for r in tracked_rows}):
            group = [r for r in tracked_rows if r['variant'] == variant and r['scan_type'] == scan]
            statuses = ' / '.join(str(sum(r['stability_status'] == state for r in group))
                                  for state in ('STABLE', 'NEAR_NEUTRAL', 'UNSTABLE'))
            ks = [r['reduced_frequency'] for r in group if r['root_type'] == 'oscillatory']
            k_range = f'{min(ks):.7g}–{max(ks):.7g}' if ks else 'NOT_PRESENT'
            lines.append(f'| {variant} / {scan} | {len(group)} | {statuses} | '
                f'{max(r.get("sigma_variation", 0.) for r in group):.9g} | '
                f'{max(r.get("g_variation", 0.) for r in group):.9g} | '
                f'{k_range} |')
        lines += ['', '扰动范围列为已纳入判据的两倍 EPS/k 原生差值；各实际算例的气动力表范围与逐根覆盖验收见 '
            'jobs/*/k_coverage.csv。基准全范围按 EPS=10⁻⁵、10⁻⁶复核；只有候选区间才触发加密 k 表与必要的 EPS=10⁻⁷复核。']
    pilot_path = audit.get('pilot_validation_file')
    if pilot_path and result_exists(Path(pilot_path)):
        checks = csv_rows(pilot_path)
        lines += ['', '### Ma=0.6 原生对照', '',
            '| 核对项 | 记录数 | 最大误差或残差 | 最低 MAC | 验收 |',
            '|---|---:|---:|---:|---|']
        for check in sorted({r['check'] for r in checks}):
            selected = [r for r in checks if r['check'] == check]
            errors = [float(r[k]) for r in selected for k in
                      ('relative_error', 'pole_error', 'residual', 'maximum_residual') if r.get(k)]
            confidence = [float(r['complex_mac']) for r in selected if r.get('complex_mac')]
            mac_text = f'{min(confidence):.9g}' if confidence else ''
            status = 'PASS' if all(r['status'] == 'PASS' for r in selected) else 'FAIL'
            lines.append(f'| {check} | {len(selected)} | {max(errors, default=0.):.9g} | '
                         f'{mac_text} | {status} |')
        lines += ['', '同一本轮基底下的 PK/PKNL 及两种缓存键尺度气动力比较采用相对差 10⁻⁸ 限值。'
            '与历史冻结气动力比较另计正常模态基底的数值重构差异，限值为 max(10⁻⁸, 10×基底重构残差)。'
            '这两个核对口径分别保存，均属于比较容差，不能称为已标定的气动力求解误差界。']
    lines += ['', '## 整翼盒刚度校准', '',
        '敏感性仅在 PKNL 基准搜索完成、验收通过且未发现可信过零后触发。目标 GJ 比为 1、0.7、0.5、0.3、0.2；'
        '采用独立 SOL101 扭转柔度校准，GJ 误差≤1%，弯曲柔度变化≤2%。保持质量、几何、厚度、梁面积/弯曲惯性、'
        '气动网格和 SPLINE 不变。无法满足校准约束的构型不进入 SOL145，也不冒充达到目标。', '',
        '校准数据见 sensitivity_calibration.csv（执行敏感性时生成）；求解证据及逐点覆盖检查保存在独立 jobs 目录。', '',
        '合格构型的 physical_modal_comparison.csv 在共同 GRID 上核对正常模态、实际频率及左右翼相对弯曲/扭转形态。'
        '扭转形态量为截面半径乘相对轴向转角，弯曲形态量为移除翼根刚体运动后的相对翼尖位移；'
        '两者用于检查振型变化，不是模态能量或未经验证的模态类型标签。', '',
        'GJ 定义为沿翼根—翼尖骨架基准轴的单位扭矩下 T·L/|Δθ_axis|，用截面四点位移最小二乘拟合转角。'
        '弯曲复核在垂直于该轴的方向施加单位力，移除翼根刚体平移和转动后测量相对柔度。'
        '测量采用冻结承载骨架的首末有效截面（|y|≈2.036266～7.425 m）；实际三维长度、轴向及节点见 '
        'calibration_sections.csv。它是该明确区段的等效 GJ，不能以材料剪切模量比例代替。', '',
        '修改主翼/变形翼纵向蒙皮、腹板的面内 G12 与翼盒纵梁 J。材料轴 1 为翼盒基准轴在单元平面内的投影；'
        '壳 MID2/MID3、横向封口、肋、机身、尾翼、操纵面及根部贯通连接保持原值。共享属性复制到目标单元。'
        '各构型的 modified_elements.csv 与 excluded_transverse_shells.csv 给出实际范围与方向。', '',
        '先校准统一的蒙皮/纵向腹板 G12 与纵梁 J 比例；若不满足弯曲约束，在剩余 20 轮总预算内改用'
        '蒙皮 G12 与纵梁 J 路径并保留腹板剪切刚度。GJ_TARGET_UNREACHABLE 限于这些已实际检验的路径与约束，'
        '不构成对所有材料参数组合的不可达证明。', '',
        '## 数据来源', '', f'- 参考质量：{audit.get("mass_kg", "未验收")} kg；气动 box：{audit.get("boxes", "未验收")}。',
        '- frozen_inputs_before.csv / frozen_inputs_after.csv 保存本次读取的冻结文件哈希；pilot_validation.csv 保存原生 PK/PKNL 对照。',
        '- 每次求解核对 F06/F04/log 正常结束及消息状态，并实际读取 OP2；native_mass_audit.csv 核对原生三轴质量为 79 t。',
        '- 本轮不执行 RFA、Minimum-State、LQR 或 DOE；仅使用原生结构、原生气动力数据及其既有验证记录。',
        '- 原生 PKNL 九列汇总表的打印精度低于 PK 七列表；按各字段实际字符串传播舍入范围。'
        '振型段的较高精度特征值另列为 native_vector_sigma/omega，并在 Ma=0.6 对照中单独核对。'
        'native_basis.op4 保存原生 MHH/KHH/PHDH，basis_alignment.csv 记录共同 MASS 基底对齐。',
        '- flutter_root_trajectory.csv 包含 NATIVE_SOLVER_RESULT（所有试算、加密与数值复核原生根）及'
        ' TRACKED_CURVE（汇总曲线代表根）；原生记录对应本次验收管线使用的算例，'
        '早期输入或读取问题试算另存于 jobs，未并入曲线判断。不同记录角色不累计为模型根重数。',
        '- PKNL 配对定义依据 [MSC Nastran Aeroelastic Analysis User Guide]'
        '(https://help-be.hexagonmi.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)。']
    calibration_path = audit.get('sensitivity_calibration_file')
    if calibration_path and result_exists(Path(calibration_path)):
        lines += ['', '### 本轮 GJ 校准结果', '',
            f'原生校准汇总：[sensitivity_calibration.csv]({Path(calibration_path).as_posix()})。', '',
            '| 目标 GJ 比 | 左翼实际比 | 右翼实际比 | 最大目标误差 (%) | 弯曲柔度最大变化 (%) | 轮数 | 状态 / 原因 |',
            '|---:|---:|---:|---:|---:|---:|---|']
        for r in csv_rows(calibration_path):
            numbers = [f'{float(r[k]):.7g}' for k in ('target_gj_ratio', 'left_gj_ratio', 'right_gj_ratio')]
            percentages = [f'{100*float(r[k]):.6g}' for k in ('maximum_target_error', 'maximum_bending_change')]
            reason = r['status']+(' / '+r['reason'] if r.get('reason') else '')
            lines.append('| '+' | '.join(numbers+percentages+[r.get('iterations', ''), reason])+' |')
    if failure:
        lines += ['', '## 验收失败', '', failure, '', '当前执行未通过，未完成的扫描不作未发现颤振结论。']
    write_result_text(target/'flutter_speed_validation_report.md', '\n'.join(lines)+'\n', encoding='utf-8')
    names = ['flutter_vg_curve.csv', 'flutter_vf_curve.csv', 'flutter_root_trajectory.csv',
        'flutter_speed_summary.csv', 'flutter_vg.png', 'flutter_vf.png', 'flutter_critical_mode.csv',
        'flutter_speed_validation_report.md', 'search_results.json']
    write_csv(target/'deliverable_evidence.csv', [dict(file=str((target/name).resolve()), sha256=file_hash(target/name))
        for name in names if result_exists(target/name)])


def frozen_after(target, audit):
    checked = [dict(r, sha256_after=file_hash(Path(r['file']))) for r in audit['inputs']]
    for r in checked:
        r['status'] = 'PASS' if r['sha256'] == r['sha256_after'] else 'FAIL'
    write_csv(target/'frozen_inputs_after.csv', checked)
    require(all(r['status'] == 'PASS' for r in checked), 'Protected native source changed during the search.')


@output_entry
def run_speed_search(config, *, run_requested=False):
    paths = speed_paths(config)
    target = paths['output']
    target.mkdir(parents=True, exist_ok=True)
    rows, summaries, criticals, audit = [], [], [], {}
    try:
        audit = source_audit(config, paths)
        existing_results = (result_exists(target/'search_results.json') and
                            result_exists(target/'flutter_speed_summary.csv'))
        write_csv(target/'frozen_inputs_before.csv', audit['inputs'])
        write_result_text(target/'source_audit.json', json.dumps(audit, indent=2), encoding='utf-8')
        if not run_requested and existing_results:
            # Read existing scientific outputs; the source's native physical checks ran above.
            saved = json.loads(read_result_text(target/'search_results.json', encoding='utf-8'))
            require(all(math.isfinite(float(r[key])) for r in saved.get('rows', [])
                        for key in ('eigenvalue_real', 'eigenvalue_imag', 'velocity_m_s')),
                    'Existing flutter root data is nonfinite.')
            return dict(status='READ_EXISTING_RESULTS', report=str(target/'flutter_speed_validation_report.md'),
                        summary=str(target/'flutter_speed_summary.csv'))
        if config.analysis_solution == 'sol145_flutter_sensitivity':
            from Nastran.flutter_gj import run_sensitivity
            rows, summaries, criticals = run_sensitivity(config, paths, audit, run_requested)
        else:
            jobs = NativeJobs(config, paths['source'], target/'baseline', audit['chord'])
            if not run_requested:
                jobs.modal(False)
                ks = extend_k(audit['k'], audit['maximum_frequency'], audit['chord'], .4*SOUND_SPEED)
                for scan_type in SCAN_TYPES:
                    directory, reuse, state = jobs.directory(dict(solution=145, scan_type=scan_type,
                        speeds=[m*SOUND_SPEED for m in INITIAL_MACHS], k=ks, epsilon=1e-5,
                        export_gaf=False, physical_vectors=False), scan_type+'_initial')
                    if not reuse:
                        write_speed_deck(directory, scan_type, [m*SOUND_SPEED for m in INITIAL_MACHS], ks, 1e-5)
                summaries = [dict(variant='baseline', scan_type=s, status='PREPARED_NOT_RUN', validation_status='NOT_RUN') for s in SCAN_TYPES]
            else:
                jobs.modal()
                pilot(jobs, paths, audit)
                rows, summaries, criticals = scan_variant(jobs, audit, 'baseline')
                write_outputs(target, rows, summaries, criticals, audit)
                matched = next(r for r in summaries if r['scan_type'] == SCAN_TYPES[1])
                if matched['validation_status'] == 'PASS' and not matched['BASELINE_FLUTTER_FOUND']:
                    from Nastran.flutter_gj import run_sensitivity
                    extra, sensitivity, modes = run_sensitivity(config, paths, audit, True)
                    rows += extra; summaries += sensitivity; criticals += modes
                else:
                    summaries.extend(dict(variant='sensitivity', scan_type=scan,
                        status='NOT_RUN', validation_status='NOT_RUN', SENSITIVITY_FLUTTER_FOUND='NOT_RUN')
                        for scan in SCAN_TYPES)
        write_outputs(target, rows, summaries, criticals, audit)
        write_csv(target/'frozen_inputs_before.csv', audit['inputs'])
        frozen_after(target, audit)
    except Exception as exc:
        checkpoint = target/'search_results.json'
        if not rows and result_exists(checkpoint):
            saved = json.loads(read_result_text(checkpoint, encoding='utf-8'))
            summaries = [dict(r, validation_status='HISTORICAL_NOT_REVALIDATED')
                         for r in saved['summaries'] if r.get('validation_status') != 'FAIL']
            for name, destination in [('rows', rows), ('criticals', criticals)]:
                for r in saved.get(name, []):
                    r['coefficients'] = np.asarray(r.pop('coefficients_real'))+1j*np.asarray(r.pop('coefficients_imag'))
                    destination.append(r)
        summaries.append(dict(variant='execution', scan_type='', status='VALIDATION_FAILED',
                              validation_status='FAIL', reason=str(exc)))
        write_outputs(target, rows, summaries, criticals, audit, failure=str(exc))
        if audit.get('inputs'):
            frozen_after(target, audit)
        raise
    return dict(status='COMPLETE' if run_requested else 'PREPARED_NOT_RUN',
                report=str(target/'flutter_speed_validation_report.md'), summary=str(target/'flutter_speed_summary.csv'))
