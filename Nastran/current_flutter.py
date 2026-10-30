"""Fixed-Mach SOL145 search on the adopted, unchanged material structure."""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.ase_validation import printed_precision, solver_messages
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.flutter_diagnostics import complex_mac, write_csv
from Nastran.flutter_rigid_elastic import rigid_basis_audit
from Nastran.flutter_search import (ModalProjector, modal_participation, read_f06_roots,
    read_modal_eigenvalues_f06, read_pk_modal_vectors_f06, root_classification)
from Nastran.flutter_speed import (align_basis, cache_key_scale, crossing_brackets,
    read_native_basis, resolved_sign, root_tolerance, track_speeds, written_k_values)
from Nastran.output_layout import describe_task_directory, output_entry, write_result_text
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.structure_native import _op2, _read_model, native_mass_properties_f06
from Nastran.structure_sections import _model_mass
from Nastran.structure_trim import _read_structure


LABEL = 'CURRENT_MA4_FLUTTER'
ELASTIC_COORDINATE_FLOOR = 1e-8  # Numerical coordinate screen, not a physical participation threshold.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def settings(config):
    raw = dict(config.sol145_current_flutter)
    mode = raw.get('flight_path_mode', 'fixed_mach')
    if mode == 'fixed_mach_qscan':
        from Nastran.pressure_flutter import settings as pressure_settings
        return pressure_settings(config)
    require(mode in ('fixed_mach', 'constant_altitude'), 'Unknown flutter flight_path_mode.')
    if mode == 'constant_altitude':
        from Nastran.altitude_flutter import settings as altitude_settings
        return altitude_settings(config)
    values = dict(mach=4., density_kg_m3=.01801, reference_q_pa=13406.99941,
        velocity_start=300., initial_end=2500., velocity_step=100.,
        extension_ends=[4000., 6000.], normal_modes=50, epsilon=1e-5,
        k_count=40, relative_velocity_bracket=.005)
    values.update(raw)
    require(config.unit_system == 'SI' and values['mach'] == 4. and values['normal_modes'] == 50,
            'The current Ma4 search requires SI, Mach 4 and six rigid plus 44 elastic modes.')
    for key in ('density_kg_m3', 'reference_q_pa', 'velocity_start', 'initial_end',
                'velocity_step', 'epsilon', 'relative_velocity_bracket'):
        require(math.isfinite(values[key]) and values[key] > 0, 'Invalid flutter setting: '+key)
    require(values['velocity_start'] < values['initial_end'] and values['k_count'] >= 8
            and values['epsilon'] == 1e-5 and 0 < values['relative_velocity_bracket'] <= .005,
            'Invalid search bounds, frequency grid or agreed PK tolerance.')
    ends = [values['initial_end'], *values['extension_ends']]
    require(all(math.isfinite(v) for v in ends) and ends == sorted(set(ends)),
            'Flutter extension ends must strictly increase.')
    source = (config.base_dir/raw['source_result_dir']).resolve()
    target = config.output_dir_path.resolve()
    protected = [source]
    summary = source/'results_analysis/analysis_summary.json'
    if summary.is_file():
        data = json.loads(summary.read_text(encoding='utf-8'))
        if data.get('modal', {}).get('directory'):
            protected.append(Path(data['modal']['directory']).resolve().parent)
    require(all(not target.is_relative_to(p) and not p.is_relative_to(target) for p in protected),
            'Flutter output overlaps a protected source directory.')
    values.update(source=source, target=target)
    return values


def completed(directory, stem, run=None, *, zona=False):
    messages = []
    for suffix in ('.f06', '.f04', '.log', '.op2'):
        path = directory/(stem+suffix)
        require(path.is_file() and path.stat().st_size, 'Missing native result: '+str(path))
        if suffix != '.op2':
            messages += solver_messages(path)
    require(not any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages),
            'Unresolved native solver messages: '+'; '.join(r['message'] for r in messages
                if r['status'] in ('FAIL', 'UNVERIFIED')))
    log = (directory/(stem+'.log')).read_text(errors='replace')
    require(re.search(r'Analysis complete\s+0', log), 'Native normal completion is missing.')
    require('END OF JOB' in (directory/(stem+'.f06')).read_text(errors='replace'),
            'Native F06 END OF JOB is missing.')
    require(run is None or run.returncode == 0 and not run.has_fatal and not run.timed_out,
            'Native Nastran execution failed.')
    if zona:
        require(re.search(r'Acquired[^\n]*ZONA51', log, re.I), 'ZONA51 native license use is unconfirmed.')


def source_inputs(config, options):
    root = options['source']
    path = root/'results_analysis/analysis_summary.json'
    summary = json.loads(path.read_text(encoding='utf-8'))
    case = summary.get('final_case')
    require(summary.get('numerical_status') == 'PASS' and summary.get('adoption_status') == 'ADOPTED'
            and case == 'mesh_7296' and summary.get('cases', {}).get(case, {}).get('status') == 'PASS',
            'The adopted 7296 source has not passed native numerical checks.')
    final = Path(summary['final_directory']).resolve()
    require(final == root/case, 'Adopted case directory does not match the source summary.')
    structure = root/'structure.bdf'
    modal = summary['modal']
    modal_dir = Path(modal['directory']).resolve()
    altitude = options.get('flight_path_mode') == 'constant_altitude'
    if altitude:
        from Nastran.altitude_flutter import source_layout
        modal_structure, aero_source, trim_inputs = source_layout(root, summary)
    else:
        modal_structure = Path(modal['structure_path']).resolve()
        aero_source = final/'caero.bdf'
        trim_inputs = [structure, final/'main_sol144.bdf', root/'constraints.bdf']
    require(modal.get('status') == 'PASS' and structure.read_bytes() == modal_structure.read_bytes(),
            'Actual modal structure differs from the adopted structure.')
    completed(final, 'main_sol144')
    completed(modal_dir, 'main_sol103')
    require((modal_dir/'main_sol103.op2').stat().st_mtime_ns >= max(
        modal_structure.stat().st_mtime_ns, (modal_dir/'main_sol103.bdf').stat().st_mtime_ns),
        'Existing modal native output predates its actual inputs.')
    require((final/'main_sol144.op2').stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in trim_inputs),
            'Adopted trim native output predates its inputs.')
    model = _read_structure(structure)
    require(not any((model.spcs, model.mpcs, model.suport, model.suport1, model.loads,
                     model.load_combinations, model.masses, model.nsms, model.nsmadds)),
            'The inherited material structure must be unloaded and unconstrained.')
    require(all(n.cp == n.cd == 0 and not n.ps for n in model.nodes.values()),
            'The inherited structure requires unconstrained BASIC GRID points.')
    mass = _model_mass(model)
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        require(np.allclose(mass[key], summary['mass_properties'][key], rtol=1e-10, atol=1e-10),
                'Inherited material mass mismatch: '+key)
    native_mass = native_mass_properties_f06(modal_dir/'main_sol103.f06')
    require(np.isclose(native_mass['mass_kg'], mass['mass_kg'], rtol=2e-6)
            and np.allclose(native_mass['cg_m'], mass['cg_m'], rtol=2e-6, atol=2e-6),
            'Native modal mass or CG differs from the inherited material structure.')
    modes = read_modal_eigenvalues_f06(modal_dir/'main_sol103.f06')
    require(list(modes) == list(range(1, 51)), 'The existing modal basis must contain 50 native modes.')
    output = _op2(modal_dir/'main_sol103.op2', ['eigenvectors'])
    basis = next(iter(output.eigenvectors.values()))
    checks, _, _ = rigid_basis_audit(model, basis, modes)
    require(all(r['status'] == 'PASS' for r in checks), 'The source six-dimensional rigid basis is invalid.')
    require(max(abs(modes[m]['frequency_hz']) for m in range(1, 7)) <
            .01*min(modes[m]['frequency_hz'] for m in range(7, 51))
            and all(modes[m]['eigenvalue'] > 0 for m in range(7, 51)),
            'Source rigid/elastic spectral separation or elastic eigenvalues are invalid.')
    aero = _read_model(aero_source)
    require(aero.aeros is not None and all(c.type == 'CAERO1' for c in aero.caeros.values()),
            'Current flutter requires the adopted CAERO1 lifting surfaces.')
    boxes = sum((c.nspan or len(aero.aefacts[c.lspan].fractions)-1)*
                (c.nchord or len(aero.aefacts[c.lchord].fractions)-1) for c in aero.caeros.values())
    require(boxes == 7296 and all(set(s.ids).issubset(model.nodes) for s in aero.sets.values()),
            'The adopted 7296 aerodynamic boxes or structural spline nodes are inconsistent.')
    records = dict(source_summary=str(path), source_structure=str(structure),
        source_final_directory=str(final), aero_geometry=str(aero_source),
        modal_source_dir=str(modal_dir), modal_structure=str(modal_structure),
        source_status=summary['status'], source_warning=summary.get('source_warning'),
        modal_status='PASS', box_count=boxes)
    files = [path, structure, aero_source, modal_structure, *trim_inputs]
    files += [d/(stem+suffix) for d, stem in ((final, 'main_sol144'), (modal_dir, 'main_sol103'))
              for suffix in ('.bdf', '.f06', '.f04', '.log', '.op2')]
    return dict(model=model, aero=aero, mass=mass, modes=modes, native_mass=native_mass,
                records=records, files=list(dict.fromkeys(files)))


def snapshot(paths):
    result = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        result[path] = (path.stat().st_size, path.stat().st_mtime_ns, digest.hexdigest())
    return result


def prepare_shared(options, source):
    root = options['target']
    root.mkdir(parents=True, exist_ok=True)
    with preserve_identical_inputs([root/'structure.bdf']):
        shutil.copyfile(source['records']['source_structure'], root/'structure.bdf')
    aero = source['aero']
    dynamic = new_bulk_model()
    for name in ('caeros', 'paeros', 'aefacts', 'splines', 'sets', 'coords'):
        setattr(dynamic, name, getattr(aero, name))
    dynamic.add_aero(None, aero.aeros.cref, options['density_kg_m3'], acsid=aero.aeros.acsid,
                     sym_xz=0, sym_xy=0)
    with preserve_identical_inputs([root/'aero_flutter.bdf']):
        write_bulk_include(dynamic, root/'aero_flutter.bdf', size=16)
    require((root/'structure.bdf').read_bytes() == Path(source['records']['source_structure']).read_bytes(),
            'The inherited structure changed during preparation.')
    readback = _read_model(root/'aero_flutter.bdf')
    require({k: c.raw_fields() for k, c in readback.caeros.items()} ==
            {k: c.raw_fields() for k, c in aero.caeros.items()}, 'CAERO geometry changed on write/readback.')
    require({k: c.raw_fields() for k, c in readback.splines.items()} ==
            {k: c.raw_fields() for k, c in aero.splines.items()}, 'Spline mapping changed on write/readback.')


def frequency_grid(options, source):
    maximum = max(r['frequency_hz'] for r in source['modes'].values())
    upper = max(1., 1.25*math.pi*maximum*source['aero'].aeros.cref/options['velocity_start'])
    return written_k_values([1e-7, 1e-6, 1e-5, 1e-4,
        *np.geomspace(.001, upper, options['k_count']).tolist()])


def flight_point(options, velocity):
    return dict(mach=options['mach'], density_kg_m3=options['density_kg_m3'], density_ratio=1.,
        velocity_m_s=float(velocity), dynamic_pressure_pa=.5*options['density_kg_m3']*velocity**2)


def write_deck(directory, options, speeds, ks, *, physical=False):
    require(all(k > 0 for k in ks), 'MSC MKAERO1 reduced frequencies must be strictly positive.')
    directory.mkdir(parents=True, exist_ok=True)
    model = new_bulk_model()
    model.add_eigrl(1, nd=50, norm='MASS', shfscl=options.get('modal_shift_scale_hz'))
    for key, value in (('POST', -1), ('GRDPNT', 0), ('LMODES', 50), ('VREF', 1.)):
        model.add_param(key, [value])
    for start in range(0, len(ks), 8):
        model.add_mkaero1([options['mach']], ks[start:start+8])
    points = {i: flight_point(options, v) for i, v in enumerate(sorted(set(speeds)), 1)}
    cases = ['ECHO = NONE', 'RESVEC = NO']
    for sid, point in points.items():
        offset = 23000+sid*3
        model.add_flfact(offset, [1.])
        model.add_flfact(offset+1, [options['mach']])
        model.add_flfact(offset+2, [-point['velocity_m_s']])
        flutter = model.add_flutter(25000+sid, 'PK', offset, offset+1, offset+2,
                                    nvalue=50, epsilon=options['epsilon'])
        flutter.imethod = 'TCUB'
        cases += [f'SUBCASE {sid}', f'  LABEL = M {point["mach"]:.12g} V {point["velocity_m_s"]:.12g}',
                  '  METHOD = 1', f'  FMETHOD = {25000+sid}', '  SVECTOR(PLOT) = ALL']
        if physical:
            cases.append('  DISPLACEMENT(PLOT) = ALL')
    write_bulk_include(model, directory/'flutter_parameters.bdf', size=16)
    scale = cache_key_scale(ks)
    executive = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=UNFORMATTED", 'SOL 145',
        'COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
        f'IKBAR=NINT({scale:.1E}*KBAR) $', "ALTER 'sys108 = getsys'",
        'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $', 'ENDALTER',
        'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
        f'IKBAR=NINT({scale:.1E}*KBAR) $', 'ENDALTER', 'DIAG 50']
    deck = write_case_control_deck(directory/'main_sol145.bdf', 145,
        f'Unchanged structure Mach {options["mach"]:.12g} fixed-density linear flutter', [], cases,
        ["INCLUDE '../structure.bdf'", "INCLUDE '../aero_flutter.bdf'",
         "INCLUDE 'flutter_parameters.bdf'"])
    deck.write_text(deck.read_text(encoding='ascii').replace('SOL 145', '\n'.join(executive), 1), encoding='ascii')
    return points


class FrequencyCoverageError(ValueError):
    def __init__(self, required):
        self.required = required
        super().__init__('Native oscillatory roots exceed the aerodynamic frequency table.')


def remaining_real_roots(path, points, rho_ref=None):
    """MSC prints the less critical real poles without their modal eigenvectors."""
    records, point, reading, seen, heading = [], None, False, False, False
    for line in path.read_text(errors='replace').splitlines():
        if 'LESS CRITICAL REAL ROOTS FOR LOOP' in line:
            point, reading, seen, heading = None, False, False, True
            continue
        tokens = line.split()
        if heading and len(tokens) == 3:
            try:
                mach, velocity, ratio = map(float, tokens)
            except ValueError:
                continue
            matches = []
            for sid, p in points.items():
                expected_ratio = (p['density_kg_m3']/rho_ref if rho_ref is not None
                    else p.get('density_ratio', 1.))
                if (abs(mach-p['mach']) <= max(1e-5, printed_precision(tokens[0]))
                        and abs(velocity/p['velocity_m_s']-1) < 2e-5
                        and abs(ratio-expected_ratio) <= printed_precision(tokens[2])+1e-12):
                    matches.append(sid)
            require(len(matches) == 1, 'Less critical real-root flight point is ambiguous.')
            point, heading = matches[0], False
        if point is not None and 'KFREQ' in line and 'COMPLEX EIGENVALUE' in line:
            reading = True
            continue
        if not reading:
            continue
        if len(tokens) == 4:
            try:
                values = [float(t.replace('D', 'E')) for t in tokens]
            except ValueError:
                values = None
            if values is not None:
                require(np.isfinite(values).all() and abs(values[3]) <= 1e-6,
                        'Invalid less critical native real root.')
                records.append(dict(subcase=point, sigma=values[2], raw_sigma=tokens[2], raw_omega=tokens[3]))
                seen = True
                continue
        if seen:
            reading, point = False, None
    return records


def native_results(directory, options, source, points, ks):
    f06 = directory/'main_sol145.f06'
    rounding = {}
    if options.get('flight_path_mode') == 'constant_altitude':
        tokens = re.findall(r'MACH NUMBER\s*=\s*(\S+)', f06.read_text(errors='replace'))
        rounding['mach_tolerance'] = max([1e-5, *[printed_precision(t) for t in tokens]])+1e-12
    rows = read_f06_roots(f06, options['density_kg_m3'], points=points, density_rounding=True, **rounding)
    normal = read_modal_eigenvalues_f06(f06)
    require(list(normal) == list(range(1, 51)) and all(
        abs(r['generalized_mass']-1.) < 1e-5 for r in normal.values()),
        'Native SOL145 must retain all 50 MASS-normalized normal modes.')
    require(all(np.isclose(normal[m]['frequency_hz'], source['modes'][m]['frequency_hz'], rtol=2e-5)
                for m in range(7, 51)), 'SOL145 elastic frequencies differ from the source structure.')
    raw, sid, branch, active = {}, 0, None, False
    for line in f06.read_text(errors='replace').splitlines():
        match = re.search(r'\bSUBCASE\s+(\d+)', line)
        if match:
            sid = int(match[1])
        match = re.search(r'POINT\s*=\s*(\d+).*METHOD\s*=\s*PK\b', line)
        if match:
            branch, active = int(match[1]), False
        if 'KFREQ' in line and 'VELOCITY' in line:
            active = True
            continue
        if active and not line.strip():
            active = False
        tokens = line.split()
        if active and branch is not None and len(tokens) == 7:
            try:
                [float(t.replace('D', 'E')) for t in tokens]
                raw[sid, branch] = tokens
            except ValueError:
                pass
    vectors = read_pk_modal_vectors_f06(f06)
    remaining = remaining_real_roots(f06, points, options['density_kg_m3'])
    require(all(len(v['coordinates']) == 50 for v in vectors), 'Native PK vector is not 50 dimensional.')
    required_k = []
    for sid, point in points.items():
        group = [r for r in rows if r['subcase'] == sid]
        native = [v for v in vectors if v['subcase'] == sid]
        require(len(group) == 50 and len(native) >= 50, f'Incomplete 50-root set at subcase {sid}.')
        poles = np.array([complex(r['eigenvalue_real'], abs(r['eigenvalue_imag'])) for r in group])
        costs = abs(poles[:, None]-np.array([v['eigenvalue'] for v in native])[None, :])
        used = set()
        for i, j in zip(*linear_sum_assignment(costs)):
            r, v = group[i], native[j]
            require(costs[i, j] <= max(1e-8, 1e-5*abs(poles[i])), 'F06 root/vector association failed.')
            used.add(j)
            token = raw[sid, r['branch']]
            r.update(point, representative=True, raw_k=token[0], raw_velocity=token[2],
                raw_g=token[3], raw_frequency=token[4], raw_sigma=token[5], raw_omega=token[6])
            if r['root_type'] == 'oscillatory':
                sigma, omega = r['eigenvalue_real'], abs(r['eigenvalue_imag'])
                dw = printed_precision(token[6])
                require(abs(r['frequency_hz']-omega/(2*math.pi)) <=
                        printed_precision(token[4])+dw/(2*math.pi), 'Native frequency/omega mismatch.')
                bound = printed_precision(token[3])+2*printed_precision(token[5])/max(omega-dw, 1e-30)
                bound += 2*abs(sigma)*dw/max(omega*(omega-dw), 1e-30)
                require(abs(r['nastran_damping_g']-2*sigma/omega) <= bound,
                        'Native PK damping/growth mismatch.')
                k = omega*source['aero'].aeros.cref/(2*point['velocity_m_s'])
                require(abs(k-r['printed_reduced_frequency']) <= printed_precision(token[0])+
                        dw*source['aero'].aeros.cref/(2*point['velocity_m_s']), 'Native reduced frequency mismatch.')
                if not ks[0] <= k <= ks[-1]:
                    required_k.append(k)
            attach_coordinates(r, v, directory)
        for j, v in enumerate(native):
            if j in used:
                continue
            require(abs(v['eigenvalue'].imag) <= 1e-6, 'Unassociated oscillatory native vector.')
            r = dict(point, subcase=sid, branch=f'REAL_EXTRA_{j+1}', representative=False,
                eigenvalue_real=v['eigenvalue'].real, eigenvalue_imag=0., frequency_hz=0.,
                root_type='real', nastran_damping_g=None, reduced_frequency=None,
                raw_sigma=v['eigenvalue_tokens'][0], raw_omega=v['eigenvalue_tokens'][1], raw_g='')
            attach_coordinates(r, v, directory)
            rows.append(r)
        scalar_roots = [dict(r) for r in remaining if r['subcase'] == sid]
        # Some MSC versions also recover the remaining real vectors; avoid counting them twice.
        for r in [r for r in rows if r['subcase'] == sid and not r.get('representative', True)]:
            matches = [i for i, pole in enumerate(scalar_roots) if abs(pole['sigma']-r['eigenvalue_real']) <=
                printed_precision(pole['raw_sigma'])+printed_precision(r['raw_sigma'])]
            if matches:
                scalar_roots.pop(matches[0])
        for index, pole in enumerate(scalar_roots, 1):
            row = dict(point, subcase=sid, branch=f'LESS_CRITICAL_REAL_{index}', representative=False,
                root_type='real', root_class='UNCLASSIFIED_REAL', frequency_hz=0.,
                eigenvalue_real=pole['sigma'], eigenvalue_imag=0., nastran_damping_g=None,
                reduced_frequency=None, raw_sigma=pole['raw_sigma'], raw_omega=pole['raw_omega'],
                raw_g='', coefficients=None, P_RB=None, P_EL=None, dominant_mode=None, second_mode=None,
                native_f06=str(f06.resolve()), native_op2=str((directory/'main_sol145.op2').resolve()),
                vector_status='NOT_PRINTED_FOR_LESS_CRITICAL_REAL_ROOT')
            rows.append(root_tolerance(row))
        require(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in rows if r['subcase'] == sid) == 100,
                f'The 50-coordinate finite-root inventory is incomplete at subcase {sid}.')
    if required_k:
        raise FrequencyCoverageError(required_k)
    return rows


def attach_coordinates(row, vector, directory):
    coeff = vector['coordinates']
    require(np.isfinite(coeff).all() and np.linalg.norm(coeff) > 0, 'Invalid native PK coordinates.')
    rb, elastic, weights, normalized = modal_participation(coeff, np.ones(50), np.arange(50) < 6)
    order = np.argsort(weights)[::-1]
    row.update(coefficients=normalized, P_RB=rb, P_EL=elastic,
        root_class=root_classification(elastic, row['root_type'] == 'oscillatory'),
        dominant_mode=int(order[0]+1), second_mode=int(order[1]+1),
        native_vector_ordinal=vector['native_vector_ordinal'],
        native_f06=str((directory/'main_sol145.f06').resolve()),
        native_op2=str((directory/'main_sol145.op2').resolve()))
    root_tolerance(row)


def physical_check(directory, root, projector, *, output=None):
    if output is None:
        output = _op2(directory/'main_sol145.op2', ['eigenvectors'])
    choices = []
    pole = complex(root['eigenvalue_real'], abs(root['eigenvalue_imag']))
    for table in output.eigenvectors.values():
        if np.iscomplexobj(table.data) and table.isubcase == root['subcase']:
            for i, (real, imag) in enumerate(zip(table.eigrs, table.eigis)):
                choices.append((abs(complex(real, abs(imag))-pole), table, i))
    require(choices, 'Physical complex eigenvectors are missing from the OP2.')
    difference, table, i = min(choices, key=lambda x: x[0])
    require(difference <= max(.001, .001*abs(pole)), 'OP2 physical root differs from the F06 root.')
    ids = {int(n): j for j, n in enumerate(table.node_gridtype[:, 0])}
    shape = np.array([table.data[i, ids[n], c] for n, c in projector.dofs])
    coefficients = projector.inverse@shape
    require(np.linalg.norm(shape) > 0, 'Physical flutter displacement is zero.')
    residual = float(np.linalg.norm(projector.matrix@coefficients-shape)/np.linalg.norm(shape))
    fraction = float(np.sum(abs(coefficients[6:])**2)/np.sum(abs(coefficients)**2))
    translation = np.array([c < 3 for n, c in projector.dofs])
    elastic_translation = (shape-projector.matrix[:, :6]@coefficients[:6])[translation]
    elastic_deformation = float(np.linalg.norm(elastic_translation)/max(np.linalg.norm(shape[translation]), 1e-30))
    require(residual <= 1e-3 and abs(fraction-root['P_EL']) <= 1e-4,
            'Physical OP2 shape disagrees with the common rigid/elastic modal subspace.')
    root['physical_elastic_deformation_ratio'] = elastic_deformation
    return dict(status='PASS', projection_residual=residual, physical_elastic_fraction=fraction,
                physical_elastic_deformation_ratio=elastic_deformation,
                native_elastic_fraction=root['P_EL'], native_op2=root['native_op2'])


def fresh_native(directory, inputs):
    outputs = [directory/('main_sol145'+suffix) for suffix in ('.f06', '.f04', '.log', '.op2')]
    outputs.append(directory/'native_basis.op4')
    return all(p.is_file() and p.stat().st_size and p.stat().st_mtime_ns >=
               max(i.stat().st_mtime_ns for i in inputs) for p in outputs)


class NativeSearch:
    def __init__(self, config, options, source, result, ks):
        self.config, self.options, self.source, self.result = config, options, source, result
        self.ks, self.common_basis, self.projector = ks, None, None
        self.rows = []

    def solve(self, name, speeds, *, physical=False):
        directory = self.options['target']/name
        state = dict(status='PREPARED_NOT_RUN', solution=145, directory=str(directory),
            box_count=7296, speeds=list(speeds), epsilon=self.options['epsilon'])
        self.result['jobs'][name] = state
        state.update(mach=self.options['mach'], density_kg_m3=self.options['density_kg_m3'])
        describe_task_directory(directory, '原结构自由飞行的原生PK工况；Mach和速度见参数。',
            parameters=dict(solution=145, mach=self.options['mach'], box_count=7296, normal_modes=50,
                            speeds=list(speeds), epsilon=self.options['epsilon']),
            inputs=[self.options['target']/'structure.bdf', self.options['target']/'aero_flutter.bdf'],
            outputs=['main_sol145.bdf', 'main_sol145.f06', 'main_sol145.op2', 'native_basis.op4'],
            depends_on=[self.source['records']['modal_source_dir']], state=state)
        with preserve_identical_inputs([directory/'main_sol145.bdf', directory/'flutter_parameters.bdf']):
            points = write_deck(directory, self.options, speeds, self.ks, physical=physical)
        inputs = [directory/'main_sol145.bdf', directory/'flutter_parameters.bdf',
                  self.options['target']/'structure.bdf', self.options['target']/'aero_flutter.bdf']
        reuse = fresh_native(directory, inputs)
        if reuse:
            try:
                completed(directory, 'main_sol145', zona=True)
            except ValueError:
                reuse = False
        state['status'] = 'RUNNING'
        print(f'{"Read native" if reuse else "MSC SOL145"} {name}: {len(points)} speeds, {len(self.ks)} k, 50 modes, EPS=1e-5', flush=True)
        try:
            run = None if reuse else run_nastran(directory, self.config, bdf_filename='main_sol145.bdf')
            completed(directory, 'main_sol145', run, zona=True)
            require(fresh_native(directory, inputs), 'Native result or basis OP4 predates current inputs.')
            native_mass = native_mass_properties_f06(directory/'main_sol145.f06')
            expected = self.source['mass']
            require(np.isclose(native_mass['mass_kg'], expected['mass_kg'], rtol=2e-6)
                    and np.allclose(native_mass['cg_m'], expected['cg_m'], rtol=2e-6, atol=2e-6),
                    'SOL145 native mass or CG differs from the adopted structure.')
            if self.options.get('flight_path_mode') == 'constant_altitude':
                require(np.allclose(native_mass['inertia_cg_kg_m2'],
                    self.source['native_mass']['inertia_cg_kg_m2'], rtol=2e-6, atol=2e-6),
                    'SOL145 inertia differs from the source native SOL103 convention.')
            rows = native_results(directory, self.options, self.source, points, self.ks)
            phi, mass, stiffness = read_native_basis(directory/'native_basis.op4', 50)
            require(mass.shape == stiffness.shape == (50, 50) and np.isfinite(stiffness).all()
                    and np.max(abs(mass-np.eye(50))) < 1e-5, 'Invalid native MASS-normalized basis matrices.')
            normal = read_modal_eigenvalues_f06(directory/'main_sol145.f06')
            diagonal = np.array([normal[m]['eigenvalue'] for m in range(1, 51)])
            require(np.allclose(np.diag(stiffness), diagonal, rtol=2e-6, atol=1e-6),
                    'Native OP4 stiffness differs from F06 modal eigenvalues.')
            if self.common_basis is None:
                self.common_basis = phi
            transform, residual = align_basis(self.common_basis, phi, 50)
            for row in rows:
                if row['coefficients'] is None:
                    continue
                row['coefficients'] = transform@row['coefficients']
                row['coefficients'] /= np.linalg.norm(row['coefficients'])
            if physical:
                if self.projector is None:
                    self.projector = ModalProjector(Path(self.source['records']['modal_source_dir'])/'main_sol103.op2').subset(50)
                oscillatory = [r for r in rows if r['root_type'] == 'oscillatory']
                require(oscillatory, 'No physical elastic or mixed oscillatory root was recovered.')
                physical_output = _op2(directory/'main_sol145.op2', ['eigenvectors'])
                checks = [physical_check(directory, row, self.projector, output=physical_output) for row in oscillatory]
                state['physical_vectors'] = dict(status='PASS', count=len(checks),
                    maximum_projection_residual=max(r['projection_residual'] for r in checks),
                    positive_oscillatory_roots=[dict(check, velocity_m_s=row['velocity_m_s'],
                        frequency_hz=row['frequency_hz'], eigenvalue_real=row['eigenvalue_real'],
                        nastran_damping_g=row['nastran_damping_g'], branch=row['branch'])
                        for row, check in zip(oscillatory, checks) if resolved_sign(row) == 1])
            state.update(status='PASS', elapsed_seconds=run.elapsed_seconds if run else None, reused_native=reuse,
                         basis_alignment_residual=residual, native_mass_properties=native_mass)
            self.rows += rows
            return rows
        except Exception as exc:
            state.update(status='FAIL', error=str(exc))
            raise


def elastic_candidate(candidate):
    return max(candidate['lower']['P_EL'], candidate['upper']['P_EL']) > ELASTIC_COORDINATE_FLOOR


def merged_rows(old, new):
    speeds = {r['velocity_m_s'] for r in new}
    return [r for r in old if r['velocity_m_s'] not in speeds]+new


def point_name(prefix, speed):
    return prefix+'_'+f'{speed:.9f}'.rstrip('0').rstrip('.').replace('.', 'p')


def track_current(rows):
    tracked, ambiguous = track_speeds(rows)
    speeds = sorted({r['velocity_m_s'] for r in rows})
    relevant = set()
    for row in tracked:
        if (row['root_type'] == 'oscillatory' and row['P_EL'] > ELASTIC_COORDINATE_FLOOR
                and row.get('match_type', '').startswith('UNMATCHED')):
            i = speeds.index(row['velocity_m_s'])
            if i:
                relevant.add((speeds[i-1], speeds[i]))
    candidates = [c for c in crossing_brackets(tracked) if elastic_candidate(c)]
    return tracked, [p for p in ambiguous if p in relevant], candidates


def search_speeds(jobs, options):
    reference = math.sqrt(2*options['reference_q_pa']/options['density_kg_m3'])
    jobs.solve('pilot', [reference], physical=True)
    rows, tracked, candidates = [], [], []
    previous = options['velocity_start']-options['velocity_step']
    guard_count = 0
    for end in [options['initial_end'], *options['extension_ends']]:
        speeds = np.arange(previous+options['velocity_step'], end+options['velocity_step']/2,
                           options['velocity_step']).tolist()
        speeds = sorted({v for v in speeds if v <= end} | {end})
        if not rows:
            speeds = sorted(set(speeds+[reference]))
        name = 'speed_scan' if not rows else f'extension_{end:g}'
        rows = merged_rows(rows, jobs.solve(name, speeds))
        previous = end
        for _ in range(8):
            tracked, ambiguous, candidates = track_current(rows)
            upper = candidates[0]['upper']['velocity_m_s'] if candidates else float('inf')
            intervals = [p for p in ambiguous if p[0] < upper]
            unresolved = [c for c in candidates if c['status'] != 'RESOLVED_BRACKET'
                          and c['lower']['velocity_m_s'] < upper]
            intervals += [(c['lower']['velocity_m_s'], c['upper']['velocity_m_s']) for c in unresolved]
            extras = sorted({(a+b)/2 for a, b in intervals}-{r['velocity_m_s'] for r in rows})
            if not extras or guard_count+len(extras) > 32:
                break
            for speed in extras:
                rows = merged_rows(rows, jobs.solve(point_name('matching_v', speed), [speed]))
                guard_count += 1
        tracked, ambiguous, candidates = track_current(rows)
        if candidates or ambiguous:
            break
    jobs.result['search_range_m_s'] = [min(r['velocity_m_s'] for r in rows), max(r['velocity_m_s'] for r in rows)]
    weak = [c for c in crossing_brackets(tracked) if not elastic_candidate(c)
            and max(c['lower']['P_EL'], c['upper']['P_EL']) > 0]
    jobs.result['near_rigid_crossings'] = [dict(velocity_estimate_m_s=c['velocity_m_s'],
        maximum_elastic_fraction=max(c['lower']['P_EL'], c['upper']['P_EL']),
        status='UNRESOLVED_BELOW_NATIVE_COORDINATE_SCREEN') for c in weak]
    lower = min(r['velocity_m_s'] for r in rows)
    at_lower = [r for r in rows if r['velocity_m_s'] == lower and r['root_type'] == 'oscillatory'
                and r['P_EL'] > ELASTIC_COORDINATE_FLOOR and resolved_sign(r) == 1]
    jobs.result['lower_bound_status'] = ('UNSTABLE_AT_SEARCH_LOWER_BOUND' if at_lower
                                        else 'NO_RESOLVED_ELASTIC_OSCILLATORY_GROWTH')
    if ambiguous:
        jobs.result['unresolved_intervals_m_s'] = ambiguous
    if not candidates:
        status = 'UNRESOLVED_BRANCH_MATCHING' if ambiguous else 'UNRESOLVED_NEAR_RIGID_CROSSING' if weak else (
            'UNSTABLE_AT_SEARCH_LOWER_BOUND' if at_lower else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        return tracked, None, status
    candidate = candidates[0]
    if candidate['status'] != 'RESOLVED_BRACKET' or any(a < candidate['upper']['velocity_m_s'] for a, b in ambiguous):
        return tracked, None, 'UNRESOLVED_CROSSING'
    low, high = candidate['lower'], candidate['upper']
    history = []
    for iteration in range(17):
        vl, vh = low['velocity_m_s'], high['velocity_m_s']
        estimate = vl+(vh-vl)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        history.append(dict(iteration=iteration, v_lower_m_s=vl, v_upper_m_s=vh,
            v_estimate_m_s=estimate, lower_growth_s_inverse=low['eigenvalue_real'],
            upper_growth_s_inverse=high['eigenvalue_real'], lower_g=low['nastran_damping_g'],
            upper_g=high['nastran_damping_g']))
        if (vh-vl)/estimate <= options['relative_velocity_bracket']:
            name = point_name('critical_v', estimate)
            native = jobs.solve(name, [estimate], physical=True)
            matches = sorted(((complex_mac(low['coefficients'], r['coefficients']), r)
                              for r in native if r.get('representative', True)), key=lambda t: t[0], reverse=True)
            require(matches[0][0] >= .8 and matches[0][0]-matches[1][0] >= .02,
                    'Critical physical branch identity is unresolved.')
            root = matches[0][1]
            require(root['root_type'] == 'oscillatory' and root['P_EL'] > ELASTIC_COORDINATE_FLOOR
                    and root['physical_elastic_deformation_ratio'] > 1e-3,
                    'Critical shape is not an elastic or mixed oscillatory mode.')
            slope = (high['nastran_damping_g']-low['nastran_damping_g'])/(vh-vl)
            require(abs(root['nastran_damping_g']) <= root['g_tolerance']+abs(slope)*(vh-vl)/2,
                    'Critical native root disagrees with the crossing bracket.')
            rows = merged_rows(rows, native)
            tracked, _, _ = track_current(rows)
            jobs.result['refinement_history'] = history
            critical = dict(velocity_m_s=estimate, dynamic_pressure_pa=.5*options['density_kg_m3']*estimate**2,
                frequency_hz=root['frequency_hz'], v_lower_m_s=vl, v_upper_m_s=vh,
                lower_growth_s_inverse=low['eigenvalue_real'], upper_growth_s_inverse=high['eigenvalue_real'],
                lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'],
                bracket_relative_width=(vh-vl)/estimate, matched_branch_id=candidate['matched_branch_id'],
                dominant_mode=root['dominant_mode'], second_mode=root['second_mode'],
                P_RB=root['P_RB'], P_EL=root['P_EL'], root_class=root['root_class'],
                native_op2=root['native_op2'], native_f06=root['native_f06'], final_case=name,
                estimate_definition='LINEAR_G_INTERPOLATION_WITH_NATIVE_SHAPE_AND_BRACKET',
                status='BRACKETED_CURRENT_44_ELASTIC_MODES')
            status = ('CROSSING_FOUND_BUT_LOWER_BOUND_UNSTABLE' if at_lower else
                'CROSSING_FOUND_BUT_EARLIER_NEAR_RIGID_CROSSING_UNRESOLVED' if
                any(c['velocity_m_s'] < vh for c in weak) else 'BRACKETED_CURRENT_44_ELASTIC_MODES')
            return tracked, critical, status
        speeds = [(vl+vh)/2] if iteration < 16 else []
        require(speeds, 'Critical velocity refinement exceeded its finite budget.')
        midrows = jobs.solve(point_name('refine_v', speeds[0]), speeds)
        rows = merged_rows(rows, midrows)
        tracked, ambiguous, updated = track_current(rows)
        updated = [c for c in updated if c['matched_branch_id'] == candidate['matched_branch_id']
                   and c['status'] == 'RESOLVED_BRACKET']
        if not updated:
            jobs.result['refinement_history'] = history
            return tracked, None, 'UNRESOLVED_CROSSING'
        low, high = updated[0]['lower'], updated[0]['upper']
        if low['velocity_m_s'] == vl and high['velocity_m_s'] == vh:
            # A near-neutral midpoint cannot establish a sign. Test both quarter points.
            for speed in ((3*vl+vh)/4, (vl+3*vh)/4):
                rows = merged_rows(rows, jobs.solve(point_name('neutral_v', speed), [speed]))
            tracked, _, updated = track_current(rows)
            updated = [c for c in updated if c['matched_branch_id'] == candidate['matched_branch_id']
                       and c['status'] == 'RESOLVED_BRACKET']
            if not updated or (updated[0]['lower']['velocity_m_s'] == vl and updated[0]['upper']['velocity_m_s'] == vh):
                jobs.result['refinement_history'] = history
                return tracked, None, 'UNRESOLVED_NEAR_NEUTRAL'
            low, high = updated[0]['lower'], updated[0]['upper']
    raise ValueError('Unreachable velocity search state.')


@output_entry
def run_current_flutter(config, *, run_requested=False):
    if config.sol145_current_flutter.get('flight_path_mode') == 'fixed_mach_qscan':
        from Nastran.pressure_flutter import run_pressure_scan
        return run_pressure_scan(config, run_requested=run_requested)
    if config.sol145_current_flutter.get('flight_path_mode') == 'constant_altitude':
        from Nastran.altitude_flutter import run_altitude_flutter
        return run_altitude_flutter(config, run_requested=run_requested)
    from Nastran.current_flutter_results import publish
    options = settings(config)
    result = dict(label=LABEL, status='PREPARED_NOT_RUN', numerical_status='NOT_RUN',
        flutter_status='NOT_RUN', run_requested=run_requested, jobs={},
        modal_convergence_status='NOT_RUN', mesh_status='NOT_RUN', tolerance_status='NOT_RUN',
        final_case=None, final_directory=None, critical=None,
        flight_condition=dict(mach=options['mach'], rho_inf=options['density_kg_m3']),
        normal_mode_count=50, elastic_mode_count=44, structural_damping=0.,
        pk_epsilon=options['epsilon'], pk_interpolation='TCUB',
        analysis_definition='FIXED_MACH_FIXED_DENSITY_UNDEFORMED_NO_PRESTRESS')
    protected, source, rows, jobs = None, None, [], None
    try:
        source = source_inputs(config, options)
        protected = snapshot(source['files'])
        result.update(sources=source['records'], mass_properties=source['mass'],
                      modal_source_dir=source['records']['modal_source_dir'], modal_status='PASS')
        prepare_shared(options, source)
        ks = frequency_grid(options, source)
        reference = math.sqrt(2*options['reference_q_pa']/options['density_kg_m3'])
        if not run_requested:
            write_deck(options['target']/'pilot', options, [reference], ks, physical=True)
            result['jobs']['pilot'] = dict(status='PREPARED_NOT_RUN', solution=145,
                directory=str(options['target']/'pilot'), box_count=7296)
        else:
            for attempt in range(3):
                jobs = NativeSearch(config, options, source, result, ks)
                try:
                    rows, critical, status = search_speeds(jobs, options)
                    break
                except FrequencyCoverageError as exc:
                    require(attempt < 2, 'Reduced-frequency coverage remains incomplete after extension.')
                    high = max(ks[-1], 1.25*max(exc.required))
                    additions = np.geomspace(ks[-1], high, 6)[1:].tolist() if high > ks[-1] else []
                    if min(exc.required) < ks[0]:
                        additions.append(.8*min(exc.required))
                    require(additions, 'Cannot extend the native reduced-frequency coverage.')
                    ks = written_k_values(sorted(set(ks+additions)))
                    result['jobs'] = {}
            result.update(status='PASS' if status in ('BRACKETED_CURRENT_44_ELASTIC_MODES',
                'NO_CROSSING_DETECTED_IN_SEARCH_RANGE') else 'UNRESOLVED', numerical_status='PASS',
                flutter_status=status, critical=critical,
                positive_real_root_records=sum(r['root_type'] == 'real' and
                    r['eigenvalue_real'] > r['sigma_tolerance'] for r in rows),
                positive_rigid_oscillatory_records=sum(r['root_type'] == 'oscillatory' and
                    r['P_EL'] <= ELASTIC_COORDINATE_FLOOR and resolved_sign(r) == 1 for r in rows),
                unclassified_real_root_records=sum(r['root_class'] == 'UNCLASSIFIED_REAL' for r in rows))
            growing = [r for r in rows if r['root_type'] == 'oscillatory' and resolved_sign(r) == 1]
            lower_speed = min(r['velocity_m_s'] for r in rows)
            fields = ('velocity_m_s', 'frequency_hz', 'eigenvalue_real', 'nastran_damping_g',
                      'P_EL', 'P_RB', 'root_class', 'matched_branch_id', 'branch')
            result.update(positive_oscillatory_root_records=len(growing),
                positive_elastic_coordinate_oscillatory_records=sum(
                    r['P_EL'] > ELASTIC_COORDINATE_FLOOR for r in growing),
                positive_elastic_dominated_oscillatory_records=sum(r['P_EL'] >= .5 for r in growing),
                positive_oscillatory_at_lower_bound=[{k: r.get(k) for k in fields}
                    for r in growing if r['velocity_m_s'] == lower_speed])
            final = critical['final_case'] if critical else next(reversed(result['jobs']))
            result.update(final_case=final, final_directory=str(options['target']/final))
        require(snapshot(source['files']) == protected, 'A protected source file changed during the flutter task.')
        result['source_preservation_status'] = 'PASS'
    except Exception as exc:
        result.update(status='FAIL', numerical_status='FAIL', flutter_status='NOT_PUBLISHED',
                      error=str(exc), critical=None, final_case=None, final_directory=None)
        if protected is not None:
            result['source_preservation_status'] = 'PASS' if snapshot(source['files']) == protected else 'FAIL'
        if jobs is not None:
            rows = jobs.rows
    publish(options['target'], result, rows, source)
    return result
