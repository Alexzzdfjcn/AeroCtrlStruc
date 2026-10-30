"""Physical-q root tracking shared by the MSC benchmark and MA37 workflows."""

from __future__ import annotations

from Nastran.output_layout import plot_path, read_result_text, result_is_file

import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.flutter_diagnostics import complex_mac, write_csv

FT = 0.3048
SLUG_PER_FT3 = 14.593902937206 / FT**3
REAL_ROOT_TOLERANCE = 1e-6
PARTICIPATION_THRESHOLD = .99


def root_classification(elastic, oscillatory, threshold=PARTICIPATION_THRESHOLD):
    if elastic >= threshold:
        return 'ELASTIC_COMPLEX' if oscillatory else 'ELASTIC_REAL'
    if 1 - elastic >= threshold:
        return 'RIGID_COMPLEX' if oscillatory else 'RIGID_REAL'
    return 'MIXED_RIGID_ELASTIC'


def root_class(row, threshold=PARTICIPATION_THRESHOLD):
    if 'P_EL' in row:
        return root_classification(row['P_EL'], abs(row['eigenvalue_imag']) > REAL_ROOT_TOLERANCE,
                                   threshold)
    return row.get('root_class', {'elastic_oscillatory': 'ELASTIC_COMPLEX',
        'elastic_real': 'ELASTIC_REAL', 'rigid_related':
        'RIGID_COMPLEX' if row['root_type'] == 'oscillatory' else 'RIGID_REAL'}.get(
            row.get('classification'), row.get('classification')))


def modal_participation(coefficients, masses, rigid):
    coefficients = np.asarray(coefficients, dtype=complex)
    masses, rigid = np.asarray(masses, dtype=float), np.asarray(rigid, dtype=bool)
    if (coefficients.shape != masses.shape or rigid.shape != masses.shape
            or not np.isfinite(coefficients).all() or not np.isfinite(masses).all()
            or np.any(masses <= 0)):
        raise ValueError('Invalid PK modal coordinates or generalized masses.')
    weighted = np.sqrt(masses) * coefficients
    total = float(np.vdot(weighted, weighted).real)
    if total <= 0:
        raise ValueError('Zero mass-weighted PK eigenvector.')
    weights = abs(weighted)**2 / total
    return float(weights[rigid].sum()), float(weights[~rigid].sum()), weights, weighted / math.sqrt(total)


def read_modal_eigenvalues_f06(path):
    """Retain actual normal-mode numbers and generalized masses across pages."""
    modes, table = {}, False
    for line in read_result_text(Path(path), encoding='utf-8', errors='replace').splitlines():
        if 'R E A L   E I G E N V A L U E S' in line:
            table = True
            continue
        if ('EIGENVECTOR FROM THE' in line or 'E I G E N V E C T O R' in line
                or 'FLUTTER SUMMARY' in line or 'FORMATTED LIST OF TABLE DATA BLOCK' in line
                or line.lstrip().startswith('***')):
            table = False
        tokens = line.split()
        if not table or len(tokens) != 7:
            continue
        try:
            number, order = int(tokens[0]), int(tokens[1])
            eigenvalue, radians, frequency, mass, stiffness = [
                float(t.replace('D', 'E')) for t in tokens[2:]]
        except ValueError:
            continue
        if not np.isfinite([eigenvalue, frequency, mass]).all() or mass <= 0:
            raise ValueError('Invalid normal-mode generalized mass in F06.')
        item = dict(mode=number, extraction_order=order, eigenvalue=eigenvalue,
                    frequency_hz=frequency, generalized_mass=mass, generalized_stiffness=stiffness)
        if number in modes and (not np.isclose(modes[number]['generalized_mass'], mass, rtol=1e-5)
                               or not np.isclose(modes[number]['frequency_hz'], frequency, rtol=1e-5)):
            raise ValueError('Normal-mode basis changes between flutter subcases.')
        modes[number] = item
    if not modes:
        raise ValueError('Missing normal-mode mass table in F06.')
    return modes


def read_pk_modal_vectors_f06(path):
    """Read solver-native modal coordinates, including real and repeated roots."""
    vectors, current, case, reading = [], None, 0, False
    pending_start = 0
    number = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[ED][-+]?\d+)?'
    pair = re.compile(r'^\s+(' + number + r')\s+(' + number + r')\s*$')
    eigenvalue = re.compile(r'EIGENVALUE\s*=\s*(' + number + r')\s+(' + number + r')'
                            r'(?:\s+VELOCITY\s*=\s*(' + number + r'))?')
    def finish():
        if current is not None:
            if 'eigenvalue' not in current or not current['coordinates']:
                raise ValueError('Incomplete solver-native PK eigenvector.')
            current['coordinates'] = np.asarray(current['coordinates'], dtype=complex)
            vectors.append(current)
    for line_number, line in enumerate(read_result_text(Path(path), encoding='utf-8', errors='replace').splitlines(), 1):
        match = re.search(r'\bSUBCASE\s+(\d+)', line)
        if match:
            case = int(match[1])
        if re.search(r'POINT\s*=.*METHOD\s*=\s*PK', line):
            # A short PK block can precede the next subcase's page header.
            # Its following summary, not the stale page heading, owns the block.
            finish()
            current, reading = None, False
            for vector in vectors[pending_start:]:
                vector['subcase'] = case
            pending_start = len(vectors)
            continue
        if 'EIGENVECTOR FROM THE' in line and re.search(r'\bPK(?:NL)? METHOD\b', line):
            finish()
            current, reading = dict(subcase=case, coordinates=[], native_source_line=line_number,
                                    native_vector_ordinal=len(vectors)+1), False
            continue
        if current is None:
            continue
        match = eigenvalue.search(line)
        if match:
            values = [float(t.replace('D', 'E')) if t else None for t in match.groups()]
            current.update(eigenvalue=complex(values[0], abs(values[1])),
                           eigenvalue_tokens=(match[1], match[2]),
                           printed_velocity=abs(values[2]) if values[2] is not None else None)
        elif line.strip() == 'EIGENVECTOR':
            reading = True
        elif line.strip() == 'FLUTTER SUMMARY':
            finish()
            current, reading = None, False
        elif reading and (match := pair.match(line)):
            current['coordinates'].append(complex(*[float(t.replace('D', 'E'))
                                                     for t in match.groups()]))
    finish()
    if not vectors:
        raise ValueError('Missing solver-native PK modal eigenvectors.')
    return vectors


def pressure_point(q, mach, rho_ref, *, velocity=None, sound_speed=308.0655):
    speed = float(velocity if velocity is not None else mach * sound_speed)
    if not all(math.isfinite(v) and v > 0 for v in (q, rho_ref, speed)):
        raise ValueError('Pressure, reference density and velocity must be positive.')
    rho = 2 * q / speed**2
    return dict(mach=mach, dynamic_pressure_pa=q, velocity_m_s=speed,
                density_kg_m3=rho, density_ratio=rho / rho_ref)


def read_f06_roots(path, rho_ref, *, points=None, units='si', method='PK', mach_tolerance=1e-5,
                   density_rounding=False):
    """Read K/PK seven-column and PKNL nine-column native summaries."""
    scale = FT if units == 'english_ft' else 1.
    roots, case, header, table = [], 0, None, False
    text = read_result_text(Path(path), encoding='utf-8', errors='replace')
    for line in text.splitlines():
        case_match = re.search(r'\bSUBCASE\s+(\d+)', line)
        if case_match:
            case = int(case_match[1])
        match = re.search(r'POINT\s*=\s*(\d+).*MACH NUMBER\s*=\s*(\S+).*'
                          r'DENSITY RATIO\s*=\s*(\S+).*METHOD\s*=\s*(\w+)', line)
        if match:
            header = (case, int(match[1]), float(match[2]), float(match[3]), match[4])
            ratio_token = match[3]
            table = False
        elif match := re.search(r'POINT\s*=\s*(\d+)\s+METHOD\s*=\s*(PKNL)\b', line):
            header = (case, int(match[1]), None, None, match[2])
            table = False
        if 'KFREQ' in line and 'VELOCITY' in line:
            table = True
            continue
        if table and (not line.strip() or line.lstrip().startswith(('***', '1 '))):
            table = False
        if not table or header is None or header[4] != method:
            continue
        tokens = line.split()
        if len(tokens) != (9 if header[4] == 'PKNL' and header[2] is None else 7):
            continue
        case_id, branch, mach, ratio, _ = header
        try:
            values = [float(t.replace('D', 'E')) for t in tokens]
            if len(values) == 9:
                k, inverse, ratio, mach, v, g, f, real, imag = values
                ratio_token = tokens[2]
            else:
                k, inverse, v, g, f, real, imag = values
        except ValueError:
            continue
        point = (points or {}).get(case_id)
        if not np.isfinite(v):
            if point is None or abs(imag) > 1e-7:
                raise ValueError('Missing physical velocity in flutter summary.')
            v = point['velocity_m_s'] / scale
        v = abs(v) * scale
        rho = rho_ref * ratio
        q = .5 * rho * v**2
        if point is not None:
            rho_tolerance = 2e-5 * point['density_kg_m3']
            if density_rounding:
                # F06 density headers have fewer digits than the input FLFACT.
                # Import here because ase_validation also consumes this reader.
                from Nastran.ase_validation import printed_precision
                rho_tolerance = max(rho_tolerance, abs(rho_ref)*printed_precision(ratio_token))
            if (abs(v / point['velocity_m_s'] - 1) > 2e-5
                    or abs(rho - point['density_kg_m3']) > rho_tolerance
                    or abs(mach - point['mach']) > mach_tolerance):
                raise ValueError(f'Flutter state differs from requested subcase {case_id}: '
                    f'M={mach}, rho={rho}, V={v}; expected M={point["mach"]}, '
                    f'rho={point["density_kg_m3"]}, V={point["velocity_m_s"]}.')
            q = point['dynamic_pressure_pa']
        oscillatory = abs(imag) > REAL_ROOT_TOLERANCE
        if not np.isfinite([real, imag]).all() or (oscillatory and not np.isfinite([f, g, k]).all()):
            raise ValueError('Nonfinite oscillatory flutter root.')
        roots.append(dict(subcase=case_id, branch=branch, mach=mach,
                          density_kg_m3=rho, velocity_m_s=v, dynamic_pressure_pa=q,
                          printed_reduced_frequency=k,
                          reduced_frequency=k if oscillatory else None,
                          nastran_damping_g=g if oscillatory else None,
                          frequency_hz=f if oscillatory else 0., eigenvalue_real=real,
                          eigenvalue_imag=imag, root_type='oscillatory' if oscillatory else 'real'))
    if not roots:
        raise ValueError(f'No {method} roots in {path}.')
    if points and set(points) != {r['subcase'] for r in roots}:
        raise ValueError('Missing requested flutter subcase.')
    return sorted(roots, key=lambda r: (r['mach'], r['dynamic_pressure_pa'], r['branch']))


def numerical_audit(path, rows, count, *, method='PK'):
    text = read_result_text(Path(path), encoding='utf-8', errors='replace')
    messages = re.findall(r'(?im)^.*(?:USER|SYSTEM) (?:FATAL|WARNING) MESSAGE[^\n]*', text)
    failures = re.findall(r'(?im)^.*(?:NO CONVERGENCE|NOT CONVERGED|DID NOT CONVERGE|'
                          r'FAILED TO CONVERGE|ILL.CONDITION|SINGULAR MATRIX)[^\n]*', text)
    groups = {(r['subcase'], r['dynamic_pressure_pa']) for r in rows}
    complete = all(sum(r['subcase'] == s and r['dynamic_pressure_pa'] == q for r in rows) == count
                   for s, q in groups)
    checks = [dict(check='solver_messages', status='FAIL' if messages or failures else 'PASS',
                   detail='; '.join(messages + failures)),
              dict(check='root_completeness', status='PASS' if complete else 'FAIL', detail=str(count))]
    if method == 'PK':
        signs = [r for r in rows if r['nastran_damping_g'] is not None
                 and abs(r['eigenvalue_real']) > 1e-7 and abs(r['nastran_damping_g']) > 1e-8]
        consistent = all(r['eigenvalue_real'] * r['nastran_damping_g'] > 0 for r in signs)
        checks.append(dict(check='pk_growth_damping_sign', status='PASS' if consistent else 'FAIL', detail=''))
    return checks


class ModalProjector:
    def __init__(self, modal_op2, *, node_ids=None, dofs=None, mass_matrix=None):
        from cpylog import SimpleLogger
        from pyNastran.op2.op2 import read_op2
        modal = read_op2(str(modal_op2), debug=False, build_dataframe=False,
                         include_results=['eigenvectors'], log=SimpleLogger(level='warning'))
        basis = next(v for v in modal.eigenvectors.values() if not np.iscomplexobj(v.data))
        ids = {int(n): i for i, n in enumerate(basis.node_gridtype[:, 0])}
        if dofs is None:
            selected = sorted(set(node_ids or ids) & ids.keys())
            if len(selected) > 2000:
                selected = [selected[i] for i in np.linspace(0, len(selected)-1, 2000, dtype=int)]
            dofs = [(n, c) for n in selected for c in range(6)]
        self.dofs = dofs
        matrix = np.array([basis.data[:, ids[n], c] for n, c in dofs], dtype=float)
        if mass_matrix is not None:
            masses = np.diag(matrix.T @ mass_matrix @ matrix)
            matrix = matrix / np.sqrt(masses)[None, :]
        self.matrix = matrix
        self.modes = np.asarray(basis.modes)
        self.frequencies = np.asarray(basis.mode_cycles)
        self.rigid = abs(self.frequencies) <= 1e-3
        self.inverse = np.linalg.pinv(matrix, rcond=1e-10)
        self.embedding_modes = self.modes.copy()

    def subset(self, count, *, exclude_rigid=False):
        obj = object.__new__(type(self))
        selected = np.arange(count)
        if exclude_rigid:
            selected = selected[~self.rigid[:count]]
        obj.dofs, obj.matrix = self.dofs, self.matrix[:, selected]
        obj.modes, obj.frequencies, obj.rigid = self.modes[selected], self.frequencies[selected], self.rigid[selected]
        obj.embedding_modes = self.modes[:count]
        obj.inverse = np.linalg.pinv(obj.matrix, rcond=1e-10)
        if np.linalg.matrix_rank(obj.matrix) != len(selected):
            raise ValueError('Modal projection sampling is rank deficient.')
        return obj

    def attach(self, dynamic_op2, rows, *, f06_path=None, units='si'):
        from cpylog import SimpleLogger
        from pyNastran.op2.op2 import read_op2
        dynamic = read_op2(str(dynamic_op2), debug=False, build_dataframe=False,
                           include_results=['eigenvectors'], log=SimpleLogger(level='error'))
        f06_path = Path(f06_path or Path(dynamic_op2).with_suffix('.f06'))
        native = read_pk_modal_vectors_f06(f06_path) if result_is_file(f06_path) else None
        modal = read_modal_eigenvalues_f06(f06_path) if native is not None else None
        if modal is not None:
            if not set(self.modes).issubset(modal):
                raise ValueError('Selected flutter modes are missing from the F06 basis.')
            if not all(np.isclose(modal[int(m)]['generalized_mass'], 1., rtol=1e-5)
                       for m in self.modes):
                raise ValueError('The common OP2 projection requires a MASS-normalized flutter basis.')
        for case in {r['subcase'] for r in rows}:
            tables = [v for v in dynamic.eigenvectors.values()
                      if np.iscomplexobj(v.data) and v.isubcase == case]
            selected = [r for r in rows if r['subcase'] == case]
            entries = []
            for v in tables:
                indices = {int(n): i for i, n in enumerate(v.node_gridtype[:, 0])}
                for i, (real, imag) in enumerate(zip(v.eigrs, v.eigis)):
                    shape = np.array([v.data[i, indices[n], c] for n, c in self.dofs])
                    entries.append((complex(real, abs(imag)), shape))
            if len(entries) < len(selected):
                raise ValueError(f'Missing root eigenvectors in subcase {case}.')
            targets = np.array([complex(r['eigenvalue_real'], abs(r['eigenvalue_imag'])) for r in selected])
            costs = abs(targets[:, None] - np.array([e[0] for e in entries])[None, :])
            native_entries = [v for v in native if v['subcase'] == case] if native is not None else []
            native_map = {}
            if native is not None:
                if len(native_entries) != len(selected):
                    raise ValueError(f'Missing native PK vectors in subcase {case}.')
                native_costs = abs(targets[:, None] - np.array([v['eigenvalue'] for v in native_entries]))
                scale = FT if units == 'english_ft' else 1.
                for ii, row in enumerate(selected):
                    for jj, vector in enumerate(native_entries):
                        if (vector['printed_velocity'] is not None and
                                abs(vector['printed_velocity'] * scale / row['velocity_m_s'] - 1) > 2e-5):
                            native_costs[ii, jj] = 1e30
                for ii, jj in zip(*linear_sum_assignment(native_costs)):
                    if native_costs[ii, jj] > max(1e-10, 1e-5 * abs(targets[ii])):
                        raise ValueError('F06 root and native modal-coordinate association failed.')
                    native_map[ii] = native_entries[jj]
            for i, j in zip(*linear_sum_assignment(costs)):
                row, shape = selected[i], entries[j][1]
                if costs[i, j] > max(.001, .001 * abs(row['eigenvalue_imag'])):
                    raise ValueError('F06 root and OP2 vector association failed.')
                coefficients = self.inverse @ shape
                total = np.sum(abs(coefficients)**2)
                if total <= 0 or np.linalg.norm(shape) == 0:
                    raise ValueError('Zero root eigenvector.')
                weights = abs(coefficients)**2 / total
                matching_vector = coefficients / math.sqrt(total)
                error = np.linalg.norm(self.matrix @ coefficients - shape) / np.linalg.norm(shape)
                elastic = float(weights[~self.rigid].sum())
                source = 'OP2_COMMON_MASS_NORMALIZED_BASIS'
                if native is not None:
                    c = native_map[i]['coordinates']
                    if len(c) != len(self.modes):
                        raise ValueError('PK vector length disagrees with selected normal-mode map.')
                    masses = [modal[int(m)]['generalized_mass'] for m in self.modes]
                    rb, elastic_native, native_weights, matching_vector = modal_participation(c, masses, self.rigid)
                    if abs(elastic - elastic_native) > 1e-4:
                        raise ValueError('Native PK participation disagrees with physical OP2 verification.')
                    weights, elastic = native_weights, elastic_native
                    source = 'F06_PK_MODAL_COORDINATES'
                embedded = np.zeros(len(self.embedding_modes), dtype=complex)
                embedded_weights = np.zeros(len(self.embedding_modes))
                positions = {int(m): j for j, m in enumerate(self.embedding_modes)}
                for m, value, weight in zip(self.modes, matching_vector, weights):
                    embedded[positions[int(m)]] = value
                    embedded_weights[positions[int(m)]] = weight
                order = np.argsort(weights)[::-1]
                category = root_classification(elastic, row['root_type'] == 'oscillatory')
                row.update(coefficients=embedded, elastic_fraction=elastic,
                           P_RB=1-elastic if native is None else rb, P_EL=elastic, root_class=category,
                           participation_source=source, modal_numbers=';'.join(str(m) for m in self.modes),
                           modal_projection_residual=float(error), modal_weights=embedded_weights,
                           dominant_mode=int(self.modes[order[0]]),
                           second_mode=int(self.modes[order[1]]) if len(order)>1 else '',
                           mode_participation=';'.join(f'{m}:{w:.6g}' for m, w in zip(self.modes, weights) if w >= .01),
                           classification=('elastic_oscillatory' if row['root_type']=='oscillatory' else 'elastic_real')
                           if elastic >= .5 else 'rigid_related')
                if error > (.001 if native is not None else .1):
                    raise ValueError('Root physical-vector verification residual exceeds its tolerance.')
        return rows


def subspace_mac(a, b):
    a,b=np.asarray(a).T,np.asarray(b).T
    if np.linalg.matrix_rank(a)<a.shape[1] or np.linalg.matrix_rank(b)<b.shape[1]:
        return 0.
    qa = np.linalg.qr(a)[0]
    qb = np.linalg.qr(b)[0]
    return float(np.min(np.linalg.svd(qa.conj().T @ qb, compute_uv=False))**2)


def track_branches(rows):
    result, ambiguities = [], []
    for mach in sorted({r['mach'] for r in rows}):
        previous = None
        for q in sorted({r['dynamic_pressure_pa'] for r in rows if r['mach']==mach}):
            group = [dict(r) for r in rows if r['mach']==mach and r['dynamic_pressure_pa']==q]
            if previous is None:
                for i, row in enumerate(group, 1):
                    row.update(matched_branch_id=i, branch_mac=1., match_type='initial')
            else:
                if len(previous) != len(group):
                    raise ValueError('Root count changed between pressure points.')
                mac = np.array([[complex_mac(x['coefficients'], y['coefficients']) for y in group]
                                for x in previous])
                assignments = list(zip(*linear_sum_assignment(1-mac)))
                for i, j in assignments:
                    old, row = previous[i], group[j]
                    confidence, kind = float(mac[i, j]), 'individual'
                    if confidence < .8:
                        cluster = [ii for ii, x in enumerate(previous)
                                   if abs(x['frequency_hz']-old['frequency_hz']) <= .001*max(1.,old['frequency_hz'])]
                        peers = [jj for ii,jj in assignments if ii in cluster]
                        if len(cluster)>1 and max(group[jj]['frequency_hz'] for jj in peers)-min(
                                group[jj]['frequency_hz'] for jj in peers) <= .001*max(1.,row['frequency_hz']):
                            confidence = subspace_mac([previous[ii]['coefficients'] for ii in cluster],
                                                      [group[jj]['coefficients'] for jj in peers])
                            kind = 'near_multiple_subspace'
                    row.update(matched_branch_id=old['matched_branch_id'], branch_mac=confidence, match_type=kind)
                    if confidence < .8:
                        ambiguities.append((old['dynamic_pressure_pa'], q))
            result.extend(group)
            previous = group
    return result, sorted(set(ambiguities))


def matched_crossings(rows):
    candidates = []
    for identity in {(r['mach'], r['matched_branch_id']) for r in rows}:
        values = sorted([r for r in rows if (r['mach'],r['matched_branch_id'])==identity],
                        key=lambda r:r['dynamic_pressure_pa'])
        values=[r for r in values if abs(r['eigenvalue_real'])>1e-8]
        for a, b in zip(values, values[1:]):
            if (root_class(a) != 'ELASTIC_COMPLEX' or root_class(b) != 'ELASTIC_COMPLEX'
                    or b['branch_mac'] < .8 or not a['eigenvalue_real'] < -1e-8 < b['eigenvalue_real']
                    or b['eigenvalue_real'] <= 0):
                continue
            if not a['nastran_damping_g'] < 0 < b['nastran_damping_g']:
                raise ValueError('Growth rate and damping crossing disagree.')
            fraction = -a['eigenvalue_real'] / (b['eigenvalue_real']-a['eigenvalue_real'])
            candidates.append(dict(mach=identity[0], matched_branch_id=identity[1],
                                   q_lower_pa=a['dynamic_pressure_pa'], q_upper_pa=b['dynamic_pressure_pa'],
                                   q_f=a['dynamic_pressure_pa']+fraction*(b['dynamic_pressure_pa']-a['dynamic_pressure_pa']),
                                   f_f=a['frequency_hz']+fraction*(b['frequency_hz']-a['frequency_hz']),
                                   mode_f=a['dominant_mode'], second_mode_f=a['second_mode'],
                                   g_lower=a['nastran_damping_g'], g_upper=b['nastran_damping_g'],
                                   growth_lower=a['eigenvalue_real'], growth_upper=b['eigenvalue_real'],
                                   branch_mac=b['branch_mac']))
    return sorted(candidates, key=lambda c:c['q_f'])


def adaptive_search(solve, q_op, *, q_req=None, extensions=(2.,2.5), tolerance=.005, on_iteration=None,
                    required_factors=()):
    pressures = sorted(set([.5*q_op, q_op, 1.5*q_op, q_req or 1.5*q_op]
                           +[f*q_op for f in required_factors]))
    history, downward, ambiguous_count = [], [.25,.125], 0
    extensions = [f for f in extensions if f*q_op not in pressures]
    for iteration in range(24):
        rows, ambiguous = track_branches(solve(pressures))
        crossings = matched_crossings(rows)
        history.append(dict(iteration=iteration, points=len(pressures), q_min=min(pressures),
                            q_max=max(pressures), crossings=len(crossings), ambiguous_intervals=len(ambiguous)))
        if on_iteration:
            on_iteration(rows, history)
        if ambiguous:
            ambiguous_count += 1
            if ambiguous_count > 8:
                raise ValueError('Branch matching remains ambiguous after pressure refinement.')
            pressures = sorted(set(pressures + [(a+b)/2 for a,b in ambiguous]))
            continue
        lower = [r for r in rows if r['dynamic_pressure_pa']==min(pressures)
                 and root_class(r)=='ELASTIC_COMPLEX' and r['eigenvalue_real']>1e-8]
        if lower:
            if downward:
                pressures.append(downward.pop(0)*q_op)
                pressures.sort()
                continue
            return rows, None, history, 'UNSTABLE_BELOW_SEARCH_FLOOR'
        if crossings:
            first = crossings[0]
            if first['q_upper_pa']-first['q_lower_pa'] <= tolerance*q_op:
                return rows, first, history, 'BRACKETED_ELASTIC_FLUTTER'
            midpoint=(first['q_lower_pa']+first['q_upper_pa'])/2
            if midpoint in pressures:
                pressures.extend([(first['q_lower_pa']+midpoint)/2,(midpoint+first['q_upper_pa'])/2])
            else:
                pressures.append(midpoint)
            pressures.sort()
        elif extensions:
            pressures.append(extensions.pop(0)*q_op)
            pressures = sorted(set(pressures))
        else:
            return rows, None, history, 'RIGHT_CENSORED'
    raise ValueError('Adaptive pressure search exhausted its finite iteration budget.')


def k_coverage(rows, chord, machs, k_values):
    checks = []
    for row in rows:
        if row['root_type'] != 'oscillatory':
            continue
        expected = math.pi*row['frequency_hz']*chord/row['velocity_m_s']
        printed = row['reduced_frequency']
        agrees = abs(printed-expected) <= max(5.1e-5, 2e-4*abs(expected))
        covered = min(k_values) <= expected <= max(k_values) and any(abs(row['mach']-m)<1e-6 for m in machs)
        checks.append(dict(subcase=row['subcase'], branch=row['branch'], k_actual=expected,
                           k_printed=printed, k_min=min(k_values), k_max=max(k_values),
                           formula_status='PASS' if agrees else 'FAIL', coverage_status='PASS' if covered else 'FAIL'))
    return checks


def expanded_k(rows, chord, original):
    k = [math.pi*r['frequency_hz']*chord/r['velocity_m_s'] for r in rows
         if r['root_type']=='oscillatory' and r['frequency_hz']>0]
    lo, hi = min(min(original), min(k)/1.2), max(max(original), max(k)*1.2)
    return sorted(set(list(original)+np.geomspace(lo,hi,len(original)).tolist()))


def branch_diagnostics(rows):
    output = []
    for identity in sorted({(r['mach'],r['matched_branch_id']) for r in rows}):
        values = sorted([r for r in rows if (r['mach'],r['matched_branch_id'])==identity],
                        key=lambda r:r['dynamic_pressure_pa'])
        previous = None
        for row in values:
            item = {k:v for k,v in row.items() if k not in {'coefficients','modal_weights'}}
            item.update(delta_g='',delta_f_hz='',delta_lambda_real_per_s='',
                        dg_dq_per_pa='',df_dq_hz_per_pa='',d_lambda_real_dq='')
            if previous is not None:
                dq = row['dynamic_pressure_pa']-previous['dynamic_pressure_pa']
                df = row['frequency_hz']-previous['frequency_hz']
                dl = row['eigenvalue_real']-previous['eigenvalue_real']
                item.update(delta_f_hz=df,df_dq_hz_per_pa=df/dq,
                            delta_lambda_real_per_s=dl,d_lambda_real_dq=dl/dq)
                if row['nastran_damping_g'] is not None and previous['nastran_damping_g'] is not None:
                    dg = row['nastran_damping_g']-previous['nastran_damping_g']
                    item.update(delta_g=dg,dg_dq_per_pa=dg/dq)
            item['migration_status'] = 'NORMAL_MATCHED' if row['branch_mac'] >= .8 else 'MATCHING_AMBIGUOUS'
            if (previous is not None and item['delta_g'] != '' and abs(item['delta_g'])<1e-6
                    and abs(item['delta_f_hz']) < .001*max(1.,row['frequency_hz'])):
                item['migration_status'] = 'WEAK_AERO_RESPONSE'
            output.append(item)
            previous = row
    return output


def stability_summary(rows, q_op, q_req, crossing=None, *, valid=True, elastic_validation=False):
    def critical(q):
        values = [r for r in rows if abs(r['dynamic_pressure_pa']/q-1)<1e-8
                   and root_class(r)=='ELASTIC_COMPLEX']
        return max((r['nastran_damping_g'] for r in values), default='')
    real_growth = any(r['root_type']=='real' and r['eigenvalue_real']>0 for r in rows)
    unstable = any(root_class(r)=='ELASTIC_COMPLEX' and
                   (r['eigenvalue_real']>=0 or r['nastran_damping_g']>=0) for r in rows)
    g_op,g_req=critical(q_op),critical(q_req)
    complete = valid and g_op!='' and g_req!='' and all(r['branch_mac'] >= .8 for r in rows)
    lower_bound = max(r['dynamic_pressure_pa'] for r in rows) if complete and not unstable and not real_growth else ''
    elastic_real = any(root_class(r)=='ELASTIC_REAL' and r['eigenvalue_real']>0 for r in rows)
    mixed = [r for r in rows if root_class(r)=='MIXED_RIGID_ELASTIC']
    mixed_growth = any(r['eigenvalue_real']>0 for r in mixed)
    rigid = [r for r in rows if root_class(r) in {'RIGID_REAL','RIGID_COMPLEX'}]
    rigid_real = any(root_class(r)=='RIGID_REAL' and r['eigenvalue_real']>0 for r in rigid)
    rigid_complex = any(root_class(r)=='RIGID_COMPLEX' and r['eigenvalue_real']>0 for r in rigid)
    elastic_complete = (valid and elastic_validation and g_op!='' and g_req!=''
                        and all(r['branch_mac'] >= .8 for r in rows if root_class(r).startswith('ELASTIC')))
    def blockers(threshold):
        return (any(root_class(r,threshold)=='ELASTIC_REAL' and r['eigenvalue_real']>0 for r in rows),
                any(root_class(r,threshold)=='MIXED_RIGID_ELASTIC' and r['eigenvalue_real']>0 for r in rows),
                any(root_class(r,threshold)=='ELASTIC_COMPLEX' and r['eigenvalue_real']>0 for r in rows))
    threshold_sensitive = len({blockers(t) for t in (.95,.99,.999)}) != 1
    elastic_bound = (max(r['dynamic_pressure_pa'] for r in rows)
                     if elastic_complete and not (unstable or elastic_real or mixed_growth
                                                  or threshold_sensitive or crossing) else '')
    elastic_status = ('ELASTIC_REAL_INSTABILITY' if elastic_real else
                      'UNVERIFIED' if not elastic_complete or mixed_growth or threshold_sensitive else
                      'FOUND' if crossing else 'RIGHT_CENSORED' if elastic_bound else 'UNVERIFIED')
    rigid_status = ('REAL_ROOT_GROWTH_AND_OSCILLATORY_INSTABILITY' if rigid_real and rigid_complex else
                    'GROWING_REAL_ROOT' if rigid_real else 'OSCILLATORY_INSTABILITY' if rigid_complex else
                    'UNVERIFIED' if not valid or any(r['branch_mac']<.8 for r in rigid) else
                    'STABLE_SAMPLED' if rigid else 'NOT_INCLUDED')
    return dict(q_op=q_op,q_req=q_req,g_crit_at_qop=g_op,g_crit_at_qreq=g_req,
                q_f=crossing['q_f'] if crossing else '',f_f=crossing['f_f'] if crossing else '',
                mode_f=crossing['mode_f'] if crossing else '',qf_lower_bound=lower_bound if not crossing else '',
                maximum_tested_q=max(r['dynamic_pressure_pa'] for r in rows),
                real_root_growth=real_growth,
                 maximum_real_root_growth=max((r['eigenvalue_real'] for r in rows if r['root_type']=='real'),default=''),
                 elastic_flutter_status=elastic_status,rigid_body_status=rigid_status,
                 mixed_mode_flag=bool(mixed),mixed_mode_growth=mixed_growth,
                 participation_threshold_sensitive=threshold_sensitive,
                 qf_elastic_lower_bound=elastic_bound,
                 elastic_bound_scope='Finite sampled q points; not whole-aircraft or continuous-interval stability',
                status=('BRACKETED_ELASTIC_FLUTTER' if valid else 'CANDIDATE_NOT_VERIFIED') if crossing
                       else 'RIGHT_CENSORED' if lower_bound else 'UNVERIFIED_BOUND',
                lower_bound_scope='Finite sampled q points; not a proof of continuous-interval stability')


def write_branch_outputs(root, rows):
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    data = branch_diagnostics(rows)
    write_csv(path/'flutter_branch_migration.csv',data)
    write_csv(path/'flutter_nonelastic_roots.csv',
              [{k:v for k,v in r.items() if k not in {'coefficients','modal_weights'}}
                for r in rows if root_class(r).startswith('RIGID') or r['root_type']=='real'])
    write_csv(path/'flutter_root_participation.csv',data)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for variable, label, name in [('nastran_damping_g','Nastran g','flutter_g_q.png'),
                                  ('frequency_hz','Frequency (Hz)','flutter_f_q.png')]:
        fig, ax = plt.subplots(figsize=(10,6))
        for branch in sorted({r['matched_branch_id'] for r in data if root_class(r).startswith('ELASTIC')}):
            points = [r for r in data if r['matched_branch_id']==branch and r[variable] is not None]
            ax.plot([r['dynamic_pressure_pa']/1000 for r in points],[r[variable] for r in points],'.-',linewidth=.8)
        ax.set(xlabel='Dynamic pressure (kPa)',ylabel=label)
        ax.grid(True,alpha=.3)
        fig.tight_layout()
        fig.savefig(plot_path(path/name),dpi=150)
        plt.close(fig)


def damping_audit(model, *, require_zero=True):
    rows = []
    cases=model.case_control_deck.subcases if model.case_control_deck is not None else {}
    for sid, case in cases.items():
        for key in ('SDAMPING','SDAMP'):
            if key in case.params:
                rows.append(dict(source=f'SUBCASE {sid}', item=key, value=str(case.params[key]), nonzero=True))
    for name in ('G','KDAMP'):
        if name in model.params:
            value=model.params[name].values[0]
            rows.append(dict(source='PARAM',item=name,value=value,nonzero=name=='G' and value!=0))
    for material in model.materials.values():
        if hasattr(material,'ge'):
            rows.append(dict(source=f'MATERIAL {material.mid}',item='GE',value=material.ge,nonzero=material.ge!=0))
    for eid, element in model.elements.items():
        if element.type.startswith('CDAMP') or element.type=='CVISC':
            rows.append(dict(source=f'ELEMENT {eid}',item=element.type,value=str(element),nonzero=True))
    for sid, table in model.tables_sdamping.items():
        rows.append(dict(source=f'TABLE {sid}',item='TABDMP1',value=str(table),nonzero=bool(np.any(table.y!=0))))
    if not rows:
        rows.append(dict(source='MODEL',item='NO_STRUCTURAL_DAMPING',value=0,nonzero=False))
    for row in rows:
        row['status']='FAIL' if require_zero and row['nonzero'] else 'PASS'
    return rows
