"""Matched physical SOL145 subcases and native structural/control GAF export."""

import re
from pathlib import Path

import numpy as np

from Nastran import current_flutter as native
from Nastran.ase_elevator import box_geometry
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck


RHO_REF = .01801
EPOINT = 29000001


def name_for_mach(mach):
    return 'mach_'+f'{mach:.2f}'.replace('.', 'p')


def read_matrices(path):
    from pyNastran.op4.op4 import read_op4
    result = {}
    for name, item in read_op4(str(path), precision='double').items():
        value = item.data if hasattr(item, 'data') else item[1]
        result[name] = value.toarray() if hasattr(value, 'toarray') else np.asarray(value)
        native.require(np.isfinite(result[name]).all(), 'Nonfinite native matrix: '+name)
    return result


def downwash(source, controls, elevator_boxes):
    native.require(EPOINT not in source['model'].nodes, 'Control EPOINT conflicts with a structural GRID.')
    geometry = box_geometry(source['aero'])
    ids = sorted(geometry)
    selected = {int(row['box_id']) for row in elevator_boxes}
    native.require(len(ids) == 7296 and len(selected) == 256 and selected <= set(ids),
        'Current elevator/airframe box mapping is incomplete.')
    axis = np.asarray(controls['hinge_axis_basic'])
    origin = np.asarray(controls['hinge_origin_basic_m'])
    chord = source['aero'].aeros.cref
    d1, d2 = np.zeros((len(ids), 1)), np.zeros((len(ids), 1))
    for j, bid in enumerate(ids):
        if bid not in selected:
            continue
        g = geometry[bid]
        normal = -g['normal']  # MSC normal is opposite panel VTK connectivity.
        displacement = np.cross(axis, g['control_point']-origin)
        d1[j, 0] = -normal@np.cross(axis, [1., 0., 0.])*controls['effectiveness']
        d2[j, 0] = -normal@displacement/(.5*chord)*controls['effectiveness']
    native.require(np.linalg.norm(d1) > 0 and np.linalg.norm(d2) > 0,
        'Elevator geometric downwash is zero.')
    return dict(d1=d1, d2=d2, box_ids=ids)


def write_deck(directory, mach, states, ks, *, control=None, export_gaf=True):
    """One matched (rho, M, V) per subcase; a separate one-input export job."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=50, norm='MASS', shfscl=8.)
    for key, value in [('POST', -1), ('GRDPNT', 0), ('LMODES', 50), ('VREF', 1.)]:
        bulk.add_param(key, [value])
    if control:
        bulk.add_param('OPGEOM', [1])
    for start in range(0, len(ks), 8):
        bulk.add_mkaero1([mach], ks[start:start+8])
    points = {i: dict(p, subcase=i) for i, p in enumerate(states[:1] if control else states, 1)}
    cases = ['ECHO = NONE', 'RESVEC = NO']
    for sid, p in points.items():
        native.require(p['mach'] == mach and np.isclose(p['dynamic_pressure_pa'],
            .5*p['density_kg_m3']*p['velocity_m_s']**2, rtol=1e-10), 'Unpaired flight state.')
        offset = 23000+3*sid
        bulk.add_flfact(offset, [p['density_kg_m3']/RHO_REF])
        bulk.add_flfact(offset+1, [mach])
        bulk.add_flfact(offset+2, [-p['velocity_m_s']])
        flutter = bulk.add_flutter(25000+sid, 'PK', offset, offset+1, offset+2,
            nvalue=50, epsilon=1e-5)
        flutter.imethod = 'TCUB'
        cases += [f'SUBCASE {sid}', f'  LABEL = M {mach:.8g} Q {p["dynamic_pressure_pa"]:.12g} PA',
            '  METHOD = 1', f'  FMETHOD = {25000+sid}']
        if not control:
            cases += ['  SVECTOR(PLOT) = ALL', '  DISPLACEMENT(PLOT) = ALL']
    managed = [directory/'flutter_parameters.bdf', directory/'main_sol145.bdf']
    if control:
        managed.append(directory/'elevator_downwash.bdf')
    with preserve_identical_inputs(managed):
        write_bulk_include(bulk, directory/'flutter_parameters.bdf', size=16)
        extra = []
        if control:
            card = new_bulk_model()
            card.add_epoint(EPOINT)
            for label, key in [('D1JE', 'd1'), ('D2JE', 'd2')]:
                column = control[key]
                card.add_dmi(label, 2, 2, 2, len(column), 1, [1]*len(column),
                    list(range(1, len(column)+1)), column[:, 0].tolist())
            write_bulk_include(card, directory/'elevator_downwash.bdf', size=16, is_double=True)
            extra.append("INCLUDE 'elevator_downwash.bdf'")
        assignments = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM="+
            ('FORMATTED' if control else 'UNFORMATTED')]
        if export_gaf:
            assignments += [f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED"
                for i in range(1, len(ks)+1)]
        scale = native.cache_key_scale(ks)
        dmap = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
            f'IKBAR=NINT({scale:.1E}*KBAR) $', "ALTER 'SDR1.*QHH'",
            'TYPE PARM,,I,N,WIDEUNIT $', 'WIDEUNIT=100+CNTR $']
        if export_gaf:
            dmap += [('OUTPUT4 QHH,QKH,,,//0/WIDEUNIT/0//17 $' if control else
                'OUTPUT4 QHH,,,,//0/WIDEUNIT/0//17 $')]
        dmap += ["MESSAGE //'WIDE GAF'/CNTR/MACHNO/KBAR/IKBAR $",
            "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $", "ALTER 'sys108 = getsys'",
            'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $']
        if control:
            dmap += ['OUTPUT4 GDKI,GPIK,D1JE,D2JE,//0/90/0//17 $',
                "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $", 'OUTPUT4 EPHI,,,,//0/90/0//17 $',
                "MESSAGE //'WIDE CONTROL EXPORT COMPLETE - NO ROOT SCAN' $", 'EXIT $']
        dmap += ['ENDALTER', 'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
            f'IKBAR=NINT({scale:.1E}*KBAR) $', 'ENDALTER', 'DIAG 50']
        deck = write_case_control_deck(directory/'main_sol145.bdf', 145,
            f'MA37 wide Mach {mach:.8g} '+('control matrix export' if control else 'matched pressure scan'), [], cases,
            ["INCLUDE '../../structure.bdf'", "INCLUDE '../../aero_flutter.bdf'",
             "INCLUDE 'flutter_parameters.bdf'", *extra])
        text = deck.read_text(encoding='ascii').replace('SOL 145',
            '\n'.join(assignments+['SOL 145']+dmap), 1)
        deck.write_text(text, encoding='ascii')
    return points


def matrix_index(directory, mach, ks):
    text = (directory/'main_sol145.f06').read_text(errors='replace')
    trace = re.findall(r'\^\^\^WIDE GAF\s*(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)', text)
    native.require(len(trace) == len(ks), 'Incomplete or repeated native Mach/k matrix trace.')
    result, used = [], set()
    for count, m, k in trace:
        count, m, k = int(count), float(m), float(k)
        index = int(np.argmin(abs(np.asarray(ks)-k)))
        native.require(index not in used and abs(m-mach) <= 1e-7 and
            abs(ks[index]-k) <= 6e-7*ks[index], 'Native matrix Mach/k differs from written input.')
        used.add(index)
        path = directory/f'gaf_{count:03d}.op4'
        native.require(path.is_file() and path.stat().st_size, 'Missing GAF: '+str(path))
        result.append(dict(k_index=index, reduced_frequency=ks[index], mach=mach,
            native_counter=count, native_file=str(path), status='PASS'))
    return sorted(result, key=lambda r: r['k_index'])


def align_coordinates(rows, transform):
    for row in rows:
        if row['coefficients'] is None:
            continue
        c = transform@row['coefficients']
        c /= np.linalg.norm(c)
        weights = abs(c)**2
        order = np.argsort(weights)[::-1]
        row.update(coefficients=c, P_RB=float(weights[:6].sum()), P_EL=float(weights[6:].sum()),
            dominant_mode=int(order[0])+1, second_mode=int(order[1])+1,
            modal_weights=weights)


def structural_basis(directory, source, common=None):
    phi, mass, stiffness = native.read_native_basis(directory/'native_basis.op4', 50)
    native.require(mass.shape == stiffness.shape == (50, 50) and
        np.max(abs(mass-np.eye(50))) < 1e-5 and np.isfinite(stiffness).all(), 'Invalid 50-mode MASS basis.')
    normal = native.read_modal_eigenvalues_f06(directory/'main_sol145.f06')
    native.require(list(normal) == list(range(1, 51)) and np.allclose(np.diag(stiffness),
        [normal[i]['eigenvalue'] for i in range(1, 51)], rtol=2e-6, atol=1e-6), 'Modal stiffness mismatch.')
    expected = source['native_mass']
    actual = native.native_mass_properties_f06(directory/'main_sol145.f06')
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        native.require(np.allclose(actual[key], expected[key], rtol=2e-6, atol=2e-6),
            'Native mass convention mismatch: '+key)
    transform, residual = native.align_basis(phi if common is None else common, phi, 50)
    return phi, transform, residual


def structural_gaf(directory, mach, ks, transform):
    inverse = np.linalg.inv(transform)
    index = matrix_index(directory, mach, ks)
    q = []
    for row in index:
        matrix = read_matrices(row['native_file'])['QHH']
        native.require(matrix.shape == (50, 50), 'Structural QHH must have 50 coordinates.')
        q.append(inverse.T@matrix@inverse)
    return np.stack(q), index


def control_gaf(directory, mach, ks, common, baseline, expected, *, reference_stiffness=None):
    """Remove the one massless input coordinate before aligning physical modes."""
    data = read_matrices(directory/'native_basis.op4')
    native.require({'MHH', 'KHH', 'PHDH', 'GDKI', 'GPIK', 'D1JE', 'D2JE', 'EPHI'} <= set(data),
        'Missing native control projection matrices.')
    ephi, ph = data['EPHI'], data['PHDH']
    native.require(ephi.shape == (1, 51) and np.allclose(ephi, np.eye(1, 51, 50), atol=1e-12),
        'Ambiguous native EPOINT/modal input mapping.')
    native.require(data['MHH'].shape == (51, 51) and np.max(abs(data['MHH'][-1])) < 1e-12
        and np.max(abs(data['KHH'][-1])) < 1e-12, 'Control input has artificial mass/stiffness.')
    extra = np.flatnonzero(abs(ph[:, -1]) > 1e-10)
    native.require(len(extra) == 1, 'Ambiguous EPOINT physical row.')
    physical = np.delete(ph[:, :50], extra, axis=0)
    physical = physical[np.linspace(0, len(physical)-1, min(6000, len(physical)), dtype=int)]
    transform, residual = native.align_basis(common, physical, 50)
    native.require(np.linalg.norm(transform.T@data['MHH'][:50, :50]@transform-np.eye(50)) < 1e-3,
        'Control export changed the MASS basis.')
    for label, key in [('D1JE', 'd1'), ('D2JE', 'd2')]:
        native.require(data[label].shape == expected[key].shape and
            np.allclose(data[label], expected[key], rtol=1e-9, atol=1e-12), 'Native downwash readback differs: '+label)
    native.require(data['GDKI'].shape[1] == 50 and data['GPIK'].shape[0] == 50,
        'Aerodynamic projection does not use the 50 physical modes.')
    inverse = np.linalg.inv(transform)
    stiffness_error = None
    if reference_stiffness is not None:
        stiffness_error = float(np.linalg.norm(inverse.T@data['KHH'][:50,:50]@inverse-reference_stiffness)
                                /max(np.linalg.norm(reference_stiffness),1e-30))
        native.require(stiffness_error <= 1e-5, 'Control export changed the structural modal stiffness.')
    index, columns, errors = matrix_index(directory, mach, ks), [], []
    for i, row in enumerate(index):
        q = read_matrices(row['native_file'])['QHH']
        native.require(q.shape == (51, 51) and np.max(abs(q[-1])) < 1e-12,
            'Invalid native control GAF or closed control equation.')
        block = inverse.T@q[:50, :50]@inverse
        error = float(np.linalg.norm(block-baseline[i])/max(np.linalg.norm(baseline[i]), 1e-30))
        native.require(error <= 1e-6, 'Adding the input coordinate changed structural GAF: '+str(error))
        columns.append(inverse.T@q[:50, -1])
        errors.append(error)
    column = np.stack(columns)
    native.require(np.linalg.norm(column[:, 6:]) > 1e-10, 'Native elastic elevator control force is zero.')
    projection = dict(aero_phi=data['GDKI']@inverse, force_projection=inverse.T@data['GPIK'],
        D1JE=data['D1JE'], D2JE=data['D2JE'], box_ids=np.array(expected['box_ids']))
    return column, projection, index, dict(status='PASS', basis_alignment_residual=residual,
        structural_gaf_relative_error_max=max(errors), stiffness_relative_error=stiffness_error,
        epoint_count=1, input_units='rad',
        normalization='Q per unit dynamic pressure; D2JE uses half reference chord')
