"""Read native static aerodynamic loads without mixing inertia or re-trim states."""
from Nastran.output_layout import result_path

from Nastran.output_layout import open_result, read_result_text

import csv
import math
import re
from pathlib import Path

from Nastran.trim_diagnostics import AXES, FLOAT, monitor_loads


def print_half_width(value):
    mantissa, exponent = re.split('[EDed]', value) if re.search('[EDed]', value) else (value, '0')
    decimals = len(mantissa.partition('.')[2])
    return .5 * 10.**(int(exponent) - decimals)


def aerodynamic_coefficients(text):
    """The aerodynamic-only table reports rigid load plus a restrained increment."""
    title = 'AERODYNAMIC MONITOR POINT TOTAL VEHICLE COEFFICIENTS:'
    if text.count(title) != 1:
        raise ValueError('Expected one native aerodynamic coefficient table / flight state.')
    block = text.split(title, 1)[1]
    rows = []
    for line in block.splitlines():
        fields = line.split()
        if not fields or fields[0] not in {'BODY', 'WIND'}:
            if len(rows) == 12:
                break
            continue
        if len(fields) != 8:
            raise ValueError(f'Incomplete native coefficient row: {line}')
        system, axis, rigid, increment, inertial, applied, applied_increment, elastic = fields
        if inertial != 'N/A' or applied != 'N/A' or float(applied_increment.replace('D','E')) != 0.:
            raise ValueError('The aerodynamic-only decomposition contains an unexpected applied load.')
        values = [float(v.replace('D', 'E')) for v in (rigid, increment, elastic)]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Non-finite native aerodynamic coefficient.')
        residual = values[0] + values[1] - values[2]
        bound = sum(print_half_width(v) for v in (rigid, increment, elastic))
        if abs(residual) > 1.01 * bound:
            raise ValueError(f'Rigid plus increment does not equal elastic total for {system} {axis}.')
        rows.append(dict(coordinate_system=system, coefficient=axis,
                         rigid=values[0], elastic_increment=values[1], elastic_total=values[2],
                         rigid_raw=rigid, elastic_increment_raw=increment, elastic_total_raw=elastic,
                         sum_residual=residual, sum_print_bound=bound))
    expected = {('BODY', a) for a in AXES} | {('WIND', a) for a in
                ('CD', 'CY-WIND', 'CL', 'CM-ROLL', 'CM-PITCH', 'CM-YAW')}
    if {(r['coordinate_system'], r['coefficient']) for r in rows} != expected or len(rows) != 12:
        raise ValueError('Missing or duplicated native aerodynamic coefficient rows.')
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def dimensional_print_width(value):
    return .51*10.**(math.floor(math.log10(abs(value)))-6) if value else .5e-6


def extract_aerodynamic_results(f06_path, aero_path, flight, output_dir, *, native_alpha_rad=None,
                                native_alpha_half_width_rad=0.):
    """Cross-check the native coefficient and MONPNT1 dimensional tables."""
    from pyNastran.bdf.bdf import BDF

    output_dir = Path(output_dir)
    text = read_result_text(Path(f06_path), encoding='utf-8', errors='replace')
    if 'END OF JOB' not in text or 'FATAL' in text.upper():
        raise ValueError('Only a normally completed native result can be extracted.')
    model = BDF(debug=False)
    model.read_bdf(str(aero_path), punch=True, xref=False)
    ref = model.aeros
    if ref is None:
        raise ValueError('Missing native AEROS reference quantities.')
    cref, bref, sref = ref.cref, ref.bref, ref.sref
    reference_origin = model.coords[ref.rcsid].e1 if ref.rcsid else (0., 0., 0.)
    # Use the actual native TRIM value; its small-field decimal rounding is retained.
    trim_model = BDF(debug=False)
    trim_model.read_bdf(str(Path(aero_path).parent/'caero_trim.bdf'), punch=True, xref=False)
    if len(trim_model.trims) != 1:
        raise ValueError('Expected exactly one native TRIM flight state.')
    native_trim = next(iter(trim_model.trims.values()))
    q = native_trim.q
    scale = [q*sref]*3 + [q*sref*bref, q*sref*cref, q*sref*bref]
    coefficients = aerodynamic_coefficients(text)
    monitors = monitor_loads(text)
    if 'TOTAL' not in monitors:
        raise ValueError('Missing TOTAL aerodynamic MONPNT1 output.')
    components = {m.name: m.label.strip() for m in model.monitor_points}
    if not set(components).issubset(monitors) or set(monitors)-set(components)-{'AEROSG2D'}:
        raise ValueError('Native component monitor coverage is incomplete.')
    # AEROSG2D is Nastran's internal reference monitor, not another lifting surface.
    monitors = {name: monitors[name] for name in components}
    loads, checks = [], []
    for name, values in monitors.items():
        for i, axis in enumerate(('FX', 'FY', 'FZ', 'MX', 'MY', 'MZ')):
            loads.append(dict(monitor=name, component=components[name], coordinate_system='BASIC',
                quantity=axis, units='N' if i < 3 else 'N m', rigid=float(values[i,0]),
                elastic_total=float(values[i,1]), elastic_increment=float(values[i,1]-values[i,0]),
                reference_x_m=float(reference_origin[0]), reference_y_m=float(reference_origin[1]),
                reference_z_m=float(reference_origin[2]),
                native_table='RIGID AIR / ELASTIC REST.', source_f06=str(Path(f06_path).resolve())))
    lookup = {(r['coordinate_system'], r['coefficient']): r for r in coefficients}
    signs = (-1., 1., -1., -1., 1., -1.)
    for i, axis in enumerate(AXES):
        row = lookup['BODY', axis]
        for key, col in [('rigid', 0), ('elastic_total', 1)]:
            expected = signs[i] * monitors['TOTAL'][i, col]
            actual = row[key]*scale[i]
            # Both tables print six decimal places in scientific notation.
            dimensional_bound = dimensional_print_width(expected)
            print_bound = 1.02*(print_half_width(row[key+'_raw'])*scale[i] + dimensional_bound)
            # Near-balanced moments subtract large component loads. Allow float64
            # algebraic summation roundoff separately from their final print spacing.
            absolute_sum = sum(abs(values[i,col]) for name, values in monitors.items() if name != 'TOTAL')
            operations = len(monitors)-1 + 5
            eps = math.ulp(1.)
            roundoff = operations*eps/(1.-operations*eps)*absolute_sum
            bound = print_bound + roundoff
            checks.append(dict(check=f'coefficient_to_monitor_{axis}_{key}', residual=actual-expected,
                               printing_limit=print_bound, floating_roundoff_allowance=roundoff,
                               limit=bound, status='PASS' if abs(actual-expected) <= bound else 'FAIL'))
    fixed = dict(zip(native_trim.labels, native_trim.uxs))
    alpha = fixed.get('ANGLEA', native_alpha_rad)
    if alpha is None or not math.isfinite(float(alpha)):
        raise ValueError('The actual native ANGLEA is required when it is free in TRIM.')
    alpha = float(alpha)
    if not math.isfinite(native_alpha_half_width_rad) or native_alpha_half_width_rad < 0:
        raise ValueError('The native ANGLEA print half-width must be finite and nonnegative.')
    for key in ('rigid', 'elastic_increment', 'elastic_total'):
        for target, a, b, ca, cb in [('CD', 'CX', 'CZ', -math.cos(alpha), -math.sin(alpha)),
                                    ('CL', 'CX', 'CZ', math.sin(alpha), -math.cos(alpha)),
                                    ('CM-ROLL', 'CMX', 'CMZ', -math.cos(alpha), -math.sin(alpha)),
                                    ('CM-YAW', 'CMX', 'CMZ', math.sin(alpha), -math.cos(alpha))]:
            actual = lookup['WIND', target][key]
            expected = ca*lookup['BODY', a][key] + cb*lookup['BODY', b][key]
            bound = 1.02*(print_half_width(lookup['WIND', target][key+'_raw'])
                    + abs(ca)*print_half_width(lookup['BODY', a][key+'_raw'])
                    + abs(cb)*print_half_width(lookup['BODY', b][key+'_raw']))
            # A free ANGLEA is printed in the F06, so its precision must also
            # be propagated into the BODY-to-WIND rotation comparison.
            angle_bound = native_alpha_half_width_rad*(abs(lookup['BODY', a][key])
                                                      + abs(lookup['BODY', b][key]))
            bound += angle_bound
            checks.append(dict(check=f'body_to_wind_{target}_{key}', residual=actual-expected,
                               angle_print_bound=angle_bound, limit=bound,
                               status='PASS' if abs(actual-expected) <= bound else 'FAIL'))
    for row in coefficients:
        row.update(q_Pa=q, requested_q_Pa=flight['dynamic_pressure_Pa'],
                   native_angle_of_attack_rad=alpha, reference_area_m2=sref, reference_chord_m=cref,
                   reference_span_m=bref, source_f06=str(Path(f06_path).resolve()),
                   reference_x_m=float(reference_origin[0]), reference_y_m=float(reference_origin[1]),
                   reference_z_m=float(reference_origin[2]),
                   comparison_state='SAME_ELASTIC_TRIM_ANGLE_AND_CONTROL_SETTING')
        axis = row['coefficient']
        factor = q*sref*(cref if axis in {'CMY', 'CM-PITCH'} else bref if axis.startswith('CM') else 1.)
        row.update(dimensional_rigid=row['rigid']*factor,
                   dimensional_elastic_increment=row['elastic_increment']*factor,
                   dimensional_elastic_total=row['elastic_total']*factor,
                   dimensional_units='N m' if axis.startswith('CM') else 'N')
    for i, axis in enumerate(AXES):
        for col, state in enumerate(('rigid', 'elastic')):
            total = monitors['TOTAL'][i, col]
            summed = sum(values[i,col] for name, values in monitors.items() if name != 'TOTAL')
            bound = 1.02*(dimensional_print_width(total) + sum(dimensional_print_width(values[i,col])
                for name, values in monitors.items() if name != 'TOTAL'))
            checks.append(dict(check=f'component_sum_{axis}_{state}', residual=summed-total,
                               limit=bound, status='PASS' if abs(summed-total) <= bound else 'FAIL'))
    write_csv(output_dir/'sol144_aerodynamic_coefficients.csv', coefficients)
    write_csv(output_dir/'sol144_aerodynamic_forces.csv', loads)
    write_csv(output_dir/'sol144_extraction_validation.csv', checks)
    if any(r['status'] != 'PASS' for r in checks):
        raise ValueError('Native force/coefficient cross-check failed; see extraction validation CSV.')
    return coefficients, loads, checks
