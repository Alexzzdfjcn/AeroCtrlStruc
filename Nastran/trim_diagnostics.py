"""Audit trim balance using integrated airloads, not normalized coefficients."""
from Nastran.output_layout import result_path

from Nastran.output_layout import open_result, read_result_text

import csv
import re
from pathlib import Path

import numpy as np


FLOAT = r'[+-]?\d+(?:\.\d*)?(?:[ED][+-]?\d+)'
AXES = ('CX', 'CY', 'CZ', 'CMX', 'CMY', 'CMZ')
DERIVATIVE_COLUMNS = ('rigid_unsplined', 'rigid_splined', 'elastic_restrained',
                      'elastic_unrestrained', 'inertial_restrained', 'inertial_unrestrained')


def write_rows(path, rows):
    with open_result(path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def monitor_loads(text):
    blocks = list(re.finditer(r'MONITOR POINT NAME\s*=\s*(\w+)', text))
    monitors = {}
    for i, match in enumerate(blocks):
        block = text[match.end():blocks[i+1].start() if i+1 < len(blocks) else match.end()+3000]
        axes = {}
        for line in block.splitlines():
            values = re.match(r'^\s*(CX|CY|CZ|CMX|CMY|CMZ)\s+(.*)$', line)
            if values:
                numbers = re.findall(FLOAT, values[2])
                if len(numbers) >= 2:
                    axes[values[1]] = [float(v.replace('D', 'E')) for v in numbers[:2]]
                if len(axes) == 6:
                    break
        if len(axes) == 6:
            monitors[match[1]] = np.asarray([axes[a] for a in AXES])
    return monitors


def stability_derivatives(text):
    active, label = False, None
    rows = []
    seen = set()
    for line in text.splitlines():
        compact = ''.join(line.split())
        if 'TRIMVARIABLE' in compact and 'COEFFICIENT' in compact and 'RIGID' in compact:
            active = True
            continue
        if any(word in compact for word in ('HINGEMOMENT', 'INTERMEDIATEMATRIX',
                                            'AEROSTATICDATARECOVERY')):
            active = False
        if not active:
            continue
        match = re.match(r'^\s*(?:(ANGLEA|ELEV|PITCH|URDD3|URDD5|REF\.\s*COEFF\.)\s+)?'
                         r'(CX|CY|CZ|CMX|CMY|CMZ)\s+(.*)$', line)
        if not match:
            continue
        if match[1]:
            label = match[1]
        numbers = re.findall(FLOAT, match[3])
        if label not in {'ANGLEA','ELEV','PITCH','URDD3','URDD5'} or len(numbers) != 6:
            continue
        key = label, match[2]
        if key in seen:
            raise ValueError(f'Duplicate stability derivative {key}; expected one flight condition.')
        seen.add(key)
        values = [float(n.replace('D','E')) for n in numbers]
        if not all(np.isfinite(values)):
            raise ValueError(f'Non-finite stability derivative {key}.')
        rows.append(dict(variable=label, coefficient=match[2],
                         units='per_rad' if label in {'ANGLEA','ELEV'} else 'per_input_unit',
                         **dict(zip(DERIVATIVE_COLUMNS, values))))
    return rows


def control_derivatives(text):
    return [dict(control=row['variable'], coefficient=row['coefficient'],
                 **{f'{column}_derivative_per_rad':row[column] for column in DERIVATIVE_COLUMNS},
                 source='F06 stability/control derivative table')
            for row in stability_derivatives(text) if row['variable'] == 'ELEV']


def numerical_stability(text, config):
    """Separate physical factorization failures from Ritz independence filtering."""
    iterations = []
    pattern = re.compile(r'(\d+)\s+ITERATIONS\s+USED FOR MATRIX\s+(\w+)\s+'
                         r'MAXIMUM LOAD EPSILON IS\s+(' + FLOAT + ')')
    for match in pattern.finditer(text):
        iterations.append((match[2], int(match[1]), float(match[3].replace('D', 'E'))))
    if not iterations:
        # Older message layout prints the iteration count and epsilon on separate lines.
        pattern = re.compile(r'REQUIRED\s+(\d+)\s+ITERATIONS FOR LOAD\s+(\w+).*?'
                             r'EPSILON FOR THE LAST ITERATION IS\s+(' + FLOAT + ')', re.S)
        iterations = [(m[2], int(m[1]), float(m[3].replace('D', 'E')))
                      for m in pattern.finditer(text)]
    explicit_iter = getattr(config, 'sol144_aesmeth', None) == 'ITER'
    max_iterations = getattr(config, 'sol144_aesmaxit', None) or 15
    epsilon_limit = getattr(config, 'sol144_load_epsilon_limit', 1e-6)
    residual_ok = bool(iterations) and all(np.isfinite(eps) and abs(eps) <= epsilon_limit
                                          and count <= max_iterations
                                          for _, count, eps in iterations)
    warnings = []
    for match in re.finditer(r'\*{3}\s+(USER|SYSTEM) WARNING MESSAGE\s+(\d+)\s*\(([^\n]*)\)', text):
        kind, code, module = match.groups()
        before = text[max(0, match.start()-1200):match.start()]
        after = text[match.end():match.end()+900]
        prior_matrices = re.findall(r'DATA BLOCK\s+(\w+)', before)
        following_matrix = re.search(r'DECOMPOSITION OF DATA BLOCK\s+(\w+)', after)
        matrix = (following_matrix[1] if code == '6731' and following_matrix
                  else (prior_matrices[-1] if prior_matrices else 'UNKNOWN'))
        if code in {'6731', '7839'}:
            is_filter = matrix == 'KSQYY' and not explicit_iter
            classification = 'RITZ_BASIS_FILTER' if is_filter else 'PHYSICAL_MATRIX_FACTOR_FAILURE'
            status = 'RISK' if is_filter and residual_ok else 'FAIL'
        elif code == '9132':
            classification = 'RIGID_BODY_PROJECTION_FALLBACK'
            status = 'FAIL' if explicit_iter else 'RISK'
        elif code == '9065':
            classification, status = 'STATIC_AEROELASTIC_RESIDUAL_FAILURE', 'FAIL'
        else:
            classification, status = 'REVIEW_REQUIRED', 'RISK'
        warnings.append(dict(type=kind, code=code, module=module, matrix=matrix,
                             classification=classification, status=status,
                             context=text[match.start():match.end()+500].replace('\n', ' ')))
    checks = []
    if explicit_iter or iterations:
        checks.append(dict(check='static_aeroelastic_equation_residual',
                           value=max((abs(e) for _, _, e in iterations), default='MISSING'),
                            limit=epsilon_limit, status='PASS' if residual_ok else 'FAIL'))
    checks.append(dict(check='solver_numerical_conditioning',
                       value=';'.join(sorted({w['code'] for w in warnings})) or 'NONE',
                       limit='no physical matrix or unconverged solve errors',
                       status='FAIL' if any(w['status']=='FAIL' for w in warnings)
                       else ('RISK' if warnings else 'PASS')))
    metrics = [dict(matrix=rhs, metric='final_load_epsilon', value=eps,
                    iterations=count, limit=epsilon_limit,
                    status='PASS' if np.isfinite(eps) and abs(eps)<=epsilon_limit and count<=max_iterations else 'FAIL')
               for rhs, count, eps in iterations]
    for match in re.finditer(r'DECOMPOSITION OF\s+(\w+)\s+YIELDS.*?RATIO OF\s+(' + FLOAT + ')', text):
        metrics.append(dict(matrix=match[1], metric='matrix_to_factor_diagonal_ratio',
                            value=float(match[2]), iterations='', limit='', status='RECORDED'))
    support = re.search(r'SUPPORTED BY THE SUPDOF PARAMETER:\s*([^\n]+)', text)
    if support:
        actual = support[1].strip()
        passed = set(re.findall(r'T[XYZ]|M[XYZ]', actual)) == {'TZ', 'MY'}
        metrics.append(dict(matrix='PRBDOFS', metric='supported_rigid_dofs', value=actual,
                            iterations='', limit='TZ, MY', status='PASS' if passed else 'FAIL'))
        if getattr(config, 'trim_control_surface', '') == 'single_component':
            checks.append(dict(check='supported_rigid_dofs', value=actual, limit='TZ, MY',
                               status='PASS' if passed else 'FAIL'))
    elif explicit_iter and getattr(config, 'trim_control_surface', '') == 'single_component':
        checks.append(dict(check='supported_rigid_dofs', value='MISSING', limit='TZ, MY', status='FAIL'))
    if getattr(config, 'sol144_iter_parameter_override', False):
        controls = re.findall(r'MA37 ITER SETTINGS: MAXIT\s+(\d+)\s+TOL\s*(' + FLOAT + ')', text)
        effective = bool(controls) and all(int(count) == max_iterations
                    and np.isclose(float(tol), config.sol144_aestol, rtol=1e-6, atol=0.)
                    for count, tol in controls)
        checks.append(dict(check='effective_iteration_controls', value=controls or 'MISSING',
                           limit=f'{max_iterations}, {config.sol144_aestol}',
                           status='PASS' if effective else 'FAIL'))
        for count, tol in controls:
            metrics.append(dict(matrix='AEFBS', metric='effective_iteration_tolerance',
                                value=float(tol), iterations=int(count), limit=config.sol144_aestol,
                                status='PASS' if effective else 'FAIL'))
        trace = re.findall(r'AT ITERATION\s+(\d+)\s+MAX\. ERROR IS\s*(' + FLOAT + ')', text)
        relative = float(trace[-1][1]) if trace else None
        passed = relative is not None and np.isfinite(relative) and abs(relative) <= config.sol144_aestol * 1.000001
        checks.append(dict(check='requested_iteration_tolerance', value=relative if trace else 'MISSING',
                           limit=config.sol144_aestol, status='PASS' if passed else 'FAIL'))
        metrics.append(dict(matrix='AEFBS', metric='final_relative_equation_residual',
                            value=relative if trace else 'MISSING', iterations=trace[-1][0] if trace else '',
                            limit=config.sol144_aestol, status='PASS' if passed else 'FAIL'))
    return warnings, checks, metrics


def write_numerical_audit(f06_path, config):
    text = read_result_text(Path(f06_path), encoding='utf-8', errors='replace')
    warnings, checks, metrics = numerical_stability(text, config)
    root = config.diagnostics_dir_path
    outputs = {
        'solver_warning_summary_csv': write_rows(root/'solver_warning_summary.csv', warnings or [
            dict(type='NONE', code='', module='', matrix='', classification='NONE', status='PASS', context='')]),
        'trim_numerical_stability_csv': write_rows(root/'trim_numerical_stability.csv', metrics or [
            dict(matrix='', metric='iteration_residual', value='NOT_PRINTED', iterations='', limit='', status='NOT_AVAILABLE')]),
        'trim_numerical_acceptance_csv': write_rows(root/'trim_numerical_acceptance.csv', checks),
    }
    return outputs, checks


def write_trim_audit(f06_path, caero, config, *, actual_mass_kg=None, save_details=True):
    text = read_result_text(Path(f06_path), encoding='utf-8', errors='replace')
    root = config.diagnostics_dir_path
    outputs = {}
    monitors = monitor_loads(text)
    checks = []
    loads = []
    for name, component in caero.monitor_components.items():
        if name not in monitors:
            continue
        values = monitors[name]
        loads.append(dict(component=component, **{axis: values[i,1] for i,axis in enumerate(AXES)},
                          reference_x=caero.aeros_reference_origin[0],
                          reference_y=caero.aeros_reference_origin[1],
                          reference_z=caero.aeros_reference_origin[2]))
    if loads and save_details:
        outputs['trim_component_loads_csv'] = write_rows(root/'trim_component_loads.csv', loads)
    if actual_mass_kg is None:
        mass_kg = config.mass_cases[config.active_mass_case].target_total_mass_kg
        mass_source = 'CONFIGURED_MASS_CASE'
    else:
        mass_kg = float(actual_mass_kg)
        mass_source = 'ACTUAL_STRUCTURAL_MASS'
    if not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError('Trim balance requires a finite positive mass.')
    weight = mass_kg * 9.80665
    with open_result(root/'trim_solution_summary.csv', encoding='utf-8', newline='') as f:
        trim_rows = {row['label']: row for row in csv.DictReader(f)}
    fixed_alpha = getattr(config, 'trim_case_type', '') == 'fixed_alpha_pitch_trim'
    if fixed_alpha and ('URDD3' not in trim_rows or trim_rows['URDD3'].get('state') != 'FREE'):
        raise ValueError('Fixed-alpha trim requires a solved FREE URDD3 load factor.')
    load_factor = float(trim_rows['URDD3']['normal_load_factor']) if 'URDD3' in trim_rows else 1.
    required_force = load_factor * weight
    if 'TOTAL' in monitors:
        values = monitors['TOTAL']
        fz, my = values[2,1], values[4,1]
        force_residual = abs(fz-required_force)/max(abs(required_force), weight * 1e-6)
        moment_residual = abs(my)/(weight*caero.aeros_reference_values[0])
        row = {'aerodynamic_FZ_N': fz, 'normal_load_factor': load_factor,
               'mass_kg': mass_kg, 'mass_source': mass_source,
               'required_upward_force_N': required_force,
               'required_inertial_FZ_N': -required_force,
               'aerodynamic_My_Nm_at_CG': my, 'force_residual_ratio': force_residual,
               'pitch_residual_ratio': moment_residual, 'upward_force': fz > 0,
               'status': 'PASS' if force_residual <= .01 and moment_residual <= .01 else 'FAIL'}
        if save_details:
            outputs['trim_moment_balance_csv'] = write_rows(root/'trim_moment_balance.csv', [row])
        if not save_details:
            outputs['balance'] = row
        checks.append({'check': 'fixed_alpha_force_and_pitch_balance' if fixed_alpha else '1g_force_and_pitch_balance', 'value': max(force_residual,moment_residual),
                       'limit': .01, 'status': row['status']})
    else:
        checks.append({'check': 'integrated_load_output', 'value': 'MISSING', 'limit': 'required', 'status':'FAIL'})
    checks.append({'check':'component_monitor_coverage', 'value':len(loads),
                   'limit':len(caero.monitor_components),
                   'status':'PASS' if caero.monitor_components and len(loads)==len(caero.monitor_components) else 'FAIL'})
    by_name = {row['component']:row for row in loads}
    for left,right in (('l_wing','r_wing'),('l_m_wing','r_m_wing'),
                       ('l_aileron','r_aileron'),('l_tail','r_tail')):
        if left not in by_name or right not in by_name:
            continue
        a,b = by_name[left]['CZ'],by_name[right]['CZ']
        residual = abs(a-b)/max(abs(a),abs(b),1.)
        checks.append({'check':f'symmetric_load_{left}', 'value':residual, 'limit':.02,
                       'status':'PASS' if residual<=.02 else 'FAIL'})
    trim = {label:float(row['value_deg']) for label,row in trim_rows.items() if row['value_deg']}
    if fixed_alpha:
        passed = (trim_rows['ANGLEA'].get('state') == 'FIXED'
                  and abs(trim['ANGLEA']-config.trim_angle_of_attack_deg) <= 1e-5
                  and trim_rows['ELEV'].get('state') == 'FREE')
        checks.append(dict(check='fixed_alpha_trim_variables', value=trim['ANGLEA'],
                           limit=config.trim_angle_of_attack_deg, status='PASS' if passed else 'FAIL'))
    for label,limit in (('ELEV',config.control_surface_trim_angle_limit_deg),('ANGLEA',10.)):
        value = abs(trim[label])
        checks.append({'check': 'control_authority' if label=='ELEV' else 'small_disturbance_range',
                       'value':value,'limit':limit,
                       'status':'PASS' if value<=limit+1e-6 else ('FAIL' if label=='ELEV' else 'RISK')})
    derivatives = control_derivatives(text)
    if derivatives and save_details:
        outputs['trim_derivatives_csv'] = write_rows(root/'trim_derivatives.csv', derivatives)
    all_derivatives = stability_derivatives(text)
    if all_derivatives and save_details:
        outputs['trim_stability_derivatives_csv'] = write_rows(
            root/'trim_stability_derivatives.csv', all_derivatives)
    if save_details:
        numerical_outputs, numerical_checks = write_numerical_audit(f06_path, config)
    else:
        warnings, numerical_checks, metrics = numerical_stability(text, config)
        numerical_outputs = {}
        outputs['numerical_status'] = numerical_checks
    outputs.update(numerical_outputs)
    checks.extend(numerical_checks)
    if save_details:
        outputs['trim_acceptance_csv'] = write_rows(root/'trim_acceptance.csv', checks)
    if not save_details:
        outputs['checks'] = checks
    return outputs
