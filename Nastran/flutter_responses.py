"""Elastic flutter responses and censored-data-safe optimization exports."""

from __future__ import annotations

from Nastran.output_layout import read_result_text, result_is_file

import hashlib
import json
import math
from pathlib import Path

from Nastran.flutter_search import root_class


RESPONSE_FACTORS = (1., 1.5, 2., 2.5)
METHODS = {'dlm', 'zona51', 'mach1_plus', 'piston_theory'}
TRAINING_FIELDS = ['design_id','mach','aero_method','q_factor','dynamic_pressure_pa','response','g_crit',
    'primary_response','q_f','qf_elastic_lower_bound','elastic_flutter_status','rigid_body_status',
    'mesh_level','mesh_quality','mesh_response_convergence','validity','status']


def aero_method(settings, mach):
    matches = []
    for key, method in settings.aero_method_by_mach.items():
        value = float(key)
        if not math.isfinite(value) or value <= 0 or method not in METHODS:
            raise ValueError('Invalid aero_method_by_mach entry.')
        if abs(value-mach) < 1e-8:
            matches.append(method)
    if len(matches) > 1:
        raise ValueError('Ambiguous Mach keys in aero_method_by_mach.')
    return matches[0] if matches else 'dlm'


def require_aero_method(settings, mach):
    method = aero_method(settings, mach)
    if method != 'dlm':
        raise NotImplementedError(f'NOT_IMPLEMENTED: {method} at Mach {mach:g}; no DLM fallback.')
    return method


def critical_responses(rows, q_op):
    values = []
    for factor in RESPONSE_FACTORS:
        roots = [r for r in rows if abs(r['dynamic_pressure_pa']/(factor*q_op)-1) < 1e-8
                 and root_class(r) == 'ELASTIC_COMPLEX'
                 and math.isfinite(r['nastran_damping_g'])]
        peak = max(roots, key=lambda r: r['nastran_damping_g']) if roots else None
        values.append(dict(q_factor=factor, dynamic_pressure_pa=factor*q_op,
            g_crit=peak['nastran_damping_g'] if peak else '',
            frequency_hz=peak['frequency_hz'] if peak else '',
            branch=peak.get('matched_branch_id', peak.get('branch', '')) if peak else '',
            dominant_mode=peak['dominant_mode'] if peak else '',
            status='PASS' if peak else 'MISSING_ACTUAL_POINT'))
    return values


def response_columns(values):
    return {f"g_crit_{v['q_factor']:.1f}".replace('.', '_'): v['g_crit'] for v in values}


def verification_inputs(settings, hashes, geometry_signature, mode_count=50):
    return dict(structure_sha256=hashes['structure_model_modal.bdf'],
                coupling_sha256=hashes['surface_beam_modal_coupling.bdf'],
                medium_aero_sha256=hashes['caero_flutter_model.bdf'],
                geometry_signature=geometry_signature, mode_count=mode_count,
                pressure_parameterization=settings.pressure_parameterization,
                density=settings.density, sound_speed_m_s=settings.sound_speed_m_s,
                pk_interpolation=settings.pk_interpolation,
                epsilon=settings.epsilon, verification_epsilon=settings.verification_epsilon,
                structural_damping=0.)


def input_signature(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def read_mesh_admission(config, settings, hashes, geometry_signature, mach, mode_count):
    if not settings.mesh_convergence_manifest:
        return dict(status='NOT_EVALUATED', detail='No mesh verification manifest')
    path = Path(settings.mesh_convergence_manifest)
    if not path.is_absolute():
        path = config.base_dir/path
    if not result_is_file(path):
        return dict(status='UNVERIFIED', detail='Mesh verification manifest is missing')
    manifest = json.loads(read_result_text(path, encoding='utf-8'))
    inputs = verification_inputs(settings, hashes, geometry_signature, mode_count)
    if manifest.get('input_signature') != input_signature(inputs):
        return dict(status='UNVERIFIED', detail='Model or solver settings changed since mesh verification')
    record = next((r for r in manifest.get('machs', []) if abs(r['mach']-mach)<1e-8), None)
    if not record or record['status'] != 'PASS':
        return dict(status='UNVERIFIED', detail='This Mach has no accepted medium/fine comparison')
    return dict(status='PASS', detail='CONVERGED_RESPONSE_WITH_MEDIUM_QUALITY_WARNINGS',
                k_values=manifest['k_values'])


def design_summary(summaries):
    eligible = [s for s in summaries if any(abs(s['mach']-m)<1e-8 for m in (.6,.8))]
    missing = any(not any(abs(s['mach']-m)<1e-8 for s in eligible) for m in (.6, .8))
    ready = not missing and all(s.get('aero_mesh_convergence') == 'PASS'
                                and s.get('elastic_response_verified', True)
                                and not s.get('mixed_mode_growth', False)
                                and s.get('elastic_flutter_status') != 'ELASTIC_REAL_INSTABILITY'
                               and s.get('g_crit_at_qreq', '') != '' for s in eligible)
    output = dict(G_ASE='', R_f_min='', R_f_min_lower_bound='', margin_status='UNVERIFIED',
                  status='PASS' if ready else 'UNVERIFIED',
                  detail='',
                  scope='Elastic DLM trend response; not whole-aircraft stability or final safety boundary')
    if not ready:
        absent = [m for m in (.6,.8) if not any(abs(s['mach']-m)<1e-8 for s in eligible)]
        blocked = [s['mach'] for s in eligible if s.get('aero_mesh_convergence') != 'PASS'
                   or not s.get('elastic_response_verified',True) or s.get('mixed_mode_growth',False)
                   or s.get('elastic_flutter_status') == 'ELASTIC_REAL_INSTABILITY'
                   or s.get('g_crit_at_qreq','') == '']
        output['detail'] = f'Missing required Mach: {absent}; unverified/blocked response Mach: {blocked}'
        return output
    output['G_ASE'] = max(s['g_crit_at_qreq'] for s in eligible)
    ratios, censored = [], False
    for s in eligible:
        if s.get('elastic_flutter_status') == 'FOUND' and s.get('q_f', '') != '':
            ratios.append(s['q_f']/s['q_op'])
        elif s.get('elastic_flutter_status') == 'RIGHT_CENSORED' and s.get('qf_elastic_lower_bound', '') != '':
            ratios.append(s['qf_elastic_lower_bound']/s['q_op'])
            censored = True
        else:
            output['detail'] = f'Elastic critical margin is not established at Mach {s["mach"]:g}'
            return output
    output['margin_status'] = 'RIGHT_CENSORED' if censored else 'FOUND'
    output['R_f_min_lower_bound' if censored else 'R_f_min'] = min(ratios)
    return output


def training_rows(summaries, responses, design_id):
    training, excluded = [], []
    for s in summaries:
        for r in responses:
            if abs(r['mach']-s['mach']) > 1e-8:
                continue
            admitted = (s['mach'] < .9 and s.get('aero_mesh_convergence') == 'PASS'
                        and s.get('elastic_response_verified',
                                  s.get('elastic_flutter_status') in {'FOUND', 'RIGHT_CENSORED'})
                        and s.get('elastic_flutter_status') != 'ELASTIC_REAL_INSTABILITY'
                        and not s.get('mixed_mode_growth', False) and r['status'] == 'PASS')
            row = dict(design_id=design_id, mach=s['mach'], aero_method=s.get('aero_method', 'dlm'),
                q_factor=r['q_factor'], dynamic_pressure_pa=r['dynamic_pressure_pa'],
                response='g_crit', g_crit=r['g_crit'], primary_response=r['g_crit'],
                q_f=s.get('q_f', '') if s.get('elastic_flutter_status') == 'FOUND' else '',
                qf_elastic_lower_bound=s.get('qf_elastic_lower_bound', ''),
                elastic_flutter_status=s.get('elastic_flutter_status', 'UNVERIFIED'),
                rigid_body_status=s.get('rigid_body_status', 'UNVERIFIED'),
                mesh_level='medium', mesh_quality='WARN_CHORD_RESOLUTION_AND_WAKE_ALIGNMENT',
                mesh_response_convergence=s.get('aero_mesh_convergence', 'NOT_EVALUATED'),
                validity='TREND_ONLY' if admitted else 'REFERENCE_ONLY_OR_UNVERIFIED',
                status='PASS' if admitted else 'EXCLUDED')
            (training if admitted else excluded).append(row)
    return training, excluded
