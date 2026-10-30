"""Nested aerodynamic refinement with immutable geometry and structural interpolation."""

from Nastran.output_layout import open_result, read_result_text

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

from Nastran.caero_model import (build_caero_model, write_caero_aerodynamic_model,
                                write_caero_trim, write_caero_diagnostics,
                                write_trim_solution_summary, patch_box_geometry,
                                validate_caero_coupling)
from Nastran.trim_diagnostics import stability_derivatives


def trim_values(result, config):
    path = write_trim_solution_summary(result.output_files['f06'],
                                      config.diagnostics_dir_path / 'trim_solution_summary.csv',
                                      config.control_surface_trim_angle_limit_deg)
    with open_result(path, encoding='utf-8', newline='') as f:
        rows = {r['label']: r for r in csv.DictReader(f)}
    required = {'ANGLEA', 'ELEV'}
    if config.trim_case_type == 'fixed_alpha_pitch_trim':
        required.add('URDD3')
        if rows.get('ANGLEA', {}).get('state') != 'FIXED' or rows.get('URDD3', {}).get('state') != 'FREE':
            raise ValueError('Fixed-alpha trim requires FIXED ANGLEA and FREE URDD3.')
    if not required.issubset(rows):
        raise ValueError(f'Missing required TRIM result variables: {required-set(rows)}')
    values = {label: float(row['value_deg']) if label != 'URDD3'
              else float(row['value']) for label, row in rows.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('TRIM variables must be finite.')
    return values


def convergence_rows(baseline, refined, config):
    labels = ('ELEV','URDD3') if config.trim_case_type == 'fixed_alpha_pitch_trim' else ('ANGLEA','ELEV')
    rows = []
    for label in labels:
        difference = abs(refined[label]-baseline[label])
        relative = difference/abs(baseline[label]) if abs(baseline[label]) > 1e-12 else None
        threshold, absolute_limit = (.1,.001) if label == 'URDD3' else (1.,.1)
        passed = difference <= absolute_limit if abs(baseline[label]) < threshold else relative <= .03
        rows.append(dict(label=label, units='g' if label=='URDD3' else 'deg',
                         baseline_value=baseline[label], refined_value=refined[label],
                         absolute_difference=difference, relative_difference=relative,
                         status='PASS' if passed else 'FAIL'))
    return rows


def coupling_signature(model):
    payload = [(p.component_name,p.strip_index,p.pid,p.p1,p.p4,p.x12,p.x43,
                p.set_id,p.spline_id,model.spline_structural_nodes[p.set_id], 'IPS','BOTH',0.)
               for p in model.patches]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _bisect(fractions):
    return [value for a,b in zip(fractions,fractions[1:]) for value in (a,(a+b)/2)]+[fractions[-1]]


def nested_refinement(baseline, config):
    count = 4*sum(len(p.box_ids) for p in baseline.patches)
    if count > config.caero_convergence_max_boxes:
        raise ValueError(f'Nested refinement requires {count} boxes; budget is {config.caero_convergence_max_boxes}.')
    refined = copy.deepcopy(baseline)
    eid = config.caero_id_offset
    for patch in refined.patches:
        span = patch.span_fractions or [i/patch.nspan for i in range(patch.nspan+1)]
        chord = patch.chord_fractions or [i/patch.nchord for i in range(patch.nchord+1)]
        patch.span_fractions,patch.chord_fractions = _bisect(span),_bisect(chord)
        patch.nspan *= 2
        patch.nchord *= 2
        patch.eid = eid
        patch.box_ids = list(range(eid,eid+patch.nspan*patch.nchord))
        eid = patch.box_ids[-1]+100
        if max(v[4] for v in patch_box_geometry(patch)) > config.caero1_max_box_aspect_ratio+1e-6:
            raise ValueError(f'Refined CAERO grid has excessive aspect ratio in {patch.component_name}.')
    if coupling_signature(baseline) != coupling_signature(refined):
        raise ValueError('Refinement changed aerodynamic geometry or structural interpolation.')
    return refined


def derivative_values(result):
    text = read_result_text(Path(result.output_files['f06']), encoding='utf-8',errors='replace')
    values = {}
    for row in stability_derivatives(text):
        if row['variable'] in {'ANGLEA','ELEV'} and row['coefficient'] in {'CZ','CMY'}:
            for column in ('rigid_unsplined','rigid_splined','elastic_restrained','elastic_unrestrained'):
                values[f"{row['coefficient']}_{row['variable']}_{column}"] = row[column]
    if len(values) != 16:
        raise ValueError('Missing longitudinal stability/control derivatives for mesh convergence.')
    return values


def derivative_convergence_rows(baseline, refined):
    rows = []
    for label,value in baseline.items():
        difference = abs(refined[label]-value)
        relative = difference/abs(value) if abs(value) > 1e-12 else None
        limit = max(.03*abs(value),1e-4)
        rows.append(dict(label=label,units='per_rad',baseline_value=value,refined_value=refined[label],
                         absolute_difference=difference,relative_difference=relative,
                         status='PASS' if difference <= limit else 'FAIL'))
    return rows


def convergence_source_rows(baseline, refined, level):
    rows = []
    for variable in ('ANGLEA','ELEV'):
        for coefficient in ('CZ','CMY'):
            prefix = f'{coefficient}_{variable}_'
            direct = refined[prefix+'rigid_unsplined']-baseline[prefix+'rigid_unsplined']
            mapping_before = baseline[prefix+'rigid_splined']-baseline[prefix+'rigid_unsplined']
            mapping_after = refined[prefix+'rigid_splined']-refined[prefix+'rigid_unsplined']
            elastic_delta = (refined[prefix+'elastic_restrained']-refined[prefix+'rigid_splined']
                             -baseline[prefix+'elastic_restrained']+baseline[prefix+'rigid_splined'])
            changes = {'DIRECT_AERODYNAMIC_DISCRETIZATION':abs(direct),
                       'STRUCTURAL_MAPPING':abs(mapping_after-mapping_before),
                       'ELASTIC_RESPONSE_INCREMENT':abs(elastic_delta)}
            rows.append(dict(baseline_level=level-1,refined_level=level,variable=variable,
                             coefficient=coefficient,direct_derivative_change=direct,
                             mapping_difference_before=mapping_before,mapping_difference_after=mapping_after,
                             elastic_increment_change=elastic_delta,units='per_rad',
                             largest_observed_change=max(changes,key=changes.get)))
    return rows


def _write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open_result(path, 'w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return path


def refine_caero(mesh, beam_model, config, stages, baseline_result, generated_files, baseline_model=None):
    model = baseline_model or build_caero_model(mesh,config,beam_model)
    if sum(len(p.box_ids) for p in model.patches) > config.caero_convergence_max_boxes:
        raise ValueError('Baseline CAERO mesh exceeds the configured box budget.')
    result = baseline_result
    baseline = trim_values(result,config)
    derivatives = derivative_values(result)
    signature = coupling_signature(model)
    history, levels, sources = [], [], []
    consecutive, completed = 0, 1
    stop_reason = 'maximum_levels'
    def record_level(level):
        levels.append(dict(level=level,box_count=sum(len(p.box_ids) for p in model.patches),
                           geometry_and_spline_sha256=coupling_signature(model),
                           ELEV_deg=baseline['ELEV'],normal_load_factor=-baseline.get('URDD3',-1.),
                           maximum_aspect_ratio=max(v[4] for p in model.patches for v in patch_box_geometry(p))))
    record_level(0)
    _write(config.diagnostics_dir_path/'caero_mesh_levels.csv',levels)
    for level in range(1,config.caero_convergence_max_levels):
        try:
            candidate = nested_refinement(model,config)
        except ValueError as error:
            stop_reason = str(error)
            break
        validate_caero_coupling(candidate,mesh)
        if coupling_signature(candidate) != signature:
            raise ValueError('A convergence level changed its geometry/SET1 reference model.')
        write_caero_aerodynamic_model(candidate,mesh,config,generated_files['caero_aerodynamic_model'])
        write_caero_trim(candidate,config,generated_files['caero_trim'])
        generated_files.update(write_caero_diagnostics(candidate,config.diagnostics_dir_path))
        print(f'CAERO refinement level {level}: {sum(len(p.box_ids) for p in candidate.patches)} boxes; '
              'geometry and structural interpolation unchanged.')
        result = stages.run(144,stage=f'sol144_mesh_level_{level}')
        refined = trim_values(result,config)
        new_derivatives = derivative_values(result)
        rows = convergence_rows(baseline,refined,config)+derivative_convergence_rows(derivatives,new_derivatives)
        sources.extend(convergence_source_rows(derivatives,new_derivatives,level))
        for row in rows:
            row.update(baseline_level=level-1,refined_level=level,
                       baseline_box_count=sum(len(p.box_ids) for p in model.patches),
                       refined_box_count=sum(len(p.box_ids) for p in candidate.patches),
                       geometry_and_spline_sha256=signature)
        history.extend(rows)
        consecutive = consecutive+1 if all(r['status']=='PASS' for r in rows) else 0
        model,baseline,derivatives = candidate,refined,new_derivatives
        completed += 1
        record_level(level)
        _write(config.diagnostics_dir_path/'caero_mesh_convergence.csv',history)
        _write(config.diagnostics_dir_path/'caero_mesh_levels.csv',levels)
        generated_files['caero_convergence_source_csv'] = _write(
            config.diagnostics_dir_path/'caero_convergence_source.csv',sources)
        if completed >= 3 and consecutive >= 2:
            stop_reason = 'two_consecutive_comparisons_passed'
            break
    accepted = completed >= 3 and consecutive >= 2
    history.append(dict(label='overall_mesh_convergence',units='',baseline_value='',refined_value='',
                        absolute_difference='',relative_difference='',status='PASS' if accepted else 'FAIL',
                        completed_levels=completed,consecutive_passes=consecutive,stop_reason=stop_reason))
    generated_files['caero_mesh_convergence_csv'] = _write(
        config.diagnostics_dir_path/'caero_mesh_convergence.csv',history)
    generated_files['caero_mesh_levels_csv'] = _write(config.diagnostics_dir_path/'caero_mesh_levels.csv',levels)
    generated_files.update(write_caero_diagnostics(model,config.diagnostics_dir_path))
    from Nastran.caero_preview import write_caero_preview
    generated_files['caero_planform_png'] = write_caero_preview(mesh,model,config.diagnostics_dir_path/'caero_planform.png')
    return model,result


def verify_solver_tolerance(config, stages, baseline_result, generated_files):
    from Nastran.case_control import write_main_sol144_caero
    baseline = trim_values(baseline_result,config)
    tolerance = config.sol144_aestol
    config.sol144_aestol = min(tolerance,1e-9)
    write_main_sol144_caero(config,generated_files['main_sol144'],'structure_model_modal.bdf',
                           'surface_beam_modal_coupling.bdf','structure_constraints_trim.bdf',
                           'caero_aerodynamic_model.bdf','caero_trim.bdf')
    result = stages.run(144,stage='sol144_tolerance_verification')
    verified = trim_values(result,config)
    labels = ('ELEV','URDD3') if config.trim_case_type == 'fixed_alpha_pitch_trim' else ('ANGLEA','ELEV')
    rows = []
    for label in labels:
        difference = abs(verified[label]-baseline[label])
        limit = .001 if label == 'URDD3' else .1
        rows.append(dict(label=label,units='g' if label=='URDD3' else 'deg',
                         baseline_tolerance=tolerance,verified_tolerance=config.sol144_aestol,
                         baseline_value=baseline[label],verified_value=verified[label],
                         absolute_difference=difference,limit=limit,
                         status='PASS' if difference<=limit else 'FAIL'))
    generated_files['trim_solver_tolerance_csv'] = _write(config.diagnostics_dir_path/'trim_solver_tolerance.csv',rows)
    return result
