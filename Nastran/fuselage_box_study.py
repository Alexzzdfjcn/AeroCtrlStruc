"""SOL103-only aft bulkhead comparison with fixed output directories."""

from __future__ import annotations

from Nastran.output_layout import result_path

from Nastran.output_layout import copy_result, open_result, read_result_text, result_exists, result_is_file

import csv
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.modal_diagnostics import _read_modal_vectors


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result_path(path)


def write_box_validation(directory, baseline):
    """Keep solver/modal success separate from remaining mesh-quality warnings."""
    directory,baseline=Path(directory),Path(baseline)
    diagnostics=directory/'diagnostics'
    def read(name,folder=diagnostics):
        with open_result(folder/name, encoding='utf-8',newline='') as file:
            return list(csv.DictReader(file))
    text=read_result_text(directory/'main_sol103.f06', encoding='utf-8',errors='replace')
    rows=[{'check':'USER_FATAL','value':text.count('USER FATAL'),'limit':0,
           'status':'PASS' if 'USER FATAL' not in text else 'FAIL'},
          {'check':'SYSTEM_FATAL','value':text.count('SYSTEM FATAL'),'limit':0,
           'status':'PASS' if 'SYSTEM FATAL' not in text else 'FAIL'}]
    mass=next(r for r in read('modal_mass_properties.csv') if r['component']=='TOTAL')
    rows.extend({'check':key,'value':float(mass[key]),'limit':'record only','status':'INFO'}
                for key in ('total_mass_kg','cg_x_m','cg_y_m','cg_z_m','ixx_kg_m2','iyy_kg_m2','izz_kg_m2'))
    if result_exists(baseline/'modal_mass_properties.csv'):
        old=next(r for r in read('modal_mass_properties.csv',baseline) if r['component']=='TOTAL')
        rows.extend({'check':key+'_change','value':float(mass[key])-float(old[key]),
                     'limit':'record only','status':'INFO'}
                    for key in ('cg_x_m','cg_y_m','cg_z_m','ixx_kg_m2','iyy_kg_m2','izz_kg_m2'))
    rows.extend({'check':r['check'],'value':r['value'],'limit':r['limit'],'status':r['status']}
                for r in read('modal_acceptance.csv'))
    panels=[r for r in read('internal_panel_quality.csv')
            if r['component']=='internal_fuselage_longitudinal_box']
    bad=sum(float(r['aspect_ratio'])>5 for r in panels)
    rows.append({'check':'box_panels_with_aspect_ratio_above_5','value':bad,'limit':0,
                 'status':'WARN' if bad else 'PASS'})
    return _write_csv(diagnostics/'longitudinal_box_validation.csv',rows)


def write_box_diagnostics(model, config):
    directory = config.diagnostics_dir_path
    box = [e for e in model.internal_shell_elements
           if e.component_name == 'internal_fuselage_longitudinal_box']
    if not box:
        return {}
    nids = {n for e in box for n in e.node_ids}
    bulkhead_nids = {n for e in model.internal_shell_elements
                    if e.component_name == 'internal_fuselage_bulkhead' for n in e.node_ids}
    root_nids = {n for e in model.internal_shell_elements
                if e.component_name == 'internal_wing_root_carrythrough_web' for n in e.node_ids}
    elev_nids = {n for e in model.internal_shell_elements
                if e.component_name == 'internal_control_surface_spar_web'
                for n in e.node_ids if 'elev' in model.internal_node_owner_components.get(n, [])}
    metadata = next(r for r in model.internal_structure_station_rows
                    if r.get('structure_kind') == 'fuselage_longitudinal_box')
    rows = [{**metadata, 'panel_count': len(box), 'node_count': len(nids),
             'shared_bulkhead_nodes': len(nids & bulkhead_nids),
             'shared_carrythrough_nodes': len(nids & root_nids),
             'shared_elev_nodes': len(nids & elev_nids),
             'aft_bulkhead_retained': config.fuselage_aft_bulkhead_enabled}]
    if not nids & bulkhead_nids or not nids & root_nids or not nids & elev_nids:
        raise ValueError('Longitudinal box has a missing shared-node structural interface.')
    summary = _write_csv(directory / 'fuselage_longitudinal_box_summary.csv', rows)
    properties = [{'card': 'PSHELL', 'pid': p.pid, 'role': '; '.join(sorted({
                     e.component_name for e in model.internal_shell_elements if e.pid == p.pid
                  })) or p.component_name, 'thickness_m': p.thickness}
                  for p in model.internal_shell_properties]
    properties += [{'card': 'PBEAM', 'pid': p.pid, 'role': p.component_name, 'thickness_m': ''}
                   for p in model.beam_properties]
    property_path = _write_csv(directory / 'structural_property_roles.csv', properties)
    return {'fuselage_longitudinal_box_summary_csv': summary,
            'structural_property_roles_csv': property_path}


def match_modes(reference, candidate, surface_node_ids, *, first=7, last=20, reference_modes=None):
    rf, rn, rv = _read_modal_vectors(reference)
    cf, cn, cv = _read_modal_vectors(candidate)
    common = sorted(set(rn.tolist()) & set(cn.tolist()) & surface_node_ids)
    if not common:
        raise ValueError('No common outer-skin nodes are available for modal matching.')
    ri = {int(n): i for i, n in enumerate(rn)}
    ci = {int(n): i for i, n in enumerate(cn)}
    mode_numbers = list(range(first, last+1)) if reference_modes is None else list(reference_modes)
    if not mode_numbers:
        return []
    a = rv[np.asarray(mode_numbers)-1][:, [ri[n] for n in common]].reshape(len(mode_numbers), -1).astype(float)
    b = cv[6:, [ci[n] for n in common]].reshape(len(cf)-6, -1).astype(float)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    mac = np.abs(a @ b.T) ** 2
    rows, cols = linear_sum_assignment(-mac)
    matched = {int(r): int(c) for r, c in zip(rows, cols)}
    # Either run can split/merge a near-degenerate pair; compare its shared subspace.
    neighbors = {int(r): set() for r in rows}
    for r in rows:
        for i in rows:
            reference_close = abs(rf[mode_numbers[i]-1]/rf[mode_numbers[r]-1]-1) <= .02
            candidate_close = abs(cf[matched[int(i)]+6]/cf[matched[int(r)]+6]-1) <= .02
            if reference_close or candidate_close:
                neighbors[int(r)].add(int(i))
                neighbors[int(i)].add(int(r))
    clusters = {}
    for r in rows:
        cluster, pending = set(), [int(r)]
        while pending:
            i = pending.pop()
            if i in cluster:
                continue
            cluster.add(i)
            pending.extend(neighbors[i]-cluster)
        clusters[int(r)] = sorted(cluster)
    output = []
    for r in rows:
        c = matched[int(r)]
        cluster = clusters[int(r)]
        value = float(mac[r, c]); method = 'MAC'
        if len(cluster) > 1 and all(i in matched for i in cluster):
            qa = np.linalg.qr(a[cluster].T, mode='reduced')[0]
            qb = np.linalg.qr(b[[matched[i] for i in cluster]].T, mode='reduced')[0]
            value = float(np.linalg.svd(qa.T @ qb, compute_uv=False).min() ** 2)
            method = 'minimum_subspace_MAC'
        change = float(cf[c+6]/rf[mode_numbers[r]-1]-1)
        output.append({'reference_mode': int(mode_numbers[r]), 'candidate_mode': int(c+7),
                       'reference_frequency_hz': float(rf[mode_numbers[r]-1]),
                       'candidate_frequency_hz': float(cf[c+6]), 'mac': float(mac[r,c]),
                       'comparison_metric': value, 'comparison_method': method,
                       'reference_cluster_modes': ' '.join(str(mode_numbers[i]) for i in cluster),
                       'candidate_cluster_modes': ' '.join(str(matched[i]+7) for i in cluster),
                       'frequency_change_percent': 100*change,
                       'status': 'PASS' if value >= 0.90 and change >= -0.05 else 'FAIL'})
    return output


def interface_relative_motion(result):
    op2 = result.nastran_run.output_files['op2']
    frequencies, ids, vectors = _read_modal_vectors(op2)
    index = {int(n): i for i,n in enumerate(ids)}
    axis = 0
    skin = {n.structural_nid:n for n in result.prepared_mesh.nodes
            if n.zone_name.lower() in ('fuslage', 'fuselage', 'elev')}
    aft = max(n.xyz[axis] for n in skin.values() if n.zone_name.lower() in ('fuslage','fuselage'))
    skin = {n:p for n,p in skin.items() if p.xyz[axis] >= aft-1 and n in index}
    from scipy.spatial import cKDTree
    skin_ids = list(skin)
    tree = cKDTree([skin[n].xyz for n in skin_ids])
    model = result.equivalent_beam_model
    internal = [n for n in model.beam_nodes if n.nid in index and n.xyz[axis]>=aft-0.5
                and ('fuselage' in model.internal_node_owner_components.get(n.nid,[])
                     or 'elev' in model.internal_node_owner_components.get(n.nid,[]))]
    near = tree.query([n.xyz for n in internal], k=min(12,len(skin_ids)))[1]
    rows=[]
    for mode in range(6,min(20,len(frequencies))):
        translation=vectors[mode]
        scale=max(float(np.percentile(np.linalg.norm(translation[[index[n] for n in skin_ids]],axis=1),95)),1e-20)
        residuals=[]
        for n, neighbors in zip(internal,near):
            neighbors=np.atleast_1d(neighbors)
            xyz=np.asarray([skin[skin_ids[i]].xyz for i in neighbors])
            u=translation[[index[skin_ids[i]] for i in neighbors]]
            origin=np.asarray(n.xyz)
            # Fit a local rigid displacement u = t + omega cross (x - origin).
            design=[]
            for p in xyz-origin:
                x,y,z=p
                design.append(np.column_stack((np.eye(3),np.array([[0,z,-y],[-z,0,x],[y,-x,0]]))))
            fit=np.linalg.lstsq(np.vstack(design),u.reshape(-1),rcond=None)[0][:3]
            residuals.append(float(np.linalg.norm(translation[index[n.nid]]-fit)/scale))
        rows.append({'mode':mode+1,'frequency_hz':float(frequencies[mode]),
                     'maximum_normalized_relative_motion':max(residuals,default=0.),
                     'p95_normalized_relative_motion':float(np.percentile(residuals,95)) if residuals else 0.})
    return rows


def run_aft_bulkhead_comparison(config, run_case):
    if not (config.sol103_enabled and not config.sol101_enabled and not config.sol144_enabled):
        raise ValueError('Aft bulkhead comparison supports an isolated SOL103 configuration only.')
    root=config.output_dir_path
    baseline=root/'comparison'/'baseline';baseline.mkdir(parents=True,exist_ok=True)
    existing=list(root.glob('main_sol103*.op2'))
    if existing and not result_exists(baseline/'main_sol103.op2'):
        copy_result(max(existing,key=lambda p:p.stat().st_mtime),baseline/'main_sol103.op2')
    results={}
    decisions=[]
    for label, retained in [('keep_aft_bulkhead',True),('remove_aft_bulkhead',False)]:
        candidate=deepcopy(config)
        candidate.output_dir=str(root/label)
        candidate.fuselage_aft_bulkhead_comparison_enabled=False
        candidate.fuselage_aft_bulkhead_enabled=retained
        candidate.modal_comparison_reference_op2=''
        print(f'SOL103 aft bulkhead comparison: {label}',flush=True)
        try:
            results[label]=run_case(candidate,run_sol144=True)
        except Exception as exc:
            decisions.append({'criterion':label+'_run','value':str(exc),'status':'FAIL'})
            if retained:
                _write_csv(root/'diagnostics'/'aft_bulkhead_decision.csv',decisions)
                raise
    keep=results['keep_aft_bulkhead']
    chosen=keep
    surface_ids={n.structural_nid for n in keep.prepared_mesh.nodes}
    if result_exists(baseline/'main_sol103.op2'):
        baseline_matches=match_modes(baseline/'main_sol103.op2',keep.nastran_run.output_files['op2'],surface_ids)
        _write_csv(root/'diagnostics'/'longitudinal_box_baseline_comparison.csv',baseline_matches)
    if 'remove_aft_bulkhead' in results:
        remove=results['remove_aft_bulkhead']
        matches=match_modes(keep.nastran_run.output_files['op2'],remove.nastran_run.output_files['op2'],surface_ids)
        _write_csv(root/'diagnostics'/'aft_bulkhead_modal_comparison.csv',matches)
        relative_keep=interface_relative_motion(keep);relative_remove=interface_relative_motion(remove)
        _write_csv(keep.output_dir/'diagnostics'/'aft_interface_relative_motion.csv',relative_keep)
        _write_csv(remove.output_dir/'diagnostics'/'aft_interface_relative_motion.csv',relative_remove)
        kr={r['mode']:r['maximum_normalized_relative_motion'] for r in relative_keep}
        rr={r['mode']:r['maximum_normalized_relative_motion'] for r in relative_remove}
        relative_pass=all(rr[int(r['candidate_mode'])] <= 1.10*kr[int(r['reference_mode'])]+1e-8
                          for r in matches if int(r['candidate_mode']) in rr)
        acceptance=[]
        for result in (keep,remove):
            with open_result(result.output_dir/'diagnostics'/'modal_acceptance.csv', encoding='utf-8') as file:
                acceptance.append(all(r['status']=='PASS' for r in csv.DictReader(file)))
        decisions.extend([
            {'criterion':'one_to_one_modes_and_subspaces','value':min(r['comparison_metric'] for r in matches),
             'status':'PASS' if all(r['status']=='PASS' for r in matches) else 'FAIL'},
            {'criterion':'aft_interface_relative_motion','value':relative_pass,'status':'PASS' if relative_pass else 'FAIL'},
            {'criterion':'modal_acceptance','value':all(acceptance),'status':'PASS' if all(acceptance) else 'FAIL'},
        ])
        if all(r['status']=='PASS' for r in decisions):
            chosen=remove
    decisions.append({'criterion':'selected_model','value':chosen.output_dir.name,'status':'SELECTED'})
    decision_path=_write_csv(root/'diagnostics'/'aft_bulkhead_decision.csv',decisions)
    validation_path=write_box_validation(chosen.output_dir,baseline)
    # Copy a complete, mutually consistent deck and its results into the stable output location.
    from Nastran.runner.runner import _clear_solver_outputs, _solver_output_lock
    with _solver_output_lock(root,'main_sol103'):
        _clear_solver_outputs(root,'main_sol103',include_previous=config.nastran_cleanup_previous_results)
        for source in chosen.output_dir.iterdir():
            if result_is_file(source):
                copy_result(source,root/source.name)
        shutil.copytree(chosen.output_dir/'diagnostics',root/'diagnostics',dirs_exist_ok=True)
    original_output=chosen.output_dir
    chosen.output_dir=root
    chosen.generated_files={key:root/path.relative_to(original_output)
                            for key,path in chosen.generated_files.items()}
    chosen.generated_files['aft_bulkhead_decision_csv']=decision_path
    chosen.generated_files['longitudinal_box_validation_csv']=root/validation_path.relative_to(original_output)
    chosen.nastran_run.bdf_path=root/chosen.nastran_run.bdf_path.name
    chosen.nastran_run.run_dir=root
    chosen.nastran_run.output_files={key:root/path.name for key,path in chosen.nastran_run.output_files.items()}
    return chosen
