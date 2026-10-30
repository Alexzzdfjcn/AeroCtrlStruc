"""Audit the saved pre-repair deck and compare only its global elastic modes."""

from __future__ import annotations

from Nastran.output_layout import copy_result, open_result, result_exists, result_is_file

import csv
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np

from mesh.mesh_data import BeamElement, BeamNode, EquivalentBeamModel, InternalShellElement
from Nastran.elevator_diagnostics import write_elevator_internal_mode_summary
from Nastran.fuselage_box_study import _write_csv, match_modes
from Nastran.modal_diagnostics import write_modal_mode_classification_csv, write_wing_box_strain_energy_summary_csv


def preserve_repair_baseline(config):
    """Keep one fixed pre-repair baseline before in-place solver outputs are cleared."""
    directory = config.output_dir_path
    baseline = directory/'comparison'/'central_box_baseline'
    if result_exists(baseline/'main_sol103.op2'):
        return
    if not result_exists(directory/'main_sol103.op2') or not result_exists(directory/'main_sol103.bdf'):
        return
    baseline.mkdir(parents=True, exist_ok=True)
    for path in directory.iterdir():
        if result_is_file(path) and (path.suffix.lower() == '.bdf' or
                              path.name in {'main_sol103.op2', 'main_sol103.f06', 'main_sol103.log'}):
            copy_result(path, baseline/path.name)
    diagnostics = baseline/'diagnostics'
    diagnostics.mkdir(exist_ok=True)
    for path in config.diagnostics_dir_path.glob('*.csv'):
        copy_result(path, diagnostics/path.name)


def audit_baseline(mesh, config, directory):
    from pyNastran.bdf.bdf import BDF

    deck = BDF(debug=False, log=None)
    deck.read_bdf(str(directory/'main_sol103.bdf'), xref=False)
    with open_result(directory/'diagnostics'/'structural_property_roles.csv', encoding='utf-8',newline='') as file:
        roles = {int(r['pid']): r['role'].split(';')[0].strip() for r in csv.DictReader(file)}
    skin_ids = {n.structural_nid for n in mesh.nodes}
    skin_elements = {e.structural_eid for e in mesh.elements}
    for node in mesh.nodes:
        if node.structural_nid not in deck.nodes or not np.allclose(
            deck.nodes[node.structural_nid].xyz, node.xyz, atol=1e-7, rtol=0.):
            raise ValueError('Saved baseline does not use the same external surface mesh.')
    model = EquivalentBeamModel([],[],[],[],[],[])
    used = set()
    elevator_start = min(n.xyz[0] for n in mesh.nodes if n.zone_name.lower()=='elev')
    for element in deck.elements.values():
        if element.eid in skin_elements:
            continue
        role = roles.get(element.pid, 'unknown_internal')
        if element.type=='CTRIA3':
            model.internal_shell_elements.append(InternalShellElement(element.eid,element.pid,element.node_ids,role))
        elif element.type=='CBEAM':
            model.beam_elements.append(BeamElement(element.eid,element.pid,*element.node_ids,tuple(element.x),role))
        else:
            continue
        used.update(element.node_ids)
        if role.startswith('internal_control_surface_'):
            center=np.mean([deck.nodes[n].xyz for n in element.node_ids],axis=0)
            owner='elev' if center[0]>=elevator_start else ('l_aileron' if center[1]<0 else 'r_aileron')
        else:
            owner='fuselage'
        model.internal_element_owner_components[element.eid]=[owner]
        for nid in element.node_ids:
            model.internal_node_owner_components.setdefault(nid,[])
            if owner not in model.internal_node_owner_components[nid]:
                model.internal_node_owner_components[nid].append(owner)
    model.beam_nodes=[BeamNode(n,tuple(deck.nodes[n].xyz),'baseline_internal',0) for n in sorted(used-skin_ids)]
    baseline_config=deepcopy(config);baseline_config.output_dir=str(directory)
    write_wing_box_strain_energy_summary_csv(directory/'main_sol103.op2',mesh,model,
        directory/'diagnostics'/'wing_box_strain_energy_summary.csv')
    write_elevator_internal_mode_summary(directory/'main_sol103.op2',mesh,model,baseline_config,
        directory/'diagnostics'/'elevator_internal_mode_summary.csv')
    write_modal_mode_classification_csv(baseline_config,directory/'diagnostics'/'modal_mode_classification.csv')


def write_repair_comparison(mesh, model, config, op2_path):
    baseline=config.output_dir_path/'comparison'/'central_box_baseline'
    if not result_exists(baseline/'main_sol103.op2'):
        return {}
    audit_baseline(mesh,config,baseline)
    with open_result(baseline/'diagnostics'/'modal_mode_classification.csv', encoding='utf-8',newline='') as file:
        old=list(csv.DictReader(file))
    global_modes=[int(r['mode']) for r in old if 7<=int(r['mode'])<=20
                  and r['classification'] not in {'local_shell','local_internal_structure'}]
    rows=match_modes(baseline/'main_sol103.op2',op2_path,{n.structural_nid for n in mesh.nodes},
                     reference_modes=global_modes)
    comparison=_write_csv(config.diagnostics_dir_path/'central_box_modal_comparison.csv',rows)
    baseline_local=[int(r['mode']) for r in old if 7<=int(r['mode'])<=20
                    and r['classification'] in {'local_shell','local_internal_structure'}]
    with open_result(config.diagnostics_dir_path/'modal_mode_classification.csv', encoding='utf-8',newline='') as file:
        current=list(csv.DictReader(file))
    local=[int(r['mode']) for r in current if 7<=int(r['mode'])<=20
           and r['classification'] in {'local_shell','local_internal_structure'}]
    decision=_write_csv(config.diagnostics_dir_path/'elevator_repair_comparison.csv',[
        {'check':'baseline_local_modes_7_20','value':' '.join(map(str,baseline_local)),'limit':'record only','status':'INFO'},
        {'check':'repaired_local_modes_7_20','value':' '.join(map(str,local)),'limit':'none','status':'FAIL' if local else 'PASS'},
        {'check':'global_mode_MAC_or_subspace_MAC','value':min(r['comparison_metric'] for r in rows),
         'limit':.90,'status':'PASS' if all(r['comparison_metric']>=.90 for r in rows) else 'FAIL'},
        {'check':'global_mode_frequency_maximum_drop_percent','value':max(-r['frequency_change_percent'] for r in rows),
         'limit':5.,'status':'PASS' if all(r['frequency_change_percent']>=-5 for r in rows) else 'FAIL'},
    ])
    summaries=[]
    properties={p.pid:p for p in model.internal_shell_properties}
    for role in ('internal_wing_root_carrythrough_web','internal_horizontal_tail_root_carrythrough_web'):
        elements=[e for e in model.internal_shell_elements if e.component_name==role]
        cap_role=role.removesuffix('_web')+'_cap'
        cap=[e for e in model.beam_elements if e.component_name==cap_role]
        summaries.append({'role':role,'pshell_ids':' '.join(map(str,sorted({e.pid for e in elements}))),
            'thickness_m':properties[elements[0].pid].thickness,'panel_count':len(elements),
            'node_count':len({n for e in elements for n in e.node_ids}), 'cap_count':len(cap),
            'target_edge_m':config.fuselage_longitudinal_box_target_edge,
            'stringer_spacing_m':config.fuselage_longitudinal_box_stringer_spacing})
    geometry=_write_csv(config.diagnostics_dir_path/'central_box_mesh_summary.csv',summaries)
    def total_mass(directory):
        with open_result(directory/'diagnostics'/'modal_mass_properties.csv', encoding='utf-8',newline='') as file:
            return next(r for r in csv.DictReader(file) if r['component']=='TOTAL')
    old_mass, new_mass = total_mass(baseline), total_mass(config.output_dir_path)
    mass_rows=[]
    for field in ('total_mass_kg','cg_x_m','cg_y_m','cg_z_m','ixx_kg_m2','iyy_kg_m2','izz_kg_m2'):
        old_value,new_value=float(old_mass[field]),float(new_mass[field])
        mass_rows.append({'quantity':field,'baseline':old_value,'repaired':new_value,
            'difference':new_value-old_value,'relative_change_percent':
            100*(new_value-old_value)/old_value if abs(old_value)>1e-12 else ''})
    mass_comparison=_write_csv(config.diagnostics_dir_path/'central_box_mass_comparison.csv',mass_rows)
    return {'central_box_modal_comparison_csv':comparison,'elevator_repair_comparison_csv':decision,
            'central_box_mesh_summary_csv':geometry,'central_box_mass_comparison_csv':mass_comparison}
