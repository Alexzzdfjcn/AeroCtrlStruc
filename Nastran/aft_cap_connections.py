"""Local translation attachments from the retained aft diaphragm to the closing skin."""

from collections import Counter

import numpy as np

from Nastran.skin_flange_revision import patch_check


def aft_cap_support_patches(model, roles, references, clearance):
    """Use only covered interior stiffener nodes and one actual closing-skin triangle."""
    body = {eid: e for eid, e in model.elements.items()
            if roles[eid][0] == 'skin_shell' and 'fuselage' in roles[eid][1]}
    bulkheads = [e for eid, e in model.elements.items() if roles[eid][0] == 'internal_fuselage_bulkhead']
    if not body or not bulkheads:
        return [], dict(status='NOT_APPLICABLE', added_connections=0)
    end = max(model.nodes[n].xyz[0] for e in body.values() for n in e.node_ids)
    cap_ids = [eid for eid, e in body.items() if all(abs(model.nodes[n].xyz[0]-end) < 1e-5 for n in e.node_ids)]
    caps = [body[eid] for eid in cap_ids]
    if not caps:
        return [], dict(status='NOT_APPLICABLE', added_connections=0)
    aft = max(float(np.mean([model.nodes[n].xyz[0] for n in e.node_ids])) for e in bulkheads)
    gap = end-aft
    if gap < -1e-5 or gap > clearance+1e-5:
        raise ValueError(f'The aft diaphragm/closure gap {gap:g} exceeds its configured clearance.')
    diaphragm = [e for e in bulkheads if all(abs(model.nodes[n].xyz[0]-aft) < 1e-5 for n in e.node_ids)]
    edges = Counter(tuple(sorted((a, b))) for e in diaphragm
                    for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]))
    rim = {n for edge, count in edges.items() if count == 1 for n in edge}
    diaphragm_nodes = {n for e in diaphragm for n in e.node_ids}
    stiffener_nodes = {n for e in model.elements.values() if e.type == 'CBEAM'
                      and all(abs(model.nodes[n].xyz[0]-aft) < 1e-5 for n in e.node_ids)
                      for n in e.node_ids}
    candidates = sorted((stiffener_nodes & diaphragm_nodes)-rim-set(references))
    cap_points = np.asarray([[model.nodes[n].xyz for n in e.node_ids] for e in caps])
    a = cap_points[:, 0]
    ab, ac = cap_points[:, 1]-a, cap_points[:, 2]-a
    normals = np.cross(ab, ac)
    d00, d01, d11 = (np.einsum('ij,ij->i', u, v) for u, v in ((ab, ab), (ab, ac), (ac, ac)))
    determinant = d00*d11-d01*d01
    result, uncovered = [], []
    for n in candidates:
        point = np.asarray(model.nodes[n].xyz)
        distance = np.einsum('ij,ij->i', normals, a-point)/normals[:, 0]
        projected = point+distance[:, None]*np.array([1., 0., 0.])
        v = projected-a
        d20, d21 = np.einsum('ij,ij->i', v, ab), np.einsum('ij,ij->i', v, ac)
        u, w = (d11*d20-d01*d21)/determinant, (d00*d21-d01*d20)/determinant
        valid = np.flatnonzero((u >= -1e-8) & (w >= -1e-8) & (u+w <= 1+1e-8))
        if not len(valid):
            uncovered.append(n)
            continue
        j = min(valid, key=lambda i: (abs(distance[i]), cap_ids[i]))
        supports = list(caps[j].node_ids)
        check = patch_check(model, n, supports)
        result.append(dict(reference_grid=n, support_grids=supports, cap_element=cap_ids[j],
                           gap_m=float(abs(distance[j])), **check))
    return result, dict(status='PASS', added_connections=len(result), available_stiffener_nodes=len(candidates),
        covered_stiffener_nodes=len(result), outside_closing_skin_footprint=uncovered,
        aft_bulkhead_x_m=aft, closing_skin_x_m=end, plane_gap_m=gap,
        reference_components='123', independent_components='123')


def bdf_roles(model, property_roles):
    from Nastran.structure_sections import SKIN_PIDS
    skins = {pid: name for name, pid in SKIN_PIDS.items()}
    return {eid: ('skin_shell', (skins[e.pid],)) if e.pid in skins else
            (property_roles[e.pid], ('fuselage',)) for eid, e in model.elements.items()}


def restore_bdf_cap_supports(model, property_roles, clearance):
    roles = bdf_roles(model, property_roles)
    patches, state = aft_cap_support_patches(model, roles,
        {r.refgrid for r in model.rigid_elements.values()}, clearance)
    next_id = max(set(model.elements) | set(model.rigid_elements))+1
    for p in patches:
        model.add_rbe3(next_id, p['reference_grid'], '123', [1.], ['123'], [p['support_grids']])
        next_id += 1
    remaining, _ = aft_cap_support_patches(model, roles,
        {r.refgrid for r in model.rigid_elements.values()}, clearance)
    if remaining:
        raise ValueError('The retained aft diaphragm has unresolved closure attachments.')
    return patches, state


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    from pyNastran.bdf.bdf import read_bdf
    from config import ProjectConfig
    from Nastran.generated_structure_validation import validate_generated_structure
    from Nastran.runner import run_nastran
    from Nastran.analysis_sequence import validate_solver_op2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cap-edge', type=float, default=0.)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        raise ValueError('Preserve the source SOL103 case.')
    config_path = source/'generation_config.json'
    if not config_path.exists():
        config_path = Path(json.loads((source/'refinement_config.json').read_text(encoding='utf-8'))['source'])/'generation_config.json'
    cfg = ProjectConfig.from_json(config_path)
    cfg.output_dir = str(output)
    scratch = Path('D:/SCRATCH/MA37_tail_cap_sol103')/output.name
    scratch.mkdir(parents=True, exist_ok=True)
    cfg.nastran_command_args = [a for a in cfg.nastran_command_args if not a.lower().startswith(('sdir=', 'sdirectory='))]
    cfg.nastran_command_args += ['sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+scratch.as_posix()]
    roles_path = config_path.parent/'results_analysis/structural_property_roles.csv'
    with roles_path.open(encoding='utf-8-sig', newline='') as f:
        property_roles = {int(r['pid']): r['role'] for r in csv.DictReader(f)}
    analysis = output/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    state = dict(status='PREPARING', source_case=str(source), source_configuration=str(config_path),
                 property_roles_source=str(roles_path), solution=103, solver_calls=0,
                 cap_maximum_edge_m=args.cap_edge, requirement='FIRST_10_ELASTIC_NONLOCAL_AND_5S_PLUS_5A')
    path = analysis/'analysis_summary.json'
    try:
        model = read_bdf(source/'main_sol103.bdf', xref=False, debug=False)
        if args.cap_edge > 0:
            from Nastran.tail_mesh_refinement import refine_tail_mesh
            cap_end = max(model.nodes[n].xyz[0] for e in model.elements.values() if e.pid == 2 for n in e.node_ids)
            temporary_pid = max(model.properties)+1
            for e in model.elements.values():
                if e.pid == 2 and all(abs(model.nodes[n].xyz[0]-cap_end) < 1e-5 for n in e.node_ids):
                    e.pid = temporary_pid
            state['cap_refinement'] = refine_tail_mesh(model, args.cap_edge, pid=temporary_pid)
            for e in model.elements.values():
                if e.pid == temporary_pid:
                    e.pid = 2
        patches, support = restore_bdf_cap_supports(model, property_roles, cfg.internal_structure_min_clearance)
        state['aft_cap_supports'] = support
        model.write_bdf(output/'main_sol103.bdf', size=16, is_double=True)
        validate_generated_structure(output/'main_sol103.bdf', analysis/'generated_structure_check.json')
        state['status'] = 'PREPARED_NOT_RUN'
        (output/'cap_support_config.json').write_text(json.dumps(dict(source=str(source),
            source_configuration=str(config_path), cap_maximum_edge_m=args.cap_edge,
            nastran_executable=cfg.nastran_executable,nastran_command_args=cfg.nastran_command_args),ensure_ascii=False,indent=2),encoding='utf-8')
        with (analysis/'aft_cap_supports.csv').open('w',encoding='utf-8',newline='') as f:
            fields=['reference_grid','support_grids','cap_element','gap_m','rank','condition_number','rigid_motion_error']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(patches)
        path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('CAP_INPUT_PASS '+json.dumps(support),flush=True)
        if args.run:
            state.update(status='NATIVE_RUNNING',solver_calls=1)
            path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            result=run_nastran(output,cfg,bdf_filename='main_sol103.bdf')
            state['native_run']=dict(returncode=result.returncode,timed_out=result.timed_out,
                has_fatal=result.has_fatal,elapsed_seconds=result.elapsed_seconds)
            if result.returncode or result.timed_out or result.has_fatal:
                raise RuntimeError(state['native_run'])
            validate_solver_op2(result,103,cfg)
            state['status']='NATIVE_COMPLETED_PENDING_BASIS_REVIEW'
    except Exception as error:
        state.update(status='FAILED',error=str(error))
        raise
    finally:
        path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.run:
        from Nastran.modal_basis_audit import review_case
        _, _, _, state = review_case(output, source)
    print('CAP_CASE '+json.dumps(state,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
