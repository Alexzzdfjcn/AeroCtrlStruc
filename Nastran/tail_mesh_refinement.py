"""Conforming, geometry-preserving tail-panel subdivision for modal verification."""

from collections import Counter
from copy import deepcopy

import numpy as np


def _conform_tail_panel_edges_once(model):
    from Nastran.central_box import tail_shell_edge_splits, tail_boundary_aliases

    faces = [(e.eid, e.node_ids) for e in model.elements.values() if e.pid == 13000022]
    aliases = tail_boundary_aliases({n: node.xyz for n, node in model.nodes.items()}, faces,
                                  {r.refgrid for r in model.rigid_elements.values()})
    collapsed = 0
    for e in list(model.elements.values()):
        if e.type == 'CBEAM':
            e.ga, e.gb = aliases.get(e.ga, e.ga), aliases.get(e.gb, e.gb)
        else:
            e.nodes = [aliases.get(n, n) for n in e.node_ids]
            if len(set(e.nodes)) < 3:
                if e.pid != 13000022:
                    raise ValueError('Tail seam welding would collapse another material family.')
                del model.elements[e.eid]
                collapsed += 1
    for r in model.rigid_elements.values():
        r.refgrid = aliases.get(r.refgrid, r.refgrid)
        r.Gijs = [[aliases.get(n, n) for n in group] for group in r.Gijs]
        if any(len(set(group)) != len(group) for group in r.Gijs):
            raise ValueError('Tail seam welding would duplicate RBE3 support weights.')
    for n in aliases:
        del model.nodes[n]
    patches = tail_shell_edge_splits({n: node.xyz for n, node in model.nodes.items()},
        [(e.eid, e.node_ids) for e in model.elements.values() if e.pid == 13000022],
        {n for e in model.elements.values() if e.pid == 13000022 for n in e.node_ids})
    next_element = max(set(model.elements) | set(model.rigid_elements))+1
    for eid, triangles in patches.items():
        template = deepcopy(model.elements[eid])
        for i, nodes in enumerate(triangles):
            child = model.elements[eid] if i == 0 else deepcopy(template)
            child.nodes = nodes
            if i:
                child.eid = next_element
                model.elements[next_element] = child
                next_element += 1
    return dict(split_facets=len(patches), welded_seam_grids=len(aliases), collapsed_micron_facets=collapsed)


def conform_tail_panel_edges(model):
    total = Counter(split_facets=0, welded_seam_grids=0, collapsed_micron_facets=0)
    while True:
        result = _conform_tail_panel_edges_once(model)
        total.update(result)
        if not result['split_facets'] and not result['welded_seam_grids']:
            return dict(total)


def refine_tail_mesh(model, maximum_edge_m, pid=13000022):
    """Bisect long tail edges and all incident shells/beams without changing properties."""
    if maximum_edge_m <= 0:
        raise ValueError('The maximum tail edge must be positive.')
    conformed = conform_tail_panel_edges(model)
    next_grid = max(model.nodes)+1
    next_element = max(set(model.elements) | set(model.rigid_elements))+1
    counts = Counter(conformed_tail_facets=conformed['split_facets'], welded_seam_grids=conformed['welded_seam_grids'],
                     collapsed_micron_facets=conformed['collapsed_micron_facets'])
    while True:
        edges = {tuple(sorted((a, b))) for e in model.elements.values() if e.pid == pid
                 for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1])
                 if np.linalg.norm(model.nodes[a].xyz-model.nodes[b].xyz) > maximum_edge_m*(1+1e-12)}
        if not edges:
            break
        mids = {}
        for a, b in sorted(edges):
            mids[a, b] = next_grid
            model.add_grid(next_grid, (model.nodes[a].xyz+model.nodes[b].xyz)/2)
            next_grid += 1
        for e in list(model.elements.values()):
            if e.type == 'CBEAM':
                mid = mids.get(tuple(sorted(e.node_ids)))
                if mid is None:
                    continue
                if e.pa or e.pb or np.any(e.wa) or np.any(e.wb):
                    raise ValueError('Offset/released beams require a separate subdivision formulation.')
                other = deepcopy(e)
                e.gb = mid
                other.ga = mid
                other.eid = next_element
                model.elements[next_element] = other
                next_element += 1
                counts['added_beams'] += 1
                continue
            if e.type != 'CTRIA3':
                continue
            ns = e.node_ids
            ms = [mids.get(tuple(sorted((ns[i], ns[(i+1) % 3])))) for i in range(3)]
            count = sum(n is not None for n in ms)
            if not count:
                continue
            if count == 3:
                a, b, c = ns
                p, q, r = ms
                triangles = [(a, p, r), (p, b, q), (r, q, c), (p, q, r)]
            else:
                start = (ms.index(None)+1) % 3 if count == 2 else next(i for i, n in enumerate(ms) if n is not None)
                a, b, c = [ns[(start+i) % 3] for i in range(3)]
                p = mids[tuple(sorted((a, b)))]
                if count == 1:
                    triangles = [(a, p, c), (p, b, c)]
                else:
                    q = mids[tuple(sorted((b, c)))]
                    # The uncut edge is c-a; choose the shorter diagonal of its quadrilateral.
                    if np.linalg.norm(model.nodes[c].xyz-model.nodes[p].xyz) <= np.linalg.norm(model.nodes[a].xyz-model.nodes[q].xyz):
                        triangles = [(b, q, p), (a, p, c), (p, q, c)]
                    else:
                        triangles = [(b, q, p), (a, p, q), (a, q, c)]
            template = deepcopy(e)
            for i, nodes in enumerate(triangles):
                child = e if i == 0 else deepcopy(template)
                child.nodes = list(nodes)
                if i:
                    child.eid = next_element
                    model.elements[next_element] = child
                    next_element += 1
                    counts['added_triangles'] += 1
        counts['added_grids'] += len(mids)
        counts['rounds'] += 1
    counts['maximum_tail_edge_m'] = max(np.linalg.norm(model.nodes[a].xyz-model.nodes[b].xyz)
        for e in model.elements.values() if e.pid == pid
        for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]))
    return dict(counts)


def main():
    import argparse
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
    parser.add_argument('--max-edge', type=float, default=.1)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        raise ValueError('The verification case must preserve its source case.')
    analysis = output/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    summary_path = analysis/'analysis_summary.json'
    state = dict(status='PREPARING', source_case=str(source), maximum_tail_edge_m=args.max_edge,
                 solution=103, solver_calls=0)
    try:
        cfg = ProjectConfig.from_json(source/'generation_config.json')
        cfg.output_dir = str(output)
        model = read_bdf(source/'main_sol103.bdf', xref=False, debug=False)
        state['refinement'] = refine_tail_mesh(model, args.max_edge)
        model.write_bdf(output/'main_sol103.bdf', size=16, is_double=True)
        validate_generated_structure(output/'main_sol103.bdf', analysis/'generated_structure_check.json')
        state['status'] = 'PREPARED_NOT_RUN'
        summary_path.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        (output/'refinement_config.json').write_text(json.dumps(dict(source=str(source), output=str(output),
            maximum_tail_edge_m=args.max_edge, nastran_executable=cfg.nastran_executable,
            nastran_command_args=cfg.nastran_command_args), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if args.run:
            state.update(status='NATIVE_RUNNING', solver_calls=1)
            summary_path.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
            result = run_nastran(output, cfg, bdf_filename='main_sol103.bdf')
            state['native_run'] = dict(returncode=result.returncode, timed_out=result.timed_out,
                                      has_fatal=result.has_fatal, elapsed_seconds=result.elapsed_seconds)
            if result.returncode or result.timed_out or result.has_fatal:
                raise RuntimeError(state['native_run'])
            validate_solver_op2(result, 103, cfg)
            state['status'] = 'NATIVE_COMPLETED_PENDING_LOCAL_REVIEW'
    except Exception as error:
        state.update(status='FAILED', error=str(error))
        raise
    finally:
        summary_path.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
