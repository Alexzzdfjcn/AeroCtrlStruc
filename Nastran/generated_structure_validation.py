"""Read back a newly generated free-free shell wing box before native analysis."""

import json
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf
from pyNastran.bdf.mesh_utils.mass_properties import mass_properties

from Nastran.output_layout import write_result_text
from Nastran.skinless_model import relative_motion_audit, validate_dependencies


def check_model(model, property_roles=None):
    """Check material geometry and component motions, without a stiffness solve."""
    xyz = np.array([node.xyz for node in model.nodes.values()])
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Generated GRID coordinates are missing or nonfinite.')
    if set(model.elements) & set(model.rigid_elements):
        raise ValueError('Material and rigid element IDs overlap.')
    if any(r.type != 'RBE3' for r in model.rigid_elements.values()):
        raise ValueError('The shell wing-box connection check requires RBE3 joints.')
    validate_dependencies(model)
    tail_trace = tail_trace_topology(model, property_roles)
    tail_seams = tail_panel_seam_topology(model)
    model.cross_reference()
    minimum_area = minimum_length = float('inf')
    material_nodes = set()
    for element in model.elements.values():
        material_nodes.update(element.node_ids)
        if element.type in ('CTRIA3', 'CQUAD4'):
            area = element.Area()
            if not np.isfinite(area) or area <= 0 or element.pid_ref.t <= 0:
                raise ValueError(f'Invalid generated shell geometry or thickness: {element.eid}.')
            minimum_area = min(minimum_area, area)
        elif element.type == 'CBEAM':
            length = element.Length()
            prop = element.pid_ref
            section = np.r_[prop.A, prop.i1, prop.i2, prop.j]
            if not np.isfinite(length) or length <= 0 or not np.isfinite(section).all() or np.any(section <= 0):
                raise ValueError(f'Invalid generated beam geometry or section: {element.eid}.')
            minimum_length = min(minimum_length, length)
        else:
            raise ValueError(f'Unsupported generated material element: {element.type}.')
    for material in model.materials.values():
        if material.type != 'MAT1' or not np.isfinite([material.e, material.g, material.rho]).all() or min(material.e, material.g, material.rho) <= 0:
            raise ValueError(f'Invalid generated structural material: {material.mid}.')
    referenced = material_nodes | {r.refgrid for r in model.rigid_elements.values()}
    referenced.update(n for r in model.rigid_elements.values() for group in r.Gijs for n in group)
    if set(model.nodes) - referenced:
        raise ValueError('Generated model contains unreferenced GRID points.')
    motion = relative_motion_audit(model)
    if motion['status'] != 'PASS':
        raise ValueError(f'Generated component-motion check failed: {motion}.')
    mass, cg, inertia = mass_properties(model)
    if mass <= 0 or not np.isfinite(np.r_[mass, cg, inertia]).all():
        raise ValueError('Generated mass properties are invalid.')
    return dict(status='PASS', bdf_readback='PASS', cross_reference='PASS',
                dependency_check='PASS', tail_trace_topology=tail_trace, tail_panel_seam_topology=tail_seams, component_motion=motion, grid_count=len(model.nodes),
                material_element_counts=dict(Counter(e.type for e in model.elements.values())),
                rbe3_count=len(model.rigid_elements), property_count=len(model.properties),
                minimum_shell_area_m2=minimum_area if np.isfinite(minimum_area) else None,
                minimum_beam_length_m=minimum_length if np.isfinite(minimum_length) else None,
                mass_kg=float(mass), cg_m=cg.tolist(), inertia_cg_components_kg_m2=inertia.tolist(),
                native_status='NOT_RUN', modal_mechanism_check='NOT_RUN')


def validate_generated_structure(bdf_path, output_path):
    state = dict(status='FAIL', bdf=str(Path(bdf_path).resolve()), native_status='NOT_RUN')
    try:
        model = read_bdf(str(bdf_path), xref=False, validate=True, debug=False)
        roles_path = Path(output_path).parent/'structural_property_roles.csv'
        roles = None
        if roles_path.is_file() and roles_path.read_text(encoding='utf-8-sig').strip():
            with roles_path.open(encoding='utf-8-sig', newline='') as stream:
                roles = {int(r['pid']): r['role'] for r in csv.DictReader(stream)}
        state.update(check_model(model, roles))
    except Exception as error:
        state['error'] = str(error)
        raise
    finally:
        write_result_text(output_path, json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return Path(output_path)


def tail_trace_topology(model, property_roles=None):
    """Check both sides of the actual tail stiffener trace, including hanging edge nodes."""
    from scipy.spatial import cKDTree

    pids = ({pid for pid, role in property_roles.items()
             if 'internal_horizontal_tail_root_carrythrough_stringer' in role.split('; ')}
            if property_roles is not None else {13000030})
    beams = [e for e in model.elements.values() if e.type == 'CBEAM' and e.pid in pids]
    shells = [e for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == 13000022]
    if not beams or not shells:
        return dict(status='NOT_APPLICABLE')
    edges = {tuple(sorted((a, b))) for e in shells for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1])}
    shell_ids = sorted({n for e in shells for n in e.node_ids})
    beam_ids = sorted({n for e in beams for n in e.node_ids})
    def interior_matches(segments, ids):
        points = np.asarray([model.nodes[n].xyz for n in ids])
        tree = cKDTree(points)
        count = 0
        for a, b in segments:
            p, q = model.nodes[a].xyz, model.nodes[b].xyz
            direction = q-p
            length = np.linalg.norm(direction)
            for j in tree.query_ball_point((p+q)/2, length/2+2e-5):
                t = float(np.dot(points[j]-p, direction)/np.dot(direction, direction))
                count += int(1e-6 < t*length < length-1e-6 and
                             np.linalg.norm(points[j]-p-t*direction) <= 2e-5)
        return count
    missing = sum(tuple(sorted(e.node_ids)) not in edges for e in beams)
    unembedded = interior_matches([e.node_ids for e in beams], shell_ids)
    hanging = interior_matches(edges, beam_ids)
    state = dict(status='PASS', tail_stiffener_segments=len(beams),
                 beam_segments_without_shell_edge=missing, unembedded_shell_grids=unembedded,
                 hanging_stiffener_grids_on_shell_edges=hanging)
    if missing or unembedded or hanging:
        state['status'] = 'FAIL'
        raise ValueError(f'Tail stiffener trace has hanging or unembedded GRID points: {state}.')
    return state


def tail_panel_seam_topology(model):
    from scipy.spatial import cKDTree

    faces = [e.node_ids for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == 13000022]
    if not faces:
        return dict(status='NOT_APPLICABLE')
    edges, adjacent = Counter(), {}
    for ns in faces:
        for a, b in zip(ns, ns[1:]+ns[:1]):
            edge = tuple(sorted((a, b)))
            edges[edge] += 1
            adjacent.setdefault(edge, set()).update(ns)
    boundary = [edge for edge, count in edges.items() if count == 1]
    ids = sorted({n for edge in boundary for n in edge})
    if not ids:
        return dict(status='PASS', free_edges=0, near_duplicate_seam_grids=0, hanging_seam_grids=0)
    points = np.asarray([model.nodes[n].xyz for n in ids])
    tree = cKDTree(points)
    duplicate = sum(tuple(sorted((ids[i], ids[j]))) not in edges for i, j in tree.query_pairs(2e-5))
    hanging = 0
    for a, b in boundary:
        p, q = model.nodes[a].xyz, model.nodes[b].xyz
        v = q-p
        length = np.linalg.norm(v)
        for j in tree.query_ball_point((p+q)/2, length/2+2e-5):
            if ids[j] in adjacent[a, b]:
                continue
            t = float(np.dot(points[j]-p, v)/np.dot(v, v))
            hanging += int(1e-6 < t*length < length-1e-6 and np.linalg.norm(points[j]-p-t*v) <= 2e-5)
    result = dict(status='PASS', free_edges=len(boundary), near_duplicate_seam_grids=duplicate,
                  hanging_seam_grids=hanging)
    if duplicate or hanging:
        result['status'] = 'FAIL'
        raise ValueError(f'Tail panel has unresolved near-coincident seams: {result}.')
    return result
