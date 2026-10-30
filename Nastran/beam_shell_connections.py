"""Moment-transmitting local interpolation at selected beam/shell joints."""

from __future__ import annotations

from Nastran.output_layout import open_result

import csv
from collections import defaultdict

import numpy as np


def stable_beam_orientation(a, b, vertical_axis=2):
    axis = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    length = np.linalg.norm(axis)
    if length <= 1e-10:
        raise ValueError("A beam orientation cannot be defined for coincident nodes.")
    axis /= length
    preferred = np.eye(3)[vertical_axis]
    direction = preferred - np.dot(preferred, axis) * axis
    if np.linalg.norm(direction) < 1e-6:
        preferred = np.eye(3)[(vertical_axis + 1) % 3]
        direction = preferred - np.dot(preferred, axis) * axis
    return tuple(float(v) for v in direction / np.linalg.norm(direction))


def rigid_patch_matrix(points, origin):
    offsets = np.asarray(points, dtype=float) - origin
    scale = max(float(np.linalg.norm(offsets, axis=1).max()), 1e-12)
    blocks = []
    for x, y, z in offsets / scale:
        blocks.append(np.column_stack((np.eye(3), [[0, z, -y], [-z, 0, x], [y, -x, 0]])))
    return np.vstack(blocks), scale


def configure_moment_connections(mesh, model, config):
    if model is None:
        return
    model.beam_shell_connection_rows.clear()
    nodes = {n.structural_nid: np.asarray(n.xyz) for n in mesh.nodes}
    nodes.update({n.nid: np.asarray(n.xyz) for n in model.beam_nodes})
    vertical = {'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map['vertical']]
    joint_beams = defaultdict(list)
    central_roles = {
        'internal_wing_root_carrythrough_cap',
        'internal_horizontal_tail_root_carrythrough_cap',
        'internal_horizontal_tail_root_carrythrough_frame_tie',
        'internal_fuselage_longitudinal_box_stringer',
        'internal_horizontal_tail_root_carrythrough_stringer',
    }
    for beam in model.beam_elements:
        owners = model.internal_element_owner_components.get(beam.eid, [])
        elevator = beam.component_name.startswith('internal_control_surface_') and 'elev' in owners
        central = config.fuselage_longitudinal_box_enabled and beam.component_name in central_roles
        if not elevator and not central:
            continue
        if elevator or beam.component_name.endswith('_stringer'):
            beam.orientation = stable_beam_orientation(nodes[beam.ga], nodes[beam.gb], vertical)
        joint_beams[beam.ga].append(beam.eid)
        joint_beams[beam.gb].append(beam.eid)

    references = {}
    dependent_dofs = set()
    for connection in model.modal_rbe3_connections:
        if connection.refgrid in references:
            raise ValueError(f'Duplicate RBE3 reference GRID {connection.refgrid}.')
        references[connection.refgrid] = connection
        if connection.refgrid in joint_beams:
            connection.reference_components = '123456'
            connection.independent_components = '123'
            ids = connection.independent_nids
            if len(ids) != len(set(ids)) or connection.refgrid in ids:
                raise ValueError(f'Invalid independent nodes on RBE3 {connection.eid}.')
            design, _ = rigid_patch_matrix([nodes[n] for n in ids], nodes[connection.refgrid])
            singular = np.linalg.svd(design, compute_uv=False)
            if len(singular) < 6 or singular[-1] <= 1e-8 * singular[0]:
                raise ValueError(f'RBE3 {connection.eid} has a rank-deficient moment-transfer patch.')
            model.beam_shell_connection_rows.append({
                'eid': connection.eid, 'reference_grid': connection.refgrid,
                'reference_components': '123456', 'independent_components': '123',
                'independent_node_count': len(ids), 'matrix_rank': 6,
                'condition_number': float(singular[0] / singular[-1]),
                'attached_beam_count': len(joint_beams[connection.refgrid]), 'status': 'PASS',
            })
        components = connection.reference_components or (
            config.wing_shell_coupling_components if connection.component_name.startswith('internal_wing')
            else config.sol103_internal_coupling_components)
        for component in components:
            key = (connection.refgrid, component)
            if key in dependent_dofs:
                raise ValueError(f'Duplicate dependent DOF {key}.')
            dependent_dofs.add(key)
    for connection in model.modal_rbe2_connections:
        for nid in connection.dependent_nids:
            for component in connection.components:
                if (nid, component) in dependent_dofs:
                    raise ValueError(f'RBE2/RBE3 dependent DOF overlap at GRID {nid}.')
                dependent_dofs.add((nid, component))
    # Dependency cycles are illegal even when each reference is used only once.
    active, complete = set(), set()
    def visit(nid):
        if nid in active:
            raise ValueError(f'RBE3 dependency cycle at GRID {nid}.')
        if nid in complete:
            return
        active.add(nid)
        for independent in references[nid].independent_nids:
            if independent in references:
                visit(independent)
        active.remove(nid)
        complete.add(nid)
    for nid in references:
        visit(nid)


def write_moment_connection_summary(model, output_path):
    rows = model.beam_shell_connection_rows
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['eid', 'reference_grid', 'reference_components', 'independent_components',
              'independent_node_count', 'matrix_rank', 'condition_number', 'attached_beam_count', 'status']
    with open_result(output_path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return output_path
