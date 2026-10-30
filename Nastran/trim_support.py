"""Minimal free-flight reference DOFs without removing structural joints."""

from Nastran.output_layout import open_result

import csv
import numpy as np

from Nastran.beam_shell_connections import rigid_patch_matrix


def select_trim_references(mesh, beam_model):
    forbidden = set()
    for connection in beam_model.modal_rbe3_connections:
        forbidden.add(connection.refgrid)
    for connection in beam_model.modal_rbe2_connections:
        forbidden.update(connection.dependent_nids)
    component = next(c for c in mesh.components if c.component_name == 'fuselage')
    candidates = {n.structural_nid: n for n in mesh.nodes
                  if n.zone_name == component.zone_name and n.structural_nid not in forbidden}
    points = np.asarray([n.xyz for n in candidates.values()])
    low, high = points[:, 0].min(), points[:, 0].max()
    center = points.mean(axis=0)
    a = min(candidates.values(), key=lambda n: (n.xyz[0] - (low + .30 * (high - low))) ** 2
            + .05 * (n.xyz[1] - center[1]) ** 2 + .05 * (n.xyz[2] - center[2]) ** 2)
    b = min((n for n in candidates.values() if n.structural_nid != a.structural_nid),
            key=lambda n: (n.xyz[0] - (low + .70 * (high - low))) ** 2
            + .05 * (n.xyz[1] - center[1]) ** 2 + .05 * (n.xyz[2] - center[2]) ** 2)
    c = max(candidates.values(), key=lambda n: abs(n.xyz[1] - a.xyz[1]))
    design, _ = rigid_patch_matrix([a.xyz, b.xyz, c.xyz], center)
    rows = [0, 1, 2, 4, 5, 8]
    singular = np.linalg.svd(design[rows], compute_uv=False)
    if singular[-1] < 1e-8 * singular[0]:
        raise ValueError('Trim reference DOFs do not span all six rigid-body motions.')
    return a.structural_nid, b.structural_nid, c.structural_nid, float(singular[0] / singular[-1])


def write_trim_constraints(mesh, beam_model, config, output_path):
    from Nastran.mass_model import resolve_modal_mass_distribution
    from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, resolve_bulk_field_size
    mass = resolve_modal_mass_distribution(mesh, beam_model, config)
    cg = tuple(sum(item.mass_kg * item.centroid_xyz[axis] for item in mass.contributions)
               / mass.total_mass_kg for axis in range(3))
    config.reference_point = cg
    beam_model.center_of_gravity_xyz = cg
    a, b, c, condition = select_trim_references(mesh, beam_model)
    model = new_bulk_model()
    model.add_suport([a, b], ['3', '3'])
    relations = trim_reference_equations(mesh, (a,b,c), cg)
    model.add_param('SUPDOF', [35])
    references = [(a,'1'),(a,'2'),(b,'2'),(c,'3')]
    for (nid, component), coefficients in zip(references, relations):
        if np.max(np.abs(coefficients)) < 1e-12:
            model.add_spc1(config.spc_id, component, [nid])
        else:
            model.add_mpc(config.spc_id, [nid,a,b], [component,'3','3'],
                          [1., -float(coefficients[0]), -float(coefficients[1])])
    model.add_param('GRDPNT', [0])
    summary = config.diagnostics_dir_path / 'trim_reference_dofs.csv'
    summary.parent.mkdir(parents=True, exist_ok=True)
    with open_result(summary, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['grid', 'type', 'components', 'rigid_matrix_rank', 'condition_number', 'status'])
        for nid, kind, components in ((a, 'SUPORT', '3'), (b, 'SUPORT', '3'),
                                      (a, 'MPC/SPC', '12'), (b, 'MPC/SPC', '2'), (c, 'MPC/SPC', '3')):
            writer.writerow([nid, kind, components, 6, condition, 'PASS'])
    with open_result(config.diagnostics_dir_path / 'trim_rigid_nullspace.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['constraint_rank', 'released_dimension', 'supported_rigid_dofs', 'status'])
        writer.writerow([4, 2, '35', 'PASS'])
    return write_bulk_include(model, output_path, size=resolve_bulk_field_size(config),
                              prefix_lines=['$ Independent shell reference DOFs; structural joints are unchanged.\n',
                                            f'$ Structural CG: {cg}\n',
                                            '$ Four reference relations retain pure heave and pitch.\n'])


def trim_reference_equations(mesh, references, origin):
    nodes = {n.structural_nid:n.xyz for n in mesh.nodes}
    matrix,_ = rigid_patch_matrix([nodes[n] for n in references], origin)
    selected = matrix[[0,1,2,4,5,8]]
    # Constrain generalized X/Y translation and roll/yaw, not arbitrary shell
    # translations: pinning an off-axis shell Z DOF also restrains heave/pitch.
    inverse = np.linalg.inv(selected)
    constraints = inverse[[0,1,3,5]]
    dependent = [0,1,3,5]
    support = [2,4]
    relations = -np.linalg.solve(constraints[:,dependent],constraints[:,support])
    released = selected[:,[2,4]]
    if not np.allclose(released[dependent],relations @ released[support],atol=1e-10):
        raise ValueError('Trim constraints suppress a required heave/pitch rigid motion.')
    equations = np.zeros((4, 6))
    equations[:, dependent] = np.eye(4)
    equations[:, support] = -relations
    rigid_constraints = equations @ selected
    scale = max(np.max(np.abs(rigid_constraints)), 1.)
    if np.linalg.matrix_rank(rigid_constraints / scale, tol=1e-10) != 4:
        raise ValueError('Trim constraints must remove exactly four rigid motions.')
    if not np.allclose(rigid_constraints[:, [2, 4]], 0., atol=1e-10 * scale):
        raise ValueError('Trim rigid nullspace is not pure heave and pitch.')
    return relations
