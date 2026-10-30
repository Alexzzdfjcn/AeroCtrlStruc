"""Read-only, physical modal screens. Support-node metrics are not native GAF."""

import csv
from pathlib import Path

import numpy as np

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.wide_mach_atmosphere import G0


def element_roles(path, model):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids = [int(r['element_id']) for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(model.elements):
        raise ValueError('Current role records must cover every material element exactly once.')
    return {int(r['element_id']): r for r in rows}


def skin_areas(model, roles):
    regions = {}
    for eid, row in roles.items():
        if row['role'] != 'skin_shell':
            continue
        element = model.elements[eid]
        if element.type != 'CTRIA3':
            raise ValueError('This modal screen requires the actual triangular skin.')
        xyz = np.array([model.nodes[n].xyz for n in element.node_ids])
        area = np.linalg.norm(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0]))/2
        if not np.isfinite(area) or area <= 0:
            raise ValueError('Nonfinite or zero-area skin element.')
        weights = regions.setdefault(row['owner_components'], {})
        for nid in element.node_ids:
            weights[nid] = weights.get(nid, 0.)+area/3
    if 'fuselage' not in regions or len(regions) != 10:
        raise ValueError('Expected fuselage plus nine physical aerodynamic skin regions.')
    return regions


def rms_translations(values, positions, weights):
    ids = sorted(weights)
    u = values[:, [positions[n] for n in ids], :3]
    area = np.array([weights[n] for n in ids])
    return np.sqrt(np.einsum('mnc,n,mnc->m', u, area, u)/area.sum())


def virtual_imu(model, basis, cg, body_weights, *, half_window_m=.5):
    """Define a local area-mean virtual measurement without adding an FE constraint."""
    cg = np.asarray(cg)
    positions = {int(n): i for i, (n, kind) in enumerate(basis.node_gridtype) if kind == 1}
    ids = sorted(n for n in body_weights if abs(model.nodes[n].xyz[0]-cg[0]) <= half_window_m)
    if len(ids) < 3:
        raise ValueError('Virtual IMU has insufficient body skin support in its defined window.')
    xyz = np.array([model.nodes[n].xyz for n in ids])
    design, scale = rigid_patch_matrix(xyz, cg)
    weights = np.repeat(np.array([body_weights[n] for n in ids]), 3)
    weights /= weights.sum()
    weighted = design*np.sqrt(weights[:, None])
    if np.linalg.matrix_rank(weighted) != 6:
        raise ValueError('Virtual IMU cannot identify six local reference motions.')
    operator = np.linalg.pinv(weighted, rcond=1e-12)*np.sqrt(weights)[None, :]
    values = basis.data[:, [positions[n] for n in ids], :3].reshape(len(basis.modes), -1).T
    motion = operator@values
    residual = np.linalg.norm((design@motion-values)*np.sqrt(weights[:, None]), axis=0)
    residual /= np.maximum(np.linalg.norm(values*np.sqrt(weights[:, None]), axis=0), 1e-30)
    slopes, displacement = motion[4]/scale, motion[2]
    info = dict(definition='LOCAL_FUSELAGE_SKIN_AREA_MEAN_VIRTUAL_IMU', surrogate=True,
        origin_basic_m=cg.tolist(), half_window_m=half_window_m, node_count=len(ids),
        coordinate_system='BASIC; +Y pitch; +Z normal translation',
        kinematic_rank=6, condition_number=float(np.linalg.cond(weighted)),
        rigid_reproduction_residual=float(np.linalg.norm(operator@design-np.eye(6))),
        old_grid_11040321_present=11040321 in model.nodes,
        warning='Patch-fit residual describes elastic motion averaging, not an FE constraint error.')
    supports = [dict(grid=n, x_m=float(model.nodes[n].xyz[0]), y_m=float(model.nodes[n].xyz[1]),
        z_m=float(model.nodes[n].xyz[2]), area_weight_m2=body_weights[n]) for n in ids]
    return slopes, displacement, residual, info, supports


def modal_screen(model, aero, basis, modes, roles, cg):
    if list(basis.modes) != list(range(1, 51)) or not np.isfinite(basis.data).all():
        raise ValueError('Physical OP2 must contain 50 finite normal modes in native order.')
    positions = {int(n): i for i, (n, kind) in enumerate(basis.node_gridtype) if kind == 1}
    if set(model.nodes)-positions.keys():
        raise ValueError('Physical modal OP2 lacks structural GRID points.')
    regions = skin_areas(model, roles)
    nodal = {}
    for weights in regions.values():
        for n, area in weights.items():
            nodal[n] = nodal.get(n, 0.)+area
    support_ids = sorted({n for card in aero.sets.values() for n in card.ids})
    if not support_ids or any(n not in nodal for n in support_ids):
        raise ValueError('Aerodynamic support includes a node outside the actual skin.')
    support = {n: nodal[n] for n in support_ids}
    body = rms_translations(basis.data, positions, regions['fuselage'])
    total = rms_translations(basis.data, positions, nodal)
    support_rms = rms_translations(basis.data, positions, support)
    body_area = sum(regions['fuselage'].values())
    total_area = sum(nodal.values())
    body_fraction = body*body*body_area/np.maximum(total*total*total_area, 1e-30)
    pitch, normal, residual, imu, imu_support = virtual_imu(model, basis, cg, regions['fuselage'])
    surface_rows, region_rms = [], {}
    for component, weights in regions.items():
        region_rms[component] = rms_translations(basis.data, positions, weights)
        for i in range(6, 50):
            surface_rows.append(dict(mode_id=i+1, component=component,
                skin_area_m2=sum(weights.values()), translation_area_rms=region_rms[component][i],
                source='SOL103_OP2_PHYSICAL_SKIN_TRANSLATIONS', native_aero_phi_status='NOT_AVAILABLE'))
    rows = []
    for i in range(6, 50):
        omega = 2*np.pi*modes[i+1]['frequency_hz']
        rows.append(dict(mode_id=i+1, frequency_hz=modes[i+1]['frequency_hz'],
            aero_support_translation_area_rms=support_rms[i],
            fuselage_skin_translation_area_rms=body[i], fuselage_skin_displacement_fraction=body_fraction[i],
            elevator_skin_translation_area_rms=region_rms['elev'][i],
            imu_pitch_slope_rad_per_modal_coordinate=pitch[i],
            imu_normal_displacement_m_per_modal_coordinate=normal[i],
            imu_natural_pitch_rate_rad_s_per_modal_coordinate=abs(omega*pitch[i]),
            imu_natural_normal_load_factor_per_modal_coordinate=abs(omega*omega*normal[i]/G0),
            imu_patch_fit_relative_residual=residual[i],
            aero_modal_participation_norm=None, qee_row_frobenius_norm=None,
            elevator_generalized_control_force_norm=None,
            all_mach_max_damping_g=None, existing_30km_modal_branch_max_g=None,
            existing_30km_max_source_mode_weight_in_growing_rigid_oscillation=None,
            aerodynamic_silence_status='NOT_CONFIRMED_GAF_MISSING', retained='PENDING_STEP2',
            screening_status='GEOMETRIC_AND_VIRTUAL_SENSOR_PRELIMINARY_ONLY'))
    # A transparent preliminary score, not the requested three-channel final score.
    for row in rows:
        scores = []
        for name in ('aero_support_translation_area_rms', 'imu_natural_pitch_rate_rad_s_per_modal_coordinate',
                     'imu_natural_normal_load_factor_per_modal_coordinate'):
            maximum = max(r[name] for r in rows)
            scores.append(row[name]/maximum if maximum else 0.)
        row['preliminary_geometry_sensor_score'] = sum(scores)/len(scores)
    order = sorted(rows, key=lambda r: (-r['preliminary_geometry_sensor_score'], r['mode_id']))
    for rank, row in enumerate(order, 1):
        row['preliminary_rank'] = rank
    # A 0.1% frequency-neighborhood label is a screen, not an accuracy gate.
    groups = []
    for row in rows:
        if not groups or row['frequency_hz']/groups[-1][-1]['frequency_hz']-1 > .001:
            groups.append([])
        groups[-1].append(row)
    for group in groups:
        label = ';'.join(str(r['mode_id']) for r in group)
        support_norm = np.linalg.norm([r['aero_support_translation_area_rms'] for r in group])
        pitch_norm = np.linalg.norm([r['imu_pitch_slope_rad_per_modal_coordinate'] for r in group])
        normal_norm = np.linalg.norm([r['imu_normal_displacement_m_per_modal_coordinate'] for r in group])
        for row in group:
            row.update(frequency_neighborhood_mode_ids=label,
                subspace_support_rms_frobenius=float(support_norm),
                subspace_imu_pitch_slope_norm=float(pitch_norm),
                subspace_imu_normal_displacement_norm=float(normal_norm))
    return rows, surface_rows, imu, imu_support, dict(skin_region_count=len(regions),
        aero_support_node_count=len(support_ids), fuselage_skin_node_count=len(regions['fuselage']),
        fuselage_skin_dominated_mode_ids_gt90pct=[r['mode_id'] for r in rows
            if r['fuselage_skin_displacement_fraction'] > .9],
        support_rms_min=min(r['aero_support_translation_area_rms'] for r in rows),
        support_rms_max=max(r['aero_support_translation_area_rms'] for r in rows),
        modal_translation_units='m per native MASS-normalized modal coordinate')
