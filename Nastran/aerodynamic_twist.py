"""Actual trim chord rotations from interpolated structural translations (SI)."""

from __future__ import annotations

import numpy as np

from Nastran.structure_sections import SKIN_PIDS
from Nastran.wingbox_stiffness import fit_motion


def fit_rigid_pose(points, displaced):
    points, displaced = np.asarray(points), np.asarray(displaced)
    a, b = points.mean(axis=0), displaced.mean(axis=0)
    if np.linalg.matrix_rank(points-a, tol=1e-9) < 2:
        raise ValueError('A non-collinear root section is required.')
    u, _, vt = np.linalg.svd((points-a).T@(displaced-b))
    rotation = vt.T@np.diag([1., 1., np.linalg.det(vt.T@u.T)])@u.T
    residual = displaced-((points-a)@rotation.T+b)
    return a, b, rotation, float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def chord_rotation(points, displaced):
    """Constant-BASIC-Y sections; positive incidence raises LE relative to TE."""
    chord = points[1]-points[0]
    chord = chord.copy(); chord[1] = 0.
    length = np.linalg.norm(chord)
    if length < 1e-4:
        raise ValueError('Degenerate aerodynamic chord.')
    tangent = chord/length
    normal = np.cross(tangent, [0., 1., 0.])
    deformed = displaced[1]-displaced[0]
    return float(-np.arctan2(deformed@normal, deformed@tangent)), length


def cut_stencil(model, pids, y, *, surface_index=None):
    """Intersect actual skin triangles; preserve linear nodal interpolation."""
    hits = {}
    if surface_index is None:
        elements = [e for e in model.elements.values() if e.type == 'CTRIA3' and e.pid in pids]
        indices = np.asarray([e.node_ids for e in elements])
        points = np.asarray([[model.nodes[n].xyz for n in ids] for ids in indices])
    else:
        indices = np.concatenate([surface_index[pid][0] for pid in sorted(pids)])
        points = np.concatenate([surface_index[pid][1] for pid in sorted(pids)])
    if not len(indices):
        raise ValueError(f'No skin triangles for section at y={y}.')
    selected = (points[:, :, 1].min(axis=1) <= y+1e-9) & (points[:, :, 1].max(axis=1) >= y-1e-9)
    for ids, xyz in zip(indices[selected], points[selected]):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = xyz[i], xyz[j]
            if abs(a[1]-y) < 1e-9:
                hits[tuple(np.round(a, 8))] = (a, (ids[i], ids[i], 0.))
            if (a[1]-y)*(b[1]-y) < 0 and abs(b[1]-a[1]) > 1e-9:
                t = float((y-a[1])/(b[1]-a[1]))
                point = a+t*(b-a)
                hits[tuple(np.round(point, 8))] = (point, (ids[i], ids[j], t))
    if len(hits) < 3:
        raise ValueError(f'No complete structural section at y={y}.')
    values = list(hits.values())
    xyz = np.asarray([v[0] for v in values])
    end_groups = []
    for x in (xyz[:, 0].min(), xyz[:, 0].max()):
        candidates = np.flatnonzero(abs(xyz[:, 0]-x) < 1e-6)
        end_groups.append(sorted({int(candidates[np.argmin(xyz[candidates, 2])]),
                                  int(candidates[np.argmax(xyz[candidates, 2])])}))
    ends = np.asarray([xyz[ids].mean(axis=0) for ids in end_groups])
    chord_rotation(ends, ends)
    return dict(xyz=xyz, weights=[v[1] for v in values], end_groups=end_groups)


def interpolate(stencil, translations):
    return np.asarray([(1-t)*translations[a]+t*translations[b] for a, b, t in stencil['weights']])


def prepare_sections(model, measurements):
    sections = []
    surface_index = {}
    for pid in (3, 4, 6, 7, 8, 10):
        indices = np.asarray([e.node_ids for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == pid])
        points = np.asarray([[model.nodes[n].xyz for n in ids] for ids in indices])
        surface_index[pid] = (indices, points)
    for side, measurement in measurements.items():
        sign = measurement['sign']
        names = ('l_wing', 'l_m_wing', 'l_aileron') if sign < 0 else ('r_wing', 'r_m_wing', 'r_aileron')
        root = abs(float(measurement['root']['center'][1]))
        tip = abs(float(measurement['geometric_tip_y_m'])) if 'geometric_tip_y_m' in measurement else max(
            abs(model.nodes[n].xyz[1]) for e in model.elements.values() if e.pid == SKIN_PIDS[names[1]] for n in e.node_ids)
        requested = sorted({*np.linspace(root, tip, 41),
                            *[abs(float(s['center'][1])) for s in measurement['stations']],
                            5.-1e-4, 5.+1e-4})
        stations = []
        for span in requested:
            span = root if abs(span-root) < 1e-6 else (tip if abs(span-tip) < 1e-6 else span)
            if not stations or span-stations[-1] > 1e-6:
                stations.append(span)
        for span in stations:
            if not root-1e-8 <= span <= tip+1e-8:
                continue
            component = names[0] if span < 5. else names[1]
            for kind in ('LOAD_BEARING_SURFACE', 'COMPLETE_WING_CHORD'):
                pids = {SKIN_PIDS[component]}
                if kind == 'COMPLETE_WING_CHORD' and span < 5.:
                    pids.add(SKIN_PIDS[names[2]])
                # A geometrically degenerate endpoint is replaced by the last
                # complete section; its actual measurement location is recorded.
                # A cap's outermost Y can intersect only part of a slightly
                # nonplanar end face. Use the common inboard limiting section.
                y = sign*(tip-1e-4 if abs(span-tip) < 1e-6 else span)
                try:
                    stencil = cut_stencil(model, pids, y, surface_index=surface_index)
                except ValueError:
                    if abs(span-tip) > 1e-8:
                        raise
                    y = sign*(tip-1e-4)
                    stencil = cut_stencil(model, pids, y, surface_index=surface_index)
                sections.append(dict(side=side, component=component, chord_definition=kind,
                    y_m=y, requested_y_m=sign*span,
                    sampling_position_status='INBOARD_TIP_LIMIT' if abs(span-tip) < 1e-6 else 'ACTUAL_SECTION',
                    span_fraction=(abs(y)-root)/(tip-root), root_y_m=sign*root,
                    geometric_tip_y_m=sign*tip, stencil=stencil))
    return sections


def extract_twist(model, table, sections, *, variant, case):
    if table.data.shape[0] != 1 or not np.isfinite(table.data).all():
        raise ValueError('Expected one finite static trim displacement table.')
    translations = {int(n): np.asarray(table.data[0, i, :3], dtype=float)
                    for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    required = {n for s in sections for a, b, _ in s['stencil']['weights'] for n in (a, b)}
    if not required.issubset(translations):
        raise ValueError('OP2 omits structural GRID required by an aerodynamic section.')
    roots = {}
    for side in ('left', 'right'):
        root = min((s for s in sections if s['side'] == side and s['chord_definition'] == 'LOAD_BEARING_SURFACE'),
                   key=lambda s: abs(s['y_m']))
        stencil = root['stencil']
        roots[side] = fit_rigid_pose(stencil['xyz'], stencil['xyz']+interpolate(stencil, translations))
    rows = []
    for section in sections:
        stencil = section['stencil']
        xyz = stencil['xyz']; u = interpolate(stencil, translations)
        a, b, rotation, root_residual = roots[section['side']]
        relative = (xyz+u-b)@rotation+a
        groups = stencil['end_groups']
        points = np.asarray([xyz[ids].mean(axis=0) for ids in groups])
        edge_u = np.asarray([u[ids].mean(axis=0) for ids in groups])
        relative_ends = np.asarray([relative[ids].mean(axis=0) for ids in groups])
        raw_angle, chord = chord_rotation(points, points+edge_u)
        relative_angle, _ = chord_rotation(points, relative_ends)
        motion, residual = fit_motion(xyz, u)
        rel_motion, rel_residual = fit_motion(xyz, relative-xyz)
        row = {k: v for k, v in section.items() if k != 'stencil'}
        row.update(variant=variant, case=case, chord_m=chord,
            front_x_m=float(points[0, 0]), front_z_m=float(points[0, 2]),
            rear_x_m=float(points[1, 0]), rear_z_m=float(points[1, 2]),
            front_ux_m=float(edge_u[0, 0]), front_uy_m=float(edge_u[0, 1]), front_uz_m=float(edge_u[0, 2]),
            rear_ux_m=float(edge_u[1, 0]), rear_uy_m=float(edge_u[1, 1]), rear_uz_m=float(edge_u[1, 2]),
            rear_minus_front_uz_m=float(edge_u[1, 2]-edge_u[0, 2]),
            raw_twist_deg=float(np.rad2deg(raw_angle)), relative_twist_deg=float(np.rad2deg(relative_angle)),
            fitted_section_twist_deg=float(np.rad2deg(motion[4])),
            relative_fitted_section_twist_deg=float(np.rad2deg(rel_motion[4])),
            edge_definition='MIDPOINT_OF_UPPER_LOWER_EXTREME_SURFACE_INTERSECTIONS',
            raw_section_heave_m=float(motion[2]), relative_section_heave_m=float(rel_motion[2]),
            section_fit_residual_m=residual, relative_section_fit_residual_m=rel_residual,
            root_fit_residual_m=root_residual, status='EXTRACTED')
        rows.append(row)
    return rows


def twist_metrics(rows):
    rows = [r for r in rows if r['chord_definition'] == 'COMPLETE_WING_CHORD']
    if not rows:
        raise ValueError('No complete-wing twist results.')
    result = {}
    for side in ('left', 'right'):
        current = sorted((r for r in rows if r['side'] == side), key=lambda r: abs(r['y_m']))
        peak = max(current, key=lambda r: abs(r['relative_twist_deg']))
        result[side+'_max_relative_twist_deg'] = peak['relative_twist_deg']
        result[side+'_max_twist_y_m'] = peak['y_m']
        result[side+'_tip_relative_heave_m'] = current[-1]['relative_section_heave_m']
        span = np.array([abs(r['y_m']) for r in current]); weights = np.array([r['chord_m'] for r in current])
        values = np.array([r['relative_twist_deg'] for r in current])
        result[side+'_twist_rms_deg'] = float(np.sqrt(np.trapz(values**2*weights, span)/np.trapz(weights, span)))
    return result
