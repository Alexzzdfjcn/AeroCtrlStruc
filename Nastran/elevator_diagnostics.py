"""Relative motion against the elevator's own upper/lower skin triangles."""

from __future__ import annotations

from Nastran.output_layout import open_result

import csv

import numpy as np


def surface_interpolation(triangles, point, axes=(0, 1, 2)):
    triangles = np.asarray(triangles, dtype=float)[:, :, axes]
    p = np.asarray(point)[list(axes)]
    a = triangles[:, 0, :2]
    u = triangles[:, 1, :2] - a
    v = triangles[:, 2, :2] - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    usable = np.abs(det) > 1e-12
    delta = p[:2] - a
    s = np.divide(delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0], det,
                  out=np.full(len(det), -1.), where=usable)
    t = np.divide(u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0], det,
                  out=np.full(len(det), -1.), where=usable)
    inside = usable & (s >= -1e-7) & (t >= -1e-7) & (s + t <= 1 + 1e-7)
    indices = np.flatnonzero(inside)
    if not len(indices):
        raise ValueError(f'Elevator internal node {tuple(point)} has no skin interpolation triangle.')
    weights = np.column_stack((1-s-t, s, t))
    heights = np.einsum('ij,ij->i', triangles[:, :, 2], weights)
    lower = indices[np.argmin(heights[indices])]
    upper = indices[np.argmax(heights[indices])]
    height = heights[upper] - heights[lower]
    if height < 1e-8:
        raise ValueError(f'Elevator skin thickness envelope is degenerate at {tuple(point)}.')
    fraction = (p[2] - heights[lower]) / height
    return lower, weights[lower], upper, weights[upper], float(fraction), float(height)


def write_elevator_internal_mode_summary(op2_path, mesh, model, config, output_path):
    from pyNastran.op2.op2 import OP2
    from Nastran.beam_shell_connections import rigid_patch_matrix
    from scipy.spatial import cKDTree

    fields = ['mode', 'frequency_hz', 'skin_p95_translation', 'internal_max_to_p95_ratio',
              'max_relative_to_skin_over_skin_p95', 'p95_relative_to_skin_over_skin_p95',
              'max_rotation_mismatch_times_height_over_skin_p95', 'max_relative_grid',
              'max_rotation_grid', 'interpolated_node_count', 'status']
    rows = []
    if model is not None and any(c.component_name == 'elev' for c in mesh.components):
        op2 = OP2(debug=False, log=None)
        op2.read_op2(str(op2_path), build_dataframe=False)
        result = next(iter(op2.eigenvectors.values()))
        index = {int(n): i for i, n in enumerate(result.node_gridtype[:, 0])}
        axes = tuple({'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map[k]]
                     for k in ('longitudinal', 'lateral', 'vertical'))
        elements = [e for e in mesh.elements if e.zone_name.lower() == 'elev']
        triangle_ids = [[mesh.node_by_ref(n).structural_nid for n in e.node_refs] for e in elements]
        skin = {n.structural_nid: np.asarray(n.xyz) for n in mesh.nodes if n.zone_name.lower() == 'elev'}
        triangles = np.asarray([[skin[n] for n in ids] for ids in triangle_ids])
        selected = {nid for e in model.internal_shell_elements
                    if e.component_name.startswith('internal_control_surface_')
                    and 'elev' in model.internal_element_owner_components.get(e.eid, [])
                    for nid in e.node_ids}
        internal = [n for n in model.beam_nodes if n.nid in selected and n.nid in index]
        samples = [surface_interpolation(triangles, n.xyz, axes) for n in internal]
        skin_ids = sorted(skin)
        skin_points = np.asarray([skin[n] for n in skin_ids])
        nearest = cKDTree(skin_points).query([n.xyz for n in internal], k=min(8, len(skin_ids)))[1]
        fits = [rigid_patch_matrix(skin_points[np.atleast_1d(patch)], np.asarray(n.xyz))
                for n, patch in zip(internal, nearest)]
        for mode_index, mode in enumerate(result.modes):
            if int(mode) <= 6:
                continue
            data = result.data[mode_index].astype(float)
            scale = max(float(np.percentile(np.linalg.norm(data[[index[n] for n in skin_ids], :3], axis=1), 95)), 1e-20)
            relative, rotations = [], []
            magnitudes = np.linalg.norm(data[[index[n.nid] for n in internal], :3], axis=1)
            for node, sample, patch, (design, length) in zip(internal, samples, nearest, fits):
                low, wl, high, wh, fraction, height = sample
                ul = wl @ data[[index[n] for n in triangle_ids[low]], :3]
                uh = wh @ data[[index[n] for n in triangle_ids[high]], :3]
                expected = (1-fraction)*ul + fraction*uh
                relative.append(float(np.linalg.norm(data[index[node.nid], :3]-expected)/scale))
                patch_u = data[[index[skin_ids[i]] for i in np.atleast_1d(patch)], :3]
                fitted = np.linalg.lstsq(design, patch_u.reshape(-1), rcond=None)[0][3:] / length
                rotations.append(float(np.linalg.norm(data[index[node.nid], 3:]-fitted)*height/scale))
            maximum = max(relative, default=0.)
            rotation = max(rotations, default=0.)
            rows.append({
                'mode': int(mode), 'frequency_hz': float(np.sqrt(max(result.eigns[mode_index], 0.))/(2*np.pi)),
                'skin_p95_translation': scale,
                'internal_max_to_p95_ratio': float(magnitudes.max()/max(np.percentile(magnitudes, 95), 1e-20)),
                'max_relative_to_skin_over_skin_p95': maximum,
                'p95_relative_to_skin_over_skin_p95': float(np.percentile(relative, 95)),
                'max_rotation_mismatch_times_height_over_skin_p95': rotation,
                'max_relative_grid': internal[int(np.argmax(relative))].nid,
                'max_rotation_grid': internal[int(np.argmax(rotations))].nid,
                'interpolated_node_count': len(internal),
                'status': 'PASS' if maximum <= .50 else 'FAIL',
            })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open_result(output_path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return output_path
