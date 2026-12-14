"""Explicit preliminary rectangles and a read-only audit of frozen MA37 geometry.

The generated models contain structure and coupling only.  The verification
workflow gates physical acceptance on geometry; a separate, explicitly labelled
modal screening workflow may solve geometry-unaccepted diagnostic models.
"""

from __future__ import annotations

from Nastran.output_layout import open_result, read_result_text

import copy
import csv
import io
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


SOURCE = Path('output/MA37_analysis')
TARGET_PREFIXES = ('internal_wing', 'internal_control_surface',
                   'internal_horizontal_tail', 'internal_tail')
SKIN_PIDS = {'elev': 1, 'fuselage': 2, 'l_aileron': 3, 'l_m_wing': 4,
             'l_tail': 5, 'l_wing': 6, 'r_aileron': 7, 'r_m_wing': 8,
             'r_tail': 9, 'r_wing': 10, 'l_rudder': 11, 'r_rudder': 12}


def rectangle_section(area: float, aspect_ratio: float = 5.0) -> dict:
    """Saint-Venant torsion for a solid rectangle, not its polar inertia.

    Local y is the width direction.  I1 is int(y**2 dA), I2=int(z**2 dA).
    The odd-term series is converged to considerably beyond BDF print accuracy.
    """
    if not math.isfinite(area) or area <= 0 or aspect_ratio < 1:
        raise ValueError('Rectangle area must be positive and width/thickness >= 1.')
    b, t = math.sqrt(area*aspect_ratio), math.sqrt(area/aspect_ratio)
    odd = np.arange(1, 20000, 2, dtype=float)
    correction = 192*t/(math.pi**5*b)*float(np.sum(np.tanh(odd*math.pi*b/(2*t))/odd**5))
    return dict(area_m2=area, b_m=b, t_m=t, i1_m4=t*b**3/12,
                i2_m4=b*t**3/12, jt_m4=b*t**3*(1-correction)/3)


def _get(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def _csv(path):
    with open_result(path, encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _read_model(source):
    from pyNastran.bdf.bdf import read_bdf
    text = read_result_text(source/'structure_model_modal.bdf', encoding='ascii')
    text = ''.join(line for line in text.splitlines(keepends=True) if not line.startswith(
        ('$ Active mass case:', '$ Structural mass:', '$ Target total mass:')))
    text += '\n'+read_result_text(source/'surface_beam_modal_coupling.bdf', encoding='ascii')
    return read_bdf(io.StringIO(text), punch=True, xref=False, validate=False, debug=False)


def remove_added_mass(model):
    """This workflow uses only shell/beam material self-weight."""
    model.nsms.clear()
    model.nsmadds.clear()
    model.masses.clear()
    for prop in model.properties.values():
        if hasattr(prop, 'nsm'):
            prop.nsm = np.zeros_like(prop.nsm) if isinstance(prop.nsm, np.ndarray) else 0.0
    return model


def nominal_area(role, config):
    spar = float(_get(config, 'internal_wing_spar_area', .008))
    if role == 'internal_wing_root_carrythrough_cap':
        return float(_get(config, 'wing_root_carrythrough_cap_area', .008))
    if 'rib' in role:
        return float(_get(config, 'internal_wing_rib_area', .004))
    if 'web_stringer' in role:
        key = 'control_surface' if 'control_surface' in role else 'horizontal_tail'
        scale = _get(config, 'internal_box_layouts', {}).get(key, {}).get(
            'web_midheight_stringer_scale', .25 if key == 'control_surface' else .1)
        return spar*float(scale)
    if 'root_carrythrough_stringer' in role:
        # This frozen role used the fuselage-longeron nominal area times 0.4,
        # without the tail enhancement.  Retain that documented size ratio.
        return float(_get(config, 'internal_fuselage_longeron_area', .005))*.4
    if 'horizontal_tail_root_carrythrough' in role:
        return spar*float(_get(config, 'tail_root_carrythrough_cap_scale', 1.0))
    return spar


def beam_axes(a, b, width_direction):
    x = np.asarray(b)-a
    length = float(np.linalg.norm(x))
    if length <= 1e-12:
        raise ValueError('Zero-length beam.')
    x /= length
    y = np.asarray(width_direction, dtype=float)-np.dot(width_direction, x)*x
    if np.linalg.norm(y) <= 1e-10:
        raise ValueError('Beam width direction is parallel to its axis.')
    y /= np.linalg.norm(y)
    return x, y, np.cross(x, y)


def rectangle_corners(a, b, y, z, width, thickness, wa=None, wb=None):
    wa = np.zeros(3) if wa is None else np.asarray(wa)
    wb = np.zeros(3) if wb is None else np.asarray(wb)
    return np.array([a+s*(b-a)+(1-s)*wa+s*wb+v*width*y/2+w*thickness*z/2
                     for s in (0., .5, 1.) for v in (-1., 1.) for w in (-1., 1.)])


def section_volumes_overlap(first, second, tolerance=1e-8):
    """Separating-axis test for two linearly offset rectangular prisms."""
    first, second = np.asarray(first), np.asarray(second)
    # Corner order has four corners per span position; the last four are tip.
    edges = [np.array([p[-4]-p[0], p[2]-p[0], p[1]-p[0]]) for p in (first, second)]
    axes = np.vstack([np.cross(e[[0, 0, 1]], e[[1, 2, 2]]) for e in edges]+
        [np.cross(edges[0][:, None, :], edges[1][None, :, :]).reshape(9, 3)])
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-14]/norms[norms > 1e-14, None]
    a, b = first@axes.T, second@axes.T
    penetration = np.minimum(a.max(axis=0), b.max(axis=0))-np.maximum(a.min(axis=0), b.min(axis=0))
    return (False, 0.) if np.any(penetration <= tolerance) else (True, float(penetration.min()))


def cap_shell_material_overlap(corners, triangle, thickness, tolerance=1e-8):
    """Exact SAT for a rectangular cap prism and a uniform triangular shell prism."""
    corners, triangle = np.asarray(corners), np.asarray(triangle)
    normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
    length = float(np.linalg.norm(normal))
    if (not np.isfinite(corners).all() or not np.isfinite(triangle).all()
            or not math.isfinite(thickness) or thickness <= 0 or length <= 1e-14):
        raise ValueError('Shell material prism has incomplete or degenerate geometry.')
    normal /= length
    prism = np.vstack((triangle-normal*thickness/2, triangle+normal*thickness/2))
    triangle_edges = np.roll(triangle, -1, axis=0)-triangle
    shell_edges = np.vstack((triangle_edges, normal))
    shell_axes = np.vstack((normal, np.cross(triangle_edges, normal)))
    cap_edges = np.array([corners[-4]-corners[0], corners[2]-corners[0], corners[1]-corners[0]])
    cap_axes = np.cross(cap_edges[[0, 0, 1]], cap_edges[[1, 2, 2]])
    return _cap_prism_overlap(corners, cap_edges, cap_axes, prism, shell_edges, shell_axes, tolerance)


def _cap_prism_overlap(corners, cap_edges, cap_axes, prism, shell_edges, shell_axes, tolerance=1e-8):
    axes = np.vstack((cap_axes, shell_axes,
                      np.cross(cap_edges[:, None, :], shell_edges[None, :, :]).reshape(-1, 3)))
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-14]/norms[norms > 1e-14, None]
    first, second = corners@axes.T, prism@axes.T
    penetration = np.minimum(first.max(axis=0), second.max(axis=0))-np.maximum(
        first.min(axis=0), second.min(axis=0))
    return (False, 0.) if np.any(penetration <= tolerance) else (True, float(penetration.min()))


def wall_offset(point, wall, y, z, width, thickness):
    """Separate the complete rectangle from shell material along the wall normal."""
    closest, inward, shell_thickness, _ = wall
    dot = float(np.dot(z, inward))
    if abs(dot) <= .1:
        raise ValueError('End wall normal cannot share the fixed beam section.')
    half_extent = (width*abs(np.dot(y, inward))+thickness*abs(dot))/2
    target = closest+z*(half_extent+shell_thickness/2+1e-6)/dot
    return target-point


def _shell_material_audit(model, corner_by_eid, sections):
    """Check all neighboring skin/web shell volumes, including nonowner components."""
    rows, shells, triangles, thicknesses = [], [], [], []
    for element in model.elements.values():
        if element.type != 'CTRIA3':
            continue
        prop = model.properties[element.pid]
        thickness = float(prop.t)
        triangle = np.array([model.nodes[n].xyz for n in element.node_ids])
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        norm = float(np.linalg.norm(normal))
        if (not np.isfinite(triangle).all() or not math.isfinite(thickness) or thickness <= 0
                or not math.isfinite(float(element.zoffset))
                or norm <= 1e-14 or any(getattr(element, name, None) is not None for name in ('T1', 'T2', 'T3'))):
            rows.append(dict(element_id='', paired_shell_element_id=element.eid,
                status='MATERIAL_OVERLAP_UNRESOLVED', reason='SHELL_MATERIAL_PRISM_GEOMETRY_NOT_SUPPORTED'))
            continue
        normal /= norm
        triangle = triangle+normal*float(element.zoffset)
        shells.append(element); triangles.append(triangle); thicknesses.append(thickness)
    if not triangles:
        rows.append(dict(element_id='', status='MATERIAL_OVERLAP_UNRESOLVED', reason='NO_SHELL_MATERIAL_PRISMS'))
        return rows
    triangles, thicknesses = np.array(triangles), np.array(thicknesses)
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    vertices = np.concatenate((triangles-normals[:, None, :]*thicknesses[:, None, None]/2,
                               triangles+normals[:, None, :]*thicknesses[:, None, None]/2), axis=1)
    triangle_edges = np.roll(triangles, -1, axis=1)-triangles
    shell_edges = np.concatenate((triangle_edges, normals[:, None, :]), axis=1)
    shell_axes = np.concatenate((normals[:, None, :], np.cross(triangle_edges, normals[:, None, :])), axis=1)
    lower, upper = vertices.min(axis=1), vertices.max(axis=1)
    maximum_radius = float(np.max(np.linalg.norm(vertices-centers[:, None, :], axis=2)))
    tree = cKDTree(centers)
    by_eid = {row['eid']: row for row in sections}
    for eid, corners in corner_by_eid.items():
        low, high = corners.min(axis=0), corners.max(axis=0)
        center = (low+high)/2
        ids = np.array(tree.query_ball_point(center, np.linalg.norm((high-low)/2)+maximum_radius), dtype=int)
        if not len(ids):
            continue
        ids = ids[np.all(np.minimum(upper[ids], high)-np.maximum(lower[ids], low) > 1e-8, axis=1)]
        cap_edges = np.array([corners[-4]-corners[0], corners[2]-corners[0], corners[1]-corners[0]])
        cap_axes = np.cross(cap_edges[[0, 0, 1]], cap_edges[[1, 2, 2]])
        for index in ids:
            overlaps, penetration = _cap_prism_overlap(corners, cap_edges, cap_axes, vertices[index],
                shell_edges[index], shell_axes[index])
            if overlaps:
                section = by_eid[eid]
                section['material_overlap_status'] = 'MATERIAL_OVERLAP_UNRESOLVED'
                rows.append(dict(element_id=eid, paired_shell_element_id=shells[index].eid,
                    component=section['component'], role=section['role'], width_m=section['b_m'],
                    thickness_m=section['t_m'], shell_thickness_m=float(thicknesses[index]),
                    max_violation_m=penetration, status='MATERIAL_OVERLAP_UNRESOLVED',
                    reason='CAP_INTERSECTS_SHELL_MATERIAL; MATERIAL_UNION_NOT_DEFINED',
                    containment_method='AABB_KDTREE_AND_TRIANGULAR_SHELL_PRISM_SEPARATING_AXES'))
    return rows


def _closest_on_triangle(point, triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b-a, c-a
    n = np.cross(ab, ac)
    norm2 = np.einsum('ij,ij->i', n, n)
    projection = point-n*(np.einsum('ij,ij->i', point-a, n)/norm2)[:, None]
    v = projection-a
    d00 = np.einsum('ij,ij->i', ab, ab)
    d01 = np.einsum('ij,ij->i', ab, ac)
    d11 = np.einsum('ij,ij->i', ac, ac)
    d20 = np.einsum('ij,ij->i', v, ab)
    d21 = np.einsum('ij,ij->i', v, ac)
    denom = d00*d11-d01*d01
    u, w = (d11*d20-d01*d21)/denom, (d00*d21-d01*d20)/denom
    inside = (u >= -1e-10) & (w >= -1e-10) & (u+w <= 1+1e-10)
    candidates = [projection]
    for q, r in ((a, b), (b, c), (c, a)):
        edge = r-q
        ratio = np.clip(np.einsum('ij,ij->i', point-q, edge)/np.einsum('ij,ij->i', edge, edge), 0, 1)
        candidates.append(q+ratio[:, None]*edge)
    distances = np.array([np.sum((q-point)**2, axis=1) for q in candidates])
    distances[0, ~inside] = np.inf
    which = np.argmin(distances, axis=0)
    closest = np.array([candidates[int(k)][i] for i, k in enumerate(which)])
    return closest, distances[which, np.arange(len(triangles))]


class Surface:
    def __init__(self, model, elements):
        self.eids = np.array([e.eid for e in elements], dtype=int)
        self.triangles = np.array([[model.nodes[n].xyz for n in e.node_ids[:3]] for e in elements])
        self.centers = self.triangles.mean(axis=1)
        normal = np.cross(self.triangles[:, 1]-self.triangles[:, 0], self.triangles[:, 2]-self.triangles[:, 0])
        self.normals = normal/np.linalg.norm(normal, axis=1)[:, None]
        self.tree = cKDTree(self.centers)
        self.thickness = np.array([float(model.properties[e.pid].t) for e in elements])
        a, b, c = self.triangles[:, 0], self.triangles[:, 1], self.triangles[:, 2]
        self.xy_a = a[:, :2]
        self.xy_ab, self.xy_ac = (b-a)[:, :2], (c-a)[:, :2]
        self.xy_det = self.xy_ab[:, 0]*self.xy_ac[:, 1]-self.xy_ab[:, 1]*self.xy_ac[:, 0]

    def wall(self, point, axis, *, skin=True):
        # Looking only at nearby centers may miss a long facet.  Increase the
        # candidate set until it contains an admissible longitudinal wall.
        for count in (32, 128, len(self.eids)):
            _, ids = self.tree.query(point, k=min(count, len(self.eids)))
            ids = np.atleast_1d(ids)
            valid = np.abs(self.normals[ids]@axis) < .7
            if skin:
                valid &= np.abs(self.normals[ids, 2]) > .4
            ids = ids[valid]
            if len(ids):
                break
        if not len(ids):
            raise ValueError('No longitudinal wall found for beam section.')
        closest, dist2 = _closest_on_triangle(np.asarray(point), self.triangles[ids])
        k = int(np.argmin(dist2)); idx = int(ids[k])
        normal = self.normals[idx].copy()
        direction = point-closest[k]
        if abs(np.dot(direction, normal)) < 1e-10:
            direction = self.centers.mean(axis=0)-closest[k]
        if np.dot(direction, normal) < 0:
            normal *= -1
        return closest[k], normal, self.thickness[idx], int(self.eids[idx])

    def containment(self, points, tolerance=1e-9):
        """Actual triangle vertical intersections, including separated intervals.

        Skins are mid-surfaces.  A negative signed result is a penetration beyond
        that mid-surface; shell-material separation is checked independently.
        """
        result = []
        for point in points:
            d = point[:2]-self.xy_a
            valid = abs(self.xy_det) > 1e-14
            u = np.zeros(len(d)); v = u.copy()
            u[valid] = (d[valid, 0]*self.xy_ac[valid, 1]-d[valid, 1]*self.xy_ac[valid, 0])/self.xy_det[valid]
            v[valid] = (self.xy_ab[valid, 0]*d[valid, 1]-self.xy_ab[valid, 1]*d[valid, 0])/self.xy_det[valid]
            hits = valid & (u >= -tolerance) & (v >= -tolerance) & (u+v <= 1+tolerance)
            z = self.triangles[hits, 0, 2]+u[hits]*(self.triangles[hits, 1, 2]-self.triangles[hits, 0, 2])+v[hits]*(self.triangles[hits, 2, 2]-self.triangles[hits, 0, 2])
            z = np.unique(np.round(z, 10))
            if not len(z):
                _, ids = self.tree.query(point, k=min(64, len(self.eids)))
                _, dist2 = _closest_on_triangle(point, self.triangles[np.atleast_1d(ids)])
                result.append(-float(np.sqrt(np.min(dist2))))
                continue
            if len(z) < 2 or len(z) % 2:
                result.append(-math.inf)
                continue
            intervals = z.reshape(-1, 2)
            margins = np.minimum(point[2]-intervals[:, 0], intervals[:, 1]-point[2])
            result.append(float(max(margins)))
        return np.array(result)


def _owners(source):
    owners = {}
    with open_result(source/'diagnostics/internal_structure_containment.csv', encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['sample_index'] == '0':
                owners[int(row['element_id'])] = (row['component'], row['owner_components'].split())
    return owners


def _surface_groups(model):
    return {name: Surface(model, [e for e in model.elements.values()
             if e.type == 'CTRIA3' and e.pid == pid]) for name, pid in SKIN_PIDS.items()
             if name not in ('l_rudder', 'r_rudder') or any(
                 e.type == 'CTRIA3' and e.pid == pid for e in model.elements.values())}


def _model_mass(model):
    """Material-volume integration with beam centroid offsets and section inertia.

    pyNastran's CBEAM structural centroid calculation does not include WA/WB;
    therefore this independent bookkeeping integrates their shifted centerline.
    Native GRDPNT is a separate mandatory verification in the execution workflow.
    """
    total = 0.; first = np.zeros(3); second = np.zeros((3, 3)); by_role = {}
    for element in model.elements.values():
        if element.type not in ('CTRIA3', 'CBEAM'):
            continue
        prop = model.properties[element.pid]
        points = np.array([model.nodes[n].xyz for n in element.node_ids])
        if element.type == 'CTRIA3':
            normal = np.cross(points[1]-points[0], points[2]-points[0])
            area = np.linalg.norm(normal)/2
            normal /= 2*area
            rho = float(model.materials[prop.mid1].rho)
            mass = rho*float(prop.t)*area
            center = points.mean(axis=0)
            s = points.sum(axis=0)
            q = (points.T@points+np.outer(s, s))/12 + float(prop.t)**2*np.outer(normal, normal)/12
        else:
            rho = float(model.materials[prop.mid].rho)
            area = float(prop.A[0]); i1 = float(prop.i1[0]); i2 = float(prop.i2[0])
            direction = element.x if element.g0 is None else model.nodes[element.g0].xyz-points[0]
            x, y, z = beam_axes(points[0], points[1], direction)
            wa, wb = np.asarray(element.wa), np.asarray(element.wb)
            if element.offt not in (None, 'GGG') and (np.linalg.norm(wa)+np.linalg.norm(wb)) > 0:
                raise ValueError('Mass integration requires explicit global beam offsets.')
            a, b = points[0]+wa, points[1]+wb
            mass = rho*area*np.linalg.norm(b-a)
            center = (a+b)/2
            q = (np.outer(a, a)+np.outer(b, b))/3+(np.outer(a, b)+np.outer(b, a))/6
            q += i1/area*np.outer(y, y)+i2/area*np.outer(z, z)
        total += mass; first += mass*center; second += mass*q
        by_role[element.pid] = by_role.get(element.pid, 0.)+float(mass)
    if total <= 0:
        raise ValueError('Model self-weight is zero.')
    cg = first/total
    inertia = np.trace(second)*np.eye(3)-second-total*(np.dot(cg, cg)*np.eye(3)-np.outer(cg, cg))
    return dict(mass_kg=float(total), cg_m=cg.tolist(), inertia_cg_kg_m2=inertia.tolist(),
                integration_method='MATERIAL_VOLUME_WITH_BEAM_CENTROID_OFFSETS',
                native_grdpnt_status='NOT_RUN', property_mass_kg=by_role)


def _measurements(source, model, owners):
    groups = {}
    for filename, key in (('wing_skeleton_summary.csv', 'chain'),
                          ('control_surface_box_summary.csv', 'component'),
                          ('tail_box_summary.csv', 'component')):
        for row in _csv(source/'diagnostics'/filename):
            if row.get('station_index', '').strip():
                groups.setdefault(row[key], []).append(row)
    measurements = []
    for name, rows in groups.items():
        rows = list({(r['station_index'], r['front_lower_grid'], r['front_upper_grid'],
                      r['rear_lower_grid'], r['rear_upper_grid']): r for r in rows}.values())
        rows.sort(key=lambda r: int(r['station_index']))
        stations = []
        for row in rows:
            ids = [int(row[k]) for k in ('front_lower_grid', 'front_upper_grid', 'rear_lower_grid', 'rear_upper_grid')]
            xyz = np.array([model.nodes[n].xyz for n in ids])
            stations.append(dict(nodes=ids, xyz=xyz.tolist(), center=xyz.mean(axis=0).tolist(),
                                 station_index=int(row['station_index']), station_name=row['station_name']))
        root_index = next((i for i, r in enumerate(rows) if r['station_name'] == 'root'), 0)
        root = stations[root_index]
        tip = max(stations, key=lambda s: np.linalg.norm(np.array(s['center'])-root['center']))
        axis = np.array(tip['center'])-root['center']; length = float(np.linalg.norm(axis)); axis /= length
        components = [name] if name in SKIN_PIDS else name.split(':')
        if name == 'l_wing_l_m_wing': components = ['l_wing', 'l_m_wing']
        if name == 'r_wing_r_m_wing': components = ['r_wing', 'r_m_wing']
        element_ids = [e.eid for e in model.elements.values() if
            e.pid in [SKIN_PIDS[n] for n in components] or
            any(n in owners.get(e.eid, ('', []))[1] for n in components)]
        for station in stations:
            station['span_fraction'] = float(np.dot(np.array(station['center'])-root['center'], axis)/length)
        measurements.append(dict(component=name, root=root, tip=tip, root_nodes=root['nodes'],
            stations=stations, axis=axis.tolist(), length=length, element_ids=element_ids))
    return measurements


def _connection_audit(model):
    rows = []
    element_nodes = {n for e in model.elements.values() for n in e.node_ids}
    parent = {n: n for n in model.nodes}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def connect(ids):
        ids = [n for n in ids if n in parent]
        if ids:
            anchor = find(ids[0])
            for n in ids[1:]:
                parent[find(n)] = anchor

    for element in model.elements.values():
        connect(element.node_ids)
    for rigid in model.rigid_elements.values():
        if rigid.type == 'RBE3':
            refs = [rigid.refgrid]; independent = sorted({n for group in rigid.Gijs for n in group})
        elif rigid.type == 'RBE2':
            refs = [rigid.gn]; independent = list(rigid.Gmi)
        else:
            continue
        ids = refs+independent
        connect(ids)
        missing = [n for n in ids if n not in model.nodes]
        detached = [n for n in refs if n not in element_nodes]
        radius = max((np.linalg.norm(model.nodes[n].xyz-model.nodes[refs[0]].xyz)
                      for n in independent if n in model.nodes and refs[0] in model.nodes), default=0.)
        rows.append(dict(element_id=rigid.eid, card=rigid.type, reference_grid=refs[0],
            independent_nodes=len(independent), patch_radius_m=float(radius),
            status='FAIL' if missing else 'REVIEWED',
            reason='MISSING_GRID' if missing else ('REFERENCE_HAS_NO_DIRECT_ELEMENT; RBE_DEPENDENCY_PRESERVED' if detached else
            'ORIGINAL_CONNECTION_PRESERVED; RIGID_PATCH_EXTENT_RECORDED'), modification='NONE'))
    groups = {}
    for n in element_nodes:
        groups[find(n)] = groups.get(find(n), 0)+1
    for row in rows:
        ref = row['reference_grid']
        if ref in parent and find(ref) not in groups:
            row['status'] = 'FAIL'
            row['reason'] = 'NO_MATERIAL_ANCHOR_REACHABLE_VIA_CONNECTIONS'
    rows.append(dict(element_id='', card='GLOBAL_CONNECTION_GRAPH', reference_grid='',
        independent_nodes=len(element_nodes), patch_radius_m='', connected_material_groups=len(groups),
        status='PASS' if len(groups) == 1 else 'FAIL', modification='NONE',
        reason='MATERIAL_ELEMENTS_REACHABLE_THROUGH_EXISTING_CONNECTIONS' if len(groups) == 1 else
               'DISCONNECTED_MATERIAL_COMPONENTS'))
    return rows


def prepare_structures(config, destination: Path, *, remove_beam_roles=()) -> dict:
    """Create self-weight-only old/rebuilt structures; never touch frozen sources."""
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    source = Path(_get(config, 'structure_stiffness_verification', {}).get('source_dir', SOURCE))
    original = _read_model(source)
    baseline = remove_added_mass(copy.deepcopy(original))
    rebuilt = copy.deepcopy(baseline)
    owners = _owners(source)
    removed = []
    for eid, element in list(rebuilt.elements.items()):
        role, components = owners.get(eid, ('', []))
        if element.type == 'CBEAM' and role in remove_beam_roles:
            removed.append(dict(element_id=eid, source_pid=element.pid, role=role,
                                component=' '.join(components), action='REMOVED_CAP'))
            del rebuilt.elements[eid]
    roles = {int(r['pid']): r['role'] for r in _csv(source/'diagnostics/structural_property_roles.csv')}
    surfaces = _surface_groups(original)
    union_surfaces = {}
    internal_wall_elements = [e for e in original.elements.values() if e.type == 'CTRIA3' and
        any(t in owners.get(e.eid, ('', []))[0] for t in ('spar_web', 'root_carrythrough_web'))]
    internal_wall = Surface(original, internal_wall_elements)
    sections, geometry = [], []
    corner_by_eid, beams_by_node = {}, {}
    next_pid = max(rebuilt.properties)+1
    clones = {}
    for eid, element in original.elements.items():
        if element.type != 'CBEAM' or eid not in rebuilt.elements:
            continue
        role, components = owners.get(eid, (roles.get(element.pid, ''), []))
        if not role.startswith(TARGET_PREFIXES):
            continue
        p = rectangle_section(nominal_area(role, config))
        key = (element.pid, p['area_m2'])
        if key not in clones:
            prop = copy.deepcopy(baseline.properties[element.pid]); prop.pid = next_pid; next_pid += 1
            prop.A[:] = p['area_m2']; prop.i1[:] = p['i1_m4']; prop.i2[:] = p['i2_m4']
            prop.i12[:] = 0.; prop.j[:] = p['jt_m4']; prop.nsm[:] = 0.
            rebuilt.properties[prop.pid] = prop; clones[key] = prop.pid
        current = rebuilt.elements[eid]; current.pid = clones[key]
        a, b = [np.asarray(original.nodes[n].xyz, dtype=float) for n in element.node_ids]
        axis = (b-a)/np.linalg.norm(b-a)
        available = [n for n in components if n in surfaces]
        if not available:
            geometry.append(dict(element_id=eid, component=' '.join(components), role=role,
                width_m=p['b_m'], thickness_m=p['t_m'], max_violation_m='',
                status='SECTION_GEOMETRY_UNRESOLVED', reason='NO_COMPONENT_SURFACE_METADATA'))
            continue
        # Spar/rib caps attach to skin; mid-height stringers attach beside their web.
        stringer = 'stringer' in role or 'frame_tie' in role
        walls = []
        for point in (a, b):
            if stringer:
                wall = internal_wall.wall(point, axis, skin=False)
            else:
                choices = [surfaces[n].wall(point, axis) for n in available]
                wall = min(choices, key=lambda w: np.linalg.norm(point-w[0]))
            walls.append(wall)
        normal = walls[0][1]+walls[1][1]
        normal -= np.dot(normal, axis)*axis
        if np.linalg.norm(normal) <= 1e-10:
            normal = walls[0][1]-np.dot(walls[0][1], axis)*axis
        normal /= np.linalg.norm(normal)
        y = np.cross(normal, axis); y /= np.linalg.norm(y)
        axis, y, z = beam_axes(a, b, y)
        offsets = []
        orientation_bad = False
        for point, wall in zip((a, b), walls):
            try:
                offsets.append(wall_offset(point, wall, y, z, p['b_m'], p['t_m']))
            except ValueError:
                orientation_bad = True
                offsets.append(np.zeros(3))
        current.x = y; current.g0 = None; current.offt = 'GGG'; current.bit = None
        current.wa, current.wb = offsets
        corners = rectangle_corners(a, b, y, z, p['b_m'], p['t_m'], *offsets)
        key_surface = tuple(sorted(available))
        if key_surface not in union_surfaces:
            union_surfaces[key_surface] = surfaces[available[0]] if len(available) == 1 else Surface(original,
                [original.elements[int(eid)] for n in available for eid in surfaces[n].eids])
        margins = union_surfaces[key_surface].containment(corners)
        worst = int(np.argmin(margins)); margin = float(margins[worst])
        status = 'PASS' if margin >= -1e-6 else ('SECTION_GEOMETRY_UNRESOLVED' if not math.isfinite(margin)
                                                      else 'SECTION_GEOMETRY_INFEASIBLE')
        if orientation_bad:
            status = 'SECTION_GEOMETRY_UNRESOLVED'
        # Source cap lines intersect spar/rib webs at junctions.  Their swept
        # rectangle replaces neither skin nor web, so intersections need a
        # material-union design rather than independent full-volume members.
        record = dict(element_id=eid, component=' '.join(components), role=role,
            width_m=p['b_m'], thickness_m=p['t_m'], max_violation_m=max(0., -margin) if math.isfinite(margin) else '',
            remaining_clearance_m=margin if math.isfinite(margin) else '',
            corner_x_m=float(corners[worst, 0]), corner_y_m=float(corners[worst, 1]), corner_z_m=float(corners[worst, 2]),
            source_facet_a=walls[0][3], source_facet_b=walls[1][3],
            containment_method='ACTUAL_TRIANGLE_VERTICAL_INTERVALS', status=status,
            reason='END_WALL_NORMALS_CANNOT_SHARE_ONE_BEAM_SECTION' if orientation_bad else (
                 '' if status == 'PASS' else ('COMPLETE_OFFSET_RECTANGLE_OUTSIDE_SKIN' if math.isfinite(margin)
                                              else 'NO_CLOSED_VERTICAL_SURFACE_INTERVAL')))
        geometry.append(record)
        corner_by_eid[eid] = corners
        for nid in element.node_ids:
            beams_by_node.setdefault(nid, []).append(eid)
        sections.append(dict(eid=eid, bdf_pid=current.pid, source_pid=element.pid, role=role,
            component=' '.join(components), **p, width_axis_basic=y.tolist(), thickness_axis_basic=z.tolist(),
            offset_a_m=offsets[0].tolist(), offset_b_m=offsets[1].tolist(),
            source_area_m2=float(original.properties[element.pid].A[0]),
            section_source='UNENHANCED_NOMINAL_AREA_RECTANGLE_ASPECT_5',
            geometry_status=status, material_overlap_status='PASS',
            source_facet_a=walls[0][3], source_facet_b=walls[1][3]))
    by_eid = {r['eid']: r for r in sections}
    # Sweep AABBs before exact convex-prism separating axes.  This includes
    # upper/lower caps on different GRID IDs and spatially crossing members.
    ids = np.array(list(corner_by_eid), dtype=int)
    lower = np.array([corner_by_eid[eid].min(axis=0) for eid in ids]).reshape(-1, 3)
    upper = np.array([corner_by_eid[eid].max(axis=0) for eid in ids]).reshape(-1, 3)
    active = []
    for i in np.argsort(lower[:, 0]):
        active = [j for j in active if upper[j, 0] > lower[i, 0]+1e-8]
        candidates = np.asarray(active, dtype=int)
        if len(candidates):
            keep = np.all(np.minimum(upper[candidates, 1:], upper[i, 1:])-
                          np.maximum(lower[candidates, 1:], lower[i, 1:]) > 1e-8, axis=1)
            for j in candidates[keep]:
                first, second = int(ids[j]), int(ids[i])
                overlaps, penetration = section_volumes_overlap(corner_by_eid[first], corner_by_eid[second])
                if overlaps:
                    for eid in (first, second):
                        by_eid[eid]['material_overlap_status'] = 'MATERIAL_OVERLAP_UNRESOLVED'
                    common = sorted(set(original.elements[first].node_ids)&set(original.elements[second].node_ids))
                    geometry.append(dict(element_id=first, paired_element_id=second,
                        junction_grid=' '.join(map(str, common)), component=by_eid[first]['component'],
                        role=by_eid[first]['role'], width_m=by_eid[first]['b_m'], thickness_m=by_eid[first]['t_m'],
                        max_violation_m=penetration, status='MATERIAL_OVERLAP_UNRESOLVED',
                        reason='SOLID_RECTANGLE_INTERSECTION_REQUIRES_MITER_OR_MATERIAL_UNION',
                        containment_method='AABB_SWEEP_AND_CONVEX_PRISM_SEPARATING_AXES'))
        active.append(int(i))
    geometry.extend(_shell_material_audit(original, corner_by_eid, sections))
    connections = _connection_audit(rebuilt)
    baseline_path = destination/'baseline'/'structure.bdf'
    rebuilt_path = destination/'rebuilt'/'structure.bdf'
    for model, path in ((baseline, baseline_path), (rebuilt, rebuilt_path)):
        path.parent.mkdir(parents=True, exist_ok=True)
        model.write_bdf(str(path), size=16, is_double=False)
    failures = [r for r in geometry if r['status'] != 'PASS']
    status = 'SECTION_GEOMETRY_INFEASIBLE' if any(r['status'] == 'SECTION_GEOMETRY_INFEASIBLE' for r in failures) else (
             'SECTION_GEOMETRY_UNRESOLVED' if any(r['status'] == 'SECTION_GEOMETRY_UNRESOLVED' for r in failures) else
             ('MATERIAL_OVERLAP_UNRESOLVED' if failures else 'PASS'))
    if any(r['status'] == 'FAIL' for r in connections):
        status = 'CONNECTION_AUDIT_FAILED'
    return dict(status=status, baseline_bdf=baseline_path, rebuilt_bdf=rebuilt_path,
        masses={'baseline': _model_mass(baseline), 'rebuilt': _model_mass(rebuilt)},
        sections=sections, geometry_audit=geometry, connection_audit=connections,
        removed_members=removed,
        measurements=_measurements(source, rebuilt, owners))
