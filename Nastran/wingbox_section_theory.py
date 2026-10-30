"""Thin-wall section integration on actual shell/WEB cuts (SI units)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Point, MultiPoint
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polygonize, unary_union, snap


def cut_segments(model, selected, y):
    segments = []
    supported = {e.refgrid for e in model.rigid_elements.values() if e.type == 'RBE3'}
    for eid in selected:
        element = model.elements[eid]
        if element.type != 'CTRIA3':
            continue
        points = np.array([model.nodes[n].xyz for n in element.node_ids])
        if not points[:, 1].min() < y < points[:, 1].max():
            continue
        hits, support_hits = [], {}
        for j, (a, b) in enumerate(zip(points, np.roll(points, -1, axis=0))):
            if (a[1]-y)*(b[1]-y) < 0:
                hit = a+(b-a)*(y-a[1])/(b[1]-a[1])
                hits.append(hit)
                support_hits[tuple(np.round(hit, 8))] = (element.node_ids[j] in supported
                    and element.node_ids[(j+1)%3] in supported)
            elif abs(a[1]-y) < 1e-10:
                hits.append(a)
                support_hits[tuple(np.round(a, 8))] = element.node_ids[j] in supported
        unique = np.unique(np.round(hits, 8), axis=0) if hits else []
        if len(unique) != 2 or np.linalg.norm(unique[1]-unique[0]) < 1e-9:
            continue
        prop = model.properties[element.pid]
        material = model.materials[prop.mid1]
        segments.append(dict(a=unique[0][[0, 2]], b=unique[1][[0, 2]],
            t=prop.t, E=material.e, G=material.g, eid=eid,
            skin=element.pid <= 10, reference_extension=False,
            support_a=support_hits.get(tuple(unique[0]), False),
            support_b=support_hits.get(tuple(unique[1]), False)))
    return segments


def _point(value):
    return tuple(float(v) for v in np.round(value, 8))


def connect_reference_walls(segments):
    """Represent existing interpolation ties as zero-compliance reference links.

    No material area is assigned to a kinematic link. Unsupported geometric gaps
    remain open, rather than inventing a closed multicell section.
    """
    skins = [LineString([s['a'], s['b']]) for s in segments if s['skin']]
    if not skins:
        raise ValueError('The section has no outer load-bearing skin.')
    skin = unary_union(skins)
    degree, adjacent = defaultdict(int), {}
    for s in segments:
        if not s['skin']:
            for end, p in enumerate((s['a'], s['b'])):
                degree[_point(p)] += 1
                adjacent[_point(p)] = s, s.get('support_a' if end == 0 else 'support_b', False)
    added, unresolved = [], []
    for point, count in degree.items():
        if count != 1:
            continue
        wall, supported = adjacent[point]
        source = Point(point)
        closest = np.asarray(nearest_points(source, skin)[1].coords[0])
        distance = float(np.linalg.norm(closest-point))
        if distance <= 1e-7:
            continue
        if not supported:
            unresolved.append(distance)
            continue
        added.append(dict(wall, a=np.asarray(point), b=np.round(closest, 8),
                          reference_extension=True, kinematic_connection=True))
    return segments+added, added, unresolved


def integrate_section(segments):
    """E-weighted bending integrals and Bredt-Batho multi-cell torsion."""
    a = np.array([s['a'] for s in segments])
    b = np.array([s['b'] for s in segments])
    length = np.linalg.norm(b-a, axis=1)
    t = np.array([s['t'] for s in segments])
    e = np.array([s['E'] for s in segments])
    g = np.array([s['G'] for s in segments])
    material = np.array([not s.get('kinematic_connection', False) for s in segments])
    area_weight = t*length*material
    ea = float(np.sum(e*area_weight))
    if ea <= 0:
        raise ValueError('A section has no finite axial material area.')
    center = np.sum((a+b)/2*(e*area_weight)[:, None], axis=0)/ea
    z0, z1 = a[:, 1]-center[1], b[:, 1]-center[1]
    x0, x1 = a[:, 0]-center[0], b[:, 0]-center[0]
    eix = float(np.sum(e*area_weight*(z0*z0+z0*z1+z1*z1)/3))
    eiz = float(np.sum(e*area_weight*(x0*x0+x0*x1+x1*x1)/3))
    eixz = float(np.sum(e*area_weight*(2*x0*z0+x0*z1+x1*z0+2*x1*z1)/6))
    shear = float(5/6*np.sum(g*area_weight*((b[:, 1]-a[:, 1])/length)**2))
    lines = [LineString([_point(s['a']), _point(s['b'])]) for s in segments]
    vertices = MultiPoint([_point(p) for s in segments for p in (s['a'], s['b'])])
    # Only roundoff-sized snapping; physical gaps are handled explicitly above.
    network = unary_union([snap(line, vertices, 1e-6) for line in lines])
    cells = [orient(p, sign=1.) for p in polygonize(network) if p.area > 1e-9]
    if not cells:
        raise ValueError('The thin-wall geometry has no closed cell.')
    edges = {}
    for i, cell in enumerate(cells):
        coords = list(cell.exterior.coords)
        for p, q in zip(coords[:-1], coords[1:]):
            p, q = _point(p), _point(q)
            key = tuple(sorted((p, q)))
            sign = 1. if key[0] == p else -1.
            edges.setdefault(key, np.zeros(len(cells)))[i] += sign
    compatibility = np.zeros((len(cells), len(cells)))
    for (p, q), incidence in edges.items():
        midpoint = (np.asarray(p)+q)/2
        directions = b-a
        fraction = np.clip(np.sum((midpoint-a)*directions, axis=1)/length**2, 0., 1.)
        distance = np.linalg.norm(a+fraction[:, None]*directions-midpoint, axis=1)
        index = int(np.argmin(distance))
        if distance[index] > 1e-5:
            raise ValueError('A closed-cell edge has no corresponding shell wall.')
        compliance = (np.linalg.norm(np.asarray(q)-p)/(g[index]*t[index])
                      if material[index] else 0.)
        compatibility += compliance*np.outer(incidence, incidence)
    areas = np.array([c.area for c in cells])
    gj = float(4*areas @ np.linalg.solve(compatibility, areas))
    return dict(EA_N=ea, EI_x_Nm2=eix, EI_z_Nm2=eiz, EI_xz_Nm2=eixz, GJ_Nm2=gj,
        GA_z_N=shear, centroid_x_m=center[0], centroid_z_m=center[1],
        cell_count=len(cells), enclosed_area_m2=float(areas.sum()))


def wing_sections(model, roles, measurements):
    rows, diagrams = [], {}
    for side, measurement in measurements.items():
        parts = {'l_wing', 'l_m_wing'} if side == 'left' else {'r_wing', 'r_m_wing'}
        pids = {4, 6} if side == 'left' else {8, 10}
        selected = [eid for eid, e in model.elements.items() if e.pid in pids or
            (eid in roles and roles[eid][0] == 'internal_wing_spar_web' and parts.intersection(roles[eid][1]))]
        station_y = [s['center'][1] for s in measurement['stations']]
        # Pre-index triangle Y bounds: only a small fraction intersects each cut.
        bounds = {eid: (min(model.nodes[n].xyz[1] for n in model.elements[eid].node_ids),
                        max(model.nodes[n].xyz[1] for n in model.elements[eid].node_ids)) for eid in selected}
        for index, (ya, yb) in enumerate(zip(station_y[:-1], station_y[1:])):
            y = (ya+yb)/2
            nearby = [eid for eid in selected if bounds[eid][0] < y < bounds[eid][1]]
            segments = cut_segments(model, nearby, y)
            row = dict(side=side, section=index, y_m=y,
                eta_m=abs(y-measurement['root']['center'][1]))
            try:
                reference, added, unresolved = connect_reference_walls(segments)
                values = integrate_section(reference)
                row.update(values, status='REFERENCE_WITH_OPEN_INTERNAL_WALLS' if unresolved else 'CLOSED_REFERENCE',
                    kinematic_connection_count=len(added),
                    maximum_kinematic_gap_m=max((np.linalg.norm(s['a']-s['b']) for s in added), default=0.),
                    open_internal_endpoints=len(unresolved),
                    maximum_unclosed_gap_m=max(unresolved, default=0.))
                diagrams[(side, index)] = reference
            except (ValueError, np.linalg.LinAlgError) as exc:
                row.update(status='SECTION_REFERENCE_UNRESOLVED', reason=str(exc))
            rows.append(row)
    return rows, diagrams


def swept_reference_compliance(rows, measurement):
    """An approximate projected-span beam reference, including sweep torque.

    The E-weighted centroid is used as the reference line; it is not asserted to
    be the shear centre. End warping and local shell/rib distortion remain FE
    effects, so this is a scale comparison rather than a 5-percent acceptance.
    """
    good = [r for r in rows if r['side'] == measurement['side'] and 'GJ_Nm2' in r]
    if len(good) != len(measurement['stations'])-1:
        return None
    x = np.array([r['eta_m'] for r in good])
    span = measurement['length_m']
    sample = np.linspace(0., span, 1001)
    ei = np.interp(sample, x, [r['EI_x_Nm2'] for r in good])
    gj = np.interp(sample, x, [r['GJ_Nm2'] for r in good])
    ga = np.interp(sample, x, [r['GA_z_N'] for r in good])
    cx = np.interp(sample, x, [r['centroid_x_m'] for r in good])
    arm = -measurement['sign']*(measurement['tip']['center'][0]-cx)
    integrator = getattr(np, 'trapezoid', np.trapz)
    cff = integrator((span-sample)**2/ei+arm**2/gj+1/ga, sample)
    cft = integrator(arm/gj, sample)
    ctt = integrator(1/gj, sample)
    return np.array([[cff, cft], [cft, ctt]])
