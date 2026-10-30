"""Local, single-layer remeshing of the diagnosed MA37 internal wall overlaps."""

from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely import set_precision
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import polygonize, snap, unary_union
from shapely.strtree import STRtree


RIB = 'internal_wing_rib_panel'
SECONDARY = {'internal_wing_spar_web', 'internal_fuselage_longitudinal_box'}
PRECISION = 1e-6  # metres; local geometric noding, not a stiffness tolerance


def triangle_xyz(model, element):
    return np.asarray([model.nodes[n].xyz for n in element.node_ids], dtype=float)


def _polygon(points):
    return set_precision(Polygon(np.asarray(points)[:, [0, 2]]), PRECISION)


def _triangulate(polygon, extra_points=(), *, quality=False):
    import triangle
    rings = [polygon.exterior, *polygon.interiors]
    vertices, segments = [], []
    for ring in rings:
        start = len(vertices)
        points = list(ring.coords)[:-1]
        vertices.extend(points)
        segments.extend((start+i, start+(i+1) % len(points)) for i in range(len(points)))
    known = {tuple(np.round(p, 9)) for p in vertices}
    for point in extra_points:
        key = tuple(np.round(point, 9))
        if key not in known and polygon.covers(Point(point)):
            vertices.append(point)
            known.add(key)
    data = dict(vertices=np.asarray(vertices), segments=np.asarray(segments))
    if polygon.interiors:
        data['holes'] = [list(Polygon(r).representative_point().coords)[0] for r in polygon.interiors]
    result = triangle.triangulate(data, 'pYq15S1000Q' if quality else 'pYQ')
    points = result['vertices']
    triangles = []
    for tri in result.get('triangles', []):
        a, b, c = points[tri]
        if abs(np.cross(b-a, c-a)) > PRECISION**2:
            triangles.append(tri)
    return points, triangles


def _groups(model, pairs):
    groups = []
    for a, b in pairs:
        pts = triangle_xyz(model, model.elements[a])
        y = float(pts[:, 1].mean())
        region = _polygon(pts).union(_polygon(triangle_xyz(model, model.elements[b]))).buffer(.08)
        hits = [g for g in groups if abs(g['y']-y) < 1e-5]
        group = dict(y=y, region=region, pairs=[(a, b)])
        for old in hits:
            group['region'] = group['region'].union(old['region'])
            group['pairs'] += old['pairs']
            groups.remove(old)
        groups.append(group)
    return groups


def repair_patch(model, roles, group):
    """Overlay one physical wall, retaining its union and conforming adjacent edges.

    The wing rib is the common wall. Near-coplanar longitudinal-box slivers are
    attached to that wall; their outer, nonoverlapping portions retain their
    original geometry. Other intersecting walls are not selected by this filter.
    """
    y = group['y']
    selected, candidates = {}, {}
    for eid, (role, owners) in roles.items():
        if eid not in model.elements or role not in SECONDARY | {RIB}:
            continue
        e = model.elements[eid]
        if e.type != 'CTRIA3':
            continue
        xyz = triangle_xyz(model, e)
        if np.max(np.abs(xyz[:, 1]-y)) > .006:
            continue
        normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
        if abs(normal[1]) < np.cos(np.deg2rad(10.))*np.linalg.norm(normal):
            continue
        polygon = _polygon(xyz)
        if not polygon.is_empty:
            candidates[eid] = (e, xyz, polygon, role)
            if polygon.intersects(group['region']):
                selected[eid] = candidates[eid]
    # Follow the connected overlap, rather than leaving another piece of the
    # same duplicated wall immediately outside the nine initial examples.
    layer_ids = {True: [eid for eid in candidates if candidates[eid][3] == RIB],
                 False: [eid for eid in candidates if candidates[eid][3] != RIB]}
    trees = {key: STRtree([candidates[eid][2] for eid in ids]) for key, ids in layer_ids.items()}
    queue = list(selected)
    while queue:
        eid = queue.pop()
        other_layer = candidates[eid][3] != RIB
        polygon = candidates[eid][2]
        for index in trees[other_layer].query(polygon):
            other = layer_ids[other_layer][int(index)]
            if other not in selected and polygon.intersection(candidates[other][2]).area > PRECISION**2:
                selected[other] = candidates[other]
                queue.append(other)
    if any(a not in selected or b not in selected for a, b in group['pairs']):
        raise ValueError('The diagnosed pair is outside the verified internal wall patch.')
    primary = unary_union([p for _, _, p, role in selected.values() if role == RIB])
    secondary = unary_union([p for _, _, p, role in selected.values() if role != RIB])
    removed_area = primary.intersection(secondary).area
    if removed_area <= PRECISION**2:
        raise ValueError('No resolvable duplicated material in the selected patch.')
    old_nodes = sorted({n for e, _, _, _ in selected.values() for n in e.node_ids})
    for nid in old_nodes:
        model.nodes[nid].xyz[[0, 2]] = np.round(model.nodes[nid].xyz[[0, 2]]/PRECISION)*PRECISION
    projected = np.asarray([model.nodes[n].xyz[[0, 2]] for n in old_nodes])
    patch_edges = {tuple(sorted((a, b))) for e, _, _, _ in selected.values()
                   for a, b in zip(e.node_ids, np.roll(e.node_ids, -1))}
    outside_edges = set()
    for eid, e in model.elements.items():
        if eid not in selected and e.type == 'CTRIA3':
            outside_edges.update(patch_edges.intersection(tuple(sorted((a, b)))
                for a, b in zip(e.node_ids, np.roll(e.node_ids, -1))))
    union = primary.union(secondary)
    # Retain physical patch boundaries, ownership boundaries and attachments to
    # other walls. Interior GRID remain mesh points, but obsolete triangulation
    # edges from two layers must not create micron-wide overlay slivers.
    lines = [union.boundary, primary.boundary]
    for a, b in outside_edges:
        p = [model.nodes[n].xyz[[0, 2]] for n in (a, b)]
        if np.linalg.norm(p[1]-p[0]) > PRECISION:
            lines.append(set_precision(LineString(p), PRECISION))
    network = unary_union(snap(unary_union(lines), MultiPoint(projected), 2*PRECISION))
    cells = [c for c in polygonize(network) if union.covers(c.representative_point())]
    if abs(sum(c.area for c in cells)-union.area) > max(1e-8, PRECISION*union.length):
        raise ValueError(f'Local wall arrangement did not preserve the projected union: '
                         f'{sum(c.area for c in cells)} vs {union.area}; y={y}.')

    tree = cKDTree(projected)
    registry, aliases = {}, {}
    next_nid = max(model.nodes)+1
    created = []
    ordered = sorted(selected, key=lambda eid: (selected[eid][3] != RIB, eid))

    def source_for(point):
        return next((eid for eid in ordered if selected[eid][2].buffer(2*PRECISION).covers(point)), None)

    def node_at(point, source):
        nonlocal next_nid
        key = tuple(np.round(np.asarray(point)/PRECISION).astype(np.int64))
        point = np.asarray(key)*PRECISION
        if key in registry:
            return registry[key]
        ids = tree.query_ball_point(point, .25*PRECISION)
        existing = [old_nodes[i] for i in ids]
        if existing:
            # Prefer the original common rib GRID when coordinates coincide.
            rib_nodes = {n for e, _, _, role in selected.values() if role == RIB for n in e.node_ids}
            nid = min(existing, key=lambda n: (n not in rib_nodes, n))
            aliases.update({n: nid for n in existing if n != nid})
        else:
            nid = next_nid
            next_nid += 1
            model.add_grid(nid, [point[0], y, point[1]])
            created.append(nid)
        q = Point(point)
        if primary.buffer(2*PRECISION).covers(q):
            model.nodes[nid].xyz[1] = y
        else:
            xyz = selected[source][1]
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            model.nodes[nid].xyz[1] = xyz[0, 1] - (normal[0]*(point[0]-xyz[0, 0])
                +normal[2]*(point[1]-xyz[0, 2]))/normal[1]
        registry[key] = nid
        return nid

    replacements = defaultdict(list)
    for cell in cells:
        if cell.area < PRECISION**2:
            continue
        vertices, triangles = _triangulate(cell, projected, quality=True)
        for tri in triangles:
            source = source_for(Point(vertices[tri].mean(axis=0)))
            if source is None:
                raise ValueError('An overlay cell lost its material source.')
            ids = [node_at(vertices[i], source) for i in tri]
            if len(set(ids)) != 3:
                continue
            replacements[source].append(ids)

    # Split adjacent triangles on every newly noded old patch edge. The inserted
    # points may have been attached to the common wall, so reuse their 3D GRID.
    points = np.array([[p[0], p[1]] for p in (np.array(k)*PRECISION for k in registry)])
    point_ids = np.array(list(registry.values()))
    point_tree = cKDTree(points)
    adjacent = []
    for eid, e in list(model.elements.items()):
        if eid in selected or e.type != 'CTRIA3':
            continue
        edges = [tuple(sorted((a, b))) for a, b in zip(e.node_ids, np.roll(e.node_ids, -1))]
        if not patch_edges.intersection(edges):
            continue
        boundary = []
        for a, b in zip(e.node_ids, np.roll(e.node_ids, -1)):
            boundary.append((aliases.get(a, a), 0.))
            if tuple(sorted((a, b))) not in patch_edges:
                continue
            pa, pb = model.nodes[a].xyz[[0, 2]], model.nodes[b].xyz[[0, 2]]
            d = pb-pa
            if d.dot(d) < PRECISION**2:
                continue
            candidates = point_tree.query_ball_point((pa+pb)/2, np.linalg.norm(d)/2+3*PRECISION)
            extra = []
            for i in candidates:
                t = float(np.dot(points[i]-pa, d)/d.dot(d))
                if 1e-6 < t < 1-1e-6 and np.linalg.norm(points[i]-(pa+t*d)) < 3*PRECISION:
                    extra.append((int(point_ids[i]), t))
            boundary.extend(sorted(extra, key=lambda v: v[1]))
        ids = list(dict.fromkeys(n for n, _ in boundary))
        if len(ids) > 3:
            xyz = triangle_xyz(model, e)
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            drop = int(np.argmax(np.abs(normal)))
            axes = [i for i in range(3) if i != drop]
            polygon = Polygon([model.nodes[n].xyz[axes] for n in ids])
            vertices, triangles = _triangulate(polygon)
            local_tree = cKDTree([model.nodes[n].xyz[axes] for n in ids])
            replacements[eid] = [[ids[int(local_tree.query(vertices[i])[1])] for i in tri] for tri in triangles]
            adjacent.append(eid)

    next_eid = max([*model.elements, *model.rigid_elements])+1
    changed = []
    originals = {eid: model.elements[eid] for eid in set(selected) | set(adjacent)}
    for eid, original in originals.items():
        model.elements.pop(eid)
        role = roles.pop(eid)
        source_xyz = triangle_xyz(model, original)
        reference_normal = np.cross(source_xyz[1]-source_xyz[0], source_xyz[2]-source_xyz[0])
        for i, ids in enumerate(replacements[eid]):
            xyz = np.array([model.nodes[n].xyz for n in ids])
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            if np.linalg.norm(normal) < 1e-12:
                raise ValueError(f'Local repair produced a degenerate triangle: {ids}; {xyz.tolist()}.')
            if normal.dot(reference_normal) < 0:
                ids = [ids[0], ids[2], ids[1]]
            new_id = eid if i == 0 else next_eid
            if i:
                next_eid += 1
            element = copy.deepcopy(original)
            element.eid, element.nodes = new_id, list(ids)
            model.elements[new_id] = element
            roles[new_id] = role
            changed.append(new_id)

    if aliases:
        def replace(n):
            while n in aliases:
                n = aliases[n]
            return n
        for e in model.elements.values():
            if e.type == 'CBEAM':
                e.ga, e.gb = replace(e.ga), replace(e.gb)
            else:
                e.nodes = [replace(n) for n in e.node_ids]
        for card in model.rigid_elements.values():
            card.refgrid = replace(card.refgrid)
            card.Gijs = [list(dict.fromkeys(replace(n) for n in group)) for group in card.Gijs]
            card.Gmi = [replace(n) for n in card.Gmi]
        refs = [c.refgrid for c in model.rigid_elements.values()]
        if len(refs) != len(set(refs)):
            raise ValueError('Local noding would merge two dependent RBE3 references.')
        for n in aliases:
            model.nodes.pop(n, None)
    return dict(projected_duplicate_area_m2=removed_area, original_elements=len(originals),
                resulting_elements=len(changed), new_grids=len(created), changed_elements=changed,
                original_ids=list(originals), merged_grids=len(aliases))


def repair_overlaps(source, source_roles, pairs):
    model, roles = copy.deepcopy(source), dict(source_roles)
    for a, b in pairs:
        if source_roles[a][0] != RIB or source_roles[b][0] not in SECONDARY:
            raise ValueError('Overlap candidate roles differ from the diagnosed wing walls.')
        if abs(source.properties[source.elements[a].pid].t-source.properties[source.elements[b].pid].t) > 1e-12:
            raise ValueError('Overlapping walls have different thicknesses; material ownership is unresolved.')
    rows, patches = [], []
    for index, group in enumerate(_groups(model, pairs), 1):
        detail = repair_patch(model, roles, group)
        patches.append(dict(group=index, pairs=group['pairs'], **detail))
        for a, b in group['pairs']:
            area = _polygon(triangle_xyz(source, source.elements[a])).intersection(
                _polygon(triangle_xyz(source, source.elements[b]))).area
            rows.append(dict(group=index, first_element=a, second_element=b,
                location='WING_ROOT' if abs(group['y']) < 3 else 'MAIN_MORPH_INTERFACE',
                y_m=group['y'], pair_overlap_area_m2=area, status='SINGLE_LAYER_REMESHED',
                group_duplicate_area_m2=detail['projected_duplicate_area_m2'],
                original_elements=detail['original_elements'], resulting_elements=detail['resulting_elements']))
    aliases = coalesce_new_vertices(model, roles, set(source.nodes))
    for patch in patches:
        patch['changed_elements'] = [eid for eid in patch['changed_elements'] if eid in model.elements]
        patch['resulting_elements'] = len(patch['changed_elements'])
    for row in rows:
        patch = next(p for p in patches if p['group'] == row['group'])
        row.update(resulting_elements=patch['resulting_elements'],
                   new_vertex_merge_tolerance_m=2e-5, coalesced_new_vertices_total=len(aliases))
    # Unreferenced structural-only points are not retained as free mechanisms.
    used = {n for e in model.elements.values() for n in e.node_ids}
    for card in model.rigid_elements.values():
        used.update([card.refgrid, *[n for group in card.Gijs for n in group], *card.Gmi])
    model.nodes = {n: node for n, node in model.nodes.items() if n in used}
    return model, roles, rows, patches


def coalesce_new_vertices(model, roles, original_ids, tolerance=2e-5):
    """Node new intersection slivers at the existing fuselage meshing precision.

    Original GRID and RBE3 identities are retained. Only generated intersections
    may be coalesced; collapsed, zero-area triangles carry no remaining material.
    """
    ids = sorted(model.nodes)
    xyz = np.asarray([model.nodes[n].xyz for n in ids])
    tree = cKDTree(xyz)
    aliases = {}
    for nid in sorted(set(ids)-original_ids):
        nearby = [ids[i] for i in tree.query_ball_point(model.nodes[nid].xyz, tolerance)]
        original = [n for n in nearby if n in original_ids]
        target = (min(original, key=lambda n: np.linalg.norm(model.nodes[n].xyz-model.nodes[nid].xyz))
                  if original else min(nearby))
        while target in aliases:
            target = aliases[target]
        if target != nid:
            if np.linalg.norm(model.nodes[nid].xyz-model.nodes[target].xyz) > tolerance:
                raise ValueError('Intersection clustering would exceed the local noding precision.')
            aliases[nid] = target
    for eid, element in list(model.elements.items()):
        if element.type != 'CTRIA3':
            continue
        nodes = [aliases.get(n, n) for n in element.node_ids]
        points = np.array([model.nodes[n].xyz for n in nodes])
        if len(set(nodes)) < 3 or np.linalg.norm(np.cross(points[1]-points[0], points[2]-points[0])) < 1e-12:
            model.elements.pop(eid)
            roles.pop(eid)
        else:
            element.nodes = nodes
    for card in model.rigid_elements.values():
        used = {card.refgrid, *[n for group in card.Gijs for n in group], *card.Gmi}
        if used.intersection(aliases):
            raise ValueError('A generated intersection unexpectedly belongs to an original RBE3.')
    return aliases
