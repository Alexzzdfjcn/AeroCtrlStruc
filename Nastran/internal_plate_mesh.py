"""Single-layer central plates and boundary-preserving internal shell coarsening."""

import copy
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.shell_thickness_revision import require, same_fields
from Nastran.structure_sections import SKIN_PIDS


PLATE_PIDS = (13000012, 13000022)
COARSE_PIDS = (13000009, 13000010, 13000014, 13000015, 13000018, 13000019)
PRECISION = 1e-6
JOINT_PRECISION = 2e-5


def xyz(model, element):
    return np.asarray([model.nodes[n].xyz for n in element.node_ids], dtype=float)


def triangles(model, pid):
    return [e for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == pid]


def shape_metrics(model, elements):
    if not elements:
        return dict(minimum_area_m2=0., maximum_shape_factor=0.)
    p = np.array([xyz(model, e) for e in elements])
    size = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)
    edge = np.max(np.sum((p-np.roll(p, -1, axis=1))**2, axis=2), axis=1)
    return dict(minimum_area_m2=float(size.min()/2), maximum_shape_factor=float(np.max(edge/size)))


def area(model, elements):
    if not elements:
        return 0.
    p = np.asarray([xyz(model, e) for e in elements])
    return float(np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1).sum()/2)


def repair_slivers(points, faces, limit=1e6):
    """Flip spurious boundary ears, retaining every vertex and the same domain.

    Floating projection offsets can make three collinear boundary points appear
    to enclose a tiny triangle. Join its middle vertex to the adjacent interior
    vertex instead; no attachment, boundary or material is removed.
    """
    faces = np.asarray(faces, dtype=int).copy()
    points = np.asarray(points)
    def quality(face):
        p = points[face]
        cross = np.cross(p[1]-p[0], p[2]-p[0])
        size = abs(float(cross)) if np.ndim(cross) == 0 else float(np.linalg.norm(cross))
        return float(np.max(np.sum((p-np.roll(p, -1, axis=0))**2, axis=1)))/max(size, 1e-300)
    edges = defaultdict(set)
    def links(face):
        return [tuple(sorted((a, b))) for a, b in zip(face, np.roll(face, -1))]
    for i, face in enumerate(faces):
        for edge in links(face):
            edges[edge].add(i)
    pending = [i for i, face in enumerate(faces) if quality(face) > limit]
    flipped, attempts = 0, 0
    while pending:
        i = pending.pop()
        if quality(faces[i]) <= limit:
            continue
        attempts += 1
        require(attempts < 10*len(faces), 'Sliver repair failed to terminate.')
        old_quality = quality(faces[i])
        changed = False
        ordered = sorted(links(faces[i]), key=lambda ab: -np.linalg.norm(points[ab[0]]-points[ab[1]]))
        for a, b in ordered:
            neighbors = edges[(a, b)]-{i}
            if len(neighbors) != 1:
                continue
            j = next(iter(neighbors))
            middle = next(n for n in faces[i] if n not in (a, b))
            other = next(n for n in faces[j] if n not in (a, b))
            if middle == other or edges.get(tuple(sorted((middle, other)))):
                continue
            replacement = np.array([[a, middle, other], [middle, b, other]])
            base = points[faces[j]]
            reference_normal = np.cross(base[1]-base[0], base[2]-base[0])
            for face in replacement:
                p = points[face]
                normal = np.cross(p[1]-p[0], p[2]-p[0])
                orientation = normal*reference_normal if np.ndim(normal) == 0 else np.dot(normal, reference_normal)
                if orientation < 0:
                    face[1], face[2] = face[2], face[1]
            if max(quality(f) for f in replacement) >= .5*max(old_quality, quality(faces[j])):
                continue
            # On a common plane the signed partition is unchanged. For a curved
            # midsurface, also reject a flip that changes actual material area.
            def total_area(items):
                p = points[items]
                value = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
                return float(np.abs(value).sum()) if value.ndim == 1 else float(np.linalg.norm(value, axis=1).sum())
            original_area = total_area(faces[[i, j]])
            if abs(total_area(replacement)-original_area) > max(1e-12, 1e-6*original_area):
                continue
            for k in (i, j):
                for edge in links(faces[k]):
                    edges[edge].remove(k)
            faces[i], faces[j] = replacement
            for k in (i, j):
                for edge in links(faces[k]):
                    edges[edge].add(k)
            pending.extend((i, j))
            flipped += 1
            changed = True
            break
        if not changed:
            continue
    qualities = np.array([quality(face) for face in faces])
    bad = qualities > limit
    if bad.any() and (~bad).any():
        p = points[faces]
        cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        sizes = np.abs(cross) if cross.ndim == 1 else np.linalg.norm(cross, axis=1)
        # Discard only numerical shadow ears whose combined area is below the
        # domain precision; callers must still retain every physical attachment.
        if sizes[bad].sum() <= max(1e-12, 1e-8*sizes.sum()):
            faces, qualities = faces[~bad], qualities[~bad]
    return faces, flipped, float(qualities.max(initial=0.))


def mesh_polygon(domain, points, *, max_area=None, max_steiner=None, fixed_boundary=True):
    """Keep every supplied attachment/boundary vertex, including hole rings."""
    import triangle
    vertices, segments, known = [], [], {}

    def add(p):
        key = tuple(np.round(p, 9))
        if key not in known:
            known[key] = len(vertices)
            vertices.append(list(p))
        return known[key]

    edge_points = []
    for ring in (domain.exterior, *domain.interiors):
        ring_points = list(ring.coords)[:-1]
        edge_points.extend((np.asarray(a), np.asarray(b)) for a, b in
                           zip(ring_points, ring_points[1:]+ring_points[:1]))
    edge_lines = [LineString(pair) for pair in edge_points]
    edge_tree = STRtree(edge_lines)
    inserted = defaultdict(list)
    for p in points:
        require(domain.buffer(2*PRECISION).covers(Point(p)),
                f'Attachment outside its original plate domain: {p}, distance={domain.distance(Point(p))}.')
        q = Point(p)
        point = np.asarray(p if domain.covers(q) else nearest_points(domain, q)[0].coords[0])
        add(point)
        # A boundary attachment is an explicit PSLG vertex. Leaving it as a
        # separate free point lets exact predicates see roundoff-sized strips.
        for edge in edge_tree.query(Point(point).buffer(1e-10)):
            if edge_lines[edge].distance(Point(point)) <= 1e-10:
                a, b = edge_points[edge]
                t = float(np.dot(point-a, b-a)/np.dot(b-a, b-a))
                if 0 < t < 1:
                    inserted[int(edge)].append((t, point))
    for edge, (a, b) in enumerate(edge_points):
        ordered = [(0., a), *sorted(inserted[edge], key=lambda item: item[0]), (1., b)]
        ids = [add(point) for _, point in ordered]
        segments.extend((a, b) for a, b in zip(ids, ids[1:]) if a != b)
    data = dict(vertices=np.asarray(vertices), segments=np.asarray(segments))
    if domain.interiors:
        data['holes'] = [list(Polygon(r).representative_point().coords)[0] for r in domain.interiors]
    flags = 'p'+('Y' if fixed_boundary else '')+'q10Q'+(f'a{max_area:.12f}' if max_area else '')
    if max_steiner is not None:
        flags += f'S{int(max_steiner)}'
    result = triangle.triangulate(data, flags)
    require('triangles' in result, 'Internal plate triangulation returned no elements.')
    return result['vertices'], result['triangles']


def midsurface_polygon(domain, points):
    """Remove micrometre PSLG edges on the new plate, never on retained material.

    Projecting an old joint just inside a rounded outline creates a very thin
    triangle. Use the same geometric precision for that outline and joint;
    original three-dimensional interfaces remain at their original coordinates.
    """
    cleaned = domain.simplify(JOINT_PRECISION, preserve_topology=True)
    require(cleaned.geom_type == 'Polygon' and len(cleaned.interiors) == len(domain.interiors),
            'Midsurface outline cleanup changed projected topology.')
    corners = np.array([p for ring in (cleaned.exterior, *cleaned.interiors) for p in list(ring.coords)[:-1]])
    tree = cKDTree(corners)
    snapped = []
    for point in points:
        q = Point(point)
        if cleaned.boundary.distance(q) <= JOINT_PRECISION:
            point = np.asarray(nearest_points(cleaned.boundary, q)[0].coords[0])
        distance, index = tree.query(point)
        snapped.append(corners[index] if distance <= JOINT_PRECISION else point)
    # Two distinct 3-D joints may project to nearly the same boundary location.
    # They share one new interpolation point; their old branches are kept later.
    unique = sorted({tuple(p) for p in snapped})
    parent = list(range(len(unique)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in sorted(cKDTree(unique).query_pairs(JOINT_PRECISION)) if unique else ():
        ra, rb = root(a), root(b)
        parent[max(ra, rb)] = min(ra, rb)
    retained = {}
    for i, p in enumerate(unique):
        retained.setdefault(root(i), p)
        require(np.linalg.norm(np.asarray(p)-retained[root(i)]) <= 4e-5,
                'Projected plate joints form an extended cleanup chain.')
    require(cleaned.hausdorff_distance(domain) <= JOINT_PRECISION*1.01,
            'Midsurface outline cleanup exceeded source joint precision.')
    return cleaned, list(retained.values())


def coplanar_groups(model, roles, elements):
    by_id = {e.eid: e for e in elements}
    edges = defaultdict(list)
    geometry = {}
    for e in elements:
        p = xyz(model, e)
        normal = np.cross(p[1]-p[0], p[2]-p[0])
        require(np.linalg.norm(normal) > 1e-12, f'Zero-area source shell {e.eid}.')
        geometry[e.eid] = (p[0], normal/np.linalg.norm(normal))
        for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]):
            edges[tuple(sorted((a, b)))].append(e.eid)
    adjacent = defaultdict(set)
    for ids in edges.values():
        if len(ids) == 2:
            a, b = ids
            if by_id[a].pid == by_id[b].pid and roles[a] == roles[b]:
                adjacent[a].add(b)
                adjacent[b].add(a)
    remaining = set(by_id)
    while remaining:
        seed = min(remaining)
        origin, normal = geometry[seed]
        stack, group = [seed], []
        while stack:
            eid = stack.pop()
            if eid not in remaining or np.max(np.abs((xyz(model, by_id[eid])-origin) @ normal)) > PRECISION:
                continue
            remaining.remove(eid)
            group.append(by_id[eid])
            stack.extend(sorted(adjacent[eid] & remaining, reverse=True))
        yield group, origin, normal


def coarsen(model, roles):
    """Free interior vertices may disappear; material joints and RBE3 stay intact."""
    rows = []
    fixed = {n for e in model.elements.values() if e.type != 'CTRIA3' or e.pid not in COARSE_PIDS
             for n in e.node_ids}
    fixed.update(r.refgrid for r in model.rigid_elements.values())
    fixed.update(n for r in model.rigid_elements.values() for ids in r.Gijs for n in ids)
    users = defaultdict(set)
    for e in model.elements.values():
        for n in e.node_ids:
            users[n].add(e.pid)
    fixed.update(n for n, pids in users.items() if len(pids) > 1)
    patches = {pid: list(coplanar_groups(model, roles, triangles(model, pid))) for pid in COARSE_PIDS}
    patch_users = defaultdict(int)
    for groups in patches.values():
        for group, _, _ in groups:
            for n in {n for e in group for n in e.node_ids}:
                patch_users[n] += 1
    fixed.update(n for n, count in patch_users.items() if count > 1)
    next_eid = max([*model.elements, *model.rigid_elements])+1
    next_nid = max(model.nodes)+1
    for pid in COARSE_PIDS:
        original = triangles(model, pid)
        print(f'Coarsening PSHELL {pid}: {len(original)} source triangles', flush=True)
        old_area, replaced, groups = area(model, original), 0, 0
        reasons = defaultdict(int)
        for group, origin, normal in patches[pid]:
            groups += 1
            ids = sorted({n for e in group for n in e.node_ids})
            kept = sorted(set(ids) & fixed)
            required = kept.copy()
            if len(kept) == len(ids) or len(group) < 4:
                reasons['ALL_VERTICES_REQUIRED'] += 1
                continue
            axis = xyz(model, group[0])[1]-origin
            axis /= np.linalg.norm(axis)
            basis = np.column_stack((axis, np.cross(normal, axis)))
            local = {n: (model.nodes[n].xyz-origin) @ basis for n in ids}
            projected_users = defaultdict(list)
            for n in kept:
                projected_users[tuple(np.round(local[n], 9))].append(n)
            coincident = {n for ns in projected_users.values() if len(ns) > 1 for n in ns}
            if coincident:
                reasons['COINCIDENT_REQUIRED_PROJECTED_JOINTS'] += 1
                collar = [e for e in group if coincident.intersection(e.node_ids)]
                collar_ids = {e.eid for e in collar}
                remaining = [e for e in group if e.eid not in collar_ids]
                collar_nodes = {n for e in collar for n in e.node_ids}
                remaining_nodes = {n for e in remaining for n in e.node_ids}
                fixed.update(collar_nodes & remaining_nodes)
                reasons['ORIGINAL_JOINT_COLLAR_TRIANGLES_RETAINED'] += len(collar)
                patches[pid].extend(coplanar_groups(model, roles, remaining))
                continue
            domain = unary_union([Polygon([local[n] for n in e.node_ids]) for e in group])
            if domain.geom_type != 'Polygon' or not domain.is_valid:
                reasons['NON_SIMPLE_PATCH_RETAINED'] += 1
                continue
            rings = (domain.exterior, *domain.interiors)
            corners = {tuple(np.round(p, 9)) for ring in rings for p in list(ring.coords)[:-1]}
            boundary_kept = {tuple(np.round(local[n], 9)) for n in kept if domain.boundary.distance(Point(local[n])) < 1e-8}
            boundary_count = len(corners | boundary_kept)
            desired_vertices = int(np.ceil((.5*len(group)+boundary_count+2-2*len(domain.interiors))/2))
            present_vertices = len(corners | {tuple(np.round(local[n], 9)) for n in kept})
            budget = max(0, desired_vertices-present_vertices)
            free = sorted(set(ids)-set(kept), key=lambda n: (*local[n], n))
            vertices, faces = mesh_polygon(domain, [local[n] for n in kept],
                                            max_area=4*domain.area/len(group))
            if len(faces) < .5*len(group) and budget and free:
                kept += [free[i] for i in np.linspace(0, len(free)-1, min(budget, len(free)), dtype=int)]
                vertices, faces = mesh_polygon(domain, [local[n] for n in kept],
                                                max_area=4*domain.area/len(group))
            if len(faces) >= len(group):
                reasons['ATTACHMENT_OR_QUALITY_LIMIT'] += 1
                continue
            registry = {tuple(np.round(p, 9)): n for n, p in local.items()}
            registry.update({tuple(np.round(local[n], 9)): n for n in kept})
            required_tree = cKDTree([local[n] for n in required]) if required else None
            node_ids = []
            for p in vertices:
                if required_tree is not None:
                    distance, index = required_tree.query(p)
                    if distance <= 5e-10:
                        node_ids.append(required[index])
                        continue
                key = tuple(np.round(p, 9))
                if key not in registry:
                    model.add_grid(next_nid, origin+basis @ p)
                    registry[key] = next_nid
                    next_nid += 1
                node_ids.append(registry[key])
            used_nodes = {node_ids[i] for face in faces for i in face}
            missing = set(required)-used_nodes
            if missing:
                reasons['REQUIRED_ATTACHMENT_NOT_REPRESENTED'] += 1
                collar = [e for e in group if missing.intersection(e.node_ids)]
                remaining = [e for e in group if not missing.intersection(e.node_ids)]
                fixed.update({n for e in collar for n in e.node_ids} & {n for e in remaining for n in e.node_ids})
                patches[pid].extend(coplanar_groups(model, roles, remaining))
                continue
            face_ids = [[node_ids[i] for i in face] for face in faces]
            vertex_xyz = np.array([model.nodes[n].xyz for n in node_ids])
            faces, flips, worst = repair_slivers(vertex_xyz, faces)
            face_ids = [[node_ids[i] for i in face] for face in faces]
            if worst > 1e6 or not set(required).issubset(n for ns in face_ids for n in ns):
                reasons['NUMERICALLY_DEGENERATE_PATCH_RETAINED'] += 1
                continue
            keys = [tuple(sorted(ns)) for ns in face_ids]
            positions = np.array([[model.nodes[n].xyz for n in ns] for ns in face_ids])
            areas = np.linalg.norm(np.cross(positions[:, 1]-positions[:, 0], positions[:, 2]-positions[:, 0]), axis=1)
            if len(set(keys)) != len(keys) or any(len(set(ns)) != 3 for ns in face_ids) or np.any(areas == 0):
                reasons['DEGENERATE_CANDIDATE_RETAINED'] += 1
                continue
            for e in group:
                del model.elements[e.eid]
                role = roles.pop(e.eid)
            for face in faces:
                model.add_ctria3(next_eid, pid, [node_ids[i] for i in face])
                roles[next_eid] = role
                next_eid += 1
            replaced += len(group)-len(faces)
        new = triangles(model, pid)
        new_area = area(model, new)
        require(abs(new_area-old_area) <= max(1e-9, old_area*1e-6), f'Coarsening changed material area: {pid}.')
        rows.append(dict(pid=pid, treatment='COPLANAR_COARSENING', before_elements=len(original),
            after_elements=len(new), reduction_fraction=replaced/max(len(original), 1),
            before_area_m2=old_area, after_area_m2=new_area, patch_count=groups,
            retained_reasons=dict(reasons)))
        print(f'  retained {len(new)} triangles; material area {new_area:.9g} m2', flush=True)
    return rows


class MidSurface:
    """Vertical pairing of the actual upper/lower faces, without a flat-Z fit."""
    def __init__(self, model, pid):
        self.elements = triangles(model, pid)
        selected, self.source_ids = [], []
        for e in self.elements:
            p = xyz(model, e)
            n = np.cross(p[1]-p[0], p[2]-p[0])
            if abs(n[2]) > .5*np.linalg.norm(n):
                selected.append(p)
                self.source_ids.append(e.eid)
        require(selected, f'No upper/lower projected faces on PSHELL {pid}.')
        self.points = np.asarray(selected)
        self.polygons = [Polygon(p[:, :2]) for p in self.points]
        self.tree = STRtree(self.polygons)
        centers = self.points[:, :, 2].mean(axis=1)
        ordered = np.sort(centers)
        require(len(ordered) >= 2, f'Upper/lower pairing ambiguous on PSHELL {pid}.')
        split = int(np.argmax(np.diff(ordered)))
        level = .5*(ordered[split]+ordered[split+1])
        self.upper = centers > level
        require(self.upper.any() and (~self.upper).any()
                and self.points[~self.upper, :, 2].max() < self.points[self.upper, :, 2].min(),
                f'Upper/lower pairing ambiguous: overlapping vertical face families on PSHELL {pid}.')
        self.band_ids = [np.flatnonzero(self.upper == flag) for flag in (False, True)]
        self.band_trees = [STRtree([self.polygons[i] for i in ids]) for ids in self.band_ids]
        # Union the native faces before rounding the outline. Rounding each
        # triangle first can open micrometre holes along internal diagonals.
        projected = unary_union(self.polygons)
        self.domain = set_precision(projected, PRECISION)
        require(self.domain.is_valid and self.domain.geom_type in ('Polygon', 'MultiPolygon'),
                f'Invalid projected central plate domain: {pid}.')
        def holes(domain):
            parts = [domain] if domain.geom_type == 'Polygon' else domain.geoms
            return sum(len(p.interiors) for p in parts)
        self.source_holes, self.projected_holes = holes(projected), holes(self.domain)
        require(self.source_holes == self.projected_holes,
                f'Projected outline quantization changed source hole topology: PID={pid}.')
        self.maximum_pairing_projection_gap = 0.

    def height(self, point):
        q = Point(point)
        heights = []
        for tree, indices in zip(self.band_trees, self.band_ids):
            nearest = int(tree.nearest(q))
            polygon = self.polygons[indices[nearest]]
            projected = q if polygon.covers(q) else nearest_points(polygon, q)[0]
            gap = q.distance(projected)
            # Tapered upper/lower outlines need not coincide. Pair their local
            # nearest edges within the same original silhouette, never across a hole.
            if gap > PRECISION:
                line = LineString([q.coords[0], projected.coords[0]])
                require(line.difference(self.domain.buffer(JOINT_PRECISION)).length <= PRECISION,
                        f'Upper/lower pairing crosses the original projected boundary or hole: {list(point)}.')
            self.maximum_pairing_projection_gap = max(self.maximum_pairing_projection_gap, gap)
            p = self.points[indices[nearest]]
            uv = np.linalg.solve((p[1:, :2]-p[0, :2]).T, np.asarray(projected.coords[0])-p[0, :2])
            bary = np.array([1-uv.sum(), *uv])
            require(np.min(bary) >= -1e-7, f'Upper/lower interpolation outside source face at {list(point)}.')
            heights.append(float(bary @ p[:, 2]))
        require(heights[1] > heights[0], f'Upper/lower pairing ambiguous at XY={list(point)}: {heights}.')
        return .5*sum(heights)


def connection_motion(model, ref, ids):
    matrix, _ = rigid_patch_matrix([model.nodes[n].xyz for n in ids], model.nodes[ref].xyz)
    singular = np.linalg.svd(matrix, compute_uv=False)
    condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf')
    residual = float(np.linalg.norm(np.linalg.pinv(matrix) @ matrix-np.eye(6))/np.sqrt(6))
    require(condition <= 1e4 and residual <= 1e-9,
            f'Local interface at GRID {ref} is rank deficient or poorly conditioned: {condition}, {residual}.')
    return condition, residual


def single_layer(model, roles):
    rows, connection_rows = [], []
    next_eid = max([*model.elements, *model.rigid_elements])+1
    next_nid = max(model.nodes)+1
    for pid in PLATE_PIDS:
        print(f'Building paired midsurface: PSHELL {pid}', flush=True)
        source = copy.deepcopy(model)
        surface = MidSurface(source, pid)
        selected = {e.eid for e in surface.elements}
        old_nodes = {n for e in surface.elements for n in e.node_ids}
        material_others = {n for e in source.elements.values() if e.eid not in selected for n in e.node_ids}
        shared = old_nodes & material_others
        references = {r.refgrid: r for r in source.rigid_elements.values() if r.refgrid in old_nodes}
        anchors = sorted(shared | set(references))
        # Retained material branches identify which old joints may share a local interpolation.
        branches, branch_nodes = defaultdict(set), defaultdict(set)
        for e in source.elements.values():
            if e.eid not in selected:
                key = (e.pid, roles[e.eid])
                for n in shared.intersection(e.node_ids):
                    branches[n].add(key)
                    branch_nodes[key].add(n)
        branch_trees = {}
        for key, ns in branch_nodes.items():
            ordered = sorted(ns)
            branch_trees[key] = (ordered, cKDTree([source.nodes[n].xyz for n in ordered]))
        by_xy = defaultdict(list)
        for n in anchors:
            by_xy[tuple(np.round(source.nodes[n].xyz[:2], 6))].append(n)
        # Upper/lower junction coordinates differ at the source's 2e-5 m
        # merging precision. One midsurface point represents such paired joints.
        keys = sorted(by_xy)
        parent = list(range(len(keys)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in sorted(cKDTree(keys).query_pairs(JOINT_PRECISION)) if keys else ():
            ra, rb = root(a), root(b)
            parent[max(ra, rb)] = min(ra, rb)
        merged = defaultdict(list)
        for i, key in enumerate(keys):
            merged[root(i)].extend(by_xy[key])
        by_xy = defaultdict(list)
        maximum_joint_shift = 0.
        for old in merged.values():
            points = np.array([source.nodes[n].xyz[:2] for n in old])
            point = points.mean(axis=0)
            shift = float(np.linalg.norm(points-point, axis=1).max())
            require(shift <= 4e-5, 'Paired source joints form an extended spatial chain.')
            maximum_joint_shift = max(maximum_joint_shift, shift)
            by_xy[tuple(np.round(point, 6))].extend(old)
        registry = {tuple(np.round(n.xyz, 12)): nid for nid, n in source.nodes.items() if nid in material_others}
        for eid in selected:
            del model.elements[eid]
        for rid, r in list(model.rigid_elements.items()):
            if r.refgrid in old_nodes and r.refgrid not in material_others:
                del model.rigid_elements[rid]
        polygons = [surface.domain] if surface.domain.geom_type == 'Polygon' else list(surface.domain.geoms)
        pending, new_count, eligible_nodes = {}, 0, set()
        for domain in polygons:
            local_anchors = [p for p in by_xy if domain.buffer(2*PRECISION).covers(Point(p))]
            meshing_domain, local_anchors = midsurface_polygon(domain, local_anchors)
            vertices, faces = mesh_polygon(meshing_domain, local_anchors, max_area=.0225,
                max_steiner=max(5000, int(np.ceil(domain.area/.0225))), fixed_boundary=False)
            faces, flips, worst = repair_slivers(vertices, faces, limit=100.)
            require(worst <= 100., f'Midsurface projected triangulation is too slender: PID={pid}, shape={worst}.')
            print(f'  paired-domain triangulation: {len(vertices)} vertices, {len(faces)} triangles', flush=True)
            ids = []
            for p in vertices:
                z = surface.height(p)
                point = np.array([*p, z])
                key = tuple(np.round(point, 12))
                if key not in registry:
                    registry[key] = next_nid
                    model.add_grid(next_nid, point)
                    next_nid += 1
                nid = registry[key]
                ids.append(nid)
            faces, flips, worst = repair_slivers(np.array([model.nodes[n].xyz for n in ids]), faces, limit=100.)
            require(worst <= 100., f'Unresolved numerically degenerate midsurface triangles: PID={pid}, shape={worst}.')
            used_indices = sorted(set(faces.ravel()))
            eligible_nodes.update(ids[i] for i in used_indices if ids[i] not in material_others)
            for face in faces:
                centroid = np.mean(vertices[face], axis=0)
                # Check the element interior as well as vertices for paired coverage.
                surface.height(centroid)
                location = Point(centroid)
                hit = surface.tree.query(location.buffer(2*PRECISION))
                candidates = [i for i in hit if surface.polygons[i].distance(location) <= 2*PRECISION]
                require(candidates, f'New midsurface triangle has no source role at XY={centroid.tolist()}.')
                model.add_ctria3(next_eid, pid, [ids[i] for i in face])
                roles[next_eid] = roles[surface.source_ids[candidates[0]]]
                next_eid += 1
                new_count += 1
        # Consume each source joint once, rather than attaching every nearby
        # quality vertex to a separate fit of that same joint.
        if by_xy:
            eligible = sorted(eligible_nodes)
            require(eligible, 'No local midsurface interpolation node remains.')
            retained_tree = cKDTree([model.nodes[n].xyz[:2] for n in eligible])
            for point, old in by_xy.items():
                distance, index = retained_tree.query(point)
                require(distance <= .6,
                        f'An original midsurface attachment cannot be retained: XY={point}, distance={distance}.')
                pending.setdefault(eligible[index], []).extend(old)
        print(f'  {new_count} midsurface triangles; {len(pending)} projected joints', flush=True)
        for nid, old in sorted(pending.items()):
            old = sorted(set(old))
            retained = sorted(set(old) & shared)
            if retained:
                keys = {k for n in retained for k in branches[n]}
                point = model.nodes[nid].xyz
                pool = set()
                for key in keys:
                    ordered, tree = branch_trees[key]
                    pool.update(ordered[i] for i in tree.query_ball_point(point, .6))
                pool = sorted(pool, key=lambda n: (np.linalg.norm(source.nodes[n].xyz-point), n))
                support = []
                for n in pool:
                    if np.linalg.norm(source.nodes[n].xyz-point) > .6:
                        break
                    support.append(n)
                    if len(support) >= 3:
                        try:
                            condition, residual = connection_motion(model, nid, support)
                            break
                        except ValueError:
                            pass
                condition, residual = connection_motion(model, nid, support)
                weights, comps, groups = [1.], ['123'], [support]
                refc = '123456'
                kind = 'OFFSET_ORIGINAL_MATERIAL_INTERFACE'
            else:
                originals = [references[n] for n in old if n in references]
                weights, comps, groups = [], [], []
                for original in originals:
                    require(str(original.refc) in ('123', '123456') and not original.Gmi,
                            'Unsupported central source RBE3 dependent components.')
                    for w, c, g in zip(original.weights, original.comps, original.Gijs):
                        require(str(c) == '123', 'Central RBE3 must interpolate translations.')
                        weights.append(float(w)/len(originals))
                        comps.append(str(c))
                        groups.append(list(g))
                combined = defaultdict(float)
                for weight, component, group in zip(weights, comps, groups):
                    for n in group:
                        combined[(component, n)] += weight
                weights = [w for (_, n), w in sorted(combined.items())]
                comps = [c for (c, n), w in sorted(combined.items())]
                groups = [[n] for (c, n), w in sorted(combined.items())]
                support = sorted({n for group in groups for n in group})
                refc = ''.join(sorted({c for original in originals for c in str(original.refc)}))
                condition, residual = connection_motion(model, nid, support)
                kind = 'INHERITED_ORIGINAL_SKIN_BRANCHES'
            require(weights and nid not in support, 'Invalid new local plate interpolation.')
            model.add_rbe3(next_eid, nid, refc, weights, comps, groups)
            connection_rows.append(dict(eid=next_eid, reference_grid=nid, kind=kind,
                source_joint_grids=old, independent_nodes=len(support), matrix_rank=6,
                reference_components=refc,
                source_joint_maximum_projected_offset_m=float(max(
                    np.linalg.norm(source.nodes[n].xyz[:2]-model.nodes[nid].xyz[:2]) for n in old)),
                condition_number=condition, rigid_motion_relative_residual=residual))
            next_eid += 1
        old_area, new_area = area(source, surface.elements), area(model, triangles(model, pid))
        rows.append(dict(pid=pid, treatment='SINGLE_MIDSURFACE', before_elements=len(selected),
            after_elements=new_count, before_area_m2=old_area, after_area_m2=new_area,
            thickness_m=model.properties[pid].t, source_joint_count=len(anchors),
            projected_joint_count=len(pending), maximum_pairing_projection_gap_m=surface.maximum_pairing_projection_gap,
            maximum_paired_joint_xy_shift_m=maximum_joint_shift,
            outline_cleanup_precision_m=JOINT_PRECISION,
            source_projected_holes=surface.source_holes, revised_projected_holes=surface.projected_holes))
        for eid in selected:
            del roles[eid]
    return rows, connection_rows


def validate_connections(model):
    refs = {}
    for r in model.rigid_elements.values():
        require(r.refgrid not in refs, f'Duplicate RBE3 reference: {r.refgrid}.')
        refs[r.refgrid] = {n for ids in r.Gijs for n in ids}
        require(r.refgrid not in refs[r.refgrid] and all(n in model.nodes for n in refs[r.refgrid]),
                f'Invalid RBE3 nodes: {r.eid}.')
    active, complete = set(), set()
    def visit(n):
        require(n not in active, f'RBE3 dependency cycle: {n}.')
        if n in complete:
            return
        active.add(n)
        for child in refs[n] & refs.keys():
            visit(child)
        active.remove(n)
        complete.add(n)
    for n in refs:
        visit(n)


def check_protected(before, model):
    require(not (model.elements.keys() & model.rigid_elements.keys()), 'Material / rigid element IDs overlap.')
    protected = [e for e in before.elements.values() if e.type != 'CTRIA3'
                 or e.pid in set(SKIN_PIDS.values()) | {13000024}]
    for e in protected:
        require(e.eid in model.elements and same_fields(e.raw_fields(), model.elements[e.eid].raw_fields()),
                f'Protected element changed: {e.eid}.')
        for n in e.node_ids:
            require(n in model.nodes and same_fields(before.nodes[n].raw_fields(), model.nodes[n].raw_fields()),
                    f'Protected GRID changed: {n}.')
    for name in ('properties', 'materials'):
        old, new = getattr(before, name), getattr(model, name)
        require(set(old) == set(new) and all(same_fields(v.raw_fields(), new[k].raw_fields()) for k, v in old.items()),
                f'Protected {name} changed.')
    changed_nodes = {n for e in before.elements.values() if e.pid in PLATE_PIDS for n in e.node_ids}
    retained_nodes = {n for e in before.elements.values() if e.pid not in PLATE_PIDS for n in e.node_ids}
    for rid, r in before.rigid_elements.items():
        if r.refgrid not in changed_nodes or r.refgrid in retained_nodes:
            require(rid in model.rigid_elements and same_fields(r.raw_fields(), model.rigid_elements[rid].raw_fields()),
                    f'Unchanged source RBE3 altered: {rid}.')
    seen = set()
    for e in model.elements.values():
        require(all(n in model.nodes for n in e.node_ids), f'Missing element GRID: {e.eid}.')
        if e.type == 'CTRIA3':
            key = tuple(sorted(e.node_ids))
            require(key not in seen and area(model, [e]) > 0., f'Duplicate or zero-area shell: {e.eid}.')
            seen.add(key)
    validate_connections(model)
    for pid in (*COARSE_PIDS, *PLATE_PIDS):
        metric = shape_metrics(model, triangles(model, pid))
        require(metric['maximum_shape_factor'] <= (100. if pid in PLATE_PIDS else 1e6),
                f'Numerically degenerate shell after write/read: PID={pid}, {metric}.')


def revise_mesh(before, roles):
    model, roles = copy.deepcopy(before), copy.deepcopy(roles)
    names = {pid: name for name, pid in SKIN_PIDS.items()}
    for eid, element in model.elements.items():
        if eid not in roles and element.pid in names:
            roles[eid] = ('skin_shell', (names[element.pid],))
    require(set(roles) == set(model.elements), 'Source element role coverage is incomplete.')
    coarse_rows = coarsen(model, roles)
    plate_rows, connections = single_layer(model, roles)
    used = {n for e in model.elements.values() for n in e.node_ids}
    used.update(n for r in model.rigid_elements.values() for ids in r.Gijs for n in ids)
    used.update(r.refgrid for r in model.rigid_elements.values())
    for nid in set(model.nodes)-used:
        del model.nodes[nid]
    require(set(roles) == set(model.elements), 'Revised element role coverage is incomplete.')
    check_protected(before, model)
    return model, roles, coarse_rows+plate_rows, connections
