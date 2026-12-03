"""Conforming longitudinal box panels and true surface-section containment."""

from __future__ import annotations

from collections import Counter
from math import ceil
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from mesh.mesh_data import BeamElement, BeamNode, InternalShellElement, InternalShellProperty, Rbe3Connection


class SurfaceSections:
    """Intersect the closed outer triangle mesh, preserving concave cross sections."""

    def __init__(self, mesh, config):
        self.axes = tuple({'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map[k]]
                          for k in ('longitudinal', 'lateral', 'vertical'))
        triangles = []
        for element in mesh.elements:
            points = [mesh.node_by_ref(n).xyz for n in element.node_refs]
            triangles.append(points[:3])
            if len(points) == 4:
                triangles.append([points[0], points[2], points[3]])
        self.triangles = np.asarray(triangles)[:, :, self.axes]
        self.cache = {}
        self.region_cache = {}

    def segments(self, x):
        key = round(float(x), 6)
        if key not in self.cache:
            tris = self.triangles
            tris = tris[(tris[:, :, 0].min(axis=1) <= x + 1e-9)
                        & (tris[:, :, 0].max(axis=1) >= x - 1e-9)]
            tris = tris[np.ptp(tris[:, :, 0], axis=1) >= 1e-9]
            following = np.roll(tris, -1, axis=1)
            delta = following[:, :, 0] - tris[:, :, 0]
            ratio = np.divide(x-tris[:, :, 0], delta,
                              out=np.full_like(delta, np.inf), where=np.abs(delta)>1e-12)
            valid = (ratio >= -1e-9) & (ratio <= 1+1e-9)
            points = tris[:, :, 1:] + np.where(valid, ratio, 0)[:, :, None]*(following[:, :, 1:]-tris[:, :, 1:])
            pairs = ((0,1),(0,2),(1,2))
            distances = np.stack([np.where(valid[:,a]&valid[:,b],
                np.sum((points[:,a]-points[:,b])**2,axis=1),-1) for a,b in pairs],axis=1)
            selected = np.argmax(distances,axis=1)
            endpoints = np.asarray(pairs)[selected]
            segments = points[np.arange(len(points))[:,None],endpoints]
            self.cache[key] = segments[np.max(distances,axis=1)>1e-18]
        return self.cache[key]

    def margin(self, xyz):
        import shapely
        from shapely.geometry import Point
        x, y, z = np.asarray(xyz)[list(self.axes)]
        key = round(float(x), 6)
        if key not in self.region_cache:
            lines = shapely.linestrings(np.round(self.segments(x), 7))
            network = shapely.union_all(lines)
            polygons = shapely.polygonize(shapely.get_parts(network))
            self.region_cache[key] = shapely.union_all(shapely.get_parts(polygons))
        region = self.region_cache[key]
        if region.is_empty:
            return -float('inf')
        point = Point(y, z)
        distance = point.distance(region.boundary)
        return float(distance) if region.covers(point) else -float(distance)


def _pslg_mesh(polygon, lines, area=None, quality_angle=20, max_vertices=500):
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from shapely import set_precision
    import triangle

    # Round-off from independently intersected panels must not create micron-wide cells.
    polygon = set_precision(polygon, 1e-5)
    if polygon.is_empty:
        return np.empty((0,2)), []
    network = unary_union([polygon.boundary, *[set_precision(line, 1e-5) for line in lines]])
    vertices, index, segments = [], {}, []
    for line in getattr(network, 'geoms', [network]):
        coords = list(line.coords)
        for a, b in zip(coords, coords[1:]):
            ids = []
            for p in (a, b):
                key = tuple(round(v, 9) for v in p)
                if key not in index:
                    index[key] = len(vertices)
                    vertices.append(p)
                ids.append(index[key])
            if ids[0] != ids[1]:
                segments.append(ids)
    # Conforming intersections retain their boundary points; unrestricted quality
    # refinement of acute junctions creates vanishing cells and is not safe here.
    if len(vertices) < 3:
        return np.empty((0,2)), []
    quality = '' if quality_angle is None else f'q{quality_angle}'
    options = 'pYQ' if area is None else f'p{quality}a{area:.12f}S2000Q'
    result = triangle.triangulate({'vertices': np.asarray(vertices),
                                   'segments': np.asarray(segments)}, options)
    if area is not None and len(result['vertices']) > max_vertices:
        raise ValueError(f'Excessive panel refinement: {len(vertices)} boundary vertices, '
                         f'{len(result["vertices"])} mesh vertices, bounds={polygon.bounds}.')
    from shapely.geometry import Point
    def has_area(tri):
        a, b, c = result['vertices'][tri]
        return abs(float((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))) > 1e-10
    return result['vertices'], [tri for tri in result.get('triangles', [])
                               if has_area(tri) and polygon.covers(Point(result['vertices'][tri].mean(axis=0)))]


def extend_fuselage_box(mesh, model, config):
    """Add skins, share intersection nodes with bulkheads and the elevator web."""
    if not config.fuselage_longitudinal_box_enabled:
        return
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union, split

    axes = tuple({'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map[k]]
                 for k in ('longitudinal', 'lateral', 'vertical'))
    node_map = {n.nid: n for n in model.beam_nodes}
    registry = {tuple(round(v, 8) for v in n.xyz): n for n in model.beam_nodes}
    merge_tolerance = 2e-5
    spatial_registry = {}
    def spatial_key(point):
        return tuple(int(np.floor(v / merge_tolerance)) for v in point)
    for value in model.beam_nodes:
        spatial_registry.setdefault(spatial_key(value.xyz), []).append(value)
    next_nid = max(node_map, default=config.internal_structure_grid_id_offset - 1) + 1
    next_eid = max([e.eid for e in model.beam_elements + model.internal_shell_elements],
                   default=config.internal_structure_element_id_offset - 1) + 1
    surface = SurfaceSections(mesh, config)
    component_names = {component.zone_name.lower(): component.component_name.lower()
                       for component in getattr(mesh, 'components', ())}
    elevator_start = min((n.xyz[axes[0]] for n in mesh.nodes
                          if component_names.get(n.zone_name.lower(), n.zone_name.lower()) == 'elev'),
                         default=float('inf'))
    name = 'internal_fuselage_longitudinal_box'
    root_elements = [e for e in model.internal_shell_elements
                     if e.component_name == 'internal_wing_root_carrythrough_web']
    bulkheads = [e for e in model.internal_shell_elements
                 if e.component_name == 'internal_fuselage_bulkhead']
    if not root_elements or not bulkheads:
        raise ValueError('Longitudinal box requires the wing carrythrough and fuselage bulkheads.')
    # The previous convex-hull projection moved some frame points longitudinally.
    # Restore each bulkhead to its center plane and inset within the true section.
    for center_node in list(model.beam_nodes):
        if center_node.component_name != 'internal_fuselage_bulkhead_center':
            continue
        members = {nid for e in bulkheads for nid in e.node_ids
                   if node_map[nid].station_index == center_node.station_index}
        center = np.asarray(center_node.xyz)[list(axes)]
        for nid in members:
            value = node_map[nid]
            point = np.asarray(value.xyz)[list(axes)]
            point[0] = center[0]
            for scale in np.linspace(1., 0.5, 101):
                candidate = center + scale*(point-center)
                global_point = np.empty(3); global_point[list(axes)] = candidate
                if surface.margin(global_point) >= config.internal_structure_min_clearance-1e-6:
                    value.xyz = tuple(float(v) for v in global_point)
                    break
            else:
                raise ValueError(f'Cannot place bulkhead GRID {nid} inside its section plane.')
        for rows in model.fuselage_frame_metadata_by_component.values():
            if center_node.station_index < len(rows):
                rows[center_node.station_index]['longitudinal'] = float(center[0])
    registry = {tuple(round(v, 8) for v in n.xyz): n for n in model.beam_nodes}
    spatial_registry.clear()
    for value in model.beam_nodes:
        spatial_registry.setdefault(spatial_key(value.xyz), []).append(value)
    elevator_rows = [r for r in model.internal_structure_station_rows
                     if r.get('structure_kind') == 'control_surface_box' and r['chain'] == 'elev']
    if not elevator_rows:
        raise ValueError('Longitudinal box requires the real elev structural wing box.')
    property_ = next(p for p in model.internal_shell_properties if p.pid == root_elements[0].pid)
    pid = property_.pid
    if abs(property_.thickness - config.fuselage_longitudinal_box_thickness) > 1e-12:
        pid = max(p.pid for p in model.internal_shell_properties + model.beam_properties) + 1
        model.internal_shell_properties.append(InternalShellProperty(
            pid, config.material_id, config.fuselage_longitudinal_box_thickness, name))

    def coords(nid):
        return np.asarray(node_map[nid].xyz)[list(axes)]

    def xyz(local):
        point = np.empty(3)
        point[list(axes)] = local
        return tuple(float(v) for v in point)

    def node(local, owner='fuselage'):
        nonlocal next_nid
        if local[0] > elevator_start + 1e-8:
            owner = 'elev'
        point = xyz(local)
        key = tuple(round(v, 8) for v in point)
        if key not in registry:
            cell = spatial_key(point)
            for offset in product((-1,0,1),repeat=3):
                for existing in spatial_registry.get(tuple(a+b for a,b in zip(cell,offset)), []):
                    if np.linalg.norm(np.asarray(existing.xyz)-point) <= merge_tolerance:
                        registry[key] = existing
                        return existing
            value = BeamNode(next_nid, point, name, 0)
            next_nid += 1
            registry[key] = value
            node_map[value.nid] = value
            model.beam_nodes.append(value)
            model.internal_node_owner_components[value.nid] = [owner]
            spatial_registry.setdefault(cell, []).append(value)
        return registry[key]

    def shell(nodes, panel_pid=pid, component=name):
        nonlocal next_eid
        if len({n.nid for n in nodes}) < 3:
            return None
        points = np.asarray([n.xyz for n in nodes])
        if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) < 1e-10:
            return
        value = InternalShellElement(next_eid, panel_pid, [n.nid for n in nodes], component)
        next_eid += 1
        model.internal_shell_elements.append(value)
        model.internal_element_owner_components[value.eid] = sorted({
            owner for n in nodes for owner in model.internal_node_owner_components.get(n.nid, [])})
        return value

    def replace(elements, replacements):
        old_ids = {e.eid for e in elements}
        model.internal_shell_elements[:] = [e for e in model.internal_shell_elements if e.eid not in old_ids]
        for eid in old_ids:
            model.internal_element_owner_components.pop(eid, None)
        for owner, ids in model.fuselage_support_element_ids_by_component.items():
            model.fuselage_support_element_ids_by_component[owner] = [i for i in ids if i not in old_ids]
            if any(i in old_ids for i in ids):
                model.fuselage_support_element_ids_by_component[owner].extend(replacements)

    # The carrythrough boundary includes clearance-adjusted points; retain them exactly.
    edge_counts = Counter(tuple(sorted((a, b))) for e in root_elements
                          for a, b in zip(e.node_ids, e.node_ids[1:] + e.node_ids[:1]))
    boundary = [edge for edge, count in edge_counts.items() if count == 1]
    root_ids = {n for e in root_elements for n in e.node_ids}
    root_x = [coords(n)[0] for n in root_ids]
    x_front, x_rear = min(root_x), max(root_x)
    side_polygons = []
    for sign in (-1, 1):
        width = max(sign * coords(n)[1] for n in root_ids)
        edges = [edge for edge in boundary if all(sign * coords(n)[1] > 0.9 * width for n in edge)]
        lines = [LineString([coords(n)[[0, 2]] for n in edge]) for edge in edges]
        region = unary_union(list(polygonize(unary_union(lines))))
        if region.geom_type != 'Polygon':
            raise ValueError('Cannot reconstruct the continuous carrythrough side boundary.')
        side_polygons.append((sign, region, edges))

    x_front = max(polygon.bounds[0] for _, polygon, _ in side_polygons)
    x_rear = min(polygon.bounds[2] for _, polygon, _ in side_polygons)

    def root_section(x):
        result = []
        for sign, polygon, edges in side_polygons:
            intersections = []
            for a, b in edges:
                pa, pb = coords(a), coords(b)
                if abs(pb[0] - pa[0]) < 1e-10:
                    if abs(x - pa[0]) < 1e-8:
                        intersections.extend([pa, pb])
                else:
                    t = (x - pa[0]) / (pb[0] - pa[0])
                    if -1e-8 <= t <= 1 + 1e-8:
                        intersections.append(pa + t * (pb - pa))
            low = min(intersections, key=lambda p: p[2])
            high = max(intersections, key=lambda p: p[2])
            result.append((low, high))
        return np.asarray([result[0][0], result[1][0], result[1][1], result[0][1]])

    bulkhead_x = sorted({float(coords(e.node_ids[0])[0]) for e in bulkheads})
    bulkhead_x = [x for i, x in enumerate(bulkhead_x)
                  if i == 0 or x - bulkhead_x[i-1] > 1e-7]
    first_x = min(bulkhead_x)
    elev_lower = sorted([coords(int(r['front_lower_grid'])) for r in elevator_rows], key=lambda p: p[1])
    elev_upper = sorted([coords(int(r['front_upper_grid'])) for r in elevator_rows], key=lambda p: p[1])
    elev_section = np.asarray([elev_lower[0], elev_lower[-1], elev_upper[-1], elev_upper[0]])
    last_x = float(elev_section[:, 0].mean())
    elev_ids = {n.nid for n in model.beam_nodes
                if 'elev' in model.internal_node_owner_components.get(n.nid, [])
                and abs(coords(n.nid)[0] - last_x) < 1e-7}
    edge = config.fuselage_longitudinal_box_target_edge
    clearance = max(config.internal_structure_min_clearance,
                    0.5 * (0.008 + config.fuselage_longitudinal_box_thickness))
    frame_groups = {}
    frame_nids = {n for e in model.beam_elements if e.component_name in (
        'internal_fuselage_frame', 'internal_fuselage_secondary_frame') for n in (e.ga,e.gb)}
    for nid in sorted(frame_nids):
        value = node_map[nid]
        frame_groups.setdefault((value.component_name,value.station_index),[]).append(nid)
    frame_sections = [(float(np.median([coords(n)[0] for n in group])),group)
                      for group in frame_groups.values()]
    frame_x = [x for x,_ in frame_sections]
    chord_groups = []
    for x in sorted(root_x):
        if not chord_groups or x-chord_groups[-1][-1] > 10*merge_tolerance:
            chord_groups.append([x])
        else:
            chord_groups[-1].append(x)
    chord_stations = [float(np.median(group)) for group in chord_groups
                      if x_front+10*merge_tolerance < np.median(group) < x_rear-10*merge_tolerance]
    stations = sorted({first_x, x_front, x_rear, last_x,
                       *chord_stations,
                       *[x for x in frame_x + bulkhead_x if first_x < x < last_x]})
    stations = [x for i, x in enumerate(stations) if i == 0 or x - stations[i-1] > 1e-7]

    def extension_section(x):
        # A shared structural interface must retain the existing section, including
        # its sub-millimetre clearance tolerance; independently shrinking it leaves a slit.
        if abs(x-x_front)<1e-7 or abs(x-x_rear)<1e-7:
            return root_section(x)
        if x <= x_front:
            section = root_section(x_front).copy()
        elif x >= x_rear:
            t = min(1., (x - x_rear) / (max(bulkhead_x) - x_rear))
            section = (1 - t) * root_section(x_rear) + t * elev_section
        else:
            return root_section(x)
        section[:, 0] = x
        # Keep a symmetric cross section while shrinking into the true concave outline.
        center = section.mean(axis=0)
        required = max(clearance, config.internal_structure_clearance_ratio * np.ptp(section[:, 2]))
        for scale in np.linspace(1, 0.1, 91):
            candidate = center + scale * (section - center)
            samples = [*candidate, *[(a + b) / 2 for a, b in zip(candidate, np.roll(candidate, -1, axis=0))]]
            if min(surface.margin(xyz(p)) for p in samples) >= required - getattr(
                config,'internal_structure_containment_tolerance',0.001):
                return candidate
        raise ValueError(f'No internal longitudinal box cross section fits at x={x:.6f}.')

    sections = {x: extension_section(x) for x in stations}
    for left, right in zip(stations, stations[1:]):
        count = max(1, int(ceil((right - left) / edge)))
        for i in range(1, count):
            x = left + (right - left) * i / count
            sections[x] = extension_section(x)
    stations = sorted(sections)

    stringer_spacing = getattr(config,'fuselage_longitudinal_box_stringer_spacing',0.)
    stringer_property = None
    if stringer_spacing>0:
        from dataclasses import replace as replace_dataclass
        source = next(p for p in model.beam_properties
                      if p.component_name=='internal_fuselage_secondary_longeron')
        stringer_property = replace_dataclass(source,
            pid=max(p.pid for p in model.beam_properties+model.internal_shell_properties)+1,
            component_name=name+'_stringer')
        model.beam_properties.append(stringer_property)
    stringer_divisions = max(1,int(ceil(max(np.linalg.norm(s[1]-s[0]) for s in sections.values())
                                        / max(stringer_spacing,1e-9)))) if stringer_property else 1

    # Replace, rather than overlay, the legacy coarse carrythrough upper/lower skins.
    old_root_skins = []
    for element in root_elements:
        points = np.asarray([coords(n) for n in element.node_ids])
        normal = np.cross(points[1]-points[0], points[2]-points[0])
        if abs(normal[2]) > .5*np.linalg.norm(normal):
            old_root_skins.append(element)
    replace(old_root_skins, [])
    old_root_skin_ids = {e.eid for e in old_root_skins}
    root_elements = [e for e in root_elements if e.eid not in old_root_skin_ids]

    # Surface panels are meshed in (x, perimeter fraction), then mapped to 3D.
    new_faces = []
    for a_x, b_x in zip(stations, stations[1:]):
        a, b = sections[a_x], sections[b_x]
        in_root = a_x >= x_front - 1e-8 and b_x <= x_rear + 1e-8
        for face in range(4):
            a0, a1 = a[face], a[(face + 1) % 4]
            b0, b1 = b[face], b[(face + 1) % 4]
            width = max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0))
            divisions = max(1, int(ceil(width / edge)))
            fractions_a, fractions_b = {0., 1.}, {0., 1.}
            for x, start, end, fractions in [(a_x, a0, a1, fractions_a), (b_x, b0, b1, fractions_b)]:
                for nid in root_ids | elev_ids:
                    p = coords(nid)
                    direction = end - start
                    t = float(np.dot(p - start, direction) / np.dot(direction, direction))
                    if -1e-8 <= t <= 1+1e-8 and np.linalg.norm(p - (start + t * direction)) < 1e-7:
                        fractions.add(float(np.clip(t, 0, 1)))
            fractions_a.update(np.linspace(0, 1, divisions + 1))
            fractions_b.update(np.linspace(0, 1, divisions + 1))
            width = max(width, 1e-9)
            lines = [LineString([(a_x, t * width) for t in sorted(fractions_a)]),
                     LineString([(b_x, t * width) for t in sorted(fractions_b)])]
            rail_fractions = np.linspace(0,1,stringer_divisions+1) if (
                stringer_property and face in (0,2)) else []
            lines.extend(LineString([(a_x,t*width),(b_x,t*width)]) for t in rail_fractions)
            polygon = Polygon([(a_x, 0), (b_x, 0), (b_x, width), (a_x, width)])
            vertices, tris = _pslg_mesh(polygon, lines, area=edge * edge / 2)
            ids = []
            for x, offset in vertices:
                t = (x - a_x) / (b_x - a_x)
                start = (1-t)*a0 + t*b0
                end = (1-t)*a1 + t*b1
                value = node(start + offset / width * (end - start), 'elev' if x >= last_x-1e-8 else 'fuselage')
                ids.append(value)
            for tri in tris:
                component = 'internal_wing_root_carrythrough_web' if in_root and face in (0,2) else name
                value = shell([ids[i] for i in tri], component=component)
                if value is not None:
                    new_faces.append(value)
            for fraction in rail_fractions:
                rail = sorted((p[0],ids[i].nid) for i,p in enumerate(vertices)
                              if abs(p[1]/width-fraction)<merge_tolerance/width)
                for (_,ga),(_,gb) in zip(rail,rail[1:]):
                    if ga==gb:
                        continue
                    model.beam_elements.append(BeamElement(next_eid,stringer_property.pid,ga,gb,
                                               xyz([0,0,1]),name+'_stringer'))
                    model.internal_element_owner_components[next_eid]=['fuselage']
                    next_eid+=1

    # Split existing carrythrough skins at bulkhead intersections before noding both meshes.
    for original in list(root_elements):
        pts = np.asarray([coords(n) for n in original.node_ids])
        cuts = [x for x in bulkhead_x if pts[:, 0].min()+1e-8 < x < pts[:, 0].max()-1e-8]
        if not cuts:
            continue
        normal = np.cross(pts[1]-pts[0], pts[2]-pts[0])
        drop = int(np.argmax(np.abs(normal)))
        plane_axes = [i for i in range(3) if i != drop]
        polygons = [Polygon(pts[:, plane_axes])]
        for x in cuts:
            cut = LineString([(x, -100), (x, 100)])
            polygons = [p for old in polygons for p in split(old, cut).geoms]
        replacements = []
        for polygon in polygons:
            vertices, tris = _pslg_mesh(polygon, [])
            values = []
            for p in vertices:
                local = pts[0].copy()
                local[plane_axes] = p
                local[drop] = pts[0, drop] - np.dot(normal[plane_axes], local[plane_axes]-pts[0, plane_axes])/normal[drop]
                values.append(node(local))
            for tri in tris:
                value = shell([values[i] for i in tri], original.pid, original.component_name)
                if value is not None:
                    replacements.append(value.eid)
        replace([original], replacements)

    def cross_segments(elements, x):
        lines = []
        for e in elements:
            pts = np.asarray([coords(n) for n in e.node_ids])
            if np.ptp(pts[:, 0]) < 1e-8:
                continue
            points = []
            for a, b in zip(pts, np.roll(pts, -1, axis=0)):
                if abs(b[0]-a[0]) < 1e-12:
                    continue
                t = (x-a[0])/(b[0]-a[0])
                if -1e-8 <= t <= 1+1e-8:
                    p = a[1:]+t*(b[1:]-a[1:])
                    if not any(np.linalg.norm(p-q)<1e-8 for q in points):
                        points.append(p)
            if len(points)==2:
                lines.append(LineString(points))
        return lines

    intersection_ids = set()
    for x in bulkhead_x:
        originals = [e for e in bulkheads if abs(coords(e.node_ids[0])[0]-x)<1e-7]
        region = unary_union([Polygon([coords(n)[1:] for n in e.node_ids]) for e in originals])
        constraints = [LineString([coords(e.ga)[1:], coords(e.gb)[1:]])
                       for e in model.beam_elements
                       if e.component_name.startswith('internal_fuselage_bulkhead')
                       and abs(coords(e.ga)[0]-x)<1e-7 and abs(coords(e.gb)[0]-x)<1e-7]
        intersecting = [e for e in model.internal_shell_elements if e.component_name in (
            name, 'internal_wing_root_carrythrough_web')]
        cross = cross_segments(intersecting, x)
        constraints += cross
        vertices, tris = _pslg_mesh(region, constraints)
        values = [node([x, *p]) for p in vertices]
        for p, value in zip(vertices, values):
            if any(line.distance(__import__('shapely').geometry.Point(p))<merge_tolerance for line in cross):
                intersection_ids.add(value.nid)
        replacements = []
        for tri in tris:
            value = shell([values[i] for i in tri], originals[0].pid, originals[0].component_name)
            if value is not None:
                replacements.append(value.eid)
        replace(originals, replacements)

    # Insert every shared intersection point on the box/carrythrough triangle edges.
    candidates = list(node_map)
    candidate_points = np.asarray([coords(n) for n in candidates])
    tree = cKDTree(candidate_points)
    for original in list(model.internal_shell_elements):
        elev_front = (original.component_name in (
            'internal_control_surface_spar_web', 'internal_control_surface_rib_panel')
            and all('elev' in model.internal_node_owner_components.get(n, []) for n in original.node_ids)
            and any(abs(coords(n)[0]-last_x)<1e-7 for n in original.node_ids))
        if original.component_name not in (name, 'internal_wing_root_carrythrough_web') and not elev_front:
            continue
        pts = np.asarray([coords(n) for n in original.node_ids])
        nearby = tree.query_ball_point(pts.mean(axis=0), np.linalg.norm(pts-pts.mean(axis=0),axis=1).max()+merge_tolerance)
        lines, inserted = [], False
        normal = np.cross(pts[1]-pts[0], pts[2]-pts[0])
        drop = int(np.argmax(np.abs(normal)))
        plane_axes = [i for i in range(3) if i != drop]
        for a,b in zip(pts, np.roll(pts,-1,axis=0)):
            points = [(0.,a),(1.,b)]
            d=b-a
            for i in nearby:
                p=candidate_points[i]
                t=np.dot(p-a,d)/np.dot(d,d)
                if 1e-8<t<1-1e-8 and np.linalg.norm(p-(a+t*d))<merge_tolerance:
                    projected = a+t*d
                    old_node = node_map[candidates[i]]
                    old_node.xyz = xyz(projected)
                    registry[tuple(round(v,8) for v in old_node.xyz)] = old_node
                    candidate_points[i] = projected
                    points.append((t,projected)); inserted=True
            lines.append(LineString([p[plane_axes] for _,p in sorted(points,key=lambda item:item[0])]))
        if not inserted:
            continue
        boundary_points = [p for line in lines for p in list(line.coords)[:-1]]
        vertices,tris=_pslg_mesh(Polygon(boundary_points),[])
        values=[]
        for p in vertices:
            local=pts[0].copy();local[plane_axes]=p
            local[drop]=pts[0,drop]-np.dot(normal[plane_axes],local[plane_axes]-pts[0,plane_axes])/normal[drop]
            values.append(node(local))
        replacements=[]
        for tri in tris:
            value = shell([values[i] for i in tri],original.pid,original.component_name)
            if value is not None:
                replacements.append(value.eid)
        replace([original],replacements)

    # Split pre-existing caps and bulkhead stiffeners where shared mesh nodes were inserted.
    new_ids=[n for n in node_map if n>=max(root_ids)]
    points=np.asarray([coords(n) for n in new_ids]);tree=cKDTree(points)
    from dataclasses import replace as replace_dataclass
    replacements=[];removed=set()
    for e in model.beam_elements:
        if not (e.component_name.startswith('internal_fuselage_bulkhead')
                or e.component_name=='internal_wing_root_carrythrough_cap'
                or e.component_name==name+'_stringer'
                or (e.component_name=='internal_control_surface_spar_cap'
                    and 'elev' in model.internal_node_owner_components.get(e.ga, [])
                    and abs(coords(e.ga)[0]-last_x)<1e-7 and abs(coords(e.gb)[0]-last_x)<1e-7)):
            continue
        a,b=coords(e.ga),coords(e.gb);d=b-a
        nearby=tree.query_ball_point((a+b)/2,np.linalg.norm(d)/2+merge_tolerance)
        sequence=[(0,e.ga),(1,e.gb)]
        for i in nearby:
            p=points[i];t=np.dot(p-a,d)/np.dot(d,d)
            if 1e-8<t<1-1e-8 and np.linalg.norm(p-(a+t*d))<merge_tolerance:
                sequence.append((float(t),new_ids[i]))
        ordered = sorted(set(sequence))
        sequence = [ordered[0]]
        for item in ordered[1:]:
            if np.linalg.norm(coords(item[1])-coords(sequence[-1][1])) <= merge_tolerance:
                if item[1] == e.gb:
                    sequence[-1] = item
            else:
                sequence.append(item)
        if len(sequence)==2:
            continue
        removed.add(e.eid)
        for (_,ga),(_,gb) in zip(sequence,sequence[1:]):
            value=replace_dataclass(e,eid=next_eid,ga=ga,gb=gb);next_eid+=1
            replacements.append(value)
            model.internal_element_owner_components[value.eid]=model.internal_element_owner_components.get(e.eid,['fuselage'])
        for owner,ids in model.fuselage_support_element_ids_by_component.items():
            if e.eid in ids:
                ids.remove(e.eid);ids.extend(v.eid for v in replacements if v.component_name==e.component_name and v.eid>=next_eid-len(sequence)+1)
    model.beam_elements[:]=[e for e in model.beam_elements if e.eid not in removed]+replacements
    for eid in removed:
        model.internal_element_owner_components.pop(eid,None)

    # Transfer box loads at each existing ring frame, not only at the bulkheads.
    # Translation-only local interpolation preserves the frame's actual flexibility.
    frame_nodes = {n for e in model.beam_elements if e.component_name in (
        'internal_fuselage_frame', 'internal_fuselage_secondary_frame') for n in (e.ga,e.gb)}
    box_nodes = {n for e in model.internal_shell_elements if e.component_name in (
        name, 'internal_wing_root_carrythrough_web') for n in e.node_ids}
    constrained = {c.refgrid for c in model.modal_rbe3_connections}
    next_rbe = max((c.eid for c in model.modal_rbe3_connections),
                   default=getattr(config,'internal_structure_rbe3_id_offset',14000001)-1)+1
    frame_connection_count = 0
    for x,frame in frame_sections:
        if len(frame)<4:
            continue
        frame_points = np.asarray([coords(n) for n in frame])
        for nid in sorted(box_nodes-constrained):
            if abs(coords(nid)[0]-x)>1e-5 or nid in frame_nodes:
                continue
            nearest = np.argsort(np.linalg.norm(frame_points-coords(nid),axis=1))[:4]
            independent = [frame[i] for i in nearest]
            model.modal_rbe3_connections.append(Rbe3Connection(
                next_rbe,nid,independent,name+'_frame_support',nid,False))
            next_rbe+=1;frame_connection_count+=1;constrained.add(nid)

    # The retained aft diaphragm supports the closing skin, not just its perimeter.
    # Use stiffener intersections as local attachments; do not rigidize the shell rotations.
    aft_skin = {n.structural_nid:n for n in mesh.nodes
                if component_names.get(n.zone_name.lower(), n.zone_name.lower()) in ('fuslage','fuselage')}
    aft_skin_support_count = 0
    if aft_skin:
        skin_end = max(n.xyz[axes[0]] for n in aft_skin.values())
        aft_skin = {nid:n for nid,n in aft_skin.items() if abs(n.xyz[axes[0]]-skin_end)<1e-5}
        skin_ids = sorted(aft_skin)
        tree = cKDTree([aft_skin[n].xyz for n in skin_ids])
        aft_stiffeners = {n for e in model.beam_elements
                         if e.component_name.startswith('internal_fuselage_bulkhead')
                         and abs(coords(e.ga)[0]-max(bulkhead_x))<1e-5
                         for n in (e.ga,e.gb)}
        for nid in sorted(aft_stiffeners-constrained):
            if len(skin_ids)<4:
                break
            independent = [skin_ids[i] for i in tree.query(node_map[nid].xyz,k=4)[1]]
            model.modal_rbe3_connections.append(Rbe3Connection(
                next_rbe,nid,independent,name+'_aft_skin_support',nid,False))
            next_rbe+=1;aft_skin_support_count+=1;constrained.add(nid)

    used = {n for e in model.internal_shell_elements for n in e.node_ids}
    used.update(n for e in model.beam_elements for n in (e.ga,e.gb))
    used.update(m.nid for m in model.concentrated_masses)
    for connection in model.modal_rbe3_connections:
        used.update([connection.refgrid, *connection.independent_nids])
    orphan = {n.nid for n in model.beam_nodes if n.component_name == name and n.nid not in used}
    model.beam_nodes[:] = [n for n in model.beam_nodes if n.nid not in orphan]
    for nid in orphan:
        model.internal_node_owner_components.pop(nid, None)

    model.longitudinal_box_intersection_ids=sorted(intersection_ids - orphan)
    model.internal_structure_station_rows.append({
        'structure_kind':'fuselage_longitudinal_box', 'x_front':first_x, 'x_rear':last_x,
        'root_front':x_front, 'root_rear':x_rear, 'pid':pid,
        'intersection_grid_count':len(intersection_ids), 'elev_front_shared_grids':len(elev_ids),
        'frame_support_connections':frame_connection_count,
        'aft_skin_support_connections':aft_skin_support_count,
    })
    model.longitudinal_box_surface=surface


def remove_aft_bulkhead(model, config):
    if config.fuselage_aft_bulkhead_enabled:
        return
    node_map={n.nid:n for n in model.beam_nodes}
    axis={'x':0,'y':1,'z':2}[config.aircraft_axis_map['longitudinal']]
    bulkheads=[e for e in model.internal_shell_elements if e.component_name=='internal_fuselage_bulkhead']
    if not bulkheads:
        return
    last=max(node_map[e.node_ids[0]].xyz[axis] for e in bulkheads)
    removed_shell={e.eid for e in bulkheads if abs(node_map[e.node_ids[0]].xyz[axis]-last)<1e-7}
    removed_beam={e.eid for e in model.beam_elements if e.component_name.startswith('internal_fuselage_bulkhead')
                  and abs(node_map[e.ga].xyz[axis]-last)<1e-7 and abs(node_map[e.gb].xyz[axis]-last)<1e-7}
    removed_nids = {n for e in model.internal_shell_elements if e.eid in removed_shell for n in e.node_ids}
    removed_nids.update(n for e in model.beam_elements if e.eid in removed_beam for n in (e.ga,e.gb))
    model.internal_shell_elements[:]=[e for e in model.internal_shell_elements if e.eid not in removed_shell]
    model.beam_elements[:]=[e for e in model.beam_elements if e.eid not in removed_beam]
    used={n for e in model.internal_shell_elements for n in e.node_ids}|{n for e in model.beam_elements for n in (e.ga,e.gb)}
    used.update(m.nid for m in model.concentrated_masses)
    orphan = removed_nids - used
    model.beam_nodes[:]=[n for n in model.beam_nodes if n.nid not in orphan]
    for connections in (model.rbe3_connections,model.modal_rbe3_connections):
        connections[:]=[c for c in connections if c.refgrid not in orphan]
    for ids in model.fuselage_support_element_ids_by_component.values():
        ids[:]=[i for i in ids if i not in removed_shell|removed_beam]
    for eid in removed_shell|removed_beam:
        model.internal_element_owner_components.pop(eid,None)
    for nid in orphan:
        model.internal_node_owner_components.pop(nid,None)
