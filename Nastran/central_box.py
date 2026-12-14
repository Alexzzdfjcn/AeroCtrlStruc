"""Conforming refinement of the horizontal-tail central closed box."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import ceil

import numpy as np
from scipy.spatial import cKDTree

from mesh.mesh_data import BeamElement, BeamNode, InternalShellElement, Rbe3Connection
from Nastran.fuselage_box import _pslg_mesh


def _node_patch_segments(vertices, segments):
    """Split crossing/overlapping constraints before passing a planar patch to Triangle."""
    import shapely
    from shapely.geometry import LineString

    network = shapely.union_all([LineString([vertices[a], vertices[b]]) for a, b in segments],
                               grid_size=1e-8)
    points = list(vertices)
    registry = {tuple(np.round(point, 8)): i for i, point in enumerate(points)}
    edges = set()
    for line in shapely.get_parts(network):
        coords = list(line.coords)
        for a, b in zip(coords, coords[1:]):
            ids = []
            for point in (a, b):
                key = tuple(np.round(point, 8))
                if key not in registry:
                    registry[key] = len(points)
                    points.append(point)
                ids.append(registry[key])
            if ids[0] != ids[1]:
                edges.add(tuple(sorted(ids)))
    return np.asarray(points), np.asarray(sorted(edges))


def clean_central_junctions(model, *, refine=True, config=None):
    """Merge numerical junction duplicates without changing external geometry."""
    selected = {n for e in model.internal_shell_elements if e.component_name in {
        'internal_wing_root_carrythrough_web','internal_horizontal_tail_root_carrythrough_web',
        'internal_fuselage_longitudinal_box'} for n in e.node_ids}
    nodes={n.nid:n for n in model.beam_nodes}
    ids=list(nodes);points=np.asarray([nodes[n].xyz for n in ids])
    parent={n:n for n in ids}
    references={c.refgrid for c in model.modal_rbe3_connections}
    def root(n):
        while parent[n]!=n:
            parent[n]=parent[parent[n]];n=parent[n]
        return n
    tolerance = 2e-4 if refine else 1e-6
    for a,b in sorted(cKDTree(points).query_pairs(tolerance)):
        a,b=ids[a],ids[b]
        if a not in selected and b not in selected:continue
        ra,rb=root(a),root(b)
        if ra==rb:continue
        keep,drop=sorted((ra,rb),key=lambda n:(n not in references,n))
        parent[drop]=keep
    aliases={n:root(n) for n in ids}
    removed=set();seen=set()
    for element in list(model.internal_shell_elements):
        element.node_ids=[aliases[n] for n in element.node_ids]
        signature=tuple(sorted(element.node_ids))
        p=np.asarray([nodes[n].xyz for n in element.node_ids])
        if len(set(signature))<3 or np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))<1e-10 or signature in seen:
            model.internal_shell_elements.remove(element);removed.add(element.eid)
        else:seen.add(signature)
    for beam in list(model.beam_elements):
        beam.ga,beam.gb=aliases[beam.ga],aliases[beam.gb]
        if beam.ga==beam.gb:
            model.beam_elements.remove(beam);removed.add(beam.eid)
    for mass in model.concentrated_masses:
        mass.nid=aliases.get(mass.nid,mass.nid)
    for connections in (model.modal_rbe3_connections,model.rbe3_connections):
        unique={}
        for connection in connections:
            connection.refgrid=aliases.get(connection.refgrid,connection.refgrid)
            connection.independent_nids=sorted({aliases.get(n,n) for n in connection.independent_nids})
            if connection.refgrid in connection.independent_nids:continue
            unique.setdefault(connection.refgrid,connection)
        connections[:]=list(unique.values())
    for row in model.internal_structure_station_rows:
        for key,value in list(row.items()):
            if key.endswith('_grid') and value not in ('',None):row[key]=aliases.get(int(value),int(value))
    for owner,rows in model.fuselage_frame_nodes_by_component.items():
        model.fuselage_frame_nodes_by_component[owner]=[[aliases.get(n,n) for n in row] for row in rows]
    for owner,elements in model.fuselage_support_element_ids_by_component.items():
        model.fuselage_support_element_ids_by_component[owner]=[e for e in elements if e not in removed]
    model.wing_box_flange_nodes = {aliases.get(n, n): value for n, value in model.wing_box_flange_nodes.items()}
    model.longitudinal_box_intersection_ids=sorted({aliases[n] for n in model.longitudinal_box_intersection_ids})
    owners=defaultdict(set)
    for nid,values in model.internal_node_owner_components.items():owners[aliases.get(nid,nid)].update(values)
    model.internal_node_owner_components={nid:sorted(values) for nid,values in owners.items()}
    model.beam_nodes[:]=[n for n in model.beam_nodes if aliases[n.nid]==n.nid]
    for eid in removed:model.internal_element_owner_components.pop(eid,None)
    if refine:
        improve_central_panel_quality(model)
        surface = getattr(model, 'longitudinal_box_surface', None)
        if surface is not None:
            fit_tail_carrythrough_facets(model, surface, config)
        clean_central_junctions(model, refine=False, config=config)
    model.internal_structure_station_rows.append({'structure_kind':'central_junction_cleanup',
        'merged_nodes':sum(n!=v for n,v in aliases.items()),'removed_zero_area_or_duplicate_elements':len(removed),
        'merge_tolerance_m':tolerance})


def improve_central_panel_quality(model):
    """Refine planar patches with Triangle and propagate boundary/beam subdivisions."""
    import triangle
    import logging
    from shapely.geometry import Polygon, Point
    from shapely.ops import unary_union

    roles = {'internal_wing_root_carrythrough_web',
             'internal_horizontal_tail_root_carrythrough_web',
             'internal_fuselage_longitudinal_box'}
    nodes = {n.nid: n for n in model.beam_nodes}
    positions = {nid: np.asarray(n.xyz) for nid, n in nodes.items()}
    registry = {tuple(np.round(p, 6)): nid for nid, p in positions.items()}
    next_nid = max(nodes) + 1
    next_eid = max(e.eid for e in model.internal_shell_elements + model.beam_elements) + 1
    pending_panels = []
    pending_replacements = {}

    def quality(e):
        p = np.asarray([positions[n] for n in e.node_ids])
        area2 = np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0]))
        return np.max(np.sum((np.roll(p, -1, axis=0)-p)**2, axis=1)) / max(area2, 1e-20)

    def geometry(e):
        p = np.asarray([positions[n] for n in e.node_ids])
        normal = np.cross(p[1]-p[0], p[2]-p[0])
        normal /= np.linalg.norm(normal)
        return p[0], normal

    def point_node(point, owners):
        nonlocal next_nid
        key = tuple(np.round(point, 6))
        if key not in registry:
            node = BeamNode(next_nid, tuple(point), 'internal_central_panel_refinement', 0)
            nodes[next_nid] = node
            positions[next_nid] = point
            model.beam_nodes.append(node)
            model.internal_node_owner_components[next_nid] = sorted(owners)
            registry[key] = next_nid
            next_nid += 1
        return registry[key]

    def replace_panels(originals, triangles):
        nonlocal next_eid
        replacements = []
        for ids, source in triangles:
            if len(set(ids)) != 3:
                continue
            p = np.asarray([positions[n] for n in ids])
            if np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0])) < 1e-10:
                continue
            value = replace(source, eid=next_eid, node_ids=ids)
            replacements.append(value)
            model.internal_element_owner_components[next_eid] = model.internal_element_owner_components.get(source.eid, [])
            next_eid += 1
        pending_panels.extend(replacements)
        for original in originals:
            pending_replacements[original.eid] = [e.eid for e in replacements]
        for eid in (e.eid for e in originals):
            model.internal_element_owner_components.pop(eid, None)

    def flush_panels():
        model.internal_shell_elements[:] = [e for e in model.internal_shell_elements
            if e.eid not in pending_replacements] + pending_panels
        for owner, ids in model.fuselage_support_element_ids_by_component.items():
            model.fuselage_support_element_ids_by_component[owner] = sorted({
                new_id for eid in ids for new_id in pending_replacements.get(eid, [eid])})
        pending_panels.clear()
        pending_replacements.clear()

    for iteration in range(1):
        selected = [e for e in model.internal_shell_elements if e.component_name in roles]
        logging.getLogger(__name__).info('Central mesh pass %s: %s panels, %s poor triangles',
            iteration, len(selected), sum(quality(e) > 5.00001 for e in selected))
        if not any(quality(e) > 5.00001 for e in selected):
            return
        edges = defaultdict(list)
        for e in selected:
            for edge in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]):
                edges[tuple(sorted(edge))].append(e)
        adjacency = defaultdict(set)
        for pair in edges.values():
            if len(pair) != 2:
                continue
            a, b = pair
            if a.pid != b.pid or a.component_name != b.component_name:
                continue
            origin, normal = geometry(a)
            other = np.asarray([positions[n] for n in b.node_ids])
            if np.max(np.abs((other-origin) @ normal)) < 1e-5:
                adjacency[a.eid].add(b.eid)
                adjacency[b.eid].add(a.eid)
        by_id = {e.eid: e for e in selected}
        remaining = set(by_id)
        before = set(nodes)
        beam_edges = {tuple(sorted((e.ga, e.gb))) for e in model.beam_elements}
        while remaining:
            seed = min(remaining)
            origin, normal = geometry(by_id[seed])
            group, stack = set(), [seed]
            while stack:
                eid = stack.pop()
                if eid not in remaining:
                    continue
                p = np.asarray([positions[n] for n in by_id[eid].node_ids])
                if np.max(np.abs((p-origin) @ normal)) >= 1e-5:
                    continue
                remaining.remove(eid)
                group.add(eid)
                stack.extend(adjacency[eid] & remaining)
            originals = [by_id[eid] for eid in sorted(group)]
            if not any(quality(e) > 5.00001 for e in originals):
                continue
            basis_x = positions[originals[0].node_ids[1]]-origin
            basis_x /= np.linalg.norm(basis_x)
            basis = np.column_stack((basis_x, np.cross(normal, basis_x)))
            ids = sorted({nid for e in originals for nid in e.node_ids})
            indices = {nid: i for i, nid in enumerate(ids)}
            projected = (np.asarray([positions[n] for n in ids])-origin) @ basis
            counts = defaultdict(int)
            for e in originals:
                for edge in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]):
                    counts[tuple(sorted(edge))] += 1
            segments = [[indices[a], indices[b]] for (a, b), count in counts.items()
                        if (a, b) in beam_edges]
            triangles = np.asarray([[indices[n] for n in e.node_ids] for e in originals])
            for tri in triangles:
                a, b, c = projected[tri]
                if np.linalg.det(np.column_stack((b-a, c-a))) < 0:
                    tri[1], tri[2] = tri[2], tri[1]
            logging.getLogger(__name__).debug('Refining patch %s: %s triangles, %s vertices',
                seed, len(originals), len(ids))
            region = unary_union([Polygon(projected[tri]) for tri in triangles])
            polygons = list(region.geoms) if region.geom_type == 'MultiPolygon' else [region]
            vertex_list = list(projected)
            vertex_index = {tuple(np.round(p, 8)): i for i, p in enumerate(projected)}
            holes = []
            for polygon in polygons:
                for ring in (polygon.exterior, *polygon.interiors):
                    sequence = []
                    for p in list(ring.coords)[:-1]:
                        key = tuple(np.round(p, 8))
                        if key not in vertex_index:
                            vertex_index[key] = len(vertex_list)
                            vertex_list.append(p)
                        sequence.append(vertex_index[key])
                    segments.extend(zip(sequence, sequence[1:]+sequence[:1]))
                holes.extend(tuple(Polygon(ring).representative_point().coords)[0]
                             for ring in polygon.interiors)
            vertices, segments = _node_patch_segments(vertex_list, segments)
            data = {'vertices': vertices, 'segments': segments}
            if holes:
                data['holes'] = np.asarray(holes)
            refined = triangle.triangulate(data, 'pq30S20000Q')
            if len(refined['vertices']) >= len(ids)+20000:
                logging.getLogger(__name__).warning('Preserving constrained patch %s: quality refinement limit reached', seed)
                continue
            owners = {owner for nid in ids for owner in model.internal_node_owner_components.get(nid, [])}
            output_ids = ids + [point_node(origin+basis @ p, owners) for p in refined['vertices'][len(ids):]]
            replace_panels(originals, [([output_ids[i] for i in tri], originals[0])
                for tri in refined['triangles'] if region.covers(Point(refined['vertices'][tri].mean(axis=0)))])
        flush_panels()
        added = sorted(set(nodes)-before)
        if not added:
            break
        points = np.asarray([positions[n] for n in added])
        tree = cKDTree(points)

        def edge_nodes(a, b):
            p, q = positions[a], positions[b]
            d = q-p
            result = [(0., a), (1., b)]
            for i in tree.query_ball_point((p+q)/2, np.linalg.norm(d)/2+1e-7):
                t = np.dot(points[i]-p, d)/np.dot(d, d)
                if (1e-7 < t < 1-1e-7 and min(np.linalg.norm(points[i]-p),
                        np.linalg.norm(points[i]-q)) > 1e-6
                        and np.linalg.norm(points[i]-(p+t*d)) < 1e-7):
                    result.append((float(t), added[i]))
            return sorted(result)

        # Adjacent ribs/webs must accept new edge points, not merely overlap coordinates.
        for e in list(model.internal_shell_elements):
            boundary = []
            inserted = False
            for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1]):
                sequence = edge_nodes(a, b)
                inserted |= len(sequence) > 2
                boundary.extend(n for _, n in sequence[:-1])
            if not inserted:
                continue
            unique = []
            for nid in boundary:
                if not unique or np.linalg.norm(positions[nid]-positions[unique[-1]]) > 1e-6:
                    unique.append(nid)
            if np.linalg.norm(positions[unique[0]]-positions[unique[-1]]) <= 1e-6:
                unique.pop()
            boundary = unique
            origin, normal = geometry(e)
            axis = positions[e.node_ids[1]]-origin
            axis /= np.linalg.norm(axis)
            basis = np.column_stack((axis, np.cross(normal, axis)))
            projected = (np.asarray([positions[n] for n in boundary])-origin) @ basis
            refined = triangle.triangulate({'vertices': projected, 'segments': np.asarray([
                [i, (i+1) % len(boundary)] for i in range(len(boundary))])}, 'pYQ')
            replace_panels([e], [([boundary[i] for i in tri], e) for tri in refined['triangles']])
        flush_panels()
        beams = []
        for e in model.beam_elements:
            sequence = edge_nodes(e.ga, e.gb)
            if len(sequence) == 2:
                beams.append(e)
                continue
            owner = model.internal_element_owner_components.pop(e.eid, [])
            replacements = []
            for (_, a), (_, b) in zip(sequence, sequence[1:]):
                if np.linalg.norm(positions[a]-positions[b]) < 1e-8:
                    continue
                beams.append(replace(e, eid=next_eid, ga=a, gb=b))
                model.internal_element_owner_components[next_eid] = owner
                replacements.append(next_eid)
                next_eid += 1
            for key, ids in model.fuselage_support_element_ids_by_component.items():
                model.fuselage_support_element_ids_by_component[key] = [
                    value for eid in ids for value in (replacements if eid == e.eid else [eid])]
        model.beam_elements[:] = beams
    poor = [e for e in model.internal_shell_elements if e.component_name in roles and quality(e) > 5.00001]
    if poor:
        logging.getLogger(__name__).warning('Central mesh retains %s constrained-junction aspect warnings', len(poor))
    model.internal_structure_station_rows.append({'structure_kind': 'central_panel_quality',
        'aspect_warning_count': len(poor), 'status': 'WARN' if poor else 'PASS'})


def refine_tail_carrythrough(model, config, mesh=None):
    if not config.fuselage_longitudinal_box_enabled:
        return
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union

    role = 'internal_horizontal_tail_root_carrythrough_web'
    originals = [e for e in model.internal_shell_elements if e.component_name == role]
    if not originals:
        return
    nodes = {n.nid: n for n in model.beam_nodes}
    registry = {tuple(round(v, 5) for v in n.xyz): n for n in model.beam_nodes}
    next_nid = max(nodes) + 1
    next_eid = max(e.eid for e in model.beam_elements + model.internal_shell_elements) + 1
    edge = config.fuselage_longitudinal_box_target_edge
    spacing = config.fuselage_longitudinal_box_stringer_spacing
    vertical = {'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map['vertical']]
    lateral = {'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map['lateral']]
    longitudinal = {'x': 0, 'y': 1, 'z': 2}[config.aircraft_axis_map['longitudinal']]
    frames = defaultdict(set)
    for beam in model.beam_elements:
        if beam.component_name in {'internal_fuselage_frame', 'internal_fuselage_secondary_frame'}:
            for nid in (beam.ga, beam.gb):
                value = nodes[nid]
                frames[(value.component_name, value.station_index)].add(nid)
    frame_sections = [(float(np.median([nodes[n].xyz[longitudinal] for n in ids])), sorted(ids))
                      for ids in frames.values()]
    source = next(p for p in model.beam_properties if p.component_name == 'internal_fuselage_secondary_longeron')
    stringer_role = 'internal_horizontal_tail_root_carrythrough_stringer'
    stringer = replace(source, pid=max(p.pid for p in model.beam_properties + model.internal_shell_properties)+1,
                       component_name=stringer_role)
    model.beam_properties.append(stringer)

    def node(point):
        nonlocal next_nid
        key = tuple(round(float(v), 5) for v in point)
        if key not in registry:
            value = BeamNode(next_nid, tuple(float(v) for v in point), role+'_grid', 0)
            next_nid += 1
            nodes[value.nid] = value
            registry[key] = value
            model.beam_nodes.append(value)
            model.internal_node_owner_components[value.nid] = ['fuselage']
        return registry[key]

    def panel(ids, pid, name):
        nonlocal next_eid
        if len(set(ids)) != 3:
            return
        xyz = np.asarray([nodes[n].xyz for n in ids])
        if np.linalg.norm(np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])) < 1e-10:
            # Collinear boundary-only triangulator cells carry no physical area.
            return
        model.internal_shell_elements.append(InternalShellElement(next_eid, pid, ids, name))
        model.internal_element_owner_components[next_eid] = ['fuselage'] if name == role else sorted({
            owner for n in ids for owner in model.internal_node_owner_components.get(n, [])})
        next_eid += 1

    root_rows = [r for r in model.internal_structure_station_rows
                 if r.get('structure_kind') == 'horizontal_tail_root_carrythrough']
    if root_rows:
        ordered = sorted(root_rows, key=lambda row: nodes[int(row['front_lower_grid'])].xyz[lateral])
        left, right = ordered[0], ordered[-1]
        corners = {side+'_'+key: np.asarray(nodes[int(row[key+'_grid'])].xyz)
                   for side,row in [('left',left),('right',right)]
                   for key in ('front_lower','front_upper','rear_lower','rear_upper')}
    else:
        ids = {n for e in originals for n in e.node_ids}
        points = np.asarray([nodes[n].xyz for n in ids])
        corners = {}
        for side,y in [('left',points[:,lateral].min()),('right',points[:,lateral].max())]:
            for end,x in [('front',points[:,longitudinal].min()),('rear',points[:,longitudinal].max())]:
                for height,z in [('lower',points[:,vertical].min()),('upper',points[:,vertical].max())]:
                    point=np.empty(3);point[longitudinal]=x;point[lateral]=y;point[vertical]=z
                    corners[side+'_'+end+'_'+height]=point
    surface = None
    raw_cap_positions = {e.eid: (np.asarray(nodes[e.ga].xyz), np.asarray(nodes[e.gb].xyz))
                         for e in model.beam_elements
                         if e.component_name == 'internal_horizontal_tail_root_carrythrough_cap'}
    if mesh is not None:
        from Nastran.fuselage_box import SurfaceSections
        surface = SurfaceSections(mesh, config)
    def inside(point):
        if surface is None:
            return np.asarray(point)
        point = np.asarray(point).copy()
        x, y = point[longitudinal], point[lateral]
        values = []
        for a, b in surface.segments(x):
            if abs(b[0]-a[0]) > 1e-12:
                t = (y-a[0])/(b[0]-a[0])
                if -1e-8 <= t <= 1+1e-8:
                    values.append(float(a[1]+t*(b[1]-a[1])))
        values = sorted({round(z, 8) for z in values})
        intervals = list(zip(values[::2], values[1::2]))
        if not intervals:
            raise ValueError(f'Tail carrythrough has no body section at x={x}, y={y}.')
        x0 = corners['left_front_lower'][longitudinal]
        x1 = corners['left_rear_lower'][longitudinal]
        t = np.clip((x-x0)/(x1-x0), 0, 1)
        low = (1-t)*corners['left_front_lower'][vertical]+t*corners['left_rear_lower'][vertical]
        high = (1-t)*corners['left_front_upper'][vertical]+t*corners['left_rear_upper'][vertical]
        middle = (low+high)/2
        bottom, top = min(intervals, key=lambda interval:
            max(interval[0]-middle, middle-interval[1], 0.))
        clearance = max(config.internal_structure_min_clearance, .006)
        height = min(high-low, top-bottom-2*clearance)
        if height <= .008:
            raise ValueError(f'Tail carrythrough has insufficient clearance at x={x}, y={y}.')
        center = np.clip(middle, bottom+clearance+height/2, top-clearance-height/2)
        fraction = (point[vertical]-low)/(high-low)
        point[vertical] = np.clip(center-height/2+fraction*height,
                                  bottom+clearance, top-clearance)
        return point
    if surface is not None:
        # Apply one section mapping to all shared grid points, not individual repairs.
        affected_ids = {n for e in originals for n in e.node_ids}
        root_y = [corners['left_front_lower'][lateral], corners['right_front_lower'][lateral]]
        for e in model.internal_shell_elements:
            if e.component_name == 'internal_horizontal_tail_rib_panel' and all(
                min(abs(nodes[n].xyz[lateral]-y) for y in root_y) < 1e-6 for n in e.node_ids):
                affected_ids.update(e.node_ids)
        for nid in affected_ids:
            nodes[nid].xyz = tuple(inside(nodes[nid].xyz))
        registry = {tuple(round(v, 5) for v in n.xyz): n for n in model.beam_nodes}
    old_ids = {e.eid for e in originals}
    model.internal_shell_elements[:] = [e for e in model.internal_shell_elements if e.eid not in old_ids]
    for eid in old_ids:
        model.internal_element_owner_components.pop(eid, None)

    faces = [(end,[f'left_{end}_lower',f'right_{end}_lower',f'right_{end}_upper',f'left_{end}_upper'])
             for end in ('front','rear')]
    faces += [(height,[f'left_front_{height}',f'left_rear_{height}',f'right_rear_{height}',f'right_front_{height}'])
              for height in ('lower','upper')]
    for face_name, names in faces:
        quad=np.asarray([corners[n] for n in names])
        size=np.round([np.linalg.norm(quad[1]-quad[0]),np.linalg.norm(quad[3]-quad[0])],5)
        local_edge=min(edge,2*size.min())
        polygon=Polygon([(0,0),(size[0],0),tuple(size),(0,size[1])])
        def mapped(p):
            u,v=np.asarray(p)/size
            return inside((1-u)*(1-v)*quad[0]+u*(1-v)*quad[1]+u*v*quad[2]+(1-u)*v*quad[3])
        boundary=np.asarray([(0,0),(size[0],0),size,(0,size[1])])
        lines=[]
        for k in range(4):
            a,b=quad[k],quad[(k+1)%4];pa,pb=boundary[k],boundary[(k+1)%4]
            count=max(1,int(ceil(np.linalg.norm(b-a)/local_edge)))
            fractions=set(np.linspace(0,1,count+1))
            if surface is not None and abs(b[longitudinal]-a[longitudinal]) < 1e-6 and abs(b[lateral]-a[lateral]) > 1e-6:
                for y in surface.segments(a[longitudinal])[:, :, 0].ravel():
                    t = (y-a[lateral])/(b[lateral]-a[lateral])
                    if 0 < t < 1:
                        fractions.add(float(t))
            for value in nodes.values():
                point=np.asarray(value.xyz);t=np.dot(point-a,b-a)/np.dot(b-a,b-a)
                if 0<t<1 and np.linalg.norm(point-(a+t*(b-a)))<1e-7:
                    fractions.add(float(t))
            ordered=[]
            for t in sorted(fractions):
                p=pa+t*(pb-pa)
                if not ordered or np.linalg.norm(p-ordered[-1])>2e-5:ordered.append(p)
            lines.append(LineString(ordered))
        rails=[]
        if face_name in ('lower','upper'):
            tie_values=[]
            for beam in model.beam_elements:
                if beam.component_name != 'internal_horizontal_tail_root_carrythrough_frame_tie':continue
                point=np.asarray(nodes[beam.ga].xyz)
                v=np.dot(point-quad[0],quad[3]-quad[0])/np.dot(quad[3]-quad[0],quad[3]-quad[0])
                if 1e-6<v<1-1e-6:
                    value=float(v*size[1])
                    if not any(abs(value-existing)<2e-5 for existing in tie_values):
                        tie_values.append(value)
                        lines.append(LineString([(0,value),(size[0],value)]))
            for x,_ in frame_sections:
                u=(x-quad[0,longitudinal])/(quad[1,longitudinal]-quad[0,longitudinal])
                if 1e-6<u<1-1e-6:lines.append(LineString([(u*size[0],0),(u*size[0],size[1])]))
            for v in np.linspace(0,1,max(1,int(ceil(size[1]/spacing)))+1):
                value=float(round(v*size[1],5))
                near=[existing for existing in tie_values if abs(value-existing)<2e-5]
                if near:
                    value=near[0]
                else:
                    lines.append(LineString([(0,value),(size[0],value)]))
                rails.append(value)
        vertices,triangles=_pslg_mesh(polygon,lines,area=local_edge*local_edge/2,max_vertices=10000)
        ids=[node(mapped(p)).nid for p in vertices]
        for tri in triangles:panel([ids[i] for i in tri],originals[0].pid,role)
        for value in rails:
            ordered = sorted((np.asarray(nodes[n].xyz)[longitudinal], n) for i,n in enumerate(ids)
                             if abs(vertices[i,1]-value) < 2e-5)
            for (_,a),(_,b) in zip(ordered, ordered[1:]):
                if a == b or np.linalg.norm(np.asarray(nodes[a].xyz)-nodes[b].xyz) < 2e-5:
                    continue
                model.beam_elements.append(BeamElement(next_eid, stringer.pid, a, b,
                    tuple(np.eye(3)[vertical]), stringer_role))
                model.internal_element_owner_components[next_eid] = ['fuselage']
                next_eid += 1

    # Propagate boundary subdivisions into adjacent ribs, then split the original caps.
    candidate_ids = list(nodes)
    points = np.asarray([nodes[n].xyz for n in candidate_ids]); tree = cKDTree(points)
    affected = {role, 'internal_horizontal_tail_rib_panel'}
    for original in list(model.internal_shell_elements):
        if original.component_name not in affected:
            continue
        xyz = np.asarray([nodes[n].xyz for n in original.node_ids])
        nearby = tree.query_ball_point(xyz.mean(axis=0), np.linalg.norm(xyz-xyz.mean(axis=0),axis=1).max()+2e-5)
        normal = np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]); drop = int(np.argmax(abs(normal)))
        plane_axes = [i for i in range(3) if i != drop]
        boundary, inserted = [], False
        for a,b in zip(xyz,np.roll(xyz,-1,axis=0)):
            edge_points = [(0.,a)]
            for i in nearby:
                p=points[i]; t=np.dot(p-a,b-a)/np.dot(b-a,b-a)
                if 1e-7<t<1-1e-7 and np.linalg.norm(p-(a+t*(b-a))) < 1e-7:
                    edge_points.append((float(t),p)); inserted=True
            boundary.extend(p[plane_axes] for _,p in sorted(edge_points,key=lambda item:item[0]))
        if not inserted:
            continue
        vertices, triangles = _pslg_mesh(Polygon(boundary), [])
        ids=[]
        for p in vertices:
            point=xyz[0].copy();point[plane_axes]=p
            point[drop]=xyz[0,drop]-np.dot(normal[plane_axes],point[plane_axes]-xyz[0,plane_axes])/normal[drop]
            ids.append(node(point).nid)
        model.internal_shell_elements.remove(original)
        model.internal_element_owner_components.pop(original.eid,None)
        for tri in triangles:
            panel([ids[i] for i in tri],original.pid,original.component_name)
    for original in list(model.beam_elements):
        if 'horizontal_tail_root_carrythrough' not in original.component_name:
            continue
        a,b=np.asarray(nodes[original.ga].xyz),np.asarray(nodes[original.gb].xyz); d=b-a
        sequence=[(0.,original.ga),(1.,original.gb)]
        nearby=tree.query_ball_point((a+b)/2,np.linalg.norm(d)/2+2e-5)
        for i in nearby:
            p=points[i];t=np.dot(p-a,d)/np.dot(d,d)
            if 1e-7<t<1-1e-7 and np.linalg.norm(p-(a+t*d))<1e-7:
                sequence.append((float(t),candidate_ids[i]))
        if original.component_name == 'internal_horizontal_tail_root_carrythrough_cap' and abs(d[lateral]) > 1e-6:
            for nid, value in nodes.items():
                p = np.asarray(value.xyz)
                t = (p[lateral]-a[lateral])/d[lateral]
                if not 1e-7 < t < 1-1e-7 or abs(p[longitudinal]-a[longitudinal]) > 1e-6:
                    continue
                raw_a, raw_b = raw_cap_positions[original.eid]
                raw = raw_a+t*(raw_b-raw_a)
                if np.linalg.norm(p-inside(raw)) < 2e-5:
                    sequence.append((float(t), nid))
        sequence=sorted(set(sequence))
        if len(sequence)==2:
            continue
        model.beam_elements.remove(original)
        model.internal_element_owner_components.pop(original.eid,None)
        for (_,ga),(_,gb) in zip(sequence,sequence[1:]):
            if np.linalg.norm(np.asarray(nodes[ga].xyz)-nodes[gb].xyz)<2e-5:
                continue
            model.beam_elements.append(replace(original,eid=next_eid,ga=ga,gb=gb))
            model.internal_element_owner_components[next_eid]=['fuselage'];next_eid+=1

    constrained = {c.refgrid for c in model.modal_rbe3_connections}
    next_rbe = max((c.eid for c in model.modal_rbe3_connections), default=14000000)+1
    box_nodes = {n for e in model.internal_shell_elements if e.component_name==role for n in e.node_ids}
    for x, frame in frame_sections:
        if len(frame)<4:
            continue
        for nid in sorted(box_nodes-constrained):
            point=np.asarray(nodes[nid].xyz)
            if abs(point[longitudinal]-x)>1e-5:
                continue
            nearest=sorted(frame,key=lambda n:np.linalg.norm(np.asarray(nodes[n].xyz)-point))[:4]
            model.modal_rbe3_connections.append(Rbe3Connection(next_rbe,nid,nearest,
                'internal_horizontal_tail_root_carrythrough_frame_support',nid,False))
            constrained.add(nid);next_rbe+=1
    if surface is not None:
        fit_tail_carrythrough_facets(model, surface, config)


def fit_tail_carrythrough_facets(model, surface, config):
    """Fit shared internal vertices when a facet bridges a concave surface recess."""
    nodes = {node.nid: np.asarray(node.xyz) for node in model.beam_nodes}
    for element in model.internal_shell_elements:
        if element.component_name != 'internal_horizontal_tail_root_carrythrough_web':
            continue
        points = np.asarray([nodes[nid] for nid in element.node_ids])
        samples = list(points)+[(a+b)/2 for a, b in zip(points, np.roll(points, -1, axis=0))]
        samples.append(points.mean(axis=0))
        if any(surface.margin(point) < -.0005 for point in samples):
            clearance = max(getattr(config, 'internal_structure_min_clearance', .005), .006)
            metrics = _fit_tail_carrythrough_vertices(model, surface, clearance)
            model.internal_structure_station_rows.append(
                dict(structure_kind='tail_carrythrough_vertex_fit', **metrics))
            return


def _fit_tail_carrythrough_vertices(model, surface, clearance):
    """Minimize vertical GRID changes with true-section constraints at facet samples."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack

    role = 'internal_horizontal_tail_root_carrythrough_web'
    facets = [element for element in model.internal_shell_elements if element.component_name == role]
    nodes = {node.nid: node for node in model.beam_nodes}
    ids = sorted({nid for element in facets for nid in element.node_ids})
    index = {nid: column for column, nid in enumerate(ids)}
    longitudinal, lateral, vertical = surface.axes
    samples = [((nid,), (1.,)) for nid in ids]
    edges = {tuple(sorted(edge)) for element in facets
             for edge in zip(element.node_ids, element.node_ids[1:]+element.node_ids[:1])}
    samples.extend((edge, (.5, .5)) for edge in sorted(edges))
    samples.extend((element.node_ids, (1/3, 1/3, 1/3)) for element in facets)
    rows, columns, coefficients, lower, upper = [], [], [], [], []
    for row, (vertices, weights) in enumerate(samples):
        point = sum(weight*np.asarray(nodes[nid].xyz) for nid, weight in zip(vertices, weights))
        heights = []
        for a, b in surface.segments(point[longitudinal]):
            if abs(b[0]-a[0]) < 1e-12:
                continue
            fraction = (point[lateral]-a[0])/(b[0]-a[0])
            if -1e-8 <= fraction <= 1+1e-8:
                heights.append(float(a[1]+fraction*(b[1]-a[1])))
        heights = sorted({round(value, 8) for value in heights})
        intervals = list(zip(heights[::2], heights[1::2]))
        if not intervals:
            raise ValueError(f'Tail facet has no containing surface interval at {point.tolist()}.')
        bottom, top = min(intervals, key=lambda interval:
            max(interval[0]-point[vertical], point[vertical]-interval[1], 0.))
        inset = min(clearance, .1*(top-bottom))
        lower.append(bottom+inset)
        upper.append(top-inset)
        for nid, weight in zip(vertices, weights):
            rows.append(row)
            columns.append(index[nid])
            coefficients.append(weight)
    matrix = coo_matrix((coefficients, (rows, columns)), shape=(len(samples), len(ids))).tocsr()
    zero = csr_matrix(matrix.shape)
    identity = eye(len(ids), format='csr')
    original = np.asarray([nodes[nid].xyz for nid in ids])
    heights = original[:, vertical]
    # Auxiliary nonnegative displacements express the L1 change from this mesh.
    constraints = vstack([hstack([matrix, zero]), hstack([-matrix, zero]),
                          hstack([identity, -identity]), hstack([-identity, -identity])], format='csr')
    limits = np.r_[upper, -np.asarray(lower), heights, -heights]
    result = linprog(np.r_[np.zeros(len(ids)), np.ones(len(ids))], A_ub=constraints, b_ub=limits,
                     bounds=[(None, None)]*len(ids)+[(0., None)]*len(ids), method='highs')
    if not result.success:
        raise ValueError(f'Tail facet section fit failed: {result.message}')
    fitted = original.copy()
    fitted[:, vertical] = result.x[:len(ids)]
    minimum_margin = min(surface.margin(sum(weight*fitted[index[nid]]
                         for nid, weight in zip(vertices, weights))) for vertices, weights in samples)
    points = fitted[[[index[nid] for nid in element.node_ids] for element in facets]]
    areas = np.linalg.norm(np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]), axis=1)/2
    if minimum_margin < -.0005 or np.any(areas <= 1e-10):
        raise ValueError('Tail facet fit failed the surface or nondegenerate-area check.')
    for nid, point in zip(ids, fitted):
        nodes[nid].xyz = tuple(point)
    changes = np.abs(fitted[:, vertical]-heights)
    return dict(status='PASS', adjusted_nodes=int(np.count_nonzero(changes > 1e-8)),
                maximum_vertical_change_m=float(changes.max()), minimum_margin_m=float(minimum_margin))


def conform_tail_stiffeners(model):
    """Embed final fitted tail-shell junctions in their existing stiffener lines."""
    role = 'internal_horizontal_tail_root_carrythrough_stringer'
    web = 'internal_horizontal_tail_root_carrythrough_web'
    beams = [e for e in model.beam_elements if e.component_name == role]
    result = dict(embedded_shell_grids=0, merged_junction_grids=0, split_stiffeners=0, split_shell_facets=0,
                  maximum_junction_offset_m=0.)
    if not beams:
        return result
    nodes = {n.nid: n for n in model.beam_nodes}
    ids = sorted({n for e in model.internal_shell_elements if e.component_name == web for n in e.node_ids})
    points = np.asarray([nodes[n].xyz for n in ids])
    tree = cKDTree(points)
    references = {c.refgrid for c in model.modal_rbe3_connections}
    aliases = tail_boundary_aliases({n: node.xyz for n, node in nodes.items()},
        [(e.eid, e.node_ids) for e in model.internal_shell_elements if e.component_name == web], references)
    sequences = {}
    # This bound covers the five-decimal section registry and final facet fit;
    # it is restricted to known stiffener traces, not a global GRID merge.
    tolerance = 2e-5
    for beam in beams:
        a, b = np.asarray(nodes[beam.ga].xyz), np.asarray(nodes[beam.gb].xyz)
        direction = b-a
        length = np.linalg.norm(direction)
        sequence = [(0., beam.ga), (1., beam.gb)]
        for i in tree.query_ball_point((a+b)/2, length/2+tolerance):
            fraction = float(np.dot(points[i]-a, direction)/np.dot(direction, direction))
            distance = np.linalg.norm(points[i]-a-fraction*direction)
            if 1e-6 < fraction*length < length-1e-6 and distance <= tolerance:
                sequence.append((fraction, ids[i]))
                result['maximum_junction_offset_m'] = max(result['maximum_junction_offset_m'], float(distance))
        sequence.sort()
        unique = []
        for fraction, nid in sequence:
            if unique and (fraction-unique[-1][0])*length < 1e-7:
                old = unique[-1][1]
                if old in references and nid in references:
                    raise ValueError('A tail junction has conflicting dependent GRID points.')
                keep, drop = sorted((old, nid), key=lambda n: (n not in references, n))
                aliases[drop] = keep
                unique[-1] = (fraction, keep)
            else:
                unique.append((fraction, nid))
        sequences[beam.eid] = unique
    def canonical(n):
        while n in aliases:
            n = aliases[n]
        return n
    aliases = {n: canonical(n) for n in aliases}
    edges = {tuple(sorted((canonical(a), canonical(b))))
             for e in model.internal_shell_elements if e.component_name == web
             for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1])}
    for beam in beams:
        sequence = [(t, canonical(n)) for t, n in sequences[beam.eid]]
        sequence = [item for i, item in enumerate(sequence) if i == 0 or item[1] != sequence[i-1][1]]
        if len(sequence) > 2 and any(tuple(sorted((a, b))) not in edges
                for (_, a), (_, b) in zip(sequence, sequence[1:])):
            raise ValueError(f'Tail stiffener {beam.eid} has no continuous shell-edge trace.')
        sequences[beam.eid] = sequence
    for element in model.internal_shell_elements:
        element.node_ids[:] = [canonical(n) for n in element.node_ids]
    collapsed = [e.eid for e in model.internal_shell_elements if len(set(e.node_ids)) < 3]
    model.internal_shell_elements[:] = [e for e in model.internal_shell_elements if e.eid not in collapsed]
    result['collapsed_micron_facets'] = len(collapsed)
    for beam in model.beam_elements:
        beam.ga, beam.gb = canonical(beam.ga), canonical(beam.gb)
    for connections in (model.modal_rbe3_connections, model.rbe3_connections):
        for c in connections:
            c.refgrid = canonical(c.refgrid)
            c.independent_nids[:] = sorted({canonical(n) for n in c.independent_nids})
    for n in aliases:
        owners = model.internal_node_owner_components.pop(n, [])
        keep = aliases[n]
        model.internal_node_owner_components[keep] = sorted(set(owners + model.internal_node_owner_components.get(keep, [])))
    for c in model.modal_rbe2_connections:
        c.independent_nid = canonical(c.independent_nid)
        c.dependent_nids[:] = [canonical(n) for n in c.dependent_nids]
    for mass in model.concentrated_masses:
        mass.nid = canonical(mass.nid)
    for row in model.internal_structure_station_rows:
        for key, value in row.items():
            if key.endswith('_grid') and value not in ('', None):
                row[key] = canonical(int(value))
    model.beam_nodes[:] = [n for n in model.beam_nodes if n.nid not in aliases]
    next_eid = max([e.eid for e in model.beam_elements+model.internal_shell_elements]
                  +[c.eid for c in model.modal_rbe3_connections+model.modal_rbe2_connections])+1
    rebuilt, inserted = [], set()
    for beam in model.beam_elements:
        sequence = sequences.get(beam.eid, [(0., beam.ga), (1., beam.gb)])
        result['split_stiffeners'] += len(sequence) > 2
        inserted.update(n for _, n in sequence[1:-1])
        replacements = []
        for i, ((_, a), (_, b)) in enumerate(zip(sequence, sequence[1:])):
            eid = beam.eid if i == 0 else next_eid
            next_eid += i > 0
            rebuilt.append(replace(beam, eid=eid, ga=a, gb=b))
            model.internal_element_owner_components[eid] = model.internal_element_owner_components.get(beam.eid, [])
            replacements.append(eid)
        for component, original_ids in model.fuselage_support_element_ids_by_component.items():
            model.fuselage_support_element_ids_by_component[component] = [
                new for old in original_ids for new in (replacements if old == beam.eid else [old])]
    model.beam_elements[:] = rebuilt
    patches = tail_shell_edge_splits({n.nid: n.xyz for n in model.beam_nodes},
        [(e.eid, e.node_ids) for e in model.internal_shell_elements if e.component_name == web],
        {n for e in model.internal_shell_elements if e.component_name == web for n in e.node_ids})
    shells = []
    for element in model.internal_shell_elements:
        for i, ns in enumerate(patches.get(element.eid, [element.node_ids])):
            eid = element.eid if i == 0 else next_eid
            next_eid += i > 0
            shells.append(replace(element, eid=eid, node_ids=ns))
            model.internal_element_owner_components[eid] = model.internal_element_owner_components.get(element.eid, [])
    model.internal_shell_elements[:] = shells
    result.update(split_shell_facets=len(patches), embedded_shell_grids=len(inserted), merged_junction_grids=len(aliases))
    if aliases or patches or inserted:
        following = conform_tail_stiffeners(model)
        for key, value in following.items():
            result[key] = max(result[key], value) if key == 'maximum_junction_offset_m' else result.get(key, 0)+value
    return result


def tail_shell_edge_splits(coordinates, faces, line_nodes):
    """Impose the existing stiffener GRID chain on both sides of each tail-panel edge."""
    import triangle

    from collections import Counter
    edge_counts = Counter(tuple(sorted((a, b))) for _, ns in faces
                          for a, b in zip(ns, ns[1:]+ns[:1]))
    boundary_nodes = {n for edge, count in edge_counts.items() if count == 1 for n in edge}
    ids = sorted(set(line_nodes) & boundary_nodes)
    if not ids:
        return {}
    points = np.asarray([coordinates[n] for n in ids])
    tree = cKDTree(points)
    cuts, replacements = {}, {}
    adjacent_vertices = defaultdict(set)
    for _, ns in faces:
        for a, b in zip(ns, ns[1:]+ns[:1]):
            adjacent_vertices[tuple(sorted((a, b)))].update(ns)
    for eid, ns in faces:
        boundary = []
        for a, b in zip(ns, ns[1:]+ns[:1]):
            key = tuple(sorted((a, b)))
            if edge_counts[key] != 1:
                boundary.append(a)
                continue
            if key not in cuts:
                p, q = (np.asarray(coordinates[n]) for n in key)
                direction = q-p
                length = np.linalg.norm(direction)
                found = []
                for j in tree.query_ball_point((p+q)/2, length/2+2e-5):
                    if ids[j] in adjacent_vertices[key]:
                        continue
                    t = float(np.dot(points[j]-p, direction)/np.dot(direction, direction))
                    if 1e-6 < t*length < length-1e-6 and np.linalg.norm(points[j]-p-t*direction) <= 2e-5:
                        found.append((t, ids[j]))
                cuts[key] = [n for _, n in sorted(found)]
            middle = cuts[key] if a < b else cuts[key][::-1]
            boundary += [a]+middle
        if len(boundary) == 3:
            continue
        origin, b, c = (np.asarray(coordinates[n]) for n in ns)
        u = b-origin
        u /= np.linalg.norm(u)
        normal = np.cross(b-origin, c-origin)
        normal /= np.linalg.norm(normal)
        v = np.cross(normal, u)
        xyz = np.asarray([coordinates[n] for n in boundary])-origin
        xy = np.c_[xyz@u, xyz@v]
        mesh = triangle.triangulate(dict(vertices=xy, segments=np.asarray([
            (i, (i+1) % len(boundary)) for i in range(len(boundary))])), 'pQ')
        if len(mesh['vertices']) != len(boundary) or len(mesh['triangles']) != len(boundary)-2:
            raise ValueError(f'Tail panel {eid} has an unresolved stiffener-edge intersection.')
        replacements[eid] = [[boundary[i] for i in tri] for tri in mesh['triangles']]
    return replacements


def tail_boundary_aliases(coordinates, faces, references):
    """Weld only near-coincident free-edge endpoints of the same tail panel family."""
    from collections import Counter

    edges = Counter(tuple(sorted((a, b))) for _, ns in faces for a, b in zip(ns, ns[1:]+ns[:1]))
    ids = sorted({n for edge, count in edges.items() if count == 1 for n in edge})
    aliases = {}
    if not ids:
        return aliases
    def canonical(n):
        while n in aliases:
            n = aliases[n]
        return n
    for i, j in sorted(cKDTree(np.asarray([coordinates[n] for n in ids])).query_pairs(2e-5)):
        a, b = canonical(ids[i]), canonical(ids[j])
        if tuple(sorted((ids[i], ids[j]))) in edges:
            continue
        if a == b:
            continue
        if a in references and b in references:
            raise ValueError('A tail panel seam has conflicting dependent GRID points.')
        keep, drop = sorted((a, b), key=lambda n: (n not in references, n))
        aliases[drop] = keep
    return {n: canonical(n) for n in aliases}
