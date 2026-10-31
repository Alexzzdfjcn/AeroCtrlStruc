"""Reposition fuselage frame axes from the unchanged Tecplot skin sections."""

import copy
from collections import Counter, defaultdict

import numpy as np

from Nastran.beam_plate_geometry import require
from Nastran.skin_flange_revision import BODY_EDGE_BEAMS, SkinTriangles, patch_check
from Nastran.shell_thickness_revision import same_fields


def connected_sets(edges):
    graph = defaultdict(set)
    for a, b in edges:
        graph[a].add(b); graph[b].add(a)
    remaining = set(graph)
    while remaining:
        todo = [min(remaining)]; group = set()
        while todo:
            n = todo.pop()
            if n in group: continue
            group.add(n); todo.extend(graph[n]-group)
        remaining.difference_update(group)
        yield sorted(group)


def support_design(model, r):
    ref=model.nodes[r.refgrid].xyz
    scale=max(np.linalg.norm(model.nodes[n].xyz-ref) for ids in r.Gijs for n in ids)
    rows=[]
    for weight,comp,ids in zip(r.weights,r.comps,r.Gijs):
        for n in ids:
            x,y,z=(model.nodes[n].xyz-ref)/scale
            a=np.vstack((np.column_stack((np.eye(3),[[0,z,-y],[-z,0,x],[y,-x,0]])),
                         np.column_stack((np.zeros((3,3)),np.eye(3)))))
            rows.extend(a[int(c)-1]*np.sqrt(weight) for c in str(comp))
    return np.asarray(rows)


def restore_beam_rotation_support(model,body):
    changes=[]
    for r in model.rigid_elements.values():
        design=support_design(model,r);wanted=[int(c)-1 for c in str(r.refc)]
        error=float(np.linalg.norm((np.eye(6)-np.linalg.pinv(design)@design)[wanted]))
        condition=float(np.linalg.cond(design))
        if error<1e-9 and condition<=1e4:continue
        candidates={n for ids in r.Gijs for n in ids}&body
        require(candidates,f'No physical beam rotation is available for the degenerate internal RBE3 {r.eid}.')
        n=min(candidates,key=lambda n:np.linalg.norm(model.nodes[n].xyz-model.nodes[r.refgrid].xyz))
        added=[]
        for _ in range(3):
            _,singular,vh=np.linalg.svd(design,full_matrices=True)
            weak=vh[singular<1e-4*singular[0]]
            scores=[(np.linalg.norm(weak[:,c]),c) for c in (3,4,5)]
            _,c=max(scores)
            r.weights.append(1.);r.comps.append(str(c+1));r.Gijs.append([n]);added.append(c+1)
            design=support_design(model,r)
            after=float(np.linalg.norm((np.eye(6)-np.linalg.pinv(design)@design)[wanted]))
            if after<1e-9 and np.linalg.cond(design)<=1e4:break
        require(after<1e-9 and np.linalg.cond(design)<=1e4,f'Beam rotational support could not restore RBE3 {r.eid}.')
        changes.append(dict(rbe_id=r.eid,reference_grid=r.refgrid,beam_support_grid=n,added_components=added,
                            original_rigid_motion_error=error,rigid_motion_error=after,
                            original_condition_number=condition if np.isfinite(condition) else None,
                            condition_number=float(np.linalg.cond(design))))
    return changes


class BodySections:
    def __init__(self, skin):
        self.skin = skin
        self.ids, self.triangles = skin.indices['fuselage']
        self.cache = {}

    def section(self, x):
        key = round(float(x), 10)
        if key in self.cache: return self.cache[key]
        triangles = self.triangles
        mask = (triangles[:, :, 0].min(1) <= x) & (triangles[:, :, 0].max(1) >= x)
        segments = []; faces = []
        for eid, triangle in zip(self.ids[mask], triangles[mask]):
            points = []
            for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
                if abs(a[0]-x) < 1e-9: points.append(a[1:])
                if (a[0]-x)*(b[0]-x) < 0:
                    points.append((a+(b-a)*(x-a[0])/(b[0]-a[0]))[1:])
            if len(points) >= 2:
                points = np.unique(np.round(points, 10), axis=0)
                if len(points) == 2 and np.linalg.norm(points[1]-points[0]) > 1e-10:
                    segments.append(points); faces.append(int(eid))
        require(segments, f'No actual fuselage skin section at X={x:g}.')
        segments = np.asarray(segments); flat = segments.reshape(-1, 2)
        center = (flat.min(0)+flat.max(0))/2
        result = center, segments, np.array(faces)
        self.cache[key] = result
        return result

    def hit(self, x, angle):
        center, segments, faces = self.section(x)
        direction = np.array([np.cos(angle), np.sin(angle)])
        a = segments[:, 0]-center; delta = segments[:, 1]-segments[:, 0]
        cross = lambda p, q: p[..., 0]*q[..., 1]-p[..., 1]*q[..., 0]
        det = cross(direction, delta)
        valid = abs(det) > 1e-12
        t = np.zeros(len(det)); u = t.copy()
        t[valid] = cross(a[valid], delta[valid])/det[valid]
        u[valid] = cross(a[valid], direction)/det[valid]
        valid &= (t > 1e-8) & (u >= -1e-7) & (u <= 1+1e-7)
        candidates = np.flatnonzero(valid)
        if not len(candidates): return None
        k = min(candidates, key=lambda i: (t[i], faces[i]))
        return float(t[k]), int(faces[k]), np.r_[x, center+t[k]*direction]

    def axis(self, x, angle):
        center, _, _ = self.section(x); hit = self.hit(x, angle)
        if hit is None:
            # An internal frame may bridge a genuine skin cutout. Interpolate
            # its axis between real neighbouring skin sections, but never add
            # a skin connection in that cutout.
            sides = []
            lo = float(self.triangles[:, :, 0].min())+.001
            hi = float(self.triangles[:, :, 0].max())-.001
            samples = np.r_[lo, np.arange(lo+.25, hi, .25), hi]
            for sign in (-1, 1):
                found = None
                choices = samples[samples < x][::-1] if sign < 0 else samples[samples > x]
                for sx in choices:
                    item = self.hit(sx, angle)
                    if item is not None:
                        found = sx, item[0]; break
                require(found is not None, f'Unresolved fuselage cutout at X={x:g}, angle={angle:g}.')
                sides.append(found)
            radius = float(np.interp(x, [s[0] for s in sides], [s[1] for s in sides]))
        else: radius = hit[0]
        clearance = max(.04*radius, .025, .001)
        require(radius > clearance, 'Fuselage section too small for the retained frame-axis inset.')
        point = np.r_[x, center+(radius-clearance)*np.array([np.cos(angle), np.sin(angle)])]
        return point, hit, clearance


def repair_fuselage(before, roles):
    model = copy.deepcopy(before); skin = SkinTriangles(before, roles); sections = BodySections(skin)
    body = {n for eid, e in before.elements.items() if roles[eid][0] in BODY_EDGE_BEAMS for n in e.node_ids}
    frame_roles = {'internal_fuselage_frame', 'internal_fuselage_secondary_frame'}
    rings = list(connected_sets([e.node_ids for eid, e in before.elements.items() if roles[eid][0] in frame_roles]))
    rings.sort(key=lambda ids: np.mean([before.nodes[n].xyz[0] for n in ids]))
    angles = {}; moved = {}; frame_rows = []; ring_data = []
    for ids in rings:
        require(len(ids) == 24, 'Expected the 24 traceable circumferential frame nodes.')
        old = np.array([before.nodes[n].xyz for n in ids]); x = float(old[:, 0].mean())
        for i, n in enumerate(ids):
            angles[n] = 2*np.pi*i/len(ids)
            moved[n] = sections.axis(x, angles[n])[0]
        oldcenter = (old[:, 1:].min(0)+old[:, 1:].max(0))/2
        ring_data.append((ids, old, oldcenter, x))
        frame_rows.append(dict(first_grid=ids[0],nodes=len(ids),x_m=x,old_x_range_m=float(np.ptp(old[:,0]))))
    longerons = [e.node_ids for eid, e in before.elements.items() if 'longeron' in roles[eid][0] and roles[eid][0] in BODY_EDGE_BEAMS]
    for ids in connected_sets(longerons):
        known = [n for n in ids if n in angles]
        require(known, 'A longeron has no frame station.')
        angle = angles[known[0]]
        require(all(abs(np.angle(np.exp(1j*(angles[n]-angle)))) < 1e-8 for n in known), 'Longeron changes circumferential station.')
        for n in set(ids)-angles.keys():
            angles[n] = angle
            moved[n] = sections.axis(float(before.nodes[n].xyz[0]), angle)[0]
    require(set(moved) == body, 'Body frame/longeron geometry coverage is incomplete.')
    # Move the shared bulkhead interiors with their actual bounding frame.
    bulk = [e.node_ids for eid, e in before.elements.items() if roles[eid][0] in
            ('internal_fuselage_bulkhead', 'internal_fuselage_bulkhead_radial_stiffener')]
    edges = [(ids[i], ids[(i+1)%len(ids)]) for ids in bulk for i in range(len(ids))]
    remeshed=[];next_eid=max((*model.elements,*model.rigid_elements))+1
    for ids in connected_sets(edges):
        shared = set(ids)&body
        require(shared, 'Bulkhead has no bounding frame nodes.')
        matches = [r for r in ring_data if shared & set(r[0])]
        require(len(matches) == 1, 'Bulkhead spans ambiguous frame stations.')
        import triangle
        ring, old, center, x = matches[0]
        elements=[e for eid,e in before.elements.items() if roles[eid][0]=='internal_fuselage_bulkhead' and e.node_ids[0] in ids]
        counts=Counter(tuple(sorted((a,b))) for e in elements for a,b in zip(e.node_ids,e.node_ids[1:]+e.node_ids[:1]))
        boundary=[pair for pair,count in counts.items() if count==1]
        graph=defaultdict(set)
        for a,b in boundary:graph[a].add(b);graph[b].add(a)
        loop=[min(graph)];previous=None
        while True:
            require(len(graph[loop[-1]])==2,'Bulkhead has an ambiguous outer boundary.')
            following=next(n for n in sorted(graph[loop[-1]]) if n!=previous)
            if following==loop[0]:break
            previous=loop[-1];loop.append(following)
        require(len(loop)==len(graph),'Bulkhead has multiple boundaries; do not fill a material opening.')
        outer=np.array([before.nodes[n].xyz[1:] for n in loop])
        polar=old[:,1:]-center;theta=np.arctan2(polar[:,1],polar[:,0]);order=np.argsort(theta)
        target_angles=np.unwrap(np.array([angles[ring[i]] for i in order]))
        newcenter=sections.section(x)[0];newouter=np.array([moved[n][1:] for n in ring])
        def radial_radius(polygon, origin, angle):
            direction=np.array([np.cos(angle),np.sin(angle)]);a=polygon-origin;d=np.roll(polygon,-1,axis=0)-polygon
            cross=lambda p,q:p[...,0]*q[...,1]-p[...,1]*q[...,0]
            det=cross(direction,d);valid=abs(det)>1e-12;t=np.zeros(len(d));u=t.copy()
            t[valid]=cross(a[valid],d[valid])/det[valid];u[valid]=cross(a[valid],direction)/det[valid]
            t=t[valid&(t>1e-8)&(u>=-1e-8)&(u<=1+1e-8)]
            require(len(t)>0,'Bulkhead contour is not star-shaped about its reference center.')
            return float(t.min())
        interior = sorted(set(ids)-body)
        for n in interior:
            v=before.nodes[n].xyz[1:]-center;angle=float(np.arctan2(v[1],v[0]))
            target_angle=float(np.interp(angle,np.r_[theta[order][-1]-2*np.pi,theta[order],theta[order][0]+2*np.pi],
                np.r_[target_angles[-1]-2*np.pi,target_angles,target_angles[0]+2*np.pi]))
            fraction=np.linalg.norm(v)/radial_radius(outer,center,angle)
            require(fraction<=1+1e-6,'A source bulkhead node lies outside its material boundary.')
            # Interior mesh spacing is free: keep old boundary sampling points
            # just inside the new frame polygon to avoid coincident vertices.
            radius=.98*fraction*radial_radius(newouter,newcenter,target_angle)
            moved[n]=np.r_[x,newcenter+radius*np.array([np.cos(target_angle),np.sin(target_angle)])]
        node_ids=ring+interior;index={n:i for i,n in enumerate(node_ids)}
        segments=[(index[a],index[b]) for a,b in zip(ring,ring[1:]+ring[:1])]
        segments += [(index[e.node_ids[0]],index[e.node_ids[1]]) for eid,e in before.elements.items()
                     if roles[eid][0]=='internal_fuselage_bulkhead_radial_stiffener' and e.node_ids[0] in ids]
        mesh=triangle.triangulate(dict(vertices=np.array([moved[n][1:] for n in node_ids]),segments=np.array(segments)),'pQ')
        require(len(mesh['vertices'])==len(node_ids),'Intersecting bulkhead frame/stiffener constraints require explicit treatment.')
        pids={e.pid for e in elements};require(len(pids)==1,'Bulkhead has mixed shell properties.')
        eid_pool=sorted(e.eid for e in elements)
        for e in elements:del model.elements[e.eid]
        new_ids=[]
        for i, face in enumerate(mesh['triangles']):
            eid=eid_pool[i] if i<len(eid_pool) else next_eid
            if i>=len(eid_pool):next_eid+=1
            model.add_ctria3(eid,next(iter(pids)),[node_ids[int(j)] for j in face]);new_ids.append(eid)
        remeshed.append(dict(old_element_ids=eid_pool,new_element_ids=new_ids,frame_grid_ids=ring,x_m=x))
    for n, point in moved.items(): model.nodes[n].xyz = point
    records = []
    for n in sorted(moved):
        records.append(dict(grid=n,old_xyz_m=before.nodes[n].xyz.tolist(),new_xyz_m=moved[n].tolist(),
                            displacement_m=float(np.linalg.norm(moved[n]-before.nodes[n].xyz))))
    # Body references include outer bulkhead nodes, already shared with frames.
    direct = {r.refgrid:r for r in model.rigid_elements.values()
              if {n for ids in r.Gijs for n in ids} <= skin.skin_nodes}
    internal_refs = {r.refgrid for r in model.rigid_elements.values() if r.refgrid not in direct}
    rows = []; next_id = max((*model.elements,*model.rigid_elements))+1
    for n in sorted(body):
        old = direct.get(n)
        if n in internal_refs: continue
        p = model.nodes[n].xyz; angle = angles[n]
        hit = sections.hit(float(p[0]), angle)
        if old is not None: del model.rigid_elements[old.eid]
        if hit is None:
            rows.append(dict(reference_grid=n,action='NO_SKIN_AT_SAME_SECTION',gap_m=None)); continue
        _, eid, projection = hit
        supports = skin.faces[eid][1]; check = patch_check(model,n,supports)
        rid = old.eid if old else next_id
        if old is None: next_id += 1
        model.add_rbe3(rid,n,'123456',[1.],['123'],[list(supports)])
        rows.append(dict(reference_grid=n,rbe_id=rid,action='REPLACED' if old else 'ADDED',skin_face=eid,
                         independent_grids=list(supports),gap_m=float(np.linalg.norm(projection-p)),
                         projection_xyz_m=projection.tolist(),section_x_error_m=abs(float(projection[0]-p[0])),**check))
    rotations=restore_beam_rotation_support(model,body)
    changed_elements={eid for row in remeshed for eid in row['old_element_ids']+row['new_element_ids']}
    check_geometry(before, model, roles, set(moved),changed_elements)
    active = [r for r in rows if r['gap_m'] is not None]
    return model, records, rows, dict(status='PASS',changed_internal_grids=len(moved),frame_stations=frame_rows,
        maximum_axis_inset_m=max(r['gap_m'] for r in active),median_axis_inset_m=float(np.median([r['gap_m'] for r in active])),
        connections_without_skin=sum(r['gap_m'] is None for r in rows),section_projection_x_error_m=max(r['section_x_error_m'] for r in active),
        remeshed_bulkheads=remeshed,internal_beam_rotation_support=rotations)


def check_geometry(before, after, roles, allowed, remeshed=()):
    require(before.nodes.keys()==after.nodes.keys(), 'Geometry repair changed GRID coverage.')
    require(set(before.elements)^set(after.elements)<=set(remeshed),'Unexpected material coverage change.')
    for name in ('elements','properties','materials','coords','masses'):
        require(all(same_fields(c.raw_fields(),getattr(after,name)[k].raw_fields()) for k,c in getattr(before,name).items()
                    if name!='elements' or k not in remeshed),
                'Geometry repair changed protected cards: '+name)
    for n, node in before.nodes.items():
        if n not in allowed: require(same_fields(node.raw_fields(),after.nodes[n].raw_fields()), f'Protected GRID moved: {n}.')
    for eid, e in before.elements.items():
        old = np.array([before.nodes[n].xyz for n in e.node_ids]); new = np.array([after.nodes[n].xyz for n in e.node_ids])
        if roles[eid][0]=='skin_shell': require(np.array_equal(old,new), 'Original Tecplot skin moved.')
        if e.type=='CBEAM':
            axis = new[1]-new[0]
            require(np.linalg.norm(axis)>1e-8 and np.linalg.norm(np.cross(axis,np.asarray(e.x)))>1e-8*np.linalg.norm(axis),
                    f'Degenerate beam length / orientation after geometry repair: {eid}.')
        elif e.type=='CTRIA3' and eid not in remeshed and any(n in allowed for n in e.node_ids):
            a=np.cross(old[1]-old[0],old[2]-old[0]);b=np.cross(new[1]-new[0],new[2]-new[0])
            require(np.linalg.norm(b)>1e-10 and a@b>0, f'Collapsed or inverted internal shell: {eid}, old={old.tolist()}, new={new.tolist()}.')
