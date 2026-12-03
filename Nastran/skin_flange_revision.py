"""Line-only skin interfaces on the protected three-dimensional structure."""

import csv
import copy
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from Nastran.beam_plate_geometry import require, Builder
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.structure_sections import _closest_on_triangle


WEB_ROLES = {
    'internal_wing_spar_web', 'internal_wing_rib_panel',
    'internal_horizontal_tail_spar_web', 'internal_horizontal_tail_rib_panel',
    'internal_control_surface_spar_web', 'internal_control_surface_rib_panel',
}
BODY_EDGE_BEAMS = {
    'internal_fuselage_frame', 'internal_fuselage_secondary_frame',
    'internal_fuselage_longeron', 'internal_fuselage_secondary_longeron',
}


def load_roles(path):
    with path.open(encoding='utf-8-sig') as stream:
        return {int(r['element_id']): (r['role'], tuple(r['owner_components'].split())) for r in csv.DictReader(stream)}


def interface_nodes(model, roles, known_wing_flanges=None):
    """Topological edges AND upper/lower vertical-column envelopes.

    The source generation uses BASIC Z for all section-height columns,
    including the inclined tail. Ownership boundaries are not free edges.
    Midplane carrythrough plates and web-interior columns cannot qualify.
    Newly generated wings can supply known flange endpoints after projection.
    """
    edges = defaultdict(Counter); nodes = defaultdict(set); owners = defaultdict(set)
    labels = defaultdict(set); body = set()
    for eid, element in model.elements.items():
        role, components = roles[eid]
        for n in element.node_ids:
            owners[n].update(components); labels[n].add(role)
        if role in BODY_EDGE_BEAMS:
            body.update(element.node_ids)
        if role in WEB_ROLES or role == 'internal_fuselage_bulkhead':
            require(element.type in ('CTRIA3', 'CQUAD4'), 'A web/rib role is not a shell.')
            ids = element.node_ids; nodes[role].update(ids)
            for a, b in zip(ids, ids[1:]+ids[:1]): edges[role][tuple(sorted((a,b)))] += 1
    interfaces = {}; candidates = defaultdict(list)
    for role, counts in edges.items():
        if role == 'internal_fuselage_bulkhead':
            # A bulkhead has inner opening edges too. Only its largest outer
            # loop at each frame station is an interface with fuselage skin.
            graph=defaultdict(set)
            for (a,b),count in counts.items():
                if count == 1: graph[a].add(b);graph[b].add(a)
            loops=defaultdict(list);pending=set(graph)
            while pending:
                start=min(pending);loop=[start];previous=None;current=start
                while True:
                    require(len(graph[current])==2,'Bulkhead boundary is not a closed contour.')
                    following=next(n for n in sorted(graph[current]) if n!=previous)
                    if following==start:break
                    require(following not in loop,'Bulkhead contour self-intersection.')
                    loop.append(following);previous,current=current,following
                pending.difference_update(loop)
                points=np.array([model.nodes[n].xyz for n in loop])
                area=abs(float(np.sum(points[:,1]*np.roll(points[:,2],-1)-points[:,2]*np.roll(points[:,1],-1))))/2
                loops[round(float(points[:,0].mean()),6)].append((area,loop))
            for station_loops in loops.values():body.update(max(station_loops,key=lambda p:p[0])[1])
            continue
        columns = defaultdict(list)
        for n in nodes[role]: columns[tuple(np.round(model.nodes[n].xyz[:2], 6))].append(n)
        limits = {key: (min(model.nodes[n].xyz[2] for n in ids), max(model.nodes[n].xyz[2] for n in ids))
                  for key, ids in columns.items()}
        eligible = set()
        for (a,b), count in counts.items():
            if count != 1: continue
            delta = model.nodes[b].xyz-model.nodes[a].xyz
            if np.linalg.norm(delta[:2]) > 1e-6*np.linalg.norm(delta): eligible.update((a,b))
        for n in eligible:
            xyz = model.nodes[n].xyz; lo, hi = limits[tuple(np.round(xyz[:2],6))]
            if hi-lo <= 1e-5: continue
            if abs(xyz[2]-lo) < 1e-6: candidates[n].append(('lower',(lo+hi)/2))
            elif abs(xyz[2]-hi) < 1e-6: candidates[n].append(('upper',(lo+hi)/2))
    for n, choices in candidates.items():
        sides = {p[0] for p in choices}
        require(len(sides) == 1, f'Ambiguous upper/lower flange assignment at GRID {n}.')
        interfaces[n] = dict(kind='web_flange', side=choices[0][0], mid_z=float(np.mean([p[1] for p in choices])),
            components=sorted(owners[n]-{'fuselage'}), roles=sorted(labels[n]))
    if known_wing_flanges is not None:
        wing_roles = {'internal_wing_spar_web', 'internal_wing_rib_panel'}
        interfaces = {n: value for n, value in interfaces.items() if not labels[n] & wing_roles}
        for n, (side, mid_z) in known_wing_flanges.items():
            interfaces[n] = dict(kind='web_flange', side=side, mid_z=mid_z,
                components=sorted(owners[n]-{'fuselage'}), roles=sorted(labels[n]))
    profiles=SimpleNamespace(original=model,frame_profiles=[])
    if body: Builder.prepare_frame_profiles(profiles)
    stations=[p[0] for p in profiles.frame_profiles]
    for n in body-interfaces.keys():
        p=model.nodes[n].xyz
        center=np.array([p[0],*[np.interp(p[0],stations,[r[1][key] for r in profiles.frame_profiles])
                                      for key in ('center_y_m','center_z_m')]])
        direction=p-center;direction[0]=0.
        if np.linalg.norm(direction)<1e-8: continue
        interfaces[n] = dict(kind='body_outer_frame_edge',side='perimeter',mid_z=None,
            components=['fuselage'],roles=sorted(labels[n]),radial_origin=center.tolist(),
            projection_direction=(direction/np.linalg.norm(direction)).tolist())
    return interfaces


class SkinTriangles:
    def __init__(self, model, roles):
        self.model = model; self.faces = {}; self.groups = defaultdict(list); self.skin_nodes = set()
        for eid, e in model.elements.items():
            role, owners = roles[eid]
            if role != 'skin_shell': continue
            require(e.type == 'CTRIA3', 'Frozen source skin must retain its original triangles.')
            points = np.array([model.nodes[n].xyz for n in e.node_ids])
            require(np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0])) > 1e-12, 'Degenerate source skin face.')
            self.faces[eid] = (e.pid, e.node_ids, points); self.skin_nodes.update(e.node_ids)
            for c in owners: self.groups[c].append(eid)
        self.indices = {}
        for c, ids in self.groups.items():
            self.indices[c] = (np.array(ids),np.array([self.faces[e][2] for e in ids]))

    def projected(self, point, interface):
        """One face on the physical outward section line, never over a hole.

        BASIC-Z projection matches the original web height columns. Body
        frames use their section radial line and only the same side of the
        section. Signed projection accommodates the source's finite inset.
        """
        direction=np.array(interface.get('projection_direction',[0.,0.,1.]))
        best=None
        for component in interface['components']:
            if component not in self.indices: continue
            ids,triangles=self.indices[component]
            a=triangles[:,0];ab=triangles[:,1]-a;ac=triangles[:,2]-a
            normals=np.cross(ab,ac);denom=normals@direction
            valid=abs(denom)>1e-12*np.linalg.norm(normals,axis=1)
            t=np.zeros(len(ids));t[valid]=np.einsum('ij,ij->i',normals[valid],a[valid]-point)/denom[valid]
            projection=point+t[:,None]*direction
            v=projection-a;d00=np.einsum('ij,ij->i',ab,ab);d01=np.einsum('ij,ij->i',ab,ac)
            d11=np.einsum('ij,ij->i',ac,ac);d20=np.einsum('ij,ij->i',v,ab);d21=np.einsum('ij,ij->i',v,ac)
            det=d00*d11-d01*d01
            u=(d11*d20-d01*d21)/det;w=(d00*d21-d01*d20)/det
            # Source section stations and Tecplot skin boundaries differ by
            # a few micrometres at shared roots. A 10 micrometre in-plane
            # edge tolerance handles that precision, never a macroscopic hole.
            twice_area=np.linalg.norm(normals,axis=1)
            au=twice_area/np.linalg.norm(ac,axis=1);aw=twice_area/np.linalg.norm(ab,axis=1)
            av=twice_area/np.linalg.norm(ab-ac,axis=1)
            valid &= (u*au>=-1e-5)&(w*aw>=-1e-5)&((1-u-w)*av>=-1e-5)&self.side_mask(projection,interface)
            if interface['side']=='perimeter':
                valid &= (projection-np.array(interface['radial_origin']))@direction>0
            for k in np.flatnonzero(valid):
                candidate=(abs(float(t[k])),int(ids[k]),projection[k])
                if best is None or candidate[:2]<best[:2]:best=candidate
        if best is None: return None
        if interface['side']=='perimeter':
            # Body frames can adjoin end closures as well as side skin.
            # The projection is a coverage gate; use one nearest original
            # body face afterwards, retaining the source geometric offset.
            local=None
            for component in interface['components']:
                if component not in self.indices:continue
                ids,triangles=self.indices[component]
                cp,distances=_closest_on_triangle(point,triangles)
                for k in range(len(ids)):
                    candidate=(float(distances[k]),int(ids[k]),cp[k])
                    if local is None or candidate[:2]<local[:2]:local=candidate
            if local is None:return None
            distance,eid,projection=local
            return eid,self.faces[eid][1],float(np.sqrt(distance)),projection
        distance,eid,projection=best
        return eid,self.faces[eid][1],distance,projection

    @staticmethod
    def side_mask(points, interface):
        if interface['side'] == 'perimeter': return np.ones(len(points),dtype=bool)
        delta=points[:,2]-interface['mid_z']
        return delta > 1e-8 if interface['side']=='upper' else delta < -1e-8


def patch_check(model, reference, supports):
    matrix,_=rigid_patch_matrix(np.array([model.nodes[n].xyz for n in supports]),model.nodes[reference].xyz)
    singular=np.linalg.svd(matrix,compute_uv=False)
    require(len(supports)==3 and len(singular)==6 and singular[-1]>1e-9*singular[0],
            f'Three skin vertices do not support six rigid motions at GRID {reference}.')
    error=float(np.linalg.norm(np.linalg.pinv(matrix)@matrix-np.eye(6))/np.sqrt(6))
    require(error < 1e-9,'Flange interpolation does not reproduce rigid motion.')
    return dict(rank=6,condition_number=float(singular[0]/singular[-1]),rigid_motion_error=error)


def protected_structure(before, after):
    from Nastran.shell_thickness_revision import same_fields
    for name in ('elements','properties','materials','coords','masses'):
        old,new=getattr(before,name),getattr(after,name)
        require(old.keys()==new.keys() and all(same_fields(v.raw_fields(),new[k].raw_fields()) for k,v in old.items()),
                'Protected structural cards changed: '+name)
    for n,node in after.nodes.items():
        require(n in before.nodes and same_fields(node.raw_fields(),before.nodes[n].raw_fields()),
                f'Protected source GRID changed: {n}.')
    material_nodes={n for e in before.elements.values() for n in e.node_ids}
    require(material_nodes<=after.nodes.keys(),'A material GRID was removed.')
    return dict(status='PASS',material_elements=len(after.elements),unchanged_grid_coordinates=len(after.nodes))


def revise_connections(before, roles):
    """Replace skin-facing interfaces only; retain every internal joint card."""
    require(set(roles)==set(before.elements),'Incomplete source material roles.')
    model=copy.deepcopy(before);skin=SkinTriangles(model,roles);pool=interface_nodes(model,roles)
    refs={r.refgrid:r for r in model.rigid_elements.values()}
    require(len(refs)==len(model.rigid_elements),'Duplicate source RBE3 references.')
    direct={rid:r for rid,r in model.rigid_elements.items()
            if {n for ids in r.Gijs for n in ids}<=skin.skin_nodes}
    rows=[];next_id=max((*model.elements,*model.rigid_elements))+1
    candidates=set(pool)|{r.refgrid for r in direct.values()}
    for n in sorted(candidates):
        old=refs.get(n);is_direct=old is not None and old.eid in direct
        if n in skin.skin_nodes or (old is not None and not is_direct):continue
        inf=pool.get(n);face=skin.projected(model.nodes[n].xyz,inf) if inf else None
        if inf is None or face is None:
            if is_direct:
                del model.rigid_elements[old.eid]
                rows.append(dict(action='REMOVED',rbe_id=old.eid,reference_grid=n,
                    reason='NOT_OUTER_FLANGE' if inf is None else 'NO_SKIN_ON_SECTION_PROJECTION'))
            continue
        # Wing caps use their own component's upper/lower skin only; an
        # adjacent fuselage skin cannot substitute for a missing tail face.
        eid,supports,gap,projection=face
        check=patch_check(model,n,supports)
        rid=old.eid if old is not None else next_id
        if old is not None:del model.rigid_elements[rid]
        else:next_id+=1
        model.add_rbe3(rid,n,'123456',[1.],['123'],[list(supports)])
        rows.append(dict(action='REPLACED' if old else 'ADDED',rbe_id=rid,reference_grid=n,
            interface=inf['kind'],side=inf['side'],components=inf['components'],skin_face=eid,
            independent_grids=list(supports),refc='123456',ci='123',gap_m=gap,
            projection_xyz_m=projection.tolist(),**check))
    used={n for e in model.elements.values() for n in e.node_ids}
    used.update(r.refgrid for r in model.rigid_elements.values())
    used.update(n for r in model.rigid_elements.values() for ids in r.Gijs for n in ids)
    removed_grids=[]
    for n in set(before.nodes)-used:
        require(n not in skin.skin_nodes,'Unused original skin GRID cannot be deleted.')
        removed_grids.append(n);del model.nodes[n]
    protected_structure(before,model)
    from Nastran.shell_thickness_revision import same_fields
    internal={rid:r for rid,r in before.rigid_elements.items() if rid not in direct}
    require(all(same_fields(r.raw_fields(),model.rigid_elements[rid].raw_fields()) for rid,r in internal.items()),
            'A protected internal interface was changed.')
    active=[r for r in rows if r['action']!='REMOVED']
    summary=dict(status='PASS',actions=dict(Counter(r['action'] for r in rows)),
        original_skin_connections=len(direct),retained_internal_connections=len(internal),
        removed_nonmaterial_grids=sorted(removed_grids),skin_triangles=len(skin.faces),
        maximum_gap_m=max(r['gap_m'] for r in active),
        maximum_condition_number=max(r['condition_number'] for r in active),
        maximum_rigid_motion_error=max(r['rigid_motion_error'] for r in active),
        non_skin_internal_ref_nodes_not_overconstrained=sum(n in pool for n in (r.refgrid for r in internal.values())))
    summary['gap_statistics_m']={kind:dict(count=len(values),minimum=float(min(values)),
        median=float(np.median(values)),maximum=float(max(values)))
        for kind in {r['interface'] for r in active}
        for values in [[r['gap_m'] for r in active if r['interface']==kind]]}
    return model,rows,summary
