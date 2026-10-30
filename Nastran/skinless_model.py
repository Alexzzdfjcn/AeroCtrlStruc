"""Remove selected stiffness, retain its spatial mass, and reconnect local skeleton interfaces."""

import copy
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import qr

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.internal_plate_mesh import validate_connections
from Nastran.shell_thickness_revision import require, same_fields
from Nastran.structure_sections import beam_axes


REMOVED_ROLES = frozenset(('skin_shell', 'internal_fuselage_longitudinal_box',
    'internal_wing_root_carrythrough_web', 'internal_horizontal_tail_root_carrythrough_web',
    'internal_fuselage_longitudinal_box_stringer'))
CONTROL_PARENTS = {'l_aileron': 'l_wing', 'r_aileron': 'r_wing', 'elev': 'fuselage'}


def element_mass(model, element):
    """Mass, centroid and centroidal inertia in BASIC, including beam offsets."""
    prop = model.properties[element.pid]
    points = np.array([model.nodes[n].xyz for n in element.node_ids], dtype=float)
    if element.type == 'CTRIA3':
        normal = np.cross(points[1]-points[0], points[2]-points[0])
        area = np.linalg.norm(normal)/2
        require(area > 0 and prop.t > 0, f'Invalid shell geometry/thickness: {element.eid}.')
        normal /= 2*area
        require(all(getattr(element, name, None) in (None, 1.) for name in ('T1', 'T2', 'T3')),
                'Per-element thickness overrides require explicit mass integration.')
        mass = area*prop.t*model.materials[prop.mid1].rho
        center = points.mean(axis=0)
        delta = points-center
        covariance = delta.T@delta/12+prop.t**2*np.outer(normal, normal)/12
    elif element.type == 'CBEAM':
        require(element.offt in (None, 'GGG'), 'Beam mass requires BASIC offsets.')
        direction = element.x if element.g0 is None else model.nodes[element.g0].xyz-points[0]
        _, y, z = beam_axes(*points, direction)
        a, b = points[0]+element.wa, points[1]+element.wb
        require(float(prop.A[0]) > 0 and np.allclose(prop.i12, 0), 'Unsupported beam section mass tensor.')
        mass = float(prop.A[0])*np.linalg.norm(b-a)*model.materials[prop.mid].rho
        center = (a+b)/2
        covariance = np.outer(b-a, b-a)/12+prop.i1[0]/prop.A[0]*np.outer(y, y)+prop.i2[0]/prop.A[0]*np.outer(z, z)
    else:
        raise ValueError(f'Unsupported material mass: {element.type}.')
    require(np.isfinite(mass) and mass > 0, f'Nonpositive element mass: {element.eid}.')
    inertia = mass*(np.trace(covariance)*np.eye(3)-covariance)
    return float(mass), center, inertia


def mass_properties(model):
    """Unlike the legacy material-only ledger, include every CONM2 exactly once."""
    mass, first, inertia_origin = 0., np.zeros(3), np.zeros((3, 3))
    material_mass = 0.
    for e in model.elements.values():
        value, center, inertia = element_mass(model, e)
        material_mass += value
        mass += value; first += value*center
        inertia_origin += inertia+value*(np.dot(center, center)*np.eye(3)-np.outer(center, center))
    for e in model.masses.values():
        require(e.type == 'CONM2' and e.cid == 0, 'Only BASIC CONM2 masses are supported.')
        center = np.asarray(model.nodes[e.nid].xyz)+np.asarray(e.X)
        inertia = np.asarray(e.Inertia())
        require(np.isfinite(inertia).all() and np.linalg.eigvalsh(inertia).min() >= -1e-10,
                f'Invalid CONM2 inertia: {e.eid}.')
        mass += e.mass; first += e.mass*center
        inertia_origin += inertia+e.mass*(np.dot(center, center)*np.eye(3)-np.outer(center, center))
    require(mass > 0, 'Zero model mass.')
    center = first/mass
    inertia = inertia_origin-mass*(np.dot(center, center)*np.eye(3)-np.outer(center, center))
    return dict(mass_kg=float(mass), material_mass_kg=float(material_mass),
        equivalent_mass_kg=float(mass-material_mass), cg_m=center.tolist(), inertia_cg_kg_m2=inertia.tolist(),
        integration_method='MATERIAL_VOLUME_AND_BASIC_CONM2_WITH_BEAM_CENTROID_OFFSETS')


def patch_metrics(model, reference, support, rotations=()):
    matrix, _ = rigid_patch_matrix([model.nodes[n].xyz for n in support], model.nodes[reference].xyz)
    if rotations:
        matrix = np.vstack((matrix, np.tile(np.column_stack((np.zeros((3, 3)), np.eye(3))), (len(rotations), 1))))
    singular = np.linalg.svd(matrix, compute_uv=False)
    condition = float(singular[0]/singular[-1]) if len(singular) == 6 and singular[-1] > 0 else float('inf')
    residual = float(np.linalg.norm(np.linalg.pinv(matrix)@matrix-np.eye(6))/np.sqrt(6))
    return condition, residual


class LocalSupports:
    def __init__(self, model, nodes):
        self.model = model
        self.ids = np.asarray(sorted(nodes), dtype=int)
        require(len(self.ids) >= 3, 'A local support branch needs at least three material nodes.')
        self.tree = cKDTree([model.nodes[n].xyz for n in self.ids])
        self.beam_nodes = {n for e in model.elements.values() if e.type == 'CBEAM' for n in e.node_ids}

    def select(self, reference, *, maximum_distance=None, for_mass=False):
        point = self.model.nodes[reference].xyz
        distances, indices = self.tree.query(point, k=min(48, len(self.ids)))
        ordered = sorted(zip(np.atleast_1d(distances), self.ids[np.atleast_1d(indices)]), key=lambda p: (p[0], p[1]))
        ids = [int(n) for d, n in ordered if int(n) != reference and
               (maximum_distance is None or d <= maximum_distance)]
        counts = (12, 24, 48) if for_mass else (3, 4, 6, 8, 12, 24, 48)
        for count in counts:
            support = ids[:count]
            if len(support) < 3:
                continue
            condition, residual = patch_metrics(self.model, reference, support)
            if condition <= 1e4 and residual <= 1e-9:
                radius = max(float(np.linalg.norm(self.model.nodes[n].xyz-point)) for n in support)
                return support, [], condition, residual, radius
        # Existing beam rotations can transfer moments where the seam has only
        # one or two nearby material points; no larger patch is introduced.
        for count in ((12, 24, 48) if for_mass else (2, 3, 4, 6, 8, 12, 24, 48)):
            support = ids[:count]
            rotations = sorted(set(support)&self.beam_nodes)
            if not rotations:
                continue
            condition, residual = patch_metrics(self.model, reference, support, rotations)
            if condition <= 1e4 and residual <= 1e-9:
                radius = max(float(np.linalg.norm(self.model.nodes[n].xyz-point)) for n in support)
                return support, rotations, condition, residual, radius
        raise ValueError(f'No full-rank local support at GRID {reference}; branch size {len(ids)}.')


def material_groups(model):
    """Exclude mass attachments: they cannot prove a stiffness load path."""
    nodes = {n for e in model.elements.values() for n in e.node_ids}
    parent = {n: n for n in nodes}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]; n = parent[n]
        return n
    def join(ids):
        ids = list(ids)
        if ids:
            anchor = find(ids[0])
            for n in ids[1:]:
                parent[find(n)] = anchor
    for e in model.elements.values():
        join(e.node_ids)
    for r in model.rigid_elements.values():
        if r.refgrid in nodes:
            support = {n for g in r.Gijs for n in g}
            require(support <= nodes, f'Structural connection uses a nonmaterial support: {r.eid}.')
            join([r.refgrid, *support])
    return len({find(n) for n in nodes})



def _material_components(model):
    nodes = {n for e in model.elements.values() for n in e.node_ids}
    parent = {n: n for n in nodes}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]; n = parent[n]
        return n
    for e in model.elements.values():
        a = find(e.node_ids[0])
        for n in e.node_ids[1:]:
            parent[find(n)] = a
    groups = {g: i for i, g in enumerate(sorted({find(n) for n in nodes}))}
    return {n: groups[find(n)] for n in nodes}, len(groups)


def relative_motion_audit(model):
    """Count component rigid motions, including internal joint MPCs, excluding all masses."""
    components, count = _material_components(model)
    xyz = np.array([model.nodes[n].xyz for n in components])
    origin, length = xyz.mean(0), max(float(np.ptp(xyz, axis=0).max()), 1e-12)
    def motion(n, scale):
        x, y, z = (model.nodes[n].xyz-origin)/length
        return np.vstack((np.column_stack((np.eye(3), [[0,z,-y],[-z,0,x],[y,-x,0]])),
            np.column_stack((np.zeros((3,3)), np.eye(3)*scale/length))))
    rows = []
    for r in model.rigid_elements.values():
        if r.refgrid not in components:
            continue
        support = {n for g in r.Gijs for n in g}
        require(support <= components.keys(), 'Nonmaterial structural support in relative-motion audit.')
        reference = model.nodes[r.refgrid].xyz
        scale = max(max(np.linalg.norm(model.nodes[n].xyz-reference) for n in support), 1e-12)
        observations, design = [], []
        for weight, comp, ids in zip(r.weights, r.comps, r.Gijs):
            for n in ids:
                x,y,z = (model.nodes[n].xyz-reference)/scale
                a = np.vstack((np.column_stack((np.eye(3), [[0,z,-y],[-z,0,x],[y,-x,0]])),
                    np.column_stack((np.zeros((3,3)), np.eye(3)))))
                for c in str(comp):
                    c = int(c)-1
                    design.append(a[c]*np.sqrt(weight))
                    b = np.zeros(6*count); g = components[n]
                    b[6*g:6*g+6] = motion(n, scale)[c]*np.sqrt(weight)
                    observations.append(b)
        fit = np.linalg.pinv(np.asarray(design))@np.asarray(observations)
        b = np.zeros((6,6*count)); g = components[r.refgrid]
        b[:,6*g:6*g+6] = motion(r.refgrid, scale); b -= fit
        rows.extend(b[int(c)-1] for c in str(r.refc))
    for equations in model.mpcs.values():
        for equation in equations:
            b = np.zeros(6*count)
            for n,c,value in zip(equation.nodes, equation.components, equation.coefficients):
                require(n in components and len(str(c)) == 1, 'Invalid internal relative-joint MPC.')
                g = components[n]; b[6*g:6*g+6] += value*motion(n, length)[int(c)-1]
            rows.append(b)
    rows = [b/np.linalg.norm(b) for b in rows if np.linalg.norm(b) > 1e-10]
    singular = np.linalg.svd(np.asarray(rows), compute_uv=False) if rows else np.array([])
    rank = int(np.sum(singular > 1e-9*singular[0])) if len(singular) else 0
    global_residual = float(np.linalg.norm(np.asarray(rows)@np.tile(np.eye(6),(count,1)))/max(np.linalg.norm(rows),1.)) if rows else 0.
    return dict(status='PASS' if rank == 6*(count-1) and global_residual <= 1e-9 else 'FAIL',
        global_rigid_motion_residual=global_residual, material_components=count,
        constraint_rank=rank, expected_constraint_rank=6*(count-1), admissible_rigid_motions=6*count-rank)


def validate_dependencies(model):
    validate_connections(model)
    dependencies = {}
    for r in model.rigid_elements.values():
        independent = {(n,c) for comp,ids in zip(r.comps,r.Gijs) for n in ids for c in str(comp)}
        for c in str(r.refc):
            key = (r.refgrid,c)
            require(key not in dependencies, f'Duplicate dependent DOF {key}.')
            dependencies[key] = independent
    for equations in model.mpcs.values():
        for e in equations:
            key = (e.nodes[0],str(e.components[0]))
            require(key not in dependencies, f'MPC/RBE dependent conflict: {key}.')
            dependencies[key] = {(n,str(c)) for n,c,v in zip(e.nodes[1:],e.components[1:],e.coefficients[1:]) if v != 0}
    active, done = set(), set()
    def visit(key):
        require(key not in active, f'Combined MPC/RBE dependency cycle at {key}.')
        if key in done:
            return
        active.add(key)
        for child in dependencies[key]&dependencies.keys():
            visit(child)
        active.remove(key); done.add(key)
    for key in dependencies:
        visit(key)


def close_root_moments(model, roles):
    """Retain the old force joint; add only missing mean rotations as force couples."""
    before = relative_motion_audit(model)
    if before['status'] == 'PASS':
        return [], dict(before=before, after=before)
    owners = defaultdict(set)
    for eid,e in model.elements.items():
        for n in e.node_ids:
            owners[n].update(roles[eid][1])
    changes = []
    for r in list(model.rigid_elements.values()):
        if str(r.refc) != '123' or not owners[r.refgrid].intersection(('l_wing','r_wing')):
            continue
        body = sorted({n for g in r.Gijs for n in g})
        if not all(owners[n] == {'fuselage'} for n in body) or list(map(str,r.comps)) != ['123']:
            continue
        ref = model.nodes[r.refgrid].xyz
        body_radius = max(np.linalg.norm(model.nodes[n].xyz-ref) for n in body)
        candidates = []
        for e in model.elements.values():
            if e.type != 'CTRIA3' or r.refgrid not in e.node_ids or not roles[e.eid][0].startswith('internal_wing'):
                continue
            points = np.array([model.nodes[n].xyz for n in e.node_ids])
            radius = float(np.linalg.norm(points-ref,axis=1).max())
            if radius <= body_radius and np.max(np.abs(points[:,1]-ref[1])) <= 2e-5:
                condition,residual = patch_metrics(model,r.refgrid,e.node_ids)
                if condition <= 1e4 and residual <= 1e-9:
                    candidates.append((radius,e.eid,e.node_ids))
        require(candidates, f'No complete wing-root triangle in original interface {r.eid}.')
        wing_radius, triangle, wing = min(candidates)
        scale = max(body_radius,wing_radius)
        def projector(nodes):
            a,local_scale = rigid_patch_matrix([model.nodes[n].xyz for n in nodes],ref)
            convert = np.diag([1.,1.,1.,scale/local_scale,scale/local_scale,scale/local_scale])
            return convert@np.linalg.pinv(a), float(np.linalg.cond(a))
        wing_fit,wing_condition = projector(wing)
        body_fit,body_condition = projector(body)
        require(all(float(w) == 1. for w in r.weights), 'Unexpected root branch weights; preserve them explicitly before rebuilding.')
        matrix = np.hstack((wing_fit[3:],-body_fit[3:]))
        nodes = [*wing,*body]; dofs = [(n,str(c)) for n in nodes for c in (1,2,3)]
        dependent = {(x.refgrid,c) for x in model.rigid_elements.values() for c in str(x.refc)}
        dependent |= {(e.nodes[0],str(e.components[0])) for es in model.mpcs.values() for e in es}
        eligible = [i for i,dof in enumerate(dofs) if i < 3*len(wing) and dof not in dependent]
        _,_,pivot = qr(matrix[:,eligible],pivoting=True,mode='economic')
        columns = [eligible[int(i)] for i in pivot[:3]]
        require(len(columns) == 3 and np.linalg.matrix_rank(matrix[:,columns]) == 3,
                f'Root moment equations have insufficient independent translations: {r.eid}.')
        eliminated = np.linalg.solve(matrix[:,columns],matrix)
        eliminated[:,columns] = np.eye(3)
        condition = max(wing_condition,body_condition,float(np.linalg.cond(matrix[:,columns])))
        require(condition <= 1e4, 'Root moment equations are ill conditioned.')
        old_count = len(model.mpcs.get(1,[]))
        for j,column in enumerate(columns):
            ids = [column]+[i for i in range(len(dofs)) if i not in columns]
            model.add_mpc(1,[dofs[i][0] for i in ids],[dofs[i][1] for i in ids],eliminated[j,ids].tolist())
        validate_dependencies(model)
        after = relative_motion_audit(model)
        if after['constraint_rank'] <= before['constraint_rank']:
            model.mpcs[1] = model.mpcs[1][:old_count]
            continue
        all_motion,_ = rigid_patch_matrix([model.nodes[n].xyz for n in nodes],ref)
        rigid_residual = float(np.linalg.norm(eliminated@all_motion)/max(np.linalg.norm(eliminated),1.))
        require(rigid_residual <= 1e-9, 'Root MPCs restrict global rigid motion.')
        changes.append(dict(eid=r.eid, kind='ROOT_RELATIVE_ROTATION_MPC', element_type='MPC', mpc_sid=1,
            reference_grid=r.refgrid, component=' '.join(sorted(owners[r.refgrid])),parent_component='fuselage',
            support_nodes=' '.join(map(str,nodes)),rotation_support_nodes='',wing_triangle=triangle,
            wing_nodes=' '.join(map(str,wing)),body_nodes=' '.join(map(str,body)),
            condition_number=condition,rigid_motion_relative_residual=rigid_residual,
            radius_m=float(body_radius),wing_radius_m=float(wing_radius),equations=3,
            relative_rigid_motions_before=before['admissible_rigid_motions'], relative_rigid_motions_after=after['admissible_rigid_motions'],
            old_force_connection='UNCHANGED_123',moment_transfer='TRANSLATIONAL_FORCE_COUPLES_NO_DRILLING_DOF'))
        before_step = before; before = after
        if after['status'] == 'PASS':
            return changes,dict(before=before_step,after=after)
    require(before['status'] == 'PASS', f'Unresolved relative rigid motions: {before}.')
    return changes,dict(before=before,after=before)

def revise(before, roles):
    require(set(roles) == set(before.elements), 'Incomplete material roles.')
    require(not before.masses and not before.nsms and not before.nsmadds, 'Source already contains added mass.')
    model = copy.deepcopy(before)
    removed = [e for e in before.elements.values() if roles[e.eid][0] in REMOVED_ROLES]
    require(removed, 'No selected stiffness elements found.')
    model.elements = {eid: e for eid, e in model.elements.items() if roles[eid][0] not in REMOVED_ROLES}
    nodes = {n for e in model.elements.values() for n in e.node_ids}
    model.rigid_elements = {eid: r for eid, r in model.rigid_elements.items() if r.type == 'RBE3'
        and r.refgrid in nodes and {n for g in r.Gijs for n in g} <= nodes}
    require(all(not r.Gmi for r in model.rigid_elements.values()), 'UM RBE3 needs a separate dependency audit.')
    original_connection_count = len(model.rigid_elements)
    by_owner, skin = defaultdict(set), defaultdict(set)
    for e in before.elements.values():
        role, owners = roles[e.eid]
        for owner in owners:
            if role == 'skin_shell':
                skin[owner].update(e.node_ids)
            elif e.eid in model.elements:
                by_owner[owner].update(e.node_ids)
    next_id = max([*before.elements, *before.rigid_elements, *before.masses], default=0)+1
    next_grid = max(before.nodes, default=0)+1
    connections = []
    used_refs = {r.refgrid for r in model.rigid_elements.values()}
    for component, owner in CONTROL_PARENTS.items():
        if component not in skin:
            continue
        seam = skin[component]&skin[owner]
        require(seam, f'Original shared skin interface is missing: {component}.')
        seam_tree = cKDTree([before.nodes[n].xyz for n in sorted(seam)])
        local_parent = {n for n in by_owner[owner] if seam_tree.query(model.nodes[n].xyz)[0] <= .6}
        branch = LocalSupports(model, local_parent)
        candidates = sorted({r.refgrid for r in before.rigid_elements.values() if r.type == 'RBE3'
            and r.refgrid in by_owner[component] and r.refgrid not in used_refs
            and seam.intersection(n for g in r.Gijs for n in g)})
        require(candidates, f'No original locked interface reference for {component}.')
        # Only the closest skeleton reference row follows the old shared seam.
        # A coarse skin patch may also touch aft nodes; those remain free.
        ref_tree = cKDTree([model.nodes[n].xyz for n in candidates])
        distances, positions = ref_tree.query([before.nodes[n].xyz for n in sorted(seam)])
        require(float(max(distances)) <= .6, f'Seam-to-skeleton gap exceeds the original local interface: {component}.')
        candidates = sorted({candidates[int(i)] for i in positions})
        for ref in candidates:
            support, rotations, condition, residual, radius = branch.select(ref, maximum_distance=.6)
            model.add_rbe3(next_id, ref, '123456', [1.]*(2 if rotations else 1),
                ['123', '456'] if rotations else ['123'], [support, rotations] if rotations else [support])
            connections.append(dict(eid=next_id, reference_grid=ref, component=component,
                parent_component=owner, support_nodes=' '.join(map(str, support)), rotation_support_nodes=' '.join(map(str, rotations)), kind='LOCKED_ORIGINAL_SKIN_SEAM',
                condition_number=condition, rigid_motion_relative_residual=residual, radius_m=radius))
            next_id += 1; used_refs.add(ref)
    root_changes, _ = close_root_moments(model, roles)
    connections += root_changes
    validate_dependencies(model)
    require(material_groups(model) == 1, 'Remaining skeleton is disconnected; no solver may start.')
    sources = {owner: LocalSupports(model, ids) for owner, ids in by_owner.items()}
    mass_rows, changes = [], defaultdict(lambda: dict(count=0, mass_kg=0.))
    for element in removed:
        role, owners = roles[element.eid]
        value, center, inertia = element_mass(before, element)
        owner = 'fuselage' if role != 'skin_shell' else owners[0]
        require(owner in sources, f'No retained material branch for mass owner {owner}.')
        ref = next_grid; next_grid += 1
        model.add_grid(ref, center)
        # CONM2 off-diagonal fields are products of inertia, not signed tensor entries.
        packed = [inertia[0, 0], -inertia[1, 0], inertia[1, 1], -inertia[2, 0], -inertia[2, 1], inertia[2, 2]]
        mass_id = next_id; next_id += 1
        # MSC bulk real fields cannot represent exponents below -38.
        # These subnormal cross terms are roundoff, not physical inertia changes.
        packed = [0. if abs(float(v)) < 1e-38 else float(v) for v in packed]
        model.add_conm2(mass_id, ref, value, cid=0, I=packed)
        support, rotations, condition, residual, radius = sources[owner].select(ref, for_mass=True)
        model.add_rbe3(next_id, ref, '123456', [1.]*(2 if rotations else 1),
                ['123', '456'] if rotations else ['123'], [support, rotations] if rotations else [support])
        mass_rows.append(dict(source_element=element.eid, role=role, owner=owner, mass_element=mass_id,
            mass_grid=ref, interpolation_element=next_id, mass_kg=value, x_m=center[0], y_m=center[1], z_m=center[2],
            support_nodes=' '.join(map(str, support)), rotation_support_nodes=' '.join(map(str, rotations)), condition_number=condition,
            rigid_motion_relative_residual=residual, radius_m=radius))
        changes[role]['count'] += 1; changes[role]['mass_kg'] += value
        next_id += 1
    active = nodes|{n for e in model.masses.values() for n in e.node_ids}
    for r in model.rigid_elements.values():
        active.add(r.refgrid); active.update(n for g in r.Gijs for n in g)
    model.nodes = {n: value for n, value in model.nodes.items() if n in active}
    validate_dependencies(model)
    check_protected(before, model, roles)
    return model, mass_rows, connections, [dict(role=k, **v) for k, v in sorted(changes.items())], original_connection_count


def check_protected(before, model, roles):
    expected = {eid for eid in before.elements if roles[eid][0] not in REMOVED_ROLES}
    require(set(model.elements) == expected, 'Unapproved material element change.')
    for eid in expected:
        old, new = before.elements[eid], model.elements[eid]
        require(same_fields(old.raw_fields(), new.raw_fields()), f'Retained element changed: {eid}.')
        for n in old.node_ids:
            require(same_fields(before.nodes[n].raw_fields(), model.nodes[n].raw_fields()), f'Retained coordinate changed: {n}.')
    for name in ('properties', 'materials'):
        old, new = getattr(before, name), getattr(model, name)
        require(set(old) == set(new) and all(same_fields(v.raw_fields(), new[k].raw_fields()) for k, v in old.items()),
                f'Protected {name} changed.')
    require(not any((model.spcs, model.spcadds, model.mpcadds, model.suport, model.suport1,
                     model.loads, model.load_combinations, model.trims, model.caeros)), 'Unexpected analysis constraint/load.')
    require(not (model.elements.keys() & model.masses.keys() or model.elements.keys() & model.rigid_elements.keys()
                 or model.masses.keys() & model.rigid_elements.keys()), 'Element ID collision.')
    validate_dependencies(model)
    require(not model.mpcs or (set(model.mpcs) == {1} and all(str(c) in ('1','2','3') for e in model.mpcs[1] for c in e.components)),
            'Only internal translational root-moment MPCs are allowed.')
    require(material_groups(model) == 1, 'Skeleton stiffness path is disconnected.')
    require(relative_motion_audit(model)['status'] == 'PASS', 'Relative component mechanisms remain.')
    for r in model.rigid_elements.values():
        require(r.refgrid in model.nodes and all(n in model.nodes for g in r.Gijs for n in g), 'Missing connection GRID.')


def mass_conservation(before, after):
    rows = []
    for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
        a, b = np.asarray(before[key]), np.asarray(after[key])
        error = float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-12))
        rows.append(dict(check=key, relative_difference=error, limit=1e-8,
                         status='PASS' if np.isfinite(error) and error <= 1e-8 else 'FAIL'))
    require(all(r['status'] == 'PASS' for r in rows), 'Mass/CG/full inertia conservation failed.')
    return rows
