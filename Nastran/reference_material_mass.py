"""Positive per-material-element mass on locked, mapped finite-element geometry.

RHO is disabled only in the solver representation. Physical density remains in
its reference configuration; NSM(ELEMENT) carries each reference material mass
exactly once. Zero-translational-mass CONM2 cards retain intrinsic section inertia.
"""

from collections import defaultdict
import numpy as np
from Nastran.structure_sections import beam_axes

NSM_ID = 19103


def element_geometry(model, element):
    prop = model.properties[element.pid]
    points = np.array([model.nodes[n].xyz for n in element.node_ids])
    if element.type == 'CTRIA3':
        normal = np.cross(points[1]-points[0], points[2]-points[0])
        measure = np.linalg.norm(normal)/2
        if measure <= 0:
            raise ValueError('Collapsed material triangle: '+str(element.eid))
        normal /= 2*measure
        intrinsic = float(prop.t)**2*np.outer(normal, normal)/12
        total = points.sum(axis=0)
        second = (points.T@points+np.outer(total, total))/12
    elif element.type == 'CBEAM':
        if np.any(element.wa) or np.any(element.wb):
            raise ValueError('Reference NSM mapping requires zero beam centroid offsets.')
        measure = np.linalg.norm(points[1]-points[0])
        if measure <= 0:
            raise ValueError('Collapsed material beam: '+str(element.eid))
        x, y, z = beam_axes(points[0], points[1], element.x)
        area = float(prop.A[0])
        intrinsic = float(prop.i1[0])/area*np.outer(y, y)+float(prop.i2[0])/area*np.outer(z, z)
        a, b = points
        second = (np.outer(a, a)+np.outer(b, b))/3+(np.outer(a, b)+np.outer(b, a))/6
    else:
        raise ValueError('Unsupported reference material element: '+element.type)
    return float(measure), points.mean(axis=0), second+intrinsic, intrinsic


def reference_element_masses(model):
    if model.masses or model.nsms:
        raise ValueError('Reference material geometry must not contain added mass.')
    masses = {}
    for eid, e in model.elements.items():
        prop = model.properties[e.pid]
        measure, _, _, _ = element_geometry(model, e)
        if e.type == 'CTRIA3':
            rho = model.materials[prop.mid1].rho
            mass = float(rho)*float(prop.t)*measure
            extra = float(prop.nsm)
        else:
            rho = model.materials[prop.mid].rho
            mass = float(rho)*float(prop.A[0])*measure
            extra = max(abs(np.asarray(prop.nsm)))
        if not np.isfinite(mass) or mass <= 0 or extra != 0:
            raise ValueError('Reference material mass must be positive and counted once.')
        masses[eid] = mass
    return masses


def mass_moments(model, masses):
    total = 0.; first = np.zeros(3); second = np.zeros((3, 3))
    by_pid = defaultdict(float)
    for eid, mass in masses.items():
        e = model.elements[eid]
        _, center, raw_second, _ = element_geometry(model, e)
        total += mass
        first += mass*center
        second += mass*raw_second
        by_pid[e.pid] += mass
    cg = first/total
    inertia = np.trace(second)*np.eye(3)-second-total*(np.dot(cg, cg)*np.eye(3)-np.outer(cg, cg))
    return dict(mass_kg=float(total), cg_m=cg.tolist(), inertia_cg_kg_m2=inertia.tolist(),
                property_mass_kg=dict(by_pid), integration_method='FIXED_REFERENCE_MATERIAL_ELEMENT_MASSES')


def intrinsic_section_inertias(model,masses):
    inertias = defaultdict(lambda: np.zeros((3,3)))
    for eid,mass in masses.items():
        e=model.elements[eid];intrinsic=element_geometry(model,e)[3]
        tensor=mass*(np.trace(intrinsic)*np.eye(3)-intrinsic)/len(e.node_ids)
        for n in e.node_ids:inertias[n]+=tensor
    return inertias


def inertia_card_values(tensor):
    return [tensor[0,0],-tensor[0,1],tensor[1,1],-tensor[0,2],-tensor[1,2],tensor[2,2]]


def assign_reference_mass(model, masses):
    if set(masses) != set(model.elements) or model.masses or model.nsms:
        raise ValueError('Mapped hardware identities differ or already contain a mass representation.')
    inertias = intrinsic_section_inertias(model,masses)
    for eid,mass in masses.items():
        measure = element_geometry(model,model.elements[eid])[0]
        model.add_nsm(NSM_ID,'ELEMENT',eid,mass/measure)
    for material in model.materials.values():
        material.rho = 0.
    next_id = max(set(model.elements) | set(model.rigid_elements))+1
    for n, tensor in sorted(inertias.items()):
        # Nastran stores products of inertia, opposite to off-diagonal tensor entries.
        values = inertia_card_values(tensor)
        model.add_conm2(next_id, n, 0., cid=0, I=values)
        next_id += 1
    model.add_param('COUPMASS', [1])
    model.add_param('GRDPNT', [0])
    model.case_control_deck.subcases[0].add('NSM', NSM_ID, [], 'STRESS-type')
    return check_reference_mass(model, masses)


def check_reference_mass(model, masses):
    if set(masses) != set(model.elements) or any(m.rho != 0 for m in model.materials.values()):
        raise ValueError('Reference mass requires matching material IDs and no repeated RHO mass.')
    cards = model.nsms.get(NSM_ID, [])
    if len(cards) != len(masses) or set(model.nsms) != {NSM_ID}:
        raise ValueError('Reference material mass selection is incomplete.')
    selected = model.case_control_deck.subcases[0].get_parameter('NSM')[0]
    if selected != NSM_ID:
        raise ValueError('Case Control does not select the reference material mass.')
    seen, maximum = set(), 0.
    for card in cards:
        if card.type != 'NSM' or card.nsm_type != 'ELEMENT' or card.id in seen or card.id not in masses:
            raise ValueError('Reference material mass is duplicated or attached to the wrong entity.')
        seen.add(card.id)
        measure, _, _, _ = element_geometry(model, model.elements[card.id])
        error = abs(card.value*measure/masses[card.id]-1)
        maximum = max(maximum, error)
        if not np.isfinite(error) or error > 1e-10 or card.value <= 0:
            raise ValueError('Reference element mass was not conserved: '+str(card.id))
    expected_nodes = {n for e in model.elements.values() for n in e.node_ids}
    actual_nodes = [card.nid for card in model.masses.values()]
    if set(actual_nodes) != expected_nodes or len(actual_nodes) != len(expected_nodes):
        raise ValueError('Intrinsic material section inertia is incomplete or duplicated.')
    expected_inertia = intrinsic_section_inertias(model,masses)
    for card in model.masses.values():
        tensor = np.array([[card.I[0], -card.I[1], -card.I[3]],
                           [-card.I[1], card.I[2], -card.I[4]],
                           [-card.I[3], -card.I[4], card.I[5]]])
        if card.type != 'CONM2' or card.mass != 0 or card.cid != 0 or np.any(card.X) or not np.isfinite(tensor).all() or np.linalg.eigvalsh(tensor).min() < -1e-12:
            raise ValueError('Invalid intrinsic material-inertia representation.')
        expected = expected_inertia[card.nid]
        if np.linalg.norm(tensor-expected) > 1e-8*np.linalg.norm(expected)+1e-20:
            raise ValueError('Intrinsic material section inertia does not match its reference element masses.')
    return dict(status='PASS', material_elements=len(masses),
                maximum_element_mass_relative_error=maximum,
                intrinsic_inertia_cards=len(model.masses), mass_properties=mass_moments(model, masses))
