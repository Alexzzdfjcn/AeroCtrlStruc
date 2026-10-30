"""Geometry-weighted concept mass budget on the protected physical structure."""

import copy
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyNastran.bdf.bdf import BDF
from shapely.geometry import Polygon

from Nastran.beam_plate_geometry import material_mass, footprint, require, rotary_tensor
from Nastran.beam_plate_physical_geometry import PhysicalBuilder, physical_precheck
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.equivalent_plate_material import Moments, add_mass_tensor
from Nastran.equivalent_plate_structure import dependency_check
from Nastran.structure_sections import beam_axes


def settings(config):
    options = config.beam_plate_concept_sol103
    root = config.output_dir_path.resolve()
    source = (config.base_dir/options['source_result_dir']).resolve()
    require(root.name == 'MA37_beam_plate_physical_mass_sol103' and
            source.name == 'MA37_beam_plate_physical_sol103' and root.parent == source.parent,
            'Use the independent fixed 90t mass directory beside the physical source.')
    require(config.unit_system == 'SI' and not config.mass_cases and not config.active_mass_case,
            'Use the explicit SI concept mass budget, not a historical mass case.')
    require(options['normal_modes'] == 50 and options['modal_shift_scale_hz'] == 8. and
            options['aircraft_mass']['total_mass_kg'] == 90000. and
            options['aircraft_mass']['distribution'] == 'available_volume', 'Keep the approved 90t / 50 MASS settings.')
    require('sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,
            'Native mapio=no/report/timing options are required.')
    return dict(options, root=root, source=source)


def covariance_inertia(covariance, mass):
    return mass*(np.trace(covariance)*np.eye(3)-covariance)


def polygon_moments(polygon):
    """Area, centroid and central second moment per unit area, including holes."""
    if polygon.is_empty:
        return 0., np.zeros(2), np.zeros((2, 2))
    if polygon.geom_type == 'MultiPolygon':
        pieces = [polygon_moments(p) for p in polygon.geoms]
        area = sum(a for a, _, _ in pieces)
        center = sum(a*c for a, c, _ in pieces)/area
        covariance = sum(a*(q+np.outer(c-center, c-center)) for a, c, q in pieces)/area
        return area, center, covariance
    require(polygon.geom_type == 'Polygon' and polygon.is_valid, 'Invalid mass envelope polygon.')
    area = 0.; first = np.zeros(2); second = np.zeros((2, 2))
    for index, ring in enumerate([polygon.exterior, *polygon.interiors]):
        p = np.asarray(ring.coords)[:-1]; q = np.roll(p, -1, axis=0)
        cross = p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]
        sign = (1. if index == 0 else -1.)*np.sign(cross.sum())
        cross *= sign
        area += cross.sum()/2
        first += np.sum(cross[:, None]*(p+q), axis=0)/6
        second[0, 0] += np.sum(cross*(p[:, 0]**2+p[:, 0]*q[:, 0]+q[:, 0]**2))/12
        second[1, 1] += np.sum(cross*(p[:, 1]**2+p[:, 1]*q[:, 1]+q[:, 1]**2))/12
        second[0, 1] += np.sum(cross*(2*p[:, 0]*p[:, 1]+p[:, 0]*q[:, 1]+q[:, 0]*p[:, 1]+2*q[:, 0]*q[:, 1]))/24
    require(area > 0, 'Empty or reversed mass envelope.')
    center = first/area; second[1, 0] = second[0, 1]
    covariance = second/area-np.outer(center, center)
    require(np.linalg.eigvalsh(covariance).min() > -1e-10, 'Indefinite envelope covariance.')
    return float(area), center, covariance


def plate_volume(model, element, height, body_projection):
    points = np.array([model.nodes[n].xyz for n in element.node_ids])
    normal = np.cross(points[1]-points[0], points[2]-points[0]); normal /= np.linalg.norm(normal)
    require(abs(normal[2]) > 1e-6, 'A vertical surface needs a separate envelope definition.')
    clipped = Polygon(points[:, :2]).difference(body_projection)
    area, xy, cov = polygon_moments(clipped)
    if area <= 1e-12:
        return None
    lift = np.array([[1., 0.], [0., 1.], [-normal[0]/normal[2], -normal[1]/normal[2]]])
    center = points[0]+lift@(xy-points[0, :2])
    covariance = lift@cov@lift.T+height**2*np.outer(normal, normal)/12
    return area/abs(normal[2])*height, center, covariance


def body_area_profile(builder, x):
    """Filled-area mass shape uses the same closed frames as the stiffness beam."""
    profiles = builder.frame_profiles; stations = [p[0] for p in profiles]
    if stations[0] <= x <= stations[-1]:
        values = [polygon_moments(Polygon(p[2])) for p in profiles]
        center = np.array([np.interp(x, stations, [p[1][k] for p in values]) for k in range(2)])
        covariance = np.array([[np.interp(x, stations, [p[2][i, j] for p in values]) for j in range(2)] for i in range(2)])
        return center, covariance
    outline = np.asarray(profiles[0 if x < stations[0] else -1][2])
    triangles = builder.triangles['body']; points = []
    for tri in triangles[(triangles[:, :, 0].min(1) < x)&(triangles[:, :, 0].max(1) > x)]:
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            if (a[0]-x)*(b[0]-x) < 0:
                points.append((a+(b-a)*(x-a[0])/(b[0]-a[0]))[1:])
    require(points, 'No body end envelope for lumped mass.')
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    scaled = low+(outline-outline.min(0))/np.ptp(outline, axis=0)*(high-low)
    _, center, covariance = polygon_moments(Polygon(scaled))
    return center, covariance


def beam_material(model, element):
    single = SimpleNamespace(elements={element.eid: element}, nodes=model.nodes,
        properties=model.properties, materials=model.materials)
    p = material_mass(single)
    return p['mass_kg'], np.array(p['cg_m']), np.array(p['inertia_cg_kg_m2'])


def total_mass(model):
    # material_mass already includes complete physical beam section moments;
    # the known zero-mass rho-I implementation cards must not be added again.
    material = material_mass(model); total = Moments()
    total.add(material['mass_kg'], material['cg_m'], material['inertia_cg_kg_m2'])
    for card in model.masses.values():
        if card.mass > 0:
            require(np.linalg.norm(card.X) == 0, 'Mass CG must be the actual GRID position.')
            total.add(card.mass, model.nodes[card.nid].xyz, rotary_tensor(card, model))
    return dict(total.properties(), material_mass_kg=material['mass_kg'],
        concentrated_mass_kg=sum(c.mass for c in model.masses.values()))


def interpolation_check(model, reference, support, components):
    """Six-motion rank and reproduction for mass-only RBE3 supports."""
    points = np.array([model.nodes[n].xyz for n in support]); origin = model.nodes[reference].xyz
    design, scale = rigid_patch_matrix(points, origin)
    if components == '123456':
        design = np.vstack([np.vstack((design[3*i:3*i+3], np.column_stack((np.zeros((3, 3)), np.eye(3)))))
                            for i in range(len(support))])
    singular = np.linalg.svd(design, compute_uv=False)
    require(len(singular) == 6 and singular[-1] > 1e-10*singular[0], 'Mass RBE3 cannot reproduce six rigid motions.')
    residual = float(np.linalg.norm(np.linalg.pinv(design)@design-np.eye(6))/np.sqrt(6))
    require(residual < 1e-9, 'Mass interpolation rigid-motion error.')
    return dict(rank=6, condition_number=float(singular[0]/singular[-1]), rigid_motion_residual=residual)


class LumpedBuilder:
    def __init__(self, source):
        summary = json.loads((source/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        require(summary['native_status'] == summary['numerical_status'] == 'PASS', 'Physical source is not accepted.')
        geometry_source = Path(summary['source_structure']).parent
        self.geometry_source = geometry_source
        geometry = PhysicalBuilder(geometry_source, summary['physical_design'], .3); geometry.build()
        model = BDF(debug=False); model.read_bdf(str(source/'structure.bdf'), punch=True, validate=False)
        require(set(model.nodes) == set(geometry.model.nodes) and set(model.elements) == set(geometry.model.elements) and
                all(np.allclose(model.nodes[n].xyz, geometry.model.nodes[n].xyz, rtol=0, atol=1e-7) for n in model.nodes) and
                all(model.elements[e].node_ids == geometry.model.elements[e].node_ids for e in model.elements),
                'Source geometry metadata no longer matches the adopted physical BDF.')
        self.__dict__.update(geometry.__dict__); self.geometry_source = geometry_source
        self.model = model; self.source_model = copy.deepcopy(model)
        self.source_precheck = physical_precheck(self)
        self.original_grids = set(model.nodes); self.mass_groups = []; self.mass_connections = []
        self.original_mass = material_mass(model)
        self.model_label = '90 t概念质量：薄板—箱梁—分段机身梁（承力RBE2保留）'

    def build_mass(self, target):
        model = self.model
        body_projection = footprint(self.triangles['body'])
        additions = []; known = {}; volumes = defaultdict(float)
        for section in self.sections:
            if section['component'] != 'body':
                continue
            eid = section['element_id']; element = model.elements[eid]
            known[eid] = beam_material(model, element)
            p = np.array([model.nodes[n].xyz for n in element.node_ids]); vector = p[1]-p[0]
            yz, cov2 = body_area_profile(self, float(p[:, 0].mean()))
            center = np.r_[p[:, 0].mean(), yz]
            covariance = np.zeros((3, 3)); covariance[1:, 1:] = cov2
            covariance += np.outer(vector, vector)/12
            volume = section['enclosed_area_m2']*np.linalg.norm(vector)
            additions.append((eid, 'body', volume, center, covariance, element.node_ids, '123456'))
            volumes['body'] += volume
        for eid, element in model.elements.items():
            role, component = self.roles[eid]
            if role != 'single_layer_plate' or component in ('main_carrythrough', 'tail_carrythrough'):
                continue
            height = self.design['spar_sections'][self.family(component)]['available_height_m']
            value = plate_volume(model, element, height, body_projection)
            if value is not None:
                volume, center, covariance = value
                additions.append((eid, component, volume, center, covariance, element.node_ids, '123'))
                volumes[component] += volume
        require(volumes['body'] > 0 and len(volumes) == 10, 'Incomplete available-volume component coverage.')
        residual = target-self.original_mass['mass_kg']; density = residual/sum(volumes.values())
        require(residual > 0 and np.isfinite(density), 'Target mass does not exceed the known structural material mass.')
        model.uncross_reference()
        original_material = model.materials[1]
        model.add_mat1(2, original_material.e, original_material.g, original_material.nu, rho=0.)
        body_nodes = set()
        for eid in known:
            e = model.elements[eid]; model.properties[e.pid].mid = 2; body_nodes.update(e.node_ids)
        for mid, card in list(model.masses.items()):
            if card.nid in body_nodes:
                require(card.mass == 0, 'Unexpected source positive mass on body.')
                del model.masses[mid]
                if card.cid:
                    del model.coords[card.cid]
        next_grid = max(model.nodes)+1; next_eid = max([*model.elements, *model.masses, *model.rigid_elements])+1
        expected = Moments()
        wing = material_mass(self.source_model)
        expected.add(wing['mass_kg'], wing['cg_m'], wing['inertia_cg_kg_m2'])
        for eid, comp, volume, center, covariance, support, components in additions:
            mass = volume*density; inertia = covariance_inertia(covariance, mass)
            expected.add(mass, center, inertia)
            group = Moments(); group.add(mass, center, inertia)
            structural = 0.
            if eid in known:
                value, point, tensor = known[eid]; group.add(value, point, tensor); structural = value
            combined = group.properties(); point = combined['cg_m']; tensor = np.array(combined['inertia_cg_kg_m2'])
            nid, mid, rid = next_grid, next_eid, next_eid+1
            next_grid += 1; next_eid += 2
            model.add_grid(nid, point)
            add_mass_tensor(model, mid, nid, combined['mass_kg'], tensor)
            model.masses[mid].comment = 'Concept mass: current body material transfer plus available-volume residual budget'
            model.add_rbe3(rid, nid, '123456', [1.], [components], [list(support)])
            check = interpolation_check(model, nid, support, components)
            self.mass_connections.append(dict(element_id=rid, reference_grid=nid, support_grids=list(support),
                components=components, component=comp, source_element=eid, **check))
            self.mass_groups.append(dict(mass_element=mid, grid=nid, component=comp, source_element=eid,
                available_volume_m3=volume, added_mass_kg=mass, transferred_material_mass_kg=structural,
                mass_kg=combined['mass_kg'], cg_m=point, inertia_cg_kg_m2=combined['inertia_cg_kg_m2']))
        # Retained source cards were already validated natively. Validate new
        # diagonal principal-axis CONM2 cards; use rotary_tensor below for the
        # retained signed products (pyNastran's generic validator reverses them).
        for g in self.mass_groups:
            model.masses[g['mass_element']].validate()
            model.nodes[g['grid']].validate()
        for r in self.mass_connections: model.rigid_elements[r['element_id']].validate()
        model.cross_reference()
        self.expected_mass = expected.properties()
        self.budget = dict(total_mass_kg=target, source_material_mass_kg=self.original_mass['mass_kg'],
            added_mass_kg=residual, available_volume_m3=dict(volumes), equivalent_bulk_density_kg_m3=density)
        self.precheck()
        return model

    family = staticmethod(PhysicalBuilder.family)
    spar_node = staticmethod(PhysicalBuilder.spar_node)

    def precheck(self):
        model, before = self.model, self.source_model
        require(set(model.elements) == set(before.elements) and self.original_grids.issubset(model.nodes),
                'Mass revision changed structural element coverage.')
        for n in self.original_grids:
            require(np.array_equal(model.nodes[n].xyz, before.nodes[n].xyz), 'A structural GRID moved.')
        for eid, e in before.elements.items():
            require(model.elements[eid].raw_fields() == e.raw_fields(), 'A stiffness element changed.')
        for pid, p in before.properties.items():
            after = copy.deepcopy(model.properties[pid]); after.uncross_reference()
            if p.type == 'PBEAM' and self.roles[next(e for e in before.elements if before.elements[e].pid == pid)][1] == 'body':
                after.mid = p.mid
            require(after.raw_fields() == p.raw_fields(), 'A plate/beam stiffness property changed.')
        require(all(model.rigid_elements[e].raw_fields() == r.raw_fields() for e, r in before.rigid_elements.items()),
                'An original load-bearing connection changed.')
        require(set(model.materials) == {1, 2} and model.materials[2].rho == 0 and
                np.allclose(model.materials[1].raw_fields()[2:], before.materials[1].raw_fields()[2:], rtol=1e-12, atol=0) and
                all(np.isclose(getattr(model.materials[2], k), getattr(before.materials[1], k), rtol=1e-12, atol=0)
                    for k in ('e', 'g', 'nu')),
                'Unexpected stiffness material or density change.')
        require(not (model.loads or model.spcs or model.mpcs or model.suport or model.suport1 or model.caeros or model.trims),
                'The mass concept must remain unloaded and free-free.')
        references = {r['reference_grid'] for r in self.mass_connections}
        require(set(model.nodes)-self.original_grids == references and
                all(set(r['support_grids']) <= self.original_grids for r in self.mass_connections),
                'Mass interpolation contains an unsupported node or dependency chain.')
        interpolation = []
        for row in self.mass_connections:
            card = model.rigid_elements[row['element_id']]
            require(card.type == 'RBE3' and card.refgrid == row['reference_grid'] and str(card.refc) == '123456' and
                    card.Gijs == [row['support_grids']] and list(map(str, card.comps)) == [row['components']],
                    'Mass RBE3 changed during writing.')
            interpolation.append(interpolation_check(model, card.refgrid, row['support_grids'], row['components']))
        for card in model.masses.values():
            require(card.mass >= 0 and np.linalg.eigvalsh(rotary_tensor(card, model)).min() >= -1e-8,
                    'Invalid concentrated mass tensor.')
        actual = total_mass(model)
        errors = {k: float(np.linalg.norm(np.array(actual[k])-self.expected_mass[k])/max(np.linalg.norm(self.expected_mass[k]), 1.))
                  for k in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')}
        require(max(errors.values()) < 1e-8, '90t mass moments changed during mapping or writing.')
        require(abs(actual['mass_kg']-90000.)/90000. < 1e-8, '90t mass budget does not close.')
        dependency = dependency_check(model)
        return dict(status='PASS', stiffness_preservation='PASS', source_rigid_motion=self.source_precheck['rigid_motion'],
            mass_interpolation_rank=6, admissible_global_rigid_motions=6, dependency=dependency,
            maximum_mass_interpolation_condition=max(r['condition_number'] for r in interpolation),
            maximum_mass_rigid_motion_residual=max(r['rigid_motion_residual'] for r in interpolation),
            mass_moment_errors=errors, mass_groups=len(self.mass_groups), original_grids=len(self.original_grids),
            grids=len(model.nodes), material_elements=len(model.elements), positive_CONM2=sum(c.mass > 0 for c in model.masses.values()))
