"""Single midsurface generalized plates and independently transferred material mass."""

import csv
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree
from shapely import set_precision
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points, unary_union
from shapely.strtree import STRtree

from Nastran.beam_plate_geometry import Builder, interval, require, samples
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.equivalent_plate_material import (Moments, add_generalized_shell,
    add_mass_tensor, material_energy, source_moments, plane_stress, span_fragment)
from Nastran.skinless_model import element_mass, material_groups, relative_motion_audit
from Nastran.wingbox_section_theory import cut_segments, connect_reference_walls, integrate_section


SURFACES = ('l_wing', 'r_wing', 'l_m_wing', 'r_m_wing', 'l_tail', 'r_tail',
            'l_aileron', 'r_aileron', 'elev')


def grouped_stations(values, spacing=.01):
    result = []
    for value in sorted(values):
        if not result or value-result[-1] >= spacing:
            result.append(float(value))
    return result


class EquivalentBuilder(Builder):
    def __init__(self, source, spacing=.3):
        super().__init__(source, spacing)
        with (source/'results_analysis/revised_element_roles.csv').open(encoding='utf-8-sig') as stream:
            self.source_roles = {int(r['element_id']): (r['role'], r['owner_components'].split())
                                 for r in csv.DictReader(stream)}
        self.source_total = source_moments(self.original)
        self.source_data = {eid: element_mass(self.original, e) for eid, e in self.original.elements.items()}
        self.actual_carry = {}
        self.carry_planes = {}
        self.carry_surfaces = {}
        for component, role in (('main_carrythrough', 'internal_wing_root_carrythrough_web'),
                                ('tail_carrythrough', 'internal_horizontal_tail_root_carrythrough_web')):
            elements = [e for eid, e in self.original.elements.items() if self.source_roles[eid][0] == role]
            points = np.vstack([[self.original.nodes[n].xyz for n in e.node_ids] for e in elements])
            poly = unary_union([Polygon([self.original.nodes[n].xyz[:2] for n in e.node_ids]) for e in elements])
            require(poly.geom_type == 'Polygon' and not poly.interiors, 'Ambiguous actual carrythrough footprint.')
            self.actual_carry[component] = poly
            coef = np.linalg.lstsq(np.column_stack((points[:, :2], np.ones(len(points)))), points[:, 2], rcond=None)[0]
            self.carry_planes[component] = coef
            triangles = np.array([[self.original.nodes[n].xyz for n in e.node_ids] for e in elements])
            self.carry_surfaces[component] = (triangles, STRtree([Polygon(p[:, :2]) for p in triangles]),
                self.original.properties[elements[0].pid].t)
        self.regions, self.element_region, self.mass_groups = {}, {}, {}
        self.assignment, self.parameter_rows, self.mass_rows = [], [], []
        self.material_source_ids = defaultdict(list)
        self.body_nodes, self.body_stations = [], []
        self.body_sections = []
        self.owner_cache = {}

    def prepare_panels(self):
        self.panels = []
        super().prepare_panels()
        for panel in self.panels:
            names = ('l_wing', 'r_wing') if panel['name'] == 'main' else (
                ('l_tail', 'r_tail') if panel['name'] == 'tails' else (panel['name'],))
            ribs = []
            for eid, (role, owners) in self.source_roles.items():
                if 'rib_panel' not in role or not set(names).intersection(owners):
                    continue
                p = np.array([self.original.nodes[n].xyz for n in self.original.elements[eid].node_ids])
                if np.ptp(p[:, 1]) < 1e-4:
                    ribs.append(round(float(p[:, 1].mean()), 4))
            if ribs:
                panel['ribs'] = grouped_stations(ribs)
                lo, hi = panel['polygon'].bounds[1::2]
                ys = [lo, hi, *panel['ribs'], *(p[1] for p in panel['polygon'].exterior.coords)]
                panel['ys'] = samples([y for y in ys if lo <= y <= hi], self.spacing)

    def element(self, ids, pid, component, role='single_layer_plate'):
        if component not in self.actual_carry:
            return super().element(ids, pid, component, 'generalized_plate')
        # Carry plates are meshed from their complete source footprint below,
        # rather than clipped to the smaller aerodynamic root-to-root rectangle.

    def remesh_carrythrough(self):
        import triangle
        self.mesh_cleanup = []
        for comp, source in self.actual_carry.items():
            poly = set_precision(source, 1e-4).simplify(1e-4, preserve_topology=True)
            require(poly.geom_type == 'Polygon' and not poly.interiors and source.hausdorff_distance(poly) < 2e-4,
                    'Carrythrough boundary cleanup changed physical topology: '+comp)
            vertices = np.array(poly.exterior.coords[:-1])
            mesh = triangle.triangulate(dict(vertices=vertices,
                segments=np.array([[i, (i+1)%len(vertices)] for i in range(len(vertices))])),
                f'pq25a{.5*self.spacing**2:.12g}')
            points = mesh['vertices']
            nodes = [self.node([x, y, self.carry_z(comp, x, y)]) for x, y in points]
            projected_area = sum(Polygon(points[indices]).area for indices in mesh['triangles'])
            coverage_error = abs(projected_area-source.area)/source.area
            require(coverage_error < 1e-3, f'Full carrythrough footprint coverage differs: {comp}, {coverage_error:g}.')
            start = len(self.model.elements)
            for indices in mesh['triangles']:
                super().element([nodes[i] for i in indices], 11 if comp == 'main_carrythrough' else 12,
                                comp, 'actual_carrythrough_generalized_plate')
            area = 0.
            for eid, element in self.model.elements.items():
                if eid > start:
                    p = np.array([self.model.nodes[n].xyz for n in element.node_ids])
                    area += np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0]))/2
            tri = self.carry_surfaces[comp][0]
            original_area = float(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).sum()/2)
            difference = abs(area-original_area)/original_area
            self.mesh_cleanup.append(dict(component=comp, meshing='CONSTRAINED_SOURCE_FOOTPRINT',
                boundary_hausdorff_m=source.hausdorff_distance(poly), source_area_m2=original_area,
                mesh_area_m2=area, relative_area_difference=difference,
                source_projected_area_m2=source.area, mesh_projected_area_m2=projected_area,
                projected_coverage_relative_error=coverage_error,
                source_triangles=len(tri), mesh_triangles=len(mesh['triangles'])))

    def carry_z(self, component, x, y):
        triangles, tree, _ = self.carry_surfaces[component]
        point = Point(x, y)
        if not self.actual_carry[component].covers(point):
            projected = nearest_points(point, self.actual_carry[component])[1]
            require(point.distance(projected) < 2e-4, 'Carrythrough mesh left its actual boundary.')
            x, y = projected.x, projected.y
        hits = tree.query(Point(x, y).buffer(2e-7))
        values = []
        for i in hits:
            p = triangles[i]
            T = np.column_stack((p[1, :2]-p[0, :2], p[2, :2]-p[0, :2]))
            if abs(np.linalg.det(T)) < 1e-16:
                continue
            a, b = np.linalg.solve(T, np.array([x, y])-p[0, :2])
            if min(a, b, 1-a-b) >= -2e-5:
                values.append(float(p[0, 2]+a*(p[1, 2]-p[0, 2])+b*(p[2, 2]-p[0, 2])))
        require(bool(values) and np.ptp(values) < 1e-4, 'Unresolved nonplanar carrythrough surface point.')
        return float(np.mean(values))

    def frame(self, component):
        if component in self.actual_carry:
            a, b, _ = self.carry_planes[component]
            n = np.array([-a, -b, 1.]); n /= np.linalg.norm(n)
        elif component in ('l_tail', 'r_tail'):
            rows = self.layout[component]
            slope = np.polyfit([float(r['lateral']) for r in rows], [float(r['vertical']) for r in rows], 1)[0]
            n = np.array([0., -slope, 1.]); n /= np.linalg.norm(n)
        else:
            n = np.array([0., 0., 1.])
        x = np.array([1., 0., 0.]); x -= (x@n)*n; x /= np.linalg.norm(x)
        return np.column_stack((x, np.cross(n, x), n))

    def create_regions(self):
        self.component_elements = defaultdict(list)
        for eid, (_, comp) in self.roles.items():
            self.component_elements[comp].append(eid)
        self.component_bounds = {}
        for comp, ids in self.component_elements.items():
            pts = np.vstack([[self.model.nodes[n].xyz for n in self.model.elements[eid].node_ids] for eid in ids])
            lo, hi = pts[:, 1].min(), pts[:, 1].max()
            ribs = []
            for panel in self.panels:
                names = (('l_wing', 'r_wing') if panel['name'] == 'main' else
                         ('l_tail', 'r_tail') if panel['name'] == 'tails' else (panel['name'],))
                if comp in names:
                    ribs.extend(y for y in panel['ribs'] if lo+.01 < y < hi-.01)
            cuts = grouped_stations([lo, *ribs, hi]) if comp not in self.actual_carry else [lo, hi]
            if hi-cuts[-1] > 1e-8:
                cuts.append(hi)
            self.component_bounds[comp] = cuts
            if comp in self.actual_carry:
                for eid in ids:
                    rid = 1001+len(self.regions)
                    e = self.model.elements[eid]
                    points = np.array([self.model.nodes[n].xyz for n in e.node_ids])
                    normal = np.cross(points[1]-points[0], points[2]-points[0]); normal /= np.linalg.norm(normal)
                    if normal[2] < 0:
                        normal *= -1
                    xaxis = np.array([1., 0., 0.]); xaxis -= (xaxis@normal)*normal
                    if np.linalg.norm(xaxis) < .1:
                        xaxis = np.array([0., 1., 0.]); xaxis -= (xaxis@normal)*normal
                    xaxis /= np.linalg.norm(xaxis)
                    frame = np.column_stack((xaxis, np.cross(normal, xaxis), normal))
                    self.regions[rid] = dict(id=rid, component=comp, lo=points[:, 1].min(), hi=points[:, 1].max(),
                        frame=frame, origin=self.centroid(eid), area=e.Area(), H=np.zeros((8, 8)),
                        mass=Moments(), elements=[eid], source_ids=set())
                    self.element_region[eid] = rid
                continue
            for a, b in zip(cuts[:-1], cuts[1:]):
                rid = 1001+len(self.regions)
                current = [eid for eid in ids if a-1e-8 <= self.centroid(eid)[1] <= b+1e-8]
                if not current:
                    continue
                # Assign shared mesh-boundary cells once, using their centroid.
                current = [eid for eid in current if eid not in self.element_region]
                if not current:
                    continue
                area = sum(self.model.elements[eid].Area() for eid in current)
                origin = sum(self.model.elements[eid].Area()*self.centroid(eid) for eid in current)/area
                self.regions[rid] = dict(id=rid, component=comp, lo=a, hi=b, frame=self.frame(comp),
                    origin=origin, area=area, H=np.zeros((8, 8)), mass=Moments(), elements=current, source_ids=set())
                for eid in current:
                    self.element_region[eid] = rid
            require(all(eid in self.element_region for eid in ids), 'Unassigned midsurface material cell.')
        self.trees = {c: cKDTree([self.centroid(eid)[:2] for eid in ids]) for c, ids in self.component_elements.items()}

    def centroid(self, eid):
        return np.mean([self.model.nodes[n].xyz for n in self.model.elements[eid].node_ids], axis=0)

    def owner(self, eid):
        if eid in self.owner_cache:
            return self.owner_cache[eid]
        result = self._owner(eid)
        self.owner_cache[eid] = result
        return result

    def _owner(self, eid):
        role, owners = self.source_roles[eid]
        if role.startswith('internal_fuselage_') or (role == 'skin_shell' and owners == ['fuselage']):
            return 'body'
        if role == 'internal_wing_root_carrythrough_web':
            return 'main_carrythrough'
        if role.startswith('internal_horizontal_tail_root_carrythrough_'):
            return 'tail_carrythrough'
        choices = [n for n in owners if n in SURFACES]
        if not choices and role == 'internal_horizontal_tail_rib_panel' and owners == ['fuselage']:
            return 'tail_carrythrough'
        require(bool(choices), 'No physical owner for source element '+str(eid))
        point = Point(self.source_data[eid][1][:2])
        return min(choices, key=lambda c: self.footprints[c].distance(point))

    def map_source(self):
        by_component = {comp: [r for r in self.regions.values() if r['component'] == comp]
                        for comp in self.component_elements}
        for eid, element in self.original.elements.items():
            comp = self.owner(eid)
            self.material_source_ids[comp].append(eid)
            mass_data = self.source_data[eid]
            center = mass_data[1]
            if comp == 'body':
                self.assignment.append(dict(source_element=eid, role=self.source_roles[eid][0], component=comp, weight=1.))
                continue
            regions = by_component[comp]
            if comp in self.actual_carry:
                _, idx = self.trees[comp].query(center[:2])
                cell = self.component_elements[comp][int(idx)]
                regions = [self.regions[self.element_region[cell]]]
                fragments = [(regions[0], mass_data)]
            else:
                points = np.array([self.original.nodes[n].xyz for n in element.node_ids])
                if element.type == 'CBEAM':
                    points += np.array([element.wa, element.wb])
                if np.ptp(points[:, 1]) < 1e-8:
                    matches = [r for r in regions if r['lo']-1e-5 <= center[1] <= r['hi']+1e-5]
                    if not matches:
                        matches = [min(regions, key=lambda r: abs(center[1]-r['origin'][1]))]
                    fragments = [(r, (mass_data[0]/len(matches), center, mass_data[2]/len(matches))) for r in matches]
                else:
                    fragments = []
                    for i, r in enumerate(regions):
                        lo = r['lo'] if i else -np.inf
                        hi = r['hi'] if i < len(regions)-1 else np.inf
                        if points[:, 1].max() <= lo or points[:, 1].min() >= hi:
                            continue
                        data = span_fragment(self.original, element, mass_data, lo, hi)
                        if data is not None:
                            fragments.append((r, data))
            require(abs(sum(data[0] for _, data in fragments)/mass_data[0]-1) < 1e-9,
                    'Material strip clipping lost source volume: '+str(eid))
            for region, data in fragments:
                weight = data[0]/mass_data[0]
                region['H'] += material_energy(self.original, element, region['frame'], region['origin'], data)
                region['mass'].add(*data)
                region['source_ids'].add(eid)
                self.assignment.append(dict(source_element=eid, role=self.source_roles[eid][0], component=comp,
                    region=region['id'], weight=weight))
                _, idx = self.trees[comp].query(data[1][:2])
                cell = self.component_elements[comp][int(idx)]
                self.mass_groups.setdefault(('plate', cell), Moments()).add(*data)
        sums = defaultdict(float)
        for row in self.assignment:
            sums[row['source_element']] += row['weight']
        require(set(sums) == set(self.original.elements) and all(abs(v-1) < 1e-12 for v in sums.values()),
                'Source material ownership is incomplete or duplicated.')

    def set_plate_properties(self):
        self.model.properties.clear(); self.model.materials.clear()
        for rid, r in self.regions.items():
            H = r['H']; area = r['area']; comp = r['component']
            mass = r['mass'].properties() if r['mass'].mass > 0 else dict(mass_kg=0.)
            normal = r['frame'][:, 2]
            centers = [self.source_data[eid][1] for eid in r['source_ids']]
            heights = [float((c-r['origin'])@normal) for c in centers]
            h = max(float(np.ptp(heights)), .004) if heights else .004
            section_status = 'NOT_A_CLOSED_SECTION'; gj = None
            section_metrics = {}
            if comp in SURFACES:
                y = (r['lo']+r['hi'])/2
                # Select the complete physical component at this cut, including
                # neighbouring bay boundary material and real source ties.
                parts = {comp}
                if comp in ('l_wing', 'l_m_wing'):
                    parts = {'l_wing', 'l_m_wing'}
                elif comp in ('r_wing', 'r_m_wing'):
                    parts = {'r_wing', 'r_m_wing'}
                physical_cut = [eid for eid, (role, owners) in self.source_roles.items()
                                if parts.intersection(owners) and self.owner(eid) in parts]
                segments = cut_segments(self.original, physical_cut, y)
                # Express the canted tail section in the nominal plate normal.
                if comp in ('l_tail', 'r_tail'):
                    for wall in segments:
                        for key in ('a', 'b'):
                            xx, zz = wall[key]
                            wall[key] = np.array([xx, r['frame'][0, 2]*xx+r['frame'][1, 2]*y+r['frame'][2, 2]*zz])
                try:
                    connected, added, unresolved = connect_reference_walls(segments)
                    try:
                        values = integrate_section(connected)
                        gj = values['GJ_Nm2']
                        section_status = ('CLOSED_OUTER_WITH_FREE_INTERNAL_ENDS' if unresolved else 'CLOSED_MULTICELL_SHEAR_FLOW')
                    except ValueError as exc:
                        if str(exc) != 'The thin-wall geometry has no closed cell.':
                            raise
                        # A physically open control surface cannot be filled
                        # into a closed box. Retain its thin-strip Saint-Venant
                        # reference; restrained warping is tested by SOL101.
                        gj = sum(s['G']*np.linalg.norm(s['b']-s['a'])*s['t']**3/3 for s in segments)
                        values = dict(cell_count=0)
                        section_status = 'OPEN_SECTION_SAINT_VENANT_WARPING_NOT_REPRESENTED'
                except (ValueError, np.linalg.LinAlgError) as exc:
                    raise ValueError(f'{comp} region {rid}, y={y:.7g}: {exc}') from exc
                for eid in self.material_source_ids[comp]:
                    e = self.original.elements[eid]
                    if e.type != 'CBEAM':
                        continue
                    p = np.array([self.original.nodes[n].xyz for n in e.node_ids])
                    if p[:, 1].min() < y < p[:, 1].max():
                        prop = self.original.properties[e.pid]
                        gj += self.original.materials[prop.mid].g*prop.j[0]
                footprint = self.footprints[comp]
                width = interval(footprint, y)[1]-interval(footprint, y)[0]
                A, B = H[:3, :3]/area, H[:3, 3:6]/area
                correction = float((B.T@np.linalg.solve(A, B))[2, 2])
                energy_gj = 4*width*(H[5, 5]/area-correction)
                if values['cell_count'] > 0:
                    H[5, 5] = area*(gj/(4*width)+correction)
                section_metrics = dict(closed_cell_count=values['cell_count'],
                    kinematic_reference_links=len(added), free_internal_endpoints=len(unresolved),
                    maximum_free_endpoint_gap_m=max(unresolved, default=0.),
                    kinematic_energy_GJ_proxy_Nm2=energy_gj,
                    closed_shear_flow_correction_applied=values['cell_count'] > 0)
            else:
                # Actual 4 mm single plates retain their own physical shear
                # flexibility; their neighbouring empty body space is not core.
                h = self.carry_surfaces[comp][2]
                material = self.original.materials[1]
                Q = plane_stress(material.e, material.nu)
                H = np.zeros((8, 8)); H[:3, :3] = Q*h*area
                H[3:6, 3:6] = Q*h**3/12*area
                H[6:, 6:] = np.eye(2)*(5/6*material.g*h*area)
                for eid in r['source_ids']:
                    e = self.original.elements[eid]
                    if e.type == 'CBEAM' or self.source_roles[eid][0] not in (
                            'internal_wing_root_carrythrough_web', 'internal_horizontal_tail_root_carrythrough_web'):
                        H += material_energy(self.original, e, r['frame'], r['origin'], self.source_data[eid])
            values = add_generalized_shell(self.model, rid, area, H, h)
            cid = 50000+rid
            self.model.add_cord2r(cid, r['origin'], r['origin']+r['frame'][:, 2], r['origin']+r['frame'][:, 0])
            for eid in r['elements']:
                e = self.model.elements[eid]; e.pid = rid; e.pid_ref = self.model.properties[rid]
                e.theta_mcid = cid
            self.parameter_rows.append(dict(region=rid, component=comp, y_min_m=r['lo'], y_max_m=r['hi'],
                area_m2=area, source_mass_kg=mass['mass_kg'], areal_mass_kg_m2=mass['mass_kg']/area,
                source_elements=len(r['source_ids']), closed_section_status=section_status,
                source_GJ_Nm2=gj, **section_metrics, **values))

    def connect(self, reference, supports, kind, component):
        supports = list(dict.fromkeys(n for n in supports if n != reference))
        points = np.array([self.model.nodes[n].xyz for n in supports])
        D, _ = rigid_patch_matrix(points, self.model.nodes[reference].xyz)
        residual = float(np.linalg.norm(np.linalg.pinv(D)@D-np.eye(6)))
        condition = float(np.linalg.cond(D))
        require(np.linalg.matrix_rank(D) == 6 and condition <= 1e4 and residual < 1e-9,
                f'Ill-conditioned local connection {kind}: condition={condition:g}.')
        eid = 1000000+len(self.model.rigid_elements)
        self.model.add_rbe3(eid, reference, '123456', [1.], ['123'], [supports])
        self.connections.append(dict(element_id=eid, reference_grid=reference, support_grids=supports,
            kind=kind, component=component, rank=6, rigid_motion_residual=residual,
            condition_number=condition,
            radius_m=float(np.max(np.linalg.norm(points-self.model.nodes[reference].xyz, axis=1)))))

    def nearby_patch(self, nodes, point):
        nodes = sorted(nodes, key=lambda n: np.linalg.norm(self.model.nodes[n].xyz-point))
        for count in (4, 6, 8, 12, 24, 48, 96):
            p = nodes[:count]
            if len(p) >= 3 and np.linalg.matrix_rank(np.array([self.model.nodes[n].xyz for n in p])-point) >= 2:
                D, _ = rigid_patch_matrix([self.model.nodes[n].xyz for n in p], point)
                radius = max(np.linalg.norm(self.model.nodes[n].xyz-point) for n in p)
                if np.linalg.matrix_rank(D) == 6 and np.linalg.cond(D) <= 1e4 and radius <= 2*self.spacing+.1:
                    return p
        raise ValueError('No local non-collinear material patch.')

    def material_nodes(self, component):
        return {n for eid in self.component_elements[component] for n in self.model.elements[eid].node_ids}

    def physical_parameter_groups(self):
        groups = defaultdict(list)
        for eid, e in self.original.elements.items():
            groups[(self.owner(eid), self.source_roles[eid][0], e.type, e.pid)].append(eid)
        rows = []
        for (comp, role, kind, pid), ids in sorted(groups.items()):
            p = self.original.properties[pid]
            mid = p.mid1 if kind == 'CTRIA3' else p.mid
            m = self.original.materials[mid]
            row = dict(component=comp, role=role, element_type=kind, source_property=pid,
                source_elements=len(ids), source_mass_kg=sum(self.source_data[eid][0] for eid in ids),
                material_id=mid, E_Pa=m.e, G_Pa=m.g, nu=m.nu, rho_kg_m3=m.rho)
            if kind == 'CTRIA3':
                row['wall_thickness_m'] = p.t
            else:
                row.update(beam_station_fraction=np.atleast_1d(p.xxb).tolist(), beam_area_m2=np.atleast_1d(p.A).tolist(),
                    beam_I1_m4=np.atleast_1d(p.i1).tolist(), beam_I2_m4=np.atleast_1d(p.i2).tolist(),
                    beam_I12_m4=np.atleast_1d(p.i12).tolist(), beam_J_m4=np.atleast_1d(p.j).tolist())
            rows.append(row)
        return rows

    def join_root_gaps(self):
        for wing, carry in (('l_wing', 'main_carrythrough'), ('r_wing', 'main_carrythrough'),
                            ('l_tail', 'tail_carrythrough'), ('r_tail', 'tail_carrythrough')):
            nodes = self.material_nodes(wing)
            root_y = min(abs(self.model.nodes[n].xyz[1]) for n in nodes)
            references = [n for n in nodes if abs(abs(self.model.nodes[n].xyz[1])-root_y) < 1e-4]
            supports = self.material_nodes(carry)
            for n in references:
                if n not in supports:
                    self.connect(n, self.nearby_patch(supports, self.model.nodes[n].xyz), 'physical_root_seam', wing)

    def add_transferred_masses(self):
        material = {n for e in self.model.elements.values() for n in e.node_ids}
        self.model.nodes = {n: g for n, g in self.model.nodes.items() if n in material}
        for key, group in sorted(self.mass_groups.items(), key=lambda p: str(p[0])):
            value = group.properties()
            mass, center, inertia = value['mass_kg'], np.array(value['cg_m']), np.array(value['inertia_cg_kg_m2'])
            nid = max(self.model.nodes)+1
            self.model.add_grid(nid, center)
            if key[0] == 'plate':
                e = self.model.elements[key[1]]
                support = list(e.node_ids)
                D, _ = rigid_patch_matrix([self.model.nodes[n].xyz for n in support], center)
                if np.linalg.matrix_rank(D) < 6 or np.linalg.cond(D) > 1e4:
                    support = self.nearby_patch(self.material_nodes(self.roles[e.eid][1]), center)
                self.connect(nid, support, 'structural_mass_only', self.roles[e.eid][1])
            else:
                # Beam-node rotations are physical and support an off-axis
                # structural mass without adding a shell or a rigid frame.
                node = int(key[1])
                self.model.add_rbe2(1000000+len(self.model.rigid_elements), node, '123456', [nid])
            add_mass_tensor(self.model, 3000000+nid, nid, mass, inertia)
            self.mass_rows.append(dict(mass_grid=nid, group=str(key), **value))
        check = Moments()
        for row in self.mass_rows:
            check.add(row['mass_kg'], row['cg_m'], row['inertia_cg_kg_m2'])
        a, b = self.source_total.properties(), check.properties()
        for k in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
            error = np.linalg.norm(np.asarray(a[k])-b[k])/max(np.linalg.norm(a[k]), 1e-12)
            require(error < 1e-9, 'Structural material mass moments were not conserved: '+k)
        self.mass_properties = b

    def end_body_section(self, x, *, closed_required=True):
        """Actual closed longitudinal walls at uninstrumented nose/tail ends."""
        from types import SimpleNamespace
        from Nastran.structure_sections import beam_axes
        ids = self.material_source_ids['body'] or [eid for eid in self.original.elements if self.owner(eid) == 'body']
        if not hasattr(self, '_body_cut_model'):
            self._body_cut_model = SimpleNamespace(elements=self.original.elements,
                properties=self.original.properties, materials=self.original.materials,
                rigid_elements=self.original.rigid_elements,
                nodes={n: SimpleNamespace(xyz=g.xyz[[1, 0, 2]]) for n, g in self.original.nodes.items()})
        segments = cut_segments(self._body_cut_model, ids, x)
        ea = 0.; first = np.zeros(2); second = np.zeros((2, 2))
        for wall in segments:
            a, b = wall['a'], wall['b']
            weight = wall['E']*wall['t']*np.linalg.norm(b-a)
            ea += weight; first += weight*(a+b)/2
            second += weight*((np.outer(a, a)+np.outer(b, b))/3+(np.outer(a, b)+np.outer(b, a))/6)
        if closed_required:
            connected, _, unresolved = connect_reference_walls(segments)
            require(not unresolved, f'Unsupported body end-wall gap at x={x:g}.')
            section = integrate_section(connected)
            gj = section['GJ_Nm2']
        else:
            connected = segments
            gj = None
        for eid in ids:
            e = self.original.elements[eid]
            if e.type != 'CBEAM':
                continue
            p = np.array([self.original.nodes[n].xyz for n in e.node_ids])
            a, b = p[0]+e.wa, p[1]+e.wb
            if not min(a[0], b[0]) < x < max(a[0], b[0]):
                continue
            direction = (b-a)/np.linalg.norm(b-a)
            prop = self.original.properties[e.pid]; mat = self.original.materials[prop.mid]
            weight = mat.e*prop.A[0]*abs(direction[0])**3
            center = (a+(b-a)*(x-a[0])/(b[0]-a[0]))[[1, 2]]
            _, y, z = beam_axes(p[0], p[1], e.x)
            cov = prop.i1[0]/prop.A[0]*np.outer(y, y)+prop.i2[0]/prop.A[0]*np.outer(z, z)
            first += weight*center; second += weight*(np.outer(center, center)+cov[1:, 1:]); ea += weight
            if gj is not None:
                gj += mat.g*prop.j[0]*abs(direction[0])**3
        center = first/ea; second -= ea*np.outer(center, center)
        gay = sum(5/6*s['G']*s['t']*np.linalg.norm(s['b']-s['a'])*
                  ((s['b'][0]-s['a'][0])/np.linalg.norm(s['b']-s['a']))**2
                  for s in connected if not s.get('kinematic_connection'))
        gaz = sum(5/6*s['G']*s['t']*np.linalg.norm(s['b']-s['a'])*
                  ((s['b'][1]-s['a'][1])/np.linalg.norm(s['b']-s['a']))**2
                  for s in connected if not s.get('kinematic_connection'))
        return dict(EA_N=ea, EI_y_Nm2=second[1, 1], EI_z_Nm2=second[0, 0], GJ_Nm2=gj,
                    EI_yz_Nm2=float(second[0, 1]),
                    centroid_y_m=float(center[0]), centroid_z_m=float(center[1]),
                    GA_y_N=gay, GA_z_N=gaz, status='ACTUAL_LONGITUDINAL_SECTION_INTEGRATION')

    def add_body(self, identified):
        from Nastran.equivalent_plate_static import body_frames
        frames = body_frames(self)
        body_points = self.triangles['body'].reshape(-1, 3)
        lo, hi = body_points[:, 0].min(), body_points[:, 0].max()
        anchors = [(c, float(self.actual_carry[c].bounds[i])) for c in self.actual_carry for i in (0, 2)]
        for comp, poly in self.actual_carry.items():
            anchors.extend((comp, f['x']) for f in frames if poly.bounds[0] <= f['x'] <= poly.bounds[2])
        anchors.append(('elev', float(self.footprints['elev'].bounds[0])))
        # Installation seams can be just outside the rounded body skin end.
        # Keep that physical offset in the local connector, not in a beam made
        # from non-existent material beyond the source body boundary.
        anchors = [(comp, float(np.clip(x, lo, hi))) for comp, x in anchors]
        # A frame within one mesh interval of an end seam represents that same
        # installation. Avoid imposing two dependent joints on one local patch.
        for comp in self.actual_carry:
            frame_x = [f['x'] for f in frames if (comp, f['x']) in anchors]
            anchors = [(c, x) for c, x in anchors if c != comp or x in frame_x or
                       all(abs(x-f) >= self.spacing for f in frame_x)]
        stations = samples([lo, hi, *(f['x'] for f in frames), *(x for _, x in anchors)], 1.)
        self.model.add_mat1(1, 70e9, None, .33, rho=0.)
        E, G = 70e9, 70e9/(2*1.33)
        for x in stations:
            center = [x, *[np.interp(x, [f['x'] for f in frames], [f['center'][j] for f in frames]) for j in (1, 2)]]
            self.body_nodes.append(self.node(center)); self.body_stations.append(float(x))
        for k, (a, b) in enumerate(zip(self.body_nodes[:-1], self.body_nodes[1:])):
            x = (stations[k]+stations[k+1])/2
            candidates = [s for s in identified if s['x_min_m']-1e-5 <= x <= s['x_max_m']+1e-5]
            section = candidates[0] if candidates else self.end_body_section(float(x))
            require(all(section[n] is not None and section[n] > 0 for n in ('EA_N', 'EI_y_Nm2', 'EI_z_Nm2', 'GJ_Nm2')),
                    'Unidentified required body stiffness.')
            pid = 20001+k
            A = section['EA_N']/E
            ga1, ga2 = section['GA_y_N'], section['GA_z_N']
            self.model.add_pbeam(pid, 1, [0.], ['YES'], [A], [section['EI_z_Nm2']/E],
                [section['EI_y_Nm2']/E], [section.get('EI_yz_Nm2', 0.)/E], [section['GJ_Nm2']/G],
                k1=ga1/(G*A) if ga1 else 0., k2=ga2/(G*A) if ga2 else 0.)
            eid = max(self.model.elements)+1
            offsets = [np.r_[0., section['centroid_y_m'], section['centroid_z_m']]-
                       np.r_[0., self.model.nodes[n].xyz[1:]] for n in (a, b)]
            self.model.add_cbeam(eid, pid, [a, b], [0., 1., 0.], None, wa=offsets[0], wb=offsets[1])
            self.roles[eid] = ('equivalent_fuselage_beam', 'body')
            self.body_sections.append(dict(section, property_id=pid,
                x_min_m=float(stations[k]), x_max_m=float(stations[k+1])))
        self.add_installations(anchors)
        for eid in self.material_source_ids['body']:
            data = self.source_data[eid]
            i = int(np.argmin(abs(stations-data[1][0])))
            self.mass_groups.setdefault(('body', self.body_nodes[i]), Moments()).add(*data)
        structural, motion = self.structural_motion_audit()
        self.connection_check = motion
        require(structural == 1 and motion['status'] == 'PASS',
                f'Equivalent structure connectivity={structural}, rigid-motion audit={motion}.')
        self.add_transferred_masses()
        self.model.cross_reference()

    def add_installations(self, anchors):
        """Rigid beam sections act only at actual local installation traces."""
        owners = defaultdict(set)
        for comp, ids in self.material_source_ids.items():
            for eid in ids:
                for n in self.original.elements[eid].node_ids:
                    owners[n].add(comp)
        contacts = defaultdict(set)
        for n, comps in owners.items():
            if 'body' in comps:
                for comp in comps-{'body'}:
                    contacts[comp].add(n)
        for r in self.original.rigid_elements.values():
            ns = {r.refgrid, *(n for group in r.Gijs for n in group)}
            comps = set().union(*(owners[n] for n in ns))
            if 'body' in comps:
                for comp in comps-{'body'}:
                    contacts[comp].update(n for n in ns if comp in owners[n])
        for comp in sorted({c for c, _ in anchors}):
            require(bool(contacts[comp]), 'No actual fuselage installation trace for '+comp)
            tree = cKDTree([self.original.nodes[n].xyz for n in contacts[comp]])
            xs = np.array(sorted(x for c, x in anchors if c == comp))
            patches = [[] for _ in xs]
            for n in sorted(self.material_nodes(comp)):
                point = self.model.nodes[n].xyz
                i = int(np.argmin(abs(xs-point[0])))
                distance, _ = tree.query(point)
                if abs(point[0]-xs[i]) <= self.spacing and distance <= self.spacing:
                    patches[i].append(n)
            for x, patch in zip(xs, patches):
                n = self.body_nodes[int(np.argmin(abs(np.asarray(self.body_stations)-x)))]
                D, _ = rigid_patch_matrix([self.model.nodes[g].xyz for g in patch], self.model.nodes[n].xyz)
                require(len(patch) >= 3 and np.linalg.matrix_rank(D) == 6 and np.linalg.cond(D) <= 1e4,
                        f'Actual installation patch lacks six-motion transmission: {comp}, x={x:g}.')
                rotations = []
                if comp == 'elev':
                    shared = [self.original.nodes[g].xyz for g, c in owners.items() if {'body', comp} <= c]
                    require(bool(shared), 'No actual locked elevator installation seam.')
                    seam_end = max(p[0] for p in shared)
                    rotations = [g for g in patch if self.model.nodes[g].xyz[0] <= seam_end+1e-4]
                    require(bool(rotations), 'The locked elevator seam has no midsurface GRID.')
                for components, grids in (('123', [g for g in patch if g not in rotations]), ('123456', rotations)):
                    if not grids:
                        continue
                    eid = 1000000+len(self.model.rigid_elements)
                    self.model.add_rbe2(eid, n, components, grids)
                    self.connections.append(dict(element_id=eid, reference_grid=n, support_grids=grids,
                        kind='actual_frame_beam_section_translation', component=comp, constrained_components=components, rank=6,
                        source_contact_nodes=len(contacts[comp]), condition_number=float(np.linalg.cond(D)),
                        radius_m=float(max(np.linalg.norm(self.model.nodes[g].xyz-self.model.nodes[n].xyz) for g in grids)),
                        rigid_motion_residual=float(np.linalg.norm(np.linalg.pinv(D)@D-np.eye(6)))))

    def structural_motion_audit(self):
        # The existing audit accepts interpolation equations. Each RBE2
        # is represented here by its identical per-GRID six-motion mapping;
        # this in-memory audit proxy adds neither material nor constraints.
        from types import SimpleNamespace
        cards = {}
        for r in self.model.rigid_elements.values():
            if r.type == 'RBE3':
                cards[len(cards)] = r
            else:
                for n in r.Gmi:
                    cards[len(cards)] = SimpleNamespace(refgrid=n, refc=str(r.cm),
                        weights=[1.], comps=['123456'], Gijs=[[r.gn]], eid=r.eid)
        proxy = SimpleNamespace(nodes=self.model.nodes, elements=self.model.elements,
                                rigid_elements=cards, mpcs=self.model.mpcs)
        return material_groups(proxy), relative_motion_audit(proxy)

    def mesh_and_parameters(self):
        self.prepare_panels(); self.mesh_panels()
        self.remesh_carrythrough()
        self.model.cross_reference()
        self.create_regions(); self.map_source(); self.set_plate_properties()
        self.join_root_gaps()
        return self
