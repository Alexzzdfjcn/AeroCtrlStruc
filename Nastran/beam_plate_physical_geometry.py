"""New material-only box-beam/plate concept; source geometry is read-only."""

from collections import Counter

import numpy as np

from Nastran.beam_plate_geometry import Builder, samples, thin_wall, require, rotary_tensor
from Nastran.structure_sections import beam_axes


def closed_shear(points, thickness):
    """Unit transverse shear flows of a closed, uniform, thin-wall section.

    The additive cell flow enforces zero twist. Three-point Gauss integration
    exactly integrates the squared quadratic flow on each straight wall.
    Coordinates are beam-local (y,z); the returned areas are V^2 / int(q^2/t ds).
    """
    p = np.asarray(points, dtype=float)
    if np.linalg.norm(p[0]-p[-1]) < 1e-12:
        p = p[:-1]
    s = thin_wall(p, thickness)
    p = p-np.array([s['center_y_m'], s['center_z_m']])
    second = np.array([[s['i1_m4'], s['i12_m4']], [s['i12_m4'], s['i2_m4']]])
    inverse = np.linalg.inv(second)
    abscissa, weights = np.polynomial.legendre.leggauss(3)
    flow, blocks = np.zeros(2), []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        length = np.linalg.norm(b-a); direction = (b-a)/length
        distance = (abscissa+1)*length/2
        q = flow[None, :]-thickness*(distance[:, None]*(a@inverse)[None, :]+
            distance[:, None]**2/2*(direction@inverse)[None, :])
        blocks.append((weights*length/(2*thickness), q))
        flow -= thickness*(length*a+length**2/2*direction)@inverse
    require(np.linalg.norm(flow) < 1e-8, 'Closed-section shear flow does not close.')
    compliance = sum(w.sum() for w, _ in blocks)
    constant = -sum(np.einsum('i,ij->j', w, q) for w, q in blocks)/compliance
    matrix = sum(np.einsum('i,ij,ik->jk', w, q+constant, q+constant) for w, q in blocks)
    require(np.linalg.eigvalsh(matrix).min() > 0, 'Nonpositive transverse shear flexibility.')
    return dict(shear_area_y_m2=float(1/matrix[0, 0]), shear_area_z_m2=float(1/matrix[1, 1]),
        shear_flexibility_coupling=float(matrix[0, 1]/np.sqrt(matrix[0, 0]*matrix[1, 1])))


def box_section(height, width, thickness):
    require(min(height, width) > 2*thickness > 0, 'Box beam wall leaves no hollow section.')
    inner_h, inner_b = height-2*thickness, width-2*thickness
    hm, bm = height-thickness, width-thickness
    p = np.array([[-bm/2, -hm/2], [bm/2, -hm/2], [bm/2, hm/2], [-bm/2, hm/2]])
    section = dict(area_m2=height*width-inner_h*inner_b,
        i1_m4=(height*width**3-inner_h*inner_b**3)/12,
        i2_m4=(width*height**3-inner_b*inner_h**3)/12, i12_m4=0.,
        j_m4=4*(hm*bm)**2/(2*(hm+bm)/thickness),
        height_m=height, width_m=width, thickness_m=thickness,
        section_model='HOLLOW_RECTANGLE_EXACT_AREA_INERTIA_THIN_WALL_TORSION_SHEAR')
    section.update(closed_shear(p, thickness))
    return section


def check_settings(config):
    options = config.beam_plate_concept_sol103
    root = config.output_dir_path.resolve()
    source = (config.base_dir/options['source_result_dir']).resolve()
    require(root.name == 'MA37_beam_plate_physical_sol103' and root.parent == source.parent and root != source,
            'Use the independent fixed physical-box-beam output directory.')
    require(config.unit_system == 'SI' and not config.mass_cases and not config.active_mass_case,
            'The physical concept uses SI and new material self-weight only.')
    require(options.get('normal_modes') == 50 and options.get('shell_target_edge_m') == .3 and
            options.get('modal_shift_scale_hz') == 8., 'Use the approved 50 modes / 0.30 m / initial 8 Hz setting.')
    require('sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,
            'Native mapio=no/report/timing options are required.')
    d = options['physical_design']
    require(d['plate_thickness_m'] == .0015 and d['carry_plate_thickness_m'] == .004 and
            d['body_wall_thickness_m'] == .002 and d['maximum_rib_spacing_m'] == .75,
            'Keep the approved initial plate/body/rib parameters.')
    for name in ('fixed', 'morphing', 'tail', 'elevator', 'aileron'):
        value = d['spar_sections'][name]
        require(np.isclose(value['height_m'], .8*value['available_height_m']) and
                np.isclose(value['width_m'], .5*value['height_m']), 'Invalid approved box-beam proportions.')
        box_section(value['height_m'], value['width_m'], value['wall_thickness_m'])
    return dict(options, root=root, source=source)


class PhysicalBuilder(Builder):
    def __init__(self, source, design, spacing=.3):
        super().__init__(source, spacing)
        self.design = design
        self.model_variant = 'physical_box_beam'
        self.seam_duplicates = []
        self.spar_adjustments = []

    @staticmethod
    def family(component):
        if component in ('l_wing', 'r_wing', 'main_carrythrough', 'main'):
            return 'fixed'
        if component in ('l_m_wing', 'r_m_wing'):
            return 'morphing'
        if component in ('l_tail', 'r_tail', 'tail_carrythrough', 'tails'):
            return 'tail'
        return 'elevator' if component == 'elev' else 'aileron'

    def section(self, component, role):
        value = self.design['spar_sections'][self.family(component)]
        h, b, t = value['height_m'], value['width_m'], value['wall_thickness_m']
        if role == 'rib':
            h *= self.design['rib_height_to_spar_height']
            b = h*self.design['rib_width_to_height']
            t = self.design['rib_wall_thickness_m']['main' if self.family(component) in ('fixed', 'morphing') else 'other']
        return dict(box_section(h, b, t), available_height_m=value['available_height_m'])

    def prepare_panels(self):
        super().prepare_panels()
        for panel in self.panels:
            ribs = list(panel['ribs'])
            if panel['name'] in ('main', 'tails'):
                ribs.append(0.)
            configured = self.design['rib_stations_m'][panel['name']]
            require(len(configured) > 1 and np.all(np.diff(configured) > 0) and
                    max(np.diff(configured)) <= self.design['maximum_rib_spacing_m']+1e-7 and
                    all(min(abs(y-x) for y in configured) < 1e-7 for x in ribs),
                    'Explicit rib stations omit a physical section or exceed the approved spacing: '+panel['name'])
            panel['ribs'] = list(configured)
            lo, hi = panel['polygon'].bounds[1::2]
            panel['ys'] = samples([lo, hi, *panel['ribs'], *(p[1] for p in panel['polygon'].exterior.coords)], self.spacing)

    def row(self, panel, y):
        xs, cuts = super().row(panel, y)
        lo, hi = cuts[0], cuts[-1]
        if hi-lo < 1e-6:
            return xs, cuts
        width = self.section(panel['name'], 'spar')['width_m']
        require(hi-lo > 2*width, 'Planform chord cannot accommodate the two box spars: '+panel['name'])
        front, rear = max(cuts[1], lo+width/2), min(cuts[2], hi-width/2)
        require(rear-front >= width, 'The two box-spar footprints overlap.')
        if abs(front-cuts[1])+abs(rear-cuts[2]) > 1e-7:
            self.spar_adjustments.append(dict(panel=panel['name'], y_m=float(y),
                original_front_x_m=cuts[1], original_rear_x_m=cuts[2], front_x_m=front, rear_x_m=rear,
                reason='Keep finite box width inside the new panel boundary'))
        cuts = [lo, front, rear, hi]
        return sorted(set(float(x) for a, b in zip(cuts, cuts[1:])
            for x in np.linspace(a, b, max(1, int(np.ceil((b-a)/self.spacing)))+1))), cuts

    def mesh_panels(self):
        super().mesh_panels()
        for p in self.model.properties.values():
            p.t = self.design['carry_plate_thickness_m'] if p.pid in (11, 12) else self.design['plate_thickness_m']
            p.z1, p.z2 = -p.t/2, p.t/2
        # Split only the shared aileron seam; the two physical panels must not
        # retain a parallel common-GRID path around their new RBE2 mounts.
        for comp in ('l_aileron', 'r_aileron'):
            own = {n for eid, (_, c) in self.roles.items() if c == comp for n in self.model.elements[eid].node_ids}
            other = {n for eid, (_, c) in self.roles.items() if c != comp for n in self.model.elements[eid].node_ids}
            mapping = {}
            for n in sorted(own&other):
                nid = len(self.nodes)+1
                self.nodes[(comp, *self.model.nodes[n].xyz)] = nid
                self.model.add_grid(nid, self.model.nodes[n].xyz.copy())
                mapping[n] = nid
                self.seam_duplicates.append(dict(component=comp, wing_grid=n, control_grid=nid))
            require(bool(mapping), 'No shared geometric aileron seam was found: '+comp)
            for eid, (_, c) in self.roles.items():
                if c == comp:
                    e = self.model.elements[eid]; e.nodes = [mapping.get(n, n) for n in e.node_ids]
            panel = next(p for p in self.panels if p['name'] == comp)
            for r in panel['mesh']:
                r['ids'] = [mapping.get(n, n) for n in r['ids']]

    def beam(self, a, b, section, orientation, component, role):
        count = len(self.sections)
        super().beam(a, b, section, orientation, component, role)
        if len(self.sections) == count:
            return
        p = self.model.properties[self.sections[-1]['property_id']]
        p.k1 = section['shear_area_y_m2']/section['area_m2']
        p.k2 = section['shear_area_z_m2']/section['area_m2']
        self.sections[-1].update(k1=float(p.k1), k2=float(p.k2))

    def panel_beam(self, panel, a, b, kind):
        p = np.array([self.model.nodes[n].xyz for n in (a, b)])
        midpoint = p.mean(0); comp, _ = self.component(panel, midpoint[0], midpoint[1])
        normal = np.array([0., 0., 1.])
        if panel['name'] == 'tails':
            slope = (panel['z'](midpoint[1]+1e-4)-panel['z'](midpoint[1]-1e-4))/2e-4
            normal = np.array([0., -slope, 1.])
        direction = np.cross(normal, p[1]-p[0]); direction /= np.linalg.norm(direction)
        self.beam(a, b, self.section(comp, kind), direction, comp, kind)

    def add_panel_beams(self):
        for panel in self.panels:
            for a, b in zip(panel['mesh'], panel['mesh'][1:]):
                for k in (1, 2):
                    count = len(self.sections)
                    self.panel_beam(panel, self.spar_node(a, k), self.spar_node(b, k), 'spar')
                    if len(self.sections) != count:
                        self.sections[-1]['spar_side'] = k
            for row in panel['mesh']:
                if any(abs(row['y']-y) < 2e-6 for y in panel['ribs']):
                    for a, b in zip(row['ids'], row['ids'][1:]):
                        self.panel_beam(panel, a, b, 'rib')

    @staticmethod
    def spar_node(row, side):
        return row['ids'][int(np.argmin(abs(np.array(row['xs'])-row['cuts'][side])))]

    def lock(self, independent, dependents, component, kind):
        dependents = list(dict.fromkeys(n for n in dependents if n != independent))
        require(bool(dependents), 'Empty physical RBE2 mount.')
        eid = 900001+len(self.model.rigid_elements)
        self.model.add_rbe2(eid, independent, '123456', dependents)
        self.connections.append(dict(element_id=eid, component=component, kind=kind,
            independent_grid=independent, dependent_grids=dependents,
            maximum_offset_m=float(max(np.linalg.norm(self.model.nodes[n].xyz-self.model.nodes[independent].xyz) for n in dependents))))

    def add_aileron_mounts(self):
        main = next(p for p in self.panels if p['name'] == 'main')
        for comp in ('l_aileron', 'r_aileron'):
            panel = next(p for p in self.panels if p['name'] == comp)
            for y in panel['ribs']:
                a = min(panel['mesh'], key=lambda r: abs(r['y']-y))
                b = min(main['mesh'], key=lambda r: abs(r['y']-a['y']))
                require(abs(a['y']-b['y']) < 2e-6, 'Aileron mount has no matching wing rib station.')
                self.lock(self.spar_node(b, 2), [self.spar_node(a, 1)], comp, 'locked_aileron_rear_to_front_spar')

    def prepare_frame_profiles(self):
        super().prepare_frame_profiles()
        for _, section, outline in self.frame_profiles:
            section.update(closed_shear(outline, self.design['body_wall_thickness_m']))

    def body_profile(self, x):
        value = super().body_profile(x)
        if 'shear_area_y_m2' not in value:
            # The inherited end-section rule scales the nearest closed frame
            # to the actual body envelope; use that same perimeter geometry.
            index = 0 if x < self.frame_profiles[0][0] else -1
            outline = np.array(self.frame_profiles[index][2])
            triangles = self.triangles['body']; points = []
            for tri in triangles[(triangles[:, :, 0].min(1) < x)&(triangles[:, :, 0].max(1) > x)]:
                for a, b in zip(tri, np.roll(tri, -1, axis=0)):
                    if (a[0]-x)*(b[0]-x) < 0:
                        points.append((a+(b-a)*(x-a[0])/(b[0]-a[0]))[1:])
            low, high = np.min(points, axis=0), np.max(points, axis=0)
            scaled = low+(outline-outline.min(0))/np.ptp(outline, axis=0)*(high-low)
            value.update(closed_shear(scaled, self.design['body_wall_thickness_m']))
        return value

    def add_fuselage(self):
        self.prepare_frame_profiles()
        bounds = self.triangles['body'].reshape(-1, 3)[:, 0]
        lo, hi = float(bounds.min()), float(bounds.max())
        anchors = []
        for name in ('main', 'tails'):
            panel = next(p for p in self.panels if p['name'] == name)
            row = min(panel['mesh'], key=lambda r: abs(r['y']))
            require(abs(row['y']) < 1e-7, 'The carrythrough mesh needs an explicit centre station.')
            for k in (1, 2):
                n = self.spar_node(row, k)
                anchors.append((name, float(self.model.nodes[n].xyz[0]), [n]))
        elev = next(p for p in self.panels if p['name'] == 'elev')
        mounts = [self.spar_node(r, 1) for r in elev['mesh']
                  if any(abs(r['y']-y) < 2e-6 for y in elev['ribs'])]
        anchors.append(('elev', float(np.mean([self.model.nodes[n].xyz[0] for n in mounts])), mounts))
        stations = samples([lo, hi, *(p[0] for p in self.frame_profiles),
                            *(np.clip(x, lo, hi) for _, x, _ in anchors)], 1.)
        body_nodes = []
        for x in stations:
            cut = self.body_profile(float(np.clip(x, lo+1e-4, hi-1e-4)))
            body_nodes.append(self.node([x, cut['center_y_m'], cut['center_z_m']]))
        for a, b, xa, xb in zip(body_nodes, body_nodes[1:], stations, stations[1:]):
            self.beam(a, b, dict(self.body_profile((xa+xb)/2), station_x_m=float((xa+xb)/2)),
                      [0., 1., 0.], 'body', 'fuselage_single_cell')
        for name, x, grids in anchors:
            reference = body_nodes[int(np.argmin(abs(stations-np.clip(x, lo, hi))))]
            self.lock(reference, grids, name, 'body_to_carrythrough_spar' if name != 'elev' else 'locked_elevator_front_spar')

    def build(self):
        self.prepare_panels(); self.mesh_panels(); self.add_panel_beams()
        self.add_fuselage(); self.add_aileron_mounts()
        self.model.validate(); self.add_structural_rotary_inertia(); self.model.cross_reference()
        return self.model


def rigid_motion_check(model):
    from Nastran.skinless_model import _material_components
    components, count = _material_components(model)
    xyz = np.array([g.xyz for g in model.nodes.values()])
    origin = xyz.mean(0); length = max(float(np.ptp(xyz, axis=0).max()), 1.)
    def transform(vector):
        x, y, z = vector/length
        return np.block([[np.eye(3), np.array([[0., z, -y], [-z, 0., x], [y, -x, 0.]])],
                         [np.zeros((3, 3)), np.eye(3)]])
    rows = []
    for card in model.rigid_elements.values():
        for dependent in card.Gmi:
            row = np.zeros((6, 6*count))
            a, b = components[dependent], components[card.gn]
            row[:, 6*a:6*a+6] += transform(model.nodes[dependent].xyz-origin)
            row[:, 6*b:6*b+6] -= transform(model.nodes[dependent].xyz-model.nodes[card.gn].xyz)@transform(model.nodes[card.gn].xyz-origin)
            rows.extend(r/np.linalg.norm(r) for r in row if np.linalg.norm(r) > 1e-10)
    matrix = np.array(rows)
    singular = np.linalg.svd(matrix, compute_uv=False) if rows else np.array([])
    rank = int(np.sum(singular > 1e-9*singular[0])) if len(singular) else 0
    residual = float(np.linalg.norm(matrix@np.tile(np.eye(6), (count, 1)))/max(np.linalg.norm(matrix), 1.)) if rows else 0.
    return dict(status='PASS' if rank == 6*(count-1) and residual < 1e-9 else 'FAIL',
        material_components=count, constraint_rank=rank, expected_constraint_rank=6*(count-1),
        admissible_rigid_motions=6*count-rank, global_rigid_motion_residual=residual)


def physical_precheck(builder):
    from Nastran.equivalent_plate_structure import dependency_check
    m = builder.model
    require(set(m.materials) == {1} and not (m.loads or m.spcs or m.spcadds or m.mpcs or
            m.suport or m.suport1 or m.caeros or m.trims), 'Unexpected analysis constraint or material in the physical concept.')
    require(all(c.mass == 0. and np.linalg.eigvalsh(rotary_tensor(c, m)).min() >= -1e-8
                for c in m.masses.values()), 'Only known zero-mass beam rotary inertia is permitted.')
    require({n for e in m.elements.values() for n in e.node_ids} == set(m.nodes), 'Unused physical-concept GRID.')
    dependency = dependency_check(m)
    for r in m.rigid_elements.values():
        require(r.type == 'RBE2' and str(r.cm) == '123456', 'The physical model requires full-motion local RBE2 mounts.')
    rigid = rigid_motion_check(m)
    require(rigid['admissible_rigid_motions'] == 6 and rigid['constraint_rank'] == rigid['expected_constraint_rank'],
            'Physical components retain an unintended relative rigid motion.')
    for p in m.properties.values():
        if p.type == 'PBEAM':
            require(p.A[0] > 0 and p.i1[0] > 0 and p.i2[0] > 0 and p.j[0] > 0 and
                    p.i1[0]*p.i2[0] > p.i12[0]**2 and min(p.k1, p.k2) > 0, 'Invalid physical beam section.')
    lengths = []
    for e in m.elements.values():
        if e.type == 'CBEAM':
            a, b = [m.nodes[n].xyz for n in e.node_ids]
            lengths.append(np.linalg.norm(b-a))
            _, y, z = beam_axes(a, b, e.x)
            require(np.isfinite([*y, *z]).all(), 'Invalid physical beam local axes.')
        else:
            require(e.Area() > 1e-10, 'Degenerate physical plate element.')
    require(min(lengths) > .001, 'A sub-mm beam was generated by duplicate physical stations.')
    for comp in ('l_aileron', 'r_aileron'):
        own = {n for eid, (_, c) in builder.roles.items() if c == comp for n in m.elements[eid].node_ids}
        other = {n for eid, (_, c) in builder.roles.items() if c != comp for n in m.elements[eid].node_ids}
        require(not own&other, 'Aileron and wing still share material GRID points around the RBE2 mounts.')
    return dict(status='PASS', dependency=dependency, rigid_motion=rigid, material_components=rigid['material_components'],
        minimum_beam_length_m=float(min(lengths)), model_counts=dict(grids=len(m.nodes),
        **dict(Counter(e.type for e in m.elements.values())), RBE2=len(m.rigid_elements),
        structural_rotary_inertia_cards=len(m.masses)))
