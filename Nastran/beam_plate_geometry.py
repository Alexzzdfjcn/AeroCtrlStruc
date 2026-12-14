"""Geometry and material properties of the independent MA37 concept structure."""

import csv
from collections import Counter, defaultdict
import numpy as np
from pyNastran.bdf.bdf import BDF
from shapely import set_precision
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.ops import polygonize, unary_union

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.structure_sections import SKIN_PIDS, beam_axes

# This historical equivalent-plate concept reserves PID 11/12 for internal panels.
SKIN_PIDS = {name: pid for name, pid in SKIN_PIDS.items() if pid <= 10}


def require(value, message):
    if not value:
        raise ValueError(message)


def rectangle(area, height_available):
    """Actual rectangle, long side normal to the plate; no stiffness multiplier."""
    height = min(np.sqrt(5*area), .8*height_available)
    require(height > 1e-6, 'No physical thickness available for a concept beam.')
    width = height/5
    a = height*width
    series = sum(np.tanh(n*np.pi*height/(2*width))/n**5 for n in range(1, 202, 2))
    j = height*width**3/3*(1-192*width/(np.pi**5*height)*series)
    return dict(area_m2=float(a), width_m=float(width), height_m=float(height),
                i1_m4=float(height*width**3/12), i2_m4=float(width*height**3/12),
                i12_m4=0., j_m4=float(j), nominal_area_m2=area,
                available_height_m=float(height_available))


def thin_wall(points, thickness):
    """Single closed wall: line integrals and Bredt-Batho J, centroidal axes."""
    p = np.asarray(points, dtype=float)
    if np.linalg.norm(p[0]-p[-1]) < 1e-8:
        p = p[:-1]
    polygon = Polygon(p)
    require(polygon.is_valid and polygon.area > 1e-8 and not polygon.interiors,
            'Fuselage cut is not a simple closed single-cell section.')
    q = np.roll(p, -1, axis=0)
    length = np.linalg.norm(q-p, axis=1)
    a = float(thickness*length.sum())
    center = np.sum((p+q)/2*length[:, None], axis=0)/length.sum()
    u, v = p-center, q-center
    second = np.einsum('i,ijk->jk', thickness*length,
        (np.einsum('ij,ik->ijk', u, u)+np.einsum('ij,ik->ijk', v, v))/3+
        (np.einsum('ij,ik->ijk', u, v)+np.einsum('ij,ik->ijk', v, u))/6)
    return dict(area_m2=a, i1_m4=float(second[0, 0]), i2_m4=float(second[1, 1]),
                i12_m4=float(second[0, 1]), j_m4=float(4*polygon.area**2/(length.sum()/thickness)),
                center_y_m=float(center[0]), center_z_m=float(center[1]),
                enclosed_area_m2=float(polygon.area), perimeter_m=float(length.sum()), thickness_m=thickness)


def footprint(triangles):
    polygons = []
    for triangle in triangles:
        p = Polygon(triangle[:, :2])
        if p.area > 1e-12:
            polygons.append(set_precision(p, 1e-5))
    p = unary_union(polygons).simplify(.003, preserve_topology=True)
    if p.geom_type == 'Polygon' and p.interiors:
        require(sum(Polygon(r).area for r in p.interiors) < 1e-6,
                'Projected skin contains a finite physical opening.')
        p = Polygon(p.exterior)
    require(p.geom_type == 'Polygon' and p.is_valid and not p.interiors,
            'Wing projection must have one unambiguous, hole-free boundary.')
    return p


def interval(polygon, y):
    line = polygon.intersection(LineString([(-100., y), (100., y)]))
    require(not line.is_empty, f'Empty planform section at y={y:g}.')
    require(line.geom_type in ('Point', 'LineString', 'MultiLineString'), 'Disconnected planform section.')
    if line.geom_type == 'MultiLineString':
        ranges = sorted((g.bounds[0], g.bounds[2]) for g in line.geoms)
        require(all(b[0]-a[1] < 2e-5 for a, b in zip(ranges, ranges[1:])),
                'Planform has a genuine spanwise cut gap.')
    return line.bounds[0], line.bounds[2]


def samples(values, spacing):
    values = sorted(set(round(float(v), 7) for v in values))
    result = [values[0]]
    for a, b in zip(values, values[1:]):
        if b-a > 1e-7:
            result.extend(np.linspace(a, b, max(1, int(np.ceil((b-a)/spacing)))+1)[1:])
    return np.asarray(result)


def source_geometry(source):
    model = BDF(debug=False)
    model.read_bdf(str(source/'structure.bdf'), punch=True)
    triangles = {name: np.asarray([[model.nodes[n].xyz for n in e.node_ids]
        for e in model.elements.values() if e.type == 'CTRIA3' and e.pid == pid])
        for name, pid in SKIN_PIDS.items()}
    triangles['body'] = triangles.pop('fuselage')
    require(all(len(t) for t in triangles.values()), 'Missing a source skin component.')
    with (source/'results_analysis/revised_element_roles.csv').open(encoding='utf-8-sig', newline='') as stream:
        roles = {int(r['element_id']): (r['role'], r['owner_components']) for r in csv.DictReader(stream)}
    require(set(roles) == set(model.elements), 'Source component labels are incomplete.')
    layout = source.parent/'MA37_analysis/diagnostics/wing_skeleton_summary.csv'
    with layout.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_component = {}
    for row in rows:
        key = row['chain']
        by_component.setdefault(key, []).append(row)
    return model, triangles, by_component, layout


def interpolate(rows, key, y):
    grouped = {}
    for row in rows:
        grouped.setdefault(round(abs(float(row['lateral'])), 6), []).append(float(row[key]))
    data = sorted((y, np.mean(x)) for y, x in grouped.items())
    yy, xx = np.asarray(data).T
    if len(yy) == 1:
        return float(xx[0])
    value = abs(y)
    if value < yy[0]:
        return float(xx[0]+(value-yy[0])*(xx[1]-xx[0])/(yy[1]-yy[0]))
    if value > yy[-1]:
        return float(xx[-1]+(value-yy[-1])*(xx[-1]-xx[-2])/(yy[-1]-yy[-2]))
    return float(np.interp(value, yy, xx))


class Builder:
    def __init__(self, source, spacing=.30):
        self.source, self.spacing = source, spacing
        self.original, self.triangles, self.layout, self.layout_path = source_geometry(source)
        self.model = BDF(debug=False)
        self.model.add_mat1(1, 70e9, None, .33, rho=2700.)
        self.nodes, self.roles, self.sections, self.connections = {}, {}, [], []
        self.beam_pairs = set()
        self.next_pid = 101
        self.panels = []
        self.cuts = {}
        self.height_interpolations = 0
        self.frame_profiles = []

    def node(self, xyz):
        key = tuple(np.round(xyz, 7))
        if key not in self.nodes:
            nid = len(self.nodes)+1
            self.nodes[key] = nid
            self.model.add_grid(nid, list(map(float, key)))
        return self.nodes[key]

    def element(self, ids, pid, component, role='single_layer_plate'):
        ids = list(dict.fromkeys(ids))
        if len(ids) < 3:
            return
        p = np.asarray([self.model.nodes[n].xyz for n in ids])
        if np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0])) < 1e-10:
            return
        eid = len(self.model.elements)+1
        if len(ids) == 4:
            self.model.add_cquad4(eid, pid, ids)
        else:
            self.model.add_ctria3(eid, pid, ids)
        self.roles[eid] = (role, component)

    def beam(self, a, b, section, orientation, component, role):
        pair = tuple(sorted((a, b)))
        if a == b or pair in self.beam_pairs:
            return
        self.beam_pairs.add(pair)
        pid = self.next_pid
        self.next_pid += 1
        self.model.add_pbeam(pid, 1, [0.], ['YES'], [section['area_m2']], [section['i1_m4']],
            [section['i2_m4']], [section.get('i12_m4', 0.)], [section['j_m4']])
        eid = len(self.model.elements)+1
        self.model.add_cbeam(eid, pid, [a, b], list(map(float, orientation)), None)
        self.roles[eid] = (role, component)
        self.sections.append(dict(element_id=eid, property_id=pid, component=component,
                                  role=role, **section))

    def panel(self, name, polygon, rows, z, front, rear, ribs):
        require(polygon.is_valid and polygon.geom_type == 'Polygon', 'Invalid concept planform: '+name)
        ymin, ymax = polygon.bounds[1], polygon.bounds[3]
        ribs = sorted(set(round(float(y), 4) for y in ribs))
        vertices = [p[1] for p in polygon.exterior.coords]
        ys = samples([ymin, ymax, *ribs, *vertices], self.spacing)
        ys = ys[(ys >= ymin-1e-7) & (ys <= ymax+1e-7)]
        self.panels.append(dict(name=name, polygon=polygon, rows=rows, z=z,
            front=front, rear=rear, ribs=ribs, ys=ys, mesh=[]))

    def prepare_panels(self):
        footprints = {name: footprint(t) for name, t in self.triangles.items() if name != 'body'}
        self.footprints = footprints
        wing_rows = self.layout['l_wing_l_m_wing']
        z_wing = float(np.mean([float(r['vertical']) for r in wing_rows]))
        def spar(rows, side, y):
            extended = []
            for r in rows:
                row = dict(r)
                row['spar'] = self.original.nodes[int(r[side+'_grid'])].xyz[0]
                extended.append(row)
            return interpolate(extended, 'spar', y)
        def wing_front(y):
            return spar(wing_rows, 'front', max(abs(y), abs(float(wing_rows[0]['lateral']))))
        def wing_rear(y):
            return spar(wing_rows, 'rear', max(abs(y), abs(float(wing_rows[0]['lateral']))))
        # Close only the actual root-to-root gap, bounded by the two root chords.
        root_points = []
        for name in ('l_wing', 'r_wing'):
            p = footprints[name]
            points = np.asarray(p.exterior.coords)
            root = points[np.abs(points[:, 1]) < 2.15]
            le, te = root[np.argmin(root[:, 0])], root[np.argmax(root[:, 0])]
            root_points.extend([le, te])
        central = Polygon([root_points[i] for i in (0, 1, 3, 2)])
        require(central.is_valid, 'Ambiguous main-wing root boundary.')
        main = unary_union([footprints['l_wing'], footprints['r_wing'], central])
        require(main.geom_type == 'Polygon', 'Main-wing root gap is not closed by the bounded carrythrough plate.')
        self.central = central
        fixed_limit = min(abs(footprints[n].bounds[1] if n.startswith('l_') else footprints[n].bounds[3])
                          for n in ('l_wing', 'r_wing'))
        ribs = sorted(set(np.r_[np.linspace(-fixed_limit, -2.08, 5), np.linspace(2.08, fixed_limit, 5)]))
        self.panel('main', main, wing_rows, lambda y: z_wing, wing_front, wing_rear, ribs)
        for name in ('l_m_wing', 'r_m_wing'):
            p = footprints[name]
            ribs = list(np.linspace(p.bounds[1], p.bounds[3], 5))
            self.panel(name, p, wing_rows, lambda y: z_wing, wing_front, wing_rear, ribs)
        for name in ('l_aileron', 'r_aileron', 'elev'):
            p, rows = footprints[name], self.layout[name]
            zz = z_wing if name != 'elev' else float(np.mean([float(r['vertical']) for r in rows]))
            def f(y, rows=rows):
                return spar(rows, 'front', y)
            def r(y, rows=rows):
                return spar(rows, 'rear', y)
            ribs = [float(r['lateral']) for r in rows]
            self.panel(name, p, rows, lambda y, zz=zz: zz, f, r, ribs)
        tail_rows = self.layout['l_tail']
        root = tail_rows[0]
        root_y, root_z = abs(float(root['lateral'])), float(root['vertical'])
        slope = np.polyfit([abs(float(r['lateral'])) for r in tail_rows],
                           [float(r['vertical']) for r in tail_rows], 1)[0]
        root_points = []
        for name in ('l_tail', 'r_tail'):
            p = footprints[name]
            points = np.asarray(p.exterior.coords)
            rr = points[np.abs(points[:, 1]) < root_y+.03]
            root_points.extend([rr[np.argmin(rr[:, 0])], rr[np.argmax(rr[:, 0])]])
        central_tail = Polygon([root_points[i] for i in (0, 1, 3, 2)])
        tails = unary_union([footprints['l_tail'], footprints['r_tail'], central_tail])
        require(tails.geom_type == 'Polygon', 'Tail carrythrough boundary is ambiguous.')
        self.central_tail = central_tail
        ribs = [float(r['lateral']) for name in ('l_tail', 'r_tail') for r in self.layout[name]]
        self.panel('tails', tails, tail_rows,
            lambda y: root_z+slope*max(0., abs(y)-root_y),
            lambda y: spar(tail_rows, 'front', max(abs(y), root_y)),
            lambda y: spar(tail_rows, 'rear', max(abs(y), root_y)), ribs)
        self.tail_root_y = root_y

    def row(self, panel, y):
        lo, hi = interval(panel['polygon'], y)
        if hi-lo < 1e-6:
            return [lo], [lo, lo, lo, lo]
        front = np.clip(panel['front'](y), lo+.02*(hi-lo), hi-.04*(hi-lo))
        rear = np.clip(panel['rear'](y), front+.02*(hi-lo), hi-.02*(hi-lo))
        cuts = [round(float(x), 5) for x in (lo, front, rear, hi)]
        xs = sorted(set(float(x) for a, b in zip(cuts, cuts[1:])
                        for x in np.linspace(a, b, max(1, int(np.ceil((b-a)/self.spacing)))+1)))
        return xs, cuts

    def component(self, panel, x, y):
        if panel['name'] == 'main':
            if self.central.covers(Polygon([(x-1e-8, y-1e-8), (x+1e-8, y-1e-8), (x, y+1e-8)]).centroid):
                return 'main_carrythrough', 11
            return ('l_wing', SKIN_PIDS['l_wing']) if y < 0 else ('r_wing', SKIN_PIDS['r_wing'])
        if panel['name'] == 'tails':
            if abs(y) < self.tail_root_y:
                return 'tail_carrythrough', 12
            return ('l_tail', SKIN_PIDS['l_tail']) if y < 0 else ('r_tail', SKIN_PIDS['r_tail'])
        return panel['name'], SKIN_PIDS[panel['name']]

    def mesh_panels(self):
        self.merge_close_stations()
        for name, pid in SKIN_PIDS.items():
            if name != 'fuselage':
                self.model.add_pshell(pid, 1, .0015, mid2=1, mid3=1)
        for pid in (11, 12):
            self.model.add_pshell(pid, 1, .004, mid2=1, mid3=1)
        # All contacting span boundaries share the same y samples and x breakpoints.
        row_data = {}
        for panel in self.panels:
            family = ('tails',) if panel['name'] == 'tails' else (('elev',) if panel['name'] == 'elev' else
                ('main', 'l_m_wing', 'r_m_wing', 'l_aileron', 'r_aileron'))
            peers = [p for p in self.panels if p['name'] in family]
            common_y = sorted({float(y) for p in peers for y in p['ys']})
            lo, hi = panel['polygon'].bounds[1::2]
            panel['ys'] = [y for y in common_y if lo-1e-7 <= y <= hi+1e-7]
            for y in panel['ys']:
                row_data[panel['name'], y] = self.row(panel, np.clip(y, lo, hi))
        for panel in self.panels:
            mesh = []
            for y in panel['ys']:
                xs, cuts = row_data[panel['name'], y]
                z = panel['z'](y)
                for other in self.panels:
                    if (other['name'], y) not in row_data or abs(other['z'](y)-z) > 1e-7:
                        continue
                    xx, _ = row_data[other['name'], y]
                    xs = sorted(set([*xs, *(x for x in xx if cuts[0]-1e-7 <= x <= cuts[-1]+1e-7)]))
                xs = sorted(set(round(float(x), 5) for x in xs))
                ids = [self.node([x, y, z]) for x in xs]
                mesh.append(dict(y=y, xs=xs, ids=ids, cuts=cuts))
            panel['mesh'] = mesh
            for a, b in zip(mesh, mesh[1:]):
                for region in range(3):
                    aa = [(x, n) for x, n in zip(a['xs'], a['ids']) if a['cuts'][region]-1e-6 <= x <= a['cuts'][region+1]+1e-6]
                    bb = [(x, n) for x, n in zip(b['xs'], b['ids']) if b['cuts'][region]-1e-6 <= x <= b['cuts'][region+1]+1e-6]
                    self.strip(panel, a['y'], b['y'], aa, bb)

    def merge_close_stations(self):
        """Merge nearby CAD/rib stations geometrically, not by raising stiffness.

        Move y coordinates together (including the boundary), retaining x and
        each planform corner. This avoids extruding a sub-mm sliver across a
        complete wing when a rib lies next to a CAD boundary station.
        """
        self.maximum_station_adjustment_m = 0.
        for family in (('main', 'l_m_wing', 'r_m_wing', 'l_aileron', 'r_aileron'), ('tails',), ('elev',)):
            peers = [p for p in self.panels if p['name'] in family]
            weights = {}
            for p in peers:
                for y in p['ys']:
                    weights.setdefault(round(float(y), 7), 1)
                for _, y in p['polygon'].exterior.coords:
                    weights[round(float(y), 7)] = max(weights.get(round(float(y), 7), 0), 3)
                for y in p['ribs']:
                    weights[round(float(y), 7)] = max(weights.get(round(float(y), 7), 0), 2)
                for y in p['polygon'].bounds[1::2]:
                    weights[round(float(y), 7)] = 4
            groups = []
            for y in sorted(weights):
                if not groups or y-groups[-1][0] >= .01:
                    groups.append([y])
                else:
                    groups[-1].append(y)
            mapping = {}
            for group in groups:
                priority = max(weights[y] for y in group)
                target = round(float(np.mean([y for y in group if weights[y] == priority])), 7)
                for y in group:
                    mapping[y] = target
                    self.maximum_station_adjustment_m = max(self.maximum_station_adjustment_m, abs(target-y))
            for p in peers:
                polygon = set_precision(Polygon([(x, mapping[round(float(y), 7)])
                    for x, y in p['polygon'].exterior.coords]), 1e-7)
                require(polygon.geom_type == 'Polygon' and polygon.is_valid and not polygon.interiors,
                        'Station merging changed planform topology.')
                p['polygon'] = polygon
                p['ys'] = sorted({mapping[round(float(y), 7)] for y in p['ys']})
                p['ribs'] = sorted({mapping[round(float(y), 7)] for y in p['ribs']})

    def strip(self, panel, ya, yb, a, b):
        if not a or not b:
            return
        if len(a) == len(b):
            for aa, ab, ba, bb in zip(a, a[1:], b, b[1:]):
                ids = [aa[1], ab[1], bb[1], ba[1]]
                p = np.mean([self.model.nodes[n].xyz for n in ids], axis=0)
                component, pid = self.component(panel, p[0], p[1])
                self.element(ids, pid, component)
            return
        i = j = 0
        def fraction(row, index):
            return (row[index][0]-row[0][0])/max(row[-1][0]-row[0][0], 1e-12)
        while i < len(a)-1 or j < len(b)-1:
            fa = fraction(a, i+1) if i < len(a)-1 else np.inf
            fb = fraction(b, j+1) if j < len(b)-1 else np.inf
            if abs(fa-fb) < 1e-7:
                ids = [a[i][1], a[i+1][1], b[j+1][1], b[j][1]]
                i += 1; j += 1
            elif fa < fb:
                ids = [a[i][1], a[i+1][1], b[j][1]]
                i += 1
            else:
                ids = [a[i][1], b[j+1][1], b[j][1]]
                j += 1
            p = np.mean([self.model.nodes[n].xyz for n in ids], axis=0)
            component, pid = self.component(panel, p[0], p[1])
            self.element(ids, pid, component)

    def available_height(self, component, midpoint):
        triangles = self.triangles[component]
        xy = midpoint[:2]
        a = triangles[:, 0, :2]
        b, c = triangles[:, 1, :2]-a, triangles[:, 2, :2]-a
        det = b[:, 0]*c[:, 1]-b[:, 1]*c[:, 0]
        good = abs(det) > 1e-12
        vv = xy-a
        u = np.zeros(len(det)); v = u.copy()
        u[good] = (vv[good, 0]*c[good, 1]-vv[good, 1]*c[good, 0])/det[good]
        v[good] = (b[good, 0]*vv[good, 1]-b[good, 1]*vv[good, 0])/det[good]
        good &= (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
        z = triangles[:, 0, 2]+u*(triangles[:, 1, 2]-triangles[:, 0, 2])+v*(triangles[:, 2, 2]-triangles[:, 0, 2])
        if good.sum() < 2 or np.ptp(z[good]) < 1e-6:
            # Root/tip closures may not contain a vertical upper/lower ray pair.
            # Use the existing physical section heights, not an invented wall.
            key = 'l_wing_l_m_wing' if component in ('l_wing', 'l_m_wing') else (
                  'r_wing_r_m_wing' if component in ('r_wing', 'r_m_wing') else component)
            rows = []
            for record in self.layout[key]:
                row = dict(record)
                for side in ('front', 'rear'):
                    row[side+'_height'] = np.linalg.norm(
                        self.original.nodes[int(record[side+'_upper_grid'])].xyz-
                        self.original.nodes[int(record[side+'_lower_grid'])].xyz)
                rows.append(row)
            front = interpolate(rows, 'x_le', midpoint[1])
            rear = interpolate(rows, 'x_te', midpoint[1])
            fraction = np.clip((midpoint[0]-front)/max(rear-front, 1e-8), 0., 1.)
            self.height_interpolations += 1
            return float((1-fraction)*interpolate(rows, 'front_height', midpoint[1])+
                         fraction*interpolate(rows, 'rear_height', midpoint[1]))
        # Thickness measured normal to the nominal plate, rather than vertical for the canted tail.
        slope = 0.
        if component in ('l_tail', 'r_tail'):
            rows = self.layout[component]
            slope = np.polyfit([float(r['lateral']) for r in rows], [float(r['vertical']) for r in rows], 1)[0]
        return float(np.ptp(z[good])/np.sqrt(1+slope*slope))

    def add_panel_beams(self):
        for panel in self.panels:
            mesh = panel['mesh']
            for a, b in zip(mesh, mesh[1:]):
                for k in (1, 2):
                    na = a['ids'][int(np.argmin(np.abs(np.asarray(a['xs'])-a['cuts'][k])))]
                    nb = b['ids'][int(np.argmin(np.abs(np.asarray(b['xs'])-b['cuts'][k])))]
                    self.panel_beam(panel, na, nb, 'spar')
            for row in mesh:
                if any(abs(row['y']-y) < 2e-6 for y in panel['ribs']):
                    selected = [n for x, n in zip(row['xs'], row['ids'])
                                if row['cuts'][1]-1e-6 <= x <= row['cuts'][2]+1e-6]
                    for a, b in zip(selected, selected[1:]):
                        self.panel_beam(panel, a, b, 'rib')

    def panel_beam(self, panel, a, b, kind):
        points = np.asarray([self.model.nodes[n].xyz for n in (a, b)])
        midpoint = points.mean(0)
        component, _ = self.component(panel, midpoint[0], midpoint[1])
        if component not in ('main_carrythrough', 'tail_carrythrough'):
            key = 'l_wing_l_m_wing' if component in ('l_wing', 'l_m_wing') else (
                  'r_wing_r_m_wing' if component in ('r_wing', 'r_m_wing') else component)
            span = [float(r['lateral']) for r in self.layout[key]]
            if not min(span)-1e-7 <= midpoint[1] <= max(span)+1e-7:
                # Preserve the source's finite tip/root inset: no vanishing
                # solid beams are extrapolated onto the aerodynamic closure.
                return
        if component in ('main_carrythrough', 'tail_carrythrough'):
            name = 'l_wing' if component == 'main_carrythrough' else 'l_tail'
            rows = self.layout['l_wing_l_m_wing'] if name == 'l_wing' else self.layout[name]
            heights = [np.linalg.norm(self.original.nodes[int(r['front_upper_grid'])].xyz-
                                      self.original.nodes[int(r['front_lower_grid'])].xyz) for r in rows]
            h = float(np.median(heights))
        else:
            h = self.available_height(component, midpoint)
        if h <= 2e-6:
            return
        area = (.008 if kind == 'spar' else .004) if ('wing' in component or component == 'main_carrythrough') else (
               .0008 if component in ('l_tail', 'r_tail', 'tail_carrythrough') else .002)
        section = rectangle(area, h)
        # Orientation y is the transverse chord direction; local z is plate normal.
        direction = points[1]-points[0]
        normal = np.array([0., 0., 1.])
        if panel['name'] == 'tails':
            dy = .001
            dzdy = (panel['z'](midpoint[1]+dy)-panel['z'](midpoint[1]-dy))/(2*dy)
            normal = np.array([0., -dzdy, 1.])
        transverse = np.cross(normal, direction)
        require(np.linalg.norm(transverse) > 1e-12, 'Invalid beam / plate orientation.')
        self.beam(a, b, section, transverse/np.linalg.norm(transverse), component, kind)

    def body_profile(self, x):
        key = round(float(x), 7)
        if key not in self.cuts:
            stations = [r[0] for r in self.frame_profiles]
            values = [r[1] for r in self.frame_profiles]
            if stations[0] <= x <= stations[-1]:
                section = {k: float(np.interp(x, stations, [v[k] for v in values]))
                           for k in values[0]}
            else:
                # End geometry scales the nearest real frame outline. It is a
                # beam section assumption; no fuselage skin elements are made.
                index = 0 if x < stations[0] else -1
                outline = np.asarray(self.frame_profiles[index][2])
                triangles = self.triangles['body']
                selected = triangles[(triangles[:, :, 0].min(1) < x) & (triangles[:, :, 0].max(1) > x)]
                points = []
                for t in selected:
                    for a, b in zip(t, np.roll(t, -1, axis=0)):
                        if (a[0]-x)*(b[0]-x) < 0:
                            points.append((a+(b-a)*(x-a[0])/(b[0]-a[0]))[1:])
                require(points, f'No body end envelope at x={x:g} for the frame-based beam section.')
                points = np.asarray(points)
                low, high = points.min(0), points.max(0)
                require(np.all(high-low > 1e-6), 'Degenerate end section envelope.')
                scaled = low+(outline-outline.min(0))/np.ptp(outline, axis=0)*(high-low)
                section = thin_wall(scaled, .002)
            self.cuts[key] = section
        return self.cuts[key]

    def prepare_frame_profiles(self):
        groups = defaultdict(list)
        for e in self.original.elements.values():
            if e.type != 'CBEAM' or e.pid != 13000005:
                continue
            p = np.asarray([self.original.nodes[n].xyz for n in e.node_ids])
            if abs(p[0, 0]-p[1, 0]) < 1e-6:
                groups[round(float(p[:, 0].mean()), 5)].append(LineString(np.round(p[:, 1:], 5)))
        for x, lines in sorted(groups.items()):
            outline = unary_union(list(polygonize(unary_union(lines))))
            points = MultiPoint([p for line in lines for p in line.coords])
            if outline.geom_type == 'Polygon' and outline.buffer(2e-5).covers(points):
                section = thin_wall(outline.exterior.coords, .002)
                self.frame_profiles.append((x, section, list(outline.exterior.coords)))
        require(len(self.frame_profiles) >= 2, 'Insufficient traceable closed frame outlines for a variable-section beam.')

    def add_fuselage(self):
        self.prepare_frame_profiles()
        xyz = self.triangles['body'].reshape(-1, 3)
        lo, hi = xyz[:, 0].min(), xyz[:, 0].max()
        anchors = [('main', self.panels[0]['front'](2.08)), ('main', self.panels[0]['rear'](2.08))]
        tail = next(p for p in self.panels if p['name'] == 'tails')
        anchors += [('tails', tail['front'](0.)), ('tails', tail['rear'](0.)), ('elev', self.footprints['elev'].bounds[0])]
        anchors = [(name, float(np.clip(x, lo, hi))) for name, x in anchors]
        frame_x = [round(float(self.original.nodes[e.node_ids[0]].xyz[0]), 5) for e in self.original.elements.values()
                   if e.type == 'CBEAM' and e.pid == 13000005 and
                   abs(self.original.nodes[e.node_ids[0]].xyz[0]-self.original.nodes[e.node_ids[1]].xyz[0]) < 1e-7]
        stations = samples([lo, hi, *frame_x, *(x for _, x in anchors)], 1.)
        body_nodes = []
        for x in stations:
            cut = self.body_profile(float(np.clip(x, lo+1e-4, hi-1e-4)))
            body_nodes.append(self.node([x, cut['center_y_m'], cut['center_z_m']]))
        for a, b, xa, xb in zip(body_nodes, body_nodes[1:], stations, stations[1:]):
            section = self.body_profile((xa+xb)/2)
            self.beam(a, b, dict(section, station_x_m=float((xa+xb)/2)), [0., 1., 0.], 'body', 'fuselage_single_cell')
        for name, x in anchors:
            reference = body_nodes[int(np.argmin(abs(stations-x)))]
            require(all(r.refgrid != reference for r in self.model.rigid_elements.values()), 'Repeated dependent fuselage GRID.')
            panel = next(p for p in self.panels if p['name'] == name)
            point = np.array([x, 0., panel['z'](0.)])
            candidates = sorted({n for row in panel['mesh'] for n in row['ids']},
                                key=lambda n: np.linalg.norm(self.model.nodes[n].xyz-point))
            patch = []
            for n in candidates:
                patch.append(n)
                pts = np.asarray([self.model.nodes[k].xyz for k in patch])
                if len(patch) >= 4 and np.linalg.matrix_rank(pts-pts.mean(0), tol=1e-8) >= 2:
                    break
            mapping, scale = rigid_patch_matrix(
                np.asarray([self.model.nodes[n].xyz for n in patch]), self.model.nodes[reference].xyz)
            condition = float(np.linalg.cond(mapping))
            residual = float(np.linalg.norm(np.linalg.pinv(mapping)@mapping-np.eye(6)))
            require(np.linalg.matrix_rank(mapping) == 6 and residual < 1e-8 and np.isfinite(condition),
                    'Local fuselage / plate patch does not reproduce six rigid motions.')
            eid = 900000+len(self.model.rigid_elements)+1
            self.model.add_rbe3(eid, reference, '123456', [1.], ['123'], [patch])
            self.connections.append(dict(element_id=eid, component=name, reference_grid=reference,
                support_grids=' '.join(map(str, patch)), rank=6, condition_number=condition,
                rigid_motion_residual=residual, station_x_m=float(x)))

    def build(self):
        self.prepare_panels()
        self.mesh_panels()
        self.add_panel_beams()
        self.add_fuselage()
        self.model.validate()
        self.add_structural_rotary_inertia()
        self.model.cross_reference()
        require(not (self.model.spcs or self.model.mpcs or self.model.loads) and
                all(c.mass == 0. for c in self.model.masses.values()),
                'The concept model must be unloaded, free-free and self-weight-only.')
        return self.model

    def add_structural_rotary_inertia(self):
        """Known beam transverse rho I only; no payload or translational mass."""
        tensors = {}
        for e in self.model.elements.values():
            if e.type != 'CBEAM':
                continue
            p = self.model.properties[e.pid]
            points = np.asarray([self.model.nodes[n].xyz for n in e.node_ids])
            _, y, z = beam_axes(points[0], points[1], e.x)
            rho = self.model.materials[p.mid].rho
            inertia = rho*np.linalg.norm(points[1]-points[0])*(
                p.i1[0]*np.outer(z, z)+p.i2[0]*np.outer(y, y)-
                p.i12[0]*(np.outer(y, z)+np.outer(z, y)))/2
            for nid in e.node_ids:
                tensors[nid] = tensors.get(nid, np.zeros((3, 3)))+inertia
        for nid, inertia in sorted(tensors.items()):
            cid = 0
            eigenvalues, axes = np.linalg.eigh(inertia)
            scale = max(float(eigenvalues[-1]), 1e-30)
            off_diagonal = inertia-np.diag(np.diag(inertia))
            if eigenvalues[0] < 1e-10*scale and np.linalg.norm(off_diagonal) > 1e-10*scale:
                require(eigenvalues[0] >= -1e-12*scale, 'Computed material inertia is indefinite.')
                # An exactly rank-two transverse tensor is represented in its
                # principal frame, avoiding negative determinants from writing
                # rounded products of inertia in global coordinates.
                cid = 2000000+nid
                origin = self.model.nodes[nid].xyz
                x, y = axes[:, 0], axes[:, 1]
                z = np.cross(x, y)
                self.model.add_cord2r(cid, origin, origin+z, origin+x)
                inertia = np.diag([0., eigenvalues[1], eigenvalues[2]])
            self.model.add_conm2(1000000+nid, nid, 0., cid=cid, I=[inertia[0, 0], -inertia[1, 0],
                inertia[1, 1], -inertia[2, 0], -inertia[2, 1], inertia[2, 2]],
                comment='Known beam transverse rotary inertia only; ZERO added mass')


def material_mass(model):
    """Independent area/volume moments, including true beam section moments."""
    total = 0.; first = np.zeros(3); second = np.zeros((3, 3)); by_component = {}
    for e in model.elements.values():
        prop = model.properties[e.pid]
        p = np.asarray([model.nodes[n].xyz for n in e.node_ids])
        if e.type in ('CQUAD4', 'CTRIA3'):
            indices = [(0, 1, 2), (0, 2, 3)] if e.type == 'CQUAD4' else [(0, 1, 2)]
            pieces = []
            for ids in indices:
                t = p[list(ids)]
                normal = np.cross(t[1]-t[0], t[2]-t[0])
                area = np.linalg.norm(normal)/2
                require(area > 1e-12, 'Degenerate shell in material integration.')
                normal /= 2*area
                m = area*prop.t*model.materials[prop.mid1].rho
                s = t.sum(0)
                q = (t.T@t+np.outer(s, s))/12+prop.t**2*np.outer(normal, normal)/12
                pieces.append((m, t.mean(0), q))
        elif e.type == 'CBEAM':
            a = float(prop.A[0])
            _, y, z = beam_axes(p[0], p[1], e.x)
            m = model.materials[prop.mid].rho*a*np.linalg.norm(p[1]-p[0])
            q = (np.outer(p[0], p[0])+np.outer(p[1], p[1]))/3+(np.outer(p[0], p[1])+np.outer(p[1], p[0]))/6
            q += (float(prop.i1[0])*np.outer(y, y)+float(prop.i2[0])*np.outer(z, z)+
                  float(prop.i12[0])*(np.outer(y, z)+np.outer(z, y)))/a
            pieces = [(m, p.mean(0), q)]
        else:
            raise ValueError('Unsupported concept material element: '+e.type)
        for m, c, q in pieces:
            total += m; first += m*c; second += m*q
            by_component[e.pid] = by_component.get(e.pid, 0.)+m
    require(total > 0, 'No material mass.')
    cg = first/total
    inertia = np.trace(second)*np.eye(3)-second-total*(np.dot(cg, cg)*np.eye(3)-np.outer(cg, cg))
    return dict(mass_kg=float(total), cg_m=cg.tolist(), inertia_cg_kg_m2=inertia.tolist(),
                integration_method='TRIANGLE_AREA_AND_BEAM_VOLUME_WITH_SECTION_INERTIA',
                property_mass_kg={k: float(v) for k, v in by_component.items()})


def rotary_tensor(card, model):
    a, b, c, d, e, f = card.I
    tensor = np.array([[a, -b, -d], [-b, c, -e], [-d, -e, f]])
    if card.cid:
        beta = model.coords[card.cid].beta()
        tensor = beta.T@tensor@beta
    return tensor


def precheck(model):
    from Nastran.structure_sections import _connection_audit
    rows = _connection_audit(model)
    require(not any(r['status'] == 'FAIL' for r in rows), 'Concept material graph is disconnected.')
    require(set(model.materials) == {1} and not (model.caeros or model.trims or
            model.spcs or model.spcadds or model.mpcs or model.suport or model.suport1),
            'Unexpected mass, aero or analysis constraint in concept structure.')
    for c in model.masses.values():
        require(c.type == 'CONM2' and c.mass == 0. and c.cid >= 0 and np.linalg.norm(c.X) == 0. and
                np.linalg.eigvalsh(rotary_tensor(c, model)).min() >= -1e-8,
                'Only known structural rotary inertia with zero added mass is permitted.')
    used = {n for e in model.elements.values() for n in e.node_ids}
    require(used == set(model.nodes), 'Unused or detached concept GRID.')
    refs = [r.refgrid for r in model.rigid_elements.values()]
    require(len(refs) == len(set(refs)), 'Repeated dependent reference GRID.')
    supports = {n for r in model.rigid_elements.values() for group in r.Gijs for n in group}
    require(not set(refs).intersection(supports), 'RBE3 dependency chain or cycle in concept model.')
    for r in model.rigid_elements.values():
        ids = [n for group in r.Gijs for n in group]
        design, _ = rigid_patch_matrix([model.nodes[n].xyz for n in ids], model.nodes[r.refgrid].xyz)
        require(np.linalg.matrix_rank(design) == 6 and
                np.linalg.norm(np.linalg.pinv(design)@design-np.eye(6)) < 1e-8,
                'RBE3 patch cannot reproduce a complete rigid-body motion.')
    for p in model.properties.values():
        if p.type == 'PBEAM':
            require(p.A[0] > 0 and p.i1[0] > 0 and p.i2[0] > 0 and p.j[0] > 0 and
                    p.i1[0]*p.i2[0] > p.i12[0]**2, 'Invalid beam section stiffness.')
    lengths = [float(np.linalg.norm(model.nodes[e.node_ids[1]].xyz-model.nodes[e.node_ids[0]].xyz))
               for e in model.elements.values() if e.type == 'CBEAM']
    require(not lengths or min(lengths) > .001, 'Near-duplicate stations created a sub-mm concept beam.')
    return dict(status='PASS', connected_material_groups=1,
                model_counts=dict(grids=len(model.nodes), **dict(Counter(e.type for e in model.elements.values())),
                                  RBE3=len(model.rigid_elements), structural_rotary_inertia_cards=len(model.masses)),
                concentrated_mass_count=0, minimum_beam_length_m=min(lengths, default=0.),
                structural_rotary_inertia_status='ZERO_ADDED_MASS_BEAM_MATERIAL_ONLY')
