"""Three flutter meshes sharing parent geometry and structural interpolation."""

from __future__ import annotations

import copy
import math

import numpy as np

from Nastran.caero_convergence import nested_refinement
from Nastran.caero_model import patch_box_geometry


ALIGNMENT_TOLERANCE = 1e-5
BOX_BUDGET = 16000


def _fractions(patch):
    return (patch.span_fractions or np.linspace(0., 1., patch.nspan+1).tolist(),
            patch.chord_fractions or np.linspace(0., 1., patch.nchord+1).tolist())


def _number(model, config, *, children=False):
    eid = config.caero_id_offset
    set_id = max(model.spline_structural_nodes)+1
    spline_id = max(p.spline_id for p in model.patches)+1
    for p in model.patches:
        p.eid = eid
        p.box_ids = list(range(eid, eid+p.nspan*p.nchord))
        eid = p.box_ids[-1]+100
        if children:
            nodes = model.spline_structural_nodes[p.parent_set_id]
            p.set_id, p.spline_id = set_id, spline_id
            model.spline_structural_nodes[set_id] = list(nodes)
            set_id += 1
            spline_id += 1


def coarse_mesh(medium, config):
    model = copy.deepcopy(medium)
    for p in model.patches:
        if p.nspan % 2 or p.nchord % 2:
            raise ValueError('Medium grid is not a reversible nested refinement.')
        p.parent_eid, p.parent_set_id = p.eid, p.set_id
        span, chord = _fractions(p)
        p.span_fractions, p.chord_fractions = span[::2], chord[::2]
        p.nspan //= 2
        p.nchord //= 2
        if p.nchord < 4:
            raise ValueError('Coarse mesh would have fewer than four boxes per chord.')
    _number(model, config)
    return model


def _span_edges(model, component):
    return sorted({float(p.p1[1]+f*(p.p4[1]-p.p1[1]))
                   for p in model.patches if p.component_name == component
                   for f in _fractions(p)[0]})


def _tip_regions(medium, component):
    patches = [p for p in medium.patches if p.component_name == component]
    threshold = .05*max(max(p.x12, p.x43) for p in patches)
    regions, area = [], 0.
    for p in patches:
        c0, c1 = p.x12, p.x43
        if min(c0, c1) >= threshold:
            continue
        if max(c0, c1) < threshold:
            a, b = 0., 1.
        else:
            crossing = (threshold-c0)/(c1-c0)
            a, b = (0., crossing) if c0 < c1 else (crossing, 1.)
        ca, cb = c0+a*(c1-c0), c0+b*(c1-c0)
        area += p.area*(b-a)*(ca+cb)/(c0+c1)
        regions.append((p.p1[1]+a*(p.p4[1]-p.p1[1]), p.p1[1]+b*(p.p4[1]-p.p1[1])))
    allowed = area <= .001*sum(p.area for p in patches)
    return regions if allowed else [], area if allowed else 0.


def wake_pairs(medium):
    names = {p.component_name for p in medium.patches}
    return [(side+'_wing', side+suffix) for side in ('l', 'r')
            for suffix in ('_aileron', '_ctsurf') if side+'_wing' in names and side+suffix in names]


def wake_audit(model, medium):
    rows = []
    for up, down in wake_pairs(medium):
        upstream = _span_edges(model, up)
        downstream = _span_edges(model, down)
        tips, area = _tip_regions(medium, down)
        lo, hi = max(min(upstream), min(downstream)), min(max(upstream), max(downstream))
        for source, target, direction in [(upstream, downstream, 'upstream_to_downstream'),
                                           (downstream, upstream, 'downstream_to_upstream')]:
            for y in source:
                if y < lo-ALIGNMENT_TOLERANCE or y > hi+ALIGNMENT_TOLERANCE:
                    continue
                error = min(abs(y-v) for v in target)
                tip = any(a-ALIGNMENT_TOLERANCE <= y <= b+ALIGNMENT_TOLERANCE for a, b in tips)
                rows.append(dict(upstream=up, downstream=down, direction=direction, y_m=y,
                    alignment_error_m=error, tip_exception_area_m2=area,
                    status='PASS' if error <= ALIGNMENT_TOLERANCE else
                           'WARN_TIP_ALIGNMENT' if tip else 'FAIL'))
    return rows


def _insert(cuts, p, y):
    fraction = (y-p.p1[1])/(p.p4[1]-p.p1[1])
    if not 0. < fraction < 1.:
        return False
    tolerance = ALIGNMENT_TOLERANCE/abs(p.p4[1]-p.p1[1])
    if min(abs(fraction-f) for f in cuts[p.eid]) <= tolerance:
        return False
    cuts[p.eid].append(float(fraction))
    cuts[p.eid].sort()
    return True


def _coordinate(cuts, parents, candidate):
    changed = False
    for row in wake_audit(candidate, parents):
        if row['status'] != 'FAIL':
            continue
        for p in parents.patches:
            if p.component_name in {row['upstream'], row['downstream']}:
                changed = _insert(cuts, p, row['y_m']) or changed
    return changed


def _initial_wake_divisions(cuts, parents, nested):
    # Coordinate non-geometric divisions before taking their union: unrelated
    # uniform grids otherwise create tiny gaps and excessive chord subdivisions.
    for upstream,downstream in wake_pairs(parents):
        edges = _span_edges(nested,upstream)
        for p in parents.patches:
            if p.component_name != downstream:
                continue
            lo,hi = sorted((p.p1[1],p.p4[1]))
            if lo < min(edges)-ALIGNMENT_TOLERANCE or hi > max(edges)+ALIGNMENT_TOLERANCE:
                continue
            common = [y for y in edges if lo+ALIGNMENT_TOLERANCE < y < hi-ALIGNMENT_TOLERANCE]
            if len(common)+1 >= len(cuts[p.eid])-1:
                cuts[p.eid] = sorted([0.,1.]+[(y-p.p1[1])/(p.p4[1]-p.p1[1]) for y in common])


def _cells(parent, cuts, chord, limit):
    queue = [(a, b, list(chord), 0) for a, b in zip(cuts, cuts[1:])]
    result = []
    span = np.linalg.norm(np.asarray(parent.p4[1:])-parent.p1[1:])
    while queue:
        a, b, fractions, depth = queue.pop()
        if (len(fractions)-1 + sum(len(item[2])-1 for item in queue)
                + sum(p.nchord for p in result)) > BOX_BUDGET:
            raise ValueError(f'Fine mesh exceeds the finite {BOX_BUDGET}-box budget.')
        if depth > 32:
            raise ValueError('Fine mesh cannot satisfy quality without a degenerate subdivision.')
        c0 = parent.x12+a*(parent.x43-parent.x12)
        c1 = parent.x12+b*(parent.x43-parent.x12)
        dy = span*(b-a)
        widths = np.diff(fractions)
        bad_chord = (max(c0,c1)*widths >= limit) | (max(c0,c1)*widths > 3.*dy*(1+1e-10))
        if bad_chord.any():
            maximum = min(np.nextafter(limit,0.),3.*dy)
            divisions = np.maximum(1,np.ceil(max(c0,c1)*widths/maximum).astype(int))
            if int(divisions.sum()) > BOX_BUDGET:
                raise ValueError(f'Fine mesh exceeds the finite {BOX_BUDGET}-box budget.')
            new = [value for lo,hi,n in zip(fractions[:-1],fractions[1:],divisions)
                   for value in np.linspace(lo,hi,int(n)+1)[:-1]]+[fractions[-1]]
            queue.append((a,b,new,depth+1))
            continue
        if dy > 3.*min(c0,c1)*min(widths)*(1+1e-10):
            mid = (a+b)/2
            queue.extend([(a,mid,fractions,depth+1),(mid,b,fractions,depth+1)])
            continue
        p = copy.deepcopy(parent)
        vector = np.asarray(parent.p4)-parent.p1
        p.p1 = tuple(np.asarray(parent.p1)+a*vector)
        p.p4 = tuple(np.asarray(parent.p1)+b*vector)
        p.x12, p.x43 = c0, c1
        p.parent_eid, p.parent_set_id = parent.eid, parent.set_id
        p.nspan, p.nchord = 1, len(fractions)-1
        p.span_fractions, p.chord_fractions = [0.,1.], fractions
        p.area = parent.area*(b-a)*(c0+c1)/(parent.x12+parent.x43)
        p.baseline_area = p.area
        result.append(p)
    return sorted(result, key=lambda p:p.p1[1])


def fine_mesh(medium, config, f_max, min_velocity):
    if (not math.isfinite(f_max) or f_max <= 0
            or not math.isfinite(min_velocity) or min_velocity <= 0):
        raise ValueError('Fine mesh requires a positive audited f_max and velocity.')
    variant = copy.deepcopy(config)
    variant.caero_convergence_max_boxes = BOX_BUDGET
    nested = nested_refinement(medium, variant)
    cuts = {p.eid:list(_fractions(n)[0]) for p,n in zip(medium.patches,nested.patches)}
    chords = {p.eid:list(_fractions(n)[1]) for p,n in zip(medium.patches,nested.patches)}
    _initial_wake_divisions(cuts,medium,nested)
    candidate = copy.deepcopy(nested)
    for p in candidate.patches:
        # nested_refinement renumbers EIDs; match the unchanged parent geometry.
        parent = next(v for v in medium.patches if v.set_id == p.set_id)
        p.span_fractions = cuts[parent.eid]
        p.nspan = len(p.span_fractions)-1
    limit = .08*min_velocity/f_max
    for _ in range(16):
        _coordinate(cuts, medium, candidate)
        candidate = copy.deepcopy(medium)
        candidate.patches = []
        count = 0
        for p in medium.patches:
            children = _cells(p,cuts[p.eid],chords[p.eid],limit)
            count += sum(child.nchord for child in children)
            if count > BOX_BUDGET:
                raise ValueError(f'Fine mesh needs {count} boxes; finite budget is {BOX_BUDGET}.')
            candidate.patches.extend(children)
        added = False
        by_id = {p.eid:p for p in medium.patches}
        for p in candidate.patches:
            for y in (p.p1[1], p.p4[1]):
                added = _insert(cuts,by_id[p.parent_eid],y) or added
        added = _coordinate(cuts,medium,candidate) or added
        if not added:
            _number(candidate,config,children=True)
            return candidate
    raise ValueError('Tail-wake coordination failed to stabilize within the finite mesh budget.')


def geometry_audit(model, medium):
    parents = {p.eid:p for p in medium.patches}
    rows = []
    for eid, parent in parents.items():
        children = [p for p in model.patches if (p.parent_eid or p.eid) == eid]
        intervals, valid = [], bool(children)
        for p in children:
            a = (p.p1[1]-parent.p1[1])/(parent.p4[1]-parent.p1[1])
            b = (p.p4[1]-parent.p1[1])/(parent.p4[1]-parent.p1[1])
            intervals.append((a,b))
            valid = valid and model.spline_structural_nodes[p.set_id] == medium.spline_structural_nodes[parent.set_id]
            for f, point, chord in [(a,p.p1,p.x12),(b,p.p4,p.x43)]:
                expected = np.asarray(parent.p1)+f*(np.asarray(parent.p4)-parent.p1)
                valid = valid and np.linalg.norm(np.asarray(point)-expected)<1e-8
                valid = valid and abs(chord-(parent.x12+f*(parent.x43-parent.x12)))<1e-8
        intervals.sort()
        valid = valid and intervals[0][0] >= -1e-10 and abs(intervals[0][0])<1e-10
        valid = valid and abs(intervals[-1][1]-1)<1e-10
        valid = valid and all(abs(a[1]-b[0])<1e-10 for a,b in zip(intervals,intervals[1:]))
        area_error = abs(sum(p.area for p in children)/parent.area-1)
        rows.append(dict(component=parent.component_name,parent_caero=eid,children=len(children),
                         area_relative_error=area_error, status='PASS' if valid and area_error<1e-10 else 'FAIL'))
    return rows


def quality_audit(model, medium, f_max, velocity):
    rows = []
    limit = .08*velocity/f_max
    for p in model.patches:
        span, chord = _fractions(p)
        for i,j,_,dy,aspect in patch_box_geometry(p):
            c0 = p.x12+span[i]*(p.x43-p.x12)
            c1 = p.x12+span[i+1]*(p.x43-p.x12)
            dx = max(c0,c1)*(chord[j+1]-chord[j])
            passed = p.area>0 and dy>0 and dx>0 and p.nchord>=4 and aspect<=3.000001 and dx<limit
            rows.append(dict(component=p.component_name,caero_id=p.eid,parent_caero=p.parent_eid or p.eid,
                box_id=p.box_ids[i*p.nchord+j],nchord=p.nchord,chord_length_max_m=dx,
                span_length_m=dy,aspect_ratio=aspect,f_max_hz=f_max,chord_limit_m=limit,
                status='PASS' if passed else 'FAIL'))
    return rows
