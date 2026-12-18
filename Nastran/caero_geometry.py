"""Conforming streamwise strips of a triangulated surface planform."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union


def projected_planform(triangles):
    polygons = [Polygon([(p[0], p[1]) for p in triangle]) for triangle in triangles]
    region = unary_union([p for p in polygons if p.area > 1e-12])
    # Floating-point seams between coincident upper/lower triangles are not physical holes.
    region = region.buffer(1e-8, join_style=2).buffer(-1e-8, join_style=2)
    if region.is_empty or not region.is_valid:
        raise ValueError('The aerodynamic Zone has an invalid projected planform.')
    return region


def section_intervals(region, y):
    xmin, _, xmax, _ = region.bounds
    intersection = region.intersection(LineString([(xmin - 1, y), (xmax + 1, y)]))
    pending = [intersection]
    intervals = []
    while pending:
        geometry = pending.pop()
        if hasattr(geometry, 'geoms'):
            pending.extend(geometry.geoms)
        elif geometry.geom_type == 'LineString' and geometry.length > 1e-10:
            intervals.append((geometry.bounds[0], geometry.bounds[2]))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]+1e-7:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def boundary_stations(region):
    polygons = list(region.geoms) if hasattr(region, 'geoms') else [region]
    values = sorted(y for polygon in polygons for ring in (polygon.exterior, *polygon.interiors)
                    for _, y in ring.coords)
    stations = []
    for y in values:
        if not stations or y - stations[-1] > 1e-7:
            stations.append(y)
    return stations


class SurfaceMidplane:
    def __init__(self, triangles):
        points = np.asarray(triangles, dtype=float)
        xy = points[:, :, :2]
        matrix = np.stack((xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]), axis=2)
        valid = np.abs(np.linalg.det(matrix)) > 1e-14
        self.points = points[valid]
        self.origin = xy[valid, 0]
        self.inverse = np.linalg.inv(matrix[valid])
        self.fallback = float(np.mean(points[:, :, 2]))

    def height(self, x, y):
        uv = np.einsum('nij,nj->ni', self.inverse, np.array([x, y]) - self.origin)
        weights = np.column_stack((1 - uv.sum(axis=1), uv))
        valid = np.all(weights >= -1e-6, axis=1)
        if not valid.any():
            return self.fallback
        heights = np.sum(weights[valid] * self.points[valid, :, 2], axis=1)
        return float((heights.min() + heights.max()) / 2)


def _inscribed_strips(region, y0, y1, mean_chord):
    epsilon = min(1e-6, (y1-y0)*1e-3)
    first = section_intervals(region, y0+epsilon)
    second = section_intervals(region, y1-epsilon)
    if not first or len(first) != len(second):
        raise ValueError('Unresolved change of projected aerodynamic interval topology.')
    slope = (np.asarray(second)-first)/(y1-y0-2*epsilon)
    edges0 = np.asarray(first)-epsilon*slope
    edges1 = np.asarray(second)+epsilon*slope
    samples = [y0+epsilon, y1-epsilon]
    samples.extend(y for y in boundary_stations(region) if y0+epsilon < y < y1-epsilon)
    # The true edges are piecewise linear, so their extrema occur at boundary vertices.
    samples = sorted(set(samples))
    corrections = np.zeros_like(edges0)
    error = 0.
    for y in samples:
        actual = section_intervals(region, y)
        if len(actual) != len(first):
            raise ValueError('A fitted strip would bridge a disconnected Zone interval.')
        eta = (y-y0)/(y1-y0)
        predicted = edges0 + eta*(edges1-edges0)
        difference = np.asarray(actual)-predicted
        error = max(error, float(np.abs(difference).max()))
        corrections[:, 0] = np.maximum(corrections[:, 0], difference[:, 0])
        corrections[:, 1] = np.minimum(corrections[:, 1], difference[:, 1])
    edges0 += corrections
    edges1 += corrections
    result = []
    for a, b in zip(edges0, edges1):
        lower, upper = 0., 1.
        c0, c1 = a[1]-a[0], b[1]-b[0]
        minimum = min(mean_chord*.001, max(c0, c1)*.01)
        if max(c0, c1) <= 0.:
            raise ValueError('An inscribed CAERO strip has no positive chord.')
        if c0 < minimum:
            lower = (minimum-c0)/(c1-c0)
        if c1 < minimum:
            upper = (c0-minimum)/(c0-c1)
        if lower >= upper:
            raise ValueError('An inscribed CAERO strip is degenerate.')
        ys = [y0+(y1-y0)*eta for eta in (lower, upper)]
        es = [a+(b-a)*eta for eta in (lower, upper)]
        polygon = Polygon([(es[0][0], ys[0]), (es[0][1], ys[0]),
                           (es[1][1], ys[1]), (es[1][0], ys[1])])
        if polygon.area <= 1e-10 or polygon.difference(region.buffer(2e-7)).area > 1e-7:
            raise ValueError('A CAERO strip crosses outside its actual Zone.')
        result.append((ys[0], ys[1], *es[0], *es[1], polygon))
    occupied = region.intersection(box(region.bounds[0]-1, y0, region.bounds[2]+1, y1))
    error = _polygonal_boundary(occupied).hausdorff_distance(_polygonal_boundary(unary_union([s[-1] for s in result])))
    return result, error


def _polygonal_boundary(geom):
    """Return boundary of polygonal component(s), handling Shapely GeometryCollection cleanly."""
    if geom.geom_type == 'GeometryCollection':
        polys = [g for g in geom.geoms if g.geom_type in ('Polygon', 'MultiPolygon') and not g.is_empty]
        if not polys:
            raise ValueError('No polygonal region available for CAERO boundary check.')
        geom = unary_union(polys)
    if geom.boundary is None or geom.boundary.is_empty:
        raise ValueError('Empty polygonal boundary for CAERO strip.')
    return geom.boundary


def _fit_summary(original, strips, mean_chord):
    mesh_region = unary_union([item[-1] for item in strips])
    return {'projected_area_m2': original.area, 'caero_area_m2': mesh_region.area,
            'area_error_ratio': abs(mesh_region.area-original.area)/original.area,
            'missing_area_ratio': original.difference(mesh_region).area/original.area,
            'outside_area_ratio': mesh_region.difference(original).area/original.area,
            'overlap_area_ratio': (sum(s[-1].area for s in strips)-mesh_region.area)/original.area,
            'boundary_fit_error_ratio': _polygonal_boundary(original).hausdorff_distance(_polygonal_boundary(mesh_region))/mean_chord}


def _fit_stations(original, stations, mean_chord, distance):
    strips = []
    i = 0
    while i < len(stations)-1:
        chosen = None
        for j in range(len(stations)-1, i, -1):
            try:
                candidate, error = _inscribed_strips(original, stations[i], stations[j], mean_chord)
            except ValueError:
                continue
            if error <= max(2*distance, mean_chord*.001)+1e-7:
                chosen = j, candidate
                break
        if chosen is None:
            raise ValueError('No topology-preserving inscribed CAERO strip could be fitted.')
        i, candidate = chosen
        strips.extend(candidate)
    return strips


def fitted_strips(triangles, tolerance_ratio=0.01, simplification_ratio=.0025,
                  max_simplification_ratio=.005):
    original = projected_planform(triangles)
    xmin, ymin, xmax, ymax = original.bounds
    mean_chord = original.area / (ymax - ymin)
    last_error = None
    candidates = []
    for ratio in (simplification_ratio, max_simplification_ratio, simplification_ratio/2,
                  simplification_ratio/4, 0.):
        distance = mean_chord*ratio
        region = original.simplify(distance, preserve_topology=True)
        raw_stations = boundary_stations(region)
        stations = list(raw_stations)
        # Only end fragments can be inset; interior topology events are never discarded.
        while len(stations) > 2 and stations[1]-ymin <= distance:
            stations.pop(0)
        while len(stations) > 2 and ymax-stations[-2] <= distance:
            stations.pop()
        station_options = [stations]
        if len(raw_stations) > 2:
            tiny_start = raw_stations[1]-ymin < mean_chord*max_simplification_ratio
            tiny_end = ymax-raw_stations[-2] < mean_chord*max_simplification_ratio
            if tiny_start or tiny_end:
                inset = .9*mean_chord*tolerance_ratio
                a = ymin+inset if tiny_start else ymin
                b = ymax-inset if tiny_end else ymax
                if a < b:
                    station_options.append([a, *[y for y in raw_stations if a < y < b], b])
        for stations in station_options:
            try:
                strips = _fit_stations(original, stations, mean_chord, distance)
                summary = _fit_summary(original, strips, mean_chord)
                if max(summary['area_error_ratio'], summary['missing_area_ratio']) > .03 or summary['boundary_fit_error_ratio'] > tolerance_ratio:
                    raise ValueError(f'CAERO Zone fit failed: {summary}')
                summary['simplification_ratio'] = ratio
                summary['minimum_strip_span_m'] = min(s[1]-s[0] for s in strips)
                candidates.append((strips, original, summary))
            except ValueError as error:
                last_error = error
        if candidates and ratio == max_simplification_ratio:
            break
    if candidates:
        return min(candidates, key=lambda c:(len(c[0]), -c[2]['minimum_strip_span_m'],
                                            c[2]['boundary_fit_error_ratio']))
    raise last_error


def planform_reference(regions):
    region = unary_union(regions)
    ymin, ymax = region.bounds[1], region.bounds[3]
    stations = boundary_stations(region)
    integral = 0.0
    for a, b in zip(stations, stations[1:]):
        if b - a <= 1e-10:
            continue
        # Gaussian quadrature is exact for the squared linear section chords.
        for eta in (0.5 - 1 / (2 * np.sqrt(3)), 0.5 + 1 / (2 * np.sqrt(3))):
            intervals = section_intervals(region, a + eta * (b - a))
            integral += 0.5 * (b - a) * sum((te - le) ** 2 for le, te in intervals)
    return integral / region.area, ymax - ymin, region.area
