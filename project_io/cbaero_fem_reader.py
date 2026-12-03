"""Read native CBAERO MSH and CBTPS FEM/LOD data with original mesh identities."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from mesh.mesh_data import TecplotDataset, TecplotZoneData


@dataclass
class CbaeroSurface:
    node_ids: np.ndarray
    xyz: np.ndarray
    triangle_ids: np.ndarray
    connectivity: np.ndarray
    region_ids: np.ndarray
    pressure_pa: np.ndarray | None = None
    shear_pa: np.ndarray | None = None
    physical_regions: np.ndarray | None = None

    def triangles_xyz(self):
        indices = {int(n): i for i, n in enumerate(self.node_ids)}
        return self.xyz[[[indices[int(n)] for n in tri] for tri in self.connectivity]]


def _records(path):
    return [line.replace(',', ' ').split() for line in Path(path).read_text(encoding='utf-8-sig').splitlines()
            if line.strip() and not line.lstrip().startswith('#')]


def _integers(rows):
    values = np.asarray(rows, dtype=float)
    if not np.isfinite(values).all() or not np.array_equal(values, np.round(values)):
        raise ValueError('Mesh IDs and connectivity must be finite integers.')
    return values.astype(np.int64)


def read_fem(path, lod_path=None):
    rows = _records(path)
    if not rows or len(rows[0]) != 2:
        raise ValueError('Expected the native CBTPS node / triangle counts.')
    n, e = _integers(rows[0])
    if n <= 0 or e <= 0 or len(rows) != 1+n+e:
        raise ValueError('FEM record counts are inconsistent.')
    nodes = rows[1:1+n]; tris = rows[1+n:]
    if any(len(r) != 4 for r in nodes) or any(len(r) != 5 for r in tris):
        raise ValueError('Malformed native FEM node / triangle record.')
    ids = _integers([r[0] for r in nodes]); elements = _integers(tris)
    xyz = np.asarray([r[1:] for r in nodes], dtype=float)
    if (len(set(ids)) != n or len(set(elements[:, 0])) != e or min(ids) <= 0
            or min(elements[:, 0]) <= 0 or not np.isfinite(xyz).all()
            or not set(elements[:, 1:4].ravel()).issubset(ids)):
        raise ValueError('Duplicate, missing, non-positive or non-finite FEM identities / coordinates.')
    mesh = CbaeroSurface(ids, xyz, elements[:, 0], elements[:, 1:4], elements[:, 4])
    points = mesh.triangles_xyz()
    if np.any(np.linalg.norm(np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]), axis=1) <= 1e-12):
        raise ValueError('Degenerate FEM triangle.')
    if lod_path is not None:
        loads = _records(lod_path)
        if len(loads) != e or any(len(r) != 5 for r in loads):
            raise ValueError('LOD coverage differs from the FEM triangles.')
        load_ids = _integers([r[0] for r in loads])
        if len(set(load_ids)) != e or set(load_ids) != set(mesh.triangle_ids):
            raise ValueError('LOD has duplicate or missing triangle IDs.')
        values = np.asarray([r[1:] for r in loads], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Non-finite LOD pressure / shear.')
        lookup = {int(n): i for i, n in enumerate(load_ids)}
        values = values[[lookup[int(n)] for n in mesh.triangle_ids]]
        mesh.pressure_pa, mesh.shear_pa = values[:, 0], values[:, 1:]
    return mesh


def read_native_msh(path):
    words = Path(path).read_text().split()
    n, e, unused = _integers(words[:3])
    if unused != 0 or len(words) != 3+3*n+5*e:
        raise ValueError('Unsupported native CBAERO MSH layout.')
    xyz = np.asarray(words[3:3+3*n], float).reshape(3, n).T
    conn = _integers(words[3+3*n:3+3*n+3*e]).reshape(e, 3)
    tags = _integers(words[3+3*n+3*e:]).reshape(e, 2)
    return CbaeroSurface(np.arange(1, n+1), xyz, np.arange(1, e+1), conn, tags[:, 1])


def match_mesh(reference, current, tolerance_m=5e-6):
    """Return current->reference node / triangle row indices after geometric checks."""
    if len(reference.node_ids) != len(current.node_ids) or len(reference.triangle_ids) != len(current.triangle_ids):
        raise ValueError('Surface mesh sizes differ.')
    distances, indices = cKDTree(reference.xyz).query(current.xyz)
    if distances.max() > tolerance_m or len(set(indices)) != len(indices):
        raise ValueError('Surface coordinates do not have a unique geometric correspondence.')
    nodes = {int(n): int(reference.node_ids[i]) for n, i in zip(current.node_ids, indices)}
    triangles = {tuple(sorted(map(int, tri))): i for i, tri in enumerate(reference.connectivity)}
    if len(triangles) != len(reference.triangle_ids):
        raise ValueError('Duplicate reference surface triangle.')
    try:
        matched = np.asarray([triangles[tuple(sorted(nodes[int(n)] for n in tri))]
                              for tri in current.connectivity])
    except KeyError as exc:
        raise ValueError('Surface triangle topology differs.') from exc
    if len(set(matched)) != len(matched):
        raise ValueError('Surface triangles do not map one to one.')
    return indices, matched


def read_cbaero_fem(path, *, lod_path=None, region_mesh=None, region_map=None):
    mesh = read_fem(path, lod_path)
    regions = mesh.region_ids
    if region_mesh is not None:
        source = read_native_msh(region_mesh)
        _, matched = match_mesh(source, mesh)
        regions = source.region_ids[matched]
    zones = _surface_zones(mesh, regions, region_map, 'native_fem_region_ids')
    return TecplotDataset(zones, ['X', 'Y', 'Z', 'Pressure'], str(Path(path).resolve()),
        metadata=dict(input_format='cbaero_fem', coordinate_units='m', pressure_units='Pa',
                      node_count=len(mesh.node_ids), triangle_count=len(mesh.triangle_ids),
                      physical_region_source=str(region_mesh) if region_mesh else 'FEM'))


def read_cbaero_msh(path):
    """Read native CBAERO geometry, keeping numeric regions for config mapping."""
    mesh = read_native_msh(path)
    if (len(mesh.node_ids) < 3 or len(mesh.triangle_ids) < 1
            or not np.isfinite(mesh.xyz).all()
            or not set(mesh.connectivity.ravel()).issubset(mesh.node_ids)):
        raise ValueError('Invalid native CBAERO coordinates or triangle connectivity.')
    points = mesh.triangles_xyz()
    if np.any(np.linalg.norm(np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]), axis=1) <= 1e-12):
        raise ValueError('Degenerate native CBAERO triangle.')
    zones = _surface_zones(mesh, mesh.region_ids, None, 'native_msh_region_ids')
    return TecplotDataset(zones, ['X', 'Y', 'Z'], str(Path(path).resolve()),
        metadata=dict(input_format='cbaero_msh', coordinate_units='m',
                      node_count=len(mesh.node_ids), triangle_count=len(mesh.triangle_ids),
                      physical_region_source='MSH'))


def _surface_zones(mesh, regions, region_map, native_region_key):
    names = {int(k): str(v) for k, v in (region_map or {}).items()}
    zones = []
    for zone_index, region in enumerate(sorted(set(regions)), 1):
        selected = np.flatnonzero(regions == region)
        required = sorted(set(mesh.connectivity[selected].ravel()))
        local = {int(n): i+1 for i, n in enumerate(required)}
        node_index = {int(n): i for i, n in enumerate(mesh.node_ids)}
        zones.append(TecplotZoneData(zone_index=zone_index,
            zone_name=names.get(int(region), f'region_{region}'), zone_type='FETRIANGLE',
            element_type='CTRIA3', nodes=[tuple(mesh.xyz[node_index[int(n)]]) for n in required],
            pressures=[] if mesh.pressure_pa is None else mesh.pressure_pa[selected].tolist(),
            elements=[tuple(local[int(n)] for n in tri) for tri in mesh.connectivity[selected]],
            node_count=len(required), element_count=len(selected),
            pressure_location='none' if mesh.pressure_pa is None else 'cell-centered',
            extra_variables={'source_node_ids': required,
                             'source_triangle_ids': mesh.triangle_ids[selected].tolist(),
                             native_region_key: mesh.region_ids[selected].tolist()}))
    return zones
