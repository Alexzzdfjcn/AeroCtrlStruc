"""Reference-material coordinates driven by the actual trilinear Sculptor volumes."""

import re
from pathlib import Path

import numpy as np


CORNERS = np.array([[i % 2, (i // 2) % 2, i // 4] for i in range(8)])


def shape_functions(uvw):
    terms = np.where(CORNERS[None, :, :], uvw[:, None, :], 1-uvw[:, None, :])
    weights = np.prod(terms, axis=2)
    derivatives = np.stack([np.prod(terms[:, :, [k for k in range(3) if k != j]], axis=2)
                            * (2*CORNERS[None, :, j]-1) for j in range(3)], axis=2)
    return weights, derivatives


def rotation_matrix(axis, degrees):
    axis = np.asarray(axis, dtype=float)
    axis = axis/np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = np.deg2rad(degrees)
    return np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)


def polar_rotation(jacobian):
    u, _, vt = np.linalg.svd(jacobian)
    rotation = u@vt
    if np.any(np.linalg.det(rotation) <= 0):
        raise ValueError('The material map has an inverted local rotation.')
    return rotation


class SculptorMaterialMap:
    """Map reference points, not a time-dependent morphing trajectory.

    Only active 2x2x2 cages are supported. The source Sculptor file defines the
    control-point groups, axes and millimetre translations; labels are not
    reinterpreted as physical aircraft rotation angles.
    """
    def __init__(self, cages):
        self.cages = [(name, np.asarray(a, float), np.asarray(b, float)) for name, a, b in cages]
        for name, a, b in self.cages:
            if a.shape != (8, 3) or b.shape != (8, 3) or not np.isfinite([a, b]).all():
                raise ValueError('Active Sculptor cages require eight finite control points: '+name)

    @classmethod
    def from_files(cls, volume_path, definition_path):
        text = Path(volume_path).read_text(encoding='utf-8-sig')
        definition = Path(definition_path).read_text(encoding='utf-8-sig')
        parameters = [(n, float(v)) for n, v in re.findall(r'deform_by_group\s+(\S+)\s+(\S+)', definition)]
        cages, dimensions = {}, {}
        for block in re.findall(r'(?m)^NUB \d+\s*$(.*?)^ENDNUB', text, re.S | re.M):
            name = re.search(r'(?m)^NAME (.*)$', block).group(1).strip()
            dimensions[name] = list(map(int, re.search(r'NUBCPT (.*)', block).group(1).split()))
            rows = re.search(r'(?m)^CPT\s*$(.*?)^ENDCPT', block, re.S | re.M).group(1).strip().splitlines()
            original = np.array([list(map(float, line.split()[1:4])) for line in rows])/1000
            cages[name] = [original, original.copy()]
        lines = text.splitlines()
        for name, value in parameters:
            if value == 0:
                continue
            index = next(i for i, line in enumerate(lines) if line.strip() == name)
            fields = np.array(list(map(float, lines[index+1].split())))
            for line in lines[index+2:]:
                if not line.startswith('\t\t'):
                    break
                number, flags, cage = re.match(r'\s*(\d+)\(([^)]+)\) \(([^)]+)\)', line).groups()
                if dimensions[cage] != [2, 2, 2]:
                    raise ValueError('Active non-trilinear Sculptor cage: '+cage)
                point = cages[cage][1][int(number)-1]
                if int(fields[0]) == 20:
                    origin = fields[-6:-3]/1000
                    point[:] = rotation_matrix(fields[-3:], value)@(point-origin)+origin
                elif int(fields[0]) == 10:
                    point[:] += value/1000*np.array(list(map(float, flags.split(',')[:3])))
                else:
                    raise ValueError('Unsupported active Sculptor group: '+name)
        return cls([(name, a, b) for name, (a, b) in cages.items() if np.max(abs(a-b)) > 1e-13])

    def apply(self, points, *, jacobian=False):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        mapped = points.copy()
        gradient = np.broadcast_to(np.eye(3), (len(points), 3, 3)).copy()
        for name, original, deformed in self.cages:
            candidates = np.flatnonzero(np.all((points >= original.min(axis=0)-1e-7) &
                                               (points <= original.max(axis=0)+1e-7), axis=1))
            if not len(candidates):
                continue
            local_points = points[candidates]
            uvw = np.full_like(local_points, .5)
            for iteration in range(16):
                weights, derivatives = shape_functions(uvw)
                source_jacobian = np.einsum('nij,ik->nkj', derivatives, original)
                correction = np.linalg.solve(source_jacobian, weights@original-local_points)
                uvw -= correction
                if np.max(np.linalg.norm(correction, axis=1), initial=0.) < 1e-12:
                    break
            inside = np.all((uvw >= -1e-7) & (uvw <= 1+1e-7), axis=1)
            if not inside.any():
                continue
            weights, derivatives = shape_functions(uvw[inside])
            delta = deformed-original
            indices = candidates[inside]
            if np.max(np.linalg.norm(weights@original-local_points[inside], axis=1)) > 1e-9:
                raise ValueError('Sculptor material coordinates did not converge: '+name)
            mapped[indices] += weights@delta
            source_jacobian = np.einsum('nij,ik->nkj', derivatives, original)
            change_jacobian = np.einsum('nij,ik->nkj', derivatives, delta)
            gradient[indices] += change_jacobian@np.linalg.inv(source_jacobian)
        if not np.isfinite(mapped).all() or np.any(np.linalg.det(gradient) <= 0):
            raise ValueError('The Sculptor material mapping is nonfinite or folded.')
        return (mapped, gradient) if jacobian else mapped


def transform_structure(model, material_map):
    """Retain material/connection identities and rotate beam section orientations."""
    ids = list(model.nodes)
    original = np.array([model.nodes[n].xyz for n in ids])
    mapped, gradient = material_map.apply(original, jacobian=True)
    positions = dict(zip(ids, original))
    rotations = polar_rotation(gradient)
    local_rotation = dict(zip(ids, rotations))
    for element in model.elements.values():
        if element.type != 'CBEAM':
            continue
        if element.g0 is not None or element.offt not in (None, 'GGG'):
            raise ValueError('Beam map requires explicit BASIC orientation vectors.')
        element.x = local_rotation[element.ga]@element.x
        for field, nid in [('wa', element.ga), ('wb', element.gb)]:
            offset = np.asarray(getattr(element, field))
            if np.linalg.norm(offset):
                origin = positions[nid]
                setattr(element, field, material_map.apply([origin+offset])[0]-material_map.apply([origin])[0])
    for nid, point in zip(ids, mapped):
        model.nodes[nid].xyz = point
    return dict(grid_count=len(ids), maximum_displacement_m=float(np.linalg.norm(mapped-original, axis=1).max()),
                minimum_jacobian_determinant=float(np.linalg.det(gradient).min()),
                maximum_jacobian_determinant=float(np.linalg.det(gradient).max()))
