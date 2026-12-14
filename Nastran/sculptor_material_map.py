"""Reference-material coordinates driven by linear/quadratic Sculptor volumes."""

import re
from pathlib import Path

import numpy as np


CORNERS = np.array([[i % 2, (i // 2) % 2, i // 4] for i in range(8)])


def shape_functions(uvw, dimensions=(2, 2, 2)):
    if tuple(dimensions) == (2, 3, 2):
        i, j, k = np.array([[n % 2, (n // 2) % 3, n // 6] for n in range(12)]).T
        u, v, w = uvw.T
        span = np.column_stack(((1-v)**2, 2*v*(1-v), v**2))[:, j]
        dspan = np.column_stack((-2*(1-v), 2-4*v, 2*v))[:, j]
        chord = np.where(i, u[:, None], 1-u[:, None])
        height = np.where(k, w[:, None], 1-w[:, None])
        return chord*span*height, np.stack(((2*i-1)*span*height,
            chord*dspan*height, chord*span*(2*k-1)), axis=2)
    if tuple(dimensions) != (2, 2, 2):
        raise ValueError('Supported Sculptor cage dimensions are 2x2x2 and 2x3x2.')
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

    Active 2x2x2 and 2x3x2 cages are supported. The source Sculptor file defines the
    control-point groups, axes and millimetre translations; labels are not
    reinterpreted as physical aircraft rotation angles.
    """
    def __init__(self, cages):
        self.cages = [(name, np.asarray(a, float), np.asarray(b, float)) for name, a, b in cages]
        for name, a, b in self.cages:
            if a.shape not in ((8, 3), (12, 3)) or b.shape != a.shape or not np.isfinite([a, b]).all():
                raise ValueError('Active Sculptor cages require eight or twelve finite control points: '+name)

    @classmethod
    def from_files(cls, volume_path, definition_path):
        text = Path(volume_path).read_text(encoding='utf-8-sig')
        definition = Path(definition_path).read_text(encoding='utf-8-sig')
        parameters = [(n, float(v)) for n, v in re.findall(r'deform_by_group\s+(\S+)\s+(\S+)', definition)]
        cages, dimensions, degrees = {}, {}, {}
        for block in re.findall(r'(?m)^NUB \d+\s*$(.*?)^ENDNUB', text, re.S | re.M):
            name = re.search(r'(?m)^NAME (.*)$', block).group(1).strip()
            dimensions[name] = list(map(int, re.search(r'NUBCPT (.*)', block).group(1).split()))
            degree = re.search(r'(?m)^DESIREDDEG (.*)$', block) or re.search(r'(?m)^NUBDEG (.*)$', block)
            desired = list(map(int, degree.group(1).split())) if degree else np.array(dimensions[name])-1
            degrees[name] = [min(d, n-1) for d, n in zip(desired, dimensions[name])]
            rows = re.search(r'(?m)^CPT\s*$(.*?)^ENDCPT', block, re.S | re.M).group(1).strip().splitlines()
            original = np.array([list(map(float, line.split()[1:4])) for line in rows])/1000
            cages[name] = [original, original.copy()]
        lines = text.splitlines()
        quadratic_displacements = {}
        for name, value in parameters:
            if value == 0:
                continue
            index = next(i for i, line in enumerate(lines) if line.strip() == name)
            fields = np.array(list(map(float, lines[index+1].split())))
            for line in lines[index+2:]:
                if not line.startswith('\t\t'):
                    break
                number, flags, cage = re.match(r'\s*(\d+)\(([^)]+)\) \(([^)]+)\)', line).groups()
                if dimensions[cage] not in ([2, 2, 2], [2, 3, 2]):
                    raise ValueError('Unsupported active Sculptor cage dimensions: '+cage)
                if degrees[cage] != [n-1 for n in dimensions[cage]]:
                    raise ValueError('Unsupported active Sculptor cage degree: '+cage)
                if len(cages[cage][0]) != np.prod(dimensions[cage]):
                    raise ValueError('Sculptor control-point count differs from NUBCPT: '+cage)
                point = cages[cage][1][int(number)-1]
                original = cages[cage][0][int(number)-1]
                if int(fields[0]) == 20:
                    origin = fields[-6:-3]/1000
                    delta = rotation_matrix(fields[-3:], value)@(original-origin)+origin-original
                elif int(fields[0]) == 10:
                    delta = value/1000*np.array(list(map(float, flags.split(',')[:3])))
                else:
                    raise ValueError('Unsupported active Sculptor group: '+name)
                if dimensions[cage] == [2, 3, 2]:
                    quadratic_displacements.setdefault((cage, int(number)-1), []).append((name, value, delta))
                else:
                    point[:] += delta
        # Canonical accumulation also makes reversed quadratic DEF groups bitwise identical.
        for (cage, number), changes in quadratic_displacements.items():
            for _, _, delta in sorted(changes, key=lambda item: item[:2]):
                cages[cage][1][number] += delta
        return cls([(name, a, b) for name, (a, b) in cages.items() if np.max(abs(a-b)) > 1e-13])

    def apply(self, points, *, jacobian=False):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        mapped = points.copy()
        gradient = np.broadcast_to(np.eye(3), (len(points), 3, 3)).copy()
        for name, original, deformed in self.cages:
            dimensions = (2, 3, 2) if len(original) == 12 else (2, 2, 2)
            candidates = np.flatnonzero(np.all((points >= original.min(axis=0)-1e-7) &
                                               (points <= original.max(axis=0)+1e-7), axis=1))
            if not len(candidates):
                continue
            local_points = points[candidates]
            uvw = np.full_like(local_points, .5)
            active = np.ones(len(uvw), dtype=bool)
            for iteration in range(16):
                indices = np.flatnonzero(active)
                if not len(indices):
                    break
                weights, derivatives = shape_functions(uvw[indices], dimensions)
                source_jacobian = np.einsum('nij,ik->nkj', derivatives, original)
                singular = np.linalg.svd(source_jacobian, compute_uv=False)
                safe = singular[:, -1] > 1e-14*singular[:, 0]
                active[indices[~safe]] = False
                indices = indices[safe]
                correction = np.linalg.solve(source_jacobian[safe], weights[safe]@original-local_points[indices])
                trial = uvw[indices]-correction
                finite = np.isfinite(trial).all(axis=1) & (np.abs(trial).max(axis=1) < 1e6)
                uvw[indices[finite]] = trial[finite]
                active[indices] = finite & (np.linalg.norm(correction, axis=1) >= 1e-12)
            residual = np.linalg.norm(shape_functions(uvw, dimensions)[0]@original-local_points, axis=1)
            # Recover failed extrapolations in a bounded cube, independently of other candidates.
            for index in np.flatnonzero(residual > 1e-9):
                from scipy.optimize import least_squares
                target = local_points[index]
                def fun(q):
                    return shape_functions(q[None, :], dimensions)[0][0]@original-target
                def jac(q):
                    return original.T@shape_functions(q[None, :], dimensions)[1][0]
                fit = least_squares(fun, np.clip(uvw[index], 0., 1.), jac=jac,
                                    bounds=(-1e-7, 1+1e-7), ftol=1e-14, xtol=1e-14, gtol=1e-14)
                uvw[index] = fit.x
                residual[index] = np.linalg.norm(fit.fun)
            inside = np.all((uvw >= -1e-7) & (uvw <= 1+1e-7), axis=1) & (residual <= 1e-9)
            if not inside.any():
                continue
            weights, derivatives = shape_functions(uvw[inside], dimensions)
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
