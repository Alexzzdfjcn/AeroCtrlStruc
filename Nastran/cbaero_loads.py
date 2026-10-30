"""Native CBTPS export and conservative pressure-load transfer."""

from pathlib import Path
import os
import re
import shutil
import subprocess

import numpy as np

from project_io.cbaero_fem_reader import match_mesh


def source_condition(directory):
    directory = Path(directory)
    name = directory.name
    text = (directory/f'{name}.cbaero').read_text()
    values = {}
    for label, key, factor in [('Mach Number', 'mach', 1.), ('Dynamic Pressure (Bars)', 'q_pa', 1e5),
                                ('Angle of Attack', 'alpha_deg', 1.), ('Angle of SideSlip', 'beta_deg', 1.)]:
        match = re.search(re.escape(label)+r'\s*\n\s*(\d+)\s*\n\s*([^\n]+)', text)
        if not match or int(match[1]) != 1:
            raise ValueError('This entry requires one source flight state per CBAERO database.')
        values[key] = float(match[2])*factor
    for label in ('Sref', 'Cref', 'Bref', 'X_cg', 'Y_cg', 'Z_cg', 'scale'):
        values[label] = float(re.search(r'(?m)^'+label+r'\s*=\s*([^\s]+)', text)[1])
    # The native tables retain the actual single-precision database abscissae.
    row = (directory/f'{name}.CFx.Pres.dat').read_text().splitlines()[-1].split()
    actual = dict(mach=float(row[0]), q_pa=float(row[1])*1e5,
                  alpha_deg=float(row[2]), beta_deg=float(row[3]))
    if any(abs(values[k]-v) > 1e-6*max(1., abs(v)) for k, v in actual.items()):
        raise ValueError('CBAERO inputs and native pressure tables describe different states.')
    values.update(actual)
    if not all(np.isfinite(v) for v in values.values()) or values['q_pa']<=0:
        raise ValueError('CBAERO flight state / reference data must be finite, with positive dynamic pressure.')
    values['source_completion'] = ('SOURCE_RUN_COMPLETION_UNCONFIRMED'
        if (directory/'cbaero.exe.stackdump').exists() else 'NO_CRASH_RECORD_PRESENT')
    return values


def export_fem(source, target, install, *, run_requested=False):
    source, target, install = map(lambda p: Path(p).resolve(), (source, target, install))
    if target == source or target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError('CBTPS work directory must be independent of its source.')
    condition = source_condition(source)
    name = source.name
    target.mkdir(parents=True, exist_ok=True)
    for suffix in ('.adb', '.msh', '.cbaero', '.stp', '.opt'):
        p = source/f'{name}{suffix}'
        if p.is_file():
            shutil.copy2(p, target/p.name)
    shutil.copytree(source/'TaggedRegions', target/'TaggedRegions', dirs_exist_ok=True)
    # CBTPS appends .margin itself and its Windows build does not create these directories.
    library = str(install/'tps_libs').replace('\\', '/')
    if re.match(r'^[A-Za-z]:/', library):
        library = '/cygdrive/'+library[0].lower()+library[2:]
    controls = (source/f'{name}.cbtps').read_text().replace('(null)', library)
    for key in ('SplitLineMarginsFileName', 'EnvironmentMarginsFileName'):
        controls = re.sub(r'(?m)^'+key+r':[^\n]*', key+': '+library+'/Margins/NoMargins', controls)
    (target/f'{name}.cbtps').write_text(controls)
    (target/f'{name}.adb2fem').write_text('NumberOfLoadCases: 1\n'
        f'1 {condition["mach"]:.12g} {condition["q_pa"]/1e5:.12g} {condition["alpha_deg"]:.12g} Ma4_AoA0\n')
    paths = dict(fem=target/'FemLoadCases'/f'{name}.fem',
                 lod=target/'FemLoadCases'/f'{name}.LoadCase.1.lod')
    if not run_requested:
        return dict(status='PREPARED_NOT_RUN', condition=condition, **paths)
    for child in ('FemLoadCases', 'ADBLoadCases', 'TEMPFiles'):
        (target/child).mkdir(exist_ok=True)
    for p in (*paths.values(), target/'cbtps.exe.stackdump'):
        if p.is_file():
            p.unlink()
    env = os.environ.copy()
    env['PATH'] = str(install/'bin')+os.pathsep+env.get('PATH', '')
    env['TPSSIZER_LIB'] = library
    result = subprocess.run([str(install/'bin/cbtps.exe'), '-fem', name], cwd=target,
        env=env, capture_output=True, timeout=120)
    text = (result.stdout+result.stderr).decode('utf-8', errors='replace')
    (target/'cbtps.log').write_text(text, encoding='utf-8')
    if (result.returncode or (target/'cbtps.exe.stackdump').exists()
            or not all(p.is_file() and p.stat().st_size for p in paths.values())
            or 'Done writing adb file' not in text or 'PressureMargin_: 1.000000' not in text):
        raise ValueError('CBTPS did not complete a nominal FEM/LOD export: '+text[-1200:])
    result = subprocess.run([str(install/'bin/adb2tecplot.exe'), name, '1', '1', '1', '1'],
        cwd=target, env=env, capture_output=True, timeout=120)
    text = (result.stdout+result.stderr).decode('utf-8', errors='replace')
    matches = list(target.glob(name+'.Mach_*.tecplot.dat'))
    if result.returncode or len(matches) != 1 or 'Done!' not in text:
        raise ValueError('Native pressure / Cp state recovery failed.')
    # -fem interpolates / limits the source ADB before writing LOD. Validate
    # against that native result, retaining the original state for comparison.
    processed = target/'ADBLoadCases'
    result = subprocess.run([str(install/'bin/adb2tecplot.exe'), name+'.LoadCase.1', '1', '1', '1', '1'],
        cwd=processed, env=env, capture_output=True, timeout=120)
    state_files = list(processed.glob(name+'.LoadCase.1.Mach_*.tecplot.dat'))
    if result.returncode or len(state_files) != 1:
        raise ValueError('The CBTPS-interpolated ADB state cannot be recovered.')
    temporary=target/'TEMPFiles'/f'{name}.Temp.1'
    if temporary.is_file() and temporary.resolve().is_relative_to(target):
        temporary.unlink()
    return dict(status='EXPORTED', condition=condition, original_state_file=matches[0],
                state_file=state_files[0], **paths)


def native_pressure_state(path, mesh, q_pa):
    with Path(path).open() as stream:
        header = [next(stream) for _ in range(3)]
        variables = re.findall(r'"([^"]+)"', header[1])
        n = int(re.search(r'\bN=(\d+)', header[2])[1])
        rows = np.loadtxt(stream, max_rows=n)
    if n != 3*len(mesh.triangle_ids) or rows.shape != (n, len(variables)):
        raise ValueError('Native FEPOINT state is incomplete.')
    values = rows.reshape(-1, 3, len(variables))
    if not np.isfinite(values).all() or np.max(abs(values[:, :, :3]-mesh.triangles_xyz())) > 5e-6:
        raise ValueError('Native pressure state geometry differs from the exported FEM.')
    pressure = values[:, 0, variables.index('WALL PRESS,Pa')]
    cp = values[:, 0, variables.index('CP')]
    if np.max(abs(pressure-mesh.pressure_pa)) > 1e-3:
        raise ValueError('LOD pressures differ from the independent native ADB export.')
    zero = cp == 0.
    if not zero.any():
        raise ValueError('No native zero-Cp state is available to establish ambient pressure.')
    ambient = float(np.median(pressure[zero]))
    if np.ptp(pressure[zero]) > .02:
        raise ValueError('Native zero-Cp pressures do not establish one freestream pressure.')
    # The native Cp normalization differs from the physical q abscissa in these
    # databases. Preserve the actual Pa loads and report that difference.
    scale = float(np.dot(cp, pressure-ambient)/np.dot(cp, cp)) if np.dot(cp, cp) else q_pa
    return dict(p_inf_pa=ambient, pressure_definition='ABSOLUTE', cp=cp,
                native_cp_pressure_scale_pa=scale,
                pressure_cp_max_residual_pa=float(np.max(abs(pressure-ambient-scale*cp))),
                physical_q_pa=q_pa, p_inf_source='NATIVE_ADB_ZERO_CP_PRESSURES')


def pressure_forces(mesh, ambient):
    xyz = mesh.triangles_xyz()
    area_vectors = .5*np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    volume = np.sum(np.einsum('ij,ij->i', xyz.mean(axis=1), area_vectors))/3.
    if volume == 0 or not np.isfinite(volume):
        raise ValueError('Surface orientation / enclosed volume is undefined.')
    if volume < 0:
        area_vectors *= -1
    forces = -(mesh.pressure_pa-ambient)[:, None]*area_vectors
    return forces, xyz.mean(axis=1), area_vectors


def closed_surface_check(mesh):
    edges = np.vstack((mesh.connectivity[:, [0,1]],mesh.connectivity[:, [1,2]],mesh.connectivity[:, [2,0]]))
    keys, inverse, counts = np.unique(np.sort(edges, axis=1),axis=0,return_inverse=True,return_counts=True)
    orientation = np.bincount(inverse,weights=np.where(edges[:,0]<edges[:,1],1.,-1.))
    if np.any(counts != 2) or np.any(orientation != 0):
        raise ValueError('The full wetted surface has open / non-manifold edges or inconsistent triangle normals.')
    return dict(unique_edges=len(keys),closed=True,consistent_orientation=True)


def resultant(points, forces, origin=(0., 0., 0.)):
    return np.concatenate((np.sum(forces, axis=0), np.sum(np.cross(points-origin, forces), axis=0)))


def transfer_triangle(target_xyz, source_center, force):
    center = target_xyz.mean(axis=0)
    length = np.max(np.linalg.norm(target_xyz-center, axis=1))
    blocks = []
    for x, y, z in (target_xyz-center)/length:
        blocks.append(np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]]))
    matrix = np.vstack((np.tile(np.eye(3), (1, 3)), np.hstack(blocks)))
    if np.linalg.matrix_rank(matrix) != 6:
        raise ValueError('Triangle force / moment transfer is rank deficient.')
    desired = np.r_[force, np.cross(source_center-center, force)/length]
    baseline = np.tile(force/3., 3)
    correction = matrix.T@np.linalg.solve(matrix@matrix.T, desired-matrix@baseline)
    return (baseline+correction).reshape(3, 3)


def mapped_pressure_loads(reference, reference_msh, current, current_msh, ambient):
    zero_nodes, _ = match_mesh(reference_msh, reference)
    nodes, triangles = match_mesh(current_msh, current)
    if not np.array_equal(reference_msh.connectivity, current_msh.connectivity):
        raise ValueError('The control cases do not share source mesh topology.')
    canonical = {int(reference_msh.node_ids[i]): j for j, i in enumerate(zero_nodes)}
    current_ids = {int(n): canonical[int(current_msh.node_ids[i])]
                   for n, i in zip(current.node_ids, nodes)}
    forces, centers, areas = pressure_forces(current, ambient)
    nodal = np.zeros_like(reference.xyz)
    for tri, center, force in zip(current.connectivity, centers, forces):
        indices = [current_ids[int(n)] for n in tri]
        np.add.at(nodal, indices, transfer_triangle(reference.xyz[indices], center, force))
    expected, actual = resultant(centers, forces), resultant(reference.xyz, nodal)
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-6):
        raise ValueError('Conservative pressure transfer lost resultant force or moment.')
    return nodal, current_msh.region_ids[triangles], forces, centers, areas
