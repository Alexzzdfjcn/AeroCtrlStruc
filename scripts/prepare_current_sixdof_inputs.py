"""Read existing SOL103/SOL144/ASE artifacts; export MATLAB bridge inputs.

No solver, model generation, or modification of a source artifact occurs here.
Run with D:/anaconda3/envs/pyNastran/python.exe.
"""

import json
import os
from pathlib import Path

os.environ.setdefault('USERNAME', 'PC')  # Windows getpass used by pyNastran.

import numpy as np
import openpyxl
from pyNastran.bdf.bdf import read_bdf
from pyNastran.op2.op2 import read_op2
from scipy.io import savemat
from scipy.spatial import cKDTree


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / 'output/MA37_current_structure_Ma4_15km_1g_ase'
MODES = PROJECT / 'output/MA37_skin_geometry_low_modes_sol103/local_bending_refined'
TARGET = PROJECT / 'output/MA37_current_Ma4_15km_sixdof_matlab/results_analysis'


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def distributed_loads(workbook, xyz, phi):
    """Read documented ADB v4 fields; project pressure and shear by virtual work."""
    sheet = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    rows = list(sheet['六分量系数'].values)[1:]
    sheet.close()
    conditions = np.array([[r[k] for k in (2, 3, 4, 5)] for r in rows])
    coefficients = np.array([r[16:22] for r in rows])
    modal = np.full((len(rows), 44), np.nan)
    errors, internal_q_ratios = [], []
    for project in dict.fromkeys(r[1] for r in rows):
        path = workbook.with_suffix('') / project / (project+'.adb')
        data = path.read_bytes()
        header = np.frombuffer(data, '<i4', count=7)
        assert header[0] == -123789452, 'Expected documented ADB v4 layout.'
        nn, nt, nm, nq, na, nb = map(int, header[1:])
        refs = np.frombuffer(data, '<f4', count=6, offset=28).astype(float)
        reference = np.array(next(r[6:12] for r in rows if r[1] == project), dtype=float)
        assert np.allclose(refs, reference, rtol=1e-6, atol=1e-6), 'ADB/workbook references differ.'
        offset = 52
        grids = []
        for count in (nm, nq, na, nb):
            grids.append(np.frombuffer(data, '<f4', count=count, offset=offset).astype(float))
            offset += 4*count
        assert np.frombuffer(data, '<i4', count=1, offset=offset)[0] == 0
        offset += 4
        dtype = np.dtype([('nodes', '<i4', 3), ('surface', '<i4'),
                          ('area', '<f4'), ('material', '<i4'), ('emissivity', '<f4')])
        tris = np.frombuffer(data, dtype, count=nt, offset=offset)
        offset += 28*nt
        points = np.frombuffer(data, '<f4', count=3*nn, offset=offset).reshape(nn, 3).astype(float)
        offset += 12*nn+12
        assert len(data) == offset+nm*nq*na*nb*(17*nt+3)*4
        distance, nearest = cKDTree(xyz).query(points)
        assert distance.max() < 5e-6, 'ADB mesh does not match structural coordinates.'
        conn = tris['nodes']-1
        vertices = points[conn]
        area_vectors = .5*np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
        areas = np.linalg.norm(area_vectors, axis=1)
        assert np.max(abs(areas-tris['area'])) < 1e-5
        shape = phi.reshape(-1, 3, 50)[nearest][:, :, 6:]
        triangle_shape = shape[conn].mean(axis=1)
        centroids = vertices.mean(axis=1)-refs[3:]
        for ib, beta in enumerate(grids[3]):
            for ia, alpha in enumerate(grids[2]):
                for im, mach in enumerate(grids[0]):
                    for iq, bar in enumerate(grids[1]):
                        index = ((ib*na+ia)*nm+im)*nq+iq
                        pos = offset+index*(17*nt+3)*4
                        free_pressure, pressure = np.frombuffer(data, '<f4', count=2, offset=pos+4)
                        field = np.frombuffer(data, '<f4', count=17*nt, offset=pos+12).reshape(nt, 17)
                        assert np.isfinite(field).all() and pressure > 0
                        # Three-node equal nodal forces are equivalent to the
                        # triangle-average displacement in this virtual work.
                        force = -(field[:, 1]-free_pressure)[:, None]*area_vectors
                        force += field[:, 11:14]*areas[:, None]
                        wrench = np.r_[force.sum(axis=0), np.cross(centroids, force).sum(axis=0)]
                        predicted = wrench/(float(pressure)*refs[0]*np.r_[np.ones(3), refs[2], refs[1], refs[2]])
                        key = np.array([mach, bar, alpha, beta])
                        match = np.flatnonzero(np.max(abs(conditions-key), axis=1) < 1e-6)
                        assert len(match) == 1
                        j = int(match[0])
                        errors.append(float(np.max(abs(predicted-coefficients[j]))))
                        modal[j] = np.einsum('tij,ti->j', triangle_shape, force)/float(pressure)
                        internal_q_ratios.append(float(pressure)/(bar*1e5))
    assert np.isfinite(modal).all() and max(errors) < 1e-5
    return dict(distributedConditions=conditions, distributedModalForcePerPa=modal,
                distributedCoefficientMaximumError=max(errors),
                adbInternalToLabelQRange=np.array([min(internal_q_ratios), max(internal_q_ratios)]))


def prepare():
    analysis = SOURCE / 'results_analysis'
    paths = [analysis / n for n in ('analysis_summary.json', 'ase_state_space.npz',
             'basis_and_sensor_mapping.npz', 'trim_displacement.npz')]
    paths += [SOURCE / 'structure.bdf', MODES / 'main_sol103.op2']
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    summary = json.loads(paths[0].read_text(encoding='utf-8-sig'))
    assert summary['ASE_STATE_SPACE_VALIDATED'] and summary['ase']['state_count'] == 602
    ase = dict(np.load(paths[1]))
    mapping = dict(np.load(paths[2]))
    trim = dict(np.load(paths[3]))
    model = read_bdf(str(SOURCE / 'structure.bdf'), punch=True, xref=False, debug=False)
    op2 = read_op2(str(MODES / 'main_sol103.op2'), include_results=['eigenvectors'],
                   debug=False, build_dataframe=False)
    basis = next(iter(op2.eigenvectors.values()))
    assert basis.data.shape[0] == 50
    node_to_index = {int(n): i for i, (n, kind) in enumerate(basis.node_gridtype) if kind == 1}
    ids = np.array(sorted(set(node_to_index) & set(model.nodes)))
    assert all(model.nodes[int(n)].cp == 0 and model.nodes[int(n)].cd == 0 for n in ids)
    xyz = np.array([model.nodes[int(n)].xyz for n in ids])
    config = json.loads((PROJECT / 'project_config_sixdof_matlab.json').read_text(encoding='utf-8'))
    workbook = Path(config['rigid_aerodynamics_file'])
    mesh = workbook.with_suffix('') / 'X37B_G002_15km_Ma4/X37B_G002_15km_Ma4.msh'
    mesh_data = np.fromstring(mesh.read_text(encoding='ascii'), sep=' ')
    mesh_points = mesh_data[3:3+3*int(mesh_data[0])].reshape(3, -1).T
    nearest, _ = cKDTree(xyz).query(mesh_points)
    assert nearest.max() < 1e-5, 'CBAERO outer geometry differs from the current structure.'
    # All structural GRID translations define the six physical rigid motions.
    indices = [node_to_index[int(n)] for n in ids]
    phi = basis.data[:, indices, :3].transpose(1, 2, 0).reshape(-1, 50).astype(float)
    phi = phi @ mapping['sol103_from_pk']
    cg = np.array(summary['mass_properties']['cg_m'])
    rigid = np.concatenate([np.column_stack((np.eye(3), -skew(p-cg))) for p in xyz])
    motion_from_modal = np.linalg.lstsq(rigid, phi[:, :6], rcond=None)[0]
    rigid_residual = np.linalg.norm(rigid @ motion_from_modal-phi[:, :6])/np.linalg.norm(phi[:, :6])
    assert np.linalg.matrix_rank(motion_from_modal) == 6 and rigid_residual < 1e-4
    modal_from_motion = np.linalg.inv(motion_from_modal)
    physical_mass = modal_from_motion.T @ ase['mass'][:6, :6] @ modal_from_motion
    mass = summary['mass_properties']['mass_kg']
    inertia = np.array(summary['mass_properties']['inertia_cg_kg_m2'])
    expected = np.zeros((6, 6))
    expected[:3, :3] = mass*np.eye(3)
    expected[3:, 3:] = inertia
    mass_error = np.linalg.norm(physical_mass-expected)/np.linalg.norm(expected)
    assert mass_error < 5e-4, 'Rigid fit does not recover current mass/inertia.'
    trim_nodes = {int(n): i for i, (n, kind) in enumerate(trim['node_gridtype']) if kind == 1}
    static = trim['displacement_m_rad'][0, [trim_nodes[int(n)] for n in ids], :3].reshape(-1)
    static_modal = np.linalg.lstsq(phi, static, rcond=1e-10)[0]
    static_residual = np.linalg.norm(phi @ static_modal-static)/np.linalg.norm(static)
    selected = [int(np.argmin(xyz[:, 1])), int(np.argmax(xyz[:, 1])),
                int(np.argmax(xyz[:, 0])), int(np.flatnonzero(ids == mapping['imu_grid'])[0])]
    point_phi = np.stack([phi[3*i:3*i+3, 6:] for i in selected], axis=2)
    payload = {
        'coefficients': np.moveaxis(ase['coefficients'], 0, -1),
        'beta': ase['beta'].reshape(-1, 1), 'modalMass': ase['mass'],
        'modalDamping': ase['damping'], 'modalStiffness': ase['stiffness'],
        'motionFromModal': motion_from_modal, 'modalFromMotion': modal_from_motion,
        'staticElasticModal': static_modal[6:].reshape(-1, 1),
        'staticRigidModal': static_modal[:6].reshape(-1, 1),
        'pointElasticMap': point_phi, 'pointIds': ids[selected].reshape(-1, 1),
        'pointXYZ': xyz[selected], 'pointNames': np.array(['left_tip', 'right_tip', 'tail', 'imu'], dtype=object),
        'rigidFitResidual': rigid_residual, 'rigidMassRelativeError': mass_error,
        'staticProjectionResidual': static_residual, 'massKg': mass, 'cgBasicM': cg.reshape(3, 1),
        'outerGeometryMaximumNodeGapM': float(nearest.max()),
        'outerGeometryMedianNodeGapM': float(np.median(nearest)),
        'inertiaBasicKgM2': inertia, 'qReferencePa': float(ase['dynamic_pressure_pa']),
        'tauReferenceS': float(ase['tau_s']), 'sourceAlphaRad': float(ase['trim_alpha_rad']),
        'sourceElevatorRad': float(ase['trim_elevator_rad']),
        'sourceForceBasicN': np.array([summary['trim']['total_basic_loads'][k] for k in ('FX', 'FY', 'FZ')]),
        'sourceMomentBasicNm': np.array([summary['trim']['total_basic_loads'][k] for k in ('MX', 'MY', 'MZ')]),
    }
    # SOL144 publishes both rigid and elastic-restored loads at the same trim state.
    import csv
    with (analysis / 'sol144_aerodynamic_forces.csv').open(encoding='utf-8-sig', newline='') as stream:
        totals = {r['quantity']: r for r in csv.DictReader(stream) if r['monitor'] == 'TOTAL'}
    order = ('FX', 'FY', 'FZ', 'MX', 'MY', 'MZ')
    payload['sourceElasticWrenchBasic'] = np.array([float(totals[k]['elastic_increment']) for k in order]).reshape(6, 1)
    payload.update(distributed_loads(workbook, xyz, phi))
    after = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    assert before == after, 'Source changed during export.'
    TARGET.mkdir(parents=True, exist_ok=True)
    savemat(TARGET / 'sixdof_inputs.mat', payload, do_compression=True)
    print(json.dumps(dict(status='PREPARED_FROM_EXISTING_RESULTS', rigid_fit_residual=rigid_residual,
        rigid_mass_relative_error=mass_error, static_projection_residual=static_residual,
        point_ids=ids[selected].tolist(), source_preservation='PASS', solver_calls=0)))


if __name__ == '__main__':
    prepare()
