import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Nastran import ase_single_point_resolution as resolution


class ModalCoordinateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.x = rng.normal(size=(50, 70)) + 1j*rng.normal(size=(50, 70))
        self.transform = np.linalg.qr(rng.normal(size=(50, 50)))[0]

    def test_full_basis_recovers_sign_changes_and_mode_permutations(self):
        rng = np.random.default_rng(8)
        permutation = np.eye(50)[:, rng.permutation(50)]
        permutation[:, ::3] *= -1
        y = permutation@self.x
        mapped, checks = resolution.fit_transform(self.x, y)
        np.testing.assert_allclose(mapped, permutation, atol=1e-12)
        self.assertEqual(checks['rank'], 50)

    def test_full_basis_recovers_rotated_mass_normalized_basis(self):
        mapped, checks = resolution.fit_transform(self.x, self.transform@self.x)
        np.testing.assert_allclose(mapped, self.transform, atol=1e-12)
        self.assertLess(checks['coordinate_relative_residual'], 1e-12)

    def test_rejects_rank_deficient_or_nonfinite_coordinates(self):
        x = self.x.copy()
        x[-1] = 0
        with self.assertRaisesRegex(ValueError, '覆盖|病态'):
            resolution.fit_transform(x, x)
        x = self.x.copy()
        x[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, '非有限'):
            resolution.fit_transform(x, x)

    def test_rejects_nonorthogonal_mapping(self):
        bad = np.eye(50)
        bad[0, 0] = 2
        with self.assertRaisesRegex(ValueError, '正交'):
            resolution.fit_transform(self.x, bad@self.x)

    def test_holdout_catches_wrong_root_mapping(self):
        rng = np.random.default_rng(14)
        physical = rng.normal(size=(90, 50))
        actual = physical@self.transform@self.x
        check = resolution.validate_reconstruction(physical, self.transform, self.x, actual, '留出')
        self.assertLess(check['relative_residual'], 1e-12)
        with self.assertRaisesRegex(ValueError, '留出'):
            resolution.validate_reconstruction(physical, np.eye(50), self.x, actual, '留出')

    def test_physical_basis_uses_grid_ids_not_array_positions(self):
        modes = np.arange(50*2*6, dtype=float).reshape(50, 2, 6)
        basis = SimpleNamespace(node_gridtype=np.array([[20, 1], [10, 1]]), data=modes)
        physical = resolution.physical_basis(basis, [10, 20])
        np.testing.assert_array_equal(physical[:6, :], modes[:, 1, :].T)
        np.testing.assert_array_equal(physical[6:, :], modes[:, 0, :].T)
        with self.assertRaisesRegex(ValueError, '缺少'):
            resolution.physical_basis(basis, [30])

    def test_native_vectors_preserve_grid_order_and_match_f06_roots(self):
        rng = np.random.default_rng(9)
        data = rng.normal(size=(50, 3, 6)) + 1j*rng.normal(size=(50, 3, 6))
        eigenvalues = np.arange(1., 51.)
        table = SimpleNamespace(data=data, isubcase=1, eigrs=eigenvalues, eigis=np.ones(50),
            node_gridtype=np.array([[20, 1], [resolution.IMU_GRID, 1], [10, 1]]))
        vectors = [dict(subcase=1, eigenvalue=complex(eigenvalues[i], 1.),
                        coordinates=np.eye(50, dtype=complex)[:, i]) for i in range(50)]
        output = SimpleNamespace(eigenvectors={1: table})
        with (patch.object(resolution, '_op2', return_value=output),
              patch.object(resolution, 'read_pk_modal_vectors_f06', return_value=vectors)):
            x, train, heldout, sensor, checks = resolution.native_vectors(
                Path('unused'), [10], [20], np.eye(50))
        np.testing.assert_array_equal(x, np.eye(50))
        np.testing.assert_array_equal(train, data[:, 2, :].T)
        np.testing.assert_array_equal(heldout, data[:, 0, :].T)
        np.testing.assert_array_equal(sensor, data[:, 1, :].T)
        self.assertEqual(checks['root_count'], 50)

    def test_independent_pilot_requires_ma4_and_400kpa(self):
        velocity, rho_ref = 1232.6267841066, .01801
        ratio = 800000./(rho_ref*velocity**2)
        self.assertAlmostEqual(resolution.validate_pilot_point(ratio, 4., velocity, rho_ref), 400000.)
        with self.assertRaisesRegex(ValueError, '不是Ma4'):
            resolution.validate_pilot_point(ratio, 3., velocity, rho_ref)
        with self.assertRaisesRegex(ValueError, '不是Ma4'):
            resolution.validate_pilot_point(ratio/2, 4., velocity, rho_ref)


class SensorDefinitionTests(unittest.TestCase):
    def make_case(self, folder):
        role_dir = folder/'source'/'results_analysis'
        role_dir.mkdir(parents=True)
        with (role_dir/'revised_element_roles.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['element_id', 'role'])
            writer.writeheader()
            for eid in resolution.IMU_SUPPORT:
                writer.writerow(dict(element_id=eid, role='internal_fuselage_frame'))
        node = SimpleNamespace(cd=0, get_position=lambda: np.array([16., 0., -1.]))
        elements = {eid: SimpleNamespace(type='CBEAM', node_ids=[resolution.IMU_GRID, 123])
                    for eid in resolution.IMU_SUPPORT}
        source = dict(model=SimpleNamespace(nodes={resolution.IMU_GRID: node}, elements=elements),
                      mass=dict(cg_m=[16.1, 0., .3]))
        data = np.zeros((50, 1, 6))
        data[0, 0, 2], data[1, 0, 4] = 1., 1.
        basis = SimpleNamespace(node_gridtype=np.array([[resolution.IMU_GRID, 1]]), data=data)
        return source, basis, dict(source=folder/'source')

    def test_sensor_uses_supported_point_and_states_assumption(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, basis, paths = self.make_case(Path(tmp))
            modes, info = resolution.imu_definition(source, basis, paths)
            self.assertEqual(modes.shape, (50, 6))
            self.assertEqual(info['grid'], resolution.IMU_GRID)
            self.assertEqual(info['physical_installation_status'], 'DESIGN_ASSUMPTION_NOT_HARDWARE_CONFIRMED')
            self.assertIn('a_basic - g_basic', info['specific_force'])

    def test_sensor_requires_support_and_basic_output_axis(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, basis, paths = self.make_case(Path(tmp))
            source['model'].nodes[resolution.IMU_GRID].cd = 42
            with self.assertRaisesRegex(ValueError, 'BASIC'):
                resolution.imu_definition(source, basis, paths)
            source['model'].nodes[resolution.IMU_GRID].cd = 0
            source['model'].elements.pop(next(iter(resolution.IMU_SUPPORT)))
            with self.assertRaisesRegex(ValueError, '框梁支撑'):
                resolution.imu_definition(source, basis, paths)


class FailureProtectionTests(unittest.TestCase):
    def test_missing_source_is_reported_without_solver_or_stale_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'output'/resolution.OUTPUT/'results_analysis'
            output.mkdir(parents=True)
            (output/'basis_transform.npz').write_bytes(b'old')
            source = root/'output'/'MA37_internal_plate_revised_Ma4_AoA10'
            source.mkdir()
            protected = source/'structure.bdf'
            protected.write_text('original')
            with (patch.object(resolution.audit, 'load_source', side_effect=ValueError('缺少SOL103')),
                  patch.object(resolution.native, 'completed') as solver_check):
                result = resolution.run(root)
            self.assertEqual(result['status'], 'FAIL')
            self.assertEqual(result['solver_calls'], 0)
            self.assertIn('缺少SOL103', result['errors'][0])
            self.assertFalse((output/'basis_transform.npz').exists())
            self.assertEqual(protected.read_text(), 'original')
            solver_check.assert_not_called()


if __name__ == '__main__':
    unittest.main()
