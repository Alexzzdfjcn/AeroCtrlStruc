import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Nastran import ase_single_point_interface as audit
from Nastran.wide_mach_screening import virtual_imu


def matrices():
    q = np.zeros((91, 50, 50), complex)
    q[:, 0, 0] = 1.
    d = np.zeros((7296, 1))
    d[:256] = 1.
    phi = np.zeros((14592, 50))
    return dict(mach=np.array(4.), reduced_frequencies=np.geomspace(1e-7, 9., 91),
        Qhh=q, Qee=q[:, 6:, 6:].copy(), Qre=q[:, :6, 6:].copy(), Qer=q[:, 6:, :6].copy(),
        Qhdelta=np.ones((91, 50), complex), aero_phi=phi, force_projection=phi.T.copy(),
        D1JE=d, D2JE=d.copy(), box_ids=np.arange(7296))


class InterfaceNumericsTests(unittest.TestCase):
    def test_windows_userprofile_supplies_a_missing_process_username(self):
        with patch.dict(audit.os.environ, {'USERPROFILE': r'C:\Users\TestUser'}, clear=True):
            audit.ensure_windows_username()
            if audit.os.name == 'nt':
                self.assertEqual(audit.os.environ['USERNAME'], 'TestUser')

    def test_reference_case_uses_job_condition_and_requires_both_pass_records(self):
        case = Path('test_ma4_case').resolve()
        summary = dict(numerical_status='PASS', cases={'mach_4': dict(status='PASS', directory=str(case))},
            jobs={'mach_4': dict(status='PASS', directory=str(case), dynamic_pressure_pa=13123.768934)})
        self.assertEqual(audit.select_reference_case(summary, case)['dynamic_pressure_pa'], 13123.768934)
        summary['jobs']['mach_4']['status'] = 'FAIL'
        with self.assertRaises(ValueError):
            audit.select_reference_case(summary, case)

    def test_fixed_flight_condition_rejects_wrong_mach_density_velocity_or_q(self):
        audit.validate_condition_values(dict(audit.CONDITION))
        for key, value in [('mach', 3.), ('density_kg_m3', .18), ('velocity_m_s', 905.),
                ('dynamic_pressure_pa', 13406.99941), ('altitude_m', 10000.)]:
            with self.subTest(key=key):
                state = dict(audit.CONDITION, **{key: value})
                with self.assertRaises(ValueError):
                    audit.validate_condition_values(state)

    def test_mkaero_mach_must_match_physical_single_point(self):
        audit.validate_mkaero([SimpleNamespace(machs=np.array([4.]))])
        with self.assertRaisesRegex(ValueError, 'MKAERO'):
            audit.validate_mkaero([SimpleNamespace(machs=np.array([3.]))])

    def test_matrix_inventory_checks_shape_nonfinite_and_subblocks(self):
        data = matrices()
        self.assertEqual(audit.validate_arrays(data)['k_count'], 91)
        for mutation in ('missing', 'nonfinite', 'mach', 'k_order', 'wrong_block', 'zero_control', 'projection'):
            with self.subTest(mutation=mutation):
                data = matrices()
                if mutation == 'missing':
                    del data['Qhdelta']
                elif mutation == 'nonfinite':
                    data['Qhh'][0, 0, 0] = np.nan
                elif mutation == 'mach':
                    data['mach'] = np.array(3.)
                elif mutation == 'k_order':
                    data['reduced_frequencies'][1] = data['reduced_frequencies'][0]
                elif mutation == 'wrong_block':
                    data['Qee'][0, 0, 0] = 1.
                elif mutation == 'zero_control':
                    data['Qhdelta'][:, 6:] = 0.
                else:
                    data['force_projection'][0, 0] = 1.
                with self.assertRaises(ValueError):
                    audit.validate_arrays(data)

    def test_control_units_and_real_elevator_box_mapping(self):
        data = matrices()
        selected = set(range(256))
        audit.validate_elevator(data['box_ids'], selected, data['D1JE'], data['D2JE'], input_units='rad')
        with self.assertRaisesRegex(ValueError, 'rad'):
            audit.validate_elevator(data['box_ids'], selected, data['D1JE'], data['D2JE'], input_units='deg')
        with self.assertRaisesRegex(ValueError, 'box'):
            audit.validate_elevator(data['box_ids'], set(range(1, 257)), data['D1JE'], data['D2JE'], input_units='rad')
        data['D2JE'][300] = 1.
        with self.assertRaisesRegex(ValueError, 'D2JE'):
            audit.validate_elevator(data['box_ids'], selected, data['D1JE'], data['D2JE'], input_units='rad')

    def test_physical_coordinates_allow_global_phase_but_detect_modal_permutation(self):
        projector = SimpleNamespace(matrix=np.eye(50), inverse=np.eye(50))
        native = np.zeros(50, complex)
        native[:3] = [1., 2.+1j, 3.-2j]
        residual, mac = audit.root_vector_comparison(projector, native*np.exp(.7j), native)
        self.assertLess(residual, 1e-12)
        self.assertGreater(mac, .999999)
        shuffled = native.copy()
        shuffled[0], shuffled[2] = native[2], native[0]
        _, mac = audit.root_vector_comparison(projector, shuffled, native)
        self.assertLess(mac, .9999)

    def test_nearly_unobserved_direction_does_not_masquerade_as_full_basis(self):
        vectors = [np.eye(50, dtype=complex)[:, i] for i in range(49)]
        vectors.append(np.eye(50, dtype=complex)[:, 48]+1e-12*np.eye(50, dtype=complex)[:, 49])
        span = audit.coordinate_span(vectors)
        self.assertGreater(span['condition_number'], 1e10)
        self.assertEqual(span['oscillatory_vector_count'], 50)

    def test_missing_virtual_sensor_node_is_detected(self):
        xyz = {1: [0., 0., 0.], 2: [0., 1., 0.], 3: [0., 0., 1.], 4: [0., 1., 1.]}
        model = SimpleNamespace(nodes={k: SimpleNamespace(xyz=np.array(v)) for k, v in xyz.items()})
        basis = SimpleNamespace(node_gridtype=np.array([[1, 1], [2, 1], [3, 1]]),
            modes=np.arange(50), data=np.zeros((50, 3, 6)))
        with self.assertRaises(KeyError):
            virtual_imu(model, basis, [0., 0., 0.], {k: 1. for k in xyz})

        support = [{'grid': i} for i in range(1, 138)]
        model = SimpleNamespace(nodes={i: object() for i in range(1, 138)})
        basis = SimpleNamespace(node_gridtype=np.array([[i, 1] for i in range(1, 137)]))
        with self.assertRaisesRegex(ValueError, '缺少虚拟IMU支持GRID：137'):
            audit.validate_sensor_support(support, model, basis)

    def test_native_basis_alignment_handles_sign_and_permutation(self):
        basis = np.eye(50)
        transform = np.eye(50)
        transform[:, [6, 7]] = transform[:, [7, 6]]
        transform[:, 8] *= -1.
        mass = np.eye(50)
        stiffness = np.diag(np.arange(1., 51.))
        current_stiffness = transform.T@stiffness@transform
        modes = {i: {'eigenvalue': float(i)} for i in range(1, 51)}
        with patch.object(audit, 'read_native_basis', side_effect=[
                (basis, mass, stiffness), (basis@transform, mass, current_stiffness)]), \
                patch.object(audit, 'read_modal_eigenvalues_f06', return_value=modes):
            result = audit.check_native_bases(dict(case=Path('case'), scan=Path('scan')), {'modes': modes})
        self.assertLess(result['alignment_residual'], 1e-10)
        np.testing.assert_allclose(result['transform_from_matrix_to_30km'], transform)
        self.assertLess(result['stiffness_relative_error'], 1e-10)


class InterfaceOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = audit.paths_for(self.root)
        for name in ('source', 'flutter', 'historical'):
            self.paths[name].mkdir(parents=True)
            (self.paths[name]/'protected.txt').write_text(name, encoding='utf-8')
        self.paths['config'].write_text('{}', encoding='utf-8')
        self.source = dict(mass=dict(mass_kg=23489.480352, cg_m=[16.1, 0., .38]),
            records=dict(source_structure='test/structure.bdf'),
            modes={i: dict(frequency_hz=float(i), eigenvalue=float(i*i), generalized_mass=1.)
                for i in range(1, 51)})
        self.condition = dict(audit.CONDITION, aero_reference_density_kg_m3=.01801,
            reference_chord_m=8.338239, half_chord_m=4.1691195)
        self.bases = dict(alignment_residual=1e-10, orthogonality_error=1e-10, stiffness_relative_error=1e-10)
        self.aero = dict(matrix_path='test/matrices.npz', k_count=91, k_min=1e-7, k_max=9.,
            elevator_box_count=256, input_units='rad', control_definition={'label': 'ELEV'})
        self.physical = dict(oscillatory_vector_count=46, minimum_root_mac=.99999,
            maximum_physical_projection_residual=1e-7, condition_number=7e8, phdh_rows=188805,
            approximate_independent_grid_dofs=188829)
        self.sensor = dict(node_count=137, kinematic_rank=6, rigid_reproduction_residual=1e-14,
            maximum_modal_patch_fit_relative_residual=.9, source_basis='SOL103_NATIVE_MASS',
            definition='LOCAL_FUSELAGE_SKIN_AREA_MEAN_VIRTUAL_IMU', coordinate_system='BASIC',
            origin_basic_m=[16.1, 0., .38], output_pitch_rate='pitch_rate = C_pitch_angle @ eta_dot (rad/s)',
            output_basic_z_acceleration='a_z = C_z_displacement @ eta_ddot (m/s^2)',
            normal_acceleration_note='diagnostic only')

    def patches(self):
        return [patch.object(audit, 'load_source', return_value=(object(), self.source, object())),
            patch.object(audit, 'check_flight', return_value=self.condition),
            patch.object(audit, 'check_native_bases', return_value=self.bases),
            patch.object(audit, 'check_aero_control', return_value=self.aero),
            patch.object(audit, 'check_physical_basis', return_value=(self.physical, [])),
            patch.object(audit, 'check_virtual_sensor', return_value=(self.sensor, [])),
            patch.object(audit.native, 'run_nastran')]

    def run_with_patches(self, *, failure=None):
        from contextlib import ExitStack
        with ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in self.patches()]
            if failure:
                mocks[0].side_effect = failure
            result = audit.run_audit(self.root)
            mocks[-1].assert_not_called()
        return result

    def test_repeat_run_is_read_only_and_reports_blockers(self):
        first = self.run_with_patches()
        second = self.run_with_patches()
        self.assertEqual(first, second)
        self.assertEqual(first['status'], 'PARTIAL')
        self.assertEqual(first['numerical_status'], 'PASS')
        self.assertEqual(first['full_modal_basis_alignment_status'], 'UNRESOLVED')
        self.assertEqual(first['physical_sensor_status'], 'NOT_AVAILABLE')
        self.assertEqual(first['source_preservation_status'], 'PASS')
        manifest = json.loads((self.paths['output']/'results_analysis/ase_interface_manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(manifest['directly_usable_for_closed_loop'])
        self.assertEqual(manifest['closed_loop_assembly_status'], 'BLOCKED')
        self.assertTrue((self.paths['source']/'protected.txt').is_file())
        self.assertTrue((self.paths['output']/'任务说明.txt').is_file())

    def test_missing_data_reports_blocked_and_clears_previous_adoption(self):
        self.run_with_patches()
        result = self.run_with_patches(failure=FileNotFoundError('required SOL103 result missing'))
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertIsNone(result['final_case'])
        self.assertIn('required SOL103 result missing', result['checks']['structure_modal']['detail'])
        manifest = json.loads((self.paths['output']/'results_analysis/ase_interface_manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(manifest['directly_usable_for_closed_loop'])
        self.assertIsNone(manifest['source_records'])

    def test_structure_mismatch_reports_fail_without_solver(self):
        result = self.run_with_patches(failure=ValueError('结构版本不一致'))
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['checks']['structure_modal']['status'], 'FAIL')
        self.assertIn('结构版本不一致', result['checks']['structure_modal']['detail'])
        self.assertIsNone(result['final_directory'])

    def test_output_cannot_overlap_sources(self):
        paths = dict(self.paths, output=self.paths['source']/'MA37_ase_single_point_ma4_interface')
        with self.assertRaises(ValueError):
            audit.protect_paths(paths)


if __name__ == '__main__':
    unittest.main()
