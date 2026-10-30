import csv
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran import stage1_wide_mach_pathfinding as stage
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include
from Nastran.wide_mach_atmosphere import (GAMMA, MACHS, atmosphere, frequency_plan,
    pressure_state, scan_matrix)
from Nastran.wide_mach_screening import element_roles, modal_screen, skin_areas, virtual_imu


def fixture_model():
    model = new_bulk_model()
    points = [(-.2, -1, 0), (.2, 1, 0), (-.2, 0, 1), (.2, 0, -1)]
    for nid, point in enumerate(points, 1):
        model.add_grid(nid, point)
    roles = {}
    for eid, nodes in enumerate(((1, 2, 3), (1, 4, 2), (1, 3, 4), (2, 4, 3)), 1):
        model.add_ctria3(eid, 1, list(nodes))
        roles[eid] = dict(element_id=eid, role='skin_shell', owner_components='fuselage')
    aero = new_bulk_model()
    aero.add_aeros(8.338239, 12., 100.)
    support = []
    components = ['l_wing', 'r_wing', 'l_m_wing', 'r_m_wing', 'l_tail', 'r_tail', 'elev', 'l_aileron', 'r_aileron']
    for j, component in enumerate(components):
        nodes = [5+3*j+i for i in range(3)]
        for nid, offset in zip(nodes, ((0, 0, 0), (1, 0, 0), (0, 1, 0))):
            model.add_grid(nid, [3+j+offset[0], 2+offset[1], offset[2]])
        eid = 5+j
        model.add_ctria3(eid, 1, nodes)
        roles[eid] = dict(element_id=eid, role='skin_shell', owner_components=component)
        support += nodes
    aero.add_set1(24000001, support)
    rng = np.random.default_rng(97)
    basis = SimpleNamespace(modes=np.arange(1, 51),
        node_gridtype=np.array([(nid, 1) for nid in model.nodes]),
        data=rng.normal(size=(50, len(model.nodes), 6)))
    modes = {i: dict(frequency_hz=0. if i <= 6 else float(i), eigenvalue=(2*math.pi*i)**2,
        generalized_mass=1.) for i in range(1, 51)}
    return model, aero, roles, basis, modes


class AtmosphereTests(unittest.TestCase):
    def test_published_layer_boundaries_and_sea_level(self):
        sea, tropopause = atmosphere(0), atmosphere(11000)
        self.assertEqual(sea['pressure_pa'], 101325.)
        self.assertAlmostEqual(sea['density_kg_m3'], 1.225000, places=5)
        self.assertAlmostEqual(tropopause['temperature_k'], 216.65)
        self.assertAlmostEqual(tropopause['pressure_pa'], 22632.040095, places=3)
        self.assertAlmostEqual(atmosphere(20000)['pressure_pa'], 5474.877424, places=3)
        self.assertGreater(atmosphere(30000)['altitude_m'], 30000.)

    def test_every_one_of_128_states_is_paired_and_reachable(self):
        rows = scan_matrix()
        self.assertEqual(len(rows), 128)
        self.assertEqual(sorted({r['mach'] for r in rows}), list(MACHS))
        self.assertEqual([sum(r['mach'] == m for r in rows) for m in MACHS], [4, 5, 5, 6, 8]+[10]*10)
        for row in rows:
            self.assertGreaterEqual(row['altitude_m'], 0)
            self.assertAlmostEqual(row['velocity_m_s']/row['speed_of_sound_m_s'], row['mach'])
            self.assertAlmostEqual(.5*row['density_kg_m3']*row['velocity_m_s']**2/row['dynamic_pressure_pa'], 1)
            self.assertAlmostEqual(row['density_ratio']*.01801, row['density_kg_m3'])
        self.assertEqual(max(r['dynamic_pressure_pa'] for r in rows), 150000.)
        self.assertEqual(rows[0]['design_q_pa']*1.32, 150000.)

    def test_impossible_low_mach_dynamic_pressure_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no standard height'):
            pressure_state(.6, 30000.)
        cap = .5*GAMMA*101325*.6**2
        self.assertAlmostEqual(pressure_state(.6, cap)['altitude_m'], 0)

    def test_invalid_numeric_inputs_and_heights(self):
        for mach, pressure in ((0, 5000), (.6, -1), (float('nan'), 5000), (.6, float('inf'))):
            with self.assertRaises(ValueError):
                pressure_state(mach, pressure)
        for h in (-1, 90000, float('nan')):
            with self.assertRaises(ValueError):
                atmosphere(h)

    def test_k_plan_keeps_native_low_k_and_covers_all_velocities(self):
        old = [1e-7, .001, 1., 2.6]
        points = scan_matrix()
        ks = frequency_plan(old, 48.81275, 8.338239, points)
        self.assertTrue(set(old).issubset(ks))
        for point in points:
            self.assertGreaterEqual(ks[-1], 1.25*math.pi*48.81275*8.338239/point['velocity_m_s'])


class ModalScreenTests(unittest.TestCase):
    def setUp(self):
        self.model, self.aero, self.roles, self.basis, self.modes = fixture_model()

    def test_real_support_and_sensor_metrics_do_not_fabricate_gaf(self):
        rows, surfaces, imu, supports, geometry = modal_screen(self.model, self.aero, self.basis,
            self.modes, self.roles, [0, 0, 0])
        self.assertEqual([r['mode_id'] for r in rows], list(range(7, 51)))
        self.assertEqual(len(surfaces), 440)
        self.assertEqual(geometry['aero_support_node_count'], 27)
        self.assertEqual(imu['kinematic_rank'], 6)
        self.assertEqual(len(supports), 4)
        for row in rows:
            self.assertIsNone(row['aero_modal_participation_norm'])
            self.assertIsNone(row['qee_row_frobenius_norm'])
            self.assertIsNone(row['elevator_generalized_control_force_norm'])
            self.assertEqual(row['retained'], 'PENDING_STEP2')

    def test_physical_imu_reproduces_rigid_translation_and_pitch(self):
        body = skin_areas(self.model, self.roles)['fuselage']
        xyz = np.array([self.model.nodes[n].xyz for n in self.model.nodes])
        translation, rotation = np.array([.1, -.2, .3]), np.array([.01, .02, -.03])
        self.basis.data[0, :, :3] = translation+np.cross(rotation, xyz)
        pitch, normal, residual, info, _ = virtual_imu(self.model, self.basis, [0, 0, 0], body)
        self.assertAlmostEqual(pitch[0], .02)
        self.assertAlmostEqual(normal[0], .3)
        self.assertLess(residual[0], 1e-12)
        self.assertLess(info['rigid_reproduction_residual'], 1e-12)

    def test_node_order_does_not_change_screening(self):
        original = modal_screen(self.model, self.aero, self.basis, self.modes, self.roles, [0, 0, 0])[0]
        self.basis.node_gridtype = self.basis.node_gridtype[::-1]
        self.basis.data = self.basis.data[:, ::-1]
        current = modal_screen(self.model, self.aero, self.basis, self.modes, self.roles, [0, 0, 0])[0]
        for a, b in zip(original, current):
            self.assertAlmostEqual(a['aero_support_translation_area_rms'], b['aero_support_translation_area_rms'])
            self.assertAlmostEqual(a['imu_pitch_slope_rad_per_modal_coordinate'], b['imu_pitch_slope_rad_per_modal_coordinate'])

    def test_unsupported_node_is_not_silently_accepted(self):
        self.aero.sets[24000001].ids.append(999999)
        with self.assertRaisesRegex(ValueError, 'outside the actual skin'):
            modal_screen(self.model, self.aero, self.basis, self.modes, self.roles, [0, 0, 0])

    def test_repeated_mode_subspace_metrics_ignore_basis_rotation(self):
        self.modes[18]['frequency_hz'] = self.modes[17]['frequency_hz']
        original = modal_screen(self.model, self.aero, self.basis, self.modes, self.roles, [0, 0, 0])[0]
        angle = .31
        rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        self.basis.data[16:18] = np.einsum('ab,bnc->anc', rotation, self.basis.data[16:18])
        current = modal_screen(self.model, self.aero, self.basis, self.modes, self.roles, [0, 0, 0])[0]
        first = next(r for r in original if r['mode_id'] == 17)
        second = next(r for r in current if r['mode_id'] == 17)
        self.assertEqual(second['frequency_neighborhood_mode_ids'], '17;18')
        for key in ('subspace_support_rms_frobenius', 'subspace_imu_pitch_slope_norm',
                    'subspace_imu_normal_displacement_norm'):
            self.assertAlmostEqual(first[key], second[key])

    def test_rank_deficient_sensor_window_is_rejected(self):
        for n in (1, 2, 3, 4):
            self.model.nodes[n].xyz = np.array([0, n, 0.])
        weights = {n: 1. for n in (1, 2, 3, 4, 5, 6)}
        # Move all six proposed supports onto one line.
        for n in weights:
            self.model.nodes[n].xyz = np.array([0, n, 0.])
        with self.assertRaisesRegex(ValueError, 'six local reference motions'):
            virtual_imu(self.model, self.basis, [0, 0, 0], weights)

    def test_role_coverage_missing_and_duplicate_records_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'roles.csv'
            def write(rows):
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=['element_id', 'role', 'owner_components'])
                    writer.writeheader(); writer.writerows(rows)
            rows = list(self.roles.values())
            write(rows)
            self.assertEqual(len(element_roles(path, self.model)), len(rows))
            for invalid in (rows[:-1], rows+[rows[0]]):
                write(invalid)
                with self.assertRaisesRegex(ValueError, 'exactly once'):
                    element_roles(path, self.model)


class NativeInputTests(unittest.TestCase):
    def test_64bit_op4_inventory_and_existing_basis_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'basis.op4'
            def record(stream, payload):
                marker = struct.pack('<i', len(payload))
                stream.write(marker+payload+marker)
            with path.open('wb') as stream:
                for name, matrix in [('MHH', np.eye(50)), ('KHH', np.diag(np.arange(50.))),
                                      ('PHDH', np.eye(60, 50))]:
                    record(stream, struct.pack('<4q16s', 50, -len(matrix), 2, 1, name.encode().ljust(16)))
                    for col in range(50):
                        record(stream, struct.pack('<3q', col+1, 1, len(matrix))+matrix[:, col].astype('<f8').tobytes())
                    record(stream, struct.pack('<3qd', 51, 1, 1, 1.))
            self.assertEqual([r['matrix'] for r in stage.op4_inventory(path)], ['MHH', 'KHH', 'PHDH'])
            phi, mass, stiffness = stage.native.read_native_basis(path, 50)
            self.assertEqual(phi.shape, (60, 50))
            np.testing.assert_array_equal(mass, np.eye(50))
            np.testing.assert_array_equal(np.diag(stiffness), np.arange(50.))
            with path.open('r+b') as stream:
                stream.seek(-4, 2); stream.write(b'bad!')
            with self.assertRaisesRegex(ValueError, 'Corrupt/truncated'):
                stage.op4_inventory(path)

    def test_current_256box_control_definition_and_hinge(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = new_bulk_model()
            model.add_cord2r(26000001, [1., 0., 0.], [1., 0., 1.], [2., 0., 0.])
            model.add_aelist(23000009, list(range(1000, 1256)))
            model.add_aesurf(6001, 'ELEV', 26000001, 23000009)
            write_bulk_include(model, root/'controls.bdf', size=16)
            (root/'main_sol144.bdf').write_text("SOL 144\nCEND\nBEGIN BULK\nINCLUDE 'controls.bdf'\nENDDATA\n")
            (root/'summary.json').write_text(json.dumps({'final_directory': str(root)}))
            control, boxes, paths = stage.read_controls({'records': {'source_summary': str(root/'summary.json')}})
            self.assertEqual(control['box_count'], 256)
            self.assertEqual(len(boxes), 256)
            np.testing.assert_allclose(control['hinge_axis_basic'], [0, 1, 0])
            self.assertIn(root/'controls.bdf', paths)


class GateEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.target = self.base/stage.TARGET_NAME
        self.target.mkdir()
        self.raw = dict(analysis_solution='stage1_wide_mach_pathfinding', output_dir='.',
            stage1_wide_mach_pathfinding=dict(structure_result_dir='../structure',
                flutter_result_dir='../flutter', ase_definition_dir='../ase', historical_ms_dir='../ms'))
        self.path = self.target/'project_config_stage1_wide_mach_pathfinding.json'
        self.path.write_text(json.dumps(self.raw))
        self.config = ProjectConfig.from_json(self.path)

    def tearDown(self):
        self.temporary.cleanup()

    def test_run_is_rejected_before_any_write_or_solver_call(self):
        from main import run_case
        with patch('Nastran.current_flutter.run_nastran', side_effect=AssertionError('No solver')) as solver:
            with self.assertRaisesRegex(ValueError, '门禁1'):
                run_case(self.path, run_sol144=True)
        solver.assert_not_called()
        self.assertFalse((self.target/'results_analysis').exists())

    def test_missing_input_publishes_specific_failure_without_solver_or_generation(self):
        from main import run_case
        with patch('Nastran.current_flutter.source_inputs', side_effect=FileNotFoundError('missing SOL103 OP2')), \
             patch('Nastran.current_flutter.run_nastran', side_effect=AssertionError('No solver')) as solver, \
             patch('main.read_surface_mesh', side_effect=AssertionError('No common generation')), \
             patch('Nastran.output_layout.finish_results', side_effect=AssertionError('No prior summary overwrite')):
            result = run_case(self.path, postprocess_only=True)
        solver.assert_not_called()
        self.assertEqual(result['audit_status'], 'FAIL')
        self.assertIn('missing SOL103 OP2', result['error'])
        self.assertEqual(result['solver_calls'], 0)
        self.assertEqual(json.loads((self.target/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))['status'], 'FAIL')

    def test_output_overlap_is_rejected_before_source_can_be_written(self):
        self.raw['stage1_wide_mach_pathfinding']['structure_result_dir'] = '.'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            ProjectConfig.from_dict(self.raw, config_path=self.path)

    def test_complete_audit_and_repeated_postprocessing_preserve_sources(self):
        from main import run_case
        model, aero, roles, basis, modes = fixture_model()
        source = self.base/'structure'
        analysis = source/'results_analysis'
        analysis.mkdir(parents=True)
        structure = source/'structure.bdf'
        structure.write_text('$ protected material model\n')
        role_path = analysis/'revised_element_roles.csv'
        with role_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['element_id', 'role', 'owner_components'])
            writer.writeheader(); writer.writerows(roles.values())
        for name in ('ase', 'ms'):
            (self.base/name).mkdir()
        (self.base/'ase/sensor_definition.csv').write_text('grid,component\n11040321,5\n')
        (self.base/'ase/elevator_aero_definition.csv').write_text('box_id\n'+'\n'.join(str(i) for i in range(64))+'\n')
        (self.base/'ms/minimum_state_rank_capacity.csv').write_text(
            'aerodynamic_state_count,necessary_output_rank,training_objective_lower_bound,necessary_objective_limit,scope\n'
            '12,22,0.0119668,0.0004,TRAIN_ONLY\n')
        (self.base/'ms/minimum_state_report.md').write_text('Historical 44 modes require necessary rank 22.')
        data = dict(model=model, aero=aero, mass=dict(mass_kg=23489.480352, cg_m=[0, 0, 0]), modes=modes,
            records=dict(source_structure=str(structure), modal_source_dir=str(source/'sol103')),
            files=[structure])
        states = [dict(source_case='case_'+str(i), mach=2+i*.2, dynamic_pressure_pa=5000+i*100,
            velocity_m_s=600+i*60, status='PASS', positive_elastic_roots=0, positive_real_roots=1,
            elastic_max_g=-.001, rigid_oscillation_g=.001) for i in range(22)]
        existing = dict(states=states, matrices=[], roots=[], physical=[], mode_growth_weight=np.zeros(50),
            source_summary={'reduced_frequency_table': [1e-7, .001, 1.]})
        controlled = dict(hinge_origin_basic_m=[28, 0, 0], hinge_axis_basic=[0, 1, 0])
        protected = [p for p in self.base.rglob('*') if p.is_file() and not p.is_relative_to(self.target)]
        before = stage.native.snapshot(protected)
        with patch.object(stage.native, 'source_inputs', return_value=data), \
             patch.object(stage, '_op2', return_value=SimpleNamespace(eigenvectors={1: basis})), \
             patch.object(stage, 'read_controls', return_value=(controlled, [{'box_id': i} for i in range(256)], [])), \
             patch.object(stage, 'audit_existing', return_value=existing), \
             patch('Nastran.wide_mach_results.plot_gate1', side_effect=lambda path, tables: path.write_bytes(b'figure')), \
             patch.object(stage.native, 'run_nastran', side_effect=AssertionError('No solver')) as solver:
            first = run_case(self.path)
            second = run_case(self.path, postprocess_only=True)
        solver.assert_not_called()
        self.assertEqual(first['audit_status'], 'PASS', first.get('error'))
        self.assertEqual(second['audit_status'], 'PASS', second.get('error'))
        self.assertEqual(stage.native.snapshot(protected), before)
        self.assertEqual(first['proposed_execution']['base_physical_states'], 128)
        self.assertEqual(first['proposed_execution']['base_solver_tasks'], 30)
        self.assertEqual(first['gate1_status'], 'AWAITING_USER_CONFIRMATION')
        self.assertIsNone(first['reduction_definition']['selected_modes'])
        self.assertEqual(first['numerical_status'], 'NOT_RUN_NEW_SOL145')
        rows = stage.read_csv(self.target/'results_analysis/modal_screening_ranking.csv')
        self.assertEqual(len(rows), 44)
        self.assertTrue(all(r['qee_row_frobenius_norm'] == '' for r in rows))
        self.assertTrue(all(r['retained'] == 'PENDING_STEP2' for r in rows))
        self.assertFalse(list(self.target.rglob('*.bdf')))
        self.assertIn('最终采用任务', (self.target/'任务说明.txt').read_text(encoding='utf-8'))
        self.assertIn('128', (self.target/'step1_readonly_audit_report.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
