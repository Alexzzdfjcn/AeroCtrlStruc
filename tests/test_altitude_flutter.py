import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran import altitude_flutter as flutter
from Nastran import current_flutter as native
from Nastran.flutter_search import read_f06_roots
from Nastran.pynastran_adapter import write_bulk_include
from tests import test_current_flutter as fixtures

root = fixtures.root


class FakeJobs:
    def __init__(self, config, options, source, result, ks, *, crossing=3.2, mixed=False):
        self.options, self.result, self.crossing, self.mixed = options, result, crossing, mixed
        self.rows, self.calls, self.projector = [], [], object()

    def point(self, mach, physical=False, prefix='mach'):
        self.calls.append((mach, physical, prefix))
        sound = self.options['speed_of_sound_m_s']
        rows = [root(mach*sound, crossing=self.crossing*sound, mixed=self.mixed),
                root(mach*sound, crossing=20000., mode=8, native_branch=2)]
        name = flutter.case_name(mach, prefix)
        for r in rows:
            r.update(mach=mach, native_f06=str(self.options['target']/name/'main_sol145.f06'),
                native_op2=str(self.options['target']/name/'main_sol145.op2'))
            if physical:
                r['physical_elastic_deformation_ratio'] = math.sqrt(r['P_EL'])
        self.result['jobs'][name] = dict(status='PASS', solution=145,
            directory=str(self.options['target']/name), mach=mach, velocity_m_s=mach*sound, box_count=7296)
        self.rows += rows
        return rows


def physical(directory, row, projector):
    return dict(status='PASS', projection_residual=1e-8,
        physical_elastic_deformation_ratio=math.sqrt(row['P_EL']), physical_elastic_fraction=row['P_EL'])


class AltitudeFlutterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.config = ProjectConfig.from_dict(dict(analysis_solution='sol145_current_flutter',
            output_dir='flutter', unit_system='SI', sol145_current_flutter=dict(
                flight_path_mode='constant_altitude', source_result_dir='source')), config_path=self.base/'config.json')
        self.options = native.settings(self.config)

    def tearDown(self):
        self.temporary.cleanup()

    def fixture(self):
        source = fixtures.CurrentFlutterTests.fixture(self)
        source['mass']['inertia_cg_kg_m2'] = np.eye(3).tolist()
        source['native_mass'] = source['mass']
        folder = Path(source['records']['source_structure']).parent
        modal, final = folder/'sol103', folder/'mesh_7296'
        modal.mkdir()
        final.mkdir()
        (modal/'main_sol103.bdf').write_text("SOL 103\nCEND\nBEGIN BULK\nEIGRL,1,,,50,,,8.0,MASS\nINCLUDE '../structure.bdf'\nENDDATA\n")
        write_bulk_include(source['aero'], final/'caero_aerodynamic_model.bdf', size=16)
        (final/'constraints.bdf').write_text('$ trim reference, not a flutter input\n')
        (final/'main_sol144.bdf').write_text("SOL 144\nCEND\nBEGIN BULK\nINCLUDE '../structure.bdf'\nINCLUDE 'caero_aerodynamic_model.bdf'\nINCLUDE 'constraints.bdf'\nENDDATA\n")
        summary = dict(status='PASS', numerical_status='PASS', adoption_status='ADOPTED',
            final_case='mesh_7296', final_directory=str(final), cases={'mesh_7296': {'status': 'PASS'}},
            modal_shift_scale_hz=8., mass_properties=source['mass'],
            modal=dict(directory=str(modal), status='PASS'), sources={'aero_geometry': 'DO_NOT_USE_OLDER_GEOMETRY'})
        (folder/'results_analysis').mkdir()
        summary_path = folder/'results_analysis/analysis_summary.json'
        summary_path.write_text(json.dumps(summary))
        for directory, stem in ((modal, 'main_sol103'), (final, 'main_sol144')):
            for suffix in ('.f06', '.f04', '.log', '.op2'):
                (directory/(stem+suffix)).write_bytes(b'dummy native')
        source['records'].update(source_summary=str(summary_path), modal_source_dir=str(modal),
            aero_geometry=str(final/'caero_aerodynamic_model.bdf'))
        source['files'] = [summary_path, folder/'structure.bdf']
        return source

    def test_grid_and_atmosphere_are_linked(self):
        grid = flutter.mach_grid(self.options)
        self.assertEqual(grid, [2+i*.25 for i in range(17)])
        for m in grid:
            opts = flutter.point_options(self.options, m)
            point = native.flight_point(opts, m*opts['speed_of_sound_m_s'])
            self.assertEqual(point['mach'], m)
            self.assertAlmostEqual(point['dynamic_pressure_pa'], .5*.01801*point['velocity_m_s']**2)
        self.assertAlmostEqual(self.options['reference_q_pa'], 13123.768934, places=5)
        self.assertAlmostEqual(4*self.options['speed_of_sound_m_s'], 1207.2228)

    def test_old_configuration_keeps_fixed_mach_defaults(self):
        self.config.sol145_current_flutter.pop('flight_path_mode')
        options = native.settings(self.config)
        self.assertEqual(options['mach'], 4.)
        self.assertEqual(options['extension_ends'], [4000., 6000.])

    def test_bad_mode_and_range_are_rejected(self):
        for key, value in (('mach_start', 1.), ('normal_modes', 44), ('epsilon', 1e-6),
                           ('mach_step', .3), ('flight_path_mode', 'unknown')):
            with self.subTest(key=key):
                old = self.config.sol145_current_flutter.copy()
                self.config.sol145_current_flutter[key] = value
                with self.assertRaises(ValueError):
                    native.settings(self.config)
                self.config.sol145_current_flutter = old

    def test_source_overlap_rejected_before_pending_write(self):
        self.config.output_dir = 'source/child'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            native.run_current_flutter(self.config)
        self.assertFalse((self.base/'source').exists())

    def test_current_layout_uses_actual_includes(self):
        source = self.fixture()
        folder = self.base/'source'
        summary = json.loads(Path(source['records']['source_summary']).read_text())
        structure, aero, inputs = flutter.source_layout(folder, summary)
        self.assertEqual(structure, folder/'structure.bdf')
        self.assertEqual(aero, folder/'mesh_7296/caero_aerodynamic_model.bdf')
        self.assertIn(folder/'mesh_7296/constraints.bdf', inputs)
        self.assertNotIn('DO_NOT_USE', str(aero))

    def test_missing_include_and_cycles_stop(self):
        file = self.base/'main.bdf'
        file.write_text("INCLUDE 'missing.bdf'\n")
        with self.assertRaisesRegex(ValueError, 'Missing'):
            flutter.includes(file)
        file.write_text("INCLUDE 'main.bdf'\n")
        with self.assertRaisesRegex(ValueError, 'Cyclic'):
            flutter.includes(file)

    def test_unicode_include_paths_and_source_structure_mismatch(self):
        self.base = self.base/'中文路径'
        self.base.mkdir()
        source = self.fixture()
        summary = json.loads(Path(source['records']['source_summary']).read_text())
        self.assertEqual(flutter.source_layout(self.base/'source', summary)[0], self.base/'source/structure.bdf')
        summary['modal']['structure_path'] = str(self.base/'different.bdf')
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            flutter.source_layout(self.base/'source', summary)

    def test_modified_source_shift_is_rejected(self):
        source = self.fixture()
        summary = json.loads(Path(source['records']['source_summary']).read_text())
        summary['modal_shift_scale_hz'] = 4.
        with self.assertRaisesRegex(ValueError, 'SHFSCL'):
            flutter.source_layout(self.base/'source', summary)

    def test_current_source_reader_accepts_numerically_valid_limit_status(self):
        source = self.fixture()
        path = Path(source['records']['source_summary'])
        summary = json.loads(path.read_text())
        summary['status'] = 'OUTSIDE_ELEVATOR_LIMIT'
        path.write_text(json.dumps(summary))
        with patch.object(native, 'completed'), patch.object(native, '_model_mass', return_value=source['mass']), \
             patch.object(native, 'native_mass_properties_f06', return_value=source['mass']), \
             patch.object(native, 'read_modal_eigenvalues_f06', return_value=source['modes']), \
             patch.object(native, '_op2', return_value=SimpleNamespace(eigenvectors={1: object()})), \
             patch.object(native, 'rigid_basis_audit', return_value=([{'status': 'PASS'}], [], [])):
            result = native.source_inputs(self.config, self.options)
        self.assertEqual(result['records']['modal_structure'], str(self.base/'source/structure.bdf'))
        self.assertEqual(result['records']['source_status'], 'OUTSIDE_ELEVATOR_LIMIT')

    def test_failed_source_is_rejected(self):
        source = self.fixture()
        path = Path(source['records']['source_summary'])
        summary = json.loads(path.read_text())
        summary['numerical_status'] = 'FAIL'
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'native numerical'):
            native.source_inputs(self.config, self.options)

    def test_preparation_is_solver_free_repeatable_and_free_free(self):
        source = self.fixture()
        before = native.snapshot(source['files'])
        with patch.object(native, 'source_inputs', return_value=source), patch.object(native, 'run_nastran') as solver:
            first = native.run_current_flutter(self.config)
            prepared = [p for p in self.options['target'].rglob('*.bdf')]
            times = {p: p.stat().st_mtime_ns for p in prepared}
            second = native.run_current_flutter(self.config)
        self.assertEqual(first['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(len(second['jobs']), 17)
        solver.assert_not_called()
        self.assertEqual(native.snapshot(source['files']), before)
        self.assertEqual({p: p.stat().st_mtime_ns for p in prepared}, times)
        for mach in flutter.mach_grid(self.options):
            folder = self.options['target']/flutter.case_name(mach)
            model = native._read_model(folder/'flutter_parameters.bdf')
            self.assertEqual(model.methods[1].nd, 50)
            self.assertEqual(model.methods[1].shfscl, 8.)
            self.assertFalse(model.spcs or model.mpcs or model.suport)
            self.assertEqual(list(model.flfacts.values())[1].factors[0], mach)
            self.assertAlmostEqual(abs(list(model.flfacts.values())[2].factors[0]), mach*301.8057)
            text = (folder/'main_sol145.bdf').read_text()
            self.assertNotIn('constraints.bdf', text)
            self.assertNotIn('SPC =', text)
            self.assertNotIn('MPC =', text)
            self.assertNotIn('TRIM =', text)
        description = (self.options['target']/'任务说明.txt').read_text(encoding='utf-8')
        self.assertIn('成对Mach', description)
        self.assertIn('任务引用与复用关系', description)

    def test_pilot_failure_stops_scan(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [])
        def fail(mach, **kwargs):
            jobs.calls.append(mach)
            raise ValueError('native pilot failed')
        jobs.point = fail
        with self.assertRaisesRegex(ValueError, 'pilot'):
            flutter.search(jobs, self.options)
        self.assertEqual(jobs.calls, [4.])

    def test_rigid_space_check_uses_actual_op4_not_an_absent_real_op2_table(self):
        source = self.fixture()
        jobs = flutter.AltitudeSearch(self.config, self.options, source, {'jobs': {}}, [1e-5, .1])
        def solved(name, speeds, **kwargs):
            jobs.result['jobs'][name] = dict(status='PASS', directory=str(self.options['target']/name))
            return []
        with patch.object(jobs, 'solve', side_effect=solved), \
             patch.object(native, '_op2', side_effect=AssertionError('No independent real SOL145 OP2 table')), \
             patch.object(native, 'read_modal_eigenvalues_f06', return_value=source['modes']), \
             patch.object(native, 'read_native_basis', return_value=(np.eye(50), np.eye(50), np.eye(50))):
            jobs.point(4.)
        self.assertEqual(jobs.result['jobs']['mach_4']['rigid_space_status'], 'PASS')

    def test_crossing_is_refined_on_paired_conditions(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [])
        with patch.object(native, 'physical_check', side_effect=physical):
            rows, critical, status = flutter.search(jobs, self.options)
        self.assertEqual(status, 'BRACKETED_CURRENT_44_ELASTIC_MODES')
        self.assertAlmostEqual(critical['mach'], 3.2)
        self.assertLessEqual(critical['bracket_relative_width'], .005)
        self.assertLess(critical['lower_g'], 0)
        self.assertGreater(critical['upper_g'], 0)
        self.assertEqual(sum(m == 4. for m, _, _ in jobs.calls), 1)
        self.assertTrue(all(2 <= r['mach'] <= 6 for r in rows))

    def test_one_percent_bracket_stops_before_extra_bisection(self):
        self.config.sol145_current_flutter['relative_velocity_bracket'] = .01
        options = native.settings(self.config)
        jobs = FakeJobs(None, options, None, {'jobs': {}}, [])
        original_point = jobs.point
        def native_residual(mach, **kwargs):
            rows = original_point(mach, **kwargs)
            if kwargs.get('prefix') == 'critical':
                rows[0].update(nastran_damping_g=1e-4, eigenvalue_real=.005)
            return rows
        jobs.point = native_residual
        with patch.object(native, 'physical_check', side_effect=physical):
            _, critical, status = flutter.search(jobs, options)
        self.assertEqual(status, 'BRACKETED_CURRENT_44_ELASTIC_MODES')
        self.assertLessEqual(critical['bracket_relative_width'], .01)
        self.assertGreater(critical['bracket_relative_width'], .005)
        self.assertEqual(jobs.calls[-1][1:], (True, 'critical'))
        self.assertEqual(critical['native_damping_g'], 1e-4)
        self.assertEqual(critical['native_growth_s_inverse'], .005)
        self.assertEqual(options['epsilon'], 1e-5)
        self.config.sol145_current_flutter['relative_velocity_bracket'] = .0101
        with self.assertRaises(ValueError):
            native.settings(self.config)

    def test_mixed_mode_crossing_is_retained(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [], mixed=True)
        with patch.object(native, 'physical_check', side_effect=physical):
            _, critical, _ = flutter.search(jobs, self.options)
        self.assertEqual(critical['physical_classification'], 'RIGID_ELASTIC_COUPLED')

    def test_near_rigid_physical_response_is_not_automatically_flutter(self):
        row = dict(P_EL=1e-12, physical_check=dict(projection_residual=1e-6, physical_elastic_deformation_ratio=1e-6))
        self.assertEqual(flutter.classify_physical(row), 'UNRESOLVED_NEAR_RIGID')
        row['physical_check'] = dict(projection_residual=1e-8, physical_elastic_deformation_ratio=1e-5)
        self.assertEqual(flutter.classify_physical(row), 'RIGID_ELASTIC_COUPLED')
        row['root_class'] = 'RIGID_COMPLEX'
        self.assertEqual(flutter.classify_physical(row), 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE')

    def test_pure_real_root_matching_is_reported_separately(self):
        rows = [root(600.), root(700.)]
        for r in rows:
            r.update(root_type='real', eigenvalue_imag=0., frequency_hz=0., nastran_damping_g=None,
                root_class='RIGID_REAL')
        tracked = [dict(r, matched_branch_id=1, match_type='UNMATCHED', match_unique=False) for r in rows]
        with patch.object(flutter, 'track_speeds', return_value=(tracked, [(600., 700.)])):
            _, unresolved, candidates = flutter.tracking(rows)
        self.assertEqual(unresolved, [])
        self.assertEqual(candidates, [])

    def test_near_multiple_subspace_is_not_a_unique_crossing(self):
        rows = [root(600., crossing=650.), root(700., crossing=650.)]
        tracked = [dict(r, matched_branch_id=1, match_type='NEAR_MULTIPLE_SUBSPACE', match_unique=False) for r in rows]
        with patch.object(flutter, 'track_speeds', return_value=(tracked, [])):
            _, unresolved, candidates = flutter.tracking(rows)
        self.assertEqual(unresolved, [(600., 700.)])
        self.assertEqual(candidates[0]['status'], 'UNRESOLVED_CROSSING')

    def test_matching_budget_is_finite(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [], crossing=20.)
        original = flutter.tracking
        def uncertain(rows):
            tracked, _, _ = original(rows)
            speeds = sorted({r['velocity_m_s'] for r in rows})
            return tracked, [(speeds[0], speeds[1])], []
        with patch.object(flutter, 'tracking', side_effect=uncertain):
            _, critical, status = flutter.search(jobs, self.options)
        self.assertIsNone(critical)
        self.assertEqual(status, 'UNRESOLVED_BRANCH_MATCHING')
        self.assertEqual(jobs.result['matching_extra_points'], 32)
        self.assertEqual(len(jobs.calls), 49)

    def test_native_branch_swap_does_not_change_tracking(self):
        rows = []
        for speed in (600., 700., 800.):
            rows += [root(speed, crossing=750., native_branch=2 if speed == 700 else 1),
                     root(speed, crossing=20000., mode=8, native_branch=1 if speed == 700 else 2)]
        tracked, unresolved, candidates = flutter.tracking(rows)
        self.assertFalse(unresolved)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(len({r['matched_branch_id'] for r in tracked if r['dominant_mode'] == 7}), 1)

    def test_no_crossing_does_not_expand_range(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [], crossing=20.)
        rows, critical, status = flutter.search(jobs, self.options)
        self.assertIsNone(critical)
        self.assertEqual(status, 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        self.assertEqual(len(jobs.calls), 17)
        self.assertEqual(min(r['mach'] for r in rows), 2.)
        self.assertEqual(max(r['mach'] for r in rows), 6.)

    def test_near_neutral_midpoint_uses_resolved_endpoints(self):
        jobs = FakeJobs(None, self.options, None, {'jobs': {}}, [], crossing=3.25)
        with patch.object(native, 'physical_check', side_effect=physical):
            _, critical, status = flutter.search(jobs, self.options)
        self.assertEqual(status, 'BRACKETED_CURRENT_44_ELASTIC_MODES')
        self.assertLess(critical['lower_g'], 0)
        self.assertGreater(critical['upper_g'], 0)

    def test_lower_bound_growth_keeps_first_boundary_empty(self):
        source = self.fixture()
        def jobs(config, options, source, result, ks):
            return FakeJobs(config, options, source, result, ks, crossing=1.5)
        with patch.object(native, 'source_inputs', return_value=source), patch.object(flutter, 'AltitudeSearch', side_effect=jobs):
            result = native.run_current_flutter(self.config, run_requested=True)
        self.assertEqual(result['flutter_status'], 'UNSTABLE_AT_SEARCH_LOWER_BOUND')
        self.assertEqual(result['numerical_status'], 'PASS')
        self.assertIsNone(result['critical'])
        self.assertEqual(result['final_case'], 'mach_4')
        self.assertEqual(result['mesh_status'], 'NOT_RUN')
        report = (self.options['target']/'results_analysis/flutter_report.md').read_text(encoding='utf-8')
        self.assertIn('最低扫描点已存在', report)

    def test_missing_result_is_failed_not_published(self):
        source = self.fixture()
        with patch.object(native, 'source_inputs', return_value=source), \
             patch.object(flutter.AltitudeSearch, 'point', side_effect=ValueError('missing OP2')):
            result = native.run_current_flutter(self.config, run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['flutter_status'], 'NOT_PUBLISHED')
        self.assertIn('missing OP2', result['error'])
        self.assertIsNone(result['final_case'])

    def test_running_report_replaces_previous_failure_before_native_dispatch(self):
        source = self.fixture()
        report = self.options['target']/'results_analysis/flutter_report.md'
        report.parent.mkdir(parents=True)
        report.write_text('old failure')
        def point(*args, **kwargs):
            self.assertIn('RUNNING', report.read_text(encoding='utf-8'))
            self.assertNotIn('old failure', report.read_text(encoding='utf-8'))
            raise ValueError('current native failure')
        with patch.object(native, 'source_inputs', return_value=source), patch.object(flutter.AltitudeSearch, 'point', side_effect=point):
            result = native.run_current_flutter(self.config, run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertIn('current native failure', report.read_text(encoding='utf-8'))

    def test_mach_rounding_is_explicit_and_does_not_mask_wrong_mach(self):
        path = self.base/'sample.f06'
        path.write_text(' SUBCASE 1\n POINT = 1 MACH NUMBER = 3.2031 DENSITY RATIO = 1.0000 METHOD = PK\n'
            ' KFREQ INVERSE VELOCITY DAMPING FREQUENCY REAL IMAGINARY\n'
            ' .1 10 966.7 -.01 10 -0.3 62.8\n\n')
        point = dict(mach=3.203125, velocity_m_s=966.7, density_kg_m3=.01801, dynamic_pressure_pa=1.)
        with self.assertRaisesRegex(ValueError, 'state differs'):
            read_f06_roots(path, .01801, points={1: point})
        rows = read_f06_roots(path, .01801, points={1: point}, mach_tolerance=5.0001e-5)
        self.assertEqual(len(rows), 1)
        point['mach'] = 3.21
        with self.assertRaisesRegex(ValueError, 'state differs'):
            read_f06_roots(path, .01801, points={1: point}, mach_tolerance=5.0001e-5)

    def test_participation_uses_root_identity_not_only_dominant_mode(self):
        from Nastran.current_flutter_results import participation
        first, second = root(700.), root(700.)
        first['matched_branch_id'], second['matched_branch_id'] = 1, 2
        second['coefficients'] = np.zeros(50, dtype=complex)
        second['coefficients'][6:8] = [math.sqrt(.6), math.sqrt(.4)]
        selected = dict(second, matched_branch_id=2)
        rows = participation(self.base, [first, second], selected)
        self.assertAlmostEqual(rows[7]['participation_fraction'], .4)


if __name__ == '__main__':
    unittest.main()
