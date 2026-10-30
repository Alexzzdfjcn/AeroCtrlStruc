import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from config import ProjectConfig
from Nastran import stage1_wide_mach_pathfinding as stage
from Nastran import wide_mach_execution as execution
from Nastran import wide_mach_native as decks
from Nastran import wide_mach_search as search
from Nastran.wide_mach_atmosphere import MACHS, pressure_state, scan_matrix


KS = [.001, .01, .1, 1.]


def root(q, g=-.02, *, mach=4., branch=1, mode=7, velocity=1200.):
    c = np.eye(50, dtype=complex)[:, mode-1]
    elastic = mode > 6
    omega = 2*math.pi*(10. if elastic else .1)
    return dict(mach=mach, dynamic_pressure_pa=q, velocity_m_s=velocity,
        density_kg_m3=2*q/velocity**2, subcase=1, branch=branch, representative=True,
        coefficients=c, P_RB=0. if elastic else 1., P_EL=1. if elastic else 0.,
        root_type='oscillatory', root_class='ELASTIC_COMPLEX' if elastic else 'RIGID_COMPLEX',
        frequency_hz=omega/(2*math.pi), eigenvalue_real=g*omega/2, eigenvalue_imag=omega,
        nastran_damping_g=g, sigma_tolerance=1e-7, g_tolerance=1e-7,
        dominant_mode=mode, second_mode=mode+1, source_case=decks.name_for_mach(mach)+'/pressure_scan',
        result_origin='CURRENT_STAGE2_NATIVE', native_op2='unused/main_sol145.op2', native_f06='unused/main_sol145.f06')


class DeckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/'structure.bdf').write_text('GRID,1,,0.,0.,0.\n')
        (self.root/'aero_flutter.bdf').write_text('AERO,,1.,1.,.01801\n')

    def tearDown(self):
        self.temp.cleanup()

    def test_128_states_have_single_matched_subcases_and_repeat_inputs(self):
        points = scan_matrix()
        self.assertEqual(len(points), 128)
        count = 0
        for mach in MACHS:
            states = [p for p in points if p['mach'] == mach]
            d = self.root/decks.name_for_mach(mach)/'pressure_scan'
            actual = decks.write_deck(d, mach, states, KS)
            execution.validate_deck(d, actual, KS, self.root)
            model = execution.native._read_model(d/'flutter_parameters.bdf')
            self.assertTrue(all(f.imethod == 'L' for f in model.flutters.values()))  # reader coercion; inspect written TCUB below
            self.assertIn('TCUB', (d/'flutter_parameters.bdf').read_text())
            self.assertEqual(len(model.flfacts), len(states)*3)
            self.assertTrue(all(len(f.factors) == 1 for f in model.flfacts.values()))
            before = {p: p.stat().st_mtime_ns for p in d.glob('*.bdf')}
            decks.write_deck(d, mach, states, KS)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in d.glob('*.bdf')})
            count += len(actual)
        self.assertEqual(count, 128)

    def test_control_has_one_massless_epoint_and_full_row_addressed_downwash(self):
        d = self.root/'mach_4p00'/'control_matrix_export'
        control = dict(d1=np.zeros((7296, 1)), d2=np.zeros((7296, 1)), box_ids=list(range(7296)))
        control['d1'][7000:] = 1.
        control['d2'][7000:] = 2.
        points = decks.write_deck(d, 4., [pressure_state(4., 5000.)], KS, control=control)
        execution.validate_deck(d, points, KS, self.root, control=True)
        model = execution.native._read_model(d/'elevator_downwash.bdf')
        self.assertEqual(len(model.epoints), 1)
        self.assertFalse(model.elements or model.masses)
        np.testing.assert_allclose(model.dmi['D1JE'].get_matrix()[0], control['d1'])
        self.assertIn('NO ROOT SCAN', (d/'main_sol145.bdf').read_text())

    def test_subcase_mismatch_and_trim_include_fail(self):
        d = self.root/'mach_4p00'/'pressure_scan'
        points = decks.write_deck(d, 4., [pressure_state(4., 5000.)], KS)
        wrong = {1: dict(points[1], density_kg_m3=points[1]['density_kg_m3']*2)}
        with self.assertRaisesRegex(ValueError, 'FLFACT'):
            execution.validate_deck(d, wrong, KS, self.root)
        (self.root/'structure.bdf').write_text('SPC1,1,123456,1\n')
        with self.assertRaisesRegex(ValueError, 'trim constraint'):
            execution.validate_deck(d, points, KS, self.root)

    def test_adaptive_jobs_do_not_duplicate_all_gaf_files(self):
        d = self.root/'mach_4p00'/'refine_q_6000'
        decks.write_deck(d, 4., [pressure_state(4., 6000.)], KS, export_gaf=False)
        text = (d/'main_sol145.bdf').read_text()
        self.assertNotIn("ASSIGN OUTPUT4='gaf_", text)
        self.assertIn('native_basis.op4', text)


class MatrixTests(unittest.TestCase):
    def test_msc_message_concatenates_label_and_counter(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d/'main_sol145.f06').write_text(
                ' ^^^WIDE GAF1         4.000000E+00  1.000000E-07  10\n'
                ' ^^^WIDE GAF2         4.000000E+00  1.000000E-06  100\n')
            for i in (1, 2):
                (d/f'gaf_{i:03d}.op4').write_bytes(b'OP4')
            result = decks.matrix_index(d, 4., [1e-7, 1e-6])
            self.assertEqual([r['native_counter'] for r in result], [1, 2])

    def test_native_trace_is_keyed_by_actual_mach_and_k(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d/'main_sol145.f06').write_text('^^^WIDE GAF 2 4.0 .01\n^^^WIDE GAF 1 4.0 .001\n')
            for i in (1, 2):
                (d/f'gaf_{i:03d}.op4').write_bytes(b'OP4')
            result = decks.matrix_index(d, 4., [.001, .01])
            self.assertEqual([r['native_counter'] for r in result], [1, 2])
            with self.assertRaisesRegex(ValueError, 'Mach/k'):
                decks.matrix_index(d, 5., [.001, .01])
            (d/'main_sol145.f06').write_text('^^^WIDE GAF 1 4.0 .001\n^^^WIDE GAF 1 4.0 .001\n')
            with self.assertRaises(ValueError):
                decks.matrix_index(d, 4., [.001, .01])

    def control_data(self):
        rng = np.random.default_rng(101)
        common = rng.normal(size=(64, 50))
        ph = np.zeros((65, 51))
        ph[:, :50] = np.insert(common, 17, 0., axis=0)
        ph[17, 50] = 1.
        mass = np.diag([1.]*50+[0.])
        data = dict(PHDH=ph, MHH=mass, KHH=mass.copy(), EPHI=np.eye(1, 51, 50),
            GDKI=rng.normal(size=(8, 50)), GPIK=rng.normal(size=(50, 8)),
            D1JE=np.ones((8, 1)), D2JE=np.ones((8, 1))*2)
        q = np.eye(51, dtype=complex)
        q[-1] = 0.
        q[:50, -1] = np.arange(1, 51)*(.01+.02j)
        expected = dict(d1=data['D1JE'], d2=data['D2JE'], box_ids=list(range(8)))
        return common, data, q, expected

    def test_control_projection_removes_actual_epoint_row_without_old_box_count(self):
        common, data, q, expected = self.control_data()
        with patch.object(decks, 'read_matrices', side_effect=lambda p: data if p.name == 'native_basis.op4' else {'QHH': q}), \
             patch.object(decks, 'matrix_index', return_value=[dict(native_file=Path('gaf_001.op4'))]):
            col, projection, index, check = decks.control_gaf(Path('.'), 4., [.001], common,
                np.eye(50, dtype=complex)[None], expected)
        np.testing.assert_allclose(col[0], q[:50, -1])
        self.assertEqual(projection['aero_phi'].shape, (8, 50))
        self.assertEqual(check['status'], 'PASS')

    def test_control_mass_or_gaf_changes_cannot_be_reused(self):
        common, data, q, expected = self.control_data()
        for failure in ('mass', 'gaf', 'downwash'):
            changed = {k: v.copy() for k, v in data.items()}
            matrix = q.copy()
            if failure == 'mass':
                changed['MHH'][-1, -1] = 1.
            elif failure == 'gaf':
                matrix[0, 0] *= 2
            else:
                changed['D1JE'] *= -1
            with patch.object(decks, 'read_matrices', side_effect=lambda p: changed if p.name == 'native_basis.op4' else {'QHH': matrix}), \
                 patch.object(decks, 'matrix_index', return_value=[dict(native_file=Path('gaf_001.op4'))]), \
                 self.assertRaises(ValueError):
                decks.control_gaf(Path('.'), 4., [.001], common, np.eye(50)[None], expected)


class BranchTests(unittest.TestCase):
    def test_variable_density_f06_rounding_and_real_root_pairing(self):
        from Nastran.flutter_search import read_f06_roots
        native = execution.native
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            points = {i: dict(p, subcase=i) for i, p in enumerate(
                [p for p in scan_matrix() if p['mach'] == 4.], 1)}
            f06 = d/'main_sol145.f06'
            text = (' SUBCASE 10\n'
                ' POINT = 1 MACH NUMBER = 4.0000 DENSITY RATIO = 1.1957E+01 METHOD = PK\n'
                ' KFREQ VELOCITY\n'
                ' 1.0834 9.2305356E-01 1.1802780E+03 -3.1811356E-08 4.8812740E+01 -4.8782634E-06 3.0669949E+02\n\n')
            f06.write_text(text)
            rows = read_f06_roots(f06, decks.RHO_REF, points={10: points[10]}, density_rounding=True)
            self.assertEqual(rows[0]['dynamic_pressure_pa'], 150000.)
            f06.write_text(text.replace('1.1957E+01', '1.1956E+01'))
            with self.assertRaisesRegex(ValueError, 'state differs'):
                read_f06_roots(f06, decks.RHO_REF, points={10: points[10]}, density_rounding=True)
            f06.write_text(''.join(
                ' LESS CRITICAL REAL ROOTS FOR LOOP 1 MACH VELOCITY DENSITY\n'
                f' 4.00000E+00 1.18028E+03 {p["density_ratio"]:.5E}\n\n'
                ' KFREQ DAMPING COMPLEX EIGENVALUE\n\n'
                ' 0.0000 -1.0000000E-03 -2.0000000E-01 0.0000000E+00\n\n'
                for sid, p in points.items() if sid >= 6))
            rows = native.remaining_real_roots(f06, points, decks.RHO_REF)
            self.assertEqual([r['subcase'] for r in rows], [6, 7, 8, 9, 10])
            wrong = {sid: dict(p, density_ratio=1., density_kg_m3=decks.RHO_REF)
                for sid, p in points.items()}
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                native.remaining_real_roots(f06, wrong, decks.RHO_REF)

    def test_equal_velocities_do_not_merge_different_pressures_and_branch_swaps(self):
        rows = [root(5000., -.02, branch=1, mode=7), root(5000., -.03, branch=2, mode=8),
            root(10000., -.01, branch=2, mode=7), root(10000., -.02, branch=1, mode=8)]
        tracked, gaps, candidates = search.tracking(rows)
        self.assertEqual(len(tracked), 4)
        self.assertFalse(gaps or candidates)
        identities = {r['dynamic_pressure_pa']: r['matched_branch_id'] for r in tracked if r['dominant_mode'] == 7}
        self.assertEqual(len(set(identities.values())), 1)
        self.assertEqual({r['velocity_m_s'] for r in tracked}, {1200.})

    def test_refine_uses_one_percent_q_bracket_and_retains_mixed_mode(self):
        calls = []
        def solve(q, prefix):
            calls.append((q, prefix))
            return [root(q, (q-7654.)/1e5)]
        initial = solve(5000., 'base')+solve(10000., 'base')
        budget = dict(matching_extra_points=0)
        physical = lambda r: dict(projection_residual=1e-8, physical_elastic_deformation_ratio=.2)
        tracked, boundaries, gaps = search.search_mach(initial, solve, physical, budget)
        self.assertEqual(boundaries[0]['status'], 'BRACKETED')
        self.assertLessEqual(boundaries[0]['bracket_relative_width'], .01)
        self.assertEqual(boundaries[0]['physical_classification'], 'ELASTIC')
        mixed = root(7654., .001)
        mixed.update(P_EL=.6, P_RB=.4)
        mixed['physical_check'] = physical(mixed)
        from Nastran.altitude_flutter import classify_physical
        self.assertEqual(classify_physical(mixed), 'RIGID_ELASTIC_COUPLED')

    def test_lowest_point_unstable_and_no_crossing_are_not_invented_boundaries(self):
        planned = [dict(design_q_reachable=True)]
        e = search.envelope(4., [root(5000., .01), root(10000., .02)], [], [], planned)
        self.assertEqual(e['elastic_status'], 'LOWEST_POINT_ALREADY_UNSTABLE')
        self.assertIsNone(e['q_f_elastic_pa'])
        e = search.envelope(4., [root(5000.), root(10000.)], [], [], planned)
        self.assertEqual(e['elastic_status'], 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        real = dict(root(10000.), root_type='real', eigenvalue_real=.001, nastran_damping_g=None)
        e = search.envelope(4., [root(5000.), root(10000.), real], [], [], planned)
        self.assertEqual(e['positive_real_root_records'], 1)

    def test_near_neutral_sign_noise_and_ambiguous_identity_stay_unresolved(self):
        rows = [root(5000., -1e-10), root(10000., 1e-10)]
        _, gaps, candidates = search.tracking(rows)
        self.assertEqual(candidates[0]['status'], 'UNRESOLVED_CROSSING')
        self.assertTrue(gaps)
        with self.assertRaisesRegex(ValueError, 'identity'):
            search.associate([root(7500., mode=7), root(7500., branch=2, mode=7)], root(5000.))

    def test_near_repeated_subspace_does_not_certify_unique_critical_identity(self):
        a, b = root(5000., mode=7), root(5000., mode=8, branch=2)
        c, d = root(10000., mode=7), root(10000., mode=8, branch=2)
        c['coefficients'] = (a['coefficients']+b['coefficients'])/math.sqrt(2)
        d['coefficients'] = (a['coefficients']-b['coefficients'])/math.sqrt(2)
        tracked, gaps, candidates = search.tracking([a, b, c, d])
        last = [r for r in tracked if r['dynamic_pressure_pa'] == 10000.]
        self.assertTrue(all('SUBSPACE' in r['match_type'] for r in last))
        self.assertTrue(all(not r['match_unique'] for r in last))
        self.assertFalse(candidates)

    def test_matching_budget_does_not_exceed_32(self):
        rows = [root(5000.), root(10000.)]
        calls = []
        def tracking(data):
            q = max(r['dynamic_pressure_pa'] for r in data if r['dynamic_pressure_pa'] < 10000.)
            return data, [(q, 10000.)], []
        def solve(q, prefix):
            calls.append(q)
            return [root(q)]
        budget = dict(matching_extra_points=31)
        with patch.object(search, 'tracking', side_effect=tracking):
            search.search_mach(rows, solve, lambda r: {}, budget)
        self.assertEqual(len(calls), 1)
        self.assertEqual(budget['matching_extra_points'], 32)

    def test_four_anchors_use_common_native_q_without_unbudgeted_solves(self):
        points = scan_matrix()
        rows = [root(p['dynamic_pressure_pa'], -.02+p['mach']*.0001, mach=p['mach']) for p in points]
        envelopes = [search.envelope(m, [r for r in rows if r['mach'] == m], [], [],
            [p for p in points if p['mach'] == m]) for m in MACHS]
        anchors = search.select_anchors(envelopes, rows, [])
        self.assertEqual([a['dynamic_pressure_pa'] for a in anchors], [20000., 40000., 100000., 150000.])
        self.assertTrue(all(a['status'].startswith('SELECTED_') for a in anchors))


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.target = self.base/stage.TARGET_NAME
        self.target.mkdir()
        self.path = self.target/'case.json'
        self.raw = dict(analysis_solution='stage1_wide_mach_pathfinding', output_dir='.',
            nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes'],
            stage1_wide_mach_pathfinding=dict(structure_result_dir='../structure', flutter_result_dir='../flutter',
                ase_definition_dir='../ase', historical_ms_dir='../ms', gate1_approved=True))

    def tearDown(self):
        self.temp.cleanup()

    def config(self):
        return ProjectConfig.from_dict(self.raw, config_path=self.path)

    def test_approved_run_and_postprocessing_dispatch_before_common_generation(self):
        from main import run_case_from_config
        with patch.object(execution, 'run_incremental', return_value=dict(status='EXPECTED')) as work, \
             patch('main.read_surface_mesh', side_effect=AssertionError('No common generation')):
            self.assertEqual(run_case_from_config(self.config(), run_sol144=True)['status'], 'EXPECTED')
            self.assertTrue(work.call_args.kwargs['run_requested'])
        with patch.object(execution, 'run_incremental', return_value=dict(status='EXPECTED')) as work:
            stage.run_pathfinding(self.config(), postprocess_only=True)
            self.assertTrue(work.call_args.kwargs['postprocess_only'])

    def test_gate_type_unapproved_and_mutual_exclusion(self):
        self.raw['stage1_wide_mach_pathfinding']['gate1_approved'] = 'true'
        with self.assertRaisesRegex(ValueError, 'boolean'):
            self.config()
        self.raw['stage1_wide_mach_pathfinding']['gate1_approved'] = False
        with self.assertRaisesRegex(ValueError, '门禁1'):
            stage.run_pathfinding(self.config(), run_requested=True)
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            stage.run_pathfinding(self.config(), run_requested=True, postprocess_only=True)

    def test_missing_source_postprocess_is_zero_solver_and_no_model_generation(self):
        config = self.config()
        with patch.object(execution.native, 'source_inputs', side_effect=FileNotFoundError('missing OP2')), \
             patch.object(execution.native, 'prepare_shared', side_effect=AssertionError('No model generation')), \
             patch.object(execution.native, 'run_nastran', side_effect=AssertionError('No solver')) as solver:
            result = execution.run_incremental(config, stage.settings(config), postprocess_only=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertIn('missing OP2', result['error'])
        self.assertEqual(result['solver_calls'], 0)
        self.assertFalse((self.target/'structure.bdf').exists())
        solver.assert_not_called()

    def test_ma4_native_failure_stops_before_other_machs(self):
        config = self.config()
        source = dict(mass=dict(mass_kg=23489.480352), records=dict(modal_source_dir=str(self.base/'source')),
            aero=SimpleNamespace(aeros=SimpleNamespace(cref=8.)), modes={50: dict(frequency_hz=48.8)}, files=[])
        existing = dict(states=[{}]*22, roots=[], files=[], source_summary=dict(reduced_frequency_table=KS))
        calls = []
        class FailedJobs:
            def __init__(self, *a, **kw):
                pass
            def scan(self, mach, states):
                calls.append(mach)
                raise execution.NativeJobError('Ma4 native failure')
        with patch.object(execution.native, 'source_inputs', return_value=source), \
             patch.object(execution.native, '_op2', return_value=SimpleNamespace(eigenvectors={1: object()})), \
             patch.object(stage, 'audit_existing', return_value=existing), \
             patch.object(stage, 'read_controls', return_value=({}, [], [])), \
             patch.object(execution.native, 'prepare_shared'), patch.object(decks, 'downwash', return_value={}), \
             patch.object(execution, 'Jobs', FailedJobs):
            result = execution.run_incremental(config, stage.settings(config), run_requested=True)
        self.assertEqual(calls, [4.])
        self.assertEqual(result['numerical_status'], 'FAIL')
        self.assertEqual(result['ma4_pilot_status'], 'FAIL')
        self.assertIsNone(result['final_case'])
        self.assertEqual(result['source_preservation_status'], 'PASS')

    def test_native_replay_never_generates_inputs_or_calls_solver(self):
        d = self.target/'mach_4p00'/'pressure_scan'
        (self.target/'structure.bdf').write_text('GRID,1,,0.,0.,0.\n')
        (self.target/'aero_flutter.bdf').write_text('AERO,,1.,1.,.01801\n')
        state = pressure_state(4., 5000.)
        decks.write_deck(d, 4., [state], KS, export_gaf=False)
        files = list(d.glob('*.bdf'))+[self.target/'structure.bdf', self.target/'aero_flutter.bdf']
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}
        result = dict(jobs={}, solver_calls=0, matrix_index=[])
        with patch.object(stage, 'modal_projector', return_value=object()), \
             patch.object(execution.native, 'fresh_native', return_value=True), \
             patch.object(execution.native, 'completed'), \
             patch.object(decks, 'structural_basis', return_value=(np.eye(50), np.eye(50), 0.)), \
             patch.object(execution.native, 'native_results', side_effect=lambda *a: [root(5000.)]), \
             patch.object(execution.native, '_op2', return_value=object()), \
             patch.object(execution.native, 'physical_check', return_value=dict(projection_residual=0., physical_elastic_deformation_ratio=.1)), \
             patch.object(decks, 'write_deck', side_effect=AssertionError('No input generation')), \
             patch.object(execution.native, 'run_nastran', side_effect=AssertionError('No solver')) as solver:
            jobs = execution.Jobs(self.config(), stage.settings(self.config()), {}, object(), KS, result, postprocess_only=True)
            jobs.one(4., [state], export_gaf=False)
            jobs.one(4., [state], export_gaf=False)
        solver.assert_not_called()
        self.assertEqual(result['solver_calls'], 0)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files})

    def test_frequency_coverage_stops_after_two_extensions_and_never_reruns_in_postprocess(self):
        jobs = object.__new__(execution.Jobs)
        jobs.postprocess_only, jobs.ks, jobs.case_ks = False, KS, {}
        jobs.result = dict(frequency_extensions=0)
        jobs.one = Mock(side_effect=[execution.native.FrequencyCoverageError([1e-6]),
            execution.native.FrequencyCoverageError([1e-7]), execution.native.FrequencyCoverageError([1e-8])])
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            jobs.scan(4., [pressure_state(4., 5000.)])
        self.assertEqual(jobs.result['frequency_extensions'], 2)
        jobs.postprocess_only = True
        jobs.one = Mock(side_effect=execution.native.FrequencyCoverageError([1e-6]))
        with self.assertRaisesRegex(ValueError, 'postprocessing cannot rerun'):
            jobs.scan(4., [pressure_state(4., 5000.)])
        self.assertEqual(jobs.one.call_count, 1)

    def test_complete_mock_workflow_runs_thirty_tasks_and_publishes_four_anchors(self):
        config = self.config()
        sentinel = self.base/'source_structure.bdf'
        sentinel.write_bytes(b'Protected source')
        before = (sentinel.read_bytes(), sentinel.stat().st_mtime_ns)
        source = dict(mass=dict(mass_kg=23489.480352), records=dict(modal_source_dir=str(self.base/'source')),
            aero=SimpleNamespace(aeros=SimpleNamespace(cref=8.)), modes={50: dict(frequency_hz=48.8)}, files=[sentinel])
        existing = dict(states=[{}]*22, roots=[], files=[], source_summary=dict(reduced_frequency_table=KS))
        calls = []
        class MockJobs:
            def __init__(self, config, options, source, basis, ks, result, **kw):
                self.ks, self.result, self.case_ks, self.gafs = ks, result, {}, {}
                self.common = np.eye(50)
            def scan(self, mach, states):
                calls.append((mach, 'scan'))
                self.case_ks[mach] = self.ks
                self.gafs[mach] = np.zeros((len(self.ks), 50, 50), complex)
                name = decks.name_for_mach(mach)+'/pressure_scan'
                self.result['jobs'][name] = dict(status='PASS', task_kind='ROOT_SCAN', mach=mach)
                self.result['solver_calls'] += 1
                return [dict(root(p['dynamic_pressure_pa'], mach=mach, velocity=p['velocity_m_s']),
                    subcase=i) for i, p in enumerate(states, 1)]
            def one(self, mach, states, **kw):
                calls.append((mach, 'control'))
                name = decks.name_for_mach(mach)+'/control_matrix_export'
                self.result['jobs'][name] = dict(status='PASS', task_kind='CONTROL_MATRIX_EXPORT', mach=mach)
                self.result['solver_calls'] += 1
                return dict(column=np.zeros((len(self.ks), 50), complex), projection={}, index=[])
            def physical(self, row):
                return dict(projection_residual=0., physical_elastic_deformation_ratio=.1)
            def point(self, *args):
                raise AssertionError('No extra native points for resolved stable branches')
        with patch.object(execution.native, 'source_inputs', return_value=source), \
             patch.object(execution.native, '_op2', return_value=SimpleNamespace(eigenvectors={1: object()})), \
             patch.object(stage, 'audit_existing', return_value=existing), \
             patch.object(stage, 'read_controls', return_value=({}, [], [])), \
             patch.object(execution.native, 'prepare_shared'), patch.object(decks, 'downwash', return_value={}), \
             patch.object(execution, 'Jobs', MockJobs), \
             patch('Nastran.wide_mach_execution_results.plot'), patch('Nastran.wide_mach_execution_results.frequency_plot'):
            result = execution.run_incremental(config, stage.settings(config), run_requested=True)
        self.assertEqual(calls[:2], [(4., 'scan'), (4., 'control')])
        self.assertEqual(result['numerical_status'], 'PASS', result.get('error'))
        self.assertEqual(len(calls), 30)
        self.assertEqual(result['solver_calls'], 30)
        self.assertEqual(result['actual_root_records'], 128)
        self.assertEqual(result['numerical_status'], 'PASS')
        self.assertEqual(len(result['anchors']), 4)
        self.assertEqual(result['anchor_status'], 'PASS')
        self.assertEqual(result['final_case'], 'mach_4p00/pressure_scan')
        self.assertEqual(result['rfa_status'], 'NOT_RUN_CURRENT_SCOPE')
        self.assertEqual(before, (sentinel.read_bytes(), sentinel.stat().st_mtime_ns))


if __name__ == '__main__':
    unittest.main()
