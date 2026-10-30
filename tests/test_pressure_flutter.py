import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran import current_flutter as native
from Nastran import pressure_flutter as scan
from Nastran import pressure_flutter_analysis as analysis
from Nastran.wide_mach_atmosphere import pressure_state, Q_LEVELS_PA
from tests import test_current_flutter as existing_fixtures


def roots(q, *, crossing=None):
    point = pressure_state(4., q)
    rows = []
    for mode in range(1, 51):
        oscillatory = mode >= 5
        omega = 2*math.pi*(mode if mode >= 7 else .1)
        g = (q-crossing)/1e5 if mode == 7 and crossing else -.01
        c = np.eye(50, dtype=complex)[:, mode-1]
        rows.append(dict(point, subcase=1, branch=mode, representative=True,
            root_type='oscillatory' if oscillatory else 'real', coefficients=c,
            root_class='ELASTIC_COMPLEX' if mode >= 7 else 'RIGID_COMPLEX' if oscillatory else 'RIGID_REAL',
            P_EL=float(mode >= 7), P_RB=float(mode < 7), dominant_mode=mode, second_mode=mode,
            eigenvalue_real=g*omega/2 if oscillatory else -1e-8,
            eigenvalue_imag=omega if oscillatory else 0.,
            frequency_hz=omega/(2*math.pi) if oscillatory else 0.,
            nastran_damping_g=g if oscillatory else None, sigma_tolerance=1e-7, g_tolerance=1e-7,
            physical_check=dict(projection_residual=1e-8, physical_elastic_deformation_ratio=.1 if mode >= 7 else .001),
            source_case='mach_4p00/pilot_q_400kpa' if q == 400000. else 'mach_4p00/pressure_scan',
            result_origin='MOCK_NATIVE', native_op2='unused/main_sol145.op2', native_f06='unused/main_sol145.f06'))
    return rows


class FakeJobs:
    def __init__(self, config, options, source, basis, ks, result, *, postprocess_only=False):
        self.root, self.result, self.common, self.collected = options['target'], result, None, []
        self.calls = []

    def solve(self, points, name):
        self.calls.append((name, [p['dynamic_pressure_pa'] for p in points]))
        rows = [r for p in points for r in roots(p['dynamic_pressure_pa'])]
        for row in rows:
            row['source_case'] = 'mach_4p00/'+name
            row['native_op2'] = str(self.root/row['source_case']/'main_sol145.op2')
        self.collected += rows
        self.result['jobs']['mach_4p00/'+name] = dict(status='PASS', task_kind='ROOT_SCAN',
            physical_subcases=len(points), directory=str(self.root/'mach_4p00'/name))
        return rows

    def solve_many(self, pressures, name):
        return self.solve([pressure_state(4., q) for q in pressures], name)

    def physical(self, row):
        return row['physical_check']


class PressureAnalysisTests(unittest.TestCase):
    def test_exact_25_states_and_isothermal_velocity_does_not_merge(self):
        points = scan.flight_points()
        self.assertEqual(len(points), 25)
        self.assertAlmostEqual(points[0]['altitude_m'], 49094.11337, places=3)
        self.assertAlmostEqual(points[-1]['altitude_m'], 7987.82113, places=3)
        for p in points:
            self.assertEqual(p['mach'], 4.)
            self.assertAlmostEqual(p['velocity_m_s'], 4*p['speed_of_sound_m_s'])
            self.assertAlmostEqual(p['dynamic_pressure_pa'], .5*p['density_kg_m3']*p['velocity_m_s']**2)
        reused = set(Q_LEVELS_PA)
        self.assertEqual(sum(p['dynamic_pressure_pa'] in reused for p in points), 10)
        tracked, mapping, gaps, _ = analysis.tracked_rows(roots(80000.)+roots(100000.))
        self.assertEqual(len(tracked), 100)
        self.assertEqual(len(mapping), 44)
        self.assertFalse(gaps)

    def test_branch_swap_and_local_neutral_modes_do_not_dominate_activity(self):
        first, second = roots(5000.), roots(10000.)
        second[6]['branch'], second[7]['branch'] = 8, 7
        second[6]['nastran_damping_g'] = -.2
        second[6]['eigenvalue_real'] = -.1*second[6]['eigenvalue_imag']
        first[20]['nastran_damping_g'] = second[20]['nastran_damping_g'] = -1e-10
        first[20]['eigenvalue_real'] = second[20]['eigenvalue_real'] = -1e-10
        tracked, mapping, _, _ = analysis.tracked_rows(first+second)
        table, ranked = analysis.mode_table(tracked, mapping)
        self.assertEqual(len(table), 44)
        self.assertEqual(ranked[0]['source_mode_id'], 7)
        self.assertEqual(ranked[0]['damping_change'], .19)
        self.assertTrue(all(r['coverage_status'] == 'COMPLETE' for r in table))

    def test_real_transition_is_retained_in_elastic_source_table(self):
        first, second = roots(5000.), roots(10000.)
        second[6].update(root_type='real', frequency_hz=0., eigenvalue_imag=0.,
            nastran_damping_g=None, eigenvalue_real=.001)
        tracked, mapping, _, _ = analysis.tracked_rows(first+second)
        table, _ = analysis.mode_table(tracked, mapping)
        mode = next(t for t in table if t['source_mode_id'] == 7)
        self.assertEqual(mode['real_root_records'], 1)
        self.assertEqual(mode['coverage_status'], 'COMPLETE')

    def test_elastic_crossing_is_not_blocked_by_rigid_ambiguity(self):
        class Solver:
            def solve_many(self, pressures, name):
                return [r for q in pressures for r in roots(q, crossing=7500.)]
            def physical(self, row):
                return row['physical_check']
        initial = roots(5000., crossing=7500.)+roots(10000., crossing=7500.)
        for row in initial:
            if row['branch'] == 5:
                row['numerical_verification_identity'] = 'SUBSPACE_ONLY'
        result = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        rows, modes, ranked, approaches, boundaries, state = analysis.analyse(initial, Solver(), result)
        found = next(b for b in boundaries if b.get('source_mode_id') == 7)
        self.assertEqual(found['status'], 'BRACKETED')
        self.assertEqual(found['first_boundary_status'], 'RESOLVED')
        self.assertLessEqual(found['bracket_relative_width'], .01)
        self.assertEqual(state['elastic_flutter_status'], 'BRACKETED')

    def test_near_repeated_stable_subspace_and_no_crossing(self):
        first, second = roots(5000.), roots(10000.)
        for r in first[6:8]+second[6:8]:
            r['frequency_hz'] = 10.
            r['eigenvalue_imag'] = 20*math.pi
        second[6]['coefficients'] = (np.eye(50)[6]+np.eye(50)[7])/math.sqrt(2)
        second[7]['coefficients'] = (np.eye(50)[6]-np.eye(50)[7])/math.sqrt(2)
        tracked, mapping, gaps, candidates = analysis.tracked_rows(first+second)
        self.assertFalse(gaps or candidates)
        later = [r for r in tracked if r['dynamic_pressure_pa'] == 10000. and r['source_mode_id'] in (7, 8)]
        self.assertTrue(all(not r['match_unique'] for r in later))
        self.assertTrue(all('SUBSPACE' in r['match_type'] for r in later))

    def test_frequency_approach_requires_three_decreases_and_half_gap(self):
        rows = []
        for q, gap in zip((1000., 2000., 5000., 10000.), (.1, .075, .05, .025)):
            group = roots(q)
            group[6]['frequency_hz'] = 10.
            group[7]['frequency_hz'] = 10./(1-gap)
            rows += group
        tracked, mapping, _, _ = analysis.tracked_rows(rows)
        pair = next(a for a in analysis.frequency_approaches(tracked, mapping)
            if {a['source_mode_a'], a['source_mode_b']} == {7, 8})
        self.assertEqual(pair['approach_flag'], 'APPROACH_REQUIRES_INSPECTION')
        self.assertEqual(pair['inspection_q_pa'], 7500.)

    def test_weak_mixed_crossing_is_retained_and_classified(self):
        def mixed(q):
            values = roots(q, crossing=7500.)
            values[6].update(coefficients=math.sqrt(.2)*np.eye(50)[0]+math.sqrt(.8)*np.eye(50)[6],
                P_EL=.8, P_RB=.2, root_class='MIXED_RIGID_ELASTIC')
            return values
        class Solver:
            def solve_many(self, pressures, name):
                return [r for q in pressures for r in mixed(q)]
            def physical(self, row):
                return row['physical_check']
        result = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        _, _, _, _, boundaries, states = analysis.analyse(mixed(5000.)+mixed(10000.), Solver(), result)
        self.assertEqual(states['coupled_flutter_status'], 'BRACKETED')
        self.assertTrue(any(b.get('physical_classification') == 'RIGID_ELASTIC_COUPLED' for b in boundaries))

    def test_near_zero_raw_positive_is_not_a_resolved_bracket(self):
        values = roots(5000.)+roots(10000.)
        for r in values:
            if r['branch'] == 7:
                g = -1e-10 if r['dynamic_pressure_pa'] == 5000. else 1e-10
                r.update(nastran_damping_g=g, eigenvalue_real=g*r['eigenvalue_imag']/2)
        _, _, gaps, candidates = analysis.tracked_rows(values)
        self.assertTrue(gaps)
        self.assertEqual(candidates[0]['status'], 'UNRESOLVED_CROSSING')

    def test_matching_budget_is_shared_and_never_exceeds_32(self):
        values = roots(1000.)+roots(10000.)
        original = analysis.tracked_rows
        def ambiguous(rows):
            tracked, mapping, _, candidates = original(rows)
            levels = sorted({r['dynamic_pressure_pa'] for r in tracked})
            gaps = [dict(matched_branch_id=7, source_mode_id=7, q_lower_pa=a, q_upper_pa=b,
                reason='UNMATCHED') for a, b in zip(levels, levels[1:])]
            return tracked, mapping, gaps, candidates
        class Solver:
            def solve_many(self, pressures, name):
                return [r for q in pressures for r in roots(q)]
            def physical(self, row):
                return row['physical_check']
        result = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        with patch.object(analysis, 'tracked_rows', side_effect=ambiguous):
            _, _, _, _, _, state = analysis.analyse(values, Solver(), result)
        self.assertEqual(result['matching_extra_points'], 32)
        self.assertEqual(state['elastic_flutter_status'], 'UNRESOLVED')

    def test_mode_20_with_modes_17_and_18_is_retained_as_elastic_candidate(self):
        def mixed(q):
            values = roots(q)
            omega = 2*math.pi*36.73
            values[19].update(frequency_hz=36.73, eigenvalue_imag=omega,
                nastran_damping_g=(q-275000.)/1e7, eigenvalue_real=(q-275000.)/1e7*omega/2,
                coefficients=(math.sqrt(.8)*np.eye(50)[19]+math.sqrt(.125)*np.eye(50)[17]
                    +math.sqrt(.065)*np.eye(50)[16])/math.sqrt(.99))
            return values
        class Solver:
            def solve_many(self, pressures, name):
                return [r for q in pressures for r in mixed(q)]
            def physical(self, row):
                return row['physical_check']
        state = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        _, _, _, _, boundaries, result = analysis.analyse(mixed(150000.)+mixed(400000.), Solver(), state)
        found = next(b for b in boundaries if b.get('source_mode_id') == 20)
        self.assertEqual(found['status'], 'BRACKETED')
        self.assertEqual(found['physical_classification'], 'ELASTIC')
        self.assertLessEqual(found['bracket_relative_width'], .01)
        self.assertEqual(result['elastic_flutter_status'], 'BRACKETED')

    def test_high_pressure_candidate_is_batched_before_native_critical_estimate(self):
        class Solver:
            def __init__(self):
                self.calls = []
            def solve_many(self, pressures, name):
                self.calls.append((list(pressures), name))
                return [r for q in pressures for r in roots(q, crossing=162000.)]
            def physical(self, row):
                return row['physical_check']
        jobs = Solver()
        state = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        _, _, _, _, boundaries, status = analysis.analyse(
            roots(150000., crossing=162000.)+roots(175000., crossing=162000.), jobs, state)
        boundary = next(b for b in boundaries if b.get('source_mode_id') == 7)
        self.assertEqual([len(qs) for qs, name in jobs.calls], [16, 1])
        self.assertLessEqual(boundary['bracket_relative_width'], .01)
        self.assertEqual(boundary['refinement_method'], 'BATCH_NATIVE_GRID_THEN_CRITICAL_ESTIMATE')
        self.assertEqual(state['refinement_grid_points'], 16)
        self.assertEqual(status['elastic_flutter_status'], 'BRACKETED')
        self.assertEqual(state['matching_extra_points'], 0)

    def test_two_candidates_reuse_the_same_native_refinement_grid(self):
        def two_roots(q):
            values = roots(q, crossing=162000.)
            values[7].update(nastran_damping_g=(q-164000.)/1e5,
                eigenvalue_real=(q-164000.)/1e5*values[7]['eigenvalue_imag']/2)
            return values
        class Solver:
            def __init__(self):
                self.calls = []
            def solve_many(self, pressures, name):
                self.calls.append((list(pressures), name))
                return [r for q in pressures for r in two_roots(q)]
            def physical(self, row):
                return row['physical_check']
        jobs = Solver()
        state = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        _, _, _, _, boundaries, status = analysis.analyse(
            two_roots(150000.)+two_roots(175000.), jobs, state)
        self.assertEqual([len(qs) for qs, name in jobs.calls], [16, 2])
        selected = [b for b in boundaries if b.get('source_mode_id') in (7, 8)]
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(b['status'] == 'BRACKETED' and b['bracket_relative_width'] <= .01
            for b in selected))
        self.assertEqual(status['elastic_flutter_status'], 'BRACKETED')

    def test_separate_candidates_batch_grids_and_critical_subcases(self):
        def two_roots(q):
            values = roots(q, crossing=290000.)
            values[7].update(nastran_damping_g=(q-297000.)/1e5,
                eigenvalue_real=(q-297000.)/1e5*values[7]['eigenvalue_imag']/2)
            return values
        class Solver:
            def __init__(self):
                self.calls = []
            def solve_many(self, pressures, name):
                self.calls.append((list(pressures), name))
                result = []
                for sid, q in enumerate(pressures, 1):
                    values = two_roots(q)
                    for row in values:
                        row.update(subcase=sid, source_case='mach_4p00/'+name,
                            native_op2=name+'/main_sol145.op2')
                    result += values
                return result
            def physical(self, row):
                return row['physical_check']
        jobs = Solver()
        state = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        initial = [r for q in (287500., 293750., 296875., 300000.) for r in two_roots(q)]
        _, _, _, _, boundaries, status = analysis.analyse(initial, jobs, state)
        self.assertEqual([len(qs) for qs, name in jobs.calls], [3, 2])
        self.assertEqual(state['refinement_grid_points'], 3)
        self.assertEqual(state['critical_estimate_points'], 2)
        self.assertEqual({b['final_subcase'] for b in boundaries}, {1, 2})
        self.assertTrue(all(b['status'] == 'BRACKETED' and b['bracket_relative_width'] <= .01
            for b in boundaries))
        self.assertEqual(status['elastic_flutter_status'], 'BRACKETED')

    def test_multiple_crossings_keep_the_first_bracket_of_each_branch(self):
        def repeated(q):
            values = roots(q)
            g = (q-162000.)*(q-187000.)*(q-212000.)/1e15
            values[6].update(nastran_damping_g=g,
                eigenvalue_real=g*values[6]['eigenvalue_imag']/2)
            return values
        class Solver:
            def solve_many(self, pressures, name):
                return [r for q in pressures for r in repeated(q)]
            def physical(self, row):
                return row['physical_check']
        state = dict(matching_extra_points=0, frequency_approach_extra_points=0)
        initial = [r for q in (150000., 175000., 200000., 225000.) for r in repeated(q)]
        _, _, _, _, boundaries, _ = analysis.analyse(initial, Solver(), state)
        boundary = next(b for b in boundaries if b.get('source_mode_id') == 7)
        self.assertEqual(boundary['status'], 'BRACKETED')
        self.assertLess(boundary['q_upper_pa'], 175000.)
        self.assertLessEqual(boundary['bracket_relative_width'], .01)


class PressureEntryTests(unittest.TestCase):
    def setUp(self):
        self.fixture_test = existing_fixtures.CurrentFlutterTests()
        self.fixture_test.setUp()
        self.addCleanup(self.fixture_test.tearDown)
        self.source = self.fixture_test.fixture()
        self.source['mass']['mass_kg'] = 23489.480352
        self.base = self.fixture_test.base
        payload = dict(analysis_solution='sol145_current_flutter', unit_system='SI',
            output_dir=scan.TARGET, nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes'],
            sol145_current_flutter=dict(flight_path_mode='fixed_mach_qscan', source_result_dir='source',
                reuse_root_scan_dir='cancelled/mach_4p00/pressure_scan', reference_result_dir='old/mach_4'))
        self.config = ProjectConfig.from_dict(payload, config_path=self.base/'config.json')
        self.options = scan.settings(self.config)
        self.created = []

    def external(self, directory, points, source, jobs, name, **kwargs):
        return [r for p in points.values() for r in roots(p['dynamic_pressure_pa'])], dict(status='PASS',
            task_kind='ROOT_SCAN', physical_subcases=len(points), directory=str(directory), reused_native=True)

    def factory(self, *args, **kwargs):
        jobs = FakeJobs(*args, **kwargs)
        self.created.append(jobs)
        return jobs

    def run_fixture(self, *, via_main=False, **kwargs):
        ks = [float(f'{k:.7g}') for k in native.written_k_values([1e-7, *np.geomspace(1e-6, 9., 90)])]
        with patch.object(native, 'source_inputs', return_value=self.source), \
                patch.object(native, '_op2', return_value=SimpleNamespace(eigenvectors={1: None})), \
                patch.object(scan, 'read_k', return_value=ks), \
                patch.object(scan, 'read_external', side_effect=self.external), \
                patch.object(scan, 'PressureJobs', side_effect=self.factory), \
                patch.object(native, 'run_nastran') as solver:
            if via_main:
                from main import run_case_from_config
                result = run_case_from_config(self.config, run_sol144=kwargs.get('run_requested', False))
            else:
                result = scan.run_pressure_scan(self.config, **kwargs)
        solver.assert_not_called()
        return result

    def test_prepare_never_solves_and_has_two_root_inputs_without_control(self):
        result = self.run_fixture()
        self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(result['solver_calls'], 0)
        self.assertFalse(self.created[0].calls)
        target = self.options['target']
        for name, count in [('pilot_q_400kpa', 1), ('pressure_scan', 14)]:
            directory = target/'mach_4p00'/name
            model = native._read_model(directory/'flutter_parameters.bdf')
            self.assertEqual(len(model.flutters), count)
            self.assertTrue(all(len(f.factors) == 1 for f in model.flfacts.values()))
            deck = (directory/'main_sol145.bdf').read_text()
            self.assertNotIn('elevator_downwash', deck)
            self.assertNotIn('CONTROL EXPORT', deck)
        self.assertEqual(result['reused_pressure_points'], 10)

    def test_main_wrapper_preserves_independent_summary_and_task_guide(self):
        result = self.run_fixture(via_main=True)
        target = self.options['target']
        saved = json.loads((target/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['solver_calls'], 0)
        self.assertEqual(saved['reused_pressure_points'], 10)
        self.assertEqual(saved['jobs'], result['jobs'])
        self.assertIn('任务引用与复用关系', (target/'任务说明.txt').read_text(encoding='utf-8'))
        self.assertIn('50维公共MASS坐标', (target/'results_analysis/文件说明.txt').read_text(encoding='utf-8'))

    def test_critical_participation_uses_its_actual_subcase_and_full_mass_coordinates(self):
        import csv
        from Nastran.pressure_flutter_results import publish
        result = self.run_fixture()
        target = self.options['target']
        directory = target/'mach_4p00'/'critical_estimates_01'
        row = roots(290000., crossing=290000.)[6]
        row.update(matched_branch_id=7, source_mode_id=7, elastic_lineage=True,
            subcase=2, branch=18, native_op2=str(directory/'main_sol145.op2'),
            native_f06=str(directory/'main_sol145.f06'))
        boundary = dict(status='BRACKETED', matched_branch_id=7, final_subcase=2,
            native_op2=row['native_op2'], q_estimate_pa=290000., q_lower_pa=289000., q_upper_pa=291000.,
            bracket_relative_width=2000./290000., frequency_hz=row['frequency_hz'],
            density_kg_m3=row['density_kg_m3'], velocity_m_s=row['velocity_m_s'], altitude_m=row['altitude_m'],
            lower_g=-.01, upper_g=.01, lower_growth_s_inverse=-.1, upper_growth_s_inverse=.1,
            native_damping_g=0., native_growth_s_inverse=0., first_boundary_status='RESOLVED')
        result.update(status='COMPLETE', numerical_status='PASS', final_case='mach_4p00/critical_estimates_01',
            final_directory=str(directory), final_subcase=2, selected_branch_id=7)
        result['jobs']['mach_4p00/critical_estimates_01'] = dict(status='PASS', directory=str(directory),
            physical_subcases=2)
        publish(target, self.config, result, [row], [], [], [], [boundary], [])
        with (target/'results_analysis/critical_modal_participation.csv').open(encoding='utf-8-sig') as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 50)
        self.assertEqual({int(r['subcase']) for r in table}, {2})
        self.assertEqual(int(table[0]['sol103_mode_id']), 7)
        self.assertAlmostEqual(sum(float(r['mass_coordinate_fraction']) for r in table), 1.)
        self.assertEqual(result['gui']['native_point'], 18)
        report = (target/'results_analysis/flutter_report.md').read_text(encoding='utf-8')
        self.assertIn('临界估计工况', report)
        self.assertIn('两端原生g', report)
        self.assertIn('已读取q（Pa）：[290000.0]', (target/'任务说明.txt').read_text(encoding='utf-8'))

    def test_full_mock_scans_all_25_before_analysis_and_repeats_read_only(self):
        result = self.run_fixture(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(self.created[0].calls[0], ('pilot_q_400kpa', [400000.]))
        self.assertEqual(len(self.created[0].calls[1][1]), 14)
        self.assertEqual(result['pressure_state_count'], 25)
        self.assertEqual(result['elastic_lineage_count'], 44)
        self.assertEqual(result['elastic_flutter_status'], 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        target = self.options['target']
        inputs = list(target.rglob('*.bdf'))
        before = {p: p.stat().st_mtime_ns for p in inputs}
        with patch.object(scan.decks, 'write_deck', side_effect=AssertionError('postprocessing wrote inputs')):
            repeated = self.run_fixture(postprocess_only=True)
        self.assertEqual(repeated['status'], 'COMPLETE', repeated.get('error'))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in inputs})
        saved = json.loads((target/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['final_case'], 'mach_4p00/pilot_q_400kpa')
        self.assertTrue(all('matched_branch_id' in r for r in saved['top10_active_elastic_branches']))
        for name in ('top10_V_g.png', 'top10_q_g.png', 'top10_V_f.png', 'top10_q_f.png'):
            self.assertTrue((target/'results_analysis'/name).is_file())

    def test_pilot_failure_stops_batch_and_preserves_failure(self):
        def fail(jobs, points, name):
            raise RuntimeError('native pilot failed')
        with patch.object(FakeJobs, 'solve', fail):
            result = self.run_fixture(run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertIn('native pilot failed', result['error'])
        self.assertIsNone(result['final_case'])
        self.assertFalse(self.created[0].calls)

    def test_missing_postprocess_shared_input_fails_without_solver(self):
        result = self.run_fixture(postprocess_only=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['solver_calls'], 0)
        self.assertFalse(self.created[0].calls)

    def test_wrong_mass_stops_before_jobs(self):
        self.source['mass']['mass_kg'] = 33871.
        result = self.run_fixture(run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertIn('Wrong source mass', result['error'])
        self.assertFalse(self.created)

    def test_entry_and_postprocess_dispatch_do_not_enter_cancelled_stage(self):
        from main import run_case_from_config, run_case
        self.config.to_json(self.base/'config.json')
        with patch.object(scan, 'run_pressure_scan', return_value={'status': 'sentinel'}) as entry, \
                patch('Nastran.stage1_wide_mach_pathfinding.run_pathfinding', side_effect=AssertionError('cancelled stage entered')):
            self.assertEqual(run_case_from_config(self.config), {'status': 'sentinel'})
            entry.assert_called_once_with(self.config, run_requested=False)
            entry.reset_mock()
            self.assertEqual(run_case(self.base/'config.json', postprocess_only=True), {'status': 'sentinel'})
            self.assertEqual(entry.call_args.kwargs, dict(postprocess_only=True))
            with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
                run_case(self.base/'config.json', postprocess_only=True, run_sol144=True)

    def test_real_postprocess_job_missing_native_never_calls_solver(self):
        result = self.run_fixture()
        native_result = dict(jobs={}, solver_calls=0, frequency_extensions=0)
        with patch('Nastran.stage1_wide_mach_pathfinding.modal_projector', return_value=None), \
                patch.object(native, 'run_nastran') as solver:
            jobs = scan.PressureJobs(self.config, self.options, self.source, None,
                scan.read_k(self.options['target']/'mach_4p00/pilot_q_400kpa'), native_result, postprocess_only=True)
            with self.assertRaisesRegex(RuntimeError, 'Missing, stale or failed'):
                jobs.solve([scan.flight_points()[-1]], 'pilot_q_400kpa')
        solver.assert_not_called()

    def test_k_readback_accepts_machine_roundoff_but_rejects_a_changed_table(self):
        from Nastran import wide_mach_native as decks
        from Nastran.wide_mach_execution import validate_deck
        native.prepare_shared(dict(target=self.options['target'], density_kg_m3=.01801), self.source)
        directory = self.options['target']/'mach_4p00/pilot_q_400kpa'
        ks = [1e-7, 1.4330999999999999e-6, .001, 9.]
        points = decks.write_deck(directory, 4., [scan.flight_points()[-1]], ks, export_gaf=False)
        validate_deck(directory, points, ks, self.options['target'])
        with self.assertRaisesRegex(ValueError, 'frequency table differs'):
            validate_deck(directory, points, [1e-7, 1.4332e-6, .001, 9.], self.options['target'])

    def test_cancelled_parent_can_supply_passed_root_only(self):
        directory = self.options['reuse_root_scan_dir']
        shared = directory.parent.parent
        native.prepare_shared(dict(target=shared, density_kg_m3=.01801), self.source)
        ks = [float(f'{k:.7g}') for k in native.written_k_values([1e-7, *np.geomspace(1e-6, 9., 90)])]
        from Nastran import wide_mach_native as decks
        points = decks.write_deck(directory, 4., [pressure_state(4., q) for q in Q_LEVELS_PA], ks, export_gaf=False)
        (shared/'results_analysis').mkdir()
        manifest = shared/'results_analysis/analysis_summary.json'
        manifest.write_text(json.dumps(dict(status='CANCELLED', jobs={'mach_4p00/pressure_scan': {'status': 'PASS'}})))
        before = {p: p.read_bytes() for p in shared.rglob('*.bdf')}
        jobs = SimpleNamespace(common=None, projector=None)
        data = [r for q in Q_LEVELS_PA for r in roots(q)]
        with patch.object(native, 'completed'), patch.object(native, 'fresh_native', return_value=True), \
                patch.object(decks, 'structural_basis', return_value=(np.eye(50), np.eye(50), 0.)), \
                patch.object(native, 'native_results', return_value=data), patch.object(native, '_op2'), \
                patch.object(native, 'physical_check', return_value=dict(projection_residual=1e-8)), \
                patch.object(native, 'run_nastran') as solver:
            rows, check = scan.read_external(directory, points, self.source, jobs, 'reuse', planned_scan=True)
            self.assertEqual(check['status'], 'PASS')
            self.assertEqual(len(rows), 500)
            manifest.write_text(json.dumps(dict(status='CANCELLED', jobs={'mach_4p00/pressure_scan': {'status': 'FAIL'}})))
            with self.assertRaisesRegex(ValueError, 'not numerically accepted'):
                scan.read_external(directory, points, self.source, jobs, 'reuse', planned_scan=True)
        solver.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in shared.rglob('*.bdf')})

    def test_recovery_name_and_historical_pilot_remain_protected(self):
        self.config.sol145_current_flutter['pilot_case_name'] = 'pilot_q_400kpa_io_recovery'
        self.config.nastran_command_args += ['sdir='+str(self.base/'scratch')]
        target = self.options['target']
        old = target/'mach_4p00/pilot_q_400kpa'
        old.mkdir(parents=True)
        (old/'main_sol145.f06').write_text('END OF JOB\nUSER FATAL MESSAGE 1250 (BIOERS)\n')
        before = native.snapshot(list(old.iterdir()))
        result = self.run_fixture(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(result['final_case'], 'mach_4p00/pilot_q_400kpa_io_recovery')
        self.assertEqual(self.created[0].calls[0][0], 'pilot_q_400kpa_io_recovery')
        self.assertEqual(before, native.snapshot(list(old.iterdir())))
        self.assertEqual(result['previous_failed_case']['status'], 'HISTORICAL_FAILURE_NOT_RUN')
        with patch.object(scan.decks, 'write_deck', side_effect=AssertionError('postprocessing wrote inputs')):
            repeated = self.run_fixture(postprocess_only=True)
        self.assertEqual(repeated['status'], 'COMPLETE', repeated.get('error'))
        self.assertEqual(repeated['final_case'], result['final_case'])
        self.assertEqual(before, native.snapshot(list(old.iterdir())))
        self.assertIn('本次不运行', (target/'任务说明.txt').read_text(encoding='utf-8'))

    def test_failed_recovery_publishes_native_io_reason_without_accepting_roots(self):
        self.config.sol145_current_flutter['pilot_case_name'] = 'pilot_q_400kpa_io_recovery'
        self.config.nastran_command_args += ['sdir='+str(self.base/'scratch')]
        directory = self.options['target']/'mach_4p00/pilot_q_400kpa_io_recovery'
        directory.mkdir(parents=True)
        (directory/'main_sol145.f06').write_text('END OF JOB\nUSER FATAL MESSAGE 1250 (BIOERS)\n'
            ' STATUS = 5, FILX=1, LOGNAME = SCRATCH , NSBUF3=65536\n FILE = d:/scratch/test.SCRATCH\n')
        def fail(jobs, points, name):
            jobs.result['jobs']['mach_4p00/'+name]['status'] = 'FAIL'
            raise RuntimeError('native fatal was not ignored')
        with patch.object(FakeJobs, 'solve', fail):
            result = self.run_fixture(run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['pilot_status'], 'FAIL')
        self.assertEqual(result['native_io_failure']['status'], 5)
        self.assertEqual(len(result['accepted_pressure_points_pa']), 10)
        self.assertEqual(result['tracking_status'], 'NOT_RUN_BASE_SCAN_INCOMPLETE')
        self.assertIsNone(result['final_case'])
        self.assertIn('native fatal was not ignored', result['error'])
        self.assertIn('BIOERS', (self.options['target']/'任务说明.txt').read_text(encoding='utf-8'))

    def test_invalid_recovery_name_is_rejected_before_writing(self):
        for value in ('../pilot', 'a/b', 'a\\b', 'D:/pilot', 'NUL', '', 'x'*65):
            self.config.sol145_current_flutter['pilot_case_name'] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'safe single'):
                scan.settings(self.config)

    def test_postprocess_rejects_changed_shared_aero_without_solver(self):
        self.assertEqual(self.run_fixture()['status'], 'PREPARED_NOT_RUN')
        aero = self.options['target']/'aero_flutter.bdf'
        model = native._read_model(aero)
        model.caeros[next(iter(model.caeros))].p1[2] += 1.
        native.write_bulk_include(model, aero, size=16)
        result = self.run_fixture(postprocess_only=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertIn('Shared aerodynamic mapping changed', result['error'])
        self.assertFalse(self.created[-1].calls)

    def test_real_job_preflight_failure_never_calls_solver(self):
        self.config.sol145_current_flutter['pilot_case_name'] = 'pilot_q_400kpa_io_recovery'
        self.config.nastran_command_args += ['sdir='+str(self.base/'scratch')]
        options = scan.settings(self.config)
        result = dict(jobs={}, solver_calls=0, frequency_extensions=0)
        with patch('Nastran.stage1_wide_mach_pathfinding.modal_projector', return_value=None), \
                patch('Nastran.pressure_flutter_io.preflight', side_effect=ValueError('50 GiB required')), \
                patch.object(native, 'run_nastran') as solver:
            jobs = scan.PressureJobs(self.config, options, self.source, None, [1e-7, 1.], result)
            with self.assertRaisesRegex(ValueError, '50 GiB'):
                jobs._run_native(options['target']/'mach_4p00/pilot_q_400kpa_io_recovery')
        solver.assert_not_called()
        self.assertEqual(result['solver_calls'], 0)
        self.assertEqual(result['scratch_preflight']['status'], 'FAIL')

    def test_completed_extended_k_table_is_retained_on_prepare_and_repeat(self):
        from Nastran.wide_mach_execution import accepted_k_values
        from Nastran import wide_mach_native as decks
        native.prepare_shared(dict(target=self.options['target'], density_kg_m3=.01801), self.source)
        directory = self.options['target']/'mach_4p00/pilot_q_400kpa'
        extended = [1e-7, 1e-4, .1, 1., 2.]
        points = decks.write_deck(directory, 4., [scan.flight_points()[-1]], extended, export_gaf=False)
        before = {p: p.stat().st_mtime_ns for p in directory.glob('*.bdf')}
        with patch.object(native, 'completed'), patch.object(native, 'fresh_native', return_value=True):
            ks = accepted_k_values(directory, points, [1e-7, 1e-4, .1, 1.], self.options['target'])
            self.assertEqual(ks, extended)
            decks.write_deck(directory, 4., [scan.flight_points()[-1]], ks, export_gaf=False)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in directory.glob('*.bdf')})
        with patch.object(native, 'completed', side_effect=ValueError('FATAL')), \
                patch.object(native, 'fresh_native', return_value=True):
            self.assertEqual(accepted_k_values(directory, points, [1e-7, 1e-4, .1, 1.], self.options['target']), [1e-7, 1e-4, .1, 1.])


if __name__ == '__main__':
    unittest.main()
