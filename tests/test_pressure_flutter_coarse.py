import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran import current_flutter as native
from Nastran import pressure_flutter as scan
from Nastran import pressure_flutter_analysis as analysis
from tests.test_pressure_flutter import roots
from tests.test_current_flutter import CurrentFlutterTests


class CoarseJobs:
    def __init__(self, config, options, source, basis, ks, result, *, postprocess_only=False):
        self.root, self.options, self.result = options['target'], options, result
        self.collected, self.calls = [], []
        self.profile, self.fail_pilot = None, False

    def solve(self, points, name):
        self.calls.append((name, [p['dynamic_pressure_pa'] for p in points]))
        if self.fail_pilot and name == self.options['pilot_case_name']:
            self.result['jobs']['mach_3p00/'+name]['status'] = 'FAIL'
            raise RuntimeError('mock native failure')
        result = []
        for sid, point in enumerate(points, 1):
            values = roots(point['dynamic_pressure_pa'])
            for row in values:
                row.update(point, subcase=sid, source_case='mach_3p00/'+name)
                row['native_op2'] = str(self.root/row['source_case']/'main_sol145.op2')
                row['native_f06'] = str(self.root/row['source_case']/'main_sol145.f06')
                if self.profile:
                    self.profile(row)
            result += values
        self.collected += result
        self.result['jobs']['mach_3p00/'+name] = dict(status='PASS', task_kind='ROOT_SCAN',
            physical_subcases=len(points), directory=str(self.root/'mach_3p00'/name))
        return result

    def solve_many(self, pressures, name):
        return self.solve([scan.flight_state(self.options, q) for q in pressures], name)

    def physical(self, row):
        return row['physical_check']


def damping(row, value):
    row['nastran_damping_g'] = value
    row['eigenvalue_real'] = value*row['eigenvalue_imag']/2


class CoarsePressureTests(unittest.TestCase):
    def setUp(self):
        fixture = CurrentFlutterTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        self.base, self.source = fixture.base, fixture.fixture()
        self.source['mass']['mass_kg'] = 23489.480352
        self.payload = dict(analysis_solution='sol145_current_flutter', unit_system='SI',
            output_dir=scan.COARSE_TARGET, nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes',
                'sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+str(self.base/'scratch')],
            sol145_current_flutter=dict(flight_path_mode='fixed_mach_qscan', pressure_path_mode='fixed_velocity_density',
                scan_strategy='coarse', source_result_dir='source', k_reference_dir='old_ma4/pilot', mach=3.,
                atmosphere_model=None, fixed_velocity_m_s=905.4171))
        self.config = ProjectConfig.from_dict(self.payload, config_path=self.base/'config.json')
        self.options = scan.settings(self.config)
        self.created, self.profile, self.fail_pilot = [], None, False

    def factory(self, *args, **kwargs):
        job = CoarseJobs(*args, **kwargs)
        job.profile, job.fail_pilot = self.profile, self.fail_pilot
        self.created.append(job)
        return job

    def execute(self, *, plots=False, via_main=False, **kwargs):
        ks = native.written_k_values([1e-7, *np.geomspace(1e-6, 9., 90)])
        with patch.object(native, 'source_inputs', return_value=self.source), \
                patch.object(native, '_op2', return_value=SimpleNamespace(eigenvectors={1: None})), \
                patch.object(scan, 'read_k', return_value=ks), \
                patch.object(scan, 'read_external', side_effect=AssertionError('Ma4 roots reused')), \
                patch.object(scan, 'PressureJobs', side_effect=self.factory), \
                patch.object(native, 'run_nastran') as solver:
            from contextlib import ExitStack
            with ExitStack() as stack:
                if not plots:
                    stack.enter_context(patch('Nastran.pressure_flutter_results.plot_curves'))
                    stack.enter_context(patch('Nastran.pressure_flutter_results.plot_qg_overlays'))
                if via_main:
                    from main import run_case_from_config
                    result = run_case_from_config(self.config, run_sol144=kwargs.get('run_requested', False))
                else:
                    result = scan.run_pressure_scan(self.config, **kwargs)
        solver.assert_not_called()
        return result

    def test_fixed_speed_density_states_have_no_atmospheric_claim(self):
        points = scan.flight_points(self.options)
        self.assertEqual(len(points), 15)
        self.assertEqual(len({p['density_kg_m3'] for p in points}), 15)
        self.assertEqual({p['velocity_m_s'] for p in points}, {905.4171})
        for p in points:
            self.assertEqual(p['mach'], 3.)
            self.assertAlmostEqual(.5*p['density_kg_m3']*p['velocity_m_s']**2, p['dynamic_pressure_pa'])
            self.assertIsNone(p['altitude_m'])
            self.assertIsNone(p['temperature_k'])
            self.assertIsNone(p['pressure_pa'])

    def test_prepare_zero_solver_two_matched_decks_and_main_dispatch(self):
        result = self.execute(via_main=True)
        self.assertEqual(result['status'], 'PREPARED_NOT_RUN', result.get('error'))
        self.assertFalse(self.created[0].calls)
        for name, count in [('pilot_q_400kpa', 1), ('pressure_scan', 14)]:
            model = native._read_model(self.options['target']/'mach_3p00'/name/'flutter_parameters.bdf')
            self.assertEqual(len(model.flutters), count)
            self.assertTrue(all(np.array_equal(c.machs, [3.]) for c in model.mkaeros))
            self.assertTrue(all(len(c.factors) == 1 for c in model.flfacts.values()))
            self.assertTrue(all(model.flfacts[f.reduced_freq_velocity].factors[0] == -905.4171
                for f in model.flutters.values()))
        self.assertEqual(result['reused_pressure_points'], 0)

    def test_full_base_scan_no_crossing_does_not_add_or_refine(self):
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(self.created[0].calls[0], ('pilot_q_400kpa', [400000.]))
        self.assertEqual(len(self.created[0].calls[1][1]), 14)
        self.assertEqual(len(self.created[0].calls), 2)
        self.assertEqual(result['pressure_state_count'], 15)
        self.assertEqual(result['elastic_lineage_count'], 44)
        self.assertEqual(result['elastic_flutter_status'], 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        self.assertEqual(result['final_case'], 'mach_3p00/pilot_q_400kpa')

    def test_four_existing_growth_points_skip_extra_and_select_actual_upper(self):
        self.profile = lambda r: damping(r, (r['dynamic_pressure_pa']-290000.)/1e6) if r['branch'] == 7 else None
        with patch.object(analysis.continuation, 'refine', side_effect=AssertionError('dense refinement')):
            result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(result['coarse_extra_points'], 0)
        self.assertEqual(result['elastic_flutter_status'], 'COARSE_CROSSING_OBSERVED')
        boundary = next(b for b in result['candidate_boundaries'] if b['matched_branch_id'] == 7)
        self.assertEqual(boundary['display_q_pa'], 300000.)
        self.assertEqual(boundary['q_lower_pa'], 250000.)
        self.assertGreater(boundary['bracket_relative_width'], .01)
        self.assertEqual(result['final_case'], 'mach_3p00/pressure_scan')
        self.assertEqual(result['gui']['nastran_damping_g'], .01)
        self.assertEqual(result['critical_estimate_status'], 'NOT_RUN')

    def test_isolated_growth_uses_at_most_eight_real_samples(self):
        self.profile = lambda r: damping(r, .01 if abs(r['dynamic_pressure_pa']-250000.) < 500. else -.01) if r['branch'] == 7 else None
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertLessEqual(result['coarse_extra_points'], 8)
        self.assertLessEqual(result['pressure_state_count'], 23)
        self.assertEqual(result['positive_elastic_lineage_records'], 1)
        self.assertTrue(all(not name.startswith(('refinement', 'critical', 'frequency_approach'))
            for name, _ in self.created[0].calls))

    def test_rigid_growth_does_not_trigger_elastic_support(self):
        self.profile = lambda r: damping(r, .01) if r['branch'] == 5 else None
        result = self.execute(run_requested=True)
        self.assertEqual(result['coarse_extra_points'], 0)
        self.assertEqual(result['positive_elastic_lineage_records'], 0)
        self.assertGreater(result['positive_rigid_oscillatory_records'], 0)

    def test_neutral_positive_values_are_not_manufactured_growth(self):
        self.profile = lambda r: damping(r, (1e-10 if r['dynamic_pressure_pa'] > 200000. else -1e-10)) if r['branch'] == 7 else None
        result = self.execute(run_requested=True)
        self.assertEqual(result['positive_elastic_lineage_records'], 0)
        self.assertEqual(result['elastic_flutter_status'], 'UNRESOLVED')
        self.assertLessEqual(result['coarse_extra_points'], 8)

    def test_pilot_failure_blocks_batch_and_clears_adoption(self):
        self.fail_pilot = True
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(len(self.created[0].calls), 1)
        self.assertIsNone(result['final_case'])

    def test_scratch_preflight_failure_never_calls_native(self):
        job = scan.PressureJobs.__new__(scan.PressureJobs)
        job.options, job.result = self.options, {}
        with patch('Nastran.pressure_flutter_io.preflight', side_effect=OSError('scratch denied')), \
                patch.object(native, 'run_nastran') as solver:
            with self.assertRaisesRegex(OSError, 'scratch denied'):
                job._run_native(self.options['target']/'mach_3p00'/'pilot_q_400kpa')
        solver.assert_not_called()
        self.assertEqual(job.result['scratch_preflight']['status'], 'FAIL')

    def test_branch_exchange_and_mixed_response_preserve_coarse_identity(self):
        def mixed(row):
            mode = row['dominant_mode']
            if mode == 7:
                damping(row, (row['dynamic_pressure_pa']-290000.)/1e6)
                row.update(coefficients=np.sqrt(.2)*np.eye(50)[0]+np.sqrt(.8)*np.eye(50)[6],
                    P_EL=.8, P_RB=.2, root_class='MIXED_RIGID_ELASTIC')
            if row['dynamic_pressure_pa'] >= 200000.:
                row['branch'] = {7: 8, 8: 7}.get(mode, mode)
        self.profile = mixed
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(result['coupled_flutter_status'], 'COARSE_CROSSING_OBSERVED')
        self.assertEqual(result['selected_branch_id'], 7)
        self.assertEqual(result['gui']['native_point'], 8)

    def test_repeated_and_postprocess_preserve_inputs_and_have_no_external_reuse(self):
        self.execute(run_requested=True)
        inputs = list(self.options['target'].rglob('*.bdf'))
        before = {p: p.stat().st_mtime_ns for p in inputs}
        with patch.object(native, 'prepare_shared', side_effect=AssertionError('postprocess wrote input')):
            result = self.execute(postprocess_only=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        self.assertEqual(result['solver_calls'], 0)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in inputs})
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE')
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in inputs})

    def test_plot_headers_and_outputs_use_ma3_without_velocity_curves(self):
        result = self.execute(run_requested=True, plots=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        output = self.options['target']/'results_analysis'
        for name in ('top10_q_g.png', 'top10_q_f.png', 'top10_q_g_overlay.png', 'all44_q_g_overlay.svg'):
            self.assertTrue((output/name).is_file())
        self.assertFalse((output/'top10_V_g.png').exists())
        self.assertFalse((output/'top10_V_f.png').exists())
        text = (output/'all44_q_g_overlay.svg').read_text(encoding='utf-8')
        self.assertIn('Mach 3 / fixed V / variable density', text)
        self.assertIn('Crosses: unresolved identity', text)
        self.assertNotIn('US1976', text)
        report = (output/'flutter_report.md').read_text(encoding='utf-8')
        self.assertIn('905.4171', report)
        self.assertNotIn('](top10_V_g.png)', report)
        self.assertNotIn('Ma=4，US1976', report)
        self.assertIn('叉号标记个体身份未确认', report)

    def test_config_rejects_wrong_mach_velocity_and_output(self):
        for key, value in [('mach', 4.), ('fixed_velocity_m_s', 1207.2228), ('atmosphere_model', 'US1976')]:
            payload = json.loads(json.dumps(self.payload))
            payload['sol145_current_flutter'][key] = value
            with self.assertRaises(ValueError):
                scan.settings(ProjectConfig.from_dict(payload, config_path=self.base/'bad.json'))
        self.config.output_dir = scan.TARGET
        with self.assertRaises(ValueError):
            scan.settings(self.config)

    def test_readback_rejects_ma4_aerodynamics_in_a_ma3_deck(self):
        self.execute()
        directory = self.options['target']/'mach_3p00'/'pilot_q_400kpa'
        model = native._read_model(directory/'flutter_parameters.bdf')
        ks = sorted({float(k) for c in model.mkaeros for k in c.reduced_freqs})
        point = dict(scan.flight_points(self.options)[-1], subcase=1)
        scan.validate_deck(directory, {1: point}, ks, self.options['target'])
        model.mkaeros[0].machs[:] = 4.
        model.write_bdf(str(directory/'flutter_parameters.bdf'), size=16, enddata=False)
        with self.assertRaisesRegex(ValueError, 'MKAERO Mach'):
            scan.validate_deck(directory, {1: point}, ks, self.options['target'])

    def test_interrupted_ma3_pilot_is_preserved_and_never_reused(self):
        interrupted = self.options['target']/'mach_3p00'/'pilot_q_400kpa_interrupted'
        interrupted.mkdir(parents=True)
        record = interrupted/'main_sol145.f06'
        record.write_text('Interrupted before any roots', encoding='ascii')
        before = record.stat().st_mtime_ns
        result = self.execute(run_requested=True)
        self.assertEqual(result['status'], 'COMPLETE', result.get('error'))
        old = result['previous_failed_cases'][0]
        self.assertEqual(old['case'], 'mach_3p00/pilot_q_400kpa_interrupted')
        self.assertEqual(old['status'], 'HISTORICAL_INTERRUPTED_NOT_RUN')
        self.assertEqual(record.stat().st_mtime_ns, before)
        self.assertEqual(record.read_text(encoding='ascii'), 'Interrupted before any roots')


if __name__ == '__main__':
    unittest.main()
