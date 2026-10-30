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
from Nastran import current_flutter as flutter
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include


def root(velocity, *, crossing=700., mode=7, native_branch=1, mixed=False):
    g = (velocity-crossing)/1000
    coefficients = np.eye(50, dtype=complex)[mode-1]
    if mixed:
        coefficients[0] = coefficients[mode-1] = math.sqrt(.5)
    row = dict(velocity_m_s=float(velocity), dynamic_pressure_pa=.5*.01801*velocity**2,
        mach=4., density_kg_m3=.01801, branch=native_branch, subcase=1,
        root_type='oscillatory', frequency_hz=100/(2*math.pi), nastran_damping_g=g,
        eigenvalue_real=50*g, eigenvalue_imag=100., coefficients=coefficients,
        P_EL=.5 if mixed else 1., P_RB=.5 if mixed else 0., representative=True,
        raw_sigma=f'{50*g:.7E}', raw_omega='1.0000000E+02', raw_g=f'{g:.7E}',
        dominant_mode=mode, second_mode=1, native_f06='dummy.f06', native_op2='dummy.op2',
        root_class='MIXED_RIGID_ELASTIC' if mixed else 'ELASTIC_COMPLEX')
    return flutter.root_tolerance(row)


class FakeJobs:
    def __init__(self, crossing=700., mixed=False):
        self.crossing, self.mixed = crossing, mixed
        self.calls = []
        self.result = dict(jobs={})

    def solve(self, name, speeds, physical=False):
        self.calls.append((name, list(speeds), physical))
        self.result['jobs'][name] = dict(status='PASS',
            directory=str(getattr(self, 'folder', Path('mock_native'))/name))
        rows = [r for v in speeds for r in (root(v, crossing=self.crossing, mixed=self.mixed),
            root(v, crossing=20000., mode=8, native_branch=2))]
        if physical:
            for r in rows:
                r['physical_elastic_deformation_ratio'] = math.sqrt(r['P_EL'])
        return rows


class CurrentFlutterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.config = ProjectConfig.from_dict(dict(analysis_solution='sol145_current_flutter',
            output_dir='flutter', unit_system='SI', sol145_current_flutter=dict(source_result_dir='source')),
            config_path=self.base/'config.json')
        self.options = flutter.settings(self.config)

    def tearDown(self):
        self.temporary.cleanup()

    def fixture(self):
        directory = self.base/'source'
        directory.mkdir()
        model = new_bulk_model()
        for nid, xyz in enumerate(([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]), 1):
            model.add_grid(nid, xyz)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_pshell(1, mid1=1, t=.005, mid2=1)
        model.add_ctria3(1, 1, [1, 2, 3])
        write_bulk_include(model, directory/'structure.bdf', size=16)
        aero = new_bulk_model()
        aero.add_aeros(1., 1., 1.)
        aero.add_paero1(1)
        aero.add_caero1(100, 1, 1, [0., 0., 0.], 1., [0., 1., 0.], 1., nspan=96, nchord=76)
        aero.add_set1(1001, [1, 2, 3])
        aero.add_spline1(200, 100, 100, 7395, 1001)
        source = dict(model=model, aero=aero, mass=dict(mass_kg=1., cg_m=[0., 0., 0.]),
            records=dict(source_structure=str(directory/'structure.bdf'), source_summary=str(directory/'summary.json'),
                source_final_directory=str(directory/'mesh_7296'), aero_geometry=str(directory/'caero.bdf'),
                modal_source_dir=str(directory/'sol103'), source_status='OUTSIDE_ELEVATOR_LIMIT'),
            modes={i: dict(mode=i, frequency_hz=.00001 if i <= 6 else float(i),
                eigenvalue=.000001 if i <= 6 else (2*math.pi*i)**2, generalized_mass=1.,
                extraction_order=i, generalized_stiffness=1.)
                   for i in range(1, 51)}, files=[directory/'structure.bdf'])
        return source

    def test_source_output_overlap_is_rejected_before_pending_write(self):
        self.config.output_dir = 'source/child'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            flutter.run_current_flutter(self.config)
        self.assertFalse((self.base/'source').exists())

    def test_modal_source_overlap_is_protected(self):
        source = self.base/'source/results_analysis'
        source.mkdir(parents=True)
        (source/'analysis_summary.json').write_text(json.dumps(dict(modal=dict(directory=str(self.base/'original/sol103')))))
        self.config.output_dir = 'original/sol103'
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            flutter.settings(self.config)
        self.assertFalse((self.base/'original').exists())

    def test_deck_is_ma4_free_flight_and_includes_resolve(self):
        source = self.fixture()
        flutter.prepare_shared(self.options, source)
        ks = flutter.frequency_grid(self.options, source)
        points = flutter.write_deck(self.options['target']/'pilot', self.options, [1200.], ks, physical=True)
        deck = (self.options['target']/'pilot/main_sol145.bdf').read_text()
        parameters = (self.options['target']/'pilot/flutter_parameters.bdf').read_text()
        self.assertNotIn('SPC =', deck)
        self.assertNotIn('MPC =', deck)
        self.assertNotIn('SUPORT', deck)
        self.assertNotIn('LFREQ', parameters)
        self.assertNotIn('NSM =', deck)
        self.assertIn('SOL 145', deck)
        self.assertIn('TCUB', parameters)
        self.assertIn("INCLUDE '../structure.bdf'", deck)
        self.assertIn("OUTPUT4='native_basis.op4'", deck)
        self.assertEqual(points[1]['mach'], 4.)
        self.assertEqual(points[1]['density_kg_m3'], .01801)
        self.assertGreater(ks[0], 0.)
        with self.assertRaisesRegex(ValueError, 'strictly positive'):
            flutter.write_deck(self.options['target']/'invalid', self.options, [1200.], [0., .1, .2, .3])
        dynamic = flutter._read_model(self.options['target']/'aero_flutter.bdf')
        self.assertEqual(dynamic.aero.rho_ref, .01801)
        self.assertIsNone(dynamic.aeros)
        self.assertFalse(dynamic.aesurf)
        self.assertEqual((self.options['target']/'structure.bdf').read_bytes(), source['files'][0].read_bytes())

    def test_no_run_prepares_only_and_preserves_historical_native(self):
        source = self.fixture()
        target = self.options['target']
        (target/'historical').mkdir(parents=True)
        old = target/'historical/old.op2'
        old.write_bytes(b'historical')
        original = source['files'][0].read_bytes()
        with patch.object(flutter, 'source_inputs', return_value=source), patch.object(flutter, 'run_nastran') as solver:
            first = flutter.run_current_flutter(self.config)
            second = flutter.run_current_flutter(self.config)
        solver.assert_not_called()
        self.assertEqual(first['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(second['numerical_status'], 'NOT_RUN')
        self.assertEqual(second['modal_convergence_status'], 'NOT_RUN')
        self.assertEqual(old.read_bytes(), b'historical')
        self.assertEqual(source['files'][0].read_bytes(), original)
        self.assertTrue((target/'任务说明.txt').is_file())
        self.assertIn('只读SOL103来源', (target/'results_analysis/flutter_report.md').read_text(encoding='utf-8'))
        self.assertTrue((target/'results_analysis/文件说明.txt').is_file())

    def test_failure_clears_previous_critical_publication_without_solver(self):
        rootdir = self.options['target']/'results_analysis'
        rootdir.mkdir(parents=True)
        (rootdir/'flutter_critical.csv').write_text('old,invalid\n')
        (rootdir/'critical_modal_participation.png').write_bytes(b'old')
        with patch.object(flutter, 'source_inputs', side_effect=ValueError('native numerical FAIL')), \
                patch.object(flutter, 'run_nastran') as solver:
            result = flutter.run_current_flutter(self.config, run_requested=True)
        solver.assert_not_called()
        saved = json.loads((rootdir/'analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(saved['numerical_status'], 'FAIL')
        self.assertIn('native numerical FAIL', saved['error'])
        self.assertIsNone(saved['critical'])
        self.assertNotIn('old,invalid', (rootdir/'flutter_critical.csv').read_text(encoding='utf-8-sig'))
        self.assertFalse((rootdir/'critical_modal_participation.png').exists())

    def test_fixed_mach_density_during_extensions(self):
        jobs = FakeJobs(crossing=10000.)
        options = dict(self.options, initial_end=1500., extension_ends=[2500., 3500.])
        rows, critical, status = flutter.search_speeds(jobs, options)
        self.assertIsNone(critical)
        self.assertEqual(status, 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        self.assertEqual(max(r['velocity_m_s'] for r in rows), 3500.)
        self.assertEqual([c[0] for c in jobs.calls], ['pilot', 'speed_scan', 'extension_2500', 'extension_3500'])
        self.assertTrue(all(flutter.flight_point(options, v)['mach'] == 4. for _, vv, _ in jobs.calls for v in vv))

    def test_mixed_flutter_is_bracketed_and_extensions_stop(self):
        jobs = FakeJobs(mixed=True)
        rows, critical, status = flutter.search_speeds(jobs, self.options)
        self.assertEqual(status, 'BRACKETED_CURRENT_44_ELASTIC_MODES')
        self.assertAlmostEqual(critical['velocity_m_s'], 700.)
        self.assertLessEqual(critical['bracket_relative_width'], .005)
        self.assertEqual(critical['root_class'], 'MIXED_RIGID_ELASTIC')
        self.assertFalse(any(name.startswith('extension') for name, _, _ in jobs.calls))
        self.assertTrue(jobs.calls[-1][2])

    def test_branch_ids_may_swap(self):
        rows = [root(300., mode=7, native_branch=1), root(300., mode=8, native_branch=2),
                root(900., mode=8, native_branch=1), root(900., mode=7, native_branch=2)]
        tracked, ambiguous, candidates = flutter.track_current(rows)
        self.assertFalse(ambiguous)
        self.assertTrue(candidates)
        self.assertTrue(all(c['lower']['dominant_mode'] == c['upper']['dominant_mode'] for c in candidates))

    def test_rigid_root_is_not_elastic_flutter(self):
        low, high = root(300.), root(900.)
        for row in (low, high):
            row.update(P_EL=0., P_RB=1., coefficients=np.eye(50, dtype=complex)[0])
        self.assertFalse(flutter.track_current([low, high])[2])

    def test_small_elastic_participation_is_not_excluded_by_one_percent(self):
        low, high = root(300.), root(900.)
        for row in (low, high):
            row.update(P_EL=.005, P_RB=.995,
                coefficients=math.sqrt(.995)*np.eye(50, dtype=complex)[0]+
                             math.sqrt(.005)*np.eye(50, dtype=complex)[6])
        self.assertTrue(flutter.track_current([low, high])[2])

    def test_stale_native_basis_is_not_reused(self):
        import os
        directory = self.base/'native'
        directory.mkdir()
        inputs = [directory/'input.bdf']
        inputs[0].write_text('input')
        outputs = [directory/('main_sol145'+s) for s in ('.f06', '.f04', '.log', '.op2')]
        outputs.append(directory/'native_basis.op4')
        for p in outputs:
            p.write_bytes(b'native')
        self.assertTrue(flutter.fresh_native(directory, inputs))
        os.utime(outputs[-1], (1, 1))
        self.assertFalse(flutter.fresh_native(directory, inputs))

    def test_search_lower_bound_instability_has_no_invented_speed(self):
        jobs = FakeJobs(crossing=100.)
        _, critical, status = flutter.search_speeds(jobs, self.options)
        self.assertIsNone(critical)
        self.assertEqual(status, 'UNSTABLE_AT_SEARCH_LOWER_BOUND')

    def test_near_zero_sign_is_unresolved(self):
        item = root(700.000000001)
        self.assertEqual(flutter.resolved_sign(item), 0)

    def test_native_completion_requires_zona_and_normal_exit(self):
        directory = self.base/'native'
        directory.mkdir()
        for suffix in ('.f06', '.f04', '.op2'):
            (directory/('main_sol145'+suffix)).write_text('END OF JOB')
        log = directory/'main_sol145.log'
        log.write_text('Analysis complete 0')
        with self.assertRaisesRegex(ValueError, 'ZONA51'):
            flutter.completed(directory, 'main_sol145', zona=True)
        log.write_text('Acquired 1 license for Nastran Aero - ZONA51\nAnalysis complete 0')
        flutter.completed(directory, 'main_sol145', zona=True)
        log.write_text('Acquired 1 license for Nastran Aero - ZONA51\nAnalysis complete 1')
        with self.assertRaisesRegex(ValueError, 'completion'):
            flutter.completed(directory, 'main_sol145', zona=True)

    def test_source_gate_accepts_limit_warning_but_rejects_numerical_failure(self):
        fixture = self.fixture()
        directory = self.base/'source'
        final = directory/'mesh_7296'
        original = self.base/'upstream'
        modal = original/'sol103'
        final.mkdir()
        modal.mkdir(parents=True)
        original_structure = original/'structure.bdf'
        original_structure.write_bytes(fixture['files'][0].read_bytes())
        (directory/'constraints.bdf').write_text('$ trim reference only')
        write_bulk_include(fixture['aero'], final/'caero.bdf', size=16)
        for d, stem in ((final, 'main_sol144'), (modal, 'main_sol103')):
            for suffix in ('.bdf', '.f06', '.f04', '.log', '.op2'):
                (d/(stem+suffix)).write_bytes(b'native')
        p = directory/'results_analysis/analysis_summary.json'
        p.parent.mkdir()
        mass = dict(mass_kg=1., cg_m=[0., 0., 0.], inertia_cg_kg_m2=np.eye(3).tolist())
        summary = dict(numerical_status='PASS', status='OUTSIDE_ELEVATOR_LIMIT', adoption_status='ADOPTED',
            final_case='mesh_7296', final_directory=str(final), cases=dict(mesh_7296=dict(status='PASS')),
            mass_properties=mass, modal=dict(status='PASS', directory=str(modal), structure_path=str(original_structure)))
        p.write_text(json.dumps(summary))
        with patch.object(flutter, 'completed'), patch.object(flutter, '_model_mass', return_value=mass), \
                patch.object(flutter, 'native_mass_properties_f06', return_value=mass), \
                patch.object(flutter, 'read_modal_eigenvalues_f06', return_value=fixture['modes']), \
                patch.object(flutter, '_op2', return_value=SimpleNamespace(eigenvectors={1: object()})), \
                patch.object(flutter, 'rigid_basis_audit', return_value=([dict(status='PASS')], [], [])):
            result = flutter.source_inputs(self.config, self.options)
        self.assertEqual(result['records']['modal_source_dir'], str(modal))
        self.assertEqual(result['records']['source_status'], 'OUTSIDE_ELEVATOR_LIMIT')
        summary['numerical_status'] = 'FAIL'
        p.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'numerical'):
            flutter.source_inputs(self.config, self.options)

    def native_fixture(self, source, *, real_pair=False, scalar_only=False, include_scalar=False):
        directory = self.base/'native'
        directory.mkdir()
        lines = ['SUBCASE 1', 'R E A L   E I G E N V A L U E S']
        for i, row in source['modes'].items():
            lines.append(f'{i} {i} {row["eigenvalue"]:.7E} {2*math.pi*row["frequency_hz"]:.7E} '
                         f'{row["frequency_hz"]:.7E} 1.0 {row["eigenvalue"]:.7E}')
        values = []
        for i, row in source['modes'].items():
            omega = 2*math.pi*row['frequency_hz']
            sigma, g = -.005*omega, -.01
            if real_pair and i == 1:
                sigma, omega, g = .1, 0., 0.
            values.append((i, sigma, omega, g))
        if scalar_only or include_scalar:
            lines += ['LESS CRITICAL REAL ROOTS FOR LOOP 1 MACH VELOCITY DENSITY',
                '4.0 1200.0 1.0', 'KFREQ DAMPING COMPLEX EIGENVALUE', '', '0.0 -0.001 -0.1 0.0', '']
        for i, sigma, omega, g in values+([(1, -.1, 0., 0.)] if real_pair and not scalar_only else []):
            lines += ['EIGENVECTOR FROM THE PK METHOD',
                      f'EIGENVALUE = {sigma:.7E} {omega:.7E} VELOCITY = -1200.0', 'EIGENVECTOR']
            lines += [f'    {float(j == i):.7E} 0.0' for j in range(1, 51)]
        lines += ['FLUTTER SUMMARY']
        for i, sigma, omega, g in values:
            k = omega/2400.
            lines += [f'POINT = {i} MACH NUMBER = 4.0 DENSITY RATIO = 1.0 METHOD = PK',
                'KFREQ 1./KFREQ VELOCITY DAMPING FREQUENCY COMPLEX EIGENVALUE',
                f'{k:.7E} {1/k if k else 1e30:.7E} 1200.0 {g:.7E} {omega/(2*math.pi):.7E} {sigma:.7E} {omega:.7E}', '']
        (directory/'main_sol145.f06').write_text('\n'.join(lines))
        return directory

    def test_native_50_root_reader_and_extra_real_inventory(self):
        source = self.fixture()
        directory = self.native_fixture(source, real_pair=True)
        points = {1: flutter.flight_point(self.options, 1200.)}
        rows = flutter.native_results(directory, self.options, source, points, [0., 10.])
        self.assertEqual(len(rows), 51)
        self.assertEqual(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in rows), 100)
        self.assertEqual(sum(not r['representative'] for r in rows), 1)
        self.assertEqual(rows[0]['root_type'], 'real')
        self.assertEqual(rows[0]['P_EL'], 0.)
        self.assertEqual(rows[7]['P_EL'], 1.)

    def test_native_missing_root_is_rejected(self):
        source = self.fixture()
        directory = self.native_fixture(source)
        path = directory/'main_sol145.f06'
        text = path.read_text()
        path.write_text(text[:text.index('POINT = 50 MACH')])
        with self.assertRaisesRegex(ValueError, 'Incomplete 50-root'):
            flutter.native_results(directory, self.options, source,
                {1: flutter.flight_point(self.options, 1200.)}, [0., 10.])

    def test_less_critical_real_scalar_is_preserved_without_invented_vector(self):
        source = self.fixture()
        directory = self.native_fixture(source, real_pair=True, scalar_only=True)
        rows = flutter.native_results(directory, self.options, source,
            {1: flutter.flight_point(self.options, 1200.)}, [0., 10.])
        self.assertEqual(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in rows), 100)
        self.assertEqual(rows[-1]['root_class'], 'UNCLASSIFIED_REAL')
        self.assertIsNone(rows[-1]['P_EL'])
        self.assertIsNone(rows[-1]['coefficients'])
        self.assertAlmostEqual(rows[-1]['eigenvalue_real'], -.1)

    def test_less_critical_real_scalar_and_vector_are_not_double_counted(self):
        source = self.fixture()
        directory = self.native_fixture(source, real_pair=True, include_scalar=True)
        rows = flutter.native_results(directory, self.options, source,
            {1: flutter.flight_point(self.options, 1200.)}, [0., 10.])
        self.assertEqual(len(rows), 51)
        self.assertEqual(sum(2 if r['root_type'] == 'oscillatory' else 1 for r in rows), 100)

    def test_native_50_coordinate_binary_basis_and_sign_alignment(self):
        path = self.base/'native_basis.op4'
        with path.open('wb') as stream:
            def record(payload):
                marker = struct.pack('<i', len(payload))
                stream.write(marker+payload+marker)
            for name, matrix in (('MHH', np.eye(50)), ('KHH', 2*np.eye(50)), ('PHDH', np.eye(50))):
                record(struct.pack('<4q16s', 50, 50, 2, 1, name.ljust(16).encode('ascii')))
                for col in range(50):
                    record(struct.pack('<3q', col+1, 1, 50)+matrix[:, col].astype('<f8').tobytes())
                record(struct.pack('<3q', 51, 1, 1)+struct.pack('<d', 1.))
        basis, mass, stiffness = flutter.read_native_basis(path, 50)
        self.assertEqual(basis.shape, (50, 50))
        self.assertTrue(np.allclose(mass, np.eye(50)))
        current = basis.copy()
        current[:, 8] *= -1
        transform, residual = flutter.align_basis(basis, current, 50)
        self.assertLess(residual, 1e-12)
        self.assertAlmostEqual(transform[8, 8], -1.)

    def test_independent_main_dispatch_skips_mesh_and_other_solvers(self):
        from main import run_case_from_config
        expected = dict(label=flutter.LABEL, status='PREPARED_NOT_RUN')
        with patch('Nastran.current_flutter.run_current_flutter', return_value=expected) as entry, \
                patch('main._load_input_datasets', side_effect=AssertionError('mesh generation forbidden')):
            result = run_case_from_config(self.config, run_sol144=False)
        self.assertEqual(result, expected)
        entry.assert_called_once_with(self.config, run_requested=False)

    def test_complete_mock_run_publishes_one_consistent_final_case(self):
        source = self.fixture()
        def factory(config, options, source, result, ks):
            jobs = FakeJobs()
            jobs.folder = options['target']
            jobs.result, jobs.rows = result, []
            return jobs
        with patch.object(flutter, 'source_inputs', return_value=source), \
                patch.object(flutter, 'NativeSearch', side_effect=factory), patch.object(flutter, 'run_nastran') as solver:
            result = flutter.run_current_flutter(self.config, run_requested=True)
        solver.assert_not_called()
        saved = json.loads((self.options['target']/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(saved['flutter_status'], 'BRACKETED_CURRENT_44_ELASTIC_MODES')
        self.assertEqual(saved['final_case'], saved['critical']['final_case'])
        self.assertEqual(Path(saved['final_directory']).name, saved['final_case'])
        self.assertEqual(saved['mesh_status'], 'NOT_RUN')
        self.assertEqual(saved['tolerance_status'], 'NOT_RUN')
        notes = (self.options['target']/'任务说明.txt').read_text(encoding='utf-8')
        self.assertIn(saved['final_case'], notes)
        self.assertIn('任务引用与复用关系', notes)
        self.assertTrue((self.options['target']/'results_analysis/critical_modal_participation.png').is_file())

    def test_native_runtime_failure_never_reaches_speed_scan(self):
        source = self.fixture()
        with patch.object(flutter, 'source_inputs', return_value=source), \
                patch.object(flutter.NativeSearch, 'solve', side_effect=ValueError('native incomplete')) as solve:
            result = flutter.run_current_flutter(self.config, run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(solve.call_args.args[0], 'pilot')
        self.assertIsNone(result['critical'])

    def test_no_crossing_keeps_growing_weakly_coupled_branch(self):
        source = self.fixture()
        class GrowingJobs(FakeJobs):
            def solve(self, name, speeds, physical=False):
                rows = super().solve(name, speeds, physical)
                for r in rows:
                    if r['branch'] == 1:
                        fraction = (r['velocity_m_s']/300.)**4*1e-12
                        r.update(P_EL=fraction, P_RB=1-fraction, root_class='RIGID_COMPLEX',
                            dominant_mode=1, coefficients=math.sqrt(1-fraction)*np.eye(50)[0]+
                            math.sqrt(fraction)*np.eye(50)[6])
                return rows
        def factory(config, options, source, result, ks):
            jobs = GrowingJobs(crossing=100.)
            jobs.folder, jobs.result, jobs.rows = options['target'], result, []
            return jobs
        with patch.object(flutter, 'source_inputs', return_value=source), \
                patch.object(flutter, 'NativeSearch', side_effect=factory), \
                patch.object(flutter, 'run_nastran') as solver:
            result = flutter.run_current_flutter(self.config, run_requested=True)
        solver.assert_not_called()
        self.assertEqual(result['flutter_status'], 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
        self.assertIsNone(result['critical'])
        self.assertEqual(result['positive_oscillatory_root_records'], 59)
        self.assertGreater(result['positive_elastic_coordinate_oscillatory_records'], 0)
        self.assertEqual(result['positive_elastic_dominated_oscillatory_records'], 0)
        self.assertEqual(len(result['positive_oscillatory_at_lower_bound']), 1)
        report = (self.options['target']/'results_analysis/flutter_report.md').read_text(encoding='utf-8')
        self.assertIn('搜索下限已经存在振荡正增长', report)
        self.assertIn('不是临界速度或临界振型', report)
        files = (self.options['target']/'results_analysis/文件说明.txt').read_text(encoding='utf-8')
        self.assertIn('密度kg/m³', files)
        self.assertIn('搜索汇总末段（不是临界振型）', files)

    def test_same_native_is_reread_but_changed_velocity_requires_solver(self):
        import shutil
        source = self.fixture()
        flutter.prepare_shared(self.options, source)
        directory = self.options['target']/'cached'
        ks = [1e-9, .001, .1, 1., 10.]
        flutter.write_deck(directory, self.options, [1200.], ks)
        native = self.native_fixture(source)
        shutil.copyfile(native/'main_sol145.f06', directory/'main_sol145.f06')
        for name in ('main_sol145.f04', 'main_sol145.log', 'main_sol145.op2', 'native_basis.op4'):
            (directory/name).write_bytes(b'native')
        result = dict(jobs={})
        jobs = flutter.NativeSearch(self.config, self.options, source, result, ks)
        diagonal = np.diag([source['modes'][i]['eigenvalue'] for i in range(1, 51)])
        with patch.object(flutter, 'completed'), \
                patch.object(flutter, 'native_mass_properties_f06', return_value=source['mass']), \
                patch.object(flutter, 'read_native_basis', return_value=(np.eye(50), np.eye(50), diagonal)), \
                patch.object(flutter, 'run_nastran', side_effect=RuntimeError('fresh solve requested')) as solver:
            rows = jobs.solve('cached', [1200.])
            self.assertEqual(len(rows), 50)
            self.assertTrue(result['jobs']['cached']['reused_native'])
            solver.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, 'fresh solve requested'):
                jobs.solve('cached', [1100.])
            solver.assert_called_once()

    def test_physical_shape_uses_translations_and_checks_elastic_fraction(self):
        dofs = [(n, c) for n in range(1, 10) for c in range(6)][:50]
        projector = SimpleNamespace(dofs=dofs, matrix=np.eye(50), inverse=np.eye(50))
        data = np.zeros((1, 9, 6), dtype=complex)
        data[0, 0, 0], data[0, 1, 0] = 3., 1.
        table = SimpleNamespace(data=data, isubcase=1, eigrs=[0.], eigis=[100.],
            node_gridtype=np.array([[n, 1] for n in range(1, 10)]))
        output = SimpleNamespace(eigenvectors={1: table})
        candidate = root(700.)
        candidate['P_EL'] = .1
        with patch.object(flutter, '_op2', return_value=output):
            result = flutter.physical_check(self.base, candidate, projector)
            self.assertAlmostEqual(result['physical_elastic_fraction'], .1)
            self.assertAlmostEqual(result['physical_elastic_deformation_ratio'], 1/math.sqrt(10))
            candidate['P_EL'] = .8
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                flutter.physical_check(self.base, candidate, projector)


if __name__ == '__main__':
    unittest.main()
