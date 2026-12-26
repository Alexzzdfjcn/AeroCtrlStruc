"""Offline contracts for isolated Ch5 v2; no solver/network calls."""
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy.io import loadmat, savemat

from Nastran.ch5_rt_ase import ch5_v2_pipeline as v2
from Nastran.ch5_rt_ase import dual_node_runner as remote
from Nastran.ch5_rt_ase import config as config_module
from Nastran.ch5_rt_ase.config import (
    CONFIG, ROOT, STUDY_OUTPUT, V2_CONFIG, V2_OUTPUT, load_config, output_path, output_scope,
)


class Ch5V2Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(V2_CONFIG)

    def record(self, candidate='D3_01', **changes):
        result = dict(candidate_id=candidate, complete=True, nominal_feasible_count=5,
                      robustness_stable_feasible_count=3, sensitivity_feasible_count=5,
                      J_S_D=.5, J_C=.2, bare_mass_kg=30584., K_A=1.1,
                      f1_Hz=9., x_w_m=6.6136, structure='S0_v2')
        result.update(changes)
        return result

    @contextlib.contextmanager
    def isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / 'MA37B_RT_Ch5_ASE_v2'
            config = copy.deepcopy(self.config)
            for key, leaf in [('output_dir', 'm1_modal_baseline'), ('m2_output_dir', 'm2_pilot_and_inheritance'),
                              ('m3_output_dir', 'm3_hardware_screening'), ('m4_output_dir', 'm4_morph_coopt')]:
                config[key] = str(study / leaf)
            with mock.patch.object(config_module, 'V2_OUTPUT', study), mock.patch.object(v2, 'V2_OUTPUT', study), \
                    mock.patch.object(remote, 'NodeClient', side_effect=AssertionError('SSH forbidden')):
                yield config, study

    def native_fixture(self, directory, stem='main_sol145', epoch=100):
        directory.mkdir(parents=True, exist_ok=True)
        for suffix, text in [('.bdf', 'INPUT'), ('.f06', 'END OF JOB'), ('.log', 'Analysis complete 0'), ('.op2', 'OP2')]:
            (directory / (stem + suffix)).write_text(text, encoding='ascii')
        (directory / 'solver_state.json').write_text(json.dumps(dict(status='PASS', started_epoch=epoch)))

    def gaf_fixture(self, directory, shard=False):
        self.native_fixture(directory)
        for name in v2.gaf_outputs(shard):
            (directory / name).write_text('OP4', encoding='ascii')

    def upstream_fixture(self, config, study):
        upstream = study.parent / 'read_only_ch4'
        for shape in v2.SHAPES:
            case = upstream / shape
            (case / 'sol103').mkdir(parents=True)
            (case / 'structure.bdf').write_text('STRUCTURE', encoding='ascii')
            (case / 'sol103/sol103_params.bdf').write_text('PARAM,POST,-1\n', encoding='ascii')
            (case / 'sol103/main_sol103.bdf').write_text(
                'SOL 103\nCEND\nNSM = 19103\nDISPLACEMENT(PLOT) = ALL\nBEGIN BULK\nENDDATA', encoding='ascii')
        config['source_case'] = str(upstream / 'M00_ref_S')

    @contextlib.contextmanager
    def postprocess_mocks(self):
        returns = {
            'Nastran.ch5_rt_ase.ch5_v2_pipeline.recover_modal': None,
            'Nastran.ch5_rt_ase.ch5_v2_pipeline.extract_stress': None,
            'Nastran.ch5_rt_ase.ch5_v2_pipeline.prepare_rigid_reference': None,
            'Nastran.ch5_rt_ase.ch5_v2_pipeline.calibrated_piston': None,
            'Nastran.ch5_rt_ase.d3_hardware.static_checks': dict(status='PASS'),
            'Nastran.ch5_rt_ase.sharded_gaf.assemble_shards': dict(status='PASS', started_epoch=100, validation={'status': 'PASS'}),
            'Nastran.ch5_rt_ase.postprocess.native_samples': None,
            'Nastran.ch5_rt_ase.postprocess.validate_physical_gaf': dict(status='PASS'),
            'Nastran.ch5_rt_ase.m2_fit.fit_case': dict(status='HOLDOUT_PASS_PENDING_FINAL_BLIND'),
            'Nastran.ch5_rt_ase.m2_fit.finalize_case': dict(status='PASS'),
            'Nastran.ch5_rt_ase.postprocess.prepare_pk_replay': dict(deck='main_sol145.bdf', required=['main_sol145.op2']),
            'Nastran.ch5_rt_ase.native_checks.validate_replay': dict(status='PASS'),
            'Nastran.ch5_rt_ase.native_checks.rfa_native_pk': dict(status='PASS'),
            'Nastran.ch5_rt_ase.native_checks.piston_pk_check': dict(status='PASS'),
            'Nastran.ch5_rt_ase.native_checks.mesh_comparison': dict(status='PASS'),
        }
        with contextlib.ExitStack() as stack:
            mocks = {name.rsplit('.', 1)[1]: stack.enter_context(mock.patch(name, return_value=value))
                     for name, value in returns.items()}
            yield mocks

    def postprocess_fixture(self, config, stage, rows):
        root = v2.stage_root(config, stage)
        for row in rows:
            row['hardware'] = dict(bare_mass_kg=30584.)
            case = root / row['case_id']
            self.native_fixture(case / 'sol103', 'main_sol103')
            if stage != 'd1-d2':
                self.native_fixture(case / 'sol101', 'main_sol101')
            for subdivision, mach in v2.case_targets(stage, row):
                if mach > 4:
                    continue
                directory = case / f'gaf_sub{subdivision}_Ma{v2.mach_tag(mach)}'
                if subdivision >= 6:
                    for i in range(1, 29):
                        self.gaf_fixture(directory.with_name(directory.name + '_shards') / f'k{i:02d}', shard=True)
                else:
                    self.gaf_fixture(directory)
                self.native_fixture(case / f'pk_sub{subdivision}_Ma{v2.mach_tag(mach)}', epoch=101)
        v2.write_json(root / 'results_analysis/manifest.json', dict(cases=rows, tasks=[], wave='gaf'))
        return root

    def test_schema_and_legacy_are_independent(self):
        self.assertEqual(load_config(CONFIG)['schema'], 'ch5_rt_ase_m1_v1')
        self.assertEqual(self.config['schema'], 'ch5_rt_ase_v2')
        self.assertFalse(self.config['solver_enabled'])
        self.assertEqual(Path(self.config['output_dir']), V2_OUTPUT / 'm1_modal_baseline')
        self.assertEqual(len(v2.validate_config(self.config)), 12)

    def test_explicit_and_scoped_boundaries_restore_after_failure(self):
        with self.assertRaises(ValueError):
            output_path(STUDY_OUTPUT / 'case', self.config)
        with self.assertRaises(ValueError):
            output_path(V2_OUTPUT / 'case')
        with self.assertRaises(RuntimeError):
            with output_scope(self.config):
                self.assertEqual(output_path(V2_OUTPUT / 'case'), V2_OUTPUT / 'case')
                with self.assertRaises(ValueError):
                    output_path(STUDY_OUTPUT / 'case')
                raise RuntimeError('restore context')
        self.assertEqual(output_path(STUDY_OUTPUT / 'case'), STUDY_OUTPUT / 'case')
        for path in (V2_OUTPUT.parent / 'MA37B_RT_Ch5_ASE_v2_extra', V2_OUTPUT / '..' / 'MA37B_RT_Ch5_ASE'):
            with self.assertRaises(ValueError):
                output_path(path, self.config)

    def test_load_config_rejects_legacy_write_root_for_v2(self):
        raw = v2.read_json(V2_CONFIG)
        raw['m2_output_dir'] = 'output/MA37B_RT_Ch5_ASE/m2_pilot_and_inheritance'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            path.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_config(path)

    def test_exact_grid_and_zero_mass_gain(self):
        masses = v2.validate_config(self.config)
        self.assertEqual(list(masses), [f'D3_{i:02d}' for i in range(1, 13)])
        self.assertTrue(all(x <= 31665.307232326591 for x in masses.values()))
        self.assertAlmostEqual(masses['D3_01'], 30584.27612078447, places=6)
        self.assertAlmostEqual(masses['D3_11'], 31665.307232326591)
        self.assertLess(masses['D3_08'], masses['D3_01'])

    def test_locked_grid_rejects_rounded_frames_mass_and_mixed_modes(self):
        for change in ('frame', 'mass', 'symmetry', 'grid', 'budget', 'nominal', 'allow', 'screening'):
            with self.subTest(change=change):
                c = copy.deepcopy(self.config)
                if change == 'frame': c['hardware']['stations_m'][0] = 6.614
                if change == 'mass': c['hardware']['mass_struct_max_kg'] += 1
                if change == 'symmetry': c['symmetry']['selected_counts']['MIXED'] = 1
                if change == 'grid': c['hardware']['candidates'].pop()
                if change == 'budget': c['controllers']['budget'] = 48
                if change == 'nominal': c['conditions'][4]['E_GPa'] = 35
                if change == 'allow': c['conditions'][4]['sigma_allow_MPa'] = 116.666667
                if change == 'screening': c['screening']['ranking'].reverse()
                with self.assertRaises(ValueError): v2.validate_config(c)

    def test_thermal_analytical_scaling_keeps_stress_independent(self):
        for c in self.config['conditions']:
            f, w = np.array([10., 20.]), np.array([[100., 200.]])
            nominal = v2.thermal_scale(f, w, c)
            robustness = v2.thermal_scale(f, w, c, robustness=True)
            ratio = c['E_robustness_GPa'] / c['E_nominal_GPa']
            np.testing.assert_allclose(robustness['frequency_Hz'], nominal['frequency_Hz'] * np.sqrt(ratio))
            np.testing.assert_allclose(robustness['wrbm_Nm'], nominal['wrbm_Nm'] * ratio)
            self.assertEqual(robustness['sigma_allow_MPa'], nominal['sigma_allow_MPa'])
            np.testing.assert_array_equal(f, [10., 20.])

    def test_inheritance_contains_seven_shapes_fifteen_conditions(self):
        rows = v2.stage_cases(self.config, 'd1-d2')
        self.assertEqual(len(rows), 7)
        self.assertEqual(sum(len(r['machs']) for r in rows), 15)
        self.assertEqual({r['shape'] for r in rows}, set(v2.SHAPES))
        self.assertTrue(all(r['subdivision'] == 7 for r in rows))

    def test_stage_a_uses_twelve_own_hardware_cases_and_sub4(self):
        rows = v2.stage_cases(self.config, 'd3-stage-a')
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r['shape'] == 'M00_ref_S' and r['subdivision'] == 4 and len(r['machs']) == 5 for r in rows))

    def test_lexicographic_order_is_pre_registered(self):
        base = self.record()
        for key, better in [('nominal_feasible_count', 5), ('robustness_stable_feasible_count', 4),
                            ('sensitivity_feasible_count', 5), ('J_S_D', .4), ('J_C', .1), ('bare_mass_kg', 30000)]:
            worse = copy.deepcopy(base)
            if key in ('nominal_feasible_count', 'sensitivity_feasible_count'): worse[key] = 4
            best = dict(worse, **{key: better})
            self.assertLess(v2.ranking_key(best), v2.ranking_key(worse))
        self.assertLess(v2.ranking_key(self.record(nominal_feasible_count=5, J_S_D=100)),
                        v2.ranking_key(self.record(nominal_feasible_count=4, J_S_D=.001)))

    def test_ranking_rejects_missing_duplicate_and_incomplete_candidates(self):
        rows = [self.record(c['id']) for c in self.config['hardware']['candidates']]
        self.assertEqual(v2.rank_candidates(self.config, rows)[0]['candidate_id'], 'D3_01')
        for invalid in (rows[:-1], rows[:-1] + [rows[0]], [dict(r, complete=False) for r in rows]):
            with self.assertRaises(ValueError): v2.rank_candidates(self.config, invalid)
        with self.assertRaises(ValueError): v2.ranking_key(self.record(J_C=float('nan')))
        with self.assertRaises(ValueError): v2.ranking_key(self.record(J_C=None))
        self.assertEqual(v2.ranking_key(self.record(nominal_feasible_count=0, J_C=None))[-2], float('inf'))

    def test_top_two_dual_geometry_and_exact_d201_reuse(self):
        rows = [self.record(c['id'], J_S_D=i) for i, c in enumerate(self.config['hardware']['candidates'])]
        with mock.patch.object(v2, 'read_json', return_value=rows):
            cases = v2.stage_cases(self.config, 'd3-stage-b')
        self.assertEqual(len(cases), 4)
        self.assertEqual({r['candidate_id'] for r in cases}, {'D3_01', 'D3_02'})
        self.assertEqual({r['shape'] for r in cases}, {'M00_ref_S', 'PF_S_star'})
        self.assertTrue(all(r['subdivision'] == 7 for r in cases))
        self.assertTrue(all(('reuse_case_dir' in r) == (r['candidate_id'] == 'D3_01') for r in cases))

    def test_route_a_feedback_is_constrained_and_brackets_not_extrapolations(self):
        base = self.record()
        chosen = self.record(bare_mass_kg=30600, K_A=1.08, f1_Hz=10)
        failed = self.record(x_w_m=8.4574, nominal_feasible_count=4, f1_Hz=8)
        result = v2.route_a_feedback(base, chosen, [chosen, failed])
        self.assertAlmostEqual(result['delta_m_ASE'], 16.)
        self.assertAlmostEqual(result['delta_K_A_ASE'], -.02)
        self.assertEqual(result['critical_frequency_station_brackets'][0]['frequency_bracket_Hz'], [8, 10])
        self.assertEqual(v2.route_a_feedback(base, chosen, [chosen])['boundary_status'], 'NOT_BRACKETED')
        for invalid in (dict(chosen, x_w_m=6.614), dict(chosen, bare_mass_kg=40000), failed):
            with self.assertRaises(ValueError): v2.route_a_feedback(base, invalid, [invalid])

    def test_real_handoff_and_shape_specific_calibration(self):
        result = v2.check(self.config)
        self.assertEqual(result['verified_handoff_cases'], 10)
        self.assertFalse(result['remote_execution'])
        m00, src = v2.shape_calibration(self.config, 'M00_ref_S', 8.)
        pf, other = v2.shape_calibration(self.config, 'PF_S_star', 8.)
        self.assertIn('step8_backsubstitution_summary.json', src)
        self.assertIn('stage_b_shape_recalibration.json', other)
        self.assertNotEqual(m00['k_wing'], pf['k_wing'])

    def test_real_source_structure_and_all_four_mirror_closed_frames(self):
        from Nastran.pynastran_adapter import read_bdf_no_xref
        from Nastran.ch4_structure import list_symmetric_fuselage_frame_stations
        from Nastran.ch5_rt_ase.symmetrize_structure import audit_structure_symmetry
        model = read_bdf_no_xref(Path(self.config['source_case']) / 'structure.bdf', punch=True)
        audit = audit_structure_symmetry(model)
        self.assertTrue(audit['symmetric_ok'])
        self.assertLess(audit['abs_y_cg_m'], 1e-12)
        stations = list_symmetric_fuselage_frame_stations(model, include_rbe_linked=True)
        for wanted in v2.STATIONS:
            matches = [s for s in stations if abs(s['x_m'] - wanted) < 1e-4]
            self.assertEqual(len(matches), 1)
            self.assertTrue(matches[0]['mirror_closed'])

    def test_dry_check_has_no_write_or_network(self):
        with mock.patch.object(v2, 'write_json', side_effect=AssertionError('write')), \
                mock.patch.object(remote, 'NodeClient', side_effect=AssertionError('network')), \
                contextlib.redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(v2.main(['check']), 0)
        self.assertIn('"status": "PASS"', stream.getvalue())

    def test_all_run_commands_fail_closed_before_client_construction(self):
        with mock.patch.object(remote, 'NodeClient', side_effect=AssertionError('network')):
            for stage in ('d1-d2', 'd3-stage-a', 'd3-stage-b'):
                for flags in ([], ['--run'], ['--collect'], ['--run', '--collect']):
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(v2.main([stage + '-run', *flags]), 2)
            c = dict(self.config, solver_enabled=True)
            with self.assertRaises(ValueError): v2.run_stage(c, 'd1-d2', run=False)

    def test_remote_profile_preserves_legacy_and_caps(self):
        old = copy.deepcopy(remote.NODE_SPECS)
        for node in ('3389', '6002'):
            spec = remote.node_specs('ch5_v2')[node]
            self.assertTrue(spec['remote_root'].endswith('MA37B_RT_Ch5_ASE_v2'))
            self.assertEqual(spec['max_licenses'], 32)
            self.assertEqual(remote.validate_node_budget(node, 100, 1, profile='ch5_v2')['workers'], 32)
            source = remote.render_remote_worker(node, profile='ch5_v2')
            self.assertIn('ch5_v2', source)
            self.assertIn('MAX_TOKENS = 32', source)
            compile(source, '<v2 worker>', 'exec')
        self.assertEqual(old, remote.NODE_SPECS)
        self.assertEqual(remote.node_specs(), old)

    def test_native_file_existence_does_not_imply_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name, data in [('main.f06', 'END OF JOB'), ('main.log', 'Analysis complete 0'), ('main.op2', 'op2')]:
                (path / name).write_text(data)
            self.assertTrue(v2.native_complete(path, 'main.bdf'))
            (path / 'main.f06').write_text('USER FATAL MESSAGE\nEND OF JOB')
            self.assertFalse(v2.native_complete(path, 'main.bdf'))
            (path / 'main.f06').write_text('END OF JOB')
            (path / 'main.log').write_text('Analysis complete 1')
            self.assertFalse(v2.native_complete(path, 'main.bdf'))

    def test_repeated_stage_a_preparation_is_local_fixed_and_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / 'MA37B_RT_Ch5_ASE_v2'
            c = copy.deepcopy(self.config)
            for key, leaf in [('output_dir', 'm1_modal_baseline'), ('m2_output_dir', 'm2_pilot_and_inheritance'),
                              ('m3_output_dir', 'm3_hardware_screening'), ('m4_output_dir', 'm4_morph_coopt')]:
                c[key] = str(study / leaf)
            def prepared(config, case, row):
                for name in ('sol103', 'sol101'):
                    (case / name).mkdir(exist_ok=True)
                return dict(x_s=v2.STRUCTURES['S0_v2'], x_w_m=6.6136, bare_mass_kg=30584.)
            with mock.patch.object(config_module, 'V2_OUTPUT', study), mock.patch.object(v2, 'V2_OUTPUT', study), \
                    mock.patch.object(v2, 'prepare_hardware', side_effect=prepared), \
                    mock.patch.object(v2, 'prepare_aero'), \
                    mock.patch.object(remote, 'NodeClient', side_effect=AssertionError('network')):
                first = v2.prepare(c, 'd3-stage-a')
                second = v2.prepare(c, 'd3-stage-a')
                self.assertEqual(first, second)
                self.assertEqual(len(first['tasks']), 24)
                self.assertEqual({r['modal_status'] for r in first['cases']}, {'PENDING_NATIVE'})
                self.assertTrue((study / 'm3_hardware_screening/stage_a/results_analysis/文件说明.txt').is_file())
                self.assertFalse(any(p.name in ('jobs', 'models') or p.name.startswith('run_') for p in study.rglob('*')))

    def test_mesh_comparison_aligns_modes_and_requires_strict_five_percent(self):
        rng = np.random.default_rng(17)
        q = rng.normal(size=(5, 18, 22)).astype(complex)
        waves = np.linspace(.1, 1., 5)
        rotation = np.diag([-1., 1.] * 6)
        transform = np.eye(18); transform[6:, 6:] = rotation
        right = np.eye(22); right[:18, :18] = transform
        rotated = np.einsum('ab,kbc,cd->kad', transform, q, right.T)
        coarse = dict(k=waves, Q=q)
        self.assertEqual(v2.mesh_errors(coarse, dict(k=waves, Q=rotated), rotation)['status'], 'PASS')
        self.assertEqual(v2.mesh_errors(coarse, dict(k=waves, Q=rotated * 1.06), rotation)['status'], 'FAIL')
        self.assertEqual(v2.mesh_errors(coarse, dict(k=waves, Q=rotated * 1.049), rotation)['status'], 'PASS')

    def test_v2_remote_paths_reject_traversal_before_connecting(self):
        for relative in ('../outside', '/absolute', 'case/../../legacy'):
            tasks = [dict(relative_case=relative, deck='main.bdf', required=['main.op2'])]
            with self.assertRaises(ValueError):
                remote._validate_v2_paths(V2_OUTPUT, '', tasks)
        with mock.patch.object(remote, 'NodeClient', side_effect=AssertionError('network')):
            with self.assertRaises(ValueError):
                remote.submit_batch('3389', STUDY_OUTPUT, '',
                    [dict(relative_case='case', deck='main.bdf')], 'test', smp=1,
                    run=True, solver_enabled=True, profile='ch5_v2')

    def test_d1_prepares_seven_own_modal_decks_without_reading_upstream_modes(self):
        from Nastran.ch5_rt_ase.pilot_runner import mass_case_control
        with self.isolated() as (config, study):
            self.upstream_fixture(config, study)
            source = Path(config['source_case']).parent
            before = {str(p): p.read_bytes() for p in source.rglob('*') if p.is_file()}
            with mock.patch.object(v2, 'inherited_hardware', return_value={'bare_mass_kg': 30584.}), \
                    mock.patch.object(v2, 'prepare_aero'), \
                    mock.patch.object(v2, 'recover_modal', side_effect=AssertionError('premature recovery')):
                manifest = v2.prepare(config, 'd1-d2')
            self.assertEqual(len(manifest['tasks']), 7)
            self.assertEqual(manifest['wave'], 'modal_static')
            for row in manifest['cases']:
                case = Path(config['m2_output_dir']) / row['case_id']
                text = (case / 'sol103/main_sol103.bdf').read_text()
                for request in ('DISPLACEMENT', 'GPFORCE', 'FORCE', 'STRESS'):
                    self.assertIn(f'{request}(PLOT) = ALL', text)
                self.assertEqual(mass_case_control(case), 'NSM = 19103\n')
                self.assertEqual((case / 'sol103/sol103_params.bdf').read_bytes(),
                                 (source / row['shape'] / 'sol103/sol103_params.bdf').read_bytes())
            self.assertTrue(all(t['required'] == ['main_sol103.op2'] for t in manifest['tasks']))
            self.assertEqual(before, {str(p): p.read_bytes() for p in source.rglob('*') if p.is_file()})

    def test_d1_postprocess_waits_for_own_modal_even_when_upstream_is_complete(self):
        with self.isolated() as (config, study), self.postprocess_mocks() as mocks:
            self.upstream_fixture(config, study)
            self.native_fixture(Path(config['source_case']) / 'sol103', 'main_sol103')
            rows = v2.stage_cases(config, 'd1-d2')
            for row in rows: row['hardware'] = {}
            root = Path(config['m2_output_dir'])
            v2.write_json(root / 'results_analysis/manifest.json', dict(cases=rows, tasks=[]))
            result = v2.postprocess(config, 'd1-d2')
            self.assertEqual(result['status'], 'PENDING_OR_FAILED_NATIVE')
            mocks['recover_modal'].assert_not_called()
            mocks['extract_stress'].assert_not_called()
            self.assertEqual(v2.read_json(root / 'results_analysis/evaluator_input.json')['cases'], [])

    def test_stress_recovery_uses_separate_sources_and_rejects_element_mismatch(self):
        with self.isolated() as (config, study):
            case = Path(config['m2_output_dir']) / 'M00_ref_S'
            (case / 'results_analysis').mkdir(parents=True)
            savemat(case / 'results_analysis/modal_basis.mat', dict(mode_ids=np.arange(1, 13)))
            ids = np.array([[101, 0], [101, 1]])
            modal_table = SimpleNamespace(modes=list(range(1, 13)), data=np.ones((12, 2, 8)), element_node=ids)
            static_tables = {}
            for i in range(1, 6):
                data = np.zeros((1, 2, 8)); data[:, :, 7] = 250 * i
                static_tables[i] = SimpleNamespace(data=data, element_node=ids.copy())
            def op2(tables):
                return SimpleNamespace(op2_results=SimpleNamespace(stress=SimpleNamespace(ctria3_stress=tables)))
            source = study.parent / 'upstream'
            with mock.patch('Nastran.structure_native._op2', side_effect=[op2({1: modal_table}), op2(static_tables)]) as read:
                v2.extract_stress(case, source, case)
            self.assertEqual(read.call_args_list[0].args[0], case / 'sol103/main_sol103.op2')
            self.assertEqual(read.call_args_list[1].args[0], source / 'sol101_2p5g/main_sol101.op2')
            saved = loadmat(case / 'results_analysis/native_modal_stress.mat')
            np.testing.assert_allclose(saved['TrimVM_by_subcase_Pa'], [[100, 200, 300, 400, 500]] * 2)
            with mock.patch('Nastran.structure_native._op2', side_effect=[op2({1: modal_table}), op2({1: static_tables[1]})]):
                v2.extract_stress(case, source, case, expected_subcases=1)
            np.testing.assert_allclose(loadmat(case / 'results_analysis/native_modal_stress.mat')['TrimVM_by_subcase_Pa'], [[100], [100]])
            static_tables[3].element_node[0, 0] = 999
            with mock.patch('Nastran.structure_native._op2', side_effect=[op2({1: modal_table}), op2(static_tables)]):
                with self.assertRaisesRegex(ValueError, 'identities differ'):
                    v2.extract_stress(case, source, case)

    def test_stage_a_prepares_36_single_decks_and_skips_only_complete_outputs(self):
        with self.isolated() as (config, study):
            def hardware(c, case, row):
                self.native_fixture(case / 'sol103', 'main_sol103')
                self.native_fixture(case / 'sol101', 'main_sol101')
                v2.write_json(case / 'results_analysis/modal_baseline_summary.json', dict(readiness='PASS'))
                return dict(bare_mass_kg=30584.)
            with mock.patch.object(v2, 'prepare_hardware', side_effect=hardware), mock.patch.object(v2, 'prepare_aero'), \
                    mock.patch('Nastran.ch5_rt_ase.d3_hardware.prepare_gaf') as prepare_gaf, \
                    mock.patch('Nastran.ch5_rt_ase.sharded_gaf.prepare_shards', side_effect=AssertionError('sub4 must not shard')):
                manifest = v2.prepare(config, 'd3-stage-a')
                self.assertEqual(len(manifest['tasks']), 36)
                self.assertEqual(manifest['wave'], 'gaf')
                self.assertEqual(prepare_gaf.call_count, 36)
                self.assertTrue(all(t['required'] == v2.gaf_outputs() and 'gaf_sub4' in t['relative_case']
                                    for t in manifest['tasks']))
                done = study / manifest['tasks'][0]['relative_case']
                self.gaf_fixture(done)
                self.assertEqual(len(v2.prepare(config, 'd3-stage-a')['tasks']), 35)
                (done / 'gaf_028.op4').write_bytes(b'')
                self.assertEqual(len(v2.prepare(config, 'd3-stage-a')['tasks']), 36)

    def test_d1_m00_prepares_sub6_and_sub7_shards_and_skips_completed_shard(self):
        with self.isolated() as (config, study):
            self.upstream_fixture(config, study)
            row = v2.stage_cases(config, 'd1-d2')[0]
            case = Path(config['m2_output_dir']) / row['case_id']
            self.native_fixture(case / 'sol103', 'main_sol103')
            v2.write_json(case / 'results_analysis/modal_baseline_summary.json', dict(readiness='PASS'))
            completed = case / 'gaf_sub6_Ma0p6_shards/k01'
            self.gaf_fixture(completed, shard=True)
            def shards(cfg, name, mach, sub):
                return [dict(relative_case=f'm2_pilot_and_inheritance/{name}/gaf_sub{sub}_Ma{v2.mach_tag(mach)}_shards/k{i:02d}',
                             deck='main_sol145.bdf', required=v2.gaf_outputs(True)) for i in range(1, 29)]
            with mock.patch.object(v2, 'stage_cases', return_value=[row]), \
                    mock.patch.object(v2, 'inherited_hardware', return_value={}), mock.patch.object(v2, 'prepare_aero') as aero, \
                    mock.patch('Nastran.ch5_rt_ase.d3_hardware.prepare_gaf') as gaf, \
                    mock.patch('Nastran.ch5_rt_ase.sharded_gaf.prepare_shards', side_effect=shards):
                manifest = v2.prepare(config, 'd1-d2')
            self.assertEqual(len(manifest['tasks']), 167)
            self.assertEqual({call.args[3] for call in aero.call_args_list}, {3, 6, 7})
            self.assertEqual({(call.args[3], call.args[2]) for call in gaf.call_args_list},
                             {(s, m) for s in (6, 7) for m in v2.MACHS[:3]})
            self.assertNotIn(completed.relative_to(study).as_posix(), [t['relative_case'] for t in manifest['tasks']])

    def test_single_deck_postprocess_requires_all_op4_and_uses_native_samples(self):
        with self.isolated() as (config, study), self.postprocess_mocks() as mocks:
            row = dict(case_id='D3_01_M00_ref_S', shape='M00_ref_S', candidate_id='D3_01', subdivision=4, machs=[.6])
            root = self.postprocess_fixture(config, 'd3-stage-a', [row])
            directory = root / row['case_id'] / 'gaf_sub4_Ma0p6'
            (directory / 'gaf_028.op4').write_bytes(b'')
            self.assertEqual(v2.postprocess(config, 'd3-stage-a')['status'], 'PENDING_OR_FAILED_NATIVE')
            mocks['native_samples'].assert_not_called()
            (directory / 'gaf_028.op4').write_text('OP4')
            result = v2.postprocess(config, 'd3-stage-a')
            self.assertEqual(result['status'], 'READY_MATLAB')
            mocks['native_samples'].assert_called_once()
            mocks['validate_physical_gaf'].assert_called_once_with(directory)
            mocks['assemble_shards'].assert_not_called()
            mocks['prepare_pk_replay'].assert_not_called()

    def test_shards_require_pass_state_and_nonempty_basis_and_preserve_pk_inputs(self):
        with self.isolated() as (config, study), self.postprocess_mocks() as mocks:
            row = dict(case_id='PF_S_star', shape='PF_S_star', candidate_id='D3_01', subdivision=7, machs=[.6])
            root = self.postprocess_fixture(config, 'd3-stage-b', [row])
            case = root / row['case_id']; directory = case / 'gaf_sub7_Ma0p6'
            shard = case / 'gaf_sub7_Ma0p6_shards/k28'
            (shard / 'solver_state.json').write_text(json.dumps(dict(status='RUNNING')))
            v2.postprocess(config, 'd3-stage-b')
            mocks['assemble_shards'].assert_not_called()
            (shard / 'solver_state.json').write_text(json.dumps(dict(status='PASS')))
            (shard / 'native_basis.op4').write_bytes(b'')
            v2.postprocess(config, 'd3-stage-b')
            mocks['assemble_shards'].assert_not_called()
            (shard / 'native_basis.op4').write_text('OP4')
            replay = case / 'pk_sub7_Ma0p6'
            (replay / 'modal_gaf_replay.op4').write_bytes(b'PRESERVED REPLAY')
            before = {p.name: p.read_bytes() for p in replay.iterdir()}
            v2.postprocess(config, 'd3-stage-b')
            self.assertEqual(v2.read_json(directory / 'solver_state.json'), dict(status='PASS', started_epoch=100))
            self.assertEqual(before, {p.name: p.read_bytes() for p in replay.iterdir()})
            mocks['prepare_pk_replay'].assert_not_called()
            (replay / 'solver_state.json').write_text(json.dumps(dict(status='PASS', started_epoch=99)))
            result = v2.postprocess(config, 'd3-stage-b')
            self.assertEqual(result['status'], 'PENDING_OR_FAILED_NATIVE')
            mocks['prepare_pk_replay'].assert_called_once()
            manifest = v2.read_json(root / 'results_analysis/manifest.json')
            self.assertEqual(manifest['wave'], 'pk')
            self.assertEqual(len(manifest['tasks']), 1)

    def test_d1_official_last_two_mesh_gate_controls_fifteen_sub7_exports(self):
        with self.isolated() as (config, study), self.postprocess_mocks() as mocks:
            rows = v2.stage_cases(config, 'd1-d2')
            root = self.postprocess_fixture(config, 'd1-d2', rows)
            result = v2.postprocess(config, 'd1-d2')
            self.assertEqual(result['status'], 'READY_MATLAB')
            exported = v2.read_json(root / 'results_analysis/evaluator_input.json')['cases']
            self.assertEqual(len(exported), 15)
            self.assertEqual({r['subdivision'] for r in exported}, {7})
            self.assertEqual(mocks['mesh_comparison'].call_count, 3)
            self.assertEqual({c.args[1] for c in mocks['mesh_comparison'].call_args_list}, set(v2.MACHS[:3]))
            self.assertTrue(all(c.kwargs == dict(levels=(6, 7)) for c in mocks['mesh_comparison'].call_args_list))
            for call in mocks['recover_modal'].call_args_list:
                self.assertEqual(call.args[1], call.args[2])
            for call in mocks['extract_stress'].call_args_list:
                self.assertEqual(call.kwargs['modal_source'], call.kwargs['case'])
                self.assertEqual(call.kwargs['static_source'], Path(config['source_case']).parent / call.kwargs['case'].name)
            mocks['mesh_comparison'].side_effect = [dict(status='PASS'), dict(status='FAIL'), dict(status='PASS')]
            result = v2.postprocess(config, 'd1-d2')
            self.assertEqual(result['status'], 'MESH_FAILED')
            self.assertEqual(v2.read_json(root / 'results_analysis/evaluator_input.json')['cases'], [])
            self.assertEqual(v2.read_json(root / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json')['status'], 'FAIL')
            mocks['mesh_comparison'].reset_mock(side_effect=True)
            (root / 'M00_ref_S/pk_sub6_Ma4p0/main_sol145.log').unlink()
            result = v2.postprocess(config, 'd1-d2')
            self.assertEqual(result['status'], 'PENDING_OR_FAILED_NATIVE')
            mocks['mesh_comparison'].assert_not_called()
            self.assertEqual(v2.read_json(root / 'results_analysis/evaluator_input.json')['cases'], [])

    def test_stage_b_coarse_fidelity_failure_does_not_replace_official_mesh_gate(self):
        with self.isolated() as (config, study):
            official = Path(config['m2_output_dir']) / 'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json'
            v2.write_json(official, dict(status='PASS', levels=[6, 7]))
            cases = [dict(case_id=f'D3_{i:02d}_M00_ref_S', candidate_id=f'D3_{i:02d}', shape='M00_ref_S') for i in (1, 2)]
            modal = dict(node_ids=np.arange(2), eigenvectors=np.eye(12).reshape(2, 6, 12))
            with mock.patch.object(v2, 'loadmat', return_value=modal), mock.patch.object(np, 'load', return_value={}), \
                    mock.patch.object(v2, 'mesh_errors', return_value=dict(status='FAIL', blocks={'hh': {'rms_relative': .2}})):
                result = v2.stage_b_mesh(config, cases)
                self.assertEqual(result['status'], 'PASS')
                self.assertEqual(result['screening_fidelity_audit']['status'], 'FAIL')
                self.assertEqual(len(result['screening_fidelity_audit']['cases']), 10)
                v2.write_json(official, dict(status='FAIL', levels=[6, 7]))
                self.assertEqual(v2.stage_b_mesh(config, cases)['status'], 'FAIL')
            root = v2.stage_root(config, 'd3-stage-b')
            rows = [dict(case_id=f'D3_{i:02d}_{shape}', candidate_id=f'D3_{i:02d}', shape=shape,
                         reuse_case_dir=str(study / f'cached_D3_{i:02d}_{shape}'), subdivision=7, machs=list(v2.MACHS))
                    for i in (1, 2) for shape in ('M00_ref_S', 'PF_S_star')]
            v2.write_json(root / 'results_analysis/manifest.json', dict(cases=rows, tasks=[]))
            with mock.patch.object(v2, 'stage_b_mesh', return_value=result):
                self.assertEqual(v2.postprocess(config, 'd3-stage-b')['status'], 'READY_MATLAB')
                self.assertEqual(len(v2.read_json(root / 'results_analysis/evaluator_input.json')['cases']), 20)

    def test_wave_specific_batch_names_and_pure_idempotent_collection_counts(self):
        tasks = [dict(relative_case='case/sol103', deck='main_sol103.bdf'),
                 dict(relative_case='case/gaf_sub4_Ma0p6', deck='main_sol145.bdf'),
                 dict(relative_case='case/pk_sub4_Ma0p6', deck='main_sol145.bdf')]
        self.assertEqual([v2.task_wave([t]) for t in tasks], ['modal_static', 'gaf', 'pk'])
        self.assertEqual(v2.task_wave(tasks), 'mixed')
        with self.isolated() as (config, study):
            config['solver_enabled'] = True  # In-memory only; both remote entry points are mocks.
            root = v2.stage_root(config, 'd3-stage-b')
            with mock.patch.object(remote, 'submit_batch', return_value=dict(status='SUBMITTED')) as submit, \
                    mock.patch.object(v2, 'postprocess', side_effect=AssertionError('collect must not postprocess')):
                for task in tasks:
                    v2.write_json(root / 'results_analysis/manifest.json', dict(tasks=[task], wave=v2.task_wave([task])))
                    v2.run_stage(config, 'd3-stage-b', run=True)
                self.assertEqual([c.args[4] for c in submit.call_args_list],
                                 ['d3_stage_b_modal_static', 'd3_stage_b_gaf', 'd3_stage_b_pk'])
                states = ('PASS', 'RUNNING', 'QUEUED', 'FAIL', 'TIMEOUT', 'NOT_STARTED')
                records = [dict(relative_case=f'case{i}/gaf_sub7', deck='main_sol145.bdf', test_status=s)
                           for i, s in enumerate(states)]
                v2.write_json(root / 'results_analysis/manifest.json', dict(tasks=records, wave='gaf'))
                def collect(node, local_root, prefix, shard, **kwargs):
                    return [dict(relative_case=t['relative_case'], status=t['test_status']) for t in shard]
                with mock.patch.object(remote, 'collect_batch', side_effect=collect):
                    result = v2.run_stage(config, 'd3-stage-b', run=True, collect=True)
                    again = v2.run_stage(config, 'd3-stage-b', run=True, collect=True)
                    self.assertEqual(result, again)
                    self.assertEqual(result['counts'], dict.fromkeys(states, 1))
                    self.assertFalse(result['all_pass'])
                    self.assertEqual(result, v2.read_json(root / 'results_analysis/remote_status.json'))
                    for t in records: t['test_status'] = 'PASS'
                    v2.write_json(root / 'results_analysis/manifest.json', dict(tasks=records, wave='gaf'))
                    result = v2.run_stage(config, 'd3-stage-b', run=True, collect=True)
                    self.assertTrue(result['all_pass'])
                    self.assertEqual(result['counts']['PASS'], 6)

    def test_reused_modal_and_static_results_keep_solver_state(self):
        with self.isolated() as (config, study):
            previous = Path(config['m3_output_dir']) / 'stage_a/D3_02_M00_ref_S'
            previous.mkdir(parents=True)
            truth = dict(x_s=v2.STRUCTURES['S0_v2'], x_w_m=7.5395)
            v2.write_json(previous / 'hardware_mass_properties.json', truth)
            (previous / 'structure.bdf').write_text('STRUCTURE')
            for leaf, stem in [('sol103', 'main_sol103'), ('sol101', 'main_sol101')]:
                self.native_fixture(previous / leaf, stem)
            v2.write_json(previous / 'results_analysis/modal_baseline_summary.json', dict(readiness='PASS'))
            v2.write_json(previous / 'results_analysis/native_static_checks.json', dict(status='PASS'))
            v2.write_json(previous / 'results_analysis/rigid_reference.json', dict(hardware=truth, rows=[]))
            for name in ('modal_basis.mat', 'native_modal_stress.mat'):
                (previous / 'results_analysis' / name).write_bytes(b'MAT FIXTURE')
            row = dict(case_id=previous.name, candidate_id='D3_02', shape='M00_ref_S', subdivision=7,
                       machs=list(v2.MACHS), reuse_modal_dir=str(previous))
            with mock.patch.object(v2, 'stage_cases', return_value=[row]), mock.patch.object(v2, 'prepare_aero'), \
                    mock.patch.object(v2, 'prepare_hardware', return_value=truth), \
                    mock.patch('Nastran.ch5_rt_ase.d3_hardware.prepare_gaf'), \
                    mock.patch('Nastran.ch5_rt_ase.sharded_gaf.prepare_shards', return_value=[]):
                v2.prepare(config, 'd3-stage-b')
            current = v2.stage_root(config, 'd3-stage-b') / previous.name
            for leaf in ('sol103', 'sol101'):
                self.assertEqual((current / leaf / 'solver_state.json').read_bytes(),
                                 (previous / leaf / 'solver_state.json').read_bytes())
            self.assertEqual((current / 'results_analysis/native_static_checks.json').read_bytes(),
                             (previous / 'results_analysis/native_static_checks.json').read_bytes())
            self.assertEqual((current / 'results_analysis/rigid_reference.json').read_bytes(),
                             (previous / 'results_analysis/rigid_reference.json').read_bytes())

    def test_6002_gaf_is_bounded_to_ten_without_restricting_pk_or_3389(self):
        with self.isolated() as (config, study), mock.patch.object(remote, 'submit_batch', return_value={}) as submit:
            config['solver_enabled'] = True
            root = v2.stage_root(config, 'd3-stage-b')
            gaf = dict(relative_case='case/gaf_sub7_Ma0p6_shards/k01', deck='main_sol145.bdf')
            v2.write_json(root / 'results_analysis/manifest.json', dict(tasks=[gaf]))
            v2.run_stage(config, 'd3-stage-b', run=True, nodes=['6002'], max_workers=32)
            self.assertEqual(submit.call_args.kwargs['max_workers'], 10)
            v2.run_stage(config, 'd3-stage-b', run=True, nodes=['3389'], max_workers=32)
            self.assertEqual(submit.call_args.kwargs['max_workers'], 32)
            pk = dict(relative_case='case/pk_sub7_Ma0p6', deck='main_sol145.bdf')
            v2.write_json(root / 'results_analysis/manifest.json', dict(tasks=[pk]))
            v2.run_stage(config, 'd3-stage-b', run=True, nodes=['6002'], max_workers=12)
            self.assertEqual(submit.call_args.kwargs['max_workers'], 12)

    def test_report_dual_geometry_aggregation_and_missing_metric(self):
        from Nastran.ch5_rt_ase.ch5_v2_report import summarize, comparison_table
        rows = [dict(mach=mach, shape=shape, controller='C5a', pass_flag=True,
                     stable=True, J_S_D=cost, J_C=cost / 2, K_A=1.2 - cost / 10,
                     gm_min_dB=8., pm_min_deg=50., L_peak_el_dB=-8., stress_ratio=.5,
                     failed_gates=[]) for mach in v2.MACHS for shape, cost in [('M00_ref_S', 1.), ('PF_S_star', 2.)]]
        for row in rows: row['pass'] = row.pop('pass_flag')
        rows[-1]['pass'] = False; rows[-1]['failed_gates'] = ['r1_quality']
        result = summarize(rows, v2.MACHS, [.2] * 5)
        self.assertEqual(result['feasible_mach_count'], 4)
        self.assertEqual(result['stable_mach_count'], 5)
        self.assertAlmostEqual(result['J_S_D'], 2.)
        self.assertAlmostEqual(result['K_A'], 1.)
        self.assertEqual(result['failed_gates'], {'r1_quality': 1})
        self.assertEqual(len(comparison_table(rows, ['shape', 'controller'], v2.MACHS, [.2] * 5)), 2)
        rows[-1]['J_S_D'] = None
        self.assertIsNone(summarize(rows, v2.MACHS, [.2] * 5)['J_S_D'])

    def test_native_recovery_cache_requires_matching_hardware_and_fresh_inputs(self):
        import os
        with self.isolated() as (config, study):
            case = study / 'case'
            self.native_fixture(case / 'sol103', 'main_sol103')
            (case / 'structure.bdf').write_text('STRUCTURE')
            out = case / 'results_analysis'
            v2.write_json(out / 'modal_baseline_summary.json', dict(readiness='PASS',
                selected_counts=dict(S=6, A=6, MIXED=0), wrbm=dict(status='PASS')))
            hardware = dict(total_mass_kg=34000., cg_total_basic_m=[16., 0., .3], I_total_frd_kg_m2=np.eye(3).tolist())
            savemat(out / 'modal_basis.mat', dict(native_basis_valid=True, wrbm_native_valid=True,
                total_mass_kg=34000., cg_basic_m=[16., 0., .3], I_frd_kg_m2=np.eye(3)))
            self.assertTrue(v2.recovery_cached(case, hardware))
            self.assertFalse(v2.recovery_cached(case, dict(hardware, total_mass_kg=35000.)))
            source = case / 'sol103/main_sol103.op2'
            latest = (out / 'modal_basis.mat').stat().st_mtime + 10
            os.utime(source, (latest, latest))
            self.assertFalse(v2.recovery_cached(case, hardware))

    def test_stress_cache_and_mesh_fit_cache_require_current_native_inputs(self):
        import os
        with self.isolated() as (config, study):
            case = study / 'case'
            self.native_fixture(case / 'sol103', 'main_sol103')
            self.native_fixture(case / 'sol101', 'main_sol101')
            out = case / 'results_analysis'
            out.mkdir(parents=True)
            savemat(out / 'modal_basis.mat', dict(dummy=1))
            savemat(out / 'native_modal_stress.mat', dict(
                TrimVM_by_subcase_Pa=np.ones((3, 5)), reference_E_GPa=70.))
            static = case / 'sol101/main_sol101.op2'
            self.assertTrue(v2.stress_recovery_cached(case, static, 5))
            self.assertFalse(v2.stress_recovery_cached(case, static, 1))
            newest = (out / 'native_modal_stress.mat').stat().st_mtime + 10
            os.utime(static, (newest, newest))
            self.assertFalse(v2.stress_recovery_cached(case, static, 5))
            geometry = case / 'aero_sub7/aero_geometry_cache.npz'
            geometry.parent.mkdir()
            geometry.write_bytes(b'geometry')
            condition = case / 'gaf_sub7_Ma0p6'
            condition.mkdir()
            for name in ('rfa_final_validation.json', 'rfa_holdout_validation.json',
                         'validated_hybrid_packet.mat', 'main_sol145.op2', 'gaf_001.op4'):
                (condition / name).write_bytes(b'original')
            v2.invalidate_geometry_fit(case, condition, 7)
            self.assertTrue((condition / 'rfa_final_validation.json').exists())
            newer = (condition / 'rfa_final_validation.json').stat().st_mtime + 10
            os.utime(geometry, (newer, newer))
            v2.invalidate_geometry_fit(case, condition, 7)
            self.assertFalse((condition / 'rfa_final_validation.json').exists())
            self.assertFalse((condition / 'validated_hybrid_packet.mat').exists())
            self.assertEqual((condition / 'main_sol145.op2').read_bytes(), b'original')
            self.assertEqual((condition / 'gaf_001.op4').read_bytes(), b'original')
            validation = condition / 'rfa_final_validation.json'
            validation.write_text('{"status":"PASS"}')
            os.utime(geometry, (newer - 20, newer - 20))
            physical = condition / 'physical_gaf.npz'
            physical.write_bytes(b'updated calibrated physical operator')
            newer = validation.stat().st_mtime + 10
            os.utime(physical, (newer, newer))
            v2.invalidate_geometry_fit(case, condition, 7)
            self.assertFalse(validation.exists())
            self.assertEqual(physical.read_bytes(), b'updated calibrated physical operator')

    def test_model_validation_requires_accepted_rfa_and_all_twelve_pk_roots(self):
        from Nastran.ch5_rt_ase.ch5_v2_report import model_validation
        with self.isolated() as (config, study):
            directory = study / 'case/gaf_sub7_Ma0p6'
            final = dict(status='PASS', order=28, final_blind=dict(hh=dict(rms_relative=.005, point_max_relative=.02)))
            v2.write_json(directory / 'rfa_final_validation.json', final)
            v2.write_json(directory / 'rfa_holdout_validation.json', dict(pole_preservation=dict(
                training_msp_pass=True, minimum_training_mac=.999, maximum_training_msp_growth_relative=.04)))
            pole = dict(frequency_relative_error=.001, damping_absolute_error=.00001, MAC=.999)
            pk = dict(status='PASS', rows=[{'MS-PK':pole,'MS-p':pole} for _ in range(12)])
            v2.write_json(directory / 'RFA_native_PK_validation.json', pk)
            rows = model_validation(study, [('case', .6)])
            self.assertEqual(rows[0]['order'], 28)
            self.assertEqual(rows[0]['final_blind_rms_max_relative'], .005)
            self.assertEqual(rows[0]['pk_reference'], 'NATIVE_NASTRAN')
            pk['rows'].pop()
            v2.write_json(directory / 'RFA_native_PK_validation.json', pk)
            with self.assertRaisesRegex(ValueError, 'twelve'):
                model_validation(study, [('case', .6)])
            pk['rows'].append({'MS-PK':pole,'MS-p':pole})
            v2.write_json(directory / 'RFA_native_PK_validation.json', pk)
            final['status'] = 'FAIL'
            v2.write_json(directory / 'rfa_final_validation.json', final)
            with self.assertRaisesRegex(ValueError, 'accepted current'):
                model_validation(study, [('case', .6)])

    def test_complete_publication_report_exports_tables_and_constrained_feedback(self):
        from Nastran.ch5_rt_ase import ch5_v2_report as publication
        with self.isolated() as (config, study):
            ranked = [self.record(c['id'], structure=c['structure'], x_w_m=c['x_w_m'])
                      for c in config['hardware']['candidates']]
            ranked[1]['nominal_feasible_count'] = 4
            finalists = [ranked[0], ranked[4]]
            feedback = v2.route_a_feedback(ranked[0], finalists[0], ranked)
            def records(cases, controllers, commands):
                result = []
                for item in cases:
                    for mach in item['machs']:
                        for controller in controllers:
                            for thermal in ('T177_2024T3', 'r_E_robustness'):
                                for zeta in (0., .01):
                                    for command in commands:
                                        row = dict(candidate_id=item['candidate_id'], shape=item['shape'],
                                            case_id=item['case_id'], mach=mach, controller=controller,
                                            thermal_profile=thermal, zeta_s=zeta, command_shape=command,
                                            stable=True, J_S_D=.5, J_C=.2, K_A=1.1, gm_min_dB=8.,
                                            pm_min_deg=55., L_peak_el_dB=-9., stress_ratio=.5,
                                            E_GPa=59.5 if thermal=='T177_2024T3' else 35., failed_gates=[])
                                        row['pass'] = True
                                        if thermal=='r_E_robustness' and zeta==0 and mach==8 and controller=='C5a':
                                            row.update(L_peak_el_dB=-2., failed_gates=['elastic_return_mimo'])
                                            row['pass'] = False
                                        if item['candidate_id']=='D3_02' and mach==8:
                                            row.update(failed_gates=['r1_quality']); row['pass'] = False
                                        result.append(row)
                return result
            d2 = records(v2.stage_cases(config, 'd1-d2'), config['controllers']['inheritance'], ['pulse'])
            stage_a = records(v2.stage_cases(config, 'd3-stage-a'), config['controllers']['screening'], ['pulse'])
            cases_b = [dict(candidate_id=r['candidate_id'], case_id=r['candidate_id']+'_'+shape,
                            shape=shape, machs=list(v2.MACHS)) for r in finalists for shape in ('M00_ref_S','PF_S_star')]
            stage_b = records(cases_b, ['C4','C4p','C5a','C5b'], ['pulse','step'])
            for folder, rows in [(Path(config['m2_output_dir']), d2),
                                 (Path(config['m3_output_dir'])/'stage_a', stage_a),
                                 (Path(config['m3_output_dir'])/'stage_b', stage_b)]:
                v2.write_json(folder/'results_analysis/eval.json', dict(complete=True, rows=rows))
            mesh = dict(status='PASS', cases=[dict(mach=m, gaf={'hh':dict(maximum_relative=.01)},
                pk=dict(frequency_max_relative=.001, damping_max_relative=.01, minimum_MAC=.999)) for m in v2.MACHS[:3]])
            v2.write_json(Path(config['m2_output_dir'])/'M00_ref_S/results_analysis/mesh_sub6_vs_sub7_summary.json', mesh)
            v2.write_json(Path(config['m3_output_dir'])/'stage_a/D3_08_M00_ref_S/gaf_sub4_Ma0p6/rfa_holdout_validation.json',
                dict(order=36, pole_preservation=dict(maximum_training_msp_growth_relative=.045, minimum_training_mac=.9996)))
            with mock.patch.object(publication, 'make_map'), mock.patch.object(publication, 'make_inheritance_map'), \
                    mock.patch.object(publication, 'model_validation', return_value=[]):
                summary = publication.render_report(config, ranked, finalists, feedback)
            self.assertEqual(summary['status'], 'D3_HARDWARE_LOCKED')
            margin = summary['route_a']['nominal_C5a_constraints'][0]
            self.assertEqual(margin['gm_margin_dB'], 2.)
            self.assertEqual(margin['pm_margin_deg'], 10.)
            self.assertEqual(margin['elastic_return_margin_dB'], 3.)
            self.assertEqual(margin['stress_ratio_margin'], .5)
            self.assertIsNone(margin['roll_t90_margin_s'])
            self.assertEqual(summary['counts'], dict(D2_conditions=15, D2_records=360,
                StageA_conditions=60, StageA_records=720, StageB_conditions=20, StageB_records=640))
            out = study/'results_analysis'
            self.assertEqual(v2.read_json(out/'d3_hardware_lock.json')['candidate_id'], 'D3_01')
            self.assertTrue((out/'StageA_all_controller_conditions.csv').is_file())
            self.assertEqual(len(summary['StageA_summary']), 144)
            self.assertTrue((out/'StageB_all_controller_conditions.csv').is_file())
            self.assertEqual(feedback['critical_frequency_station_brackets'][0]['failed_candidate_id'], 'D3_02')
            report = (out/'Hardware_ASE_Evolution_report.md').read_text(encoding='utf8')
            self.assertIn('36', report)
            self.assertIn('elastic_return_mimo', (out/'D2_seven_shapes_six_controllers.csv').read_text(encoding='utf-8-sig'))
            self.assertIn('Route-A', report)
            for row in stage_b:
                if row['controller'] == 'C5a' and row['mach'] == .6:
                    row['pass'] = False
                    row['failed_gates'] = ['r1_quality']
            v2.write_json(Path(config['m3_output_dir'])/'stage_b/results_analysis/eval.json',
                          dict(complete=True, rows=stage_b))
            failed = [dict(r, nominal_feasible_count=4) for r in finalists]
            unavailable = dict(boundary_status='NO_NOMINAL_FEASIBLE_FINALIST', delta_m_ASE=None, delta_K_A_ASE=None)
            with mock.patch.object(publication, 'make_map'), mock.patch.object(publication, 'make_inheritance_map'), \
                    mock.patch.object(publication, 'model_validation', return_value=[]):
                summary = publication.render_report(config, ranked, failed, unavailable)
            self.assertEqual(summary['status'], 'D3_SCREENING_COMPLETE_NO_FEASIBLE_HARDWARE')
            self.assertIsNone(summary['hardware_lock']['candidate_id'])
            self.assertIsNone(summary['route_a']['delta_m_ASE'])

    def test_publication_map_and_csv_export_use_temporary_v2_outputs(self):
        from Nastran.ch5_rt_ase.ch5_v2_report import make_map, write_csv
        parent = V2_OUTPUT / 'results_analysis'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            out = Path(temporary)
            rows = [self.record(f'D3_{i:02d}', bare_mass_kg=30000 + i * 100, J_S_D=.4 + .02 * i,
                                x_w_m=v2.STATIONS[(i - 1) % 4], f1_Hz=8. + i / 10, K_A=1. + i / 100,
                                nominal_feasible_count=i % 6) for i in range(1, 13)]
            make_map(out, rows, rows[:2])
            self.assertGreater((out / 'Hardware_ASE_Evolution_Map.png').stat().st_size, 10000)
            self.assertTrue((out / 'Hardware_ASE_Evolution_Map.pdf').read_bytes().startswith(b'%PDF'))
            write_csv(out / 'metrics.csv', [dict(id='D3_01', gates=['stress'], J_S_D=None)])
            text = (out / 'metrics.csv').read_text(encoding='utf-8-sig')
            self.assertIn('D3_01', text)
            self.assertIn('stress', text)


if __name__ == '__main__':
    unittest.main()
