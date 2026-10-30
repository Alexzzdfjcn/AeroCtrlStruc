
from Nastran.output_layout import read_result_text
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.flutter_speed import (SCAN_TYPES, SOUND_SPEED, add_variations, cache_key_scale,
    crossing_brackets, extend_k, flight_point, refine_crossing, resolved_sign,
    root_tolerance, track_speeds, write_speed_deck, write_outputs, align_basis, scan_variant,
    read_native_basis, run_speed_search, verify_crossing_samples, native_mass, INCLUDES)
from Nastran.flutter_search import read_f06_roots, read_pk_modal_vectors_f06
from Nastran.flutter_gj import calibrate_target, membrane_angle, section_motion, static_deck, wing_shape_indices


def root(speed, growth=-1., frequency=10., shape=(1., 0.), branch=1):
    omega = 2*math.pi*frequency
    return root_tolerance(dict(velocity_m_s=speed, eigenvalue_real=growth, eigenvalue_imag=omega,
        frequency_hz=frequency, nastran_damping_g=2*growth/omega if omega else None,
        root_type='oscillatory' if omega else 'real', raw_sigma=f'{growth:.7E}',
        raw_g=f'{2*growth/omega:.7E}' if omega else '',
        coefficients=np.array(shape, dtype=complex)/np.linalg.norm(shape), modal_modes=[7, 8],
        branch=branch, current_native_branch=branch, representative=True, matched_branch_id=branch,
        match_unique=True, scan_type=SCAN_TYPES[0], variant='baseline'))


class FlutterSpeedTests(unittest.TestCase):
    def test_fixed_density_distinct_mach_definitions(self):
        pk, pknl = [flight_point(.8*SOUND_SPEED, scan) for scan in SCAN_TYPES]
        self.assertEqual(.6, pk['mach']); self.assertAlmostEqual(.8, pknl['mach'])
        self.assertEqual(1., pk['density_ratio']); self.assertEqual(pk['dynamic_pressure_pa'], pknl['dynamic_pressure_pa'])
        self.assertAlmostEqual(.5*.52517*(.8*SOUND_SPEED)**2, pk['dynamic_pressure_pa'])

    def test_each_pknl_subcase_has_one_paired_triplet_and_exact_mkaero_mach(self):
        from pyNastran.bdf.bdf import read_bdf
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            points, scale = write_speed_deck(directory, SCAN_TYPES[1], [.4*SOUND_SPEED, .8*SOUND_SPEED],
                [1e-5, 2e-5, .1, 20.], 1e-6, export_gaf=False)
            model = read_bdf(str(directory/'flutter_parameters.bdf'), punch=True, xref=False, debug=False)
            self.assertEqual(2, len(model.flutters))
            for sid, point in points.items():
                card = model.flutters[25000+sid]
                self.assertEqual('PKNL', card.method)
                self.assertEqual(44, card.nvalue)
                for field in ('density', 'mach', 'reduced_freq_velocity'):
                    self.assertEqual(1, len(model.flfacts[getattr(card, field)].factors))
                self.assertAlmostEqual(-point['velocity_m_s'], model.flfacts[card.reduced_freq_velocity].factors[0])
            self.assertEqual({.4, .8}, {float(m) for c in model.mkaeros for m in c.machs})
            self.assertIn('TCUB', read_result_text(directory/'flutter_parameters.bdf'))
            self.assertLess(scale*20., 2**31)

    def test_op4_assignments_precede_executive_section(self):
        with tempfile.TemporaryDirectory() as folder:
            write_speed_deck(Path(folder), SCAN_TYPES[0], [184.8393], [1e-5, 2e-5, .1, 20.],
                             1e-6, export_gaf=True)
            text = read_result_text(Path(folder)/'main_sol145.bdf')
            self.assertLess(text.index('ASSIGN OUTPUT4'), text.index('SOL 145'))
            self.assertIn('SPUNIT', text)

    def test_k_extension_keeps_unique_safe_low_k_keys(self):
        ks = extend_k([1e-5, 2e-5, .1, 14.33452], 84.3, 8.338239, .1*SOUND_SPEED)
        scale = cache_key_scale(ks)
        keys = np.floor(np.asarray(ks)*scale+.5).astype(int)
        self.assertEqual(len(ks), len(set(keys))); self.assertLess(max(keys), 2**31-1)
        self.assertGreaterEqual(ks[-1], 1.25*math.pi*84.3*8.338239/(.1*SOUND_SPEED))

    def test_damping_formula_real_root_blank_and_neutral_tolerance(self):
        self.assertAlmostEqual(1/math.hypot(1., 20*math.pi), root(100)['zeta'])
        self.assertIsNone(root(100, 2., 0.)['zeta']); self.assertEqual(0, resolved_sign(root(100, 2., 0.)))
        self.assertEqual('NEAR_NEUTRAL', root(100, -1e-8)['stability_status'])
        self.assertEqual('UNSTABLE', root(100, 1.)['stability_status'])

    def test_native_numbers_and_frequency_exchange_do_not_define_branch(self):
        rows = [root(100, frequency=10, branch=1), root(100, frequency=11, shape=(0, 1), branch=2),
                root(200, frequency=10, shape=(0, 1), branch=1), root(200, frequency=11, shape=(1j, 0), branch=2)]
        tracked, missing = track_speeds(rows)
        self.assertFalse(missing)
        self.assertEqual(2, tracked[2]['matched_branch_id']); self.assertEqual(1, tracked[3]['matched_branch_id'])

    def test_near_multiple_subspace_cannot_publish_individual_crossing(self):
        rows = [root(100, shape=(1, 0)), root(100, shape=(0, 1), branch=2),
                root(200, 1., shape=(1, 1)), root(200, 1., shape=(1, -1), branch=2)]
        tracked, missing = track_speeds(rows)
        self.assertFalse(missing); self.assertFalse(tracked[2]['match_unique'])
        self.assertEqual('NEAR_MULTIPLE_SUBSPACE', tracked[2]['match_type'])
        self.assertTrue(all(c['status'] == 'UNRESOLVED_CROSSING' for c in crossing_brackets(tracked)))

    def test_near_zero_sign_change_and_real_root_are_not_flutter(self):
        self.assertEqual('UNRESOLVED_CROSSING', crossing_brackets([root(100, -1e-8), root(200, 1e-8)])[0]['status'])
        self.assertFalse(crossing_brackets([root(100, -1., 0.), root(200, 1., 0.)]))

    def test_exact_zero_sample_keeps_credible_outer_signs(self):
        candidates = crossing_brackets([root(100, -1.), root(150, 0.), root(200, 1.)])
        self.assertEqual(1, len(candidates)); self.assertEqual('RESOLVED_BRACKET', candidates[0]['status'])
        self.assertEqual(100, candidates[0]['lower']['velocity_m_s'])

    def test_normal_basis_signs_and_degenerate_rotation_are_aligned(self):
        common = np.random.default_rng(10).normal(size=(200, 44))
        transform = np.eye(44); transform[3, 3] = -1
        transform[:2, :2] = [[math.cos(.4), -math.sin(.4)], [math.sin(.4), math.cos(.4)]]
        actual, error = align_basis(common, common@transform)
        np.testing.assert_allclose(actual, transform, atol=1e-12); self.assertLess(error, 1e-12)

    def test_native_64_bit_binary_basis_and_corrupt_record_rejection(self):
        import struct
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'basis.op4'
            def record(data):
                return struct.pack('<i', len(data))+data+struct.pack('<i', len(data))
            data = b''
            for name in ('MHH', 'KHH', 'PHDH'):
                data += record(struct.pack('<4q16s', 44, 44, 6, 1, name.encode().ljust(16)))
                for column in range(1, 45):
                    values = np.eye(44)[:, column-1].astype('<f8').tobytes()
                    data += record(struct.pack('<3q', column, 1, 44)+values)
                data += record(struct.pack('<3q', 45, 1, 1)+struct.pack('<d', 1.))
            path.write_bytes(data)
            phi, mass, stiffness = read_native_basis(path)
            np.testing.assert_array_equal(phi, np.eye(44)); np.testing.assert_array_equal(mass, np.eye(44))
            path.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, 'Truncated or corrupt'):
                read_native_basis(path)

    def test_without_run_prepares_native_decks_and_blocks_solver_calls(self):
        config = ProjectConfig.from_json('project_config_sol145_flutter_speed.json')
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder); source = directory/'source'; source.mkdir()
            for name in INCLUDES: (source/name).write_text('$ frozen input\n')
            output = directory/'output'
            config.output_dir = str(output)
            audit = dict(inputs=[], k=[1e-5, 2e-5, .1, 20.], chord=8.338239, maximum_frequency=84.3)
            with patch('Nastran.flutter_speed.speed_paths', return_value=dict(source=source, output=output)), \
                 patch('Nastran.flutter_speed.source_audit', return_value=audit), \
                 patch('Nastran.flutter_speed.run_nastran', side_effect=AssertionError('solver called')), \
                 patch('Nastran.flutter_speed.plot_curves'):
                result = run_speed_search(config, run_requested=False)
            self.assertEqual('PREPARED_NOT_RUN', result['status'])
            self.assertEqual(2, len(list(output.glob('baseline/*/main_sol145.bdf'))))

    def test_read_existing_needs_scientific_outputs_not_hash_ledgers(self):
        from Nastran.flutter_speed import write_csv
        config = ProjectConfig.from_json('project_config_sol145_flutter_speed.json')
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            config.output_dir = str(output)
            metadata = output/'wing_sections.csv'
            metadata.write_text('existing sections')
            write_csv(output/'flutter_speed_summary.csv', [{'status': 'NO_FLUTTER_CROSSING_DETECTED'}])
            (output/'search_results.json').write_text('{"rows": [], "summaries": [], "criticals": []}')
            with patch('Nastran.flutter_speed.speed_paths', return_value=dict(source=output, output=output)),                  patch('Nastran.flutter_speed.source_audit', return_value=dict(inputs=[])),                  patch('Nastran.flutter_speed.run_nastran', side_effect=AssertionError('solver called')):
                result = run_speed_search(config, run_requested=False)
            self.assertEqual('READ_EXISTING_RESULTS', result['status'])
            self.assertEqual(metadata.read_text(), 'existing sections')
            self.assertFalse((output/'frozen_inputs_before.csv').exists())

    def test_unstable_lowest_point_calls_all_required_low_speed_extensions(self):
        from types import SimpleNamespace
        calls = []
        with tempfile.TemporaryDirectory() as folder, patch('Nastran.flutter_speed.write_outputs'):
            directory = Path(folder)
            def solve(scan, speeds, ks, epsilon=1e-5, label='scan', **kwargs):
                calls.extend(speeds)
                return [root(v, 1.) for v in speeds]
            jobs = SimpleNamespace(root=directory, chord=8.338239, solve=solve,
                modal=lambda: (directory, {i: dict(frequency_hz=10.) for i in range(1, 51)}))
            _, summary, critical = scan_variant(jobs, dict(k=[1e-5, 2e-5, .1, 20.]), 'baseline')
            for mach in (.3, .2, .1): self.assertIn(mach*SOUND_SPEED, calls)
            self.assertFalse(critical)
            self.assertTrue(all(s['lower_bound_status'] == 'UNSTABLE_AT_SEARCH_LOWER_BOUND' for s in summary))

    def test_variations_can_remove_previously_resolved_sign(self):
        a, b = root(100, -.1), root(100, .1)
        result = add_variations([a], [b])[0]
        self.assertEqual(0, resolved_sign(result)); self.assertAlmostEqual(.4, result['sigma_variation'])
        b.update(sigma_variation=1., g_variation=.1)
        inherited = add_variations([a], [b])[0]
        self.assertEqual(1., inherited['sigma_variation']); self.assertEqual(.1, inherited['g_variation'])

    def test_numerical_subspace_verification_keeps_individual_identity_unresolved(self):
        old = [root(100, -1., shape=(1, 0)), root(100, -1., shape=(0, 1), branch=2)]
        new = [root(100, 1., shape=(1, 1)), root(100, 1., shape=(1, -1), branch=2)]
        checked = add_variations(old, new)
        self.assertTrue(all(r['numerical_verification_identity'] == 'SUBSPACE_ONLY' for r in checked))
        tracked, _ = track_speeds(checked)
        self.assertTrue(all(not r['match_unique'] for r in tracked))
        self.assertTrue(all(r['sigma_variation'] == 4. for r in checked))

    def test_unresolved_candidate_still_calls_midpoint_dense_k_and_tighter_epsilon(self):
        calls = []
        def solve(speeds, ks, epsilon, label, physical):
            calls.append((speeds, ks, epsilon))
            return [root(v, (v-150)*1e-10) for v in speeds]
        checked = verify_crossing_samples(solve, [root(100, -5e-9), root(200, 5e-9)], [.1, 1.], 'test')
        self.assertEqual([150.], calls[0][0]); self.assertEqual([.1, .55, 1.], calls[1][1])
        self.assertEqual([1e-5, 1e-6, 1e-7], [c[2] for c in calls])
        self.assertTrue(all(c['status'] == 'UNRESOLVED_CROSSING' for c in crossing_brackets(track_speeds(checked)[0])))

    def test_native_weight_check_rejects_changed_mass(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'native.f06'
            path.write_text('MASS AXIS SYSTEM (S)\n X 7.900000E+04 0\n Y 7.900000E+04 0\n Z 7.900000E+04 0\n')
            np.testing.assert_array_equal(native_mass(path), [79000.]*3)
            path.write_text(read_result_text(path).replace('7.900000E+04', '7.800000E+04'))
            with self.assertRaisesRegex(ValueError, 'mass differs'):
                native_mass(path)

    def test_refinement_invokes_solver_and_preserves_native_residual(self):
        calls = []
        def solve(speeds, ks, epsilon, label, physical):
            calls.append((speeds, physical))
            return [root(v, (v-153.17)/100+1e-9) for v in speeds]
        candidate = crossing_brackets([root(100, -.5317), root(200, .4683)])[0]
        result = refine_crossing(solve, candidate, [.1, 1.], 1e-6, [], 'test')
        self.assertIsNotNone(result); self.assertTrue(calls[-1][1])
        self.assertLessEqual(result['upper']['velocity_m_s']-result['lower']['velocity_m_s'], .001*result['velocity_m_s'])
        self.assertNotEqual(0., result['root']['eigenvalue_real'])

    def test_unresolved_refinement_never_outputs_critical_value(self):
        candidate = crossing_brackets([root(100, -1.), root(200, 1.)])[0]
        result = refine_crossing(lambda speeds, *args: [root(v, 1e-9) for v in speeds], candidate, [.1, 1.], 1e-6, [], 'test')
        self.assertIsNone(result)

    def test_pknl_native_summary_and_modal_coordinates(self):
        text = (' SUBCASE 1\n EIGENVECTOR FROM THE PKNL METHOD\n'
                ' EIGENVALUE = -1.0000000E+00 6.2831853E+01 VELOCITY = 2.0000000E+02\n'
                ' EIGENVECTOR\n'
                ' 1.0000000E+00 0.0000000E+00\n'
                ' POINT = 1 METHOD = PKNL\n'
                ' KFREQ 1./KFREQ VELOCITY DAMPING FREQUENCY COMPLEX EIGENVALUE\n'
                ' 1.309790 0.763 1. .649 200. -3.1830989E-02 10. -1. 62.831853\n\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'native.f06'; path.write_text(text)
            self.assertEqual(1, len(read_f06_roots(path, .52517, method='PKNL')))
            vectors = read_pk_modal_vectors_f06(path)
            self.assertEqual(1, len(vectors)); self.assertEqual(1., vectors[0]['coordinates'][0])

    def test_early_dispatch_never_enters_legacy_model_build_or_cleanup(self):
        from main import run_case_from_config
        for solution in ('sol145_flutter_speed', 'sol145_flutter_sensitivity'):
            config = ProjectConfig.from_json('project_config_'+solution+'.json')
            with patch('Nastran.flutter_speed.run_speed_search', return_value={'status': 'OK'}) as call, \
                 patch('main._load_input_datasets', side_effect=AssertionError('legacy build')):
                self.assertEqual({'status': 'OK'}, run_case_from_config.__wrapped__(config, run_sol144=True))
                call.assert_called_once_with(config, run_requested=True)

    def test_no_critical_rows_gives_header_only_csv(self):
        with tempfile.TemporaryDirectory() as folder, patch('Nastran.flutter_speed.plot_curves'):
            write_outputs(Path(folder), [], [dict(variant='baseline', scan_type=SCAN_TYPES[1],
                status='NO_FLUTTER_CROSSING_DETECTED', validation_status='PASS')], [], {})
            self.assertEqual(1, len(read_result_text(Path(folder)/'flutter_critical_mode.csv', encoding='utf-8-sig').splitlines()))

    def test_found_pknl_boundary_blocks_sensitivity_and_reports_both_scan_types(self):
        config = ProjectConfig.from_json('project_config_sol145_flutter_speed.json')
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            config.output_dir = str(directory)
            summaries = [dict(variant='baseline', scan_type=scan, validation_status='PASS',
                BASELINE_FLUTTER_FOUND=True, status='VERIFIED_ELASTIC_FLUTTER') for scan in SCAN_TYPES]
            with patch('Nastran.flutter_speed.speed_paths', return_value=dict(source=directory, output=directory)), \
                 patch('Nastran.flutter_speed.source_audit', return_value=dict(inputs=[], chord=8.338239)), \
                 patch('Nastran.flutter_speed.NativeJobs'), patch('Nastran.flutter_speed.pilot'), \
                 patch('Nastran.flutter_speed.scan_variant', return_value=([], summaries, [])), \
                 patch('Nastran.flutter_speed.write_outputs') as output, \
                 patch('Nastran.flutter_gj.run_sensitivity', side_effect=AssertionError('sensitivity should not run')):
                run_speed_search(config, run_requested=True)
            reported = output.call_args.args[2]
            skipped = [r for r in reported if r['variant'] == 'sensitivity']
            self.assertEqual(set(SCAN_TYPES), {r['scan_type'] for r in skipped})
            self.assertTrue(all(r['SENSITIVITY_FLUTTER_FOUND'] == 'NOT_RUN' for r in skipped))

    def test_actual_gj_calibration_and_bending_rejection(self):
        baseline = dict(l_gj=100., r_gj=100., l_bending=2., r_bending=2.)
        def evaluate(scale):
            return dict(l_gj=100*(.1+.9*scale), r_gj=100*(.1+.9*scale),
                        l_bending=2., r_bending=2.), Path('variant.bdf')
        result = calibrate_target(.5, evaluate, baseline)
        self.assertEqual('PASS', result['status']); self.assertLessEqual(abs(result['gj_ratio']/.5-1), .01)
        self.assertNotEqual(.5, result['shear_j_multiplier'])
        rejected = calibrate_target(.5, lambda scale: (dict(l_gj=100*scale, r_gj=100*scale,
            l_bending=3., r_bending=3.), Path('x')), baseline)
        self.assertEqual('GJ_TARGET_UNREACHABLE', rejected['status'])

    def test_section_fit_recovers_span_twist_and_removes_translation(self):
        xyz = np.array([[-1., 0, -.2], [-1., 0, .2], [1., 0, -.2], [1., 0, .2]])
        translation, rotation = np.array([1., 2., 3.]), np.array([.1, .2, .3])
        motion = section_motion(dict(xyz=xyz, center=xyz.mean(0)), translation+np.cross(rotation, xyz))
        np.testing.assert_allclose(motion[:3], translation); np.testing.assert_allclose(motion[3:], rotation)

    def test_shell_material_axis_is_the_projected_swept_wing_axis(self):
        from pyNastran.bdf.bdf import BDF
        model = BDF(debug=False)
        for nid, xyz in enumerate(([0, 0, 0], [1, 0, 0], [0, 1, 0]), 1): model.add_grid(nid, xyz)
        element = model.add_ctria3(1, 4, [1, 2, 3])
        span = np.array([.66, .75, .001])
        angle = math.radians(membrane_angle(model, element, span))
        actual = np.array([math.cos(angle), math.sin(angle), 0.])
        projected = np.r_[span[:2], 0.]; projected /= np.linalg.norm(projected)
        np.testing.assert_allclose(actual, projected)

    def test_static_loads_have_unit_resultants_about_the_reference_axis(self):
        from pyNastran.bdf.bdf import read_bdf
        axis = np.array([.66, .75, .001]); axis /= np.linalg.norm(axis)
        bending = np.array([0., 0., 1.])-axis[2]*axis; bending /= np.linalg.norm(bending)
        xyz = np.array([[-1., 0., -.2], [-1., 0., .2], [1., 0., -.2], [1., 0., .2]])
        tip = dict(nodes=[1, 2, 3, 4], xyz=xyz, center=xyz.mean(0))
        measurement = [dict(side='l', root=tip, tip=tip, axis=axis, bending_direction=bending)]
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder); static_deck(directory, measurement)
            bulk = read_bdf(str(directory/'static_parameters.bdf'), punch=True, xref=False, debug=False)
            for sid, wanted_force, wanted_moment in ((1, np.zeros(3), axis), (2, bending, np.zeros(3))):
                forces = np.array([f.mag*f.xyz for f in bulk.loads[sid]])
                positions = np.array([xyz[f.node-1] for f in bulk.loads[sid]])
                np.testing.assert_allclose(forces.sum(0), wanted_force, atol=1e-12)
                np.testing.assert_allclose(np.cross(positions, forces).sum(0), wanted_moment, atol=1e-12)

    def test_wing_shape_metrics_remove_whole_aircraft_rigid_motion(self):
        from types import SimpleNamespace
        axis = np.array([.66, .75, 0.]); axis /= np.linalg.norm(axis)
        bend = np.array([0., 0., 1.])
        root_xyz = np.array([[-1., 0., -.2], [-1., 0., .2], [1., 0., -.2], [1., 0., .2]])
        tip_xyz = root_xyz+7*axis
        xyz = np.vstack([root_xyz, tip_xyz])
        section = dict(axis=axis, bending_direction=bend,
            root=dict(nodes=list(range(1, 5)), xyz=root_xyz, center=root_xyz.mean(0)),
            tip=dict(nodes=list(range(5, 9)), xyz=tip_xyz, center=tip_xyz.mean(0)))
        motion = np.array([1., 2., 3.])+np.cross([.1, .2, .3], xyz)
        projector = SimpleNamespace(dofs=[(n, c) for n in range(1, 9) for c in range(3)], matrix=motion.reshape(-1, 1))
        rigid = wing_shape_indices(projector, 0, [section])
        self.assertLess(rigid['torsion_tip_shape'], 1e-12); self.assertLess(rigid['bending_tip_shape'], 1e-12)
        motion[4:] += .01*bend+.02*np.cross(axis, tip_xyz-tip_xyz.mean(0))
        actual = wing_shape_indices(projector, 0, [section])
        self.assertAlmostEqual(.01, actual['bending_tip_shape'])
        self.assertGreater(actual['torsion_tip_shape'], .01)


if __name__ == '__main__':
    unittest.main()
