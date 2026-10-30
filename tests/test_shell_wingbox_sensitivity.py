import csv
import io
from contextlib import ExitStack, redirect_stdout
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF
from shapely.geometry import Polygon

from Nastran.aerodynamic_twist import (chord_rotation, cut_stencil, extract_twist,
    fit_rigid_pose, interpolate, prepare_sections, twist_metrics)
from Nastran.shell_overlap_repair import RIB, coalesce_new_vertices, repair_overlaps, triangle_xyz
from Nastran.shell_wingbox_sensitivity import (identify_physical_rigid_modes, modal_scaling,
    prepare_modal_input, refresh_twist_analysis, scale_moduli, solve_modal)


def wall_model():
    model = BDF(debug=False)
    model.add_mat1(1, 70e9, 70e9/(2*1.33), .33, rho=2700.)
    model.add_pshell(1, 1, .004, mid2=1, mid3=1)
    points = [[0., 0., 0.], [1., 0., 0.], [0., 0., 1.],
              [.2, 0., .2], [1.2, 0., .2], [.2, 0., 1.2]]
    for i, p in enumerate(points, 1):
        model.add_grid(i, p)
    model.add_ctria3(1, 1, [1, 2, 3])
    model.add_ctria3(2, 1, [4, 5, 6])
    return model, {1: (RIB, ['l_wing']), 2: ('internal_wing_spar_web', ['l_wing', 'l_m_wing'])}


class LocalRepairTests(unittest.TestCase):
    def test_union_not_whole_triangle_deletion(self):
        original, roles = wall_model()
        expected = Polygon(triangle_xyz(original, original.elements[1])[:, [0, 2]]).union(
            Polygon(triangle_xyz(original, original.elements[2])[:, [0, 2]]))
        current, labels, rows, patches = repair_overlaps(original, roles, [(1, 2)])
        polys = [Polygon(triangle_xyz(current, e)[:, [0, 2]]) for e in current.elements.values()]
        self.assertAlmostEqual(sum(p.area for p in polys), expected.area, places=9)
        for i, a in enumerate(polys):
            for b in polys[i+1:]:
                self.assertLess(a.intersection(b).area, 1e-10)
        self.assertEqual(set(current.elements), set(labels))
        self.assertTrue(all(current.properties[e.pid].t == .004 for e in current.elements.values()))
        self.assertEqual(rows[0]['status'], 'SINGLE_LAYER_REMESHED')
        self.assertGreater(patches[0]['projected_duplicate_area_m2'], 0.)
        self.assertEqual(len(original.elements), 2)

    def test_genuinely_intersecting_wall_retained(self):
        original, roles = wall_model()
        for n, p in [(7, [0., -.2, 0.]), (8, [0., .2, 0.]), (9, [0., 0., .8])]:
            original.add_grid(n, p)
        original.add_ctria3(3, 1, [7, 8, 9])
        roles[3] = ('internal_wing_spar_web', ['l_wing'])
        current, _, _, _ = repair_overlaps(original, roles, [(1, 2)])
        self.assertEqual(current.elements[3].node_ids, [7, 8, 9])
        np.testing.assert_array_equal(current.nodes[7].xyz, original.nodes[7].xyz)

    def test_near_coplanar_same_wall_attached(self):
        original, roles = wall_model()
        for n in (4, 5, 6):
            original.nodes[n].xyz[1] = .001
        current, _, _, _ = repair_overlaps(original, roles, [(1, 2)])
        for e in current.elements.values():
            self.assertGreater(np.linalg.norm(np.cross(*np.diff(triangle_xyz(current, e), axis=0))), 0.)

    def test_different_thickness_not_silently_collapsed(self):
        original, roles = wall_model()
        original.add_pshell(2, 1, .006)
        original.elements[2].pid = 2
        with self.assertRaisesRegex(ValueError, 'different thicknesses'):
            repair_overlaps(original, roles, [(1, 2)])

    def test_interpolation_reference_and_supports_retained(self):
        original, roles = wall_model()
        original.add_rbe3(100, 4, '123', [1.], ['123'], [[1, 2, 3]])
        current, _, _, _ = repair_overlaps(original, roles, [(1, 2)])
        self.assertEqual(current.rigid_elements[100].refgrid, 4)
        self.assertEqual(current.rigid_elements[100].Gijs, [[1, 2, 3]])
        used = {n for e in current.elements.values() for n in e.node_ids}
        self.assertTrue({1, 2, 3, 4}.issubset(used))

    def test_only_generated_micron_sliver_vertices_coalesced(self):
        model = BDF(debug=False)
        for n, p in enumerate([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.],
                               [.5, 0., .5], [.500001, 0., .5]], 1):
            model.add_grid(n, p)
        for eid, ns in enumerate([[1, 4, 3], [4, 5, 3], [1, 2, 5]], 1):
            model.add_ctria3(eid, 1, ns)
        roles = {eid: (RIB, ['l_wing']) for eid in model.elements}
        original = {n: model.nodes[n].xyz.copy() for n in (1, 2, 3)}
        aliases = coalesce_new_vertices(model, roles, set(original))
        self.assertEqual(aliases, {5: 4})
        self.assertNotIn(2, model.elements)
        self.assertEqual(set(roles), set(model.elements))
        for n, xyz in original.items():
            np.testing.assert_array_equal(model.nodes[n].xyz, xyz)


class MaterialAndModalTests(unittest.TestCase):
    def test_all_mat1_e_and_g_scaled_density_fixed(self):
        original, _ = wall_model()
        original.add_mat1(2, 40e9, 16e9, .25, rho=1800.)
        for ratio in (.5, .75, 1., 1.25):
            model = scale_moduli(original, ratio)
            for mid in original.materials:
                a, b = original.materials[mid], model.materials[mid]
                self.assertAlmostEqual(b.e/(ratio*a.e), 1., places=13)
                self.assertAlmostEqual(b.g/(ratio*a.g), 1., places=13)
                self.assertEqual((b.nu, b.rho), (a.nu, a.rho))
            self.assertEqual(model.properties[1].t, original.properties[1].t)
        self.assertEqual(original.materials[1].e, 70e9)
        with self.assertRaises(ValueError):
            scale_moduli(original, -1.)

    def test_material_mass_and_cg_do_not_change_with_e(self):
        from Nastran.structure_sections import _model_mass
        original, _ = wall_model()
        baseline = _model_mass(original)
        for ratio in (.5, .75, 1.25):
            current = _model_mass(scale_moduli(original, ratio))
            self.assertAlmostEqual(current['mass_kg'], baseline['mass_kg'], places=10)
            np.testing.assert_allclose(current['cg_m'], baseline['cg_m'], atol=1e-12)
            np.testing.assert_allclose(current['inertia_cg_kg_m2'], baseline['inertia_cg_kg_m2'], atol=1e-12)

    def test_sorted_modes_and_sqrt_scaling_no_mac(self):
        rows = [dict(variant=v, classification='ELASTIC', mode=m, frequency_hz=f*np.sqrt(r))
                for v, r in [('E_1p00', 1.), ('E_0p50', .5)] for m, f in [(9, 5.), (7, 2.)]]
        modal_scaling(rows)
        self.assertTrue(all(abs(r['scaling_relative_error']) < 1e-14 for r in rows))
        self.assertEqual(next(r for r in rows if r['variant'] == 'E_0p50' and r['mode'] == 7)['elastic_order'], 1)

    def test_rigid_printed_frequency_offset_identified_by_shape(self):
        rows = [dict(mode=i+1, eigenvalue=-.0003237 if i == 0 else 0.,
                     frequency_hz=.00286 if i == 0 else .0001,
                     classification='NEGATIVE_ELASTIC_EIGENVALUE' if i == 0 else 'RIGID_BODY') for i in range(6)]
        rows += [dict(mode=i+7, eigenvalue=3000.+i, frequency_hz=8.7+i, classification='ELASTIC') for i in range(44)]
        result = identify_physical_rigid_modes(rows, [1e-8]*6+[.9]*44, np.eye(50))
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(rows[0]['classification'], 'RIGID_BODY')
        self.assertEqual(rows[0]['eigenvalue'], -.0003237)
        self.assertTrue(rows[0]['rigid_frequency_exceeds_legacy_cutoff'])
        rows[6].update(eigenvalue=-3000., classification='NEGATIVE_ELASTIC_EIGENVALUE')
        self.assertEqual(identify_physical_rigid_modes(rows, [1e-8]*6+[.9]*44, np.eye(50))['status'], 'MODAL_ANOMALIES')

    def test_extra_rigid_shape_does_not_pass_six_mode_check(self):
        rows = [dict(mode=i+1, frequency_hz=.001, classification='RIGID_BODY') for i in range(7)]
        rows += [dict(mode=i+8, frequency_hz=10.+i, classification='ELASTIC') for i in range(44)]
        self.assertEqual(identify_physical_rigid_modes(rows, [1e-8]*7+[.9]*44, np.eye(51))['status'], 'MODAL_ANOMALIES')


class TwistTests(unittest.TestCase):
    def test_positive_incidence_and_pure_heave(self):
        p = np.array([[0., 2., 0.], [2., 2., 0.]])
        angle = .01
        rotation = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.], [-np.sin(angle), 0., np.cos(angle)]])
        value, length = chord_rotation(p, p@rotation.T)
        self.assertAlmostEqual(value, angle)
        self.assertEqual(length, 2.)
        self.assertAlmostEqual(chord_rotation(p, p+[0., 0., .04])[0], 0.)

    def test_rigid_root_pose_removal(self):
        p = np.array([[0., 2., -.1], [1., 2., -.1], [1., 2., .1], [0., 2., .1]])
        angle = .07
        rotation = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.], [-np.sin(angle), 0., np.cos(angle)]])
        displaced = p@rotation.T+[.1, .2, .3]
        a, b, r, residual = fit_rigid_pose(p, displaced)
        np.testing.assert_allclose((displaced-b)@r+a, p, atol=1e-12)
        self.assertLess(residual, 1e-12)

    def test_linear_interpolation_and_missing_op2(self):
        model = BDF(debug=False)
        for n, p in enumerate([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [2., 2., .2]], 1):
            model.add_grid(n, p)
        model.add_ctria3(1, 6, [1, 2, 3]); model.add_ctria3(2, 6, [2, 4, 3])
        stencil = cut_stencil(model, {6}, .7)
        translations = {n: np.array([0., 0., .02*node.xyz[0]+.03*node.xyz[1]]) for n, node in model.nodes.items()}
        actual = interpolate(stencil, translations)
        np.testing.assert_allclose(actual[:, 2], .02*stencil['xyz'][:, 0]+.03*.7)
        section = dict(side='left', chord_definition='LOAD_BEARING_SURFACE', stencil=stencil, y_m=.7)
        table = SimpleNamespace(data=np.zeros((1, 1, 6)), node_gridtype=np.array([[1, 1]]))
        with self.assertRaisesRegex(ValueError, 'omits structural GRID'):
            extract_twist(model, table, [section], variant='E_1p00', case='test')

    def test_nonfinite_or_multistate_op2_rejected(self):
        for data in (np.full((1, 2, 6), np.nan), np.zeros((2, 2, 6))):
            with self.assertRaises(ValueError):
                extract_twist(None, SimpleNamespace(data=data), [], variant='x', case='x')

    def test_finite_thickness_edges_use_upper_lower_midpoint(self):
        model = BDF(debug=False)
        points = [[0., 0., -.1], [2., 0., -.1], [0., 2., -.1], [2., 2., -.1],
                  [0., 0., .1], [2., 0., .1], [0., 2., .1], [2., 2., .1]]
        for n, p in enumerate(points, 1):
            model.add_grid(n, p)
        for eid, ns in enumerate([[1, 2, 3], [2, 4, 3], [5, 6, 7], [6, 8, 7]], 1):
            model.add_ctria3(eid, 6, ns)
        stencil = cut_stencil(model, {6}, .7)
        ends = np.array([stencil['xyz'][ids].mean(axis=0) for ids in stencil['end_groups']])
        np.testing.assert_allclose(ends, [[0., .7, 0.], [2., .7, 0.]])

    def test_tip_uses_unique_complete_inboard_section(self):
        model = BDF(debug=False)
        for n, p in enumerate([[0., -7.5, 0.], [1., -7.5, 0.], [0., -7.4, .1],
                               [0., 7.5, 0.], [1., 7.5, 0.], [0., 7.4, .1]], 1):
            model.add_grid(n, p)
        model.add_ctria3(1, 4, [1, 2, 3]); model.add_ctria3(2, 8, [4, 5, 6])
        measurements = {side: dict(sign=sign, root={'center': [0., sign*2., 0.]},
            geometric_tip_y_m=sign*7.5,
            stations=[{'center': [0., sign*value, 0.]} for value in (2., 7.5-1e-10, 7.5)])
            for side, sign in [('left', -1), ('right', 1)]}
        with patch('Nastran.aerodynamic_twist.cut_stencil', return_value={}):
            rows = prepare_sections(model, measurements)
        for side in ('left', 'right'):
            values = [r for r in rows if r['side'] == side and r['chord_definition'] == 'COMPLETE_WING_CHORD']
            positions = sorted(abs(r['y_m']) for r in values)
            self.assertTrue(all(b-a > 1e-6 for a, b in zip(positions, positions[1:])))
            self.assertAlmostEqual(positions[-1], 7.4999)
            self.assertEqual(sum(abs(abs(r['requested_y_m'])-7.5) < 1e-8 for r in values), 1)


class EntryTests(unittest.TestCase):
    def test_read_only_refresh_rejects_incomplete_native_cases(self):
        import json
        from config import ProjectConfig
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_shell_wingbox_stiffness_sensitivity.json')
            config.output_dir = directory
            target = Path(directory)/'results_analysis'
            target.mkdir()
            (target/'analysis_summary.json').write_text(json.dumps({'status': 'PREPARED_NOT_RUN', 'cases': {}}))
            with patch('Nastran.runner.run_nastran', side_effect=AssertionError('read-only refresh must never solve')) as solver:
                with self.assertRaisesRegex(ValueError, 'sixteen normally completed'):
                    refresh_twist_analysis(config)
            solver.assert_not_called()

    def test_modal_reuse_checks_inputs_and_preserves_output_scope(self):
        from config import ProjectConfig
        from Nastran.output_layout import output_entry
        model, _ = wall_model()
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_shell_wingbox_stiffness_sensitivity.json')
            config.output_dir = directory
            target = Path(directory)/'E_1p00/sol103'
            target.mkdir(parents=True)
            self.assertFalse(prepare_modal_input(target, model, False))
            for extension, text in [('f06', 'END OF JOB\n'), ('f04', 'normal\n'),
                                    ('log', 'Analysis complete 0\n'), ('op2', 'not a real OP2')]:
                (target/f'main_sol103.{extension}').write_text(text)

            @output_entry
            def compare(c):
                self.assertTrue(prepare_modal_input(target, model, True))
                return {'status': 'PREPARED_NOT_RUN'}

            compare(config)
            self.assertEqual(list(target.glob('.input_compare_*')), [])
            # File presence and matching input cannot bypass native mass / OP2 checks.
            with patch('Nastran.shell_wingbox_sensitivity._native_job', side_effect=AssertionError('no new solve expected')):
                with self.assertRaisesRegex(ValueError, 'weight table'):
                    solve_modal(config, model, target, 'E_1p00', True)
            changed = scale_moduli(model, .5)
            self.assertFalse(prepare_modal_input(target, changed, True))

    def test_dispatch_before_mesh_generation(self):
        from main import run_case_from_config
        from config import ProjectConfig
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_json('project_config_shell_wingbox_stiffness_sensitivity.json')
            config.output_dir = directory
            with patch('Nastran.shell_wingbox_sensitivity.run_sensitivity', return_value={'status': 'PREPARED_NOT_RUN'}) as entry:
                result = run_case_from_config(config, run_sol144=False)
            entry.assert_called_once_with(config, run_requested=False)
            self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
            self.assertTrue((Path(directory)/'results_analysis/analysis_summary.json').is_file())
            self.assertFalse((Path(directory)/'jobs').exists())


class WorkflowTests(unittest.TestCase):
    def test_native_trim_reader_rejects_missing_and_stale_outputs_without_solver(self):
        import os
        from Nastran.structure_trim import read_native_trim
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            config = SimpleNamespace()
            with patch('Nastran.structure_trim.trim_config', return_value=config), \
                 patch('Nastran.structure_trim.with_reference_origin', return_value=None), \
                 patch('Nastran.structure_trim.prepare_job') as prepare, \
                 patch('Nastran.structure_trim.run_nastran') as native:
                with self.assertRaisesRegex(ValueError, 'coverage'):
                    read_native_trim(config, None, 10., [0., 0., 0.], target)
                main = target/'main_sol144.bdf'
                main.write_text('SOL 144\nCEND\nBEGIN BULK\nENDDATA\n')
                for suffix in ('f06', 'f04', 'log', 'op2'):
                    (target/f'main_sol144.{suffix}').write_text('old native evidence')
                later = max(p.stat().st_mtime for p in target.iterdir())+10.
                os.utime(main, (later, later))
                with self.assertRaisesRegex(ValueError, 'predate'):
                    read_native_trim(config, None, 10., [0., 0., 0.], target)
                prepare.assert_not_called()
                native.assert_not_called()

    def workflow(self, directory, run, fail_variant=None):
        from config import ProjectConfig
        from Nastran.shell_wingbox_sensitivity import run_sensitivity
        model, roles = wall_model()
        config = ProjectConfig.from_json('project_config_shell_wingbox_stiffness_sensitivity.json')
        config.output_dir = directory
        candidates = Path(directory)/'candidates.csv'
        with candidates.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['first_eid', 'second_eid'])
            writer.writeheader(); writer.writerows([dict(first_eid=1, second_eid=2)]*9)
        config.shell_wingbox_stiffness_sensitivity = dict(overlap_candidates=str(candidates), caero_bundle='unused')
        events = []

        def modal(c, m, target, variant, run_requested):
            events.append((103, variant, run_requested))
            state = dict(status='PASS' if run_requested else 'PREPARED_NOT_RUN', solution=103,
                         directory=str(target), modal_check={'status': 'PASS'})
            row = dict(variant=variant, classification='ELASTIC', mode=7, frequency_hz=2.)
            return state, [row] if run_requested else [], None

        table = SimpleNamespace(isubcase=1, data=np.zeros((1, 3, 6)))

        def trim(*args, **kwargs):
            target = args[5]
            events.append((144, target.parent.name, target.name))
            if target.parent.name == fail_variant:
                raise ValueError('synthetic native failure')
            return dict(directory=str(target), displacements={1: table}, coefficients=[], loads=[], balance={}, elapsed_seconds=0.)

        def state(*args):
            variant, ratio, case = args[-3:]
            return dict(variant=variant, stiffness_ratio=ratio, case=case, status='NATIVE_COMPLETE')

        patches = [dict(projected_duplicate_area_m2=.01)]
        replacements = dict(source_data=(Path(directory)/'source.bdf', model, roles, {}, {}),
            repair_overlaps=(model, roles, [], patches), _connection_audit=[],
            _connection_rows_accepted=True, _model_mass=dict(mass_kg=10., cg_m=[0., 0., 0.]),
            prepare_sections=[], aerodynamic_meshes={7296: None, 29184: None}, plot_modes=[],
            extract_twist=[], comparison_rows=[dict(status='PASS')],
            derivative_contributions=[dict(variable='SUM', coefficient='CZ', status='PASS')])
        with ExitStack() as stack:
            for name, value in replacements.items():
                stack.enter_context(patch('Nastran.shell_wingbox_sensitivity.'+name, return_value=value))
            stack.enter_context(patch('Nastran.shell_wingbox_sensitivity.solve_modal', side_effect=modal))
            solver = stack.enter_context(patch('Nastran.shell_wingbox_sensitivity._solve_job', side_effect=trim))
            prepare = stack.enter_context(patch('Nastran.shell_wingbox_sensitivity.prepare_job'))
            stack.enter_context(patch('Nastran.shell_wingbox_sensitivity.summarize_trim', side_effect=state))
            stack.enter_context(patch('Nastran.shell_wingbox_sensitivity_results.plot_repairs'))
            stack.enter_context(patch('Nastran.shell_wingbox_sensitivity_results.publish'))
            stack.enter_context(patch('Nastran.wingbox_stiffness_results.near_coincident_shells',
                                      return_value={'near_coincident_shell_pair_count': 0}))
            native = stack.enter_context(patch('Nastran.runner.run_nastran', side_effect=AssertionError('test must not start Nastran')))
            with redirect_stdout(io.StringIO()):
                result = run_sensitivity(config, run_requested=run)
            native.assert_not_called()
        return result, events, solver.call_count, prepare.call_count

    def test_exact_four_modal_and_twelve_trim_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            result, events, solves, prepares = self.workflow(directory, True)
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual((solves, prepares), (12, 0))
            self.assertEqual(sum(e[0] == 103 for e in events), 4)
            for variant in ('E_0p50', 'E_0p75', 'E_1p00', 'E_1p25'):
                calls = [e for e in events if e[1] == variant]
                self.assertEqual(calls[0][0], 103)
                self.assertEqual({e[2] for e in calls[1:]}, {'mesh_7296', 'mesh_29184', 'tolerance_1e-9'})

    def test_preparation_never_runs_native_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            result, events, solves, prepares = self.workflow(directory, False)
            self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
            self.assertEqual((solves, prepares), (0, 12))
            self.assertTrue(all(e[0] == 103 and e[2] is False for e in events))

    def test_failed_variant_not_reported_as_pass_other_variants_continue(self):
        with tempfile.TemporaryDirectory() as directory:
            result, events, solves, _ = self.workflow(directory, True, fail_variant='E_0p50')
            self.assertEqual(result['status'], 'PARTIAL_OR_FAILED')
            self.assertEqual(result['sensitivity_cases']['E_0p50']['status'], 'FAIL')
            self.assertEqual(result['sensitivity_cases']['E_1p25']['status'], 'PASS')
            self.assertEqual(solves, 10)
            self.assertEqual(result['jobs']['E_0p50/mesh_7296']['status'], 'FAIL')


class ResultTests(unittest.TestCase):
    def test_failed_trim_variant_is_excluded_from_comparison_curves(self):
        from Nastran.shell_wingbox_sensitivity_results import plot_results
        common = dict(case='tolerance_1e-9', elev_deg=-13., normal_load_factor=.48,
            max_native_translation_m=.04, left_max_relative_twist_deg=-.065,
            right_max_relative_twist_deg=-.06, elastic_total_CL=.148,
            elastic_increment_CL=-.0005)
        states = [dict(common, variant='E_0p50', stiffness_ratio=.5, status='MESH_NOT_CONVERGED'),
                  dict(common, variant='E_1p00', stiffness_ratio=1., status='PASS')]
        figures = []
        with patch('Nastran.shell_wingbox_sensitivity_results.save',
                   side_effect=lambda root, fig, name: figures.append(fig)):
            plot_results(Path('.'), [], states, [], [])
        self.assertEqual(len(figures), 1)
        for axis in figures[0].axes:
            for line in axis.lines:
                np.testing.assert_array_equal(line.get_xdata(), [1.])
        import matplotlib.pyplot as plt
        plt.close(figures[0])


if __name__ == '__main__':
    unittest.main()
