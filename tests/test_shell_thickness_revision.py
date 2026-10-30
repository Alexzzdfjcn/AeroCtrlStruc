import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran import shell_thickness_revision as revision
from Nastran.cbaero_hybrid_native import preserve_identical_inputs


def material_model():
    model = BDF(debug=False)
    model.punch = True
    for nid, xyz in enumerate(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.),
                               (0., 0., 1.), (1., 1., 0.)), 1):
        model.add_grid(nid, xyz)
    model.add_mat1(1, 70e9, 70e9/(2*1.33), .33, rho=2700.)
    for pid, t in ((2, .008), (3, .004), (20, .006)):
        model.add_pshell(pid, 1, t, mid2=1, mid3=1, z1=-t/2, z2=t/2)
    for eid, pid in enumerate((2, 3, 20, 20, 20), 1):
        model.add_ctria3(eid, pid, [1, 2, 3])
    model.add_pbeam(30, 1, [0.], ['YES'], [.001], [1e-6], [2e-6], [0.], [1e-6], [0.],
                    c1=[0.], c2=[0.], d1=[0.], d2=[0.], e1=[0.], e2=[0.], f1=[0.], f2=[0.])
    model.add_cbeam(6, 30, [1, 4], [0., 1., 0.], None, wa=[.1, 0., 0.], wb=[.1, 0., 0.])
    model.add_rbe3(100, 5, '123', [1.], ['123'], [[1, 2, 3]])
    roles = {3: ('internal_wing_spar_web', ('l_wing',)),
             4: ('internal_horizontal_tail_rib_panel', ('fuselage', 'l_tail')),
             5: ('internal_wing_root_carrythrough_web', ('fuselage',)),
             6: ('internal_wing_stringer', ('l_wing',))}
    return model, roles


def config_at(root):
    return ProjectConfig.from_dict(dict(analysis_solution='shell_thickness_revision',
        output_dir=str(root/'new'), unit_system='SI', sol144_aestol=1e-8,
        aepress_mach=4., rho_inf=.01801, v_inf=1207.2228, q_inf=13123.768934,
        trim_reference_frame='naca',
        trim_case_type='fixed_alpha_pitch_trim', trim_angle_of_attack_deg=10.,
        trim_variables=[dict(label='PITCH', value=0.), dict(label='URDD5', value=0.)],
        shell_thickness_revision=dict(source_result_dir='old', atlas_summary='atlas/results_analysis/analysis_summary.json',
            repaired_roles='repair/results_analysis/repaired_roles.csv', caero_bundle='aero/preparation/bundle.pkl',
            thickness_m=revision.TARGETS, flight_condition=revision.FLIGHT, normal_modes=50)),
        config_path=root/'config.json')


class ThicknessTests(unittest.TestCase):
    def test_exact_roles_shared_property_and_body_carrythrough_preserved(self):
        source, roles = material_model()
        revised, rows, counts = revision.revise_thickness(source, roles, revision.TARGETS)
        self.assertEqual(counts, {k: 1 for k in revision.TARGETS})
        self.assertEqual(revised.elements[5].pid, 20)
        self.assertEqual(revised.properties[20].t, .006)
        self.assertNotEqual(revised.elements[3].pid, revised.elements[4].pid)
        self.assertEqual(revised.properties[revised.elements[3].pid].t, .002)
        self.assertEqual(revised.properties[revised.elements[4].pid].t, .0012)
        self.assertEqual(source.elements[3].pid, 20)
        self.assertEqual(source.properties[2].t, .008)
        revision.check_revision(source, revised, roles, revision.TARGETS)
        self.assertEqual(sum(r['element_count'] for r in rows), 4)

    def test_round_trip_thickness_stress_offsets_material_beam_and_connections(self):
        source, roles = material_model()
        revised, _, _ = revision.revise_thickness(source, roles, revision.TARGETS)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'structure.bdf'
            revised.write_bdf(str(path), size=16)
            readback = revision.read_bulk(path)
            revision.check_revision(source, readback, roles, revision.TARGETS)
            self.assertEqual(str(source.elements[6]), str(readback.elements[6]))
            self.assertTrue(revision.same_fields(source.rigid_elements[100].raw_fields(), readback.rigid_elements[100].raw_fields()))

    def test_element_override_is_not_silently_overwritten(self):
        source, roles = material_model()
        source.elements[3].T1 = .003
        with self.assertRaisesRegex(ValueError, 'thickness override'):
            revision.revise_thickness(source, roles, revision.TARGETS)

    def test_node_and_beam_changes_are_rejected(self):
        source, roles = material_model()
        revised, _, _ = revision.revise_thickness(source, roles, revision.TARGETS)
        revised.elements[6].wa[0] = .2
        with self.assertRaisesRegex(ValueError, 'Non-thickness element'):
            revision.check_revision(source, revised, roles, revision.TARGETS)

    def test_missing_role_cannot_pass_group_coverage(self):
        from summarize_ma37_structure import group_elements
        source, roles = material_model()
        del roles[3]
        with self.assertRaisesRegex(ValueError, 'Missing component role'):
            group_elements(source, roles)

    def test_repaired_roles_complete_internal_coverage_and_conflict_rejected(self):
        source, roles = material_model()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'roles.csv'
            path.write_text('element_id,role,owner_components\n4,internal_horizontal_tail_rib_panel,fuselage l_tail\n', encoding='utf-8')
            incomplete = {k: v for k, v in roles.items() if k != 4}
            with patch('summarize_ma37_structure.load_labels', return_value=(incomplete, {})):
                completed, count = revision.merge_roles(source, Path('unused'), Path('unused'), path)
            self.assertEqual(count, 1)
            self.assertEqual(completed[4], roles[4])
            with patch('summarize_ma37_structure.load_labels', return_value=({4: ('wrong', ())}, {})):
                with self.assertRaisesRegex(ValueError, 'Conflicting repaired'):
                    revision.merge_roles(source, Path('unused'), Path('unused'), path)


class WorkflowTests(unittest.TestCase):
    def test_gui_display_deck_is_not_a_sol101_task(self):
        from Nastran.output_layout import output_entry
        from Nastran.shell_thickness_results import write_gui_geometry
        with tempfile.TemporaryDirectory() as temporary:
            config = config_at(Path(temporary))
            @output_entry
            def prepare(config):
                write_gui_geometry(config.output_dir_path)
                return dict(label=revision.LABEL, status='PREPARED_NOT_RUN')
            with patch.object(revision, 'run_nastran') as solver:
                prepare(config)
                solver.assert_not_called()
            description = (config.output_dir_path/'任务说明.txt').read_text(encoding='utf-8')
            self.assertNotIn('原生求解序列=SOL 101', description)
            self.assertNotIn('gui_geometry.f06', description)
            self.assertIn("INCLUDE 'structure.bdf'", (config.output_dir_path/'gui_geometry.bdf').read_text())
    def test_completed_source_accepts_limit_warning_but_rejects_numerical_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = config_at(root)
            options = revision.settings(config)
            model, roles = material_model()
            class CurrentSizeDict(dict):
                def __len__(self):
                    return 130798
            model.elements = CurrentSizeDict(model.elements)
            mass = revision._model_mass(model)
            source = root/'old'
            final = source/'mesh_7296'
            final.mkdir(parents=True)
            (source/'results_analysis').mkdir()
            for path in (source/'structure.bdf', source/'constraints.bdf', final/'main_sol144.bdf'):
                path.write_text('protected source input')
            (final/'main_sol144.op2').write_text('complete mock result')
            options['atlas_summary'].parent.mkdir(parents=True)
            options['atlas_summary'].write_text(json.dumps(dict(sources=dict(
                role_records=str(root/'role.csv'), section_records=str(root/'sections.csv')))))
            state = dict(status='OUTSIDE_ELEVATOR_LIMIT', numerical_status='PASS', adoption_status='ADOPTED',
                final_case='mesh_7296', final_directory=str(final),
                cases={'mesh_7296': dict(status='PASS')}, mass_properties=mass,
                reference_constraints=dict(supported_dofs=[(1, 3), (2, 3)]))
            path = source/'results_analysis/analysis_summary.json'
            path.write_text(json.dumps(state))
            with patch.object(revision, 'completed'), patch.object(revision, '_read_structure', return_value=model), \
                 patch.object(revision, 'merge_roles', return_value=(roles, 162)):
                result = revision.current_source(config, options)
            self.assertEqual(result[4]['source_status'], 'OUTSIDE_ELEVATOR_LIMIT')
            self.assertEqual(result[3], [(1, 3), (2, 3)])
            self.assertEqual((source/'structure.bdf').read_text(), 'protected source input')
            state['numerical_status'] = 'FAIL'
            path.write_text(json.dumps(state))
            with patch.object(revision, 'completed') as completed:
                with self.assertRaisesRegex(ValueError, 'numerically accepted'):
                    revision.current_source(config, options)
                completed.assert_not_called()

    def test_aero_round_trip_under_managed_output_preserves_current_cards(self):
        from Nastran.caero_model import (CaeroModel, CaeroPatch, CaeroControlSurface,
            _reference_coordinate, write_caero_aerodynamic_model, write_caero_trim)
        from Nastran.output_layout import output_entry
        from Nastran.structure_trim import trim_config
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = config_at(root)
            config.trim_control_surface = 'single_component'
            config.trim_reference_frame = 'naca'
            config.aestat_variables = [dict(id=5001+i, label=label)
                for i, label in enumerate(('ANGLEA', 'PITCH', 'URDD3', 'URDD5'))]
            local = trim_config(config, root/'new/mesh_7296', (1., 0., 0.))
            names = [n for n in revision.SKIN_PIDS if n != 'fuselage']
            metadata = CaeroModel(aeros_rcsid=1000, aeros_reference_values=(1., 2., 3.),
                fuselage_aerodynamics_enabled=False,
                coordinate_cards=[_reference_coordinate(1000, (0., 0., 0.), 'naca'),
                                  _reference_coordinate(2000, (0., 0., 0.), 'naca')])
            for i, name in enumerate(names):
                metadata.patches.append(CaeroPatch(name, 100+i, 24000001, (0., float(i), 0.),
                    (0., float(i+1), 0.), 1., 1., 1, 1, [100+i], 300+i, 400+i, 500+i, 1.))
                metadata.spline_structural_nodes[400+i] = [1, 2, 3]
                metadata.monitor_components[f'LOAD{i:03}'] = name
            metadata.controls = [CaeroControlSurface('ELEV', 6001, 'elev', '', 300, None,
                2000, None, pllim=-.5235987755982988, pulim=.5235987755982988)]
            geometry, control = root/'original_aero.bdf', root/'original_trim.bdf'
            write_caero_aerodynamic_model(metadata, None, local, geometry, include_component_monitors=False)
            write_caero_trim(metadata, local, control)
            original = geometry.read_bytes(), control.read_bytes()
            directory = root/'new/mesh_7296'
            directory.mkdir(parents=True)
            @output_entry
            def prepare(config):
                with patch.object(revision, 'aerodynamic_meshes', return_value={7296: metadata}) as loader:
                    revision.prepare_aero(local, {'caero_bundle': root/'metadata.pkl'},
                        SimpleNamespace(nodes={1: None, 2: None, 3: None}), (1., 0., 0.),
                        dict(aero_geometry=str(geometry), aero_controls=str(control)), directory)
                    self.assertEqual(loader.call_args.kwargs['counts'], (7296,))
                return dict(status='PREPARED_NOT_RUN')
            prepare(config)
            readback = revision.read_bulk(directory/'caero_trim.bdf')
            trim = next(iter(readback.trims.values()))
            self.assertEqual(trim.labels, ['ANGLEA', 'PITCH', 'URDD5'])
            self.assertAlmostEqual(trim.uxs[0], .17453292519943295, places=13)
            self.assertEqual(len(revision.read_bulk(directory/'caero_aerodynamic_model.bdf').monitor_points), 10)
            self.assertEqual(original, (geometry.read_bytes(), control.read_bytes()))
            self.assertFalse(list(directory.glob('.aero_check_*')))

    def test_fixed_flight_and_source_overlap_rejected_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = config_at(Path(temporary))
            revision.settings(config)
            config.rho_inf = .2
            with self.assertRaisesRegex(ValueError, 'Top-level flight'):
                revision.settings(config)
            config.rho_inf = .01801
            config.shell_thickness_revision['flight_condition'] = dict(revision.FLIGHT, altitude_m=10000.)
            with self.assertRaises(ValueError):
                config.validate()
            config.shell_thickness_revision['flight_condition'] = revision.FLIGHT
            config.output_dir = str(Path(temporary)/'old')
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                revision.run_revision(config)
            self.assertFalse((config.output_dir_path/'results_analysis').exists())

    def test_native_reuse_requires_freshness_and_revalidation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root/'main_sol103.bdf'
            input_path.write_text('deck')
            for suffix in ('f06', 'f04', 'log', 'op2'):
                (root/f'main_sol103.{suffix}').write_text('native')
            reader = SimpleNamespace(calls=0)
            def read():
                reader.calls += 1
                return 'accepted'
            state = {}
            with patch.object(revision, 'completed'), patch.object(revision, 'run_nastran') as solver:
                self.assertEqual(revision.solve_case(None, root, 103, [input_path], read, state), 'accepted')
                solver.assert_not_called()
            self.assertEqual(reader.calls, 1)
            self.assertTrue(state['reused_native'])
            input_path.write_text('changed deck')
            self.assertFalse(revision.fresh_native(root, 103, [input_path]))

    def test_invalid_native_is_not_reused_and_new_failure_stops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = {}
            with patch.object(revision, 'fresh_native', return_value=True), \
                 patch.object(revision, 'completed', side_effect=ValueError('bad native')), \
                 patch.object(revision, 'run_nastran', side_effect=RuntimeError('solver failed')) as solver:
                with self.assertRaisesRegex(RuntimeError, 'solver failed'):
                    revision.solve_case(None, root, 103, [], lambda: None, state)
            self.assertEqual(solver.call_count, 1)
            self.assertEqual(state['status'], 'FAIL')

    def workflow(self, temporary, run, modal_failure=False, trim_failure=False):
        root = Path(temporary)
        config = config_at(root)
        model, roles = material_model()
        mass = revision._model_mass(model)
        records = dict(source_structure=str(root/'old/structure.bdf'), role_records=str(root/'roles.csv'))
        def aero(config, options, model, cg, records, directory):
            for n in ('caero_aerodynamic_model.bdf', 'caero_trim.bdf'):
                (directory/n).write_text('$ prepared\n')
            return 'metadata'
        calls = []
        def solve(config, directory, solution, inputs, reader, state):
            calls.append(solution)
            if solution == 103 and modal_failure:
                state.update(status='FAIL', error='modal anomaly')
                raise ValueError('modal anomaly')
            state['status'] = 'PASS'
            if solution == 103:
                return dict(status='PASS'), [], None
            if trim_failure:
                failure = dict(check='static_aeroelastic_equation_residual', value=1.009912e-6,
                               limit=1e-6, status='FAIL')
                case = dict(trim={'ELEV': dict(value_deg='-18.')}, balance=dict(upward_force=np.bool_(True)), reference={}, checks=[failure])
                state.update(status='FAIL', native_completion_status='PASS')
                raise revision.TrimNumericalFailure(case, [failure])
            return dict(trim={'ELEV': dict(value_deg='35.')}, balance={}, reference={})
        with ExitStack() as stack:
            stack.enter_context(patch.object(revision, 'current_source', return_value=(model, roles, mass, [(1, 3), (2, 3)], records)))
            stack.enter_context(patch.object(revision, 'EXPECTED_COUNTS', {k: 1 for k in revision.TARGETS}))
            stack.enter_context(patch.object(revision, '_connection_rows_accepted', return_value=True))
            stack.enter_context(patch.object(revision, 'prepare_aero', side_effect=aero))
            stack.enter_context(patch.object(revision, 'write_mean_constraints', return_value=dict(status='PASS', constraint_rank=4)))
            stack.enter_context(patch.object(revision, 'solve_case', side_effect=solve))
            solver = stack.enter_context(patch.object(revision, 'run_nastran'))
            stack.enter_context(patch('Nastran.shell_thickness_results.publish_modes'))
            stack.enter_context(patch('Nastran.shell_thickness_results.publish_results'))
            summary = revision.run_revision(config, run_requested=run)
            solver.assert_not_called()
        return config, summary, calls

    def test_prepare_never_solves_shared_structure_and_no_refinement(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, summary, calls = self.workflow(temporary, False)
            self.assertEqual(calls, [])
            self.assertEqual(summary['status'], 'PREPARED_NOT_RUN')
            self.assertEqual(set(summary['jobs']), {'sol103', 'mesh_7296'})
            self.assertEqual(summary['final_case'], 'mesh_7296')
            for key in ('mesh_status', 'tolerance_status', 'modal_count_status'):
                self.assertEqual(summary[key], 'NOT_RUN')
            root = config.output_dir_path
            self.assertEqual(len(list(root.rglob('structure.bdf'))), 1)
            modal = (root/'sol103/main_sol103.bdf').read_text()
            self.assertIn("INCLUDE '../structure.bdf'", modal)
            self.assertNotIn('SPC', modal)
            self.assertNotIn('SUPORT', modal)
            trim = (root/'mesh_7296/main_sol144.bdf').read_text()
            self.assertIn("INCLUDE '../structure.bdf'", trim)
            self.assertNotIn("INCLUDE 'None'", trim)
            self.assertIn('MPC = 1', trim)

    def test_new_entry_dispatches_before_generic_generation_and_cleanup(self):
        from main import run_case_from_config
        with tempfile.TemporaryDirectory() as temporary:
            config = config_at(Path(temporary))
            with patch.object(revision, 'run_revision', return_value=dict(status='PREPARED_NOT_RUN')) as entry, \
                 patch('main._load_input_datasets', side_effect=AssertionError('old generator entered')):
                run_case_from_config(config)
            entry.assert_called_once_with(config, run_requested=False)

    def test_cli_failure_exit_is_separate_from_completed_elevator_limit(self):
        import main
        args = SimpleNamespace(config='unused', run=True, solution=None, postprocess_only=False)
        with patch.object(main, '_parse_args', return_value=args), patch.object(main, 'print_case_summary'), \
             patch.object(main, 'run_case', return_value=dict(label=revision.LABEL, numerical_status='FAIL')):
            with self.assertRaises(SystemExit) as result:
                main.main()
            self.assertEqual(result.exception.code, 2)
        with patch.object(main, '_parse_args', return_value=args), patch.object(main, 'print_case_summary'), \
             patch.object(main, 'run_case', return_value=dict(label=revision.LABEL,
                status='OUTSIDE_ELEVATOR_LIMIT', numerical_status='PASS')):
            main.main()

    def test_repeated_preparation_keeps_structure_deck_and_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            history = Path(temporary)/'old'
            history.mkdir()
            native = history/'main_sol144.op2'
            native.write_bytes(b'preserved history')
            config, _, _ = self.workflow(temporary, False)
            files = [config.output_dir_path/'structure.bdf', config.output_dir_path/'sol103/main_sol103.bdf']
            previous = [(p.read_bytes(), p.stat().st_mtime_ns) for p in [*files, native]]
            self.workflow(temporary, False)
            self.assertEqual(previous, [(p.read_bytes(), p.stat().st_mtime_ns) for p in [*files, native]])

    def test_modal_gate_blocks_trim_and_publishes_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, summary, calls = self.workflow(temporary, True, True)
            self.assertEqual(calls, [103])
            self.assertEqual(summary['numerical_status'], 'FAIL')
            self.assertEqual(summary['jobs']['mesh_7296']['status'], 'PREPARED_NOT_RUN')
            saved = json.loads((config.output_dir_path/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['adoption_status'], 'NOT_ADOPTED')
            self.assertIn('modal anomaly', saved['error'])

    def test_only_103_then_144_and_limit_separate_from_numerical_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, summary, calls = self.workflow(temporary, True)
            self.assertEqual(calls, [103, 144])
            self.assertEqual(summary['numerical_status'], 'PASS')
            self.assertEqual(summary['elevator_status'], 'OUTSIDE_ELEVATOR_LIMIT')

    def test_complete_native_with_failed_residual_is_diagnostic_and_not_adopted(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, summary, calls = self.workflow(temporary, True, trim_failure=True)
            self.assertEqual(calls, [103, 144])
            self.assertEqual(summary['modal_status'], 'PASS')
            self.assertEqual(summary['numerical_status'], 'FAIL')
            self.assertEqual(summary['adoption_status'], 'NOT_ADOPTED')
            self.assertIn('trim_state', summary)
            self.assertEqual(summary['jobs']['mesh_7296']['native_completion_status'], 'PASS')
            self.assertEqual(summary['failed_checks'][0]['value'], 1.009912e-6)
            saved = json.loads((config.output_dir_path/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
            self.assertTrue(saved['balance']['upward_force'])
            self.assertEqual(saved['failed_checks'][0]['value'], 1.009912e-6)

    def test_load_epsilon_and_requested_aestol_have_independent_status(self):
        from Nastran.trim_diagnostics import numerical_stability
        config = SimpleNamespace(sol144_aesmeth='ITER', sol144_aesmaxit=100,
            sol144_iter_parameter_override=True, sol144_aestol=1e-8, trim_control_surface='single_component')
        text = ('SUPPORTED BY THE SUPDOF PARAMETER: TZ, MY\n'
                'MA37 ITER SETTINGS: MAXIT 100 TOL1.000000E-08\n'
                'AT ITERATION 5 MAX. ERROR IS 5.376484E-10\n'
                '5 ITERATIONS USED FOR MATRIX AEP3 MAXIMUM LOAD EPSILON IS 1.009912E-06\n')
        _, checks, _ = numerical_stability(text, config)
        checks = {r['check']: r for r in checks}
        self.assertEqual(checks['static_aeroelastic_equation_residual']['status'], 'FAIL')
        self.assertEqual(checks['requested_iteration_tolerance']['status'], 'PASS')

    def test_preserving_identical_inputs_keeps_native_fresh(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'structure.bdf'
            path.write_text('same input')
            before = path.stat().st_mtime_ns
            with preserve_identical_inputs([path]):
                path.write_text('same input')
            self.assertEqual(path.stat().st_mtime_ns, before)


if __name__ == '__main__':
    unittest.main()
