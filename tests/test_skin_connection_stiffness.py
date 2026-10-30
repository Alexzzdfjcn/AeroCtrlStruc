import copy
from contextlib import nullcontext
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.skin_connection_stiffness import (SkinPatches, current_source,
    localize, patch_quality, subset_card, verify_inputs)
from Nastran.skin_connection_results import comparisons, energy_comparisons, region_responses
from Nastran.structure_sections import _model_mass
from Nastran.wingbox_stiffness import prepare_deck, run_stiffness


def patch_model():
    model = BDF(debug=False)
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    for pid in (1, 2):
        model.add_pshell(pid, 1, .004, mid2=1, mid3=1)
    for nid, xyz in enumerate([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.],
                              [-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.]], 1):
        model.add_grid(nid, xyz)
    model.add_grid(20, [.2, -.1, .4])
    for eid, pid, nodes in ((1, 1, [1,2,3]), (2, 1, [1,3,4]), (3, 2, [5,6,7]), (4, 2, [5,7,8])):
        model.add_ctria3(eid, pid, nodes)
    model.add_rbe3(100, 20, '123456', [1.], ['123'], [list(range(1, 9))])
    return model


def measurements(model):
    result = {}
    for side, sign in (('left', -1), ('right', 1)):
        stations = []
        for name, ids in (('root', [1,2,3,4]), ('interface', [5,6,7,8]), ('tip', [5,6,7,8])):
            xyz = np.array([model.nodes[n].xyz for n in ids])
            center = xyz.mean(axis=0); center[1] = sign*({'root': 0., 'interface': 1., 'tip': 2.}[name])
            stations.append(dict(name=name, nodes=ids, xyz=xyz, center=center))
        result[side] = dict(sign=sign, root=stations[0], tip=stations[-1], stations=stations,
            material_nodes={20}, geometric_tip_y_m=2., length_m=2.)
    return result


class SkinConnectionTest(unittest.TestCase):
    def config(self, root):
        c = ProjectConfig.from_json('project_config_sol101_current_skin_connection.json')
        c.config_path = root/'config.json'; c.output_dir = str(root/'diagnosis')
        return c

    def test_geometry_subset_preserves_surface_branches_weights_and_moments(self):
        model = patch_model(); original = copy.deepcopy(model)
        card = model.rigid_elements[100]; card.weights = [2.]
        original.rigid_elements[100].weights = [2.]
        rows = localize(model, SkinPatches(original), {}, set(), 'skin_connections_localized')
        kept = set(model.rigid_elements[100].Gijs[0])
        self.assertEqual(len(kept), 6)
        self.assertEqual(len(kept&{1,2,3,4}), 3)
        self.assertEqual(len(kept&{5,6,7,8}), 3)
        self.assertEqual(rows[0]['branch_count'], 2)
        self.assertEqual(model.rigid_elements[100].weights, [2.])
        self.assertEqual(verify_inputs(original, model, {100})['status'], 'PASS')
        self.assertEqual(patch_quality(model, model.rigid_elements[100])['rank'], 6)

    def test_missing_triangle_branch_and_fixture_are_preserved(self):
        model = patch_model(); model.rigid_elements[100].Gijs = [[1,2,3,4,5,6]]
        source = copy.deepcopy(model)
        rows = localize(model, SkinPatches(source), {}, set(), 'skin_connections_localized')
        self.assertTrue({5,6} <= set(model.rigid_elements[100].Gijs[0]))
        self.assertIn('NO_COMPLETE_TRIANGLE', rows[0]['reason'])
        model = patch_model(); before = model.rigid_elements[100].raw_fields()
        rows = localize(model, SkinPatches(model), {}, {20}, 'skin_connections_localized')
        self.assertEqual(model.rigid_elements[100].raw_fields(), before)
        self.assertEqual(rows[0]['reason'], 'FIXTURE_FRAME_PRESERVED')

    def test_node_and_triangle_order_do_not_change_the_selected_patch(self):
        a, b = patch_model(), patch_model()
        b.rigid_elements[100].Gijs[0].reverse()
        b.elements = dict(reversed(list(b.elements.items())))
        localize(a, SkinPatches(a), {}, set(), 'skin_connections_localized')
        localize(b, SkinPatches(b), {}, set(), 'skin_connections_localized')
        self.assertEqual(a.rigid_elements[100].Gijs, b.rigid_elements[100].Gijs)

    def test_rank_deficiency_changes_and_spc_conflicts_are_rejected(self):
        source = patch_model(); current = copy.deepcopy(source)
        current.rigid_elements[100] = subset_card(current.rigid_elements[100], {1,2})
        with self.assertRaisesRegex(ValueError, 'numerical check'):
            verify_inputs(source, current, {100})
        current = copy.deepcopy(source); current.properties[1].t *= 2
        with self.assertRaisesRegex(ValueError, 'identity failed'):
            verify_inputs(source, current, set())
        current = copy.deepcopy(source); current.add_spc1(1, '123', [20])
        with self.assertRaisesRegex(ValueError, 'SPC'):
            verify_inputs(source, current, set())

    def test_interface_scope_does_not_modify_other_connections(self):
        model = patch_model()
        model.nodes[20].xyz[1] = 3.
        rows = localize(model, SkinPatches(model), measurements(model), set(), 'wing_interface_localized')
        self.assertEqual(rows[0]['status'], 'PRESERVED')
        self.assertEqual(rows[0]['reason'], 'OUTSIDE_INTERFACE_SCOPE')

    def test_written_deck_preserves_material_and_contains_only_sol101(self):
        source = patch_model(); current = copy.deepcopy(source)
        localize(current, SkinPatches(source), {}, set(), 'skin_connections_localized')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            prepare_deck(p, current, [1,2,3,4], measurements(source), ['left','right'], scaling=True)
            written = BDF(debug=False); written.read_bdf(str(p/'structure.bdf'), punch=True, xref=False)
            self.assertEqual(verify_inputs(source, written, {100})['status'], 'PASS')
            text = (p/'main_sol101.bdf').read_text()
            self.assertIn('SOL 101', text); self.assertIn("INCLUDE 'structure.bdf'", text)
            self.assertEqual(text.count('SUBCASE '), 8)
            self.assertNotIn('SOL 144', text)

    def source_fixture(self, root):
        model = patch_model()
        model.add_pshell(13000010, 1, .004, mid2=1, mid3=1)
        for eid in range(1000, 1162):
            model.add_ctria3(eid, 13000010, [1,2,3])
        source = root/'source'; (source/'results_analysis').mkdir(parents=True)
        final = source/'mesh_7296'; final.mkdir()
        model.write_bdf(str(source/'structure.bdf'), size=16)
        (source/'constraints.bdf').write_text('$ source reference')
        for name, text in (('main_sol144.bdf', "INCLUDE '../structure.bdf'"),
                           ('main_sol144.f06', 'END OF JOB'), ('main_sol144.log', 'Analysis complete 0'),
                           ('main_sol144.op2', 'native fixture')):
            (final/name).write_text(text)
        summary = dict(numerical_status='PASS', adoption_status='ADOPTED', final_case='mesh_7296',
            final_directory=str(final), status='OUTSIDE_ELEVATOR_LIMIT', cases={'mesh_7296': {'status':'PASS'}},
            mass_properties=_model_mass(model), source_warning='SOURCE_RUN_COMPLETION_UNCONFIRMED')
        summary_path = source/'results_analysis/analysis_summary.json'
        summary_path.write_text(json.dumps(summary), encoding='utf-8')
        records = root/'records'; records.mkdir()
        (records/'roles.csv').write_text('element_id,sample_index,component,owner_components\n')
        (records/'sections.csv').write_text('eid,bdf_pid\n')
        (records/'repaired.csv').write_text('element_id,role,owner_components\n'+''.join(
            f'{eid},internal_wing_rib_panel,l_wing\n' for eid in range(1000,1162)))
        (records/'atlas.json').write_text(json.dumps({'sources':dict(role_records=str(records/'roles.csv'),
            section_records=str(records/'sections.csv'))}))
        c = self.config(root)
        c.sol101_shell_wingbox_stiffness.update(source_summary=str(summary_path), source_structure=str(source/'structure.bdf'),
            atlas_summary=str(records/'atlas.json'), repaired_roles=str(records/'repaired.csv'))
        return c, summary_path

    def test_current_source_accepts_limit_status_and_merges_162_real_roles(self):
        with tempfile.TemporaryDirectory() as d:
            c, summary_path = self.source_fixture(Path(d))
            with patch('Nastran.skin_connection_stiffness.read_measurements', return_value={}):
                model, roles, _, _, records = current_source(c)
            self.assertEqual(records['repaired_role_count'], 162)
            self.assertEqual(records['source_status'], 'OUTSIDE_ELEVATOR_LIMIT')
            self.assertTrue(set(range(1000,1162)) <= roles.keys())
            summary = json.loads(summary_path.read_text()); summary['numerical_status'] = 'FAIL'
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'native numerical'):
                current_source(c)

    def test_missing_native_completion_and_output_overlap_stop_without_solver(self):
        with tempfile.TemporaryDirectory() as d:
            c, summary_path = self.source_fixture(Path(d))
            source = summary_path.parent.parent
            (source/'mesh_7296/main_sol144.f06').write_text('incomplete')
            with self.assertRaisesRegex(ValueError, 'completion'):
                current_source(c)
            original = summary_path.read_bytes(); c.output_dir = str(source)
            with patch('Nastran.skin_connection_stiffness.native_job', side_effect=AssertionError('solver called')):
                with self.assertRaisesRegex(ValueError, 'independent'):
                    run_stiffness(c, run_requested=True)
            self.assertEqual(summary_path.read_bytes(), original)

    def test_failed_source_removes_only_managed_reports(self):
        with tempfile.TemporaryDirectory() as d:
            c = self.config(Path(d)); p = Path(c.output_dir)/'results_analysis'; p.mkdir(parents=True)
            (p/'stiffness_comparison.csv').write_text('stale PASS')
            (p/'user_note.txt').write_text('keep')
            with patch('Nastran.skin_connection_stiffness.current_source', side_effect=ValueError('missing source')):
                with self.assertRaisesRegex(ValueError, 'missing source'):
                    run_stiffness(c, run_requested=True)
            self.assertFalse((p/'stiffness_comparison.csv').exists())
            self.assertTrue((p/'user_note.txt').exists())
            self.assertEqual(json.loads((p/'analysis_summary.json').read_text())['status'], 'FAIL')

    def test_comparison_retains_sign_and_does_not_treat_failures_as_accepted(self):
        rows = [dict(variant='baseline', side='left', load_type='torsion', load_factor=1.,
                     GJ_app_Nm2=100., raw_tip_z_m=0.),
                dict(variant='skin_connections_localized', side='left', load_type='torsion', load_factor=1.,
                     GJ_app_Nm2=110., raw_tip_z_m=1e-9)]
        values = comparisons(rows, False)
        gj = next(v for v in values if v['quantity'] == 'GJ_app_Nm2')
        self.assertAlmostEqual(gj['relative_change'], .1)
        self.assertEqual(gj['status'], 'NOT_ACCEPTED')
        self.assertEqual(next(v for v in values if v['quantity'] == 'raw_tip_z_m')['relative_change'], '')
        for row in rows:
            row['EI_app_Nm2'] = ''
        self.assertFalse(any(v['quantity'] == 'EI_app_Nm2' for v in comparisons(rows, False)))

    def test_region_response_uses_common_native_grid_order_and_translation_units(self):
        model = patch_model(); ids = np.array(sorted(model.nodes))
        before = np.zeros((len(ids), 3)); after = before.copy(); after[:, 2] = .002
        key = ('left', 'vertical', 1.)
        with patch.dict('Nastran.skin_connection_results.SKIN_PIDS', {'elev':1, 'fuselage':2}, clear=True):
            values = region_responses(model, {key:(ids, before)}, {key:(ids, after)}, 'skin_connections_localized')
            self.assertEqual(len(values), 2)
            self.assertAlmostEqual(values[0]['difference_rms_m'], .002)
            self.assertEqual(values[0]['difference_rms_relative'], '')
            with self.assertRaisesRegex(ValueError, 'GRID order'):
                region_responses(model, {key:(ids, before)}, {key:(ids[::-1], after)}, 'skin_connections_localized')

    def test_energy_comparison_matches_load_identity_instead_of_subcase_number(self):
        rows = [dict(variant='baseline', subcase=5, side='right', load_type='vertical', load_factor=1.),
                dict(variant='skin_connections_localized', subcase=3, side='right', load_type='vertical', load_factor=1.)]
        energies = [dict(variant='baseline', subcase=5, group='skin_PID_10', strain_energy_J=.2, fraction_of_native_total=.5),
                    dict(variant='skin_connections_localized', subcase=3, group='skin_PID_10', strain_energy_J=.18, fraction_of_native_total=.6)]
        result = energy_comparisons(rows, energies, True)[0]
        self.assertAlmostEqual(result['energy_relative_change'], -.1)
        self.assertAlmostEqual(result['fraction_change'], .1)
        self.assertEqual(result['status'], 'NUMERICALLY_ACCEPTED')

    def test_config_dispatch_avoids_generic_model_generation(self):
        import main
        with tempfile.TemporaryDirectory() as d:
            c = self.config(Path(d))
            with patch('Nastran.skin_connection_stiffness.run_comparison', return_value={'status':'PREPARED_NOT_RUN'}) as run:
                with patch.object(main, '_load_input_datasets', side_effect=AssertionError('generic generation')):
                    main.run_case_from_config(c, run_sol144=False)
            run.assert_called_once_with(c, run_requested=False)

    def workflow(self, root, run_requested, failure=False, render_report=False):
        model = patch_model(); c = self.config(root); mass = _model_mass(model)
        sources = {k: str(root/'source'/k) for k in ('source_structure', 'source_summary', 'role_records',
            'section_records', 'repaired_roles', 'adopted_flight_directory')}
        sources.update(repaired_role_count=162, source_status='OUTSIDE_ELEVATOR_LIMIT')
        fixture = dict(frame_x_m=999., frame_nodes=0, skin_patch_nodes=4)
        def fake_read(variant, case, roles, measured):
            rows = [dict(variant=variant, subcase=v['subcase'], side=v['side'], load_type=v['kind'],
                load_factor=v['factor'], status='PASS', raw_tip_z_m=.01, relative_tip_z_m=.01,
                raw_tip_twist_rad=.001, relative_tip_twist_rad=.001, native_strain_energy_J=5., external_half_work_J=5.,
                force_balance_relative=1e-8, moment_balance_relative=1e-8, work_energy_relative=1e-8,
                reciprocity_relative=1e-8, linearity_relative=0.) for v in case['loads']]
            for row in rows:
                row['EI_app_Nm2' if row['load_type'] == 'vertical' else 'GJ_app_Nm2'] = 1e6
            return rows, [], [], [dict(status='BALANCED')], {}, []
        with patch('Nastran.skin_connection_stiffness.current_source', return_value=(model, {}, measurements(model), mass, sources)):
            with patch('Nastran.skin_connection_stiffness.assembly_fixture', return_value=([1,2,3,4], fixture)):
                with patch('Nastran.skin_connection_stiffness.native_job',
                           side_effect=ValueError('native failure') if failure else None,
                           return_value=dict(status='NATIVE_COMPLETE', solution=101)) as native:
                    with patch('Nastran.skin_connection_stiffness.native_mass_properties_f06', return_value=mass):
                        with patch('Nastran.wingbox_stiffness_results.read_case', side_effect=fake_read) as read:
                            with patch('Nastran.skin_connection_results.region_responses', return_value=[]):
                                with (nullcontext() if render_report else patch('Nastran.skin_connection_results.publish')) as publish:
                                    with patch('Nastran.skin_connection_results.figures'):
                                        result = run_stiffness(c, run_requested=run_requested)
        return result, native, read, publish

    def test_three_mocked_sol101_jobs_have_16_subcases_and_preserve_history(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); old = root/'diagnosis'/'historical'; old.mkdir(parents=True)
            (old/'main_sol101.op2').write_bytes(b'old native data')
            before = (old/'main_sol101.op2').stat().st_mtime_ns
            result, native, read, _ = self.workflow(root, True)
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual(native.call_count, 3); self.assertEqual(read.call_count, 3)
            self.assertEqual([j['subcases'] for j in result['jobs'].values()], [8,4,4])
            self.assertEqual(result['flight_model_adoption'], 'UNCHANGED')
            self.assertTrue(all(j['status'] == 'PASS' for j in result['jobs'].values()))
            self.assertEqual((old/'main_sol101.op2').stat().st_mtime_ns, before)
            self.assertEqual((old/'main_sol101.op2').read_bytes(), b'old native data')
            summary = json.loads((root/'diagnosis/results_analysis/analysis_summary.json').read_text())
            self.assertEqual(summary['conditions'], {'unit_system':'SI'})
            self.assertEqual(len(summary['cases']), 3)
            self.assertIn('原SOL144本次未重算', (root/'diagnosis/任务说明.txt').read_text(encoding='utf-8'))

    def test_preparation_repeat_does_not_read_old_native_or_call_solver(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for _ in range(2):
                result, native, read, _ = self.workflow(root, False)
                self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
                native.assert_not_called(); read.assert_not_called()
            self.assertFalse(list((root/'diagnosis').glob('run_*')))
            self.assertEqual(len(list((root/'diagnosis').glob('*/main_sol101.bdf'))), 3)

    def test_failed_job_stops_later_jobs_and_never_publishes_pass(self):
        with tempfile.TemporaryDirectory() as d:
            result, native, read, publish = self.workflow(Path(d), True, True)
            self.assertEqual(result['status'], 'FAIL')
            self.assertEqual(result['jobs']['baseline']['status'], 'FAIL')
            self.assertEqual(native.call_count, 1); read.assert_not_called()
            self.assertEqual(publish.call_args.args[3]['status'], 'FAIL')
            self.assertIn('native failure', result['error'])

    def test_report_and_summary_use_the_same_current_comparison(self):
        with tempfile.TemporaryDirectory() as d:
            result, _, _, _ = self.workflow(Path(d), True, render_report=True)
            root = Path(d)/'diagnosis/results_analysis'
            report = (root/'connection_stiffness_report.md').read_text(encoding='utf-8')
            self.assertIn('本次状态：PASS', report)
            self.assertIn('不替换飞行模型', report)
            self.assertIn('EI变化0.000000%', report)
            self.assertTrue((root/'strain_energy_comparison.csv').is_file())
            summary = json.loads((root/'analysis_summary.json').read_text())
            self.assertEqual(summary['stiffness_checks']['response_changes'], result['stiffness_checks']['response_changes'])


if __name__ == '__main__':
    unittest.main()
