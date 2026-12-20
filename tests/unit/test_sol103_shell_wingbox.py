
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.sol103_shell_wingbox import (REMOVED_ROLES, classify_modes, compare_modes,
    invariant_audit, mass_checks, rigid_residuals, run_screening, shape_diagnostics)
from Nastran.structure_native import _write_modal
from Nastran.structure_sections import prepare_structures
from tests.unit.test_structure_sections import cube_surface


class ShellWingboxTests(unittest.TestCase):
    def test_early_dispatch_and_run_flag(self):
        import main
        cfg = SimpleNamespace(analysis_solution='sol103_shell_wingbox')
        with patch('Nastran.sol103_shell_wingbox.run_screening', return_value={'status': 'PASS'}) as run:
            self.assertEqual('PASS', main.run_case_from_config.__wrapped__(cfg, run_sol144=True)['status'])
        run.assert_called_once_with(cfg, run_requested=True)

    def test_approved_config(self):
        from Nastran.structure_verification import validate_case
        cfg = ProjectConfig.from_json('project_config_sol103_shell_wingbox.json')
        validate_case(cfg)
        self.assertFalse(cfg.active_mass_case or cfg.mass_cases)
        self.assertEqual('free_free', cfg.sol103_boundary_mode)
        self.assertEqual(1., cfg.tail_skeleton_stiffness_factor)
        self.assertEqual(.014, cfg.component_thickness_map['l_tail'])

    def test_role_removal_preserves_shared_property_frame_tie(self):
        model, surface = cube_surface()
        for nid, point in ((100, [-.5, -.5, .9]), (101, [.5, -.5, .9]),
                           (102, [-.5, .5, .9]), (103, [.5, .5, .9])):
            model.add_grid(nid, point)
        model.add_pbeam(100, 1, [0., 1.], ['YES']*2, [.024]*2,
            [.0006]*2, [.00024]*2, [0.]*2, [.00084]*2)
        model.add_cbeam(100, 100, [100, 101], [0., 1., 0.], None)
        model.add_cbeam(101, 100, [102, 103], [0., 1., 0.], None)
        owners = {e: ('internal_wing_spar_web', ['elev']) for e in range(1, 13)}
        owners[100] = ('internal_horizontal_tail_root_carrythrough_cap', ['elev'])
        owners[101] = ('internal_horizontal_tail_root_carrythrough_frame_tie', ['elev'])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source'; (source/'diagnostics').mkdir(parents=True)
            (source/'diagnostics/structural_property_roles.csv').write_text(
                'pid,role\n100,internal_horizontal_tail_root_carrythrough_cap\n')
            cfg = {'structure_stiffness_verification': {'source_dir': str(source)}}
            with patch('Nastran.structure_sections._read_model', return_value=model), \
                 patch('Nastran.structure_sections._owners', return_value=owners), \
                 patch('Nastran.structure_sections._surface_groups', return_value={'elev': surface}), \
                 patch('Nastran.structure_sections._measurements', return_value=[]):
                result = prepare_structures(cfg, Path(tmp)/'new', remove_beam_roles=REMOVED_ROLES)
            from Nastran.structure_native import _read_model
            current = _read_model(result['rebuilt_bdf'])
            baseline = _read_model(result['baseline_bdf'])
            self.assertNotIn(100, current.elements)
            self.assertIn(101, current.elements)
            self.assertNotEqual(100, current.elements[101].pid)
            self.assertAlmostEqual(.008, current.properties[current.elements[101].pid].A[0])
            self.assertTrue(all(r['status'] == 'PASS' for r in invariant_audit(baseline, current, result['removed_members'], result['sections'])))
            self.assertIn(100, model.elements)
            self.assertEqual(100, model.elements[101].pid)

    def test_modal_deck_has_only_free_sol103(self):
        model, _ = cube_surface()
        with tempfile.TemporaryDirectory() as tmp:
            _write_modal(Path(tmp), model)
            deck = read_result_text(Path(tmp)/'main_sol103.bdf')
            bulk = read_result_text(Path(tmp)/'structure.bdf')
            self.assertIn('SOL 103', deck)
            self.assertNotIn('SPC =', deck)
            self.assertNotIn('NSM =', deck)
            self.assertNotIn('TRIM', bulk)
            self.assertIn('EIGRL', bulk)
            self.assertIn('MASS', bulk)

    def test_comparison_frequency_change_is_not_five_percent_gate(self):
        rows = [dict(baseline_mode=7, current_mode=9, baseline_frequency_hz=10.,
            current_frequency_hz=2., physical_translation_mac=.99, subspace_mac='',
            identity_status='INDIVIDUAL', relative_frequency_difference=.8, status='FAIL')]
        with patch('Nastran.sol103_shell_wingbox.physical_mode_comparison', return_value=rows):
            result = compare_modes(None, None)[0]
        self.assertEqual('MATCHED', result['status'])
        self.assertEqual(-8., result['frequency_change_hz'])

    def test_unmatched_and_subspace_have_no_individual_difference(self):
        for identity, mac, subspace in (('INDIVIDUAL', .5, ''), ('NEAR_MULTIPLE_SUBSPACE', .5, .99)):
            rows = [dict(baseline_frequency_hz=1., current_frequency_hz=2., identity_status=identity,
                         physical_translation_mac=mac, subspace_mac=subspace, status='FAIL')]
            with patch('Nastran.sol103_shell_wingbox.physical_mode_comparison', return_value=rows):
                result = compare_modes(None, None)[0]
            self.assertEqual('', result['frequency_change_hz'])

    def test_native_mass_discrepancy_fails(self):
        a = dict(mass_kg=100., cg_m=[1., 0., 0.], inertia_cg_kg_m2=np.eye(3))
        self.assertTrue(all(r['status'] == 'PASS' for r in mass_checks(a, a, 'new')))
        b = dict(a, mass_kg=110.)
        self.assertEqual('FAIL', mass_checks(a, b, 'new')[0]['status'])

    def test_rigid_fit_and_nonfinite_vectors(self):
        model, _ = cube_surface()
        xyz = np.array([model.nodes[n].xyz for n in sorted(model.nodes)])
        u = np.tile([1., 2., 3.], (8, 1))+np.cross([.01, .02, .03], xyz)
        data = np.zeros((1, 8, 6)); data[0, :, :3] = u
        table = SimpleNamespace(modes=[1], data=data, node_gridtype=np.array([[n,1] for n in range(1,9)]))
        residual, _ = rigid_residuals(model, table)
        self.assertLess(residual[0], 1e-12)
        table.data[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            rigid_residuals(model, table)

    def test_missing_op2_modes_cannot_pass(self):
        model, _ = cube_surface()
        table = SimpleNamespace(data=np.zeros((1,8,6)), modes=[1])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            classify_modes({1: {'frequency_hz': 0.}}, model, table, 'new', 'mock.f06')

    @staticmethod
    def physical_free_modes():
        xyz = np.random.default_rng(42).normal(size=(20, 3))
        xyz -= xyz.mean(axis=0)
        nodes = {n+1: SimpleNamespace(xyz=point, cp=0, cd=0) for n, point in enumerate(xyz)}
        rigid = np.zeros((20, 3, 6)); rigid[:, :, :3] = np.eye(3)
        for j in range(3):
            rigid[:, :, j+3] = np.cross(np.eye(3)[j], xyz)
        basis, _ = np.linalg.qr(rigid.reshape(60, 6), mode='complete')
        data = np.zeros((50, 20, 6)); data[:, :, :3] = basis[:, :50].T.reshape(50, 20, 3)
        f = np.r_[np.arange(1, 7)*1e-5, np.arange(1, 45)*.01]
        table = SimpleNamespace(modes=np.arange(1, 51), mode_cycles=f, data=data,
            node_gridtype=np.array([[n, 1] for n in nodes]))
        records = {i+1: dict(mode=i+1, frequency_hz=v, eigenvalue=(2*np.pi*v)**2,
                            generalized_mass=1.) for i, v in enumerate(f)}
        return SimpleNamespace(nodes=nodes), table, records

    def test_six_rigid_plus_forty_four_elastic_without_two_hz_limit(self):
        model, table, records = self.physical_free_modes()
        rows, check = classify_modes(records, model, table, 'new', 'mock.f06')
        self.assertEqual('PASS', check['status'])
        self.assertEqual({'RIGID_BODY': 6, 'ELASTIC': 44}, check['mode_counts'])
        self.assertEqual(.01, rows[6]['frequency_hz'])

    def test_extra_near_zero_shape_is_not_mistaken_for_rigid_mode(self):
        model, table, records = self.physical_free_modes()
        table.mode_cycles[6] = records[7]['frequency_hz'] = 0.
        records[7]['eigenvalue'] = 0.
        rows, check = classify_modes(records, model, table, 'new', 'mock.f06')
        self.assertEqual('MODAL_ANOMALIES', check['status'])
        self.assertEqual('NEAR_ZERO_ELASTIC_OR_MECHANISM', rows[6]['classification'])

    def test_negative_elastic_eigenvalue_is_reported(self):
        model, table, records = self.physical_free_modes()
        records[7]['eigenvalue'] *= -1
        rows, check = classify_modes(records, model, table, 'new', 'mock.f06')
        self.assertEqual('MODAL_ANOMALIES', check['status'])
        self.assertEqual('NEGATIVE_ELASTIC_EIGENVALUE', rows[6]['classification'])

    def test_local_translation_screen_is_separate_from_modal_pass(self):
        model, table, records = self.physical_free_modes()
        model.elements = {}
        rows, check = classify_modes(records, model, table, 'new', 'mock.f06')
        result = shape_diagnostics(model, table, rows)
        self.assertEqual(44, len(result))
        self.assertEqual('PASS', check['status'])
        self.assertTrue(all(0 < r['node_translation_participation_ratio'] <= 1 for r in result))

    def screening_fixture(self, root):
        model, _ = cube_surface()
        source = root/'source.bdf'; model.write_bdf(str(source), size=16)
        cfg = ProjectConfig.from_json('project_config_sol103_shell_wingbox.json')
        cfg.output_dir = str(root/'result')
        ledger = dict(mass_kg=100., cg_m=[0., 0., 0.], inertia_cg_kg_m2=np.eye(3))
        prepared = dict(status='SECTION_GEOMETRY_INFEASIBLE', baseline_bdf=source, rebuilt_bdf=source,
            geometry_audit=[dict(status='SECTION_GEOMETRY_INFEASIBLE')],
            sections=[dict(role='internal_horizontal_tail_root_carrythrough_frame_tie')]*43+
                     [dict(role='internal_horizontal_tail_web_stringer')]*2418,
            removed_members=[dict(element_id=i) for i in range(11005)],
            connection_audit=[dict(card='GLOBAL_CONNECTION_GRAPH', status='PASS', connected_material_groups=1)],
            masses=dict(baseline=ledger, rebuilt=ledger))
        return cfg, prepared

    def test_geometry_warning_can_prepare_new_case_without_solver_or_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cfg, prepared = self.screening_fixture(root)
            with patch('Nastran.sol103_shell_wingbox.protected_inputs', return_value=(root, {})), \
                 patch('Nastran.sol103_shell_wingbox.prepare_structures', return_value=prepared), \
                 patch('Nastran.sol103_shell_wingbox.invariant_audit', return_value=[]), \
                 patch('Nastran.structure_native.run_nastran') as solver, \
                 patch('Nastran.sol103_shell_wingbox.compare_modes', side_effect=AssertionError('MAC')):
                result = run_screening(cfg, run_requested=False)
            solver.assert_not_called()
            self.assertEqual('PREPARED_NOT_RUN', result['status'])
            self.assertEqual({'rebuilt'}, set(result['jobs']))
            self.assertEqual('NOT_VALIDATED', result['physical_acceptance_status'])

    def test_solver_failure_keeps_empty_modal_outputs_and_no_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cfg, prepared = self.screening_fixture(root)
            with patch('Nastran.sol103_shell_wingbox.protected_inputs', return_value=(root, {})), \
                 patch('Nastran.sol103_shell_wingbox.prepare_structures', return_value=prepared), \
                 patch('Nastran.sol103_shell_wingbox.invariant_audit', return_value=[]), \
                 patch('Nastran.sol103_shell_wingbox._native_job', return_value=dict(status='FAIL', reason='NATIVE_FAILURE')) as run:
                result = run_screening(cfg, run_requested=True)
            self.assertEqual('SCREENING_FAILED', result['status'])
            self.assertEqual(1, run.call_count)
            self.assertEqual(103, run.call_args.args[2])
            self.assertEqual(1, len(read_result_text(Path(result['directory'])/'modal_frequencies.csv', encoding='utf-8-sig').splitlines()))


if __name__ == '__main__':
    unittest.main()
