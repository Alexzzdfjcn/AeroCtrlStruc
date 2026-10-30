import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.sol103_shell_wingbox import classify_modes
from Nastran.sol144_shell_wingbox import aerodynamic_meshes, displacement_summary, run_trim
from Nastran.structure_trim import prepare_job
from tests import test_sol103_shell_wingbox as modal_test_helpers


class ShellWingboxTrimTests(unittest.TestCase):
    def config(self, root):
        config = ProjectConfig.from_json('project_config_sol144_shell_wingbox.json')
        config.output_dir = str(root/'output')
        return config

    def review(self, root):
        return dict(status='USABLE_FOR_CONCEPT_TRIM', source_dir=str(root/'source'),
            check={'status': 'PASS', 'mode_counts': {'RIGID_BODY': 6, 'ELASTIC': 20}},
            mass_properties={'mass_kg': 12000., 'cg_m': [16., 0., .3],
                             'inertia_cg_kg_m2': np.eye(3).tolist()},
            modes=[], structure=root/'source'/'structure.bdf', model=SimpleNamespace())

    def test_twenty_elastic_modes_are_enough_and_native_ids_are_preserved(self):
        model, table, records = modal_test_helpers.ShellWingboxTests.physical_free_modes()
        table.data = table.data[:26]
        table.modes = table.modes[:26]
        table.mode_cycles = table.mode_cycles[:26]
        records = {mode: records[mode] for mode in table.modes}
        order = np.r_[np.arange(5, -1, -1), np.arange(25, 5, -1)]
        table.data, table.modes, table.mode_cycles = table.data[order], table.modes[order], table.mode_cycles[order]
        rows, status = classify_modes(records, model, table, 'rebuilt', 'source.f06', minimum_elastic=20)
        self.assertEqual('PASS', status['status'])
        self.assertEqual(20, status['mode_counts']['ELASTIC'])
        self.assertEqual(26, rows[6]['mode'])
        self.assertEqual(.01, min(r['frequency_hz'] for r in rows if r['classification']=='ELASTIC'))

    def test_clear_mechanism_and_nonfinite_data_block_trim(self):
        model, table, records = modal_test_helpers.ShellWingboxTests.physical_free_modes()
        table.mode_cycles[6] = records[7]['frequency_hz'] = 0.
        records[7]['eigenvalue'] = 0.
        _, check = classify_modes(records, model, table, 'rebuilt', 'source.f06', minimum_elastic=20)
        self.assertEqual('MODAL_ANOMALIES', check['status'])
        table.data[7, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            classify_modes(records, model, table, 'rebuilt', 'source.f06', minimum_elastic=20)

    def test_prepare_only_never_calls_a_solver_or_old_mode_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = self.config(root)
            with patch('Nastran.sol144_shell_wingbox.review_modal_source', return_value=self.review(root)), \
                 patch('Nastran.sol144_shell_wingbox.aerodynamic_meshes', return_value={7296: 'a', 29184: 'b'}), \
                 patch('Nastran.sol144_shell_wingbox.prepare_job') as prepare, \
                 patch('Nastran.sol144_shell_wingbox._solve_job', side_effect=AssertionError('solver')), \
                 patch('Nastran.sol103_shell_wingbox.compare_modes', side_effect=AssertionError('MAC')):
                result = run_trim(config, run_requested=False)
            self.assertEqual('PREPARED_NOT_RUN', result['status'])
            self.assertEqual(3, prepare.call_count)
            self.assertTrue(all(call.kwargs['compact'] for call in prepare.call_args_list))
            self.assertTrue(all(call.args[3] == 12000. for call in prepare.call_args_list))
            self.assertEqual({'mesh_7296','mesh_29184','tolerance_1e-9'}, set(result['jobs']))
            self.assertFalse(list(config.output_dir_path.rglob('modal_comparison.csv')))
            self.assertTrue((config.output_dir_path/'results_analysis'/'文件说明.txt').is_file())

    def test_anomaly_or_new_solver_failure_does_not_inherit_old_success(self):
        for modal_failure in (True, False):
            with self.subTest(modal_failure=modal_failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); config = self.config(root)
                destination = config.output_dir_path/'results_analysis'
                destination.mkdir(parents=True)
                (destination/'analysis_summary.json').write_text('{"status":"PASS"}')
                (destination/'sol144_aerodynamic_coefficients.csv').write_text('old,success\n1,1\n')
                with patch('Nastran.sol144_shell_wingbox.review_modal_source',
                           side_effect=ValueError('MECHANISM') if modal_failure else None,
                           return_value=self.review(root)), \
                     patch('Nastran.sol144_shell_wingbox.aerodynamic_meshes', return_value={7296:'a',29184:'b'}), \
                     patch('Nastran.sol144_shell_wingbox._solve_job', side_effect=RuntimeError('SOLVER_FAILED')) as solver:
                    result = run_trim(config, run_requested=True)
                self.assertEqual('FAIL', result['status'])
                self.assertEqual(0 if modal_failure else 1, solver.call_count)
                self.assertEqual('FAIL', json.loads((destination/'analysis_summary.json').read_text())['status'])
                self.assertEqual(1, len((destination/'sol144_aerodynamic_coefficients.csv').read_text().splitlines()))
                if not modal_failure:
                    child=config.output_dir_path/'mesh_7296'/'results_analysis'/'analysis_summary.json'
                    self.assertEqual('FAIL',json.loads(child.read_text())['status'])

    def test_modal_control_cards_removed_from_trim_structure_and_no_manifests(self):
        from pyNastran.bdf.bdf import BDF
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); config = self.config(root)
            source = root/'source.bdf'
            model = BDF(debug=False)
            for nid, xyz in ((1318,[1.,0.,0.]),(1066,[3.,0.,0.]),(2261,[2.,1.,0.])):
                model.add_grid(nid, xyz)
            model.add_eigrl(1, nd=26, norm='MASS')
            model.add_param('POST', [-1]); model.add_param('GRDPNT', [0])
            model.write_bdf(str(source), size=16)
            aero = SimpleNamespace(spline_structural_nodes={1:[1318,1066,2261]})
            job = root/'case'
            with patch('Nastran.structure_trim.with_reference_origin', return_value=aero), \
                 patch('Nastran.structure_trim.write_caero_aerodynamic_model'), \
                 patch('Nastran.structure_trim.write_caero_trim'), \
                 patch('Nastran.structure_trim.sha256', side_effect=AssertionError('hash')):
                prepare_job(config, source, aero, 12000., (2.,.2,.3), job, compact=True)
            prepared = BDF(debug=False)
            prepared.read_bdf(str(job/'structure_self_weight.bdf'), punch=True, xref=False)
            self.assertFalse(prepared.methods or prepared.params or prepared.masses or prepared.nsms)
            self.assertEqual(1, (job/'main_sol144.bdf').read_text().count('EIGRL'))
            self.assertNotIn('NSM =', (job/'main_sol144.bdf').read_text())
            self.assertFalse(list(job.rglob('*manifest*')))

    def test_three_real_solve_dispatches_and_unconverged_mesh_cannot_pass(self):
        for mesh_pass in (True, False):
            with self.subTest(mesh_pass=mesh_pass), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); config = self.config(root)
                def solved(local, structural, aero, mass, cg, directory, **kwargs):
                    return dict(directory=str(directory), elapsed_seconds=1., balance={},
                        trim={'ANGLEA':{'value_deg':'10'},'ELEV':{'value_deg':'-3'},
                              'URDD3':{'normal_load_factor':'.2'}},
                        coefficients=[dict(coordinate_system=system, coefficient=axis, rigid=.1,
                            elastic_increment=.001, elastic_total=.101)
                            for system,axis in [('WIND','CL'),('WIND','CD'),('BODY','CZ'),('BODY','CMY')]],
                        loads=[dict(component='TOTAL',quantity='FZ',rigid=1.,elastic_increment=.01,elastic_total=1.01)])
                changes=[dict(coefficient=c,variable=v,increment_contribution=.001,status='PASS')
                         for c in ('CZ','CMY') for v in ('ANGLEA','URDD3','ELEV','SUM')]
                comparison=[{'label':'CL','relative_difference':.06,'absolute_difference':.006,
                             'status':'PASS' if mesh_pass else 'FAIL'}]
                with patch('Nastran.sol144_shell_wingbox.review_modal_source', return_value=self.review(root)), \
                     patch('Nastran.sol144_shell_wingbox.aerodynamic_meshes', return_value={7296:'a',29184:'b'}), \
                     patch('Nastran.sol144_shell_wingbox._solve_job', side_effect=solved) as solver, \
                     patch('Nastran.sol144_shell_wingbox.displacement_summary', return_value={
                         'max_native_translation_m':.001,'max_coupled_rigid_fit_residual_m':.0005}), \
                     patch('Nastran.sol144_shell_wingbox.comparison_rows', side_effect=[comparison,[dict(comparison[0],status='PASS')]]), \
                     patch('Nastran.sol144_shell_wingbox.derivative_contributions', return_value=changes):
                    result=run_trim(config,run_requested=True)
                self.assertEqual(3,solver.call_count)
                self.assertEqual(['mesh_7296','mesh_29184','tolerance_1e-9'],
                                 [call.args[5].name for call in solver.call_args_list])
                self.assertEqual(1e-9,solver.call_args.args[0].sol144_aestol)
                self.assertEqual('PASS' if mesh_pass else 'NUMERICAL_VALIDATION_FAILED',result['status'])

    def test_mesh_pairing_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            import pickle
            bundle = Path(tmp)/'aero.pkl'
            def mesh(count): return SimpleNamespace(patches=[SimpleNamespace(box_ids=list(range(count)))])
            bundle.write_bytes(pickle.dumps({'model':mesh(1824)}))
            with patch('Nastran.sol144_shell_wingbox.nested_refinement', side_effect=lambda m,c: mesh(len(m.patches[0].box_ids)*4)):
                self.assertEqual({7296,29184}, set(aerodynamic_meshes(bundle, None)))
            bundle.write_bytes(pickle.dumps({'model':mesh(1825)}))
            with patch('Nastran.sol144_shell_wingbox.nested_refinement', side_effect=lambda m,c: mesh(len(m.patches[0].box_ids)*4)):
                with self.assertRaisesRegex(ValueError, '7296'):
                    aerodynamic_meshes(bundle, None)

    def test_static_rigid_motion_is_reported_separately(self):
        xyz = np.random.default_rng(2).normal(size=(12,3))
        nodes = {i+1:SimpleNamespace(xyz=p) for i,p in enumerate(xyz)}
        data = np.zeros((1,12,6))
        data[0,:,:3] = [.01,.02,.03]+np.cross([.001,.002,.003],xyz)
        table = SimpleNamespace(data=data,node_gridtype=np.array([[n,1] for n in nodes]))
        case = {'directory':'case','displacements':{1:table}}
        aero = SimpleNamespace(spline_structural_nodes={1:list(nodes)})
        result = displacement_summary(case,SimpleNamespace(nodes=nodes),aero)
        self.assertGreater(result['max_native_translation_m'], .01)
        self.assertLess(result['max_coupled_rigid_fit_residual_m'], 1e-15)


if __name__ == '__main__':
    unittest.main()
