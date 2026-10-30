
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_validation import (
    GATES, SUPPORT, Validation, coverage_rows, final_validated, pole_comparison,
    pole_differences, solver_messages, source_snapshot, subspace_participation, native_flutter_fields,
    matching_uniqueness, MissingEvidence,
    clear_report_tables, control_column_metrics, file_hash,
)
from Nastran.ase_actuator import actuator_parameters


class ValidationTests(unittest.TestCase):
    def settings(self):
        return dict(actuator_natural_frequency_hz=20.,actuator_damping_ratio=.7,actuator_dc_gain=1.,
            actuator_parameter_status='VERIFICATION_ONLY',sensor_grid_id=11040321,sensor_component=5,
            sensor_measurement='pitch_rate',Kq=0.,feedback_gain_reference=.001,
            actuator_result_dir='stage3',normal_modes_op2='modes.op2',coupling_result_dir='accepted',
            sol144_deck='static.bdf',sol145_deck='dynamic.bdf')

    def test_all_gates_are_required_and_growth_is_not_filtered(self):
        checks = [dict(check=k,status='PASS') for k in (*GATES,*SUPPORT)]
        self.assertTrue(final_validated(checks))
        for status in ['FAIL','UNVERIFIED']:
            self.assertFalse(final_validated([*checks[:-1],dict(check=checks[-1]['check'],status=status)]))
        self.assertFalse(final_validated(checks[:-1]))

    def test_native_warning_and_matrix_errors_are_not_cached_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'result.f06'
            for text,status in [('USER WARNING MESSAGE 9999 (AERO)\nunknown warning','UNVERIFIED'),
                ('SYSTEM FATAL MESSAGE 1\nfailed','FAIL'),('FAILED TO CONVERGE IN PK','FAIL'),
                ('ILL-CONDITIONED MATRIX','FAIL')]:
                path.write_text(text)
                self.assertEqual(solver_messages(path)[0]['status'],status)
            notice='Warning: This computer program is protected by copyright law and international treaties.'
            path.write_text(notice)
            self.assertEqual(solver_messages(path)[0]['status'],'INFO')
            path.write_text('\n'*31+notice)
            self.assertEqual(solver_messages(path)[0]['status'],'UNVERIFIED')

    def test_only_exact_zero_lanczos_warning_status_is_informational(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'result.f06'
            for label in ('warning flag', 'lanczos warning return'):
                path.write_text('    '+label+'   :          0\n')
                self.assertEqual(solver_messages(path)[0]['status'], 'INFO')
                for value in ('1', '-1', '0 additional warning'):
                    path.write_text(label+': '+value)
                    self.assertEqual(solver_messages(path)[0]['status'], 'UNVERIFIED')
            path.write_text('SYSTEM FATAL MESSAGE 7340\nwarning flag: 0\n')
            self.assertEqual([r['status'] for r in solver_messages(path)], ['FAIL', 'INFO'])

    def test_native_tcub_not_pynastran_pk_default_is_audited(self):
        from pyNastran.bdf.bdf import read_bdf
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'flutter.bdf'
            path.write_text('FLUTTER    25001      PK   23001   23002   23003    TCUB      53    1.-9\n')
            parsed=read_bdf(str(path),punch=True,xref=False,debug=False)
            self.assertEqual(parsed.flutters[25001].imethod,'L')
            self.assertEqual(native_flutter_fields(path)[6],'TCUB')

    def test_subspace_participation_checks_all_directions_not_first_column(self):
        space = np.eye(4)[:,:2]
        self.assertEqual(subspace_participation(space,[2,3,4,5],[True,True,False,False]),(1.,1.))
        mixed = np.eye(4)[:,[0,2]]
        self.assertEqual(subspace_participation(mixed,[2,3,4,5],[True,True,False,False]),(0.,1.))
        with self.assertRaisesRegex(ValueError,'rank deficient'):
            subspace_participation(np.ones((4,2)),[1]*4,[True,True,False,False])

    def root(self, branch, baseline, identity='SINGLE_ROOT', category='ELASTIC_COMPLEX'):
        return dict(branch=branch,baseline_branch=baseline,coordinate_identity=identity,root_class=category,
            vector_origin='NATIVE_KXHH',eigenvalue_real=-.2,eigenvalue_imag=2.,frequency_hz=1.,
            nastran_damping_g=-.2,P_RB=0.,P_EL=1.)

    def test_open_loop_bridge_handles_native_branch_swap_and_blanks_nonunique(self):
        old = [dict(branch=10,eigenvalue_real=-.1,eigenvalue_imag=2.)]
        roots = [self.root(7,2),self.root(8,3,'SUBSPACE','RIGID_REAL'),
                 self.root(9,4,category='ACTUATOR')]
        mapping = [dict(current_branch=7,baseline_branch=10)]
        rows = pole_differences(old,mapping,{0.:roots,.001:roots})
        self.assertAlmostEqual(rows[0]['delta_lambda_real'],-.1)
        self.assertEqual(rows[0]['open_loop_branch'],'10')
        for r in [rows[1],rows[2]]:
            self.assertIsNone(r['delta_lambda_real'])
            self.assertIsNone(r['open_loop_branch'])

    def test_ambiguous_duplicate_vectors_cannot_be_reported_as_unique_branches(self):
        old=self.root(1,1)
        old.update(root_type='oscillatory',matching_vector=np.array([1.,0.]))
        same=dict(old,branch=2,eigenvalue_imag=2.000001)
        with self.assertRaises(MissingEvidence):matching_uniqueness([old],[old,same])
        old['coordinate_identity']='SUBSPACE'
        matching_uniqueness([old],[old,same])

    def test_actuator_mismatch_rejected_without_comparing_closed_gain_to_theory(self):
        params = actuator_parameters(self.settings())
        root = self.root(9,9,category='ACTUATOR')
        root.update(eigenvalue_real=-87.964594,eigenvalue_imag=89.741836,actuator_residual=1e-9)
        self.assertEqual(pole_comparison([root],params,'zero')['status'],'PASS')
        root['eigenvalue_real'] = -70.
        self.assertEqual(pole_comparison([root],params,'zero')['status'],'FAIL')

    def test_mkaero_coverage_and_real_zero_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'native.f06'
            p.write_text('POINT = 1 MACH NUMBER = .6 METHOD = PK\n KFREQ VELOCITY\n'
                         '1.00000E+00 1 10 -.01 1 -.1 2\n\n')
            model = SimpleNamespace(mkaeros=[SimpleNamespace(reduced_freqs=[1e-5,2.],machs=[.6])],
                                    aero=SimpleNamespace(cref=1.))
            root = dict(branch=1,root_type='oscillatory',frequency_hz=10/np.pi,velocity_m_s=10.,
                        mach=.6,printed_reduced_frequency=1.)
            self.assertEqual(coverage_rows([root],model,p)[0]['status'],'PASS')
            root['frequency_hz'] *= 3
            self.assertEqual(coverage_rows([root],model,p)[0]['status'],'FAIL')
            real = dict(branch=2,root_type='real')
            row = coverage_rows([real],model,p)[0]
            self.assertIsNone(row['k'])
            self.assertEqual(row['status'],'ZERO_FREQUENCY_LIMIT')

    def test_zero_noise_nonfinite_and_wrong_direction_control_columns_fail(self):
        col=np.arange(50,dtype=float)+1
        floor,reversal=control_column_metrics(col,-col,np.eye(50))
        self.assertGreater(floor,0.)
        self.assertEqual(reversal,0.)
        for positive,negative in [(np.zeros(50),np.zeros(50)),(col*1e-16,-col*1e-16),
                                  (col,col),(col,np.full(50,np.nan))]:
            with self.subTest(norm=np.linalg.norm(positive)), self.assertRaises(ValueError):
                control_column_metrics(positive,negative,np.eye(50))

    def test_stale_report_cleanup_is_named_scoped_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);target=root/'stage6';target.mkdir()
            source=root/'elevator_dynamic_coupling.csv';source.write_text('source')
            known=target/'elevator_dynamic_coupling.csv';known.write_text('old PASS')
            user=target/'user_notes.csv';user.write_text('keep')
            nested=target/'native_audits/zero';nested.mkdir(parents=True)
            nested.joinpath('frozen_block_audit.csv').write_text('old PASS')
            clear_report_tables(target)
            self.assertTrue(known.exists())
            self.assertTrue(nested.joinpath('frozen_block_audit.csv').exists())
            self.assertEqual(read_result_text(source),'source')
            self.assertEqual(read_result_text(user),'keep')

    def test_frozen_mismatch_and_missing_real_roots_cannot_pass(self):
        from Nastran.ase_elevator import verify_frozen
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'struct.bdf';p.write_text('frozen')
            manifest=[dict(source=str(p),copy='',sha256=file_hash(p))]
            p.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Frozen input changed'):verify_frozen(manifest)
            audit=Validation(SimpleNamespace(q_inf=8971.365),Path(directory),Path(directory))
            audit.context.update(cases={g:[{}]*54 for g in [0.,.0005,.001,-.0005,-.001]},
                native_data={'zero':(Path(directory),{},np.zeros(50),184.)},matching=[],reference=.001)
            modes={i:dict(generalized_mass=1.,frequency_hz=0. if i<=6 else 10.) for i in range(1,51)}
            with patch('Nastran.ase_validation.read_modal_eigenvalues_f06',return_value=modes):
                audit.check('root_identity',audit.identities)
            self.assertEqual(audit.checks[0]['status'],'FAIL')
            self.assertFalse(final_validated(audit.checks))

    def test_zero_sensor_channel_is_rejected_from_native_matrices(self):
        from Nastran.ase_feedback import sensor_coefficients
        params=actuator_parameters(self.settings())
        native=dict(EPHI=np.eye(3,53,50))
        for name,block in [('KHH',[[1.,-1.,0.],[0.,1.,0.],[0.,0.,1.]]),
                           ('BHH',np.diag([params['b1'],0.,0.])),
                           ('MHH',np.diag([params['b2'],0.,0.]))]:
            native[name]=np.zeros((53,53));native[name][50:,50:]=block
        downwash={name:np.ones((1824,1)) for name in ('D1JE','D2JE')}
        native.update({name:np.column_stack([col,np.zeros((1824,2))]) for name,col in downwash.items()})
        with self.assertRaisesRegex(ValueError,'Zero rigid pitch or elastic sensor channel'):
            sensor_coefficients(native,params,downwash,0.)

    def test_failure_revokes_old_true_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory);target=source/'stage6';target.mkdir()
            original=source/'native.f06';original.write_text('END OF JOB')
            before=source_snapshot(source)
            target.joinpath('ase_single_point_validation_summary.csv').write_text('OLD,TRUE')
            audit=Validation(SimpleNamespace(q_inf=8971.365),source,target)
            audit.check('dynamic_coupling',lambda: (_ for _ in ()).throw(ValueError('Zero coupling')))
            result=audit.finish()
            self.assertFalse(result['ASE_SINGLE_POINT_VALIDATED'])
            self.assertEqual(result['status'],'FAIL')
            self.assertIn('FALSE',read_result_text(target.joinpath('ase_single_point_validation_summary.csv')))
            self.assertEqual(before,source_snapshot(source))
            self.assertEqual(len(audit.checks),1)

    def test_report_entry_bypasses_solver_and_existing_cleanup_even_with_run(self):
        import main
        config=ProjectConfig.from_dict(dict(analysis_solution='ase_single_point_validation',
            output_dir='stage4',q_inf=8971.365,nastran_run_mode='in_place',ase_elevator=self.settings()))
        with patch('Nastran.ase_validation.run_validation',return_value={'status':'PASS'}) as report, \
             patch('Nastran.runner.runner.run_nastran') as solver, \
             patch('Nastran.analysis_sequence.prepare_latest_diagnostics') as cleanup, \
             patch('Nastran.analysis_sequence.remove_obsolete_gui_files') as gui:
            self.assertEqual(main.run_case_from_config.__wrapped__(config,run_sol144=True),{'status':'PASS'})
            report.assert_called_once_with(config)
            solver.assert_not_called();cleanup.assert_not_called();gui.assert_not_called()


if __name__=='__main__':
    unittest.main()
