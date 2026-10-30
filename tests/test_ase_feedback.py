
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_actuator import actuator_parameters, write_actuator_deck
from Nastran.ase_feedback import (feedback_parameters, sensor_coefficients, normalized_tf_residuals,
    run_feedback, less_critical_roots, real_root_subspace, match_roots, gain_scan_summary,
    modal_coordinate_signs,system_stability)


class FeedbackTests(unittest.TestCase):
    def settings(self):
        return dict(actuator_natural_frequency_hz=20.,actuator_damping_ratio=.7,actuator_dc_gain=1.,
            actuator_parameter_status='VERIFICATION_ONLY',sensor_grid_id=11040321,sensor_component=5,
            sensor_measurement='pitch_rate',Kq=0.,feedback_gain_reference=.001,
            actuator_result_dir='stage3',normal_modes_op2='modes.op2',coupling_result_dir='accepted',
            sol144_deck='static.bdf',sol145_deck='dynamic.bdf')

    def test_parameters_and_no_silent_surrogate(self):
        _,grid,reference = feedback_parameters(self.settings())
        self.assertEqual(grid,11040321)
        self.assertEqual(reference,.001)
        for key,value in [('sensor_measurement','rotation_surrogate'),('sensor_component',4),
                          ('Kq',.001),('feedback_gain_reference',float('nan'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                feedback_parameters(dict(self.settings(),**{key:value}))

    def test_physical_rate_tf_and_single_command_equation(self):
        from pyNastran.bdf.bdf import BDF, read_bdf
        from Nastran.pynastran_adapter import write_bulk_include
        model = BDF(debug=False)
        model.add_mkaero1([.6],[1e-5,14.])
        params = actuator_parameters(self.settings())
        downwash = {k:np.ones((1824,1)) for k in ('D1JE','D2JE')}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flutter = BDF(debug=False)
            flutter.add_flutter(25001,'PK',1,2,3,nvalue=50)
            write_bulk_include(flutter,root/'flutter_parameters.bdf')
            write_actuator_deck(root,model,downwash,1,2,params,coupled=True,
                sensor=dict(epoint=3,grid=11040321,component=5),feedback_gain=-.001)
            bulk = read_bdf(root/'actuator_model.bdf',punch=True,xref=False,debug=False)
            functions = bulk.transfer_functions[29010]
            self.assertEqual(len(functions),3)
            command = next(t for t in functions if t.nid0==2)
            self.assertEqual(command.a,[[-.001,0.,0.]])
            sensor = next(t for t in functions if t.nid0==3)
            self.assertEqual(sensor.nids,[11040321])
            self.assertEqual(sensor.components,['5'])
            self.assertEqual(sensor.a,[[0.,-1.,0.]])
            for name in downwash:
                np.testing.assert_array_equal(bulk.dmi[name].get_matrix()[0][:,1:],np.zeros((1824,2)))
            self.assertNotIn('SDR1 ,,QHH',read_result_text(root/'main_actuator.bdf'))

    def native(self,gain=0.):
        params = actuator_parameters(self.settings())
        c = np.arange(1,51)*1e-5
        native = dict(EPHI=np.eye(3,53,50))
        for name,block in [('KHH',[[1.,-1.,0.],[0.,1.,gain],[0.,0.,1.]]),
                           ('BHH',np.diag([params['b1'],0.,0.])),
                           ('MHH',np.diag([params['b2'],0.,0.]))]:
            native[name] = np.zeros((53,53))
            native[name][50:,50:] = block
        native['BHH'][52,:50] = -c
        downwash = {k:np.ones((1824,1)) for k in ('D1JE','D2JE')}
        native.update({k:np.column_stack([v,np.zeros((1824,2))]) for k,v in downwash.items()})
        return native,params,downwash,c

    def test_native_sensor_and_feedback_coefficients(self):
        native,params,downwash,c = self.native(-.001)
        actual,_ = sensor_coefficients(native,params,downwash,-.001)
        np.testing.assert_array_equal(actual,c)
        native['KHH'][51,52] = .001
        with self.assertRaisesRegex(ValueError,'TF equations'):
            sensor_coefficients(native,params,downwash,-.001)

    def test_sensor_row_scaling_is_not_a_gain_or_rate_unit_change(self):
        native,params,downwash,c = self.native(.001)
        for name in ('KHH','BHH','MHH'):
            native[name][52,:] *= 1000.
        actual,_ = sensor_coefficients(native,params,downwash,.001)
        np.testing.assert_allclose(actual,c)
        self.assertEqual(native['KHH'][51,52],.001)
        pole = -.03+.9j
        v = np.zeros(53,dtype=complex)
        v[4] = 1.
        v[52] = pole*(c@v[:50])
        v[51] = -.001*v[52]
        v[50] = params['dc_gain']*v[51]/(1+params['b1']*pole+params['b2']*pole**2)
        row = dict(coordinates=v,eigenvalue_real=pole.real,eigenvalue_imag=pole.imag)
        for key in ('sensor_residual','actuator_residual','feedback_residual'):
            self.assertLess(normalized_tf_residuals(row,c,params,.001)[key],1e-12)

    def test_normal_mode_sign_alignment_requires_unchanged_physical_mapping(self):
        a = np.eye(50)
        signs = np.where(np.arange(50)%2,1.,-1.)
        np.testing.assert_array_equal(modal_coordinate_signs(a,a*signs),signs)
        rotated = np.eye(50)
        rotated[:2,:2] = [[0.,1.],[-1.,0.]]
        with self.assertRaises(ValueError):
            modal_coordinate_signs(a,rotated)

    def test_rate_uses_full_complex_lambda_not_only_frequency(self):
        _,params,_,c = self.native()
        pole = .03+.8j
        v = np.zeros(53,dtype=complex)
        v[4] = 1.+2j
        v[52] = pole*(c@v[:50])
        row = dict(coordinates=v,eigenvalue_real=pole.real,eigenvalue_imag=pole.imag)
        self.assertEqual(normalized_tf_residuals(row,c,params,0.)['sensor_residual'],0.)
        v[52] = 1j*pole.imag*(c@v[:50])
        self.assertGreater(normalized_tf_residuals(row,c,params,0.)['sensor_residual'],1e-6)
        self.assertGreater(normalized_tf_residuals(row,c,params,0.)['sensor_signal_relative_residual'],.01)

    def test_less_critical_real_roots_preserve_growth_and_multiplicity(self):
        text = 'LESS CRITICAL REAL ROOTS\n KFREQ DAMPING COMPLEX EIGENVALUE\n0 0 0.0005 0\n0 0 -2e-8 0\n0 0 -2e-8 0\nEIGENVECTOR FROM THE PK METHOD\n'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'root.f06'
            path.write_text(text)
            rows = less_critical_roots(path)
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]['eigenvalue_real'],.0005)
        self.assertIsNone(rows[0]['nastran_damping_g'])

    def test_algebraic_schur_reconstruction_obeys_all_tf_equations(self):
        native,params,_,c = self.native(.001)
        pole = -.02
        native['MHH'][:50,:50] = np.eye(50)
        native['KHH'][:50,:50] = np.diag([-(pole**2),*np.arange(1,50)])
        space,residual = real_root_subspace(pole,[native[k] for k in ('KHH','BHH','MHH')])
        self.assertLess(residual,1e-6)
        row = dict(coordinates=space[:,0],eigenvalue_real=pole,eigenvalue_imag=0.)
        for key in ('sensor_residual','actuator_residual','feedback_residual'):
            self.assertLess(normalized_tf_residuals(row,c,params,.001)[key],1e-12)

    def root(self,branch,pole,index=0,gain=0.):
        vector = np.zeros(50,dtype=complex)
        vector[index] = 1.
        return dict(branch=branch,eigenvalue_real=pole.real,eigenvalue_imag=pole.imag,
            frequency_hz=abs(pole.imag)/(2*np.pi),root_type='oscillatory' if pole.imag else 'real',
            root_class='ELASTIC_COMPLEX' if pole.imag else 'RIGID_REAL',matching_vector=vector,
            nastran_damping_g=2*pole.real/pole.imag if pole.imag else None,
            coordinates=np.r_[vector,[0.,0.,1.]],sensor_rate_abs=1.,Kq_s=gain)

    def test_matching_tracks_vectors_not_point_numbers_and_rejects_zero_gain_regression(self):
        old = [self.root(1,-.1+10j,0),self.root(2,-.2+20j,1)]
        new = [self.root(1,-.2+20j,1),self.root(2,-.1+10j,0)]
        matched = match_roots(old,new,zero_gain=True)
        self.assertTrue(all(r['status']=='PASS' for r in matched))
        self.assertEqual(new[1]['baseline_branch'],1)
        real = self.root(1,complex(.0005))
        changed = self.root(1,complex(.0006))
        self.assertEqual(match_roots([real],[changed],zero_gain=True)[0]['status'],'FAIL')

    def test_gain_sign_validation_does_not_accept_identical_trajectories(self):
        cases = {}
        for gain in [-.001,0.,.001]:
            row = self.root(1,-.1+10j,gain=gain)
            row['baseline_branch'] = 1
            cases[gain] = [row]
        self.assertFalse(gain_scan_summary(cases,.001)[0]['feedback_sign_resolved'])
        cases[.001][0]['eigenvalue_real'] += .01
        cases[-.001][0]['eigenvalue_real'] -= .01
        self.assertTrue(gain_scan_summary(cases,.001)[0]['feedback_sign_resolved'])

    def test_positive_small_rigid_root_is_not_filtered_or_declared_stable(self):
        root = self.root(1,complex(3e-8))
        stability = system_stability({0.:[root]})[0]
        self.assertEqual(stability['status'],'GROWING_ROOTS_PRESENT')
        self.assertEqual(stability['growing_rigid_real_representatives'],1)
        self.assertEqual(root['eigenvalue_real'],3e-8)

    def test_failed_stage3_blocks_solver_and_stage5(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_longitudinal_feedback',
                output_dir=directory,q_inf=8971.365,nastran_run_mode='in_place',ase_elevator=self.settings()))
            with patch('Nastran.ase_feedback.stage3_inputs',side_effect=ValueError('Rejected stage3')), \
                 patch('Nastran.ase_feedback.audit_solver') as solver, \
                 patch('Nastran.ase_feedback.run_gain_cases') as scan:
                with self.assertRaisesRegex(ValueError,'Rejected stage3'):
                    run_feedback(config,run_requested=True)
                solver.assert_not_called()
                scan.assert_not_called()

    def test_stage4_solver_failure_blocks_feedback_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            settings = self.settings()
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_longitudinal_feedback',
                output_dir=str(source/'stage4'),q_inf=8971.365,nastran_run_mode='in_place',ase_elevator=settings))
            dynamic = SimpleNamespace(nodes={11040321:SimpleNamespace(get_position=lambda:np.zeros(3))})
            sensor = dict(grid=11040321,component=5,epoint=3)
            inputs = (source,source/'stage3',dynamic,{},1,2,actuator_parameters(settings),sensor,.001)
            with patch('Nastran.ase_feedback.stage3_inputs',return_value=inputs), \
                 patch('Nastran.ase_feedback.digest',return_value='frozen'), \
                 patch('Nastran.ase_feedback.prepare_case',return_value=[]), \
                 patch('Nastran.ase_feedback.audit_solver',side_effect=ValueError('Sensor solve failed')), \
                 patch('Nastran.ase_feedback.run_gain_cases') as scan:
                with self.assertRaisesRegex(ValueError,'Sensor solve failed'):
                    run_feedback(config,run_requested=True)
                scan.assert_not_called()


if __name__=='__main__':
    unittest.main()
