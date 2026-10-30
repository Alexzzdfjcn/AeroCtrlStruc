
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_actuator import (
    actuator_parameters, theoretical_poles, write_actuator_deck,
    audit_native_tf, audit_gaf, identify_actuator, run_actuator,
)


class ActuatorTests(unittest.TestCase):
    def settings(self):
        return dict(actuator_natural_frequency_hz=20.,actuator_damping_ratio=.7,
                    actuator_dc_gain=1.,actuator_parameter_status='VERIFICATION_ONLY')

    def test_units_and_damping_regimes(self):
        settings = self.settings()
        parameters = actuator_parameters(settings)
        self.assertAlmostEqual(parameters['omega_rad_s'],125.66370614359172)
        np.testing.assert_allclose(theoretical_poles(parameters),
            [-87.96459430051421+89.74183634899008j,-87.96459430051421-89.74183634899008j])
        for damping in [1.,2.]:
            settings['actuator_damping_ratio'] = damping
            poles = theoretical_poles(actuator_parameters(settings))
            self.assertTrue(np.all(poles.real<0))
            np.testing.assert_array_equal(poles.imag,[0.,0.])
        settings['actuator_natural_frequency_hz'] = 0
        with self.assertRaises(ValueError):
            actuator_parameters(settings)

    def test_tf_deck_and_zero_command_downwash(self):
        from pyNastran.bdf.bdf import BDF, read_bdf
        from Nastran.pynastran_adapter import write_bulk_include
        dynamic = BDF(debug=False)
        dynamic.add_mkaero1([.6],[.00001,14.])
        parameters = actuator_parameters(self.settings())
        downwash = {k:np.ones((1824,1)) for k in ('D1JE','D2JE')}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            flutter = BDF(debug=False)
            flutter.add_flutter(25001,'PK',1,2,3,nvalue=50,epsilon=1e-5)
            write_bulk_include(flutter,root/'flutter_parameters.bdf')
            write_actuator_deck(root,dynamic,downwash,29000001,29000002,parameters,coupled=True)
            bulk = read_bdf(root/'actuator_model.bdf',punch=True,xref=False,debug=False)
            self.assertEqual(len(bulk.epoints),2)
            transfer,ground = bulk.transfer_functions[29010]
            self.assertEqual(transfer.nid0,29000001)
            self.assertEqual(transfer.nids,[29000002])
            self.assertEqual(transfer.a,[[-1.,0.,0.]])
            self.assertEqual(ground.nids,[])
            for name in downwash:
                np.testing.assert_array_equal(bulk.dmi[name].get_matrix()[0],np.column_stack([np.ones(1824),np.zeros(1824)]))
            text = read_result_text(root/'main_actuator.bdf')
            self.assertIn('TFL = 29010',text)
            self.assertNotIn('EXIT $',text)
            self.assertNotIn('SPC',text)
            self.assertNotIn('SDR1 ,,QHH',text)
            self.assertIn('TCUB',read_result_text(root/'flutter_parameters.bdf'))

    def native(self):
        p = actuator_parameters(self.settings())
        native = {'EPHI':np.eye(2,52,50)}
        for name,block in [('KHH',[[1.,-1.],[0.,1.]]),
                           ('BHH',[[p['b1'],0.],[0.,0.]]),('MHH',[[p['b2'],0.],[0.,0.]])]:
            native[name] = np.zeros((52,52))
            native[name][50:,50:] = block
        downwash = {k:np.ones((1824,1)) for k in ('D1JE','D2JE')}
        native.update({k:np.column_stack([v,np.zeros(1824)]) for k,v in downwash.items()})
        return native,p,downwash

    def test_native_coefficients_mapping_and_gain(self):
        native,p,downwash = self.native()
        audit_native_tf(native,p,downwash,coupled=True)
        native['KHH'][50,0] = 1.
        with self.assertRaisesRegex(ValueError,'one-way TF'):
            audit_native_tf(native,p,downwash,coupled=True)
        native['KHH'][50,0] = 0.
        native['D2JE'][0,1] = 1.
        with self.assertRaisesRegex(ValueError,'command downwash'):
            audit_native_tf(native,p,downwash,coupled=True)

    def test_pole_identity_and_conjugate_provenance(self):
        p = actuator_parameters(self.settings())
        pole = theoretical_poles(p)[0]
        row = dict(branch=51,eigenvalue_real=pole.real,eigenvalue_imag=pole.imag)
        coordinates = np.zeros(52,dtype=complex)
        coordinates[50] = 1
        ids,rows = identify_actuator([row],[dict(coordinates=coordinates)],p)
        self.assertEqual(ids,{51})
        self.assertEqual(rows[1]['origin'],'CONJUGATE_RECONSTRUCTED')
        coordinates[51] = .1
        with self.assertRaisesRegex(ValueError,'pole identity'):
            identify_actuator([row],[dict(coordinates=coordinates)],p)

    def test_frozen_gaf_and_zero_command_column(self):
        old = np.zeros((51,51),dtype=complex)
        old[:50,:50] = np.eye(50)
        old[:50,50] = 2j
        new = np.zeros((52,52),dtype=complex)
        new[:51,:51] = old
        baseline = dict(MHH=np.eye(51),GDKI=np.ones((10,50)))
        native = dict(MHH=np.eye(52),GDKI=baseline['GDKI'])
        def read(path,names):
            if path.name=='basis.op4':
                return baseline
            return dict(QHH=old if path.parent.name=='source' else new)
        with patch('Nastran.ase_actuator.read_matrices',side_effect=read):
            rows,indexes = audit_gaf(Path('current'),Path('source'),native,[.1],coupled=True)
            self.assertTrue(all(r['status']=='PASS' for r in rows))
            self.assertEqual(indexes[-1]['command_column'],52)
            self.assertIsNone(next(r for r in indexes if r['matrix']=='GDKI')['command_column'])
            new[0,51] = 1
            rows,_ = audit_gaf(Path('current'),Path('source'),native,[.1],coupled=True)
            self.assertEqual(rows[-1]['status'],'FAIL')

    def test_normal_mass_reader_stops_at_coordinate_diagnostics(self):
        from Nastran.flutter_search import read_modal_eigenvalues_f06
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'native.f06'
            path.write_text('R E A L   E I G E N V A L U E S\n'
                            '1 1 100. 10. 1.59155 1. 100.\n'
                            'FORMATTED LIST OF TABLE DATA BLOCK CSTMA\n'
                            '1 26000001 1 1. 0. 0. 28.3\n')
            modes = read_modal_eigenvalues_f06(path)
            self.assertEqual(list(modes),[1])
            self.assertEqual(modes[1]['generalized_mass'],1.)

    def test_failed_precondition_never_calls_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_elevator_actuator',
                output_dir=directory,q_inf=8971.365,nastran_run_mode='in_place',
                ase_elevator=dict(self.settings(),sol144_deck='a.bdf',sol145_deck='b.bdf',coupling_result_dir='missing')))
            with patch('Nastran.ase_actuator.stage2_inputs',side_effect=ValueError('Missing stage2')), \
                 patch('Nastran.ase_actuator.run_nastran') as solver:
                with self.assertRaisesRegex(ValueError,'Missing stage2'):
                    run_actuator(config,run_requested=True)
                solver.assert_not_called()
                self.assertIn('FAIL',read_result_text(Path(directory)/'stage_acceptance.csv'))

    def test_isolated_solver_failure_blocks_coupled_case(self):
        from types import SimpleNamespace
        from Nastran.ase_actuator import INCLUDES
        with tempfile.TemporaryDirectory() as directory:
            source,output = Path(directory)/'accepted',Path(directory)/'stage3'
            files = [source/'stage1/sol145'/n for n in (*INCLUDES,'flutter_parameters.bdf','main_sol145.f06')]
            files += [source/'stage2/positive/elevator_downwash.bdf',source/'stage_acceptance.csv',
                      source/'stage2/positive/basis.op4']
            files += [source/f'stage2/positive/gaf_{i:02d}.op4' for i in range(1,25)]
            for path in files:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text('fixture')
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_elevator_actuator',
                output_dir=str(output),q_inf=8971.365,nastran_run_mode='in_place',
                ase_elevator=dict(self.settings(),sol144_deck='a.bdf',sol145_deck='b.bdf',
                                  coupling_result_dir=str(source))))
            dynamic = SimpleNamespace(aero=SimpleNamespace(cref=8.338239))
            with patch('Nastran.ase_actuator.stage2_inputs',return_value=(source,dynamic,{},1,2)), \
                 patch('Nastran.ase_actuator.write_actuator_deck',return_value=[1e-5,14.]) as writer, \
                 patch('Nastran.ase_actuator.run_nastran',side_effect=RuntimeError('native FATAL')) as solver:
                with self.assertRaisesRegex(RuntimeError,'native FATAL'):
                    run_actuator(config,run_requested=True)
                self.assertEqual(writer.call_count,1)
                self.assertEqual(solver.call_count,1)
                self.assertEqual(solver.call_args.args[0],output/'isolated')
                self.assertIn('FAIL',read_result_text(output/'stage_acceptance.csv'))


if __name__ == '__main__':
    unittest.main()
