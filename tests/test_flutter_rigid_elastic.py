
from Nastran.output_layout import read_result_text
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.flutter import FlutterSettings
from Nastran.flutter_density import write_pressure_deck
from Nastran.flutter_rigid_elastic import (PRESSURE_FRACTIONS, compare_rigid_elastic_roots,
                                         rigid_basis_audit)
from Nastran.flutter_search import (ModalProjector, branch_diagnostics, modal_participation,
    read_f06_roots, read_modal_eigenvalues_f06, read_pk_modal_vectors_f06, root_classification,
    stability_summary, track_branches)


def row(q, elastic=1., growth=-.1, real=False, point=1):
    frequency = 0. if real else 10.
    return dict(subcase=1,branch=point,mach=.6,dynamic_pressure_pa=q,velocity_m_s=184.8393,
        frequency_hz=frequency,eigenvalue_real=growth,eigenvalue_imag=2*math.pi*frequency,
        root_type='real' if real else 'oscillatory',
        nastran_damping_g=None if real else growth/(math.pi*frequency),
        P_EL=elastic,P_RB=1-elastic,root_class=root_classification(elastic,not real),
        coefficients=np.array([1.,0.]) if elastic else np.array([0.,1.]),
        dominant_mode=7,classification='elastic_oscillatory',branch_mac=1.)


class RigidElasticFlutterTests(unittest.TestCase):
    def test_mass_weighted_participation_phase_and_scale_invariance(self):
        c = np.array([1+2j, 2-1j])
        rb, el, weights, vector = modal_participation(c,[4.,1.],[True,False])
        self.assertAlmostEqual(.8,rb)
        self.assertAlmostEqual(.2,el)
        changed = modal_participation(c*7*np.exp(.7j),[4.,1.],[True,False])
        np.testing.assert_allclose(weights,changed[2])
        self.assertAlmostEqual(1.,float(np.vdot(vector,vector).real))
        with self.assertRaises(ValueError):
            modal_participation(c,[0.,1.],[True,False])

    def test_all_five_root_classes(self):
        self.assertEqual('ELASTIC_COMPLEX',root_classification(.995,True))
        self.assertEqual('ELASTIC_REAL',root_classification(.995,False))
        self.assertEqual('RIGID_REAL',root_classification(.005,False))
        self.assertEqual('RIGID_COMPLEX',root_classification(.005,True))
        self.assertEqual('MIXED_RIGID_ELASTIC',root_classification(.5,True))

    def test_native_f06_pages_real_and_duplicate_vectors(self):
        text = (' SUBCASE 3\n R E A L   E I G E N V A L U E S\n'
                ' 1 1 0. 0. 0. 4. 0.\n 2 2 100. 10. 1.59155 2. 200.\n')
        for _ in range(2):
            text += (' EIGENVECTOR FROM THE    PK METHOD\n'
                     ' EIGENVALUE = 5.0E-4 0.0E+0 VELOCITY = 184.8393\n EIGENVECTOR\n'
                     '     1.0E+0 0.0E+0\n1 TEST PAGE 20\n SUBCASE 3\n     2.0E-2 0.0E+0\n')
        text += ' FLUTTER SUMMARY\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.f06'
            path.write_text(text)
            modes = read_modal_eigenvalues_f06(path)
            vectors = read_pk_modal_vectors_f06(path)
        self.assertEqual(4.,modes[1]['generalized_mass'])
        self.assertEqual(2,len(vectors))
        self.assertEqual(3,vectors[0]['subcase'])
        self.assertEqual(2,len(vectors[0]['coordinates']))
        self.assertEqual(vectors[0]['eigenvalue'],vectors[1]['eigenvalue'])

    def test_native_participation_and_op2_rotational_verification(self):
        basis = np.zeros((2,1,6))
        basis[0,0,2], basis[1,0,4] = 1.,1.
        real = SimpleNamespace(data=basis,node_gridtype=np.array([[100,1]]),
                               modes=[1,2],mode_cycles=[0.,10.])
        shape = np.zeros((1,1,6),dtype=complex)
        shape[0,0,2], shape[0,0,4] = .01+1e-6j,1j
        vector = SimpleNamespace(data=shape,node_gridtype=np.array([[100,1]]),
                                 isubcase=1,eigrs=[-.1],eigis=[20*math.pi])
        text = (' SUBCASE 1\n R E A L   E I G E N V A L U E S\n'
                ' 1 1 0. 0. 0. 1. 0.\n 2 2 3947.84176 62.83185 10. 1. 3947.84176\n'
                ' EIGENVECTOR FROM THE PK METHOD\n'
                ' EIGENVALUE = -0.1 62.8318530718 VELOCITY = 184.8393\n EIGENVECTOR\n'
                '     0.01 0.\n     0. 1.\n FLUTTER SUMMARY\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.f06'
            path.write_text(text)
            with patch('pyNastran.op2.op2.read_op2',side_effect=[
                    SimpleNamespace(eigenvectors={1:real}),SimpleNamespace(eigenvectors={1:vector})]):
                projector = ModalProjector('modal.op2',dofs=[(100,2),(100,4)])
                values = projector.attach('dynamic.op2',[row(100.)],f06_path=path)
        self.assertAlmostEqual(.0001/1.0001,values[0]['P_RB'])
        self.assertEqual('F06_PK_MODAL_COORDINATES',values[0]['participation_source'])
        np.testing.assert_allclose(values[0]['coefficients'],np.array([.01,1j])/math.sqrt(1.0001),atol=1e-12)
        self.assertLess(values[0]['modal_projection_residual'],1e-10)

    def test_rigid_root_reports_its_actual_dominant_rigid_mode(self):
        basis = np.zeros((2,1,6))
        basis[0,0,2], basis[1,0,4] = 1.,1.
        real = SimpleNamespace(data=basis,node_gridtype=np.array([[100,1]]),
                               modes=[1,2],mode_cycles=[0.,10.])
        shape = np.zeros((1,1,6),dtype=complex)
        shape[0,0,2] = 1.
        vector = SimpleNamespace(data=shape,node_gridtype=np.array([[100,1]]),
                                 isubcase=1,eigrs=[.0005],eigis=[0.])
        with patch('pyNastran.op2.op2.read_op2',side_effect=[
                SimpleNamespace(eigenvectors={1:real}),SimpleNamespace(eigenvectors={1:vector})]):
            projector = ModalProjector('modal.op2',dofs=[(100,2),(100,4)])
            with tempfile.TemporaryDirectory() as folder:
                values = projector.attach(Path(folder)/'dynamic.op2',[row(100.,0.,.0005,real=True)])
        self.assertEqual('RIGID_REAL',values[0]['root_class'])
        self.assertEqual(1,values[0]['dominant_mode'])

    def test_short_pk_block_uses_following_summary_subcase(self):
        text = (' SUBCASE 1\n EIGENVECTOR FROM THE PK METHOD\n'
                ' EIGENVALUE = -.1 1. VELOCITY = 100.\n EIGENVECTOR\n     1. 0.\n'
                ' FLUTTER SUMMARY\n SUBCASE 2\n'
                ' POINT = 1 MACH NUMBER = .6 DENSITY RATIO = 2. METHOD = PK\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'test.f06'
            path.write_text(text)
            self.assertEqual(2,read_pk_modal_vectors_f06(path)[0]['subcase'])

    def test_sol103_mass_table_stops_before_binary_output_record_header(self):
        text = (' R E A L   E I G E N V A L U E S\n'
                ' 1 1 100. 10. 1.59155 1. 100.\n'
                ' *** USER INFORMATION MESSAGE 4114 (OUTPX2)\n'
                ' 101 0 27027600 0 0 0 2\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'modal.f06'
            path.write_text(text)
            self.assertEqual([1],list(read_modal_eigenvalues_f06(path)))

    def test_neutral_elastic_root_does_not_prove_strict_stability_bound(self):
        values = [row(q,growth=0.) for q in [100.,150.,250.]]
        summary = stability_summary(values,100.,150.,elastic_validation=True)
        self.assertEqual('',summary['qf_elastic_lower_bound'])
        self.assertEqual('UNVERIFIED',summary['elastic_flutter_status'])

    def test_real_root_differences_leave_damping_empty(self):
        values,_ = track_branches([row(100.,0.,.0004,real=True),
                                  row(150.,0.,.0005,real=True)])
        data = branch_diagnostics(values)
        self.assertEqual('',data[0]['delta_lambda_real_per_s'])
        self.assertEqual('',data[1]['delta_g'])
        self.assertAlmostEqual(.0001,data[1]['delta_lambda_real_per_s'])
        self.assertAlmostEqual(.0001/50,data[1]['d_lambda_real_dq'])

    def test_real_root_retains_printed_k_only_for_zero_limit_audit(self):
        text = (' SUBCASE 1\n POINT = 1 MACH NUMBER = .6 DENSITY RATIO = 1. METHOD = PK\n'
                ' KFREQ 1./KFREQ VELOCITY DAMPING FREQUENCY COMPLEX EIGENVALUE\n'
                ' 0. 0. 184.8393 0. 0. .0005 0.\n')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'real.f06'
            path.write_text(text)
            data=read_f06_roots(path,.52517)[0]
        self.assertIsNone(data['reduced_frequency'])
        self.assertIsNone(data['nastran_damping_g'])
        self.assertEqual(0.,data['printed_reduced_frequency'])

    def test_basis_comparison_checks_actual_modal_number_map(self):
        full, reduced = [], []
        for mode in range(1,51):
            value = row(100.,float(mode>6),-.1,real=mode<=6,point=mode)
            value.update(coefficients=np.eye(50,dtype=complex)[mode-1],
                         frequency_hz=mode if mode>6 else 0.,dominant_mode=mode,
                         modal_numbers=';'.join(str(i) for i in range(1,51)))
            full.append(value)
            if mode>6:
                reduced.append(dict(value,modal_numbers=';'.join(str(i) for i in range(7,51))))
        self.assertTrue(all(r['status']=='PASS' for r in compare_rigid_elastic_roots(full,reduced)))
        reduced[0]['modal_numbers']=';'.join(str(i) for i in range(1,45))
        self.assertTrue(any(r['status']=='FAIL' for r in compare_rigid_elastic_roots(full,reduced)))
        reduced[0]['modal_numbers']=';'.join(str(i) for i in range(7,51))
        full[6].update(eigenvalue_real=-1e-7,nastran_damping_g=-1e-9)
        reduced[0].update(eigenvalue_real=1e-7,nastran_damping_g=1e-9)
        comparison=compare_rigid_elastic_roots(full,reduced)
        pair=next(r for r in comparison if r.get('old_mode')==7)
        self.assertLess(pair['g_difference'],pair['g_tolerance'])
        self.assertFalse(pair['growth_sign_consistent'])
        self.assertEqual('FAIL',pair['status'])

    def test_excluded_basis_preserves_original_modes_seven_to_fifty(self):
        basis = np.zeros((50,10,6))
        for i in range(50):
            basis[i,i//6,i%6] = 1.
        vector = SimpleNamespace(data=basis,node_gridtype=np.array([[i,1] for i in range(1,11)]),
                                  modes=list(range(1,51)),mode_cycles=[0.]*6+list(range(1,45)))
        with patch('pyNastran.op2.op2.read_op2',return_value=SimpleNamespace(eigenvectors={1:vector})):
            projector = ModalProjector('modal.op2')
        reduced = projector.subset(50,exclude_rigid=True)
        self.assertEqual(list(range(7,51)),reduced.modes.tolist())
        self.assertEqual(50,len(reduced.embedding_modes))
        self.assertEqual(44,reduced.matrix.shape[1])

    def test_rigid_growth_does_not_become_whole_aircraft_stability(self):
        values = [r for q in [100.,150.,250.] for r in [
            row(q),row(q,0.,.0005,real=True,point=2)]]
        values,_ = track_branches(values)
        summary = stability_summary(values,100.,150.,elastic_validation=True)
        self.assertEqual('RIGHT_CENSORED',summary['elastic_flutter_status'])
        self.assertEqual(250.,summary['qf_elastic_lower_bound'])
        self.assertEqual('GROWING_REAL_ROOT',summary['rigid_body_status'])
        self.assertEqual('',summary['qf_lower_bound'])
        self.assertEqual('',summary['q_f'])
        self.assertEqual('UNVERIFIED',stability_summary(values,100.,150.)['elastic_flutter_status'])

    def test_small_positive_rigid_root_is_not_declared_stable(self):
        values = [row(q) for q in [100.,150.,250.]]+[row(150.,0.,1e-12,real=True,point=2)]
        summary = stability_summary(values,100.,150.,elastic_validation=True)
        self.assertEqual('GROWING_REAL_ROOT',summary['rigid_body_status'])
        self.assertEqual('',summary['qf_lower_bound'])

    def test_elastic_real_and_mixed_growth_block_elastic_lower_bound(self):
        for participation,expected in [(1.,'ELASTIC_REAL_INSTABILITY'),(.5,'UNVERIFIED')]:
            values = [row(q) for q in [100.,150.,250.]]
            values.append(row(150.,participation,.001,real=True,point=2))
            summary = stability_summary(values,100.,150.,elastic_validation=True)
            self.assertEqual(expected,summary['elastic_flutter_status'])
            self.assertEqual('',summary['qf_elastic_lower_bound'])
        values = [row(q) for q in [100.,150.,250.]]+[row(150.,.005,.001,real=True,point=2)]
        summary = stability_summary(values,100.,150.,elastic_validation=True)
        self.assertTrue(summary['participation_threshold_sensitive'])
        self.assertEqual('',summary['qf_elastic_lower_bound'])

    def test_rigid_purity_excludes_only_inactive_reference_rotations(self):
        xyz = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.2,.2,.2]])
        data = np.zeros((6,5,6))
        for j in range(3):
            data[j,:,:3] = np.eye(3)[j]
            data[j+3,:,:3] = np.cross(np.broadcast_to(np.eye(3)[j],xyz.shape),xyz)
            data[j+3,:,j+3] = 1.
            data[j+3,4,j+3] = 0.
        model = SimpleNamespace(nodes={i+1:SimpleNamespace(xyz=x,cd=0,ps='') for i,x in enumerate(xyz)},
            elements={1:SimpleNamespace(node_ids=[1,2,3,4])},masses={},
            rigid_elements={1:SimpleNamespace(type='RBE3',refc='123',refgrid=5)},
            suport=[],suport1={},spcs={},mpcs={})
        basis = SimpleNamespace(node_gridtype=np.array([[i,1] for i in range(1,6)]),
                                data=data,modes=list(range(1,7)))
        normal = {i:dict(mode=i,frequency_hz=0.,eigenvalue=0.,generalized_mass=1.) for i in range(1,7)}
        checks,supports,ignored = rigid_basis_audit(model,basis,normal)
        self.assertTrue(all(r['status']=='PASS' for r in checks))
        self.assertEqual(5,ignored[0]['node'])
        data[0,0,0] += .1
        checks,_,_ = rigid_basis_audit(model,basis,normal)
        self.assertTrue(any(r['status']=='FAIL' for r in checks))

    def test_cli_and_lfreq_deck_select_44_not_50_new_elastic_modes(self):
        from main import _apply_solution_override
        from pyNastran.bdf.bdf import read_bdf
        config = ProjectConfig.from_json('project_config_sol145.json')
        _apply_solution_override(config,'sol145_rigid_elastic_validation')
        self.assertTrue(config.sol103_enabled and config.sol145_enabled)
        settings = FlutterSettings.from_dict(config.flutter)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name in ['structure_model_modal','surface_beam_modal_coupling','caero_flutter_model']:
                (path/(name+'.bdf')).write_text('$ test\n')
            write_pressure_deck(config,settings,path,.6,50,[100.,150.],[1e-5,.1,20.],1e-5,
                                exclude_rigid=True,imethod='TCUB')
            model = read_bdf(str(path/'main_sol145.bdf'),xref=False,debug=False)
            flutter_cards=[line.split() for line in read_result_text(path/'flutter_parameters.bdf').splitlines()
                           if line.startswith('FLUTTER')]
        self.assertEqual(50,model.methods[config.eigrl_id].nd)
        self.assertEqual([0],model.params['LMODES'].values)
        self.assertEqual([.001],model.params['LFREQ'].values)
        self.assertTrue(all(f.nvalue==44 for f in model.flutters.values()))
        self.assertTrue(all(fields[6]=='TCUB' for fields in flutter_cards))
        self.assertFalse(model.spcs or model.suport or model.trims)
        self.assertIn(.01,PRESSURE_FRACTIONS)
        self.assertEqual(2.5,max(PRESSURE_FRACTIONS))


if __name__ == '__main__':
    unittest.main()
