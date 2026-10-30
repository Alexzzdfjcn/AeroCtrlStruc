
from Nastran.output_layout import open_result, read_result_text
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import MaterialProperties, ProjectConfig
from Nastran.flutter import FlutterSettings, initial_dynamic_pressure_speeds
from Nastran.flutter_verification import (scaled_material, matched_brackets, merge_velocities,
                                         verified_branch_search, _nonmaterial_digest, run_soft_verification,
                                         root_snapshots, structure_invariants)


def snapshot(speed, growth, shape, point):
    return dict(mach=.6,branch=point,velocity_m_s=speed,dynamic_pressure_pa=speed*speed/2,
                frequency_hz=12.,eigenvalue_real=growth,eigenvalue_imag=24*np.pi,
                nastran_damping_g=growth/10,shape=np.asarray(shape,dtype=complex),
                elastic_fraction=1.,projection_residual=0.,dominant_mode=7,second_mode=8,
                modal_modes=np.arange(1,9),modal_fractions=np.array([0.]*6+[.7,.3]))


class SoftFlutterTests(unittest.TestCase):
    def test_cli_and_independent_configuration(self):
        from main import _apply_solution_override
        config=ProjectConfig.from_json('project_config_sol145_soft_verification.json')
        self.assertEqual('sol145_soft_verification',config.analysis_solution)
        self.assertEqual([.6],config.flutter['machs'])
        self.assertNotEqual(config.output_dir_path,ProjectConfig.from_json('project_config_sol145.json').output_dir_path)
        _apply_solution_override(config,'sol103')
        self.assertTrue(config.sol103_enabled)
        self.assertFalse(config.sol145_enabled)

    def test_material_scaling_keeps_mass_inputs_and_poisson_ratio(self):
        base=MaterialProperties(youngs_modulus=70e9,poisson_ratio=.33,density=2700,shear_modulus=None)
        soft=scaled_material(base,.3)
        self.assertEqual(21e9,soft.youngs_modulus)
        self.assertIsNone(soft.shear_modulus)
        self.assertEqual(base.density,soft.density)
        self.assertEqual(base.poisson_ratio,soft.poisson_ratio)
        self.assertEqual(70e9,base.youngs_modulus)
        base.shear_modulus=26e9
        self.assertEqual(13e9,scaled_material(base,.5).shear_modulus)

    def test_first_run_without_previous_scale_directories_reaches_the_solver(self):
        config=ProjectConfig.from_json('project_config_sol145_soft_verification.json')
        with tempfile.TemporaryDirectory() as directory:
            config.output_dir=directory
            with self.assertRaisesRegex(ValueError,'intentional solver failure'):
                run_soft_verification(config,lambda *args,**kwargs: (_ for _ in ()).throw(
                    ValueError('intentional solver failure')),run_requested=True)
            with open_result(Path(directory)/'diagnostics'/'soft_flutter_verification.csv') as file:
                row=next(csv.DictReader(file))
            self.assertEqual('FAIL',row['status'])
            self.assertEqual('intentional solver failure',row['error'])

    def test_branch_number_exchange_is_matched_by_shape(self):
        roots=[snapshot(100.,-1.,[1,0],7),snapshot(100.,-2.,[0,1],8),
               snapshot(120.,-2.,[0,1],7),snapshot(120.,1.,[1,0],8)]
        candidate=matched_brackets(roots,1.)[0]
        self.assertEqual(7,candidate['branch'])
        self.assertEqual(8,candidate['upper_branch'])
        self.assertAlmostEqual(6100.,candidate['dynamic_pressure_pa'])
        self.assertAlmostEqual(1.,candidate['complex_mac'])
        roots[-1]['elastic_fraction']=.1
        self.assertFalse(matched_brackets(roots,1.))

    def test_damping_sign_disagreement_and_ambiguous_vectors_fail(self):
        roots=[snapshot(100,-1,[1,0],7),snapshot(120,1,[1,0],7)]
        roots[1]['nastran_damping_g']=-.1
        with self.assertRaisesRegex(ValueError,'damping signs'):
            matched_brackets(roots,1.)
        roots[1]['nastran_damping_g']=.1
        roots[1]['shape']=np.array([0,1],dtype=complex)
        with self.assertRaisesRegex(ValueError,'continuity'):
            matched_brackets(roots,1.)

    def test_nonoscillatory_growth_is_not_elastic_flutter(self):
        roots=[snapshot(100,-1,[1,0],7),snapshot(120,1,[1,0],7)]
        for row in roots:
            row.update(frequency_hz=0.,eigenvalue_imag=0.,nastran_damping_g=None)
        self.assertFalse(matched_brackets(roots,1.))

    def test_rounded_f06_endpoint_does_not_duplicate_a_velocity(self):
        self.assertEqual([130.701234,200.],merge_velocities([130.701234],[130.7012,200.]))

    def test_physical_complex_vectors_project_to_the_actual_modal_basis(self):
        data=np.zeros((8,3,6))
        for index in range(8):
            data[index,index//3,index%3]=1.
        ids=np.array([[1,1],[2,1],[3,1]])
        basis=SimpleNamespace(data=data,node_gridtype=ids,modes=np.arange(1,9))
        shape=(2*data[6]+data[7])*(1+2j)
        dynamic=SimpleNamespace(data=np.array([shape,shape*1j]),node_gridtype=ids,
                                eigrs=[-1.,1.],eigis=[24*np.pi,24*np.pi])
        rows=[snapshot(100,-1,[1,0],17),snapshot(120,1,[1,0],17)]
        with patch('pyNastran.op2.op2.read_op2',side_effect=[SimpleNamespace(eigenvectors={1:basis}),
                                                         SimpleNamespace(eigenvectors={1:dynamic})]):
            snaps=root_snapshots('dynamic.op2','modal.op2',rows,[100.,120.],{1,2,3})
        self.assertEqual(2,len(snaps))
        for row in snaps:
            self.assertEqual(7,row['dominant_mode'])
            self.assertAlmostEqual(.8,row['modal_fractions'][6])
            self.assertAlmostEqual(1.,row['elastic_fraction'])
            self.assertLess(row['projection_residual'],1e-12)

    def test_material_digest_does_not_hide_mass_or_topology_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'a.bdf',Path(directory)/'b.bdf'
            a.write_text('GRID,1,,0.,0.,0.\nMAT1* 1 70000000000.\n* 2700.\nPSHELL,2,1,.004\n')
            b.write_text('GRID,1,,0.,0.,0.\nMAT1* 1 21000000000.\n* 2700.\nPSHELL,2,1,.004\n')
            self.assertEqual(_nonmaterial_digest(a),_nonmaterial_digest(b))
            b.write_text(read_result_text(b).replace('.004','.005'))
            self.assertNotEqual(_nonmaterial_digest(a),_nonmaterial_digest(b))

    def test_written_material_check_includes_density_and_derived_shear_modulus(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            names={'structure_model_modal':'structure.bdf','surface_beam_modal_coupling':'coupling.bdf',
                   'caero_flutter_model':'aero.bdf','flutter_model_summary_csv':'aero.csv',
                   'modal_mass_properties_csv':'mass.csv'}
            files={k:root/v for k,v in names.items()}
            files['structure_model_modal'].write_text('MAT1,1,49.+9,,.33,2700.\n')
            files['surface_beam_modal_coupling'].write_text('$ coupling\n')
            files['caero_flutter_model'].write_text('$ fixed aero\n')
            files['flutter_model_summary_csv'].write_text('geometry_and_spline_sha256\nfixed\n')
            files['modal_mass_properties_csv'].write_text('component,total_mass_kg\nTOTAL,79000\n')
            result=SimpleNamespace(generated_files=files)
            material=scaled_material(MaterialProperties(),.7)
            self.assertEqual('79000',structure_invariants(result,material)['total_mass_kg'])
            files['structure_model_modal'].write_text('MAT1,1,49.+9,,.33,2800.\n')
            with self.assertRaisesRegex(ValueError,'Written MAT1'):
                structure_invariants(result,material)

    def test_real_search_state_machine_recovers_lower_bound_then_refines_same_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            modal=root/'modal.csv'
            modal.write_text('frequency_hz\n'+''.join(f'{value}\n' for value in [0.]*6+[12.]*24))
            result=SimpleNamespace(generated_files={'modal_summary_csv':modal},
                nastran_runs={'sol103':SimpleNamespace(output_files={'op2':root/'modal.op2'}),
                              'sol145':SimpleNamespace(output_files={'op2':root/'flutter.op2'})})
            config=SimpleNamespace(diagnostics_dir_path=root,q_inf=10000.)
            settings=FlutterSettings.from_dict(dict(machs=[.6],density=1.,search_strategy='adaptive_dynamic_pressure',
                verify_elastic_branch=True,operating_dynamic_pressure_pa=10000.,mode_counts=[30,50]))
            calls=[]
            def solve(machs,count,speeds,k,epsilon,stage,eigenvectors=()):
                calls.append((stage,list(speeds)))
                return [snapshot(v,(v*v/2-3000.)/1000,[1,0],17) for v in speeds]
            def shapes(dynamic,mode,rows,speeds,ids):
                return [r for r in rows if any(abs(r['velocity_m_s']-v)<.001 for v in speeds)]
            with patch('Nastran.flutter_verification.root_snapshots',side_effect=shapes),\
                 patch('Nastran.flutter_verification.plot_flutter',return_value={}):
                verified_branch_search(config,settings,result,SimpleNamespace(nodes=[]),solve,
                    lambda count:100.,initial_dynamic_pressure_speeds(10000.,1.),[.001,1.],8.)
            with open_result(result.generated_files['flutter_summary_csv']) as file:
                summary=next(csv.DictReader(file))
            self.assertEqual('VERIFIED_ELASTIC_FLUTTER',summary['status'])
            self.assertTrue(any('lower_0.25q' in name for name,_ in calls))
            self.assertLess(float(summary['q_lower_pa']),3000)
            self.assertGreater(float(summary['q_upper_pa']),3000)
            self.assertLessEqual(float(summary['q_upper_pa'])-float(summary['q_lower_pa']),50)
            self.assertAlmostEqual(3000.,float(summary['dynamic_pressure_pa']))
            self.assertEqual('7 + 8',summary['mode_f'])
            def rigid_solve(machs,count,speeds,k,epsilon,stage,eigenvectors=()):
                values=[snapshot(v,(v*v/2-11000.)/1000,[1,0],17) for v in speeds]
                for row in values:
                    row['elastic_fraction']=.1
                return values
            with patch('Nastran.flutter_verification.root_snapshots',side_effect=shapes),\
                 patch('Nastran.flutter_verification.plot_flutter',return_value={}):
                verified_branch_search(config,settings,result,SimpleNamespace(nodes=[]),rigid_solve,
                    lambda count:100.,initial_dynamic_pressure_speeds(10000.,1.),[.001,1.],8.)
            with open_result(result.generated_files['flutter_summary_csv']) as file:
                rejected=next(csv.DictReader(file))
            self.assertEqual('POSITIVE_PATH_NOT_TRIGGERED',rejected['status'])
            self.assertEqual('',rejected['dynamic_pressure_pa'])
            self.assertEqual('',rejected['frequency_hz'])


if __name__=='__main__':
    unittest.main()
