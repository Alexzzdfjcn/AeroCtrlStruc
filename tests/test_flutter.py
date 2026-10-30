
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.flutter import (FlutterSettings, write_flutter_deck, reduced_frequencies,
                            refine_velocity_grid, initial_dynamic_pressure_speeds,
                            refine_dynamic_pressure_grid, dynamic_pressure_bracket_width,
                            next_dynamic_pressure_factor)
from Nastran.flutter_diagnostics import (crossing_candidates, read_flutter_points, complex_mac,
                                        numerical_checks, track_critical_modes, summaries)


class FlutterTests(unittest.TestCase):
    def test_configuration_and_cli_keep_old_solutions(self):
        from main import _apply_solution_override
        config = ProjectConfig.from_json('project_config.json')
        _apply_solution_override(config, 'sol103_then_sol145')
        self.assertTrue(config.sol103_enabled)
        self.assertTrue(config.sol145_enabled)
        self.assertFalse(config.sol144_enabled)
        _apply_solution_override(config, 'sol144')
        self.assertFalse(config.sol145_enabled)
        self.assertTrue(config.sol144_enabled)

    def test_settings_reject_invalid_units_and_ranges(self):
        for fields in ({'density': 0}, {'velocity_step': 0}, {'machs': [1.2]},
                       {'mode_counts': [6]}, {'epsilon': float('nan')}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                FlutterSettings.from_dict(fields)
        for fields in ({'search_strategy':'unknown'},
                       {'operating_dynamic_pressure_pa':-1},
                       {'relative_q_bracket_tolerance':0}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                FlutterSettings.from_dict(fields)

    def test_adaptive_initial_and_local_refinement_are_in_dynamic_pressure(self):
        q=8971.365
        rho=.52517
        speeds=initial_dynamic_pressure_speeds(q,rho)
        self.assertEqual([.5,1.,1.5],[round(.5*rho*v*v/q,8) for v in speeds])
        bracket=dict(lower_velocity_m_s=speeds[1],upper_velocity_m_s=speeds[2])
        refined=refine_dynamic_pressure_grid(speeds,[bracket],rho)
        self.assertEqual(6,len(refined))
        inner=[v for v in refined if speeds[1]<v<speeds[2]]
        self.assertEqual([1.125,1.25,1.375],[round(.5*rho*v*v/q,8) for v in inner])
        self.assertAlmostEqual(.5*q,dynamic_pressure_bracket_width(bracket,rho))

    def test_adaptive_extension_stops_at_first_crossing_or_upper_limit(self):
        def stable():
            return [dict(mach=.6,branch=7,velocity_m_s=v,eigenvalue_real=-1.,
                         eigenvalue_imag=70.,frequency_hz=11.) for v in (100.,120.)]
        self.assertEqual(2.,next_dynamic_pressure_factor(stable(),.52517,1.5))
        self.assertEqual(2.5,next_dynamic_pressure_factor(stable(),.52517,2.))
        self.assertIsNone(next_dynamic_pressure_factor(stable(),.52517,2.5))
        crossed=stable()
        crossed[1]['eigenvalue_real']=1.
        self.assertIsNone(next_dynamic_pressure_factor(crossed,.52517,1.5))
        already=stable()
        already[0]['eigenvalue_real']=1.
        self.assertIsNone(next_dynamic_pressure_factor(already,.52517,1.5))

    def test_dynamic_deck_has_density_ratio_and_no_trim_constraints(self):
        from pyNastran.bdf.bdf import read_bdf
        config = ProjectConfig.from_json('project_config.json')
        settings = FlutterSettings.from_dict({})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/'structure_model_modal.bdf').write_text('GRID,1,,0.,0.,0.\n')
            (path/'surface_beam_modal_coupling.bdf').write_text('$ connections\n')
            (path/'caero_flutter_model.bdf').write_text('AERO,,,1.,.52517\n')
            write_flutter_deck(config, settings, path, [0.4,0.6,0.8], 30,
                               [80.,100.], np.geomspace(.001,10,24), 1e-4)
            model = read_bdf(str(path/'main_sol145.bdf'), xref=False, debug=False)
            self.assertEqual(145,model.sol)
            self.assertAlmostEqual(.52517,model.aero.rho_ref)
            self.assertEqual([1.],model.flfacts[21001].factors.tolist())
            self.assertEqual('PK',model.flutters[22001].method)
            self.assertEqual(30,model.methods[config.eigrl_id].nd)
            self.assertFalse(model.spcs)
            self.assertFalse(model.suport)
            self.assertFalse(model.trims)
            self.assertFalse(model.aesurf)
            self.assertIn('RESVEC = NO',read_result_text(path/'main_sol145.bdf'))
            self.assertEqual(24,sum(len(card.reduced_freqs) for card in model.mkaeros))
            deck=read_result_text(path/'main_sol145.bdf')
            self.assertEqual(1,deck.count('NSM ='))
            self.assertLess(deck.index('NSM ='),deck.index('SUBCASE 1'))
            write_flutter_deck(config, settings, path, [.6], 30,
                               [130.701234,200.], [.001,.1], 1e-4,
                               eigenvector_velocities=[130.7012])
            rounded=read_bdf(str(path/'main_sol145.bdf'),xref=False,debug=False)
            self.assertLess(rounded.flfacts[21002].factors[0],0.)

    def test_reduced_frequency_range_uses_frequency_chord_and_minimum_velocity(self):
        values = reduced_frequencies(100.,8.,80.)
        self.assertEqual(24,len(values))
        self.assertAlmostEqual(.001,values[0])
        self.assertAlmostEqual(1.2*np.pi*100*8/80,values[-1])

    def test_shared_caero_writer_keeps_dynamic_and_static_cards_separate(self):
        from Nastran.caero_model import CaeroModel, CaeroPatch, write_caero_aerodynamic_model
        from pyNastran.bdf.bdf import read_bdf
        config=ProjectConfig.from_json('project_config_sol145.json')
        patch=CaeroPatch('elev',100,config.caero_property_id_offset,
                         (30.,-1.5,0.),(30.,1.5,0.),1.7,1.7,2,2,
                         [100,101,102,103],100,config.caero_set_id_offset,100,5.1)
        caero=CaeroModel(patches=[patch],aeros_reference_values=(8.,15.,100.),
                          spline_structural_nodes={patch.set_id:[1,2,3,4]})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'aero.bdf'
            write_caero_aerodynamic_model(caero,None,config,path,dynamic_density=.52517)
            dynamic=read_bdf(str(path),punch=True,xref=False,debug=False)
            self.assertAlmostEqual(.52517,dynamic.aero.rho_ref)
            self.assertIsNone(dynamic.aeros)
            self.assertFalse(dynamic.aesurf)
            self.assertNotIn('MONPNT1',read_result_text(path))
            self.assertEqual(1,len(dynamic.splines))
            write_caero_aerodynamic_model(caero,None,config,path)
            static=read_bdf(str(path),punch=True,xref=False,debug=False)
            self.assertIsNone(static.aero)
            self.assertIsNotNone(static.aeros)

    def test_crossing_uses_eigenvalue_sign_not_point_number(self):
        def row(v,real,f=12.):
            return dict(mach=.6,branch=17,velocity_m_s=v,eigenvalue_real=real,
                        frequency_hz=f,eigenvalue_imag=2*np.pi*f)
        rows = [row(100,-1),row(120,1)]
        candidates = crossing_candidates(rows)
        self.assertEqual(1,len(candidates))
        self.assertAlmostEqual(110.,candidates[0]['velocity_m_s'])
        self.assertEqual('oscillatory_instability',candidates[0]['kind'])
        self.assertEqual('nonoscillatory_instability',crossing_candidates([row(100,-1,0),row(120,1,0)])[0]['kind'])
        self.assertFalse(crossing_candidates([row(100,-1),row(120,-.1)]))

    def test_velocity_refinement_preserves_old_points_and_brackets_below_one_metre_per_second(self):
        values=refine_velocity_grid([80.,100.,120.,140.],
                                    [dict(lower_velocity_m_s=100.,upper_velocity_m_s=120.)])
        self.assertTrue({80.,100.,120.,140.}.issubset(values))
        bracket=[v for v in values if 100.<=v<=120.]
        self.assertLessEqual(max(b-a for a,b in zip(bracket,bracket[1:])),1.)

    def test_rigid_body_crossing_is_not_reported_as_elastic_flutter(self):
        rows=[dict(mach=.6,branch=17,velocity_m_s=v,eigenvalue_real=r,
                   frequency_hz=2.,eigenvalue_imag=4*np.pi) for v,r in [(100.,-1.),(120.,1.)]]
        tracking=[dict(mach=.6,branch=17,classification='rigid_body_aeroelastic_instability')]
        result=summaries(rows,.52517,tracking)[0]
        self.assertEqual('RIGID_BODY_CROSSING_IN_RANGE',result['status'])
        self.assertEqual('',result['velocity_m_s'])
        self.assertEqual(1,result['rigid_body_crossing_count'])

    def test_flutter_parser_explicitly_uses_si_and_checks_all_speed_points(self):
        response=SimpleNamespace(mach=.6,density_ratio=1.,modes=np.array([7]),
                                 results=np.array([[[.1,10,80,-.02,12,-.75,75.4],
                                                    [.12,8,100,.02,12,.75,75.4]]]))
        with patch('pyNastran.f06.parse_flutter.make_flutter_response',return_value={1:response}) as parse:
            rows = read_flutter_points('unused.f06',.52517,[.6],[80.,100.])
            self.assertEqual('si',parse.call_args.kwargs['f06_units'])
            self.assertAlmostEqual(.5*.52517*80**2,rows[0]['dynamic_pressure_pa'])
            with self.assertRaisesRegex(ValueError,'velocity'):
                read_flutter_points('unused.f06',.52517,[.6],[80.,100.,120.])

    def test_actual_f06_parser_handles_separate_mach_subcases(self):
        text=''
        for case,mach in enumerate((.4,.6,.8),1):
            text+=' '*109+f'SUBCASE {case}\n'
            text+='0 FLUTTER  SUMMARY\n'
            text+=' CONFIGURATION = AEROSG2D XY-SYMMETRY = ASYMMETRIC XZ-SYMMETRY = ASYMMETRIC\n'
            text+=f' POINT = 1 MACH NUMBER = {mach} DENSITY RATIO = 1.0 METHOD = PK\n\n\n'
            text+=' KFREQ 1./KFREQ VELOCITY DAMPING FREQUENCY COMPLEX EIGENVALUE\n'
            text+=' .1 10. 80. -.02 12. -.75 75.4\n .12 8.333 100. .02 12. .75 75.4\n\n'
        text+='* * * END OF JOB * * *\n'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'flutter.f06'
            path.write_text(text)
            rows=read_flutter_points(path,.52517,[.4,.6,.8],[80.,100.])
            self.assertEqual(6,len(rows))
            self.assertEqual({.4,.6,.8},{r['mach'] for r in rows})

    def test_sol103_failure_blocks_flutter_and_discards_stale_op2(self):
        from Nastran.flutter import run_flutter_analysis
        config=ProjectConfig.from_json('project_config_sol145.json')
        with tempfile.TemporaryDirectory() as directory:
            config.output_dir=directory
            stale=Path(directory)/'main_sol145.op2'
            stale.write_bytes(b'old result')
            with patch('Nastran.runner.run_nastran') as runner:
                with self.assertRaisesRegex(ValueError,'modal failed'):
                    run_flutter_analysis(config,lambda *args,**kwargs: (_ for _ in ()).throw(ValueError('modal failed')),
                                         run_requested=True)
                runner.assert_not_called()
            self.assertFalse(stale.exists())

    def test_complex_mac_is_phase_invariant(self):
        shape=np.array([1.,2.,3.])*complex(1,2)
        self.assertAlmostEqual(1.,complex_mac(shape,shape*complex(0,1)))
        self.assertEqual(0.,complex_mac(shape,np.zeros(3)))

    def test_critical_vectors_identify_modal_contribution_not_flutter_point(self):
        data=np.zeros((7,3,6))
        for index in range(7):
            data[index,index//3,index%3]=1.
        ids=np.array([[1,1],[2,1],[3,1]])
        basis=SimpleNamespace(data=data,node_gridtype=ids,modes=np.arange(1,8))
        shapes=np.array([data[6]*(1+2j),data[6]*(1+2j)*1j])
        vector=SimpleNamespace(isubcase=1,data=shapes,node_gridtype=ids,eigrs=[-1.,1.],eigis=[20.,20.])
        rows=[dict(mach=.6,branch=17,velocity_m_s=v,eigenvalue_real=r,
                   eigenvalue_imag=20.,frequency_hz=20/(2*np.pi)) for v,r in [(100.,-1.),(120.,1.)]]
        with patch('pyNastran.op2.op2.read_op2',side_effect=[SimpleNamespace(eigenvectors={1:basis}),
                                                          SimpleNamespace(eigenvectors={1:vector})]):
            reports=track_critical_modes('dynamic.op2','modal.op2',rows,[.6],{1,2,3})
        self.assertEqual(2,len(reports))
        for row in reports:
            self.assertEqual(7,row['dominant_sol103_mode'])
            self.assertEqual('elastic_flutter',row['classification'])
            self.assertAlmostEqual(1.,row['bracket_complex_mac'])
            self.assertEqual('PASS',row['status'])

    def test_nonoscillatory_root_has_no_fabricated_damping_g(self):
        response=SimpleNamespace(mach=.6,density_ratio=1.,modes=np.array([1]),
                                 results=np.array([[[0.,np.inf,np.nan,np.nan,np.nan,.2,0.]]]))
        with patch('pyNastran.f06.parse_flutter.make_flutter_response',return_value={1:response}):
            row=read_flutter_points('unused.f06',.52517,[.6],[80.])[0]
        self.assertEqual(80.,row['velocity_m_s'])
        self.assertEqual(0.,row['frequency_hz'])
        self.assertIsNone(row['nastran_damping_g'])
        self.assertIsNone(row['damping_ratio'])
        self.assertEqual('low_frequency_or_real',row['root_type'])
        response.results[0,0,3]=.2
        with patch('pyNastran.f06.parse_flutter.make_flutter_response',return_value={1:response}):
            self.assertIsNone(read_flutter_points('unused.f06',.52517,[.6],[80.])[0]['nastran_damping_g'])

    def test_missing_roots_and_nonwarning_convergence_errors_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'flutter.f06'
            path.write_text('PK ROOT DID NOT CONVERGE\n')
            checks,_=numerical_checks(path,[dict(mach=.6,branch=1,frequency_hz=12.)],[80.],30)
        status={r['check']:r['status'] for r in checks}
        self.assertEqual('FAIL',status['requested_root_count'])
        self.assertEqual('FAIL',status['pk_convergence_messages'])


if __name__ == '__main__':
    unittest.main()
