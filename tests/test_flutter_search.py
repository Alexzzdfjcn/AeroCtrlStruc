import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.flutter import FlutterSettings
from Nastran.flutter_density import compare_modal_roots, write_pressure_deck, benchmark_gate
from Nastran.flutter_search import (FT, ModalProjector, adaptive_search, branch_diagnostics, damping_audit,
                                   expanded_k, k_coverage, matched_crossings, pressure_point,
                                   read_f06_roots, stability_summary, track_branches)


def root(q, growth=-1., frequency=10., shape=(1., 0.), point=1):
    return dict(subcase=int(q), branch=point, mach=.6, dynamic_pressure_pa=q,
                velocity_m_s=184.8393, density_kg_m3=2*q/184.8393**2,
                frequency_hz=frequency, eigenvalue_real=growth,
                eigenvalue_imag=2*math.pi*frequency, nastran_damping_g=growth/(math.pi*frequency),
                reduced_frequency=math.pi*frequency/184.8393, root_type='oscillatory',
                coefficients=np.array(shape,dtype=complex), classification='elastic_oscillatory',
                dominant_mode=7 if abs(shape[0])>abs(shape[1]) else 8, second_mode=8,
                elastic_fraction=1.)


class FlutterPressureSearchTests(unittest.TestCase):
    def test_density_route_changes_density_not_velocity(self):
        a=pressure_point(1000.,.6,.52517)
        b=pressure_point(2000.,.6,.52517)
        self.assertEqual(a['velocity_m_s'],b['velocity_m_s'])
        self.assertAlmostEqual(2*a['density_ratio'],b['density_ratio'])
        self.assertAlmostEqual(2000.,.5*b['density_kg_m3']*b['velocity_m_s']**2)

    def test_two_routes_represent_same_physical_state(self):
        q=8971.365
        speed=math.sqrt(2*q/.52517)
        old=pressure_point(q,.6,.52517,velocity=speed)
        density=pressure_point(q,.6,.52517,sound_speed=speed/.6)
        self.assertEqual(old,density)
        self.assertAlmostEqual(1.,density['density_ratio'])

    def test_branch_exchange_uses_shapes_not_point_ids(self):
        rows=[root(100.,shape=(1.,0.),point=1),root(100.,shape=(0.,1.),point=2),
              root(200.,shape=(0.,1.),point=1),root(200.,shape=(1j,0.),point=2)]
        tracked,ambiguous=track_branches(rows)
        self.assertFalse(ambiguous)
        self.assertEqual(1,tracked[3]['matched_branch_id'])
        self.assertEqual(2,tracked[2]['matched_branch_id'])

    def test_near_repeated_modes_use_subspace_matching(self):
        rows=[root(100.,frequency=10.,shape=(1.,0.)),root(100.,frequency=10.,shape=(0.,1.),point=2),
              root(200.,frequency=10.,shape=(1.,1.)),root(200.,frequency=10.,shape=(1.,-1.),point=2)]
        tracked,ambiguous=track_branches(rows)
        self.assertFalse(ambiguous)
        self.assertEqual('near_multiple_subspace',tracked[2]['match_type'])
        self.assertAlmostEqual(1.,tracked[2]['branch_mac'])

    def test_positive_search_refines_physical_q_and_preserves_branch(self):
        def solve(qs):
            return [root(q,(q-123.4)/100) for q in qs]
        rows,critical,history,status=adaptive_search(solve,100.)
        self.assertEqual('BRACKETED_ELASTIC_FLUTTER',status)
        self.assertAlmostEqual(123.4,critical['q_f'])
        self.assertLessEqual(critical['q_upper_pa']-critical['q_lower_pa'],.5)
        self.assertLess(critical['growth_lower'],0)
        self.assertGreater(critical['growth_upper'],0)
        self.assertEqual(7,critical['mode_f'])
        dense,_=track_branches(solve(np.arange(80.,160.,.5)))
        self.assertLess(abs(critical['q_f']/matched_crossings(dense)[0]['q_f']-1),.01)

    def test_unstable_initial_point_searches_downward(self):
        rows,critical,_,status=adaptive_search(lambda qs:[root(q,(q-20)/100) for q in qs],100.)
        self.assertIsNotNone(critical)
        self.assertAlmostEqual(20.,critical['q_f'])
        self.assertIn(12.5,{r['dynamic_pressure_pa'] for r in rows})

    def test_exact_zero_sample_still_retains_actual_opposite_sign_endpoints(self):
        _,critical,_,status=adaptive_search(lambda qs:[root(q,(q-100)/100) for q in qs],100.)
        self.assertEqual('BRACKETED_ELASTIC_FLUTTER',status)
        self.assertAlmostEqual(100.,critical['q_f'])
        self.assertLess(critical['q_lower_pa'],100.)
        self.assertGreater(critical['q_upper_pa'],100.)

    def test_unstable_below_floor_does_not_fabricate_flutter(self):
        rows,critical,_,status=adaptive_search(lambda qs:[root(q,1.) for q in qs],100.)
        self.assertEqual('UNSTABLE_BELOW_SEARCH_FLOOR',status)
        self.assertIsNone(critical)
        self.assertEqual('',stability_summary(rows,100.,150.)['qf_lower_bound'])

    def test_censored_metrics_require_actual_points_and_verified_roots(self):
        rows,_,_,_=adaptive_search(lambda qs:[root(q,-1.) for q in qs],100.)
        summary=stability_summary(rows,100.,150.)
        self.assertEqual('RIGHT_CENSORED',summary['status'])
        self.assertEqual(250.,summary['qf_lower_bound'])
        self.assertEqual('',summary['q_f'])
        self.assertLess(summary['g_crit_at_qop'],0)
        self.assertEqual('',stability_summary(rows,101.,151.)['g_crit_at_qop'])
        self.assertEqual('',stability_summary(rows,101.,151.)['qf_lower_bound'])
        self.assertEqual('',stability_summary(rows,100.,150.,valid=False)['qf_lower_bound'])
        rows[0].update(root_type='real',eigenvalue_real=.1,nastran_damping_g=None)
        self.assertEqual('',stability_summary(rows,100.,150.)['qf_lower_bound'])

    def test_differences_are_blank_first_and_allow_nonmonotonic_migration(self):
        rows,_=track_branches([root(100.,-2.,10.),root(150.,-1.,11.),root(200.,-3.,10.5)])
        data=branch_diagnostics(rows)
        self.assertEqual('',data[0]['delta_g'])
        self.assertAlmostEqual(.02,data[1]['df_dq_hz_per_pa'])
        self.assertAlmostEqual(-.01,data[2]['df_dq_hz_per_pa'])
        self.assertEqual('NORMAL_MATCHED',data[2]['migration_status'])

    def test_mkaero_coverage_physical_formula_and_print_rounding(self):
        row=root(100.)
        row['reduced_frequency']=round(math.pi*10/184.8393,4)
        check=k_coverage([row],1.,[.6],[.001,.1])[0]
        self.assertEqual('PASS',check['formula_status'])
        self.assertEqual('FAIL',check['coverage_status'])
        enlarged=expanded_k([row],1.,[.001,.1])
        self.assertGreaterEqual(max(enlarged),1.2*check['k_actual'])
        self.assertEqual('PASS',k_coverage([row],1.,[.6],enlarged)[0]['coverage_status'])

    def test_modal_truncation_checks_stable_branches_without_qf(self):
        old=[root(100.,-1.,10.)]
        new=[root(100.,-1.,10.05),root(100.,-1.,20.,shape=(0.,1.),point=2)]
        self.assertTrue(all(r['status']=='PASS' for r in compare_modal_roots(old,new)))
        new[0]['frequency_hz']=11.
        self.assertTrue(any(r['status']=='FAIL' for r in compare_modal_roots(old,new)))

    def test_modal_truncation_near_multiple_and_new_unstable_roots(self):
        old=[root(100.,shape=(1.,0.)),root(100.,shape=(0.,1.),point=2)]
        new=[root(100.,shape=(1.,1.)),root(100.,shape=(1.,-1.),point=2)]
        self.assertTrue(all(r['status']=='PASS' for r in compare_modal_roots(old,new)))
        new.append(root(100.,growth=1.,frequency=20.,shape=(0.,0.,1.),point=3))
        self.assertTrue(any(r['status']=='FAIL' for r in compare_modal_roots(old,new)))

    def test_density_deck_has_independent_subcase_per_pressure(self):
        from pyNastran.bdf.bdf import read_bdf
        config=ProjectConfig.from_json('project_config_sol145.json')
        settings=FlutterSettings.from_dict(config.flutter)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            for name in ('structure_model_modal','surface_beam_modal_coupling','caero_flutter_model'):
                (path/(name+'.bdf')).write_text('$ test\n')
            _,points=write_pressure_deck(config,settings,path,.6,30,[1000.,2000.],[.001,.1],1e-4)
            deck=read_bdf(str(path/'main_sol145.bdf'),xref=False,debug=False)
            velocities=[deck.flfacts[23000+3*s+2].factors[0] for s in points]
            self.assertEqual(velocities[0],velocities[1])
            self.assertEqual(2,len(deck.flutters))
            self.assertAlmostEqual(2*deck.flfacts[23003].factors[0],deck.flfacts[23006].factors[0])
            self.assertFalse(deck.trims)
            self.assertFalse(deck.spcs)
            self.assertFalse(deck.suport)

    def test_f06_units_density_and_info_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.f06'
            path.write_text(' SUBCASE 2\n POINT = 1 MACH NUMBER = .6 DENSITY RATIO = 2. METHOD = PK\n'
                            ' KFREQ VELOCITY\n .1 10. 100. -.1 2. -.6 12.\n\n'
                            ' *** INFO\n 101 0 56 0 0 0 2\n')
            rows=read_f06_roots(path,.5,units='english_ft')
            self.assertEqual(1,len(rows))
            self.assertEqual(2,rows[0]['subcase'])
            self.assertAlmostEqual(100*FT,rows[0]['velocity_m_s'])
            self.assertAlmostEqual(.5*(100*FT)**2,rows[0]['dynamic_pressure_pa'])
            with self.assertRaisesRegex(ValueError,'Missing requested'):
                read_f06_roots(path,.5,points={3:pressure_point(1.,.6,.5)})

    def test_damping_audit_covers_material_and_modal_damping(self):
        from Nastran.pynastran_adapter import new_bulk_model
        from pyNastran.bdf.case_control_deck import CaseControlDeck
        model=new_bulk_model()
        model.add_mat1(1,70e9,None,.33,rho=2700.)
        self.assertTrue(all(r['status']=='PASS' for r in damping_audit(model)))
        model.add_param('G',[.01])
        model.add_tabdmp1(9,[1.,10.],[.02,.02],Type='CRIT')
        model.case_control_deck=CaseControlDeck([])
        model.case_control_deck.create_new_subcase(1).add('SDAMPING',9,[],'STRESS-type')
        items={r['item'] for r in damping_audit(model) if r['status']=='FAIL'}
        self.assertTrue({'G','TABDMP1','SDAMPING'}.issubset(items))

    def test_benchmark_cli_does_not_require_aircraft_mesh(self):
        from main import _apply_solution_override
        config=ProjectConfig.from_json('project_config_sol145_benchmark.json')
        _apply_solution_override(config,'sol145_benchmark')
        self.assertEqual('sol145_benchmark',config.analysis_solution)
        self.assertFalse(config.sol103_enabled or config.sol144_enabled or config.sol145_enabled)
        self.assertFalse(benchmark_gate('nonexistent-benchmark-file.csv')[0])

    def test_benchmark_projection_keeps_bending_and_torsion_dofs(self):
        basis=np.zeros((2,1,6))
        basis[0,0,2]=1.
        basis[1,0,4]=1.
        real=SimpleNamespace(data=basis,node_gridtype=np.array([[100,1]]),
                             modes=[1,2],mode_cycles=[1.,2.])
        dynamic=np.zeros((1,1,6),dtype=complex)
        dynamic[0,0,2]=.3/math.sqrt(2)
        dynamic[0,0,4]=.7j/2
        vector=SimpleNamespace(data=dynamic,node_gridtype=np.array([[100,1]]),
                               isubcase=100,eigrs=[-1.],eigis=[20*math.pi])
        with patch('pyNastran.op2.op2.read_op2',side_effect=[SimpleNamespace(eigenvectors={1:real}),
                                                          SimpleNamespace(eigenvectors={100:vector})]):
            projector=ModalProjector('modal.op2',dofs=[(100,2),(100,4)],mass_matrix=np.diag([2.,4.]))
            rows=projector.attach('dynamic.op2',[root(100.)])
        self.assertEqual(2,rows[0]['dominant_mode'])
        self.assertAlmostEqual(.49/.58,rows[0]['modal_weights'][1])
        self.assertLess(rows[0]['modal_projection_residual'],1e-10)

    def test_pk_adaptation_preserves_official_physical_cards(self):
        from Nastran.flutter_benchmark import source_model,write_benchmark_pk
        from pyNastran.bdf.bdf import read_bdf
        config=ProjectConfig.from_json('project_config_sol145_benchmark.json')
        source=Path(config.flutter_benchmark['reference_deck'])
        if not source.exists():
            self.skipTest('MSC installed verification deck unavailable')
        model=source_model(source)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            write_benchmark_pk(model,path,[1000.,2000.],1.2,[.001,.1,1.],1e-4)
            adapted=read_bdf(str(path/'main_sol145.bdf'),xref=False,debug=False)
            self.assertEqual(model.masses[110].raw_fields(),adapted.masses[110].raw_fields())
            self.assertEqual(set(model.elements),set(adapted.elements))
            for eid in model.elements:
                self.assertEqual(model.elements[eid].raw_fields(),adapted.elements[eid].raw_fields())
            self.assertEqual(model.aero.raw_fields(),adapted.aero.raw_fields())
            for eid in model.caeros:
                self.assertEqual(model.caeros[eid].raw_fields(),adapted.caeros[eid].raw_fields())
            self.assertEqual('K',next(iter(model.flutters.values())).method)
            self.assertTrue(all(card.method=='PK' for card in adapted.flutters.values()))


if __name__=='__main__':
    unittest.main()
