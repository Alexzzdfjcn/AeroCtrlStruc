
from Nastran.output_layout import read_result_text
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from config import ProjectConfig
from Nastran.analysis_sequence import solution_order
from Nastran.caero_flutter_mesh import (coarse_mesh, fine_mesh, geometry_audit, quality_audit,
                                       wake_audit, _tip_regions)
from Nastran.caero_model import CaeroModel, CaeroPatch, write_caero_aerodynamic_model
from Nastran.flutter import FlutterSettings
from Nastran.flutter_density import compare_modal_roots, write_pressure_deck
from Nastran.flutter_mesh_convergence import compare_responses
from Nastran.flutter_responses import (critical_responses, design_summary, input_signature,
    read_mesh_admission, require_aero_method, training_rows, verification_inputs)
from Nastran.flutter_search import adaptive_search


def rectangle(name='l_wing', eid=100, set_id=200, x=0., span=3., chord=4., nspan=4):
    return CaeroPatch(name,eid,300,(x,0.,0.),(x,span,0.),chord,chord,nspan,8,
                      list(range(eid,eid+nspan*8)),400,set_id,set_id+100,span*chord)


def grid(*patches):
    return CaeroModel(patches=list(patches),aeros_reference_values=(4.,6.,24.),
                      spline_structural_nodes={p.set_id:[1,2,3,4] for p in patches})


def root(q=100., frequency=10., g=-.001, shape=(1.,0.), branch=7):
    return dict(mach=.6,subcase=int(q),velocity_m_s=184.8393,density_kg_m3=.52517,
                dynamic_pressure_pa=q,frequency_hz=frequency,nastran_damping_g=g,
                reduced_frequency=math.pi*frequency*4./184.8393,
                eigenvalue_real=g*math.pi*frequency,eigenvalue_imag=2*math.pi*frequency,
                P_RB=0.,P_EL=1.,root_type='oscillatory',root_class='ELASTIC_COMPLEX',
                branch=branch,dominant_mode=branch,coefficients=np.asarray(shape,dtype=complex))


class FlutterMeshTests(unittest.TestCase):
    def setUp(self):
        self.config = ProjectConfig.from_json('project_config_sol145_aero_mesh_convergence.json')

    def test_dedicated_interface_preserves_existing_default(self):
        self.assertEqual([103,145],solution_order(self.config))
        self.assertEqual('sol103_then_sol145',ProjectConfig.from_json('project_config_sol145.json').analysis_solution)
        settings=FlutterSettings.from_dict(self.config.flutter)
        self.assertEqual([50],settings.mode_counts)
        self.assertEqual('TCUB',settings.pk_interpolation)

    def test_coarse_reverses_refinement_and_fine_preserves_parent_geometry_and_sets(self):
        medium=grid(rectangle())
        original=copy.deepcopy(medium)
        coarse=coarse_mesh(medium,self.config)
        self.assertEqual(8,sum(len(p.box_ids) for p in coarse.patches))
        fine=fine_mesh(medium,self.config,100.,100.)
        self.assertGreaterEqual(sum(len(p.box_ids) for p in fine.patches),128)
        self.assertTrue(all(r['status']=='PASS' for r in geometry_audit(coarse,medium)))
        self.assertTrue(all(r['status']=='PASS' for r in geometry_audit(fine,medium)))
        self.assertTrue(all(r['status']=='PASS' for r in quality_audit(fine,medium,100.,100.)))
        self.assertEqual(original,medium)
        self.assertEqual(len(fine.patches),len({p.set_id for p in fine.patches}))
        for p in fine.patches:
            self.assertEqual(100,p.parent_eid)
            self.assertEqual([1,2,3,4],fine.spline_structural_nodes[p.set_id])

    def test_wake_coordination_keeps_both_parent_boundaries_and_alignment(self):
        medium=grid(rectangle(),rectangle('l_aileron',1000,201,x=4.,chord=1.,nspan=12))
        fine=fine_mesh(medium,self.config,100.,100.)
        self.assertTrue(all(r['status']=='PASS' for r in geometry_audit(fine,medium)))
        self.assertTrue(all(r['status']=='PASS' for r in wake_audit(fine,medium)))

    def test_tip_exception_is_area_limited_and_does_not_waive_chord_audit(self):
        taper=rectangle('l_aileron',1000,201,x=4.,span=.176,chord=1.,nspan=10)
        taper.x12=.001
        taper.area=.176*(1.+.001)/2
        main=rectangle('l_aileron',2000,202,x=4.,span=2.7,chord=1.,nspan=8)
        main.p1=(4.,.176,0.)
        main.p4=(4.,2.876,0.)
        model=grid(rectangle(),taper,main)
        regions,area=_tip_regions(model,'l_aileron')
        self.assertTrue(regions)
        self.assertLessEqual(area,.001*(taper.area+main.area))
        taper.span_fractions=[0.,.01,1.]
        taper.nspan=2
        taper.box_ids=list(range(1000,1016))
        audit=wake_audit(model,model)
        self.assertTrue(any(r['status']=='WARN_TIP_ALIGNMENT' for r in audit))
        self.assertTrue(any(r['status']=='FAIL' for r in quality_audit(model,model,1000.,100.)))
        self.assertFalse(_tip_regions(grid(taper),'l_aileron')[0])

    def test_geometry_and_node_selection_changes_fail_invariance(self):
        medium=grid(rectangle())
        fine=fine_mesh(medium,self.config,100.,100.)
        fine.spline_structural_nodes[fine.patches[0].set_id]=[1,2,3,5]
        self.assertEqual('FAIL',geometry_audit(fine,medium)[0]['status'])
        fine=coarse_mesh(medium,self.config)
        fine.patches[0].x12+=.1
        self.assertEqual('FAIL',geometry_audit(fine,medium)[0]['status'])

    def test_finite_budget_and_invalid_frequency_stop_generation(self):
        medium=grid(rectangle())
        with self.assertRaisesRegex(ValueError,'budget'):
            fine_mesh(medium,self.config,1e8,100.)
        for f,v in [(0.,100.),(10.,float('nan'))]:
            with self.assertRaises(ValueError):
                fine_mesh(medium,self.config,f,v)

    def test_child_writer_inherits_spline_parameters_and_tcub_is_not_silently_coerced(self):
        from pyNastran.bdf.bdf import read_bdf
        fine=fine_mesh(grid(rectangle()),self.config,20.,100.)
        self.config.caero_set_id_offset=200
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            write_caero_aerodynamic_model(fine,None,self.config,path/'caero_flutter_model.bdf',dynamic_density=.52517)
            model=read_bdf(str(path/'caero_flutter_model.bdf'),punch=True,xref=False,debug=False)
            self.assertEqual(len(fine.patches),len(model.splines))
            for spline in model.splines.values():
                self.assertEqual('IPS',spline.method)
                self.assertEqual('BOTH',spline.usage)
                self.assertEqual(0.,spline.dz)
                self.assertEqual([1,2,3,4],model.sets[spline.setg].ids)
            settings=FlutterSettings.from_dict(self.config.flutter)
            write_pressure_deck(self.config,settings,path,.6,50,[100.,150.,200.,250.],[1e-5,.1,1.],1e-5)
            self.assertIn('TCUB',read_result_text(path/'flutter_parameters.bdf'))
            _,points=write_pressure_deck(self.config,settings,path,.6,50,[100.,150.,200.,250.],
                                        [1e-5,.1,1.],1e-5,verification_epsilon=1e-6)
            parameters=read_bdf(str(path/'flutter_parameters.bdf'),punch=True,xref=False,debug=False)
            self.assertEqual(8,len(points))
            for sid in range(1,5):
                self.assertEqual(points[sid]['dynamic_pressure_pa'],points[sid+4]['dynamic_pressure_pa'])
                self.assertEqual(1e-5,parameters.flutters[25000+sid].epsilon)
                self.assertEqual(1e-6,parameters.flutters[25004+sid].epsilon)


class FlutterResponseTests(unittest.TestCase):
    def test_matching_uses_shapes_and_near_repeated_subspaces(self):
        old=[root(shape=(1.,0.),branch=7),root(shape=(0.,1.),branch=8)]
        new=[root(shape=(0.,1j),branch=7),root(shape=(1j,0.),branch=8)]
        comparison=compare_modal_roots(old,new,mac_min=.95,g_absolute=1e-8,check_sign=True)
        self.assertTrue(all(r['status']=='PASS' for r in comparison))
        new=[root(shape=(1.,1.),branch=7),root(shape=(1.,-1.),branch=8)]
        comparison=compare_modal_roots(old,new,mac_min=.95,g_absolute=1e-8,check_sign=True)
        self.assertTrue(all(r['status']=='PASS' for r in comparison))
        self.assertEqual('near_multiple_subspace',comparison[0]['match_type'])

    def test_missing_root_and_near_zero_sign_disagreement_never_pass(self):
        old=[root(branch=7),root(shape=(0.,1.),branch=8)]
        self.assertEqual('FAIL',compare_modal_roots(old,[old[0]])[0]['status'])
        for a,b in [(-1e-9,1e-9),(-1e-9,-1e-9),(-.01,.01)]:
            comparison=compare_modal_roots([root(g=a)],[root(g=b)],mac_min=.95,g_absolute=1e-8,check_sign=True)
            self.assertEqual('FAIL',comparison[0]['status'])
            self.assertEqual('UNRESOLVED_NEAR_ZERO' if abs(a)<1e-8 else 'SIGN_MISMATCH',
                             comparison[0]['stability_sign_status'])

    def test_four_critical_metrics_require_actual_points(self):
        rows=[root(q=100.*factor) for factor in (1.,1.5,2.,2.5)]
        self.assertTrue(all(r['status']=='PASS' for r in critical_responses(rows,100.)))
        self.assertEqual('MISSING_ACTUAL_POINT',critical_responses(rows[:-1],100.)[-1]['status'])
        self.assertTrue(all(r['status']=='PASS' for r in compare_responses(rows,rows,100.)))
        _,_,history,_=adaptive_search(lambda qs:[dict(root(q=q),branch_mac=1.) for q in qs],100.,required_factors=(1.,1.5,2.,2.5))
        self.assertTrue(history)

    def test_fine_growing_mixed_root_blocks_an_otherwise_identical_response(self):
        rows=[root(q=100.*factor) for factor in (1.,1.5,2.,2.5)]
        mixed=dict(root(),P_EL=.5,P_RB=.5,eigenvalue_real=.01)
        checks=compare_responses(rows,rows+[mixed],100.)
        self.assertEqual('FAIL',checks[1]['status'])
        self.assertTrue(all(r['status']=='PASS' for r in checks if r['check']=='critical_response'))

    def test_censored_training_and_design_bounds_are_separate_from_rigid_stability(self):
        summaries=[]
        responses=[]
        for mach in (.6,.8,.9,.95):
            summaries.append(dict(mach=mach,q_op=100.,q_f='',qf_elastic_lower_bound=250.,
                g_crit_at_qreq=-mach/100.,elastic_flutter_status='RIGHT_CENSORED',
                rigid_body_status='GROWING_REAL_ROOT',aero_mesh_convergence='PASS',elastic_response_verified=True))
            responses.extend(dict(mach=mach,**r) for r in critical_responses([root(q=100.*f) for f in (1.,1.5,2.,2.5)],100.))
        design=design_summary(summaries)
        self.assertAlmostEqual(-.006,design['G_ASE'])
        self.assertEqual('',design['R_f_min'])
        self.assertEqual(2.5,design['R_f_min_lower_bound'])
        training,excluded=training_rows(summaries,responses,'baseline')
        self.assertEqual(8,len(training))
        self.assertEqual(8,len(excluded))
        self.assertTrue(all(r['q_f']=='' for r in training))
        self.assertTrue(all(r['rigid_body_status']=='GROWING_REAL_ROOT' for r in training))
        summaries[1]['elastic_response_verified']=False
        design=design_summary(summaries)
        self.assertEqual('',design['G_ASE'])
        self.assertEqual('',design['R_f_min_lower_bound'])
        self.assertIn('0.8',design['detail'])
        self.assertIn('Missing required Mach: [0.6, 0.8]',design_summary([])['detail'])

    def test_mesh_admission_rejects_changed_structure_solver_and_high_mach(self):
        settings=FlutterSettings.from_dict({'pk_interpolation':'TCUB','epsilon':1e-5,'verification_epsilon':1e-6})
        hashes={name:'digest' for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf')}
        inputs=verification_inputs(settings,hashes,'geometry')
        with tempfile.TemporaryDirectory() as directory:
            settings.mesh_convergence_manifest='manifest.json'
            config=SimpleNamespace(base_dir=Path(directory))
            (config.base_dir/'manifest.json').write_text(json.dumps(dict(status='PASS',
                input_signature=input_signature(inputs),k_values=[1e-5,1.],machs=[dict(mach=.6,status='PASS')])) )
            self.assertEqual('PASS',read_mesh_admission(config,settings,hashes,'geometry',.6,50)['status'])
            for geometry,mach,count in [('changed',.6,50),('geometry',.9,50),('geometry',.6,30)]:
                self.assertEqual('UNVERIFIED',read_mesh_admission(config,settings,hashes,geometry,mach,count)['status'])
            settings.epsilon=1e-4
            self.assertEqual('UNVERIFIED',read_mesh_admission(config,settings,hashes,'geometry',.6,50)['status'])

    def test_unimplemented_backend_does_not_fall_back(self):
        settings=FlutterSettings.from_dict({'aero_method_by_mach':{'0.6':'dlm','0.8':'zona51'}})
        self.assertEqual('dlm',require_aero_method(settings,.6))
        with self.assertRaisesRegex(NotImplementedError,'NOT_IMPLEMENTED'):
            require_aero_method(settings,.8)


if __name__=='__main__':
    unittest.main()
