import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.cbaero_control import add_control_coefficients, control_increment, prepare_units, surface_derivative
from Nastran.cbaero_hybrid import prepare_sources, trim_domain


class CaeroControlTests(unittest.TestCase):
    def test_body_and_wind_load_parts_reconstruct_all_six_native_coefficients(self):
        body=('CX','CY','CZ','CMX','CMY','CMZ')
        wind=('CD','CY-WIND','CL','CM-ROLL','CM-PITCH','CM-YAW')
        scales=np.array([-1.,1.,-1.,-2.,3.,-2.])
        base=np.arange(1.,7.);increment=base*2.
        rows=[]
        for frame,labels in (('BODY',body),('WIND',wind)):
            for i,label in enumerate(labels):
                scale=scales[i]*(-1 if frame=='WIND' and i in (0,2,3,5) else 1)
                rows.append(dict(coordinate_system=frame,coefficient=label,rigid=(base[i]+increment[i])/scale))
        add_control_coefficients(rows,dict(cbaero_baseline=base,caero_control_increment=increment),scales)
        for row in rows:
            self.assertAlmostEqual(row['cbaero_baseline']+row['caero_control_increment'],row['rigid'])
        self.assertEqual(rows[3]['cbaero_baseline'],-rows[9]['cbaero_baseline'])
        self.assertEqual(rows[5]['cbaero_baseline'],-rows[11]['cbaero_baseline'])

    def test_single_baseline_never_requests_twenty_degree_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            options=dict(control_effect_source='caero',cbaero_install=tmp,
                         sources=[dict(directory=str(root/'MA_elev_0'),elevator_deg=0.)])
            result=dict(fem=root/'missing.fem',lod=root/'missing.lod',
                        condition=dict(mach=4.,alpha_deg=0.,beta_deg=0.,q_pa=13406.99941))
            with patch('Nastran.cbaero_hybrid.export_fem',return_value=result) as export:
                records,meshes,_,_=prepare_sources(options,root,False)
            export.assert_called_once()
            self.assertEqual(export.call_args.args[0],root/'MA_elev_0')
            self.assertEqual(len(records),1)
            self.assertEqual(meshes,[])

    def test_legacy_configuration_keeps_two_point_source_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            options=dict(cbaero_install=tmp,sources=[dict(directory='zero',elevator_deg=0.),
                                                   dict(directory='twenty',elevator_deg=20.)])
            def exported(*args,**kwargs):
                return dict(fem=root/'missing.fem',lod=root/'missing.lod',
                            condition=dict(mach=4.,alpha_deg=0.,beta_deg=0.,q_pa=13406.99941))
            with patch('Nastran.cbaero_hybrid.export_fem',side_effect=exported) as export:
                records,_,_,_=prepare_sources(options,root,False)
            self.assertEqual(export.call_count,2)
            self.assertEqual([r['elevator_deg'] for r in records],[0.,20.])

    def test_caero_mode_rejects_secant_sources_and_unknown_mode(self):
        for source in ('caero','typo'):
            options=dict(control_effect_source=source,sources=[dict(elevator_deg=0.),dict(elevator_deg=20.)])
            with patch('Nastran.cbaero_hybrid.export_fem') as export:
                with self.assertRaises(ValueError):
                    prepare_sources(options,Path('.'),False)
                export.assert_not_called()

    def test_per_radian_sign_and_grid_reordering(self):
        derivative=np.zeros((4,6));derivative[0,2]=300.;derivative[2,0]=-100.
        step=np.deg2rad(1.)
        # A constant offset cancels in the central derivative.
        intercept=np.ones_like(derivative)*.3
        mapped,full=surface_derivative([10,20,30,40],[30,10],
                                       intercept-step*derivative,intercept+step*derivative,step)
        np.testing.assert_allclose(full,derivative,atol=1e-12)
        np.testing.assert_allclose(mapped,[[-100.,0.,0.],[0.,0.,300.]],atol=1e-12)

    def test_mapping_preserves_force_moment_and_virtual_work(self):
        from Nastran.cbaero_loads import resultant
        xyz=np.array([[0.,0.,0.],[1.,2.,0.],[3.,1.,.5]])
        derivative=np.zeros((3,6));derivative[:,:3]=[[2.,0.,7.],[-3.,1.,4.],[0.,2.,-1.]]
        mapped,_=surface_derivative([10,20,30],[30,10,20],-derivative*.1,derivative*.1,.1)
        np.testing.assert_allclose(resultant(xyz[[2,0,1]],mapped),resultant(xyz,derivative[:,:3]))
        shift=np.array([.1,.2,.3]);spin=np.array([.01,-.03,.04])
        self.assertAlmostEqual(float(np.sum(mapped*(shift+np.cross(spin,xyz[[2,0,1]])))),
                               float(np.sum(derivative[:,:3]*(shift+np.cross(spin,xyz)))))

    def test_non_surface_loads_and_nodal_moments_cannot_be_discarded(self):
        for row,col in ((1,2),(0,4)):
            derivative=np.zeros((2,6));derivative[row,col]=1.
            with self.assertRaisesRegex(ValueError,'unmapped GRID loads or nodal moments'):
                surface_derivative([10,20],[10],-derivative,derivative,1.)

    def test_missing_identity_nonfinite_and_zero_derivative_fail(self):
        for ids,surface,data in (([10,10],[10],np.ones((2,6))),
                                 ([10,20],[30],np.ones((2,6))),
                                 ([10,20],[10],np.full((2,6),np.nan)),
                                 ([10,20],[10],np.zeros((2,6)))):
            with self.assertRaises(ValueError):
                surface_derivative(ids,surface,-data,data,.01)

    def test_caero_limit_status_has_no_secant_extrapolation_fields(self):
        within=trim_domain(np.deg2rad(-29.),False,30.,control_effect_source='caero')
        beyond=trim_domain(np.deg2rad(-35.),False,30.,control_effect_source='caero')
        self.assertEqual(within['diagnostic_status'],'CAERO_LINEAR_CONTROL')
        self.assertEqual(within['elevator_limit_status'],'WITHIN_LIMIT')
        self.assertEqual(beyond['elevator_limit_status'],'OUTSIDE_LIMIT')
        self.assertAlmostEqual(beyond['elevator_deg'],-35.)
        self.assertFalse(any('weight' in k or 'extrapolat' in k for k in beyond))

    def test_native_load_decomposition_retains_printed_angle_uncertainty(self):
        f0=np.array([[100.,0.,-40000.],[20.,1.,3000.]])
        fd=np.array([[0.,0.,50000.],[0.,0.,-2000.]])
        actual_delta=-.202685688
        actual=f0+fd*actual_delta
        inc,state=control_increment(f0,fd,actual,-.2026857,5e-8)
        np.testing.assert_allclose(f0+inc,actual,atol=1e-12)
        self.assertEqual(state['elevator_print_half_width_rad'],5e-8)
        self.assertLess(state['control_load_reconstruction_relative_error'],3e-6)
        with self.assertRaisesRegex(ValueError,'printed angle'):
            control_increment(f0,fd,actual,-.2,5e-8)

    def test_single_precision_input_cannot_be_inverted_to_a_more_precise_angle(self):
        q=13406.99941
        f0=np.array([[1e6+.123,2e5,-1e6-.654],[3e5,0.,7e5+.345]])
        fd=np.array([[0.,0.,20.],[0.,0.,30.]])
        base=(f0/q).astype(np.float32).astype(float)*q
        unit=((f0+fd)/q).astype(np.float32).astype(float)*q
        actual=base+.123456789*(unit-base)
        inc,state=control_increment(f0,fd,actual,.1234568,5e-8)
        np.testing.assert_allclose(f0+inc,actual,atol=1e-10)
        self.assertLess(state['control_load_reconstruction_relative_error'],3e-6)
        self.assertNotIn('load_consistent_elevator_rad',state)

    def test_angle_precision_cannot_hide_wrong_load_distribution(self):
        f0=np.zeros((2,3));fd=np.array([[0.,0.,10.],[0.,0.,20.]])
        actual=fd*.1;actual[0,0]=1.
        with self.assertRaisesRegex(ValueError,'control distribution'):
            control_increment(f0,fd,actual,.1,5e-8)

    def test_prepare_native_units_contains_controls_and_free_pitch_acceleration(self):
        from pyNastran.bdf.bdf import BDF
        control=SimpleNamespace(aesurf_id=6001,label='ELEV',left_cid=2,left_aelist_id=1100,
            right_cid=None,right_aelist_id=None,eff=1.,ldw='LDW',crefc=1.,crefs=1.,
            pllim=-np.pi/6,pulim=np.pi/6)
        aero=SimpleNamespace(controls=[control])
        config=ProjectConfig()
        config.q_inf=13406.99941
        config.aepress_mach=4.
        config.bdf_field_format='large'
        config.aestat_variables=[dict(id=i,label=label) for i,label in enumerate(
            ('ANGLEA','PITCH','URDD3','URDD5'),5001)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('Nastran.caero_model.write_caero_aerodynamic_model'), \
                    patch('Nastran.cbaero_control.write_job',return_value=config), \
                    patch('Nastran.cbaero_hybrid_native.run_job') as run:
                units=prepare_units(config,root,aero,29184)
                run.assert_not_called()
            self.assertEqual([d for d,_ in units],[-1.,1.,-.5,.5])
            p=root/'control_29184/minus_1p0/trim.bdf'
            model=BDF(debug=False);model.read_bdf(str(p),xref=False,punch=True)
            self.assertIn(6001,model.aesurf)
            trim=model.trims[config.trim_id]
            self.assertEqual(trim.aeqr,0.)
            self.assertEqual(trim.labels,['ANGLEA','PITCH','ELEV'])
            self.assertAlmostEqual(trim.uxs[-1],np.deg2rad(-1.))
            self.assertFalse((root/'jobs').exists())

    def test_each_flexible_mesh_reads_its_own_control_database(self):
        from Nastran.cbaero_control import run_control_cases
        aero=SimpleNamespace(aeros_rcsid=0,aeros_reference_values=(1.,2.,3.),coordinate_cards=[],
                             controls=[SimpleNamespace(left_cid=2)])
        surface=SimpleNamespace(physical_regions=np.array([4]))
        matrices=[];databases={}
        def job(config,directory,*args,**kwargs):
            databases[Path(directory).name]=kwargs.get('rigid_database')
            return SimpleNamespace(output_dir=str(directory))
        def operator(units,config,root,model,ids,mass,aero,count):
            return np.full((1,3),float(count)),dict(resultant_per_rad=list(range(6)),
                body_coefficients_per_rad=list(range(6)),half_step_relative_error=None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);summary=dict(cases={})
            with patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
                    patch('Nastran.cbaero_control.solve_derivative',side_effect=operator), \
                    patch('Nastran.cbaero_control.write_external_mesh',side_effect=lambda *a,**k:matrices.append(a[8])), \
                    patch('Nastran.cbaero_control.write_job',side_effect=job), \
                    patch('Nastran.cbaero_hybrid_run.native_pilot',return_value={'status':'PASS'}), \
                    patch('Nastran.cbaero_hybrid_run.solve_or_reuse',return_value=False), \
                    patch('Nastran.cbaero_hybrid_run.read_case',return_value={'status':'PASS'}), \
                    patch('Nastran.caero_model.write_caero_aerodynamic_model'), \
                    patch('Nastran.caero_model.write_caero_trim'), \
                    patch('Nastran.cbaero_hybrid._summary'), \
                    patch('Nastran.cbaero_hybrid_report.publish'):
                run_control_cases(ProjectConfig(q_inf=13406.99941,caero_mesh_convergence_enabled=True,
                    sol144_cbaero_hybrid={'tolerance_verification_enabled':True}),{},root,None,[1],{},surface,
                                  np.zeros((1,3)),{7296:aero,29184:aero},summary,True)
            np.testing.assert_array_equal(matrices[0],np.full((1,3),7296.))
            np.testing.assert_array_equal(matrices[1],np.full((1,3),29184.))
            self.assertEqual(databases['mesh_7296'],root/'rigid_aero_7296/main_sol144.MASTER')
            self.assertEqual(databases['mesh_29184'],root/'rigid_aero_29184/main_sol144.MASTER')
            self.assertEqual(databases['tolerance_7296_1e-9'],databases['mesh_7296'])

    def test_prepare_only_does_not_call_native_pilot_or_derive_operator(self):
        from Nastran.cbaero_control import run_control_cases
        summary={}
        with patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
                patch('Nastran.cbaero_control.solve_derivative') as solve, \
                patch('Nastran.cbaero_hybrid_run.native_pilot') as pilot:
            run_control_cases(None,{},Path('.'),None,[],{},None,None,{7296:None},summary,False)
            solve.assert_not_called();pilot.assert_not_called()
        self.assertEqual(summary['status'],'PREPARED_NOT_RUN')

    def test_native_control_failure_does_not_fall_back_to_secant(self):
        from Nastran.cbaero_control import run_control_cases
        with patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
                patch('Nastran.cbaero_control.solve_derivative',side_effect=ValueError('unit failed')), \
                patch('Nastran.cbaero_hybrid_run.native_pilot',return_value={'status':'PASS'}), \
                patch('Nastran.cbaero_hybrid._summary'), \
                patch('Nastran.cbaero_hybrid.prepare_loads') as secant:
            with self.assertRaisesRegex(ValueError,'unit failed'):
                run_control_cases(None,{},Path('.'),None,[],{},None,None,{7296:None},{},True)
            secant.assert_not_called()

    def test_caero_report_separates_load_sources_without_secant_labels(self):
        from Nastran.cbaero_hybrid_report import report_caero_control
        deformation=dict(max_native_translation_m=.01,max_coupled_rigid_fit_residual_m=.001,
            min_raw_chord_rotation_deg=-.02,max_raw_chord_rotation_deg=.01,
            left_max_relative_twist_deg=-.003,right_max_relative_twist_deg=-.002)
        case=dict(elevator_limit_status='WITHIN_LIMIT',elevator_margin_deg=20.,elevator_deg=-10.,
            upward_load_factor=-.1,final_relative_equation_residual=1e-10,max_native_iterations=4,
            force_balance_relative_error=1e-12,
            forces={k:[0.]*6 for k in ('cbaero_baseline','caero_control_increment','rigid','elastic_increment','total')})
        names=('mesh_7296','mesh_29184','tolerance_1e-9')
        results=[(n,None,case) for n in names]
        summary=dict(status='PASS',mesh_status='PASS',tolerance_status='PASS',
            flight_condition=dict(q_pa=13406.99941,p_inf_pa=1197.917969),
            model_size={'GRID':3},modal={'status':'PASS'},source_warning='SOURCE_RUN_COMPLETION_UNCONFIRMED',
            aeros_reference=dict(area_m2=3.,chord_m=1.,span_m=2.),
            control_effect={'7296':dict(half_step_relative_error=None,resultant_per_rad=[0.]*6)},
            cases={n:dict(deformation=deformation) for n in names})
        with tempfile.TemporaryDirectory() as tmp,patch('Nastran.cbaero_hybrid_report.contributions',return_value=[]):
            root=Path(tmp)
            report_caero_control(root,dict(mass_kg=100.,cg_m=[0.,0.,0.]),results,summary)
            text=(root/'results_analysis/cbaero_hybrid_trim_report.md').read_text(encoding='utf-8')
        self.assertIn('CAERO_LINEAR_CONTROL',text)
        self.assertIn('CAERO舵偏增量',text)
        self.assertIn('CBAERO基准',text)
        self.assertNotIn('CONCEPT_DIAGNOSTIC_EXTRAPOLATED',text)
        self.assertNotIn('weight_elev_',text)


if __name__=='__main__':
    unittest.main()
