import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.cbaero_hybrid_native import write_trim
from Nastran.cbaero_one_g import (validate_trim_mode,check_trim_state,decompose_loads,
                                 coefficient_vector,add_coefficients,run_cases)


class OneGTests(unittest.TestCase):
    def test_fixed_load_factor_deck_has_free_alpha_elevator_and_correct_sign(self):
        from pyNastran.bdf.bdf import BDF
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'trim.bdf'
            write_trim(p,13406.99941,alpha=None,upward_load_factor=1.)
            model=BDF(debug=False);model.read_bdf(str(p),punch=True,xref=False)
            trim=model.trims[1]
            self.assertEqual(trim.labels,['PITCH','URDD3','URDD5'])
            self.assertEqual(trim.uxs,[0.,-1.,0.])
            self.assertEqual(trim.aeqr,1.)
            self.assertAlmostEqual(model.params['AUNITS'].values[0],1/9.80665)
            write_trim(p,13406.99941)
            model=BDF(debug=False);model.read_bdf(str(p),punch=True,xref=False)
            self.assertEqual(model.trims[1].labels,['ANGLEA','PITCH','URDD5'])

    def test_overconstrained_alpha_or_free_pitch_are_rejected(self):
        for kwargs in (dict(alpha=0.),dict(alpha=None,free_pitch_acceleration=True)):
            with self.assertRaises(ValueError):write_trim(Path('unused.bdf'),1.,upward_load_factor=1.,**kwargs)

    def test_full_flexible_one_g_deck_preserves_aerodynamic_states_and_control(self):
        from pyNastran.bdf.bdf import BDF
        config=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g.json')
        control=SimpleNamespace(aesurf_id=6001,label='ELEV',left_cid=2,left_aelist_id=1100,
            right_cid=None,right_aelist_id=None,eff=1.,ldw='LDW',crefc=1.,crefs=1.,pllim=-.5,pulim=.5)
        aero=SimpleNamespace(controls=[control],aeros_rcsid=0,coordinate_cards=[],aeros_reference_values=(1.,2.,3.))
        surface=SimpleNamespace(xyz=np.zeros((1,3)),physical_regions=np.array([4]))
        def derivative(*args,variable,**kwargs):
            values=[0.,0.,1.,0.,0.,0.] if variable=='ANGLEA' else [0.,0.,0.,0.,1.,0.]
            return np.zeros((1,3)),dict(variable=variable,resultant_per_rad=values,
                body_coefficients_per_rad=[0.]*6,half_step_relative_error=0.)
        with tempfile.TemporaryDirectory() as tmp, \
             patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
             patch('Nastran.cbaero_control.solve_derivative',side_effect=derivative), \
             patch('Nastran.cbaero_one_g.pilot',return_value={'status':'PASS'}), \
             patch('Nastran.cbaero_one_g.write_external_mesh'), \
             patch('Nastran.caero_model.write_caero_aerodynamic_model'), \
             patch('Nastran.cbaero_one_g.write_job',side_effect=lambda c,d,*a,**kw:SimpleNamespace(output_dir=str(d))), \
             patch('Nastran.cbaero_hybrid_run.solve_or_reuse',return_value=False), \
             patch('Nastran.cbaero_hybrid_run.read_case',return_value={'status':'PASS'}), \
             patch('Nastran.cbaero_hybrid_report.publish'):
            root=Path(tmp);(root/'results_analysis').mkdir()
            run_cases(config,config.sol144_cbaero_hybrid,root,None,[1],
                {'mass_kg':1.,'cg_m':[0.,0.,0.]},surface,np.zeros((1,3)),{7296:aero},{'cases':{}},True)
            model=BDF(debug=False);model.read_bdf(str(root/'mesh_7296/caero_trim.bdf'),punch=True,xref=False)
            self.assertEqual({s.label for s in model.aestats.values()},{'ANGLEA','PITCH','URDD3','URDD5'})
            self.assertEqual(model.aesurf[6001].label,'ELEV')
            trim=model.trims[config.trim_id]
            self.assertEqual(trim.labels,['PITCH','URDD3','URDD5'])
            self.assertEqual(trim.uxs,[0.,-1.,0.]);self.assertEqual(trim.aeqr,1.)
            self.assertAlmostEqual(trim.q,config.q_inf)

    def test_mode_validation_and_legacy_default(self):
        validate_trim_mode({})
        validate_trim_mode(dict(trim_mode='fixed_load_factor',target_upward_load_factor=1.,control_effect_source='caero'))
        for options in (dict(trim_mode='bad'),dict(trim_mode='fixed_load_factor'),
            dict(trim_mode='fixed_load_factor',target_upward_load_factor=np.nan,control_effect_source='caero')):
            with self.assertRaises(ValueError):validate_trim_mode(options)

    def test_native_free_fixed_states_and_one_g_sign(self):
        values=dict(ANGLEA=.1,ELEV=-.2,URDD3=-1.,PITCH=0.,URDD5=0.)
        rows=[dict(label=k,state='FREE' if k in ('ANGLEA','ELEV') else 'FIXED') for k in values]
        check_trim_state(values,rows,1.)
        with self.assertRaises(ValueError):check_trim_state(dict(values,URDD3=1.),rows,1.)
        rows[0]['state']='FIXED'
        with self.assertRaises(ValueError):check_trim_state(values,rows,1.)

    def test_two_angle_reconstruction_and_separate_roundoff(self):
        f0=np.array([[1e6,0.,-2e5],[2e6,0.,-3e5]])
        fa=np.array([[0.,0.,3e5],[0.,0.,2e5]])
        fd=np.array([[0.,0.,1e5],[0.,0.,-2e5]])
        values=dict(ANGLEA=.1234568,ELEV=-.2234568)
        rows=[dict(label=k,raw_value=f'{v:.6E}') for k,v in values.items()]
        actual=f0+fa*.123456789+fd*(-.223456789)+.01
        parts,state=decompose_loads(f0,fa,fd,actual,values,rows)
        np.testing.assert_allclose(sum(parts.values()),actual,atol=1e-10)
        self.assertGreater(np.linalg.norm(parts['rigid_reconstruction_residual']),0.)
        self.assertLess(state['rigid_reconstruction_relative_error'],state['rigid_reconstruction_allowed'])
        with self.assertRaises(ValueError):decompose_loads(f0,fa,fd,actual,dict(ANGLEA=.2,ELEV=.1),rows)

    def test_nonzero_alpha_wind_rotation_and_body_axes(self):
        f=np.array([10.,2.,100.,3.,4.,5.]);alpha=.2
        b=coefficient_vector(f,1.,(1.,1.,1.),alpha,'BODY')
        w=coefficient_vector(f,1.,(1.,1.,1.),alpha,'WIND')
        np.testing.assert_allclose(b,[-10,2,-100,-3,4,-5])
        self.assertAlmostEqual(w[0],10*np.cos(alpha)+100*np.sin(alpha))
        self.assertAlmostEqual(w[2],100*np.cos(alpha)-10*np.sin(alpha))
        self.assertAlmostEqual(np.linalg.norm(w[:3]),np.linalg.norm(f[:3]))

    def test_native_wind_reference_must_match_actual_trim_angle(self):
        f=np.array([10.,0.,100.,0.,0.,0.]);forces={k:f for k in (
            'rigid','elastic_increment','total','cbaero_baseline','caero_alpha_increment',
            'caero_control_increment','rigid_reconstruction_residual')}
        row=dict(coordinate_system='WIND',coefficient='CL')
        expected=100.*np.cos(.2)-10.*np.sin(.2)
        for key in ('rigid','elastic_increment','elastic_total'):
            row[key]=float(f'{expected:.6E}');row[key+'_raw']=f'{expected:.6E}'
        add_coefficients([row],forces,1.,(1.,1.,1.),.2)
        self.assertAlmostEqual(row['native_rigid'],expected,places=4)
        self.assertEqual(row['native_wind_reference'],'TRIM_ALPHA')
        self.assertAlmostEqual(row['rigid'],expected)
        row['rigid']=13.
        with self.assertRaises(ValueError):add_coefficients([row],forces,1.,(1.,1.,1.),.2)

    def test_prepare_only_and_pilot_failure_do_not_run_full_cases(self):
        summary={};options=dict(target_upward_load_factor=1.)
        with patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
             patch('Nastran.cbaero_one_g.pilot') as pilot, \
             patch('Nastran.cbaero_control.solve_derivative') as derivative:
            run_cases(None,options,Path('.'),None,[],{},None,None,{7296:None},summary,False)
            pilot.assert_not_called();derivative.assert_not_called()
        self.assertEqual(summary['status'],'PREPARED_NOT_RUN')
        with patch('Nastran.cbaero_control.prepare_units',return_value=[]), \
             patch('Nastran.cbaero_one_g.pilot',side_effect=ValueError('pilot failed')), \
             patch('Nastran.cbaero_control.solve_derivative') as derivative:
            with self.assertRaisesRegex(ValueError,'pilot failed'):
                run_cases(None,options,Path('.'),None,[],{},None,None,{7296:None},{},True)
            derivative.assert_not_called()

    def test_one_g_configuration_preserves_actual_mass_and_old_output(self):
        old=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid.json')
        new=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g.json')
        self.assertNotEqual(old.output_dir,new.output_dir)
        self.assertEqual(old.sol144_cbaero_hybrid.get('trim_mode','fixed_alpha'),'fixed_alpha')
        self.assertEqual(new.sol144_cbaero_hybrid['target_upward_load_factor'],1.)
        self.assertEqual(new.sol144_cbaero_hybrid['structure_source'],old.sol144_cbaero_hybrid['structure_source'])
        self.assertEqual(new.mass_cases,{})

    def test_alpha_unit_pair_is_in_radians_with_zero_elevator(self):
        from Nastran.cbaero_control import prepare_units
        from pyNastran.bdf.bdf import BDF
        c=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g.json')
        control=SimpleNamespace(aesurf_id=6001,label='ELEV',left_cid=2,left_aelist_id=1100,
            right_cid=None,right_aelist_id=None,eff=1.,ldw='LDW',crefc=1.,crefs=1.,pllim=-.5,pulim=.5)
        with tempfile.TemporaryDirectory() as tmp,patch('Nastran.caero_model.write_caero_aerodynamic_model'), \
             patch('Nastran.cbaero_control.write_job',return_value=c):
            root=Path(tmp);prepare_units(c,root,SimpleNamespace(controls=[control]),29184,variable='ANGLEA')
            model=BDF(debug=False);model.read_bdf(str(root/'alpha_29184/plus_0p5/trim.bdf'),punch=True,xref=False)
            trim=model.trims[c.trim_id]
            self.assertAlmostEqual(trim.uxs[0],np.deg2rad(.5))
            self.assertEqual(trim.uxs[-1],0.);self.assertEqual(trim.aeqr,0.)

    def test_modal_reuse_follows_the_verified_original_native_directory(self):
        import json
        from Nastran.cbaero_hybrid_run import common_structure_modal
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'new';reference=base/'reference';original=base/'original'
            for p in (root,reference/'results_analysis',original/'sol103'):p.mkdir(parents=True)
            for p in (root/'structure.bdf',reference/'structure.bdf',original/'structure.bdf'):
                p.write_text('$ Identical structure\n')
            (original/'sol103/main_sol103.bdf').write_text('SOL 103\n')
            for ext,text in (('f06','END OF JOB'),('f04','done'),('log','Analysis complete 0'),('op2','binary')):
                (original/f'sol103/main_sol103.{ext}').write_text(text)
            saved=dict(modal=dict(reused_native=True,source_directory=str(original/'sol103'),
                                  structure_path=str(original/'structure.bdf')))
            (reference/'results_analysis/analysis_summary.json').write_text(json.dumps(saved))
            c=ProjectConfig();c.sol144_cbaero_hybrid=dict(reference_result_dir=str(reference))
            with patch('Nastran.shell_wingbox_sensitivity.read_native_modal',return_value=({'status':'PASS'},[],None)), \
                 patch('Nastran.structure_native._native_job') as run:
                state,_,_=common_structure_modal(c,None,root,True)
                run.assert_not_called()
            self.assertTrue(state['reused_native'])
            self.assertEqual(Path(state['source_directory']),original/'sol103')

    def test_control_reuse_is_read_only_and_mismatches_solve_in_new_directory(self):
        from Nastran.cbaero_control import solve_derivative
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'new';old=Path(tmp)/'old'
            for base in (root,old):
                (base/'control_7296').mkdir(parents=True)
                for filename in ('structure.bdf','constraints.bdf','control_7296/caero.bdf'):
                    (base/filename).write_text('identical input')
                for name in ('minus_1p0','plus_1p0'):
                    d=base/'control_7296'/name;d.mkdir()
                    for name in ('main_sol144.bdf','trim.bdf'):(d/name).write_text('identical input')
            units=[]
            for sign,label in ((-1.,'minus_1p0'),(1.,'plus_1p0')):
                d=old/'control_7296'/label
                for ext in ('f06','f04','log','op2'):(d/f'main_sol144.{ext}').write_text('native output')
                (d/'structural_airloads.op4').write_text('native loads')
                units.append((sign,SimpleNamespace(output_dir=str(root/'control_7296'/label))))
            model=SimpleNamespace(nodes={1:SimpleNamespace(xyz=np.zeros(3)),2:SimpleNamespace(xyz=np.array([1.,0.,0.]))})
            control=SimpleNamespace(label='ELEV',left_cid=2,left_component='left',right_component='right',ldw='LDW')
            aero=SimpleNamespace(aeros_reference_values=(1.,2.,3.),controls=[control])
            def load(directory,model,mass,angle,**kwargs):
                data=np.zeros((2,6));data[:,2]=np.deg2rad(angle);return data
            before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in old.rglob('*') if p.is_file()}
            with patch('Nastran.cbaero_control.read_unit_case',side_effect=load), \
                 patch('Nastran.cbaero_hybrid_run.solve_or_reuse',return_value=False) as solve:
                _,info=solve_derivative(units,SimpleNamespace(q_inf=100.),root,model,[1,2],
                    {'cg_m':[0.,0.,0.]},aero,7296,reference_root=old)
                solve.assert_not_called()
            self.assertTrue(all(r['reused_native'] for r in info['units']))
            self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in old.rglob('*') if p.is_file()})
            (root/'structure.bdf').write_text('changed structure')
            with patch('Nastran.cbaero_control.read_unit_case',side_effect=load), \
                 patch('Nastran.cbaero_hybrid_run.solve_or_reuse',return_value=False) as solve:
                _,info=solve_derivative(units,SimpleNamespace(q_inf=100.),root,model,[1,2],
                    {'cg_m':[0.,0.,0.]},aero,7296,reference_root=old)
                self.assertEqual(solve.call_count,2)
                self.assertTrue(all(Path(c.args[0].output_dir).is_relative_to(root) for c in solve.call_args_list))
            self.assertTrue(all(not r['reused_native'] for r in info['units']))
            with patch('Nastran.cbaero_control.read_unit_case',side_effect=load), \
                 patch('Nastran.cbaero_hybrid_run.solve_or_reuse',return_value=False):
                _,info=solve_derivative(units,SimpleNamespace(q_inf=100.),root,model,[1,2],
                    {'cg_m':[0.,0.,0.]},aero,7296,variable='ANGLEA')
            self.assertEqual([r['alpha_deg'] for r in info['units']],[-1.,1.])
            self.assertTrue(all(r['elevator_deg']==0. and 'delta_deg' not in r for r in info['units']))

    def test_external_zero_feedback_does_not_request_missing_pressure_output(self):
        from Nastran.cbaero_hybrid_native import write_job
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g.json')
            write_job(c,root,root/'structure.bdf',root/'constraints.bdf',root/'aero.bdf',root/'trim.bdf',
                rigid_database=root/'main.MASTER',export_panel_results=False)
            text=(root/'main_sol144.bdf').read_text()
            self.assertNotIn('APRES = ALL',text)
            self.assertNotIn('AEROF = ALL',text)
            self.assertIn('OUTPUT4 PRG,PERG,PIRG',text)

    def test_pilot_failure_replaces_old_pass_state(self):
        import json
        from Nastran.cbaero_one_g import pilot
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results_analysis').mkdir()
            saved=root/'results_analysis/analysis_summary.json';saved.write_text('{"status":"PASS"}')
            with patch('Nastran.cbaero_one_g._pilot',side_effect=ValueError('pilot data invalid')):
                with self.assertRaisesRegex(ValueError,'pilot data invalid'):pilot(ProjectConfig(),root)
            state=json.loads(saved.read_text(encoding='utf-8'))
            self.assertEqual(state['status'],'FAIL');self.assertEqual(state['error'],'pilot data invalid')


if __name__=='__main__':unittest.main()
