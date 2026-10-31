import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.skin_bending_model import bending_model,validate_bending_only,local_indicator,REFERENCE_MODES,select_regions
from Nastran.skin_bending_modes import compare_reference_modes,band_counts,section_signatures
from Nastran.skin_bending_regularization import settings,run_regularization,execute_case
from Nastran.structure_sections import _model_mass
from Nastran.beam_shell_connections import rigid_patch_matrix


CONFIG=Path(__file__).resolve().parents[1]/'project_config_skin_bending_regularization_sol103.json'


def small_model():
    m=BDF(debug=False);m.add_mat1(1,70e9,None,.33,rho=2700.);m.add_pshell(1,1,.002,mid2=1,mid3=1)
    for n,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(1.,1.,0.)),1):m.add_grid(n,p)
    m.add_ctria3(1,1,[1,2,3]);m.add_ctria3(2,1,[2,4,3])
    return m


class BendingTests(unittest.TestCase):
    def test_shared_property_is_split_and_only_selected_element_changes(self):
        m=small_model();changed,p=bending_model(m,{'selected':[1]},10)
        self.assertEqual(changed.elements[2].pid,1);self.assertNotEqual(changed.elements[1].pid,1)
        self.assertEqual(changed.properties[1].twelveIt3,1.)
        self.assertEqual(changed.properties[changed.elements[1].pid].twelveIt3,10.)
        self.assertEqual(validate_bending_only(m,changed,{'selected':[1]},10)['status'],'PASS')

    def test_both_factors_preserve_material_mass_cg_and_inertia(self):
        m=small_model();original=_model_mass(m)
        for factor in (10,100):
            new,_=bending_model(m,{'selected':[1]},factor);validate_bending_only(m,new,{'selected':[1]},factor)
            for k in ('mass_kg','cg_m','inertia_cg_kg_m2'):np.testing.assert_allclose(original[k],_model_mass(new)[k],rtol=1e-12)

    def test_wrong_multiplier_or_membrane_change_is_rejected(self):
        m=small_model();new,_=bending_model(m,{'selected':[1]},10)
        p=new.properties[new.elements[1].pid];p.t=.003
        with self.assertRaises(ValueError):validate_bending_only(m,new,{'selected':[1]},10)
        with self.assertRaises(ValueError):bending_model(m,{'selected':[1]},1000)

    def test_unselected_card_coordinate_and_connection_changes_are_rejected(self):
        m=small_model();new,_=bending_model(m,{'selected':[1]},100);new.nodes[4].xyz[2]=.01
        with self.assertRaises(ValueError):validate_bending_only(m,new,{'selected':[1]},100)
        new,_=bending_model(m,{'selected':[1]},100);new.add_rbe3(20,4,'123',[1.],['123'],[[1,2,3]])
        with self.assertRaises(ValueError):validate_bending_only(m,new,{'selected':[1]},100)

    def test_energy_coverage_selects_whole_bays_and_their_physical_mirrors(self):
        m=small_model();m.add_ctria3(3,1,[1,2,3]);m.add_ctria3(4,1,[2,4,3])
        roles={i:('skin_shell',('l_wing' if i in (1,3) else 'r_wing',)) for i in range(1,5)}
        for i in range(366):
            ids=[100+3*i+j for j in range(3)]
            for n,p in zip(ids,((28.299999,float(i),0.),(28.299999,float(i)+.1,0.),(28.299999,float(i),.1))):m.add_grid(n,p)
            m.add_ctria3(1000+i,1,ids);roles[1000+i]=('skin_shell',('fuselage',))
        groups={'l_wing:upper:0:box':[1],'l_wing:upper:1:box':[3],
                'r_wing:upper:0:box':[2],'r_wing:upper:1:box':[4]}
        metadata={k:dict(span_inner_m=float(k.split(':')[2]),span_outer_m=float(k.split(':')[2])+1) for k in groups}
        row=mode(7,5.);row['active_grid_fraction']=.001
        with patch('Nastran.skin_bending_model.skin_bays',return_value=(groups,metadata,[])):
            selected,_,coverage,_=select_regions(m,roles,[row],{7:{1:.96,3:.04}},Path('unused'))
            self.assertEqual(set(selected),{'tail_closure','l_wing:upper:0:box','r_wing:upper:0:box'})
            self.assertGreaterEqual(coverage[0]['selected_energy_fraction'],.95)
            selected,_,coverage,_=select_regions(m,roles,[row],{7:{1:.94,3:.06}},Path('unused'))
            self.assertEqual(len(selected),5);self.assertEqual(len(selected['tail_closure']),366)
            row['component_energy'][0]['fraction']=.8
            selected,_,coverage,_=select_regions(m,roles,[row],{7:{1:.94,3:.06}},Path('unused'))
            self.assertEqual(set(selected),{'tail_closure'});self.assertEqual(coverage[0]['status'],'UNCONFIRMED_MIXED_ENERGY')


def mode(number,frequency):
    return dict(mode=number,frequency_hz=frequency,classification='ELASTIC',active_grid_fraction=.1,
        peak_components=['l_wing'],component_energy=[dict(component='l_wing',role='skin_shell',fraction=1.)])


class ComparisonTests(unittest.TestCase):
    def test_section_signatures_remove_six_dimensional_overall_rigid_motion(self):
        m=small_model();ids=sorted(m.nodes);points=np.array([m.nodes[n].xyz for n in ids]);origin=points.mean(0)
        design,scale=rigid_patch_matrix(points,origin)
        group=dict(component='test',station_m=0.,nodes=np.array(ids),origin=origin,scale=scale,operator=np.linalg.pinv(design))
        omega=np.array([.1,-.2,.3]);shift=np.array([1.,2.,3.]);u=shift+np.cross(omega,points)
        table=SimpleNamespace(modes=[1],node_gridtype=np.array([[n,1] for n in ids]),data=np.array([np.c_[u,np.zeros_like(u)]]))
        vector,_=section_signatures(m,table,[group],ids);np.testing.assert_allclose(vector,0.,atol=1e-12)

    def test_identity_is_by_section_curves_not_mode_order_or_frequency(self):
        base=[mode(n,10.+i) for i,n in enumerate(REFERENCE_MODES)]
        permutation=[3,6,2,7,0,5,1,4];rows=[mode(20+i,base[j]['frequency_hz']*1.005) for i,j in enumerate(permutation)]
        vectors=np.eye(8)[permutation];result=compare_reference_modes(base,np.eye(8),rows,vectors)
        self.assertTrue(all(r['target_status']=='PASS' for r in result))
        self.assertEqual(result[0]['candidate_mode'],24)

    def test_frequency_target_failure_and_ambiguous_identity_are_separate(self):
        base=[mode(n,10.+i) for i,n in enumerate(REFERENCE_MODES)];rows=copy.deepcopy(base)
        rows[0]['frequency_hz']*=1.02
        result=compare_reference_modes(base,np.eye(8),rows,np.eye(8))
        self.assertEqual(result[0]['identity_status'],'CONFIRMED');self.assertEqual(result[0]['target_status'],'NOT_MET')
        rows.append(mode(50,50.));vectors=np.vstack((np.eye(8),np.eye(8)[0]))
        result=compare_reference_modes(base,np.eye(8),rows,vectors)
        self.assertEqual(result[0]['identity_status'],'MATCH_UNCONFIRMED');self.assertIsNone(result[0]['frequency_change_fraction'])

    def test_local_count_requires_skin_energy_and_complete_band_coverage(self):
        row=mode(7,5.);row['active_grid_fraction']=.001
        self.assertTrue(local_indicator(row));counts=band_counts([row])
        self.assertEqual(counts['band_coverage'],'INCOMPLETE_WITHIN_50_MODES')
        row['component_energy'][0]['role']='internal_wing_rib_panel';self.assertFalse(local_indicator(row))


class WorkflowTests(unittest.TestCase):
    def test_fixed_output_native_memory_and_old_config_isolation(self):
        config=ProjectConfig.from_json(CONFIG);self.assertEqual(settings(config)['root'].name,'MA37_skin_bending_regularization_sol103')
        self.assertIn('memory=16gb',config.nastran_command_args)
        config.output_dir='output/MA37_skin_flange_connection_sol103'
        with self.assertRaises(ValueError):settings(config)

    def test_missing_16gb_setting_is_rejected_not_silently_replaced(self):
        config=ProjectConfig.from_json(CONFIG);config.nastran_command_args=['memory=4gb']
        with self.assertRaises(ValueError):settings(config)

    def test_no_run_prepares_both_variants_with_zero_solver_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);source=p/'source';(source/'results_analysis').mkdir(parents=True);(source/'sol103').mkdir()
            for path in [source/'structure.bdf',source/'results_analysis/analysis_summary.json',
                         *(source/'sol103'/('main_sol103.'+e) for e in ('bdf','f06','f04','log','op2'))]:path.write_text('source')
            opts=dict(root=p/'MA37_skin_bending_regularization_sol103',source=source)
            def prepare(config,summary):
                summary['cases']={name:dict(status='PREPARED_NOT_RUN',native_status='NOT_RUN',numerical_status='NOT_RUN',target_status='NOT_EVALUATED',solver_calls=0)
                    for name in ('bending_x10','bending_x100')}
                return None,None,None,None,None,None,{'bending_x10':None,'bending_x100':None}
            with patch('Nastran.skin_bending_regularization.settings',return_value=opts), \
                 patch('Nastran.skin_bending_regularization.prepare',side_effect=prepare), \
                 patch('Nastran.skin_bending_regularization.publish'), \
                 patch('Nastran.skin_bending_regularization.run_nastran') as native:
                result=run_regularization(SimpleNamespace(),run_requested=False);native.assert_not_called()
            self.assertEqual(result['status'],'PREPARED_NOT_RUN');self.assertEqual(len(result['cases']),2)

    def test_identical_complete_result_is_revalidated_and_reused(self):
        state=dict(solver_calls=0,native_status='NOT_RUN');read=(dict(status='PASS'),[mode(7,40.)],None,[])
        with patch('Nastran.skin_bending_regularization.fresh_native',return_value=True), \
             patch('Nastran.skin_bending_regularization.read_result',return_value=read) as check, \
             patch('Nastran.skin_bending_regularization.run_nastran') as native:
            execute_case(None,Path('trial'),'bending_x10',None,None,None,state)
            native.assert_not_called();check.assert_called_once()
        self.assertTrue(state['reused_native']);self.assertEqual(state['numerical_status'],'PASS')

    def test_stale_or_invalid_result_requires_own_native_and_failure_is_not_pass(self):
        state=dict(solver_calls=0,native_status='NOT_RUN')
        with patch('Nastran.skin_bending_regularization.fresh_native',return_value=True), \
             patch('Nastran.skin_bending_regularization.read_result',side_effect=ValueError('bad OP2')), \
             patch('Nastran.skin_bending_regularization.run_nastran',return_value=SimpleNamespace(returncode=1,has_fatal=True,timed_out=False)) as native:
            with self.assertRaises(ValueError):execute_case(None,Path('trial'),'bending_x10',None,None,None,state)
            self.assertEqual(native.call_count,1)
        self.assertEqual(state['solver_calls'],1);self.assertEqual(state['native_status'],'NOT_RUN')

    def trial_status(self,folder,validation_failure=False):
        p=Path(folder);source=p/'source';(source/'results_analysis').mkdir(parents=True);(source/'sol103').mkdir()
        for path in [source/'structure.bdf',source/'results_analysis/analysis_summary.json',
                     *(source/'sol103'/('main_sol103.'+e) for e in ('bdf','f06','f04','log','op2'))]:path.write_text('source')
        opts=dict(root=p/'MA37_skin_bending_regularization_sol103',source=source)
        def prepare(config,summary):
            summary.update(mass_properties={},baseline=dict(band_counts=dict(local_modes_in_band=34)),cases={
                name:dict(status='PREPARED_NOT_RUN',native_status='NOT_RUN',numerical_status='NOT_RUN',
                    target_status='NOT_EVALUATED',solver_calls=0) for name in ('bending_x10','bending_x100')})
            for name in summary['cases']:(opts['root']/'results_analysis'/name).mkdir(exist_ok=True)
            return None,None,None,None,None,None,{'bending_x10':None,'bending_x100':None}
        def execute(config,root,name,model,roles,mass,state):
            state['solver_calls']=1
            if validation_failure:
                state['native_status']='NORMAL_END_PENDING_VALIDATION';raise ValueError('incomplete native modes')
            state.update(native_status='PASS',numerical_status='PASS',band_counts=dict(band_coverage='COMPLETE',local_modes_in_band=0))
            return [],None,[]
        with patch('Nastran.skin_bending_regularization.settings',return_value=opts), \
             patch('Nastran.skin_bending_regularization.prepare',side_effect=prepare), \
             patch('Nastran.skin_bending_regularization.execute_case',side_effect=execute), \
             patch('Nastran.skin_bending_regularization.section_signatures',return_value=(None,[])), \
             patch('Nastran.skin_bending_regularization.compare_reference_modes',return_value=[dict(target_status='NOT_MET')]), \
             patch('Nastran.skin_bending_regularization.draw'), \
             patch('Nastran.skin_bending_regularization.plot_reference_curves'), \
             patch('Nastran.skin_bending_regularization.publish'):
            return run_regularization(SimpleNamespace(),run_requested=True)

    def test_engineering_target_failure_keeps_native_and_numerical_pass(self):
        with tempfile.TemporaryDirectory() as folder:s=self.trial_status(folder)
        self.assertEqual(s['native_status'],'PASS');self.assertEqual(s['numerical_status'],'PASS')
        self.assertEqual(s['target_status'],'NOT_MET');self.assertEqual(s['status'],'COMPLETED_WITH_TARGET_NOT_MET')

    def test_normal_end_with_incomplete_modes_is_not_numerical_pass(self):
        with tempfile.TemporaryDirectory() as folder:s=self.trial_status(folder,validation_failure=True)
        self.assertEqual(s['status'],'FAIL');self.assertEqual(s['numerical_status'],'FAIL')
        self.assertEqual(s['native_status'],'NORMAL_END_WITH_FAILED_VALIDATION')
        self.assertTrue(all(c['native_status']=='NORMAL_END_WITH_FAILED_VALIDATION' for c in s['cases'].values()))


if __name__=='__main__':unittest.main()
