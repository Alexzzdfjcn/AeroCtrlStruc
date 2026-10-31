import tempfile
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.skin_flange_revision import SkinTriangles
from Nastran.skin_geometry_repair import BodySections, restore_beam_rotation_support, support_design, check_geometry
from Nastran.skin_geometry_low_modes_sol103 import settings, write_input, draw_case, run_geometry_low_modes
from Nastran.skin_low_modes import choose_bays, first_fifteen_window, local_motion_review, panel_bulge_review
from Nastran.skin_geometry_report import report


def prism():
    m=BDF(debug=False);m.add_mat1(1,70e9,None,.33,rho=2700.)
    m.add_pshell(1,1,.002,mid2=1,mid3=1);roles={}
    for i,x in enumerate((0.,2.)):
        for j,(y,z) in enumerate(((-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.))):
            m.add_grid(1+4*i+j,[x,y,z])
    eid=1
    for j in range(4):
        a,b=1+j,1+(j+1)%4;c,d=a+4,b+4
        for face in ([a,b,d],[a,d,c]):
            m.add_ctria3(eid,1,face);roles[eid]=('skin_shell',('fuselage',));eid+=1
    return m,roles


class GeometryTests(unittest.TestCase):
    def test_axis_is_on_same_actual_skin_section_with_explicit_inset(self):
        m,roles=prism();body=BodySections(SkinTriangles(m,roles))
        point,hit,inset=body.axis(.7,0.)
        np.testing.assert_allclose(point,[.7,.96,0.],atol=1e-10)
        np.testing.assert_allclose(hit[2],[.7,1.,0.],atol=1e-10)
        self.assertAlmostEqual(inset,.04)

    def test_missing_skin_is_not_replaced_by_a_distant_end_cap(self):
        m,roles=prism()
        # Remove the positive-Y side for the entire length: no longitudinal
        # bracket exists, so an axis cannot be silently invented.
        for eid in (3,4):del m.elements[eid];del roles[eid]
        body=BodySections(SkinTriangles(m,roles))
        self.assertIsNone(body.hit(.7,0.))
        with self.assertRaises(ValueError):body.axis(.7,0.)

    def test_only_a_real_beam_rotation_closes_collinear_internal_support(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(0.,1.,0.),(0.,2.,0.),(.1,1.,.1)),1):m.add_grid(n,p)
        m.add_rbe3(10,4,'123456',[1.],['123'],[[1,2,3]])
        before=support_design(m,m.rigid_elements[10]);self.assertEqual(np.linalg.matrix_rank(before),5)
        result=restore_beam_rotation_support(m,{1,2,3})
        self.assertEqual(len(result),1);self.assertEqual(result[0]['added_components'],[5])
        self.assertLess(result[0]['rigid_motion_error'],1e-9)
        np.testing.assert_allclose(np.linalg.pinv(support_design(m,m.rigid_elements[10]))@support_design(m,m.rigid_elements[10]),np.eye(6),atol=1e-12)

    def test_shell_only_degenerate_patch_cannot_acquire_drilling_support(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(0.,1.,0.),(0.,2.,0.),(.1,1.,.1)),1):m.add_grid(n,p)
        m.add_rbe3(10,4,'123456',[1.],['123'],[[1,2,3]])
        with self.assertRaises(ValueError):restore_beam_rotation_support(m,set())

    def test_nearly_collinear_support_is_repaired_before_native_precision_is_lost(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(0.,1.,.000001),(0.,2.,0.),(.1,1.,.1)),1):m.add_grid(n,p)
        m.add_rbe3(10,4,'123456',[1.],['123'],[[1,2,3]])
        self.assertGreater(np.linalg.cond(support_design(m,m.rigid_elements[10])),1e4)
        result=restore_beam_rotation_support(m,{1,2,3})
        self.assertEqual(len(result),1);self.assertLess(result[0]['condition_number'],1e4)

    def test_unchanged_complete_skin_triangle_does_not_acquire_rotation_dofs(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(.2,.2,.1)),1):m.add_grid(n,p)
        m.add_rbe3(10,4,'123456',[1.],['123'],[[1,2,3]])
        self.assertEqual(restore_beam_rotation_support(m,{1,2,3}),[])
        self.assertEqual(m.rigid_elements[10].comps,['123'])

    def test_original_tecplot_skin_is_protected_even_if_grid_is_allowlisted(self):
        import copy
        m,roles=prism();new=copy.deepcopy(m);new.nodes[1].xyz[0]+=.1
        with self.assertRaises(ValueError):check_geometry(m,new,roles,{1})


class LowModeTests(unittest.TestCase):
    def test_mixed_energy_localized_peak_is_selected_and_full_bays_are_kept(self):
        groups={'elev:upper:0':[1,2],'elev:lower:0':[3,4]}
        meta={k:dict(component='elev',surface=k.split(':')[1]) for k in groups}
        row=dict(mode=19,classification='ELASTIC',active_grid_fraction=.0002,peak_components=['elev'],
                 component_energy=[dict(role='skin_shell',fraction=.49)])
        roles={eid:('skin_shell',('elev',)) for eid in range(1,5)}
        selected,evidence=choose_bays(None,roles,groups,meta,[row],{19:{1:.96,3:.04}})
        self.assertEqual(selected,{'elev:upper:0':[1,2]})
        self.assertGreaterEqual(evidence[0]['skin_energy_coverage'],.95)

    def test_remote_coupled_skin_energy_does_not_expand_the_local_treatment(self):
        groups={'elev:upper:0':[1],'fuselage:side:0:0':[2]}
        meta={k:dict(component=k.split(':')[0],surface=k.split(':')[1]) for k in groups}
        roles={1:('skin_shell',('elev',)),2:('skin_shell',('fuselage',))}
        row=dict(mode=19,classification='ELASTIC',active_grid_fraction=.0002,peak_components=['elev'])
        selected,_=choose_bays(None,roles,groups,meta,[row],{19:{1:.01,2:.99}})
        self.assertEqual(set(selected),{'elev:upper:0'})

    def test_selection_window_uses_fifteenth_distributed_candidate_without_limiting_eigrl(self):
        rows=[dict(mode=n+7,classification='ELASTIC',active_grid_fraction=.1,frequency_hz=float(n+1)) for n in range(20)]
        rows.append(dict(mode=49,classification='ELASTIC',active_grid_fraction=.001,frequency_hz=14.5))
        rows.append(dict(mode=50,classification='ELASTIC',active_grid_fraction=.001,frequency_hz=16.5))
        selected,upper,basis=first_fifteen_window(rows)
        self.assertEqual(upper,15.);self.assertIn(49,[r['mode'] for r in selected]);self.assertNotIn(50,[r['mode'] for r in selected])

    def test_incomplete_reference_window_is_explicit_and_does_not_invent_a_frequency(self):
        rows=[dict(mode=7,classification='ELASTIC',active_grid_fraction=.001,frequency_hz=20.)]
        selected,upper,basis=first_fifteen_window(rows)
        self.assertEqual(selected,rows);self.assertEqual(upper,20.)
        self.assertIn('FEWER_THAN_15',basis)

    def test_rigid_section_motion_has_no_spurious_bay_bulging(self):
        m,roles=prism();ids=sorted(m.nodes);p=np.array([m.nodes[n].xyz for n in ids])
        u=np.array([.1,.2,.3])+np.cross(np.array([.03,.04,.05]),p)
        table=SimpleNamespace(modes=[7],node_gridtype=np.array([[n,1] for n in ids]),data=np.array([np.c_[u,np.zeros_like(u)]]))
        rows=[dict(mode=7,classification='ELASTIC',elastic_order=1,frequency_hz=8.,peak_grid=1,peak_components=['fuselage'],active_grid_fraction=1.)]
        result=local_motion_review(m,roles,rows,table,{'test':list(m.elements)})
        self.assertLess(result[0]['maximum_bay_residual_fraction'],1e-12)

    def test_panel_interior_bubble_is_separated_from_affine_boundary_motion(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(1.,1.,0.),(.5,.5,0.)),1):m.add_grid(n,p)
        for eid,ns in enumerate(([1,2,5],[2,4,5],[4,3,5],[3,1,5]),1):m.add_ctria3(eid,1,ns)
        points=np.array([m.nodes[n].xyz for n in sorted(m.nodes)]);u=np.array([.1,.2,.3])+np.cross([.03,.04,.05],points)
        table=SimpleNamespace(modes=[7],node_gridtype=np.array([[n,1] for n in sorted(m.nodes)]),data=np.array([np.c_[u,np.zeros_like(u)]]))
        rows=[dict(mode=7,classification='ELASTIC',elastic_order=1)]
        result=panel_bulge_review(m,rows,table,{'plate':[1,2,3,4]},['plate'])
        self.assertLess(result[0]['interior_bulge_per_global_peak'],1e-12)
        table.data[0,4,2]+=1.
        result=panel_bulge_review(m,rows,table,{'plate':[1,2,3,4]},['plate'])
        self.assertGreater(result[0]['interior_bulge_per_global_peak'],.1)
        self.assertNotEqual(result[0]['status'],'PASS_TASK_10_PERCENT')
        m.nodes[5].xyz=np.array([.7,.6,.3]);points=np.array([m.nodes[n].xyz for n in sorted(m.nodes)])
        u=np.array([.1,.2,.3])+np.cross([.03,.04,.05],points)
        table.data=np.array([np.c_[u,np.zeros_like(u)]])
        result=panel_bulge_review(m,rows,table,{'plate':[1,2,3,4]},['plate'])
        self.assertLess(result[0]['interior_bulge_per_global_peak'],1e-12)

    def test_fixed_directory_memory_and_unbounded_lowest_50_modes(self):
        config=ProjectConfig.from_json(Path(__file__).resolve().parents[1]/'project_config_skin_geometry_low_modes_sol103.json')
        self.assertEqual(settings(config).name,'MA37_skin_geometry_low_modes_sol103')
        m,_=prism()
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);write_input(p,m,'test')
            deck=(p/'main_sol103.bdf').read_text()
            self.assertIn('EIGRL,1,,,50,,,8.,MASS',deck)
            self.assertIn("INCLUDE 'structure.bdf'",deck)
            self.assertNotIn('SPC=',deck)
        config.nastran_command_args=['memory=4gb']
        with self.assertRaises(ValueError):settings(config)

    def test_partial_report_preserves_mass_variant_and_drops_stale_first_fifteen(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);a=p/'results_analysis';a.mkdir()
            summary=dict(final_case='local_bending',status='PREPARING',native_status='NOT_RUN',numerical_status='NOT_RUN',
                target_status='NOT_EVALUATED',cases={'geometry_repaired':dict(native_status='PASS',numerical_status='PASS',
                    target_status='LOCAL_MODES_REMAIN',modal=dict(mass_checks=[dict(variant='old_label',metric='mass',status='PASS')]))})
            (a/'analysis_summary.json').write_text(json.dumps(summary),encoding='utf-8')
            (a/'first_15_elastic_modes.csv').write_text('stale')
            report(p)
            self.assertFalse((a/'first_15_elastic_modes.csv').exists())
            self.assertIn('geometry_repaired',(a/'mass_moment_checks.csv').read_text(encoding='utf-8-sig'))

    def test_identical_native_reuse_preserves_verified_images(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);Image.new('RGB',(2,2)).save(p/'mode.png')
            (p/'modal_frequencies.csv').write_text('mode,frequency_hz,image,display_factor\n7,8.0,mode.png,2.0\n')
            rows=[dict(mode=7,classification='ELASTIC',frequency_hz=8.)];state={'reused_native':True}
            with patch('Nastran.skin_geometry_low_modes_sol103.draw') as renderer:
                draw_case(None,None,p,rows,None,state);renderer.assert_not_called()
            self.assertEqual(rows[0]['display_factor'],2.)
            self.assertIn('REUSED',state['plot_status'])
            rows[0]['frequency_hz']=9.
            with patch('Nastran.skin_geometry_low_modes_sol103.draw') as renderer:
                draw_case(None,None,p,rows,None,state);renderer.assert_called_once()

    def test_no_run_prepares_inputs_with_zero_solver_calls(self):
        from contextlib import ExitStack
        from tests.test_skin_bending_regularization import small_model
        with tempfile.TemporaryDirectory() as folder,ExitStack() as stack:
            parent=Path(folder);root=parent/'MA37_skin_geometry_low_modes_sol103'
            source=parent/'MA37_skin_flange_connection_sol103';source.mkdir();(source/'structure.bdf').write_text('source')
            evidence=parent/'MA37_skin_bending_regularization_sol103';(evidence/'bending_x100').mkdir(parents=True)
            (evidence/'bending_x100/structure.bdf').write_text('evidence');(evidence/'results_analysis').mkdir()
            (evidence/'results_analysis/skin_regions.csv').write_text('element_ids\n[1]\n')
            model=small_model();roles={eid:('skin_shell',('elev',)) for eid in model.elements}
            groups={'elev:upper:0':[1],'elev:lower:0':[2]}
            meta={k:dict(component='elev',surface=k.split(':')[1]) for k in groups}
            rows=[dict(mode=i+7,classification='ELASTIC',frequency_hz=float(i+1),active_grid_fraction=.1) for i in range(15)]
            geometry=dict(remeshed_bulkheads=[],internal_beam_rotation_support=[dict(condition_number=1.,rigid_motion_error=0.)])
            prefix='Nastran.skin_geometry_low_modes_sol103.'
            for name,value in [('settings',root),('read_bdf',model),('load_roles',roles),
                ('repair_fuselage',(model,[],[],geometry)),('relative_motion_audit',dict(status='PASS')),
                ('all_surface_bays',(groups,meta,[])),('fresh_native',True),('read_result',(None,rows,None,None)),
                ('baseline_skin_energy',{})]:stack.enter_context(patch(prefix+name,return_value=value))
            stack.enter_context(patch(prefix+'write_input',side_effect=lambda directory,model,name:model))
            stack.enter_context(patch(prefix+'save'));stack.enter_context(patch('Nastran.skin_geometry_report.geometry_figure'))
            native=stack.enter_context(patch(prefix+'execute_case'))
            summary=run_geometry_low_modes(SimpleNamespace(),run_requested=False)
            native.assert_not_called();self.assertEqual(summary['status'],'PREPARED_NOT_RUN')
            self.assertEqual(sum(s['solver_calls'] for s in summary['cases'].values()),0)


if __name__=='__main__':unittest.main()
