import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.skin_flange_revision import (interface_nodes, SkinTriangles, patch_check,
    revise_connections, protected_structure)
from Nastran.skin_flange_sol103 import settings, run_revision
from Nastran.skinless_model import validate_dependencies, relative_motion_audit


CONFIG=Path(__file__).resolve().parents[1]/'project_config_skin_flange_connection_revision.json'


def specimen():
    m=BDF(debug=False);roles={}
    m.add_mat1(1,70e9,None,.33,rho=2700.);m.add_pshell(1,1,.002,mid2=1,mid3=1)
    for ix in range(3):
        for iz,z in enumerate((-.5,0.,.5)):m.add_grid(100+3*ix+iz,[float(ix),0.,z])
    eid=1
    for ix in range(2):
        for iz in range(2):
            n=100+3*ix+iz;m.add_cquad4(eid,1,[n,n+3,n+4,n+1]);roles[eid]=('internal_wing_spar_web',('l_wing',));eid+=1
    for side,z in enumerate((-.6,.6)):
        ids=[1+3*side,2+3*side,3+3*side]
        for n,xy in zip(ids,((-1.,-1.),(3.,-1.),(-1.,3.))):m.add_grid(n,[*xy,z])
        m.add_ctria3(eid,1,ids);roles[eid]=('skin_shell',('l_wing',));eid+=1
    m.add_rbe3(1000,102,'123',[1.],['123'],[[1,2,3,4,5,6]])
    m.add_rbe3(1001,104,'123',[1.],['123'],[[1,2,3,4,5,6]])
    return m,roles


class FlangeTests(unittest.TestCase):
    def test_only_top_and_bottom_edges_not_web_interior(self):
        m,r=specimen();pool=interface_nodes(m,r)
        self.assertEqual(set(pool),{100,102,103,105,106,108})
        self.assertEqual(pool[105]['side'],'upper');self.assertNotIn(104,pool)

    def test_owner_partition_cannot_create_an_internal_flange(self):
        m,r=specimen();r[2]=('internal_wing_spar_web',('l_m_wing',))
        self.assertNotIn(104,interface_nodes(m,r))

    def test_shared_fuselage_ownership_cannot_substitute_for_wing_skin(self):
        m,r=specimen()
        for eid,(role,owners) in list(r.items()):
            if role=='internal_wing_spar_web':r[eid]=(role,('fuselage','l_wing'))
        pool=interface_nodes(m,r);self.assertEqual(pool[105]['components'],['l_wing'])

    def test_midplane_carrythrough_does_not_qualify(self):
        m,r=specimen();m.add_grid(200,[0.,1.,0.]);m.add_grid(201,[1.,1.,0.])
        m.add_cquad4(20,1,[101,104,201,200]);r[20]=('internal_wing_root_carrythrough_web',('l_wing',))
        self.assertNotIn(200,interface_nodes(m,r))

    def test_single_triangle_same_side_and_component(self):
        m,r=specimen();skin=SkinTriangles(m,r);inf=interface_nodes(m,r)[105]
        face,ids,gap,p=skin.projected(m.nodes[105].xyz,inf)
        self.assertEqual(ids,[4,5,6]);self.assertEqual(len(ids),3);self.assertAlmostEqual(gap,.1)
        self.assertIsNone(skin.projected(np.array([20.,0.,.5]),inf))
        self.assertIsNone(skin.projected(m.nodes[105].xyz,dict(inf,components=['r_wing'])))

    def test_three_noncollinear_nodes_reproduce_six_motions_two_do_not(self):
        m,r=specimen();self.assertEqual(patch_check(m,105,[4,5,6])['rank'],6)
        with self.assertRaises(ValueError):patch_check(m,105,[4,5])

    def test_section_projection_does_not_jump_to_a_closer_end_face(self):
        m,r=specimen()
        for n,p in zip((201,202,203),((1.02,-.2,.4),(1.02,.2,.4),(1.02,0.,.7))):m.add_grid(n,p)
        m.add_ctria3(30,1,[201,202,203]);r[30]=('skin_shell',('l_wing',))
        skin=SkinTriangles(m,r);face,ids,gap,p=skin.projected(m.nodes[105].xyz,interface_nodes(m,r)[105])
        self.assertEqual(ids,[4,5,6]);self.assertAlmostEqual(gap,.1)

    def test_bulkhead_opening_boundary_is_not_an_outer_skin_interface(self):
        m=BDF(debug=False);r={}
        for n,(y,z) in enumerate(((-2.,-2.),(2.,-2.),(2.,2.),(-2.,2.),(-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.)),1):m.add_grid(n,[0.,y,z])
        for i,ids in enumerate(((1,2,6,5),(2,3,7,6),(3,4,8,7),(4,1,5,8)),1):
            m.add_cquad4(i,1,ids);r[i]=('internal_fuselage_bulkhead',('fuselage',))
        with patch('Nastran.skin_flange_revision.Builder.prepare_frame_profiles',
                   side_effect=lambda b:setattr(b,'frame_profiles',[(0.,dict(center_y_m=0.,center_z_m=0.))])):
            pool=interface_nodes(m,r)
        self.assertEqual(set(pool),{1,2,3,4})

    def test_replace_broad_patch_and_remove_interior_without_material_change(self):
        m,r=specimen();new,rows,s=revise_connections(m,r)
        self.assertEqual(s['actions'],{'REPLACED':1,'REMOVED':1,'ADDED':5})
        self.assertFalse(any(e.refgrid==104 for e in new.rigid_elements.values()))
        for e in new.rigid_elements.values():
            self.assertEqual(e.refc,'123456');self.assertEqual(e.comps,['123']);self.assertEqual(len(e.Gijs[0]),3)
        self.assertEqual(protected_structure(m,new)['status'],'PASS');validate_dependencies(new)

    def test_internal_joint_kept_without_second_dependent(self):
        m,r=specimen();m.add_rbe3(1010,105,'123',[1.],['123'],[[100,101,102]])
        new,_,s=revise_connections(m,r)
        self.assertEqual(new.rigid_elements[1010].raw_fields(),m.rigid_elements[1010].raw_fields())
        self.assertEqual(sum(e.refgrid==105 for e in new.rigid_elements.values()),1)
        self.assertEqual(s['retained_internal_connections'],1)

    def test_coordinate_and_material_protection(self):
        m,r=specimen();new,_,_=revise_connections(m,r);new.nodes[4].xyz[2]+=.01
        with self.assertRaises(ValueError):protected_structure(m,new)

    def test_dependencies_detect_duplicate_and_cycle(self):
        m,r=specimen();m.add_rbe3(1010,102,'123',[1.],['123'],[[1,2,3]])
        with self.assertRaises(ValueError):validate_dependencies(m)
        del m.rigid_elements[1010];m.add_rbe3(1010,1,'123',[1.],['123'],[[102,2,3]])
        with self.assertRaises(ValueError):validate_dependencies(m)

    def test_component_motion_rank_not_just_graph_connection(self):
        m,r=specimen();new,_,_=revise_connections(m,r);audit=relative_motion_audit(new)
        self.assertEqual(audit['status'],'PASS');self.assertEqual(audit['admissible_rigid_motions'],6)


class WorkflowTests(unittest.TestCase):
    def test_fixed_directory_and_config_isolation(self):
        config=ProjectConfig.from_json(CONFIG);self.assertEqual(settings(config)['root'].name,'MA37_skin_flange_connection_sol103')
        config.output_dir='output/MA37_internal_plate_revised_Ma4_AoA10'
        with self.assertRaises(ValueError):settings(config)

    def run_stub(self,root,run,fail=False):
        source=root/'source';source.mkdir();(source/'structure.bdf').write_text('source')
        (source/'results_analysis').mkdir();(source/'results_analysis/revised_element_roles.csv').write_text('roles')
        opts=dict(root=root/'MA37_skin_flange_connection_sol103',source=source)
        checks={};mass={};config=SimpleNamespace()
        with patch('Nastran.skin_flange_sol103.settings',return_value=opts), \
             patch('Nastran.skin_flange_sol103.prepare',side_effect=ValueError('invalid interface') if fail else None,
                   return_value=(opts,None,None,[],checks,mass)), \
             patch('Nastran.skin_flange_sol103.publish') as publish, \
             patch('Nastran.skin_flange_sol103.run_nastran') as native:
            result=run_revision(config,run_requested=run);native.assert_not_called();publish.assert_called_once()
        return result

    def test_no_run_is_zero_solver_and_not_pass(self):
        with tempfile.TemporaryDirectory() as p:s=self.run_stub(Path(p),False)
        self.assertEqual(s['status'],'PREPARED_NOT_RUN');self.assertEqual(s['solver_calls'],0)

    def test_input_failure_never_launches_solver(self):
        with tempfile.TemporaryDirectory() as p:s=self.run_stub(Path(p),True,fail=True)
        self.assertEqual(s['status'],'FAIL');self.assertEqual(s['native_status'],'NOT_RUN')

    def native_stub(self,root,fresh,invalid=False,fatal=False,energy_fail=False):
        source=root/'source';source.mkdir();(source/'structure.bdf').write_text('source')
        (source/'results_analysis').mkdir();(source/'results_analysis/revised_element_roles.csv').write_text('roles')
        opts=dict(root=root/'MA37_skin_flange_connection_sol103',source=source)
        model=BDF(debug=False);config=SimpleNamespace();modal=dict(status='PASS',mass_checks=[])
        results=[ValueError('incomplete prior OP2'),(modal,[],None)] if invalid else [(modal,[],None)]
        with patch('Nastran.skin_flange_sol103.settings',return_value=opts), \
             patch('Nastran.skin_flange_sol103.prepare',return_value=(opts,model,{},[],{},{})), \
             patch('Nastran.skin_flange_sol103.publish'), \
             patch('Nastran.skin_flange_sol103.fresh_native',side_effect=fresh), \
             patch('Nastran.skin_flange_sol103.read_modes',side_effect=results), \
             patch('Nastran.skin_flange_sol103.validate_mode_table'), \
             patch('Nastran.skin_flange_sol103.modal_energy',return_value=[],
                   side_effect=ValueError('incomplete strain energy') if energy_fail else None), \
             patch('Nastran.skin_flange_sol103.run_nastran',return_value=SimpleNamespace(
                 returncode=1 if fatal else 0,has_fatal=fatal,timed_out=False,elapsed_seconds=.1)) as native:
            result=run_revision(config,run_requested=True)
        return result,native.call_count

    def test_repeated_run_revalidates_complete_native_without_solver(self):
        with tempfile.TemporaryDirectory() as p:s,calls=self.native_stub(Path(p),[True])
        self.assertEqual(calls,0);self.assertTrue(s['reused_native']);self.assertEqual(s['status'],'PASS')

    def test_invalid_old_native_requires_new_native(self):
        with tempfile.TemporaryDirectory() as p:s,calls=self.native_stub(Path(p),[True,True],invalid=True)
        self.assertEqual(calls,1);self.assertFalse(s['reused_native'])

    def test_changed_input_and_native_failure_cannot_pass(self):
        with tempfile.TemporaryDirectory() as p:s,calls=self.native_stub(Path(p),[False],fatal=True)
        self.assertEqual(calls,1);self.assertEqual(s['status'],'FAIL');self.assertEqual(s['native_status'],'FAIL')

    def test_native_completion_does_not_hide_energy_validation_failure(self):
        with tempfile.TemporaryDirectory() as p:s,calls=self.native_stub(Path(p),[False,True],energy_fail=True)
        self.assertEqual(calls,1);self.assertEqual(s['status'],'FAIL')
        self.assertEqual(s['native_status'],'PASS');self.assertEqual(s['numerical_status'],'FAIL')

    def test_include_is_local_and_unbounded_mass_modes_are_explicit(self):
        code=(CONFIG.parent/'Nastran/skin_flange_sol103.py').read_text(encoding='utf-8')
        self.assertIn("INCLUDE '../structure.bdf'",code)
        self.assertIn('EIGRL,1,,,50,,,8.,MASS',code)


if __name__=='__main__':unittest.main()
