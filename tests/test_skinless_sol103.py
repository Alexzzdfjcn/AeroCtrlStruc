import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.internal_plate_mesh import validate_connections
from Nastran.skinless_model import (LocalSupports, check_protected, element_mass, mass_conservation,
    mass_properties, material_groups, relative_motion_audit, validate_dependencies, revise)
from Nastran.skinless_sol103 import run_diagnostic, settings
from Nastran.structure_native import _read_model


def fixture(control=False):
    m = BDF(debug=False)
    m.add_mat1(1, 70e9, None, .3, rho=2700.)
    for pid in (1, 2, 13000012, 13000022, 13000024, 13000014):
        m.add_pshell(pid, mid1=1, t=.004, mid2=1, mid3=1)
    points = {1:(0,0,0), 2:(.3,0,0), 3:(0,.3,0),
              101:(.05,0,.03), 102:(.05,.3,.03), 103:(0,.15,.03), 104:(.5,.15,.1)}
    for n, xyz in points.items():
        m.add_grid(n, xyz)
    m.add_ctria3(1, 13000024, [1,2,3])
    m.add_ctria3(2, 2, [101,102,103])
    m.add_ctria3(3, 13000012, [101,102,103])
    m.add_ctria3(4, 13000022, [101,102,103])
    roles = {1:('internal_fuselage_bulkhead',['fuselage']), 2:('skin_shell',['fuselage']),
        3:('internal_fuselage_longitudinal_box',['fuselage']),
        4:('internal_horizontal_tail_root_carrythrough_web',['fuselage'])}
    if control:
        for n, xyz in {11:(.08,0,0),12:(.08,.3,0),13:(.3,.15,.03)}.items():
            m.add_grid(n, xyz)
        m.add_ctria3(5, 13000014, [11,12,13]); roles[5]=('internal_control_surface_rib_panel',['elev'])
        m.add_ctria3(6, 1, [101,102,104]); roles[6]=('skin_shell',['elev'])
        for eid, n in enumerate((11,12,13),1001):
            m.add_rbe3(eid,n,'123456',[1.],['123'],[[101,102,103]])
    return m, roles


def add_beam(m, eid=50, pid=13000026, nodes=(1,2), offset=.4):
    m.add_pbeam(pid, 1, [0.,1.], ['YES','YES'], [.002,.002], [.00002,.00002],
                [.00003,.00003], [0.,0.], [.00001,.00001],
                **{name:[0.,0.] for name in ('c1','c2','d1','d2','e1','e2','f1','f2')})
    return m.add_cbeam(eid,pid,nodes,[0.,1.,0.],None,wa=[0.,0.,offset],wb=[0.,0.,offset])


class MassAndConnectionTests(unittest.TestCase):
    def test_shell_centroidal_tensor(self):
        m, _ = fixture()
        value, center, inertia = element_mass(m,m.elements[1])
        self.assertAlmostEqual(value,.3*.3/2*.004*2700.)
        np.testing.assert_allclose(center,[.1,.1,0.])
        self.assertGreater(np.linalg.eigvalsh(inertia).min(),0.)
        self.assertNotEqual(inertia[0,1],0.)

    def test_beam_offsets_and_section_inertia(self):
        m, _ = fixture(); e=add_beam(m)
        value, center, inertia = element_mass(m,e)
        np.testing.assert_allclose(center,[.15,0,.4])
        self.assertAlmostEqual(value,.3*.002*2700.)
        self.assertGreater(inertia[0,0],0.)

    def test_selected_roles_and_retained_mass(self):
        m, roles=fixture(); e=add_beam(m)
        roles[e.eid]=('internal_fuselage_longitudinal_box_stringer',['fuselage'])
        new,mapping,_,changes,_=revise(m,roles)
        self.assertEqual(set(new.elements),{1})
        self.assertEqual(len(new.masses),4)
        self.assertEqual(len(mapping),4)
        mass_conservation(mass_properties(m),mass_properties(new))
        self.assertEqual(sum(r['count'] for r in changes),4)
        self.assertIn(50,m.elements)

    def test_conm2_products_of_inertia_roundtrip(self):
        m, roles=fixture(); new,*_=revise(m,roles)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'structure.bdf';new.write_bdf(str(p),size=16)
            read=_read_model(p)
            mass_conservation(mass_properties(m),mass_properties(read))
            check_protected(m,read,roles)

    def test_required_tail_beams_retained(self):
        m,roles=fixture();e=add_beam(m)
        roles[e.eid]=('internal_horizontal_tail_root_carrythrough_stringer',['fuselage'])
        new,*_=revise(m,roles)
        self.assertIn(e.eid,new.elements)
        self.assertEqual(e.raw_fields(),new.elements[e.eid].raw_fields())

    def test_common_seam_reconnects_control(self):
        m,roles=fixture(True); new,_,connections,_,_=revise(m,roles)
        self.assertEqual(material_groups(new),1)
        self.assertTrue(connections)
        self.assertNotIn(13,{r['reference_grid'] for r in connections})
        self.assertTrue(all(r['radius_m']<=.6 for r in connections))
        validate_connections(new)

    def test_missing_seam_stops(self):
        m,roles=fixture(True)
        roles[6]=('skin_shell',['l_aileron'])
        with self.assertRaisesRegex(ValueError,'shared skin interface'):
            revise(m,roles)

    def test_incomplete_roles_stops(self):
        m,roles=fixture();roles.pop(2)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            revise(m,roles)

    def test_collinear_support_fails_without_beam_rotations(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0,0,0),(1,0,0),(2,0,0),(0,.1,0)),1):m.add_grid(n,p)
        with self.assertRaisesRegex(ValueError,'full-rank'):
            LocalSupports(m,[1,2,3]).select(4)

    def test_actual_beam_rotations_support_local_interface(self):
        m,_=fixture();add_beam(m,offset=0.)
        m.nodes[3].xyz=np.array([3.,0.,0.]);m.add_grid(500,[.1,.01,0.])
        support,rotations,condition,residual,radius=LocalSupports(m,[1,2,3]).select(500,maximum_distance=.6)
        self.assertEqual(set(support),{1,2})
        self.assertTrue(rotations);self.assertLess(condition,1e4);self.assertLess(residual,1e-9)
        self.assertLess(radius,.6)

    def test_support_order_stable(self):
        m,_=fixture();m.add_grid(500,[.1,.1,.03])
        self.assertEqual(LocalSupports(m,[3,1,2]).select(500)[0],LocalSupports(m,[2,3,1]).select(500)[0])

    def test_mass_attachments_are_not_stiffness_paths(self):
        m,_=fixture()
        for n,p in enumerate(((1,0,0),(1.3,0,0),(1,.3,0)),201):m.add_grid(n,p)
        m.add_ctria3(20,13000024,[201,202,203]);m.elements={k:e for k,e in m.elements.items() if k in (1,20)}
        m.add_grid(500,[.5,.1,0]);m.add_conm2(30,500,1.)
        m.add_rbe3(31,500,'123456',[1.],['123'],[[1,2,3,201,202,203]])
        self.assertEqual(material_groups(m),2)

    def test_dependency_cycle_rejected(self):
        m,_=fixture();m.add_rbe3(901,1,'123',[1.],['123'],[[2,3]])
        m.add_rbe3(902,2,'123',[1.],['123'],[[1,3]])
        with self.assertRaisesRegex(ValueError,'cycle'):validate_connections(m)

    def test_mass_projection_uses_more_local_supports_without_structural_constraints(self):
        m=BDF(debug=False)
        for n,xyz in enumerate(((x,y,0.) for x in (.0,.1,.2,.3) for y in (.0,.1,.2)),1):m.add_grid(n,xyz)
        m.add_grid(500,[.15,.1,.03])
        branch=LocalSupports(m,range(1,13))
        self.assertEqual(len(branch.select(500,for_mass=True)[0]),12)
        self.assertEqual(len(branch.select(500)[0]),3)
        self.assertFalse(m.rigid_elements)

    def test_subnormal_inertia_is_zeroed_without_changing_mass_moments(self):
        m,roles=fixture()
        for n,xyz in {101:(0,0,0),102:(.3,3e-38,0),103:(0,0,.3)}.items():m.nodes[n].xyz=np.array(xyz,dtype=float)
        new,*_=revise(m,roles)
        for mass in new.masses.values():
            values=np.abs(mass.I)
            self.assertTrue(np.all((values==0)|(values>=1e-38)))
        mass_conservation(mass_properties(m),mass_properties(new))

    def ball_joint_fixture(self):
        m,roles=fixture()
        for n,xyz in {11:(.03,.1,0),12:(.23,.1,0),13:(.03,.1,.2)}.items():m.add_grid(n,xyz)
        m.add_ctria3(5,13000014,[11,12,13]);roles[5]=('internal_wing_rib_panel',['r_wing'])
        m.add_rbe3(500,11,'123',[1.],['123'],[[1,2,3]])
        return m,roles

    def test_connected_graph_can_hide_three_root_rotations(self):
        m,roles=self.ball_joint_fixture();m.elements={k:e for k,e in m.elements.items() if k in (1,5)}
        self.assertEqual(material_groups(m),1)
        audit=relative_motion_audit(m)
        self.assertEqual(audit['admissible_rigid_motions'],9)
        self.assertEqual(audit['status'],'FAIL')

    def test_root_moments_close_only_relative_rotations(self):
        m,roles=self.ball_joint_fixture();old=m.rigid_elements[500].raw_fields()
        new,_,connections,_,_=revise(m,roles)
        self.assertEqual(new.rigid_elements[500].raw_fields(),old)
        audit=relative_motion_audit(new)
        self.assertEqual(audit['admissible_rigid_motions'],6);self.assertEqual(audit['status'],'PASS')
        self.assertEqual(len(new.mpcs[1]),3)
        self.assertTrue(all(str(c) in ('1','2','3') for e in new.mpcs[1] for c in e.components))
        self.assertFalse(new.spcs);self.assertFalse(new.suport)
        self.assertEqual(sum(r.get('kind')=='ROOT_RELATIVE_ROTATION_MPC' for r in connections),1)
        for equation in new.mpcs[1]:
            wing_force=np.zeros(3);body_force=np.zeros(3)
            for n,c,v in zip(equation.nodes,equation.components,equation.coefficients):
                (wing_force if n in (11,12,13) else body_force)[int(c)-1]+=v
            np.testing.assert_allclose(wing_force,0,atol=1e-12)
            np.testing.assert_allclose(body_force,0,atol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'structure.bdf';new.write_bdf(str(p),size=16);read=_read_model(p)
            check_protected(m,read,roles);validate_dependencies(read)
            self.assertEqual(relative_motion_audit(read)['admissible_rigid_motions'],6)

    def test_no_original_root_triangle_stops_instead_of_widening(self):
        m,roles=self.ball_joint_fixture();m.nodes[13].xyz[1]+=.01
        with self.assertRaisesRegex(ValueError,'No complete wing-root triangle'):
            revise(m,roles)

    def test_combined_mpc_rbe_cycle_rejected(self):
        m,_=fixture();m.add_rbe3(900,1,'1',[1.],['123'],[[2,3]])
        m.add_mpc(1,[2,1],['1','1'],[1.,-1.])
        with self.assertRaisesRegex(ValueError,'Combined MPC/RBE dependency cycle'):
            validate_dependencies(m)

    def test_nonconservation_rejected(self):
        m,roles=fixture();new,*_=revise(m,roles)
        next(iter(new.masses.values())).mass*=1.01
        with self.assertRaisesRegex(ValueError,'conservation'):mass_conservation(mass_properties(m),mass_properties(new))


class WorkflowTests(unittest.TestCase):
    def setup_config(self,tmp):
        root=Path(tmp);source=root/'source';source.mkdir()
        for name in ('structure.bdf','results_analysis/analysis_summary.json','results_analysis/revised_element_roles.csv'):
            p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('protected source',encoding='utf8')
        data=dict(analysis_solution='skinless_mass_retained_sol103',unit_system='SI',
            output_dir=str(root/'MA37_skinless_mass_retained_sol103'),nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes'],
            skinless_mass_retained_sol103=dict(source_result_dir=str(source),normal_modes=50,modal_shift_scale_hz=8.))
        p=root/'config.json';p.write_text(json.dumps(data),encoding='utf8')
        return ProjectConfig.from_json(p),p

    def test_prepare_zero_solver_and_repeated_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,path=self.setup_config(tmp);m,roles=fixture()
            with patch('Nastran.skinless_sol103.load_source',return_value=(m,roles,mass_properties(m))), \
                 patch('Nastran.skinless_results.geometry_figures'),patch('Nastran.skinless_sol103.solve_case') as solve:
                from main import run_case
                first=run_case(path)
                bdf=cfg.output_dir_path/'structure.bdf';before=(bdf.read_bytes(),bdf.stat().st_mtime_ns)
                second=run_case(path)
                self.assertEqual(before,(bdf.read_bytes(),bdf.stat().st_mtime_ns))
            solve.assert_not_called();self.assertEqual(first['status'],'PREPARED_NOT_RUN')
            self.assertEqual(second['numerical_status'],'NOT_RUN');self.assertEqual(second['solver_calls'],0)
            deck=(cfg.output_dir_path/'sol103/main_sol103.bdf').read_text()
            self.assertIn("INCLUDE '../structure.bdf'",deck);self.assertIn('EIGRL,1,,0.2,50,1,15,8.0,MASS',deck)
            self.assertNotIn('SPC',deck);self.assertNotIn('SUPORT',deck)
            self.assertEqual(first['source_preservation_status'],'PASS')

    def test_missing_source_never_dispatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp)
            with patch('Nastran.skinless_sol103.load_source',side_effect=ValueError('missing OP2')), \
                 patch('Nastran.skinless_sol103.solve_case') as solve:
                result=run_diagnostic(cfg,run_requested=True)
            solve.assert_not_called();self.assertEqual(result['precheck_status'],'FAIL')
            self.assertEqual(result['solver_calls'],0);self.assertIn('missing OP2',result['error'])

    def test_native_failure_is_not_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);m,roles=fixture()
            def failure(*args):
                args[-1].update(status='FAIL',reused_native=False)
                raise ValueError('native mechanism')
            with patch('Nastran.skinless_sol103.load_source',return_value=(m,roles,mass_properties(m))), \
                 patch('Nastran.skinless_results.geometry_figures'), \
                 patch('Nastran.skinless_sol103.solve_case',side_effect=failure) as solve:
                result=run_diagnostic(cfg,run_requested=True)
            solve.assert_called_once();self.assertEqual(solve.call_args.args[2],103)
            self.assertEqual(result['numerical_status'],'FAIL');self.assertEqual(result['adoption_status'],'DIAGNOSTIC_ONLY')

    def test_output_source_overlap_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp)
            cfg.skinless_mass_retained_sol103['source_result_dir']=str(cfg.output_dir_path)
            with self.assertRaisesRegex(ValueError,'overlaps'):settings(cfg)
            self.assertFalse(cfg.output_dir_path.exists())

    def test_completed_native_reuse_does_not_solve(self):
        from Nastran.shell_thickness_revision import solve_case
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);directory=Path(tmp)/'native';directory.mkdir()
            inputs=[directory/'structure.bdf',directory/'main_sol103.bdf']
            for p in inputs:p.write_text('input')
            for suffix in ('f06','f04','log','op2'):(directory/f'main_sol103.{suffix}').write_text('native')
            state={}
            with patch('Nastran.shell_thickness_revision.completed'), \
                 patch('Nastran.shell_thickness_revision.run_nastran') as solve:
                result=solve_case(cfg,directory,103,inputs,lambda:('checked',[],None),state)
            solve.assert_not_called();self.assertTrue(state['reused_native']);self.assertEqual(result[0],'checked')

    def test_fresh_native_with_failed_rigid_space_cannot_be_reused(self):
        from types import SimpleNamespace
        from Nastran.shell_thickness_revision import solve_case
        from Nastran.skinless_sol103 import accepted_modes
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);directory=Path(tmp)/'native';directory.mkdir()
            inputs=[directory/'structure.bdf',directory/'main_sol103.bdf']
            for p in inputs:p.write_text('input')
            for suffix in ('f06','f04','log','op2'):(directory/f'main_sol103.{suffix}').write_text('native')
            state={}
            with patch('Nastran.shell_thickness_revision.completed'), \
                 patch('Nastran.skinless_sol103.read_modes',return_value=({'status':'MODAL_ANOMALIES'},[],None)), \
                 patch('Nastran.shell_thickness_revision.run_nastran',return_value=SimpleNamespace(elapsed_seconds=.1)) as solve:
                with self.assertRaisesRegex(ValueError,'rigid-space'):
                    solve_case(cfg,directory,103,inputs,lambda:accepted_modes(None,directory,{}),state)
            solve.assert_called_once();self.assertFalse(state['reused_native']);self.assertEqual(state['status'],'FAIL')

    def test_stale_native_is_recomputed(self):
        from Nastran.shell_thickness_revision import solve_case
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);directory=Path(tmp)/'native';directory.mkdir()
            inputs=[directory/'structure.bdf',directory/'main_sol103.bdf']
            for p in inputs:p.write_text('changed input')
            def native(*args,**kwargs):
                for suffix in ('f06','f04','log','op2'):(directory/f'main_sol103.{suffix}').write_text('new native')
                return SimpleNamespace(elapsed_seconds=.1)
            state={}
            with patch('Nastran.shell_thickness_revision.completed'), \
                 patch('Nastran.shell_thickness_revision.run_nastran',side_effect=native) as solve:
                solve_case(cfg,directory,103,inputs,lambda:('checked',[],None),state)
            solve.assert_called_once();self.assertFalse(state['reused_native'])

    def test_internal_root_mpc_is_selected_in_sol103(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);m,roles=MassAndConnectionTests().ball_joint_fixture()
            with patch('Nastran.skinless_sol103.load_source',return_value=(m,roles,mass_properties(m))), \
                 patch('Nastran.skinless_results.geometry_figures'),patch('Nastran.skinless_sol103.solve_case') as solve:
                result=run_diagnostic(cfg)
            self.assertEqual(result['status'],'PREPARED_NOT_RUN');solve.assert_not_called()
            deck=(cfg.output_dir_path/'sol103/main_sol103.bdf').read_text()
            self.assertRegex(deck,r'MPC\s*=\s*1')
            self.assertEqual(result['relative_motion_check']['admissible_rigid_motions'],6)

    def test_rejected_native_data_stays_unaccepted(self):
        self.native_diagnostic_case(fatal=False)

    def test_fatal_native_is_not_read_as_valid_modes(self):
        self.native_diagnostic_case(fatal=True)

    def native_diagnostic_case(self,fatal):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);m,roles=fixture()
            def failure(*args):
                directory=args[1];args[-1].update(status='FAIL',reused_native=False)
                for suffix in ('f06','f04','log','op2'):
                    text=('FATAL ERROR\n' if fatal else '')+'END OF JOB' if suffix=='f06' else 'Analysis complete 0'
                    (directory/f'main_sol103.{suffix}').write_text(text)
                raise ValueError('unaccepted native messages')
            with patch('Nastran.skinless_sol103.load_source',return_value=(m,roles,mass_properties(m))), \
                 patch('Nastran.skinless_results.geometry_figures'), \
                 patch('Nastran.skinless_sol103.solve_case',side_effect=failure), \
                 patch('Nastran.skinless_sol103.read_modes',return_value=({'status':'PASS','modal_check':{'status':'PASS'}},[],None)) as read:
                result=run_diagnostic(cfg,run_requested=True)
            self.assertEqual(result['numerical_status'],'FAIL')
            self.assertEqual(result['adoption_status'],'DIAGNOSTIC_ONLY')
            if fatal:
                read.assert_not_called()
            else:
                read.assert_called_once()
                self.assertEqual(result['modal']['status'],'DIAGNOSTIC_UNACCEPTED_NATIVE')

    def test_failed_or_prepared_run_removes_stale_modal_products_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);m,roles=fixture();analysis=cfg.output_dir_path/'results_analysis';analysis.mkdir(parents=True)
            for name in ('modal_frequencies.csv','modal_frequencies.png','mode_07.png','keep_user_notes.txt'):(analysis/name).write_text('old')
            with patch('Nastran.skinless_sol103.load_source',return_value=(m,roles,mass_properties(m))),patch('Nastran.skinless_results.geometry_figures'):
                result=run_diagnostic(cfg)
            self.assertFalse((analysis/'mode_07.png').exists());self.assertFalse((analysis/'modal_frequencies.csv').exists())
            self.assertTrue((analysis/'keep_user_notes.txt').exists())
            self.assertFalse(result['gui']['mode_results_available'])

    def test_search_upper_must_be_finite_and_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp)
            for value in (-1,float('inf')):
                cfg.skinless_mass_retained_sol103['modal_search_upper_hz']=value
                with self.assertRaisesRegex(ValueError,'upper frequency'):settings(cfg)

    def test_mapio_argument_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,_=self.setup_config(tmp);cfg.nastran_command_args=[]
            with self.assertRaisesRegex(ValueError,'mapio'):settings(cfg)


if __name__ == '__main__':
    unittest.main()
