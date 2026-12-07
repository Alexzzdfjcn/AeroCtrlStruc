"""Stage 1 unit checks: temporary fixtures only; no native solver execution."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran import ch5_unpowered_ase_structure as stage


def fixture_model():
    model = BDF(debug=False)
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    model.add_pbar(13000005, 1, A=.01, i1=1e-4, i2=1e-4, j=1e-4)
    for nid, yz in enumerate([(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)], 1):
        model.add_grid(nid, [10., *yz])
    for eid, (a, b) in enumerate([(1, 2), (2, 3), (3, 4), (4, 1)], 1):
        model.add_cbeam(eid, 13000005, [a, b], x=[1., 0., 0.], g0=None)
    return model


def measurement_model():
    model = BDF(debug=False)
    model.add_mat1(1,70e9,None,.33,rho=2700.)
    model.add_pbar(13000005,1,A=.01,i1=1e-4,i2=1e-4,j=1e-4)
    for x,top,bottom,y,z in [(6.617,11030161,11030173,.0012,-1.114),
                             (17.347,11030305,11030317,0.,-1.147),
                             (24.353,11030401,11030413,0.,-1.147)]:
        for nid,point in [(top,[x,y*.9,2.474]),(bottom,[x,y,z]),
                           (bottom+1,[x,1.5,0.]),(bottom+2,[x,-1.5,0.])]:
            model.add_grid(nid,point)
        ring = [top,bottom+1,bottom,bottom+2]
        for a,b in zip(ring,ring[1:]+ring[:1]):
            model.add_cbeam(len(model.elements)+1,13000005,[a,b],x=[1.,0.,0.],g0=None)
    model.add_grid(11031614,[6.617,.0012,-.221])
    model.add_cbeam(len(model.elements)+1,13000005,[11030173,11031614],x=[0.,1.,0.],g0=None)
    for pid,sign,span in [(6,-1.,4.786),(4,-1.,7.18),(10,1.,4.786),(8,1.,7.18),
                          (2,1.,.5),(5,-1.,2.5),(9,1.,2.5)]:
        model.add_pshell(pid,mid1=1,t=.002)
        start = 20000000+pid*10
        for k,point in enumerate([[14.,sign*1.8,0.],[21.,sign*span,.2],[23.,sign*1.8,0.]]):
            model.add_grid(start+k,point)
        model.add_ctria3(100+pid,pid,[start,start+1,start+2])
    return model


class StageOneTests(unittest.TestCase):
    def test_cli_modes_and_mutual_exclusion(self):
        args = stage.parser().parse_args([])
        self.assertFalse(args.run or args.postprocess_only)
        self.assertEqual(args.config.name, 'project_config_ch5_unpowered_ase.json')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            stage.parser().parse_args(['--run', '--postprocess-only'])
        self.assertEqual(caught.exception.code, 2)

    def test_steiner_mass_center_and_tensor(self):
        base = dict(mass_kg=2., cg_m=[0., 0., 0.], inertia_cg_kg_m2=np.eye(3).tolist())
        actual = stage.add_point_mass(base, 2., [2., 0., 1.])
        np.testing.assert_allclose(actual['cg_m'], [1., 0., .5])
        np.testing.assert_allclose(actual['inertia_cg_kg_m2'], [[2., 0., -2.], [0., 6., 0.], [-2., 0., 5.]])
        self.assertEqual(actual['mass_kg'], 4.)
        np.testing.assert_allclose(base['inertia_cg_kg_m2'], np.eye(3))

    def test_reference_frd_tensor_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'reference.csv'
            path.write_text('x_ns_m,mass_kg,cg_basic_x_m,cg_basic_y_m,cg_basic_z_m,Ixx_kg_m2,Iyy_kg_m2,Izz_kg_m2,Ixy_kg_m2,Ixz_kg_m2,Iyz_kg_m2\n'
                            '8.839,10,1,2,3,20,30,40,4,5,6\n', encoding='utf-8')
            result = stage.reference_properties(path, 8.839)
            np.testing.assert_allclose(result['inertia_cg_kg_m2'], [[20., -4., 5.], [-4., 30., -6.], [5., -6., 40.]])

    def test_mass_limit_is_strict_and_componentwise(self):
        base = dict(mass_kg=10., cg_m=[1., .00005, 2.], inertia_cg_kg_m2=np.eye(3).tolist())
        self.assertEqual(stage.compare_mass(base, base)['status'], 'PASS')
        changed = dict(base, cg_m=[1., .000051, 2.])
        self.assertEqual(stage.compare_mass(changed, base)['status'], 'FAIL')

    def test_native_inertia_uses_norm_and_diagonal_not_small_product(self):
        reference = dict(mass_kg=10.,cg_m=[1.,.00005,2.],
            inertia_cg_kg_m2=[[100.,0.,0.],[0.,100.,.001],[0.,.001,100.]])
        actual = dict(reference,inertia_cg_kg_m2=[[100.01,0.,0.],[0.,100.,0.],[0.,0.,100.]])
        result = stage.compare_mass(actual,reference)
        self.assertEqual(result['status'],'PASS')
        inertia = result['quantities']['inertia_cg_kg_m2']
        self.assertEqual(inertia['max_relative_error'],1.)
        self.assertLess(inertia['norm_relative_error'],1e-3)
        self.assertLess(inertia['max_diagonal_relative_error'],1e-3)
        excessive = dict(reference,inertia_cg_kg_m2=[[100.,1.,0.],[1.,100.,.001],[0.,.001,100.]])
        self.assertEqual(stage.compare_mass(excessive,reference)['status'],'FAIL')

    def test_native_inertia_diagonal_is_checked_independently(self):
        reference = dict(mass_kg=10.,cg_m=[1.,1.,1.],inertia_cg_kg_m2=np.diag([1.,1e6,1e6]).tolist())
        actual = dict(reference,inertia_cg_kg_m2=np.diag([1.0011,1e6,1e6]).tolist())
        result = stage.compare_mass(actual,reference)
        self.assertLess(result['quantities']['inertia_cg_kg_m2']['norm_relative_error'],1e-3)
        self.assertEqual(result['status'],'FAIL')
        self.assertEqual(stage.compare_mass(dict(reference,mass_kg=10.0002),reference)['status'],'FAIL')

    def test_analytical_steiner_keeps_one_trillionth_limit(self):
        reference = dict(mass_kg=10.,cg_m=[1.,1.,1.],inertia_cg_kg_m2=np.eye(3).tolist())
        self.assertEqual(stage.compare_mass(reference,reference,mathematical=True)['status'],'PASS')
        changed = dict(reference,mass_kg=10.+1e-10)
        self.assertEqual(stage.compare_mass(changed,reference)['status'],'PASS')
        self.assertEqual(stage.compare_mass(changed,reference,mathematical=True)['status'],'FAIL')

    def test_measurements_use_outer_tips_inner_roots_and_ventral_imus(self):
        model = measurement_model()
        points = stage.measurement_points(model)
        for side,pid,root_pid in [('left',4,6),('right',8,10)]:
            tip,root = points[f'{side}_wingtip'],points[f'{side}_wingroot']
            self.assertAlmostEqual(abs(tip['xyz_basic_m'][1]),7.18)
            self.assertEqual(tip['skin_pid'],pid)
            self.assertEqual(root['skin_pid'],root_pid)
            self.assertAlmostEqual(abs(root['xyz_basic_m'][1]),1.8)
        for name,nid in [('imu_fwd',11030173),('imu_mid',11030317),('imu_aft',11030413)]:
            self.assertEqual(points[name]['grid_id'],nid)
            self.assertLess(points[name]['xyz_basic_m'][2],0.)

    def test_lowest_global_5s5a_excludes_nonlifting_local_modes(self):
        symmetric = {7,9,11,12,15,17,22}
        antisymmetric = {8,10,13,14,16,18}
        rows = []
        for mode in sorted(symmetric|antisymmetric,reverse=True):
            parity = 1. if mode in symmetric else -1.
            if mode==15:parity=.9853
            if mode==16:parity=-.9700
            local = mode in {11,13,17}
            rows.append(dict(mode=mode,frequency_hz=float(mode),classification='ELASTIC',
                mirror_correlation=parity,wing_max_amplitude_ratio=.004 if local else .5,
                tail_max_amplitude_ratio=.003 if local else .1))
        selected = stage.select_basis_modes(rows)
        self.assertEqual([rows[i]['mode'] for i in selected],[7,9,12,15,22,8,10,14,16,18])
        self.assertEqual(max(rows[i]['mode'] for i in selected),22)

    def test_basis_thresholds_keep_lifting_boundary_and_reject_mixed_mode(self):
        rows = [dict(mode=i,frequency_hz=float(i),classification='ELASTIC',mirror_correlation=p,
                     wing_max_amplitude_ratio=w,tail_max_amplitude_ratio=t)
                for i,p,w,t in [(7,.95,.05,0.),(8,-.95,0.,.05),(9,.949,.8,.8),(10,1.,.049,.049)]]
        self.assertEqual(stage.select_basis_modes(rows),[0,1])

    def test_mass_mount_is_independent_full_rank_and_free(self):
        model = fixture_model()
        motion = stage.relative_motion_audit(model)
        self.assertEqual(motion['admissible_rigid_motions'], 6)
        mass = stage.mount_mass(model, dict(mass_kg=4000., position_basic_m=[8.839, 0., 0.]))
        self.assertEqual(mass['patch_rank'], 6)
        self.assertEqual(mass['support_grid_ids'], [1, 2, 3, 4])
        self.assertLess(mass['rigid_reproduction_residual'], 1e-10)
        self.assertEqual(model.masses[mass['conm2_id']].mass, 4000.)
        np.testing.assert_array_equal(model.masses[mass['conm2_id']].I, np.zeros(6))
        self.assertFalse(model.spcs or model.mpcs or model.suport)
        stage.validate_dependencies(model)

    def test_dependent_frame_ring_cannot_be_used(self):
        model = fixture_model()
        for n in range(1, 5):
            others = []
            for k in range(3):
                nid = 10+3*n+k
                model.add_grid(nid, [9., float(k), float(k%2)])
                others.append(nid)
            model.add_rbe3(100+n, n, '123456', [1.], ['123'], [others])
        with self.assertRaisesRegex(ValueError, 'No full-rank'):
            stage.mount_mass(model, dict(mass_kg=4000., position_basic_m=[8.839, 0., 0.]))

    def test_duplicate_dependent_dof_and_cycle_rejected(self):
        model = fixture_model()
        model.add_rbe3(101, 1, '123456', [1.], ['123'], [[2, 3, 4]])
        model.add_rbe3(102, 1, '123456', [1.], ['123'], [[2, 3, 4]])
        with self.assertRaises(ValueError):
            stage.validate_dependencies(model)
        model.rigid_elements.pop(102)
        model.add_rbe3(103, 2, '123456', [1.], ['123'], [[1, 3, 4]])
        with self.assertRaises(ValueError):
            stage.validate_dependencies(model)

    def test_mat1_two_variants_readback_and_native_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = fixture_model()
            stage.mount_mass(model, dict(mass_kg=4000., position_basic_m=[8.839, 0., 0.]))
            for name, alpha in stage.VARIANTS.items():
                result = stage.prepare_case(model, Path(tmp)/name, alpha)
                mat = result.materials[1]
                self.assertEqual(mat.e, 70e9*alpha)
                self.assertAlmostEqual(mat.g, mat.e/(2*1.33), delta=1e-3)
                self.assertEqual(mat.nu, .33)
                self.assertEqual(mat.rho, 2700.)
                self.assertEqual(result.methods[1].nd, 50)
                self.assertEqual(result.methods[1].norm, 'MASS')
                self.assertEqual(result.methods[1].shfscl, 8.)
                self.assertEqual(result.params['COUPMASS'].values, [1])
                self.assertEqual(result.params['GRDPNT'].values, [0])
                self.assertEqual(result.params['POST'].values, [-1])

    def test_dry_run_never_submits(self):
        c = stage.load_config(stage.WORKSPACE/'project_config_ch5_unpowered_ase.json')
        properties = dict(mass_kg=31535.26710577486, cg_m=[17., 0., 0.], inertia_cg_kg_m2=np.eye(3).tolist())
        expected = stage.add_point_mass(properties, 4000., [8.839, 0., 0.])
        with tempfile.TemporaryDirectory() as tmp:
            c['output_dir'] = Path(tmp)
            with patch.object(stage, 'read_bdf_no_xref', return_value=fixture_model()), \
                 patch.object(stage, 'centroid_mass_properties', return_value=properties), \
                 patch.object(stage, 'material_mass_properties', return_value=properties), \
                 patch.object(stage, 'reference_properties', return_value=expected), \
                 patch.object(stage, 'measurement_points', return_value={}), \
                 patch.object(stage, 'prepare_case') as prepare, patch.object(stage, 'run_nastran') as native:
                summary = stage.execute(c)
            self.assertEqual(summary['status'], 'PREPARED_NOT_RUN')
            self.assertEqual(prepare.call_count, 2)
            native.assert_not_called()

    def test_postprocess_failure_never_prepares_or_submits(self):
        c = stage.load_config(stage.WORKSPACE/'project_config_ch5_unpowered_ase.json')
        with tempfile.TemporaryDirectory() as tmp:
            c['output_dir'] = Path(tmp)
            with patch.object(stage, 'prepare_case') as prepare, patch.object(stage, 'run_nastran') as native:
                summary = stage.execute(c, postprocess_only=True)
            self.assertEqual(summary['status'], 'FAIL')
            self.assertEqual(summary['solver_calls_this_invocation'], 0)
            prepare.assert_not_called()
            native.assert_not_called()

    def test_solver_arguments_and_reuse_are_mocked(self):
        c = stage.load_config(stage.WORKSPACE/'project_config_ch5_unpowered_ase.json')
        with tempfile.TemporaryDirectory() as tmp:
            c['output_dir'], c['scratch_root'] = Path(tmp), Path(tmp)/'scratch'
            with patch.object(stage, 'native_completion', side_effect=[ValueError('missing'), {}]), \
                 patch.object(stage, 'run_nastran', return_value=SimpleNamespace(returncode=0, elapsed_seconds=2.)) as native:
                result = stage.solve_case(c, 'E05')
            self.assertFalse(result['reused'])
            args = native.call_args.args[1].nastran_command_args
            self.assertIn('memory=16gb', args)
            self.assertIn('smp=8', args)
            self.assertIn('sysfield=mapio=no,report=yes,timing=yes', args)
            self.assertIn('sysfield=SCR*(BUFFIO=YES,RAW=YES)', args)
            with patch.object(stage, 'native_completion', return_value={}), patch.object(stage, 'run_nastran') as native:
                self.assertTrue(stage.solve_case(c, 'E05')['reused'])
                native.assert_not_called()

    def test_unchanged_input_retains_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'a.bdf'
            stage.write_changed(path, 'same\n')
            previous = path.stat().st_mtime_ns
            stage.write_changed(path, 'same\n')
            self.assertEqual(path.stat().st_mtime_ns, previous)

    def test_large_field_rounding_is_separate_from_a_geometry_change(self):
        self.assertTrue(stage.bdf_fields_equal([17.3469907095195], [17.3469907095]))
        self.assertTrue(stage.bdf_fields_equal([-.49547980513218], [-.4954798051]))
        self.assertTrue(stage.bdf_fields_equal([28.35583435129], [28.355834351]))
        self.assertFalse(stage.bdf_fields_equal([17.3469907095195], [17.346991]))

    def test_native_completion_rejects_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('structure.bdf', 'main_sol103.bdf'):
                (root/name).write_text('input')
            for suffix, text in [('.op2', 'binary fixture'), ('.log', 'Analysis complete 0'),
                                  ('.f06', 'END OF JOB\n*** USER FATAL MESSAGE 1')]:
                (root/('main_sol103'+suffix)).write_text(text)
            with self.assertRaisesRegex(ValueError, 'completion check'):
                stage.native_completion(root)

    def test_mirror_triangle_interpolation_handles_nonmatching_meshes(self):
        model = BDF(debug=False)
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        for pid in (6, 10):
            model.add_pshell(pid, mid1=1, t=.002)
        xyz = np.array([[0.,-1.,0.], [2.,-1.,0.], [0.,-3.,0.],
                        [0.,1.,0.], [2.,1.,0.], [0.,3.,0.], [.5,-1.5,0.]])
        for nid, point in enumerate(xyz, 1):
            model.add_grid(nid, point)
        for eid, nodes in enumerate([[1,2,7], [2,3,7], [3,1,7]], 1):
            model.add_ctria3(eid, 6, nodes)
        model.add_ctria3(4, 10, [4,5,6])
        data = np.zeros((2, 7, 6))
        x,y,_ = xyz.T
        data[0,:,:3] = np.column_stack((1+.2*x, .3*y, np.ones(7)*.5))
        data[0,:,3:] = np.column_stack((y, 1+x, .2*y))
        data[1] = data[0]*np.sign(y)[:,None]
        table = SimpleNamespace(data=data, node_gridtype=np.column_stack((np.arange(1,8),np.ones(7))))
        polar, axial, geometry = stage.mirror_correlations(model, table)
        np.testing.assert_allclose(polar, [1.,-1.], atol=1e-14)
        np.testing.assert_allclose(axial, [1.,-1.], atol=1e-14)
        self.assertAlmostEqual(geometry['matched_skin_area_fraction'], 1.)

    def test_mirror_five_mm_tolerance_reports_rejected_actual_gap(self):
        model = BDF(debug=False)
        model.add_mat1(1,70e9,None,.33,rho=2700.)
        for pid in (6,10):model.add_pshell(pid,mid1=1,t=.002)
        xyz = np.array([[0.,-1.,0.],[2.,-1.,0.],[0.,-3.,0.],
                        [0.,1.,.003],[2.,1.,.003],[0.,3.,.003],
                        [0.,-1.,.02],[2.,-1.,.02],[0.,-3.,.02]])
        for nid,point in enumerate(xyz,1):model.add_grid(nid,point)
        model.add_ctria3(1,6,[1,2,3])
        model.add_ctria3(2,10,[4,5,6])
        model.add_ctria3(3,6,[7,8,9])
        table = SimpleNamespace(data=np.ones((1,9,6)),
            node_gridtype=np.column_stack((np.arange(1,10),np.ones(9))))
        self.assertEqual(stage.LIMITS['mirror_gap_m'],.005)
        _,_,geometry = stage.mirror_correlations(model,table)
        left = next(r for r in geometry['components'] if r['pid']==6)
        self.assertEqual(left['accepted_nodes'],3)
        self.assertEqual(left['rejected_nodes'],3)
        self.assertAlmostEqual(left['maximum_gap_m'],.017)
        self.assertAlmostEqual(left['maximum_accepted_gap_m'],.003)

    def test_successful_postprocess_exports_actual_basis_status_without_solver(self):
        model = measurement_model()
        ids = sorted(model.nodes)
        data = np.random.default_rng(37).normal(size=(50,len(ids),6))
        body_node = next(iter(e.node_ids[0] for e in model.elements.values() if e.pid==2))
        for mode in (11,13,17):
            data[mode-1] = 0.
            data[mode-1,ids.index(body_node),0] = 1.
        table = SimpleNamespace(data=data,node_gridtype=np.column_stack((ids,np.ones(len(ids)))),modes=np.arange(1,51))
        parity = np.zeros(50)
        parity[np.array([7,9,11,12,15,17,22])-1] = .98
        parity[np.array([8,10,13,14,16,18])-1] = -.97
        source = dict(mass_kg=2.,cg_m=[0.,0.,0.],inertia_cg_kg_m2=np.eye(3).tolist())
        expected = stage.add_point_mass(source,4000.,[8.839,0.,0.])
        cases = []
        for name in stage.VARIANTS:
            rows = [dict(mode=i,frequency_hz=i if name=='E05' else i/np.sqrt(.5),
                         classification='RIGID_BODY' if i<=6 else 'ELASTIC') for i in range(1,51)]
            native = dict(status='PASS',native_mass=expected,modal_check=dict(status='PASS',rigid_motion_rank=6),
                          mass_comparison=stage.compare_mass(expected,expected))
            cases.append((model,table,rows,native))
        c = stage.load_config(stage.WORKSPACE/'project_config_ch5_unpowered_ase.json')
        with tempfile.TemporaryDirectory() as tmp:
            c['output_dir'] = Path(tmp)
            for coverage,accepted in [(1.,True),(.94,False)]:
                with self.subTest(coverage=coverage), \
                     patch.object(stage,'read_case',side_effect=cases), \
                     patch.object(stage,'read_bdf_no_xref',return_value=model), \
                     patch.object(stage,'material_mass_properties',return_value=source), \
                     patch.object(stage,'reference_properties',return_value=expected), \
                     patch.object(stage,'mirror_correlations',return_value=(parity,parity,
                         dict(matched_skin_area_fraction=coverage,components=[]))), \
                     patch.object(stage,'savemat') as save, patch.object(stage,'prepare_case') as prepare, \
                     patch.object(stage,'solve_case') as solve, patch.object(stage,'run_nastran') as native:
                    summary = stage.execute(c,postprocess_only=True)
                self.assertEqual(summary['status'],'PASS' if accepted else 'COMPLETED_WITH_ACCEPTANCE_FAILURES')
                self.assertEqual(summary['solver_calls_this_invocation'],0)
                self.assertEqual(summary['N_modes'],22)
                self.assertEqual(save.call_count,2)
                for call in save.call_args_list:
                    payload = call.args[1]
                    self.assertEqual(payload['basis_selection_status']=='PASS',accepted)
                    self.assertEqual(payload['stage1_status'],summary['status'])
                    np.testing.assert_array_equal(payload['native_mode_ids'],[7,9,12,15,22,8,10,14,16,18])
                    np.testing.assert_array_equal(payload['monitor_skin_pids'],[4,6,8,10])
                prepare.assert_not_called()
                solve.assert_not_called()
                native.assert_not_called()


if __name__ == '__main__':
    unittest.main()
