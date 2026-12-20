"""Independent mathematical and boundary tests; no solver/network calls."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

from Nastran.ch5_rt_ase.config import load_config, hardware_mass, output_path
from Nastran.ch5_rt_ase.aero_gaf import (frequency_plan, collocation_points, physical_gust_column,
    validate_gust_static, static_even_limit, align_native_basis, project_native_gaf, validate_export,
    sol145_export_text, read_panel_geometry, prepare_deck_bundle)
from Nastran.ch5_rt_ase.modal_basis import modal_mac, section_inertia_recovery, native_wrbm, track_by_grid, PART_GROUPS
from Nastran.ch5_rt_ase.modal_basis import relative_tip_motion, select_global_modes
from Nastran.ch5_rt_ase.ms_rfa import (evaluate, fit_joint, realize_joint, recovery_error,
                                     solve_pk, pk_residual, _fit_rank)
from Nastran.ch5_rt_ase.piston_unsteady import unsteady_piston, static_from_chapter4
from Nastran.ch5_rt_ase.remote_runner import resource_plan, prepared_command, submit, password_from_environment


class ConfigurationTests(unittest.TestCase):

    def test_sharded_gaf_target_parsing_and_paths(self):
        from Nastran.ch5_rt_ase.sharded_gaf import _parse_targets
        parsed=_parse_targets(['M00_ref_S:1.4:6','PF_S_star:1.4:7'])
        self.assertEqual(parsed,[('M00_ref_S',1.4,6),('PF_S_star',1.4,7)])
        with self.assertRaises(ValueError):
            _parse_targets(['UNKNOWN:1.4:7'])

    def test_round3_native_task_scope_and_mesh_levels(self):
        from Nastran.ch5_rt_ase.round3_native import native_tasks
        tasks=native_tasks()
        self.assertEqual(len(tasks),12)
        self.assertEqual(len({t['relative_case'] for t in tasks}),12)
        self.assertTrue(all(t['relative_case'].startswith('m2_pilot_and_inheritance/') for t in tasks))
        self.assertTrue(all('sub7_' in t['relative_case'] for t in tasks if '/M00_ref_S/' not in t['relative_case']))
        self.assertTrue(all(len(t['required'])==29 for t in tasks))

    def test_readiness_uses_valid_m2_wrbm_and_reports_actual_model_blockers(self):
        import tempfile
        from Nastran.ch5_rt_ase.pilot_runner import readiness
        c=load_config();scratch=Path(c['local_scratch'])/'tmp'
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root=Path(tmp);native=root/'M00_ref_S/results_analysis';native.mkdir(parents=True)
            (native/'modal_baseline_summary.json').write_text(json.dumps(dict(basis_status='PASS',wrbm=dict(status='PASS'))))
            (root/'results_analysis').mkdir()
            (root/'results_analysis/analysis_summary.json').write_text(json.dumps(dict(mesh_failed_mach=[.6],rfa_final_pass=6)))
            s=readiness(dict(c,m2_output_dir=str(root)))
            self.assertFalse(s['ready'])
            self.assertNotIn('NATIVE_WRBM_NOT_ACCEPTED',s['blockers'])
            self.assertIn('NATIVE_MESH_INDEPENDENCE_NOT_ACCEPTED',s['blockers'])
            self.assertIn('FIVE_MACH_JOINT_RFA_NOT_ACCEPTED',s['blockers'])

    def test_active_case_inputs_are_not_replaced(self):
        from unittest.mock import Mock
        from Nastran.ch5_rt_ase.pilot_runner import require_inactive
        client=Mock()
        for status in ('QUEUED','RUNNING'):
            client.read_json.return_value={'status':status}
            with self.assertRaises(ValueError):
                require_inactive(client,'m2_pilot_and_inheritance/M00_ref_S/sol103')
        client.read_json.return_value={'status':'PASS'}
        require_inactive(client,'m2_pilot_and_inheritance/M00_ref_S/sol103')

    def test_readme_cli_examples_parse_without_execution(self):
        import ast
        import argparse
        import shlex
        from Nastran.ch5_rt_ase.pilot_runner import CASES
        root=Path(__file__).resolve().parents[2]
        parsers={}
        for name in ('modal_basis','pilot_runner','postprocess','m2_fit','native_checks','report','round3_native','sharded_gaf','d3_hardware','d4_morph_doe','d4_surrogate_coopt','ch5_closing_diagnostics','ch5_synthesis'):
            parser=argparse.ArgumentParser()
            tree=ast.parse((root/'Nastran/ch5_rt_ase'/f'{name}.py').read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr!='add_argument': continue
                if not isinstance(node.func.value,ast.Name) or node.func.value.id!='parser': continue
                kwargs={}
                for item in node.keywords:
                    if item.arg in ('default','type'): continue
                    kwargs[item.arg]=(CASES if isinstance(item.value,ast.Name) and item.value.id=='CASES' else ast.literal_eval(item.value))
                for item in node.keywords:
                    if item.arg=='type' and isinstance(item.value,ast.Name) and item.value.id in ('int','float'):
                        kwargs['type']={'int':int,'float':float}[item.value.id]
                parser.add_argument(*(ast.literal_eval(a) for a in node.args),**kwargs)
            parsers[name]=parser
        count=0
        for line in (root/'docs/ch5_rt_ase_README.md').read_text(encoding='utf-8').splitlines():
            if not line.startswith('D:/anaconda3/') or ' -m Nastran.ch5_rt_ase.' not in line: continue
            tokens=shlex.split(line); at=tokens.index('-m'); name=tokens[at+1].rsplit('.',1)[-1]
            parsers[name].parse_args(tokens[at+2:]); count+=1
        self.assertGreater(count,15)

    def test_five_mach_thermal_and_actuators(self):
        c = load_config()
        self.assertEqual([x['height_km'] for x in c['conditions']], [5, 13, 29, 44, 52])
        self.assertEqual([x['E_GPa'] for x in c['conditions']], [70, 70, 56, 35, 35])
        self.assertEqual(c['actuator']['position_deg'], [40, 20, 30])
        self.assertEqual(c['conditions'][-1]['profile_s'], [1, 1.5, 10.5, 11, 20])

    def test_all_d3_candidates_zero_mass_gain(self):
        c = load_config()
        for candidate in c['hardware']['candidates']:
            mass = hardware_mass(c, c['hardware']['structures'][candidate['structure']])
            self.assertLessEqual(mass, c['hardware']['mass_struct_max_kg'])
        self.assertEqual(len(c['hardware']['candidates']), 10)

    def test_write_boundary(self):
        with self.assertRaises(ValueError):
            output_path(Path.cwd() / 'output/MA37B_Base_Knee_Ch5_Unpowered_ASE/foo')

    def test_remote_resources_and_submission_denied(self):
        c = load_config()
        self.assertEqual(resource_plan(c, 100, 8)['total_threads'], 32)
        self.assertTrue(prepared_command(c, 'Ma0p6/sub3')['execution_enabled'])
        with self.assertRaises(RuntimeError):
            submit(c)
        with self.assertRaises(ValueError):
            prepared_command(c, '../ch4')
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaises(RuntimeError):
                password_from_environment(c)


class GeometryTests(unittest.TestCase):

    def test_mirrored_rudder_hinge_has_zero_motion_on_common_line(self):
        from Nastran.ch5_rt_ase.aero_gaf import aligned_rudder_downwash
        origin=np.array([27.,2.,1.5]);axis=np.array([.6,.6,.5]);axis/=np.linalg.norm(axis)
        right=origin+axis*.4;left=right*np.array([1.,-1.,1.])
        points=np.array([left,right]);normals=np.array([[0.,.6,.8],[0.,-.6,.8]])
        d1,d2=aligned_rudder_downwash(points,normals,['l_rudder','r_rudder'],4.,origin,axis,
                                     np.zeros((2,3)),np.zeros((2,3)))
        np.testing.assert_allclose(d2,0,atol=1e-15)
        self.assertAlmostEqual(d1[0,2],-d1[1,2])

    def test_analytic_rigid_wash_and_gust_static_identity(self):
        from Nastran.ch5_rt_ase.aero_gaf import exact_rigid_downwash
        rng=np.random.default_rng(933);points=rng.normal(size=(20,3));normal=rng.normal(size=(20,3));normal/=np.linalg.norm(normal,axis=1)[:,None]
        force=rng.normal(size=(18,20));wash=exact_rigid_downwash(points,normal,[16.24,0,0],8.17,0.)
        np.testing.assert_allclose(force@wash[:,4],physical_gust_column(force,points,normal,0,8.17,16.24).ravel(),rtol=1e-13,atol=1e-13)

    def test_panel_control_points_and_exact_gust_delay(self):
        boxes = np.array([[[0, 0, 0], [0, 2, 0], [4, 2, 0], [4, 0, 0]]], float)
        np.testing.assert_allclose(collocation_points(boxes, 'dlm'), [[3, 1, 0]])
        np.testing.assert_allclose(collocation_points(boxes, 'zona51'), [[3.8, 1, 0]])
        result = physical_gust_column(np.ones((18, 1)), [[3, 1, 0]], [[0, 0, 1]], .2, 4)
        np.testing.assert_allclose(result[:, 0], np.exp(-.3j))

    def test_static_gust_on_inclined_panels(self):
        normals = np.array([[0, 0, 1], [0, .6, .8]])
        qhj = np.arange(36).reshape(18, 2)
        alpha = qhj @ normals[:, 2]
        self.assertLess(validate_gust_static(qhj, np.zeros((2, 3)), normals, 4, alpha), 1e-10)
        with self.assertRaises(ValueError):
            validate_gust_static(qhj, np.zeros((2, 3)), normals, 4, alpha+1)

    def test_frequency_partition_and_even_static_limit(self):
        k, roles = frequency_plan(.01, 4)
        self.assertEqual(len(k), 28)
        self.assertEqual([sum(roles == s) for s in ('train', 'holdout', 'final_blind')], [20, 4, 4])
        q = 3 + 7*k[:3, None, None]**2 + 1j*k[:3, None, None]*2
        np.testing.assert_allclose(static_even_limit(k[:3], q), [[3]], rtol=1e-14)

    def test_native_projection_and_invalid_export(self):
        phi = np.eye(4)
        transform, error = align_native_basis(phi, phi[:, :2])
        self.assertLess(error, 1e-12)
        q, g = project_native_gaf(np.eye(7), np.ones((3, 7)), transform)
        np.testing.assert_allclose(q[:, :2], np.eye(2))
        self.assertEqual(g.shape, (2, 3))
        with self.assertRaises(ValueError):
            validate_export(np.eye(39), np.ones((39, 2)), [1, 1])

    def test_deck_is_text_only(self):
        k, _ = frequency_plan(.01, 2)
        text = sol145_export_text(.6, k, '../structure.bdf', 'aero.bdf', 'params.bdf', 'control.bdf')
        self.assertIn('OUTPUT4 QHH,QHJ', text)
        self.assertEqual(text.count("ASSIGN OUTPUT4='gaf_"), 28)


class ModalTests(unittest.TestCase):

    def test_hot_wrbm_and_stiffness_preserve_static_section_load(self):
        from Nastran.ch5_rt_ase.modal_basis import thermal_operators
        f=np.array([6.,12.]); recovery=np.array([[30.,-20.],[-40.,25.]])
        force=np.array([500.,700.]); reference=recovery@(force/(2*np.pi*f)**2)
        for modulus in (70.,56.,35.):
            hot_f,hot_recovery=thermal_operators(f,recovery,modulus)
            np.testing.assert_allclose(hot_recovery@(force/(2*np.pi*hot_f)**2),reference,rtol=1e-14)

    def test_native_pk_sweep_parser_checks_coordinate_completeness(self):
        import tempfile
        from Nastran.ch5_rt_ase.native_checks import read_replay_vectors
        root=Path(load_config()['local_scratch'])/'tmp'
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            p=Path(tmp)/'native.f06'
            header='EIGENVECTOR FROM THE PKS METHOD\nEIGENVALUE = -1.0 3.0\nEIGENVECTOR\n'
            p.write_text(header+'\n'.join([' 1.0 0.0']*18)+'\nFLUTTER SUMMARY\n')
            vectors=read_replay_vectors(p)
            self.assertEqual(vectors[0]['eigenvalue'],-1+3j)
            self.assertEqual(vectors[0]['coordinates'].shape,(18,))
            p.write_text(header+' 1.0 0.0\n')
            with self.assertRaises(ValueError): read_replay_vectors(p)

    def test_pk_mass_normalization_preserves_physical_response(self):
        from Nastran.ch5_rt_ase.postprocess import mass_normalized_basis
        mass=np.diag(np.r_[np.geomspace(1e3,1e6,6),np.ones(12)])
        stiffness=np.diag(np.r_[np.zeros(6),np.arange(1,13)**2*100])
        values,transform=mass_normalized_basis(mass,stiffness)
        q=np.random.default_rng(731).normal(size=(18,18))*.001
        forcing=np.arange(1.,19.)
        s=.5+5j
        native=np.linalg.solve(s*s*np.eye(18)+np.diag(values)-transform.T@q@transform,transform.T@forcing)
        physical=np.linalg.solve(s*s*mass+stiffness-q,forcing)
        np.testing.assert_allclose(transform@native,physical,rtol=1e-10,atol=1e-12)

    def test_native_worker_rejects_fatal_and_missing_outputs(self):
        import tempfile
        from Nastran.ch5_rt_ase.remote_worker import native_status,checked_path
        c=load_config()
        folder=Path(c['local_scratch'])/'tmp'
        folder.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            p=Path(tmp)
            (p/'main.f06').write_text('END OF JOB')
            (p/'main.log').write_text('Analysis complete 0')
            self.assertFalse(native_status(p,'main',['main.op2']))
            (p/'main.op2').write_bytes(b'native')
            self.assertTrue(native_status(p,'main',['main.op2']))
            (p/'main.f06').write_text('USER FATAL MESSAGE 1\nEND OF JOB')
            self.assertFalse(native_status(p,'main',['main.op2']))
        with self.assertRaises(ValueError):
            checked_path(Path(c['local_scratch']),'../../outside')

    def test_tip_motion_cancels_superposed_rigid_motion(self):
        root = np.array([2.,-3.,1.])
        arm = np.array([4.,-2.,.5])
        rotation = np.array([[.1,.2,-.3],[-.2,.4,.1]])
        translation = np.array([[3.,4.,5.],[-1.,2.,3.]])
        root_u = translation+np.cross(rotation,root)
        tip_u = translation+np.cross(rotation,root+arm)
        np.testing.assert_allclose(relative_tip_motion(tip_u,root_u,rotation,arm),0,atol=1e-15)

    def test_lowest_global_selection_keeps_asymmetric_tail(self):
        rows = [dict(family='MIXED', frequency_Hz=i, lifting_amplitude_ratio=1.,body_area_norm_fraction=.5)
                for i in range(1,15)]
        rows[3]['body_area_norm_fraction'] = .99
        ids = select_global_modes(rows)
        self.assertEqual(ids,[0,1,2,4,5,6,7,8,9,10,11,12])
        self.assertEqual(rows[3]['screening_reason'],'LIFTING_AREA_NORM_BELOW_THRESHOLD')

    def test_part_groups_match_upstream_semantic_map(self):
        path = Path(load_config()['ch4_root']) / 'project_config_rudder_twist_7775.json'
        source = json.loads(path.read_text(encoding='utf-8'))
        by_name = {name: source['component_pid_map'][region] for region, name in source['component_name_map'].items()}
        self.assertEqual(PART_GROUPS['body'], (by_name['fuselage'],))
        self.assertEqual(PART_GROUPS['elevator'], (by_name['elev'],))
        self.assertEqual(PART_GROUPS['aileron'], (by_name['l_aileron'], by_name['r_aileron']))

    def test_mac_crossing_sign_and_permutation(self):
        a = np.eye(4)
        b = a[:, [2, 0, 3, 1]] * [-1, 1, -1, 1]
        track = modal_mac(a, b, frequency_ref=[1, 2, 3, 4], frequency_new=[3, 1, 4, 2])
        self.assertEqual(track['candidate_indices'], [1, 3, 0, 2])
        self.assertAlmostEqual(track['minimum_mac'], 1)

    def test_mac_aligns_grid_ids(self):
        shape = np.arange(24.).reshape(4, 3, 2)
        result = track_by_grid([1, 2, 3, 4], shape, [4, 2, 1, 3], shape[[3, 1, 0, 2]], [1, 2], [1, 2])
        self.assertGreater(result['minimum_mac'], .999999)

    def test_cut_equilibrium_independent_origin(self):
        xyz = np.array([[2, -3, 1], [4, -5, 2.]])
        f = np.array([[[0.], [0.], [10.]], [[0.], [0.], [20.]]])
        moment, error = section_inertia_recovery(xyz, f, [1, -1, .5])
        np.testing.assert_allclose(moment[:, 0], [100, 70, 0])
        self.assertLess(error, 1e-14)

    def test_native_mass_recovery_rejects_scalar_mass(self):
        with self.assertRaises(ValueError):
            native_wrbm(np.eye(2), np.ones((2, 1)), [2], np.zeros((2, 3)), [1], [0, 0, 0])
        phi = np.zeros((12, 1))
        phi[8] = 1
        m, error = native_wrbm(sparse.eye(12), phi, [2], [[0, 0, 0], [0, 3, 0]], [1], [0, 0, 0])
        self.assertAlmostEqual(abs(m[0, 0]), 12)
        self.assertLess(error, 1e-14)


class PistonTests(unittest.TestCase):
    def test_same_source_static_gust_and_damping_work(self):
        c = load_config()
        # Exact affine displacement interpolation gives a known unit pitch slope.
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                        [0, 0, .1], [1, 0, .1], [0, 1, .1], [1, 1, .1]], float)
        phi = np.zeros((8, 3, 12))
        phi[:, 2, 0] = 1
        centers = np.array([[.5, .5, 0.]])
        normals = np.array([[0., 0., 1.]])
        for mach in (8., 12.):
            static = static_from_chapter4(c, centers, normals, [2.], ['l_wing'], phi, xyz,
                                          [0, 0, 0], np.zeros((1, 3)), mach=mach, alpha_ref_rad=.15)
            result = unsteady_piston(static, centers, normals, [2.], [0, .5, 5], 4.)
            np.testing.assert_allclose(result[0, :, :21], static['Q_phys'], atol=1e-12)
            np.testing.assert_allclose(result[0, :, -1], static['Q_phys'][:, 4], atol=1e-12)
            work = np.linalg.eigvalsh((result[-1, :, :18].imag + result[-1, :, :18].imag.T)/2)
            self.assertLessEqual(work.max(), 1e-12)
            self.assertLess(work.min(), 0)


if __name__ == '__main__':
    unittest.main()
