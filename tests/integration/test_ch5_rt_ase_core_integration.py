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


class NativeFixtureTests(unittest.TestCase):

    def test_native_mass_selection_is_inherited(self):
        from Nastran.ch5_rt_ase.pilot_runner import mass_case_control
        c = load_config()
        source = Path(c['source_case']).parent
        self.assertEqual(mass_case_control(source/'M00_ref_S'),'')
        self.assertEqual(mass_case_control(source/'PF_S_star'),'NSM = 19103\n')
        k,_ = frequency_plan(.01,4)
        bundle = prepare_deck_bundle(dict(c,source_case=str(source/'PF_S_star')),.6,k,4.)
        self.assertIn('NSM = 19103\n',bundle['files']['main_sol145.bdf'])

    def test_real_caero_geometry_order_and_units(self):
        geometry = read_panel_geometry(load_config())
        self.assertEqual(len(set(geometry['components'])), 11)
        self.assertEqual(geometry['D1JE_dlm'].shape, (len(geometry['box_ids']), 3))
        delta = geometry['points_zona51'] - geometry['points_dlm']
        chord = (geometry['corners'][:, 2]+geometry['corners'][:, 3]-
                 geometry['corners'][:, 0]-geometry['corners'][:, 1])/2
        np.testing.assert_allclose(delta, .2*chord, atol=1e-12)
        self.assertLess(abs(geometry['points_dlm']).max(), 50.)

    def test_prepared_three_control_bdf_bundle_parses_without_writes(self):
        import io
        from pyNastran.bdf.bdf import read_bdf
        k, _ = frequency_plan(.01, 4)
        bundle = prepare_deck_bundle(load_config(), .6, k, 4.)
        control = read_bdf(io.StringIO(bundle['files']['control_downwash.bdf']), punch=True, xref=False, debug=False)
        parameters = read_bdf(io.StringIO(bundle['files']['flutter_parameters.bdf']), punch=True, xref=False, debug=False)
        self.assertEqual(control.dmis['D1JE'].ncols, 3)
        self.assertEqual(len(control.epoints), 3)
        self.assertEqual(sum(len(card.reduced_freqs) for card in parameters.mkaeros), 28)

    def test_native_failure_is_not_padded(self):
        path = Path(load_config()['output_dir']) / 'modal_baseline_summary.json'
        self.assertTrue(path.is_file(), 'Run the read-only modal baseline before this integration check.')
        summary = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(summary['rigid_count'], 6)
        self.assertEqual(summary['basis_status'], 'PASS')
        self.assertEqual(summary['selected_mode_ids'],[7,8,9,10,12,14,15,16,17,19,21,22])
        self.assertNotEqual(summary['wrbm']['status'], 'PASS')


class D3HardwareTests(unittest.TestCase):
    def workspace(self):
        import tempfile
        from contextlib import contextmanager
        from Nastran.ch5_rt_ase import d3_hardware as d3
        from Nastran.ch5_rt_ase.pilot_runner import configure_scratch
        @contextmanager
        def managed():
            config=load_config();scratch=configure_scratch(config)
            with tempfile.TemporaryDirectory(dir=scratch) as temp:
                base=Path(temp);root=base/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening';root.mkdir(parents=True)
                def bounded(path):
                    path=Path(path).resolve()
                    if path!=root and root not in path.parents:raise ValueError('Test write escaped M3.')
                    return path
                with patch.object(d3,'ROOT',base),patch.object(d3,'output_path',side_effect=bounded):
                    yield d3,config,root
        return managed()

    def test_d3_layout_and_remote_requires_explicit_run(self):
        from Nastran.ch5_rt_ase import d3_hardware as d3
        c=load_config()
        self.assertEqual(d3.case_directory(c,'D3_03').name,'D3_03')
        self.assertEqual(d3.case_directory(c,'D3_03','PF_S_star').name,'D3_03_PF_S_star')
        with self.assertRaises(ValueError):d3.case_directory(c,'../M00_ref_S')
        with patch('Nastran.ch5_rt_ase.remote_runner.RemoteClient') as remote:
            with self.assertRaises(ValueError):d3.remote_tasks(c,[],run=False)
            remote.assert_not_called()

    def test_raw_structure_rejects_resizing_or_a_second_mass_mount(self):
        from types import SimpleNamespace as S
        from Nastran.ch5_rt_ase.d3_hardware import check_raw_structure
        model=S(properties={1:S(t=.007)},masses={})
        groups=[S(pids=[1],raw_bdf_t_m=.007)]
        check_raw_structure(model,groups)
        model.properties[1].t=.007*1.0543
        with self.assertRaises(ValueError):check_raw_structure(model,groups)
        model.properties[1].t=.007;model.masses={1:S(mass=4000)}
        with self.assertRaises(ValueError):check_raw_structure(model,groups)

    def test_new_native_attempt_refreshes_same_size_files_and_invalidates_only_own_cache(self):
        from types import SimpleNamespace as S
        with self.workspace() as (d3,c,root):
            directory=root/'D3_01/gaf_sub4_Ma0p6';directory.mkdir(parents=True)
            (directory/'solver_state.json').write_text(json.dumps(dict(started_epoch=1)))
            (directory/'gaf_001.op4').write_bytes(b'old')
            (directory/'physical_gaf.npz').write_bytes(b'stale')
            other=root/'D3_02/gaf_sub4_Ma0p6';other.mkdir(parents=True)
            (other/'physical_gaf.npz').write_bytes(b'keep')
            task=d3.task_for(directory.parent,directory.name,'main_sol145.bdf',['gaf_001.op4'])
            state=dict(status='PASS',started_epoch=2)
            def download(remote,local):
                local.write_text(json.dumps(state) if remote.endswith('solver_state.json') else 'new')
            with patch('Nastran.ch5_rt_ase.remote_runner.RemoteClient') as constructor:
                client=constructor.return_value
                client.read_json.return_value=state
                client.sftp.stat.return_value=S(st_size=3)
                client.download.side_effect=download
                self.assertEqual(d3.remote_tasks(c,[task],run=True,collect=True),[state])
                client.close.assert_called_once()
            self.assertEqual((directory/'gaf_001.op4').read_bytes(),b'new')
            self.assertFalse((directory/'physical_gaf.npz').exists())
            self.assertEqual((other/'physical_gaf.npz').read_bytes(),b'keep')

    def test_independent_mass_cg_and_inertia_closure(self):
        from Nastran.ch5_rt_ase.d3_hardware import mass_consistency
        truth=dict(total_mass_kg=35000.,cg_total_basic_m=[16.,0.,.3],I_total_basic_kg_m2=np.eye(3)*1e6,I_total_frd_kg_m2=np.eye(3)*1e6)
        self.assertEqual(max(mass_consistency(truth,truth).values()),0)
        for key in truth:
            wrong=dict(truth);wrong[key]=np.asarray(truth[key])+1
            with self.assertRaises(ValueError):mass_consistency(truth,wrong)

    def test_five_mach_decks_preserve_nsm_and_native_outputs(self):
        from Nastran.pynastran_adapter import read_bdf_no_xref
        with self.workspace() as (d3,c,root):
            case=root/'D3_01';case.mkdir()
            (case/'structure.bdf').write_text('GRID,1,,0.,0.,0.\n')
            loads='PARAM,INREL,-2\n'+''.join(f'FORCE,{i},1,,1.,0.,0.,1.\n' for i in range(101,106))
            d3.structural_decks(case,True,loads)
            modal=read_bdf_no_xref(case/'sol103/main_sol103.bdf')
            static=read_bdf_no_xref(case/'sol101/main_sol101.bdf')
            self.assertEqual(modal.subcases[1].params['NSM'][0],19103)
            self.assertIn('GPFORCE',modal.subcases[1].params)
            self.assertEqual(set(static.subcases),{0,1,2,3,4,5})
            for i in range(1,6):
                self.assertEqual(static.subcases[i].params['LOAD'][0],100+i)
                self.assertIn('STRESS',static.subcases[i].params)
                self.assertIn('DISPLACEMENT',static.subcases[i].params)
                self.assertEqual('GPFORCE' in static.subcases[i].params,i==1)

    def test_gaf_band_is_taken_from_own_hardware_modes(self):
        from types import SimpleNamespace as S
        with self.workspace() as (d3,c,root):
            case=root/'D3_01';(case/'results_analysis').mkdir(parents=True);(case/'aero_sub4').mkdir()
            (case/'aero_sub4/aero.bdf').write_text('$ test geometry\n')
            frequencies=np.arange(101.,113.)
            d3.write_json(case/'results_analysis/modal_baseline_summary.json',dict(basis_status='PASS',wrbm=dict(status='PASS'),frequency_by_mach_Hz={'0.6':frequencies,'4':frequencies}))
            with patch('Nastran.pynastran_adapter.read_bdf_no_xref',return_value=S(aeros=S(cref=4.))),patch(
                'Nastran.ch5_rt_ase.aero_gaf.prepare_deck_bundle',return_value=dict(files={'main_sol145.bdf':'$ prepared\n'})) as bundle:
                task=d3.prepare_gaf(c,case,.6,4)
                d3.prepare_gaf(c,case,4.,4)
            plan=json.loads((case/'gaf_sub4_Ma0p6/frequency_plan.json').read_text())
            self.assertAlmostEqual(plan['k'][-1],1.5*np.pi*112*4/c['conditions'][0]['speed_m_s'])
            self.assertEqual([plan['roles'].count(r) for r in ('train','holdout','final_blind')],[20,4,4])
            self.assertEqual(bundle.call_args.args[0]['source_case'],str(case))
            self.assertTrue(task['relative_case'].startswith('m3_hardware_screening/D3_01/'))
            self.assertTrue((case/'gaf_sub4_Ma4p0/frequency_plan.json').is_file())

    def test_m3_sharded_cli_prepares_28_single_frequency_decks_without_remote(self):
        from Nastran.ch5_rt_ase import sharded_gaf
        from Nastran.ch5_rt_ase.aero_gaf import frequency_plan
        from Nastran.pynastran_adapter import read_bdf_no_xref
        with self.workspace() as (d3,c,root):
            case=root/'D3_01';(case/'sol103').mkdir(parents=True)
            (case/'sol103/main_sol103.bdf').write_text('SOL 103\nCEND\nNSM = 19103\nBEGIN BULK\nENDDATA\n')
            parent=case/'gaf_sub7_Ma1p4';parent.mkdir()
            k,roles=frequency_plan(.01,4.)
            d3.write_json(parent/'frequency_plan.json',dict(k=k,roles=roles,cref_m=4.))
            (parent/'control_downwash.bdf').write_text('$ controls\n')
            task=d3.task_for(case,parent.name,'main_sol145.bdf',[])
            with patch.object(d3,'load_config',return_value=c),patch.object(d3,'prepare_gaf',return_value=task),patch.object(
                sharded_gaf,'output_path',side_effect=d3.output_path),patch('builtins.print'),patch(
                'Nastran.ch5_rt_ase.remote_runner.RemoteClient') as remote:
                self.assertEqual(d3.main(['--stage','gaf-sharded','--candidate','D3_01','--subdivision','7','--mach','1.4']),0)
                remote.assert_not_called()
            shards=sorted(case.glob('gaf_sub7_Ma1p4_shards/k*'))
            self.assertEqual(len(shards),28)
            for shard in shards:
                model=read_bdf_no_xref(shard/'flutter_parameters.bdf',punch=True)
                self.assertEqual(model.mkaeros[0].reduced_freqs.size,1)
                deck=(shard/'main_sol145.bdf').read_text()
                self.assertIn('NSM = 19103',deck)
                self.assertIn("../../structure.bdf",deck)

    def test_modal_adapter_uses_candidate_truth_and_tracks_against_s0(self):
        from scipy.io import savemat
        with self.workspace() as (d3,c,root):
            case=root/'D3_01';(case/'results_analysis').mkdir(parents=True)
            truth=dict(total_mass_kg=35900.,cg_total_basic_m=[16.,0.,.3],I_total_frd_kg_m2=np.eye(3)*2e6)
            d3.write_json(case/'hardware_mass_properties.json',truth)
            phi=np.zeros((4,6,12));phi[:,:3]=np.eye(12).reshape(4,3,12)
            packet=dict(node_ids=np.arange(1,5),eigenvectors=phi,frequency_Hz=np.arange(1,13.),imu_slopes_frd=np.zeros((3,3,12)))
            def native_run(config):
                adapter=json.loads(Path(config['handoff']).read_text())
                self.assertEqual(adapter['strategies']['D3']['per_mach'][0]['native_mass_kg'],35900.)
                self.assertEqual(config['source_case'],str(case))
                savemat(case/'results_analysis/modal_basis.mat',packet)
                return dict(mass=dict(native_I_frd_kg_m2=truth['I_total_frd_kg_m2']))
            with patch('Nastran.ch5_rt_ase.modal_basis.run',side_effect=native_run),patch.object(d3,'loadmat',return_value=packet):
                d3.modal_postprocess(c,case)
            tracking=json.loads((case/'results_analysis/modal_mac_vs_S0.json').read_text())
            self.assertAlmostEqual(tracking['minimum_mac'],1)

    def test_static_checks_use_strict_five_percent_and_exact_fiber_tensor(self):
        from scipy.io import savemat,loadmat
        from types import SimpleNamespace as S
        with self.workspace() as (d3,c,root):
            case=root/'D3_01';out=case/'results_analysis';out.mkdir(parents=True)
            (case/'sol101').mkdir();(case/'sol101/main_sol101.f06').write_text('END OF JOB\n')
            phi=np.zeros((4,6,12));phi[:,:3]=np.eye(12).reshape(4,3,12)
            savemat(out/'modal_basis.mat',dict(node_ids=np.arange(1,5),eigenvectors=phi,
                physical_rigid_basis=np.zeros((4,6,6)),mode_ids=np.arange(1,13),wrbm_Nm=np.ones((2,12))))
            d3.write_json(out/'modal_baseline_summary.json',dict(points={}))
            fibers=np.array([[1,0],[1,0]]);data=np.zeros((12,2,8));data[:,:,1:4]=[10.,20.,3.]
            modal=S(op2_results=S(stress=S(ctria3_stress={1:S(modes=list(range(1,13)),data=data,element_node=fibers)})))
            static_stress=S(data=np.ones((1,2,8))*1e6,element_node=fibers)
            displacement=S(data=np.ones((1,4,6)),node_gridtype=np.c_[np.arange(1,5),np.ones(4)])
            native=S(grid_point_forces={1:S(data=np.zeros((1,1,6)),node_element=np.zeros((1,2)))},
                displacements={i:displacement for i in range(1,6)},op2_results=S(stress=S(ctria3_stress={i:static_stress for i in range(1,6)})))
            for moment,expected in ((12.3,'PASS'),(13.,'FAIL')):
                with patch('Nastran.structure_native._op2',side_effect=[native,modal]),patch(
                    'Nastran.pynastran_adapter.read_bdf_no_xref'),patch('Nastran.ch5_rt_ase.modal_basis.recover_gp_wrbm',
                    return_value=(np.ones((2,1))*moment,{'left':{'origin_balance_relative_residual':[0.]}})):
                    result=d3.static_checks(c,case)
                self.assertEqual(result['status'],expected)
            maps=loadmat(out/'native_modal_stress.mat')['StressTensorMap_E0']
            np.testing.assert_allclose(maps[0,:,0],[0,np.sqrt(.75)*20,np.sqrt(3)*3],rtol=1e-6)

    def test_report_handles_matlab_nulls_without_overwriting_inputs(self):
        with self.workspace() as (d3,c,root):
            out=root/'results_analysis';out.mkdir()
            path=out/'D3_hardware_screening_sub4_M00.json'
            original=json.dumps(dict(candidates=[None,dict(candidate_id='D3_01',feasible_mach_count_zeta00=4,
                feasible_mach_count_zeta01=None,stable_count=7,J_S_D=None,J_C=None,models_pass=True),
                dict(candidate_id='D3_02',feasible_mach_count_zeta00=4,feasible_mach_count_zeta01=5,
                     stable_count=7,J_S_D=.9,J_C=.2,models_pass=True)]))
            path.write_text(original)
            def native_inputs(cid,geom,level):
                case=d3.case_directory(c,cid,geom)
                d3.write_json(case/'results_analysis/modal_baseline_summary.json',dict(basis_status='PASS',wrbm=dict(status='PASS')))
                d3.write_json(case/'results_analysis/native_static_checks.json',dict(status='PASS'))
                for mach in (.6,1.4,4.,8.,12.):
                    leaf=(f'gaf_sub{level}_Ma' if mach<=4 else 'piston_Ma')+str(mach).replace('.','p')
                    d3.write_json(case/leaf/'rfa_final_validation.json',dict(status='PASS'))
                    pk='RFA_native_PK_validation.json' if mach<=4 else 'piston_PK_validation.json'
                    d3.write_json(case/leaf/pk,dict(status='PASS'))
                    (case/leaf/'validated_hybrid_packet.mat').write_bytes(b'test packet')
            for cid in ('D3_01','D3_02'):native_inputs(cid,'M00',4)
            result=d3.report(c)
            self.assertEqual(path.read_text(),original)
            self.assertEqual(result['top2_stage_a'],['D3_02','D3_01'])
            self.assertIsNone(result['selected_candidate'])
            for geom in ('M00','PF_S_star'):
                for cid,jsd in (('D3_02',.75),('D3_01',.78)):
                    native_inputs(cid,geom,7)
                d3.write_json(out/f'D3_hardware_screening_sub7_{geom}.json',dict(candidates=[
                    dict(candidate_id='D3_02',feasible_mach_count_zeta00=3,feasible_mach_count_zeta01=3,
                         stable_count=10,models_pass=True,verification_level='FULL_NONLINEAR_REPLAY',J_S_D=.75,J_C=.40),
                    dict(candidate_id='D3_01',feasible_mach_count_zeta00=3,feasible_mach_count_zeta01=3,
                         stable_count=10,models_pass=True,verification_level='FULL_NONLINEAR_REPLAY',J_S_D=.78,J_C=.42)]))
            cond=d3.report(c)
            self.assertEqual(cond['status'],'M3_HARDWARE_LOCKED_CONDITIONAL_HIGH_MACH_MORPHING')
            self.assertFalse(cond['strict_all5_dual_geom_pass'])
            self.assertEqual(cond['selected_candidate'],'D3_02')
            for geom in ('M00','PF_S_star'):
                d3.write_json(out/f'D3_hardware_screening_sub7_{geom}.json',dict(candidates=[
                    dict(candidate_id='D3_02',feasible_mach_count_zeta00=5,models_pass=True,
                         verification_level='FULL_NONLINEAR_REPLAY',J_S_D=.8,J_C=.2)]))
            strict=d3.report(c)
            self.assertEqual(strict['status'],'M3_HARDWARE_LOCKED')
            self.assertTrue(strict['strict_all5_dual_geom_pass'])
            self.assertEqual(strict['selected_candidate'],'D3_02')


class MinimumStateTests(unittest.TestCase):
    def test_decoupled_selection_never_uses_final_blind_samples(self):
        from Nastran.ch5_rt_ase.ms_rfa import fit_decoupled
        hc=self.model();hc['polynomial'][:,:,-1]=0;hc['E'][:,-1]=0
        gust=dict(Ag=np.array([[-.5]]),Bg=np.ones((1,1)),Cg=np.ones((18,1))*.001,Dg=np.zeros((18,1)))
        full=dict(**hc,**gust);k,roles=frequency_plan(.01,4);q=evaluate(full,1j*k);zero=evaluate(full,[0])[0].real
        with patch('Nastran.ch5_rt_ase.ms_rfa._fit_rank',return_value=(hc,[0])),patch('Nastran.ch5_rt_ase.ms_rfa.fit_gust',return_value=gust):
            selected,first=fit_decoupled(k,q,roles,zero)
            q[roles=='final_blind']*=1e9
            other,second=fit_decoupled(k,q,roles,zero)
        self.assertEqual(first['holdout_score'],second['holdout_score'])
        self.assertEqual(first['final_blind_evaluations'],0)
        np.testing.assert_array_equal(selected['Cg'],other['Cg'])

    def test_training_cascade_real_stable_dc_and_independent_frequencies(self):
        from Nastran.ch5_rt_ase.ms_rfa import fit_gust_cascade,gust_evaluate
        k=np.linspace(.001,4.,121);zero=np.arange(1,19)[:,None]*.01
        original=fit_gust_cascade(k,np.sin(k[:,None,None])*np.ones((1,18,1)),zero,4,decay_scale=.7)
        values=gust_evaluate(original,1j*k)
        model=fit_gust_cascade(k,values,zero,4,decay_scale=.7)
        np.testing.assert_allclose(gust_evaluate(model,1j*np.array([.113,.777,2.31])),
                                   gust_evaluate(original,1j*np.array([.113,.777,2.31])),rtol=1e-7,atol=1e-8)
        np.testing.assert_allclose(gust_evaluate(model,[0])[0],zero,atol=1e-10)
        self.assertLess(np.linalg.eigvals(model['Ag']).real.max(),0)

    def test_generalized_pk_preserves_modes_next_to_null_rigid_coordinate(self):
        n=18;mass=np.diag([35000.]*6+[1.]*12);stiff=np.diag([0.]*6+list(np.arange(20.,32.)**2))
        model=self.model(n,1);model['D']*=0;model['polynomial']*=0
        model['polynomial'][1]=np.random.default_rng(9).normal(size=(18,22))*1e-30
        model['polynomial'][1,:,0]*=1e-10
        model['polynomial'][1,6:,6:18]-=np.eye(12)*.02
        for convention in ('MS-PK','MS-p'):
            root=solve_pk(-.001+20j,mass,np.zeros_like(mass),stiff,model,1,.1,convention)
            self.assertLess(root['residual'],1e-10)
            self.assertEqual(abs(root['vector']).argmax(),6)

    def test_training_only_pole_correction_leaves_dc_and_external_A2_unchanged(self):
        from Nastran.ch5_rt_ase.ms_rfa import preserve_training_poles
        model=self.model(18,1);model['polynomial']*=0;model['D']*=0
        model['polynomial'][1,:,:18]=-np.eye(18)*.02
        mass=np.eye(18);stiff=np.diag([0.]*6+list(np.arange(20.,32.)**2));k=np.linspace(.01,4.,20)
        samples=evaluate(model,1j*k);model['polynomial'][1,6:,6:18]*=.5
        fixed,audit=preserve_training_poles(model,k,samples,mass,stiff,1,.1)
        self.assertLess(audit['maximum_normalized_pole_error'],1e-7)
        self.assertGreater(audit['minimum_training_mac'],.9999)
        np.testing.assert_array_equal(fixed['polynomial'][0],np.zeros((18,22)))
        np.testing.assert_array_equal(fixed['polynomial'][2,:,18:],np.zeros((18,4)))

    def test_decoupled_rigid_elastic_coordinate_balance_preserves_dc_and_scales_back(self):
        from Nastran.ch5_rt_ase.ms_rfa import fit_decoupled
        rng=np.random.default_rng(17)
        k,roles=frequency_plan(.05,3.)
        # Construct exact 18x22 model with rigid block ~1e4 larger than elastic block
        base=self.model(18,2)
        base['polynomial'][:,:,-1]=0;base['E'][:,-1]=0
        base['polynomial'][:,:6,:6]*=1e4;base['D'][:6,:]*=1e2;base['E'][:,:6]*=1e2
        base['polynomial'][1,:18,1]=base['polynomial'][0,:18,5]*(-2./10.)-((base['D']/base['beta'])@base['E'][:,1])
        base['polynomial'][1,:18,2]=base['polynomial'][0,:18,4]*(2./10.)-((base['D']/base['beta'])@base['E'][:,2])
        gust=dict(Ag=np.array([[-1.]]),Bg=np.ones((1,1)),Cg=np.ones((18,1))*.05,Dg=np.ones((18,1))*.02)
        full=dict(**base,**gust)
        q=evaluate(full,1j*k);zero=evaluate(full,[0])[0].real
        mass=np.diag([3.5e4]*3+[1e6]*3+[1.]*12);stiff=np.diag([0.]*6+list(np.arange(30.,42.)**2))
        mech=dict(mass=mass,stiffness=stiff,pressure=10.,tau=.05,cref=10.)
        fitted,audit=fit_decoupled(k,q,roles,zero,ranks=(12,),gust_blocks=(2,),mechanical=mech)
        self.assertGreater(audit['coordinate_balance']['rigid_row_scale'],5.)
        self.assertGreater(audit['coordinate_balance']['rigid_col_scale'],audit['coordinate_balance']['rigid_row_scale'])
        self.assertEqual(audit['status'],'HOLDOUT_PASS_PENDING_FINAL_BLIND')
        self.assertGreaterEqual(audit['pole_preservation']['minimum_training_mac'],.999)

    def test_separated_complex_gust_dc_stability_and_realization(self):
        from Nastran.ch5_rt_ase.ms_rfa import gust_evaluate,fit_gust
        model=self.model()
        model['polynomial'][:,:,-1]=0;model['E'][:,-1]=0
        model.update(Ag=np.array([[-.4,-2.],[2.,-.4]]),Bg=np.array([[1.],[0.]]),
                     Cg=np.random.default_rng(2).normal(size=(18,2)),Dg=np.ones((18,1)))
        k=np.linspace(.01,5,28);zero=gust_evaluate(model,[0])[0]
        fitted=fit_gust(k,gust_evaluate(model,1j*k),zero,2)
        self.assertLess(np.linalg.eigvals(fitted['Ag']).real.max(),0)
        np.testing.assert_allclose(gust_evaluate(fitted,[0])[0],zero,rtol=1e-12,atol=1e-12)
        self.assertLess(np.linalg.norm(gust_evaluate(fitted,1j*k)-gust_evaluate(model,1j*k))/np.linalg.norm(gust_evaluate(model,1j*k)),1e-6)
        packet=realize_joint(np.eye(18),np.diag(np.arange(1,19.)**2),model,2.,.2)
        self.assertLess(recovery_error(packet,np.eye(18),np.diag(np.arange(1,19.)**2),model,2.,.2,k),1e-6)

    def test_gust_out_of_band_audit_rejects_noncausal_blowup(self):
        from Nastran.ch5_rt_ase.ms_rfa import gust_out_of_band_audit
        good=dict(Ag=np.array([[-1.,-2.],[2.,-1.]]),Bg=np.array([[1.],[0.]]),
                  Cg=np.ones((18,2))*.1,Dg=np.ones((18,1))*.05)
        self.assertTrue(gust_out_of_band_audit(good,5.)['bounded'])
        blowup=dict(Ag=np.array([[-50.,0.],[0.,-100.]]),Bg=np.array([[1.],[1.]]),
                    Cg=np.column_stack([np.full(18,-100.*1e4),np.full(18,100.*1e4)]),
                    Dg=np.full((18,1),1e4))
        audit=gust_out_of_band_audit(blowup,5.)
        self.assertFalse(audit['bounded'])
        self.assertGreater(audit['out_of_band_ratio'],2.)

    def test_gust_reference_translation_preserves_psd_and_static(self):
        k=np.r_[0.,np.linspace(.01,8.91,20)]
        q=np.exp(-1j*k[:,None]*np.linspace(1,7,18))
        moved=q*np.exp(1j*k*2*16.24/8.173838460042136)[:,None]
        np.testing.assert_allclose(abs(moved),abs(q),rtol=1e-14)
        np.testing.assert_allclose(moved[0],q[0],atol=1e-14)

    @staticmethod
    def model(n=18, rank=4):
        rng = np.random.default_rng(1998)
        poly = np.zeros((3, n, n+4))
        poly[0] = rng.normal(size=(n, n+4))*.01
        poly[1, :, :n] = -np.eye(n)*.02
        poly[1, :, n:] = rng.normal(size=(n, 4))*.001
        poly[2, :, :n] = np.eye(n)*.001
        return dict(polynomial=poly, D=rng.normal(size=(n, rank))*.01,
                    E=rng.normal(size=(rank, n+4))*.01, beta=np.geomspace(.1, 3, rank))

    def test_realization_all_four_inputs_and_damping_switch(self):
        n = 18
        model = self.model()
        mass, stiffness = np.eye(n), np.diag(np.arange(1, n+1)**2)
        for zeta in (0., .01):
            packet = realize_joint(mass, stiffness, model, 2., .2, zeta)
            self.assertEqual(packet['B_delta'].shape[1], 3)
            self.assertEqual(packet['B_g'].shape[1], 1)
            self.assertLess(recovery_error(packet, mass, stiffness, model, 2, .2, [0, .01, .2, 2]), 1e-6)
        bad = self.model()
        bad['polynomial'][2, 0, -1] = 1
        with self.assertRaises(ValueError):
            realize_joint(mass, stiffness, bad, 2, .2)

    def test_pk_conventions_and_state_pole(self):
        n = 2
        model = self.model(n, 1)
        model['D'] *= 0
        model['polynomial'] *= 0
        mass, stiffness = np.eye(n), np.diag([4., 9.])
        damping = np.diag([.04, .06])
        for convention in ('MS-PK', 'MS-p'):
            root = solve_pk(-.02+2j, mass, damping, stiffness, model, 1, .2, convention)
            self.assertLess(root['residual'], 1e-10)
            self.assertAlmostEqual(root['pole'].real, -.02, places=8)

    def test_complex_ms_p_matches_realized_state_eigenvalue(self):
        model = self.model(2, 1)
        packet = realize_joint(np.eye(2), np.diag([4., 9.]), model, 1, .2, .01)
        poles = np.linalg.eigvals(packet['A'])
        seed = poles[np.argmin(abs(poles-2j))]
        root = solve_pk(seed, np.eye(2), packet['damping'], np.diag([4., 9.]), model, 1, .2, 'MS-p')
        self.assertLess(abs(root['pole']-seed), 1e-6)
        self.assertLess(root['residual'], 1e-8)

    def test_rank_above_output_dimension_is_supported(self):
        k = np.geomspace(.01, 4, 18)
        model = self.model()
        q = evaluate(model, 1j*k)
        fitted, history = _fit_rank(k, q, model['polynomial'][0], 24, iterations=4)
        self.assertEqual(fitted['D'].shape, (18, 24))
        self.assertEqual(fitted['E'].shape, (24, 22))
        self.assertTrue(np.isfinite(history).all())

    def test_holdout_selection_and_blind_once(self):
        k, roles = frequency_plan(.01, 4)
        model = self.model()
        model['D'] *= 0
        q = evaluate(model, 1j*k)
        with patch('Nastran.ch5_rt_ase.ms_rfa._fit_rank', return_value=(model, [0])) as fitted:
            selected, audit = fit_joint(k, q, roles, model['polynomial'][0])
        self.assertEqual(fitted.call_count, 4)
        self.assertEqual(audit['order'], 12)
        self.assertEqual(audit['blind_evaluations'], 1)
        self.assertTrue(audit['passed'])
        np.testing.assert_array_equal(selected['polynomial'], model['polynomial'])

    def test_failed_holdout_does_not_consume_blind(self):
        k,roles=frequency_plan(.01,4)
        model=self.model()
        q=evaluate(model,1j*k)
        q[roles=='holdout']*=2
        with patch('Nastran.ch5_rt_ase.ms_rfa._fit_rank',return_value=(model,[0])):
            _,audit=fit_joint(k,q,roles,model['polynomial'][0])
        self.assertFalse(audit['passed'])
        self.assertEqual(audit['blind_evaluations'],0)
        self.assertEqual(audit['final_blind'],{})

    def test_actual_fit_on_independent_three_pole_joint_data(self):
        rng = np.random.default_rng(32)
        model = dict(polynomial=np.zeros((3, 18, 22)), D=rng.normal(size=(18, 3)),
                     E=rng.normal(size=(3, 22)), beta=np.array([.1, .5, 2.]))
        model['polynomial'][0] = rng.normal(size=(18, 22))
        model['polynomial'][1, :, :18] = -.1*np.eye(18)
        k, roles = frequency_plan(.01, 4)
        q = evaluate(model, 1j*k)
        fitted, _ = _fit_rank(k[roles == 'train'], q[roles == 'train'], model['polynomial'][0], 12)
        from Nastran.ch5_rt_ase.ms_rfa import block_errors
        for role in ('holdout', 'final_blind'):
            mask = roles == role
            errors = block_errors(q[mask], evaluate(fitted, 1j*k[mask]), 18)
            for block in errors.values():
                self.assertLessEqual(block['rms_relative'], .01)
                self.assertLessEqual(block['point_max_relative'], .05)


if __name__ == '__main__':
    unittest.main()
