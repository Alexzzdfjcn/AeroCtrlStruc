"""M4 offline tests: source identity, isolated holdout and exact grid optimization."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
from contextlib import contextmanager

import numpy as np

from Nastran.ch5_rt_ase import d4_morph_doe as doe,d4_surrogate_coopt as co
from Nastran.ch5_rt_ase.config import load_config
from Nastran.ch5_rt_ase.pilot_runner import configure_scratch


class M4Tests(unittest.TestCase):
    @contextmanager
    def workspace(self):
        config=load_config();scratch=configure_scratch(config)
        with tempfile.TemporaryDirectory(dir=scratch) as temp:
            root=Path(temp);out=root/'output/MA37B_RT_Ch5_ASE/m4_morph_coopt';out.mkdir(parents=True)
            lock=root/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening/results_analysis';lock.mkdir(parents=True)
            (lock/'selected_d3_hardware.json').write_text(json.dumps(dict(selected_candidate='D3_04',x_s_D_star=[1.0543,.5186,1.0091,1.5],x_w_D_star_m=8.457)))
            with patch.object(doe,'ROOT',root),patch.object(doe,'root_path',return_value=out),patch.object(co,'root_path',return_value=out),patch.object(doe,'output_path',side_effect=lambda p:Path(p).resolve()),patch.object(doe.d3,'output_path',side_effect=lambda p:Path(p).resolve()):
                yield config,out

    def test_split_integrity_locked_mass_and_containment(self):
        rows=doe.plan(load_config());self.assertEqual(len(rows),24)
        self.assertEqual({r['morph_id'] for r in rows if r['split']=='train'},set(doe.TRAIN))
        self.assertEqual({r['morph_id'] for r in rows if r['split']=='holdout'},set(doe.HOLDOUT))
        self.assertEqual(doe.locked_hardware()['selected_candidate'],'D3_04')
        doe.mass_gate(31554.47461)
        for mass in (31665.308,np.nan):
            with self.assertRaises(ValueError):doe.mass_gate(mass)
        with self.assertRaises(ValueError):doe.contained(doe.root_path().parent/'m3_hardware_screening/x')
        with self.assertRaises(ValueError):doe.case_path('../escape')

    def test_single_mach_shape_and_noncolliding_shard_batches(self):
        row=dict(machs=[8.])
        self.assertEqual(doe.shape_machs(row),[8.]);self.assertEqual(doe.shape_machs(row,[.6]),[])
        a=doe.batch_name(dict(relative_case='m4_morph_coopt/M07/gaf_sub7_Ma1p4_shards'))
        b=doe.batch_name(dict(relative_case='m4_morph_coopt/M09/gaf_sub7_Ma1p4_shards'))
        c=doe.batch_name(dict(relative_case='m4_morph_coopt/M07/gaf_sub4_Ma1p4_shards'))
        self.assertEqual(len({a,b,c}),3)
        with patch('Nastran.ch5_rt_ase.remote_runner.RemoteClient') as client:
            with self.assertRaises(ValueError):doe.remote_tasks(load_config(),[],run=False)
            client.assert_not_called()

    def test_remote_submission_uses_one_pool_for_ordinary_and_posix_shard_batches(self):
        with self.workspace() as (config,out):
            tasks=[]
            for shape in ('M07','M09'):
                for mach in ('0p6','1p4','4p0'):
                    tasks.append(dict(relative_case=f'm4_morph_coopt/{shape}/gaf_sub4_Ma{mach}',deck='main_sol145.bdf',required=[]))
                for i in range(1,29):
                    tasks.append(dict(relative_case=f'm4_morph_coopt/{shape}/gaf_sub7_Ma1p4_shards/k{i:02d}',deck='main_sol145.bdf',required=[]))
            for task in tasks:
                directory=out.parent.joinpath(*doe.PurePosixPath(task['relative_case']).parts);directory.mkdir(parents=True)
                (directory/task['deck']).write_text('$ mock only\n')
            with patch('Nastran.ch5_rt_ase.remote_runner.RemoteClient') as constructor,patch('Nastran.ch5_rt_ase.pilot_runner.require_inactive'):
                client=constructor.return_value;client.remote_path.side_effect=lambda rel:'/ch5/'+rel
                client.command.return_value='123'
                results=doe.remote_tasks(config,tasks,run=True,smp=4,max_workers=8)
                constructor.assert_called_once();client.close.assert_called_once();self.assertEqual(client.command.call_count,3)
            self.assertEqual(len(results),3)
            names={doe.PurePosixPath(r['manifest']).name for r in results}
            self.assertEqual(names,{'m4_gaf_M07_n6.json','m4_M07_gaf_sub7_Ma1p4_shards.json','m4_M09_gaf_sub7_Ma1p4_shards.json'})
            self.assertTrue(all('\\' not in r['manifest'] for r in results))
            manifests={p.name:doe.read_json(p) for p in (out/'results_analysis').glob('*_manifest.json')}
            self.assertEqual(len(manifests['m4_gaf_M07_n6_manifest.json']['tasks']),6)
            self.assertEqual(manifests['m4_gaf_M07_n6_manifest.json']['settings']['workers'],6)
            self.assertEqual(sorted(len(v['tasks']) for v in manifests.values()),[6,28,28])

    def test_reuse_m00_copies_verified_native_folders_and_preserves_d4_rigid_reference(self):
        with self.workspace() as (config,out):
            row=doe.plan(config)[0];src=out.parent/'m3_hardware_screening/D3_04'
            truth=dict(x_s=[1.0543,.5186,1.0091,1.5],x_w_m=8.457,bare_mass_kg=31554.,total_mass_kg=35554.)
            src.mkdir();(src/'hardware_mass_properties.json').write_text(json.dumps(truth));(src/'structure.bdf').write_text('$ native structure')
            for name in ('sol103','sol101','aero_sub3','aero_sub4','results_analysis'):(src/name).mkdir()
            (src/'sol103/main_sol103.bdf').write_text('$ modal');(src/'sol101/main_sol101.bdf').write_text('$ static')
            (src/'aero_sub4/aero.bdf').write_text('$ aero')
            (src/'results_analysis/hardware_rigid_reference.json').write_text('[]')
            for name,gate in (('gaf_sub4_Ma0p6','rfa_final_validation.json'),('pk_sweep_sub4_Ma0p6','native_PK_validation.json'),('piston_Ma8p0','piston_PK_validation.json')):
                folder=src/name;folder.mkdir();(folder/gate).write_text('{"status":"PASS"}');(folder/'native.op4').write_text('verified')
            rejected=src/'gaf_sub4_Ma1p4';rejected.mkdir();(rejected/'rfa_final_validation.json').write_text('{"status":"FAIL"}')
            first=doe.prepare(config,row,reuse_m00=True)
            self.assertEqual(set(first['reused_native_folders']),{'gaf_sub4_Ma0p6','pk_sweep_sub4_Ma0p6','piston_Ma8p0'})
            case=out/'M00_ref';reference=case/'results_analysis/hardware_rigid_reference.json'
            self.assertFalse(reference.exists());reference.write_text('[{"K_A_mach":1.1,"CL_alpha":3.}]')
            second=doe.prepare(config,row,reuse_m00=True)
            self.assertEqual(first['reused_native_folders'],second['reused_native_folders'])
            self.assertIn('CL_alpha',reference.read_text());self.assertFalse((case/'gaf_sub4_Ma1p4').exists())
            self.assertEqual((src/'results_analysis/hardware_rigid_reference.json').read_text(),'[]')

    def test_prepare_scales_exact_source_sample_without_remote(self):
        from types import SimpleNamespace as S
        with self.workspace() as (config,out):
            row=doe.plan(config)[0];case=out/row['shape_name'];case.mkdir()
            source=out/'upstream';src=source/'shapes'/row['shape_name'];(src/'aero_sub3').mkdir(parents=True)
            (src/'aero_sub3/aero.bdf').write_text('$ source geometry')
            (src/'shape_stage0_meta.json').write_text(json.dumps(dict(sample_meta={row['source_sample']:dict(mass_properties=dict(total_mass_kg=100.))})))
            forces=S(loads={1:[S(type='FORCE',mag=10.)]});module=S(resolve_morph_pool_paths=lambda mid:('M00_ref','raw.msh','raw.bdf'))
            truth=dict(total_mass_kg=90.,uses_nsm=True)
            with patch.object(doe,'chapter4_module',return_value=module),patch.object(doe,'mount_structure',return_value=truth) as mount,patch.object(
                doe,'ch4_doe_root',return_value=source),patch('Nastran.pynastran_adapter.read_bdf_no_xref',return_value=forces),patch(
                'Nastran.pynastran_adapter.render_bulk_data_lines',return_value=['$ loads']),patch.object(doe.d3,'structural_decks') as decks,patch.object(doe,'aligned_mesh'),patch.object(doe,'write_json'):
                doe.prepare(config,row)
            self.assertEqual(forces.loads[1][0].mag,9.)
            self.assertEqual(mount.call_args.args[2],'raw.bdf');self.assertTrue(decks.call_args.args[1])

    def test_prepare_d5_never_launches_sculptor_without_run(self):
        with self.workspace() as (config,out):
            row=dict(shape_name='PF_D_star',x_m=[0.,0.,0.],machs=list(doe.MACHS),split='d5')
            structure=MagicMock();structure.generate_continuous_morph_geometry_and_structure.side_effect=ValueError('existing native geometry required')
            cc=MagicMock();cc.BASE_KNEE_BDF='raw.bdf'
            def module(c,name):return cc if name=='ch4_config' else structure
            with patch.object(doe,'chapter4_module',side_effect=module),patch('Nastran.pynastran_adapter.read_bdf_no_xref'),patch(
                'Nastran.reference_material_mass.reference_element_masses',return_value={1:2.}),patch('subprocess.run') as process:
                with self.assertRaisesRegex(ValueError,'existing native'):doe.prepare_d5(config,row,run=False)
                self.assertFalse(structure.generate_continuous_morph_geometry_and_structure.call_args.kwargs['allow_run'])
                process.assert_not_called()

    def test_own_fit_respects_single_hypersonic_mach(self):
        with self.workspace() as (config,out):
            row=dict(shape_name='PM_D_star_Ma8p0',machs=[8.]);case=out/row['shape_name'];(case/'results_analysis').mkdir(parents=True)
            result=doe.fit(config,row,7,doe.shape_machs(row))
            self.assertEqual([r['mach'] for r in result['conditions']],[8.])
            self.assertEqual(result['conditions'][0]['status'],'MISSING_GAF')

    def test_local_pretrim_creates_analysis_directory_and_uses_d_scratch(self):
        from types import SimpleNamespace as S
        with self.workspace() as (config,out):
            case=out/'M00_ref';case.mkdir()
            def matlab(command,**kwargs):
                self.assertIn('RequireModal=false',command[-1]);self.assertTrue(str(kwargs['cwd']).startswith('D:'))
                doe.write_json(case/'results_analysis/hardware_rigid_reference.json',[dict(mach=.6)])
                return S(returncode=0)
            with patch.object(doe.subprocess,'run',side_effect=matlab):refs=doe.rigid_reference(config,case,False)
            self.assertEqual(refs,[dict(mach=.6)])

    def test_prepare_d5_existing_geometry_builds_own_five_subcase_loads(self):
        from types import SimpleNamespace as S
        with self.workspace() as (config,out):
            row=dict(shape_name='PM_D_star_Ma8p0',x_m=[5.,2.,100.],machs=[8.],split='d5')
            module=MagicMock();module.generate_continuous_morph_geometry_and_structure.return_value=dict(surface_msh='own.msh',structure_bdf='own_raw.bdf')
            aero=MagicMock();cc=S(BASE_KNEE_BDF='base.bdf')
            def source(c,name):return {'ch4_structure':module,'ch4_aero_static':aero,'ch4_config':cc}[name]
            def build(msh,bdf,folder,**kw):
                folder.mkdir();np.savez_compressed(folder/'aero_geometry_cache.npz',centers=np.zeros((1,3)))
            aero.build_aero_model_for_case.side_effect=build
            aero.build_maneuver_nodal_forces.return_value={10:np.array([0.,0.,100.])}
            refs=[dict(mach=m,trim_alpha_deg=2.,trim_deg=[-2.,0.,0.],sref_m2=80.,cref_m=8.,bref_m=14.,CL_alpha=3.,CL_de=1.) for m in doe.MACHS]
            truth=dict(total_mass_kg=35500.,uses_nsm=True,cg_total_basic_m=[16.,0.,.3])
            with patch.object(doe,'chapter4_module',side_effect=source),patch('Nastran.pynastran_adapter.read_bdf_no_xref'),patch(
                'Nastran.reference_material_mass.reference_element_masses',return_value={1:2.}),patch.object(doe,'mount_structure',return_value=truth),patch.object(
                doe,'rigid_reference',return_value=refs) as rigid,patch.object(doe,'aligned_mesh'),patch('subprocess.run') as process:
                doe.prepare_d5(config,row,run=False)
                process.assert_not_called()
            self.assertFalse(rigid.call_args.args[2]);self.assertEqual(aero.build_maneuver_nodal_forces.call_count,5)
            self.assertFalse(module.generate_continuous_morph_geometry_and_structure.call_args.kwargs['allow_run'])
            text=(out/row['shape_name']/'sol101/main_sol101.bdf').read_text()
            self.assertIn('NSM = 19103',text);self.assertEqual(text.count('SUBCASE '),5)

    def test_blind_isolation_and_once_only_persistence(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir();rows=[]
            shapes=doe.plan(config)
            for s in shapes:
                values={m:float(i+sum(doe.np.asarray(s['x_m'])/[40,15,2500])) for i,m in enumerate(co.METRICS)}
                rows.append(dict(shape_name=s['shape_name'],controller='C4',zeta_s=0.,mach=.6,**values))
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=rows))
            with patch.object(co,'select_rbf',wraps=co.select_rbf) as selection:
                first=co.fit_surrogate(config)
                self.assertEqual(selection.call_args.args[0].shape,(20,3))
                self.assertEqual(selection.call_args.args[1].shape,(20,len(co.METRICS)))
            archive=(analysis/'D4_surrogate_models.npz').read_bytes()
            for r in rows:
                if r['shape_name'] in ('M03','M31','M36','M60'):r['J_C']=1e9
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=rows))
            with patch.object(co,'select_rbf',side_effect=AssertionError('blind reused')):
                again=co.fit_surrogate(config)
            self.assertEqual(again['final_blind_evaluations'],1)
            self.assertEqual(archive,(analysis/'D4_surrogate_models.npz').read_bytes())
            self.assertEqual(first['models']['C4_z00_Ma0p6']['kernel'],again['models']['C4_z00_Ma0p6']['kernel'])
            rows[0]['J_C']+=.01;doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=rows))
            with self.assertRaisesRegex(ValueError,'Training data changed'):co.fit_surrogate(config)

    def test_exact_grid_volume_and_pareto(self):
        dense,dense_weights=co.grid_points();self.assertEqual(dense.shape,(68921,3));self.assertAlmostEqual(dense_weights.sum(),1.)
        grid,weights=co.grid_points(3);self.assertAlmostEqual(weights.sum(),1.)
        predictions={}
        for m in doe.MACHS:
            values=np.ones((len(grid),len(co.METRICS)));values[:,-1]=np.where(grid[:,0]>=0,1.,-1.)
            predictions[co.model_key('C4',0.,m)]=dict(controller='C4',zeta_s=0.,mach=m,values=values)
        domain=co.usable_domains(predictions,weights)['C4_z00']
        self.assertAlmostEqual(domain['common'],.75)
        self.assertEqual(domain['common_grid_count'],18)
        rng=np.random.default_rng(8);obj=rng.normal(size=(180,3))
        oracle=[i for i in range(len(obj)) if not np.any(np.all(obj<=obj[i],axis=1)&np.any(obj<obj[i],axis=1))]
        self.assertEqual(set(co.pareto_indices(obj)),set(oracle))

    def test_pending_blind_resumes_without_retuning_or_premature_coopt(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir();rows=[]
            for s in doe.plan(config):
                rows.append(dict(shape_name=s['shape_name'],controller='C4',zeta_s=0.,mach=.6,
                    **{m:float(i+sum(np.asarray(s['x_m'])/[40,15,2500])) for i,m in enumerate(co.METRICS)}))
            training=[r for r in rows if r['shape_name'] not in ('M03','M31','M36','M60')]
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=training))
            first=co.fit_surrogate(config);self.assertEqual(first['final_blind_evaluations'],0)
            with self.assertRaisesRegex(ValueError,'blind evaluation'):co.coopt(config)
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=rows))
            with patch.object(co,'select_rbf',side_effect=AssertionError('No retuning after holdout arrives')):
                second=co.fit_surrogate(config)
            self.assertEqual(second['final_blind_evaluations'],1)

    def test_full_grid_coopt_generates_directly_consumable_d5_plan(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir();models={};archive={}
            rng=np.random.default_rng(32);x=rng.uniform(-1,1,(20,3))
            for m in doe.MACHS:
                key=co.model_key('C4',0.,m);y=np.ones((20,len(co.METRICS)))
                y[:,0]=2+x[:,0]*.1;y[:,1]=2-x[:,0]*.1;y[:,2]=2-x[:,0]*.1
                models[key]=dict(kernel='linear',degree=0,smoothing=0.,controller='C4',zeta_s=0.,mach=m)
                archive[key+'_x']=x;archive[key+'_y']=y
            doe.write_json(analysis/'D4_surrogate_validation.json',dict(status='BLIND_EVALUATED',models=models))
            np.savez_compressed(analysis/'D4_surrogate_models.npz',**archive)
            result=co.coopt(config);self.assertEqual(result['grid_count'],68921)
            d5=doe.plan(config,'d5');self.assertEqual(len(d5),8)
            self.assertEqual(d5[4]['shape_name'],'PM_D_star_Ma8p0');self.assertEqual(d5[4]['machs'],[8.])

    def test_native_invalidation_stays_within_own_m4_case(self):
        with self.workspace() as (config,out):
            own=out/'M07/sol103';own.mkdir(parents=True)
            analysis=own.parent/'results_analysis';analysis.mkdir();(analysis/'modal_basis.mat').write_bytes(b'old')
            gaf=own.parent/'gaf_sub4_Ma0p6';gaf.mkdir();(gaf/'physical_gaf.npz').write_bytes(b'old')
            other=out/'M09/results_analysis';other.mkdir(parents=True);(other/'modal_basis.mat').write_bytes(b'keep')
            doe.invalidate_derived(own)
            self.assertFalse((analysis/'modal_basis.mat').exists());self.assertFalse((gaf/'physical_gaf.npz').exists())
            self.assertEqual((other/'modal_basis.mat').read_bytes(),b'keep')

    def test_fixed_and_additive_per_mach_selection_and_empty_intersection(self):
        grid=np.array([[-40,0,0],[0,0,0],[40,0,0]],float);predictions={}
        for k,m in enumerate(doe.MACHS):
            values=np.ones((3,len(co.METRICS)));values[:,0]=[1,2,3];values[:,1]=[3,2,1];values[:,2]=[3,2,1]
            values[:,-1]=-1;values[k%3,-1]=1
            predictions[co.model_key('C4',0.,m)]=dict(values=values)
        result=co.optimize(grid,predictions,np.ones(5)/5)
        self.assertFalse(result['strict_all5_feasible']);self.assertEqual(result['fixed_feasible_mach_count'],2)
        self.assertEqual(len(result['shapes']),8)
        for k,s in enumerate(result['PM_D_star']):self.assertEqual(s['x_m'],grid[k%3].tolist())

    def test_empty_common_domain_keeps_tradeoff_pareto_pool(self):
        grid=np.array([[-40,0,0],[0,0,0],[40,0,0]],float);predictions={}
        for m in doe.MACHS:
            values=np.ones((3,len(co.METRICS)));values[:,0]=[1,2,3];values[:,1]=[1,2,3];values[:,2]=[1,2,3]
            values[:,-1]=[-.2,-.24,-.28]
            predictions[co.model_key('C4',0.,m)]=dict(values=values)
        result=co.optimize(grid,predictions,np.ones(5)/5)
        self.assertFalse(result['strict_all5_feasible']);self.assertEqual(result['fixed_feasible_mach_count'],0)
        self.assertEqual(len(result['fixed_pareto_indices']),3)

    def test_per_metric_fit_preserves_unstable_controller_domains_and_blind_seal(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir();rows=[]
            for shape in doe.plan(config):
                for c in ('C1','C2','C3','C4'):
                    for mach in doe.MACHS:
                        values={name:float(i+sum(np.asarray(shape['x_m'])/[40,15,2500])) for i,name in enumerate(co.METRICS)}
                        values['margin_min_p1']=-1. if c in ('C2','C3') else 1.
                        if c in ('C2','C3') and shape['morph_id'] in (0,3):
                            for name in ('J_S_D_component','J_C','GLA_percent'):values[name]=None
                        rows.append(dict(shape_name=shape['shape_name'],controller=c,zeta_s=0.,mach=mach,**values))
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=rows))
            result=co.fit_surrogate(config);self.assertEqual(result['status'],'BLIND_EVALUATED');self.assertEqual(len(result['models']),20)
            grid,weights=co.grid_points(3);predictions={}
            with np.load(analysis/'D4_surrogate_models.npz') as archive:
                for key,settings in result['models'].items():
                    prediction=co.predict_metrics(archive[key+'_x'],archive[key+'_y'],settings,co.normalize(grid))
                    predictions[key]=dict(controller=settings['controller'],zeta_s=settings['zeta_s'],values=prediction)
                    if settings['controller'] in ('C2','C3'):
                        self.assertNotIn('J_C',settings['fitted_metrics']);self.assertTrue(np.isnan(prediction[:,2]).all())
                        self.assertTrue(np.isnan(archive[key+'_y'][:,2]).all())
            domain=co.usable_domains(predictions,weights)
            self.assertEqual(set(domain),{'C1_z00','C2_z00','C3_z00','C4_z00'})
            np.testing.assert_allclose(domain['C4_z00']['recovery_C3_to_C4'],1.)
            with patch.object(co,'select_rbf',side_effect=AssertionError('Sealed blind model must not refit')):
                self.assertEqual(co.fit_surrogate(config)['final_blind_evaluations'],1)

    def test_additive_knee_matches_exhaustive_five_way_oracle(self):
        import itertools
        rng=np.random.default_rng(77);obj=rng.normal(size=(7,5,3));fronts=[co.pareto_indices(obj[:,k]) for k in range(5)]
        weights=np.ones(5)/5;chosen,info=co.additive_knee(obj,fronts,weights)
        combinations=np.array(list(itertools.product(*fronts)))
        values=np.array([sum(weights[k]*obj[row[k],k] for k in range(5)) for row in combinations])
        score=np.linalg.norm((values-info['ideal'])/np.maximum(info['upper_box']-info['ideal'],1e-12),axis=1)
        self.assertAlmostEqual(info['normalized_utopia_distance'],score.min(),places=12)
        self.assertTrue(info['exact']);self.assertEqual(chosen.shape,(5,))

    def test_partial_report_accepts_nulls_and_preserves_upstream(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir()
            doe.write_json(analysis/'D4_doe_evaluation_sub4.json',dict(records=[None,dict(shape_name='M00_ref',J_C=None)]))
            with patch.object(co,'ROOT',out.parent.parent.parent):result=co.report(config)
            self.assertEqual(result['status'],'PRE_D5');self.assertEqual(result['doe_evaluation_count'],1)
            self.assertTrue((analysis/'m4_d4_d6_report.md').is_file())
            self.assertNotIn('D5_backsub_evaluation_sub7.json',(analysis/'文件说明.txt').read_text(encoding='utf-8'))

    def test_d6_native_cache_overlay_and_sealed_blind_inputs(self):
        from Nastran.ch5_rt_ase import d6_report as d6
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir()
            doe.write_json(analysis/'d5_backsub_plan.json',dict(shapes=[dict(shape_name='PF_D_star',machs=[8.])]))
            official=dict(shape_name='PF_D_star',mach=8.,controller='C4',zeta_s=0.,feasible=True)
            doe.write_json(analysis/'D5_backsub_evaluation_sub7.json',dict(records=[None,official,dict(official,controller='C9'),dict(official,mach=None)]))
            cache=out/'PF_D_star/ase_sub7_Ma8p0';cache.mkdir(parents=True)
            actual=dict(official,feasible=False,J_C=None,J_S_D_component=None,sigma_max=-.1,failed_gates=['r1_quality'])
            doe.write_json(cache/'C4_zeta00_imu_fwd.json',actual)
            sealed=analysis/'D4_surrogate_validation.json';sealed.write_text('{"status":"BLIND_EVALUATED","models":{}}')
            before=sealed.read_bytes();rows=d6.native_rows(out)
            self.assertEqual(len(rows),1);self.assertFalse(rows[0]['feasible'])
            result=co.report(config)
            self.assertEqual(result['status'],'D5_PARTIAL');self.assertEqual(result['d5_expected_evaluation_count'],5)
            self.assertEqual(result['failed_gate_counts'],{'r1_quality':1});self.assertEqual(sealed.read_bytes(),before)
            self.assertIn('r1_quality',(analysis/'D5_native_metrics.csv').read_text(encoding='utf-8-sig'))

    def test_d6_native_pair_keeps_real_objective_tradeoff(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir();shapes=[];rows=[]
            for k,mach in enumerate(doe.MACHS):
                name='PM_D_star_Ma'+doe.mach_tag(mach)
                shapes.append(dict(shape_name=name,x_m=[1.,0.,0.],machs=[mach]))
                for label,case,ka,jc,jsd in [('PF','PF_D_star',1.,.4,.6),('PM',name,1.1,.42,.48)]:
                    rows.append(dict(shape_name=case,mach=mach,controller='C4',zeta_s=0.,feasible=False,failed_gates=['r1_quality'],
                        K_A_mach=ka,J_C=jc,J_S_D_component=jsd,gust=dict(stress_ratio=.5,stress_ratio_max=2.)))
            shapes.append(dict(shape_name='PF_D_star',x_m=[1.,0.,0.],machs=list(doe.MACHS)))
            doe.write_json(analysis/'d5_backsub_plan.json',dict(shapes=shapes))
            doe.write_json(analysis/'D5_backsub_evaluation_sub7.json',dict(records=rows))
            baseline=out.parent/'m3_hardware_screening/D3_04/results_analysis';baseline.mkdir(parents=True)
            (baseline/'D3_candidate_sub7.json').write_text(json.dumps(dict(budget=64,records=[dict(label='C4',zeta_s=0.,mach=m,J_C=.4,J_S_D_component=.8,feasible=True) for m in doe.MACHS])),encoding='utf-8')
            result=co.report(config);difference=result['same_hardware_PM_vs_PF']
            self.assertEqual(result['baseline_aggregate'][0]['feasible_mach_count'],5)
            self.assertAlmostEqual(result['baseline_aggregate'][0]['J_S_D_component'],.8)
            self.assertAlmostEqual(difference['K_A_relative_change_percent'],10.)
            self.assertAlmostEqual(difference['J_C_relative_change_percent'],5.)
            self.assertAlmostEqual(difference['J_S_D_relative_change_percent'],-20.)
            self.assertEqual(result['stress_diagnostics'],dict(stress_ratio_p995=.5,stress_ratio_max=2.))
            self.assertTrue(all(not r['strict_all5_feasible'] for r in result['strategies']))

    def test_d6_zero_morph_mapping_difference_is_explicit(self):
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir()
            doe.write_json(analysis/'d5_backsub_plan.json',dict(shapes=[dict(shape_name='PM_D_star_Ma12p0',x_m=[0.,0.,0.],machs=[12.])]))
            baseline=out.parent/'m3_hardware_screening/D3_04';baseline.mkdir(parents=True)
            truth=dict(total_mass_kg=10.,cg_total_basic_m=[0.,0.,0.],I_total_frd_kg_m2=np.eye(3).tolist(),uses_nsm=False)
            (baseline/'hardware_mass_properties.json').write_text(json.dumps(truth),encoding='utf-8')
            own=out/'PM_D_star_Ma12p0';own.mkdir()
            doe.write_json(own/'hardware_mass_properties.json',dict(truth,I_total_frd_kg_m2=(np.eye(3)*1.001).tolist(),uses_nsm=True))
            result=co.report(config);check=result['zero_morph_reference_checks'][0]
            self.assertAlmostEqual(check['inertia_Frobenius_relative_difference'],.001)
            self.assertEqual(check['mass_difference_kg'],0.)
            self.assertFalse(check['reference_uses_nsm']);self.assertTrue(check['mapped_uses_nsm'])

    def test_d6_m2_global_objective_is_not_a_mach_component(self):
        from Nastran.ch5_rt_ase import d6_report as d6
        objective=dict(omega_m=.4,omega_g=.6,gamma_M=.5,gamma_w=.5,w_ref_m=[.1]*5,M_ref_Nm=[10.]*5)
        row=dict(J_S_D=999.,maneuver=dict(tip_rms_m=.2),gust=dict(wrbm_rms_Nm=[10.,20.],tip_rms_m=[.1,.2]))
        self.assertAlmostEqual(d6.jsd_component(row,objective,0),2.)
        self.assertIsNone(d6.jsd_component(dict(J_S_D=999.),objective,0))

    def test_d6_mode_table_preserves_near_degenerate_identity_failure(self):
        from Nastran.ch5_rt_ase import d6_report as d6
        rows=[dict(shape_name='PF_D_star',mach=4.,controller='C4',zeta_s=0.,
            modal_open=dict(pole=dict(real=[-.1,-.2],imag=[243.,244.]),zeta=[.001,.002],mac=[.51,.5]),
            modal_closed=dict(pole=dict(real=[-.15,-.25],imag=[243.1,244.1]),zeta=[.0015,.0025],mac=[.5,.51]),
            damping_threshold=[0.,.001])]
        table=d6.mode_diagnostics(rows)
        self.assertEqual(len(table),2);self.assertEqual(table[0]['closed_tracking_MAC'],.5)
        self.assertEqual(table[1]['damping_threshold'],.001);self.assertEqual(table[0]['open_growth_per_s'],-.1)

    def test_d6_complete_requires_static_and_native_model_pass(self):
        from Nastran.ch5_rt_ase import d6_report as d6
        with self.workspace() as (config,out):
            analysis=out/'results_analysis';analysis.mkdir()
            doe.write_json(analysis/'d5_backsub_plan.json',dict(shapes=[dict(shape_name='PF_D_star',machs=[8.])]))
            own=out/'PF_D_star/results_analysis';own.mkdir(parents=True)
            doe.write_json(own/'modal_baseline_summary.json',dict(basis_status='PASS',wrbm=dict(status='PASS')))
            doe.write_json(own/'native_static_checks.json',dict(status='FAIL'))
            model=out/'PF_D_star/piston_Ma8p0';model.mkdir()
            doe.write_json(model/'rfa_final_validation.json',dict(status='PASS'))
            doe.write_json(model/'piston_PK_validation.json',dict(status='PASS'))
            (model/'validated_hybrid_packet.mat').write_bytes(b'fixture')
            records=[dict(shape_name='PF_D_star',mach=8.,controller=c,zeta_s=z,feasible=False,failed_gates=['r1_quality'])
                for c,z in [('C1',0.),('C2',0.),('C3',0.),('C4',0.),('C4',.01)]]
            doe.write_json(analysis/'D5_backsub_evaluation_sub7.json',dict(records=records))
            first=co.report(config)
            self.assertEqual(first['status'],'D5_PARTIAL');self.assertEqual(first['d5_model_pass_count'],0)
            doe.write_json(own/'native_static_checks.json',dict(status='PASS'))
            final=co.report(config)
            self.assertEqual(final['status'],'D5_NATIVE_COMPLETE');self.assertEqual(final['d5_feasible_count'],0)
            self.assertTrue(all(not r['strict_all5_feasible'] for r in final['strategies']))

    def test_ms_rfa_degenerate_pair_offdiagonal_and_gust_margin_selection(self):
        from Nastran.ch5_rt_ase import ms_rfa
        # 1) Near-degenerate (<1% gap) elastic pair off-diagonal correction preserves >0.999 training MAC
        mass=np.eye(18);stiff=np.zeros((18,18))
        omegas=np.array([37.,71.,82.,96.,142.,155.,171.,177.,184.,220.2,220.6,252.])
        stiff[6:,6:]=np.diag(omegas**2);tau=.02;qbar=1e4
        k=np.geomspace(1e-3,7.,14);q=np.zeros((len(k),18,18),complex)
        for j,w in enumerate(k):
            q[j,6:,6:]=np.diag(np.full(12,-0.02*w*w+1j*0.03*w))
            q[j,15,16]=0.015+1j*0.025*w;q[j,16,15]=0.015+1j*0.025*w
        base_model=dict(polynomial=np.zeros((3,18,22)),D=np.zeros((18,1)),E=np.zeros((1,22)),beta=np.array([1.]))
        corrected,audit=ms_rfa.preserve_training_poles(base_model,k,q,mass,stiff,qbar,tau)
        self.assertGreater(audit['minimum_training_mac'],.999)
        self.assertEqual(np.linalg.norm(corrected['polynomial'][0]),0.)
        self.assertEqual(np.linalg.norm(corrected['polynomial'][2,:,18:]),0.)
        # 2) Gust block selector advances past borderline 0.6<score<=1.0 candidate on holdout only
        roles=np.array(['train']*10+['holdout']*2+['final_blind']*2)
        samples=np.zeros((len(k),18,22),complex)
        for j,w in enumerate(k):samples[j,6:,-1]=np.exp(-1j*4.5*w)
        zero=samples[0].real.copy()
        fake_oob=dict(bounded=True,out_of_band_ratio=1.0,Dg_to_in_band_ratio=0.1,max_pole_real=-1.0)
        def fake_cascade(kk,vv,z,count,**kw):
            return dict(Ag=np.array([[-1.]]),Bg=np.array([[1.]]),Cg=np.zeros((18,1)),Dg=np.zeros((18,1)),_c=count)
        def fake_eval(m,p):
            c=m['_c'];err=0.0085 if c==12 else 0.0015
            idx=np.searchsorted(k,np.abs(p.imag))
            return samples[np.clip(idx,0,len(k)-1),:,-1:]*(1.+err)
        with patch.object(ms_rfa,'fit_gust_cascade',side_effect=fake_cascade), \
             patch.object(ms_rfa,'gust_evaluate',side_effect=fake_eval), \
             patch.object(ms_rfa,'gust_out_of_band_audit',return_value=fake_oob):
            _,res=ms_rfa.fit_decoupled(k,samples,roles,zero,ranks=(12,),gust_blocks=(12,16),
                gust_training=dict(k=k[:10],Q=samples[:10,:,-1:]))
        self.assertEqual(res['gust_complex_blocks'],16)
        self.assertEqual(res['final_blind_evaluations'],0)


if __name__=='__main__':unittest.main()
