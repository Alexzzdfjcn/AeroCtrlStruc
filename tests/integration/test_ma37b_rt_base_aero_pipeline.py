"""离线自检：不调用Sculptor、CBAERO、Pointwise、Fluent或SSH。"""
import ast
import csv
import json
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from DOE_Calcu_process import ma37b_rt_base_aero_pipeline as p
from DOE_Calcu_process import ma37b_rt_fluent_package as f
from DOE_Calcu_process import watch_and_launch_fluent as watch
from DOE_Calcu_process import deploy_ma37b_rt_base_fluent_3nodes as deploy


class RTTests(unittest.TestCase):
    def test_config_changes_exactly_calibrated_thickness(self):
        original=json.loads((p.PROJECT/'project_config_rudder_twist_baseline.json').read_text(encoding='utf-8'))
        result=p.make_structure_config()
        for r in (7,8,9,11,12,13):original['component_thickness_map']['region_'+str(r)]=.007
        original.update(wing_box_spar_web_thickness=.005,wing_box_rib_thickness=.005)
        self.assertEqual(result,original)
        tail=result['internal_box_layouts']['horizontal_tail']
        self.assertFalse(tail['preserve_boundary_corners'])
        self.assertEqual(tail['rear_edge_inset_ratio'],.16)
        self.assertEqual(tail['rib_span_fractions'],[.08,.2,.35,.5,.65,.8,.925,.95])

    def test_samples_and_rudder_geometry(self):
        zero=p.shapes();delta=p.shapes(True)
        self.assertEqual(len(zero),61);self.assertEqual(len(delta),244)
        self.assertEqual(zero[0]['parameters'],(0.,0.,0.))
        self.assertEqual([s['parameters'] for s in zero],
                         [tuple(r[c] for c in p.base.BODY_COLUMNS) for r in p.base.make_samples(p.config())])
        for s in zero:
            self.assertTrue(all(v==0 for k,v in s['values'].items() if k not in p.base.BODY_COLUMNS))
        rudders=[s for s in delta if s['variant']=='Dr_p15']
        self.assertEqual(len(rudders),61)
        for s in rudders:
            self.assertEqual(s['values']['L_rudder_deg'],15)
            self.assertEqual(s['values']['R_rudder_deg'],15)
            self.assertEqual(s['values']['Elev_deg'],0)

    def test_total_mass_alpha_and_bare_cg(self):
        shape=p.shapes()[0]
        mass=dict(bare_mass_kg=6000.,nonstructural_mass_kg=4000.,total_mass_kg=10000.,
                  cg_basic_m=[8.,0.,.2],inertia_cg_kg_m2=[1.]*6)
        with patch.object(p,'mass_state',return_value=mass),patch.object(p.base,'geometry_reference',return_value=(100.,8.,15.)):
            cases=p.flight_cases(shape)
        self.assertTrue(all(c['mass_kg']==10000. and c['cg_m']==mass['cg_basic_m'] for c in cases))
        cases=[c for c in cases if c['mach']==.6]
        values={int(c['case_id']):(c['alpha_deg']*.1,)*9 for c in cases}
        alpha,note=p.calculate_alpha_trim(cases,values,mass['total_mass_kg'])
        self.assertAlmostEqual(alpha,10000.*9.80665/(cases[0]['q_pa']*100.)/.1)
        bare,_=p.calculate_alpha_trim(cases,values,6000.)
        self.assertGreater(alpha,bare)

    def test_alpha_no_extrapolation_or_multiple_roots(self):
        cases=[dict(case_id=str(i),alpha_deg=i*5.,beta_deg=0.,q_bar=1.,sref=1.) for i in range(3)]
        values={0:(0.,),1:(1.,),2:(0.,)}
        alpha,_=p.calculate_alpha_trim(cases,values,5000.)
        self.assertIsNone(alpha)
        alpha,_=p.calculate_alpha_trim(cases,values,1e6)
        self.assertIsNone(alpha)

    def test_wake_remap_drops_gap_strip_and_renumbers_tris(self):
        text='Wake Nodes:\n6\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 2 0\n1 2 0\nWake Tris:\n1\n1 2 3 1 1 1 .5 .5 0 0\nEND\n'
        surface=np.array([[0.,0.,0.],[0.,1.,0.],[0.,2.2,0.]])
        remapped,logs=p.remap_wake(text,surface)
        self.assertEqual([x['retained'] for x in logs],[True,True,False])
        self.assertIn('Wake Nodes:\n4\n',remapped)
        self.assertIn('Wake Tris:\n1\n',remapped)
        mapped,_=p.fp.mapped_wakes(remapped,surface,surface+[0.,0.,.1])
        self.assertIn('1.000000000000e-01',mapped)

    def test_real_7407_surface_wakes(self):
        reference=p.DATA/'MA37B_DOE_Base_New/FastPanel_reference/reference.stp'
        surface=p.fp.mesh_points(p.SOURCE/(p.SOURCE.name+'.msh'))
        self.assertEqual(len(surface),7407)
        text,logs=p.remap_wake(reference.read_text(encoding='ascii'),surface)
        self.assertTrue(any(r['retained'] for r in logs))
        p.fp.mapped_wakes(text,surface,surface)
        text,edges=p.remap_kutta_edges(text,logs,p.read_native_msh(reference.with_suffix('.msh')),
                                      p.read_native_msh(p.SOURCE/(p.SOURCE.name+'.msh')))
        lines=[l.strip() for l in text.splitlines() if l.strip()]
        count=int(lines[lines.index('Wake Edges:')+1])
        self.assertEqual(count,sum(e['retained'] for e in edges))
        start=lines.index('Wake Tris:')+1
        self.assertTrue(all(1<=int(l.split()[k])<=count for l in lines[start+1:start+1+int(lines[start])] for k in (4,5)))

    def runner(self):
        module=types.ModuleType('test_rt_runner');module.__file__=str(p.FLUENT/'run_fluent_batch.py')
        exec(compile(f.portable_runner(),module.__file__,'exec'),module.__dict__)
        return module

    def dummy_points(self):
        points=[]
        for sid in (*p.FIT,*p.VALIDATION):
            for ma,h,nz in p.FLIGHTS:
                atm=p.atmosphere(h*1000.);q=.5*atm['density_kg_m3']*(ma*atm['speed_of_sound_m_s'])**2
                points.append(dict(shape_id=sid,mach=ma,height_km=h,load_factor=nz,alpha_ref_deg=6.,
                    sref=100.,cref=8.,bref=15.,q_pa=q,bare_mass_kg=6000.,total_mass_kg=10000.,cg_basic_m=[8.,0.,.2]))
        return points

    def test_fluent_480_plan_and_12_wall_reports(self):
        cases,geometries=f.build_plan(self.dummy_points())
        self.assertEqual((len(cases),len(geometries)),(480,64))
        runner=self.runner();args=runner.build_parser().parse_args([])
        self.assertEqual((args.iterations,args.min_iterations,args.window,args.tol,args.check_every,args.gui,args.tui_version),
                         (3000,800,200,1e-4,50,'off','24.1'))
        base_set=dict(iterations=3000,min_iterations=800,window=200,tol=1e-4,check_every=50,tui_version='24.1',solver_profile='p')
        self.assertTrue(runner.settings_compatible(dict(iteration=1150,settings=dict(base_set,min_iterations=1000)),base_set))
        self.assertFalse(runner.settings_compatible(dict(iteration=850,settings=dict(base_set,min_iterations=800)),dict(base_set,min_iterations=1000)))
        self.assertFalse(runner.settings_compatible(dict(iteration=1150,settings=dict(base_set,min_iterations=1000,tol=2e-5)),base_set))
        self.assertTrue(runner.same_case(dict(case_id='a',mach=4.0,index=61),dict(case_id='a',mach=4.0,index=73)))
        self.assertFalse(runner.same_case(dict(case_id='a',mach=4.0,index=61),dict(case_id='a',mach=8.0,index=61)))
        with tempfile.TemporaryDirectory() as d:
            c0=dict(cases[0],index=73)
            old_c0=dict(cases[0],index=61)
            runner.ROOT=Path(d)
            work=runner.case_directory(c0)
            work.mkdir(parents=True,exist_ok=True)
            (work/'solution.cas').write_bytes(b'(0 "mesh")' + b'x'*600)
            (work/'solution.dat').write_bytes(b'(0 "data")' + b'x'*600)
            (work/'forces_moments.out').write_text(
                '"iteration" "fx-frd" "fy-frd" "fz-frd" "mx-frd" "my-frd" "mz-frd"\n1 0 0 0 0 0 0\n',
                encoding='utf-8')
            (work/'fluent.log').write_text('MA37B_SAVE_DONE\n',encoding='utf-8')
            (work/'case_result.json').write_text(json.dumps(dict(
                case=old_c0,status='MONITOR_CONVERGED',exit_code=0,iteration=1,settings=base_set
            )),encoding='utf-8')
            self.assertEqual(runner.collect(c0)['status'],'MONITOR_CONVERGED')
            self.assertEqual(runner.collect(dict(c0,alpha_deg=c0['alpha_deg']+1.0))['status'],'UNVERIFIED_EXISTING')
        worker_src=(p.HERE/'run_ma37b_rt_node_worker.py').read_text(encoding='utf-8')
        self.assertIn("'--min-iterations','800'",worker_src)
        self.assertIn("'--retry-failed'",worker_src)
        self.assertIn('if rc==130:',worker_src)
        template=(p.HERE/'ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8')
        c=next(c for c in cases if c['state']=='DR_p15')
        settings={k:getattr(args,k) for k in ('iterations','min_iterations','window','tol','check_every','tui_version')}
        jou=runner.make_journal(c,settings,template,gui='off')
        lines=[l for l in jou.splitlines() if '/solve/report-definitions/add' in l]
        self.assertEqual(len(lines),6)
        for line in lines:
            for wall in p.WALLS:self.assertIn('"'+wall+'"',line)
        self.assertEqual(runner.DERIVATIVES['DR_p15'],('delta_r_deg','dr',runner.COMPONENTS))
        self.assertIn('DR_p15',runner.REQUIRED_STATES)
        self.assertEqual(len(runner.STATES),6)
        self.assertEqual(c['moment_origin_basic_m'],[8.,0.,.2])

    def test_python38_ast_and_api_compatibility(self):
        sources=[f.portable_runner()]+[(p.HERE/name).read_text(encoding='utf-8') for name in
                   ('watch_and_launch_fluent.py','run_ma37b_rt_node_worker.py')]
        for source in sources:
            ast.parse(source,feature_version=(3,8))
            self.assertNotIn('.is_relative_to(',source)
            self.assertNotIn('missing_ok=',source)
            self.assertNotIn('shlex.join(',source)

    def test_remote_rudder_derivatives_use_15_degree_radian_span(self):
        runner=self.runner();cases,_=f.build_plan(self.dummy_points())
        cases=[c for c in cases if c['geometry_id']==0 and c['mach']==.6]
        def collect(c):
            span=math.radians(c['delta_r_deg'])
            prof='test_no_fmg' if c['state']=='BETA_p5' else 'test'
            return dict(status='MONITOR_CONVERGED',settings=dict(solver_profile=prof),
                        **{component:1.+(i+1)*span for i,component in enumerate(runner.COMPONENTS)})
        with tempfile.TemporaryDirectory() as d,patch.object(runner,'collect',side_effect=collect):
            runner.ROOT=Path(d)
            (runner.ROOT/'任务说明.txt').write_text('离线提取\n',encoding='utf-8')
            runner._export_results(cases,set(),0.)
            target=next((runner.ROOT/'results_analysis').glob('*model_coefficients.csv'))
            with target.open(encoding='utf-8-sig',newline='') as stream:row=next(csv.DictReader(stream))
            for i,component in enumerate(runner.COMPONENTS):
                self.assertAlmostEqual(float(row[component+'_dr_per_rad']),i+1)
            self.assertEqual(row['solver_profile'],'test')
            self.assertEqual(row['complete_six_states'],'True')
            self.assertEqual(row['strict_same_fmg_init'],'False')
            self.assertEqual(row['no_fmg_states'],'BETA_p5')

    def test_mesh_face_matching_preserves_triangles_with_ascii_roundoff(self):
        a=np.array([[0.,0.,0.,1.,0.,0.,0.,1.,0.],[0.,0.,1.,1.,0.,1.,0.,1.,1.]])
        b=a[::-1].reshape(-1,3,3)[:,[1,2,0]].reshape(-1,9)+1e-5
        self.assertTrue(f.same_facets(a,b))
        self.assertFalse(f.same_facets(a,b+.001))
        self.assertFalse(f.same_facets(a,b[:1]))

    def test_complete_305_row_extraction_preserves_rudder_sign_units_and_mass(self):
        zeros=p.shapes();deltas=p.shapes(True)
        points=[];ze=[];de=[]
        for sid in range(61):
            for ma,h,nz in p.FLIGHTS:
                q=nz*10000.*9.80665/(100.*.15)
                point=dict(shape_id=sid,mach=ma,height_km=h,load_factor=nz,alpha_ref_deg=5.,
                    sref=100.,cref=8.,bref=15.,q_pa=q,q_bar=q/1e5,bare_mass_kg=6000.,
                    nonstructural_mass_kg=4000.,total_mass_kg=10000.,cg_basic_m=[8.,0.,.2])
                points.append(point)
                case=dict(point,alpha_deg=5.,beta_deg=0.)
                ze.append(dict(shape_id=sid,variant='Zero',project='z_%d_%s'%(sid,ma),cases=[case]))
                de.extend(dict(shape_id=sid,variant=v,project='d_%d_%s_%s'%(sid,ma,v),cases=[case]) for v,_,_,_ in p.VARIANTS)
        def raw(alpha,beta,dr=0.):
            span=math.radians(dr)
            b=math.radians(beta)
            return dict(mach=.6,alpha_deg=alpha,beta_deg=beta,
                **{'Alpha (deg)':alpha,'Beta (deg)':beta},CL=.1+.01*alpha,CD=.02,CS=2*span+b+3*b*b,
                CFx=0.,CFy=0.,CFz=0.,CMx=-3*span,CMy=0.,CMz=-4*span)
        def read(root,e,shape):
            if e['variant']=='Zero':
                return [dict(raw(a,b),mach=e['cases'][0]['mach']) for b in (0.,2.,5.) for a in (0.,10.)]
            row=raw(5.,0.,15. if e['variant']=='Dr_p15' else 0.)
            if e['variant'] in ('De_p15','De_m15'):
                h=math.radians(15. if e['variant']=='De_p15' else -15.)
                row['CMy']=2*h+3*h*h
            return [row]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'zero';delta=Path(d)/'delta';fast=Path(d)/'fast'
            for path,entries in ((root,ze),(delta,de),(fast,[dict(shape_id=i,project='f_%d'%i) for i in range(61)])):
                p.save(path/'projects_manifest.json',entries)
            for i in range(61):
                p.save(fast/('f_%d.completion.json'%i),{})
                for name in ('CLtrefftz','CDtrefftz'):(fast/('f_%d.%s.dat'%(i,name))).write_text('0')
            with patch.object(p,'ROOT',root),patch.object(p,'DELTA',delta),patch.object(p,'FAST',fast),\
                 patch.object(p,'shapes',side_effect=lambda delta=False:deltas if delta else zeros),\
                 patch.object(p,'load_points',return_value=points),patch.object(p,'read_rows',side_effect=read),\
                 patch.object(p.native,'read_control',return_value=(dict(Sref=100.,Cref=8.,Bref=15.,X_cg=8.,Y_cg=0.,Z_cg=.2),((.6,),(10000.*9.80665/(100.*.15)/1e5,),(5.,),(0.,5.)))),\
                 patch.object(p.native,'verify_reusable_result'),\
                 patch.object(p.fp,'native_values',return_value=[raw(5.,0.),raw(5.,5.)]):
                rows=p.finish_coefficients()
            self.assertEqual(len(rows),305)
            for row in rows:
                self.assertAlmostEqual(row['CY_dr'],2.)
                self.assertAlmostEqual(row['Cl_dr'],3.)
                self.assertAlmostEqual(row['Cn_dr'],4.)
                self.assertEqual((row['bare_mass_kg'],row['nonstructural_mass_kg'],row['total_mass_kg']),(6000.,4000.,10000.))
                self.assertEqual(row['cg_x_m'],8.)
                self.assertLess(abs(row['lift_balance_residual_N']),1e-5)
                self.assertAlmostEqual(row['Cm_delta_e'],2.)
                self.assertAlmostEqual(row['Cm_delta_e_positive'],2.+3*math.radians(15.))
                self.assertAlmostEqual(row['Cm_delta_e_negative'],2.-3*math.radians(15.))
                self.assertAlmostEqual(row['Cm_delta_e_quadratic'],6.)
                if row['mach']!=.6:
                    b=math.radians(2.)
                    self.assertAlmostEqual(row['CY_beta'],(-.02*math.sin(b)+(b+3*b*b)*math.cos(b))/b)

    def test_split_and_worker_queues(self):
        cases,_=f.build_plan(self.dummy_points());nodes=f.split_manifest(cases)['nodes']
        self.assertEqual([nodes[n]['cases'] for n in ('3389','6001','6002')],[252,120,108])
        self.assertIn(0,nodes['6002']['geometry_ids'])
        self.assertEqual([w['nproc'] for w in nodes['6001']['workers']],[36])
        self.assertEqual([w['nproc'] for w in nodes['6002']['workers']],[64])
        self.assertEqual([w['nproc'] for w in nodes['3389']['workers']],[64,64,64])
        all_ids=[]
        for node,spec in nodes.items():
            ids=spec['geometry_ids'];self.assertTrue(set(ids)&set(p.FIT));self.assertTrue(set(ids)&set(p.VALIDATION))
            self.assertEqual(len(spec['meshes']),4*len(ids))
            queue=[cid for w in spec['workers'] for cid in w['case_ids']]
            self.assertEqual(len(set(queue)),spec['cases']);all_ids.extend(queue)
            expected={'3389':[80,87,85],'6001':[120],'6002':[108]}[node]
            self.assertEqual([len(w['case_ids']) for w in spec['workers']],expected)
        self.assertEqual(len(set(all_ids)),480)

    def test_cpu_strict_threshold_and_ticks(self):
        self.assertTrue(watch.eligible(49.999,49.999,50.))
        self.assertFalse(watch.eligible(50.,1.,50.));self.assertFalse(watch.eligible(1.,50.,50.))
        self.assertFalse(watch.eligible(float('nan'),1.,50.))
        # 6001 (96 cores): 49% busy leaves 48.96 free < 64+8=72 -> must block; 24% busy leaves 72.96 >= 72 -> allow.
        self.assertFalse(watch.eligible(49.,49.,50.,total_cores=96,worker_nproc=64,reserve_cores=8.))
        self.assertTrue(watch.eligible(24.,24.,50.,total_cores=96,worker_nproc=64,reserve_cores=8.))
        # 3389 (256 cores): subsequent worker with 2 already running (128 cores = 50%) has 128 free >= 80 -> allow when require_threshold=False.
        self.assertTrue(watch.eligible(55.,55.,50.,total_cores=256,worker_nproc=64,reserve_cores=16.,require_threshold=False))
        self.assertFalse(watch.eligible(70.,70.,50.,total_cores=256,worker_nproc=64,reserve_cores=16.,require_threshold=False))
        self.assertEqual(watch.utilization((100,60),(200,140)),20.)
        with self.assertRaises(ValueError):watch.utilization((100,60),(100,60))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'stat'
            path.write_text('cpu 100 0 50 800 25 5 10 10 20 2\ncpu0 1 2 3 4\n')
            self.assertEqual(watch.cpu_ticks(path),(1000,825))

    def test_watchdog_lock_prevents_reentry(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'worker.lock'
            with watch.exclusive_lock(path) as first:
                self.assertTrue(first)
                with watch.exclusive_lock(path) as second:self.assertFalse(second)
            with watch.exclusive_lock(path) as third:self.assertTrue(third)

    def test_watchdog_initial_idle_launch_and_persistent_reentry_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d)/'node_split_manifest.json',dict(nodes={'6002':dict(
                fluent_bin='/opt/ansys/ansys_inc/v241/fluent/bin/fluent',
                workers=[dict(worker=0,nproc=64,case_ids=['c'])])}))
            with patch.object(watch,'ROOT',Path(d)),\
                 patch.object(watch,'cpu_ticks',side_effect=[(0,0),(100,98),(100,98),(200,196)]),\
                 patch.object(watch.os,'getloadavg',return_value=(1.,1.,1.),create=True),\
                 patch.object(watch.os,'cpu_count',return_value=72),\
                 patch.object(watch.time,'sleep') as sleep,\
                 patch.object(watch,'launch_one',return_value=dict(pid=123,worker=0,nproc=64,nohup=True)) as launch_one:
                self.assertEqual(watch.main(['--node','6002']),0)
                self.assertEqual([c.args[0] for c in sleep.call_args_list],[10.,10.])
                self.assertEqual(watch.main(['--node','6002']),0)
                launch_one.assert_called_once()
                state=json.loads((Path(d)/'results_analysis/watchdog_6002.json').read_text(encoding='utf-8'))
                self.assertEqual(state['status'],'LAUNCHED')
                self.assertEqual(state['reserve_cores'],4.0)
                self.assertEqual(state['workers'][0]['pid'],123)

    def test_watchdog_staggers_multi_worker_3389_by_free_cores(self):
        with tempfile.TemporaryDirectory() as d:
            p.save(Path(d)/'node_split_manifest.json',dict(nodes={'3389':dict(
                fluent_bin='/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent',
                workers=[dict(worker=0,nproc=64,case_ids=['a']),dict(worker=1,nproc=64,case_ids=['b'])])}))
            # 1st worker sees 40% busy (153.6 free >= 80) x2 -> launches worker 0, staggers 90s;
            # 2nd worker sees 70% busy (76.8 free < 80) -> waits, then 60% busy (102.4 free >= 80) x2 -> launches worker 1.
            ticks=[(0,0),(100,60),(100,60),(200,120),(200,120),(300,150),(300,150),(400,190),(400,190),(500,230)]
            loads=[(100.,100.,100.),(100.,100.,100.),(180.,180.,180.),(150.,150.,150.),(150.,150.,150.)]
            with patch.object(watch,'ROOT',Path(d)),\
                 patch.object(watch,'cpu_ticks',side_effect=ticks),\
                 patch.object(watch.os,'getloadavg',side_effect=loads,create=True),\
                 patch.object(watch.os,'cpu_count',return_value=256),\
                 patch.object(watch.time,'sleep') as sleep,\
                 patch.object(watch,'launch_one',side_effect=[dict(pid=1,worker=0,nproc=64,nohup=True),dict(pid=2,worker=1,nproc=64,nohup=True)]) as launch_one:
                self.assertEqual(watch.main(['--node','3389']),0)
                self.assertEqual(launch_one.call_count,2)
                self.assertIn(90.,[c.args[0] for c in sleep.call_args_list])
                state=json.loads((Path(d)/'results_analysis/watchdog_3389.json').read_text(encoding='utf-8'))
                self.assertEqual(state['status'],'LAUNCHED')
                self.assertEqual([w['worker'] for w in state['workers']],[0,1])

    def test_deploy_dry_run_never_connects(self):
        plans={n:dict(spec=dict(geometry_ids=list(range(size)),meshes=['m']*(4*size),cases=30*size,
                 workers=[dict(case_ids=['c']*100)]*3 if n=='3389' else [dict(case_ids=['c']*90)]))
               for n,size in (('3389',10),('6001',3),('6002',3))}
        with patch.object(deploy,'deployment_plan',return_value=plans),patch.dict('os.environ',{},clear=True):
            self.assertEqual(deploy.main(['--dry-run']),0)

    def test_deploy_requires_every_journal_and_preserves_node_local_indices(self):
        cases,_=f.build_plan(self.dummy_points())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p.save(root/'cases_manifest.json',dict(mesh_unit='mm',coefficient_frame='FRD',cases=cases))
            p.save(root/'node_split_manifest.json',f.split_manifest(cases))
            for name in ('run_fluent_batch.py','fluent_case.jou.in','watch_and_launch_fluent.py','run_ma37b_rt_node_worker.py'):
                (root/name).write_bytes(b'fixture')
            for c in cases:
                mesh=root/c['mesh'];mesh.parent.mkdir(parents=True,exist_ok=True);mesh.write_bytes(b'fixture')
                tag=('H%gkm_Ma%g'%(c['height_km'],c['mach'])).replace('.','p')
                path=mesh.parent/'prepared_journals'/(tag+'_'+c['state']+'.jou')
                path.parent.mkdir(exist_ok=True);path.write_bytes(b'fixture')
            plans=deploy.deployment_plan(root)
            self.assertEqual([len(plans[n]['files']) for n in ('3389','6001','6002')],[293,145,133])
            for plan in plans.values():
                rows=plan['manifest']['cases']
                self.assertEqual([r['index'] for r in rows],list(range(1,len(rows)+1)))
            path.unlink()
            with self.assertRaisesRegex(ValueError,'部署输入缺失'):deploy.deployment_plan(root)

    def test_merge_node_results_reorders_index_and_computes_no_fmg_derivatives(self):
        cases,_=f.build_plan(self.dummy_points())
        split=f.split_manifest(cases)
        runner=self.runner()
        headers=['index','case_id','geometry_id','state','sample_use','stage','lhead_mm','hbody_mm','wbody_mm',
                 'height_km','mach','alpha_ref_deg','alpha_deg','delta_alpha_deg','beta_deg','delta_e_deg',
                 'delta_a_deg','left_aileron_deg','right_aileron_deg','delta_r_deg','bare_mass_kg','nonstructural_mass_kg',
                 'total_mass_kg','flow_type','mass_kg','load_factor','temperature_k','pressure_pa','density_kg_m3',
                 'velocity_m_s','q_pa','sref_m2','cref_m','bref_m','mesh','run_directory','moment_ref_X_BASIC_m',
                 'moment_ref_Y_BASIC_m','moment_ref_Z_BASIC_m','status','solver_profile','native_format','stop_reason',
                 'monitor_request_iteration','iteration','elapsed_seconds','min_courant','max_courant',
                 'max_scaled_residual','max_coefficient_range','message',*runner.LOADS,*runner.COMPONENTS]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'MA37B_RT_Base_Fluent_5Mach_6states'
            ra=root/'results_analysis';ra.mkdir(parents=True)
            p.save(root/'cases_manifest.json',dict(mesh_unit='mm',coefficient_frame='FRD',cases=cases))
            p.save(root/'node_split_manifest.json',split)
            by_id={c['case_id']:c for c in cases}
            for node,spec in split['nodes'].items():
                nd=ra/('node_'+node);nd.mkdir()
                qids=[cid for w in spec['workers'] for cid in w['case_ids']]
                nrows=[]
                for li,cid in enumerate(qids,1):
                    c=by_id[cid]
                    is_retry=(cid=='MA37B_Fluent_32_Ma4_BETA_p5')
                    prof='multimach_adaptive_cfl_single_smoothing_no_fmg' if is_retry else 'multimach_adaptive_cfl_single_smoothing'
                    da=math.radians(c['delta_alpha_deg']);db=math.radians(c['beta_deg'])
                    de=math.radians(c['delta_e_deg']);dr=math.radians(c['delta_r_deg'])
                    da_ail=math.radians(c['delta_a_deg'])
                    coeffs=(0.05+0.1*da+0.2*de+0.3*dr, 0.4*db+0.5*da_ail+0.6*dr, -0.2-1.1*da-0.7*de+0.1*dr,
                            0.1*db+0.2*da_ail+0.3*dr, 0.03+0.5*da-0.4*de+0.2*dr, -0.05*db+0.08*da_ail+0.15*dr)
                    force=c['q_pa']*c['sref_m2']
                    scales=(force,force,force,force*c['bref_m'],force*c['cref_m'],force*c['bref_m'])
                    loads=[v*s for v,s in zip(coeffs,scales)]
                    row=dict(c,index=li,run_directory='dir',moment_ref_X_BASIC_m=c['moment_origin_basic_m'][0],
                             moment_ref_Y_BASIC_m=c['moment_origin_basic_m'][1],moment_ref_Z_BASIC_m=c['moment_origin_basic_m'][2],
                             status='MONITOR_CONVERGED',solver_profile=prof,native_format='LEGACY',stop_reason='monitor',
                             monitor_request_iteration=800,iteration=801,elapsed_seconds=100.,min_courant=5.,max_courant=10.,
                             max_scaled_residual=1e-5,max_coefficient_range=5e-5,message='',
                             **dict(zip(runner.LOADS,loads)),**dict(zip(runner.COMPONENTS,coeffs)))
                    nrows.append(row)
                with (nd/'MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_coefficients.csv').open('w',encoding='utf-8-sig',newline='') as fp:
                    w=csv.DictWriter(fp,fieldnames=headers,extrasaction='ignore');w.writeheader();w.writerows(nrows)
            summary=deploy.merge_node_results(root)
            self.assertEqual(summary['counts'],{'MONITOR_CONVERGED':480})
            self.assertEqual(summary['complete_six_state_sets'],80)
            self.assertEqual(summary['strict_same_fmg_sets'],79)
            self.assertEqual([x['case_id'] for x in summary['no_fmg_retry_cases']],['MA37B_Fluent_32_Ma4_BETA_p5'])
            with (ra/'MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_coefficients.csv').open(encoding='utf-8-sig',newline='') as fp:
                m_cases=list(csv.DictReader(fp))
            self.assertEqual([int(r['index']) for r in m_cases],list(range(1,481)))
            with (ra/'MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv').open(encoding='utf-8-sig',newline='') as fp:
                m_models=list(csv.DictReader(fp))
            self.assertEqual(len(m_models),80)
            r32=next(r for r in m_models if int(r['geometry_id'])==32 and float(r['mach'])==4.0)
            self.assertEqual(r32['complete_six_states'],'True')
            self.assertEqual(r32['strict_same_fmg_init'],'False')
            self.assertEqual(r32['no_fmg_states'],'BETA_p5')
            self.assertAlmostEqual(float(r32['CY_beta_per_rad']),0.4)
            self.assertAlmostEqual(float(r32['Cn_dr_per_rad']),0.15)


if __name__=='__main__':
    unittest.main()
