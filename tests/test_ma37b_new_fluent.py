import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'DOE_Calcu_process'))
import ma37b_new_fluent as fluent
import ma37b_new_pipeline as pipeline


class NewFluentTests(unittest.TestCase):
    def plan(self):
        shapes,controls,trims=[],[],{}
        for sid in (*fluent.FIT,*fluent.VALIDATION):
            name='MA37B_DOE_Base_New_'+str(sid)
            shape=dict(id=sid,name=name,parameters=(float(sid),float(sid+1),-float(sid)),
                folder=Path('new')/name,cas=Path('new')/name/(name+'.cas'))
            shapes.append(shape)
            controls += [dict(shape,name=name+'_'+variant,folder=Path('new_delta')/name/variant,
                cas=Path('new_delta')/name/variant/(name+'_'+variant+'.cas'),delta_e=de,delta_a=da)
                for variant,de,da in (('De_p15',15.,0.),('Da_p10',0.,10.))]
            trims[sid]=[]
            for ma,height,nz in fluent.FLIGHTS:
                state=fluent.atmosphere(height*1000.)
                speed=ma*state['speed_of_sound_m_s']
                trims[sid].append(dict(mach=ma,height_km=height,load_factor=nz,q_bar=.5*state['density_kg_m3']*speed**2/1e5,
                    alpha_deg=4.+sid/20.+ma,sref=80.,cref=8.,bref=15.,mass_kg=30000.+sid,cg_m=[17.+sid/100.,0.,.4]))
        return shapes,controls,trims

    def test_five_states_use_fresh_reference_mass_cg_and_geometry(self):
        shapes,controls,trims=self.plan()
        cases,geometries=fluent.build_plan(shapes,trims,controls)
        self.assertEqual((len(cases),len(geometries)),(400,48))
        self.assertEqual(len({c['mesh'] for c in cases}),48)
        self.assertEqual(len({c['geometry_id'] for c in cases if c['sample_use']=='独立验证'}),4)
        for shape in shapes:
            sid=shape['id'];p=trims[sid][0]
            c={c['state']:c for c in cases if c['geometry_id']==sid and c['mach']==.6}
            for item in c.values():
                self.assertEqual(item['mass_kg'],p['mass_kg'])
                self.assertEqual(item['moment_origin_basic_m'],p['cg_m'])
                self.assertEqual((item['mach'],item['height_km'],item['load_factor']),(.6,5.,1.))
                self.assertAlmostEqual(sum(v*v for v in item['flow_direction_basic']),1.)
            self.assertEqual(c['REF']['alpha_deg'],p['alpha_deg'])
            self.assertEqual(c['ALPHA_p5']['alpha_deg'],p['alpha_deg']+5.)
            self.assertEqual(c['BETA_p5']['alpha_deg'],p['alpha_deg'])
            self.assertAlmostEqual(c['BETA_p5']['flow_direction_basic'][1],-math.sin(math.radians(5.)))
            self.assertEqual(c['DA_p10']['left_aileron_deg'],10.)
            self.assertEqual(c['DA_p10']['right_aileron_deg'],-10.)
            self.assertEqual(c['DE_p15']['delta_a_deg'],0.)
            self.assertEqual(c['DE_p15']['delta_e_deg'],15.)
            self.assertTrue(c['DE_p15']['source_cas'].startswith('new_delta'))
            self.assertEqual(c['REF']['mesh'],c['ALPHA_p5']['mesh'])
            self.assertEqual(c['REF']['mesh'],c['BETA_p5']['mesh'])
        for shape in shapes:
            for point in trims[shape['id']]:
                c=next(c for c in cases if c['geometry_id']==shape['id'] and c['mach']==point['mach'] and c['state']=='REF')
                self.assertEqual(c['alpha_ref_deg'],point['alpha_deg'])
                self.assertEqual(c['flow_type'],fluent.FLOW_TYPES[point['mach']])
                self.assertEqual(c['load_factor'],point['load_factor'])
        self.assertEqual(len({c['case_id'] for c in cases}),400)
        sheets=fluent.sheets_for(cases,geometries,Path('new'))
        for sheet in sheets:
            self.assertTrue(all(len(row)==len(sheet['headers']) for row in sheet['rows']))
        self.assertIn('Mass (kg)',sheets[0]['headers'])
        self.assertEqual(len(sheets[0]['headers']),len(sheets[0]['numberFormats']))
        self.assertEqual(len(sheets[0]['headers']),len(sheets[0]['widths']))

    def test_old_height_or_unmatched_dynamic_pressure_is_rejected(self):
        shapes,controls,trims=self.plan()
        trims[0][0]['height_km']=10.
        with self.assertRaisesRegex(ValueError,'五个Ma'):fluent.build_plan(shapes,trims,controls)
        trims[0][0]['height_km']=5.;trims[0][0]['q_bar']*=.5
        with self.assertRaisesRegex(ValueError,'动压不一致'):fluent.build_plan(shapes,trims,controls)

    def test_unfinished_cbaero_blocks_before_geometry_and_mesher(self):
        with patch.object(fluent.base,'extract',side_effect=ValueError('尚未通过原生求解检查')), \
             patch.object(fluent.base,'prepare_delta') as delta,patch.object(fluent.subprocess,'run') as native:
            with self.assertRaisesRegex(ValueError,'尚未通过'):fluent.prepare()
            delta.assert_not_called();native.assert_not_called()

    def test_portable_runner_and_journals_match_new_paths_without_solver(self):
        shapes,controls,trims=self.plan()
        cases,_=fluent.build_plan(shapes,trims,controls)
        source=Path(fluent.__file__).with_name('ma37b_fluent_multimach.py').read_text(encoding='utf-8')
        template=Path(fluent.__file__).with_name('ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'run_fluent_batch.py').write_text(source,encoding='utf-8')
            (root/'fluent_case.jou.in').write_text(template,encoding='utf-8')
            (root/'results_analysis').mkdir()
            for case in cases:
                mesh=root/case['mesh'];mesh.parent.mkdir(parents=True,exist_ok=True);mesh.write_bytes(b'fixture')
            with patch.object(fluent,'FLUENT_ROOT',root),patch.object(fluent.subprocess,'run') as run:
                state=fluent.write_journals(cases)
            self.assertEqual(state['status'],'FLUENT_INPUTS_READY_NOT_RUN')
            self.assertEqual(run.call_count,1)
            self.assertEqual(run.call_args.args[0][-1],'--check')
            journals=list(root.glob('*/**/prepared_journals/*.jou'))
            self.assertEqual(len(journals),400)
            text=journals[0].read_text()
            self.assertNotIn('@MACH@',text)
            self.assertIn('/file/read-case "../MA37B_DOE_Base_New_',text)
            self.assertEqual(text.count('/mesh/scale 0.001 0.001 0.001'),1)
            self.assertNotIn('input_mesh.cas',text)
            spec=importlib.util.spec_from_file_location('test_multimach',root/'run_fluent_batch.py')
            runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
            for case in cases:
                self.assertFalse(runner.case_directory(case).exists())
                journal=runner.make_journal(case,dict(iterations=2000,check_every=50,tui_version='24.1'),template)
                self.assertIn('(cpld/sol-steering/flow-type . "'+case['flow_type']+'")',journal)
                self.assertIn('MA37B_STEERING_READY '+case['flow_type'],journal)
                self.assertEqual(journal.count(runner.MA12_LIMITS_COMMAND),int(case['mach']==12.))
                if case['mach']==12.:
                    self.assertIn(runner.MA12_LIMITS_COMMAND+'\n\n',journal)
                    self.assertLess(journal.index('/solve/set/high-speed-numerics/enable? yes'),journal.index(runner.MA12_LIMITS_COMMAND))
                    self.assertLess(journal.index(runner.MA12_LIMITS_COMMAND),journal.index('/solve/iterate '))
                    self.assertIn('MA37B_LIMITS_READY 0.01 5e10 1 20000 1e5',journal)
                else:
                    self.assertNotIn('MA37B_LIMITS_READY',journal)
            wrong=dict(cases[0],mach=4.,flow_type='subsonic')
            with self.assertRaisesRegex(ValueError,'Flow Type不匹配'):runner.flow_type(wrong)
            with self.assertRaisesRegex(ValueError,'原生Solution Steering'):
                runner.finalize_saved_run(root,dict(settings={},case=cases[0]),'MA37B_STEERING_READY hypersonic\n')

    def test_ma12_limits_preserve_other_mach_reuse_and_reject_old_limits(self):
        shapes,controls,trims=self.plan();cases,_=fluent.build_plan(shapes,trims,controls)
        source=Path(fluent.__file__).with_name('ma37b_fluent_multimach.py')
        spec=importlib.util.spec_from_file_location('test_ma12_limits',source)
        runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        settings=dict(iterations=2000,min_iterations=1000,window=200,tol=1e-4,check_every=50,tui_version='24.1',solver_profile=runner.SOLVER_PROFILE)
        args=runner.build_parser().parse_args(['--gui','off'])
        with tempfile.TemporaryDirectory() as directory, patch.object(runner,'ROOT',Path(directory)), \
             patch.object(runner,'run_solver') as native, patch('builtins.print'):
            for mach in (8.,12.):
                case=next(c for c in cases if c['geometry_id']==0 and c['state']=='REF' and c['mach']==mach)
                runner.case_directory(case).mkdir(parents=True)
                old=dict(status='ITERATION_LIMIT_SAVED',iteration=2000,settings=dict(settings))
                with patch.object(runner,'collect',return_value=old):
                    self.assertEqual(runner.run_case(case,settings,'','fixture',args,'test',0.),mach==8.)
                if mach==12.:
                    old['settings']['solution_limits_command']=runner.MA12_LIMITS_COMMAND
                    with patch.object(runner,'collect',return_value=old):
                        self.assertTrue(runner.run_case(case,settings,'','fixture',args,'test',0.))
            self.assertNotIn('solution_limits_command',settings)
            native.assert_not_called()

    def test_linux_runner_selects_machs_and_keeps_derivative_groups_separate(self):
        shapes,controls,trims=self.plan()
        cases,_=fluent.build_plan(shapes,trims,controls)
        source=Path(fluent.__file__).with_name('ma37b_fluent_multimach.py')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);runner=root/'run_fluent_batch.py'
            runner.write_bytes(source.read_bytes())
            (root/'fluent_case.jou.in').write_bytes(Path(fluent.__file__).with_name('ma37b_fluent_multimach.jou.in').read_bytes())
            (root/'cases_manifest.json').write_text(json.dumps(dict(mesh_unit='mm',coefficient_frame='FRD',cases=cases)),encoding='utf-8')
            for selection,count,groups,label in ((['--mach','.6','4'],160,32,'Ma0p6_4'),(['--all-mach'],400,80,'Ma0p6_1p4_4_8_12')):
                result=subprocess.run([sys.executable,'-B','-X','utf8',str(runner),*selection,'--extract-only'],capture_output=True,text=True,encoding='utf-8')
                self.assertEqual(result.returncode,0,result.stderr)
                summary=json.loads((root/'results_analysis'/f'fluent_{label}_summary.json').read_text(encoding='utf-8'))
                self.assertEqual(summary['fluent_batch']['cases'],count)
                import csv
                rows=list(csv.DictReader((root/'results_analysis'/f'MA37B_Base_New_Fluent_5Mach_5states_{label}_model_coefficients.csv').open(encoding='utf-8-sig',newline='')))
                self.assertEqual(len(rows),groups)
                self.assertEqual(len({(r['geometry_id'],r['mach'],r['height_km']) for r in rows}),groups)
            result=subprocess.run([sys.executable,'-B','-X','utf8',str(runner),'--mach','2','--extract-only'],capture_output=True,text=True,encoding='utf-8')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('未知Ma',result.stderr)

    def test_first_run_creates_separate_mach_work_directories(self):
        shapes,controls,trims=self.plan();cases,_=fluent.build_plan(shapes,trims,controls)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=Path(fluent.__file__).with_name('ma37b_fluent_multimach.py')
            (root/'run_fluent_batch.py').write_bytes(source.read_bytes())
            spec=importlib.util.spec_from_file_location('test_first_run',root/'run_fluent_batch.py')
            runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
            from types import SimpleNamespace
            args=SimpleNamespace(rerun=False,retry_failed=False,gui='off',plot_coefficients='off',plot_every=20,nproc=8,idle_timeout=900,monitor_coefficients='top3',monitor_every=50)
            settings=dict(iterations=2000,check_every=50,tui_version='24.1')
            template=Path(fluent.__file__).with_name('ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8')
            selected=[c for c in cases if c['geometry_id']==0 and c['state']=='REF' and c['mach'] in (.6,4.,12.)]
            with patch.object(runner,'run_solver',return_value=(1,'test failure, no native solver',None)) as native:
                for case in selected:
                    mesh=runner.mesh_path(case);mesh.parent.mkdir(parents=True,exist_ok=True);mesh.write_bytes(b'fixture')
                    self.assertFalse(runner.case_directory(case).parent.exists())
                    self.assertFalse(runner.run_case(case,settings,template,'fixture',args,'test',0.))
                    self.assertTrue((runner.case_directory(case)/runner.RESULT).is_file())
                    self.assertTrue((runner.case_directory(case)/'run.jou').is_file())
                    recorded=runner.read_json(runner.case_directory(case)/runner.RESULT)['settings']
                    self.assertEqual(recorded.get('solution_limits_command'),runner.MA12_LIMITS_COMMAND if case['mach']==12. else None)
                self.assertEqual(native.call_count,3)
            self.assertNotEqual(runner.case_directory(selected[0]),runner.case_directory(selected[1]))

    @unittest.skipUnless(sys.platform=='win32','Windows BAT integration')
    def test_master_calls_in_order_and_stops_on_first_failure(self):
        master=(pipeline.base.DATA_DIR/'run_Base_AeroWorkflow.bat').read_bytes()
        names=('run_Base_Zero_CBAERO.bat','run_Base_Delta_Prepare.bat','run_Base_Fluent_Prepare.bat',
               'run_Base_Delta_CBAERO.bat','run_Base_FastPanel_Beta.bat','run_Base_AeroCoef.bat')
        cmd=os.environ.get('COMSPEC',r'C:\Windows\System32\cmd.exe')
        with tempfile.TemporaryDirectory(prefix='ma37b_pipeline_') as directory:
            root=Path(directory);(root/'master.bat').write_bytes(master)
            self.assertTrue(master.isascii())
            self.assertEqual(master,pipeline.launcher_files(pipeline.base.DATA_DIR/'MA37B_DOE_Base_New')['run_Base_AeroWorkflow.bat'])
            for code_page in (65001,936,437):
                for failure in (2,None):
                    with self.subTest(code_page=code_page,failure=failure):
                        marker=root/'order.txt';marker.unlink(missing_ok=True)
                        for i,name in enumerate(names,1):
                            (root/name).write_bytes(('\r\n'.join(['@echo off',f'chcp {code_page} >nul',
                                f'echo step{i}>>"%~dp0order.txt"',f'exit /b {7 if i==failure else 0}',''])).encode('ascii'))
                        result=subprocess.run([cmd,'/d','/c','master.bat','--no-pause'],cwd=root,
                                              capture_output=True,text=True,encoding='utf-8')
                        self.assertEqual(result.returncode,7 if failure else 0,result.stdout)
                        self.assertEqual(result.stderr,'')
                        self.assertEqual(marker.read_text().splitlines(),['step'+str(i) for i in range(1,3 if failure else 7)])
                        if failure:
                            self.assertIn('流程已停止，错误码：7。后续步骤未启动。',result.stdout)
                            self.assertNotIn('本入口已完成。',result.stdout)
                        else:
                            self.assertIn('本入口已完成。',result.stdout)
                            self.assertNotIn('流程已停止',result.stdout)


if __name__=='__main__':
    unittest.main()
