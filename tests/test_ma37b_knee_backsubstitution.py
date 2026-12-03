"""Synthetic Knee handoff checks; no native programs or network calls."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('knee',PROJECT/'DOE_Calcu_process/run_ma37b_knee_backsubstitution.py')
knee=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(knee)


class FluentImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(dir=PROJECT/'tests')
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'knee_model_coefficients.csv'
        self.manifest={'cases':[]};self.rows=[]
        for ma,height,nz in knee.FLIGHTS:
            case=dict(mach=ma,height_km=height,geometry_id=61,state='REF',mass_kg=31000.,alpha_ref_deg=7.,
                      load_factor=nz,flow_type='subsonic' if ma==.6 else 'supersonic' if ma==1.4 else 'hypersonic')
            self.manifest['cases'].append(case)
            row={k:v for k,v in case.items() if k not in ('state',)}
            row.update(lhead_mm=knee.PARAMETERS[0],hbody_mm=knee.PARAMETERS[1],wbody_mm=knee.PARAMETERS[2],
                complete_five_states=True,solver_profile='multimach_adaptive_cfl_single_smoothing')
            row.update({s+'_status':'ITERATION_LIMIT_SAVED' for s in knee.STATES})
            row.update({c+'_per_rad' if '_' in c else c:1. for c in knee.COEFFICIENTS})
            self.rows.append(row)

    def write(self):
        with self.path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(self.rows[0]));writer.writeheader();writer.writerows(self.rows)

    def verifyInvalid(self):
        self.write()
        with self.assertRaises((ValueError,KeyError)):
            knee.validated_fluent_csv(self.path,self.manifest)

    def testIterationLimitSavedRemainsUsable(self):
        self.write();path,rows=knee.validated_fluent_csv(self.path,self.manifest)
        self.assertEqual(path,self.path);self.assertEqual(len(rows),5)
        self.assertTrue(all(r['REF_status']=='ITERATION_LIMIT_SAVED' for r in rows))

    def testMixedSavedStatusesAccepted(self):
        self.rows[0]['DE_p15_status']='MONITOR_CONVERGED';self.write()
        self.assertEqual(len(knee.validated_fluent_csv(self.path,self.manifest)[1]),5)

    def testWrongGeometryRejected(self):
        self.rows[0]['lhead_mm']+=.1;self.verifyInvalid()

    def testWrongMassRejected(self):
        self.rows[0]['mass_kg']+=4.;self.verifyInvalid()

    def testWrongReferenceAngleRejected(self):
        self.rows[0]['alpha_ref_deg']+=.01;self.verifyInvalid()

    def testMissingMachRejected(self):
        self.rows.pop();self.verifyInvalid()

    def testDuplicateMachRejected(self):
        self.rows[-1]=copy.deepcopy(self.rows[0]);self.verifyInvalid()

    def testPartialStatesRejected(self):
        self.rows[0]['complete_five_states']=False;self.verifyInvalid()

    def testFailedStateRejected(self):
        self.rows[0]['DE_p15_status']='FAILED';self.verifyInvalid()

    def testNonfiniteCoefficientRejected(self):
        self.rows[0]['Cm_delta_e_per_rad']='NaN';self.verifyInvalid()

    def testWrongFlowTypeRejected(self):
        self.rows[0]['flow_type']='hypersonic';self.verifyInvalid()

    def testWrongSolverProfileRejected(self):
        self.rows[0]['solver_profile']='other';self.verifyInvalid()

    def testDirectoryMustContainOneModelCSV(self):
        self.write();self.assertEqual(knee.validated_fluent_csv(self.path.parent,self.manifest)[0],self.path)
        (self.path.parent/'other_model_coefficients.csv').write_bytes(self.path.read_bytes())
        with self.assertRaises(ValueError):knee.validated_fluent_csv(self.path.parent,self.manifest)

    def write_detail(self):
        rows=[]
        for row in self.rows:
            for state in knee.STATES:
                rows.append(dict(case_id=f"Knee_{row['mach']}_{state}",mach=row['mach'],state=state,
                    geometry_id=61,status=row[state+'_status'],max_coefficient_range=0.00016,
                    max_scaled_residual=0.001,min_courant=5.,max_courant=5.))
        rows[1].update(max_coefficient_range=902.34,max_scaled_residual=1.0045,min_courant=.007487)
        path=self.path.with_name(self.path.name.replace('_model_coefficients.csv','_coefficients.csv'))
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return path,rows

    def testCompanionConvergenceWarningsRetainDiagnostics(self):
        for row in self.rows:
            for state in knee.STATES:row[state+'_status']='MONITOR_CONVERGED'
        self.rows[0]['ALPHA_p5_status']='ITERATION_LIMIT_SAVED'
        self.rows[1]['ALPHA_p5_status']='ITERATION_LIMIT_SAVED'
        self.write();self.write_detail();validation={}
        knee.validated_fluent_csv(self.path,self.manifest,validation)
        self.assertEqual(validation['status'],'PASS_WITH_CONVERGENCE_WARNINGS')
        self.assertEqual(validation['monitor_converged'],23)
        self.assertEqual(validation['iteration_limit_saved'],2)
        self.assertEqual(validation['detail_case_count'],25)
        warnings=validation['convergence_warnings'];self.assertEqual(len(warnings),2)
        self.assertEqual(warnings[0]['max_coefficient_range'],902.34)
        self.assertEqual(warnings[0]['max_scaled_residual'],1.0045)
        self.assertEqual(warnings[0]['min_courant'],.007487)

    def testMissingCompanionDoesNotHideSavedStatuses(self):
        self.write();validation={}
        knee.validated_fluent_csv(self.path,self.manifest,validation)
        self.assertEqual(len(validation['convergence_warnings']),25)
        self.assertEqual(validation['companion_detail_status'],'NOT_PRESENT')

    def testCompanionStatusMismatchRejected(self):
        self.write();path,_=self.write_detail()
        path.write_text(path.read_text(encoding='utf-8-sig').replace('ITERATION_LIMIT_SAVED','MONITOR_CONVERGED',1),encoding='utf-8-sig')
        with self.assertRaisesRegex(ValueError,'状态'):knee.validated_fluent_csv(self.path,self.manifest)

    def testIncompleteCompanionRejected(self):
        self.write();path,_=self.write_detail()
        lines=path.read_text(encoding='utf-8-sig').splitlines();path.write_text('\n'.join(lines[:-1]),encoding='utf-8-sig')
        with self.assertRaises(ValueError):knee.validated_fluent_csv(self.path,self.manifest)

    def manual_fixture(self):
        self.write();detail_path,details=self.write_detail()
        case=dict(self.manifest['cases'][0],case_id=details[1]['case_id'],state='ALPHA_p5',
                  q_pa=2.,sref_m2=3.,bref_m=7.,cref_m=5.)
        self.manifest['cases'].append(case)
        scales=(6.,6.,6.,42.,30.,42.)
        loads=('FX_FRD_N','FY_FRD_N','FZ_FRD_N','MX_FRD_Nm','MY_FRD_Nm','MZ_FRD_Nm')
        for row in details:
            row.update(iteration=1000,**dict.fromkeys(loads,0.))
        final=tuple(1000*1e-8*(i+1)*scale for i,scale in enumerate(scales))
        details[1].update(zip(loads,final))
        with detail_path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
        monitor=Path(self.temp.name)/'manual forces.out'
        header='("Iteration" "my-frd" "fx-frd" "fy-frd" "fz-frd" "mx-frd" "mz-frd")\n'
        lines=[]
        for step in range(1,1001):
            values=tuple(step*1e-8*(i+1)*scale for i,scale in enumerate(scales))
            lines.append(' '.join(map(str,(step,values[4],*values[:4],values[5]))))
        monitor.write_text(header+'\n'.join(lines)+'\n',encoding='utf-8')
        return case['case_id']+'='+str(monitor),monitor,detail_path,final

    def testManualMonitorEvidenceUsesHeaderScalesAndRetainsOriginalDiagnostics(self):
        item,monitor,_,final=self.manual_fixture();validation={}
        knee.validated_fluent_csv(self.path,self.manifest,validation,[item])
        evidence=validation['manual_monitor_evidence'][0]
        self.assertEqual(validation['status'],'PASS_WITH_CONVERGENCE_WARNINGS')
        self.assertEqual(evidence['iteration'],1000)
        self.assertTrue(evidence['continuous_iterations_1_to_csv'])
        self.assertTrue(evidence['last_step_matches_csv'])
        self.assertTrue(evidence['window_200_pass'])
        self.assertEqual(list(evidence['last_step_loads'].values()),list(final))
        for i,component in enumerate(('CX','CY','CZ','Cl','Cm','Cn')):
            self.assertAlmostEqual(evidence['coefficient_ranges_last_200'][component],199e-8*(i+1),places=15)
            self.assertAlmostEqual(evidence['last_minus_mean_200_coefficients'][component],99.5e-8*(i+1),places=15)
        self.assertAlmostEqual(evidence['max_coefficient_range_last_1000'],999e-8*6,places=15)
        self.assertEqual(evidence['original_status'],'ITERATION_LIMIT_SAVED')
        self.assertEqual(float(evidence['original_diagnostics']['max_coefficient_range']),902.34)
        self.assertEqual(validation['convergence_warnings'][1]['max_coefficient_range'],902.34)
        self.assertIn('不做残差数值推断',evidence['residual_note'])
        with patch.object(knee,'OUTPUT',Path(self.temp.name)),patch.object(knee,'evaluate') as evaluate:
            self.assertEqual(knee.main(['--stage','evaluate','--fluent-coefficients',str(self.path),
                                       '--manual-monitor-evidence',item]),0)
        evaluate.assert_called_once_with(False,self.path,None,[item])

    def testManualMonitorMomentMismatchIsRejected(self):
        item,monitor,_,_=self.manual_fixture()
        lines=monitor.read_text(encoding='utf-8').splitlines()
        last=lines[-1].split();last[1]=str(float(last[1])+1.)
        lines[-1]=' '.join(last);monitor.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'六分量力/力矩与伴随CSV不一致'):
            knee.validated_fluent_csv(self.path,self.manifest,{},[item])

    def testManualMonitorInvalidIterationsAndNonfiniteValuesAreRejected(self):
        item,monitor,_,_=self.manual_fixture()
        text=monitor.read_text(encoding='utf-8');lines=text.splitlines()
        last=lines[-1].split()
        for modified in ('\n'.join(lines[:500]+lines[501:])+'\n',
                         '\n'.join(lines[:-1])+'\n',
                         '\n'.join([*lines[:-1],' '.join([last[0],'NaN',*last[2:]])])+'\n'):
            with self.subTest(modified=modified[-100:]):
                monitor.write_text(modified,encoding='utf-8')
                with self.assertRaises(ValueError):knee.validated_fluent_csv(self.path,self.manifest,{},[item])

    def testManualMonitorMalformedDuplicateAndUnknownCasesAreRejected(self):
        item,_,detail,_=self.manual_fixture()
        for evidence in (['missing_separator'],[item,item],['unknown='+str(detail)]):
            with self.subTest(evidence=evidence),self.assertRaises(ValueError):
                knee.validated_fluent_csv(self.path,self.manifest,{},evidence)
        detail.unlink()
        with self.assertRaisesRegex(ValueError,'25例伴随CSV'):
            knee.validated_fluent_csv(self.path,self.manifest,{},[item])


class CandidateRefreshTests(unittest.TestCase):
    def testNewRepresentativeIsIndependentOfNativeGeometry(self):
        with TemporaryDirectory(dir=PROJECT/'tests') as folder:
            root=Path(folder);out=root/'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis';out.mkdir(parents=True)
            path=out/'best_designs.csv';x=[-480.,25.,-310.,8.1]
            with path.open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['case_id','Lhead_mm','Hbody_mm','Wbody_mm','x_ns_m'])
                writer.writerow(['NSGA2 (Knee)',*x])
            mat=dict(models=[None]*87,representatives=[dict(name=object(),x=x)])
            with patch.object(knee,'PROJECT',root),patch('scipy.io.loadmat',return_value=mat):
                actual=knee.check_candidate()
            self.assertEqual(actual['parameters_mm'],list(knee.PARAMETERS))
            self.assertEqual(actual['optimized_x'],x)
            self.assertEqual(actual['x_ns_m'],[*knee.XNS,8.1])


class Stage2BReportTests(unittest.TestCase):
    def checkReportAndSummary(self,frozen):
        with TemporaryDirectory(dir=PROJECT/'tests') as folder:
            root=Path(folder);out=root/'output';data=out/'results_analysis';data.mkdir(parents=True)
            validation=root/'validation';fluent=root/'fluent'
            knee.write_json(validation/'Zero/structure/results_analysis/mass_properties.json',dict(
                status='PASS',mass_kg=31535.,native_surface_mapping_max_error_m=1e-11,cg_m=[17.,0.,.3]))
            knee.write_json(data/'matlab_evaluation_summary.json',dict(status='STAGE2B_HIGH_FIDELITY_REPLAY_COMPLETE',
                Fluent_status='IMPORTED_COMPLETE_FIVE_STATE_SETS',
                freeze_status='FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA' if frozen else 'NOT_FROZEN',R1_trials=150,
                x_ns_m=[*knee.XNS,8.1],optimized_x=[-480.,25.,-310.,8.1]))
            imported=dict(status='PASS_WITH_CONVERGENCE_WARNINGS',monitor_converged=23,iteration_limit_saved=2,
                companion_detail_status='CHECKED_25_CASES',convergence_warnings=[dict(case_id='MA37B_Fluent_61_Ma0p6_ALPHA_p5',
                    status='ITERATION_LIMIT_SAVED',max_coefficient_range=902.34,max_scaled_residual=1.0045,
                    min_courant=.007487,max_courant=.01)])
            if frozen:
                knee.write_json(data/'x_b_star.json',dict(status='ADOPTED_DISCRETE_BASELINE',candidate='NSGA2_Knee_native_geometry',
                    parameters_mm=list(knee.PARAMETERS),mass_struct_kg=31535.,mass_ns_kg=4000.,x_ns_m=7.35,
                    conditions=[dict(height_km=h,mach=ma,load_factor=nz) for ma,h,nz in knee.FLIGHTS],
                    structure='mass.json',fluent_coefficients='native.csv',
                    criteria='Inherited criteria',coefficient_error_acceptance='NO_ADDITIONAL_ERROR_THRESHOLD_SPECIFIED'))
                imported['manual_monitor_evidence']=[dict(case_id='MA37B_Fluent_61_Ma0p6_ALPHA_p5',path=str(data/'manual.out'),
                    provenance='服务器手动关闭FMG重算，并经 --extract-only 提取',iteration=2000,
                    max_coefficient_range_last_200=1.36e-5,max_coefficient_range_last_1000=3e-5,window_200_pass=True,
                    coefficient_ranges_last_200=dict.fromkeys(('CX','CY','CZ','Cl','Cm','Cn'),1.36e-5),
                    last_minus_mean_200_coefficients=dict.fromkeys(('CX','CY','CZ','Cl','Cm','Cn'),1e-6),
                    legacy_diagnostics_note='旧FMG脚本case_result.json残留',residual_note='手动运行未生成脚本残差日志，不做残差数值推断')]
            knee.write_json(data/'fluent_import_validation.json',imported)
            knee.write_json(data/'verification.json',dict(status='TASK_CHECKS_PASS_REPOSITORY_PYTHON_FAIL'))
            def write(name,rows):
                with (data/name).open('w',encoding='utf-8-sig',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            write('optimization_geometry_shift.csv',[dict(quantity=k,native_geometry_old_design=1.,NSGA2_Knee_new=2.,new_minus_old=1.)
                for k in ('Lhead_mm','Hbody_mm','Wbody_mm','x_ns_m')])
            write('optimization_prediction_comparison.csv',[dict(case_id=k,x_ns_m=8.1,K_A=1.,max_abs_load_elevator_deg=15.,constraint_violation=0.,valid=True)
                for k in ('Native_geometry_old_xns','Native_geometry_new_xns','NSGA2_Knee_new')])
            write('aero_Fluent_validation.csv',[dict(Mach=ma,coefficient=c,native_Fluent=1.,multifidelity_corrected=1.1,
                kriging_common_reference=1.2,corrected_minus_Fluent=.1,kriging_minus_Fluent=.2) for ma,_,_ in knee.FLIGHTS for c in knee.COEFFICIENTS])
            write('sixdof_R1_by_condition.csv',[dict(source='Native_Fluent_exact_structure',x_ns_m=8.1,Mach=ma,LD=2.,
                load_elevator_deg=15.,J_Ck=.9,sigma_max_per_s=-.01,GM_e_db=8.,GM_a_db=8.,GM_T_db=8.,
                PM_e_deg=60.,PM_a_deg=60.,PM_T_deg=60.,no_saturation=True,bounded=True) for ma,_,_ in knee.FLIGHTS])
            write('sixdof_R1_group_comparison.csv',[dict(source='Native_Fluent_exact_structure',x_ns_m=8.1,K_A=1.,
                max_abs_load_elevator_deg=15.,J_C=.9,max_sigma_per_s=-.01,min_GM_db=8.,min_PM_deg=60.,all_existing_criteria_pass=True)])
            with patch.object(knee,'OUTPUT',out),patch.object(knee,'VALIDATION',validation),patch.object(knee,'FLUENT',fluent):
                result=knee.write_stage_report('evaluate')
            report=(data/'knee_stage2b_freeze_report.md').read_text(encoding='utf8')
            self.assertEqual(result['stage2b'],'STAGE2B_VALIDATED_WITH_KNEE_NATIVE_FLUENT')
            self.assertEqual(result['freeze_status'],'FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA' if frozen else 'NOT_FROZEN')
            self.assertEqual(result['verification']['native_acceptance']['remote_fluent_process'],'NOT_QUERIED_LOCAL_ONLY')
            self.assertIn('23 MONITOR_CONVERGED / 2 ITERATION_LIMIT_SAVED',report)
            self.assertIn('902.34',report);self.assertIn('0.007487',report)
            self.assertEqual(report.count('| CX0 |'),5)
            self.assertNotIn('等待25例回传',report);self.assertNotIn('阶段2A',report)
            self.assertFalse((validation/'任务说明.txt').exists())
            if frozen:
                for name in ('任务说明.txt','results_analysis/文件说明.txt'):
                    text=(out/name).read_text(encoding='utf-8')
                    self.assertIn('FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA',text)
                    self.assertIn('manual.out',text);self.assertIn('x_b_star.json',text)
                self.assertEqual(result['x_b_star']['x_ns_m'],7.35)
                self.assertIn('文件记录的x_ns_m：7.35 m',(data/'文件说明.txt').read_text(encoding='utf-8'))
                self.assertIn('x_ns = 7.35 m',report)
                self.assertIn('ADOPTED_DISCRETE_BASELINE',report)
                self.assertIn('1.36e-05',report)
                self.assertIn('未生成脚本残差日志',report)
                self.assertNotIn('NOT_FROZEN',report)
                self.assertNotIn('建议冻结前优先',report)
                self.assertNotIn('未冻结状态',report)
            else:
                self.assertIn('本轮未生成x_b_star.json',report)
                self.assertIn('本轮freeze_status=NOT_FROZEN',report)

    def testReportAndSummaryUseCompletedNativeStage(self):
        self.checkReportAndSummary(False)

    def testFrozenReportSummaryAndFileDescriptionsUseAdoptedBaseline(self):
        self.checkReportAndSummary(True)


class PackageAndCLITests(unittest.TestCase):
    def testRunnerChangesOnlyProjectAndMeshParent(self):
        source=(PROJECT/'DOE_Calcu_process/ma37b_fluent_multimach.py').read_text(encoding='utf-8')
        actual=knee.adapt_fluent_runner(source)
        restored=actual.replace('PROJECT = "MA37B_Base_Knee_Fluent_5Mach_5states"','PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"')
        restored=restored.replace('Path("MA37B_Base_Knee")','Path(f"MA37B_DOE_Base_New_{case[\'geometry_id\']}")')
        self.assertEqual(source,restored)
        compile(actual,'run_fluent_batch.py','exec')

    def testRunnerDriftRejected(self):
        with self.assertRaises(ValueError):knee.adapt_fluent_runner('unrelated source')

    def testMeshTraversalStillRejected(self):
        source=(PROJECT/'DOE_Calcu_process/ma37b_fluent_multimach.py').read_text(encoding='utf-8')
        namespace={'__file__':str(knee.FLUENT/'run_fluent_batch.py'),'__name__':'isolated_knee_runner'}
        exec(compile(knee.adapt_fluent_runner(source),'runner','exec'),namespace)
        case=dict(case_id='test',state='REF',geometry_id=61,mesh='../outside.cas')
        with self.assertRaises(ValueError):namespace['mesh_path'](case)

    def testFreezeRequiresExplicitPositionAndFluent(self):
        for args in (['evaluate','--freeze'],['evaluate','--freeze-xns','7.35'],['zero','--fluent-coefficients','x.csv']):
            with self.subTest(args=args),self.assertRaises(SystemExit):knee.main(args)

    def testManualMonitorEvidenceRequiresEvaluateAndFluent(self):
        for args in (['check','--manual-monitor-evidence','case=file.out'],
                     ['evaluate','--manual-monitor-evidence','case=file.out'],
                     ['evaluate','--stage','evaluate']):
            with self.subTest(args=args),self.assertRaises(SystemExit):knee.main(args)

    def testCheckIsReadOnly(self):
        with patch.object(knee,'check_candidate',return_value={'verified':True}),patch.object(knee.Path,'mkdir') as mkdir:
            self.assertEqual(knee.main(['check']),0)
            mkdir.assert_not_called()


class StructureIdentityTests(unittest.TestCase):
    def testMappedCoordinatesPreserveTopologyAndMaterial(self):
        from pyNastran.bdf.bdf import BDF
        with TemporaryDirectory(dir=PROJECT/'tests') as folder:
            source=Path(folder)/'source.bdf';target=Path(folder)/'target.bdf'
            model=BDF(debug=False)
            for nid,xyz in enumerate(([0.,0.,0.],[1.,0.,0.],[0.,1.,0.]),1):model.add_grid(nid,xyz)
            model.add_mat1(1,70e9,None,.3,rho=2700.)
            model.add_pshell(10,mid1=1,t=.01)
            model.add_ctria3(100,10,[1,2,3])
            model.write_bdf(str(source),size=16)
            model.nodes[1].xyz[0]=.2
            model.write_bdf(str(target),size=16)
            self.assertEqual(knee.verify_structure_identity(source,target)['status'],'PASS')
            model.properties[10].t=.02
            model.write_bdf(str(target),size=16)
            with self.assertRaises(ValueError):knee.verify_structure_identity(source,target)


if __name__=='__main__':unittest.main()
