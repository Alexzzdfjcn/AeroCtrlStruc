"""Ma4侧滑独立重算的离线契约；不调用Fluent或网络。"""
import contextlib
import io
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from DOE_Calcu_process import run_ma37b_ma4_beta_stability as t
from DOE_Calcu_process import run_ma37b_rt_morph_doe_61 as m


class StabilityRetry(unittest.TestCase):
    def setUp(self):
        self.b=t.load_batch(m.FLUENT)
        self.case=next(c for c in self.b.read_json(m.FLUENT/'cases_manifest.json')['cases'] if c['case_id']==t.CASES[0])
        self.settings=dict(iterations=3000,min_iterations=1300,window=200,tol=1e-4,check_every=50,tui_version='24.1',fmg='off',trial_cfl_max=12.)
        self.template=(m.FLUENT/self.b.TEMPLATE).read_text(encoding='utf-8')

    def test_journal_has_exact_stages_gui_six_plots_and_no_old_smoothing(self):
        for profile,sequence in (('staged',[150,150,200,2500]),('conservative',[150,150,200,500,2000])):
            text=t.make_journal(self.b,self.case,self.settings,self.template,profile,False)
            self.assertEqual([int(x) for x in re.findall(r'^/solve/iterate (\d+)$',text,re.M)],sequence)
            self.assertEqual(sum(sequence),3000)
            self.assertNotIn('/mesh/smooth-mesh',text)
            self.assertIn('/solve/set/gradient-scheme no yes',text)
            self.assertIn('/solve/set/warped-face-gradient-correction/enable? yes no',text)
            self.assertIn('/solve/monitors/residual/plot? yes',text)
            self.assertEqual(text.count('/solve/report-plots/add '),6)
            self.assertNotIn('MA37B_CFL ',text)
            self.assertIn('MA37B_RP_CFL ',text)
            self.assertIn('(ti-get-courant-number)',text)
            self.assertIn('MA37B_FMG_ENABLED #f',text)
            self.assertNotIn('@',text)
            self.assertIn('/solve/set/discretization-scheme/nut 1',text)
            self.assertIn('checkpoint/exit-filename',text)
            self.assertIn('MA37B_SAVE_DONE',text)

    def test_repaired_mesh_is_not_scaled_twice(self):
        text=t.make_journal(self.b,self.case,self.settings,self.template,'staged',True)
        self.assertNotIn('/mesh/scale',text)
        raw=t.make_journal(self.b,self.case,self.settings,self.template,'staged',False)
        self.assertEqual(raw.count('/mesh/scale 0.001 0.001 0.001'),1)

    def test_mesh_repair_requires_quality_gain_without_any_volume_loss(self):
        before=dict(minimum_volume_m3=2.8e-6,minimum_orthogonal_quality=5.6e-5)
        self.assertTrue(t.repair_accepted(before,dict(minimum_volume_m3=2.8e-6,minimum_orthogonal_quality=1e-3)))
        self.assertFalse(t.repair_accepted(before,dict(minimum_volume_m3=2.79e-6,minimum_orthogonal_quality=1e-3)))
        self.assertFalse(t.repair_accepted(before,dict(minimum_volume_m3=3e-6,minimum_orthogonal_quality=5.6e-5)))
        text='MA37B_MESH_BEFORE_BEGIN\n minimum volume (m3): 2.8e-6\nMinimum Orthogonal Quality = 5.6e-5\nMA37B_MESH_BEFORE_END\n'
        self.assertEqual(t.mesh_measurements(text,'BEFORE'),before)
        with self.assertRaises(ValueError):t.mesh_measurements(text.replace('2.8e-6','-1'),'BEFORE')

    def test_gradient_readback_uses_the_native_setting_not_a_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'case.cas'
            p.write_bytes(b'(recon/cell-lsq? #t)\n(recon/node-lsq? #f)\n')
            self.assertTrue(t.lsq_readback(p))
            p.write_bytes(b'(recon/cell-lsq? #f)\n(recon/node-lsq? #f)\n')
            self.assertFalse(t.lsq_readback(p))

    def test_native_cfl_never_uses_the_constant_rp_diagnostic(self):
        text='MA37B_RP_CFL 1000 5\nSolution steering: Outer iteration loop Courant number is increased to 12.0\n'
        self.assertEqual(t.native_cfl(text),[12.])
        self.assertEqual(t.native_cfl('MA37B_RP_CFL 1000 5\n'),[])
        self.assertEqual(t.native_cfl('MA37B_ACTUAL_CFL 1000 Courant number : 3.5\n'),[3.5])
        self.assertEqual(t.native_cfl('(display "MA37B_ACTUAL_CFL 1000 Courant number : 3.5")\n'),[])

    def fixture(self):
        rows=[(i,(1.,2.,3.,4.,5.,6.)) for i in range(1101,1301)]
        text='MA37B_WARMUP_DONE 500\nMA37B_FINAL_ORDER_BEGIN 500\nSolution steering: Courant number is increased to 12.0\n'
        text+=''.join('MA37B_ACTUAL_CFL %d Courant number : 12\n'%i for i in range(50,1301,50))
        text+=''.join('%d 1e-6 1e-6 1e-6 1e-6 1e-6 1e-6 0:01\n'%i for i in range(1101,1301))
        return text,rows

    def test_acceptance_requires_all_four_gates(self):
        text,rows=self.fixture()
        self.assertTrue(t.acceptance(self.b,text,self.case,self.settings,1300,rows)['accepted'])
        for changed in (text.replace('to 12.0','to 13.0'),text.replace('1e-6','1e-3'),text+'Temperature solution-limit 5.000000e+03 triggered divergence prevention in 1 cells\n',text+'turbulent viscosity limited to viscosity ratio of 1.000000e+05 in 10 cells\n',text+'Divergence detected - temporarily reducing Courant number to 1\n'):
            self.assertFalse(t.acceptance(self.b,changed,self.case,self.settings,1300,rows)['accepted'])
        moved=rows[:-1]+[(1300,(1e12,2.,3.,4.,5.,6.))]
        self.assertFalse(t.acceptance(self.b,text,self.case,self.settings,1300,moved)['accepted'])
        self.assertFalse(t.acceptance(self.b,text,self.case,self.settings,1299,rows[:-1])['accepted'])
        self.assertFalse(t.acceptance(self.b,text.replace('MA37B_ACTUAL_CFL 500 Courant number : 12\n',''),self.case,self.settings,1300,rows)['accepted'])

    def test_early_stop_hook_matches_the_actual_shared_runner(self):
        gate=lambda *_args:False
        t.install_early_stop(self.b,gate)
        self.assertIs(self.b.trial_ready,gate)
        self.assertIn('trial_ready',self.b.run_solver.__code__.co_names)
        with patch.object(t.inspect,'getsource',return_value='def other(): pass'):
            with self.assertRaisesRegex(ValueError,'接口已变化'):t.install_early_stop(self.b,gate)

    def test_dry_check_has_no_solver_or_writes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(t,'ROOT',Path(tmp)),patch.object(t,'SOURCE_ROOT',m.FLUENT),patch.object(t,'load_batch',return_value=self.b),patch.object(t.subprocess,'run',side_effect=AssertionError('solver forbidden')),contextlib.redirect_stdout(io.StringIO()):
            self.b.write_json(Path(tmp)/'cases_manifest.json',dict(cases=[self.case]))
            before={p.name:p.read_bytes() for p in Path(tmp).iterdir()}
            self.assertEqual(t.main(['--case',self.case['case_id']]),0)
            self.assertEqual({p.name:p.read_bytes() for p in Path(tmp).iterdir()},before)
        args=t.parser().parse_args(['--case',t.CASES[1]])
        self.assertEqual(args.profile,'staged');self.assertFalse(args.run)
        self.assertEqual(t.NPROC,88)

    def test_adoption_updates_only_two_cases_and_their_beta_columns(self):
        prefix=m.FLUENT.name+'_Ma0p6_1p4_4_8_12'
        cases=m.csv_rows(m.FLUENT/'results_analysis'/(prefix+'_coefficients.csv'))
        models=m.csv_rows(m.FLUENT/'results_analysis'/(prefix+'_model_coefficients.csv'))
        with tempfile.TemporaryDirectory() as tmp,patch.object(t,'load_batch',return_value=self.b):
            root=Path(tmp);trial=root/'Ma4_BETA_stability_retry';decision=trial/'results_analysis/adopted_results.json'
            self.assertEqual(t.apply_adopted_results(root,{'unchanged':True}),{'unchanged':True})
            decision.parent.mkdir(parents=True)
            self.b.write_json(decision,dict(user_adopted=True,case_ids=list(t.CASES)))
            paths=[]
            for suffix,rows in (('_coefficients.csv',cases),('_model_coefficients.csv',models)):
                path=root/'results_analysis'/(root.name+'_Ma0p6_1p4_4_8_12'+suffix);path.parent.mkdir(exist_ok=True)
                self.b.write_csv(path,list(rows[0]),rows);paths.append(path)
            for cid in t.CASES:
                case=next(c for c in self.b.read_json(m.FLUENT/'cases_manifest.json')['cases'] if c['case_id']==cid)
                work=trial/'staged'/cid
                work.mkdir(parents=True)
                state=dict(case=case,status='SAVED_NOT_ACCEPTED',exit_code=0,iteration=3000,native_format='LEGACY',stop_reason='limit',elapsed_seconds=42.,max_scaled_residual=1e-3,max_coefficient_range=2e-4,settings=dict(solver_profile='trial_no_fmg'))
                self.b.write_json(work/self.b.RESULT,state)
                (work/self.b.REPORT).write_text(' '.join('"'+s+'"' for s in ('iteration',*self.b.REPORTS))+'\n3000 11 22 33 44 55 66\n',encoding='utf-8')
            out=t.apply_adopted_results(root,{})
            after=m.csv_rows(paths[0]);after_models=m.csv_rows(paths[1])
            self.assertEqual({a['case_id'] for a,b in zip(cases,after) if a!=b},set(t.CASES))
            self.assertEqual({(a['geometry_id'],a['mach']) for a,b in zip(models,after_models) if a!=b},{('40','4.0'),('60','4.0')})
            self.assertEqual(len(after),480);self.assertEqual(len(after_models),80)
            for row in after:
                if row['case_id'] in t.CASES:
                    self.assertEqual(float(row['FX_FRD_N']),11.)
                    self.assertEqual(row['status'],'ITERATION_LIMIT_SAVED')
                    self.assertEqual(row['min_courant'],'')
            for old,new in zip(models,after_models):
                for key in old:
                    if key.endswith('_per_rad') and '_beta_' not in key:self.assertEqual(old[key],new[key])
            self.assertTrue(out['adopted_results']['user_adopted'])
            backup=self.b.read_json(decision)['previous_coefficients'];t.apply_adopted_results(root,{})
            self.assertEqual(self.b.read_json(decision)['previous_coefficients'],backup)
            before=[p.read_bytes() for p in paths]
            state['exit_code']=1;self.b.write_json(work/self.b.RESULT,state)
            with self.assertRaisesRegex(ValueError,'尚未正常保存'):t.apply_adopted_results(root,{})
            self.assertEqual([p.read_bytes() for p in paths],before)


if __name__=='__main__':unittest.main()
