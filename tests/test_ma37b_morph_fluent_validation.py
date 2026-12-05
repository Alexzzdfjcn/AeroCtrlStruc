import csv
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'DOE_Calcu_process'))
import prepare_ma37b_morph_fluent_validation as prep
import ma37b_fluent_multimach as runner
import ma37b_fluent_validation_sequence as sequence


class ValidationPackageTests(unittest.TestCase):
    def plan(self):
        atmosphere, alpha = {}, {}
        for mach, height, nz in ((.6,5,1), (1.4,13,1), (4.,29,1), (8.,44,.89), (12.,52,.75)):
            atmosphere[mach] = dict(height_km=height, load_factor=nz,
                flow_type='subsonic' if mach < 1 else 'supersonic' if mach < 2 else 'hypersonic',
                temperature_k=250., pressure_pa=1000., density_kg_m3=.01, sound_speed_m_s=300.,
                velocity_m_s=300.*mach, q_pa=1000.)
        for sid in prep.NAMES:
            alpha[sid] = [dict(mach=m, height_km=a['height_km'], load_factor=a['load_factor'],
                              mass_kg=31535.26710577486, alpha_deg=3.+sid/10.+m,
                              sref=80., cref=8., bref=15., cg_m=[17.+sid/100.,0.,.4])
                          for m,a in atmosphere.items()]
        return prep.build_plan(alpha, atmosphere)

    def test_exact_scope_and_both_deflection_signs(self):
        cases, geometries = self.plan()
        self.assertEqual(len(cases), 28)
        self.assertEqual([sum(c['batch']==b for c in cases) for b in (0,1,2)], [1,12,15])
        self.assertEqual(len(geometries), 10)
        self.assertEqual(sum(c['state']=='DE_m15' for c in cases), 7)
        self.assertEqual(len({c['case_id'] for c in cases}), 28)
        for c in cases:
            self.assertAlmostEqual(sum(x*x for x in c['flow_direction_basic']), 1.)
            self.assertEqual(c['left_aileron_deg'], -c['right_aileron_deg'])
            self.assertEqual(c['delta_e_deg'], -15. if c['state']=='DE_m15' else 15. if c['state']=='DE_p15' else 0.)

    def test_portable_runner_keeps_path_guard_and_fmg_journal(self):
        cases,_ = self.plan()
        source = prep.portable_runner((ROOT/'DOE_Calcu_process/ma37b_fluent_multimach.py').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as directory:
            namespace = dict(__file__=str(Path(directory)/'run_fluent_batch.py'), __name__='portable_fixture')
            exec(compile(source, namespace['__file__'], 'exec'), namespace)
            for c in cases:
                self.assertEqual(namespace['mesh_path'](c), Path(directory)/c['mesh'])
            bad = dict(cases[1], mesh='../elsewhere.cas')
            with self.assertRaises(ValueError):
                namespace['mesh_path'](bad)
            with self.assertRaises(ValueError):
                prep.portable_runner(source)
        template = (ROOT/'DOE_Calcu_process/ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8')
        settings = dict(iterations=3000, check_every=50, tui_version='24.1')
        for fmg in ('on','off'):
            text = runner.make_journal(cases[1], dict(settings,fmg=fmg), template, 'off')
            self.assertNotIn('@FMG_ENABLED@', text)
            for key in ('fmg-init/enable?', 'cpld/sol-steering/use-fmg?', 'cpld/sol-steering/fmg-init-needed?'):
                self.assertIn(f"({key} . {'#t' if fmg=='on' else '#f'})", text)
            self.assertIn('/solve/initialize/hyb-initialization', text)
            self.assertIn('/solve/iterate 3000', text)

    def test_negative_slope_does_not_replace_positive_or_require_sixth_state(self):
        cases,_ = self.plan()
        cases = [c for c in cases if c['geometry_id']==1 and c['mach']==8.]
        def collected(c):
            de = math.radians(c['delta_e_deg'])
            return dict(status='MONITOR_CONVERGED', settings={'solver_profile':'fixture'},
                        CX=.1+.2*de, CY=0., CZ=-.3-.4*de, Cl=0., Cm=.02+.5*de, Cn=0.)
        with tempfile.TemporaryDirectory() as directory, patch.object(runner,'ROOT',Path(directory)), \
             patch.object(runner,'mesh_path',side_effect=lambda c:Path(directory)/c['mesh']), \
             patch.object(runner,'collect',side_effect=collected):
            runner.export_results(cases, set(), 0)
            model = next((Path(directory)/'results_analysis').glob('*model_coefficients.csv'))
            row = list(csv.DictReader(model.read_text(encoding='utf-8-sig').splitlines()))[0]
            self.assertEqual(row['complete_five_states'], 'True')
            self.assertAlmostEqual(float(row['Cm_delta_e_per_rad']), .5)
            self.assertAlmostEqual(float(row['Cm_delta_e_negative_per_rad']), .5)
            def differing_negative(c):
                r=collected(c)
                if c['state']=='DE_m15':
                    r['settings']={'solver_profile':'fixture_no_fmg'}
                return r
            with patch.object(runner,'collect',side_effect=differing_negative):
                runner.export_results(cases,set(),0)
            row = list(csv.DictReader(model.read_text(encoding='utf-8-sig').splitlines()))[0]
            self.assertEqual(row['complete_five_states'], 'True')
            self.assertEqual(row['Cm_delta_e_negative_per_rad'], '')

    def test_no_fmg_requires_native_disabled_marker_and_keeps_cfl_guard(self):
        log='MA37B_STEERING_READY supersonic\nMA37B_FMG_ENABLED #f\nMA37B_CFL 50 5\nMA37B_CFL 100 5\n'
        self.assertEqual(runner.check_cfl_history(log,100,50,fmg=False),(5.,5.))
        for bad in (log.replace('MA37B_FMG_ENABLED #f',''),
                    log+'FMG: Finished work on level = 1\n', log.replace('MA37B_CFL 50 5\n','')):
            with self.assertRaises(ValueError):
                runner.check_cfl_history(bad,100,50,fmg=False)
        with self.assertRaises(ValueError):
            runner.check_cfl_history(log,100,50)

    def test_retry_only_unconverged_and_only_once(self):
        for status in ('ITERATION_LIMIT_SAVED','SAVED_MONITOR_INVALID'):
            self.assertTrue(sequence.retry_candidate(dict(status=status)))
            self.assertFalse(sequence.retry_candidate(dict(status=status,settings={'fmg':'off'})))
        self.assertTrue(sequence.retry_candidate(dict(status='FAILED',message='floating point exception')))
        for status, message in (('MONITOR_CONVERGED',''),('UNVERIFIED_EXISTING',''),
                                ('FAILED','missing mesh'),('FAILED','license checkout failed')):
            self.assertFalse(sequence.retry_candidate(dict(status=status,message=message)))

    def test_retry_runs_after_every_first_pass(self):
        cases,_=self.plan()
        calls,records=[],{}
        issue=cases[0]['case_id']
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            (out/'results_analysis').mkdir()
            (out/'results_analysis/analysis_summary.json').write_text('{}',encoding='utf-8')
            def fake_main(options):
                selected=[options[i+1] for i,v in enumerate(options) if v=='--case']
                retry='--rerun' in options
                calls.append((selected,retry,options[options.index('--fmg')+1]))
                for cid in selected:
                    if retry:
                        records[cid]=dict(status='MONITOR_CONVERGED',settings={'fmg':'off'})
                    elif cid not in records:
                        records[cid]=dict(status='ITERATION_LIMIT_SAVED' if cid==issue else 'MONITOR_CONVERGED')
                return 0
            fake=SimpleNamespace(MANIFEST='cases_manifest.json',
                read_json=lambda p: {'cases':cases} if p.name=='cases_manifest.json' else json.loads(p.read_text(encoding='utf-8')),
                write_json=runner.write_json,main=fake_main,collect=lambda c:records[c['case_id']],
                case_directory=lambda c:out/c['mesh'])
            lock=SimpleNamespace(flock=lambda *args:None,LOCK_EX=1,LOCK_NB=2)
            with patch.object(sequence,'ROOT',out),patch.object(sequence.sys,'platform','linux'), \
                 patch.dict(sys.modules,{'run_fluent_batch':fake,'fcntl':lock}):
                self.assertEqual(sequence.main([]),0)
                self.assertEqual([len(c[0]) for c in calls],[1,12,15,1])
                self.assertEqual([c[1:] for c in calls],[(False,'on')]*3+[(True,'off')])
                self.assertEqual(calls[-1][0],[issue])
                calls.clear()
                self.assertEqual(sequence.main([]),0)
                self.assertEqual(len(calls),3)


if __name__ == '__main__':
    unittest.main()
