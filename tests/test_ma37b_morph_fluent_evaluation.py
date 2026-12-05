import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'DOE_Calcu_process'))
import evaluate_ma37b_morph_fluent_validation as analysis


class FluentImportTests(unittest.TestCase):
    def group(self):
        rows={}
        definitions=[('REF',0,0,0,0),('ALPHA_p5',5,0,0,0),('BETA_p5',0,5,0,0),
                     ('DE_p15',0,0,15,0),('DE_m15',0,0,-15,0),('DA_p10',0,0,0,10)]
        for state,a,b,e,d in definitions:
            row=dict(alpha_deg=a,beta_deg=b,delta_e_deg=e,delta_a_deg=d)
            for j,key in enumerate(analysis.fluent.COMPONENTS):
                row[key]=.1*(j+1)+(j+1)*math.radians(a)+2*(j+1)*math.radians(b) \
                    +(3 if e>=0 else 4)*(j+1)*math.radians(e)+5*(j+1)*math.radians(d)
            rows[state]=row
        return rows

    def test_signed_elevator_step_and_radian_units(self):
        group=self.group()
        pos=analysis.matrix(group);neg=analysis.matrix(group,negative=True)
        np.testing.assert_allclose(pos[[0,2,4],2],[3,9,15])
        np.testing.assert_allclose(neg[[0,2,4],2],[4,12,20])
        np.testing.assert_allclose(pos[:,[0,1,3,4]],neg[:,[0,1,3,4]])
        self.assertEqual(pos[1,0],0.)

    def test_output_cannot_replace_downloaded_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);marker=folder/'analysis_summary.json'
            marker.write_text('source',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'覆盖'):
                analysis.main(['--results-dir',tmp,'--output-dir',tmp])
            self.assertEqual(marker.read_text(encoding='utf-8'),'source')

    def test_zero_difference_step_is_rejected(self):
        group=self.group();group['ALPHA_p5']['alpha_deg']=0
        with self.assertRaisesRegex(ValueError,'步长'):
            analysis.matrix(group)

    def fixture(self,folder):
        results=folder/'results_analysis';results.mkdir()
        case=dict(case_id='fixture',morph_case='M00_ref',mach=1.4,height_km=13.,
            alpha_deg=3.,beta_deg=0.,delta_e_deg=0.,delta_a_deg=0.,q_pa=2.,sref_m2=3.,
            cref_m=5.,bref_m=7.,mass_kg=31535.26710577486,moment_origin_basic_m=[17.,0.,.4])
        (folder/'cases_manifest.json').write_text(json.dumps({'cases':[case]}),encoding='utf-8')
        work=folder/'M00_ref/Zero/H13km_Ma1p4/REF';work.mkdir(parents=True)
        saved=dict(case=case,status='MONITOR_CONVERGED',exit_code=0,iteration=1000,settings={})
        (work/'case_result.json').write_text(json.dumps(saved),encoding='utf-8')
        values=[1.,2.,3.,4.,5.,6.]
        header='"iteration" '+ ' '.join('"'+x+'"' for x in analysis.fluent.REPORTS)
        monitor=header+'\n'+'\n'.join(str(i)+' '+' '.join(map(str,values)) for i in range(1,1001))+'\n'
        (work/'forces_moments.out').write_text(monitor,encoding='utf-8')
        log='MA37B_STEERING_READY supersonic\nFMG: Finished work on level = 1\n'
        log+='\n'.join(f'MA37B_CFL {i} 5' for i in range(50,1001,50))+'\n'
        (work/'fluent.trn').write_text(log,encoding='utf-8')
        row=dict(case,run_directory=str(work.relative_to(folder)),status='MONITOR_CONVERGED',
                 iteration=1000,max_coefficient_range=0.)
        row.update({f'moment_ref_{a}_BASIC_m':v for a,v in zip('XYZ',case['moment_origin_basic_m'])})
        row.update(dict(zip(analysis.fluent.LOADS,values)))
        row.update({k:v/s for k,v,s in zip(analysis.fluent.COMPONENTS,values,analysis.fluent.coeff_scales(case))})
        analysis.write_csv(results/analysis.CSV_NAME,[row])
        return results,work,row

    def test_monitor_and_saved_metadata_are_independently_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            results,_,_=self.fixture(Path(tmp))
            self.assertEqual(len(analysis.verify_returned(results)),1)

    def test_wrong_status_or_moment_origin_is_rejected(self):
        for field,value in [('status','FAILED'),('moment_ref_X_BASIC_m',18.)]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as tmp:
                results,_,row=self.fixture(Path(tmp));row[field]=value
                analysis.write_csv(results/analysis.CSV_NAME,[row])
                with self.assertRaises(ValueError):
                    analysis.verify_returned(results)

    def test_changed_native_load_or_initialization_proof_is_rejected(self):
        for name in ('forces_moments.out','fluent.trn'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                results,work,_=self.fixture(Path(tmp));p=work/name
                old=p.read_text(encoding='utf-8')
                text=old.replace('1000 1.0','1000 10.0') if name.endswith('.out') else old.replace('FMG: Finished work on level = 1','')
                p.write_text(text,encoding='utf-8')
                with self.assertRaises(ValueError):
                    analysis.verify_returned(results)


if __name__=='__main__':
    unittest.main()
