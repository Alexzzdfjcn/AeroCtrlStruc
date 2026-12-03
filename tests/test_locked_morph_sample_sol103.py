import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from Nastran.locked_morph_dual import dump
from Nastran.locked_morph_results import native_job
from Nastran.locked_morph_sample_sol103 import run


class LockedSampleSol103Tests(unittest.TestCase):
    def test_unvalidated_mapping_stops_before_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory);dump(case/'results_analysis/analysis_summary.json',{})
            with patch('Nastran.locked_morph_sample_sol103.native_job') as native:
                with self.assertRaisesRegex(ValueError,'mapping/reference-mass'):run({'output_dir':case},None,run_requested=True)
                native.assert_not_called()

    def test_changed_prepared_input_requires_revalidation(self):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory);(case/'main_sol103.bdf').write_text('changed input')
            dump(case/'results_analysis/analysis_summary.json',dict(hardware_protection={'status':'PASS'},mass_check={'status':'PASS'},containment={'input_mtime_ns':0}))
            with patch('Nastran.locked_morph_sample_sol103.native_job') as native:
                with self.assertRaisesRegex(ValueError,'changed after validation'):run({'output_dir':case},None,run_requested=True)
                native.assert_not_called()

    def test_default_postprocessing_does_not_submit_missing_native(self):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory);p=case/'main_sol103.bdf';p.write_text('prepared input')
            dump(case/'results_analysis/analysis_summary.json',dict(hardware_protection={'status':'PASS'},mass_check={'status':'PASS','mass_properties':{}},containment={'input_mtime_ns':p.stat().st_mtime_ns}))
            with patch('Nastran.locked_morph_results.run_nastran') as solver:
                with self.assertRaisesRegex(ValueError,'postprocessing cannot submit'):run({'output_dir':case},None,run_requested=False)
                solver.assert_not_called()

    def test_native_scratch_accepts_independent_target_name(self):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory)/'MA37_locked_morph_41';case.mkdir();(case/'main_sol103.bdf').write_text('prepared input')
            dump(case/'results_analysis/analysis_summary.json',dict(solver_calls=0));captured={}
            config=SimpleNamespace(nastran_command_args=['memory=16gb','smp=8','sysfield=mapio=no,report=yes,timing=yes'])
            def stub(path,cfg,**kwargs):
                captured['args']=cfg.nastran_command_args
                (path/'main_sol103.f06').write_text('END OF JOB');(path/'main_sol103.log').write_text('Analysis complete 0')
                return SimpleNamespace(returncode=0,timed_out=False,has_fatal=False,elapsed_seconds=0.)
            with patch('Nastran.locked_morph_results.fresh_native',return_value=False),patch('Nastran.locked_morph_results.run_nastran',side_effect=stub):
                result=native_job(case,config,103,run_requested=True)
            self.assertEqual(result['status'],'NORMAL_END')
            self.assertIn('sdir=D:/SCRATCH/MA37_locked_dual/MA37_locked_morph_41_103',captured['args'])
            self.assertIn('memory=16gb',captured['args']);self.assertIn('smp=8',captured['args'])
            self.assertEqual(json.loads((case/'results_analysis/analysis_summary.json').read_text())['solver_calls'],1)


if __name__=='__main__':unittest.main()
