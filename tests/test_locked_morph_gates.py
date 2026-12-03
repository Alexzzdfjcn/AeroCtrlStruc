import json,tempfile,unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Nastran.locked_morph_dual import dump
from Nastran.locked_morph_results import native_job,run_checks

class LockedVerificationGates(unittest.TestCase):
    def invoke(self,root,*,containment='PASS',modal='PASS',stiffness='PASS'):
        dump(root/'results_analysis/analysis_summary.json',dict(cases={'reference_0':{},'mapped_23':{}}))
        for name in ('reference_0','mapped_23','reference_mass_control'):
            case=root/name;dump(case/'results_analysis/analysis_summary.json',dict(status='PREPARED_NOT_RUN',solver_calls=0))
            (case/'main_sol103.bdf').write_text('test input')
        with ExitStack() as stack:
            stack.enter_context(patch('Nastran.locked_morph_results.np.load',return_value={'element_ids':np.array([1]),'mass_kg':np.array([1.])}))
            stack.enter_context(patch('Nastran.locked_morph_results.read_bdf',return_value=object()))
            stack.enter_context(patch('Nastran.locked_morph_results.check_reference_mass'))
            stack.enter_context(patch('Nastran.locked_morph_results.review_reference_mass_warnings',return_value={'status':'REVIEWED'}))
            native=stack.enter_context(patch('Nastran.locked_morph_results.native_job',return_value={'status':'REUSED_NORMAL_NATIVE'}))
            stack.enter_context(patch('Nastran.locked_morph_containment.check_case',return_value={'status':containment}))
            stack.enter_context(patch('Nastran.locked_morph_results.modal_review',return_value={'modal_basis_selection':{'status':modal},'physical_modes':{'status':'PASS'}}))
            prepare=stack.enter_context(patch('Nastran.locked_morph_stiffness.prepare_static',return_value=({'model':object()},{})))
            stack.enter_context(patch('Nastran.locked_morph_stiffness.static_review',return_value={'status':stiffness}))
            stack.enter_context(patch('Nastran.locked_morph_results.prepare_mass_control',return_value=(root/'reference_mass_control',object())))
            stack.enter_context(patch('Nastran.locked_morph_results.review_mass_control',return_value={'status':'NORMAL_NATIVE_CONTROL'}))
            stack.enter_context(patch('Nastran.locked_morph_results.compare_mass_representation',return_value={'status':'PASS'}))
            report=stack.enter_context(patch('Nastran.locked_morph_report.write_report'))
            error=None
            try:result=run_checks({'output_dir':root},SimpleNamespace(),run_requested=False)
            except ValueError as exc:error=str(exc);result=None
            state=json.loads((root/'results_analysis/analysis_summary.json').read_text())
            return result,error,state,native.call_count,prepare.call_count,report.call_count

    def test_complete_pair_reaches_report_with_both_containment_results(self):
        with tempfile.TemporaryDirectory() as directory:
            result,error,state,native,prepare,report=self.invoke(Path(directory))
        self.assertIsNone(error);self.assertEqual(native,5);self.assertEqual(report,1)
        self.assertEqual(result['status'],'NUMERICAL_CHECKS_COMPLETE_PENDING_SHAPE_REVIEW')
        self.assertEqual(state['cases']['mapped_23']['containment']['status'],'PASS')

    def test_containment_failure_stops_before_native(self):
        with tempfile.TemporaryDirectory() as directory:
            _,error,state,native,prepare,report=self.invoke(Path(directory),containment='FAIL')
        self.assertIn('Material containment failed',error);self.assertEqual(native,0)
        self.assertEqual(state['status'],'FAILED');self.assertEqual(report,0)

    def test_modal_basis_failure_stops_before_static(self):
        with tempfile.TemporaryDirectory() as directory:
            _,error,_,native,prepare,report=self.invoke(Path(directory),modal='FAIL')
        self.assertIn('5S/5A',error);self.assertEqual(native,1);self.assertEqual(prepare,0);self.assertEqual(report,0)

    def test_stiffness_failure_cannot_be_reported_as_pair_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            _,error,state,native,_,report=self.invoke(Path(directory),stiffness='FAIL')
        self.assertIn('stiffness/load transfer',error);self.assertEqual(native,2)
        self.assertEqual(state['status'],'FAILED');self.assertEqual(report,0)

    def test_postprocessing_missing_native_never_calls_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory);(case/'main_sol103.bdf').write_text('missing native')
            with patch('Nastran.locked_morph_results.run_nastran') as solver:
                with self.assertRaisesRegex(ValueError,'postprocessing cannot submit'):
                    native_job(case,SimpleNamespace(),103,run_requested=False)
                solver.assert_not_called()

if __name__=='__main__':unittest.main()
