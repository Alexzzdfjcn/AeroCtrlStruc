import tempfile
import unittest
from pathlib import Path
from pyNastran.bdf.bdf import BDF
from Nastran.locked_morph_results import review_reference_mass_warnings

class ReferenceMassWarningTests(unittest.TestCase):
    def fixture(self, directory, message, inertia):
        case=Path(directory)
        (case/'main_sol103.f06').write_text(message+'\n END OF JOB\n')
        (case/'main_sol103.f04').write_text('normal')
        (case/'main_sol103.log').write_text('Analysis complete 0')
        model=BDF(debug=False);model.add_grid(1,[0,0,0]);model.add_conm2(20,1,0.,I=inertia)
        return case,model

    def test_only_semidefinite_intrinsic_warning_can_be_reviewed(self):
        with tempfile.TemporaryDirectory() as directory:
            case,model=self.fixture(directory,'*** USER WARNING MESSAGE 4312 ()\n CONM2 20 HAS NON POSITIVE-DEFINITE INERTIA MATRIX.',[1,0,1,0,0,0])
            result=review_reference_mass_warnings(case,model,{'status':'PASS'})
            self.assertEqual(result['warning_4312_count'],1)

    def test_negative_physical_inertia_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            case,model=self.fixture(directory,'*** USER WARNING MESSAGE 4312 ()\n CONM2 20 HAS NON POSITIVE-DEFINITE INERTIA MATRIX.',[1,0,1,0,0,-.01])
            with self.assertRaisesRegex(ValueError,'negative physical'):
                review_reference_mass_warnings(case,model,{'status':'PASS'})

    def test_unknown_warning_is_not_whitelisted(self):
        with tempfile.TemporaryDirectory() as directory:
            case,model=self.fixture(directory,'*** USER WARNING MESSAGE 9995 ()',[1,0,1,0,0,0])
            with self.assertRaisesRegex(ValueError,'Unresolved'):
                review_reference_mass_warnings(case,model,{'status':'PASS'})

if __name__=='__main__':unittest.main()
