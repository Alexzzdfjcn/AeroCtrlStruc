import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from pyNastran.bdf.bdf import BDF,read_bdf

from Nastran.current_structure_pk_replay import prepare,prepare_independent
from Nastran.pynastran_adapter import format_bdf_card,write_bulk_include


class ReplayTests(unittest.TestCase):
    def fixture(self,folder):
        root=Path(folder)/'MA37_current_structure_Ma4_15km_1g_ase'
        source=root/'ase_native/pk_reference';source.mkdir(parents=True)
        material=BDF(debug=False);material.add_mat1(1,70e9,70e9/(2*1.33),.33,rho=2700.)
        material.write_bdf(str(root/'structure.bdf'),size=16)
        aero=BDF(debug=False);aero.add_aeros(8.338239,15.,81.60034)
        aero.write_bdf(str(root/'ase_native/aero_flutter.bdf'),size=16)
        with (root/'ase_native/aero_flutter.bdf').open('a') as stream:
            stream.writelines(format_bdf_card(['AERO',0,118027.7974036286,8.338239,.19475489234355559,0,0],size=16))
        parameters=BDF(debug=False);parameters.add_eigrl(1,nd=50,shfscl=800.,norm='MASS')
        parameters.add_flfact(23003,[1.]);parameters.add_flfact(23004,[4.]);parameters.add_flfact(23005,[-118027.7974036286])
        flutter=parameters.add_flutter(25001,'PK',23003,23004,23005,nvalue=50,epsilon=1e-5);flutter.imethod='TCUB'
        parameters.add_mkaero1([4.],[1e-7,3e-7,1e-6,.1,1.,2.])
        write_bulk_include(parameters,source/'flutter_parameters.bdf',size=16,is_double=True)
        (source/'main_sol145.bdf').write_text("""ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=UNFORMATTED
ASSIGN OUTPUT4='native_pk_vectors.op4',UNIT=91,FORM=FORMATTED
ASSIGN OUTPUT4='gaf_001.op4',UNIT=101,FORM=FORMATTED
SOL 145
COMPILE FLUTTER SOUIN=MSCSOU NOLIST
ALTER 'IKBAR=NINT'
IKBAR=NINT(1.0E+08*KBAR) $
ALTER 'SDR1.*QHH'
OUTPUT4 QHH,,,,//0/101/0//17 $
ALTER 'sys108 = getsys'
OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $
ALTER 'EQUIVX.*KXHH'
OUTPUT4 KXHH,,,,//0/91/0//17 $
TABPT BXHH// $
ENDALTER
COMPILE PFAERO SOUIN=MSCSOU NOLIST
ALTER 'IKBAR=NINT'
IKBAR=NINT(1.0E+08*KBAR) $
ENDALTER
CEND
TITLE = fixture
SUBCASE 1
    LABEL = fixture
    METHOD = 1
    FMETHOD = 25001
BEGIN BULK
INCLUDE '../structure.bdf'
INCLUDE '../aero_flutter.bdf'
INCLUDE 'flutter_parameters.bdf'
ENDDATA
""",encoding='ascii')
        return SimpleNamespace(output_dir_path=root)

    def test_time10_changes_only_numerical_units_and_preserves_inputs_on_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            config=self.fixture(folder);source=(config.output_dir_path/'structure.bdf').read_bytes()
            target=prepare(config,time_unit_seconds=10.)
            deck=(target/'main_sol145.bdf').read_text()
            self.assertIn('ADD KHH,/KSI/1.E-2 $',deck)
            self.assertLess(deck.index("ALTER 'dbstatus qhhl'"),deck.index("ALTER 'IKBAR=NINT'"))
            self.assertEqual(sum('SDR1 ,,QREPLAY' in line for line in deck.splitlines()),91)
            self.assertTrue(all(len(line)<=72 for line in deck.splitlines() if line.startswith('ASSIGN')))
            params=read_bdf(target/'flutter_parameters.bdf',punch=True,xref=False,debug=False)
            self.assertEqual(params.params['SKPAMP'].values,[-1]);self.assertEqual(params.methods[1].shfscl,80.)
            self.assertAlmostEqual(params.flfacts[23005].factors[0],-11802.77974036286,places=8)
            self.assertIn('TCUB',(target/'flutter_parameters.bdf').read_text())
            material=read_bdf(target/'structure_replay.bdf',punch=True,xref=False,debug=False).materials[1]
            self.assertEqual(material.rho,2700.);self.assertEqual(material.e,70e9*100.)
            aero=read_bdf(target/'aero_replay.bdf',punch=True,xref=False,debug=False).aero
            self.assertAlmostEqual(aero.velocity,11802.77974036286,places=8)
            self.assertEqual(source,(config.output_dir_path/'structure.bdf').read_bytes())
            stamps={p:p.stat().st_mtime_ns for p in target.iterdir()}
            prepare(config,time_unit_seconds=10.)
            self.assertEqual(stamps,{p:p.stat().st_mtime_ns for p in target.iterdir()})

    def test_independent_check_recomputes_aero_and_has_no_qhh_export_hook(self):
        with tempfile.TemporaryDirectory() as folder:
            config=self.fixture(folder);target=prepare_independent(config)
            deck=(target/'main_sol145.bdf').read_text()
            self.assertIn("ALTER 'paraml  phdh'",deck)
            self.assertNotIn("ALTER 'SDR1.*QHH'",deck);self.assertNotIn("ASSIGN OUTPUT4='gaf_",deck)
            self.assertNotIn('QREPLAY',deck)
            params=read_bdf(target/'flutter_parameters.bdf',punch=True,xref=False,debug=False)
            self.assertEqual(params.params['SKPAMP'].values,[1]);self.assertEqual(params.methods[1].shfscl,80.)
            self.assertIn('TCUB',(target/'flutter_parameters.bdf').read_text())


if __name__=='__main__':unittest.main()
