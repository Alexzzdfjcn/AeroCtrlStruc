
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.native_low_k import (add_cache_trace, audit_rows, cache_rows,
                                  low_k_continuity, low_k_plan, reuse_native_basis, solve_copy)
from Nastran.ase_actuator import csv_rows
from Nastran.ase_rfa_refinement import prepare_deck


class LowKTests(unittest.TestCase):
    def test_plan_keeps_all_existing_points_and_only_adds_low_k(self):
        old = np.geomspace(1e-5, 15., 36)
        plan = low_k_plan(old)
        self.assertEqual(len(plan), 48)
        self.assertTrue(set(old) <= {r['k_requested'] for r in plan})
        added = [r['k_requested'] for r in plan if r['point_origin'] == 'NEW']
        self.assertEqual(len(added), 12)
        self.assertTrue(max(added) < old[5])
        self.assertEqual(sum(x < old[0] for x in added), 2)
        self.assertTrue(all(r['role'] == 'DIAGNOSTIC' for r in plan))

    def test_cache_fix_changes_qualifier_not_physical_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp)/'x.bdf'
            deck.write_text("SOL 145\nCOMPILE FLUTTER SOUIN=MSCSOU NOLIST\n"
                "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $\nENDALTER\nDIAG 50\nCEND\n")
            add_cache_trace(deck, unique_keys=True)
            text = read_result_text(deck)
            self.assertEqual(text.count('IKBAR=NINT(1.E8*KBAR)'), 2)
            self.assertNotRegex(text, r'(?m)^KBAR\s*=')
            self.assertIn('COMPILE PFAERO', text)
            self.assertIn('NOAJJ0/DOAMG', text)

    def test_trace_reports_real_cache_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'main_actuator.f06').write_text(
                ' ^^^ASE CACHE 1 6.000000E-01 1.000000E-05 0 1 FALSE\n'
                ' ^^^ASE CACHE 2 6.000000E-01 6.353400E-05 1 -1 TRUE\n'
                ' ^^^ASE AIC 6.000000E-01 1.000000E-05 0 1 FALSE\n'
                ' ^^^ASE CACHE 35 6.000000E-01 1.053292E+01 1053292000-1 TRUE\n')
            rows = cache_rows(root)
            self.assertFalse(rows[0]['amp_recomputed'])
            self.assertTrue(rows[1]['amp_recomputed'])
            self.assertEqual(rows[2]['ikbar'], 1053292000)
            self.assertTrue(rows[2]['amp_recomputed'])
            self.assertFalse(rows[3]['amg_recomputed'])

    def test_elementwise_equality_is_not_norm_equality(self):
        a = np.zeros((52, 52), complex); a[0, 0] = 1j
        b = a.copy(); b[0, 0] = -1j
        index = [dict(file=str(i), k_written=k, sha256=str(i)) for i, k in enumerate([1e-5, 2e-5])]
        rows = audit_rows(index, np.stack([a, b]), dataset='TEST')
        hh = [r for r in rows if r['block'] == 'HH']
        self.assertEqual(hh[0]['imaginary_norm'], hh[1]['imaginary_norm'])
        self.assertFalse(hh[1]['exact_equal_previous'])
        self.assertEqual(hh[1]['delta_imag_norm'], 2.)
        index[1]['file'] = index[0]['file']
        with self.assertRaises(ValueError):
            audit_rows(index, np.stack([a, b]), dataset='TEST')

    def test_uncached_slope_jump_is_not_accepted_as_physical_platform(self):
        k = [5e-6, 1e-5, 1.2e-5, 2e-5]
        matrices = np.zeros((4, 52, 52), complex)
        for i, wave in enumerate(k):
            matrices[i, 6, 50] = 1j*wave*(1 if i < 2 else 2)
        index = [dict(k_written=wave) for wave in k]
        rows = [r for r in low_k_continuity(index, matrices) if r['block'] == 'EL_CONTROL']
        self.assertEqual([r['status'] for r in rows], ['PASS', 'UNVERIFIED', 'PASS'])
        self.assertAlmostEqual(rows[1]['scaled_imaginary_change'], .5)

    def test_native_basis_import_preserves_file_and_record_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source.op4'; source.write_bytes(b'exact native records')
            deck = root/'deck.bdf'
            deck.write_text('SOL 145\nCOMPILE FLUTTER SOUIN=MSCSOU NOLIST\nCEND\n')
            matrices = {name: None for name in ['MHH', 'BHH', 'KHH', 'EPHI',
                                               'D1JE', 'D2JE', 'GDKI', 'PHDH']}
            with patch('Nastran.native_low_k.read_matrices', return_value=matrices):
                result = reuse_native_basis(deck, source)
                self.assertEqual((root/'frozen_native_basis.op4').read_bytes(), source.read_bytes())
                text = read_result_text(deck)
                self.assertIn('INPUTT4 /MHH,BHH,KHH,MSKIP1,MSKIP2/5/91/-1', text)
                self.assertIn('INPUTT4 /MSKIP3,MSKIP4,PHDH,,/3/91/0', text)
                self.assertIn('records 1,2,3,8', result['mechanism'])
                with self.assertRaises(ValueError):
                    reuse_native_basis(deck, source)

    def test_failed_solver_cannot_leave_old_success_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'solver_run.csv').write_text('status,returncode\nPASS,0\n')
            (root/'main_actuator.bdf').write_text("SOL 145\nCOMPILE FLUTTER SOUIN=MSCSOU NOLIST\n"
                "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $\nENDALTER\nDIAG 50\nCEND\n")
            with patch('Nastran.native_low_k.prepare_deck', return_value=([1e-5], [])), \
                    patch('Nastran.native_low_k.run_nastran', side_effect=RuntimeError('native fatal')):
                with self.assertRaisesRegex(RuntimeError, 'native fatal'):
                    solve_copy(None, root, root, [], unique_keys=False)
            self.assertEqual(csv_rows(root/'solver_run.csv')[0]['status'], 'FAIL')

    def test_copy_supports_targeted_point_count_and_existing_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source'; source.mkdir()
            (source/'main_actuator.bdf').write_text("SOL 145\nOUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $\n"
                "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $\n"
                "OUTPUT4 D1JE,D2JE,GDKI,,//0/90/0//17 $\nOUTPUT4 PHDH,,,,//0/90/0//17 $\n"
                "CEND\nBEGIN BULK\nINCLUDE 'flutter_parameters.bdf'\nENDDATA\n")
            (source/'flutter_parameters.bdf').write_text('MKAERO1,.6\n,.00001,.1\n')
            plan = [dict(k_requested=k, point_origin='ORIGINAL') for k in [1e-5, .1]]
            values, _ = prepare_deck(source, Path(tmp)/'dest', plan)
            text = read_result_text(Path(tmp)/'dest/main_actuator.bdf')
            self.assertEqual(values, [1e-5, .1])
            self.assertEqual(text.count("MESSAGE //'ASE GAF'"), 1)
            self.assertEqual(text.count('OUTPUT4 PHDH'), 1)
            self.assertEqual(text.count('ASSIGN OUTPUT4'), 2)

    def test_cli_does_not_fall_through_to_structural_generation(self):
        from main import run_case_from_config
        cfg = ProjectConfig.from_json('project_config_ase_native_low_k.json')
        with patch('Nastran.native_low_k.run_low_k_validation', return_value={'status': 'NOT_RUN'}) as run:
            self.assertEqual(run_case_from_config.__wrapped__(cfg), {'status': 'NOT_RUN'})
            run.assert_called_once_with(cfg, run_requested=False)


if __name__ == '__main__':
    unittest.main()
