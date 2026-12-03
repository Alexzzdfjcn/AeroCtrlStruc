"""Focused checks for the isolated locked-reference ASE entry; no solver calls."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('USERNAME', 'PC')
import numpy as np
from Nastran.locked_reference_ase import bulk_structure, control_downwash, rigid_trim, select_point, write_native
from Nastran.pynastran_adapter import new_bulk_model


class LockedReferenceASETests(unittest.TestCase):
    def test_bulk_keeps_reference_nsm_and_intrinsic_inertia(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'source.bdf'
            source.write_text('SOL 103\nNSM = 19103\nBEGIN BULK\nPARAM       POST      -1\nPARAM   COUPMASS       1\nGRID           1              0.      0.      0.\nNSM        19103  CTRIA3       1      3.\nCONM2          2       1              0.\nEIGRL          1                      50\nENDDATA\n', encoding='ascii')
            value = bulk_structure(source)
            self.assertIn('NSM        19103', value)
            self.assertIn('CONM2', value)
            self.assertNotIn('EIGRL', value)
            self.assertNotIn('SOL 103', value)
            self.assertIn('PARAM   COUPMASS       1', value)
            self.assertNotIn('POST', value)

    def test_two_epoints_and_no_root_scan_in_control_export(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); opts = dict(native_modes=16, k_values=[.01, .1, .5, 1.])
            point = dict(velocity_m_s=1200., density_kg_m3=.02)
            write_native(p, opts, point, (np.ones((3, 2)), np.ones((3, 2))))
            text = (p/'main_sol145.bdf').read_text()
            self.assertIn('NSM = 19103', text)
            self.assertIn('NO ROOT SCAN', text)
            self.assertIn('EXIT $', text)
            from pyNastran.bdf.bdf import read_bdf
            model = read_bdf(p/'control_downwash.bdf', punch=True, xref=False, debug=False)
            self.assertEqual(set(model.epoints), {29000001, 29000002})
            self.assertEqual(model.dmi['D1JE'].get_matrix()[0].shape, (3, 2))

    def test_reference_export_does_not_exit_before_roots(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_native(p, dict(native_modes=16, k_values=[.01, .1, .5, 1.]), dict(velocity_m_s=1200., density_kg_m3=.02))
            text = (p/'main_sol145.bdf').read_text()
            self.assertNotIn('EXIT $', text)
            self.assertIn('OUTPUT4 KXHH', text)
            self.assertIn('OUTPUT4 QHH,,,,', text)

    def test_zona_collocation_and_two_control_directions(self):
        aero = new_bulk_model(); aero.add_paero1(1); aero.add_aero(1200., 1., .02)
        patches = []
        for eid, component, y0, y1 in [(100, 'elev', -1., 1.), (200, 'l_aileron', -3., -2.), (300, 'r_aileron', 2., 3.)]:
            aero.add_caero1(eid, 1, 1, [0., y0, 0.], 1., [0., y1, 0.], 1., nspan=1, nchord=1)
            patches.append(SimpleNamespace(component_name=component, p1=(0., y0, 0.), p4=(0., y1, 0.), box_ids=[eid]))
        d1, d2, ids, definitions = control_downwash(SimpleNamespace(patches=patches), aero, 1.)
        np.testing.assert_allclose(d2[0, 0]/d1[0, 0], 1.9)  # 95% chord / half chord.
        self.assertAlmostEqual(d1[1, 1], -d1[2, 1])
        self.assertEqual(np.count_nonzero(d1[:, 0]), 1)
        self.assertEqual(np.count_nonzero(d1[:, 1]), 2)
        self.assertEqual(len(definitions), 3)

    def test_mass_point_and_trim_remain_in_sampled_domain(self):
        from Nastran.locked_reference_ase import BASE, coefficients
        s = json.loads((BASE/'output/MA37_locked_morph_dual_config/reference_0/results_analysis/analysis_summary.json').read_text(encoding='utf-8'))['mass_check']['mass_properties']
        aero = coefficients(BASE.parent/'ModelDesign/Aerodynamic_calculation/MAX37B_AeroCoefficients.xlsx')
        point, trim = select_point(dict(rigid_trim_elevator_target_deg=10), s['mass_kg'], s['cg_m'], aero)
        self.assertTrue(trim['alpha_within_samples'] and trim['elevator_within_samples'])
        self.assertAlmostEqual(np.rad2deg(trim['elevator_rad']), 10., places=7)
        self.assertLess(trim['scaled_residual'], 1e-9)
        self.assertAlmostEqual(point['dynamic_pressure_pa'], .5*point['density_kg_m3']*point['velocity_m_s']**2, places=7)
        bad = rigid_trim(13123.768934, s['mass_kg'], s['cg_m'], aero)
        self.assertFalse(bad['actuator_position_feasible'])


    def test_native_basis_alignment_checks_independent_rows(self):
        from Nastran.locked_reference_ase_analysis import basis_alignment
        rng = np.random.default_rng(207)
        phi = rng.normal(size=(400, 16)); orth, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        transform, checks = basis_alignment(phi, phi@orth)
        np.testing.assert_allclose(transform, orth, atol=1e-12)
        self.assertLess(checks['heldout_residual'], 1e-12)
        corrupt = phi@orth; corrupt[1::2, 0] += .2
        with self.assertRaises(ValueError):
            basis_alignment(phi, corrupt)

    def test_two_control_rfa_recovers_known_stable_frequency_model(self):
        from Nastran.locked_reference_ase_analysis import fit_roger, fit_errors, roger_basis
        rng = np.random.default_rng(15); k = np.geomspace(.001, 2., 40)
        beta = np.geomspace(.005, 5., 4); coefficients = rng.normal(size=(7, 16, 18))
        values = np.einsum('kl,lij->kij', roger_basis(k,beta), coefficients)
        holdout = np.arange(3, 40, 5); train=np.array([i for i in range(40) if i not in holdout])
        roots, fit, info = fit_roger(k, values, train, 4)
        errors = fit_errors(k, values, fit, roots, holdout)
        self.assertLess(max(row['rms'] for row in errors), 1e-6)
        self.assertGreater(np.linalg.norm(fit[:, :, 17]), 1.)
        self.assertTrue(np.all(roots>0))

    def test_roger_realization_keeps_both_control_accelerations(self):
        from Nastran.locked_reference_ase_realization import roger_realization, frequency_recovery
        rng = np.random.default_rng(206)
        mass=np.diag([1.,2.,3.]);stiffness=np.diag([100.,220.,350.]);damping=np.eye(3)
        coefficients=rng.normal(size=(7,3,5))*.01;beta=np.geomspace(.01,2.,4)
        a,b,checks=roger_realization(mass,stiffness,damping,coefficients,beta,10.,.1)
        error=frequency_recovery(a,b,mass,stiffness,damping,coefficients,beta,np.geomspace(.001,2.,15),10.,.1)
        self.assertLess(error,1e-9)
        self.assertLess(checks['linear_solve_relative_residual'],1e-12)
        self.assertGreater(np.linalg.norm(b[3:6,4:6]),1e-8)

    def test_constrained_roger_preserves_static_and_first_derivative(self):
        from Nastran.locked_reference_ase_analysis import fit_roger, roger_basis
        rng=np.random.default_rng(66);k=np.geomspace(1e-6,2.,40);beta=np.geomspace(.005,5.,4)
        c=rng.normal(size=(7,16,18));values=np.einsum('kl,lij->kij',roger_basis(k,beta),c)
        derivative=c[1]+np.sum(c[3:]/beta[:,None,None],axis=0)
        fitted_beta,fitted,_=fit_roger(k,values,np.arange(40),4,c[0],derivative)
        np.testing.assert_allclose(fitted[0],c[0],atol=1e-12)
        np.testing.assert_allclose(fitted[1]+np.sum(fitted[3:]/fitted_beta[:,None,None],axis=0),derivative,atol=1e-10)
        recovered=np.einsum('kl,lij->kij',roger_basis(k,fitted_beta),fitted)
        self.assertLess(np.linalg.norm(recovered-values)/np.linalg.norm(values),1e-6)

    def test_physical_roots_are_matched_after_pole_order_is_scrambled(self):
        from Nastran.locked_reference_ase_metrics import modal_roots
        f=np.array([9.,12.,20.,27.,42.,11.,14.,24.,26.,36.])
        poles=np.r_[-.1+2j*np.pi*f,-30+2j*np.pi*25.]
        vectors=np.zeros((32,11),complex);vectors[12:22,:10]=np.eye(10)
        order=np.random.default_rng(21).permutation(11)
        rows,physical=modal_roots(poles[order],vectors[:,order],f)
        np.testing.assert_allclose([r['frequency_hz'] for r in rows],f)
        np.testing.assert_allclose(abs(physical),np.eye(10))
        self.assertEqual([r['symmetry'] for r in rows],['S']*5+['A']*5)

    def test_ambiguous_individual_elastic_root_is_not_forced_to_a_source_mode(self):
        from Nastran.locked_reference_ase_metrics import modal_roots
        f=np.array([9.,12.,20.,27.,42.,11.,14.,24.,26.,36.])
        vectors=np.zeros((32,10),complex);vectors[12:22]=np.eye(10)
        vectors[12:14,:2]=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
        with self.assertRaises(ValueError):modal_roots(-.1+2j*np.pi*f,vectors,f)


if __name__ == '__main__':
    unittest.main()
