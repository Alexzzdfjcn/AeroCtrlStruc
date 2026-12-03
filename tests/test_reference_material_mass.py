import tempfile
import unittest
from pathlib import Path
import numpy as np
from pyNastran.bdf.bdf import BDF, read_bdf
from pyNastran.bdf.case_control_deck import CaseControlDeck
from Nastran.reference_material_mass import NSM_ID, assign_reference_mass, check_reference_mass, mass_moments, reference_element_masses


class ReferenceMaterialMassTests(unittest.TestCase):
    def model(self):
        model = BDF(debug=False)
        for n, p in enumerate(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), 1):
            model.add_grid(n, p)
        model.add_mat1(1, 7e10, None, .3, rho=2700.)
        model.add_pshell(1, 1, .01, mid2=1, mid3=1)
        model.add_ctria3(11, 1, [1, 2, 3])
        model.sol = 103
        model.case_control_deck = CaseControlDeck(['TITLE = reference material mass', 'SUBCASE 1'])
        return model

    def test_surface_stretch_keeps_each_reference_material_mass(self):
        model = self.model()
        reference = reference_element_masses(model)
        model.nodes[2].xyz[0] = 2.
        expected = mass_moments(model, reference)
        state = assign_reference_mass(model, reference)
        self.assertAlmostEqual(state['mass_properties']['mass_kg'], 13.5)
        self.assertEqual(model.materials[1].rho, 0.)
        self.assertAlmostEqual(model.nsms[NSM_ID][0].value, 13.5)
        np.testing.assert_allclose(expected['cg_m'], [2/3, 1/3, 0.])
        np.testing.assert_allclose(expected['inertia_cg_kg_m2'], state['mass_properties']['inertia_cg_kg_m2'])
        self.assertGreater(len(model.masses), 0)

    def test_mass_selection_and_intrinsic_inertia_survive_bdf_readback(self):
        model = self.model();reference = reference_element_masses(model)
        expected = assign_reference_mass(model, reference)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'mass.bdf';model.write_bdf(str(path), size=16, is_double=True)
            checked = read_bdf(path, xref=False, debug=False)
            actual = check_reference_mass(checked, reference)
        self.assertLess(actual['maximum_element_mass_relative_error'], 1e-12)
        np.testing.assert_allclose(actual['mass_properties']['inertia_cg_kg_m2'], expected['mass_properties']['inertia_cg_kg_m2'])

    def test_beam_reference_mass_and_cross_section_inertia_are_retained(self):
        model = self.model();model.elements.clear()
        model.add_pbeam(2, 1, [0., 1.], ['YES', 'YES'], [.002, .002],
                        i1=[2e-5, 2e-5], i2=[1e-5, 1e-5], i12=[0., 0.], j=[1e-5, 1e-5])
        model.add_cbeam(11, 2, [1, 2], [0., 1., 0.], None)
        reference = reference_element_masses(model)
        model.nodes[2].xyz[0] = 1.4
        state = assign_reference_mass(model, reference)
        self.assertAlmostEqual(state['mass_properties']['mass_kg'], 5.4)
        tensor = np.asarray(state['mass_properties']['inertia_cg_kg_m2'])
        self.assertAlmostEqual(tensor[0, 0], 5.4*(2e-5+1e-5)/.002)
        self.assertGreater(tensor[1, 1], 5.4*1.4**2/12)


    def test_written_small_facet_retains_its_reference_mass(self):
        from Nastran.locked_morph_dual import write_conserved_input
        model = self.model()
        points = ((28.300000000003,-1.50000000007,-.64809002701),
                  (28.300105263157,-1.46000000003,-.64808902703),
                  (28.300109473684,-1.46200000006,-.64759002709))
        for n,p in enumerate(points,1):model.nodes[n].xyz=np.array(p)
        reference=reference_element_masses(model);assign_reference_mass(model,reference)
        with tempfile.TemporaryDirectory() as directory:
            checked=write_conserved_input(model,Path(directory)/'input.bdf',reference)
        self.assertLess(checked['maximum_element_mass_relative_error'],1e-10)

    def test_hardware_clone_retains_supplied_redundant_material_fields(self):
        from Nastran.locked_morph_dual import clone_hardware, protected_geometry
        model=self.model();model.materials[1].g=26315789473.684208
        mapped=clone_hardware(model)
        self.assertEqual(model.materials[1].raw_fields(),mapped.materials[1].raw_fields())
        self.assertEqual(protected_geometry(model,mapped)['status'],'PASS')
        mapped.nodes[1].xyz[0]=3.
        self.assertEqual(model.nodes[1].xyz[0],0.)

    def test_missing_intrinsic_section_inertia_is_rejected(self):
        model=self.model();reference=reference_element_masses(model)
        assign_reference_mass(model,reference)
        model.masses.pop(next(iter(model.masses)))
        with self.assertRaisesRegex(ValueError,'incomplete or duplicated'):
            check_reference_mass(model,reference)

    def test_changed_intrinsic_inertia_is_rejected(self):
        model=self.model();reference=reference_element_masses(model)
        assign_reference_mass(model,reference)
        card=next(iter(model.masses.values()));card.I=np.asarray(card.I)*2
        with self.assertRaisesRegex(ValueError,'does not match'):
            check_reference_mass(model,reference)

    def test_missing_or_repeated_mass_is_rejected(self):
        model = self.model();reference = reference_element_masses(model)
        assign_reference_mass(model, reference)
        model.materials[1].rho = 2700.
        with self.assertRaisesRegex(ValueError, 'repeated RHO'):
            check_reference_mass(model, reference)
        model.materials[1].rho = 0.
        model.nsms[NSM_ID][0].value *= 1.01
        with self.assertRaisesRegex(ValueError, 'not conserved'):
            check_reference_mass(model, reference)


if __name__ == '__main__':
    unittest.main()
