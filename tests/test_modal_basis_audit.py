import unittest

import numpy as np

from Nastran.modal_basis_audit import reflected_parity,select_elastic_basis


class ModalBasisAuditTests(unittest.TestCase):
    def test_translation_and_axial_rotation_have_different_reflection_signs(self):
        symmetric=np.array([[[1.,2.,3.],[1.,-2.,3.]]])
        self.assertAlmostEqual(reflected_parity(symmetric,[[0,1]],[1.])[0],1.)
        self.assertAlmostEqual(reflected_parity(-symmetric,[[0,1]],[1.])[0],1.)
        antisymmetric=np.array([[[1.,2.,3.],[-1.,2.,-3.]]])
        self.assertAlmostEqual(reflected_parity(antisymmetric,[[0,1]],[1.])[0],-1.)
        self.assertAlmostEqual(reflected_parity(antisymmetric,[[0,1]],[1.],axial=True)[0],1.)

    def test_first_ten_local_mode_cannot_be_hidden_by_selecting_later_modes(self):
        rows=[dict(mode=i+7,frequency_hz=i+1,classification='ELASTIC',local_candidate=i==3,
                   translation_parity=1. if i%2==0 else -1.) for i in range(14)]
        result=select_elastic_basis(rows)
        self.assertEqual(result['status'],'FAIL_FIRST_TEN_LOCAL_OR_INCOMPLETE')
        self.assertEqual(result['first_ten_local_modes'],[10])
        self.assertEqual(len(result['symmetric_modes']),5)
        self.assertEqual(len(result['antisymmetric_modes']),5)

    def test_five_symmetric_and_five_antisymmetric_are_retained_in_frequency_order(self):
        rows=[dict(mode=i+7,frequency_hz=i+1,classification='ELASTIC',local_candidate=False,
                   translation_parity=.99 if i%2==0 else -.99) for i in range(10)]
        result=select_elastic_basis(rows)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(result['symmetric_modes'],[7,9,11,13,15])
        self.assertEqual(result['antisymmetric_modes'],[8,10,12,14,16])
        self.assertTrue(result['all_selected_within_first_ten'])


if __name__=='__main__':unittest.main()
