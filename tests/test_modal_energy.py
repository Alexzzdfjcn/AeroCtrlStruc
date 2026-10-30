from __future__ import annotations

from Nastran.output_layout import open_result

import unittest
import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran.modal_diagnostics import _modal_energy_records, write_modal_mode_classification_csv
from Nastran.elevator_diagnostics import surface_interpolation


class ModalEnergyTest(unittest.TestCase):
    def test_elevator_energy_and_motion_override_external_tail_maximum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            files = {
                'modal_summary.csv': [{'mode': 10, 'frequency_hz': 15.7096, 'classification': 'elastic'}],
                'modal_component_displacement.csv': [{'mode': 10, 'component': 'r_tail',
                    'max_translation': 1., 'max_to_p95_ratio': 2.}],
                'wing_box_strain_energy_summary.csv': [{'mode': 10,
                    'element_group': 'elev_spar_web', 'strain_energy_fraction': .976}],
                'elevator_internal_mode_summary.csv': [{'mode': 10,
                    'max_relative_to_skin_over_skin_p95': 1.8,
                    'max_rotation_mismatch_times_height_over_skin_p95': 384.}],
            }
            for name, rows in files.items():
                with (path/name).open('w', newline='', encoding='utf-8') as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            result = write_modal_mode_classification_csv(SimpleNamespace(diagnostics_dir_path=path), path/'classification.csv')
            with open_result(result, encoding='utf-8') as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row['classification'], 'local_internal_structure')
            self.assertEqual(row['status'], 'FAIL')

    def test_each_mode_uses_its_own_element_id_row_and_excludes_total(self):
        result=SimpleNamespace(modes=np.array([7,10]),element=np.array([[101,102,100000000],
            [103,104,100000000]]),data=np.array([[[1,0,0],[2,0,0],[3,0,0]],
            [[4,0,0],[5,0,0],[9,0,0]]]))
        self.assertEqual(list(_modal_energy_records(result)),[(7,101,1),(7,102,2),(10,103,4),(10,104,5)])

    def test_flat_ids_are_shared_between_modes(self):
        result=SimpleNamespace(modes=[7,8],element=np.array([101,102]),data=np.ones((2,2,3)))
        self.assertEqual(len(list(_modal_energy_records(result))),4)

    def test_shape_mismatch_fails_instead_of_silently_losing_elements(self):
        result=SimpleNamespace(element=np.ones((3,2)),data=np.ones((2,2,3)))
        with self.assertRaisesRegex(ValueError,'ID shape'):list(_modal_energy_records(result))

    def test_elevator_interpolation_uses_both_surfaces_without_other_zones(self):
        triangles=np.array([[(0,0,-1),(2,0,-1),(0,2,-1)],[(0,0,1),(2,0,1),(0,2,1)]])
        low,wl,high,wh,fraction,height=surface_interpolation(triangles,(.5,.5,0))
        self.assertEqual((low,high),(0,1))
        self.assertAlmostEqual(fraction,.5);self.assertAlmostEqual(height,2.)
        np.testing.assert_allclose(wl,[.5,.25,.25]);np.testing.assert_allclose(wh,wl)
        with self.assertRaisesRegex(ValueError,'no skin interpolation'):
            surface_interpolation(triangles,(3,3,0))


if __name__=='__main__':unittest.main()
