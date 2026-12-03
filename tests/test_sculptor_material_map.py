import unittest
from pathlib import Path
import numpy as np
from pyNastran.bdf.bdf import BDF
from Nastran.sculptor_material_map import CORNERS, SculptorMaterialMap, polar_rotation, rotation_matrix, transform_structure


class SculptorMaterialMapTests(unittest.TestCase):
    def test_affine_shear_and_analytic_jacobian(self):
        a = CORNERS.astype(float)
        matrix = np.array([[1., .4, 0.], [0., 1., 0.], [0., .2, 1.]])
        offset = np.array([.1, .2, .3])
        field = SculptorMaterialMap([('cell', a, a@matrix.T+offset)])
        points = np.array([[.2, .3, .4], [.8, .6, .1]])
        mapped, gradient = field.apply(points, jacobian=True)
        np.testing.assert_allclose(mapped, points@matrix.T+offset, atol=1e-13)
        np.testing.assert_allclose(gradient, np.broadcast_to(matrix, gradient.shape), atol=1e-13)
        step = 1e-6
        for axis in range(3):
            delta = np.eye(3)[axis]*step
            numerical = (field.apply(points+delta)-field.apply(points-delta))/(2*step)
            np.testing.assert_allclose(numerical, gradient[:, :, axis], atol=1e-9)

    def test_rigid_rotation_preserves_beam_geometry_and_section_frame(self):
        matrix = rotation_matrix([0., 0., 1.], 37.)
        field = SculptorMaterialMap([('cell', CORNERS, CORNERS@matrix.T)])
        model = BDF(debug=False)
        model.add_grid(1, [.1, .2, .3]);model.add_grid(2, [.8, .2, .3])
        beam = model.add_cbeam(11, 1, [1, 2], [0., 1., 0.], None)
        transform_structure(model, field)
        np.testing.assert_allclose(beam.x, matrix@[0., 1., 0.], atol=1e-13)
        self.assertAlmostEqual(np.linalg.norm(model.nodes[2].xyz-model.nodes[1].xyz), .7)
        np.testing.assert_allclose(polar_rotation(matrix), matrix, atol=1e-13)

    def test_folded_mapping_is_rejected(self):
        deformed = CORNERS.astype(float).copy();deformed[:, 0] *= -1
        field = SculptorMaterialMap([('cell', CORNERS, deformed)])
        with self.assertRaisesRegex(ValueError, 'folded'):
            field.apply([[.2, .3, .4]])

    def test_actual_sculptor_surface_field(self):
        parent = Path('E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MAX37B_DOE_BGparam')
        source = parent/'MAX37B_DOE_BGparam_0/MAX37B_DOE_BGparam_0.msh'
        if not source.is_file():
            self.skipTest('The local Sculptor reference fixture is unavailable.')
        from project_io.cbaero_fem_reader import read_native_msh
        a = read_native_msh(source)
        b = read_native_msh(parent/'MAX37B_DOE_BGparam_23/MAX37B_DOE_BGparam_23.msh')
        field = SculptorMaterialMap.from_files(parent/'MAX37B_DOE_BGparam_0/MAX37B_DOE_BGparam_0.vol',
                                              parent/'MAX37B_DOE_BGparam_23/MAX37B_DOE_BGparam_23.def')
        np.testing.assert_array_equal(a.connectivity, b.connectivity)
        np.testing.assert_array_equal(a.region_ids, b.region_ids)
        self.assertLess(np.linalg.norm(field.apply(a.xyz)-b.xyz, axis=1).max(), 1e-7)


if __name__ == '__main__':
    unittest.main()
