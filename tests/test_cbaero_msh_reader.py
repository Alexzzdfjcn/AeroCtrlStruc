import tempfile
import unittest
from pathlib import Path

from config import ProjectConfig
from mesh.mesh_preprocess import prepare_surface_mesh
from project_io.surface_reader import read_surface_mesh


class CbaeroMshReaderTests(unittest.TestCase):
    def write_mesh(self, directory, *, coordinates=None, triangle='1 2 3'):
        path = Path(directory) / 'surface.msh'
        coordinates = coordinates or '0 1 1 0\n0 0 1 1\n0 0 0 0\n'
        path.write_text('4 2 0\n' + coordinates + triangle + '\n1 3 4\n1 4\n1 5\n',
                        encoding='ascii')
        return path

    def test_auto_and_explicit_formats_preserve_regions_and_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_mesh(directory)
            for input_format in ('auto', 'cbaero_msh'):
                with self.subTest(input_format=input_format):
                    dataset = read_surface_mesh(path, input_format)
                    self.assertEqual(dataset.metadata['input_format'], 'cbaero_msh')
                    self.assertEqual(dataset.metadata['coordinate_units'], 'm')
                    self.assertEqual([zone.zone_name for zone in dataset.zones],
                                     ['region_4', 'region_5'])
                    self.assertEqual(dataset.zones[1].extra_variables['source_node_ids'], [1, 3, 4])
                    self.assertEqual(dataset.zones[1].extra_variables['source_triangle_ids'], [2])
                    self.assertEqual(dataset.zones[1].extra_variables['native_msh_region_ids'], [5])
                    self.assertEqual(dataset.zones[1].elements, [(1, 2, 3)])
                    self.assertEqual(dataset.zones[1].pressure_location, 'none')
                    self.assertEqual(dataset.zones[1].pressures, [])

    def test_config_maps_numeric_regions_without_rescaling_meter_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_mesh(directory)
            config = ProjectConfig.from_dict(dict(
                input_mesh=str(path), input_format='cbaero_msh', output_dir=directory,
                coordinate_scale=1.0, q_inf=1.0,
                component_name_map={'region_4': 'elev', 'region_5': 'fuselage'},
                component_thickness_map={'region_4': 0.004, 'region_5': 0.002}))
            mesh = prepare_surface_mesh(read_surface_mesh(path), config, mesh_role='structural')
            self.assertEqual([component.component_name for component in mesh.components],
                             ['elev', 'fuselage'])
            self.assertEqual([component.thickness for component in mesh.components], [0.004, 0.002])
            self.assertEqual(max(node.xyz[0] for node in mesh.nodes), 1.0)

    def test_invalid_coordinates_and_connectivity_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for options in (
                    {'coordinates': '0 nan 1 0\n0 0 1 1\n0 0 0 0\n'},
                    {'triangle': '1 2 9'},
                    {'triangle': '1 1 3'}):
                with self.subTest(options=options):
                    with self.assertRaises(ValueError):
                        read_surface_mesh(self.write_mesh(directory, **options))

    def test_incomplete_native_layout_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_mesh(directory)
            path.write_text(path.read_text().replace('4 2 0', '4 3 0'), encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'layout'):
                read_surface_mesh(path)


if __name__ == '__main__':
    unittest.main()
