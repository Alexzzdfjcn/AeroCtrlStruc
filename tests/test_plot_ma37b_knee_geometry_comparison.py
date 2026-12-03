"""临时合成网格自检；不运行求解器、子进程或网络。"""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'geometry_plot', PROJECT/'DOE_Calcu_process/plot_ma37b_knee_geometry_comparison.py')
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


class GeometryComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.before = np.array([[3, -2, -1], [9, -2, -1], [9, 2, -1], [3, 2, -1],
                                [3, -2, 1.5], [9, -2, 1.5], [9, 2, 1.5], [3, 2, 1.5]], dtype=float)
        self.after = self.before.copy()
        self.after[:, 0] -= .5*(9-self.before[:, 0])/6
        self.after[:, 1] *= .85
        self.after[:, 2] += .1*(self.before[:, 2]+1)/2.5
        self.connectivity = np.array([[1, 3, 2], [1, 4, 3], [5, 6, 7], [5, 7, 8],
                                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6],
                                      [3, 4, 8], [3, 8, 7], [4, 1, 5], [4, 5, 8]])
        self.zones = np.arange(12) % 10 + 4
        self.baseline_path = self.root/'baseline/base.msh'
        self.optimized_path = self.root/'optimized/knee.msh'
        self.output = self.root/'results'
        self.write_mesh(self.baseline_path, self.before)
        self.write_mesh(self.optimized_path, self.after)
        self.parameters = [-500., 100., -300.]
        for path, mass, cg in ((self.baseline_path, 1000., [6., 0., .25]),
                               (self.optimized_path, 900., [5.75, .01, .30])):
            mass_path = path.parent/'structure/results_analysis/mass_properties.json'
            mass_path.parent.mkdir(parents=True)
            mass_path.write_text(json.dumps(dict(mass_kg=mass, cg_m=cg, design_parameters_mm=self.parameters)), encoding='utf-8')
        self.freeze_path = self.root/'x_b_star.json'
        self.frozen = dict(status='ADOPTED_DISCRETE_BASELINE', mass_ns_kg=4000.,
                           x_ns_m=7.35, mass_struct_kg=900., parameters_mm=self.parameters)
        self.freeze_path.write_text(json.dumps(self.frozen), encoding='utf-8')
        self.freeze_patch = patch.object(plot, 'FREEZE_PATH', self.freeze_path)
        self.freeze_patch.start()
        self.addCleanup(self.freeze_patch.stop)

    def write_mesh(self, path, xyz, connectivity=None, zones=None):
        connectivity = self.connectivity if connectivity is None else connectivity
        zones = self.zones if zones is None else zones
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [f'{len(xyz)} {len(connectivity)} 0']
        rows += [' '.join(f'{v:.16g}' for v in xyz[:, i]) for i in range(3)]
        rows += [' '.join(map(str, triangle)) for triangle in connectivity]
        rows += [f'1 {zone}' for zone in zones]
        path.write_text('\n'.join(rows)+'\n', encoding='ascii')

    def meshes(self):
        return tuple(plot.read_native_msh(path) for path in (self.baseline_path, self.optimized_path))

    def test_one_based_topology_and_displacement_statistics(self):
        before, after = self.meshes()
        stats, norms = plot.displacement_statistics(before, after)
        expected = np.linalg.norm((self.after-self.before)*1000, axis=1)
        np.testing.assert_allclose(norms, expected)
        np.testing.assert_array_equal(before.connectivity, self.connectivity)
        self.assertAlmostEqual(stats['node_displacement_mm']['max'], np.sqrt(350000.))
        self.assertAlmostEqual(stats['node_displacement_mm']['min'], 300.)
        self.assertEqual(set(stats['zones']), {str(zone) for zone in range(4, 14)})
        for zone in range(4, 14):
            nodes = np.unique(self.connectivity[self.zones == zone])-1
            self.assertAlmostEqual(stats['zones'][str(zone)]['displacement_mm']['min'], expected[nodes].min())
            self.assertAlmostEqual(stats['zones'][str(zone)]['displacement_mm']['max'], expected[nodes].max())
            self.assertEqual(stats['zones'][str(zone)]['node_count'], len(nodes))

    def test_topology_and_zone_mismatch_rejected(self):
        before, after = self.meshes()
        for field in ('connectivity', 'region_ids', 'node_ids', 'triangle_ids'):
            with self.subTest(field=field):
                changed = copy.deepcopy(after)
                values = getattr(changed, field)
                values[[0, 1]] = values[[1, 0]]
                with self.assertRaisesRegex(ValueError, '拓扑不一致'):
                    plot.validate_topology(before, changed)
        with self.assertRaisesRegex(ValueError, '拓扑不一致'):
            changed = copy.deepcopy(after)
            changed.xyz = changed.xyz[:-1]
            changed.connectivity = changed.connectivity[(changed.connectivity < 8).all(axis=1)]
            plot.validate_topology(before, changed)

    def test_invalid_coordinates_and_one_based_connectivity_rejected(self):
        before, after = self.meshes()
        for node in (0, len(self.before)+1):
            with self.subTest(node=node):
                changed = copy.deepcopy(after)
                changed.connectivity[0, 0] = node
                with self.assertRaisesRegex(ValueError, '1-based'):
                    plot.validate_topology(before, changed)
        changed = copy.deepcopy(after)
        changed.xyz[0, 0] = np.nan
        with self.assertRaises(ValueError):
            plot.validate_topology(before, changed)
        changed = copy.deepcopy(after)
        changed.connectivity[0, 0] = changed.connectivity[0, 1]
        with self.assertRaisesRegex(ValueError, '退化'):
            plot.validate_topology(before, changed)

    def test_frozen_layout_and_mass_mismatch_stop_before_output(self):
        for field, value in (('x_ns_m', 7.9), ('mass_ns_kg', 6000.), ('mass_struct_kg', 901.),
                             ('parameters_mm', [0., 0., 0.])):
            with self.subTest(field=field):
                self.freeze_path.write_text(json.dumps(dict(self.frozen, **{field: value})), encoding='utf-8')
                with self.assertRaises(ValueError):
                    plot.generate_comparison(self.baseline_path, self.optimized_path, self.output)
                self.assertFalse(self.output.exists())

    def test_input_directories_are_read_only(self):
        with self.assertRaisesRegex(ValueError, '只读'):
            plot.generate_comparison(self.baseline_path, self.optimized_path,
                                     self.optimized_path.parent/'plots')
        self.assertFalse((self.optimized_path.parent/'plots').exists())

    def test_cli_defaults_help_and_invalid_dpi(self):
        result = dict(dpi=300, topology={}, node_displacement_mm={'max': 0.}, figures={})
        with patch.object(plot, 'generate_comparison', return_value=result) as generate:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(plot.main([]), 0)
            generate.assert_called_once_with(plot.BASELINE_MSH, plot.OPTIMIZED_MSH, plot.OUTPUT_DIR, 300)
        for args, code in ((['--help'], 0), (['--dpi', '0'], 2), (['--dpi', '3.5'], 2)):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exception:
                    plot.main(args)
                self.assertEqual(exception.exception.code, code)

    def test_header_text_and_legend_do_not_overlap(self):
        before, _ = plot._mass_info(self.baseline_path, 4000., 7.35)
        after, _ = plot._mass_info(self.optimized_path, 4000., 7.35)
        after['parameters_mm'] = self.parameters
        summary = dict(baseline=before, optimized=after, changes={'structural_mass_kg': -100.})
        with plot.plt.rc_context({'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans']}):
            for overlay, height in ((False, 16.8), (True, 9)):
                with self.subTest(overlay=overlay):
                    figure = plot.plt.figure(figsize=(20, height))
                    try:
                        plot._header(figure, summary, overlay=overlay)
                        figure.canvas.draw()
                        renderer = figure.canvas.get_renderer()
                        boxes = [artist.get_window_extent(renderer) for artist in [*figure.texts, *figure.legends]]
                        for i, box in enumerate(boxes):
                            self.assertFalse(any(box.overlaps(other) for other in boxes[i+1:]))
                    finally:
                        plot.plt.close(figure)

    def test_png_json_dpi_and_append_only_notes(self):
        self.output.mkdir()
        notes = self.output/'文件说明.txt'
        original = b'\xef\xbb\xbf'+'已有说明保留\r\n原有末行'.encode('utf-8')
        notes.write_bytes(original)
        protected_paths = [self.baseline_path, self.optimized_path, self.freeze_path]
        protected_paths += list(self.root.glob('*/structure/results_analysis/mass_properties.json'))
        protected_bytes = {path: path.read_bytes() for path in protected_paths}
        with patch('subprocess.Popen', side_effect=AssertionError('禁止子进程')), \
                patch('socket.create_connection', side_effect=AssertionError('禁止网络')), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(plot.main(['--baseline-msh', str(self.baseline_path), '--optimized-msh', str(self.optimized_path),
                                        '--output-dir', str(self.output), '--dpi', '300']), 0)
        summary = json.loads((self.output/'geometry_comparison_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['dpi'], 300)
        self.assertEqual(summary['topology']['connectivity_index_base'], 1)
        self.assertEqual(summary['topology']['triangle_count'], 12)
        np.testing.assert_allclose(summary['baseline']['bounding_box_m']['size'], [6., 4., 2.5])
        np.testing.assert_allclose(summary['optimized']['bounding_box_m']['size'], [6.5, 3.4, 2.6])
        self.assertAlmostEqual(summary['optimized']['structural_mass_kg'], 900.)
        np.testing.assert_allclose(summary['optimized']['composite_cg_m'],
                                   [(900.*5.75+4000.*7.35)/4900., .01, .30])
        for name in plot.FIGURE_NAMES:
            with Image.open(self.output/name) as image:
                self.assertEqual(image.format, 'PNG')
                self.assertEqual(image.width, 6000)
                for dpi in image.info['dpi']:
                    self.assertAlmostEqual(dpi, 300., delta=.02)
        appended = notes.read_bytes()
        self.assertTrue(appended.startswith(original))
        self.assertEqual(set(path.name for path in self.output.iterdir()),
                         {*plot.FIGURE_NAMES, 'geometry_comparison_summary.json', '文件说明.txt'})
        plot.generate_comparison(self.baseline_path, self.optimized_path, self.output, dpi=80)
        self.assertEqual(notes.read_bytes(), appended)
        for name in plot.FIGURE_NAMES:
            with Image.open(self.output/name) as image:
                self.assertAlmostEqual(image.info['dpi'][0], 80., delta=.02)
        self.assertEqual(json.loads((self.output/'geometry_comparison_summary.json').read_text(encoding='utf-8'))['dpi'], 80)
        for path, content in protected_bytes.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
