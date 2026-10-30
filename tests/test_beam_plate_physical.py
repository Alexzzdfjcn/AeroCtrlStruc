import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.beam_plate_geometry import material_mass
from Nastran.beam_plate_concept import settings, run_concept
from Nastran.beam_plate_physical import run_physical, continuity_check, correlate_estimates, publish, section_motions
from Nastran.beam_plate_physical_geometry import PhysicalBuilder, box_section, closed_shear, physical_precheck
from Nastran.structure_sections import beam_axes


CONFIG = Path(__file__).resolve().parents[1]/'project_config_beam_plate_physical_sol103.json'


def small_builder():
    b = PhysicalBuilder.__new__(PhysicalBuilder)
    b.model = BDF(debug=False); b.model.add_mat1(1, 70e9, None, .33, rho=2700.)
    b.roles, b.sections, b.connections, b.beam_pairs = {}, [], [], set(); b.next_pid = 101
    b.seam_duplicates, b.spar_adjustments = [], []
    b.panels = []; b.design = json.loads(CONFIG.read_text())['beam_plate_concept_sol103']['physical_design']
    for n, p in enumerate(([0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                           [0., 0., -1.], [1., 0., -1.], [1., 0., 0.], [2., 0., 0.],
                           [2., 1., 0.], [1., 1., 0.]), 1):
        b.model.add_grid(n, p)
    b.model.add_pshell(1, 1, .0015, mid2=1, mid3=1)
    b.model.add_cquad4(1, 1, [1, 2, 3, 4]); b.roles[1] = ('single_layer_plate', 'l_wing')
    b.model.add_cquad4(2, 1, [7, 8, 9, 10]); b.roles[2] = ('single_layer_plate', 'l_aileron')
    b.beam(1, 2, box_section(.26, .13, .002), [0., 1., 0.], 'l_wing', 'spar')
    b.beam(5, 6, box_section(.3, .2, .002), [0., 1., 0.], 'body', 'fuselage_single_cell')
    b.lock(5, [1], 'main', 'body_to_carrythrough_spar')
    b.lock(2, [7], 'l_aileron', 'locked_aileron_rear_to_front_spar')
    b.model.cross_reference()
    b.build = lambda: b.model
    return b


class SectionTests(unittest.TestCase):
    def test_section_motion_recovers_rigid_rotation_on_a_canted_panel(self):
        b = small_builder()
        for n in b.model.nodes.values():
            n.xyz[2] = .5*n.xyz[1]
        b.panels = [dict(name='tails', z=lambda y: .5*y,
            mesh=[dict(y=0., ids=[1, 2], xs=[0., 1.], cuts=[0., 0., 1., 1.])])]
        rotation = np.array([0., .02, .01]); shift = np.array([.1, -.2, .3])
        table = SimpleNamespace(modes=[7], node_gridtype=np.array([[n, 1] for n in b.model.nodes]),
            data=np.array([[np.r_[shift+np.cross(rotation, n.xyz), rotation] for n in b.model.nodes.values()]]))
        value = section_motions(b, [dict(mode=7, classification='ELASTIC')], table)[0]
        self.assertAlmostEqual(value['chord_twist_rad'], np.linalg.norm(rotation))
        self.assertAlmostEqual(value['mean_span_rotation_rad'], np.linalg.norm(rotation))
        self.assertAlmostEqual(value['mean_uz'], .29)

    def test_hollow_area_inertias_and_bredt_torsion(self):
        h, b, t = .26, .13, .002
        s = box_section(h, b, t)
        self.assertAlmostEqual(s['area_m2'], h*b-(h-2*t)*(b-2*t))
        self.assertAlmostEqual(s['i1_m4'], (h*b**3-(h-2*t)*(b-2*t)**3)/12)
        self.assertAlmostEqual(s['i2_m4'], (b*h**3-(b-2*t)*(h-2*t)**3)/12)
        self.assertAlmostEqual(s['j_m4'], 4*((h-t)*(b-t))**2/(2*(h+b-2*t)/t))
        self.assertLess(s['area_m2'], h*b/10)
        self.assertNotAlmostEqual(s['j_m4'], s['i1_m4']+s['i2_m4'], places=8)

    def test_circle_unit_shear_matches_half_material_area(self):
        theta = np.linspace(0, 2*np.pi, 257)[:-1]
        p = np.column_stack((np.cos(theta), np.sin(theta)))
        s = closed_shear(p, .002)
        expected = np.pi*.002
        self.assertAlmostEqual(s['shear_area_y_m2']/expected, 1., delta=2e-4)
        self.assertAlmostEqual(s['shear_area_z_m2']/expected, 1., delta=2e-4)
        self.assertLess(abs(s['shear_flexibility_coupling']), 1e-10)

    def test_box_shear_is_directional_and_not_solid_default(self):
        s = box_section(.26, .13, .002)
        self.assertLess(s['shear_area_y_m2'], s['shear_area_z_m2'])
        self.assertLess(s['shear_area_z_m2'], s['area_m2'])
        with self.assertRaisesRegex(ValueError, 'hollow'):
            box_section(.01, .002, .002)

    def test_pbeam_axis_and_shear_factors_follow_the_actual_box(self):
        b = small_builder(); e = b.model.elements[3]; p = b.model.properties[e.pid]
        _, y, z = beam_axes(b.model.nodes[1].xyz, b.model.nodes[2].xyz, e.x)
        np.testing.assert_allclose(z, [0., 0., 1.])
        s = box_section(.26, .13, .002)
        self.assertAlmostEqual(p.i2[0], s['i2_m4'])
        self.assertGreater(p.i2[0], p.i1[0])
        self.assertAlmostEqual(p.k1*p.A[0], s['shear_area_y_m2'])
        self.assertAlmostEqual(p.k2*p.A[0], s['shear_area_z_m2'])

    def test_rbe2_preserves_six_global_motions_without_common_seam_nodes(self):
        b = small_builder(); check = physical_precheck(b)
        self.assertEqual(check['rigid_motion']['admissible_rigid_motions'], 6)
        self.assertEqual(check['rigid_motion']['status'], 'PASS')
        self.assertNotEqual(b.model.nodes[2].nid, b.model.nodes[7].nid)
        np.testing.assert_equal(b.model.nodes[2].xyz, b.model.nodes[7].xyz)
        self.assertTrue(all(str(r.cm) == '123456' for r in b.model.rigid_elements.values()))

    def test_duplicate_dependent_dof_is_rejected(self):
        b = small_builder(); b.lock(6, [7], 'l_aileron', 'bad_duplicate')
        with self.assertRaisesRegex(ValueError, 'Repeated dependent'):
            physical_precheck(b)

    def test_known_rotary_inertia_adds_no_material_weight(self):
        b = small_builder(); before = material_mass(b.model)
        b.add_structural_rotary_inertia(); b.model.cross_reference()
        self.assertEqual(sum(c.mass for c in b.model.masses.values()), 0.)
        self.assertAlmostEqual(before['mass_kg'], material_mass(b.model)['mass_kg'])
        physical_precheck(b)

    def test_carrythrough_spars_must_have_material_paths_across_centre(self):
        b = SimpleNamespace(model=BDF(debug=False), sections=[])
        for group, label in ((0, 'main_carrythrough'), (1, 'tail_carrythrough')):
            for side in (1, 2):
                ids = []
                for y in (-1., 0., 1.):
                    n = len(b.model.nodes)+1; b.model.add_grid(n, [group*5.+side, y, 0.]); ids.append(n)
                for a, c in zip(ids, ids[1:]):
                    e = len(b.model.elements)+1; b.model.add_cbeam(e, 1, [a, c], [1., 0., 0.], None)
                    b.sections.append(dict(element_id=e, component=label, spar_side=side))
        self.assertEqual(len(continuity_check(b)), 4)
        # Leave both halves in the graph while giving the positive half a
        # coincident but independent centre node: a visual touch is not a path.
        e = b.model.elements[2]; n = len(b.model.nodes)+1
        b.model.add_grid(n, b.model.nodes[e.node_ids[0]].xyz.copy()); e.nodes[0] = n
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            continuity_check(b)

    def test_frequency_reference_needs_shape_identity_and_flags_order_error(self):
        est = [dict(family='main_bending', frequency_hz=3.)]
        self.assertEqual(correlate_estimates(est, [dict(mode=7, frequency_hz=.02)]), [])
        values = correlate_estimates(est, [dict(mode=7, frequency_hz=.02, reference_family='main_bending')])
        self.assertEqual(values[0]['status'], 'UNEXPLAINED_ORDER_OF_MAGNITUDE_DIFFERENCE')


class EntryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name)
        self.source = self.parent/'source'; self.source.mkdir()
        (self.source/'structure.bdf').write_text('protected source')
        cfg = json.loads(CONFIG.read_text())
        cfg['output_dir'] = str(self.parent/'MA37_beam_plate_physical_sol103')
        cfg['beam_plate_concept_sol103']['source_result_dir'] = str(self.source)
        self.config = ProjectConfig.from_dict(cfg)

    def test_new_variant_dispatches_before_legacy_generation(self):
        with patch('Nastran.beam_plate_physical.run_physical', return_value={'status': 'sentinel'}) as run:
            self.assertEqual(run_concept(self.config, run_requested=True)['status'], 'sentinel')
            run.assert_called_once_with(self.config, run_requested=True)

    def test_fixed_directory_and_no_legacy_mass(self):
        self.assertEqual(settings(self.config)['root'].name, 'MA37_beam_plate_physical_sol103')
        self.config.output_dir = str(self.parent/'MA37_beam_plate_concept_sol103')
        with self.assertRaisesRegex(ValueError, 'independent fixed'):
            settings(self.config)
        self.config.output_dir = str(self.parent/'MA37_beam_plate_physical_sol103')
        self.config.active_mass_case = '23t'
        with self.assertRaisesRegex(ValueError, 'self-weight'):
            settings(self.config)

    def test_no_run_roundtrip_include_and_repeat_preserve_native_inputs(self):
        with patch('Nastran.beam_plate_physical.PhysicalBuilder', side_effect=lambda *a: small_builder()), \
             patch('Nastran.beam_plate_physical.continuity_check', return_value=[]), \
             patch('Nastran.beam_plate_physical.frequency_estimates', return_value=[]), \
             patch('Nastran.beam_plate_physical.publish'), \
             patch('Nastran.beam_plate_physical.run_nastran', side_effect=AssertionError('unexpected native call')):
            s = run_physical(self.config)
            self.assertEqual((s['status'], s['solver_calls']), ('PREPARED_NOT_RUN', 0))
            root = self.config.output_dir_path; paths = [root/'structure.bdf', root/'sol103/main_sol103.bdf']
            self.assertIn("INCLUDE '../structure.bdf'", paths[1].read_text())
            self.assertIn('EIGRL,1,,,50,,,8.,MASS', paths[1].read_text())
            stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
            run_physical(self.config)
            self.assertEqual(stamps, [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths])
            self.assertFalse((root/'sol101').exists())

    def test_preparation_failure_never_becomes_native_pass(self):
        with patch('Nastran.beam_plate_physical.PhysicalBuilder', side_effect=ValueError('bad box')), \
             patch('Nastran.beam_plate_physical.publish'), patch('Nastran.beam_plate_physical.run_nastran') as native:
            s = run_physical(self.config, run_requested=True)
        self.assertEqual((s['status'], s['native_status'], s['solver_calls']), ('FAIL', 'NOT_RUN', 0))
        native.assert_not_called()

    def test_accepted_identical_native_is_reread_without_solver(self):
        with patch('Nastran.beam_plate_physical.PhysicalBuilder', side_effect=lambda *a: small_builder()), \
             patch('Nastran.beam_plate_physical.continuity_check', return_value=[]), \
             patch('Nastran.beam_plate_physical.frequency_estimates', return_value=[]), \
             patch('Nastran.beam_plate_physical.fresh_native', return_value=True), \
             patch('Nastran.beam_plate_physical.read_modes', return_value=({'status': 'PASS'}, [], None)) as read, \
             patch('Nastran.beam_plate_physical.validate_mode_table'), \
             patch('Nastran.beam_plate_physical.modal_energy', return_value=[]), \
             patch('Nastran.beam_plate_physical.descriptions'), \
             patch('Nastran.beam_plate_physical.publish'), \
             patch('Nastran.beam_plate_physical.run_nastran') as native:
            s = run_physical(self.config, run_requested=True)
        self.assertTrue(s['reused_native'])
        self.assertEqual(s['solver_calls'], 0)
        self.assertEqual(read.call_count, 1)
        native.assert_not_called()

    def test_stale_results_request_only_sol103_and_preserve_failure(self):
        with patch('Nastran.beam_plate_physical.PhysicalBuilder', side_effect=lambda *a: small_builder()), \
             patch('Nastran.beam_plate_physical.continuity_check', return_value=[]), \
             patch('Nastran.beam_plate_physical.frequency_estimates', return_value=[]), \
             patch('Nastran.beam_plate_physical.fresh_native', return_value=False), \
             patch('Nastran.beam_plate_physical.publish'), \
             patch('Nastran.beam_plate_physical.run_nastran', return_value=SimpleNamespace(
                 returncode=1, has_fatal=True, timed_out=False)) as native:
            s = run_physical(self.config, run_requested=True)
        self.assertEqual((s['status'], s['native_status'], s['solver_calls']), ('FAIL', 'FAIL', 1))
        self.assertEqual(native.call_args.kwargs['bdf_filename'], 'main_sol103.bdf')
        self.assertNotEqual(s['engineering_status'], 'REVIEWED_STRUCTURAL_SELF_WEIGHT_CONCEPT')

    def test_failed_postprocessing_still_publishes_raw_modes_and_failure(self):
        root = self.config.output_dir_path; (root/'results_analysis').mkdir(parents=True)
        s = dict(status='FAIL', native_status='PASS', numerical_status='FAIL', engineering_status='NOT_REVIEWED',
                 input_status='PASS', source_structure=str(self.source/'structure.bdf'))
        raw = [dict(mode=7, frequency_hz=1., classification='ELASTIC')]
        with patch('Nastran.beam_plate_physical.draw') as drawing:
            publish(root, s, small_builder(), raw, SimpleNamespace(data=[]))
        self.assertEqual(drawing.call_args.args[2], ())
        saved = json.loads((root/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'FAIL')
        self.assertTrue((root/'results_analysis/modal_frequencies.csv').is_file())


if __name__ == '__main__':
    unittest.main()
