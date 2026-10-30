import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.beam_plate_concept import native_completion, reuse_shape_review, run_concept, settings
from Nastran.beam_plate_geometry import Builder, material_mass, precheck, rectangle, rotary_tensor, thin_wall


def small_model():
    m = BDF(debug=False)
    m.add_mat1(1, 70e9, None, .33, rho=2700.)
    for nid, xyz in enumerate(([0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]), 1):
        m.add_grid(nid, xyz)
    m.add_pshell(1, 1, .0015, mid2=1, mid3=1)
    m.add_cquad4(1, 1, [1, 2, 3, 4])
    s = rectangle(.002, 1.)
    m.add_pbeam(101, 1, [0.], ['YES'], [s['area_m2']], [s['i1_m4']], [s['i2_m4']], [0.], [s['j_m4']])
    m.add_cbeam(2, 101, [1, 2], [0., 1., 0.], None)
    m.cross_reference()
    return m


class GeometryTests(unittest.TestCase):
    def test_rectangle_and_geometric_height_limit(self):
        s = rectangle(.008, 1.)
        self.assertAlmostEqual(s['height_m']/s['width_m'], 5.)
        self.assertAlmostEqual(s['area_m2'], .008)
        self.assertLess(s['j_m4'], s['i1_m4']+s['i2_m4'])
        s = rectangle(.008, .1)
        self.assertAlmostEqual(s['height_m'], .08)
        self.assertAlmostEqual(s['area_m2'], .08**2/5)

    def test_closed_wall_uses_bredt_not_polar_inertia(self):
        s = thin_wall([[-2., -1.], [2., -1.], [2., 1.], [-2., 1.]], .002)
        self.assertAlmostEqual(s['area_m2'], .024)
        self.assertAlmostEqual(s['i1_m4'], .002*(2*4**3/12+2*2*2**2))
        self.assertAlmostEqual(s['i2_m4'], .002*(2*2**3/12+2*4))
        self.assertAlmostEqual(s['j_m4'], 4*8**2/(12/.002))
        self.assertNotAlmostEqual(s['j_m4'], s['i1_m4']+s['i2_m4'])

    def test_frame_reference_interpolates_without_fuselage_shells(self):
        model = BDF(debug=False)
        for x, scale in ((0., 1.), (1., 1.), (2., 1.5)):
            ids = []
            for y, z in ((-2., -1.), (2., -1.), (2., 1.), (-2., 1.)):
                nid = len(model.nodes)+1
                model.add_grid(nid, [x, y*scale, z*scale]); ids.append(nid)
            pairs = list(zip(ids, ids[1:]+ids[:1]))
            for a, b in pairs[:3] if x == 1. else pairs:
                model.add_cbeam(len(model.elements)+1, 13000005, [a, b], [1., 0., 0.], None)
        builder = Builder.__new__(Builder)
        builder.original, builder.frame_profiles, builder.cuts = model, [], {}
        builder.prepare_frame_profiles()
        self.assertEqual([r[0] for r in builder.frame_profiles], [0., 2.])
        self.assertAlmostEqual(builder.body_profile(1.)['area_m2'], (.024+.036)/2)

    def test_plate_beam_material_mass_and_no_added_mass(self):
        m = small_model()
        mass = material_mass(m)
        self.assertAlmostEqual(mass['mass_kg'], 2700*(.0015+.002))
        self.assertEqual(precheck(m)['concentrated_mass_count'], 0)
        self.assertEqual(set(m.elements[1].node_ids).intersection(m.elements[2].node_ids), {1, 2})
        self.assertTrue(np.all(np.linalg.eigvalsh(mass['inertia_cg_kg_m2']) > 0))
        m.add_grid(100, [20., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'Unused'):
            precheck(m)

    def test_material_rotary_tensor_adds_no_weight_and_no_axial_double_count(self):
        m = small_model()
        before = material_mass(m)
        b = Builder.__new__(Builder); b.model = m
        b.add_structural_rotary_inertia()
        self.assertEqual(sum(c.mass for c in m.masses.values()), 0.)
        self.assertAlmostEqual(material_mass(m)['mass_kg'], before['mass_kg'])
        tensor = sum(rotary_tensor(c, m) for c in m.masses.values())
        p = m.properties[101]
        np.testing.assert_allclose(tensor, np.diag([0., 2700*p.i2[0], 2700*p.i1[0]]), atol=1e-12)
        self.assertEqual(precheck(m)['concentrated_mass_count'], 0)

    def test_near_duplicate_frame_stations_do_not_pass_as_real_beams(self):
        m = small_model()
        m.nodes[2].xyz = np.array([2e-6, 0., 0.])
        with self.assertRaisesRegex(ValueError, 'Near-duplicate'):
            precheck(m)

    def test_principal_frame_preserves_tilted_rank_two_rotary_tensor(self):
        m = small_model()
        m.nodes[2].xyz = np.array([.6, .8, 0.])
        b = Builder.__new__(Builder); b.model = m
        b.add_structural_rotary_inertia()
        m.cross_reference()
        tensor = sum(rotary_tensor(c, m) for c in m.masses.values())
        p = m.properties[101]
        # Beam x=(.6,.8,0), local y=(-.8,.6,0), local z=(0,0,1).
        y, z = np.array([-.8, .6, 0.]), np.array([0., 0., 1.])
        expected = 2700*(p.i2[0]*np.outer(y, y)+p.i1[0]*np.outer(z, z))
        np.testing.assert_allclose(tensor, expected, rtol=1e-12, atol=1e-12)
        self.assertTrue(any(c.cid for c in m.masses.values()))

    def test_visual_review_is_not_carried_to_new_native_results(self):
        rows = [dict(mode=i+7, frequency_hz=float(i+1), classification='ELASTIC', interpretation='new') for i in range(20)]
        old = [dict(r, shape_review_status='VISUAL_REVIEWED', interpretation='checked') for r in rows]
        self.assertFalse(reuse_shape_review(rows, old, False))
        self.assertTrue(all(r['interpretation'] == 'new' for r in rows))
        self.assertTrue(reuse_shape_review(rows, old, True))
        rows[0]['frequency_hz'] += .001
        rows[0].pop('shape_review_status')
        self.assertFalse(reuse_shape_review(rows, old, True))

    def test_warning_resolution_requires_physical_rigid_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'main_sol103.f06').write_text('*** USER WARNING MESSAGE 4698 (DCMPD)\nEND OF JOB')
            (d/'main_sol103.log').write_text('Analysis complete 0')
            (d/'main_sol103.f04').write_text('normal')
            (d/'main_sol103.op2').write_bytes(b'not read by this completion check')
            with self.assertRaisesRegex(ValueError, 'rigid-space'):
                native_completion(d)
            with self.assertRaisesRegex(ValueError, 'rigid-space'):
                native_completion(d, {'status': 'MODAL_ANOMALIES'})
            self.assertIn('4698_REVIEWED', native_completion(d, {'status': 'PASS'}))
            (d/'main_sol103.f06').write_text('*** USER WARNING MESSAGE 9999 (OTHER)\nEND OF JOB')
            with self.assertRaisesRegex(ValueError, 'other than'):
                native_completion(d, {'status': 'PASS'})


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        source = self.parent/'source'
        (source/'results_analysis').mkdir(parents=True)
        (source/'structure.bdf').write_text('source must stay unchanged', encoding='ascii')
        (source/'results_analysis/analysis_summary.json').write_text(json.dumps(
            dict(modal_status='PASS', mass_properties=dict(mass_kg=23489.480352))), encoding='utf-8')
        self.config = ProjectConfig.from_dict(dict(analysis_solution='beam_plate_concept_sol103',
            output_dir=str(self.parent/'MA37_beam_plate_concept_sol103'),
            beam_plate_concept_sol103=dict(source_result_dir=str(source), normal_modes=50,
                shell_target_edge_m=.3, modal_shift_scale_hz=8.),
            nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes']))

    def builder(self):
        model = small_model()
        return SimpleNamespace(model=model, build=lambda: model, height_interpolations=0,
            maximum_station_adjustment_m=0.,
            sections=[], connections=[], frame_profiles=[],
            roles={1: ('single_layer_plate', 'l_wing'), 2: ('spar', 'l_wing')})

    def test_prepare_repeat_and_relative_include_never_solve(self):
        with patch('Nastran.beam_plate_concept.Builder', side_effect=lambda *args: self.builder()), \
             patch('Nastran.beam_plate_concept.publish'), \
             patch('Nastran.beam_plate_concept.run_nastran', side_effect=AssertionError('unexpected native call')):
            s = run_concept(self.config)
            self.assertEqual(s['status'], 'PREPARED_NOT_RUN')
            self.assertEqual(s['solver_calls'], 0)
            self.assertEqual(s['source_preservation_status'], 'PASS')
            root = self.config.output_dir_path
            deck = root/'sol103/main_sol103.bdf'
            self.assertIn("INCLUDE '../structure.bdf'", deck.read_text())
            stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in (root/'structure.bdf', deck)]
            run_concept(self.config)
            self.assertEqual(stamps, [(p.stat().st_size, p.stat().st_mtime_ns) for p in (root/'structure.bdf', deck)])
            self.assertFalse(any(root.glob('run_*')))

    def test_preparation_failure_has_no_false_pass(self):
        with patch('Nastran.beam_plate_concept.Builder', side_effect=ValueError('open physical section')), \
             patch('Nastran.beam_plate_concept.publish'), \
             patch('Nastran.beam_plate_concept.run_nastran', side_effect=AssertionError('unexpected native call')):
            s = run_concept(self.config, run_requested=True)
            self.assertEqual((s['status'], s['native_status'], s['solver_calls']), ('FAIL', 'NOT_RUN', 0))
            self.assertIn('open physical section', s['error'])

    def test_output_overlap_is_rejected_before_writes(self):
        self.config.output_dir = self.config.beam_plate_concept_sol103['source_result_dir']
        with self.assertRaisesRegex(ValueError, 'independent'):
            settings(self.config)

    def test_wrong_mass_case_is_not_inherited(self):
        self.config.active_mass_case = 'legacy_79t'
        with self.assertRaisesRegex(ValueError, 'self-weight'):
            settings(self.config)

    def test_independent_dispatch_precedes_general_generation(self):
        import main
        with patch('Nastran.beam_plate_concept.run_concept', return_value={'label': 'test'}) as entry:
            self.assertEqual(main.run_case_from_config(self.config, run_sol144=True), {'label': 'test'})
            entry.assert_called_once_with(self.config, run_requested=True)

    def test_cli_failure_returns_nonzero(self):
        import main
        args = SimpleNamespace(config='unused.json', run=True,
            solution='beam_plate_concept_sol103', postprocess_only=False)
        with patch('main._parse_args', return_value=args), \
             patch('main.run_case', return_value=dict(label='BEAM_PLATE_CONCEPT_SOL103', status='FAIL')), \
             patch('main.print_case_summary'), self.assertRaises(SystemExit) as raised:
            main.main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
