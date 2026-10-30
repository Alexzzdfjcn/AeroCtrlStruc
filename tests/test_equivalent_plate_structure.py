import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from config import ProjectConfig
from Nastran.beam_plate_geometry import rotary_tensor
from Nastran.equivalent_plate_material import (Moments, material_energy, plane_stress,
    add_generalized_shell, add_mass_tensor, identify_segment, section_flexibility, span_fragment)
from Nastran.skinless_model import element_mass
from Nastran.equivalent_plate_static import load_forces, read_static
from Nastran.equivalent_plate_static import prepare_static, native_job, body_frames, review_mat2_warnings
from Nastran.equivalent_plate_model import EquivalentBuilder
from Nastran.equivalent_plate_structure import settings, run_equivalent, compare_static, write_descriptions


def two_faces(t1=.0015, t2=.0015, height=.3):
    model = BDF(debug=False)
    model.add_mat1(1, 70e9, None, .33, rho=2700.)
    for pid, t, z in ((1, t1, -height/2), (2, t2, height/2)):
        ids = []
        for x, y in ((0., 0.), (1., 0.), (0., 1.)):
            n = len(model.nodes)+1; ids.append(n); model.add_grid(n, [x, y, z])
        model.add_pshell(pid, 1, t, mid2=1, mid3=1)
        model.add_ctria3(pid, pid, ids)
    model.cross_reference()
    return model


class MaterialTests(unittest.TestCase):
    def test_empty_space_is_not_metal_and_skin_spacing_is_retained(self):
        m = two_faces()
        H = sum(material_energy(m, e, np.eye(3), np.zeros(3)) for e in m.elements.values())
        Q = plane_stress(70e9, .33)
        np.testing.assert_allclose(H[:3, :3], .5*.003*Q, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(H[3:6, 3:6], Q*.5*.003*(.15**2+.0015**2/12), rtol=1e-10)
        np.testing.assert_allclose(H[:3, 3:6], 0., atol=1e-7)
        self.assertAlmostEqual(sum(e.Mass() for e in m.elements.values()), 4.05)

    def test_unsymmetric_faces_produce_membrane_bending_coupling(self):
        m = two_faces(.001, .002)
        H = sum(material_energy(m, e, np.eye(3), np.zeros(3)) for e in m.elements.values())
        expected = -plane_stress(70e9, .33)*.5*.15*.001
        np.testing.assert_allclose(H[:3, 3:6], expected, rtol=1e-10, atol=1e-6)

    def test_vertical_web_shear_uses_real_wall_volume(self):
        m = BDF(debug=False); m.add_mat1(1, 70e9, None, .33, rho=2700.)
        for n, p in enumerate(([0., 0., -.15], [0., 1., -.15], [0., 0., .15]), 1):
            m.add_grid(n, p)
        m.add_pshell(1, 1, .002, mid2=1, mid3=1); m.add_ctria3(1, 1, [1, 2, 3]); m.cross_reference()
        H = material_energy(m, m.elements[1], np.eye(3), np.zeros(3))
        volume = .5*.3*.002
        self.assertAlmostEqual(H[1, 1], 70e9*volume, delta=1e-5)
        self.assertAlmostEqual(H[7, 7], 70e9/(2*1.33)*volume, delta=1e-5)

    def test_local_frame_rotation_preserves_constitutive_energy(self):
        m = two_faces()
        H = sum(material_energy(m, e, np.eye(3), np.zeros(3)) for e in m.elements.values())
        angle = .45
        R = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)], [0., np.sin(angle), np.cos(angle)]])
        for g in m.nodes.values():
            g.xyz = R@g.xyz
        rotated = sum(material_energy(m, e, R, np.zeros(3)) for e in m.elements.values())
        np.testing.assert_allclose(rotated, H, rtol=1e-10, atol=1e-6)

    def test_generalized_cards_have_no_duplicate_material_mass(self):
        m = BDF(debug=False)
        H = np.diag([100., 110., 40., 30., 32., 12., 20., 21.])
        row = add_generalized_shell(m, 1, 2., H, .3)
        self.assertTrue(all(mat.rho == 0 for mat in m.materials.values()))
        self.assertEqual(m.properties[1].nsm, 0.)
        self.assertGreater(row['scaled_min_eigenvalue'], 0.)

    def test_mid4_native_g33_is_zero_and_source_b66_remains_traceable(self):
        m = BDF(debug=False)
        H = np.diag([100., 110., 40., 30., 32., 12., 20., 21.])
        H[2, 5] = H[5, 2] = 2.
        H[0, 3] = H[3, 0] = .1
        row = add_generalized_shell(m, 1, 2., H, .3)
        p = m.properties[1]
        self.assertEqual(m.materials[p.mid4].G33, 0.)
        self.assertEqual(row['B_source_N'][2][2], 1.)
        self.assertEqual(row['B_N'][2][2], 0.)
        self.assertGreater(row['unrepresented_mid4_B66_relative'], 0.)

    def test_mass_group_preserves_centroid_and_full_inertia(self):
        group = Moments()
        for x in (-1., 1.):
            group.add(2., [x, 0., 0.], np.diag([1., 2., 3.]))
        result = group.properties()
        self.assertEqual(result['mass_kg'], 4.)
        np.testing.assert_allclose(result['cg_m'], 0.)
        np.testing.assert_allclose(result['inertia_cg_kg_m2'], np.diag([2., 8., 10.]))

    def test_real_wall_fragments_conserve_mass_moments_and_energy(self):
        m = two_faces(.001, .002)
        original, clipped = Moments(), Moments()
        H = np.zeros((8, 8)); Hcut = H.copy()
        for e in m.elements.values():
            data = element_mass(m, e); original.add(*data)
            H += material_energy(m, e, np.eye(3), np.zeros(3), data)
            for lo, hi in ((-np.inf, .025), (.025, .5), (.5, np.inf)):
                part = span_fragment(m, e, data, lo, hi)
                clipped.add(*part)
                Hcut += material_energy(m, e, np.eye(3), np.zeros(3), part)
        for key, value in original.properties().items():
            np.testing.assert_allclose(clipped.properties()[key], value, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(Hcut, H, rtol=1e-10, atol=1e-6)

    def test_offset_beam_fragments_retain_section_and_offset_moments(self):
        m = BDF(debug=False); m.add_mat1(1, 70e9, None, .33, rho=2700.)
        m.add_grid(1, [0., -1., 0.]); m.add_grid(2, [1., 1., .1])
        m.add_pbeam(1, 1, [0.], ['YES'], [.002], [2e-6], [3e-6], [0.], [1e-6])
        e = m.add_cbeam(1, 1, [1, 2], [0., 0., 1.], None, wa=[0., 0., .2], wb=[0., 0., .3])
        m.cross_reference(); data = element_mass(m, e)
        source, result = Moments(), Moments(); source.add(*data)
        for lo, hi in ((-np.inf, -.7), (-.7, .2), (.2, np.inf)):
            result.add(*span_fragment(m, e, data, lo, hi))
        for key, value in source.properties().items():
            np.testing.assert_allclose(result.properties()[key], value, rtol=1e-10, atol=1e-12)

    def test_principal_axis_card_recovers_signed_tensor(self):
        m = BDF(debug=False); m.add_grid(1, [1., 2., 3.])
        I = np.array([[3., .3, .2], [.3, 4., -.1], [.2, -.1, 5.]])
        add_mass_tensor(m, 10, 1, 2., I); m.cross_reference()
        np.testing.assert_allclose(rotary_tensor(m.masses[10], m), I, rtol=1e-12, atol=1e-12)

    def test_body_identification_recovers_known_six_rigidities(self):
        L = 2.
        loads = ([(np.eye(3)[i]*1000, np.zeros(3)) for i in range(3)]+
                 [(np.zeros(3), np.eye(3)[i]*1000) for i in range(3)])
        rigidities = np.array([2e9, 3e8, 4e8, 5e8, 6e8, 7e8])
        y = (section_flexibility(L, loads)@(1/rigidities)).reshape(6, 6)
        y[:, :3] *= L
        found = identify_segment(L, loads, y)
        np.testing.assert_allclose([found[k] for k in ('EA_N', 'EI_y_Nm2', 'EI_z_Nm2', 'GJ_Nm2', 'GA_y_N', 'GA_z_N')],
                                   rigidities, rtol=1e-10)

    def test_collinear_load_section_only_needs_requested_resultants(self):
        points = np.array([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        f = load_forces(points, np.zeros(3), [0., 0., 1000.], [0., 1000., 0.])
        np.testing.assert_allclose(f.sum(0), [0., 0., 1000.], atol=1e-10)
        np.testing.assert_allclose(np.cross(points, f).sum(0), [0., 1000., 0.], atol=1e-10)
        with self.assertRaisesRegex(ValueError, 'cannot transmit'):
            load_forces(points, np.zeros(3), np.zeros(3), [1000., 0., 0.])

    def test_submicron_row_offset_retains_exact_wrench(self):
        points = np.array([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
        ref = np.array([0., 5e-8, 0.])
        forces, moments = load_forces(points, ref, [0., 0., 1000.], [0., 1000., 0.], roundoff_moments=True)
        np.testing.assert_allclose(forces.sum(0), [0., 0., 1000.], atol=1e-10)
        np.testing.assert_allclose(moments.sum(0)+np.cross(points-ref, forces).sum(0), [0., 1000., 0.], atol=1e-10)
        with self.assertRaisesRegex(ValueError, 'cannot transmit'):
            load_forces(points, ref, [0., 0., 1000.], [1000., 0., 0.], roundoff_moments=True)

    def test_static_reader_uses_grid_ids_and_allows_blank_total_density(self):
        m = BDF(debug=False); m.add_grid(10, [0., 0., 0.]); m.add_grid(20, [1., 0., 0.])
        displacement = SimpleNamespace(isubcase=1, node_gridtype=np.array([[10, 1], [20, 1]]),
            data=np.array([[[0., 0., 0., 0., 0., 0.], [0., 0., .001, 0., 0., 0.]]]))
        reactions = SimpleNamespace(isubcase=1, node_gridtype=np.array([[10, 1]]),
            data=np.array([[[0., 0., -1000., 0., 1000., 0.]]]))
        energy = SimpleNamespace(isubcase=1, element=np.array([[100000000]]),
            data=np.array([[[.5, 100., np.nan]]]))
        output = SimpleNamespace(displacements={1: displacement}, spc_forces={1: reactions},
            op2_results=SimpleNamespace(strain_energy=SimpleNamespace(shell={1: energy})))
        case = dict(directory='unused', model=m, loads=[dict(subcase=1, object='wing', kind=0, factor=1.,
            reference=[1., 0., 0.], force=[0., 0., 1000.], moment=[0., 0., 0.],
            nodes=[20], forces=[[0., 0., 1000.]], nodal_moments=[[0., 0., 0.]])])
        with patch('Nastran.equivalent_plate_static._op2', return_value=output):
            result = read_static(case)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['fields'][1][0][20], 1)

    def test_shared_property_does_not_merge_body_and_carrythrough(self):
        b = EquivalentBuilder.__new__(EquivalentBuilder)
        b.owner_cache = {}
        b.source_roles = {1: ('internal_fuselage_longitudinal_box', ['fuselage']),
                          2: ('internal_wing_root_carrythrough_web', ['fuselage', 'r_wing'])}
        self.assertEqual(b.owner(1), 'body')
        self.assertEqual(b.owner(2), 'main_carrythrough')

    def test_physical_parameter_export_handles_real_pbeam_station_arrays(self):
        m = two_faces()
        m.add_grid(7, [0., 0., 0.]); m.add_grid(8, [0., 1., 0.])
        m.add_pbeam(3, 1, [0., 1.], ['YES', 'YES'], [.001, .001],
                    [1e-6, 1e-6], [2e-6, 2e-6], [0., 0.], [3e-6, 3e-6])
        m.add_cbeam(3, 3, [7, 8], [0., 0., 1.], None); m.cross_reference()
        b = EquivalentBuilder.__new__(EquivalentBuilder)
        b.original = m; b.owner = lambda eid: 'l_wing'
        b.source_roles = {eid: ('spar' if e.type == 'CBEAM' else 'skin', ['l_wing'])
                          for eid, e in m.elements.items()}
        b.source_data = {eid: element_mass(m, e) for eid, e in m.elements.items()}
        rows = b.physical_parameter_groups()
        beam = next(r for r in rows if r['element_type'] == 'CBEAM')
        self.assertEqual(beam['beam_area_m2'], [.001, .001])
        self.assertEqual(beam['beam_I12_m4'], [0., 0.])
        self.assertAlmostEqual(sum(r['source_mass_kg'] for r in rows), 6.75)

    def test_closed_frames_exclude_open_and_nonplanar_fragments(self):
        model = BDF(debug=False); roles = {}
        for x in (0., 1., 2.):
            ids = []
            for y, z in ((-1., -1.), (1., -1.), (1., 1.), (-1., 1.)):
                n = len(model.nodes)+1; ids.append(n); model.add_grid(n, [x, y, z])
            for a, b in zip(ids, ids[1:]+ids[:1]):
                e = len(model.elements)+1
                model.add_cbeam(e, 1, [a, b], [1., 0., 0.], None)
                roles[e] = ('internal_fuselage_frame', ['fuselage'])
        for p in ([3., -1., -1.], [3., 1., -1.], [4., 1., 1.]):
            model.add_grid(len(model.nodes)+1, p)
        for a, b in ((13, 14), (14, 15)):
            e = len(model.elements)+1; model.add_cbeam(e, 1, [a, b], [1., 0., 0.], None)
            roles[e] = ('internal_fuselage_frame', ['fuselage'])
        frames = body_frames(SimpleNamespace(original=model, source_roles=roles))
        self.assertEqual([r['x'] for r in frames], [0., 1., 2.])

    def test_frame_section_connection_retains_only_six_global_motions(self):
        m = BDF(debug=False)
        for n, p in enumerate(([0., -1., 0.], [1., -1., 0.], [1., 1., 0.], [0., 1., 0.],
                               [0., 0., 1.], [1., 0., 1.]), 1):
            m.add_grid(n, p)
        m.add_cquad4(1, 1, [1, 2, 3, 4]); m.add_cbeam(2, 2, [5, 6], [0., 1., 0.], None)
        m.add_rbe2(10, 5, '123', [1, 2, 3, 4])
        b = EquivalentBuilder.__new__(EquivalentBuilder); b.model = m
        connected, result = b.structural_motion_audit()
        self.assertEqual(connected, 1)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['admissible_rigid_motions'], 6)

    def test_carry_remesh_covers_its_full_actual_footprint(self):
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        b = EquivalentBuilder.__new__(EquivalentBuilder)
        b.model = BDF(debug=False); b.nodes = {}; b.roles = {}; b.spacing = .3
        p = np.array([[[0., 0., 0.], [2., 0., 0.], [2., 1., 0.]],
                      [[0., 0., 0.], [2., 1., 0.], [0., 1., 0.]]])
        b.actual_carry = {'main_carrythrough': Polygon([(0., 0.), (2., 0.), (2., 1.), (0., 1.)])}
        b.carry_surfaces = {'main_carrythrough': (p, STRtree([Polygon(a[:, :2]) for a in p]), .004)}
        b.remesh_carrythrough()
        self.assertAlmostEqual(b.mesh_cleanup[0]['mesh_area_m2'], 2.)
        self.assertAlmostEqual(max(g.xyz[0] for g in b.model.nodes.values()), 2.)
        self.assertLess(b.mesh_cleanup[0]['relative_area_difference'], 1e-10)


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name); (self.parent/'source').mkdir()
        self.config = ProjectConfig.from_dict(dict(analysis_solution='equivalent_plate_structure',
            output_dir=str(self.parent/'MA37_equivalent_plate_structure'),
            equivalent_plate_structure=dict(source_result_dir=str(self.parent/'source'), target_edge_m=.3,
                normal_modes=50, static_equivalence_limit=.1),
            nastran_command_args=['sysfield=mapio=no,report=yes,timing=yes']))

    def test_independent_entry_precedes_general_generation(self):
        import main
        with patch('Nastran.equivalent_plate_structure.run_equivalent', return_value={'status': 'sentinel'}) as f:
            self.assertEqual(main.run_case_from_config(self.config, run_sol144=True), {'status': 'sentinel'})
            f.assert_called_once_with(self.config, run_requested=True)

    def test_source_overlap_and_unknown_mass_are_rejected(self):
        self.config.output_dir = str(self.parent/'source')
        with self.assertRaisesRegex(ValueError, 'fixed'):
            settings(self.config)
        self.config.output_dir = str(self.parent/'MA37_equivalent_plate_structure')
        self.config.active_mass_case = 'payload'
        with self.assertRaisesRegex(ValueError, 'material mass'):
            settings(self.config)

    def test_no_run_only_prepares_reference_and_never_solves(self):
        fake = SimpleNamespace(prepare_panels=lambda: None, original=object(), source_total=Moments())
        fake.source_total.add(1., np.zeros(3), np.eye(3))
        with patch('Nastran.equivalent_plate_structure.EquivalentBuilder', return_value=fake), \
             patch('Nastran.equivalent_plate_structure.body_reference', return_value=(object(), [])), \
             patch('Nastran.equivalent_plate_structure.body_fixture', return_value=([], {'frame_x_m': 0.})), \
             patch('Nastran.equivalent_plate_structure.body_tests', return_value=[]), \
             patch('Nastran.equivalent_plate_structure.clean_model', return_value=object()), \
             patch('Nastran.equivalent_plate_structure.surface_tests', return_value=([], {})), \
             patch('Nastran.equivalent_plate_structure.prepare_static', return_value={}), \
             patch('Nastran.equivalent_plate_structure.publish'), \
             patch('Nastran.equivalent_plate_structure.native_job', side_effect=AssertionError('unexpected solver')):
            result = run_equivalent(self.config)
            self.assertEqual(result['status'], 'PREPARED_REFERENCE_NOT_RUN')
            self.assertEqual(result['solver_calls'], 0)

    def test_reference_failure_cannot_be_reported_as_modal_success(self):
        with patch('Nastran.equivalent_plate_structure.EquivalentBuilder', side_effect=ValueError('bad source')), \
             patch('Nastran.equivalent_plate_structure.publish'):
            result = run_equivalent(self.config, run_requested=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['modal_status'], 'NOT_RUN')
        self.assertEqual(result['solver_calls'], 0)

    def test_static_gate_uses_compliance_not_old_frequencies(self):
        a = dict(matrices={'wing': np.eye(2)})
        b = dict(matrices={'wing': np.eye(2)*1.2})
        rows = compare_static(a, b, [], [])
        self.assertEqual(rows[0]['status'], 'EQUIVALENCE_TARGET_NOT_MET')

    def test_descriptions_do_not_present_unprepared_files_as_current_results(self):
        root = self.parent/'MA37_equivalent_plate_structure'
        (root/'results_analysis').mkdir(parents=True)
        state = dict(status='PREPARED_REFERENCE_NOT_RUN', source_structure=str(self.parent/'source/structure.bdf'),
                     input_status='NOT_RUN', modal_status='NOT_RUN', cases={})
        write_descriptions(root, state)
        description = root/'results_analysis/文件说明.txt'
        self.assertNotIn(str(root/'structure.bdf'), description.read_text(encoding='utf-8'))
        state.update(status='FAIL', input_status='PASS', cases=dict(equivalent_sol101=dict(
            native_status='PASS', numerical_status='PASS')))
        write_descriptions(root, state)
        text = description.read_text(encoding='utf-8')
        self.assertIn(str(root/'structure.bdf'), text)
        self.assertIn(str(root/'equivalent_sol101/main_sol101.op2'), text)
        self.assertIn('NOT_RUN', text)

    def test_static_case_references_the_single_root_structure(self):
        m = two_faces()
        root = self.parent/'MA37_equivalent_plate_structure'; root.mkdir()
        source = root/'structure.bdf'; m.write_bdf(str(source), size=16)
        load = dict(object='wing', kind=0, factor=1., nodes=[2], forces=[[0., 0., 1000.]],
                    nodal_moments=[[0., 0., 0.]])
        case = root/'equivalent_sol101'
        prepare_static(case, m, [1], [load], structure_path=source)
        text = (case/'main_sol101.bdf').read_text()
        self.assertIn("INCLUDE '../structure.bdf'", text)
        self.assertIn("INCLUDE 'conditions.bdf'", text)
        self.assertFalse((case/'structure.bdf').exists())

    def test_native_reuse_rechecks_output_and_stale_input_runs_once(self):
        root = self.parent/'reference_sol101'; root.mkdir()
        (root/'main_sol101.bdf').write_text("INCLUDE 'structure.bdf'\n")
        (root/'structure.bdf').write_text('GRID,1,,0.,0.,0.\n')
        summary = dict(cases={}, solver_calls=0)
        with patch('Nastran.equivalent_plate_static.fresh_native', return_value=True), \
             patch('Nastran.equivalent_plate_static.check_native') as check, \
             patch('Nastran.equivalent_plate_static.run_nastran') as solver:
            self.assertTrue(native_job(root, self.config, 101, summary)['reused_native'])
            self.assertEqual(check.call_count, 1)
            solver.assert_not_called()
        summary = dict(cases={}, solver_calls=0)
        with patch('Nastran.equivalent_plate_static.fresh_native', side_effect=[False, True]), \
             patch('Nastran.equivalent_plate_static.check_native'), \
             patch('Nastran.equivalent_plate_static.run_nastran',
                   return_value=SimpleNamespace(returncode=0, timed_out=False, has_fatal=False)) as solver:
            self.assertFalse(native_job(root, self.config, 101, summary)['reused_native'])
            solver.assert_called_once()
            self.assertEqual(summary['solver_calls'], 1)

    def test_indefinite_coupling_notice_requires_positive_full_abd_and_mid4_only(self):
        root = self.parent/'MA37_equivalent_plate_structure'; root.mkdir()
        case = root/'equivalent_sol101'; case.mkdir()
        m = BDF(debug=False); H = np.diag([100., 110., 40., 30., 32., 12., 20., 21.])
        H[0, 4] = H[4, 0] = H[1, 3] = H[3, 1] = .3
        add_generalized_shell(m, 1, 1., H, .3)
        m.write_bdf(str(root/'structure.bdf'), size=16)
        warning = (' *** USER WARNING MESSAGE 9994 (BULFUN)\n MAT2 with MID=100007 near line 1\n'
                   ' The Material Property Matrix is not positive definite.\n')
        self.assertEqual(review_mat2_warnings(case, warning)['checked_full_ABD_properties'], 1)
        with self.assertRaisesRegex(ValueError, 'coupling-only'):
            review_mat2_warnings(case, warning.replace('100007', '100004'))


if __name__ == '__main__':
    unittest.main()
