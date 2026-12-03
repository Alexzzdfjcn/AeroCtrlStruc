"""九点快检的合成夹具；禁止启动任何外部几何程序或求解器。"""

import contextlib
import copy
import io
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF, read_bdf
from pyNastran.bdf.case_control_deck import CaseControlDeck

from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
from DOE_Calcu_process import ma37b_morph_cbaero as aero
from DOE_Calcu_process.ma37b_morph_screening_results import comparisons
from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
from Nastran.reference_material_mass import assign_reference_mass, check_reference_mass, reference_element_masses
from Nastran.sculptor_material_map import CORNERS, SculptorMaterialMap, polar_rotation
from project_io.cbaero_fem_reader import CbaeroSurface


class MorphScreeningTests(unittest.TestCase):
    def setUp(self):
        self.external = patch.object(screening, 'run_bat', side_effect=AssertionError('测试禁止外部调用'))
        self.external.start()
        self.addCleanup(self.external.stop)

    def field(self):
        cp = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.)
                       for x in np.linspace(0., 1., 6)])
        body = SculptorBodyMap(cp, [20., 30., -10.])
        a = CORNERS.astype(float)
        b = a.copy()
        b[:, 0] += .08*a[:, 1]*a[:, 2]
        b[:, 2] += .06*a[:, 0]*a[:, 1]
        return screening.CombinedMap(body, SculptorMaterialMap([('wing', a, b)]))

    def test_nine_points_plus_readonly_reference_and_corner_numbering(self):
        table = screening.points_table()
        self.assertEqual(len(table), 10)
        self.assertEqual(table[0], dict(name='M00_ref', parameters=[0., 0., 0.], reuse_only=True))
        self.assertEqual(table[1]['parameters'], [0., 1250., 2.5])
        self.assertEqual({tuple(p['parameters']) for p in table[2:]},
                         set(product((-40., 40.), (0., 2500.), (-25., 30.))))
        self.assertEqual(table[2]['name'], 'M02_m40_0_m25')
        self.assertEqual(table[-1]['name'], 'M09_p40_2500_p30')
        self.assertEqual(len({p['name'] for p in table}), 10)

    def test_combined_field_is_additive_and_analytic_jacobian_matches_difference(self):
        field = self.field()
        points = np.array([[.2, .3, .4], [.65, .7, .8]])
        mapped, jacobian = field.apply(points, jacobian=True)
        np.testing.assert_allclose(mapped, field.body.apply(points)+field.morph.apply(points)-points, atol=1e-14)
        self.assertTrue(np.all(np.linalg.det(jacobian) > 0))
        for axis in range(3):
            h = np.eye(3)[axis]*1e-6
            numerical = (field.apply(points+h)-field.apply(points-h))/(2e-6)
            np.testing.assert_allclose(numerical, jacobian[:, :, axis], atol=1e-9)
        serial = field.morph.apply(field.body.apply(points))
        self.assertGreater(np.max(np.abs(serial-mapped)), 1e-4)

    def test_explicit_zero_controls_and_body_first_order_match_workflow(self):
        names = ['Lhead', 'Hbody', 'Wbody', 'L_m_wing_SF_deg', 'R_m_wing_SF_deg',
                 'L_m_wing_HL', 'R_m_wing_HL', 'L_tail_deg', 'R_tail_deg',
                 'LElev', 'Elev_deg', 'L_aileron_deg', 'R_aileron_deg']
        with patch.object(screening, 'source_groups', return_value=names):
            values = screening.parameters(screening.points_table()[-1])
            reverse = screening.parameters(screening.points_table()[-1], morph_first=True)
        self.assertEqual(list(values)[:3], ['Lhead', 'Hbody', 'Wbody'])
        self.assertEqual(list(reverse)[-3:], ['Lhead', 'Hbody', 'Wbody'])
        self.assertEqual(values, reverse)
        for key in ('LElev', 'Elev_deg', 'L_aileron_deg', 'R_aileron_deg'):
            self.assertEqual(values[key], 0.)
        for key, expected in zip(screening.MORPH_NAMES, (40., 2500., 30.)):
            self.assertEqual(values['L_'+key], expected)
            self.assertEqual(values['R_'+key], expected)

    def test_oriented_area_distinguishes_reversed_facet_from_positive_area_magnitude(self):
        class Identity:
            def apply(self, points, *, jacobian=False):
                points = np.asarray(points, float)
                return (points, np.broadcast_to(np.eye(3), (len(points), 3, 3))) if jacobian else points

        def mesh(xyz):
            return CbaeroSurface(np.arange(1, 4), np.array(xyz, float), np.array([17]),
                                 np.array([[1, 2, 3]]), np.array([5]))

        original = mesh(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
        reversed_mesh = mesh(((0., 0., 0.), (0., 1., 0.), (1., 0., 0.)))
        self.assertGreater(screening.triangle_geometry(reversed_mesh)[0][0], 0.)
        check = screening.oriented_area_check(Identity(), original, reversed_mesh)
        self.assertEqual(check['status'], 'FAIL')
        self.assertEqual(check['nonpositive_faces'][0]['triangle_id'], 17)
        self.assertEqual(check['nonpositive_oriented_triangles'], 1)
        self.assertEqual(screening.oriented_area_check(Identity(), original, original)['status'], 'PASS')

    def test_vertex_links_reject_a_pinched_surface_with_closed_edges(self):
        tetra = np.array([[1, 3, 2], [1, 2, 4], [2, 3, 4], [3, 1, 4]])
        simple = CbaeroSurface(np.arange(1, 5), np.zeros((4, 3)), np.arange(4), tetra, np.ones(4))
        self.assertEqual(screening.vertex_manifold(simple), dict(nonmanifold_vertices=0, connected_components=1))
        second = tetra.copy()
        second[second != 1] += 3
        pinched = CbaeroSurface(np.arange(1, 8), np.zeros((7, 3)), np.arange(8),
                                np.vstack([tetra, second]), np.ones(8))
        self.assertTrue(all(len(v) == 2 for v in screening.edge_incidence(pinched).values()))
        self.assertEqual(screening.vertex_manifold(pinched)['nonmanifold_vertices'], 1)

    def test_frozen_reference_uses_inverse_body_and_chain_rule(self):
        field = self.field()
        points = np.array([[.2, .3, .4], [.65, .7, .8]])
        frozen = field.body.apply(points)
        np.testing.assert_allclose(screening.inverse_body(field.body, frozen), points, atol=1e-12)
        mapping = screening.FromFrozenMap(field)
        mapped, jacobian = mapping.apply(frozen, jacobian=True)
        np.testing.assert_allclose(mapped, field.apply(points), atol=1e-12)
        for axis in range(3):
            h = np.eye(3)[axis]*1e-6
            np.testing.assert_allclose((mapping.apply(frozen+h)-mapping.apply(frozen-h))/(2e-6),
                                       jacobian[:, :, axis], atol=2e-9)
        rotation = polar_rotation(jacobian)
        np.testing.assert_allclose(rotation@np.swapaxes(rotation, 1, 2),
                                   np.broadcast_to(np.eye(3), rotation.shape), atol=1e-13)

    def test_inverse_body_recovers_points_expanded_outside_original_cage(self):
        cp = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.)
                       for x in np.linspace(0., 1., 6)])
        body = SculptorBodyMap(cp, [-520., 300., 200.])
        original = np.array([[0., 0., .2], [.02, .5, .5], [.6, .8, 1.], [1., 1., 1.]])
        mapped = body.apply(original)
        self.assertTrue(np.all(np.any((mapped < body.lo) | (mapped > body.hi), axis=1)))
        recovered = screening.inverse_body(body, mapped)
        self.assertLess(float(np.linalg.norm(recovered-original, axis=1).max()), 1e-12)
        self.assertGreater(float(np.linalg.norm(recovered-mapped, axis=1).min()), .1)

    def test_inverse_body_leaves_true_exterior_points_and_rejects_nonfinite_input(self):
        body = self.field().body
        points = np.array([[2., 2., 2.], [-2., -2., -2.]])
        np.testing.assert_array_equal(screening.inverse_body(body, points), points)
        with self.assertRaisesRegex(ValueError, '非有限'):
            screening.inverse_body(body, [[np.nan, 0., 0.]])

    def test_positive_individual_maps_cannot_hide_a_folded_combined_field(self):
        class Affine:
            def __init__(self, matrix):
                self.matrix = np.asarray(matrix)

            def apply(self, points, *, jacobian=False):
                points = np.asarray(points, float)
                mapped = points@self.matrix.T
                return (mapped, np.broadcast_to(self.matrix, (len(points), 3, 3))) if jacobian else mapped

        # 两个单独行列式均正，叠加后的 x 向伸缩为负。
        field = screening.CombinedMap(Affine(np.diag([.4, 1., 1.])), Affine(np.diag([.4, 1., 1.])))
        with self.assertRaisesRegex(ValueError, '非正雅可比'):
            field.apply([[.2, .3, .4]])

    def test_reference_element_mass_and_zero_mass_intrinsic_inertia_readback(self):
        model = BDF(debug=False)
        for n, p in enumerate(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), 1):
            model.add_grid(n, p)
        model.add_mat1(1, 7e10, None, .3, rho=2700.)
        model.add_pshell(1, 1, .01, mid2=1, mid3=1)
        model.add_ctria3(11, 1, [1, 2, 3])
        model.sol = 103
        model.case_control_deck = CaseControlDeck(['TITLE = synthetic', 'SUBCASE 1'])
        masses = reference_element_masses(model)
        model.nodes[2].xyz[0] = 2.
        assign_reference_mass(model, masses)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'synthetic.bdf'
            model.write_bdf(path, size=16, is_double=True)
            checked = read_bdf(path, xref=False, debug=False)
            result = check_reference_mass(checked, masses)
        self.assertEqual(result['mass_properties']['mass_kg'], sum(masses.values()))
        self.assertLessEqual(result['maximum_element_mass_relative_error'], 1e-10)
        self.assertTrue(all(c.mass == 0. for c in checked.masses.values()))
        self.assertEqual(checked.case_control_deck.subcases[0].get_parameter('NSM')[0], 19103)
        checked.nsms[19103][0].value *= 1.001
        with self.assertRaisesRegex(ValueError, 'not conserved'):
            check_reference_mass(checked, masses)

    def test_conserved_writer_keeps_untouched_normal16_grids_bitexact(self):
        from DOE_Calcu_process.ma37b_morph_mass_io import write_conserved_input
        model = BDF(debug=False)
        points = ((23.3674520761127, -1.468348796173, -.6915807077268),
                  (23.4924520761127, -1.468348796173, -.6915807077268),
                  (23.3674520761127, -.468348796173, -.6915807077268))
        for nid, point in enumerate(points, 1):
            model.add_grid(nid, point)
        model.add_mat1(1, 7e10, None, .3, rho=2700.)
        model.add_pshell(1, 1, .01, mid2=1, mid3=1)
        model.add_ctria3(11, 1, [1, 2, 3])
        model.sol = 103
        model.case_control_deck = CaseControlDeck(['TITLE = synthetic precision', 'SUBCASE 1'])
        original = np.array([model.nodes[n].xyz.copy() for n in (1, 2, 3)])
        buffer = io.StringIO()
        model.write_bdf(buffer, size=16, is_double=True, close=False)
        buffer.seek(0)
        truncated = read_bdf(buffer, xref=False, debug=False)
        self.assertFalse(np.array_equal(original, [truncated.nodes[n].xyz for n in (1, 2, 3)]))
        masses = reference_element_masses(model)
        assign_reference_mass(model, masses)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'precision.bdf'
            state = write_conserved_input(model, path, masses)
            restored = read_bdf(path, xref=False, debug=False)
        np.testing.assert_array_equal(original, [restored.nodes[n].xyz for n in (1, 2, 3)])
        self.assertLessEqual(state['maximum_element_mass_relative_error'], 1e-10)
        self.assertEqual(state['mass_properties']['mass_kg'], sum(masses.values()))

    def test_steiner_point_mass_and_frd_tensor_match_independent_pair_formula(self):
        intrinsic = np.array([[2., .2, .3], [.2, 3., .4], [.3, .4, 4.]])
        properties = dict(mass_kg=3., cg_m=[1., 2., 3.], inertia_cg_kg_m2=intrinsic.tolist())
        actual = screening.combine_mass(properties, mass_ns=2., x_ns=4.)
        center = np.array([2.2, 1.2, 1.8])
        separation = np.array([3., -2., -3.])
        inertia = intrinsic+6/5*(np.dot(separation, separation)*np.eye(3)-np.outer(separation, separation))
        rotation = np.diag([-1., 1., -1.])
        self.assertEqual(actual['mass_kg'], 5.)
        np.testing.assert_allclose(actual['cg_basic_m'], center, atol=1e-14)
        np.testing.assert_allclose(actual['inertia_cg_frd_kg_m2'], rotation@inertia@rotation.T, atol=1e-14)
        self.assertTrue(np.all(np.linalg.eigvalsh(actual['inertia_cg_frd_kg_m2']) > 0))
        self.assertEqual(screening.mass_comparison(properties, properties)['delta_combined_cg_basic_m'], [0., 0., 0.])

    def test_geometry_csv_has_ten_rows_tensor_cross_terms_and_reference_deltas(self):
        from DOE_Calcu_process.ma37b_morph_screening_reports import rows_from_state
        properties = dict(
            bare_structure=dict(mass_kg=3., cg_basic_m=[1., 2., 3.], cg_frd_m=[-1., 2., -3.],
                                inertia_cg_frd_kg_m2=[[2., .2, .3], [.2, 3., .4], [.3, .4, 4.]]),
            combined=dict(mass_kg=5., cg_basic_m=[2., 1., 2.], cg_frd_m=[-2., 1., -2.],
                          inertia_cg_frd_kg_m2=[[4., .4, .6], [.4, 6., .8], [.6, .8, 8.]]))
        state = dict(points=screening.points_table(), cases={})
        for point in state['points']:
            state['cases'][point['name']] = dict(mass_properties=copy.deepcopy(properties))
        changed = state['cases']['M01_center']['mass_properties']['combined']['inertia_cg_frd_kg_m2']
        changed[0][2] = changed[2][0] = .7
        rows = rows_from_state(state)
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]['case'], 'M00_ref')
        self.assertEqual(rows[1]['tail_deg'], 2.5)
        self.assertEqual(rows[0]['bare_Ixy_tensor_kg_m2'], .2)
        self.assertEqual(rows[0]['combined_Ixz_tensor_kg_m2'], .6)
        self.assertAlmostEqual(rows[1]['delta_combined_Ixz_tensor_kg_m2'], .1)

    def test_reference_total_accepts_roundoff_without_changing_element_masses(self):
        cp = np.array([[x, y, z] for z in (0., 1.) for y in (0., 1.)
                       for x in np.linspace(0., 1., 6)])
        body = SculptorBodyMap(cp, [0., 0., 0.])
        model = BDF(debug=False)
        model.add_grid(1, [.2, .3, .4])
        properties = dict(mass_kg=screening.MASS, cg_m=[.2, .3, .4],
                          inertia_cg_kg_m2=np.eye(3).tolist())
        for delta, status in ((np.spacing(screening.MASS), 'PASS'), (5e-10, 'PASS'),
                              (2e-9, 'MASS_TOTAL_MISMATCH')):
            total = screening.MASS+delta
            ledger = {11: total}
            with self.subTest(delta=delta), \
                 patch('pyNastran.bdf.bdf.read_bdf', side_effect=[model, copy.deepcopy(model)]), \
                 patch('Nastran.reference_material_mass.reference_element_masses', return_value=ledger), \
                 patch('Nastran.reference_material_mass.mass_moments', return_value=properties), \
                 patch.object(screening, 'read_json', return_value=dict(mass_kg=screening.MASS)), \
                 patch.object(screening.np, 'savez'):
                _, retained, _, actual = screening.prepare_reference(body)
            self.assertEqual(actual['status'], status)
            self.assertEqual(actual['frozen_mass_difference_kg'], total-screening.MASS)
            self.assertEqual(retained, {11: total})

    def test_containment_group_statistics_and_exact_inherited_sample_comparison(self):
        from DOE_Calcu_process.ma37b_morph_containment import compare_artifacts, group_rows
        baseline = {(13000006, 101, 0): ((23.477, 1., 2.), -.06566),
                    (13000007, 102, 1): ((23.477, 2., 3.), -.05886)}
        same = compare_artifacts(copy.deepcopy(baseline), baseline)
        self.assertTrue(same['sample_identity_match'])
        self.assertTrue(same['exact_sample_margin_match'])
        self.assertEqual(same['maximum_margin_increment_m'], 0.)
        changed = copy.deepcopy(baseline)
        key = (13000006, 101, 0)
        changed[key] = (changed[key][0], changed[key][1]+1e-12)
        increment = compare_artifacts(changed, baseline)
        self.assertFalse(increment['exact_sample_margin_match'])
        self.assertGreater(increment['maximum_margin_increment_m'], 0.)
        changed[key] = ((23.478, 1., 2.), baseline[key][1])
        self.assertFalse(compare_artifacts(changed, baseline)['sample_identity_match'])
        changed.pop(key)
        self.assertFalse(compare_artifacts(changed, baseline)['sample_identity_match'])
        rows = {1: dict(pid=1, failed_samples=1, minimum_margin_m=-.01),
                2: dict(pid=2, failed_samples=2, minimum_margin_m=-.04),
                3: dict(pid=3, failed_samples=0, minimum_margin_m=.02)}
        combined = group_rows(rows, (1, 2))
        self.assertEqual(combined['failed_samples'], 3)
        self.assertEqual(combined['minimum_margin_m'], -.04)
        self.assertEqual(combined['status'], 'FAIL')
        self.assertEqual(group_rows(rows, (3,))['status'], 'PASS')

    def test_freeze_checks_every_required_field_exactly(self):
        valid = dict(status='ADOPTED_DISCRETE_BASELINE', parameters_mm=list(screening.BODY),
                     mass_struct_kg=screening.MASS, mass_ns_kg=4000., x_ns_m=7.35)
        screening.validate_freeze(valid)
        for key in valid:
            value = dict(valid)
            value[key] = None
            with self.subTest(key=key), self.assertRaises(ValueError):
                screening.validate_freeze(value)

    def test_cli_rejects_missing_unknown_and_unauthorized_run_stages(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in ([], ['--stage', 'unknown'], ['--stage', 'precheck', '--cases', '2']):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    screening.build_parser().parse_args(args)
                self.assertEqual(error.exception.code, 2)
            for args in (['--stage','precheck','--resume'], ['--stage','evaluate','--postprocess-only'],
                         ['--stage','cbaero','--postprocess-only','--run']):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    screening.main(args)
        self.assertTrue(screening.build_parser().parse_args(['--stage', 'precheck', '--run']).run)

    def test_interface_only_never_dispatches_precheck(self):
        with patch.object(screening, 'run_precheck') as precheck, \
             patch.object(aero, 'run_cbaero_stage', return_value=dict(status='PREPARED_NOT_RUN')) as cb, \
             patch.object(aero, 'run_evaluate_stage', return_value=dict(status='PREPARED_NOT_RUN')) as ev, \
             contextlib.redirect_stdout(io.StringIO()):
            for stage in ('cbaero', 'evaluate'):
                self.assertEqual(screening.main(['--stage', stage]), 0)
            cb.assert_called_once_with(False, False, False)
            ev.assert_called_once_with(False, False)
        precheck.assert_not_called()

    def test_cbaero_and_evaluate_run_resume_dispatch(self):
        with patch.object(aero, 'run_cbaero_stage', return_value=dict(status='CBAERO_9PT_PASS')) as cb, \
             patch.object(aero, 'run_evaluate_stage', return_value=dict(status='SCREENING_COMPLETE')) as ev, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(screening.main(['--stage','cbaero','--run','--resume']), 0)
            cb.assert_called_once_with(True, True, False)
            self.assertEqual(screening.main(['--stage','evaluate','--run','--resume']), 0)
            ev.assert_called_once_with(True, True)

    def test_evaluate_closeout_preserves_cumulative_calls_and_source_failure(self):
        for changed in (False, True):
            with self.subTest(source_changed=changed), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary); analysis=root/'results_analysis'; analysis.mkdir()
                calls=dict(Sculptor=27,CBAERO=189,MATLAB=1,Nastran=0,Pointwise=0,Fluent=0,SSH=0)
                screening.write_json(analysis/'cbaero_9pt_summary.json',dict(status='CBAERO_9PT_PASS',external_calls=calls))
                screening.write_json(analysis/'screening_9pt_summary.json',dict(status='SCREENING_9PT_EVALUATED',
                    checkpoint_reused_cases=100,computed_cases_this_invocation=0))
                with patch.object(aero,'geometry_state'), patch.object(screening,'OUTPUT',root), \
                     patch.object(screening,'ANALYSIS',analysis), \
                     patch.object(screening,'source_snapshot',side_effect=[{'source':(1,1)},{'source':(1,2 if changed else 1)}]), \
                     patch.object(aero.shutil,'which',return_value='matlab.exe'), \
                     patch.object(aero.subprocess,'run') as run, \
                     patch('DOE_Calcu_process.ma37b_morph_screening_results.write_screening_artifacts') as report:
                    result=aero.run_evaluate_stage(True,True)
                self.assertEqual(result['stage'],'evaluate')
                self.assertEqual(result['external_calls'],dict(calls,MATLAB=2))
                self.assertEqual(result['this_invocation_external_calls']['CBAERO'],0)
                self.assertEqual(result['this_invocation_external_calls']['Sculptor'],0)
                self.assertEqual(result['computed_cases_this_invocation'],0)
                self.assertEqual(screening.read_json(analysis/'analysis_summary.json')['stage'],'evaluate')
                self.assertEqual('FAILED' in result['status'],changed)
                self.assertEqual(report.call_count,0 if changed else 1)
                run.assert_called_once()

    def test_common_reference_conserves_full_wrench_and_alpha_origin(self):
        source = dict(sref=31., cref=4., bref=13., cg=[16., .3, .8], alpha0=.12)
        target = dict(sref=42., cref=5., bref=11., cg=[14., -.2, .5], alpha0=.2)
        matrix = aero.coefficient_matrix(np.linspace(-.7, 1.1, 15))
        actual = aero.common_reference(matrix, source, target)
        for alpha, de, beta, da in ((.3,-.1,.02,.04), (-.1,.2,-.03,0.)):
            c = matrix@np.array([1,alpha-source['alpha0'],de,beta,da])
            d = actual@np.array([1,alpha-target['alpha0'],de,beta,da])
            force = source['sref']*c[:3]
            moment = source['sref']*np.array([source['bref'],source['cref'],source['bref']])*c[3:]
            arm = np.diag([-1.,1.,-1.])@(np.array(source['cg'])-target['cg'])
            np.testing.assert_allclose(target['sref']*d[:3], force, atol=1e-13)
            np.testing.assert_allclose(target['sref']*np.array([target['bref'],target['cref'],target['bref']])*d[3:],
                                       moment+np.cross(arm,force), atol=1e-12)
        self.assertNotEqual(actual[3,0], 0.)
        np.testing.assert_allclose(aero.common_reference(actual,target,source), matrix, atol=1e-14)

    def test_common_delta_zero_and_anchor_identity(self):
        ref = dict(sref=30.,cref=4.,bref=10.,cg=[13.,0.,.3],alpha0=.1)
        base = aero.coefficient_matrix(np.arange(15.)/11)
        delta = aero.common_reference(base,ref,ref)-base
        np.testing.assert_array_equal(delta,np.zeros((6,5)))
        anchor = np.arange(30.).reshape(6,5)/9
        np.testing.assert_array_equal(anchor+delta,anchor)

    def test_delta_after_reference_conversion_conserves_physical_force_and_moment(self):
        src = dict(sref=33.,cref=6.,bref=12.,cg=[14.,.02,.4],alpha0=.15)
        ref = dict(sref=39.,cref=5.,bref=14.,cg=[16.,-.01,.7],alpha0=.21)
        native = aero.coefficient_matrix(np.linspace(-1.,2.,15))
        base = aero.coefficient_matrix(np.linspace(-.6,1.4,15))
        common = aero.common_reference(native,src,ref)
        delta = common-base
        x = np.array([1.,.3-ref['alpha0'],.03,.02,-.01])
        f = ref['sref']*(delta@x)[:3]
        original = native@np.array([1.,.3-src['alpha0'],.03,.02,-.01])
        expected = src['sref']*original[:3]-ref['sref']*(base@x)[:3]
        np.testing.assert_allclose(f,expected,atol=1e-13)
        m = ref['sref']*np.array([ref['bref'],ref['cref'],ref['bref']])*(delta@x)[3:]
        arm = np.diag([-1.,1.,-1.])@(np.array(src['cg'])-ref['cg'])
        expected_m = (src['sref']*np.array([src['bref'],src['cref'],src['bref']])*original[3:]
                      +np.cross(arm,src['sref']*original[:3])
                      -ref['sref']*np.array([ref['bref'],ref['cref'],ref['bref']])*(base@x)[3:])
        np.testing.assert_allclose(m,expected_m,atol=1e-12)

    def test_failed_conditions_are_retained_and_never_selected_for_pm(self):
        rows = []
        for source in ('Native_CBAERO','BaseFluent_plus_dCBAERO_Sensitivity'):
            for name,ratio in (('M00_ref',1.),('M01_center',1.1),('M02_corner',1.2)):
                for mach in (.6,1.4,4.,8.,12.):
                    rows.append(dict(source=source,case=name,Mach=mach,LD=ratio*3,LD_ratio=ratio,
                        CD=.1,load_elevator_deg=5.,feasible=True,sigma_max_per_s=-1.,margin_pass=True,
                        no_saturation=True,bounded=True,J_Ck=.5,load_alpha_deg=3.,load_static_margin=.03))
        for r in rows:
            if r['case']=='M02_corner' and r['Mach']==.6:
                r.update(feasible=False,CD=-.01,LD=-30.,LD_ratio=-10.,J_Ck=float('nan'),
                         sigma_max_per_s=float('nan'),no_saturation=False)
        fixed,pm=comparisons(rows,[.2]*5)
        self.assertEqual(len(fixed),6)
        self.assertEqual(len(pm),10)
        bad=next(r for r in fixed if r['case']=='M02_corner')
        self.assertEqual(bad['passed_conditions'],4)
        self.assertEqual(bad['required_conditions'],5)
        self.assertIsNone(bad['K_A'])
        self.assertTrue(all(r['PM_case']=='M01_center' for r in pm if r['Mach']==.6))
        self.assertTrue(all(r['PF_best_in_9pt_case']=='M01_center' for r in pm))

    def test_precheck_without_run_reads_inputs_but_preserves_existing_outputs(self):
        with patch.object(screening, 'check_inputs', return_value=(None, {})), \
             patch.object(screening, 'write_json') as write, patch.object(Path, 'mkdir') as mkdir:
            state = screening.run_precheck(False)
        self.assertEqual(state['status'], 'PREPARED_NOT_RUN')
        self.assertEqual(sum(state['external_calls'].values()), 0)
        write.assert_not_called()
        mkdir.assert_not_called()

    def test_geometry_stage_dispatches_only_geometry_with_requested_run_flag(self):
        with patch.object(screening, 'run_geometry', return_value=dict(status='GEOMETRY_9PT_PASS')) as geometry, \
             patch.object(screening, 'run_precheck') as precheck, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(screening.main(['--stage', 'geometry', '--run']), 0)
            geometry.assert_called_once_with(True)
            precheck.assert_not_called()

    def test_geometry_admission_requires_baseline_and_every_effective_point(self):
        checks = ('surface', 'mapping', 'oriented_area', 'geometry_and_connection',
                  'readback_connection', 'mass_lock', 'containment')
        state = dict(stage='geometry', blocked_reasons=[], reference_material_mass=dict(status='PASS'),
                     cases={p['name']: {key: dict(status='PASS') for key in checks}
                            for p in screening.points_table()})
        self.assertEqual(screening.finalize_state(copy.deepcopy(state))['status'], 'GEOMETRY_9PT_PASS')
        for name in ('M00_ref', 'M08_p40_2500_m25'):
            changed = copy.deepcopy(state)
            changed['cases'][name]['containment']['status'] = 'FAIL'
            result = screening.finalize_state(changed)
            self.assertEqual(result['status'], 'GEOMETRY_9PT_BLOCKED_WITH_REASON')
            self.assertTrue(any(reason.startswith(name+':') for reason in result['blocked_reasons']))


if __name__ == '__main__':
    unittest.main()
