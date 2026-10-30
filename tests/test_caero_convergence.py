
from Nastran.output_layout import open_result
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from shapely.geometry import Polygon
from shapely.ops import triangulate

from Nastran.caero_geometry import fitted_strips
from Nastran.caero_model import CaeroPatch, _surface_spline_nodes, _quality_panel_divisions, patch_box_geometry
from Nastran.caero_convergence import (nested_refinement, coupling_signature, refine_caero,
                                      derivative_convergence_rows, derivative_values)
from Nastran.trim_diagnostics import stability_derivatives, DERIVATIVE_COLUMNS
from config import ProjectConfig


def surface_triangles(polygon):
    return [tuple((x, y, 0.) for x, y in list(t.exterior.coords)[:3])
            for t in triangulate(polygon) if polygon.covers(t)]


class ConvergenceRegressionTests(unittest.TestCase):
    @staticmethod
    def model():
        p = CaeroPatch('elev', 1000, 1, (0.,0.,0.), (0.,1.,0.),
                       1.,1.,2,4,list(range(1000,1008)),1,1,1,1.,
                       span_fractions=[0.,.5,1.],chord_fractions=[0.,.25,.5,.75,1.])
        return SimpleNamespace(patches=[p],spline_structural_nodes={1:[1,2,3,4]})

    def test_boundary_coordinate_noise_does_not_create_micron_strips(self):
        polygon = Polygon([(0., 0.), (4., 0.), (4., .5),
                           (4.00005, .500004), (4., 1.), (0., 1.)])
        strips, _, summary = fitted_strips(surface_triangles(polygon))
        self.assertLessEqual(len(strips), 2)
        self.assertGreater(min(s[1]-s[0] for s in strips), .1)
        self.assertLess(summary['area_error_ratio'], .03)
        self.assertLess(summary['boundary_fit_error_ratio'], .01)

    def test_spline_sampling_is_independent_of_aero_discretization(self):
        nodes = [SimpleNamespace(structural_nid=i*10+j+1, xyz=(j*.1, i*.1, 0.))
                 for i in range(11) for j in range(11)]
        def patch(n):
            return CaeroPatch('elev', 1, 1, (0.,0.,0.), (0.,1.,0.),
                              1.,1.,n,n,list(range(1,n*n+1)),1,1,1,1.)
        self.assertEqual(_surface_spline_nodes(nodes, patch(2)),
                         _surface_spline_nodes(nodes, patch(8)))

    def test_stale_gui_cleanup_is_limited_to_known_output_files(self):
        from Nastran.analysis_sequence import remove_obsolete_gui_files
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ('main_sol144_gui.bdf', 'structure_model_gui.bdf')
            for name in (*names, 'main_sol144.bdf', 'user_notes.bdf'):
                (root/name).write_text('keep unless obsolete')
            remove_obsolete_gui_files(root)
            self.assertTrue(all(not (root/name).exists() for name in names))
            self.assertTrue((root/'main_sol144.bdf').exists())
            self.assertTrue((root/'user_notes.bdf').exists())

    def test_nested_grid_keeps_geometry_nodes_and_prior_boundaries(self):
        model = self.model()
        refined = nested_refinement(model,ProjectConfig())
        self.assertEqual(coupling_signature(model),coupling_signature(refined))
        self.assertEqual(32,len(refined.patches[0].box_ids))
        self.assertEqual(model.patches[0].span_fractions,refined.patches[0].span_fractions[::2])
        self.assertEqual(model.patches[0].chord_fractions,refined.patches[0].chord_fractions[::2])
        self.assertEqual(8,len(model.patches[0].box_ids))
        self.assertEqual(model.spline_structural_nodes,refined.spline_structural_nodes)

    def test_box_budget_is_checked_before_refinement(self):
        config=ProjectConfig(caero_convergence_max_boxes=31)
        with self.assertRaisesRegex(ValueError,'32 boxes'):
            nested_refinement(self.model(),config)

    def test_real_chord_is_not_silently_clipped_at_16_panels(self):
        config=ProjectConfig(caero1_target_chord_length=.75,caero1_target_span_length=.75)
        ns,nc,fractions=_quality_panel_divisions(20.,20.,1.,config)
        self.assertGreater(nc,16)
        model=self.model();p=model.patches[0]
        p.nspan,p.nchord=ns,nc;p.x12=p.x43=20.;p.span_fractions=fractions;p.chord_fractions=[]
        self.assertLessEqual(max(row[4] for row in patch_box_geometry(p)),3.)

    def test_derivatives_preserve_six_columns_across_page_boundary(self):
        header=' TRIM VARIABLE COEFFICIENT RIGID ELASTIC INERTIAL'
        text=header+'\n ANGLEA CZ -1.0E+00 -2.0E+00 -3.0E+00 -4.0E+00 -5.0E+00 -6.0E+00\n'
        text+='1 PAGE 12\n'+header+'\n CMY 1.0D+00 2.0E+00 3.0E+00 4.0E+00 5.0E+00 6.0E+00\n'
        text+=' HINGE MOMENT\n ELEV CZ 9.0E+00 9.0E+00 9.0E+00 9.0E+00 9.0E+00 9.0E+00\n'
        rows=stability_derivatives(text)
        self.assertEqual(2,len(rows));self.assertEqual('ANGLEA',rows[1]['variable'])
        self.assertEqual([-1.,-2.,-3.,-4.,-5.,-6.],[rows[0][key] for key in DERIVATIVE_COLUMNS])
        self.assertEqual(6.,rows[1]['inertial_unrestrained'])

    def test_missing_derivatives_cannot_be_treated_as_converged(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'results.f06';path.write_text('no derivatives')
            with self.assertRaisesRegex(ValueError,'Missing longitudinal'):
                derivative_values(SimpleNamespace(output_files={'f06':path}))

    def test_near_zero_derivative_uses_absolute_tolerance(self):
        rows=derivative_convergence_rows({'CZ_ELEV':0.},{'CZ_ELEV':9e-5})
        self.assertEqual('PASS',rows[0]['status'])
        self.assertEqual('FAIL',derivative_convergence_rows({'CZ_ELEV':0.},{'CZ_ELEV':2e-4})[0]['status'])

    def test_convergence_requires_three_levels_and_two_consecutive_passes(self):
        for budget,expected,runs in ((1000,'PASS',2),(40,'FAIL',1)):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                config=ProjectConfig(output_dir=directory,caero_convergence_max_boxes=budget,
                                     trim_case_type='fixed_alpha_pitch_trim')
                config.diagnostics_dir_path.mkdir(parents=True,exist_ok=True)
                from Nastran.analysis_sequence import SolverStages
                stages=SolverStages(config,None)
                stages.run=lambda *args,**kwargs:SimpleNamespace()
                files={'caero_aerodynamic_model':root/'aero.bdf','caero_trim':root/'trim.bdf'}
                with patch('Nastran.caero_convergence.trim_values',return_value={'ELEV':-6.,'URDD3':-.3}), \
                     patch('Nastran.caero_convergence.derivative_values',return_value={
                         f'{coefficient}_{variable}_{column}':1.
                         for coefficient in ('CZ','CMY') for variable in ('ANGLEA','ELEV')
                         for column in ('rigid_unsplined','rigid_splined','elastic_restrained','elastic_unrestrained')}), \
                     patch('Nastran.caero_convergence.validate_caero_coupling'), \
                     patch('Nastran.caero_convergence.write_caero_aerodynamic_model'), \
                     patch('Nastran.caero_convergence.write_caero_trim'), \
                     patch('Nastran.caero_convergence.write_caero_diagnostics',return_value={}), \
                     patch('Nastran.caero_preview.write_caero_preview',return_value=root/'preview.png'):
                    refine_caero(None,None,config,stages,SimpleNamespace(),files,baseline_model=self.model())
                import csv
                with open_result(files['caero_mesh_convergence_csv'], newline='') as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(expected,rows[-1]['status'])
                self.assertEqual(str(runs+1),rows[-1]['completed_levels'])
                stages.record_checks('mesh_convergence',files['caero_mesh_convergence_csv'])
                if expected=='FAIL':
                    with self.assertRaisesRegex(ValueError,'acceptance failed'):
                        stages.assert_accepted()
                else:
                    stages.assert_accepted()


if __name__ == '__main__':
    unittest.main()
