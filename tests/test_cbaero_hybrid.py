import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from project_io.cbaero_fem_reader import CbaeroSurface, match_mesh, read_cbaero_fem, read_fem
from project_io.surface_reader import read_surface_mesh
from Nastran.cbaero_loads import closed_surface_check, export_fem, native_pressure_state, pressure_forces, resultant, transfer_triangle
from Nastran.cbaero_hybrid import prepare_structure, run_hybrid, trim_domain
from Nastran.cbaero_hybrid_native import write_external_mesh, write_job, preserve_identical_inputs
from config import ProjectConfig


class FEMReaderTests(unittest.TestCase):
    def fixture(self, root):
        fem, lod = root/'surface.fem', root/'pressure.lod'
        fem.write_text('4 2\n40,0,1,0\n10,0,0,0\n30,1,1,0\n20,1,0,0\n'
                       '200,10,20,30,4\n100,10,30,40,5\n')
        lod.write_text('100,20,1,2,3\n200,10,4,5,6\n')
        return fem, lod

    def test_loads_follow_triangle_ids_not_row_order(self):
        with tempfile.TemporaryDirectory() as directory:
            fem, lod = self.fixture(Path(directory))
            mesh = read_fem(fem, lod)
            np.testing.assert_array_equal(mesh.pressure_pa, [10., 20.])
            np.testing.assert_array_equal(mesh.shear_pa, [[4., 5., 6.], [1., 2., 3.]])
            data = read_cbaero_fem(fem, lod_path=lod, region_map={4: 'elev', 5: 'fuselage'})
            self.assertEqual([z.zone_name for z in data.zones], ['elev', 'fuselage'])
            self.assertEqual(data.zones[0].extra_variables['source_triangle_ids'], [200])
            self.assertEqual(read_surface_mesh(fem).metadata['input_format'], 'cbaero_fem')

    def test_duplicate_missing_and_nonfinite_records_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for invalid in ('100,20,0,0,0\n100,10,0,0,0\n',
                            '100,20,0,0,0\n999,10,0,0,0\n',
                            '100,nan,0,0,0\n200,10,0,0,0\n'):
                fem, lod = self.fixture(root); lod.write_text(invalid)
                with self.assertRaises(ValueError):
                    read_fem(fem, lod)
            fem, _ = self.fixture(root)
            fem.write_text(fem.read_text().replace('200,10,20,30,4', '200,10,20,999,4'))
            with self.assertRaises(ValueError):
                read_fem(fem)

    def test_physical_regions_recovered_after_native_renumbering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fem, _ = self.fixture(root)
            fem.write_text(fem.read_text().replace('200,10,20,30,4', '200,10,20,30,1010')
                           .replace('100,10,30,40,5', '100,10,30,40,1010'))
            msh = root/'source.msh'
            msh.write_text('4 2 0\n0 1 1 0\n0 0 1 1\n0 0 0 0\n'
                           '1 2 3\n1 3 4\n1 4\n1 5\n')
            data = read_cbaero_fem(fem, region_mesh=msh, region_map={4: 'elev', 5: 'fuselage'})
            self.assertEqual([z.zone_name for z in data.zones], ['elev', 'fuselage'])
            self.assertEqual(data.zones[0].extra_variables['native_fem_region_ids'], [1010])

    def test_geometric_correspondence_is_unique(self):
        mesh = CbaeroSurface(np.arange(1, 4), np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            np.array([1]), np.array([[1, 2, 3]]), np.array([4]))
        current = CbaeroSurface(np.array([10, 20, 30]), mesh.xyz[[2, 0, 1]],
            np.array([100]), np.array([[20, 30, 10]]), np.array([1010]))
        nodes, triangles = match_mesh(mesh, current)
        np.testing.assert_array_equal(nodes, [2, 0, 1])
        np.testing.assert_array_equal(triangles, [0])
        current.xyz = current.xyz+1.
        with self.assertRaises(ValueError):
            match_mesh(mesh, current)


class PressureTransferTests(unittest.TestCase):
    def test_closed_surface_requires_two_oriented_faces_per_edge(self):
        mesh=CbaeroSurface(np.arange(1,5),np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]),
            np.arange(1,5),np.array([[1,3,2],[1,2,4],[1,4,3],[2,3,4]]),np.ones(4))
        self.assertTrue(closed_surface_check(mesh)['closed'])
        mesh.connectivity=mesh.connectivity[:-1]
        with self.assertRaisesRegex(ValueError,'open / non-manifold'):
            closed_surface_check(mesh)

    def test_changed_geometry_keeps_force_and_moment(self):
        target = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]])
        center = target.mean(0)+[.3, -.1, .7]
        force = np.array([10., -4., 90.])
        mapped = transfer_triangle(target, center, force)
        np.testing.assert_allclose(resultant(target, mapped), resultant(center[None, :], force[None, :]), atol=1e-12)
        # Rigid-body virtual work must also be unchanged.
        shift = np.array([.02, .03, .01]); spin = np.array([.01, -.02, .03])
        self.assertAlmostEqual(float(np.sum(mapped*(shift+np.cross(spin, target)))),
                               float(force@(shift+np.cross(spin, center))), places=12)

    def test_same_geometry_distributes_pressure_consistently(self):
        target = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]])
        force = np.array([0., 0., -300.])
        np.testing.assert_allclose(transfer_triangle(target, target.mean(0), force),
                                   np.tile(force/3., (3, 1)), atol=1e-12)
        with self.assertRaises(ValueError):
            transfer_triangle(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]), target.mean(0), force)

    def test_ambient_pressure_does_not_load_closed_shell(self):
        mesh = CbaeroSurface(np.arange(1, 5), np.array([[0., 0., 0.], [1., 0., 0.],
            [0., 1., 0.], [0., 0., 1.]]), np.arange(1, 5),
            np.array([[1, 3, 2], [1, 2, 4], [1, 4, 3], [2, 3, 4]]), np.ones(4),
            np.full(4, 1197.917969))
        forces, centers, _ = pressure_forces(mesh, 1197.917969)
        np.testing.assert_array_equal(forces, np.zeros((4, 3)))
        mesh.pressure_pa += 100.
        forces, centers, _ = pressure_forces(mesh, 1197.917969)
        np.testing.assert_allclose(resultant(centers, forces), np.zeros(6), atol=1e-12)

    def test_native_ambient_is_read_from_processed_adb_not_old_flight(self):
        mesh = CbaeroSurface(np.arange(1, 4), np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            np.array([1]), np.array([[1, 2, 3]]), np.array([4]), np.array([1197.917969]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'state.dat'
            path.write_text('TITLE="native"\nVARIABLES="X" "Y" "Z" "WALL PRESS,Pa" "CP"\n'
                'ZONE N=3, E=1\n0 0 0 1197.917969 0\n1 0 0 1197.917969 0\n0 1 0 1197.917969 0\n')
            state = native_pressure_state(path, mesh, 13406.99941)
            self.assertEqual(state['p_inf_pa'], 1197.917969)
            mesh.pressure_pa[:] = 1200.
            with self.assertRaisesRegex(ValueError, 'LOD pressures'):
                native_pressure_state(path, mesh, 13406.99941)


class HybridWorkflowTests(unittest.TestCase):
    def test_no_run_prepares_export_controls_without_invoking_cbtps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'MA_elev_0';source.mkdir();(source/'TaggedRegions').mkdir()
            original='EnvironmentMarginsFileName: (null)/Margins/Unknown\nSplitLineMarginsFileName: (null)/Margins/Unknown\n'
            (source/'MA_elev_0.cbtps').write_text(original)
            state=dict(mach=4.,q_pa=13406.99941,alpha_deg=0.)
            with patch('Nastran.cbaero_loads.source_condition',return_value=state),patch('Nastran.cbaero_loads.subprocess.run') as run:
                result=export_fem(source,root/'export',root/'install',run_requested=False)
                run.assert_not_called()
            self.assertEqual(result['status'],'PREPARED_NOT_RUN')
            self.assertIn('NoMargins',(root/'export/MA_elev_0.cbtps').read_text())
            self.assertEqual((source/'MA_elev_0.cbtps').read_text(),original)
            self.assertFalse((root/'export/jobs').exists())

    def test_modal_prepare_shares_structure_and_does_not_run(self):
        from Nastran.cbaero_hybrid_run import common_structure_modal
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'structure.bdf').write_text('$ shared structure\n')
            with patch('Nastran.structure_native._native_job') as run:
                state,rows,table=common_structure_modal(ProjectConfig(output_dir=tmp),None,root,False)
                run.assert_not_called()
            self.assertEqual(state['status'],'PREPARED_NOT_RUN')
            self.assertIn("INCLUDE '../structure.bdf'",(root/'sol103/main_sol103.bdf').read_text())
            self.assertFalse((root/'sol103/structure.bdf').exists())

    def test_hybrid_component_monitors_can_be_disabled_without_changing_controls(self):
        from types import SimpleNamespace
        from Nastran.caero_model import write_caero_aerodynamic_model
        aero=SimpleNamespace(aeros_reference_values=(1.,1.,1.),aeros_rcsid=0,coordinate_cards=[],
                             patches=[],bodies=[],spline_structural_nodes={})
        config=ProjectConfig();config.trim_control_surface='single_component'
        with patch('Nastran.caero_model.new_bulk_model') as factory,patch('Nastran.caero_model.write_bulk_include'):
            write_caero_aerodynamic_model(aero,None,config,'unused.bdf',include_component_monitors=False)
            factory.return_value.add_monpnt1.assert_not_called()
        self.assertEqual(config.trim_control_surface,'single_component')

    def test_native_database_transfer_has_state_indices_and_short_relative_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'flexible';case.mkdir()
            config=ProjectConfig(output_dir=str(case))
            write_job(config,case,root/'structure.bdf',root/'constraints.bdf',case/'aero.bdf',case/'trim.bdf',
                      rigid_database=root/'rigid_aero/main_sol144.MASTER')
            text=(case/'main_sol144.bdf').read_text()
            for name in ('ADBINDX','ADBUXV','ADBWJV','ADBFJV0','MPJN2O','GPGK','GDAK','GDKSK'):
                self.assertIn(name,text)
            self.assertIn("INCLUDE '../structure.bdf'",text)
            self.assertIn("ASSIGN RAERO = '../rigid_aero/main_sol144.MASTER'",text)

    def test_equal_inputs_keep_time_changed_inputs_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'structure.bdf';p.write_text('same')
            stamp=p.stat().st_mtime_ns
            with preserve_identical_inputs([p]):p.write_text('same')
            self.assertEqual(p.stat().st_mtime_ns,stamp)
            with preserve_identical_inputs([p]):p.write_text('changed')
            self.assertEqual(p.read_text(),'changed')

    def test_hybrid_summary_retains_operator_and_case_states(self):
        import json
        from Nastran.output_layout import output_entry
        with tempfile.TemporaryDirectory() as tmp:
            @output_entry
            def entry(config):
                return dict(label='CBAERO_HYBRID_TRIM',status='PREPARED_NOT_RUN',
                            pressure_state=[{'p_inf_pa':1197.917969}],cases={'mesh_7296':{'status':'NOT_RUN'}})
            entry(ProjectConfig(output_dir=tmp))
            state=json.loads((Path(tmp)/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
            self.assertIn('pressure_state',state)
            self.assertEqual(state['cases']['mesh_7296']['status'],'NOT_RUN')
    def test_extrapolation_weights_and_limit_are_not_clamped(self):
        state=trim_domain(np.deg2rad(-35.))
        self.assertEqual(state['diagnostic_status'],'CONCEPT_DIAGNOSTIC_EXTRAPOLATED')
        self.assertEqual(state['elevator_limit_status'],'OUTSIDE_LIMIT')
        self.assertAlmostEqual(state['elevator_deg'],-35.)
        self.assertAlmostEqual(state['weight_elev_0'],2.75)
        self.assertAlmostEqual(state['weight_elev_20'],-1.75)
        self.assertFalse(trim_domain(-.1,False)['extrapolation_allowed'])
        self.assertEqual(trim_domain(np.deg2rad(10.))['diagnostic_status'],'WITHIN_SOURCE_INTERVAL')

    def test_aeforce_uses_complete_unit_states_and_per_radian_derivative(self):
        mesh=CbaeroSurface(np.arange(1,4),np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
            np.array([1]),np.array([[1,2,3]]),np.array([4]))
        f0=np.ones((3,3));fd=2.*f0
        captured={}
        def collect(name,ids,values):
            captured[name]=values.copy();return ''
        with tempfile.TemporaryDirectory() as tmp, patch('Nastran.cbaero_hybrid_native.matrix',side_effect=collect):
            write_external_mesh(Path(tmp)/'aero.bdf',mesh,mesh.node_ids,mesh.region_ids,
                ['AEROS',0,0,1.,1.,1.],[],2,f0,fd,10.)
        np.testing.assert_allclose(captured['CBREF'],f0/10.)
        np.testing.assert_allclose(captured['CBELEV'],(f0+fd)/10.)
        np.testing.assert_allclose(captured['CBAOA'],f0/10.)

    def test_early_entry_bypasses_model_generation_and_run_flag_is_forwarded(self):
        from main import run_case_from_config
        with tempfile.TemporaryDirectory() as tmp:
            config=ProjectConfig(output_dir=tmp,analysis_solution='sol144_cbaero_hybrid')
            for flag in (False,True):
                with patch('Nastran.cbaero_hybrid.run_hybrid',return_value={'status':'PREPARED_NOT_RUN'}) as run:
                    run_case_from_config(config,run_sol144=flag)
                    run.assert_called_once_with(config,run_requested=flag)

    def test_failed_source_invalidates_previous_success(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'results_analysis';out.mkdir()
            (out/'analysis_summary.json').write_text('{"status":"PASS"}')
            (out/'cbaero_hybrid_trim_report.md').write_text('old PASS')
            config=ProjectConfig(output_dir=tmp)
            with patch('Nastran.cbaero_hybrid.prepare_sources',side_effect=ValueError('missing LOD')):
                with self.assertRaisesRegex(ValueError,'missing LOD'):
                    run_hybrid(config,run_requested=False)
            self.assertEqual(json.loads((out/'analysis_summary.json').read_text())['status'],'FAILED')
            self.assertNotIn('old PASS',(out/'cbaero_hybrid_trim_report.md').read_text(encoding='utf-8'))

    def test_fem_coordinates_rebuild_skin_keep_internal_grid_and_region_roles(self):
        from pyNastran.bdf.bdf import BDF
        model=BDF(debug=False)
        xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        for n,p in enumerate(xyz,1):model.add_grid(n,p)
        model.add_grid(99,[.5,.5,.2])
        model.add_mat1(1,70e9,None,.33,rho=2700.)
        for pid in (1,2):model.add_pshell(pid,1,.006,mid2=1,mid3=1)
        model.add_ctria3(50,1,[1,2,3]);model.add_ctria3(60,2,[1,3,4])
        native=CbaeroSurface(np.arange(1,5),xyz,np.array([1,2]),np.array([[1,2,3],[1,3,4]]),np.array([4,5]))
        fem=CbaeroSurface(np.array([40,10,30,20]),xyz[[3,0,2,1]]+[1e-6,0.,0.],
            np.array([200,100]),np.array([[10,20,30],[10,30,40]]),np.array([1010,1010]))
        names=['elev','fuselage','l_aileron','l_m_wing','l_tail','l_wing','r_aileron','r_m_wing','r_tail','r_wing']
        options=dict(structure_source='unused.bdf',region_map=dict(zip(range(4,14),names)))
        with tempfile.TemporaryDirectory() as tmp,patch('Nastran.cbaero_hybrid._read_structure',return_value=model):
            rebuilt,ids,mass=prepare_structure(options,fem,native,Path(tmp))
        np.testing.assert_array_equal(ids,[4,1,3,2])
        np.testing.assert_allclose(rebuilt.nodes[1].xyz,[1e-6,0.,0.])
        np.testing.assert_allclose(rebuilt.nodes[99].xyz,[.5,.5,.2])
        self.assertEqual(rebuilt.elements[50].pid,1)
        self.assertAlmostEqual(mass['mass_kg'],16.2)


if __name__ == '__main__':
    unittest.main()
