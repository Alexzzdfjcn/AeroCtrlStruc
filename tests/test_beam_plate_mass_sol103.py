import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF
from shapely.geometry import Polygon

from config import ProjectConfig
from Nastran.beam_plate_geometry import material_mass, rotary_tensor
from Nastran.beam_plate_concept import run_concept
from Nastran.beam_plate_lumped_mass import (LumpedBuilder, settings, polygon_moments, plate_volume,
    total_mass, interpolation_check)
from Nastran.beam_plate_mass_sol103 import run_mass_concept
from Nastran.beam_plate_mass_modes import body_observations
from Nastran.beam_plate_physical_geometry import physical_precheck
from Nastran.equivalent_plate_material import add_mass_tensor


ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'project_config_beam_plate_physical_mass_sol103.json'


def small_mass_builder():
    b=LumpedBuilder.__new__(LumpedBuilder); m=BDF(debug=False)
    m.add_mat1(1,70e9,None,.33,rho=2700.); m.add_pshell(1,1,.0015,mid2=1,mid3=1)
    m.add_grid(1,[0.,0.,0.]); m.add_grid(2,[2.,0.,0.])
    m.add_pbeam(2,1,[0.],['YES'],[.01],[.001],[.002],[.0001],[.0025])
    m.add_cbeam(1,2,[1,2],[0.,1.,0.],None)
    b.roles={1:('fuselage_single_cell','body')}
    components=('l_wing','r_wing','l_m_wing','r_m_wing','l_tail','r_tail','l_aileron','r_aileron','elev')
    for j,c in enumerate(components):
        nodes=[]
        for p in ([3.,j*2.,0.],[4.,j*2.,0.],[4.,j*2.+1.,0.],[3.,j*2.+1.,0.]):
            n=len(m.nodes)+1; m.add_grid(n,p); nodes.append(n)
        eid=len(m.elements)+1; m.add_cquad4(eid,1,nodes); b.roles[eid]=('single_layer_plate',c)
        m.add_rbe2(900001+j,1,'123456',[nodes[0]])
    m.add_conm2(1000001,1,0.,I=[0.,0.,5.4,0.,.27,2.7])
    m.add_conm2(1000002,2,0.,I=[0.,0.,5.4,0.,.27,2.7])
    m.cross_reference()
    b.model=m; b.source_model=copy.deepcopy(m); b.original_grids=set(m.nodes)
    b.mass_groups=[]; b.mass_connections=[]
    b.source_precheck=physical_precheck(b); b.original_mass=material_mass(m)
    outline=[[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]]
    b.frame_profiles=[(0.,{},outline),(2.,{},outline)]
    b.triangles={'body':np.array([[[0.,-1.,0.],[2.,-1.,0.],[2.,1.,0.]],[[0.,-1.,0.],[2.,1.,0.],[0.,1.,0.]]])}
    b.sections=[dict(component='body',element_id=1,enclosed_area_m2=4.)]
    b.design=json.loads((ROOT/'project_config_beam_plate_physical_sol103.json').read_text())['beam_plate_concept_sol103']['physical_design']
    return b


class MassTests(unittest.TestCase):
    def test_polygon_hole_and_translation_preserve_area_moments(self):
        poly=Polygon([(0,0),(4,0),(4,2),(0,2)],holes=[[(1,.5),(2,.5),(2,1.5),(1,1.5)]])
        area,center,cov=polygon_moments(poly)
        self.assertAlmostEqual(area,7.)
        self.assertAlmostEqual(center[0],(8*2-1.5)/7)
        self.assertAlmostEqual(center[1],1.)
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_canted_prism_clips_body_overlap_without_solid_stiffness(self):
        m=BDF(debug=False)
        for n,p in enumerate(([0.,0.,0.],[2.,0.,0.],[2.,2.,1.],[0.,2.,1.]),1):m.add_grid(n,p)
        m.add_cquad4(1,1,[1,2,3,4])
        value=plate_volume(m,m.elements[1],.2,Polygon([(-1,-1),(1,-1),(1,3),(-1,3)]))
        volume,center,cov=value
        self.assertAlmostEqual(volume,2*np.sqrt(1.25)*.2)
        np.testing.assert_allclose(center,[1.5,1.,.5])
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_principal_conm2_roundtrip_and_signed_products(self):
        m=BDF(debug=False);m.add_grid(1,[3.,2.,1.])
        inertia=np.array([[4.,.3,-.2],[.3,5.,.4],[-.2,.4,6.]])
        add_mass_tensor(m,1,1,10.,inertia);m.cross_reference()
        np.testing.assert_allclose(rotary_tensor(m.masses[1],m),inertia,atol=1e-12)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'mass.bdf';m.write_bdf(str(p),size=16)
            reread=BDF(debug=False);reread.read_bdf(str(p),punch=True,validate=False)
            np.testing.assert_allclose(rotary_tensor(reread.masses[1],reread),inertia,atol=1e-11)

    def test_90t_budget_body_transfer_stiffness_and_roundtrip(self):
        b=small_mass_builder(); body_mass=b.model.elements[1].Mass()
        b.build_mass(90000.)
        self.assertEqual(b.model.properties[2].mid,2)
        self.assertEqual(b.model.materials[2].rho,0.)
        self.assertNotIn(1000001,b.model.masses);self.assertNotIn(1000002,b.model.masses)
        self.assertAlmostEqual(sum(g['transferred_material_mass_kg'] for g in b.mass_groups),body_mass)
        self.assertAlmostEqual(sum(g['added_mass_kg'] for g in b.mass_groups),90000.-b.original_mass['mass_kg'])
        self.assertAlmostEqual(total_mass(b.model)['mass_kg'],90000.)
        before=b.model.properties[2].raw_fields();self.assertEqual(before[3],.01)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'structure.bdf';b.model.write_bdf(str(p),size=16)
            reread=BDF(debug=False);reread.read_bdf(str(p),punch=True,validate=False);b.model=reread
            self.assertEqual(b.precheck()['status'],'PASS')

    def test_collinear_beam_mass_supports_need_rotational_dofs(self):
        m=BDF(debug=False)
        for n,p in enumerate(([0.,0.,0.],[1.,0.,0.],[.5,0.,0.]),1):m.add_grid(n,p)
        self.assertEqual(interpolation_check(m,3,[1,2],'123456')['rank'],6)
        with self.assertRaisesRegex(ValueError,'six rigid'):
            interpolation_check(m,3,[1,2],'123')

    def test_body_observation_removes_translation_and_rotation_of_curved_axis(self):
        m=BDF(debug=False)
        for n,p in enumerate(([0.,0.,0.],[1.,0.,.2],[2.,0.,0.]),1):m.add_grid(n,p)
        for eid,nodes in enumerate(([1,2],[2,3]),1):m.add_cbeam(eid,1,nodes,[0.,1.,0.],None)
        xyz=np.array([n.xyz for n in m.nodes.values()]);rotation=np.array([.02,.03,.01]);shift=np.array([.1,.2,.3])
        u=np.array([np.r_[shift+np.cross(rotation,p),rotation] for p in xyz])
        t=SimpleNamespace(node_gridtype=np.array([[1,1],[2,1],[3,1]]),modes=[7],data=np.array([u]))
        b=SimpleNamespace(model=m,roles={1:('fuselage_single_cell','body'),2:('fuselage_single_cell','body')})
        rows=[dict(mode=7,frequency_hz=1.,classification='ELASTIC',component_energy=[dict(component='body',fraction=1.)])]
        metrics,curves=body_observations(b,rows,t)
        self.assertLess(metrics[0]['vertical_bending_displacement_per_peak'],1e-12)
        self.assertLess(metrics[0]['maximum_lateral_curvature'],1e-12)


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);p=Path(self.temp.name)
        self.source=p/'MA37_beam_plate_physical_sol103';self.source.mkdir();(self.source/'structure.bdf').write_text('protected')
        cfg=json.loads(CONFIG.read_text());cfg['output_dir']=str(p/'MA37_beam_plate_physical_mass_sol103')
        cfg['beam_plate_concept_sol103']['source_result_dir']=str(self.source);self.config=ProjectConfig.from_dict(cfg)

    def patches(self):
        return patch.multiple('Nastran.beam_plate_mass_sol103',LumpedBuilder=lambda *a:small_mass_builder(),
            frequency_estimates=lambda *a:[],publish=lambda *a:None)

    def test_dispatch_fixed_directory_and_old_configuration_isolation(self):
        with patch('Nastran.beam_plate_mass_sol103.run_mass_concept',return_value={'status':'test'}) as f:
            self.assertEqual(run_concept(self.config,run_requested=True)['status'],'test');f.assert_called_once()
        self.config.output_dir=str(self.source)
        with self.assertRaisesRegex(ValueError,'independent fixed'):settings(self.config)

    def test_prepare_is_zero_solver_and_identical_inputs_keep_mtimes(self):
        with self.patches(),patch('Nastran.beam_plate_mass_sol103.run_nastran',side_effect=AssertionError('solver forbidden')):
            a=run_mass_concept(self.config);self.assertEqual((a['status'],a['solver_calls']),('PREPARED_NOT_RUN',0))
            root=self.config.output_dir_path;paths=[root/'structure.bdf',root/'sol103/main_sol103.bdf'];stamps=[p.stat().st_mtime_ns for p in paths]
            run_mass_concept(self.config);self.assertEqual(stamps,[p.stat().st_mtime_ns for p in paths])
            self.assertIn("INCLUDE '../structure.bdf'",paths[1].read_text());self.assertFalse((root/'sol101').exists())

    def test_failed_native_is_never_pass(self):
        failure=SimpleNamespace(returncode=1,has_fatal=True,timed_out=False)
        with self.patches(),patch('Nastran.beam_plate_mass_sol103.fresh_native',return_value=False),\
             patch('Nastran.beam_plate_mass_sol103.run_nastran',return_value=failure) as native:
            s=run_mass_concept(self.config,run_requested=True)
        self.assertEqual((s['status'],s['native_status'],s['solver_calls']),('FAIL','FAIL',1));native.assert_called_once()

    def test_identical_accepted_native_is_reread_with_zero_solver_calls(self):
        modes=[dict(mode=7,classification='ELASTIC',frequency_hz=1.,strain_energy_relative_error=0.)]
        with self.patches(),patch('Nastran.beam_plate_mass_sol103.fresh_native',return_value=True),\
             patch('Nastran.beam_plate_mass_sol103.read_modes',return_value=({'status':'PASS'},modes,None)) as read,\
             patch('Nastran.beam_plate_mass_sol103.validate_mode_table'),\
             patch('Nastran.beam_plate_mass_sol103.material_vectors',return_value=None),\
             patch('Nastran.beam_plate_mass_sol103.descriptions'),\
             patch('Nastran.beam_plate_mass_sol103.modal_energy',return_value=[]),\
             patch('Nastran.beam_plate_mass_sol103.body_observations',return_value=([dict(mode=7,frequency_hz=1.,body_strain_energy_fraction=.1)],[])),\
             patch('Nastran.beam_plate_mass_sol103.run_nastran',side_effect=AssertionError('unexpected solver')):
            s=run_mass_concept(self.config,run_requested=True)
        self.assertTrue(s['reused_native']);self.assertEqual(s['solver_calls'],0);read.assert_called_once()
        self.assertEqual(s['native_status'],'PASS')

    def test_modified_stiffness_is_rejected(self):
        b=small_mass_builder();b.build_mass(90000.)
        b.model.properties[1].t*=2
        with self.assertRaisesRegex(ValueError,'stiffness property'):b.precheck()


if __name__=='__main__':unittest.main()
