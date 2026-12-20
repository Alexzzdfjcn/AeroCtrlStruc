import json
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF, read_bdf

from config import ProjectConfig
from mesh.mesh_data import TecplotDataset, TecplotZoneData
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.caero_model import build_caero_model
from Nastran.generated_structure_validation import check_model
from Nastran.internal_structure import (
    augment_with_internal_structure, _component_nodes, _component_surface_triangles,
    _surface_vertical_bounds, _wing_station_geometry,
)
from Nastran.locked_morph_containment import ClosedSurfaceMargin, skin_elements
from Nastran.sculptor_material_map import CORNERS, SculptorMaterialMap, rotation_matrix, shape_functions, transform_structure
from Nastran.shell_wingbox_generation import _material_view
from Nastran.skin_flange_revision import interface_nodes, SkinTriangles, patch_check
from Nastran.structure_sections import SKIN_PIDS, _surface_groups
from DOE_Calcu_process import verify_ma37b_rudder_twist as verify


ROOT = Path(__file__).resolve().parents[2]
from tests.unit.test_rudder_twist_12zone_unit import zone


class RudderTwistIntegrationTests(unittest.TestCase):

    def config(self):
        return ProjectConfig.from_json(ROOT/'project_config_rudder_twist_baseline.json')

    def synthetic_mesh(self):
        zones = []
        for region,name in enumerate(verify.NAMES,4):
            left = name.startswith('l_')
            ymin,ymax = (-3.,-1.) if left else (1.,3.)
            zones.append(zone(region, 2.+region, 3.+region,ymin,ymax,41.3 if 'tail' in name or 'rudder' in name else 0.))
        config = self.config()
        return prepare_surface_mesh(TecplotDataset(zones, ['X','Y','Z']),config,mesh_role='structural'),config

    def test_linux_modal_and_sol144_decks_cross_reference_and_trim_balance(self):
        import re
        from pyNastran.bdf.bdf import CaseControlDeck
        from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
        from Nastran.reference_material_mass import reference_element_masses,assign_reference_mass
        mesh,config = self.synthetic_mesh()
        model = BDF(debug=False)
        model.sol = 103
        model.case_control_deck = CaseControlDeck(['SUBCASE 1'])
        model.add_mat1(1,7e10,None,.33,rho=2700.)
        for component in mesh.components:
            model.add_pshell(component.structural_pid,1,component.thickness,mid2=1,mid3=1)
        for node in mesh.nodes:
            if node.structural_nid not in model.nodes:
                model.add_grid(node.structural_nid,node.xyz)
        for element in mesh.elements:
            model.add_ctria3(element.structural_eid,element.structural_pid,
                             [mesh.node_by_ref(n).structural_nid for n in element.node_refs])
        model.cross_reference()
        _,cg,_ = mass_properties(model)
        model.uncross_reference()
        with tempfile.TemporaryDirectory() as temporary, patch('subprocess.run',side_effect=AssertionError('external solver')):
            root = Path(temporary)
            for frozen in (False,True):
                with self.subTest(reference_mass=frozen):
                    current = copy.deepcopy(model)
                    folder = root/('mapped' if frozen else 'baseline')
                    folder.mkdir()
                    verify.configure_sol103(current)
                    if frozen:
                        masses = reference_element_masses(current)
                        assign_reference_mass(current,masses)
                        verify.write_conserved_input(current,folder/'main_sol103.bdf',masses)
                    else:
                        current.write_bdf(str(folder/'main_sol103.bdf'),size=16,enddata=True)
                    modal = verify.validate_portable_deck(folder/'main_sol103.bdf')
                    self.assertEqual(modal.methods[1].v1,-1.)
                    self.assertEqual(modal.methods[1].nd,50)
                    self.assertEqual(modal.params['POST'].values,[-1])
                    self.assertEqual(modal.params['GRDPNT'].values,[0])
                    self.assertIn('DISPLACEMENT',modal.case_control_deck.subcases[1].params)
                    self.assertIn('ENDDATA',(folder/'main_sol103.bdf').read_text())
                    state = verify.prepare_sol144(modal,mesh,config,folder/'sol144',cg)
                    self.assertEqual(state['lifting_component_count'],11)
                    self.assertEqual(state['rigid_reference_rank'],6)
                    self.assertTrue(np.isfinite(state['reference_condition_number']))
                    main = folder/'sol144/main_sol144.bdf'
                    deck = verify.validate_portable_deck(main)
                    fixed = dict(zip(deck.trims[1].labels,deck.trims[1].uxs))
                    self.assertEqual(set(fixed),{'ANGLEA','PITCH','URDD5','LRUDDER','RRUDDER'})
                    self.assertAlmostEqual(fixed['ANGLEA'],np.deg2rad(10.),places=13)
                    self.assertTrue(all(fixed[k]==0. for k in fixed if k!='ANGLEA'))
                    self.assertEqual(state['free_trim_variables'],['ELEV','URDD3'])
                    self.assertEqual(deck.suport[0].Cs,['3','3'])
                    self.assertEqual(deck.params['SUPDOF'].values,[35])
                    self.assertEqual(deck.trims[1].mach,4.)
                    self.assertAlmostEqual(deck.trims[1].q,13123.768934002761,places=7)
                    for filename in re.findall(r"INCLUDE '([^']+)'",main.read_text()):
                        self.assertNotIn(':',filename)
                        self.assertNotIn('\\',filename)
                        self.assertEqual(Path(filename).name,filename)
                    pure = read_bdf(str(folder/'sol144/structure.bdf'),punch=True,xref=False,debug=False)
                    self.assertFalse(pure.methods or pure.spcs or pure.mpcs or pure.suport)
                    if frozen:
                        self.assertTrue(pure.nsms and pure.masses)
                        self.assertEqual(deck.case_control_deck.subcases[1].get_parameter('NSM')[0],19103)

    def test_canted_rudder_internal_box_flange_and_parent_rank(self):
        config = self.config()
        config.wing_box_enabled = config.wing_root_carrythrough_enabled = config.tail_root_carrythrough_enabled = False
        config.fuselage_longitudinal_box_enabled = config.fuselage_aft_bulkhead_enabled = False
        config.fuselage_structure_refinement_enabled = False
        config.wing_skeleton_chains = []
        zones = [zone(8,0.,1.4,-3.,-1.,41.3),zone(14,1.4,2.,-3.,-1.,41.3)]
        mesh = prepare_surface_mesh(TecplotDataset(zones,['X','Y','Z']),config,mesh_role='structural')
        internal = augment_with_internal_structure(mesh,None,config)
        view,roles = _material_view(mesh,internal)
        interfaces = interface_nodes(view,roles)
        skin = SkinTriangles(view,roles)
        rudder = [n for n,interface in interfaces.items() if 'l_rudder' in interface['components']]
        self.assertGreater(len(rudder),10)
        for n in rudder:
            face = skin.projected(view.nodes[n].xyz,interfaces[n])
            self.assertIsNotNone(face)
            patch_check(view,n,face[1])
        from Nastran.structural_model import write_structural_model_modal
        from Nastran.spline_writer import write_surface_beam_modal_coupling
        from Nastran.case_control import write_main_sol103
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a = write_structural_model_modal(mesh,config,root/'material.bdf',internal)
            b = write_surface_beam_modal_coupling(config,root/'connections.bdf',internal)
            main = write_main_sol103(config,root/'main_sol103.bdf',a.name,b.name,'')
            model = read_bdf(str(main),xref=False,debug=False)
            prop_roles = {e.pid:e.component_name for e in internal.beam_elements+internal.internal_shell_elements}
            self.assertEqual(check_model(model,prop_roles)['component_motion']['admissible_rigid_motions'],6)

    def test_canted_swept_thin_rudder_missing_front_rays_is_contained(self):
        config = self.config()
        config.wing_skeleton_chains = []
        config.wing_box_enabled = config.wing_root_carrythrough_enabled = config.tail_root_carrythrough_enabled = False
        config.fuselage_longitudinal_box_enabled = config.fuselage_aft_bulkhead_enabled = False
        config.fuselage_structure_refinement_enabled = False
        zones = [zone(8,-1.,0.,-3.,-1.),zone(14,0.,.5,-3.,-1.)]
        for z in zones:
            # The hinge is a shared split, without an artificial closing face at x=0.
            z.elements = [face for face in z.elements if not all(
                abs(z.nodes[n-1][0]-.2*abs(z.nodes[n-1][1])) < 1e-12 for n in face)]
            z.element_count = len(z.elements)
            z.nodes = [tuple(rotation_matrix([1.,0.,0.],-40.)@np.array([x+1.6*abs(y),y,.4*h]))
                       for x,y,h in z.nodes]
        mesh = prepare_surface_mesh(TecplotDataset(zones,['X','Y','Z']),config,mesh_role='structural')
        nodes = dict(_component_nodes(mesh,config,'control_surface'))['l_rudder']
        triangles = _component_surface_triangles(mesh,'l_rudder')
        for fraction in config.internal_box_layouts['control_surface']['rib_span_fractions']:
            x0,x1,y,_ = _wing_station_geometry(nodes,fraction,config,triangles)
            self.assertIsNone(_surface_vertical_bounds(triangles,x0+.05*(x1-x0),y,config))
        internal = augment_with_internal_structure(mesh,None,config)
        view,roles = _material_view(mesh,internal)
        surface = ClosedSurfaceMargin(view,config)
        margins = []
        for eid,e in view.elements.items():
            if roles[eid][0] == 'skin_shell':
                continue
            points = np.array([view.nodes[n].xyz for n in e.node_ids])
            samples = np.vstack((points,(points+np.roll(points,-1,axis=0))/2,points.mean(axis=0))) if len(points)>2 else [points[0]+t*(points[1]-points[0]) for t in np.linspace(0.,1.,5)]
            margins.extend(surface.margin(p) for p in samples)
        self.assertGreater(len(margins),100)
        self.assertGreaterEqual(min(margins),-config.internal_structure_containment_tolerance)
        from Nastran.structural_model import write_structural_model_modal
        from Nastran.spline_writer import write_surface_beam_modal_coupling
        from Nastran.case_control import write_main_sol103
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a = write_structural_model_modal(mesh,config,root/'material.bdf',internal)
            b = write_surface_beam_modal_coupling(config,root/'connections.bdf',internal)
            main = write_main_sol103(config,root/'main_sol103.bdf',a.name,b.name,'')
            model = read_bdf(str(main),xref=False,debug=False)
            prop_roles = {e.pid:e.component_name for e in internal.beam_elements+internal.internal_shell_elements}
            self.assertEqual(check_model(model,prop_roles)['component_motion']['admissible_rigid_motions'],6)
            self.assertEqual(verify.check_rbe3_ranks(model)['status'],'PASS')
            state,_,_ = verify.containment(model,config,prop_roles,internal.internal_element_owner_components)
            self.assertEqual(state['wing_tail_rudder_failed_samples'],0)


if __name__ == '__main__':
    unittest.main()
