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


ROOT = Path(__file__).resolve().parents[1]


def zone(region, xmin, xmax, ymin, ymax, cant=0.):
    """Finite-thickness swept surface with BASIC-Z section columns, including end walls."""
    points = []
    nx, ny = 5, 7
    for z in (-.1, .1):
        for y in np.linspace(ymin, ymax, ny):
            for x in np.linspace(xmin, xmax, nx):
                points.append((x+.2*abs(y), y, abs(y)*np.tan(np.deg2rad(cant))+z))
    def nid(k, j, i):
        return k*nx*ny+j*nx+i+1
    quads = []
    for k in range(2):
        for j in range(ny-1):
            for i in range(nx-1):
                q = [nid(k,j,i), nid(k,j,i+1), nid(k,j+1,i+1), nid(k,j+1,i)]
                quads.append(q if k else q[::-1])
    for j in range(ny-1):
        for i in (0,nx-1):
            quads.append([nid(0,j,i),nid(0,j+1,i),nid(1,j+1,i),nid(1,j,i)])
    for j in (0,ny-1):
        for i in range(nx-1):
            quads.append([nid(0,j,i),nid(0,j,i+1),nid(1,j,i+1),nid(1,j,i)])
    triangles = [tuple(q[i] for i in ids) for q in quads for ids in ((0,1,2),(0,2,3))]
    return TecplotZoneData(region-3, f'region_{region}', 'FETRIANGLE', 'CTRIA3', points,
                           [0.]*len(triangles), triangles, len(points), len(triangles), 'CELLCENTERED')


class RudderTwistTests(unittest.TestCase):
    def config(self):
        return ProjectConfig.from_json(ROOT/'project_config_rudder_twist_baseline.json')

    def test_config_preserves_legacy_regions_and_extends_all_maps(self):
        config = self.config()
        verify.validate_schema(config)
        self.assertTrue(config.sol103_enabled)
        self.assertTrue(config.shell_wingbox_generation_enabled)
        self.assertFalse(config.sol144_enabled or config.sol145_enabled)
        self.assertEqual(config.output_dir.replace('\\','/'), 'output/MA37B_RudderTwist_Baseline_Validation/baseline_structure')
        self.assertEqual(len(config.component_pid_map), 12)
        self.assertNotIn('L_tail_deg', json.dumps(config.to_dict()))
        for pid, name in enumerate(verify.NAMES, 1):
            self.assertEqual(config.component_pid_map[f'region_{pid+3}'], SKIN_PIDS[name])

    def test_swept_and_canted_cages_ignore_aabb_outside(self):
        uvw = np.array([[.1,.2,.3],[.8,.6,.9],[0.,0.,0.],[1.,1.,1.]])
        for angle in (0., 41.3):
            matrix = rotation_matrix([1.,0.,0.], angle)@np.array([[1.,2.8,0.],[0.,1.,0.],[0.,0.,.2]])
            original = CORNERS@matrix.T
            inside = uvw@matrix.T
            outside = np.array([[original[:,0].min(), original[:,1].max(), original[:,2].min()]])
            deform = original.copy()
            deform[CORNERS[:,1] == 1] += [.1,.05,.02]
            field = SculptorMaterialMap([('swept', original, deform)])
            mapped, jac = field.apply(np.vstack((inside, outside)), jacobian=True)
            np.testing.assert_allclose(mapped[:-1], inside+shape_functions(uvw)[0]@(deform-original), atol=1e-12)
            np.testing.assert_array_equal(mapped[-1], outside[0])
            np.testing.assert_array_equal(jac[-1], np.eye(3))
            self.assertGreater(np.linalg.det(jac).min(), 0.)

    def test_singular_outside_newton_iterate_does_not_poison_inside(self):
        # Positive Jacobian in the cube; this AABB outsider's first Newton iterate is singular.
        u,v,w = CORNERS.T
        original = np.column_stack((u+.8*v*w, v*(1+u), w)).astype(float)
        uvw = np.array([[.2,.3,.4],[.8,.6,.7]])
        points = shape_functions(uvw)[0]@original
        from Nastran import sculptor_material_map as module
        solve = np.linalg.solve
        calls = []
        def isolated_solve(a, b):
            calls.append(len(a))
            return solve(a,b)
        field = SculptorMaterialMap([('taper', original, original+[.02,0.,0.])])
        with patch.object(module.np.linalg, 'solve', side_effect=isolated_solve):
            actual = field.apply(np.vstack((points, [.4,1.15,1.])))
        np.testing.assert_allclose(actual[:2], points+[.02,0.,0.], atol=1e-12)
        np.testing.assert_array_equal(actual[-1], [.4,1.15,1.])
        self.assertIn(2,calls)

    def test_additive_tw_sf_hl_and_structure_jacobian(self):
        a = CORNERS@np.array([[1.,0.,0.],[2.,2.,.1],[0.,0.,.3]])
        tip = np.flatnonzero(CORNERS[:,1] == 1)
        expected = a.copy()
        pivot = np.array([2.5,2.,.25])
        for axis, degrees in (([0.,1.,0.],13.),([0.,0.,1.],-17.)):
            expected[tip] += (a[tip]-pivot)@rotation_matrix(axis,degrees).T+pivot-a[tip]
        expected[tip,2] += .12
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            volume = 'NUB 1\nNAME l_m_wing\nNUBCPT 2 2 2\nCPT\n'
            volume += '\n'.join(f'{i+1} '+ ' '.join(f'{v*1000:.17g}' for v in p)+' 1' for i,p in enumerate(a))+'\nENDCPT\nENDNUB\n'
            for name, fields in [('TW','20 0 2500 2000 250 0 1 0'),('SF','20 0 2500 2000 250 0 0 1'),('HL','10')]:
                volume += name+'\n'+fields+'\n'+''.join(f'\t\t{i+1}(0,0,1) (l_m_wing)\n' for i in tip)
            (root/'cage.vol').write_text(volume)
            (root/'case.def').write_text('deform_by_group TW 13\ndeform_by_group SF -17\ndeform_by_group HL 120\n')
            field = SculptorMaterialMap.from_files(root/'cage.vol',root/'case.def')
            np.testing.assert_allclose(field.cages[0][2], expected, atol=1e-14)
            (root/'reverse.def').write_text('deform_by_group HL 120\ndeform_by_group SF -17\ndeform_by_group TW 13\n')
            reverse = SculptorMaterialMap.from_files(root/'cage.vol',root/'reverse.def')
            np.testing.assert_allclose(field.cages[0][2], reverse.cages[0][2], rtol=0., atol=1e-15)
            points = shape_functions(np.array([[.2,.3,.4],[.7,.6,.5]]))[0]@a
            mapped, jac = field.apply(points,jacobian=True)
            np.testing.assert_allclose(mapped, reverse.apply(points), rtol=0., atol=1e-15)
            for axis in np.eye(3):
                numerical = (field.apply(points+axis*1e-6)-field.apply(points-axis*1e-6))/2e-6
                np.testing.assert_allclose(numerical, jac@axis, atol=2e-9)
            model = BDF(debug=False)
            for n,p in enumerate(points,1):
                model.add_grid(n,p)
            beam = model.add_cbeam(1,1,[1,2],[0.,0.,1.],None)
            result = transform_structure(model,field)
            np.testing.assert_allclose(model.nodes[1].xyz,mapped[0],atol=1e-13)
            self.assertAlmostEqual(np.linalg.norm(beam.x),1.)
            self.assertGreater(result['minimum_jacobian_determinant'],0.)

    def quadratic_field(self, root, operations, degree='NUBDEG 1 2 1'):
        points = np.array([[x+.4*(2-y),y,z] for z in (-.1,.1) for y in (0.,1.,2.) for x in (0.,1.)])
        text = 'NUB 1\nNAME l_m_wing\nNUBCPT 2 3 2\n'+degree+'\nCPT\n'
        text += '\n'.join(str(i+1)+' '+' '.join(f'{x*1000:.17g}' for x in p)+' 1' for i,p in enumerate(points))+'\nENDCPT\nENDNUB\n'
        for name,fields,ids in [('TW','20 0 1300 0 0 0 1 0',(1,2,7,8)),
                               ('SF','20 0 0 2000 0 1 0 0',(1,2,3,4,7,8,9,10)),
                               ('HL','10',(1,2,3,4,7,8,9,10))]:
            text += name+'\n'+fields+'\n'
            for nid in ids:
                weight = .5 if name=='HL' and nid in (3,4,9,10) else 1.
                text += f'\t\t{nid}({weight},0,0,0,0,0) (l_m_wing)\n'
        (root/'quadratic.vol').write_text(text)
        (root/'quadratic.def').write_text('\n'.join(f'deform_by_group {k} {v}' for k,v in operations))
        return points,SculptorMaterialMap.from_files(root/'quadratic.vol',root/'quadratic.def')

    def test_quadratic_tip_twist_has_exact_decay_and_zero_root_slope(self):
        with tempfile.TemporaryDirectory() as temporary:
            a,field = self.quadratic_field(Path(temporary), [('TW',8.)])
            uvw = np.array([[.2,v,.5] for v in (0.,.5,1.)])
            points = shape_functions(uvw,(2,3,2))[0]@a
            mapped,jac = field.apply(points,jacobian=True)
            delta = mapped-points
            np.testing.assert_allclose(delta[1],delta[0]*.25,atol=1e-14)
            np.testing.assert_allclose(delta[2],0.,atol=1e-14)
            np.testing.assert_allclose(jac[2],np.eye(3),atol=1e-14)
            v = .37
            for group in ('SF','HL'):
                a,field = self.quadratic_field(Path(temporary),[(group,10. if group=='SF' else 120.)],degree='DESIREDDEG 3 3 3')
                points = shape_functions(np.array([[.2,0.,.5],[.2,v,.5],[.2,1.,.5]]),(2,3,2))[0]@a
                delta = field.apply(points)-points
                np.testing.assert_allclose(delta[1],(1-v)*delta[0],atol=1e-14)
                np.testing.assert_allclose(delta[2],0.,atol=1e-14)
                if group=='HL':
                    np.testing.assert_allclose(delta[0],[.12,0.,0.],atol=1e-14)

    def test_quadratic_group_order_jacobian_outsiders_and_structure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            operations = [('TW',8.),('SF',10.),('HL',120.)]
            a,field = self.quadratic_field(root,operations)
            _,reverse = self.quadratic_field(root,operations[::-1])
            np.testing.assert_array_equal(field.cages[0][2],reverse.cages[0][2])
            uvw = np.array([[.2,.25,.3],[.8,.65,.7]])
            points = shape_functions(uvw,(2,3,2))[0]@a
            mapped,jac = field.apply(points,jacobian=True)
            np.testing.assert_allclose(mapped,reverse.apply(points),rtol=0.,atol=1e-15)
            for axis in np.eye(3):
                numerical = (field.apply(points+axis*1e-6)-field.apply(points-axis*1e-6))/2e-6
                np.testing.assert_allclose(numerical,jac@axis,rtol=0.,atol=2e-9)
            outsider = [a[:,0].max(),a[:,1].max(),0.]
            np.testing.assert_array_equal(field.apply([outsider])[0],outsider)
            model = BDF(debug=False)
            for nid,p in enumerate(points,1):
                model.add_grid(nid,p)
            model.add_cbeam(1,1,[1,2],[0.,0.,1.],None)
            self.assertGreater(transform_structure(model,field)['minimum_jacobian_determinant'],0.)
            np.testing.assert_allclose(model.nodes[1].xyz,mapped[0],rtol=0.,atol=1e-14)
            # The inverse must also handle a curved reference cage, not just an affine prism.
            curved = a.copy();curved[[2,3,8,9],0] += .15
            weights,_ = shape_functions(uvw,(2,3,2))
            field = SculptorMaterialMap([('curved',curved,curved+[.03,0.,0.])])
            np.testing.assert_allclose(field.apply(weights@curved),weights@curved+[.03,0.,0.],atol=1e-12)

    def test_quadratic_unsupported_degree_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'degree'):
                self.quadratic_field(Path(temporary),[('TW',8.)],degree='NUBDEG 1 1 1')

    def test_12_zone_closed_skin_and_legacy_selection(self):
        model = BDF(debug=False)
        model.add_mat1(1,7e10,None,.33,rho=2700.)
        for pid in range(1,13):
            model.add_pshell(pid,1,.004)
        for i,p in enumerate(CORNERS.astype(float),1):
            model.add_grid(i,p)
        quads = ((1,3,4,2),(5,6,8,7),(1,2,6,5),(3,7,8,4),(1,5,7,3),(2,4,8,6))
        for pid, triangle in enumerate((tuple(q[i] for i in ids) for q in quads for ids in ((0,1,2),(0,2,3))),1):
            model.add_ctria3(pid,pid,triangle)
        self.assertEqual(len(skin_elements(model)),12)
        self.assertEqual(len(skin_elements(model,ProjectConfig())),12)
        self.assertEqual(len(_surface_groups(model)),12)
        surface = ClosedSurfaceMargin(model,self.config())
        self.assertAlmostEqual(surface.margin([.5,.5,.5]),.5)
        self.assertAlmostEqual(surface.margin([1.2,.5,.5]),-.2)
        legacy = SimpleNamespace(component_pid_map={f'region_{i+3}':i for i in range(1,11)})
        self.assertEqual(len(skin_elements(model,legacy)),10)
        for e in model.elements.values():
            if e.pid > 10:
                e.pid = 10
        self.assertAlmostEqual(ClosedSurfaceMargin(model,legacy).margin([.5,.5,.5]),.5)
        self.assertEqual(len(_surface_groups(model)),10)
        from Nastran.beam_plate_geometry import SKIN_PIDS as concept_pids
        self.assertEqual(set(concept_pids.values()),set(range(1,11)))

    def synthetic_mesh(self):
        zones = []
        for region,name in enumerate(verify.NAMES,4):
            left = name.startswith('l_')
            ymin,ymax = (-3.,-1.) if left else (1.,3.)
            zones.append(zone(region, 2.+region, 3.+region,ymin,ymax,41.3 if 'tail' in name or 'rudder' in name else 0.))
        config = self.config()
        return prepare_surface_mesh(TecplotDataset(zones, ['X','Y','Z']),config,mesh_role='structural'),config

    def test_synthetic_12_zone_caero_with_tilted_hinges_and_twisted_wing(self):
        mesh,config = self.synthetic_mesh()
        for node in mesh.nodes:
            if node.zone_name in ('region_7','region_11'):
                x,y,z = node.xyz
                node.xyz = (x,y,z+.12*(x-(2.+int(node.zone_name.split('_')[1])))*(abs(y)-1.))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            result = verify.verify_caero(mesh,config,[1.,0.,0.],folder)
            self.assertEqual(result['lifting_component_count'],11)
            aero = build_caero_model(mesh,config,SimpleNamespace(center_of_gravity_xyz=(1.,0.,0.)))
            for name in ('l_rudder','r_rudder'):
                control = next(c for c in aero.controls if c.left_component == name)
                card = next(c for c in aero.coordinate_cards if c[1] == control.left_cid)
                origin = np.asarray(card[3:6],float)
                axis = np.cross(np.asarray(card[6:9],float)-origin,np.asarray(card[9:12],float)-origin)
                self.assertAlmostEqual(abs(axis[2]/axis[1]),np.tan(np.deg2rad(41.3)),places=6)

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

    def test_horizontal_controls_keep_original_ray_columns_without_repair(self):
        from Nastran.internal_structure import _control_box_section
        config = self.config()
        for region,side in ((4,(-1.,1.)),(6,(-3.,-1.)),(10,(1.,3.))):
            with self.subTest(region=region):
                mesh = prepare_surface_mesh(TecplotDataset([zone(region,0.,1.,*side)],['X','Y','Z']),config,mesh_role='structural')
                name = config.component_name_map[f'region_{region}']
                nodes = dict(_component_nodes(mesh,config,'control_surface'))[name]
                triangles = _component_surface_triangles(mesh,name)
                layout = config.internal_box_layouts['control_surface']
                for fraction in layout['rib_span_fractions']:
                    geometry,columns,repaired = _control_box_section(
                        nodes,triangles,fraction,layout['spar_chord_fractions'],.056,config,
                        signed_span=name=='elev',
                    )
                    self.assertFalse(repaired)
                    x0,x1,y,_ = geometry
                    for spar,(x,bounds) in zip(layout['spar_chord_fractions'],columns):
                        self.assertEqual(float(x).hex(),float(x0+spar*(x1-x0)).hex())
                        self.assertEqual(bounds,_surface_vertical_bounds(triangles,x,y,config))

    def test_offline_driver_failure_reporting_and_path_protection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'verification'
            args = verify.parser().parse_args(['--output-dir',str(output)])
            with patch.object(verify,'build_baseline',side_effect=ValueError('synthetic missing input')), patch('subprocess.run',side_effect=AssertionError('external call')):
                state = verify.run(args)
            self.assertEqual(state['status'],'FAIL')
            self.assertEqual(state['solver_calls'],0)
            self.assertEqual(json.loads((output/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))['error'],'synthetic missing input')
            self.assertTrue((output/'任务说明.txt').is_file())
            protected = Path(temporary)/'historical'
            protected.mkdir()
            (protected/'old.txt').write_text('preserve')
            args.output_dir = protected
            with self.assertRaisesRegex(ValueError,'非本脚本管理'):
                verify.run(args)
            self.assertEqual((protected/'old.txt').read_text(),'preserve')

    def test_native_extraction_reads_modal_trim_and_mass_without_writing(self):
        from tests.test_sol103_shell_wingbox import ShellWingboxTests
        from pyNastran.bdf.bdf import CaseControlDeck
        from Nastran.pynastran_adapter import format_bdf_card
        physical,table,records = ShellWingboxTests.physical_free_modes()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'sol144').mkdir()
            mass = 'G R I D   P O I N T   W E I G H T   G E N E R A T O R\nREFERENCE POINT = 0\n M O\n'
            mass += ''.join('* '+' '.join(f'{v:.12E}' for v in row)+' *\n' for row in np.diag([10.,10.,10.,1.,2.,3.]))
            modal = 'R E A L   E I G E N V A L U E S\n'
            for mode,r in records.items():
                modal += f"{mode} {mode} {r['eigenvalue']:.14E} 0.0 {r['frequency_hz']:.14E} 1.0 1.0\n"
            model = BDF(debug=False)
            model.case_control_deck = CaseControlDeck(['SUBCASE 1'])
            for nid,node in physical.nodes.items():
                model.add_grid(nid,node.xyz)
            verify.configure_sol103(model)
            model.write_bdf(str(root/'main_sol103.bdf'),enddata=True)
            trim = BDF(debug=False).add_trim(1,4.,13123.768934002761,
                ['ANGLEA','PITCH','URDD5','LRUDDER','RRUDDER'],[float(np.deg2rad(10.)),0.,0.,0.,0.],aeqr=1.)
            (root/'sol144/aero_trim.bdf').write_text(''.join(format_bdf_card(trim.raw_fields(),size=16)))
            aero = 'AERODYNAMIC MONITOR POINT TOTAL VEHICLE COEFFICIENTS:\n'
            for system,axes in (('BODY',('CX','CY','CZ','CMX','CMY','CMZ')),
                                ('WIND',('CD','CY-WIND','CL','CM-ROLL','CM-PITCH','CM-YAW'))):
                aero += ''.join(f'{system} {axis} 1.000000E+00 0.000000E+00 N/A N/A 0.000000E+00 1.000000E+00\n' for axis in axes)
            aero += 'MONITOR POINT NAME = TOTAL\n'+''.join(f'{axis} 1.000000E+00 1.000000E+00\n' for axis in ('CX','CY','CZ','CMX','CMY','CMZ'))
            aero += '6001 ELEV CONTROL SURFACE FREE 1.000000E-02 RADIANS\n5003 URDD3 RIGID BODY FREE -1.000000E+00 LOAD FACTOR\n'
            for solution,folder,body in ((103,root,modal),(144,root/'sol144',aero)):
                (folder/f'main_sol{solution}.f06').write_text(body+mass+'END OF JOB\n')
                for suffix in ('op2','f04','log'):
                    (folder/f'main_sol{solution}.{suffix}').write_text('Warning/Fatal Message Summary  Occurrence\nAnalysis complete 0\n')
            before = {p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            outputs = [SimpleNamespace(eigenvectors={1:table}),
                       SimpleNamespace(displacements={1:SimpleNamespace(data=np.ones((1,20,6))*.01)})]
            with patch('pyNastran.op2.op2.read_op2',side_effect=outputs), patch.object(Path,'write_text',side_effect=AssertionError('native extraction wrote a file')), patch('subprocess.run',side_effect=AssertionError('external solver')):
                state = verify.extract_native_case(root)
            self.assertEqual(state['status'],'PASS',state)
            self.assertEqual(state['solutions']['103']['modal_check']['mode_counts'],{'RIGID_BODY':6,'ELASTIC':44})
            self.assertEqual(state['solutions']['144']['trim_solution']['ELEV'],.01)
            self.assertEqual(state['solutions']['144']['mass']['mass_kg'],10.)
            self.assertEqual(before,{p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_native_missing_and_fatal_outputs_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state = verify.extract_native_case(root)
            self.assertEqual(state['solutions']['103']['status'],'NOT_RUN')
            self.assertEqual(state['solver_calls'],0)
            for suffix in ('f06','op2','f04','log'):
                (root/f'main_sol103.{suffix}').write_text('END OF JOB\nSYSTEM FATAL MESSAGE 9999')
            with patch('pyNastran.op2.op2.read_op2') as reader:
                state = verify.extract_native_case(root)
            reader.assert_not_called()
            self.assertEqual(state['solutions']['103']['status'],'FAIL')

    def test_offline_corner_pipeline_conserves_written_reference_mass(self):
        from pyNastran.bdf.bdf import CaseControlDeck
        model = BDF(debug=False)
        model.sol = 103
        model.case_control_deck = CaseControlDeck(['TITLE = offline fixture', 'SUBCASE 1'])
        model.add_mat1(1,7e10,None,.33,rho=2700.)
        for pid in range(1,13):
            model.add_pshell(pid,1,.004,mid2=1,mid3=1)
        for n,p in enumerate(CORNERS.astype(float),1):
            model.add_grid(n,p)
        quads = ((1,3,4,2),(5,6,8,7),(1,2,6,5),(3,7,8,4),(1,5,7,3),(2,4,8,6))
        faces = [tuple(q[i] for i in ids) for q in quads for ids in ((0,1,2),(0,2,3))]
        for pid,face in enumerate(faces,1):
            model.add_ctria3(pid,pid,face)
        model.add_pshell(13000001,1,.004,mid2=1,mid3=1)
        for n,p in enumerate(((.2,.2,.2),(.6,.2,.2),(.2,.6,.2)),9):
            model.add_grid(n,p)
        model.add_ctria3(13,13000001,[9,10,11])
        model.add_rbe3(14,9,'123456',[1.],['123'],[[1,2,3]])
        roles = {13000001:'internal_control_surface_rib_panel'}
        checks = check_model(model,roles)
        mesh = SimpleNamespace(nodes=[SimpleNamespace(structural_nid=n,xyz=tuple(p.xyz)) for n,p in model.nodes.items()])
        owners = SimpleNamespace(internal_element_owner_components={13:['l_rudder']})
        cp = np.array([[x,y,z] for z in (0.,1.) for y in (0.,1.) for x in np.linspace(0.,1.,6)])
        field = verify.CombinedMap(verify.SculptorBodyMap(cp,[0.,0.,0.]),
                                   SculptorMaterialMap([('all',CORNERS,CORNERS+[.03,0.,0.])]))
        source = SimpleNamespace(xyz=CORNERS.astype(float),connectivity=np.array(faces)-1,region_ids=np.arange(4,16))
        target = SimpleNamespace(xyz=field.apply(source.xyz),connectivity=source.connectivity,region_ids=source.region_ids)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cases,sculptor = root/'corners',root/'source'
            cases.mkdir();sculptor.mkdir()
            (cases/'corner.msh').touch();(cases/'corner.def').touch();(sculptor/'cage.vol').touch()
            args = verify.parser().parse_args(['--output-dir',str(root/'out'),'--cases-dir',str(cases),'--sculptor-dir',str(sculptor),'--prepare-sol144'])
            def build_fixture(config,folder):
                folder.mkdir(parents=True)
                return model,mesh,owners,roles,checks
            with patch.object(verify,'build_baseline',side_effect=build_fixture), patch.object(verify,'verify_caero',return_value={'status':'PASS','lifting_component_count':11}), patch.object(verify,'load_field',return_value=field), patch.object(verify,'read_native_msh',side_effect=[source,target]), patch.object(verify,'prepare_sol144',return_value={'status':'PREPARED_NOT_RUN'}) as prepare, patch('subprocess.run',side_effect=AssertionError('external call')):
                state = verify.run(args)
            self.assertEqual(state['status'],'PASS',state)
            case = state['cases'][0]
            self.assertLessEqual(case['mass_conservation']['maximum_element_mass_relative_error'],1e-10)
            self.assertEqual(case['structure']['component_motion']['admissible_rigid_motions'],6)
            self.assertTrue((root/'out/deformed_cases/corner/main_sol103.bdf').is_file())
            self.assertEqual(prepare.call_count,2)
            self.assertTrue(all(call.args[3].name=='sol144' for call in prepare.call_args_list))


if __name__ == '__main__':
    unittest.main()
