from __future__ import annotations

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from mesh.mesh_data import BeamElement, BeamNode, BeamProperty, EquivalentBeamModel, InternalShellElement, InternalShellProperty
from Nastran.central_box import (improve_central_panel_quality, refine_tail_carrythrough,
                                 _fit_tail_carrythrough_vertices, _node_patch_segments)
from Nastran.fuselage_box import SurfaceSections, _pslg_mesh, remove_aft_bulkhead, extend_fuselage_box
from Nastran.fuselage_box_study import match_modes


class SurfaceSectionTest(unittest.TestCase):
    def test_patch_constraints_split_crossings_and_remove_overlapping_edges(self):
        import triangle
        vertices = np.asarray([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.],
                               [-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
        points, segments = _node_patch_segments(vertices,
            [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [6, 7], [5, 4]])
        np.testing.assert_array_equal(points[:len(vertices)], vertices)
        self.assertEqual(len(points), 9)
        self.assertEqual(len(segments), 12)
        center = next(i for i, point in enumerate(points) if np.linalg.norm(point) < 1e-8)
        self.assertEqual(sum(center in edge for edge in segments), 4)
        result = triangle.triangulate(dict(vertices=points, segments=segments), 'pq20Q')
        triangles = result['vertices'][result['triangles']]
        areas = np.abs(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]))/2
        self.assertTrue(np.all(areas > 0))
        self.assertAlmostEqual(float(areas.sum()), 4.)

    def test_shared_tail_vertex_fit_preserves_xy_and_clears_a_surface_recess(self):
        from shapely.geometry import Point, Polygon
        outline = np.asarray([[-2., 0.], [2., 0.], [2., .05], [.3, .01], [-.3, .01], [-2., .05]])
        region = Polygon(outline)
        points = [(0., -1., .025), (0., 1., .025), (1., 0., .005)]
        role = 'internal_horizontal_tail_root_carrythrough_web'
        model = SimpleNamespace(beam_nodes=[BeamNode(i+1, point, role, 0) for i, point in enumerate(points)],
                                internal_shell_elements=[InternalShellElement(1, 1, [1, 2, 3], role)])
        def margin(point):
            point = Point(point[1:])
            return point.distance(region.boundary)*(1 if region.covers(point) else -1)
        surface = SimpleNamespace(axes=(0, 1, 2), margin=margin,
            segments=lambda x: np.stack((outline, np.roll(outline, -1, axis=0)), axis=1))
        result = _fit_tail_carrythrough_vertices(model, surface, .025)
        self.assertEqual(result['status'], 'PASS')
        self.assertGreater(result['adjusted_nodes'], 0)
        self.assertEqual([node.nid for node in model.beam_nodes], [1, 2, 3])
        np.testing.assert_array_equal(np.asarray([node.xyz[:2] for node in model.beam_nodes]),
                                      np.asarray(points)[:, :2])
        fitted = np.asarray([node.xyz for node in model.beam_nodes])
        samples = [(a+b)/2 for a, b in zip(fitted, np.roll(fitted, -1, axis=0))]+[fitted.mean(0)]
        self.assertTrue(all(margin(point) >= 0 for point in samples))

    def test_infeasible_tail_vertex_fit_preserves_original_grids(self):
        role = 'internal_horizontal_tail_root_carrythrough_web'
        points = [(0., -1., .5), (1., -1., .5), (0., 1., .5)]
        model = SimpleNamespace(beam_nodes=[BeamNode(i+1, point, role, 0) for i, point in enumerate(points)],
                                internal_shell_elements=[InternalShellElement(1, 1, [1, 2, 3], role)])
        def segments(x):
            bottom = 2. if .25 < x < .75 else 0.
            outline = np.asarray([[-2., bottom], [2., bottom], [2., bottom+1], [-2., bottom+1]])
            return np.stack((outline, np.roll(outline, -1, axis=0)), axis=1)
        surface = SimpleNamespace(axes=(0, 1, 2), segments=segments)
        with self.assertRaisesRegex(ValueError, 'section fit failed'):
            _fit_tail_carrythrough_vertices(model, surface, .025)
        self.assertEqual([node.xyz for node in model.beam_nodes], points)

    def test_tail_box_follows_a_concave_body_section(self):
        points = [(x, y, z) for x in (20., 23.) for y in (-1.3, 1.3) for z in (.5, .8)]
        model = EquivalentBeamModel([], [], [BeamNode(i+1, p, 'fixture', 0)
                                             for i, p in enumerate(points)], [], [], [])
        role = 'internal_horizontal_tail_root_carrythrough_web'
        model.beam_properties = [BeamProperty(31, 1, .002, 2e-5, 1e-5, 3e-5,
                                             'internal_fuselage_secondary_longeron')]
        for ids in ([1, 3, 4, 2], [5, 7, 8, 6], [1, 5, 7, 3], [2, 4, 8, 6]):
            for tri in (ids[:3], [ids[0], ids[2], ids[3]]):
                model.internal_shell_elements.append(InternalShellElement(
                    len(model.internal_shell_elements)+1, 20, tri, role))
        outline = np.asarray([[-2., 0.], [2., 0.], [2., 1.], [.4, .74], [-.4, .74], [-2., 1.]])
        from shapely.geometry import Point, Polygon
        region = Polygon(outline)
        def margin(point):
            point = Point(point[1:])
            return point.distance(region.boundary) * (1 if region.covers(point) else -1)
        surface = SimpleNamespace(axes=(0,1,2), margin=margin,
            segments=lambda x: np.stack((outline, np.roll(outline, -1, axis=0)), axis=1))
        config = SimpleNamespace(fuselage_longitudinal_box_enabled=True,
            fuselage_longitudinal_box_target_edge=.3, fuselage_longitudinal_box_stringer_spacing=.5,
            internal_structure_min_clearance=.005,
            aircraft_axis_map={'longitudinal': 'x', 'lateral': 'y', 'vertical': 'z'})
        with patch('Nastran.fuselage_box.SurfaceSections', return_value=surface):
            refine_tail_carrythrough(model, config, object())
        self.assertTrue(all(region.covers(Point(n.xyz[1:])) for n in model.beam_nodes))
        near_center = [n for n in model.beam_nodes if abs(n.xyz[1]) < .4]
        self.assertTrue(near_center)
        self.assertLess(max(n.xyz[2] for n in near_center), .74)

    def test_panel_quality_refinement_splits_attached_beams_conformingly(self):
        model = EquivalentBeamModel([], [], [
            BeamNode(i+1, p, 'fixture', 0) for i, p in enumerate(
                [(0., 0., 0.), (1., 0., 0.), (1., .05, 0.), (0., .05, 0.)])
        ], [], [], [])
        role = 'internal_fuselage_longitudinal_box'
        model.internal_shell_elements = [InternalShellElement(1, 10, [1, 2, 3], role),
                                         InternalShellElement(2, 10, [1, 3, 4], role)]
        model.beam_elements = [BeamElement(3, 20, 1, 2, (0, 0, 1), role+'_stringer')]
        improve_central_panel_quality(model)
        nodes = {n.nid: np.asarray(n.xyz) for n in model.beam_nodes}
        area = 0.
        for e in model.internal_shell_elements:
            p = np.asarray([nodes[n] for n in e.node_ids])
            area2 = np.linalg.norm(np.cross(p[1]-p[0], p[2]-p[0]))
            lengths = np.sum((np.roll(p, -1, axis=0)-p)**2, axis=1)
            self.assertLessEqual(lengths.max()/area2, 5.00001)
            area += area2/2
        self.assertAlmostEqual(area, .05)
        self.assertAlmostEqual(sum(np.linalg.norm(nodes[e.ga]-nodes[e.gb])
                                   for e in model.beam_elements), 1.)
        self.assertGreater(len(model.beam_elements), 1)
        panel_edges = {tuple(sorted(edge)) for e in model.internal_shell_elements
                       for edge in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1])}
        self.assertTrue(all(tuple(sorted((e.ga, e.gb))) in panel_edges for e in model.beam_elements))

    def test_tail_center_refinement_preserves_caps_and_shares_root_ribs(self):
        points=[(x,y,z) for x in (20.,23.) for y in (-1.3,1.3) for z in (.5,.8)]
        model=EquivalentBeamModel([],[],[BeamNode(i+1,p,'fixture',0) for i,p in enumerate(points)],[],[],[])
        model.beam_properties=[BeamProperty(30,1,.024,.0006,.00024,.00084,
            'internal_horizontal_tail_root_carrythrough_cap'),
            BeamProperty(31,1,.002,2e-5,1e-5,3e-5,'internal_fuselage_secondary_longeron')]
        model.internal_shell_properties=[InternalShellProperty(20,1,.004,
            'internal_horizontal_tail_root_carrythrough_web')]
        for ids,role in [([1,3,4,2],'internal_horizontal_tail_root_carrythrough_web'),
                         ([5,7,8,6],'internal_horizontal_tail_root_carrythrough_web'),
                         ([1,5,7,3],'internal_horizontal_tail_root_carrythrough_web'),
                         ([2,4,8,6],'internal_horizontal_tail_root_carrythrough_web'),
                         ([1,2,6,5],'internal_horizontal_tail_rib_panel'),
                         ([3,7,8,4],'internal_horizontal_tail_rib_panel')]:
            for tri in (ids[:3],[ids[0],ids[2],ids[3]]):
                model.internal_shell_elements.append(InternalShellElement(len(model.internal_shell_elements)+1,20,tri,role))
        for i,(ga,gb) in enumerate([(1,3),(2,4),(5,7),(6,8)]):
            model.beam_elements.append(BeamElement(100+i,30,ga,gb,(0,0,1),
                'internal_horizontal_tail_root_carrythrough_cap'))
        for nid, p in enumerate([(20.,0.,.5),(20.,0.,.8),(23.,0.,.5),(23.,0.,.8)], 9):
            model.beam_nodes.append(BeamNode(nid,p,'fixture_center',0))
        for ids in [(1,2,5,6),(3,4,7,8),(9,10,11,12)]:
            model.internal_structure_station_rows.append(dict(
                structure_kind='horizontal_tail_root_carrythrough',
                front_lower_grid=ids[0],front_upper_grid=ids[1],
                rear_lower_grid=ids[2],rear_upper_grid=ids[3]))
        config=SimpleNamespace(fuselage_longitudinal_box_enabled=True,
            fuselage_longitudinal_box_target_edge=.3,fuselage_longitudinal_box_stringer_spacing=.5,
            aircraft_axis_map={'longitudinal':'x','lateral':'y','vertical':'z'})
        refine_tail_carrythrough(model,config)
        self.assertEqual(model.beam_properties[0].area,.024)
        self.assertEqual(model.beam_properties[0].i1,.0006)
        panels=[e for e in model.internal_shell_elements if e.component_name.endswith('carrythrough_web')]
        ribs=[e for e in model.internal_shell_elements if e.component_name.endswith('rib_panel')]
        self.assertGreater(len(panels),100)
        self.assertGreater(len({n for e in panels for n in e.node_ids}&{n for e in ribs for n in e.node_ids}),8)
        cap=[e for e in model.beam_elements if e.pid==30]
        node_map={n.nid:np.asarray(n.xyz) for n in model.beam_nodes}
        self.assertAlmostEqual(sum(np.linalg.norm(node_map[e.ga]-node_map[e.gb]) for e in cap),10.4)
        self.assertTrue(any(e.component_name.endswith('carrythrough_stringer') for e in model.beam_elements))
        stringers=[e for e in model.beam_elements if e.component_name.endswith('carrythrough_stringer')]
        self.assertTrue(any(node_map[e.ga][1]>.5 for e in stringers))
        self.assertAlmostEqual(sum(np.linalg.norm(node_map[e.ga]-node_map[e.gb]) *
            (node_map[e.ga][1]+node_map[e.gb][1])/2 for e in stringers),0.,places=5)
        self.assertTrue(all(np.linalg.norm(np.cross(node_map[e.node_ids[1]]-node_map[e.node_ids[0]],
            node_map[e.node_ids[2]]-node_map[e.node_ids[0]]))>1e-10 for e in panels))

    def test_repeated_modes_use_subspace_mac(self):
        vectors = np.eye(30).reshape(30,10,3)
        candidate = vectors.copy()
        candidate[6] = (vectors[6]+vectors[7])/np.sqrt(2)
        candidate[7] = (vectors[6]-vectors[7])/np.sqrt(2)
        frequencies = np.array([0.]*6+[10.,10.01]+list(np.arange(14.,58.,2.)))
        ids = np.arange(1,11)
        with patch('Nastran.fuselage_box_study._read_modal_vectors',side_effect=[
            (frequencies,ids,vectors),(frequencies,ids,candidate)
        ]):
            rows=match_modes('reference.op2','candidate.op2',set(ids))
        self.assertLess(rows[0]['mac'],.90)
        self.assertGreater(rows[0]['comparison_metric'],.999)
        self.assertEqual(rows[0]['comparison_method'],'minimum_subspace_MAC')
        self.assertEqual(rows[0]['status'],'PASS')
        self.assertEqual(len({r['candidate_mode'] for r in rows}),len(rows))
        separated=frequencies.copy();separated[7]=10.3
        merged=frequencies.copy();merged[6]=10.2;merged[7]=10.21
        with patch('Nastran.fuselage_box_study._read_modal_vectors',side_effect=[
            (separated,ids,vectors),(merged,ids,candidate)
        ]):
            rows=match_modes('reference.op2','candidate.op2',set(ids))
        self.assertGreater(rows[0]['comparison_metric'],.999)
        self.assertEqual(rows[0]['comparison_method'],'minimum_subspace_MAC')

    def test_extension_shares_nodes_with_bulkheads_carrythrough_and_elevator(self):
        model = EquivalentBeamModel([],[],[],[],[],[])
        model.internal_shell_properties = [InternalShellProperty(10,1,.004,'carrythrough'),
                                           InternalShellProperty(20,1,.006,'bulkhead')]
        model.beam_properties = [BeamProperty(30,1,.002,2e-5,1e-5,3e-5,
                                              'internal_fuselage_secondary_longeron')]
        registry={}
        def node(x,y,z,owner='fuselage'):
            key=(x,y,z)
            if key not in registry:
                n=BeamNode(len(registry)+1,key,'fixture',0)
                registry[key]=n
                model.beam_nodes.append(n)
                model.internal_node_owner_components[n.nid]=[owner]
            return registry[key].nid
        def quad(ids,pid,role):
            for tri in (ids[:3],[ids[0],ids[2],ids[3]]):
                model.internal_shell_elements.append(InternalShellElement(
                    len(model.internal_shell_elements)+1,pid,tri,role))
        carry='internal_wing_root_carrythrough_web'
        for x in (2.,3.,4.):
            quad([node(x,-1.,-.1),node(x,1.,-.1),node(x,1.,.1),node(x,-1.,.1)],10,carry)
        for x in (2.,3.):
            for z in (-.1,.1):
                quad([node(x,-1.,z),node(x+1, -1.,z),node(x+1,1.,z),node(x,1.,z)],10,carry)
        for x in (1.,3.,6.):
            quad([node(x,-2.5,-1.5),node(x,2.5,-1.5),node(x,2.5,1.5),node(x,-2.5,1.5)],
                 20,'internal_fuselage_bulkhead')
        for i,y in enumerate((-1.,0.,1.)):
            low=node(6.2,y,-.1,'elev');high=node(6.2,y,.1,'elev')
            model.internal_structure_station_rows.append({
                'structure_kind':'control_surface_box','chain':'elev','front_lower_grid':low,'front_upper_grid':high})
        quad([node(6.2,-1.,-.1,'elev'),node(6.2,1.,-.1,'elev'),
              node(6.2,1.,.1,'elev'),node(6.2,-1.,.1,'elev')],10,'internal_control_surface_spar_web')
        outer=[(x,y,z) for x in (0.,7.) for y,z in [(-3.,-2.),(3.,-2.),(3.,2.),(-3.,2.)]]
        faces=[]
        for ids in ([0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]):
            faces += [[ids[0]+1,ids[1]+1,ids[2]+1],[ids[0]+1,ids[2]+1,ids[3]+1]]
        mesh=SimpleNamespace(node_by_ref=lambda n: SimpleNamespace(xyz=outer[n-1]),
                             nodes=[SimpleNamespace(zone_name='region_4', xyz=(6., 0., 0.))],
                             components=[SimpleNamespace(zone_name='region_4', component_name='elev')],
                             elements=[SimpleNamespace(node_refs=f) for f in faces])
        config=SimpleNamespace(fuselage_longitudinal_box_enabled=True,
             aircraft_axis_map={'longitudinal':'x','lateral':'y','vertical':'z'},
             internal_structure_grid_id_offset=1000,internal_structure_element_id_offset=2000,
             fuselage_longitudinal_box_thickness=.004,material_id=1,
             fuselage_longitudinal_box_stringer_spacing=.50,
             fuselage_longitudinal_box_target_edge=.3,internal_structure_min_clearance=.025,
             internal_structure_clearance_ratio=.02)
        extend_fuselage_box(mesh,model,config)
        groups={}
        for e in model.internal_shell_elements:
            groups.setdefault(e.component_name,set()).update(e.node_ids)
        box=groups['internal_fuselage_longitudinal_box']
        self.assertGreater(len(box & groups[carry]),3)
        self.assertGreater(len(box & groups['internal_fuselage_bulkhead']),3)
        self.assertGreater(len(box & groups['internal_control_surface_spar_web']),3)
        self.assertEqual(len(model.beam_nodes),len({n.nid for n in model.beam_nodes}))
        self.assertTrue(all(len(set(e.node_ids))==3 for e in model.internal_shell_elements))
        stringers=[e for e in model.beam_elements
                   if e.component_name=='internal_fuselage_longitudinal_box_stringer']
        self.assertTrue(stringers)
        skin_nodes=groups['internal_fuselage_longitudinal_box'] | groups[carry]
        self.assertTrue(all(e.ga in skin_nodes and e.gb in skin_nodes for e in stringers))
        node_map={n.nid:n for n in model.beam_nodes}
        aft_nodes = [n for n in model.beam_nodes
                     if n.component_name == 'internal_fuselage_longitudinal_box' and n.xyz[0] > 6.01]
        self.assertTrue(aft_nodes)
        self.assertTrue(all('elev' in model.internal_node_owner_components[n.nid] for n in aft_nodes))
        self.assertTrue(all(abs(node_map[e.ga].xyz[0]-node_map[e.gb].xyz[0])>1e-5
                            for e in stringers))
        self.assertEqual(model.beam_properties[0].area,.002)
        self.assertTrue(any(2.<node_map[e.ga].xyz[0]<4. for e in stringers))

    def test_surface_sections_include_preprocessed_quadrilateral_skin(self):
        points = [(x, y, z) for x in (0., 1.) for y, z in
                  ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
        faces = ([1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 6, 5],
                 [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8])
        mesh = SimpleNamespace(elements=[SimpleNamespace(node_refs=face) for face in faces],
                               node_by_ref=lambda nid: SimpleNamespace(xyz=points[nid-1]))
        config = SimpleNamespace(aircraft_axis_map={'longitudinal': 'x', 'lateral': 'y', 'vertical': 'z'})
        sections = SurfaceSections(mesh, config)
        self.assertAlmostEqual(sections.margin((.5, .5, .5)), .5)
        self.assertLess(sections.margin((.5, 1.5, .5)), 0.)

    def test_concave_surface_is_not_treated_as_convex_hull(self):
        from shapely.geometry import Polygon
        outline = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
        vertices, tris = _pslg_mesh(Polygon(outline), [])
        nodes = [SimpleNamespace(xyz=(x, *point)) for x in (0., 4.) for point in vertices]
        count = len(vertices)
        faces = []
        for tri in tris:
            faces += [list(tri+1), list(tri+count+1)]
        for i in range(len(outline)):
            a = next(j for j, p in enumerate(vertices) if np.allclose(p, outline[i]))
            b = next(j for j, p in enumerate(vertices) if np.allclose(p, outline[(i+1) % len(outline)]))
            faces += [[a+1,b+1,b+count+1], [a+1,b+count+1,a+count+1]]
        mesh = SimpleNamespace(elements=[SimpleNamespace(node_refs=f) for f in faces],
                               node_by_ref=lambda n: nodes[n-1])
        config = SimpleNamespace(aircraft_axis_map={'longitudinal':'x','lateral':'y','vertical':'z'})
        sections = SurfaceSections(mesh, config)
        self.assertGreater(sections.margin((2.,0.5,2.)), 0.)
        self.assertLess(sections.margin((2.,2.,2.)), 0.)
        self.assertLess(sections.margin((5.,0.5,0.5)), 0.)

    def test_constrained_mesh_preserves_panel_intersection(self):
        from shapely.geometry import LineString, Polygon
        vertices, tris = _pslg_mesh(Polygon([(0,0),(2,0),(2,2),(0,2)]),
                                   [LineString([(1,0),(1,2)]),LineString([(0,1),(2,1)])])
        center = next(i for i,p in enumerate(vertices) if np.allclose(p, (1,1)))
        self.assertTrue(any(center in tri for tri in tris))
        area = sum(abs(np.linalg.det(np.column_stack((vertices[t[1]]-vertices[t[0]],
                                                      vertices[t[2]]-vertices[t[0]]))))/2 for t in tris)
        self.assertAlmostEqual(area, 4.)
        for tri in tris:
            p = vertices[tri]
            self.assertFalse(p[:,0].min() < 1-1e-8 and p[:,0].max() > 1+1e-8)
            self.assertFalse(p[:,1].min() < 1-1e-8 and p[:,1].max() > 1+1e-8)

    def test_only_last_bulkhead_is_removed_and_shared_box_nodes_remain(self):
        nodes = [BeamNode(i+1,p,'internal_fuselage_bulkhead_grid',0) for i,p in enumerate(
            [(1,0,0),(1,1,0),(1,0,1),(2,0,0),(2,1,0),(2,0,1),(3,1,0)])]
        model = EquivalentBeamModel([],[],nodes,[],[],[])
        model.internal_shell_elements = [
            InternalShellElement(1,10,[1,2,3],'internal_fuselage_bulkhead'),
            InternalShellElement(2,10,[4,5,6],'internal_fuselage_bulkhead'),
            InternalShellElement(3,11,[2,5,7],'internal_fuselage_longitudinal_box'),
        ]
        config = SimpleNamespace(fuselage_aft_bulkhead_enabled=False,
                                 aircraft_axis_map={'longitudinal':'x'})
        remove_aft_bulkhead(model,config)
        self.assertEqual({1,3},{e.eid for e in model.internal_shell_elements})
        self.assertIn(5,{n.nid for n in model.beam_nodes})
        self.assertNotIn(4,{n.nid for n in model.beam_nodes})

    def test_tail_carrythrough_stringer_snaps_to_center_tie_without_slit(self):
        model = EquivalentBeamModel([],[],[],[],[],[])
        # Span 4.69263 has odd 5th decimal so 0.5*span differs from round(0.5*span, 5) by 5e-6 m.
        half_span = 2.346315
        coords = [(20.,-half_span,.5),(20.,-half_span,.8),(20.,half_span,.5),(20.,half_span,.8),
                  (22.,-half_span,.5),(22.,-half_span,.8),(22.,half_span,.5),(22.,half_span,.8)]
        model.beam_nodes = [BeamNode(i+1, p, 'fixture', 0) for i, p in enumerate(coords)]
        model.beam_properties = [
            BeamProperty(30, 1, .024, .0006, .00024, .00084, 'internal_horizontal_tail_root_carrythrough_cap'),
            BeamProperty(31, 1, .002, 2e-5, 1e-5, 3e-5, 'internal_fuselage_secondary_longeron'),
        ]
        model.internal_shell_properties = [InternalShellProperty(20, 1, .004, 'internal_horizontal_tail_root_carrythrough_web')]
        for ids in ([1,3,4,2], [5,7,8,6], [1,5,7,3], [2,4,8,6]):
            for tri in (ids[:3], [ids[0], ids[2], ids[3]]):
                model.internal_shell_elements.append(InternalShellElement(
                    len(model.internal_shell_elements)+1, 20, tri, 'internal_horizontal_tail_root_carrythrough_web'))
        for i, (ga, gb) in enumerate([(1,3),(2,4),(5,7),(6,8)]):
            model.beam_elements.append(BeamElement(100+i, 30, ga, gb, (0,0,1), 'internal_horizontal_tail_root_carrythrough_cap'))
        for nid, p in enumerate([(20.,0.,.5),(20.,0.,.8),(22.,0.,.5),(22.,0.,.8),(21.,0.,.5),(21.,0.,.8)], 9):
            model.beam_nodes.append(BeamNode(nid, p, 'fixture_center', 0))
        for i, (ga, gb) in enumerate([(9,13),(13,11),(10,14),(14,12)], 200):
            model.beam_elements.append(BeamElement(i, 30, ga, gb, (0,0,1), 'internal_horizontal_tail_root_carrythrough_frame_tie'))
        for ids in [(1,2,5,6),(3,4,7,8),(9,10,11,12)]:
            model.internal_structure_station_rows.append(dict(
                structure_kind='horizontal_tail_root_carrythrough',
                front_lower_grid=ids[0], front_upper_grid=ids[1],
                rear_lower_grid=ids[2], rear_upper_grid=ids[3]))
        config = SimpleNamespace(fuselage_longitudinal_box_enabled=True,
            fuselage_longitudinal_box_target_edge=.3, fuselage_longitudinal_box_stringer_spacing=.5,
            aircraft_axis_map={'longitudinal':'x','lateral':'y','vertical':'z'})
        refine_tail_carrythrough(model, config)
        panels = [e for e in model.internal_shell_elements if e.component_name.endswith('carrythrough_web')]
        edges = {tuple(sorted((a, b))) for e in panels for a, b in zip(e.node_ids, e.node_ids[1:]+e.node_ids[:1])}
        stringers = [e for e in model.beam_elements if e.component_name.endswith('carrythrough_stringer')]
        self.assertGreater(len(stringers), 0)
        self.assertEqual(sum(tuple(sorted((e.ga, e.gb))) not in edges for e in stringers), 0)


if __name__ == '__main__':
    unittest.main()
