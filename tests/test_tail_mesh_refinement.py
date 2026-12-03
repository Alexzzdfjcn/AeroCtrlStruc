import unittest
from collections import Counter
from copy import deepcopy

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.tail_mesh_refinement import refine_tail_mesh


def fixture():
    model = BDF(debug=False)
    for n, p in {1:(0.,0.,0.),2:(1.,0.,0.),3:(.4,.12,0.),4:(.5,-.2,0.),
                 5:(3.,0.,0.),6:(3.1,0.,0.),7:(3.,.1,0.)}.items():
        model.add_grid(n,p)
    model.add_ctria3(10,13000022,[1,2,3])
    model.add_ctria3(11,8,[2,1,4])
    model.add_ctria3(12,8,[5,6,7])
    model.add_cbeam(13,20,[1,2],[0.,0.,1.],None)
    return model


def area(model, element):
    a,b,c=[model.nodes[n].xyz for n in element.node_ids]
    return np.linalg.norm(np.cross(b-a,c-a))/2


class TailMeshRefinementTests(unittest.TestCase):
    def test_shared_shell_edge_and_beam_receive_identical_midpoints(self):
        m=fixture();original=deepcopy(m.elements[12]);a=sum(area(m,e) for e in m.elements.values() if e.type=='CTRIA3')
        result=refine_tail_mesh(m,.3)
        self.assertLessEqual(result['maximum_tail_edge_m'],.3*(1+1e-12))
        self.assertAlmostEqual(sum(area(m,e) for e in m.elements.values() if e.type=='CTRIA3'),a)
        self.assertEqual(m.elements[12].raw_fields(),original.raw_fields())
        lengths=[np.linalg.norm(m.nodes[e.ga].xyz-m.nodes[e.gb].xyz) for e in m.elements.values() if e.type=='CBEAM']
        self.assertAlmostEqual(sum(lengths),1.)
        self.assertTrue(all(e.pid==20 and np.array_equal(e.x,[0.,0.,1.]) for e in m.elements.values() if e.type=='CBEAM'))
        # Every interior stiffener node participates in triangles on both sides.
        for n in {n for e in m.elements.values() if e.type=='CBEAM' for n in e.node_ids}-{1,2}:
            self.assertEqual({e.pid for e in m.elements.values() if e.type=='CTRIA3' and n in e.node_ids},{13000022,8})
        self.assertEqual(refine_tail_mesh(m,.3).get('added_grids',0),0)

    def test_all_triangle_split_patterns_preserve_normal_and_no_hanging_nodes(self):
        for target in (.9,.7,.4,.15):
            m=fixture();refine_tail_mesh(m,target)
            edges=Counter(tuple(sorted((a,b))) for e in m.elements.values() if e.type=='CTRIA3'
                          for a,b in zip(e.node_ids,e.node_ids[1:]+e.node_ids[:1]))
            for e in m.elements.values():
                if e.type!='CTRIA3':continue
                a,b,c=[m.nodes[n].xyz for n in e.node_ids]
                self.assertGreater(np.cross(b-a,c-a)[2],0)
                for i,j in zip(e.node_ids,e.node_ids[1:]+e.node_ids[:1]):
                    p,q=m.nodes[i].xyz,m.nodes[j].xyz
                    for n,node in m.nodes.items():
                        if n in (i,j):continue
                        s=np.dot(node.xyz-p,q-p)/np.dot(q-p,q-p)
                        self.assertFalse(1e-9<s<1-1e-9 and np.linalg.norm(node.xyz-p-s*(q-p))<1e-10)

    def test_nonpositive_target_is_rejected(self):
        with self.assertRaises(ValueError):refine_tail_mesh(fixture(),0)


class TailCommonEdgeTests(unittest.TestCase):
    def test_opposite_long_edge_shares_the_existing_stiffener_chain(self):
        from Nastran.central_box import tail_shell_edge_splits
        coordinates={1:np.array([0.,0.,0.]),2:np.array([1.,0.,0.]),
                     3:np.array([.5,0.,7.8e-6]),4:np.array([.5,.5,0.]),5:np.array([.5,-.5,0.])}
        faces=[(10,[1,3,4]),(11,[3,2,4]),(12,[2,1,5])]
        result=tail_shell_edge_splits(coordinates,faces,{1,2,3})
        self.assertEqual(set(result),{12})
        self.assertEqual(len(result[12]),2)
        self.assertTrue(all(3 in triangle for triangle in result[12]))
        self.assertEqual(tail_shell_edge_splits(coordinates,[(12+i,ns) for i,ns in enumerate(result[12])],{1,2,3}),{})

    def test_actual_trace_check_rejects_a_hanging_opposite_plate_edge(self):
        from Nastran.generated_structure_validation import tail_trace_topology
        from Nastran.tail_mesh_refinement import conform_tail_panel_edges
        m=BDF(debug=False)
        for n,p in {1:(0.,0.,0.),2:(1.,0.,0.),3:(.5,0.,7.8e-6),4:(.5,.5,0.),5:(.5,-.5,0.)}.items():m.add_grid(n,p)
        for eid,ns in [(10,[1,3,4]),(11,[3,2,4]),(12,[2,1,5])]:m.add_ctria3(eid,13000022,ns)
        m.add_cbeam(20,13000030,[1,3],[0.,0.,1.],None)
        m.add_cbeam(21,13000030,[3,2],[0.,0.,1.],None)
        with self.assertRaisesRegex(ValueError,'hanging'):tail_trace_topology(m)
        self.assertEqual(conform_tail_panel_edges(m)['split_facets'],1)
        self.assertEqual(tail_trace_topology(m)['hanging_stiffener_grids_on_shell_edges'],0)

    def test_nonstiffener_plate_seam_is_welded_and_both_sides_share_edges(self):
        from Nastran.tail_mesh_refinement import conform_tail_panel_edges
        m=BDF(debug=False)
        for n,p in {1:(0.,0.,0.),2:(1.,0.,0.),3:(.5,0.,0.),4:(.5,.5,0.),
                    5:(0.,0.,7.8e-6),6:(1.,0.,7.8e-6),7:(.5,-.5,7.8e-6)}.items():m.add_grid(n,p)
        for eid,ns in [(10,[1,3,4]),(11,[3,2,4]),(12,[6,5,7])]:m.add_ctria3(eid,13000022,ns)
        from Nastran.generated_structure_validation import tail_panel_seam_topology
        with self.assertRaisesRegex(ValueError,'seams'):tail_panel_seam_topology(m)
        result=conform_tail_panel_edges(m)
        self.assertEqual(tail_panel_seam_topology(m)['hanging_seam_grids'],0)
        self.assertEqual(result['welded_seam_grids'],2)
        counts=Counter(tuple(sorted((a,b))) for e in m.elements.values() for a,b in zip(e.node_ids,e.node_ids[1:]+e.node_ids[:1]))
        self.assertEqual(counts[1,3],2)
        self.assertEqual(counts[2,3],2)
        self.assertNotIn(5,m.nodes)
        self.assertNotIn(6,m.nodes)
        self.assertEqual(conform_tail_panel_edges(m)['welded_seam_grids'],0)

    def test_panel_seam_welding_protects_distinct_dependent_points(self):
        from Nastran.central_box import tail_boundary_aliases
        xyz={1:np.array([0.,0.,0.]),2:np.array([1.,0.,0.]),3:np.array([0.,1.,0.]),
             4:np.array([0.,0.,7.8e-6]),5:np.array([1.,-1.,0.])}
        with self.assertRaisesRegex(ValueError,'dependent'):
            tail_boundary_aliases(xyz,[(10,[1,2,3]),(11,[4,2,5])],{1,4})


if __name__=='__main__':
    unittest.main()
