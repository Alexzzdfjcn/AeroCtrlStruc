import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pyNastran.bdf.bdf import BDF
from Nastran.locked_morph_containment import ClosedSurfaceMargin,repair_reference_frame_envelope

class LockedContainmentTests(unittest.TestCase):
    def test_closed_triangle_cube_signed_distance(self):
        model=BDF(debug=False)
        for nid,point in enumerate([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],1):model.add_grid(nid,point)
        faces=[[1,3,2],[1,4,3],[5,6,7],[5,7,8],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,4,8],[3,8,7],[4,1,5],[4,5,8]]
        for eid,nodes in enumerate(faces,1):model.add_ctria3(eid,1,nodes)
        distance=ClosedSurfaceMargin(model)
        self.assertAlmostEqual(distance.margin([0,0,0]),1.)
        self.assertAlmostEqual(distance.margin([1.1,0,0]),-.1)
        del model.elements[1]
        with self.assertRaisesRegex(ValueError,'not a closed manifold'):ClosedSurfaceMargin(model)

    def test_local_frame_inset_preserves_hardware_connectivity(self):
        model=BDF(debug=False)
        for nid,point in enumerate([[.5,-1.01,-.4],[.5,1.01,-.4],[.5,1.01,.4],[.5,-1.01,.4]],1):model.add_grid(nid,point)
        for eid,nodes in enumerate([[1,2],[2,3],[3,4],[4,1]],1):model.add_cbeam(eid,50,nodes,[1,0,0],None)
        before_nodes=set(model.nodes);before_fields=[e.raw_fields() for e in model.elements.values()]
        config=SimpleNamespace(internal_structure_containment_tolerance=.001)
        fake=SimpleNamespace(margin=lambda p:float(1-max(abs(p[1]),abs(p[2]))))
        with patch('Nastran.locked_morph_containment.SurfaceSections',return_value=fake):
            result=repair_reference_frame_envelope(model,{50:'internal_fuselage_frame'},config)
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(set(model.nodes),before_nodes)
        self.assertEqual([e.raw_fields() for e in model.elements.values()],before_fields)
        self.assertGreaterEqual(result['minimum_incident_beam_margin_m'],.001-1e-6)

    def test_nonframe_outside_node_is_not_silently_repaired(self):
        model=BDF(debug=False);model.add_grid(1,[0,2,0]);model.add_grid(2,[1,2,0]);model.add_cbeam(1,80,[1,2],[0,0,1],None)
        config=SimpleNamespace(internal_structure_containment_tolerance=.001)
        with patch('Nastran.locked_morph_containment.SurfaceSections',return_value=SimpleNamespace(margin=lambda p:-1.)):
            with self.assertRaisesRegex(ValueError,'not localized'):
                repair_reference_frame_envelope(model,{80:'internal_fuselage_secondary_longeron'},config)

if __name__=='__main__':unittest.main()
