import unittest
from types import SimpleNamespace

from config import ProjectConfig
from mesh.mesh_data import (BeamElement, BeamNode, BeamProperty, EquivalentBeamModel,
                            InternalShellElement, InternalShellProperty, Rbe3Connection)
from Nastran.shell_wingbox_generation import finish_shell_wingbox


def generator_fixture():
    points={1:(1.025,-1.,-1.),2:(1.025,1.,-1.),3:(1.025,1.,1.),4:(1.025,-1.,1.),
            5:(1.,-.8,-.8),6:(1.,.8,-.8),7:(1.,.8,.8),8:(1.,-.8,.8),9:(1.,0.,0.),
            10:(.5,-.8,-.8),11:(.5,.8,-.8),12:(.5,.8,.8),13:(.5,-.8,.8)}
    nodes=[SimpleNamespace(structural_nid=n,xyz=points[n]) for n in range(1,5)]
    mesh=SimpleNamespace(nodes=nodes,components=[SimpleNamespace(structural_pid=2,component_name='fuselage')],
        elements=[SimpleNamespace(structural_eid=eid,structural_pid=2,element_type='CTRIA3',node_refs=ns)
                  for eid,ns in [(1,[1,2,3]),(2,[1,3,4])]],node_by_ref=lambda n:nodes[n-1])
    model=EquivalentBeamModel([],[],[BeamNode(n,points[n],'bulkhead',0) for n in range(5,14)],[],[],[])
    model.beam_properties=[BeamProperty(13000005,1,.006,.0001,.0001,.0001,'frame')]
    model.internal_shell_properties=[InternalShellProperty(24,1,.006,'internal_fuselage_bulkhead')]
    model.internal_shell_elements=[InternalShellElement(20+i,24,[9,a,b],'internal_fuselage_bulkhead')
        for i,(a,b) in enumerate([(5,6),(6,7),(7,8),(8,5)])]
    model.beam_elements=[BeamElement(30+i,13000005,9,n,(0.,1.,0.),'internal_fuselage_bulkhead_radial_stiffener')
        for i,n in enumerate(range(5,9))]
    model.beam_elements += [BeamElement(40+i,13000005,a,b,(1.,0.,0.),'internal_fuselage_frame')
        for i,(a,b) in enumerate([(5,6),(6,7),(7,8),(8,5),(10,11),(11,12),(12,13),(13,10)])]
    model.internal_element_owner_components={e.eid:['fuselage'] for e in model.beam_elements+model.internal_shell_elements}
    model.modal_rbe3_connections=[Rbe3Connection(50,9,[1,2,3],'internal_fuselage_longitudinal_box_aft_skin_support',9,False,'123','123')]
    return mesh,model


class AftCapConnectionsTests(unittest.TestCase):
    def test_interior_diaphragm_support_survives_final_flange_filter(self):
        mesh,model=generator_fixture()
        finish_shell_wingbox(mesh,model,ProjectConfig(internal_structure_min_clearance=.025))
        connections=[c for c in model.modal_rbe3_connections if c.refgrid==9]
        self.assertEqual(len(connections),1,'The final skin-flange filter dropped the existing aft-cap support.')
        self.assertEqual(connections[0].reference_components,'123')
        self.assertEqual(connections[0].independent_components,'123')
        self.assertIn(set(connections[0].independent_nids),[{1,2,3},{1,3,4}])

    def test_a_real_closure_opening_is_not_bridged(self):
        from Nastran.aft_cap_connections import aft_cap_support_patches
        from Nastran.shell_wingbox_generation import _material_view
        mesh,model=generator_fixture()
        mesh.elements=mesh.elements[:1]
        next(n for n in model.beam_nodes if n.nid==9).xyz=(1.,-.2,.3)
        view,roles=_material_view(mesh,model)
        patches,state=aft_cap_support_patches(view,roles,set(),.025)
        self.assertEqual(patches,[])
        self.assertEqual(state['outside_closing_skin_footprint'],[9])


if __name__=='__main__':
    unittest.main()
