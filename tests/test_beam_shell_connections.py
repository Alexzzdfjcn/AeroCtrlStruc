from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mesh.mesh_data import BeamElement, BeamNode, EquivalentBeamModel, Rbe3Connection
from Nastran.beam_shell_connections import configure_moment_connections, rigid_patch_matrix, stable_beam_orientation
from Nastran.spline_writer import write_surface_beam_modal_coupling
from tests.test_bdf_writer import _config


class MomentConnectionTest(unittest.TestCase):
    def fixture(self):
        mesh = SimpleNamespace(nodes=[SimpleNamespace(structural_nid=i+10, xyz=p)
            for i,p in enumerate([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)])])
        model = EquivalentBeamModel([],[],[BeamNode(1,(0,0,.1),'elev',0),
            BeamNode(2,(0,1,.1),'elev',0)],
            [BeamElement(100,20,1,2,(1,0,0),'internal_control_surface_spar_cap')],[],[])
        model.internal_element_owner_components[100]=['elev']
        model.modal_rbe3_connections=[Rbe3Connection(200,1,[10,11,12,13],'internal_control_surface_elev')]
        return mesh,model

    def test_reference_rotations_are_transferred_using_only_skin_translations(self):
        mesh,model=self.fixture();config=_config('unused')
        configure_moment_connections(mesh,model,config)
        connection=model.modal_rbe3_connections[0]
        self.assertEqual(connection.reference_components,'123456')
        self.assertEqual(connection.independent_components,'123')
        design,length=rigid_patch_matrix([n.xyz for n in mesh.nodes],np.array([0,0,.1]))
        motion=np.array([1.,2.,3.,.1,.2,.3])
        recovered=np.linalg.lstsq(design,design@np.r_[motion[:3],motion[3:]*length],rcond=None)[0]
        np.testing.assert_allclose(recovered[3:]/length,motion[3:])
        with tempfile.TemporaryDirectory() as directory:
            path=write_surface_beam_modal_coupling(config,Path(directory)/'coupling.bdf',model)
            from pyNastran.bdf.bdf import BDF
            bdf=BDF(debug=False);bdf.read_bdf(str(path),punch=True,xref=False)
            card=bdf.rigid_elements[200]
            self.assertEqual(card.refc,'123456')
            self.assertEqual(card.comps,['123'])

    def test_legacy_connection_remains_translation_only(self):
        mesh,model=self.fixture();model.internal_element_owner_components[100]=['l_aileron']
        configure_moment_connections(mesh,model,_config('unused'))
        self.assertIsNone(model.modal_rbe3_connections[0].reference_components)

    def test_existing_carrythrough_cap_direction_is_preserved(self):
        mesh,model=self.fixture()
        model.beam_elements[0].component_name='internal_horizontal_tail_root_carrythrough_cap'
        model.internal_element_owner_components[100]=['fuselage']
        config=_config('unused');config.fuselage_longitudinal_box_enabled=True
        configure_moment_connections(mesh,model,config)
        self.assertEqual(model.beam_elements[0].orientation,(1,0,0))
        self.assertEqual(model.modal_rbe3_connections[0].reference_components,'123456')

    def test_reference_dependency_cycle_is_rejected(self):
        mesh,model=self.fixture()
        model.modal_rbe3_connections[0].independent_nids=[2,10,11,12]
        model.modal_rbe3_connections.append(Rbe3Connection(201,2,[1,10,11,13],'internal_control_surface_elev'))
        with self.assertRaisesRegex(ValueError,'dependency cycle'):
            configure_moment_connections(mesh,model,_config('unused'))

    def test_collinear_patch_is_rejected(self):
        mesh,model=self.fixture()
        for i,n in enumerate(mesh.nodes):n.xyz=(0,i,0)
        with self.assertRaisesRegex(ValueError,'rank-deficient'):
            configure_moment_connections(mesh,model,_config('unused'))

    def test_duplicate_reference_is_rejected(self):
        mesh,model=self.fixture()
        model.modal_rbe3_connections.append(Rbe3Connection(201,1,[10,11,12],'duplicate'))
        with self.assertRaisesRegex(ValueError,'Duplicate RBE3'):
            configure_moment_connections(mesh,model,_config('unused'))

    def test_direction_is_stable_under_roundoff_and_reversed_connectivity(self):
        a=stable_beam_orientation((0,0,0),(1e-13,1,-1e-13))
        b=stable_beam_orientation((0,1,0),(0,0,1e-13))
        np.testing.assert_allclose(a,(0,0,1),atol=1e-10)
        np.testing.assert_allclose(b,(0,0,1),atol=1e-10)


if __name__=='__main__':unittest.main()
