
from Nastran.output_layout import read_result_text
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import ProjectConfig
from Nastran.ase_elevator import (
    elevator_downwash, write_matrix_deck, run_elevator_coupling, validate_coupling,
    validate_native_downwash, elevator_definition,
)


class ElevatorCouplingTests(unittest.TestCase):
    def definition(self):
        boxes = {}
        for bid, x, y in [(10,2.,-.5),(11,2.,.5),(20,0.,1.)]:
            boxes[bid] = dict(control_point=np.array([x,y,0.]), normal=np.array([0.,0.,-1.]))
        return dict(boxes=boxes,ids=[10,11],hinge_origin=np.array([1.,0.,0.]),
                    hinge_axis=np.array([0.,1.,0.]),pairs={10:11,11:10})

    def test_complete_elevator_definition_and_missing_aelist_reference(self):
        from types import SimpleNamespace
        boxes = {}
        for i in range(1824):
            cp = np.array([float(i//2), -.5 if i%2==0 else .5, 0.])
            boxes[i] = dict(corners=np.tile(cp,(4,1)),area=1.,caero=1,control_point=cp)
        control = SimpleNamespace(label='ELEV',aesurf_id=1,aelist_id1=2,aelist_id2=None,cid1=3)
        spline = SimpleNamespace(box1=0,box2=1823,setg=5,eid=4,raw_fields=lambda:['SPLINE1'])
        coord = SimpleNamespace(j=np.array([0.,1.,0.]),origin=np.zeros(3),setup=lambda:None)
        model = SimpleNamespace(aesurf={1:control},aelists={2:SimpleNamespace(elements=list(range(64)))},
            splines={4:spline},sets={5:SimpleNamespace(ids=[1,2,3,4])},coords={3:coord})
        with patch('Nastran.ase_elevator.box_geometry',return_value=boxes):
            definition = elevator_definition(model,model)
            self.assertEqual(len(definition['ids']),64)
            self.assertEqual(len(definition['pairs']),64)
            self.assertEqual(definition['pairs'][0],1)
            model.aelists[2].elements[-1] = 9999
            with self.assertRaisesRegex(ValueError,'missing aerodynamic box'):
                elevator_definition(model,model)

    def test_conflicting_extra_point_id_fails(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError,'EPOINT ID conflicts'):
                write_matrix_deck(Path(name),SimpleNamespace(nodes={29000001:None},spoints={},epoints={}),
                    elevator_downwash(self.definition(),4.),[.1],1)

    def test_downwash_units_and_support(self):
        result = elevator_downwash(self.definition(),4.)
        np.testing.assert_array_equal(result['d1'].ravel(),[1.,1.,0.])
        np.testing.assert_array_equal(result['d2'].ravel(),[.5,.5,0.])
        self.assertEqual(result['ids'],[10,11,20])

    def test_hinge_direction_reverses_control(self):
        a = self.definition()
        positive = elevator_downwash(a,4.)
        a['hinge_axis'] *= -1
        negative = elevator_downwash(a,4.)
        np.testing.assert_array_equal(positive['d1'],-negative['d1'])
        np.testing.assert_array_equal(positive['d2'],-negative['d2'])

    def test_native_matrix_deck_stops_before_closed_loop(self):
        from types import SimpleNamespace
        from pyNastran.bdf.bdf import read_bdf
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_matrix_deck(root,SimpleNamespace(nodes={},spoints={},epoints={}),
                elevator_downwash(self.definition(),4.),[.001,.1],1)
            text = read_result_text(root/'main_coupling.bdf')
            self.assertIn('COMPILE FLUTTER',text)
            self.assertIn("ALTER 'sys108 = getsys'",text)
            self.assertIn('EXIT $',text)
            bulk = read_bdf(root/'elevator_downwash.bdf',punch=True,xref=False,debug=False)
            self.assertEqual(len(bulk.epoints),1)
            np.testing.assert_array_equal(bulk.dmi['D1JE'].get_matrix()[0].ravel(),[1.,1.,0.])
            self.assertNotIn('CONM2', read_result_text(root/'elevator_downwash.bdf'))

    def test_dmi_preserves_nonzero_row_addresses(self):
        from types import SimpleNamespace
        from pyNastran.bdf.bdf import read_bdf
        definition = self.definition()
        definition['boxes'][1] = definition['boxes'][20]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            wash = elevator_downwash(definition,4.)
            write_matrix_deck(root,SimpleNamespace(nodes={},spoints={},epoints={}),wash,[.1],1)
            bulk = read_bdf(root/'elevator_downwash.bdf',punch=True,xref=False,debug=False)
            np.testing.assert_array_equal(bulk.dmi['D1JE'].get_matrix()[0],wash['d1'])

    def test_special_config_is_independent_of_mesh(self):
        config = ProjectConfig.from_dict(dict(analysis_solution='ase_elevator_coupling',
            output_dir='output/MA37_ase',q_inf=8971.365,nastran_run_mode='in_place',
            ase_elevator=dict(sol144_deck='a.bdf',sol145_deck='b.bdf')))
        config.validate()
        self.assertFalse(config.sol145_enabled)
        self.assertFalse(config.sol144_enabled)
        with self.assertRaises(ValueError):
            config.q_inf = 1.
            config.validate()

    def test_negative_dmi_rounding_and_native_readback(self):
        from types import SimpleNamespace
        from pyNastran.bdf.bdf import read_bdf
        wash = elevator_downwash(self.definition(),8.338239)
        wash['d2'] *= .0764549924757126
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_matrix_deck(root,SimpleNamespace(nodes={},spoints={},epoints={}),wash,[.1],-1)
            path = root/'elevator_downwash.bdf'
            cards = read_bdf(path,punch=True,xref=False,debug=False)
            native = {k:cards.dmi[k].get_matrix()[0] for k in ('D1JE','D2JE')}
            validate_native_downwash(native,wash,-1,path)
            native['D2JE'] = np.roll(native['D2JE'],1,axis=0)
            with self.assertRaisesRegex(ValueError,'row addresses/values'):
                validate_native_downwash(native,wash,-1,path)

    def test_stage1_failure_blocks_stage2(self):
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            (base/'a.bdf').write_text('SOL 144\nCEND\nBEGIN BULK\nENDDATA\n')
            (base/'b.bdf').write_text('SOL 145\nCEND\nBEGIN BULK\nENDDATA\n')
            config = ProjectConfig.from_dict(dict(analysis_solution='ase_elevator_coupling',
                output_dir='result',q_inf=8971.365,nastran_run_mode='in_place',
                ase_elevator=dict(sol144_deck='a.bdf',sol145_deck='b.bdf')),config_path=base/'config.json')
            with patch('Nastran.ase_elevator.read_deck'), \
                 patch('Nastran.ase_elevator.elevator_definition',return_value={'rows':[]}), \
                 patch('Nastran.ase_elevator.write_elevator_vtk'), \
                 patch('Nastran.ase_elevator.single_point_deck'), \
                 patch('Nastran.ase_elevator.run_nastran',side_effect=RuntimeError('Solver failure')), \
                 patch('Nastran.ase_elevator.run_dynamic_stage') as dynamic:
                with self.assertRaisesRegex(RuntimeError,'Solver failure'):
                    run_elevator_coupling(config,run_requested=True)
                dynamic.assert_not_called()
                self.assertIn('FAIL',read_result_text(base/'result'/'stage_acceptance.csv'))

    def test_zero_elastic_control_column_fails(self):
        from types import SimpleNamespace
        eye = np.eye(50)
        phi = np.eye(51)
        downwash = {'d1':np.ones((1824,1)), 'd2':np.ones((1824,1))}
        def fake_read(path, **kwargs):
            name = str(path)
            if name.endswith('basis.op4'):
                data = {'PHDH':eye,'MHH':eye} if 'baseline' in name else {
                    'PHDH':phi,'MHH':np.pad(eye,((0,1),(0,1))), 'EPHI':np.eye(1,51,50),
                    'D1JE':downwash['d1']*(-1 if 'negative' in name else 1),
                    'D2JE':downwash['d2']*(-1 if 'negative' in name else 1)}
            else:
                data = {'QHH':eye if 'baseline' in name else np.pad(eye,((0,1),(0,1)))}
                data['QKH'] = np.zeros((3648,50 if 'baseline' in name else 51))
            return {k:SimpleNamespace(data=v) for k,v in data.items()}
        with tempfile.TemporaryDirectory() as name:
            config = SimpleNamespace(output_dir_path=Path(name),q_inf=8971.365)
            for case,sign in [('positive',1),('negative',-1)]:
                directory = config.output_dir_path/'stage2'/case
                directory.mkdir(parents=True)
                write_matrix_deck(directory,SimpleNamespace(nodes={},spoints={},epoints={}),downwash,[.001],sign)
            with patch('pyNastran.op4.op4.read_op4',side_effect=fake_read):
                with self.assertRaisesRegex(ValueError,'Elastic elevator coupling is zero'):
                    validate_coupling(config,{},[.001],downwash,[],lambda *args:None)


if __name__ == '__main__':
    unittest.main()
