
from Nastran.output_layout import read_result_text
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Nastran.structure_native import (explicit_cap_reference, modal_results,
    _connection_rows_accepted, _coupon_values, native_mass_properties, native_mass_properties_f06, physical_mode_comparison, run_structural_checks, section_coupon, section_motion,
    strict_relative_pass, unit_section_forces)


class IndependentStructureTests(unittest.TestCase):
    def test_geometry_gate_precedes_every_solver_and_model_read(self):
        with (tempfile.TemporaryDirectory() as temporary,
              patch('Nastran.structure_native.run_nastran') as solver,
              patch('Nastran.structure_native._read_model') as read):
            result = run_structural_checks(None, dict(status='SECTION_GEOMETRY_INFEASIBLE'), Path(temporary), True)
            solver.assert_not_called()
            read.assert_not_called()
            self.assertEqual('NOT_RUN', result['status'])
            self.assertEqual('SECTION_GEOMETRY_INFEASIBLE', result['reason'])
            for key in ('static', 'static_comparison', 'balance', 'modal', 'modal_comparison'):
                self.assertEqual(1, len(read_result_text(Path(result['artifacts'][key]), encoding='utf-8-sig').splitlines()))
            self.assertEqual('NOT_RUN', json.loads(read_result_text(Path(result['artifacts']['status'])))['modal_status'])

    def test_individual_failed_geometry_row_also_blocks(self):
        with tempfile.TemporaryDirectory() as temporary, patch('Nastran.structure_native.run_nastran') as solver:
            result = run_structural_checks(None, dict(geometry_audit=[dict(status='SECTION_GEOMETRY_INFEASIBLE')]),
                                           Path(temporary), True)
            self.assertEqual('NOT_RUN', result['status'])
            solver.assert_not_called()

    def test_unknown_or_failed_preparation_cannot_enter_solver(self):
        for status in (None,'NOT_RUN','CONNECTION_AUDIT_FAILED'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temporary:
                with patch('Nastran.structure_native.run_nastran') as solver, patch('Nastran.structure_native._read_model') as read:
                    prepared=dict(measurements=[{'component':'wing'}])
                    if status is not None:
                        prepared['status']=status
                    result=run_structural_checks(None,prepared,Path(temporary),True)
                    self.assertEqual('NOT_RUN',result['status'])
                    self.assertEqual('PREPARATION_NOT_ACCEPTED',result['reason'])
                    solver.assert_not_called()
                    read.assert_not_called()

    def test_static_failure_prevents_modal_preparation_or_solving(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (patch('Nastran.structure_native._run_coupons',side_effect=ValueError('STATIC_COUPON_FAILED')),
                  patch('Nastran.structure_native._write_modal') as modal,
                  patch('Nastran.structure_native.run_nastran') as solver):
                result=run_structural_checks(None,dict(status='PASS',geometry_audit=[dict(status='PASS')],
                    measurements=[dict(component='wing')]),Path(temporary),True)
                self.assertEqual('FAIL',result['static_status'])
                self.assertEqual('NOT_RUN',result['modal_status'])
                modal.assert_not_called()
                solver.assert_not_called()

    @staticmethod
    def source_connection_audit(*, detached=False):
        return [dict(card='RBE3',status='REVIEW_REQUIRED' if detached else 'REVIEWED',modification='NONE',
            reason='REFERENCE_HAS_NO_DIRECT_ELEMENT; RBE_DEPENDENCY_PRESERVED' if detached else
                   'ORIGINAL_CONNECTION_PRESERVED; RIGID_PATCH_EXTENT_RECORDED'),
            dict(card='GLOBAL_CONNECTION_GRAPH',status='PASS',connected_material_groups=1)]

    def test_reviewed_source_connection_enters_static_checks_without_claiming_calibration(self):
        for detached in (False,True):
            with self.subTest(detached=detached), tempfile.TemporaryDirectory() as temporary:
                with (patch('Nastran.structure_native._run_coupons',side_effect=ValueError('COUPON_ENTRY_REACHED')) as coupons,
                      patch('Nastran.structure_native.run_nastran') as solver):
                    result=run_structural_checks(None,dict(status='PASS',geometry_audit=[dict(status='PASS')],
                        connection_audit=self.source_connection_audit(detached=detached),
                        measurements=[dict(component='wing')]),Path(temporary),True)
                    coupons.assert_called_once()
                    solver.assert_not_called()
                    self.assertEqual('COUPON_ENTRY_REACHED',result['reason'])
                    self.assertIn('NOT_PHYSICAL_BOND_CALIBRATION',result['connection_audit_scope'])

    def test_unknown_review_or_disconnected_graph_remains_a_blocker(self):
        audit=self.source_connection_audit(detached=True)
        self.assertFalse(_connection_rows_accepted(audit[:1]))
        audit[1]['status']='FAIL'
        self.assertFalse(_connection_rows_accepted(audit))
        audit=self.source_connection_audit()
        audit[0]['reason']='UNKNOWN_REASON'
        self.assertFalse(_connection_rows_accepted(audit))
        audit=self.source_connection_audit()
        audit[0]['status']='FAIL'
        self.assertFalse(_connection_rows_accepted(audit))

    def test_actual_auxiliary_reference_audit_is_accepted(self):
        from Nastran.structure_sections import _connection_audit
        model, _ = self.cap_model()
        model.add_grid(3, [0., .1, 0.])
        model.add_rbe3(10, 3, '123', [1.], ['123'], [[1, 2]])
        audit = _connection_audit(model)
        reference = next(row for row in audit if row['card'] == 'RBE3')
        self.assertEqual('REVIEWED', reference['status'])
        self.assertEqual('REFERENCE_HAS_NO_DIRECT_ELEMENT; RBE_DEPENDENCY_PRESERVED', reference['reason'])
        self.assertTrue(_connection_rows_accepted(audit))

    def test_strict_five_percent_and_unmeasurable_zero(self):
        self.assertTrue(strict_relative_pass(104.99, 100.)[1])
        self.assertFalse(strict_relative_pass(105., 100.)[1])
        self.assertFalse(strict_relative_pass(0., 0.)[1])
        self.assertFalse(strict_relative_pass(float('nan'), 1.)[1])

    def test_section_motion_and_unit_torque_recover_resultants(self):
        xyz = np.array([[0.,-1.,-1.],[0.,1.,-1.],[0.,1.,1.],[0.,-1.,1.]])
        translation, rotation = np.array([.1,.2,.3]), np.array([.01,-.02,.03])
        displacements = translation + np.cross(rotation, xyz)
        np.testing.assert_allclose(section_motion(xyz, displacements), np.r_[translation, rotation], atol=1e-12)
        forces = unit_section_forces(xyz, [0.,0.,0.], [1.,0.,0.])
        np.testing.assert_allclose(forces.sum(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(np.cross(xyz,forces).sum(axis=0), [1.,0.,0.], atol=1e-12)

    def test_degenerate_section_cannot_claim_torsional_measurement(self):
        with self.assertRaises(ValueError):
            section_motion([[0,0,0],[1,0,0],[2,0,0]], np.zeros((3,3)))

    @staticmethod
    def cap_model():
        from pyNastran.bdf.bdf import BDF
        model = BDF(debug=False)
        model.add_grid(1, [0.,0.,0.])
        model.add_grid(2, [1.,0.,0.])
        model.add_mat1(1, 70e9, None, .33, rho=2700.)
        model.add_pbeam(1,1,[0.],['YES'],[.008],[.04*.2**3/12],[.2*.04**3/12],[0.],[3.7e-6],nsm=[0.])
        model.add_cbeam(1, 1, [1,2], [0.,1.,0.], None, wa=[0.,0.,.05], wb=[0.,0.,.05])
        section = dict(eid=1,b_m=.2,t_m=.04,width_axis_basic=[0.,1.,0.],
            thickness_axis_basic=[0.,0.,1.],offset_a_m=[0.,0.,.05],offset_b_m=[0.,0.,.05])
        return model, section

    def test_explicit_cap_keeps_volume_mass_and_centroid_offset(self):
        from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
        model, section = self.cap_model()
        reference, faces, _ = explicit_cap_reference(model, [section])
        self.assertNotIn(1, reference.elements)
        self.assertTrue(all(e.type == 'CHEXA' for e in reference.elements.values()))
        self.assertEqual({1,2}, set(faces))
        reference.cross_reference()
        mass, cg, _ = mass_properties(reference)
        self.assertAlmostEqual(21.6, mass, places=9)
        np.testing.assert_allclose(cg, [.5,0.,.05], atol=1e-12)
        self.assertEqual(2, len(reference.rigid_elements))
        self.assertEqual({'RBE3'}, {r.type for r in reference.rigid_elements.values()})

    def test_left_handed_reference_axes_are_rejected(self):
        model, section = self.cap_model()
        section['thickness_axis_basic'] = [0.,0.,-1.]
        with self.assertRaises(ValueError):
            explicit_cap_reference(model, [section])

    def test_nonunit_but_mutually_orthogonal_axes_are_rejected(self):
        model,section=self.cap_model()
        section['width_axis_basic']=[0.,2.,0.]
        section['thickness_axis_basic']=[0.,0.,.5]
        with self.assertRaises(ValueError):
            explicit_cap_reference(model,[section])

    def test_existing_rbe3_default_dependent_cap_node_is_not_reused(self):
        model,section=self.cap_model()
        for nid,xyz in ((3,[0.,-.1,0.]),(4,[0.,.1,0.]),(5,[0.,0.,.1])):
            model.add_grid(nid,xyz)
        model.add_rbe3(10,1,'123',[1.],['123'],[[3,4,5]])
        with self.assertRaisesRegex(ValueError,'REFERENCE_CONNECTION_NOT_SUPPORTED'):
            explicit_cap_reference(model,[section])
        self.assertEqual('CBEAM',model.elements[1].type)
        self.assertEqual(1,model.rigid_elements[10].refgrid)

    def test_existing_rbe3_um_dependent_cap_node_is_not_reused(self):
        model,section=self.cap_model()
        for nid,xyz in ((3,[0.,-.1,0.]),(4,[0.,.1,0.]),(5,[0.,0.,.1])):
            model.add_grid(nid,xyz)
        model.add_rbe3(10,3,'123456',[1.],['123'],[[1,2,4,5]],Gmi=[1],Cmi=['1'])
        with self.assertRaisesRegex(ValueError,'REFERENCE_CONNECTION_NOT_SUPPORTED'):
            explicit_cap_reference(model,[section])

    def test_coupon_separates_torsion_from_polar_inertia_and_maps_bending_axes(self):
        model, section = self.cap_model()
        coupon,_,theory = section_coupon(section,model.materials[1])
        self.assertEqual('PBEAM',coupon.properties[1].type)
        self.assertAlmostEqual(.04*.2**3/12,theory['i1_m4'])
        self.assertAlmostEqual(.2*.04**3/12,theory['i2_m4'])
        self.assertLess(theory['jt_m4'],theory['i1_m4']+theory['i2_m4'])
        self.assertAlmostEqual(4.,theory['length_m'])
        self.assertAlmostEqual(2.,theory['measurement_length_m'])

    def test_coupon_reads_my_as_ei2_and_mz_as_ei1(self):
        theory=dict(start_grid=1,end_grid=2,measurement_length_m=3.)
        displacements={}
        for sid,stiffness in enumerate((10.,20.,30.),1):
            data=np.zeros((1,2,6))
            data[0,1,sid+2]=3./stiffness
            displacements[sid]=SimpleNamespace(isubcase=sid,data=data,node_gridtype=np.array([[1,1],[2,1]]))
        with patch('Nastran.structure_native._op2',return_value=SimpleNamespace(displacements=displacements)):
            values=_coupon_values(Path('unused'),theory)
        self.assertAlmostEqual(10.,values['gj_nm2'])
        self.assertAlmostEqual(20.,values['ei2_nm2'])
        self.assertAlmostEqual(30.,values['ei1_nm2'])

    def test_native_mass_properties_include_centroid_offset(self):
        mass=21.6
        cg=np.array([.5,0.,.05])
        cross=np.array([[0.,-cg[2],cg[1]],[cg[2],0.,-cg[0]],[-cg[1],cg[0],0.]])
        inertia=np.diag([.07488,1.80288,1.872])
        matrix=np.block([[mass*np.eye(3),-mass*cross],[mass*cross,
            inertia+mass*(cg.dot(cg)*np.eye(3)-np.outer(cg,cg))]])
        output=SimpleNamespace(grid_point_weight={0:SimpleNamespace(reference_point=0,MO=matrix)})
        result=native_mass_properties(output)
        self.assertAlmostEqual(mass,result['mass_kg'])
        np.testing.assert_allclose(cg,result['cg_m'])
        np.testing.assert_allclose(inertia,result['inertia_cg_kg_m2'],atol=1e-12)

    def test_native_f06_weight_matrix_when_op2_has_no_ogpwg(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'native.f06'
            matrix = np.diag([10.,10.,10.,1.,2.,3.])
            path.write_text('G R I D   P O I N T   W E I G H T   G E N E R A T O R\n'
                'REFERENCE POINT = 0\n M O\n'+''.join('* '+' '.join(f'{v:.8E}' for v in row)+' *\n' for row in matrix))
            result = native_mass_properties_f06(path)
            self.assertEqual(10.,result['mass_kg'])
            self.assertEqual('NATIVE_F06_MO_PRINTED_MATRIX',result['source'])
            np.testing.assert_allclose(np.diag([1.,2.,3.]),result['inertia_cg_kg_m2'])

    @staticmethod
    def mode_table(frequencies, vectors, modes=None):
        data = np.asarray(vectors).reshape(len(frequencies),4,3)
        # The rotations need not be compared: physically shared translations are used.
        table = np.zeros((len(frequencies),4,6))
        table[:,:,:3] = data
        return SimpleNamespace(mode_cycles=np.asarray(frequencies), data=table,
            modes=np.asarray(modes or list(range(1,len(frequencies)+1))),
            node_gridtype=np.array([[n,1] for n in range(1,5)]))

    def test_modal_number_reorder_and_sign_do_not_change_identity(self):
        a,b = np.eye(12)[:2]
        base = self.mode_table([1.,2.], [a,b])
        current = self.mode_table([2.,1.], [-b,a], [7,8])
        result = physical_mode_comparison(base,current)
        self.assertEqual([8,7], [r['current_mode'] for r in result])
        self.assertTrue(all(r['status']=='PASS' for r in result))

    def test_near_multiple_modes_compare_subspace(self):
        a,b = np.eye(12)[:2]
        base = self.mode_table([1.,1.0002], [a,b])
        current = self.mode_table([1.0001,1.0003], [(a+b)/np.sqrt(2),(a-b)/np.sqrt(2)])
        result = physical_mode_comparison(base,current)
        self.assertEqual({'NEAR_MULTIPLE_SUBSPACE'}, {r['identity_status'] for r in result})
        self.assertTrue(all(r['status']=='PASS' for r in result))

    def test_extra_zero_mode_blocks_modal_pass(self):
        modes = {i:dict(mode=i,frequency_hz=0. if i<=7 else float(i),eigenvalue=0. if i<=7 else float(i*i))
                 for i in range(1,51)}
        with patch('Nastran.structure_native.read_modal_eigenvalues_f06', return_value=modes), self.assertRaises(ValueError):
            modal_results(Path('unused'), 'REBUILT')


if __name__ == '__main__':
    unittest.main()
