import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.trim_mean_reference import (area_reference,reference_equations,write_mean_constraints,
                                         read_equations,displacement_reference)
from Nastran.trim_support import trim_reference_equations


class MeanReferenceTests(unittest.TestCase):
    def plate(self):
        model=BDF(debug=False)
        for j,y in enumerate((-2.,-1.,0.,1.,2.)):
            for i,x in enumerate((0.,1.,2.)):model.add_grid(3*j+i+1,[x,y,0.])
        model.add_mat1(1,70e9,None,.33,rho=2700.);model.add_pshell(2,1,.01)
        for j in range(4):
            for i in range(2):
                n=3*j+i+1
                faces=((n,n+1,n+3),(n+1,n+4,n+3)) if j>=2 else ((n,n+1,n+4),(n,n+4,n+3))
                for tri in faces:model.add_ctria3(len(model.elements)+1,2,tri)
        return model

    def test_point_reference_introduces_roll_in_symmetric_bending(self):
        model=self.plate();cg=np.array([1.,0.,0.])
        xyz=np.array([model.nodes[n].xyz for n in sorted(model.nodes)])
        biased=np.zeros_like(xyz);biased[:,2]=.001*xyz[:,1]**2+.002*xyz[:,1]
        mesh=SimpleNamespace(nodes=[SimpleNamespace(structural_nid=n,xyz=node.xyz) for n,node in model.nodes.items()])
        relations=trim_reference_equations(mesh,(7,9,3),cg)
        uz=biased[:,2]
        self.assertAlmostEqual(uz[2],relations[3]@uz[[6,8]],places=12)
        ids,operator,_,scale,_=area_reference(model,cg)
        self.assertAlmostEqual((operator@biased.ravel())[3]/scale,.002,places=12)
        symmetric=biased.copy();symmetric[:,2]-=.002*xyz[:,1]
        self.assertAlmostEqual((operator@symmetric.ravel())[3],0.,places=12)
        self.assertAlmostEqual(symmetric[0,2],symmetric[12,2],places=12)

    def test_four_written_mpcs_keep_heave_pitch_and_have_unique_dependents(self):
        model=self.plate();cg=[1.,0.,0.]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'constraints.bdf'
            info=write_mean_constraints(model,cg,SimpleNamespace(spc_id=1),p,[(7,3),(9,3)])
            ids,op,design,_,dependent,_=reference_equations(model,cg,[(7,3),(9,3)])
            written=read_equations(p,ids)
            self.assertEqual(info['constraint_rank'],4)
            self.assertLess(info['released_motion_error'],1e-10)
            np.testing.assert_allclose(written@design[:,[2,4]],0.,atol=1e-10)
            np.testing.assert_allclose(written[:,dependent],np.eye(4),atol=1e-10)
            self.assertEqual(len(set(map(tuple,info['dependent_dofs']))),4)
            self.assertTrue(set(map(tuple,info['dependent_dofs'])).isdisjoint({(7,3),(9,3)}))
            deck=BDF(debug=False);deck.read_bdf(str(p),punch=True,xref=False)
            self.assertFalse(deck.spcs);self.assertFalse(deck.rigid_elements)
            self.assertEqual(deck.params['SUPDOF'].values,[35])

    def test_node_order_does_not_change_averaging_or_constraint_space(self):
        model=self.plate();a=reference_equations(model,[1.,0.,0.],[(7,3),(9,3)])
        model.nodes=dict(reversed(list(model.nodes.items())))
        b=reference_equations(model,[1.,0.,0.],[(7,3),(9,3)])
        self.assertEqual(a[0],b[0]);np.testing.assert_allclose(a[1],b[1]);np.testing.assert_allclose(a[3],b[3])
        from scipy.linalg import qr
        constraint=a[1][[0,1,3,5]]
        _,_,pivots=qr(constraint[:,::-1],mode='economic',pivoting=True)
        alternative=[constraint.shape[1]-1-i for i in pivots[:4]]
        equations=np.linalg.solve(constraint[:,alternative],constraint)
        np.testing.assert_allclose(np.linalg.pinv(equations)@equations,np.linalg.pinv(a[3])@a[3],atol=1e-10)

    def test_existing_rbe3_dependents_are_not_selected(self):
        model=self.plate();model.add_rbe3(100,1,'123',[1.],['123'],[[2,4,5]])
        ids,_,_,_,_,info=reference_equations(model,[1.,0.,0.],[(7,3),(9,3)])
        self.assertNotIn(1,ids)
        self.assertTrue(all(n!=1 for n,c in info['dependent_dofs']))

    def test_existing_spc_and_spc1_dofs_are_excluded(self):
        model=self.plate();model.add_spc1(1,'2',[1]);model.add_spc(2,[2],['1'],[0.])
        ids,_,_,_,_,info=reference_equations(model,[1.,0.,0.],[(7,3),(9,3)])
        self.assertTrue({1,2}.isdisjoint(ids))
        self.assertTrue(all(n not in (1,2) for n,c in info['dependent_dofs']))

    def test_rotation_normalization_is_returned_in_radians(self):
        model=self.plate();ids,_,design,scale,_=area_reference(model,[1.,0.,0.])
        q=np.array([.1,.2,.3,.004*scale,.005*scale,.006*scale])
        values=(design@q).reshape(-1,3)
        data=np.zeros((1,len(ids),6),dtype=np.float32);data[0,:,:3]=values
        table=SimpleNamespace(node_gridtype=np.array([[n,1] for n in ids]),data=data)
        result=displacement_reference(model,[1.,0.,0.],table)
        np.testing.assert_allclose(result['mean_rotation_rad'],[.004,.005,.006],atol=1e-8)

    def test_native_roundoff_passes_but_unconstrained_roll_fails(self):
        model=self.plate();cg=[1.,0.,0.]
        ids,_,design,_,_=area_reference(model,cg)
        values=(design@np.array([0.,0.,.001,0.,.002,0.])).reshape(-1,3)
        data=np.zeros((1,len(ids),6),dtype=np.float32);data[0,:,:3]=values
        table=SimpleNamespace(node_gridtype=np.array([[n,1] for n in ids]),data=data)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'constraints.bdf'
            write_mean_constraints(model,cg,SimpleNamespace(spc_id=1),p,[(7,3),(9,3)])
            self.assertEqual(displacement_reference(model,cg,table,constraints=p)['status'],'PASS')
            data[0,0,2]+=.001
            with self.assertRaisesRegex(ValueError,'violates'):
                displacement_reference(model,cg,table,constraints=p)

    def test_mean_pilot_is_strictly_mirrored_and_selects_mpcs_only(self):
        from config import ProjectConfig
        from Nastran.cbaero_hybrid_native import prepare_pilot
        config=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g_reference_fix.json')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,_,surface,_,_=prepare_pilot(config,root)
            deck=BDF(debug=False);deck.read_bdf(str(root/'structure.bdf'),punch=True,xref=False)
            self.assertFalse(deck.spcs);self.assertFalse(deck.suport);self.assertFalse(deck.params)
            points={n:tuple(deck.nodes[n].xyz) for n in deck.nodes}
            faces={tuple(sorted(points[n] for n in e.node_ids)) for e in deck.elements.values()}
            reflected={tuple(sorted((x,-y,z) for x,y,z in face)) for face in faces}
            self.assertEqual(faces,reflected)
            main=(root/'rigid_aero/main_sol144.bdf').read_text()
            self.assertIn('MPC = 1',main);self.assertNotIn('SPC = 1',main)
            self.assertEqual(len(surface.node_ids),25)

    def test_incompatible_modal_source_cannot_launch_sol103(self):
        from config import ProjectConfig
        from Nastran.cbaero_hybrid_run import common_structure_modal
        config=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g_reference_fix.json')
        config.sol144_cbaero_hybrid.pop('reference_result_dir')
        with tempfile.TemporaryDirectory() as tmp,patch('Nastran.structure_native._native_job') as solve:
            root=Path(tmp);(root/'structure.bdf').write_text('$ no native modal results\n')
            with self.assertRaisesRegex(ValueError,'no modal solve'):
                common_structure_modal(config,None,root,True)
            solve.assert_not_called()

    def test_baseline_fem_lod_are_read_without_export_or_fallback(self):
        from Nastran.cbaero_hybrid import prepare_sources
        with tempfile.TemporaryDirectory() as tmp,patch('Nastran.cbaero_hybrid.export_fem') as export:
            root=Path(tmp);baseline=root/'baseline';(baseline/'results_analysis').mkdir(parents=True)
            source=root/'MA_elev_0';source.mkdir()
            record=dict(elevator_deg=0.,source_directory=str(source),condition={'q_pa':13406.99941})
            for key in ('fem','lod','state_file'):
                p=baseline/('export.'+key);p.write_text('existing native export');record[key]=str(p)
            saved=baseline/'results_analysis/analysis_summary.json'
            saved.write_text(json.dumps({'exports':[record]}))
            options=dict(control_effect_source='caero',reference_baseline_dir=str(baseline),
                sources=[dict(directory=str(source),elevator_deg=0.)])
            with patch('Nastran.cbaero_hybrid.read_fem',side_effect=RuntimeError('read-only marker')) as read:
                with self.assertRaisesRegex(RuntimeError,'read-only marker'):
                    prepare_sources(options,root/'repair',True)
                self.assertEqual(read.call_args.args,(Path(record['fem']),Path(record['lod'])))
            Path(record['fem']).unlink()
            with self.assertRaisesRegex(ValueError,'Missing baseline pressure export'):
                prepare_sources(options,root/'repair',True)
            export.assert_not_called()

    def test_displacement_comparison_retains_asymmetric_native_data(self):
        from Nastran.reference_displacement import mirrored_pairs,displacement_metrics
        model=self.plate();ids,_,design,_,_=area_reference(model,[1.,0.,0.])
        values=(design@np.array([0.,0.,.001,0.,.002,0.])).reshape(-1,3)
        values[0,2]+=.0001
        data=np.zeros((1,len(ids),6),dtype=np.float32);data[0,:,:3]=values
        table=SimpleNamespace(node_gridtype=np.array([[n,1] for n in ids]),data=data)
        original=data.copy()
        for e in model.elements.values():e.pid=6
        pairs=mirrored_pairs(model)
        for e in model.elements.values():e.pid=2
        metrics,rows=displacement_metrics(model,[1.,0.,0.],table,pairs)
        self.assertGreater(metrics['native_z_difference_rms_mm'],0.)
        self.assertGreater(metrics['body_relative_z_difference_rms_mm'],0.)
        self.assertTrue(any(r['native_difference_mm']!=0. for r in rows))
        np.testing.assert_array_equal(data,original)

    def test_failed_original_case_cannot_be_adopted_or_reused(self):
        from Nastran.reference_displacement import publish_comparison
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'repair';baseline=Path(tmp)/'original'
            root.mkdir();(baseline/'results_analysis').mkdir(parents=True)
            for directory in (root,baseline):(directory/'structure.bdf').write_text('$ unchanged physical model\n')
            prior=dict(final_case='mesh_7296',final_directory=str(baseline/'mesh_7296'),
                cases={'mesh_7296':{'status':'FAIL','box_count':7296}})
            (baseline/'results_analysis/analysis_summary.json').write_text(json.dumps(prior))
            config=SimpleNamespace(sol144_cbaero_hybrid=dict(trim_reference_method='fuselage_area_mean',reference_baseline_dir=str(baseline)))
            summary={'adoption_status':'NOT_ADOPTED'}
            with patch('Nastran.cbaero_hybrid_postprocess.require_native'),patch('Nastran.structure_native._op2') as op2:
                with self.assertRaisesRegex(ValueError,'original reference case failed'):
                    publish_comparison(config,root,None,{},None,summary)
                op2.assert_not_called()
            self.assertEqual(summary['adoption_status'],'NOT_ADOPTED')
            self.assertFalse((root/'results_analysis').exists())


if __name__=='__main__':unittest.main()
