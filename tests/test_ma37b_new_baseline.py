import math
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'DOE_Calcu_process'))
import ma37b_base_workflow as flow
import prepare_ma37b_new_baseline as new
from extract_cbaero_coefficients import calculate_alpha_trim, GRAVITY_M_S2
import build_max37b_aero_coefficients as model


class NewBaselineTests(unittest.TestCase):
    def test_lift_balance_scales_with_mass_and_load_factor(self):
        cases = [dict(case_id=str(i),alpha_deg=float(i*10),beta_deg=0.,q_bar=.1,sref=10.) for i in range(3)]
        values = {i:(i*.5,) for i in range(3)}
        mass = 100000/GRAVITY_M_S2
        alpha,_ = calculate_alpha_trim(cases,values,mass,.75)
        self.assertAlmostEqual(alpha,15.)
        alpha,_ = calculate_alpha_trim(cases,values,mass/2,1.)
        self.assertAlmostEqual(alpha,10.)
        alpha,note = calculate_alpha_trim(cases,values,mass,1.1)
        self.assertIsNone(alpha)
        self.assertIn('不外推',note)
        with self.assertRaises(ValueError):
            calculate_alpha_trim(cases,values,mass,0.)

    def test_each_shape_uses_its_own_mass_cg_and_flight_load(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'new'
            config=dict(root=str(root),mode='base',columns=flow.BODY_COLUMNS,structure_config='common.json',flight_points='flights.xlsx',conditions='conditions.xlsx')
            shapes=[]
            for i,mass in ((0,1000.),(1,1500.)):
                folder=root/(root.name+'_'+str(i));r=folder/'structure/results_analysis';r.mkdir(parents=True)
                (r/'mass_properties.json').write_text(json.dumps(dict(status='PASS',shape_id=i,mass_kg=mass,cg_m=[10.+i,0.,.3])))
                shapes.append(dict(id=i,name=folder.name,folder=folder,msh=folder/'mesh.msh',parameters=(i,0.,0.),delta_e=0.,delta_a=0.))
            points=[dict(height=44.,mach=8.,q_kpa=10.,rho=.1,sound=300.,alphas=[0.,5.],betas=[0.,2.,5.],load_factor=.89)]
            with patch.object(flow,'read_flight_points',return_value=points), patch.object(flow,'geometry_reference',return_value=(80.,8.,15.)):
                rows,cases=flow.flight_cases(config,shapes)
            self.assertEqual(len(flow.condition_headers(config)),19)
            self.assertEqual(rows[0][-2:],[1000.,.89])
            self.assertEqual(rows[-1][-2:],[1500.,.89])
            self.assertEqual(cases[shapes[1]['name']][0]['cg_m'],[11.,0.,.3])
            with patch.object(flow,'read_flight_points',return_value=points), patch.object(flow,'read_table',return_value=(flow.condition_headers(config),[dict(zip(flow.condition_headers(config),r)) for r in rows])):
                for s in shapes:s['key']=flow.parameter_key(s['parameters'])
                _,checked=flow.checked_conditions(config,shapes)
            self.assertEqual(checked[shapes[1]['name']][0]['mass_kg'],1500.)

    def test_ma06_reference_extraction_requires_low_ar_native_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);shape=dict(id=0,name='shape0',folder=root/'shape0')
            project=shape['folder']/'CBAERO/H5km_Ma0p6/shape0_H5km_Ma0p6.cbaero'
            project.parent.mkdir(parents=True)
            setup=project.with_suffix('.stp');log=project.with_suffix('.solver.log')
            record=dict(state='OUTPUT_CHECKS_PASSED',solver_log=str(log.relative_to(root)))
            config=dict(root=str(root),mode='base',structure_method='sculptor_cubic_body_map')
            cases={'shape0':[dict(case_id=str(i),height_km=5.,mach=.6,alpha_deg=10.*i,beta_deg=0.,mass_kg=1000.,load_factor=1.,q_bar=.1,sref=10.) for i in range(2)]}
            values={i:(float(i),)*9 for i in range(2)}
            with patch.object(flow,'load_completion_records',return_value={project.relative_to(root).as_posix():record}),patch.object(flow,'extract_project',return_value=values) as extract:
                setup.write_text('LowSpeedMethod: 1');log.write_text('FastPanel Solve for base vehicle')
                with self.assertRaisesRegex(ValueError,'必须先用Low AR'):flow.collect_results(config,[shape],cases)
                extract.assert_not_called()
                setup.write_text('LowSpeedMethod: 2')
                with self.assertRaisesRegex(ValueError,'缺少Low AR原生日志'):flow.collect_results(config,[shape],cases)
                log.write_text('Low AR Solve for base vehicle')
                result,trims=flow.collect_results(config,[shape],cases)
                self.assertEqual(len(result),2)
                self.assertGreater(trims[0,5.,.6],0.)

    def test_model_inputs_accept_per_shape_mass_without_a_uniform_value(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);zero=root/'zero';delta=root/'delta';doe=root/'doe.xlsx';zc=root/'zero.xlsx';dc=root/'delta.xlsx'
            common=dict(columns=list(flow.BODY_COLUMNS),doe=str(doe),mass_kg=None,cg_basic_m=None,structure_config='common.json')
            configs=[dict(common,mode='base',conditions=str(zc)),dict(common,mode='delta',conditions=str(dc),source_root=str(zero))]
            shapes=[dict(id=0,name='shape0')]
            point=dict(mass_kg=1234.,cg_m=[10.,0.,.3],height_km=44.,mach=8.,load_factor=.89,alpha_deg=5.)
            with patch.object(flow,'load_config',side_effect=configs),patch.object(flow,'verified_shapes',return_value=shapes),patch.object(flow,'trimmed_points',return_value={0:[point]}):
                _,settings,points=model.read_base_inputs(zero,delta,doe,zc,dc)
            self.assertTrue(settings['per_shape_mass'])
            self.assertIsNone(settings['mass_kg'])
            self.assertEqual(points['shape0'][0]['mass_kg'],1234.)
            self.assertEqual(points['shape0'][0]['load_factor'],.89)

    def test_new_schedule_keeps_mach_height_and_load_paired(self):
        self.assertEqual(new.FLIGHTS,((.6,5.,1.),(1.4,13.,1.),(4.,29.,1.),(8.,44.,.89),(12.,52.,.75)))

    def test_model_and_raw_lookups_use_current_shape_cg(self):
        shapes=[];points={};zeros=[];deltas=[]
        columns=flow.BODY_COLUMNS;headers=(*flow.headers_for(columns),'Mass (kg)','n_z')
        for sid,mass,cg in ((0,1000.,[10.,0.,.3]),(1,2000.,[12.,0.,.4])):
            shape=dict(id=sid,name='s'+str(sid),parameters=(sid,0.,0.));shapes.append(shape)
            point=dict(height_km=44.,mach=8.,mass_kg=mass,cg_m=cg,alpha_deg=5.,load_factor=.89)
            points[shape['name']]=[point]
            for alpha in (0.,10.):
                for beta in (0.,2.,5.):
                    cl=mass*GRAVITY_M_S2*.89/(10000*80)+(alpha-5)*.01
                    force=model.wind_to_frd([cl,.05,0.],math.radians(alpha),math.radians(beta))
                    row=dict(zip(headers,[len(zeros),*shape['parameters'],80.,8.,15.,str(tuple(cg)),44.,.1,300.,8.,10.,alpha,beta,0.,0.,mass,.89]))
                    row.update(alpha_trim=5.,CL=cl,CD=.05,CS=0.,CFx=-force[0],CFy=force[1],CFz=-force[2],CMx=0.,CMy=0.,CMz=0.,外形序号=sid,来源项目='p',提取状态='已提取',提示='')
                    zeros.append(row)
            for tag,de,da in flow.VARIANTS:
                row=dict(zeros[-1]);row.update({'Alpha (deg)':5.,'Beta (deg)':0.,'Delta_e (deg)':de,'Delta_a (deg)':da,'CL':mass*GRAVITY_M_S2*.89/(10000*80)})
                deltas.append(row)
        # Lookup records need the extractor's exact metadata labels.
        from extract_cbaero_coefficients import EXTRA_HEADERS
        for row in zeros+deltas:
            for h in EXTRA_HEADERS:row.setdefault(h,0.)
        sheets,summary=model.make_sheets(zeros,deltas,shapes,points,'zero','delta',columns,headers,model.BASE_IDENTIFIER)
        refs=next(s for s in sheets if s['name']=='参考点系数')
        indexes={h:i for i,h in enumerate(refs['headers'])}
        self.assertEqual([r[indexes['mass (kg)']] for r in refs['rows']],[1000.,2000.])
        self.assertEqual([r[indexes['n_z']] for r in refs['rows']],[.89,.89])
        look=next(s for s in sheets if s['name']=='零舵偏查表');idx={h:i for i,h in enumerate(look['headers'])}
        self.assertEqual(look['rows'][0][idx['Xref_A (m)']],10.)
        self.assertEqual(look['rows'][-1][idx['Xref_A (m)']],12.)
        self.assertEqual(summary['mass_range_kg'],[1000.,2000.])
        deltas[0]['Mass (kg)']=999.
        with self.assertRaisesRegex(ValueError,'同组工况'):
            model.make_sheets(zeros,deltas,shapes,points,'zero','delta',columns,headers,model.BASE_IDENTIFIER)


class BodyDesignMapTests(unittest.TestCase):
    @staticmethod
    def field():
        import numpy as np
        from ma37b_body_structure import SculptorBodyMap
        points=np.asarray([(x,y,z) for z in (-1.,1.) for y in (-2.,2.) for x in (0.,1.,2.,3.,4.,5.)])
        return SculptorBodyMap(points,[500.,200.,300.])

    def test_control_volume_boundary_and_outside_points(self):
        import numpy as np
        field=self.field()
        result=field.apply([[0.,-2.,-1.],[5.,2.,1.],[-1.,0.,0.]])
        np.testing.assert_allclose(result,[[.5,-2.3,-1.],[5.,2.3,1.2],[-1.,0.,0.]],atol=1e-13)

    def test_analytic_gradient_matches_finite_difference(self):
        import numpy as np
        field=self.field();p=np.asarray([[.5,.4,.2]])
        _,gradient=field.apply(p,jacobian=True)
        for axis in range(3):
            step=np.eye(3)[axis]*1e-6
            numerical=(field.apply(p+step)-field.apply(p-step))/(2e-6)
            np.testing.assert_allclose(numerical[0],gradient[0,:,axis],atol=1e-8)
        self.assertGreater(float(np.linalg.det(gradient[0])),0.)

    def test_density_mass_changes_with_design_and_ids_are_retained(self):
        from pyNastran.bdf.bdf import BDF
        from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
        from Nastran.sculptor_material_map import transform_structure
        model=BDF(debug=False)
        for nid,p in enumerate([[0.,-2.,-1.],[5.,-2.,-1.],[0.,2.,-1.]],1):model.add_grid(nid,p)
        model.add_mat1(1,7e10,None,.3,rho=1000.)
        model.add_pshell(1,mid1=1,t=.01)
        model.add_pbeam(2,1,xxb=[0.,1.],so=["YES","YES"],area=[.1,.1],i1=[.001,.001],i2=[.001,.001],i12=[0.,0.],j=[.001,.001])
        model.add_ctria3(1,1,[1,2,3])
        model.add_cbeam(2,2,[1,2],x=[0.,0.,1.],g0=None)
        model.cross_reference()
        before=mass_properties(model)[0]
        ids=(set(model.nodes),set(model.elements),set(model.properties))
        transform_structure(model,self.field())
        after=mass_properties(model)[0]
        self.assertAlmostEqual(before,600.)
        self.assertAlmostEqual(after,553.5)
        self.assertEqual(ids,(set(model.nodes),set(model.elements),set(model.properties)))
        self.assertEqual(model.materials[1].rho,1000.)
        self.assertFalse(model.nsms)


if __name__=='__main__':unittest.main()
