"""校准质量代数、缓存、只读处理、导出与求解边界的离线测试。"""
import json
import copy
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'DOE_Calcu_process'))
import run_ma37b_ch3_7775_baseline_calibration as calibration


def groups_fixture():
    groups = {}
    for j, name in enumerate(('fixed', 'wi', 'wo', 'tail', 'wr')):
        mass = 10.+j; cg = np.array([j+1., .01*j, -.2*j])
        inertia = np.diag([3.+j, 5.+j, 7.+j])
        groups[name] = dict(mass_kg=mass, cg_basic_m=cg.tolist(),
                            I_origin_basic_kg_m2=(inertia+mass*calibration.parallel_axis(cg)).tolist())
    return groups


def legacy_fixture(groups):
    bare = calibration.synthesize_groups(groups, [6,5,14,4]); rows=[]; records={}
    for j in range(61):
        row = dict(id=j, case='M00_ref' if j==0 else f'M{j:02d}', m_wing_SF_deg=0., m_wing_HL_mm=0., tail_deg=0.)
        calibration.fill_row(row,bare,'bare'); calibration.fill_row(row,calibration.combine_mass(bare,7.35),'combined')
        rows.append(row); records[str(j)] = dict(id=j, case=row['case'], x_m=[0,0,0], groups=groups)
    return rows, dict(count=61, records=records)


def native_record(value):
    basic=calibration.ROTATION@np.asarray(value['inertia_frd_kg_m2'])@calibration.ROTATION
    return dict(mass_kg=value['mass_kg'],cg_m=value['cg_basic_m'],
                inertia_cg_components_kg_m2=[basic[0,0],basic[1,1],basic[2,2],-basic[0,1],-basic[0,2],-basic[1,2]])


class Test7775Calibration(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.native_path=Path(temporary.name)/'mass_properties.json'
        self.original=calibration.synthesize_groups(groups_fixture(),calibration.OLD_THICKNESS)
        calibration.write_json(self.native_path,native_record(self.original))
        native_patch=patch.object(calibration,'LEGACY_KNEE_MASS',self.native_path)
        native_patch.start(); self.addCleanup(native_patch.stop)

    def test_failed_input_records_failure_without_solver_or_adoption(self):
        for no_report in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                args=['--output-dir',tmp]+(['--no-report'] if no_report else [])
                with patch.object(calibration,'prepare_body_mass',side_effect=ValueError('input mismatch')), patch.object(calibration.subprocess,'run',side_effect=AssertionError('solver')):
                    with self.assertRaisesRegex(ValueError,'input mismatch'):
                        calibration.main(args)
                out=Path(tmp)/'results_analysis'
                self.assertEqual(calibration.read_json(out/'analysis_summary.json')['status'],'FAILED')
                self.assertFalse((out/'x_b_star_7775.json').exists())
                self.assertEqual((Path(tmp)/'任务说明.txt').exists(),not no_report)

    def test_verified_body_cache_reuses_and_force_recomputes(self):
        from unittest.mock import MagicMock
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); jobs=[]; values=[]
            base=calibration.synthesize_groups(groups_fixture(),[7,7,7,5])
            for j in range(62):
                bdf=out/f'source{j}.bdf'; bdf.write_text('fixture',encoding='ascii')
                jobs.append((j,bdf,[7.,7.,7.,5.]))
                values.append(dict(base,id=j,legacy_verification=dict(mass_kg=0,cg_m=0,inertia_relative=0),
                                   source_bdf=str(bdf),source_size=bdf.stat().st_size,source_mtime_ns=bdf.stat().st_mtime_ns))
            pool=MagicMock(); pool.__enter__.return_value.map.return_value=values
            with patch.object(calibration,'body_jobs',return_value=jobs), patch.object(calibration,'ProcessPoolExecutor',return_value=pool) as factory:
                rows,knee=calibration.prepare_body_mass(out,[7.,7.,7.,5.])
                self.assertEqual(len(rows),61); self.assertEqual(knee['legacy_verified_count'],62)
                calibration.prepare_body_mass(out,[7.,7.,7.,5.])
                self.assertEqual(factory.call_count,1)
                calibration.prepare_body_mass(out,[7.,7.,7.,5.],force=True)
                self.assertEqual(factory.call_count,2)
                invalid=calibration.read_json(out/'knee_bare_mass_7775.json')
                invalid['inertia_frd_kg_m2'][0][0]=-1.
                calibration.write_json(out/'knee_bare_mass_7775.json',invalid)
                with self.assertRaises(ValueError):
                    calibration.prepare_body_mass(out,[7.,7.,7.,5.])

    def test_five_group_scaling_matches_direct_point_and_intrinsic_sum(self):
        groups=groups_fixture(); thickness=[7,7,7,5]
        actual=calibration.synthesize_groups(groups,thickness)
        scales=[1.,7/6,7/5,7/14,5/4]
        masses=np.array([s*g['mass_kg'] for s,g in zip(scales,groups.values())])
        centers=np.array([g['cg_basic_m'] for g in groups.values()]); center=masses@centers/masses.sum()
        inertia=sum(s*np.diag([3+j,5+j,7+j])+m*calibration.parallel_axis(c-center)
                    for j,(s,m,c) in enumerate(zip(scales,masses,centers)))
        np.testing.assert_allclose(actual['mass_kg'],masses.sum(),rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual['cg_basic_m'],center,rtol=0,atol=1e-14)
        np.testing.assert_allclose(actual['inertia_frd_kg_m2'],calibration.ROTATION@inertia@calibration.ROTATION,rtol=1e-13)

    def test_steiner_preserves_three_dimensional_products(self):
        bare=calibration.state(10,[2,3,4],np.diag([5,6,7]))
        actual=calibration.combine_mass(bare,8.5,4.)
        delta=np.array([2,3,4])-np.array([8.5,0,0])
        expected=np.diag([5,6,7])+calibration.ROTATION@(10*4/14*calibration.parallel_axis(delta))@calibration.ROTATION
        np.testing.assert_allclose(actual['inertia_frd_kg_m2'],expected,rtol=0,atol=1e-12)
        np.testing.assert_allclose(actual['cg_basic_m'],(10*np.array([2,3,4])+4*np.array([8.5,0,0]))/14)
        self.assertGreater(np.linalg.eigvalsh(actual['inertia_frd_kg_m2']).min(),0)

    def test_morph_identity_conservation_schema_and_legacy_guard(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5])
        rows,audit=calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        self.assertEqual(len(rows),61); self.assertEqual(list(rows[0]),list(old[0]))
        self.assertEqual(audit['legacy_csv_inertia_relative_diff'],dict(min=0.,max=0.,M00_ref=0.))
        self.assertEqual(audit['m00_legacy_native_check']['inertia_relative'],0.)
        self.assertLess(np.ptp([r['bare_mass_kg'] for r in rows]),1e-7)
        old[1]['bare_Ixx_frd_kg_m2']+=1
        with self.assertRaisesRegex(ValueError,'核对失败'):
            calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        source['records']['0']['id']=4
        with self.assertRaisesRegex(ValueError,'身份'):
            calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)

    def test_legacy_inertia_difference_is_recorded_without_changing_new_inertia(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5])
        for j, row in enumerate(old):
            distributed=copy.deepcopy(self.original)
            distributed['inertia_frd_kg_m2']=(np.asarray(self.original['inertia_frd_kg_m2'])*(1+.0002+j*.000001)).tolist()
            calibration.fill_row(row,distributed,'bare')
        rows,audit=calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        differences=[]
        for row in old:
            distributed=np.asarray(calibration.row_state(row)['inertia_frd_kg_m2'])
            differences.append(float(np.linalg.norm(distributed-self.original['inertia_frd_kg_m2'])/np.linalg.norm(distributed)))
        self.assertEqual(audit['legacy_csv_inertia_relative_diff'],dict(min=min(differences),max=max(differences),M00_ref=differences[0]))
        self.assertEqual(audit['m00_Ixx_diff_kg_m2'],old[0]['bare_Ixx_frd_kg_m2']-self.original['inertia_frd_kg_m2'][0][0])
        np.testing.assert_array_equal(calibration.row_state(rows[0])['inertia_frd_kg_m2'],knee['inertia_frd_kg_m2'])
        for term in calibration.TERMS:
            old[1][f'bare_I{term}_frd_kg_m2']*=1.002
        with self.assertRaisesRegex(ValueError,'原厚度核对失败'):
            calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        exact=calibration.state(1,[0,0,0],np.diag([399600.,399600.,699300.]))
        distributed=calibration.state(1,[0,0,0],np.diag([400000.,400000.,700000.]))
        self.assertEqual(np.linalg.norm(np.asarray(exact['inertia_frd_kg_m2'])-distributed['inertia_frd_kg_m2'])/np.linalg.norm(distributed['inertia_frd_kg_m2']),1e-3)
        with self.assertRaises(ValueError):
            calibration.compare_states(exact,distributed,1e-7,1e-8,1e-3)

    def test_legacy_csv_mass_and_cg_gates_remain_strict(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5])
        for key,delta in (('bare_mass_kg',2e-7),('bare_cg_basic_x_m',2e-8)):
            invalid=copy.deepcopy(old); invalid[1][key]+=delta
            with self.assertRaisesRegex(ValueError,'原厚度核对失败'):
                calibration.prepare_morph_mass(source,[7,7,7,5],knee,invalid,8.5)

    def test_m00_native_inertia_gates_at_old_and_new_thickness(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5])
        native=copy.deepcopy(self.original)
        native['inertia_frd_kg_m2']=(np.asarray(native['inertia_frd_kg_m2'])*(1+5e-7)).tolist()
        calibration.write_json(self.native_path,native_record(native))
        _,audit=calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        self.assertLess(audit['m00_legacy_native_check']['inertia_relative'],1e-6)
        native['inertia_frd_kg_m2']=(np.asarray(self.original['inertia_frd_kg_m2'])*(1+2e-6)).tolist()
        calibration.write_json(self.native_path,native_record(native))
        with self.assertRaisesRegex(ValueError,'核对失败'):
            calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,8.5)
        calibration.write_json(self.native_path,native_record(self.original))
        invalid=copy.deepcopy(knee)
        invalid['inertia_frd_kg_m2']=(np.asarray(knee['inertia_frd_kg_m2'])*(1+2e-6)).tolist()
        with self.assertRaisesRegex(ValueError,'核对失败'):
            calibration.prepare_morph_mass(source,[7,7,7,5],invalid,old,8.5)

    def test_nonfinite_state_cannot_pass_comparison(self):
        invalid=copy.deepcopy(self.original); invalid['inertia_frd_kg_m2'][0][0]=float('nan')
        with self.assertRaises(ValueError):
            calibration.compare_states(self.original,invalid,1e-7,1e-8,1e-3)

    def test_mass_only_main_saves_audit_and_actual_manifest(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5]); knee['baseline_thickness_mm']=[7,7,7,5]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); old_csv=root/'legacy.csv'; source_json=root/'custom_groups.json'; xb=root/'legacy.json'
            calibration.write_csv(old_csv,old); calibration.write_json(source_json,source)
            calibration.write_json(xb,dict(x_ns_m=7.35))
            with patch.object(calibration,'LEGACY_CSV',old_csv), patch.object(calibration,'LEGACY_XB',xb), \
                 patch.object(calibration,'prepare_body_mass',return_value=([],knee)), \
                 patch.object(calibration.subprocess,'run',side_effect=AssertionError('unexpected solver')):
                self.assertEqual(calibration.main(['--output-dir',str(root/'output'),'--mass61-json',str(source_json)]),0)
            out=root/'output/results_analysis'
            summary=calibration.read_json(out/'analysis_summary.json')
            self.assertEqual(summary['status'],'MASS_PREPARED')
            self.assertEqual(summary['mass_audit']['legacy_csv_inertia_relative_diff']['max'],0.)
            self.assertEqual(summary['mass_audit']['m00_legacy_native_check']['inertia_relative'],0.)
            self.assertEqual(summary['mass61_json'],str(source_json.resolve()))
            self.assertIn(str(source_json),(out.parent/'任务说明.txt').read_text(encoding='utf-8'))
            manifest=(out/'文件说明.txt').read_text(encoding='utf-8')
            self.assertNotIn('base_7775_xns_scan.csv',manifest)
            self.assertNotIn('x_b_star_7775.json',manifest)
            self.assertFalse((out/'x_b_star_7775.json').exists())

    def test_in_memory_bdf_scaling_is_read_only(self):
        from pyNastran.bdf.bdf import BDF
        from pyNastran.bdf.mesh_utils.mass_properties import mass_properties
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); (folder/'results_analysis').mkdir()
            model=BDF(debug=False); model.add_mat1(1,70e9,None,.3,rho=2700.)
            ids=[1]+[pid for pair in calibration.GROUPS.values() for pid in pair]
            for j,pid in enumerate(ids):
                thickness=3. if j==0 else [6,5,14,4][(j-1)//2]
                model.add_pshell(pid,1,thickness/1000)
                y,z=j%3,(j%2)*.2
                for k,xyz in enumerate(((j,y,z),(j+1,y,z),(j,y+1,z))):
                    model.add_grid(3*j+k+1,xyz)
                model.add_ctria3(j+1,pid,[3*j+1,3*j+2,3*j+3])
            bdf=folder/'structure.bdf'; model.write_bdf(str(bdf),size=16)
            model.cross_reference(); mass,cg,inertia=mass_properties(model)
            calibration.write_json(folder/'results_analysis/mass_properties.json',dict(mass_kg=mass,cg_m=cg.tolist(),inertia_cg_components_kg_m2=inertia.tolist()))
            before=bdf.read_bytes(); stamp=bdf.stat().st_mtime_ns
            result=calibration.rescale_bdf((0,bdf,[7,7,7,5]))
            self.assertGreater(result['mass_kg'],0)
            self.assertLess(result['legacy_verification']['mass_kg'],1e-6)
            self.assertEqual(before,bdf.read_bytes()); self.assertEqual(stamp,bdf.stat().st_mtime_ns)

    def test_generation_finalization_and_vnote_report(self):
        groups=groups_fixture(); old,source=legacy_fixture(groups)
        knee=calibration.synthesize_groups(groups,[7,7,7,5]); knee['baseline_thickness_mm']=[7,7,7,5]
        rows,audit=calibration.prepare_morph_mass(source,[7,7,7,5],knee,old,7.35)
        names=('PSO_max_KA','NSGA2_max_KA','NSGA2_min_peak_de','NSGA2_Knee_7775')
        representatives=[dict(name=name,Lhead_mm=1.+j,Hbody_mm=2.,Wbody_mm=3.,x_ns_m=8.+j*.1,
                              K_A=1.1,peak_de_deg=12.,locked_K_A_same_xns=1.05,locked_peak_de_same_xns=13.,
                              delta_K_A=.05,geometry_shift_mm=float(j)) for j,name in enumerate(names)]
        station=lambda x:dict(x_ns_m=x,K_A=1.1,peak_de_deg=12.,static_pass=True,
                              within_sample_domain=True,R1_pass=True,controller_checked=True)
        summary=dict(status='CALIBRATED',x_ns_m=8.5,calibration_rule='全可行归一化Pareto膝点',
                     representatives_4d=representatives,legacy_station=station(7.35),equal_CG_station=station(8.506123),
                     native_at_4d_knee_xns=station(8.3),adopted=station(8.5))
        summary['legacy_station'].update(static_pass=False,within_sample_domain=False,R1_pass=False,controller_checked=False)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'results_analysis'; out.mkdir()
            legacy=Path(tmp)/'old.json'; calibration.write_json(legacy,dict(parameters_mm=[1,2,3]))
            before=legacy.read_bytes()
            with patch.object(calibration,'LEGACY_XB',legacy), patch.object(calibration.subprocess,'run',side_effect=AssertionError('solver')):
                xb=calibration.finalize(out,rows,knee,summary)
                calibration.write_report(out,knee,summary,mass_audit=audit)
            self.assertEqual(legacy.read_bytes(),before); self.assertEqual(xb['x_ns_m'],8.5)
            written=calibration.read_csv(out/'morph_doe_61_mass_inertia_7775.csv')
            calibration.compare_states(calibration.row_state(written[0],'combined'),calibration.combine_mass(knee,8.5),1e-9,1e-12,1e-12)
            self.assertEqual(list(written[0]),list(old[0]))
            md=(out/'base_7775_calibration_report.md').read_text(encoding='utf-8')
            for bad in (r'\(',r'\)',r'\[',r'\]','α','β','δ','λ','Δ','Λ','Γ','≤','≥','±','²','COMPLETED_WITH'):
                self.assertNotIn(bad,md)
            self.assertIn('否 | 否 | 未检查',md)
            self.assertEqual(md.count('$')%2,0)
            for name in names:
                self.assertIn('`'+name+'`',md)
            for label in ('历史采用站位','精确等质心站位','4D Knee 同站位','最终采用站位','锁定外形','质心集总惯量','Frobenius','单元内分布式二阶矩'):
                self.assertIn(label,md)
            self.assertIn('8.506123',md)
            self.assertIn(r'\lvert\delta_e\rvert',md)
            table_width=None
            for line in md.splitlines():
                if line.startswith('|'):
                    width=line.count('|')
                    if not line.startswith('| :---') and table_width is not None:
                        self.assertEqual(width,table_width)
                    table_width=width
                    for match in re.finditer(r'\$([^$]+)\$',line):
                        self.assertEqual(match.group(1),match.group(1).strip())
                else:
                    table_width=None
            self.assertTrue((out/'文件说明.txt').is_file()); self.assertTrue((out.parent/'任务说明.txt').is_file())

    def test_matlab_is_explicit_and_only_local_batch(self):
        with patch.object(calibration.subprocess,'run') as run:
            calibration.run_matlab(Path('matlab.exe'),Path("C:/new'output"),[7,7,7,5])
        args=run.call_args.args[0]
        self.assertEqual(args[:2],['matlab.exe','-batch']); self.assertIn("new''output",args[2])
        self.assertIn('morph_ch3_7775_base_calibration',args[2]); self.assertIn('[7 7 7 5]',args[2])
        for flags in (['--workers','0'],['--thickness-mm','7','7','nan','5']):
            with self.assertRaises(SystemExit): calibration.main(flags)


if __name__=='__main__':
    unittest.main()
