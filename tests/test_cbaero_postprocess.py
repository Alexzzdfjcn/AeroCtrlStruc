import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from config import ProjectConfig
from Nastran.cbaero_hybrid import selected_cases
from Nastran.cbaero_hybrid_postprocess import load_previous,require_native
from Nastran.cbaero_hybrid_report import publish,selected_result
from Nastran.sol144_shell_wingbox import aerodynamic_meshes


class HybridSelectionTests(unittest.TestCase):
    def test_validation_switches_are_independent(self):
        config=ProjectConfig()
        self.assertEqual(selected_cases(config),[('mesh_7296',7296,1e-8)])
        config.sol144_cbaero_hybrid={'tolerance_verification_enabled':True}
        self.assertEqual(selected_cases(config),[('mesh_7296',7296,1e-8),('tolerance_7296_1e-9',7296,1e-9)])
        config.caero_mesh_convergence_enabled=True
        self.assertEqual([c[0] for c in selected_cases(config)],['mesh_7296','mesh_29184','tolerance_7296_1e-9'])
        config.sol144_cbaero_hybrid={}
        self.assertEqual([c[0] for c in selected_cases(config)],['mesh_7296','mesh_29184'])
        for name in ('project_config_sol144_cbaero_hybrid.json','project_config_sol144_cbaero_hybrid_1g.json'):
            self.assertEqual(selected_cases(ProjectConfig.from_json(name)),[('mesh_7296',7296,1e-8)])

    def test_mesh_generation_stops_before_fine_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bundle.pkl'
            p.write_bytes(pickle.dumps({'model':SimpleNamespace(patches=[SimpleNamespace(box_ids=list(range(7296)))])}))
            with patch('Nastran.sol144_shell_wingbox.nested_refinement',side_effect=AssertionError('Fine mesh must not be generated')):
                self.assertEqual(set(aerodynamic_meshes(p,ProjectConfig(),counts=(7296,))),{7296})

    def test_final_selection_is_explicit_and_independent_of_list_order(self):
        results=[('mesh_29184',None,'validation'),('mesh_7296',None,'selected'),('tolerance_7296_1e-9',None,'validation')]
        self.assertEqual(selected_result(results)[2],'selected')
        self.assertEqual(selected_result(list(reversed(results)))[2],'selected')

    def test_single_case_publish_keeps_native_pass_and_marks_validation_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results_analysis').mkdir()
            (root/'results_analysis/cbaero_region_resultants.csv').write_text('elevator_deg,region_id\n')
            history=root/'results_analysis/numerical_comparison.csv'
            history.write_text('comparison,status\nMESH,PASS\n')
            aero=SimpleNamespace(aeros_reference_values=(1.,2.,3.))
            case=dict(directory=str(root/'mesh_7296'),status='PASS',trim_rows=[],coefficients=[],
                displacements={1:object()},diagnostic_status='CAERO_LINEAR_ALPHA_AND_CONTROL',
                angle_of_attack_deg=22.20824521,upward_load_factor=1.,elevator_limit_status='OUTSIDE_LIMIT',
                forces={key:[0.]*6 for key in ('rigid','elastic_increment','total','inertial')})
            summary=dict(cases={'mesh_7296':{}},pressure_state=[{'p_inf_pa':1197.917969}],
                control_effect_source='caero',trim_mode='fixed_load_factor',
                modal={'native_mass_properties':{'inertia_cg_kg_m2':[[0.]*3]*3}})
            twists=[dict(chord_definition='COMPLETE_WING_CHORD',raw_twist_deg=0.)]
            with patch('Nastran.cbaero_hybrid_report.read_measurements'), \
                 patch('Nastran.cbaero_hybrid_report.prepare_sections'), \
                 patch('Nastran.cbaero_hybrid_report.extract_twist',return_value=twists), \
                 patch('Nastran.cbaero_hybrid_report.displacement_summary',return_value={'max_native_translation_m':.11377649}), \
                 patch('Nastran.cbaero_hybrid_report.twist_metrics',return_value={}), \
                 patch('Nastran.cbaero_hybrid_report.contributions',return_value=[]), \
                 patch('Nastran.cbaero_hybrid_report.figures'), \
                 patch('Nastran.cbaero_hybrid_report.pressure_figure'), \
                 patch('Nastran.cbaero_hybrid_report.report'):
                publish(ProjectConfig(sol144_cbaero_hybrid={'region_map':{}}),root,SimpleNamespace(nodes={},elements={},rigid_elements={}),
                    {'mass_kg':1.,'cg_m':[0.]*3},[('mesh_7296',aero,case)],summary)
            self.assertEqual(summary['final_case'],'mesh_7296')
            self.assertEqual(summary['final_directory'],case['directory'])
            self.assertEqual(summary['mesh_status'],'NOT_RUN')
            self.assertEqual(summary['tolerance_status'],'NOT_RUN')
            self.assertEqual(summary['numerical_status'],'PASS')
            self.assertEqual(summary['one_g_trim_status'],'OUTSIDE_ELEVATOR_LIMIT')
            self.assertEqual(history.read_text(),'comparison,status\nMESH,PASS\n')
            self.assertEqual(summary['historical_validation']['status'],'HISTORICAL_ONLY')


class PostprocessSafetyTests(unittest.TestCase):
    def native(self,root):
        root.mkdir(parents=True,exist_ok=True)
        (root/'structure.bdf').write_text('$ Existing structure\n')
        (root/'main_sol144.bdf').write_text("SOL 144\nINCLUDE 'structure.bdf'\n")
        for name,text in (('f06','END OF JOB'),('f04','done'),('log','Analysis complete 0'),('op2','native')):
            (root/f'main_sol144.{name}').write_text(text)
        (root/'structural_airloads.op4').write_text('loads')

    def test_missing_and_stale_includes_fail_without_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.native(root)
            require_native(root)
            p=root/'structure.bdf';stamp=max(x.stat().st_mtime_ns for x in root.iterdir())+10**9
            os.utime(p,ns=(stamp,stamp))
            with self.assertRaisesRegex(ValueError,'predate'):require_native(root)
            p.unlink()
            with self.assertRaisesRegex(ValueError,'Missing existing native input'):require_native(root)

    def test_cli_rejects_run_and_postprocess_combination(self):
        from main import _parse_args
        with patch('sys.argv',['main.py','--run','--postprocess-only']),patch('sys.stderr'):
            with self.assertRaises(SystemExit):_parse_args()

    def test_previous_is_loaded_before_output_session_overwrites_it(self):
        from main import run_case
        from Nastran.output_layout import output_entry
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results_analysis').mkdir()
            config=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g.json');config.output_dir=str(root)
            previous=dict(label='CBAERO_HYBRID_TRIM',status='OUTSIDE_ELEVATOR_LIMIT',output_dir=str(root),
                control_effect_source='caero',trim_mode='fixed_load_factor',target_upward_load_factor=1.,marker='preserve')
            (root/'results_analysis/analysis_summary.json').write_text(json.dumps(previous))
            @output_entry
            def read_existing(config,saved,*,run_requested=False):
                self.assertEqual(saved['marker'],'preserve')
                current=json.loads((root/'results_analysis/analysis_summary.json').read_text())
                self.assertEqual(current['status'],'RUNNING')
                return dict(label='CBAERO_HYBRID_TRIM',status='PASS',postprocess_only=True)
            with patch('main.ProjectConfig.from_json',return_value=config), \
                 patch('Nastran.cbaero_hybrid_postprocess.postprocess_hybrid',side_effect=read_existing), \
                 patch('Nastran.cbaero_hybrid.prepare_sources',side_effect=AssertionError('No export')), \
                 patch('Nastran.cbaero_hybrid.prepare_structure',side_effect=AssertionError('No model generation')), \
                 patch('Nastran.runner.run_nastran',side_effect=AssertionError('No solve')):
                result=run_case('case.json',postprocess_only=True)
            self.assertTrue(result['postprocess_only'])
            self.assertIn('--postprocess-only',(root/'任务说明.txt').read_text(encoding='utf-8'))

    def test_missing_saved_summary_stops_before_any_output_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=ProjectConfig();config.output_dir=tmp
            with self.assertRaises(FileNotFoundError):load_previous(config)
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_postprocess_rejects_a_different_reference_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results_analysis').mkdir()
            config=ProjectConfig.from_json('project_config_sol144_cbaero_hybrid_1g_reference_fix.json')
            config.output_dir=str(root)
            state=dict(label='CBAERO_HYBRID_TRIM',output_dir=str(root),control_effect_source='caero',
                trim_mode='fixed_load_factor',target_upward_load_factor=1.,trim_reference_method='point')
            saved=root/'results_analysis/analysis_summary.json';saved.write_text(json.dumps(state))
            before=saved.read_bytes()
            with self.assertRaisesRegex(ValueError,'reference differs'):load_previous(config)
            self.assertEqual(saved.read_bytes(),before)

    def test_postprocess_native_failure_preserves_existing_summary_and_inputs(self):
        from Nastran.cbaero_hybrid_postprocess import postprocess_hybrid
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'results_analysis').mkdir()
            saved=root/'results_analysis/analysis_summary.json';saved.write_text('{"status":"PASS","old":true}')
            structure=root/'structure.bdf';structure.write_text('$ Existing native structure\n')
            before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()}
            config=ProjectConfig();config.output_dir=str(root)
            with patch('Nastran.structure_trim._read_structure',side_effect=ValueError('Native input invalid')), \
                 patch('Nastran.cbaero_hybrid.prepare_structure',side_effect=AssertionError('No model generation')), \
                 patch('Nastran.runner.run_nastran',side_effect=AssertionError('No solve')):
                with self.assertRaisesRegex(ValueError,'Native input invalid'):
                    postprocess_hybrid(config,{})
            self.assertEqual(before,{p:(p.read_bytes(),p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file()})

    def test_repeated_publish_preserves_pilot_history_and_native_files(self):
        from Nastran.cbaero_hybrid_postprocess import _publish_existing
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'mesh_7296').mkdir()
            native=root/'mesh_7296/main_sol144.bdf';native.write_text('$ Existing input\n')
            before=(native.read_bytes(),native.stat().st_mtime_ns)
            config=ProjectConfig();config.output_dir=tmp
            case=dict(status='PASS',directory=str(root/'mesh_7296'),box_count=7296,sol144_aestol=1e-8)
            summary=dict(label='CBAERO_HYBRID_TRIM',status='PASS',postprocess_only=True,
                final_case='mesh_7296',final_directory=str(root/'mesh_7296'),cases={'mesh_7296':case},
                pilot_1g={'status':'PASS'},exports=[],alpha_effect={},control_effect={},rigid_trim={},modal={'status':'PASS'})
            with patch('Nastran.cbaero_hybrid_report.publish'), \
                 patch('Nastran.runner.run_nastran',side_effect=AssertionError('No solve')):
                for _ in range(2):
                    _publish_existing(config,None,{},[('mesh_7296',None,case)],summary,[{'mode':7,'frequency_hz':1.}])
            self.assertEqual(summary['pilot_1g'],{'status':'NOT_RUN','historical_status':'PASS'})
            self.assertEqual(before,(native.read_bytes(),native.stat().st_mtime_ns))
            self.assertEqual(list(root.rglob('任务说明.txt')),[root/'任务说明.txt'])


if __name__=='__main__':unittest.main()
