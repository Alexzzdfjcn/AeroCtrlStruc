"""Parent folder guides use current task metadata and never execute solvers."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Nastran import output_layout as layout
from Nastran.pynastran_adapter import write_case_control_deck


class TaskDescriptionTests(unittest.TestCase):
    def config(self, root, solution='sol144_cbaero_hybrid'):
        return SimpleNamespace(output_dir_path=root, analysis_solution=solution,
            config_path=Path('case.json').resolve(), unit_system='SI',
            sol144_cbaero_hybrid=dict(control_effect_source='caero',
                sources=[dict(directory='data/MA_elev_0', elevator_deg=0.)]))

    def read(self, root):
        return (root/'任务说明.txt').read_text(encoding='utf-8')

    def test_flutter_numerical_pass_does_not_claim_classical_flutter(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            classification = 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE'
            summary = dict(label='CURRENT_30KM_FLUTTER', status='PASS', numerical_status='PASS',
                flight_path_mode='constant_altitude', pk_epsilon=1e-5,
                flutter_status='BRACKETED_CURRENT_44_ELASTIC_MODES', final_case='critical',
                final_directory=str(root/'critical'), scan_definition=dict(relative_velocity_bracket=.01),
                critical=dict(physical_classification=classification),
                elastic_flutter_status='CROSSING_NOT_CONFIRMED',
                coupled_flutter_status='NOT_CONFIRMED_RIGID_DOMINATED_OSCILLATION')
            layout.write_task_description(root, config=self.config(root, 'sol145_current_flutter'),
                summary=summary, run_requested=True)
            text = self.read(root)
            self.assertIn('≤1%', text)
            self.assertIn(classification, text)
            self.assertIn('CROSSING_NOT_CONFIRMED', text)
            self.assertIn('不作为已确认的经典结构颤振速度', text)

    def test_preparation_and_nested_cases_have_actual_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @layout.output_entry
            def prepare(config, *, run_requested=False):
                directory = root/'control_7296/plus_1p0'
                directory.mkdir(parents=True)
                layout.describe_task_directory(root/'control_7296', '正负舵偏提取CAERO每弧度舵效。',
                    parameters={'气动box数': 7296})
                layout.describe_task_directory(directory, '固定攻角舵偏试算。',
                    parameters={'舵偏/°': 1., 'AEQR': 0}, inputs=['../../structure.bdf'],
                    outputs=['structural_airloads.op4'], depends_on=['control_7296/caero.bdf'])
                return dict(status='PREPARED_NOT_RUN', flight_condition=dict(mach=4., alpha_deg=0., q_pa=13407.))

            with patch('Nastran.runner.run_nastran', side_effect=AssertionError('Solver must not run')):
                prepare(self.config(root), run_requested=False)
            text = self.read(root)
            for expected in ('CAERO/ZONA51线性舵效', '[control_7296/]', '[control_7296/plus_1p0/]',
                             '气动box数=7296', '舵偏/°=1.0', 'AEQR=0', '13407.0',
                             '主要输入：../../structure.bdf', '输出约定：structural_airloads.op4',
                             '前序依赖：control_7296/caero.bdf', '输入准备完成，未求解'):
                self.assertIn(expected, text)
            self.assertEqual(list(root.rglob('任务说明.txt')), [root/'任务说明.txt'])
            self.assertTrue((root/'results_analysis/文件说明.txt').is_file())

    def test_native_deck_registration_does_not_change_the_deck(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = root/'comparison.bdf'
            args = (103, 'Free modal diagnostic', [], ['METHOD = 1'], ["INCLUDE '../structure.bdf'", 'EIGRL,1,,,50,,,,MASS'])
            write_case_control_deck(expected, *args)

            @layout.output_entry
            def prepare(config):
                directory = root/'sol103'
                directory.mkdir()
                write_case_control_deck(directory/'main_sol103.bdf', *args)
                return dict(status='PREPARED_NOT_RUN')

            prepare(self.config(root, 'sol103'))
            self.assertEqual(expected.read_bytes(), (root/'sol103/main_sol103.bdf').read_bytes())
            text = self.read(root)
            for value in ('[sol103/]', 'SOL 103', 'Free modal diagnostic', "INCLUDE '../structure.bdf'", 'main_sol103.f06'):
                self.assertIn(value, text)

    def test_one_g_alpha_case_distinguishes_angle_from_zero_elevator_and_limit_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);case=root/'alpha_7296/plus_1p0';case.mkdir(parents=True)
            config=self.config(root)
            config.sol144_cbaero_hybrid.update(trim_mode='fixed_load_factor',target_upward_load_factor=1.)
            @layout.output_entry
            def run(config, *, run_requested=False):
                return dict(status='OUTSIDE_ELEVATOR_LIMIT',alpha_effect={'7296':{'units':[
                    dict(directory=str(case),status='PASS',reused_native=True,alpha_deg=1.,elevator_deg=0.)]}})
            run(config,run_requested=True)
            text=self.read(root)
            self.assertIn('所需升降舵超限（OUTSIDE_ELEVATOR_LIMIT）',text)
            section=text.split('[alpha_7296/plus_1p0/]',1)[1]
            self.assertIn('攻角/°=1.0',section);self.assertIn('舵偏/°=0.0',section)
            self.assertNotIn('舵偏/°=1.0',section)

    def test_reuse_and_success_come_from_current_return_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('sol103', 'mesh_7296'):
                (root/name).mkdir()

            @layout.output_entry
            def run(config, *, run_requested=False):
                return dict(status='PASS', jobs={
                    'modal': dict(directory=str(root/'sol103'), status='PASS', solution=103,
                                  reused_native=True, source_directory='original/sol103'),
                    'trim': dict(directory=str(root/'mesh_7296'), status='PASS', solution=144,
                                 box_count=7296, sol144_aestol=1e-7)})

            run(self.config(root), run_requested=True)
            text = self.read(root)
            self.assertIn('复用已有原生结果，并完成本次读取检查（PASS）', text)
            self.assertIn('复用来源：original/sol103', text)
            self.assertIn('本次计算／检查完成（PASS）', text)
            self.assertIn('气动box数=7296；AESTOL=1e-07', text)

    def test_exception_keeps_case_metadata_and_does_not_inherit_old_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            case = root/'mesh_29184'
            (case/'results_analysis').mkdir(parents=True)
            old = case/'results_analysis/analysis_summary.json'
            old.write_text('{"status": "PASS"}', encoding='utf-8')
            source = case/'main_sol144.op2'
            source.write_bytes(b'old native result')

            @layout.output_entry
            def fail(config):
                layout.describe_task_directory(case, '本次混合配平。', parameters={'气动box数': 29184},
                    state=dict(status='RUNNING'))
                raise ValueError('Missing current F06')

            with self.assertRaisesRegex(ValueError, 'Missing current F06'):
                fail(self.config(root))
            text = self.read(root)
            self.assertIn('失败原因：Missing current F06', text)
            self.assertIn('本次任务中止，未确认此算例完成', text)
            self.assertNotIn('（PASS）', text)
            self.assertEqual(old.read_text(encoding='utf-8'), '{"status": "PASS"}')
            self.assertEqual(source.read_bytes(), b'old native result')
            self.assertIsNone(layout._session.get())

    def test_repeated_run_is_stable_and_marks_unrelated_folders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            current = root/'current'
            current.mkdir()
            history = root/'run_20261013_112205_659639'
            history.mkdir()
            native = history/'main_sol103.f06'
            native.write_text('Historical native output', encoding='utf-8')

            @layout.output_entry
            def run(config, *, current_run=True):
                if current_run:
                    layout.describe_task_directory(current, '当前模态任务。')
                return dict(status='PREPARED_NOT_RUN')

            config = self.config(root, 'sol103')
            run(config)
            first = (root/'任务说明.txt').read_bytes()
            run(config)
            self.assertEqual(first, (root/'任务说明.txt').read_bytes())
            self.assertIn('[run_20261013_112205_659639/]\n状态：本次未参与', self.read(root))
            run(config, current_run=False)
            self.assertIn('[current/]\n状态：本次未参与', self.read(root))
            self.assertNotIn('当前模态任务。', self.read(root))
            self.assertEqual(native.read_text(encoding='utf-8'), 'Historical native output')
            self.assertFalse((history/'任务说明.txt').exists())

    def test_child_entry_and_child_finish_do_not_create_duplicate_guides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @layout.output_entry
            def child(config):
                config.output_dir_path.mkdir()
                layout.describe_task_directory(config.output_dir_path, '子算例模态读取。')
                layout.finish_results(config.output_dir_path, dict(status='PREPARED_NOT_RUN'))
                return dict(status='PREPARED_NOT_RUN')

            @layout.output_entry
            def parent(config):
                child(self.config(root/'child', 'sol103'))
                return dict(status='PREPARED_NOT_RUN')

            parent(self.config(root))
            self.assertEqual(list(root.rglob('任务说明.txt')), [root/'任务说明.txt'])
            self.assertIn('子算例模态读取。', self.read(root))

    def test_atlas_generates_failure_guide_without_sources_or_solver(self):
        from summarize_ma37_structure import generate
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch('Nastran.runner.run_nastran', side_effect=AssertionError('Solver must not run')):
                with self.assertRaises(FileNotFoundError):
                    generate(root)
            target = root/'output/MA37_struc'
            text = self.read(target)
            self.assertIn('当前结构设置、材料与截面参数图册整理', text)
            self.assertIn('失败或检查未通过（FAIL）', text)
            self.assertIn('[results_analysis/]', text)
            self.assertEqual(json.loads((target/'results_analysis/analysis_summary.json').read_text())['status'], 'FAIL')

    def test_current_hybrid_entry_generates_guide_with_mock_export(self):
        from config import ProjectConfig
        from main import run_case_from_config
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = ProjectConfig.from_json('project_config_sol144_cbaero_hybrid.json')
            config.output_dir = str(root)

            def export(source, work, install, *, run_requested):
                work.mkdir()
                return dict(status='PREPARED_NOT_RUN', fem=work/'missing.fem', lod=work/'missing.lod',
                    condition=dict(mach=4., alpha_deg=0., beta_deg=0., q_pa=13407.))

            with patch('Nastran.cbaero_hybrid.export_fem', side_effect=export), \
                 patch('Nastran.runner.run_nastran', side_effect=AssertionError('Solver must not run')):
                result = run_case_from_config(config, run_sol144=False)
            self.assertEqual(result['status'], 'PREPARED_NOT_RUN')
            text = self.read(root)
            self.assertIn('[cbaero_elev_0/]', text)
            self.assertIn('CBTPS无裕量导出', text)
            self.assertIn('MA_elev_0', text)
            self.assertIn('CAERO/ZONA51线性舵效', text)
            self.assertNotIn('cbaero_elev_20', text)

    def test_analysis_only_guide_and_external_paths_are_not_traversed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'run'
            analysis = root/'results_analysis'
            analysis.mkdir(parents=True)
            outside = Path(temporary)/'source'
            outside.mkdir()
            layout.write_task_description(root, entry='summarize_ma37_structure', run_requested=False,
                summary=dict(status='SUMMARY_COMPLETE', sources={'structure_bdf': str(outside/'structure.bdf')}),
                result=dict(directory=str(outside), status='PASS'))
            text = self.read(root)
            self.assertIn('结果整理完成（SUMMARY_COMPLETE）', text)
            self.assertIn('python summarize_ma37_structure.py', text)
            self.assertIn('structure.bdf', text)
            self.assertNotIn('[source/]', text)
            self.assertFalse((outside/'任务说明.txt').exists())

    def test_live_case_state_updates_and_structural_only_conditions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self.config(root, 'sol103_shell_wingbox')
            config.aepress_mach = 4.
            config.q_inf = 13407.

            @layout.output_entry
            def run(config):
                directory = root/'rebuilt'
                directory.mkdir()
                state = dict(status='RUNNING')
                layout.describe_task_directory(directory, '无帽梁自由模态诊断。', state=state)
                state['status'] = 'PASS'
                return dict(status='PASS')

            run(config)
            text = self.read(root)
            self.assertIn('[rebuilt/]\n用途：无帽梁自由模态诊断。\n状态：本次计算／检查完成（PASS）', text)
            self.assertNotIn('必要工况：', text)

    def test_final_task_and_cross_run_reuse_are_distinguished_from_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'current';root.mkdir()
            (root/'mesh_7296').mkdir();(root/'mesh_29184').mkdir()
            source=Path(temporary)/'source/control_7296/plus_1p0'
            summary=dict(label='CBAERO_HYBRID_TRIM',status='OUTSIDE_ELEVATOR_LIMIT',postprocess_only=True,
                final_case='mesh_7296',final_directory=str(root/'mesh_7296'),mesh_status='NOT_RUN',tolerance_status='NOT_RUN',
                modal=dict(status='PASS',reused_native=True,source_directory='original/sol103'),
                cases={'mesh_7296':dict(status='PASS',box_count=7296,sol144_aestol=1e-8,directory=str(root/'mesh_7296'))},
                control_effect={'7296':dict(status='PASS',units=[dict(status='PASS',reused_native=True,
                    directory=str(root/'control_7296/plus_1p0'),source_directory=str(source))])})
            layout.write_task_description(root,config=self.config(root),summary=summary,result=summary,run_requested=False)
            text=self.read(root)
            for expected in ('最终采用任务','最终算例：mesh_7296','气动box数：7296','AESTOL：1e-08',
                '任务引用与复用关系',str(source),'原生载荷复用','original/sol103','模态结果复用',
                'rigid_aero_7296','关系：最终采用','本次网格验证：NOT_RUN','--postprocess-only'):
                self.assertIn(expected,text)
            self.assertIn('[mesh_29184/]\n状态：本次未参与',text)
            self.assertFalse((Path(temporary)/'source/任务说明.txt').exists())

    def test_historical_pilot_cases_are_not_marked_current_in_postprocessing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);case=root/'pilot_1g/one_g_matched';case.mkdir(parents=True)
            summary=dict(label='CBAERO_HYBRID_TRIM',status='PASS',postprocess_only=True,
                pilot_1g=dict(status='NOT_RUN',historical_status='PASS',
                    cases=[dict(directory=str(case),status='PASS',reused_native=True)]))
            layout.write_task_description(root,config=self.config(root),summary=summary,result=summary,run_requested=False)
            text=self.read(root)
            self.assertIn('[pilot_1g/]\n状态：本次未参与',text)
            self.assertNotIn('[pilot_1g/one_g_matched/]',text)


if __name__ == '__main__':
    unittest.main()
