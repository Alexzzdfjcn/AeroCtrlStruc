"""Behavioral checks for compact outputs and historical result compatibility."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Nastran import output_layout as layout


class OutputLayoutTests(unittest.TestCase):
    def config(self, root):
        return SimpleNamespace(output_dir_path=root, analysis_solution='sol103', unit_system='SI')

    def test_results_are_compact_and_gates_survive_a_new_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @layout.output_entry
            def run(config):
                layout.write_table(root/'modal_frequencies.csv', [{'mode': 7, 'frequency_hz': 8.55}])
                layout.write_table(root/'stage_acceptance.csv', [{'check': 'stage1_gate', 'status': 'PASS'}])
                layout.write_table(root/'solver_message_audit.csv', [{'message': 'irrelevant detail'}])
                layout.write_table(root/'protected_hashes.csv', [{'sha256': 'irrelevant'}])
                layout.write_result_text(root/'report.md', 'Modal screening only.', encoding='utf-8')
                return {'status': 'PASS', 'physical_acceptance_status': 'NOT_VALIDATED'}

            run(self.config(root))
            analysis = root/'results_analysis'
            self.assertEqual({p.name for p in root.iterdir()}, {'results_analysis', '任务说明.txt'})
            self.assertEqual({p.name for p in analysis.iterdir()},
                {'modal_frequencies.csv', 'report.md', 'analysis_summary.json', '文件说明.txt'})
            self.assertIn('frequency_hz', (analysis/'文件说明.txt').read_text(encoding='utf-8'))
            state = json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
            self.assertEqual(state['physical_acceptance_status'], 'NOT_VALIDATED')
            layout._tables.clear()
            self.assertEqual(layout.read_rows(root/'stage_acceptance.csv')[0]['status'], 'PASS')
            self.assertTrue(layout.result_exists(root/'stage_acceptance.csv'))

    def test_legacy_files_are_read_without_relocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root/'diagnostics'/'modal_frequencies.csv'
            old.parent.mkdir()
            old.write_text('mode,frequency_hz\n7,9.77\n', encoding='utf-8')
            self.assertEqual(layout.read_rows(root/'modal_frequencies.csv')[0]['frequency_hz'], '9.77')
            layout.write_table(root/'modal_frequencies.csv', [{'mode': 7, 'frequency_hz': 8.55}])
            self.assertEqual(layout.read_rows(root/'modal_frequencies.csv')[0]['frequency_hz'], '8.55')
            self.assertEqual(old.read_text(encoding='utf-8'), 'mode,frequency_hz\n7,9.77\n')

    def test_repeated_case_updates_do_not_touch_history_or_other_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history = root/'run_20261013_112205_659639'
            history.mkdir()
            (history/'main_sol103.f06').write_text('historical native result')
            for name in ('baseline', 'rebuilt'):
                (root/name).mkdir()
                layout.write_table(root/name/'modal.csv', [{'variant': name, 'frequency_hz': 1}])
            layout.write_table(root/'rebuilt'/'modal.csv', [{'variant': 'rebuilt', 'frequency_hz': 2}])
            self.assertEqual(layout.read_rows(root/'baseline'/'modal.csv')[0]['frequency_hz'], '1')
            self.assertEqual(layout.read_rows(root/'rebuilt'/'modal.csv')[0]['frequency_hz'], '2')
            self.assertEqual((history/'main_sol103.f06').read_text(), 'historical native result')
            self.assertFalse((root/'jobs').exists())
            self.assertFalse((root/'models').exists())

    def test_failure_replaces_state_without_deleting_old_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root/'report.md'
            old.write_text('historical PASS')

            @layout.output_entry
            def run(config):
                raise ValueError('Missing OP2')

            with self.assertRaisesRegex(ValueError, 'Missing OP2'):
                run(self.config(root))
            state = json.loads((root/'results_analysis'/'analysis_summary.json').read_text())
            self.assertEqual(state['status'], 'FAIL')
            self.assertEqual(state['gates'], {})
            self.assertEqual(old.read_text(), 'historical PASS')

    def test_child_summary_uses_its_own_case_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @layout.output_entry
            def run(config):
                jobs = {}
                for name, value in (('mesh_7296', .49), ('tolerance_1e-9', .48)):
                    directory = root/name
                    layout.write_table(directory/'trim.csv', [{'normal_load_factor': value}])
                    jobs[name] = dict(directory=str(directory), status='PASS', solution=144,
                        trim_state={'case': name, 'normal_load_factor': value})
                return dict(status='PASS', jobs=jobs, final_directory=str(root/'tolerance_1e-9'),
                            trim_state=jobs['tolerance_1e-9']['trim_state'])

            run(self.config(root))
            for name, value in (('mesh_7296', .49), ('tolerance_1e-9', .48)):
                state = json.loads((root/name/'results_analysis'/'analysis_summary.json').read_text())
                self.assertEqual(name, state['trim_state']['case'])
                self.assertEqual(value, state['trim_state']['normal_load_factor'])
                self.assertNotIn('cases', state)
                self.assertNotIn('final_directory', state)

    def test_analysis_writes_cannot_modify_an_external_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent/'output'
            source = parent/'source.csv'
            source.write_text('original')

            @layout.output_entry
            def run(config):
                layout.write_table(source, [{'value': 'wrong destination'}])

            with self.assertRaisesRegex(ValueError, 'outside'):
                run(self.config(root))
            self.assertEqual(source.read_text(), 'original')

    def test_hybrid_pilot_keeps_native_pass_when_parent_exceeds_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);config.analysis_solution='sol144_cbaero_hybrid'
            pilot=dict(status='PASS',checks=['NATIVE_MIRROR_DISPLACEMENT'],mirror_rms_m=0.)
            @layout.output_entry
            def run(config):
                layout.write_result_text(root/'pilot_1g/results_analysis/analysis_summary.json',json.dumps(pilot))
                return dict(label='CBAERO_HYBRID_TRIM',status='OUTSIDE_ELEVATOR_LIMIT',pilot_1g=pilot)
            run(config)
            saved=json.loads((root/'pilot_1g/results_analysis/analysis_summary.json').read_text())
            self.assertEqual(saved['status'],'PASS')
            self.assertEqual(saved['checks'],pilot['checks'])
            self.assertNotIn('pilot_1g',saved)

    def test_hybrid_pilot_keeps_completed_state_after_later_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);config=self.config(root);config.analysis_solution='sol144_cbaero_hybrid'
            @layout.output_entry
            def run(config):
                layout.write_result_text(root/'pilot_1g/results_analysis/analysis_summary.json',json.dumps({'status':'PASS','checks':['ONE_G_SIGN']}))
                raise ValueError('Later full-model failure')
            with self.assertRaisesRegex(ValueError,'Later full-model failure'):run(config)
            saved=json.loads((root/'pilot_1g/results_analysis/analysis_summary.json').read_text())
            self.assertEqual(saved['status'],'PASS')
            self.assertEqual(saved['checks'],['ONE_G_SIGN'])

    def test_snapshot_configuration_is_normalized_and_invalid_mode_rejected(self):
        from config import ProjectConfig
        config = ProjectConfig.from_json('project_config_sol103_shell_wingbox.json')
        config.nastran_run_mode = 'snapshot'
        config.validate()
        self.assertEqual(config.nastran_run_mode, 'in_place')
        self.assertEqual(config.diagnostics_dir_path.name, 'results_analysis')
        config.nastran_run_mode = 'invalid'
        with self.assertRaises(ValueError):
            config.validate()

    def test_atomic_report_publish_stays_inside_results_analysis(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            @layout.output_entry
            def run(config):
                layout.write_result_text(root/'report.md.tmp', 'Completed analysis', encoding='utf-8')
                layout.replace_result(root/'report.md.tmp', root/'report.md')
                return {'status': 'PASS'}

            run(self.config(root))
            self.assertFalse((root/'report.md').exists())
            self.assertFalse((root/'results_analysis'/'report.md.tmp').exists())
            self.assertEqual((root/'results_analysis'/'report.md').read_text(), 'Completed analysis\n')
            self.assertIn('report.md', (root/'results_analysis'/'文件说明.txt').read_text(encoding='utf-8'))

    def test_batch_summary_and_description_are_compact(self):
        from batch_process import run_batch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = SimpleNamespace(output_dir_path=root/'case', resolved_case_name='case')
            with patch('batch_process._load_overridden_config', return_value=config), \
                 patch('batch_process.run_case_from_config'):
                path = run_batch(['case.json'], root/'batch_summary.csv')
            self.assertEqual(path.parent, root/'results_analysis')
            self.assertEqual(layout.read_rows(path)[0]['status'], 'success')
            self.assertTrue((path.parent/'文件说明.txt').is_file())
            self.assertFalse((root/'batch_summary.csv').exists())


if __name__ == '__main__':
    unittest.main()
