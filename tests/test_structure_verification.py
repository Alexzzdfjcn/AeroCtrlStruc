
from Nastran.output_layout import read_result_text
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from config import ProjectConfig
from Nastran.structure_verification import file_hash, protected_inputs, run_verification, validate_case


class StructureVerificationTests(unittest.TestCase):
    def test_cli_failure_has_nonzero_exit_after_summary(self):
        import main
        args = SimpleNamespace(config='example.json', run=True,
                               solution='structural_stiffness_verification')
        result = {'label': 'PRELIMINARY_STRUCTURE_VERIFICATION',
                  'status': 'SECTION_GEOMETRY_INFEASIBLE'}
        with patch('main._parse_args', return_value=args), \
             patch('main.run_case', return_value=result), \
             patch('main.print_case_summary') as show:
            with self.assertRaises(SystemExit) as exit_status:
                main.main()
        self.assertEqual(exit_status.exception.code, 2)
        show.assert_called_once_with('example.json', result)

    def test_independent_cli_dispatch_precedes_generic_build(self):
        import main
        config = SimpleNamespace(analysis_solution='structural_stiffness_verification')
        with patch('Nastran.structure_verification.run_verification', return_value={'status': 'PREPARED'}) as run:
            result = main.run_case_from_config.__wrapped__(config, run_sol144=True)
        self.assertEqual(result['status'], 'PREPARED')
        run.assert_called_once_with(config, run_requested=True)

    def test_approved_config_uses_geometry_and_self_weight(self):
        config = ProjectConfig.from_json('project_config_structure_stiffness_verification.json')
        validate_case(config)
        self.assertFalse(config.active_mass_case)
        self.assertEqual(config.mass_cases, {})
        self.assertEqual(config.eigrl_nd, 50)
        config.wing_spar_cap_stiffness_factor = 8.
        with self.assertRaisesRegex(ValueError, 'empirical'):
            validate_case(config)

    def test_geometry_failure_stops_native_stages_and_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'frozen.bdf'
            source.write_text('immutable source')
            expected = {source: (source.stat().st_size, source.stat().st_mtime_ns)}
            config_path = root / 'config.json'
            config_path.write_text('{}')
            config = SimpleNamespace(output_dir_path=root / 'result', config_path=config_path,
                                     structure_stiffness_verification={})
            prepared = {'status': 'SECTION_GEOMETRY_INFEASIBLE',
                'sections': [{'width_m': .2, 'thickness_m': .04}],
                'geometry_audit': [{'element_id': 12, 'status': 'SECTION_GEOMETRY_INFEASIBLE'}],
                'masses': {'rebuilt': {'mass_kg': 100., 'cg_m': [0., 0., 0.]}}}
            with patch('Nastran.structure_verification.validate_case'), \
                 patch('Nastran.structure_verification.protected_inputs', return_value=(root, expected)), \
                 patch('Nastran.structure_sections.prepare_structures', return_value=prepared), \
                 patch('Nastran.structure_native.run_structural_checks') as native, \
                 patch('Nastran.structure_trim.run_rebuilt_trim') as trim:
                summary = run_verification(config, run_requested=True)
            native.assert_not_called()
            trim.assert_not_called()
            self.assertEqual(summary['status'], 'SECTION_GEOMETRY_INFEASIBLE')
            self.assertNotIn('protected_hashes_status', summary)
            directory = Path(summary['directory'])
            self.assertEqual(summary['trim']['status'], 'NOT_RUN')
            self.assertEqual(len(read_result_text(directory / 'static_compliance.csv', encoding='utf-8-sig').splitlines()), 1)
            self.assertEqual((source.stat().st_size, source.stat().st_mtime_ns), expected[source])
            self.assertIn('不生成新的求解数值', read_result_text(directory / 'structure_validation_report.md', encoding='utf-8'))

    def test_protected_source_change_cannot_publish_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'frozen.bdf'
            source.write_text('original')
            expected = {source: (source.stat().st_size, source.stat().st_mtime_ns)}
            config_path = root / 'config.json'
            config_path.write_text('{}')
            config = SimpleNamespace(output_dir_path=root / 'result', config_path=config_path,
                                     structure_stiffness_verification={})

            def accidental_change(*args):
                source.write_text('changed')
                return {'status': 'SECTION_GEOMETRY_INFEASIBLE'}

            with patch('Nastran.structure_verification.validate_case'), \
                 patch('Nastran.structure_verification.protected_inputs', return_value=(root, expected)), \
                 patch('Nastran.structure_sections.prepare_structures', side_effect=accidental_change):
                with self.assertRaisesRegex(RuntimeError, 'protected'):
                    run_verification(config, run_requested=True)
            latest = json.loads(read_result_text(root / 'result' / 'results_analysis' / 'analysis_summary.json', encoding='utf-8'))
            self.assertEqual(latest['status'], 'FAIL')
            self.assertIn('protected', latest['error'])

    def test_output_cannot_overlap_historical_results(self):
        root = Path.cwd()
        config = SimpleNamespace(base_dir=root, output_dir_path=root / 'output' / 'MA37_analysis',
                                 structure_stiffness_verification={})
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            protected_inputs(config)


if __name__ == '__main__':
    unittest.main()
