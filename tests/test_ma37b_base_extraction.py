import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"DOE_Calcu_process"))
import ma37b_base_workflow as workflow


class BaseExtractionReplacementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.output = root/"coefficients.xlsx"
        self.output.write_bytes(b"previous output")
        self.source = root/"conditions.xlsx"
        self.source.write_bytes(b"source conditions")
        self.sheets = [dict(name="Sheet1", headers=["CL"], rows=[[0.2]])]
        self.summary = self.output.with_name("extraction_summary.json")
        self.summary.write_text(json.dumps(dict(stage=workflow.STAGE,
            state="EXTRACTED", output=str(self.output))), encoding="utf-8")
        self.addCleanup(patch.stopall)
        patch.object(workflow, "book_matches", return_value=False).start()

    def save(self, replace_managed=True):
        workflow.write_extraction_book(self.output, self.sheets,
            (self.source,), replace_managed)

    @staticmethod
    def export(output, sheets, sources, template=None):
        Path(output).write_bytes(b"validated new output")

    def test_managed_output_can_be_replaced_after_validation(self):
        with patch.object(workflow, "write_book", side_effect=self.export):
            self.save()
        self.assertEqual(self.output.read_bytes(), b"validated new output")

    def test_default_still_refuses_different_existing_output(self):
        with patch("extract_max37b_delta_coefficients.book_matches", return_value=False):
            with self.assertRaises(FileExistsError):
                self.save(replace_managed=False)
        self.assertEqual(self.output.read_bytes(), b"previous output")

    def test_unmanaged_output_is_not_overwritten(self):
        self.summary.unlink()
        with patch.object(workflow, "write_book") as export:
            with self.assertRaises(FileExistsError):
                self.save()
            export.assert_not_called()
        self.assertEqual(self.output.read_bytes(), b"previous output")

    def test_other_flow_record_does_not_authorize_replacement(self):
        self.summary.write_text(json.dumps(dict(stage=workflow.STAGE,
            state="EXTRACTED", output=str(self.source))), encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(self.output.read_bytes(), b"previous output")

    def test_export_failure_preserves_previous_output(self):
        with patch.object(workflow, "write_book", side_effect=ValueError("readback failed")):
            with self.assertRaisesRegex(ValueError, "readback failed"):
                self.save()
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertFalse(list(self.output.parent.glob(".ma37b_extract_*")))

    def test_concurrent_edit_is_preserved(self):
        def export(output, sheets, sources, template=None):
            self.export(output, sheets, sources, template)
            self.output.write_bytes(b"concurrent edit")
        with patch.object(workflow, "write_book", side_effect=export):
            with self.assertRaisesRegex(RuntimeError, "发生变化"):
                self.save()
        self.assertEqual(self.output.read_bytes(), b"concurrent edit")

    def test_source_file_is_protected(self):
        self.source = self.output
        with self.assertRaisesRegex(ValueError, "不能覆盖原始输入"):
            self.save()
        self.assertEqual(self.output.read_bytes(), b"previous output")

    def test_same_content_is_reused_without_replacing_file(self):
        before = self.output.stat().st_mtime_ns
        with patch.object(workflow, "book_matches", return_value=True), \
                patch("extract_max37b_delta_coefficients.book_matches", return_value=True):
            self.save()
        self.assertEqual(self.output.read_bytes(), b"previous output")
        self.assertEqual(self.output.stat().st_mtime_ns, before)

    def test_extract_cli_passes_replacement_option(self):
        with patch.object(workflow, "extract") as extract:
            status = workflow.main(["extract", "--root", str(self.output.parent), "--replace-managed"])
        self.assertEqual(status, 0)
        extract.assert_called_once_with(self.output.parent.resolve(), True)

    def test_generated_extraction_launcher_enables_replacement(self):
        workflow.write_launchers(self.output.parent)
        launcher = (self.output.parent/"run_extract_coef.bat").read_text(encoding="utf-8")
        self.assertIn('extract --root "%~dp0." --replace-managed', launcher)


if __name__ == "__main__":
    unittest.main()
