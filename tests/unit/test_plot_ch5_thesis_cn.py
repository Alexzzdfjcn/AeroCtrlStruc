"""Offline CLI and read-only rendering tests for DOE_Calcu_process/plot_ch5_thesis_cn.py."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from DOE_Calcu_process import plot_ch5_thesis_cn as mod


class TestPlotCh5ThesisCn(unittest.TestCase):
    def test_parser_defaults_and_only_choices(self):
        args = mod.build_parser().parse_args([])
        self.assertEqual(args.dpi, 300)
        self.assertIsNone(args.only)
        self.assertEqual(set(mod.PLOTTERS), {"5-01", "5-02", "5-03", "5-04", "5-05", "5-06", "5-07", "5-08", "5-09", "5-10"})
        args_sub = mod.build_parser().parse_args(["--only", "5-01", "5-08", "--dpi", "150"])
        self.assertEqual(args_sub.only, ["5-01", "5-08"])
        self.assertEqual(args_sub.dpi, 150)

    def test_render_subset_to_temp_dir_without_subprocesses(self):
        if not (mod.CH5_V2_ROOT / "m6_synthesis/results_analysis/D6_reconciled_final_schedule.json").is_file():
            self.skipTest("Ch5 v2 D6 native outputs unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch("subprocess.run") as subproc:
                rc = mod.main(["--out-dir", str(out), "--dpi", "100", "--only", "5-01", "5-05"])
            self.assertEqual(rc, 0)
            subproc.assert_not_called()
            manifest = json.loads((out / "ch5_cn_figures_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["count"], 2)
            for item in manifest["figures"]:
                self.assertGreater(item["png_kb"], 1.0)
                self.assertTrue(Path(item["png"]).read_bytes().startswith(b"\x89PNG"))
                self.assertTrue(Path(item["pdf"]).read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
