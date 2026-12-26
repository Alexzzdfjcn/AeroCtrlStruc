"""Offline unit tests for DOE_Calcu_process/plot_fluent_origin_y0_cp.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from DOE_Calcu_process import plot_fluent_origin_y0_cp as mod


def _write_symmetric_fuselage_dat(path: Path, p_top: float = 31000.0, p_bot: float = 39000.0) -> None:
    """Create a closed symmetric fuselage prism crossing y=0 with a vertical aft base wall at x=1.0."""
    # 7 vertices:
    # 0: nose (0.0, 0.0, 0.0) on y=0
    # 1, 2: mid-top straddling y=0 at x=0.5, y=-0.1/+0.1, z=+0.1
    # 3, 4: mid-bot straddling y=0 at x=0.5, y=-0.1/+0.1, z=-0.1
    # 5: tail-top on y=0 (1.0, 0.0, 0.1)
    # 6: tail-bot on y=0 (1.0, 0.0, -0.1)
    # 7, 8: tail side corners (1.0, -0.1, 0.0), (1.0, +0.1, 0.0) for base wall
    xs = [0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]
    ys = [0.0, -0.1, 0.1, -0.1, 0.1, 0.0, 0.0, -0.1, 0.1]
    zs = [0.0, 0.1, 0.1, -0.1, -0.1, 0.1, -0.1, 0.0, 0.0]

    # Triangles (1-based for Tecplot):
    # Upper straddling nose & aft: (1,2,3), (2,6,3)
    # Lower straddling nose & aft: (1,5,4), (4,5,7)
    # Vertical aft base wall at x=1.0: (6,8,7), (6,7,9) -> should be excluded!
    tris = [
        (1, 2, 3),
        (2, 6, 3),
        (1, 5, 4),
        (4, 5, 7),
        (6, 8, 7),
        (6, 7, 9),
    ]
    p_stag = 44500.0
    p_base = 34000.0
    cell_p = [p_stag, p_top, p_stag, p_bot, p_base, p_base]

    lines = [
        'TITLE = "synthetic_fuselage"',
        'VARIABLES = "X" "Y" "Z" "Pressure"',
        f'ZONE T="fuslage"',
        f" Nodes={len(xs)}, Elements={len(tris)}, ZONETYPE=FETriangle",
        " DATAPACKING=BLOCK",
        " VARLOCATION=([4]=CELLCENTERED)",
        " DT=(DOUBLE DOUBLE DOUBLE DOUBLE )",
        " " + " ".join(f"{v:.8f}" for v in xs),
        " " + " ".join(f"{v:.8f}" for v in ys),
        " " + " ".join(f"{v:.8f}" for v in zs),
        " " + " ".join(f"{v:.4f}" for v in cell_p),
    ]
    for a, b, c in tris:
        lines.append(f" {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_journal(path: Path, mach: float = 0.6, pressure: float = 35601.0, temp: float = 236.15) -> None:
    content = (
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Gauge Pressure)" \'("{pressure:g}" . 0))\n'
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Mach Number)" \'("{mach:g}" . 0))\n'
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Temperature)" \'("{temp:g}" . 0))\n'
    )
    path.write_text(content, encoding="utf-8")


class TestPlotFluentOriginY0Cp(unittest.TestCase):
    def test_plane_intersection_upper_lower_split_and_base_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dat = Path(td) / "fus.dat"
            _write_symmetric_fuselage_dat(dat, p_top=30000.0, p_bot=40000.0)
            ref = mod.FlowReference(mach=0.6, pressure_pa=35601.0, temperature_k=236.15, aoa_deg=5.0)
            prof = mod.extract_y_plane_cp_profile("case_002_Ma0.6_AoA5", dat, ref)

            self.assertAlmostEqual(prof.x_nose, 0.0, places=7)
            self.assertAlmostEqual(prof.x_tail, 1.0, places=7)
            self.assertAlmostEqual(prof.upper.x_over_l[0], 0.0, places=7)
            self.assertAlmostEqual(prof.upper.x_over_l[-1], 1.0, places=7)
            self.assertAlmostEqual(prof.lower.x_over_l[0], 0.0, places=7)
            self.assertAlmostEqual(prof.lower.x_over_l[-1], 1.0, places=7)
            # Upper branch z > 0 inside body, Lower branch z < 0 inside body
            self.assertGreater(prof.upper.z_raw.mean(), prof.lower.z_raw.mean())
            # Both branches share identical leading-edge Cp at x/L = 0
            self.assertAlmostEqual(float(prof.upper.cp[0]), float(prof.lower.cp[0]), places=9)
            # Aft upper Cp < aft lower Cp since p_top < p_bot
            self.assertLess(float(prof.upper.cp[-1]), float(prof.lower.cp[-1]))

    def test_extract_only_cli_outputs_csv_and_docs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cond_dir = root / "conditions"
            out_dir = root / "out_cp"
            for cname, p_top in (("case_001_Ma0.6_AoA0", 32000.0), ("case_003_Ma0.6_AoA15", 28000.0)):
                cdir = cond_dir / cname
                cdir.mkdir(parents=True)
                _write_journal(cdir / f"{cname}.jou")
                _write_symmetric_fuselage_dat(cdir / f"{cname}.dat", p_top=p_top, p_bot=39500.0)

            rc = mod.main(
                [
                    "--conditions-dir",
                    str(cond_dir),
                    "--output-dir",
                    str(out_dir),
                    "--extract-only",
                ]
            )
            self.assertEqual(rc, 0)
            res_dir = out_dir / "results_analysis"
            self.assertTrue((out_dir / "任务说明.txt").is_file())
            self.assertTrue((res_dir / "文件说明.txt").is_file())
            self.assertTrue((res_dir / "y0_cp_profiles_tidy.csv").is_file())
            self.assertTrue((res_dir / "y0_cp_profiles_wide.csv").is_file())
            summary = json.loads((res_dir / "analysis_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "EXTRACT_ONLY")
            self.assertEqual(len(summary["cases"]), 2)

            y_bot, y_top, step = mod.compute_common_y_axis(
                mod.discover_and_extract_profiles(cond_dir)
            )
            self.assertGreater(y_bot, y_top)
            self.assertEqual(step, 0.2)


if __name__ == "__main__":
    unittest.main()
