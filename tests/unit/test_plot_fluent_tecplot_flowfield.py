"""Offline unit tests for DOE_Calcu_process/plot_fluent_tecplot_flowfield.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from DOE_Calcu_process import plot_fluent_tecplot_flowfield as mod


def _write_minimal_surface_dat(path: Path) -> None:
    content = """TITLE = "mock"
VARIABLES = "X" "Y" "Z" "Pressure"
ZONE T="fuslage"
 Nodes=4, Elements=2, ZONETYPE=FETriangle
 DATAPACKING=BLOCK
 VARLOCATION=([4]=CELLCENTERED)
 DT=(DOUBLE DOUBLE DOUBLE DOUBLE )
 0.0 0.030 0.015 0.015
 0.0 0.0 -0.0075 0.0075
 -0.0012 0.0035 0.0 0.0
 26000.0 40000.0
 1 2 3
 1 3 4
"""
    path.write_text(content, encoding="utf-8")


def _write_minimal_journal(path: Path, mach: float = 0.6, pressure: float = 35601.0, temp: float = 236.15) -> None:
    content = (
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Gauge Pressure)" \'("{pressure:g}" . 0))\n'
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Mach Number)" \'("{mach:g}" . 0))\n'
        f'(cx-gui-do cx-set-expression-entry "Pressure Far-Field*ExpressionEntry1(Temperature)" \'("{temp:g}" . 0))\n'
    )
    path.write_text(content, encoding="utf-8")


class TestPlotFluentTecplotFlowfield(unittest.TestCase):
    def test_flow_reference_and_dynamic_pressure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "case_002_Ma0.6_AoA5"
            cdir.mkdir()
            _write_minimal_journal(cdir / "case_002.jou", mach=0.6, pressure=35601.0, temp=236.15)
            ref = mod.parse_flow_reference(cdir)
            self.assertAlmostEqual(ref.mach, 0.6, places=9)
            self.assertAlmostEqual(ref.pressure_pa, 35601.0, places=6)
            self.assertAlmostEqual(ref.temperature_k, 236.15, places=6)
            self.assertAlmostEqual(ref.aoa_deg, 5.0, places=6)
            self.assertAlmostEqual(ref.dynamic_pressure_pa, 8971.452, places=6)

    def test_adaptive_cp_and_mach_ranges(self) -> None:
        ref = mod.FlowReference(mach=0.6, pressure_pa=35601.0, temperature_k=236.15, aoa_deg=15.0)
        q = ref.dynamic_pressure_pa
        cp_samples = np.linspace(-1.75, 0.48, 1000)
        pressures = ref.pressure_pa + cp_samples * q
        cp_rng = mod.compute_adaptive_cp_range(pressures, ref)
        self.assertLessEqual(cp_rng.vmin, -1.7)
        self.assertGreaterEqual(cp_rng.vmax, 0.45)
        self.assertGreaterEqual(len(cp_rng.levels), 5)
        self.assertLessEqual(len(cp_rng.levels), 12)

        ma_samples = np.linspace(0.01, 0.875, 1000)
        ma_rng = mod.compute_adaptive_mach_range(ma_samples, ref.mach)
        self.assertEqual(ma_rng.vmin, 0.0)
        self.assertGreaterEqual(ma_rng.vmax, 0.85)
        self.assertEqual(ma_rng.levels[0], 0.0)
        self.assertEqual(ma_rng.levels[-1], ma_rng.vmax)

    def test_slice_geometry_and_layout_center_full(self) -> None:
        bounds = mod.GeometryBounds(0.0, 0.030, -0.0075, 0.0075, -0.0012, 0.0035)
        ref = mod.FlowReference(0.6, 35601.0, 236.15, 0.0)
        cp_rng = mod.AdaptiveRange(-0.5, 0.5, 0.2, (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5), -1.0, 1.0, -0.4, 0.4)
        ma_rng = mod.AdaptiveRange(0.0, 0.75, 0.15, (0.0, 0.15, 0.3, 0.45, 0.6, 0.75), 0.0, 0.73, 0.05, 0.70)
        view = mod.ViewConfig()
        layout = mod.render_tecplot_layout_body(
            Path("C:/mock/3.cas"),
            Path("C:/mock/3.dat"),
            ref,
            bounds,
            cp_rng,
            ma_rng,
            view,
            slice_origin_mode="center_full",
        )
        self.assertIn("#!MC 1410", layout)
        self.assertIn("ColorMapName = 'Small Rainbow'", layout)
        self.assertIn("ShowGroup = Yes", layout)
        self.assertIn("FloodColoring = Group1", layout)
        self.assertIn("FloodColoring = Group2", layout)
        self.assertIn("Include = Yes", layout)
        self.assertNotIn("NumberFormat", layout)
        # Ensure axial slice Y center is strictly positive (far wing side Y >= 0)
        geom = mod.compute_slice_geometry(bounds, view.x_slice_fractions)
        self.assertEqual(geom["axial_box_yz"]["y_min"], 0.0)
        self.assertGreater(geom["axial_box_yz"]["y_max"], bounds.half_span_y)

    def test_dry_run_end_to_end_and_triptych_composer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cond_dir = root / "conditions"
            out_dir = root / "output_flow"
            for cname, aoa in (("case_001_Ma0.6_AoA0", 0), ("case_002_Ma0.6_AoA5", 5)):
                cdir = cond_dir / cname
                cdir.mkdir(parents=True)
                (cdir / "3.cas").write_bytes(b"mock-cas")
                (cdir / "3.dat").write_bytes(b"mock-dat")
                _write_minimal_journal(cdir / f"{cname}.jou")
                _write_minimal_surface_dat(cdir / f"{cname}.dat")

            rc = mod.main(
                [
                    "--conditions-dir",
                    str(cond_dir),
                    "--output-dir",
                    str(out_dir),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "任务说明.txt").is_file())
            self.assertTrue((out_dir / "results_analysis" / "文件说明.txt").is_file())
            summary = json.loads((out_dir / "results_analysis" / "analysis_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "DRY_RUN")
            self.assertEqual(len(summary["cases"]), 2)
            for rec in summary["cases"]:
                self.assertTrue(Path(rec["layout_file"]).is_file())
                self.assertTrue(Path(rec["render_macro"]).is_file())

            # Test triptych composition using two synthetic PNG panels
            p1 = out_dir / "results_analysis" / "case_001_Ma0.6_AoA0.png"
            p2 = out_dir / "results_analysis" / "case_002_Ma0.6_AoA5.png"
            Image.new("RGB", (600, 400), (240, 240, 240)).save(p1)
            Image.new("RGB", (600, 400), (230, 230, 230)).save(p2)
            rc2 = mod.main(
                [
                    "--conditions-dir",
                    str(cond_dir),
                    "--output-dir",
                    str(out_dir),
                    "--compose-only",
                ]
            )
            self.assertEqual(rc2, 0)
            comp = out_dir / "results_analysis" / "fig_ma0p6_aoa0_5_15_comparison.png"
            self.assertTrue(comp.is_file())
            with Image.open(comp) as im:
                self.assertGreater(im.size[0], im.size[1])


if __name__ == "__main__":
    unittest.main()
