from __future__ import annotations

import subprocess
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from config import MaterialProperties, ProjectConfig
from Nastran.runner import run_nastran


TEST_TMP_ROOT = Path("output/_tmp_runner_tests")


def _config(output_dir: str) -> ProjectConfig:
    return ProjectConfig(
        input_dat="dummy.dat",
        output_dir=output_dir,
        unit_system="SI",
        reference_point=(0.0, 0.0, 0.0),
        p_inf=0.0,
        rho_inf=1.0,
        v_inf=1.0,
        q_inf=100.0,
        use_cp=False,
        structural_grid_id_offset=1,
        aero_grid_id_offset=1000,
        structural_element_id_offset=1,
        aero_element_id_offset=2000,
        component_pid_map={},
        component_cmpid_map={},
        component_thickness_map={},
        material_properties=MaterialProperties(),
        case_name="runner_test",
        bdf_field_format="small",
        coordinate_scale=1.0,
        component_name_map={"zone": "body"},
    )


def _output_stem(cmd: list[str]) -> str:
    out_arg = next((arg for arg in cmd[2:] if arg.lower().startswith("out=")), None)
    return out_arg.split("=", 1)[1] if out_arg else Path(cmd[1]).stem


def _write_solver_outputs(cwd: Path, cmd: list[str]) -> None:
    stem = _output_stem(cmd)
    (cwd / f"{stem}.f06").write_text("MSC Nastran test output\n* * * END OF JOB * * *\n", encoding="utf-8")
    (cwd / f"{stem}.log").write_text("solver log\n", encoding="utf-8")
    (cwd / f"{stem}.op2").write_bytes(b"op2")


@contextmanager
def _workspace_temp_dir(prefix: str):
    TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    temp_dir = TEST_TMP_ROOT / f"{prefix}{uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield temp_dir
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


class RunnerTest(unittest.TestCase):
    def test_run_nastran_in_place_keeps_outputs_and_does_not_add_sdirectory(self) -> None:
        with _workspace_temp_dir("runner_in_place_") as bdf_dir:
            (bdf_dir / "main_sol144.bdf").write_text("SOL 144\nCEND\nBEGIN BULK\nENDDATA\n", encoding="utf-8")
            config = _config(str(bdf_dir))
            config.nastran_run_mode = "in_place"
            config.nastran_command_args = []
            config.validate()

            captured_cmd: list[str] = []

            def _fake_run(cmd, **kwargs):
                captured_cmd.extend(cmd)
                _write_solver_outputs(Path(kwargs["cwd"]), cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch("Nastran.runner.runner.shutil.which", return_value="nastran"),
                patch("Nastran.runner.runner.subprocess.run", side_effect=_fake_run),
            ):
                result = run_nastran(bdf_dir, config)

            self.assertEqual(bdf_dir, result.run_dir)
            self.assertFalse((bdf_dir / config.nastran_output_subdir).exists())
            self.assertTrue(result.output_files["f06"].name.startswith("main_sol144_run_"))
            self.assertTrue(result.output_files["log"].name.startswith("main_sol144_run_"))
            self.assertTrue(any(arg.lower().startswith("out=main_sol144_run_") for arg in captured_cmd))
            self.assertTrue(all(not arg.lower().startswith("sdirectory=") for arg in captured_cmd))
            self.assertTrue(all(not arg.lower().startswith("sdir=") for arg in captured_cmd))

    def test_run_nastran_snapshot_preserves_legacy_copy_behavior(self) -> None:
        with _workspace_temp_dir("runner_snapshot_") as bdf_dir:
            (bdf_dir / "main_sol144.bdf").write_text("SOL 144\nCEND\nBEGIN BULK\nENDDATA\n", encoding="utf-8")
            config = _config(str(bdf_dir))
            config.nastran_run_mode = "snapshot"
            config.nastran_command_args = ["sdirectory=D:/SCRATCH"]
            config.validate()

            captured_cmd: list[str] = []

            def _fake_run(cmd, **kwargs):
                captured_cmd.extend(cmd)
                _write_solver_outputs(Path(kwargs["cwd"]), cmd)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch("Nastran.runner.runner.shutil.which", return_value="nastran"),
                patch("Nastran.runner.runner.subprocess.run", side_effect=_fake_run),
            ):
                result = run_nastran(bdf_dir, config)

            self.assertEqual(bdf_dir / config.nastran_output_subdir, result.run_dir.parent)
            self.assertTrue(result.run_dir.exists())
            self.assertTrue(result.output_files["f06"].name.startswith("main_sol144_run_"))
            self.assertTrue(result.output_files["op2"].name.startswith("main_sol144_run_"))
            self.assertIn("sdirectory=D:/SCRATCH", captured_cmd)

    def test_config_rejects_invalid_nastran_run_mode(self) -> None:
        config = _config("output/test_case")
        config.nastran_run_mode = "bad_mode"
        with self.assertRaisesRegex(ValueError, "nastran_run_mode must be either 'in_place' or 'snapshot'."):
            config.validate()

    def test_run_nastran_rejects_incomplete_f06_even_with_zero_return_code(self) -> None:
        with _workspace_temp_dir("runner_incomplete_") as bdf_dir:
            (bdf_dir / "main_sol144.bdf").write_text("SOL 144\nCEND\nBEGIN BULK\nENDDATA\n", encoding="utf-8")
            config = _config(str(bdf_dir))
            config.validate()

            def _fake_run(cmd, **kwargs):
                cwd = Path(kwargs["cwd"])
                (cwd / f"{_output_stem(cmd)}.f06").write_text(
                    "MAIN: Exception access violation\n",
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            with (
                patch("Nastran.runner.runner.shutil.which", return_value="nastran"),
                patch("Nastran.runner.runner.subprocess.run", side_effect=_fake_run),
            ):
                with self.assertRaisesRegex(RuntimeError, "does not contain 'END OF JOB'"):
                    run_nastran(bdf_dir, config)
