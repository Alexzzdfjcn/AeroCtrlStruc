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
            (bdf_dir/'main_sol144_run_history.f06').write_text('history',encoding='utf-8')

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
            self.assertEqual(result.output_files["f06"].name, "main_sol144.f06")
            self.assertEqual(result.output_files["log"].name, "main_sol144.log")
            self.assertIn("out=main_sol144", captured_cmd)
            self.assertTrue((bdf_dir/'main_sol144_run_history.f06').exists())
            self.assertTrue(all(not arg.lower().startswith("sdirectory=") for arg in captured_cmd))
            self.assertTrue(all(not arg.lower().startswith("sdir=") for arg in captured_cmd))

    def test_snapshot_is_compatible_with_fixed_in_place_outputs(self) -> None:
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

            self.assertEqual(bdf_dir, result.run_dir)
            self.assertFalse((bdf_dir/config.nastran_output_subdir).exists())
            self.assertTrue(result.run_dir.exists())
            self.assertEqual(result.output_files["f06"].name, "main_sol144.f06")
            self.assertEqual(result.output_files["op2"].name, "main_sol144.op2")
            self.assertIn("sdirectory=D:/SCRATCH", captured_cmd)

    def test_config_rejects_invalid_nastran_run_mode(self) -> None:
        config = _config("output/test_case")
        config.nastran_run_mode = "bad_mode"
        with self.assertRaisesRegex(ValueError, "nastran_run_mode must be either 'in_place' or 'snapshot'."):
            config.validate()

    def test_stale_results_cannot_make_failed_run_pass(self) -> None:
        with _workspace_temp_dir("runner_stale_") as directory:
            (directory / "main_sol103.bdf").write_text("SOL 103\n", encoding="utf-8")
            (directory / "main_sol103.f06").write_text("END OF JOB\n", encoding="utf-8")
            (directory / "main_sol103.op2").write_bytes(b"old result")
            (directory / "main_sol103_run_old.f06").write_text("old", encoding="utf-8")
            (directory / "other.f06").write_text("unrelated", encoding="utf-8")
            config = _config(str(directory))
            config.nastran_run_mode = "in_place"
            config.nastran_cleanup_previous_results = True
            with (
                patch("Nastran.runner.runner.shutil.which", return_value="nastran"),
                patch("Nastran.runner.runner.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "", "")),
            ):
                with self.assertRaisesRegex(RuntimeError, "not generated"):
                    run_nastran(directory, config, bdf_filename="main_sol103.bdf")
            self.assertFalse((directory / "main_sol103.op2").exists())
            self.assertTrue((directory / "main_sol103_run_old.f06").exists())
            self.assertTrue((directory / "other.f06").exists())
            self.assertTrue((directory / "main_sol103.bdf").exists())
            self.assertFalse((directory / ".main_sol103.run.lock").exists())

    def test_same_output_directory_is_locked(self) -> None:
        with _workspace_temp_dir("runner_locked_") as directory:
            (directory / "main_sol103.bdf").write_text("SOL 103\n", encoding="utf-8")
            (directory / ".main_sol103.run.lock").write_text("123", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "concurrent"):
                run_nastran(directory, _config(str(directory)), bdf_filename="main_sol103.bdf")

    def test_preprocessing_failure_does_not_leave_stale_op2(self) -> None:
        from main import run_case_from_config
        with _workspace_temp_dir('preprocessing_failed_') as directory:
            config=_config(str(directory))
            config.sol103_enabled=True
            config.sol144_enabled=False
            config.sol101_enabled=False
            config.nastran_run_mode='in_place'
            (directory/'main_sol103.op2').write_bytes(b'old')
            with patch('main._load_input_datasets',side_effect=ValueError('bad mesh')):
                with self.assertRaisesRegex(ValueError,'bad mesh'):
                    run_case_from_config(config,run_sol144=True)
            self.assertFalse((directory/'main_sol103.op2').exists())
            self.assertFalse((directory/'.model_build.run.lock').exists())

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
