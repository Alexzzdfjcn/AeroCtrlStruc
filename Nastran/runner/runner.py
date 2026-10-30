"""Run MSC Nastran and collect solver outputs for a generated structural deck."""

from __future__ import annotations

from Nastran.output_layout import copy_result, open_result, result_exists, result_is_file, unlink_result

import shutil
import subprocess
import time
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import ProjectConfig


RESULT_SUFFIXES = {'.asm', '.f04', '.f06', '.log', '.master', '.msg', '.op2', '.pch', '.plt', '.xdb'}


@contextmanager
def _solver_output_lock(directory: Path, stem: str):
    lock = directory / f'.{stem}.run.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f'Another run owns {lock}; concurrent solver output is not allowed.') from exc
    try:
        with os.fdopen(fd, 'w') as file:
            file.write(str(os.getpid()))
        yield
    finally:
        unlink_result(lock, missing_ok=True)


def _clear_solver_outputs(directory: Path, stem: str, *, include_previous: bool) -> None:
    root = directory.resolve()
    for path in directory.iterdir():
        matches = path.stem == stem
        if not matches or path.suffix.lower() not in RESULT_SUFFIXES or not result_is_file(path):
            continue
        if path.resolve().parent != root or path.is_symlink():
            raise RuntimeError(f'Refusing to remove output outside the solver directory: {path}')
        try:
            unlink_result(path)
        except PermissionError as exc:
            raise RuntimeError(f'Cannot replace solver output {path}; close it in the GUI first.') from exc


@dataclass
class RunResult:
    """Metadata for one Nastran execution."""

    bdf_path: Path
    run_dir: Path
    returncode: int
    timed_out: bool
    has_fatal: bool
    stdout: str
    stderr: str
    elapsed_seconds: float
    output_files: dict[str, Path] = field(default_factory=dict)


def run_nastran(
    bdf_dir: str | Path,
    config: ProjectConfig,
    *,
    bdf_filename: str = "main_sol144.bdf",
) -> RunResult:
    directory = Path(bdf_dir)
    if not result_is_file(directory / bdf_filename):
        raise FileNotFoundError(f'BDF file not found: {directory / bdf_filename}')
    with _solver_output_lock(directory, Path(bdf_filename).stem):
        return _run_nastran(directory, config, bdf_filename=bdf_filename)


def _run_nastran(
    bdf_dir: str | Path,
    config: ProjectConfig,
    *,
    bdf_filename: str = "main_sol144.bdf",
) -> RunResult:
    """Run Nastran in ``bdf_dir`` and collect solver outputs."""

    bdf_dir = Path(bdf_dir)
    bdf_path = bdf_dir / bdf_filename
    if not result_exists(bdf_path):
        raise FileNotFoundError(
            f"BDF file not found: {bdf_path}\n"
            "Run `python main.py` first to generate the solver deck."
        )

    executable = config.nastran_executable
    if not shutil.which(executable):
        raise FileNotFoundError(
            f"Nastran executable not found: {executable}\n"
            "Set `nastran_executable` to a valid command or absolute path."
        )

    config.nastran_run_mode = 'in_place'
    run_dir = bdf_dir
    cmd_args = list(config.nastran_command_args)
    run_stem = bdf_path.stem
    if any(arg.lower().startswith('out=') for arg in cmd_args):
        raise ValueError('nastran_command_args must not override the managed out= filename.')
    cmd = [executable, bdf_filename, f"out={run_stem}"] + cmd_args

    timed_out = False
    start_time = time.perf_counter()
    try:
        _clear_solver_outputs(
            bdf_dir, run_stem,
            include_previous=config.nastran_cleanup_previous_results and config.nastran_run_mode == 'in_place'
            and config.aerodynamic_source != 'caero_dlm',
        )
        proc = subprocess.run(
            cmd,
            cwd=str(bdf_dir),
            timeout=config.nastran_timeout_seconds,
            capture_output=True,
            text=True,
            errors="replace",
        )
        returncode = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        elapsed = time.perf_counter() - start_time
        raise TimeoutError(
            f"Nastran timed out after {config.nastran_timeout_seconds}s.\n"
            f"BDF: {bdf_path}\n"
            f"Elapsed: {elapsed:.0f}s"
        ) from exc

    elapsed = time.perf_counter() - start_time

    output_files: dict[str, Path] = {}
    skip_dirs = {"diagnostics", config.nastran_output_subdir}
    tracked_suffixes = {
        ".asm",
        ".f04",
        ".f06",
        ".log",
        ".master",
        ".msg",
        ".op2",
        ".pch",
        ".plt",
        ".xdb",
    }

    for item in sorted(bdf_dir.iterdir()):
        if item.name in skip_dirs or item.is_dir():
            continue
        suffix = item.suffix.lower()
        if suffix == ".bdf":
            continue
        if item.stem != run_stem or suffix not in tracked_suffixes:
            continue
        if config.nastran_run_mode == "snapshot":
            dest = run_dir / item.name
            copy_result(str(item), str(dest))
            output_files[suffix.lstrip(".")] = dest
        else:
            output_files[suffix.lstrip(".")] = item

    f06_path = output_files.get("f06", run_dir / f"{run_stem}.f06")
    if not result_exists(f06_path):
        raise RuntimeError(
            f"Expected f06 output was not generated: {f06_path}\n"
            f"Return code: {returncode}\n"
            f"--- stdout (last 2000 chars) ---\n"
            f"{stdout[-2000:] if stdout else '(empty)'}\n"
            f"--- stderr (last 2000 chars) ---\n"
            f"{stderr[-2000:] if stderr else '(empty)'}"
        )

    fatal_lines: list[str] = []
    completed_normally = False
    try:
        with open_result(f06_path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                upper_line = line.upper()
                if "FATAL" in upper_line:
                    fatal_lines.append(line.rstrip())
                if "END OF JOB" in upper_line:
                    completed_normally = True
    except OSError:
        pass

    has_fatal = bool(fatal_lines)
    if has_fatal:
        preview = "\n".join(fatal_lines[:20])
        raise RuntimeError(
            f"Nastran completed but f06 contains {len(fatal_lines)} fatal line(s):\n"
            f"{preview}"
        )
    if not completed_normally:
        raise RuntimeError(
            "Nastran did not complete normally: f06 does not contain 'END OF JOB'.\n"
            f"F06: {f06_path}\n"
            f"Return code: {returncode}\n"
            f"--- stdout (last 2000 chars) ---\n"
            f"{stdout[-2000:] if stdout else '(empty)'}\n"
            f"--- stderr (last 2000 chars) ---\n"
            f"{stderr[-2000:] if stderr else '(empty)'}"
        )

    return RunResult(
        bdf_path=bdf_path,
        run_dir=run_dir,
        returncode=returncode,
        timed_out=timed_out,
        has_fatal=has_fatal,
        stdout=stdout,
        stderr=stderr,
        elapsed_seconds=elapsed,
        output_files=output_files,
    )
