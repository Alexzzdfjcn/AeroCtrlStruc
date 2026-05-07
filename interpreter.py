from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_PYTHON = Path(r"D:\anaconda3\envs\pyNastran\python.exe")


def project_python_path() -> Path:
    return PROJECT_PYTHON


def using_project_python() -> bool:
    try:
        current = Path(sys.executable).resolve()
    except OSError:
        current = Path(sys.executable)
    try:
        target = PROJECT_PYTHON.resolve()
    except OSError:
        target = PROJECT_PYTHON
    return str(current).casefold() == str(target).casefold()


def ensure_project_interpreter(script_path: str | Path, argv: list[str] | None = None) -> None:
    if using_project_python():
        return
    if not PROJECT_PYTHON.exists():
        raise FileNotFoundError(f"Required project interpreter was not found: {PROJECT_PYTHON}")
    script = Path(script_path).resolve()
    args = list(sys.argv[1:] if argv is None else argv)
    completed = subprocess.run([str(PROJECT_PYTHON), str(script), *args], check=False)
    raise SystemExit(completed.returncode)
