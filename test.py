from __future__ import annotations

from interpreter import ensure_project_interpreter
from main import main as run_main


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    run_main()
