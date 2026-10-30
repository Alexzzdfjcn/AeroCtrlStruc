from __future__ import annotations

import argparse
from pathlib import Path

from config import ProjectConfig
from interpreter import ensure_project_interpreter
from main import run_case_from_config
from Nastran.output_layout import finish_results, write_table


# MODIFY HERE: list the case config files for each deformed-wing model.
DEFAULT_CASE_CONFIGS = [
    Path("project_config.json"),
]


# MODIFY HERE: optionally override case-specific fields without editing each JSON.
# Example:
# CASE_OVERRIDES = {
#     "project_config.json": {
#         "input_dat": "data/wing_case_02/wing_case_02.dat",
#         "output_dir": "output/wing_case_02",
#     }
# }
CASE_OVERRIDES: dict[str, dict[str, object]] = {}


def _load_overridden_config(config_path: Path) -> ProjectConfig:
    config = ProjectConfig.from_json(config_path)
    overrides = CASE_OVERRIDES.get(config_path.name, {})
    if overrides:
        payload = config.to_dict()
        payload.update(overrides)
        config = ProjectConfig.from_dict(payload, config_path=config_path)
    return config


def run_batch(case_config_paths: list[str | Path], summary_path: str | Path | None = None) -> Path:
    results: list[dict[str, str]] = []

    for case_path_like in case_config_paths:
        case_path = Path(case_path_like)
        try:
            config = _load_overridden_config(case_path)
            run_case_from_config(config)
            results.append(
                {
                    "config": str(case_path.resolve()),
                    "case_name": config.resolved_case_name,
                    "output_dir": str(config.output_dir_path),
                    "status": "success",
                    "message": "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "config": str(case_path.resolve()),
                    "case_name": case_path.stem,
                    "output_dir": "",
                    "status": "failed",
                    "message": str(exc),
                }
            )

    summary_target = Path(summary_path) if summary_path is not None else Path("output") / "batch_summary.csv"
    root = summary_target.parent
    summary_target = write_table(summary_target, results,
        ["config", "case_name", "output_dir", "status", "message"])
    finish_results(root, {'status': 'FAIL' if any(r['status'] == 'failed' for r in results)
                         else 'PREPARED_NOT_RUN'}, files=[summary_target])
    return summary_target


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a batch of Tecplot-to-Nastran preprocessing cases.")
    parser.add_argument(
        "--configs",
        nargs="*",
        default=[str(path) for path in DEFAULT_CASE_CONFIGS],
        help="Case config files to run. Defaults to DEFAULT_CASE_CONFIGS in this script.",
    )
    parser.add_argument(
        "--summary",
        type=str,
        default=None,
        help="Optional batch summary CSV output path.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary_path = run_batch(args.configs, args.summary)
    print(f"Batch summary: {summary_path.resolve()}")


if __name__ == "__main__":
    ensure_project_interpreter(__file__)
    main()
