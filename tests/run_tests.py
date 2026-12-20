"""Stratified unittest runner for AeroCtrlStruc Python tests."""

from __future__ import annotations

import argparse
import sys
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"
UNIT_DIR = TESTS_DIR / "unit"
INTEGRATION_DIR = TESTS_DIR / "integration"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AeroCtrlStruc Python unit or integration tests."
    )
    tier = parser.add_mutually_exclusive_group()
    tier.add_argument(
        "--fast",
        action="store_true",
        help="Run pure unit tests under tests/unit (default).",
    )
    tier.add_argument(
        "--integration",
        action="store_true",
        help="Run integration tests under tests/integration.",
    )
    tier.add_argument(
        "--all",
        action="store_true",
        help="Run all tests recursively under tests.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose unittest output (verbosity=2).",
    )
    parser.add_argument(
        "-k",
        dest="patterns",
        action="append",
        default=None,
        metavar="PATTERN",
        help="Only run test methods/classes matching substring or glob (repeatable).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.all:
        tier_name, start_dir = "all", TESTS_DIR
    elif args.integration:
        tier_name, start_dir = "integration", INTEGRATION_DIR
    else:
        tier_name, start_dir = "fast", UNIT_DIR

    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    loader = unittest.TestLoader()
    if args.patterns:
        loader.testNamePatterns = [p if "*" in p else f"*{p}*" for p in args.patterns]

    t0 = time.perf_counter()
    suite = loader.discover(
        start_dir=str(start_dir),
        pattern="test*.py",
        top_level_dir=repo_str,
    )
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0

    total = result.testsRun
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    passed = total - failed - errors - skipped

    print(
        f"[summary] tier={tier_name} tests={total} elapsed={elapsed:.2f}s "
        f"passed={passed} failed={failed} errors={errors} skipped={skipped}",
        flush=True,
    )
    if total == 0:
        print(f"[error] No tests discovered for tier={tier_name}.", file=sys.stderr)
        return 1
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
