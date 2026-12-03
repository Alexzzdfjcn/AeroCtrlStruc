#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($# == 0)); then
  exec "${PYTHON_BIN:-python3}" -B -X utf8 "$root/run_fluent_cluster.py" --help
fi
exec "${PYTHON_BIN:-python3}" -B -X utf8 "$root/run_fluent_cluster.py" "$@"
