#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if (($# == 0)); then
  if [[ ! -t 0 ]]; then
    echo '用法: ./run_fluent_batch.sh --all-mach 或 --mach 0.6 4 [--extract-only]' >&2
    exit 2
  fi
  echo '1) 计算全部5个Ma并自动提取'
  echo '2) 计算指定Ma并自动提取'
  echo '3) 仅提取全部5个Ma的已有结果'
  echo '4) 仅提取指定Ma的已有结果'
  read -r -p '请选择 [1-4]: ' action
  case "$action" in
    1) set -- --all-mach ;;
    2|4)
      read -r -p '输入Ma，空格或逗号分隔（0.6 1.4 4 8 12）: ' selection
      IFS=', ' read -r -a machs <<< "$selection"
      ((${#machs[@]} > 0)) || { echo '未选择Ma' >&2; exit 2; }
      set -- --mach "${machs[@]}"
      [[ "$action" != 4 ]] || set -- "$@" --extract-only
      ;;
    3) set -- --all-mach --extract-only ;;
    *) echo '无效选择' >&2; exit 2 ;;
  esac
fi
exec "${PYTHON_BIN:-python3}" -B -X utf8 "$root/run_fluent_batch.py" "$@"
