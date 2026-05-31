"""调用 MSC Nastran 求解器并管理运行产出的模块。

当前仅支持 SOL 144，后续可扩展 SOL 101 / SOL 103。
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from config import ProjectConfig


@dataclass
class RunResult:
    """一次 Nastran 运行的完整元数据。"""

    bdf_path: Path
    """运行的 BDF 输入文件路径。"""
    run_dir: Path
    """运行快照目录（nastran_run/<timestamp>/）。"""
    returncode: int
    """进程返回码（超时时为 -1）。"""
    timed_out: bool
    """是否因超时被强制终止。"""
    has_fatal: bool
    """f06 中是否包含 FATAL 关键字。"""
    stdout: str
    """Nastran 标准输出。"""
    stderr: str
    """Nastran 标准错误。"""
    elapsed_seconds: float
    """实际运行时间（秒）。"""
    output_files: dict[str, Path] = field(default_factory=dict)
    """Nastran 生成的输出文件，key 为扩展名（如 'f06', 'op2', 'log'）。"""


def run_nastran(
    bdf_dir: str | Path,
    config: ProjectConfig,
    *,
    bdf_filename: str = "main_sol144.bdf",
) -> RunResult:
    """在指定目录下运行 Nastran 并整理输出文件。

    Parameters
    ----------
    bdf_dir: 包含 BDF 文件的目录路径。
    config: 项目配置（从中读取 nastran_executable 等字段）。
    bdf_filename: 主 BDF 文件名，默认 ``main_sol144.bdf``。

    Returns
    -------
    RunResult: 包含运行状态、耗时和输出文件路径的结果对象。

    Raises
    ------
    FileNotFoundError: BDF 文件不存在 或 Nastran 可执行文件无法找到。
    TimeoutError: 运行超过配置的超时时间（默认 5 小时）。
    RuntimeError: f06 输出包含 FATAL 错误 或 f06 文件未生成。
    """
    bdf_dir = Path(bdf_dir)
    bdf_path = bdf_dir / bdf_filename

    # ── 1. 验证输入 ────────────────────────────────────────────
    if not bdf_path.exists():
        raise FileNotFoundError(
            f"BDF 文件不存在: {bdf_path}\n"
            f"请先运行 'python main.py' 生成 BDF 文件。"
        )

    executable = config.nastran_executable
    if not shutil.which(executable):
        raise FileNotFoundError(
            f"Nastran 可执行文件未找到: {executable}\n"
            f"请确认 Nastran 已安装并在 PATH 中，"
            f"或在 project_config.json 中设置 'nastran_executable' 为完整路径。"
        )

    # ── 2. 创建带时间戳的运行目录 ──────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = bdf_dir / config.nastran_output_subdir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # ── 3. 构建命令行 ──────────────────────────────────────────
    cmd = [executable, bdf_filename] + list(config.nastran_command_args)

    # ── 4. 执行 Nastran ────────────────────────────────────────
    timed_out = False
    start_time = time.perf_counter()

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(bdf_dir),
            timeout=config.nastran_timeout_seconds,
            capture_output=True,
            text=True,
        )
        returncode = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        elapsed = time.perf_counter() - start_time
        raise TimeoutError(
            f"Nastran 运行超时（{config.nastran_timeout_seconds}s, "
            f"即 {config.nastran_timeout_seconds / 3600:.1f} 小时）。\n"
            f"BDF: {bdf_path}\n"
            f"已运行: {elapsed:.0f}s"
        ) from exc

    elapsed = time.perf_counter() - start_time

    # ── 5. 迁移文件到运行目录 ──────────────────────────────────
    output_files: dict[str, Path] = {}
    skip_dirs = {"diagnostics", config.nastran_output_subdir}

    for item in sorted(bdf_dir.iterdir()):
        if item.name in skip_dirs:
            continue
        dest = run_dir / item.name
        shutil.move(str(item), str(dest))
        # 仅记录 Nastran 生成的输出文件（排除 BDF 输入）
        suffix = item.suffix.lower()
        if suffix and suffix != ".bdf":
            key = suffix.lstrip(".")
            output_files[key] = dest

    # ── 6. 检查 f06 中的 FATAL 错误 ────────────────────────────
    has_fatal = False
    f06_path = run_dir / f"{bdf_path.stem}.f06"

    if not f06_path.exists():
        raise RuntimeError(
            f"未找到 f06 输出文件: {f06_path}\n"
            f"Nastran 可能异常退出（returncode={returncode}）。\n"
            f"--- stdout (最后 2000 字符) ---\n"
            f"{stdout[-2000:] if stdout else '(空)'}\n"
            f"--- stderr (最后 2000 字符) ---\n"
            f"{stderr[-2000:] if stderr else '(空)'}"
        )

    fatal_lines: list[str] = []
    try:
        with f06_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "FATAL" in line.upper():
                    fatal_lines.append(line.rstrip())
    except OSError:
        pass

    if fatal_lines:
        has_fatal = True
        preview = "\n".join(fatal_lines[:20])
        raise RuntimeError(
            f"Nastran 运行完成但 f06 中发现 {len(fatal_lines)} 处 FATAL 错误:\n{preview}"
        )

    # ── 7. 构建返回值 ──────────────────────────────────────────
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
