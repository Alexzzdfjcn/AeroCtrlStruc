#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""串行执行 Sculptor DOE：复制基准、改写 DEF/BAT、运行、检查 CAS、归档。

依赖：Python >= 3.9、openpyxl。
直接运行处理全部行；--dry-run 只检查输入；--cases 0 只准备编号0基准。
每个算例均从原始基准重新加载，不累加上一算例的变形。
输入工作簿和sculptor/MA37B_Base来源工程始终只读；编号0直接复用来源CAS。
Sculptor 子目录文件为同名 BAT/CAS/DEF/LOG；下游同名 MSH 与 CBAERO 目录保留原位。
"""

import argparse
import filecmp
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

try:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException
except ImportError:
    sys.exit("缺少 openpyxl，请执行：python -m pip install openpyxl")

DATA_DIR = Path("E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation")
DEFAULT_EXE = Path("D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe")
LOG = logging.getLogger("sculptor_doe")


def read_text(path):
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"不能读取文本文件：{path}")


def excel_rows(path, required):
    if not path.is_file():
        raise FileNotFoundError(f"Excel 文件不存在：{path}")
    try:
        book = load_workbook(path, read_only=True, data_only=True)
    except (OSError, ValueError, BadZipFile, InvalidFileException, ParseError) as exc:
        raise ValueError(f"Excel 读取失败：{path}；{exc}") from exc
    try:
        sheet = book["Sheet1"] if "Sheet1" in book.sheetnames else book.active
        rows = iter(sheet.values)
        headers = tuple(str(v).strip() if v is not None else "" for v in next(rows, ()))
        if not headers or len(set(headers)) != len(headers) or not set(required) <= set(headers):
            raise ValueError(f"{path.name} 表头缺失或重复，至少需要：{', '.join(required)}")
        return [dict(zip(headers, row)) for row in rows if any(v is not None for v in row)]
    finally:
        book.close()


def number(value, label):
    try:
        if isinstance(value, bool):
            raise ValueError
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 不是有效数值：{value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} 必须为有限数值")
    return result


def read_cases(doe_file, group_file):
    groups = {}
    for row in excel_rows(group_file, ("param", "min", "max")):
        name = str(row["param"]).strip()
        if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in groups:
            raise ValueError(f"变形组名称无效或重复：{name}")
        lower, upper = number(row["min"], name), number(row["max"], name)
        if lower > upper:
            raise ValueError(f"{name} 的 min 大于 max")
        groups[name] = (lower, upper)
    if not groups:
        raise ValueError("变形组名称表没有有效数据")
    cases, ids = [], set()
    for row in excel_rows(doe_file, ("序号",)):
        index = number(row["序号"], "DOE 序号")
        if index < 0 or not index.is_integer() or int(index) in ids:
            raise ValueError(f"DOE 序号必须为不重复的非负整数：{index}")
        index = int(index)
        ids.add(index)
        values, zero_defaults = {}, []
        for group, (lower, upper) in groups.items():
            shared = group[2:] if group.startswith(("L_", "R_")) else group
            value = row[group] if group in row else row.get(shared)
            if value is None:
                value = 0
                zero_defaults.append(group)
            value = number(value, f"序号 {index} / {group}")
            if index == 0 and value != 0:
                raise ValueError(f"编号0基准的 {group} 必须为0")
            if index != 0 and not lower <= value <= upper:
                raise ValueError(f"序号 {index} / {group}={value} 超出 [{lower}, {upper}]")
            values[group] = value
        for group, value in values.items():
            right = "R_" + group[2:]
            if group.startswith("L_") and right in values and values[right] != value:
                raise ValueError(f"序号 {index} 的 {group} 与 {right} 不对称")
        cases.append({"id": index, "values": values, "zero_defaults": zero_defaults})
    if not cases:
        raise ValueError("DOE 表没有有效样本")
    if 0 not in ids:
        raise ValueError("DOE 缺少编号0的零参数基准模型")
    return sorted(cases, key=lambda case: case["id"])


def only_file(base_dir, suffix):
    files = sorted(base_dir.glob("*" + suffix))
    if len(files) != 1:
        raise ValueError(f"基准目录必须有且只有一个 {suffix} 文件：{base_dir}")
    return files[0]


def make_def(template, mdf_name, values, cas_name):
    commands = [f"deform_by_group\t{name}\t{value:.17g}" for name, value in values.items()]
    output, inserted, loads, exports = [], False, 0, 0
    for line in template.splitlines():
        parts = line.strip().split(maxsplit=1)
        command = parts[0].lower() if parts else ""
        if command == "set_mdf":
            line = f"set_mdf\t{mdf_name}"
            loads += 1
        elif command == "deform_by_group":
            if not inserted:
                output.extend(commands)
                inserted = True
            continue
        elif command in ("export", "export_mesh") and re.search(r"\.cas(?:[\s\"]|$)", line, re.I):
            if not inserted:
                output.extend(commands)
                inserted = True
            line = f"{command}\t{cas_name}"
            exports += 1
        output.append(line)
    if (loads, exports) != (1, 1):
        raise ValueError("基准 DEF 必须含一个 set_mdf 和一个 CAS export/export_mesh 命令")
    if not any(line.strip().lower() == "exit" for line in output):
        output.append("exit")
    return "\n".join(output) + "\n"


def make_bat(executable, def_name):
    return ('@echo off\nsetlocal\ncd /d "%~dp0.."\n'
            f'start "" /wait "{executable}" -d "%~dp0{def_name}"\n'
            'exit /b %errorlevel%\n')


def find_executable(requested, bat_template):
    old_path = re.search(r'"([^"\r\n]*Sculptor(?:HL)?\.exe)"', bat_template, re.I)
    candidates = [requested] if requested else [os.environ.get("SCULPTOR_EXE"),
        shutil.which("Sculptor.exe"), old_path.group(1) if old_path else None, DEFAULT_EXE]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise FileNotFoundError("找不到 Sculptor.exe，请用 --sculptor-exe 指定本机安装路径")


def cas_nodes(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"CAS 没有成功输出或文件为空：{path}")
    with path.open("rb") as stream:
        header = stream.read(16384)
    match = re.search(rb"\(10\s*\(\s*0\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", header)
    if not match:
        raise RuntimeError(f"CAS 缺少 Fluent 节点总数头，不能判为成功：{path}")
    return int(match[2], 16) - int(match[1], 16) + 1


def sculptor_environment():
    """优先保留调用者设置；未继承许可证变量时读取 Windows 已有配置。"""
    environment = os.environ.copy()
    if not any(key.lower() == "optimalsol_license" and value for key, value in environment.items()):
        import winreg
        locations = ((winreg.HKEY_CURRENT_USER, "Environment"),
                     (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"))
        for hive, location in locations:
            try:
                with winreg.OpenKey(hive, location) as key:
                    value, _ = winreg.QueryValueEx(key, "optimalsol_LICENSE")
                if isinstance(value, str) and value.strip():
                    environment["optimalsol_LICENSE"] = os.path.expandvars(value)
                    LOG.info("  使用 Windows 已配置的 Sculptor 许可证地址：%s", value)
                    break
            except OSError:
                continue
    environment.setdefault("RLM_EXTENDED_ERROR_MESSAGES", "1")
    return environment


def run_bat(bat_path, timeout):
    if os.name != "nt":
        raise OSError("执行 Sculptor BAT 需要 Windows")
    # Windows CMD 以正斜杠 argv[0] 执行 BAT 时可能报语法错误，统一本机路径格式。
    cmd = str(Path(os.environ.get("COMSPEC", "C:/Windows/System32/cmd.exe")))
    native_log = bat_path.with_suffix(".log")
    old_stamp = native_log.stat().st_mtime_ns if native_log.exists() else None
    environment = sculptor_environment()
    process = subprocess.Popen([cmd, "/d", "/c", bat_path.name], cwd=bat_path.parent, env=environment,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    started = time.monotonic()
    try:
        while True:
            try:
                output, _ = process.communicate(timeout=min(15, max(0.1, timeout - (time.monotonic() - started))))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    raise TimeoutError(f"Sculptor 超过 {timeout:g} 秒，已终止本次进程树")
                LOG.info("  Sculptor 仍在运行，已等待 %.0f 秒", elapsed)
    except BaseException:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        process.communicate()
        raise
    try:
        text = output.decode("utf-8")
    except UnicodeDecodeError:
        text = output.decode("oem", errors="replace")
    if process.returncode or re.search(r"(?im)^\s*(?:error|fatal error)\s*:", text):
        detail = ""
        if native_log.exists() and native_log.stat().st_mtime_ns != old_stamp:
            detail = f"\n原生日志 {native_log.name}：\n{read_text(native_log)[-4000:]}"
        raise RuntimeError(f"BAT/Sculptor 失败，退出码 {process.returncode}：\n{text[-4000:]}{detail}")
    if text.strip():
        LOG.info("  Sculptor 输出：\n%s", text.strip())



def organize_base_files(root, base_name=None):
    """把根部基准文件归入同名目录，仅更新算例 DEF 的基准相对路径。"""
    root = Path(root).resolve()
    base_name = base_name or root.name + "_0"
    folder = (root / base_name).resolve()
    if folder.parent != root or not re.fullmatch(r"[A-Za-z0-9_.-]+", base_name):
        raise ValueError("基准归档目录越界或名称无效")
    if folder.exists() and not folder.is_dir():
        raise FileExistsError(f"基准归档位置不是目录：{folder}")
    files = sorted(p for p in root.iterdir() if p.name.lower().startswith(base_name.lower()+"."))
    plans = []
    for source in files:
        target = folder / source.name
        if not source.is_file() or source.resolve().parent != root or target.resolve().parent != folder:
            raise ValueError(f"基准文件路径越界或不是普通文件：{source}")
        identical = target.is_file() and filecmp.cmp(source, target, shallow=False)
        if target.exists() and not identical:
            raise FileExistsError(f"基准归档内容冲突，未覆盖：{target}")
        plans.append((source, target, identical))
    updates = []
    pattern = re.compile(rb"(?mi)^([ \t]*set_mdf[ \t]+)"+re.escape((base_name+".mdf").encode("ascii"))+rb"([ \t]*\r?)$")
    replacement = (base_name+"/"+base_name+".mdf").encode("ascii")
    for case in sorted(root.iterdir()):
        if not case.is_dir() or not re.fullmatch(re.escape(root.name)+r"_\d+", case.name):
            continue
        definition = case / (case.name+".def")
        if not definition.is_file():
            continue
        original = definition.read_bytes()
        changed, count = pattern.subn(lambda match: match[1]+replacement+match[2], original)
        if count > 1:
            raise ValueError(f"DEF 含多个基准加载命令，未修改：{definition}")
        if count:
            updates.append((definition, changed))
    # 先核对全部冲突，再移动；源与目标均限制在本批次内。
    folder.mkdir(exist_ok=True)
    for source, target, identical in plans:
        if identical:
            source.unlink()
        else:
            source.rename(target)
    for definition, content in updates:
        temporary = None
        try:
            with NamedTemporaryFile(dir=definition.parent, prefix=".base_reference_", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            temporary.replace(definition)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    LOG.info("基准目录 %s：归档 %s 个根部文件，更新 %s 个 DEF 引用", folder, len(plans), len(updates))
    return folder


def prepare_shared_inputs(root, source_files):
    """基准文件在同名子目录保留一份，不覆盖不同内容的已有输入。"""
    source_name = next(source.stem for source in source_files if source.suffix.lower() == ".mdf")
    shared = organize_base_files(root)
    for source in source_files:
        if source.suffix.lower() in (".def", ".bat"):
            continue
        target = shared / (shared.name + source.name[len(source_name):] if source.name.startswith(source_name+".") else source.name)
        if target.exists():
            if not source.is_file() or not target.is_file() or not filecmp.cmp(source, target, shallow=False):
                raise FileExistsError(f"共用输入与基准不同，未覆盖：{target}")
        else:
            shutil.copy2(source, target)
    return shared


def organize_case_files(root, archive, case_name, base_name=None):
    """整理 Sculptor 文件，保留下游同名 MSH/CBAERO，冗余副本去重。"""
    required = {case_name + suffix for suffix in (".bat", ".cas", ".def", ".log")}
    missing = [name for name in required if not (archive / name).is_file()]
    if missing:
        raise RuntimeError(f"算例缺少必要文件：{sorted(missing)}；目录：{archive}")
    resolved_root, resolved_archive = root.resolve(), archive.resolve()
    if resolved_archive.parent != resolved_root:
        raise ValueError("算例目录越出当前父目录，停止整理")
    base_name = base_name or root.name + "_0"
    if case_name == base_name:
        return  # 编号0同时存放共用工程、基准网格和下游结果。
    allowed = required | {case_name + ".msh", "CBAERO"}
    shared = (resolved_root / base_name).resolve()
    if shared.parent != resolved_root:
        raise ValueError("共用基准目录越界")
    plans, targets = [], set()
    for entry in sorted(archive.iterdir()):
        if entry.name in allowed:
            continue
        target = (shared if entry.name.lower().startswith(base_name.lower()+".") else root) / entry.name
        identical = target.is_file() and entry.is_file() and filecmp.cmp(entry, target, shallow=False)
        if target.exists() and not identical:
            target = root / (case_name + "_" + entry.name)
            identical = target.is_file() and entry.is_file() and filecmp.cmp(entry, target, shallow=False)
        if target.exists() and not identical:
            raise FileExistsError(f"父级同名文件内容不同，未覆盖：{target}")
        if target in targets or entry.resolve().parent != resolved_archive or target.resolve().parent not in (resolved_root, shared):
            raise ValueError(f"文件归类路径冲突或越界：{entry}")
        targets.add(target)
        plans.append((entry, target, identical))
    # 所有冲突检查完成后再移动；仅删除已逐字节确认一致的冗余副本。
    for entry, target, identical in plans:
        target.parent.mkdir(exist_ok=True)
        if identical:
            entry.unlink()
        else:
            entry.rename(target)
    if not {path.name for path in archive.iterdir()} <= allowed:
        raise RuntimeError(f"算例目录未满足四文件规则：{archive}")


def write_case_scripts(archive, case_name, def_text, bat_text):
    with (archive / (case_name + ".def")).open("w", encoding="ascii", newline="\n") as stream:
        stream.write(def_text)
    with (archive / (case_name + ".bat")).open("w", encoding="ascii", newline="\r\n") as stream:
        stream.write(bat_text)


def execute_case(root, base_dir, source_files, mdf, case_name, def_text, bat_text,
                 completed, expected_nodes, timeout):
    shared = prepare_shared_inputs(root, source_files)
    archive = root / case_name
    if case_name == shared.name:
        if cas_nodes(archive / (case_name + ".cas")) != expected_nodes:
            raise RuntimeError(f"编号0基准 CAS 节点数不一致：{archive}")
        definition = archive / (case_name + ".def")
        if definition.exists() and read_text(definition).replace("\r\n", "\n") != def_text:
            raise ValueError(f"编号0已有DEF与零参数基准定义不一致，未覆盖：{definition}")
        write_case_scripts(archive, case_name, def_text, bat_text)
        LOG.info("  编号0复用原始基准CAS，不启动Sculptor：%s", archive)
        return "REUSED"
    if archive.exists():
        if case_name not in completed:
            raise FileExistsError(f"算例目录已存在但没有完成记录，保留原目录并停止：{archive}")
        actual_def = read_text(archive / (case_name + ".def")).replace("\r\n", "\n")
        legacy_def = def_text.replace(f"\t{case_name}/{case_name}.cas", f"\t{case_name}.cas")
        if actual_def not in (def_text, legacy_def):
            raise ValueError(f"已有算例的变形参数/DEF 已变化，不能复用或覆盖：{archive}")
        for suffix in (".mdf", ".cas", ".vol", ".spm"):
            source = mdf.with_suffix(suffix)
            previous_input = archive / source.name if (archive / source.name).exists() else shared / (shared.name + suffix)
            if source.exists() and not filecmp.cmp(source, previous_input, shallow=False):
                raise ValueError(f"已有算例的基准输入不一致：{previous_input}")
        if cas_nodes(archive / (case_name + ".cas")) != expected_nodes:
            raise RuntimeError(f"已有 CAS 节点数与基准不一致：{archive}")
        organize_case_files(root, archive, case_name, shared.name)
        write_case_scripts(archive, case_name, def_text, bat_text)
        LOG.info("  已核对并复用，保留 Sculptor 文件及下游 MSH/CBAERO：%s", archive.name)
        return "REUSED"

    archive.mkdir()
    write_case_scripts(archive, case_name, def_text, bat_text)
    LOG.info("  已生成算例 DEF/BAT，共用工程文件位于基准同名子目录")
    run_bat(archive / (case_name + ".bat"), timeout)
    if cas_nodes(archive / (case_name + ".cas")) != expected_nodes:
        raise RuntimeError(f"新 CAS 的节点数与基准不一致：{archive}")
    organize_case_files(root, archive, case_name, shared.name)
    LOG.info("  CAS 检查通过（%s 节点），四文件算例：%s", expected_nodes, archive)
    return "COMPLETED"


def save_status(root, args, executable, results, completed, state):
    data = {"status": state, "doe_file": str(args.doe), "group_file": str(args.groups),
            "base_dir": str(args.base_dir), "sculptor_exe": str(executable),
            "completed_cases": sorted(completed, key=lambda name: int(name.rsplit("_", 1)[1])), "cases": results}
    (root / "analysis_summary.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "文件说明.txt").write_text(
        "各 xxx_id 的 Sculptor 文件为同名 BAT/CAS/DEF/LOG；下游同名 MSH 和 CBAERO 目录保留原位。\n"
        f"编号0为基准，共用工程位于{root.name}_0子目录；编号1起为变构模型，不同内容额外文件加算例前缀。\n"
        "analysis_summary.json：输入来源、当前状态、已完成算例和本次执行/复用/失败原因。\n"
        "任务说明.txt：任务入口、数据来源、执行顺序及各算例用途。\n"
        "COMPLETED/REUSED 表示执行与 CAS 检查通过，不代表 CFD 网格质量验收。\n", encoding="utf-8")
    previous_note = (root / "任务说明.txt").read_text(encoding="utf-8") if (root / "任务说明.txt").exists() else ""
    aero_pattern = re.compile(r"(?ms)^【气动准备：([^\n]+)】\n.*?^【气动准备：\1结束】\n?")
    aero_notes = "\n".join(match.group(0) for match in aero_pattern.finditer(previous_note))
    selected = {row["case"]: row["status"] for row in results}
    directories = [f"{p.name}：{selected.get(p.name, '本次未参与')}" for p in sorted(root.iterdir()) if p.is_dir() and p.name != "results_analysis"]
    text = (f"最终采用父级任务：{root.name}\n状态：{state}\n"
            f"入口：{Path(__file__).resolve()}\n来源 DOE：{args.doe} -> 各算例变形量与命名序号\n"
            f"来源变形组：{args.groups} -> deform_by_group 名称、范围及左右对应\n"
            f"来源项目：{args.base_dir} -> 基准同名子目录共用输入；每个算例独立重新加载\n"
            f"实际软件：{executable}\n执行顺序：准备基准同名子目录共用文件 -> 生成子目录 DEF/BAT -> 运行 -> 检查 CAS -> 四文件归类\n"
            "网格与容差：沿用来源项目；本次文件整理不重新计算已有变形网格\n"
            "检查范围：新运行检查正常退出与 CAS 节点头/节点数；已有算例核对输入与 CAS 后复用\n"
            "状态文件：父级 analysis_summary.json；本任务不生成数值分析报告\n"
            "文件组织：Sculptor 为同名 BAT/CAS/DEF/LOG，保留下游同名 MSH/CBAERO；共用工程在基准同名子目录，汇总说明在父级\n"
            "同名同内容的共用副本只留一份；不同内容文件加算例前缀，避免覆盖\n" + "\n".join(directories) + "\n")
    (root / "任务说明.txt").write_text(text + ("\n" + aero_notes if aero_notes else ""), encoding="utf-8")
    # 兼容旧版汇总位置；仅清理本入口管理的两个旧汇总文件及其空目录。
    legacy = root / "results_analysis"
    if legacy.exists():
        if legacy.resolve().parent != root.resolve():
            raise ValueError("旧汇总目录越界，停止清理")
        legacy_summary = legacy / "analysis_summary.json"
        legacy_data = json.loads(legacy_summary.read_text(encoding="utf-8")) if legacy_summary.exists() else {}
        owns_legacy = "completed_cases" in legacy_data and "sculptor_exe" in legacy_data
        if owns_legacy:
            for name in ("analysis_summary.json", "文件说明.txt"):
                path = legacy / name
                if path.exists():
                    if path.resolve().parent != legacy.resolve():
                        raise ValueError(f"旧汇总文件越界：{path}")
                    path.unlink()
        if state != "RUNNING" and not any(legacy.iterdir()):
            try:
                legacy.rmdir()
            except OSError as exc:
                if getattr(exc, "winerror", None) != 32:
                    raise
                LOG.warning("旧汇总目录已空，但被其他程序占用，暂未移除：%s", legacy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doe", type=Path, default=DATA_DIR / "MAX37B_DOE_BGparam.xlsx")
    parser.add_argument("--groups", type=Path, default=DATA_DIR / "MAX37B_sculptor_param.xlsx")
    parser.add_argument("--base-dir", type=Path, default=DATA_DIR / "sculptor" / "MA37B_Base")
    parser.add_argument("--sculptor-exe", type=Path, help="可选；默认检查环境变量、PATH 和基准 BAT 的实际安装路径")
    parser.add_argument("--cases", type=int, nargs="+", help="只处理指定的 DOE 序号，默认全部")
    parser.add_argument("--timeout", type=float, default=600, help="单算例最长秒数，默认 600")
    parser.add_argument("--dry-run", action="store_true", help="只读取、检查、生成内存中的 DEF/BAT，不启动软件或写入批次目录")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        args.doe, args.groups, args.base_dir = args.doe.resolve(), args.groups.resolve(), args.base_dir.resolve()
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout 必须为正的有限秒数")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.doe.stem):
            raise ValueError("DOE 文件名应只含英文字母、数字、点、下划线或连字符，以便安全写入 BAT/DEF")
        cases = read_cases(args.doe, args.groups)
        if args.cases:
            unknown = set(args.cases) - {case["id"] for case in cases}
            if unknown:
                raise ValueError(f"DOE 中找不到指定序号：{sorted(unknown)}")
            cases = [case for case in cases if case["id"] in args.cases]
        mdf, definition, batch = (only_file(args.base_dir, suffix) for suffix in (".mdf", ".def", ".bat"))
        source_files = sorted(args.base_dir.iterdir())
        volume = read_text(mdf.with_suffix(".vol"))
        for group in cases[0]["values"]:
            if not re.search(r"(?m)^\s*" + re.escape(group) + r"\s*$", volume):
                raise ValueError(f"基准 VOL 中缺少变形组：{group}")
        executable = find_executable(args.sculptor_exe, read_text(batch))
        expected_nodes = cas_nodes(mdf.with_suffix(".cas"))
        root = args.doe.with_suffix("")
        if root == args.base_dir or root in args.base_dir.parents or args.base_dir in root.parents:
            raise ValueError("批次目录与基准目录重叠，停止以保护原始项目")
        plans = []
        for case in cases:
            name = f"{args.doe.stem}_{case['id']}"
            baseline_name = root.name + "_0"
            plans.append((case, name, make_def(read_text(definition), baseline_name+"/"+baseline_name+".mdf", case["values"], name + "/" + name + ".cas"),
                          make_bat(executable, name + ".def")))
        LOG.info("输入检查通过：%s 个算例、%s 个变形组，Sculptor：%s", len(plans), len(cases[0]["values"]), executable)
        LOG.info("批次目录：%s；基准网格：%s 节点", root, expected_nodes)
        if args.dry_run:
            for case, name, _, _ in plans:
                LOG.info("[检查] %s -> %s.cas%s", case["id"], name,
                         f"；缺失数据按零处理：{', '.join(case['zero_defaults'])}" if case["zero_defaults"] else "")
            return 0
        if os.name != "nt":
            raise OSError("真实批处理执行需要 Windows；其他平台可使用 --dry-run")
        root.mkdir(exist_ok=True)
        status_path = root / "analysis_summary.json"
        if not status_path.exists():
            status_path = root / "results_analysis" / "analysis_summary.json"
        previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        completed = set(previous.get("completed_cases", []))
        results = [{"case": name, "status": "NOT_RUN"} for _, name, _, _ in plans]
        save_status(root, args, executable, results, completed, "RUNNING")
        for position, (case, name, def_text, bat_text) in enumerate(plans):
            LOG.info("[%s/%s] DOE 序号 %s：%s", position + 1, len(plans), case["id"], name)
            if case["zero_defaults"]:
                LOG.info("  没有对应数据的组取零：%s", ", ".join(case["zero_defaults"]))
            try:
                results[position]["status"] = execute_case(root, args.base_dir, source_files, mdf, name,
                    def_text, bat_text, completed, expected_nodes, args.timeout)
                completed.add(name)
            except (Exception, KeyboardInterrupt) as exc:
                results[position].update(status="FAILED", reason=str(exc) or "用户中断")
                save_status(root, args, executable, results, completed, "FAILED")
                LOG.error("%s 失败；现场保留在 %s，后续算例未运行：%s", name, root, str(exc) or "用户中断")
                return 130 if isinstance(exc, KeyboardInterrupt) else 1
            save_status(root, args, executable, results, completed, "RUNNING")
        save_status(root, args, executable, results, completed, "COMPLETED")
        LOG.info("批次完成：新执行 %s，已核对复用 %s", sum(r["status"] == "COMPLETED" for r in results), sum(r["status"] == "REUSED" for r in results))
        return 0
    except (OSError, ValueError, RuntimeError, BadZipFile, InvalidFileException) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
