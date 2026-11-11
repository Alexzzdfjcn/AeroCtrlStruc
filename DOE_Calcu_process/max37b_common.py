#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAX37B 气动准备入口共享的路径、输入核对和任务说明。"""

import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR.parent / "ModelDesign" / "Aerodynamic_calculation"
DEFAULT_ROOT = DATA_DIR / "MAX37B_DOE_BGparam"
DEFAULT_DOE = DATA_DIR / "MAX37B_DOE_BGparam.xlsx"
MORPH_COLUMNS = ("m_wing_SF_deg", "m_wing_HL", "tail_deg")
SOURCE_HEADERS = ("序号", "x1", "Sref (m2)", "Cref (m)", "Bref (m)", "CG", "H (km)",
                  "rho (kg/m3)", "a (m/s2)", "Ma", "Dynamic Pressure (kPa)",
                  "Alpha (deg)", "Beta (deg)", "Delta_e (deg)", "Delta_a (deg)")
OUTPUT_HEADERS = ("序号", *MORPH_COLUMNS, "Sref (m2)", "Cref (m)", "Bref (m)", "CG", "H (km)",
                  "rho (kg/m3)", "a (m/s)", "Ma", "Dynamic Pressure (kPa)",
                  "Alpha (deg)", "Beta (deg)", "Delta_e (deg)", "Delta_a (deg)")
NOTE_PATTERN = re.compile(r"(?ms)^【气动准备：([^\n]+)】\n.*?^【气动准备：\1结束】\n?")


def number(value, label, positive=False):
    try:
        if isinstance(value, bool):
            raise ValueError
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 不是有效数值：{value!r}") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{label} 必须为{'正的' if positive else ''}有限数值")
    return result


def integer(value, label, allow_zero=False):
    result = number(value, label, positive=not allow_zero)
    if result < 0 or not result.is_integer():
        raise ValueError(f"{label} 必须为{'非负' if allow_zero else '正'}整数")
    return int(result)


def parameter_key(values):
    # Excel 数值往返使用相同的12位有效数字键；原表重复键会明确拒绝。
    return tuple(format(number(value, "变形参数"), ".12g") for value in values)


def read_table(path, required):
    from openpyxl import load_workbook
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Excel 文件不存在：{path}")
    try:
        book = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise ValueError(f"Excel 读取失败：{path}；{exc}") from exc
    try:
        if "Sheet1" not in book.sheetnames:
            raise ValueError(f"工作簿缺少 Sheet1：{path}")
        rows = iter(book["Sheet1"].values)
        headers = tuple(str(value).strip() if value is not None else "" for value in next(rows, ()))
        if not all(headers) or len(set(headers)) != len(headers) or not set(required) <= set(headers):
            raise ValueError(f"工作簿表头缺失或重复：{path}；需要 {', '.join(required)}")
        records = [dict(zip(headers, row)) for row in rows if any(value is not None for value in row)]
        if not records:
            raise ValueError(f"工作簿没有有效数据：{path}")
        return headers, records
    finally:
        book.close()


def read_shapes(doe_file, root):
    """原始 DOE 序号关联外形目录，逐组核对 DEF 与零舵偏。"""
    root, doe_file = Path(root).resolve(), Path(doe_file).resolve()
    _, rows = read_table(doe_file, ("序号", *MORPH_COLUMNS, "Elev_deg", "aileron_deg"))
    shapes, ids, keys = [], set(), set()
    for row in rows:
        index = integer(row["序号"], "DOE 序号", allow_zero=True)
        parameters = tuple(number(row[key], f"DOE {index}/{key}") for key in MORPH_COLUMNS)
        if index == 0 and any(value != 0 for value in parameters):
            raise ValueError("编号0必须是三个变构参数均为0的基准模型")
        key = parameter_key(parameters)
        if index in ids or key in keys:
            raise ValueError(f"DOE 序号或三参数键重复，无法唯一关联外形：{index}")
        ids.add(index); keys.add(key)
        de, da = (number(row[key], f"DOE {index}/{key}") for key in ("Elev_deg", "aileron_deg"))
        if de != 0 or da != 0:
            raise ValueError(f"DOE {index} 不是当前约定的零舵偏网格")
        name = f"{root.name}_{index}"
        folder = root / name
        if folder.resolve().parent != root:
            raise ValueError(f"外形目录越界：{folder}")
        cas, msh, definition = (folder / (name + suffix) for suffix in (".cas", ".msh", ".def"))
        for source in (cas, msh, definition):
            if not source.is_file():
                raise FileNotFoundError(f"外形输入不存在，请先完成上游阶段：{source}")
        if msh.stat().st_mtime_ns < cas.stat().st_mtime_ns:
            raise ValueError(f"MSH 早于其 CAS，请重新转换：{msh}")
        commands = re.findall(r"(?m)^\s*deform_by_group\s+(\S+)\s+(\S+)\s*$", definition.read_text(encoding="utf-8-sig"))
        actual = {}
        for group, value in commands:
            if group in actual:
                raise ValueError(f"DEF 重复变形组：{definition} / {group}")
            actual[group] = number(value, f"{name}/{group}")
        expected = {side + column: value for column, value in zip(MORPH_COLUMNS, parameters) for side in ("L_", "R_")}
        expected.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=da)
        for group, value in expected.items():
            if group not in actual or not math.isclose(value, actual[group], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"DOE 与 DEF 不一致，不能给 MSH 标注该变形量：{definition} / {group}")
        shapes.append(dict(id=index, name=name, folder=folder, parameters=parameters, key=key, msh=msh,
                           delta_e=de, delta_a=da))
    if 0 not in ids:
        raise ValueError("DOE 缺少编号0的零变构参数基准模型")
    return sorted(shapes, key=lambda shape: shape["id"])


def reject_input_overwrite(output, sources):
    output = Path(output).resolve()
    for source in sources:
        source = Path(source).resolve()
        if output == source or (output.exists() and output.samefile(source)):
            raise ValueError(f"输出不能覆盖原始输入：{source}")


def record_stage(root, stage, lines):
    """替换本阶段说明，保留 Sculptor 说明及其它阶段；不改其 JSON 完成记录。"""
    root = Path(root).resolve()
    target = root / "任务说明.txt"
    original = target.read_text(encoding="utf-8") if target.exists() else ""
    old = next((match.group(0) for match in NOTE_PATTERN.finditer(original) if match.group(1) == stage), None)
    block = f"【气动准备：{stage}】\n" + "\n".join(lines) + f"\n【气动准备：{stage}结束】\n"
    text = original.replace(old, block) if old else original.rstrip() + "\n\n" + block
    temporary = None
    try:
        with NamedTemporaryFile(dir=root, prefix=".aero_note_", suffix=".tmp", mode="w", encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
