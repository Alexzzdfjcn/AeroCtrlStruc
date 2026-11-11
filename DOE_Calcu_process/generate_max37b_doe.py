#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 MAX37B 模板生成左右对称的三变量拉丁超立方 DOE。

依赖：Python >= 3.9、openpyxl（python -m pip install openpyxl）。
运行：python generate_max37b_doe.py --samples 60 --seed 42
默认变构样本量为 20d = 60（d = 3），另在首行加入编号0的零参数基准。
相同输入、样本数和种子产生相同数值；再次运行更新结果，不修改输入表。
模板中每个变形参数同时用于 L_ 和 R_ 对应参数，三个舵面均取 0。
m_wing_HL 保持原表数值和单位，不转换为角度。
"""

import argparse
import math
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

try:
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException
except ImportError:
    print("[错误] 缺少 openpyxl，请执行：python -m pip install openpyxl", file=sys.stderr)
    sys.exit(1)


DATA_DIR = Path("E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation")
HEADERS = ("序号", "m_wing_SF_deg", "m_wing_HL", "tail_deg", "Elev_deg", "aileron_deg")
MORPH_PARAMETERS = (
    ("m_wing_SF_deg", "L_m_wing_SF_deg", "R_m_wing_SF_deg"),
    ("m_wing_HL", "L_m_wing_HL", "R_m_wing_HL"),
    ("tail_deg", "L_tail_deg", "R_tail_deg"),
)
CONTROL_PARAMETERS = ("Elev_deg", "L_aileron_deg", "R_aileron_deg")


def read_ranges(param_file):
    """按参数名读取范围，拒绝缺失、重复、非有限数及左右不一致。"""
    workbook = load_workbook(param_file, read_only=True, data_only=True)
    try:
        if "Sheet1" not in workbook.sheetnames:
            raise ValueError("参数表缺少 Sheet1 工作表")
        rows = iter(workbook["Sheet1"].values)
        headers = next(rows, ())
        if tuple(headers) != ("序号", "param", "min", "max"):
            raise ValueError("参数表表头必须为：序号、param、min、max")
        ranges = {}
        for row_number, row in enumerate(rows, start=2):
            if all(value is None for value in row):
                continue
            name, lower, upper = row[1:4]
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"参数表第 {row_number} 行的参数名为空或无效")
            name = name.strip()
            if name in ranges:
                raise ValueError(f"参数重复：{name}（第 {row_number} 行）")
            try:
                if isinstance(lower, bool) or isinstance(upper, bool):
                    raise ValueError
                lower, upper = float(lower), float(upper)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} 的 min/max 不是有效数值（第 {row_number} 行）") from exc
            if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
                raise ValueError(f"{name} 范围无效：min={lower}, max={upper}")
            ranges[name] = (lower, upper)

        bounds = []
        for output_name, left_name, right_name in MORPH_PARAMETERS:
            for name in (left_name, right_name):
                if name not in ranges:
                    raise ValueError(f"参数表缺少参数：{name}")
            if ranges[left_name] != ranges[right_name]:
                raise ValueError(f"{output_name} 左右范围不一致，无法按同一范围对称抽样")
            lower, upper = ranges[left_name]
            if lower == upper:
                raise ValueError(f"{output_name} 必须有非零的抽样范围")
            bounds.append((lower, upper))
        for name in CONTROL_PARAMETERS:
            if name not in ranges:
                raise ValueError(f"参数表缺少舵偏参数：{name}")
            lower, upper = ranges[name]
            if not lower <= 0 <= upper:
                raise ValueError(f"{name} 的允许范围不包含要求的零舵偏")
        return bounds
    finally:
        workbook.close()


def latin_hypercube(bounds, samples, seed):
    """每维均分 samples 层，每层随机取一点，再独立随机配对。"""
    rng = random.Random(seed)
    points = [[0.0] * len(bounds) for _ in range(samples)]
    for column, (lower, upper) in enumerate(bounds):
        strata = list(range(samples))
        rng.shuffle(strata)
        for row, stratum in enumerate(strata):
            unit_value = (stratum + rng.random()) / samples
            points[row][column] = lower + (upper - lower) * unit_value
    return points


def generate(param_file, template_file, output_file, samples=60, seed=42):
    if not 1 <= samples <= 1048574:
        raise ValueError("变构样本数必须为 1～1048574 的整数（另保留基准和表头）")
    param_file, template_file, output_file = (
        Path(file).resolve() for file in (param_file, template_file, output_file)
    )
    for source in (param_file, template_file):
        if not source.is_file():
            raise FileNotFoundError(f"输入文件不存在：{source}")
        if output_file == source or (output_file.exists() and output_file.samefile(source)):
            raise ValueError(f"输出路径与原始输入相同，拒绝覆盖：{source}")
    if output_file.suffix.lower() != ".xlsx":
        raise ValueError("输出文件必须使用 .xlsx 扩展名")
    if not output_file.parent.is_dir():
        raise FileNotFoundError(f"输出目录不存在：{output_file.parent}")

    print(f"[1/4] 读取参数范围：{param_file}", flush=True)
    bounds = read_ranges(param_file)
    for (name, left, right), (lower, upper) in zip(MORPH_PARAMETERS, bounds):
        print(f"      {name}: [{lower:g}, {upper:g}]；{left} = {right}")
    print("      Elev_deg = L_aileron_deg = R_aileron_deg = 0")

    print(f"[2/4] 检查并加载模板：{template_file}", flush=True)
    workbook = load_workbook(template_file)
    temporary_path = None
    try:
        if "Sheet1" not in workbook.sheetnames:
            raise ValueError("输出模板缺少 Sheet1 工作表")
        sheet = workbook["Sheet1"]
        if tuple(cell.value for cell in sheet[1]) != HEADERS:
            raise ValueError(f"模板列名或顺序不匹配，应为：{', '.join(HEADERS)}")
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)

        print(f"[3/4] 生成三维拉丁超立方样本：{samples} 点，seed={seed}", flush=True)
        points = [[0.0, 0.0, 0.0], *latin_hypercube(bounds, samples, seed)]
        for index, point in enumerate(points):
            sheet.append([index, *point, 0, 0])
            # 只设置新增数据的显示精度，保留原始浮点数及模板表头、列宽等。
            for column in (2, 3, 4):
                sheet.cell(row=index + 2, column=column).number_format = "0.000000"

        print(f"[4/4] 保存结果：{output_file}", flush=True)
        # 同目录临时写入完成后再替换，写入失败时保留已有结果。
        with NamedTemporaryFile(dir=output_file.parent, prefix=".max37b_doe_", suffix=".xlsx", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        workbook.save(temporary_path)
        temporary_path.replace(output_file)
    finally:
        workbook.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"[完成] 编号0为基准，编号1～{samples}为变构样本，共{samples+1}行；模板6列保持，舵偏全为0。", flush=True)
    return output_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=60, help="变构样本数（不含编号0基准），默认60")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--param-file", type=Path, default=DATA_DIR / "MAX37B_sculptor_param.xlsx", help="参数范围表")
    parser.add_argument("--template", type=Path, default=DATA_DIR / "MAX37B_DOE_template.xlsx", help="输出模板")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "MAX37B_DOE_BGparam.xlsx", help="结果文件；允许更新结果，禁止覆盖输入")
    args = parser.parse_args()
    try:
        generate(args.param_file, args.template, args.output, args.samples, args.seed)
    except PermissionError as exc:
        print(f"[错误] 文件无法访问或保存，请检查权限并关闭占用文件的 Excel：{exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, BadZipFile, InvalidFileException, ParseError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
