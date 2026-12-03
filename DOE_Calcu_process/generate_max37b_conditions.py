#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从各外形 MSH、DOE、工况信息和模板生成 MAX37B 计算工况表。

Python 3.10+；依赖本项目的 numpy/scipy/shapely/openpyxl 环境。
H 为位势高度；CG 列固定为网格坐标原点，仅表示共同力矩参考点。
"""
import argparse
from copy import copy
from itertools import product
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, PROJECT_DIR, MORPH_COLUMNS,
                          SOURCE_HEADERS, number, read_shapes, read_table, record_stage,
                          reject_input_overwrite)

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
from Nastran.wide_mach_atmosphere import atmosphere
from Nastran.caero_geometry import projected_planform, planform_reference
from project_io.cbaero_fem_reader import read_native_msh
import numpy as np

WING_REGIONS = (6, 7, 9, 10, 11, 13)
CG_VALUE = "(0.0, 0.0, 0.0)"


def angle_list(value, label):
    if value is None:
        raise ValueError(f"{label} 列表为空")
    tokens = str(value).replace("，", ",").split(",")
    if any(not token.strip() for token in tokens):
        raise ValueError(f"{label} 含空的角度项")
    return sorted({number(token.strip(), label) for token in tokens})


def read_flight_points(path):
    _, rows = read_table(path, ("H(Km)", "Ma", "alpha(deg)", "beta(deg)"))
    points, seen = [], set()
    for row in rows:
        height = number(row["H(Km)"], "位势高度 H(km)")
        mach = number(row["Ma"], "Ma", positive=True)
        key = (height, mach)
        if key in seen:
            raise ValueError(f"重复的高度/Mach 行：{key}")
        seen.add(key)
        state = atmosphere(height * 1000.0)
        speed = mach * state["speed_of_sound_m_s"]
        points.append(dict(height=height, mach=mach, rho=state["density_kg_m3"],
                           sound=state["speed_of_sound_m_s"], q_kpa=0.5 * state["density_kg_m3"] * speed**2 / 1000.0,
                           alphas=angle_list(row["alpha(deg)"], "Alpha"), betas=angle_list(row["beta(deg)"], "Beta"),
                           load_factor=number(row.get("n_z", 1.0), "n_z", positive=True)))
    return points


def geometry_reference(path):
    mesh = read_native_msh(path)
    if not len(mesh.node_ids) or not len(mesh.triangle_ids) or not np.isfinite(mesh.xyz).all():
        raise ValueError(f"MSH 坐标为空或非有限：{path}")
    if mesh.connectivity.min() < 1 or mesh.connectivity.max() > len(mesh.node_ids):
        raise ValueError(f"MSH 节点索引越界：{path}")
    if not set(WING_REGIONS) <= set(mesh.region_ids):
        raise ValueError(f"MSH 缺少约定的主翼分区 {WING_REGIONS}：{path}")
    triangles = mesh.triangles_xyz()
    regions = [projected_planform(triangles[mesh.region_ids == region]) for region in WING_REGIONS]
    cref, bref, sref = planform_reference(regions)
    values = tuple(number(value, f"{path.name} 参考量", positive=True) for value in (sref, cref, bref))
    return values


def template_workbook(path):
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter
    book = load_workbook(path)
    try:
        if "Sheet1" not in book.sheetnames:
            raise ValueError("工况模板缺少 Sheet1")
        sheet = book["Sheet1"]
        original = [cell.value for cell in sheet[1]]
        if tuple(str(value).strip() for value in original) != SOURCE_HEADERS:
            raise ValueError("工况模板列名或顺序与约定的15列不一致")
        styles = [copy(cell._style) for cell in sheet[1]]
        dimensions = [copy(sheet.column_dimensions[get_column_letter(i)]) for i in range(1, 16)]
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)
        sheet.insert_cols(2, 2)
        sheet.column_dimensions.clear()
        # 新列对应旧模板的列；x1 的样式复制为三列，后续字段依次右移。
        source_columns = [1, 2, 2, 2, *range(3, 16)]
        headers = [original[0], *MORPH_COLUMNS, *original[2:]]
        headers[10] = "a (m/s)"
        for index, (old_index, header) in enumerate(zip(source_columns, headers), 1):
            cell = sheet.cell(1, index, header)
            cell._style = copy(styles[old_index - 1])
            letter = get_column_letter(index)
            dimension = copy(dimensions[old_index - 1]); dimension.index = letter
            dimension.min = dimension.max = index
            sheet.column_dimensions[letter] = dimension
        for letter, width in (("B", 17), ("C", 14), ("D", 12), ("H", 24)):
            sheet.column_dimensions[letter].width = max(sheet.column_dimensions[letter].width, width)
        return book, sheet
    except Exception:
        book.close()
        raise


def generate(root=DEFAULT_ROOT, doe=DEFAULT_DOE, conditions=DATA_DIR / "MAX37B工况信息.xlsx",
             template=DATA_DIR / "MAX37B气动力计算工况模板.xlsx", output=DATA_DIR / "MAX37B计算工况.xlsx"):
    root, doe, conditions, template, output = (Path(path).resolve() for path in (root, doe, conditions, template, output))
    reject_input_overwrite(output, (doe, conditions, template))
    if output.suffix.lower() != ".xlsx" or not output.parent.is_dir():
        raise ValueError(f"输出必须为已有目录下的 .xlsx：{output}")
    shapes, points = read_shapes(doe, root), read_flight_points(conditions)
    per_shape = sum(len(point["alphas"]) * len(point["betas"]) for point in points)
    total = len(shapes) * per_shape
    if total > 1048575:
        raise ValueError("工况总数超过 Excel 单工作表行数上限")
    book, sheet = template_workbook(template)
    temporary = None
    try:
        body_font = copy(sheet["A1"].font); body_font.b = False
        formats = ["0", *(["0.000000"] * 3), *(["0.0000"] * 3), "@", "General", "0.000000000", "0.000000",
                   "General", "0.000000", "0.000000", "0.000000", "0.000000", "0.000000"]
        serial = -1
        for position, shape in enumerate(shapes, 1):
            try:
                sref, cref, bref = geometry_reference(shape["msh"])
            except Exception as exc:
                raise ValueError(f"{shape['name']} 的参考量计算失败：{exc}") from exc
            print(f"[{position}/{len(shapes)}] {shape['name']}: Sref={sref:.9g} m2, Cref={cref:.9g} m, Bref={bref:.9g} m；{per_shape} 个工况", flush=True)
            for point in points:
                for alpha, beta in product(point["alphas"], point["betas"]):
                    serial += 1
                    sheet.append([serial, *shape["parameters"], sref, cref, bref, CG_VALUE, point["height"], point["rho"],
                                  point["sound"], point["mach"], point["q_kpa"], alpha, beta, shape["delta_e"], shape["delta_a"]])
                    for column, fmt in enumerate(formats, 1):
                        cell = sheet.cell(serial + 2, column)
                        cell.font = body_font; cell.number_format = fmt
        if serial + 1 != total or sheet.max_column != 17:
            raise RuntimeError("生成工况数量或列数不一致")
        with NamedTemporaryFile(dir=output.parent, prefix=".max37b_conditions_", suffix=".xlsx", delete=False) as stream:
            temporary = Path(stream.name)
        book.save(temporary)
        temporary.replace(output)
    finally:
        book.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    record_stage(root, "工况总表", [f"状态：COMPLETED；{len(shapes)} 个外形、每外形 {per_shape} 行，共 {total} 行、17 列",
        f"输出：{output}", f"来源：{doe}；{conditions}；{template}",
        "H(km) 为位势高度，US1976；q=0.5*rho*(Ma*a)^2，输出 kPa；声速 m/s",
        "Sref/Cref/Bref 逐外形由主翼 XY 投影计算，分区 6、7、9、10、11、13；单位 m2/m/m",
        "CG=(0,0,0) m 仅为共同气动力矩参考点，不是真实质量质心；零舵偏已与 DEF 核对"])
    print(f"[完成] {total} 个工况已保存：{output}", flush=True)
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--conditions", type=Path, default=DATA_DIR / "MAX37B工况信息.xlsx")
    parser.add_argument("--template", type=Path, default=DATA_DIR / "MAX37B气动力计算工况模板.xlsx")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "MAX37B计算工况.xlsx")
    args = parser.parse_args(argv)
    try:
        generate(args.root, args.doe, args.conditions, args.template, args.output)
    except Exception as exc:
        print(f"[错误] 工况生成失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
