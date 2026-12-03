#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 MAX37B 工况表提取风轴/六分量 Totl 系数及升力平衡攻角；不启动求解器。

默认处理编号0基准及全部变构外形；--first 10 处理编号0～9的前10个外形。
输出到 results_analysis，原17列后追加 alpha_trim、CL/CD/CS、六分量及来源/状态。
alpha_trim 按固定质量 23373.610793 kg、β=0、1g 升力平衡分段线性插值，不外推。
退出码：0=所选数据全部提取，1=已导出但有未完成/无效项目，2=输入或保存失败。
依赖：openpyxl 及本目录已有的 MAX37B 准备、批处理辅助模块。
"""
import argparse
from copy import copy
import filecmp
from itertools import product
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, OUTPUT_HEADERS,
                          integer, read_shapes, read_table, record_stage, reject_input_overwrite)
from prepare_max37b_cbaero import project_tag, read_conditions
import batch_max37b_cbaero as batch

WIND_COEFFICIENTS = {"CL": "CLw", "CD": "CDw", "CS": "CSw"}
COEFFICIENTS = (*WIND_COEFFICIENTS, "CFx", "CFy", "CFz", "CMx", "CMy", "CMz")
EXTRA_HEADERS = ("alpha_trim", *COEFFICIENTS, "外形序号", "结果项目", "提取状态", "提示")
MASS_KG = 23373.610793
GRAVITY_M_S2 = 9.80665
IDENTIFIER = "MAX37B_CBAERO_COEFFICIENTS_V1"
SUCCESS = "已提取"


def condition_key(case):
    return tuple(case[key] for key in ("mach", "q_bar", "alpha_deg", "beta_deg"))


def match_key(actual, expected):
    # 原生输出使用单精度；逐维容差与批处理验收一致，拒绝模糊匹配。
    matches = [key for key in expected if all(math.isclose(a, b, rel_tol=5e-7, abs_tol=5e-10)
                                              for a, b in zip(actual, key))]
    if len(matches) != 1:
        raise ValueError(f"工况未唯一匹配：{actual}，候选数 {len(matches)}")
    return matches[0]


def load_completion_records(root):
    path = root/"results_analysis"/"analysis_summary.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("stage") != batch.STAGE:
        raise ValueError(f"完成记录不属于 CBAERO 批处理：{path}")
    records = {}
    for row in data["projects"]:
        key = row["project"].replace("\\", "/")
        if key in records:
            raise ValueError(f"批处理记录包含重复项目：{key}")
        records[key] = row
    return records


def extract_project(inputfile, shape, cases, record):
    """只读取指定项目根部的原生文件；归档和分发中间文件不参与提取。"""
    if record is None:
        raise ValueError("缺少批处理正常完成记录，气动系数及 alpha_trim 留空")
    if (inputfile.parent/"DataBaseCases").exists():
        raise ValueError("项目存在分发工作目录，可能正在计算或尚未完成验收")
    refs, axes = batch.read_control(inputfile)
    project = dict(input=inputfile, mesh=inputfile.with_suffix(".msh"), references=refs, axes=axes)
    sources = [inputfile, project["mesh"], inputfile.with_suffix(".stp"),
               inputfile.with_suffix(".solver.log"), inputfile.with_suffix(".adb")]
    sources += [inputfile.with_suffix(f".{coefficient}.{component}.dat")
                for coefficient, component in product(batch.COEFFICIENTS, batch.COMPONENTS)]
    sideforce = inputfile.with_suffix(".CSw.Totl.dat")
    sources.append(sideforce)
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    if not filecmp.cmp(project["mesh"], shape["msh"], shallow=False):
        raise ValueError("项目 MSH 与该外形的 MSH 不一致，不能关联变形参数")
    first = cases[0]
    expected_refs = dict(Sref=first["sref"], Cref=first["cref"], Bref=first["bref"],
                         X_cg=first["cg_m"][0], Y_cg=first["cg_m"][1], Z_cg=first["cg_m"][2], scale=1)
    if any(tuple(case[k] for k in ("sref", "cref", "bref"))+tuple(case["cg_m"]) !=
           tuple(first[k] for k in ("sref", "cref", "bref"))+tuple(first["cg_m"]) for case in cases):
        raise ValueError("同一项目的工况行参考量不一致")
    for key, value in expected_refs.items():
        if not math.isclose(refs[key], value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"工况表与项目参考量不一致：{key}")
    expected = {condition_key(case) for case in cases}
    mapped = [match_key(key, expected) for key in product(*axes)]
    if len(mapped) != len(expected) or set(mapped) != expected:
        raise ValueError("项目主控工况与计算工况表不一致")
    batch.verify_reusable_result(project, record)
    tables = batch.read_results(project)
    keys, side_values, issues = batch.dat_reader()(sideforce)
    if issues or len(keys) != len(expected):
        raise ValueError(f"CSw.Totl 格式/工况数量无效：{sideforce}；{'; '.join(issues[:3])}")
    mapped_side = {}
    for key, value in side_values.items():
        matched = match_key(key, expected)
        if matched in mapped_side or value is None or not math.isfinite(value):
            raise ValueError(f"CSw.Totl 工况重复或数值无效：{sideforce} / {key}")
        mapped_side[matched] = value
    if mapped_side.keys() != expected:
        raise ValueError(f"CSw.Totl 工况缺失：{sideforce}")
    tables["CSw", "Totl"] = mapped_side
    values = {}
    for coefficient in COEFFICIENTS:
        for key, value in tables[WIND_COEFFICIENTS.get(coefficient, coefficient), "Totl"].items():
            matched = match_key(key, expected)
            values.setdefault(matched, {})[coefficient] = value
    if any(set(values.get(key, {})) != set(COEFFICIENTS) for key in expected):
        raise ValueError("存在 CL/CD/CS 或六分量不齐全的工况")
    after = [(p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    if before != after:
        raise ValueError("提取期间项目文件发生变化，请待该项目计算完成后重试")
    return {int(case["case_id"]): tuple(values[condition_key(case)][c] for c in COEFFICIENTS) for case in cases}


def calculate_alpha_trim(cases, values, mass_kg=MASS_KG, load_factor=1.0):
    """同一外形/高度/Ma 下，以 β=0 的 CL 曲线求唯一的 L=n_z*mg 交点（度）。"""
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("升力平衡质量必须为正的有限数值")
    if not math.isfinite(load_factor) or load_factor <= 0:
        raise ValueError("升力平衡载荷因子必须为正的有限数值")
    first = cases[0]
    required_cl = load_factor * mass_kg * GRAVITY_M_S2 / (first["q_bar"] * 100000.0 * first["sref"])
    curve = sorted((case["alpha_deg"], values[int(case["case_id"])][0])
                   for case in cases if case["beta_deg"] == 0)
    if len(curve) < 2:
        return None, "alpha_trim 留空：β=0 的攻角样本少于两个"
    roots = []
    for (alpha0, cl0), (alpha1, cl1) in zip(curve, curve[1:]):
        at0 = math.isclose(cl0, required_cl, rel_tol=1e-10, abs_tol=1e-12)
        at1 = math.isclose(cl1, required_cl, rel_tol=1e-10, abs_tol=1e-12)
        if at0 and at1:
            return None, "alpha_trim 留空：β=0 存在满足 L=n_z*mg 的平坦区间，攻角不唯一"
        if at0:
            roots.append(alpha0)
        if at1:
            roots.append(alpha1)
        if not at0 and not at1 and (cl0 - required_cl) * (cl1 - required_cl) < 0:
            roots.append(alpha0 + (required_cl - cl0) * (alpha1 - alpha0) / (cl1 - cl0))
    unique = []
    for alpha in sorted(roots):
        if not unique or not math.isclose(alpha, unique[-1], rel_tol=0, abs_tol=1e-9):
            unique.append(alpha)
    if len(unique) == 1:
        return unique[0], ""
    if not unique:
        return None, (f"alpha_trim 留空：现有攻角范围内无 β=0 的{load_factor:g}g升力平衡点；所需 CL={required_cl:.9g}，"
                      f"样本 CL 范围 [{min(cl for _, cl in curve):.9g}, {max(cl for _, cl in curve):.9g}]；不外推")
    return None, "alpha_trim 留空：β=0 存在多个 L=n_z*mg 交点（deg）：" + ", ".join(f"{alpha:.9g}" for alpha in unique)


def collect(conditions, doe, root, first=None):
    if not root.is_dir():
        raise FileNotFoundError(f"结果根目录不存在：{root}")
    shapes = read_shapes(doe, root)
    cases_by_shape = read_conditions(conditions, shapes)
    if first is not None:
        if first < 1 or first > len(shapes):
            raise ValueError(f"--first 应在 1～{len(shapes)} 之间")
        shapes = shapes[:first]
    _, originals = read_table(conditions, OUTPUT_HEADERS)
    source_rows = {integer(row["序号"], "工况序号", allow_zero=True): i for i, row in enumerate(originals, 2)}
    completed = load_completion_records(root)
    rows, reports = [], []
    for position, shape in enumerate(shapes, 1):
        print(f"[{position}/{len(shapes)}] 提取 {shape['name']}", flush=True)
        groups = {}
        for case in cases_by_shape[shape["name"]]:
            group = (case["height_km"], case["mach"], case["q_bar"])
            groups.setdefault(group, []).append(case)
        for (height, mach, _), cases in sorted(groups.items()):
            if len({condition_key(case) for case in cases}) != len(cases):
                raise ValueError(f"计算工况重复：{shape['name']} / H{height} / Ma{mach}")
            tag = project_tag(height, mach)
            name = shape["name"]+"_"+tag
            inputfile = shape["folder"]/"CBAERO"/tag/(name+".cbaero")
            if not inputfile.resolve().is_relative_to(root):
                raise ValueError(f"项目路径越界：{inputfile}")
            relative = inputfile.relative_to(root).as_posix()
            record = completed.get(relative)
            status, note, values, alpha_trim = SUCCESS, "", {}, None
            try:
                values = extract_project(inputfile, shape, cases, record)
                alpha_trim, note = calculate_alpha_trim(cases, values)
            except (OSError, UnicodeError, ValueError, RuntimeError, KeyError, IndexError) as exc:
                status = "未完成" if record is None or record.get("state") in ("NOT_RUN", "INITIALIZING", "SOLVING", "PREPARED") else "无效/待核查"
                note = str(exc)
            for case in cases:
                serial = int(case["case_id"])
                rows.append(dict(serial=serial, source_row=source_rows[serial],
                                 coefficients=values.get(serial, (None,)*len(COEFFICIENTS)), alpha_trim=alpha_trim,
                                 shape_id=shape["id"], project=name, status=status, note=note))
            reports.append((shape["id"], relative, len(cases), len(values), status, note))
            print(f"  {tag}：{status}，{len(values)}/{len(cases)} 个工况" + (f"；{note}" if note else ""), flush=True)
    return sorted(rows, key=lambda row: row["source_row"]), reports, [shape["id"] for shape in shapes]


def write_excel(conditions, doe, root, output, rows, reports, shape_ids):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    reject_input_overwrite(output, (conditions, doe))
    if output.suffix.lower() != ".xlsx":
        raise ValueError("输出文件扩展名必须为 .xlsx")
    if output.exists():
        old = load_workbook(output, read_only=True)
        try:
            if old.properties.identifier != IDENTIFIER:
                raise FileExistsError(f"输出不是本脚本生成的结果，未覆盖：{output}")
        finally:
            old.close()
    source = load_workbook(conditions, data_only=False)
    book = Workbook()
    book.properties.identifier = IDENTIFIER
    book.properties.title = "MAX37B 气动总系数与升力平衡攻角"
    sheet, original = book.active, source["Sheet1"]
    sheet.title = "Sheet1"
    temporary = None
    def copy_format(target, cell):
        # 不跨工作簿复制内部样式编号，逐项注册到新工作簿。
        for attribute in ("font", "fill", "border", "alignment", "protection", "number_format"):
            setattr(target, attribute, copy(getattr(cell, attribute)))
    try:
        for col, cell in enumerate(original[1], 1):
            target = sheet.cell(1, col, cell.value)
            copy_format(target, cell)
            sheet.column_dimensions[get_column_letter(col)] = copy(original.column_dimensions[get_column_letter(col)])
        for col, title in enumerate(EXTRA_HEADERS, 18):
            sheet.cell(1, col, title)
            sheet.column_dimensions[get_column_letter(col)].width = {
                "外形序号": 12, "结果项目": 50, "提取状态": 18, "提示": 90}.get(title, 19)
        for index, row in enumerate(rows, 2):
            for col in range(1, 18):
                cell = original.cell(row["source_row"], col)
                if cell.data_type == "f":
                    raise ValueError("原工况表含公式，请使用已保存数值的工况总表")
                target = sheet.cell(index, col, cell.value)
                copy_format(target, cell)
            additions = (row["alpha_trim"], *row["coefficients"], row["shape_id"], row["project"], row["status"], row["note"])
            for col, value in enumerate(additions, 18):
                cell = sheet.cell(index, col, value)
                if isinstance(value, str):
                    cell.data_type = "s"
                cell.font = Font(name="Arial", size=10, color="C00000" if col == 18+EXTRA_HEADERS.index("提取状态") and row["status"] != SUCCESS else "202020")
                cell.alignment = Alignment(vertical="center", horizontal="right" if isinstance(value, (int, float)) else "left")
                if col < 19+len(COEFFICIENTS):
                    cell.number_format = "0.0000000000"
            sheet.row_dimensions[index].height = 21
        sheet.freeze_panes, sheet.auto_filter.ref = "E2", f"A1:{get_column_letter(17+len(EXTRA_HEADERS))}{len(rows)+1}"
        sheet.sheet_view.showGridLines = False
        summary = book.create_sheet("提取汇总")
        complete = sum(row["status"] == SUCCESS for row in rows)
        trimmed = sum(row["alpha_trim"] is not None for row in rows)
        notes = [
            ("项目", "说明"), ("工况表", str(conditions)), ("原始DOE", str(doe)), ("结果根目录", str(root)),
            ("提取范围", f"DOE外形序号 {', '.join(map(str, shape_ids))}"),
            ("项目数 / 工况数 / 已提取", f"{len(reports)} / {len(rows)} / {complete}"),
            ("风轴系数定义", "CL/CD/CS 分别来自 CLw/CDw/CSw.Totl.dat，均为原生无量纲总系数"),
            ("六分量定义", "Totl 总系数，无量纲，保持原生轴系、符号和归一化；不转换为风轴或有量纲力/力矩"),
            ("固定质量 / 标准重力", f"{MASS_KG:.6f} kg；g0={GRAVITY_M_S2} m/s2"),
            ("alpha_trim 定义", "同一外形/高度/Ma 用β=0曲线，以 q(Pa)*Sref*CL=mg 求1g升力平衡攻角（deg）"),
            ("alpha_trim 方法", "相邻攻角分段线性插值，各侧滑角行填写同一值；不外推，缺样本或多交点时留空并提示"),
            ("alpha_trim 覆盖", f"填入 {trimmed} 行；留空 {len(rows)-trimmed} 行"),
            ("配平范围", "仅满足升力 L=mg，未联立俯仰力矩或求解舵偏"),
            ("关联方法", "DOE三参数关联外形并与DEF核对；Mach/q(bar)/攻角/侧滑按数值唯一匹配；kPa除以100转bar"),
            ("有效性", "需批处理正常完成记录，重新检查主控/网格/参考量/时间、结束标记、活动stackdump、系数表和ADB；未完成或无效项目系数全留空"),
            ("读取范围", "仅各项目当前根部的 CLw/CDw/CSw 及六分量 Totl.dat；排除分发中间文件和历史归档"),
            ("使用范围", "已提取表示当前运行与输出检查通过，不表示气动方法或工程精度已经验证"),
            (), ("外形序号", "项目（相对结果根目录）", "应有工况", "已提取工况", "提取状态", "提示")]
        header_row = len(notes)
        for row in (*notes, *reports):
            summary.append(row)
        for row in summary:
            for cell in row:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
                cell.font = Font(name="Arial", size=10)
                cell.alignment = Alignment(vertical="center", wrap_text=cell.row < header_row-1)
            summary.row_dimensions[row[0].row].height = 42 if row[0].row < header_row-1 else 21
        for col, width in enumerate((22, 105, 15, 15, 18, 90), 1):
            summary.column_dimensions[get_column_letter(col)].width = width
        summary.sheet_view.showGridLines = False
        summary.freeze_panes, summary.auto_filter.ref = f"C{header_row+1}", f"A{header_row}:F{len(reports)+header_row}"
        for header in (sheet[1], summary[1], summary[header_row]):
            for cell in header:
                cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="24476A")
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.row_dimensions[1].height = 38
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, prefix=".cbaero_extract_", suffix=".xlsx", delete=False) as stream:
            temporary = Path(stream.name)
        book.save(temporary)
        check = load_workbook(temporary, read_only=True, data_only=False)
        try:
            saved = list(check["Sheet1"].values)
            expected_headers = tuple(cell.value for cell in original[1])+EXTRA_HEADERS
            if saved[0] != expected_headers or len(saved) != len(rows)+1:
                raise ValueError("保存后的列名或工况行数检查失败")
            for actual, row in zip(saved[1:], rows):
                expected = tuple(original.cell(row["source_row"], c).value for c in range(1, 18))+(row["alpha_trim"],)+row["coefficients"]+(row["shape_id"], row["project"], row["status"], row["note"] or None)
                for a, e in zip(actual, expected):
                    if isinstance(e, (int, float)) and not isinstance(e, bool):
                        valid = isinstance(a, (int, float)) and math.isfinite(a) and math.isclose(a, e, rel_tol=1e-14, abs_tol=1e-15)
                    else:
                        valid = a == e
                    if not valid:
                        raise ValueError(f"保存后数值/状态校验失败：序号 {row['serial']}")
        finally:
            check.close()
        temporary.replace(output)
    finally:
        source.close()
        book.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--conditions", type=Path, default=DATA_DIR/"MAX37B计算工况.xlsx")
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--first", type=int, help="仅提取按DOE序号排序的前N个外形；默认全部")
    parser.add_argument("-o", "--output", type=Path, help="输出xlsx；默认 root/results_analysis/项目名[_前N外形]_coefficients.xlsx")
    args = parser.parse_args(argv)
    try:
        root, conditions, doe = (p.expanduser().resolve() for p in (args.root, args.conditions, args.doe))
        suffix = f"_前{args.first}外形" if args.first is not None else ""
        output = (args.output or root/"results_analysis"/(root.name+suffix+"_coefficients.xlsx")).expanduser().resolve()
        print(f"[读取] 工况表：{conditions}\n[读取] 结果根目录：{root}", flush=True)
        rows, reports, shape_ids = collect(conditions, doe, root, args.first)
        write_excel(conditions, doe, root, output, rows, reports, shape_ids)
        complete = sum(row["status"] == SUCCESS for row in rows)
        trimmed = sum(row["alpha_trim"] is not None for row in rows)
        record_stage(root, "六分量提取", [f"状态：{'COMPLETED' if complete == len(rows) else 'PARTIAL'}；仅提取数据，未启动求解器",
            f"入口：{Path(__file__).resolve()}；工况表：{conditions}；原始DOE：{doe}",
            f"外形序号：{shape_ids}；项目：{len(reports)}；工况：{len(rows)}；已提取：{complete}；留空：{len(rows)-complete}",
            f"输出：{output}；Sheet1原17列保留，追加alpha_trim、CL/CD/CS、六分量及来源/状态，共31列",
            f"alpha_trim：质量 {MASS_KG:.6f} kg、g0={GRAVITY_M_S2} m/s2；β=0、1g升力平衡，分段线性插值；填入 {trimmed} 行，留空 {len(rows)-trimmed} 行；各侧滑行重复同一值",
            "CL/CD/CS对应CLw/CDw/CSw.Totl.dat；全部气动系数无量纲，原生轴系/符号保持；缺失或无效项目不补零，不用Pres/Visc替补",
            "alpha_trim未包住、多交点或缺β=0曲线时留空并提示；仅L=mg，不代表力矩配平；原始输入和求解完成记录不修改"])
        description = output.parent/"文件说明.txt"
        original = description.read_text(encoding="utf-8") if description.exists() else ""
        prefix = "气动系数提取输出："
        lines = [line for line in original.splitlines() if not line.startswith(prefix)]
        lines.append(prefix+"本脚本生成的xlsx保留原17列工况；随后为alpha_trim(deg)、CL/CD/CS和六分量无量纲Totl系数，"
                     "再附来源/状态，共31列。alpha_trim按23373.610793 kg、β=0、L=mg插值；定义及逐项目提示见提取汇总页。")
        description.write_text("\n".join(lines)+"\n", encoding="utf-8")
        print(f"[完成] {len(shape_ids)} 个外形、{len(reports)} 个项目、{len(rows)} 个工况；已提取 {complete} 行，留空 {len(rows)-complete} 行；alpha_trim 填入 {trimmed} 行、留空 {len(rows)-trimmed} 行。\n[输出] {output}", flush=True)
        return 0 if complete == len(rows) else 1
    except PermissionError as exc:
        print(f"[错误] 文件被占用或没有读写权限，请关闭输出工作簿后重试：{exc}", file=sys.stderr)
    except (OSError, UnicodeError, ValueError, KeyError, IndexError, ImportError, BadZipFile, ParseError) as exc:
        print(f"[错误] 六分量提取失败：{exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
