#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""提取三种舵偏项目的九项 Totl 系数；只读取已完成结果，不启动求解器。"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from extract_cbaero_coefficients import (COEFFICIENTS, EXTRA_HEADERS, SUCCESS,
    extract_project, load_completion_records, MASS_KG)
from max37b_common import (DATA_DIR, DEFAULT_DOE, DEFAULT_ROOT, MORPH_COLUMNS,
    OUTPUT_HEADERS, integer, number, parameter_key, read_shapes, read_table,
    record_stage, reject_input_overwrite)
from prepare_max37b_cbaero import project_tag
from prepare_max37b_delta import DEFAULT_DELTA, DEFAULT_COEFFICIENTS, VARIANTS, read_trim_points, cg_text

RUNTIME = Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies"
IDENTIFIER = "MAX37B_DELTA_COEFFICIENTS_V1"


def preparation_settings(root):
    path = root/"results_analysis/delta_preparation.json"
    if not path.is_file():
        return dict(mass_kg=MASS_KG, cg_basic_m=[0.0, 0.0, 0.0])
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings.get("stage") != "MAX37B_DELTA_PREPARATION":
        raise ValueError(f"舵偏准备记录类型不正确：{path}")
    return settings

# 两个数据导出入口共用；构建器、JSON、预览及导出旁车均只存在于临时目录。
BUILDER = r'''
import fs from 'node:fs/promises';
import {FileBlob, Workbook, SpreadsheetFile} from '@oai/artifact-tool';
const [payload, output, preview] = process.argv.slice(2);
const data = JSON.parse(await fs.readFile(payload,'utf8'));
const wb = data.template ? await SpreadsheetFile.importXlsx(await FileBlob.load(data.template)) : Workbook.create();
function col(n) {let s='';for(;n;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s;return s;}
for (const item of data.sheets) {
  const sh=data.template ? wb.worksheets.getItem(item.name) : wb.worksheets.add(item.name);
  const end=item.rows.length+1, last=col(item.headers.length);
  const range=sh.getRange(`A1:${last}${end}`);
  range.values=[item.headers,...item.rows];
  if(data.template) {
    const [rows, columns]=data.freezePanes[item.name];
    sh.freezePanes.unfreeze();
    if(rows) sh.freezePanes.freezeRows(rows);
    if(columns) sh.freezePanes.freezeColumns(columns);
    continue;
  }
  range.format.font={name:'Arial',size:10};
  range.format.rowHeight=21;
  range.format.verticalAlignment='center';
  sh.getRange(`A1:${last}1`).format.font={name:'Arial',size:10,bold:true,color:'#FFFFFF'};
  sh.getRange(`A1:${last}1`).format.fill='#24476A';
  sh.getRange(`A1:${last}1`).format.wrapText=true;
  sh.getRange(`A1:${last}1`).format.horizontalAlignment='center';
  sh.getRange(`A1:${last}1`).format.rowHeight=40;
  if(item.wrapText && end>1) {
    sh.getRange(`A2:${last}${end}`).format.wrapText=true;
    sh.getRange(`A2:${last}${end}`).format.rowHeight=42;
  }
  for (let i=0;i<item.headers.length;i++) {
    const h=item.headers[i], c=col(i+1);
    const text=item.rows.some(r=>typeof r[i]==='string');
    const width=item.widths?.[i]??(text?(/说明|提示|来源/.test(h)?95:/项目/.test(h)?58:30):21);
    sh.getRange(`${c}1:${c}${end}`).format.columnWidth=width;
    if(end>1) {
      const body=sh.getRange(`${c}2:${c}${end}`);
      body.setNumberFormat(item.numberFormats?.[i]??(text?'@':(/序号|行数|项目数|已提取/.test(h)?'0':'0.0000000000')));
      body.format.horizontalAlignment=text?'left':'right';
    }
  }
  sh.showGridLines=false;
  sh.freezePanes.freezeRows(1);
  sh.freezePanes.freezeColumns(1);
}
wb.recalculate();
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',
  options:{useRegex:true,maxResults:10},maxChars:1000})).ndjson);
if(preview) {
  const p=data.preview??{sheetName:data.sheets[0].name,range:'A1:G6'};
  const pic=await wb.render({...p,scale:1.3,format:'png'});
  await fs.writeFile(preview,new Uint8Array(await pic.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(output);
'''


def same_value(left, right):
    if isinstance(right, (int, float)) and not isinstance(right, bool):
        return isinstance(left, (int, float)) and not isinstance(left, bool) and math.isfinite(left) and math.isclose(left, right, rel_tol=1e-13, abs_tol=1e-13)
    return left == (None if right == "" else right)


def book_matches(path, sheets):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        if book.sheetnames != [sheet["name"] for sheet in sheets]:
            return False
        for sheet in sheets:
            actual = list(book[sheet["name"]].values)
            expected = [sheet["headers"], *sheet["rows"]]
            if len(actual) != len(expected):
                return False
            for left, right in zip(actual, expected):
                if len(left) != len(right) or any(not same_value(a, b) for a, b in zip(left, right)):
                    return False
        return True
    finally:
        book.close()


def write_book(output, sheets, sources, preview=None, template=None):
    """Artifact Tool 导出，完整回读后原子改名；重复执行仅复用一致内容。"""
    output = Path(output).resolve()
    reject_input_overwrite(output, sources)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("输出必须是 .xlsx 文件")
    if output.exists():
        if not book_matches(output, sheets):
            raise FileExistsError(f"已有输出内容不同，未覆盖。请另指定 -o 路径：{output}")
        print(f"[复用] 输出内容一致：{output}", flush=True)
        return
    node, modules = RUNTIME/"node/bin/node.exe", RUNTIME/"node/node_modules"
    if not node.is_file() or not (modules/"@oai/artifact-tool").is_dir():
        raise FileNotFoundError(f"缺少 Artifact Tool 导出运行库：{RUNTIME}")
    freeze_panes = {}
    if template:
        from openpyxl import load_workbook
        from openpyxl.utils.cell import coordinate_to_tuple
        book = load_workbook(template)
        try:
            for sheet in book:
                row, column = coordinate_to_tuple(sheet.freeze_panes or "A1")
                freeze_panes[sheet.title] = [row-1, column-1]
        finally:
            book.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with TemporaryDirectory(prefix="max37b_coefficients_") as directory:
            folder = Path(directory)
            cmd = str(Path(os.environ.get("COMSPEC", "C:/Windows/System32/cmd.exe")))
            subprocess.run([cmd, "/d", "/c", "mklink", "/J", str(folder/"node_modules"), str(modules)],
                           capture_output=True, check=True)
            (folder/"build.mjs").write_text(BUILDER, encoding="utf-8")
            (folder/"data.json").write_text(json.dumps(dict(sheets=sheets, template=str(template) if template else None,
                freezePanes=freeze_panes), ensure_ascii=False, allow_nan=False), encoding="utf-8")
            with NamedTemporaryFile(dir=output.parent, prefix=".max37b_coefficients_", suffix=".xlsx", delete=False) as stream:
                temporary = Path(stream.name)
            subprocess.run([str(node), str(folder/"build.mjs"), str(folder/"data.json"), str(temporary),
                            str(preview) if preview else ""], check=True, timeout=240)
            if not book_matches(temporary, sheets):
                raise ValueError("导出工作簿回读校验失败，未替换输出")
            if output.exists():
                raise FileExistsError(f"输出在运行中被创建，未覆盖：{output}")
            temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
            Path(str(temporary)+".inspect.ndjson").unlink(missing_ok=True)
    print(f"[输出] {output}", flush=True)


def variant_mesh(shape, root, variant, de, da):
    name = shape["name"]+"_"+variant
    folder = root/shape["name"]/variant
    definition, mesh = folder/(name+".def"), folder/(name+".msh")
    commands = re.findall(r"(?m)^\s*deform_by_group\s+(\S+)\s+(\S+)\s*$", definition.read_text(encoding="utf-8-sig"))
    actual = {group: number(value, group) for group, value in commands}
    expected = {side+c: v for c, v in zip(MORPH_COLUMNS, shape["parameters"]) for side in ("L_", "R_")}
    expected.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da)
    if len(actual) != len(commands) or set(actual) != set(expected) or any(not math.isclose(actual[k], v, rel_tol=1e-12, abs_tol=1e-12) for k, v in expected.items()):
        raise ValueError(f"舵偏 DEF 与三参数/左右舵偏不一致：{definition}")
    if not mesh.is_file():
        raise FileNotFoundError(f"舵偏外形网格不存在：{mesh}")
    return dict(shape, name=name, folder=folder, msh=mesh)


def collect(root, conditions, doe, zero_root, zero_conditions, zero_coefficients):
    shapes = read_shapes(doe, zero_root)
    settings = preparation_settings(root)
    points = read_trim_points(shapes, zero_conditions, zero_coefficients, settings["mass_kg"], settings["cg_basic_m"])
    lookup = {s["key"]: s for s in shapes}
    variants = {(de, da): (name, de, da) for name, de, da in VARIANTS}
    references = {(s["id"], p["height_km"], p["mach"]): p for s in shapes for p in points[s["name"]]}
    headers, originals = read_table(conditions, OUTPUT_HEADERS)
    if headers != OUTPUT_HEADERS:
        raise ValueError("舵偏工况表必须为约定的17列")
    plans, identities, serials = [], set(), set()
    meshes = {}
    for row in originals:
        serial = integer(row["序号"], "工况序号", allow_zero=True)
        if serial in serials:
            raise ValueError(f"舵偏工况序号重复：{serial}")
        serials.add(serial)
        key = parameter_key(row[c] for c in MORPH_COLUMNS)
        if key not in lookup:
            raise ValueError(f"工况{serial}未匹配原DOE三参数")
        shape = lookup[key]
        control = tuple(number(row[c], c) for c in ("Delta_e (deg)", "Delta_a (deg)"))
        if control not in variants:
            raise ValueError(f"未定义的舵偏组合：{control}")
        variant, de, da = variants[control]
        height, mach = number(row["H (km)"], "H"), number(row["Ma"], "Ma", positive=True)
        point = references.get((shape["id"], height, mach))
        identity = (shape["id"], variant, height, mach)
        if point is None or identity in identities:
            raise ValueError(f"工况未匹配零舵偏参考点或重复：{identity}")
        identities.add(identity)
        expected = [serial, *shape["parameters"], point["sref"], point["cref"], point["bref"],
                    cg_text(point["cg_m"]), height, point["rho"], point["sound_speed"], mach,
                    point["q_kpa"], point["alpha_deg"], 0.0, de, da]
        for column, value in zip(OUTPUT_HEADERS, expected):
            valid = str(row[column]).replace(" ", "") == value.replace(" ", "") if column == "CG" else same_value(row[column], value)
            if not valid:
                raise ValueError(f"舵偏工况与源升力平衡点不一致：{serial}/{column}")
        mesh_key = (shape["id"], variant)
        if mesh_key not in meshes:
            meshes[mesh_key] = variant_mesh(shape, root, variant, de, da)
        case = dict(point, case_id=str(serial))
        tag = project_tag(height, mach)
        name = meshes[mesh_key]["name"]+"_"+tag
        path = meshes[mesh_key]["folder"]/"CBAERO"/tag/(name+".cbaero")
        plans.append((row, shape, meshes[mesh_key], case, path))
    expected_ids = {(s["id"], v, p["height_km"], p["mach"]) for s in shapes for v, _, _ in VARIANTS for p in points[s["name"]]}
    if identities != expected_ids or serials != set(range(len(originals))):
        raise ValueError("舵偏工况未完整覆盖各外形×三舵偏×五工况，或序号未从0连续编号")
    records = load_completion_records(root)
    rows, reports = [], []
    for index, (original, shape, mesh, case, path) in enumerate(plans, 1):
        relative = path.relative_to(root).as_posix()
        status, note, values = SUCCESS, "", (None,)*len(COEFFICIENTS)
        try:
            values = extract_project(path, mesh, [case], records.get(relative))[int(case["case_id"])]
        except (OSError, UnicodeError, ValueError, RuntimeError, KeyError, IndexError) as exc:
            status, note = "无效/待核查", str(exc)
        rows.append([*(original[c] for c in OUTPUT_HEADERS), case["alpha_deg"], *values,
                     shape["id"], path.stem, status, note])
        reports.append([shape["id"], relative, status, note])
        if index == 1 or index % 25 == 0 or index == len(plans) or status != SUCCESS:
            print(f"[{index}/{len(plans)}] {path.stem}：{status}"+(f"；{note}" if note else ""), flush=True)
    rows.sort(key=lambda r: r[0])
    return rows, reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DELTA)
    parser.add_argument("--conditions", type=Path, default=DATA_DIR/"MAX37B计算工况_Delta.xlsx")
    parser.add_argument("--doe", type=Path, default=DEFAULT_DOE)
    parser.add_argument("--zero-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--zero-conditions", type=Path, default=DATA_DIR/"MAX37B计算工况.xlsx")
    parser.add_argument("--zero-coefficients", type=Path, default=DEFAULT_COEFFICIENTS)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)
    try:
        root, conditions, doe, zero_root, zero_conditions, zero_coefficients = (p.resolve() for p in
            (args.root, args.conditions, args.doe, args.zero_root, args.zero_conditions, args.zero_coefficients))
        output = (args.output or root/"results_analysis"/(root.name+"_coefficients.xlsx")).resolve()
        print(f"[读取] 舵偏结果：{root}", flush=True)
        rows, reports = collect(root, conditions, doe, zero_root, zero_conditions, zero_coefficients)
        complete = sum(row[-2] == SUCCESS for row in rows)
        settings = preparation_settings(root)
        notes = [
            ["标识", IDENTIFIER], ["工况表", str(conditions)], ["原DOE", str(doe)],
            ["零舵偏系数", str(zero_coefficients)], ["结果根目录", str(root)],
            ["状态", "COMPLETED" if complete == len(rows) else "PARTIAL"],
            ["已提取/计划行数", f"{complete}/{len(rows)}"],
            ["数据", "CL/CD/CS 与 CFx/CFy/CFz/CMx/CMy/CMz，均取原生 Totl.dat，无量纲，原符号保留"],
            ["alpha_trim", f"按准备记录质量{settings['mass_kg']:.17g} kg，由零舵偏β=0的原CL曲线重算1g升力平衡攻角；等于本行Alpha；未对舵偏后构型重新配平"],
            ["力矩参考点", f"BASIC系rCGBASIC={cg_text(settings['cg_basic_m'])}m；与工况表、项目主控逐项核对"],
            ["舵偏", "升降舵±15deg；副翼+10deg定义为左+10、右−10；变形量与DEF及项目MSH核对"],
            ["验收", "逐项目重查正常完成记录、输入/输出一致性、结束标记、当前stackdump、有限系数和ADB；历史失败归档不参与读取"],
            ["使用边界", "输出检查通过不代表气动工程精度已验证；没有启动求解器"]]
        sheets = [dict(name="Sheet1", headers=[*OUTPUT_HEADERS, *EXTRA_HEADERS], rows=rows),
                  dict(name="提取说明", headers=["项目", "说明"], rows=notes, widths=[28, 120]),
                  dict(name="项目状态", headers=["外形序号", "结果项目", "提取状态", "提示"], rows=reports)]
        write_book(output, sheets, (conditions, doe, zero_coefficients, zero_conditions))
        summary = dict(stage=IDENTIFIER, state="COMPLETED" if complete == len(rows) else "PARTIAL",
                       project_count=len(reports), row_count=len(rows), extracted_count=complete,
                       mass_kg=settings["mass_kg"], cg_basic_m=settings["cg_basic_m"],
                       output=str(output), failed_projects=[r[1:] for r in reports if r[2] != SUCCESS])
        (output.parent/"delta_extraction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        description = output.parent/"文件说明.txt"
        existing = description.read_text(encoding="utf-8") if description.exists() else ""
        prefix = "舵偏系数提取："
        lines = [line for line in existing.splitlines() if not line.startswith(prefix)]
        lines.append(prefix+output.name+"：Sheet1为31列工况/原生Totl系数；提取说明记录口径，项目状态记录逐项目检查。delta_extraction_summary.json为提取状态；原analysis_summary.json求解记录保留。")
        description.write_text("\n".join(lines)+"\n", encoding="utf-8")
        record_stage(root, "舵偏系数提取", [f"状态：{summary['state']}；已提取{complete}/{len(rows)}行；{len(reports)}项目",
            f"入口：{Path(__file__).resolve()}；输出：{output}", f"来源：{conditions}；{zero_coefficients}",
            "仅提取当前原生结果，不修改Sculptor/CBAERO输入、原生结果或求解完成记录；其他既有阶段本次未参与"])
        print(f"[完成] 提取 {complete}/{len(rows)} 行；{output}", flush=True)
        return 0 if complete == len(rows) else 1
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, ImportError, subprocess.SubprocessError) as exc:
        print(f"[错误] 舵偏系数提取失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
